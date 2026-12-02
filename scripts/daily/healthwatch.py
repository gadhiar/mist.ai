"""The host health watch: probes the daily instance, restarts within a budget, and logs events.

`instance.py health-watch` loads this file by path from beside itself and calls `run_watch`
with the instance root and its compose project. Like `instance.py`, it runs on host Python
with the standard library alone, under `pythonw` from the "MIST health watch" sign-in task.

What it watches (plan item 7):
- every 15 s, `GET /health` on the backend; three failures in a row while the container runs
  and is not starting is `backend_wedged`, and a capabilities check that reads `task_dead` is
  `alarm_task_dead`;
- every 30 s, `docker inspect` of each service's container, found by its Compose labels only,
  so no argv names a container or needs a compose file; Docker health `unhealthy` on a
  container that is not starting is `<service>_unhealthy`;
- every 60 s, while a `mist-device-forward` container exists, a TCP connect and TLS handshake to
  the address `docker port` publishes; two failures in a row are `device_link_down`.

A container is starting while Docker health reads `starting` or its `StartedAt` is under 6
minutes old, and no fault opens on a starting container. A fault restarts its service once,
within a budget of one `docker restart` per service per 10 minutes, and closes on the first
healthy probe. It escalates, with the fault marker and a toast and never a second restart, when
it is still open 10 minutes after its restart, or when the same service faults again within 10
minutes of a close. A `StartedAt` the watch did not cause is a Docker restart; two within 10
minutes, or more than 10 minutes starting since the service was last healthy, escalate as
`crash_loop` without a restart, since Docker is already restarting it.

`ops/operator-stop` and `ops/maintenance` suppress every action, the `gpu-yielded` marker
suppresses every `mist-llm` action, and the first 5 minutes after `up` restart nothing. Every
event is one newline-terminated JSON line in `ops/health-watch/events-YYYY-MM.jsonl`, which the
backend ingests read-only; the watch never opens the event store.

The Windows-only parts, the lock (`msvcrt.locking`), the host clock (`ctypes`), the toast and
`wevtutil`, sit behind `Seams`, so the loop runs under test on any platform.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import os
import re
import socket
import ssl
import subprocess  # nosec B404 - fixed argument lists, no shell
import sys
import tempfile
import time
import urllib.request
import uuid
import xml.etree.ElementTree as ElementTree  # nosec B405 - parses wevtutil's own output
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path


def _load_volume_safety():
    """Exec the guard module beside this file and return it, as `instance.py` does.

    Loaded by path because this file is itself loaded by path, from `scripts/daily` under
    pytest and from `<root>/bin/` on the host, and neither puts its directory on `sys.path`. A
    missing guard is an import error naming `volume_safety.py`: there is no fallback.
    """
    path = Path(__file__).with_name("volume_safety.py")
    spec = importlib.util.spec_from_file_location("volume_safety", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


volume_safety = _load_volume_safety()

SCHEMA_VERSION = 1
KINDS = frozenset(
    {
        "watch_start",
        "heartbeat",
        "probe_fail",
        "fault_open",
        "restart",
        "fault_close",
        "fault_escalated",
        "container_restart",
        "power_sleep",
        "power_wake",
        "boot",
        "shutdown_clean",
        "shutdown_unexpected",
        "signin",
        "signout",
        "yield_start",
        "yield_end",
        "operator_stop",
        "operator_start",
        "maintenance_start",
        "maintenance_end",
    }
)

BACKEND_SERVICE = "mist-backend"
LLM_SERVICE = "mist-llm"
FORWARD_SERVICE = "mist-device-forward"
DEFAULT_SERVICES = (BACKEND_SERVICE, "mist-neo4j", LLM_SERVICE, FORWARD_SERVICE)
DEFAULT_HEALTH_URL = "http://127.0.0.1:8001/health"
PROJECT_LABEL = "com.docker.compose.project"
SERVICE_LABEL = "com.docker.compose.service"
FORWARD_PORT = "8443/tcp"

TICK_S = 15
HEALTH_INTERVAL_S = 15
INSPECT_INTERVAL_S = 30
FORWARD_INTERVAL_S = 60
HEARTBEAT_INTERVAL_S = 300
EVENTLOG_INTERVAL_S = 3600
# A tick that wakes a little early still runs what is due.
DUE_SLACK_S = 1
HEALTH_TIMEOUT_S = 5
TLS_TIMEOUT_S = 5
COMMAND_TIMEOUT_S = 120

# The healthcheck's 120 s `start_period` plus the 3-minute cold start, with margin.
COLD_START_S = 360
RESTART_BUDGET_S = 600
ESCALATE_AFTER_S = 600
REFAULT_WINDOW_S = 600
CRASH_LOOP_WINDOW_S = 600
CRASH_LOOP_STARTING_S = 600
UP_GRACE_S = 300
WEDGE_FAILURES = 3
LINK_FAILURES = 2
# The clock fallback: a gap is sleep when wall time ran this much ahead of the unbiased clock,
# and a new boot when the boot time moved by more than the readings' own jitter.
SLEEP_GAP_S = 60
BOOT_TOLERANCE_S = 120
# With no earlier read to go back to, the first event-log read covers this much.
FIRST_READ_S = 86400

OPERATOR_STOP_MARKER = "operator-stop"
MAINTENANCE_MARKER = "maintenance"
GPU_YIELDED_MARKER = "gpu-yielded"
YIELD_REASONS = ("game", "training")
TOAST_TITLE = "MIST health watch"

EVENT_NS = "{http://schemas.microsoft.com/win/2004/08/events/event}"
# (provider, event id) -> kind. Event id 1 is common to many providers, so the provider is
# part of every key. The XML is read for these fields only; a sign-in event's user data is
# never read, so it never reaches the log.
POWER_EVENTS = {
    ("Microsoft-Windows-Kernel-Power", 42): "power_sleep",
    ("Microsoft-Windows-Power-Troubleshooter", 1): "power_wake",
    ("EventLog", 6005): "boot",
    ("EventLog", 6006): "shutdown_clean",
    ("EventLog", 6008): "shutdown_unexpected",
    ("Microsoft-Windows-Kernel-Power", 41): "shutdown_unexpected",
    ("User32", 1074): "shutdown_clean",
    ("Microsoft-Windows-Winlogon", 7001): "signin",
    ("Microsoft-Windows-Winlogon", 7002): "signout",
}
POWER_EVENT_IDS = (42, 1, 6005, 6006, 6008, 41, 1074, 7001, 7002)

# Windows' `CREATE_NO_WINDOW`, spelled here because `subprocess` defines it only on Windows.
CREATE_NO_WINDOW = 0x08000000

_TIMESTAMP = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?(Z|[+-]\d\d:\d\d)")


class HealthWatchError(Exception):
    """A watch adapter could not do its job."""


class LockHeldError(HealthWatchError):
    """Another health watch holds the lock."""


class EventLogUnavailableError(HealthWatchError):
    """The System event log could not be read; the clock fallback stands in."""


class ToastError(HealthWatchError):
    """The toast could not be shown."""


@dataclass(frozen=True, slots=True)
class CommandResult:
    """What one command returned; `instance.CommandResult` has the same shape."""

    returncode: int
    stdout: bytes = b""
    stderr: bytes = b""


@dataclass(frozen=True, slots=True)
class HostClock:
    """The two readings the clock fallback compares between heartbeats.

    `unbiased_s` is `QueryUnbiasedInterruptTime` in seconds, which stops during sleep and
    hibernation; `boot_at` is now less `GetTickCount64`. Either is None where it cannot be read.
    """

    unbiased_s: float | None
    boot_at: datetime | None


@dataclass(frozen=True, slots=True)
class PowerEvent:
    """One System log event, as the JSONL kind it maps to."""

    kind: str
    at: datetime
    event_id: int
    record_id: int


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return str(uuid.uuid4())


@dataclass(frozen=True, slots=True)
class Seams:
    """Everything the watch touches outside its own files, injected so tests run anywhere.

    `runner` runs Docker commands; the watch passes every argv through
    `volume_safety.assert_volume_safe` before it. `read_events(since)` returns the power events
    logged since `since`, or raises `EventLogUnavailableError`. `lock(path)` returns a handle
    the process keeps, or raises `LockHeldError`. `toast(title, message)` raises `ToastError`.
    """

    clock: Callable[[], datetime]
    sleep: Callable[[float], None]
    http_get: Callable[[str, float], bytes]
    runner: Callable[[Sequence[str]], CommandResult]
    tls_probe: Callable[[str, int, float], None]
    read_events: Callable[[datetime], list[PowerEvent]]
    host_clock: Callable[[], HostClock]
    lock: Callable[[Path], object]
    toast: Callable[[str, str], None]
    new_id: Callable[[], str] = _new_id


# --- Time ------------------------------------------------------------------------------------


def format_utc(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(text: object) -> datetime | None:
    """An ISO time with any number of fraction digits (Docker gives 9, Windows 7), or None."""
    if not isinstance(text, str):
        return None
    match = _TIMESTAMP.fullmatch(text.strip())
    if match is None:
        return None
    fraction = (match.group(2) or "")[:6].ljust(6, "0")
    zone = "+00:00" if match.group(3) == "Z" else match.group(3)
    try:
        return datetime.fromisoformat(f"{match.group(1)}.{fraction}{zone}").astimezone(UTC)
    except ValueError:
        return None


def _seconds(delta: timedelta) -> float:
    return delta.total_seconds()


# --- The JSONL log ---------------------------------------------------------------------------


class EventWriter:
    """Appends one JSON line per event to `events-YYYY-MM.jsonl` in `directory`.

    The file is the month of the write, not of the event's `at`, so the backend's per-file byte
    offset only ever moves forward. Each line is one write of whole bytes ending in a newline,
    flushed to disk before the next.
    """

    def __init__(
        self, directory: Path, clock: Callable[[], datetime], new_id: Callable[[], str]
    ) -> None:
        self._directory = directory
        self._clock = clock
        self._new_id = new_id

    def emit(
        self,
        kind: str,
        *,
        service: str | None = None,
        cause: str | None = None,
        detail: dict | None = None,
        at: datetime | None = None,
    ) -> dict:
        """Write one event and return it.

        Raises:
            ValueError: For a kind outside the Interfaces list, a programming error.
        """
        if kind not in KINDS:
            raise ValueError(f"unknown health-watch event kind {kind!r}")
        now = self._clock()
        record = {
            "v": SCHEMA_VERSION,
            "id": self._new_id(),
            "at": format_utc(at if at is not None else now),
            "kind": kind,
            "service": service,
            "cause": cause,
            "detail": dict(detail or {}),
        }
        line = (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / f"events-{now.astimezone(UTC):%Y-%m}.jsonl"
        with path.open("ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        return record


def _write_atomic(path: Path, data: bytes) -> None:
    """Write through a temporary file in the same directory, so readers never see half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


# --- The event log ---------------------------------------------------------------------------


def power_query(since: datetime) -> str:
    """The `wevtutil qe System /q:` XPath for the power events logged since `since`."""
    ids = " or ".join(f"EventID={event_id}" for event_id in POWER_EVENT_IDS)
    stamp = since.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.") + "000Z"
    return f"*[System[({ids}) and TimeCreated[@SystemTime>='{stamp}']]]"


def parse_wevtutil_xml(text: str) -> list[PowerEvent]:
    """The power events in `wevtutil qe /f:xml /e:Events` output, in document order.

    Events of other providers, or whose id, time or record id do not parse, are skipped.

    Raises:
        EventLogUnavailableError: When the text is not well-formed XML.
    """
    if not text.strip():
        return []
    body = text if text.lstrip().startswith("<Events") else f"<Events>{text}</Events>"
    try:
        root = ElementTree.fromstring(body)  # nosec B314 - the local System log, via wevtutil
    except ElementTree.ParseError as exc:
        raise EventLogUnavailableError(f"wevtutil returned unreadable XML: {exc}") from exc
    events: list[PowerEvent] = []
    for event in root.iter(f"{EVENT_NS}Event"):
        system = event.find(f"{EVENT_NS}System")
        if system is None:
            continue
        provider = system.find(f"{EVENT_NS}Provider")
        created = system.find(f"{EVENT_NS}TimeCreated")
        try:
            event_id = int(system.findtext(f"{EVENT_NS}EventID", "").strip())
            record_id = int(system.findtext(f"{EVENT_NS}EventRecordID", "").strip())
        except ValueError:
            continue
        name = provider.get("Name") if provider is not None else None
        kind = POWER_EVENTS.get((name, event_id))
        at = parse_utc(created.get("SystemTime")) if created is not None else None
        if kind is None or at is None:
            continue
        events.append(PowerEvent(kind, at, event_id, record_id))
    return events


def read_power_events(since: datetime) -> list[PowerEvent]:
    """The power events in the System log since `since`, through `wevtutil`.

    Raises:
        EventLogUnavailableError: Off Windows, or when `wevtutil` fails, for example when the
            signed-in user cannot read the System log (H3 checks this on the host).
    """
    if os.name != "nt":
        raise EventLogUnavailableError(f"the System log needs Windows; this host is {sys.platform}")
    argv = ["wevtutil", "qe", "System", f"/q:{power_query(since)}", "/f:xml", "/e:Events"]
    result = _run(argv)
    if result.returncode != 0:
        reason = result.stderr.decode("utf-8", "replace").strip() or f"exit {result.returncode}"
        raise EventLogUnavailableError(f"wevtutil failed: {reason}")
    return parse_wevtutil_xml(result.stdout.decode("utf-8", "replace"))


# --- The real adapters -----------------------------------------------------------------------


def _run(argv: Sequence[str], env: dict[str, str] | None = None) -> CommandResult:
    """Run `argv` without a shell and without a console window.

    A missing program reads as exit 127 and a hung one as 124, so the watch treats both as a
    failed command rather than ending.
    """
    flags = CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        completed = subprocess.run(  # nosec B603 - fixed argument list, no shell
            list(argv),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=COMMAND_TIMEOUT_S,
            creationflags=flags,
            env=env,
        )
    except FileNotFoundError as exc:
        return CommandResult(127, b"", str(exc).encode("utf-8"))
    except subprocess.TimeoutExpired:
        return CommandResult(124, b"", f"timed out after {COMMAND_TIMEOUT_S} s".encode())
    return CommandResult(completed.returncode, completed.stdout, completed.stderr)


def subprocess_runner(argv: Sequence[str]) -> CommandResult:
    """The real Docker runner."""
    return _run(argv)


def urllib_get(url: str, timeout: float) -> bytes:
    """The body of a 200 answer from `url`.

    Raises:
        OSError: For no answer, a timeout, a non-200 status or a broken response.
    """
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # nosec B310 - loopback
            if response.status != 200:
                raise OSError(f"HTTP {response.status}")
            return response.read()
    except http.client.HTTPException as exc:
        raise OSError(f"{type(exc).__name__}: {exc}") from exc


def tls_handshake(host: str, port: int, timeout: float) -> None:
    """Connect and complete a TLS handshake, then close.

    The certificate is not verified: this is a liveness probe, the watch reads the address from
    `docker port` and never from `daily.env`, so it holds no CA. It sends no credential, and the
    device limiter counts only checked authentication failures, so it cannot lock a device out.

    Raises:
        OSError: When the connection or the handshake fails (`ssl.SSLError` is one).
    """
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    with (
        socket.create_connection((host, port), timeout=timeout) as raw,
        context.wrap_socket(raw),
    ):
        pass


def read_host_clock() -> HostClock:
    """The unbiased interrupt time and the boot time, through `ctypes`; None off Windows."""
    if os.name != "nt":
        return HostClock(None, None)
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    value = ctypes.c_ulonglong(0)
    unbiased = None
    if kernel32.QueryUnbiasedInterruptTime(ctypes.byref(value)):
        # In 100-nanosecond units.
        unbiased = value.value / 10_000_000
    tick = kernel32.GetTickCount64
    tick.restype = ctypes.c_ulonglong
    boot_at = (_utc_now() - timedelta(milliseconds=tick())).replace(microsecond=0)
    return HostClock(unbiased, boot_at)


def acquire_lock(path: Path):
    """Lock `path` for this process's life and return the open handle to keep.

    `msvcrt.locking` on Windows and `fcntl.flock` elsewhere; either lock goes with the
    process, so a killed watch leaves no stale lock.

    Raises:
        LockHeldError: When another process holds it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+b")  # noqa: SIM115 - held open for the process's life
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise LockHeldError(f"another health watch holds {path}") from exc
    return handle


# The title and text arrive as environment variables, so nothing in them is ever PowerShell.
_TOAST_SCRIPT = (
    "$ErrorActionPreference = 'Stop';"
    "$m = [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications,"
    " ContentType = WindowsRuntime];"
    "$x = $m::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
    "$t = $x.GetElementsByTagName('text');"
    "[void]$t.Item(0).AppendChild($x.CreateTextNode($env:MIST_TOAST_TITLE));"
    "[void]$t.Item(1).AppendChild($x.CreateTextNode($env:MIST_TOAST_TEXT));"
    "$id = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe';"
    "$m::CreateToastNotifier($id).Show([Windows.UI.Notifications.ToastNotification]::new($x))"
)


def show_toast(title: str, message: str) -> None:
    """Raise a Windows toast through PowerShell's WinRT bridge.

    Raises:
        ToastError: Off Windows, or when PowerShell fails.
    """
    if os.name != "nt":
        raise ToastError(f"a toast needs Windows; this host is {sys.platform}")
    env = dict(os.environ, MIST_TOAST_TITLE=title, MIST_TOAST_TEXT=message)
    argv = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _TOAST_SCRIPT]
    result = _run(argv, env=env)
    if result.returncode != 0:
        reason = result.stderr.decode("utf-8", "replace").strip() or f"exit {result.returncode}"
        raise ToastError(reason[-300:])


def default_seams() -> Seams:
    return Seams(
        clock=_utc_now,
        sleep=time.sleep,
        http_get=urllib_get,
        runner=subprocess_runner,
        tls_probe=tls_handshake,
        read_events=read_power_events,
        host_clock=read_host_clock,
        lock=acquire_lock,
        toast=show_toast,
    )


# --- The watch -------------------------------------------------------------------------------


@dataclass(slots=True)
class _Fault:
    """One open fault; mutable, because the restart and the escalation land on it later."""

    kind: str
    opened_at: datetime
    restarted_at: datetime | None = None
    escalated: bool = False


@dataclass(slots=True)
class _Service:
    """What the watch knows about one service between ticks.

    `baseline` says `started_at` was read while the service was watched, so a change is a
    restart; suppression clears it, so a start made by `up` or `gaming-mode off` is not one.
    """

    name: str
    container_id: str | None = None
    started_at: str | None = None
    health: str | None = None
    running: bool = False
    baseline: bool = False
    expected_restart: bool = False
    holdoff_until: datetime | None = None
    last_restart_at: datetime | None = None
    last_close_at: datetime | None = None
    fault: _Fault | None = None
    failures: int = 0
    docker_restarts: list[datetime] = field(default_factory=list)
    starting_s: float = 0.0
    last_inspect_at: datetime | None = None
    crash_escalated: bool = False


def _error_text(exc: BaseException) -> str:
    text = str(exc) or type(exc).__name__
    return text[:200]


def _task_dead(body: bytes) -> bool:
    """Whether `/health`'s capabilities check reads down with reason `task_dead`."""
    try:
        payload = json.loads(body)
    except ValueError:
        return False
    checks = payload.get("checks") if isinstance(payload, dict) else None
    check = checks.get("capabilities") if isinstance(checks, dict) else None
    return (
        isinstance(check, dict)
        and check.get("status") == "down"
        and check.get("reason") == "task_dead"
    )


class HealthWatch:
    """The loop's state and its one `tick`; `run_watch` owns the lock and the sleeping."""

    def __init__(
        self,
        root: Path,
        project: str,
        seams: Seams,
        *,
        dry_run: bool = False,
        services: Sequence[str] = DEFAULT_SERVICES,
        health_url: str = DEFAULT_HEALTH_URL,
    ) -> None:
        self.root = Path(root)
        self.ops = self.root / "ops"
        self.directory = self.ops / "health-watch"
        self.project = project
        self.seams = seams
        self.dry_run = dry_run
        self.health_url = health_url
        self.services = {name: _Service(name) for name in services}
        self.log = EventWriter(self.directory, seams.clock, seams.new_id)
        self.markers: dict[str, object] = {
            "operator_stop": False,
            "maintenance": False,
            "gpu_yielded": None,
        }
        self.grace_until: datetime | None = None
        self.due: dict[str, datetime] = {}
        self.last_reading: tuple[datetime, HostClock] | None = None
        self.heartbeat: tuple[datetime, HostClock] | None = None
        self.eventlog_read_at: datetime | None = None
        self.eventlog_record: int | None = None
        self.eventlog_through: datetime | None = None
        self.dirty = False

    # --- Paths and state ---

    @property
    def state_path(self) -> Path:
        """What a later watch resumes from: budget, markers, last heartbeat, log cursor."""
        return self.directory / "state.json"

    @property
    def fault_path(self) -> Path:
        """The visible fault: the last escalation, left for the operator to read and remove."""
        return self.directory / "fault"

    def _load_state(self) -> dict:
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            return {}
        return payload if isinstance(payload, dict) and payload.get("v") == 1 else {}

    def _restore(self, state: dict) -> None:
        beat = state.get("heartbeat")
        if isinstance(beat, dict) and parse_utc(beat.get("at")) is not None:
            unbiased = beat.get("unbiased_s")
            self.heartbeat = (
                parse_utc(beat["at"]),
                HostClock(
                    float(unbiased) if isinstance(unbiased, int | float) else None,
                    parse_utc(beat.get("boot_at")),
                ),
            )
        eventlog = state.get("eventlog")
        if isinstance(eventlog, dict):
            self.eventlog_read_at = parse_utc(eventlog.get("read_at"))
            self.eventlog_through = parse_utc(eventlog.get("through"))
            record = eventlog.get("record_id")
            self.eventlog_record = record if isinstance(record, int) else None
        markers = state.get("markers")
        if isinstance(markers, dict):
            self.markers["operator_stop"] = markers.get("operator_stop") is True
            self.markers["maintenance"] = markers.get("maintenance") is True
            reason = markers.get("gpu_yielded")
            self.markers["gpu_yielded"] = reason if reason in YIELD_REASONS else None
        services = state.get("services")
        if isinstance(services, dict):
            for name, saved in services.items():
                if name in self.services and isinstance(saved, dict):
                    self.services[name].last_restart_at = parse_utc(saved.get("last_restart_at"))
                    self.services[name].last_close_at = parse_utc(saved.get("last_close_at"))

    def _save_state(self) -> None:
        def stamp(moment: datetime | None) -> str | None:
            return None if moment is None else format_utc(moment)

        beat = None
        if self.heartbeat is not None:
            at, reading = self.heartbeat
            beat = {
                "at": format_utc(at),
                "unbiased_s": reading.unbiased_s,
                "boot_at": stamp(reading.boot_at),
            }
        state = {
            "v": 1,
            "heartbeat": beat,
            "eventlog": {
                "read_at": stamp(self.eventlog_read_at),
                "through": stamp(self.eventlog_through),
                "record_id": self.eventlog_record,
            },
            "markers": dict(self.markers),
            "services": {
                name: {
                    "last_restart_at": stamp(svc.last_restart_at),
                    "last_close_at": stamp(svc.last_close_at),
                }
                for name, svc in self.services.items()
            },
        }
        _write_atomic(self.state_path, (json.dumps(state, indent=1) + "\n").encode("utf-8"))
        self.dirty = False

    # --- Docker ---

    def run_docker(self, argv: Sequence[str]) -> CommandResult:
        """Run one Docker command, refused first when it could delete a volume.

        Raises:
            volume_safety.DestructiveCommandError: Before the runner, for such an argv.
        """
        command = list(argv)
        volume_safety.assert_volume_safe(command)
        return self.seams.runner(command)

    def _container_id(self, service: str) -> str | None:
        result = self.run_docker(
            [
                "docker",
                "ps",
                "-q",
                "--filter",
                f"label={PROJECT_LABEL}={self.project}",
                "--filter",
                f"label={SERVICE_LABEL}={service}",
            ]
        )
        if result.returncode != 0:
            return None
        ids = result.stdout.decode("utf-8", "replace").split()
        return ids[0] if ids else None

    def _inspect(self, container_id: str) -> dict | None:
        result = self.run_docker(["docker", "inspect", container_id])
        if result.returncode != 0:
            return None
        try:
            payload = json.loads(result.stdout)
        except ValueError:
            return None
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            return payload[0]
        return None

    def _forward_address(self, container_id: str) -> tuple[str, int] | None:
        result = self.run_docker(["docker", "port", container_id, FORWARD_PORT])
        if result.returncode != 0:
            return None
        for line in result.stdout.decode("utf-8", "replace").splitlines():
            host, _sep, port = line.strip().rpartition(":")
            host = host.strip("[]")
            if not port.isdigit():
                continue
            if host in ("", "0.0.0.0", "::"):  # nosec B104 - read, not bound
                host = "127.0.0.1"
            return host, int(port)
        return None

    # --- Suppression ---

    def _all_suppressed(self) -> bool:
        return bool(self.markers["operator_stop"] or self.markers["maintenance"])

    def _suppressed(self, service: str) -> bool:
        if self._all_suppressed():
            return True
        return service == LLM_SERVICE and self.markers["gpu_yielded"] is not None

    def _forget(self, svc: _Service) -> None:
        """Drop what suppression makes stale: the baseline, the counters, the starting time."""
        svc.baseline = False
        svc.failures = 0
        svc.last_inspect_at = None
        svc.starting_s = 0.0

    def _yield_reason(self) -> str | None:
        """The `gpu-yielded` marker's reason, `game` without one, or None without a marker."""
        path = self.ops / GPU_YIELDED_MARKER
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError):
            return "game"
        try:
            payload = json.loads(text)
        except ValueError:
            return "game"
        reason = payload.get("reason") if isinstance(payload, dict) else None
        return reason if reason in YIELD_REASONS else "game"

    def _check_markers(self, now: datetime) -> None:
        stop = (self.ops / OPERATOR_STOP_MARKER).exists()
        maintenance = (self.ops / MAINTENANCE_MARKER).exists()
        reason = self._yield_reason()
        was_all = self._all_suppressed()
        if stop != self.markers["operator_stop"]:
            self.markers["operator_stop"] = stop
            self.log.emit("operator_stop" if stop else "operator_start")
            if not stop:
                self._start_grace(now)
        if maintenance != self.markers["maintenance"]:
            self.markers["maintenance"] = maintenance
            self.log.emit("maintenance_start" if maintenance else "maintenance_end")
            if not maintenance:
                self._start_grace(now)
        previous = self.markers["gpu_yielded"]
        if (reason is None) != (previous is None):
            self.markers["gpu_yielded"] = reason
            if reason is not None:
                self.log.emit("yield_start", detail={"reason": reason})
            else:
                self.log.emit("yield_end", detail={"reason": previous})
            llm = self.services.get(LLM_SERVICE)
            if llm is not None:
                if llm.fault is not None and reason is not None:
                    self._close(llm, now, by="gpu_yielded")
                self._forget(llm)
            self.dirty = True
        if self._all_suppressed() != was_all:
            for svc in self.services.values():
                if svc.fault is not None and not was_all:
                    self._close(svc, now, by="suppressed")
                self._forget(svc)
            self.dirty = True

    def _start_grace(self, now: datetime) -> None:
        until = now + timedelta(seconds=UP_GRACE_S)
        self.grace_until = until if self.grace_until is None else max(self.grace_until, until)
        self.dirty = True

    # --- Probes ---

    def _starting(self, svc: _Service, now: datetime) -> bool:
        if svc.holdoff_until is not None and now < svc.holdoff_until:
            return True
        if svc.health == "starting":
            return True
        started = parse_utc(svc.started_at)
        return started is not None and _seconds(now - started) < COLD_START_S

    def _inspect_all(self, now: datetime) -> None:
        for svc in self.services.values():
            if self._suppressed(svc.name):
                self._forget(svc)
                continue
            self._inspect_service(svc, now)

    def _inspect_service(self, svc: _Service, now: datetime) -> None:
        if svc.holdoff_until is not None and now >= svc.holdoff_until:
            svc.expected_restart = False
        container_id = self._container_id(svc.name)
        if container_id is None:
            svc.running = False
            svc.baseline = False
            return
        info = self._inspect(container_id)
        if info is None:
            return
        state = info.get("State") if isinstance(info.get("State"), dict) else {}
        started = state.get("StartedAt") if isinstance(state.get("StartedAt"), str) else None
        health_block = state.get("Health")
        health = health_block.get("Status") if isinstance(health_block, dict) else None
        if svc.container_id is not None and container_id != svc.container_id:
            # A new container for the service: Compose recreated it, as `up` and `switch` do.
            self._start_grace(now)
        elif svc.baseline and started != svc.started_at:
            if svc.expected_restart:
                svc.expected_restart = False
            else:
                self._docker_restarted(svc, now, svc.started_at, started, info.get("RestartCount"))
        svc.container_id = container_id
        svc.started_at = started
        svc.health = health
        svc.running = state.get("Running") is True and state.get("Restarting") is not True
        svc.baseline = True
        starting = self._starting(svc, now)
        self._account_starting(svc, now, starting)
        unhealthy = f"{svc.name}_unhealthy"
        if svc.running and not starting and health == "unhealthy":
            self._open_fault(svc, unhealthy, now)
        elif svc.fault is not None and svc.fault.kind == unhealthy and health == "healthy":
            self._close(svc, now)

    def _account_starting(self, svc: _Service, now: datetime, starting: bool) -> None:
        """Add up the time spent starting or restarting since the service was last healthy."""
        healthy = svc.running and (svc.health == "healthy" or (svc.health is None and not starting))
        if healthy:
            svc.starting_s = 0.0
            svc.crash_escalated = False
        elif (starting or not svc.running) and svc.last_inspect_at is not None:
            step = min(_seconds(now - svc.last_inspect_at), 2 * INSPECT_INTERVAL_S)
            svc.starting_s += max(step, 0.0)
        svc.last_inspect_at = now
        if svc.starting_s > CRASH_LOOP_STARTING_S:
            self._crash_loop(svc, now, {"trigger": "starting", "starting_s": round(svc.starting_s)})

    def _docker_restarted(
        self,
        svc: _Service,
        now: datetime,
        previous: str | None,
        started: str | None,
        restart_count: object,
    ) -> None:
        self.log.emit(
            "container_restart",
            service=svc.name,
            cause="docker",
            detail={
                "started_at": started,
                "previous_started_at": previous,
                "restart_count": restart_count if isinstance(restart_count, int) else None,
            },
        )
        window = timedelta(seconds=CRASH_LOOP_WINDOW_S)
        svc.docker_restarts = [at for at in svc.docker_restarts if now - at < window] + [now]
        if len(svc.docker_restarts) >= 2:
            self._crash_loop(
                svc, now, {"trigger": "docker_restarts", "restarts": len(svc.docker_restarts)}
            )

    def _probe_health(self, now: datetime) -> None:
        svc = self.services.get(BACKEND_SERVICE)
        if svc is None:
            return
        if self._suppressed(svc.name) or svc.container_id is None or not svc.running:
            svc.failures = 0
            return
        starting = self._starting(svc, now)
        try:
            body = self.seams.http_get(self.health_url, HEALTH_TIMEOUT_S)
        except OSError as exc:
            if starting:
                svc.failures = 0
                return
            svc.failures += 1
            self.log.emit(
                "probe_fail",
                service=svc.name,
                cause="health",
                detail={"consecutive": svc.failures, "error": _error_text(exc)},
            )
            if svc.failures >= WEDGE_FAILURES:
                self._open_fault(svc, "backend_wedged", now)
            return
        svc.failures = 0
        if svc.fault is not None and svc.fault.kind == "backend_wedged":
            self._close(svc, now)
        if _task_dead(body):
            if not starting:
                self._open_fault(svc, "alarm_task_dead", now)
        elif svc.fault is not None and svc.fault.kind == "alarm_task_dead":
            self._close(svc, now)

    def _probe_forward(self, now: datetime) -> None:
        svc = self.services.get(FORWARD_SERVICE)
        if svc is None:
            return
        if (
            self._suppressed(svc.name)
            or svc.container_id is None
            or not svc.running
            or self._starting(svc, now)
        ):
            svc.failures = 0
            return
        address = self._forward_address(svc.container_id)
        error = None
        if address is None:
            error = f"no address published for {FORWARD_PORT}"
        else:
            try:
                self.seams.tls_probe(address[0], address[1], TLS_TIMEOUT_S)
            except OSError as exc:
                error = _error_text(exc)
        if error is None:
            svc.failures = 0
            if svc.fault is not None and svc.fault.kind == "device_link_down":
                self._close(svc, now)
            return
        svc.failures += 1
        self.log.emit(
            "probe_fail",
            service=svc.name,
            cause="forward",
            detail={"consecutive": svc.failures, "error": error},
        )
        if svc.failures >= LINK_FAILURES:
            self._open_fault(svc, "device_link_down", now)

    # --- Faults ---

    def _open_fault(self, svc: _Service, kind: str, now: datetime) -> None:
        if svc.fault is not None or self._suppressed(svc.name):
            return
        if svc.holdoff_until is not None and now < svc.holdoff_until:
            return
        self.log.emit("fault_open", service=svc.name, cause=kind)
        svc.fault = _Fault(kind, now)
        if svc.last_close_at is not None and _seconds(now - svc.last_close_at) < REFAULT_WINDOW_S:
            svc.fault.escalated = True
            self._escalate(
                svc.name,
                kind,
                {"trigger": "refault", "since_close_s": round(_seconds(now - svc.last_close_at))},
            )
            return
        self._try_restart(svc, now)

    def _try_restart(self, svc: _Service, now: datetime) -> None:
        fault = svc.fault
        if fault is None or fault.escalated or fault.restarted_at is not None:
            return
        if self._suppressed(svc.name) or svc.container_id is None:
            return
        if self.grace_until is not None and now < self.grace_until:
            return
        if (
            svc.last_restart_at is not None
            and _seconds(now - svc.last_restart_at) < RESTART_BUDGET_S
        ):
            return
        detail: dict = {"container": svc.container_id, "dry_run": self.dry_run}
        if not self.dry_run:
            result = self.run_docker(["docker", "restart", svc.container_id])
            detail["ok"] = result.returncode == 0
            if result.returncode != 0:
                detail["error"] = result.stderr.decode("utf-8", "replace").strip()[-200:]
            svc.expected_restart = result.returncode == 0
        self.log.emit("restart", service=svc.name, cause=fault.kind, detail=detail)
        fault.restarted_at = now
        svc.last_restart_at = now
        svc.holdoff_until = now + timedelta(seconds=COLD_START_S)
        svc.failures = 0
        self.dirty = True

    def _close(self, svc: _Service, now: datetime, *, by: str | None = None) -> None:
        fault = svc.fault
        if fault is None:
            return
        detail: dict = {"open_s": round(_seconds(now - fault.opened_at))}
        if by is not None:
            detail["by"] = by
        self.log.emit("fault_close", service=svc.name, cause=fault.kind, detail=detail)
        svc.fault = None
        svc.failures = 0
        if by is None:
            svc.last_close_at = now
        self.dirty = True

    def _crash_loop(self, svc: _Service, now: datetime, detail: dict) -> None:
        if svc.crash_escalated or (svc.fault is not None and svc.fault.escalated):
            return
        svc.crash_escalated = True
        self._escalate(svc.name, "crash_loop", detail)

    def _escalate(self, service: str, cause: str, detail: dict) -> None:
        """Write the fault marker, raise the toast and log it; dry-run only logs."""
        detail = dict(detail)
        if self.dry_run:
            detail["dry_run"] = True
        else:
            marker = {
                "v": 1,
                "at": format_utc(self.seams.clock()),
                "service": service,
                "cause": cause,
            }
            _write_atomic(self.fault_path, (json.dumps(marker) + "\n").encode("utf-8"))
            try:
                self.seams.toast(
                    TOAST_TITLE,
                    f"{service}: {cause}. The watch will not restart it again; "
                    f"see {self.fault_path}.",
                )
                detail["toast"] = "shown"
            except ToastError as exc:
                detail["toast"] = f"failed: {_error_text(exc)}"
        self.log.emit("fault_escalated", service=service, cause=cause, detail=detail)
        self.dirty = True

    def _act(self, now: datetime) -> None:
        """Restart what is now allowed, and escalate what has been open too long."""
        for svc in self.services.values():
            fault = svc.fault
            if fault is None or self._suppressed(svc.name):
                continue
            self._try_restart(svc, now)
            if fault.escalated:
                continue
            since = fault.restarted_at or fault.opened_at
            if _seconds(now - since) >= ESCALATE_AFTER_S:
                fault.escalated = True
                trigger = "open_after_restart" if fault.restarted_at else "open_unrestarted"
                self._escalate(svc.name, fault.kind, {"trigger": trigger})

    # --- Power and the clock fallback ---

    def _read_eventlog(self, now: datetime, since: datetime | None = None) -> bool:
        """Log the power events since the last read; False when the log cannot be read."""
        self.due["eventlog"] = now + timedelta(seconds=EVENTLOG_INTERVAL_S)
        if since is None:
            since = self.eventlog_read_at or now - timedelta(seconds=FIRST_READ_S)
        try:
            events = self.seams.read_events(since)
        except EventLogUnavailableError:
            return False
        for event in sorted(events, key=lambda e: (e.at, e.record_id)):
            seen = (
                self.eventlog_record is not None
                and event.record_id <= self.eventlog_record
                and self.eventlog_through is not None
                and event.at <= self.eventlog_through
            )
            if seen:
                continue
            self.log.emit(
                event.kind,
                at=event.at,
                detail={
                    "source": "eventlog",
                    "event_id": event.event_id,
                    "record_id": event.record_id,
                },
            )
            self.eventlog_record = max(self.eventlog_record or 0, event.record_id)
            if self.eventlog_through is None or event.at > self.eventlog_through:
                self.eventlog_through = event.at
        self.eventlog_read_at = now
        self.dirty = True
        return True

    def _clock_gap(
        self, before: tuple[datetime, HostClock], after: tuple[datetime, HostClock]
    ) -> list[tuple[str, datetime, dict]]:
        """The power events the host clock implies between two readings."""
        was, old = before
        now, new = after
        if (
            old.boot_at is not None
            and new.boot_at is not None
            and abs(_seconds(new.boot_at - old.boot_at)) > BOOT_TOLERANCE_S
        ):
            return [("boot", new.boot_at, {"source": "clock"})]
        if old.unbiased_s is None or new.unbiased_s is None:
            return []
        awake = new.unbiased_s - old.unbiased_s
        asleep = _seconds(now - was) - awake
        if asleep <= SLEEP_GAP_S:
            return []
        detail = {"source": "clock", "asleep_s": round(asleep)}
        return [
            ("power_sleep", was + timedelta(seconds=max(awake, 0.0)), detail),
            ("power_wake", now, detail),
        ]

    def _check_gap(
        self, before: tuple[datetime, HostClock] | None, after: tuple[datetime, HostClock]
    ) -> None:
        """Read the event log at a gap; log the clock's view only when the log refuses."""
        if before is None:
            return
        implied = self._clock_gap(before, after)
        if not implied or self._read_eventlog(after[0]):
            return
        for kind, at, detail in implied:
            self.log.emit(kind, at=at, detail=detail)

    # --- The loop ---

    def start(self) -> None:
        """Log `watch_start`, catch up on power events and markers, and schedule the probes."""
        now = self.seams.clock()
        self._restore(self._load_state())
        reading = self.seams.host_clock()
        self._start_grace(now)
        self.log.emit(
            "watch_start",
            detail={
                "unbiased_s": reading.unbiased_s,
                "boot_at": None if reading.boot_at is None else format_utc(reading.boot_at),
                "dry_run": self.dry_run,
                "project": self.project,
            },
        )
        since = self.eventlog_read_at
        if since is None:
            since = reading.boot_at or now - timedelta(seconds=FIRST_READ_S)
        if not self._read_eventlog(now, since) and self.heartbeat is not None:
            for kind, at, detail in self._clock_gap(self.heartbeat, (now, reading)):
                self.log.emit(kind, at=at, detail=detail)
        self.last_reading = (now, reading)
        self.heartbeat = (now, reading)
        self._check_markers(now)
        for name in ("inspect", "health", "forward"):
            self.due[name] = now
        self.due["heartbeat"] = now + timedelta(seconds=HEARTBEAT_INTERVAL_S)
        self._save_state()

    def _due(self, name: str, now: datetime, interval_s: int) -> bool:
        if now < self.due[name] - timedelta(seconds=DUE_SLACK_S):
            return False
        self.due[name] = now + timedelta(seconds=interval_s)
        return True

    def tick(self) -> None:
        """One pass: clock and markers, then whatever probes are due, then restarts."""
        now = self.seams.clock()
        reading = self.seams.host_clock()
        before, self.last_reading = self.last_reading, (now, reading)
        self._check_gap(before, (now, reading))
        self._check_markers(now)
        if now >= self.due["eventlog"] - timedelta(seconds=DUE_SLACK_S):
            self._read_eventlog(now)
        if self._due("inspect", now, INSPECT_INTERVAL_S):
            self._inspect_all(now)
        if self._due("health", now, HEALTH_INTERVAL_S):
            self._probe_health(now)
        if self._due("forward", now, FORWARD_INTERVAL_S):
            self._probe_forward(now)
        self._act(now)
        if self._due("heartbeat", now, HEARTBEAT_INTERVAL_S):
            self.heartbeat = (now, reading)
            self.log.emit(
                "heartbeat",
                detail={
                    "unbiased_s": reading.unbiased_s,
                    "boot_at": None if reading.boot_at is None else format_utc(reading.boot_at),
                },
            )
            self.dirty = True
        if self.dirty:
            self._save_state()

    def run(self, *, max_ticks: int | None = None) -> int:
        """Tick every 15 s until stopped; `max_ticks` ends the loop for `--once` and tests."""
        ticks = 0
        while True:
            self.tick()
            ticks += 1
            if max_ticks is not None and ticks >= max_ticks:
                return 0
            self.seams.sleep(TICK_S)


def run_watch(
    root: str | Path,
    project: str,
    *,
    dry_run: bool = False,
    once: bool = False,
    test_toast: bool = False,
    seams: Seams | None = None,
    services: Sequence[str] = DEFAULT_SERVICES,
    health_url: str = DEFAULT_HEALTH_URL,
    max_ticks: int | None = None,
) -> int:
    """`instance.py health-watch`: the exit code for `root`'s watch over compose `project`.

    0 on a clean stop, 2 when another watch holds the lock. `test_toast` raises one toast and
    returns 0, or 1 with the toaster's error on stderr; it takes no lock and writes no event.
    `once` runs a single tick.
    """
    seams = seams if seams is not None else default_seams()
    if test_toast:
        try:
            seams.toast(TOAST_TITLE, "A test notification from the MIST health watch.")
        except ToastError as exc:
            print(f"health-watch: the toast could not be shown: {exc}", file=sys.stderr)
            return 1
        return 0
    lock_path = Path(root) / "ops" / "health-watch" / "lock"
    try:
        handle = seams.lock(lock_path)
    except LockHeldError as exc:
        print(f"health-watch: {exc}; exiting", file=sys.stderr)
        return 2
    try:
        watch = HealthWatch(
            Path(root),
            project,
            seams,
            dry_run=dry_run,
            services=services,
            health_url=health_url,
        )
        watch.start()
        return watch.run(max_ticks=1 if once else max_ticks)
    except KeyboardInterrupt:
        return 0
    finally:
        close = getattr(handle, "close", None)
        if close is not None:
            close()
