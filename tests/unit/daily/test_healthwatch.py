"""Tests for the host health watch, `scripts/daily/healthwatch.py`, and its sign-in task.

The watch runs against injected seams: a clock whose `sleep` advances it, a Docker runner that
answers `ps`, `inspect`, `port` and `restart` from an in-memory table, an HTTP getter, a TLS
prober, an event-log reader, a host clock, a lock and a toaster. Nothing runs Docker, opens a
socket or sleeps. Addresses are documentation addresses (192.0.2.0/24), container ids and times
are made up, and the `wevtutil` XML is written from the documented event schema.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import uuid
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from scripts.daily import healthwatch as hw

REPO_ROOT = Path(__file__).resolve().parents[3]
DAILY_SCRIPTS = REPO_ROOT / "scripts" / "daily"
HEALTHWATCH = DAILY_SCRIPTS / "healthwatch.py"

T0 = datetime(2026, 12, 1, 9, 0, 0, tzinfo=UTC)
PROJECT = "mist-daily"
BACKEND = "mist-backend"
NEO4J = "mist-neo4j"
LLM = "mist-llm"
FORWARD = "mist-device-forward"
BOOT = datetime(2026, 12, 1, 7, 0, 0, tzinfo=UTC)
TICK = 15
MINUTE = 60
LINE_KEYS = {"v", "id", "at", "kind", "service", "cause", "detail"}
AT_PATTERN = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
HEALTHY_BODY = json.dumps({"status": "healthy", "checks": {}}).encode()
TASK_DEAD_BODY = json.dumps(
    {"status": "degraded", "checks": {"capabilities": {"status": "down", "reason": "task_dead"}}}
).encode()


def docker_time(moment: datetime) -> str:
    """Docker's `StartedAt`, with nanoseconds."""
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.") + "123456789Z"


@dataclass
class Container:
    id: str
    started_at: datetime
    health: str | None = "healthy"
    running: bool = True
    restart_count: int = 0


class FakeClock:
    def __init__(self, now: datetime = T0) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class FakeDocker:
    """Answers the watch's four Docker commands from `containers`, keyed by service."""

    def __init__(self, clock: FakeClock, containers: dict[str, Container]) -> None:
        self.clock = clock
        self.containers = containers
        self.argvs: list[list[str]] = []
        self.port_line = "192.0.2.10:8443\n"

    def by_id(self, container_id: str) -> Container | None:
        return next((c for c in self.containers.values() if c.id == container_id), None)

    def __call__(self, argv):
        argv = list(argv)
        self.argvs.append(argv)
        if argv[:3] == ["docker", "ps", "-q"]:
            project = argv[4].removeprefix("label=com.docker.compose.project=")
            service = argv[6].removeprefix("label=com.docker.compose.service=")
            found = self.containers.get(service) if project == PROJECT else None
            return hw.CommandResult(0, b"" if found is None else f"{found.id}\n".encode())
        if argv[:2] == ["docker", "inspect"]:
            found = self.by_id(argv[2])
            if found is None:
                return hw.CommandResult(1, b"[]", b"No such object")
            state = {
                "Running": found.running,
                "Restarting": False,
                "StartedAt": docker_time(found.started_at),
            }
            if found.health is not None:
                state["Health"] = {"Status": found.health}
            body = [{"Id": found.id, "RestartCount": found.restart_count, "State": state}]
            return hw.CommandResult(0, json.dumps(body).encode())
        if argv[:2] == ["docker", "restart"]:
            found = self.by_id(argv[2])
            found.started_at = self.clock()
            if found.health is not None:
                found.health = "starting"
            return hw.CommandResult(0, f"{found.id}\n".encode())
        if argv[:2] == ["docker", "port"]:
            return hw.CommandResult(0, self.port_line.encode())
        raise AssertionError(f"unexpected argv {argv}")

    def restarts(self) -> list[list[str]]:
        return [argv for argv in self.argvs if argv[:2] == ["docker", "restart"]]


@dataclass
class Rig:
    root: Path
    clock: FakeClock = field(default_factory=FakeClock)
    docker: FakeDocker | None = None
    http_ok: bool = True
    body: bytes = HEALTHY_BODY
    tls_ok: bool = True
    tls_calls: list = field(default_factory=list)
    events: list | Exception = field(default_factory=list)
    event_reads: list = field(default_factory=list)
    unbiased: float = 1000.0
    boot_at: datetime = BOOT
    toasts: list = field(default_factory=list)
    toast_error: str | None = None
    lock_held: bool = False

    def __post_init__(self) -> None:
        if self.docker is None:
            old = T0 - timedelta(hours=1)
            self.docker = FakeDocker(
                self.clock,
                {
                    BACKEND: Container("b0000001", old),
                    NEO4J: Container("n0000001", old),
                    LLM: Container("l0000001", old),
                },
            )

    def http_get(self, url: str, timeout: float) -> bytes:
        assert url == "http://127.0.0.1:8001/health"
        assert timeout == 5
        if not self.http_ok:
            raise ConnectionRefusedError("connection refused")
        return self.body

    def tls_probe(self, host: str, port: int, timeout: float) -> None:
        self.tls_calls.append((host, port, timeout))
        if not self.tls_ok:
            raise ConnectionResetError("reset by peer")

    def read_events(self, since: datetime):
        self.event_reads.append(since)
        if isinstance(self.events, Exception):
            raise self.events
        return list(self.events)

    def host_clock(self) -> hw.HostClock:
        return hw.HostClock(unbiased_s=self.unbiased, boot_at=self.boot_at)

    def lock(self, path: Path) -> object:
        if self.lock_held:
            raise hw.LockHeldError(f"another health watch holds {path}")
        return object()

    def toast(self, title: str, message: str) -> None:
        self.toasts.append((title, message))
        if self.toast_error is not None:
            raise hw.ToastError(self.toast_error)

    def sleep(self, seconds: float) -> None:
        self.clock.sleep(seconds)
        self.unbiased += seconds

    def seams(self) -> hw.Seams:
        return hw.Seams(
            clock=self.clock,
            sleep=self.sleep,
            http_get=self.http_get,
            runner=self.docker,
            tls_probe=self.tls_probe,
            read_events=self.read_events,
            host_clock=self.host_clock,
            lock=self.lock,
            toast=self.toast,
        )

    def watch(self, **kwargs) -> hw.HealthWatch:
        watch = hw.HealthWatch(self.root, PROJECT, self.seams(), **kwargs)
        watch.start()
        return watch

    def run(self, watch: hw.HealthWatch, seconds: int) -> None:
        """Tick every 15 s for `seconds`, starting now."""
        for _ in range(seconds // TICK):
            watch.tick()
            self.sleep(TICK)

    @property
    def ops(self) -> Path:
        return self.root / "ops"

    def lines(self) -> list[dict]:
        return read_lines(self.root)


def read_lines(root: Path) -> list[dict]:
    """Every line the watch wrote, each checked against the Interfaces schema."""
    records = []
    for path in sorted((root / "ops" / "health-watch").glob("events-*.jsonl")):
        assert re.fullmatch(r"events-\d{4}-\d\d\.jsonl", path.name)
        text = path.read_text(encoding="utf-8")
        assert text.endswith("\n")
        for line in text.splitlines(keepends=True):
            assert line.endswith("\n")
            record = json.loads(line)
            assert set(record) == LINE_KEYS, record
            assert record["v"] == 1
            assert uuid.UUID(record["id"]).version == 4
            assert AT_PATTERN.fullmatch(record["at"]), record
            assert record["kind"] in hw.KINDS, record
            assert record["service"] is None or isinstance(record["service"], str)
            assert record["cause"] is None or isinstance(record["cause"], str)
            assert isinstance(record["detail"], dict)
            records.append(record)
    return records


def kinds(records: list[dict], *wanted: str) -> list[dict]:
    return [r for r in records if r["kind"] in wanted]


@pytest.fixture
def rig(tmp_path) -> Rig:
    root = tmp_path / "daily"
    (root / "ops").mkdir(parents=True)
    return Rig(root)


def past_grace(rig: Rig) -> hw.HealthWatch:
    """A watch started at T0 and run healthy through the 5-minute grace after `up`."""
    watch = rig.watch()
    rig.run(watch, 5 * MINUTE)
    return watch


# --- Module rules ----------------------------------------------------------------------------


def test_healthwatch_imports_only_the_standard_library():
    tree = ast.parse(HEALTHWATCH.read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append("." * node.level + (node.module or ""))
    outside = [name for name in imported if name.split(".")[0] not in sys.stdlib_module_names]
    assert outside == []
    # The guard is loaded by path from beside the file, as `instance.py` loads it.
    assert hw.volume_safety.__file__ == str(DAILY_SCRIPTS / "volume_safety.py")


def test_the_event_kinds_are_the_interfaces_list():
    assert {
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
    } == hw.KINDS


def test_an_unknown_kind_is_refused(rig):
    writer = hw.EventWriter(rig.ops / "health-watch", rig.clock, lambda: str(uuid.uuid4()))
    with pytest.raises(ValueError):
        writer.emit("fault_opened")


def test_lines_go_to_the_month_file_of_the_write_time(rig):
    writer = hw.EventWriter(rig.ops / "health-watch", rig.clock, lambda: str(uuid.uuid4()))
    writer.emit("heartbeat", at=T0 - timedelta(days=40))
    rig.clock.now = datetime(2027, 1, 1, 0, 0, 1, tzinfo=UTC)
    writer.emit("heartbeat")
    names = sorted(p.name for p in (rig.ops / "health-watch").iterdir())
    assert names == ["events-2026-12.jsonl", "events-2027-01.jsonl"]
    assert [r["at"] for r in rig.lines()] == ["2026-10-22T09:00:00Z", "2027-01-01T00:00:01Z"]


# --- Start, heartbeats and the clock fallback ------------------------------------------------


def test_watch_start_detail_carries_both_host_clock_readings(rig):
    rig.watch()
    (start,) = kinds(rig.lines(), "watch_start")
    assert start["detail"]["unbiased_s"] == 1000.0
    assert start["detail"]["boot_at"] == "2026-12-01T07:00:00Z"
    assert start["at"] == "2026-12-01T09:00:00Z"


def test_heartbeats_come_every_5_minutes(rig):
    watch = rig.watch()
    rig.run(watch, 16 * MINUTE)
    beats = [r["at"] for r in kinds(rig.lines(), "heartbeat")]
    assert beats == ["2026-12-01T09:05:00Z", "2026-12-01T09:10:00Z", "2026-12-01T09:15:00Z"]
    state = json.loads((rig.ops / "health-watch" / "state.json").read_text(encoding="utf-8"))
    assert state["heartbeat"]["at"] == "2026-12-01T09:15:00Z"


def test_without_the_event_log_a_gap_the_unbiased_clock_slept_through_is_power_sleep(rig):
    rig.events = hw.EventLogUnavailableError("access denied")
    watch = rig.watch()
    rig.run(watch, MINUTE)
    # Two hours of wall time pass while the unbiased clock advances 15 seconds.
    rig.clock.now += timedelta(hours=2)
    rig.unbiased += 15
    watch.tick()
    (sleep,) = kinds(rig.lines(), "power_sleep")
    (wake,) = kinds(rig.lines(), "power_wake")
    assert sleep["detail"]["source"] == "clock"
    # The last tick read 09:00:45, and 30 s of the gap were awake.
    assert sleep["at"] == "2026-12-01T09:01:15Z"
    assert wake["at"] == "2026-12-01T11:01:00Z"
    assert kinds(rig.lines(), "boot") == []


def test_without_the_event_log_a_changed_boot_time_across_a_restart_is_boot(rig):
    rig.events = hw.EventLogUnavailableError("access denied")
    rig.run(rig.watch(), 6 * MINUTE)
    # The next sign-in, after a power-off: a new boot, and the unbiased clock restarted.
    rig.clock.now += timedelta(hours=10)
    rig.boot_at = rig.clock.now - timedelta(minutes=2)
    rig.unbiased = 100.0
    rig.watch()
    (boot,) = kinds(rig.lines(), "boot")
    assert boot["at"] == "2026-12-01T19:04:00Z"
    assert boot["detail"]["source"] == "clock"
    assert kinds(rig.lines(), "power_sleep") == []


def test_without_the_event_log_a_sleep_while_signed_out_is_found_at_the_next_start(rig):
    rig.events = hw.EventLogUnavailableError("access denied")
    rig.run(rig.watch(), 6 * MINUTE)
    rig.clock.now += timedelta(hours=3)
    rig.unbiased += 600
    rig.watch()
    assert len(kinds(rig.lines(), "power_sleep")) == 1


def test_with_the_event_log_the_clock_fallback_stays_silent(rig):
    watch = rig.watch()
    rig.run(watch, MINUTE)
    rig.clock.now += timedelta(hours=2)
    rig.unbiased += 15
    watch.tick()
    # The gap sends the watch to the event log at once, which had nothing.
    assert kinds(rig.lines(), "power_sleep", "power_wake", "boot") == []
    assert len(rig.event_reads) == 2


# --- The event log ----------------------------------------------------------------------------

EVENT_NS = "http://schemas.microsoft.com/win/2004/08/events/event"


def event_xml(provider: str, event_id: int, record_id: int, at: str) -> str:
    return (
        f"<Event xmlns='{EVENT_NS}'><System>"
        f"<Provider Name='{provider}' Guid='{{00000000-0000-0000-0000-000000000000}}'/>"
        f"<EventID Qualifiers='0'>{event_id}</EventID><Version>0</Version><Level>4</Level>"
        f"<TimeCreated SystemTime='{at}'/><EventRecordID>{record_id}</EventRecordID>"
        "<Channel>System</Channel><Computer>host.example</Computer></System>"
        "<EventData><Data Name='UserSid'>S-1-5-21-0-0-0-1001</Data></EventData></Event>"
    )


WEVTUTIL_FIXTURE = (
    "<Events>"
    + event_xml("Microsoft-Windows-Kernel-Power", 42, 101, "2026-11-30T22:00:01.1234567Z")
    + event_xml("Microsoft-Windows-Power-Troubleshooter", 1, 102, "2026-12-01T06:30:00.5Z")
    + event_xml("EventLog", 6005, 103, "2026-12-01T06:31:00.0000000Z")
    + event_xml("EventLog", 6006, 104, "2026-12-01T06:32:00.0000000Z")
    + event_xml("EventLog", 6008, 105, "2026-12-01T06:33:00.0000000Z")
    + event_xml("Microsoft-Windows-Kernel-Power", 41, 106, "2026-12-01T06:34:00.0000000Z")
    + event_xml("User32", 1074, 107, "2026-12-01T06:35:00.0000000Z")
    + event_xml("Microsoft-Windows-Winlogon", 7001, 108, "2026-12-01T06:36:00.0000000Z")
    + event_xml("Microsoft-Windows-Winlogon", 7002, 109, "2026-12-01T06:37:00.0000000Z")
    # Event id 1 from another provider is not a wake.
    + event_xml("Microsoft-Windows-Something-Else", 1, 110, "2026-12-01T06:38:00.0000000Z")
    + "</Events>"
)


def test_wevtutil_xml_parses_into_the_jsonl_kinds():
    events = hw.parse_wevtutil_xml(WEVTUTIL_FIXTURE)
    assert [(e.kind, e.event_id, e.record_id) for e in events] == [
        ("power_sleep", 42, 101),
        ("power_wake", 1, 102),
        ("boot", 6005, 103),
        ("shutdown_clean", 6006, 104),
        ("shutdown_unexpected", 6008, 105),
        ("shutdown_unexpected", 41, 106),
        ("shutdown_clean", 1074, 107),
        ("signin", 7001, 108),
        ("signout", 7002, 109),
    ]
    assert events[0].at == datetime(2026, 11, 30, 22, 0, 1, 123456, tzinfo=UTC)
    assert hw.parse_wevtutil_xml("") == []
    with pytest.raises(hw.EventLogUnavailableError):
        hw.parse_wevtutil_xml("<Events><Event")


def test_the_wevtutil_query_names_every_event_id_since_a_time():
    query = hw.power_query(datetime(2026, 12, 1, 8, 0, tzinfo=UTC))
    for event_id in (42, 1, 6005, 6006, 6008, 41, 1074, 7001, 7002):
        assert f"EventID={event_id}" in query
    assert "TimeCreated[@SystemTime>='2026-12-01T08:00:00.000Z']" in query


def test_event_log_events_are_logged_once_with_their_own_time_and_no_user_data(rig):
    rig.events = hw.parse_wevtutil_xml(WEVTUTIL_FIXTURE)
    watch = rig.watch()
    rig.run(watch, 61 * MINUTE)
    power = kinds(
        rig.lines(),
        "power_sleep",
        "power_wake",
        "boot",
        "shutdown_clean",
        "shutdown_unexpected",
        "signin",
        "signout",
    )
    # Read at start and again an hour later; the second read finds nothing new.
    assert len(rig.event_reads) == 2
    assert len(power) == 9
    assert power[0]["at"] == "2026-11-30T22:00:01Z"
    assert power[0]["detail"] == {"source": "eventlog", "event_id": 42, "record_id": 101}
    assert "S-1-5" not in json.dumps(rig.lines())


# --- Faults and restarts ---------------------------------------------------------------------


def test_a_wedged_backend_is_found_after_3_failed_probes_and_restarted_once(rig):
    watch = past_grace(rig)
    rig.http_ok = False
    rig.run(watch, 2 * TICK)
    assert kinds(rig.lines(), "fault_open") == []
    assert len(kinds(rig.lines(), "probe_fail")) == 2
    rig.run(watch, TICK)
    (opened,) = kinds(rig.lines(), "fault_open")
    assert (opened["service"], opened["cause"]) == (BACKEND, "backend_wedged")
    (restart,) = kinds(rig.lines(), "restart")
    assert (restart["service"], restart["cause"]) == (BACKEND, "backend_wedged")
    assert rig.docker.restarts() == [["docker", "restart", "b0000001"]]
    rig.run(watch, 5 * MINUTE)
    assert len(rig.docker.restarts()) == 1


@pytest.mark.parametrize(
    ("health", "age"),
    [("starting", timedelta(hours=1)), ("healthy", timedelta(minutes=1))],
    ids=["docker-health-starting", "started-under-6-minutes"],
)
def test_no_fault_opens_on_a_starting_container(rig, health, age):
    backend = rig.docker.containers[BACKEND]
    backend.health = health
    backend.started_at = T0 - age
    rig.http_ok = False
    watch = rig.watch()
    rig.run(watch, 4 * MINUTE + TICK)
    assert kinds(rig.lines(), "fault_open", "restart", "probe_fail") == []


def test_after_its_own_restart_no_new_fault_opens_within_the_bound_and_it_closes_when_healthy(
    rig,
):
    watch = past_grace(rig)
    rig.http_ok = False
    rig.run(watch, 3 * TICK)
    restarted = rig.clock.now - timedelta(seconds=TICK)
    # Docker health would read healthy early; the cold-start bound alone holds the watch off.
    rig.docker.containers[BACKEND].health = "healthy"
    rig.run(watch, 5 * MINUTE + 30)
    assert len(kinds(rig.lines(), "fault_open")) == 1
    assert len(kinds(rig.lines(), "probe_fail")) == 3
    assert rig.clock.now - restarted < timedelta(minutes=6)
    rig.http_ok = True
    rig.run(watch, TICK)
    (closed,) = kinds(rig.lines(), "fault_close")
    assert (closed["service"], closed["cause"]) == (BACKEND, "backend_wedged")
    assert len(rig.docker.restarts()) == 1
    assert kinds(rig.lines(), "fault_escalated") == []
    assert not (rig.ops / "health-watch" / "fault").exists()


def test_a_fault_still_open_10_minutes_after_its_restart_escalates_without_a_second_restart(rig):
    watch = past_grace(rig)
    rig.http_ok = False
    rig.run(watch, 3 * TICK)
    restarted = rig.clock.now - timedelta(seconds=TICK)
    rig.docker.containers[BACKEND].health = "healthy"
    rig.run(watch, 10 * MINUTE - 2 * TICK)
    assert kinds(rig.lines(), "fault_escalated") == []
    rig.run(watch, 2 * TICK)
    (escalated,) = kinds(rig.lines(), "fault_escalated")
    assert (escalated["service"], escalated["cause"]) == (BACKEND, "backend_wedged")
    assert escalated["at"] == hw.format_utc(restarted + timedelta(minutes=10))
    marker = json.loads((rig.ops / "health-watch" / "fault").read_text(encoding="utf-8"))
    assert (marker["service"], marker["cause"]) == (BACKEND, "backend_wedged")
    assert len(rig.toasts) == 1
    assert BACKEND in rig.toasts[0][1]
    rig.run(watch, 15 * MINUTE)
    assert len(rig.docker.restarts()) == 1
    assert len(rig.toasts) == 1


def test_a_failed_toast_is_recorded_on_the_escalation(rig):
    rig.toast_error = "no notifier"
    watch = past_grace(rig)
    rig.http_ok = False
    rig.docker.containers[BACKEND].health = "healthy"
    rig.run(watch, 11 * MINUTE)
    (escalated,) = kinds(rig.lines(), "fault_escalated")
    assert escalated["detail"]["toast"] == "failed: no notifier"


def test_the_same_service_faulting_again_within_10_minutes_of_a_close_escalates_unrestarted(rig):
    watch = past_grace(rig)
    rig.http_ok = False
    rig.run(watch, 3 * TICK)
    rig.docker.containers[BACKEND].health = "healthy"
    rig.http_ok = True
    rig.run(watch, MINUTE)
    assert len(kinds(rig.lines(), "fault_close")) == 1
    # Past the cold-start bound, inside 10 minutes of the close.
    rig.run(watch, 5 * MINUTE)
    rig.http_ok = False
    rig.run(watch, 3 * TICK)
    assert len(kinds(rig.lines(), "fault_open")) == 2
    (escalated,) = kinds(rig.lines(), "fault_escalated")
    assert escalated["detail"]["trigger"] == "refault"
    assert len(rig.docker.restarts()) == 1
    assert len(rig.toasts) == 1


def test_docker_health_unhealthy_restarts_that_service(rig):
    watch = past_grace(rig)
    rig.docker.containers[NEO4J].health = "unhealthy"
    rig.run(watch, MINUTE)
    (opened,) = kinds(rig.lines(), "fault_open")
    assert (opened["service"], opened["cause"]) == (NEO4J, "mist-neo4j_unhealthy")
    assert rig.docker.restarts() == [["docker", "restart", "n0000001"]]
    rig.docker.containers[NEO4J].health = "healthy"
    rig.run(watch, MINUTE)
    (closed,) = kinds(rig.lines(), "fault_close")
    assert closed["service"] == NEO4J


def test_a_dead_alarm_task_restarts_the_backend(rig):
    watch = past_grace(rig)
    rig.body = TASK_DEAD_BODY
    rig.run(watch, TICK)
    (opened,) = kinds(rig.lines(), "fault_open")
    assert (opened["service"], opened["cause"]) == (BACKEND, "alarm_task_dead")
    assert rig.docker.restarts() == [["docker", "restart", "b0000001"]]
    rig.body = HEALTHY_BODY
    rig.run(watch, TICK)
    assert len(kinds(rig.lines(), "fault_close")) == 1


def test_the_device_link_is_probed_at_its_published_address_and_restarted_after_two_failures(
    rig,
):
    rig.docker.containers[FORWARD] = Container("f0000001", T0 - timedelta(hours=1), health=None)
    watch = past_grace(rig)
    assert rig.tls_calls[0] == ("192.0.2.10", 8443, 5)
    assert ["docker", "port", "f0000001", "8443/tcp"] in rig.docker.argvs
    rig.tls_ok = False
    rig.run(watch, MINUTE)
    assert kinds(rig.lines(), "fault_open") == []
    rig.run(watch, MINUTE)
    (opened,) = kinds(rig.lines(), "fault_open")
    assert (opened["service"], opened["cause"]) == (FORWARD, "device_link_down")
    assert rig.docker.restarts() == [["docker", "restart", "f0000001"]]


def test_the_device_link_is_not_probed_without_a_forwarder(rig):
    rig.run(rig.watch(), 6 * MINUTE)
    assert rig.tls_calls == []


# --- Restarts the watch did not make, and crash loops ----------------------------------------


def test_a_started_at_change_the_watch_did_not_cause_is_a_docker_container_restart(rig):
    watch = past_grace(rig)
    rig.docker.containers[NEO4J].started_at = rig.clock.now
    rig.docker.containers[NEO4J].restart_count = 1
    rig.run(watch, MINUTE)
    (event,) = kinds(rig.lines(), "container_restart")
    assert (event["service"], event["cause"]) == (NEO4J, "docker")
    assert event["detail"]["restart_count"] == 1
    assert kinds(rig.lines(), "fault_escalated", "restart") == []


def test_the_watch_s_own_restart_is_not_logged_as_a_docker_restart(rig):
    watch = past_grace(rig)
    rig.http_ok = False
    rig.run(watch, 3 * TICK)
    rig.run(watch, 2 * MINUTE)
    assert kinds(rig.lines(), "container_restart") == []


def test_a_second_docker_restart_within_10_minutes_escalates_as_a_crash_loop(rig):
    watch = past_grace(rig)
    rig.docker.containers[NEO4J].started_at = rig.clock.now
    rig.run(watch, 4 * MINUTE)
    rig.docker.containers[NEO4J].started_at = rig.clock.now
    rig.run(watch, MINUTE)
    assert len(kinds(rig.lines(), "container_restart")) == 2
    (escalated,) = kinds(rig.lines(), "fault_escalated")
    assert (escalated["service"], escalated["cause"]) == (NEO4J, "crash_loop")
    assert rig.docker.restarts() == []
    assert len(rig.toasts) == 1
    assert (rig.ops / "health-watch" / "fault").exists()


def test_a_service_starting_for_over_10_minutes_since_healthy_escalates_as_a_crash_loop(rig):
    watch = past_grace(rig)
    rig.docker.containers[NEO4J].health = "starting"
    rig.run(watch, 10 * MINUTE)
    assert kinds(rig.lines(), "fault_escalated") == []
    rig.run(watch, MINUTE)
    (escalated,) = kinds(rig.lines(), "fault_escalated")
    assert (escalated["service"], escalated["cause"]) == (NEO4J, "crash_loop")
    assert kinds(rig.lines(), "fault_open", "restart") == []
    rig.run(watch, 10 * MINUTE)
    assert len(kinds(rig.lines(), "fault_escalated")) == 1


# --- Suppression -----------------------------------------------------------------------------


def write_yield(rig: Rig, reason: str | None) -> None:
    payload = {"v": 1, "since": "2026-12-01T09:00:00Z", "by": "watcher"}
    if reason is not None:
        payload["reason"] = reason
    (rig.ops / "gpu-yielded").write_text(json.dumps(payload) + "\n", encoding="utf-8")


def test_gpu_yielded_suppresses_every_mist_llm_action(rig):
    watch = past_grace(rig)
    write_yield(rig, "training")
    rig.docker.containers[LLM].health = "unhealthy"
    rig.docker.containers[LLM].started_at = rig.clock.now
    rig.run(watch, 12 * MINUTE)
    assert kinds(rig.lines(), "fault_open", "restart", "container_restart", "fault_escalated") == []
    (start,) = kinds(rig.lines(), "yield_start")
    assert start["detail"]["reason"] == "training"
    # Other services are still watched.
    rig.docker.containers[NEO4J].health = "unhealthy"
    rig.run(watch, MINUTE)
    assert [r["service"] for r in kinds(rig.lines(), "fault_open")] == [NEO4J]


def test_yield_start_and_end_are_logged_with_the_reason_and_game_is_the_default(rig):
    watch = past_grace(rig)
    write_yield(rig, None)
    rig.run(watch, TICK)
    (rig.ops / "gpu-yielded").unlink()
    rig.run(watch, TICK)
    write_yield(rig, "training")
    rig.run(watch, TICK)
    (rig.ops / "gpu-yielded").unlink()
    rig.run(watch, TICK)
    events = kinds(rig.lines(), "yield_start", "yield_end")
    assert [(r["kind"], r["detail"]["reason"]) for r in events] == [
        ("yield_start", "game"),
        ("yield_end", "game"),
        ("yield_start", "training"),
        ("yield_end", "training"),
    ]


def test_a_yield_that_began_before_the_watch_is_logged_once(rig):
    write_yield(rig, "game")
    rig.run(rig.watch(), MINUTE)
    rig.run(rig.watch(), MINUTE)
    assert len(kinds(rig.lines(), "yield_start")) == 1


@pytest.mark.parametrize(
    ("marker", "start", "end"),
    [
        ("operator-stop", "operator_stop", "operator_start"),
        ("maintenance", "maintenance_start", "maintenance_end"),
    ],
)
def test_operator_stop_and_maintenance_suppress_all_action(rig, marker, start, end):
    watch = past_grace(rig)
    (rig.ops / marker).write_text("", encoding="utf-8")
    rig.http_ok = False
    rig.docker.containers[NEO4J].health = "unhealthy"
    rig.docker.containers[LLM].started_at = rig.clock.now
    rig.run(watch, 15 * MINUTE)
    assert kinds(rig.lines(), "probe_fail", "fault_open", "restart", "fault_escalated") == []
    assert kinds(rig.lines(), "container_restart") == []
    assert len(kinds(rig.lines(), start)) == 1
    (rig.ops / marker).unlink()
    rig.run(watch, TICK)
    assert len(kinds(rig.lines(), end)) == 1


def test_the_first_5_minutes_after_up_restart_nothing(rig):
    rig.http_ok = False
    watch = rig.watch()
    rig.run(watch, 5 * MINUTE)
    assert len(kinds(rig.lines(), "fault_open")) == 1
    assert rig.docker.restarts() == []
    rig.run(watch, TICK)
    assert rig.docker.restarts() == [["docker", "restart", "b0000001"]]
    assert kinds(rig.lines(), "restart")[0]["at"] == "2026-12-01T09:05:00Z"


def test_the_end_of_an_operator_stop_starts_the_5_minute_grace(rig):
    (rig.ops / "operator-stop").write_text("", encoding="utf-8")
    watch = rig.watch()
    rig.run(watch, 10 * MINUTE)
    (rig.ops / "operator-stop").unlink()
    rig.http_ok = False
    rig.run(watch, 5 * MINUTE)
    assert rig.docker.restarts() == []
    rig.run(watch, TICK)
    assert len(rig.docker.restarts()) == 1
    assert kinds(rig.lines(), "restart")[0]["at"] == "2026-12-01T09:15:00Z"


def test_dry_run_logs_and_never_restarts(rig):
    watch = rig.watch(dry_run=True)
    rig.run(watch, 5 * MINUTE)
    rig.http_ok = False
    rig.docker.containers[NEO4J].health = "unhealthy"
    rig.run(watch, 12 * MINUTE)
    restarts = kinds(rig.lines(), "restart")
    assert {r["service"] for r in restarts} == {BACKEND, NEO4J}
    assert all(r["detail"]["dry_run"] is True for r in restarts)
    assert rig.docker.restarts() == []
    assert rig.toasts == []
    assert not (rig.ops / "health-watch" / "fault").exists()


def test_the_restart_budget_survives_a_watch_restart(rig):
    watch = past_grace(rig)
    rig.http_ok = False
    rig.run(watch, 3 * TICK)
    assert len(rig.docker.restarts()) == 1
    # A new watch at 09:05:45, while the backend stays wedged. The first restart was at
    # 09:05:30, so the next is due at 09:15:30, though the new watch's fault opens at 09:12:00.
    rig.docker.containers[BACKEND].health = "healthy"
    other = rig.watch()
    rig.run(other, 9 * MINUTE + 30)
    assert len(kinds(rig.lines(), "fault_open")) == 2
    assert len(rig.docker.restarts()) == 1
    rig.run(other, 2 * TICK)
    assert len(rig.docker.restarts()) == 2
    assert kinds(rig.lines(), "restart")[1]["at"] == "2026-12-01T09:15:30Z"


# --- Docker argv rules -----------------------------------------------------------------------


def test_every_docker_argv_passes_the_volume_guard_and_finds_containers_by_label(rig, monkeypatch):
    checked = []
    original = hw.volume_safety.assert_volume_safe

    def guard(argv):
        checked.append(list(argv))
        original(argv)

    monkeypatch.setattr(hw.volume_safety, "assert_volume_safe", guard)
    rig.docker.containers[FORWARD] = Container("f0000001", T0 - timedelta(hours=1), health=None)
    watch = past_grace(rig)
    rig.http_ok = False
    rig.tls_ok = False
    rig.run(watch, 2 * MINUTE)
    assert rig.docker.restarts()
    assert checked == rig.docker.argvs
    services = {BACKEND, NEO4J, LLM, FORWARD}
    for argv in rig.docker.argvs:
        assert argv[0] == "docker"
        assert "compose" not in argv
        assert not any(token in ("-f", "--file", "-p", "--project-name") for token in argv)
        # A service name appears only inside a label filter, never as a container name.
        assert not services.intersection(argv)
        if argv[1] == "ps":
            assert argv[:5] == [
                "docker",
                "ps",
                "-q",
                "--filter",
                f"label=com.docker.compose.project={PROJECT}",
            ]
            assert argv[5] == "--filter"
            assert argv[6].removeprefix("label=com.docker.compose.service=") in services
            assert len(argv) == 7


def test_a_destructive_argv_is_refused_before_the_runner(rig):
    watch = rig.watch()
    before = len(rig.docker.argvs)
    with pytest.raises(hw.volume_safety.DestructiveCommandError):
        watch.run_docker(["docker", "volume", "rm", "neo4j-data"])
    assert len(rig.docker.argvs) == before


def test_the_source_names_no_fixed_container(rig):
    text = HEALTHWATCH.read_text(encoding="utf-8")
    assert "container_name" not in text
    assert "compose.yml" not in text
    assert '"docker", "compose"' not in text


# --- The CLI entry: lock, once, test toast ---------------------------------------------------


def test_a_second_watch_exits_2_on_the_lock(rig, capsys):
    rig.lock_held = True
    code = hw.run_watch(rig.root, PROJECT, seams=rig.seams(), max_ticks=1)
    assert code == 2
    assert "another health watch" in capsys.readouterr().err
    assert rig.lines() == []
    assert rig.docker.argvs == []


def test_a_second_watch_exits_2_on_the_real_lock(rig):
    held = hw.acquire_lock(rig.ops / "health-watch" / "lock")
    try:
        seams = replace(rig.seams(), lock=hw.acquire_lock)
        assert hw.run_watch(rig.root, PROJECT, seams=seams, max_ticks=1) == 2
    finally:
        held.close()
    seams = replace(rig.seams(), lock=hw.acquire_lock)
    assert hw.run_watch(rig.root, PROJECT, seams=seams, max_ticks=1) == 0


HOLDER = """
import importlib.util, sys, time
from pathlib import Path
spec = importlib.util.spec_from_file_location("healthwatch", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules["healthwatch"] = module
spec.loader.exec_module(module)
handle = module.acquire_lock(Path(sys.argv[2]))
print("held", flush=True)
time.sleep(120)
"""


def test_the_lock_is_released_when_its_holder_dies(tmp_path):
    lock = tmp_path / "ops" / "health-watch" / "lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(HEALTHWATCH), str(lock)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(hw.LockHeldError):
            hw.acquire_lock(lock)
    finally:
        holder.kill()
        holder.wait(timeout=30)
        holder.stdout.close()
    handle = hw.acquire_lock(lock)
    handle.close()


def test_once_runs_one_tick_and_exits_0(rig):
    code = hw.run_watch(rig.root, PROJECT, seams=rig.seams(), once=True)
    assert code == 0
    assert [r["kind"] for r in rig.lines()] == ["watch_start"]
    assert any(argv[1] == "inspect" for argv in rig.docker.argvs)


def test_test_toast_calls_the_toaster_once_and_exits_0(rig):
    assert hw.run_watch(rig.root, PROJECT, seams=rig.seams(), test_toast=True) == 0
    assert len(rig.toasts) == 1
    assert rig.docker.argvs == []


def test_test_toast_exits_1_with_the_toaster_s_error(rig, capsys):
    rig.toast_error = "the notification platform is unavailable"
    assert hw.run_watch(rig.root, PROJECT, seams=rig.seams(), test_toast=True) == 1
    assert len(rig.toasts) == 1
    assert "the notification platform is unavailable" in capsys.readouterr().err


def test_dry_run_reaches_the_watch_through_run_watch(rig):
    rig.http_ok = False
    code = hw.run_watch(rig.root, PROJECT, seams=rig.seams(), dry_run=True, max_ticks=40)
    assert code == 0
    assert rig.docker.restarts() == []
    assert kinds(rig.lines(), "restart")[0]["detail"]["dry_run"] is True


# --- The sign-in task scripts ----------------------------------------------------------------
#
# The runner has no PowerShell, so the scripts are checked by parsing their text, with the
# helpers `tests/unit/daily/test_gamewatch.py` uses for the watch task.

WINDOWS_DIR = REPO_ROOT / "deploy" / "daily" / "windows"
REGISTER = WINDOWS_DIR / "register-signin-task.ps1"
UNREGISTER = WINDOWS_DIR / "unregister-signin-task.ps1"
HEALTH_TASK = "MIST health watch"
INSTANCE_TASK = "MIST daily instance"
SETTINGS = (
    "-Settings (New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) "
    "-AllowStartIfOnBatteries -DontStopIfGoingOnBatteries)"
)


def ps_code(path: Path) -> str:
    """The script without comments, with each backtick line continuation joined."""
    text = re.sub(r"<#.*?#>", "", path.read_text(encoding="utf-8"), flags=re.S)
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    return re.sub(r"`\n\s*", " ", "\n".join(lines))


def ps_header(path: Path) -> str:
    match = re.search(r"<#(.*?)#>", path.read_text(encoding="utf-8"), re.S)
    assert match is not None
    return match.group(1)


def ps_statements(code: str, command: str) -> list[str]:
    return [line for line in code.splitlines() if re.search(rf"(?<![\w-]){command}\b", line)]


def balanced_group(text: str, start: int) -> str:
    """The text from the bracket at `start` to its matching close, outside quoted strings."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    stack: list[str] = []
    quote: str | None = None
    for index in range(start, len(text)):
        char = text[index]
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in "'\"":
            quote = char
        elif char in pairs:
            stack.append(pairs[char])
        elif char in pairs.values():
            assert stack and stack.pop() == char
            if not stack:
                return text[start : index + 1]
    raise AssertionError(f"no close for the bracket at {start}")


def if_blocks(code: str, condition: str) -> list[tuple[int, str]]:
    """Where each `if (<condition>) { ... }` in `code` starts, and its body."""
    blocks = []
    for match in re.finditer(rf"if \({re.escape(condition)}\) ", code):
        blocks.append((match.start(), balanced_group(code, code.index("{", match.end() - 1))))
    return blocks


def registration(code: str, name: str) -> str:
    calls = [
        call
        for call in ps_statements(code, "Register-ScheduledTask")
        if f"-TaskName '{name}'" in call
    ]
    assert len(calls) == 1, calls
    return calls[0]


def test_register_script_takes_the_health_watch_switch():
    code = ps_code(REGISTER)
    param = balanced_group(code, code.index("param("))
    assert re.search(r"\[switch\]\s*\$HealthWatch\b", param)


def test_the_health_task_runs_pythonw_health_watch_with_the_gaming_watch_settings():
    code = ps_code(REGISTER)
    call = registration(code, HEALTH_TASK)
    blocks = [body for _at, body in if_blocks(code, "$HealthWatch") if call in body]
    assert len(blocks) == 1
    block = blocks[0]
    assert f"schtasks.exe /query /tn '{HEALTH_TASK}'" in block
    assert (
        '$HealthArgument = \'"{0}/bin/instance.py" health-watch --root "{0}"\' -f $RootPath'
        in block
    )
    assert (
        "$HealthAction = New-ScheduledTaskAction -Execute $PythonwPath "
        "-Argument $HealthArgument -WorkingDirectory $RootPath"
    ) in block
    assert "-Action $HealthAction" in call
    assert "-Trigger $Trigger" in call
    assert "-Principal $Principal" in call
    assert SETTINGS in call
    assert "-Force" in call
    # The gaming watch's own registration uses the same three.
    watch = registration(code, "MIST gaming watch")
    for part in ("-Trigger $Trigger", "-Principal $Principal", SETTINGS):
        assert part in watch


def test_pythonw_absence_refuses_the_health_task_before_any_task():
    code = ps_code(REGISTER)
    checks = [
        (at, body)
        for at, body in if_blocks(code, "$HealthWatch")
        if "Test-Path -LiteralPath $PythonwPath -PathType Leaf" in body
    ]
    assert len(checks) == 1
    at, body = checks[0]
    assert "throw" in body
    assert at < code.index("Register-ScheduledTask")


def test_register_script_header_documents_the_health_switch():
    header = ps_header(REGISTER)
    assert "-HealthWatch" in header
    assert HEALTH_TASK in header
    assert "health-watch" in header


def test_unregister_script_removes_the_health_task_only_if_present():
    code = ps_code(UNREGISTER)
    removal = f"Unregister-ScheduledTask -TaskName '{HEALTH_TASK}' -Confirm:$false"
    assert sum(removal in line for line in ps_statements(code, "Unregister-ScheduledTask")) == 1
    lookup = f"Get-ScheduledTask -TaskName '{HEALTH_TASK}' -ErrorAction SilentlyContinue"
    variable = re.search(rf"(\$\w+) = {re.escape(lookup)}", code)
    assert variable is not None
    check_at = code.index(f"if ($null -eq {variable.group(1)}) ", variable.end())
    then_block = balanced_group(code, code.index("{", check_at))
    rest = code[code.index(then_block, check_at) + len(then_block) :]
    assert rest.lstrip().startswith("else")
    else_block = balanced_group(rest, rest.index("{"))
    assert removal in else_block
    assert removal not in then_block
    assert HEALTH_TASK in ps_header(UNREGISTER)
