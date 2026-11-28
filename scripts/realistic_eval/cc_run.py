"""Run prepared Claude Code runs from Raj's terminal, pacing across usage windows (D8, T6).

    python -m scripts.realistic_eval.cc_run --root <home> --plan <dir> --probe <cc-probe json>
        --stop-usd <usd> --claude <path> [--concurrency 2] [--threshold 0.6]

Delegates cannot start Claude Code, so this script is how the Claude arms and the judge run.
Raj launches each phase once; the script paces itself:

- Each command is built from the `cc-probe/1` record H7 wrote: the base flag set (`flags`),
  the arm or judge flags (`arm_flags`, `judge_flags`), the output flags per format
  (`output_flags`), the per-run options (`run_options`, each a token list in which `{}` takes
  the value), the environment (`env`), the history mode and the judge output format. No flag
  is written here, so what H7 verified is what runs. A record from another CLI version is
  refused: `claude --version` must equal its `claude_version`.
- Every path in a `cc-run/1` record resolves under `--root`; the cwd is `<root>/cc/scratch/`
  and the prompt goes on stdin. The raw stream goes to `<root>/cc/raw/<run key>.jsonl`.
- Pacing: `utilization` and `resetsAt` come from each `rate_limit_event`. When utilization
  reaches `--threshold`, in-flight runs finish, no new run starts, and the runner waits until
  `resetsAt` (plus `WAIT_MARGIN_S`). On a rejected rate limit or a usage-limit result (the
  session, weekly, Opus or Sonnet variants) it records where it stopped in `STATE_FILE`,
  waits for the reset (`UNKNOWN_RESET_WAIT_S` when no reset time was seen) and retries the
  interrupted key fresh. When the summed `total_cost_usd` of this sitting reaches
  `--stop-usd` it stops for Raj without waiting.
- Resume by key: a key whose raw stream holds a complete result (one that is not a limit) is
  skipped.

Standard library only (plus `schema`, itself standard library only), so host Python runs it.
It prints counts and wait times only, never prompt, output or key text. Exit 0 when every key
is complete, 2 on a bad argument or input, 3 when refused by the API-key guard or the version
guard or stopped at `--stop-usd`, 5 when some runs ended with no result. The API-key guard
refuses while `ANTHROPIC_API_KEY` is set and non-empty, before any subprocess starts or any
file is written: Claude Code would bill that key instead of the subscription.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .schema import CC_PROBE, CC_RUN, RecordFileError, iter_jsonl, read_json, validate

EXIT_OK, EXIT_BAD_INPUT, EXIT_REFUSED, EXIT_PARTIAL = 0, 2, 3, 5
PLAN_FILE = "cc-runs.jsonl"
RAW_DIR = "cc/raw"
SCRATCH_DIR = "cc/scratch"
STATE_FILE = "cc/cc-run-state.json"
WAIT_MARGIN_S = 60
"""Seconds added after a reported reset, so the first run after it lands in the new window."""
UNKNOWN_RESET_WAIT_S = 1800
"""The wait after a limit that came with no `resetsAt`; the next run tries again."""
VERSION_TIMEOUT_S = 120
PLACEHOLDER = "{}"
STREAM_JSON = "stream-json"

COMPLETE = "complete"
USAGE_LIMIT_OUTCOME = "usage_limit"
REJECTED = "rejected"
NO_RESULT = "no_result"
LIMITS = (USAGE_LIMIT_OUTCOME, REJECTED)
SYNTHETIC_MODEL = "<synthetic>"

USAGE_LIMIT = re.compile(
    r"(?:you['’]ve|you have) (?:hit|reached) your (?:[\w-]+ ){0,2}limit|usage limit",
    re.IGNORECASE,
)
"""The usage-limit text, the same pattern `cc parse` reads (a test pins the two equal)."""

PROBE_PARTS = ("arm_flags", "judge_flags", "output_flags", "run_options")

API_KEY_ENV = "ANTHROPIC_API_KEY"
"""Set and non-empty, Claude Code bills this key instead of the subscription (R13, Decision 3)."""


class ProbeError(ValueError):
    """A `cc-probe/1` record that cannot build commands."""


class RunRecordError(ValueError):
    """A `cc-run/1` record that cannot be run: a bad path, a missing file or option."""


# --------------------------------------------------------------------------- inputs


def refuse_api_key(prog: str) -> bool:
    """Whether `API_KEY_ENV` is set; if so, print one line that names it and never its value.

    Both host scripts call this first, before any subprocess starts or any file is written,
    because a run under the key would be billed to the API rather than the subscription.
    """
    if not os.environ.get(API_KEY_ENV):
        return False
    print(
        f"{prog}: {API_KEY_ENV} is set, so Claude Code would bill the API key instead of the "
        f"subscription; unset {API_KEY_ENV} for this run and launch again",
        file=sys.stderr,
    )
    return True


def split_claude(value: str, *, windows: bool | None = None) -> list[str]:
    """The `--claude` value as argv: an executable path, or `python <path to fake_claude.py>`.

    An existing file is one token even with spaces in it. Otherwise the value is split as the
    platform's shell would: Windows keeps backslashes, and surrounding quotes are dropped.

    Raises:
        ValueError: The value is empty.
    """
    if not value.strip():
        raise ValueError("--claude is empty")
    if Path(value).is_file():
        return [value]
    windows = os.name == "nt" if windows is None else windows
    tokens = shlex.split(value, posix=not windows)
    if windows:
        tokens = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] == '"' else t for t in tokens]
    return tokens


def load_probe(path: Path | str) -> dict:
    """Read and check a `cc-probe/1` record.

    Raises:
        ProbeError: Unreadable, invalid, or missing a part a command needs.
    """
    try:
        probe = read_json(path)
    except (OSError, RecordFileError, ValueError) as exc:
        raise ProbeError(f"the probe record is unreadable: {type(exc).__name__}") from None
    errors = validate(CC_PROBE, probe)
    if errors:
        raise ProbeError(f"the probe record does not validate: {errors}")
    check_probe_parts(probe)
    return probe


def check_probe_parts(probe: Mapping) -> None:
    """Check the command parts the record carries beyond `cc-probe/1`'s required fields.

    Raises:
        ProbeError: A part is missing or has the wrong shape.
    """
    for name in PROBE_PARTS:
        if name not in probe:
            raise ProbeError(f"the probe record lacks {name}")
    for name in ("arm_flags", "judge_flags"):
        if not _str_list(probe[name]):
            raise ProbeError(f"{name} must be a list of strings")
    for group in ("output_flags", "run_options"):
        if not isinstance(probe[group], Mapping) or not all(
            _str_list(v) for v in probe[group].values()
        ):
            raise ProbeError(f"{group} must map names to lists of strings")
    if STREAM_JSON not in probe["output_flags"]:
        raise ProbeError("output_flags lacks stream-json, which arm runs need for pacing")
    if probe["judge_output_format"] not in probe["output_flags"]:
        raise ProbeError("output_flags lacks the judge output format")


def _str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def resolve_under(root: Path, relative: object) -> Path:
    """`relative` resolved under `root`.

    Raises:
        RunRecordError: Not a relative path, or it leaves `root`.
    """
    if not isinstance(relative, str) or not relative.strip():
        raise RunRecordError("a record path is not a non-empty string")
    if relative.startswith(("/", "\\")) or re.match(r"[A-Za-z]:", relative):
        raise RunRecordError("a record path is absolute")
    base = Path(root).resolve()
    path = (base / relative).resolve()
    if path != base and not path.is_relative_to(base):
        raise RunRecordError("a record path leaves the data home")
    return path


def read_plan(plan: Path) -> list[dict]:
    """The `cc-run/1` records of a plan directory (or a plan file), in order.

    Raises:
        RunRecordError: Unreadable, invalid, or a key repeats.
    """
    path = plan / PLAN_FILE if plan.is_dir() else plan
    try:
        records = [record for _, record in iter_jsonl(path)]
    except (OSError, RecordFileError) as exc:
        raise RunRecordError(f"the plan is unreadable: {type(exc).__name__}") from None
    seen: set[str] = set()
    for index, record in enumerate(records, 1):
        errors = validate(CC_RUN, record)
        if errors:
            raise RunRecordError(f"plan line {index} does not validate: {errors}")
        if record["run_key"] in seen:
            raise RunRecordError(f"plan line {index} repeats a run key")
        seen.add(record["run_key"])
    return records


def sha256_file(path: Path) -> str:
    """The file's sha256, so tests compare prompts without reading them back."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- commands


def _option(probe: Mapping, name: str, value: str) -> list[str]:
    options = probe["run_options"]
    if name not in options:
        raise RunRecordError(f"the probe record has no run option {name}")
    return [value if token == PLACEHOLDER else token for token in options[name]]


def _file(root: Path, record: Mapping, name: str) -> str:
    path = resolve_under(root, record.get(name))
    if not path.is_file():
        raise RunRecordError(f"{name} is not a file")
    return str(path)


def build_command(claude: Sequence[str], probe: Mapping, record: Mapping, root: Path) -> list[str]:
    """The argv for one run: `claude`, then everything the probe record says, then the run's.

    An arm run adds its model, effort, system file, MCP config and settings; a judge run its
    model, effort, system file, schema file and settings when it has one. A native-history
    run is built only when the probe verified the native path.

    Raises:
        RunRecordError: A path leaves `root` or is missing, or the record needs an option the
            probe record lacks.
    """
    root = Path(root)
    kind = record["kind"]
    if kind == "arm":
        extra, output = probe["arm_flags"], probe["output_flags"][STREAM_JSON]
    else:
        extra, output = probe["judge_flags"], probe["output_flags"][probe["judge_output_format"]]
    argv = [*claude, *probe["flags"], *extra]
    argv += _option(probe, "model", str(record["model"]))
    argv += _option(probe, "effort", str(record["effort"]))
    argv += _option(probe, "system_file", _file(root, record, "system_file"))
    if kind == "arm":
        argv += _option(probe, "mcp_config", _file(root, record, "mcp_file"))
    else:
        argv += _option(probe, "json_schema", _file(root, record, "json_schema_file"))
    if record.get("settings_file") is not None and "settings" in probe["run_options"]:
        argv += _option(probe, "settings", _file(root, record, "settings_file"))
    if record.get("history_mode") == "native":
        if probe["history_mode"] != "native":
            raise RunRecordError("a native-history run, but the probe verified embedded only")
        argv += _option(probe, "native_history", _file(root, record, "history_file"))
    return argv + list(output)


def run_env(probe: Mapping, extra: Mapping[str, str | None] | None = None) -> dict[str, str]:
    """The process environment plus the probe record's variables, then `extra`.

    A `None` in `extra` removes the variable, so a probe can run with the isolation set off
    even when Raj's shell sets one of its variables.
    """
    env = dict(os.environ)
    env.update({str(k): str(v) for k, v in probe["env"].items()})
    for name, value in (extra or {}).items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    return env


def claude_version(claude: Sequence[str]) -> str:
    """`claude --version`, stripped.

    Raises:
        OSError: The command cannot start.
        subprocess.SubprocessError: It times out.
    """
    done = subprocess.run(
        [*claude, "--version"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=VERSION_TIMEOUT_S,
        check=False,
    )
    return done.stdout.decode("utf-8", errors="replace").strip()


# --------------------------------------------------------------------------- streams


@dataclass(frozen=True, slots=True)
class StreamOutcome:
    """What a stream amounts to, for resume and pacing."""

    outcome: str
    cost_usd: float = 0.0
    resets_at: float | None = None


def _rate_info(event: Mapping) -> Mapping:
    info = event.get("rate_limit_info")
    return info if isinstance(info, Mapping) else event


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _limit_text(result: Mapping, events: Sequence[Mapping]) -> bool:
    texts = [str(result.get("result") or "")]
    for event in events:
        message = event.get("message")
        if event.get("type") != "assistant" or not isinstance(message, Mapping):
            continue
        if message.get("model") != SYNTHETIC_MODEL or not isinstance(message.get("content"), list):
            continue
        texts += [str(b.get("text") or "") for b in message["content"] if isinstance(b, Mapping)]
    return any(USAGE_LIMIT.search(text) for text in texts)


def stream_outcome(events: Sequence[Mapping]) -> StreamOutcome:
    """Classify a run's stream-json events: complete, a limit, or no result."""
    results = [e for e in events if e.get("type") == "result"]
    rates = [_rate_info(e) for e in events if e.get("type") == "rate_limit_event"]
    rejected = any(r.get("status") == REJECTED for r in rates)
    resets = [_number(r.get("resetsAt")) for r in rates]
    resets_at = next((r for r in reversed(resets) if r is not None), None)
    if not results:
        return StreamOutcome(REJECTED if rejected else NO_RESULT, 0.0, resets_at)
    result = results[-1]
    cost = _number(result.get("total_cost_usd")) or 0.0
    if _limit_text(result, events):
        return StreamOutcome(USAGE_LIMIT_OUTCOME, cost, resets_at)
    if rejected and result.get("is_error"):
        return StreamOutcome(REJECTED, cost, resets_at)
    return StreamOutcome(COMPLETE, cost, resets_at)


def read_events(path: Path) -> list[dict]:
    """The JSON objects of a raw stream; lines that are not JSON objects are skipped."""
    events = []
    try:
        lines = Path(path).read_bytes().splitlines()
    except OSError:
        return []
    for line in lines:
        event = _json_line(line)
        if event is not None:
            events.append(event)
    return events


def _json_line(line: bytes) -> dict | None:
    try:
        event = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return event if isinstance(event, dict) else None


def is_complete(raw_path: Path) -> bool:
    """Whether a key's raw stream holds a complete result, so the key is skipped on resume."""
    return Path(raw_path).is_file() and stream_outcome(read_events(raw_path)).outcome == COMPLETE


# --------------------------------------------------------------------------- one run


@dataclass(frozen=True, slots=True)
class RunResult:
    """One finished invocation: its outcome, cost, exit code and parsed events."""

    key: str
    outcome: str
    cost_usd: float
    resets_at: float | None
    returncode: int
    events: tuple[dict, ...] = field(default=(), repr=False)


def run_once(
    claude: Sequence[str],
    probe: Mapping,
    record: Mapping,
    root: Path,
    *,
    raw_path: Path,
    env_extra: Mapping[str, str | None] | None = None,
    observe: Callable[[Mapping], None] | None = None,
) -> RunResult:
    """Run one prepared record and write its stream to `raw_path`.

    The stream is written to a `.part` file and moved into place when the process ends, so a
    reader never sees half a stream under the key's name. `observe` sees every event as it
    arrives (pacing reads rate-limit events live). Stderr goes to `<raw_path>.stderr` and is
    removed when empty; neither is printed.

    Raises:
        RunRecordError: As `build_command`, or the prompt file is missing.
    """
    root = Path(root)
    argv = build_command(claude, probe, record, root)
    prompt = Path(_file(root, record, "prompt_file")).read_bytes()
    cwd = root / SCRATCH_DIR
    cwd.mkdir(parents=True, exist_ok=True)
    raw_path = Path(raw_path)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    part = raw_path.with_name(raw_path.name + ".part")
    err_path = raw_path.with_name(raw_path.name + ".stderr")
    events: list[dict] = []
    with open(part, "wb") as out, open(err_path, "wb") as err:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            cwd=cwd,
            env=run_env(probe, env_extra),
        )
        feeder = threading.Thread(target=_feed, args=(proc, prompt), daemon=True)
        feeder.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            out.write(line)
            out.flush()
            event = _json_line(line)
            if event is not None:
                events.append(event)
                if observe is not None:
                    observe(event)
        returncode = proc.wait()
        feeder.join()
    os.replace(part, raw_path)
    if err_path.stat().st_size == 0:
        err_path.unlink()
    outcome = stream_outcome(events)
    return RunResult(
        str(record["run_key"]),
        outcome.outcome,
        outcome.cost_usd,
        outcome.resets_at,
        returncode,
        tuple(events),
    )


def _feed(proc: subprocess.Popen, data: bytes) -> None:
    """Write the prompt and close stdin; a process that exits early just stops reading."""
    assert proc.stdin is not None
    with contextlib.suppress(OSError):
        proc.stdin.write(data)
    with contextlib.suppress(OSError):
        proc.stdin.close()


# --------------------------------------------------------------------------- pacing


class Pacer:
    """The latest rate-limit state, updated live from every running process."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self._lock = threading.Lock()
        self.utilization: float | None = None
        self.resets_at: float | None = None
        self.limited = False

    def observe(self, event: Mapping) -> None:
        """Read `utilization`, `resetsAt` and a rejection from a `rate_limit_event`."""
        if event.get("type") != "rate_limit_event":
            return
        info = _rate_info(event)
        with self._lock:
            utilization = _number(info.get("utilization"))
            resets_at = _number(info.get("resetsAt"))
            if utilization is not None:
                self.utilization = utilization
            if resets_at is not None:
                self.resets_at = resets_at
            if info.get("status") == REJECTED:
                self.limited = True

    def limit(self, resets_at: float | None) -> None:
        """Record a usage-limit or rejected outcome."""
        with self._lock:
            self.limited = True
            if resets_at is not None:
                self.resets_at = resets_at

    @property
    def over(self) -> bool:
        """Whether utilization has reached the threshold."""
        with self._lock:
            return self.utilization is not None and self.utilization >= self.threshold

    def must_wait(self) -> bool:
        """Whether no new run may start until the window resets."""
        return self.limited or self.over

    def wait_seconds(self, now: float) -> float:
        """How long to wait: to the reset plus the margin, or the default when none is known."""
        with self._lock:
            if self.resets_at is None:
                return float(UNKNOWN_RESET_WAIT_S)
            return max(self.resets_at - now, 0.0) + WAIT_MARGIN_S

    def reset(self) -> None:
        """Forget the window that has just reset."""
        with self._lock:
            self.utilization, self.resets_at, self.limited = None, None, False


# --------------------------------------------------------------------------- the sitting


@dataclass(slots=True)
class Sitting:
    """One launch of `cc_run`: runs the plan's open keys, pacing itself until done or stopped."""

    claude: Sequence[str]
    probe: Mapping
    root: Path
    records: Sequence[Mapping]
    concurrency: int
    threshold: float
    stop_usd: float
    clock: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep
    say: Callable[[str], None] = print
    counts: Counter = field(default_factory=Counter)
    spent_usd: float = 0.0

    def raw_path(self, key: str) -> Path:
        """Where a key's raw stream goes."""
        return Path(self.root) / RAW_DIR / f"{key}.jsonl"

    def run(self) -> str:
        """Run until every key is complete or the sitting stops; returns the final status."""
        pending: deque[Mapping] = deque()
        for record in self.records:
            if is_complete(self.raw_path(str(record["run_key"]))):
                self.counts["skipped"] += 1
            else:
                pending.append(record)
        self.say(f"cc_run: {len(pending)} to run, {self.counts['skipped']} already complete")
        pacer = Pacer(self.threshold)
        done: queue.Queue = queue.Queue()
        inflight = 0
        interrupted: list[str] = []
        stopped = False
        while True:
            if self.spent_usd >= self.stop_usd:
                stopped = True
            if pending and inflight < self.concurrency and not stopped and not pacer.must_wait():
                record = pending.popleft()
                self._start(record, pacer, done)
                inflight += 1
                continue
            if inflight:
                record, result = done.get()
                inflight -= 1
                self._finish(record, result, pacer, pending, interrupted)
                continue
            if stopped or not pending:
                break
            interrupted = self._wait(pacer, interrupted, len(pending))
        status = "stopped_usd" if stopped and pending else "done"
        if stopped and pending:
            self.say(
                f"cc_run: stopped at the --stop-usd ceiling: spent ${self.spent_usd:.4f} of "
                f"${self.stop_usd:.4f}; {len(pending)} runs left for the next sitting"
            )
        self._state(status, [], None, len(pending))
        return status

    def _start(self, record: Mapping, pacer: Pacer, done: queue.Queue) -> None:
        def work() -> None:
            try:
                result: RunResult | str = run_once(
                    self.claude,
                    self.probe,
                    record,
                    self.root,
                    raw_path=self.raw_path(str(record["run_key"])),
                    observe=pacer.observe,
                )
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                result = type(exc).__name__
            done.put((record, result))

        threading.Thread(target=work, daemon=True).start()

    def _finish(
        self,
        record: Mapping,
        result: RunResult | str,
        pacer: Pacer,
        pending: deque,
        interrupted: list[str],
    ) -> None:
        if isinstance(result, str):
            self.counts["failed"] += 1
            return
        self.spent_usd += result.cost_usd
        if result.outcome in LIMITS:
            self.counts["limited"] += 1
            pacer.limit(result.resets_at)
            pending.appendleft(record)
            interrupted.append(result.key)
        elif result.outcome == COMPLETE:
            self.counts["done"] += 1
        else:
            self.counts["failed"] += 1

    def _wait(self, pacer: Pacer, interrupted: list[str], left: int) -> list[str]:
        now = self.clock()
        seconds = pacer.wait_seconds(now)
        reason = "usage limit" if pacer.limited else "utilization reached the threshold"
        resets_at = pacer.resets_at
        self._state("waiting", interrupted, resets_at, left, reason)
        self.say(
            f"cc_run: {reason}; {left} runs left; waiting {seconds:.0f} s for the window "
            f"to reset (done {self.counts['done']}, spent ${self.spent_usd:.4f})"
        )
        self.sleep(seconds)
        pacer.reset()
        return []

    def _state(
        self,
        status: str,
        interrupted: list[str],
        resets_at: float | None,
        left: int,
        reason: str | None = None,
    ) -> None:
        path = Path(self.root) / STATE_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "status": status,
            "reason": reason,
            "interrupted": sorted(interrupted),
            "resets_at": resets_at,
            "left": left,
            "spent_usd": round(self.spent_usd, 6),
            "stop_usd": self.stop_usd,
            "counts": dict(self.counts),
            "updated": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.cc_run",
        description="Run prepared Claude Code runs, pacing across usage windows.",
    )
    parser.add_argument("--root", required=True, type=Path, help="the data home")
    parser.add_argument("--plan", required=True, type=Path, help="a dir holding cc-runs.jsonl")
    parser.add_argument("--probe", required=True, type=Path, help="the cc-probe/1 record")
    parser.add_argument("--claude", required=True, help="claude, or python <fake_claude.py>")
    parser.add_argument("--stop-usd", required=True, type=float, help="from usage project")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.6)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    if refuse_api_key("cc_run"):
        return EXIT_REFUSED
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_BAD_INPUT
    if args.concurrency < 1 or not 0 < args.threshold <= 1 or args.stop_usd < 0:
        print("--concurrency >= 1, 0 < --threshold <= 1 and --stop-usd >= 0", file=sys.stderr)
        return EXIT_BAD_INPUT
    if not args.root.is_dir():
        print("--root must be a directory", file=sys.stderr)
        return EXIT_BAD_INPUT
    try:
        claude = split_claude(args.claude)
        probe = load_probe(args.probe)
        records = read_plan(args.plan)
        _check_paths(args.root, records, probe)
    except (ValueError, ProbeError, RunRecordError) as exc:
        print(f"cc_run: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    try:
        version = claude_version(claude)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"cc_run: claude --version failed: {type(exc).__name__}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if version != probe["claude_version"]:
        print(
            f"cc_run: claude --version is {version!r} but the probe record is for "
            f"{probe['claude_version']!r}; re-run cc_probe (H7) on this version first",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    sitting = Sitting(
        claude,
        probe,
        args.root,
        records,
        args.concurrency,
        args.threshold,
        args.stop_usd,
        clock=clock,
        sleep=sleep,
    )
    status = sitting.run()
    detail = ", ".join(f"{k} {v}" for k, v in sorted(sitting.counts.items())) or "none"
    print(f"cc_run: {status} ({detail}); spent ${sitting.spent_usd:.4f}")
    if status == "stopped_usd":
        return EXIT_REFUSED
    return EXIT_PARTIAL if sitting.counts["failed"] else EXIT_OK


def _check_paths(root: Path, records: Iterable[Mapping], probe: Mapping) -> None:
    """Build every command once before any run, so a bad record refuses the whole plan."""
    for record in records:
        build_command(["claude"], probe, record, root)
        _file(Path(root), record, "prompt_file")


if __name__ == "__main__":
    sys.exit(main())
