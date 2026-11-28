"""The host runner for Claude Code runs (T6, D8 pacing, Lead edit 2).

Every test drives `fixtures/fake_claude.py`, never a real `claude`: the fake prints canned
stream-json, a pause, a usage limit, a rejection and per-run costs, chosen by environment.
The clock and sleep are injected, so a limit and a reset take no wall time.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.realistic_eval import cc_run, schema
from scripts.realistic_eval.cc import parse as cc_parse

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FAKE = FIXTURES / "fake_claude.py"
PROBE = FIXTURES / "cc_probe_fake.json"
PACKAGE = Path(cc_run.__file__).resolve().parent
PROMPT_TEXT = "Invented prompt text for the runner test."
SYSTEM_TEXT = "Invented system text for the runner test."
NOW = 1_000_000.0
RESETS_AT = 1_003_600
API_KEY_ENV = "ANTHROPIC_API_KEY"
API_KEY_VALUE = "sk-ant-synthetic-7f3c9e1d-must-never-appear"
"""An invented key, distinctive enough that finding it anywhere means it leaked."""

# --------------------------------------------------------------------------- helpers


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch):
    """Run every test without `ANTHROPIC_API_KEY`, whatever the shell sets; a test sets its own."""
    monkeypatch.delenv(API_KEY_ENV, raising=False)


def tripwire(tmp_path: Path) -> tuple[str, Path]:
    """A `--claude` value that leaves a marker and fails loudly if anything starts it."""
    marker = tmp_path / "tripwire-ran"
    script = tmp_path / "tripwire.py"
    script.write_text(
        f"import pathlib, sys\npathlib.Path({str(marker)!r}).write_text('ran')\n"
        "sys.exit('the API-key guard let claude start')\n",
        encoding="utf-8",
    )
    return f"{sys.executable} {script}", marker


def forbid_subprocesses(monkeypatch) -> None:
    """Make any subprocess start raise, so a guard that runs too late fails the test."""

    def refuse(*args, **kwargs):
        raise AssertionError("a subprocess started while ANTHROPIC_API_KEY was set")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)


def snapshot(root: Path) -> dict[str, bytes]:
    """Every file under `root` with its bytes, to show a refused run wrote nothing."""
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def fake_command() -> str:
    """The `--claude` value that runs the fake under this interpreter."""
    return f"{sys.executable} {FAKE}"


def make_plan(
    root: Path,
    count: int,
    *,
    name: str = "plan",
    mcp_base: str = "http://127.0.0.1:8770",
    tools: tuple[str, ...] = ("query_vault",),
    model: str = "sonnet",
) -> Path:
    """Write `count` prepared arm runs under `<root>/cc/<name>/`, as `cc prepare` lays them out."""
    out = root / "cc" / name
    records = []
    for i in range(count):
        key = f"A-S.low.C0.case-{i}"
        run = out / key
        run.mkdir(parents=True)
        (run / "system.txt").write_text(SYSTEM_TEXT, encoding="utf-8")
        (run / "prompt.txt").write_text(f"{PROMPT_TEXT} {i}", encoding="utf-8")
        url = f"{mcp_base}/mcp/{key}"
        mcp = {"mcpServers": {"mist": {"type": "http", "url": url}}}
        (run / "mcp.json").write_text(json.dumps(mcp), encoding="utf-8")
        settings = {"disableAllHooks": True, "switchModelsOnFlag": False}
        (run / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        rel = f"cc/{name}/{key}"
        records.append(
            {
                "schema": schema.CC_RUN,
                "run_key": key,
                "kind": "arm",
                "model": model,
                "effort": "low",
                "system_file": f"{rel}/system.txt",
                "prompt_file": f"{rel}/prompt.txt",
                "mcp_file": f"{rel}/mcp.json",
                "settings_file": f"{rel}/settings.json",
                "mcp_url": url,
                "name_table": {t: "mcp__mist__" + t.replace(".", "_") for t in tools},
                "history_mode": "embedded",
                "departures": {"d8_row_5": 2},
                "case_id": f"case-{i}",
                "arm": "A-S",
                "condition": "C0",
                "sample": 0,
            }
        )
        assert schema.validate(schema.CC_RUN, records[-1]) == []
    (out / "cc-runs.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    return out


class FakeClock:
    """A clock that only moves when the runner sleeps."""

    def __init__(self, start: float = NOW) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    """Route the fake's counter and argv log into the test's tmp dir."""
    state = tmp_path / "fake-state"
    log = tmp_path / "fake-log.jsonl"
    monkeypatch.setenv("FAKE_CLAUDE_STATE", str(state))
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("FAKE_CLAUDE_RESETS_AT", str(RESETS_AT))
    for name in ("FAKE_CLAUDE_SCENARIO", "FAKE_CLAUDE_VERSION", "FAKE_CLAUDE_COST"):
        monkeypatch.delenv(name, raising=False)
    return log


def invocations(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def run_main(root: Path, plan: Path, clock: FakeClock, *extra: str) -> int:
    argv = [
        "--root",
        str(root),
        "--plan",
        str(plan),
        "--probe",
        str(PROBE),
        "--claude",
        fake_command(),
        *extra,
    ]
    if "--stop-usd" not in extra:
        argv += ["--stop-usd", "100"]
    return cc_run.main(argv, clock=clock.time, sleep=clock.sleep)


# --------------------------------------------------------------------------- imports


def _imports(path: Path) -> list[tuple[int, str]]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found += [(0, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module is None:
            found += [(node.level, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            found.append((node.level, node.module))
    return found


@pytest.mark.parametrize("module", ["cc_run", "cc_probe"])
def test_host_scripts_import_only_the_standard_library(module):
    """Raj runs both with host Python, which has no third-party packages.

    The only package imports allowed are `schema` (itself standard library only, as
    test_schema's import test pins) and, for `cc_probe`, `cc_run`, whose command builder the
    probes share so what H7 verifies is what runs; this test pins `cc_run` as stdlib-only too.
    """
    allowed = {"cc_run": {"schema"}, "cc_probe": {"schema", "cc_run"}}[module]
    for level, name in _imports(PACKAGE / f"{module}.py"):
        if level:
            assert level == 1 and name in allowed, f"{module} imports .{name}"
        else:
            root = name.split(".")[0]
            assert root in sys.stdlib_module_names or root == "__future__", f"{module}: {root}"


# --------------------------------------------------------------------------- --claude


def test_split_claude_takes_a_python_fake_or_an_executable(tmp_path):
    assert cc_run.split_claude("python tests/fake_claude.py", windows=False) == [
        "python",
        "tests/fake_claude.py",
    ]
    assert cc_run.split_claude(r'python "C:\a b\fake_claude.py"', windows=True) == [
        "python",
        r"C:\a b\fake_claude.py",
    ]
    assert cc_run.split_claude(r"C:\tools\claude.exe", windows=True) == [r"C:\tools\claude.exe"]
    spaced = tmp_path / "dir with space" / "claude"
    spaced.parent.mkdir()
    spaced.write_text("", encoding="utf-8")
    assert cc_run.split_claude(str(spaced)) == [str(spaced)]
    with pytest.raises(ValueError):
        cc_run.split_claude("  ")


# --------------------------------------------------------------------------- probe fixture


def test_probe_fixture_is_a_valid_record_matching_the_fake(tmp_path, fake_env):
    """H7's dry run passes the fixture as `--probe`, so it must match what the fake reports."""
    probe = json.loads(PROBE.read_text(encoding="utf-8"))
    assert schema.validate(schema.CC_PROBE, probe) == []
    claude = cc_run.split_claude(fake_command())
    assert cc_run.claude_version(claude) == probe["claude_version"]
    plan = make_plan(tmp_path, 1)
    record = json.loads((plan / "cc-runs.jsonl").read_text(encoding="utf-8"))
    (tmp_path / "cc" / "raw").mkdir(parents=True)
    (tmp_path / "cc" / "scratch").mkdir(parents=True)
    result = cc_run.run_once(
        claude,
        cc_run.load_probe(PROBE),
        record,
        tmp_path,
        raw_path=tmp_path / "cc" / "raw" / "one.jsonl",
    )
    assert result.outcome == cc_run.COMPLETE, "the fake refused a flag the fixture carries"


# --------------------------------------------------------------------------- commands


def _record(plan: Path) -> dict:
    return json.loads((plan / "cc-runs.jsonl").read_text(encoding="utf-8").splitlines()[0])


def test_arm_command_is_built_from_the_probe_record(tmp_path):
    plan = make_plan(tmp_path, 1)
    probe = cc_run.load_probe(PROBE)
    record = _record(plan)
    argv = cc_run.build_command(["claude"], probe, record, tmp_path)
    root = tmp_path.resolve()
    assert argv[0] == "claude"
    assert argv[1 : 1 + len(probe["flags"])] == probe["flags"]
    joined = argv[1:]
    for token in probe["arm_flags"] + probe["output_flags"]["stream-json"]:
        assert token in joined
    run = root / "cc" / "plan" / record["run_key"]
    for flag, path in (
        ("--system-prompt-file", run / "system.txt"),
        ("--mcp-config", run / "mcp.json"),
        ("--settings", run / "settings.json"),
    ):
        assert argv[argv.index(flag) + 1] == str(path)
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--effort") + 1] == "low"
    assert "--json-schema" not in argv


def test_judge_command_has_a_schema_no_mcp_and_the_probe_output_format(tmp_path):
    plan = make_plan(tmp_path, 1)
    probe = cc_run.load_probe(PROBE)
    record = _record(plan)
    (tmp_path / "cc" / "plan" / "schema.json").write_text("{}", encoding="utf-8")
    judge = {
        **record,
        "kind": "judge",
        "model": "opus",
        "mcp_url": None,
        "json_schema_file": "cc/plan/schema.json",
    }
    del judge["mcp_file"]
    argv = cc_run.build_command(
        ["claude"], {**probe, "judge_output_format": "json"}, judge, tmp_path
    )
    assert "--mcp-config" not in argv and "--allowedTools" not in argv
    assert argv[argv.index("--json-schema") + 1] == str(tmp_path.resolve() / "cc/plan/schema.json")
    assert argv[argv.index("--output-format") + 1] == "json"
    assert "--verbose" not in argv
    for token in probe["judge_flags"]:
        assert token in argv
    assert argv[argv.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in argv


def test_command_follows_a_changed_probe_record(tmp_path):
    """A fallback or a renamed option in the record changes the command: nothing is hardcoded."""
    plan = make_plan(tmp_path, 1)
    probe = cc_run.load_probe(PROBE)
    probe["flags"] = ["-p", "--tools", "", "--strict-mcp-config", "--restricted"]
    probe["run_options"] = {**probe["run_options"], "system_file": ["--system-prompt-x", "{}"]}
    probe["arm_flags"] = ["--allowedTools", "mcp__mist__*"]
    argv = cc_run.build_command(["claude"], probe, _record(plan), tmp_path)
    assert "--restricted" in argv and "--setting-sources" not in argv
    assert "--system-prompt-x" in argv and "--system-prompt-file" not in argv
    assert "--permission-prompts" not in argv


def test_source_hardcodes_no_claude_flag():
    source = (PACKAGE / "cc_run.py").read_text(encoding="utf-8")
    for flag in (
        "--tools",
        "--strict-mcp-config",
        "--setting-sources",
        "--restricted",
        "--settings",
        "--mcp-config",
        "--system-prompt-file",
        "--output-format",
        "--json-schema",
        "--allowedTools",
        "--resume",
        "CLAUDE_CODE_DISABLE",
        "ENABLE_TOOL_SEARCH",
    ):
        assert f'"{flag}' not in source, flag


def test_native_history_needs_the_probe_to_have_verified_it(tmp_path):
    plan = make_plan(tmp_path, 1)
    probe = cc_run.load_probe(PROBE)
    (tmp_path / "cc" / "plan" / "history.jsonl").write_text("", encoding="utf-8")
    record = {**_record(plan), "history_mode": "native", "history_file": "cc/plan/history.jsonl"}
    with pytest.raises(cc_run.RunRecordError):
        cc_run.build_command(["claude"], probe, record, tmp_path)
    argv = cc_run.build_command(["claude"], {**probe, "history_mode": "native"}, record, tmp_path)
    assert argv[argv.index("--resume") + 1] == str(tmp_path.resolve() / "cc/plan/history.jsonl")
    assert "--fork-session" in argv


@pytest.mark.parametrize("bad", ["../outside.txt", "/etc/passwd", "C:/x.txt"])
def test_paths_resolve_under_root_only(tmp_path, bad):
    with pytest.raises(cc_run.RunRecordError):
        cc_run.resolve_under(tmp_path, bad)


def test_a_plan_with_a_path_outside_root_is_refused_before_any_run(tmp_path, fake_env, capsys):
    plan = make_plan(tmp_path, 2)
    lines = (plan / "cc-runs.jsonl").read_text(encoding="utf-8").splitlines()
    second = json.loads(lines[1])
    second["prompt_file"] = "../escape.txt"
    (plan / "cc-runs.jsonl").write_text(lines[0] + "\n" + json.dumps(second) + "\n", "utf-8")
    assert run_main(tmp_path, plan, FakeClock()) == cc_run.EXIT_BAD_INPUT
    assert invocations(fake_env) == []


# --------------------------------------------------------------------------- outcomes


def test_usage_limit_pattern_matches_the_parser():
    assert cc_run.USAGE_LIMIT.pattern == cc_parse._USAGE_LIMIT.pattern
    assert cc_run.USAGE_LIMIT.flags == cc_parse._USAGE_LIMIT.flags


@pytest.mark.parametrize(
    ("scenario", "outcome"),
    [
        ("two_rounds", "complete"),
        ("no_tool", "complete"),
        ("rate_limited", "rejected"),
        ("usage_limit", "usage_limit"),
        ("truncated", "no_result"),
    ],
)
def test_stream_outcome_on_the_parser_fixture(scenario, outcome):
    rows = (FIXTURES / "cc_stream_synthetic.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(r)["event"] for r in rows if json.loads(r)["scenario"] == scenario]
    assert cc_run.stream_outcome(events).outcome == outcome


# --------------------------------------------------------------------------- sittings


def test_sitting_runs_every_key_writes_raw_streams_and_prints_counts_only(
    tmp_path, fake_env, capsys
):
    plan = make_plan(tmp_path, 3)
    clock = FakeClock()
    assert run_main(tmp_path, plan, clock, "--concurrency", "2") == cc_run.EXIT_OK
    raw = tmp_path / "cc" / "raw"
    for i in range(3):
        events = [
            json.loads(line)
            for line in (raw / f"A-S.low.C0.case-{i}.jsonl").read_text("utf-8").splitlines()
        ]
        assert cc_run.stream_outcome(events).outcome == cc_run.COMPLETE
    calls = invocations(fake_env)
    versions = [c for c in calls if c["argv"] == ["--version"]]
    runs = [c for c in calls if c["argv"] != ["--version"]]
    assert len(runs) == 3 and not versions  # the fake logs runs only
    scratch = (tmp_path / "cc" / "scratch").resolve()
    probe = cc_run.load_probe(PROBE)
    prompts = {cc_run.sha256_file(plan / f"A-S.low.C0.case-{i}" / "prompt.txt") for i in range(3)}
    assert {c["stdin_sha256"] for c in runs} == prompts
    for call in runs:
        assert Path(call["cwd"]).resolve() == scratch
        for name, value in probe["env"].items():
            assert call["env"][name] == value
    out, err = capsys.readouterr()
    assert clock.sleeps == []
    for text in (PROMPT_TEXT, SYSTEM_TEXT, "Fake reply text"):
        assert text not in out and text not in err
    assert "3" in out


def test_resume_skips_keys_with_a_complete_result(tmp_path, fake_env):
    plan = make_plan(tmp_path, 3)
    assert run_main(tmp_path, plan, FakeClock()) == cc_run.EXIT_OK
    before = len(invocations(fake_env))
    assert run_main(tmp_path, plan, FakeClock()) == cc_run.EXIT_OK
    assert len(invocations(fake_env)) == before


def test_pause_when_utilization_passes_the_threshold(tmp_path, fake_env, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "pause,ok")
    plan = make_plan(tmp_path, 3)
    clock = FakeClock()
    assert run_main(tmp_path, plan, clock, "--concurrency", "1", "--threshold", "0.6") == 0
    assert clock.sleeps == [RESETS_AT - NOW + cc_run.WAIT_MARGIN_S]
    assert len(invocations(fake_env)) == 3  # the paused run had finished; nothing re-ran


def test_usage_limit_waits_for_the_reset_and_resumes_by_key(tmp_path, fake_env, monkeypatch):
    """Lead edit 2: the fake simulates a limit and a reset; the sitting resumes and finishes."""
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "ok,limit,ok")
    plan = make_plan(tmp_path, 3)
    clock = FakeClock()
    assert run_main(tmp_path, plan, clock, "--concurrency", "1") == cc_run.EXIT_OK
    assert clock.sleeps == [RESETS_AT - NOW + cc_run.WAIT_MARGIN_S]
    runs = invocations(fake_env)
    assert len(runs) == 4
    assert runs[1]["stdin_sha256"] == runs[2]["stdin_sha256"]  # the interrupted key, fresh
    for i in range(3):
        path = tmp_path / "cc" / "raw" / f"A-S.low.C0.case-{i}.jsonl"
        events = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
        assert cc_run.stream_outcome(events).outcome == cc_run.COMPLETE
    state = json.loads((tmp_path / cc_run.STATE_FILE).read_text(encoding="utf-8"))
    assert state["status"] == "done"
    assert state["counts"]["limited"] == 1


def test_rejected_rate_limit_waits_and_retries(tmp_path, fake_env, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "rejected,ok")
    plan = make_plan(tmp_path, 2)
    clock = FakeClock()
    assert run_main(tmp_path, plan, clock, "--concurrency", "1") == cc_run.EXIT_OK
    assert clock.sleeps == [RESETS_AT - NOW + cc_run.WAIT_MARGIN_S]
    assert len(invocations(fake_env)) == 3


def test_usage_limit_without_a_reset_time_waits_the_default(tmp_path, fake_env, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "limit,ok")
    monkeypatch.setenv("FAKE_CLAUDE_NO_RESETS", "1")
    plan = make_plan(tmp_path, 1)
    clock = FakeClock()
    assert run_main(tmp_path, plan, clock, "--concurrency", "1") == cc_run.EXIT_OK
    assert clock.sleeps == [cc_run.UNKNOWN_RESET_WAIT_S]


def test_limit_mid_sitting_records_where_it_stopped(tmp_path, fake_env, monkeypatch):
    """The state file names the interrupted key while the runner waits."""
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "ok,limit,ok")
    plan = make_plan(tmp_path, 3)
    seen: list[dict] = []
    clock = FakeClock()

    def sleep(seconds: float) -> None:
        seen.append(json.loads((tmp_path / cc_run.STATE_FILE).read_text(encoding="utf-8")))
        clock.sleep(seconds)

    argv = ["--root", str(tmp_path), "--plan", str(plan), "--probe", str(PROBE)]
    argv += ["--claude", fake_command(), "--stop-usd", "100", "--concurrency", "1"]
    assert cc_run.main(argv, clock=clock.time, sleep=sleep) == cc_run.EXIT_OK
    assert seen[0]["status"] == "waiting"
    assert seen[0]["interrupted"] == ["A-S.low.C0.case-1"]
    assert seen[0]["resets_at"] == RESETS_AT


def test_stop_usd_stops_cleanly_without_waiting(tmp_path, fake_env, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_CLAUDE_COST", "0.4")
    plan = make_plan(tmp_path, 5)
    clock = FakeClock()
    code = run_main(tmp_path, plan, clock, "--concurrency", "1", "--stop-usd", "1.0")
    assert code == cc_run.EXIT_REFUSED
    assert clock.sleeps == []
    assert len(invocations(fake_env)) == 3
    out = capsys.readouterr().out
    assert "stop-usd" in out
    state = json.loads((tmp_path / cc_run.STATE_FILE).read_text(encoding="utf-8"))
    assert state["status"] == "stopped_usd"
    monkeypatch.setenv("FAKE_CLAUDE_COST", "0.01")
    assert run_main(tmp_path, plan, FakeClock(), "--concurrency", "1") == cc_run.EXIT_OK
    assert len(invocations(fake_env)) == 5  # the next sitting resumed by key


def test_a_run_with_no_result_is_counted_failed(tmp_path, fake_env, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "crash,ok")
    plan = make_plan(tmp_path, 2)
    assert run_main(tmp_path, plan, FakeClock(), "--concurrency", "1") == cc_run.EXIT_PARTIAL


def test_version_mismatch_refuses_and_names_both(tmp_path, fake_env, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_CLAUDE_VERSION", "9.9.9 (Claude Code)")
    plan = make_plan(tmp_path, 2)
    assert run_main(tmp_path, plan, FakeClock()) == cc_run.EXIT_REFUSED
    out, err = capsys.readouterr()
    assert "9.9.9 (Claude Code)" in out + err
    assert "0.0.0-fake (Claude Code)" in out + err
    assert invocations(fake_env) == []


def test_a_probe_record_missing_the_command_parts_is_refused(tmp_path, fake_env):
    probe = json.loads(PROBE.read_text(encoding="utf-8"))
    del probe["run_options"]
    bad = tmp_path / "probe.json"
    bad.write_text(json.dumps(probe), encoding="utf-8")
    plan = make_plan(tmp_path, 1)
    argv = ["--root", str(tmp_path), "--plan", str(plan), "--probe", str(bad)]
    argv += ["--claude", fake_command(), "--stop-usd", "1"]
    assert cc_run.main(argv) == cc_run.EXIT_BAD_INPUT


# --------------------------------------------------------------------------- API key guard


def test_api_key_set_refuses_before_any_subprocess_or_file(
    tmp_path, fake_env, monkeypatch, capsys
):
    """R13: with the key set, Claude Code bills it instead of the subscription, so nothing runs.

    The refusal names the variable, never its value, and comes before `claude --version`.
    """
    plan = make_plan(tmp_path, 2)
    claude, marker = tripwire(tmp_path)
    before = snapshot(tmp_path)
    monkeypatch.setenv(API_KEY_ENV, API_KEY_VALUE)
    forbid_subprocesses(monkeypatch)
    argv = ["--root", str(tmp_path), "--plan", str(plan), "--probe", str(PROBE)]
    argv += ["--claude", claude, "--stop-usd", "1"]
    clock = FakeClock()
    assert cc_run.main(argv, clock=clock.time, sleep=clock.sleep) == cc_run.EXIT_REFUSED
    out, err = capsys.readouterr()
    assert out == ""
    assert len(err.splitlines()) == 1
    assert API_KEY_ENV in err and "unset" in err
    assert API_KEY_VALUE not in out + err
    assert not marker.exists()
    assert invocations(fake_env) == []
    after = snapshot(tmp_path)
    assert after == before
    assert not any(API_KEY_VALUE.encode() in data for data in after.values())


def test_an_empty_api_key_does_not_refuse(tmp_path, fake_env, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "")
    plan = make_plan(tmp_path, 1)
    assert run_main(tmp_path, plan, FakeClock()) == cc_run.EXIT_OK
    assert len(invocations(fake_env)) == 1
