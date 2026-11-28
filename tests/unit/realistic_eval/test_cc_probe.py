"""The isolation and fidelity probes for the installed Claude Code CLI (T6, D8, H7).

`cc_probe` runs against `fixtures/fake_claude.py` and a loopback stand-in for the stub MCP
server built on `http.server`; no real `claude` and no network beyond loopback.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts.realistic_eval import cc_probe, cc_run, schema
from tests.unit.realistic_eval.test_cc_run import (
    API_KEY_ENV,
    API_KEY_VALUE,
    PROMPT_TEXT,
    SYSTEM_TEXT,
    fake_command,
    forbid_subprocesses,
    invocations,
    make_plan,
    snapshot,
    tripwire,
)

TOOLS = ("query_vault", "frontend.switch_form")


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch):
    """Run every test without `ANTHROPIC_API_KEY`, whatever the shell sets; a test sets its own."""
    monkeypatch.delenv(API_KEY_ENV, raising=False)


class _StubHandler(BaseHTTPRequestHandler):
    """Answers MCP `initialize` (as SSE, with a session id) and `tools/list` (as JSON)."""

    seen: list[str] = []

    def log_message(self, *args) -> None:  # noqa: D102 - silence the test server
        return

    def do_POST(self) -> None:  # noqa: N802 - http.server's name
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        method = body.get("method")
        type(self).seen.append(method)
        if method == "initialize":
            result = {
                "protocolVersion": body["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mist", "version": "0"},
            }
            payload = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("mcp-session-id", "session-1")
            self.end_headers()
            self.wfile.write(f"event: message\ndata: {payload}\n\n".encode())
            return
        if self.headers.get("mcp-session-id") != "session-1":
            self.send_response(400)
            self.end_headers()
            return
        if method == "notifications/initialized":
            self.send_response(202)
            self.end_headers()
            return
        tools = [{"name": t, "inputSchema": {"type": "object"}} for t in TOOLS]
        payload = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {"tools": tools}})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload.encode())


@pytest.fixture
def stub() -> Iterator[str]:
    _StubHandler.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def probe_env(tmp_path, monkeypatch):
    log = tmp_path / "fake-log.jsonl"
    monkeypatch.setenv("FAKE_CLAUDE_STATE", str(tmp_path / "fake-state"))
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("FAKE_CLAUDE_TOOLS", ",".join(TOOLS))
    for name in (
        "FAKE_CLAUDE_SCENARIO",
        "FAKE_CLAUDE_VERSION",
        "FAKE_CLAUDE_REJECT",
        "FAKE_CLAUDE_NO_STREAM_STRUCTURED",
        "FAKE_CLAUDE_VARY",
    ):
        monkeypatch.delenv(name, raising=False)
    return log


def _home(tmp_path: Path, stub: str, count: int = 2) -> Path:
    root = tmp_path / "home"
    root.mkdir()
    make_plan(root, count, name="probe/plan", mcp_base=stub, tools=TOOLS)
    return root


def _probe(root: Path, out: Path, *extra: str) -> int:
    argv = ["--root", str(root), "--out", str(out), "--claude", fake_command(), *extra]
    return cc_probe.main(argv)


def test_stub_check_speaks_mcp_over_stdlib_http(stub):
    found = cc_probe.stub_check(f"{stub}/mcp/A-S.low.C0.case-0")
    assert found == {"initialize_ok": True, "tools_list_ok": True, "tools": len(TOOLS)}
    assert _StubHandler.seen == ["initialize", "notifications/initialized", "tools/list"]


def test_unreachable_stub_stops_before_any_probe(tmp_path, probe_env, capsys):
    root = tmp_path / "home"
    root.mkdir()
    make_plan(root, 1, name="probe/plan", mcp_base="http://127.0.0.1:9", tools=TOOLS)
    out = tmp_path / "probe.json"
    assert _probe(root, out) == cc_probe.EXIT_BAD_INPUT
    assert not out.exists()
    assert invocations(probe_env) == []
    assert "stub" in capsys.readouterr().err


def test_probe_writes_a_counts_only_record_that_cc_run_accepts(tmp_path, stub, probe_env, capsys):
    root = _home(tmp_path, stub)
    out = tmp_path / "probe.json"
    assert _probe(root, out) == cc_probe.EXIT_OK
    record = json.loads(out.read_text(encoding="utf-8"))
    assert schema.validate(schema.CC_PROBE, record) == []
    assert record["claude_version"] == "0.0.0-fake (Claude Code)"
    assert record["fallbacks"]["isolation"] == "setting-sources"
    assert "--setting-sources" in record["flags"]
    assert record["history_mode"] == "native"
    assert record["judge_output_format"] == "stream-json"
    assert record["cache_write_lifetime"] == "5m"
    assert set(record["probes"]) == set(cc_probe.PROBE_IDS)
    probes = record["probes"]
    assert probes["stub"]["booleans"] == {"initialize_ok": True, "tools_list_ok": True}
    assert probes["login"]["booleans"]["login_ok"] is True
    on, off = probes["isolation_on"], probes["isolation_off"]
    assert on["booleans"]["date_present"] is False and off["booleans"]["date_present"] is True
    assert on["counts"]["reminders"] == 0 and off["counts"]["reminders"] == 1
    assert on["booleans"]["env_block_present"] is False
    assert off["booleans"]["env_block_present"] is True
    assert on["counts"]["extra_tools"] == 1  # EndConversation
    assert on["booleans"]["system_exact"] is True
    assert probes["init_tools"]["booleans"]["names_match_table"] is True
    assert probes["schemas_up_front"]["booleans"]["schemas_up_front"] is True
    assert probes["native_history"]["booleans"]["history_as_turns"] is True
    effort = probes["effort"]["counts"]
    assert effort["thinking_tokens_low"] < effort["thinking_tokens_medium"]
    assert probes["determinism"]["counts"]["cases"] == 2
    assert probes["determinism"]["counts"]["runs"] == 6
    assert probes["determinism"]["counts"]["cases_with_distinct_outputs"] == 0
    assert probes["model_usage"]["booleans"]["foreign_seen"] is False
    assert probes["utilization"]["counts"]["invocations"] == len(invocations(probe_env))
    bodies = list((root / cc_probe.REQUESTS_DIR).rglob("*.json"))
    assert bodies, "request bodies go under cc/requests"
    captured = capsys.readouterr()
    for text in (PROMPT_TEXT, SYSTEM_TEXT, "Fake reply text", "Today's date", "probe lamp"):
        assert text not in out.read_text(encoding="utf-8")
        assert text not in captured.out and text not in captured.err
    run_root = tmp_path / "run-home"
    run_root.mkdir()
    plan = make_plan(run_root, 1)
    argv = ["--root", str(run_root), "--plan", str(plan), "--probe", str(out)]
    argv += ["--claude", fake_command(), "--stop-usd", "1"]
    assert cc_run.main(argv) == cc_run.EXIT_OK


def test_every_probe_command_keeps_tools_off_and_strict_mcp(tmp_path, stub, probe_env):
    """The isolation set goes on and off; `--tools ""` and `--strict-mcp-config` never do."""
    root = _home(tmp_path, stub)
    assert _probe(root, tmp_path / "probe.json") == cc_probe.EXIT_OK
    runs = invocations(probe_env)
    assert runs
    for call in runs:
        argv = call["argv"]
        assert argv[argv.index("--tools") + 1] == ""
        assert "--strict-mcp-config" in argv

    def isolating(argv: list[str]) -> bool:
        return "--setting-sources" in argv or "--restricted" in argv

    isolated = [c for c in runs if isolating(c["argv"])]
    open_runs = [c for c in runs if not isolating(c["argv"])]
    assert isolated and open_runs
    assert all(c["env"]["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1" for c in isolated)
    assert all("--settings" in c["argv"] for c in isolated)
    assert all("--settings" not in c["argv"] for c in open_runs)
    assert all(c["env"]["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] is None for c in open_runs)
    assert all(c["env"]["OTEL_LOG_RAW_API_BODIES"].startswith("file:") for c in runs)
    for call in runs:
        target = Path(call["env"]["OTEL_LOG_RAW_API_BODIES"][len("file:") :]).resolve()
        assert target.is_relative_to((root / cc_probe.REQUESTS_DIR).resolve())
        assert Path(call["cwd"]).resolve() == (root / cc_run.SCRATCH_DIR).resolve()


def test_isolation_falls_back_to_restricted(tmp_path, stub, probe_env, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_REJECT", "--setting-sources")
    root = _home(tmp_path, stub)
    out = tmp_path / "probe.json"
    assert _probe(root, out) == cc_probe.EXIT_OK
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["fallbacks"]["isolation"] == "restricted"
    assert "--restricted" in record["flags"] and "--setting-sources" not in record["flags"]
    assert record["probes"]["flags"]["booleans"]["setting_sources_accepted"] is False
    assert record["probes"]["flags"]["booleans"]["restricted_accepted"] is True


def test_judge_falls_back_to_json_output(tmp_path, stub, probe_env, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_NO_STREAM_STRUCTURED", "1")
    root = _home(tmp_path, stub)
    out = tmp_path / "probe.json"
    assert _probe(root, out) == cc_probe.EXIT_OK
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["judge_output_format"] == "json"
    judge = record["probes"]["judge_output"]["booleans"]
    assert judge == {"structured_in_stream": False, "structured_in_json": True}


def test_determinism_counts_distinct_outputs(tmp_path, stub, probe_env, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_VARY", "1")
    root = _home(tmp_path, stub)
    out = tmp_path / "probe.json"
    assert _probe(root, out) == cc_probe.EXIT_OK
    counts = json.loads(out.read_text(encoding="utf-8"))["probes"]["determinism"]["counts"]
    assert counts["cases_with_distinct_outputs"] == 2
    assert counts["first_round_flips"] == 0


def test_no_isolation_set_accepted_fails_the_probe(tmp_path, stub, probe_env, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_REJECT", "--setting-sources,--restricted")
    root = _home(tmp_path, stub)
    out = tmp_path / "probe.json"
    assert _probe(root, out) == cc_probe.EXIT_PARTIAL
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["probes"]["flags"]["verdict"] == "fail"


def test_api_key_set_refuses_before_the_stub_check_or_any_subprocess(
    tmp_path, stub, probe_env, monkeypatch, capsys
):
    """R13: the probe refuses as `cc_run` does, before the stub, `--version` or any file."""
    root = _home(tmp_path, stub)
    out = tmp_path / "probe.json"
    claude, marker = tripwire(tmp_path)
    before = snapshot(tmp_path)
    monkeypatch.setenv(API_KEY_ENV, API_KEY_VALUE)
    forbid_subprocesses(monkeypatch)
    argv = ["--root", str(root), "--out", str(out), "--claude", claude]
    assert cc_probe.main(argv) == cc_probe.EXIT_REFUSED
    captured = capsys.readouterr()
    assert captured.out == ""
    assert len(captured.err.splitlines()) == 1
    assert API_KEY_ENV in captured.err and "unset" in captured.err
    assert API_KEY_VALUE not in captured.out + captured.err
    assert _StubHandler.seen == []
    assert not marker.exists() and not out.exists()
    assert invocations(probe_env) == []
    after = snapshot(tmp_path)
    assert after == before
    assert not any(API_KEY_VALUE.encode() in data for data in after.values())


def test_an_empty_api_key_does_not_refuse_and_the_login_probe_reads_false(
    tmp_path, stub, probe_env, monkeypatch
):
    monkeypatch.setenv(API_KEY_ENV, "")
    root = _home(tmp_path, stub)
    out = tmp_path / "probe.json"
    assert _probe(root, out) == cc_probe.EXIT_OK
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["probes"]["login"]["booleans"]["api_key_env"] is False
