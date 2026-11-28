"""A fake `claude` CLI for the `cc_run` and `cc_probe` tests and H7's dry run.

Standard library only, so it runs as `python fake_claude.py` on Windows and in the container.
It answers `--version`, rejects any option it does not know (as the real CLI does), reads the
prompt on stdin, prints canned stream-json (or one JSON result with `--output-format json`)
and, when `OTEL_LOG_RAW_API_BODIES=file:<dir>` is set, writes one fake raw request body there.
Every text it prints is invented.

Scenarios come from the environment:

- `FAKE_CLAUDE_SCENARIO`: comma-separated outcomes, one per invocation in order (the last one
  repeats): `ok`, `pause` (ok, with utilization 0.9), `limit` (a session-limit result),
  `rejected` (a rejected rate limit and an error result) or `crash` (no result, exit 1).
- `FAKE_CLAUDE_STATE`: a directory holding the invocation counter; needed for a sequence.
- `FAKE_CLAUDE_COST`: each run's `total_cost_usd` (default 0.01).
- `FAKE_CLAUDE_RESETS_AT`: the `resetsAt` epoch of every rate-limit event.
- `FAKE_CLAUDE_NO_RESETS`: when set, a `limit` run emits no rate-limit event at all.
- `FAKE_CLAUDE_VERSION`: the version to report (default `VERSION`).
- `FAKE_CLAUDE_REJECT`: comma-separated options to refuse as unknown, to exercise fallbacks.
- `FAKE_CLAUDE_TOOLS`: comma-separated MIST tool names the stub would list.
- `FAKE_CLAUDE_NO_STREAM_STRUCTURED`: when set, a stream-json result omits `structured_output`.
- `FAKE_CLAUDE_VARY`: when set, the reply text carries the invocation number.
- `FAKE_CLAUDE_LOG`: a JSON-lines file; each invocation appends its argv, cwd, the stdin
  sha256 and the isolation environment, so tests can check the command without the prompt.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

VERSION = "0.0.0-fake (Claude Code)"
OUTPUT_TEXT = "Fake reply text from the fake CLI."
MODELS = {"sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}
THINKING = {"low": 120, "medium": 480}
ISOLATION_ENV = (
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY",
    "CLAUDE_CODE_DISABLE_ATTACHMENTS",
    "ENABLE_TOOL_SEARCH",
)
VALUED = {
    "--model",
    "--effort",
    "--system-prompt-file",
    "--tools",
    "--mcp-config",
    "--allowedTools",
    "--permission-prompts",
    "--setting-sources",
    "--settings",
    "--output-format",
    "--max-turns",
    "--json-schema",
    "--resume",
}
SWITCHES = {"-p", "--print", "--strict-mcp-config", "--verbose", "--fork-session", "--restricted"}
UNISOLATED_REMINDER = (
    "<system-reminder>\nToday's date is 2026-11-27.\n# claudeMd\nfake memory line\n"
    "</system-reminder>"
)
UNISOLATED_ENV_BLOCK = "<env>\nWorking directory: /fake\nPlatform: fake\n</env>"


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


def _parse(argv: list[str]) -> tuple[dict, set[str]] | str:
    rejected = {o for o in os.environ.get("FAKE_CLAUDE_REJECT", "").split(",") if o}
    values: dict[str, str] = {}
    switches: set[str] = set()
    i = 0
    while i < len(argv):
        token = argv[i]
        if token in rejected or (token not in VALUED and token not in SWITCHES):
            return f"error: unknown option '{token}'"
        if token in VALUED:
            if i + 1 >= len(argv):
                return f"error: option '{token}' argument missing"
            values[token] = argv[i + 1]
            i += 2
        else:
            switches.add(token)
            i += 1
    return values, switches


def _invocation() -> int:
    state = os.environ.get("FAKE_CLAUDE_STATE")
    if not state:
        return 1
    directory = Path(state)
    directory.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        try:
            os.close(os.open(directory / f"inv-{n}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return n
        except FileExistsError:
            n += 1


def _scenario(n: int) -> str:
    items = [s.strip() for s in os.environ.get("FAKE_CLAUDE_SCENARIO", "ok").split(",") if s]
    return items[min(n, len(items)) - 1] if items else "ok"


def _emit(event: dict) -> None:
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def _transcript(path: str) -> list[dict]:
    messages = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            if isinstance(entry.get("message"), dict):
                messages.append(entry["message"])
    return messages


def _write_body(values: dict, isolated: bool, tools: list[str], prompt: str, n: int) -> None:
    target = os.environ.get("OTEL_LOG_RAW_API_BODIES", "")
    if not target.startswith("file:"):
        return
    directory = Path(target[len("file:") :])
    directory.mkdir(parents=True, exist_ok=True)
    system_text = ""
    if "--system-prompt-file" in values:
        system_text = Path(values["--system-prompt-file"]).read_text(encoding="utf-8")
    system = [{"type": "text", "text": system_text}]
    content = [{"type": "text", "text": prompt}]
    if not isolated:
        system.append({"type": "text", "text": UNISOLATED_ENV_BLOCK})
        content.insert(0, {"type": "text", "text": UNISOLATED_REMINDER})
    messages = _transcript(values["--resume"]) if "--resume" in values else []
    messages.append({"role": "user", "content": content})
    deferred = os.environ.get("ENABLE_TOOL_SEARCH") != "false"
    body_tools = []
    if tools:
        body_tools.append({"name": "EndConversation", "input_schema": {"type": "object"}})
    if deferred and tools:
        body_tools.append({"name": "ToolSearch", "input_schema": {"type": "object"}})
    for name in tools:
        entry = {"name": name, "input_schema": {"type": "object", "properties": {}}}
        if deferred:
            entry = {"name": name, "defer_loading": True}
        body_tools.append(entry)
    body = {
        "model": MODELS.get(values.get("--model", ""), "claude-fake"),
        "max_tokens": 32000,
        "system": system,
        "messages": messages,
        "tools": body_tools,
    }
    (directory / f"body-{n}.json").write_text(json.dumps(body), encoding="utf-8")


def main(argv: list[str]) -> int:
    if argv == ["--version"]:
        print(os.environ.get("FAKE_CLAUDE_VERSION", VERSION))
        return 0
    parsed = _parse(argv)
    if isinstance(parsed, str):
        return _fail(parsed)
    values, switches = parsed
    if "-p" not in switches and "--print" not in switches:
        return _fail("error: the fake runs in print mode only")
    stdin = sys.stdin.buffer.read()
    n = _invocation()
    log = os.environ.get("FAKE_CLAUDE_LOG")
    if log:
        entry = {
            "argv": argv,
            "cwd": os.getcwd(),
            "stdin_sha256": hashlib.sha256(stdin).hexdigest(),
            "env": {k: os.environ.get(k) for k in ISOLATION_ENV + ("OTEL_LOG_RAW_API_BODIES",)},
        }
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
    scenario = _scenario(n)
    model = MODELS.get(values.get("--model", ""), "claude-fake")
    isolated = ("--setting-sources" in values or "--restricted" in switches) and os.environ.get(
        "CLAUDE_CODE_DISABLE_CLAUDE_MDS"
    ) == "1"
    names = [t for t in os.environ.get("FAKE_CLAUDE_TOOLS", "query_vault").split(",") if t]
    mcp_tools = []
    if "--mcp-config" in values:
        mcp_tools = [
            "mcp__mist__" + "".join(c if c.isalnum() or c in "_-" else "_" for c in t)
            for t in names
        ]
    builtin = [] if values.get("--tools") == "" else ["Bash", "Read"]
    _write_body(values, isolated, mcp_tools, stdin.decode("utf-8"), n)
    fmt = values.get("--output-format", "text")
    resets = int(os.environ.get("FAKE_CLAUDE_RESETS_AT", "4102444800"))
    cost = float(os.environ.get("FAKE_CLAUDE_COST", "0.01"))
    text = OUTPUT_TEXT + (f" {n}" if os.environ.get("FAKE_CLAUDE_VARY") else "")
    judge = "--json-schema" in values
    result = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "duration_ms": 1000,
        "ttft_ms": 300,
        "num_turns": 1 if judge or not mcp_tools else 2,
        "result": text,
        "total_cost_usd": cost,
        "usage": {
            "input_tokens": 50,
            "output_tokens": 20,
            "cache_read_input_tokens": 4000,
            "cache_creation_input_tokens": 500,
            "cache_creation": {"ephemeral_5m_input_tokens": 500, "ephemeral_1h_input_tokens": 0},
        },
        "modelUsage": {
            model: {
                "inputTokens": 50,
                "outputTokens": 20,
                "thinkingTokens": THINKING.get(values.get("--effort", ""), 0),
                "costUSD": cost,
            }
        },
        "session_id": f"fake-{n}",
    }
    if judge and (fmt == "json" or not os.environ.get("FAKE_CLAUDE_NO_STREAM_STRUCTURED")):
        result["structured_output"] = {"ok": True}
    if fmt == "json":
        _emit(result)
        return 0
    if fmt != "stream-json" or "--verbose" not in switches:
        return _fail("error: the fake prints stream-json with --verbose or json only")
    _emit(
        {
            "type": "system",
            "subtype": "init",
            "model": model,
            "tools": builtin + mcp_tools,
            "mcp_servers": [{"name": "mist", "status": "connected"}] if mcp_tools else [],
            "session_id": f"fake-{n}",
        }
    )
    if scenario == "crash":
        return _fail("error: the fake crashed")
    if scenario == "limit":
        if not os.environ.get("FAKE_CLAUDE_NO_RESETS"):
            info = {"status": "allowed_warning", "utilization": 1.0, "resetsAt": resets}
            _emit({"type": "rate_limit_event", "rate_limit_info": info})
        notice = "You've hit your session limit - resets 3pm"
        message = {
            "id": "msg_fake_limit",
            "model": "<synthetic>",
            "role": "assistant",
            "content": [{"type": "text", "text": notice}],
            "stop_reason": "stop_sequence",
        }
        _emit({"type": "assistant", "message": message, "parent_tool_use_id": None})
        _emit(
            {
                "type": "result",
                "subtype": "success",
                "is_error": True,
                "result": notice,
                "total_cost_usd": 0,
                "usage": {},
                "modelUsage": {},
                "session_id": f"fake-{n}",
            }
        )
        return 1
    if scenario == "rejected":
        info = {"status": "rejected", "utilization": 1.0, "resetsAt": resets}
        _emit({"type": "rate_limit_event", "rate_limit_info": info})
        _emit(
            {
                "type": "result",
                "subtype": "error_during_execution",
                "is_error": True,
                "total_cost_usd": 0,
                "usage": {},
                "modelUsage": {},
                "session_id": f"fake-{n}",
            }
        )
        return 1
    if mcp_tools and not judge:
        call = {
            "type": "tool_use",
            "id": "toolu_fake_1",
            "name": mcp_tools[0],
            "input": {"query": "fake"},
        }
        message = {
            "id": "msg_fake_1",
            "model": model,
            "role": "assistant",
            "content": [call],
            "stop_reason": "tool_use",
        }
        _emit({"type": "assistant", "message": message, "parent_tool_use_id": None})
        reply = {"type": "tool_result", "tool_use_id": "toolu_fake_1", "content": "fake"}
        _emit(
            {
                "type": "user",
                "message": {"role": "user", "content": [reply]},
                "parent_tool_use_id": None,
            }
        )
    utilization = 0.9 if scenario == "pause" else 0.1
    info = {"status": "allowed", "utilization": utilization, "resetsAt": resets}
    _emit({"type": "rate_limit_event", "rate_limit_info": info})
    message = {
        "id": "msg_fake_2",
        "model": model,
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
    }
    _emit({"type": "assistant", "message": message, "parent_tool_use_id": None})
    _emit(result)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
