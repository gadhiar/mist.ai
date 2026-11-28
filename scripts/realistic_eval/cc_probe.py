"""Probe the installed Claude Code CLI for isolation and fidelity, and write `cc-probe/1` (H7).

    python -m scripts.realistic_eval.cc_probe --root <home> --out <json> --claude <path>
        [--plan <dir>] [--repeat-cases 10] [--repeats 3] [--telemetry]

Raj runs this from his own terminal at H7, after the lead has started the stub server and
prepared the probe runs with `cc prepare --out <root>/cc/probe/plan`. Every later `cc_run`
builds its commands from the record this writes, so the candidates D8 names live here and
nowhere else: the base set (`BASE_FLAGS`, which keeps `--tools ""` and `--strict-mcp-config`
on every probe command), the isolation set (`ISOLATION_CANDIDATES`, tried in order, plus
`ISOLATION_ENV` and the run's `settings.json`), the arm and judge flags, the output flags and
the per-run options.

Order. First the stub must answer MCP `initialize` and `tools/list` at the first probe run's
URL, from the host, over standard-library HTTP (design round 2, S6); if it does not, nothing
else runs and no record is written. Then, by probe id (`PROBE_IDS`):

- `scratch`: no CLAUDE.md in the run cwd `<root>/cc/scratch/` or any parent.
- `flags`: each isolation candidate on the first probe run; the first accepted is chosen.
- `login`: the chosen run succeeds under the isolation set; whether `ANTHROPIC_API_KEY` is set
  (always false now, since the script refuses to start while it is).
- `isolation_on`, `isolation_off`: the raw request body (`OTEL_LOG_RAW_API_BODIES=file:<dir>`)
  with the isolation set on and off, and what it holds beyond MIST's request: tools beyond the
  run's own, reminders and their estimated tokens, a date or an environment block, residual
  tokens, `max_tokens`, and whether the system text arrives exactly.
- `init_tools`: the tool names in `system/init` against the run's name table.
- `schemas_up_front`: every MIST tool in the body with its schema, none deferred.
- `cache_lifetime`: the cache-write lifetime seen in usage.
- `native_history`: resuming a synthesized transcript (`--resume <path> --fork-session`); the
  native path is chosen only if the body shows the history as real assistant turns.
- `effort`: thinking tokens at low and medium effort.
- `judge_output`: whether a `--json-schema` run's stream-json result carries
  `structured_output`, else whether `--output-format json` does.
- `determinism`: the first `--repeat-cases` runs, `--repeats` times each; distinct outputs and
  first-round call flips are counted (pass flips come from grading the saved streams).
- `model_usage`: `modelUsage` keys, and whether any is outside the requested family.
- `utilization`: utilization per 20 invocations, from the rate-limit events.

Request bodies go to `<root>/cc/requests/<probe id>/<key>.<n>/` and raw streams to
`<root>/cc/probe/raw/<probe id>/`; neither is printed. The record and the output hold counts,
booleans and short verdict words only. A usage limit mid-probe stops the probe (exit 3, no
record). `ANTHROPIC_API_KEY` set and non-empty refuses the probe at start (exit 3), before the
stub check, any subprocess or any file: Claude Code would bill that key instead of the
subscription. Exit 0 when every probe ran, 2 on a bad argument or input or an unreachable stub,
5 when no isolation set was accepted (the record is written with the failure).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
import uuid
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from . import cc_run
from .schema import CC_PROBE, CC_RUN, canonical_json, validate

EXIT_OK, EXIT_BAD_INPUT, EXIT_REFUSED, EXIT_PARTIAL = 0, 2, 3, 5
PROBE_PLAN_DIR = "cc/probe/plan"
PROBE_RAW_DIR = "cc/probe/raw"
REQUESTS_DIR = "cc/requests"
NATIVE_DIR = "cc/probe/native"
JUDGE_DIR = "cc/probe/judge"
STUB_TIMEOUT_S = 10
MCP_PROTOCOL = "2025-06-18"
CHARS_PER_TOKEN = 4
"""A rough token estimate for residual text; the body is never tokenized here."""

BASE_FLAGS = ["-p", "--tools", "", "--strict-mcp-config"]
ISOLATION_CANDIDATES = (
    ("setting-sources", ["--setting-sources", ""]),
    ("restricted", ["--restricted"]),
)
ISOLATION_ENV = {
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",
    "ENABLE_TOOL_SEARCH": "false",
}
TELEMETRY_ENV = {"CLAUDE_CODE_ENABLE_TELEMETRY": "1"}
ARM_FLAGS = ["--allowedTools", "mcp__mist__*", "--permission-prompts", "none", "--max-turns", "8"]
JUDGE_FLAGS = ["--max-turns", "3"]
OUTPUT_FLAGS = {
    "stream-json": ["--output-format", "stream-json", "--verbose"],
    "json": ["--output-format", "json"],
}
RUN_OPTIONS = {
    "model": ["--model", "{}"],
    "effort": ["--effort", "{}"],
    "system_file": ["--system-prompt-file", "{}"],
    "mcp_config": ["--mcp-config", "{}"],
    "settings": ["--settings", "{}"],
    "json_schema": ["--json-schema", "{}"],
    "native_history": ["--resume", "{}", "--fork-session"],
}
SETTINGS = {"disableAllHooks": True, "switchModelsOnFlag": False}

PROBE_IDS = (
    "stub",
    "scratch",
    "flags",
    "login",
    "isolation_on",
    "isolation_off",
    "init_tools",
    "schemas_up_front",
    "cache_lifetime",
    "native_history",
    "effort",
    "judge_output",
    "determinism",
    "model_usage",
    "utilization",
)

NATIVE_USER = "Probe history question: which colour is the probe lamp?"
NATIVE_ASSISTANT = "Probe history answer: the probe lamp is teal."
JUDGE_SYSTEM = "You check a probe. Answer only through the given schema."
JUDGE_PROMPT = "Set ok to true."
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}

_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)
_DATE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|today'?s date|current date|\b(?:january|february|march|april|may|"
    r"june|july|august|september|october|november|december) \d{1,2},? \d{4}\b",
    re.IGNORECASE,
)
_ENV_BLOCK = re.compile(r"<env>|working directory:|platform:|os version:", re.IGNORECASE)


class StubError(RuntimeError):
    """The stub MCP server did not answer as an MCP server."""


class ProbeLimitError(RuntimeError):
    """A usage limit or a rejected rate limit stopped the probe."""


# --------------------------------------------------------------------------- stub check


def _jsonrpc(body: bytes, content_type: str) -> dict:
    text = body.decode("utf-8", errors="replace")
    if "text/event-stream" in content_type:
        for line in text.splitlines():
            if line.startswith("data:"):
                message = json.loads(line[len("data:") :].strip())
                if isinstance(message, dict) and ("result" in message or "error" in message):
                    return message
        raise StubError("no JSON-RPC message in the event stream")
    message = json.loads(text)
    if not isinstance(message, dict):
        raise StubError("the reply is not a JSON-RPC object")
    return message


def _post(
    opener: urllib.request.OpenerDirector,
    url: str,
    payload: Mapping,
    headers: Mapping[str, str],
    timeout: float,
) -> tuple[int, str | None, dict | None]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **headers,
        },
        method="POST",
    )
    with opener.open(request, timeout=timeout) as response:
        status = response.status
        if status >= 400:
            raise StubError(f"HTTP {status}")
        session = response.headers.get("mcp-session-id")
        body = response.read()
        content_type = response.headers.get("Content-Type", "")
    if "id" not in payload:
        return status, session, None
    return status, session, _jsonrpc(body, content_type)


def stub_check(url: str, timeout: float = STUB_TIMEOUT_S) -> dict:
    """Speak MCP to the stub at `url`: `initialize`, the initialized notice, `tools/list`.

    Proxies are bypassed: the stub is published on the host's loopback address only.

    Raises:
        StubError: The stub is unreachable or does not answer as an MCP server.
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    init = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": MCP_PROTOCOL,
            "capabilities": {},
            "clientInfo": {"name": "cc_probe", "version": "1"},
        },
    }
    try:
        _, session, reply = _post(opener, url, init, {}, timeout)
        result = (reply or {}).get("result")
        if not isinstance(result, Mapping):
            raise StubError("initialize returned no result")
        headers = {"mcp-protocol-version": str(result.get("protocolVersion") or MCP_PROTOCOL)}
        if session:
            headers["mcp-session-id"] = session
        notice = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        _post(opener, url, notice, headers, timeout)
        listing = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        _, _, reply = _post(opener, url, listing, headers, timeout)
    except (OSError, urllib.error.URLError, ValueError) as exc:
        raise StubError(type(exc).__name__) from None
    tools = ((reply or {}).get("result") or {}).get("tools")
    if not isinstance(tools, list):
        raise StubError("tools/list returned no tools")
    return {"initialize_ok": True, "tools_list_ok": True, "tools": len(tools)}


# --------------------------------------------------------------------------- bodies


def read_bodies(directory: Path) -> list[dict]:
    """The request bodies logged under `directory`: any JSON object holding `messages`.

    A file may hold one JSON document or JSON lines, and a body may sit inside a wrapper;
    every nested object with a `messages` list counts, in file-name order.
    """
    bodies: list[dict] = []
    if not Path(directory).is_dir():
        return bodies
    for path in sorted(p for p in Path(directory).rglob("*") if p.is_file()):
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            documents = [json.loads(text)]
        except ValueError:
            documents = []
            for line in text.splitlines():
                try:
                    documents.append(json.loads(line))
                except ValueError:
                    continue
        for document in documents:
            bodies.extend(_find_bodies(document))
    return bodies


def _find_bodies(value: object) -> Iterable[dict]:
    if isinstance(value, dict):
        if isinstance(value.get("messages"), list):
            yield value
            return
        for inner in value.values():
            yield from _find_bodies(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _find_bodies(inner)
    elif isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            yield from _find_bodies(json.loads(value))
        except ValueError:
            return


def _block_texts(content: object) -> list[str]:
    if isinstance(content, str):
        return [content]
    texts = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                texts.append(str(block.get("text") or ""))
    return texts


def _without(text: str, part: str) -> str:
    return text.replace(part, "", 1) if part else text


def analyze_body(
    bodies: Sequence[Mapping], system_text: str, prompt_text: str, mist_tools: Iterable[str]
) -> tuple[dict, dict]:
    """Counts and booleans for what a logged request holds beyond MIST's own request.

    MIST's request here is the run's system text, its prompt and its tools; whatever else the
    body carries is residual. The body that carries the run's system text is analysed (else
    the first one).
    """
    mist_tools = set(mist_tools)
    if not bodies:
        return {"bodies": 0}, {"bodies_captured": False}
    body = next(
        (
            b
            for b in bodies
            if system_text and system_text in "".join(_block_texts(b.get("system")))
        ),
        bodies[0],
    )
    system_parts = _block_texts(body.get("system"))
    system_joined = "".join(system_parts)
    user_texts: list[str] = []
    assistant_turns = 0
    for message in body.get("messages") or []:
        if not isinstance(message, Mapping):
            continue
        if message.get("role") == "assistant":
            assistant_turns += 1
        else:
            user_texts += _block_texts(message.get("content"))
    users = "\n".join(user_texts)
    residual = _without(system_joined, system_text) + "\n" + _without(users, prompt_text)
    reminders = _REMINDER.findall(residual)
    tools = [t for t in body.get("tools") or [] if isinstance(t, Mapping)]
    names = [str(t.get("name")) for t in tools]
    mist = [t for t in tools if t.get("name") in mist_tools]
    deferred = [t for t in mist if t.get("defer_loading") or "input_schema" not in t]
    max_tokens = body.get("max_tokens")
    counts = {
        "bodies": len(bodies),
        "tools": len(tools),
        "extra_tools": sum(1 for n in names if n not in mist_tools),
        "mist_tools": len(mist),
        "deferred_tools": len(deferred),
        "reminders": len(reminders),
        "reminder_tokens": sum(len(r) for r in reminders) // CHARS_PER_TOKEN,
        "residual_tokens": len(residual.strip()) // CHARS_PER_TOKEN,
        "assistant_turns": assistant_turns,
        "max_tokens": max_tokens if isinstance(max_tokens, int) else None,
    }
    booleans = {
        "bodies_captured": True,
        "system_exact": system_text in system_parts or system_joined == system_text,
        "prompt_present": bool(prompt_text) and prompt_text in users,
        "date_present": bool(_DATE.search(residual)),
        "env_block_present": bool(_ENV_BLOCK.search(residual)),
        "tool_search_present": any("toolsearch" in n.lower() for n in names),
    }
    return counts, booleans


# --------------------------------------------------------------------------- streams


def _result(events: Sequence[Mapping]) -> Mapping:
    results = [e for e in events if e.get("type") == "result"]
    return results[-1] if results else {}


def _init(events: Sequence[Mapping]) -> Mapping:
    for event in events:
        if event.get("type") == "system" and event.get("subtype") == "init":
            return event
    return {}


def _model_usage(events: Sequence[Mapping]) -> Mapping:
    usage = _result(events).get("modelUsage")
    return usage if isinstance(usage, Mapping) else {}


def _thinking(events: Sequence[Mapping]) -> int:
    total = 0
    for usage in _model_usage(events).values():
        value = usage.get("thinkingTokens") if isinstance(usage, Mapping) else None
        if isinstance(value, int) and not isinstance(value, bool):
            total += value
    return total


def _cache_creation(events: Sequence[Mapping]) -> tuple[int, int]:
    usage = _result(events).get("usage")
    creation = usage.get("cache_creation") if isinstance(usage, Mapping) else None
    if not isinstance(creation, Mapping):
        return 0, 0
    five = creation.get("ephemeral_5m_input_tokens")
    hour = creation.get("ephemeral_1h_input_tokens")
    return (five if isinstance(five, int) else 0), (hour if isinstance(hour, int) else 0)


def _signature(events: Sequence[Mapping]) -> tuple[str, str]:
    """The reply and the first round's calls, compared in memory and never stored."""
    first_id, calls = None, []
    for event in events:
        message = event.get("message")
        if event.get("type") != "assistant" or not isinstance(message, Mapping):
            continue
        if event.get("parent_tool_use_id") is not None:
            continue
        if first_id is None:
            first_id = message.get("id")
        if message.get("id") != first_id:
            break
        for block in message.get("content") or []:
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                calls.append([block.get("name"), block.get("input")])
    reply = _result(events).get("result")
    return str(reply), canonical_json(calls)


# --------------------------------------------------------------------------- the prober


def _probe(verdict: str, counts: Mapping | None = None, booleans: Mapping | None = None) -> dict:
    return {"verdict": verdict, "counts": dict(counts or {}), "booleans": dict(booleans or {})}


@dataclass(slots=True)
class Prober:
    """Runs probe invocations through `cc_run.run_once` and keeps the cross-probe tallies."""

    claude: Sequence[str]
    root: Path
    version: str
    telemetry: bool = False
    invocations: int = 0
    utilization: list[tuple[int, float]] = field(default_factory=list)
    model_keys: set[str] = field(default_factory=set)
    foreign_runs: int = 0
    cache: list[tuple[int, int]] = field(default_factory=list)

    def draft(
        self,
        isolation: Sequence[str] | None,
        *,
        history_mode: str = "embedded",
        judge_output_format: str = "stream-json",
    ) -> dict:
        """A probe record to build commands from; `isolation=None` turns the isolation off."""
        options = dict(RUN_OPTIONS)
        if isolation is None:
            options.pop("settings")
        return {
            "schema": CC_PROBE,
            "claude_version": self.version,
            "flags": BASE_FLAGS + list(isolation or []),
            "arm_flags": list(ARM_FLAGS),
            "judge_flags": list(JUDGE_FLAGS),
            "output_flags": {k: list(v) for k, v in OUTPUT_FLAGS.items()},
            "run_options": options,
            "env": dict(ISOLATION_ENV) if isolation is not None else {},
            "fallbacks": {},
            "history_mode": history_mode,
            "judge_output_format": judge_output_format,
            "cache_write_lifetime": None,
            "probes": {},
        }

    def invoke(self, probe_id: str, draft: Mapping, record: Mapping) -> tuple[list, Path]:
        """One invocation; returns its events and the directory its request bodies went to.

        Raises:
            ProbeLimitError: The run hit a usage limit or a rejected rate limit.
            cc_run.RunRecordError: The record cannot be run.
        """
        self.invocations += 1
        n, key = self.invocations, str(record["run_key"])
        requests = Path(self.root) / REQUESTS_DIR / probe_id / f"{key}.{n}"
        env: dict[str, str | None] = {"OTEL_LOG_RAW_API_BODIES": f"file:{requests.resolve()}"}
        if self.telemetry:
            env.update(TELEMETRY_ENV)
        if not draft["env"]:
            env.update(dict.fromkeys(ISOLATION_ENV))
        raw = Path(self.root) / PROBE_RAW_DIR / probe_id / f"{key}.{n}.jsonl"
        result = cc_run.run_once(self.claude, draft, record, self.root, raw_path=raw, env_extra=env)
        if result.outcome in cc_run.LIMITS:
            raise ProbeLimitError(result.outcome)
        events = list(result.events)
        for event in events:
            if event.get("type") == "rate_limit_event":
                info = event.get("rate_limit_info")
                info = info if isinstance(info, Mapping) else event
                value = info.get("utilization")
                if isinstance(value, int | float) and not isinstance(value, bool):
                    self.utilization.append((n, float(value)))
        family = str(record["model"]).lower()
        keys = {str(k) for k in _model_usage(events)}
        self.model_keys |= keys
        if any(family not in k.lower() for k in keys):
            self.foreign_runs += 1
        self.cache.append(_cache_creation(events))
        return events, requests

    def texts(self, record: Mapping) -> tuple[str, str]:
        """The run's system text and prompt, read for comparison and never printed."""
        system = cc_run.resolve_under(self.root, record["system_file"])
        prompt = cc_run.resolve_under(self.root, record["prompt_file"])
        return system.read_text(encoding="utf-8"), prompt.read_text(encoding="utf-8")


def _ok(events: Sequence[Mapping]) -> bool:
    result = _result(events)
    return bool(result) and not result.get("is_error") and result.get("subtype") == "success"


def scratch_check(root: Path) -> dict:
    """CLAUDE.md files in the run cwd or any parent, which Claude Code would read."""
    scratch = (Path(root) / cc_run.SCRATCH_DIR).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    found = 0
    for directory in (scratch, *scratch.parents):
        for name in ("CLAUDE.md", "CLAUDE.local.md", ".claude/CLAUDE.md"):
            if (directory / name).is_file():
                found += 1
    return _probe(
        "pass" if found == 0 else "fail", {"claude_md_found": found}, {"clean": not found}
    )


def _native_record(prober: Prober, record: Mapping) -> dict:
    """The first probe run with a synthesized two-message transcript to resume."""
    session = str(uuid.uuid4())
    directory = Path(prober.root) / NATIVE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{session}.jsonl"
    now = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    cwd = str((Path(prober.root) / cc_run.SCRATCH_DIR).resolve())
    user_id, assistant_id = str(uuid.uuid4()), str(uuid.uuid4())
    common = {"sessionId": session, "timestamp": now, "cwd": cwd, "version": prober.version}
    lines = [
        {
            **common,
            "type": "user",
            "uuid": user_id,
            "parentUuid": None,
            "isSidechain": False,
            "userType": "external",
            "message": {"role": "user", "content": NATIVE_USER},
        },
        {
            **common,
            "type": "assistant",
            "uuid": assistant_id,
            "parentUuid": user_id,
            "isSidechain": False,
            "userType": "external",
            "message": {
                "id": f"msg_{uuid.uuid4().hex}",
                "type": "message",
                "role": "assistant",
                "model": str(record["model"]),
                "content": [{"type": "text", "text": NATIVE_ASSISTANT}],
                "stop_reason": "end_turn",
            },
        },
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return {**record, "history_mode": "native", "history_file": f"{NATIVE_DIR}/{path.name}"}


def _judge_record(prober: Prober) -> dict:
    directory = Path(prober.root) / JUDGE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "system.txt").write_text(JUDGE_SYSTEM, encoding="utf-8")
    (directory / "prompt.txt").write_text(JUDGE_PROMPT, encoding="utf-8")
    (directory / "schema.json").write_text(json.dumps(JUDGE_SCHEMA), encoding="utf-8")
    (directory / "settings.json").write_text(json.dumps(SETTINGS), encoding="utf-8")
    return {
        "schema": CC_RUN,
        "run_key": "probe.judge",
        "kind": "judge",
        "model": "opus",
        "effort": "low",
        "system_file": f"{JUDGE_DIR}/system.txt",
        "prompt_file": f"{JUDGE_DIR}/prompt.txt",
        "settings_file": f"{JUDGE_DIR}/settings.json",
        "json_schema_file": f"{JUDGE_DIR}/schema.json",
        "mcp_url": None,
        "name_table": {},
        "history_mode": "embedded",
        "departures": {},
    }


def _structured(events: Sequence[Mapping]) -> bool:
    return _result(events).get("structured_output") is not None


def run_probes(
    prober: Prober, records: Sequence[Mapping], stub: Mapping, repeat_cases: int, repeats: int
) -> dict:
    """Every probe after the stub check; returns the `cc-probe/1` record.

    Raises:
        ProbeLimitError: A usage limit stopped the probe.
    """
    first = records[0]
    table = set(first["name_table"].values())
    system_text, prompt_text = prober.texts(first)
    probes: dict[str, dict] = {
        "stub": _probe(
            "pass", {"tools": stub["tools"]}, {k: v for k, v in stub.items() if k != "tools"}
        ),
        "scratch": scratch_check(prober.root),
    }

    accepted: dict[str, bool] = {}
    chosen: tuple[str, list[str], list, Path] | None = None
    for name, tokens in ISOLATION_CANDIDATES:
        events, requests = prober.invoke("flags", prober.draft(tokens), first)
        accepted[name] = _ok(events)
        if accepted[name] and chosen is None:
            chosen = (name, tokens, events, requests)
    probes["flags"] = _probe(
        "pass" if chosen else "fail",
        {},
        {f"{n.replace('-', '_')}_accepted": ok for n, ok in accepted.items()},
    )
    if chosen is None:
        for probe_id in PROBE_IDS:
            probes.setdefault(probe_id, _probe("skipped"))
        record = prober.draft([])
        record.update(fallbacks={"isolation": None}, probes=probes)
        return record
    name, tokens, events, requests = chosen
    on = prober.draft(tokens)

    probes["login"] = _probe(
        "pass",
        {},
        {"login_ok": _ok(events), "api_key_env": bool(os.environ.get(cc_run.API_KEY_ENV))},
    )
    on_counts, on_booleans = analyze_body(read_bodies(requests), system_text, prompt_text, table)
    probes["isolation_on"] = _probe("measured", on_counts, on_booleans)
    off_events, off_requests = prober.invoke("isolation_off", prober.draft(None), first)
    off_counts, off_booleans = analyze_body(
        read_bodies(off_requests), system_text, prompt_text, table
    )
    off_booleans["run_ok"] = _ok(off_events)
    probes["isolation_off"] = _probe("measured", off_counts, off_booleans)

    init_tools = [str(t) for t in _init(events).get("tools") or []]
    servers = _init(events).get("mcp_servers") or []
    mcp = [t for t in init_tools if t.startswith("mcp__mist__")]
    probes["init_tools"] = _probe(
        "pass" if table <= set(init_tools) else "fail",
        {
            "init_tools": len(init_tools),
            "mcp_tools": len(mcp),
            "other_tools": len(init_tools) - len(mcp),
        },
        {
            "names_match_table": table <= set(init_tools),
            "mcp_connected": any(
                isinstance(s, Mapping) and s.get("status") == "connected" for s in servers
            ),
        },
    )
    up_front = (
        on_booleans.get("bodies_captured", False)
        and on_counts.get("mist_tools") == len(table)
        and on_counts.get("deferred_tools") == 0
    )
    probes["schemas_up_front"] = _probe(
        "pass" if up_front else "fail",
        {"deferred_tools": on_counts.get("deferred_tools")},
        {
            "schemas_up_front": bool(up_front),
            "tool_search_present": on_booleans.get("tool_search_present", False),
        },
    )

    native_events, native_requests = prober.invoke(
        "native_history", prober.draft(tokens, history_mode="native"), _native_record(prober, first)
    )
    native_bodies = read_bodies(native_requests)
    as_turns = any(
        isinstance(m, Mapping)
        and m.get("role") == "assistant"
        and NATIVE_ASSISTANT in "".join(_block_texts(m.get("content")))
        for body in native_bodies
        for m in body.get("messages") or []
    )
    history_mode = "native" if as_turns and _ok(native_events) else "embedded"
    probes["native_history"] = _probe(
        history_mode,
        {"bodies": len(native_bodies)},
        {"history_as_turns": as_turns, "run_ok": _ok(native_events)},
    )

    thinking = {}
    for effort in ("low", "medium"):
        effort_events, _ = prober.invoke("effort", on, {**first, "effort": effort})
        thinking[f"thinking_tokens_{effort}"] = _thinking(effort_events)
    probes["effort"] = _probe("measured", thinking)

    judge = _judge_record(prober)
    stream_events, _ = prober.invoke("judge_output", on, judge)
    json_events, _ = prober.invoke(
        "judge_output", prober.draft(tokens, judge_output_format="json"), judge
    )
    in_stream, in_json = _structured(stream_events), _structured(json_events)
    judge_format = "stream-json" if in_stream else "json"
    probes["judge_output"] = _probe(
        judge_format if in_stream or in_json else "fail",
        {},
        {"structured_in_stream": in_stream, "structured_in_json": in_json},
    )

    cases = records[:repeat_cases]
    distinct = flips = runs = 0
    for record in cases:
        signatures = []
        for _ in range(repeats):
            run_events, _ = prober.invoke("determinism", on, record)
            signatures.append(_signature(run_events))
            runs += 1
        distinct += len(set(signatures)) > 1
        flips += len({calls for _, calls in signatures}) > 1
    probes["determinism"] = _probe(
        "measured",
        {
            "cases": len(cases),
            "runs": runs,
            "cases_with_distinct_outputs": distinct,
            "first_round_flips": flips,
        },
    )

    five = sum(c[0] for c in prober.cache)
    hour = sum(c[1] for c in prober.cache)
    lifetime = "1h" if hour else "5m" if five else None
    probes["cache_lifetime"] = _probe(
        lifetime or "none", {"ephemeral_5m_tokens": five, "ephemeral_1h_tokens": hour}
    )
    probes["model_usage"] = _probe(
        "measured",
        {"keys_distinct": len(prober.model_keys), "runs_with_foreign": prober.foreign_runs},
        {"foreign_seen": prober.foreign_runs > 0},
    )
    probes["utilization"] = _probe("measured", _utilization_counts(prober))

    record = prober.draft(tokens, history_mode=history_mode, judge_output_format=judge_format)
    record.update(
        cache_write_lifetime=lifetime,
        fallbacks={"isolation": name, "judge_output": judge_format, "history": history_mode},
        probes=probes,
        probed_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    return record


def _utilization_counts(prober: Prober) -> dict:
    samples = prober.utilization
    counts: dict[str, float | int | None] = {
        "invocations": prober.invocations,
        "samples": len(samples),
        "utilization_first": samples[0][1] if samples else None,
        "utilization_last": samples[-1][1] if samples else None,
        "utilization_per_20": None,
    }
    if len(samples) >= 2 and samples[-1][0] > samples[0][0]:
        (n0, u0), (n1, u1) = samples[0], samples[-1]
        counts["utilization_per_20"] = round((u1 - u0) / (n1 - n0) * 20, 6)
    return counts


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.cc_probe",
        description="Probe the installed Claude Code CLI and write cc-probe/1.",
    )
    parser.add_argument("--root", required=True, type=Path, help="the data home")
    parser.add_argument("--out", required=True, type=Path, help="the cc-probe/1 file to write")
    parser.add_argument("--claude", required=True, help="claude, or python <fake_claude.py>")
    parser.add_argument("--plan", type=Path, default=None, help=f"default <root>/{PROBE_PLAN_DIR}")
    parser.add_argument("--repeat-cases", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--telemetry", action="store_true", help="also set CLAUDE_CODE_ENABLE_TELEMETRY=1"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if cc_run.refuse_api_key("cc_probe"):
        return EXIT_REFUSED
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_BAD_INPUT
    if not args.root.is_dir() or args.repeat_cases < 1 or args.repeats < 1:
        print("--root must be a directory; --repeat-cases and --repeats >= 1", file=sys.stderr)
        return EXIT_BAD_INPUT
    try:
        claude = cc_run.split_claude(args.claude)
        plan = args.plan if args.plan is not None else args.root / PROBE_PLAN_DIR
        records = [r for r in cc_run.read_plan(plan) if r["kind"] == "arm"]
        if not records:
            raise cc_run.RunRecordError("the probe plan holds no arm run")
    except (ValueError, cc_run.RunRecordError) as exc:
        print(f"cc_probe: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    try:
        stub = stub_check(str(records[0]["mcp_url"]))
    except StubError as exc:
        print(
            f"cc_probe: the stub MCP server did not answer ({exc}); start it first", file=sys.stderr
        )
        return EXIT_BAD_INPUT
    try:
        version = cc_run.claude_version(claude)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"cc_probe: claude --version failed: {type(exc).__name__}", file=sys.stderr)
        return EXIT_BAD_INPUT
    prober = Prober(claude, args.root, version, telemetry=args.telemetry)
    try:
        record = run_probes(prober, records, stub, args.repeat_cases, args.repeats)
    except ProbeLimitError as exc:
        print(
            f"cc_probe: stopped by a {exc} after {prober.invocations} invocations; "
            "no record written",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    except (OSError, cc_run.RunRecordError) as exc:
        print(f"cc_probe: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    errors = validate(CC_PROBE, record)
    if errors:
        print(f"cc_probe: the record does not validate: {errors}", file=sys.stderr)
        return EXIT_BAD_INPUT
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    verdicts = Counter(p["verdict"] for p in record["probes"].values())
    summary = ", ".join(f"{pid} {p['verdict']}" for pid, p in record["probes"].items())
    print(f"cc_probe: {prober.invocations} invocations; {summary}")
    print(f"cc_probe: verdicts {dict(sorted(verdicts.items()))}")
    return EXIT_PARTIAL if record["probes"]["flags"]["verdict"] == "fail" else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
