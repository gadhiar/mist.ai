"""Turn Claude Code stream-json into `rec-run/1` records (D8, outputs).

    python -m scripts.realistic_eval.cc parse --raw <dir> --out <jsonl> --root <home>
        [--stub-log <jsonl>]

`--raw` holds one stream per run, `<run key>.jsonl`, the stdout of `claude -p
--output-format stream-json --verbose`. Each key resolves to its `cc-run/1` record through
`RunIndex`, which reads every plan file (`cc-runs.jsonl`) under the data home, so a stream
needs nothing but its file name. One `rec-run/1` is written per stream, with `site: pass1`:

- `output.tool_calls`: the first round's `tool_use` blocks (the first assistant message),
  names mapped back through the run's own name table (D8 row 6). With `--stub-log`, each call
  gets `ok` from the stub's log line for the same key, tool and arguments in the key's last
  attempt; the grader reads it.
- `output.content`: the final reply text; `extra_rounds`: assistant messages after the first
  that call a tool (D8 row 7); `reasoning_present`: a thinking block or thinking tokens;
  `finish_reason`: the last message's stop reason, or the result's subtype when it is not
  `success`.
- `models_seen` from `modelUsage` and the assistant messages; a model outside the arm's family
  sets `error: foreign_model` (D8 row 8), and the row is excluded by the grader.
- `cost_usd` from `total_cost_usd` (a client-side list-price estimate), `usage` from the
  result's token counts, latency `ttft_ms` and `total_ms` (`duration_ms`).
- A usage-limit result, a rejected rate limit, a CLI error or a stream with no result sets
  `error` and `output: null`, never model output.

Departures: the record's prepared rows (4, 5, 6, 10) plus the observed rows `d8_row_7` (extra
rounds) and `d8_row_8` (foreign models).

Standard library only. Output is counts only. Exit 0 when every stream is parsed, 2 on a bad
argument or input, 5 when some streams cannot be resolved to a run (the rest are written).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from ..schema import (
    CC_RUN,
    REC_RUN,
    RecordFileError,
    iter_jsonl,
    sha256_hex,
    validate,
    write_jsonl,
)
from .names import original_name

EXIT_OK, EXIT_BAD_INPUT, EXIT_PARTIAL = 0, 2, 5
PLAN_FILE = "cc-runs.jsonl"
SITE = "pass1"
SYNTHETIC_MODEL = "<synthetic>"
"""The model Claude Code stamps on messages it writes itself, such as a limit notice."""

ERROR_NO_RESULT = "no_result"
ERROR_USAGE_LIMIT = "usage_limit"
ERROR_RATE_LIMITED = "rate_limited"
ERROR_CLI = "cli_error"
ERROR_FOREIGN = "foreign_model"
MAX_TURNS = "error_max_turns"
"""A result subtype the model caused by calling tools on; its output is kept."""

_USAGE_LIMIT = re.compile(
    r"(?:you['’]ve|you have) (?:hit|reached) your (?:[\w-]+ ){0,2}limit|usage limit",
    re.IGNORECASE,
)
_IDENTITY = ("case_id", "arm", "condition", "model", "effort", "request_sha256")


class RunKeyError(ValueError):
    """A run key that names two different runs under the data home."""


# --------------------------------------------------------------------------- run index


class RunIndex:
    """`cc-run/1` records under a data home, by run key, read again on an unknown key.

    Two plans may hold the same key only for the same run (same case, arm, condition, model,
    effort and request); a key with two different runs is ambiguous and refused.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._records: dict[str, dict] = {}
        self._ambiguous: set[str] = set()

    def refresh(self) -> None:
        """Re-read every plan under the home, so a key prepared after start resolves."""
        records: dict[str, dict] = {}
        ambiguous: set[str] = set()
        for path in sorted(self.root.rglob(PLAN_FILE)):
            try:
                rows = [record for _, record in iter_jsonl(path)]
            except RecordFileError:
                continue
            for record in rows:
                if validate(CC_RUN, record):
                    continue
                key = record["run_key"]
                seen = records.get(key)
                if seen is not None and _identity(seen) != _identity(record):
                    ambiguous.add(key)
                records.setdefault(key, record)
        self._records, self._ambiguous = records, ambiguous

    def get(self, key: str) -> dict | None:
        """The record for `key`, or None when no plan under the home holds it.

        Raises:
            RunKeyError: `key` names two different runs.
        """
        if key not in self._records:
            self.refresh()
        if key in self._ambiguous:
            raise RunKeyError(f"run key {key} names two different runs under the data home")
        return self._records.get(key)


def _identity(record: Mapping) -> tuple:
    return tuple(record.get(field) for field in _IDENTITY)


# --------------------------------------------------------------------------- stub log


def stub_calls(lines: Iterable[Mapping]) -> dict[str, list[dict]]:
    """The stub's logged calls per run key, from the key's last attempt only."""
    by_key: dict[str, list[dict]] = {}
    last: dict[str, int] = {}
    for line in lines:
        key, attempt = line.get("run_key"), line.get("attempt")
        if not isinstance(key, str) or not isinstance(attempt, int):
            continue
        if attempt > last.get(key, -1):
            last[key] = attempt
            by_key[key] = []
        if attempt == last[key]:
            by_key[key].append(dict(line))
    return by_key


def args_sha256(arguments: object) -> str:
    """The hash the stub logs for a call's arguments, so the log holds no argument text."""
    return sha256_hex(arguments if arguments is not None else {})


# --------------------------------------------------------------------------- stream


def _messages(events: Sequence[Mapping]) -> list[dict]:
    """Assistant messages in order, one per API message, blocks merged by message id."""
    messages: dict[str, dict] = {}
    for index, event in enumerate(events):
        if event.get("type") != "assistant" or event.get("parent_tool_use_id") is not None:
            continue
        message = event.get("message") or {}
        key = str(message.get("id") or f"_event{index}")
        entry = messages.setdefault(
            key, {"model": message.get("model"), "blocks": [], "stop_reason": None}
        )
        content = message.get("content")
        if isinstance(content, list):
            entry["blocks"].extend(b for b in content if isinstance(b, Mapping))
        if message.get("stop_reason") is not None:
            entry["stop_reason"] = message["stop_reason"]
    return list(messages.values())


def _rate_statuses(events: Sequence[Mapping]) -> list[str]:
    statuses = []
    for event in events:
        if event.get("type") != "rate_limit_event":
            continue
        info = event.get("rate_limit_info")
        info = info if isinstance(info, Mapping) else event
        if isinstance(info.get("status"), str):
            statuses.append(info["status"])
    return statuses


def _texts(blocks: Iterable[Mapping]) -> str:
    return "".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text")


def _number(value: object) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return value


def _usage(result: Mapping) -> dict:
    usage = result.get("usage") if isinstance(result.get("usage"), Mapping) else {}
    model_usage = result.get("modelUsage") if isinstance(result.get("modelUsage"), Mapping) else {}
    thinking = [
        _number(u.get("thinkingTokens")) for u in model_usage.values() if isinstance(u, Mapping)
    ]
    thinking = [t for t in thinking if t is not None]
    return {
        "input_tokens": _number(usage.get("input_tokens")),
        "output_tokens": _number(usage.get("output_tokens")),
        "cache_read_input_tokens": _number(usage.get("cache_read_input_tokens")),
        "cache_creation_input_tokens": _number(usage.get("cache_creation_input_tokens")),
        "thinking_tokens": sum(thinking) if thinking else None,
        "num_turns": _number(result.get("num_turns")),
    }


def _latency(result: Mapping, usage: Mapping) -> dict:
    parts = [
        usage[k]
        for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        if usage.get(k) is not None
    ]
    return {
        "ttft_ms": _number(result.get("ttft_ms")),
        "first_tool_ms": None,
        "total_ms": _number(result.get("duration_ms")),
        "prompt_tokens": sum(parts) if parts else None,
        "completion_tokens": usage.get("output_tokens"),
        "cached_tokens": usage.get("cache_read_input_tokens"),
    }


def _models_seen(messages: Sequence[Mapping], result: Mapping) -> list[str]:
    seen = {str(m["model"]) for m in messages if m.get("model")}
    model_usage = result.get("modelUsage")
    if isinstance(model_usage, Mapping):
        seen |= {str(k) for k in model_usage}
    seen.discard(SYNTHETIC_MODEL)
    return sorted(seen)


def _init_model(events: Sequence[Mapping]) -> str | None:
    for event in events:
        if event.get("type") == "system" and event.get("subtype") == "init":
            model = event.get("model")
            return model if isinstance(model, str) else None
    return None


def _foreign(models: Sequence[str], init: str | None, family: str) -> list[str]:
    """Models other than the arm's (D8 row 8).

    The arm's model is the one the session started on (`system/init`), which must be of the
    arm's family; any other model, an older one of the same family included, is foreign.
    Without an init event only the family can be checked.
    """
    if init is None:
        return [m for m in models if family not in m.lower()]
    if family not in init.lower():
        return list(models)
    return [m for m in models if m != init]


def _limit_hit(result: Mapping, messages: Sequence[Mapping]) -> bool:
    texts = [str(result.get("result") or "")]
    texts += [_texts(m["blocks"]) for m in messages if m.get("model") == SYNTHETIC_MODEL]
    return any(_USAGE_LIMIT.search(text) for text in texts)


def _first_round(
    messages: Sequence[Mapping], table: Mapping[str, str], logged: list[dict] | None
) -> list[dict]:
    if not messages:
        return []
    unused = list(logged) if logged is not None else None
    calls = []
    for block in messages[0]["blocks"]:
        if block.get("type") != "tool_use":
            continue
        arguments = block.get("input") if block.get("input") is not None else {}
        call = {"name": original_name(str(block.get("name") or ""), table), "arguments": arguments}
        if unused is not None:
            wanted = (call["name"], args_sha256(arguments))
            match = next(
                (e for e in unused if (e.get("tool"), e.get("args_sha256")) == wanted), None
            )
            if match is not None:
                unused.remove(match)
                call["ok"] = bool(match.get("ok"))
        calls.append(call)
    return calls


def parse_stream(
    events: Sequence[Mapping], record: Mapping, logged: list[dict] | None = None
) -> dict:
    """One `rec-run/1` for a run's stream-json events and its `cc-run/1` record.

    Args:
        events: The stream's JSON objects in order.
        record: The run's `cc-run/1` record.
        logged: The stub's calls for this key's last attempt, when a stub log is given.
    """
    messages = _messages(events)
    results = [e for e in events if e.get("type") == "result"]
    result = results[-1] if results else {}
    usage = _usage(result)
    models = _models_seen(messages, result)
    foreign = _foreign(models, _init_model(events), str(record["model"]).lower())
    tool_rounds = [m for m in messages[1:] if any(b.get("type") == "tool_use" for b in m["blocks"])]
    subtype = result.get("subtype")

    error: str | None = None
    if not results:
        error = ERROR_NO_RESULT
    elif _limit_hit(result, messages):
        error = ERROR_USAGE_LIMIT
    elif result.get("is_error") and "rejected" in _rate_statuses(events):
        error = ERROR_RATE_LIMITED
    elif result.get("is_error") and subtype != MAX_TURNS:
        error = f"{ERROR_CLI}:{subtype}" if isinstance(subtype, str) and subtype else ERROR_CLI
    elif foreign:
        error = ERROR_FOREIGN

    output: dict | None = None
    if error in (None, ERROR_FOREIGN):
        if subtype == "success" and isinstance(result.get("result"), str):
            content = result["result"]
        else:
            content = _texts(messages[-1]["blocks"]) if messages else ""
        finish = messages[-1]["stop_reason"] if messages else None
        if isinstance(subtype, str) and subtype != "success":
            finish = subtype
        blocks = [b for m in messages for b in m["blocks"]]
        thinking = any(b.get("type") in ("thinking", "redacted_thinking") for b in blocks)
        output = {
            "content": content,
            "tool_calls": _first_round(messages, record.get("name_table") or {}, logged),
            "extra_rounds": len(tool_rounds),
            "reasoning_present": thinking or bool(usage["thinking_tokens"]),
            "finish_reason": finish,
            "refusal": None,
        }

    departures = dict(record.get("departures") or {})
    departures["d8_row_7"] = len(tool_rounds) if output is not None else 0
    departures["d8_row_8"] = len(foreign)
    return {
        "schema": REC_RUN,
        "case_id": record["case_id"],
        "arm": record["arm"],
        "condition": record["condition"],
        "sample": record.get("sample", 0),
        "site": SITE,
        "run_key": record["run_key"],
        "model": record["model"],
        "effort": record["effort"],
        "request_sha256": record.get("request_sha256"),
        "output": output,
        "latency": _latency(result, usage),
        "usage": usage,
        "departures": departures,
        "tags": list(record.get("tags") or []),
        "models_seen": models,
        "cost_usd": _number(result.get("total_cost_usd")),
        "error": error,
    }


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.cc parse",
        description="Turn Claude Code stream-json into rec-run/1 records.",
    )
    parser.add_argument("--raw", required=True, type=Path, help="<run key>.jsonl streams")
    parser.add_argument("--out", required=True, type=Path, help="rec-run/1 JSON lines")
    parser.add_argument("--root", required=True, type=Path, help="the data home")
    parser.add_argument("--stub-log", type=Path, default=None, help="the stub server's call log")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_BAD_INPUT
    if not args.raw.is_dir() or not args.root.is_dir():
        print("--raw and --root must be directories", file=sys.stderr)
        return EXIT_BAD_INPUT
    logged: dict[str, list[dict]] | None = None
    try:
        if args.stub_log is not None:
            logged = stub_calls(record for _, record in iter_jsonl(args.stub_log))
    except RecordFileError as exc:
        print(f"stub log unreadable: line {exc.line}", file=sys.stderr)
        return EXIT_BAD_INPUT
    index = RunIndex(args.root)
    runs: list[dict] = []
    counts: Counter = Counter()
    for path in sorted(args.raw.glob("*.jsonl")):
        key = path.stem
        try:
            record = index.get(key)
        except RunKeyError:
            counts["ambiguous_key"] += 1
            continue
        if record is None:
            counts["unknown_key"] += 1
            continue
        try:
            events = [event for _, event in iter_jsonl(path)]
        except RecordFileError:
            counts["unreadable_stream"] += 1
            continue
        run = parse_stream(events, record, logged.get(key, []) if logged is not None else None)
        if validate(REC_RUN, run):
            counts["invalid_run"] += 1
            continue
        runs.append(run)
        counts[f"error_{run['error'].split(':', 1)[0]}" if run["error"] else "ok"] += 1
    write_jsonl(args.out, runs)
    detail = ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none"
    print(f"parsed {len(runs)} runs ({detail})")
    failed = sum(v for k, v in counts.items() if k in _UNPARSED)
    return EXIT_PARTIAL if failed else EXIT_OK


_UNPARSED = ("ambiguous_key", "unknown_key", "unreadable_stream", "invalid_run")
