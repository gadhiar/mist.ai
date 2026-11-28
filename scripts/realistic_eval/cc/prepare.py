"""Turn frozen, condition-transformed captures into Claude Code run directories (D8).

    python -m scripts.realistic_eval.cc prepare --captures <dir> --root <home>
        --model sonnet|opus --effort <e> --condition <c> --out <dir>
        [--life-facts <jsonl>] [--history-mode embedded] [--mcp-base <url>] [--case-ids <file>]

Each capture goes through `oracles.apply_condition`, and only its `pass1` entry's
`llm_request` is used, never `kwargs`: Claude is measured on the main-pass request MIST built,
under the condition. No decoder request is sent (D8 row 10) and no `pass2_gold` either,
because Claude Code runs its own continuation through the stub server. A conditioned capture
with no pass-1 entry (a fast-path case, or a decoder-only act case at a condition that keeps
the decoder) is skipped and counted by reason; an `OracleError` is counted as refused.

Layout of one request (D8, prompt layout). MIST's request is messages plus tools; Claude Code
takes one system text and one user prompt:

- `system.txt`: the request's leading system messages, each unchanged, joined by
  `SYSTEM_JOIN`. A leading system message that is the capability actions block or a turn
  delta is not part of the stable prefix and stays in the prompt.
- `prompt.txt`: every later message as a labelled block, in MIST's order: the user-role
  context messages (MIST.md and the profile) as `<mist_context kind=...>`, history as
  `<mist_history>` holding `<user>` and `<assistant>` blocks (embedded, tagged
  `history_embedded`), mid-conversation system messages (the capability actions block, a
  `system_tail` turn delta) as `<mist_system kind=...>`, and the final user message as
  `<mist_turn>`. Block text is the message text unchanged.
- `mcp.json`: the stub server as `"type": "http"` at `<mcp-base>/mcp/<run key>`.
- `settings.json`: `disableAllHooks` true and `switchModelsOnFlag` false.

Departures, keyed `d8_row_<n>` as `contract.departure_codes` reads them:

- `d8_row_4`: history messages embedded in the prompt rather than sent as turns;
- `d8_row_5`: context and system messages merged into the user prompt;
- `d8_row_6`: tools exposed under a name other than MIST's (every tool: the `mcp__mist__`
  prefix, and dots replaced);
- `d8_row_10`: decoder requests in the conditioned capture that are not sent.

`cc parse` adds the observed rows, 7 (extra rounds) and 8 (foreign model).

Run keys are `<arm>.<effort>.<condition>.<case id>`, with every character outside
`[A-Za-z0-9_.-]` in the case id replaced by `_`; a key that repeats within a plan is refused.
Each `cc-run/1` record also carries `case_id`, `arm`, `condition`, `sample` (always 0: Claude
takes one sample, D8 row 2), `request_sha256` (the conditioned `llm_request`'s sha256), `tags`
and `source_sha256`, so the stub and `cc parse` resolve a key from its record alone. Paths are
relative to the data home (`--root`), and `--out` must lie under it. The plan is
`<out>/cc-runs.jsonl`; each run's files are in `<out>/<run key>/`.

Output is counts only. Exit 0 when every eligible capture is prepared, 2 on a bad argument or
input (nothing is written), 5 when some are refused (the rest are written).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from backend.capabilities.replies import _BLOCK_HEADER
from backend.chat.conversation_handler import _DELTA_LABELS, _format_user_profile_block

from ..oracles import TRANSFORMS, OracleError, apply_condition
from ..render import SITE_DECODER, SITE_PASS1
from ..schema import (
    CC_RUN,
    REC_CAPTURE,
    RecordFileError,
    read_json,
    read_jsonl,
    sha256_hex,
    validate,
    write_json,
    write_jsonl,
)
from .names import SERVER_NAME, NameTableError, check_property_names, name_table
from .parse import PLAN_FILE

EXIT_OK, EXIT_BAD_INPUT, EXIT_PARTIAL = 0, 2, 5

MODELS = ("sonnet", "opus")
ARMS = {"sonnet": "A-Sonnet", "opus": "A-Opus"}
EFFORTS = ("low", "medium", "high", "xhigh", "max")
HISTORY_EMBEDDED = "embedded"
HISTORY_TAG = "history_embedded"
DEFAULT_MCP_BASE = "http://127.0.0.1:8770"
SAMPLE = 0
SYSTEM_JOIN = "\n\n"
SETTINGS = {"disableAllHooks": True, "switchModelsOnFlag": False}
PREPARED_ROWS = (4, 5, 6, 10)

RUN_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}")
_KEY_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")
_CONVENTIONS_PREFIX = "=== VAULT CONVENTIONS ("
_PROFILE_HEADER = _format_user_profile_block("").split("\n", 1)[0]
_DELTA_HEADS = tuple(_DELTA_LABELS.values())


class PrepareError(ValueError):
    """A request that cannot be laid out for Claude Code; the message holds no request text."""


@dataclass(frozen=True, slots=True)
class Layout:
    """One request laid out for Claude Code."""

    system: str
    prompt: str
    departures: dict[str, int]
    tags: tuple[str, ...]
    name_table: dict[str, str]


# --------------------------------------------------------------------------- layout


def departure_key(row: int) -> str:
    return f"d8_row_{row}"


def _system_kind(text: str) -> str | None:
    """`capability_actions` or `turn_delta` for a system message that is not prefix text."""
    if text.startswith(_BLOCK_HEADER):
        return "capability_actions"
    if text.startswith(_DELTA_HEADS):
        return "turn_delta"
    return None


def _context_kind(text: str) -> str | None:
    if text.startswith(_CONVENTIONS_PREFIX):
        return "vault_conventions"
    if text.startswith(_PROFILE_HEADER):
        return "user_profile"
    return None


def _text(message: Mapping, index: int) -> str:
    content = message.get("content")
    if not isinstance(content, str):
        raise PrepareError(f"message {index} has no text content")
    return content


def layout(llm_request: Mapping, *, decoders: int = 0) -> Layout:
    """Lay out a pass-1 `llm_request` (its `model_dump` JSON form) for Claude Code.

    Args:
        llm_request: The conditioned pass-1 request.
        decoders: Decoder requests the conditioned capture holds, none of which is sent.

    Raises:
        PrepareError: The request has no user turn, a message is not text, or a message
            follows the final user message.
        NameTableError: Two tools expose as one name, or a property name breaks the pattern.
    """
    messages = list(llm_request.get("messages") or [])
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if not users:
        raise PrepareError("the request has no user message")
    turn = users[-1]
    if turn != len(messages) - 1:
        raise PrepareError("a message follows the final user message")

    start = 0
    system_parts: list[str] = []
    while start < turn and messages[start].get("role") == "system":
        text = _text(messages[start], start)
        if _system_kind(text) is not None:
            break
        system_parts.append(text)
        start += 1

    blocks: list[str] = []
    history: list[str] = []
    embedded = merged = 0

    def flush() -> None:
        if history:
            blocks.append("<mist_history>\n" + "\n".join(history) + "\n</mist_history>")
            history.clear()

    for index in range(start, turn):
        message = messages[index]
        role = message.get("role")
        text = _text(message, index)
        context = _context_kind(text) if role == "user" else None
        if role in ("user", "assistant") and context is None:
            history.append(f"<{role}>\n{text}\n</{role}>")
            embedded += 1
            continue
        flush()
        merged += 1
        if context is not None:
            blocks.append(f'<mist_context kind="{context}">\n{text}\n</mist_context>')
        else:
            kind = (_system_kind(text) if role == "system" else None) or f"{role}_message"
            blocks.append(f'<mist_system kind="{kind}">\n{text}\n</mist_system>')
    flush()
    blocks.append(f"<mist_turn>\n{_text(messages[turn], turn)}\n</mist_turn>")

    tools = list(llm_request.get("tools") or [])
    names = []
    for tool in tools:
        function = tool.get("function") or {}
        name = str(function.get("name"))
        check_property_names(name, function.get("parameters"))
        names.append(name)
    table = name_table(names)
    departures = {
        departure_key(4): embedded,
        departure_key(5): merged,
        departure_key(6): len(names),
        departure_key(10): decoders,
    }
    return Layout(
        system=SYSTEM_JOIN.join(system_parts),
        prompt="\n\n".join(blocks) + "\n",
        departures=departures,
        tags=(HISTORY_TAG,) if embedded else (),
        name_table=table,
    )


# --------------------------------------------------------------------------- runs


def run_key(arm: str, effort: str, condition: str, case_id: str) -> str:
    """The run key, refused when it breaks `RUN_KEY` (`cc-run/1`'s pattern)."""
    key = f"{arm}.{effort}.{condition}.{_KEY_UNSAFE.sub('_', case_id)}"
    if not RUN_KEY.fullmatch(key):
        raise PrepareError("the run key breaks the cc-run/1 pattern")
    return key


def pass1_entry(conditioned: Mapping) -> Mapping | None:
    return next((e for e in conditioned["requests"] if e["site"] == SITE_PASS1), None)


def skip_reason(conditioned: Mapping) -> str:
    """Why a conditioned capture with no pass-1 entry has nothing to send."""
    if (conditioned.get("stages") or {}).get("fast_path"):
        return "fast_path"
    if any(e["site"] == SITE_DECODER for e in conditioned["requests"]):
        return "decoder_only"
    return "no_main_pass"


def request_sha256(llm_request: Mapping) -> str:
    return sha256_hex(llm_request)


@dataclass(frozen=True, slots=True)
class Plan:
    """What `prepare` was asked for."""

    root: Path
    out: Path
    model: str
    effort: str
    condition: str
    mcp_base: str
    history_mode: str = HISTORY_EMBEDDED

    @property
    def arm(self) -> str:
        """The attribution arm the model runs as."""
        return ARMS[self.model]


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def prepare_run(conditioned: Mapping, plan: Plan) -> dict:
    """Write one run's files and return its `cc-run/1` record.

    Raises:
        PrepareError: No pass-1 entry, or the request cannot be laid out.
        NameTableError: As `layout`.
    """
    entry = pass1_entry(conditioned)
    if entry is None:
        raise PrepareError(skip_reason(conditioned))
    llm_request = entry["llm_request"]
    decoders = sum(1 for e in conditioned["requests"] if e["site"] == SITE_DECODER)
    laid = layout(llm_request, decoders=decoders)
    key = run_key(plan.arm, plan.effort, plan.condition, conditioned["case_id"])
    run_dir = plan.out / key
    system_file, prompt_file = run_dir / "system.txt", run_dir / "prompt.txt"
    mcp_file, settings_file = run_dir / "mcp.json", run_dir / "settings.json"
    url = f"{plan.mcp_base.rstrip('/')}/mcp/{key}"
    _write_text(system_file, laid.system)
    _write_text(prompt_file, laid.prompt)
    write_json(mcp_file, {"mcpServers": {SERVER_NAME: {"type": "http", "url": url}}})
    write_json(settings_file, SETTINGS)
    record = {
        "schema": CC_RUN,
        "run_key": key,
        "kind": "arm",
        "model": plan.model,
        "effort": plan.effort,
        "system_file": _relative(system_file, plan.root),
        "prompt_file": _relative(prompt_file, plan.root),
        "mcp_file": _relative(mcp_file, plan.root),
        "settings_file": _relative(settings_file, plan.root),
        "mcp_url": url,
        "name_table": laid.name_table,
        "history_mode": plan.history_mode,
        "departures": laid.departures,
        "tags": list(laid.tags),
        "case_id": conditioned["case_id"],
        "arm": plan.arm,
        "condition": plan.condition,
        "sample": SAMPLE,
        "request_sha256": request_sha256(llm_request),
        "source_sha256": conditioned["source_sha256"],
    }
    errors = validate(CC_RUN, record)
    if errors:
        raise PrepareError(f"the cc-run/1 record does not validate: {errors}")
    return record


# --------------------------------------------------------------------------- CLI


@dataclass
class Counts:
    """What `prepare_all` did, by outcome and reason."""

    prepared: int = 0
    skipped: Counter = field(default_factory=Counter)
    refused: Counter = field(default_factory=Counter)

    def line(self) -> str:
        """Counts only, never case text, so the CLI can print it."""

        def part(counter: Counter) -> str:
            return ", ".join(f"{k} {v}" for k, v in sorted(counter.items())) or "none"

        return (
            f"prepared {self.prepared}; skipped {sum(self.skipped.values())} "
            f"({part(self.skipped)}); refused {sum(self.refused.values())} "
            f"({part(self.refused)})"
        )


def prepare_all(
    captures: Sequence[Mapping],
    plan: Plan,
    *,
    life_facts: Sequence[Mapping] | None = None,
) -> tuple[list[dict], Counts]:
    """Prepare every capture under `plan`, write the plan file, and return records and counts."""
    counts = Counts()
    records: list[dict] = []
    keys: set[str] = set()
    for capture in captures:
        try:
            conditioned = apply_condition(capture, plan.condition, life_facts=life_facts)
        except OracleError:
            counts.refused["oracle"] += 1
            continue
        if pass1_entry(conditioned) is None:
            counts.skipped[skip_reason(conditioned)] += 1
            continue
        try:
            key = run_key(plan.arm, plan.effort, plan.condition, conditioned["case_id"])
            if key in keys:
                counts.refused["duplicate_run_key"] += 1
                continue
            record = prepare_run(conditioned, plan)
        except NameTableError:
            counts.refused["names"] += 1
            continue
        except PrepareError:
            counts.refused["layout"] += 1
            continue
        keys.add(key)
        records.append(record)
        counts.prepared += 1
    write_jsonl(plan.out / PLAN_FILE, records)
    return records, counts


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.cc prepare",
        description="Turn conditioned captures into Claude Code run directories.",
    )
    parser.add_argument("--captures", required=True, type=Path, help="rec-capture/1 directory")
    parser.add_argument("--root", required=True, type=Path, help="the data home")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--effort", required=True, choices=EFFORTS)
    parser.add_argument("--condition", required=True, choices=TRANSFORMS)
    parser.add_argument("--out", required=True, type=Path, help="plan directory under --root")
    parser.add_argument("--life-facts", type=Path, default=None, help="approved rec-life/1 sheet")
    parser.add_argument("--history-mode", choices=("embedded", "native"), default="embedded")
    parser.add_argument("--mcp-base", default=DEFAULT_MCP_BASE, help="the stub server's base URL")
    parser.add_argument("--case-ids", type=Path, default=None, help="one case id per line")
    return parser


def _read_captures(directory: Path, wanted: set[str] | None) -> list[dict] | None:
    captures: list[dict] = []
    bad = 0
    for path in sorted(directory.glob("*.json")):
        try:
            record = read_json(path)
        except RecordFileError:
            bad += 1
            continue
        if not isinstance(record, dict) or validate(REC_CAPTURE, record):
            bad += 1
            continue
        if wanted is None or record["case_id"] in wanted:
            captures.append(record)
    if bad:
        print(f"captures invalid: {bad} unreadable or invalid", file=sys.stderr)
        return None
    return captures


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_BAD_INPUT
    if args.history_mode != HISTORY_EMBEDDED:
        print(
            "--history-mode native is not available: the native transcript format is "
            "unverified until H7's probe; a follow-up adds it if H7 finds it works",
            file=sys.stderr,
        )
        return EXIT_BAD_INPUT
    root = args.root.resolve()
    out = args.out.resolve()
    if not root.is_dir():
        print("--root is not a directory", file=sys.stderr)
        return EXIT_BAD_INPUT
    if out == root or not out.is_relative_to(root):
        print("--out must lie under --root", file=sys.stderr)
        return EXIT_BAD_INPUT
    if not args.captures.is_dir():
        print("--captures is not a directory", file=sys.stderr)
        return EXIT_BAD_INPUT
    wanted: set[str] | None = None
    life_facts: list[dict] | None = None
    try:
        if args.case_ids is not None:
            lines = args.case_ids.read_text(encoding="utf-8").splitlines()
            wanted = {line.strip() for line in lines if line.strip()}
        if args.life_facts is not None:
            life_facts = read_jsonl(args.life_facts)
    except (OSError, UnicodeDecodeError, RecordFileError):
        print("--case-ids or --life-facts cannot be read", file=sys.stderr)
        return EXIT_BAD_INPUT
    captures = _read_captures(args.captures, wanted)
    if captures is None:
        return EXIT_BAD_INPUT
    plan = Plan(
        root=root,
        out=out,
        model=args.model,
        effort=args.effort,
        condition=args.condition,
        mcp_base=args.mcp_base,
    )
    _records, counts = prepare_all(captures, plan, life_facts=life_facts)
    print(counts.line())
    return EXIT_PARTIAL if counts.refused else EXIT_OK
