"""Play the naturalness set (or a recall file) through the real conversation handler.

    python -m scripts.eval_harness.naturalness.runner --label <label> --vault <dir> \
        --sidecar <db> --source-root <path> --out-dir <dir> [--channel voice|text|both] \
        [--seeds 0,1] [--conv <id> ...] [--recall <file>] [--today YYYY-MM-DD] [--dry-run] \
        [--server <url>] [--memory-index <db> --event-store <db>] [--memory-deadline-ms N] \
        [--memory on|off] [--profile on|off] [--memory-budget N] [--memory-select-k K] \
        [--graph-readonly]

The handler is the one `build_conversation_handler` wires, so a turn takes the production path:
open, stream, commit. Only its edges are the runner's: the vault and the sidecar are copies in a
temporary directory, deleted at the end; no event store; a null graph whose reads are empty and
whose writes are dropped and counted; MIST's identity read from the vault copy's `seed/`
documents rather than the graph; a capability host that offers no tool and owns no call, so every
pass sends the knowledge tools alone and the prompt carries the action-honesty sentence production
carries; and a timing shim around the provider.

The source sidecar is never opened with SQLite: its file and `-wal` are copied as bytes, the
copy must pass `PRAGMA quick_check`, and the copy's absolute paths under `--source-root` are moved
to the vault copy. An absolute path outside `--source-root` refuses the run (exit 2), since the
copy would read a file the run did not copy. A run writes `turns.jsonl` (one record per turn,
with no text, path or heading of any vault note), `summary.json` and `meta.json`.

`--today` fixes the handler's clock at noon on that date in `MIST_TIMEZONE` (UTC when unset)
for the build, then restores the environment. `--recall` runs each question of a recall file as
a one-turn voice conversation `recall-<id>`, seed 0, on the arm `voice-<label>`.

The memory arms (`memory.py`): `--memory-index` with `--event-store` builds the memory read
path over copies of both, closed at the end of every run; `--memory off`, `--profile off`,
`--memory-budget` and `--memory-select-k` give the `-n`, `-u` and `-k` arms. `--graph-readonly`
replaces the null graph with the graph the `NEO4J_*` environment names, opened read-only
(`readonly_graph.py`).
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from collections.abc import AsyncGenerator, Callable, Generator, Iterator
from contextlib import closing, contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from backend.capabilities.catalog import ToolSurface
from backend.capabilities.host import STATIC_SENTENCE
from backend.chat.mist_context import MistCapability, MistContext, MistPreference, MistTrait
from backend.chat.turn_scope import TurnDelivery, TurnRequest, TurnScope
from backend.errors import SeedSourceError, SidecarIndexError
from backend.factories import build_conversation_handler
from backend.knowledge.config import KnowledgeConfig, SidecarIndexConfig
from backend.knowledge.models import fact_ref
from backend.knowledge.seed.loader import load_seed_documents
from backend.knowledge.storage.graph_store import GraphStore
from backend.llm.models import LLMRequest, LLMResponse, ToolCall
from backend.llm.provider import StreamingLLMProvider
from backend.vault.sidecar_index import VaultSidecarIndex

from . import EVAL_PATH, HarnessError, load_conversations, load_eval, memory, run_cli
from .markers import FORCED_KEYS, markers, percentile
from .readonly_graph import connect_from_env

_REPO_ROOT = Path(__file__).resolve().parents[3]
FIRST_SEGMENT_MIN_CHARS = 40
"""A spoken reply's first segment: at least this many characters, ended by a sentence stop."""
_SENTENCE_STOP = re.compile(r"[.!?](\s|$)")
_DATED = re.compile(r"\d{4}-\d{2}-\d{2}")
_FIRST_SENTENCE = re.compile(r".+?[.!?](?=\s|$)", re.S)


class _NullGraphConnection:
    """No graph: reads return nothing, writes are dropped and counted, so no run writes one."""

    def __init__(self) -> None:
        self.writes_dropped = 0

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def is_connected(self) -> bool:
        return True

    def execute_query(self, query: str, params: dict | None = None) -> list[dict]:
        return []

    def execute_write(self, query: str, params: dict | None = None) -> list[dict]:
        self.writes_dropped += 1
        return []


class _NullVectorStore:
    """No document store: searches find nothing and nothing is stored."""

    def store_chunks(self, chunks: list) -> list[str]:
        return []

    def search(self, query_embedding: list[float], limit: int, filters: dict | None = None):
        return []

    def delete_by_source(self, source_id: str) -> int:
        return 0

    def get_chunk(self, chunk_id: str) -> None:
        return None

    def count(self) -> int:
        return 0

    def health_check(self) -> bool:
        return True


# A surface with no tool and no index. Its fingerprint is the one the catalog would give it: the
# sha256 of the canonical JSON of both, as `ToolSurface` documents it.
_NO_TOOLS = ToolSurface(
    schemas=(),
    index=None,
    fingerprint=hashlib.sha256(
        json.dumps({"schemas": [], "index": None}, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest(),
)


class _SilentCapabilityHost:
    """A `CapabilityTurnPort` with no capability: it offers no tool and owns no call.

    Its surface holds no schema and no discovery index, so every pass sends the knowledge tools
    alone and the static prompt gains no tool index. `owns` and `owner` reject every name, so
    any tool call the model makes runs through the knowledge dispatch. It gives no turn context
    (`turn_context` returns None) and holds no proposal to decide. `round_reply` returns None:
    owning no call, it never holds or fails one, so no tool round of its ends the turn. The
    static prompt still gains the action-honesty sentence, as on the production instance.
    """

    def tool_surface(self) -> ToolSurface:
        return _NO_TOOLS

    def turn_context(self, session_id: str) -> str | None:
        return None

    def owns(self, tool_name: str) -> bool:
        return False

    def owner(self, call: ToolCall, session_id: str) -> str | None:
        return None

    async def decide(self, *args: Any, **kwargs: Any):
        raise HarnessError("the eval's capability host holds no proposal")

    def static_sentence(self) -> str:
        return STATIC_SENTENCE

    def redact(self, text: str) -> str:
        return text

    def drain_events(self, session_id: str) -> list[dict[str, object]]:
        return []

    def round_reply(self, records: Any) -> str | None:
        return None


class _TimedProvider(StreamingLLMProvider):
    """Wraps the provider to time each call: first content, first spoken segment, total."""

    def __init__(self, inner: StreamingLLMProvider) -> None:
        self._inner = inner
        self.calls: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def generate(
        self, request: LLMRequest, *, stream: bool = False
    ) -> AsyncGenerator[LLMResponse, None]:
        timing: dict[str, Any] = {"ttft_ms": None, "first_segment_ms": None, "raw_chars": 0}
        self.calls.append(timing)
        start = time.monotonic()
        text = ""
        async for chunk in self._inner.generate(request, stream=stream):
            if chunk.partial and chunk.content:
                elapsed = (time.monotonic() - start) * 1000
                if timing["ttft_ms"] is None:
                    timing["ttft_ms"] = round(elapsed, 1)
                text += chunk.content
                if timing["first_segment_ms"] is None and first_segment_ends(text):
                    timing["first_segment_ms"] = round(elapsed, 1)
            yield chunk
        timing["raw_chars"] = len(text)
        timing["total_ms"] = round((time.monotonic() - start) * 1000, 1)

    def generate_sync(
        self, request: LLMRequest, *, stream: bool = False
    ) -> Generator[LLMResponse, None, None]:
        return self._inner.generate_sync(request, stream=stream)

    async def health_check(self) -> bool:
        return await self._inner.health_check()

    async def server_context_size(self) -> int | None:
        return await self._inner.server_context_size()


class _NoModelProvider(StreamingLLMProvider):
    """For `--dry-run`: every prompt is built and sent here, and no model is called.

    It carries the real provider's model name, since the handler reads `model` at build time.
    """

    def __init__(self, model: str) -> None:
        self.model = model

    async def generate(
        self, request: LLMRequest, *, stream: bool = False
    ) -> AsyncGenerator[LLMResponse, None]:
        yield LLMResponse(content=None, partial=False, finish_reason="dry_run")

    def generate_sync(
        self, request: LLMRequest, *, stream: bool = False
    ) -> Generator[LLMResponse, None, None]:
        yield LLMResponse(content=None, partial=False, finish_reason="dry_run")


def first_segment_ends(text: str) -> bool:
    """Whether `text` holds a first segment: 40 characters, then a sentence stop."""
    if len(text) < FIRST_SEGMENT_MIN_CHARS:
        return False
    return _SENTENCE_STOP.search(text, FIRST_SEGMENT_MIN_CHARS - 1) is not None


def seed_mist_context(seed_dir: Path) -> MistContext:
    """MIST's identity from the seed documents, shaped as the graph query returns it.

    Traits and capabilities sort by display name; preferences by enforcement descending, then
    display name, as `GraphStore.get_mist_identity_context` orders them.

    Raises:
        HarnessError: The seed does not load or has no `MistIdentity` node.
    """
    try:
        docs = load_seed_documents(seed_dir)
    except SeedSourceError as exc:
        raise HarnessError(f"the vault copy's seed does not load: {exc}") from exc
    nodes = {node.id: node for doc in docs for node in doc.nodes}
    identity = next((n for n in nodes.values() if n.type == "MistIdentity"), None)
    if identity is None:
        raise HarnessError("the vault copy's seed has no MistIdentity node")

    def prop(node: Any, key: str) -> str:
        return str((node.model_extra or {}).get(key, "") or "")

    def linked(predicate: str) -> list[Any]:
        return [
            nodes[fact.object]
            for doc in docs
            for fact in doc.facts
            if fact.subject == identity.id and fact.predicate == predicate and fact.object in nodes
        ]

    traits = sorted(
        (
            MistTrait(n.id, prop(n, "display_name"), prop(n, "axis"), prop(n, "description"))
            for n in linked("HAS_TRAIT")
        ),
        key=lambda t: t.display_name,
    )
    capabilities = sorted(
        (
            MistCapability(n.id, prop(n, "display_name"), prop(n, "description"))
            for n in linked("HAS_CAPABILITY")
        ),
        key=lambda c: c.display_name,
    )
    preferences = sorted(
        (
            MistPreference(
                n.id, prop(n, "display_name"), prop(n, "enforcement"), prop(n, "context")
            )
            for n in linked("HAS_PREFERENCE")
        ),
        key=lambda p: p.display_name,
    )
    preferences.sort(key=lambda p: p.enforcement, reverse=True)
    return MistContext(
        display_name=prop(identity, "display_name") or "MIST",
        pronouns=prop(identity, "pronouns"),
        self_concept=prop(identity, "self_concept"),
        traits=traits,
        capabilities=capabilities,
        preferences=preferences,
    )


def _is_absolute(path: str) -> bool:
    return path.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", path) is not None


def rewrite_sidecar_paths(db: Path, index_root: str, new_root: str) -> dict[str, int]:
    """Move the copy's absolute paths under `index_root` to `new_root`; count each form.

    Raises:
        HarnessError: An absolute path lies outside `index_root`. The message gives the count
            only, never the path.
    """
    root = index_root.replace("\\", "/").rstrip("/")
    target = new_root.replace("\\", "/").rstrip("/")
    with closing(sqlite3.connect(db)) as conn:
        paths = [row[0] for row in conn.execute("SELECT DISTINCT path FROM vault_chunks")]
        moves: dict[str, str] = {}
        relative = outside = 0
        for path in paths:
            if not _is_absolute(path):
                relative += 1
                continue
            norm = path.replace("\\", "/")
            if norm.startswith(root + "/"):
                moves[path] = target + norm[len(root) :]
            else:
                outside += 1
        if outside:
            raise HarnessError(
                f"{outside} sidecar path(s) lie outside --source-root; the run would read files "
                "it did not copy"
            )
        for old, new in moves.items():
            conn.execute("UPDATE vault_chunks SET path = ? WHERE path = ?", (new, old))
        conn.commit()
    return {"paths_rewritten": len(moves), "paths_relative": relative, "paths_outside_root": 0}


def describe_path(path: str, vault_root: str) -> dict[str, Any]:
    """A row's path reduced to its top folder, its form and whether its name carries a date."""
    norm = path.replace("\\", "/")
    root = vault_root.replace("\\", "/").rstrip("/")
    absolute = _is_absolute(path)
    relative = norm[len(root) + 1 :] if absolute and norm.startswith(root + "/") else norm
    parts = [p for p in relative.split("/") if p]
    return {
        "folder": parts[0] if len(parts) > 1 else "",
        "path_form": "absolute" if absolute else "relative",
        "dated": bool(parts) and _DATED.search(parts[-1]) is not None,
    }


def copy_sidecar(source: Path, dest: Path) -> dict[str, Any]:
    """Copy the sidecar and its `-wal` as bytes, then check the copy's integrity.

    Raises:
        HarnessError: The source is missing or the copy fails `PRAGMA quick_check`.
    """
    if not source.is_file():
        raise HarnessError("--sidecar is not a file")
    shutil.copyfile(source, dest)
    wal = Path(f"{source}-wal")
    if wal.is_file():
        shutil.copyfile(wal, Path(f"{dest}-wal"))
    with closing(sqlite3.connect(dest)) as conn:
        result = conn.execute("PRAGMA quick_check").fetchone()[0]
    if result != "ok":
        raise HarnessError(f"the sidecar copy fails quick_check: {result}")
    return {"quick_check": result, "wal_copied": wal.is_file()}


def parse_today(value: str | None) -> str | None:
    """The `--today` instant: noon on that date in `MIST_TIMEZONE`, as ISO 8601."""
    if value is None:
        return None
    try:
        day = date.fromisoformat(value)
    except ValueError as exc:
        raise HarnessError(f"--today {value!r} is not YYYY-MM-DD") from exc
    zone = ZoneInfo(os.environ.get("MIST_TIMEZONE") or "UTC")
    return datetime(day.year, day.month, day.day, 12, tzinfo=zone).isoformat()


@contextmanager
def fixed_clock(instant: str | None) -> Iterator[None]:
    """Set `MIST_FIXED_CLOCK` while the handler is built, then put the environment back."""
    if instant is None:
        yield
        return
    before = os.environ.get("MIST_FIXED_CLOCK")
    os.environ["MIST_FIXED_CLOCK"] = instant
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("MIST_FIXED_CLOCK", None)
        else:
            os.environ["MIST_FIXED_CLOCK"] = before


def load_recall(path: Path) -> list[dict[str, Any]]:
    """A recall file's questions: JSON lines, each with a unique `qid` and a `question`.

    The `reference` and `kind` the judging reads are not needed to run a question.
    """
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if not rows:
        raise HarnessError("the recall file holds no question")
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or not row.get("qid") or not row.get("question"):
            raise HarnessError("every recall line needs a `qid` and a `question`")
        if row["qid"] in seen:
            raise HarnessError(f"recall qid {row['qid']!r} appears twice")
        seen.add(row["qid"])
    return rows


def plan_conversations(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Every conversation the run plays: `(arm, seed, conv)` with its turns."""
    plays: list[dict[str, Any]] = []
    if args.recall is not None:
        for q in load_recall(args.recall):
            plays.append(
                {
                    "arm": f"voice-{args.label}",
                    "seed": 0,
                    "channel": "voice",
                    "conv": {
                        "id": f"recall-{q['qid']}",
                        "category": "recall",
                        "turns": [
                            {
                                "user": q["question"],
                                "memory": "personal",
                                "reference_kind": "shape",
                                "max_sentences": q.get("max_sentences"),
                            }
                        ],
                    },
                }
            )
        return plays
    data = load_eval(args.eval)
    defaults = data.get("defaults", {})
    by_channel = load_conversations(data)
    channels = ["voice", "text"] if args.channel == "both" else [args.channel]
    known = {c["id"] for convs in by_channel.values() for c in convs}
    unknown = sorted(set(args.conv or []) - known)
    if unknown:
        raise HarnessError(f"unknown conversation id(s): {', '.join(unknown)}")
    for channel in channels:
        arm = f"{'voice' if channel == 'voice' else 'typed'}-{args.label}"
        for seed in args.seeds:
            for conv in by_channel[channel]:
                if args.conv and conv["id"] not in args.conv:
                    continue
                plays.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "channel": channel,
                        "conv": conv,
                        "defaults": defaults,
                    }
                )
    return plays


def _parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(s) for s in value.split(",") if s.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--seeds {value!r}: comma-separated integers") from exc
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise argparse.ArgumentTypeError(f"--seeds {value!r}: distinct integers >= 0")
    return seeds


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError(f"{value!r} is not positive")
    return number


def retrieval_summary(scope: TurnScope, vault_root: str) -> dict[str, Any]:
    """What the auto-inject gave the turn, by row shape only: no text, path or heading."""
    trace = scope.trace.build() if scope.trace is not None else {}
    auto = (trace.get("auto_inject") or {}).get("candidates") or []
    budget = trace.get("budget") or {}
    result = scope.retrieval_result
    facts = {fact_ref(f): f for f in (result.facts if result is not None else [])}
    rows: list[dict[str, Any]] = []
    for cand in auto:
        if cand.get("source") != "vault":
            continue
        fact = facts.get(cand.get("ref"))
        props = (fact.properties or {}) if fact is not None else {}
        row: dict[str, Any] = {
            "folder": None,
            "path_form": None,
            "dated": None,
            "similarity": props.get("display_similarity"),
            "legs": props.get("sources"),
            "characters": len(props.get("text") or "") if fact is not None else None,
            "disposition": cand.get("disposition"),
        }
        if props.get("path"):
            row.update(describe_path(str(props["path"]), vault_root))
        rows.append(row)
    injected = sum(1 for c in auto if c.get("disposition") == "injected")
    return {
        "injected": injected,
        "label_only": sum(1 for c in auto if c.get("disposition") == "injected_label_only"),
        "rows": rows,
        "delta_chars": (
            len(result.formatted_context or "") if result is not None and injected else 0
        ),
        "retrieval_ms": round(result.retrieval_time_ms, 1) if result is not None else None,
        "budget": {k: v for k, v in budget.items() if k not in ("history_kept", "fits")},
        "history_kept": budget.get("history_kept"),
        "fits": budget.get("fits"),
    }


def prompt_sizes(scope: TurnScope, history_kept: int | None, placement: str) -> tuple[int, int]:
    """Characters in the stable prefix and in the turn's final message(s).

    The prefix is every message ahead of the kept history; the tail is the user message, plus
    the delta's system message under `system_tail` when the turn had a delta.
    """
    messages = scope.context_window or []
    if not messages:
        return 0, 0
    tail = 1
    if (
        placement == "system_tail"
        and len(messages) >= 2
        and messages[-2].get("role") == "system"
        and scope.request is not None
        and messages[-1].get("content") == scope.request.user_text
        and scope.retrieval_result is not None
    ):
        tail = 2
    prefix_end = max(0, len(messages) - tail - (history_kept or 0))

    def chars(items: list[dict[str, object]]) -> int:
        return sum(len(str(m.get("content") or "")) for m in items)

    return chars(messages[:prefix_end]), chars(messages[-tail:])


def _usage(scope: TurnScope) -> dict[str, int | None]:
    totals: dict[str, int | None] = {"prompt_tokens": None, "completion_tokens": None}
    for usage in scope.stream.pass_usage.values():
        if usage is None:
            continue
        for key in totals:
            value = getattr(usage, key, None)
            if value is not None:
                totals[key] = (totals[key] or 0) + value
    first = scope.stream.pass_usage.get(1)
    totals["cached_prompt_tokens"] = first.cached_prompt_tokens if first is not None else None
    return totals


async def play(
    handler: Any,
    provider: _TimedProvider,
    item: dict[str, Any],
    *,
    vault_root: str,
    placement: str,
) -> list[dict[str, Any]]:
    """Play one conversation, turn by turn, committing each as delivered."""
    conv = item["conv"]
    defaults = item.get("defaults", {})
    voice = item["channel"] == "voice"
    session_id = f"naturalness-{item['arm']}-{item['seed']}-{conv['id']}"
    records: list[dict[str, Any]] = []
    said: list[str] = []
    turns = conv["turns"]
    for index, turn in enumerate(turns):
        said.append(turn["user"])
        request = TurnRequest(
            session_id=session_id,
            user_text=turn["user"],
            origin="voice" if voice else "text",
            channel="tts" if voice else "text",
            interruption_note=turn.get("interruption"),
        )
        first_call = len(provider.calls)
        start = time.monotonic()
        scope = handler.open_turn(request)
        async for _ in handler.stream_turn(scope):
            pass
        total_ms = round((time.monotonic() - start) * 1000, 1)
        reply = scope.stream.emitted
        # A next turn that interrupts mid-reply hears this reply cut after its first sentence.
        cut = index + 1 < len(turns) and turns[index + 1].get("interruption") == "mid_reply"
        delivered = reply
        if cut:
            match = _FIRST_SENTENCE.match(reply.strip())
            delivered = match.group(0) if match else reply
        # Read before the commit: `commit_turn` renders the trace and drops its builder.
        retrieval = retrieval_summary(scope, vault_root)
        prefix_chars, delta_chars = prompt_sizes(scope, retrieval["history_kept"], placement)
        handler.commit_turn(
            scope,
            TurnDelivery(
                outcome="interrupted" if cut else "completed",
                delivered_text=delivered,
                stt_model=None,
                tts_model=None,
            ),
        )
        calls = provider.calls[first_call:]
        tool_names = [str(call.get("name")) for call in scope.tool_calls]
        tags = set(turn.get("tags", []))
        finish = [r for r in scope.stream.pass_finish_reason.values() if r is not None]
        records.append(
            {
                "arm": item["arm"],
                "seed": item["seed"],
                "conv": conv["id"],
                "turn": index,
                "channel": item["channel"],
                "category": conv.get("category"),
                "memory": turn.get("memory", conv.get("memory", defaults.get("memory", "none"))),
                "user": turn["user"],
                "reference_kind": turn.get("reference_kind", "text"),
                "retrieval": retrieval,
                "prefix_chars": prefix_chars,
                "delta_message_chars": delta_chars,
                "reply": reply,
                "pre_tool_text": scope.stream.pass_text.get(1, "") if tool_names else "",
                "slop_stripped": max(0, sum(c["raw_chars"] for c in calls) - len(reply)),
                "tool_calls": tool_names,
                "finish": finish[-1] if finish else None,
                "ttft_ms": calls[0]["ttft_ms"] if calls else None,
                "first_segment_ms": calls[0]["first_segment_ms"] if calls else None,
                "total_ms": total_ms,
                "reasoning_chars": sum(len(r or "") for r in scope.stream.pass_reasoning.values()),
                "usage": _usage(scope),
                "timings": {
                    "passes": len(calls),
                    "pass_ms": [c.get("total_ms") for c in calls],
                    "retrieval_ms": retrieval["retrieval_ms"],
                },
                "markers": markers(
                    reply,
                    channel=item["channel"],
                    max_sentences=turn.get("max_sentences")
                    or (defaults.get("voice_max_sentences") if voice else None),
                    max_words=turn.get("max_words"),
                    allow_meta="allow_meta" in tags,
                    allow_arch="allow_arch" in tags,
                    tool_calls=len(tool_names),
                    no_tool="no_tool" in tags,
                    user_context=" ".join(said),
                ),
                "error": scope.error,
            }
        )
    return records


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-arm counts, forced-marker rates and latency percentiles."""
    arms: dict[str, Any] = {}
    for arm in sorted({r["arm"] for r in records}):
        recs = [r for r in records if r["arm"] == arm]

        def values(key: str, recs: list[dict[str, Any]] = recs) -> list[float]:
            return [r[key] for r in recs if r[key] is not None]

        arms[arm] = {
            "turns": len(recs),
            "errors": sum(1 for r in recs if r["error"]),
            "forced_rate": round(sum(r["markers"]["forced"] > 0 for r in recs) / len(recs), 3),
            "markers": {k: sum(r["markers"][k] for r in recs) for k in FORCED_KEYS},
            "tool_turns": sum(1 for r in recs if r["tool_calls"]),
            "injected_turns": sum(1 for r in recs if r["retrieval"]["injected"]),
            "ttft_ms": {
                "p50": percentile(values("ttft_ms"), 50),
                "p95": percentile(values("ttft_ms"), 95),
            },
            "first_segment_ms": {
                "p50": percentile(values("first_segment_ms"), 50),
                "p95": percentile(values("first_segment_ms"), 95),
            },
            "total_ms": {
                "p50": percentile(values("total_ms"), 50),
                "p95": percentile(values("total_ms"), 95),
            },
        }
    return {"turns": len(records), "arms": arms}


def run_eval(
    args: argparse.Namespace,
    *,
    config: KnowledgeConfig,
    llm_provider: StreamingLLMProvider,
    embedding_generator: Any,
    register_prompt: str | None = None,
    memory_builder: Any = None,
) -> int:
    """Run the eval with the given edges; exit 2 on a refused input.

    `memory_builder` stands in for `build_memory_read_path`; None resolves the backend's at
    run time, and `memory.ABSENT` is an image without it.
    """
    return run_cli(
        lambda a: _run(
            a,
            config=config,
            llm_provider=llm_provider,
            embedding_generator=embedding_generator,
            register_prompt=register_prompt,
            memory_builder=memory_builder,
        ),
        args,
    )


def _run(
    args: argparse.Namespace,
    *,
    config: KnowledgeConfig,
    llm_provider: StreamingLLMProvider,
    embedding_generator: Any,
    register_prompt: str | None,
    memory_builder: Any,
) -> int:
    memory.check_flags(args)
    instant = parse_today(args.today)
    plays = plan_conversations(args)
    if not args.vault.is_dir():
        raise HarnessError("--vault is not a directory")
    work = Path(tempfile.mkdtemp(prefix="naturalness-"))
    sidecar: VaultSidecarIndex | None = None
    connection: Any = None
    event_store: Any = None
    read_path: Any = None
    try:
        vault_copy = work / "vault"
        shutil.copytree(args.vault, vault_copy)
        meta: dict[str, Any] = {
            "label": args.label,
            "arms": sorted({p["arm"] for p in plays}),
            "seeds": sorted({p["seed"] for p in plays}),
            "conversations": len(plays),
            "eval_version": None if args.recall else load_eval(args.eval).get("version"),
            "recall_questions": len(load_recall(args.recall)) if args.recall else None,
            "today": args.today,
            "clock": "fixed for the handler; the wall clock elsewhere" if instant else "wall",
            "event_store": "off",
            "graph": "null",
            "mist_context": "seed documents",
            "capability_host": "silent",
            "register_prompt": register_prompt is not None,
            "voice_thinking_budget_tokens": getattr(
                config.llm, "voice_thinking_budget_tokens", None
            ),
            "dry_run": args.dry_run,
            "profile": args.profile,
            "memory_deadline_ms": args.memory_deadline_ms,
            "memory_budget": args.memory_budget,
            "memory_select_k": args.memory_select_k,
        }
        if args.sidecar is not None:
            db_copy = work / "sidecar.db"
            meta["sidecar"] = copy_sidecar(args.sidecar, db_copy)
            index_root = args.source_root or str(Path(config.vault.root).resolve())
            meta["sidecar"].update(rewrite_sidecar_paths(db_copy, index_root, str(vault_copy)))
            sidecar_config = dataclasses.replace(
                config.sidecar_index or SidecarIndexConfig(), enabled=True, db_path=str(db_copy)
            )
            sidecar = VaultSidecarIndex(sidecar_config, embedding_generator)
            try:
                sidecar.initialize()
            except SidecarIndexError as exc:
                raise HarnessError(f"the sidecar copy does not open: {exc}") from exc
        else:
            meta["sidecar"] = None
        # The read path's builder and the copies of its stores; an image without the builder
        # runs without the fetch and copies nothing.
        builder: Any = None
        index_copy: Path | None = None
        events_copy: Path | None = None
        if memory.wanted(args):
            builder = memory_builder if memory_builder is not None else memory.default_builder()
            if builder is not memory.ABSENT:
                index_copy = memory.copy_store(args.memory_index, work / "memory_index.db")
                events_copy = memory.copy_store(args.event_store, work / "event_store.db")
        run_config = dataclasses.replace(
            config,
            event_store=dataclasses.replace(config.event_store, enabled=False),
            vault=dataclasses.replace(config.vault, enabled=True, root=str(vault_copy)),
            sidecar_index=sidecar_config if sidecar is not None else config.sidecar_index,
        )
        run_config = memory.arm_config(run_config, args, index_copy)
        meta["auto_inject"] = run_config.auto_inject_docs
        meta["event_store"] = "copy, read path only" if events_copy is not None else "off"
        mist_context = seed_mist_context(vault_copy / "seed")
        no_model = _NoModelProvider(getattr(llm_provider, "model", "dry-run"))
        timed = _TimedProvider(no_model if args.dry_run else llm_provider)
        null_graph = _NullGraphConnection()
        connection = connect_from_env() if args.graph_readonly else null_graph
        graph_store = GraphStore(null_graph, embedding_generator)
        with fixed_clock(instant):
            handler = build_conversation_handler(
                run_config,
                llm_provider=timed,
                vault_writer=None,
                vault_sidecar=sidecar,
                graph_store=graph_store,
                vector_store=_NullVectorStore(),
                conversation_llm_provider=timed,
                register_prompt=register_prompt,
            )
        # Built over the null graph, whose writes are dropped: the build MERGEs MIST's identity
        # node (`build_extraction_pipeline`), which a read-only graph would refuse. The handler,
        # the retriever and the tools read `graph_store.connection` at each call, so the turns
        # run on `connection`. The extraction pipeline keeps the null graph's executor, and it
        # never runs here: with the event store off, a commit queues no extraction.
        graph_store.connection = connection
        if args.graph_readonly:
            meta["graph"] = "read-only"

        async def identity() -> MistContext:
            return mist_context

        handler.retriever.retrieve_mist_context = identity
        # Read with a default, so the runner still mounts into an image of `main`.
        attach_host = getattr(handler, "attach_capability_host", None)
        if attach_host is not None:
            attach_host(_SilentCapabilityHost())
        meta["capability_host"] = "silent" if attach_host is not None else "none"
        if args.profile == "off":
            meta["profiles_removed"] = memory.remove_profile(handler, vault_copy)
        if args.memory == "off":
            meta["memory"] = "off"
        elif not memory.wanted(args):
            meta["memory"] = "no index"
        elif builder is memory.ABSENT:
            meta["memory"] = "unavailable"
        else:
            event_store = memory.open_event_store(events_copy)
            read_path = memory.build(
                builder,
                run_config,
                event_store=event_store,
                handler=handler,
                embedding_generator=embedding_generator,
                vault_sidecar=sidecar,
                profile_path=None if args.profile == "off" else memory.profile_path(handler),
                vault_root=str(vault_copy),
            )
            meta["memory"] = memory.attach(handler, read_path)
        placement = run_config.context_budget.delta_placement
        meta["delta_placement"] = placement
        args.out_dir.mkdir(parents=True, exist_ok=True)
        records = asyncio.run(_play_all(handler, timed, plays, str(vault_copy), placement))
        if args.dry_run:
            for r in records:
                sizes = {k: r[k] for k in ("arm", "conv", "turn", "prefix_chars")}
                print(json.dumps({**sizes, "delta_message_chars": r["delta_message_chars"]}))
        else:
            with (args.out_dir / "turns.jsonl").open("w", encoding="utf-8") as out:
                for record in records:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
            summary = summarize(records)
            (args.out_dir / "summary.json").write_text(
                json.dumps(summary, indent=1), encoding="utf-8"
            )
        meta["turns"] = 0 if args.dry_run else len(records)
        meta["graph_writes_dropped"] = null_graph.writes_dropped
        (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(json.dumps({"turns": meta["turns"], "arms": meta["arms"], "dry_run": args.dry_run}))
        return 0
    finally:
        # Every path closes what it opened, a failed run included; the read path first, since
        # it reads the event store and the sidecar. Each step sits in a `finally` of the one
        # before, so a step that raises still leaves the rest to run, and the work directory
        # with its copies of private stores is always removed.
        try:
            if read_path is not None:
                asyncio.run(read_path.aclose())
        finally:
            try:
                if event_store is not None:
                    event_store.close()
            finally:
                try:
                    if connection is not None:
                        connection.disconnect()
                finally:
                    try:
                        if sidecar is not None:
                            sidecar.close()
                    finally:
                        shutil.rmtree(work, ignore_errors=True)


async def _play_all(
    handler: Any,
    provider: _TimedProvider,
    plays: list[dict[str, Any]],
    vault_root: str,
    placement: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in plays:
        records += await play(handler, provider, item, vault_root=vault_root, placement=placement)
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the naturalness eval on the real handler")
    parser.add_argument("--label", default="after", help="arms are voice-<label> and typed-<label>")
    parser.add_argument("--vault", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, default=None)
    parser.add_argument(
        "--source-root",
        default=None,
        help="the vault root as the sidecar's absolute paths name it (default: vault.root)",
    )
    parser.add_argument("--server", default=None, help="llama-server base URL (main only)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--eval", type=Path, default=EVAL_PATH)
    parser.add_argument("--channel", choices=("voice", "text", "both"), default="both")
    parser.add_argument("--seeds", type=_parse_seeds, default=[0])
    parser.add_argument("--conv", action="append", default=None)
    parser.add_argument("--recall", type=Path, default=None)
    parser.add_argument("--today", default=None)
    parser.add_argument("--dry-run", action="store_true")
    memory_args = parser.add_argument_group("memory arms")
    memory_args.add_argument(
        "--memory-index", type=Path, default=None, help="a fact index to copy (with --event-store)"
    )
    memory_args.add_argument(
        "--event-store",
        type=Path,
        default=None,
        help="an event store to copy (with --memory-index)",
    )
    memory_args.add_argument(
        "--memory-deadline-ms", type=_positive_int, default=memory.DEFAULT_DEADLINE_MS
    )
    memory_args.add_argument("--memory", choices=("on", "off"), default="on")
    memory_args.add_argument("--profile", choices=("on", "off"), default="on")
    memory_args.add_argument("--memory-budget", type=_positive_int, default=None)
    memory_args.add_argument("--memory-select-k", type=_positive_int, default=None)
    memory_args.add_argument(
        "--graph-readonly",
        action="store_true",
        help="answer the knowledge tools from the NEO4J_* graph, opened read-only",
    )
    return parser


def with_server(config: KnowledgeConfig, server: str | None) -> KnowledgeConfig:
    """`config` pointed at `--server` when one is given.

    The conversation role's endpoint takes the URL as well as the base, keeping its model id:
    `MIST_LLM_CONVERSATION_URL` would otherwise outrank the URL the run was asked to use.
    """
    if not server:
        return config
    roles = dict(config.llm.roles)
    if "conversation" in roles:
        roles["conversation"] = dataclasses.replace(roles["conversation"], base_url=server)
    llm = dataclasses.replace(config.llm, base_url=server, roles=roles)
    return dataclasses.replace(config, llm=llm)


def load_persona(loader: Callable[..., Any], profiles_root: Path, profile: str, config: Any) -> Any:
    """Load the voice register as the server's lifespan does.

    A config with `persona_style` passes it to the loader, so the register line matches the
    identity block the handler renders from the same field. A config without the field (a
    build before the persona styles) loads the register with the loader's own default, as
    that build's server does.
    """
    if not hasattr(config, "persona_style"):
        return loader(profiles_root, profile)
    return loader(profiles_root, profile, style=config.persona_style)


def main(argv: list[str] | None = None) -> int:
    """Run with the production edges: the configured provider, embedder and voice register."""
    from backend.chat.persona_register import PersonaRegister
    from backend.factories import build_llm_provider
    from backend.knowledge.embeddings import EmbeddingGenerator
    from backend.realtime.budget import load_voice_settings

    args = build_parser().parse_args(argv)
    config = with_server(KnowledgeConfig.from_env(), args.server)
    role = "conversation" if "conversation" in config.llm.roles else None
    provider = build_llm_provider(config, role=role)
    embedder = EmbeddingGenerator(
        config.embedding.model_name, device=config.embedding.resolved_device()
    )
    persona = load_persona(
        PersonaRegister.load,
        _REPO_ROOT / "voice_profiles",
        load_voice_settings(os.environ).profile,
        config,
    )
    return run_eval(
        args,
        config=config,
        llm_provider=provider,
        embedding_generator=embedder,
        register_prompt=persona.prompt_line(),
    )


if __name__ == "__main__":
    sys.exit(main())
