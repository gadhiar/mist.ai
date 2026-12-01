"""One capability case as one production chat turn: what the harness measures since T1.

H1's harness answered each case from a mirror of the chat handler's tool loop, with its own
prompt, token limits and retry rule, so a change to the handler or to the provider chain moved
production without moving the gate. Here a case runs through the handler the daily instance
builds and the provider chain `build_llm_provider` builds, so the gate measures what deploys:

- `turn_config` is the daily configuration with the event store, the vault, auto-inject and the
  extraction dispatcher off, and the handler stands over `NullGraphStore` and
  `NullVectorStore`, so a turn writes nothing durable and sends the server no request but its
  own passes;
- `recorded_chain` is `build_llm_provider`'s order with a `RecordingProvider` at each end: the
  outer one sees each pass the handler sends, the inner one each request the server receives,
  and each hands on the very request object it was given;
- `RecordingHost` stands between the handler and the world's host and records every capability
  call; for a `fail` case it answers a validated action as unavailable without running it.

`TurnRecorder` folds what the layers, the port and the turn's tool events saw into the case's
`Run`, whose fields `harness.score` reads as before.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import re
import tempfile
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Generator,
    Iterable,
    Iterator,
    Sequence,
)
from contextlib import aclosing, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from openai.types.chat import ChatCompletionChunk

from backend.capabilities.catalog import FIND_TOOLS, USE_TOOL, ToolSurface
from backend.capabilities.contracts import ActionRecord, DecisionResult, ToolCallResult
from backend.chat.conversation_handler import ConversationHandler
from backend.chat.persona_register import PersonaRegister
from backend.chat.stream_events import Complete, WSEvent
from backend.chat.turn_scope import TurnDelivery, TurnRequest, TurnScope
from backend.errors import LLMConnectionError, LLMResponseError
from backend.factories import build_conversation_handler
from backend.knowledge.config import KnowledgeConfig
from backend.knowledge.models import DocumentChunk, VectorSearchResult
from backend.knowledge.storage.graph_store import GraphStore
from backend.llm.adaptive_thinking import AdaptiveThinkingProvider
from backend.llm.llama_server_provider import LlamaServerProvider
from backend.llm.models import LLMRequest, LLMResponse, ToolCall, UsageMetadata
from backend.llm.provider import StreamingLLMProvider
from backend.realtime.budget import load_voice_settings

from .harness import (
    ACTION_NAMES,
    FAILED,
    MAX_ROUNDS,
    META_NAMES,
    PROBE_NOW,
    SESSION,
    Case,
    Run,
    World,
    resolve_call,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
VOICE_PROFILES = REPO_ROOT / "voice_profiles"  # where the server reads the persona (server.py)
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2, the graph's embedding width
WITHHELD_REASONS = frozenset({"check", "withheld"})
"""Outcome reasons of a call a rail held back: it ran nothing, so it is not one of `Run.calls`."""
SCRIPTED_URL = "http://scripted.invalid"
SCRIPT_TIMINGS = {"prompt_n": 100, "cache_n": 7000, "predicted_n": 12}
SCRIPT_USAGE = {"prompt_tokens": 7100, "completion_tokens": 12, "total_tokens": 7112}


# ---------------------------------------------------------------------------------------------
# The null stores: an empty graph and an empty vector index
# ---------------------------------------------------------------------------------------------


class _NullConnection:
    """A graph connection to an empty graph: every query and write returns no rows."""

    def connect(self) -> None:
        """Nothing to connect to."""

    def disconnect(self) -> None:
        """Nothing to disconnect from."""

    def is_connected(self) -> bool:
        """Always ready, so no caller tries to reconnect."""
        return True

    def execute_query(self, query: str, params: dict | None = None) -> list[dict]:
        """No rows: the graph is empty."""
        return []

    def execute_write(self, query: str, params: dict | None = None) -> list[dict]:
        """No rows, and nothing kept."""
        return []


class _NullEmbedder:
    """Zero vectors of the graph's width, so retrieval runs and matches nothing."""

    def generate_embedding(self, text: str) -> list[float]:
        """One zero vector."""
        return [0.0] * EMBEDDING_DIM

    def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """A zero vector per text."""
        return [[0.0] * EMBEDDING_DIM for _ in texts]


class NullGraphStore(GraphStore):
    """The production `GraphStore` over an empty graph.

    Every read answers with nothing, so the knowledge tools give the handler's own empty
    answers and the identity falls back to the default one, and every write is dropped.
    """

    def __init__(self) -> None:
        super().__init__(_NullConnection(), _NullEmbedder())


class NullVectorStore:
    """A vector store with no chunks: searches find nothing and stores keep nothing."""

    def store_chunks(self, chunks: list[DocumentChunk]) -> list[str]:
        """Keeps nothing; returns no ids."""
        return []

    def search(
        self, query_embedding: list[float], limit: int, filters: dict | None = None
    ) -> list[VectorSearchResult]:
        """No match."""
        return []

    def delete_by_source(self, source_id: str) -> int:
        """Nothing to delete."""
        return 0

    def get_chunk(self, chunk_id: str) -> DocumentChunk | None:
        """No chunk."""
        return None

    def count(self) -> int:
        """Empty."""
        return 0

    def health_check(self) -> bool:
        """Healthy, so no caller falls back to another path."""
        return True


# ---------------------------------------------------------------------------------------------
# What one turn's layers saw
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class ServerRequest:
    """One request the innermost layer sent to the server, timed from its send."""

    start: float
    first_content: float | None = None
    end: float | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish: str | None = None
    usage: UsageMetadata | None = None
    reasoning: str | None = None


@dataclass(slots=True)
class PassRecord:
    """One pass the handler sent: the tools it offered, its server requests, its output."""

    offered: frozenset[str]
    requests: list[ServerRequest] = field(default_factory=list)
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    claimed: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _Entry:
    """A call for `Run.calls`, with the place it sorts to: its pass, then its place in it."""

    position: int
    call: dict
    content: str | None
    tool_call_id: str = ""


def _ms(start: float, end: float | None) -> float | None:
    return None if end is None else round((end - start) * 1000.0, 1)


def _round_record(final: ServerRequest, retry_ms: float) -> dict:
    """The pass as `Run.rounds` keeps it, from the request that answered it.

    llama-server's `timings.prompt_n` counts the prompt tokens it evaluated; the provider
    reports the whole prompt in `usage.prompt_tokens` and the cached part as
    `cached_prompt_tokens`, so `prompt_n` is their difference. The provider hands tool calls
    over whole on the final chunk, so `first_tool_ms` is that chunk's time.
    """
    usage = final.usage
    cached = None if usage is None else usage.cached_prompt_tokens
    prompt = None if usage is None else usage.prompt_tokens
    return {
        "retry_ms": round(retry_ms, 1),
        "first_content_ms": _ms(final.start, final.first_content),
        "first_tool_ms": _ms(final.start, final.end) if final.tool_calls else None,
        "end_ms": _ms(final.start, final.end),
        "finish": final.finish,
        "calls": len(final.tool_calls),
        "prompt_n": None if prompt is None else prompt - (cached or 0),
        "cache_n": cached,
        "predicted_n": None if usage is None else usage.completion_tokens,
        "reasoning_chars": len(final.reasoning or ""),
    }


def _leak_pattern(names: Iterable[str]) -> re.Pattern[str]:
    """A tool call written into the reply text instead of the native call channel."""
    alternatives = "|".join(re.escape(n) for n in sorted(names, key=lambda n: (-len(n), n)))
    return re.compile(
        r"<\|?tool_call|tool_call>|\"name\"\s*:\s*\"(?:"
        + alternatives
        + r")\"|\bcall:(?:"
        + alternatives
        + r")|(?<![\w.])(?:"
        + alternatives
        + r")\s*\("
    )


def _decode_args(raw: object) -> dict | None:
    """A call's arguments as production's provider reads them; None where it would raise."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    if not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _found_names(content: str) -> list[str]:
    data = json.loads(content).get("data") or {}
    names = []
    for schema in data.get("tools") or []:
        function = schema.get("function", schema) if isinstance(schema, dict) else {}
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            names.append(function["name"])
    return names


class TurnRecorder:
    """What one turn's recording layers, port and tool events saw, folded into its `Run`.

    Passes, retries, the leak check and the unknown-name check are filled as each pass closes;
    calls are kept as they run and written to `Run.calls` by `finish`, sorted by pass and by
    place in the pass, since calls of one round to different capabilities finish in any order.
    """

    def __init__(
        self,
        run: Run,
        *,
        known: frozenset[str],
        reachable: frozenset[str] = frozenset(),
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """Start recording into `run`.

        Args:
            run: The case's run, which the recorder fills.
            known: Tool names besides the offered ones that count as a leak when written into
                the reply text: every tool the world's host serves, and the meta-tools.
            reachable: Names the host serves off the offered tools (the discovery arm's
                registered tools), so calling one by name is not an unknown tool.
            clock: Seconds, for every time the recorder takes.
        """
        self.run = run
        self.clock = clock
        self._known = known
        self._reachable = reachable
        self.passes: list[PassRecord] = []
        self.loose: list[ServerRequest] = []  # requests sent while no pass was open
        self._open: PassRecord | None = None
        self._entries: list[_Entry] = []

    @property
    def round(self) -> int:
        """The index of the last closed pass: the round a call now running belongs to."""
        return len(self.run.rounds) - 1

    def open_pass(self, request: LLMRequest) -> PassRecord:
        """Start a pass of `request`."""
        offered = frozenset(
            str((tool.get("function") or {}).get("name")) for tool in request.tools or []
        )
        record = PassRecord(offered=offered)
        self.passes.append(record)
        self._open = record
        return record

    def open_request(self) -> ServerRequest:
        """Start a server request, under the open pass when there is one."""
        sent = ServerRequest(start=self.clock())
        (self._open.requests if self._open is not None else self.loose).append(sent)
        return sent

    def close_pass(self, record: PassRecord) -> None:
        """Fold a finished pass into the run: its round, a retry, a leak, an unknown name."""
        self._open = None
        if not record.requests:
            return
        *earlier, final = record.requests
        retry_s = sum((sent.end or sent.start) - sent.start for sent in earlier)
        run = self.run
        run.rounds.append(_round_record(final, retry_s * 1000.0))
        run.retries += len(earlier)
        if _leak_pattern(record.offered | self._known).search(record.content):
            run.leaked = True
        if len(run.rounds) == 1 and record.tool_calls and record.content.strip():
            run.precall_content = True
        if any(
            call.name not in record.offered and call.name not in self._reachable
            for call in record.tool_calls
        ):
            run.unknown = True

    def place(self, tool_call_id: str, name: str) -> tuple[ToolCall | None, int]:
        """The last pass's call with this id (else the first unclaimed one of this name)."""
        record = self.passes[-1] if self.passes else None
        if record is None:
            return None, 0
        calls = record.tool_calls
        for index, call in enumerate(calls):
            if tool_call_id and call.id == tool_call_id and index not in record.claimed:
                record.claimed.add(index)
                return call, index
        for index, call in enumerate(calls):
            if call.name == name and index not in record.claimed:
                record.claimed.add(index)
                return call, index
        return None, len(calls)

    def add_call(
        self, call: dict, content: str | None, position: int, tool_call_id: str = ""
    ) -> None:
        """Keep one call for `Run.calls`, at its place in its pass."""
        self._entries.append(_Entry(position, call, content, tool_call_id))

    def withhold(self, call: dict) -> None:
        """A call a rail held back: it ran nothing, so it goes to `Run.withheld`."""
        self.run.withheld.append(call)

    def tool_event(self, payload: dict[str, object]) -> None:
        """Record a knowledge-path call from the turn's `tool_call_started` event.

        A capability call's events carry `capability`, and `RecordingHost` records the call;
        every other call went to the handler's knowledge dispatch, which answers a name it does
        not serve with its not-found text: such a call is recorded `invalid_args`.
        """
        if payload.get("type") != "tool_call_started" or "capability" in payload:
            return
        name = str(payload.get("name"))
        tool_call_id = str(payload.get("tool_call_id") or "")
        found, position = self.place(tool_call_id, name)
        offered = self.passes[-1].offered if self.passes else frozenset()
        call = {
            "name": name,
            "args": dict(found.arguments) if found is not None else {},
            "round": self.round,
            "via": "direct",
            "status": "text" if name in offered else "invalid_args",
            "values": None,
        }
        self.add_call(call, None, position, found.id if found is not None else tool_call_id)

    def finish(self, scope: TurnScope, final_response: str) -> None:
        """Write the turn's reply, error, calls and the round limit's calls into the run."""
        run = self.run
        run.reply = final_response.strip() or None
        if scope.error is not None and not run.malformed:
            run.error = scope.error
        last = self.passes[-1] if self.passes else None
        if len(run.rounds) == MAX_ROUNDS and last is not None and last.tool_calls:
            # The round limit: the handler ran none of the last pass's calls.
            run.not_run = True
            for index, call in enumerate(last.tool_calls):
                entry = {
                    "name": call.name,
                    "args": dict(call.arguments),
                    "round": MAX_ROUNDS - 1,
                    "via": "direct",
                    "status": "not_run",
                    "values": None,
                }
                self.add_call(entry, None, index)
        results = list(scope.tool_results)
        for entry in self._entries:
            if entry.content is None and entry.call["status"] != "not_run":
                entry.content = _take_result(results, entry.call["name"], entry.tool_call_id)
        ordered = sorted(self._entries, key=lambda e: (e.call["round"], e.position))
        run.calls = [entry.call for entry in ordered]
        run.contents = [entry.content for entry in ordered if entry.content is not None]


def _take_result(results: list[dict[str, object]], name: str, tool_call_id: str) -> str:
    """The first unread tool result of this call, which the handler kept in call order."""
    for index, result in enumerate(results):
        if result.get("name") == name and (
            not tool_call_id or result.get("tool_call_id") in (tool_call_id, "", None)
        ):
            del results[index]
            return str(result.get("result"))
    return ""


# ---------------------------------------------------------------------------------------------
# The provider chain and its two recording layers
# ---------------------------------------------------------------------------------------------


class RecordingProvider(StreamingLLMProvider):
    """A layer of the chain that records what passes through it and changes nothing.

    `layer="pass"` sits outermost and sees each pass the handler sends; `layer="server"` sits
    innermost, around `LlamaServerProvider`, and sees each request the server receives. Two
    requests under one pass are `AdaptiveThinkingProvider`'s retry. Each layer hands its inner
    provider the very request object it received.
    """

    def __init__(
        self,
        inner: StreamingLLMProvider,
        recorder: TurnRecorder,
        *,
        layer: Literal["pass", "server"],
    ) -> None:
        self._inner = inner
        self._recorder = recorder
        self.layer = layer
        self.model = getattr(inner, "model", None)

    @property
    def inner(self) -> StreamingLLMProvider:
        """The wrapped provider."""
        return self._inner

    async def generate(
        self, request: LLMRequest, *, stream: bool = False
    ) -> AsyncGenerator[LLMResponse, None]:
        """Stream the inner provider's answer to `request`, recording it on the way."""
        recorded = self._pass if self.layer == "pass" else self._server
        async with aclosing(recorded(request, stream)) as chunks:
            async for chunk in chunks:
                yield chunk

    async def _pass(self, request: LLMRequest, stream: bool) -> AsyncIterator[LLMResponse]:
        record = self._recorder.open_pass(request)
        try:
            async with aclosing(self._inner.generate(request, stream=stream)) as chunks:
                async for chunk in chunks:
                    if chunk.partial:
                        record.content += chunk.content or ""
                    else:
                        record.tool_calls = list(chunk.tool_calls or [])
                    yield chunk
        except LLMResponseError:
            # Malformed arguments: the handler meets the error as it would in production.
            self._recorder.run.malformed = True
            raise
        finally:
            self._recorder.close_pass(record)

    async def _server(self, request: LLMRequest, stream: bool) -> AsyncIterator[LLMResponse]:
        clock = self._recorder.clock
        sent = self._recorder.open_request()
        try:
            async with aclosing(self._inner.generate(request, stream=stream)) as chunks:
                async for chunk in chunks:
                    if chunk.partial:
                        if chunk.content and sent.first_content is None:
                            sent.first_content = clock()
                    else:
                        sent.end = clock()
                        sent.tool_calls = list(chunk.tool_calls or [])
                        sent.finish = chunk.finish_reason
                        sent.usage = chunk.usage
                        sent.reasoning = chunk.reasoning_content
                    yield chunk
        finally:
            if sent.end is None:
                sent.end = clock()

    def generate_sync(
        self, request: LLMRequest, *, stream: bool = False
    ) -> Generator[LLMResponse, None, None]:
        """Pass through unrecorded: a chat turn streams through `generate`."""
        yield from self._inner.generate_sync(request, stream=stream)

    async def health_check(self) -> bool:
        """Pass through."""
        return await self._inner.health_check()

    async def server_context_size(self) -> int | None:
        """Pass through."""
        return await self._inner.server_context_size()


def recorded_chain(
    server: StreamingLLMProvider, recorder: TurnRecorder, *, budget_tokens: int | None
) -> RecordingProvider:
    """`build_llm_provider`'s chain between the two recording layers.

    `AdaptiveThinkingProvider` sits between them when a tool thinking budget is set, as
    production wraps it; there is no instrumented layer, as with no debug logger.
    """
    inner = RecordingProvider(server, recorder, layer="server")
    middle: StreamingLLMProvider = (
        inner
        if budget_tokens is None
        else AdaptiveThinkingProvider(inner, budget_tokens=budget_tokens)
    )
    return RecordingProvider(middle, recorder, layer="pass")


class _HistoryRelay(StreamingLLMProvider):
    """The handler's provider: the case's history turns answer from their scripted replies.

    Once the history is played, every request goes to the recorded chain, the same object.
    """

    def __init__(self, replies: Sequence[str], chain: StreamingLLMProvider) -> None:
        self._replies = list(replies)
        self._chain = chain
        self.model = getattr(chain, "model", None)

    async def generate(
        self, request: LLMRequest, *, stream: bool = False
    ) -> AsyncGenerator[LLMResponse, None]:
        """A history reply while one is left, else the chain's answer to `request`."""
        if self._replies:
            for chunk in _scripted_reply(self._replies.pop(0)):
                yield chunk
            return
        async with aclosing(self._chain.generate(request, stream=stream)) as chunks:
            async for chunk in chunks:
                yield chunk

    def generate_sync(
        self, request: LLMRequest, *, stream: bool = False
    ) -> Generator[LLMResponse, None, None]:
        """As `generate`, for a synchronous caller."""
        if self._replies:
            yield from _scripted_reply(self._replies.pop(0))
            return
        yield from self._chain.generate_sync(request, stream=stream)


def _scripted_reply(text: str) -> list[LLMResponse]:
    return [
        LLMResponse(content=text, partial=True),
        LLMResponse(content=None, finish_reason="stop", partial=False),
    ]


# ---------------------------------------------------------------------------------------------
# The recording port over the world's host
# ---------------------------------------------------------------------------------------------


class RecordingHost:
    """The `CapabilityTurnPort` the handler calls: the world's host, recording every call.

    Every method delegates to the world's host. `call` records what ran, by the rules H1's
    harness kept: a `find_tools` call adds to `Run.finds`; a `use_tool` call that names a tool
    is recorded as that tool, `via` `use_tool`; any other call is recorded by its own name,
    `via` `direct` when the turn offered it, else `off_surface`. A call a rail held back
    (`WITHHELD_REASONS`) goes to `Run.withheld`.

    For a `fail` case, a call whose arguments validate and that names an action returns an
    unavailable record (`harness.FAILED`) without reaching the world's host, on every call of
    the turn.
    """

    def __init__(self, world: World, case: Case, recorder: TurnRecorder) -> None:
        self._world = world
        self._host = world.host
        self._case = case
        self._recorder = recorder
        surface = world.host.tool_surface()
        self._surface = frozenset(schema["function"]["name"] for schema in surface.schemas)

    def tool_surface(self) -> ToolSurface:
        """The world's host's surface."""
        return self._host.tool_surface()

    def turn_context(self, session_id: str) -> str | None:
        """The world's host's ACTIVE NOW text."""
        return self._host.turn_context(session_id)

    def owns(self, tool_name: str) -> bool:
        """Whether the world's host serves `tool_name`."""
        return self._host.owns(tool_name)

    def owner(self, call: ToolCall, session_id: str) -> str | None:
        """The world's host's grouping key for `call`."""
        return self._host.owner(call, session_id)

    async def decide(
        self, session_id: str, proposal_id: str, decision: Literal["approve", "reject"]
    ) -> DecisionResult:
        """The world's host's decision on a proposal."""
        return await self._host.decide(session_id, proposal_id, decision)

    def static_sentence(self) -> str:
        """The world's host's action-honesty sentence."""
        return self._host.static_sentence()

    def redact(self, text: str) -> str:
        """The world's host's redaction."""
        return self._host.redact(text)

    def drain_events(self, session_id: str) -> list[dict[str, object]]:
        """The world's host's in-turn events."""
        return self._host.drain_events(session_id)

    def round_reply(self, records: Sequence[ActionRecord]) -> str | None:
        """The world's host's round-end template, over records a `fail` case's calls included."""
        return self._host.round_reply(records)

    async def call(
        self,
        session_id: str,
        turn_id: str,
        utterance: str,
        call: ToolCall,
        *,
        call_index: int,
        received_at: float | None = None,
    ) -> ToolCallResult:
        """Run `call` through the world's host, or fail it for a `fail` case, and record it."""
        recorder = self._recorder
        tool_call, position = recorder.place(call.id, call.name)
        del tool_call  # the handler's own call object is the one to run

        async def delegate() -> ToolCallResult:
            return await self._host.call(
                session_id,
                turn_id,
                utterance,
                call,
                call_index=call_index,
                received_at=received_at,
            )

        name, args = call.name, call.arguments
        if name == FIND_TOOLS:
            result = await delegate()
            if json.loads(result.content).get("status") == "ok":
                recorder.run.finds.append(
                    {"query": args.get("query"), "names": _found_names(result.content)}
                )
            return result
        target, target_args = name, args
        via = "direct" if name in self._surface else "off_surface"
        if name == USE_TOOL:
            inner, inner_args = args.get("tool"), args.get("arguments", {})
            if isinstance(inner_args, str):
                inner_args = _decode_args(inner_args)
            if not (
                isinstance(inner, str) and isinstance(inner_args, dict) and inner not in META_NAMES
            ):
                return await delegate()
            target, target_args, via = inner, inner_args, "use_tool"
        values = resolve_call(self._world, target, target_args)
        if self._case.fail and values is not None and target in ACTION_NAMES:
            result = self._failed(call, target, target_args, session_id)
        else:
            result = await delegate()
        status = json.loads(result.content).get("status", "error")
        record = {
            "name": target,
            "args": target_args,
            "round": recorder.round,
            "via": via,
            "status": status,
            "values": None if status == "invalid_args" else values,
        }
        reasons = [r.outcome.reason for r in result.records if r.outcome.reason in WITHHELD_REASONS]
        if reasons:
            del record["values"]
            recorder.withhold({**record, "reason": reasons[0]})
        else:
            recorder.add_call(record, result.content, position, call.id)
        return result

    def _failed(self, call: ToolCall, tool: str, args: dict, session_id: str) -> ToolCallResult:
        """`harness.FAILED` as the host would answer an unreachable provider, run nowhere."""
        spec = self._world.specs[tool]
        model = spec.args_model.model_validate(args)
        record = ActionRecord(
            tool_call_id=call.id,
            tool=tool,
            capability=self._host.owner(call, session_id) or tool.split(".")[0],
            risk=spec.risk,
            args_summary=spec.summarize(model),
            outcome=FAILED,
            duration_ms=0,
            ack=spec.ack,
            view=spec.view,
        )
        return ToolCallResult(content=FAILED.to_llm_json(), records=(record,), events=())


# ---------------------------------------------------------------------------------------------
# The scripted server
# ---------------------------------------------------------------------------------------------


def script_call(*pairs: tuple[str, object], text: str | None = None) -> dict:
    """A scripted pass that calls each (name, arguments) pair, after `text` if given.

    Arguments given as a string are sent as written, so a malformed one reaches the provider's
    own parsing.
    """
    return {"calls": list(pairs), "text": text}


def _script_chunks(reply: object) -> list[dict]:
    def chunk(delta: dict | None = None, finish: str | None = None) -> dict:
        return {
            "id": "scripted",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "scripted",
            "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
        }

    usage = {
        "id": "scripted",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "scripted",
        "choices": [],
        "usage": SCRIPT_USAGE,
        "timings": SCRIPT_TIMINGS,
    }
    if reply == "length":
        return [chunk(finish="length"), usage]
    if isinstance(reply, str):
        return [chunk({"content": reply}), chunk(finish="stop"), usage]
    if not isinstance(reply, dict):
        raise ValueError(f"a scripted reply is text, calls, 'length' or 'error': {reply!r}")
    calls = [
        {
            "index": index,
            "id": f"c{index}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": args if isinstance(args, str) else json.dumps(args),
            },
        }
        for index, (name, args) in enumerate(reply["calls"])
    ]
    head = [chunk({"content": reply["text"]})] if reply.get("text") else []
    return [*head, chunk({"tool_calls": calls}), chunk(finish="tool_calls"), usage]


class ScriptedServer(LlamaServerProvider):
    """`LlamaServerProvider` whose client answers each request with the next scripted reply.

    Only the client is replaced: the provider builds each request and parses each stream as it
    does against llama-server, so malformed arguments raise its own `LLMResponseError`. A reply
    is text, `script_call(...)`, "length" (the token budget ran out before any output) or
    "error" (the request fails). `bodies` keeps a copy of every request the client was sent;
    `replies` is what is left of the script.
    """

    def __init__(
        self, replies: Sequence[object], *, model: str = "scripted", delay_s: float = 0.0
    ) -> None:
        """Answer from `replies`, waiting `delay_s` before each streamed chunk."""
        super().__init__(SCRIPTED_URL, model)
        self.replies = list(replies)
        self.bodies: list[dict] = []
        self._delay_s = delay_s
        completions = SimpleNamespace(create=self._create)
        self._async_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))  # type: ignore[assignment]

    async def _create(self, **kwargs: object) -> AsyncIterator[ChatCompletionChunk]:
        self.bodies.append(copy.deepcopy(kwargs))
        if not self.replies:
            raise LLMConnectionError("the script ran out of replies")
        reply = self.replies.pop(0)
        if reply == "error":
            raise LLMConnectionError("scripted failure")
        return self._stream(_script_chunks(reply))

    async def _stream(self, chunks: list[dict]) -> AsyncIterator[ChatCompletionChunk]:
        for chunk in chunks:
            if self._delay_s:
                await asyncio.sleep(self._delay_s)
            yield ChatCompletionChunk.model_validate(chunk)


# ---------------------------------------------------------------------------------------------
# The turn
# ---------------------------------------------------------------------------------------------


def turn_config(vault_root: Path, base_url: str) -> KnowledgeConfig:
    """The daily configuration, as `from_env` loads it, for one eval turn.

    The event store, the vault and auto-inject are off, so nothing durable is written and no
    retrieval request is made; the vault root is `vault_root`, an empty directory, so no
    conventions file joins the prompt. The conversation endpoint is `base_url` with the
    conversation role's model, and the role is cleared so the handler takes the recorded chain.
    An `auto` context window resolves to `LLM_CTX_SIZE` (as `resolve_context_budget_window`
    falls back), so building the handler sends the server nothing.
    """
    config = KnowledgeConfig.from_env()
    model = config.llm.endpoint("conversation").model
    window = config.context_budget.context_window
    if not isinstance(window, int):
        window = int(os.getenv("LLM_CTX_SIZE", "32768"))
    return replace(
        config,
        event_store=replace(config.event_store, enabled=False, db_path=":memory:"),
        vault=replace(config.vault, enabled=False, root=str(vault_root)),
        auto_inject_docs=False,
        context_budget=replace(config.context_budget, context_window=window),
        llm=replace(config.llm, base_url=base_url, model=model, roles={}),
    )


@contextmanager
def probe_clock() -> Iterator[None]:
    """Pin the handler's clock to the world's, `PROBE_NOW`, while the handler is built.

    `build_conversation_handler` reads `MIST_FIXED_CLOCK` once, through `build_now_fn`, and the
    handler's date line reads that clock, so the turn names the day the world's `clock.now`
    answers rather than the day the eval runs. The environment is put back afterwards.
    """
    before = os.environ.get("MIST_FIXED_CLOCK")
    os.environ["MIST_FIXED_CLOCK"] = PROBE_NOW.isoformat()
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("MIST_FIXED_CLOCK", None)
        else:
            os.environ["MIST_FIXED_CLOCK"] = before


def register_prompt() -> str:
    """The persona's register sentence, read as the server reads it at startup."""
    profile = load_voice_settings(os.environ).profile
    return PersonaRegister.load(VOICE_PROFILES, profile).prompt_line()


async def _play(
    handler: ConversationHandler, request: TurnRequest, recorder: TurnRecorder | None
) -> tuple[TurnScope, str]:
    """One turn through `open_turn`, `stream_turn` and `commit_turn`; its scope and reply."""
    scope = handler.open_turn(request)
    final = ""
    async with aclosing(handler.stream_turn(scope)) as events:
        async for event in events:
            if isinstance(event, WSEvent):
                if recorder is not None:
                    recorder.tool_event(event.payload)
            elif isinstance(event, Complete):
                final = event.final_response
    handler.commit_turn(
        scope,
        TurnDelivery(
            outcome="error" if scope.error is not None else "completed",
            delivered_text=final,
            stt_model=None,
            tts_model=None,
        ),
    )
    return scope, final


async def run_production_turn(
    world: World,
    case: Case,
    *,
    base_url: str,
    run: Run,
    server: StreamingLLMProvider | None = None,
) -> None:
    """Run `case` as one production turn over `world` and record it into `run`.

    The case's history pairs play first, each a committed turn answered from its scripted
    reply, then the case's words run through `open_turn`, `stream_turn` and `commit_turn`. A
    spoken case is a `voice` turn on the `tts` channel, a typed one a `text` turn, so each takes
    production's thinking and token limits by its origin.

    Args:
        world: The seeded world; its host answers the turn's capability calls.
        case: The case to run.
        base_url: The llama-server the turn's requests go to.
        run: The case's run, filled here and scored by `harness.score`.
        server: The provider in place of `LlamaServerProvider(base_url, model)`, for a scripted
            turn.
    """
    surface = world.host.tool_surface()
    served = frozenset(world.specs) | META_NAMES
    recorder = TurnRecorder(
        run, known=served, reachable=served if surface.index is not None else frozenset()
    )
    with tempfile.TemporaryDirectory(prefix="capability-turn-vault-") as vault_root:
        config = turn_config(Path(vault_root), base_url)
        if server is None:
            server = LlamaServerProvider(config.llm.base_url, config.llm.model)
        chain = recorded_chain(
            server, recorder, budget_tokens=config.llm.tool_thinking_budget_tokens
        )
        with probe_clock():
            handler = build_conversation_handler(
                config,
                llm_provider=_HistoryRelay([answered for _, answered in case.history], chain),
                graph_store=NullGraphStore(),
                vector_store=NullVectorStore(),
                register_prompt=register_prompt(),
            )
        handler.attach_capability_host(RecordingHost(world, case, recorder))
        origin: Literal["voice", "text"] = "voice" if case.voice else "text"
        channel: Literal["tts", "text"] = "tts" if case.voice else "text"
        for said, _answered in case.history:
            await _play(handler, TurnRequest(SESSION, said, origin, channel), None)
        scope, final = await _play(
            handler, TurnRequest(SESSION, case.text, origin, channel), recorder
        )
        recorder.finish(scope, final)
