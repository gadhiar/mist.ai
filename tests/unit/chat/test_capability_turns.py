"""Capability tools as native tool calls of the main chat pass, through `CapabilityTurnPort`.

`ConversationHandler.attach_capability_host` binds the port. Each turn reads the host's tool
surface once and sends the knowledge tools plus the surface's schemas on every pass, so the
prompt prefix llama-server cached for pass 1 holds for every later pass. A call whose
`host.owner` is not None runs through `host.call`; any other call runs through the knowledge
dispatch. These tests drive whole turns through `handle_message_streaming` with
`FakeStreamingLLMProvider` and `FakeHost`, a fake that follows the port's tool-call methods
(`backend/capabilities/contracts.py`, `CapabilityTurnPort`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from backend.capabilities.catalog import ToolSurface
from backend.capabilities.contracts import (
    ActionRecord,
    DecisionResult,
    ToolCallResult,
    ToolOutcome,
)
from backend.capabilities.replies import reply_for, round_end_reply
from backend.chat.context_budget import ContextBudgetPlanner, TurnDeltaPart
from backend.chat.context_tag import CONTEXT_CLOSE, CONTEXT_OPEN, wrap_context
from backend.chat.conversation_handler import (
    KNOWLEDGE_TOOL_SCHEMAS,
    ConversationHandler,
    _capability_tool_events,
    _render_turn_delta,
    active_part,
)
from backend.chat.stream_events import Complete, StreamEvent, Token, WSEvent
from backend.chat.turn_scope import TurnRequest, TurnScope
from backend.knowledge.models import RetrievalResult
from backend.knowledge.retrieval.knowledge_retriever import KnowledgeRetriever
from backend.knowledge.storage.graph_store import GraphStore
from backend.llm.models import ToolCall as LLMToolCall
from tests.mocks.config import build_test_config
from tests.mocks.embeddings import FakeEmbeddingGenerator
from tests.mocks.neo4j import FakeNeo4jConnection
from tests.mocks.streaming_llm import FakeStreamingLLMProvider, ScriptedPass
from tests.unit.conftest import make_test_conventions_loader

SECRET = "tok-quince-7741"
SENTENCE = "Actions run only through the action system."
INDEX = "=== MORE TOOLS ===\nmusic.play: Play music on a speaker."

# Tool name -> owning capability. The key is the owner, not the name's prefix: alarms owns
# `timers.start`, as the real host's registry has it.
OWNERS: dict[str, str] = {
    "timers.start": "alarms",
    "alarms.set": "alarms",
    "lights.power": "lights",
    "confirmation.decide": "lights",
}
FIND_TOOLS = "find_tools"
USE_TOOL = "use_tool"


def schema(name: str) -> dict[str, Any]:
    """A function schema in the shape the catalog builds."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Run {name}.",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def surface(*names: str, index: str | None = None) -> ToolSurface:
    names = names or ("timers.start", "alarms.set", "lights.power")
    return ToolSurface(
        schemas=tuple(schema(name) for name in names),
        index=index,
        fingerprint="fp-" + "-".join(names),
    )


def call(name: str, call_id: str = "call-1", **arguments: Any) -> LLMToolCall:
    return LLMToolCall(id=call_id, name=name, arguments=arguments)


def record(
    *,
    tool: str = "timers.start",
    capability: str = "alarms",
    status: Literal[
        "ok", "invalid_args", "pending_confirmation", "unavailable", "error", "denied"
    ] = "ok",
    summary: str = "Timer set for 10 minutes.",
    reason: str | None = None,
    tool_call_id: str = "call-1",
    args_summary: str = "minutes=10",
) -> ActionRecord:
    return ActionRecord(
        tool_call_id=tool_call_id,
        tool=tool,
        capability=capability,
        risk="reversible",
        args_summary=args_summary,
        outcome=ToolOutcome(status=status, summary=summary, reason=reason),
        duration_ms=7,
        power_level="full",
        ack="On it.",
        view="timers",
    )


def result(*records: ActionRecord, events: Sequence[dict[str, object]] = ()) -> ToolCallResult:
    content = records[0].outcome.to_llm_json() if records else '{"status":"ok"}'
    return ToolCallResult(content=content, records=records, events=tuple(events))


Script = Callable[[LLMToolCall], Awaitable[ToolCallResult]]


class FakeHost:
    """A `CapabilityTurnPort` for the tool-call path.

    `owner` follows the real host's keys: a registered tool's owning capability, `use_tool`
    the owner of the tool it names, `find_tools` (and a `use_tool` naming no registered
    tool) `FIND_TOOLS`, any other name None. `call` runs `scripts[name]` when there is one;
    otherwise it returns one ok record for the tool it ran. Every call is logged in `calls`.
    """

    def __init__(
        self,
        *,
        tool_surface: ToolSurface | None = None,
        owners: dict[str, str] | None = None,
        context: str | None = None,
        decide_result: DecisionResult | None = None,
        drain_script: Sequence[list[dict[str, object]]] = (),
    ) -> None:
        self.surface = tool_surface if tool_surface is not None else surface()
        self.owners = dict(OWNERS if owners is None else owners)
        self.context = context
        self.decide_result = decide_result
        self.scripts: dict[str, Script] = {}
        self.calls: list[dict[str, Any]] = []
        self.surface_reads = 0
        self.context_reads: list[str] = []
        self.decide_calls: list[tuple[str, str, str]] = []
        self.rounds: list[list[ActionRecord]] = []
        self._drain_script = list(drain_script)

    def tool_surface(self) -> ToolSurface:
        self.surface_reads += 1
        return self.surface

    def turn_context(self, session_id: str) -> str | None:
        self.context_reads.append(session_id)
        return self.context

    def owns(self, tool_name: str) -> bool:
        return tool_name in self.owners or tool_name in (FIND_TOOLS, USE_TOOL)

    def owner(self, tool_call: LLMToolCall, session_id: str) -> str | None:
        if tool_call.name == FIND_TOOLS:
            return FIND_TOOLS
        if tool_call.name == USE_TOOL:
            return self.owners.get(str(tool_call.arguments.get("tool")), FIND_TOOLS)
        return self.owners.get(tool_call.name)

    async def call(
        self,
        session_id: str,
        turn_id: str,
        utterance: str,
        tool_call: LLMToolCall,
        *,
        call_index: int,
        received_at: float | None = None,
    ) -> ToolCallResult:
        self.calls.append(
            {
                "session_id": session_id,
                "turn_id": turn_id,
                "utterance": utterance,
                "call": tool_call,
                "call_index": call_index,
                "received_at": received_at,
            }
        )
        script = self.scripts.get(tool_call.name)
        if script is not None:
            return await script(tool_call)
        if tool_call.name == FIND_TOOLS:
            return result()
        tool = tool_call.name
        if tool == USE_TOOL:
            tool = str(tool_call.arguments.get("tool"))
        return result(record(tool=tool, capability=self.owners[tool], tool_call_id=tool_call.id))

    async def decide(
        self, session_id: str, proposal_id: str, decision: Literal["approve", "reject"]
    ) -> DecisionResult:
        self.decide_calls.append((session_id, proposal_id, decision))
        assert self.decide_result is not None
        return self.decide_result

    def static_sentence(self) -> str:
        return SENTENCE

    def redact(self, text: str) -> str:
        return text.replace(SECRET, "***")

    def drain_events(self, session_id: str) -> list[dict[str, object]]:
        return self._drain_script.pop(0) if self._drain_script else []

    def round_reply(self, records: Sequence[ActionRecord]) -> str | None:
        # The real rule, redacted as the host redacts it, so the handler meets the template
        # it would meet in production. Each round's records are logged in `rounds`.
        self.rounds.append(list(records))
        text = round_end_reply(records)
        return None if text is None else self.redact(text)


class FakeEventStore:
    def __init__(self) -> None:
        self.events: list[Any] = []
        self._sessions: dict[str, SimpleNamespace] = {}

    def get_session(self, session_id: str):  # noqa: ANN201
        return self._sessions.get(session_id)

    def start_session(self, session_id: str, **_kwargs: Any) -> None:
        self._sessions[session_id] = SimpleNamespace(turn_count=0)

    def append_turn(self, event: Any) -> str:
        self.events.append(event)
        self._sessions[event.session_id].turn_count += 1
        return f"evt-{len(self.events)}"


class CountingDispatcher:
    def __init__(self) -> None:
        self.wakes = 0

    def wake(self) -> None:
        self.wakes += 1


class _EmptyRetriever(KnowledgeRetriever):
    async def retrieve(self, query: str, user_id: str = "User", **_kwargs: Any) -> RetrievalResult:
        return RetrievalResult(
            query=query,
            user_id=user_id,
            facts=[],
            entities_found=0,
            total_facts=0,
            formatted_context="",
            retrieval_time_ms=0.0,
            vector_search_time_ms=0.0,
            graph_traversal_time_ms=0.0,
            config_used={},
        )


class _FakeExtractionPipeline:
    async def extract_from_utterance(self, **_kwargs: Any):  # noqa: ANN201
        from backend.knowledge.extraction.validator import ValidationResult

        return ValidationResult(valid=True, entities=[], relationships=[])


class KnowledgeDispatch:
    """Stands in for `_dispatch_tool`, the knowledge dispatch, and records what reached it."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.scripts: dict[str, Callable[[LLMToolCall], Awaitable[str]]] = {}

    async def __call__(self, scope: TurnScope, tool_call: LLMToolCall) -> str:
        self.calls.append(tool_call.name)
        script = self.scripts.get(tool_call.name)
        if script is not None:
            return await script(tool_call)
        return f"knowledge result for {tool_call.name}"


class SpyPlanner(ContextBudgetPlanner):
    """Records the tools and delta parts each plan was asked to charge."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.tools: list[Any] = []
        self.delta_parts: list[Any] = []

    def plan(self, **kwargs: Any):  # noqa: ANN201
        self.tools.append(kwargs.get("tools"))
        self.delta_parts.append(kwargs.get("delta_parts"))
        return super().plan(**kwargs)


class RecordingTracker:
    """A `ToolUsageTracker` stand-in that keeps every record it is given."""

    def __init__(self) -> None:
        self.records: list[Any] = []

    def record(self, tool_record: Any) -> None:
        self.records.append(tool_record)


def make_handler(
    passes: Sequence[ScriptedPass] = (),
    *,
    host: FakeHost | None = None,
    dispatcher: CountingDispatcher | None = None,
    planner: bool = False,
) -> tuple[ConversationHandler, FakeStreamingLLMProvider, FakeEventStore]:
    config = build_test_config()
    graph_store = GraphStore(FakeNeo4jConnection(), FakeEmbeddingGenerator())
    provider = FakeStreamingLLMProvider(list(passes))
    handler = ConversationHandler(
        config=config,
        graph_store=graph_store,
        extraction_pipeline=_FakeExtractionPipeline(),
        retriever=_EmptyRetriever(config=config, graph_store=graph_store),
        llm_provider=provider,
        conventions_loader=make_test_conventions_loader(),
        budget_planner=SpyPlanner(config.context_budget) if planner else None,
    )
    store = FakeEventStore()
    handler.event_store = store  # type: ignore[assignment]
    handler._dispatch_tool = KnowledgeDispatch()  # type: ignore[method-assign]
    if dispatcher is not None:
        handler._extraction_dispatcher = dispatcher  # type: ignore[assignment]
    if host is not None:
        handler.attach_capability_host(host)  # type: ignore[arg-type]
    return handler, provider, store


def knowledge(handler: ConversationHandler) -> KnowledgeDispatch:
    dispatch = handler._dispatch_tool
    assert isinstance(dispatch, KnowledgeDispatch)
    return dispatch


async def collect(
    handler: ConversationHandler, message: str = "set a timer", session_id: str = "s1"
) -> list[StreamEvent]:
    return [
        event
        async for event in handler.handle_message_streaming(
            user_message=message, session_id=session_id
        )
    ]


def capture_scopes(handler: ConversationHandler) -> list[TurnScope]:
    """Record each `TurnScope` the handler opens, so a test can reach a turn's own state."""
    scopes: list[TurnScope] = []
    open_turn = handler.open_turn

    def _open_turn(request: TurnRequest) -> TurnScope:
        scope = open_turn(request)
        scopes.append(scope)
        return scope

    handler.open_turn = _open_turn  # type: ignore[method-assign]
    return scopes


def payloads(events: list[StreamEvent]) -> list[dict[str, Any]]:
    return [event.payload for event in events if isinstance(event, WSEvent)]


def tokens(events: list[StreamEvent]) -> list[Token]:
    return [event for event in events if isinstance(event, Token)]


def complete(events: list[StreamEvent]) -> Complete:
    assert isinstance(events[-1], Complete)
    return events[-1]


def history(handler: ConversationHandler, session_id: str = "s1") -> list[tuple[str, str]]:
    return [(m.role, m.content) for m in handler.sessions[session_id].messages]


def static_message(request: Any) -> str:
    """The static system template, found by the section heading it always carries."""
    templates = [
        m["content"]
        for m in request.messages
        if m["role"] == "system" and "=== GUIDELINES ===" in m["content"]
    ]
    assert len(templates) == 1
    return templates[0]


def tool_messages(request: Any) -> list[tuple[str, str]]:
    return [(m["tool_call_id"], m["content"]) for m in request.messages if m["role"] == "tool"]


# --- Tools on every pass ------------------------------------------------------


class TestToolsOnEveryPass:
    @pytest.mark.asyncio
    async def test_every_pass_sends_the_knowledge_tools_then_the_surface(self):
        host = FakeHost()
        handler, provider, _store = make_handler(
            [ScriptedPass(tool_calls=[call("timers.start")]), ScriptedPass(chunks=["Done."])],
            host=host,
        )

        await collect(handler)

        expected = [*KNOWLEDGE_TOOL_SCHEMAS, *host.surface.schemas]
        assert [request.tools for request in provider.calls] == [expected, expected]

    @pytest.mark.asyncio
    async def test_the_bytes_are_identical_on_every_pass_when_the_surface_changes_mid_turn(self):
        host = FakeHost()

        async def _swap(tool_call: LLMToolCall) -> ToolCallResult:
            host.surface = surface("lights.power", index=INDEX)
            return result(record(tool_call_id=tool_call.id))

        host.scripts["timers.start"] = _swap
        handler, provider, _store = make_handler(
            [ScriptedPass(tool_calls=[call("timers.start")]), ScriptedPass(chunks=["Done."])],
            host=host,
        )

        await collect(handler)

        first, second = (json.dumps(request.tools) for request in provider.calls)
        assert first == second
        assert host.surface_reads == 1
        assert static_message(provider.calls[0]) == static_message(provider.calls[1])

    @pytest.mark.asyncio
    async def test_without_a_host_every_pass_sends_the_knowledge_tools_alone(self):
        handler, provider, _store = make_handler(
            [ScriptedPass(tool_calls=[call("query_vault", query="keys")]), ScriptedPass()]
        )

        await collect(handler, "where are my keys")

        assert [request.tools for request in provider.calls] == [
            KNOWLEDGE_TOOL_SCHEMAS,
            KNOWLEDGE_TOOL_SCHEMAS,
        ]
        assert all(SENTENCE not in str(m["content"]) for m in provider.calls[0].messages)

    @pytest.mark.asyncio
    async def test_a_turn_with_no_call_makes_one_pass_with_every_tool(self):
        host = FakeHost()
        handler, provider, _store = make_handler([ScriptedPass(chunks=["Hello there."])], host=host)

        events = await collect(handler, "hi")

        assert len(provider.calls) == 1
        assert provider.calls[0].tools == [*KNOWLEDGE_TOOL_SCHEMAS, *host.surface.schemas]
        assert host.calls == []
        assert [type(e) for e in events] == [Token, Complete]
        assert complete(events).final_response == "Hello there."

    @pytest.mark.asyncio
    async def test_the_budget_planner_charges_the_full_tool_list(self):
        host = FakeHost()
        handler, _provider, _store = make_handler(
            [ScriptedPass(chunks=["Hi."])], host=host, planner=True
        )

        await collect(handler, "hi")

        planner = handler._budget_planner
        assert isinstance(planner, SpyPlanner)
        assert planner.tools == [[*KNOWLEDGE_TOOL_SCHEMAS, *host.surface.schemas]]


class TestStaticTemplate:
    @pytest.mark.asyncio
    async def test_it_ends_with_the_sentence_and_is_identical_across_turns(self):
        host = FakeHost()
        handler, provider, _store = make_handler(
            [ScriptedPass(chunks=["One."]), ScriptedPass(chunks=["Two."])], host=host
        )

        await collect(handler, "hi")
        await collect(handler, "hello again")

        first, second = (static_message(request) for request in provider.calls)
        assert first.endswith(f"\n{SENTENCE}")
        assert first == second

    @pytest.mark.asyncio
    async def test_the_surface_index_follows_the_sentence(self):
        host = FakeHost(tool_surface=surface("timers.start", index=INDEX))
        handler, provider, _store = make_handler([ScriptedPass(chunks=["Hi."])], host=host)

        await collect(handler, "hi")

        assert static_message(provider.calls[0]).endswith(f"\n{SENTENCE}\n\n{INDEX}")


class TestPrefixFingerprint:
    def _fingerprint(self, handler: ConversationHandler) -> dict[str, str]:
        session = handler.get_or_create_session("s1")
        layout = handler._build_messages(session, 10, pending_user_message="hello")
        return dict(layout.prefix_fingerprint)

    def test_the_tool_schemas_entry_hashes_the_full_tool_list(self):
        host = FakeHost()
        handler, _provider, _store = make_handler(host=host)

        tools_json = json.dumps([*KNOWLEDGE_TOOL_SCHEMAS, *host.surface.schemas], sort_keys=True)
        expected = hashlib.sha256(tools_json.encode("utf-8")).hexdigest()
        assert self._fingerprint(handler)["tool schemas"] == expected

    def test_a_new_surface_changes_the_tool_schemas_entry(self):
        host = FakeHost()
        handler, _provider, _store = make_handler(host=host)
        before = self._fingerprint(handler)

        host.surface = surface("lights.power")

        assert self._fingerprint(handler)["tool schemas"] != before["tool schemas"]

    def test_without_a_host_it_hashes_the_knowledge_tools(self):
        handler, _provider, _store = make_handler()

        tools_json = json.dumps(KNOWLEDGE_TOOL_SCHEMAS, sort_keys=True)
        expected = hashlib.sha256(tools_json.encode("utf-8")).hexdigest()
        assert self._fingerprint(handler)["tool schemas"] == expected


# --- ACTIVE NOW -----------------------------------------------------------------

ACTIVE = "Timer: 9 minutes left.\nMIST asked: turn off the porch lights."


class TestActiveNow:
    """The host's `turn_context` is the `active` delta part, behind `Active now:` in the tag."""

    @pytest.mark.asyncio
    async def test_the_block_is_in_the_final_user_message_of_every_pass(self):
        host = FakeHost(context=ACTIVE)
        handler, provider, _store = make_handler(
            [ScriptedPass(tool_calls=[call("timers.start")]), ScriptedPass(chunks=["Done."])],
            host=host,
        )

        await collect(handler)

        finals = [
            next(m["content"] for m in reversed(r.messages) if m["role"] == "user")
            for r in provider.calls
        ]
        assert len(finals) == 2
        for final in finals:
            assert (
                final.index(CONTEXT_OPEN)
                < final.index(f"\nActive now:\n{ACTIVE}\n")
                < final.index(CONTEXT_CLOSE)
            )
        assert host.context_reads == ["s1"]

    @pytest.mark.asyncio
    async def test_there_is_no_block_when_the_host_has_nothing_active(self):
        host = FakeHost(context=None)
        handler, provider, _store = make_handler([ScriptedPass(chunks=["Hi."])], host=host)

        await collect(handler, "hi")

        assert host.context_reads == ["s1"]
        assert all("Active now:" not in str(m["content"]) for m in provider.calls[0].messages)

    def test_it_follows_memory_and_precedes_the_spoken_register(self):
        from backend.chat.conversation_handler import _DELTA_ORDER

        parts = [
            TurnDeltaPart(kind="register", text="Be brief.", prunable=False),
            active_part(ACTIVE),
            TurnDeltaPart(kind="retrieval", text="A note.", prunable=True),
            TurnDeltaPart(kind="clock", text="It is 09:30.", prunable=False),
            TurnDeltaPart(kind="memory", text="A memory.", prunable=True),
            TurnDeltaPart(kind="interruption", text="Cut off.", prunable=False),
        ]
        assert {part.kind for part in parts} == set(_DELTA_ORDER)

        _messages, delta_text = _render_turn_delta(parts, "hello", "user_prefix")

        assert delta_text == wrap_context(
            "It is 09:30.\n\n"
            "Cut off.\n\n"
            "A note.\n\n"
            "A memory.\n\n"
            f"Active now:\n{ACTIVE}\n\n"
            "Be brief."
        )

    @pytest.mark.asyncio
    async def test_the_planner_charges_it_whole_and_the_prompt_carries_it_unpruned(self):
        long_active = " ".join(f"Timer {n}: {n} minutes left." for n in range(200))
        host = FakeHost(context=long_active)
        handler, provider, _store = make_handler(
            [ScriptedPass(chunks=["Hi."])], host=host, planner=True
        )
        handler.config.date_line = False  # the active part alone is this test's input

        await collect(handler, "hi")

        planner = handler._budget_planner
        assert isinstance(planner, SpyPlanner)
        assert planner.delta_parts == [
            [TurnDeltaPart(kind="active", text=f"Active now:\n{long_active}", prunable=False)]
        ]
        assert f"Active now:\n{long_active}" in provider.calls[0].messages[-1]["content"]

    def test_an_active_part_takes_its_whole_size_from_the_retrieval_budget(self):
        planner = ContextBudgetPlanner(build_test_config().context_budget)
        active = TurnDeltaPart(kind="active", text=" ".join(["minutes left"] * 300), prunable=False)

        def _plan(parts: list[TurnDeltaPart]) -> Any:
            return planner.plan(
                persona_text=None,
                static_text="static",
                retrieval_result=None,
                history=[],
                tools=None,
                max_output_tokens=400,
                delta_parts=parts,
            )

        without, with_active = _plan([]), _plan([active])

        assert with_active.retrieval_budget < without.retrieval_budget
        assert with_active.history_budget == without.history_budget


# --- Dispatch -----------------------------------------------------------------


class TestDispatch:
    @pytest.mark.asyncio
    async def test_a_capability_call_goes_to_the_host_with_its_turn_fields(self):
        host = FakeHost()
        handler, _provider, _store = make_handler(
            [ScriptedPass(tool_calls=[call("timers.start", minutes=10)]), ScriptedPass()],
            host=host,
        )
        before = time.monotonic()

        await collect(handler, "set a timer for ten minutes")

        (sent,) = host.calls
        assert sent["session_id"] == "s1"
        assert sent["utterance"] == "set a timer for ten minutes"
        assert sent["call"] == call("timers.start", minutes=10)
        assert sent["call_index"] == 1
        assert sent["turn_id"]
        assert before <= sent["received_at"] <= time.monotonic()
        assert knowledge(handler).calls == []

    @pytest.mark.asyncio
    async def test_a_call_no_capability_owns_goes_to_the_knowledge_dispatch(self):
        host = FakeHost()
        handler, _provider, _store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[
                        call("query_vault", "call-1", query="keys"),
                        call("timers.start", "call-2"),
                    ]
                ),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )

        await collect(handler)

        assert knowledge(handler).calls == ["query_vault"]
        assert [(c["call"].name, c["call_index"]) for c in host.calls] == [("timers.start", 2)]

    @pytest.mark.asyncio
    async def test_the_next_pass_reads_each_result_as_its_tool_message(self):
        host = FakeHost()
        handler, provider, _store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[
                        call("query_vault", "call-1", query="keys"),
                        call("timers.start", "call-2"),
                    ]
                ),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )

        await collect(handler)

        assert tool_messages(provider.calls[1]) == [
            ("call-1", "knowledge result for query_vault"),
            ("call-2", record(tool_call_id="call-2").outcome.to_llm_json()),
        ]

    @pytest.mark.asyncio
    async def test_each_record_yields_its_event_pair_then_the_results_events(self):
        host = FakeHost()
        resolved = {"type": "action_resolved", "proposal_id": "p1", "resolution": "approved"}
        first = record(tool="lights.power", capability="lights", summary="Lights off.")
        second = record(
            tool="lights.power",
            capability="lights",
            status="error",
            summary="Could not reach the hub.",
            reason=f"unreachable {SECRET}",
            tool_call_id="call-1b",
        )

        async def _decide(tool_call: LLMToolCall) -> ToolCallResult:
            return result(first, second, events=[resolved])

        host.scripts["confirmation.decide"] = _decide
        handler, _provider, _store = make_handler(
            [
                ScriptedPass(tool_calls=[call("confirmation.decide", answer="yes")]),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )

        events = await collect(handler, "yes")

        assert payloads(events) == [
            *_capability_tool_events(first, host.redact),
            *_capability_tool_events(second, host.redact),
            resolved,
        ]
        started, completed = _capability_tool_events(second, host.redact)
        assert (started["type"], started["capability"], started["risk"]) == (
            "tool_call_started",
            "lights",
            "reversible",
        )
        assert (completed["type"], completed["status"], completed["error"]) == (
            "tool_call_completed",
            "error",
            "error: unreachable ***",
        )
        assert complete(events).tool_calls_used == 2

    @pytest.mark.asyncio
    async def test_a_capability_call_never_reaches_the_tool_usage_tracker(self):
        host = FakeHost()
        handler, _provider, _store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[
                        call("timers.start", "call-1"),
                        call("query_vault", "call-2", query="keys"),
                    ]
                ),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )
        tracker = RecordingTracker()
        handler._tool_usage_tracker = tracker  # type: ignore[assignment]

        await collect(handler)

        assert [r.tool_name for r in tracker.records] == ["query_vault"]

    @pytest.mark.asyncio
    async def test_a_held_turn_streams_but_calls_the_host_only_once_released(self):
        host = FakeHost()
        handler, provider, store = make_handler(
            [ScriptedPass(tool_calls=[call("timers.start")]), ScriptedPass(chunks=["Done."])],
            host=host,
        )
        scope = handler.open_turn(
            TurnRequest(
                session_id="s1", user_text="set a timer", origin="text", channel="text", held=True
            )
        )
        events: list[StreamEvent] = []

        async def _drain() -> None:
            async for event in handler.stream_turn(scope):
                events.append(event)

        task = asyncio.create_task(_drain())
        for _ in range(20):
            await asyncio.sleep(0)

        assert len(provider.calls) == 1
        assert host.calls == []
        assert scope.tool_calls == []

        scope.dispatch_gate.set()
        await asyncio.wait_for(task, timeout=5)

        assert [c["call"].name for c in host.calls] == ["timers.start"]
        assert complete(events).final_response == "Done."
        assert store.events == []


# --- The round-end rail (R1) --------------------------------------------------

CANCEL_OWNERS = {**OWNERS, "timers.cancel": "alarms"}
HELD_CANCEL = "Should I cancel all timers? Say yes or no."


def held_cancel(tool_call: LLMToolCall) -> Awaitable[ToolCallResult]:
    async def _held() -> ToolCallResult:
        return result(
            record(
                tool="timers.cancel",
                status="pending_confirmation",
                summary="Waiting for confirmation.",
                args_summary="cancel all timers",
                tool_call_id=tool_call.id,
            )
        )

    return _held()


def scripted(*records: ActionRecord) -> Script:
    async def _script(tool_call: LLMToolCall) -> ToolCallResult:
        return result(*records)

    return _script


class TestRoundEndRail:
    """A round that held a call or had one fail ends the turn with the host's template."""

    @pytest.mark.asyncio
    async def test_a_held_cancel_streams_the_question_and_sends_one_request(self):
        host = FakeHost(owners=CANCEL_OWNERS)
        host.scripts["timers.cancel"] = held_cancel
        handler, provider, store = make_handler(
            [
                ScriptedPass(tool_calls=[call("timers.cancel", all=True)]),
                ScriptedPass(chunks=["All your timers are cancelled."]),
            ],
            host=host,
        )

        events = await collect(handler, "cancel all my timers")

        assert len(provider.calls) == 1
        assert "".join(t.text for t in tokens(events)) == HELD_CANCEL
        assert {t.pass_num for t in tokens(events)} == {2}
        assert complete(events).final_response == HELD_CANCEL
        assert history(handler)[-1] == ("assistant", HELD_CANCEL)
        assert [e.system_response for e in store.events] == [HELD_CANCEL]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", ["unavailable", "error", "denied"])
    async def test_a_failed_call_streams_its_failure_sentence_and_sends_one_request(
        self, status: Literal["unavailable", "error", "denied"]
    ):
        failed = record(status=status, summary="Nothing changed.", reason="hub offline")
        host = FakeHost()
        host.scripts["timers.start"] = scripted(failed)
        handler, provider, _store = make_handler(
            [
                ScriptedPass(tool_calls=[call("timers.start", minutes=10)]),
                ScriptedPass(chunks=["Your timer is set."]),
            ],
            host=host,
        )

        events = await collect(handler)

        assert len(provider.calls) == 1
        assert complete(events).final_response == reply_for([failed])
        assert history(handler)[-1] == ("assistant", reply_for([failed]))

    @pytest.mark.asyncio
    async def test_the_template_is_the_hosts_redacted_text(self):
        failed = record(status="error", summary="Nothing changed.", reason=f"bad {SECRET}")
        host = FakeHost()
        host.scripts["timers.start"] = scripted(failed)
        handler, _provider, _store = make_handler(
            [ScriptedPass(tool_calls=[call("timers.start")]), ScriptedPass(chunks=["Done."])],
            host=host,
        )

        events = await collect(handler)

        assert complete(events).final_response == "That didn't work: bad ***."

    @pytest.mark.asyncio
    async def test_text_streamed_before_the_calls_stays(self):
        host = FakeHost(owners=CANCEL_OWNERS)
        host.scripts["timers.cancel"] = held_cancel
        handler, provider, _store = make_handler(
            [
                ScriptedPass(chunks=["One moment."], tool_calls=[call("timers.cancel", all=True)]),
                ScriptedPass(chunks=["Cancelled."]),
            ],
            host=host,
        )

        events = await collect(handler, "cancel all my timers")

        assert len(provider.calls) == 1
        assert [t.pass_num for t in tokens(events)][0] == 1
        assert complete(events).final_response == f"One moment. {HELD_CANCEL}"

    @pytest.mark.asyncio
    async def test_a_round_of_ok_calls_continues_to_the_next_pass(self):
        host = FakeHost()
        handler, provider, _store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[call("timers.start", "call-1"), call("lights.power", "call-2")]
                ),
                ScriptedPass(chunks=["Timer set and lights off."]),
            ],
            host=host,
        )

        events = await collect(handler)

        assert len(provider.calls) == 2
        assert complete(events).final_response == "Timer set and lights off."
        assert [[r.tool_call_id for r in records] for records in host.rounds] == [
            ["call-1", "call-2"]
        ]

    @pytest.mark.asyncio
    async def test_a_repeat_of_the_waiting_call_alone_continues(self):
        repeat = record(
            tool="timers.cancel",
            status="invalid_args",
            summary="Not asked again: this question is already waiting.",
            reason="repeat",
        )
        host = FakeHost(owners=CANCEL_OWNERS)
        host.scripts["timers.cancel"] = scripted(repeat)
        handler, provider, _store = make_handler(
            [
                ScriptedPass(tool_calls=[call("timers.cancel", all=True)]),
                ScriptedPass(chunks=["Cancelling them now."]),
            ],
            host=host,
        )

        events = await collect(handler, "yes")

        assert len(provider.calls) == 2
        assert complete(events).final_response == "Cancelling them now."

    @pytest.mark.asyncio
    async def test_a_hold_in_a_later_round_ends_the_turn_after_that_round(self):
        host = FakeHost(owners=CANCEL_OWNERS)
        host.scripts["timers.cancel"] = held_cancel
        handler, provider, _store = make_handler(
            [
                ScriptedPass(tool_calls=[call("timers.start", "call-1")]),
                ScriptedPass(tool_calls=[call("timers.cancel", "call-2", all=True)]),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )

        events = await collect(handler)

        assert len(provider.calls) == 2
        assert {t.pass_num for t in tokens(events)} == {3}
        assert complete(events).final_response == HELD_CANCEL
        assert [len(records) for records in host.rounds] == [1, 1]

    @pytest.mark.asyncio
    async def test_the_host_sees_the_rounds_records_in_call_order(self):
        slow_done = asyncio.Event()

        async def _slow(tool_call: LLMToolCall) -> ToolCallResult:
            await asyncio.sleep(0.01)
            slow_done.set()
            return result(record(tool_call_id=tool_call.id))

        async def _fast(tool_call: LLMToolCall) -> ToolCallResult:
            assert not slow_done.is_set()
            return result(
                record(tool="lights.power", capability="lights", tool_call_id=tool_call.id)
            )

        host = FakeHost()
        host.scripts["timers.start"] = _slow
        host.scripts["lights.power"] = _fast
        handler, _provider, _store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[
                        call("timers.start", "call-1"),
                        call("query_vault", "call-2", query="keys"),
                        call("lights.power", "call-3"),
                    ]
                ),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )

        await collect(handler)

        assert [[r.tool_call_id for r in records] for records in host.rounds] == [
            ["call-1", "call-3"]
        ]

    @pytest.mark.asyncio
    async def test_a_knowledge_only_round_hands_the_host_no_records(self):
        host = FakeHost()
        handler, provider, _store = make_handler(
            [
                ScriptedPass(tool_calls=[call("query_vault", query="keys")]),
                ScriptedPass(chunks=["On the hook."]),
            ],
            host=host,
        )

        events = await collect(handler, "where are my keys")

        assert len(provider.calls) == 2
        assert host.rounds == [[]]
        assert complete(events).final_response == "On the hook."


# --- Who answered the recorded turn -------------------------------------------


class TestRecordedAnsweredBy:
    """`answered_by`: `"capability"` when every tool call of the turn was a capability call."""

    @pytest.mark.asyncio
    async def test_a_turn_of_capability_calls_only_records_capability(self):
        host = FakeHost()
        handler, _provider, store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[call("timers.start", "call-1"), call("lights.power", "call-2")]
                ),
                ScriptedPass(chunks=["Timer set and lights off."]),
            ],
            host=host,
        )

        await collect(handler)

        assert [e.answered_by for e in store.events] == ["capability"]

    @pytest.mark.asyncio
    async def test_a_find_tools_call_counts_as_a_capability_call(self):
        host = FakeHost()
        handler, _provider, store = make_handler(
            [
                ScriptedPass(tool_calls=[call(FIND_TOOLS, query="music")]),
                ScriptedPass(chunks=["I cannot play music."]),
            ],
            host=host,
        )

        await collect(handler, "play some jazz")

        assert [e.answered_by for e in store.events] == ["capability"]

    @pytest.mark.asyncio
    async def test_a_turn_with_a_knowledge_call_records_model(self):
        host = FakeHost()
        handler, _provider, store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[
                        call("timers.start", "call-1"),
                        call("query_vault", "call-2", query="keys"),
                    ]
                ),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )

        await collect(handler)

        assert [e.answered_by for e in store.events] == ["model"]

    @pytest.mark.asyncio
    async def test_a_turn_with_no_call_records_model(self):
        handler, _provider, store = make_handler(
            [ScriptedPass(chunks=["Hello there."])], host=FakeHost()
        )

        await collect(handler, "hi")

        assert [e.answered_by for e in store.events] == ["model"]

    @pytest.mark.asyncio
    async def test_the_error_turn_records_model(self):
        host = FakeHost()

        async def _fail(tool_call: LLMToolCall) -> ToolCallResult:
            raise RuntimeError("hook failed")

        host.scripts["timers.start"] = _fail
        handler, _provider, store = make_handler(
            [ScriptedPass(tool_calls=[call("timers.start")])], host=host
        )

        await collect(handler)

        assert [e.system_response for e in store.events] == ["I encountered an error: hook failed"]
        assert [e.answered_by for e in store.events] == ["model"]

    def test_a_direct_call_without_the_keyword_records_model(self):
        handler, _provider, store = make_handler()

        event_id, _recorded_at = handler._record_turn_event(
            session_id="s1", user_message="hello", assistant_message="hi"
        )

        assert event_id == "evt-1"
        assert [e.answered_by for e in store.events] == ["model"]


class RecordingTurnRecord:
    """A debug `TurnRecord` stand-in that keeps the pass numbers it is given."""

    def __init__(self) -> None:
        self.passes: list[int] = []
        self.retrievals = 0
        self.flushed = 0

    def record_retrieval(self, retrieval_result: Any) -> None:
        self.retrievals += 1

    def record_llm_response(self, response: Any, *, pass_num: int, timing_ms: float) -> None:
        self.passes.append(pass_num)

    def flush_turn(self) -> None:
        self.flushed += 1


class RecordingDebugLogger:
    """A `DebugJSONLLogger` stand-in: one `RecordingTurnRecord` per `begin_turn`."""

    def __init__(self) -> None:
        self.turns: list[RecordingTurnRecord] = []

    def begin_turn(self, **_kwargs: Any) -> RecordingTurnRecord:
        turn = RecordingTurnRecord()
        self.turns.append(turn)
        return turn

    def record_llm_request_dump(self, **_kwargs: Any) -> None:
        pass


async def capability_only_turn(
    *, dispatcher: CountingDispatcher | None = None
) -> tuple[ConversationHandler, FakeStreamingLLMProvider, FakeEventStore, RecordingDebugLogger]:
    """One turn of three passes whose two tool calls are both capability calls."""
    handler, provider, store = make_handler(
        [
            ScriptedPass(tool_calls=[call("timers.start", "call-1", minutes=10)]),
            ScriptedPass(tool_calls=[call("lights.power", "call-2", on=False)]),
            ScriptedPass(chunks=["Timer set and lights off."]),
        ],
        host=FakeHost(),
        dispatcher=dispatcher,
    )
    debug = RecordingDebugLogger()
    handler._debug_logger = debug  # type: ignore[assignment]
    await collect(handler)
    return handler, provider, store, debug


class TestCapabilityOnlyRecord:
    """A capability-only turn is recorded in full, as any other turn is; only its mark differs."""

    @pytest.mark.asyncio
    async def test_the_row_keeps_its_context_window_retrieval_and_tool_calls(self):
        _handler, provider, store, _debug = await capability_only_turn()

        [event] = store.events
        assert event.answered_by == "capability"
        assert len(provider.calls) == 3
        assert event.context_window == provider.calls[2].messages
        assert event.retrieval_context is not None
        assert [(entry["name"], entry["kind"]) for entry in event.tool_calls] == [
            ("timers.start", "capability"),
            ("lights.power", "capability"),
        ]

    @pytest.mark.asyncio
    async def test_the_history_message_keeps_its_tool_calls_and_results(self):
        handler, _provider, store, _debug = await capability_only_turn()

        message = handler.sessions["s1"].messages[-1]
        assert (message.role, message.content) == ("assistant", "Timer set and lights off.")
        assert message.tool_calls == store.events[0].tool_calls
        assert message.tool_results is not None
        assert len(message.tool_results) == 2

    @pytest.mark.asyncio
    async def test_the_debug_record_covers_every_pass(self):
        _handler, _provider, _store, debug = await capability_only_turn()

        [turn] = debug.turns
        assert turn.passes == [1, 2, 3]
        assert turn.flushed == 1

    @pytest.mark.asyncio
    async def test_the_dispatcher_is_woken_for_it(self):
        dispatcher = CountingDispatcher()

        handler, _provider, store, _debug = await capability_only_turn(dispatcher=dispatcher)

        assert [e.answered_by for e in store.events] == ["capability"]
        assert dispatcher.wakes == 1
        assert handler._extraction_tasks == {}


# --- What each recorded tool call carries -------------------------------------


def action(
    tool: str = "timers.start",
    capability: str = "alarms",
    status: str = "ok",
    args: str = "minutes=10",
) -> dict[str, str]:
    """One `actions` item of a capability entry, as the turn row records it."""
    return {"tool": tool, "capability": capability, "status": status, "args": args}


VAULT_ENTRY = {"name": "query_vault", "args": {"query": "keys"}, "kind": "knowledge"}


async def row_entries(host: FakeHost, *calls: LLMToolCall) -> list[dict[str, Any]]:
    """Run one turn of `calls` plus a knowledge call and return the row's `tool_calls`.

    The knowledge call gives every test the knowledge entry's shape beside the capability
    entries. History keeps the same entries.
    """
    handler, _provider, store = make_handler(
        [
            ScriptedPass(tool_calls=[*calls, call("query_vault", "call-9", query="keys")]),
            ScriptedPass(chunks=["Done."]),
        ],
        host=host,
    )
    await collect(handler)
    [event] = store.events
    assert handler.sessions["s1"].messages[-1].tool_calls == event.tool_calls
    return event.tool_calls


class TestRecordedToolCalls:
    """Each `tool_calls` entry carries `kind`; a capability entry carries its `actions`."""

    @pytest.mark.asyncio
    async def test_a_capability_entry_carries_one_action_per_record(self):
        entries = await row_entries(FakeHost(), call("timers.start", "call-1", minutes=10))

        assert entries == [
            {
                "name": "timers.start",
                "args": {"minutes": 10},
                "kind": "capability",
                "actions": [action()],
            },
            VAULT_ENTRY,
        ]

    @pytest.mark.asyncio
    async def test_an_action_keeps_the_records_status_and_redacted_args(self):
        host = FakeHost()

        async def _refused(tool_call: LLMToolCall) -> ToolCallResult:
            return result(record(status="invalid_args", args_summary=f'{{"key": "{SECRET}"}}'))

        host.scripts["timers.start"] = _refused

        entries = await row_entries(host, call("timers.start", "call-1"))

        assert entries[0]["actions"] == [action(status="invalid_args", args='{"key": "***"}')]

    @pytest.mark.asyncio
    async def test_a_use_tool_entry_carries_its_inner_tools_records(self):
        entries = await row_entries(FakeHost(), call(USE_TOOL, "call-1", tool="alarms.set"))

        assert entries[0]["kind"] == "capability"
        assert entries[0]["actions"] == [action(tool="alarms.set")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("approve", [True, False])
    async def test_a_confirmation_entry_carries_what_its_yes_ran(self, approve: bool):
        host = FakeHost()
        ran = record(tool="lights.power", capability="lights", args_summary="bedroom off")

        async def _decide(tool_call: LLMToolCall) -> ToolCallResult:
            return result(ran) if tool_call.arguments["approve"] else result()

        host.scripts["confirmation.decide"] = _decide

        entries = await row_entries(host, call("confirmation.decide", "call-1", approve=approve))

        expected = [action(tool="lights.power", capability="lights", args="bedroom off")]
        assert entries[0]["actions"] == (expected if approve else [])

    @pytest.mark.asyncio
    async def test_a_find_tools_entry_carries_no_action(self):
        entries = await row_entries(FakeHost(), call(FIND_TOOLS, "call-1", query="music"))

        assert entries[0] == {
            "name": FIND_TOOLS,
            "args": {"query": "music"},
            "kind": "capability",
            "actions": [],
        }


# --- The switch_form description ----------------------------------------------


def test_switch_form_is_described_as_a_screen_change_the_user_asks_for():
    (switch_form,) = (
        s["function"]
        for s in KNOWLEDGE_TOOL_SCHEMAS
        if s["function"]["name"] == "frontend.switch_form"
    )
    assert switch_form["description"] == (
        "Change what the screen shows, when the user asks for it: 'graph' for knowledge"
        " graph results, 'cloud' for ambient or casual conversation, 'ring' for the"
        " default focused conversation view. Never use it to announce or confirm an"
        " action. Give a one-sentence reason for the switch."
    )


# --- Error backstop -----------------------------------------------------------


class TestErrorBackstop:
    @pytest.mark.asyncio
    async def test_a_host_call_error_gives_a_redacted_error_turn(self):
        host = FakeHost()
        orphan = {"type": "tool_call_started", "tool_call_id": "orphan", "name": "x"}
        handler, _provider, _store = make_handler(
            [ScriptedPass(tool_calls=[call("timers.start")])], host=host
        )
        scopes = capture_scopes(handler)

        async def _fail(tool_call: LLMToolCall) -> ToolCallResult:
            scopes[0].emit(orphan)
            raise RuntimeError(f"hook failed with {SECRET}")

        host.scripts["timers.start"] = _fail

        events = await collect(handler, "stop")

        expected = "I encountered an error: hook failed with ***"
        assert [t.text for t in tokens(events)] == [expected]
        assert payloads(events) == [orphan]
        assert complete(events).final_response == expected
        assert history(handler) == [("user", "stop"), ("assistant", expected)]

    @pytest.mark.asyncio
    async def test_provider_error_text_is_redacted_with_a_host(self):
        from backend.errors import LLMConnectionError

        handler, _provider, _store = make_handler(
            [ScriptedPass(error=LLMConnectionError(f"bad key {SECRET}"))], host=FakeHost()
        )

        events = await collect(handler, "hi")

        assert complete(events).final_response == "I encountered an error: bad key ***"

    @pytest.mark.asyncio
    async def test_the_end_of_turn_drain_still_reaches_the_client(self):
        drained = {"type": "alarm_state", "alarms": []}
        host = FakeHost(drain_script=[[drained]])
        handler, _provider, _store = make_handler([ScriptedPass(chunks=["Hi."])], host=host)

        events = await collect(handler, "hi")

        assert payloads(events) == [drained]

    @pytest.mark.asyncio
    async def test_build_messages_error_gives_the_recorded_error_turn(self, monkeypatch):
        handler, provider, store = make_handler()

        def _raise(*_args: Any, **_kwargs: Any) -> list[dict[str, str]]:
            raise RuntimeError(f"prompt assembly failed near {SECRET}")

        monkeypatch.setattr(handler, "_build_messages", _raise)

        events = await collect(handler, "hi")

        expected = f"I encountered an error: prompt assembly failed near {SECRET}"
        assert [t.text for t in tokens(events)] == [expected]
        assert history(handler) == [("user", "hi"), ("assistant", expected)]
        assert [e.system_response for e in store.events] == [expected]
        assert provider.calls == []


# --- decide_proposal ----------------------------------------------------------


def _decision(reply: str = "Bedroom lights off.") -> DecisionResult:
    approved = record(
        tool="lights.power", capability="lights", summary=reply, tool_call_id="call-p"
    )
    resolved = {"type": "action_resolved", "proposal_id": "p1", "resolution": "approved"}
    return DecisionResult(handled=True, records=(approved,), reply=reply, events=(resolved,))


class TestDecideProposal:
    @pytest.mark.asyncio
    async def test_returns_the_tool_events_and_the_resolution_payloads(self):
        host = FakeHost(decide_result=_decision())
        handler, _provider, _store = make_handler(host=host)

        sent = await handler.decide_proposal("s1", "p1", "approve")

        assert host.decide_calls == [("s1", "p1", "approve")]
        assert [p["type"] for p in sent] == [
            "tool_call_started",
            "tool_call_completed",
            "action_resolved",
        ]
        assert sent[1]["capability"] == "lights"

    @pytest.mark.asyncio
    async def test_decision_lands_in_history_before_the_next_user_message(self):
        host = FakeHost(decide_result=_decision())
        handler, provider, _store = make_handler(
            [ScriptedPass(chunks=["Should I turn them off?"]), ScriptedPass(chunks=["Sure."])],
            host=host,
        )
        await collect(handler, "turn off the bedroom lights")

        await handler.decide_proposal("s1", "p1", "approve")
        await collect(handler, "thanks")

        assert history(handler) == [
            ("user", "turn off the bedroom lights"),
            ("assistant", "Should I turn them off?"),
            ("user", wrap_context("Approved on screen.")),
            ("assistant", "Bedroom lights off."),
            ("user", "thanks"),
            ("assistant", "Sure."),
        ]
        sent = [(m["role"], m["content"]) for m in provider.calls[1].messages][-3:]
        assert sent[:2] == [
            ("user", wrap_context("Approved on screen.")),
            ("assistant", "Bedroom lights off."),
        ]
        # The words go unchanged after a tag that holds only the date line.
        role, content = sent[2]
        assert role == "user"
        tag, separator, words = content.rpartition("\n\n")
        assert (separator, words) == ("\n\n", "thanks")
        assert tag.startswith(f"{CONTEXT_OPEN}\n")
        assert tag.endswith(f"\n{CONTEXT_CLOSE}")
        assert re.fullmatch(
            r"Today is [A-Z][a-z]+day, \d{1,2} [A-Z][a-z]+ \d{4}\.",
            tag[len(CONTEXT_OPEN) + 1 : -len(CONTEXT_CLOSE) - 1],
        )

    @pytest.mark.asyncio
    async def test_unresolved_decision_sends_nothing_and_queues_nothing(self):
        unresolved = DecisionResult(
            handled=False, records=(), reply="Nothing is waiting.", events=()
        )
        host = FakeHost(decide_result=unresolved)
        handler, _provider, _store = make_handler([ScriptedPass(chunks=["Hi."])], host=host)

        sent = await handler.decide_proposal("s1", "gone", "reject")
        await collect(handler, "hello")

        assert sent == []
        assert history(handler) == [("user", "hello"), ("assistant", "Hi.")]
