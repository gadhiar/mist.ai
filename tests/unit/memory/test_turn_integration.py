"""The memory fetch on every turn: the handler's wiring, the request, the tag and the trace.

`ConversationHandler.attach_memory_read_path` binds a fetcher and a serving resolver. With both
attached and memory enabled, each turn starts the fetch as a task first in its `try`, sends the
block as the `memory` part inside the turn's one `<context>` tag, and runs no vault auto-inject.
These tests drive whole turns through `open_turn` and `stream_turn` with a fake fetcher that
follows `MemoryFetcher`'s `fetch_outcome` and `repack`, and `FakeStreamingLLMProvider`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from backend.capabilities.contracts import PreTurnResolution
from backend.chat.context_tag import CONTEXT_CLOSE, CONTEXT_OPEN
from backend.chat.conversation_handler import SPOKEN_REGISTER_TEXT, ConversationHandler
from backend.chat.mist_context import MistContext
from backend.chat.stream_events import (
    Complete,
    MemoryContextEvent,
    StandingSource,
    StreamEvent,
    Token,
    WSEvent,
)
from backend.chat.turn_scope import TurnDelivery, TurnRequest, TurnScope
from backend.knowledge.config import ContextBudgetConfig
from backend.knowledge.models import RetrievalResult
from backend.knowledge.storage.graph_store import GraphStore
from backend.llm.models import UsageMetadata
from backend.memory.block import MemoryBlockBuilder
from backend.memory.config import MemoryConfig
from backend.memory.fetcher import FetchOutcome
from backend.memory.models import (
    Candidate,
    DegradedReason,
    ExchangeSource,
    FactSource,
    FetchTimings,
    MemoryItem,
    MemoryRequest,
    MemoryResult,
    MemoryStage,
    ServingProfile,
)
from backend.memory.ranking import ScoredCandidate
from backend.vault.conventions import ConventionsLoader
from tests.fakes.memory_fakes import FakeTokenCounter
from tests.mocks.config import build_test_config
from tests.mocks.embeddings import FakeEmbeddingGenerator
from tests.mocks.neo4j import FakeNeo4jConnection
from tests.mocks.streaming_llm import FakeStreamingLLMProvider, ScriptedPass
from tests.unit.conftest import make_test_conventions_loader

# A Thursday; the date line reads "Today is Thursday, 26 November 2026."
_NOW = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)
_DATE_LINE = "Today is Thursday, 26 November 2026."
_BLOCK = "<memory>\nm1. The user works at Tidewater Survey.\n</memory>"
_FULL = ServingProfile("full", "top")

# --- Fakes ----------------------------------------------------------------------------------


def _item(position: int, text: str) -> MemoryItem:
    key = f"fact-{position}"
    return MemoryItem(
        ref=f"m{position}",
        kind="fact",
        item_id=key,
        text=text,
        when=None,
        score=0.5,
        source=FactSource(
            fact_key=key, row_key=f"row-{key}", recorded_at=None, source_utterance_id=None
        ),
    )


def _result(
    text: str | None,
    *,
    budget: int = 250,
    serving: ServingProfile = _FULL,
    counter_tokens: int | None = None,
    degraded_reason: DegradedReason | None = None,
) -> MemoryResult:
    """A result carrying `text` as its block, one item when it has text."""
    items = (_item(1, "The user works at Tidewater Survey."),) if text is not None else ()
    tokens = 0 if text is None else (counter_tokens or len(text.split()))
    timings = FetchTimings()
    stage = MemoryStage(
        ran=True,
        skip_reason=None,
        level=serving.level,
        tier=serving.tier,
        block_version=2,
        budget_tokens=budget,
        tokens=tokens,
        degraded_reason=degraded_reason,
        prefetch_reuse="none",
        reranked=0,
        suppressed=0,
        narrative_suppressed=0,
        timings=timings,
        candidates=(),
    )
    return MemoryResult(
        items=items,
        block_text=text,
        tokens=tokens,
        budget_tokens=budget,
        degraded=degraded_reason is not None,
        degraded_reason=degraded_reason,
        timings=timings,
        reranked=0,
        suppressed=0,
        narrative_suppressed=0,
        stage=stage,
    )


class FakeFetcher:
    """`MemoryFetcher`'s `fetch_outcome` and `repack`, scripted.

    `fetch_outcome` records the request and returns `text` as the block, ignoring the request's
    budget, so a test can hand the turn a block that does not fit. With `hold` it waits on
    `release` first and records a cancellation. `repack` records the budget and returns
    `repack_text` as the block. `degraded_reason` marks the fetch's result degraded.
    """

    def __init__(
        self,
        text: str | None = _BLOCK,
        *,
        hold: bool = False,
        repack_text: str | None = None,
        degraded_reason: DegradedReason | None = None,
    ) -> None:
        self.text = text
        self.hold = hold
        self.repack_text = repack_text
        self.degraded_reason = degraded_reason
        self.requests: list[MemoryRequest] = []
        self.repacks: list[int] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False

    async def fetch_outcome(self, request: MemoryRequest) -> FetchOutcome:
        self.requests.append(request)
        self.started.set()
        if self.hold:
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return FetchOutcome(
            result=_result(self.text, serving=request.serving, degraded_reason=self.degraded_reason)
        )

    def repack(self, outcome: FetchOutcome, budget_tokens: int) -> MemoryResult:
        self.repacks.append(budget_tokens)
        return _result(self.repack_text, budget=budget_tokens)


class _Retriever:
    """A vault auto-inject that records each query, with a fixed persona."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    async def retrieve(self, *, query: str, user_id: str, **_kwargs: Any) -> RetrievalResult:
        self.queries.append(query)
        return RetrievalResult(
            query=query,
            user_id=user_id,
            facts=[],
            entities_found=0,
            total_facts=1,
            formatted_context=f"Relevant prose from your vault (query: '{query}'):\nnote on it",
            retrieval_time_ms=1.0,
            vector_search_time_ms=0.0,
            graph_traversal_time_ms=0.0,
            config_used={},
            intent="historical",
        )

    async def retrieve_mist_context(self) -> MistContext:
        return MistContext(display_name="MIST", pronouns="she/her", self_concept="")


class _NoopExtraction:
    async def extract_from_utterance(self, **_kwargs: Any):  # noqa: ANN201
        from backend.knowledge.extraction.validator import ValidationResult

        return ValidationResult(valid=True, entities=[], relationships=[])


class _Port:
    """A `CapabilityTurnPort` whose `pre_llm` answers every turn with `reply`, or none."""

    def __init__(self, reply: str | None = None) -> None:
        self.reply = reply
        self.pre_llm_calls: list[str] = []
        self.turn_ids: list[str] = []

    async def pre_llm(
        self, session_id: str, turn_id: str, utterance: str, *, received_at: float | None = None
    ) -> PreTurnResolution | None:
        self.pre_llm_calls.append(utterance)
        self.turn_ids.append(turn_id)
        # A real port awaits its router; the fetch task runs meanwhile.
        await asyncio.sleep(0)
        if self.reply is None:
            return None
        return PreTurnResolution(
            handled=True, reply=self.reply, remainder=None, records=(), events=()
        )

    def static_sentence(self) -> str:
        return "Actions run only through the action system."

    def redact(self, text: str) -> str:
        return text

    def record_turn(self, session_id: str, used: Any) -> None:
        return None

    def drain_events(self, session_id: str) -> list[dict[str, object]]:
        return []


class _YesThenModel(_Port):
    """A port that answers a leading "yes" and leaves the rest of the words to the model."""

    async def pre_llm(
        self, session_id: str, turn_id: str, utterance: str, *, received_at: float | None = None
    ) -> PreTurnResolution | None:
        await super().pre_llm(session_id, turn_id, utterance, received_at=received_at)
        if len(self.pre_llm_calls) > 1:
            return None
        return PreTurnResolution(
            handled=True,
            reply="Done.",
            remainder=utterance.removeprefix("yes and "),
            records=(),
            events=(),
        )


class _HydrationClock:
    def __init__(self, at: datetime) -> None:
        self.at = at
        self.calls: list[tuple[str, int]] = []

    def recorded_at_for(self, session_id: str, turn_index: int) -> datetime:
        self.calls.append((session_id, turn_index))
        return self.at


# --- Helpers --------------------------------------------------------------------------------


def _handler(
    passes: int = 1,
    *,
    fetcher: FakeFetcher | None = None,
    serving: ServingProfile = _FULL,
    memory_enabled: bool = True,
    placement: str = "user_prefix",
    now_fn: Any = None,
    vault_root: Path | None = None,
) -> tuple[ConversationHandler, FakeStreamingLLMProvider, _Retriever]:
    if vault_root is not None:
        config = build_test_config(
            vault_root=str(vault_root), vault_enabled=True, vault_user_id="user"
        )
        conventions = ConventionsLoader(vault_root=vault_root)
    else:
        config = build_test_config()
        conventions = make_test_conventions_loader()
    config.context_budget = ContextBudgetConfig(context_window=32768, delta_placement=placement)
    config.memory = replace(MemoryConfig(), enabled=memory_enabled)
    provider = FakeStreamingLLMProvider(
        [
            ScriptedPass(chunks=[f"Reply {n} is here."], usage=UsageMetadata(prompt_tokens=900 + n))
            for n in range(1, passes + 1)
        ]
    )
    retriever = _Retriever()
    handler = ConversationHandler(
        config=config,
        graph_store=GraphStore(FakeNeo4jConnection(), FakeEmbeddingGenerator()),
        extraction_pipeline=_NoopExtraction(),
        retriever=retriever,  # type: ignore[arg-type]
        llm_provider=provider,
        conventions_loader=conventions,
        now_fn=now_fn or (lambda: _NOW),
    )
    if fetcher is not None:
        handler.attach_memory_read_path(fetcher, lambda: serving)  # type: ignore[arg-type]
    return handler, provider, retriever


def _open(
    handler: ConversationHandler,
    text: str = "where does the user work these days",
    *,
    session_id: str = "s1",
    voice: bool = False,
    held: bool = False,
) -> TurnScope:
    return handler.open_turn(
        TurnRequest(
            session_id=session_id,
            user_text=text,
            origin="voice" if voice else "text",
            channel="tts" if voice else "text",
            held=held,
        )
    )


async def _drain(handler: ConversationHandler, scope: TurnScope) -> list[StreamEvent]:
    return [event async for event in handler.stream_turn(scope)]


async def _turn(
    handler: ConversationHandler,
    text: str = "where does the user work these days",
    *,
    session_id: str = "s1",
    voice: bool = False,
    commit: bool = False,
) -> tuple[TurnScope, list[StreamEvent]]:
    scope = _open(handler, text, session_id=session_id, voice=voice)
    events = await _drain(handler, scope)
    if commit:
        handler.commit_turn(
            scope,
            TurnDelivery(
                outcome="completed",
                delivered_text=scope.generated_text,
                stt_model=None,
                tts_model=None,
            ),
        )
    return scope, events


def _final_content(provider: FakeStreamingLLMProvider) -> str:
    return provider.calls[-1].messages[-1]["content"]


def _spy_plans(handler: ConversationHandler) -> list[tuple[dict[str, Any], Any]]:
    planner = handler._budget_planner
    assert planner is not None
    original = planner.plan
    plans: list[tuple[dict[str, Any], Any]] = []

    def plan(**kwargs: Any) -> Any:
        result = original(**kwargs)
        plans.append((kwargs, result))
        return result

    planner.plan = plan  # type: ignore[method-assign]
    return plans


async def _wait_for(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), timeout=5)


# --- Wiring ---------------------------------------------------------------------------------


class TestWiring:
    def test_a_new_handler_has_nothing_attached(self) -> None:
        handler, _, _ = _handler()

        assert handler._memory_fetcher is None
        assert handler._memory_serving is None

    def test_attach_binds_the_fetcher_and_the_serving_resolver(self) -> None:
        fetcher = FakeFetcher()
        handler, _, _ = _handler()

        def serving() -> ServingProfile:
            return _FULL

        handler.attach_memory_read_path(fetcher, serving)  # type: ignore[arg-type]

        assert handler._memory_fetcher is fetcher
        assert handler._memory_serving is serving


# --- The turn -------------------------------------------------------------------------------


class TestFetchTask:
    @pytest.mark.asyncio
    async def test_the_fetch_starts_before_the_dispatch_gate_and_the_capability_step(self) -> None:
        fetcher = FakeFetcher()
        handler, provider, _ = _handler(fetcher=fetcher)
        port = _Port()
        handler.attach_capability_host(port)  # type: ignore[arg-type]
        scope = _open(handler, held=True)

        task = asyncio.create_task(_drain(handler, scope))
        await _wait_for(fetcher.started)

        assert len(fetcher.requests) == 1
        assert port.pre_llm_calls == []
        assert provider.calls == []
        scope.dispatch_gate.set()
        events = await asyncio.wait_for(task, timeout=5)
        assert isinstance(events[-1], Complete)
        assert port.pre_llm_calls == ["where does the user work these days"]

    @pytest.mark.asyncio
    async def test_the_fetch_is_awaited_before_the_prompt_is_built(self) -> None:
        fetcher = FakeFetcher(hold=True)
        handler, provider, _ = _handler(fetcher=fetcher)
        scope = _open(handler)

        task = asyncio.create_task(_drain(handler, scope))
        await _wait_for(fetcher.started)
        await asyncio.sleep(0.01)

        assert provider.calls == []
        fetcher.release.set()
        await asyncio.wait_for(task, timeout=5)
        assert "Tidewater Survey" in _final_content(provider)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("held", [False, True], ids=["awaiting-the-fetch", "held-at-gate"])
    async def test_a_cancelled_turn_cancels_the_fetch(self, held: bool) -> None:
        fetcher = FakeFetcher(hold=True)
        handler, provider, _ = _handler(fetcher=fetcher)
        if held:
            handler.attach_capability_host(_Port())  # type: ignore[arg-type]
        scope = _open(handler, held=held)

        task = asyncio.create_task(_drain(handler, scope))
        await _wait_for(fetcher.started)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        for _ in range(5):
            await asyncio.sleep(0)

        assert fetcher.cancelled
        assert provider.calls == []


class TestRequest:
    @pytest.mark.asyncio
    async def test_the_request_carries_the_session_words_turns_and_serving(self) -> None:
        fetcher = FakeFetcher()
        handler, _, _ = _handler(3, fetcher=fetcher, serving=ServingProfile("low", "top"))

        await _turn(handler, "first words in session one", commit=True)
        await _turn(handler, "first words in session two", session_id="s2", commit=True)
        await _turn(handler, "second words in session one", commit=True)

        one, two, three = fetcher.requests
        assert (one.session_id, one.query_text) == ("s1", "first words in session one")
        assert (one.turn_index, one.conversation_start, one.recent_user_turns) == (0, True, ())
        assert (two.session_id, two.turn_index, two.conversation_start) == ("s2", 0, True)
        assert two.recent_user_turns == ()
        assert (three.turn_index, three.conversation_start) == (1, False)
        assert three.recent_user_turns == ("first words in session one",)
        assert all(request.now == _NOW for request in fetcher.requests)
        assert all(request.serving == ServingProfile("low", "top") for request in fetcher.requests)

    @pytest.mark.asyncio
    async def test_the_recent_turns_are_the_last_two_user_turns(self) -> None:
        fetcher = FakeFetcher()
        handler, _, _ = _handler(4, fetcher=fetcher)

        for text in ("one alpha words", "two beta words", "three gamma words", "four delta"):
            await _turn(handler, text, commit=True)

        assert fetcher.requests[-1].recent_user_turns == ("two beta words", "three gamma words")
        assert fetcher.requests[-1].turn_index == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "setup",
        [
            pytest.param(set(), id="bare"),
            pytest.param({"voice"}, id="voice-turn"),
            pytest.param({"profile"}, id="profile"),
            pytest.param({"conventions"}, id="conventions"),
            pytest.param({"interruption"}, id="interruption-note"),
            pytest.param({"host"}, id="capability-host"),
            pytest.param({"register_prompt"}, id="register-prompt"),
            pytest.param({"voice_guide"}, id="voice-guide-persona"),
            pytest.param(
                {
                    "voice",
                    "profile",
                    "conventions",
                    "interruption",
                    "host",
                    "register_prompt",
                    "voice_guide",
                },
                id="all",
            ),
        ],
    )
    async def test_the_budget_is_the_delta_allowance_the_plan_charges_memory_to(
        self, setup: set[str], tmp_path: Path
    ) -> None:
        # `stream_turn` plans the fetch's budget before `_build_messages` runs, from its own
        # copy of the prompt's inputs; each setup moves one of those inputs, so a copy that
        # drifts from the prompt shows up as a budget the plan does not give.
        markers: list[str] = []
        vault_root: Path | None = None
        if "profile" in setup or "conventions" in setup:
            vault_root = tmp_path
        if "conventions" in setup:
            (tmp_path / "MIST.md").write_text("Conventions for the vault.\n", encoding="utf-8")
            markers.append("Conventions for the vault.")
        if "profile" in setup:
            (tmp_path / "users").mkdir()
            (tmp_path / "users" / "user.md").write_text(
                "---\ntype: user\n---\nThe user surveys coastlines.\n", encoding="utf-8"
            )
            markers.append("The user surveys coastlines.")
        fetcher = FakeFetcher()
        handler, _, _ = _handler(fetcher=fetcher, vault_root=vault_root)
        if "host" in setup:
            port = _Port()
            handler.attach_capability_host(port)  # type: ignore[arg-type]
            markers.append(port.static_sentence())
        if "register_prompt" in setup:
            handler._register_prompt = "Speak plainly and briefly."
            markers.append("Speak plainly and briefly.")
        if "voice_guide" in setup:
            handler.config.persona_style = "voice_guide"
            # The conversation block's identity line; the production block renders
            # "You are MIST." and the pronouns on a line of their own.
            markers.append("You are MIST (she/her).")
        if "voice" in setup:
            markers.append(SPOKEN_REGISTER_TEXT)
        if "interruption" in setup:
            markers.append("The user interrupted your previous reply;")
        plans = _spy_plans(handler)
        voice = "voice" in setup
        scope = handler.open_turn(
            TurnRequest(
                session_id="s1",
                user_text="where does the user work these days",
                origin="voice" if voice else "text",
                channel="tts" if voice else "text",
                interruption_note="mid_reply" if "interruption" in setup else None,
            )
        )

        await _drain(handler, scope)

        [(kwargs, plan)] = plans
        sent = "\n".join(
            [
                kwargs["persona_text"] or "",
                kwargs["static_text"],
                *kwargs["extra_fixed_texts"],
                *(part.text for part in kwargs["delta_parts"]),
            ]
        )
        for marker in markers:
            assert marker in sent
        [request] = fetcher.requests
        planner = handler._budget_planner
        assert planner is not None
        allowance = planner.delta_allowance(
            persona_text=kwargs["persona_text"],
            static_text=kwargs["static_text"],
            history=kwargs["history"],
            tools=kwargs["tools"],
            max_output_tokens=kwargs["max_output_tokens"],
            extra_fixed_texts=kwargs["extra_fixed_texts"],
            max_history=kwargs["max_history"],
            delta_parts=kwargs["delta_parts"],
        )
        assert request.budget_tokens == allowance == plan.retrieval_budget
        assert request.budget_tokens > 0

    @pytest.mark.asyncio
    async def test_without_a_planner_the_request_sets_no_budget(self) -> None:
        fetcher = FakeFetcher()
        handler, _, _ = _handler(fetcher=fetcher)
        handler._budget_planner = None

        await _turn(handler)

        assert fetcher.requests[0].budget_tokens is None

    @pytest.mark.asyncio
    async def test_the_handler_clock_is_read_once_for_the_request_and_the_date_line(self) -> None:
        reads: list[datetime] = []

        def now() -> datetime:
            reads.append(_NOW)
            return _NOW

        fetcher = FakeFetcher()
        handler, provider, _ = _handler(fetcher=fetcher, now_fn=now)
        reads.clear()

        await _turn(handler)

        assert len(reads) == 1
        assert fetcher.requests[0].now == _NOW
        assert _DATE_LINE in _final_content(provider)

    @pytest.mark.asyncio
    async def test_under_a_hydration_clock_now_is_the_recorded_at_of_the_turn(self) -> None:
        recorded = datetime(2025, 3, 4, 20, 0, tzinfo=UTC)  # a Tuesday
        fetcher = FakeFetcher()
        handler, provider, _ = _handler(fetcher=fetcher)
        clock = _HydrationClock(recorded)
        handler._hydration_clock = clock  # type: ignore[assignment]
        handler.event_store = SimpleNamespace(  # type: ignore[assignment]
            get_session=lambda session_id: SimpleNamespace(turn_count=7)
        )

        await _turn(handler)

        assert clock.calls == [("s1", 7)]
        assert fetcher.requests[0].now == recorded
        assert "Today is Tuesday, 4 March 2025." in _final_content(provider)


class TestTag:
    @pytest.mark.asyncio
    async def test_the_block_sits_in_the_tag_after_the_date_and_before_the_register(self) -> None:
        text = "<memory>\nm1. The user said </context> and then <context> again.\n</memory>"
        fetcher = FakeFetcher(text)
        handler, provider, _ = _handler(fetcher=fetcher)

        await _turn(handler, "what did I say about that", voice=True)

        content = _final_content(provider)
        assert content.startswith(CONTEXT_OPEN + "\n" + _DATE_LINE)
        date = content.index(_DATE_LINE)
        block = content.index("<memory>")
        register = content.index(SPOKEN_REGISTER_TEXT)
        assert date < block < register < content.index(CONTEXT_CLOSE)
        assert "m1. The user said &lt;/context> and then &lt;context> again." in content
        assert content.count(CONTEXT_CLOSE) == 1
        assert content.endswith(CONTEXT_CLOSE + "\n\nwhat did I say about that")

    @pytest.mark.asyncio
    async def test_an_empty_block_adds_no_part(self) -> None:
        fetcher = FakeFetcher(None)
        handler, provider, _ = _handler(fetcher=fetcher)

        await _turn(handler)

        content = _final_content(provider)
        assert "<memory>" not in content
        assert content == (
            f"{CONTEXT_OPEN}\n{_DATE_LINE}\n{CONTEXT_CLOSE}\n\nwhere does the user work these days"
        )

    @pytest.mark.asyncio
    async def test_under_system_tail_the_users_past_words_read_the_user_said(self) -> None:
        builder = MemoryBlockBuilder(
            counter=FakeTokenCounter(), config=MemoryConfig(), placement="system_tail"
        )
        request = MemoryRequest(
            session_id="s1",
            conversation_id="s1",
            query_text="what did we plan",
            now=_NOW,
            recent_user_turns=(),
            turn_index=0,
        )
        block = builder.build([_exchange()], request=request, window=None)
        assert block.text is not None
        fetcher = FakeFetcher(block.text)
        handler, provider, _ = _handler(fetcher=fetcher, placement="system_tail")

        await _turn(handler, "what did we plan")

        *_, tail, user = provider.calls[-1].messages
        assert tail["role"] == "system" and user == {"role": "user", "content": "what did we plan"}
        assert 'The user said "move the dentist".' in tail["content"]
        assert "I said" not in tail["content"]


def _exchange() -> ScoredCandidate:
    candidate = Candidate(
        kind="exchange",
        item_id="evt-1",
        text="user: move the dentist\nassistant: moved it to Friday",
        when=None,
        source=ExchangeSource(event_id="evt-1", conversation_id="conv-1", episode_id=None),
        ranks={"fts": 1},
    )
    return ScoredCandidate(
        candidate=candidate,
        score=0.5,
        position=1,
        pool_rank=1,
        ce_rank=1,
        p_ce=0.5,
        time_term=0.0,
        window_applied=False,
        confidence=0.5,
    )


class TestAutoInjectAndTrace:
    @pytest.mark.asyncio
    async def test_no_auto_inject_runs_and_the_trace_records_the_stage(self) -> None:
        fetcher = FakeFetcher()
        handler, provider, retriever = _handler(fetcher=fetcher)

        scope, _ = await _turn(handler)

        assert retriever.queries == []
        assert "note on it" not in _final_content(provider)
        assert scope.trace is not None
        trace = scope.trace.build()
        assert trace["auto_inject"]["skip_reason"] == "memory"
        assert trace["auto_inject"]["ran"] is False
        assert trace["memory"]["ran"] is True
        assert trace["memory"]["tokens"] == len(_BLOCK.split())
        assert trace["budget"]["memory_fits"] is True
        assert trace["budget"]["memory_used"] > 0

    @pytest.mark.asyncio
    async def test_the_prompt_is_recorded_once_pass_one_reports_usage(self) -> None:
        fetcher = FakeFetcher()
        handler, _, _ = _handler(fetcher=fetcher)

        scope, _ = await _turn(handler)

        assert scope.trace is not None
        prompt = scope.trace.build()["prompt"]
        assert prompt["prompt_tokens"] == 901
        assert prompt["delta_tokens_est"] > 0
        assert prompt["expected_uncached_est"] >= prompt["delta_tokens_est"]


class TestBudgetFit:
    @pytest.mark.asyncio
    async def test_a_block_that_does_not_fit_is_repacked_once_at_the_plans_budget(self) -> None:
        big = "<memory>\n" + "m1. " + "remembered " * 2000 + "\n</memory>"
        fetcher = FakeFetcher(big, repack_text="<memory>\nm1. A short memory.\n</memory>")
        handler, provider, _ = _handler(fetcher=fetcher)
        plans = _spy_plans(handler)

        scope, _ = await _turn(handler)

        assert fetcher.repacks == [plans[0][1].retrieval_budget]
        assert plans[0][1].memory_fits is False
        assert plans[-1][1].memory_fits is True
        content = _final_content(provider)
        assert "A short memory." in content and "remembered" not in content
        assert scope.trace is not None
        trace = scope.trace.build()
        assert trace["memory"]["budget_tokens"] == fetcher.repacks[0]
        assert trace["budget"]["memory_fits"] is True

    @pytest.mark.asyncio
    async def test_a_repack_that_still_does_not_fit_drops_the_block(self) -> None:
        big = "<memory>\n" + "m1. " + "remembered " * 2000 + "\n</memory>"
        fetcher = FakeFetcher(big, repack_text=big)
        handler, provider, _ = _handler(fetcher=fetcher)

        scope, _ = await _turn(handler)

        assert len(fetcher.repacks) == 1
        assert "<memory>" not in _final_content(provider)
        assert scope.trace is not None
        trace = scope.trace.build()
        assert trace["memory"]["degraded_reason"] == "context_budget"
        assert trace["memory"]["tokens"] == 0
        assert trace["budget"]["memory_fits"] is True
        assert trace["budget"]["memory_used"] == 0


class TestPowerOff:
    @pytest.mark.asyncio
    async def test_at_power_off_no_fetch_runs_and_the_stage_is_skipped_off(self) -> None:
        fetcher = FakeFetcher()
        handler, provider, retriever = _handler(
            fetcher=fetcher, serving=ServingProfile("off", "top")
        )

        scope, _ = await _turn(handler)

        assert fetcher.requests == []
        assert retriever.queries == []
        assert "<memory>" not in _final_content(provider)
        assert scope.trace is not None
        memory = scope.trace.build()["memory"]
        assert (memory["ran"], memory["skip_reason"], memory["level"]) == (False, "off", "off")


class TestCapabilityAnswered:
    @pytest.mark.asyncio
    async def test_an_answered_turn_cancels_the_fetch_and_records_the_skip(self) -> None:
        fetcher = FakeFetcher(hold=True)
        handler, provider, _ = _handler(fetcher=fetcher)
        handler.attach_capability_host(_Port("Timer set for ten minutes."))  # type: ignore[arg-type]
        scope = _open(handler, "set a timer for ten minutes")

        events = await asyncio.wait_for(_drain(handler, scope), timeout=5)

        assert fetcher.cancelled
        assert provider.calls == []
        tokens = [event.text for event in events if isinstance(event, Token)]
        assert "".join(tokens) == "Timer set for ten minutes."
        assert scope.trace is not None
        memory = scope.trace.build()["memory"]
        assert (memory["ran"], memory["skip_reason"]) == (False, "capability_answered")
        assert (memory["level"], memory["tier"]) == ("full", "top")
        # One empty event follows the template's reply, saying why the turn carried nothing.
        [event] = _memory_events(events)
        last_token = max(i for i, e in enumerate(events) if isinstance(e, Token))
        assert last_token < events.index(event) < len(events) - 1
        assert isinstance(events[-1], Complete)
        assert event == MemoryContextEvent(
            turn_id=event.turn_id,
            level="full",
            tier="top",
            budget_tokens=0,
            tokens=0,
            degraded_reason="capability_answered",
            items=(),
            standing=(),
        )


# --- The client event -----------------------------------------------------------------------


def _memory_events(events: list[StreamEvent]) -> list[MemoryContextEvent]:
    return [event for event in events if isinstance(event, MemoryContextEvent)]


def _first_token(events: list[StreamEvent]) -> int:
    return next(i for i, event in enumerate(events) if isinstance(event, Token))


_SELF_MODEL = StandingSource(kind="self_model", ref="mist-identity")


class TestMemoryContextEvent:
    @pytest.mark.asyncio
    async def test_one_event_carries_the_fetch_before_the_first_token(self) -> None:
        fetcher = FakeFetcher()
        handler, _, _ = _handler(fetcher=fetcher)
        port = _Port()
        handler.attach_capability_host(port)  # type: ignore[arg-type]

        _, events = await _turn(handler)

        [event] = _memory_events(events)
        assert events.index(event) < _first_token(events)
        assert event == MemoryContextEvent(
            turn_id=port.turn_ids[0],
            level="full",
            tier="top",
            budget_tokens=250,
            tokens=len(_BLOCK.split()),
            degraded_reason=None,
            items=(_item(1, "The user works at Tidewater Survey."),),
            standing=(_SELF_MODEL,),
        )

    @pytest.mark.asyncio
    async def test_an_empty_block_still_yields_one_event(self) -> None:
        handler, _, _ = _handler(fetcher=FakeFetcher(None))

        _, events = await _turn(handler)

        [event] = _memory_events(events)
        assert events.index(event) < _first_token(events)
        assert (event.items, event.tokens, event.degraded_reason) == ((), 0, None)
        assert (event.level, event.tier, event.budget_tokens) == ("full", "top", 250)

    @pytest.mark.asyncio
    async def test_the_fetchs_degraded_reason_is_passed_on(self) -> None:
        handler, _, _ = _handler(fetcher=FakeFetcher(degraded_reason="reranker_unavailable"))

        _, events = await _turn(handler)

        [event] = _memory_events(events)
        assert event.degraded_reason == "reranker_unavailable"
        assert len(event.items) == 1

    @pytest.mark.asyncio
    async def test_a_repacked_block_is_the_one_the_event_names(self) -> None:
        big = "<memory>\n" + "m1. " + "remembered " * 2000 + "\n</memory>"
        short = "<memory>\nm1. A short memory.\n</memory>"
        fetcher = FakeFetcher(big, repack_text=short)
        handler, _, _ = _handler(fetcher=fetcher)

        _, events = await _turn(handler)

        [event] = _memory_events(events)
        assert event.budget_tokens == fetcher.repacks[0]
        assert event.tokens == len(short.split())
        assert len(event.items) == 1
        assert event.degraded_reason is None

    @pytest.mark.asyncio
    async def test_a_dropped_block_is_named_context_budget(self) -> None:
        big = "<memory>\n" + "m1. " + "remembered " * 2000 + "\n</memory>"
        handler, _, _ = _handler(fetcher=FakeFetcher(big, repack_text=big))

        _, events = await _turn(handler)

        [event] = _memory_events(events)
        assert events.index(event) < _first_token(events)
        assert (event.items, event.tokens) == ((), 0)
        assert event.degraded_reason == "context_budget"

    @pytest.mark.asyncio
    async def test_standing_names_the_profile_mist_md_and_the_self_model_sent(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "MIST.md").write_text("Conventions for the vault.\n", encoding="utf-8")
        (tmp_path / "users").mkdir()
        (tmp_path / "users" / "user.md").write_text(
            "---\ntype: user\n---\nThe user surveys coastlines.\n", encoding="utf-8"
        )
        handler, provider, _ = _handler(fetcher=FakeFetcher(), vault_root=tmp_path)

        _, events = await _turn(handler)

        [event] = _memory_events(events)
        assert event.standing == (
            _SELF_MODEL,
            StandingSource(kind="conventions", ref="MIST.md"),
            StandingSource(kind="profile", ref="users/user.md"),
        )
        prefix = [m["content"] for m in provider.calls[0].messages]
        assert any("Conventions for the vault." in content for content in prefix)
        assert any("The user surveys coastlines." in content for content in prefix)

    @pytest.mark.asyncio
    async def test_at_power_off_the_event_says_off_and_carries_nothing(self) -> None:
        handler, _, _ = _handler(fetcher=FakeFetcher(), serving=ServingProfile("off", "top"))

        _, events = await _turn(handler)

        [event] = _memory_events(events)
        assert events.index(event) < _first_token(events)
        assert (event.level, event.tier, event.budget_tokens) == ("off", "top", 0)
        assert (event.items, event.tokens, event.degraded_reason) == ((), 0, None)
        assert event.standing == (_SELF_MODEL,)

    @pytest.mark.asyncio
    async def test_after_a_yes_with_a_remainder_the_event_precedes_the_models_tokens(
        self,
    ) -> None:
        handler, _, _ = _handler(fetcher=FakeFetcher())
        port = _YesThenModel()
        handler.attach_capability_host(port)  # type: ignore[arg-type]

        _, events = await _turn(handler, "yes and where does the user work")

        # The template's reply to the "yes" streams first; the model's tokens follow the event.
        [event] = _memory_events(events)
        at = events.index(event)
        before = "".join(e.text for e in events[:at] if isinstance(e, Token))
        after = "".join(e.text for e in events[at:] if isinstance(e, Token))
        assert (before, after.strip()) == ("Done.", "Reply 1 is here.")
        assert len(event.items) == 1

    @pytest.mark.asyncio
    async def test_each_turn_yields_its_own_event(self) -> None:
        handler, _, _ = _handler(2, fetcher=FakeFetcher())

        _, first = await _turn(handler, commit=True)
        _, second = await _turn(handler, "and where did the user work before")

        [one] = _memory_events(first)
        [two] = _memory_events(second)
        assert one.turn_id != two.turn_id


# --- The legacy path ------------------------------------------------------------------------

# sha256 of the legacy turn's prompt and events (`_legacy_digest`), recorded on the base
# before the memory wiring (db22eb22). It changes only when the legacy path does.
_LEGACY_DIGEST = "61fe7a734e7ad7569566ff33ec9e23e5324f36f5316a83dd5b12eb2d89524b8d"


def _event_record(event: StreamEvent) -> dict[str, Any]:
    if isinstance(event, Complete):
        return {"complete": event.final_response, "tools": event.tool_calls_used}
    if isinstance(event, WSEvent):
        return {"ws": event.payload}
    return {type(event).__name__: asdict(event)}


async def _legacy_digest(handler: ConversationHandler, provider: FakeStreamingLLMProvider) -> str:
    scope = _open(handler, "what did we talk about last week", voice=True)
    events = await _drain(handler, scope)
    # The tool schemas are compared whole rather than hashed: an enum built from a set
    # serialises in hash-seed order, so their digest differs from one process to the next.
    assert provider.calls[0].tools == handler._tool_schemas
    record = {
        "messages": provider.calls[0].messages,
        "events": [_event_record(event) for event in events],
    }
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


class TestLegacyPath:
    @pytest.mark.asyncio
    async def test_without_a_fetcher_the_turn_is_the_base_turn(self) -> None:
        handler, provider, retriever = _handler()

        digest = await _legacy_digest(handler, provider)

        assert retriever.queries == ["what did we talk about last week"]
        assert digest == _LEGACY_DIGEST, digest

    @pytest.mark.asyncio
    async def test_with_memory_disabled_the_turn_is_the_base_turn(self) -> None:
        fetcher = FakeFetcher()
        handler, provider, _ = _handler(fetcher=fetcher, memory_enabled=False)

        digest = await _legacy_digest(handler, provider)

        assert fetcher.requests == []
        assert digest == _LEGACY_DIGEST, digest

    @pytest.mark.asyncio
    async def test_the_legacy_trace_has_no_memory_key(self) -> None:
        handler, _, _ = _handler()

        scope, _ = await _turn(handler)

        assert scope.trace is not None
        trace = scope.trace.build()
        assert trace["memory"] is None
        assert trace["auto_inject"]["ran"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("attached", [False, True], ids=["no-fetcher", "memory-disabled"])
    async def test_the_legacy_path_yields_no_memory_event(self, attached: bool) -> None:
        handler, _, _ = _handler(
            fetcher=FakeFetcher() if attached else None, memory_enabled=not attached
        )

        _, events = await _turn(handler)

        assert _memory_events(events) == []
        assert isinstance(events[-1], Complete)
