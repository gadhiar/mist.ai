"""A typed turn's output limit: one value for the request, the planner and the memory allowance.

A typed turn leaves thinking unset, so `AdaptiveThinkingProvider` may spend
`tool_thinking_budget_tokens` on reasoning out of the same `max_tokens` the reply
needs. A typed turn therefore sends `LLMConfig.output_limit(origin)`, which adds the
thinking budget to the voice reply's room unless `typed_max_tokens` is set. The
planner reserves that limit for the reply, and the memory allowance is planned
against it, so the three never disagree on one turn. A voice turn keeps
`conversation_max_tokens`.

These tests drive whole turns through `open_turn` and `stream_turn`: a tool call,
so the turn makes both model passes, and a memory read path, so the turn asks the
planner for its memory allowance.
"""

from __future__ import annotations

from typing import Any

import pytest

from backend.chat.context_budget import BudgetPlan, ContextBudgetPlanner
from backend.chat.conversation_handler import ConversationHandler
from backend.chat.mist_context import MistContext
from backend.chat.turn_scope import TurnRequest, TurnScope
from backend.knowledge.config import ContextBudgetConfig
from backend.knowledge.storage.graph_store import GraphStore
from backend.llm.models import ToolCall
from backend.memory.fetcher import FetchOutcome
from backend.memory.models import (
    FetchTimings,
    MemoryRequest,
    MemoryResult,
    MemoryStage,
    ServingProfile,
)
from tests.mocks.config import build_test_config
from tests.mocks.embeddings import FakeEmbeddingGenerator
from tests.mocks.neo4j import FakeNeo4jConnection
from tests.mocks.streaming_llm import FakeStreamingLLMProvider, ScriptedPass
from tests.unit.conftest import make_test_conventions_loader

_FULL = ServingProfile("full", "top")


class _SpyPlanner(ContextBudgetPlanner):
    """A real planner that records the output limit each call reserves."""

    def __init__(self, config: ContextBudgetConfig) -> None:
        super().__init__(config)
        self.plan_reserves: list[int] = []
        self.allowance_reserves: list[int] = []

    def plan(self, **kwargs: Any) -> BudgetPlan:
        self.plan_reserves.append(kwargs["max_output_tokens"])
        return super().plan(**kwargs)

    def delta_allowance(self, **kwargs: Any) -> int:
        self.allowance_reserves.append(kwargs["max_output_tokens"])
        return super().delta_allowance(**kwargs)


class _EmptyFetcher:
    """`MemoryFetcher.fetch_outcome` returning an empty block, so no memory part is sent."""

    def __init__(self) -> None:
        self.requests: list[MemoryRequest] = []

    async def fetch_outcome(self, request: MemoryRequest) -> FetchOutcome:
        self.requests.append(request)
        budget = request.budget_tokens or 0
        timings = FetchTimings()
        return FetchOutcome(
            result=MemoryResult(
                items=(),
                block_text=None,
                tokens=0,
                budget_tokens=budget,
                degraded=False,
                degraded_reason=None,
                timings=timings,
                reranked=0,
                suppressed=0,
                narrative_suppressed=0,
                stage=MemoryStage(
                    ran=True,
                    skip_reason=None,
                    level=request.serving.level,
                    tier=request.serving.tier,
                    block_version=2,
                    budget_tokens=budget,
                    tokens=0,
                    degraded_reason=None,
                    prefetch_reuse="none",
                    reranked=0,
                    suppressed=0,
                    narrative_suppressed=0,
                    timings=timings,
                    candidates=(),
                ),
            )
        )


class _Retriever:
    """A fixed persona; with the memory read path attached, the turn runs no auto-inject."""

    async def retrieve_mist_context(self) -> MistContext:
        return MistContext(display_name="MIST", pronouns="she/her", self_concept="")


class _NoopExtraction:
    async def extract_from_utterance(self, **_kwargs: Any):  # noqa: ANN201
        from backend.knowledge.extraction.validator import ValidationResult

        return ValidationResult(valid=True, entities=[], relationships=[])


def _handler(
    *,
    typed_max_tokens: int | None = None,
    thinking_budget: int | None = 1024,
) -> tuple[ConversationHandler, FakeStreamingLLMProvider, _SpyPlanner, _EmptyFetcher]:
    config = build_test_config()
    config.llm.conversation_max_tokens = 1024
    config.llm.tool_thinking_budget_tokens = thinking_budget
    config.llm.typed_max_tokens = typed_max_tokens
    planner = _SpyPlanner(ContextBudgetConfig(context_window=32768))
    provider = FakeStreamingLLMProvider(
        [
            ScriptedPass(
                chunks=[],
                tool_calls=[ToolCall(id="call_1", name="query_knowledge_graph", arguments={})],
            ),
            ScriptedPass(chunks=["The reply is here."]),
        ]
    )
    handler = ConversationHandler(
        config=config,
        graph_store=GraphStore(FakeNeo4jConnection(), FakeEmbeddingGenerator()),
        extraction_pipeline=_NoopExtraction(),
        retriever=_Retriever(),  # type: ignore[arg-type]
        llm_provider=provider,
        conventions_loader=make_test_conventions_loader(),
        budget_planner=planner,
    )

    async def _dispatch(_scope: TurnScope, _call: ToolCall) -> str:
        return "no facts"

    handler._dispatch_tool = _dispatch  # type: ignore[method-assign]
    fetcher = _EmptyFetcher()
    handler.attach_memory_read_path(fetcher, lambda: _FULL)  # type: ignore[arg-type]
    return handler, provider, planner, fetcher


async def _turn(handler: ConversationHandler, *, voice: bool = False) -> None:
    scope = handler.open_turn(
        TurnRequest(
            session_id="s1",
            user_text="what do you know about the harbour",
            origin="voice" if voice else "text",
            channel="tts" if voice else "text",
        )
    )
    async for _event in handler.stream_turn(scope):
        pass


def _limits(
    provider: FakeStreamingLLMProvider, planner: _SpyPlanner, fetcher: _EmptyFetcher
) -> dict[str, list[int]]:
    assert len(provider.calls) == 2, "the turn makes both model passes"
    assert len(fetcher.requests) == 1, "the turn fetched memory"
    return {
        "requests": [call.max_tokens for call in provider.calls],
        "plan": planner.plan_reserves,
        "allowance": planner.allowance_reserves,
    }


def _all(value: int) -> dict[str, list[int]]:
    return {"requests": [value, value], "plan": [value], "allowance": [value]}


class TestTypedTurnLimit:
    @pytest.mark.asyncio
    async def test_unset_limit_adds_the_thinking_budget_everywhere(self) -> None:
        handler, provider, planner, fetcher = _handler()

        await _turn(handler)

        assert handler.config.llm.output_limit("text") == 2048
        assert _limits(provider, planner, fetcher) == _all(2048)

    @pytest.mark.asyncio
    async def test_unset_limit_with_thinking_off_is_the_voice_limit(self) -> None:
        handler, provider, planner, fetcher = _handler(thinking_budget=None)

        await _turn(handler)

        assert _limits(provider, planner, fetcher) == _all(1024)

    @pytest.mark.asyncio
    async def test_set_limit_is_sent_and_reserved(self) -> None:
        handler, provider, planner, fetcher = _handler(typed_max_tokens=3000)

        await _turn(handler)

        assert _limits(provider, planner, fetcher) == _all(3000)

    @pytest.mark.asyncio
    async def test_derived_limit_follows_a_later_change_to_the_voice_limit(self) -> None:
        handler, provider, planner, fetcher = _handler()
        handler.config.llm.conversation_max_tokens = 1500

        await _turn(handler)

        assert _limits(provider, planner, fetcher) == _all(2524)


class TestVoiceTurnLimit:
    @pytest.mark.asyncio
    async def test_voice_turn_keeps_the_conversation_limit(self) -> None:
        handler, provider, planner, fetcher = _handler(typed_max_tokens=3000)

        await _turn(handler, voice=True)

        assert handler.config.llm.output_limit("voice") == 1024
        assert _limits(provider, planner, fetcher) == _all(1024)
