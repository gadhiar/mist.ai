"""The date line: every turn tells the model today's date, in the user's zone.

The date rides in the per-turn delta as the `clock` part, first inside the
`<context>` tag, so the cached prefix stays byte-identical from one day to the
next. It names the day only: a time of day would go stale while the model is
still talking about it.

The date comes from the turn's fact-time. With no hydration clock that is the
handler's clock, and nothing is read from the event store. Under a hydration
clock it is the corpus's authored timestamp for the turn, keyed on the event
store's index for the session's next turn, the same key `_record_turn_event`
stamps the turn with. `TurnScope.turn_index` is not that key: it is the
handler-wide counter, starting at 1 and shared across sessions.
"""

from __future__ import annotations

import dataclasses
import re
from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from backend.chat import conversation_handler
from backend.chat.context_budget import TurnDeltaPart
from backend.chat.context_tag import CONTEXT_OPEN
from backend.chat.conversation_handler import SPOKEN_REGISTER_TEXT, ConversationHandler
from backend.chat.hydration_clock import HydrationClock, HydrationClockError
from backend.chat.mist_context import MistContext
from backend.chat.turn_scope import TurnDelivery, TurnRequest, TurnScope
from backend.knowledge.config import ContextBudgetConfig
from backend.knowledge.models import RetrievalResult
from backend.knowledge.storage.graph_store import GraphStore
from tests.mocks.config import build_test_config
from tests.mocks.embeddings import FakeEmbeddingGenerator
from tests.mocks.neo4j import FakeNeo4jConnection
from tests.mocks.streaming_llm import FakeStreamingLLMProvider, ScriptedPass
from tests.unit.conftest import make_test_conventions_loader

# 27 November 2026 is a Friday.
_FRIDAY_NOON = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
_GOLDEN = "Today is Friday, 27 November 2026."
# Five hours ahead of UTC: 23:30 UTC is already 04:30 the next day there.
_AHEAD = timezone(timedelta(hours=5))
_LATE_UTC = datetime(2026, 11, 27, 23, 30, tzinfo=UTC)
_TIME_WORDS = ("am", "pm", "morning", "afternoon", "evening", "night")


class _NoopExtractionPipeline:
    async def extract_from_utterance(self, **kwargs):
        from backend.knowledge.extraction.validator import ValidationResult

        return ValidationResult(valid=True, entities=[], relationships=[])


class _EmptyRetriever:
    """No retrieval part, so the delta holds only what the test asks for."""

    async def retrieve(self, *, query: str, user_id: str, **_kwargs) -> RetrievalResult:
        return RetrievalResult(
            query=query,
            user_id=user_id,
            facts=[],
            entities_found=0,
            total_facts=0,
            formatted_context="",
            retrieval_time_ms=1.0,
            vector_search_time_ms=0.0,
            graph_traversal_time_ms=0.0,
            config_used={},
            intent="historical",
        )

    async def retrieve_mist_context(self) -> MistContext:
        return MistContext(display_name="MIST", pronouns="she/her", self_concept="")


class _ReadFailingStore:
    """An event store any read of which fails, to show the prompt never reads it."""

    def get_session(self, session_id: str):
        raise AssertionError("the date line read the event store with no hydration clock")


def _handler(
    passes: int = 1,
    *,
    now: datetime = _FRIDAY_NOON,
    tz=UTC,
    date_line: bool = True,
    event_store: bool = False,
    hydration_clock: HydrationClock | None = None,
) -> tuple[ConversationHandler, FakeStreamingLLMProvider]:
    config = build_test_config(event_store_enabled=event_store, event_store_db_path=":memory:")
    config = dataclasses.replace(
        config,
        memory=dataclasses.replace(config.memory, tz=tz),
        context_budget=ContextBudgetConfig(context_window=32768),
    )
    if not date_line:
        config = dataclasses.replace(config, date_line=False)
    provider = FakeStreamingLLMProvider(
        [ScriptedPass(chunks=[f"Reply {n} is here."]) for n in range(1, passes + 1)]
    )
    handler = ConversationHandler(
        config=config,
        graph_store=GraphStore(FakeNeo4jConnection(), FakeEmbeddingGenerator()),
        extraction_pipeline=_NoopExtractionPipeline(),
        retriever=_EmptyRetriever(),
        llm_provider=provider,
        conventions_loader=make_test_conventions_loader(),
        now_fn=lambda: now,
        hydration_clock=hydration_clock,
    )
    return handler, provider


def _open(handler: ConversationHandler, text: str, *, origin: str, session_id: str = "s1"):
    channel = "tts" if origin == "voice" else "text"
    return handler.open_turn(
        TurnRequest(session_id=session_id, user_text=text, origin=origin, channel=channel)
    )


async def _run_turn(
    handler: ConversationHandler, text: str, *, origin: str = "text", session_id: str = "s1"
) -> TurnScope:
    scope = _open(handler, text, origin=origin, session_id=session_id)
    async for _event in handler.stream_turn(scope):
        pass
    handler.commit_turn(
        scope,
        TurnDelivery(
            outcome="completed",
            delivered_text=scope.generated_text,
            stt_model=None,
            tts_model=None,
        ),
    )
    return scope


def _date_line_of(content: str) -> str:
    """The first line inside the tag, which is where the date line sits."""
    assert content.startswith(f"{CONTEXT_OPEN}\n"), content
    return content.split("\n")[1]


def _date_line(on: date) -> str:
    return f"Today is {on.strftime('%A')}, {on.day} {on.strftime('%B')} {on.year}."


@pytest.fixture
def rendered_parts(monkeypatch) -> list[list[TurnDeltaPart]]:
    """Each `_render_turn_delta` call's parts, as the handler passed them."""
    calls: list[list[TurnDeltaPart]] = []
    render = conversation_handler._render_turn_delta

    def spy(parts, user_text, placement):
        calls.append(list(parts))
        return render(parts, user_text, placement)

    monkeypatch.setattr(conversation_handler, "_render_turn_delta", spy)
    return calls


class TestTheClockPart:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("origin", ["voice", "text"])
    async def test_every_turn_opens_its_tag_with_the_date(self, origin, rendered_parts):
        handler, provider = _handler()

        await _run_turn(handler, "what is on", origin=origin)

        content = provider.calls[0].messages[-1]["content"]
        assert _date_line_of(content) == _GOLDEN
        assert content.endswith("\n\nwhat is on")
        clock_parts = [p for p in rendered_parts[0] if p.kind == "clock"]
        assert clock_parts == [TurnDeltaPart(kind="clock", text=_GOLDEN, prunable=False)]
        if origin == "voice":
            assert content.index(_GOLDEN) < content.index(SPOKEN_REGISTER_TEXT)

    def test_the_golden_text(self):
        handler, _ = _handler()
        layout = handler._build_messages(
            handler.get_or_create_session("p1"), 10, pending_user_message="hi"
        )
        assert _date_line_of(layout.messages[-1]["content"]) == _GOLDEN

    def test_no_clock_part_when_the_date_line_is_off(self, rendered_parts):
        handler, _ = _handler(date_line=False)
        layout = handler._build_messages(
            handler.get_or_create_session("p1"), 10, pending_user_message="hi"
        )
        assert layout.messages[-1] == {"role": "user", "content": "hi"}
        assert all(p.kind != "clock" for parts in rendered_parts for p in parts)


class TestTheUsersZone:
    def test_without_a_scope_the_handlers_clock_gives_the_local_date(self):
        handler, _ = _handler(now=_LATE_UTC, tz=_AHEAD)
        layout = handler._build_messages(
            handler.get_or_create_session("p1"), 10, pending_user_message="hi"
        )
        assert _date_line_of(layout.messages[-1]["content"]) == (
            "Today is Saturday, 28 November 2026."
        )

    @pytest.mark.asyncio
    async def test_with_a_scope_and_no_clock_the_handlers_clock_gives_the_local_date(self):
        handler, provider = _handler(now=_LATE_UTC, tz=_AHEAD)

        await _run_turn(handler, "what day is it")

        content = provider.calls[0].messages[-1]["content"]
        assert _date_line_of(content) == "Today is Saturday, 28 November 2026."

    @pytest.mark.asyncio
    async def test_with_a_scope_the_turns_fact_time_gives_the_local_date(self, monkeypatch):
        """Under a hydration clock the fact-time is resolved, and read in the user's zone."""
        clock = HydrationClock(timestamps={("s1", 0): _LATE_UTC}, source_path="fixture")
        handler, provider = _handler(
            now=_FRIDAY_NOON - timedelta(days=30),
            tz=_AHEAD,
            event_store=True,
            hydration_clock=clock,
        )
        keys: list[tuple[str, int]] = []
        resolve = handler._resolve_recorded_at

        def spy(session_id: str, turn_index: int) -> datetime:
            keys.append((session_id, turn_index))
            return resolve(session_id, turn_index)

        monkeypatch.setattr(handler, "_resolve_recorded_at", spy)
        await _run_turn(handler, "what day is it")

        content = provider.calls[0].messages[-1]["content"]
        assert _date_line_of(content) == "Today is Saturday, 28 November 2026."
        assert keys[0] == ("s1", 0)


class TestNoTimeOfDay:
    def test_no_hour_of_one_day_puts_a_time_in_the_line(self):
        for hour in range(24):
            now = datetime(2026, 11, 27, hour, 15, tzinfo=UTC)
            handler, _ = _handler(now=now)
            layout = handler._build_messages(
                handler.get_or_create_session("p1"), 10, pending_user_message="hi"
            )
            line = _date_line_of(layout.messages[-1]["content"])
            assert line == _GOLDEN, hour
            assert re.search(r"\d:\d", line) is None
            words = set(re.findall(r"[a-z]+", line.lower()))
            assert words.isdisjoint(_TIME_WORDS), (hour, line)


class TestThePrefixStays:
    def test_two_days_give_byte_identical_prefixes(self):
        handler, _ = _handler()
        session = handler.get_or_create_session("p1")
        session.add_message("user", "earlier question")
        session.add_message("assistant", "earlier answer")

        first = handler._build_messages(session, 10, pending_user_message="hi")
        handler._now_fn = lambda: _FRIDAY_NOON + timedelta(days=1)
        second = handler._build_messages(session, 10, pending_user_message="hi")

        assert first.messages[:-1] == second.messages[:-1]
        assert _date_line_of(first.messages[-1]["content"]) == _GOLDEN
        assert _date_line_of(second.messages[-1]["content"]) == (
            "Today is Saturday, 28 November 2026."
        )


class TestNoHydrationClock:
    def test_the_prompt_reads_nothing_from_the_event_store(self):
        handler, _ = _handler(event_store=True)
        handler.event_store = _ReadFailingStore()
        scope = _open(handler, "hi", origin="text")

        layout = handler._build_messages(
            handler.get_or_create_session("s1"), 10, pending_user_message="hi", scope=scope
        )

        assert _date_line_of(layout.messages[-1]["content"]) == _GOLDEN


def _authored(day: int) -> datetime:
    # Late in the UTC day, so the zone ahead of UTC moves each date forward one.
    return datetime(2025, 3, day, 22, 0, tzinfo=UTC)


class TestUnderAHydrationClock:
    @pytest.mark.asyncio
    async def test_two_sessions_of_three_turns_carry_their_authored_dates(self):
        """Interleaved, so the handler's turn counter and each session's index part ways."""
        stamps = {("a", i): _authored(1 + i) for i in range(3)}
        stamps |= {("b", i): _authored(11 + i) for i in range(3)}
        clock = HydrationClock(timestamps=stamps, source_path="fixture")
        handler, provider = _handler(
            passes=6, tz=_AHEAD, event_store=True, hydration_clock=clock, now=_FRIDAY_NOON
        )

        order = [("a", 0), ("b", 0), ("a", 1), ("b", 1), ("a", 2), ("b", 2)]
        for session_id, index in order:
            await handler.handle_message(f"turn {index}", session_id=session_id)

        for call, key in zip(provider.calls, order, strict=True):
            expected = _date_line(stamps[key].astimezone(_AHEAD).date())
            assert _date_line_of(call.messages[-1]["content"]) == expected, key
        for session_id in ("a", "b"):
            rows = handler.event_store.get_turns(session_id)
            assert [datetime.fromisoformat(r["timestamp"]) for r in rows] == [
                stamps[(session_id, i)] for i in range(3)
            ]

    @pytest.mark.asyncio
    async def test_the_date_line_and_the_record_share_one_key(self, monkeypatch):
        clock = HydrationClock(timestamps={("s1", 0): _authored(1)}, source_path="fixture")
        handler, _ = _handler(event_store=True, hydration_clock=clock)
        keys: list[tuple[str, int]] = []
        resolve = handler._resolve_recorded_at

        def spy(session_id: str, turn_index: int) -> datetime:
            keys.append((session_id, turn_index))
            return resolve(session_id, turn_index)

        monkeypatch.setattr(handler, "_resolve_recorded_at", spy)
        await _run_turn(handler, "hi")

        assert keys == [("s1", 0), ("s1", 0)]

    @pytest.mark.asyncio
    async def test_a_clock_miss_raises_before_the_model_call(self):
        clock = HydrationClock(timestamps={("other", 0): _authored(1)}, source_path="fixture")
        handler, provider = _handler(event_store=True, hydration_clock=clock)

        with pytest.raises(HydrationClockError):
            await handler.handle_message("hi", session_id="s1")

        assert provider.calls == []

    def test_no_event_store_under_a_clock_raises(self):
        clock = HydrationClock(timestamps={("s1", 0): _authored(1)}, source_path="fixture")
        handler, provider = _handler(event_store=False, hydration_clock=clock)
        scope = _open(handler, "hi", origin="text")

        with pytest.raises(HydrationClockError):
            handler._build_messages(
                handler.get_or_create_session("s1"), 10, pending_user_message="hi", scope=scope
            )
        assert provider.calls == []
