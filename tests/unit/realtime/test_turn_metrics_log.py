"""T6: each finished turn writes one `[TURN-METRICS]` line, and the handler marks `context_built`.

`turn_metrics` reaches only an app session's client: a room session withholds it, and a
disconnect-cut turn sends none. The INFO line `TurnController._finish` writes carries the same
ids, enums and timings for every finished turn, so a voice turn's stage timings survive in the
log wherever the turn ran. It carries no user or reply text. A held turn cancelled without trace
sent nothing and writes nothing.

The handler calls the scope's `context_built` once per turn, right after `_build_messages`; the
controller sets it to mark `context_built` on its own clock, so `turn_metrics` carries the time
context building took and `over_budget` judges it against the unchanged budget.
"""

from __future__ import annotations

import contextlib
import logging
import re

import pytest
import pytest_asyncio

from backend.chat.conversation_handler import ConversationHandler
from backend.chat.stream_events import Token
from backend.chat.turn_scope import TurnRequest, TurnScope
from backend.knowledge.retrieval.knowledge_retriever import KnowledgeRetriever
from backend.knowledge.storage.graph_store import GraphStore
from backend.llm.models import ToolCall as LLMToolCall
from backend.realtime.budget import BUDGET_PRESETS
from backend.realtime.turn import (
    STAGE_TIMESTAMPS,
    Close,
    PlaybackDone,
    Text,
    judge_over_budget,
    stage_durations,
)
from tests.mocks.config import build_test_config
from tests.mocks.embeddings import FakeEmbeddingGenerator
from tests.mocks.neo4j import FakeNeo4jConnection
from tests.mocks.streaming_llm import FakeStreamingLLMProvider, ScriptedPass
from tests.unit.conftest import make_test_conventions_loader
from tests.unit.realtime.test_session import (  # noqa: F401 -- autouse fixture
    CLIENT_MESSAGES,
    DEVICE,
    Rig,
    _stop_rigs,
    played_voice_turn,
    voice_start,
)
from tests.unit.test_session_id_propagation import (  # noqa: F401 -- autouse fixtures
    no_runtime,
    reset_session_context,
    run_endpoint,
)

from .turn_fakes import Call, Pause, close_live_controllers, make_harness

pytestmark = pytest.mark.asyncio

TURN_LOGGER = "backend.realtime.turn"
SERVER_LOGGER = "backend.server"
LOGGED_IDS = {"session", "turn", "origin", "channel", "kind", "outcome"}
STAGES = {stage for stage, _key in STAGE_TIMESTAMPS}
LINE = re.compile(
    r"^\[TURN-METRICS\] session=\S+ turn=\S+ origin=(voice|text|system) channel=(tts|text)"
    r" kind=(plain|tool) outcome=(completed|interrupted|superseded|error)( [a-z_]+=-?\d+)*$"
)


@pytest_asyncio.fixture(autouse=True)
async def _stop_controllers():
    yield
    await close_live_controllers()


def metric_lines(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        r
        for r in caplog.records
        if r.name == TURN_LOGGER and r.getMessage().startswith("[TURN-METRICS]")
    ]


def fields(record: logging.LogRecord) -> dict[str, str]:
    """The line's `key=value` pairs."""
    return dict(pair.split("=", 1) for pair in record.getMessage().split()[1:])


# -- The mark ---------------------------------------------------------------------------------


async def test_a_scope_has_no_context_built_callback_by_default():
    scope = TurnScope(session_id="s1", turn_index=0)

    assert scope.context_built is None


async def test_context_built_is_marked_on_the_controllers_clock_and_judged_by_the_budget(caplog):
    h = make_harness()

    def build_context(scope: TurnScope) -> None:
        h.clock.now += 300
        assert scope.context_built is not None
        scope.context_built()

    h.responder.add(Call(build_context), Token("Hello there."))
    h.start_voice()
    with caplog.at_level(logging.INFO, logger=TURN_LOGGER):
        await h.speak("hello", heard_at_ms=0)
        turn_id = h.last_turn()
        h.post(PlaybackDone(turn_id=turn_id, played_ms=1))
        await h.settle()

    (m,) = h.outbound.of("turn_metrics")
    assert m.timings["context_built"] - m.timings["stt_final"] == 300
    assert m.budget.model_extra["context_build_ms"] == 0
    assert m.over_budget == judge_over_budget(m.timings, BUDGET_PRESETS["floor"], tool=False)
    assert "context_build_ms" in m.over_budget
    (record,) = metric_lines(caplog)
    assert fields(record)["context_build_ms"] == "300"


# -- The stage durations ----------------------------------------------------------------------


async def test_each_stage_is_measured_from_the_nearest_earlier_raw_timestamp_floored_at_zero():
    # From the largest timestamp so far, the last stage would read 100, not 150.
    durations = stage_durations({"stt_final": 300, "context_built": 250, "first_segment": 400})

    assert durations == {"stt_final_ms": 300, "context_build_ms": 0, "first_segment_ms": 150}


async def test_an_absent_stage_has_no_duration_and_the_order_is_the_stage_order():
    durations = stage_durations(
        {"first_played": 1530, "first_token": 780, "eot_decided": 240, "request_sent": 535}
    )

    assert list(durations.items()) == [
        ("end_of_turn_ms", 240),
        ("llm_first_token_ms", 540),
        ("transport_playback_ms", 750),
    ]


# -- The handler's call -----------------------------------------------------------------------


class _NoopExtractionPipeline:
    async def extract_from_utterance(self, **kwargs):
        from backend.knowledge.extraction.validator import ValidationResult

        return ValidationResult(valid=True, entities=[], relationships=[])


def _handler(passes: list[ScriptedPass]) -> tuple[ConversationHandler, FakeStreamingLLMProvider]:
    conn = FakeNeo4jConnection()
    graph_store = GraphStore(conn, FakeEmbeddingGenerator())
    config = build_test_config(event_store_enabled=True, event_store_db_path=":memory:")
    config.llm.voice_first_segment_min_chars = 0
    provider = FakeStreamingLLMProvider(passes)
    handler = ConversationHandler(
        config=config,
        graph_store=graph_store,
        extraction_pipeline=_NoopExtractionPipeline(),
        retriever=KnowledgeRetriever(config=config, graph_store=graph_store),
        llm_provider=provider,
        conventions_loader=make_test_conventions_loader(),
    )
    return handler, provider


@pytest.mark.parametrize(
    "passes",
    [
        [ScriptedPass(chunks=["Hello there."])],
        [
            ScriptedPass(
                chunks=[],
                tool_calls=[
                    LLMToolCall(
                        id="call_1", name="query_knowledge_graph", arguments={"query": "rust"}
                    )
                ],
            ),
            ScriptedPass(chunks=["Done."]),
        ],
    ],
    ids=["plain", "tool"],
)
async def test_the_handler_calls_context_built_once_right_after_building_messages(passes):
    handler, provider = _handler(passes)
    log: list[str] = []
    build = handler._build_messages

    def spy_build(*args, **kwargs):
        layout = build(*args, **kwargs)
        log.append("build")
        return layout

    async def quick_tool(scope, tool_call):
        return "tool result"

    handler._build_messages = spy_build  # type: ignore[method-assign]
    handler._dispatch_tool = quick_tool  # type: ignore[method-assign]
    scope = handler.open_turn(
        TurnRequest(session_id="s1", user_text="hello", origin="voice", channel="tts")
    )
    scope.context_built = lambda: log.append(f"context_built:llm_calls={len(provider.calls)}")

    async with contextlib.aclosing(handler.stream_turn(scope)) as events:
        async for _event in events:
            pass

    assert log == ["build", "context_built:llm_calls=0"]


# -- The log line -----------------------------------------------------------------------------


async def test_a_completed_voice_turn_logs_one_line_matching_its_turn_metrics(caplog):
    h = make_harness([Token("Hello there.")], session_id="session-7")
    h.start_voice()
    with caplog.at_level(logging.INFO, logger=TURN_LOGGER):
        await h.speak("hello", heard_at_ms=0)
        turn_id = h.last_turn()
        h.post(PlaybackDone(turn_id=turn_id, played_ms=1))
        await h.settle()

    (m,) = h.outbound.of("turn_metrics")
    (record,) = metric_lines(caplog)
    assert record.levelno == logging.INFO
    assert LINE.match(record.getMessage()), record.getMessage()
    got = fields(record)
    assert (got["session"], got["turn"], got["origin"], got["channel"]) == (
        "session-7",
        turn_id,
        "voice",
        "tts",
    )
    assert (got["kind"], got["outcome"]) == ("plain", "completed")
    measured = [(k, int(v)) for k, v in got.items() if k not in LOGGED_IDS]
    durations = stage_durations(m.timings)
    # The raw timings first, then each present stage's duration under its stage name.
    assert measured == [*m.timings.items(), *durations.items()]
    assert durations and set(durations) <= STAGES


async def test_a_disconnect_cut_turn_sends_no_turn_metrics_but_logs_its_line(caplog):
    h = make_harness([Token("Hello. "), Pause()])
    h.start_voice()
    with caplog.at_level(logging.INFO, logger=TURN_LOGGER):
        await h.speak("hello", heard_at_ms=0)
        turn_id = h.last_turn()
        h.post(Close())
        await h.settle()

    assert h.outbound.of("turn_metrics") == []
    (record,) = metric_lines(caplog)
    got = fields(record)
    assert (got["turn"], got["origin"], got["outcome"]) == (turn_id, "voice", "interrupted")
    assert "stt_final" in got


async def test_a_held_turn_cancelled_without_trace_logs_nothing(caplog):
    h = make_harness()
    h.start_voice()
    uid = h.ids()
    with caplog.at_level(logging.INFO, logger=TURN_LOGGER):
        h.post(h.ingress.started(uid), h.ingress.candidate(uid, "what time is it"))
        await h.settle()
        assert h.controller.phase == "held"
        h.post(h.ingress.dropped(uid, "noise"))
        await h.settle()

    assert h.controller.phase == "idle"
    assert len(h.responder.requests) == 1 and h.responder.commits == []
    assert metric_lines(caplog) == []


async def test_the_line_holds_no_user_or_reply_text(caplog):
    user = "remind me about the quarterly marmalade audit"
    reply = "Certainly, the marmalade audit is noted."
    h = make_harness([Token(reply)], synthesizer=False)
    with caplog.at_level(logging.INFO, logger=TURN_LOGGER):
        h.post(Text(user))
        await h.settle()

    (record,) = metric_lines(caplog)
    message = record.getMessage()
    assert LINE.match(message), message
    words = {w.lower().strip(".,") for w in (user + " " + reply).split()}
    logged = {w for pair in message.split()[1:] for w in pair.split("=")}
    assert not words & logged
    assert "marmalade" not in message


async def test_room_and_app_sessions_each_log_one_line_per_turn(caplog):
    desk = await Rig(session_id="desk-1").start()
    room = await Rig(endpoint=DEVICE, endpoint_kind="room", session_id="room-1").start()

    with caplog.at_level(logging.INFO, logger=TURN_LOGGER):
        await played_voice_turn(desk, voice_start())
        await played_voice_turn(room, CLIENT_MESSAGES["voice_start"])

    assert "turn_metrics" in desk.names()
    assert "turn_metrics" not in room.names()
    sessions = [fields(r)["session"] for r in metric_lines(caplog)]
    assert sessions == ["desk-1", "room-1"]


# -- Client connected -------------------------------------------------------------------------


async def test_client_connected_names_the_session(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=SERVER_LOGGER):
        ws = await run_endpoint(monkeypatch, None, [])

    (record,) = (
        r
        for r in caplog.records
        if r.name == SERVER_LOGGER and r.getMessage().startswith("Client connected:")
    )
    assert f"session={ws.handshake_session_id}" in record.getMessage()
