"""T3: each barge-in verdict on the turn in flight writes one `BargeInRecord` (B12).

A cut writes one record with what heard it (`source`: `server` for a transcript or the server's
spotter, `endpoint` for a room endpoint's report or wake, `control` for a stop or a voice stop),
its verdict, and its reaction time: from `keyword_heard` to `playback_stopped` for a transcript
keyword, the stamp the latency budget already judges, and for an endpoint report from its
arrival to the server's playback-stop send. A keyword verdict that cut nothing is recorded once
per utterance and reason, and one the echo guard refused is the self-interruption she avoided:
her own voice named the keyword. Every value here is synthetic.
"""

from __future__ import annotations

import pytest
import pytest_asyncio

from backend.chat.stream_events import Token
from backend.realtime.budget import BargeInConfig
from backend.realtime.turn import BargeInReport, Interrupt, PlaybackProgress, VoiceStop
from backend.telemetry.records import BargeInRecord

from .test_turn_states import accept_a_name, held
from .turn_fakes import (
    TEST_PLAYBACK,
    Harness,
    Pause,
    RecordingTelemetrySink,
    close_live_controllers,
    make_harness,
)

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture(autouse=True)
async def _stop_controllers():
    yield
    await close_live_controllers()


def barges(sink: RecordingTelemetrySink) -> list[BargeInRecord]:
    return sink.of(BargeInRecord)


async def speaking(
    sink: RecordingTelemetrySink, reply: str = "One two three. ", **kwargs: object
) -> tuple[Harness, str]:
    h = make_harness([Token(reply), Pause()], [Token("Sure.")], telemetry=sink, **kwargs)
    h.start_voice()
    await h.speak("hello", heard_at_ms=0)
    assert h.controller.phase == "speaking"
    return h, h.last_turn()


async def test_a_transcript_keyword_cut_records_the_reaction_the_budget_judges():
    sink = RecordingTelemetrySink()
    h, turn_id = await speaking(sink)
    await h.clock.advance(1000)
    other = h.ids()

    h.post(h.ingress.started(other), h.ingress.partial(other, "stop", heard_at_ms=200))
    await h.settle()

    (record,) = barges(sink)
    fade = h.outbound.of("playback_stop")[0].fade_ms
    assert (record.session_id, record.turn_id, record.source, record.verdict) == (
        "session-1",
        turn_id,
        "server",
        "keyword",
    )
    assert record.reaction_ms == 1000 + fade - 200  # `playback_stopped` less `keyword_heard`
    assert (record.self_interruption, record.overlap_words) == (False, 1)


async def test_a_keyword_at_the_utterance_end_records_the_words_it_judged():
    sink = RecordingTelemetrySink()
    h, turn_id = await speaking(sink)
    other = h.ids()

    h.post(h.ingress.started(other), h.ingress.ended(other, "stop it now please"))
    await h.settle()

    (record,) = barges(sink)
    assert (record.turn_id, record.verdict, record.overlap_words) == (turn_id, "keyword", 4)


async def test_an_endpoint_report_records_from_its_arrival_to_the_playback_stop_send():
    """The fade is not counted: the send, not the end of the fade, ends a room reaction."""
    sink = RecordingTelemetrySink()
    h, turn_id = await speaking(sink)
    await h.clock.advance(500)

    h.post(BargeInReport(turn_id=turn_id, keyword="stop"))
    await h.settle()

    (record,) = barges(sink)
    assert (record.turn_id, record.source, record.verdict) == (turn_id, "endpoint", "endpoint_kws")
    assert TEST_PLAYBACK.fade_ms > 0
    assert record.reaction_ms == 0  # the fake clock does not move between arrival and send
    assert (record.self_interruption, record.overlap_words) == (False, 0)
    (metrics,) = h.outbound.of("turn_metrics")
    assert "keyword_heard" not in metrics.timings  # the turn's own stamps are unchanged


async def test_an_endpoint_report_before_the_arm_delay_records_not_armed():
    sink = RecordingTelemetrySink()
    h, turn_id = await speaking(sink, barge_in=BargeInConfig(arm_delay_ms=5000))

    h.post(BargeInReport(turn_id=turn_id, keyword="Stop"))
    await h.settle()

    (record,) = barges(sink)
    assert (record.turn_id, record.source, record.verdict) == (turn_id, "endpoint", "not_armed")
    assert (record.reaction_ms, record.self_interruption) == (None, False)


async def test_her_own_stop_refused_by_the_echo_guard_is_one_self_interruption():
    sink = RecordingTelemetrySink()
    h, turn_id = await speaking(sink, reply="Stop the oven when it beeps. ", aec="browser")
    await h.clock.advance(300)
    h.post(PlaybackProgress(turn_id=turn_id, played_ms=300))
    await h.settle()
    assert "Stop" in h.controller.recent_tts_text(BargeInConfig().echo_guard_ms)
    other = h.ids()

    h.post(
        h.ingress.started(other),
        h.ingress.partial(other, "stop", heard_at_ms=300),
        h.ingress.partial(other, "stop the", heard_at_ms=350),
        h.ingress.ended(other, "stop the"),
    )
    await h.settle()

    assert h.outbound.of("voice_decision:barge_in") == []
    (record,) = barges(sink)
    assert (record.turn_id, record.source, record.verdict) == (turn_id, "server", "echo_guard")
    assert (record.reaction_ms, record.self_interruption) == (None, True)


async def test_speech_with_no_keyword_over_her_reply_is_no_barge_in():
    sink = RecordingTelemetrySink()
    h, _turn_id = await speaking(sink)
    other = h.ids()

    h.post(h.ingress.started(other), h.ingress.ended(other, "what a lovely day"))
    await h.settle()

    assert barges(sink) == []


async def test_a_stop_from_the_client_records_control_ui():
    sink = RecordingTelemetrySink()
    h, turn_id = await speaking(sink)

    h.post(Interrupt())
    await h.settle()

    (record,) = barges(sink)
    assert (record.turn_id, record.source, record.verdict, record.reaction_ms) == (
        turn_id,
        "control",
        "ui",
        None,
    )


async def test_a_voice_stop_that_cuts_her_records_control_voice_stop():
    sink = RecordingTelemetrySink()
    h, turn_id = await speaking(sink)

    h.post(VoiceStop())
    await h.settle()

    (record,) = barges(sink)
    assert (record.turn_id, record.source, record.verdict) == (turn_id, "control", "voice_stop")


@pytest.mark.parametrize("how", ["server", "endpoint"])
async def test_a_name_accepted_while_she_speaks_records_a_wake_barge_in(how):
    sink = RecordingTelemetrySink()
    h, turn_id = await speaking(sink)

    await accept_a_name(h, how, "mist, what time is it")

    (record,) = barges(sink)
    assert (record.turn_id, record.source, record.verdict) == (turn_id, how, "wake")
    assert record.self_interruption is False


async def test_a_held_turn_cancelled_without_trace_records_no_barge_in():
    sink = RecordingTelemetrySink()
    h = make_harness([Token("One. "), Pause()], telemetry=sink)
    h.start_voice()
    await held(h)

    h.post(Interrupt())
    await h.settle()

    assert barges(sink) == []


async def test_a_report_for_an_ended_turn_records_no_barge_in():
    sink = RecordingTelemetrySink()
    h, turn_id = await speaking(sink)
    h.post(Interrupt())
    await h.settle()
    await h.speak("again")

    h.post(BargeInReport(turn_id=turn_id, keyword="stop"))
    await h.settle()

    assert [r.verdict for r in barges(sink)] == ["ui"]
