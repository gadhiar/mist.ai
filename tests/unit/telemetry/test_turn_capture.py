"""T2: `TurnCapture`, one turn's telemetry from its open to its resolution.

The controller's use of it is in `tests/unit/realtime/test_turn_telemetry.py`; these pin the
capture's own rules: once only, frozen first, the cut's count kept, PCM buffered only for an
attached sink, and a `MistError` from either sink logged, never raised. All text is synthetic.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

import pytest

from backend.telemetry.records import ToolOutcome, TurnRecord
from backend.telemetry.turn_capture import (
    CAPTURE_VERSION,
    TOOL_DATA_MAX_CHARS,
    CaptureSource,
    TurnCapture,
    iso_utc,
)
from backend.telemetry.writer import TelemetryUnavailableError
from tests.unit.realtime.turn_fakes import (
    RaisingTelemetrySink,
    RecordingReplyAudio,
    RecordingTelemetrySink,
)

LOGGER = "backend.telemetry.turn_capture"
AT = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
SOURCE = CaptureSource("session-1", endpoint="example-room", endpoint_kind="room", origin="test")


def pcm(samples: int) -> bytes:
    return b"\x01\x00" * samples


def capture(
    sink: object | None = None, audio: object | None = None, *, gpu: str = "normal"
) -> TurnCapture:
    return TurnCapture(
        "turn-1",
        source=SOURCE,
        modality="voice",
        request_text="what is the weather",
        sink=sink if sink is not None else RecordingTelemetrySink(),  # type: ignore[arg-type]
        reply_audio=audio if audio is not None else RecordingReplyAudio(attached=False),  # type: ignore[arg-type]
        gpu_state=lambda: gpu,
        power_level=lambda: "full",
        clock=lambda: AT,
    )


def freeze(turn: TurnCapture, *, played: int, recorded: int) -> None:
    turn.freeze(
        base_ms=1000,
        stamps={"eot_decided": 0, "first_token": 120},
        played_samples=played,
        recorded_samples=recorded,
        play_at_ms=lambda sample: 1200 + sample // 24,
        sample_rate=24000,
        tts_engine="fake-tts",
    )


def two_segments(turn: TurnCapture) -> None:
    turn.note_chunk(0, "It is sunny.", pcm(300), 1100)
    turn.note_chunk(0, "It is sunny.", pcm(200), 1110)
    turn.note_chunk(1, "Take a hat.", pcm(400), 1150)


def test_a_turn_is_recorded_once_with_its_source_stamps_and_segments():
    sink = RecordingTelemetrySink()
    turn = capture(sink)
    two_segments(turn)
    freeze(turn, played=900, recorded=900)

    turn.resolve("completed", event_id="event-1", metrics={"outcome": "completed"})
    turn.resolve("completed", event_id="event-1", metrics={"outcome": "completed"})

    (record,) = sink.turns
    assert isinstance(record, TurnRecord)
    assert (record.session_id, record.endpoint, record.endpoint_kind, record.origin) == (
        "session-1",
        "example-room",
        "room",
        "test",
    )
    assert (record.started_at, record.ended_at) == (iso_utc(AT), iso_utc(AT))
    assert record.request_text is None, "a turn with an event row keeps its text there"
    assert json.loads(record.stamps_json) == {"eot_decided": 0, "first_token": 120}
    assert json.loads(record.segments_json) == [
        {"i": 0, "text": "It is sunny.", "samples": 500, "sent_ms": 100, "play_ms": 200,
         "played": True},
        {"i": 1, "text": "Take a hat.", "samples": 400, "sent_ms": 150, "play_ms": 220,
         "played": True},
    ]  # fmt: skip
    assert (record.played_samples, record.played_words) == (900, 6)
    assert (record.tts_engine, record.capture_version) == ("fake-tts", CAPTURE_VERSION)
    assert turn.resolved


def test_a_turn_with_no_event_row_keeps_its_request_text():
    sink = RecordingTelemetrySink()
    turn = capture(sink, gpu="yielded")
    freeze(turn, played=0, recorded=0)

    turn.resolve("refused_yielded", event_id=None, metrics={})

    (record,) = sink.turns
    assert (record.request_text, record.gpu_state, record.tts_engine) == (
        "what is the weather",
        "yielded",
        None,
    )


def test_resolving_before_the_freeze_is_a_programming_error():
    with pytest.raises(RuntimeError, match="before it was frozen"):
        capture().resolve("completed", event_id=None, metrics={})


def test_the_cuts_played_count_wins_and_a_partly_played_segment_is_not_counted():
    sink = RecordingTelemetrySink()
    turn = capture(sink)
    two_segments(turn)
    turn.note_cut("user_interrupt", 600)
    turn.note_cut("disconnect", 0)
    freeze(turn, played=900, recorded=900)

    turn.resolve("interrupted", event_id="event-1", metrics={})

    (record,) = sink.turns
    assert (record.cut_reason, record.played_samples, record.played_words) == (
        "user_interrupt",
        600,
        3,
    )
    assert [s["played"] for s in json.loads(record.segments_json)] == [True, False]


def test_each_tool_is_recorded_and_an_unfinished_one_cancelled_with_its_effect_unknown():
    sink = RecordingTelemetrySink()
    turn = capture(sink)
    turn.note_tool_event(
        {"type": "tool_call_started", "tool_call_id": "c1", "name": "lights", "capability": "home",
         "args_summary": "on"},
        1010,
    )  # fmt: skip
    turn.note_tool_event(
        {"type": "tool_call_completed", "tool_call_id": "c1", "name": "lights",
         "data": {"x": "y" * TOOL_DATA_MAX_CHARS}},
        1040,
    )  # fmt: skip
    turn.note_tool_event({"type": "tool_call_started", "tool_call_id": "c2", "name": "timer"}, 1050)
    turn.note_effect_unknown()
    freeze(turn, played=0, recorded=0)

    turn.resolve("interrupted", event_id="event-1", metrics={})

    first, second = sink.of(ToolOutcome)
    assert (first.status, first.capability, first.started_ms, first.ended_ms) == (
        "ok",
        "home",
        10,
        40,
    )
    assert (first.args_summary, first.data_json, first.effect_unknown) == ("on", None, False)
    assert (second.status, second.ended_ms, second.effect_unknown) == ("cancelled", None, True)


def test_a_detached_reply_audio_sink_buffers_nothing():
    audio = RecordingReplyAudio(attached=False)
    turn = capture(audio=audio)
    two_segments(turn)
    freeze(turn, played=900, recorded=900)
    assert turn.buffered_bytes == 0

    turn.resolve("completed", event_id="event-1", metrics={})

    assert audio.clips == []


def test_an_attached_sink_is_handed_the_pcm_cut_at_the_played_count_once():
    audio = RecordingReplyAudio(attached=True)
    turn = capture(audio=audio)
    two_segments(turn)
    turn.note_cut("user_interrupt", 600)
    freeze(turn, played=900, recorded=900)
    assert turn.buffered_bytes == 1800

    turn.resolve("interrupted", event_id="event-1", metrics={})
    turn.resolve("interrupted", event_id="event-1", metrics={})

    (clip,) = audio.clips
    assert (clip.turn_id, len(clip.pcm16), clip.sample_rate, clip.played_samples) == (
        "turn-1",
        1200,
        24000,
        600,
    )
    assert turn.buffered_bytes == 0


@pytest.mark.parametrize("outcome", ["merged", "held_cancelled"])
def test_a_turn_that_sent_no_audio_keeps_none_when_merged_or_cancelled_held(outcome):
    audio = RecordingReplyAudio(attached=True)
    turn = capture(audio=audio)
    two_segments(turn)
    freeze(turn, played=0, recorded=0)

    merged_into = "turn-2" if outcome == "merged" else None
    turn.resolve(outcome, event_id=None, metrics={}, merged_into=merged_into)

    assert audio.clips == []


def test_a_sink_raising_mist_error_is_logged_and_the_turn_goes_on(caplog):
    sink = RaisingTelemetrySink()
    turn = capture(sink)
    turn.note_tool_event({"type": "tool_call_started", "tool_call_id": "c1", "name": "timer"}, 1010)
    freeze(turn, played=0, recorded=0)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        turn.resolve("completed", event_id="event-1", metrics={})

    assert sink.calls == 2, "the turn and its tool were each offered"
    assert turn.resolved
    assert [r.name for r in caplog.records] == [LOGGER, LOGGER]
    assert TelemetryUnavailableError.__name__ in caplog.records[0].getMessage()


def test_a_reply_audio_sink_raising_mist_error_is_logged(caplog):
    class Failing(RecordingReplyAudio):
        def keep(self, turn_id, pcm16, sample_rate, played_samples):
            raise TelemetryUnavailableError("full")

    turn = capture(audio=Failing(attached=True))
    two_segments(turn)
    freeze(turn, played=900, recorded=900)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        turn.resolve("completed", event_id="event-1", metrics={})

    assert any("reply audio not kept" in r.getMessage() for r in caplog.records)
