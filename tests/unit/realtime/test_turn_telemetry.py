"""T2: every resolved turn writes one `TurnRecord`, desktop and room alike.

The controller opens a `TurnCapture` per turn and resolves it once: at `_finish` for a turn
committed on its way there, at `_commit_kept` (`superseded`) or `_resolve_kept` (`merged`) for a
superseded turn kept for the merge, and at `_cancel_held` (`held_cancelled`) for a held turn
cancelled without trace. A refused turn is `refused_yielded` or `refused_no_model`, by the kind
the power gate stamped on its scope when it opened.

Every record goes to the strict `RecordingTelemetrySink`, which raises on a malformed one. A
sink that fails with a `MistError` changes nothing the client is sent. Every value is synthetic.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging

import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.capabilities.power import FixedPower, FixedTiers
from backend.chat.stream_events import Token
from backend.realtime.power import PowerGate, PowerGatedResponder, gpu_yield_refusal
from backend.realtime.protocol import Frame, encode_frame
from backend.realtime.registry import SessionRegistry
from backend.realtime.turn import Interrupt, PlaybackDone, Text
from backend.telemetry.records import SessionClosed, SessionOpened, ToolOutcome, TurnRecord
from tests.unit.devices.test_device_turn import (  # noqa: F401 -- fixtures
    BACKLOG_MS,
    DEVICE,
    FRAME_MS,
    DeviceClient,
    device_app,
    host,
    store,
)
from tests.unit.devices.test_device_turn import calls as device_calls
from tests.unit.devices.test_listener import ROOM
from tests.unit.test_session_id_propagation import (  # noqa: F401 -- autouse fixtures
    RecordingConversationHandler,
    install_runtime,
    no_runtime,
    reset_session_context,
)

from .test_turn_states import K_TEXT, U_TEXT, accept_a_name, held
from .turn_fakes import (
    Call,
    Harness,
    Pause,
    RaisingTelemetrySink,
    RecordingReplyAudio,
    RecordingTelemetrySink,
    WaitGate,
    close_live_controllers,
    dispatch_tool,
    make_harness,
    settle,
    tool_completed,
    tool_started,
)

pytestmark = pytest.mark.asyncio

CAPTURE_LOGGER = "backend.telemetry.turn_capture"


@pytest_asyncio.fixture(autouse=True)
async def _stop_controllers():
    yield
    await close_live_controllers()


def recorded(sink: RecordingTelemetrySink) -> list[tuple[str, str]]:
    return [(r.turn_id, r.outcome) for r in sink.turns]


async def finish_playback(h: Harness, turn_id: str) -> None:
    h.post(PlaybackDone(turn_id=turn_id, played_ms=1))
    await h.settle()


async def keep_a_turn(h: Harness) -> tuple[str, str]:
    """Supersede a thinking voice turn that dispatched no tool: K is kept for the merge.

    Returns K's turn id and the utterance id of the name that superseded it.
    """
    h.start_voice()
    await h.speak(K_TEXT)
    k_turn = h.last_turn()
    assert h.controller.phase == "thinking"
    uid = await accept_a_name(h, "server", U_TEXT)
    (supersede,) = h.outbound.of("voice_decision:supersede")
    assert supersede.detail.model_dump() == {"merged": True, "tool_dispatched": False}
    return k_turn, uid


# -- Completed turns ---------------------------------------------------------------------------


async def test_a_desktop_voice_turn_is_recorded_once_completed_with_its_stamps_and_segments():
    sink = RecordingTelemetrySink()
    h = make_harness([Token("Hello there. "), Token("It is noon.")], telemetry=sink)
    h.start_voice()
    await h.speak("what time is it")
    (start,) = h.outbound.of("stream_start")
    assert sink.turns == []

    await finish_playback(h, start.turn_id)

    (record,) = sink.turns
    (metrics,) = h.outbound.of("turn_metrics")
    assert record.turn_id == start.turn_id
    assert (record.outcome, record.event_id, record.request_text) == ("completed", "event-1", None)
    assert (record.session_id, record.endpoint, record.endpoint_kind, record.origin) == (
        "session-1",
        "desktop",
        "desktop",
        "real",
    )
    assert (record.modality, record.gpu_state, record.power_level) == ("voice", "normal", "full")
    assert (record.merged_into, record.cut_reason, record.tts_engine) == (None, None, "fake")
    stamps = json.loads(record.stamps_json)
    assert stamps == metrics.timings
    assert "first_played" in stamps
    assert json.loads(record.metrics_json) == json.loads(metrics.model_dump_json())
    segments = json.loads(record.segments_json)
    assert [s["text"] for s in segments] == [s.text for s in h.synth.segments]
    assert [s["i"] for s in segments] == list(range(len(segments)))
    assert all(s["played"] and s["play_ms"] is not None for s in segments)
    assert record.played_samples == sum(s["samples"] for s in segments) > 0
    assert record.played_words == len("Hello there. It is noon.".split())
    assert sink.of(ToolOutcome) == []


async def test_a_typed_turn_is_recorded_completed_with_no_speech():
    sink = RecordingTelemetrySink()
    h = make_harness([Token("Hi.")], telemetry=sink)

    h.post(Text("hello"))
    await h.settle()

    (record,) = sink.turns
    assert (record.modality, record.outcome, record.event_id) == ("text", "completed", "event-1")
    assert (record.tts_engine, record.segments_json, record.played_samples) == (None, "[]", 0)
    assert record.played_words == 0


async def test_each_tool_event_is_recorded_with_its_status_and_timings():
    sink = RecordingTelemetrySink()
    h = make_harness(
        [
            WaitGate(),
            Call(dispatch_tool),
            tool_started(),
            tool_completed(view="timer"),
            Token("Done."),
        ],
        telemetry=sink,
    )

    h.post(Text("set a pasta timer"))
    await h.settle()

    (record,) = sink.turns
    (tool,) = sink.of(ToolOutcome)
    assert (tool.turn_id, tool.call_id, tool.tool) == (record.turn_id, "call-1", "set_timer")
    assert (tool.status, tool.effect_unknown) == ("ok", False)
    assert tool.started_ms is not None and tool.ended_ms is not None
    assert json.loads(tool.data_json) == {"label": "pasta"}


# -- Cuts --------------------------------------------------------------------------------------


async def test_a_cut_without_keep_is_recorded_interrupted_at_the_cut_with_its_played_count():
    sink = RecordingTelemetrySink()
    audio = RecordingReplyAudio()
    h = make_harness([Token("One two three. "), Pause()], telemetry=sink, reply_audio=audio)
    h.start_voice()
    await h.speak("count for me")
    turn_id = h.last_turn()
    await h.clock.advance(300)

    h.post(Interrupt())
    await h.settle()

    (record,) = sink.turns
    assert (record.turn_id, record.outcome, record.cut_reason) == (
        turn_id,
        "interrupted",
        "user_interrupt",
    )
    (segment,) = json.loads(record.segments_json)
    assert 0 < record.played_samples < segment["samples"]
    assert (segment["played"], record.played_words) == (False, 0)
    (clip,) = audio.clips
    assert (clip.turn_id, clip.played_samples) == (turn_id, record.played_samples)
    assert len(clip.pcm16) == 2 * record.played_samples
    assert clip.sample_rate == h.synth.sample_rate


async def test_a_kept_cut_is_recorded_superseded_only_when_it_is_committed_alone():
    sink = RecordingTelemetrySink()
    h = make_harness([Pause(), Token("Late.")], telemetry=sink)
    k_turn, uid = await keep_a_turn(h)
    assert sink.turns == []  # nothing at K's `_finish`: it is parked with the kept turn

    h.post(h.ingress.dropped(uid))
    await h.settle()

    (record,) = sink.turns
    assert (record.turn_id, record.outcome, record.event_id) == (k_turn, "superseded", "event-1")
    assert (record.request_text, record.merged_into, record.cut_reason) == (
        None,
        None,
        "superseded",
    )


async def test_a_kept_cut_the_next_turn_carries_is_recorded_merged_into_it():
    sink = RecordingTelemetrySink()
    audio = RecordingReplyAudio()
    h = make_harness(
        [Pause(), Token("Late.")],
        [Token("In Paris it rains."), Pause()],
        telemetry=sink,
        reply_audio=audio,
    )
    k_turn, uid = await keep_a_turn(h)

    h.post(h.ingress.ended(uid, U_TEXT))
    await h.settle()

    u_turn = h.last_turn()
    (record,) = sink.turns
    assert (record.turn_id, record.outcome, record.merged_into) == (k_turn, "merged", u_turn)
    assert (record.event_id, record.request_text) == (None, K_TEXT)
    assert audio.clips == []  # K sent no audio

    await h.controller.close()
    assert recorded(sink) == [(k_turn, "merged"), (u_turn, "interrupted")]


async def test_a_kept_cut_still_parked_at_close_is_recorded_superseded_by_the_close():
    sink = RecordingTelemetrySink()
    h = make_harness([Pause(), Token("Late.")], telemetry=sink)
    k_turn, _uid = await keep_a_turn(h)
    assert sink.turns == []

    await h.controller.close()

    (record,) = sink.turns
    assert (record.turn_id, record.outcome, record.event_id) == (k_turn, "superseded", "event-1")


async def test_a_held_turn_cancelled_without_trace_is_recorded_held_cancelled():
    sink = RecordingTelemetrySink()
    audio = RecordingReplyAudio()
    h = make_harness([Token("Early. "), Pause()], [Pause()], telemetry=sink, reply_audio=audio)
    h.start_voice()
    uid = await held(h, "what time")
    assert sink.turns == []

    h.post(h.ingress.resumed(uid))
    await h.settle()

    (record,) = sink.turns
    assert h.outbound.queued_turn_ids() == []  # a held turn queued nothing for the client
    assert (record.outcome, record.event_id, record.request_text) == (
        "held_cancelled",
        None,
        "what time",
    )
    assert record.played_samples == 0
    assert audio.clips == []  # it was synthesized while held, but none of it was sent


# -- Refusals ----------------------------------------------------------------------------------


def gate_at(state: str) -> PowerGate:
    """A gate with no model tier, whose GPU is `state`: every turn is refused."""
    gpu_state = lambda: state  # noqa: E731
    return PowerGate(
        FixedPower("off"), FixedTiers({}), gpu_yield_refusal(gpu_state), gpu_state=gpu_state
    )


async def test_a_typed_turn_refused_while_yielded_is_recorded_refused_yielded():
    sink = RecordingTelemetrySink()
    gate = gate_at("yielded")
    h = make_harness(
        telemetry=sink,
        gpu_state=gate.gpu_state,
        wrap_responder=lambda inner: PowerGatedResponder(inner, gate),
    )

    h.post(Text("what time is it"))
    await h.settle()

    (record,) = sink.turns
    assert (record.outcome, record.event_id, record.request_text) == (
        "refused_yielded",
        None,
        "what time is it",
    )
    assert (record.gpu_state, record.modality) == ("yielded", "text")
    assert h.responder.requests == []


async def test_a_voice_turn_refused_with_no_model_is_recorded_refused_no_model():
    sink = RecordingTelemetrySink()
    gate = gate_at("normal")
    h = make_harness(
        telemetry=sink,
        gpu_state=gate.gpu_state,
        wrap_responder=lambda inner: PowerGatedResponder(inner, gate),
    )
    h.start_voice()
    await h.speak("what time is it")
    await finish_playback(h, h.last_turn())

    (record,) = sink.turns
    assert (record.outcome, record.modality, record.gpu_state) == (
        "refused_no_model",
        "voice",
        "normal",
    )
    assert (record.event_id, record.request_text) == (None, "what time is it")


# -- Reply audio -------------------------------------------------------------------------------


async def test_no_pcm_is_held_without_an_attached_reply_audio_sink():
    pause = Pause()
    h = make_harness([Token("Hello there. "), pause], telemetry=RecordingTelemetrySink())
    h.start_voice()
    await h.speak("hello")

    capture = h.controller._turn.capture
    assert capture is not None and capture.buffered_bytes == 0
    pause.release()


async def test_a_completed_turn_hands_its_played_pcm_to_the_reply_audio_sink_once():
    sink = RecordingTelemetrySink()
    audio = RecordingReplyAudio()
    h = make_harness([Token("Hello there.")], telemetry=sink, reply_audio=audio)
    h.start_voice()
    await h.speak("hello")
    assert h.controller._turn.capture.buffered_bytes > 0
    turn_id = h.last_turn()

    await finish_playback(h, turn_id)

    (record,) = sink.turns
    (clip,) = audio.clips
    assert (clip.turn_id, clip.played_samples) == (turn_id, record.played_samples)
    assert len(clip.pcm16) == 2 * record.played_samples > 0
    assert clip.sample_rate == h.synth.sample_rate


# -- A sink in trouble -------------------------------------------------------------------------


def wire(h: Harness) -> list[bytes | str]:
    """What the client was sent, as it would go on the socket."""
    out: list[bytes | str] = []
    for item in h.outbound.client:
        if isinstance(item, Frame):
            out.append(encode_frame(item))
        elif isinstance(item, BaseModel):
            out.append(item.model_dump_json())
        else:
            out.append(json.dumps(item, sort_keys=True))
    return out


async def run_a_session(**telemetry: object) -> tuple[Harness, list[bytes | str]]:
    pause = Pause()
    h = make_harness(
        [WaitGate(), Call(dispatch_tool), tool_started(), tool_completed(), Token("Set.")],
        [Token("One two three. "), pause],
        **telemetry,  # type: ignore[arg-type]
    )
    h.post(Text("set a timer"))
    await h.settle()
    h.start_voice()
    await h.speak("count for me")
    await h.clock.advance(200)
    h.post(Interrupt())
    await h.settle()
    await h.controller.close()
    pause.release()
    return h, wire(h)


async def test_a_sink_raising_mist_error_leaves_the_wire_output_unchanged(caplog):
    caplog.set_level(logging.WARNING, logger=CAPTURE_LOGGER)
    _null, expected = await run_a_session()
    raising = RaisingTelemetrySink()

    h, sent = await run_a_session(telemetry=raising)

    assert sent == expected
    assert raising.calls >= 3  # two turns and one tool outcome, each refused
    assert any(r.name == CAPTURE_LOGGER for r in caplog.records)
    assert [c.outcome for c in h.responder.commits] == ["completed", "interrupted"]


# -- A room session, through the device app -----------------------------------------------------


@pytest.fixture
def telemetry_rig(monkeypatch):
    """`install_runtime`'s runtime, its services carrying a recording sink."""
    from backend import server

    rig = install_runtime(monkeypatch, RecordingConversationHandler())
    sink = RecordingTelemetrySink()
    services = dataclasses.replace(server.runtime.services, telemetry=sink)
    server.runtime.services = services
    monkeypatch.setattr(server, "session_registry", SessionRegistry(services))
    return rig, sink


@pytest_asyncio.fixture
async def device(telemetry_rig, host, device_app):  # noqa: F811 -- the imported fixtures
    client = DeviceClient(device_app, f"Bearer {ROOM}")
    await settle()
    yield client
    if not client.task.done():
        client.leave()
        await client.ended()


async def test_a_room_voice_turn_is_recorded_though_its_turn_metrics_never_reach_the_device(
    telemetry_rig, device
):
    rig, sink = telemetry_rig
    (started,) = device.of_type("session_started")
    session_id = str(started["session_id"])
    device.send(
        {
            "type": "voice_start",
            "req": 1,
            "mode": "wake",
            "sample_rate": 16000,
            "frame_ms": FRAME_MS,
            "aec": "native",
            "playback": True,
            "endpoint": "room",
            "spotter": "endpoint",
        }
    )
    await settle()
    device.send({"type": "wake", "keyword": "mist", "score": 0.9, "backlog_ms": BACKLOG_MS})
    backlog = BACKLOG_MS // FRAME_MS
    for seq in range(backlog + 10):
        device.mic(seq)
    await settle(200)
    (ingress,) = rig.ingresses
    ingress.emit(
        ingress.heard(None, from_pos=60, hit_pos=backlog - 1, spotter="endpoint", score=0.9)
    )
    await settle()
    ((_, _mode, _from, uid),) = device_calls(ingress, "open_utterance")
    ingress.emit(ingress.partial(uid, "mist what time is it"))
    ingress.emit(ingress.verified(uid, hit_pos=backlog - 1, score=0.9))
    ingress.emit(ingress.ended(uid, "Mist, what time is it?"))
    await settle(200)
    (stream_start,) = device.of_type("stream_start")
    turn_id = stream_start["turn_id"]

    device.send({"type": "playback_done", "turn_id": turn_id, "played_ms": 900})
    await settle(200)
    device.leave()
    await device.ended()
    await asyncio.sleep(0)

    assert device.of_type("turn_metrics") == []
    (record,) = sink.of(TurnRecord)
    assert (record.turn_id, record.session_id, record.outcome) == (
        turn_id,
        session_id,
        "completed",
    )
    assert (record.endpoint, record.endpoint_kind, record.modality) == (DEVICE, "room", "voice")
    assert json.loads(record.metrics_json)["turn_id"] == turn_id
    (opened,) = sink.of(SessionOpened)
    assert (opened.session_id, opened.endpoint, opened.endpoint_kind, opened.origin) == (
        session_id,
        DEVICE,
        "room",
        "real",
    )
    (closed,) = sink.of(SessionClosed)
    assert closed.session_id == session_id
    assert closed.disconnected_at >= opened.connected_at
