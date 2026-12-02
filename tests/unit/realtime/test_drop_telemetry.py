"""T3: every utterance drop the controller handles writes one `UtteranceDropRecord`, and no text.

Drops include speech not addressed to her (the TV, other people), so a record keeps the drop's
reason, the GPU state as the drop was handled and its duration, never its words. A drop ingress
emits arrives through `_on_utterance_dropped`, the `power_off` drop a voice suspension posts
included; a drop the controller's own lever returns (`drop`, `close`) is recorded where it is
pulled. Every value here is synthetic.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest
import pytest_asyncio

from backend.chat.stream_events import Token
from backend.realtime.turn import Text, VoiceStop
from backend.telemetry.records import UtteranceDropRecord

from .test_turn_states import held, name_hit, published, unverify
from .turn_fakes import (
    Harness,
    Pause,
    RaisingTelemetrySink,
    RecordingTelemetrySink,
    close_live_controllers,
    make_harness,
)

pytestmark = pytest.mark.asyncio

SECRET = "a neighbour reading out her card number"


@pytest_asyncio.fixture(autouse=True)
async def _stop_controllers():
    yield
    await close_live_controllers()


def drops(sink: RecordingTelemetrySink) -> list[UtteranceDropRecord]:
    return sink.of(UtteranceDropRecord)


def assert_no_text(sink: RecordingTelemetrySink) -> None:
    assert all(SECRET not in repr(record) for record in sink.records)
    assert "text" not in {f.name for f in dataclasses.fields(UtteranceDropRecord)}


async def speaking(sink: RecordingTelemetrySink, **kwargs: object) -> Harness:
    h = make_harness([Token("One two three. "), Pause()], telemetry=sink, **kwargs)
    h.start_voice()
    await h.speak("hello")
    assert h.controller.phase == "speaking"
    return h


@pytest.mark.parametrize("reason", ["noise", "no_speech", "stt_error", "muted"])
async def test_a_published_utterance_dropped_by_ingress_writes_one_record(reason):
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink, gpu_state=lambda: "gaming")
    h.start_voice()
    uid = await published(h, "hello")

    h.post(h.ingress.dropped(uid, reason, text=SECRET))
    await h.settle()

    (record,) = drops(sink)
    assert (record.session_id, record.endpoint, record.utterance_id) == (
        "session-1",
        "desktop",
        uid,
    )
    assert (record.reason, record.gpu_state, record.duration_ms) == (reason, "gaming", 300)
    assert h.outbound.of("voice_decision:dropped")[0].reason == reason
    assert_no_text(sink)


async def test_speech_not_addressed_to_her_is_recorded_without_its_words():
    """Unnamed speech over her reply is never published, and its drop is still recorded."""
    sink = RecordingTelemetrySink()
    h = await speaking(sink)
    other = h.ids()
    h.post(h.ingress.started(other))
    await h.settle()

    h.post(h.ingress.dropped(other, "no_speech", text=SECRET))
    await h.settle()

    (record,) = drops(sink)
    assert (record.utterance_id, record.reason) == (other, "no_speech")
    assert h.outbound.of("voice_decision:dropped") == []
    assert_no_text(sink)


async def test_the_gpu_state_is_read_when_the_drop_is_handled():
    state = ["normal"]
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink, gpu_state=lambda: state[0])
    h.start_voice()
    first = await published(h)
    h.post(h.ingress.dropped(first, "noise"))
    await h.settle()
    state[0] = "gaming"
    second = await published(h)

    h.post(h.ingress.dropped(second, "noise"))
    await h.settle()

    assert [(r.utterance_id, r.gpu_state) for r in drops(sink)] == [
        (first, "normal"),
        (second, "gaming"),
    ]


async def test_the_power_off_drop_a_suspension_posts_writes_one_record():
    """`_suspend_voice` closes ingress, posts its drop as `power_off`, then `VoiceStop`."""
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink)
    h.start_voice()
    uid = await published(h, "turn on the")
    drop = h.ingress.dropped(uid, "voice_stop", text=SECRET)

    h.post(dataclasses.replace(drop, reason="power_off"), VoiceStop())
    await h.settle()

    (record,) = drops(sink)
    assert (record.utterance_id, record.reason, record.duration_ms) == (uid, "power_off", 300)
    assert [d.reason for d in h.outbound.of("voice_decision:dropped")] == ["power_off"]
    assert_no_text(sink)


async def test_a_drop_naming_a_closed_utterance_is_stale_and_writes_nothing_more():
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink)
    h.start_voice()
    uid = await published(h)
    h.post(h.ingress.dropped(uid, "noise"))
    await h.settle()
    stale = h.controller.stale_events

    h.post(h.ingress.dropped(uid, "noise"))
    await h.settle()

    assert h.controller.stale_events == stale + 1
    assert len(drops(sink)) == 1


async def test_a_stop_closing_an_open_utterance_records_the_drop_close_returns():
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink)
    h.start_voice()
    uid = await published(h, "set a")
    h.ingress.close_result = dataclasses.replace(
        h.ingress.dropped(uid, "voice_stop", text=SECRET), event_seq=h.ingress.emitted
    )

    h.post(VoiceStop())
    await h.settle()

    (record,) = drops(sink)
    assert (record.utterance_id, record.reason) == (uid, "voice_stop")
    assert_no_text(sink)


async def test_a_typed_message_closing_a_held_utterance_records_its_text_input_drop():
    sink = RecordingTelemetrySink()
    h = make_harness([Token("One. "), Pause()], [Token("Typed.")], telemetry=sink)
    h.start_voice()
    h.ingress.returns_drops = True
    h.ingress.drop_text = SECRET
    uid = await held(h)

    h.post(Text("never mind"))
    await h.settle()

    (record,) = drops(sink)
    assert (record.utterance_id, record.reason) == (uid, "text_input")
    assert_no_text(sink)


async def test_a_rejected_name_records_the_not_addressed_drop_of_its_candidate():
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink)
    h.start_voice()
    h.ingress.returns_drops = True
    uid = await name_hit(h)

    await unverify(h, uid)

    (record,) = drops(sink)
    assert (record.utterance_id, record.reason) == (uid, "not_addressed")


async def test_a_lever_that_returns_no_drop_records_nothing():
    """The real lever returns None for an id ingress no longer holds: nothing was dropped."""
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink)
    h.start_voice()
    uid = await name_hit(h)

    await unverify(h, uid)

    assert drops(sink) == []


async def test_a_sink_raising_mist_error_leaves_the_drop_handling_unchanged(caplog):
    caplog.set_level(logging.WARNING)

    async def run(**telemetry: object) -> list[str]:
        h = make_harness([Pause()], **telemetry)  # type: ignore[arg-type]
        h.start_voice()
        uid = await published(h, "hello")
        h.post(h.ingress.dropped(uid, "noise"))
        await h.settle()
        return h.outbound.names()

    expected = await run()
    raising = RaisingTelemetrySink()

    assert await run(telemetry=raising) == expected
    assert raising.calls == 1
    assert any("UtteranceDropRecord" in r.getMessage() for r in caplog.records)
