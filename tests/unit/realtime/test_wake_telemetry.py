"""T3: every name hit the controller settles writes one `WakeRecord`, its outcome the branch's.

A hit is settled once: accepted, rejected with the `wake_rejected` reason it sends, lost to
another session (`wake_lost`), ignored where a name is already moot, or abandoned by whatever
closed its candidate first. An accepted name is recorded when its utterance settles: with the
turn it opened and its `wake_screen_ms`, or as `no_request` when the utterance opens no turn.
`during_own_speech` says her playback was live at the hit, and an endpoint's hit is recorded
with `spotter='endpoint'` whatever the server decided. Every value here is synthetic.
"""

from __future__ import annotations

import logging

import pytest
import pytest_asyncio

from backend.chat.stream_events import Token
from backend.realtime.turn import Mute, Text, VoiceStop
from backend.telemetry.records import WakeRecord

from .test_turn_states import (
    ACCEPT,
    REJECT,
    accept_a_name,
    calls,
    endpoint_wake,
    held,
    name_hit,
    unverify,
    verify,
)
from .turn_fakes import (
    Harness,
    Pause,
    RaisingTelemetrySink,
    RecordingTelemetrySink,
    close_live_controllers,
    make_harness,
)

pytestmark = pytest.mark.asyncio

HIT_LAG_MS = 150  # `make_harness`'s default: a server name ends this long before its hit arrives


@pytest_asyncio.fixture(autouse=True)
async def _stop_controllers():
    yield
    await close_live_controllers()


def wakes(sink: RecordingTelemetrySink) -> list[WakeRecord]:
    return sink.of(WakeRecord)


def outcomes(sink: RecordingTelemetrySink) -> list[tuple[str, str]]:
    return [(r.spotter, r.outcome) for r in wakes(sink)]


async def endpoint_name(h: Harness, **heard: object) -> str:
    """An endpoint `wake` and its backlog's `NameHeard`; the candidate's utterance id."""
    h.post(endpoint_wake(1500))
    await h.settle()
    h.post(h.ingress.heard(None, from_pos=60, hit_pos=99, spotter="endpoint", **heard))
    await h.settle()
    ((*_, uid),) = calls(h.ingress, "open_utterance")
    return str(uid)


async def accept_in_idle(h: Harness, text: str) -> str:
    """Accept a server name heard while ingress was dormant; the candidate's utterance id."""
    uid = await name_hit(h)
    await verify(h, uid, text)
    return uid


async def speaking(sink: RecordingTelemetrySink, **kwargs: object) -> tuple[Harness, str]:
    h = make_harness(
        [Token("One two three. "), Pause()], [Token("Noon.")], telemetry=sink, **kwargs
    )
    h.start_voice()
    await h.speak("hello")
    assert h.controller.phase == "speaking"
    return h, h.last_turn()


# -- Accepted ---------------------------------------------------------------------------------


async def test_an_accepted_server_name_records_its_screen_time_and_the_turn_it_opened():
    sink = RecordingTelemetrySink()
    h = make_harness([Token("Noon.")], telemetry=sink)
    h.start_voice(playback=False)
    uid = await name_hit(h, arrival=1000.0, reference_score=0.1)
    await h.clock.advance(1400)
    await verify(h, uid, "mist what time is it")
    assert wakes(sink) == []  # recorded when its utterance settles

    h.post(h.ingress.ended(uid, "mist what time is it"))
    await h.settle()

    (record,) = wakes(sink)
    turn_id = h.last_turn()
    assert (record.session_id, record.endpoint, record.spotter) == (
        "session-1",
        "desktop",
        "server",
    )
    assert (record.keyword, record.score, record.reference_score) == ("mist", 0.9, 0.1)
    assert (record.verifier_score, record.outcome, record.turn_id) == (ACCEPT, "accepted", turn_id)
    assert record.wake_screen_ms == 1400 - (1000 - HIT_LAG_MS)
    (metrics,) = h.outbound.of("turn_metrics")
    assert metrics.turn_id == turn_id
    assert metrics.timings["wake_screen_ms"] == record.wake_screen_ms
    assert record.during_own_speech is False


async def test_an_accepted_endpoint_name_records_spotter_endpoint_and_its_turn():
    sink = RecordingTelemetrySink()
    h = make_harness([Token("Noon.")], telemetry=sink)
    h.start_voice(playback=False)
    uid = await accept_a_name(h, "endpoint", "mist what time is it")

    h.post(h.ingress.ended(uid, "mist what time is it"))
    await h.settle()

    (record,) = wakes(sink)
    assert (record.spotter, record.keyword, record.score) == ("endpoint", "mist", 0.8)
    assert (record.outcome, record.turn_id) == ("accepted", h.last_turn())
    assert record.wake_screen_ms is not None


async def test_an_accepted_name_whose_held_turn_is_released_records_that_turn():
    sink = RecordingTelemetrySink()
    h = make_harness([Token("Noon.")], telemetry=sink)
    h.start_voice(playback=False)
    uid = await accept_in_idle(h, "mist what time is it")
    h.post(h.ingress.candidate(uid, "mist what time is it"))
    await h.settle()
    assert h.controller.phase == "held"
    assert wakes(sink) == []

    h.post(h.ingress.ended(uid, "mist what time is it"))
    await h.settle()

    (record,) = wakes(sink)
    assert (record.outcome, record.turn_id) == ("accepted", h.last_turn())


async def close_by_drop(h: Harness, uid: str) -> None:
    h.post(h.ingress.dropped(uid, "no_speech"))
    await h.settle()


async def close_by_voice_stop(h: Harness, uid: str) -> None:
    h.post(VoiceStop())
    await h.settle()


async def close_by_disconnect(h: Harness, uid: str) -> None:
    await h.controller.close()


@pytest.mark.parametrize("close", [close_by_drop, close_by_voice_stop, close_by_disconnect])
async def test_an_accepted_name_with_no_request_after_it_records_no_request(close):
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink)
    h.start_voice()
    uid = await accept_in_idle(h, "mist")

    await close(h, uid)

    (record,) = wakes(sink)
    assert (record.outcome, record.turn_id, record.spotter) == ("no_request", None, "server")
    assert record.wake_screen_ms is not None


async def test_a_name_accepted_while_she_speaks_is_during_her_own_speech():
    sink = RecordingTelemetrySink()
    h, _turn_id = await speaking(sink)
    uid = await accept_a_name(h, "server", "mist what time is it")

    h.post(h.ingress.ended(uid, "mist what time is it"))
    await h.settle()

    (record,) = wakes(sink)
    assert (record.outcome, record.turn_id) == ("accepted", h.last_turn())
    assert record.during_own_speech is True


async def test_a_name_accepted_while_she_thinks_is_not_during_her_own_speech():
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], [Token("Noon.")], telemetry=sink)
    h.start_voice()
    await h.speak("hello")
    assert h.controller.phase == "thinking"
    uid = await accept_a_name(h, "server", "mist what time is it")

    h.post(h.ingress.ended(uid, "mist what time is it"))
    await h.settle()

    (record,) = wakes(sink)
    assert (record.outcome, record.during_own_speech) == ("accepted", False)


# -- Rejected, lost and ignored ------------------------------------------------------------------


@pytest.mark.parametrize("how", ["server", "endpoint"])
async def test_a_name_the_verifier_rejects_records_not_addressed(how):
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink)
    h.start_voice()
    if how == "server":
        uid = await name_hit(h)
        await unverify(h, uid)
    else:
        uid = await endpoint_name(h)
        await unverify(h, uid, hit_pos=99)

    (record,) = wakes(sink)
    assert (record.spotter, record.outcome, record.verifier_score) == (how, "not_addressed", REJECT)
    assert (record.turn_id, record.wake_screen_ms) == (None, None)


async def test_a_name_rejected_while_she_speaks_is_during_her_own_speech():
    sink = RecordingTelemetrySink()
    h, _turn_id = await speaking(sink)
    uid = await name_hit(h)

    await unverify(h, uid)

    (record,) = wakes(sink)
    assert (record.outcome, record.during_own_speech) == ("not_addressed", True)


@pytest.mark.parametrize("how", ["server", "endpoint"])
async def test_with_no_verifier_every_name_records_not_addressed(how):
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink, verifier=None)
    h.start_voice()

    h.post(h.ingress.heard(None) if how == "server" else endpoint_wake(1500))
    await h.settle()

    assert outcomes(sink) == [(how, "not_addressed")]
    assert wakes(sink)[0].verifier_score is None


@pytest.mark.parametrize("how", ["server", "endpoint"])
async def test_her_own_recent_speech_records_self_speech(how):
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink, recent_tts_text=lambda _ms: "ask Mist anything")
    h.start_voice()

    h.post(h.ingress.heard(None) if how == "server" else endpoint_wake(1500))
    await h.settle()

    assert outcomes(sink) == [(how, "self_speech")]


@pytest.mark.parametrize("how", ["server", "endpoint"])
async def test_a_name_the_pc_played_records_self_media(how):
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink)
    h.start_voice()

    if how == "server":
        await name_hit(h, reference_score=0.7)
    else:
        await endpoint_name(h, reference_score=0.7)

    (record,) = wakes(sink)
    assert (record.spotter, record.outcome, record.reference_score) == (how, "self_media", 0.7)


async def test_an_endpoint_wake_with_too_little_backlog_records_no_backlog():
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink)
    h.start_voice()

    h.post(endpoint_wake(100))
    await h.settle()

    (record,) = wakes(sink)
    assert (record.spotter, record.outcome, record.keyword, record.score) == (
        "endpoint",
        "no_backlog",
        "mist",
        0.8,
    )


async def test_an_endpoint_wake_while_muted_records_muted():
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink)
    h.start_voice()

    h.post(Mute(active=True), endpoint_wake(1500))
    await h.settle()

    assert outcomes(sink) == [("endpoint", "muted")]


async def test_a_claim_lost_to_another_session_records_wake_lost():
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink, solo=False)
    h.start_voice()
    await name_hit(h, score=0.6)

    h.arbiter.deny(1, winner_score=0.93)
    await h.settle()

    (record,) = wakes(sink)
    assert (record.outcome, record.score) == ("wake_lost", 0.6)


async def test_a_second_name_while_a_candidate_waits_is_recorded_ignored():
    sink = RecordingTelemetrySink()
    h = make_harness([Pause()], telemetry=sink, solo=False)
    h.start_voice()
    await name_hit(h)

    h.post(h.ingress.heard(None, hit_pos=140), endpoint_wake(1500))
    await h.settle()

    assert outcomes(sink) == [("server", "ignored"), ("endpoint", "ignored")]


async def test_a_name_in_a_held_utterance_is_recorded_ignored():
    sink = RecordingTelemetrySink()
    h = make_harness([Token("One. "), Pause()], telemetry=sink)
    h.start_voice()
    uid = await held(h)

    h.post(h.ingress.heard(uid))
    await h.settle()

    assert outcomes(sink) == [("server", "ignored")]


# -- Abandoned before a verdict ------------------------------------------------------------------


async def abandon_by_drop(h: Harness, uid: str) -> None:
    h.post(h.ingress.dropped(uid, "noise"))


async def abandon_by_mute(h: Harness, uid: str) -> None:
    h.post(Mute(active=True))


async def abandon_by_text(h: Harness, uid: str) -> None:
    h.post(Text("what time is it"))


async def abandon_by_voice_stop(h: Harness, uid: str) -> None:
    h.post(VoiceStop())


async def abandon_by_disconnect(h: Harness, uid: str) -> None:
    await h.controller.close()


@pytest.mark.parametrize(
    ("abandon", "outcome"),
    [
        (abandon_by_drop, "utterance_dropped"),
        (abandon_by_mute, "muted"),
        (abandon_by_text, "text_input"),
        (abandon_by_voice_stop, "voice_stop"),
        (abandon_by_disconnect, "disconnect"),
    ],
)
async def test_a_candidate_closed_before_its_verdict_is_recorded_by_what_closed_it(
    abandon, outcome
):
    sink = RecordingTelemetrySink()
    h = make_harness([Token("Noon.")], telemetry=sink)
    h.start_voice()
    uid = await name_hit(h)

    await abandon(h, uid)
    await h.settle()
    await verify(h, uid)  # a late score finds no candidate: nothing more is recorded

    assert outcomes(sink) == [("server", outcome)]


async def test_a_sink_raising_mist_error_leaves_the_wake_path_unchanged(caplog):
    caplog.set_level(logging.WARNING)

    async def run(**telemetry: object) -> list[str]:
        h = make_harness([Pause()], **telemetry)  # type: ignore[arg-type]
        h.start_voice()
        rejected = await name_hit(h)
        await unverify(h, rejected)
        uid = await accept_in_idle(h, "mist")
        h.post(h.ingress.dropped(uid, "no_speech"))
        await h.settle()
        return h.outbound.names()

    expected = await run()
    raising = RaisingTelemetrySink()

    assert await run(telemetry=raising) == expected
    assert raising.calls == 3  # two wakes and one drop
    assert any("WakeRecord" in r.getMessage() for r in caplog.records)
