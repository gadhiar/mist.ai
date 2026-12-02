"""The 60 s retry rule and the missed call (plan Design item 5, Decision 7).

A capability request fails first time when an action did not succeed, when Raj flagged it, or
when the next turn on the same endpoint repeats it, reverses it or opens with a correction cue
within 60 s of the reply's end. A turn with no capability action that is followed within 60 s by
a similar turn that does call a tool is a failed request in that tool's domain.
"""

from datetime import UTC, datetime, timedelta

import pytest

from backend.scorecard.facts import ActionFact, TurnFact
from backend.scorecard.rules import RetryVerdict, jaccard, retry_verdicts

T0 = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)
REPLY_S = 5.0

POWER_ON_KITCHEN = ActionFact(
    tool="lights.power", capability="lights", status="ok", target="kitchen", operation="on"
)
POWER_OFF_KITCHEN = ActionFact(
    tool="lights.power", capability="lights", status="ok", target="kitchen", operation="off"
)
POWER_OFF_BEDROOM = ActionFact(
    tool="lights.power", capability="lights", status="ok", target="bedroom", operation="off"
)
MUSIC_PLAY = ActionFact(tool="music.play", capability="music", status="ok", target="jazz")
MUSIC_RESUME = ActionFact(tool="music.control", capability="music", status="ok", operation="resume")
MUSIC_PAUSE = ActionFact(tool="music.control", capability="music", status="ok", operation="pause")
VOLUME_UP = ActionFact(tool="music.volume", capability="music", status="ok", operation="up")


def _turn(
    turn_id: str,
    speech_end_s: float,
    text: str = "turn on the kitchen lights",
    *,
    actions: tuple[ActionFact, ...] = (),
    endpoint: str = "desktop",
    outcome: str = "completed",
    flagged: bool = False,
    name_only_wake: bool = False,
) -> TurnFact:
    speech_end = T0 + timedelta(seconds=speech_end_s)
    return TurnFact(
        turn_id=turn_id,
        endpoint=endpoint,
        origin="real",
        modality="voice",
        outcome=outcome,
        started_at=speech_end - timedelta(seconds=2),
        speech_end_at=speech_end,
        reply_end_at=speech_end + timedelta(seconds=REPLY_S),
        text=text,
        actions=actions,
        name_only_wake=name_only_wake,
        flagged=flagged,
    )


def _after_reply(seconds: float) -> float:
    """The speech-end offset of a turn that ends its speech `seconds` after the first reply."""
    return REPLY_S + seconds


def _verdict(verdicts: tuple[RetryVerdict, ...], turn_id: str) -> RetryVerdict:
    matches = [v for v in verdicts if v.turn_id == turn_id]
    assert len(matches) == 1, verdicts
    return matches[0]


@pytest.mark.parametrize(
    ("second_actions", "second_text", "gap_s", "failed", "reason"),
    [
        pytest.param((POWER_ON_KITCHEN,), "kitchen lights on", 59, True, "repeat", id="repeat-59s"),
        pytest.param((POWER_ON_KITCHEN,), "kitchen lights on", 61, False, None, id="repeat-61s"),
        pytest.param((POWER_ON_KITCHEN,), "kitchen lights on", 60, True, "repeat", id="repeat-60s"),
        pytest.param(
            (POWER_OFF_KITCHEN,), "kitchen lights off", 30, True, "reversal", id="reversal-same"
        ),
        pytest.param(
            (POWER_OFF_BEDROOM,), "bedroom lights off", 30, False, None, id="reversal-other-target"
        ),
        pytest.param((), "no, the other one", 20, True, "correction", id="cue-no"),
        pytest.param((), "Not that, the lamp", 20, True, "correction", id="cue-not-that"),
        pytest.param((), "I said the kitchen", 20, True, "correction", id="cue-i-said"),
        pytest.param((), "Wrong room", 20, True, "correction", id="cue-wrong"),
        pytest.param((), "stop that", 20, True, "correction", id="cue-stop-that"),
        pytest.param((), "no, the other one", 61, False, None, id="cue-after-window"),
        pytest.param((), "now play some jazz", 20, False, None, id="now-is-not-no"),
        pytest.param((), "thanks, that is perfect", 20, False, None, id="no-cue"),
        pytest.param((), "say no more", 20, False, None, id="cue-not-at-start"),
    ],
)
def test_next_turn_within_60s_decides_first_turn(
    second_actions: tuple[ActionFact, ...],
    second_text: str,
    gap_s: float,
    failed: bool,
    reason: str | None,
) -> None:
    first = _turn("t1", 0, actions=(POWER_ON_KITCHEN,))
    second = _turn("t2", _after_reply(gap_s), second_text, actions=second_actions)

    verdict = _verdict(retry_verdicts([first, second]), "t1")

    assert verdict.failed is failed
    assert verdict.reasons == ((reason,) if reason else ())
    assert verdict.domains == ("lights",)


@pytest.mark.parametrize(
    ("first_action", "second_action", "failed"),
    [
        pytest.param(MUSIC_PLAY, MUSIC_PAUSE, True, id="pause-after-play"),
        pytest.param(MUSIC_RESUME, MUSIC_PAUSE, True, id="pause-after-resume"),
        pytest.param(MUSIC_PAUSE, MUSIC_RESUME, False, id="resume-after-pause-is-new-request"),
        pytest.param(MUSIC_PLAY, VOLUME_UP, False, id="volume-after-play"),
    ],
)
def test_music_reversal_is_pause_after_play(
    first_action: ActionFact, second_action: ActionFact, failed: bool
) -> None:
    first = _turn("t1", 0, "play some jazz", actions=(first_action,))
    second = _turn("t2", _after_reply(10), "pause it", actions=(second_action,))

    verdict = _verdict(retry_verdicts([first, second]), "t1")

    assert verdict.failed is failed
    assert ("reversal" in verdict.reasons) is failed


@pytest.mark.parametrize(
    ("action", "flagged", "reason"),
    [
        pytest.param(
            ActionFact(tool="lights.power", capability="lights", status="error", target="kitchen"),
            False,
            "status",
            id="status-error",
        ),
        pytest.param(
            ActionFact(
                tool="lights.power", capability="lights", status="unavailable", target="kitchen"
            ),
            False,
            "status",
            id="status-unavailable",
        ),
        pytest.param(
            ActionFact(
                tool="lights.power",
                capability="lights",
                status="ok",
                effect_unknown=True,
                target="kitchen",
            ),
            False,
            "effect_unknown",
            id="effect-unknown",
        ),
        pytest.param(POWER_ON_KITCHEN, True, "flagged", id="flagged"),
    ],
)
def test_own_outcome_fails_a_request_with_no_next_turn(
    action: ActionFact, flagged: bool, reason: str
) -> None:
    turn = _turn("t1", 0, actions=(action,), flagged=flagged)

    verdict = _verdict(retry_verdicts([turn]), "t1")

    assert verdict.failed is True
    assert verdict.reasons == (reason,)
    assert verdict.next_turn_id is None


def test_successful_request_with_no_next_turn_passes() -> None:
    verdict = _verdict(retry_verdicts([_turn("t1", 0, actions=(POWER_ON_KITCHEN,))]), "t1")

    assert verdict == RetryVerdict(
        turn_id="t1", domains=("lights",), failed=False, reasons=(), next_turn_id=None
    )


def test_next_turn_on_another_endpoint_is_not_a_retry() -> None:
    first = _turn("t1", 0, actions=(POWER_ON_KITCHEN,), endpoint="desktop")
    other = _turn("t2", _after_reply(10), actions=(POWER_ON_KITCHEN,), endpoint="droplet")

    verdict = _verdict(retry_verdicts([first, other]), "t1")

    assert verdict.failed is False


def test_only_the_next_turn_on_the_endpoint_is_compared() -> None:
    first = _turn("t1", 0, actions=(POWER_ON_KITCHEN,))
    between = _turn("t2", _after_reply(10), "what time is it")
    repeat = _turn("t3", _after_reply(20), actions=(POWER_ON_KITCHEN,))

    verdict = _verdict(retry_verdicts([first, between, repeat]), "t1")

    assert verdict.failed is False
    assert verdict.next_turn_id == "t2"


@pytest.mark.parametrize(
    "skipped",
    [
        pytest.param({"outcome": "merged"}, id="merged"),
        pytest.param({"outcome": "held_cancelled"}, id="held-cancelled"),
        pytest.param({"name_only_wake": True}, id="name-only-wake"),
    ],
)
def test_turns_without_a_request_of_their_own_are_skipped(skipped: dict[str, object]) -> None:
    first = _turn("t1", 0, actions=(POWER_ON_KITCHEN,))
    between = _turn("t2", _after_reply(5), "mist", **skipped)  # type: ignore[arg-type]
    repeat = _turn("t3", _after_reply(20), actions=(POWER_ON_KITCHEN,))

    verdicts = retry_verdicts([first, between, repeat])

    assert _verdict(verdicts, "t1").reasons == ("repeat",)
    assert _verdict(verdicts, "t1").next_turn_id == "t3"
    assert all(v.turn_id != "t2" for v in verdicts)


def test_input_order_does_not_matter() -> None:
    first = _turn("t1", 0, actions=(POWER_ON_KITCHEN,))
    repeat = _turn("t2", _after_reply(30), actions=(POWER_ON_KITCHEN,))

    verdicts = retry_verdicts([repeat, first])

    assert _verdict(verdicts, "t1").reasons == ("repeat",)


def test_reasons_accumulate_in_rule_order() -> None:
    failed_action = ActionFact(
        tool="lights.power", capability="lights", status="error", target="kitchen", operation="on"
    )
    first = _turn("t1", 0, actions=(failed_action,), flagged=True)
    repeat = _turn("t2", _after_reply(10), "no, kitchen lights on", actions=(POWER_ON_KITCHEN,))

    verdict = _verdict(retry_verdicts([first, repeat]), "t1")

    assert verdict.reasons == ("status", "flagged", "repeat", "correction")


# Word sets: {lights, on} and {turn, the, lights, on} share 2 of 4 words: Jaccard 0.5.
_HALF_FIRST = "lights on"
_HALF_SECOND = "turn the lights on"
# 49 shared words out of a union of 100: Jaccard 0.49.
_SHARED = " ".join(f"w{i}" for i in range(49))
_BELOW_FIRST = f"{_SHARED} a0"
_BELOW_SECOND = _SHARED + " " + " ".join(f"b{i}" for i in range(50))


@pytest.mark.parametrize(
    ("first_text", "second_text", "similarity"),
    [
        pytest.param(_HALF_FIRST, _HALF_SECOND, 0.5, id="half"),
        pytest.param(_BELOW_FIRST, _BELOW_SECOND, 0.49, id="below-half"),
        pytest.param("Lights, on!", "lights on", 1.0, id="case-and-punctuation"),
        pytest.param("", "", 0.0, id="empty"),
    ],
)
def test_jaccard_is_word_set_similarity(
    first_text: str, second_text: str, similarity: float
) -> None:
    assert jaccard(first_text, second_text) == pytest.approx(similarity)


@pytest.mark.parametrize(
    ("first_text", "second_text", "gap_s", "missed"),
    [
        pytest.param(_HALF_FIRST, _HALF_SECOND, 30, True, id="jaccard-0.5"),
        pytest.param(_BELOW_FIRST, _BELOW_SECOND, 30, False, id="jaccard-0.49"),
        pytest.param(_HALF_FIRST, _HALF_SECOND, 59, True, id="within-59s"),
        pytest.param(_HALF_FIRST, _HALF_SECOND, 61, False, id="after-61s"),
    ],
)
def test_missed_call_is_a_failed_request_in_the_calls_domain(
    first_text: str, second_text: str, gap_s: float, missed: bool
) -> None:
    first = _turn("t1", 0, first_text)
    second = _turn("t2", _after_reply(gap_s), second_text, actions=(POWER_ON_KITCHEN,))

    verdicts = retry_verdicts([first, second])

    missed_verdicts = [v for v in verdicts if v.turn_id == "t1"]
    if missed:
        assert missed_verdicts == [
            RetryVerdict(
                turn_id="t1",
                domains=("lights",),
                failed=True,
                reasons=("missed_call",),
                next_turn_id="t2",
            )
        ]
    else:
        assert missed_verdicts == []


def test_missed_call_needs_the_next_turn_to_call_a_tool() -> None:
    first = _turn("t1", 0, "lights on")
    second = _turn("t2", _after_reply(10), "turn the lights on")

    assert retry_verdicts([first, second]) == ()


def test_missed_call_takes_every_domain_of_the_call() -> None:
    first = _turn("t1", 0, "lights off and pause the music")
    second = _turn(
        "t2",
        _after_reply(10),
        "turn the lights off and pause the music",
        actions=(POWER_OFF_KITCHEN, MUSIC_PAUSE),
    )

    verdict = _verdict(retry_verdicts([first, second]), "t1")

    assert verdict.domains == ("lights", "music")
    assert verdict.reasons == ("missed_call",)
