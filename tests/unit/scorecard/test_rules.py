"""The turn rules every scorecard line is recomputed from (plan Design item 5).

Real turn, sitting interval, turn class, depth request, the B9 reply-length sample, flag
retraction and nearest-rank percentiles. The 60 s retry rule has its own file.
"""

import dataclasses
from datetime import UTC, datetime, timedelta

import pytest

from backend.scorecard.facts import ActionFact, FlagFact, SittingEvent, TurnFact
from backend.scorecard.rules import (
    DEFAULT_SITTING_MINUTES,
    RULES_VERSION,
    SittingInterval,
    flagged_turn_ids,
    in_reply_length_sample,
    is_depth_request,
    is_real_turn,
    percentile,
    sitting_intervals,
    turn_class,
)

T0 = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)
LIGHTS_ON = ActionFact(
    tool="lights.power", capability="lights", status="ok", target="kitchen", operation="on"
)


def _at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def _turn(
    turn_id: str = "t1",
    *,
    at_min: float = 0,
    text: str = "what time is it",
    origin: str = "real",
    modality: str = "voice",
    outcome: str = "completed",
    endpoint: str = "desktop",
    actions: tuple[ActionFact, ...] = (),
    name_only_wake: bool = False,
) -> TurnFact:
    started = _at(at_min)
    return TurnFact(
        turn_id=turn_id,
        endpoint=endpoint,
        origin=origin,
        modality=modality,
        outcome=outcome,
        started_at=started,
        speech_end_at=started + timedelta(seconds=2),
        reply_end_at=started + timedelta(seconds=6),
        text=text,
        actions=actions,
        name_only_wake=name_only_wake,
        played_words=12,
    )


def _start(
    sitting_id: str, at_min: float, *, max_minutes: int = 240, endpoint: str | None = None
) -> SittingEvent:
    return SittingEvent(
        at=_at(at_min),
        action="start",
        sitting_id=sitting_id,
        endpoint=endpoint,
        max_minutes=max_minutes,
    )


def _stop(sitting_id: str, at_min: float) -> SittingEvent:
    return SittingEvent(at=_at(at_min), action="stop", sitting_id=sitting_id)


def test_rules_version_is_one() -> None:
    assert RULES_VERSION == "1"


def test_facts_are_frozen() -> None:
    turn = _turn()

    with pytest.raises(dataclasses.FrozenInstanceError):
        turn.text = "changed"  # type: ignore[misc]


# --- Sitting intervals -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        pytest.param(
            [_start("s1", 10), _stop("s1", 40)],
            [SittingInterval("s1", _at(10), _at(40), None)],
            id="start-to-stop",
        ),
        pytest.param(
            [_start("s1", 10, max_minutes=30)],
            [SittingInterval("s1", _at(10), _at(40), None)],
            id="no-stop-ends-at-max-minutes",
        ),
        pytest.param(
            [_start("s1", 10)],
            [SittingInterval("s1", _at(10), _at(10 + DEFAULT_SITTING_MINUTES), None)],
            id="no-stop-default-max",
        ),
        pytest.param(
            [_start("s1", 10, max_minutes=30), _stop("s1", 500)],
            [SittingInterval("s1", _at(10), _at(40), None)],
            id="late-stop-capped-at-max-minutes",
        ),
        pytest.param(
            [_stop("s1", 40), _start("s1", 10)],
            [SittingInterval("s1", _at(10), _at(40), None)],
            id="event-order-irrelevant",
        ),
        pytest.param([_stop("s9", 40)], [], id="stop-without-start-ignored"),
        pytest.param(
            [_start("s1", 10, endpoint="droplet"), _stop("s1", 20)],
            [SittingInterval("s1", _at(10), _at(20), "droplet")],
            id="endpoint-kept",
        ),
        pytest.param(
            [_start("s2", 60), _stop("s2", 70), _start("s1", 10), _stop("s1", 20)],
            [
                SittingInterval("s1", _at(10), _at(20), None),
                SittingInterval("s2", _at(60), _at(70), None),
            ],
            id="sorted-by-start",
        ),
    ],
)
def test_sitting_intervals(events: list[SittingEvent], expected: list[SittingInterval]) -> None:
    assert sitting_intervals(events) == tuple(expected)


def test_default_sitting_length_is_240_minutes() -> None:
    assert DEFAULT_SITTING_MINUTES == 240
    assert SittingEvent(at=T0, action="start", sitting_id="s1").max_minutes == 240


# --- Real turn ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("turn", "real"),
    [
        pytest.param(_turn(), True, id="plain-real"),
        pytest.param(_turn(outcome="interrupted"), True, id="interrupted-is-real"),
        pytest.param(_turn(outcome="refused_yielded"), True, id="refused-is-real"),
        pytest.param(_turn(origin="test"), False, id="origin-not-real"),
        pytest.param(_turn(outcome="held_cancelled"), False, id="held-cancelled"),
        pytest.param(_turn(outcome="merged"), False, id="merged"),
        pytest.param(_turn(name_only_wake=True), False, id="name-only-wake"),
    ],
)
def test_is_real_turn_without_sittings(turn: TurnFact, real: bool) -> None:
    assert is_real_turn(turn, ()) is real


@pytest.mark.parametrize(
    ("at_min", "endpoint", "real"),
    [
        pytest.param(5, "desktop", True, id="before-sitting"),
        pytest.param(10, "desktop", False, id="at-sitting-start"),
        pytest.param(25, "desktop", False, id="inside-sitting"),
        pytest.param(40, "desktop", True, id="at-sitting-end"),
        pytest.param(45, "desktop", True, id="after-sitting"),
    ],
)
def test_sitting_interval_excludes_its_turns(at_min: float, endpoint: str, real: bool) -> None:
    sittings = sitting_intervals([_start("s1", 10), _stop("s1", 40)])

    assert is_real_turn(_turn(at_min=at_min, endpoint=endpoint), sittings) is real


@pytest.mark.parametrize(
    ("at_min", "real"),
    [
        pytest.param(239, False, id="before-max-minutes"),
        pytest.param(240, True, id="at-max-minutes"),
        pytest.param(600, True, id="long-after"),
    ],
)
def test_unstopped_sitting_stops_excluding_after_max_minutes(at_min: float, real: bool) -> None:
    sittings = sitting_intervals([_start("s1", 0)])

    assert is_real_turn(_turn(at_min=at_min), sittings) is real


@pytest.mark.parametrize(
    ("endpoint", "real"),
    [
        pytest.param("droplet", False, id="same-endpoint"),
        pytest.param("desktop", True, id="other-endpoint"),
    ],
)
def test_endpoint_sitting_excludes_only_that_endpoint(endpoint: str, real: bool) -> None:
    sittings = sitting_intervals([_start("s1", 0, endpoint="droplet"), _stop("s1", 30)])

    assert is_real_turn(_turn(at_min=10, endpoint=endpoint), sittings) is real


# --- Turn class --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("turn", "missed_call", "expected"),
    [
        pytest.param(
            _turn(text="turn on the kitchen lights", actions=(LIGHTS_ON,)),
            False,
            "command",
            id="capability-action",
        ),
        pytest.param(
            _turn(text="what's on the kitchen lights?", actions=(LIGHTS_ON,)),
            False,
            "command",
            id="action-beats-question",
        ),
        pytest.param(_turn(text="lights on"), True, "command", id="missed-call"),
        pytest.param(_turn(text="what time is it"), False, "question", id="wh-word"),
        pytest.param(_turn(text="What's the weather"), False, "question", id="wh-contraction"),
        pytest.param(_turn(text="How long until noon"), False, "question", id="how"),
        pytest.param(_turn(text="is it raining?"), False, "question", id="question-mark"),
        pytest.param(_turn(text="tell me, is it late?"), False, "question", id="mark-mid-turn"),
        pytest.param(_turn(text="good morning"), False, "chat", id="greeting"),
        pytest.param(_turn(text="I think somewhat"), False, "chat", id="wh-inside-word"),
        pytest.param(_turn(text="that's what I meant"), False, "chat", id="wh-not-opening"),
    ],
)
def test_turn_class(turn: TurnFact, missed_call: bool, expected: str) -> None:
    assert turn_class(turn, missed_call=missed_call) == expected


# --- Depth request and B9 ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "depth"),
    [
        pytest.param("tell me more about that", True, id="tell-me-more"),
        pytest.param("Explain how tides work", True, id="explain"),
        pytest.param("describe it in detail", True, id="in-detail"),
        pytest.param("go on", True, id="go-on"),
        pytest.param("Walk me through the recipe", True, id="walk-me-through"),
        pytest.param("what time is it", False, id="plain-question"),
        pytest.param("tell me the time", False, id="tell-me-without-more"),
        pytest.param("I want to go online", False, id="go-online-is-not-go-on"),
        pytest.param("that was unexplained", False, id="explain-inside-word"),
    ],
)
def test_is_depth_request(text: str, depth: bool) -> None:
    assert is_depth_request(text) is depth


@pytest.mark.parametrize(
    ("turn", "counted"),
    [
        pytest.param(_turn(text="what time is it"), True, id="real-voice-reply"),
        pytest.param(_turn(text="tell me more about tides"), False, id="depth-request"),
        pytest.param(_turn(modality="text"), False, id="typed-turn"),
        pytest.param(_turn(origin="test"), False, id="not-real"),
        pytest.param(_turn(outcome="merged"), False, id="merged"),
    ],
)
def test_depth_phrase_excludes_a_turn_from_b9(turn: TurnFact, counted: bool) -> None:
    assert in_reply_length_sample(turn, ()) is counted


def test_b9_sample_excludes_sitting_turns() -> None:
    sittings = sitting_intervals([_start("s1", 0), _stop("s1", 30)])

    assert in_reply_length_sample(_turn(at_min=10), sittings) is False


# --- Flags -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        pytest.param([FlagFact("f1", "t1", "wrong_action")], {"t1"}, id="one-flag"),
        pytest.param(
            [FlagFact("f1", "t1", "wrong_action"), FlagFact("f2", "t1", "other", retracts="f1")],
            set(),
            id="retracted",
        ),
        pytest.param(
            [
                FlagFact("f1", "t1", "wrong_action"),
                FlagFact("f2", "t1", "voice"),
                FlagFact("f3", "t1", "other", retracts="f1"),
            ],
            {"t1"},
            id="one-of-two-retracted",
        ),
        pytest.param(
            [FlagFact("f2", "t2", "other", retracts="f9")],
            set(),
            id="retraction-alone-flags-nothing",
        ),
    ],
)
def test_flagged_turn_ids(flags: list[FlagFact], expected: set[str]) -> None:
    assert flagged_turn_ids(flags) == frozenset(expected)


# --- Percentiles -------------------------------------------------------------------------------

_TEN = [15, 20, 35, 40, 50, 55, 60, 70, 80, 95]


@pytest.mark.parametrize(
    ("values", "p", "expected"),
    [
        # Nearest rank: the value at ordinal ceil(p / 100 * n) of the sorted values.
        pytest.param([15, 20, 35, 40, 50], 5, 15, id="p5-of-5-rank-1"),
        pytest.param([15, 20, 35, 40, 50], 30, 20, id="p30-of-5-rank-2"),
        pytest.param([15, 20, 35, 40, 50], 40, 20, id="p40-of-5-rank-2"),
        pytest.param([15, 20, 35, 40, 50], 50, 35, id="p50-of-5-rank-3"),
        pytest.param([15, 20, 35, 40, 50], 100, 50, id="p100-of-5-rank-5"),
        pytest.param(_TEN, 50, 50, id="median-of-10-rank-5"),
        pytest.param(_TEN, 90, 80, id="p90-of-10-rank-9"),
        pytest.param(_TEN, 91, 95, id="p91-of-10-rank-10"),
        pytest.param([3, 1, 2], 50, 2, id="unsorted-input"),
        pytest.param([7], 90, 7, id="single-value"),
        pytest.param(list(range(1, 1001)), 99.9, 999, id="fractional-p-exact-rank"),
        pytest.param([4, 9], 0, 4, id="p0-is-minimum"),
    ],
)
def test_nearest_rank_percentile(values: list[float], p: float, expected: float) -> None:
    assert percentile(values, p) == expected


@pytest.mark.parametrize(
    ("values", "p"),
    [
        pytest.param([], 50, id="empty"),
        pytest.param([1, 2], -1, id="negative-p"),
        pytest.param([1, 2], 101, id="p-above-100"),
    ],
)
def test_percentile_rejects_invalid_input(values: list[float], p: float) -> None:
    with pytest.raises(ValueError):
        percentile(values, p)
