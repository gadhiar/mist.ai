"""The turn rules every scorecard line is recomputed from (plan mist-daily-scorecard, A2).

Pure functions over the frozen facts in `facts`: no I/O, no clock. Every verdict a line shows
names `RULES_VERSION`, so a changed rule is visible and recomputes history on read. Bump it on
any change to a rule, a phrase list or a threshold here or in `leak`.
"""

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
from typing import Literal

from .facts import DEFAULT_SITTING_MINUTES, ActionFact, FlagFact, SittingEvent, TurnFact

RULES_VERSION = "1"

__all__ = [
    "DEFAULT_SITTING_MINUTES",
    "RULES_VERSION",
    "RetryVerdict",
    "SittingInterval",
    "TurnClass",
    "flagged_turn_ids",
    "in_reply_length_sample",
    "is_depth_request",
    "is_real_turn",
    "jaccard",
    "percentile",
    "retry_verdicts",
    "sitting_intervals",
    "turn_class",
]

TurnClass = Literal["command", "question", "chat"]

REAL_ORIGIN = "real"
# Outcomes that carry no request of their own: a held turn cancelled before it sent anything, and
# a kept turn whose words were counted in the turn that carried them.
NO_REQUEST_OUTCOMES = frozenset({"held_cancelled", "merged"})

RETRY_WINDOW = timedelta(seconds=60)
MISSED_CALL_JACCARD = 0.5

INTERROGATIVE_WORDS = frozenset(
    {"what", "when", "where", "who", "whom", "whose", "why", "which", "how"}
)
DEPTH_PHRASES = (
    ("tell", "me", "more"),
    ("explain",),
    ("in", "detail"),
    ("go", "on"),
    ("walk", "me", "through"),
)
CORRECTION_CUES = (
    ("no",),
    ("not", "that"),
    ("i", "said"),
    ("wrong",),
    ("stop", "that"),
)


@dataclass(frozen=True, slots=True)
class _Reversal:
    """A second call that undoes a first; `None` for the first operation matches any."""

    first_tool: str
    first_operation: str | None
    second_tool: str
    second_operation: str
    same_target: bool


REVERSALS = (
    _Reversal("lights.power", "on", "lights.power", "off", same_target=True),
    _Reversal("music.play", None, "music.control", "pause", same_target=False),
    _Reversal("music.control", "resume", "music.control", "pause", same_target=False),
)

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


@dataclass(frozen=True, slots=True)
class SittingInterval:
    """The span a test sitting excludes, `[start, end)`; `endpoint` None covers every endpoint."""

    sitting_id: str
    start: datetime
    end: datetime
    endpoint: str | None


@dataclass(frozen=True, slots=True)
class RetryVerdict:
    """Whether one capability request succeeded first time.

    Attributes:
        turn_id: The request's turn; for a missed call, the turn that made no call.
        domains: The capabilities of its calls, sorted; for a missed call, those of the call
            that followed it.
        failed: True when any reason holds.
        reasons: Which rules failed it, in rule order: `status`, `effect_unknown`, `flagged`,
            `repeat`, `reversal`, `correction`, or `missed_call` alone.
        next_turn_id: The next turn on the endpoint when it fell inside the 60 s window.
    """

    turn_id: str
    domains: tuple[str, ...]
    failed: bool
    reasons: tuple[str, ...]
    next_turn_id: str | None


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("’", "'"))


def _holds_phrase(words: Sequence[str], phrase: Sequence[str]) -> bool:
    size = len(phrase)
    return any(tuple(words[i : i + size]) == tuple(phrase) for i in range(len(words) - size + 1))


def sitting_intervals(events: Iterable[SittingEvent]) -> tuple[SittingInterval, ...]:
    """Each sitting's interval, sorted by start.

    A sitting runs from its first `start` to its first `stop` at or after it, and never past
    `start + max_minutes`, so a forgotten stop cannot exclude every later turn. A `stop` with
    no `start` is ignored.
    """
    by_sitting: dict[str, list[SittingEvent]] = defaultdict(list)
    for event in events:
        by_sitting[event.sitting_id].append(event)
    intervals = []
    for sitting_id, rows in by_sitting.items():
        starts = sorted((e for e in rows if e.action == "start"), key=lambda e: e.at)
        if not starts:
            continue
        start = starts[0]
        end = start.at + timedelta(minutes=start.max_minutes)
        stops = sorted(e.at for e in rows if e.action == "stop" and e.at >= start.at)
        if stops:
            end = min(end, stops[0])
        intervals.append(SittingInterval(sitting_id, start.at, end, start.endpoint))
    return tuple(sorted(intervals, key=lambda i: (i.start, i.sitting_id)))


def _in_sitting(turn: TurnFact, sittings: Iterable[SittingInterval]) -> bool:
    return any(
        s.start <= turn.started_at < s.end and s.endpoint in (None, turn.endpoint) for s in sittings
    )


def _has_own_request(turn: TurnFact) -> bool:
    return turn.outcome not in NO_REQUEST_OUTCOMES and not turn.name_only_wake


def is_real_turn(turn: TurnFact, sittings: Iterable[SittingInterval]) -> bool:
    """Whether a turn counts as Raj's real use.

    Origin `real`, outside every sitting covering its endpoint, not a name-only wake, and not
    `held_cancelled` or `merged`.
    """
    return turn.origin == REAL_ORIGIN and _has_own_request(turn) and not _in_sitting(turn, sittings)


def is_depth_request(text: str) -> bool:
    """Whether the request asks for a long answer, which B9 does not hold against her."""
    words = _words(text)
    return any(_holds_phrase(words, phrase) for phrase in DEPTH_PHRASES)


def in_reply_length_sample(turn: TurnFact, sittings: Iterable[SittingInterval]) -> bool:
    """Whether a turn's reply counts toward B9: a real voice turn that is not a depth request."""
    return (
        turn.modality == "voice"
        and is_real_turn(turn, sittings)
        and not is_depth_request(turn.text)
    )


def turn_class(turn: TurnFact, *, missed_call: bool = False) -> TurnClass:
    """The turn's class for B9 and the review sample.

    `command` for a capability action or a missed call, `question` for a turn that opens with an
    interrogative word or holds `?`, `chat` otherwise.
    """
    if turn.actions or missed_call:
        return "command"
    words = _words(turn.text)
    if "?" in turn.text or (words and words[0].split("'")[0] in INTERROGATIVE_WORDS):
        return "question"
    return "chat"


def jaccard(first: str, second: str) -> float:
    """Word-set Jaccard similarity of two utterances, case and punctuation ignored.

    Two utterances with no words between them score 0, so they are never a missed call.
    """
    a, b = set(_words(first)), set(_words(second))
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _repeats(first: ActionFact, second: ActionFact) -> bool:
    # Same tool and target, and the same operation: otherwise `lights.power` off after on would
    # be a repeat, and the reversal rule could never be the reason.
    return (first.tool, first.target, first.operation) == (
        second.tool,
        second.target,
        second.operation,
    )


def _reverses(first: ActionFact, second: ActionFact) -> bool:
    return any(
        first.tool == r.first_tool
        and r.first_operation in (None, first.operation)
        and second.tool == r.second_tool
        and second.operation == r.second_operation
        and (not r.same_target or first.target == second.target)
        for r in REVERSALS
    )


def _opens_with_correction(text: str) -> bool:
    words = _words(text)
    return any(tuple(words[: len(cue)]) == cue for cue in CORRECTION_CUES)


def _domains(actions: Iterable[ActionFact]) -> tuple[str, ...]:
    return tuple(sorted({action.capability for action in actions}))


def _request_reasons(turn: TurnFact, follow: TurnFact | None) -> tuple[str, ...]:
    reasons = []
    if any(action.status != "ok" for action in turn.actions):
        reasons.append("status")
    if any(action.effect_unknown for action in turn.actions):
        reasons.append("effect_unknown")
    if turn.flagged:
        reasons.append("flagged")
    if follow is not None:
        pairs = [(a, b) for a in turn.actions for b in follow.actions]
        if any(_repeats(a, b) for a, b in pairs):
            reasons.append("repeat")
        if any(_reverses(a, b) for a, b in pairs):
            reasons.append("reversal")
        if _opens_with_correction(follow.text):
            reasons.append("correction")
    return tuple(reasons)


def retry_verdicts(turns: Iterable[TurnFact]) -> tuple[RetryVerdict, ...]:
    """One verdict per capability request and per missed call, in speech order.

    The next turn is the following turn on the same endpoint, skipping turns with no request of
    their own; it counts when its speech ends within 60 s of this turn's reply ending. Pass the
    turns a line counts (real turns, as a rule): sittings and origins are the caller's filter.
    """
    by_endpoint: dict[str, list[TurnFact]] = defaultdict(list)
    for turn in turns:
        if _has_own_request(turn):
            by_endpoint[turn.endpoint].append(turn)
    verdicts = []
    for endpoint_turns in by_endpoint.values():
        endpoint_turns.sort(key=lambda t: (t.speech_end_at, t.turn_id))
        for index, turn in enumerate(endpoint_turns):
            follow = endpoint_turns[index + 1] if index + 1 < len(endpoint_turns) else None
            if follow is not None and follow.speech_end_at - turn.reply_end_at > RETRY_WINDOW:
                follow = None
            follow_id = follow.turn_id if follow is not None else None
            if turn.actions:
                reasons = _request_reasons(turn, follow)
                verdicts.append(
                    RetryVerdict(
                        turn.turn_id, _domains(turn.actions), bool(reasons), reasons, follow_id
                    )
                )
            elif (
                follow is not None
                and follow.actions
                and jaccard(turn.text, follow.text) >= MISSED_CALL_JACCARD
            ):
                verdicts.append(
                    RetryVerdict(
                        turn.turn_id, _domains(follow.actions), True, ("missed_call",), follow_id
                    )
                )
    by_turn = {turn.turn_id: turn for turns_ in by_endpoint.values() for turn in turns_}
    return tuple(sorted(verdicts, key=lambda v: (by_turn[v.turn_id].speech_end_at, v.turn_id)))


def flagged_turn_ids(flags: Iterable[FlagFact]) -> frozenset[str]:
    """The turns with at least one flag that no later row retracts."""
    rows = list(flags)
    retracted = {flag.retracts for flag in rows if flag.retracts is not None}
    return frozenset(
        flag.turn_id for flag in rows if flag.retracts is None and flag.flag_id not in retracted
    )


def percentile(values: Sequence[float], p: float) -> float:
    """The nearest-rank percentile: the value at ordinal `ceil(p / 100 * n)` of the sorted values.

    `p` 0 gives the minimum. The rank is computed from `p`'s decimal value, so 99.9 of 1000
    values is rank 999, not 1000 by float rounding.

    Raises:
        ValueError: `values` is empty or `p` is outside 0-100.
    """
    if not values:
        raise ValueError("percentile of no values")
    if not 0 <= p <= 100:
        raise ValueError(f"percentile {p} is outside 0-100")
    ordered = sorted(values)
    rank = math.ceil(Fraction(str(p)) * len(ordered) / 100)
    return ordered[max(rank, 1) - 1]
