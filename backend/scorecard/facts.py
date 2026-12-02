"""The facts the scorecard rules read: one frozen value per stored row the rules need.

These are the rules' own types, not the telemetry records, so the rules depend on no store and
no capture code. The query layer maps rows to them; tests build them directly.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

DEFAULT_SITTING_MINUTES = 240


@dataclass(frozen=True, slots=True)
class ActionFact:
    """One capability call a turn made (a `tool_outcomes` row).

    Attributes:
        tool: The tool name, for example `"lights.power"`.
        capability: The capability that owns the tool, the request's domain (`"lights"`).
        status: The outcome status; anything but `"ok"` fails the request.
        effect_unknown: True when the call's effect could not be confirmed.
        target: What the call acted on (a light group, a search query), None when the tool has
            no target.
        operation: What the call did to the target (`"on"`, `"off"`, `"pause"`, `"resume"`),
            None when the tool has one operation. A repeat is the same tool, target and
            operation; reversals are read from the operation.
    """

    tool: str
    capability: str
    status: str
    effect_unknown: bool = False
    target: str | None = None
    operation: str | None = None


@dataclass(frozen=True, slots=True)
class TurnFact:
    """One finished turn (a `turn_telemetry` row with its request text and actions).

    Attributes:
        turn_id: The wire turn id.
        endpoint: The endpoint the turn arrived on; the retry rule compares turns per endpoint.
        origin: `"real"` for Raj's own use; any other origin is never a real turn.
        modality: `"voice"` or `"text"`.
        outcome: The capture's outcome (`completed`, `interrupted`, `superseded`, `error`,
            `refused_yielded`, `refused_no_model`, `merged` or `held_cancelled`).
        started_at: When the turn started; sitting membership is read from it.
        speech_end_at: When Raj's speech ended (for a typed turn, when it was sent).
        reply_end_at: When her reply ended; the 60 s window opens here.
        text: The request text.
        actions: The capability calls the turn made, in call order.
        name_only_wake: True when the turn was a wake with no request after it.
        flagged: True when Raj has an unretracted flag on the turn (see `flagged_turn_ids`).
        played_words: Words of her reply that were played, B9's measure.
    """

    turn_id: str
    endpoint: str
    origin: str
    modality: str
    outcome: str
    started_at: datetime
    speech_end_at: datetime
    reply_end_at: datetime
    text: str
    actions: tuple[ActionFact, ...] = ()
    name_only_wake: bool = False
    flagged: bool = False
    played_words: int = 0


@dataclass(frozen=True, slots=True)
class SittingEvent:
    """One `sitting_events` row: a test sitting starting or stopping.

    Attributes:
        at: When the event was recorded.
        action: `"start"` or `"stop"`.
        sitting_id: Pairs a stop with its start.
        endpoint: The one endpoint the sitting covers, None for every endpoint. Read from the
            `start` event.
        max_minutes: The longest the sitting lasts, so a forgotten stop cannot exclude every
            later turn. Read from the `start` event.
    """

    at: datetime
    action: Literal["start", "stop"]
    sitting_id: str
    endpoint: str | None = None
    max_minutes: int = DEFAULT_SITTING_MINUTES


@dataclass(frozen=True, slots=True)
class FlagFact:
    """One `turn_flags` row.

    Attributes:
        flag_id: The flag's id.
        turn_id: The flagged turn.
        reason: The flag reason (`wrong_action`, `wrong_words`, `unasked`, ...).
        retracts: The id of an earlier flag this row withdraws, None for a new flag.
    """

    flag_id: str
    turn_id: str
    reason: str
    retracts: str | None = None
