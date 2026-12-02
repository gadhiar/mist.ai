"""The telemetry records, one frozen dataclass per row the scorecard stores.

Each insert record's fields are its table's columns, in `schema.sql`'s order and under the same
names, so `TelemetryWriter` derives its SQL from the fields and a column added later is a field
added here. The one rename is `ReviewSampleRecord.class_`, stored as `class`, because `class` is
a Python keyword. A table's set-once column (`disconnected_at`, `deleted_at`) is not an insert
field; `SessionClosed` sets `disconnected_at` and `ReplyClipDeleted` sets `deleted_at`.

Records carry plain values only: times are ISO-8601 UTC text, booleans are `bool`, and every
`*_json` field is JSON text the producer encoded. They do no validation of their own, because a
producer builds them on the turn path, where a raise must not break the turn; the schema's
NOT NULL and CHECK constraints refuse a malformed row at write time instead, and the writer
counts it.

Times are text rather than `datetime` so the stored value is exactly what the producer chose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TurnOutcome = Literal[
    "completed",
    "interrupted",
    "superseded",
    "error",
    "refused_yielded",
    "refused_no_model",
    "merged",
    "held_cancelled",
]
WakeSpotter = Literal["server", "endpoint", "followup"]
FlagSource = Literal["desktop", "device", "cli"]
FlagReason = Literal[
    "wrong_action", "wrong_words", "unasked", "voice", "timing", "other", "unspecified"
]
SittingAction = Literal["start", "stop"]
AttestationResult = Literal["pass", "fail", "value"]
RatingValue = Literal["natural", "off"]

# The values each Literal admits, in the order `schema.sql`'s CHECK lists them. Kept beside the
# Literals so a reader can validate input against them without the typing machinery; the schema
# test asserts that each set and its CHECK agree.
TURN_OUTCOMES: tuple[str, ...] = (
    "completed",
    "interrupted",
    "superseded",
    "error",
    "refused_yielded",
    "refused_no_model",
    "merged",
    "held_cancelled",
)
WAKE_SPOTTERS: tuple[str, ...] = ("server", "endpoint", "followup")
FLAG_SOURCES: tuple[str, ...] = ("desktop", "device", "cli")
FLAG_REASONS: tuple[str, ...] = (
    "wrong_action",
    "wrong_words",
    "unasked",
    "voice",
    "timing",
    "other",
    "unspecified",
)
SITTING_ACTIONS: tuple[str, ...] = ("start", "stop")
ATTESTATION_RESULTS: tuple[str, ...] = ("pass", "fail", "value")
RATING_VALUES: tuple[str, ...] = ("natural", "off")


@dataclass(frozen=True, slots=True)
class SessionOpened:
    """A WebSocket session connected: a `session_endpoints` row."""

    session_id: str
    endpoint: str
    endpoint_kind: str
    origin: str
    connected_at: str


@dataclass(frozen=True, slots=True)
class SessionClosed:
    """A session ended: sets its `session_endpoints.disconnected_at`, once."""

    session_id: str
    disconnected_at: str


@dataclass(frozen=True, slots=True)
class TurnRecord:
    """One resolved turn: a `turn_telemetry` row.

    `request_text` is set only when `event_id` is None, so the turn's words are kept once:
    in `conversation_turn_events` when the turn reached it, here otherwise. `cut_reason` is
    None unless the reply was cut, and `tts_engine` is None when nothing was synthesized.
    """

    turn_id: str
    event_id: str | None
    session_id: str
    endpoint: str
    endpoint_kind: str
    modality: str
    origin: str
    started_at: str
    ended_at: str
    outcome: TurnOutcome
    merged_into: str | None
    request_text: str | None
    gpu_state: str
    power_level: str
    tts_engine: str | None
    stamps_json: str
    metrics_json: str
    segments_json: str
    played_samples: int
    played_words: int
    cut_reason: str | None
    capture_version: int


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """One tool call in a turn: a `tool_outcomes` row, keyed by (`turn_id`, `call_id`)."""

    turn_id: str
    call_id: str
    tool: str
    capability: str | None
    status: str
    started_ms: int | None
    ended_ms: int | None
    effect_unknown: bool
    args_summary: str | None
    data_json: str | None


@dataclass(frozen=True, slots=True)
class WakeRecord:
    """One wake decision: a `wake_events` row."""

    wake_id: str
    at: str
    session_id: str
    endpoint: str
    spotter: WakeSpotter
    keyword: str | None
    score: float | None
    reference_score: float | None
    verifier_score: float | None
    outcome: str
    during_own_speech: bool
    wake_screen_ms: int | None
    turn_id: str | None


@dataclass(frozen=True, slots=True)
class BargeInRecord:
    """One barge-in verdict on a speaking turn: a `barge_in_events` row."""

    barge_id: str
    at: str
    session_id: str
    turn_id: str
    source: str
    verdict: str
    reaction_ms: int | None
    self_interruption: bool
    overlap_words: int


@dataclass(frozen=True, slots=True)
class UtteranceDropRecord:
    """An utterance that never became a turn: an `utterance_drops` row. It holds no text."""

    drop_id: str
    at: str
    session_id: str
    endpoint: str
    utterance_id: str | None
    reason: str
    gpu_state: str
    duration_ms: int | None


@dataclass(frozen=True, slots=True)
class FlagRecord:
    """A flag on a turn, or the retraction of one (`retracts` set): a `turn_flags` row."""

    flag_id: str
    at: str
    turn_id: str | None
    event_id: str | None
    source: FlagSource
    endpoint: str
    reason: FlagReason
    note: str | None
    retracts: str | None


@dataclass(frozen=True, slots=True)
class SittingRecord:
    """The start or stop of a tagged sitting: a `sitting_events` row."""

    id: str
    at: str
    action: SittingAction
    sitting_id: str
    label: str | None
    endpoint: str | None
    max_minutes: int | None
    source: str


@dataclass(frozen=True, slots=True)
class AttestationRecord:
    """A hand attestation of one bar-line row: a `bar_attestations` row."""

    id: str
    at: str
    line: str
    row: str
    result: AttestationResult
    value: float | None
    note: str | None
    source: str


@dataclass(frozen=True, slots=True)
class ReviewSampleRecord:
    """One turn drawn for the weekly review: a `review_samples` row.

    `class_` is stored in the column `class`.
    """

    sample_id: str
    iso_week: str
    drawn_at: str
    turn_id: str
    class_: str
    position: int
    seed: str
    rules_version: str


@dataclass(frozen=True, slots=True)
class ReviewRatingRecord:
    """A rating of a review sample: a `review_ratings` row. The latest per sample wins."""

    id: str
    at: str
    sample_id: str
    words: RatingValue
    voice: RatingValue
    timing: RatingValue
    note: str | None


@dataclass(frozen=True, slots=True)
class HostEventRecord:
    """A line from the host health watch's log: a `host_events` row."""

    id: str
    at: str
    kind: str
    service: str | None
    cause: str | None
    detail_json: str | None
    ingested_at: str


@dataclass(frozen=True, slots=True)
class GraphSizeSample:
    """A sample of how much she knows: a `graph_size_samples` row, keyed by `at`."""

    at: str
    graph_nodes: int | None
    vault_corpus_files: int | None
    label: str | None


@dataclass(frozen=True, slots=True)
class ReplyClipRecord:
    """A kept reply clip: a `reply_audio_clips` row. `path` is relative to the audio dir."""

    turn_id: str
    path: str
    sample_rate: int
    samples: int
    bytes: int
    created_at: str


@dataclass(frozen=True, slots=True)
class ReplyClipDeleted:
    """The sweeper removed a kept clip: sets its `reply_audio_clips.deleted_at`, once."""

    turn_id: str
    deleted_at: str


TelemetryRecord = (
    SessionOpened
    | SessionClosed
    | TurnRecord
    | ToolOutcome
    | WakeRecord
    | BargeInRecord
    | UtteranceDropRecord
    | FlagRecord
    | SittingRecord
    | AttestationRecord
    | ReviewSampleRecord
    | ReviewRatingRecord
    | HostEventRecord
    | GraphSizeSample
    | ReplyClipRecord
    | ReplyClipDeleted
)
