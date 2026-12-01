"""Event Store data models.

Dataclasses for conversation sessions and turn events. These map directly
to the SQLite tables in schema.sql. All timestamps are ISO-8601 strings
when serialized. Complex fields (context_window, retrieval_context,
tool_calls, llm_parameters) are JSON-serialized for storage.
"""

import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from backend.knowledge.version_stamps import ONTOLOGY_VERSION

TurnOutcome = Literal["completed", "interrupted", "superseded", "error"]
TurnModality = Literal["voice", "text"]

# Checked at construction because the event store is append-only: a misspelt outcome
# written once stays in the log for good, and every later reader would have to handle it.
TURN_OUTCOMES: frozenset[str] = frozenset({"completed", "interrupted", "superseded", "error"})
TURN_MODALITIES: frozenset[str] = frozenset({"voice", "text"})

# Who answered a turn. "capability": every tool call of the turn was a
# capability call; the session note leaves it out. Such a turn made at least
# one call. "model":
# everything else, the error backstop included. The memory writers read this
# through one predicate, `backend.extraction_backlog.eligibility.policy_skip_reason`.
AnsweredBy = Literal["model", "capability"]
ANSWERED_BY_VALUES: frozenset[str] = frozenset({"model", "capability"})


@dataclass
class ConversationSession:
    """Top-level conversation container.

    Maps to the conversation_sessions table. A session groups related
    turns and tracks lifecycle (start/end).
    """

    session_id: str
    started_at: datetime
    ended_at: datetime | None = None
    turn_count: int = 0
    input_modality: str = "voice"  # "voice", "text", "api"
    # R1.4 Task 3 added the `origin` column (schema.sql) and start_session's
    # write side; the read side was never wired up, so the column was
    # write-only -- readable only via raw SQL, not through this model or
    # get_session(). R1.4 Task 10 closes that: "real" | "test" | "seed".
    origin: str = "real"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict for SQLite insertion.

        Returns:
            Dict with string keys matching column names.
        """
        return {
            "session_id": self.session_id,
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "turn_count": self.turn_count,
            "input_modality": self.input_modality,
            "origin": self.origin,
        }

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "ConversationSession":
        """Deserialize from a SQLite row dict.

        Args:
            row: Dict from sqlite3.Row or cursor description mapping.

        Returns:
            ConversationSession instance.
        """
        return cls(
            session_id=row["session_id"],
            started_at=datetime.fromisoformat(row["started_at"]),
            ended_at=(datetime.fromisoformat(row["ended_at"]) if row.get("ended_at") else None),
            turn_count=row.get("turn_count", 0),
            input_modality=row.get("input_modality", "voice"),
            origin=row.get("origin", "real"),
        )


@dataclass
class ConversationTurnEvent:
    """Single conversation turn. Immutable after creation.

    Maps to the conversation_turn_events table. Contains the raw
    user utterance and system response, plus all context that was
    available at generation time: the LLM context window, retrieval
    context, tool calls, audio references, and model metadata.

    The event_id is assigned at append time by EventStore, not here.
    """

    session_id: str
    turn_index: int
    timestamp: datetime

    # Raw conversation data -- NEVER changes after creation
    user_utterance: str
    system_response: str

    # Context window (what the LLM actually saw)
    context_window: list[dict[str, str]] | None = None

    # RAG context (what retrieval injected)
    retrieval_context: dict[str, Any] | None = None

    # Tool usage: one entry per call, in call order:
    #   {"name": str, "args": dict, "kind": "knowledge" | "capability",
    #    "actions": [{"tool": str, "capability": str, "status": str, "args": str}],
    #    "effect_unknown": true}
    # `actions` is on capability entries only: one per record the call produced, `args`
    # being the record's redacted `args_summary`. `use_tool` records its inner tool,
    # `confirmation.decide` what its yes ran (a no, nothing), `find_tools` nothing, and a
    # call past the round limit nothing. `effect_unknown` is on an entry still running at
    # commit, which carries no `actions`.
    tool_calls: list[dict[str, Any]] | None = None

    # Audio reference
    audio_hash: str | None = None
    audio_format: str | None = None
    audio_duration_ms: int | None = None
    audio_sample_rate: int | None = None

    # Model metadata
    stt_model: str | None = None
    tts_model: str | None = None
    llm_model: str | None = None
    llm_parameters: dict[str, Any] | None = None

    # Versioning -- derived, never restated (see backend.knowledge.version_stamps).
    ontology_version: str = ONTOLOGY_VERSION

    # Turn outcome (MIS-127). `system_response` is what the conversation keeps as said; on
    # an interrupted voice turn that is the part the user heard, while `generated_response`
    # keeps the full text the LLM produced. None means not recorded, which is every turn
    # logged before these fields existed.
    turn_outcome: TurnOutcome | None = None
    generated_response: str | None = None
    turn_modality: TurnModality | None = None

    # None: recorded before the field existed, which reads as "model".
    answered_by: AnsweredBy | None = None

    # Assigned by EventStore.append_turn(), not by caller
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __post_init__(self) -> None:
        """Refuse an unknown outcome, modality or `answered_by` before it can reach the log.

        Checked at construction, so a misspelt value fails where it is written
        rather than being stored and read later: an unknown `answered_by` would
        otherwise read as a model turn.

        Raises:
            ValueError: If `turn_outcome`, `turn_modality` or `answered_by` is set to a
                value outside `TURN_OUTCOMES`, `TURN_MODALITIES` or `ANSWERED_BY_VALUES`.
        """
        if self.turn_outcome is not None and self.turn_outcome not in TURN_OUTCOMES:
            raise ValueError(
                f"turn_outcome must be one of {sorted(TURN_OUTCOMES)} or None, "
                f"got {self.turn_outcome!r}"
            )
        if self.turn_modality is not None and self.turn_modality not in TURN_MODALITIES:
            raise ValueError(
                f"turn_modality must be one of {sorted(TURN_MODALITIES)} or None, "
                f"got {self.turn_modality!r}"
            )
        if self.answered_by is not None and self.answered_by not in ANSWERED_BY_VALUES:
            raise ValueError(
                f"unknown answered_by {self.answered_by!r}; "
                f"expected one of {sorted(ANSWERED_BY_VALUES)} or None"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict for SQLite insertion.

        JSON-encodes complex fields. Converts datetime to ISO-8601 string.

        `timestamp` is normalised to UTC first, and that is load-bearing rather
        than tidiness. SQLite compares TEXT lexicographically, and
        `get_all_turns_for_reextraction` orders the REPLAY by this column -- so
        lexicographic order equals chronological order only while every stored
        value carries the same offset. `2026-01-01T10:00:00+05:00` (05:00Z) sorts
        after `2026-01-01T06:00:00+00:00` (06:00Z) as a string while being earlier
        as an instant, so one mixed-offset writer silently misorders a rebuild --
        and replay order decides dedup outcomes
        (`EntityDeduplicator._find_existing` in curation/deduplication.py).

        Every caller happens to pass UTC today (`datetime.now(UTC)` on the live
        path; `load_hydration_clock` normalises and refuses naive values). That is
        a property of the CALLERS. Normalising here makes the canonical stored
        format a property of the STORE, so the ordering's correctness does not
        depend on auditing writers. MIS-138.

        Naive datetimes are left alone deliberately: `astimezone` on a naive value
        assumes system-local time, which would invent an offset. The hydration
        clock already refuses naive values at the boundary that matters.

        Returns:
            Dict with string keys matching column names.
        """
        stamp = self.timestamp
        if stamp.tzinfo is not None:
            stamp = stamp.astimezone(UTC)
        return {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "timestamp": stamp.isoformat(),
            "user_utterance": self.user_utterance,
            "system_response": self.system_response,
            "context_window": (
                json.dumps(self.context_window) if self.context_window is not None else None
            ),
            "retrieval_context": (
                json.dumps(self.retrieval_context) if self.retrieval_context is not None else None
            ),
            "tool_calls": (json.dumps(self.tool_calls) if self.tool_calls is not None else None),
            "audio_hash": self.audio_hash,
            "audio_format": self.audio_format,
            "audio_duration_ms": self.audio_duration_ms,
            "audio_sample_rate": self.audio_sample_rate,
            "stt_model": self.stt_model,
            "tts_model": self.tts_model,
            "llm_model": self.llm_model,
            "llm_parameters": (
                json.dumps(self.llm_parameters) if self.llm_parameters is not None else None
            ),
            "ontology_version": self.ontology_version,
            "turn_outcome": self.turn_outcome,
            "generated_response": self.generated_response,
            "turn_modality": self.turn_modality,
            "answered_by": self.answered_by,
        }

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "ConversationTurnEvent":
        """Deserialize from a SQLite row dict.

        JSON-decodes complex fields. Parses ISO-8601 timestamps.

        Args:
            row: Dict from sqlite3.Row or cursor description mapping.

        Returns:
            ConversationTurnEvent instance.
        """

        def _parse_json(value: str | None) -> Any:
            """Parse JSON string, returning None if input is None or invalid."""
            if value is None:
                return None
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError):
                return None

        return cls(
            event_id=row["event_id"],
            session_id=row["session_id"],
            turn_index=row["turn_index"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            user_utterance=row["user_utterance"],
            system_response=row["system_response"],
            context_window=_parse_json(row.get("context_window")),
            retrieval_context=_parse_json(row.get("retrieval_context")),
            tool_calls=_parse_json(row.get("tool_calls")),
            audio_hash=row.get("audio_hash"),
            audio_format=row.get("audio_format"),
            audio_duration_ms=row.get("audio_duration_ms"),
            audio_sample_rate=row.get("audio_sample_rate"),
            stt_model=row.get("stt_model"),
            tts_model=row.get("tts_model"),
            llm_model=row.get("llm_model"),
            llm_parameters=_parse_json(row.get("llm_parameters")),
            ontology_version=row.get("ontology_version", ONTOLOGY_VERSION),
            turn_outcome=row.get("turn_outcome"),
            generated_response=row.get("generated_response"),
            turn_modality=row.get("turn_modality"),
            answered_by=row.get("answered_by"),
        )


@dataclass(frozen=True, slots=True)
class SessionSpan:
    """When one logged session ran, and what its note's path is derived from.

    The memory read path picks the sessions a phrase such as "yesterday" names by these
    times, which the event store holds exactly, and finds each session's vault note by the
    path derivation startup catch-up already relies on.

    Attributes:
        session_id: The session id, which is also the chat layer's.
        started: Its first turn's time, aware UTC.
        ended: `ended_at` once the session is ended, else its last turn's time, aware UTC.
            Only `clear_session` ends a session, so most sessions have no `ended_at`.
        first_utterance: The user's words in the lowest `turn_index` turn.
        first_day: `str(timestamp)[:10]` of that turn's stored row, the UTC day catch-up
            passes to the note path derivation (`session_catchup.py`), so a path derived from
            it is the path the note was written under.
    """

    session_id: str
    started: datetime
    ended: datetime
    first_utterance: str
    first_day: str

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "SessionSpan":
        """Build a span from one row of `EventStore`'s span query.

        The row has `session_id`, `started`, `ended`, `first_utterance` and `first_stamp`, the
        first logged turn's stored timestamp. A stored time with no offset is read as UTC, the
        zone every writer stores in.
        """

        def utc(value: str) -> datetime:
            parsed = datetime.fromisoformat(value)
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=UTC)
            return parsed.astimezone(UTC)

        return cls(
            session_id=row["session_id"],
            started=utc(row["started"]),
            ended=utc(row["ended"]),
            first_utterance=row["first_utterance"],
            first_day=str(row["first_stamp"])[:10],
        )


@dataclass(frozen=True, slots=True)
class CapabilityAction:
    """One capability action a turn recorded, as MIST's skill fold reads it.

    Read from a turn's `tool_calls` (`EventStore.list_capability_actions`): one
    per record in a capability entry's `actions`. The row already names the
    inner tool for `use_tool` and what a yes to `confirmation.decide` ran, so
    `tool` is the tool that acted, never the meta-tool. The turn's position
    (`timestamp`, `session_id`, `turn_index`) travels with it because the fold
    dates each skill by its turns, never by the wall clock.

    Attributes:
        timestamp: The turn's stored timestamp, UTC ISO-8601.
        session_id: The turn's session.
        turn_index: The turn's index in its session.
        tool: The tool that ran, e.g. "alarms.set".
        capability: The name of the capability that owns `tool`.
        status: The `OutcomeStatus` value the action recorded. A call past the
            turn's tool round limit records no action (`_record_not_run` gives
            its entry `actions: []`), so its "not_run" is never a status here.
    """

    timestamp: str
    session_id: str
    turn_index: int
    tool: str
    capability: str
    status: str
