"""One turn's telemetry, gathered while the turn runs and submitted once when it is resolved.

The turn controller opens a `TurnCapture` for every turn it opens and feeds it what it already
computes: each synthesized chunk, each tool event it forwards to the client, and the cut. When
the turn ends (`_finish`) the controller freezes the capture with the turn's stamps and the
ledger's view of what was played. The record is submitted later than that when the turn is not
yet resolved there: a superseded turn kept for the merge is resolved when it is committed alone
(`superseded`) or when the next turn carries its words (`merged`), and a held turn cancelled
without trace is resolved as `held_cancelled`.

The capture never sends anything to the client, and nothing it does decides anything about the
turn. A `MistError` from a sink is logged and the turn goes on; any other error is a bug and
raises, which the strict fake sinks in the tests rely on.

Reply audio is buffered only while the reply audio sink is attached, so a detached sink costs
the turn no memory; at resolution the PCM is cut at the ledger's played-sample count and handed
to the sink once.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from backend.errors import MistError

from .records import TelemetryRecord, ToolOutcome, TurnOutcome, TurnRecord
from .sink import ReplyAudioSink, TelemetrySink

logger = logging.getLogger(__name__)

CAPTURE_VERSION = 1
"""Bumped when what a `TurnRecord` field means changes, so old rows can be read apart."""

TOOL_DATA_MAX_CHARS = 2048
"""The longest `data_json` kept; a larger payload is stored as None rather than cut mid-JSON."""

PCM16_BYTES = 2

_UNRESOLVED_OUTCOMES = ("merged", "held_cancelled")
"""Outcomes whose turn never reached the client: `keep` is called only when audio was sent."""


def utc_now() -> datetime:
    """The wall clock the capture stamps `started_at` and `ended_at` with."""
    return datetime.now(UTC)


def iso_utc(at: datetime) -> str:
    """ISO-8601 UTC text, with microseconds, as the telemetry tables store times."""
    return at.astimezone(UTC).isoformat(timespec="microseconds")


@dataclass(frozen=True, slots=True)
class CaptureSource:
    """Where a session's turns come from: its id, endpoint, endpoint kind and origin.

    `origin` is the process's session origin (`real`, `test`, `seed`), the one the event store
    records for the session, so a scorecard can leave out harness traffic.
    """

    session_id: str
    endpoint: str = "desktop"
    endpoint_kind: str = "desktop"
    origin: str = "real"


@dataclass(slots=True)
class _Segment:
    index: int
    text: str
    samples: int
    sent_at_ms: int  # session clock, when its first chunk went to the pacer
    first_sample: int  # its first sample within the reply's audio stream


@dataclass(slots=True)
class _Tool:
    call_id: str
    tool: str
    capability: str | None = None
    args_summary: str | None = None
    started_at_ms: int | None = None
    ended_at_ms: int | None = None
    status: str | None = None
    data_json: str | None = None


@dataclass(frozen=True, slots=True)
class _Frozen:
    """What the turn was when it ended; the resolution may come later."""

    ended_at: str
    stamps_json: str
    segments_json: str
    played_samples: int
    played_words: int
    recorded_samples: int
    sample_rate: int
    tts_engine: str | None
    tools: tuple[ToolOutcome, ...]


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _data_json(value: object) -> str | None:
    if not isinstance(value, Mapping):
        return None
    try:
        encoded = json.dumps(value, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return None
    return encoded if len(encoded) <= TOOL_DATA_MAX_CHARS else None


class TurnCapture:
    """One turn's telemetry, from its open to its resolution.

    Args:
        turn_id: The wire turn id.
        source: The session the turn belongs to.
        modality: `voice` or `text`, the turn's origin.
        request_text: The request's text, stored only if the turn reaches no event row.
        sink: Where the records go.
        reply_audio: Where the played PCM goes; buffered only while it is attached.
        gpu_state: Gaming mode's state, read once now.
        power_level: The power level, read once now.
        clock: The wall clock for `started_at` and `ended_at`.
    """

    def __init__(
        self,
        turn_id: str,
        *,
        source: CaptureSource,
        modality: str,
        request_text: str,
        sink: TelemetrySink,
        reply_audio: ReplyAudioSink,
        gpu_state: Callable[[], str],
        power_level: Callable[[], str],
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._turn_id = turn_id
        self._source = source
        self._modality = modality
        self._request_text = request_text
        self._sink = sink
        self._reply_audio = reply_audio
        self._clock = clock
        self._started_at = iso_utc(clock())
        self._gpu_state = gpu_state()
        self._power_level = str(power_level())
        self._pcm: bytearray | None = bytearray() if reply_audio.attached else None
        self._segments: dict[int, _Segment] = {}
        self._stream_samples = 0
        self._tools: dict[str, _Tool] = {}
        self._cut_reason: str | None = None
        self._cut_played: int | None = None
        self._effect_unknown = False
        self._frozen: _Frozen | None = None
        self._resolved = False

    @property
    def turn_id(self) -> str:
        """The wire turn id."""
        return self._turn_id

    @property
    def resolved(self) -> bool:
        """Whether the record has been submitted."""
        return self._resolved

    @property
    def buffered_bytes(self) -> int:
        """Bytes of reply PCM held for the reply audio sink; 0 while it is detached."""
        return 0 if self._pcm is None else len(self._pcm)

    # -- While the turn runs ------------------------------------------------------------------

    def note_chunk(self, index: int, text: str, pcm16: bytes, at_ms: int) -> None:
        """A synthesized chunk of segment `index` went to the pacer at `at_ms`."""
        samples = len(pcm16) // PCM16_BYTES
        segment = self._segments.get(index)
        if segment is None:
            segment = _Segment(index, text, 0, at_ms, self._stream_samples)
            self._segments[index] = segment
        segment.samples += samples
        self._stream_samples += samples
        if self._pcm is not None:
            self._pcm += pcm16

    def note_tool_event(self, payload: Mapping[str, object], at_ms: int) -> None:
        """A `tool_call_started` or `tool_call_completed` the controller forwarded."""
        kind = payload.get("type")
        call_id = str(payload.get("tool_call_id"))
        tool = self._tools.get(call_id)
        if tool is None:
            tool = _Tool(call_id=call_id, tool=str(payload.get("name")))
            self._tools[call_id] = tool
        capability = _text(payload.get("capability"))
        if capability is not None:
            tool.capability = capability
        if kind == "tool_call_started":
            tool.started_at_ms = at_ms
            tool.args_summary = _text(payload.get("args_summary"))
        elif kind == "tool_call_completed":
            tool.ended_at_ms = at_ms
            status = _text(payload.get("status"))
            if status is None:
                status = "ok" if payload.get("error") is None else "error"
            tool.status = status
            tool.data_json = _data_json(payload.get("data"))

    def note_tool_cancelled(self, call_id: str, at_ms: int) -> None:
        """The client was told an open tool call was cancelled, as the stream closed."""
        tool = self._tools.get(call_id)
        if tool is not None and tool.status is None:
            tool.status = "cancelled"
            tool.ended_at_ms = at_ms

    def note_cut(self, reason: str, played_samples: int) -> None:
        """The reply was cut for `reason`, with the ledger at `played_samples`; first cut wins."""
        if self._cut_reason is None:
            self._cut_reason = reason
            self._cut_played = played_samples

    def note_effect_unknown(self) -> None:
        """A dispatched tool outlived the cut's grace: its effect is not known."""
        self._effect_unknown = True

    # -- At the end -----------------------------------------------------------------------------

    def freeze(
        self,
        *,
        base_ms: int,
        stamps: Mapping[str, int],
        played_samples: int,
        recorded_samples: int,
        play_at_ms: Callable[[int], int],
        sample_rate: int,
        tts_engine: str | None,
    ) -> None:
        """Take what the turn was when it ended; a second call does nothing.

        Args:
            base_ms: The turn's base on the session clock, which its stamps count from.
            stamps: The turn's `turn_metrics` timings.
            played_samples: The ledger's played samples now; a cut's count is kept instead.
            recorded_samples: Samples the ledger recorded as queued to the client.
            play_at_ms: When a sample of the stream is scheduled to play, on the session clock.
            sample_rate: The TTS sample rate.
            tts_engine: The synthesizer's engine id; ignored when nothing was synthesized.
        """
        if self._frozen is not None:
            return
        played = self._cut_played if self._cut_played is not None else played_samples
        segments: list[dict[str, object]] = []
        played_words = 0
        for segment in sorted(self._segments.values(), key=lambda s: s.index):
            sent = segment.first_sample < recorded_samples
            fully_played = segment.first_sample + segment.samples <= played
            if fully_played:
                played_words += len(segment.text.split())
            segments.append(
                {
                    "i": segment.index,
                    "text": segment.text,
                    "samples": segment.samples,
                    "sent_ms": segment.sent_at_ms - base_ms,
                    "play_ms": play_at_ms(segment.first_sample) - base_ms if sent else None,
                    "played": fully_played,
                }
            )
        tools = tuple(self._tool_outcome(tool, base_ms) for tool in self._tools.values())
        self._frozen = _Frozen(
            ended_at=iso_utc(self._clock()),
            stamps_json=json.dumps(dict(stamps), sort_keys=True),
            segments_json=json.dumps(segments),
            played_samples=played,
            played_words=played_words,
            recorded_samples=recorded_samples,
            sample_rate=sample_rate,
            tts_engine=tts_engine if self._segments else None,
            tools=tools,
        )

    def _tool_outcome(self, tool: _Tool, base_ms: int) -> ToolOutcome:
        unfinished = tool.status is None or tool.status == "cancelled"
        return ToolOutcome(
            turn_id=self._turn_id,
            call_id=tool.call_id,
            tool=tool.tool,
            capability=tool.capability,
            status=tool.status or "cancelled",
            started_ms=None if tool.started_at_ms is None else tool.started_at_ms - base_ms,
            ended_ms=None if tool.ended_at_ms is None else tool.ended_at_ms - base_ms,
            effect_unknown=unfinished and self._effect_unknown,
            args_summary=tool.args_summary,
            data_json=tool.data_json,
        )

    def resolve(
        self,
        outcome: TurnOutcome,
        *,
        event_id: str | None,
        metrics: Mapping[str, object],
        merged_into: str | None = None,
    ) -> None:
        """Submit the turn's record, its tool outcomes and its played audio, once.

        Raises:
            RuntimeError: The capture was not frozen first; the controller freezes it at
                `_finish`, which every resolution follows.
        """
        if self._resolved:
            return
        frozen = self._frozen
        if frozen is None:
            raise RuntimeError(f"turn {self._turn_id}: resolved before it was frozen")
        self._resolved = True
        self._submit(
            TurnRecord(
                turn_id=self._turn_id,
                event_id=event_id,
                session_id=self._source.session_id,
                endpoint=self._source.endpoint,
                endpoint_kind=self._source.endpoint_kind,
                modality=self._modality,
                origin=self._source.origin,
                started_at=self._started_at,
                ended_at=frozen.ended_at,
                outcome=outcome,
                merged_into=merged_into,
                request_text=self._request_text if event_id is None else None,
                gpu_state=self._gpu_state,
                power_level=self._power_level,
                tts_engine=frozen.tts_engine,
                stamps_json=frozen.stamps_json,
                metrics_json=json.dumps(dict(metrics), sort_keys=True, default=str),
                segments_json=frozen.segments_json,
                played_samples=frozen.played_samples,
                played_words=frozen.played_words,
                cut_reason=self._cut_reason,
                capture_version=CAPTURE_VERSION,
            )
        )
        for tool in frozen.tools:
            self._submit(tool)
        self._keep_audio(outcome, frozen)

    def _keep_audio(self, outcome: TurnOutcome, frozen: _Frozen) -> None:
        pcm, self._pcm = self._pcm, None
        if not pcm:
            return
        if outcome in _UNRESOLVED_OUTCOMES and frozen.recorded_samples == 0:
            return
        played = frozen.played_samples
        try:
            self._reply_audio.keep(
                self._turn_id, bytes(pcm[: played * PCM16_BYTES]), frozen.sample_rate, played
            )
        except MistError as error:
            logger.warning("turn %s: reply audio not kept: %s", self._turn_id, type(error).__name__)

    def _submit(self, record: TelemetryRecord) -> None:
        try:
            self._sink.submit(record)
        except MistError as error:
            logger.warning(
                "turn %s: telemetry record %s dropped: %s",
                self._turn_id,
                type(record).__name__,
                type(error).__name__,
            )
