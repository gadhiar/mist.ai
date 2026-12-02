"""Where producers hand telemetry: the sink protocols and their Null objects.

A producer takes these protocols rather than `TelemetryWriter`, so a test can pass a fake, and
a run with telemetry off can pass `NullTelemetrySink`, without either touching the store.
"""

from __future__ import annotations

from typing import Protocol

from .records import TelemetryRecord
from .writer import TelemetryUnavailableError


class TelemetrySink(Protocol):
    """Takes telemetry records, on the capture path or the API path."""

    def submit(self, record: TelemetryRecord) -> None:
        """Hand over a capture record; never blocks, never raises.

        A record the sink cannot keep is dropped and counted, because capture runs on the
        turn path and must cost the turn nothing.
        """
        ...

    async def write_now(self, record: TelemetryRecord) -> None:
        """Store an API record (flag, sitting, rating, attestation) before returning.

        Raises:
            TelemetryUnavailableError: The row was not stored, so the caller can tell the user.
        """
        ...


class NullTelemetrySink:
    """The sink when telemetry is off: capture records vanish, and API writes are refused."""

    __slots__ = ()

    def submit(self, record: TelemetryRecord) -> None:
        """Discard the record."""
        return None

    async def write_now(self, record: TelemetryRecord) -> None:
        """Refuse the write, because returning would tell the caller the row was stored.

        Raises:
            TelemetryUnavailableError: Always.
        """
        raise TelemetryUnavailableError("telemetry is off; nothing was stored")


class ReplyAudioSink(Protocol):
    """Takes the PCM of a reply as it was played.

    The capture buffers a reply's PCM only while `attached` is True, so a detached sink costs
    the turn no memory.
    """

    attached: bool

    def keep(self, turn_id: str, pcm16: bytes, sample_rate: int, played_samples: int) -> None:
        """Take 16-bit mono PCM already cut at `played_samples`; never blocks, never raises."""
        ...


class NullReplyAudioSink:
    """No reply audio is kept: `attached` is False, so the capture buffers no PCM."""

    __slots__ = ()

    attached = False

    def keep(self, turn_id: str, pcm16: bytes, sample_rate: int, played_samples: int) -> None:
        """Discard the clip."""
        return None
