"""The music provider seam: what `MusicCapability` needs from whatever plays the music.

The model sees the music tools' text, which is frozen: an adapter trains on it, and the gate
measures it. Everything behind this protocol may change without a re-gate, so a provider
(Spotify Connect today, a Sonos room later, or both merged) adds no text the model reads. A
provider raises `MusicPlayerError` with one of its reasons, and the capability turns each
reason into its own result.

Search is not part of the seam: it stays on the Spotify Web API behind every provider.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .spotify_api import PlayableItem, SearchItem


@dataclass(frozen=True, slots=True)
class Speaker:
    """A place music plays, under the name the model and the user use.

    Attributes:
        name: "Living Room" (a Sonos room), "desktop" (a Spotify Connect device).
        area: The room it plays in, matched to a room endpoint's area; None if none.
    """

    name: str
    area: str | None


@dataclass(frozen=True, slots=True)
class PlayerState:
    """The speaker playing now, or the last one that played."""

    speaker: Speaker
    is_playing: bool
    item: PlayableItem | None
    volume_pct: int | None
    progress_ms: int | None


class MusicPlayers(Protocol):
    """What `MusicCapability` needs from whatever plays the music.

    Every method but `speakers` may raise `MusicPlayerError`. A method that takes a
    `Speaker | None` acts on the speaker `state()` names when given None.
    """

    async def start(self) -> None:
        """Start reading the speaker list; return without waiting for it."""

    async def stop(self) -> None:
        """Release anything held."""

    def speakers(self) -> tuple[Speaker, ...]:
        """The speakers from the last read, in memory, no I/O; empty before the first read."""

    async def refresh(self) -> tuple[Speaker, ...]:
        """Read the speaker list now and return it."""

    async def state(self) -> PlayerState | None:
        """The speaker playing now, else the last one that played; None when none has."""

    async def play(self, speaker: Speaker, item: SearchItem) -> None:
        """Play `item` (a track, or an album, playlist or artist) there."""

    async def resume(self, speaker: Speaker | None) -> None:
        """Resume what was paused."""

    async def pause(self, speaker: Speaker | None) -> None:
        """Pause."""

    async def next(self, speaker: Speaker | None) -> None:
        """Skip to the next track."""

    async def previous(self, speaker: Speaker | None) -> None:
        """Go back to the previous track."""

    async def set_volume(self, speaker: Speaker | None, level_pct: int) -> None:
        """Set the volume, 0 to 100; `None` is the speaker `state()` names."""
