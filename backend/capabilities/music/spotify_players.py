"""`SpotifyConnectPlayers`: the account's Spotify Connect devices as `MusicPlayers`.

Each device Spotify lets MIST target (one with an id) is a speaker, with no area: Spotify does
not know which room a device is in. A call on a named speaker moves playback there first when
that device is not the active one, because Spotify plays on the active device only; a call
with no speaker goes to whatever device is active.

Every `SpotifyError` leaves here as a `MusicPlayerError`, chained to it: `no_active_device`
becomes `no_active_player`, the outage and rate-limit reasons keep their words, and every
failure without a more exact reason is `rejected`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

from backend.errors import MusicPlayerError, SpotifyApiError, SpotifyAuthError, SpotifyError

from .players import PlayerState, Speaker
from .spotify_api import SearchItem, SpotifyApi, SpotifyDevice, SpotifyRateLimitedError

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Spotify's reasons that a `MusicPlayerError` keeps word for word.
_KEPT_REASONS = frozenset({"unreachable", "premium_required"})


def music_player_error(exc: SpotifyError) -> MusicPlayerError:
    """Return the `MusicPlayerError` a Spotify failure means; the caller chains it."""
    if isinstance(exc, SpotifyAuthError):
        return MusicPlayerError("not_authorized")
    if isinstance(exc, SpotifyRateLimitedError):
        return MusicPlayerError("rate_limited", retry_after_s=exc.retry_after_s)
    if isinstance(exc, SpotifyApiError):
        if exc.reason == "no_active_device":
            return MusicPlayerError("no_active_player")
        if exc.reason in _KEPT_REASONS:
            return MusicPlayerError(exc.reason)
    return MusicPlayerError("rejected")


class SpotifyConnectPlayers:
    """Plays and controls music on the account's Spotify Connect devices.

    Args:
        api: The Web API client; the caller owns its HTTP client.
    """

    def __init__(self, api: SpotifyApi) -> None:
        self._api = api
        self._speakers: tuple[Speaker, ...] = ()
        self._first_read: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start reading the device list in the background; a failed read leaves it empty."""
        if self._first_read is None:
            self._first_read = asyncio.create_task(self._read_quietly())

    async def stop(self) -> None:
        """Cancel the first read if it is still running."""
        task, self._first_read = self._first_read, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def speakers(self) -> tuple[Speaker, ...]:
        """Return the devices with an id from the last read, in Spotify's order."""
        return self._speakers

    async def refresh(self) -> tuple[Speaker, ...]:
        """Read the device list now, keep it, and return it."""
        devices = await self._spotify(self._api.devices)
        self._speakers = tuple(Speaker(name=d.name, area=None) for d in devices if d.id is not None)
        return self._speakers

    async def state(self) -> PlayerState | None:
        """Return the player's device and what it plays; None when Spotify reports none."""
        player = await self._spotify(self._api.playback_state)
        if player is None or player.device is None:
            return None
        return PlayerState(
            speaker=Speaker(name=player.device.name, area=None),
            is_playing=player.is_playing,
            item=player.item,
            volume_pct=player.device.volume_percent,
            progress_ms=player.progress_ms,
        )

    async def play(self, speaker: Speaker, item: SearchItem) -> None:
        """Play a track by its uri, or an album, playlist or artist as a context, there."""
        device_id = await self._activate(speaker)
        if item.kind == "track":
            await self._spotify(lambda: self._api.play(uris=[item.uri], device_id=device_id))
        else:
            await self._spotify(lambda: self._api.play(context_uri=item.uri, device_id=device_id))

    async def resume(self, speaker: Speaker | None) -> None:
        """Resume playback; Spotify's play with no body resumes."""
        device_id = await self._activate(speaker)
        await self._spotify(lambda: self._api.play(device_id=device_id))

    async def pause(self, speaker: Speaker | None) -> None:
        """Pause playback."""
        device_id = await self._activate(speaker)
        await self._spotify(lambda: self._api.pause(device_id=device_id))

    async def next(self, speaker: Speaker | None) -> None:
        """Skip to the next track."""
        device_id = await self._activate(speaker)
        await self._spotify(lambda: self._api.next(device_id=device_id))

    async def previous(self, speaker: Speaker | None) -> None:
        """Go back to the previous track."""
        device_id = await self._activate(speaker)
        await self._spotify(lambda: self._api.previous(device_id=device_id))

    async def set_volume(self, speaker: Speaker | None, level_pct: int) -> None:
        """Set the volume, 0 to 100."""
        device_id = await self._activate(speaker)
        await self._spotify(lambda: self._api.set_volume(level_pct, device_id=device_id))

    # -- Devices -----------------------------------------------------------------------------

    async def _activate(self, speaker: Speaker | None) -> str | None:
        """Return the device id a call goes to, moving playback there first if it is idle.

        None, for no speaker, leaves the call on the active device.

        Raises:
            MusicPlayerError: `unknown_speaker` when no targetable device has the speaker's
                name, or the reason the device list or the transfer failed with.
        """
        if speaker is None:
            return None
        devices = await self._spotify(self._api.devices)
        device = _named(devices, speaker.name)
        if device is None or device.id is None:
            raise MusicPlayerError("unknown_speaker")
        device_id = device.id
        if not device.is_active:
            await self._spotify(lambda: self._api.transfer(device_id, play=False))
        return device_id

    async def _read_quietly(self) -> None:
        try:
            await self.refresh()
        except MusicPlayerError as exc:
            logger.info("Spotify device list not read at start: %s", exc.reason)

    @staticmethod
    async def _spotify(call: Callable[[], Awaitable[_T]]) -> _T:
        try:
            return await call()
        except SpotifyError as exc:
            raise music_player_error(exc) from exc


def _named(devices: list[SpotifyDevice], name: str) -> SpotifyDevice | None:
    """Return the targetable device called `name`, ignoring case and spacing."""
    wanted = " ".join(name.casefold().split())
    return next(
        (d for d in devices if d.id is not None and " ".join(d.name.casefold().split()) == wanted),
        None,
    )
