"""Tests for `SpotifyConnectPlayers`, the Spotify Connect provider behind `MusicPlayers`.

`FakeApi` stands for `SpotifyApi`: a device list, the player state, and a record of every
call. `fail` makes the next call to a named method raise instead.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest

from backend.capabilities.music.players import PlayerState, Speaker
from backend.capabilities.music.spotify_api import (
    PlayableItem,
    PlaybackState,
    SearchItem,
    SpotifyDevice,
    SpotifyRateLimitedError,
)
from backend.capabilities.music.spotify_players import SpotifyConnectPlayers
from backend.errors import MusicPlayerError, SpotifyApiError, SpotifyAuthError, SpotifyError

KITCHEN = SpotifyDevice(
    id="dev-kitchen", name="Kitchen Speaker", type="Speaker", is_active=True, volume_percent=40
)
DESK = SpotifyDevice(
    id="dev-desk", name="Desk", type="Computer", is_active=False, volume_percent=70
)
HIDDEN = SpotifyDevice(
    id=None, name="Restricted TV", type="TV", is_active=False, volume_percent=None
)

SO_WHAT = SearchItem(kind="track", uri="spotify:track:fake", name="So What", artists=("Miles",))
KIND_OF_BLUE = SearchItem(kind="album", uri="spotify:album:fake", name="Kind of Blue", artists=())
NOW = PlayableItem(uri=SO_WHAT.uri, name="So What", artists=("Miles",), album="Kind of Blue")


@dataclass
class FakeApi:
    """The `SpotifyApi` calls a provider makes, recorded in order."""

    devices_listed: list[SpotifyDevice] = field(default_factory=lambda: [KITCHEN, DESK, HIDDEN])
    player: PlaybackState | None = None
    fail: dict[str, list[SpotifyError]] = field(default_factory=dict)
    calls: list[tuple[object, ...]] = field(default_factory=list)

    def _step(self, method: str, *details: object) -> None:
        self.calls.append((method, *details))
        steps = self.fail.get(method)
        if steps:
            raise steps.pop(0)

    async def devices(self) -> list[SpotifyDevice]:
        self._step("devices")
        return list(self.devices_listed)

    async def playback_state(self) -> PlaybackState | None:
        self._step("playback_state")
        return self.player

    async def play(
        self,
        *,
        context_uri: str | None = None,
        uris: Sequence[str] | None = None,
        device_id: str | None = None,
    ) -> None:
        self._step("play", context_uri, None if uris is None else list(uris), device_id)

    async def pause(self, *, device_id: str | None = None) -> None:
        self._step("pause", device_id)

    async def next(self, *, device_id: str | None = None) -> None:
        self._step("next", device_id)

    async def previous(self, *, device_id: str | None = None) -> None:
        self._step("previous", device_id)

    async def set_volume(self, level_pct: int, *, device_id: str | None = None) -> None:
        self._step("set_volume", level_pct, device_id)

    async def transfer(self, device_id: str, *, play: bool = True) -> None:
        self._step("transfer", device_id, play)


def _players(api: FakeApi | None = None) -> tuple[SpotifyConnectPlayers, FakeApi]:
    api = api or FakeApi()
    return SpotifyConnectPlayers(api), api  # type: ignore[arg-type]


# -- The speaker list --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_speakers_are_the_devices_with_an_id_and_no_area() -> None:
    players, _ = _players()
    assert players.speakers() == ()
    listed = await players.refresh()
    assert listed == (Speaker("Kitchen Speaker", None), Speaker("Desk", None))
    assert players.speakers() == listed


@pytest.mark.asyncio
async def test_start_reads_the_list_without_waiting_and_stop_releases_it() -> None:
    gate = asyncio.Event()

    class SlowApi(FakeApi):
        async def devices(self) -> list[SpotifyDevice]:
            await gate.wait()
            return await super().devices()

    players, _ = _players(SlowApi())
    await asyncio.wait_for(players.start(), 1.0)
    assert players.speakers() == ()
    gate.set()
    for _ in range(10):
        await asyncio.sleep(0)
    assert [s.name for s in players.speakers()] == ["Kitchen Speaker", "Desk"]
    await players.stop()


@pytest.mark.asyncio
async def test_a_failed_first_read_leaves_the_list_empty_and_raises_nothing() -> None:
    players, api = _players(FakeApi(fail={"devices": [SpotifyApiError(0, "unreachable")]}))
    await players.start()
    for _ in range(10):
        await asyncio.sleep(0)
    await players.stop()
    assert players.speakers() == ()
    assert api.calls == [("devices",)]


@pytest.mark.asyncio
async def test_stop_before_the_first_read_ends_cancels_it() -> None:
    class HangingApi(FakeApi):
        async def devices(self) -> list[SpotifyDevice]:
            await asyncio.Event().wait()
            return []

    players, _ = _players(HangingApi())
    await players.start()
    await asyncio.sleep(0)
    await asyncio.wait_for(players.stop(), 1.0)


# -- The state ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_state_is_the_players_device_as_a_speaker() -> None:
    player = PlaybackState(is_playing=True, device=KITCHEN, item=NOW, progress_ms=1500)
    players, _ = _players(FakeApi(player=player))
    assert await players.state() == PlayerState(
        speaker=Speaker("Kitchen Speaker", None),
        is_playing=True,
        item=NOW,
        volume_pct=40,
        progress_ms=1500,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "player", [None, PlaybackState(is_playing=False, device=None, item=None, progress_ms=None)]
)
async def test_no_player_or_no_device_is_no_state(player: PlaybackState | None) -> None:
    players, _ = _players(FakeApi(player=player))
    assert await players.state() is None


# -- Playback ----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_play_on_an_inactive_device_transfers_first() -> None:
    players, api = _players()
    await players.play(Speaker("desk", None), SO_WHAT)
    assert api.calls == [
        ("devices",),
        ("transfer", "dev-desk", False),
        ("play", None, [SO_WHAT.uri], "dev-desk"),
    ]


@pytest.mark.asyncio
async def test_play_on_the_active_device_plays_a_context_with_no_transfer() -> None:
    players, api = _players()
    await players.play(Speaker("Kitchen Speaker", None), KIND_OF_BLUE)
    assert api.calls == [("devices",), ("play", KIND_OF_BLUE.uri, None, "dev-kitchen")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "call"),
    [
        ("resume", ("play", None, None, None)),
        ("pause", ("pause", None)),
        ("next", ("next", None)),
        ("previous", ("previous", None)),
    ],
)
async def test_a_control_with_no_speaker_goes_to_the_active_device(
    method: str, call: tuple[object, ...]
) -> None:
    players, api = _players()
    await getattr(players, method)(None)
    assert api.calls == [call]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "call"),
    [
        ("resume", ("play", None, None, "dev-desk")),
        ("pause", ("pause", "dev-desk")),
        ("next", ("next", "dev-desk")),
        ("previous", ("previous", "dev-desk")),
    ],
)
async def test_a_control_on_an_inactive_speaker_transfers_first(
    method: str, call: tuple[object, ...]
) -> None:
    players, api = _players()
    await getattr(players, method)(Speaker("Desk", None))
    assert api.calls == [("devices",), ("transfer", "dev-desk", False), call]


@pytest.mark.asyncio
async def test_set_volume_goes_to_the_named_device_or_the_active_one() -> None:
    players, api = _players()
    await players.set_volume(None, 30)
    await players.set_volume(Speaker("KITCHEN SPEAKER", None), 55)
    assert api.calls == [
        ("set_volume", 30, None),
        ("devices",),
        ("set_volume", 55, "dev-kitchen"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["Garage", "Restricted TV"])
async def test_a_speaker_with_no_targetable_device_is_unknown(name: str) -> None:
    players, api = _players()
    with pytest.raises(MusicPlayerError) as raised:
        await players.pause(Speaker(name, None))
    assert raised.value.reason == "unknown_speaker"
    assert api.calls == [("devices",)]


# -- Errors ------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (SpotifyApiError(404, "no_active_device"), "no_active_player"),
        (SpotifyRateLimitedError(30.0), "rate_limited"),
        (SpotifyApiError(0, "unreachable"), "unreachable"),
        (SpotifyApiError(403, "premium_required"), "premium_required"),
        (SpotifyAuthError("not_authorized: no token; run the authorize command"), "not_authorized"),
        (SpotifyApiError(403, "forbidden"), "rejected"),
        (SpotifyApiError(404, "not_found"), "rejected"),
        (SpotifyApiError(400, "bad_request"), "rejected"),
        (SpotifyApiError(500, "server_error"), "rejected"),
        (SpotifyApiError(418, "unexpected_status"), "rejected"),
        (SpotifyApiError(0, "transport_error"), "rejected"),
        (SpotifyApiError(200, "malformed_response"), "rejected"),
        (SpotifyError("something else"), "rejected"),
    ],
)
async def test_each_spotify_error_maps_to_a_player_error_reason(
    error: SpotifyError, reason: str
) -> None:
    players, _ = _players(FakeApi(fail={"next": [error]}))
    with pytest.raises(MusicPlayerError) as raised:
        await players.next(None)
    assert raised.value.reason == reason
    assert raised.value.__cause__ is error


@pytest.mark.asyncio
async def test_a_rate_limit_keeps_its_retry_after() -> None:
    players, _ = _players(FakeApi(fail={"pause": [SpotifyRateLimitedError(12.5)]}))
    with pytest.raises(MusicPlayerError) as raised:
        await players.pause(None)
    assert (raised.value.reason, raised.value.retry_after_s) == ("rate_limited", 12.5)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["devices", "transfer", "play"])
async def test_a_failure_at_any_step_of_a_play_is_mapped(method: str) -> None:
    api = FakeApi(fail={method: [SpotifyApiError(0, "unreachable")]})
    players, _ = _players(api)
    with pytest.raises(MusicPlayerError) as raised:
        await players.play(Speaker("Desk", None), SO_WHAT)
    assert raised.value.reason == "unreachable"


@pytest.mark.asyncio
async def test_refresh_and_state_failures_are_mapped() -> None:
    api = FakeApi(
        fail={
            "devices": [SpotifyApiError(0, "unreachable")],
            "playback_state": [SpotifyApiError(500, "server_error")],
        }
    )
    players, _ = _players(api)
    with pytest.raises(MusicPlayerError) as listed:
        await players.refresh()
    with pytest.raises(MusicPlayerError) as state:
        await players.state()
    assert (listed.value.reason, state.value.reason) == ("unreachable", "rejected")
