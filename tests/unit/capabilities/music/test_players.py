"""Tests for the music provider seam and the speaker each call asks a provider for.

`FakePlayers` is a `MusicPlayers` over speakers held in memory; it records every call, and
`fail` makes a named method raise a `MusicPlayerError`. `FakeSearch` stands for `SpotifyApi`
with nothing but `search`, so a capability that called any other Web API endpoint would fail
here with `AttributeError`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import pytest

from backend.capabilities.contracts import InvocationContext, ToolOutcome
from backend.capabilities.music.capability import CONTROL, PLAY, VOLUME, MusicCapability
from backend.capabilities.music.players import MusicPlayers, PlayerState, Speaker
from backend.capabilities.music.spotify_api import (
    PlayableItem,
    SearchItem,
    SearchKind,
    SearchResults,
)
from backend.capabilities.music.spotify_players import SpotifyConnectPlayers
from backend.chat.context_budget import ApproximateTokenCounter
from backend.errors import MusicPlayerError, SpotifyError
from tests.unit.capabilities.fakes import DEFAULT_START, FakeClock

COUNTER = ApproximateTokenCounter()

DESKTOP = Speaker(name="desktop", area="office")
BEAM = Speaker(name="Beam", area="living room")
RADIO = Speaker(name="Kitchen Radio", area="kitchen")

SO_WHAT = SearchItem(
    kind="track", uri="spotify:track:fake-so-what", name="So What", artists=("Miles Davis",)
)
SO_WHAT_PLAYING = PlayableItem(
    uri=SO_WHAT.uri, name="So What", artists=("Miles Davis",), album="Kind of Blue"
)


@dataclass
class FakeSearch:
    """`SpotifyApi.search` alone, answering from `hits` by kind."""

    hits: dict[str, list[SearchItem]] = field(default_factory=lambda: {"track": [SO_WHAT]})
    error: SpotifyError | None = None
    queries: list[tuple[str, tuple[str, ...], int]] = field(default_factory=list)

    async def search(
        self, query: str, *, kinds: Sequence[SearchKind] = (), limit: int = 5
    ) -> SearchResults:
        self.queries.append((query, tuple(kinds), limit))
        if self.error is not None:
            raise self.error

        def found(kind: str) -> tuple[SearchItem, ...]:
            return tuple(self.hits.get(kind, ())) if kind in kinds else ()

        return SearchResults(
            tracks=found("track"),
            albums=found("album"),
            playlists=found("playlist"),
            artists=found("artist"),
        )


@dataclass
class FakePlayers:
    """A `MusicPlayers` over speakers in memory.

    `known` is what `speakers()` returns; `fresh`, when set, is what the next `refresh` finds
    and keeps. `current` is what `state()` reports.
    """

    known: tuple[Speaker, ...] = (DESKTOP, BEAM)
    fresh: tuple[Speaker, ...] | None = None
    current: PlayerState | None = None
    fail: dict[str, MusicPlayerError] = field(default_factory=dict)
    calls: list[tuple[object, ...]] = field(default_factory=list)

    def _maybe_fail(self, method: str) -> None:
        if method in self.fail:
            raise self.fail[method]

    async def start(self) -> None:
        self.calls.append(("start",))

    async def stop(self) -> None:
        self.calls.append(("stop",))

    def speakers(self) -> tuple[Speaker, ...]:
        return self.known

    async def refresh(self) -> tuple[Speaker, ...]:
        self.calls.append(("refresh",))
        if self.fresh is not None:
            self.known = self.fresh
        return self.known

    async def state(self) -> PlayerState | None:
        self.calls.append(("state",))
        self._maybe_fail("state")
        return self.current

    async def play(self, speaker: Speaker, item: SearchItem) -> None:
        self.calls.append(("play", speaker, item))
        self._maybe_fail("play")

    async def resume(self, speaker: Speaker | None) -> None:
        self.calls.append(("resume", speaker))
        self._maybe_fail("resume")

    async def pause(self, speaker: Speaker | None) -> None:
        self.calls.append(("pause", speaker))
        self._maybe_fail("pause")

    async def next(self, speaker: Speaker | None) -> None:
        self.calls.append(("next", speaker))
        self._maybe_fail("next")

    async def previous(self, speaker: Speaker | None) -> None:
        self.calls.append(("previous", speaker))
        self._maybe_fail("previous")

    async def set_volume(self, speaker: Speaker | None, level_pct: int) -> None:
        self.calls.append(("set_volume", speaker, level_pct))
        self._maybe_fail("set_volume")

    def acted(self) -> list[tuple[object, ...]]:
        """The calls that act on a speaker: every call but reads of the list and the state."""
        return [call for call in self.calls if call[0] not in ("refresh", "state")]


def playing(
    speaker: Speaker, *, is_playing: bool = True, volume_pct: int | None = 40
) -> PlayerState:
    return PlayerState(
        speaker=speaker,
        is_playing=is_playing,
        item=SO_WHAT_PLAYING,
        volume_pct=volume_pct,
        progress_ms=1000,
    )


def make_capability(
    players: FakePlayers | None = None,
    search: FakeSearch | None = None,
    *,
    default_speaker: str | None = None,
    area_of: Callable[[str], str | None] | None = None,
) -> MusicCapability:
    return MusicCapability(
        search or FakeSearch(),  # type: ignore[arg-type]
        players or FakePlayers(),
        clock=FakeClock(),
        counter=COUNTER,
        default_speaker=default_speaker,
        area_of=area_of,
    )


def context(endpoint: str | None = None) -> InvocationContext:
    return InvocationContext(
        session_id="s1",
        turn_id="t1",
        utterance="",
        tool_call_id="c1",
        source="model",
        now=DEFAULT_START,
        endpoint=endpoint,
    )


async def invoke(
    capability: MusicCapability, tool: str, *, endpoint: str | None = None, **args: object
) -> ToolOutcome:
    spec = next(spec for spec in capability.tools() if spec.name == tool)
    return await capability.invoke(tool, spec.args_model.model_validate(args), context(endpoint))


# -- The seam ----------------------------------------------------------------------------------


def test_a_speaker_and_a_player_state_are_frozen_values() -> None:
    state = playing(DESKTOP)
    with pytest.raises(AttributeError):
        DESKTOP.name = "other"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        state.is_playing = False  # type: ignore[misc]
    assert Speaker(name="desktop", area="office") == DESKTOP


@pytest.mark.parametrize("provider", [FakePlayers, SpotifyConnectPlayers])
def test_every_provider_offers_what_the_capability_needs(provider: type) -> None:
    wanted = [name for name in vars(MusicPlayers) if not name.startswith("_")]
    assert sorted(wanted) == sorted(
        [
            "start",
            "stop",
            "speakers",
            "refresh",
            "state",
            "play",
            "resume",
            "pause",
            "next",
            "previous",
            "set_volume",
        ]
    )
    assert all(callable(getattr(provider, name, None)) for name in wanted)


@pytest.mark.parametrize(
    "reason",
    [
        "no_active_player",
        "unknown_speaker",
        "unreachable",
        "not_authorized",
        "premium_required",
        "rate_limited",
        "rejected",
    ],
)
def test_a_player_error_carries_its_reason(reason: str) -> None:
    error = MusicPlayerError(reason, retry_after_s=2.0)
    assert (error.reason, error.retry_after_s) == (reason, 2.0)
    assert MusicPlayerError(reason).retry_after_s is None


def test_a_player_error_refuses_a_reason_the_capability_cannot_report() -> None:
    with pytest.raises(ValueError, match="no_active_device"):
        MusicPlayerError("no_active_device")


# -- Which speaker a call uses -----------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "speaker"),
    [
        ("Beam", BEAM),
        ("  beam ", BEAM),
        ("DESKTOP", DESKTOP),
        ("kitchen   radio", RADIO),
    ],
)
async def test_a_named_target_matches_a_speaker_by_name_ignoring_case_and_spacing(
    target: str, speaker: Speaker
) -> None:
    players = FakePlayers(known=(DESKTOP, BEAM, RADIO))
    outcome = await invoke(make_capability(players), PLAY, query="so what", target=target)
    assert outcome.status == "ok"
    assert players.acted() == [("play", speaker, SO_WHAT)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "speaker"),
    [("the living room", BEAM), ("Living Room", BEAM), ("kitchen", RADIO), ("office", DESKTOP)],
)
async def test_a_named_target_then_matches_a_speaker_by_its_area(
    target: str, speaker: Speaker
) -> None:
    players = FakePlayers(known=(DESKTOP, BEAM, RADIO))
    outcome = await invoke(make_capability(players), CONTROL, action="pause", target=target)
    assert outcome.status == "ok"
    assert players.acted() == [("pause", speaker)]


@pytest.mark.asyncio
async def test_a_speaker_name_wins_over_another_speakers_area() -> None:
    named_office = Speaker(name="Office", area="kitchen")
    players = FakePlayers(known=(DESKTOP, named_office))
    await invoke(make_capability(players), VOLUME, level_pct=30, target="office")
    assert players.acted() == [("set_volume", named_office, 30)]


@pytest.mark.asyncio
async def test_play_without_a_target_uses_the_speaker_playing_now() -> None:
    players = FakePlayers(known=(DESKTOP, BEAM, RADIO), current=playing(RADIO))
    capability = make_capability(players, default_speaker="Beam", area_of=lambda _: "office")
    outcome = await invoke(capability, PLAY, endpoint="desktop", query="so what")
    assert outcome.status == "ok"
    assert players.acted() == [("play", RADIO, SO_WHAT)]


@pytest.mark.asyncio
async def test_play_without_a_target_then_uses_the_speaking_endpoints_area() -> None:
    players = FakePlayers(known=(DESKTOP, BEAM, RADIO), current=playing(RADIO, is_playing=False))
    areas = {"kitchen-device": "kitchen", "desktop": "office"}
    capability = make_capability(players, default_speaker="Beam", area_of=areas.get)
    await invoke(capability, PLAY, endpoint="desktop", query="so what")
    assert players.acted() == [("play", DESKTOP, SO_WHAT)]


@pytest.mark.asyncio
@pytest.mark.parametrize("area_of", [None, lambda _endpoint: None, lambda _endpoint: "garage"])
async def test_play_without_a_target_then_uses_the_default_speaker(
    area_of: Callable[[str], str | None] | None,
) -> None:
    players = FakePlayers(known=(DESKTOP, BEAM, RADIO))
    capability = make_capability(players, default_speaker="beam", area_of=area_of)
    await invoke(capability, PLAY, endpoint="desktop", query="so what")
    assert players.acted() == [("play", BEAM, SO_WHAT)]


@pytest.mark.asyncio
async def test_play_with_no_speaker_to_use_plays_nothing() -> None:
    players = FakePlayers(known=(DESKTOP, BEAM))
    outcome = await invoke(make_capability(players), PLAY, query="so what")
    assert (outcome.status, outcome.reason, outcome.summary) == (
        "error",
        "no_active_player",
        "Nothing is playing, and no speaker was named.",
    )
    assert players.acted() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "args", "call"),
    [
        (PLAY, {}, ("resume", None)),
        (CONTROL, {"action": "pause"}, ("pause", None)),
        (CONTROL, {"action": "resume"}, ("resume", None)),
        (CONTROL, {"action": "next"}, ("next", None)),
        (CONTROL, {"action": "previous"}, ("previous", None)),
        (VOLUME, {"level_pct": 25}, ("set_volume", None, 25)),
    ],
)
async def test_a_call_without_a_target_or_a_query_passes_no_speaker(
    tool: str, args: dict[str, object], call: tuple[object, ...]
) -> None:
    players = FakePlayers(current=playing(BEAM))
    capability = make_capability(players, default_speaker="desktop", area_of=lambda _: "office")
    outcome = await invoke(capability, tool, endpoint="desktop", **args)
    assert outcome.status == "ok"
    assert players.acted() == [call]


@pytest.mark.asyncio
async def test_play_without_a_query_resumes_on_a_named_speaker() -> None:
    players = FakePlayers()
    await invoke(make_capability(players), PLAY, target="the living room")
    assert players.acted() == [("resume", BEAM)]


@pytest.mark.asyncio
async def test_an_unknown_target_reads_the_list_once_more_before_it_is_refused() -> None:
    players = FakePlayers(known=(DESKTOP,), fresh=(DESKTOP, BEAM))
    outcome = await invoke(make_capability(players), CONTROL, action="next", target="beam")
    assert outcome.status == "ok"
    assert players.calls.count(("refresh",)) == 1
    assert players.acted() == [("next", BEAM)]


@pytest.mark.asyncio
async def test_a_target_unknown_after_the_second_read_is_refused() -> None:
    players = FakePlayers()
    outcome = await invoke(make_capability(players), PLAY, query="so what", target="garage")
    assert players.calls.count(("refresh",)) == 1
    assert (outcome.status, outcome.reason) == ("invalid_args", "unknown_speaker")
    assert players.acted() == []
