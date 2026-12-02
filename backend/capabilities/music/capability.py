"""`MusicCapability`: MIST's music contract over a search client and a `MusicPlayers` provider.

The tools (`music.play`, `music.control`, `music.volume`, `music.now_playing`), their argument
rules and their results belong to MIST, and their text is frozen: a LoRA adapter trains on it,
and the tool-call gate measures it. Playback goes through `MusicPlayers` (`players.py`), so a
provider behind that seam (Spotify Connect today, a Sonos room later) changes nothing the model
reads; search stays on the Spotify Web API.

The capability decides which speaker a call uses. A named target matches a speaker by name,
then by area. With no target, `music.play` with a query uses the speaker playing now, else the
speaker in the speaking endpoint's area, else `default_speaker`; every other call passes None,
the speaker the provider's state names.

The host refuses every call while a capability's status is `unavailable`, and this capability
has no supervisor that could notice the music service coming back. So `not_authorized`,
`premium_required` and `unreachable` read `unavailable` only for `RECHECK_AFTER_S` after the
failure, then `degraded` until a call succeeds: the next call is let through to find out.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.errors import MusicPlayerError, SpotifyAuthError, SpotifyError

from ..clock import Clock
from ..contracts import (
    Capability,
    CapabilityStatus,
    InvocationContext,
    ToolOutcome,
    ToolSpec,
)
from ..replies import SPOKEN_WORDS_MAX, ok_summary, render_read
from ..schema import quote_names, to_function_schema
from .players import MusicPlayers, Speaker
from .spotify_api import SEARCH_KINDS, SearchItem, SearchKind, SearchResults, SpotifyApi
from .spotify_players import music_player_error
from .token_store import NOT_AUTHORIZED, SpotifyTokenStore, not_authorized

if TYPE_CHECKING:
    from backend.chat.context_budget import TokenCounter

PLAY = "music.play"
CONTROL = "music.control"
VOLUME = "music.volume"
NOW_PLAYING = "music.now_playing"

RECHECK_AFTER_S = 60.0
"""How long a music outage keeps the status `unavailable` before a call may try again."""

VOLUME_STEP_PCT = 10
"""How far "volume up" or "volume down" moves the level, in percentage points."""

KNOWN_SPEAKERS_NAMED = 10
"""How many speaker names an unknown-speaker answer lists."""

SEARCH_LIMIT = 5
"""Hits asked for per kind; more than one, because Spotify returns null playlist entries."""

REFINE_ALLOWANCE_TOKENS = 80
"""The most tokens the play target's speaker list may add, over `music.play`'s undescribed
parameters."""

NO_ACTIVE_PLAYER = "no_active_player"
NO_RESULTS = "no_results"
UNKNOWN_SPEAKER = "unknown_speaker"
REJECTED = "rejected"
RATE_LIMITED = "rate_limited"

_TARGET_LEAD = "A speaker or room by name, only when the user names one"
_PLAY_TARGET_TAIL = ". Leave out for the music playing now, or the room the user is speaking from."
PLAY_TARGET_DESCRIPTION = f"{_TARGET_LEAD}{_PLAY_TARGET_TAIL}"
"""The play target description until the speaker list loads; `refine_schema` then names them."""
TARGET_DESCRIPTION = f"{_TARGET_LEAD}; leave out for the music playing now."
"""The control and volume target description, which never lists the speakers."""

# The reasons that mean no call can work until something outside MIST changes.
_OUTAGE_SUMMARIES = {
    "premium_required": "Spotify needs a Premium account for that.",
    "unreachable": "Spotify can't be reached right now.",
}
_NOT_AUTHORIZED_SUMMARY = "Spotify is not authorized yet."
_NOTHING_PLAYING = "Nothing is playing, and no speaker was named."
_CAUSE_UNKNOWN = " refused that or could not be reached; the cause is not known."
_RATE_LIMITED_SUMMARY = "The music service asked for a pause between requests."

_Action = Literal["pause", "resume", "next", "previous"]
_Change = Literal["up", "down"]
_Args = TypeVar("_Args", bound=BaseModel)


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    return " ".join(value.split()) or None


def _key(text: str) -> str:
    return " ".join(text.casefold().split())


class PlayArgs(BaseModel):
    """Arguments of `music.play`; no query resumes."""

    model_config = ConfigDict(extra="forbid")

    query: str | None = Field(
        default=None,
        description=(
            "What to play in the user's words, such as a title, an artist or a genre. Leave out"
            " to resume."
        ),
    )
    kind: SearchKind | None = Field(
        default=None, description="What the query names; leave out to search every kind."
    )
    target: str | None = Field(default=None, description=PLAY_TARGET_DESCRIPTION)

    @field_validator("query", "target")
    @classmethod
    def clean_text(cls, value: str | None) -> str | None:
        """Collapse spacing; a blank value is no value."""
        return _clean(value)


class ControlArgs(BaseModel):
    """Arguments of `music.control`."""

    model_config = ConfigDict(extra="forbid")

    action: _Action
    target: str | None = Field(default=None, description=TARGET_DESCRIPTION)

    @field_validator("target")
    @classmethod
    def clean_text(cls, value: str | None) -> str | None:
        """Collapse spacing; a blank value is no value."""
        return _clean(value)


class VolumeArgs(BaseModel):
    """Arguments of `music.volume`: exactly one of a level and a change."""

    model_config = ConfigDict(extra="forbid")

    level_pct: int | None = Field(
        default=None, ge=0, le=100, description="The volume in percent, when the user gives one."
    )
    change: _Change | None = Field(
        default=None,
        description=f"Up or down by {VOLUME_STEP_PCT} points, when the user gives no level.",
    )
    target: str | None = Field(default=None, description=TARGET_DESCRIPTION)

    @field_validator("target")
    @classmethod
    def clean_text(cls, value: str | None) -> str | None:
        """Collapse spacing; a blank value is no value."""
        return _clean(value)

    @model_validator(mode="after")
    def require_exactly_one(self) -> VolumeArgs:
        """Refuse both or neither; the grammar cannot express this rule."""
        if (self.level_pct is None) == (self.change is None):
            raise ValueError("level_pct and change were both given, or neither was")
        return self


class NowPlayingArgs(BaseModel):
    """`music.now_playing` takes no arguments."""

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True, slots=True)
class _Failure:
    reason: str
    at: datetime


@dataclass(slots=True)
class _Call:
    """What a failure's result names: the target the model gave, and the speaker it reached."""

    target: str | None
    speaker: Speaker | None = None


class MusicCapability(Capability):
    """Plays, controls and reports music through a `MusicPlayers` provider.

    `music.play` runs without confirmation by default: starting playback is cheap to undo, and
    asking first made every request take two turns. A policy override can still set it to
    confirm.
    """

    name = "music"
    description = "Play and control music on Spotify"
    refine_allowance_tokens = REFINE_ALLOWANCE_TOKENS

    def __init__(
        self,
        search: SpotifyApi,
        players: MusicPlayers,
        *,
        clock: Clock,
        counter: TokenCounter,
        default_speaker: str | None,
        area_of: Callable[[str], str | None] | None = None,
        token_store: SpotifyTokenStore | None = None,
    ) -> None:
        """Build the capability; nothing is sent until `start` or a call.

        Args:
            search: The Web API client, used for `search` only.
            players: Plays and controls the music on the speakers.
            clock: Times status changes and the recheck window.
            counter: The catalog's token counter, which measures the play target's speaker
                list against `refine_allowance_tokens`.
            default_speaker: `MIST_SPOTIFY_DEVICE`, the speaker a play uses when nothing else
                names one, matched as a target is; None leaves such a call an error.
            area_of: The area a room device was registered for, by device name
                (`DeviceRegistry.area_of`), so a play said to a room device plays on the
                speaker in that room. None skips that step.
            token_store: When given, `start` reads whether its file exists, so a missing
                authorization shows in the status before the first call.
        """
        self._search = search
        self._players = players
        self._clock = clock
        self._counter = counter
        self._default_speaker = _clean(default_speaker)
        self._area_of = area_of
        self._token_store = token_store
        self._failure: _Failure | None = None
        # The speaker names last measured and the target description they gave.
        self._described: tuple[tuple[str, ...], str | None] = ((), None)
        self._tools = (
            ToolSpec(
                name=PLAY,
                description=(
                    "Play a song, album, artist or playlist on Spotify, found by a search. With no"
                    " query it resumes what was paused. To pause, skip or go back, use"
                    " music.control."
                ),
                args_model=PlayArgs,
                risk="physical",
                default_policy="allow",
                summarize=_summarize_play,
                ack="Finding that on Spotify.",
                view="music",
            ),
            ToolSpec(
                name=CONTROL,
                description=(
                    "Pause, resume, skip to the next track or go back to the previous one. To play"
                    " something by name, use music.play."
                ),
                args_model=ControlArgs,
                risk="reversible",
                default_policy="allow",
                summarize=_summarize_control,
                ack="One moment.",
                view="music",
            ),
            ToolSpec(
                name=VOLUME,
                description="Set the music volume to a level, or turn it up or down.",
                args_model=VolumeArgs,
                risk="reversible",
                default_policy="allow",
                summarize=_summarize_volume,
                ack="Changing the volume.",
                view="music",
            ),
            ToolSpec(
                name=NOW_PLAYING,
                description="Report what music is playing now and where, or that nothing is.",
                args_model=NowPlayingArgs,
                risk="read",
                default_policy="allow",
                summarize=_summarize_now_playing,
                ack="Checking Spotify.",
                view="music",
            ),
        )

    def tools(self) -> Sequence[ToolSpec]:
        """Return `music.play`, `music.control`, `music.volume` and `music.now_playing`."""
        return self._tools

    async def start(self) -> None:
        """Note a missing token file, then start the provider's speaker read."""
        store = self._token_store
        if store is not None and not store.path.exists():
            detail = str(not_authorized(f"no Spotify token file at {store.path}"))
            self._failure = _Failure(detail, self._clock.now())
        await self._players.start()

    async def stop(self) -> None:
        """Stop the provider; the HTTP client belongs to the caller."""
        await self._players.stop()

    def status(self) -> CapabilityStatus:
        """Return the status from the last call's outcome, with no network call."""
        now = self._clock.now()
        failure = self._failure
        if failure is None:
            return CapabilityStatus(self.name, "available", None, now)
        if now - failure.at < timedelta(seconds=RECHECK_AFTER_S):
            return CapabilityStatus(self.name, "unavailable", failure.reason, now)
        return CapabilityStatus(self.name, "degraded", failure.reason, now)

    def refine_schema(self, tool: str, schema: dict[str, object]) -> dict[str, object]:
        """Write the known speakers into the `music.play` target description.

        `target` stays a free string, so a speaker added later reaches the model with no schema
        change. The names come from the provider, so they go through `quote_names`: one JSON
        string each, without control characters or line breaks, capped at 64 characters. When
        the whole list would add more than `refine_allowance_tokens` over the tool's
        undescribed parameters, it names as many as fit and counts the rest ("and N more").
        """
        if tool != PLAY:
            return schema
        description = self._target_description(_sorted_names(self._players.speakers()))
        if description is None:
            return schema
        return _with_target_description(schema, description)

    async def invoke(self, tool: str, args: BaseModel, ctx: InvocationContext) -> ToolOutcome:
        """Run the call on the speakers and render the outcome.

        Raises:
            ValueError: `tool` is not one of this capability's tools.
        """
        call = _Call(target=getattr(args, "target", None))
        try:
            if isinstance(args, PlayArgs) and tool == PLAY:
                outcome = await self._play(args, ctx, call)
            elif isinstance(args, ControlArgs) and tool == CONTROL:
                outcome = await self._control(args.action, call)
            elif isinstance(args, VolumeArgs) and tool == VOLUME:
                outcome = await self._volume(args, call)
            elif isinstance(args, NowPlayingArgs) and tool == NOW_PLAYING:
                outcome = await self._now_playing()
            else:
                raise ValueError(f"music has no tool {tool!r} taking {type(args).__name__}")
        except MusicPlayerError as exc:
            return await self._failed(exc, call)
        self._failure = None
        return outcome

    # -- Tools -----------------------------------------------------------------------------

    async def _play(self, args: PlayArgs, ctx: InvocationContext, call: _Call) -> ToolOutcome:
        named: Speaker | None = None
        if args.target is not None:
            found = await self._resolve(args.target)
            if isinstance(found, ToolOutcome):
                return found
            named = found
        if args.query is None:
            return await self._control("resume", call, named)
        kinds: tuple[SearchKind, ...] = SEARCH_KINDS if args.kind is None else (args.kind,)
        try:
            results = await self._search.search(args.query, kinds=kinds, limit=SEARCH_LIMIT)
        except SpotifyError as exc:
            # No speaker was asked anything yet, so the result names none.
            raise music_player_error(exc) from exc
        item = _first_hit(results, kinds)
        if item is None:
            return ToolOutcome(
                status="invalid_args",
                summary=f"Nothing on Spotify matches {args.query}.",
                reason=NO_RESULTS,
            )
        speaker = named or await self._untargeted(ctx)
        if speaker is None:
            raise MusicPlayerError(NO_ACTIVE_PLAYER)
        call.speaker = speaker
        await self._players.play(speaker, item)
        return ToolOutcome(
            status="ok",
            summary=_play_summary(item),
            data={
                "kind": item.kind,
                "uri": item.uri,
                "name": item.name,
                "artists": list(item.artists),
                "speaker": speaker.name,
            },
        )

    async def _control(
        self, action: _Action, call: _Call, speaker: Speaker | None = None
    ) -> ToolOutcome:
        if speaker is None and call.target is not None:
            found = await self._resolve(call.target)
            if isinstance(found, ToolOutcome):
                return found
            speaker = found
        call.speaker = speaker
        players = self._players
        commands = {
            "pause": players.pause,
            "resume": players.resume,
            "next": players.next,
            "previous": players.previous,
        }
        await commands[action](speaker)
        summaries = {
            "pause": ok_summary("music.pause"),
            "resume": ok_summary("music.resume"),
            "next": "Skipping to the next track.",
            "previous": "Back to the previous track.",
        }
        return ToolOutcome(status="ok", summary=summaries[action], data={"action": action})

    async def _volume(self, args: VolumeArgs, call: _Call) -> ToolOutcome:
        speaker: Speaker | None = None
        if args.target is not None:
            found = await self._resolve(args.target)
            if isinstance(found, ToolOutcome):
                return found
            speaker = found
        call.speaker = speaker
        if args.level_pct is not None:
            level = args.level_pct
        else:
            state = await self._players.state()
            # A change steps the level of the speaker playing now; a named speaker that is not
            # the one `state` reports has nothing playing to turn up or down.
            if state is None or (
                speaker is not None and _key(state.speaker.name) != _key(speaker.name)
            ):
                raise MusicPlayerError(NO_ACTIVE_PLAYER)
            if state.volume_pct is None:
                return ToolOutcome(
                    status="error",
                    summary=f"{state.speaker.name} does not report its volume.",
                    reason="volume_unknown",
                )
            step = VOLUME_STEP_PCT if args.change == "up" else -VOLUME_STEP_PCT
            level = min(100, max(0, state.volume_pct + step))
        await self._players.set_volume(speaker, level)
        return ToolOutcome(
            status="ok",
            summary=ok_summary("music.volume", percent=level),
            data={"level_pct": level},
        )

    async def _now_playing(self) -> ToolOutcome:
        state = await self._players.state()
        if state is None or state.item is None:
            return ToolOutcome(
                status="ok", summary=ok_summary("music.idle"), data={"is_playing": False}
            )
        item = state.item
        artist = item.artists[0] if item.artists else None
        # With more than one speaker, the summary says which one ("... on desktop.").
        where = _speakable(state.speaker.name) if len(self._players.speakers()) > 1 else ""
        where_words = len(where.split()) + 1 if where else 0
        if state.is_playing:
            title, fitted_artist = _fit(item.name, artist, prefix_words=1 + where_words)
            summary = (
                render_read(NOW_PLAYING, [], title=title, artist=fitted_artist)
                if fitted_artist
                else f"Playing {title}."
            )
        else:
            title, fitted_artist = _fit(item.name, artist, prefix_words=2 + where_words)
            by = f" by {fitted_artist}" if fitted_artist else ""
            summary = f"Paused on {title}{by}."
        if where:
            summary = f"{summary.removesuffix('.')} on {where}."
        return ToolOutcome(
            status="ok",
            summary=summary,
            data={
                "is_playing": state.is_playing,
                "name": item.name,
                "artists": list(item.artists),
                "album": item.album,
                "uri": item.uri,
                "speaker": state.speaker.name,
                "progress_ms": state.progress_ms,
            },
        )

    # -- Speakers --------------------------------------------------------------------------

    async def _resolve(self, target: str) -> Speaker | ToolOutcome:
        """Return the speaker a named target means, reading the list once more if needed."""
        found = match_speaker(self._players.speakers(), target)
        if found is not None:
            return found
        found = match_speaker(await self._players.refresh(), target)
        if found is not None:
            return found
        return self._unknown(target)

    async def _untargeted(self, ctx: InvocationContext) -> Speaker | None:
        """Return the speaker a play with a query and no target uses, or None for none.

        The speaker playing now comes first, so "play some jazz" does not move the music; then
        the speaker in the room the user spoke from; then `default_speaker`.
        """
        state = await self._players.state()
        if state is not None and state.is_playing:
            return state.speaker
        if self._area_of is not None and ctx.endpoint is not None:
            area = _clean(self._area_of(ctx.endpoint))
            if area is not None:
                in_area = await self._known_match(area, by_name=False)
                if in_area is not None:
                    return in_area
        if self._default_speaker is not None:
            return await self._known_match(self._default_speaker, by_name=True)
        return None

    async def _known_match(self, text: str, *, by_name: bool) -> Speaker | None:
        """Match `text` to a speaker's name (or area), reading the list once more if needed."""
        pick = _named if by_name else _in_area
        found = pick(self._players.speakers(), text)
        if found is None:
            found = pick(await self._players.refresh(), text)
        return found

    def _unknown(self, target: str) -> ToolOutcome:
        known = list(_sorted_names(self._players.speakers())[:KNOWN_SPEAKERS_NAMED])
        listed = ", ".join(known) if known else "none"
        return ToolOutcome(
            status="invalid_args",
            summary=f"There is no speaker called {target}; known ones are {listed}.",
            reason=UNKNOWN_SPEAKER,
            data={"known_speakers": known},
        )

    # -- Failures --------------------------------------------------------------------------

    async def _failed(self, exc: MusicPlayerError, call: _Call) -> ToolOutcome:
        reason = exc.reason
        if reason == "not_authorized":
            # The status names the command that authorizes Spotify, which the status surface
            # shows the user; the tool result carries the reason word alone, so no result
            # reads as an instruction to the model.
            cause = exc.__cause__
            detail = str(cause) if isinstance(cause, SpotifyAuthError) else NOT_AUTHORIZED
            return self._outage(detail, _NOT_AUTHORIZED_SUMMARY, outcome_reason=NOT_AUTHORIZED)
        if reason in _OUTAGE_SUMMARIES:
            return self._outage(reason, _OUTAGE_SUMMARIES[reason])
        self._failure = None
        speaker = call.speaker
        if reason == UNKNOWN_SPEAKER:
            named = call.target or (speaker.name if speaker is not None else "that")
            # The call matched the target against the list as it was; the provider no longer
            # knows it, so the answer names the list read once more. When that read fails too,
            # the list from the last read is the best known.
            with contextlib.suppress(MusicPlayerError):
                await self._players.refresh()
            return self._unknown(named)
        if reason == NO_ACTIVE_PLAYER:
            summary = (
                f"Nothing is playing on {speaker.name}."
                if call.target is not None and speaker is not None
                else _NOTHING_PLAYING
            )
            return ToolOutcome(status="error", summary=summary, reason=NO_ACTIVE_PLAYER)
        if reason == RATE_LIMITED:
            retry = exc.retry_after_s
            return ToolOutcome(
                status="error",
                summary=_RATE_LIMITED_SUMMARY,
                reason=RATE_LIMITED,
                data=None if retry is None else {"retry_after_s": retry},
            )
        who = speaker.name if speaker is not None else "The speaker"
        return ToolOutcome(status="error", summary=f"{who}{_CAUSE_UNKNOWN}", reason=REJECTED)

    def _outage(
        self, reason: str, summary: str, *, outcome_reason: str | None = None
    ) -> ToolOutcome:
        self._failure = _Failure(reason, self._clock.now())
        return ToolOutcome(
            status="unavailable",
            summary=summary,
            reason=reason if outcome_reason is None else outcome_reason,
        )

    # -- Target description ----------------------------------------------------------------

    def _target_description(self, names: tuple[str, ...]) -> str | None:
        """Return the description naming as many of `names` as the allowance holds.

        None when there are no names, or not even one fits.
        """
        cached_names, cached = self._described
        if cached_names == names and names:
            return cached
        quoted = [quote_names([name]) for name in names]
        description: str | None = None
        if quoted and self._added_tokens(_described(quoted, len(quoted))) <= (
            self.refine_allowance_tokens
        ):
            description = _described(quoted, len(quoted))
        else:
            # The cost grows with the names listed, so the most that fit is a binary search.
            low, high = 0, len(quoted) - 1
            while low < high:
                middle = (low + high + 1) // 2
                if self._added_tokens(_described(quoted, middle)) <= self.refine_allowance_tokens:
                    low = middle
                else:
                    high = middle - 1
            if low > 0:
                description = _described(quoted, low)
        self._described = (names, description)
        return description

    def _added_tokens(self, description: str) -> int:
        """The tokens `description` adds over `music.play`'s parameters, undescribed.

        The measure is the lights capability's: every description left out, then the target's
        appended.
        """
        spec = next(spec for spec in self._tools if spec.name == PLAY)
        parameters = to_function_schema(spec)["function"]["parameters"]  # type: ignore[index]
        static = _without_descriptions(parameters)
        assert isinstance(static, dict)
        refined = _with_target_description(static, description)
        return self._counter.count(json.dumps(refined)) - self._counter.count(json.dumps(static))


def _first_hit(results: SearchResults, kinds: Sequence[SearchKind]) -> SearchItem | None:
    by_kind = {
        "track": results.tracks,
        "album": results.albums,
        "playlist": results.playlists,
        "artist": results.artists,
    }
    for kind in kinds:
        if by_kind[kind]:
            return by_kind[kind][0]
    return None


def _keys(text: str) -> tuple[str, ...]:
    """The forms a target may match: as given, and without a leading "the"."""
    key = _key(text)
    bare = key.removeprefix("the ")
    return (key, bare) if bare != key else (key,)


def _named(speakers: Sequence[Speaker], text: str) -> Speaker | None:
    keys = _keys(text)
    return next((s for s in speakers if _key(s.name) in keys), None)


def _in_area(speakers: Sequence[Speaker], text: str) -> Speaker | None:
    keys = _keys(text)
    return next((s for s in speakers if s.area is not None and _key(s.area) in keys), None)


def match_speaker(speakers: Sequence[Speaker], text: str) -> Speaker | None:
    """Match a target to a speaker by name, ignoring case and spacing, then by area.

    Public because the capability tool-call harness resolves a case's speaker by this same
    rule, so a case and the capability agree on which speaker a target names.
    """
    return _named(speakers, text) or _in_area(speakers, text)


def _sorted_names(speakers: Sequence[Speaker]) -> tuple[str, ...]:
    """The speakers' names sorted ignoring case, without case duplicates."""
    seen: dict[str, str] = {}
    for speaker in speakers:
        seen.setdefault(_key(speaker.name), speaker.name)
    return tuple(sorted(seen.values(), key=lambda name: (_key(name), name)))


def _described(quoted: Sequence[str], listed: int) -> str:
    names = ", ".join(quoted[:listed])
    if listed < len(quoted):
        names += f", and {len(quoted) - listed} more"
    return f"{_TARGET_LEAD}: {names}{_PLAY_TARGET_TAIL}"


def _without_descriptions(node: object) -> object:
    """Return `node` with every `description` keyword dropped, in its own key order.

    A property that is itself named `description` is kept: under `properties` the keys are
    field names, not keywords.
    """
    if isinstance(node, list):
        return [_without_descriptions(item) for item in node]
    if not isinstance(node, dict):
        return node
    kept: dict[str, object] = {}
    for key, value in node.items():
        if key == "description":
            continue
        if key == "properties" and isinstance(value, dict):
            kept[key] = {name: _without_descriptions(prop) for name, prop in value.items()}
        else:
            kept[key] = _without_descriptions(value)
    return kept


def _with_target_description(schema: dict[str, object], description: str) -> dict[str, object]:
    properties = schema.get("properties")
    if not isinstance(properties, dict) or not isinstance(properties.get("target"), dict):
        return schema
    target = {**properties["target"], "description": description}
    return {**schema, "properties": {**properties, "target": target}}


# -- Summaries ---------------------------------------------------------------------------------


def _speakable(text: str) -> str:
    # A full stop, question mark or exclamation mark inside a title would end the spoken
    # sentence early ("Mr. Brightside"), so titles lose them.
    kept = "".join(" " if char in ".?!" else char for char in text)
    return " ".join(kept.split())


def _fit(title: str, artist: str | None, *, prefix_words: int) -> tuple[str, str | None]:
    """Return the title and artist that fit one spoken sentence after `prefix_words`.

    The artist goes first when the whole would pass `SPOKEN_WORDS_MAX`; a title alone that
    still would is cut, since the full name is in the outcome's data for the screen.
    """
    words = (_speakable(title) or "that").split()
    budget = max(1, SPOKEN_WORDS_MAX - prefix_words)
    spoken_artist = _speakable(artist) if artist else ""
    if spoken_artist and len(words) + 1 + len(spoken_artist.split()) <= budget:
        return " ".join(words), spoken_artist
    return " ".join(words[:budget]), None


def _play_summary(item: SearchItem) -> str:
    if item.kind == "playlist":
        title, _ = _fit(item.name, None, prefix_words=3)
        return f"Playing the playlist {title}."
    artist = item.artists[0] if item.kind in ("track", "album") and item.artists else None
    title, fitted_artist = _fit(item.name, artist, prefix_words=1)
    if fitted_artist:
        return ok_summary("music.play", title=title, artist=fitted_artist)
    return f"Playing {title}."


def _expect(args: BaseModel, model: type[_Args]) -> _Args:
    # Each spec pairs its summarize hook with its own args model, so a mismatch is a bug.
    if not isinstance(args, model):
        raise TypeError(f"expected {model.__name__}, got {type(args).__name__}")
    return args


def _on(target: str | None) -> str:
    return f" on {target}" if target else ""


def _summarize_play(args: BaseModel) -> str:
    play = _expect(args, PlayArgs)
    if play.query is None:
        return f"resume the music{_on(play.target)}"
    kind = f"the {play.kind} " if play.kind else ""
    return f"play {kind}{play.query}{_on(play.target)}"


def _summarize_control(args: BaseModel) -> str:
    control = _expect(args, ControlArgs)
    action = {
        "pause": "pause the music",
        "resume": "resume the music",
        "next": "skip to the next track",
        "previous": "go back a track",
    }[control.action]
    return f"{action}{_on(control.target)}"


def _summarize_volume(args: BaseModel) -> str:
    volume = _expect(args, VolumeArgs)
    if volume.level_pct is not None:
        return f"set the volume to {volume.level_pct} percent{_on(volume.target)}"
    return f"turn the volume {volume.change}{_on(volume.target)}"


def _summarize_now_playing(args: BaseModel) -> str:
    _expect(args, NowPlayingArgs)
    return "check what is playing"
