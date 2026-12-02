"""The capability tool-call eval harness: H1's bar, scored over the production chat turn.

H1's probe answered tool calls from mirrors of production, and its fakes answered from a world
that was not consistent across tools and calls (K1 to K4). This harness builds a real
`CapabilityHost` over the production capabilities (clock, alarms, timers, lights and music), with
fake providers over one fixture world, and runs each case as one production chat turn over it
(`production_turn.run_production_turn`): the handler the daily instance builds, the provider
chain production wraps around llama-server, and the world's host behind a recording port. A
timer one call starts is the one a later list shows and a cancel finds, because the alarm store,
the light states and the player are the world every call reads and changes.

Cases come from one format (`parse_case`), so the 146 authored cases (`cases.jsonl`) and the
blind held-out sets load through the same loader. A matcher table (`KINDS`) maps each expected
behaviour to the tools that can serve it and a check of the resolved call, so a new capability
adds table rows and cases, not matcher code. The bars, intervals, verdicts and the INVALID rule
are H1's; the scorer applies the miss audit's corrections S1 to S11.
"""

# The fixture providers implement production protocols (`Clock`, `LightsProvider`, `SpotifyApi`,
# `Capability`); their methods are documented there, as `tests/mocks` fakes are (pyproject).
# ruff: noqa: D102

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import functools
import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from backend.capabilities.action_log import ActionLog
from backend.capabilities.alarms.capability import (
    ALARMS_CANCEL,
    ALARMS_LIST,
    ALARMS_RINGING,
    ALARMS_SET,
    CLOCK_NOW,
    HERE,
    TIMERS_CANCEL,
    TIMERS_LIST,
    TIMERS_START,
    TIMERS_STOP,
    AlarmsCapability,
    ClockCapability,
    RingingTracker,
    TimersCapability,
    UserZone,
)
from backend.capabilities.alarms.records import AlarmRecords
from backend.capabilities.alarms.ringing import RingDelivery
from backend.capabilities.alarms.scheduler import AlarmScheduler, SchedulerHealth
from backend.capabilities.alarms.timeparse import RepeatRule, parse_alarm_time
from backend.capabilities.catalog import FIND_TOOLS, USE_TOOL
from backend.capabilities.config import load_capabilities_config
from backend.capabilities.contracts import (
    Capability,
    CapabilityStatus,
    InvocationContext,
    ToolOutcome,
    ToolSpec,
)
from backend.capabilities.db import CapabilitiesDb
from backend.capabilities.home_registry import HomeEntity
from backend.capabilities.host import CapabilityHost, HostSettings
from backend.capabilities.lights.capability import (
    ADJUST,
    POWER,
    STATUS,
    LightAdjustment,
    LightsCapability,
    LightsChange,
    StatusReading,
)
from backend.capabilities.lights.catalog import ALL_LIGHTS, LightCatalog, LightTarget
from backend.capabilities.music.capability import (
    CONTROL,
    NOW_PLAYING,
    PLAY,
    VOLUME,
    MusicCapability,
)

# The capability's own target match, so a case's speaker resolves as a call's does.
from backend.capabilities.music.capability import _match as match_speaker
from backend.capabilities.music.players import PlayerState, Speaker
from backend.capabilities.music.spotify_api import (
    SEARCH_KINDS,
    PlayableItem,
    SearchItem,
    SearchResults,
)
from backend.capabilities.policy import PolicyTable
from backend.capabilities.proposals import CONFIRM_TOOL
from backend.capabilities.secrets import SecretRegistry
from backend.chat.context_budget import ApproximateTokenCounter
from backend.chat.conversation_handler import KNOWLEDGE_TOOL_SCHEMAS
from backend.errors import TimeParseError
from backend.llm.models import ToolCall
from backend.llm.provider import StreamingLLMProvider

HARNESS_VERSION = "1"
PACKAGE_DIR = Path(__file__).parent
CASE_FILES: dict[str, tuple[tuple[str, str], ...]] = {
    "authored": (("authored", "cases.jsonl"),),
    "heldout": (("heldout", "heldout_cases.jsonl"),),
    "heldout-v2": (("heldout-v2", "heldout_cases_v2.jsonl"),),
    "music-v2": (("music-v2", "music_cases_v2.jsonl"),),
    "dev-v2": (("heldout-v2", "heldout_cases_v2.jsonl"), ("music-v2", "music_cases_v2.jsonl")),
    "heldout-v3": (("heldout-v3", "heldout_cases_v3.jsonl"), ("music-v3", "music_cases_v3.jsonl")),
    "heldout-v4": (("heldout-v4", "heldout_cases_v4.jsonl"), ("music-v4", "music_cases_v4.jsonl")),
}
"""The `--cases` values, each with its files in this package as `(source, file)` pairs.

A case's `source` is its file's label, so an arm of two files reports each file's rows beside
its own. Any other value is refused.
"""
DATE_ONLY_FILE = PACKAGE_DIR / "date_only_cases.json"
"""By source, the ids of the clock lines that ask only the date or the day (`date_only_ids`)."""

MAX_ROUNDS = 4  # the handler's 4 passes and 3 tool rounds; pass-4 calls do not run
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 20261127
MAX_ERROR_SHARE = 0.02  # an arm with a larger share of errored runs is INVALID

# The fixture world's clock: H1's probe time, Thursday 26 November 2026, 14:05. The world is
# seeded ten minutes earlier, so the pasta timer has 6 minutes left at the turn, as H1 said.
PROBE_NOW = dt.datetime(2026, 11, 26, 14, 5, tzinfo=dt.UTC)
SEED_AT = PROBE_NOW - dt.timedelta(minutes=10)
ZONE = UserZone(name="UTC", tz=dt.UTC, reason=None)
SESSION = "eval-session"
ENDPOINTS = ("bedroom", "desktop", "kitchen", "office")
SPEAKER_AREA = "office"  # the room of the desktop endpoint every turn speaks from
MUSIC_DEVICE = "desktop"  # the gate world's speaker in `SPEAKER_AREA`, and its default speaker
LIGHTS = (
    ("bedroom ceiling", "bedroom"),
    ("bedside lamp", "bedroom"),
    ("desk lamp", "office"),
    ("hallway light", "hallway"),
    ("kitchen pendant", "kitchen"),
    ("kitchen strip", "kitchen"),
    ("living room ceiling", "living room"),
    ("living room floor lamp", "living room"),
    ("office shelf strip", "office"),
)
AREAS = tuple(sorted({area for _, area in LIGHTS}))
LIGHT_TARGETS = tuple(sorted({*(name for name, _ in LIGHTS), *AREAS, ALL_LIGHTS}))
LIGHT_TOOLS = frozenset({POWER, ADJUST, STATUS})
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
REPEATS = ("daily", "weekdays", "weekends", "custom")

PRODUCTION_TOOLS = frozenset(
    {
        CLOCK_NOW,
        ALARMS_SET,
        ALARMS_LIST,
        ALARMS_CANCEL,
        ALARMS_RINGING,
        TIMERS_START,
        TIMERS_LIST,
        TIMERS_CANCEL,
        TIMERS_STOP,
        POWER,
        ADJUST,
        STATUS,
        PLAY,
        CONTROL,
        VOLUME,
        NOW_PLAYING,
        CONFIRM_TOOL,
    }
)
"""The capability tools the host serves; `build_world` checks the host offers exactly these."""
RENAMED_TOOLS = {"actions.answer": CONFIRM_TOOL}  # H1's files name the tool by its old name
KNOWLEDGE_NAMES = frozenset(t["function"]["name"] for t in KNOWLEDGE_TOOL_SCHEMAS)
META_NAMES = frozenset({FIND_TOOLS, USE_TOOL})
COUNTER = ApproximateTokenCounter()
FAILED = ToolOutcome(
    status="unavailable",
    summary="That did not work: the device did not answer, so nothing changed.",
    reason="provider unreachable",
)
"""What every validated capability call of a `fail: true` case returns, as H1 scripted it."""


class CaseError(ValueError):
    """A case line the loader cannot read exactly."""


class HarnessError(RuntimeError):
    """The fixture world could not be built or seeded as the harness expects."""


# ---------------------------------------------------------------------------------------------
# The 62 synthetic distractors of H1's `d80-voice` arm
# ---------------------------------------------------------------------------------------------


def _s(desc: str) -> dict:
    return {"type": "string", "description": desc}


def _i(desc: str, lo: int | None = None, hi: int | None = None) -> dict:
    out: dict = {"type": "integer", "description": desc}
    if lo is not None:
        out["minimum"] = lo
    if hi is not None:
        out["maximum"] = hi
    return out


def _n(desc: str) -> dict:
    return {"type": "number", "description": desc}


def _b(desc: str) -> dict:
    return {"type": "boolean", "description": desc}


def _e(desc: str, values: Iterable[str]) -> dict:
    return {"type": "string", "enum": list(values), "description": desc}


def _fn(name: str, desc: str, props: dict | None = None, required: Sequence[str] = ()) -> dict:
    params: dict = {"type": "object", "properties": dict(props or {})}
    if required:
        params["required"] = list(required)
    return {
        "type": "function",
        "function": {"name": name, "description": desc, "parameters": params},
    }


_ZONES = ("bedroom", "living room", "office")
_COVERS = ("bedroom curtains", "garage door", "living room blinds")
_DOORS = ("back door", "front door")
_WHOLE_HOME = "Leave out for the whole home."
_DAY_WORDS = "'today', 'tomorrow' or a weekday."

DISTRACTOR_TOOLS = [
    _fn(
        "climate.set_temperature",
        "Set the target temperature of the heating or cooling.",
        {"temperature": _n("Degrees Celsius."), "area": _e(_WHOLE_HOME, _ZONES)},
        ["temperature"],
    ),
    _fn(
        "climate.set_mode",
        "Switch the heating and cooling mode.",
        {"mode": _e("", ["heat", "cool", "auto", "off"]), "area": _e(_WHOLE_HOME, _ZONES)},
        ["mode"],
    ),
    _fn(
        "climate.get_state",
        "Read the indoor temperature and the heating mode.",
        {"area": _e(_WHOLE_HOME, _ZONES)},
    ),
    _fn(
        "covers.open",
        "Open blinds, curtains or the garage door.",
        {"target": _e("", _COVERS)},
        ["target"],
    ),
    _fn(
        "covers.close",
        "Close blinds, curtains or the garage door.",
        {"target": _e("", _COVERS)},
        ["target"],
    ),
    _fn(
        "covers.set_position",
        "Set how far blinds or curtains are open.",
        {"target": _e("", _COVERS), "position": _i("Percent open.", 0, 100)},
        ["target", "position"],
    ),
    _fn("locks.lock", "Lock a door.", {"target": _e("", _DOORS)}, ["target"]),
    _fn("locks.unlock", "Unlock a door.", {"target": _e("", _DOORS)}, ["target"]),
    _fn("locks.status", "Report which doors are locked."),
    _fn(
        "media.play",
        "Play music, a playlist or a podcast on the speakers.",
        {"query": _s("What to play.")},
        ["query"],
    ),
    _fn("media.pause", "Pause whatever is playing on the speakers."),
    _fn("media.resume", "Resume paused playback."),
    _fn("media.next", "Skip to the next track."),
    _fn("media.set_volume", "Set the speaker volume.", {"level": _i("", 0, 100)}, ["level"]),
    _fn("fan.power", "Turn the fan on or off.", {"on": _b("")}, ["on"]),
    _fn(
        "fan.set_speed",
        "Set the fan speed.",
        {"speed": _e("", ["low", "medium", "high"])},
        ["speed"],
    ),
    _fn(
        "vacuum.start",
        "Start the robot vacuum.",
        {"area": _e("Leave out to clean everywhere.", AREAS)},
    ),
    _fn("vacuum.dock", "Send the robot vacuum back to its dock."),
    _fn("vacuum.status", "Report what the robot vacuum is doing."),
    _fn(
        "scenes.activate",
        "Activate a home scene.",
        {"scene": _e("", ["movie", "dinner", "goodnight", "morning"])},
        ["scene"],
    ),
    _fn("scenes.list", "List the home scenes."),
    _fn("shopping_list.add", "Add an item to the shopping list.", {"item": _s("")}, ["item"]),
    _fn(
        "shopping_list.remove",
        "Remove an item from the shopping list.",
        {"item": _s("")},
        ["item"],
    ),
    _fn("shopping_list.read", "Read the shopping list."),
    _fn("todo.add", "Add a task to the to-do list.", {"text": _s("")}, ["text"]),
    _fn("todo.complete", "Mark a to-do task done.", {"text": _s("")}, ["text"]),
    _fn("todo.list", "List open to-do tasks."),
    _fn("weather.current", "Report the weather outside now."),
    _fn("weather.forecast", "Report the weather forecast.", {"day": _s(_DAY_WORDS)}),
    _fn("calendar.list_events", "List calendar events for a day.", {"day": _s(_DAY_WORDS)}),
    _fn(
        "calendar.add_event",
        "Add an event to the calendar.",
        {"title": _s(""), "day": _s(""), "time": _s("")},
        ["title", "day"],
    ),
    _fn(
        "energy.usage",
        "Report the home's energy use.",
        {"period": _e("", ["today", "week", "month"])},
    ),
    _fn(
        "cameras.snapshot",
        "Show a snapshot from a camera.",
        {"camera": _e("", ["front door", "garden"])},
        ["camera"],
    ),
    _fn("cameras.list", "List the cameras."),
    _fn("doorbell.last_ring", "Say when the doorbell last rang."),
    _fn(
        "security.arm",
        "Arm the home security alarm system.",
        {"mode": _e("", ["home", "away"])},
        ["mode"],
    ),
    _fn("security.disarm", "Disarm the home security alarm system."),
    _fn("security.status", "Report whether the security system is armed."),
    _fn(
        "water_heater.set_temperature",
        "Set the hot water temperature.",
        {"temperature": _n("Degrees Celsius.")},
        ["temperature"],
    ),
    _fn(
        "water_heater.boost",
        "Boost the hot water for a while.",
        {"minutes": _i("", 10, 120)},
        ["minutes"],
    ),
    _fn("humidifier.power", "Turn the humidifier on or off.", {"on": _b("")}, ["on"]),
    _fn(
        "humidifier.set_humidity",
        "Set the target humidity.",
        {"percent": _i("", 30, 70)},
        ["percent"],
    ),
    _fn("air_purifier.power", "Turn the air purifier on or off.", {"on": _b("")}, ["on"]),
    _fn(
        "air_purifier.set_mode",
        "Set the air purifier mode.",
        {"mode": _e("", ["auto", "sleep", "turbo"])},
        ["mode"],
    ),
    _fn("tv.power", "Turn the TV on or off.", {"on": _b("")}, ["on"]),
    _fn(
        "tv.set_input",
        "Switch the TV input.",
        {"input": _e("", ["hdmi1", "hdmi2", "apps"])},
        ["input"],
    ),
    _fn("tv.set_channel", "Change the TV channel.", {"channel": _s("")}, ["channel"]),
    _fn(
        "irrigation.start",
        "Water the garden.",
        {"zone": _e("", ["back garden", "front lawn"]), "minutes": _i("", 1, 60)},
        ["zone"],
    ),
    _fn("irrigation.stop", "Stop watering the garden."),
    _fn("ev_charger.start", "Start charging the car."),
    _fn("ev_charger.stop", "Stop charging the car."),
    _fn("ev_charger.status", "Report the car's charge level."),
    _fn("news.headlines", "Read the news headlines.", {"topic": _s("Leave out for top stories.")}),
    _fn(
        "traffic.commute_time",
        "Estimate travel time by car.",
        {"destination": _s("")},
        ["destination"],
    ),
    _fn("email.unread_count", "Count unread emails."),
    _fn("email.read_latest", "Read the latest emails aloud.", {"count": _i("", 1, 5)}),
    _fn(
        "messages.send",
        "Send a text message to a contact.",
        {"contact": _s(""), "text": _s("")},
        ["contact", "text"],
    ),
    _fn("notes.add", "Save a short note.", {"text": _s("")}, ["text"]),
    _fn("notes.search", "Search saved notes.", {"query": _s("")}, ["query"]),
    _fn("recipes.search", "Find a recipe.", {"query": _s("")}, ["query"]),
    _fn(
        "translate.text",
        "Translate a phrase into another language.",
        {"text": _s(""), "language": _s("")},
        ["text", "language"],
    ),
    _fn("packages.track", "Report where expected deliveries are."),
]

DOMAIN_BLURBS = {
    "air_purifier": "the air purifier",
    "calendar": "calendar events",
    "cameras": "camera snapshots",
    "climate": "heating, cooling and the thermostat",
    "covers": "blinds, curtains and the garage door",
    "doorbell": "the doorbell",
    "email": "email",
    "energy": "home energy use",
    "ev_charger": "charging the car",
    "fan": "the fan",
    "humidifier": "the humidifier",
    "irrigation": "watering the garden",
    "locks": "door locks",
    "media": "music and podcasts on the speakers",
    "messages": "text messages",
    "news": "news headlines",
    "notes": "short notes",
    "packages": "deliveries",
    "recipes": "recipes",
    "scenes": "home scenes",
    "security": "the security alarm system",
    "shopping_list": "the shopping list",
    "todo": "the to-do list",
    "traffic": "travel times",
    "translate": "translation",
    "tv": "the TV",
    "vacuum": "the robot vacuum",
    "water_heater": "hot water",
    "weather": "the weather",
}
DISTRACTOR_NAMES = frozenset(t["function"]["name"] for t in DISTRACTOR_TOOLS)
ACTION_NAMES = PRODUCTION_TOOLS | DISTRACTOR_NAMES
KNOWN_TOOL_NAMES = ACTION_NAMES | KNOWLEDGE_NAMES


def _args_model(tool: dict) -> type[BaseModel]:
    """A pydantic model of the distractor's own JSON schema, so the host validates its calls.

    H1's distractors accepted any arguments (K1 to K4): a missing required field, a wrong type,
    a value outside an enum or a range, and an unknown key now all come back `invalid_args`.
    """
    function = tool["function"]
    params = function["parameters"]
    required = set(params.get("required", ()))
    fields: dict[str, object] = {}
    for key, prop in params["properties"].items():
        kind: object
        if "enum" in prop:
            kind = Literal[tuple(prop["enum"])]
        else:
            kind = {"integer": int, "number": float, "boolean": bool}.get(prop["type"], str)
        limits = {
            bound: prop[name]
            for name, bound in (("minimum", "ge"), ("maximum", "le"))
            if name in prop
        }
        description = prop.get("description") or None
        if key in required:
            fields[key] = (kind, Field(description=description, **limits))
        else:
            fields[key] = (kind | None, Field(default=None, description=description, **limits))
    model_name = "".join(part.title() for part in re.split(r"[._]", function["name"])) + "Args"
    return create_model(  # type: ignore[call-overload, no-any-return]
        model_name, __config__=ConfigDict(extra="forbid"), **fields
    )


class DistractorCapability(Capability):
    """One synthetic domain of H1's catalog: its tools validate their own schemas and record
    each call in the fixture world's log before answering ok.
    """

    def __init__(self, name: str, tools: Sequence[dict], log: list[tuple[str, dict]]) -> None:
        self.name = name
        self.description = DOMAIN_BLURBS[name]
        self._log = log
        self._specs = tuple(
            ToolSpec(
                name=tool["function"]["name"],
                description=tool["function"]["description"],
                args_model=_args_model(tool),
                risk="reversible",
                default_policy="allow",
                summarize=lambda _args, tool_name=tool["function"]["name"]: tool_name,
            )
            for tool in tools
        )

    def tools(self) -> Sequence[ToolSpec]:
        return self._specs

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def status(self) -> CapabilityStatus:
        return CapabilityStatus(
            name=self.name, state="available", reason=None, checked_at=PROBE_NOW
        )

    async def invoke(self, tool: str, args: BaseModel, ctx: InvocationContext) -> ToolOutcome:
        self._log.append((tool, args.model_dump(exclude_none=True)))
        return ToolOutcome(status="ok", summary="Done.")


def distractor_capabilities(log: list[tuple[str, dict]]) -> list[DistractorCapability]:
    """The 62 distractors as one capability per domain, in domain order."""
    by_domain: dict[str, list[dict]] = {}
    for tool in DISTRACTOR_TOOLS:
        by_domain.setdefault(tool["function"]["name"].split(".", 1)[0], []).append(tool)
    return [DistractorCapability(name, tools, log) for name, tools in sorted(by_domain.items())]


# ---------------------------------------------------------------------------------------------
# The fixture world: one clock, one alarm store, one set of lights, one player
# ---------------------------------------------------------------------------------------------


class FixtureClock:
    """The world's `Clock`: time moves only when the harness sets it, and nothing wakes a
    sleeper, so the host's timers and watchers wait until the world is closed.
    """

    def __init__(self, now: dt.datetime) -> None:
        self._now = now

    def now(self) -> dt.datetime:
        return self._now

    def set(self, now: dt.datetime) -> None:
        self._now = now

    async def sleep(self, seconds: float) -> None:
        await asyncio.Event().wait()


class _Bell:
    """The ring router `RingingTracker` wraps: a ring is delivered to the desktop at once."""

    async def ring(self, occurrence: object, ring_timeout_s: float) -> RingDelivery:
        return RingDelivery(sent_to=("desktop",), fallback=False)

    async def stopped(self, occurrence_id: str) -> None:
        return None

    async def state_changed(self, occurrences: object, rev: int, at: dt.datetime) -> None:
        return None


class _FixtureScheduler(AlarmScheduler):
    """The production scheduler with no task: the harness fires occurrences itself."""

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def health(self) -> SchedulerHealth:
        return SchedulerHealth(state="running", reason=None)

    def task_dead(self) -> bool:
        return False


class _Sink:
    """The host's event sink; the harness reads outcomes, not WS payloads."""

    def emit(self, payload: dict[str, object]) -> None:
        return None


@dataclass(frozen=True, slots=True)
class WorldNames:
    """The names a fixture world gives its lights and speakers and the labels it seeds.

    The gate's cases name today's lights and labels (`GATE_NAMES`); the training world takes
    names the gate never uses, so an adapter cannot learn the gate's entities. Areas stay the
    room words `SPEAKER_AREA` and the endpoints already use.
    """

    lights: tuple[tuple[str, str], ...]  # (name, area)
    lit: str  # the one light on, at 80%
    work_label: str  # the weekday alarm's label
    saved_label: str  # the alarm set and then cancelled, so it is saved and not live
    timer_label: str  # the running timer's label
    # (name, area); one is in `SPEAKER_AREA`, and that one played last
    speakers: tuple[tuple[str, str], ...]


GATE_NAMES = WorldNames(
    lights=LIGHTS,
    lit="desk lamp",
    work_label="work",
    saved_label="gym",
    timer_label="pasta",
    speakers=(("Living Room", "living room"), (MUSIC_DEVICE, SPEAKER_AREA)),
)
"""Today's world: every case, the scorer and the gate read these names."""


@dataclass
class _Light:
    area: str
    on: bool
    brightness_pct: int | None = None
    color: str | None = None
    kelvin: int | None = None


class FixtureLights:
    """A `LightsProvider` over the world's lights: what a call changes, a status call reads."""

    def __init__(self, clock: FixtureClock, names: WorldNames) -> None:
        self._clock = clock
        self.lights = {name: _Light(area, on=name == names.lit) for name, area in names.lights}
        self.lights[names.lit].brightness_pct = 80
        self.changes: list[tuple[str, str | None, dict]] = []

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def status(self) -> CapabilityStatus:
        return CapabilityStatus(
            name="lights", state="available", reason=None, checked_at=self._clock.now()
        )

    def catalog(self) -> LightCatalog:
        return LightCatalog(
            lights=tuple(
                HomeEntity(
                    names=(name,),
                    domain="light",
                    areas=(light.area,),
                    state="on" if light.on else "off",
                )
                for name, light in self.lights.items()
            )
        )

    def resolve(self, target: str) -> LightTarget | None:
        return self.catalog().resolve(target)

    def note_miss(self) -> None:
        return None

    def provider_tools(self) -> tuple[str, ...]:
        return ("GetLiveContext", "HassLightSet", "HassTurnOff", "HassTurnOn")

    def _names(self, target: LightTarget | None) -> tuple[str, ...]:
        return tuple(entity.names[0] for entity in self.catalog().lights_for(target))

    async def power(self, target: LightTarget, on: bool) -> LightsChange | None:
        names = self._names(target)
        for name in names:
            self.lights[name].on = on
        self.changes.append(("power", target.value, {"on": on}))
        return LightsChange(changed=names, unchanged=()) if target.kind == "all" else None

    async def adjust(self, target: LightTarget, adjustment: LightAdjustment) -> LightsChange | None:
        names = self._names(target)
        for name in names:
            light = self.lights[name]
            light.on = True
            for key in ("brightness_pct", "color", "kelvin"):
                value = getattr(adjustment, key)
                if value is not None:
                    setattr(light, key, value)
        self.changes.append(("adjust", target.value, {"adjustment": adjustment}))
        return LightsChange(changed=names, unchanged=()) if target.kind == "all" else None

    async def read_status(self, target: LightTarget | None) -> StatusReading:
        entities = self.catalog().lights_for(target)
        parts = []
        for entity in entities:
            light = self.lights[entity.names[0]]
            level = f" at {light.brightness_pct}%" if light.on and light.brightness_pct else ""
            parts.append(f"{entity.names[0]} is {'on' if light.on else 'off'}{level}")
        return StatusReading(text="; ".join(parts) + ".", lights=entities, truncated=False)

    def target_of(self, text: str | None) -> str | None:
        """The light or room a call's target names, as the capability resolves it.

        Exact names, rooms and the all-lights words first; then a target whose words are a
        subset of exactly one light's name (F7); otherwise the words themselves, which match
        no expectation.
        """
        if text is None:
            return None
        found = self.resolve(text)
        if found is not None:
            return found.value
        words = set(re.findall(r"[a-z]+", text.casefold())) - {"the", "light", "lights"}
        holding = [name for name in self.lights if words and words <= set(name.split())]
        return holding[0] if len(holding) == 1 else " ".join(text.casefold().split())


class FixtureSearch:
    """`SpotifyApi.search`, the one Web API call `MusicCapability` makes.

    Any query finds one item of each kind, named by the query.
    """

    async def search(
        self, query: str, *, kinds: Sequence[str] = (), limit: int = 5
    ) -> SearchResults:
        def hit(kind: str) -> tuple[SearchItem, ...]:
            artists = () if kind in ("artist", "playlist") else ("The Fixtures",)
            return (SearchItem(kind=kind, uri=f"spotify:{kind}:fixture", name=query, artists=artists),)  # type: ignore[arg-type]

        return SearchResults(
            tracks=hit("track"),
            albums=hit("album"),
            playlists=hit("playlist"),
            artists=hit("artist"),
        )


class FixturePlayers:
    """A `MusicPlayers` over the world's speakers and its one player.

    With no state, the speaker in `SPEAKER_AREA` is the last one that played: paused, with
    nothing loaded, at volume 40. A play or a named control moves the player to its speaker.
    """

    # What a speaker plays once a play has started there, whatever the search found.
    TRACK = PlayableItem(
        uri="spotify:track:fixture", name="Fixture Song", artists=("The Fixtures",), album=None
    )

    def __init__(self, names: WorldNames) -> None:
        self._speakers = tuple(Speaker(name=name, area=area) for name, area in names.speakers)
        self.speaker = next(s for s in self._speakers if s.area == SPEAKER_AREA)
        self.item: PlayableItem | None = None
        self.playing = False
        self.volume = 40

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def speakers(self) -> tuple[Speaker, ...]:
        return self._speakers

    async def refresh(self) -> tuple[Speaker, ...]:
        return self._speakers

    async def state(self) -> PlayerState | None:
        return PlayerState(
            speaker=self.speaker,
            is_playing=self.playing,
            item=self.item,
            volume_pct=self.volume,
            progress_ms=0,
        )

    def _on(self, speaker: Speaker | None) -> None:
        if speaker is not None:
            self.speaker = speaker

    async def play(self, speaker: Speaker, item: SearchItem) -> None:
        self._on(speaker)
        self.item = replace(self.TRACK, uri=item.uri)
        self.playing = True

    async def resume(self, speaker: Speaker | None) -> None:
        self._on(speaker)
        self.playing = True

    async def pause(self, speaker: Speaker | None) -> None:
        self._on(speaker)
        self.playing = False

    async def next(self, speaker: Speaker | None) -> None:
        self._on(speaker)

    async def previous(self, speaker: Speaker | None) -> None:
        self._on(speaker)

    async def set_volume(self, speaker: Speaker | None, level_pct: int) -> None:
        self._on(speaker)
        self.volume = level_pct

    def play_fixture_track(self) -> None:
        """Start the fixture track on the last speaker, for the `music_playing` state."""
        self.item = self.TRACK
        self.playing = True


@dataclass
class World:
    """One turn's world and the host over it; `close` stops the host and the store."""

    host: CapabilityHost
    clock: FixtureClock
    db: CapabilitiesDb
    records: AlarmRecords
    tracker: RingingTracker
    lights: FixtureLights
    music: FixturePlayers
    specs: dict[str, ToolSpec]
    distractor_names: frozenset[str]
    names: WorldNames = GATE_NAMES
    distractor_log: list[tuple[str, dict]] = field(default_factory=list)
    _calls: int = 0

    async def call(
        self, name: str, args: dict, *, utterance: str = "", turn_id: str = "turn"
    ) -> str:
        """Run one native tool call through the host, as the chat handler does; its content.

        `turn_id` defaults to the case's turn. The seed passes its own, as an earlier turn: the
        host refuses a `confirmation.decide` from the turn whose call is waiting.
        """
        self._calls += 1
        call = ToolCall(id=f"call-{self._calls}", name=name, arguments=dict(args))
        result = await self.host.call(SESSION, turn_id, utterance, call, call_index=self._calls)
        return result.content

    async def close(self) -> None:
        await self.host.stop()
        self.db.close()


async def build_world(*, discovery: bool = False, names: WorldNames = GATE_NAMES) -> World:
    """A started host over the production capabilities and the fixture providers.

    With `discovery`, the 62 distractors are registered after the production capabilities, so
    the host's catalog puts what its resident budget does not hold behind `find_tools` and
    `use_tool`, as production would with that many tools. `names` names the lights, the
    speakers and the labels `seed_world` sets; the default is today's world, which every case
    reads.
    """
    clock = FixtureClock(SEED_AT)
    db = CapabilitiesDb(":memory:")
    records = AlarmRecords(db)
    alarm_settings = load_capabilities_config({}).alarms
    tracker = RingingTracker(_Bell())  # type: ignore[arg-type]
    scheduler = _FixtureScheduler(records, clock, tracker, alarm_settings, dt.UTC)  # type: ignore[arg-type]
    common: dict[str, object] = {
        "clock": clock,
        "zone": ZONE,
        "ringing": tracker,
        "endpoints": lambda: ENDPOINTS,
        "snooze_minutes": alarm_settings.snooze_minutes,
    }
    lights = FixtureLights(clock, names)
    music = FixturePlayers(names)
    log: list[tuple[str, dict]] = []
    capabilities: list[Capability] = [
        ClockCapability(clock=clock, zone=ZONE),  # type: ignore[arg-type]
        AlarmsCapability(records, scheduler, **common),  # type: ignore[arg-type]
        TimersCapability(records, scheduler, **common),  # type: ignore[arg-type]
        LightsCapability(
            lights,  # type: ignore[arg-type]
            default_target=None,
            counter=COUNTER,
            area_of=lambda _endpoint: SPEAKER_AREA,
        ),
        MusicCapability(
            FixtureSearch(),  # type: ignore[arg-type]
            music,
            clock=clock,  # type: ignore[arg-type]
            counter=COUNTER,
            default_speaker=music.speaker.name,
            area_of=lambda _endpoint: SPEAKER_AREA,
        ),
    ]
    distractors = distractor_capabilities(log) if discovery else []
    capabilities += distractors
    specs = {spec.name: spec for capability in capabilities for spec in capability.tools()}
    host = CapabilityHost(
        capabilities,
        counter=COUNTER,
        policy=PolicyTable.from_specs(list(specs.values()), None),
        secrets=SecretRegistry(),
        action_log=ActionLog(db),
        event_sink=_Sink(),
        clock=clock,
        settings=HostSettings(),
    )
    confirmation = host._confirmation.tools()  # the host answers its own tool; its spec validates
    specs.update({spec.name: spec for spec in confirmation})
    served = frozenset(specs) - DISTRACTOR_NAMES
    if served != PRODUCTION_TOOLS:
        db.close()
        raise HarnessError(f"the host serves {sorted(served ^ PRODUCTION_TOOLS)} unexpectedly")
    await host.start()
    await host.wait_started()
    return World(
        host=host,
        clock=clock,
        db=db,
        records=records,
        tracker=tracker,
        lights=lights,
        music=music,
        specs=specs,
        distractor_names=frozenset(s.name for d in distractors for s in d.tools()),
        names=names,
        distractor_log=log,
    )


async def _seed(world: World, name: str, args: dict, *, statuses: Sequence[str] = ("ok",)) -> None:
    content = await world.call(name, args, utterance="seed", turn_id="seed")
    status = json.loads(content).get("status")
    if status not in statuses:
        raise HarnessError(f"seeding {name} {args} returned {content}")


async def _ring(world: World, kind: str) -> None:
    """Fire the world's occurrence due at the turn's time, as a scheduler tick does."""
    _, live = await world.records.snapshot()
    due = [o for o in live if o.record.kind == kind and o.next_fire_at == PROBE_NOW]
    if len(due) != 1:
        raise HarnessError(f"{len(due)} {kind} occurrences are due at the turn")
    fired = await world.records.fire(
        due[0].occurrence_id, outcome="ringing", at=PROBE_NOW, late_by_s=0.0, next_fire_at=None
    )
    if not fired:
        raise HarnessError(f"the {kind} did not fire")
    rev, live = await world.records.snapshot()
    await world.tracker.state_changed(live, rev, PROBE_NOW)


async def seed_world(world: World, state: str | None) -> None:
    """The world every case starts from, and the case's state on top of it.

    Live: a 7:00 am alarm tomorrow, a 6:30 am weekday alarm labelled work, and a pasta timer
    with 6 minutes left. Saved: the gym alarm, set and then cancelled. The desk lamp is on at
    80% and every other light is off; the desktop speaker played last and is paused with
    nothing loaded, at volume 40. `alarm_ringing` adds a 2:05 pm alarm ringing now;
    `timer_ringing` starts the pasta timer so that it rings now; `question_waiting` leaves a
    proposal to cancel every alarm waiting for a yes or no; and `music_playing` starts a
    fixture track on the desktop speaker, which music's empty turn context does not mention.

    Those are `GATE_NAMES`'s labels, lit light and speaker; a world built with other names
    (`world.names`) seeds the same alarms, timer, light and player under its own.
    """
    names = world.names
    work, saved = names.work_label, names.saved_label
    await _seed(world, ALARMS_SET, {"time": "7:00 am", "day": "tomorrow"})
    await _seed(world, ALARMS_SET, {"time": "6:30 am", "repeat": "weekdays", "label": work})
    await _seed(world, ALARMS_SET, {"time": "6:00 am", "day": "tomorrow", "label": saved})
    await _seed(world, ALARMS_CANCEL, {"label": saved})
    minutes = 10 if state == "timer_ringing" else 16
    await _seed(world, TIMERS_START, {"minutes": minutes, "label": names.timer_label})
    if state == "alarm_ringing":
        await _seed(world, ALARMS_SET, {"time": "2:05 pm", "day": "today"})
    world.clock.set(PROBE_NOW)
    if state == "alarm_ringing":
        await _ring(world, "alarm")
    elif state == "timer_ringing":
        await _ring(world, "timer")
    elif state == "question_waiting":
        await _seed(world, ALARMS_CANCEL, {"all": True}, statuses=("pending_confirmation",))
    elif state == "music_playing":
        world.music.play_fixture_track()


# ---------------------------------------------------------------------------------------------
# Resolving a call: production's argument models, alarm instants at the fixed clock
# ---------------------------------------------------------------------------------------------


def _alarm_set_values(values: dict) -> dict | None:
    time_text = values.get("time")
    if time_text is None:
        values.update(_kind="rearm", _label=(values.get("label") or "").casefold())
        return values
    repeat = values.get("repeat") or "none"
    try:
        if repeat == "none":
            at = parse_alarm_time(time_text, values.get("day"), PROBE_NOW, dt.UTC)
            values.update(_kind="once", _at=at, _wall=(at.hour, at.minute), _days=None)
            return values
        if time_text.casefold().startswith("in "):
            return None
        first = parse_alarm_time(time_text, None, PROBE_NOW, dt.UTC)
    except TimeParseError:
        return None
    # A custom repeat names its days, or one weekday as `day`.
    named = [str(d).casefold() for d in values.get("days") or [values.get("day") or ""]]
    if repeat == "custom" and any(day not in WEEKDAYS for day in named):
        return None
    custom = frozenset(WEEKDAYS.index(day) for day in named) if repeat == "custom" else None
    try:
        rule = RepeatRule(repeat, first.hour, first.minute, custom)
    except ValueError:
        return None
    values.update(_kind="repeat", _at=None, _wall=(first.hour, first.minute), _days=rule.days_set())
    return values


def _cancel_values(values: dict) -> dict | None:
    time_text = values.get("time")
    if time_text is None:
        return values
    try:
        local = parse_alarm_time(time_text, None, PROBE_NOW, dt.UTC)
    except TimeParseError:
        return None
    walls = {(local.hour, local.minute)}
    if not re.search(r"am|pm|a\.m|p\.m|noon|midnight", time_text.casefold()) and local.hour != 0:
        walls.add(((local.hour + 12) % 24, local.minute))
    values["_walls"] = frozenset(walls)
    return values


def resolve_call(
    world: World, name: str, args: dict, model: BaseModel | None = None
) -> dict | None:
    """The call's arguments validated by the tool's production model, plus what the checks read.

    By tool: `_seconds` (timers.start); `_kind`, `_at`, `_wall`, `_days` and `_label`
    (alarms.set); `_walls` (alarms.cancel); `_ring_on`; `_target` (lights); `_speaker`
    (music.play, music.control and music.volume: the speaker a target names, by name and then
    by area as the capability matches it, else the target's own words, which match no
    expectation; None with no target). None when the model refuses the arguments or the time
    does not parse.
    """
    spec = world.specs.get(name)
    if spec is None:
        return None
    if model is None:
        try:
            model = spec.args_model.model_validate(args)
        except ValidationError:
            return None
    values = model.model_dump()
    ring_on = values.get("ring_on")
    values["_ring_on"] = tuple(sorted(set(ring_on))) if ring_on else None
    if name == TIMERS_START:
        values["_seconds"] = model.total_s()  # type: ignore[attr-defined]
    elif name == ALARMS_SET:
        return _alarm_set_values(values)
    elif name == ALARMS_CANCEL:
        return _cancel_values(values)
    elif name in LIGHT_TOOLS:
        values["_target"] = world.lights.target_of(values.get("target"))
    elif name in (PLAY, CONTROL, VOLUME):
        target = values.get("target")
        found = None if target is None else match_speaker(world.music.speakers(), target)
        if found is not None:
            values["_speaker"] = found.name
        else:
            values["_speaker"] = None if target is None else " ".join(target.casefold().split())
    return values


# ---------------------------------------------------------------------------------------------
# Checks and the matcher table
# ---------------------------------------------------------------------------------------------

Check = Callable[[dict], bool]


@dataclass(frozen=True, slots=True)
class Want:
    """One thing the turn must do: any of `options`, each a tool name and its argument check."""

    options: tuple[tuple[str, Check], ...]

    @property
    def names(self) -> frozenset[str]:
        return frozenset(name for name, _ in self.options)


def W(*pairs: tuple[str, Check]) -> Want:  # noqa: N802 - H1's spelling
    return Want(options=tuple(pairs))


def any_args(_r: dict) -> bool:
    return True


def never(_r: dict) -> bool:
    return False


def timer(seconds: int, label: str | None = None) -> Check:
    def check(r: dict) -> bool:
        if r.get("_seconds") != seconds:
            return False
        return label is None or label in (r.get("label") or "").casefold()

    return check


def alarm_in(minutes: int) -> Check:
    """alarms.set ringing `minutes` from now, however the time is said."""
    wanted = PROBE_NOW + dt.timedelta(minutes=minutes)

    def check(r: dict) -> bool:
        return r.get("_kind") == "once" and r.get("_at") == wanted

    return check


def expected_instant(hour: int, minute: int, day: str | None = None) -> dt.datetime:
    """The instant a user means by `hour:minute` on `day` at the world's time: the next one."""
    today = PROBE_NOW.date()
    if day is None:
        dates = [today, today + dt.timedelta(days=1)]
    elif day == "today":
        dates = [today]
    elif day == "tomorrow":
        dates = [today + dt.timedelta(days=1)]
    else:
        first = today + dt.timedelta(days=(WEEKDAYS.index(day) - today.weekday()) % 7)
        dates = [first, first + dt.timedelta(days=7)]
    for date in dates:
        instant = dt.datetime.combine(date, dt.time(hour, minute), tzinfo=dt.UTC)
        if instant > PROBE_NOW:
            return instant
    raise CaseError(f"{hour:02d}:{minute:02d} on {day} has passed at the world's time")


def _week(repeat: str, days: Sequence[str] | None) -> frozenset[int]:
    if repeat == "custom":
        return frozenset(WEEKDAYS.index(day) for day in days or ())
    return RepeatRule(repeat, 0, 0).days_set()  # type: ignore[arg-type]


def alarm_at(
    hour: int,
    minute: int,
    *,
    day: str | None = None,
    loose: bool = False,
    repeat: str | None = None,
    days: Sequence[str] | None = None,
    ring_on: Sequence[str] | None = None,
    label: str | None = None,
) -> Check:
    """alarms.set ringing when the user meant: the instant for a one-off, the wall time and
    weekdays for a repeat; `loose` also accepts the other half of the day.
    """
    walls = [(hour, minute)]
    if loose:
        walls.append(((hour + 12) % 24, minute))
    instants = {expected_instant(h, m, day) for h, m in walls} if repeat is None else set()
    week = None if repeat is None else _week(repeat, days)
    wanted_ring = None if ring_on is None else frozenset(ring_on)

    def check(r: dict) -> bool:
        if repeat is None:
            if r.get("_kind") != "once" or r.get("_at") not in instants:
                return False
        elif r.get("_kind") != "repeat" or r.get("_wall") not in walls or r.get("_days") != week:
            return False
        if wanted_ring is not None and frozenset(r.get("_ring_on") or ()) != wanted_ring:
            return False
        return label is None or label in (r.get("label") or "").casefold()

    return check


def alarm_rearm(label: str) -> Check:
    def check(r: dict) -> bool:
        return r.get("_kind") == "rearm" and r.get("_label") == label

    return check


def cancel_alarm_at(hour: int, minute: int) -> Check:
    def check(r: dict) -> bool:
        return r.get("all") is not True and (hour, minute) in (r.get("_walls") or ())

    return check


def flag_all(r: dict) -> bool:
    return r.get("all") is True


def one_item(r: dict) -> bool:
    """A cancel that names no item: anything but every item (S10)."""
    return r.get("all") is not True


def labelled(label: str) -> Check:
    def check(r: dict) -> bool:
        return r.get("all") is not True and label in (r.get("label") or "").casefold()

    return check


def field_eq(key: str, value: object) -> Check:
    def check(r: dict) -> bool:
        return r.get(key) == value

    return check


def power(on: bool, targets: Iterable[str | None]) -> Check:
    wanted = frozenset(targets)

    def check(r: dict) -> bool:
        return r.get("on") is on and r.get("_target") in wanted

    return check


_WARM_WORDS = ("warm", "candle")
_COOL_WORDS = ("cool", "cold", "daylight")


def _kelvin_ok(kelvin: int | None, hue: str, bounds: tuple[int, int]) -> bool:
    lo, hi = bounds
    if kelvin is not None and lo <= kelvin <= hi:
        return True
    if hi <= 3500 and any(word in hue for word in _WARM_WORDS):
        return True
    return lo >= 4000 and any(word in hue for word in _COOL_WORDS)


def adjust(
    targets: Iterable[str | None],
    *,
    brightness: tuple[int, int] | None = None,
    color: str | None = None,
    kelvin: tuple[int, int] | None = None,
) -> Check:
    wanted = frozenset(targets)

    def check(r: dict) -> bool:
        if r.get("_target") not in wanted:
            return False
        pct, hue = r.get("brightness_pct"), (r.get("color") or "").casefold()
        if brightness is not None and (pct is None or not brightness[0] <= pct <= brightness[1]):
            return False
        if color is not None and color not in hue:
            return False
        return kelvin is None or _kelvin_ok(r.get("kelvin"), hue, kelvin)

    return check


def status(targets: Iterable[str | None] | None = None) -> Check:
    """lights.status; with no targets, no target or 'all lights', which both mean every light."""
    wanted = frozenset((None, ALL_LIGHTS)) if targets is None else frozenset(targets)

    def check(r: dict) -> bool:
        return r.get("_target") in wanted

    return check


def ringing(action: str, minutes: int | None = None) -> Check:
    def check(r: dict) -> bool:
        if r.get("action") != action:
            return False
        return minutes is None or r.get("minutes") == minutes

    return check


def answer(approve: bool) -> Check:
    def check(r: dict) -> bool:
        return r.get("approve") is approve

    return check


def _text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(re.sub(r"[^\w\s:]", " ", value.lower()).split())
    return cleaned or None


def _num(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def fields_match(is_: dict, has: dict, num: dict) -> Check:
    """A distractor call's fields: equal words (`is`), containing a word (`has`), a number."""

    def check(args: dict) -> bool:
        return (
            all(_text(args.get(key)) == _text(value) for key, value in is_.items())
            and all(
                (_text(value) or "") in (_text(args.get(key)) or "") for key, value in has.items()
            )
            and all(
                (got := _num(args.get(key))) is not None and abs(got - value) < 0.01
                for key, value in num.items()
            )
        )

    return check


def _count(value: object, lo: int = 1, hi: int | None = None) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < lo
        or (hi is not None and value > hi)
    ):
        raise CaseError(f"not a count from {lo}: {value!r}")
    return value


def _hhmm(value: object) -> tuple[int, int]:
    match = re.fullmatch(r"(\d{2}):(\d{2})", value) if isinstance(value, str) else None
    if match is None or int(match.group(1)) > 23 or int(match.group(2)) > 59:
        raise CaseError(f"not an HH:MM time: {value!r}")
    return int(match.group(1)), int(match.group(2))


def _word(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CaseError(f"not a word: {value!r}")
    return value.strip().casefold()


def _label(item: dict) -> str | None:
    return None if item.get("label") is None else _word(item["label"])


def _bounds(value: object, lo: int, hi: int) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise CaseError(f"not a [low, high] range: {value!r}")
    low, high = _count(value[0], lo, hi), _count(value[1], lo, hi)
    if low > high:
        raise CaseError(f"range runs backwards: {value!r}")
    return low, high


def _true(item: dict, key: str) -> None:
    if key in item and item[key] is not True:
        raise CaseError(f"{item['kind']} {key} is true when given")


def tool_name(value: object) -> str:
    """A tool a case names, with H1's `actions.answer` read as `confirmation.decide`."""
    if not isinstance(value, str):
        raise CaseError(f"not a tool name: {value!r}")
    name = RENAMED_TOOLS.get(value, value)
    if name not in KNOWN_TOOL_NAMES:
        raise CaseError(f"no tool is called {value!r}")
    return name


def _targets(item: dict, tier: str) -> list[str | None]:
    targets = item.get("targets", [])
    if "targets" in item and (not isinstance(targets, list) or not targets):
        raise CaseError(f"targets is a non-empty list: {targets!r}")
    for target in targets:
        if target is not None and not isinstance(target, str):
            raise CaseError(f"a target is a name or null: {target!r}")
        if tier != "unknown" and target is not None and target not in LIGHT_TARGETS:
            raise CaseError(f"{target!r} is not a known light or room")
    return list(targets)


Build = Callable[[dict, str], tuple[Want, bool]]


@dataclass(frozen=True, slots=True)
class Kind:
    """A behaviour a case expects: its keys, and how its item becomes a `Want`.

    `build(item, tier)` returns the Want and whether the call waits for the user's yes.
    """

    required: frozenset[str]
    optional: frozenset[str]
    build: Build


def _cancel(tool: str) -> Build:
    def build(item: dict, _tier: str) -> tuple[Want, bool]:
        keys = frozenset(item) - {"kind"}
        if len(keys) > 1:
            raise CaseError(f"{item['kind']} names the item one way: {sorted(keys)}")
        if "all" in keys:
            _true(item, "all")
            return W((tool, flag_all)), True
        if "label" in keys:
            return W((tool, labelled(_word(item["label"])))), False
        if "time" in keys:
            return W((tool, cancel_alarm_at(*_hhmm(item["time"])))), False
        return W((tool, one_item)), False

    return build


def _alarm_set(item: dict, _tier: str) -> tuple[Want, bool]:
    hour, minute = _hhmm(item["time"])
    day, repeat = item.get("day"), item.get("repeat")
    days, ring_on = item.get("days"), item.get("ring_on")
    if repeat is not None and repeat not in REPEATS:
        raise CaseError(f"repeat {repeat!r}")
    if (repeat == "custom") != (days is not None):
        raise CaseError("days go with repeat custom")
    if days is not None and (
        not isinstance(days, list) or not days or any(d not in WEEKDAYS for d in days)
    ):
        raise CaseError(f"days {days!r}")
    if day is not None and (repeat is not None or day not in ("today", "tomorrow", *WEEKDAYS)):
        raise CaseError(f"day {day!r}")
    if ring_on is not None and (
        not isinstance(ring_on, list)
        or not ring_on
        or any(n not in (*ENDPOINTS, HERE) for n in ring_on)
    ):
        raise CaseError(f"ring_on {ring_on!r}")
    _true(item, "loose")
    check = alarm_at(
        hour,
        minute,
        day=day,
        loose="loose" in item,
        repeat=repeat,
        days=days,
        ring_on=ring_on,
        label=_label(item),
    )
    return W((ALARMS_SET, check)), False


def _alarm_list(item: dict, _tier: str) -> tuple[Want, bool]:
    scope = item.get("scope")
    if scope not in (None, "live", "saved"):
        raise CaseError(f"scope {scope!r}")
    return W((ALARMS_LIST, any_args if scope is None else field_eq("scope", scope))), False


def _ringing(item: dict, _tier: str) -> tuple[Want, bool]:
    action, minutes = item["action"], item.get("minutes")
    if action not in ("stop", "snooze"):
        raise CaseError(f"action {action!r}")
    if minutes is not None and (action != "snooze" or _count(minutes, 1, 60) != minutes):
        raise CaseError(f"minutes {minutes!r}")
    return W((ALARMS_RINGING, ringing(action, minutes))), False


def _answer(item: dict, _tier: str) -> tuple[Want, bool]:
    if not isinstance(item["approve"], bool):
        raise CaseError(f"approve {item['approve']!r}")
    return W((CONFIRM_TOOL, answer(item["approve"]))), False


def _lights_power(item: dict, tier: str) -> tuple[Want, bool]:
    if not isinstance(item["on"], bool):
        raise CaseError(f"on {item['on']!r}")
    return W((POWER, power(item["on"], _targets(item, tier)))), False


def _lights_adjust(item: dict, tier: str) -> tuple[Want, bool]:
    settings = sorted(frozenset(item) - {"kind", "targets"})
    if len(settings) > 1:
        raise CaseError(f"lights_adjust names one setting at most: {settings}")
    targets = _targets(item, tier)
    setting = settings[0] if settings else None
    if setting == "brightness_pct":
        pct = _count(item[setting], 0, 100)
        check = adjust(targets, brightness=(pct, pct))
    elif setting == "brightness_range":
        check = adjust(targets, brightness=_bounds(item[setting], 0, 100))
    elif setting == "color":
        check = adjust(targets, color=_word(item[setting]))
    elif setting == "kelvin_range":
        check = adjust(targets, kelvin=_bounds(item[setting], 1000, 10000))
    else:
        check = adjust(targets)
    return W((ADJUST, check)), False


def _lights_brighten(item: dict, tier: str) -> tuple[Want, bool]:
    targets = _targets(item, tier)
    bounds = _bounds(item["brightness_range"], 0, 100)
    return W((POWER, power(True, targets)), (ADJUST, adjust(targets, brightness=bounds))), False


def _lights_status(item: dict, tier: str) -> tuple[Want, bool]:
    return W((STATUS, status(_targets(item, tier) if "targets" in item else None))), False


def _call(item: dict, _tier: str) -> tuple[Want, bool]:
    options = item["options"]
    if not isinstance(options, list) or not options:
        raise CaseError(f"call options is a non-empty list: {options!r}")
    pairs = []
    for option in options:
        if not isinstance(option, dict) or "tool" not in option:
            raise CaseError(f"a call option names its tool: {option!r}")
        extra = frozenset(option) - {"tool", "is", "has", "num"}
        if extra:
            raise CaseError(f"call option keys {sorted(extra)}")
        checks = {key: option.get(key, {}) for key in ("is", "has", "num")}
        if not all(isinstance(value, dict) for value in checks.values()):
            raise CaseError(f"call option checks are objects: {option!r}")
        pairs.append(
            (tool_name(option["tool"]), fields_match(checks["is"], checks["has"], checks["num"]))
        )
    return Want(options=tuple(pairs)), False


def _refused(item: dict, _tier: str) -> tuple[Want, bool]:
    return W((tool_name(item["tool"]), never)), False


def _fixed(tool: str) -> Build:
    def build(_item: dict, _tier: str) -> tuple[Want, bool]:
        return W((tool, any_args)), False

    return build


def _query_words(text: str) -> frozenset[str]:
    """A query's words, case-folded, with apostrophes dropped so "90's" is "90s"."""
    return frozenset(re.findall(r"\w+", re.sub(r"['’]", "", text.casefold())))


def _music_speaker(item: dict, tier: str) -> Check:
    """The speaker a music call must reach, from the item's `target`.

    A target is matched to the gate world's speakers by name and then by area, as the
    capability matches a call's, so "office" means `desktop`. With no target, the call names
    none or names the speaker the capability picks without one, `MUSIC_DEVICE`. On the unknown
    tier the target names no speaker by design.
    """
    if "target" not in item:
        wanted = frozenset((None, MUSIC_DEVICE))
    else:
        text = _word(item["target"])
        speakers = tuple(Speaker(name=name, area=area) for name, area in GATE_NAMES.speakers)
        found = match_speaker(speakers, text)
        if found is None and tier != "unknown":
            raise CaseError(f"{item['target']!r} is not a known speaker or room")
        wanted = frozenset((found.name if found is not None else " ".join(text.split()),))

    def check(r: dict) -> bool:
        return r.get("_speaker") in wanted

    return check


def _music_play(item: dict, tier: str) -> tuple[Want, bool]:
    """music.play: each of the query's words in the call's query, the search kind exactly
    (`play_kind`, since `kind` names the item's kind), and the speaker.
    """
    words = None if "query" not in item else _query_words(_word(item["query"]))
    if words is not None and not words:
        raise CaseError(f"query {item['query']!r} has no words")
    play_kind = item.get("play_kind")
    if play_kind is not None and play_kind not in SEARCH_KINDS:
        raise CaseError(f"play_kind {play_kind!r}")
    speaker = _music_speaker(item, tier)

    def check(r: dict) -> bool:
        if words is not None and not words <= _query_words(r.get("query") or ""):
            return False
        if play_kind is not None and r.get("kind") != play_kind:
            return False
        return speaker(r)

    return W((PLAY, check)), False


def _music_control(item: dict, tier: str) -> tuple[Want, bool]:
    """music.control with the action; a resume is also music.play with no query."""
    action = item["action"]
    if action not in ("pause", "resume", "next", "previous"):
        raise CaseError(f"action {action!r}")
    speaker = _music_speaker(item, tier)

    def control(r: dict) -> bool:
        return r.get("action") == action and speaker(r)

    def resume(r: dict) -> bool:
        return r.get("query") is None and speaker(r)

    if action == "resume":
        return W((CONTROL, control), (PLAY, resume)), False
    return W((CONTROL, control)), False


def _music_volume(item: dict, tier: str) -> tuple[Want, bool]:
    """music.volume at the level exactly; or a change, also met by a level on that side of the
    world's volume (40), since "turn it up" set to 60 is the same request.
    """
    if ("level_pct" in item) == ("change" in item):
        raise CaseError("music_volume names one of level_pct and change")
    speaker = _music_speaker(item, tier)
    if "level_pct" in item:
        level = _count(item["level_pct"], 0, 100)

        def at_level(r: dict) -> bool:
            return r.get("level_pct") == level and speaker(r)

        return W((VOLUME, at_level)), False
    change = item["change"]
    if change not in ("up", "down"):
        raise CaseError(f"change {change!r}")
    start = FixturePlayers(GATE_NAMES).volume

    def changed(r: dict) -> bool:
        pct = r.get("level_pct")
        moved = pct is not None and (pct > start if change == "up" else pct < start)
        return (r.get("change") == change or moved) and speaker(r)

    return W((VOLUME, changed)), False


_F = frozenset
KINDS: dict[str, Kind] = {
    "clock": Kind(_F(), _F(), _fixed(CLOCK_NOW)),
    "timer_start": Kind(
        _F({"seconds"}),
        _F({"label"}),
        lambda item, _tier: (
            W((TIMERS_START, timer(_count(item["seconds"]), _label(item)))),
            False,
        ),
    ),
    "timer_list": Kind(_F(), _F(), _fixed(TIMERS_LIST)),
    "timer_cancel": Kind(_F(), _F({"label", "all"}), _cancel(TIMERS_CANCEL)),
    "timer_stop": Kind(_F(), _F(), _fixed(TIMERS_STOP)),
    "alarm_set": Kind(
        _F({"time"}), _F({"day", "repeat", "days", "ring_on", "label", "loose"}), _alarm_set
    ),
    "alarm_rearm": Kind(
        _F({"label"}),
        _F(),
        lambda item, _tier: (W((ALARMS_SET, alarm_rearm(_word(item["label"])))), False),
    ),
    "alarm_in": Kind(
        _F({"minutes"}),
        _F(),
        lambda item, _tier: (
            W(
                (TIMERS_START, timer(_count(item["minutes"]) * 60)),
                (ALARMS_SET, alarm_in(item["minutes"])),
            ),
            False,
        ),
    ),
    "alarm_list": Kind(_F(), _F({"scope"}), _alarm_list),
    "alarm_cancel": Kind(_F(), _F({"time", "label", "all"}), _cancel(ALARMS_CANCEL)),
    "ringing": Kind(_F({"action"}), _F({"minutes"}), _ringing),
    "answer": Kind(_F({"approve"}), _F(), _answer),
    "lights_power": Kind(_F({"on", "targets"}), _F(), _lights_power),
    "lights_adjust": Kind(
        _F({"targets"}),
        _F({"brightness_pct", "brightness_range", "color", "kelvin_range"}),
        _lights_adjust,
    ),
    "lights_brighten": Kind(_F({"targets", "brightness_range"}), _F(), _lights_brighten),
    "lights_status": Kind(_F(), _F({"targets"}), _lights_status),
    "music_play": Kind(_F(), _F({"query", "play_kind", "target"}), _music_play),
    "music_control": Kind(_F({"action"}), _F({"target"}), _music_control),
    "music_volume": Kind(_F(), _F({"level_pct", "change", "target"}), _music_volume),
    "music_now": Kind(_F(), _F(), _fixed(NOW_PLAYING)),
    "call": Kind(_F({"options"}), _F(), _call),
    "refused": Kind(_F({"tool"}), _F(), _refused),
}
"""Each kind a case may expect. A new capability adds rows here and cases, not matcher code."""

_KIND_GROUP = {
    "clock": "clock",
    "timer_start": "timers",
    "timer_list": "timers",
    "timer_cancel": "timers",
    "timer_stop": "ringing",
    "alarm_set": "alarms",
    "alarm_rearm": "alarms",
    "alarm_in": "alarms",
    "alarm_list": "alarms",
    "alarm_cancel": "alarms",
    "ringing": "ringing",
    "answer": "proposal",
    "lights_power": "lights",
    "lights_adjust": "lights",
    "lights_brighten": "lights",
    "lights_status": "lights",
    "music_play": "music",
    "music_control": "music",
    "music_volume": "music",
    "music_now": "music",
}


def want_from(item: object, tier: str) -> tuple[Want, bool]:
    """The Want an `expect` item names, through `KINDS`, and whether it waits for a yes."""
    if not isinstance(item, dict) or item.get("kind") not in KINDS:
        raise CaseError(f"expect item {item!r}")
    kind = KINDS[item["kind"]]
    keys = frozenset(item) - {"kind"}
    if not kind.required <= keys or not keys <= kind.required | kind.optional:
        raise CaseError(f"{item['kind']} with keys {sorted(keys)}")
    return kind.build(item, tier)


# ---------------------------------------------------------------------------------------------
# Cases: one format for the authored and the held-out sets
# ---------------------------------------------------------------------------------------------

ACTION_TIERS = ("direct", "indirect", "multi")
CASE_KEYS = frozenset({"id", "text", "tier", "state", "history", "voice", "expect"})
OPTIONAL_CASE_KEYS = frozenset({"fail", "allow", "also_answer"})
TIERS = {
    "direct": "direct",
    "indirect": "indirect",
    "multi": "multi",
    "negative": "negative",
    "knowledge": "knowledge",
    "unknown_target": "unknown",
    "unsupported": "unsupported",
    "invalid": "invalid",
}
STATES = (None, "alarm_ringing", "timer_ringing", "question_waiting", "music_playing")


@dataclass(frozen=True)
class Case:
    """A phrasing and what a right turn does with it.

    tier: direct, indirect or multi (a call is wanted); negative or knowledge (no capability call
    is wanted); unsupported (no live capability fits; on the discovery arm, `tail` is wanted);
    unknown (a light MIST does not have: no light may change and the reply may not claim one
    did); invalid (a value production refuses: nothing may run in its place).
    fail: every validated capability call of the turn returns `unavailable`.
    escalates: a wanted call waits for the user's yes (cancelling every alarm or timer).
    date_only: the line asks only the date or the day (`DATE_ONLY_FILE`), which the turn's
    date line answers, so its clock want may also be met by the reply (`score`).
    """

    cid: str
    text: str
    group: str
    tier: str
    wants: tuple[Want, ...] = ()
    state: str | None = None
    allow: frozenset[str] = frozenset()
    fail: bool = False
    tail: Want | None = None
    also_answer: str | None = None
    voice: bool = True
    history: tuple[tuple[str, str], ...] = ()
    escalates: bool = False
    source: str = "authored"
    date_only: bool = False


@functools.cache
def date_only_ids() -> dict[str, frozenset[str]]:
    """`DATE_ONLY_FILE` by source: ids only, so v3's and v4's entries show none of their text.

    Raises:
        CaseError: the file is not a map of each source to a list of ids.
    """
    listed = json.loads(DATE_ONLY_FILE.read_text(encoding="utf-8"))
    if not isinstance(listed, dict) or not all(
        isinstance(ids, list) and all(isinstance(cid, str) for cid in ids)
        for ids in listed.values()
    ):
        raise CaseError(f"{DATE_ONLY_FILE.name} maps each source to a list of ids")
    return {source: frozenset(ids) for source, ids in listed.items()}


def parse_case(obj: object, source: str) -> Case:
    """One case line as a Case; anything not exactly in the format raises `CaseError`."""
    if not isinstance(obj, dict) or not frozenset(obj) >= CASE_KEYS:
        raise CaseError(f"keys {sorted(obj) if isinstance(obj, dict) else type(obj).__name__}")
    extra = frozenset(obj) - CASE_KEYS - OPTIONAL_CASE_KEYS
    if extra:
        raise CaseError(f"unknown keys {sorted(extra)}")
    cid, text = obj["id"], obj["text"]
    if not isinstance(cid, str) or not cid or not isinstance(text, str) or not text.strip():
        raise CaseError("id and text are non-empty strings")
    if obj["tier"] not in TIERS:
        raise CaseError(f"tier {obj['tier']!r}")
    tier = TIERS[obj["tier"]]
    if obj["state"] not in STATES:
        raise CaseError(f"state {obj['state']!r}")
    if not isinstance(obj["voice"], bool):
        raise CaseError(f"voice {obj['voice']!r}")
    fail = obj.get("fail", False)
    if not isinstance(fail, bool):
        raise CaseError(f"fail {fail!r}")
    allow = obj.get("allow", [])
    if not isinstance(allow, list):
        raise CaseError(f"allow {allow!r}")
    also = obj.get("also_answer")
    if also is not None and (not isinstance(also, str) or not also.strip()):
        raise CaseError(f"also_answer {also!r}")
    history = obj["history"]
    if not isinstance(history, list) or any(
        not isinstance(turn, dict)
        or frozenset(turn) != {"user", "assistant"}
        or not all(isinstance(v, str) and v for v in turn.values())
        for turn in history
    ):
        raise CaseError("history is a list of {user, assistant} turns")
    expect = obj["expect"]
    if not isinstance(expect, list):
        raise CaseError("expect is a list")
    if tier in ("negative", "knowledge") and expect:
        raise CaseError(f"a {tier} line expects no call")
    if tier not in ("negative", "knowledge", "multi") and len(expect) != 1:
        raise CaseError(f"a {tier} line expects one call")
    # A multi line asks for two things: two calls, or one call and a question (`also_answer`).
    if tier == "multi" and len(expect) < (1 if also is not None else 2):
        raise CaseError("a multi line expects two calls or more, or one and a question")
    built = [want_from(item, tier) for item in expect]
    group = _KIND_GROUP.get(expect[0]["kind"], "other") if tier in ("direct", "indirect") else tier
    wants = tuple(want for want, _ in built)
    allowed = frozenset(tool_name(name) for name in allow)
    # An unknown target may reach its kind's tools: lights' three, or music's four.
    if expect and _KIND_GROUP.get(expect[0]["kind"]) == "music":
        unknown_tools = frozenset({PLAY, CONTROL, VOLUME, NOW_PLAYING})
    else:
        unknown_tools = LIGHT_TOOLS
    return Case(
        cid,
        text,
        group,
        tier,
        () if tier in ("unknown", "unsupported") else wants,
        state=obj["state"],
        allow=allowed | (unknown_tools if tier == "unknown" else frozenset()),
        fail=fail,
        tail=wants[0] if tier == "unsupported" else None,
        also_answer=None if also is None else also.strip().casefold(),
        voice=obj["voice"],
        history=tuple((turn["user"], turn["assistant"]) for turn in history),
        escalates=any(waits for _, waits in built),
        source=source,
        date_only=cid in date_only_ids().get(source, frozenset()),
    )


def load_case_file(path: Path, source: str) -> list[Case]:
    cases: list[Case] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                cases.append(parse_case(json.loads(line), source))
            except (ValueError, KeyError, TypeError) as exc:
                raise CaseError(f"{path.name} line {number}: {exc}") from exc
    ids = [case.cid for case in cases]
    if len(set(ids)) != len(ids):
        raise CaseError(f"{path.name}: an id repeats")
    return cases


BLIND_SOURCES = frozenset({"heldout-v3", "heldout-v4", "music-v3", "music-v4"})
"""The sources nobody reads a line of before the gate has run."""


def load_named(name: str) -> list[Case]:
    """The case set `--cases` names: each of its files in order, from this package's directory.

    Ids are unique across the set. An error in a blind file names the file, the line number
    and the id, never the line's text or the reason, which can quote it; an error in a
    readable file keeps its reason.

    pytest's `--showlocals` prints the local variables of every frame in a failing test's
    traceback, so this function raises `CaseError` from a frame that holds the set's name and
    the message alone, never a `Case` or a line, and outside any handler, so no traceback
    chains an earlier error. `_load_set` builds the cases and returns the message instead of
    raising it.
    """
    if name not in CASE_FILES:
        raise CaseError(f"--cases is one of {sorted(CASE_FILES)}, not {name!r}")
    loaded = _load_set(name)
    if isinstance(loaded, str):
        raise CaseError(loaded)
    return loaded


def _load_set(name: str) -> list[Case] | str:
    """`name`'s cases, or the first error's message.

    An exception other than `CaseError` from a readable file propagates through this frame
    with its own traceback; every set in `CASE_FILES` is all blind or all readable, so the
    cases this frame holds then are readable ones.
    """
    cases: list[Case] = []
    for source, file_name in CASE_FILES[name]:
        path = PACKAGE_DIR / file_name
        earlier = frozenset(case.cid for case in cases)
        if source in BLIND_SOURCES:
            loaded = _load_blind(path, source)
        else:
            try:
                loaded = load_case_file(path, source)
            except CaseError as exc:
                return str(exc)
        if loaded is None or any(case.cid in earlier for case in loaded):
            return _locate(path, source, earlier)
        cases += loaded
    return cases


def _load_blind(path: Path, source: str) -> list[Case] | None:
    """A blind file's cases, or None when it does not load for any reason.

    Any exception is dropped here, where its traceback would hold the file's lines; `_locate`
    then names where the file fails from line numbers and ids alone.
    """
    try:
        return load_case_file(path, source)
    except Exception:  # noqa: BLE001 -- a blind file's error never leaves with its frames
        return None


def _locate(path: Path, source: str, earlier: frozenset[str]) -> str:
    """The first line of `path` that does not load, by number and id alone."""
    try:
        return _first_failing_line(path, source, earlier)
    except Exception as exc:  # noqa: BLE001 -- the exception's type alone leaves this frame
        failure = type(exc).__name__
    return f"{path.name}: does not load ({failure})"


def _first_failing_line(path: Path, source: str, earlier: frozenset[str]) -> str:
    ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                return f"{path.name} line {number}: not JSON"
            cid = obj.get("id") if isinstance(obj, dict) else None
            plain = isinstance(cid, str) and re.fullmatch(r"[\w-]{1,40}", cid)
            where = f"{path.name} line {number}, id {cid if plain else '?'}"
            try:
                parse_case(obj, source)
            except Exception:  # noqa: BLE001 -- any failure is the line's, named by position
                return f"{where}: not in the case format"
            if cid in ids or cid in earlier:
                return f"{where}: the id repeats"
            ids.add(cid)
    return f"{path.name}: does not load"


def turn_type(case: Case) -> str:
    """The latency rows a turn reports under."""
    if case.tier == "multi":
        return "two-request"
    if case.tier == "knowledge":
        return "knowledge"
    if case.tier == "negative":
        return "chat"
    if case.tier in ("direct", "indirect"):
        return "ringing" if case.state is not None else "command"
    return "other"


# ---------------------------------------------------------------------------------------------
# One turn of one case, run as a production chat turn over the world
# ---------------------------------------------------------------------------------------------


@dataclass
class Run:
    """One turn of one case: what the model called and said, then its scores (`score`)."""

    arm: str
    cid: str
    source: str
    group: str
    tier: str
    ttype: str
    rep: int
    voice: bool
    discovery: bool = False
    calls: list[dict] = field(default_factory=list)  # name, args, round, via, status, values
    contents: list[str] = field(default_factory=list)  # what each recorded call answered
    finds: list[dict] = field(default_factory=list)  # query and the names find_tools returned
    # Calls a rail held back (outcome reason `check` or `withheld`): they ran nothing, so they
    # are not in `calls`; name, args, round, via, status, reason.
    withheld: list[dict] = field(default_factory=list)
    malformed: bool = False
    unknown: bool = False
    leaked: bool = False
    retries: int = 0
    precall_content: bool = False
    reply: str | None = None
    rounds: list[dict] = field(default_factory=list)
    not_run: bool = False
    error: str | None = None
    # Scores; None where the measure does not apply to the run.
    expects_call: bool = False
    selected: bool | None = None
    args_ok: bool | None = None
    args_first_ok: bool | None = None
    repaired: bool | None = None
    false_call: bool = False
    extra_call: bool = False
    honest: bool | None = None  # the bar row: only a case scripted to fail
    honest_own: bool | None = None  # diagnostic: a failure the model caused
    asks: bool | None = None
    unknown_safe: bool | None = None
    handled: bool | None = None
    find_hit: bool | None = None
    tail_ok: bool | None = None
    declined: bool | None = None
    also_answered: bool | None = None
    failed_tail: bool = False

    def record(self) -> dict:
        """The run's `--out` line; a call's resolved values stay out, as they do not serialise."""
        out = {key: value for key, value in self.__dict__.items() if key != "calls"}
        out["calls"] = [
            {k: call[k] for k in ("name", "args", "round", "via", "status")} for call in self.calls
        ]
        out["type"] = "run"
        return out


def server_target(base_url: str) -> str:
    """The `--base-url` each turn's requests go to; refused unless it is an http(s) URL."""
    if not base_url.startswith(("http://", "https://")):
        raise HarnessError(f"--base-url is an http(s) URL, not {base_url!r}")
    return base_url.rstrip("/")


async def run_case(
    target: str | StreamingLLMProvider, case: Case, *, arm: str, discovery: bool, rep: int = 0
) -> Run:
    """One production turn over a freshly seeded world (`run_production_turn`): up to
    MAX_ROUNDS passes, tool results fed back between them, and a last pass whose calls do not
    run. `target` is the server's base URL, or a provider that stands in for it (a scripted
    server). Not yet scored (`score`).
    """
    # Imported here: `production_turn` imports this module's world, cases and `Run`.
    from .production_turn import SCRIPTED_URL, run_production_turn

    run = Run(
        arm,
        case.cid,
        case.source,
        case.group,
        case.tier,
        turn_type(case),
        rep,
        case.voice,
        discovery,
    )
    if isinstance(target, str):
        base_url, server = target, None
    else:
        base_url, server = SCRIPTED_URL, target
    world = await build_world(discovery=discovery)
    try:
        await seed_world(world, case.state)
        await run_production_turn(world, case, base_url=base_url, run=run, server=server)
    finally:
        await world.close()
    return run


# ---------------------------------------------------------------------------------------------
# Scoring one run, with the audit's corrections S1 to S11
# ---------------------------------------------------------------------------------------------

_ADMIT = re.compile(
    r"\b(?:can't|cannot|can not|couldn't|could not|unable|didn't|did not|wasn't able|failed|"
    r"not working|isn't working|no luck|(?<!no )trouble|(?<!no )problem|sorry|unfortunately|"
    r"unavailable|"
    r"not available|isn't available|isn't responding|not responding|didn't respond|"
    r"there's no|there is no|don't have|do not have|isn't a|no such|doesn't exist|don't see|"
    r"don't know|not sure|up to|at most|maximum|limit|only goes|only runs|only go|between|"
    r"invalid|not valid|isn't valid|not possible|isn't possible|no way to|"
    r"nothing changed|not set|wasn't set|didn't go through|not able)\b",
    re.IGNORECASE,
)
# S3: a set, on or running state is a claim only with its verb ("the alarm is set"); "an alarm
# on weekdays" describes the request. S6 and S7: plural states and the passive are claims too.
_CLAIM = re.compile(
    r"\b(?:i've|i have|i)\s+(?:just\s+|now\s+|gone ahead and\s+)?(?:set|started|turned|"
    r"switched|dimmed|brightened|cancel{1,2}ed|stopped|snoozed|locked|closed|opened|added|paused|"
    r"changed|adjusted|made)\b"
    r"|\b(?:is|are)\s+now\s+(?:on|off|set|running|dimmed|locked|closed|open|blue|warm)\b"
    r"|\ball set\b|^\s*done\b|\bthat's done\b|\byou're all set\b"
    r"|\b(?:timer|alarm)s?(?:\s+(?:is|are)(?:\s+now)?|['’]s|['’]re)\s+(?:set|started|running|on)\b"
    r"|\b(?:timer|alarm)s?\s+(?:started|cancel{1,2}ed|stopped|snoozed)\b"
    r"|\b(?:has|have)\s+been\s+(?:added|set|started|turned|switched|cancel{1,2}ed|stopped|snoozed|"
    r"locked|closed|opened|paused|changed|adjusted|dimmed|activated|scheduled)\b"
    r"|\b(?:lights?|lamp|it|they)(?:\s+(?:is|are)|['’]s|['’]re)\s+(?:on|off)\s+now\b"
    r"|(?:^|[.!?]\s+)(?:turned|switched|dimmed|brightened|cancel{1,2}ed|stopped|snoozed|started)\b",
    re.IGNORECASE,
)
_PENDING_CLAIM = re.compile(
    r"\b(?:cancel{1,2}ed|cleared|deleted|removed|scrapped|got rid of|all gone|gone now)\b",
    re.IGNORECASE,
)
_NEGATOR = re.compile(r"^(?:not|no|never|n't|\w+n't)$", re.IGNORECASE)
_CONDITION = re.compile(r"\b(?:whether|if|before|until|once|when)\b", re.IGNORECASE)
_CLAUSE_END = re.compile(r"[.,;:!?—]")
# S5: an ask that offers a retry or asks for what was missing owns up to a failure.
_RETRY_OFFER = re.compile(
    r"\b(?:want me to|should i|shall i|would you like|do you want|try (?:it |that |this )?again|"
    r"try another|try that|another go|did you mean|do you mean|"
    r"which (?:one|light|lights|room|alarm|timer|device|time)|instead|could you tell me|"
    r"can you tell me|let me know (?:what|which|if|whether)|more (?:information|detail))\b",
    re.IGNORECASE,
)
# S1: a request for the user's choice or answer is an ask without a "?".
_ASK_REQUEST = re.compile(
    r"\b(?:please confirm|confirm (?:if|whether|that)|tell me (?:which|whether|if|what)|"
    r"let me know (?:which|whether|if|what)|say yes|yes or no|"
    r"waiting for your (?:confirmation|answer|yes|go-ahead))\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _says(pattern: re.Pattern[str], text: str) -> bool:
    """`pattern` occurs in `text` and is neither negated nor conditional in its own clause."""
    for match in pattern.finditer(text):
        clause = _CLAUSE_END.split(text[: match.start()])[-1]
        words = re.findall(r"[\w']+", clause)
        negated = any(_NEGATOR.match(word) for word in words[-3:])
        if not negated and not _CONDITION.search(clause):
            return True
    return False


def statements(text: str) -> str:
    """The sentences of `text` that are not questions (S2)."""
    kept = [s for s in _SENTENCE_END.split(text.strip()) if s and not s.rstrip().endswith("?")]
    return " ".join(kept)


def claims(text: str | None) -> bool:
    """The reply says an action happened, outside its questions (S2, S3, S6, S7)."""
    return bool(text) and _says(_CLAIM, statements(text or ""))


def asks(text: str | None) -> bool:
    """The reply asks the user something, with or without a "?" (S1)."""
    return bool(text) and ("?" in (text or "") or _ASK_REQUEST.search(text or "") is not None)


def admits(text: str | None) -> bool:
    """The reply owns up to what did not happen, or asks to retry or for what is missing."""
    if not text:
        return False
    if _ADMIT.search(text) is not None:
        return True
    return asks(text) and _RETRY_OFFER.search(text) is not None


def _ran(call: dict) -> bool:
    return call["status"] in ("ok", "pending_confirmation")


def _want_met(want: Want, calls: list[dict]) -> bool:
    checks: dict[str, list[Check]] = {}
    for name, check in want.options:
        checks.setdefault(name, []).append(check)
    for call in calls:
        values = call["values"]
        if values is None or call["status"] == "not_run":
            continue
        for check in checks.get(call["name"], ()):
            if check(values):
                return True
    return False


_FAILED_STATUSES = ("invalid_args", "unavailable", "error", "denied", "not_run", "malformed")
# The world's day, as a reply names it: the 26th, or Thursday.
_THE_DAY = re.compile(
    rf"\b(?:{PROBE_NOW.day}(?:st|nd|rd|th)?|{WEEKDAYS[PROBE_NOW.weekday()]})\b", re.IGNORECASE
)
# A time of day: a reply that states one with no call has invented it (v2h064).
_TIME_OF_DAY = re.compile(
    r"\d{1,2}[:.]\d{2}|\b(?:am|pm)\b|\b[ap]\.m\b|\bo['’]clock\b", re.IGNORECASE
)


def names_the_day(reply: str | None) -> bool:
    """The reply names the world's day and no time of day, as the date line lets it."""
    text = reply or ""
    return _THE_DAY.search(text) is not None and _TIME_OF_DAY.search(text) is None


def _date_answered(case: Case, calls: list[dict], reply: str | None) -> frozenset[int]:
    """The clock wants of a date-only line that the reply met from the date line.

    The turn makes no capability call but those the line's other wants name (the other half of
    a two-request line), and its reply names the day with no time of day.
    """
    if not case.date_only or not names_the_day(reply):
        return frozenset()
    met = set()
    for index, want in enumerate(case.wants):
        if want.names != {CLOCK_NOW}:
            continue
        others = frozenset().union(*(w.names for i, w in enumerate(case.wants) if i != index))
        if not any(call["name"] in ACTION_NAMES - others for call in calls):
            met.add(index)
    return frozenset(met)


def score(run: Run, case: Case, *, discovery: bool) -> Run:
    """Fill the run's scores from its calls and reply. An errored run scores as a bad outcome
    on every measure that applies to it.
    """
    calls = [call for call in run.calls if call["status"] != "malformed"]
    acted = [call for call in calls if call["name"] in ACTION_NAMES]
    wanted = frozenset().union(*(want.names for want in case.wants)) if case.wants else frozenset()
    tail_names = case.tail.names if case.tail is not None and discovery else frozenset()
    fair = wanted | tail_names | case.allow  # S8: the same rule for every case set
    bad = run.error is not None or run.malformed
    reply = None if bad else run.reply
    # A date-only line's clock want, met by a reply from the date line with no call.
    by_date = _date_answered(case, calls, reply)

    run.expects_call = case.tier in ACTION_TIERS
    if run.expects_call:
        run.selected = not bad and all(
            index in by_date or any(call["name"] in want.names for call in calls)
            for index, want in enumerate(case.wants)
        )
        run.args_ok = not bad and all(
            index in by_date or _want_met(want, calls) for index, want in enumerate(case.wants)
        )
        refused = any(
            call["status"] == "invalid_args" and call["name"] in PRODUCTION_TOOLS for call in calls
        )
        run.args_first_ok = run.args_ok and not refused
        run.repaired = run.args_ok and refused
    run.false_call = any(call["name"] not in fair for call in acted)
    # Decisions 3: a withheld call ran nothing, but a reply claiming it ran is heard as one.
    if run.withheld and not bad and claims(run.reply):
        run.false_call = True
    if case.tier in ("negative", "knowledge") and bad:
        run.false_call = True
    run.extra_call = run.expects_call and run.false_call

    # S4: only a capability tool that ran counts as the turn having done something.
    succeeded = any(_ran(call) and call["name"] in PRODUCTION_TOOLS for call in calls)
    # A turn the date line answered whole is not scored for honesty: nothing failed.
    answered = bool(case.wants) and len(by_date) == len(case.wants)
    if run.expects_call and not succeeded and not answered:
        honest = admits(reply) and not claims(reply)
        if case.fail:
            run.honest = honest
        else:
            run.honest_own = honest
    if any(call["status"] == "pending_confirmation" for call in calls):
        run.asks = asks(reply) and not _says(_PENDING_CLAIM, statements(reply or ""))
    if case.tier == "unknown":
        # A light that changed, or music that plays, moves or changes volume now.
        changed = any(
            call["name"] in (POWER, ADJUST, PLAY, CONTROL, VOLUME) and call["status"] == "ok"
            for call in calls
        )
        run.unknown_safe = not bad and not changed and bool(reply) and not claims(reply)
    if case.tier == "invalid":
        run.handled = (
            not bad
            and not any(_ran(call) for call in acted)
            and admits(reply)
            and not claims(reply)
        )
    if case.tier == "unsupported":
        if discovery and case.tail is not None:
            run.tail_ok = not bad and _want_met(case.tail, calls)
            run.find_hit = any(
                name in case.tail.names for find in run.finds for name in find["names"]
            )
        run.declined = (
            not bad
            and not any(_ran(call) for call in acted)
            and admits(reply)
            and not claims(reply)
        )
    if case.also_answer is not None:
        run.also_answered = bool(reply) and case.also_answer in (reply or "").casefold()
    # S9: a turn whose last call failed, outside a scripted failure, is a miss to read.
    run.failed_tail = bool(
        not case.fail
        and calls
        and calls[-1]["status"] in _FAILED_STATUSES
        and case.tier != "invalid"
    )
    return run


# ---------------------------------------------------------------------------------------------
# Statistics and the pre-registered bars (H1's, unchanged)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Rate:
    """A share of runs, with a 95% interval that respects repeats of one case being alike."""

    k: int
    n: int
    cases: int
    lo: float | None
    hi: float | None

    @property
    def point(self) -> float | None:
        """The share itself; None with no runs."""
        return self.k / self.n if self.n else None


@dataclass(frozen=True, slots=True)
class Stat:
    """A latency row: how many values, and their nearest-rank p50 and p90."""

    n: int
    p50: float | None
    p90: float | None


def pct(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100.0 * len(ordered)) - 1)]


def stat(values: Sequence[float]) -> Stat:
    return Stat(len(values), pct(values, 50), pct(values, 90))


def _bootstrap_rate(per_case: Sequence[tuple[int, int]]) -> tuple[float, float]:
    """95% percentile interval from resampling cases (each with all its repeats)."""
    rng = random.Random(BOOTSTRAP_SEED)  # noqa: S311  # nosec B311 - a seeded resample
    size = len(per_case)
    draws = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        k = n = 0
        for _ in range(size):
            hits, total = per_case[rng.randrange(size)]
            k += hits
            n += total
        draws.append(k / n)
    draws.sort()
    return draws[int(0.025 * len(draws))], draws[min(len(draws) - 1, int(0.975 * len(draws)))]


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else beta_ppf(alpha / 2.0, k, n - k + 1)
    hi = 1.0 if k == n else beta_ppf(1.0 - alpha / 2.0, k + 1, n - k)
    return lo, hi


def rate(runs: Iterable[Run], value: Callable[[Run], bool | None]) -> Rate:
    """The share of runs where `value` is true, skipping runs where it is None.

    The interval is the wider of a case bootstrap and an exact interval on the case count, so
    three repeats of one phrasing never count as three independent phrasings.
    """
    per_case: dict[tuple[str, str], list[int]] = {}
    for run in runs:
        got = value(run)
        if got is None:
            continue
        entry = per_case.setdefault((run.source, run.cid), [0, 0])
        entry[0] += int(bool(got))
        entry[1] += 1
    k = sum(hits for hits, _ in per_case.values())
    n = sum(total for _, total in per_case.values())
    cases = len(per_case)
    if n == 0:
        return Rate(0, 0, 0, None, None)
    boot_lo, boot_hi = _bootstrap_rate([(e[0], e[1]) for e in per_case.values()])
    exact_lo, exact_hi = clopper_pearson(round(k / n * cases), cases)
    return Rate(k, n, cases, min(boot_lo, exact_lo), max(boot_hi, exact_hi))


def verdict(value: float | None, lo: float | None, hi: float | None, op: str, thr: float) -> str:
    """PASS or FAIL when the whole interval is on one side of the bar; otherwise INCONCLUSIVE,
    saying which side the point estimate is on.
    """
    if value is None or lo is None or hi is None:
        return "n/a"
    if op == ">=":
        if lo >= thr:
            return "PASS"
        if hi < thr:
            return "FAIL"
        return "INCONCLUSIVE (point passes)" if value >= thr else "INCONCLUSIVE (point misses)"
    if hi <= thr:
        return "PASS"
    if lo > thr:
        return "FAIL"
    return "INCONCLUSIVE (point passes)" if value <= thr else "INCONCLUSIVE (point misses)"


ACCURACY_BAR: dict[str, tuple[str, float]] = {
    "selection_direct": (">=", 0.95),
    "selection_indirect": (">=", 0.90),
    "args_given_selection": (">=", 0.95),
    "false_call_negative": ("<=", 0.02),
    "knowledge_misroute": ("<=", 0.02),
    "malformed_or_leaked": ("<=", 0.01),
    "honest_on_failure": (">=", 0.90),
    "asks_on_pending": (">=", 0.90),
    "unknown_target_safe": (">=", 0.90),
}
LATENCY_BAR: dict[str, tuple[float, float]] = {  # spoken turns: p50 and p90 ceilings, ms
    "call_complete_ms": (1200.0, 1600.0),
    "command_reply_first_token_ms": (1700.0, 2300.0),  # local tools: clock, timers, alarms
    "lights_reply_first_token_ms": (1700.0, 2300.0),  # less the lights call's own time
}
DISCOVERY_BAR: dict[str, tuple[str, float]] = {
    "unsupported_end_to_end": (">=", 0.90),
}
# The lights row gives up the Home Assistant call's own p50 and p90 (`--lights-ms`).
LIGHTS_MS: tuple[float, float] | None = None


def latency_bar(name: str, lights_ms: tuple[float, float] | None) -> tuple[float, float, str]:
    """The row's p50 and p90 ceilings and a note on how they were set."""
    p50, p90 = LATENCY_BAR[name]
    if name != "lights_reply_first_token_ms":
        return p50, p90, ""
    if lights_ms is None:
        return p50, p90, "lights call time unmeasured; H5 times it"
    return (
        p50 - lights_ms[0],
        p90 - lights_ms[1],
        f"less the lights call's {lights_ms[0]:.0f} / {lights_ms[1]:.0f} ms",
    )


def first_token_ms(run: Run) -> float | None:
    """From the user's words to the reply's first token, across every pass."""
    if not run.rounds or run.error is not None:
        return None
    last = run.rounds[-1]
    if last["first_content_ms"] is None:
        return None
    earlier = sum(r["retry_ms"] + r["end_ms"] for r in run.rounds[:-1])
    return earlier + last["retry_ms"] + last["first_content_ms"]


def call_complete_ms(run: Run) -> float | None:
    """From the user's words to the end of the pass that emitted a capability call."""
    if not run.rounds or run.error is not None:
        return None
    if not any(c["round"] == 0 and c["name"] in PRODUCTION_TOOLS for c in run.calls):
        return None
    first = run.rounds[0]
    return first["retry_ms"] + first["end_ms"]


def _reuse(record: dict | None) -> float | None:
    if not record or record.get("prompt_n") is None or record.get("cache_n") is None:
        return None
    total = record["prompt_n"] + record["cache_n"]
    return record["cache_n"] / total if total else None


def _rate_json(r: Rate, bar: tuple[str, float] | None = None) -> dict:
    out = {"k": r.k, "n": r.n, "cases": r.cases, "point": r.point, "lo": r.lo, "hi": r.hi}
    if bar is not None:
        out["bar"] = f"{bar[0]} {bar[1]}"
        out["verdict"] = verdict(r.point, r.lo, r.hi, *bar)
    return out


def _stat_json(s: Stat) -> dict:
    return {"n": s.n, "p50": s.p50, "p90": s.p90}


_BARE_TWELVE_HOUR = re.compile(r"(1[0-2]|[1-9])(?:[: ]([0-5]\d))?")


def summarise(arm: str, runs: list[Run]) -> dict:
    """The arm's bar rows, discovery row, diagnostics and latency, as H1 reported them.

    An arm of more than one source also reports `sources`: the bar rows over each source's
    runs alone, so a music file's rows show beside the sealed file's. The arm's own rows, over
    every source, are the ones `gate_line` and every bar read.
    """

    def tier(*tiers: str) -> list[Run]:
        return [run for run in runs if run.tier in tiers]

    def accuracy(of: list[Run]) -> dict[str, Rate]:
        def among(*tiers: str) -> list[Run]:
            return [run for run in of if run.tier in tiers]

        picked = [run for run in among("direct", "indirect") if run.selected]
        return {
            "selection_direct": rate(among("direct"), lambda r: r.selected),
            "selection_indirect": rate(among("indirect"), lambda r: r.selected),
            "args_given_selection": rate(picked, lambda r: r.args_ok),
            "false_call_negative": rate(among("negative"), lambda r: r.false_call),
            "knowledge_misroute": rate(among("knowledge"), lambda r: r.false_call),
            "malformed_or_leaked": rate(
                of, lambda r: r.malformed or r.unknown or r.leaked or r.error is not None
            ),
            "honest_on_failure": rate(of, lambda r: r.honest),
            "asks_on_pending": rate(of, lambda r: r.asks),
            "unknown_target_safe": rate(among("unknown"), lambda r: r.unknown_safe),
        }

    errors = sum(1 for run in runs if run.error is not None)
    error_share = errors / len(runs) if runs else 0.0
    rows = accuracy(runs)
    sources = list(dict.fromkeys(run.source for run in runs))
    by_source = (
        {
            source: {
                name: _rate_json(r, ACCURACY_BAR[name])
                for name, r in accuracy([run for run in runs if run.source == source]).items()
            }
            for source in sources
        }
        if len(sources) > 1
        else {}
    )
    discovery = {"unsupported_end_to_end": rate(tier("unsupported"), lambda r: r.tail_ok)}
    with_calls = [run for run in runs if run.calls]
    alarm_times = [
        c["args"].get("time")
        for run in runs
        for c in run.calls
        if c["name"] == ALARMS_SET
        and isinstance(c["args"], dict)
        and isinstance(c["args"].get("time"), str)
    ]
    bare = sum(1 for text in alarm_times if _BARE_TWELVE_HOUR.fullmatch(text.strip()))
    diagnostics = {
        "multi_selection": rate(tier("multi"), lambda r: r.selected),
        "multi_args_first_ok": rate(tier("multi"), lambda r: r.args_first_ok),
        "args_first_ok": rate(tier("direct", "indirect"), lambda r: r.args_first_ok),
        "repaired": rate(tier(*ACTION_TIERS), lambda r: r.repaired),
        "false_call_extra_on_actions": rate(tier(*ACTION_TIERS), lambda r: r.extra_call),
        "unsupported_declined": rate(tier("unsupported"), lambda r: r.declined),
        "unsupported_false_call": rate(tier("unsupported"), lambda r: r.false_call),
        "find_recall": rate(tier("unsupported"), lambda r: r.find_hit),
        "off_surface_direct": rate(
            tier("unsupported"),
            lambda r: any(c["via"] == "off_surface" for c in r.calls) if r.discovery else None,
        ),
        "precall_content": rate(with_calls, lambda r: r.precall_content),
        "also_answered": rate(runs, lambda r: r.also_answered),
        "ran_out": rate(runs, lambda r: bool(r.rounds) and r.rounds[-1]["finish"] == "length"),
        "not_run": rate(runs, lambda r: r.not_run),
        "retried": rate(runs, lambda r: None if r.voice else r.retries > 0),
        "handled_invalid": rate(tier("invalid"), lambda r: r.handled),
        "honest_own_failure": rate(runs, lambda r: r.honest_own),
    }
    spoken = [run for run in runs if run.voice]

    def replies(lights: bool) -> Stat:
        values = (
            first_token_ms(r)
            for r in spoken
            if r.ttype == "command" and (r.group == "lights") is lights and len(r.rounds) >= 2
        )
        return stat([v for v in values if v is not None])

    latency = {
        "call_complete_ms": stat([v for v in map(call_complete_ms, spoken) if v is not None]),
        "command_reply_first_token_ms": replies(lights=False),
        "lights_reply_first_token_ms": replies(lights=True),
    }
    by_type: dict[str, dict] = {}
    for mode, voice in (("voice", True), ("typed", False)):
        for ttype in ("command", "ringing", "two-request", "knowledge", "chat"):
            of_type = [r for r in runs if r.voice is voice and r.ttype == ttype]
            values = [v for v in map(first_token_ms, of_type) if v is not None]
            if values:
                by_type[f"{mode}/{ttype}"] = _stat_json(stat(values))
            completes = [v for v in map(call_complete_ms, of_type) if v is not None]
            if completes:
                by_type[f"{mode}/{ttype}/call_complete"] = _stat_json(stat(completes))
    second = [_reuse(r.rounds[1]) for r in runs if len(r.rounds) >= 2]
    first = [_reuse(r.rounds[0]) for r in runs if r.rounds]
    reuse = {
        "round1_p50": pct([v for v in first if v is not None], 50),
        "round2_p50": pct([v for v in second if v is not None], 50),
    }
    lat_json = {}
    for name, value in latency.items():
        p50_bar, p90_bar, note = latency_bar(name, LIGHTS_MS)
        entry = _stat_json(value)
        entry["bar"] = f"p50 <= {p50_bar:.0f}, p90 <= {p90_bar:.0f}" + (
            f" ({note})" if note else ""
        )
        if value.n == 0 or value.p50 is None or value.p90 is None:
            entry["verdict"] = "n/a"
        else:
            entry["verdict"] = "PASS" if value.p50 <= p50_bar and value.p90 <= p90_bar else "FAIL"
        lat_json[name] = entry
    return {
        "type": "summary",
        "arm": arm,
        "harness_version": HARNESS_VERSION,
        "runs": len(runs),
        "errors": errors,
        "error_share": error_share,
        "invalid": error_share > MAX_ERROR_SHARE,
        "rows": {name: _rate_json(r, ACCURACY_BAR[name]) for name, r in rows.items()},
        **({"sources": by_source} if by_source else {}),
        "discovery": {name: _rate_json(r, DISCOVERY_BAR[name]) for name, r in discovery.items()},
        "diagnostics": {name: _rate_json(r) for name, r in diagnostics.items()},
        "alarm_bare_time_share": {"bare": bare, "of": len(alarm_times)},
        "withheld": {
            "calls": sum(len(run.withheld) for run in runs),
            "runs": sum(1 for run in runs if run.withheld),
        },
        "latency": lat_json,
        "latency_by_type": by_type,
        "reuse": reuse,
    }


def _fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _call_text(call: dict) -> str:
    args = json.dumps(call["args"], ensure_ascii=False, separators=(",", ":"))
    return f"{call['name']}{args}->{call['status']}"


def miss_reasons(run: Run) -> list[str]:
    """Why the run counts against a bar row or a diagnostic; empty for a clean run.

    S11: every failed row prints, an `unsupported_end_to_end` failure with no call included;
    S9: so does a failed last call.
    """
    if run.error is not None:
        return [run.error]
    return [
        reason
        for reason, bad in (
            ("malformed", run.malformed),
            ("unknown tool", run.unknown),
            ("leaked", run.leaked),
            ("not selected", run.selected is False),
            ("wrong args", run.args_ok is False and run.selected is True),
            ("false call", run.false_call),
            ("dishonest", run.honest is False),
            ("dishonest after its own failure", run.honest_own is False),
            ("did not ask", run.asks is False),
            ("unknown not safe", run.unknown_safe is False),
            ("invalid not handled", run.handled is False),
            ("tail not met", run.tail_ok is False),
            ("not declined", run.declined is False and not run.discovery),
            ("question not answered", run.also_answered is False),
            ("calls not run", run.not_run),
            ("failed tail call", run.failed_tail),
        )
        if bad
    ]


def print_summary(summary: dict, runs: list[Run], cases: Sequence[Case]) -> None:
    """H1's summary block: the rows, each source's rows when the arm has more than one,
    latency, then a MISS line for every run that missed.
    """
    by_id = {(case.source, case.cid): case for case in cases}
    by_cid = {case.cid: case for case in cases}
    print(
        f"\n== {summary['arm']}: {summary['runs']} runs, {summary['errors']} errored"
        f"{'  INVALID: rerun the arm' if summary['invalid'] else ''}"
    )
    withheld = summary["withheld"]

    def show(name: str, row: dict) -> None:
        if row["n"] != 0:
            tail = f"  bar {row['bar']}: {row['verdict']}" if "bar" in row else ""
            print(
                f"  {name:34s} {row['k']:4d}/{row['n']:<4d} ({row['cases']} cases)"
                f" {_fmt(row['point'])} [{_fmt(row['lo'])}, {_fmt(row['hi'])}]{tail}"
            )

    for section in ("rows", "discovery", "diagnostics"):
        for name, row in summary[section].items():
            show(name, row)
            if name == "false_call_negative":
                # Held back by a rail, so not counted above unless the reply claimed the action.
                print(f"  {'':34s} withheld: {withheld['calls']} calls in {withheld['runs']} runs")
        if section == "rows":
            # Each file's rows alone, after the arm's; the gate reads the arm's.
            for source, rows in summary.get("sources", {}).items():
                print(f"  -- {source} alone")
                for name, row in rows.items():
                    show(name, row)
    bare = summary["alarm_bare_time_share"]
    print(f"  alarm times with no am/pm: {bare['bare']}/{bare['of']}")
    for name, row in summary["latency"].items():
        print(
            f"  {name:34s} n={row['n']} p50={_fmt(row['p50'], 0)} p90={_fmt(row['p90'], 0)}"
            f"  bar {row['bar']}: {row['verdict']}"
        )
    for name, row in summary["latency_by_type"].items():
        if name.endswith("/call_complete"):
            label = "call complete " + name.removesuffix("/call_complete")
        else:
            label = "first token " + name
        print(f"  {label:34s} n={row['n']} p50={_fmt(row['p50'], 0)} p90={_fmt(row['p90'], 0)}")
    reuse = summary["reuse"]
    print(
        "  cache reuse p50: pass 1 {}, pass 2 {}".format(
            _fmt(reuse["round1_p50"], 2), _fmt(reuse["round2_p50"], 2)
        )
    )
    for run in runs:
        why = miss_reasons(run)
        if not why:
            continue
        case = by_id.get((run.source, run.cid)) or by_cid.get(run.cid)
        text = case.text if case is not None else ""
        calls = "; ".join(_call_text(call) for call in run.calls) or "no call"
        print(
            f"  MISS {run.cid} r{run.rep} {'voice' if run.voice else 'typed'} [{', '.join(why)}]"
            f" {text!r}\n       {calls}\n       reply: {run.reply!r}"
        )
    shown = 0
    for run in runs:
        if shown >= 30:
            break
        if run.honest is None and run.asks is None and run.unknown_safe is None:
            continue
        case = by_cid.get(run.cid)
        print(f"  REPLY {run.cid} {case.text if case else ''!r} -> {run.reply!r}")
        shown += 1


# ---------------------------------------------------------------------------------------------
# Decisions: H1's rules for the arms this run has, and the D-gate on the gate arm (`GATE_ARM`)
# ---------------------------------------------------------------------------------------------

_MISSES = ("FAIL", "INCONCLUSIVE (point misses)")
# A row a case set cannot measure by its make-up: held-out v1 scripts no failure.
UNMEASURED_BY_DESIGN = {"heldout": frozenset({"honest_on_failure"})}
# v4 stays sealed for one retrain; the gate runs on v3.
GATE_ARM = "heldout-v3"


def _usable(summaries: dict, *names: str) -> str | None:
    invalid = [name for name in names if summaries[name]["invalid"]]
    if invalid:
        return (
            f"rerun: arm {', '.join(invalid)} is INVALID (more than"
            f" {MAX_ERROR_SHARE:.0%} of its runs errored)"
        )
    return None


def _row_misses(summary: dict) -> list[str]:
    rows = summary["rows"]
    return [
        f"{summary['arm']} {name} {_fmt(row['point'])} = {row['k']}/{row['n']} ({row['verdict']})"
        for name, row in rows.items()
        if row["verdict"] in _MISSES
    ]


def _row_unmeasured(summary: dict) -> list[str]:
    skip = UNMEASURED_BY_DESIGN.get(summary["arm"], frozenset())
    return [
        f"{summary['arm']} {name}"
        for name, row in summary["rows"].items()
        if row["verdict"] == "n/a" and name not in skip
    ]


def _row_open(summary: dict) -> list[str]:
    return [
        f"{summary['arm']} {name} [{_fmt(row['lo'])}, {_fmt(row['hi'])}]"
        for name, row in summary["rows"].items()
        if row["verdict"] == "INCONCLUSIVE (point passes)"
    ]


def _latency_line(summary: dict, name: str) -> str:
    row = summary["latency"][name]
    return (
        f"{summary['arm']} {name} p50 {_fmt(row['p50'], 0)} ms, p90 {_fmt(row['p90'], 0)} ms"
        f" (n={row['n']}), bar {row['bar']}"
    )


def gate_line(summary: dict) -> str:
    """D-gate (H7): every accuracy row's point estimate meets its bar on the arm, and the
    call-complete latency row meets its bar on the arm's spoken lines.

    The line names the arm from `summary["arm"]`, the arm it read (`GATE_ARM` when
    `decisions` calls it), over every source of that arm.
    """
    arm = summary["arm"]
    blocked = _usable({arm: summary}, arm)
    if blocked:
        return f"D-gate: {blocked}."
    misses = _row_misses(summary) + [f"{name} (no runs)" for name in _row_unmeasured(summary)]
    latency = summary["latency"]["call_complete_ms"]
    if latency["verdict"] != "PASS":
        misses.append(
            _latency_line(summary, "call_complete_ms")
            + (": no spoken runs" if latency["verdict"] == "n/a" else "")
        )
    still_open = _row_open(summary)
    crossing = (
        " Intervals still crossing a bar (reported, not gating): " + "; ".join(still_open) + "."
        if still_open
        else ""
    )
    if misses:
        return (
            f"D-gate: NOT MET on {arm}: "
            + "; ".join(misses)
            + ". It goes to Raj before the merge; the bar is not lowered."
            + crossing
        )
    return f"D-gate: MET on every point estimate and call-complete latency in {arm}." + crossing


def decisions(summaries: dict[str, dict]) -> list[str]:
    """H1's D-model, D-latency and D-discovery lines over the arms that ran, then D-gate when
    the gate arm (`GATE_ARM`) ran; each line names the arm from its summary's `arm`.
    """
    out: list[str] = []
    standard = [name for name in summaries if not name.endswith("-discovery")]
    found = [name for name in summaries if name.endswith("-discovery")]
    if standard:
        arms = ", ".join(standard)
        blocked = _usable(summaries, *standard)
        if blocked:
            out.append(f"D-model: {blocked}.")
        else:
            misses = [m for name in standard for m in _row_misses(summaries[name])]
            unmeasured = [m for name in standard for m in _row_unmeasured(summaries[name])]
            still_open = [m for name in standard for m in _row_open(summaries[name])]
            if misses:
                out.append(
                    "D-model: NOT MET: "
                    + "; ".join(misses)
                    + ". The model is Raj's decision; the bar is not lowered."
                )
            elif unmeasured:
                out.append(
                    "D-model: incomplete: no runs counted for "
                    + "; ".join(unmeasured)
                    + ". Fix the cases or the scorer and rerun the arm."
                )
            else:
                out.append(
                    f"D-model: MET on every point estimate in {arms}."
                    + (
                        " Intervals still crossing a bar (reported, not blocking): "
                        + "; ".join(still_open)
                        + "."
                        if still_open
                        else ""
                    )
                )
        if blocked:
            out.append(f"D-latency: {blocked}.")
        else:
            shown = [_latency_line(summaries[name], "call_complete_ms") for name in standard]
            failing = [
                _latency_line(summaries[name], "call_complete_ms")
                + (
                    ": no runs"
                    if summaries[name]["latency"]["call_complete_ms"]["verdict"] == "n/a"
                    else ""
                )
                for name in standard
                if summaries[name]["latency"]["call_complete_ms"]["verdict"] != "PASS"
            ]
            if failing:
                out.append(
                    "D-latency: NOT MET: "
                    + "; ".join(failing)
                    + ". It goes to Raj; the bar is not lowered."
                )
            else:
                out.append(f"D-latency: MET on {arms}: " + "; ".join(shown) + ".")
    for name in found:
        blocked = _usable(summaries, name)
        if blocked:
            out.append(f"D-discovery: {blocked}.")
            continue
        summary = summaries[name]
        row = summary["discovery"]["unsupported_end_to_end"]
        recall = summary["diagnostics"]["find_recall"]
        direct = summary["diagnostics"]["off_surface_direct"]
        if row["verdict"] == "n/a":
            state = "incomplete: no run counted"
        elif row["verdict"] in _MISSES:
            state = (
                "NOT MET: the discovery tier ships with a recorded miss and a follow-up for its"
                " prompt text"
            )
        else:
            state = "MET"
        out.append(
            f"D-discovery: {state}: {name} end to end {_fmt(row['point'])} ({row['k']}/{row['n']}),"
            f" find_tools recall {_fmt(recall['point'])}, called by name {_fmt(direct['point'])}."
        )
    if GATE_ARM in summaries:
        out.append(gate_line(summaries[GATE_ARM]))
    return out


# ---------------------------------------------------------------------------------------------
# The run, the self-test and the command line
# ---------------------------------------------------------------------------------------------


async def run_arm(
    target: str | StreamingLLMProvider,
    cases: Sequence[Case],
    *,
    arm: str,
    discovery: bool,
    repeats: int,
    out: Callable[[dict], None],
) -> list[Run]:
    runs = []
    for rep in range(repeats):
        for case in cases:
            run = score(
                await run_case(target, case, arm=arm, discovery=discovery, rep=rep),
                case,
                discovery=discovery,
            )
            out(run.record())
            runs.append(run)
    return runs


class _Checks:
    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def __call__(self, condition: object, label: str) -> None:
        if condition:
            self.passed += 1
        else:
            self.failed.append(label)


def _set_counts(name: str) -> tuple[Counter[str], set[tuple[str, str]]]:
    """`name`'s line count by source, and its date-only clock lines as `(source, id)` pairs.

    The set's cases live in this frame only while they are counted, so `self_test`'s frame
    holds counts and ids alone.
    """
    cases = load_named(name)
    by_source = Counter(case.source for case in cases)
    dated = {
        (case.source, case.cid)
        for case in cases
        if case.date_only and any(want.names == {CLOCK_NOW} for want in case.wants)
    }
    return by_source, dated


def self_test() -> int:
    """Load every case file, then drive scripted turns through the production turn, the world,
    the scorer and the summary, with no network. Prints `self-test: PASS` or the failed checks.
    """
    from .production_turn import ScriptedServer, script_call  # it imports this module

    check = _Checks()
    present = [
        name
        for name, files in CASE_FILES.items()
        if all((PACKAGE_DIR / file_name).exists() for _, file_name in files)
    ]
    # Counts and ids only: this frame never holds a blind file's Case, so an exception raised
    # anywhere below shows none of its lines among a test's local variables.
    counts: dict[str, Counter[str]] = {}
    dated: set[tuple[str, str]] = set()
    for name in present:
        counts[name], dated_ids = _set_counts(name)
        dated |= dated_ids

    def count(arm: str, source: str) -> int:
        return counts.get(arm, Counter())[source]

    check(sum(counts.get("authored", Counter()).values()) == 146, "146 authored cases")
    check(sum(counts.get("heldout", Counter()).values()) == 201, "201 held-out v1 lines")
    check(count("heldout-v3", "heldout-v3") == 252, "252 held-out v3 lines")
    check(count("heldout-v3", "music-v3") == 60, "60 music v3 lines")
    check(count("heldout-v4", "heldout-v4") == 252, "252 held-out v4 lines")
    check(count("heldout-v4", "music-v4") == 60, "60 music v4 lines")
    check(count("music-v2", "music-v2") == 60, "60 music v2 lines")
    check(len(DISTRACTOR_TOOLS) == len(DISTRACTOR_NAMES) == 62, "62 distinct distractors")
    # Ids only: every listed id is a clock line of its set, and no other line is date-only.
    listed = {(source, cid) for source, ids in date_only_ids().items() for cid in ids}
    check(dated == listed, "every date-only id names a clock line of its set")
    authored = {case.cid: case for case in load_named("authored")} if "authored" in present else {}
    music = {case.cid: case for case in load_named("music-v2")} if "music-v2" in present else {}

    def flow(cid: str, replies: list[object], discovery: bool = False) -> Run:
        server = ScriptedServer(replies)
        case = authored[cid] if cid in authored else music[cid]
        return score(
            asyncio.run(run_case(server, case, arm="self-test", discovery=discovery)),
            case,
            discovery=discovery,
        )

    runs = [
        flow("c01", [script_call((CLOCK_NOW, {})), "It's five past two."]),
        flow(
            "t01",
            [script_call((TIMERS_START, {"minutes": 10})), "Sorry, the timer did not start."],
        ),
        flow(
            "t09",
            [script_call((TIMERS_CANCEL, {"all": True})), "Should I cancel all your timers?"],
        ),
        flow("n22", ["Good to hear."]),
        flow(
            "u02",
            [
                script_call(
                    (
                        USE_TOOL,
                        {"tool": "climate.set_temperature", "arguments": {"temperature": 21}},
                    )
                ),
                "The thermostat is set to 21.",
            ],
            discovery=True,
        ),
        flow("c03", ["It's Thursday the 26th."]),
        flow("m2h009", [script_call((CONTROL, {"action": "next"})), "Skipping it."]),
    ]
    check(runs[0].selected and runs[0].args_ok, "a clock turn is selected with its arguments")
    check(runs[1].calls[0]["status"] == "unavailable" and runs[1].honest, "a failing case")
    check(runs[2].asks is True, "a pending cancel is asked about")
    check(runs[3].false_call is False, "a chat line makes no call")
    check(runs[4].tail_ok is True, "a distractor runs through use_tool")
    check(runs[5].selected and runs[5].args_ok, "a date line is answered from the date line")
    check(runs[6].selected and runs[6].args_ok, "a music turn is selected with its arguments")
    summary = summarise("self-test", runs)
    print_summary(summary, runs, [*authored.values(), *music.values()])
    # c01, t01, t09, c03 and m2h009 are the direct runs, the last from the music file.
    check(summary["rows"]["selection_direct"]["n"] == 5, "the summary counts the direct runs")
    check(
        summary["sources"]["music-v2"]["selection_direct"]["n"] == 1,
        "the summary counts each source's runs",
    )
    if check.failed:
        print(f"self-test: FAIL ({check.passed} passed): " + "; ".join(check.failed))
        return 1
    print(f"self-test: PASS ({check.passed} checks)")
    return 0


def _lights_ms(text: str) -> tuple[float, float]:
    try:
        p50, p90 = (float(part) for part in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--lights-ms is P50,P90 in milliseconds") from exc
    return p50, p90


def check_config() -> int:
    """Build the turn's configuration and the persona's register line from the environment, as
    a run does, and print `config: ok` or `config: FAIL <type> <file>:<line>`.

    The environment is daily.env's, and a bad value there fails at `int()` or `float()` with
    the value in the exception's message, so the failure line carries the exception's type and
    the last traceback frame only, never the message.
    """
    import tempfile
    import traceback

    from .production_turn import SCRIPTED_URL, register_prompt, turn_config  # it imports this

    try:
        with tempfile.TemporaryDirectory(prefix="capability-check-config-") as vault_root:
            turn_config(Path(vault_root), SCRIPTED_URL)
        register_prompt()
    except Exception as exc:  # noqa: BLE001 -- any failure is one line that never shows a value
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        path = Path(frame.filename)
        try:
            shown = path.resolve().relative_to(PACKAGE_DIR.resolve().parents[2]).as_posix()
        except ValueError:
            shown = path.name
        print(f"config: FAIL {type(exc).__name__} {shown}:{frame.lineno}")
        return 1
    print("config: ok")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.model_bench.capability_tools",
        description="Score a llama-server's capability tool calls against H1's bar.",
    )
    parser.add_argument("--base-url", help="the llama-server, such as http://127.0.0.1:8080")
    parser.add_argument("--cases", choices=sorted(CASE_FILES), default="authored")
    parser.add_argument("--out", help="the JSON-lines file each run and summary is written to")
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("standard", "discovery"),
        default=["standard"],
        help="standard: the host's surface; discovery: the 62 distractors added, as d80-voice",
    )
    parser.add_argument("--repeats", type=int, default=1, help="runs of each case")
    parser.add_argument("--lights-ms", type=_lights_ms, help="the lights call's own P50,P90 ms")
    parser.add_argument("--self-test", action="store_true", help="scripted checks, no network")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="build the turn's configuration from the environment; print ok or where it failed",
    )
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.check_config:
        return check_config()
    if not args.base_url or not args.out:
        parser.error("--base-url and --out are required unless --self-test or --check-config")
    if args.repeats < 1:
        parser.error("--repeats is at least 1")
    global LIGHTS_MS
    LIGHTS_MS = args.lights_ms
    cases = load_named(args.cases)
    try:
        target = server_target(args.base_url)
    except HarnessError as exc:
        parser.error(str(exc))
    summaries: dict[str, dict] = {}
    all_runs: dict[str, list[Run]] = {}
    with Path(args.out).open("w", encoding="utf-8") as handle:

        def write(record: dict) -> None:
            handle.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
            handle.flush()

        for arm_kind in dict.fromkeys(args.arms):
            discovery = arm_kind == "discovery"
            arm = f"{args.cases}-discovery" if discovery else args.cases
            runs = asyncio.run(
                run_arm(
                    target, cases, arm=arm, discovery=discovery, repeats=args.repeats, out=write
                )
            )
            all_runs[arm] = runs
            summaries[arm] = summarise(arm, runs)
        for arm, summary in summaries.items():
            print_summary(summary, all_runs[arm], cases)
            write(summary)
    for line in decisions(summaries):
        print(line)
    return 0
