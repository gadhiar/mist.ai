"""A case's capability world: MIST's real capability host over the case's clock, home and timers.

The renderer and the dispatcher both need the capabilities a case's state describes, running
as production runs them, with nothing reaching a real Home Assistant, a real clock or the live
database. `open_world` therefore builds the host the way `build_capability_host`
(`backend/factories.py`) builds it, from the same parsed capability environment and with the
same router, policy table, decoder, ring router, scheduler and alarm control, and swaps three
things only:

- the clock is `FixtureClock`, fixed at the case's `state.clock` and never sleeping, so no
  alarm rings and no status poll runs while a turn renders;
- the lights provider is `FixtureLightsProvider`, which answers from the case's `state.home`
  in the `GetLiveContext` layout `parse_live_context` reads, and records each call;
- the database is a scratch file the caller names.

The factory itself cannot be called here: it accepts no lights provider other than an MCP
connection, and it refuses to build under `MIST_EVAL_ISOLATION`, which the unit tier sets.
`tests/unit/realistic_eval/test_fixture_world.py` pins the two builds' tool surfaces equal.

Seeded alarms and timers are created through the capabilities' own `invoke`, so their rows
are the rows MIST writes. Only a scheduled alarm and a running timer can be seeded; any other
state raises `FixtureWorldError` rather than rendering a world the case does not describe.

Public API:
    `FixtureWorldError`: the case's state cannot be built.
    `FixtureClock(now)`: a settable clock whose `sleep` never returns.
    `case_now(case)`: the case's clock as an aware UTC datetime.
    `area_name(area_id)`: the area's display name, as Home Assistant shows it.
    `home_live_context(home)`: the case's home as `GetLiveContext` text.
    `FixtureLightsProvider(home, clock)`: a `LightsProvider` over the case's home.
    `capability_config(case, capability_env, db_path)`: the parsed capability environment.
    `open_world(case, ...)`: the started host and its parts, as a `FixtureWorld`.
    `tool_surface_of(capabilities)`: each capability's tool specs, as a capture records them.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import yaml

from backend.capabilities.action_log import ActionLog
from backend.capabilities.alarms.capability import (
    ALARMS_SET,
    TIMERS_START,
    AlarmsCapability,
    ClockCapability,
    RingingTracker,
    SchedulerAlarmControl,
    SetArgs,
    TimersCapability,
    TimerStartArgs,
    resolve_zone,
)
from backend.capabilities.alarms.records import AlarmRecords
from backend.capabilities.alarms.ringing import DesktopSink, RingRouter
from backend.capabilities.alarms.scheduler import AlarmScheduler
from backend.capabilities.config import CapabilitiesConfig, load_capabilities_config
from backend.capabilities.contracts import Capability, CapabilityStatus, InvocationContext
from backend.capabilities.db import CapabilitiesDb
from backend.capabilities.decoder import DECODE_INSTRUCTIONS, ActionDecoder
from backend.capabilities.host import CapabilityHost, HostSettings
from backend.capabilities.intents import normalize_utterance
from backend.capabilities.lights.capability import (
    LightAdjustment,
    LightsCapability,
    StatusReading,
)
from backend.capabilities.lights.catalog import LightCatalog, LightTarget, parse_live_context
from backend.capabilities.lights.home_assistant import STATUS_TEXT_MAX_CHARS
from backend.capabilities.policy import PolicyTable
from backend.capabilities.power import FixedPower, PowerState, TierProviders
from backend.capabilities.replies import NoAddress, ReplyRegister
from backend.capabilities.router import RouterConfig, ToolRouter
from backend.capabilities.schema import to_args_schema
from backend.capabilities.secrets import SecretRegistry
from backend.chat.context_budget import ApproximateTokenCounter
from backend.errors import CapabilityConfigError

FIXTURE_HA_URL = "http://home-assistant.fixture.invalid/api/mcp"
"""Makes the parsed environment build lights; nothing ever connects to it."""

LIVE_CONTEXT_HEADER = "Live Context: An overview of the areas and the devices in this smart home:"
"""The header line Home Assistant 2026.11 put before the entity list."""

PROVIDER_TOOLS = ("GetLiveContext", "HassLightSet", "HassTurnOff", "HassTurnOn")
"""The Home Assistant tools a connected server lists, sorted, as the provider reports them."""

SUPPORTED_CAPABILITIES = frozenset({"clock", "alarms", "timers", "lights"})
SEED_SESSION = "fixture-seed"


class FixtureWorldError(ValueError):
    """The case's state describes something the fixture world cannot build."""


class FixtureClock:
    """The `Clock` of a fixture world: the case's instant, moved only by `set`.

    `sleep` never returns on its own; the scheduler and the status watcher wait in it until
    the host stops and cancels them, so nothing rings or polls while a turn renders.
    """

    def __init__(self, now: datetime) -> None:
        self._now = _aware_utc(now)

    def now(self) -> datetime:
        """The case's instant, unless `set` moved it."""
        return self._now

    def set(self, now: datetime) -> None:
        """Move the clock; used to seed a timer that started before the case's instant."""
        self._now = _aware_utc(now)

    async def sleep(self, seconds: float) -> None:
        """Wait until cancelled, whatever `seconds` says."""
        await asyncio.Event().wait()


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise FixtureWorldError("the fixture clock needs an aware datetime")
    return value.astimezone(UTC)


def case_now(case: Mapping) -> datetime:
    """The case's `state.clock`, a wall time in its zone, as an aware UTC datetime."""
    clock = case["state"]["clock"]
    local = datetime.fromisoformat(clock["now"])
    if local.tzinfo is None:
        local = local.replace(tzinfo=ZoneInfo(clock["zone"]))
    return local.astimezone(UTC)


def area_name(area_id: str) -> str:
    """The display name of an area id ("living_room" -> "Living Room").

    The catalog compares targets in `normalize_utterance` form, which keeps the underscore, so
    the id itself would never match "living room" as a user says it.
    """
    return " ".join(part.capitalize() for part in area_id.split("_") if part)


def home_live_context(home: Mapping) -> str:
    """Render the case's home as `GetLiveContext` text, one YAML mapping per entity."""
    entries = []
    for entity in home.get("entities", ()):
        entry: dict[str, object] = {
            "names": entity["name"],
            "domain": entity["domain"],
            "state": entity["state"],
        }
        if entity.get("area"):
            entry["areas"] = area_name(entity["area"])
        if entity.get("attributes"):
            entry["attributes"] = dict(entity["attributes"])
        entries.append(entry)
    body = yaml.safe_dump(entries, sort_keys=False, default_flow_style=False, allow_unicode=True)
    return f"{LIVE_CONTEXT_HEADER}\n{body}"


def _key(text: str) -> str:
    return normalize_utterance(text, ())


@dataclass(frozen=True, slots=True)
class LightsCall:
    """One call a `FixtureLightsProvider` received."""

    action: str
    target_kind: str
    target: str
    on: bool | None = None
    adjustment: Mapping[str, object] | None = None


class FixtureLightsProvider:
    """A `LightsProvider` over the case's home: calls change the home and are recorded."""

    def __init__(self, home: Mapping, clock: FixtureClock) -> None:
        self._home = copy.deepcopy(dict(home))
        self._clock = clock
        self.calls: list[LightsCall] = []

    @property
    def home(self) -> dict:
        """The home as the calls so far have left it."""
        return copy.deepcopy(self._home)

    def live_context(self) -> str:
        """The home as it stands, as `GetLiveContext` text."""
        return home_live_context(self._home)

    async def start(self) -> None:
        """Start nothing: the home is in memory."""

    async def stop(self) -> None:
        """Stop nothing: the home is in memory."""

    def status(self) -> CapabilityStatus:
        """Always available: the home is in memory."""
        return CapabilityStatus(
            name="lights", state="available", reason=None, checked_at=self._clock.now()
        )

    def catalog(self) -> LightCatalog:
        """The lights catalog parsed from the current home."""
        return parse_live_context(self.live_context())

    def resolve(self, target: str) -> LightTarget | None:
        """Resolve a spoken target against the current catalog."""
        return self.catalog().resolve(target)

    def provider_tools(self) -> tuple[str, ...]:
        """The tools a connected Home Assistant server lists."""
        return PROVIDER_TOOLS

    async def power(self, target: LightTarget, on: bool) -> None:
        """Record the call and switch every covered light."""
        self.calls.append(LightsCall("power", target.kind, target.value, on=on))
        for entity in self._covered(target):
            entity["state"] = "on" if on else "off"

    async def adjust(self, target: LightTarget, adjustment: LightAdjustment) -> None:
        """Record the call, turn every covered light on and apply the settings."""
        settings = {
            name: value
            for name, value in (
                ("brightness_pct", adjustment.brightness_pct),
                ("color", adjustment.color),
                ("kelvin", adjustment.kelvin),
            )
            if value is not None
        }
        self.calls.append(LightsCall("adjust", target.kind, target.value, adjustment=settings))
        for entity in self._covered(target):
            entity["state"] = "on"
            entity["attributes"] = {**entity.get("attributes", {}), **settings}

    async def read_status(self, target: LightTarget | None) -> StatusReading:
        """Record the call and read the home, truncated as Home Assistant's reading is."""
        self.calls.append(
            LightsCall("status", target.kind if target else "all", target.value if target else "")
        )
        text = self.live_context()
        catalog = parse_live_context(text)
        return StatusReading(
            text=text[:STATUS_TEXT_MAX_CHARS],
            lights=catalog.lights_for(target),
            truncated=len(text) > STATUS_TEXT_MAX_CHARS,
        )

    def _covered(self, target: LightTarget) -> list[dict]:
        key = _key(target.value)
        lights = [e for e in self._home.get("entities", ()) if e["domain"] == "light"]
        if target.kind == "name":
            return [e for e in lights if _key(e["name"]) == key]
        return [e for e in lights if e.get("area") and _key(area_name(e["area"])) == key]


class RecordingEventSink:
    """An `EventSink` that keeps every broadcast payload."""

    def __init__(self) -> None:
        self.payloads: list[dict[str, object]] = []

    def emit(self, payload: dict[str, object]) -> None:
        """Keep a copy of the payload."""
        self.payloads.append(dict(payload))


def capability_config(
    case: Mapping, capability_env: Mapping[str, str], db_path: str
) -> CapabilitiesConfig:
    """Parse the capability environment a case runs under.

    `capability_env` is the operator's environment (budgets, policy file, wake words); the case
    decides which capabilities are on, the zone, and the scratch database.

    Raises:
        FixtureWorldError: The case enables a capability the fixture world cannot run (music,
            which needs Spotify).
    """
    enabled = list(case["state"]["capabilities"]["enabled"])
    unsupported = sorted(set(enabled) - SUPPORTED_CAPABILITIES)
    if unsupported:
        raise FixtureWorldError(f"no fixture for capabilities: {', '.join(unsupported)}")
    env = {
        **capability_env,
        "MIST_CAPABILITIES_ENABLED": "true",
        "MIST_CAPABILITIES": ",".join(enabled),
        "MIST_TIMEZONE": case["state"]["clock"]["zone"],
        "MIST_CAPABILITIES_DB_PATH": db_path,
        "MIST_HA_MCP_URL": FIXTURE_HA_URL,
    }
    return load_capabilities_config(env)


@dataclass
class FixtureWorld:
    """A started host over the case's state, and the parts a test or dispatcher reads."""

    host: CapabilityHost
    clock: FixtureClock
    lights: FixtureLightsProvider | None
    capabilities: tuple[Capability, ...]
    config: CapabilitiesConfig
    event_sink: RecordingEventSink
    endpoint: str | None
    _db: CapabilitiesDb = field(repr=False)

    def capability(self, name: str) -> Capability:
        """The attached capability called `name`; KeyError if the case does not enable it."""
        for capability in self.capabilities:
            if capability.name == name:
                return capability
        raise KeyError(name)

    async def close(self) -> None:
        """Stop the host, which closes the database once every capability has stopped."""
        await self.host.stop()


async def open_world(
    case: Mapping,
    *,
    capability_env: Mapping[str, str],
    db_path: str,
    tiers: TierProviders,
    session_id: str,
    power: PowerState | None = None,
    register: ReplyRegister | None = None,
    host_class: type[CapabilityHost] = CapabilityHost,
) -> FixtureWorld:
    """Build, start and seed the capability host a case's state describes.

    Mirrors `build_capability_host`: the same config parse, router config, capability
    constructors, policy fallback and host arguments. `session_id` is bound to the case's
    device, so a call from a room endpoint carries that endpoint and, for an untargeted lights
    call, that endpoint's area. `host_class` lets the renderer observe the host's stages.

    Raises:
        FixtureWorldError: An unsupported capability, a zone that does not resolve, or an
            alarm or timer state that cannot be seeded.
    """
    config = capability_config(case, capability_env, db_path)
    clock = FixtureClock(case_now(case))
    counter = ApproximateTokenCounter()
    sink = RecordingEventSink()
    secrets = SecretRegistry()
    device = case["state"]["device"]
    endpoint = device["id"] if device["kind"] != "desktop" else None
    area = area_name(device["area"]) if device.get("area") else None

    def endpoint_of(sid: str) -> str | None:
        return endpoint if sid == session_id else None

    def area_of(name: str) -> str | None:
        return area if endpoint is not None and name == endpoint else None

    router_config = RouterConfig(
        token_budget=config.tool_token_budget,
        reserved_tokens=counter.count(DECODE_INSTRUCTIONS),
        sticky_turns=config.router.sticky_turns,
        embedding_threshold=None,
    )
    zone = resolve_zone(config.timezone)
    if zone.tz is None:
        raise FixtureWorldError(f"the case's zone does not resolve: {zone.reason}")
    db = CapabilitiesDb(config.db_path)
    records = AlarmRecords(db)
    ring_router = RingRouter(
        [DesktopSink(sink, lambda: True)], records, clock, config.alarms, zone.tz
    )
    tracker = RingingTracker(ring_router)
    scheduler = AlarmScheduler(records, clock, tracker, config.alarms, zone.tz)
    alarm_control = SchedulerAlarmControl(records, scheduler, clock, config.alarms, zone.tz)

    capabilities: list[Capability] = []
    lights: FixtureLightsProvider | None = None
    for name in config.capabilities:
        if name in ("alarms", "timers"):
            scheduled = AlarmsCapability if name == "alarms" else TimersCapability
            capabilities.append(
                scheduled(
                    records,
                    scheduler,
                    clock=clock,
                    zone=zone,
                    ringing=tracker,
                    endpoints=ring_router.endpoints,
                    snooze_minutes=config.alarms.snooze_minutes,
                    endpoint_of=endpoint_of,
                )
            )
        elif name == "clock":
            capabilities.append(ClockCapability(clock=clock, zone=zone))
        elif name == "lights":
            lights = FixtureLightsProvider(case["state"]["home"], clock)
            capabilities.append(
                LightsCapability(
                    lights,
                    default_target=config.lights.default_target,
                    counter=counter,
                    area_of=area_of,
                )
            )

    specs = [spec for capability in capabilities for spec in capability.tools()]
    try:
        policy = PolicyTable.from_specs(specs, config.policy_file)
    except CapabilityConfigError:
        policy = PolicyTable.from_specs(specs, None)
    host = host_class(
        capabilities,
        router=ToolRouter(capabilities, router_config, counter, None),
        counter=counter,
        policy=policy,
        decoder=ActionDecoder(),
        secrets=secrets,
        action_log=ActionLog(db),
        event_sink=sink,
        clock=clock,
        settings=HostSettings.from_config(config),
        alarm_control=alarm_control,
        power=power if power is not None else FixedPower(),
        tiers=tiers,
        register=register if register is not None else NoAddress(),
        endpoint_of=endpoint_of,
    )
    world = FixtureWorld(
        host=host,
        clock=clock,
        lights=lights,
        capabilities=tuple(capabilities),
        config=config,
        event_sink=sink,
        endpoint=endpoint,
        _db=db,
    )
    await host.start()
    await host.wait_started()
    try:
        await _seed(world, case)
    except BaseException:
        await world.close()
        raise
    return world


async def _seed(world: FixtureWorld, case: Mapping) -> None:
    state = case["state"]
    now = world.clock.now()
    for alarm in state.get("alarms", ()):
        if alarm["state"] != "scheduled":
            raise FixtureWorldError(
                f"alarm {alarm['alarm_id']}: cannot seed state {alarm['state']}"
            )
        args = SetArgs(
            time=alarm["time"],
            day=alarm.get("day"),
            label=alarm.get("label"),
            repeat=alarm["repeat"],
            days=alarm.get("days"),
        )
        await _seed_call(world, "alarms", ALARMS_SET, args, alarm["alarm_id"])
    for timer in state.get("timers", ()):
        if timer["state"] != "running":
            raise FixtureWorldError(
                f"timer {timer['timer_id']}: cannot seed state {timer['state']}"
            )
        elapsed = timer["duration_s"] - timer["remaining_s"]
        if elapsed < 0:
            raise FixtureWorldError(f"timer {timer['timer_id']}: remaining_s exceeds duration_s")
        # Started `elapsed` seconds before the case's instant, so `remaining_s` is left now.
        world.clock.set(now - timedelta(seconds=elapsed))
        try:
            args = TimerStartArgs(seconds=timer["duration_s"], label=timer.get("label"))
            await _seed_call(world, "timers", TIMERS_START, args, timer["timer_id"])
        finally:
            world.clock.set(now)


async def _seed_call(world: FixtureWorld, capability: str, tool: str, args, item_id: str) -> None:
    try:
        target = world.capability(capability)
    except KeyError:
        raise FixtureWorldError(f"{item_id}: the case does not enable {capability}") from None
    ctx = InvocationContext(
        session_id=SEED_SESSION,
        turn_id=f"seed-{item_id}",
        utterance="",
        tool_call_id=f"seed-{item_id}",
        source="model",
        now=world.clock.now(),
        endpoint=world.endpoint,
    )
    outcome = await target.invoke(tool, args, ctx)
    if outcome.status != "ok":
        raise FixtureWorldError(f"{item_id}: seeding returned {outcome.status}")


def tool_surface_of(capabilities: Sequence[Capability]) -> list[dict]:
    """Every attached capability's tool specs: name, description, risk, policy and schemas.

    `args_schema` is the unrefined grammar schema; `refined_schema` is the one the capability's
    `refine_schema` gives for the world's current state (the lights target enum).
    """
    surface = []
    for capability in capabilities:
        for spec in capability.tools():
            surface.append(
                {
                    "capability": capability.name,
                    "name": spec.name,
                    "description": spec.description,
                    "risk": spec.risk,
                    "default_policy": spec.default_policy,
                    "args_schema": to_args_schema(spec),
                    "refined_schema": to_args_schema(spec, capability.refine_schema),
                }
            )
    return surface
