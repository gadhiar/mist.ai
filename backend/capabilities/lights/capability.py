"""`LightsCapability`: MIST's lights contract, over any provider of the `LightsProvider` shape.

The tool contract (`lights.power`, `lights.adjust`, `lights.status`), its argument rules and
the spoken summaries belong to MIST rather than to Home Assistant, so a provider only maps
resolved calls onto its own API. The provider owns the target catalog, because only it can read
one.

A target is always a free string. The known targets go into the target's description rather
than an enum, so a light added in Home Assistant reaches the model at the next registry read
without a change to the schema's types.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.errors import (
    CapabilityInvocationError,
    CapabilityUnavailableError,
    McpTransportError,
)

from ..contracts import (
    Capability,
    CapabilityStatus,
    InvocationContext,
    ToolOutcome,
    ToolSpec,
)
from ..home_registry import HomeEntity
from ..replies import ok_summary, render_read
from ..schema import quote_names, to_function_schema
from .catalog import ALL_LIGHTS, LIGHT_LIST_NOT_LOADED, LightCatalog, LightTarget, _key

if TYPE_CHECKING:
    from backend.chat.context_budget import TokenCounter

POWER = "lights.power"
ADJUST = "lights.adjust"
STATUS = "lights.status"

REFINE_ALLOWANCE_TOKENS = 200
"""The most tokens the target description may add, over the tools' undescribed parameters."""

KNOWN_TARGETS_NAMED = 10
"""How many known targets an unknown-target answer names; the rest are counted."""

TARGET_DESCRIPTION = (
    f"A light or room by name, or '{ALL_LIGHTS}'. Leave out for the room the user is speaking"
    " from."
)
"""The power and adjust target description before the light list loads; `refine_schema` then
names the lights and rooms."""

STATUS_TARGET_DESCRIPTION = "A light or room by name; leave out for every light."

# The tools whose target `refine_schema` names the lights for. A status call answers a question
# about the lights; its target needs no list.
_TARGET_TOOLS = (POWER, ADJUST)
_TARGET_TAIL = f"; or '{ALL_LIGHTS}'. Leave out for the room the user is speaking from."
# The user's words for these name a light already ("the bedroom lamp"), so a summary does not
# add "lights" after them.
_LIGHT_WORDS = frozenset({"light", "lights", "lamp", "lamps", "bulb", "bulbs", "strip", "strips"})
_NO_TARGET = "No light or room was named, and this device has no room or default light."

_Args = TypeVar("_Args", bound=BaseModel)


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    return " ".join(value.split()) or None


class PowerArgs(BaseModel):
    """Arguments of `lights.power`."""

    model_config = ConfigDict(extra="forbid")

    target: str | None = Field(default=None, description=TARGET_DESCRIPTION)
    on: bool = Field(description="True for on, false for off.")

    @field_validator("target")
    @classmethod
    def clean_target(cls, value: str | None) -> str | None:
        """Collapse spacing; a blank target is no target."""
        return _clean(value)


class AdjustArgs(BaseModel):
    """Arguments of `lights.adjust`; at least one setting is required."""

    model_config = ConfigDict(extra="forbid")

    target: str | None = Field(default=None, description=TARGET_DESCRIPTION)
    brightness_pct: int | None = Field(
        default=None,
        ge=0,
        le=100,
        description=(
            "Brightness in percent, absolute: the level to set, not a step. With no amount"
            " given, 'dim' means 30 and 'brighter' means 80."
        ),
    )
    color: str | None = Field(default=None, description="A color name.")
    kelvin: int | None = Field(
        default=None,
        ge=1000,
        le=10000,
        description="Color temperature in kelvin; lower is warmer.",
    )

    @field_validator("target", "color")
    @classmethod
    def clean_text(cls, value: str | None) -> str | None:
        """Collapse spacing; a blank value is no value."""
        return _clean(value)

    @model_validator(mode="after")
    def require_a_setting(self) -> AdjustArgs:
        """Refuse a call that would change nothing; the grammar cannot express this rule."""
        if self.brightness_pct is None and self.color is None and self.kelvin is None:
            raise ValueError("none of brightness_pct, color and kelvin was given")
        return self


class StatusArgs(BaseModel):
    """Arguments of `lights.status`; no target means every light."""

    model_config = ConfigDict(extra="forbid")

    target: str | None = Field(default=None, description=STATUS_TARGET_DESCRIPTION)

    @field_validator("target")
    @classmethod
    def clean_target(cls, value: str | None) -> str | None:
        """Collapse spacing; a blank target is no target."""
        return _clean(value)


@dataclass(frozen=True, slots=True)
class LightAdjustment:
    """The settings one `lights.adjust` call changes; None leaves a setting as it is."""

    brightness_pct: int | None = None
    color: str | None = None
    kelvin: int | None = None


@dataclass(frozen=True, slots=True)
class LightsChange:
    """What a call on every light changed, light by light.

    Attributes:
        changed: The lights that took the change, by their first name.
        unchanged: The lights that did not.
        reason: Home Assistant's text for each light that did not, or None.
    """

    changed: tuple[str, ...]
    unchanged: tuple[str, ...]
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class StatusReading:
    """What a provider read for `lights.status`.

    Attributes:
        text: The provider's own text, capped for the model.
        lights: The lights the target covers, or None when the provider's answer does not list
            lights individually.
        truncated: The provider's text was longer than the cap.
    """

    text: str
    lights: tuple[HomeEntity, ...] | None
    truncated: bool


class LightsProvider(Protocol):
    """What `LightsCapability` needs from a lights backend.

    The calls raise `CapabilityUnavailableError` or `McpTransportError` when the backend cannot
    be reached, and `CapabilityInvocationError` carrying the backend's text when it refuses a
    call.
    """

    async def start(self) -> None:
        """Start connecting; returns without waiting for a connection."""
        ...

    async def stop(self) -> None:
        """Stop and release the connection."""
        ...

    def status(self) -> CapabilityStatus:
        """Return the lights status from in-memory state, named `lights`."""
        ...

    def catalog(self) -> LightCatalog:
        """Return the catalog from the last refresh; empty before the first."""
        ...

    def resolve(self, target: str) -> LightTarget | None:
        """Match a free-string target to the catalog, ignoring case; None when unknown.

        Raises:
            CapabilityUnavailableError: With `LIGHT_LIST_NOT_LOADED`, while the target list
                exists but has not loaded.
        """
        ...

    def note_miss(self) -> None:
        """Hear that a target matched nothing, so the target list may be out of date."""
        ...

    def provider_tools(self) -> tuple[str, ...]:
        """Return the backend's own tool names, sorted; empty while disconnected."""
        ...

    async def power(self, target: LightTarget, on: bool) -> LightsChange | None:
        """Switch the target's lights on or off.

        Returns:
            For the all-lights target, which lights changed; None for a name or an area, which
            Home Assistant answers as one.
        """
        ...

    async def adjust(self, target: LightTarget, adjustment: LightAdjustment) -> LightsChange | None:
        """Change the target's brightness, color or color temperature.

        Returns:
            As `power`.
        """
        ...

    async def read_status(self, target: LightTarget | None) -> StatusReading:
        """Read the state of the target's lights, or of every light for None."""
        ...


class LightsCapability(Capability):
    """Switches, dims and reports lights through a `LightsProvider`.

    Power and adjust run without confirmation by default: a light change is cheap to undo, and
    asking first made every request take two turns. A policy override can still set either tool
    to confirm.
    """

    name = "lights"
    description = "Switch, dim and report the lights"
    refine_allowance_tokens = REFINE_ALLOWANCE_TOKENS

    def __init__(
        self,
        provider: LightsProvider,
        *,
        default_target: str | None,
        counter: TokenCounter,
        area_of: Callable[[str], str | None] | None = None,
    ) -> None:
        """Build the capability; nothing connects until `start`.

        Args:
            provider: The lights backend, such as `HomeAssistantLightsProvider`.
            default_target: `MIST_LIGHTS_DEFAULT_TARGET`, the light or area a power or adjust
                call acts on when it names none and its endpoint has no area; None makes such
                a call `invalid_args`.
            counter: The catalog's token counter, which measures the target description against
                `refine_allowance_tokens`.
            area_of: The area a room device was registered for, by device name, or None for
                any other endpoint (`DeviceRegistry.area_of`), so an untargeted power or adjust
                call from a device acts on that device's area. None leaves every such call on
                `default_target`.
        """
        self._provider = provider
        self._default_target = _clean(default_target)
        self._counter = counter
        self._area_of = area_of
        # The catalog targets last measured and the target description they gave.
        self._described: tuple[tuple[str, ...], str | None] = ((), None)
        self._tools = (
            ToolSpec(
                name=POWER,
                description="Turn lights on or off.",
                args_model=PowerArgs,
                risk="physical",
                default_policy="allow",
                summarize=self._summarize_power,
                ack="Switching the lights.",
                view="lights",
            ),
            ToolSpec(
                name=ADJUST,
                description=(
                    "Change the brightness, color or color temperature of lights, including when"
                    " the user says how a light looks or feels."
                ),
                args_model=AdjustArgs,
                risk="physical",
                default_policy="allow",
                summarize=self._summarize_adjust,
                ack="Adjusting the lights.",
                view="lights",
            ),
            ToolSpec(
                name=STATUS,
                description=(
                    "Report which lights are on, to answer a question about the lights. Never a"
                    " step before changing a light; lights.power and lights.adjust act directly."
                ),
                args_model=StatusArgs,
                risk="read",
                default_policy="allow",
                summarize=self._summarize_status,
                ack="Checking the lights.",
                view="lights",
            ),
        )

    def tools(self) -> Sequence[ToolSpec]:
        """Return `lights.power`, `lights.adjust` and `lights.status`."""
        return self._tools

    async def start(self) -> None:
        """Start the provider, which connects in the background."""
        await self._provider.start()

    async def stop(self) -> None:
        """Stop the provider."""
        await self._provider.stop()

    def status(self) -> CapabilityStatus:
        """Return the provider's status."""
        return self._provider.status()

    def provider_tools(self) -> tuple[str, ...]:
        """Return the provider's own tool names."""
        return self._provider.provider_tools()

    def refine_schema(self, tool: str, schema: dict[str, object]) -> dict[str, object]:
        """Write the sorted known lights and rooms into the power and adjust target description.

        `target` stays a free string, which the provider resolves. The names come from Home
        Assistant, so they go through `quote_names`: one JSON string each, without control
        characters or line breaks, capped at 64 characters, so a light renamed to an
        instruction is one string in a list. When the whole list would add more than
        `refine_allowance_tokens` over the two tools' undescribed parameters, it names
        as many as fit and counts the rest ("and N more").
        """
        if tool not in _TARGET_TOOLS:
            return schema
        description = self._target_description(self._provider.catalog().targets())
        if description is None:
            return schema
        return _with_target_description(schema, description)

    async def invoke(self, tool: str, args: BaseModel, ctx: InvocationContext) -> ToolOutcome:
        """Resolve the target, call the provider and render the outcome.

        Raises:
            ValueError: `tool` is not one of this capability's tools.
        """
        try:
            if isinstance(args, PowerArgs) and tool == POWER:
                return await self._power(args, ctx)
            if isinstance(args, AdjustArgs) and tool == ADJUST:
                return await self._adjust(args, ctx)
            if isinstance(args, StatusArgs) and tool == STATUS:
                return await self._status(args)
        except (CapabilityUnavailableError, McpTransportError) as exc:
            reason = str(exc) or type(exc).__name__
            return ToolOutcome(
                status="unavailable",
                summary=(
                    "The light list has not loaded yet."
                    if reason == LIGHT_LIST_NOT_LOADED
                    else "The lights can't be reached right now."
                ),
                reason=reason,
            )
        except CapabilityInvocationError as exc:
            return ToolOutcome(
                status="error",
                summary="The lights did not respond to that.",
                reason=str(exc) or type(exc).__name__,
            )
        raise ValueError(f"lights has no tool {tool!r} taking {type(args).__name__}")

    # -- Tools -----------------------------------------------------------------------------

    async def _power(self, args: PowerArgs, ctx: InvocationContext) -> ToolOutcome:
        target = self._resolve_call(args.target, ctx)
        if isinstance(target, ToolOutcome):
            return target
        change = await self._provider.power(target, args.on)
        state = "on" if args.on else "off"
        data: dict[str, object] = {"target": target.value, "on": args.on}
        if change is not None:
            incomplete = _incomplete(change, f"turned {state}", data)
            if incomplete is not None:
                return incomplete
            data["changed"] = list(change.changed)
        if _ends_in_light_word(target.value):
            summary = f"{_capitalised(target.value)} {state}."
        else:
            summary = ok_summary("lights.power", target=target.value, state=state)
        return ToolOutcome(status="ok", summary=summary, data=data)

    async def _adjust(self, args: AdjustArgs, ctx: InvocationContext) -> ToolOutcome:
        target = self._resolve_call(args.target, ctx)
        if isinstance(target, ToolOutcome):
            return target
        adjustment = LightAdjustment(
            brightness_pct=args.brightness_pct, color=args.color, kelvin=args.kelvin
        )
        change = await self._provider.adjust(target, adjustment)
        data: dict[str, object] = {"target": target.value}
        data.update(
            (key, value)
            for key, value in (
                ("brightness_pct", args.brightness_pct),
                ("color", args.color),
                ("kelvin", args.kelvin),
            )
            if value is not None
        )
        if change is not None:
            incomplete = _incomplete(change, "changed", data)
            if incomplete is not None:
                return incomplete
            data["changed"] = list(change.changed)
        # The shared template adds "lights", which a target such as "Desk Lamp" already ends in.
        if args.color is None and args.kelvin is None and not _ends_in_light_word(target.value):
            summary = ok_summary("lights.adjust", target=target.value, percent=args.brightness_pct)
        else:
            summary = f"{_capitalised(_lights_phrase(target.value))} set to {_settings(args)}."
        return ToolOutcome(status="ok", summary=summary, data=data)

    async def _status(self, args: StatusArgs) -> ToolOutcome:
        target: LightTarget | None = None
        if args.target is not None:
            resolved = self._resolve(args.target, partial=True)
            if isinstance(resolved, ToolOutcome):
                return resolved
            target = resolved
        reading = await self._provider.read_status(target)
        data = {"text": reading.text, "truncated": reading.truncated}
        if reading.lights is None:
            return ToolOutcome(status="ok", summary="Here is the latest light status.", data=data)
        items = [f"{light.names[0]} is {light.state or 'unknown'}" for light in reading.lights]
        return ToolOutcome(status="ok", summary=render_read(STATUS, items), data=data)

    def _untargeted(self, ctx: InvocationContext) -> str | None:
        """Return what a power or adjust call that names no target acts on.

        The area of the device the call came from comes first, so "lights off" said to a
        bedroom device switches the bedroom. An endpoint `area_of` gives no area for, such as
        the desktop, falls back to `default_target`.
        """
        if self._area_of is not None and ctx.endpoint is not None:
            area = _clean(self._area_of(ctx.endpoint))
            if area is not None:
                return area
        return self._default_target

    def _resolve_call(self, named: str | None, ctx: InvocationContext) -> LightTarget | ToolOutcome:
        """Resolve a power or adjust call's target, or what an untargeted call acts on."""
        if named is not None:
            return self._resolve(named, partial=True)
        return self._resolve(self._untargeted(ctx))

    def _resolve(self, text: str | None, *, partial: bool = False) -> LightTarget | ToolOutcome:
        """Resolve a target, or return the `invalid_args` outcome that answers instead.

        With `partial`, a target that names no light, room or all lights but whose words are all
        in the name of exactly one light ("desk" for "Desk Lamp") resolves to that light: the
        user named it, only shorter. Two such lights or none answer as an unknown target, since
        which light is meant is then the user's to say. Only a target the call names is read
        this way; a device's area is Home Assistant's own name, and a light elsewhere that shares
        its words is not in that room.

        A target matching nothing tells the provider (`note_miss`), since the user may name a
        light added since the last read.

        Raises:
            CapabilityUnavailableError: From the provider, while the target list has not loaded.
        """
        if text is None:
            return ToolOutcome(status="invalid_args", summary=_NO_TARGET, reason="no target")
        target = self._provider.resolve(text)
        if target is not None:
            return target
        if partial:
            name = self._partial_name(text)
            target = self._provider.resolve(name) if name is not None else None
            if target is not None:
                return target
        self._provider.note_miss()
        known = self._provider.catalog().targets()
        named = ", ".join(known[:KNOWN_TARGETS_NAMED])
        if len(known) > KNOWN_TARGETS_NAMED:
            named += f" and {len(known) - KNOWN_TARGETS_NAMED} more"
        return ToolOutcome(
            status="invalid_args",
            summary=f"There is no light or room called {text}; known ones are {named}.",
            reason="unknown target",
            data={"known_targets": list(known[:KNOWN_TARGETS_NAMED])},
        )

    def _partial_name(self, text: str) -> str | None:
        """Return the name of the one light whose name holds every word of `text`, else None.

        Words are compared in the catalog's own matching form (`catalog._key`), and a light is
        counted once however many of its names hold the words.
        """
        words = set(_key(text).split())
        if not words:
            return None
        holders = [
            name
            for light in self._provider.catalog().lights
            if (name := _name_holding(light.names, words)) is not None
        ]
        return holders[0] if len(holders) == 1 else None

    # -- Summaries for proposals -----------------------------------------------------------

    def _target_phrase(self, target: str | None) -> str:
        # A summary is built from the arguments alone, without the call's endpoint, so while
        # areas are routed an untargeted call may act on a device's area rather than the
        # default target, and the summary names neither.
        chosen = target or (self._default_target if self._area_of is None else None)
        return f"the {_lights_phrase(chosen)}" if chosen else "the lights"

    def _summarize_power(self, args: BaseModel) -> str:
        power = _expect(args, PowerArgs)
        return f"turn {'on' if power.on else 'off'} {self._target_phrase(power.target)}"

    def _summarize_adjust(self, args: BaseModel) -> str:
        adjust = _expect(args, AdjustArgs)
        return f"set {self._target_phrase(adjust.target)} to {_settings(adjust)}"

    def _summarize_status(self, args: BaseModel) -> str:
        target = _expect(args, StatusArgs).target
        return f"check the {_lights_phrase(target)}" if target else "check the lights"

    # -- Target description ----------------------------------------------------------------

    def _target_description(self, targets: tuple[str, ...]) -> str | None:
        """Return the description naming as many of `targets` as the allowance holds.

        None when there are no targets, or not even one fits.
        """
        cached_targets, cached = self._described
        if cached_targets == targets:
            return cached
        quoted = [quote_names([target]) for target in targets]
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
        self._described = (targets, description)
        return description

    def _added_tokens(self, description: str) -> int:
        """The tokens `description` adds over the power and adjust parameters, undescribed.

        The measure is the one the decode grammar's schemas gave, kept byte for byte: every
        description left out, then the target's appended. Measuring against the described
        function schemas instead would let more names fit, and so change the descriptions the
        held-out set measured.
        """
        added = 0
        for spec in self._tools:
            if spec.name not in _TARGET_TOOLS:
                continue
            parameters = to_function_schema(spec)["function"]["parameters"]  # type: ignore[index]
            static = _without_descriptions(parameters)
            assert isinstance(static, dict)
            refined = _with_target_description(static, description)
            added += self._counter.count(json.dumps(refined)) - self._counter.count(
                json.dumps(static)
            )
        return added


def _expect(args: BaseModel, model: type[_Args]) -> _Args:
    # Each spec pairs its summarize hook with its own args model, so a mismatch is a bug.
    if not isinstance(args, model):
        raise TypeError(f"expected {model.__name__}, got {type(args).__name__}")
    return args


def _incomplete(change: LightsChange, done: str, data: dict[str, object]) -> ToolOutcome | None:
    """Return the outcome of an all-lights call some light did not take; None when all did.

    A partial result is an `error` that names both sides, never an `ok` for every light nor a
    failure that hides the lights that did change.
    """
    if not change.unchanged:
        return None
    total = len(change.changed) + len(change.unchanged)
    detail: dict[str, object] = {
        **data,
        "changed": list(change.changed),
        "unchanged": list(change.unchanged),
    }
    if change.reason is not None:
        detail["errors"] = change.reason
    if not change.changed:
        return ToolOutcome(
            status="error",
            summary=f"None of the {total} lights changed.",
            reason=change.reason or "no light changed",
            data=detail,
        )
    sentence = f"{len(change.changed)} of {total} lights {done}; {_named(change.unchanged)} did not"
    return ToolOutcome(status="error", summary=f"{sentence}.", reason=sentence, data=detail)


def _named(names: Sequence[str], most: int = 3) -> str:
    shown = list(names[:most])
    if len(names) > most:
        shown.append(f"{len(names) - most} more")
    if len(shown) == 1:
        return shown[0]
    return f"{', '.join(shown[:-1])} and {shown[-1]}"


def _described(quoted: Sequence[str], listed: int) -> str:
    names = ", ".join(quoted[:listed])
    if listed < len(quoted):
        names += f", and {len(quoted) - listed} more"
    return f"A light or room by name: {names}{_TARGET_TAIL}"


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


def _name_holding(names: Sequence[str], words: set[str]) -> str | None:
    """Return the first of `names` holding every one of `words`, compared by `_key`."""
    return next((name for name in names if words <= set(_key(name).split())), None)


def _ends_in_light_word(target: str) -> bool:
    words = target.casefold().split()
    return bool(words) and words[-1] in _LIGHT_WORDS


def _lights_phrase(target: str) -> str:
    return target if _ends_in_light_word(target) else f"{target} lights"


def _settings(args: AdjustArgs) -> str:
    parts = []
    if args.brightness_pct is not None:
        parts.append(f"{args.brightness_pct} percent")
    if args.color is not None:
        parts.append(args.color)
    if args.kelvin is not None:
        parts.append(f"{args.kelvin} kelvin")
    if len(parts) == 1:
        return parts[0]
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]
