"""`HomeAssistantLightsProvider`: MIST's lights calls mapped onto Home Assistant's MCP tools.

The mapping follows Home Assistant's documented built-in intents: power goes to `HassTurnOn` and
`HassTurnOff`, adjust to `HassLightSet`, both with a `name` or `area` slot and a `domain` slot
listing light, and status to `GetLiveContext`, or `HassGetState` when that is not listed.

Home Assistant 2026.11 lists each tool with its source as a prefix: a tools/list read on 26 Nov,
on `/api/mcp` and `/api/mcp/assist` alike, gave `intent__HassTurnOn`, `intent__HassTurnOff`,
`light__HassLightSet` and `homeassistant__GetLiveContext`, while earlier servers list the bare
names. So each tool resolves against the listing as its bare name, else the one listed name
ending in `__<name>`, and is called under the listed name; two such names and no bare one count
as missing rather than a guess. Reasons name the bare tool. Slot schemas under the prefixed names
have not been exercised live.

Light targets come from the home registry (`backend/capabilities/home_registry.py`), which reads
`GetLiveContext`. The provider starts it on the first connect at which `GetLiveContext` is
listed, so its first read is the on-connect read; asks it to read again on every reconnect and
after a call saw the session drop; and hands it the text of every status read. The registry
reads every `REFRESH_S` on its own. The connection watch that does this runs in a task of its
own, outside any turn, and is supervised the way the MCP connection's task is: anything it does
not contain ends it, is logged at ERROR, and leaves lights `degraded` with the reason, as a dead
registry refresh does.

Before the registry's first good read, two cases stay apart. When `GetLiveContext` is not
listed there will never be a snapshot, so a target passes through to Home Assistant as a name
and its own answer decides. When it is listed and no read has answered, `resolve` raises
`unavailable` ("the light list has not loaded yet") rather than send a call on a guess the next
read would settle.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence

from backend.errors import (
    CapabilityInvocationError,
    CapabilityUnavailableError,
    McpTransportError,
)

from ..clock import Clock
from ..contracts import CapabilityState, CapabilityStatus
from ..home_registry import HomeEntity, HomeRegistry, live_context_body
from ..mcp.connection import McpConnection
from ..mcp.transport import McpToolResult
from .capability import LightAdjustment, LightsChange, StatusReading
from .catalog import (
    EMPTY_CATALOG,
    LIGHT_LIST_NOT_LOADED,
    LightCatalog,
    LightTarget,
    all_lights,
)

logger = logging.getLogger(__name__)

TURN_ON = "HassTurnOn"
TURN_OFF = "HassTurnOff"
LIGHT_SET = "HassLightSet"
LIVE_CONTEXT = "GetLiveContext"
GET_STATE = "HassGetState"

STATUS_TEXT_MAX_CHARS = 1500
"""The most of a status tool's text that reaches the model."""

_POLL_S = 1.0
# The failures of one light's call in the all-lights fallback, which mark that light unchanged.
_LIGHT_FAILURES = (CapabilityInvocationError, CapabilityUnavailableError, McpTransportError)
_NAME = "lights"
_DOMAIN = ["light"]


def _check_timeout(label: str, value: float) -> None:
    if not 0 < value < float("inf"):
        raise ValueError(f"{label} must be finite and above 0, not {value}")


def live_context_reader(
    connection: McpConnection, *, call_timeout_s: float
) -> Callable[[], Awaitable[str]]:
    """Return the `read_live_context` a `HomeRegistry` takes, over Home Assistant's MCP server.

    Each read resolves `GetLiveContext` against the current listing (bare, or the one
    `<source>__GetLiveContext`), as the provider's calls do, and calls it with no arguments.

    Args:
        connection: The provider's connection; the reader neither starts nor stops it.
        call_timeout_s: Bounds each read (`MIST_CAPABILITY_TOOL_TIMEOUT_S`).

    Raises:
        ValueError: `call_timeout_s` is not finite or not above 0.
    """
    _check_timeout("call_timeout_s", call_timeout_s)

    async def read_live_context() -> str:
        """Read `GetLiveContext` once.

        Raises:
            CapabilityUnavailableError: The connection is down, with its reason; or Home
                Assistant does not list `GetLiveContext`, or lists it more than once.
            CapabilityInvocationError: Home Assistant marked the result as an error.
            McpTransportError: From the connection.
        """
        state = connection.state()
        if state.state != "available":
            raise CapabilityUnavailableError(state.reason or "not connected")
        listed = frozenset(tool.name for tool in connection.tools())
        tool = _resolve(LIVE_CONTEXT, listed)
        if tool is None:
            raise CapabilityUnavailableError(_unresolved_reason((LIVE_CONTEXT,), listed))
        result = await connection.call_tool(tool, {}, timeout_s=call_timeout_s)
        if result.is_error:
            raise CapabilityInvocationError(result.text.strip() or f"{tool} failed")
        return result.text

    return read_live_context


class HomeAssistantLightsProvider:
    """A `LightsProvider` over one `McpConnection` to Home Assistant's MCP server.

    It owns the connection and the home registry: `start` and `stop` start and stop both.
    """

    def __init__(
        self,
        connection: McpConnection,
        clock: Clock,
        *,
        registry: HomeRegistry,
        call_timeout_s: float,
        stop_timeout_s: float = 5.0,
    ) -> None:
        """Build a stopped provider.

        Args:
            connection: The supervised connection to Home Assistant, not yet started.
            clock: Paces the connection watch and stamps statuses.
            registry: The home registry, reading `GetLiveContext` over `connection`
                (`live_context_reader`); not yet started.
            call_timeout_s: Bounds every tool call (`MIST_CAPABILITY_TOOL_TIMEOUT_S`, which also
                bounds a call in the host).
            stop_timeout_s: How long `stop` waits, in real loop time, for the connection watch.

        Raises:
            ValueError: A timeout is not finite or not above 0.
        """
        _check_timeout("call_timeout_s", call_timeout_s)
        _check_timeout("stop_timeout_s", stop_timeout_s)
        self._connection = connection
        self._clock = clock
        self._registry = registry
        self._call_timeout_s = call_timeout_s
        self._stop_timeout_s = stop_timeout_s
        self._registry_started = False
        self._task: asyncio.Task[None] | None = None
        self._stopping = False
        self._watch_failure: str | None = None
        # Set when a call saw the session drop, so the next poll reads again even when the
        # supervisor reconnected before the poll could see the connection down.
        self._stale = False

    # -- Lifecycle -------------------------------------------------------------------------

    async def start(self) -> None:
        """Start the connection and its watch; returns without waiting to connect."""
        if self._task is not None:
            return
        await self._connection.start()
        self._task = asyncio.create_task(self._watch_loop(), name="lights-connection-watch")
        self._task.add_done_callback(self._on_watch_done)

    async def stop(self) -> None:
        """Stop the watch, waiting at most `stop_timeout_s`, then the registry and connection."""
        self._stopping = True
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=self._stop_timeout_s)
            if not done:
                logger.warning(
                    "Lights connection watch still running %g s after stop; leaving it to end",
                    self._stop_timeout_s,
                )
        await self._registry.stop()
        await self._connection.stop()

    # -- State -----------------------------------------------------------------------------

    def status(self) -> CapabilityStatus:
        """Return the lights status from the connection and the listed tools.

        While the connection is down this is its status under the name lights, `task_dead`
        included. Once it is up, a missing `HassTurnOn` or `HassTurnOff` makes lights
        `unavailable`; a missing `HassLightSet`, both status tools missing, a dead connection
        watch or a dead registry refresh makes them `degraded`. The reason names each missing
        tool, and each tool listed more than once.
        """
        connection = self._connection.state()
        if connection.state != "available":
            return CapabilityStatus(
                name=_NAME,
                state="unavailable",
                reason=connection.reason,
                checked_at=connection.checked_at,
                task_dead=connection.task_dead,
            )
        listed = self._listed()
        missing = [tool for tool in (TURN_ON, TURN_OFF) if _resolve(tool, listed) is None]
        if missing:
            return self._status("unavailable", _unresolved_reason(missing, listed))
        problems = []
        lacking = [] if _resolve(LIGHT_SET, listed) is not None else [LIGHT_SET]
        if _resolve(LIVE_CONTEXT, listed) is None and _resolve(GET_STATE, listed) is None:
            lacking.extend((LIVE_CONTEXT, GET_STATE))
        if lacking:
            problems.append(_unresolved_reason(lacking, listed))
        problems.extend(
            failure
            for failure in (self._watch_failure, self._registry.failure)
            if failure is not None
        )
        if problems:
            return self._status("degraded", "; ".join(problems))
        return self._status("available", None)

    def catalog(self) -> LightCatalog:
        """Return the lights of the registry's last good snapshot, kept while disconnected."""
        return LightCatalog.from_snapshot(self._registry.snapshot())

    def resolve(self, target: str) -> LightTarget | None:
        """Match `target` to the registry's lights; None when it matches none.

        Before the registry's first good read: when `GetLiveContext` is not listed, MIST
        cannot tell a light from an area or a known target from an unknown one, so the words
        pass through as a `name` and Home Assistant's own answer decides; when it is listed,
        the registry is asked for a read (`note_miss`, debounced) and the call is refused.

        Raises:
            CapabilityUnavailableError: `GetLiveContext` is listed and no read has answered,
                with `LIGHT_LIST_NOT_LOADED`.
        """
        snapshot = self._registry.snapshot()
        if snapshot.refreshed_at is not None:
            return LightCatalog.from_snapshot(snapshot).resolve(target)
        if _resolve(LIVE_CONTEXT, self._listed()) is not None:
            self._registry.note_miss()
            raise CapabilityUnavailableError(LIGHT_LIST_NOT_LOADED)
        return all_lights(target) or LightTarget(kind="name", value=" ".join(target.split()))

    def note_miss(self) -> None:
        """Ask the registry for a read because a target matched nothing."""
        self._registry.note_miss()

    def provider_tools(self) -> tuple[str, ...]:
        """Return the sorted tool names of the last `list_tools`, or `()` while disconnected."""
        if self._connection.state().state != "available":
            return ()
        return tuple(sorted(self._listed()))

    # -- Calls -----------------------------------------------------------------------------

    async def power(self, target: LightTarget, on: bool) -> LightsChange | None:
        """Call `HassTurnOn` or `HassTurnOff` for the target's lights.

        The tool is resolved first, so a missing one gives the same reason as `status` rather
        than Home Assistant's unknown-tool error. The all-lights target is `_act`'s.

        Raises:
            CapabilityUnavailableError: The connection is down, with its reason; or Home
                Assistant does not list the tool, or lists it more than once.
        """
        tool = TURN_ON if on else TURN_OFF
        # A down connection lists no tools, so it is left to raise its own reason, which
        # "lacks HassTurnOn" would hide.
        if self._connection.state().state == "available":
            tool = self._require(tool)
        return await self._act(tool, target, {})

    async def adjust(self, target: LightTarget, adjustment: LightAdjustment) -> LightsChange | None:
        """Call `HassLightSet` with the settings given.

        Raises:
            CapabilityUnavailableError: Home Assistant does not list `HassLightSet`, or lists
                it more than once.
        """
        tool = self._require(LIGHT_SET)
        settings = {
            slot: value
            for slot, value in (
                ("brightness", adjustment.brightness_pct),
                ("color", adjustment.color),
                ("temperature", adjustment.kelvin),
            )
            if value is not None
        }
        return await self._act(tool, target, settings)

    async def _act(
        self, tool: str, target: LightTarget, settings: Mapping[str, object]
    ) -> LightsChange | None:
        """Call `tool` on the target; for all lights, say which lights changed.

        All lights go as the light domain alone, one call. If Home Assistant refuses that, the
        call is made once per light of the registry's snapshot by name, so a light with no area
        is not missed; the calls run concurrently, so many lights still finish inside the
        host's invoke bound.

        Raises:
            CapabilityInvocationError: Home Assistant refused a name or area call, or refused
                the domain call while no light list is known.
        """
        slots = {**_target_slots(target), **settings}
        if target.kind != "all":
            await self._call(tool, slots)
            return None
        names = _light_names(self.catalog())
        try:
            await self._call(tool, slots)
        except CapabilityInvocationError as exc:
            if not names:
                raise
            logger.info(
                "Home Assistant refused %s for the light domain (%s); calling %d lights by name",
                tool,
                exc,
                len(names),
            )
            return await self._each_light(tool, names, settings)
        return LightsChange(changed=names, unchanged=())

    async def _each_light(
        self, tool: str, names: tuple[str, ...], settings: Mapping[str, object]
    ) -> LightsChange:
        """Call `tool` once per light name, concurrently, and sort the lights by the answers.

        A failure `_call` raises for one light marks that light unchanged; anything else is a
        bug and propagates.
        """
        results = await asyncio.gather(
            *(
                self._call(tool, {"name": name, "domain": list(_DOMAIN), **settings})
                for name in names
            ),
            return_exceptions=True,
        )
        changed: list[str] = []
        unchanged: list[str] = []
        reasons: list[str] = []
        for name, result in zip(names, results, strict=True):
            if isinstance(result, _LIGHT_FAILURES):
                unchanged.append(name)
                reasons.append(f"{name}: {str(result) or type(result).__name__}")
            elif isinstance(result, BaseException):
                raise result
            else:
                changed.append(name)
        return LightsChange(
            changed=tuple(changed), unchanged=tuple(unchanged), reason="; ".join(reasons) or None
        )

    async def read_status(self, target: LightTarget | None) -> StatusReading:
        """Read `GetLiveContext`, handing its text to the registry, or else `HassGetState`.

        Raises:
            CapabilityUnavailableError: Home Assistant resolves neither status tool.
        """
        listed = self._listed()
        live_context = _resolve(LIVE_CONTEXT, listed)
        if live_context is not None:
            result = await self._call(live_context, {})
            snapshot = self._registry.update(result.text)
            catalog = EMPTY_CATALOG if snapshot is None else LightCatalog.from_snapshot(snapshot)
            lights = catalog.lights_for(target) if not catalog.is_empty else None
            return _reading(live_context_body(result.text), lights)
        get_state = _resolve(GET_STATE, listed)
        if get_state is not None:
            slots = _target_slots(target) if target is not None else {"domain": list(_DOMAIN)}
            result = await self._call(get_state, slots)
            return _reading(result.text, None)
        raise CapabilityUnavailableError(_unresolved_reason((LIVE_CONTEXT, GET_STATE), listed))

    async def _call(self, tool: str, arguments: Mapping[str, object]) -> McpToolResult:
        """Call one tool, bounded by `call_timeout_s`; a tool error raises with its text.

        Raises:
            CapabilityInvocationError: Home Assistant marked the result as an error.
            CapabilityUnavailableError, McpTransportError: From the connection.
        """
        try:
            result = await self._connection.call_tool(
                tool, arguments, timeout_s=self._call_timeout_s
            )
        except (CapabilityUnavailableError, McpTransportError):
            self._stale = True
            raise
        if result.is_error:
            raise CapabilityInvocationError(result.text.strip() or f"{tool} failed")
        return result

    def _listed(self) -> frozenset[str]:
        return frozenset(tool.name for tool in self._connection.tools())

    def _require(self, tool: str) -> str:
        """Return the listed name `tool` resolves to.

        Raises:
            CapabilityUnavailableError: `tool` is not listed, or is listed more than once.
        """
        listed = self._listed()
        name = _resolve(tool, listed)
        if name is None:
            raise CapabilityUnavailableError(_unresolved_reason((tool,), listed))
        return name

    def _status(self, state: CapabilityState, reason: str | None) -> CapabilityStatus:
        return CapabilityStatus(
            name=_NAME, state=state, reason=reason, checked_at=self._clock.now()
        )

    # -- Connection watch ------------------------------------------------------------------

    async def _watch_loop(self) -> None:
        connected = False
        while not self._stopping:
            if self._connection.state().state == "available":
                if not connected or self._stale:
                    connected = True
                    self._stale = False
                    await self._read_registry()
            else:
                connected = False
            if self._stopping:
                break
            await self._clock.sleep(_POLL_S)

    async def _read_registry(self) -> None:
        """Start the registry on the first connect listing `GetLiveContext`, else refresh it.

        The registry contains a failed read itself; anything else it raises ends the watch.
        """
        if _resolve(LIVE_CONTEXT, self._listed()) is None:
            return
        if self._registry_started:
            await self._registry.refresh()
            return
        self._registry_started = True
        await self._registry.start()

    def _on_watch_done(self, task: asyncio.Task[None]) -> None:
        """Record an end of the connection watch that `stop` did not ask for."""
        if self._stopping:
            return
        if task.cancelled():
            reason = "lights connection watch was cancelled without stop()"
            logger.error("%s", reason)
        else:
            exc = task.exception()
            if exc is None:
                reason = "lights connection watch returned, which it never does by design"
                logger.error("%s", reason)
            else:
                reason = f"lights connection watch died: {type(exc).__name__}: {exc}"
                logger.error("%s", reason, exc_info=exc)
        self._watch_failure = reason


def _matches(tool: str, listed: frozenset[str]) -> tuple[str, ...]:
    """Return the bare name alone when listed, else every `<source>__<tool>` name, sorted."""
    if tool in listed:
        return (tool,)
    return tuple(
        sorted(name for name in listed if "__" in name and name.rpartition("__")[2] == tool)
    )


def _resolve(tool: str, listed: frozenset[str]) -> str | None:
    """Return the one listed name `tool` resolves to, or None when it has none or several."""
    matches = _matches(tool, listed)
    return matches[0] if len(matches) == 1 else None


def _unresolved_reason(tools: Sequence[str], listed: frozenset[str]) -> str:
    """Name the unresolved `tools` by their bare names, the missing ones in one phrase."""
    lacking = [tool for tool in tools if not _matches(tool, listed)]
    phrases = [f"Home Assistant lacks {' and '.join(lacking)}"] if lacking else []
    for tool in tools:
        matches = _matches(tool, listed)
        if len(matches) > 1:
            phrases.append(f"Home Assistant lists {tool} more than once ({', '.join(matches)})")
    return " and ".join(phrases)


def _target_slots(target: LightTarget) -> dict[str, object]:
    if target.kind == "all":
        return {"domain": list(_DOMAIN)}
    return {target.kind: target.value, "domain": list(_DOMAIN)}


def _light_names(catalog: LightCatalog) -> tuple[str, ...]:
    """Return each light's first name, in snapshot order, without case duplicates."""
    seen: dict[str, str] = {}
    for light in catalog.lights:
        seen.setdefault(light.names[0].casefold(), light.names[0])
    return tuple(seen.values())


def _reading(text: str, lights: tuple[HomeEntity, ...] | None) -> StatusReading:
    return StatusReading(
        text=text[:STATUS_TEXT_MAX_CHARS],
        lights=lights,
        truncated=len(text) > STATUS_TEXT_MAX_CHARS,
    )
