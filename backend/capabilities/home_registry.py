"""`HomeRegistry`: every entity Home Assistant exposes to Assist, read from `GetLiveContext`.

Capabilities name devices by what Home Assistant calls them, so the names have to come from
Home Assistant at run time rather than from code or a prompt. The registry keeps the last good
snapshot of every exposed entity, of any domain, in memory: a capability reads the entities of
its own domain (`HomeSnapshot.of_domain`) to resolve a target and to write the names into its
tool descriptions. It has no listener API; a reader that cares about change compares what it
reads.

The layout parsed here is the one Home Assistant 2026.11 returned on 26 Nov: a JSON object whose
`result` string holds a header line, then a YAML list with one mapping per exposed entity,
carrying `names` (aliases joined by commas), `domain`, `state`, `areas` when it has one, and
`attributes` when it has any; plain text without the wrapper reads the same. Only that one
server's output has been read, so the parser stays defensive: text it cannot read gives None
rather than an exception, and the registry then keeps the snapshot it had.

When it reads: `start` reads once and then every `refresh_s`; `refresh` reads at once, as the
lights provider does on a reconnect; `update` takes text a caller read itself, as a lights
status read does; and `note_miss` reads when a name did not resolve, unless a read started
within `miss_debounce_s`. Every read restarts the `refresh_s` wait. A failed or unreadable read
is logged and keeps the last good snapshot, so a Home Assistant restart does not empty the names
capabilities show the model.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import yaml

from backend.errors import MistError

from .clock import Clock

logger = logging.getLogger(__name__)

REFRESH_S = 600.0
"""How often the snapshot is read again while the registry runs."""

MISS_DEBOUNCE_S = 30.0
"""The least time between the start of one read and a read `note_miss` asks for."""

_LIST_ITEM = "- "
# The failures one read contains, as the MCP connection's supervisor does; anything else is a
# bug and ends the periodic read (`failure`).
_CONTAINED_ERRORS = (MistError, OSError)
# How long `stop` waits, in real loop time, for a cancelled read or loop to end.
_STOP_WAIT_S = 5.0


@dataclass(frozen=True, slots=True)
class HomeEntity:
    """One entity Home Assistant exposes to Assist.

    Attributes:
        names: Its name first, then any aliases.
        domain: Its Home Assistant domain, such as "light" or "switch".
        areas: The areas it is in; empty when it has none.
        state: Its state as Home Assistant reported it ("on", "off", "21.5"), or None.
    """

    names: tuple[str, ...]
    domain: str
    areas: tuple[str, ...]
    state: str | None


@dataclass(frozen=True, slots=True)
class HomeSnapshot:
    """The entities one good read found.

    Attributes:
        entities: Every exposed entity, in the text's order.
        refreshed_at: When the read finished; None before the first good read, which is how a
            reader tells "not read yet" from "read, and nothing of this domain".
    """

    entities: tuple[HomeEntity, ...]
    refreshed_at: datetime | None

    def of_domain(self, domain: str) -> tuple[HomeEntity, ...]:
        """Return the entities of `domain`, in the text's order."""
        return tuple(entity for entity in self.entities if entity.domain == domain)

    def areas_of(self, domain: str) -> tuple[str, ...]:
        """Return the areas holding an entity of `domain`, sorted ignoring case, once each."""
        seen: dict[str, str] = {}
        for entity in self.of_domain(domain):
            for area in entity.areas:
                seen.setdefault(area.casefold(), area)
        return tuple(sorted(seen.values(), key=lambda area: (area.casefold(), area)))


EMPTY_SNAPSHOT = HomeSnapshot(entities=(), refreshed_at=None)


def live_context_body(text: str) -> str:
    """Return the context text itself, unwrapped from a JSON `result` when it has one."""
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            decoded = json.loads(stripped)
        except ValueError:
            return stripped
        if isinstance(decoded, Mapping) and isinstance(decoded.get("result"), str):
            return decoded["result"].strip()
    return stripped


def parse_live_context(text: str) -> tuple[HomeEntity, ...] | None:
    """Parse every exposed entity out of `GetLiveContext` text (module docstring for the layout).

    Returns:
        The entities found, in the text's order; None when the text cannot be read, which
        includes a list holding no entity with both names and a domain. Never raises on bad
        input.
    """
    body = live_context_body(text)
    lines = body.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(_LIST_ITEM)), None)
    if start is None:
        return None
    try:
        entries = yaml.safe_load("\n".join(lines[start:]))
    # A YAML timestamp naming an impossible date raises ValueError from its constructor, and very
    # deep nesting exhausts the recursion limit; both are text this parser cannot read.
    except (yaml.YAMLError, ValueError, RecursionError):
        return None
    if not isinstance(entries, list):
        return None
    entities = tuple(entity for entity in map(_entity, entries) if entity is not None)
    return entities or None


def _entity(entry: object) -> HomeEntity | None:
    if not isinstance(entry, Mapping):
        return None
    domain = entry.get("domain")
    names = _phrases(entry.get("names"))
    if not isinstance(domain, str) or not domain.strip() or not names:
        return None
    return HomeEntity(
        names=names,
        domain=domain.strip().casefold(),
        areas=_phrases(entry.get("areas")),
        state=_state(entry.get("state")),
    )


def _phrases(value: object) -> tuple[str, ...]:
    """Read a comma-joined string or a list of strings; anything else reads as none."""
    if isinstance(value, str):
        parts: Iterable[object] = value.split(",")
    elif isinstance(value, list):
        parts = value
    else:
        return ()
    return tuple(" ".join(part.split()) for part in parts if isinstance(part, str) and part.strip())


def _state(state: object) -> str | None:
    # YAML reads an unquoted `on` or `off` as a boolean, a bare number as a number and an
    # unquoted timestamp as a datetime; each still reads as the text Home Assistant sent.
    if isinstance(state, bool):
        return "on" if state else "off"
    if isinstance(state, int | float):
        return str(state)
    if isinstance(state, datetime | date):
        return state.isoformat()
    if isinstance(state, str) and state.strip():
        return state.strip()
    return None


def _describe(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


class HomeRegistry:
    """The last good snapshot of Home Assistant's exposed entities, and when to read it again."""

    def __init__(
        self,
        read_live_context: Callable[[], Awaitable[str]],
        clock: Clock,
        *,
        refresh_s: float = REFRESH_S,
        miss_debounce_s: float = MISS_DEBOUNCE_S,
    ) -> None:
        """Build a registry with an empty snapshot; nothing is read until asked.

        Args:
            read_live_context: Returns `GetLiveContext` text, raising a `MistError` or `OSError`
                when it cannot; bounded by its own timeout.
            clock: Paces the periodic read and stamps each snapshot.
            refresh_s: The wait between periodic reads.
            miss_debounce_s: The least time between the start of a read and a read for a miss.

        Raises:
            ValueError: An interval is not finite or not above 0.
        """
        for label, value in (("refresh_s", refresh_s), ("miss_debounce_s", miss_debounce_s)):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{label} must be finite and above 0, not {value}")
        self._read_live_context = read_live_context
        self._clock = clock
        self._refresh_interval = timedelta(seconds=refresh_s)
        self._miss_debounce = timedelta(seconds=miss_debounce_s)
        self._snapshot = EMPTY_SNAPSHOT
        self._read: asyncio.Task[HomeSnapshot] | None = None
        self._loop: asyncio.Task[None] | None = None
        self._started = False
        self._stopping = False
        self._last_read: datetime | None = None
        self._next_read = clock.now()
        self._failure: str | None = None

    # -- Lifecycle -------------------------------------------------------------------------

    async def start(self) -> None:
        """Read once, then start the periodic read; returns after the first read.

        A failed first read leaves the snapshot empty and the periodic read running.

        Raises:
            Exception: Anything outside the contained failures, which is a bug in the reader;
                the periodic read is then not started.
        """
        if self._started:
            return
        self._started = True
        self._stopping = False
        await self.refresh()
        if self._stopping:
            return
        self._loop = asyncio.create_task(self._refresh_loop(), name="home-registry-refresh")
        self._loop.add_done_callback(self._on_loop_done)

    async def stop(self) -> None:
        """Cancel the periodic read and any read in flight, waiting a few seconds at most."""
        self._stopping = True
        pending = {task for task in (self._loop, self._read) if task is not None}
        pending = {task for task in pending if not task.done()}
        for task in pending:
            task.cancel()
        if pending:
            _, still = await asyncio.wait(pending, timeout=_STOP_WAIT_S)
            if still:
                logger.warning("Home registry read still running %g s after stop", _STOP_WAIT_S)

    @property
    def failure(self) -> str | None:
        """Why the periodic read ended without `stop`; None while it runs, or after `stop`."""
        return self._failure

    # -- Reading ---------------------------------------------------------------------------

    def snapshot(self) -> HomeSnapshot:
        """Return the last good snapshot; `EMPTY_SNAPSHOT` before the first good read."""
        return self._snapshot

    async def refresh(self) -> HomeSnapshot:
        """Read now, or join the read already in flight, and return the snapshot after it.

        A failed or unreadable read is logged and returns the last good snapshot.

        Raises:
            Exception: Anything outside the contained failures, which is a bug in the reader.
        """
        return await asyncio.shield(self._begin_read())

    def update(self, text: str) -> HomeSnapshot | None:
        """Take `GetLiveContext` text a caller read itself, as a lights status read does.

        It counts as a read: the periodic wait restarts and a miss is debounced against it.

        Returns:
            The new snapshot, or None when the text cannot be read; the last good snapshot is
            kept then, and the reason logged.
        """
        self._mark_read()
        return self._accept(text)

    def note_miss(self) -> None:
        """Ask for a read because a name did not resolve; dropped within `miss_debounce_s`.

        The read runs in a task of its own, so the caller does not wait for it and its next
        call sees the result. A read already in flight counts as the read asked for.
        """
        if self._read is not None and not self._read.done():
            return
        last = self._last_read
        if last is not None and self._clock.now() - last < self._miss_debounce:
            return
        self._begin_read().add_done_callback(self._on_miss_read_done)

    def _begin_read(self) -> asyncio.Task[HomeSnapshot]:
        if self._read is None or self._read.done():
            self._mark_read()
            self._read = asyncio.create_task(self._read_once(), name="home-registry-read")
            self._read.add_done_callback(_consume_result)
        return self._read

    def _mark_read(self) -> None:
        now = self._clock.now()
        self._last_read = now
        self._next_read = now + self._refresh_interval

    async def _read_once(self) -> HomeSnapshot:
        try:
            text = await self._read_live_context()
        except _CONTAINED_ERRORS as exc:
            logger.warning(
                "Home registry read failed, keeping the last snapshot: %s", _describe(exc)
            )
            return self._snapshot
        self._accept(text)
        return self._snapshot

    def _accept(self, text: str) -> HomeSnapshot | None:
        entities = parse_live_context(text)
        if entities is None:
            logger.warning(
                "Home registry could not read %d characters of GetLiveContext text, keeping "
                "the last snapshot",
                len(text),
            )
            return None
        self._snapshot = HomeSnapshot(entities=entities, refreshed_at=self._clock.now())
        logger.info("Home registry read %d entities", len(entities))
        return self._snapshot

    # -- Periodic read ---------------------------------------------------------------------

    async def _refresh_loop(self) -> None:
        while not self._stopping:
            wait_s = (self._next_read - self._clock.now()).total_seconds()
            if wait_s > 0:
                await self._clock.sleep(wait_s)
            else:
                await self.refresh()

    def _on_loop_done(self, task: asyncio.Task[None]) -> None:
        """Record an end of the periodic read that `stop` did not ask for."""
        if self._stopping:
            return
        if task.cancelled():
            reason = "home registry refresh was cancelled without stop()"
            logger.error("%s", reason)
        else:
            exc = task.exception()
            if exc is None:
                reason = "home registry refresh returned, which it never does by design"
                logger.error("%s", reason)
            else:
                reason = f"home registry refresh died: {type(exc).__name__}: {exc}"
                logger.error("%s", reason, exc_info=exc)
        self._failure = reason

    def _on_miss_read_done(self, task: asyncio.Task[HomeSnapshot]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error(
                "Home registry read for a miss died: %s: %s",
                type(exc).__name__,
                exc,
                exc_info=exc,
            )


def _consume_result(task: asyncio.Task[HomeSnapshot]) -> None:
    # A read nobody awaits (one a miss started, or one a cancelled caller left) would otherwise
    # log "exception was never retrieved"; whoever awaits it still sees the exception.
    if not task.cancelled():
        task.exception()
