"""Tests for `HomeRegistry`: parsing `GetLiveContext` text and when the snapshot is refreshed.

The registry is driven by a scripted reader and the fake clock, so every refresh a test sees is
one the registry asked for. Invented names only.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from datetime import timedelta

import pytest
import pytest_asyncio

from backend.capabilities.home_registry import (
    EMPTY_SNAPSHOT,
    HomeEntity,
    HomeRegistry,
    HomeSnapshot,
    live_context_body,
    parse_live_context,
)
from backend.errors import CapabilityInvocationError, McpTransportError
from tests.unit.capabilities.fakes import DEFAULT_START, FakeClock

LOGGER = "backend.capabilities.home_registry"

# The layout Home Assistant 2026.11 returned on 26 Nov: a header line, then one YAML mapping per
# exposed entity of any domain, aliases joined by commas, quoted states, `attributes` when it has
# any, the whole text inside a JSON object's `result`.
LIVE_CONTEXT = (
    "Live Context: An overview of the areas and the devices in this smart home:\n"
    "- names: Reading Lamp, Desk Light\n"
    "  domain: light\n"
    "  state: 'on'\n"
    "  areas: Study\n"
    "  attributes:\n"
    "    brightness: '178'\n"
    "- names: Porch Light\n"
    "  domain: light\n"
    "  state: 'off'\n"
    "  areas: Front Porch\n"
    "- names: Kettle\n"
    "  domain: switch\n"
    "  state: off\n"
    "  areas: Kitchen\n"
    "- names: Hall Thermometer\n"
    "  domain: sensor\n"
    "  state: 21.5\n"
    "  areas: [Hall, Stairs]\n"
    "- names: Evening Glow\n"
    "  domain: scene\n"
    "  state: '2026-11-20T18:04:11.123456+00:00'\n"
)

PARSED = (
    HomeEntity(names=("Reading Lamp", "Desk Light"), domain="light", areas=("Study",), state="on"),
    HomeEntity(names=("Porch Light",), domain="light", areas=("Front Porch",), state="off"),
    # An unquoted `off` is a YAML boolean; it still reads as the state "off".
    HomeEntity(names=("Kettle",), domain="switch", areas=("Kitchen",), state="off"),
    HomeEntity(
        names=("Hall Thermometer",), domain="sensor", areas=("Hall", "Stairs"), state="21.5"
    ),
    HomeEntity(
        names=("Evening Glow",),
        domain="scene",
        areas=(),
        state="2026-11-20T18:04:11.123456+00:00",
    ),
)

ONE_LIGHT = "- names: Attic Lamp\n  domain: light\n  state: 'off'\n  areas: Attic\n"


class ScriptedReader:
    """A `read_live_context` that answers from `script`, then with `text`; it counts reads."""

    def __init__(self, text: str = LIVE_CONTEXT) -> None:
        self.text = text
        self.script: deque[str | BaseException] = deque()
        self.reads = 0

    async def __call__(self) -> str:
        self.reads += 1
        if self.script:
            scripted = self.script.popleft()
            if isinstance(scripted, BaseException):
                raise scripted
            return scripted
        return self.text


async def _drain() -> None:
    """Let tasks the registry spawned run to their next wait."""
    for _ in range(20):
        await asyncio.sleep(0)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def reader() -> ScriptedReader:
    return ScriptedReader()


@pytest_asyncio.fixture
async def registry(clock, reader):
    built = HomeRegistry(reader, clock)
    yield built
    await built.stop()


class TestParse:
    def test_reads_every_exposed_entity_of_any_domain(self):
        assert parse_live_context(LIVE_CONTEXT) == PARSED

    def test_json_wrapped_text_parses_as_the_same_text_unwrapped(self):
        wrapped = json.dumps({"result": LIVE_CONTEXT})

        assert parse_live_context(wrapped) == parse_live_context(LIVE_CONTEXT)
        assert live_context_body(wrapped) == LIVE_CONTEXT.strip()

    def test_accepts_list_valued_names_and_areas(self):
        text = "- names: [Hall Light]\n  domain: light\n  state: 'off'\n  areas: [Hall, Stairs]\n"

        assert parse_live_context(text) == (
            HomeEntity(
                names=("Hall Light",), domain="light", areas=("Hall", "Stairs"), state="off"
            ),
        )

    def test_an_entry_without_names_or_domain_is_left_out(self):
        text = ONE_LIGHT + "- names: Orphan\n  state: 'on'\n- domain: light\n  state: 'on'\n"

        assert [entity.names for entity in parse_live_context(text) or ()] == [("Attic Lamp",)]

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty"),
            pytest.param("Live Context: nothing exposed", id="no-list"),
            pytest.param("- names: [unclosed\n  domain: light", id="bad-yaml"),
            pytest.param("{not json", id="bad-json"),
            pytest.param(json.dumps({"success": False}), id="json-without-result"),
            pytest.param(json.dumps([1, 2]), id="json-list"),
            pytest.param("- just a string\n- 42\n", id="no-mappings"),
            pytest.param("- names: 7\n  domain: light\n", id="numeric-names"),
            pytest.param("key: value\n", id="mapping-not-list"),
            pytest.param("\x00\x01 binary", id="binary"),
            pytest.param("- names: Lamp\n  domain: light\n  state: 2026-13-45\n", id="bad-date"),
            pytest.param("- " + "[" * 5000 + "]" * 5000 + "\n", id="deep-nesting"),
        ],
    )
    def test_unreadable_text_gives_none_without_raising(self, text):
        assert parse_live_context(text) is None


class TestSnapshot:
    def test_of_domain_keeps_the_domains_entities_in_text_order(self):
        snapshot = HomeSnapshot(entities=PARSED, refreshed_at=DEFAULT_START)

        assert snapshot.of_domain("light") == PARSED[:2]
        assert snapshot.of_domain("climate") == ()

    def test_areas_of_lists_the_areas_holding_the_domain_sorted_once_each(self):
        entities = (
            *PARSED,
            HomeEntity(names=("Spare Lamp",), domain="light", areas=("study",), state=None),
        )
        snapshot = HomeSnapshot(entities=entities, refreshed_at=DEFAULT_START)

        assert snapshot.areas_of("light") == ("Front Porch", "Study")
        assert snapshot.areas_of("sensor") == ("Hall", "Stairs")

    def test_the_empty_snapshot_has_no_read_time(self):
        assert HomeSnapshot(entities=(), refreshed_at=None) == EMPTY_SNAPSHOT


class TestConstruction:
    @pytest.mark.parametrize("field", ["refresh_s", "miss_debounce_s"])
    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
    def test_intervals_must_be_finite_and_positive(self, clock, reader, field, bad):
        with pytest.raises(ValueError, match=field):
            HomeRegistry(reader, clock, **{field: bad})

    def test_the_snapshot_is_empty_before_the_first_read(self, clock, reader):
        assert HomeRegistry(reader, clock).snapshot() == EMPTY_SNAPSHOT
        assert reader.reads == 0


class TestRefresh:
    @pytest.mark.asyncio
    async def test_start_reads_once_and_stamps_the_snapshot(self, registry, reader, clock):
        await registry.start()

        assert reader.reads == 1
        assert registry.snapshot() == HomeSnapshot(entities=PARSED, refreshed_at=clock.now())

    @pytest.mark.asyncio
    async def test_refreshes_every_ten_minutes(self, registry, reader, clock):
        await registry.start()
        reader.text = ONE_LIGHT

        await clock.advance(599.0)
        assert reader.reads == 1
        await clock.advance(1.0)

        assert reader.reads == 2
        assert registry.snapshot().of_domain("light")[0].names == ("Attic Lamp",)
        assert clock.stalled == []

    @pytest.mark.asyncio
    async def test_refresh_returns_the_new_snapshot(self, registry, reader):
        await registry.start()
        reader.text = ONE_LIGHT

        snapshot = await registry.refresh()

        assert snapshot is registry.snapshot()
        assert [entity.names for entity in snapshot.entities] == [("Attic Lamp",)]

    @pytest.mark.asyncio
    async def test_a_refresh_pushes_the_next_periodic_one_back(self, registry, reader, clock):
        await registry.start()
        await clock.advance(300.0)
        await registry.refresh()

        await clock.advance(300.0)
        assert reader.reads == 2
        await clock.advance(300.0)

        assert reader.reads == 3

    @pytest.mark.asyncio
    async def test_concurrent_refreshes_share_one_read(self, registry, reader):
        first, second = await asyncio.gather(registry.refresh(), registry.refresh())

        assert reader.reads == 1
        assert first is second

    @pytest.mark.asyncio
    async def test_a_failed_read_logs_and_keeps_the_last_snapshot(
        self, registry, reader, clock, caplog
    ):
        await registry.start()
        kept = registry.snapshot()
        reader.script.append(McpTransportError("connection reset"))

        with caplog.at_level(logging.WARNING, logger=LOGGER):
            snapshot = await registry.refresh()

        assert snapshot is kept is registry.snapshot()
        assert any("connection reset" in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_a_tool_error_logs_and_keeps_the_last_snapshot(self, registry, reader, caplog):
        await registry.start()
        kept = registry.snapshot()
        reader.script.append(CapabilityInvocationError("context unavailable"))

        with caplog.at_level(logging.WARNING, logger=LOGGER):
            await registry.refresh()

        assert registry.snapshot() is kept
        assert any("context unavailable" in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_unreadable_text_logs_and_keeps_the_last_snapshot(self, registry, reader, caplog):
        await registry.start()
        kept = registry.snapshot()
        reader.script.append("Live Context: the server is restarting")

        with caplog.at_level(logging.WARNING, logger=LOGGER):
            await registry.refresh()

        assert registry.snapshot() is kept
        assert any(r.levelno == logging.WARNING for r in caplog.records if r.name == LOGGER)

    @pytest.mark.asyncio
    async def test_a_failed_first_read_leaves_the_snapshot_empty(self, registry, reader):
        reader.script.append(McpTransportError("connection refused"))

        await registry.start()

        assert registry.snapshot() == EMPTY_SNAPSHOT

    @pytest.mark.asyncio
    async def test_a_bug_in_a_read_ends_the_loop_and_is_reported(
        self, registry, reader, clock, caplog
    ):
        await registry.start()
        assert registry.failure is None
        reader.script.append(RuntimeError("parser fault"))

        with caplog.at_level(logging.ERROR, logger=LOGGER):
            await clock.advance(600.0)
            await _drain()

        assert registry.failure is not None
        assert "parser fault" in registry.failure
        assert any(r.levelno == logging.ERROR for r in caplog.records if r.name == LOGGER)

    @pytest.mark.asyncio
    async def test_stop_ends_the_loop(self, clock, reader):
        registry = HomeRegistry(reader, clock)
        await registry.start()

        await registry.stop()

        assert clock.pending == 0
        assert registry.failure is None


class TestStatusRead:
    @pytest.mark.asyncio
    async def test_update_takes_a_status_reads_text(self, registry, clock):
        await registry.start()
        await clock.advance(5.0)

        snapshot = registry.update(json.dumps({"result": ONE_LIGHT}))

        assert snapshot is registry.snapshot()
        assert snapshot is not None
        assert snapshot.refreshed_at == DEFAULT_START + timedelta(seconds=5)
        assert [entity.names for entity in snapshot.entities] == [("Attic Lamp",)]

    @pytest.mark.asyncio
    async def test_unreadable_status_text_keeps_the_last_snapshot(self, registry):
        await registry.start()
        kept = registry.snapshot()

        assert registry.update("not the layout") is None
        assert registry.snapshot() is kept

    @pytest.mark.asyncio
    async def test_a_status_read_pushes_the_next_periodic_refresh_back(
        self, registry, reader, clock
    ):
        await registry.start()
        await clock.advance(300.0)
        registry.update(ONE_LIGHT)

        await clock.advance(300.0)
        assert reader.reads == 1
        await clock.advance(300.0)

        assert reader.reads == 2


class TestMiss:
    @pytest.mark.asyncio
    async def test_a_miss_refreshes(self, registry, reader, clock):
        await registry.start()
        await clock.advance(30.0)
        reader.text = ONE_LIGHT

        registry.note_miss()
        await _drain()

        assert reader.reads == 2
        assert registry.snapshot().of_domain("light")[0].names == ("Attic Lamp",)

    @pytest.mark.asyncio
    async def test_a_miss_within_thirty_seconds_of_a_read_is_dropped(self, registry, reader, clock):
        await registry.start()
        await clock.advance(29.0)

        registry.note_miss()
        await _drain()

        assert reader.reads == 1

    @pytest.mark.asyncio
    async def test_misses_refresh_at_most_once_per_thirty_seconds(self, registry, reader, clock):
        await registry.start()
        await clock.advance(30.0)

        for _ in range(5):
            registry.note_miss()
        await _drain()
        assert reader.reads == 2
        await clock.advance(29.0)
        registry.note_miss()
        await _drain()
        assert reader.reads == 2
        await clock.advance(1.0)
        registry.note_miss()
        await _drain()

        assert reader.reads == 3

    @pytest.mark.asyncio
    async def test_a_miss_before_start_reads(self, registry, reader):
        registry.note_miss()
        await _drain()

        assert reader.reads == 1
        assert registry.snapshot().entities == PARSED

    @pytest.mark.asyncio
    async def test_a_failed_miss_read_keeps_the_snapshot(self, registry, reader, clock):
        await registry.start()
        kept = registry.snapshot()
        await clock.advance(30.0)
        reader.script.append(McpTransportError("connection reset"))

        registry.note_miss()
        await _drain()

        assert reader.reads == 2
        assert registry.snapshot() is kept
