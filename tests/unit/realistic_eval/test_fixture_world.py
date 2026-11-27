"""The fixture world builds MIST's real capability host over a case's clock, home and timers."""

from __future__ import annotations

import copy
from datetime import UTC, datetime

import pytest

from backend.capabilities.alarms.capability import ALARMS_LIST, TIMERS_LIST
from backend.capabilities.contracts import InvocationContext
from backend.capabilities.lights.catalog import LightTarget, parse_live_context
from backend.capabilities.power import FixedTiers
from scripts.realistic_eval.fixture_world import (
    FixtureClock,
    FixtureWorldError,
    area_name,
    case_now,
    home_live_context,
    open_world,
    tool_surface_of,
)


def _case(synthetic_cases: list[dict], case_id: str) -> dict:
    return copy.deepcopy(next(case for case in synthetic_cases if case["case_id"] == case_id))


async def _world(case: dict, tmp_path, session_id: str = "eval-s"):
    return await open_world(
        case,
        capability_env={},
        db_path=str(tmp_path / "capabilities.db"),
        tiers=FixedTiers({}),
        session_id=session_id,
    )


def _ctx(world, tool_call_id: str = "t-1") -> InvocationContext:
    return InvocationContext(
        session_id="eval-s",
        turn_id="turn-1",
        utterance="",
        tool_call_id=tool_call_id,
        source="model",
        now=world.clock.now(),
        endpoint=world.endpoint,
    )


def test_case_now_reads_the_wall_time_in_the_case_zone(synthetic_cases):
    case = _case(synthetic_cases, "F1-g01.r1")
    case["state"]["clock"] = {"now": "2026-03-14T22:40:00", "zone": "America/Chicago"}
    assert case_now(case) == datetime(2026, 3, 15, 3, 40, tzinfo=UTC)


@pytest.mark.asyncio
async def test_fixture_clock_sleep_never_returns_on_its_own():
    import asyncio

    clock = FixtureClock(datetime(2026, 3, 1, tzinfo=UTC))
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(clock.sleep(0), timeout=0.05)


def test_home_live_context_parses_into_the_lights_catalog(synthetic_cases):
    home = _case(synthetic_cases, "F12-g01.r2")["state"]["home"]
    catalog = parse_live_context(home_live_context(home))
    names = {light.names[0] for light in catalog.lights}
    assert names == {e["name"] for e in home["entities"] if e["domain"] == "light"}
    assert catalog.resolve("living room") == LightTarget(kind="area", value="Living Room")
    assert catalog.resolve("kitchen ceiling") == LightTarget(kind="name", value="Kitchen ceiling")
    assert area_name("living_room") == "Living Room"


@pytest.mark.asyncio
async def test_lights_power_changes_the_home_and_is_recorded(synthetic_cases, tmp_path):
    world = await _world(_case(synthetic_cases, "F12-g01.r2"), tmp_path)
    try:
        lights = world.capability("lights")
        from backend.capabilities.lights.capability import PowerArgs

        outcome = await lights.invoke(
            "lights.power", PowerArgs(target="living room", on=True), _ctx(world)
        )
        assert outcome.status == "ok"
        states = {
            e["entity_id"]: e["state"]
            for e in world.lights.home["entities"]
            if e.get("area") == "living_room" and e["domain"] == "light"
        }
        assert set(states.values()) == {"on"}
        assert [(c.action, c.target, c.on) for c in world.lights.calls] == [
            ("power", "Living Room", True)
        ]
    finally:
        await world.close()


@pytest.mark.asyncio
async def test_seeded_alarm_and_timers_are_listed_by_the_capabilities(synthetic_cases, tmp_path):
    case = _case(synthetic_cases, "F1-g01.r1")
    state = case["state"]
    state["timers"] = [
        {
            "timer_id": "timer-rice",
            "label": "rice",
            "duration_s": 1080,
            "remaining_s": 600,
            "state": "running",
        },
        {
            "timer_id": "timer-tea",
            "label": "tea",
            "duration_s": 240,
            "remaining_s": 95,
            "state": "running",
        },
    ]
    assert state["alarms"]
    world = await _world(case, tmp_path)
    try:
        alarms = await world.capability("alarms").invoke(
            ALARMS_LIST, _list_args("alarms"), _ctx(world, "t-a")
        )
        timers = await world.capability("timers").invoke(
            TIMERS_LIST, _list_args("timers"), _ctx(world, "t-t")
        )
        assert alarms.status == "ok" and timers.status == "ok"
        assert len(alarms.data["alarms"]) == len(state["alarms"])
        remaining = sorted(t["remaining_s"] for t in timers.data["timers"])
        assert remaining == sorted(t["remaining_s"] for t in state["timers"])
    finally:
        await world.close()


def _list_args(capability: str):
    from backend.capabilities.alarms.capability import AlarmListArgs, NoArgs

    return AlarmListArgs() if capability == "alarms" else NoArgs()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "item", "state"),
    [
        ("alarms", {"alarm_id": "a-1", "time": "07:00", "repeat": "none"}, "ringing"),
        ("timers", {"timer_id": "t-1", "duration_s": 60, "remaining_s": 30}, "paused"),
    ],
)
async def test_unsupported_seed_states_raise(synthetic_cases, tmp_path, field, item, state):
    case = _case(synthetic_cases, "F1-g01.r1")
    case["state"][field] = [{**item, "state": state}]
    with pytest.raises(FixtureWorldError, match="cannot seed"):
        await _world(case, tmp_path)


@pytest.mark.asyncio
async def test_music_is_refused(synthetic_cases, tmp_path):
    case = _case(synthetic_cases, "F1-g01.r1")
    case["state"]["capabilities"]["enabled"].append("music")
    with pytest.raises(FixtureWorldError, match="music"):
        await _world(case, tmp_path)


@pytest.mark.asyncio
async def test_tool_surface_matches_the_factory_host(synthetic_cases, tmp_path, monkeypatch):
    """The world's capabilities are the factory's, tool for tool and schema for schema."""
    from backend.capabilities.power import FixedPower
    from backend.capabilities.replies import NoAddress
    from backend.capabilities.secrets import SecretRegistry
    from backend.chat.context_budget import ApproximateTokenCounter
    from backend.factories import build_capability_host
    from scripts.realistic_eval.fixture_world import capability_config
    from tests.unit.capabilities.mcp.fake_home_assistant import FakeHomeAssistant

    case = _case(synthetic_cases, "F12-g01.r2")
    monkeypatch.setenv("MIST_EVAL_ISOLATION", "0")
    monkeypatch.delenv("MIST_ALLOWED_ORIGINS", raising=False)
    fake = FakeHomeAssistant()
    fake.live_context = home_live_context(case["state"]["home"])
    clock = FixtureClock(case_now(case))
    config = capability_config(case, {}, str(tmp_path / "factory.db"))

    class _Secrets:
        def get(self, name):
            from backend.capabilities.secrets import Secret

            return Secret("fixture-token") if name == "MIST_HA_TOKEN" else None

    build = build_capability_host(
        config,
        event_sink=_Sink(),
        secret_source=_Secrets(),
        secret_registry=SecretRegistry(),
        clock=clock,
        embedder=None,
        token_counter=ApproximateTokenCounter(),
        transport_factory=lambda url, token: fake.transport(),
        power=FixedPower(),
        tiers=FixedTiers({}),
        register=NoAddress(),
        desktop_present=lambda: True,
    )
    assert build.host is not None, build.disabled_reason
    world = await _world(case, tmp_path)
    try:
        factory_surface = tool_surface_of(build.capabilities)
        world_surface = tool_surface_of(world.capabilities)
        for row in (*factory_surface, *world_surface):
            row.pop("refined_schema")
        assert world_surface == factory_surface
        assert [c.name for c in world.capabilities] == [c.name for c in build.capabilities]
        # The router decides alike: same capabilities, reasons and drops per utterance.
        for utterance in (
            "dim the kitchen lights",
            "set a timer for ten minutes for the rice",
            "wake me up at seven tomorrow",
            "what time is it",
            "tell me about the lake trip",
        ):
            ours = world.host.plan_turn("parity", utterance, [])
            theirs = build.host.plan_turn("parity", utterance, [])
            assert ours.route == theirs.route, utterance
            assert ours.offered == theirs.offered, utterance
    finally:
        await world.close()
        await build.host.stop()


class _Sink:
    def emit(self, payload):
        pass
