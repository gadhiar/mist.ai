"""Tests for the capability host's tool-call port: the surface, ownership and `call`.

The chat turn reads `tool_surface()` once per turn, sends a call to `call` when `owner` names a
key for it, and groups calls by that key. These tests build the host with no router and no
decoder, as the tool-call path needs neither.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from dataclasses import dataclass
from datetime import timedelta

import pytest
import pytest_asyncio
from pydantic import BaseModel, ConfigDict, Field

from backend.capabilities.action_log import ActionLog, ActionLogEntry
from backend.capabilities.catalog import (
    DISCOVERY_HEADER,
    FIND_TOOLS,
    USE_TOOL,
    meta_tool_schemas,
    schema_tokens,
)
from backend.capabilities.contracts import DecisionResult, ToolCallResult, ToolOutcome
from backend.capabilities.db import CapabilitiesDb
from backend.capabilities.decoder import ActionDecoder
from backend.capabilities.host import CapabilityHost, HostSettings
from backend.capabilities.policy import PolicyTable
from backend.capabilities.proposals import CONFIRM_TOOL, CONFIRMATION, ConfirmationCapability
from backend.capabilities.router import RouterConfig, ToolRouter
from backend.capabilities.schema import to_function_schema
from backend.capabilities.secrets import Secret, SecretRegistry
from backend.chat.context_budget import ApproximateTokenCounter
from backend.errors import CapabilityRegistrationError
from backend.llm.models import ToolCall
from tests.unit.capabilities.fakes import (
    DEFAULT_START,
    EmptyArgs,
    FakeCapability,
    FakeClock,
    RecordingEventSink,
    ScriptedDecode,
    make_tool_spec,
)

SESSION = "s1"
COUNTER = ApproximateTokenCounter()


class TargetArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str | None = Field(default=None, description="The light or area to change.")


class LevelArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    brightness: int = Field(ge=0, le=100, description="Brightness from 0 to 100.")


# Long descriptions, so a budget past the catalog's total can still hold the meta-tools, the
# index and one lights tool, and residency has to choose between the two.
POWER = make_tool_spec(
    "lights.power",
    TargetArgs,
    description="Turn lights on or off. " * 80,
    risk="physical",
    default_policy="confirm",
    summarize=lambda args: "turn off the bedroom lights",
)
ADJUST = make_tool_spec(
    "lights.adjust",
    LevelArgs,
    description="Change how bright the lights are. " * 55,
    summarize=lambda args: "dim the lights",
)
PLAY = make_tool_spec("music.play", EmptyArgs, summarize=lambda args: "play jazz")
TIMER = make_tool_spec("timers.start", EmptyArgs, summarize=lambda args: "start a timer")


def _lights() -> FakeCapability:
    return FakeCapability("lights", tools=(POWER, ADJUST))


def _music() -> FakeCapability:
    return FakeCapability("music", tools=(PLAY,))


@dataclass
class Rig:
    host: CapabilityHost
    caps: dict[str, FakeCapability]
    sink: RecordingEventSink
    clock: FakeClock
    db: CapabilitiesDb
    log: ActionLog


_RIGS: list[Rig] = []


@pytest_asyncio.fixture(autouse=True)
async def _stop_hosts():
    """Stop every host a test built, so no proposal timer or watcher outlives its loop."""
    yield
    while _RIGS:
        await _RIGS.pop().host.stop()


def _rig(
    *capabilities: FakeCapability,
    budget: int | None = None,
    db: CapabilitiesDb | None = None,
    **extra: object,
) -> Rig:
    specs = [spec for capability in capabilities for spec in capability.tools()]
    sink = RecordingEventSink()
    clock = FakeClock()
    database = db if db is not None else CapabilitiesDb(":memory:")
    log = ActionLog(database)
    settings = HostSettings() if budget is None else HostSettings(resident_token_budget=budget)
    host = CapabilityHost(
        list(capabilities),
        counter=COUNTER,
        policy=PolicyTable.from_specs(specs, None),
        secrets=extra.pop("secrets", SecretRegistry()),  # type: ignore[arg-type]
        action_log=log,
        event_sink=sink,
        clock=clock,
        settings=settings,
        **extra,  # type: ignore[arg-type]
    )
    rig = Rig(host, {c.name: c for c in capabilities}, sink, clock, database, log)
    _RIGS.append(rig)
    return rig


def _routed_lights() -> tuple[FakeCapability, ToolRouter]:
    """A lights capability with short tools, which the router's per-capability budget admits."""
    lights = FakeCapability(
        "lights",
        tools=(make_tool_spec("lights.power", TargetArgs, default_policy="confirm"),),
        keywords=("lights",),
    )
    config = RouterConfig(token_budget=1200, reserved_tokens=100)
    return lights, ToolRouter([lights], config, COUNTER, None)


def _call(name: str, call_id: str = "call-1", **arguments: object) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=dict(arguments))


def _names(schemas) -> list[str]:
    return [schema["function"]["name"] for schema in schemas]


def _one_tool_budget(capability: FakeCapability) -> int:
    """A budget under the capability's tools that holds the meta-tools, its index and one tool.

    Residency then admits exactly one of its tools, so a test can see which.
    """
    meta_tokens = sum(schema_tokens(schema, COUNTER) for schema in meta_tool_schemas())
    # `confirmation.decide` is pinned, so it claims its tokens before anything else.
    (confirm,) = ConfirmationCapability(_StoreStub(), FakeClock()).tools()
    pinned = schema_tokens(to_function_schema(confirm), COUNTER)
    index = DISCOVERY_HEADER + "\n" + f"- {capability.name}: {capability.description}"
    costs = [schema_tokens(to_function_schema(spec), COUNTER) for spec in capability.tools()]
    budget = pinned + meta_tokens + COUNTER.count(index) + max(costs)
    assert budget < sum(costs), "the tools must cost more than the budget"
    return budget


async def _rows(db: CapabilitiesDb) -> list[tuple[object, ...]]:
    return await db.run(
        lambda conn: conn.execute(
            "SELECT tool_call_id, tool, capability, source, status FROM action_log ORDER BY id"
        ).fetchall()
    )


def _content(result: ToolCallResult) -> dict[str, object]:
    return json.loads(result.content)


# -- The old path, optional ----------------------------------------------------------------------


class TestWithoutRouterOrDecoder:
    def test_router_and_decoder_default_to_none(self):
        parameters = inspect.signature(CapabilityHost.__init__).parameters

        assert parameters["router"].default is None
        assert parameters["decoder"].default is None

    def test_plan_turn_with_none_attached_routes_nothing(self):
        rig = _rig(_lights())

        plan = rig.host.plan_turn(SESSION, "turn off the lights", [])

        assert plan.route.capabilities == ()
        assert plan.offered == frozenset()
        assert plan.decode is None

    def test_plan_turn_with_a_router_and_no_decoder_builds_no_decode(self):
        lights, router = _routed_lights()
        rig = _rig(lights, router=router)

        plan = rig.host.plan_turn(SESSION, "turn off the lights", [])

        assert plan.decode is None
        assert plan.offered == frozenset()

    @pytest.mark.asyncio
    async def test_run_actions_with_none_attached_runs_nothing(self):
        rig = _rig(_lights())
        decode = ScriptedDecode()
        plan = rig.host.plan_turn(SESSION, "turn off the lights", [])

        result = await rig.host.run_actions(SESSION, "turn-1", "turn off the lights", plan, decode)

        assert result.records == ()
        assert result.also_reply is True
        assert decode.requests == []
        assert rig.caps["lights"].invocations == []

    def test_record_turn_with_no_router_is_a_no_op(self):
        rig = _rig(_lights())

        rig.host.record_turn(SESSION, ["lights"])

        assert rig.host.plan_turn(SESSION, "and again", []).route.capabilities == ()

    def test_a_host_with_both_still_routes_as_before(self):
        lights, router = _routed_lights()
        rig = _rig(lights, router=router, decoder=ActionDecoder())

        plan = rig.host.plan_turn(SESSION, "turn off the lights", [])

        assert plan.route.capabilities == ("lights",)
        assert plan.decode is not None


# -- The tool surface ----------------------------------------------------------------------------


class TestToolSurface:
    def test_every_tool_is_resident_in_registration_order_under_the_default(self):
        rig = _rig(_lights(), _music())

        surface = rig.host.tool_surface()

        assert _names(surface.schemas) == [
            "lights.power",
            "lights.adjust",
            "music.play",
            CONFIRM_TOOL,
        ]
        assert surface.index is None

    def test_the_same_surface_object_is_served_while_nothing_changes(self):
        rig = _rig(_lights())

        assert rig.host.tool_surface() is rig.host.tool_surface()

    def test_the_resident_budget_comes_from_the_settings(self):
        lights = _lights()
        rig = _rig(lights, budget=_one_tool_budget(lights))

        surface = rig.host.tool_surface()

        assert surface.index is not None
        assert _names(surface.schemas)[-3:] == [CONFIRM_TOOL, FIND_TOOLS, USE_TOOL]
        assert len(_names(surface.schemas)) == 4

    def test_the_default_resident_budget_is_3359(self):
        assert HostSettings().resident_token_budget == 3359

    @pytest.mark.asyncio
    async def test_residency_follows_the_action_logs_30_day_counts(self):
        lights = _lights()
        db = CapabilitiesDb(":memory:")
        log = ActionLog(db)
        old = DEFAULT_START - timedelta(days=31)
        recent = DEFAULT_START - timedelta(days=1)
        for index in range(5):
            await log.record(_entry(index, "lights.power", old))
        for index in range(5, 7):
            await log.record(_entry(index, "lights.adjust", recent))
        rig = _rig(lights, budget=_one_tool_budget(lights), db=db)

        await rig.host.start()
        await rig.host.wait_started()
        surface = rig.host.tool_surface()

        # Five calls older than 30 days count for nothing; two recent ones win.
        assert _names(surface.schemas) == ["lights.adjust", CONFIRM_TOOL, FIND_TOOLS, USE_TOOL]

    @pytest.mark.asyncio
    async def test_start_awaits_nothing_while_the_counts_are_read(self):
        rig = _rig(_lights())

        start = asyncio.create_task(rig.host.start())
        await asyncio.sleep(0)

        assert start.done()
        await rig.host.wait_started()

    @pytest.mark.asyncio
    async def test_an_unreadable_action_log_never_fails_start(self, tmp_path):
        blocker = tmp_path / "not-a-directory"
        blocker.write_text("a regular file", encoding="utf-8")
        lights = _lights()
        rig = _rig(lights, db=CapabilitiesDb(str(blocker / "capabilities.db")))

        await rig.host.start()
        await rig.host.wait_started()

        assert _names(rig.host.tool_surface().schemas) == [
            "lights.power",
            "lights.adjust",
            CONFIRM_TOOL,
        ]


def _entry(index: int, tool: str, at) -> ActionLogEntry:
    return ActionLogEntry(
        at=at,
        session_id=SESSION,
        turn_id="t0",
        tool_call_id=f"seed-{index}",
        tool=tool,
        capability=tool.partition(".")[0],
        source="model",
        status="ok",
        args_summary="",
        summary="done",
        reason=None,
        proposal_id=None,
        duration_ms=1,
    )


# -- owns and owner ------------------------------------------------------------------------------


class TestOwns:
    def test_every_registered_tool_resident_or_not_and_the_meta_tools(self):
        lights = _lights()
        rig = _rig(lights, _music(), budget=_one_tool_budget(lights))
        resident = set(_names(rig.host.tool_surface().schemas))

        assert {"lights.power", "lights.adjust", "music.play"} - resident
        for name in ("lights.power", "lights.adjust", "music.play", FIND_TOOLS, USE_TOOL):
            assert rig.host.owns(name), name

    @pytest.mark.parametrize("name", ["lights.explode", "query_knowledge_graph", "lights", ""])
    def test_a_name_no_capability_registered_is_not_owned(self, name):
        rig = _rig(_lights())

        assert rig.host.owns(name) is False


class TestOwner:
    def test_a_registered_tool_resolves_to_its_owning_capability_not_its_prefix(self):
        alarms = FakeCapability("alarms", tools=(make_tool_spec("alarms.set"), TIMER))
        rig = _rig(alarms, _lights())

        assert rig.host.owner(_call("timers.start"), SESSION) == "alarms"
        assert rig.host.owner(_call("lights.adjust", brightness=3), SESSION) == "lights"

    def test_use_tool_resolves_to_the_owner_of_its_tool_argument(self):
        alarms = FakeCapability("alarms", tools=(TIMER,))
        rig = _rig(alarms, _lights())

        call = _call(USE_TOOL, tool="timers.start", arguments={})

        assert rig.host.owner(call, SESSION) == "alarms"

    @pytest.mark.parametrize(
        "arguments",
        [
            {"tool": "lights.explode", "arguments": {}},
            {"tool": 7, "arguments": {}},
            {"arguments": {}},
            {"tool": USE_TOOL, "arguments": {}},
        ],
    )
    def test_use_tool_that_resolves_to_no_capability_gets_the_read_only_key(self, arguments):
        rig = _rig(_lights())

        assert rig.host.owner(_call(USE_TOOL, **arguments), SESSION) == FIND_TOOLS

    def test_find_tools_gets_its_own_read_only_key(self):
        rig = _rig(_lights())

        assert rig.host.owner(_call(FIND_TOOLS, query="lights"), SESSION) == FIND_TOOLS

    def test_a_name_owns_rejects_has_no_owner(self):
        rig = _rig(_lights())

        assert rig.host.owner(_call("query_knowledge_graph", query="x"), SESSION) is None


# -- call ----------------------------------------------------------------------------------------


class TestCall:
    @pytest.mark.asyncio
    async def test_runs_through_invoke_with_source_model_the_endpoint_and_the_call_index(self):
        rig = _rig(_lights(), endpoint_of=lambda session: "kitchen-pi")

        result = await rig.host.call(
            SESSION,
            "turn-1",
            "dim the lights",
            _call("lights.adjust", "c7", brightness=30),
            call_index=2,
        )

        ((tool, args, ctx),) = rig.caps["lights"].invocations
        assert tool == "lights.adjust"
        assert args == LevelArgs(brightness=30)
        assert (ctx.source, ctx.endpoint, ctx.call_index) == ("model", "kitchen-pi", 2)
        assert (ctx.session_id, ctx.turn_id, ctx.utterance, ctx.tool_call_id) == (
            SESSION,
            "turn-1",
            "dim the lights",
            "c7",
        )
        assert isinstance(result, ToolCallResult)
        (record,) = result.records
        assert isinstance(result.records, tuple)
        assert record.tool == "lights.adjust"
        assert record.source == "model"
        assert result.content == record.outcome.to_llm_json()
        assert _content(result) == {"status": "ok", "summary": "lights.adjust done."}

    @pytest.mark.asyncio
    async def test_a_session_with_no_endpoint_gets_the_turn_endpoint(self):
        rig = _rig(_lights())

        await rig.host.call(
            SESSION, "turn-1", "dim", _call("lights.adjust", brightness=30), call_index=0
        )

        assert rig.caps["lights"].invocations[0][2].endpoint == "desktop"

    @pytest.mark.asyncio
    async def test_writes_one_action_log_row_with_source_model(self):
        rig = _rig(_lights())

        await rig.host.call(
            SESSION, "turn-1", "dim", _call("lights.adjust", "c1", brightness=30), call_index=0
        )

        assert await _rows(rig.db) == [("c1", "lights.adjust", "lights", "model", "ok")]

    @pytest.mark.asyncio
    async def test_returns_the_sessions_drained_events(self):
        rig = _rig(_lights())

        result = await rig.host.call(
            SESSION, "turn-1", "lights off", _call("lights.power", target="bedroom"), call_index=0
        )

        assert _content(result)["status"] == "pending_confirmation"
        assert [event["type"] for event in result.events] == ["action_proposed"]
        assert isinstance(result.events, tuple)
        assert rig.host.drain_events(SESSION) == []

    @pytest.mark.asyncio
    async def test_a_registered_tool_off_the_surface_runs_when_called_by_name(self):
        lights = _lights()
        rig = _rig(lights, budget=_one_tool_budget(lights))
        resident = set(_names(rig.host.tool_surface().schemas))
        (off,) = {"lights.power", "lights.adjust"} - resident
        arguments = {"brightness": 40} if off == "lights.adjust" else {"target": "desk"}

        result = await rig.host.call(SESSION, "turn-1", "x", _call(off, **arguments), call_index=0)

        (record,) = result.records
        assert record.tool == off
        assert record.outcome.status in ("ok", "pending_confirmation")

    @pytest.mark.asyncio
    async def test_an_unknown_name_is_invalid_args(self):
        rig = _rig(_lights())

        result = await rig.host.call(SESSION, "turn-1", "x", _call("lights.explode"), call_index=0)

        content = _content(result)
        assert content["status"] == "invalid_args"
        assert content["summary"] == "There is no action called lights.explode."

    @pytest.mark.asyncio
    async def test_received_at_starts_the_turn_ms_of_the_log_row(self):
        rig = _rig(_lights())

        await rig.host.call(
            SESSION,
            "turn-1",
            "dim",
            _call("lights.adjust", brightness=30),
            call_index=0,
            received_at=time.monotonic() - 5.0,
        )

        (turn_ms,) = await rig.db.run(
            lambda conn: conn.execute("SELECT turn_ms FROM action_log").fetchone()
        )
        assert turn_ms >= 5000

    @pytest.mark.asyncio
    async def test_calls_of_two_owners_run_concurrently(self):
        rig = _rig(_lights(), _music())
        gate = asyncio.Event()
        rig.caps["lights"].invoke_gate = gate

        dim = _call("lights.adjust", brightness=5)
        held = asyncio.create_task(rig.host.call(SESSION, "turn-1", "x", dim, call_index=0))
        await asyncio.sleep(0)
        played = await asyncio.wait_for(
            rig.host.call(SESSION, "turn-1", "x", _call("music.play", "c2"), call_index=1), 2.0
        )
        gate.set()
        await held

        assert _content(played)["status"] == "ok"
        assert held.result().records[0].outcome.status == "ok"


class TestFindTools:
    @pytest.mark.asyncio
    async def test_returns_the_matching_schemas_and_no_record(self):
        lights = _lights()
        rig = _rig(lights, budget=_one_tool_budget(lights))
        resident = set(_names(rig.host.tool_surface().schemas))
        (off,) = {"lights.power", "lights.adjust"} - resident

        find = _call(FIND_TOOLS, query=off)
        result = await rig.host.call(SESSION, "turn-1", "x", find, call_index=0)

        content = _content(result)
        assert content["status"] == "ok"
        assert _names(content["data"]["tools"])[0] == off
        assert result.records == ()
        assert await _rows(rig.db) == []
        assert lights.invocations == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("arguments", [{}, {"query": 3}])
    async def test_a_missing_query_is_invalid_args_and_no_record(self, arguments):
        rig = _rig(_lights())

        result = await rig.host.call(
            SESSION, "turn-1", "x", _call(FIND_TOOLS, **arguments), call_index=0
        )

        assert _content(result)["status"] == "invalid_args"
        assert result.records == ()


class TestUseTool:
    @pytest.mark.asyncio
    async def test_runs_the_named_tool_through_the_same_pipeline(self):
        rig = _rig(_lights())

        result = await rig.host.call(
            SESSION,
            "turn-1",
            "dim",
            _call(USE_TOOL, "c9", tool="lights.adjust", arguments={"brightness": 20}),
            call_index=3,
        )

        ((tool, args, ctx),) = rig.caps["lights"].invocations
        assert (tool, args) == ("lights.adjust", LevelArgs(brightness=20))
        assert (ctx.source, ctx.call_index, ctx.tool_call_id) == ("model", 3, "c9")
        (record,) = result.records
        assert (record.tool, record.capability, record.tool_call_id) == (
            "lights.adjust",
            "lights",
            "c9",
        )
        assert result.content == record.outcome.to_llm_json()

    @pytest.mark.asyncio
    async def test_runs_a_tool_off_the_surface(self):
        lights = _lights()
        rig = _rig(lights, budget=_one_tool_budget(lights))
        resident = set(_names(rig.host.tool_surface().schemas))
        (off,) = {"lights.power", "lights.adjust"} - resident
        arguments = {"brightness": 40} if off == "lights.adjust" else {"target": "desk"}

        result = await rig.host.call(
            SESSION, "turn-1", "x", _call(USE_TOOL, tool=off, arguments=arguments), call_index=0
        )

        (record,) = result.records
        assert record.tool == off

    @pytest.mark.asyncio
    async def test_refused_arguments_carry_the_tools_parameters(self):
        lights = _lights()

        def refine(tool: str, schema: dict[str, object]) -> dict[str, object]:
            if tool == "lights.adjust":
                properties = dict(schema["properties"])  # type: ignore[arg-type]
                properties["brightness"] = {
                    **properties["brightness"],  # type: ignore[dict-item]
                    "description": "Brightness from 0 to 100; the desk lamp is at 40.",
                }
                return {**schema, "properties": properties}
            return schema

        lights.refine_fn = refine
        rig = _rig(lights)

        result = await rig.host.call(
            SESSION,
            "turn-1",
            "x",
            _call(USE_TOOL, tool="lights.adjust", arguments={"brightness": 400}),
            call_index=0,
        )

        content = _content(result)
        assert content["status"] == "invalid_args"
        expected = to_function_schema(ADJUST, lights.refine_schema)["function"]["parameters"]
        assert content["data"] == {"parameters": expected}
        assert lights.invocations == []

    @pytest.mark.asyncio
    async def test_a_direct_call_with_refused_arguments_carries_no_parameters(self):
        rig = _rig(_lights())

        result = await rig.host.call(
            SESSION, "turn-1", "x", _call("lights.adjust", brightness=400), call_index=0
        )

        content = _content(result)
        assert content["status"] == "invalid_args"
        assert "data" not in content

    @pytest.mark.asyncio
    async def test_an_unknown_name_is_invalid_args(self):
        rig = _rig(_lights())

        result = await rig.host.call(
            SESSION,
            "turn-1",
            "x",
            _call(USE_TOOL, tool="lights.explode", arguments={}),
            call_index=0,
        )

        content = _content(result)
        assert content["status"] == "invalid_args"
        assert content["summary"] == "There is no action called lights.explode."

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "arguments",
        [
            {"tool": "lights.adjust", "arguments": "brightness 20"},
            {"tool": 5, "arguments": {}},
            {"arguments": {}},
        ],
    )
    async def test_malformed_use_tool_arguments_run_nothing(self, arguments):
        rig = _rig(_lights())

        result = await rig.host.call(
            SESSION, "turn-1", "x", _call(USE_TOOL, **arguments), call_index=0
        )

        assert _content(result)["status"] == "invalid_args"
        assert rig.caps["lights"].invocations == []


# -- confirmation.decide -------------------------------------------------------------------------


async def _propose_power(rig: Rig, call_id: str = "p1") -> str:
    """Hold a lights.power call for confirmation; return its proposal id."""
    power = _call("lights.power", call_id, target="bedroom")
    result = await rig.host.call(SESSION, "turn-1", "lights off", power, call_index=0)
    proposal_id = _content(result)["proposal_id"]
    assert isinstance(proposal_id, str)
    return proposal_id


def _decide(approve: object, call_id: str = "d1") -> ToolCall:
    return _call(CONFIRM_TOOL, call_id, approve=approve)


class TestConfirmationCapability:
    def test_its_one_tool_is_pinned_and_described_as_specified(self):
        capability = ConfirmationCapability(_StoreStub(), FakeClock())

        (spec,) = capability.tools()

        assert capability.name == CONFIRMATION
        assert spec.name == CONFIRM_TOOL == "confirmation.decide"
        assert spec.pinned is True
        assert spec.description == (
            "Record the user's yes or no to the question MIST is waiting on, which ACTIVE NOW "
            "shows. Only when ACTIVE NOW shows a waiting question."
        )
        parameters = to_function_schema(spec)["function"]["parameters"]
        assert parameters["required"] == ["approve"]  # type: ignore[index]
        assert parameters["properties"]["approve"]["type"] == "boolean"  # type: ignore[index]

    def test_the_catalog_takes_it_as_a_capability_and_lookup_finds_its_owner(self):
        rig = _rig(_lights())

        # The catalog is private to the host; its lookup is what `use_tool` and `find_tools`
        # rely on to name an owner.
        found = rig.host._catalog.lookup(CONFIRM_TOOL)

        assert found is not None
        assert found[0].name == CONFIRMATION
        assert found[1].name == CONFIRM_TOOL

    def test_it_is_on_the_surface_last_and_stays_there_under_a_tight_budget(self):
        lights = _lights()
        roomy = _rig(lights, _music())
        tight = _rig(_lights(), budget=_one_tool_budget(lights))

        assert _names(roomy.host.tool_surface().schemas)[-1] == CONFIRM_TOOL
        assert CONFIRM_TOOL in _names(tight.host.tool_surface().schemas)

    def test_it_is_owned_and_is_not_a_configured_capability(self):
        rig = _rig(_lights())

        assert rig.host.owns(CONFIRM_TOOL)
        assert [status.name for status in rig.host.statuses()] == ["lights"]

    def test_a_capability_cannot_offer_its_tool(self):
        impostor = FakeCapability("other", tools=(make_tool_spec(CONFIRM_TOOL, EmptyArgs),))

        with pytest.raises(CapabilityRegistrationError, match="confirmation.decide"):
            _rig(impostor)


class _StoreStub:
    def live(self, session_id: str):
        return None


class TestConfirmationDecide:
    @pytest.mark.asyncio
    async def test_approval_runs_the_waiting_calls_and_returns_their_records(self):
        rig = _rig(_lights())
        proposal_id = await _propose_power(rig)

        result = await rig.host.call(SESSION, "turn-2", "yes", _decide(True), call_index=0)

        ((tool, args, ctx),) = rig.caps["lights"].invocations
        assert (tool, args, ctx.source) == (
            "lights.power",
            TargetArgs(target="bedroom"),
            "proposal",
        )
        (record,) = result.records
        assert (record.tool, record.source, record.outcome.status) == (
            "lights.power",
            "proposal",
            "ok",
        )
        content = _content(result)
        assert content["status"] == "ok"
        assert content["data"] == {"results": [json.loads(record.outcome.to_llm_json())]}
        (resolved,) = (e for e in result.events if e["type"] == "action_resolved")
        assert (resolved["proposal_id"], resolved["decision"]) == (proposal_id, "approved")
        assert rig.host.turn_context(SESSION) is None

    @pytest.mark.asyncio
    async def test_a_failed_approved_call_is_not_reported_ok(self):
        rig = _rig(_lights())
        await _propose_power(rig)
        rig.caps["lights"].outcomes.append(
            ToolOutcome(status="unavailable", summary="Lights are unavailable.", reason="down")
        )

        result = await rig.host.call(SESSION, "turn-2", "yes", _decide(True), call_index=0)

        assert _content(result)["status"] == "unavailable"

    @pytest.mark.asyncio
    async def test_a_decline_runs_nothing_and_returns_no_record(self):
        rig = _rig(_lights())
        proposal_id = await _propose_power(rig)

        result = await rig.host.call(SESSION, "turn-2", "no", _decide(False), call_index=0)

        assert result.records == ()
        assert rig.caps["lights"].invocations == []
        assert _content(result)["status"] == "ok"
        (resolved,) = (e for e in result.events if e["type"] == "action_resolved")
        assert (resolved["proposal_id"], resolved["decision"]) == (proposal_id, "rejected")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("approve", [True, False])
    async def test_with_nothing_waiting_it_is_invalid_args(self, approve):
        rig = _rig(_lights())

        result = await rig.host.call(SESSION, "turn-1", "yes", _decide(approve), call_index=0)

        content = _content(result)
        assert content["status"] == "invalid_args"
        assert content["summary"] == "Nothing is waiting for a yes or no, so nothing was done."
        assert result.records == ()

    @pytest.mark.asyncio
    async def test_an_expired_proposal_is_not_waiting(self):
        rig = _rig(_lights())
        await _propose_power(rig)
        await rig.clock.advance(HostSettings().proposal_ttl_s + 1)

        result = await rig.host.call(SESSION, "turn-2", "yes", _decide(True), call_index=0)

        assert _content(result)["status"] == "invalid_args"
        assert rig.caps["lights"].invocations == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("approve", ["yes", None, 1])
    async def test_a_non_boolean_answer_is_invalid_and_leaves_the_question_waiting(self, approve):
        rig = _rig(_lights())
        await _propose_power(rig)

        result = await rig.host.call(SESSION, "turn-2", "yes", _decide(approve), call_index=0)

        assert _content(result)["status"] == "invalid_args"
        assert rig.caps["lights"].invocations == []
        assert rig.host.turn_context(SESSION) is not None

    @pytest.mark.asyncio
    async def test_owner_is_the_waiting_proposals_capability_else_the_read_only_key(self):
        rig = _rig(_lights(), _music())

        assert rig.host.owner(_decide(True), SESSION) == FIND_TOOLS
        await _propose_power(rig)
        assert rig.host.owner(_decide(True), SESSION) == "lights"


# -- turn_context --------------------------------------------------------------------------------


class _Ringing(FakeCapability):
    def __init__(self, name: str, lines: tuple[str, ...]) -> None:
        super().__init__(name)
        self.lines = lines
        self.asked: list[str] = []

    def turn_context(self, session_id: str) -> tuple[str, ...]:
        self.asked.append(session_id)
        return self.lines


class TestTurnContext:
    def test_none_when_every_capability_has_nothing(self):
        rig = _rig(_lights(), _music())

        assert rig.host.turn_context(SESSION) is None

    def test_the_default_hook_gives_no_lines(self):
        assert _lights().turn_context(SESSION) == ()

    def test_joins_each_capabilitys_lines_in_registration_order(self):
        first = _Ringing("alarms", ("Alarm 'wake' is ringing on desktop.",))
        second = _Ringing("timers", ("Timer 'tea' is ringing.", "Timer 'eggs' is ringing."))
        rig = _rig(first, second)

        context = rig.host.turn_context(SESSION)

        assert context == (
            "Alarm 'wake' is ringing on desktop.\nTimer 'tea' is ringing.\nTimer 'eggs' is ringing."
        )
        assert first.asked == [SESSION] and second.asked == [SESSION]

    @pytest.mark.asyncio
    async def test_the_waiting_question_comes_last(self):
        ringing = _Ringing("alarms", ("Alarm 'wake' is ringing.",))
        rig = _rig(_lights(), ringing)
        await _propose_power(rig)

        context = rig.host.turn_context(SESSION)

        assert context == (
            "Alarm 'wake' is ringing.\n"
            "MIST asked: turn off the bedroom lights. Waiting for the user's yes or no "
            "(confirmation.decide)."
        )

    @pytest.mark.asyncio
    async def test_another_sessions_question_is_not_shown(self):
        rig = _rig(_lights())
        await _propose_power(rig)

        assert rig.host.turn_context("s2") is None

    def test_lines_are_redacted(self):
        secrets = SecretRegistry()
        secrets.register(Secret("hunter2-secret"))
        rig = _rig(_Ringing("alarms", ("token hunter2-secret leaked",)), secrets=secrets)

        assert rig.host.turn_context(SESSION) == "token *** leaked"


class TestDecideResult:
    @pytest.mark.asyncio
    async def test_decide_returns_a_decision_result_with_the_handlers_four_fields(self):
        rig = _rig(_lights())
        proposal_id = await _propose_power(rig)
        rig.host.drain_events(SESSION)

        result = await rig.host.decide(SESSION, proposal_id, "approve")

        assert isinstance(result, DecisionResult)
        assert result.handled is True
        (record,) = result.records
        assert record.source == "proposal"
        assert isinstance(result.reply, str)
        assert [event["type"] for event in result.events] == ["action_resolved"]

    @pytest.mark.asyncio
    async def test_an_unknown_proposal_is_not_handled(self):
        rig = _rig(_lights())

        result = await rig.host.decide(SESSION, "p-unknown", "approve")

        assert isinstance(result, DecisionResult)
        assert (result.handled, result.records, result.events) == (False, (), ())
