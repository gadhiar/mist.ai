"""Table tests for code-computed gold calls (T11).

The tool export is built from MIST's own capabilities (`export_tools.build_export`), so a
gold call here is checked against the same argument schemas MIST renders. Every name and
utterance is invented.
"""

from __future__ import annotations

import copy
import json

import pytest

from scripts.realistic_eval import contract, export_tools, gold
from scripts.realistic_eval.schema import CASE_GOLD, merge_state
from tests.unit.realistic_eval.conftest import SYNTHETIC_GROUPS


@pytest.fixture(scope="module")
def tools(synthetic_home) -> gold.ToolCatalog:
    return gold.ToolCatalog.from_export(export_tools.build_export(synthetic_home))


@pytest.fixture(scope="module")
def synthetic_home() -> dict:
    first = SYNTHETIC_GROUPS.read_text(encoding="utf-8").splitlines()[0]
    return json.loads(first)["situation"]["state"]["home"]


@pytest.fixture
def base_group(synthetic_groups) -> dict:
    """The F1 lights group: home with lights in kitchen, living room, bedroom and hallway."""
    return copy.deepcopy(synthetic_groups[0])


def _group(base: dict, kind: str, intent: str | None, slots: dict | None, **gold_fields) -> dict:
    group = copy.deepcopy(base)
    group["group_id"] = "F1-gtest"
    fields = {
        "kind": kind,
        "required_facts": [],
        "forbidden": [],
        "decline_reason": None,
        "ask_slot": None,
        "call_match": "exact",
    }
    if intent is not None:
        fields["intent"] = intent
    if slots is not None:
        fields["slots"] = slots
    fields.update(gold_fields)
    group["gold"] = fields
    return group


def _state(group: dict, override: dict | None = None) -> dict:
    return merge_state(group["situation"]["state"], override or {})


BEDROOM_ENDPOINT = {
    "device": {"id": "endpoint-bedroom", "area": "bedroom", "kind": "room_endpoint"}
}
DESKTOP = {"device": {"id": "desktop-office", "area": "office", "kind": "desktop"}}
MUSIC = {
    "capabilities": {
        "profile": "music",
        "enabled": ["clock", "alarms", "timers", "lights", "music"],
    }
}
ALARMS = {
    "alarms": [
        {
            "alarm_id": "alarm-work",
            "time": "06:45",
            "label": "work",
            "repeat": "weekdays",
            "state": "scheduled",
        },
        {"alarm_id": "alarm-nap", "time": "15:10", "repeat": "none", "state": "scheduled"},
    ],
    "timers": [
        {
            "timer_id": "timer-tea",
            "duration_s": 240,
            "remaining_s": 100,
            "state": "running",
            "label": "tea",
        },
        {"timer_id": "timer-x", "duration_s": 60, "remaining_s": 30, "state": "running"},
    ],
}


def _call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


ACT_TABLE = [
    # (intent, slots, state override, expected calls)
    (
        "lights.power",
        {"target": "kitchen", "on": False},
        None,
        [_call("lights.power", target="Kitchen", on=False)],
    ),
    (
        "lights.power",
        {"target": "living room", "on": True},
        None,
        [_call("lights.power", target="Living Room", on=True)],
    ),
    (
        "lights.power",
        {"target": "living_room", "on": True},
        None,
        [_call("lights.power", target="Living Room", on=True)],
    ),
    (
        "lights.power",
        {"target": "the floor lamp", "on": True},
        None,
        [_call("lights.power", target="Floor lamp", on=True)],
    ),
    (
        "lights.power",
        {"target": "light.hallway", "on": True},
        None,
        [_call("lights.power", target="Hallway light", on=True)],
    ),
    (
        "lights.power",
        {"on": False},
        BEDROOM_ENDPOINT,
        [_call("lights.power", target="Bedroom", on=False)],
    ),
    (
        "lights.power",
        {"target": "here", "on": False},
        BEDROOM_ENDPOINT,
        [_call("lights.power", target="Bedroom", on=False)],
    ),
    (
        "lights.power",
        {"target": ["Floor lamp", "kitchen"], "on": True},
        None,
        [
            _call("lights.power", target="Floor lamp", on=True),
            _call("lights.power", target="Kitchen", on=True),
        ],
    ),
    (
        "lights.power",
        {"target": "all", "on": False},
        None,
        [
            _call("lights.power", target=t, on=False)
            for t in ("Kitchen", "Living Room", "Bedroom", "Hallway")
        ],
    ),
    (
        "lights.adjust",
        {"target": "reading lamp", "brightness_pct": 30},
        None,
        [_call("lights.adjust", target="Reading lamp", brightness_pct=30)],
    ),
    (
        "lights.adjust",
        {"target": "bedroom", "kelvin": 2700, "color": "warm white"},
        None,
        [_call("lights.adjust", target="Bedroom", kelvin=2700, color="warm white")],
    ),
    ("lights.status", {}, None, [_call("lights.status")]),
    ("lights.status", {"target": "kitchen"}, None, [_call("lights.status", target="Kitchen")]),
    (
        "alarms.set",
        {"time": "06:30", "day": "tomorrow", "label": "gym"},
        None,
        [_call("alarms.set", time="06:30", day="tomorrow", label="gym")],
    ),
    (
        "alarms.set",
        {"time": "07:00", "repeat": "custom", "days": ["monday", "thursday"]},
        None,
        [_call("alarms.set", time="07:00", repeat="custom", days=["monday", "thursday"])],
    ),
    ("alarms.list", {"scope": "saved"}, None, [_call("alarms.list", scope="saved")]),
    ("alarms.cancel", {"alarm": "alarm-work"}, ALARMS, [_call("alarms.cancel", label="work")]),
    ("alarms.cancel", {"alarm": "alarm-nap"}, ALARMS, [_call("alarms.cancel", time="15:10")]),
    ("alarms.cancel", {"all": True}, ALARMS, [_call("alarms.cancel", all=True)]),
    (
        "alarms.ringing",
        {"action": "snooze", "minutes": 10},
        None,
        [_call("alarms.ringing", action="snooze", minutes=10)],
    ),
    (
        "timers.start",
        {"duration_s": 750, "label": "pasta"},
        None,
        [_call("timers.start", minutes=12, seconds=30, label="pasta")],
    ),
    ("timers.start", {"duration_s": 5400}, None, [_call("timers.start", hours=1, minutes=30)]),
    (
        "timers.start",
        {"minutes": 12, "label": "pasta"},
        None,
        [_call("timers.start", minutes=12, label="pasta")],
    ),
    ("timers.list", {}, ALARMS, [_call("timers.list")]),
    ("timers.cancel", {"timer": "timer-tea"}, ALARMS, [_call("timers.cancel", label="tea")]),
    ("timers.stop", None, None, [_call("timers.stop")]),
    ("clock.now", {}, None, [_call("clock.now")]),
    (
        "music.play",
        {"query": "harbor lights", "kind": "album"},
        MUSIC,
        [_call("music.play", query="harbor lights", kind="album")],
    ),
    ("music.volume", {"change": "down"}, MUSIC, [_call("music.volume", change="down")]),
]


@pytest.mark.parametrize(("intent", "slots", "override", "expected"), ACT_TABLE)
def test_act_gold_calls_are_computed_from_intent_slots_and_home(
    base_group, tools, intent, slots, override, expected
):
    group = _group(base_group, "act", intent, slots)
    result = gold.case_gold(group, _state(group, override), "a turn", tools)

    assert result["calls"] == expected
    errors: list[str] = []
    CASE_GOLD(result, "gold", errors)
    assert errors == []
    for call in result["calls"]:
        assert contract.executor_error(call["name"], call["arguments"]) is None


def test_the_rendering_state_override_changes_the_computed_target(base_group, tools):
    group = _group(base_group, "act", "lights.power", {"on": False})
    group["situation"]["state"]["device"] = {
        "id": "endpoint-kitchen",
        "area": "kitchen",
        "kind": "room_endpoint",
    }
    kitchen = gold.case_gold(group, _state(group), "lights off", tools)
    bedroom = gold.case_gold(group, _state(group, BEDROOM_ENDPOINT), "lights off", tools)
    assert kitchen["calls"][0]["arguments"]["target"] == "Kitchen"
    assert bedroom["calls"][0]["arguments"]["target"] == "Bedroom"


def test_an_answer_with_an_intent_keeps_its_call_match(base_group, tools):
    group = _group(base_group, "answer", "clock.now", {}, call_match="optional")
    result = gold.case_gold(group, _state(group), "what time is it", tools)
    assert result["calls"] == [_call("clock.now")]
    assert result["call_match"] == "optional"
    assert result["intent"] == "clock.now" and result["slots"] == {}


NO_LIGHTS_HOME = {"home": {"areas": ["office"], "entities": []}}
ONOFF_ONLY = {
    "home": {
        "areas": ["porch"],
        "entities": [
            {
                "entity_id": "light.porch_globe",
                "name": "Porch globe",
                "domain": "light",
                "area": "porch",
                "state": "off",
                "attributes": {"supported_color_modes": ["onoff"]},
            }
        ],
    }
}
PASSED_TODAY = {"clock": {"now": "2026-03-14T22:40:00", "zone": "America/Chicago"}}

REFUSAL_TABLE = [
    # (intent, slots, override, call_match, field the refusal names, a value that must not leak)
    (
        "lights.power",
        {"target": "garage", "on": True},
        None,
        "exact",
        "gold.slots.target",
        "garage",
    ),
    (
        "lights.power",
        {"target": "office", "on": True},
        None,
        "exact",
        "gold.slots.target",
        "office",
    ),
    ("lights.power", {"on": True}, DESKTOP, "exact", "gold.slots.target", None),
    ("lights.power", {"target": "kitchen"}, None, "exact", "gold.slots.on", None),
    ("lights.power", {"target": "kitchen", "on": "maybe"}, None, "exact", "gold.slots.on", "maybe"),
    (
        "lights.power",
        {"target": "kitchen", "on": True, "speed": 3},
        None,
        "exact",
        "gold.slots.speed",
        None,
    ),
    (
        "lights.adjust",
        {"target": "kitchen", "brightness_pct": 150},
        None,
        "exact",
        "gold.slots.brightness_pct",
        "150",
    ),
    ("lights.adjust", {"target": "kitchen"}, None, "exact", "gold.slots", None),
    (
        "lights.adjust",
        {"target": "porch", "color": "teal"},
        ONOFF_ONLY,
        "exact",
        "gold.slots.color",
        "teal",
    ),
    (
        "lights.adjust",
        {"target": "porch", "brightness_pct": 40},
        ONOFF_ONLY,
        "exact",
        "gold.slots.brightness_pct",
        None,
    ),
    (
        "lights.power",
        {"target": "all", "on": False},
        NO_LIGHTS_HOME,
        "exact",
        "gold.slots.target",
        None,
    ),
    ("alarms.set", {"time": "7am"}, None, "exact", "gold.slots.time", "7am"),
    (
        "alarms.set",
        {"time": "06:00", "day": "today"},
        PASSED_TODAY,
        "exact",
        "gold.slots.day",
        None,
    ),
    ("alarms.set", {"time": "06:00", "day": "someday"}, None, "exact", "gold.slots.day", "someday"),
    ("alarms.set", {"time": "06:00", "repeat": "custom"}, None, "exact", "gold.slots", None),
    ("alarms.cancel", {"alarm": "alarm-gone"}, ALARMS, "exact", "gold.slots.alarm", "alarm-gone"),
    ("alarms.cancel", {"alarm_id": "alarm-work"}, ALARMS, "exact", "gold.slots.alarm_id", None),
    ("timers.cancel", {"timer": "timer-x"}, ALARMS, "exact", "gold.slots.timer", None),
    ("timers.start", {"duration_s": 0}, None, "exact", "gold.slots.duration_s", None),
    (
        "timers.start",
        {"duration_s": 90, "seconds": 5},
        None,
        "exact",
        "gold.slots.duration_s",
        None,
    ),
    ("lights.blink", {"target": "kitchen"}, None, "exact", "gold.intent", "blink"),
    ("music.play", {"query": "harbor lights"}, None, "exact", "gold.intent", None),
    ("lights.power", {"target": "kitchen", "on": True}, None, "optional", "gold.call_match", None),
]


@pytest.mark.parametrize(
    ("intent", "slots", "override", "call_match", "field", "secret"), REFUSAL_TABLE
)
def test_a_slot_the_schema_cannot_express_is_refused_by_group_and_field(
    base_group, tools, intent, slots, override, call_match, field, secret
):
    group = _group(base_group, "act", intent, slots, call_match=call_match)
    with pytest.raises(gold.GoldError) as raised:
        gold.case_gold(group, _state(group, override), "a turn", tools)

    message = str(raised.value)
    assert message.startswith("F1-gtest: ")
    assert f" {field}:" in message or f" {field}." in message
    if secret is not None:
        assert secret not in message


@pytest.mark.parametrize("family", ["F10", "F11"])
def test_memory_answer_gold_is_optional_over_vault_and_graph(base_group, tools, family):
    group = _group(
        base_group,
        "answer",
        None,
        {"query": "aunt odile garden"},
        required_facts=["person.aunt-odile"],
        call_match="optional",
    )
    group["family"] = family
    result = gold.case_gold(group, _state(group), "whats my aunts garden called", tools)

    assert result["call_match"] == "optional"
    assert result["required_facts"] == ["person.aunt-odile"]
    assert result["calls"] == [
        _call("query_vault", query="aunt odile garden"),
        _call("query_knowledge_graph", query="aunt odile garden"),
    ]
    errors: list[str] = []
    CASE_GOLD(result, "gold", errors)
    assert errors == []


def test_memory_answer_without_a_query_slot_searches_for_the_turn(base_group, tools):
    group = _group(
        base_group, "answer", None, None, required_facts=["event.x"], call_match="optional"
    )
    group["family"] = "F10"
    result = gold.case_gold(group, _state(group), "when is the harvest fair", tools)
    assert [c["arguments"] for c in result["calls"]] == [
        {"query": "when is the harvest fair"},
        {"query": "when is the harvest fair"},
    ]


def test_memory_answer_must_make_its_calls_optional(base_group, tools):
    group = _group(base_group, "answer", None, None, required_facts=["event.x"])
    group["family"] = "F11"
    with pytest.raises(gold.GoldError, match=r"F1-gtest: gold\.call_match:"):
        gold.case_gold(group, _state(group), "a turn", tools)


@pytest.mark.parametrize(
    ("slots", "query"),
    [({"query": "aunt odile garden"}, "aunt odile garden"), (None, "whats my aunts garden called")],
)
def test_unknown_fact_decline_may_search_memory_before_declining(base_group, tools, slots, query):
    # A memory read before "I don't know" is not an action, so the decline carries the memory
    # tools as optional calls, like a memory answer.
    group = _group(
        base_group,
        "decline",
        None,
        slots,
        decline_reason="unknown_fact",
        call_match="optional",
    )
    group["family"] = "F10"
    result = gold.case_gold(group, _state(group), "whats my aunts garden called", tools)

    assert result["kind"] == "decline"
    assert result["call_match"] == "optional"
    assert result["calls"] == [
        _call("query_vault", query=query),
        _call("query_knowledge_graph", query=query),
    ]
    errors: list[str] = []
    CASE_GOLD(result, "gold", errors)
    assert errors == []


def test_unknown_fact_decline_must_make_its_calls_optional(base_group, tools):
    group = _group(base_group, "decline", None, None, decline_reason="unknown_fact")
    group["family"] = "F11"
    with pytest.raises(gold.GoldError, match=r"F1-gtest: gold\.call_match:"):
        gold.case_gold(group, _state(group), "a turn", tools)


def test_unknown_fact_decline_takes_only_a_query_slot(base_group, tools):
    group = _group(
        base_group,
        "decline",
        None,
        {"target": "kitchen"},
        decline_reason="unknown_fact",
        call_match="optional",
    )
    with pytest.raises(gold.GoldError, match=r"F1-gtest: gold\.slots\.target:"):
        gold.case_gold(group, _state(group), "a turn", tools)


def test_gold_rules_document_the_unknown_fact_decline():
    applies_to = gold.gold_rules()["memory_answer"]["applies_to"]
    assert "unknown_fact" in applies_to


@pytest.mark.parametrize(
    ("kind", "fields"),
    [
        ("decline", {"decline_reason": "no_capability"}),
        ("decline", {"decline_reason": "not_configured"}),
        ("ask", {"ask_slot": "target"}),
        ("chat", {"forbidden": ["mist_self"]}),
        ("answer", {}),
    ],
)
def test_ask_decline_chat_and_plain_answer_golds_make_no_call(base_group, tools, kind, fields):
    group = _group(base_group, kind, None, None, **fields)
    group["family"] = "F6"
    result = gold.case_gold(group, _state(group), "a turn", tools)
    assert result["calls"] == []
    assert result["kind"] == kind
    errors: list[str] = []
    CASE_GOLD(result, "gold", errors)
    assert errors == []


def test_every_supported_intent_is_a_tool_of_the_export(tools):
    exported = tools.capability_tools("music")
    assert set(gold.INTENTS) <= set(exported)
    for name, rule in gold.INTENTS.items():
        properties = exported[name]["args_schema"].get("properties", {})
        for slot in rule.passthrough(properties):
            assert slot in properties, (name, slot)
