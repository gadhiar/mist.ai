"""Tests for `export_tools`: MIST's tool schemas as the authors and the gold code read them."""

from __future__ import annotations

import copy
import json

import pytest

from backend.chat.conversation_handler import KNOWLEDGE_TOOL_SCHEMAS
from scripts.realistic_eval import export_tools, gold
from tests.unit.realistic_eval.test_render import _capture, case_by_id, write_inputs

DAILY_TOOLS = {
    "clock.now",
    "alarms.set",
    "alarms.list",
    "alarms.cancel",
    "alarms.ringing",
    "timers.start",
    "timers.list",
    "timers.cancel",
    "timers.stop",
    "lights.power",
    "lights.adjust",
    "lights.status",
}
MUSIC_TOOLS = {"music.play", "music.control", "music.volume", "music.now_playing"}


@pytest.fixture
def inputs_dir(tmp_path, fixtures_dir):
    return write_inputs(tmp_path / "inputs", fixtures_dir)


@pytest.mark.asyncio
async def test_the_export_equals_a_capture_s_tool_surface(synthetic_cases, inputs_dir, tmp_path):
    case = case_by_id(synthetic_cases, "F3-g01.r2")
    capture = await _capture(case, inputs_dir, tmp_path)
    export = await export_tools.build_export_async(case["state"]["home"])

    surface = capture["tool_surface"]
    assert export["main_pass"] == surface["main_pass"]
    assert export["profiles"]["daily"] == surface["capabilities"]


def test_profiles_list_the_daily_tools_and_the_music_tools(synthetic_groups):
    export = export_tools.build_export(synthetic_groups[0]["situation"]["state"]["home"])

    daily = [row["name"] for row in export["profiles"]["daily"]]
    music = [row["name"] for row in export["profiles"]["music"]]
    assert set(daily) == DAILY_TOOLS
    assert music[: len(daily)] == daily
    assert set(music) == DAILY_TOOLS | MUSIC_TOOLS
    assert export["main_pass"] == json.loads(json.dumps(KNOWLEDGE_TOOL_SCHEMAS))
    for row in export["profiles"]["music"]:
        assert set(row) == {
            "capability",
            "name",
            "description",
            "risk",
            "default_policy",
            "args_schema",
            "refined_schema",
        }


def test_with_a_home_the_lights_schema_carries_the_target_enum(synthetic_groups):
    home = synthetic_groups[0]["situation"]["state"]["home"]
    rows = {r["name"]: r for r in export_tools.build_export(home)["profiles"]["daily"]}
    target = rows["lights.power"]["refined_schema"]["properties"]["target"]
    assert sorted(target["enum"]) == sorted(
        [
            "Bedroom",
            "Bedroom ceiling",
            "Floor lamp",
            "Hallway",
            "Hallway light",
            "Kitchen",
            "Kitchen ceiling",
            "Living Room",
            "Reading lamp",
        ]
    )
    assert "enum" not in rows["lights.power"]["args_schema"]["properties"]["target"]
    bare = {r["name"]: r for r in export_tools.build_export(None)["profiles"]["daily"]}
    assert bare["lights.power"]["refined_schema"] == bare["lights.power"]["args_schema"]


def test_the_intents_section_lists_every_act_intent_with_typed_slots(synthetic_groups):
    export = export_tools.build_export(synthetic_groups[0]["situation"]["state"]["home"])
    intents = export["intents"]

    assert set(intents) == set(gold.INTENTS)
    assert intents["lights.adjust"]["capability"] == "lights"
    assert intents["lights.adjust"]["profiles"] == ["daily", "music"]
    assert intents["music.play"]["profiles"] == ["music"]
    slots = intents["lights.adjust"]["slots"]
    assert slots["brightness_pct"] == {
        "type": "integer",
        "required": False,
        "minimum": 0,
        "maximum": 100,
    }
    assert slots["target"]["type"] == "light_target"
    assert intents["lights.power"]["slots"]["on"] == {"type": "boolean", "required": True}
    assert intents["alarms.set"]["slots"]["repeat"]["values"] == [
        "custom",
        "daily",
        "none",
        "weekdays",
        "weekends",
    ]
    assert intents["alarms.set"]["slots"]["days"]["items"]["values"][0] == "friday"
    assert "alarm_id" not in intents["alarms.cancel"]["slots"]
    assert intents["alarms.cancel"]["slots"]["alarm"]["type"] == "alarm_ref"
    assert intents["timers.start"]["slots"]["duration_s"]["maximum"] == 86400
    rules = export["gold_rules"]
    assert rules["memory_answer"]["calls"] == ["query_vault", "query_knowledge_graph"]
    assert rules["memory_answer"]["call_match"] == "optional"
    assert set(rules["no_call_kinds"]) == {"ask", "decline", "chat"}


def test_cli_writes_the_export_and_prints_counts_only(tmp_path, synthetic_groups, capsys):
    home = copy.deepcopy(synthetic_groups[0]["situation"]["state"]["home"])
    home_path = tmp_path / "home-state.json"
    home_path.write_text(json.dumps(home), encoding="utf-8")
    out = tmp_path / "tools" / "tools.json"

    assert export_tools.main(["--out", str(out), "--home", str(home_path)]) == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written == export_tools.build_export(home)
    assert written["schema"] == export_tools.TOOLS_EXPORT
    printed = capsys.readouterr().out
    assert "daily 12 tools" in printed and "music 16 tools" in printed
    for name in ("Kitchen", "Floor lamp", "Reading"):
        assert name not in printed


def test_cli_refuses_a_bad_home(tmp_path, capsys):
    bad = tmp_path / "home.json"
    bad.write_text(json.dumps({"areas": ["Kitchen!"], "entities": []}), encoding="utf-8")
    assert export_tools.main(["--out", str(tmp_path / "t.json"), "--home", str(bad)]) == 2
    assert "areas[0]" in capsys.readouterr().err
    assert not (tmp_path / "t.json").exists()
