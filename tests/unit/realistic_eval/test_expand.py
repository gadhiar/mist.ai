"""Tests for `expand`: each `rec-group/1` into its two `rec-case/1` records (T11)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from scripts.realistic_eval import expand, export_tools, splits
from scripts.realistic_eval.schema import REC_CASE, SET_DIAGNOSTIC, validate
from tests.unit.realistic_eval.conftest import SYNTHETIC_GROUPS

SEED = 11


def _groups() -> list[dict]:
    lines = SYNTHETIC_GROUPS.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@pytest.fixture(scope="module")
def inventory() -> dict:
    return copy.deepcopy(_groups()[0]["situation"]["state"]["home"])


@pytest.fixture(scope="module")
def tools_path(tmp_path_factory, inventory) -> Path:
    path = tmp_path_factory.mktemp("tools") / "tools.json"
    path.write_text(json.dumps(export_tools.build_export(inventory)), encoding="utf-8")
    return path


@pytest.fixture
def home_path(tmp_path, inventory) -> Path:
    path = tmp_path / "home-state.json"
    path.write_text(json.dumps(inventory), encoding="utf-8")
    return path


def _write_groups(tmp_path: Path, groups: list[dict]) -> Path:
    path = tmp_path / "groups.jsonl"
    path.write_text("".join(json.dumps(g) + "\n" for g in groups), encoding="utf-8")
    return path


def _run(tmp_path, groups_path, home_path, tools_path, *extra: str) -> int:
    return expand.main(
        [
            "--groups", str(groups_path),
            "--home", str(home_path),
            "--tools", str(tools_path),
            "--out", str(tmp_path / "out"),
            "--seed", str(SEED),
            *extra,
        ]
    )  # fmt: skip


def _cases(tmp_path: Path) -> list[dict]:
    text = (tmp_path / "out" / "cases.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_every_group_expands_into_two_valid_cases(tmp_path, home_path, tools_path, capsys):
    groups = _groups()
    code = _run(
        tmp_path, _write_groups(tmp_path, groups), home_path, tools_path,
        "--partial", "--persona-version", "persona-v1",
    )  # fmt: skip
    assert code == 0, capsys.readouterr().err

    cases = _cases(tmp_path)
    assert len(cases) == 2 * len(groups)
    assert [c["case_id"] for c in cases[:2]] == ["F1-g01.r1", "F1-g01.r2"]
    for case in cases:
        assert validate(REC_CASE, case) == [], case["case_id"]
        assert case["schema"] == REC_CASE
        assert case["set"] == SET_DIAGNOSTIC and case["trainable"] is False
        assert case["provenance"]["persona_version"] == "persona-v1"
        assert case["provenance"]["render_commit"] is None
        assert case["provenance"]["author"]["calls"] == "code"
        assert case["provenance"]["author"]["turn"] == "synthetic"
        assert isinstance(case["subset"], bool)

    by_id = {c["case_id"]: c for c in cases}
    group_by_id = {g["group_id"]: g for g in groups}
    for case in cases:
        group = group_by_id[case["group_id"]]
        index = int(case["case_id"].rsplit(".r", 1)[1]) - 1
        rendering = group["renderings"][index]
        assert case["turn"] == rendering["turn"]
        assert case["register"] == rendering["register"]
        assert case["shape"] == rendering["shape"]
        assert case["state"]["history"] == rendering["history"]
        assert case["tags"] == group["tags"]
        assert case["family"] == group["family"]

    # The rendering's state_override is merged over the group's state.
    assert by_id["F1-g01.r1"]["state"]["device"]["kind"] == "room_endpoint"
    assert by_id["F1-g01.r2"]["state"]["device"] == {
        "id": "desktop-office",
        "area": "office",
        "kind": "desktop",
    }
    # Gold calls are computed by code from the intent and slots.
    assert by_id["F1-g01.r2"]["gold"]["calls"] == [
        {"name": "lights.power", "arguments": {"target": "Kitchen", "on": False}}
    ]
    assert [c["name"] for c in by_id["F10-g01.r1"]["gold"]["calls"]] == [
        "query_vault",
        "query_knowledge_graph",
    ]
    assert by_id["F8-g01.r1"]["gold"]["calls"] == []

    printed = capsys.readouterr().out
    assert "28 cases" in printed and "14 groups" in printed
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["groups"] == 14 and summary["cases"] == 28 and summary["refused"] == {}


def test_splits_and_subset_come_from_the_stratified_assignment(tmp_path, home_path, tools_path):
    groups = _groups()
    assert _run(tmp_path, _write_groups(tmp_path, groups), home_path, tools_path, "--partial") == 0

    expected = {a.group_id: a for a in splits.assign(groups, SEED, strict=False)}
    for case in _cases(tmp_path):
        assert case["split"] == expected[case["group_id"]].split
        assert case["subset"] == expected[case["group_id"]].subset
    first, second = _cases(tmp_path)[0::2], _cases(tmp_path)[1::2]
    assert [c["split"] for c in first] == [c["split"] for c in second]


def test_expansion_is_byte_stable(tmp_path, home_path, tools_path):
    groups_path = _write_groups(tmp_path, _groups())
    assert _run(tmp_path, groups_path, home_path, tools_path, "--partial") == 0
    first = (tmp_path / "out" / "cases.jsonl").read_bytes()
    assert _run(tmp_path, groups_path, home_path, tools_path, "--partial") == 0
    assert (tmp_path / "out" / "cases.jsonl").read_bytes() == first


def test_a_partial_group_home_is_laid_over_the_inventory(
    tmp_path, home_path, tools_path, inventory
):
    groups = _groups()
    kitchen = copy.deepcopy(inventory["entities"][0])
    assert kitchen["entity_id"] == "light.kitchen_ceiling"
    kitchen["state"] = "off"
    kitchen.pop("attributes", None)
    groups[0]["situation"]["state"]["home"] = {"areas": ["kitchen"], "entities": [kitchen]}
    groups[0].pop("situation_sha256", None)
    assert _run(tmp_path, _write_groups(tmp_path, groups), home_path, tools_path, "--partial") == 0

    case_home = _cases(tmp_path)[0]["state"]["home"]
    assert case_home["areas"] == inventory["areas"]
    assert [e["entity_id"] for e in case_home["entities"]] == [
        e["entity_id"] for e in inventory["entities"]
    ]
    assert case_home["entities"][0] == kitchen


def _refused(tmp_path, capsys, home_path, tools_path, groups: list[dict]) -> str:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    (out / "cases.jsonl").write_text("stale\n", encoding="utf-8")
    code = _run(tmp_path, _write_groups(tmp_path, groups), home_path, tools_path, "--partial")
    assert code == 2
    assert not (out / "cases.jsonl").exists()
    return capsys.readouterr().err


def test_a_group_whose_rendering_breaks_the_schema_is_refused(
    tmp_path, capsys, home_path, tools_path
):
    groups = _groups()
    groups[0]["renderings"][0]["turn"] = "Turn off the kitchen light, please!"
    err = _refused(tmp_path, capsys, home_path, tools_path, groups)

    assert "F1-g01: renderings[0].turn:" in err
    assert "please" not in err
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["refused"] == {"group_invalid": 1}


def test_a_group_whose_slot_the_schema_cannot_express_is_refused(
    tmp_path, capsys, home_path, tools_path
):
    groups = _groups()
    groups[0]["gold"]["slots"]["target"] = "greenhouse"
    err = _refused(tmp_path, capsys, home_path, tools_path, groups)

    assert "F1-g01: renderings[0]: gold.slots.target:" in err
    assert "greenhouse" not in err
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["refused"] == {"gold_refused": 1}


def test_a_group_naming_a_device_outside_the_inventory_is_refused(
    tmp_path, capsys, home_path, tools_path
):
    groups = _groups()
    entities = groups[1]["situation"]["state"]["home"]["entities"]
    entities[0]["name"] = "Invented lamp"
    err = _refused(tmp_path, capsys, home_path, tools_path, groups)
    assert (
        "F2-g01: renderings[0]: state.home.entities[0].name: differs from the home inventory" in err
    )
    assert "Invented" not in err


def test_strict_split_counts_are_enforced_without_partial(tmp_path, capsys, home_path, tools_path):
    code = expand.main(
        [
            "--groups", str(_write_groups(tmp_path, _groups())),
            "--home", str(home_path),
            "--tools", str(tools_path),
            "--out", str(tmp_path / "out"),
            "--seed", "1",
        ]
    )  # fmt: skip
    assert code == 2
    assert "D4 needs 25" in capsys.readouterr().err


@pytest.mark.parametrize("which", ["home", "tools", "groups"])
def test_unreadable_inputs_exit_2(tmp_path, capsys, home_path, tools_path, which):
    bad = tmp_path / "bad.json"
    bad.write_text("{ nope", encoding="utf-8")
    paths = {"groups": _write_groups(tmp_path, _groups()), "home": home_path, "tools": tools_path}
    paths[which] = bad
    code = _run(tmp_path, paths["groups"], paths["home"], paths["tools"], "--partial")
    assert code == 2
    assert "bad.json" in capsys.readouterr().err
