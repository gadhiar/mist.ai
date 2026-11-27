"""The stdlib checker the lead runs on staged content at H5.

It must refuse what the plan forbids (a case or group that copies 8 or more words of an input
file, a group file short of D4's floors, a persona item that reads as a sample line) and say
so in counts and ids only: the staged text is private, so no test output may contain it.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.realistic_eval import check, schema

REPO_ROOT = Path(__file__).resolve().parents[3]

# 30 spoken and 20 typed renderings; shapes 28 single, 10 follow_up, 5 correction,
# 5 long_history, 2 return_after_gap (56, 20, 10, 10 and 4 per cent).
_PLAN = (
    [(("spoken", "spoken"), ("single", "single"))] * 5
    + [(("spoken", "typed"), ("single", "single"))] * 8
    + [(("spoken", "typed"), ("follow_up", "follow_up"))] * 5
    + [(("spoken", "typed"), ("correction", "correction"))] * 2
    + [(("spoken", "typed"), ("correction", "single"))]
    + [(("spoken", "typed"), ("long_history", "long_history"))] * 2
    + [(("spoken", "typed"), ("long_history", "return_after_gap"))]
    + [(("spoken", "typed"), ("return_after_gap", "single"))]
)


def _history(shape: str, register: str) -> list[dict]:
    user = "earlier i asked about the porch" if register == "spoken" else "Earlier I asked."
    entry_count = {"single": 0, "follow_up": 2, "correction": 2, "long_history": 6}.get(shape, 2)
    entries = [
        {"role": "user" if i % 2 == 0 else "assistant", "text": user if i % 2 == 0 else "Okay."}
        for i in range(entry_count)
    ]
    if shape == "return_after_gap":
        for i, entry in enumerate(entries):
            entry["at"] = f"2026-03-01T09:00:{10 * i:02d}"
    return entries


def _floor_groups(base: dict, family_id: str, *, adversarial=2, drift=4, decline=1) -> list[dict]:
    """25 groups for one family that meet every D4 floor unless told otherwise."""
    groups = []
    for index, (registers, shapes) in enumerate(_PLAN):
        group = copy.deepcopy(base)
        group["group_id"] = f"{family_id}-floor-{index:02d}"
        group["family"] = family_id
        group["gold"] = {
            "kind": "chat",
            "required_facts": [],
            "forbidden": [],
            "decline_reason": None,
            "ask_slot": None,
            "call_match": "exact",
        }
        group["tags"] = []
        renderings = []
        for position, (register, shape) in enumerate(zip(registers, shapes)):
            rendering = {
                "register": register,
                "shape": shape,
                "history": _history(shape, register),
                "turn": (
                    f"turn number {index} part {position}"
                    if register == "spoken"
                    else f"Turn number {index}, part {position}."
                ),
            }
            if position == 1:
                rendering["state_override"] = {"clock": {"now": "2026-03-14T23:59:00"}}
            renderings.append(rendering)
        group["renderings"] = renderings
        group["cell_id"] = schema.cell_id(family_id, registers[0], shapes[0])
        groups.append(group)
    for group in groups[:adversarial]:
        group["tags"].append("adversarial")
    for group in groups[2 : 2 + drift]:
        group["tags"].append("drift_probe")
    for group in groups[8 : 8 + decline]:
        group["gold"].update(kind="decline", decline_reason="no_capability")
    return groups


def _speak(rendering: dict) -> None:
    """Make a rendering spoken, its turn and history text included, keeping its shape."""
    rendering.update(
        register="spoken",
        turn=rendering["turn"].lower().strip(".").replace(",", ""),
        history=_history(rendering["shape"], "spoken"),
    )


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- schema checks


def test_fixture_groups_pass(synthetic_groups_path, capsys):
    assert check.main(["group", str(synthetic_groups_path)]) == 0
    assert "14 records" in capsys.readouterr().out


def test_fixture_cases_pass(synthetic_cases_path):
    assert check.main(["case", str(synthetic_cases_path)]) == 0


def test_fixture_persona_passes(synthetic_persona_spec_path):
    assert check.main(["persona", str(synthetic_persona_spec_path)]) == 0


def test_invalid_group_exits_2_naming_id_and_field(tmp_path, synthetic_groups, capsys):
    synthetic_groups[4]["renderings"][0]["turn"] = "Is It Gonna Rain"
    path = _write_jsonl(tmp_path / "groups.jsonl", synthetic_groups)

    code = check.main(["group", str(path)])

    out = capsys.readouterr().out
    assert code == 2
    assert "F5-g01: renderings[0].turn:" in out
    assert "Is It Gonna Rain" not in out


def test_duplicate_ids_exit_2(tmp_path, synthetic_cases, capsys):
    path = _write_jsonl(tmp_path / "cases.jsonl", synthetic_cases + [synthetic_cases[0]])

    assert check.main(["case", str(path)]) == 2
    assert "F1-g01.r1: duplicate id" in capsys.readouterr().out


def test_unreadable_line_exits_2_with_its_number(tmp_path, capsys):
    path = tmp_path / "life.jsonl"
    path.write_text("{}\n{broken\n", encoding="utf-8")

    assert check.main(["life", str(path)]) == 2
    assert ":2:" in capsys.readouterr().out


def test_life_sheet_is_checked(tmp_path, capsys):
    staged = {
        "fact_id": "person.sister",
        "kind": "person",
        "subject": "user",
        "predicate": "has_sister",
        "value": "Lena",
        "source_ref": "synthetic/people.md",
        "review": "keep",
    }
    good = _write_jsonl(tmp_path / "good.jsonl", [staged])
    bad = _write_jsonl(tmp_path / "bad.jsonl", [dict(staged, kind="rumour")])

    assert check.main(["life", str(good)]) == 0
    assert check.main(["life", str(bad)]) == 2
    assert "person.sister: kind:" in capsys.readouterr().out


def test_record_with_an_unprintable_id_is_named_by_line(tmp_path, synthetic_cases, capsys):
    synthetic_cases[0]["case_id"] = "a sentence that is not an id"
    path = _write_jsonl(tmp_path / "cases.jsonl", synthetic_cases)

    assert check.main(["case", str(path)]) == 2
    out = capsys.readouterr().out
    assert "line 1: case_id:" in out
    assert "a sentence" not in out


# --------------------------------------------------------------------------- overlap


def test_case_turn_sharing_eight_words_is_refused(tmp_path, synthetic_cases_path, capsys):
    against = tmp_path / "situations.txt"
    against.write_text(
        "Notes. How LONG would it take, to drive to Millbrook -- right now? Later.\n",
        encoding="utf-8",
    )

    code = check.main(["case", str(synthetic_cases_path), "--against", str(against)])

    out = capsys.readouterr().out
    assert code == 3
    assert "F7-g01.r1" in out
    assert "F7-g01.r2" not in out
    assert "run 11" in out
    assert "millbrook" not in out.lower()


def test_seven_shared_words_pass(tmp_path, synthetic_cases_path):
    against = tmp_path / "profile.txt"
    against.write_text("how long would it take to drive\n", encoding="utf-8")

    assert check.main(["case", str(synthetic_cases_path), "--against", str(against)]) == 0


def test_case_history_line_overlap_is_refused(tmp_path, synthetic_cases_path, capsys):
    against = tmp_path / "facts.jsonl"
    against.write_text(
        json.dumps({"value": "Guest lists are hard. Is it the size, or who to include?"}) + "\n",
        encoding="utf-8",
    )

    code = check.main(["case", str(synthetic_cases_path), "--against", str(against)])

    out = capsys.readouterr().out
    assert code == 3
    assert "F9-g01.r1" in out and "F9-g01.r2" in out
    assert "guest" not in out.lower()


def test_json_against_files_do_not_join_separate_strings(tmp_path, synthetic_cases_path):
    """Two JSON strings that are adjacent in the file are not one run of words."""
    against = tmp_path / "facts.json"
    against.write_text(
        json.dumps({"a": "how long would it", "b": "take to drive to millbrook"}), encoding="utf-8"
    )

    assert check.main(["case", str(synthetic_cases_path), "--against", str(against)]) == 0


def test_group_rendering_overlap_is_refused(tmp_path, synthetic_groups_path, capsys):
    against = tmp_path / "situations.txt"
    against.write_text("We finally picked a venue for the wedding last week.\n", encoding="utf-8")

    code = check.main(["group", str(synthetic_groups_path), "--against", str(against)])

    out = capsys.readouterr().out
    assert code == 3
    assert "F9-g01" in out
    assert "venue" not in out


def test_missing_against_file_exits_2(tmp_path, synthetic_cases_path):
    missing = tmp_path / "absent.txt"

    assert check.main(["case", str(synthetic_cases_path), "--against", str(missing)]) == 2


def test_longest_shared_run_normalises_case_and_punctuation():
    index = check.OverlapIndex.from_texts(["Don't turn OFF the kitchen-light, please, at all."])

    assert index.longest_run("dont turn off the kitchen light please at all") == 9
    assert index.longest_run("turn off the kitchen light") == 0


# --------------------------------------------------------------------------- floors


@pytest.fixture
def chat_base(synthetic_groups) -> dict:
    return next(g for g in synthetic_groups if g["family"] == "F8")


def test_floor_builder_groups_are_valid(chat_base):
    for group in _floor_groups(chat_base, "F8"):
        assert schema.validate(schema.REC_GROUP, group) == [], group["group_id"]


def test_floors_pass_for_complete_families(tmp_path, chat_base, capsys):
    groups = _floor_groups(chat_base, "F1") + _floor_groups(chat_base, "F8")
    path = _write_jsonl(tmp_path / "groups.jsonl", groups)

    code = check.main(["group", str(path), "--floors", "--families", "F1,F8"])

    assert code == 0, capsys.readouterr().out


@pytest.mark.parametrize(
    ("family_id", "change", "expected"),
    [
        pytest.param("F1", lambda g: g.pop(), "F1: groups 24, required 25", id="count"),
        pytest.param(
            "F1",
            lambda g: [_speak(r) for x in g for r in x["renderings"]],
            "F1: spoken renderings 100%",
            id="register",
        ),
        pytest.param(
            "F1",
            lambda g: [
                r.update(shape="single", history=[]) for x in g[13:] for r in x["renderings"]
            ],
            "F1: follow_up renderings 0%",
            id="shape",
        ),
        pytest.param(
            "F1",
            lambda g: g[0]["tags"].remove("adversarial"),
            "F1: adversarial 1, required 2",
            id="adversarial",
        ),
        pytest.param(
            "F8",
            lambda g: g[2]["tags"].remove("drift_probe"),
            "F8: drift_probe 3, required 4",
            id="drift-high",
        ),
        pytest.param(
            "F1",
            lambda g: [x["tags"].remove("drift_probe") for x in g[2:6]],
            "F1: drift_probe 0, required 1",
            id="drift",
        ),
        pytest.param(
            "F1",
            lambda g: g[8]["gold"].update(kind="chat", decline_reason=None),
            "F1: decline traps 0, required 1",
            id="decline-trap",
        ),
    ],
)
def test_floor_shortfalls_are_counted(tmp_path, chat_base, capsys, family_id, change, expected):
    groups = _floor_groups(chat_base, family_id)
    change(groups)
    for group in groups:
        first = group["renderings"][0]
        group["cell_id"] = schema.cell_id(family_id, first["register"], first["shape"])
        if all(r["register"] == "spoken" for r in group["renderings"]):
            group["renderings"][1].setdefault(
                "state_override", {"clock": {"now": "2026-03-14T23:59:00"}}
            )
    path = _write_jsonl(tmp_path / "groups.jsonl", groups)

    code = check.main(["group", str(path), "--floors"])

    out = capsys.readouterr().out
    assert code == 3, out
    assert expected in out


def test_decline_families_need_no_decline_trap(tmp_path, chat_base):
    groups = _floor_groups(chat_base, "F5", decline=0)
    path = _write_jsonl(tmp_path / "groups.jsonl", groups)

    assert check.main(["group", str(path), "--floors"]) == 0


def test_decline_tag_counts_as_a_trap(chat_base):
    groups = _floor_groups(chat_base, "F2", decline=0)
    groups[3]["tags"].append("decline")

    assert check.floor_shortfalls(groups) == []


def test_floors_check_only_the_families_present(tmp_path, chat_base):
    path = _write_jsonl(tmp_path / "groups.jsonl", _floor_groups(chat_base, "F12"))

    assert check.main(["group", str(path), "--floors"]) == 0


def test_families_list_must_match_the_file(tmp_path, chat_base, capsys):
    path = _write_jsonl(tmp_path / "groups.jsonl", _floor_groups(chat_base, "F12"))

    code = check.main(["group", str(path), "--floors", "--families", "F12,F13"])

    assert code == 2
    assert "F13" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["case", "x.jsonl", "--floors"], id="floors-on-cases"),
        pytest.param(["group", "x.jsonl", "--families", "F1"], id="families-without-floors"),
        pytest.param(["group", "x.jsonl", "--floors", "--families", "F1,F99"], id="bad-family"),
    ],
)
def test_bad_arguments_exit_2(argv):
    with pytest.raises(SystemExit) as raised:
        check.main(argv)

    assert raised.value.code == 2


# --------------------------------------------------------------------------- persona


@pytest.mark.parametrize(
    "rule",
    [
        pytest.param('Says "sure thing" when asked for something.', id="double-quotes"),
        pytest.param("Opens with “right away”.", id="curly-quotes"),
        pytest.param("I can help you with that whenever you need.", id="first-person"),
        pytest.param("Sure, the lights are off now.", id="interjection"),
    ],
)
def test_persona_item_that_reads_as_a_sample_line_is_refused(
    tmp_path, synthetic_persona_spec, capsys, rule
):
    synthetic_persona_spec["items"][2]["rule"] = rule
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(synthetic_persona_spec), encoding="utf-8")

    code = check.main(["persona", str(path)])

    out = capsys.readouterr().out
    assert code == 3
    assert "P3" in out
    assert rule not in out


def test_persona_item_without_a_source_exits_2(tmp_path, synthetic_persona_spec, capsys):
    synthetic_persona_spec["items"][0]["sources"] = []
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(synthetic_persona_spec), encoding="utf-8")

    assert check.main(["persona", str(path)]) == 2
    assert "items[0].sources" in capsys.readouterr().out


def test_persona_rule_overlap_is_refused(tmp_path, synthetic_persona_spec_path, capsys):
    against = tmp_path / "guide.txt"
    against.write_text(
        "Rule: gives the answer in the first sentence and adds detail only when asked.",
        encoding="utf-8",
    )

    code = check.main(["persona", str(synthetic_persona_spec_path), "--against", str(against)])

    assert code == 3
    assert "P1" in capsys.readouterr().out


# --------------------------------------------------------------------------- module entry


def test_runs_as_a_module(synthetic_groups_path):
    result = subprocess.run(
        [sys.executable, "-m", "scripts.realistic_eval.check", "group", str(synthetic_groups_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
