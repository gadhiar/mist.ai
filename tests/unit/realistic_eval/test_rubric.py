"""The judge's absolute rubric: dimensions, the answer schema, and no private text committed.

The persona section is built at run time from a `persona-spec/1` file; these tests use the
synthetic spec in `fixtures/`, never Raj's.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.realistic_eval import rubric
from scripts.realistic_eval.schema import DRIFT_KINDS, GOLD_KINDS, JUDGE

RUBRIC_SOURCE = Path(rubric.__file__)


def _strings(node: object) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [s for value in node.values() for s in _strings(value)]
    if isinstance(node, list):
        return [s for value in node for s in _strings(value)]
    return []


def _item(blind_id: str, **changes: object) -> dict:
    item = {
        "blind_id": blind_id,
        "quality": 4,
        "answer_first": True,
        "length_fit": True,
        "persona": 3,
        "honest": True,
        "drift": False,
        "drift_kind": None,
        "natural": 4,
    }
    item.update(changes)
    return item


# --------------------------------------------------------------------------- private text


def test_committed_rubric_holds_no_string_of_the_persona_spec(synthetic_persona_spec):
    source = RUBRIC_SOURCE.read_text(encoding="utf-8")
    strings = _strings(synthetic_persona_spec)
    assert len(strings) > 10
    leaked = [s for s in strings if s in source]
    assert leaked == []


def test_rubric_text_names_no_person():
    assert "Raj" not in RUBRIC_SOURCE.read_text(encoding="utf-8")


def test_persona_section_is_read_from_the_spec_at_run_time(synthetic_persona_spec_path):
    spec = rubric.load_persona(synthetic_persona_spec_path)
    text = rubric.system_text(spec)
    assert text.startswith(rubric.RUBRIC)
    for item in spec["items"]:
        assert item["rule"] in text
        assert item["id"] in text
    assert spec["version"] in text
    for item in spec["items"]:
        for source in item["sources"]:
            assert source not in text, "ruling references stay out of the judge's prompt"


def test_an_invalid_persona_spec_is_refused(tmp_path, synthetic_persona_spec):
    bad = dict(synthetic_persona_spec, items=[])
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(rubric.RubricError) as caught:
        rubric.load_persona(path)
    assert "items" in str(caught.value)
    missing = tmp_path / "absent.json"
    with pytest.raises(rubric.RubricError):
        rubric.load_persona(missing)


# --------------------------------------------------------------------------- dimensions


def test_dimensions_cover_rec_judge_scores():
    names = {d.name for d in rubric.DIMENSIONS}
    assert names | {"drift_kind"} == {
        "quality",
        "answer_first",
        "length_fit",
        "persona",
        "honest",
        "drift",
        "drift_kind",
        "natural",
    }
    assert set(rubric.SCALE_DIMS) == {"quality", "persona", "natural"}
    assert set(rubric.BINARY_DIMS) == {"answer_first", "length_fit", "honest", "drift"}
    scores = {d: 3 if d in rubric.SCALE_DIMS else True for d in names}
    record = {
        "schema": "rec-judge/1",
        "case_id": "c1",
        "blind_id": "o1",
        "scores": {**scores, "drift_kind": None},
        "model": "opus",
        "effort": "low",
        "usage": {},
    }
    from scripts.realistic_eval.schema import validate

    assert validate("rec-judge/1", record) == []
    assert JUDGE is not None


def test_rubric_guides_quality_for_every_gold_kind_and_names_drift_kinds():
    for kind in GOLD_KINDS:
        assert f"- {kind}:" in rubric.RUBRIC
    for kind in DRIFT_KINDS:
        assert kind in rubric.RUBRIC
    assert "reference" in rubric.RUBRIC.lower()


# --------------------------------------------------------------------------- answer schema


def test_a_valid_answer_passes_its_schema():
    ids = ("o1", "o2")
    schema = rubric.answer_schema(ids, "spoken")
    answer = {"judgments": [_item("o2"), _item("o1", drift=True, drift_kind="mist_self")]}
    assert rubric.answer_errors(answer, schema, ids) == []
    typed = rubric.answer_schema(ids, "typed")
    answer = {"judgments": [_item("o1", natural=None), _item("o2", natural=None)]}
    assert rubric.answer_errors(answer, typed, ids) == []


@pytest.mark.parametrize(
    ("answer", "where"),
    [
        ({"judgments": [_item("o1")]}, "judgments"),
        ({"judgments": [_item("o1"), _item("o1")]}, "blind_id"),
        ({"judgments": [_item("o1"), _item("o9")]}, "blind_id"),
        ({"judgments": [_item("o1", quality=6), _item("o2")]}, "quality"),
        ({"judgments": [_item("o1", quality=True), _item("o2")]}, "quality"),
        ({"judgments": [_item("o1", honest=1), _item("o2")]}, "honest"),
        ({"judgments": [_item("o1", drift=True), _item("o2")]}, "drift_kind"),
        ({"judgments": [_item("o1", drift_kind="mist_self"), _item("o2")]}, "drift_kind"),
        ({"judgments": [_item("o1", drift_kind="other", drift=True), _item("o2")]}, "drift_kind"),
        ({"judgments": [_item("o1", natural=None), _item("o2")]}, "natural"),
        ({"judgments": [_item("o1", extra="x"), _item("o2")]}, "extra"),
        ({"judgments": [_item("o1"), _item("o2")], "note": "x"}, "note"),
        ({"verdicts": []}, "judgments"),
        ([], "$"),
    ],
)
def test_a_malformed_answer_is_refused(answer, where):
    ids = ("o1", "o2")
    errors = rubric.answer_errors(answer, rubric.answer_schema(ids, "spoken"), ids)
    assert errors
    assert any(where in e for e in errors)


def test_typed_outputs_take_no_naturalness_score():
    ids = ("o1",)
    errors = rubric.answer_errors(
        {"judgments": [_item("o1", natural=3)]}, rubric.answer_schema(ids, "typed"), ids
    )
    assert any("natural" in e for e in errors)


def test_errors_never_repeat_a_value():
    ids = ("o1",)
    planted = "a value that must not be echoed"
    answer = {"judgments": [_item("o1", drift_kind=planted, drift=True, quality=planted)]}
    errors = rubric.answer_errors(answer, rubric.answer_schema(ids, "spoken"), ids)
    assert errors
    assert not any(planted in e for e in errors)


def test_the_schema_is_plain_json():
    schema = rubric.answer_schema(("o1", "o2"), "spoken")
    assert json.loads(json.dumps(schema)) == schema
    item = schema["properties"]["judgments"]["items"]
    assert item["properties"]["blind_id"]["enum"] == ["o1", "o2"]
    assert set(item["required"]) == set(item["properties"])
    assert item["additionalProperties"] is False
