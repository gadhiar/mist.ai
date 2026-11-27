"""`life import`: the step that turns the user's reviewed fact sheet into approved facts.

A fact reaches the eval only when the user marked it keep or fix; a sheet with any fact left
unmarked, or marked with anything else, is refused whole, so no fact slips through unreviewed.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from scripts.realistic_eval import life, schema

SECRET = "zq-private-value"


def _staged(fact_id: str, mark: str | None, **extra: object) -> dict:
    record = {
        "fact_id": fact_id,
        "kind": "person",
        "subject": "user",
        "predicate": "has_friend",
        "value": SECRET,
        "source_ref": "synthetic/people.md",
        **extra,
    }
    if mark is not None:
        record["review"] = mark
    return record


def _write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_keep_and_fix_are_imported_and_drop_is_not():
    sheet = [
        _staged("person.a", "keep"),
        _staged("person.b", "drop"),
        _staged("person.c", "fix", value="Corrected value"),
    ]

    result = life.import_sheet(sheet, approved_on=date(2026, 3, 30))

    assert [f["fact_id"] for f in result.facts] == ["person.a", "person.c"]
    assert (result.kept, result.fixed, result.dropped) == (1, 1, 1)
    assert result.facts[1]["value"] == "Corrected value"


def test_imported_facts_carry_the_approval_and_no_review():
    result = life.import_sheet([_staged("person.a", "keep")], approved_on=date(2026, 3, 30))

    fact = result.facts[0]
    assert fact["approved_on"] == "2026-03-30"
    assert fact["approved_by"] == "raj"
    assert "review" not in fact
    assert schema.validate(schema.REC_LIFE, fact) == []


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(_staged("person.b", None), id="unmarked"),
        pytest.param(_staged("person.b", "maybe"), id="unknown-mark"),
        pytest.param(_staged("person.b", "KEEP"), id="mark-case"),
    ],
)
def test_a_sheet_with_an_unmarked_or_unknown_mark_is_refused(bad):
    with pytest.raises(life.LifeSheetError) as raised:
        life.import_sheet([_staged("person.a", "keep"), bad], approved_on=date(2026, 3, 30))

    message = str(raised.value)
    assert "person.b" in message
    assert SECRET not in message


def test_an_already_approved_fact_is_refused():
    approved = _staged("person.a", None, approved_by="raj", approved_on="2026-01-01")

    with pytest.raises(life.LifeSheetError, match="person.a"):
        life.import_sheet([approved], approved_on=date(2026, 3, 30))


def test_duplicate_fact_ids_are_refused():
    with pytest.raises(life.LifeSheetError, match="duplicate"):
        life.import_sheet(
            [_staged("person.a", "keep"), _staged("person.a", "fix")], approved_on=date(2026, 3, 30)
        )


def test_an_invalid_fact_is_refused_by_field():
    with pytest.raises(life.LifeSheetError, match="person.a: kind:"):
        life.import_sheet(
            [_staged("person.a", "keep", kind="rumour")], approved_on=date(2026, 3, 30)
        )


# --------------------------------------------------------------------------- CLI


def test_cli_imports_with_a_fixed_date(tmp_path, capsys):
    staged = _write(
        tmp_path / "sheet.jsonl", [_staged("person.a", "keep"), _staged("person.b", "drop")]
    )
    out = tmp_path / "facts" / "life-facts.jsonl"

    code = life.main(["import", str(staged), "--out", str(out), "--date", "2026-03-30"])

    facts = schema.read_jsonl(out)
    printed = capsys.readouterr().out
    assert code == 0
    assert [f["approved_on"] for f in facts] == ["2026-03-30"]
    assert "kept 1" in printed and "dropped 1" in printed
    assert SECRET not in printed


def test_cli_refused_sheet_exits_2_and_writes_nothing(tmp_path, capsys):
    staged = _write(tmp_path / "sheet.jsonl", [_staged("person.a", None)])
    out = tmp_path / "life-facts.jsonl"

    code = life.main(["import", str(staged), "--out", str(out), "--date", "2026-03-30"])

    assert code == 2
    assert not out.exists()
    assert SECRET not in capsys.readouterr().err


def test_cli_bad_date_exits_2(tmp_path):
    staged = _write(tmp_path / "sheet.jsonl", [_staged("person.a", "keep")])

    with pytest.raises(SystemExit) as raised:
        life.main(["import", str(staged), "--out", str(tmp_path / "o.jsonl"), "--date", "30/03"])

    assert raised.value.code == 2


def test_cli_unreadable_sheet_exits_2(tmp_path):
    staged = tmp_path / "sheet.jsonl"
    staged.write_text("{oops\n", encoding="utf-8")

    assert life.main(["import", str(staged), "--out", str(tmp_path / "o.jsonl")]) == 2


def test_cli_defaults_to_today(tmp_path):
    staged = _write(tmp_path / "sheet.jsonl", [_staged("person.a", "keep")])
    out = tmp_path / "o.jsonl"

    assert life.main(["import", str(staged), "--out", str(out)]) == 0
    assert date.fromisoformat(schema.read_jsonl(out)[0]["approved_on"]) <= date.today()
