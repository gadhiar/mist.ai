"""The capture CLI freezes one canonical `rec-capture/1` file per case and prints counts only."""

from __future__ import annotations

import json

import pytest

from scripts.realistic_eval import capture
from scripts.realistic_eval.schema import REC_CAPTURE, canonical_json, validate
from tests.unit.realistic_eval.test_render import LIFE_FACTS, RENDER_COMMIT, write_inputs

CASE_IDS = ("F10-g01.r2", "F1-g01.r1", "F3-g01.r2")


def _write_cases(path, cases):
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    return path


def _args(cases_path, out, inputs, *extra):
    return [
        "--cases",
        str(cases_path),
        "--out",
        str(out),
        "--inputs",
        str(inputs),
        "--render-commit",
        RENDER_COMMIT,
        "--embedder",
        "fake",
        *extra,
    ]


@pytest.fixture
def chosen(synthetic_cases):
    return [case for case in synthetic_cases if case["case_id"] in CASE_IDS]


def test_captures_every_case_as_canonical_json(chosen, tmp_path, fixtures_dir, capsys):
    inputs = write_inputs(tmp_path / "inputs", fixtures_dir)
    cases_path = _write_cases(tmp_path / "cases.jsonl", chosen)
    out = tmp_path / "captures"

    assert capture.main(_args(cases_path, out, inputs)) == 0

    printed = capsys.readouterr().out
    assert "captured 3" in printed and "failed 0" in printed
    for case in chosen:
        assert case["turn"] not in printed
        text = (out / f"{case['case_id']}.json").read_text(encoding="utf-8")
        record = json.loads(text)
        assert text == canonical_json(record)
        assert validate(REC_CAPTURE, record) == []
        assert record["render"]["commit"] == RENDER_COMMIT


def test_every_synthetic_case_captures(synthetic_cases, tmp_path, fixtures_dir, capsys):
    inputs = write_inputs(tmp_path / "inputs", fixtures_dir)
    cases_path = _write_cases(tmp_path / "cases.jsonl", synthetic_cases)
    out = tmp_path / "captures"
    assert capture.main(_args(cases_path, out, inputs)) == 0, capsys.readouterr().err
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.iterdir())]
    assert len(records) == len(synthetic_cases)
    for record in records:
        fast = record["stages"]["fast_path"]
        assert fast is None or (isinstance(fast, str) and fast)
        assert record["requests"] or fast is not None


def test_context_profile_flag_overrides_the_case(chosen, tmp_path, fixtures_dir):
    inputs = write_inputs(tmp_path / "inputs", fixtures_dir)
    cases_path = _write_cases(tmp_path / "cases.jsonl", chosen[:1])
    out = tmp_path / "captures"
    assert capture.main(_args(cases_path, out, inputs, "--context-profile", "clean")) == 0
    record = json.loads((out / f"{chosen[0]['case_id']}.json").read_text(encoding="utf-8"))
    assert record["context_profile"] == "clean"
    assert "MIST.md" not in record["fixtures"]["vault_files"]


@pytest.mark.parametrize("problem", ["not json", "invalid record"])
def test_bad_case_file_exits_2(chosen, tmp_path, fixtures_dir, capsys, problem):
    inputs = write_inputs(tmp_path / "inputs", fixtures_dir)
    cases_path = tmp_path / "cases.jsonl"
    if problem == "not json":
        cases_path.write_text("{not json\n", encoding="utf-8")
    else:
        broken = dict(chosen[0])
        del broken["turn"]
        _write_cases(cases_path, [broken])
    out = tmp_path / "captures"
    assert capture.main(_args(cases_path, out, inputs)) == 2
    assert not out.exists() or not any(out.iterdir())
    assert chosen[0]["turn"] not in capsys.readouterr().out


def test_failed_cases_exit_5_with_counts(chosen, tmp_path, fixtures_dir, capsys):
    # The birthday case names a fact the sheet no longer holds, so that case alone fails.
    facts = [fact for fact in LIFE_FACTS if fact["fact_id"] != "event.sister-birthday"]
    inputs = write_inputs(tmp_path / "inputs", fixtures_dir, facts=facts)
    cases_path = _write_cases(tmp_path / "cases.jsonl", chosen)
    out = tmp_path / "captures"

    assert capture.main(_args(cases_path, out, inputs)) == 5

    printed = capsys.readouterr().out
    assert "captured 2" in printed and "failed 1" in printed
    assert not (out / "F10-g01.r2.json").exists()
    assert (out / "F1-g01.r1.json").exists()
