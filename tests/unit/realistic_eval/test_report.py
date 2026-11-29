"""The counts-only attribution report (T10): every section renders, and no fixture text leaks."""

from __future__ import annotations

import json

import pytest

from scripts.realistic_eval import report
from scripts.realistic_eval.attribute import LABELS
from tests.unit.realistic_eval.test_attribute import _random_world, _run, fixture_strings


@pytest.fixture
def doc(synthetic_cases) -> dict:
    w = _random_world(synthetic_cases, seed=11)
    for case in w.cases:
        w.runs.append(
            _run(case["case_id"], "A-Sonnet", "C0", content=f"reply to {case['turn']}", cost=0.01)
        )
        w.runs.append(_run(case["case_id"], "A-31B", "C5", total_ms=5000.0))
    return w.run(probe={"probes": {"isolation_on": {"booleans": {"date_present": True}}}}).doc


SECTIONS = (
    "# Realistic eval: attribution",
    "## Population",
    "## Headline",
    "## Attribution",
    "## Row 7",
    "## Audit",
    "## Net flips",
    "## Pass rates",
    "## Families",
    "## Claude fidelity",
    "## Latency",
    "## Usage",
    "## A-31B gate",
    "## Gaps",
)


def test_every_section_renders(doc):
    text = report.render(doc)
    positions = [text.index(heading) for heading in SECTIONS]
    assert positions == sorted(positions)
    for row in ("eval", "contract", "code: stage", "model: unstable", "code: context"):
        assert row in text
    assert "CLI-inclusive" in text
    assert "not representative" in text


def test_label_counts_match_the_document(doc):
    text = report.render(doc)
    single = doc["attribution"]["single"]["overall"]
    multi = doc["attribution"]["multi"]["overall"]
    for key in LABELS:
        label = next(r["label"] for r in doc["rows"] if r["key"] == key)
        assert f"| {label} | {single[key]} | {multi[key]} |" in text


def test_the_report_is_ascii_and_holds_no_fixture_string(doc, synthetic_cases):
    text = report.render(doc)
    assert text.isascii()
    strings = fixture_strings(synthetic_cases, [])
    assert len(strings) > 50
    assert sorted(s for s in strings if s in text) == []


def test_the_31b_gate_renders_its_evaluated_cases(doc):
    doc["gate_31b"]["evaluated_cases"] = 4321
    assert "| evaluated test cases | 4321 |" in report.render(doc)


def test_missing_values_render_as_a_dash(doc):
    doc["headline"]["greedy"]["rate"] = None
    doc["headline"]["greedy"]["ci"] = None
    text = report.render(doc)
    assert "None" not in text


def test_cli_writes_the_markdown(tmp_path, doc, capsys):
    source = tmp_path / "attr.json"
    source.write_text(json.dumps(doc), encoding="utf-8")
    out = tmp_path / "report.md"
    code = report.main(["--attr", str(source), "--out", str(out)])
    assert code == (report.EXIT_PARTIAL if doc["gaps"] else report.EXIT_OK)
    assert out.read_text(encoding="utf-8") == report.render(doc)
    assert "report:" in capsys.readouterr().out


def test_cli_exits_0_without_gaps(tmp_path, doc):
    doc["gaps"] = {}
    source = tmp_path / "attr.json"
    source.write_text(json.dumps(doc), encoding="utf-8")
    assert report.main(["--attr", str(source), "--out", str(tmp_path / "r.md")]) == 0


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        json.dumps([1, 2]),
        json.dumps({"schema": "rec-attr/1", "families": {}, "overall": []}),
        json.dumps({"schema": "rec-grade/1", "families": {}, "overall": {}}),
        json.dumps({"schema": "rec-attr/1", "families": {"F99": {}}, "overall": {}}),
    ],
)
def test_cli_exits_2_on_a_bad_document_and_writes_nothing(tmp_path, content):
    source = tmp_path / "attr.json"
    source.write_text(content, encoding="utf-8")
    out = tmp_path / "report.md"
    assert report.main(["--attr", str(source), "--out", str(out)]) == report.EXIT_BAD_INPUT
    assert not out.exists()


def test_cli_exits_2_on_a_valid_document_missing_a_section(tmp_path, doc):
    del doc["flips"]
    source = tmp_path / "attr.json"
    source.write_text(json.dumps(doc), encoding="utf-8")
    out = tmp_path / "report.md"
    assert report.main(["--attr", str(source), "--out", str(out)]) == report.EXIT_BAD_INPUT
    assert not out.exists()


def test_cli_exits_2_on_a_missing_file(tmp_path):
    out = tmp_path / "report.md"
    code = report.main(["--attr", str(tmp_path / "nope.json"), "--out", str(out)])
    assert code == report.EXIT_BAD_INPUT
