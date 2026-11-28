"""The usage ledger records measured cost per phase and keeps the projection inside $50 (D10)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from scripts.realistic_eval import usage

USAGE_SOURCE = Path(usage.__file__)


def _run(key: str, arm: str, cost: float | None, **extra) -> dict:
    return {
        "run_key": key,
        "arm": arm,
        "cost_usd": cost,
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_input_tokens": 700,
            "cache_creation_input_tokens": 300,
        },
        **extra,
    }


def _write_runs(path: Path, runs: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in runs), encoding="utf-8")
    return path


def test_usage_imports_only_the_standard_library():
    tree = ast.parse(USAGE_SOURCE.read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules.add(str(node.module).split(".")[0])
    assert modules <= {
        "__future__",
        "argparse",
        "collections",
        "dataclasses",
        "json",
        "pathlib",
        "sys",
    }


def test_phases_hold_d10s_invocation_counts():
    assert tuple(usage.PHASES) == (
        "h7-probes",
        "h8-claude-dev",
        "h8-judge-calibration",
        "h11-claude-test",
        "h12-judge",
    )
    invocations = sum(line.invocations for lines in usage.PHASES.values() for line in lines)
    assert abs(invocations - 2090) <= 10, "D10: about 2,090 invocations"
    sonnet = sum(
        line.invocations
        for lines in usage.PHASES.values()
        for line in lines
        if line.model == "sonnet" and line.kind == "arm"
    )
    assert sonnet == 1010 + 25


def test_record_adds_cost_and_tokens_per_model_and_kind_once_per_key():
    ledger = usage.empty_ledger()
    runs = [_run("a", "A-Sonnet", 0.02), _run("b", "A-Sonnet", 0.01), _run("c", "A-Opus", 0.05)]
    counts = usage.record_runs(ledger, "h8-claude-dev", runs, "arm")
    assert counts == {"recorded": 3, "duplicate": 0, "unpriced": 0}
    again = usage.record_runs(ledger, "h8-claude-dev", runs[:1], "arm")
    assert again == {"recorded": 0, "duplicate": 1, "unpriced": 0}
    lines = ledger["phases"]["h8-claude-dev"]["lines"]
    assert lines["sonnet/arm"]["invocations"] == 2
    assert lines["sonnet/arm"]["cost_usd"] == pytest.approx(0.03)
    assert lines["sonnet/arm"]["cache_read_input_tokens"] == 1400
    assert lines["opus/arm"]["invocations"] == 1
    assert usage.spent(ledger) == pytest.approx(0.08)


def test_a_fresh_projection_at_one_hour_writes_applies_all_five_cuts():
    projection = usage.project(usage.empty_ledger(), "h7-probes")
    assert projection.cuts == (1, 2, 3, 4, 5)
    # D10: at 1-hour writes all five apply and the projection lands near $44.5.
    assert 43.5 <= projection.total_usd <= 45.0
    assert not projection.over
    assert projection.stop_usd == 50.0


def test_cuts_stop_as_soon_as_the_projection_is_under_the_line():
    ledger = usage.empty_ledger()
    # Cheaper measured Sonnet runs pull the projection down so fewer cuts are needed.
    usage.record_runs(
        ledger, "h7-probes", [_run(f"s{i}", "A-Sonnet", 0.012) for i in range(25)], "arm"
    )
    projection = usage.project(ledger, "h8-claude-dev")
    assert projection.cuts and projection.cuts == tuple(range(1, len(projection.cuts) + 1))
    assert len(projection.cuts) < 5
    assert projection.total_usd <= 45.0


def test_measured_unit_costs_replace_d10s():
    ledger = usage.empty_ledger()
    usage.record_runs(ledger, "h7-probes", [_run("s", "A-Sonnet", 0.05)], "arm")
    units = usage.measured_units(ledger)
    assert units[("sonnet", "arm")] == pytest.approx(0.05)
    line = usage.Line("sonnet", "arm", 100)
    assert usage.line_cost(line, (0, 0), units) == pytest.approx(5.0)
    assert usage.line_cost(line, (0, 0), {}) == pytest.approx(100 * 0.0163)
    assert usage.line_cost(line, (40, 0), units) == pytest.approx(3.0)


def test_a_finished_phase_is_not_projected_again():
    ledger = usage.empty_ledger()
    usage.record_runs(
        ledger, "h7-probes", [_run(f"o{i}", "A-Opus", 0.04) for i in range(25)], "arm"
    )
    later = usage.project(ledger, "h8-claude-dev")
    from_start = usage.project(ledger, "h7-probes")
    assert from_start.remaining_usd > later.remaining_usd
    assert later.spent_usd == pytest.approx(1.0)


def test_cli_exits_three_above_the_envelope_after_every_cut(tmp_path, capsys):
    ledger_path = tmp_path / "ledger.json"
    runs = _write_runs(tmp_path / "runs.jsonl", [_run(f"s{i}", "A-Sonnet", 0.2) for i in range(10)])
    assert (
        usage.main(
            ["record", "--ledger", str(ledger_path), "--phase", "h7-probes", "--runs", str(runs)]
        )
        == 0
    )
    code = usage.main(
        ["project", "--ledger", str(ledger_path), "--phase", "h8-claude-dev", "--envelope", "50"]
    )
    out = capsys.readouterr().out.strip().splitlines()[-1]
    report = json.loads(out)
    assert code == 3
    assert report["cuts"] == [1, 2, 3, 4, 5]
    assert report["over_envelope"] is True
    assert report["stop_usd"] == pytest.approx(48.0)


def test_cli_prints_the_stop_value_within_the_envelope(tmp_path, capsys):
    code = usage.main(
        [
            "project",
            "--ledger",
            str(tmp_path / "none.json"),
            "--phase",
            "h7-probes",
            "--envelope",
            "50",
        ]
    )
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0
    assert report["stop_usd"] == 50.0 and report["spent_usd"] == 0


def test_cli_refuses_a_bad_ledger_and_an_unknown_phase(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema": "other"}', encoding="utf-8")
    assert (
        usage.main(["project", "--ledger", str(bad), "--phase", "h7-probes", "--envelope", "50"])
        == 2
    )
    assert usage.main(["project", "--ledger", str(bad), "--phase", "h99", "--envelope", "50"]) == 2
