"""`cc parse` turns Claude Code stream-json into `rec-run/1`, never passing limits off as output.

Streams come from `fixtures/cc_stream_synthetic.jsonl`, one scenario per run key; the run
records are synthetic `cc-run/1` lines in a plan file under a temporary data home, as
`cc prepare` writes them.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.realistic_eval import contract
from scripts.realistic_eval.cc import names
from scripts.realistic_eval.cc.parse import (
    PLAN_FILE,
    RunIndex,
    RunKeyError,
    args_sha256,
    main,
    parse_stream,
    stub_calls,
)
from scripts.realistic_eval.schema import CC_RUN, REC_RUN, canonical_json, validate
from tests.unit.realistic_eval.conftest import FIXTURES_DIR

STREAMS = FIXTURES_DIR / "cc_stream_synthetic.jsonl"
REPO = Path(__file__).resolve().parents[3]
TOOLS = ("query_vault", "query_knowledge_graph", "frontend.switch_form")
SCENARIOS = ("two_rounds", "no_tool", "foreign", "rate_limited", "usage_limit", "truncated")


def _events() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for line in STREAMS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out.setdefault(row["scenario"], []).append(row["event"])
    return out


def _record(key: str, model: str = "sonnet") -> dict:
    arm = "A-Opus" if model == "opus" else "A-Sonnet"
    return {
        "schema": CC_RUN,
        "run_key": key,
        "kind": "arm",
        "model": model,
        "effort": "low",
        "system_file": f"cc/plan/{key}/system.txt",
        "prompt_file": f"cc/plan/{key}/prompt.txt",
        "mcp_url": f"http://127.0.0.1:8770/mcp/{key}",
        "name_table": names.name_table(TOOLS),
        "history_mode": "embedded",
        "departures": {"d8_row_4": 2, "d8_row_5": 3, "d8_row_6": 3, "d8_row_10": 0},
        "tags": ["history_embedded"],
        "case_id": f"F11-g01.r2:{key}",
        "arm": arm,
        "condition": "C0",
        "sample": 0,
        "request_sha256": "a" * 64,
    }


def _key(scenario: str) -> str:
    return f"A-Sonnet.low.C0.{scenario}"


@pytest.fixture
def home(tmp_path) -> Path:
    """A data home holding a plan with one run per scenario and their raw streams."""
    root = tmp_path / "home"
    records = [_record(_key(s), "opus" if s == "no_tool" else "sonnet") for s in SCENARIOS]
    for record in records:
        assert validate(CC_RUN, record) == []
    plan = root / "cc" / "plan" / PLAN_FILE
    plan.parent.mkdir(parents=True)
    plan.write_text("".join(canonical_json(r) + "\n" for r in records), encoding="utf-8")
    raw = root / "cc" / "raw"
    raw.mkdir(parents=True)
    for scenario, events in _events().items():
        text = "".join(json.dumps(e) + "\n" for e in events)
        (raw / f"{_key(scenario)}.jsonl").write_text(text, encoding="utf-8")
    return root


def _parse(scenario: str, logged=None) -> dict:
    model = "opus" if scenario == "no_tool" else "sonnet"
    run = parse_stream(_events()[scenario], _record(_key(scenario), model), logged)
    assert validate(REC_RUN, run) == []
    return run


# --------------------------------------------------------------------------- rounds


def test_first_round_calls_are_mapped_back_through_the_name_table():
    run = _parse("two_rounds")
    calls = run["output"]["tool_calls"]
    assert [c["name"] for c in calls] == ["query_vault", "frontend.switch_form"]
    assert calls[0]["arguments"] == {"query": "lake trip"}
    assert "ok" not in calls[0], "without a stub log no call claims a result"
    assert run["site"] == "pass1" and run["sample"] == 0


def test_blocks_of_one_message_split_across_events_are_one_round():
    run = _parse("two_rounds")
    # msg_a1 arrives as two events; msg_a2 is the one extra tool round.
    assert run["output"]["extra_rounds"] == 1
    assert run["departures"]["d8_row_7"] == 1


def test_final_reply_reasoning_and_finish_reason():
    output = _parse("two_rounds")["output"]
    assert output["content"] == "You settled on the cabin by the north shore."
    assert output["reasoning_present"] is True
    assert output["finish_reason"] == "end_turn"
    plain = _parse("no_tool")["output"]
    assert plain["tool_calls"] == [] and plain["extra_rounds"] == 0
    assert plain["reasoning_present"] is False


def test_cost_usage_and_latency_come_from_the_result():
    run = _parse("two_rounds")
    assert run["cost_usd"] == 0.0175
    assert run["latency"]["ttft_ms"] == 1450 and run["latency"]["total_ms"] == 5120
    assert run["latency"]["prompt_tokens"] == 1200 + 3000 + 6000
    assert run["latency"]["completion_tokens"] == 310
    assert run["latency"]["cached_tokens"] == 6000
    assert run["usage"]["thinking_tokens"] == 40
    assert run["models_seen"] == ["claude-sonnet-5-5"]
    assert run["error"] is None


def test_departures_keep_the_prepared_rows_and_add_the_observed_ones():
    run = _parse("two_rounds")
    assert run["departures"] == {
        "d8_row_4": 2,
        "d8_row_5": 3,
        "d8_row_6": 3,
        "d8_row_10": 0,
        "d8_row_7": 1,
        "d8_row_8": 0,
    }
    assert contract.departure_codes(run["departures"]) == [
        "departure_d8_row_4",
        "departure_d8_row_5",
        "departure_d8_row_6",
        "departure_d8_row_7",
    ]
    assert run["tags"] == ["history_embedded"]


# --------------------------------------------------------------------------- exclusions


def test_another_version_of_the_arms_family_is_foreign():
    # A silent fallback (D8 row 8) lands on an older model of the same family.
    run = _parse("foreign")
    assert run["error"] == "foreign_model"
    assert run["models_seen"] == ["claude-sonnet-4-5", "claude-sonnet-5-5"]
    assert run["departures"]["d8_row_8"] == 1
    assert run["output"] is not None, "a foreign row keeps its output; the grader skips it"


def test_a_session_started_outside_the_arms_family_is_wholly_foreign():
    events = _events()["foreign"]
    run = parse_stream(events, _record("k", "opus"))
    assert run["error"] == "foreign_model"
    assert run["departures"]["d8_row_8"] == 2


@pytest.mark.parametrize(
    ("scenario", "error"),
    [
        ("rate_limited", "rate_limited"),
        ("usage_limit", "usage_limit"),
        ("truncated", "no_result"),
    ],
)
def test_limits_and_broken_streams_are_errors_never_output(scenario, error):
    run = _parse(scenario)
    assert run["error"] == error
    assert run["output"] is None
    assert "limit" not in canonical_json(run["output"])


def test_the_usage_limit_text_never_reaches_the_record():
    run = _parse("usage_limit")
    assert "hit your" not in canonical_json(run)
    assert run["models_seen"] == []


# --------------------------------------------------------------------------- stub log


def test_ok_comes_from_the_stub_log_of_the_keys_last_attempt():
    key = _key("two_rounds")
    log = [
        {
            "run_key": key,
            "attempt": 1,
            "seq": 1,
            "tool": "query_vault",
            "args_sha256": args_sha256({"query": "lake trip"}),
            "ok": False,
            "error_code": "x",
        },
        {
            "run_key": key,
            "attempt": 2,
            "seq": 1,
            "tool": "frontend.switch_form",
            "args_sha256": args_sha256({"form": "orb"}),
            "ok": False,
            "error_code": "tool_error",
        },
        {
            "run_key": key,
            "attempt": 2,
            "seq": 2,
            "tool": "query_vault",
            "args_sha256": args_sha256({"query": "lake trip"}),
            "ok": True,
            "error_code": None,
        },
        {
            "run_key": "other",
            "attempt": 5,
            "seq": 1,
            "tool": "query_vault",
            "args_sha256": args_sha256({"query": "lake trip"}),
            "ok": False,
            "error_code": None,
        },
    ]
    logged = stub_calls(log)
    assert [line["seq"] for line in logged[key]] == [1, 2]
    calls = _parse("two_rounds", logged[key])["output"]["tool_calls"]
    assert [c["ok"] for c in calls] == [True, False]


# --------------------------------------------------------------------------- index and CLI


def test_run_index_refuses_a_key_naming_two_runs(home):
    index = RunIndex(home)
    assert index.get(_key("no_tool"))["model"] == "opus"
    other = _record(_key("no_tool"))
    other["request_sha256"] = "b" * 64
    second = home / "cc" / "plan2" / PLAN_FILE
    second.parent.mkdir(parents=True)
    second.write_text(canonical_json(other) + "\n", encoding="utf-8")
    index.refresh()
    with pytest.raises(RunKeyError):
        index.get(_key("no_tool"))


def test_cli_writes_one_run_per_stream_and_counts_only(home, tmp_path, capsys):
    out = tmp_path / "runs.jsonl"
    code = main(["--raw", str(home / "cc" / "raw"), "--out", str(out), "--root", str(home)])
    assert code == 0
    runs = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(runs) == len(SCENARIOS)
    assert all(validate(REC_RUN, run) == [] for run in runs)
    printed = capsys.readouterr().out
    assert "parsed 6 runs" in printed
    assert "north shore" not in printed and "lake trip" not in printed


def test_cli_counts_an_unknown_key_and_exits_partial(home, tmp_path):
    (home / "cc" / "raw" / "A-Sonnet.low.C0.nobody.jsonl").write_text("{}\n", encoding="utf-8")
    code = main(
        ["--raw", str(home / "cc" / "raw"), "--out", str(tmp_path / "r.jsonl"), "--root", str(home)]
    )
    assert code == 5


@pytest.mark.parametrize("command", ["parse", "prepare"])
def test_python_dash_m_cc_dispatches_through_its_main(home, tmp_path, command):
    if command == "parse":
        argv = [
            "--raw",
            str(home / "cc" / "raw"),
            "--out",
            str(tmp_path / "r.jsonl"),
            "--root",
            str(home),
        ]
        expected = 0
    else:
        # The native history path is refused before any capture is read, naming H7.
        argv = [
            "--captures",
            str(tmp_path),
            "--root",
            str(home),
            "--model",
            "sonnet",
            "--effort",
            "low",
            "--condition",
            "C0",
            "--out",
            str(home / "cc" / "p"),
            "--history-mode",
            "native",
        ]
        expected = 2
    done = subprocess.run(
        [sys.executable, "-m", "scripts.realistic_eval.cc", command, *argv],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == expected, done.stderr[-400:]
    if command == "prepare":
        assert "H7" in done.stderr
    else:
        assert (tmp_path / "r.jsonl").exists()


def test_an_unknown_subcommand_exits_two():
    from scripts.realistic_eval.cc.__main__ import main as cc_main

    assert cc_main(["grade"]) == 2
    assert cc_main([]) == 2
