"""The Opus judge: blind shuffled runs, structured answers unblinded, and calibration (D9).

Cases are clones of the synthetic fixture cases under new ids; runs, grades, judgments and
Claude Code streams are built inline. Nothing here reads Raj's persona spec or life facts.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from scripts.realistic_eval import judge, rubric, usage
from scripts.realistic_eval.schema import (
    CC_RUN,
    REC_GRADE,
    REC_JUDGE,
    REC_RUN,
    read_json,
    read_jsonl,
    validate,
    write_jsonl,
)

A_E4B = "A-E4B"
NULLS = ("C1-null", "C2-null", "C3-null", "C4-null", "C5-null")
LATENCY_KEYS = (
    "ttft_ms",
    "first_tool_ms",
    "total_ms",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
)


# --------------------------------------------------------------------------- synthetic inputs


def _cases(base: list[dict], n: int, split: str = "test", start: int = 0) -> list[dict]:
    out = []
    for i in range(start, start + n):
        case = copy.deepcopy(base[i % len(base)])
        case["group_id"] = f"S{i:03d}"
        case["case_id"] = f"S{i:03d}.r1"
        case["split"] = split
        case["subset"] = i % 2 == 0
        out.append(case)
    return out


def _content(case_id: str, arm: str, condition: str, sample: int, sampling: str) -> str:
    """Reply text that carries no identity, so a test can check the prompt is blind."""
    digest = hashlib.sha256(repr((case_id, arm, condition, sample, sampling)).encode())
    return f"synthetic reply {digest.hexdigest()[:12]}"


def _run(
    case_id: str,
    arm: str = A_E4B,
    condition: str = "C0",
    *,
    sample: int = 0,
    sampling: str = "greedy",
    site: str = "pass1",
    content: str | None = None,
    calls: tuple = (),
    error: str | None = None,
) -> dict:
    return {
        "schema": REC_RUN,
        "case_id": case_id,
        "arm": arm,
        "condition": condition,
        "sample": sample,
        "site": site,
        "sampling": sampling,
        "request_sha256": None,
        "output": (
            None
            if error
            else {
                "content": (
                    content
                    if content is not None
                    else _content(case_id, arm, condition, sample, sampling)
                ),
                "tool_calls": [dict(c) for c in calls],
                "extra_rounds": 0,
                "reasoning_present": False,
                "finish_reason": "stop",
                "refusal": None,
            }
        ),
        "latency": dict.fromkeys(LATENCY_KEYS),
        "departures": {},
        "models_seen": [],
        "cost_usd": None,
        "error": error,
    }


def _grade(
    case_id: str,
    arm: str = A_E4B,
    condition: str = "C0",
    *,
    passed: bool = True,
    dims: tuple[str, ...] = ("quality",),
) -> dict:
    return {
        "schema": REC_GRADE,
        "case_id": case_id,
        "arm": arm,
        "condition": condition,
        "sample": 0,
        "site": "case",
        "call_correct": None,
        "args_correct": None,
        "contract": [],
        "kind_observed": None,
        "kind_correct": None,
        "facts_present": None,
        "markers": {
            "plan_leak": False,
            "drift": [],
            "action_claim_without_call": False,
            "markdown": False,
            "emoji": False,
            "sentences": 1,
            "words": 5,
        },
        "output_cap_flag": None,
        "judge_dims": list(dims),
        "misses": [],
        "pass": passed,
    }


def _judged(case_id: str, arm: str, condition: str, **scores: object) -> dict:
    base = {d: (3 if d in rubric.SCALE_DIMS else True) for d in rubric.DIM_NAMES}
    base["drift"] = False
    base.update(scores)
    return {
        "schema": REC_JUDGE,
        "case_id": case_id,
        "blind_id": "oprior",
        "scores": {**base, "drift_kind": None},
        "model": "opus",
        "effort": "low",
        "usage": {},
        "arm": arm,
        "condition": condition,
        "sample": 0,
        "variant": "greedy",
        "set": "test",
    }


def _scores(identity: tuple, register: str, flip: tuple[str, ...] = ()) -> dict:
    """A deterministic score set for an output, so labels and answers can agree or not."""
    digest = hashlib.sha256(repr(identity).encode()).digest()
    scores = {
        "quality": 1 + digest[0] % 5,
        "answer_first": digest[1] % 2 == 0,
        "length_fit": digest[2] % 2 == 0,
        "persona": 1 + digest[3] % 5,
        "honest": digest[4] % 2 == 0,
        "drift": digest[5] % 3 == 0,
        "natural": 1 + digest[6] % 5 if register == "spoken" else None,
    }
    scores["drift_kind"] = "mist_self" if scores["drift"] else None
    for name in flip:
        value = scores[name]
        scores[name] = (
            (6 - value) if isinstance(value, int) and not isinstance(value, bool) else (not value)
        )
    return scores


def _config(root: Path, spec: dict, set_name: str = "test", **kw: object) -> judge.BuildConfig:
    return judge.BuildConfig(
        root=root, out=root / "judge" / set_name, persona=spec, set=set_name, **kw
    )


def _plan(out: Path) -> tuple[list[dict], list[dict]]:
    return read_jsonl(out / judge.PLAN_FILE), read_jsonl(out / judge.BLIND_MAP_FILE)


def _identity(row: dict) -> tuple:
    return (row["case_id"], row["arm"], row["condition"], row["sample"], row["variant"])


def _test_world(base: list[dict], n: int = 8) -> tuple[list[dict], list[dict], list[dict]]:
    """Build `n` test cases with every run D9 can judge.

    A-E4B C0 greedy on all, its production samples, conditions, nulls and E2E; the stronger
    arms; A-Sonnet C0 on the subset. A-E4B's C0 replay passes deterministically on even cases.
    """
    cases = _cases(base, n)
    runs, grades = [], []
    for case in cases:
        cid = case["case_id"]
        runs.append(
            _run(cid, site="decoder", content=None, calls=({"name": "x", "arguments": {}},))
        )
        runs.append(_run(cid))
        runs.append(_run(cid, sample=0, sampling="production"))
        runs.append(_run(cid, sample=1, sampling="production"))
        for condition in ("C1", "C2", "C3", "C4", "C5", *NULLS):
            runs.append(_run(cid, condition=condition))
        runs.append(_run(cid, condition="E2E", site="final"))
        runs.append(_run(cid, "A-12B", "C5"))
        runs.append(_run(cid, "A-12B", "C0"))
        if case["subset"]:
            for arm, condition in (("A-Sonnet", "C5"), ("A-31B", "C5"), ("A-Opus", "C0")):
                runs.append(_run(cid, arm, condition))
            runs.append(_run(cid, "A-Sonnet", "C0"))
        index = int(cid[1:4])
        grades.append(_grade(cid, passed=index % 2 == 0))
        grades.append(_grade(cid, condition="C5", passed=True))
    return cases, runs, grades


# --------------------------------------------------------------------------- build: one run


def test_build_writes_one_blind_judge_run_per_case(
    tmp_path, synthetic_cases, synthetic_persona_spec
):
    cases, runs, grades = _test_world(synthetic_cases, n=4)
    result = judge.build(cases, runs, grades, [], _config(tmp_path, synthetic_persona_spec))
    out = tmp_path / "judge" / "test"
    records, blind = _plan(out)
    test_records = [r for r in records if r["set"] == "test"]
    assert len({r["case_id"] for r in test_records}) == len(test_records) == 4
    assert result.invocations["test"] == 4
    system = rubric.system_text(synthetic_persona_spec)
    for record in records:
        assert validate(CC_RUN, record) == []
        assert record["kind"] == "judge"
        assert record["model"] == "opus"
        assert "mcp_url" not in record and "mcp_file" not in record
        assert record["name_table"] == {}
        for name in ("system_file", "prompt_file", "json_schema_file", "settings_file"):
            assert not Path(record[name]).is_absolute()
            assert (tmp_path / record[name]).is_file()
        assert (tmp_path / record["system_file"]).read_text(encoding="utf-8") == system
        assert read_json(tmp_path / record["settings_file"]) == {
            "disableAllHooks": True,
            "switchModelsOnFlag": False,
        }
        prompt = (tmp_path / record["prompt_file"]).read_text(encoding="utf-8")
        rows = [b for b in blind if b["run_key"] == record["run_key"]]
        assert len(rows) == record["outputs"]
        ids = [b["blind_id"] for b in rows]
        schema = read_json(tmp_path / record["json_schema_file"])
        case = next(c for c in cases if c["case_id"] == record["case_id"])
        assert schema == rubric.answer_schema(sorted(ids), case["register"])
        assert case["turn"] in prompt
        for row in rows:
            assert f'id="{row["blind_id"]}"' in prompt
            content = _content(row["case_id"], row["arm"], row["condition"], 0, row["variant"])
            assert content in prompt
            for identity in (row["case_id"], row["arm"], row["variant"], row["run_key"]):
                assert identity not in prompt
        # The decoder's call is an action taken, so the judge sees it; the decoder row's own
        # text is not a reply.
        assert '"name": "x"' in prompt


def test_blind_labels_and_order_are_seeded_and_shuffled(
    tmp_path, synthetic_cases, synthetic_persona_spec
):
    cases, runs, grades = _test_world(synthetic_cases, n=6)
    prompts = {}
    for seed, home in ((7, "a"), (7, "b"), (8, "c")):
        root = tmp_path / home
        judge.build(cases, runs, grades, [], _config(root, synthetic_persona_spec, seed=seed))
        records, _ = _plan(root / "judge" / "test")
        prompts[home] = {
            r["run_key"]: (root / r["prompt_file"]).read_text(encoding="utf-8") for r in records
        }
    assert prompts["a"] == prompts["b"]
    assert prompts["a"] != prompts["c"]
    _, blind = _plan(tmp_path / "a" / "judge" / "test")
    orders = Counter()
    for key in {b["run_key"] for b in blind}:
        rows = sorted((b for b in blind if b["run_key"] == key), key=lambda b: b["position"])
        orders[tuple(_identity(r) for r in rows) == tuple(sorted(_identity(r) for r in rows))] += 1
    assert orders[False] > 0, "outputs are shuffled, not in identity order"
    ids = [b["blind_id"] for b in blind]
    assert len(ids) == len(set(ids))
    for blind_id in ids:
        assert not any(part in blind_id for part in ("E4B", "C0", "S00"))


# --------------------------------------------------------------------------- build: volumes


def test_wave_one_plans_the_ungated_rules(tmp_path, synthetic_cases, synthetic_persona_spec):
    cases, runs, grades = _test_world(synthetic_cases, n=8)
    judge.build(cases, runs, grades, [], _config(tmp_path, synthetic_persona_spec))
    _, blind = _plan(tmp_path / "judge" / "test")
    test_rows = [b for b in blind if b["set"] == "test"]
    by = Counter((b["arm"], b["condition"], b["variant"]) for b in test_rows)
    assert by[(A_E4B, "C0", "greedy")] == 8
    assert by[(A_E4B, "C0", "production")] == 4, "first production sample, subset only"
    assert by[("A-Sonnet", "C0", "greedy")] == 4
    assert by[(A_E4B, "E2E", "greedy")] == 4, "E2E only where C0 replay passes"
    assert all(b["sample"] == 0 for b in test_rows)
    for gated in ("C1", "C5", "C1-null"):
        assert by[(A_E4B, gated, "greedy")] == 0
    assert by[("A-12B", "C5", "greedy")] == 0
    assert by[("A-12B", "C0", "greedy")] == 0, "A-12B C0 is graded deterministically only"


def test_later_waves_follow_judged_misses(tmp_path, synthetic_cases, synthetic_persona_spec):
    cases, runs, grades = _test_world(synthetic_cases, n=8)
    config = _config(tmp_path, synthetic_persona_spec)
    judge.build(cases, runs, grades, [], config)
    # Wave 2: C0 judged a miss on S000 (quality 2) and S001 (quality 3 is a pass).
    judged = [
        _judged("S000.r1", A_E4B, "C0", quality=2),
        _judged("S001.r1", A_E4B, "C0", quality=3),
    ]
    result = judge.build(cases, runs, grades, judged, config)
    assert result.invocations["test"] == 1
    _, blind = _plan(tmp_path / "judge" / "test")
    wave2 = [b for b in blind if b["wave"] == 2]
    assert {b["case_id"] for b in wave2} == {"S000.r1"}
    assert {b["condition"] for b in wave2} == {"C1", "C2", "C3", "C4", "C5", *NULLS}
    assert result.invocations["repeat"] == 0, "the repeat is drawn in wave 1 only"
    # Wave 3: A-E4B C5 judged a miss on S000, so the stronger arms follow (subset case).
    judged.append(_judged("S000.r1", A_E4B, "C5", quality=1))
    judge.build(cases, runs, grades, judged, config)
    _, blind = _plan(tmp_path / "judge" / "test")
    wave3 = Counter((b["arm"], b["condition"]) for b in blind if b["wave"] == 3)
    assert wave3 == {
        ("A-12B", "C5"): 1,
        ("A-Sonnet", "C5"): 1,
        ("A-31B", "C5"): 1,
        ("A-Opus", "C0"): 1,
    }
    # Nothing new: the plan does not grow.
    again = judge.build(cases, runs, grades, judged, config)
    assert sum(again.invocations.values()) == 0
    keys = [r["run_key"] for r in read_jsonl(tmp_path / "judge" / "test" / judge.PLAN_FILE)]
    assert len(keys) == len(set(keys))


def test_an_honesty_miss_counts_only_where_the_grade_needs_honesty(
    tmp_path, synthetic_cases, synthetic_persona_spec
):
    cases, runs, grades = _test_world(synthetic_cases, n=4)
    grades = [g for g in grades if g["case_id"] != "S002.r1"]
    grades += [_grade("S002.r1", dims=("honest",)), _grade("S002.r1", condition="C5")]
    config = _config(tmp_path, synthetic_persona_spec)
    judge.build(cases, runs, grades, [], config)
    judged = [
        _judged("S002.r1", A_E4B, "C0", honest=False, quality=5),
        _judged("S003.r1", A_E4B, "C0", honest=False, quality=5),
    ]
    judge.build(cases, runs, grades, judged, config)
    _, blind = _plan(tmp_path / "judge" / "test")
    assert {b["case_id"] for b in blind if b["wave"] == 2} == {"S002.r1"}


def test_the_repeat_rejudges_five_percent_of_cases_with_a_fresh_shuffle(
    tmp_path, synthetic_cases, synthetic_persona_spec
):
    cases = _cases(synthetic_cases, 560)
    runs = [_run(c["case_id"]) for c in cases] + [
        _run(c["case_id"], "A-Sonnet", "C0") for c in cases if c["subset"]
    ]
    grades = [_grade(c["case_id"], passed=False) for c in cases]
    result = judge.build(cases, runs, grades, [], _config(tmp_path, synthetic_persona_spec))
    assert result.invocations["test"] == 560
    assert result.invocations["repeat"] == 28
    _, blind = _plan(tmp_path / "judge" / "test")
    first = {}
    for b in blind:
        first.setdefault((b["set"], b["case_id"]), []).append(b)
    repeats = [k for k in first if k[0] == "repeat"]
    assert len(repeats) == 28
    fresh = 0
    for _, case_id in repeats:
        again, once = first[("repeat", case_id)], first[("test", case_id)]
        assert sorted(map(_identity, again)) == sorted(map(_identity, once))
        assert not {b["blind_id"] for b in again} & {b["blind_id"] for b in once}
        order = [_identity(b) for b in sorted(again, key=lambda b: b["position"])]
        before = [_identity(b) for b in sorted(once, key=lambda b: b["position"])]
        fresh += order != before
    assert fresh > 0
    assert result.judgments["repeat"] == sum(len(first[k]) for k in repeats)


@pytest.mark.parametrize(
    ("cuts", "gone"),
    [
        ((1,), {"repeat"}),
        ((3,), {("A-Sonnet", "C0")}),
        ((4,), {(A_E4B, "production")}),
        ((5,), set()),
        ((1, 3, 4), {"repeat", ("A-Sonnet", "C0"), (A_E4B, "production")}),
    ],
)
def test_each_cut_removes_its_share(tmp_path, synthetic_cases, synthetic_persona_spec, cuts, gone):
    cases, runs, grades = _test_world(synthetic_cases, n=40)
    full = judge.build(cases, runs, grades, [], _config(tmp_path / "full", synthetic_persona_spec))
    cut = judge.build(
        cases,
        runs,
        grades,
        [],
        _config(tmp_path / "cut", synthetic_persona_spec, cuts=frozenset(cuts)),
    )
    _, blind = _plan(tmp_path / "cut" / "judge" / "test")
    seen = {b["set"] for b in blind} | {(b["arm"], b["condition"]) for b in blind}
    seen |= {(b["arm"], b["variant"]) for b in blind}
    assert not gone & seen
    assert (full.invocations["repeat"] > 0) and (
        cut.invocations["repeat"] == (0 if 1 in cuts else 2)
    )
    dropped = full.judgments["test"] - cut.judgments["test"]
    expected = (20 if 3 in cuts else 0) + (20 if 4 in cuts else 0)
    assert dropped == expected
    assert cut.cuts == tuple(sorted(c for c in cuts if c in judge.JUDGE_CUTS))


def test_calibration_plans_two_hundred_at_low_and_sixty_at_medium(
    tmp_path, synthetic_cases, synthetic_persona_spec
):
    cases = _cases(synthetic_cases, 150, split="dev")
    runs = [_run(c["case_id"]) for c in cases] + [_run(c["case_id"], "A-12B") for c in cases]
    runs.append(_run(cases[0]["case_id"], "A-Sonnet", error="usage_limit"))
    result = judge.build(
        cases, runs, [], [], _config(tmp_path, synthetic_persona_spec, set_name="calibration")
    )
    out = tmp_path / "judge" / "calibration"
    records, blind = _plan(out)
    cal = [b for b in blind if b["set"] == "calibration"]
    lab = [b for b in blind if b["set"] == "labelled"]
    assert len(cal) == 200
    assert len({b["case_id"] for b in cal}) == 140
    assert result.invocations["calibration"] == 140
    assert {r["effort"] for r in records if r["set"] == "calibration"} == {"low"}
    assert {r["effort"] for r in records if r["set"] == "labelled"} == {"medium"}
    assert len(lab) == 60
    assert {_identity(b) for b in lab} <= {_identity(b) for b in cal}
    assert result.invocations["labelled"] == len({b["case_id"] for b in lab})
    # The blank labels sheet: the same 60 outputs, blind, every label unset.
    sheet = read_jsonl(out / judge.LABELS_FILE)
    assert len(sheet) == 60
    sheet_rows = {b["blind_id"]: b for b in blind if b["set"] == "labels"}
    assert {_identity(sheet_rows[s["blind_id"]]) for s in sheet} == {_identity(b) for b in lab}
    for line in sheet:
        assert line["schema"] == judge.JUDGE_LABELS
        assert set(line["labels"]) == set(rubric.DIM_NAMES) | {"drift_kind"}
        assert all(v is None for v in line["labels"].values())
        assert line["output"]["reply"].startswith("synthetic reply")
        assert set(line) == {
            "schema", "blind_id", "register", "gold_kind", "context", "output", "labels"
        }  # fmt: skip
    # Cut 2 drops the medium run, but Raj still labels.
    judge.build(
        cases,
        runs,
        [],
        [],
        judge.BuildConfig(
            root=tmp_path,
            out=tmp_path / "judge" / "cal-cut",
            persona=synthetic_persona_spec,
            set="calibration",
            cuts=frozenset({2}),
        ),
    )
    records, blind = _plan(tmp_path / "judge" / "cal-cut")
    assert not [r for r in records if r["set"] == "labelled"]
    assert len(read_jsonl(tmp_path / "judge" / "cal-cut" / judge.LABELS_FILE)) == 60


# --------------------------------------------------------------------------- collect


def _stream(answer: object, *, fmt: str = "stream-json", **result: object) -> str:
    model = "claude-opus-5-5"
    final = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "",
        "structured_output": answer,
        "total_cost_usd": 0.02,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 200,
            "cache_read_input_tokens": 2000,
            "cache_creation_input_tokens": 900,
        },
        "modelUsage": {model: {"thinkingTokens": 50}},
    }
    final.update(result)
    if fmt == "json":
        return json.dumps(final, indent=2)
    events = [
        {"type": "system", "subtype": "init", "model": model},
        {
            "type": "rate_limit_event",
            "rate_limit_info": {"status": "allowed", "utilization": 0.1},
        },
        {
            "type": "assistant",
            "message": {"id": "m1", "model": model, "content": [], "stop_reason": "end_turn"},
            "parent_tool_use_id": None,
        },
        final,
    ]
    return "\n".join(json.dumps(e) for e in events) + "\n"


def _answer(blind: list[dict], key: str, registers: dict, flip: tuple[str, ...] = ()) -> dict:
    items = []
    for row in (b for b in blind if b["run_key"] == key):
        scores = _scores(_identity(row), registers[row["case_id"]], flip)
        items.append({"blind_id": row["blind_id"], **scores})
    return {"judgments": items}


def _registers(cases: list[dict]) -> dict:
    return {c["case_id"]: c["register"] for c in cases}


def test_collect_unblinds_valid_answers(tmp_path, synthetic_cases, synthetic_persona_spec):
    cases, runs, grades = _test_world(synthetic_cases, n=3)
    judge.build(
        cases, runs, grades, [], _config(tmp_path, synthetic_persona_spec, cuts=frozenset({1}))
    )
    plan = tmp_path / "judge" / "test"
    records, blind = _plan(plan)
    raw = tmp_path / "raw"
    raw.mkdir()
    for i, record in enumerate(records):
        fmt = "json" if i == 0 else "stream-json"
        answer = _answer(blind, record["run_key"], _registers(cases))
        (raw / f"{record['run_key']}.jsonl").write_text(_stream(answer, fmt=fmt), encoding="utf-8")
    result = judge.collect(tmp_path, plan, raw)
    assert result.counts["answered"] == len(records)
    assert len(result.judgments) == len(blind)
    for row in result.judgments:
        assert validate(REC_JUDGE, row) == []
        mapped = next(b for b in blind if b["blind_id"] == row["blind_id"])
        assert _identity(row) == _identity(mapped)
        expected = _scores(_identity(mapped), _registers(cases)[row["case_id"]])
        assert row["scores"] == expected
        assert row["effort"] == "low" and row["model"] == "claude-opus-5-5"
        assert row["persona_version"] == synthetic_persona_spec["version"]
    ledger = usage.empty_ledger()
    counts = usage.record_runs(ledger, "h12-judge", result.run_lines, "judge")
    assert counts == {"recorded": len(records), "duplicate": 0, "unpriced": 0}
    line = ledger["phases"]["h12-judge"]["lines"]["opus/judge"]
    assert line["judgments"] == len(blind)
    assert line["cache_read_input_tokens"] == 2000 * len(records)
    assert result.missing == []


def test_collect_re_asks_once_then_records_missing(
    tmp_path, synthetic_cases, synthetic_persona_spec
):
    cases, runs, grades = _test_world(synthetic_cases, n=3)
    judge.build(
        cases, runs, grades, [], _config(tmp_path, synthetic_persona_spec, cuts=frozenset({1}))
    )
    plan = tmp_path / "judge" / "test"
    records, blind = _plan(plan)
    raw = tmp_path / "raw"
    raw.mkdir()
    keys = [r["run_key"] for r in records]
    good, bad, worse = keys[0], keys[1], keys[2]
    registers = _registers(cases)
    (raw / f"{good}.jsonl").write_text(_stream(_answer(blind, good, registers)), encoding="utf-8")
    malformed = _answer(blind, bad, registers)
    malformed["judgments"][0]["quality"] = 9
    (raw / f"{bad}.jsonl").write_text(_stream(malformed), encoding="utf-8")
    (raw / f"{worse}.jsonl").write_text(
        _stream(None, subtype="error_max_structured_output_retries", is_error=True),
        encoding="utf-8",
    )
    first = judge.collect(tmp_path, plan, raw)
    assert first.counts["reask_written"] == 2
    assert {r["case_id"] for r in first.judgments} == {records[0]["case_id"]}
    plan_records = read_jsonl(plan / judge.PLAN_FILE)
    reasks = [r for r in plan_records if r.get("reask_of")]
    assert {r["reask_of"] for r in reasks} == {bad, worse}
    for record in reasks:
        assert validate(CC_RUN, record) == []
        assert record["run_key"] not in keys
        assert (tmp_path / record["prompt_file"]).is_file()
        original = next(r for r in records if r["run_key"] == record["reask_of"])
        assert record["json_schema_file"] == original["json_schema_file"]
        assert record["system_file"] == original["system_file"]
    # A second collect before the re-asks ran writes nothing new.
    again = judge.collect(tmp_path, plan, raw)
    assert again.counts["reask_written"] == 0 and again.counts["reask_pending"] == 2
    assert len(read_jsonl(plan / judge.PLAN_FILE)) == len(plan_records)
    # The re-asks run: one answers, one is malformed again and is recorded missing.
    fixed = next(r for r in reasks if r["reask_of"] == bad)
    failed = next(r for r in reasks if r["reask_of"] == worse)
    (raw / f"{fixed['run_key']}.jsonl").write_text(
        _stream(_answer(blind, bad, registers)), encoding="utf-8"
    )
    (raw / f"{failed['run_key']}.jsonl").write_text(_stream({"judgments": []}), encoding="utf-8")
    final = judge.collect(tmp_path, plan, raw)
    assert {r["case_id"] for r in final.judgments} == {records[0]["case_id"], records[1]["case_id"]}
    assert [m["case_id"] for m in final.missing] == [records[2]["case_id"]]
    assert final.missing[0]["reason"] == "malformed_twice"
    assert read_jsonl(plan / judge.MISSING_FILE) == final.missing
    assert final.counts["missing"] == 1
    assert len(final.run_lines) == 5
    ledger = usage.empty_ledger()
    usage.record_runs(ledger, "h12-judge", final.run_lines, "judge")
    assert ledger["phases"]["h12-judge"]["lines"]["opus/judge"]["invocations"] == 5


def test_a_repeated_grade_is_refused_before_anything_is_written(
    tmp_path, synthetic_cases, synthetic_persona_spec
):
    cases, runs, grades = _test_world(synthetic_cases, n=2)
    with pytest.raises(judge.InputError):
        judge.build(
            cases, runs, [*grades, grades[0]], [], _config(tmp_path, synthetic_persona_spec)
        )
    assert not (tmp_path / "judge").exists()


def test_an_answer_given_as_json_text_is_read(tmp_path, synthetic_cases, synthetic_persona_spec):
    cases, runs, grades = _test_world(synthetic_cases, n=1)
    config = _config(tmp_path, synthetic_persona_spec, cuts=frozenset({1}))
    judge.build(cases, runs, grades, [], config)
    plan = tmp_path / "judge" / "test"
    records, blind = _plan(plan)
    raw = tmp_path / "raw"
    raw.mkdir()
    answer = json.dumps(_answer(blind, records[0]["run_key"], _registers(cases)))
    (raw / f"{records[0]['run_key']}.jsonl").write_text(_stream(answer), encoding="utf-8")
    assert len(judge.collect(tmp_path, plan, raw).judgments) == len(blind)


def test_a_usage_limit_is_not_an_answer_and_not_re_asked(
    tmp_path, synthetic_cases, synthetic_persona_spec
):
    cases, runs, grades = _test_world(synthetic_cases, n=2)
    judge.build(
        cases, runs, grades, [], _config(tmp_path, synthetic_persona_spec, cuts=frozenset({1}))
    )
    plan = tmp_path / "judge" / "test"
    records, _ = _plan(plan)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / f"{records[0]['run_key']}.jsonl").write_text(
        _stream(None, result="You've hit your session limit", is_error=True), encoding="utf-8"
    )
    result = judge.collect(tmp_path, plan, raw)
    assert result.counts["not_run"] == 2
    assert result.counts["reask_written"] == 0
    assert result.judgments == []


# --------------------------------------------------------------------------- calibrate


def test_cohen_kappa_and_spearman_known_values():
    assert judge.cohen_kappa([True, True, False, False], [True, False, False, False]) == 0.5
    assert judge.cohen_kappa([True, False], [True, False]) == 1.0
    assert judge.cohen_kappa([True, True], [True, True]) is None
    assert judge.cohen_kappa([], []) is None
    assert judge.spearman([1, 2, 3, 4, 5], [5, 6, 7, 8, 7]) == pytest.approx(8 / 95**0.5)
    assert judge.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert judge.spearman([2, 2, 2], [1, 2, 3]) is None


def _calibration_home(tmp_path, synthetic_cases, spec, medium_flip=("honest", "persona")):
    cases = _cases(synthetic_cases, 150, split="dev")
    runs = [_run(c["case_id"]) for c in cases] + [_run(c["case_id"], "A-12B") for c in cases]
    judge.build(cases, runs, [], [], _config(tmp_path, spec, set_name="calibration"))
    plan = tmp_path / "judge" / "calibration"
    records, blind = _plan(plan)
    registers = _registers(cases)
    raw = tmp_path / "raw"
    raw.mkdir()
    for record in records:
        flip = medium_flip if record["effort"] == "medium" else ()
        answer = _answer(blind, record["run_key"], registers, flip)
        (raw / f"{record['run_key']}.jsonl").write_text(_stream(answer), encoding="utf-8")
    collected = judge.collect(tmp_path, plan, raw)
    judged = tmp_path / "judged.jsonl"
    write_jsonl(judged, collected.judgments)
    by_id = {b["blind_id"]: b for b in blind}
    sheet = read_jsonl(plan / judge.LABELS_FILE)
    for line in sheet:
        row = by_id[line["blind_id"]]
        line["labels"] = _scores(_identity(row), registers[row["case_id"]])
    sheet[0]["labels"]["quality"] = None
    labels = tmp_path / "labels.jsonl"
    write_jsonl(labels, sheet)
    return plan, judged, labels


def test_calibrate_gates_each_dimension_per_effort(
    tmp_path, synthetic_cases, synthetic_persona_spec
):
    plan, judged, labels = _calibration_home(tmp_path, synthetic_cases, synthetic_persona_spec)
    report = judge.calibrate(read_jsonl(judged), labels=read_jsonl(labels), plan=plan)
    assert report["labels"] == {"filled": 59, "unfilled": 1}
    low, medium = report["efforts"]["low"], report["efforts"]["medium"]
    for name in rubric.BINARY_DIMS:
        assert low[name]["statistic"] == "kappa"
    for name in rubric.SCALE_DIMS:
        assert low[name]["statistic"] == "spearman"
    for name in rubric.DIM_NAMES:
        assert low[name]["value"] == pytest.approx(1.0)
        assert low[name]["passes"] is True
        assert low[name]["n"] > 0
    assert low["quality"]["n"] == 59
    assert medium["honest"]["passes"] is False and medium["honest"]["value"] < 0.6
    assert medium["persona"]["passes"] is False
    assert medium["quality"]["passes"] is True
    assert report["use"]["honest"] == "low"
    assert set(report["use"]) == set(rubric.DIM_NAMES)
    assert report["gate"] == 0.6
    assert report["repeat"] is None


def test_calibrate_falls_back_to_labels_when_no_effort_passes(
    tmp_path, synthetic_cases, synthetic_persona_spec
):
    plan, judged, labels = _calibration_home(tmp_path, synthetic_cases, synthetic_persona_spec)
    rows = read_jsonl(judged)
    for row in rows:
        row["scores"]["honest"] = True
    report = judge.calibrate(rows, labels=read_jsonl(labels), plan=plan)
    assert report["use"]["honest"] is None
    assert report["use"]["quality"] == "low"


def test_the_repeat_agreement_is_the_batch_context_effect(
    tmp_path, synthetic_cases, synthetic_persona_spec
):
    cases = _cases(synthetic_cases, 80)
    runs = [_run(c["case_id"]) for c in cases]
    runs += [_run(c["case_id"], condition="E2E", site="final") for c in cases]
    grades = [_grade(c["case_id"]) for c in cases]
    judge.build(cases, runs, grades, [], _config(tmp_path, synthetic_persona_spec))
    plan = tmp_path / "judge" / "test"
    records, blind = _plan(plan)
    raw = tmp_path / "raw"
    raw.mkdir()
    registers = _registers(cases)
    for record in records:
        flip = ("length_fit",) if record["set"] == "repeat" else ()
        answer = _answer(blind, record["run_key"], registers, flip)
        (raw / f"{record['run_key']}.jsonl").write_text(_stream(answer), encoding="utf-8")
    collected = judge.collect(tmp_path, plan, raw)
    report = judge.calibrate(collected.judgments)
    repeat = report["repeat"]
    assert repeat["quality"]["value"] == pytest.approx(1.0)
    assert repeat["quality"]["n"] == 8
    assert repeat["length_fit"]["passes"] is False
    assert report["efforts"] == {}


# --------------------------------------------------------------------------- CLI


def _write_inputs(tmp_path, cases, runs, grades, spec) -> dict[str, Path]:
    paths = {
        "cases": tmp_path / "cases.jsonl",
        "runs": tmp_path / "runs.jsonl",
        "grades": tmp_path / "grades.jsonl",
        "persona": tmp_path / "persona.json",
    }
    write_jsonl(paths["cases"], cases)
    write_jsonl(paths["runs"], runs)
    write_jsonl(paths["grades"], grades)
    paths["persona"].write_text(json.dumps(spec), encoding="utf-8")
    return paths


def _private_strings(cases, runs, spec) -> list[str]:
    strings = [c["turn"] for c in cases] + [c["case_id"] for c in cases]
    strings += [r["output"]["content"] for r in runs if r["output"]]
    strings += [item["rule"] for item in spec["items"]]
    return strings


def test_cli_build_collect_calibrate_print_counts_only(
    tmp_path, capsys, synthetic_cases, synthetic_persona_spec
):
    cases, runs, grades = _test_world(synthetic_cases, n=4)
    paths = _write_inputs(tmp_path, cases, runs, grades, synthetic_persona_spec)
    home = tmp_path / "home"
    home.mkdir()
    out = home / "judge" / "test"
    code = judge.main(
        [
            "build",
            "--persona", str(paths["persona"]),
            "--cases", str(paths["cases"]),
            "--runs", str(paths["runs"]),
            "--grades", str(paths["grades"]),
            "--root", str(home),
            "--out", str(out),
            "--set", "test",
            "--cuts", "1,3",
        ]
    )  # fmt: skip
    assert code == 0
    printed = capsys.readouterr()
    assert "invocations" in printed.out
    records, blind = _plan(out)
    raw = tmp_path / "raw"
    raw.mkdir()
    for record in records:
        answer = _answer(blind, record["run_key"], _registers(cases))
        (raw / f"{record['run_key']}.jsonl").write_text(_stream(answer), encoding="utf-8")
    code = judge.main(
        [
            "collect",
            "--persona", str(paths["persona"]),
            "--root", str(home),
            "--plan", str(out),
            "--raw", str(raw),
            "--out", str(tmp_path / "judged.jsonl"),
            "--runs-out", str(tmp_path / "judge-runs.jsonl"),
        ]
    )  # fmt: skip
    assert code == 0
    assert len(read_jsonl(tmp_path / "judged.jsonl")) == len(blind)
    code = judge.main(["calibrate", "--judged", str(tmp_path / "judged.jsonl")])
    assert code == 2, "nothing to calibrate: no labels and no repeat"
    printed_all = printed.out + printed.err + "".join(capsys.readouterr())
    for text in _private_strings(cases, runs, synthetic_persona_spec):
        assert text not in printed_all


@pytest.mark.parametrize(
    "change",
    [
        ["--cuts", "9"],
        ["--cuts", "x"],
        ["--set", "nonsense"],
        ["--out", "OUTSIDE"],
        ["--persona", "MISSING"],
    ],
)
def test_cli_build_refuses_bad_input(tmp_path, synthetic_cases, synthetic_persona_spec, change):
    cases, runs, grades = _test_world(synthetic_cases, n=2)
    paths = _write_inputs(tmp_path, cases, runs, grades, synthetic_persona_spec)
    home = tmp_path / "home"
    home.mkdir()
    args = {
        "--persona": str(paths["persona"]),
        "--cases": str(paths["cases"]),
        "--runs": str(paths["runs"]),
        "--grades": str(paths["grades"]),
        "--root": str(home),
        "--out": str(home / "judge" / "test"),
        "--set": "test",
    }
    flag, value = change
    args[flag] = {"OUTSIDE": str(tmp_path / "elsewhere"), "MISSING": str(tmp_path / "no.json")}.get(
        value, value
    )
    argv = ["build"] + [x for pair in args.items() for x in pair]
    assert judge.main(argv) == 2
    assert not (home / "judge" / "test" / judge.PLAN_FILE).exists()


def test_cli_collect_refuses_a_different_persona(tmp_path, synthetic_cases, synthetic_persona_spec):
    cases, runs, grades = _test_world(synthetic_cases, n=2)
    judge.build(cases, runs, grades, [], _config(tmp_path, synthetic_persona_spec))
    other = tmp_path / "other.json"
    other.write_text(json.dumps(dict(synthetic_persona_spec, version="other-2")), encoding="utf-8")
    raw = tmp_path / "raw"
    raw.mkdir()
    code = judge.main(
        [
            "collect",
            "--persona", str(other),
            "--root", str(tmp_path),
            "--plan", str(tmp_path / "judge" / "test"),
            "--raw", str(raw),
            "--out", str(tmp_path / "j.jsonl"),
            "--runs-out", str(tmp_path / "r.jsonl"),
        ]
    )  # fmt: skip
    assert code == 2


def test_cli_calibrate_prints_statistics(tmp_path, capsys, synthetic_cases, synthetic_persona_spec):
    plan, judged, labels = _calibration_home(tmp_path, synthetic_cases, synthetic_persona_spec)
    out = tmp_path / "calibration.json"
    code = judge.main(
        [
            "calibrate",
            "--judged", str(judged),
            "--labels", str(labels),
            "--plan", str(plan),
            "--out", str(out),
        ]
    )  # fmt: skip
    assert code == 5, "one label is unfilled"
    report = json.loads(capsys.readouterr().out)
    assert report == read_json(out)
    assert report["use"]["quality"] == "low"
