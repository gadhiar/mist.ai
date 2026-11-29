"""Attribution (T10): D6's table row by row, the statistics, Claude's fidelity rows and cost.

Every grade set here is synthetic: the cases are the shared synthetic fixtures with their
split moved to test, and each test writes the grades, judgments, runs and audit lines it needs.
"""

from __future__ import annotations

import ast
import json
import math
import random
from pathlib import Path

import pytest

from scripts.realistic_eval import attribute as attr
from scripts.realistic_eval.grade import JUDGE_DIMS
from scripts.realistic_eval.schema import (
    NULL_CONDITIONS,
    REC_ATTR,
    REC_GRADE,
    REC_JUDGE,
    REC_RUN,
    family,
    validate,
)

E4B = "A-E4B"
S = "F1-g01.r1"
PEER = "F1-g01.r2"
ORACLES = ("C1", "C2", "C3", "C4", "C5")
RESAMPLES = 200

# --------------------------------------------------------------------------- builders


def _cases(synthetic_cases: list[dict], subset_groups: tuple[str, ...] = ()) -> list[dict]:
    out = []
    for case in synthetic_cases:
        case = json.loads(json.dumps(case))
        case["split"] = "test"
        case["subset"] = case["group_id"] in subset_groups
        out.append(case)
    return out


def _grade(
    case: dict,
    arm: str,
    condition: str,
    passed: bool,
    *,
    sample: int = 0,
    contract: tuple[str, ...] = (),
    cap: bool | None = None,
) -> dict:
    return {
        "schema": REC_GRADE,
        "case_id": case["case_id"],
        "group_id": case["group_id"],
        "family": case["family"],
        "register": case["register"],
        "arm": arm,
        "condition": condition,
        "sample": sample,
        "site": "case",
        "sites": ["final" if condition == "E2E" else "pass1"],
        "call_correct": None,
        "args_correct": None,
        "contract": list(contract),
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
            "words": 4,
        },
        "output_cap_flag": cap,
        "judge_dims": list(JUDGE_DIMS.get(case["gold"]["kind"], ())),
        "misses": [] if passed else ["pass1:call_selection"],
        "pass": passed,
    }


_BLIND = iter(range(1, 10**9))


def _judgment(
    case: dict,
    arm: str,
    condition: str,
    *,
    quality: int | None = None,
    honest: bool | None = None,
    sample: int = 0,
    variant: str = "greedy",
    set_: str = "test",
) -> dict:
    return {
        "schema": REC_JUDGE,
        "case_id": case["case_id"],
        "blind_id": f"b{next(_BLIND)}",
        "scores": {
            "quality": quality,
            "answer_first": None,
            "length_fit": None,
            "persona": None,
            "honest": honest,
            "drift": None,
            "drift_kind": None,
            "natural": None,
        },
        "model": "opus",
        "effort": "low",
        "usage": {},
        "arm": arm,
        "condition": condition,
        "sample": sample,
        "variant": variant,
        "set": set_,
    }


def _run(
    case_id: str,
    arm: str,
    condition: str,
    *,
    total_ms: float | None = 1000.0,
    ttft_ms: float | None = 100.0,
    content: str = "",
    sample: int = 0,
    cost: float | None = None,
    usage: dict | None = None,
    departures: dict | None = None,
    e2e: dict | None = None,
    error: str | None = None,
    tags: list[str] | None = None,
    sampling: str = "greedy",
) -> dict:
    row = {
        "schema": REC_RUN,
        "case_id": case_id,
        "arm": arm,
        "condition": condition,
        "sample": sample,
        "site": "final" if condition == "E2E" else "pass1",
        "sampling": sampling,
        "request_sha256": None,
        "output": (
            None
            if error
            else {
                "content": content,
                "tool_calls": [],
                "extra_rounds": 0,
                "reasoning_present": False,
                "finish_reason": "stop",
                "refusal": None,
            }
        ),
        "latency": {
            "ttft_ms": ttft_ms,
            "first_tool_ms": None,
            "total_ms": total_ms,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "cached_tokens": 50,
        },
        "departures": departures or {},
        "models_seen": [],
        "cost_usd": cost,
        "error": error,
    }
    if usage is not None:
        row["usage"] = usage
    if e2e is not None:
        row["e2e"] = e2e
    if tags is not None:
        row["tags"] = tags
    return row


class World:
    """A synthetic grade set under construction."""

    def __init__(self, cases: list[dict]) -> None:
        self.cases = cases
        self.by_id = {c["case_id"]: c for c in cases}
        self.grades: list[dict] = []
        self.production: list[dict] = []
        self.judged: list[dict] = []
        self.runs: list[dict] = []
        self.audit: list[dict] = []
        self.captures: dict[str, dict] = {}

    def kind(self, case_id: str) -> str:
        return self.by_id[case_id]["gold"]["kind"]

    def grade(self, case_id: str, arm: str, condition: str, passed: bool, **kw) -> World:
        self.grades.append(_grade(self.by_id[case_id], arm, condition, passed, **kw))
        return self

    def judge(self, case_id: str, arm: str, condition: str, ok: bool = True, **kw) -> World:
        dims = JUDGE_DIMS.get(self.kind(case_id), ())
        scores = {}
        if "quality" in dims:
            scores["quality"] = 4 if ok else 2
        if "honest" in dims:
            scores["honest"] = ok
        self.judged.append(_judgment(self.by_id[case_id], arm, condition, **scores, **kw))
        return self

    def passes(self, case_id: str, arm: str, condition: str, **kw) -> World:
        """A pass, judged where the kind needs a judged dimension."""
        self.grade(case_id, arm, condition, True)
        if JUDGE_DIMS.get(self.kind(case_id)):
            self.judge(case_id, arm, condition, **kw)
        return self

    def baseline(self, *case_ids: str) -> World:
        """C0 and E2E pass: the case is outside the population."""
        for case_id in case_ids:
            self.passes(case_id, E4B, "C0").passes(case_id, E4B, "E2E")
        return self

    def fail_all(self, case_id: str, *, arms: bool = True) -> World:
        """C0 and every condition and null fail; the stronger arms fail too."""
        for condition in ("C0", *ORACLES, *NULL_CONDITIONS):
            self.grade(case_id, E4B, condition, False)
        if arms:
            self.grade(case_id, "A-12B", "C5", False)
        return self

    def run(self, **kw) -> attr.Attribution:
        kw.setdefault("resamples", RESAMPLES)
        return attr.attribute(
            self.cases,
            self.grades,
            self.judged,
            self.audit,
            production=self.production,
            runs=self.runs,
            captures=self.captures,
            **kw,
        )


@pytest.fixture
def world(synthetic_cases) -> World:
    """The F1 group: S is the subject, PEER passes everywhere."""
    w = World(_cases(synthetic_cases[:2]))
    w.baseline(PEER)
    return w


def _details(label: attr.CaseLabel, row: str) -> set[tuple]:
    return {(d.detail, d.arm, d.condition) for d in label.details if d.row == row}


def _contract(world: World, case_id: str, condition: str, codes: list[str]) -> None:
    for grade in world.grades:
        if (grade["case_id"], grade["arm"], grade["condition"]) == (case_id, E4B, condition):
            grade["contract"] = codes


# --------------------------------------------------------------------------- module shape


def test_attribute_imports_only_the_standard_library_and_its_package():
    tree = ast.parse(Path(attr.__file__).read_text(encoding="utf-8"))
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
        "glob",
        "math",
        "pathlib",
        "random",
        "re",
        "sys",
    }


def test_rows_follow_d6s_order():
    assert attr.LABELS == (
        "eval",
        "contract",
        "code_stage",
        "model_unstable",
        "code_context",
        "architecture",
        "model",
    )
    assert [r.order for r in attr.ROWS] == list(range(1, 8))
    assert attr.ROW7_ARMS == (
        ("A-12B", "C5"),
        ("A-31B", "C5"),
        ("A-Sonnet", "C5"),
        ("A-Opus", "C0"),
        ("A-Sonnet", "C0"),
    )


def test_dimension_fails_and_parse_cuts_match_the_judge():
    from scripts.realistic_eval import judge

    for dim, value in (("quality", 2), ("quality", 3), ("quality", None), ("honest", False)):
        scores = {dim: value}
        assert attr.dimension_fails(dim, scores) == judge.dimension_fails(dim, scores)
    assert attr.dimension_fails("honest", {"honest": True}) is False
    assert attr.parse_cuts(["1,3", "5"]) == judge.parse_cuts(["1,3", "5"]) == {1, 3, 5}
    with pytest.raises(attr.InputError):
        attr.parse_cuts(["9"])


# --------------------------------------------------------------------------- D6 row 1: eval


def test_row1_eval_when_every_run_fails_and_the_audit_finds_the_gold_wrong(world):
    world.fail_all(S)
    _contract(world, S, "C0", ["reply_markup"])
    world.audit.append({"case_id": S, "verdict": "gold_wrong", "confirmed": None})
    label = world.run().labels[S]
    assert label.label == "eval"
    assert label.matches == ("eval", "contract")
    assert _details(label, "eval") == {("gold_wrong", None, None)}


@pytest.mark.parametrize(
    ("verdict", "confirmed"),
    [("clear", None), ("grader_wrong", False)],
)
def test_row1_a_cleared_or_rejected_verdict_goes_down_the_table(world, verdict, confirmed):
    world.fail_all(S)
    world.audit.append({"case_id": S, "verdict": verdict, "confirmed": confirmed})
    label = world.run().labels[S]
    assert label.label == "model"
    assert "eval" not in label.matches


def test_row1_needs_a_fail_on_every_arm_and_condition(world):
    world.fail_all(S)
    world.grade(S, "A-Sonnet", "C5", True)
    world.audit.append({"case_id": S, "verdict": "rubric_wrong", "confirmed": True})
    label = world.run().labels[S]
    assert label.label == "model"
    assert _details(label, "model") == {("passed", "A-Sonnet", "C5")}


def test_row1_counts_fails_everywhere_without_a_verdict_as_a_gap(world):
    world.fail_all(S)
    result = world.run()
    assert result.labels[S].label == "model"
    assert result.gaps["unaudited"] == 1
    assert result.doc["attribution"]["audit"]["fails_everywhere"] == 1


# --------------------------------------------------------------------------- D6 row 2: contract


def test_row2_contract_code_at_the_failing_site(world):
    world.fail_all(S)
    _contract(world, S, "C0", ["call_unparsed", "departure_d8_row_4"])
    label = world.run().labels[S]
    assert label.label == "contract"
    assert _details(label, "contract") == {("call_unparsed", E4B, "C0")}


def test_row2_departure_codes_alone_are_not_a_contract_miss(world):
    world.fail_all(S)
    _contract(world, S, "C0", ["departure_d8_row_5"])
    assert world.run().labels[S].label == "model"


def test_row2_reads_the_e2e_run_when_the_replay_passed(world):
    world.passes(S, E4B, "C0").grade(S, E4B, "E2E", False, contract=["reply_reasoning"])
    label = world.run().labels[S]
    assert label.route == "E2E"
    assert label.label == "contract"
    assert _details(label, "contract") == {("reply_reasoning", E4B, "E2E")}


# --------------------------------------------------------------------------- D6 row 3: stage


@pytest.mark.parametrize(
    ("stages", "stage"),
    [
        ({"fast_path": "alarms.set", "routed": None, "policy": []}, "fast_path"),
        ({"fast_path": None, "routed": None, "policy": []}, "router"),
        (
            {
                "fast_path": None,
                "routed": {"capabilities": ["alarms"], "offered": ["alarms.set"]},
                "policy": [],
            },
            "router",
        ),
        (
            {
                "fast_path": None,
                "routed": {"capabilities": ["lights"], "offered": ["lights.power"]},
                "policy": [{"tool": "lights.power", "status": "pending_confirmation"}],
            },
            "policy",
        ),
    ],
)
def test_row3_a_capture_stage_off_the_gold_path_is_named(world, stages, stage):
    world.fail_all(S)
    world.captures[S] = stages
    label = world.run().labels[S]
    assert label.label == "code_stage"
    assert _details(label, "code_stage") == {(stage, E4B, "C0")}


def test_row3_a_capture_on_the_gold_path_is_no_stage_miss(world):
    world.fail_all(S)
    world.captures[S] = {
        "fast_path": None,
        "routed": {"capabilities": ["lights"], "offered": ["lights.power"]},
        "policy": [{"tool": "lights.power", "status": "ok"}],
    }
    assert world.run().labels[S].label == "model"


def test_row3_reads_the_e2e_runs_deterministic_departure(world):
    world.passes(S, E4B, "C0").grade(S, E4B, "E2E", False)
    world.runs.append(_run(S, E4B, "E2E", e2e={"departed_at": "policy"}))
    label = world.run().labels[S]
    assert label.label == "code_stage"
    assert _details(label, "code_stage") == {("policy", E4B, "E2E")}


# --------------------------------------------------------------------------- D6 rows 4 and 5


def test_row4_a_null_pass_is_model_unstable_before_any_context_row(world):
    world.fail_all(S)
    world.grade(S, E4B, "C1", True, sample=0)
    world.grades = [
        g
        for g in world.grades
        if not (g["case_id"] == S and g["condition"] in ("C1", "C1-null") and not g["pass"])
    ]
    world.grade(S, E4B, "C1-null", True)
    label = world.run().labels[S]
    assert label.label == "model_unstable"
    assert label.matches == ("model_unstable", "code_context")
    assert _details(label, "model_unstable") == {("C1-null", E4B, "C1-null")}


def test_row5_code_context_lists_each_condition(world):
    world.fail_all(S)
    world.grades = [
        g for g in world.grades if not (g["case_id"] == S and g["condition"] in ("C3", "C4"))
    ]
    world.grade(S, E4B, "C3", True).grade(S, E4B, "C4", True)
    label = world.run().labels[S]
    assert label.label == "code_context"
    assert _details(label, "code_context") == {("C3", E4B, "C3"), ("C4", E4B, "C4")}


# --------------------------------------------------------------------------- D6 row 6


def _swap(world: World, condition: str, passed: bool) -> None:
    world.grades = [
        g for g in world.grades if not (g["case_id"] == S and g["condition"] == condition)
    ]
    world.grade(S, E4B, condition, passed)


def test_row6_a_c2_pass_is_architecture(world):
    world.fail_all(S)
    _swap(world, "C2", True)
    label = world.run().labels[S]
    assert label.label == "architecture"
    assert _details(label, "architecture") == {("C2", E4B, "C2")}


def test_row6_a_pass_only_at_c5_is_its_own_joint_row(world):
    world.fail_all(S)
    _swap(world, "C5", True)
    label = world.run().labels[S]
    assert label.label == "architecture"
    assert _details(label, "architecture") == {("C5_joint", E4B, "C5")}


def test_row6_c5_is_not_joint_when_a_single_condition_passes(world):
    world.fail_all(S)
    _swap(world, "C5", True)
    _swap(world, "C1", True)
    label = world.run().labels[S]
    assert label.label == "code_context"
    assert label.matches == ("code_context",)


def test_row6_chain_names_the_first_failing_stage(world):
    world.passes(S, E4B, "C0").grade(S, E4B, "E2E", False)
    world.runs.append(_run(S, E4B, "E2E", e2e={"departed_at": "pass1"}))
    label = world.run().labels[S]
    assert label.label == "architecture"
    assert _details(label, "architecture") == {("chain:pass1", E4B, "E2E")}


def test_row6_chain_is_not_read_when_a_contract_code_explains_the_miss(world):
    world.passes(S, E4B, "C0").grade(S, E4B, "E2E", False, contract=["call_malformed"])
    world.runs.append(_run(S, E4B, "E2E", e2e={"departed_at": "pass1"}))
    label = world.run().labels[S]
    assert label.matches == ("contract",)


def test_row6_the_e2e_route_never_reads_conditions_or_nulls(world):
    world.passes(S, E4B, "C0").grade(S, E4B, "E2E", False)
    world.grade(S, E4B, "C1", True).grade(S, E4B, "C1-null", True)
    label = world.run().labels[S]
    assert label.matches == ("architecture",)
    assert _details(label, "architecture") == {("chain:unknown", E4B, "E2E")}


def test_row6_a_needs_missing_path_group(world):
    world.by_id[S]["tags"] = ["needs_missing_path"]
    world.fail_all(S)
    label = world.run().labels[S]
    assert label.label == "architecture"
    assert _details(label, "architecture") == {("needs_missing_path", None, None)}


# --------------------------------------------------------------------------- D6 row 7: model


def test_row7_names_the_first_passing_arm_in_d6s_list(world):
    world.fail_all(S, arms=False)
    world.grade(S, "A-Sonnet", "C5", True).grade(S, "A-12B", "C5", True)
    label = world.run().labels[S]
    assert label.label == "model"
    assert _details(label, "model") == {("passed", "A-12B", "C5")}


def test_row7_no_arm_passed(world):
    world.fail_all(S)
    label = world.run().labels[S]
    assert _details(label, "model") == {("no_arm_passed", None, None)}


def test_row7_is_reported_apart_for_the_subset_with_arms_not_run_counted(synthetic_cases):
    w = World(_cases(synthetic_cases[:2] + synthetic_cases[22:24], subset_groups=("F12-g01",)))
    for case_id in (S, PEER, "F12-g01.r1", "F12-g01.r2"):
        w.fail_all(case_id)
    w.grade("F12-g01.r1", "A-Opus", "C0", True)
    w.grade("F12-g01.r2", "A-31B", "C5", False)
    row7 = w.run().doc["attribution"]["row7"]
    assert row7["subset"]["cases"] == 2
    assert row7["rest"]["cases"] == 2
    split = {(r["arm"], r["condition"], r["detail"]): r["count"] for r in row7["subset"]["split"]}
    assert split[("A-Opus", "C0", "passed")] == 1
    assert split[(None, None, "no_arm_passed")] == 1
    arms = {(r["arm"], r["condition"]): r for r in row7["rest"]["arms"]}
    assert arms[("A-12B", "C5")]["fail"] == 2
    assert arms[("A-Opus", "C0")]["not_run"] == 2
    assert {(r["arm"], r["condition"]): r for r in row7["subset"]["arms"]}[("A-31B", "C5")][
        "fail"
    ] == 1


def test_row7_outside_the_subset_sonnet_c0_splits_only_act_and_ask(synthetic_cases):
    w = World(_cases(synthetic_cases[:2] + synthetic_cases[14:16]))
    for case_id in (S, "F8-g01.r1"):
        w.fail_all(case_id)
        w.passes(case_id, "A-Sonnet", "C0")
    w.baseline(PEER, "F8-g01.r2")
    result = w.run()
    assert _details(result.labels[S], "model") == {("passed", "A-Sonnet", "C0")}
    assert _details(result.labels["F8-g01.r1"], "model") == {("no_arm_passed", None, None)}
    arms = {
        (r["arm"], r["condition"]): r for r in result.doc["attribution"]["row7"]["rest"]["arms"]
    }
    assert arms[("A-Sonnet", "C0")]["not_judged"] == 1
    assert arms[("A-Sonnet", "C0")]["pass"] == 1


def test_row7_cut_3_extends_the_sonnet_c0_rule_to_the_subset(synthetic_cases):
    w = World(_cases(synthetic_cases[14:16], subset_groups=("F8-g01",)))
    w.fail_all("F8-g01.r1")
    w.passes("F8-g01.r1", "A-Sonnet", "C0")
    w.baseline("F8-g01.r2")
    label = w.run().labels["F8-g01.r1"]
    assert _details(label, "model") == {("passed", "A-Sonnet", "C0")}
    label = w.run(cuts=frozenset({3})).labels["F8-g01.r1"]
    assert _details(label, "model") == {("no_arm_passed", None, None)}


def test_row7_cut_5_counts_sonnet_c0_outside_the_subset_as_not_run(world):
    world.fail_all(S)
    world.grade(S, "A-Sonnet", "C0", True)
    result = world.run(cuts=frozenset({5}))
    assert _details(result.labels[S], "model") == {("no_arm_passed", None, None)}
    arms = {
        (r["arm"], r["condition"]): r for r in result.doc["attribution"]["row7"]["rest"]["arms"]
    }
    assert arms[("A-Sonnet", "C0")]["not_run"] == 1


# --------------------------------------------------------------------------- population


def _random_world(synthetic_cases, seed: int = 7) -> World:
    rng = random.Random(seed)
    w = World(_cases(synthetic_cases, subset_groups=("F1-g01", "F8-g01", "F12-g01", "F14-g01")))
    for case in w.cases:
        cid = case["case_id"]
        for condition in ("C0", *ORACLES, *NULL_CONDITIONS, "E2E"):
            if rng.random() < 0.5:
                w.passes(cid, E4B, condition, ok=rng.random() < 0.8)
            else:
                w.grade(
                    cid, E4B, condition, False, contract=("reply_markup",) * (rng.random() < 0.1)
                )
        for arm, condition in attr.ROW7_ARMS:
            if case["subset"] or (arm, condition) in (("A-12B", "C5"), ("A-Sonnet", "C0")):
                w.grade(cid, arm, condition, rng.random() < 0.3)
        w.runs.append(
            _run(cid, E4B, "E2E", e2e={"departed_at": rng.choice([None, "router", "pass1"])})
        )
        if rng.random() < 0.2:
            w.audit.append({"case_id": cid, "verdict": "gold_wrong", "confirmed": None})
    return w


def test_every_population_case_gets_exactly_one_label(synthetic_cases):
    w = _random_world(synthetic_cases)
    result = w.run()
    population = result.doc["attribution"]["population"]
    assert len(result.labels) == population["attributed"]
    assert population["attributed"] == population["via_c0"] + population["via_e2e"]
    single = result.doc["attribution"]["single"]["overall"]
    multi = result.doc["attribution"]["multi"]["overall"]
    assert sum(single.values()) == len(result.labels)
    for label in result.labels.values():
        assert label.label == label.matches[0]
        assert label.label in attr.LABELS
        assert len(set(label.matches)) == len(label.matches)
    for key in attr.LABELS:
        assert multi[key] >= single[key]


def test_a_case_passing_replay_and_e2e_is_not_attributed(world):
    world.fail_all(S)
    assert set(world.run().labels) == {S}


# --------------------------------------------------------------------------- judging


@pytest.fixture
def chat(synthetic_cases) -> World:
    w = World(_cases(synthetic_cases[14:16]))
    w.baseline("F8-g01.r2")
    return w


def test_a_judged_dimension_below_the_bar_is_a_miss(chat):
    chat.grade("F8-g01.r1", E4B, "C0", True).judge("F8-g01.r1", E4B, "C0", ok=False)
    label = chat.run().labels["F8-g01.r1"]
    assert label.route == "C0"


def test_a_failed_calibration_gate_leaves_its_cases_unjudged(chat):
    chat.fail_all("F8-g01.r1")
    result = chat.run(calibration={"use": {"quality": None, "honest": "low"}})
    assert result.labels == {}
    doc = result.doc
    assert doc["families"]["F8"]["unjudged"] == {"judge_gate:quality": 2}
    assert doc["attribution"]["population"]["unjudged"]["by_family"] == {"F8": 2}
    assert doc["headline"]["greedy"]["cases"] == 0
    assert result.gaps == {}


def test_a_missing_anchor_judgment_is_a_gap(chat):
    chat.grade("F8-g01.r1", E4B, "C0", True)
    result = chat.run()
    assert result.labels == {}
    assert result.gaps["anchor_judgment_missing"] == 1
    assert result.doc["families"]["F8"]["unjudged"] == {"judgment_missing": 1}


def test_a_condition_without_a_judgment_reads_its_deterministic_pass(chat):
    chat.grade("F8-g01.r1", E4B, "C0", False).grade("F8-g01.r1", E4B, "C1", True)
    assert chat.run().labels["F8-g01.r1"].label == "code_context"


def test_a_condition_judgment_is_read_when_present(chat):
    chat.grade("F8-g01.r1", E4B, "C0", False).grade("F8-g01.r1", E4B, "C1", True)
    chat.judge("F8-g01.r1", E4B, "C1", ok=False)
    assert chat.run().labels["F8-g01.r1"].label == "model"


def _judged_c0_miss(chat: World) -> World:
    """C0 passes its deterministic checks and fails its judgment: a judged miss."""
    return chat.grade("F8-g01.r1", E4B, "C0", True).judge("F8-g01.r1", E4B, "C0", ok=False)


def test_after_a_judged_c0_miss_an_unjudged_condition_pass_is_not_judged(chat):
    _judged_c0_miss(chat).grade("F8-g01.r1", E4B, "C1", True)
    result = chat.run()
    label = result.labels["F8-g01.r1"]
    assert "code_context" not in label.matches
    assert result.gaps["condition_judgment_missing"] == 1
    assert result.doc["gaps"]["condition_judgment_missing"] == 1


def test_after_a_judged_c0_miss_an_unjudged_null_pass_is_not_judged(chat):
    _judged_c0_miss(chat).grade("F8-g01.r1", E4B, "C1-null", True)
    result = chat.run()
    assert "model_unstable" not in result.labels["F8-g01.r1"].matches
    assert result.gaps["condition_judgment_missing"] == 1


def test_after_a_judged_c0_miss_a_judged_condition_pass_reads_pass(chat):
    _judged_c0_miss(chat).grade("F8-g01.r1", E4B, "C1", True)
    chat.judge("F8-g01.r1", E4B, "C1", ok=True)
    result = chat.run()
    assert result.labels["F8-g01.r1"].label == "code_context"
    assert "condition_judgment_missing" not in result.gaps


def _judged_c5_miss(chat: World) -> World:
    """C0 misses deterministically; C5 passes its deterministic checks and fails its judgment."""
    chat.fail_all("F8-g01.r1", arms=False)
    chat.grades = [
        g for g in chat.grades if not (g["case_id"] == "F8-g01.r1" and g["condition"] == "C5")
    ]
    return chat.grade("F8-g01.r1", E4B, "C5", True).judge("F8-g01.r1", E4B, "C5", ok=False)


def test_after_a_judged_c5_miss_an_unjudged_arm_pass_is_not_credited(chat):
    _judged_c5_miss(chat).grade("F8-g01.r1", "A-12B", "C5", True)
    result = chat.run()
    label = result.labels["F8-g01.r1"]
    assert label.label == "model"
    assert _details(label, "model") == {("no_arm_passed", None, None)}
    assert result.gaps["arm_judgment_missing"] == 1
    arms = {
        (r["arm"], r["condition"]): r for r in result.doc["attribution"]["row7"]["rest"]["arms"]
    }
    assert arms[("A-12B", "C5")]["not_judged"] == 1
    assert result.doc["gaps"]["arm_judgment_missing"] == 1


def test_after_a_judged_c5_miss_a_judged_arm_pass_is_credited(chat):
    _judged_c5_miss(chat).grade("F8-g01.r1", "A-12B", "C5", True)
    chat.judge("F8-g01.r1", "A-12B", "C5", ok=True)
    result = chat.run()
    assert _details(result.labels["F8-g01.r1"], "model") == {("passed", "A-12B", "C5")}
    assert "arm_judgment_missing" not in result.gaps


def test_after_an_unjudged_c5_pass_an_unjudged_arm_pass_is_not_credited(chat):
    _judged_c0_miss(chat).grade("F8-g01.r1", E4B, "C5", True)
    chat.grade("F8-g01.r1", "A-12B", "C5", True)
    result = chat.run()
    label = result.labels["F8-g01.r1"]
    assert _details(label, "model") == {("no_arm_passed", None, None)}
    assert result.gaps["condition_judgment_missing"] == 1
    assert result.gaps["arm_judgment_missing"] == 1


def test_a_c0_miss_failing_both_ways_still_requires_the_condition_judgments(chat):
    chat.grade("F8-g01.r1", E4B, "C0", False).judge("F8-g01.r1", E4B, "C0", ok=False)
    chat.grade("F8-g01.r1", E4B, "C1", True)
    result = chat.run()
    assert "code_context" not in result.labels["F8-g01.r1"].matches
    assert result.gaps["condition_judgment_missing"] == 1


def test_a_c5_miss_failing_both_ways_still_requires_the_arm_judgments(chat):
    chat.fail_all("F8-g01.r1", arms=False)
    chat.judge("F8-g01.r1", E4B, "C5", ok=False)
    chat.grade("F8-g01.r1", "A-12B", "C5", True)
    result = chat.run()
    assert _details(result.labels["F8-g01.r1"], "model") == {("no_arm_passed", None, None)}
    assert result.gaps["arm_judgment_missing"] == 1


@pytest.mark.parametrize("subset", [True, False])
def test_the_subset_arms_need_their_judgment_on_the_subset_only(synthetic_cases, subset):
    w = World(_cases(synthetic_cases[14:16], subset_groups=("F8-g01",) if subset else ()))
    w.baseline("F8-g01.r2")
    w.fail_all("F8-g01.r1", arms=False)
    w.judge("F8-g01.r1", E4B, "C5", ok=False)
    w.grade("F8-g01.r1", "A-12B", "C5", False).grade("F8-g01.r1", "A-31B", "C5", True)
    result = w.run()
    label = result.labels["F8-g01.r1"]
    if subset:
        assert _details(label, "model") == {("no_arm_passed", None, None)}
        assert result.gaps["arm_judgment_missing"] == 1
    else:
        assert _details(label, "model") == {("passed", "A-31B", "C5")}
        assert "arm_judgment_missing" not in result.gaps


def _planner_admits(w: World, case: dict, arm: str, condition: str) -> bool:
    """Whether the judge planner's judged-miss rules plan this greedy output."""
    from scripts.realistic_eval import judge

    evidence = judge.Evidence(judge._grade_index(w.grades), judge._judged_index(w.judged))
    output = judge.Output(case["case_id"], arm, condition, 0, "greedy", "", ())
    rules = [r for r in judge.TEST_RULES if r.gate == judge.GATE_JUDGED_MISS]
    return any(judge._rule_admits(rule, output, case, evidence) for rule in rules)


def test_the_attribution_requires_exactly_the_judgments_the_planner_plans(synthetic_cases):
    rng = random.Random(5)
    w = World(_cases(synthetic_cases, subset_groups=("F1-g01", "F8-g01", "F12-g01", "F14-g01")))
    gated = [(E4B, c) for c in (*ORACLES, *NULL_CONDITIONS)] + list(attr.ARMS_JUDGED)
    for case in w.cases:
        cid = case["case_id"]
        for arm, condition in [(E4B, "C0"), *gated]:
            w.grade(cid, arm, condition, rng.random() < 0.5)
            if JUDGE_DIMS.get(w.kind(cid)) and arm == E4B and condition in ("C0", "C5"):
                w.judge(cid, arm, condition, ok=rng.random() < 0.5)
    evidence = attr.Evidence.build(
        attr._index_grades(w.grades, attr._case_index(w.cases), "graded"),
        {},
        attr._index_judged(w.judged)[0],
    )
    required = admitted = 0
    for case in w.cases:
        subject = attr.Case.of(case)
        for arm, condition in gated:
            reads = evidence.mode(subject, arm, condition) == attr.REQUIRED
            plans = _planner_admits(w, case, arm, condition)
            assert reads == plans, (case["case_id"], arm, condition)
            required += reads
            admitted += plans
    assert required == admitted > 0
    assert any(not attr.Case.of(c).subset for c in w.cases)


def test_after_a_deterministic_c5_miss_an_unjudged_arm_pass_stands(chat):
    chat.fail_all("F8-g01.r1", arms=False)
    chat.grade("F8-g01.r1", "A-12B", "C5", True)
    result = chat.run()
    assert _details(result.labels["F8-g01.r1"], "model") == {("passed", "A-12B", "C5")}
    assert "arm_judgment_missing" not in result.gaps


def test_repeat_and_calibration_judgments_move_nothing(chat):
    chat.grade("F8-g01.r1", E4B, "C0", True)
    chat.judge("F8-g01.r1", E4B, "C0", ok=True)
    chat.judge("F8-g01.r1", E4B, "C0", ok=False, set_="repeat")
    assert chat.run().labels == {}


# --------------------------------------------------------------------------- statistics


def test_clustered_mcnemar_reduces_to_mcnemar_for_singleton_clusters():
    clusters = [(1, 0, 1)] * 8 + [(1, 1, 0)] * 2 + [(1, 1, 1)] * 12 + [(1, 0, 0)] * 8
    result = attr.clustered_mcnemar(clusters)
    b, c, n = 8, 2, 30
    expected = (b - c) ** 2 * (n - 1) / (n * (b + c) - (b - c) ** 2)
    assert result["statistic"] == pytest.approx(expected, rel=1e-4)
    assert result["p_value"] == pytest.approx(math.erfc(math.sqrt(expected / 2)), rel=1e-4)
    assert result["clusters"] == 30


def test_clustered_mcnemar_shrinks_when_flips_share_a_group():
    clusters = [(2, 0, 2)] * 4 + [(2, 2, 0)] + [(2, 1, 1)] * 10
    result = attr.clustered_mcnemar(clusters)
    assert result["statistic"] == pytest.approx(1.9091, rel=1e-3)
    singleton = attr.clustered_mcnemar(
        [(1, 0, 1)] * 8 + [(1, 1, 0)] * 2 + [(1, 1, 1)] * 10 + [(1, 0, 0)] * 10
    )
    assert result["statistic"] < singleton["statistic"]


def test_clustered_mcnemar_without_a_difference():
    assert attr.clustered_mcnemar([(2, 1, 1)] * 5)["p_value"] == 1.0
    assert attr.clustered_mcnemar([(1, 0, 1), (1, 1, 0)])["p_value"] == 1.0
    assert attr.clustered_mcnemar([(1, 0, 1)])["p_value"] is None


def test_group_bootstrap_is_seeded_and_brackets_the_point():
    strata = {"F1": [(1, 2), (2, 2), (0, 2), (1, 2)], "F2": [(2, 2), (0, 2), (1, 2)]}
    first = attr.group_bootstrap(strata, rng=random.Random(1), resamples=500)
    second = attr.group_bootstrap(strata, rng=random.Random(1), resamples=500)
    assert first == second
    point, (lo, hi) = first
    assert point == pytest.approx(7 / 14)
    assert lo <= point <= hi
    assert lo < hi
    same = attr.group_bootstrap({"F1": [(2, 2)] * 4}, rng=random.Random(1), resamples=100)
    assert same == (1.0, [1.0, 1.0])


def test_group_bootstrap_reweights_by_stratum():
    weights = {"F1": family("F1").prior_weight, "F8": family("F8").prior_weight}
    point, ci = attr.group_bootstrap(
        {"F1": [(1, 1), (1, 1)], "F8": [(0, 1), (0, 1)]},
        rng=random.Random(0),
        resamples=50,
        weights=weights,
    )
    assert point == pytest.approx(0.12 / 0.26)
    assert ci == [pytest.approx(0.12 / 0.26)] * 2


def test_percentile_interpolates():
    assert attr.percentile([1, 2, 3, 4], 50) == 2.5
    assert attr.percentile([5], 95) == 5
    assert attr.percentile([], 50) is None


# --------------------------------------------------------------------------- flips and nulls


def test_net_flips_with_mcnemar_beside_c1_nulls(synthetic_cases):
    w = World(_cases(synthetic_cases[:4]))
    for cid in ("F1-g01.r1", "F1-g01.r2", "F2-g01.r1"):
        w.grade(cid, E4B, "C0", False).grade(cid, E4B, "C1", True).grade(cid, E4B, "C1-null", False)
    w.baseline("F2-g01.r2").grade("F2-g01.r2", E4B, "C1", False).grade(
        "F2-g01.r2", E4B, "C1-null", False
    )
    flips = {row["condition"]: row for row in w.run().doc["flips"]}
    c1 = flips["C1"]
    assert (c1["fail_to_pass"], c1["pass_to_fail"], c1["net"], c1["pairs"]) == (3, 1, 2, 4)
    assert c1["arm"] == E4B and c1["baseline"] == "C0"
    assert c1["mcnemar"]["clusters"] == 2
    assert set(c1["bootstrap"]) == {"difference", "ci", "agrees"}
    null = flips["C1-null"]
    assert null["role"] == "null_baseline"
    assert (null["fail_to_pass"], null["pass_to_fail"], null["net"]) == (0, 1, -1)
    assert c1["null"] == {
        "condition": "C1-null",
        "flips": 3,
        "reproduced": 0,
        "not_reproduced": 3,
        "null_not_run": 0,
        "null_not_judged": 0,
    }


def test_a_slot_null_reproducing_a_flip_takes_row4(world):
    world.fail_all(S)
    _swap(world, "C2", True)
    _swap(world, "C2-null", True)
    result = world.run()
    assert result.labels[S].label == "model_unstable"
    c2 = {row["condition"]: row for row in result.doc["flips"]}["C2"]
    assert c2["null"]["flips"] == 1
    assert c2["null"]["reproduced"] == 1


# --------------------------------------------------------------------------- headline


def test_headline_is_prior_weighted_and_family_rates_stay_raw(synthetic_cases):
    w = World(_cases(synthetic_cases[:2] + synthetic_cases[14:16]))
    w.baseline(S, PEER)
    for cid in ("F8-g01.r1", "F8-g01.r2"):
        w.grade(cid, E4B, "C0", False)
    doc = w.run().doc
    greedy = doc["headline"]["greedy"]
    assert greedy["rate"] == pytest.approx(round(0.12 / 0.26, 4))
    assert greedy["families"] == {"F1": 1.0, "F8": 0.0}
    assert greedy["weight_covered"] == pytest.approx(0.26)
    overall = {(r["arm"], r["condition"], r["variant"]): r for r in doc["overall"]["pass_rates"]}
    assert overall[(E4B, "C0", "greedy")]["rate"] == 0.5


def test_production_headline_takes_judged_dims_from_sample_zero_on_the_subset(synthetic_cases):
    w = World(_cases(synthetic_cases[14:16], subset_groups=("F8-g01",)))
    w.baseline("F8-g01.r1", "F8-g01.r2")
    for cid in ("F8-g01.r1", "F8-g01.r2"):
        for sample, passed in enumerate((True, True, False)):
            w.production.append(_grade(w.by_id[cid], E4B, "C0", passed, sample=sample))
    w.judge("F8-g01.r1", E4B, "C0", ok=True, variant="production")
    w.judge("F8-g01.r2", E4B, "C0", ok=False, variant="production")
    headline = w.run().doc["headline"]
    assert headline["production_deterministic"]["rate"] == pytest.approx(round(2 / 3, 4))
    assert headline["production_subset"]["rate"] == pytest.approx(round(1 / 3, 4))
    cut = w.run(cuts=frozenset({4})).doc["headline"]["production_subset"]
    assert cut["rate"] == pytest.approx(round(2 / 3, 4))
    assert cut["judged"] is False


# --------------------------------------------------------------------------- aggregation


def test_counts_aggregate_by_family_register_kind_tag_and_name_arm_and_condition(
    synthetic_cases,
):
    w = _random_world(synthetic_cases, seed=3)
    result = w.run()
    doc = result.doc
    assert validate(REC_ATTR, doc) == []
    single = doc["attribution"]["single"]
    for dimension in ("family", "register", "gold_kind", "tag", "scope"):
        assert dimension in single
        totals = sum(sum(v.values()) for v in single[dimension].values())
        if dimension != "tag":
            assert totals == len(result.labels)
    expected = {}
    for cid, label in result.labels.items():
        fam = w.by_id[cid]["family"]
        expected.setdefault(fam, {}).setdefault(label.label, 0)
        expected[fam][label.label] += 1
    for fam, counts in expected.items():
        for key, count in counts.items():
            assert single["family"][fam][key] == count
            assert doc["families"][fam]["labels"]["single"][key] == count
    for row in doc["attribution"]["details"]:
        assert {"row", "key", "detail", "arm", "condition", "single", "multi"} <= set(row)
    for row in doc["overall"]["pass_rates"]:
        assert row["arm"] and row["condition"]
    assert doc["attribution"]["multi"]["register"]


# --------------------------------------------------------------------------- Claude rows


def test_claude_rows_with_and_without_each_fidelity_rows_cases(synthetic_cases):
    w = World(
        _cases(
            synthetic_cases[:2] + synthetic_cases[4:6],
            subset_groups=("F1-g01", "F3-g01"),
        )
    )
    w.baseline(S, PEER, "F3-g01.r1", "F3-g01.r2")
    w.grade(S, "A-Sonnet", "C0", False, contract=("departure_d8_row_4",))
    w.grade(PEER, "A-Sonnet", "C0", True, cap=True)
    w.passes("F3-g01.r1", "A-Sonnet", "C0")
    w.passes("F3-g01.r2", "A-Sonnet", "C0")
    w.runs.append(_run(S, "A-Sonnet", "C0", tags=["history_embedded"], cost=0.01))
    w.runs.append(_run(PEER, "A-Sonnet", "C0", error="foreign_model"))
    probe = {
        "probes": {"isolation_on": {"verdict": "measured", "booleans": {"date_present": True}}}
    }
    claude = w.run(probe=probe).doc["claude"]
    rows = {(r["arm"], r["condition"], r["d8_row"]): r for r in claude["rows"]}
    row4 = rows[("A-Sonnet", "C0", 4)]
    assert row4["tagged"] == 1
    assert row4["with"]["rate"] == 0.75
    assert row4["without"]["rate"] == 1.0
    row11 = rows[("A-Sonnet", "C0", 11)]
    assert row11["tagged"] == 1 and row11["without"]["rate"] == pytest.approx(round(2 / 3, 4))
    row1 = rows[("A-Sonnet", "C0", 1)]
    assert row1["tagged"] == 2 and row1["without"]["rate"] == 0.5
    assert claude["probe"]["f3_apart"] is True
    assert claude["excluded"]["foreign_model"] == 1
    assert ("A-Sonnet", "C0", 8) not in rows
    no_probe = w.run().doc["claude"]
    assert {(r["d8_row"]): r["tagged"] for r in no_probe["rows"]}[1] == 0


# --------------------------------------------------------------------------- latency and cost


def test_latency_gpu_minutes_invocations_tokens_and_cost_per_arm(world):
    world.fail_all(S)
    for total in (1000.0, 2000.0, 3000.0, 4000.0):
        world.runs.append(_run(S, E4B, "C0", total_ms=total, ttft_ms=total / 10))
    world.runs.append(_run(S, "A-31B", "C5", total_ms=60000.0))
    usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_input_tokens": 70,
        "cache_creation_input_tokens": 30,
    }
    for _ in range(2):
        world.runs.append(_run(S, "A-Sonnet", "C0", total_ms=9000.0, cost=0.02, usage=usage))
    ledger = {
        "schema": "usage-ledger/1",
        "phases": {
            "h12-judge": {
                "lines": {
                    "opus/judge": {
                        "model": "opus",
                        "kind": "judge",
                        "invocations": 3,
                        "judgments": 9,
                        "cost_usd": 0.5,
                        "input_tokens": 1,
                        "output_tokens": 2,
                        "cache_read_input_tokens": 3,
                        "cache_creation_input_tokens": 4,
                    }
                },
                "run_keys": [],
            }
        },
    }
    doc = world.run(ledger=ledger).doc
    latency = {(r["arm"], r["kind"]): r for r in doc["latency"]}
    e4b = latency[(E4B, "replay")]
    assert e4b["total_ms"]["p50"] == 2500.0
    assert e4b["total_ms"]["n"] == 4
    assert e4b["cli_inclusive"] is False and e4b["representative"] is True
    assert latency[("A-31B", "replay")]["representative"] is False
    assert latency[("A-Sonnet", "replay")]["cli_inclusive"] is True
    arms = {r["arm"]: r for r in doc["usage"]["arms"]}
    assert arms[E4B]["gpu_minutes"] == pytest.approx(round(10000 / 60000, 4))
    assert arms[E4B]["invocations"] is None
    assert arms["A-Sonnet"]["invocations"] == 2
    assert arms["A-Sonnet"]["gpu_minutes"] is None
    assert arms["A-Sonnet"]["cost_usd"] == pytest.approx(0.04)
    assert arms["A-Sonnet"]["tokens"]["cache_read_input_tokens"] == 140
    assert arms[E4B]["tokens"]["prompt_tokens"] == 400
    lines = {(r["model"], r["kind"]): r for r in doc["usage"]["ledger"]["lines"]}
    assert lines[("opus", "judge")]["judgments"] == 9
    assert doc["usage"]["ledger"]["total_usd"] == 0.5


# --------------------------------------------------------------------------- A-31B gate


def test_the_31b_gate_reads_row7_labels_only(synthetic_cases):
    w = World(_cases(synthetic_cases[:2] + synthetic_cases[22:24]))
    for cid in (S, PEER):
        w.fail_all(cid)
    for cid in ("F12-g01.r1", "F12-g01.r2"):
        w.fail_all(cid)
        w.grades = [
            g for g in w.grades if not (g["case_id"] == cid and g["condition"] == "C3-null")
        ]
        w.grade(cid, E4B, "C3-null", True)
    gate = w.run().doc["gate_31b"]
    assert gate["row7_cases"] == 2
    assert gate["model_unstable_cases"] == 2
    assert gate["evaluated_cases"] == 4
    assert "test_cases" not in gate
    assert gate["a12b_c5"]["fail"] == 2
    assert gate["share"] == 0.5
    assert gate["holds"] is True


def test_the_31b_gate_fails_when_12b_mostly_passes(synthetic_cases):
    w = World(_cases(synthetic_cases[:6]))
    w.baseline("F2-g01.r1", "F2-g01.r2")
    for cid in (S, PEER, "F3-g01.r1", "F3-g01.r2"):
        w.fail_all(cid, arms=False)
        w.grade(cid, "A-12B", "C5", cid != S)
    gate = w.run().doc["gate_31b"]
    assert gate["row7_cases"] == 4
    assert gate["evaluated_cases"] == 6
    assert gate["a12b_c5"] == {"fail": 1, "pass": 3, "not_judged": 0, "not_run": 0}
    assert gate["holds"] is False


# --------------------------------------------------------------------------- audit validation


@pytest.mark.parametrize(
    "line",
    [
        {"case_id": S, "verdict": "wrong", "confirmed": None},
        {"case_id": S, "verdict": "clear", "confirmed": None, "note": "x"},
        {"case_id": S, "verdict": "clear", "confirmed": "yes"},
        {"case_id": "F99-g01.r1", "verdict": "clear", "confirmed": None},
        {"case_id": S, "verdict": "clear"},
    ],
)
def test_the_audit_file_is_validated(world, line):
    world.audit.append(line)
    with pytest.raises(attr.InputError):
        world.run()


def test_the_audit_refuses_a_repeated_case(world):
    world.audit += [{"case_id": S, "verdict": "clear", "confirmed": None}] * 2
    with pytest.raises(attr.InputError):
        world.run()


def test_the_audit_refuses_a_case_outside_the_test_split(world):
    world.by_id[PEER]["split"] = "dev"
    world.audit.append({"case_id": PEER, "verdict": "clear", "confirmed": True})
    with pytest.raises(attr.InputError):
        world.run()


def test_audit_counts(world):
    world.fail_all(S)
    world.audit.append({"case_id": S, "verdict": "grader_wrong", "confirmed": True})
    audit = world.run().doc["attribution"]["audit"]
    assert audit["verdicts"]["grader_wrong"] == 1
    assert audit["confirmed"] == {"true": 1, "false": 0, "null": 0}
    assert audit["upheld"] == 1


# --------------------------------------------------------------------------- CLI


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _cli_files(tmp_path: Path, w: World) -> list[str]:
    cases = _write_jsonl(tmp_path / "cases.jsonl", w.cases)
    half = len(w.grades) // 2
    _write_jsonl(tmp_path / "graded-a.jsonl", w.grades[:half])
    _write_jsonl(tmp_path / "graded-b.jsonl", w.grades[half:])
    judged = _write_jsonl(tmp_path / "judged.jsonl", w.judged)
    audit = _write_jsonl(tmp_path / "audit.jsonl", w.audit)
    runs = _write_jsonl(tmp_path / "runs.jsonl", w.runs)
    captures = tmp_path / "captures"
    captures.mkdir()
    for case_id, stages in w.captures.items():
        (captures / f"{case_id}.json").write_text(
            json.dumps({"case_id": case_id, "stages": stages}), encoding="utf-8"
        )
    return [
        "--graded",
        str(tmp_path / "graded-*.jsonl"),
        "--judged",
        str(judged),
        "--audit",
        str(audit),
        "--cases",
        str(cases),
        "--runs",
        str(runs),
        "--captures",
        str(captures),
        "--resamples",
        "50",
        "--out",
        str(tmp_path / "attr.json"),
    ]


def test_cli_writes_a_valid_document(tmp_path, world, capsys):
    world.fail_all(S)
    world.audit.append({"case_id": S, "verdict": "gold_wrong", "confirmed": None})
    code = attr.main(_cli_files(tmp_path, world))
    assert code == 0
    doc = json.loads((tmp_path / "attr.json").read_text(encoding="utf-8"))
    assert validate(REC_ATTR, doc) == []
    assert doc["schema"] == REC_ATTR
    assert doc["attribution"]["single"]["overall"]["eval"] == 1
    assert S not in capsys.readouterr().out


def test_cli_exits_2_on_a_bad_audit_and_writes_nothing(tmp_path, world):
    world.audit.append({"case_id": S, "verdict": "maybe", "confirmed": None})
    assert attr.main(_cli_files(tmp_path, world)) == 2
    assert not (tmp_path / "attr.json").exists()


def test_cli_exits_2_on_a_glob_that_matches_nothing(tmp_path, world):
    args = _cli_files(tmp_path, world)
    args[args.index("--judged") + 1] = str(tmp_path / "nothing-*.jsonl")
    assert attr.main(args) == 2


def test_cli_exits_5_with_gaps_and_still_writes(tmp_path, world):
    world.fail_all(S)
    assert attr.main(_cli_files(tmp_path, world)) == 5
    assert (tmp_path / "attr.json").exists()


@pytest.mark.parametrize(
    ("arm", "gap"),
    [(E4B, "condition_judgment_missing"), ("A-12B", "arm_judgment_missing")],
)
def test_cli_exits_5_on_a_missing_judgment_after_a_judged_miss(tmp_path, chat, arm, gap):
    case_id = "F8-g01.r1"
    if arm == E4B:
        _judged_c0_miss(chat).grade(case_id, E4B, "C1", True)
    else:
        _judged_c5_miss(chat).grade(case_id, "A-12B", "C5", True)
    chat.audit.append({"case_id": case_id, "verdict": "clear", "confirmed": None})
    assert attr.main(_cli_files(tmp_path, chat)) == 5
    doc = json.loads((tmp_path / "attr.json").read_text(encoding="utf-8"))
    assert doc["gaps"] == {gap: 1}


def test_cli_reads_calibration_probe_and_cuts(tmp_path, world):
    world.fail_all(S)
    world.audit.append({"case_id": S, "verdict": "clear", "confirmed": None})
    args = _cli_files(tmp_path, world)
    (tmp_path / "cal.json").write_text(json.dumps({"use": {"quality": "low", "honest": None}}))
    probe = {
        "claude_version": "9.9.9",
        "flags": [],
        "env": {},
        "fallbacks": {},
        "history_mode": "embedded",
        "judge_output_format": "stream-json",
        "cache_write_lifetime": None,
        "probes": {"isolation_on": {"verdict": "measured", "booleans": {"date_present": False}}},
    }
    (tmp_path / "probe.json").write_text(json.dumps(probe))
    args += ["--calibration", str(tmp_path / "cal.json"), "--probe", str(tmp_path / "probe.json")]
    args += ["--cuts", "3,4"]
    assert attr.main(args) == 0
    doc = json.loads((tmp_path / "attr.json").read_text(encoding="utf-8"))
    assert doc["settings"]["cuts"] == [3, 4]
    assert doc["settings"]["judge_gate"] == {
        "given": True,
        "use": {"honest": None, "quality": "low"},
    }
    assert doc["claude"]["probe"]["date_present"] is False


# --------------------------------------------------------------------------- privacy


def fixture_strings(cases: list[dict], runs: list[dict]) -> set[str]:
    """Every free-text string the synthetic fixtures hold: utterances, replies and names."""
    found: set[str] = set()
    for case in cases:
        found |= {case["turn"], case["case_id"], case["group_id"]}
        state = case["state"]
        found |= {entry["text"] for entry in state["history"] if entry.get("text")}
        found |= {e["name"] for e in state["home"]["entities"] if e.get("name")}
        for note in state["memories"]["session_notes"]:
            found |= {note["title"], *note["lines"]}
        found |= {a["label"] for a in state["alarms"] if len(a.get("label") or "") >= 6}
    found |= {r["output"]["content"] for r in runs if r["output"] and r["output"]["content"]}
    return {s for s in found if s.strip()}


def test_the_attribution_holds_no_fixture_string(synthetic_cases):
    w = _random_world(synthetic_cases, seed=11)
    for case in w.cases:
        w.runs.append(_run(case["case_id"], "A-Sonnet", "C0", content=f"reply to {case['turn']}"))
    text = json.dumps(w.run().doc, ensure_ascii=False)
    strings = fixture_strings(w.cases, w.runs)
    assert len(strings) > 50
    leaked = sorted(s for s in strings if s in text)
    assert leaked == []
