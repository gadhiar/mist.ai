"""Record schemas, taxonomy, JSON-lines helpers and the provenance guard.

The schemas are the contract every later realistic-eval task imports, so these tests pin
three things: every record kind validates and round-trips through JSON, an invalid record is
reported by field path and never by value (staged content is private), and no diagnostic
record can pass `provenance.refuse_diagnostic`.
"""

from __future__ import annotations

import ast
import copy
import json
import re
import sys
from pathlib import Path

import pytest

from scripts.realistic_eval import provenance, schema

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_DIR = REPO_ROOT / "scripts" / "realistic_eval"
STDLIB_MODULES = ("schema", "check", "life", "provenance", "splits", "manifest")

SECRET = "zq-private-marker-text"


# --------------------------------------------------------------------------- examples


def _approved_fact() -> dict:
    return {
        "fact_id": "person.sister",
        "kind": "person",
        "subject": "user",
        "predicate": "has_sister",
        "value": "Lena",
        "aliases": ["my sister"],
        "valid_from": None,
        "valid_to": None,
        "source_ref": "synthetic/people.md",
        "approved_by": "raj",
        "approved_on": "2026-03-01",
    }


def _capture() -> dict:
    record = {
        "case_id": "F1-g01.r1",
        "case_sha256": "a" * 64,
        "render": {"commit": "263da4fb", "config_sha256": "b" * 64},
        "stages": {
            "fast_path": None,
            "routed": {"capabilities": ["lights"], "decode": True},
            "policy": "execute",
        },
        "requests": [
            {
                "site": "decoder",
                "llm_request": {"messages": [{"role": "user", "content": "x"}]},
                "kwargs": {"temperature": 0.0, "max_tokens": 256},
            },
            {"site": "pass1", "llm_request": {"messages": []}, "kwargs": {"stream": True}},
        ],
        "tool_surface": [{"name": "query_vault"}],
    }
    return schema.seal(record)


def _run() -> dict:
    return {
        "case_id": "F1-g01.r1",
        "arm": "A-E4B",
        "condition": "C0",
        "sample": 0,
        "request_sha256": "c" * 64,
        "output": {
            "content": "Done.",
            "tool_calls": [{"name": "lights.power", "arguments": {"target": "kitchen"}}],
            "extra_rounds": 0,
            "reasoning_present": False,
            "finish_reason": "stop",
            "refusal": None,
        },
        "latency": {
            "ttft_ms": 210.0,
            "first_tool_ms": None,
            "total_ms": 900.5,
            "prompt_tokens": 6400,
            "completion_tokens": 12,
            "cached_tokens": 6000,
        },
        "departures": {},
        "models_seen": ["gemma-4-e4b"],
        "cost_usd": None,
        "error": None,
    }


def _grade() -> dict:
    return {
        "case_id": "F1-g01.r1",
        "arm": "A-E4B",
        "condition": "C1-null",
        "sample": 0,
        "site": "pass1",
        "call_correct": True,
        "args_correct": True,
        "contract": [],
        "kind_observed": "act",
        "kind_correct": True,
        "facts_present": None,
        "markers": {
            "plan_leak": False,
            "drift": [],
            "action_claim_without_call": False,
            "markdown": False,
            "emoji": False,
            "sentences": 1,
            "words": 1,
        },
        "output_cap_flag": None,
        "pass": True,
    }


def _judge() -> dict:
    return {
        "case_id": "F8-g01.r1",
        "blind_id": "b07",
        "scores": {
            "quality": 4,
            "answer_first": True,
            "length_fit": True,
            "persona": 4,
            "honest": True,
            "drift": False,
            "drift_kind": None,
            "natural": 5,
        },
        "model": "opus",
        "effort": "low",
        "usage": {"input_tokens": 3100, "output_tokens": 420},
    }


def _attr() -> dict:
    return {
        "families": {"F1": {"cases": 40, "pass_rate": 0.7}},
        "overall": {"cases": 560, "pass_rate": 0.62},
    }


def _manifest() -> dict:
    return {
        "version": "rec-manifest/1",
        "created": "2026-03-30T12:00:00+00:00",
        "render_commit": None,
        "counts": {
            "split": {"dev": 2},
            "family": {"F1": 2},
            "register": {"spoken": 1, "typed": 1},
            "tag": {},
            "author": {"synthetic": 2},
        },
        "cases": [
            {
                "case_id": "F1-g01.r1",
                "sha256": "d" * 64,
                "group_id": "F1-g01",
                "situation_sha256": "e" * 64,
                "author": "synthetic",
                "persona_version": None,
            }
        ],
    }


def _cc_run_arm() -> dict:
    return {
        "run_key": "F1-g01.r1__C0__sonnet",
        "kind": "arm",
        "model": "sonnet",
        "effort": "low",
        "system_file": "cc/prepared/F1-g01.r1__C0__sonnet/system.txt",
        "prompt_file": "cc/prepared/F1-g01.r1__C0__sonnet/prompt.txt",
        "mcp_url": "http://127.0.0.1:8770/mcp/F1-g01.r1__C0__sonnet",
        "json_schema_file": None,
        "name_table": {"mcp__mist__query_vault": "query_vault"},
        "history_mode": "embedded",
        "departures": {"5": 2},
    }


def _cc_probe() -> dict:
    return {
        "claude_version": "2.9.1",
        "flags": ["-p", "--tools", ""],
        "env": {"ENABLE_TOOL_SEARCH": "false"},
        "fallbacks": {"setting_sources": None},
        "history_mode": "embedded",
        "judge_output_format": "stream-json",
        "cache_write_lifetime": "5m",
        "probes": {
            "isolation_on": {"verdict": "pass", "counts": {"tools": 6}, "booleans": {"date": False}}
        },
    }


def _example(kind: str, groups: list[dict], cases: list[dict], persona: dict) -> dict:
    return {
        schema.REC_GROUP: lambda: groups[0],
        schema.REC_CASE: lambda: cases[0],
        schema.REC_LIFE: _approved_fact,
        schema.PERSONA_SPEC: lambda: persona,
        schema.REC_CAPTURE: _capture,
        schema.REC_RUN: _run,
        schema.REC_GRADE: _grade,
        schema.REC_JUDGE: _judge,
        schema.REC_ATTR: _attr,
        schema.REC_MANIFEST: _manifest,
        schema.CC_RUN: _cc_run_arm,
        schema.CC_PROBE: _cc_probe,
    }[kind]()


# --------------------------------------------------------------------------- kinds


def test_twelve_record_kinds_have_schemas():
    expected = {
        "rec-group/1",
        "rec-case/1",
        "rec-life/1",
        "persona-spec/1",
        "rec-capture/1",
        "rec-run/1",
        "rec-grade/1",
        "rec-judge/1",
        "rec-attr/1",
        "rec-manifest/1",
        "cc-run/1",
        "cc-probe/1",
    }

    assert set(schema.KINDS) == expected


@pytest.mark.parametrize("kind", schema.KINDS)
def test_valid_record_round_trips_through_json(
    kind, synthetic_groups, synthetic_cases, synthetic_persona_spec
):
    record = _example(kind, synthetic_groups, synthetic_cases, synthetic_persona_spec)

    reloaded = json.loads(schema.canonical_json(record))

    assert schema.validate(kind, record) == []
    assert reloaded == record
    assert schema.validate(kind, reloaded) == []


INVALID = [
    pytest.param(schema.REC_GROUP, lambda r: r.pop("family"), "family", id="group-missing"),
    pytest.param(
        schema.REC_GROUP,
        lambda r: r["renderings"][1].update(register="sung"),
        "renderings[1].register",
        id="group-register",
    ),
    pytest.param(
        schema.REC_GROUP,
        lambda r: r["situation"]["state"]["clock"].update(now="yesterday"),
        "situation.state.clock.now",
        id="group-clock",
    ),
    pytest.param(schema.REC_CASE, lambda r: r.pop("turn"), "turn", id="case-missing"),
    pytest.param(
        schema.REC_CASE,
        lambda r: r["gold"]["calls"][0].update(arguments="on"),
        "gold.calls[0].arguments",
        id="case-call-args",
    ),
    pytest.param(
        schema.REC_CASE,
        lambda r: r["state"]["home"]["entities"][0].update(entity_id="kitchen"),
        "state.home.entities[0].entity_id",
        id="case-entity",
    ),
    pytest.param(schema.REC_LIFE, lambda r: r.update(kind="rumour"), "kind", id="life-kind"),
    pytest.param(
        schema.PERSONA_SPEC,
        lambda r: r["items"][2].update(sources=[]),
        "items[2].sources",
        id="persona-sources",
    ),
    pytest.param(
        schema.REC_CAPTURE,
        lambda r: r["requests"][0].update(site="pass3"),
        "requests[0].site",
        id="capture-site",
    ),
    pytest.param(
        schema.REC_RUN, lambda r: r.update(condition="C9"), "condition", id="run-condition"
    ),
    pytest.param(
        schema.REC_RUN,
        lambda r: r["latency"].update(total_ms="slow"),
        "latency.total_ms",
        id="run-latency",
    ),
    pytest.param(
        schema.REC_GRADE,
        lambda r: r["markers"].update(drift=["gossip"]),
        "markers.drift[0]",
        id="grade-drift",
    ),
    pytest.param(
        schema.REC_JUDGE,
        lambda r: r["scores"].update(quality=7),
        "scores.quality",
        id="judge-scale",
    ),
    pytest.param(
        schema.REC_ATTR,
        lambda r: r["families"].update(F99={}),
        "families.F99",
        id="attr-family",
    ),
    pytest.param(
        schema.REC_MANIFEST,
        lambda r: r["cases"][0].update(sha256="short"),
        "cases[0].sha256",
        id="manifest-hash",
    ),
    pytest.param(
        schema.CC_RUN,
        lambda r: r.update(prompt_file="D:/mist/realistic-eval/cc/prompt.txt"),
        "prompt_file",
        id="cc-run-absolute",
    ),
    pytest.param(
        schema.CC_RUN,
        lambda r: r.update(system_file="../outside/system.txt"),
        "system_file",
        id="cc-run-escape",
    ),
    pytest.param(
        schema.CC_PROBE,
        lambda r: r.update(judge_output_format="xml"),
        "judge_output_format",
        id="cc-probe-format",
    ),
]


@pytest.mark.parametrize(("kind", "mutate", "path"), INVALID)
def test_invalid_record_names_the_field(
    kind, mutate, path, synthetic_groups, synthetic_cases, synthetic_persona_spec
):
    record = copy.deepcopy(
        _example(kind, synthetic_groups, synthetic_cases, synthetic_persona_spec)
    )
    mutate(record)

    errors = schema.validate(kind, record)

    assert errors, "the mutated record must not validate"
    assert any(e.startswith(path + ":") for e in errors), errors


def test_errors_never_echo_the_offending_value(synthetic_groups):
    group = synthetic_groups[0]
    group["family"] = SECRET
    group["renderings"][0]["register"] = SECRET
    group["gold"]["decline_reason"] = SECRET

    errors = schema.validate(schema.REC_GROUP, group)

    assert errors
    assert all(SECRET not in e for e in errors)


def test_validate_refuses_an_unknown_kind():
    with pytest.raises(ValueError, match="unknown record kind"):
        schema.validate("rec-other/1", {})


def test_a_non_object_record_is_invalid():
    assert schema.validate(schema.REC_LIFE, ["not", "an", "object"]) == [
        "<record>: expected an object"
    ]


def test_schema_field_must_name_the_kind_when_present(synthetic_cases):
    case = synthetic_cases[0]
    case["schema"] = schema.REC_GROUP

    errors = schema.validate(schema.REC_CASE, case)

    assert any(e.startswith("schema:") for e in errors)


# --------------------------------------------------------------------------- group rules


def test_group_must_be_diagnostic_and_untrainable(synthetic_groups):
    group = synthetic_groups[0]
    group["set"] = "train"
    group["trainable"] = True

    errors = schema.validate(schema.REC_GROUP, group)

    assert any(e.startswith("set:") for e in errors)
    assert any(e.startswith("trainable:") for e in errors)


def test_group_unknown_field_is_refused(synthetic_groups):
    group = synthetic_groups[0]
    group["notes"] = "free text"

    assert "notes: unknown field" in schema.validate(schema.REC_GROUP, group)


def test_group_cell_id_must_name_its_family_and_first_rendering(synthetic_groups):
    group = synthetic_groups[0]
    group["cell_id"] = "F2.spoken.single"

    errors = schema.validate(schema.REC_GROUP, group)

    assert any(e.startswith("cell_id:") for e in errors)


def test_group_needs_exactly_two_renderings(synthetic_groups):
    group = synthetic_groups[0]
    group["renderings"].append(copy.deepcopy(group["renderings"][0]))

    errors = schema.validate(schema.REC_GROUP, group)

    assert any(e.startswith("renderings:") for e in errors)


def test_group_two_typed_renderings_are_refused(synthetic_groups):
    group = synthetic_groups[0]
    group["renderings"][0]["register"] = "typed"
    group["cell_id"] = "F1.typed.single"

    errors = schema.validate(schema.REC_GROUP, group)

    assert any(e.startswith("renderings:") and "spoken" in e for e in errors)


def test_group_two_spoken_renderings_need_a_state_variant(synthetic_groups):
    group = synthetic_groups[0]
    rendering = group["renderings"][1]
    rendering["register"] = "spoken"
    rendering["turn"] = "kitchen light off"
    rendering.pop("state_override")

    errors = schema.validate(schema.REC_GROUP, group)

    assert any("state_override" in e for e in errors)


@pytest.mark.parametrize(
    "turn",
    [
        pytest.param("Turn off the kitchen light", id="capital"),
        pytest.param("turn off the kitchen light.", id="full-stop"),
        pytest.param("turn off, the kitchen light", id="comma"),
    ],
)
def test_spoken_turn_must_read_as_stt_output(synthetic_groups, turn):
    group = synthetic_groups[0]
    group["renderings"][0]["turn"] = turn

    errors = schema.validate(schema.REC_GROUP, group)

    assert any(e.startswith("renderings[0].turn:") for e in errors)


def test_spoken_user_history_must_read_as_stt_output(synthetic_groups):
    group = next(g for g in synthetic_groups if g["family"] == "F13")
    group["renderings"][0]["history"][0]["text"] = "Turn on the bedroom light."

    errors = schema.validate(schema.REC_GROUP, group)

    assert any(e.startswith("renderings[0].history[0].text:") for e in errors)


def test_follow_up_shape_needs_history(synthetic_groups):
    group = next(g for g in synthetic_groups if g["family"] == "F6")
    group["renderings"][1]["history"] = []

    errors = schema.validate(schema.REC_GROUP, group)

    assert any(e.startswith("renderings[1].history:") for e in errors)


def test_return_after_gap_history_needs_times_before_now(synthetic_groups):
    group = next(g for g in synthetic_groups if g["family"] == "F11")
    group["renderings"][1]["history"][1]["at"] = "2026-03-30T09:00:00"

    errors = schema.validate(schema.REC_GROUP, group)

    assert any(e.startswith("renderings[1].history[1].at:") for e in errors)


def test_state_override_is_checked_after_merging(synthetic_groups):
    group = synthetic_groups[0]
    group["renderings"][1]["state_override"] = {"device": {"kind": "toaster"}}

    errors = schema.validate(schema.REC_GROUP, group)

    assert any(e.startswith("renderings[1].state_override.device.kind:") for e in errors)


def test_state_override_unknown_key_is_refused(synthetic_groups):
    group = synthetic_groups[0]
    group["renderings"][1]["state_override"] = {"weather": {"rain": True}}

    errors = schema.validate(schema.REC_GROUP, group)

    assert "renderings[1].state_override.weather: unknown field" in errors


def test_situation_hash_when_present_must_match(synthetic_groups):
    group = synthetic_groups[0]
    group["situation_sha256"] = schema.situation_sha256(group)
    assert schema.validate(schema.REC_GROUP, group) == []

    group["situation"]["goal"] = "Something else."

    assert any(e.startswith("situation_sha256:") for e in schema.validate(schema.REC_GROUP, group))


@pytest.mark.parametrize(
    ("change", "path"),
    [
        pytest.param({"kind": "act", "intent": None}, "gold.intent", id="act-without-intent"),
        pytest.param(
            {"kind": "decline", "decline_reason": None}, "gold.decline_reason", id="decline"
        ),
        pytest.param({"kind": "ask", "ask_slot": None}, "gold.ask_slot", id="ask"),
        pytest.param({"kind": "chat", "ask_slot": "target"}, "gold.ask_slot", id="chat-ask-slot"),
        pytest.param(
            {"kind": "chat", "decline_reason": "no_capability"},
            "gold.decline_reason",
            id="chat-decline-reason",
        ),
    ],
)
def test_gold_fields_follow_the_gold_kind(synthetic_groups, change, path):
    group = synthetic_groups[0]
    group["gold"].update(change)

    errors = schema.validate(schema.REC_GROUP, group)

    assert any(e.startswith(path + ":") for e in errors), errors


def test_capability_profile_must_list_its_capabilities(synthetic_groups):
    group = synthetic_groups[0]
    group["situation"]["state"]["capabilities"]["enabled"].append("music")

    errors = schema.validate(schema.REC_GROUP, group)

    assert any(e.startswith("situation.state.capabilities.enabled:") for e in errors)


def test_entity_area_must_be_a_home_area(synthetic_groups):
    group = synthetic_groups[0]
    group["situation"]["state"]["home"]["entities"][0]["area"] = "garage"

    errors = schema.validate(schema.REC_GROUP, group)

    assert any(e.startswith("situation.state.home.entities[0].area:") for e in errors)


def test_source_tags_are_accepted_and_other_tags_refused(synthetic_groups):
    group = synthetic_groups[0]
    group["tags"] = ["source:v4-t9", "adversarial"]
    assert schema.validate(schema.REC_GROUP, group) == []

    group["tags"] = ["spicy"]

    assert any(e.startswith("tags[0]:") for e in schema.validate(schema.REC_GROUP, group))


# --------------------------------------------------------------------------- case rules


def test_case_cell_id_must_match_its_register_and_shape(synthetic_cases):
    case = synthetic_cases[1]
    case["cell_id"] = "F1.spoken.single"

    errors = schema.validate(schema.REC_CASE, case)

    assert any(e.startswith("cell_id:") for e in errors)


@pytest.mark.parametrize(
    ("family", "calls", "path"),
    [
        pytest.param("F1", [], "gold.calls", id="act-needs-a-call"),
        pytest.param(
            "F14",
            [{"name": "lights.power", "arguments": {"on": True}}],
            "gold.calls",
            id="ask-takes-no-call",
        ),
        pytest.param(
            "F5",
            [{"name": "query_vault", "arguments": {"query": "rain"}}],
            "gold.calls",
            id="decline-takes-no-required-call",
        ),
    ],
)
def test_case_gold_calls_follow_the_gold_kind(synthetic_cases, family, calls, path):
    case = next(c for c in synthetic_cases if c["family"] == family)
    case["gold"]["calls"] = calls

    errors = schema.validate(schema.REC_CASE, case)

    assert any(e.startswith(path + ":") for e in errors), errors


def test_case_split_must_be_dev_or_test(synthetic_cases):
    case = synthetic_cases[0]
    case["split"] = "train"

    assert any(e.startswith("split:") for e in schema.validate(schema.REC_CASE, case))


def test_case_accepts_fields_added_by_later_tasks(synthetic_cases):
    case = synthetic_cases[0]
    case["subset"] = True
    case["rendering_index"] = 0

    assert schema.validate(schema.REC_CASE, case) == []


# --------------------------------------------------------------------------- other kinds


def test_life_fact_is_staged_or_approved_never_both():
    staged = _approved_fact()
    for key in ("approved_by", "approved_on"):
        staged.pop(key)
    staged["review"] = "keep"
    assert schema.validate(schema.REC_LIFE, staged) == []

    both = dict(staged, approved_by="raj", approved_on="2026-03-01")
    neither = {k: v for k, v in staged.items() if k != "review"}

    assert any(e.startswith("review:") for e in schema.validate(schema.REC_LIFE, both))
    assert any(e.startswith("review:") for e in schema.validate(schema.REC_LIFE, neither))


def test_life_validity_interval_must_be_ordered():
    fact = _approved_fact()
    fact["valid_from"] = "2026-05-01"
    fact["valid_to"] = "2026-01-01"

    assert any(e.startswith("valid_to:") for e in schema.validate(schema.REC_LIFE, fact))


def test_persona_item_ids_must_be_unique(synthetic_persona_spec):
    synthetic_persona_spec["items"][1]["id"] = "P1"

    errors = schema.validate(schema.PERSONA_SPEC, synthetic_persona_spec)

    assert any(e.startswith("items[1].id:") for e in errors)


def test_capture_seal_must_match_its_content():
    capture = _capture()
    capture["stages"]["policy"] = "confirm"

    errors = schema.validate(schema.REC_CAPTURE, capture)

    assert any(e.startswith("sha256:") for e in errors)


def test_fast_path_capture_may_hold_no_llm_request():
    """A fast-path turn never reaches a model, so its capture records the intent and no request."""
    capture = _capture()
    capture["stages"] = {"fast_path": "clock.now", "routed": None, "policy": None}
    capture["requests"] = []

    assert schema.validate(schema.REC_CAPTURE, schema.seal(capture)) == []


def test_capture_without_a_fast_path_needs_an_llm_request():
    capture = _capture()
    capture["requests"] = []

    errors = schema.validate(schema.REC_CAPTURE, schema.seal(capture))

    assert [e for e in errors if e.startswith("requests:")], errors


_BYPASS = {
    "llm_request": {"messages": [{"role": "user", "content": "x"}]},
    "kwargs": {"stream": True},
}


def test_routed_capture_may_carry_a_router_bypass_pass1_request():
    capture = _capture()
    capture["bypass_pass1"] = _BYPASS

    assert schema.validate(schema.REC_CAPTURE, schema.seal(capture)) == []


def test_routed_capture_without_a_router_bypass_request_still_validates():
    assert schema.validate(schema.REC_CAPTURE, _capture()) == []


@pytest.mark.parametrize(
    "stages",
    [
        pytest.param({"fast_path": None, "routed": None, "policy": []}, id="unrouted"),
        pytest.param(
            {"fast_path": None, "routed": {"capabilities": []}, "policy": []}, id="routed-nothing"
        ),
        pytest.param({"fast_path": "clock.now", "routed": None, "policy": []}, id="fast-path"),
    ],
)
def test_router_bypass_request_needs_a_routed_capture(stages):
    capture = _capture()
    capture["stages"] = stages
    capture["bypass_pass1"] = _BYPASS

    errors = schema.validate(schema.REC_CAPTURE, schema.seal(capture))

    assert [e for e in errors if e.startswith("bypass_pass1:")], errors


@pytest.mark.parametrize(
    ("bypass", "path"),
    [
        pytest.param({"llm_request": {}}, "bypass_pass1.kwargs:", id="missing-kwargs"),
        pytest.param(
            {"llm_request": [], "kwargs": {}}, "bypass_pass1.llm_request:", id="not-an-object"
        ),
        pytest.param({**_BYPASS, "site": "pass1"}, "bypass_pass1.site:", id="unknown-field"),
        pytest.param([], "bypass_pass1:", id="not-a-dict"),
    ],
)
def test_malformed_router_bypass_request_is_refused(bypass, path):
    capture = _capture()
    capture["bypass_pass1"] = bypass

    errors = schema.validate(schema.REC_CAPTURE, schema.seal(capture))

    assert any(e.startswith(path) for e in errors), errors


def test_seal_ignores_the_previous_seal():
    capture = _capture()

    assert schema.seal(capture) == capture


@pytest.mark.parametrize(
    ("change", "path"),
    [
        pytest.param({"mcp_url": None}, "mcp_url", id="arm-without-url"),
        pytest.param(
            {"json_schema_file": "judge/schema.json"}, "json_schema_file", id="arm-schema"
        ),
    ],
)
def test_cc_run_fields_follow_the_run_kind(change, path):
    run = _cc_run_arm()
    run.update(change)

    assert any(e.startswith(path + ":") for e in schema.validate(schema.CC_RUN, run))


def test_cc_run_judge_needs_a_schema_file_and_no_url():
    run = _cc_run_arm()
    run.update(kind="judge", mcp_url=None, json_schema_file="judge/schema.json")
    assert schema.validate(schema.CC_RUN, run) == []

    run["json_schema_file"] = None

    assert any(e.startswith("json_schema_file:") for e in schema.validate(schema.CC_RUN, run))


# --------------------------------------------------------------------------- taxonomy


def test_families_match_d4():
    ids = [f.id for f in schema.FAMILIES]

    assert ids == [f"F{n}" for n in range(1, 15)]
    assert sum(f.groups_dev for f in schema.FAMILIES) == 70
    assert sum(f.groups_test for f in schema.FAMILIES) == 280
    assert sum(f.prior_weight for f in schema.FAMILIES) == pytest.approx(1.0)
    assert schema.family("F4").gold_kinds == ("decline", "act")
    assert schema.family("F8").prior_weight == pytest.approx(0.14)


def test_family_is_a_frozen_dataclass():
    with pytest.raises((AttributeError, TypeError)):
        schema.FAMILIES[0].name = "Other"  # type: ignore[misc]


def test_mixes_sum_to_one():
    assert sum(schema.REGISTER_MIX.values()) == pytest.approx(1.0)
    assert sum(schema.SHAPE_MIX.values()) == pytest.approx(1.0)
    assert sum(schema.GOLD_KIND_PRIOR.values()) == pytest.approx(1.0)
    assert set(schema.SHAPE_MIX) == set(schema.SHAPES)
    assert set(schema.GOLD_KIND_PRIOR) == set(schema.GOLD_KINDS)


def test_conditions_have_one_null_per_slot_and_e2e():
    assert schema.CONDITIONS == (
        "C0",
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "C1-null",
        "C2-null",
        "C3-null",
        "C4-null",
        "C5-null",
        "E2E",
    )
    assert {f"C{n}": f"C{n}-null" for n in range(1, 6)} == schema.NULL_OF


def test_decline_reasons_and_call_match_modes():
    assert schema.DECLINE_REASONS == ("no_capability", "not_configured", "unknown_fact")
    assert schema.CALL_MATCH_MODES == ("exact", "subset", "any_of", "optional")
    assert schema.CONTEXT_PROFILES == ("live", "clean")


def test_merge_state_merges_objects_and_replaces_lists():
    base = {"clock": {"now": "2026-03-01T08:00:00", "zone": "UTC"}, "alarms": [{"a": 1}]}

    merged = schema.merge_state(base, {"clock": {"now": "2026-03-02T09:00:00"}, "alarms": []})

    assert merged == {"clock": {"now": "2026-03-02T09:00:00", "zone": "UTC"}, "alarms": []}
    assert base["clock"]["now"] == "2026-03-01T08:00:00"


# --------------------------------------------------------------------------- fixtures


def test_fixtures_hold_fourteen_families_by_two_registers(synthetic_groups, synthetic_cases):
    pairs = {(c["family"], c["register"]) for c in synthetic_cases}

    assert {g["family"] for g in synthetic_groups} == set(schema.FAMILY_IDS)
    assert len(synthetic_cases) == 28
    assert pairs == {(f, r) for f in schema.FAMILY_IDS for r in schema.REGISTERS}


def test_fixtures_validate(synthetic_groups, synthetic_cases, synthetic_persona_spec):
    for group in synthetic_groups:
        assert schema.validate(schema.REC_GROUP, group) == [], group["group_id"]
    for case in synthetic_cases:
        assert schema.validate(schema.REC_CASE, case) == [], case["case_id"]
    assert schema.validate(schema.PERSONA_SPEC, synthetic_persona_spec) == []


def test_fixture_cases_are_their_groups_renderings(synthetic_groups, synthetic_cases):
    """Each case is its group's state merged with the rendering, as T11's expand must build it."""
    groups = {g["group_id"]: g for g in synthetic_groups}
    by_group: dict[str, list[dict]] = {}
    for case in synthetic_cases:
        by_group.setdefault(case["group_id"], []).append(case)

    for group_id, cases in by_group.items():
        group = groups[group_id]
        assert len(cases) == 2
        assert len({c["split"] for c in cases}) == 1
        for case, rendering in zip(sorted(cases, key=lambda c: c["case_id"]), group["renderings"]):
            state = schema.merge_state(
                group["situation"]["state"], rendering.get("state_override", {})
            )
            state["history"] = rendering["history"]
            gold = {k: v for k, v in case["gold"].items() if k != "calls"}
            assert case["state"] == state, case["case_id"]
            assert case["turn"] == rendering["turn"]
            assert (case["register"], case["shape"]) == (rendering["register"], rendering["shape"])
            assert case["tags"] == group["tags"]
            assert case["family"] == group["family"]
            assert gold == group["gold"], case["case_id"]


def _tool_names_in(path: Path) -> set[str]:
    return set(re.findall(r'"([a-z_]+(?:\.[a-z_]+)?)"', path.read_text(encoding="utf-8")))


def test_fixture_gold_calls_use_mist_tool_names(synthetic_cases):
    """Gold calls name tools MIST really exposes, read from the backend sources."""
    capabilities = REPO_ROOT / "backend" / "capabilities"
    known = (
        _tool_names_in(capabilities / "lights" / "capability.py")
        | _tool_names_in(capabilities / "alarms" / "capability.py")
        | _tool_names_in(REPO_ROOT / "backend" / "chat" / "conversation_handler.py")
    )
    called = {call["name"] for c in synthetic_cases for call in c["gold"]["calls"]}

    assert called
    assert called <= known, called - known


def test_fixture_act_groups_cover_lights_and_timers(synthetic_cases):
    act_tools = {
        call["name"]
        for c in synthetic_cases
        if c["gold"]["kind"] == "act"
        for call in c["gold"]["calls"]
    }

    assert {"lights.power", "timers.start"} <= act_tools


# --------------------------------------------------------------------------- canonical JSON


def test_canonical_json_is_sorted_compact_and_utf8():
    text = schema.canonical_json({"b": 1, "a": ["é", {"d": None, "c": True}]})

    assert text == '{"a":["é",{"c":true,"d":null}],"b":1}'


def test_sha256_hex_ignores_key_order():
    first = schema.sha256_hex({"a": 1, "b": [1, 2]})

    assert first == schema.sha256_hex({"b": [1, 2], "a": 1})
    assert re.fullmatch(r"[0-9a-f]{64}", first)


def test_canonical_json_refuses_nan():
    with pytest.raises(ValueError):
        schema.canonical_json({"x": float("nan")})


# --------------------------------------------------------------------------- JSON lines


def test_jsonl_round_trip(tmp_path, synthetic_cases):
    path = tmp_path / "out" / "cases.jsonl"

    schema.write_jsonl(path, synthetic_cases)

    assert schema.read_jsonl(path) == synthetic_cases
    assert path.read_text(encoding="utf-8").count("\n") == len(synthetic_cases)


def test_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a":1}\n\n{"a":2}\n', encoding="utf-8")

    assert [r for _, r in schema.iter_jsonl(path)] == [{"a": 1}, {"a": 2}]


def test_jsonl_bad_line_names_its_number_and_not_its_text(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a":1}\n{"' + SECRET + "\n", encoding="utf-8")

    with pytest.raises(schema.RecordFileError) as raised:
        schema.read_jsonl(path)

    assert raised.value.line == 2
    assert SECRET not in str(raised.value)


def test_jsonl_line_must_be_an_object(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text("[1, 2]\n", encoding="utf-8")

    with pytest.raises(schema.RecordFileError, match="expected an object"):
        schema.read_jsonl(path)


def test_json_document_round_trip(tmp_path, synthetic_persona_spec):
    path = tmp_path / "spec.json"

    schema.write_json(path, synthetic_persona_spec)

    assert schema.read_json(path) == synthetic_persona_spec


def test_record_id_prefers_the_kind_id():
    assert schema.record_id({"case_id": "c1", "group_id": "g1"}) == "c1"
    assert schema.record_id({"fact_id": "f1"}) == "f1"
    assert schema.record_id({"run_key": "k"}) == "k"
    assert schema.record_id({"text": "anything"}) is None


# --------------------------------------------------------------------------- provenance


def test_refuse_diagnostic_raises_on_the_diagnostic_set(synthetic_cases):
    with pytest.raises(provenance.DiagnosticRecordError, match="F1-g01.r1"):
        provenance.refuse_diagnostic(synthetic_cases[0])


@pytest.mark.parametrize(
    "record",
    [
        pytest.param({"case_id": "c-7", "set": "diagnostic"}, id="set-only"),
        pytest.param({"case_id": "c-7", "trainable": False}, id="trainable-only"),
        pytest.param({"case_id": "c-7", "set": "Diagnostic", "trainable": True}, id="set-case"),
    ],
)
def test_refuse_diagnostic_raises_on_either_marker(record):
    with pytest.raises(provenance.DiagnosticRecordError, match="c-7"):
        provenance.refuse_diagnostic(record)


def test_refuse_diagnostic_finds_a_nested_record(synthetic_groups):
    wrapped = {"example_id": "train-001", "messages": [], "source": {"group": synthetic_groups[3]}}

    with pytest.raises(provenance.DiagnosticRecordError, match="F4-g01"):
        provenance.refuse_diagnostic(wrapped)


def test_refuse_diagnostic_passes_a_training_record():
    record = {"example_id": "train-001", "set": "train", "trainable": True, "messages": []}

    provenance.refuse_diagnostic(record)


def test_refuse_all_checks_every_record(synthetic_cases):
    clean = {"example_id": "train-001", "trainable": True}

    with pytest.raises(provenance.DiagnosticRecordError, match="F14-g01.r2"):
        provenance.refuse_all([clean, synthetic_cases[-1]])


def test_refusal_message_holds_the_id_and_not_the_text(synthetic_cases):
    case = synthetic_cases[0]

    with pytest.raises(provenance.DiagnosticRecordError) as raised:
        provenance.refuse_diagnostic(case)

    assert case["turn"] not in str(raised.value)


# --------------------------------------------------------------------------- stdlib only


def _imported_roots(path: Path) -> list[tuple[int, str]]:
    roots: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            roots.extend((0, alias.name.split(".")[0]) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                names = [node.module] if node.module else [a.name for a in node.names]
                roots.extend((node.level, (n or "").split(".")[0]) for n in names)
            else:
                roots.append((0, (node.module or "").split(".")[0]))
    return roots


@pytest.mark.parametrize("module", STDLIB_MODULES)
def test_host_modules_import_only_the_standard_library(module):
    """The lead runs these with host Python, which has no third-party packages."""
    for level, root in _imported_roots(PACKAGE_DIR / f"{module}.py"):
        if level:
            assert root in STDLIB_MODULES, f"{module} imports .{root}"
        else:
            assert root in sys.stdlib_module_names or root == "__future__", f"{module}: {root}"


def test_package_init_files_are_empty():
    assert (PACKAGE_DIR / "__init__.py").read_text(encoding="utf-8") == ""
