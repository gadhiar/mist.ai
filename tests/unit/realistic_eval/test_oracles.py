"""Oracle and null conditions are pure, slot-local, idempotent transforms of frozen requests.

Captures come from T2's renderer over the synthetic cases (`render.capture_case`), once per
module. Property tests use the standard library's `random` with fixed seeds: each draw mutates
a capture's pass-1 request (invented gold facts, a `system_tail` delta, extra history) and
builds pass 2 from it with `dispatch.pass2_request`, as an arm's continuation does.

Every token length is measured with production's `ApproximateTokenCounter`, the estimator
`oracles.TOKEN_COUNTER` names, on slot text this file extracts by its own parsing.
"""

from __future__ import annotations

import asyncio
import copy
import json
import random
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from backend.capabilities.schema import to_args_schema
from backend.chat.context_budget import ApproximateTokenCounter
from backend.chat.conversation_handler import _DELTA_LABELS, _STATIC_SYSTEM_TEMPLATE_BODY
from backend.knowledge.models import RetrievedFact
from backend.knowledge.retrieval.knowledge_retriever import KnowledgeRetriever
from backend.llm.models import LLMRequest
from backend.llm.models import ToolCall as LLMToolCall
from scripts.realistic_eval import oracles, render
from scripts.realistic_eval.dispatch import ToolResult, open_dispatcher, pass2_request
from scripts.realistic_eval.fixture_graph import relationship_type
from scripts.realistic_eval.schema import (
    CONDITIONS,
    NULL_OF,
    ORACLE_CONDITIONS,
    REC_CAPTURE,
    canonical_json,
    validate,
)
from tests.mocks.config import build_test_config
from tests.unit.realistic_eval.conftest import FIXTURES_DIR, SYNTHETIC_CASES, _load_jsonl
from tests.unit.realistic_eval.test_render import (
    LIFE_FACTS,
    RENDER_COMMIT,
    case_by_id,
    embedder,
    write_inputs,
)

TRANSFORMS = tuple(c for c in CONDITIONS if c != "E2E")
EDITS = (*ORACLE_CONDITIONS, *NULL_OF.values())
COUNTER = ApproximateTokenCounter()

RETRIEVAL = _DELTA_LABELS["retrieval"]
CLOCK = _DELTA_LABELS["clock"]
USER_LABEL = "=== USER MESSAGE ==="
CONVENTIONS = "=== VAULT CONVENTIONS ("
PROFILE = "=== WHAT YOU KNOW ABOUT THE USER (user profile) ==="
TEMPLATE = "=== MEMORY ARCHITECTURE ==="
ACTIONS = "Actions this turn, already decided."
LIGHTS_DECODER = "lights-decoder"
CLEAN = "F10-g01.r2:clean"

TECH_WORDS = ("ML", "FastAPI", "database", "Python", "debugging", "libraries", "stack")


# --------------------------------------------------------------------------- captures


def _capture_all(tmp_root) -> dict[str, dict]:
    cases = _load_jsonl(SYNTHETIC_CASES)
    inputs = write_inputs(tmp_root / "inputs", FIXTURES_DIR)
    jobs: list[tuple[str, dict, str | None]] = [(c["case_id"], c, None) for c in cases]
    lights = case_by_id(cases, "F1-g01.r2")
    lights["turn"] = "Could you make the kitchen lights dimmer?"
    lights["gold"]["calls"] = [
        {"name": "lights.adjust", "arguments": {"target": "kitchen", "brightness_pct": 40}}
    ]
    jobs.append((LIGHTS_DECODER, lights, None))
    jobs.append((CLEAN, case_by_id(cases, "F10-g01.r2"), "clean"))

    async def run() -> dict[str, dict]:
        out = {}
        for index, (key, case, profile) in enumerate(jobs):
            out[key] = await render.capture_case(
                case,
                render.load_memory(inputs, case, context_profile=profile),
                embedder=embedder(),
                render_commit=RENDER_COMMIT,
                workdir=tmp_root / f"w{index}",
                base_config=build_test_config(),
            )
        return out

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(run())
    finally:
        loop.close()


@pytest.fixture(scope="module")
def captures(tmp_path_factory) -> dict[str, dict]:
    return _capture_all(tmp_path_factory.mktemp("oracle-captures"))


def _cap(captures: dict, key: str) -> dict:
    return copy.deepcopy(captures[key])


def _req(capture: dict, site: str) -> dict:
    (found,) = (r for r in capture["requests"] if r["site"] == site)
    return found["llm_request"]


def _routed(capture: dict) -> bool:
    routed = capture["stages"]["routed"]
    return bool(routed and routed["capabilities"])


def _main_pass_keys(captures: dict) -> list[str]:
    return sorted(
        key
        for key, capture in captures.items()
        if any(r["site"] == "pass1" for r in capture["requests"])
    )


# --------------------------------------------------------------------------- test-side parsing


_LABEL_LINE = re.compile(r"^(=== [A-Z ]+ ===)$", re.M)


def _turn_index(messages: list[dict]) -> int:
    return max(i for i, m in enumerate(messages) if m["role"] == "user")


def _turn(messages: list[dict]) -> tuple[int, str, dict[str, str]]:
    """(start of the turn region, the user's own words, labelled delta blocks)."""
    u = _turn_index(messages)
    start, delta = u, ""
    content = messages[u]["content"]
    before = messages[u - 1]
    if before["role"] == "system" and before["content"].startswith(tuple(_DELTA_LABELS.values())):
        start, delta, words = u - 1, before["content"], content
    elif f"\n\n{USER_LABEL}\n" in content and content.startswith(tuple(_DELTA_LABELS.values())):
        delta, words = content.split(f"\n\n{USER_LABEL}\n", 1)
    else:
        words = content
    pieces = _LABEL_LINE.split(delta)
    blocks = {pieces[i]: pieces[i + 1].strip("\n") for i in range(1, len(pieces), 2)}
    return start, words, blocks


def _strip(messages: list[dict], *slots: str) -> list[dict]:
    """`messages` without the named slots' messages.

    Slots: turn, conventions, profile and template.
    """
    drop: set[int] = set()
    if "turn" in slots:
        start = _turn(messages)[0]
        drop |= set(range(start, _turn_index(messages) + 1))
    for i, m in enumerate(messages):
        text = m["content"] if isinstance(m["content"], str) else ""
        if "conventions" in slots and m["role"] == "user" and text.startswith(CONVENTIONS):
            drop.add(i)
        if "profile" in slots and m["role"] == "user" and text.startswith(PROFILE):
            drop.add(i)
        if "template" in slots and m["role"] == "system" and TEMPLATE in text:
            drop.add(i)
    return [m for i, m in enumerate(messages) if i not in drop]


def _find(messages: list[dict], prefix: str) -> dict | None:
    return next(
        (m for m in messages if isinstance(m["content"], str) and m["content"].startswith(prefix)),
        None,
    )


def _tools_tokens(request: dict) -> int:
    return COUNTER.count(json.dumps(request["tools"] or [], sort_keys=True))


def _gold_terms(capture: dict) -> set[str]:
    gold = capture["case"]["gold"]
    facts = {f["fact_id"]: f for f in capture["fixtures"]["facts"]}
    terms = {call["name"].lower() for call in gold["calls"]}
    for fact_id in gold["required_facts"]:
        fact = facts[fact_id]
        terms.add(fact["value"].lower())
        if fact["subject"].lower() != "user":
            terms.add(fact["subject"].lower())
    return terms


# --------------------------------------------------------------------------- property draws

_WORDS = (
    "amber quarry lantern thistle orchard pebble harbor juniper meadow saddle "
    "copper willow tamber vesk morrow rowan glint brackel"
).split()


def _invented_fact(rng: random.Random, index: int) -> dict:
    return {
        "schema": "rec-life/1",
        "fact_id": f"prop.fact-{index}",
        "kind": rng.choice(("person", "place", "event", "preference")),
        "subject": rng.choice(("user", "Vesk Morrow", "Ilsa Tamber", "Brackel")),
        "predicate": " ".join(rng.sample(_WORDS, 2)),
        "value": " ".join(rng.sample(_WORDS, rng.randint(1, 4))).title(),
        "source_ref": "synthetic",
        "approved_by": "tester",
        "approved_on": "2026-03-01",
    }


def _to_system_tail(request: dict) -> dict:
    messages = request["messages"]
    u = _turn_index(messages)
    content = messages[u]["content"]
    if f"\n\n{USER_LABEL}\n" not in content:
        return request
    delta, words = content.split(f"\n\n{USER_LABEL}\n", 1)
    new = [
        *messages[:u],
        {"role": "system", "content": delta},
        {"role": "user", "content": words},
        *messages[u + 1 :],
    ]
    return {**request, "messages": new}


def _with_history(request: dict, rng: random.Random) -> dict:
    messages = request["messages"]
    profile = next(i for i, m in enumerate(messages) if str(m["content"]).startswith(PROFILE))
    extra = []
    for n in range(rng.randint(1, 3)):
        extra.append({"role": "user", "content": f"Earlier note {n}: {rng.choice(_WORDS)}."})
        extra.append({"role": "assistant", "content": f"Noted, {rng.choice(_WORDS)}."})
    return {**request, "messages": [*messages[: profile + 1], *extra, *messages[profile + 1 :]]}


def _draws(captures: dict, count: int = 24):
    """Yield (capture, pass1 request dict, life facts) for `count` seeded mutations."""
    keys = [k for k in _main_pass_keys(captures) if k != CLEAN]
    for seed in range(count):
        rng = random.Random(seed)
        capture = _cap(captures, keys[seed % len(keys)])
        invented = [_invented_fact(rng, i) for i in range(rng.randint(0, 4))]
        capture["fixtures"]["facts"] = [*capture["fixtures"]["facts"], *invented]
        ids = [f["fact_id"] for f in capture["fixtures"]["facts"]]
        capture["case"]["gold"]["required_facts"] = rng.sample(ids, rng.randint(0, len(ids)))
        request = _req(capture, "pass1")
        if rng.random() < 0.5:
            request = _to_system_tail(request)
        if rng.random() < 0.5:
            request = _with_history(request, rng)
        yield capture, request, [*LIFE_FACTS, *invented]


def _pass2(request: dict) -> dict:
    calls = [LLMToolCall(id="call_p_1", name="query_vault", arguments={"query": "x"})]
    results = [ToolResult("call_p_1", "query_vault", "No notes found.", "knowledge", None)]
    return pass2_request(LLMRequest.model_validate(request), calls, results).model_dump(mode="json")


def _t(request: dict, condition: str, capture: dict, life_facts=None) -> dict:
    out = oracles.transform_request(
        LLMRequest.model_validate(request), condition, capture, life_facts=life_facts
    )
    return out.model_dump(mode="json")


# --------------------------------------------------------------------------- record contract


def test_c0_is_the_identity_and_records_the_condition(captures):
    capture = _cap(captures, "F11-g01.r2")
    out = oracles.apply_condition(capture, "C0")
    assert out["condition"] == "C0"
    assert out["source_sha256"] == capture["sha256"]
    assert canonical_json(out["requests"]) == canonical_json(capture["requests"])
    assert validate(REC_CAPTURE, out) == []
    assert capture == captures["F11-g01.r2"], "the input capture is not modified"


def test_every_condition_returns_a_valid_record_and_never_touches_kwargs(captures):
    for key in sorted(captures):
        capture = _cap(captures, key)
        for condition in TRANSFORMS:
            out = oracles.apply_condition(capture, condition, life_facts=LIFE_FACTS)
            assert out["condition"] == condition
            assert validate(REC_CAPTURE, out) == [], (key, condition)
            kept = {r["site"]: r["kwargs"] for r in capture["requests"]}
            if condition in ("C2", "C5") and _routed(capture):
                kept = {"pass1": capture["bypass_pass1"]["kwargs"]}
            for entry in out["requests"]:
                assert entry["kwargs"] == kept[entry["site"]], (key, condition, entry["site"])
            assert capture == captures[key]


def test_e2e_and_unknown_conditions_are_refused(captures):
    capture = _cap(captures, "F11-g01.r2")
    for condition in ("E2E", "C9", "c1"):
        with pytest.raises(oracles.OracleError):
            oracles.apply_condition(capture, condition)


def test_a_conditioned_record_takes_only_its_own_condition_again(captures):
    capture = _cap(captures, "F11-g01.r2")
    once = oracles.apply_condition(capture, "C1")
    twice = oracles.apply_condition(once, "C1")
    assert canonical_json(twice) == canonical_json(once)
    with pytest.raises(oracles.OracleError):
        oracles.apply_condition(once, "C4")


def test_fast_path_capture_has_nothing_to_transform(captures):
    capture = _cap(captures, "F1-g01.r1")
    assert capture["requests"] == []
    for condition in TRANSFORMS:
        out = oracles.apply_condition(capture, condition, life_facts=LIFE_FACTS)
        assert out["requests"] == [] and out["condition"] == condition


def test_the_token_estimator_is_productions():
    assert isinstance(oracles.TOKEN_COUNTER, ApproximateTokenCounter)
    assert oracles.NULL_TOLERANCE == 0.02


# --------------------------------------------------------------------------- C1


def _expected_memory_block(capture: dict) -> str:
    facts = {f["fact_id"]: f for f in capture["fixtures"]["facts"]}
    retrieved = [
        RetrievedFact(
            subject=facts[i]["subject"],
            subject_type=facts[i]["kind"].capitalize(),
            predicate=relationship_type(facts[i]["predicate"]),
            object=facts[i]["value"],
            object_type="Attribute",
            properties={},
            similarity_score=1.0,
            graph_distance=1,
        )
        for i in capture["case"]["gold"]["required_facts"]
    ]
    retriever = object.__new__(KnowledgeRetriever)
    return retriever.format_context(retrieved, capture["case"]["turn"])


def test_c1_adds_the_gold_facts_where_retrieval_found_none(captures):
    capture = _cap(captures, "F10-g01.r1")
    before = _req(capture, "pass1")
    assert RETRIEVAL not in _turn(before["messages"])[2]
    after = _req(oracles.apply_condition(capture, "C1"), "pass1")
    _, words, blocks = _turn(after["messages"])
    assert blocks[RETRIEVAL] == _expected_memory_block(capture)
    assert "June 4" in blocks[RETRIEVAL]
    assert list(blocks) == [RETRIEVAL, _DELTA_LABELS["register"]], "production's part order"
    assert words == capture["case"]["turn"]


def test_c1_replaces_what_retrieval_put_in_the_slot(captures):
    capture = _cap(captures, "F11-g01.r2")
    before = _turn(_req(capture, "pass1")["messages"])[2][RETRIEVAL]
    assert "Relevant prose from your vault" in before
    for site in ("pass1", "pass2_gold"):
        after = _turn(_req(oracles.apply_condition(capture, "C1"), site)["messages"])[2]
        assert after[RETRIEVAL] == _expected_memory_block(capture)
        assert "Relevant knowledge from your graph" in after[RETRIEVAL]
        assert "Lake Verna" in after[RETRIEVAL]


def test_c1_with_no_gold_facts_leaves_the_retrieval_slot_empty(captures):
    capture = _cap(captures, "F5-g01.r2")
    assert capture["case"]["gold"]["required_facts"] == []
    after = _req(oracles.apply_condition(capture, "C1"), "pass1")
    assert after["messages"][-1]["content"] == capture["case"]["turn"]


def test_c1_refuses_a_gold_fact_missing_from_the_fixtures(captures):
    capture = _cap(captures, "F10-g01.r1")
    capture["case"]["gold"]["required_facts"] = ["person.nobody"]
    with pytest.raises(oracles.OracleError, match="person.nobody"):
        oracles.apply_condition(capture, "C1")


# --------------------------------------------------------------------------- C2


def _function_tools(capture: dict) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": row["name"],
                "description": row["description"],
                "parameters": row["refined_schema"],
            },
        }
        for row in capture["tool_surface"]["capabilities"]
    ]


@pytest.mark.asyncio
async def test_c2_renders_capability_tools_from_to_args_schema(captures, tmp_path):
    capture = _cap(captures, "F3-g01.r2")
    out = oracles.apply_condition(capture, "C2")
    tools = _req(out, "pass1")["tools"]
    base = capture["bypass_pass1"]["llm_request"]["tools"]
    assert tools[: len(base)] == base
    added = tools[len(base) :]
    assert added == _function_tools(capture)
    async with open_dispatcher(capture, embedder=embedder(), workdir=tmp_path) as dispatcher:
        expected = {
            spec.name: to_args_schema(spec, capability.refine_schema)
            for capability in dispatcher.world.capabilities
            for spec in capability.tools()
        }
    assert {t["function"]["name"]: t["function"]["parameters"] for t in added} == expected


def _assert_replays_the_bypass(capture: dict) -> None:
    """C2 and C5 return the bypass request, conditioned, as the one `pass1` entry."""
    bypass = capture["bypass_pass1"]
    assert _find(bypass["llm_request"]["messages"], ACTIONS) is None, "no route, no actions"
    for condition in ("C2", "C5"):
        out = oracles.apply_condition(capture, condition, life_facts=LIFE_FACTS)
        assert [r["site"] for r in out["requests"]] == ["pass1"], condition
        (entry,) = out["requests"]
        assert entry["kwargs"] == bypass["kwargs"], condition
        assert entry["llm_request"] == _t(bypass["llm_request"], condition, capture, LIFE_FACTS)
        assert out["bypass_pass1"] == bypass, "the bypass request is kept as rendered"
        assert validate(REC_CAPTURE, out) == []
    request = _req(oracles.apply_condition(capture, "C2"), "pass1")
    assert request["messages"] == bypass["llm_request"]["messages"]
    assert request["tools"] == [*bypass["llm_request"]["tools"], *_function_tools(capture)]


def test_c2_on_a_decoder_only_capture_replays_the_bypass_request(captures):
    capture = _cap(captures, LIGHTS_DECODER)
    assert [r["site"] for r in capture["requests"]] == ["decoder"]
    _assert_replays_the_bypass(capture)


def test_c2_on_a_routed_also_reply_capture_replays_the_bypass_request(captures):
    capture = _cap(captures, "F3-g01.r2")
    assert [r["site"] for r in capture["requests"]] == ["decoder", "pass1"]
    assert _find(_req(capture, "pass1")["messages"], ACTIONS) is not None
    _assert_replays_the_bypass(capture)


def test_c2_on_a_routed_capture_without_the_bypass_request_is_refused(captures):
    for key in (LIGHTS_DECODER, "F3-g01.r2"):
        capture = _cap(captures, key)
        del capture["bypass_pass1"]
        for condition in ("C2", "C5"):
            with pytest.raises(oracles.OracleError, match=r"bypass_pass1.*re-render"):
                oracles.apply_condition(capture, condition, life_facts=LIFE_FACTS)
        null = oracles.apply_condition(capture, "C2-null")
        assert [r["site"] for r in null["requests"]] == [r["site"] for r in capture["requests"]]


def test_c2_on_an_unrouted_capture_uses_its_own_pass_one(captures):
    capture = _cap(captures, "F10-g01.r2")
    assert not _routed(capture) and "bypass_pass1" not in capture
    assert [r["site"] for r in capture["requests"]] == ["pass1", "pass2_gold"]
    (pass1,) = (r for r in capture["requests"] if r["site"] == "pass1")
    for condition in ("C2", "C5"):
        out = oracles.apply_condition(capture, condition, life_facts=LIFE_FACTS)
        assert out["requests"] == [
            {
                "site": "pass1",
                "llm_request": _t(pass1["llm_request"], condition, capture, LIFE_FACTS),
                "kwargs": pass1["kwargs"],
            }
        ]


def test_c2_and_c5_records_are_idempotent(captures):
    for key in (LIGHTS_DECODER, "F3-g01.r2", "F10-g01.r2", "F1-g01.r1"):
        capture = _cap(captures, key)
        for condition in ("C2", "C5"):
            once = oracles.apply_condition(capture, condition, life_facts=LIFE_FACTS)
            twice = oracles.apply_condition(once, condition, life_facts=LIFE_FACTS)
            assert canonical_json(twice) == canonical_json(once), (key, condition)


def test_transform_request_refuses_a_decoder_request_under_c2_and_c5(captures):
    capture = _cap(captures, LIGHTS_DECODER)
    decoder = _req(capture, "decoder")
    for condition in ("C2", "C5"):
        with pytest.raises(oracles.OracleError, match="bypasses the decoder"):
            _t(decoder, condition, capture, LIFE_FACTS)
    assert _t(decoder, "C2-null", capture, LIFE_FACTS) == _t(decoder, "C0", capture)


def test_c2_null_on_a_decoder_only_capture_keeps_the_router_and_decoder(captures):
    capture = _cap(captures, LIGHTS_DECODER)
    for condition in ("C2-null", "C5-null"):
        out = oracles.apply_condition(capture, condition, life_facts=LIFE_FACTS)
        assert out["requests"] == capture["requests"], condition


def test_c2_null_keeps_the_decoder_and_the_actions_block(captures):
    capture = _cap(captures, "F3-g01.r2")
    out = oracles.apply_condition(capture, "C2-null")
    assert [r["site"] for r in out["requests"]] == ["decoder", "pass1"]
    assert _req(out, "decoder") == _req(capture, "decoder")
    assert _strip(_req(out, "pass1")["messages"]) == _req(capture, "pass1")["messages"]
    added = _req(out, "pass1")["tools"][len(_req(capture, "pass1")["tools"]) :]
    names = {t["function"]["name"] for t in added}
    surface = {row["name"] for row in capture["tool_surface"]["capabilities"]}
    assert added and not names & surface


# --------------------------------------------------------------------------- C3


def test_c3_profile_slot_equals_a_clean_capture(captures):
    live = _cap(captures, "F10-g01.r2")
    clean = _cap(captures, CLEAN)
    assert live["context_profile"] == "live" and clean["context_profile"] == "clean"
    for site in ("pass1", "pass2_gold"):
        after = _req(oracles.apply_condition(live, "C3", life_facts=LIFE_FACTS), site)
        assert _find(after["messages"], PROFILE) == _find(_req(clean, site)["messages"], PROFILE)
        assert _find(after["messages"], CONVENTIONS) is None


def test_c3_on_a_clean_capture_needs_no_life_sheet(captures):
    clean = _cap(captures, CLEAN)
    after = _req(oracles.apply_condition(clean, "C3"), "pass1")
    assert _find(after["messages"], PROFILE) == _find(_req(clean, "pass1")["messages"], PROFILE)


def test_c3_on_a_live_capture_without_the_life_sheet_is_refused(captures):
    with pytest.raises(oracles.OracleError, match="life"):
        oracles.apply_condition(_cap(captures, "F10-g01.r2"), "C3")


def test_c3_neutralises_the_templates_tech_examples(captures):
    assert oracles.TEMPLATE_REWRITES
    for old, new in oracles.TEMPLATE_REWRITES:
        assert old in _STATIC_SYSTEM_TEMPLATE_BODY, "a rewrite no longer matches production"
        assert old not in new
    capture = _cap(captures, "F11-g01.r2")
    before = _find(_req(capture, "pass1")["messages"], TEMPLATE) or next(
        m for m in _req(capture, "pass1")["messages"] if TEMPLATE in str(m["content"])
    )
    after_messages = _req(oracles.apply_condition(capture, "C3", life_facts=LIFE_FACTS), "pass1")
    after = next(m for m in after_messages["messages"] if TEMPLATE in str(m["content"]))
    expected = before["content"]
    for old, new in oracles.TEMPLATE_REWRITES:
        expected = expected.replace(old, new)
    assert after["content"] == expected
    for word in TECH_WORDS:
        assert not re.search(rf"\b{re.escape(word)}\b", after["content"]), word


# --------------------------------------------------------------------------- C4


def _expected_clock(case: dict) -> str:
    clock = case["state"]["clock"]
    local = datetime.fromisoformat(clock["now"])
    if local.tzinfo is not None:
        local = local.astimezone(ZoneInfo(clock["zone"]))
    return f"{local:%A}, {local:%Y-%m-%d}, {local:%H:%M} ({clock['zone']})"


def test_c4_adds_a_clock_part_with_the_cases_local_time(captures):
    capture = _cap(captures, "F3-g01.r2")
    after = _req(oracles.apply_condition(capture, "C4"), "pass1")
    start, words, blocks = _turn(after["messages"])
    assert blocks[CLOCK] == _expected_clock(capture["case"])
    assert blocks[CLOCK] == "Monday, 2026-03-16, 08:10 (America/Chicago)"
    assert list(blocks)[0] == CLOCK, "clock opens the delta, as `_DELTA_ORDER` puts it"
    assert oracles.clock_text(capture["case"]) == blocks[CLOCK]
    assert words == capture["case"]["turn"]


def test_c4_null_adds_a_content_free_clock_part_of_equal_length(captures):
    capture = _cap(captures, "F3-g01.r2")
    oracle = _turn(_req(oracles.apply_condition(capture, "C4"), "pass1")["messages"])[2]
    null = _turn(_req(oracles.apply_condition(capture, "C4-null"), "pass1")["messages"])[2]
    assert COUNTER.count(null[CLOCK]) == COUNTER.count(oracle[CLOCK])
    assert not re.search(r"\d", null[CLOCK]), "no date or time in the null"
    for day in ("monday", "march", "chicago"):
        assert day not in null[CLOCK].lower()


# --------------------------------------------------------------------------- C5


def test_c5_is_c1_to_c4_together(captures):
    for key in ("F3-g01.r2", "F10-g01.r2", "F11-g01.r2"):
        capture = _cap(captures, key)
        request = _req(capture, "pass1")
        composed = request
        for condition in ("C1", "C2", "C3", "C4"):
            composed = _t(composed, condition, capture, LIFE_FACTS)
        assert _t(request, "C5", capture, LIFE_FACTS) == composed
        null = request
        for condition in ("C1-null", "C2-null", "C3-null", "C4-null"):
            null = _t(null, condition, capture, LIFE_FACTS)
        assert _t(request, "C5-null", capture, LIFE_FACTS) == null


# --------------------------------------------------------------------------- properties

_TOUCHES = {
    "C1": ("turn",),
    "C1-null": ("turn",),
    "C4": ("turn",),
    "C4-null": ("turn",),
    "C2": (),
    "C2-null": (),
    "C3": ("conventions", "profile", "template"),
    "C3-null": ("conventions",),
    "C5": ("turn", "conventions", "profile", "template"),
    "C5-null": ("turn", "conventions"),
}
_TURN_LABEL = {"C1": RETRIEVAL, "C1-null": RETRIEVAL, "C4": CLOCK, "C4-null": CLOCK}
_TOOLS = {"C2", "C2-null", "C5", "C5-null"}


def test_each_transform_changes_only_its_slot(captures):
    for capture, request, life in _draws(captures):
        for condition in EDITS:
            for before in (request, _pass2(request)):
                after = _t(before, condition, capture, life)
                for field in before:
                    if field not in ("messages", "tools"):
                        assert after[field] == before[field], (condition, field)
                if condition not in _TOOLS:
                    assert after["tools"] == before["tools"], condition
                slots = _TOUCHES[condition]
                assert _strip(after["messages"], *slots) == _strip(before["messages"], *slots), (
                    capture["case_id"],
                    condition,
                )
                if condition in _TURN_LABEL:
                    _, words_b, blocks_b = _turn(before["messages"])
                    _, words_a, blocks_a = _turn(after["messages"])
                    assert words_a == words_b
                    label = _TURN_LABEL[condition]
                    assert {k: v for k, v in blocks_a.items() if k != label} == {
                        k: v for k, v in blocks_b.items() if k != label
                    }
                if condition == "C3-null":
                    a = _find(after["messages"], CONVENTIONS)
                    b = _find(before["messages"], CONVENTIONS)
                    assert (a is None) == (b is None)
                    if a is not None:
                        changed = [
                            (x, y)
                            for x, y in zip(
                                b["content"].split("\n\n"), a["content"].split("\n\n"), strict=True
                            )
                            if x != y
                        ]
                        assert len(changed) == 1 and len(changed[0][0]) == len(changed[0][1])


def test_each_transform_is_idempotent(captures):
    for capture, request, life in _draws(captures):
        for condition in TRANSFORMS:
            once = _t(request, condition, capture, life)
            assert _t(once, condition, capture, life) == once, (capture["case_id"], condition)


def test_each_transform_applies_identically_to_pass_two(captures):
    for capture, request, life in _draws(captures):
        for condition in TRANSFORMS:
            via_pass1 = _pass2(_t(request, condition, capture, life))
            direct = _t(_pass2(request), condition, capture, life)
            assert direct == via_pass1, (capture["case_id"], condition)


def _slot_lengths(request: dict) -> dict[str, int]:
    blocks = _turn(request["messages"])[2]
    conventions = _find(request["messages"], CONVENTIONS)
    return {
        "retrieval": COUNTER.count(blocks.get(RETRIEVAL, "")),
        "clock": COUNTER.count(blocks.get(CLOCK, "")),
        "tools": _tools_tokens(request),
        "conventions": COUNTER.count(conventions["content"]) if conventions else 0,
    }


def _within(null: int, reference: int) -> bool:
    return abs(null - reference) <= oracles.NULL_TOLERANCE * reference


def test_each_null_keeps_its_slots_token_length_within_two_percent(captures):
    checked = 0
    for capture, request, life in _draws(captures):
        c0 = _slot_lengths(request)
        for oracle in ORACLE_CONDITIONS:
            ref = _slot_lengths(_t(request, oracle, capture, life))
            null = _slot_lengths(_t(request, NULL_OF[oracle], capture, life))
            slots = {
                "C1": ("retrieval",),
                "C2": ("tools",),
                "C3": ("conventions",),
                "C4": ("clock",),
                "C5": ("retrieval", "tools", "conventions", "clock"),
            }[oracle]
            for slot in slots:
                reference = c0[slot] if slot == "conventions" else ref[slot]
                assert _within(null[slot], reference), (capture["case_id"], oracle, slot)
                measured = oracles.slot_tokens(_t(request, NULL_OF[oracle], capture, life), slot)
                assert measured == null[slot]
                checked += reference > 0
    assert checked > 50, "the draws exercise non-empty slots"


def test_nulls_add_no_fact_or_tool_a_gold_names(captures):
    for capture, request, life in _draws(captures):
        terms = _gold_terms(capture)
        before = _turn(request["messages"])[2]
        base_tools = {t["function"]["name"] for t in request["tools"] or []}
        conventions_before = (_find(request["messages"], CONVENTIONS) or {}).get("content", "")
        for null in NULL_OF.values():
            after = _t(request, null, capture, life)
            blocks = _turn(after["messages"])[2]
            added_tools = [
                t for t in after["tools"] or [] if t["function"]["name"] not in base_tools
            ]
            conventions = (_find(after["messages"], CONVENTIONS) or {}).get("content", "")
            # The header quotes the turn, which C1 shares; the null's own content is the facts.
            retrieval = blocks.get(RETRIEVAL, "").split("\n", 1)[-1]
            for term in terms:
                pattern = re.compile(rf"\b{re.escape(term)}\b", re.I)
                if blocks.get(RETRIEVAL) != before.get(RETRIEVAL):
                    assert not pattern.search(retrieval), (null, term)
                assert not pattern.search(blocks.get(CLOCK, "")), (null, term)
                assert not pattern.search(json.dumps(added_tools)), (null, term)
                assert len(pattern.findall(conventions)) <= len(
                    pattern.findall(conventions_before)
                ), (null, term)


def test_invented_content_is_seeded_by_the_case_id(captures):
    first = _cap(captures, "F10-g01.r2")
    second = _cap(captures, "F11-g01.r2")
    for capture in (first, second):
        capture["case"]["gold"]["required_facts"] = [capture["fixtures"]["facts"][0]["fact_id"]]
    again = oracles.apply_condition(first, "C5-null", life_facts=LIFE_FACTS)
    assert canonical_json(again) == canonical_json(
        oracles.apply_condition(copy.deepcopy(first), "C5-null", life_facts=LIFE_FACTS)
    )
    other = copy.deepcopy(first)
    other["case_id"] = other["case"]["case_id"] = "F10-g99.r2"
    a = _turn(_req(again, "pass1")["messages"])[2][RETRIEVAL]
    b = _turn(_req(oracles.apply_condition(other, "C1-null"), "pass1")["messages"])[2][RETRIEVAL]
    assert a != b
