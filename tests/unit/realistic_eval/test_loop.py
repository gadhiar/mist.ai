"""The continuation: the arm's own pass-1 calls run on a fresh world, and pass 2 follows them.

Pass 2 is built from the condition-transformed pass-1 request with `dispatch.pass2_request`,
carries the condition's transform and no tools, and is skipped when pass 1 makes no call, as
production skips it. Rows are `rec-run/1`, one per site, and the grader reads them.
"""

from __future__ import annotations

import contextlib
import json

import pytest

from backend.chat.conversation_handler import _DELTA_LABELS
from backend.errors import MistError
from backend.llm.models import LLMRequest
from scripts.realistic_eval import dispatch, grade, loop, oracles
from scripts.realistic_eval.arms import llama_arm
from scripts.realistic_eval.schema import REC_RUN, validate
from tests.mocks.config import build_test_config
from tests.unit.realistic_eval.test_llama_arm import (  # noqa: F401 (fixtures)
    LIGHTS_DECODER,
    TYPED,
    VOICE,
    arm_config,
    calls_reply,
    captures,
    continuation,
    gold_responder,
    replay,
    server,
    text_reply,
)
from tests.unit.realistic_eval.test_render import LIFE_FACTS, embedder

CLOCK = _DELTA_LABELS["clock"]


def _pass1(record: dict) -> dict:
    (entry,) = (r for r in record["requests"] if r["site"] == "pass1")
    return entry["llm_request"]


@pytest.mark.asyncio
@pytest.mark.parametrize("condition", ["C4", "C1", "C4-null"])
async def test_pass2_carries_the_conditions_transform_and_no_tools(
    captures, server, condition
):
    capture = captures[TYPED]
    server.responder = gold_responder(capture["case"])
    rows = await replay(capture, server.base_url, condition=condition)

    assert [row["site"] for row in rows] == ["pass1", "pass2"]
    assert all(row["condition"] == condition for row in rows)
    pass1_body, pass2_body = server.requests
    assert "tools" not in pass2_body and "tool_choice" not in pass2_body
    conditioned = _pass1(oracles.apply_condition(capture, condition))
    assert pass1_body["messages"] == conditioned["messages"]
    assert pass2_body["messages"][: len(conditioned["messages"])] == conditioned["messages"]
    if condition.startswith("C4"):
        assert any(CLOCK in str(m["content"]) for m in pass2_body["messages"])
    # Pass 2 is already under the condition: transforming it again changes nothing.
    sent = LLMRequest(
        messages=pass2_body["messages"],
        temperature=pass2_body["temperature"],
        max_tokens=pass2_body["max_tokens"],
    )
    again = oracles.transform_request(sent, condition, capture)
    assert again.messages == sent.messages and again.tools is None
    # The calls and results are the arm's own, in production's format.
    tail = pass2_body["messages"][len(conditioned["messages"]) :]
    assert tail[0]["role"] == "assistant"
    assert [c["function"]["name"] for c in tail[0]["tool_calls"]] == [
        c["name"] for c in capture["case"]["gold"]["calls"]
    ]
    assert [m["role"] for m in tail[1:]] == ["tool"] * len(capture["case"]["gold"]["calls"])


@pytest.mark.asyncio
async def test_pass2_under_c3_reads_the_life_facts(captures, server):
    capture = captures[TYPED]
    server.responder = gold_responder(capture["case"])
    arm = llama_arm.build_arm(arm_config(server.base_url))
    try:
        rows = await loop.run_key(
            arm,
            capture,
            oracles.apply_condition(capture, "C3", life_facts=LIFE_FACTS),
            condition="C3",
            sample=0,
            sampling="greedy",
            continuation=continuation(),
            life_facts=LIFE_FACTS,
        )
    finally:
        await arm.aclose()
    assert [row["site"] for row in rows] == ["pass1", "pass2"]
    assert all(row["error"] is None for row in rows)
    conditioned = _pass1(oracles.apply_condition(capture, "C3", life_facts=LIFE_FACTS))
    prefix = server.requests[1]["messages"][: len(conditioned["messages"])]
    assert prefix == conditioned["messages"]


@pytest.mark.asyncio
async def test_no_call_in_pass1_means_its_content_is_the_reply_and_no_pass2(captures, server):
    capture = captures[TYPED]
    server.push(text_reply("I am not sure."))
    rows = await replay(capture, server.base_url)
    (pass1,) = rows
    assert len(server.requests) == 1
    assert pass1["site"] == "pass1"
    assert pass1["output"]["content"] == "I am not sure."
    assert pass1["output"]["tool_calls"] == []


@pytest.mark.asyncio
async def test_each_key_dispatches_on_a_fresh_world(captures, server):
    capture = captures[TYPED]
    server.responder = gold_responder(capture["case"])
    opened: list[str] = []

    @contextlib.asynccontextmanager
    async def spy(record, **kwargs):
        opened.append(str(kwargs["workdir"]))
        assert record["case_id"] == capture["case_id"]
        async with dispatch.open_dispatcher(record, **kwargs) as dispatcher:
            yield dispatcher

    arm = llama_arm.build_arm(arm_config(server.base_url))
    conditioned = oracles.apply_condition(capture, "C0")
    try:
        for sample in (0, 1):
            await loop.run_key(
                arm,
                capture,
                conditioned,
                condition="C0",
                sample=sample,
                sampling="production",
                continuation=loop.Continuation(
                    embedder=embedder(), base_config=build_test_config(), open_world=spy
                ),
            )
    finally:
        await arm.aclose()
    assert len(opened) == 2 and len(set(opened)) == 2


@pytest.mark.asyncio
async def test_a_dispatch_failure_is_a_pass2_error_row(captures, server):
    capture = captures[TYPED]
    server.responder = gold_responder(capture["case"])

    class Broken(MistError):
        pass

    @contextlib.asynccontextmanager
    async def broken(record, **kwargs):
        raise Broken("no world")
        yield  # pragma: no cover

    arm = llama_arm.build_arm(arm_config(server.base_url))
    try:
        rows = await loop.run_key(
            arm,
            capture,
            oracles.apply_condition(capture, "C0"),
            condition="C0",
            sample=0,
            sampling="production",
            continuation=loop.Continuation(embedder=embedder(), open_world=broken),
        )
    finally:
        await arm.aclose()
    pass1, pass2 = rows
    assert pass1["error"] is None
    assert pass2["site"] == "pass2" and pass2["output"] is None
    assert pass2["error"] == "dispatch: Broken"
    assert len(server.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [TYPED, VOICE, LIGHTS_DECODER])
async def test_rows_are_rec_run_records_the_grader_reads(captures, server, key):
    capture = captures[key]
    server.responder = gold_responder(capture["case"])
    rows = await replay(capture, server.base_url, sample=2)
    for row in rows:
        assert validate(REC_RUN, row) == [], row["site"]
        assert (row["case_id"], row["arm"], row["condition"], row["sample"]) == (
            capture["case_id"],
            "A-test",
            "C0",
            2,
        )
        assert row["site"] in grade.REPLAY_SITES
        assert row["sampling"] == "production"
        assert row["capture_sha256"] == capture["sha256"]
        assert row["departures"] == {} and row["cost_usd"] is None
    report = grade.grade_runs(
        [capture["case"]], rows, life_facts=LIFE_FACTS, captures={capture["case_id"]: capture}
    )
    assert not report.failures, dict(report.failures)
    (combined,) = (r for r in report.rows if r["site"] == "case")
    assert combined["sites"] == [row["site"] for row in rows]


def test_rows_hold_no_wire_text(captures):
    """A row names its requests by hash only, so a run file never duplicates the prompts."""
    row = loop.run_row(
        loop.RunKey("c", "A-test", "C0", 0),
        "pass1",
        0,
        LLMRequest(messages=[{"role": "user", "content": "secret words"}]),
        llama_arm.SiteResult(
            output=None,
            latency=dict.fromkeys(llama_arm.LATENCY_FIELDS),
            models_seen=[],
            error="APIConnectionError",
            wire=({"messages": [{"role": "user", "content": "secret words"}]},),
            tool_calls=[],
            malformed=False,
        ),
        sampling="greedy",
        capture_sha256="0" * 64,
    )
    assert "secret words" not in json.dumps(row)
    assert validate(REC_RUN, row) == []


@pytest.mark.asyncio
async def test_the_bypass_pass1_is_replayed_when_the_conditioned_record_holds_it(
    captures, server
):
    """Whatever sites the conditioned record holds are the sites replayed (C2's bypass)."""
    capture = captures[TYPED]
    conditioned = oracles.apply_condition(capture, "C2")
    assert [r["site"] for r in conditioned["requests"]] == ["pass1", "pass2_gold"]
    server.push(calls_reply([("c9", "query_vault", '{"query": "lake"}')]))
    server.push(text_reply("Here."))
    arm = llama_arm.build_arm(arm_config(server.base_url))
    try:
        rows = await loop.run_key(
            arm,
            capture,
            conditioned,
            condition="C2",
            sample=0,
            sampling="greedy",
            continuation=continuation(),
        )
    finally:
        await arm.aclose()
    assert [row["site"] for row in rows] == ["pass1", "pass2"]
    capability_names = {row["name"] for row in capture["tool_surface"]["capabilities"]}
    assert capability_names <= {t["function"]["name"] for t in server.requests[0]["tools"]}
    assert "tools" not in server.requests[1]
