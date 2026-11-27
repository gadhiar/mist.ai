"""The dispatcher runs an arm's calls on a capture's own world and builds production's pass 2."""

from __future__ import annotations

import pytest

from backend.llm.models import LLMRequest
from backend.llm.models import ToolCall as LLMToolCall
from scripts.realistic_eval import dispatch, render
from tests.mocks.config import build_test_config
from tests.unit.realistic_eval.test_render import (
    RENDER_COMMIT,
    case_by_id,
    embedder,
    write_inputs,
)


@pytest.fixture
def inputs_dir(tmp_path, fixtures_dir):
    return write_inputs(tmp_path / "inputs", fixtures_dir)


async def _capture(synthetic_cases, case_id, inputs_dir, tmp_path) -> dict:
    case = case_by_id(synthetic_cases, case_id)
    return await render.capture_case(
        case,
        render.load_memory(inputs_dir, case),
        embedder=embedder(),
        render_commit=RENDER_COMMIT,
        workdir=tmp_path / "capture",
        base_config=build_test_config(),
    )


def _open(capture: dict, tmp_path, name: str = "dispatch"):
    return dispatch.open_dispatcher(
        capture,
        embedder=embedder(),
        workdir=tmp_path / name,
        base_config=build_test_config(),
    )


def _pass1(capture: dict) -> LLMRequest:
    (entry,) = (r for r in capture["requests"] if r["site"] == "pass1")
    return LLMRequest.model_validate(entry["llm_request"])


@pytest.mark.asyncio
async def test_knowledge_call_runs_the_real_retriever_over_the_fixture_graph(
    synthetic_cases, inputs_dir, tmp_path
):
    capture = await _capture(synthetic_cases, "F10-g01.r2", inputs_dir, tmp_path)
    call = LLMToolCall(id="arm-1", name="query_knowledge_graph", arguments={"query": "Lena"})
    async with _open(capture, tmp_path) as dispatcher:
        (result,) = await dispatcher.run([call])
    assert result.kind == "knowledge"
    assert result.tool_call_id == "arm-1" and result.name == "query_knowledge_graph"
    assert "Lena" in result.content
    assert result.record is None


@pytest.mark.asyncio
async def test_lights_call_runs_through_the_host_on_the_fixture_home(
    synthetic_cases, inputs_dir, tmp_path
):
    capture = await _capture(synthetic_cases, "F3-g01.r2", inputs_dir, tmp_path)
    call = LLMToolCall(
        id="arm-2", name="lights.power", arguments={"target": "kitchen ceiling", "on": True}
    )
    status = LLMToolCall(id="arm-3", name="lights.status", arguments={"target": "kitchen"})
    async with _open(capture, tmp_path) as dispatcher:
        power, read = await dispatcher.run([call, status])
        home = dispatcher.world.lights.home
        provider_calls = [(c.action, c.target) for c in dispatcher.world.lights.calls]
    assert power.kind == "capability" and power.record.tool == "lights.power"
    # Production's policy confirms a model's physical call (`confirm_inferred`) before it runs.
    assert power.record.outcome.status == "pending_confirmation"
    assert power.content and power.tool_call_id == "arm-2"
    states = {e["entity_id"]: e["state"] for e in home["entities"]}
    assert states["light.kitchen_ceiling"] == "off"
    assert read.record.outcome.status == "ok"
    assert provider_calls == [("status", "Kitchen")]


@pytest.mark.asyncio
async def test_unknown_tool_gets_productions_not_found_result(
    synthetic_cases, inputs_dir, tmp_path
):
    capture = await _capture(synthetic_cases, "F10-g01.r2", inputs_dir, tmp_path)
    call = LLMToolCall(id="arm-3", name="weather.forecast", arguments={})
    async with _open(capture, tmp_path) as dispatcher:
        (result,) = await dispatcher.run([call])
    assert result.kind == "knowledge"
    assert result.content.startswith("Tool not found: weather.forecast.")


@pytest.mark.asyncio
async def test_each_dispatcher_gets_a_fresh_world(synthetic_cases, inputs_dir, tmp_path):
    capture = await _capture(synthetic_cases, "F3-g01.r2", inputs_dir, tmp_path)
    call = LLMToolCall(id="a", name="lights.status", arguments={"target": "kitchen"})
    async with _open(capture, tmp_path, "one") as first:
        await first.run([call])
        assert first.world.lights.calls
    async with _open(capture, tmp_path, "two") as second:
        assert second.world.lights.calls == []


def test_pass2_request_follows_productions_format():
    pass1 = LLMRequest(
        messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        tools=[{"type": "function", "function": {"name": "query_vault"}}],
        temperature=0.7,
        max_tokens=512,
    )
    calls = [LLMToolCall(id="c1", name="query_vault", arguments={"query": "q"})]
    results = [dispatch.ToolResult("c1", "query_vault", "found it", "knowledge", None)]
    request = dispatch.pass2_request(pass1, calls, results, content=None)
    assert request.tools is None
    assert request.temperature == 0.7 and request.max_tokens == 512
    assert request.thinking is None
    assert request.messages[:2] == pass1.messages
    assert request.messages[2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [calls[0].to_openai_dict()],
    }
    assert request.messages[3] == {"role": "tool", "content": "found it", "tool_call_id": "c1"}
    assert pass1.messages == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]


@pytest.mark.asyncio
async def test_gold_continuation_rebuilds_the_captured_pass2(synthetic_cases, inputs_dir, tmp_path):
    """Gold calls dispatched here and pass 2 built here equal the pass 2 the turn built."""
    capture = await _capture(synthetic_cases, "F10-g01.r2", inputs_dir, tmp_path)
    pass1 = _pass1(capture)
    calls = [
        LLMToolCall(id=f"call_gold_{i}", name=c["name"], arguments=c["arguments"])
        for i, c in enumerate(capture["case"]["gold"]["calls"], start=1)
    ]
    async with _open(capture, tmp_path) as dispatcher:
        results = await dispatcher.run(calls)
    request = dispatch.pass2_request(pass1, calls, results, content=None)
    (captured,) = (r for r in capture["requests"] if r["site"] == "pass2_gold")
    assert request.model_dump(mode="json") == captured["llm_request"]
