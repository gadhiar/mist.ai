"""The stub MCP server serves each run key's tools and runs calls on the key's own world.

The server runs in-process under uvicorn on a loopback port, and an in-process `mcp` client
talks to it over the streamable HTTP transport with the initialize handshake, as Claude Code
does. Plans come from `cc prepare` over the captures `test_cc_prepare.py` renders.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import uvicorn
from mcp import Client
from mcp.shared.exceptions import MCPError

from backend.llm.models import ToolCall as LLMToolCall
from scripts.realistic_eval import mcp_stub, oracles
from scripts.realistic_eval.cc import prepare
from scripts.realistic_eval.cc.parse import args_sha256
from scripts.realistic_eval.dispatch import open_dispatcher
from scripts.realistic_eval.schema import read_json, sha256_hex
from tests.mocks.config import build_test_config
from tests.unit.realistic_eval.test_cc_prepare import (
    HISTORY,
    TYPED,
    capture_all,
    write_captures,
)
from tests.unit.realistic_eval.test_render import embedder

TIMER = ("timers.start", {"minutes": 12, "label": "pasta"})
LIST = ("timers.list", {})
KNOWLEDGE = ("query_knowledge_graph", {"query": "Lena"})


@pytest.fixture(scope="module")
def captures(tmp_path_factory) -> dict[str, dict]:
    return capture_all(tmp_path_factory.mktemp("stub-captures"))


@pytest.fixture
def home(tmp_path, captures) -> Path:
    root = tmp_path / "home"
    root.mkdir()
    write_captures(root / "captures", captures)
    return root


def _prepare(home: Path, captures: dict, model: str, case_ids=(TYPED,)) -> list[dict]:
    plan = prepare.Plan(
        root=home,
        out=home / "cc" / "plans" / model,
        model=model,
        effort="low",
        condition="C0",
        mcp_base="http://127.0.0.1:8770",
    )
    records, _ = prepare.prepare_all([captures[c] for c in case_ids], plan)
    return records


def _state(home: Path, tmp_path: Path) -> mcp_stub.StubState:
    return mcp_stub.StubState(
        captures=home / "captures",
        root=home,
        embedder=embedder(),
        base_config=build_test_config(),
        log_path=home / mcp_stub.DEFAULT_LOG,
        scratch=tmp_path,
    )


@contextlib.asynccontextmanager
async def serving(state: mcp_stub.StubState) -> AsyncIterator[str]:
    config = uvicorn.Config(
        mcp_stub.build_app(state), host="127.0.0.1", port=0, log_level="warning", lifespan="on"
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    for _ in range(500):
        if server.started:
            break
        await asyncio.sleep(0.02)
    assert server.started, "the stub server did not start"
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task
        await state.aclose()


def _client(base: str, key: str) -> Client:
    return Client(f"{base}/mcp/{key}", mode="legacy")


async def _call(client: Client, call: tuple[str, dict]):
    return await client.call_tool(call[0], call[1])


def _leaves(error: BaseException) -> list[BaseException]:
    """The client's transport task groups wrap a refused initialize; these are its causes."""
    if isinstance(error, BaseExceptionGroup):
        return [leaf for inner in error.exceptions for leaf in _leaves(inner)]
    return [error]


def _text(result) -> str:
    return "".join(block.text for block in result.content)


# --------------------------------------------------------------------------- tools/list


@pytest.mark.asyncio
async def test_tools_list_is_byte_equal_to_the_prepared_requests_tools(home, tmp_path, captures):
    (record,) = _prepare(home, captures, "sonnet")
    # The capture as the `capture` CLI wrote it, which is the request `cc prepare` hashed.
    written = read_json(home / "captures" / f"{TYPED}.json")
    conditioned = oracles.apply_condition(written, "C0")
    (entry,) = (e for e in conditioned["requests"] if e["site"] == "pass1")
    assert sha256_hex(entry["llm_request"]) == record["request_sha256"]
    expected = entry["llm_request"]["tools"]
    state = _state(home, tmp_path)
    async with serving(state) as base, _client(base, record["run_key"]) as client:
        listed = (await client.list_tools()).tools
    assert [t.name for t in listed] == [t["function"]["name"] for t in expected]
    for tool, want in zip(listed, expected, strict=True):
        assert tool.description == want["function"]["description"]
        assert json.dumps(tool.input_schema) == json.dumps(want["function"]["parameters"])
    assert sorted(t.name for t in listed) == sorted(record["name_table"].values())


# --------------------------------------------------------------------------- tools/call


@pytest.mark.asyncio
async def test_tools_call_runs_on_the_fixture_world_and_logs_counts_only(home, tmp_path, captures):
    (record,) = _prepare(home, captures, "sonnet")
    key = record["run_key"]
    state = _state(home, tmp_path)
    async with serving(state) as base, _client(base, key) as client:
        result = await _call(client, KNOWLEDGE)
        missing = await client.call_tool("no_such_tool", {})
    assert result.is_error is False and "Lena" in _text(result)
    assert missing.is_error is True
    lines = [
        json.loads(line)
        for line in (home / mcp_stub.DEFAULT_LOG).read_text(encoding="utf-8").splitlines()
    ]
    assert lines == [
        {
            "run_key": key,
            "attempt": 1,
            "seq": 1,
            "tool": "query_knowledge_graph",
            "args_sha256": args_sha256({"query": "Lena"}),
            "ok": True,
            "error_code": None,
        },
        {
            "run_key": key,
            "attempt": 1,
            "seq": 2,
            "tool": "no_such_tool",
            "args_sha256": args_sha256({}),
            "ok": False,
            "error_code": "tool_not_found",
        },
    ]
    assert "Lena" not in (home / mcp_stub.DEFAULT_LOG).read_text(encoding="utf-8")
    assert state.summary() == "worlds 1, retries 0, calls 2, ok 1, failed 1, refused_keys 0"


@pytest.mark.asyncio
async def test_two_keys_never_share_a_world_and_a_retried_key_starts_fresh(
    home, tmp_path, captures
):
    (sonnet,) = _prepare(home, captures, "sonnet")
    (opus,) = _prepare(home, captures, "opus")
    a, b = sonnet["run_key"], opus["run_key"]
    state = _state(home, tmp_path)
    async with serving(state) as base:
        async with _client(base, a) as client_a, _client(base, b) as client_b:
            started = await _call(client_a, TIMER)
            listed_a = _text(await _call(client_a, LIST))
            listed_b = _text(await _call(client_b, LIST))
            world_a, world_b = state.world_of(a), state.world_of(b)
            assert world_a is not world_b
            assert world_a.dispatcher.world is not world_b.dispatcher.world
            assert world_a.workdir != world_b.workdir
        assert started.is_error is False
        assert listed_a != listed_b, "the timer started under one key is not in the other's world"
        async with _client(base, a) as retried:
            fresh = _text(await _call(retried, LIST))
            assert state.world_of(a) is not world_a and state.world_of(a).attempt == 2
    assert fresh == listed_b, "the retried key's world holds no timer from its first attempt"
    assert state.counts["retries"] == 1


@pytest.mark.asyncio
async def test_interleaved_keys_give_a_pinned_local_dispatchs_results(home, tmp_path, captures):
    records = _prepare(home, captures, "sonnet", (TYPED, HISTORY))
    keys = {r["case_id"]: r["run_key"] for r in records}
    calls = [TIMER, KNOWLEDGE, LIST]
    state = _state(home, tmp_path)

    async def drive(client: Client) -> list[str]:
        out = []
        for call in calls:
            out.append(_text(await _call(client, call)))
            await asyncio.sleep(0)
        return out

    async with (
        serving(state) as base,
        _client(base, keys[TYPED]) as one,
        _client(base, keys[HISTORY]) as two,
    ):
        served = await asyncio.gather(drive(one), drive(two))

    for case_id, got in zip((TYPED, HISTORY), served, strict=True):
        conditioned = oracles.apply_condition(captures[case_id], "C0")
        async with open_dispatcher(
            conditioned,
            embedder=embedder(),
            workdir=tmp_path / f"local-{case_id}",
            base_config=build_test_config(),
            pin=True,
        ) as dispatcher:
            local = []
            for seq, (name, arguments) in enumerate(calls, start=1):
                (result,) = await dispatcher.run(
                    [LLMToolCall(id=f"call-{seq}", name=name, arguments=dict(arguments))]
                )
                local.append(result.content)
        assert got == local


# --------------------------------------------------------------------------- keys


@pytest.mark.asyncio
async def test_a_key_prepared_after_start_resolves_and_an_unknown_key_is_refused(
    home, tmp_path, captures
):
    state = _state(home, tmp_path)
    async with serving(state) as base:
        with pytest.raises(BaseExceptionGroup) as raised:
            async with _client(base, "A-Sonnet.low.C0.nobody") as client:
                await client.list_tools()
        (refusal,) = _leaves(raised.value)
        assert isinstance(refusal, MCPError) and "no arm run" in str(refusal)
        (record,) = _prepare(home, captures, "opus")
        async with _client(base, record["run_key"]) as client:
            assert (await client.list_tools()).tools
    assert state.counts["refused_keys"] >= 1


def test_host_defaults_to_all_interfaces_for_the_published_port():
    args = mcp_stub._parser().parse_args(["--captures", "c", "--root", "r"])
    assert args.host == "0.0.0.0"
    assert args.port == 8770
    assert args.log == "cc/stub/calls.jsonl"
