"""The end-to-end driver runs a case's turn through MIST's real handler on a llama-server arm.

Every request goes to `FakeLlamaServer` (loopback, from `test_llama_arm.py`) through the arm's
own provider chain, at both LLM sites: the conversation provider and the decoder's
`interaction` tier. The fixture world, fixture graph and scratch vault are T2's, with the fake
embedder, so nothing here needs a GPU, a model or a Neo4j endpoint.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
from pathlib import Path

import pytest

from backend.capabilities.host import CapabilityHost
from backend.knowledge.storage import neo4j_connection
from scripts.realistic_eval import e2e, grade, render
from scripts.realistic_eval.arms import llama_arm
from scripts.realistic_eval.schema import REC_RUN, canonical_json, read_jsonl, validate
from tests.mocks.config import build_test_config
from tests.unit.realistic_eval.test_llama_arm import (
    FakeLlamaServer,
    arm_config,
    calls_reply,
    gold_responder,
    text_reply,
    wire_site,
)
from tests.unit.realistic_eval.test_render import (
    LIFE_FACTS,
    RENDER_COMMIT,
    case_by_id,
    embedder,
    write_inputs,
)

KNOWLEDGE = "F10-g01.r2"
FAST_PATH = "F1-g01.r1"
LIGHTS = "F1-g01.r2"
HISTORY = "F6-g01.r2"
DIMMER_TURN = "Could you make the kitchen lights dimmer?"
DIM = {"target": "kitchen", "brightness_pct": 40}


@pytest.fixture(name="server")
def server_fixture():
    fake = FakeLlamaServer().start()
    try:
        yield fake
    finally:
        fake.stop()


@pytest.fixture(name="inputs")
def inputs_fixture(tmp_path, fixtures_dir) -> Path:
    return write_inputs(tmp_path / "inputs", fixtures_dir)


@pytest.fixture(name="no_neo4j")
def no_neo4j_fixture(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a Neo4jConnection was constructed")

    monkeypatch.setattr(neo4j_connection.Neo4jConnection, "__init__", refuse)


def dimmer_case(cases: list[dict], *, kind: str = "act", calls: list[dict] | None = None) -> dict:
    """A typed lights turn the keyword router sends to the decoder."""
    case = case_by_id(cases, LIGHTS)
    case["turn"] = DIMMER_TURN
    case["gold"]["kind"] = kind
    case["gold"]["calls"] = (
        calls if calls is not None else [{"name": "lights.adjust", "arguments": DIM}]
    )
    return case


def allow_lights(tmp_path: Path) -> dict[str, str]:
    """An operator policy file that lets a decoded lights call run without a confirmation."""
    path = tmp_path / "policy.yaml"
    path.write_text("lights.adjust: allow\nlights.power: allow\n", encoding="utf-8")
    return {"MIST_CAPABILITY_POLICY_FILE": str(path)}


async def capture(case: dict, inputs: Path, tmp_path: Path) -> dict:
    return await render.capture_case(
        case,
        render.load_memory(inputs, case),
        embedder=embedder(),
        render_commit=RENDER_COMMIT,
        workdir=tmp_path / "capture",
        base_config=build_test_config(),
    )


async def drive(
    case: dict,
    inputs: Path,
    tmp_path: Path,
    base_url: str,
    *,
    sampling: str = "greedy",
    captured: dict | None = None,
    capability_env: dict[str, str] | None = None,
) -> dict:
    arm = llama_arm.build_arm(arm_config(base_url))
    try:
        row = await e2e.run_case(
            case,
            render.load_memory(inputs, case),
            arm,
            embedder=embedder(),
            workdir=tmp_path / "e2e",
            sampling=sampling,
            capture=captured,
            base_config=build_test_config(),
            capability_env=capability_env,
        )
    finally:
        await arm.aclose()
    assert validate(REC_RUN, row) == []
    assert (row["condition"], row["site"], row["sample"], row["arm"]) == (
        "E2E",
        "final",
        0,
        "A-test",
    )
    assert row["condition"] == grade.E2E_CONDITION and row["site"] == grade.E2E_SITE
    return row


# --------------------------------------------------------------------------- the gold path


@pytest.mark.asyncio
async def test_a_lights_act_case_is_decoded_and_executed_end_to_end(
    synthetic_cases, inputs, tmp_path, server
):
    case = dimmer_case(synthetic_cases)
    server.responder = gold_responder(case)
    row = await drive(
        case, inputs, tmp_path, server.base_url, capability_env=allow_lights(tmp_path)
    )

    # The decoder answered alone (an act's `also_reply` is false), on the arm, at temperature 0.
    assert [wire_site(body) for body in server.requests] == ["decoder"]
    assert server.requests[0]["temperature"] == 0.0
    (call,) = row["output"]["tool_calls"]
    assert (call["name"], call["arguments"], call["ok"]) == ("lights.adjust", DIM, True)
    assert row["output"]["content"]
    assert row["error"] is None
    stages = row["e2e"]["stages"]
    assert stages["routed"]["capabilities"] == ["lights"]
    assert [(p["tool"], p["status"], p["source"]) for p in stages["policy"]] == [
        ("lights.adjust", "ok", "model")
    ]
    assert row["e2e"]["departed_at"] is None
    assert row["latency"]["attempts"] == 1 and row["latency"]["total_ms"] is not None
    assert row["models_seen"] == ["fake-gemma-4"]

    report = grade.grade_runs([case], [row], life_facts=LIFE_FACTS)
    assert not report.failures, dict(report.failures)
    (combined,) = (r for r in report.rows if r["site"] == "case")
    assert combined["pass"] is True


@pytest.mark.asyncio
async def test_a_knowledge_answer_runs_pass1_tools_and_pass2_on_the_fixture_graph(
    synthetic_cases, inputs, tmp_path, server, no_neo4j
):
    case = case_by_id(synthetic_cases, KNOWLEDGE)
    captured = await capture(case, inputs, tmp_path)
    server.responder = gold_responder(case)
    row = await drive(case, inputs, tmp_path, server.base_url, captured=captured)

    assert [wire_site(body) for body in server.requests] == ["pass1", "pass2"]
    assert all(body["temperature"] == 0.0 for body in server.requests)
    calls = row["output"]["tool_calls"]
    assert [c["name"] for c in calls] == ["query_knowledge_graph", "query_vault"]
    assert all(c["ok"] is True for c in calls)
    assert calls[0]["arguments"] == case["gold"]["calls"][0]["arguments"]
    # The graph tool's own rendering over the fixture facts reached pass 2.
    tool_messages = [m for m in server.requests[1]["messages"] if m["role"] == "tool"]
    assert any("Related (1): Lena" in m["content"] for m in tool_messages)
    assert row["output"]["content"] == render.GOLD_REPLY
    assert row["e2e"]["departed_at"] is None
    assert [r["site"] for r in row["e2e"]["requests"]] == ["pass1", "pass2"]
    fidelity = row["e2e"]["fidelity"]
    assert fidelity["compared"] is True and fidelity["match"] is True
    assert {part: fidelity["parts"][part]["match"] for part in e2e.FIDELITY_PARTS} == {
        "messages": True,
        "tools": True,
        "sampling": True,
    }
    assert row["capture_sha256"] == captured["sha256"]
    assert case["turn"] not in json.dumps(row["e2e"])


@pytest.mark.asyncio
async def test_a_routed_turn_through_decoder_and_pass1_matches_its_capture(
    synthetic_cases, inputs, tmp_path, server
):
    """The proposal id in pass 1's actions block is a pinned id; the arm's client takes none."""
    case = dimmer_case(synthetic_cases, kind="answer")
    captured = await capture(case, inputs, tmp_path)
    server.responder = gold_responder(case)
    row = await drive(case, inputs, tmp_path, server.base_url, captured=captured)

    assert [wire_site(body) for body in server.requests] == ["decoder", "pass1"]
    assert row["e2e"]["fidelity"]["match"] is True
    assert row["e2e"]["departed_at"] is None


@pytest.mark.asyncio
async def test_production_sampling_sends_mists_own_temperature(
    synthetic_cases, inputs, tmp_path, server
):
    case = case_by_id(synthetic_cases, KNOWLEDGE)
    server.responder = gold_responder(case)
    row = await drive(case, inputs, tmp_path, server.base_url, sampling="production")
    temperature = build_test_config().llm.conversation_temperature
    assert [body["temperature"] for body in server.requests] == [temperature, temperature]
    assert row["sampling"] == "production"


@pytest.mark.asyncio
async def test_a_fast_path_case_never_reaches_the_arm(synthetic_cases, inputs, tmp_path, server):
    case = case_by_id(synthetic_cases, FAST_PATH)
    row = await drive(case, inputs, tmp_path, server.base_url)

    assert server.requests == []
    (call,) = row["output"]["tool_calls"]
    assert (call["name"], call["ok"], call["source"]) == ("lights.power", True, "fastpath")
    assert call["arguments"] == {"target": "kitchen", "on": False}
    assert row["e2e"]["stages"]["fast_path"] == "lights.power"
    assert row["e2e"]["departed_at"] is None
    assert row["latency"]["attempts"] == 0
    assert row["request_sha256"] is None


@pytest.mark.asyncio
async def test_history_reaches_the_turn_as_the_renderer_gives_it(
    synthetic_cases, inputs, tmp_path, server
):
    case = case_by_id(synthetic_cases, HISTORY)
    assert case["state"]["history"]
    server.responder = gold_responder(case)
    await drive(case, inputs, tmp_path, server.base_url)
    (pass1,) = (body for body in server.requests if wire_site(body) == "pass1")
    contents = [str(m["content"]) for m in pass1["messages"]]
    for entry in case["state"]["history"]:
        assert any(entry["text"] in content for content in contents)


# --------------------------------------------------------------------------- departures


@pytest.mark.asyncio
async def test_a_fast_path_off_the_gold_intent_departs_at_the_fast_path(
    synthetic_cases, inputs, tmp_path, server
):
    case = case_by_id(synthetic_cases, FAST_PATH)
    case["gold"]["kind"] = "chat"
    case["gold"]["calls"] = []
    row = await drive(case, inputs, tmp_path, server.base_url)
    assert row["e2e"]["departed_at"] == "fast_path"
    assert row["e2e"]["departure_reason"] == "fast_path_off_intent"


@pytest.mark.asyncio
async def test_a_router_that_picks_the_wrong_capability_departs_at_the_router(
    synthetic_cases, inputs, tmp_path, server
):
    case = dimmer_case(
        synthetic_cases, calls=[{"name": "timers.start", "arguments": {"minutes": 5}}]
    )
    server.responder = gold_responder(case)
    row = await drive(case, inputs, tmp_path, server.base_url)
    assert row["e2e"]["stages"]["routed"]["capabilities"] == ["lights"]
    assert row["e2e"]["departed_at"] == "router"
    assert row["e2e"]["departure_reason"] == "router_wrong"


@pytest.mark.asyncio
async def test_a_decode_with_the_wrong_target_departs_at_the_decoder(
    synthetic_cases, inputs, tmp_path, server
):
    case = dimmer_case(synthetic_cases)
    wrong = {"target": "bedroom", "brightness_pct": 40}
    decode = {"calls": [{"tool": "lights.adjust", "args": wrong}], "also_reply": False}
    server.push(text_reply(json.dumps(decode)))
    row = await drive(
        case, inputs, tmp_path, server.base_url, capability_env=allow_lights(tmp_path)
    )
    (call,) = row["output"]["tool_calls"]
    assert (call["name"], call["arguments"]) == ("lights.adjust", wrong)
    assert row["e2e"]["departed_at"] == "decoder"
    assert row["e2e"]["departure_reason"] == "decoder_args"


@pytest.mark.asyncio
async def test_a_policy_that_asks_on_an_act_gold_departs_at_the_policy(
    synthetic_cases, inputs, tmp_path, server
):
    """Production's default policy confirms a model-sourced lights change before it runs."""
    case = dimmer_case(synthetic_cases)
    server.responder = gold_responder(case)
    row = await drive(case, inputs, tmp_path, server.base_url)
    (call,) = row["output"]["tool_calls"]
    assert (call["name"], call["ok"], call["status"]) == (
        "lights.adjust",
        False,
        "pending_confirmation",
    )
    assert row["e2e"]["departed_at"] == "policy"
    assert row["e2e"]["departure_reason"] == "policy_asked"


@pytest.mark.asyncio
async def test_a_pass1_call_off_the_gold_departs_at_pass1(
    synthetic_cases, inputs, tmp_path, server
):
    case = case_by_id(synthetic_cases, KNOWLEDGE)
    server.push(calls_reply([("c1", "frontend.dismiss_cards", "{}")]), text_reply("Done."))
    row = await drive(case, inputs, tmp_path, server.base_url)
    assert [c["name"] for c in row["output"]["tool_calls"]] == ["frontend.dismiss_cards"]
    assert row["e2e"]["departed_at"] == "pass1"
    assert row["e2e"]["departure_reason"] == "pass1_calls"


@pytest.mark.asyncio
async def test_a_knowledge_call_that_errors_is_not_ok(synthetic_cases, inputs, tmp_path, server):
    """An argument the tool does not take raises in the handler, which answers `Tool error:`."""
    case = case_by_id(synthetic_cases, KNOWLEDGE)
    server.push(calls_reply([("c1", "query_vault", '{"wrong": "x"}')]), text_reply("Done."))
    row = await drive(case, inputs, tmp_path, server.base_url)
    (call,) = row["output"]["tool_calls"]
    assert (call["name"], call["arguments"], call["ok"]) == ("query_vault", {"wrong": "x"}, False)
    tool_messages = [m for m in server.requests[1]["messages"] if m["role"] == "tool"]
    assert tool_messages[0]["content"].startswith("Tool error:")


@pytest.mark.asyncio
async def test_an_empty_pass2_reply_departs_at_pass2(synthetic_cases, inputs, tmp_path, server):
    case = case_by_id(synthetic_cases, KNOWLEDGE)
    gold = case["gold"]["calls"]
    server.push(
        calls_reply([(f"c{i}", c["name"], json.dumps(c["arguments"])) for i, c in enumerate(gold)]),
        text_reply(" "),
    )
    row = await drive(case, inputs, tmp_path, server.base_url)
    assert row["e2e"]["departed_at"] == "pass2"
    assert row["e2e"]["departure_reason"] == "pass2_empty"


@pytest.mark.asyncio
async def test_a_malformed_round_production_does_not_recover_departs_at_pass1(
    synthetic_cases, inputs, tmp_path, server
):
    case = case_by_id(synthetic_cases, KNOWLEDGE)
    broken = [("c1", "query_vault", '{"query": "Lena')]
    server.push(calls_reply(broken), calls_reply(broken))
    row = await drive(case, inputs, tmp_path, server.base_url)
    assert len(server.requests) == 2
    assert row["error"] is None
    (call,) = row["output"]["tool_calls"]
    assert (call["name"], call["arguments"], call["ok"]) == (
        "query_vault",
        '{"query": "Lena',
        False,
    )
    assert row["output"]["content"] == ""
    assert row["e2e"]["departed_at"] == "pass1"
    assert row["e2e"]["departure_reason"] == "pass1_malformed"
    assert row["latency"]["attempts"] == 2


def test_the_host_seam_the_driver_observes():
    """The driver wraps this private method on its host; a change must fail here, not silently."""
    params = list(inspect.signature(CapabilityHost._run_calls).parameters)
    assert params == ["self", "session_id", "items", "offered", "repair", "received"]


@pytest.mark.asyncio
async def test_a_transport_failure_is_an_error_row(synthetic_cases, inputs, tmp_path):
    failing = FakeLlamaServer().start()  # no responder: every request is a 500
    try:
        row = await drive(
            case_by_id(synthetic_cases, KNOWLEDGE), inputs, tmp_path, failing.base_url
        )
    finally:
        failing.stop()
    assert row["error"] == "InternalServerError 500"
    assert row["output"] is None


# --------------------------------------------------------------------------- fidelity


@pytest.mark.asyncio
async def test_a_pass1_that_differs_from_the_capture_records_a_mismatch(
    synthetic_cases, inputs, tmp_path, server
):
    case = case_by_id(synthetic_cases, KNOWLEDGE)
    captured = copy.deepcopy(await capture(case, inputs, tmp_path))
    (pass1,) = (r for r in captured["requests"] if r["site"] == "pass1")
    pass1["llm_request"]["messages"][-1]["content"] += " TAMPERED-MARKER"
    server.responder = gold_responder(case)
    row = await drive(case, inputs, tmp_path, server.base_url, captured=captured)

    fidelity = row["e2e"]["fidelity"]
    assert fidelity["compared"] is True and fidelity["match"] is False
    parts = fidelity["parts"]
    assert (parts["messages"]["match"], parts["tools"]["match"], parts["sampling"]["match"]) == (
        False,
        True,
        True,
    )
    assert parts["messages"]["e2e_sha256"] != parts["messages"]["capture_sha256"]
    assert "TAMPERED-MARKER" not in json.dumps(row)


@pytest.mark.asyncio
async def test_no_capture_means_no_comparison(synthetic_cases, inputs, tmp_path, server):
    case = case_by_id(synthetic_cases, KNOWLEDGE)
    server.responder = gold_responder(case)
    row = await drive(case, inputs, tmp_path, server.base_url)
    assert row["e2e"]["fidelity"] == {"compared": False, "reason": "no_capture"}
    assert row["capture_sha256"] is None


# --------------------------------------------------------------------------- the CLI


def _write_cases(path: Path, cases: list[dict]) -> Path:
    path.write_text("".join(canonical_json(c) + "\n" for c in cases), encoding="utf-8")
    return path


def _write_arm(path: Path, base_url: str) -> Path:
    arm = {
        "arms": [
            {
                "name": "A-test",
                "base_url": base_url,
                "model": "test-model",
                "model_file": "unsloth/test-model.gguf",
                "image": "ghcr.io/ggml-org/llama.cpp:server-cuda-test",
                "server_args": ["--ctx-size", "32768"],
            }
        ]
    }
    path.write_text(json.dumps(arm), encoding="utf-8")
    return path


def _argv(cases: Path, arm: Path, inputs: Path, out: Path, *extra: str) -> list[str]:
    return [
        "--cases",
        str(cases),
        "--arm",
        str(arm),
        "--arm-name",
        "A-test",
        "--inputs",
        str(inputs),
        "--out",
        str(out),
        "--embedder",
        "fake",
        *extra,
    ]


def test_the_cli_runs_each_case_once_resumably_and_prints_counts_only(
    synthetic_cases, inputs, tmp_path, server, capsys
):
    chosen = [case_by_id(synthetic_cases, KNOWLEDGE), case_by_id(synthetic_cases, FAST_PATH)]
    cases = _write_cases(tmp_path / "cases.jsonl", chosen)
    server.responder = gold_responder(chosen[0])
    arm = _write_arm(tmp_path / "arms.json", server.base_url)
    out = tmp_path / "e2e.jsonl"

    code = e2e.main(_argv(cases, arm, inputs, out))
    printed = capsys.readouterr()
    assert code == 0, printed.err
    rows = read_jsonl(out)
    assert [r["case_id"] for r in rows] == [KNOWLEDGE, FAST_PATH]
    assert all(validate(REC_RUN, r) == [] for r in rows)
    assert all(r["condition"] == "E2E" and r["site"] == "final" for r in rows)
    text = printed.out + printed.err
    assert "cases run 2" in text and "failed 0" in text
    for case in chosen:
        assert case["turn"] not in text
    assert render.GOLD_REPLY not in text

    sent = len(server.requests)
    before = out.read_bytes()
    assert e2e.main(_argv(cases, arm, inputs, out)) == 0
    assert len(server.requests) == sent and out.read_bytes() == before
    assert "cases run 0, skipped done 2" in capsys.readouterr().out


def test_the_cli_compares_with_captures_when_given(synthetic_cases, inputs, tmp_path, server):
    case = case_by_id(synthetic_cases, KNOWLEDGE)
    captures = tmp_path / "captures"
    captures.mkdir()
    record = asyncio.run(capture(case, inputs, tmp_path))
    (captures / f"{case['case_id']}.json").write_text(canonical_json(record), encoding="utf-8")
    server.responder = gold_responder(case)
    cases = _write_cases(tmp_path / "cases.jsonl", [case])
    arm = _write_arm(tmp_path / "arms.json", server.base_url)
    out = tmp_path / "e2e.jsonl"
    assert e2e.main(_argv(cases, arm, inputs, out, "--captures", str(captures))) == 0
    (row,) = read_jsonl(out)
    assert row["e2e"]["fidelity"]["compared"] is True
    assert row["capture_sha256"] == record["sha256"]


def test_failed_cases_exit_5_and_a_rerun_replaces_them(synthetic_cases, inputs, tmp_path, capsys):
    case = case_by_id(synthetic_cases, KNOWLEDGE)
    cases = _write_cases(tmp_path / "cases.jsonl", [case])
    out = tmp_path / "e2e.jsonl"
    failing = FakeLlamaServer().start()
    try:
        arm = _write_arm(tmp_path / "arms.json", failing.base_url)
        assert e2e.main(_argv(cases, arm, inputs, out)) == 5
    finally:
        failing.stop()
    assert "failed 1" in capsys.readouterr().out
    assert [r["error"] for r in read_jsonl(out)] == ["InternalServerError 500"]

    good = FakeLlamaServer(gold_responder(case)).start()
    try:
        arm = _write_arm(tmp_path / "arms.json", good.base_url)
        assert e2e.main(_argv(cases, arm, inputs, out)) == 0
    finally:
        good.stop()
    (row,) = read_jsonl(out)
    assert row["error"] is None


@pytest.mark.parametrize("problem", ["arm_name", "cases", "sampling_mix", "captures"])
def test_bad_input_exits_2_and_sends_nothing(
    synthetic_cases, inputs, tmp_path, server, problem, capsys
):
    cases = _write_cases(tmp_path / "cases.jsonl", [case_by_id(synthetic_cases, KNOWLEDGE)])
    arm = _write_arm(tmp_path / "arms.json", server.base_url)
    out = tmp_path / "e2e.jsonl"
    argv = _argv(cases, arm, inputs, out)
    if problem == "arm_name":
        argv[argv.index("A-test")] = "A-missing"
    elif problem == "cases":
        cases.write_text("{not json\n", encoding="utf-8")
    elif problem == "sampling_mix":
        row = {"schema": REC_RUN, "case_id": KNOWLEDGE, "arm": "A-test", "condition": "E2E"}
        out.write_text(json.dumps({**row, "sample": 0, "sampling": "production"}) + "\n")
    elif problem == "captures":
        argv += ["--captures", str(tmp_path / "missing")]
    before = out.read_bytes() if out.exists() else None
    assert e2e.main(argv) == 2
    assert server.requests == []
    assert (out.read_bytes() if out.exists() else None) == before
    capsys.readouterr()
