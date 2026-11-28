"""The renderer runs MIST's real turn over a case's fixtures and records every LLM request."""

from __future__ import annotations

import copy
import inspect
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from backend.chat import context_budget
from backend.chat.conversation_handler import SPOKEN_REGISTER_TEXT
from backend.llm.llama_server_provider import LlamaServerProvider
from backend.llm.models import LLMRequest, ThinkingConfig
from scripts.realistic_eval import render
from scripts.realistic_eval.fixture_graph import ConceptEmbedder
from scripts.realistic_eval.schema import REC_CAPTURE, canonical_json, sha256_hex, validate
from tests.mocks.config import build_test_config
from tests.mocks.streaming_llm import FakeStreamingLLMProvider, ScriptedPass

RENDER_COMMIT = "0123456789abcdef0123456789abcdef01234567"

CONCEPTS = {
    "birthday": ["birthday", "born", "birth"],
    "sister": ["sister", "lena"],
    "lake": ["lake", "verna", "trip", "cabin"],
    "wedding": ["wedding", "venue", "guest", "marta"],
}

IDENTITY_NOTE = """---
type: identity
---

# Who the assistant is

A household assistant with a long memory. Invented for the eval tests.
"""


def _fact(fact_id: str, kind: str, subject: str, predicate: str, value: str) -> dict:
    return {
        "schema": "rec-life/1",
        "fact_id": fact_id,
        "kind": kind,
        "subject": subject,
        "predicate": predicate,
        "value": value,
        "source_ref": "synthetic",
        "approved_by": "tester",
        "approved_on": "2026-03-01",
    }


LIFE_FACTS = [
    _fact("person.sister", "person", "user", "has sister", "Lena"),
    _fact("event.sister-birthday", "event", "Lena", "birthday", "June 4"),
    _fact("person.friend-tomas", "person", "user", "has friend", "Tomas"),
    _fact("event.lake-verna-trip", "event", "user", "plans trip", "Lake Verna"),
    _fact("person.partner", "person", "user", "has partner", "Marta"),
    _fact("event.wedding", "event", "user", "plans wedding", "the old mill"),
    _fact("place.millbrook", "place", "Lena", "lives in", "Millbrook"),
    _fact("preference.music-jazz", "preference", "user", "likes music", "jazz"),
]


def write_inputs(root: Path, fixtures_dir: Path, *, facts: list[dict] = LIFE_FACTS) -> Path:
    """Write a synthetic data-home `inputs/` tree, as H6 and H4 lay it out."""
    live = root / "live"
    (live / "users").mkdir(parents=True)
    (live / "identity").mkdir()
    (root / "life").mkdir(parents=True)
    vault = fixtures_dir / "synthetic_vault"
    shutil.copyfile(vault / "MIST.md", live / "MIST.md")
    shutil.copyfile(vault / "users" / "user.md", live / "users" / "user.md")
    (live / "identity" / "mist.md").write_text(IDENTITY_NOTE, encoding="utf-8")
    persona = json.loads((fixtures_dir / "synthetic_persona.json").read_text(encoding="utf-8"))
    (live / "persona-context.json").write_text(json.dumps(persona), encoding="utf-8")
    clean = {**persona, "capabilities": []}
    (live / "persona-context.clean.json").write_text(json.dumps(clean), encoding="utf-8")
    lines = "".join(json.dumps(fact) + "\n" for fact in facts)
    (root / "life" / "life-facts.jsonl").write_text(lines, encoding="utf-8")
    return root


def case_by_id(cases: list[dict], case_id: str) -> dict:
    return copy.deepcopy(next(case for case in cases if case["case_id"] == case_id))


def embedder() -> ConceptEmbedder:
    return ConceptEmbedder(CONCEPTS)


@pytest.fixture
def inputs_dir(tmp_path, fixtures_dir) -> Path:
    return write_inputs(tmp_path / "inputs", fixtures_dir)


async def _capture(case: dict, inputs_dir: Path, tmp_path: Path, name: str = "w", **kw) -> dict:
    return await render.capture_case(
        case,
        render.load_memory(inputs_dir, case),
        embedder=embedder(),
        render_commit=RENDER_COMMIT,
        workdir=tmp_path / name,
        base_config=build_test_config(),
        **kw,
    )


def _sites(capture: dict) -> list[str]:
    return [request["site"] for request in capture["requests"]]


def _request(capture: dict, site: str) -> dict:
    (found,) = (r for r in capture["requests"] if r["site"] == site)
    return found


def test_build_kwargs_is_the_seam_the_recorder_calls():
    """The recorder calls this private method; a rename must fail here, not silently."""
    params = list(inspect.signature(LlamaServerProvider._build_kwargs).parameters)
    assert params == ["self", "request", "stream"]
    kwargs = LlamaServerProvider("http://llm.invalid", "m")._build_kwargs(
        LLMRequest(messages=[{"role": "user", "content": "hi"}]), True
    )
    assert kwargs["model"] == "m" and kwargs["stream"] is True


@pytest.mark.asyncio
async def test_typed_knowledge_case_records_pass1_pass2_and_the_reasoning_budget(
    synthetic_cases, inputs_dir, tmp_path
):
    case = case_by_id(synthetic_cases, "F10-g01.r2")
    capture = await _capture(case, inputs_dir, tmp_path)

    assert validate(REC_CAPTURE, capture) == []
    assert _sites(capture) == ["pass1", "pass2_gold"]
    pass1 = _request(capture, "pass1")
    # Pre-wrapper: a typed pass 1 leaves thinking unset, so the wrapper budgets it.
    assert pass1["llm_request"]["thinking"] is None
    assert pass1["llm_request"]["tools"]
    budget = build_test_config().llm.tool_thinking_budget_tokens
    assert pass1["kwargs"]["extra_body"] == {"reasoning_budget_tokens": budget}
    assert pass1["kwargs"]["tools"] == pass1["llm_request"]["tools"]
    assert pass1["kwargs"]["messages"] == pass1["llm_request"]["messages"]

    pass2 = _request(capture, "pass2_gold")
    assert pass2["llm_request"]["tools"] is None
    messages = pass2["llm_request"]["messages"]
    assert messages[: len(pass1["llm_request"]["messages"])] == pass1["llm_request"]["messages"]
    assistant = messages[len(pass1["llm_request"]["messages"])]
    assert [c["function"]["name"] for c in assistant["tool_calls"]] == [
        call["name"] for call in case["gold"]["calls"]
    ]
    tool_messages = [m for m in messages if m["role"] == "tool"]
    assert len(tool_messages) == len(case["gold"]["calls"])
    # The graph tool's own rendering over the fixture facts, not a stub's.
    assert any("Related (1): Lena" in m["content"] for m in tool_messages)

    assert capture["case"] == case
    assert capture["case_sha256"] == sha256_hex(case)
    assert capture["context_profile"] == "live"
    assert capture["stages"]["fast_path"] is None
    assert capture["render"]["commit"] == RENDER_COMMIT


@pytest.mark.asyncio
async def test_llm_request_round_trips_through_model_validate(
    synthetic_cases, inputs_dir, tmp_path
):
    capture = await _capture(case_by_id(synthetic_cases, "F10-g01.r2"), inputs_dir, tmp_path)
    for entry in capture["requests"]:
        rebuilt = LLMRequest.model_validate(entry["llm_request"])
        assert rebuilt.model_dump(mode="json") == entry["llm_request"]


@pytest.mark.asyncio
async def test_voice_pass1_equals_what_the_fake_provider_records(
    synthetic_cases, inputs_dir, tmp_path
):
    case = case_by_id(synthetic_cases, "F11-g01.r1")
    capture = await _capture(case, inputs_dir, tmp_path)
    pass1 = _request(capture, "pass1")
    assert pass1["kwargs"]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert any(SPOKEN_REGISTER_TEXT in str(m["content"]) for m in pass1["llm_request"]["messages"])

    fake = FakeStreamingLLMProvider([ScriptedPass(chunks=["Okay."])])
    memory = render.load_memory(inputs_dir, case)
    async with render.open_session(
        case,
        memory,
        embedder=embedder(),
        workdir=tmp_path / "fake",
        base_config=build_test_config(),
        provider=fake,
    ) as session:
        await session.run_turn()
    assert len(fake.calls) == 1
    assert fake.calls[0].model_dump(mode="json")["messages"] == pass1["llm_request"]["messages"]


@pytest.mark.asyncio
async def test_lights_case_routed_by_keyword_records_router_and_decoder(
    synthetic_cases, inputs_dir, tmp_path
):
    case = case_by_id(synthetic_cases, "F1-g01.r2")
    case["turn"] = "Could you make the kitchen lights dimmer?"
    case["gold"]["calls"] = [
        {"name": "lights.adjust", "arguments": {"target": "kitchen", "brightness_pct": 40}}
    ]
    capture = await _capture(case, inputs_dir, tmp_path)

    assert capture["stages"]["fast_path"] is None
    routed = capture["stages"]["routed"]
    assert routed["capabilities"][0] == "lights"
    assert routed["reasons"]["lights"].startswith("keyword:")
    assert "lights.adjust" in routed["offered"]
    assert _sites(capture) == ["decoder"]
    decoder = _request(capture, "decoder")
    assert decoder["llm_request"]["temperature"] == 0.0
    assert decoder["llm_request"]["max_tokens"] == 256
    assert decoder["llm_request"]["tools"] is None
    assert decoder["kwargs"]["response_format"]["type"] == "json_schema"
    assert decoder["kwargs"]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert [(p["tool"], p["status"], p["source"]) for p in capture["stages"]["policy"]] == [
        # The policy table's decision is part of the stage record, as production makes it.
        ("lights.adjust", "pending_confirmation", "model")
    ]


@pytest.mark.asyncio
async def test_fast_path_case_records_the_intent_and_no_request(
    synthetic_cases, inputs_dir, tmp_path
):
    capture = await _capture(case_by_id(synthetic_cases, "F1-g01.r1"), inputs_dir, tmp_path)
    assert capture["stages"]["fast_path"] == "lights.power"
    assert capture["requests"] == []
    assert capture["stages"]["routed"] is None
    assert [(p["tool"], p["source"]) for p in capture["stages"]["policy"]] == [
        ("lights.power", "fastpath")
    ]
    assert validate(REC_CAPTURE, capture) == []
    assert "bypass_pass1" not in capture


def _dimmer_case(synthetic_cases: list[dict], kind: str = "act") -> dict:
    """A typed lights turn the keyword router routes; `act` is answered by the decoder alone."""
    case = case_by_id(synthetic_cases, "F1-g01.r2")
    case["turn"] = "Could you make the kitchen lights dimmer?"
    case["gold"]["kind"] = kind
    case["gold"]["calls"] = [
        {"name": "lights.adjust", "arguments": {"target": "kitchen", "brightness_pct": 40}}
    ]
    return case


def _tool_names(llm_request: dict) -> list[str]:
    return [tool["function"]["name"] for tool in llm_request["tools"] or []]


@pytest.mark.asyncio
async def test_decoder_only_act_turn_carries_a_router_bypass_pass1(
    synthetic_cases, inputs_dir, tmp_path
):
    case = _dimmer_case(synthetic_cases)
    capture = await _capture(case, inputs_dir, tmp_path)

    assert _sites(capture) == ["decoder"]
    bypass = capture["bypass_pass1"]
    assert set(bypass) == {"llm_request", "kwargs"}
    request = bypass["llm_request"]
    assert request["response_schema"] is None
    assert _tool_names(request) == _tool_names({"tools": capture["tool_surface"]["main_pass"]})
    contents = [str(message["content"]) for message in request["messages"]]
    # Retrieved context is prepended to the user message; the turn closes it.
    assert request["messages"][-1]["role"] == "user"
    assert contents[-1].endswith(case["turn"])
    # No decode ran in the bypass render, so no actions block names the routed tool.
    assert not any("lights.adjust" in content for content in contents)
    assert validate(REC_CAPTURE, capture) == []


@pytest.mark.asyncio
async def test_routed_turn_that_reaches_pass1_also_carries_the_bypass(
    synthetic_cases, inputs_dir, tmp_path
):
    capture = await _capture(_dimmer_case(synthetic_cases, kind="answer"), inputs_dir, tmp_path)

    assert _sites(capture) == ["decoder", "pass1"]
    pass1 = _request(capture, "pass1")["llm_request"]
    bypass = capture["bypass_pass1"]["llm_request"]
    assert any("lights.adjust" in str(m["content"]) for m in pass1["messages"])
    assert not any("lights.adjust" in str(m["content"]) for m in bypass["messages"])
    assert bypass["tools"] == pass1["tools"]


@pytest.mark.asyncio
async def test_unrouted_turn_has_no_bypass_and_shares_its_tools(
    synthetic_cases, inputs_dir, tmp_path
):
    unrouted = await _capture(case_by_id(synthetic_cases, "F10-g01.r2"), inputs_dir, tmp_path, "u")
    routed = await _capture(_dimmer_case(synthetic_cases), inputs_dir, tmp_path, "r")

    assert not (unrouted["stages"]["routed"] or {}).get("capabilities")
    assert "bypass_pass1" not in unrouted
    ordinary = _request(unrouted, "pass1")["llm_request"]
    assert routed["bypass_pass1"]["llm_request"]["tools"] == ordinary["tools"]


@pytest.mark.asyncio
async def test_bypass_kwargs_are_its_request_through_the_wrapper(
    synthetic_cases, inputs_dir, tmp_path
):
    capture = await _capture(_dimmer_case(synthetic_cases), inputs_dir, tmp_path)
    bypass = capture["bypass_pass1"]
    request = LLMRequest.model_validate(bypass["llm_request"])
    assert request.thinking is None
    llm = build_test_config().llm
    budgeted = request.model_copy(
        update={"thinking": ThinkingConfig(budget_tokens=llm.tool_thinking_budget_tokens)}
    )
    endpoint = llm.endpoint("conversation")
    wire = LlamaServerProvider(endpoint.base_url, endpoint.model)._build_kwargs(budgeted, True)
    assert bypass["kwargs"] == json.loads(json.dumps(wire))


@pytest.mark.asyncio
async def test_captures_with_a_bypass_stay_byte_identical(
    synthetic_cases, inputs_dir, tmp_path, monkeypatch
):
    case = _dimmer_case(synthetic_cases, kind="answer")
    first = await _capture(case, inputs_dir, tmp_path, "a")
    monkeypatch.setattr(context_budget, "datetime", _LaterDatetime)
    monkeypatch.setattr("time.time", lambda: 1_900_000_000.0)
    second = await _capture(case, inputs_dir, tmp_path, "b")
    assert "bypass_pass1" in first
    assert canonical_json(first) == canonical_json(second)


class _LaterDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2031, 1, 1, tzinfo=tz or UTC)


@pytest.mark.asyncio
async def test_two_captures_at_different_real_times_are_byte_identical(
    synthetic_cases, inputs_dir, tmp_path, monkeypatch
):
    case = case_by_id(synthetic_cases, "F11-g01.r2")
    first = await _capture(case, inputs_dir, tmp_path, "a")
    monkeypatch.setattr(context_budget, "datetime", _LaterDatetime)
    monkeypatch.setattr("time.time", lambda: 1_900_000_000.0)
    second = await _capture(case, inputs_dir, tmp_path, "b")
    assert canonical_json(first) == canonical_json(second)
    assert context_budget.datetime is _LaterDatetime
    assert first["sha256"] == sha256_hex({k: v for k, v in first.items() if k != "sha256"})


@pytest.mark.asyncio
async def test_tool_surface_holds_the_main_pass_tools_and_every_capability_spec(
    synthetic_cases, inputs_dir, tmp_path
):
    capture = await _capture(case_by_id(synthetic_cases, "F3-g01.r2"), inputs_dir, tmp_path)
    surface = capture["tool_surface"]
    names = [tool["function"]["name"] for tool in surface["main_pass"]]
    assert "query_knowledge_graph" in names
    specs = {row["name"]: row for row in surface["capabilities"]}
    assert {"clock.now", "lights.power", "timers.start"} <= set(specs)
    assert specs["lights.power"]["args_schema"]["type"] == "object"
    assert specs["lights.power"]["description"]


@pytest.mark.asyncio
async def test_clean_profile_drops_mist_md_and_renders_facts_as_lines(
    synthetic_cases, inputs_dir, tmp_path
):
    case = case_by_id(synthetic_cases, "F10-g01.r2")
    live = render.load_memory(inputs_dir, case)
    clean = render.load_memory(inputs_dir, case, context_profile="clean")
    assert "MIST.md" in live.vault_files and "MIST.md" not in clean.vault_files
    profile = clean.vault_files["users/user.md"]
    assert "Lena | birthday | June 4" in profile
    assert "cartographer" not in profile
    assert clean.persona["capabilities"] == []
    assert [f["fact_id"] for f in clean.facts] == ["person.sister", "event.sister-birthday"]


def test_session_notes_render_into_the_scratch_vault(synthetic_cases, inputs_dir):
    case = case_by_id(synthetic_cases, "F11-g01.r2")
    memory = render.load_memory(inputs_dir, case)
    (note,) = (path for path in memory.vault_files if path.startswith("sessions/"))
    assert "Lake Verna" in memory.vault_files[note]


@pytest.mark.asyncio
async def test_render_config_pins_the_window_and_turns_the_event_store_off(tmp_path):
    config = render.render_config(build_test_config(), vault_root=tmp_path, sidecar_db=tmp_path)
    assert config.event_store.enabled is False
    assert config.context_budget.context_window == render.PRODUCTION_CONTEXT_WINDOW
    assert config.vault.root == str(tmp_path)
