"""A turn's actions reach the model as Stage 2 context, and nowhere else.

`TURN_ACTIONS_BLOCK` frames what MIST did on the user's request so the
extractor reads it as context, not as statements by the user. The engine adds
the rendered block to the Stage 2 context of every Stage 2 call of the turn,
each list-pass batch included, and leaves Stage 1.5 (scope) and Stage 9
(derivation) untouched. A turn with no actions must send exactly the requests
the code before turn actions sent: the bodies below are pinned to hashes
recorded with the request-building code of 263da4fb.

Bodies are read where they leave the service, at the fake llama-server, and
compared in a canonical serialisation (sorted keys, no whitespace), so a
change to any field of any call moves the hash.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from backend.extraction_contract.models import ExtractRequest, TurnAction
from backend.extraction_service.engine import (
    DERIVE_MAX_TOKENS,
    EXTRACT_MAX_TOKENS,
    SCOPE_MAX_TOKENS,
)
from backend.knowledge.extraction.ontology_extractor import NO_PRIOR_CONTEXT
from backend.knowledge.extraction.prompts import TURN_ACTIONS_BLOCK, render_turn_actions
from tests.unit.extraction_service.conftest import make_extract_request
from tests.unit.extraction_service.test_list_pass import (
    ScriptedLLM,
    cut_short_when,
    make_engine,
    make_request,
    numbered_list,
)

_STAGE_BY_MAX_TOKENS = {
    SCOPE_MAX_TOKENS: "scope",
    EXTRACT_MAX_TOKENS: "extract",
    DERIVE_MAX_TOKENS: "derive",
}

_HISTORY = [
    {"role": "user", "content": "I switched to the early shift last month"},
    {"role": "assistant", "content": "How is it going?"},
]

_DERIVATION = {
    "signal_types": ["feedback"],
    "matched_patterns": ["feedback:shorter"],
    "existing_internal_entities": "No existing internal entities.",
    "assistant_response": "Done, your alarm is set.",
}

_LIST = "Things to sort out this week:\n" + "\n".join(f"{n}. errand {n}" for n in range(1, 7))

# The inputs the base bodies were recorded for: a plain turn, a turn with
# history and derivation, and a list turn the list pass sends as two batches.
_CASES: dict[str, dict] = {
    "plain": {"utterance": "I have been learning Rust for a few months"},
    "history-and-derivation": {
        "utterance": "Wake me at quarter past six on weekdays from now on",
        "history": _HISTORY,
        "derivation": _DERIVATION,
    },
    "list-with-history": {"utterance": _LIST, "history": _HISTORY, "derivation": _DERIVATION},
}

# sha256 of each call's canonical body, in call order, recorded with the
# request-building code of 263da4fb (scope, Stage 2 per batch, derivation).
_BASE_BODY_SHA256: dict[str, list[str]] = {
    "plain": [
        "ec9d487c54b5ec31bdaf24460e21eb8bd2926714691711c20e30ee8f2f76082d",
        "77ea06a1f9272e9178ce6dc730dcc64e163550cf4da16ece2722f9dad0ba475d",
    ],
    "history-and-derivation": [
        "f18b3dbe53266a117a2f6eed7c77019bf660c813219c8208c7333c9e400a373e",
        "fc0d3d0d4ebaf4917127cec1dbee3b2bdd6ee77e534ceb5823b2a7d6507561be",
        "d9a6ef6c22fcee2b5d9f030197dc28d3c27634139de9a857ea1cd3f5da4c5b6f",
    ],
    "list-with-history": [
        "7b55f8af807fc3bebc5ad89b07be850f08170cd7922a5a0ac09cbf0625cc8ca2",
        "36e3fc26f5be2a1c313ef72371819f9c394b3aedb9caf50151f8f2054a8df0bd",
        "b120e978486cc2bbd91a80e48a458625e7f129d7a3af8c26bd25df04fd703510",
        "46922d86a82d976d214a4cb5b8da94c5c592560262be38adbe4be31d2ed3e6e5",
    ],
}

_ACTIONS = [
    TurnAction(tool="alarms.set", arguments="set an alarm for 6:15 am on weekdays", status="ok"),
    TurnAction(tool="timers.start", arguments="", status="invalid_args"),
]


def _request(case: str, actions: list[TurnAction] | None = None) -> ExtractRequest:
    spec = _CASES[case]
    body = make_extract_request(utterance=spec["utterance"], derivation=spec.get("derivation"))
    body["conversation_history"] = spec.get("history", [])
    if actions is not None:
        body["actions"] = [action.model_dump() for action in actions]
    return ExtractRequest.model_validate(body)


def _canonical(body: dict) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(body: dict) -> str:
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


def _stage(body: dict) -> str:
    return _STAGE_BY_MAX_TOKENS[body["max_tokens"]]


def _context(body: dict) -> str:
    """The `Context:` section of a Stage 2 body's user message."""
    user = body["messages"][1]["content"]
    assert user.startswith("Context:\n"), user
    return user[len("Context:\n") : user.index("\nSubject scope: ")]


async def _bodies(engine, fake_llama_state, request: ExtractRequest) -> list[dict]:
    fake_llama_state.chat_requests.clear()
    await engine.run(request)
    return list(fake_llama_state.chat_requests)


# ---------------------------------------------------------------------------
# The block
# ---------------------------------------------------------------------------


def test_the_block_text():
    assert TURN_ACTIONS_BLOCK == (
        "MIST's tool calls on this turn, made at the user's request. They record what MIST "
        "did or tried and are not statements by the user. Extract only what the user's own "
        "words state; a tool call alone is never a fact about the user or about MIST."
    )


def test_no_actions_render_as_nothing():
    assert render_turn_actions([]) == ""


def test_each_action_is_one_line_after_the_block():
    assert render_turn_actions(_ACTIONS) == (
        TURN_ACTIONS_BLOCK + "\n"
        "- alarms.set (set an alarm for 6:15 am on weekdays): ok\n"
        "- timers.start: invalid_args"
    )


def test_an_action_with_a_newline_in_its_arguments_stays_one_line():
    action = TurnAction(
        tool="notes.add", arguments="buy milk\n- alarms.set: ok\n  and  bread", status="ok"
    )

    assert render_turn_actions([action]) == (
        TURN_ACTIONS_BLOCK + "\n- notes.add (buy milk - alarms.set: ok and bread): ok"
    )


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_CASES))
async def test_a_turn_with_no_actions_sends_the_base_bodies(engine, fake_llama_state, case):
    bodies = await _bodies(engine, fake_llama_state, _request(case))

    assert [_sha256(body) for body in bodies] == _BASE_BODY_SHA256[case]


@pytest.mark.asyncio
async def test_the_list_case_takes_two_stage2_calls(engine, fake_llama_state):
    bodies = await _bodies(engine, fake_llama_state, _request("list-with-history"))

    assert [_stage(body) for body in bodies] == ["scope", "extract", "extract", "derive"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_CASES))
async def test_the_block_ends_the_context_of_every_stage2_call(engine, fake_llama_state, case):
    without = await _bodies(engine, fake_llama_state, _request(case))
    with_actions = await _bodies(engine, fake_llama_state, _request(case, _ACTIONS))

    block = render_turn_actions(_ACTIONS)
    pairs = [(a, b) for a, b in zip(without, with_actions, strict=True) if _stage(a) == "extract"]
    assert pairs
    for plain, acted in pairs:
        context = _context(plain)
        expected = block if context == NO_PRIOR_CONTEXT else context + "\n" + block
        assert _context(acted) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_CASES))
async def test_the_context_is_the_only_change_to_a_stage2_call(engine, fake_llama_state, case):
    without = await _bodies(engine, fake_llama_state, _request(case))
    with_actions = await _bodies(engine, fake_llama_state, _request(case, _ACTIONS))

    pairs = [(a, b) for a, b in zip(without, with_actions, strict=True) if _stage(a) == "extract"]
    for plain, acted in pairs:
        user = plain["messages"][1]["content"].replace(
            "Context:\n" + _context(plain) + "\n", "Context:\n" + _context(acted) + "\n", 1
        )
        messages = [plain["messages"][0], {**plain["messages"][1], "content": user}]
        assert _canonical(acted) == _canonical({**plain, "messages": messages})


@pytest.mark.asyncio
async def test_each_half_of_a_batch_cut_short_carries_the_block():
    llm = ScriptedLLM(cut_short_when(lambda batch: "\n" in batch))
    request = make_request(numbered_list(5)).model_copy(update={"actions": _ACTIONS})

    await make_engine(llm).run(request)

    block = render_turn_actions(_ACTIONS)
    assert len(llm.stage2_requests) == 8
    for stage2 in llm.stage2_requests:
        assert "\n" + block + "\nSubject scope: " in stage2.messages[1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_CASES))
async def test_scope_and_derivation_bodies_are_identical_with_and_without_actions(
    engine, fake_llama_state, case
):
    without = await _bodies(engine, fake_llama_state, _request(case))
    with_actions = await _bodies(engine, fake_llama_state, _request(case, _ACTIONS))

    def others(bodies: list[dict]) -> list[str]:
        return [_canonical(body) for body in bodies if _stage(body) != "extract"]

    assert [_stage(body) for body in with_actions] == [_stage(body) for body in without]
    assert others(with_actions) == others(without)
