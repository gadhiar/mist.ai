"""The user side of a decision made on screen reaches history and the prompt as injected context.

A decision arrives as a button press, not as words, so `decide_proposal` queues a note in the
user's place and the next turn merges it into history before that turn's message. The note is
wrapped in the `<context>` tag the static template explains, so the model reads it as something
the handler added, not as speech it should answer. These tests drive the approve and the reject
decisions through `decide_proposal` and a next turn, with `FakeHost` and the scripted provider
of `test_capability_turns`.
"""

from __future__ import annotations

from typing import Literal

import pytest

from backend.capabilities.contracts import DecisionResult
from backend.chat.context_tag import CONTEXT_CLOSE, CONTEXT_OPEN
from tests.mocks.streaming_llm import ScriptedPass
from tests.unit.chat.test_capability_turns import FakeHost, collect, history, make_handler, record

_PROPOSAL = "turn off the bedroom lights"
_QUESTION = "Should I turn them off?"

# decision -> (the note's words, the host's templated reply)
_CASES: dict[str, tuple[str, str]] = {
    "approve": ("Approved on screen.", "Bedroom lights off."),
    "reject": ("Rejected on screen.", "Left them on."),
}


def _resolution(decision: Literal["approve", "reject"]) -> DecisionResult:
    reply = _CASES[decision][1]
    records = (
        (record(tool="lights.power", capability="lights", summary=reply, tool_call_id="call-p"),)
        if decision == "approve"
        else ()
    )
    resolution = "approved" if decision == "approve" else "rejected"
    resolved = {"type": "action_resolved", "proposal_id": "p1", "resolution": resolution}
    return DecisionResult(handled=True, records=records, reply=reply, events=(resolved,))


async def _decide_then_talk(decision: Literal["approve", "reject"]):  # noqa: ANN202
    host = FakeHost(decide_result=_resolution(decision))
    handler, provider, _store = make_handler(
        [ScriptedPass(chunks=[_QUESTION]), ScriptedPass(chunks=["Sure."])], host=host
    )
    await collect(handler, _PROPOSAL)
    await handler.decide_proposal("s1", "p1", decision)
    await collect(handler, "thanks")
    return handler, provider


def _tagged(words: str) -> str:
    return f"{CONTEXT_OPEN}\n{words}\n{CONTEXT_CLOSE}"


@pytest.mark.parametrize("decision", ["approve", "reject"])
class TestDecisionNotes:
    @pytest.mark.asyncio
    async def test_history_holds_the_tagged_note_in_the_users_place(
        self, decision: Literal["approve", "reject"]
    ) -> None:
        words, reply = _CASES[decision]
        handler, _provider = await _decide_then_talk(decision)

        assert history(handler) == [
            ("user", _PROPOSAL),
            ("assistant", _QUESTION),
            ("user", _tagged(words)),
            ("assistant", reply),
            ("user", "thanks"),
            ("assistant", "Sure."),
        ]

    @pytest.mark.asyncio
    async def test_user_and_assistant_entries_still_alternate(
        self, decision: Literal["approve", "reject"]
    ) -> None:
        handler, _provider = await _decide_then_talk(decision)

        roles = [role for role, _content in history(handler)]
        assert roles == ["user", "assistant"] * (len(roles) // 2)

    @pytest.mark.asyncio
    async def test_the_next_prompt_carries_the_note_inside_the_tag(
        self, decision: Literal["approve", "reject"]
    ) -> None:
        words, reply = _CASES[decision]
        _handler, provider = await _decide_then_talk(decision)

        sent = [(m["role"], m["content"]) for m in provider.calls[1].messages]
        notes = [content for role, content in sent if words in content]
        assert notes == [_tagged(words)]
        note_at = sent.index(("user", _tagged(words)))
        assert sent[note_at + 1] == ("assistant", reply)
