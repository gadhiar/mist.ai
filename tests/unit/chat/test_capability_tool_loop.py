"""The main pass's tool loop: up to three tool rounds per turn.

Every pass may call tools. A pass that calls one is followed by a round that runs its calls
and a pass that reads their results, at most three rounds, so a turn makes at most four
passes. Calls on the fourth pass never run: each is recorded `not_run` with reason
"tool round limit", and the turn ends with that pass's text, or a fixed line when it streamed
none. These tests script each pass with `ScriptedPass` tool calls and run the calls through
`FakeHost` and the stand-in knowledge dispatch of `test_capability_turns`.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from backend.chat.conversation_handler import KNOWLEDGE_TOOL_SCHEMAS
from backend.chat.stream_events import Token
from tests.mocks.streaming_llm import ScriptedPass
from tests.unit.chat.test_capability_turns import (
    FakeHost,
    call,
    capture_scopes,
    collect,
    complete,
    knowledge,
    make_handler,
    tokens,
    tool_messages,
)

STOP_LINE = "I stopped before finishing that."
NOT_RUN = {"status": "not_run", "reason": "tool round limit"}


def _round(name: str, call_id: str, **arguments: Any) -> ScriptedPass:
    return ScriptedPass(tool_calls=[call(name, call_id, **arguments)])


def _three_rounds() -> list[ScriptedPass]:
    return [
        _round("timers.start", "call-1"),
        _round("lights.power", "call-2"),
        _round("alarms.set", "call-3"),
    ]


def _last_assistant(handler: Any) -> Any:
    return handler.sessions["s1"].messages[-1]


class TestToolRounds:
    @pytest.mark.asyncio
    async def test_three_rounds_run_and_the_fourth_pass_answers(self):
        host = FakeHost()
        handler, provider, _store = make_handler(
            [*_three_rounds(), ScriptedPass(chunks=["All set."])], host=host
        )

        events = await collect(handler)

        assert [(c["call"].name, c["call_index"]) for c in host.calls] == [
            ("timers.start", 1),
            ("lights.power", 2),
            ("alarms.set", 3),
        ]
        assert len(provider.calls) == 4
        assert len({json.dumps(request.tools) for request in provider.calls}) == 1
        assert provider.calls[3].tools == [*KNOWLEDGE_TOOL_SCHEMAS, *host.surface.schemas]
        assert complete(events).final_response == "All set."
        assert [t.pass_num for t in tokens(events)] == [4]
        assert complete(events).tool_calls_used == 3

    @pytest.mark.asyncio
    async def test_each_pass_reads_every_earlier_round_once_in_call_order(self):
        host = FakeHost()
        handler, provider, _store = make_handler(
            [*_three_rounds(), ScriptedPass(chunks=["All set."])], host=host
        )

        await collect(handler)

        assert [[tid for tid, _ in tool_messages(r)] for r in provider.calls] == [
            [],
            ["call-1"],
            ["call-1", "call-2"],
            ["call-1", "call-2", "call-3"],
        ]
        assistants = [m for m in provider.calls[3].messages if m["role"] == "assistant"]
        assert [[tc["id"] for tc in m.get("tool_calls", [])] for m in assistants[-3:]] == [
            ["call-1"],
            ["call-2"],
            ["call-3"],
        ]

    @pytest.mark.asyncio
    async def test_a_later_round_sends_a_knowledge_call_to_the_knowledge_dispatch(self):
        host = FakeHost()
        handler, provider, _store = make_handler(
            [
                _round("timers.start", "call-1"),
                _round("query_vault", "call-2", query="keys"),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )

        await collect(handler)

        assert knowledge(handler).calls == ["query_vault"]
        assert [c["call"].name for c in host.calls] == ["timers.start"]
        assert tool_messages(provider.calls[2])[-1] == (
            "call-2",
            "knowledge result for query_vault",
        )

    @pytest.mark.asyncio
    async def test_a_fourth_pass_call_never_runs_and_the_passs_text_ends_the_turn(self):
        host = FakeHost()
        handler, provider, _store = make_handler(
            [
                *_three_rounds(),
                ScriptedPass(
                    chunks=["Almost there."],
                    tool_calls=[
                        call("timers.start", "call-4"),
                        call("query_vault", "call-5", query="keys"),
                    ],
                ),
            ],
            host=host,
        )
        scopes = capture_scopes(handler)

        events = await collect(handler)

        assert len(provider.calls) == 4
        assert [c["call"].id for c in host.calls] == ["call-1", "call-2", "call-3"]
        assert knowledge(handler).calls == []
        assert complete(events).final_response == "Almost there."
        assert [e["name"] for e in scopes[0].tool_calls] == [
            "timers.start",
            "lights.power",
            "alarms.set",
            "timers.start",
            "query_vault",
        ]
        results = {r["tool_call_id"]: json.loads(r["result"]) for r in scopes[0].tool_results}
        for call_id in ("call-4", "call-5"):
            assert {k: results[call_id][k] for k in NOT_RUN} == NOT_RUN
        history_results = _last_assistant(handler).tool_results
        assert [r["tool_call_id"] for r in history_results][-2:] == ["call-4", "call-5"]

    @pytest.mark.asyncio
    async def test_a_fourth_pass_call_with_no_text_ends_with_the_stop_line(self):
        host = FakeHost()
        handler, _provider, store = make_handler(
            [*_three_rounds(), _round("timers.start", "call-4")], host=host
        )

        events = await collect(handler)

        assert len(host.calls) == 3
        assert complete(events).final_response == STOP_LINE
        assert [(t.text, t.pass_num) for t in tokens(events)] == [(STOP_LINE, 4)]
        assert [e.system_response for e in store.events] == [STOP_LINE]

    @pytest.mark.asyncio
    async def test_a_not_run_call_emits_no_tool_event(self):
        host = FakeHost()
        handler, _provider, _store = make_handler(
            [*_three_rounds(), _round("timers.start", "call-4")], host=host
        )

        events = await collect(handler)

        started = [
            e.payload["tool_call_id"]
            for e in events
            if not isinstance(e, Token)
            and getattr(e, "payload", {}).get("type") == "tool_call_started"
        ]
        assert started == ["call-1", "call-2", "call-3"]
