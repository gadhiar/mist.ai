"""The main pass's tool loop: up to three tool rounds per turn, each run concurrently by owner.

Every pass may call tools. A pass that calls one is followed by a round that runs its calls
and a pass that reads their results, at most three rounds, so a turn makes at most four
passes. Calls on the fourth pass never run: each is recorded `not_run` with reason
"tool round limit", and the turn ends with that pass's text, or a fixed line when it streamed
none. Within a round, calls are grouped by `host.owner`: owners run concurrently, an owner's
calls run in call order, and results come back in call order. These tests script each pass
with `ScriptedPass` tool calls and run the calls through `FakeHost` and the stand-in knowledge
dispatch of `test_capability_turns`.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from backend.chat.conversation_handler import KNOWLEDGE_TOOL_SCHEMAS
from backend.chat.stream_events import Token
from backend.chat.turn_scope import TurnDelivery, TurnRequest
from tests.mocks.streaming_llm import ScriptedPass
from tests.unit.chat.test_capability_turns import (
    FakeHost,
    call,
    capture_scopes,
    collect,
    complete,
    knowledge,
    make_handler,
    record,
    result,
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
        # A call that never ran carries no action; a knowledge call carries no `actions` key.
        assert scopes[0].tool_calls[-2:] == [
            {"name": "timers.start", "args": {}, "kind": "capability", "actions": []},
            {"name": "query_vault", "args": {"query": "keys"}, "kind": "knowledge"},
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


# --- One pass's calls, grouped by owner ---------------------------------------


def _completed(events: list[Any]) -> list[str]:
    return [
        e.payload["tool_call_id"]
        for e in events
        if not isinstance(e, Token)
        and getattr(e, "payload", {}).get("type") == "tool_call_completed"
    ]


def _logged(log: list[str], name: str) -> Any:
    """A host script that logs its start and end around one event-loop yield."""

    async def _run(tool_call: Any) -> Any:
        log.append(f"start {tool_call.id}")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        log.append(f"end {tool_call.id}")
        return result(record(tool=name, capability="alarms", tool_call_id=tool_call.id))

    return _run


class TestConcurrentOwners:
    @pytest.mark.asyncio
    async def test_a_slow_lights_call_does_not_delay_a_timer_call(self):
        host = FakeHost()
        release = asyncio.Event()

        async def _slow_lights(tool_call: Any) -> Any:
            await release.wait()
            return result(record(tool="lights.power", capability="lights", tool_call_id="call-1"))

        async def _timer(tool_call: Any) -> Any:
            # The lights call finishes only once the timer call has run.
            release.set()
            return result(record(tool_call_id="call-2"))

        host.scripts["lights.power"] = _slow_lights
        host.scripts["timers.start"] = _timer
        handler, provider, _store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[call("lights.power", "call-1"), call("timers.start", "call-2")]
                ),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )
        scopes = capture_scopes(handler)

        events = await asyncio.wait_for(collect(handler), timeout=5)

        assert _completed(events) == ["call-2", "call-1"]
        assert [tid for tid, _ in tool_messages(provider.calls[1])] == ["call-1", "call-2"]
        assert [r["tool_call_id"] for r in scopes[0].tool_results] == ["call-1", "call-2"]
        assert [c["call_index"] for c in host.calls] == [1, 2]

    @pytest.mark.asyncio
    async def test_two_calls_to_one_capability_run_in_call_order(self):
        host = FakeHost()
        log: list[str] = []
        host.scripts["timers.start"] = _logged(log, "timers.start")
        host.scripts["alarms.set"] = _logged(log, "alarms.set")
        handler, _provider, _store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[call("timers.start", "call-1"), call("alarms.set", "call-2")]
                ),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )

        await collect(handler)

        assert log == ["start call-1", "end call-1", "start call-2", "end call-2"]

    @pytest.mark.asyncio
    async def test_a_use_tool_call_joins_the_capability_it_names(self):
        host = FakeHost()
        log: list[str] = []
        host.scripts["alarms.set"] = _logged(log, "alarms.set")
        host.scripts["use_tool"] = _logged(log, "timers.start")
        handler, _provider, _store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[
                        call("alarms.set", "call-1"),
                        call("use_tool", "call-2", tool="timers.start"),
                    ]
                ),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )

        await collect(handler)

        assert log == ["start call-1", "end call-1", "start call-2", "end call-2"]

    @pytest.mark.asyncio
    async def test_other_owners_overlap(self):
        host = FakeHost()
        log: list[str] = []
        host.scripts["timers.start"] = _logged(log, "timers.start")
        host.scripts["lights.power"] = _logged(log, "lights.power")
        handler, _provider, _store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[call("timers.start", "call-1"), call("lights.power", "call-2")]
                ),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )

        await collect(handler)

        assert log[:2] == ["start call-1", "start call-2"]

    @pytest.mark.asyncio
    async def test_the_knowledge_calls_run_as_one_owner_and_the_trace_indexes_match_call_order(
        self,
    ):
        host = FakeHost()
        handler, _provider, _store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[
                        call("query_vault", "call-1", query="keys"),
                        call("timers.start", "call-2"),
                        call("query_knowledge_graph", "call-3", query="keys"),
                    ]
                ),
                ScriptedPass(chunks=["Done."]),
            ],
            host=host,
        )
        scopes = capture_scopes(handler)
        log: list[str] = []

        def _knowledge(name: str) -> Any:
            async def _run(tool_call: Any) -> str:
                log.append(f"start {tool_call.id} index {scopes[0].tool_call_index}")
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                log.append(f"end {tool_call.id} index {scopes[0].tool_call_index}")
                return f"knowledge result for {name}"

            return _run

        for name in ("query_vault", "query_knowledge_graph"):
            knowledge(handler).scripts[name] = _knowledge(name)

        await collect(handler)

        assert log == [
            "start call-1 index 1",
            "end call-1 index 1",
            "start call-3 index 3",
            "end call-3 index 3",
        ]
        assert [c["call_index"] for c in host.calls] == [2]

    @pytest.mark.asyncio
    async def test_a_call_still_running_when_the_stream_is_cancelled_is_kept(self):
        host = FakeHost()
        release = asyncio.Event()

        async def _slow_lights(tool_call: Any) -> Any:
            await release.wait()
            return result(record(tool="lights.power", capability="lights", tool_call_id="call-1"))

        host.scripts["lights.power"] = _slow_lights
        handler, _provider, _store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[call("lights.power", "call-1"), call("timers.start", "call-2")]
                ),
                ScriptedPass(chunks=["Unused."]),
            ],
            host=host,
        )
        scope = handler.open_turn(
            TurnRequest(session_id="s1", user_text="go", origin="text", channel="text")
        )

        async def _drain() -> None:
            async for _event in handler.stream_turn(scope):
                pass

        task = asyncio.create_task(_drain())
        for _ in range(200):
            if scope.tool_results:
                break
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert [r["tool_call_id"] for r in scope.tool_results] == ["call-2"]
        release.set()
        assert await scope.wait_tools(5) is True
        assert [r["tool_call_id"] for r in scope.tool_results] == ["call-1", "call-2"]

    @pytest.mark.asyncio
    async def test_an_entry_still_running_at_commit_keeps_effect_unknown_and_no_actions(self):
        host = FakeHost()
        release = asyncio.Event()

        async def _slow_lights(tool_call: Any) -> Any:
            await release.wait()
            return result(record(tool="lights.power", capability="lights", tool_call_id="call-1"))

        host.scripts["lights.power"] = _slow_lights
        handler, _provider, store = make_handler(
            [
                ScriptedPass(
                    tool_calls=[
                        call("lights.power", "call-1"),
                        call("timers.start", "call-2"),
                        call("query_vault", "call-3", query="keys"),
                    ]
                ),
                ScriptedPass(chunks=["Unused."]),
            ],
            host=host,
        )
        scope = handler.open_turn(
            TurnRequest(session_id="s1", user_text="go", origin="text", channel="text")
        )

        async def _drain() -> None:
            async for _event in handler.stream_turn(scope):
                pass

        task = asyncio.create_task(_drain())
        for _ in range(200):
            if len(scope.tool_results) == 2:
                break
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        handler.commit_turn(
            scope,
            TurnDelivery(
                outcome="interrupted",
                delivered_text="",
                stt_model=None,
                tts_model=None,
                tool_effect_unknown=True,
            ),
        )
        release.set()
        assert await scope.wait_tools(5) is True

        # Committed while the lights call ran: its entry keeps `effect_unknown` and carries
        # no actions, even though the call finished later.
        [event] = store.events
        assert event.tool_calls == [
            {"name": "lights.power", "args": {}, "kind": "capability", "effect_unknown": True},
            {
                "name": "timers.start",
                "args": {},
                "kind": "capability",
                "actions": [
                    {
                        "tool": "timers.start",
                        "capability": "alarms",
                        "status": "ok",
                        "args": "minutes=10",
                    }
                ],
            },
            {"name": "query_vault", "args": {"query": "keys"}, "kind": "knowledge"},
        ]
