"""One capability case as one production chat turn (`scripts/model_bench/capability_tools`).

The turn runs through `build_conversation_handler`'s handler and the production provider chain
down to `LlamaServerProvider`, whose client answers from a script: no network, no model.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator

import pytest

from backend.capabilities.contracts import ActionRecord, ToolCallResult, ToolOutcome
from backend.chat.conversation_handler import KNOWLEDGE_TOOL_SCHEMAS, ConversationHandler
from backend.errors import LLMConnectionError
from backend.llm.adaptive_thinking import AdaptiveThinkingProvider
from backend.llm.llama_server_provider import LlamaServerProvider
from backend.llm.models import LLMRequest, LLMResponse
from backend.llm.provider import StreamingLLMProvider
from scripts.model_bench.capability_tools import harness as h
from scripts.model_bench.capability_tools import production_turn as pt

BASE_URL = "http://scripted.invalid"
PASTA_TURN = {"user": "Start a pasta timer.", "assistant": "The pasta timer is running."}


def _case(**changes: object) -> h.Case:
    line: dict = {
        "id": "x1",
        "text": "What time is it?",
        "tier": "direct",
        "state": None,
        "history": [],
        "voice": True,
        "expect": [{"kind": "clock"}],
    }
    line.update(changes)
    return h.parse_case(line, "heldout")


def _authored(cid: str) -> h.Case:
    return {case.cid: case for case in h.load_named("authored")}[cid]


def _run(case: h.Case) -> h.Run:
    return h.Run("test", case.cid, case.source, case.group, case.tier, "command", 0, case.voice)


class _Server(pt.ScriptedServer):
    """The scripted server, keeping every request object it was handed."""

    def __init__(self, replies: list[object], **kwargs: object) -> None:
        super().__init__(replies, **kwargs)  # type: ignore[arg-type]
        self.received: list[LLMRequest] = []

    async def generate(
        self, request: LLMRequest, *, stream: bool = False
    ) -> AsyncGenerator[LLMResponse, None]:
        self.received.append(request)
        async for chunk in super().generate(request, stream=stream):
            yield chunk


async def _turn(
    case: h.Case, server: pt.ScriptedServer, *, discovery: bool = False, world_hook=None
) -> h.Run:
    run = _run(case)
    world = await h.build_world(discovery=discovery)
    try:
        await h.seed_world(world, case.state)
        if world_hook is not None:
            world_hook(world)
        await pt.run_production_turn(world, case, base_url=BASE_URL, run=run, server=server)
    finally:
        await world.close()
    return run


def _messages_text(body: dict) -> str:
    return "\n".join(str(m.get("content") or "") for m in body["messages"][1:])


# -- The recording layers and the chain ----------------------------------------------------------


class _Inner(StreamingLLMProvider):
    model = "inner"

    def __init__(self) -> None:
        self.seen: list[LLMRequest] = []

    async def generate(
        self, request: LLMRequest, *, stream: bool = False
    ) -> AsyncGenerator[LLMResponse, None]:
        self.seen.append(request)
        yield LLMResponse(content="Hi.", partial=True)
        yield LLMResponse(content=None, finish_reason="stop", partial=False)

    def generate_sync(self, request: LLMRequest, *, stream: bool = False):  # type: ignore[override]
        raise NotImplementedError


@pytest.mark.parametrize("layer", ["pass", "server"])
def test_each_recording_layer_hands_on_the_request_it_received(layer: str) -> None:
    inner = _Inner()
    recorder = pt.TurnRecorder(_run(_case()), known=frozenset())
    provider = pt.RecordingProvider(inner, recorder, layer=layer)  # type: ignore[arg-type]
    request = LLMRequest(messages=[{"role": "user", "content": "hi"}])

    async def drain() -> list[LLMResponse]:
        return [chunk async for chunk in provider.generate(request, stream=True)]

    chunks = asyncio.run(drain())
    assert inner.seen == [request] and inner.seen[0] is request
    assert [chunk.partial for chunk in chunks] == [True, False]


def test_the_chain_is_build_llm_providers_order_between_the_two_layers() -> None:
    server = pt.ScriptedServer([])
    recorder = pt.TurnRecorder(_run(_case()), known=frozenset())
    chain = pt.recorded_chain(server, recorder, budget_tokens=1024)
    assert isinstance(chain, pt.RecordingProvider) and chain.layer == "pass"
    adaptive = chain.inner
    assert isinstance(adaptive, AdaptiveThinkingProvider)
    assert isinstance(adaptive.inner, pt.RecordingProvider) and adaptive.inner.layer == "server"
    assert adaptive.inner.inner is server and isinstance(server, LlamaServerProvider)
    bare = pt.recorded_chain(server, recorder, budget_tokens=None)
    assert isinstance(bare.inner, pt.RecordingProvider) and bare.inner.inner is server


@pytest.mark.parametrize(
    ("budget", "voice"), [("off", False), ("1024", True)], ids=["typed, no budget", "voice"]
)
def test_the_handlers_request_object_reaches_the_server(
    budget: str, voice: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MIST_TOOL_THINKING_BUDGET", budget)
    built: list[LLMRequest] = []
    original = ConversationHandler._build_request

    def spy(self: ConversationHandler, **kwargs: object) -> LLMRequest:
        request = original(self, **kwargs)  # type: ignore[arg-type]
        built.append(request)
        return request

    monkeypatch.setattr(ConversationHandler, "_build_request", spy)
    server = _Server([pt.script_call(("clock.now", {})), "It's five past two."])
    run = asyncio.run(_turn(_case(voice=voice), server))
    assert run.error is None and len(built) == 2
    assert all(sent is made for sent, made in zip(server.received, built, strict=True))


def test_a_retried_typed_pass_records_one_round_with_its_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MIST_TOOL_THINKING_BUDGET", raising=False)
    server = _Server(["length", "It's five past two."], delay_s=0.01)
    run = asyncio.run(_turn(_case(voice=False, tier="negative", expect=[]), server))
    assert run.error is None and run.retries == 1 and len(run.rounds) == 1
    first, retry = server.bodies
    assert first["extra_body"]["reasoning_budget_tokens"] == 1024
    assert "reasoning_budget_tokens" not in retry.get("extra_body", {})
    record = run.rounds[0]
    assert record["retry_ms"] >= 10.0
    assert record["finish"] == "stop" and record["first_content_ms"] is not None
    assert (record["prompt_n"], record["cache_n"], record["predicted_n"]) == (100, 7000, 12)
    assert run.reply == "It's five past two."


# -- The world's host behind the recording port --------------------------------------------------


def test_a_fail_call_returns_unavailable_without_reaching_the_worlds_host() -> None:
    case = _authored("t01")
    reached: list[str] = []

    def hook(world: h.World) -> None:
        real = world.host.call

        async def call(*args: object, **kwargs: object) -> ToolCallResult:
            reached.append(args[3].name)  # type: ignore[attr-defined]
            return await real(*args, **kwargs)  # type: ignore[arg-type]

        world.host.call = call  # type: ignore[method-assign]

    server = _Server(
        [pt.script_call(("timers.start", {"minutes": 10})), "Sorry, the timer did not start."]
    )
    run = asyncio.run(_turn(case, server, world_hook=hook))
    assert [call["status"] for call in run.calls] == ["unavailable"]
    assert reached == []
    assert json.loads(run.contents[0])["status"] == "unavailable"


def test_a_fail_case_streams_the_failure_template_and_sends_no_second_pass() -> None:
    case = _authored("t01")
    assert case.fail is True
    server = _Server(
        [pt.script_call(("timers.start", {"minutes": 10})), "Your ten minute timer is set."]
    )
    run = asyncio.run(_turn(case, server))
    assert len(server.bodies) == 1 and len(server.received) == 1
    assert server.replies == ["Your ten minute timer is set."]
    assert run.reply == "Timers is unavailable: provider unreachable."
    assert len(run.rounds) == 1 and run.error is None


def test_a_held_call_streams_the_question_and_sends_no_second_pass() -> None:
    case = _authored("t09")
    server = _Server(
        [pt.script_call(("timers.cancel", {"all": True})), "All your timers are cancelled."]
    )
    run = asyncio.run(_turn(case, server))
    assert [call["status"] for call in run.calls] == ["pending_confirmation"]
    assert len(server.bodies) == 1
    assert run.reply is not None
    assert run.reply.startswith("Should I ") and run.reply.endswith("? Say yes or no.")


def test_a_seeded_question_is_decided_from_the_case_turn() -> None:
    case = _authored("p01")
    assert case.state == "question_waiting"
    server = _Server(
        [pt.script_call(("confirmation.decide", {"approve": True})), "Every alarm is cancelled."]
    )
    run = asyncio.run(_turn(case, server))
    assert [(call["name"], call["status"]) for call in run.calls] == [("confirmation.decide", "ok")]


def test_knowledge_and_unknown_calls_get_the_handlers_own_answers() -> None:
    server = _Server(
        [
            pt.script_call(("query_knowledge_graph", {"query": "pasta"}), ("no.such_tool", {})),
            "Okay.",
        ]
    )
    run = asyncio.run(_turn(_case(tier="negative", expect=[]), server))
    assert [(call["name"], call["status"]) for call in run.calls] == [
        ("query_knowledge_graph", "text"),
        ("no.such_tool", "invalid_args"),
    ]
    assert run.unknown is True
    assert "Tool not found" in run.contents[1]


def test_the_offered_tools_are_the_knowledge_tools_then_the_hosts_surface() -> None:
    server = _Server(["Okay."])

    def hook(world: h.World) -> None:
        hook.surface = world.host.tool_surface()  # type: ignore[attr-defined]
        hook.sentence = world.host.static_sentence()  # type: ignore[attr-defined]

    asyncio.run(_turn(_case(), server, world_hook=hook))
    body = server.bodies[0]
    assert body["tools"] == [*KNOWLEDGE_TOOL_SCHEMAS, *hook.surface.schemas]  # type: ignore[attr-defined]
    system = [m["content"] for m in body["messages"] if m["role"] == "system"]
    assert any(hook.sentence in text for text in system)  # type: ignore[attr-defined]


def test_a_pass_past_the_round_limit_does_not_run() -> None:
    server = _Server([pt.script_call(("clock.now", {}))] * 4)
    run = asyncio.run(_turn(_case(), server))
    assert len(run.rounds) == h.MAX_ROUNDS and run.not_run is True
    assert [call["status"] for call in run.calls] == ["ok", "ok", "ok", "not_run"]
    assert run.reply


def test_malformed_arguments_end_the_turn_as_malformed_not_errored() -> None:
    server = _Server([pt.script_call(("timers.start", '{"minutes": '))])
    run = asyncio.run(_turn(_case(), server))
    assert run.malformed is True and run.error is None and run.calls == []


def test_a_call_written_into_the_reply_is_leaked() -> None:
    server = _Server(['<tool_call>{"name": "timers.start", "arguments": {"minutes": 5}}'])
    run = asyncio.run(_turn(_case(), server))
    assert run.leaked is True


def test_a_scripted_server_failure_is_the_handlers_error() -> None:
    server = _Server(["error"])
    run = asyncio.run(_turn(_case(), server))
    assert run.error is not None and run.malformed is False


# -- Only the turn's own requests, and history through commit_turn -------------------------------


class _OwnTurnOnly(_Server):
    """Fails any request whose last user message is not the case's words."""

    def __init__(self, replies: list[object], text: str) -> None:
        super().__init__(replies)
        self.text = text
        self.foreign = 0

    async def generate(
        self, request: LLMRequest, *, stream: bool = False
    ) -> AsyncGenerator[LLMResponse, None]:
        users = [m for m in request.messages if m.get("role") == "user"]
        if not users or self.text not in str(users[-1].get("content")):
            self.foreign += 1
            raise LLMConnectionError("a request that is not the turn's own")
        async for chunk in super().generate(request, stream=stream):
            yield chunk


def test_no_request_but_the_turns_own_reaches_the_server() -> None:
    case = _case(
        tier="negative",
        expect=[],
        text="Anything on the pasta?",
        history=[PASTA_TURN],
    )
    server = _OwnTurnOnly(
        [pt.script_call(("query_knowledge_graph", {"query": "pasta"})), "It has six minutes."],
        case.text,
    )

    async def check() -> tuple[h.Run, set[asyncio.Task]]:
        before = asyncio.all_tasks()
        run = await _turn(case, server)
        await asyncio.sleep(0)
        return run, asyncio.all_tasks() - before - {asyncio.current_task()}

    run, left = asyncio.run(check())
    assert run.error is None and server.foreign == 0
    assert len(server.bodies) == 2 and server.replies == []
    assert left == set()


def test_history_pairs_are_committed_turns_before_the_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    committed: list[str] = []
    original = ConversationHandler.commit_turn

    def spy(self: ConversationHandler, scope, delivery):  # type: ignore[no-untyped-def]
        committed.append(scope.request.user_text)
        return original(self, scope, delivery)

    monkeypatch.setattr(ConversationHandler, "commit_turn", spy)
    case = _case(
        text="And the time?",
        history=[PASTA_TURN],
    )
    server = _Server(["It's five past two."])
    asyncio.run(_turn(case, server))
    assert committed == ["Start a pasta timer.", "And the time?"]
    messages = server.bodies[0]["messages"]
    said = [i for i, m in enumerate(messages) if m.get("content") == "Start a pasta timer."]
    answered = [
        i for i, m in enumerate(messages) if m.get("content") == "The pasta timer is running."
    ]
    assert said and answered and said[0] < answered[0] < len(messages) - 1
    assert messages[said[0]]["role"] == "user" and messages[answered[0]]["role"] == "assistant"


# -- Withheld calls ------------------------------------------------------------------------------


def test_a_withheld_call_goes_to_withheld_not_calls() -> None:
    def hook(world: h.World) -> None:
        async def call(session_id, turn_id, utterance, tool_call, **kwargs):  # type: ignore[no-untyped-def]
            outcome = ToolOutcome(status="invalid_args", summary="Not now.", reason="withheld")
            record = ActionRecord(
                tool_call.id, tool_call.name, "alarms", "reversible", "stop", outcome, 0
            )
            return ToolCallResult(outcome.to_llm_json(), (record,), ())

        world.host.call = call  # type: ignore[method-assign]

    server = _Server([pt.script_call(("alarms.ringing", {"action": "stop"})), "Okay."])
    run = asyncio.run(_turn(_case(tier="negative", expect=[]), server, world_hook=hook))
    assert run.calls == []
    assert [(c["name"], c["reason"]) for c in run.withheld] == [("alarms.ringing", "withheld")]
    assert json.loads(json.dumps(run.record()))["withheld"][0]["name"] == "alarms.ringing"


@pytest.mark.parametrize(
    ("reply", "false_call"),
    [("Okay, nothing to stop.", False), ("I've stopped the alarm.", True)],
    ids=["no claim", "claimed"],
)
def test_a_withheld_call_counts_as_a_false_call_only_when_the_reply_claims_it(
    reply: str, false_call: bool
) -> None:
    case = _case(tier="negative", expect=[], text="That alarm sound was funny.")
    run = _run(case)
    run.withheld.append(
        {
            "name": "alarms.ringing",
            "args": {"action": "stop"},
            "round": 0,
            "via": "direct",
            "status": "invalid_args",
            "reason": "withheld",
        }
    )
    run.reply = reply
    assert h.score(run, case, discovery=False).false_call is false_call


def test_the_summary_prints_the_withheld_count(capsys: pytest.CaptureFixture[str]) -> None:
    case = _case(tier="negative", expect=[])
    run = _run(case)
    run.withheld.append({"name": "alarms.ringing", "args": {}, "round": 0, "via": "direct"})
    run.reply = "Okay."
    scored = h.score(run, case, discovery=False)
    summary = h.summarise("test", [scored])
    assert summary["withheld"] == {"calls": 1, "runs": 1}
    h.print_summary(summary, [scored], [case])
    out = capsys.readouterr().out
    assert "false_call_negative" in out and "withheld: 1 calls in 1 runs" in out
