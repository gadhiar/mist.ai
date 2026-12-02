"""Training examples for the capability turn, rendered through the production chat turn.

The adapter learns from the requests the production turn sends, so each example's `request` is
the body `LlamaServerProvider` handed the OpenAI client for that pass, captured as
`ScriptedServer` captures it, on a world named by `TRAIN_NAMES` instead of the gate's names:

- A line with calls plays its calls from a script, so the world runs them and the turn builds
  the next pass's request from their results. Pass 0's target is the line's `pass: 0` calls
  with empty content; when every one returns ok and the line has `pass: 1` calls, pass 1's
  target is those. The pass after a held or failed call is never sent (R1), and the reply after
  ok calls is not trained, so neither has an example.
- A line with no calls takes its target from the served model's own first pass on the same
  words with nothing ringing or waiting, through the same turn; its request is the pass the
  turn sends with the line's state. A line whose stateless pass makes a capability call is
  dropped and counted. A knowledge call is the model's own answer path, so it is kept.

`prompt_tokens` is the server's count of the example's own request, so the trainer's `check`
can show that it renders what the server saw.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
import tempfile
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path

from openai import AsyncOpenAI

from backend.capabilities.alarms.capability import ALARMS_CANCEL, TIMERS_CANCEL
from backend.llm.llama_server_provider import LlamaServerProvider
from backend.llm.models import LLMRequest, LLMResponse, ToolCall
from backend.llm.provider import StreamingLLMProvider

from .harness import (
    KNOWLEDGE_NAMES,
    STATES,
    TIERS,
    Case,
    HarnessError,
    Run,
    WorldNames,
    build_world,
    seed_world,
    server_target,
)
from .production_turn import ScriptedServer, run_production_turn, script_call, turn_config

TRAIN_NAMES = WorldNames(
    lights=(
        ("anglepoise", "office"),
        ("arc lamp", "living room"),
        ("brass lantern", "hallway"),
        ("cooker hood light", "kitchen"),
        ("copper pendant", "kitchen"),
        ("headboard glow", "bedroom"),
        ("luna lamp", "bedroom"),
        ("maple shelf light", "office"),
        ("media wall strip", "living room"),
    ),
    lit="anglepoise",
    work_label="carpool",
    saved_label="rowing",
    timer_label="flapjack",
    speakers=(("Parlour", "living room"), ("galley radio", "kitchen"), ("studio laptop", "office")),
)
"""The training world's names: no light name, speaker or label is one of `GATE_NAMES`'s, and
no light name or label appears in a case file's text, so a memorised name cannot score on the
gate. Three speakers against the gate's two, so the adapter does not learn a fixed count."""

PHRASINGS = Path(__file__).parent / "train_phrasings.jsonl"
PHRASING_KEYS = frozenset({"id", "text", "voice", "tier", "state", "history", "calls"})
CALL_KEYS = frozenset({"pass", "name", "arguments"})
PASSES = (0, 1)
FINAL_REPLY = "Done."
"""The scripted reply after the trained passes: the turn needs one, and it is not trained."""

Counter = Callable[[dict], Awaitable[int]]


class PhrasingError(ValueError):
    """A phrasing line that is not in the format."""


class RenderError(RuntimeError):
    """A server answer an example cannot be built from."""


# ---------------------------------------------------------------------------------------------
# The phrasings
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WantedCall:
    """One call a phrasing wants, in the pass it belongs to."""

    pass_index: int
    name: str
    arguments: dict

    @property
    def wanted_status(self) -> str:
        """`pending_confirmation` for a cancel of every alarm or timer, which waits for a yes."""
        cancels_all = self.name in (ALARMS_CANCEL, TIMERS_CANCEL) and self.arguments.get("all")
        return "pending_confirmation" if cancels_all is True else "ok"

    def target(self) -> dict:
        """The call as a target's `tool_calls` entry."""
        return {"name": self.name, "arguments": copy.deepcopy(self.arguments)}


@dataclass(frozen=True, slots=True)
class Phrasing:
    """One training line: words, the world's state and the calls a right turn makes."""

    pid: str
    text: str
    voice: bool
    tier: str
    state: str | None
    history: tuple[tuple[str, str], ...]
    calls: tuple[WantedCall, ...]

    def pass_calls(self, index: int) -> tuple[WantedCall, ...]:
        """The calls wanted in pass `index`, in order."""
        return tuple(call for call in self.calls if call.pass_index == index)

    def case(self, state: str | None) -> Case:
        """The line as a harness case, with `state` in place of its own."""
        return Case(
            self.pid,
            self.text,
            self.tier,
            TIERS[self.tier],
            state=state,
            voice=self.voice,
            history=self.history,
            source="train",
        )


def _history(value: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list) or any(
        not isinstance(turn, dict)
        or frozenset(turn) != {"user", "assistant"}
        or not all(isinstance(v, str) and v for v in turn.values())
        for turn in value
    ):
        raise PhrasingError("history is a list of {user, assistant} turns")
    return tuple((turn["user"], turn["assistant"]) for turn in value)


def _call(value: object) -> WantedCall:
    if not isinstance(value, dict) or frozenset(value) != CALL_KEYS:
        raise PhrasingError("a call is {pass, name, arguments}")
    index, name, arguments = value["pass"], value["name"], value["arguments"]
    if isinstance(index, bool) or index not in PASSES:
        raise PhrasingError(f"pass {index!r}")
    if not isinstance(name, str) or not name or not isinstance(arguments, dict):
        raise PhrasingError("a call's name is a string and its arguments an object")
    return WantedCall(index, name, arguments)


def parse_phrasing(obj: object) -> Phrasing:
    """One phrasing line; anything not exactly in the format raises `PhrasingError`."""
    if not isinstance(obj, dict) or frozenset(obj) != PHRASING_KEYS:
        raise PhrasingError(f"keys {sorted(obj) if isinstance(obj, dict) else type(obj).__name__}")
    pid, text = obj["id"], obj["text"]
    if not isinstance(pid, str) or not pid or not isinstance(text, str) or not text.strip():
        raise PhrasingError("id and text are non-empty strings")
    if obj["tier"] not in TIERS or obj["state"] not in STATES:
        raise PhrasingError(f"tier {obj['tier']!r}, state {obj['state']!r}")
    if not isinstance(obj["voice"], bool):
        raise PhrasingError(f"voice {obj['voice']!r}")
    if not isinstance(obj["calls"], list):
        raise PhrasingError("calls is a list")
    calls = tuple(_call(call) for call in obj["calls"])
    if any(call.pass_index == 1 for call in calls) and not any(c.pass_index == 0 for c in calls):
        raise PhrasingError("a pass 1 call follows pass 0 calls")
    history = _history(obj["history"])
    return Phrasing(pid, text, obj["voice"], obj["tier"], obj["state"], history, calls)


def load_phrasings(*paths: Path) -> list[Phrasing]:
    """Every phrasing in `paths`, in order; a malformed line or a repeated id refuses them.

    An id names its examples (`<id>/<pass>`), so it must not repeat across the files either.
    The error names the file, not the id, so a refusal prints nothing read from the data.
    """
    phrasings: list[Phrasing] = []
    seen: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    phrasing = parse_phrasing(json.loads(line))
                except ValueError as exc:
                    raise PhrasingError(f"{path.name} line {number}: {exc}") from exc
                if phrasing.pid in seen:
                    raise PhrasingError(f"{path.name}: an id repeats")
                seen.add(phrasing.pid)
                phrasings.append(phrasing)
    return phrasings


# ---------------------------------------------------------------------------------------------
# What the server was sent and what it answered
# ---------------------------------------------------------------------------------------------


class CapturingServer(LlamaServerProvider):
    """`LlamaServerProvider` keeping a copy of every request body, as `ScriptedServer` does."""

    def __init__(self, base_url: str, model: str) -> None:
        super().__init__(base_url, model)
        self.bodies: list[dict] = []

    def _build_kwargs(self, request: LLMRequest, stream: bool) -> dict:
        kwargs = super()._build_kwargs(request, stream)
        self.bodies.append(copy.deepcopy(kwargs))
        return kwargs


Server = ScriptedServer | CapturingServer
ServerFactory = Callable[[], Server]


@dataclass(slots=True)
class Reply:
    """What one server request answered; `done` once its final chunk arrived."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    done: bool = False


class ReplyTap(StreamingLLMProvider):
    """The server as the turn's chain sees it, keeping what each request answered."""

    def __init__(self, server: Server) -> None:
        self._server = server
        self.model = server.model
        self.replies: list[Reply] = []

    async def generate(
        self, request: LLMRequest, *, stream: bool = False
    ) -> AsyncGenerator[LLMResponse, None]:
        """The server's answer to `request`, kept as it streams."""
        reply = Reply()
        self.replies.append(reply)
        async with aclosing(self._server.generate(request, stream=stream)) as chunks:
            async for chunk in chunks:
                if chunk.partial:
                    reply.content += chunk.content or ""
                else:
                    reply.tool_calls = list(chunk.tool_calls or [])
                    reply.done = True
                yield chunk

    def generate_sync(
        self, request: LLMRequest, *, stream: bool = False
    ) -> Generator[LLMResponse, None, None]:
        """Pass through: a chat turn streams through `generate`."""
        yield from self._server.generate_sync(request, stream=stream)

    async def health_check(self) -> bool:
        """Pass through."""
        return await self._server.health_check()

    async def server_context_size(self) -> int | None:
        """Pass through."""
        return await self._server.server_context_size()


def answering_requests(bodies: Sequence[dict]) -> list[int]:
    """The index of the request that answered each pass, in pass order.

    A retry (`AdaptiveThinkingProvider`) resends its pass's messages, and every later pass adds
    the calls and results before it, so a request with the previous one's messages is a retry.
    """
    answering: list[int] = []
    for index, body in enumerate(bodies):
        if answering and bodies[answering[-1]].get("messages") == body.get("messages"):
            answering[-1] = index
        else:
            answering.append(index)
    return answering


async def server_prompt_tokens(client: AsyncOpenAI, body: dict) -> int:
    """The server's prompt count for `body`, sent once more with `max_tokens` 1, unstreamed.

    The OpenAI client raises on an error status, so a refused request never reads as a count.
    """
    sent = {key: value for key, value in copy.deepcopy(body).items() if key != "stream_options"}
    sent.update(max_tokens=1, stream=False)
    response = await client.chat.completions.create(**sent)
    tokens = getattr(getattr(response, "usage", None), "prompt_tokens", None)
    if not isinstance(tokens, int) or isinstance(tokens, bool):
        raise RenderError("the server's answer has no prompt_tokens count")
    return tokens


def server_counter(base_url: str) -> Counter:
    """`server_prompt_tokens` against the llama-server at `base_url`."""
    client = AsyncOpenAI(base_url=f"{base_url}/v1", api_key="not-needed")

    async def count(body: dict) -> int:
        return await server_prompt_tokens(client, body)

    return count


def conversation_model(base_url: str) -> str:
    """The `model` the production turn sends, from the daily configuration."""
    with tempfile.TemporaryDirectory(prefix="capability-finetune-") as vault_root:
        return turn_config(Path(vault_root), base_url).llm.model


# ---------------------------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Example:
    """One trained pass, in the format `train_lora.py`'s loader reads."""

    eid: str
    voice: bool
    request: dict
    content: str
    tool_calls: tuple[dict, ...]
    prompt_tokens: int

    def record(self) -> dict:
        """The example's line in the examples file."""
        return {
            "id": self.eid,
            "voice": self.voice,
            "request": self.request,
            "target": {"content": self.content, "tool_calls": list(self.tool_calls)},
            "prompt_tokens": self.prompt_tokens,
        }


@dataclass(slots=True)
class LineResult:
    """A line's examples, whether it was dropped, and each wanted call that went wrong."""

    examples: list[Example] = field(default_factory=list)
    dropped: bool = False
    failures: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Turn:
    """One turn over a training world: its run, the bodies sent and what each answered."""

    run: Run
    bodies: list[dict]
    replies: list[Reply]


async def play(phrasing: Phrasing, *, state: str | None, server: Server, base_url: str) -> Turn:
    """One production turn of `phrasing` over a `TRAIN_NAMES` world seeded with `state`."""
    tap = ReplyTap(server)
    case = phrasing.case(state)
    run = Run("train", case.cid, case.source, case.group, case.tier, "train", 0, case.voice)
    world = await build_world(names=TRAIN_NAMES)
    try:
        await seed_world(world, state)
        await run_production_turn(world, case, base_url=base_url, run=run, server=tap)
    finally:
        await world.close()
    return Turn(run, list(server.bodies), tap.replies)


async def _example(
    phrasing: Phrasing,
    index: int,
    request: dict,
    content: str,
    tool_calls: Sequence[dict],
    count: Counter,
) -> Example:
    tokens = await count(request)
    return Example(
        f"{phrasing.pid}/{index}", phrasing.voice, request, content, tuple(tool_calls), tokens
    )


def _reaches_pass_one(first: Sequence[WantedCall]) -> bool:
    """Pass 1 is sent only after every pass 0 call returns ok; a held call ends the turn."""
    return all(call.wanted_status == "ok" for call in first)


def status_failures(phrasing: Phrasing, run: Run) -> list[str]:
    """Each wanted call that did not return its wanted status, one line each."""
    first, second = phrasing.pass_calls(0), phrasing.pass_calls(1)
    wanted = {0: first, 1: second if _reaches_pass_one(first) else ()}
    failures = []
    for index, calls in wanted.items():
        ran = [(c["name"], c["status"]) for c in run.calls if c["round"] == index]
        for place, call in enumerate(calls):
            name, status = ran[place] if place < len(ran) else (call.name, "nothing")
            if name != call.name:
                status = f"{name} in its place"
            if status != call.wanted_status:
                failures.append(
                    f"{phrasing.pid}: pass {index} {call.name} returned {status},"
                    f" wanted {call.wanted_status}"
                )
        if len(ran) > len(calls):
            failures.append(f"{phrasing.pid}: pass {index} ran {len(ran) - len(calls)} more calls")
    return failures


async def render_calls(
    phrasing: Phrasing, *, base_url: str, model: str, count: Counter
) -> LineResult:
    """A line with calls: its passes played from a script over the world."""
    first, second = phrasing.pass_calls(0), phrasing.pass_calls(1)
    script: list[object] = [script_call(*((c.name, c.arguments) for c in first))]
    if second:
        script.append(script_call(*((c.name, c.arguments) for c in second)))
    script.append(FINAL_REPLY)
    server = ScriptedServer(script, model=model)
    turn = await play(phrasing, state=phrasing.state, server=server, base_url=base_url)
    failures = status_failures(phrasing, turn.run)
    if failures:
        return LineResult(failures=failures)
    trained = [first, second] if second and _reaches_pass_one(first) else [first]
    answering = answering_requests(turn.bodies)
    if len(answering) < len(trained):
        return LineResult(failures=[f"{phrasing.pid}: the turn sent {len(answering)} passes"])
    examples = []
    for index, calls in enumerate(trained):
        request = turn.bodies[answering[index]]
        targets = [call.target() for call in calls]
        examples.append(await _example(phrasing, index, request, "", targets, count))
    return LineResult(examples)


async def render_chat(
    phrasing: Phrasing, *, base_url: str, model: str, count: Counter, stateless: ServerFactory
) -> LineResult:
    """A line with no calls: the target is the served model's first pass with no state."""
    turn = await play(phrasing, state=None, server=stateless(), base_url=base_url)
    answering = answering_requests(turn.bodies)
    unanswered = LineResult(failures=[f"{phrasing.pid}: the stateless pass was not answered"])
    if not answering or len(turn.replies) != len(turn.bodies):
        return unanswered
    reply = turn.replies[answering[0]]
    if not reply.done:
        return unanswered
    if any(call.name not in KNOWLEDGE_NAMES for call in reply.tool_calls):
        return LineResult(dropped=True)
    calls = [{"name": c.name, "arguments": copy.deepcopy(c.arguments)} for c in reply.tool_calls]
    request = turn.bodies[answering[0]]
    if phrasing.state is not None:
        # The trained request is the pass sent with the line's state; the stateless reply
        # answers it from a script, so the turn ends as it would.
        pairs = ((c["name"], c["arguments"]) for c in calls)
        first: object = script_call(*pairs, text=reply.content) if calls else reply.content
        scripted = ScriptedServer([first, FINAL_REPLY], model=model)
        stated = await play(phrasing, state=phrasing.state, server=scripted, base_url=base_url)
        request = stated.bodies[answering_requests(stated.bodies)[0]]
    return LineResult([await _example(phrasing, 0, request, reply.content, calls, count)])


@dataclass(slots=True)
class Tally:
    """One tier's phrasings read, examples written and lines dropped."""

    read: int = 0
    written: int = 0
    dropped: int = 0


@dataclass(slots=True)
class Rendered:
    """Every line's examples, each tier's tally, and each wanted call that went wrong."""

    examples: list[Example] = field(default_factory=list)
    tallies: dict[str, Tally] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


async def render(
    phrasings: Sequence[Phrasing],
    *,
    base_url: str,
    model: str,
    count: Counter,
    stateless: ServerFactory,
) -> Rendered:
    """Every phrasing's examples, one line at a time."""
    rendered = Rendered()
    for phrasing in phrasings:
        if phrasing.calls:
            result = await render_calls(phrasing, base_url=base_url, model=model, count=count)
        else:
            result = await render_chat(
                phrasing, base_url=base_url, model=model, count=count, stateless=stateless
            )
        tally = rendered.tallies.setdefault(phrasing.tier, Tally())
        tally.read += 1
        tally.written += len(result.examples)
        tally.dropped += int(result.dropped)
        rendered.examples += result.examples
        rendered.failures += result.failures
    return rendered


def main(
    argv: Sequence[str] | None = None,
    *,
    stateless: ServerFactory | None = None,
    count: Counter | None = None,
) -> int:
    """The CLI; `stateless` and `count` stand in for the served model in tests."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.model_bench.capability_tools.finetune_data",
        description="Render the training phrasings as examples through the production turn.",
    )
    parser.add_argument(
        "--phrasings",
        type=Path,
        nargs="+",
        default=[PHRASINGS],
        help="one or more phrasings files; an id may not repeat across them",
    )
    parser.add_argument("--base-url", required=True, help="the served base model's llama-server")
    parser.add_argument("--out", type=Path, required=True, help="the examples' JSON-lines file")
    args = parser.parse_args(argv)
    try:
        base_url = server_target(args.base_url)
        phrasings = load_phrasings(*args.phrasings)
    except (HarnessError, PhrasingError) as exc:
        parser.error(str(exc))
    model = conversation_model(base_url)
    rendered = asyncio.run(
        render(
            phrasings,
            base_url=base_url,
            model=model,
            count=count or server_counter(base_url),
            stateless=stateless or (lambda: CapturingServer(base_url, model)),
        )
    )
    with args.out.open("w", encoding="utf-8") as handle:
        for example in rendered.examples:
            handle.write(json.dumps(example.record(), ensure_ascii=False) + "\n")
    for tier, tally in sorted(rendered.tallies.items()):
        print(f"{tier}: {tally.read} read, {tally.written} examples, {tally.dropped} dropped")
    for failure in rendered.failures:
        print(f"failed: {failure}")
    return 1 if rendered.failures else 0


if __name__ == "__main__":
    sys.exit(main())
