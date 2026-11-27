"""Run an arm's pass-1 calls on a capture's own world, and build production's pass 2 from them.

An arm answers a frozen pass-1 request with its own calls, which must then run as MIST would
run them before its pass 2 can be built. The dispatcher rebuilds the case's world from the
capture alone (`case` and `fixtures`, see `render.py`) through `render.open_session`, and runs
each call where production runs it:

- a knowledge or frontend tool, or any name no capability owns, through the handler's
  `_dispatch_tool_with_observability`, which calls `_dispatch_tool` and gives production's
  result string for an unknown tool or a raised error;
- a capability tool through `CapabilityHost.invoke` with source `model`, so lookup,
  validation, policy and the call run on the fixture providers; its result text is the
  actions block production shows the main pass (`replies.actions_block`).

`pass2_request` then builds the pass-2 request in production's format
(`ConversationHandler.stream_turn`): the given pass-1 messages, an assistant message with the
pass-1 text and the calls, one tool message per result in the given order, no tools, and
pass 1's temperature, token bound and thinking. Pass the condition-transformed pass-1 request,
so pass 2 carries the same condition.

Each `open_dispatcher` builds a fresh world, so two run keys never share state. The session's
clock and id pins are process-wide (`render.pinned`), so a process holds one pinned session at
a time; pass `pin=False` to run several at once, at the cost of wall-clock recency scores.

Public API:
    `ToolResult(tool_call_id, name, content, kind, record)`: one executed call.
    `Dispatcher.run(calls)`: execute calls in order and return their results.
    `Dispatcher.world`, `Dispatcher.handler`: the fixture world and handler, for inspection.
    `open_dispatcher(capture, *, embedder, workdir, base_config=None, capability_env=None,
        pin=True)`: an async context manager yielding a `Dispatcher`.
    `pass2_request(pass1, calls, results, *, content=None)`: production's pass-2 `LLMRequest`.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from backend.capabilities.contracts import ActionRecord, InvocationContext
from backend.capabilities.replies import actions_block
from backend.chat.conversation_handler import ConversationHandler
from backend.chat.turn_scope import TurnScope
from backend.interfaces import EmbeddingProvider
from backend.knowledge.config import KnowledgeConfig
from backend.llm.models import LLMRequest
from backend.llm.models import ToolCall as LLMToolCall

from .fixture_world import FixtureWorld
from .render import Memory, open_session, turn_request


@dataclass(frozen=True, slots=True)
class ToolResult:
    """One executed call: its id, name, the text pass 2 reads, the path it ran and its record.

    `kind` is `capability` when the host ran it (`record` is its `ActionRecord`), else
    `knowledge` (`record` is None).
    """

    tool_call_id: str
    name: str
    content: str
    kind: Literal["knowledge", "capability"]
    record: ActionRecord | None


class Dispatcher:
    """Executes calls on one capture's world; build it with `open_dispatcher`."""

    def __init__(
        self, handler: ConversationHandler, world: FixtureWorld, scope: TurnScope, case: Mapping
    ) -> None:
        self.handler = handler
        self.world = world
        self._scope = scope
        self._case = case
        self._capability_tools = frozenset(
            spec.name for capability in world.capabilities for spec in capability.tools()
        )

    async def run(self, calls: Sequence[LLMToolCall]) -> list[ToolResult]:
        """Run `calls` in order, as production runs a pass's calls one after another."""
        results = []
        for call in calls:
            if call.name in self._capability_tools:
                results.append(await self._capability(call))
            else:
                content = await self.handler._dispatch_tool_with_observability(self._scope, call)
                self._scope.drain_ws_events()
                results.append(ToolResult(call.id, call.name, content, "knowledge", None))
        return results

    async def _capability(self, call: LLMToolCall) -> ToolResult:
        ctx = InvocationContext(
            session_id=self._scope.session_id,
            turn_id=f"{self._case['case_id']}-dispatch",
            utterance=self._case["turn"],
            tool_call_id=call.id,
            source="model",
            now=self.world.clock.now(),
            endpoint=self.world.endpoint,
        )
        record = await self.world.host.invoke(call, ctx, None)
        return ToolResult(call.id, call.name, actions_block((record,)), "capability", record)


@contextlib.asynccontextmanager
async def open_dispatcher(
    capture: Mapping,
    *,
    embedder: EmbeddingProvider,
    workdir: Path | str,
    base_config: KnowledgeConfig | None = None,
    capability_env: Mapping[str, str] | None = None,
    pin: bool = True,
) -> AsyncIterator[Dispatcher]:
    """Rebuild the capture's world and handler, and yield a `Dispatcher` over them.

    Args:
        capture: A `rec-capture/1` record with the renderer's `case` and `fixtures` fields.
        embedder: The embedder the capture was rendered with.
        workdir: A fresh scratch directory for this run key.
    """
    case = capture["case"]
    async with open_session(
        case,
        Memory.from_json(capture["fixtures"]),
        embedder=embedder,
        workdir=workdir,
        base_config=base_config,
        capability_env=capability_env,
        pin=pin,
    ) as session:
        scope = session.handler.open_turn(turn_request(case, session.session_id))
        yield Dispatcher(session.handler, session.world, scope, case)


def pass2_request(
    pass1: LLMRequest,
    calls: Sequence[LLMToolCall],
    results: Sequence[ToolResult],
    *,
    content: str | None = None,
) -> LLMRequest:
    """Production's pass-2 request after `pass1` produced `content` and `calls`.

    `pass1` is not changed; its messages are copied.
    """
    messages = [dict(message) for message in pass1.messages]
    messages.append(
        {
            "role": "assistant",
            "content": content or "",
            "tool_calls": [call.to_openai_dict() for call in calls],
        }
    )
    for result in results:
        messages.append(
            {"role": "tool", "content": result.content, "tool_call_id": result.tool_call_id}
        )
    return LLMRequest(
        messages=messages,
        temperature=pass1.temperature,
        max_tokens=pass1.max_tokens,
        thinking=pass1.thinking,
    )
