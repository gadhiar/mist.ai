"""Stream events emitted by the canonical conversation pipeline.

`ConversationHandler.handle_message_streaming` yields a sequence of these
events. Token + Complete are the load-bearing pair emitted by v1; Thinking
and Filler are extensibility hooks reserved for future iterations. WSEvent
carries pre-formed FE-bound JSON payloads (tool_call_started, cards_summon,
graph_subgraph, etc.) emitted mid-turn for ADR-017 observability.
StateHint and HandOff are seams for a speaking state and for a slower route
that continues the turn after a spoken acknowledgement; nothing emits them
yet.

Pattern motivated by Claude's per-turn shape: input goes in, the LLM
executes whatever it needs (retrieval, tool calls, regen), tokens stream
out, a Complete event terminates the stream. Caller (text client / voice
TTS layer) decides presentation. Extraction is a post-stream side effect
fired before Complete yields and is invisible to the caller.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from backend.memory.models import MemoryItem


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """Base class for events yielded by the streaming conversation pipeline."""


@dataclass(frozen=True, slots=True)
class Token(StreamEvent):
    """A token of the user-facing response.

    `pass_num=1` for tokens streamed from the initial LLM call; `pass_num=N`
    for the pass after tool round N-1, up to `_MAX_TOOL_ROUNDS` + 1 (emitted
    only when the LLM invoked tools mid-turn).

    `is_error` marks the one Token the pipeline's error path emits ("I
    encountered an error: ..."). It is displayed and recorded like any other
    Token, but a voice consumer must not speak it.
    """

    text: str
    pass_num: int = 1
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class Thinking(StreamEvent):
    """Internal reasoning step. Reserved for future implementation.

    Default behavior: not emitted. Future: will surface model reasoning blocks
    similar to Claude's thinking content. Caller may display, log, or ignore.
    """

    text: str


@dataclass(frozen=True, slots=True)
class Filler(StreamEvent):
    """Bridge text during pauses (retrieval, tool execution, extended thinking).

    Reserved for future implementation. Default behavior: not emitted. Future:
    will surface short bridge phrases at retrieval entry / tool dispatch /
    extended LLM latency so voice path can TTS them and maintain conversational
    flow during otherwise silent gaps. Examples: "One moment", "Let me check".
    """

    text: str


@dataclass(frozen=True, slots=True)
class Complete(StreamEvent):
    """Terminal stream event. Response generation finished, slop filter applied.

    `final_response` is the post-filter version. If a regen fired during
    slop check, `final_response` reflects the regenerated text rather than
    whatever was streamed in earlier Token events. Callers that displayed
    raw tokens should reconcile to `final_response` on receipt of Complete.

    `tool_calls_used` and `duration_ms` are observability fields.
    """

    final_response: str
    tool_calls_used: int = 0
    duration_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class WSEvent(StreamEvent):
    """Pre-formed FE-bound JSON event payload emitted mid-turn.

    Carries tool_call_started, tool_call_completed, cards_summon,
    cards_dismiss, graph_subgraph, and other ADR-017 discriminated events
    that originate inside the conversation pipeline. The pipeline does not
    hold a WebSocket reference; the turn controller
    (`TurnController._on_ws_event`, `backend/realtime/turn.py`) sends each
    payload on the turn's own session, without coupling the handler to the
    WS layer.

    `payload` is the full event body including the ADR-017 `type` field;
    the bridge serializes it via json.dumps and forwards as-is.
    """

    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class StateHint(StreamEvent):
    """The speaking state for the reply's following text, chosen upstream per turn.

    A member of `backend.realtime.speech.SPEAKING_STATES`; "neutral" returns to the default.
    The turn starts neutral, and a state never carries into the next turn.

    This module names the vocabulary without importing the realtime package:
    the voice turn controller checks the state, and reads one outside the
    vocabulary as "neutral". No emitter exists yet.
    """

    state: str


@dataclass(frozen=True, slots=True)
class HandOff(StreamEvent):
    """A slower route continues this turn; speak `ack_text` now.

    Yielded at most once, before any `Token`. `ack_text` is the start of the reply's
    text: the continuation's `Token`s follow it in the same stream, and the turn's
    `Complete.final_response` starts with it. A consumer must treat `ack_text` as the
    text of a `Token` if it does not handle `HandOff` itself.

    No emitter exists yet (`grep -rn "HandOff(" backend` finds only this
    class). Its consumer is `TurnController._on_handoff`
    (`backend/realtime/turn.py`).
    """

    ack_text: str


@dataclass(frozen=True, slots=True)
class StandingSource:
    """A document that reaches every turn's prompt whatever the query, named without its text.

    `kind` is `profile` (the user's curated profile, `ref` its vault-relative path),
    `conventions` (the vault's conventions document, `ref` `MIST.md`) or `self_model` (MIST's
    identity, `ref` its vault note when it has one, else the graph node `mist-identity`).
    """

    kind: Literal["profile", "conventions", "self_model"]
    ref: str


@dataclass(frozen=True, slots=True)
class MemoryContextEvent(StreamEvent):
    """What memory one turn's prompt carried, for a client to show beside the reply.

    Yielded once per turn on the memory read path: before the first `Token` when the turn
    reaches the model, even with an empty block, and after the template's events when the
    capability step answers it. A turn on the legacy path (no fetcher, or memory disabled)
    yields none. `degraded_reason` is the fetch's own reason, or one the handler sets:
    `context_budget` when the block was dropped to fit the prompt, `capability_answered`
    when no prompt was built. `standing` names the standing documents the prompt carried,
    in prompt order. A consumer that does not know this event can ignore it; it carries
    nothing the reply's text depends on.
    """

    turn_id: str
    level: str
    tier: str
    budget_tokens: int
    tokens: int
    degraded_reason: str | None
    items: tuple["MemoryItem", ...]
    standing: tuple[StandingSource, ...]
