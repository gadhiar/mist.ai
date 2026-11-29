"""Cluster 6 — budget-aware context assembly for ConversationHandler.

The conversation prompt is built from three ordered segments: the stable
prefix (persona block, static system template, MIST.md, user profile; the
tool schemas travel beside it), the conversation history, and the per-turn
delta (interruption note, retrieval context, live-data advisory) in the
final user message. Before Cluster 6 every segment was dumped in full and
trusted to fit the model's context window. Bug E (43% empty V6 responses)
traced back to this — persona + retrieval + 30 turns of history consumed
the model's usable attention past Gemma 4 E4B's effective 8K context, and
responses went empty.

Cluster 6 enforces a hard prompt-token budget. The stable prefix and tools
consume from the top as fixed cost; a reserve of `turn_delta_max_tokens`
goes to the delta; history gets the rest. Retrieval is pruned by priority
score to the delta left after the other parts; history is pruned by a
pluggable strategy (`stable_window` by default). All arithmetic happens
BEFORE LLMRequest construction so the model never sees oversized prompts.

Components:
- `TokenCounter`: protocol for token accounting. `ApproximateTokenCounter`
  (char/3.6 heuristic, fast, zero-IO) is the default. `LlamaServerTokenCounter`
  calls llama-server's /tokenize endpoint for exact counts (slow — reserved
  for validation, not inner loop).
- `HistoryStrategy`: protocol for history pruning; every strategy returns a
  `HistorySelection`. `SlidingWindowStrategy` keeps the most recent messages
  that fit; `StableWindowStrategy` moves the window's start in steps so
  consecutive prompts share their history and llama-server can reuse its
  cached prefix.
- `ContextBudgetPlanner`: owns the arithmetic. Computes fixed cost, reserves
  the delta, invokes strategies, returns the pruned retrieval context string
  and pruned history list.
- `TurnDeltaPart` and `PromptStats`: one block of the per-turn delta, and
  the per-turn prompt statistics the handler puts on `TurnScope`.
- `score_fact_for_retrieval_pruning`: priority = similarity x confidence x
  recency-decay.

Spec: ~/.claude/plans/cluster-execution-roadmap.md Cluster 6.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from backend.knowledge.config import ContextBudgetConfig
from backend.knowledge.models import RetrievalResult, RetrievedFact, fact_ref

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# TokenCounter
# ---------------------------------------------------------------------------


class TokenCounter(Protocol):
    """Counts tokens in text and message lists.

    Implementations may be approximate (char-based heuristic) or exact
    (tokenizer API). Budget planning uses this to decide what fits.
    """

    def count(self, text: str) -> int:
        """Return the estimated token count of `text`."""
        ...

    def count_message(self, message: dict[str, Any]) -> int:
        """Return the estimated token count of an OpenAI-format message dict.

        Includes fixed overhead for message boundary tokens (role, delimiters).
        """
        ...

    def count_messages(self, messages: list[dict[str, Any]]) -> int:
        """Return total token count for a list of messages."""
        ...


class ApproximateTokenCounter:
    """Char/3.6 heuristic. Overestimates by ~5-10% for English text.

    Default for budget planning because it's zero-IO and fast. The safety
    margin in `ContextBudgetConfig` absorbs the ~10% estimation error.
    """

    # 3.6 chars/token is conservative (typical English is 3.8-4.2).
    # Overestimating is safe — budget planner prunes earlier than strictly
    # necessary rather than overflowing the real context window.
    CHARS_PER_TOKEN = 3.6

    # Each message has fixed overhead for role + delimiters (OpenAI format).
    PER_MESSAGE_OVERHEAD_TOKENS = 4

    def count(self, text: str) -> int:
        """Approximate token count = ceil(len(text) / CHARS_PER_TOKEN)."""
        if not text:
            return 0
        return math.ceil(len(text) / self.CHARS_PER_TOKEN)

    def count_message(self, message: dict[str, Any]) -> int:
        """Content tokens + PER_MESSAGE_OVERHEAD + 20 per tool_call if present."""
        content = str(message.get("content") or "")
        overhead = self.PER_MESSAGE_OVERHEAD_TOKENS
        # Tool-calls bundled into assistant messages add extra tokens.
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            # Each tool call roughly 15-30 tokens for name + id + args wrapper.
            overhead += 20 * len(tool_calls)
        return self.count(content) + overhead

    def count_messages(self, messages: list[dict[str, Any]]) -> int:
        """Sum of count_message across the list."""
        return sum(self.count_message(m) for m in messages)


# ---------------------------------------------------------------------------
# HistoryStrategy
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HistorySelection:
    """The part of a history a strategy chose, and why its front was cut.

    `messages` is always `history[start_index:]`: every strategy keeps a
    contiguous tail, so a caller can tell which messages were left out by
    index alone.

    `compacted` says what removed messages from the front: `none` when
    nothing beyond the strategy's own message cap was removed (for
    `stable_window`, when the window starts at the first message), `step`
    when `stable_window`'s stepped start removed them, and `budget` when the
    token budget removed more than the cap or the step would have.
    """

    messages: list[dict[str, Any]]
    start_index: int
    compacted: Literal["none", "step", "budget"]


class HistoryStrategy(Protocol):
    """Chooses which history messages fit the budget."""

    def select(
        self,
        history: list[dict[str, Any]],
        budget_tokens: int,
        counter: TokenCounter,
        *,
        max_messages: int | None = None,
        high_water_factor: float = 2.0,
    ) -> HistorySelection:
        """Choose a chronological tail of `history` costing at most `budget_tokens`.

        Args:
            history: The session's full history, oldest first.
            budget_tokens: Token budget for the selected messages.
            counter: Token counter used to cost each message.
            max_messages: The message cap the caller would have sliced to
                (falsy: no cap, as `ConversationSession.get_history` treats it).
            high_water_factor: For strategies that let the window grow past
                `max_messages`, how far (as a multiple) before it is cut.

        Returns:
            A `HistorySelection`; its messages may be empty when the budget is
            too small for any message.
        """
        ...


def _suffix_costs(history: list[dict[str, Any]], counter: TokenCounter) -> list[int]:
    """`costs[i]` is the token cost of `history[i:]`; `costs[len(history)]` is 0."""
    costs = [0] * (len(history) + 1)
    for index in range(len(history) - 1, -1, -1):
        costs[index] = costs[index + 1] + counter.count_message(history[index])
    return costs


class SlidingWindowStrategy:
    """Keeps the most recent messages that fit the budget.

    Caps the history at the last `max_messages`, then walks it in reverse
    (newest first) and accumulates until adding the next message would
    exceed the budget. The window's start moves on every turn, so the
    prompt's history changes at its front each time; `stable_window` exists
    to avoid that.
    """

    def select(
        self,
        history: list[dict[str, Any]],
        budget_tokens: int,
        counter: TokenCounter,
        *,
        max_messages: int | None = None,
        high_water_factor: float = 2.0,
    ) -> HistorySelection:
        """Keep the most recent history messages that fit the token budget.

        `high_water_factor` is accepted for the protocol and not used.
        """
        if not history:
            return HistorySelection(messages=[], start_index=0, compacted="none")
        total = len(history)
        if budget_tokens <= 0:
            return HistorySelection(messages=[], start_index=total, compacted="budget")

        cap_start = max(0, total - max_messages) if max_messages else 0
        start = total
        used = 0
        for index in range(total - 1, cap_start - 1, -1):
            cost = counter.count_message(history[index])
            if used + cost > budget_tokens:
                break
            start = index
            used += cost

        return HistorySelection(
            messages=history[start:],
            start_index=start,
            compacted="budget" if start > cap_start else "none",
        )


class StableWindowStrategy:
    """Moves the history window's start in steps, so the prompt prefix survives turns.

    llama-server reuses its KV cache only up to the first token that differs
    from the previous prompt. A window whose start moves every turn changes
    the history's first message every turn, so nothing after the stable
    prefix is reused. This strategy grows the window append-only and moves
    its start only in steps of `max_messages`, counted from the session's
    first message, when the window would exceed `high_water_factor` x
    `max_messages`. Between steps every prompt extends the previous one.

    Rules, in order:

    1. The start is the first multiple of `max_messages` that keeps the
       window within the high-water mark, but never later than leaving the
       last `max_messages` messages (which binds only for factors below 2).
    2. The start moves back to the beginning of the exchange (the user
       message) it falls in, so the window holds whole exchanges.
    3. Over budget, the start jumps further steps while the window keeps at
       least `max_messages` messages.
    4. If it still does not fit, whole exchanges are dropped from the front
       until it does.

    The selection is a pure function of the history, the budget and the two
    settings, so a replayed session gets the same windows. Without
    `max_messages` there is no step: the whole history is kept and rule 4
    alone applies.
    """

    def select(
        self,
        history: list[dict[str, Any]],
        budget_tokens: int,
        counter: TokenCounter,
        *,
        max_messages: int | None = None,
        high_water_factor: float = 2.0,
    ) -> HistorySelection:
        """Select the stepped window, then fit it to the budget."""
        total = len(history)
        if total == 0:
            return HistorySelection(messages=[], start_index=0, compacted="none")
        if budget_tokens <= 0:
            return HistorySelection(messages=[], start_index=total, compacted="budget")

        exchange_starts = [
            index
            for index, message in enumerate(history)
            if index == 0 or message.get("role") == "user"
        ]

        def exchange_start_at_or_before(index: int) -> int:
            return max(start for start in exchange_starts if start <= index)

        costs = _suffix_costs(history, counter)
        compacted: Literal["none", "step", "budget"] = "none"
        start = 0
        if max_messages:
            high_water = int(high_water_factor * max_messages)
            step = max(0, math.ceil((total - high_water) / max_messages))
            floor_start = max(0, total - max_messages)
            start = exchange_start_at_or_before(min(step * max_messages, floor_start))
            if start > 0:
                compacted = "step"
            while costs[start] > budget_tokens:
                step += 1
                candidate = exchange_start_at_or_before(step * max_messages)
                if candidate <= start or total - candidate < max_messages:
                    break
                start = candidate
                compacted = "budget"

        while costs[start] > budget_tokens:
            later = [index for index in exchange_starts if index > start]
            start = later[0] if later else total
            compacted = "budget"

        return HistorySelection(messages=history[start:], start_index=start, compacted=compacted)


_HISTORY_STRATEGIES: dict[str, HistoryStrategy] = {
    "sliding_window": SlidingWindowStrategy(),
    "stable_window": StableWindowStrategy(),
}


def get_history_strategy(name: str) -> HistoryStrategy:
    """Look up a registered history strategy by name. Falls back to sliding_window."""
    strategy = _HISTORY_STRATEGIES.get(name)
    if strategy is None:
        logger.warning("Unknown history_strategy %r; falling back to sliding_window", name)
        return _HISTORY_STRATEGIES["sliding_window"]
    return strategy


# ---------------------------------------------------------------------------
# Retrieval priority scoring
# ---------------------------------------------------------------------------


def score_fact_for_retrieval_pruning(
    fact: RetrievedFact,
    *,
    now: datetime | None = None,
    recency_half_life_days: float = 30.0,
) -> float:
    """Priority score for retrieval pruning = similarity x confidence x recency.

    - similarity: `fact.similarity_score` (0-1, from vector search or RRF merge)
    - confidence: `fact.properties["confidence"]` if present, else 1.0
    - recency: exponential decay from `fact.created_at` with the given
      half-life; facts with no created_at get recency=1.0 (assume fresh)

    Higher score = keep. Pruning sorts descending and truncates.
    """
    similarity = float(fact.similarity_score or 0.0)

    confidence_raw = (fact.properties or {}).get("confidence")
    try:
        confidence = float(confidence_raw) if confidence_raw is not None else 1.0
    except (TypeError, ValueError):
        confidence = 1.0

    recency = 1.0
    created_at_raw = getattr(fact, "created_at", None)
    if created_at_raw:
        try:
            if isinstance(created_at_raw, str):
                created_at = datetime.fromisoformat(created_at_raw.replace("Z", "+00:00"))
            elif isinstance(created_at_raw, datetime):
                created_at = created_at_raw
            else:
                created_at = None
            if created_at is not None:
                if created_at.tzinfo is None:
                    created_at = created_at.replace(tzinfo=UTC)
                now_aware = now or datetime.now(UTC)
                age_days = max(0.0, (now_aware - created_at).total_seconds() / 86400.0)
                recency = 0.5 ** (age_days / recency_half_life_days)
        except (ValueError, TypeError) as exc:
            logger.debug("Recency parse failed for fact %s: %s", fact.object, exc)

    return similarity * confidence * recency


# ---------------------------------------------------------------------------
# Turn delta and prompt statistics
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TurnDeltaPart:
    """One block of the per-turn delta, the context that varies every turn.

    The delta goes after the history, in the final user message (or one
    system message directly before it), so a change in it never invalidates
    the cached prefix of the next prompt. `kind` orders the block inside the
    one `<context>` tag it is rendered in; it adds no label, so `text` says
    what the block is. `prunable` marks a block the planner may shorten to
    fit the delta budget (retrieval, memory); the others are charged whole.
    No producer of `clock` or `memory` parts exists yet. `register` asks a
    `tts` turn for a short spoken reply; it is in the delta rather than the
    prefix so that typed and spoken turns share one cached prefix.
    """

    kind: Literal["clock", "interruption", "retrieval", "memory", "live_advisory", "register"]
    text: str
    prunable: bool


@dataclass(frozen=True, slots=True)
class PromptStats:
    """Prompt-size and cache statistics for one turn, kept on `TurnScope.prompt_stats`.

    The `*_est` counts are the planner's token estimates, taken when the
    prompt is built. `prompt_tokens` and `cached_tokens` (prompt tokens the
    server took from its KV cache) come from the provider's usage for
    pass 1, None until that pass finishes or when the provider reports
    nothing. `prefix_changed` is True when the stable prefix
    or the tool schemas differ from the session's previous turn.
    `history_compacted` is the history selection's `compacted`.
    """

    prefix_tokens_est: int
    history_tokens_est: int
    delta_tokens_est: int
    prompt_tokens: int | None
    cached_tokens: int | None
    prefix_changed: bool
    history_compacted: Literal["none", "step", "budget"]


# ---------------------------------------------------------------------------
# Budget plan and planner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetPlan:
    """Result of budget planning for a single turn.

    Returned by `ContextBudgetPlanner.plan()`. Callers use `pruned_retrieval_text`
    in place of the raw retrieval block and `pruned_history` in place of the
    full history list. `fits` is False when even the minimum (persona + static)
    exceeds context_window — a hard stop that should log + degrade gracefully.

    `fixed_cost` is the stable prefix plus the tool schemas. `delta_budget`
    is the reserve for the per-turn delta, `retrieval_budget` the part of it
    left to retrieval, and `history_budget` the rest; `retrieval_used` and
    `history_used` are what the pruned output actually consumed.
    `history_compacted` is the history strategy's `HistorySelection.compacted`
    (`budget` when nothing fits at all).

    `kept_fact_refs` and `dropped_fact_refs` name the facts behind
    `facts_kept` and `facts_dropped` (see `fact_ref`), so the turn trace can
    say which memories the budget cost. `retrieval_rerendered` is True when the
    planner rendered the kept facts itself as `subject -[predicate]-> object`
    lines instead of passing the retriever's block through, which leaves a
    vault or vector fact in the prompt as a label without its text.

    `memory_used` is the memory part's token count, charged to
    `retrieval_budget` (0 with no memory part), and `memory_fits` says whether
    it is within that budget. The planner never shortens the memory block: the
    block was packed to `delta_allowance` before the plan, so a False here
    means another delta part grew since, and the caller re-packs to
    `retrieval_budget` or drops the block.
    """

    fits: bool
    total_budget: int
    fixed_cost: int
    retrieval_budget: int
    history_budget: int
    pruned_retrieval_text: str | None
    pruned_history: list[dict[str, Any]]
    retrieval_used: int
    history_used: int
    facts_kept: int
    facts_dropped: int
    kept_fact_refs: tuple[str, ...] = ()
    dropped_fact_refs: tuple[str, ...] = ()
    retrieval_rerendered: bool = False
    history_compacted: Literal["none", "step", "budget"] = "none"
    delta_budget: int = 0
    memory_used: int = 0
    memory_fits: bool = True


@dataclass(frozen=True, slots=True)
class _Allowance:
    """The budget split shared by `delta_allowance` and `plan()`.

    One computation feeds both, so the allowance the memory fetch packs to
    before the plan is the `retrieval_budget` the plan then charges it to.
    `memory` is the turn's one memory part, kept apart from the parts
    charged whole.
    """

    total_budget: int
    fixed_cost: int
    flex_budget: int
    delta_budget: int
    history_budget: int
    retrieval_budget: int
    memory: TurnDeltaPart | None


@dataclass(frozen=True, slots=True)
class _RetrievalPrune:
    """What `_prune_retrieval` emitted and which facts it kept and dropped."""

    text: str
    used_tokens: int
    kept: tuple[RetrievedFact, ...]
    dropped: tuple[RetrievedFact, ...]
    rerendered: bool


def _refs(facts: list[RetrievedFact] | tuple[RetrievedFact, ...]) -> tuple[str, ...]:
    return tuple(fact_ref(fact) for fact in facts)


class ContextBudgetPlanner:
    """Computes per-turn budget allocation and prunes retrieval + history.

    Constructor takes the config and a TokenCounter. `plan()` is called once
    per turn BEFORE `LLMRequest` construction with the already-serialized
    persona block, static template, tools schema, retrieval result, and
    conversation history.

    Separation from `_build_messages`: the planner owns arithmetic, the
    handler owns message composition. This lets us unit-test the math with
    trivial fakes instead of wiring a full handler.
    """

    def __init__(
        self,
        config: ContextBudgetConfig,
        counter: TokenCounter | None = None,
        history_strategy: HistoryStrategy | None = None,
    ) -> None:
        """Initialize the planner with config and optional counter/strategy injections.

        Raises:
            ValueError: `config.context_window` is not a resolved int. This
                catches an unresolved `"auto"` sentinel (MIS-171 T4) reaching
                the arithmetic in `plan()` -- callers building from
                `ContextBudgetConfig.from_env()` must resolve `"auto"` to a
                concrete window first, e.g. via
                `backend.factories.resolve_context_budget_window`.
        """
        if not isinstance(config.context_window, int):
            raise ValueError(
                f"ContextBudgetPlanner requires config.context_window to be a "
                f"resolved int, got {config.context_window!r}. Resolve the "
                f"'auto' sentinel before constructing the planner (see "
                f"backend.factories.resolve_context_budget_window)."
            )
        self._config = config
        self._counter = counter or ApproximateTokenCounter()
        self._history_strategy = history_strategy or get_history_strategy(config.history_strategy)

    @property
    def config(self) -> ContextBudgetConfig:
        """Return the config the planner budgets with."""
        return self._config

    @property
    def counter(self) -> TokenCounter:
        """Return the injected or default TokenCounter."""
        return self._counter

    @property
    def history_strategy(self) -> HistoryStrategy:
        """Return the injected or default HistoryStrategy."""
        return self._history_strategy

    def _fixed_segment_tokens(self, segments: list[str]) -> int:
        """Per-message overhead + content tokens for the fixed-cost segments."""
        total = 0
        for seg in segments:
            if seg:
                total += self._counter.count(seg)
                total += ApproximateTokenCounter.PER_MESSAGE_OVERHEAD_TOKENS
        return total

    def _tools_schema_tokens(self, tools: list[dict] | None) -> int:
        """Approximate tokens consumed by the OpenAI tool schema array.

        The serialized JSON lives outside the `messages` array in the wire
        format but still counts against the prompt window. Char/3.6 estimate
        over the JSON serialization is close enough for budget purposes.
        """
        if not tools:
            return 0
        import json

        serialized = json.dumps(tools)
        return self._counter.count(serialized)

    def _allowance(
        self,
        *,
        persona_text: str | None,
        static_text: str,
        tools: list[dict] | None,
        max_output_tokens: int,
        extra_fixed_texts: list[str] | None,
        delta_parts: list[TurnDeltaPart] | None,
        live_advisory_text: str | None,
    ) -> _Allowance:
        """Split the window into fixed cost, delta reserve, retrieval and history.

        The memory part is left out of the whole-parts cost: it is charged to
        the retrieval allowance instead, so the allowance computed before the
        fetch (no block yet) and the one in the plan (block present) agree.

        Raises:
            ValueError: `delta_parts` holds more than one memory part, or a
                prunable one.
        """
        memory_parts = [part for part in delta_parts or [] if part.kind == "memory"]
        if len(memory_parts) > 1:
            raise ValueError(
                f"plan() takes at most one memory part, got {len(memory_parts)}; "
                f"the memory block is rendered once per turn"
            )
        memory = memory_parts[0] if memory_parts else None
        if memory is not None and memory.prunable:
            raise ValueError(
                "the memory part must have prunable=False: the planner never shortens "
                "the memory block, the fetcher packs it to `delta_allowance`"
            )

        total_budget = max(
            0,
            self._config.context_window
            - max_output_tokens
            - self._config.output_reserve_tokens
            - self._config.safety_margin_tokens,
        )

        # Fixed segments: the stable prefix, never pruned.
        fixed_texts = [t for t in (persona_text, static_text) if t]
        fixed_texts += [t for t in (extra_fixed_texts or []) if t]
        fixed_cost = self._fixed_segment_tokens(fixed_texts)
        fixed_cost += self._tools_schema_tokens(tools)

        flex_budget = max(0, total_budget - fixed_cost)
        if flex_budget <= 0:
            return _Allowance(
                total_budget=total_budget,
                fixed_cost=fixed_cost,
                flex_budget=0,
                delta_budget=0,
                history_budget=0,
                retrieval_budget=0,
                memory=memory,
            )

        # The delta reserve is taken whole, used or not, so history_budget
        # depends on the prefix alone. Retrieval (or the memory block) gets
        # what the parts charged whole leave of the reserve, capped by the
        # ratio of the flex budget.
        delta_budget = min(self._config.turn_delta_max_tokens, flex_budget)
        whole_texts = [part.text for part in delta_parts or [] if part.kind != "memory"]
        if live_advisory_text:
            whole_texts.append(live_advisory_text)
        whole_parts_cost = self._fixed_segment_tokens(whole_texts)
        retrieval_budget = max(
            0,
            min(
                delta_budget - whole_parts_cost,
                int(flex_budget * self._config.retrieval_budget_ratio),
            ),
        )
        return _Allowance(
            total_budget=total_budget,
            fixed_cost=fixed_cost,
            flex_budget=flex_budget,
            delta_budget=delta_budget,
            history_budget=flex_budget - delta_budget,
            retrieval_budget=retrieval_budget,
            memory=memory,
        )

    def delta_allowance(
        self,
        *,
        persona_text: str | None,
        static_text: str,
        history: list[dict[str, Any]],
        tools: list[dict] | None,
        max_output_tokens: int,
        extra_fixed_texts: list[str] | None = None,
        max_history: int | None = None,
        delta_parts: list[TurnDeltaPart] | None = None,
    ) -> int:
        """Return the retrieval allowance `plan()` will give the same inputs.

        The memory fetch runs before the plan and packs its block to this
        figure, so the block fits when `plan()` charges it to
        `retrieval_budget`. The arguments mirror `plan()`'s so a caller can
        pass one set to both; `history` and `max_history` do not move the
        allowance, because the history budget is what the delta reserve
        leaves, not the other way round. A memory part in `delta_parts` is
        validated as in `plan()` and does not change the result.

        Raises:
            ValueError: `delta_parts` holds more than one memory part, or a
                prunable one.
        """
        return self._allowance(
            persona_text=persona_text,
            static_text=static_text,
            tools=tools,
            max_output_tokens=max_output_tokens,
            extra_fixed_texts=extra_fixed_texts,
            delta_parts=delta_parts,
            live_advisory_text=None,
        ).retrieval_budget

    def plan(
        self,
        *,
        persona_text: str | None,
        static_text: str,
        retrieval_result: RetrievalResult | None,
        history: list[dict[str, Any]],
        tools: list[dict] | None,
        max_output_tokens: int,
        extra_fixed_texts: list[str] | None = None,
        max_history: int | None = None,
        delta_parts: list[TurnDeltaPart] | None = None,
        live_advisory_text: str | None = None,
    ) -> BudgetPlan:
        """Plan the budget allocation for a single turn.

        Only the stable prefix and the tool schemas are fixed cost. The
        per-turn delta gets its own reserve of `turn_delta_max_tokens`
        (capped at what the prefix leaves), whether or not this turn uses it,
        so the history budget stays the same while the prefix and tools do; before
        this, a live advisory was charged as fixed cost and moved the history
        budget whenever it appeared. Inside the reserve, `delta_parts` are
        charged first and retrieval is pruned by priority score to what is
        left, capped also at `retrieval_budget_ratio` of the flex budget.

        Args:
            persona_text: Serialized persona block (MistContext.as_system_prompt_block
                or as_conversation_block).
            static_text: Static system-template body.
            retrieval_result: Auto-RAG result (or None if retrieval was skipped).
            history: Conversation history messages in chronological order.
                The history strategy chooses the window from it, so pass the
                whole history rather than a pre-sliced tail.
            tools: Tool schema array passed alongside messages.
            max_output_tokens: `LLMRequest.max_tokens` for the coming call.
            extra_fixed_texts: Additional always-injected blocks (vault
                conventions, curated user profile) in their FORMATTED message
                form. Counting them is load-bearing: unaccounted always-on
                blocks eat the quality envelope past the 256-token safety
                margin while the planner believes pruned retrieval/history
                still fits.
            max_history: Message cap handed to the history strategy as
                `max_messages`, with `config.history_high_water_factor`.
            delta_parts: The delta parts, as rendered text. All but `memory`
                are charged whole (interruption note, live advisory, clock).
                At most one `memory` part, `prunable=False`, is charged to
                `retrieval_budget` instead and reported in `memory_used` and
                `memory_fits`; it is never pruned.
            live_advisory_text: Advisory text charged exactly like a
                `live_advisory` entry in `delta_parts`; the keyword callers
                used before `delta_parts` existed.

        Returns:
            BudgetPlan describing what survives the budget, what got pruned,
            and whether anything fits at all.

        Raises:
            ValueError: `delta_parts` holds more than one memory part or a
                prunable one, or a memory part comes with a
                `retrieval_result`: the memory block replaces auto-retrieval,
                and the two cannot share one allowance.
        """
        allowance = self._allowance(
            persona_text=persona_text,
            static_text=static_text,
            tools=tools,
            max_output_tokens=max_output_tokens,
            extra_fixed_texts=extra_fixed_texts,
            delta_parts=delta_parts,
            live_advisory_text=live_advisory_text,
        )
        if allowance.memory is not None and retrieval_result is not None:
            raise ValueError(
                "plan() got a memory part and a retrieval_result: the memory block "
                "replaces auto-retrieval, so a turn carries one or the other"
            )
        total_budget = allowance.total_budget
        fixed_cost = allowance.fixed_cost
        retrieval_budget = allowance.retrieval_budget
        # Counted as the memory block counts itself (`block.py`), without a
        # message overhead, so a block packed to the allowance fits it.
        memory_used = self._counter.count(allowance.memory.text) if allowance.memory else 0
        memory_fits = memory_used <= retrieval_budget

        if allowance.flex_budget <= 0:
            logger.warning(
                "ContextBudgetPlanner: fixed_cost %d exceeds total_budget %d "
                "(ctx=%d, max_out=%d, reserve=%d, safety=%d). Emitting empty "
                "retrieval + history.",
                fixed_cost,
                total_budget,
                self._config.context_window,
                max_output_tokens,
                self._config.output_reserve_tokens,
                self._config.safety_margin_tokens,
            )
            return BudgetPlan(
                fits=False,
                total_budget=total_budget,
                fixed_cost=fixed_cost,
                retrieval_budget=0,
                history_budget=0,
                pruned_retrieval_text=None,
                pruned_history=[],
                retrieval_used=0,
                history_used=0,
                facts_kept=0,
                facts_dropped=(len(retrieval_result.facts) if retrieval_result else 0),
                dropped_fact_refs=(_refs(retrieval_result.facts) if retrieval_result else ()),
                history_compacted="budget" if history else "none",
                memory_used=memory_used,
                memory_fits=memory_fits,
            )

        delta_budget = allowance.delta_budget
        history_budget = allowance.history_budget

        # Prune retrieval by priority score.
        pruned_retrieval_text: str | None = None
        retrieval_used = 0
        kept_facts: tuple[RetrievedFact, ...] = ()
        dropped_facts: tuple[RetrievedFact, ...] = ()
        retrieval_rerendered = False
        if retrieval_result is not None and retrieval_result.total_facts > 0:
            prune = self._prune_retrieval(retrieval_result, retrieval_budget)
            pruned_retrieval_text = prune.text
            retrieval_used = prune.used_tokens
            kept_facts = prune.kept
            dropped_facts = prune.dropped
            retrieval_rerendered = prune.rerendered

        # Prune history by strategy.
        selection = self._history_strategy.select(
            history,
            history_budget,
            self._counter,
            max_messages=max_history,
            high_water_factor=self._config.history_high_water_factor,
        )
        history_used = self._counter.count_messages(selection.messages)

        return BudgetPlan(
            fits=True,
            total_budget=total_budget,
            fixed_cost=fixed_cost,
            retrieval_budget=retrieval_budget,
            history_budget=history_budget,
            pruned_retrieval_text=pruned_retrieval_text,
            pruned_history=selection.messages,
            retrieval_used=retrieval_used,
            history_used=history_used,
            facts_kept=len(kept_facts),
            facts_dropped=len(dropped_facts),
            kept_fact_refs=_refs(kept_facts),
            dropped_fact_refs=_refs(dropped_facts),
            retrieval_rerendered=retrieval_rerendered,
            history_compacted=selection.compacted,
            delta_budget=delta_budget,
            memory_used=memory_used,
            memory_fits=memory_fits,
        )

    def _prune_retrieval(
        self,
        retrieval_result: RetrievalResult,
        budget_tokens: int,
    ) -> _RetrievalPrune:
        """Score facts, sort descending, emit as formatted context until budget hits.

        When the full formatted context already fits, emits it verbatim (no
        scoring overhead) and keeps every fact in retrieval order. Otherwise
        the kept facts are the highest-scored prefix and the dropped facts the
        rest, both in score order, and the result counts as re-rendered even
        when nothing fits.
        """
        full_text = retrieval_result.formatted_context or ""
        full_cost = (
            self._counter.count(full_text) + ApproximateTokenCounter.PER_MESSAGE_OVERHEAD_TOKENS
        )
        if full_cost <= budget_tokens:
            return _RetrievalPrune(
                text=full_text,
                used_tokens=full_cost,
                kept=tuple(retrieval_result.facts),
                dropped=(),
                rerendered=False,
            )

        scored = sorted(
            retrieval_result.facts,
            key=score_fact_for_retrieval_pruning,
            reverse=True,
        )

        kept: list[RetrievedFact] = []
        used = 0
        # Header framing per ADR-010 invariant 4 — vault-only retrieval
        # (intent="historical") must not be framed as graph context, so the
        # model does not treat the chunks as authoritative search results
        # from the reasoning substrate.
        if retrieval_result.intent == "historical":
            header = f"Relevant prose from your vault (query: '{retrieval_result.query}'):\n"
        else:
            header = f"Relevant knowledge from your graph (query: '{retrieval_result.query}'):\n"
        used += self._counter.count(header) + ApproximateTokenCounter.PER_MESSAGE_OVERHEAD_TOKENS

        for fact in scored:
            line = f"- {fact.subject} -[{fact.predicate}]-> {fact.object}\n"
            cost = self._counter.count(line)
            if used + cost > budget_tokens:
                break
            kept.append(fact)
            used += cost

        # `kept` is a prefix of `scored`: the loop stops at the first misfit.
        dropped = tuple(scored[len(kept) :])
        if not kept:
            return _RetrievalPrune(
                text="", used_tokens=0, kept=(), dropped=dropped, rerendered=True
            )

        body = "".join(f"- {f.subject} -[{f.predicate}]-> {f.object}\n" for f in kept)
        text = header + body
        return _RetrievalPrune(
            text=text, used_tokens=used, kept=tuple(kept), dropped=dropped, rerendered=True
        )
