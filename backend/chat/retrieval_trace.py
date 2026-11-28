"""Per-turn retrieval trace: every candidate a turn saw and what happened to it.

`ConversationHandler` makes one `TurnTraceBuilder` per turn, feeds it at each
point where a candidate can be kept or lost (auto-inject, the profile dedups,
the budget plan, the two retrieval tools), and writes `build()` to the turn's
`retrieval_context["trace"]`. mist-read-path measures the read path later
from those rows: a candidate that was retrieved and not injected is a missed
memory.

The trace holds refs, ranks, scores and dispositions only. A ref is the
opaque hash `fact_ref` makes of a fact's natural key, so the event store gains
no utterance, chunk or fact text, no vault path and no heading from it.

Version 2 adds the `memory` key, what the ADR-043 fetch did (its
`MemoryStage`, refs and numbers), and the `prompt` key, the turn's
`PromptStats` with the handler's `expected_uncached_est`, so the turn census
and the latency gates read both from the same row. `read_trace` reads either
version into the version-2 shape.

The builder only reads what it is given: it never touches the retrieval
result, the plan or the prompt, so feeding it cannot change what the model
is sent.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from backend.knowledge.models import RetrievalCandidate, RetrievedFact, fact_ref
from backend.memory.models import (
    MemoryCandidate,
    MemoryStage,
    NeedTrace,
    ServingLevel,
    ServingProfile,
    ServingTier,
)

from .context_budget import BudgetPlan, PromptStats

TRACE_VERSION = 2

# Every version `read_trace` reads. Version 1 has no `memory` or `prompt` key and no memory
# charge in `budget`; it was written before the memory fetch reached a turn.
READABLE_TRACE_VERSIONS: tuple[int, ...] = (1, 2)

# Candidates written per retrieval; the rest are counted in `truncated`, which
# keeps a turn's row bounded however many rows the legs return.
MAX_CANDIDATES_PER_RETRIEVAL = 50

Disposition = Literal[
    "injected",
    "injected_label_only",
    "returned",
    "dropped_empty",
    "dropped_profile_dedup",
    "dropped_budget",
    "dropped_no_fit",
    "dropped_compact",
    "not_selected",
]
# `memory`: the memory fetch served the turn in the auto-inject's place.
AutoInjectSkipReason = Literal["disabled", "short_message", "error", "memory"]
TraceTool = Literal["query_vault", "query_knowledge_graph"]
# Why the handler recorded a memory stage the fetcher did not return. `capability_answered`:
# the capability step answered with no model pass, so the fetch was cancelled; the other three
# are the fetcher's own skip reasons, for a handler that has no stage from the fetcher to record.
MemorySkipReason = Literal["capability_answered", "off", "zero_budget", "error"]

_SKIP_REASONS: frozenset[str] = frozenset({"disabled", "short_message", "error", "memory"})
_MEMORY_SKIP_REASONS: frozenset[str] = frozenset(
    {"capability_answered", "off", "zero_budget", "error"}
)
_TRACE_TOOLS: frozenset[str] = frozenset({"query_vault", "query_knowledge_graph"})

# A planner re-render writes each kept fact as `subject -[predicate]-> object`.
# For these sources that line is a label (`VaultNote -[MENTIONS]-> <heading>`,
# `Document -[CONTAINS]-> <title>`) without the fact's text; a graph fact's
# triple is the fact itself.
_LABEL_ONLY_SOURCES: frozenset[str] = frozenset({"vault", "vector"})


def trace_failed() -> dict[str, Any]:
    """Return the marker recorded in place of a trace the builder could not make."""
    return {"v": TRACE_VERSION, "error": "trace_failed"}


def read_trace(raw: object) -> dict[str, Any]:
    """Read a recorded trace of any readable version into the version-2 shape.

    A version-1 trace gains `memory` and `prompt` as null and a `budget` charging no memory
    (`memory_used` 0, `memory_fits` true), which is what its turn did: no memory fetch ran
    before version 2. `v` keeps the version the row was written with. The failure marker is
    returned as recorded. `raw` is not modified.

    Raises:
        ValueError: `raw` is not a trace object, or its version is not readable.
    """
    if not isinstance(raw, Mapping):
        raise ValueError(f"a trace is a JSON object, got {type(raw).__name__}")
    version = raw.get("v")
    # A JSON `true` would compare equal to 1.
    if isinstance(version, bool) or version not in READABLE_TRACE_VERSIONS:
        raise ValueError(f"unreadable trace version: {version!r}")
    trace = dict(raw)
    if "error" in trace:
        return trace
    trace.setdefault("memory", None)
    trace.setdefault("prompt", None)
    budget = trace.get("budget")
    if isinstance(budget, Mapping):
        trace["budget"] = {"memory_used": 0, "memory_fits": True, **budget}
    return trace


def refs_removed(
    before: Sequence[RetrievedFact], after: Sequence[RetrievedFact]
) -> tuple[str, ...]:
    """Return the refs of the facts in `before` that are no longer in `after`.

    Compared by identity, because the profile dedups build `after` by
    filtering `before`, and two distinct facts can compare equal.
    """
    remaining = {id(fact) for fact in after}
    return tuple(fact_ref(fact) for fact in before if id(fact) not in remaining)


@dataclass(frozen=True, slots=True)
class TracedCandidate:
    """One candidate as written to the trace."""

    source: str
    ref: str
    rank: int
    score: float | None
    disposition: Disposition

    def to_json(self) -> dict[str, Any]:
        """Render as the contract's `CANDIDATE` object."""
        return {
            "source": self.source,
            "ref": self.ref,
            "rank": self.rank,
            "score": self.score,
            "disposition": self.disposition,
        }


@dataclass(frozen=True, slots=True)
class _AutoInject:
    ran: bool
    skip_reason: AutoInjectSkipReason | None
    limit: int | None
    candidates: tuple[RetrievalCandidate, ...]


@dataclass(frozen=True, slots=True)
class _Budget:
    facts_kept: int
    facts_dropped: int
    history_kept: int
    history_raw: int
    fits: bool
    kept_refs: frozenset[str]
    dropped_refs: frozenset[str]
    rerendered: bool
    memory_used: int
    memory_fits: bool


@dataclass(frozen=True, slots=True)
class _Prompt:
    stats: PromptStats
    expected_uncached_est: int | None


@dataclass(frozen=True, slots=True)
class _ToolRetrieval:
    tool: TraceTool
    call: int
    limit: int
    candidates: tuple[RetrievalCandidate, ...]
    deduped_refs: frozenset[str]
    unlisted_refs: frozenset[str]


_NOT_RUN = _AutoInject(ran=False, skip_reason=None, limit=None, candidates=())


@dataclass(frozen=True, slots=True)
class _MemorySkip:
    reason: MemorySkipReason
    level: ServingLevel
    tier: ServingTier


def _memory_skip_json(skip: _MemorySkip) -> dict[str, Any]:
    """Render a stage the handler skipped as the `memory` key, in the fetcher stage's shape.

    No block was asked for, so it has no block version and no budget, and no fetch time
    reached the turn's path.
    """
    return {
        "ran": False,
        "skip_reason": skip.reason,
        "level": skip.level,
        "tier": skip.tier,
        "block_version": None,
        "budget_tokens": None,
        "tokens": 0,
        "degraded_reason": None,
        "prefetch_reuse": "none",
        "reranked": 0,
        "suppressed": 0,
        "narrative_suppressed": 0,
        "timings_ms": {
            "stage1": 0.0,
            "stage2": 0.0,
            "rerank": 0.0,
            "queue_wait": 0.0,
            "critical_path": 0.0,
        },
        "need": None,
        "candidates": [],
        "truncated": 0,
    }


def _memory_candidate_json(candidate: MemoryCandidate) -> dict[str, Any]:
    return {
        "source": candidate.source,
        "ref": candidate.ref,
        "alt_ref": candidate.alt_ref,
        "rank": candidate.rank,
        "score": _json_score(candidate.score),
        "item": candidate.item,
        "disposition": candidate.disposition,
        "pool_rank": candidate.pool_rank,
        "ce_rank": candidate.ce_rank,
        "p_ce": _json_score(candidate.p_ce),
    }


def _need_json(need: NeedTrace | None) -> dict[str, Any] | None:
    # Numbers and exemplar-bank ids only: the gate's decision, never the words it read.
    if need is None:
        return None
    return {
        "mode": need.mode,
        "band": need.band,
        "p": _json_score(need.p),
        "theta_low": need.theta_low,
        "theta_high": need.theta_high,
        "band_k": need.band_k,
        "need_ids": list(need.need_ids),
        "no_need_ids": list(need.no_need_ids),
        "context": need.context,
        "context_p": _json_score(need.context_p),
        "degraded": need.degraded,
    }


def _memory_capped(
    candidates: tuple[MemoryCandidate, ...],
) -> tuple[tuple[MemoryCandidate, ...], int]:
    """Keep at most the cap: the injected candidates first, then the rest by rank.

    The fetcher already keeps its stage in this order and caps it (`STAGE_CANDIDATE_CAP`);
    the trace orders and caps again so a stage from any producer is bounded the same way,
    and an injected candidate ranked past the cap is never the one lost.
    """
    ordered = sorted(candidates, key=lambda c: (c.disposition != "injected", c.rank))
    overflow = max(0, len(ordered) - MAX_CANDIDATES_PER_RETRIEVAL)
    return tuple(ordered[:MAX_CANDIDATES_PER_RETRIEVAL]), overflow


def _memory_stage_json(stage: MemoryStage) -> dict[str, Any]:
    """Render a fetcher's stage as the `memory` key; `truncated` counts both caps."""
    kept, overflow = _memory_capped(stage.candidates)
    timings = stage.timings
    return {
        "ran": stage.ran,
        "skip_reason": stage.skip_reason,
        "level": stage.level,
        "tier": stage.tier,
        "block_version": stage.block_version,
        "budget_tokens": stage.budget_tokens,
        "tokens": stage.tokens,
        "degraded_reason": stage.degraded_reason,
        "prefetch_reuse": stage.prefetch_reuse,
        "reranked": stage.reranked,
        "suppressed": stage.suppressed,
        "narrative_suppressed": stage.narrative_suppressed,
        # `total_ms` is the fetch's time from the call, the span the deadline bounds, which
        # is what the turn waited: the census and the latency gates read it as the path.
        "timings_ms": {
            "stage1": timings.stage1_ms,
            "stage2": timings.stage2_ms,
            "rerank": timings.rerank_ms,
            "queue_wait": timings.queue_wait_ms,
            "critical_path": timings.total_ms,
        },
        "need": _need_json(stage.need),
        "candidates": [_memory_candidate_json(c) for c in kept],
        "truncated": stage.truncated + overflow,
    }


def _prompt_json(prompt: _Prompt) -> dict[str, Any]:
    stats = prompt.stats
    return {
        "prefix_tokens_est": stats.prefix_tokens_est,
        "history_tokens_est": stats.history_tokens_est,
        "delta_tokens_est": stats.delta_tokens_est,
        "prompt_tokens": stats.prompt_tokens,
        "cached_tokens": stats.cached_tokens,
        "prefix_changed": stats.prefix_changed,
        "history_compacted": stats.history_compacted,
        "expected_uncached_est": prompt.expected_uncached_est,
    }


def _json_score(score: float | None) -> float | None:
    # The event store serializes with `json.dumps`, which would write a NaN
    # as a bare `NaN` token that strict JSON readers refuse.
    if score is None:
        return None
    value = float(score)
    return value if math.isfinite(value) else None


class TurnTraceBuilder:
    """Collects one turn's retrieval decisions and renders the trace contract.

    Each feed method records what one stage decided; dispositions are worked
    out in `build()`, once every stage has reported, because a candidate's
    fate depends on stages after its retrieval (the dedup, then the plan).
    Feed methods raise `ValueError` on input outside the contract, and
    `build()` raises `KeyError` when a selected auto-inject fact is in
    neither the plan's kept nor its dropped refs; the handler records
    `trace_failed()` for either rather than a trace that would be wrong.
    """

    __slots__ = ("_auto_inject", "_deduped", "_budget", "_tools", "_memory", "_prompt")

    def __init__(self) -> None:
        self._auto_inject: _AutoInject = _NOT_RUN
        self._deduped: frozenset[str] = frozenset()
        self._budget: _Budget | None = None
        self._tools: list[_ToolRetrieval] = []
        self._memory: MemoryStage | _MemorySkip | None = None
        self._prompt: _Prompt | None = None

    def auto_inject_skipped(self, reason: AutoInjectSkipReason, *, limit: int | None) -> None:
        """Record that auto-inject retrieved nothing this turn, and why."""
        if reason not in _SKIP_REASONS:
            raise ValueError(f"unknown auto-inject skip reason: {reason!r}")
        self._auto_inject = _AutoInject(ran=False, skip_reason=reason, limit=limit, candidates=())

    def auto_inject_ran(self, candidates: Iterable[RetrievalCandidate], *, limit: int) -> None:
        """Record the candidates of the auto-inject retrieval."""
        self._auto_inject = _AutoInject(
            ran=True, skip_reason=None, limit=limit, candidates=tuple(candidates)
        )

    def auto_inject_profile_dedup(self, refs: Iterable[str]) -> None:
        """Record the auto-inject facts removed because the profile is injected on its own."""
        self._deduped = self._deduped | frozenset(refs)

    def budget_planned(self, plan: BudgetPlan, *, history_raw: int) -> None:
        """Record the budget plan, with the history length it was given."""
        self._budget = _Budget(
            facts_kept=plan.facts_kept,
            facts_dropped=plan.facts_dropped,
            history_kept=len(plan.pruned_history),
            history_raw=history_raw,
            fits=plan.fits,
            kept_refs=frozenset(plan.kept_fact_refs),
            dropped_refs=frozenset(plan.dropped_fact_refs),
            rerendered=plan.retrieval_rerendered,
            # Read with their defaults because a plan from before the memory part (T11)
            # has neither field; such a plan charged no memory.
            memory_used=getattr(plan, "memory_used", 0),
            memory_fits=getattr(plan, "memory_fits", True),
        )

    def memory_ran(self, stage: MemoryStage) -> None:
        """Record the stage the memory fetch returned, whether or not its search ran.

        A later `memory_ran` or `memory_skipped` replaces it: the trace records the stage
        the turn ended with.
        """
        if not isinstance(stage, MemoryStage):
            raise ValueError(f"memory_ran takes a MemoryStage, got {type(stage).__name__}")
        self._memory = stage

    def memory_skipped(
        self, reason: MemorySkipReason, *, level: ServingLevel, tier: ServingTier
    ) -> None:
        """Record a memory stage the handler skipped, with the serving profile of the turn.

        For a fetch the handler did not start or cancelled, so no stage came back; for
        example `capability_answered`, a turn the capability step answered with no prompt.
        """
        if reason not in _MEMORY_SKIP_REASONS:
            raise ValueError(f"unknown memory skip reason: {reason!r}")
        ServingProfile(level=level, tier=tier)  # raises ValueError for an unknown one
        self._memory = _MemorySkip(reason=reason, level=level, tier=tier)

    def prompt_recorded(self, stats: PromptStats, *, expected_uncached_est: int | None) -> None:
        """Record the turn's prompt statistics and the handler's uncached-token estimate.

        `expected_uncached_est` is what must be new to the server's cache since the
        previous turn (the previous exchange, this turn's delta and the user's message);
        the census compares it with `prompt_tokens - cached_tokens`. A later call replaces
        the record, so the handler can record again once pass 1 reports its usage.
        """
        if expected_uncached_est is not None and expected_uncached_est < 0:
            raise ValueError(
                f"expected_uncached_est must not be negative, got {expected_uncached_est}"
            )
        self._prompt = _Prompt(stats=stats, expected_uncached_est=expected_uncached_est)

    def tool_retrieved(
        self,
        tool: TraceTool,
        *,
        call: int,
        limit: int,
        candidates: Iterable[RetrievalCandidate],
        deduped_refs: Iterable[str] = (),
        unlisted_refs: Iterable[str] = (),
    ) -> None:
        """Record one retrieval made by a tool call.

        Args:
            tool: The tool that retrieved.
            call: The tool call's 1-based position among the turn's tool calls.
            limit: The `limit` the tool passed to the retriever.
            candidates: The retrieval's candidates.
            deduped_refs: Refs the profile dedup removed from the tool result.
            unlisted_refs: Refs of selected facts the compact graph output did
                not list.
        """
        if tool not in _TRACE_TOOLS:
            raise ValueError(f"tool is not a retrieval tool: {tool!r}")
        self._tools.append(
            _ToolRetrieval(
                tool=tool,
                call=call,
                limit=limit,
                candidates=tuple(candidates),
                deduped_refs=frozenset(deduped_refs),
                unlisted_refs=frozenset(unlisted_refs),
            )
        )

    def build(self) -> dict[str, Any]:
        """Render the trace as the turn-trace JSON contract."""
        truncated = 0

        auto_candidates, overflow = self._capped(self._auto_inject.candidates)
        truncated += overflow
        auto_json = [
            self._traced(c, self._auto_inject_disposition(c)).to_json() for c in auto_candidates
        ]

        tools_json: list[dict[str, Any]] = []
        for retrieval in self._tools:
            tool_candidates, overflow = self._capped(retrieval.candidates)
            truncated += overflow
            tools_json.append(
                {
                    "tool": retrieval.tool,
                    "call": retrieval.call,
                    "limit": retrieval.limit,
                    "candidates": [
                        self._traced(c, self._tool_disposition(c, retrieval)).to_json()
                        for c in tool_candidates
                    ],
                }
            )

        budget = self._budget
        budget_json = (
            None
            if budget is None
            else {
                "facts_kept": budget.facts_kept,
                "facts_dropped": budget.facts_dropped,
                "history_kept": budget.history_kept,
                "history_raw": budget.history_raw,
                "fits": budget.fits,
                "memory_used": budget.memory_used,
                "memory_fits": budget.memory_fits,
            }
        )

        memory = self._memory
        memory_json: dict[str, Any] | None
        if memory is None:
            memory_json = None
        elif isinstance(memory, _MemorySkip):
            memory_json = _memory_skip_json(memory)
        else:
            memory_json = _memory_stage_json(memory)
            truncated += memory_json["truncated"]

        return {
            "v": TRACE_VERSION,
            "auto_inject": {
                "ran": self._auto_inject.ran,
                "skip_reason": self._auto_inject.skip_reason,
                "limit": self._auto_inject.limit,
                "candidates": auto_json,
            },
            "tools": tools_json,
            "budget": budget_json,
            "memory": memory_json,
            "prompt": None if self._prompt is None else _prompt_json(self._prompt),
            "truncated": truncated,
        }

    @staticmethod
    def _capped(
        candidates: tuple[RetrievalCandidate, ...],
    ) -> tuple[tuple[RetrievalCandidate, ...], int]:
        """Keep at most the cap, dropping what the turn's outcome least depends on.

        Unselected rows go first, then selected ones, each from the end of
        the leg-and-rank order, so a selected row is never lost while an
        unselected one remains. The kept rows stay in their original order.
        """
        overflow = max(0, len(candidates) - MAX_CANDIDATES_PER_RETRIEVAL)
        if overflow == 0:
            return candidates, 0
        unselected = [i for i, c in enumerate(candidates) if not c.selected]
        selected = [i for i, c in enumerate(candidates) if c.selected]
        drop_order = unselected[::-1] + selected[::-1]
        dropped = set(drop_order[:overflow])
        kept = tuple(c for i, c in enumerate(candidates) if i not in dropped)
        return kept, overflow

    @staticmethod
    def _traced(candidate: RetrievalCandidate, disposition: Disposition) -> TracedCandidate:
        return TracedCandidate(
            source=candidate.source,
            ref=candidate.ref,
            rank=candidate.rank,
            score=_json_score(candidate.score),
            disposition=disposition,
        )

    @staticmethod
    def _retrieval_disposition(candidate: RetrievalCandidate) -> Disposition | None:
        # The first two checks of the contract's order. Every later value
        # describes what happened to a fact the retriever returned, so it is
        # reached only by a selected candidate.
        if candidate.empty:
            return "dropped_empty"
        if not candidate.selected:
            return "not_selected"
        return None

    def _auto_inject_disposition(self, candidate: RetrievalCandidate) -> Disposition:
        retrieval = self._retrieval_disposition(candidate)
        if retrieval is not None:
            return retrieval
        if candidate.ref in self._deduped:
            return "dropped_profile_dedup"
        budget = self._budget
        if budget is None:
            # No planner: the handler injects the retriever's block whole.
            return "injected"
        if not budget.fits:
            return "dropped_no_fit"
        if candidate.ref in budget.dropped_refs:
            return "dropped_budget"
        if candidate.ref in budget.kept_refs:
            if budget.rerendered and candidate.source in _LABEL_ONLY_SOURCES:
                return "injected_label_only"
            return "injected"
        raise KeyError(candidate.ref)

    def _tool_disposition(
        self, candidate: RetrievalCandidate, retrieval: _ToolRetrieval
    ) -> Disposition:
        disposition = self._retrieval_disposition(candidate)
        if disposition is not None:
            return disposition
        if candidate.ref in retrieval.deduped_refs:
            return "dropped_profile_dedup"
        if candidate.ref in retrieval.unlisted_refs:
            return "dropped_compact"
        return "returned"
