"""Trace version 2: the memory stage, the prompt stats and the readers of both versions.

The `memory` key records what the ADR-043 fetch did, by ref and never by text, and the
`prompt` key what the prompt cost, so the turn census and the latency gates read them from the
event store. The canary test runs a real fetch over an index whose every item, and the query,
hold one unique string, and asserts that string reaches no byte of the trace.

Readers of the trace in the repository, by
`git grep -n -E 'TRACE_VERSION|retrieval_trace|trace_failed' -- backend scripts`: none. The
matches are `backend/chat/conversation_handler.py`, which writes it, `turn_scope.py`, which holds
the builder, `retrieval_trace.py` itself, and a comment in
`scripts/eval_harness/memory_answers.py` naming the tool list. So `read_trace` is the one
reader, and it accepts versions 1 and 2.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from backend.chat.context_budget import BudgetPlan, PromptStats
from backend.chat.retrieval_trace import (
    MAX_CANDIDATES_PER_RETRIEVAL,
    READABLE_TRACE_VERSIONS,
    TRACE_VERSION,
    TurnTraceBuilder,
    read_trace,
    trace_failed,
)
from backend.knowledge.models import RetrievalCandidate, graph_ref, vault_ref
from backend.memory.block import MemoryBlockBuilder
from backend.memory.config import MemoryConfig
from backend.memory.fact_index import FactIndex
from backend.memory.fetcher import FetcherExecutors, MemoryFetcher
from backend.memory.index_db import open_index, open_reader
from backend.memory.models import (
    Candidate,
    FactRow,
    FetchTimings,
    MemoryCandidate,
    MemoryRequest,
    MemoryStage,
    NeedTrace,
    NoteSource,
    ServingProfile,
    fact_key,
)
from tests.fakes.memory_fakes import FakeClock, FakeEmbedder, FakeReranker, FakeTokenCounter

_MEMORY_KEYS = {
    "ran",
    "skip_reason",
    "level",
    "tier",
    "block_version",
    "budget_tokens",
    "tokens",
    "degraded_reason",
    "prefetch_reuse",
    "reranked",
    "suppressed",
    "narrative_suppressed",
    "timings_ms",
    "need",
    "candidates",
    "truncated",
}
_TIMING_KEYS = {"stage1", "stage2", "rerank", "queue_wait", "critical_path"}
_MEMORY_CANDIDATE_KEYS = {
    "source",
    "ref",
    "alt_ref",
    "rank",
    "score",
    "item",
    "disposition",
    "pool_rank",
    "ce_rank",
    "p_ce",
}
_PROMPT_KEYS = {
    "prefix_tokens_est",
    "history_tokens_est",
    "delta_tokens_est",
    "prompt_tokens",
    "cached_tokens",
    "prefix_changed",
    "history_compacted",
    "expected_uncached_est",
}

# A version-1 trace as `conversation_handler` recorded it before this change, copied in the
# shape the event store's JSON column holds.
_V1_TRACE_JSON = """
{
  "v": 1,
  "auto_inject": {
    "ran": true,
    "skip_reason": null,
    "limit": 3,
    "candidates": [
      {"source": "vault", "ref": "vault:0123456789abcdef0123", "rank": 1, "score": 0.42,
       "disposition": "injected"}
    ]
  },
  "tools": [
    {"tool": "query_knowledge_graph", "call": 1, "limit": 20, "candidates": [
      {"source": "graph", "ref": "graph:fedcba9876543210fedc", "rank": 1, "score": 0.8,
       "disposition": "returned"}
    ]}
  ],
  "budget": {"facts_kept": 1, "facts_dropped": 0, "history_kept": 2, "history_raw": 4,
             "fits": true},
  "truncated": 0
}
"""


def _graph(rank: int, *, disposition: str = "dropped_rank", item: int | None = None):
    subject, obj = "user", f"object-{rank}"
    return MemoryCandidate(
        source="graph",
        ref=graph_ref(subject, "USES", obj),
        alt_ref=graph_ref(obj, "USES", subject),
        rank=rank,
        score=1 / (60 + rank),
        item=item,
        disposition=disposition,  # type: ignore[arg-type]
        pool_rank=rank,
    )


def _stage(
    candidates: tuple[MemoryCandidate, ...] = (),
    *,
    ran: bool = True,
    skip_reason: str | None = None,
    truncated: int = 0,
    need: NeedTrace | None = None,
    timings: FetchTimings | None = None,
    prefetch_reuse: str = "none",
) -> MemoryStage:
    return MemoryStage(
        ran=ran,
        skip_reason=skip_reason,  # type: ignore[arg-type]
        level="full",
        tier="top",
        block_version=2,
        budget_tokens=480,
        tokens=96,
        degraded_reason=None,
        prefetch_reuse=prefetch_reuse,  # type: ignore[arg-type]
        reranked=12,
        suppressed=1,
        narrative_suppressed=0,
        timings=timings or FetchTimings(),
        candidates=candidates,
        truncated=truncated,
        need=need,
    )


def _plan(**memory: Any) -> BudgetPlan:
    fields: dict[str, Any] = {
        "fits": True,
        "total_budget": 1000,
        "fixed_cost": 400,
        "retrieval_budget": 240,
        "history_budget": 360,
        "pruned_retrieval_text": None,
        "pruned_history": [{"role": "user", "content": "x"}],
        "retrieval_used": 0,
        "history_used": 0,
        "facts_kept": 0,
        "facts_dropped": 0,
    }
    if not memory:
        return BudgetPlan(**fields)
    return _MemoryPlan(**fields, **memory)


@dataclass(frozen=True)
class _MemoryPlan(BudgetPlan):
    """A plan carrying T11's two memory fields, which the base `BudgetPlan` may lack yet."""

    memory_used: int = 0
    memory_fits: bool = True


def _stats(**overrides: Any) -> PromptStats:
    values: dict[str, Any] = {
        "prefix_tokens_est": 1800,
        "history_tokens_est": 640,
        "delta_tokens_est": 220,
        "prompt_tokens": 2700,
        "cached_tokens": 2400,
        "prefix_changed": False,
        "history_compacted": "none",
    }
    values.update(overrides)
    return PromptStats(**values)


class TestVersion:
    def test_the_trace_is_version_two_with_memory_and_prompt_null_by_default(self) -> None:
        trace = TurnTraceBuilder().build()

        assert TRACE_VERSION == 2
        assert trace["v"] == 2
        assert trace["memory"] is None
        assert trace["prompt"] is None
        assert trace_failed() == {"v": 2, "error": "trace_failed"}

    def test_auto_inject_records_the_memory_skip(self) -> None:
        builder = TurnTraceBuilder()
        builder.auto_inject_skipped("memory", limit=None)

        auto = builder.build()["auto_inject"]

        assert (auto["ran"], auto["skip_reason"], auto["limit"]) == (False, "memory", None)


class TestMemoryRan:
    def test_the_stage_renders_every_key_with_timings_in_ms(self) -> None:
        injected = _graph(1, disposition="injected", item=1)
        note = MemoryCandidate(
            source="vault",
            ref=vault_ref("notes/a.md", "Plan", "body"),
            alt_ref=None,
            rank=2,
            score=0.0161,
            item=None,
            disposition="dropped_budget",
            pool_rank=3,
            ce_rank=2,
            p_ce=0.4,
        )
        timings = FetchTimings(
            stage1_ms=4.5,
            stage2_ms=11.0,
            rerank_ms=22.25,
            queue_wait_ms=0.5,
            total_ms=38.0,
            prefetch_hit=True,
        )
        builder = TurnTraceBuilder()
        builder.memory_ran(_stage((injected, note), timings=timings, prefetch_reuse="stage1"))

        memory = builder.build()["memory"]

        assert set(memory) == _MEMORY_KEYS
        assert memory == {
            "ran": True,
            "skip_reason": None,
            "level": "full",
            "tier": "top",
            "block_version": 2,
            "budget_tokens": 480,
            "tokens": 96,
            "degraded_reason": None,
            "prefetch_reuse": "stage1",
            "reranked": 12,
            "suppressed": 1,
            "narrative_suppressed": 0,
            "timings_ms": {
                "stage1": 4.5,
                "stage2": 11.0,
                "rerank": 22.25,
                "queue_wait": 0.5,
                "critical_path": 38.0,
            },
            "need": None,
            "candidates": [
                {
                    "source": "graph",
                    "ref": injected.ref,
                    "alt_ref": injected.alt_ref,
                    "rank": 1,
                    "score": injected.score,
                    "item": 1,
                    "disposition": "injected",
                    "pool_rank": 1,
                    "ce_rank": None,
                    "p_ce": None,
                },
                {
                    "source": "vault",
                    "ref": note.ref,
                    "alt_ref": None,
                    "rank": 2,
                    "score": 0.0161,
                    "item": None,
                    "disposition": "dropped_budget",
                    "pool_rank": 3,
                    "ce_rank": 2,
                    "p_ce": 0.4,
                },
            ],
            "truncated": 0,
        }
        assert set(memory["timings_ms"]) == _TIMING_KEYS
        for candidate in memory["candidates"]:
            assert set(candidate) == _MEMORY_CANDIDATE_KEYS

    def test_the_need_decision_is_rendered_by_its_numbers_and_ids(self) -> None:
        need = NeedTrace(
            mode="shadow",
            band="band",
            p=0.5,
            theta_low=0.3,
            theta_high=0.7,
            band_k=4,
            need_ids=("need-7", "need-2"),
            no_need_ids=("chat-1",),
            context=False,
            context_p=0.25,
            degraded=None,
        )
        builder = TurnTraceBuilder()
        builder.memory_ran(_stage(need=need))

        assert builder.build()["memory"]["need"] == {
            "mode": "shadow",
            "band": "band",
            "p": 0.5,
            "theta_low": 0.3,
            "theta_high": 0.7,
            "band_k": 4,
            "need_ids": ["need-7", "need-2"],
            "no_need_ids": ["chat-1"],
            "context": False,
            "context_p": 0.25,
            "degraded": None,
        }

    def test_a_stage_the_fetcher_skipped_is_recorded_as_not_run(self) -> None:
        builder = TurnTraceBuilder()
        builder.memory_ran(_stage(ran=False, skip_reason="zero_budget"))

        memory = builder.build()["memory"]

        assert (memory["ran"], memory["skip_reason"], memory["candidates"]) == (
            False,
            "zero_budget",
            [],
        )

    def test_a_non_finite_score_is_written_as_null(self) -> None:
        candidate = MemoryCandidate(
            source="episode",
            ref="episode:0123456789abcdef0123",
            alt_ref=None,
            rank=1,
            score=math.inf,
            item=None,
            disposition="dropped_rank",
        )
        builder = TurnTraceBuilder()
        builder.memory_ran(_stage((candidate,)))

        trace = builder.build()

        assert trace["memory"]["candidates"][0]["score"] is None
        json.dumps(trace, allow_nan=False)

    def test_a_non_stage_is_refused(self) -> None:
        with pytest.raises(ValueError):
            TurnTraceBuilder().memory_ran(object())  # type: ignore[arg-type]


class TestMemoryCap:
    def test_sixty_candidates_keep_fifty_with_every_injected_one_first(self) -> None:
        injected_ranks = (3, 51, 55, 60)
        candidates = tuple(
            (
                _graph(rank, disposition="injected", item=injected_ranks.index(rank) + 1)
                if rank in injected_ranks
                else _graph(rank)
            )
            for rank in range(1, 61)
        )
        builder = TurnTraceBuilder()
        builder.memory_ran(_stage(candidates))

        trace = builder.build()
        kept = trace["memory"]["candidates"]

        assert MAX_CANDIDATES_PER_RETRIEVAL == 50
        assert len(kept) == 50
        assert [(c["rank"], c["disposition"]) for c in kept[:4]] == [
            (3, "injected"),
            (51, "injected"),
            (55, "injected"),
            (60, "injected"),
        ]
        rest = [r for r in range(1, 61) if r not in injected_ranks][:46]
        assert [c["rank"] for c in kept[4:]] == rest
        assert trace["memory"]["truncated"] == 10
        assert trace["truncated"] == 10

    def test_the_fetchers_own_overflow_is_counted_with_the_builders(self) -> None:
        candidates = tuple(_graph(rank) for rank in range(1, 51))
        builder = TurnTraceBuilder()
        builder.memory_ran(_stage(candidates, truncated=7))
        builder.tool_retrieved(
            "query_knowledge_graph",
            call=1,
            limit=60,
            candidates=[
                RetrievalCandidate(
                    source="graph",
                    ref=f"graph:{i:020x}",
                    rank=i + 1,
                    score=0.5,
                    selected=False,
                    empty=False,
                )
                for i in range(52)
            ],
        )

        trace = builder.build()

        assert len(trace["memory"]["candidates"]) == 50
        assert trace["memory"]["truncated"] == 7
        assert trace["truncated"] == 7 + 2


class TestMemorySkipped:
    @pytest.mark.parametrize("reason", ["capability_answered", "off", "zero_budget", "error"])
    def test_each_reason_renders_the_stage_shape(self, reason: str) -> None:
        builder = TurnTraceBuilder()
        builder.memory_skipped(reason, level="low", tier="interaction")  # type: ignore[arg-type]

        memory = builder.build()["memory"]

        assert set(memory) == _MEMORY_KEYS
        assert memory == {
            "ran": False,
            "skip_reason": reason,
            "level": "low",
            "tier": "interaction",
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

    def test_an_unknown_reason_is_refused(self) -> None:
        with pytest.raises(ValueError):
            TurnTraceBuilder().memory_skipped("bored", level="full", tier="top")  # type: ignore[arg-type]

    def test_an_unknown_level_or_tier_is_refused(self) -> None:
        with pytest.raises(ValueError):
            TurnTraceBuilder().memory_skipped("off", level="max", tier="top")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            TurnTraceBuilder().memory_skipped("off", level="full", tier="edge")  # type: ignore[arg-type]

    def test_the_later_record_wins(self) -> None:
        builder = TurnTraceBuilder()
        builder.memory_ran(_stage((_graph(1, disposition="injected", item=1),)))
        builder.memory_skipped("capability_answered", level="full", tier="top")

        memory = builder.build()["memory"]

        assert (memory["ran"], memory["skip_reason"], memory["candidates"]) == (
            False,
            "capability_answered",
            [],
        )


class TestPrompt:
    def test_the_prompt_key_copies_the_stats_and_the_uncached_estimate(self) -> None:
        builder = TurnTraceBuilder()
        builder.prompt_recorded(_stats(), expected_uncached_est=310)

        prompt = builder.build()["prompt"]

        assert set(prompt) == _PROMPT_KEYS
        assert prompt == {
            "prefix_tokens_est": 1800,
            "history_tokens_est": 640,
            "delta_tokens_est": 220,
            "prompt_tokens": 2700,
            "cached_tokens": 2400,
            "prefix_changed": False,
            "history_compacted": "none",
            "expected_uncached_est": 310,
        }

    def test_usage_not_reported_and_no_estimate_are_null(self) -> None:
        builder = TurnTraceBuilder()
        builder.prompt_recorded(
            _stats(prompt_tokens=None, cached_tokens=None, history_compacted="step"),
            expected_uncached_est=None,
        )

        prompt = builder.build()["prompt"]

        assert (prompt["prompt_tokens"], prompt["cached_tokens"]) == (None, None)
        assert prompt["history_compacted"] == "step"
        assert prompt["expected_uncached_est"] is None

    def test_a_negative_estimate_is_refused(self) -> None:
        with pytest.raises(ValueError):
            TurnTraceBuilder().prompt_recorded(_stats(), expected_uncached_est=-1)

    def test_the_later_record_wins(self) -> None:
        builder = TurnTraceBuilder()
        builder.prompt_recorded(_stats(prompt_tokens=None), expected_uncached_est=300)
        builder.prompt_recorded(_stats(prompt_tokens=2750), expected_uncached_est=300)

        assert builder.build()["prompt"]["prompt_tokens"] == 2750


class TestBudgetMemory:
    def test_the_budget_records_the_plans_memory_charge(self) -> None:
        builder = TurnTraceBuilder()
        builder.budget_planned(_plan(memory_used=212, memory_fits=False), history_raw=3)

        budget = builder.build()["budget"]

        assert (budget["memory_used"], budget["memory_fits"]) == (212, False)

    def test_a_plan_with_no_memory_part_records_none_used_and_fitting(self) -> None:
        builder = TurnTraceBuilder()
        builder.budget_planned(_plan(), history_raw=1)

        budget = builder.build()["budget"]

        assert (budget["memory_used"], budget["memory_fits"]) == (0, True)


class TestReaders:
    def test_both_versions_are_readable(self) -> None:
        assert READABLE_TRACE_VERSIONS == (1, 2)

    def test_a_version_one_trace_from_a_fixture_parses_into_the_v2_shape(self) -> None:
        raw = json.loads(_V1_TRACE_JSON)

        trace = read_trace(raw)

        assert trace["v"] == 1
        assert trace["auto_inject"] == raw["auto_inject"]
        assert trace["tools"] == raw["tools"]
        assert trace["budget"] == {**raw["budget"], "memory_used": 0, "memory_fits": True}
        assert trace["memory"] is None
        assert trace["prompt"] is None
        assert trace["truncated"] == 0
        assert raw == json.loads(_V1_TRACE_JSON)

    def test_a_version_two_trace_reads_back_as_written(self) -> None:
        builder = TurnTraceBuilder()
        builder.auto_inject_skipped("memory", limit=None)
        builder.budget_planned(_plan(memory_used=90, memory_fits=True), history_raw=2)
        builder.memory_ran(_stage((_graph(1, disposition="injected", item=1),)))
        builder.prompt_recorded(_stats(), expected_uncached_est=300)
        written = builder.build()

        assert read_trace(json.loads(json.dumps(written))) == written

    @pytest.mark.parametrize("version", [1, 2])
    def test_the_failure_marker_of_either_version_reads_as_failed(self, version: int) -> None:
        assert read_trace({"v": version, "error": "trace_failed"}) == {
            "v": version,
            "error": "trace_failed",
        }

    @pytest.mark.parametrize(
        "raw", [{"v": 3, "error": "trace_failed"}, {"v": True}, {"tools": []}, [1, 2]]
    )
    def test_an_unknown_version_or_shape_is_refused(self, raw: Any) -> None:
        with pytest.raises(ValueError):
            read_trace(raw)


# -- the canary: no text reaches the trace -----------------------------------------------------

_CANARY = "zqxcanaryvermilion"
_MODEL = "all-MiniLM-L6-v2"


def _canary_fact(n: int) -> FactRow:
    object_name = f"{_CANARY} harbor {n}"
    object_id = object_name.lower()
    return FactRow(
        row_key=f"rk-{n}",
        fact_key=fact_key("user", "WORKS_AT", object_id),
        subject_id="user",
        subject_name="User",
        subject_type="User",
        rel_type="WORKS_AT",
        object_id=object_id,
        object_name=object_name,
        object_type="Organization",
        valid_from=None,
        valid_to=None,
        recorded_at="2026-01-01T00:00:00+00:00",
        confidence=0.9,
        source_utterance_id=f"utt-{n}",
    )


class _CanaryNotes:
    async def gather(self, query_text: str, query_embedding: Any, *, profile_path: Any = None):
        return [
            Candidate(
                kind="note",
                item_id=f"projects/{_CANARY}.md#Plan",
                text=f"The {_CANARY} plan lists the harbor work.",
                when=None,
                source=NoteSource(
                    path=f"projects/{_CANARY}.md", heading=_CANARY, authored_by="user"
                ),
                ranks={"note_vector": 1, "note_fts": 1},
            )
        ]


@pytest.fixture
def fact_index(tmp_path: Path) -> Iterator[FactIndex]:
    db_path = tmp_path / "memory_index.db"
    writer = open_index(db_path, embedding_model_id=_MODEL)
    reader = open_reader(db_path, embedding_model_id=_MODEL)
    yield FactIndex(writer, FakeEmbedder(), tz=UTC, reader=reader)
    reader.close()
    writer.close()


@pytest.fixture
def executors() -> Iterator[FetcherExecutors]:
    pools = [ThreadPoolExecutor(2), ThreadPoolExecutor(1), ThreadPoolExecutor(1)]
    yield FetcherExecutors(index=pools[0], model=pools[1], gate=pools[2])
    for pool in pools:
        pool.shutdown(wait=True, cancel_futures=True)


class TestNoText:
    @pytest.mark.asyncio
    async def test_a_canary_in_every_item_and_the_query_reaches_no_byte_of_the_trace(
        self, fact_index: FactIndex, executors: FetcherExecutors
    ) -> None:
        fact_index.upsert([_canary_fact(n) for n in range(3)])
        config = MemoryConfig(
            rerank_top_n=20,
            select_k=8,
            block_tokens=300,
            deadline_ms=5000,
            list_max_items=10,
            facets=False,
        )
        fetcher = MemoryFetcher(
            index=fact_index,
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            reranker=FakeReranker(),  # type: ignore[arg-type]
            block_builder=MemoryBlockBuilder(
                counter=FakeTokenCounter(), config=config, placement="system_tail"
            ),
            config=config,
            executors=executors,
            need_gate=None,
            need_mode="on",
            need_context=True,
            clock=FakeClock(),  # type: ignore[arg-type]
            index_state=lambda: None,
            notes=_CanaryNotes(),  # type: ignore[arg-type]
        )
        query = f"where does the user work, the {_CANARY} harbor?"
        result = await fetcher.fetch(
            MemoryRequest(
                session_id="s1",
                conversation_id="c1",
                query_text=query,
                now=datetime(2026, 10, 22, 18, 0, tzinfo=UTC),
                recent_user_turns=(query,),
                turn_index=1,
                serving=ServingProfile("full", "top"),
            )
        )
        # The premise: the fetch served items, and the canary is in each item's text.
        assert result.items
        assert all(_CANARY in item.text for item in result.items)
        assert result.block_text is not None and _CANARY in result.block_text

        builder = TurnTraceBuilder()
        builder.auto_inject_skipped("memory", limit=None)
        builder.budget_planned(_plan(memory_used=result.tokens, memory_fits=True), history_raw=1)
        builder.memory_ran(result.stage)
        builder.prompt_recorded(_stats(), expected_uncached_est=result.tokens)
        trace = builder.build()
        serialized = json.dumps(trace)

        assert trace["memory"]["candidates"]
        assert _CANARY not in serialized
        for i in range(len(_CANARY) - 5):
            assert _CANARY[i : i + 6] not in serialized, _CANARY[i : i + 6]
