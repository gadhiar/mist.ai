"""The memory block in the context budget (plan v3 T11, read-path T40).

The ADR-043 memory block rides every turn as one `memory` delta part. The
planner charges it to the retrieval allowance instead of the whole-parts cost,
never prunes it, and reports whether it fit. `delta_allowance` exposes that
allowance before the fetch runs, so the fetcher packs the block to it; it and
`plan()` share one computation, which these tests pin at three windows.
"""

from __future__ import annotations

import pytest

from backend.chat.context_budget import (
    ApproximateTokenCounter,
    ContextBudgetPlanner,
    TurnDeltaPart,
)
from backend.knowledge.config import ContextBudgetConfig
from backend.knowledge.models import RetrievalResult

# The daily defaults (`backend/knowledge/config.py` ContextBudgetConfig and
# `LLMConfig.conversation_max_tokens`): window 8192, output reserve 512,
# safety margin 256, delta reserve 1000, retrieval ratio 0.4, 1024 output.
_DAILY_MAX_OUTPUT_TOKENS = 1024


def _planner(context_window: int) -> ContextBudgetPlanner:
    return ContextBudgetPlanner(config=ContextBudgetConfig(context_window=context_window))


def _history(count: int) -> list[dict]:
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"message {i} " + "x" * 80}
        for i in range(count)
    ]


def _tools(count: int) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": "Does one thing for the user. " * 6,
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "What to do."}},
                    "required": ["query"],
                },
            },
        }
        for i in range(count)
    ]


def _memory(text: str = "<memory>\nm1: The user lives in Leeds.\n</memory>") -> TurnDeltaPart:
    return TurnDeltaPart(kind="memory", text=text, prunable=False)


def _clock() -> TurnDeltaPart:
    return TurnDeltaPart(kind="clock", text="Today is Friday, 27 November 2026.", prunable=False)


def _register() -> TurnDeltaPart:
    return TurnDeltaPart(
        kind="register",
        text="This reply will be spoken aloud: keep it short and conversational.",
        prunable=False,
    )


def _retrieval() -> RetrievalResult:
    return RetrievalResult(
        query="q",
        user_id="User",
        facts=[],
        entities_found=0,
        total_facts=0,
        formatted_context="",
        retrieval_time_ms=0.0,
        vector_search_time_ms=0.0,
        graph_traversal_time_ms=0.0,
        config_used={},
    )


def _inputs(**overrides) -> dict:
    inputs = {
        "persona_text": "persona " * 200,
        "static_text": "static template " * 300,
        "history": _history(40),
        "tools": _tools(6),
        "max_output_tokens": _DAILY_MAX_OUTPUT_TOKENS,
        "extra_fixed_texts": ["conventions " * 60],
        "max_history": 20,
        "delta_parts": [_clock(), _register()],
    }
    inputs.update(overrides)
    return inputs


class TestDeltaAllowanceMatchesPlan:
    @pytest.mark.parametrize("window", [4096, 8192, 32768])
    def test_allowance_equals_plan_retrieval_budget(self, window):
        planner = _planner(window)
        inputs = _inputs()

        allowance = planner.delta_allowance(**inputs)
        plan = planner.plan(retrieval_result=None, **inputs)

        assert allowance == plan.retrieval_budget

    @pytest.mark.parametrize("window", [4096, 8192, 32768])
    def test_allowance_is_unchanged_by_the_memory_part_it_sizes(self, window):
        """The fetch runs before the block exists; adding it must not move the allowance."""
        planner = _planner(window)
        before = planner.delta_allowance(**_inputs())
        with_memory = _inputs(delta_parts=[_clock(), _memory("m" * 3000), _register()])

        assert planner.delta_allowance(**with_memory) == before
        assert planner.plan(retrieval_result=None, **with_memory).retrieval_budget == before

    def test_allowance_follows_the_whole_parts_and_the_ratio(self):
        planner = _planner(8192)
        bare = planner.delta_allowance(**_inputs(delta_parts=None))
        busy = planner.delta_allowance(
            **_inputs(delta_parts=[TurnDeltaPart("interruption", "i" * 720, prunable=False)])
        )
        assert busy < bare

    def test_allowance_is_zero_when_the_prefix_overflows(self):
        planner = _planner(4096)
        inputs = _inputs(static_text="s" * 20000)

        assert planner.delta_allowance(**inputs) == 0
        assert planner.plan(retrieval_result=None, **inputs).retrieval_budget == 0


class TestDailyFloor:
    def test_allowance_at_8192_with_daily_defaults_is_at_least_500(self):
        config = ContextBudgetConfig(context_window=8192)
        assert (
            config.output_reserve_tokens,
            config.safety_margin_tokens,
            config.turn_delta_max_tokens,
        ) == (512, 256, 1000)
        planner = ContextBudgetPlanner(config=config)

        allowance = planner.delta_allowance(**_inputs())

        assert allowance >= 500


class TestMemoryPartCharge:
    def test_memory_is_charged_to_the_retrieval_allowance(self):
        planner = _planner(8192)
        memory = _memory()
        plan = planner.plan(
            retrieval_result=None, **_inputs(delta_parts=[_clock(), memory, _register()])
        )

        assert plan.memory_used == ApproximateTokenCounter().count(memory.text)
        assert plan.memory_used > 0
        assert plan.memory_fits is True
        assert plan.retrieval_used == 0
        assert plan.pruned_retrieval_text is None

    def test_memory_is_left_out_of_the_whole_parts_cost(self):
        planner = _planner(8192)
        without = planner.plan(retrieval_result=None, **_inputs())
        with_memory = planner.plan(
            retrieval_result=None,
            **_inputs(delta_parts=[_clock(), _memory("m" * 1200), _register()]),
        )

        assert with_memory.retrieval_budget == without.retrieval_budget
        assert with_memory.history_budget == without.history_budget
        assert with_memory.pruned_history == without.pruned_history

    def test_block_packed_to_the_allowance_fits(self):
        """A block the fetcher packed to `delta_allowance` with the same counter fits exactly."""
        planner = _planner(8192)
        allowance = planner.delta_allowance(**_inputs())
        # ApproximateTokenCounter: ceil(chars / 3.6); this text counts to `allowance`.
        text = "m" * int(allowance * 3.6)
        assert planner.counter.count(text) == allowance

        plan = planner.plan(
            retrieval_result=None, **_inputs(delta_parts=[_clock(), _memory(text), _register()])
        )

        assert plan.memory_used == allowance
        assert plan.memory_fits is True

    def test_oversized_memory_is_reported_and_never_pruned(self):
        planner = _planner(8192)
        allowance = planner.delta_allowance(**_inputs())
        text = "m" * int((allowance + 50) * 3.6)
        memory = _memory(text)

        plan = planner.plan(
            retrieval_result=None, **_inputs(delta_parts=[_clock(), memory, _register()])
        )

        assert plan.memory_used == planner.counter.count(text)
        assert plan.memory_used > plan.retrieval_budget
        assert plan.memory_fits is False
        # Never pruned: nothing in the plan carries a shortened copy, and the
        # allowance is what the caller re-packs to.
        assert plan.retrieval_budget == allowance
        assert plan.pruned_retrieval_text is None

    def test_memory_on_an_overflowing_prefix_does_not_fit(self):
        planner = _planner(4096)
        plan = planner.plan(
            retrieval_result=None,
            **_inputs(static_text="s" * 20000, delta_parts=[_memory()]),
        )

        assert plan.fits is False
        assert plan.retrieval_budget == 0
        assert plan.memory_used > 0
        assert plan.memory_fits is False

    def test_empty_memory_block_uses_nothing(self):
        planner = _planner(8192)
        plan = planner.plan(retrieval_result=None, **_inputs(delta_parts=[_memory("")]))

        assert plan.memory_used == 0
        assert plan.memory_fits is True

    def test_no_memory_part_reports_zero_and_fits(self):
        plan = _planner(8192).plan(retrieval_result=None, **_inputs())

        assert plan.memory_used == 0
        assert plan.memory_fits is True


class TestMemoryPartRejected:
    def test_prunable_memory_part_raises(self):
        planner = _planner(8192)
        prunable = TurnDeltaPart(kind="memory", text="m", prunable=True)
        with pytest.raises(ValueError, match="prunable"):
            planner.plan(retrieval_result=None, **_inputs(delta_parts=[prunable]))
        with pytest.raises(ValueError, match="prunable"):
            planner.delta_allowance(**_inputs(delta_parts=[prunable]))

    def test_two_memory_parts_raise(self):
        planner = _planner(8192)
        two = [_memory("a"), _memory("b")]
        with pytest.raises(ValueError, match="one memory part"):
            planner.plan(retrieval_result=None, **_inputs(delta_parts=two))
        with pytest.raises(ValueError, match="one memory part"):
            planner.delta_allowance(**_inputs(delta_parts=two))

    def test_memory_part_with_retrieval_result_raises(self):
        planner = _planner(8192)
        with pytest.raises(ValueError, match="retrieval_result"):
            planner.plan(retrieval_result=_retrieval(), **_inputs(delta_parts=[_memory()]))
