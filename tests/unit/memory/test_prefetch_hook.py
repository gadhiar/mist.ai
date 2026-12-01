"""`ConversationHandler.prefetch`: the turn controller's hint reaches the memory fetcher.

The controller calls `prefetch` synchronously on speech start, each partial transcript and each
endpoint candidate (`backend/realtime/turn.py`). The handler schedules `MemoryFetcher.prefetch`
on the running loop and returns at once, so a hint never delays the controller's mailbox and no
turn waits on it. The fetcher keeps one prefetch per session and serves a turn whose final words
match the prefetched ones from that work.
"""

from __future__ import annotations

import asyncio

import pytest

from backend.chat.stream_events import Complete
from backend.memory.fact_index import FactIndex
from backend.memory.fetcher import FetcherExecutors
from tests.unit.memory.test_fetcher import (  # noqa: F401 -- fixtures the tests request by name
    _QUERY,
    HookedIndex,
    _fact,
    _fetcher,
    _key,
    _request,
    _settle,
    db_path,
    executors,
    fact_index,
    index,
)
from tests.unit.memory.test_turn_integration import _FULL, FakeFetcher, _handler, _turn

pytestmark = pytest.mark.asyncio


class PrefetchingFetcher(FakeFetcher):
    """`FakeFetcher` with a `prefetch` that records each call as its coroutine runs.

    With `hold`, the coroutine then waits on `prefetch_release`, so a test can show that nothing
    waits on it.
    """

    def __init__(self, *, hold_prefetch: bool = False) -> None:
        super().__init__()
        self.hold_prefetch = hold_prefetch
        self.prefetches: list[tuple[str, str | None]] = []
        self.prefetch_release = asyncio.Event()
        self.prefetch_done = False

    async def prefetch(self, session_id: str, partial_text: str | None = None) -> None:
        self.prefetches.append((session_id, partial_text))
        if self.hold_prefetch:
            await self.prefetch_release.wait()
        self.prefetch_done = True


async def test_prefetch_returns_before_the_fetchers_coroutine_runs():
    fetcher = PrefetchingFetcher()
    handler, _, _ = _handler(fetcher=fetcher)  # type: ignore[arg-type]

    result = handler.prefetch("s1", "where does the user")

    assert result is None
    assert fetcher.prefetches == []
    await asyncio.sleep(0)
    assert fetcher.prefetches == [("s1", "where does the user")]


async def test_prefetch_passes_a_speech_start_with_no_words():
    fetcher = PrefetchingFetcher()
    handler, _, _ = _handler(fetcher=fetcher)  # type: ignore[arg-type]

    handler.prefetch("s1", None)
    await asyncio.sleep(0)

    assert fetcher.prefetches == [("s1", None)]


async def test_prefetch_with_no_fetcher_attached_schedules_nothing():
    handler, _, _ = _handler()
    before = asyncio.all_tasks()

    assert handler.prefetch("s1", "where does the user") is None

    assert asyncio.all_tasks() == before


async def test_prefetch_with_memory_disabled_schedules_nothing():
    """A disabled read path fetches nothing on the turn, so it prefetches nothing either."""
    fetcher = PrefetchingFetcher()
    handler, _, _ = _handler(fetcher=fetcher, memory_enabled=False)  # type: ignore[arg-type]
    before = asyncio.all_tasks()

    handler.prefetch("s1", "where does the user")

    assert asyncio.all_tasks() == before
    await asyncio.sleep(0)
    assert fetcher.prefetches == []


async def test_the_turn_never_awaits_a_running_prefetch():
    fetcher = PrefetchingFetcher(hold_prefetch=True)
    handler, _, _ = _handler(fetcher=fetcher)  # type: ignore[arg-type]
    handler.prefetch("s1", "where does the user")
    await asyncio.sleep(0)
    assert fetcher.prefetches == [("s1", "where does the user")]

    _, events = await asyncio.wait_for(_turn(handler), timeout=5)

    assert isinstance(events[-1], Complete)
    assert fetcher.prefetch_done is False
    fetcher.prefetch_release.set()
    await asyncio.sleep(0)
    assert fetcher.prefetch_done is True


async def test_with_the_real_fetcher_a_final_text_equal_to_the_prefetched_one_is_served_from_it(
    fact_index: FactIndex,  # noqa: F811 -- the fixture imported from test_fetcher
    index: HookedIndex,  # noqa: F811
    executors: FetcherExecutors,  # noqa: F811
) -> None:
    fact_index.upsert([_fact("Tidewater Survey")])
    fetcher = _fetcher(index, executors)
    handler, _, _ = _handler()
    handler.attach_memory_read_path(fetcher, lambda: _FULL)
    # The session's first fetch, whose context (anchors, budget, serving) a prefetch borrows.
    await fetcher.fetch(_request("hello there"))

    handler.prefetch("s1", _QUERY)
    await asyncio.sleep(0)
    await _settle()
    searches = len(index.calls)

    outcome = await fetcher.fetch_outcome(_request(_QUERY, turns=("hello there",)))

    assert outcome.result.stage.prefetch_reuse == "block"
    assert outcome.result.timings.prefetch_hit
    assert [item.item_id for item in outcome.result.items] == [_key("Tidewater Survey")]
    assert len(index.calls) == searches
