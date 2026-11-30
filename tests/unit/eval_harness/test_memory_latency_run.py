"""The latency run: the memory fetch timed alone over copies of the stores (H10).

The stores are real files on tmp: an event store with two logged sessions, a sidecar holding
the later session's note at the path the handler would give it, and an empty memory index.
Most tests build the read path through a spy that serves a fake fetcher, so they see the
builder's arguments and every request; the window and fallback tests run the real
`build_memory_read_path` with a fake cross-encoder factory, so no model loads.
"""

from __future__ import annotations

import asyncio
import builtins
import functools
import hashlib
import json
import os
import shutil
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from backend import factories
from backend.chat.context_budget import ApproximateTokenCounter
from backend.chat.session_synthesizer import SessionSynthesis
from backend.event_store.models import ConversationTurnEvent
from backend.event_store.store import EventStore
from backend.knowledge.config import SidecarIndexConfig, VaultConfig
from backend.memory.config import MemoryConfig
from backend.memory.index_db import open_index
from backend.memory.models import FetchTimings, MemoryRequest, ServingProfile
from backend.memory.serving import SERVING_TIER
from backend.memory.sources import NOTE_WINDOW_POOL
from backend.vault.models import parse_frontmatter
from backend.vault.session_paths import session_note_path
from backend.vault.sidecar_index import VaultSidecarIndex
from backend.vault.writer import VaultWriter
from scripts.eval_harness import memory_latency_run as latency
from tests.fakes.memory_fakes import FakeEmbedder
from tests.mocks.config import build_test_config
from tests.unit.memory.test_rerank_loader import BlockingFactory

MODEL_ID = "test-model"
QUERY_CANARY = "CANARY-QUERY-7Q2W"
ITEM_CANARY = "CANARY-ITEM-9K4M"
FIRST_SESSION = "chat-earlier"
LAST_SESSION = "chat-garden"
LAST_TURN = datetime(2026, 11, 26, 21, 40, tzinfo=UTC)


# ---------------------------------------------------------------------------
# The stores
# ---------------------------------------------------------------------------


def _vault_config(root: Path) -> VaultConfig:
    return VaultConfig(enabled=True, root=str(root), default_user_id="user", git_auto_init=False)


def _sidecar_config(path: Path) -> SidecarIndexConfig:
    return SidecarIndexConfig(enabled=True, db_path=str(path), embedding_dimension=384)


async def _write_note(writer: VaultWriter, path: str) -> str:
    await writer.start()
    try:
        return await writer.write_session_note(
            path,
            SessionSynthesis(
                title="Garden planning",
                body=(
                    "### What Was Accomplished\n- Chose raised beds\n\n"
                    "### Context for Next Session\nOrder the soil before the weekend.\n"
                ),
            ),
        )
    finally:
        await writer.stop()


@dataclass
class Stores:
    index: Path
    sidecar: Path
    event_store: Path
    queries: Path

    def digests(self) -> dict[str, str]:
        return {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in (
                ("index", self.index),
                ("sidecar", self.sidecar),
                ("event_store", self.event_store),
            )
        }


@pytest.fixture
def stores(tmp_path: Path) -> Stores:
    """Two logged sessions, the later one's note in the sidecar, an empty index."""
    source = tmp_path / "live"
    source.mkdir()
    events = EventStore(db_path=str(source / "event_store.db"))
    events.initialize()
    turns = {
        FIRST_SESSION: [(datetime(2026, 11, 20, 9, 0, tzinfo=UTC), "How do herons fish")],
        LAST_SESSION: [
            (datetime(2026, 11, 26, 21, 0, tzinfo=UTC), "Let us plan the garden beds"),
            (LAST_TURN, "and the compost bin"),
        ],
    }
    for session_id, rows in turns.items():
        events.start_session(session_id, input_modality="voice", origin="real")
        for index, (stamp, words) in enumerate(rows):
            events.append_turn(
                ConversationTurnEvent(
                    session_id=session_id,
                    turn_index=index,
                    timestamp=stamp,
                    user_utterance=words,
                    system_response="ok",
                )
            )
    events.close()

    writer = VaultWriter(_vault_config(source / "vault"))
    first_words = turns[LAST_SESSION][0][1]
    path = session_note_path(writer, LAST_SESSION, first_words, "2026-11-26")
    written = asyncio.run(_write_note(writer, path))
    frontmatter, body = parse_frontmatter(Path(written).read_text(encoding="utf-8"))
    sidecar = VaultSidecarIndex(_sidecar_config(source / "vault_sidecar.db"), FakeEmbedder())
    sidecar.initialize()
    sidecar.upsert_file(written, body, int(Path(written).stat().st_mtime), frontmatter)
    sidecar.close()

    open_index(source / "memory_index.db", embedding_model_id=MODEL_ID).close()

    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        "".join(
            json.dumps({"query": text}) + "\n"
            for text in (
                f"what did we plan for the garden today {QUERY_CANARY}",
                "what do herons eat",
            )
        ),
        "utf-8",
    )
    return Stores(
        index=source / "memory_index.db",
        sidecar=source / "vault_sidecar.db",
        event_store=source / "event_store.db",
        queries=queries,
    )


def _config(tmp_path: Path):
    config = build_test_config(embedding_model=MODEL_ID)
    model_dir = tmp_path / "reranker"
    model_dir.mkdir(exist_ok=True)
    config.memory = replace(MemoryConfig(), rerank_model=str(model_dir))
    config.sidecar_index = _sidecar_config(tmp_path / "unused.db")
    return config


def _argv(stores: Stores, out: Path, **flags: str) -> list[str]:
    values = {
        "--memory-index": str(stores.index),
        "--sidecar": str(stores.sidecar),
        "--event-store": str(stores.event_store),
        "--queries": str(stores.queries),
        "--deadline-ms": "50",
        "--rerank-device": "cuda",
        "--warmup": "1",
        "--repeat": "3",
        "--out": str(out),
    }
    values.update(flags)
    return [token for pair in values.items() for token in pair]


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


@dataclass
class FakeFetcher:
    requests: list[MemoryRequest] = field(default_factory=list)

    async def fetch_outcome(self, request: MemoryRequest) -> Any:
        self.requests.append(request)
        n = len(self.requests)
        degraded = "deadline" if n % 2 == 0 else None
        timings = FetchTimings(
            stage1_ms=float(n),
            stage2_ms=2.0 * n,
            rerank_ms=1.0,
            queue_wait_ms=0.5,
            total_ms=3.0 * n,
        )
        result = SimpleNamespace(
            items=(SimpleNamespace(text=ITEM_CANARY),),
            block_text=f"<memory>{ITEM_CANARY}</memory>",
            degraded_reason=degraded,
            reranked=n,
            timings=timings,
            stage=SimpleNamespace(timings=timings),
        )
        window = SimpleNamespace(candidate=SimpleNamespace(ranks={NOTE_WINDOW_POOL: 1}))
        other = SimpleNamespace(candidate=SimpleNamespace(ranks={"fact_fts": 1}))
        return SimpleNamespace(result=result, fused=(window, other) if n % 2 else (other,))


class FakeReranker:
    def __init__(self, device: str) -> None:
        self._device = device


class SpyBuilder:
    """Records the builder's arguments and serves a fake fetcher."""

    def __init__(self, device: str = "cuda") -> None:
        self.calls: list[dict[str, Any]] = []
        self.fetcher = FakeFetcher()
        self.device = device
        self.closed = 0

    def __call__(self, config, **kwargs):
        self.calls.append({"config": config, **kwargs})
        spy = self

        class ReadPath:
            fetcher = spy.fetcher
            reranker = FakeReranker(spy.device)

            async def aclose(self) -> None:
                spy.closed += 1

        return ReadPath()


def _run(tmp_path: Path, stores: Stores, builder: Any, **flags: str) -> tuple[int, dict, str]:
    out = tmp_path / "latency.json"
    code = latency.main(
        _argv(stores, out, **flags),
        config_factory=lambda: _config(tmp_path),
        embedder_factory=FakeEmbedder,
        builder=builder,
    )
    text = out.read_text("utf-8") if out.exists() else ""
    return code, (json.loads(text) if text else {}), text


# ---------------------------------------------------------------------------
# The copies and the builder
# ---------------------------------------------------------------------------


class TestCopiesAndBuilder:
    def test_only_copies_of_the_three_stores_are_opened(
        self, tmp_path, stores, monkeypatch
    ) -> None:
        before = stores.digests()
        builder = SpyBuilder()
        originals = (stores.index, stores.sidecar, stores.event_store)
        names = {str(p.resolve()) for p in originals} | {p.resolve().as_uri() for p in originals}
        connected: list[str] = []
        opened: list[str] = []
        copied: list[Path] = []
        copying = False
        real_connect, real_open, real_copyfile = sqlite3.connect, builtins.open, shutil.copyfile

        def connect(database, *args, **kwargs):
            connected.append(str(database))
            return real_connect(database, *args, **kwargs)

        def open_(file, *args, **kwargs):
            if not copying and isinstance(file, str | os.PathLike):
                opened.append(str(Path(file).resolve()))
            return real_open(file, *args, **kwargs)

        def copyfile(source, dest, *args, **kwargs):
            nonlocal copying
            copied.append(Path(source).resolve())
            copying = True
            try:
                return real_copyfile(source, dest, *args, **kwargs)
            finally:
                copying = False

        monkeypatch.setattr(sqlite3, "connect", connect)
        monkeypatch.setattr(builtins, "open", open_)
        monkeypatch.setattr(shutil, "copyfile", copyfile)

        code, _, _ = _run(tmp_path, stores, builder)

        assert code == 0
        # The byte copy is the one read of an original; no store is opened on one, in any mode.
        assert set(copied) == {p.resolve() for p in originals}
        assert connected
        assert [d for d in connected if any(name in d for name in names)] == []
        assert [f for f in opened if f in names] == []
        call = builder.calls[0]
        opened = {
            "index": Path(call["config"].memory.index_path),
            "sidecar": Path(call["vault_sidecar"].config.db_path),
            "event_store": Path(call["event_store"].db_path),
        }
        originals = {
            "index": stores.index,
            "sidecar": stores.sidecar,
            "event_store": stores.event_store,
        }
        for name, path in opened.items():
            assert path != originals[name]
            assert path.name == originals[name].name
            assert path.parent != originals[name].parent
            # The temporary directory is gone once the run ends.
            assert not path.exists()
        assert stores.digests() == before

    def test_each_builder_argument_is_the_plans(self, tmp_path, stores) -> None:
        builder = SpyBuilder()

        _run(tmp_path, stores, builder)

        call = builder.calls[0]
        assert call["graph_executor"] is None
        assert isinstance(call["event_store"], EventStore)
        assert isinstance(call["vault_sidecar"], VaultSidecarIndex)
        assert isinstance(call["embedding_generator"], FakeEmbedder)
        assert isinstance(call["counter"], ApproximateTokenCounter)
        assert call["placement"] == call["config"].context_budget.delta_placement
        note_path_for = call["note_path_for"]
        assert isinstance(note_path_for, functools.partial)
        assert note_path_for.func is session_note_path
        (writer,) = note_path_for.args
        assert isinstance(writer, VaultWriter)
        # The writer's vault lies in the run's temporary directory, beside the copies.
        scratch = Path(call["config"].memory.index_path).parent.parent
        assert Path(writer.config.root).parent == scratch
        assert call["session_origin"] == "eval"
        assert call["profile_path"] is None
        assert call["refresh_periodic"] is False
        assert call["load_reranker"] is True
        assert call["config"].memory.deadline_ms == 50
        assert call["config"].memory.rerank_device == "cuda"
        assert builder.closed == 1

    def test_every_request_is_a_cold_full_power_fetch_at_the_copys_latest_turn(
        self, tmp_path, stores
    ) -> None:
        builder = SpyBuilder()

        _run(tmp_path, stores, builder)

        requests = builder.fetcher.requests
        assert len(requests) == 1 + 2 * 3  # warm-up, then queries x repeat
        full = ServingProfile("full", SERVING_TIER)
        assert {r.now for r in requests} == {LAST_TURN}
        assert {r.serving for r in requests} == {full}
        assert {r.budget_tokens for r in requests} == {MemoryConfig().block_tokens_for(full)}
        assert len({r.session_id for r in requests}) == len(requests)
        assert {(r.turn_index, r.recent_user_turns) for r in requests} == {(0, ())}

    def test_an_event_store_with_no_turns_is_refused(self, tmp_path, stores) -> None:
        empty = EventStore(db_path=str(tmp_path / "empty.db"))
        empty.initialize()
        empty.close()

        code, _, _ = _run(
            tmp_path, stores, SpyBuilder(), **{"--event-store": str(tmp_path / "empty.db")}
        )

        assert code == 2

    def test_a_missing_store_is_refused(self, tmp_path, stores) -> None:
        code, _, _ = _run(tmp_path, stores, SpyBuilder(), **{"--sidecar": str(tmp_path / "no.db")})

        assert code == 2

    @pytest.mark.parametrize(
        "torn", ["memory_index.db", "vault_sidecar.db", "event_store.db"], ids=lambda n: n[:-3]
    )
    def test_a_copy_that_fails_quick_check_refuses_the_run(
        self, tmp_path, stores, monkeypatch, capsys, torn: str
    ) -> None:
        """A copy torn by a write mid-copy: every page after the first overwritten."""
        real_copyfile = shutil.copyfile

        def copyfile(source, dest, *args, **kwargs):
            result = real_copyfile(source, dest, *args, **kwargs)
            dest = Path(dest)
            if dest.name == torn:
                data = dest.read_bytes()
                assert len(data) > 4096, "the store must have a page to tear"
                dest.write_bytes(data[:4096] + b"\xff" * (len(data) - 4096))
            return result

        monkeypatch.setattr(shutil, "copyfile", copyfile)
        builder = SpyBuilder()

        code, report, _ = _run(tmp_path, stores, builder)

        assert code == 2
        assert report == {}
        assert builder.calls == []
        err = capsys.readouterr().err
        assert "LatencyRunError" in err
        assert "quick_check" in err


# ---------------------------------------------------------------------------
# The output
# ---------------------------------------------------------------------------


class TestOutput:
    def test_the_output_keys(self, tmp_path, stores) -> None:
        _, report, _ = _run(tmp_path, stores, SpyBuilder())

        assert set(report) == {
            "queries",
            "warmup",
            "repeat",
            "fetches",
            "deadline_ms",
            "budget_tokens",
            "rerank",
            "timings_ms",
            "degraded",
            "reranked_pairs",
            "window_hits",
        }
        assert report["queries"] == 2
        assert report["fetches"] == 6
        assert set(report["timings_ms"]) == {
            "stage1",
            "stage2",
            "rerank",
            "queue_wait",
            "critical_path",
        }
        for stats in report["timings_ms"].values():
            assert set(stats) == {"p50", "p95", "max"}
        # The warm-up fetch is the first; the timed ones are fetches 2 to 7.
        assert report["timings_ms"]["critical_path"]["max"] == 21.0
        assert report["degraded"] == {"share": 0.5, "by_reason": {"deadline": 0.5}}
        assert set(report["reranked_pairs"]) == {"p50", "p95", "max", "mean"}
        assert report["window_hits"] == {"total": 3, "fetches_with_hits": 3}

    def test_no_query_item_or_path_reaches_the_output(self, tmp_path, stores) -> None:
        _, _, text = _run(tmp_path, stores, SpyBuilder())

        assert text
        for secret in (
            QUERY_CANARY,
            ITEM_CANARY,
            "garden",
            str(tmp_path),
            stores.index.name,
            stores.sidecar.name,
            stores.event_store.name,
        ):
            assert secret not in text

    def test_a_reranker_on_the_asked_device_is_reported_as_such(self, tmp_path, stores) -> None:
        _, report, _ = _run(tmp_path, stores, SpyBuilder(device="cuda"))

        assert report["rerank"] == {
            "backend": "local",
            "requested_device": "cuda",
            "device": "cuda",
            "cpu_fallback": False,
        }


# ---------------------------------------------------------------------------
# The real read path
# ---------------------------------------------------------------------------


class CudaFailingFactory(BlockingFactory):
    """Loads on the CPU and fails on `cuda`, as a box whose GPU is taken."""

    def __call__(self, model_name: str, *, device: str, local_files_only: bool):
        if device == "cuda":
            raise OSError("CUDA out of memory")
        return super().__call__(model_name, device=device, local_files_only=local_files_only)


def _real_builder(factory: BlockingFactory):
    return functools.partial(factories.build_memory_read_path, cross_encoder_cls=factory)


class TestRealReadPath:
    def test_a_dated_query_over_one_session_and_its_note_hits_the_window(
        self, tmp_path, stores
    ) -> None:
        code, report, _ = _run(
            tmp_path,
            stores,
            _real_builder(BlockingFactory(block=False)),
            **{"--deadline-ms": "5000"},
        )

        assert code == 0
        assert report["window_hits"]["total"] > 0
        assert report["window_hits"]["fetches_with_hits"] == 3

    def test_a_reranker_that_fell_back_to_the_cpu_is_reported(self, tmp_path, stores) -> None:
        code, report, _ = _run(
            tmp_path,
            stores,
            _real_builder(CudaFailingFactory(block=False)),
            **{"--deadline-ms": "5000"},
        )

        assert code == 0
        assert report["rerank"] == {
            "backend": "local",
            "requested_device": "cuda",
            "device": "cpu",
            "cpu_fallback": True,
        }
