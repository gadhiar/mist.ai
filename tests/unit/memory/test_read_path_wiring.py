"""`build_memory_read_path`: what the builder builds, in which order, and how the read path closes.

The builder runs over the real memory library with fakes for what it is given (the embedder, the
event store, the sidecar, the graph executor) and a fake model factory for a local reranker, so
no model loads and no graph or network is reached.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import backend.memory.block as block_module
import backend.memory.corrections as corrections_module
import backend.memory.fact_index as fact_index_module
import backend.memory.fact_source as fact_source_module
import backend.memory.fetcher as fetcher_module
import backend.memory.index_db as index_db_module
import backend.memory.rerank_loader as rerank_loader_module
import backend.memory.runtime as runtime_module
import backend.memory.sources as sources_module
from backend.errors import MemoryConfigError, MemoryIndexError
from backend.factories import MemoryReadPath, build_memory_read_path
from backend.knowledge.config import KnowledgeConfig
from backend.memory.config import MemoryConfig
from backend.memory.corrections import LoggedSuppression
from backend.memory.need_gate import DEFAULT_MODEL_PATH, SHADOW_ONLY, NeedGate, load_models
from backend.memory.rerank import CrossEncoderReranker, NullReranker
from backend.memory.rerank_loader import RERANK_LOAD_EXECUTOR, RerankerLoader
from backend.memory.rerank_remote import HttpReranker
from backend.memory.sources import SessionWindow, VaultCandidates
from tests.fakes.memory_fakes import FakeEmbedder, FakeTokenCounter
from tests.mocks.config import build_test_config
from tests.unit.memory.test_rerank_loader import BlockingFactory

ORIGIN = "probe"


def note_path_for(session_id: str, first_utterance: str, first_day: str) -> str | None:
    return None


def knowledge(tmp_path: Path, **memory: object) -> KnowledgeConfig:
    settings: dict[str, object] = {"index_path": ":memory:", "rerank_backend": "off"}
    settings.update(memory)
    # The production embedder's name, so a `shared` need gate finds its revision in the lock.
    config = build_test_config(
        embedding_model="all-MiniLM-L6-v2", vault_root=str(tmp_path / "vault")
    )
    config.memory = replace(MemoryConfig(), **settings)  # type: ignore[arg-type]
    return config


def model_dir(tmp_path: Path) -> str:
    path = tmp_path / "reranker"
    path.mkdir(exist_ok=True)
    return str(path)


def build(
    config: KnowledgeConfig,
    *,
    graph_executor: object | None = None,
    embedder: FakeEmbedder | None = None,
    event_store: object | None = None,
    sidecar: object | None = None,
    load_reranker: bool = False,
    refresh_periodic: bool = False,
    factory: BlockingFactory | None = None,
    models_root: Path | None = None,
    need_model_path: Path | None = None,
) -> MemoryReadPath:
    return build_memory_read_path(
        config,
        graph_executor=graph_executor,  # type: ignore[arg-type]
        embedding_generator=embedder or FakeEmbedder(),
        event_store=event_store or SimpleNamespace(),  # type: ignore[arg-type]
        vault_sidecar=sidecar,  # type: ignore[arg-type]
        counter=FakeTokenCounter(),
        placement="user_prefix",
        profile_path="/vault/users/user.md",
        note_path_for=note_path_for,
        session_origin=ORIGIN,
        refresh_periodic=refresh_periodic,
        load_reranker=load_reranker,
        cross_encoder_cls=factory or BlockingFactory(block=False),
        models_root=models_root,
        need_model_path=need_model_path,
    )


def close(read_path: MemoryReadPath) -> None:
    asyncio.run(read_path.aclose())


def live_threads(executor: ThreadPoolExecutor) -> list[threading.Thread]:
    return [thread for thread in executor._threads if thread.is_alive()]


# -- The build ---------------------------------------------------------------------------------


def test_builds_every_part_in_the_order_the_constructors_need(tmp_path, monkeypatch):
    order: list[str] = []

    def record(module: object, name: str) -> None:
        original = getattr(module, name)

        def wrapper(*args: object, **kwargs: object) -> object:
            order.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    record(runtime_module, "memory_index_path")
    record(runtime_module, "build_memory_executors")
    record(index_db_module, "open_index")
    record(index_db_module, "open_reader")
    record(fact_index_module, "FactIndex")
    record(fact_source_module, "GraphFactSource")
    record(fact_source_module, "FactIndexRefresher")
    original_open = runtime_module.IndexStateProbe.open

    def probe_open(*args: object, **kwargs: object) -> object:
        order.append("IndexStateProbe.open")
        return original_open(*args, **kwargs)

    monkeypatch.setattr(runtime_module.IndexStateProbe, "open", staticmethod(probe_open))
    record(rerank_loader_module, "build_reranker")
    record(rerank_loader_module, "RerankerLoader")
    record(sources_module, "VaultCandidates")
    record(sources_module, "SessionWindow")
    record(corrections_module, "LoggedSuppression")
    record(block_module, "MemoryBlockBuilder")
    record(fetcher_module, "MemoryFetcher")
    record(runtime_module, "MemoryRuntime")
    config = knowledge(tmp_path, index_path=str(tmp_path / "memory_index.db"))

    read_path = build(config, graph_executor=SimpleNamespace(), sidecar=SimpleNamespace())

    assert order == [
        "memory_index_path",
        "build_memory_executors",
        "open_index",
        "open_reader",
        "FactIndex",
        "GraphFactSource",
        "FactIndexRefresher",
        "IndexStateProbe.open",
        "build_reranker",
        "RerankerLoader",
        "VaultCandidates",
        "SessionWindow",
        "LoggedSuppression",
        "MemoryBlockBuilder",
        "MemoryFetcher",
        "MemoryRuntime",
    ]
    close(read_path)


def test_every_fetcher_argument_is_built_and_nothing_starts(tmp_path, monkeypatch):
    received: dict[str, object] = {}
    real_fetcher = fetcher_module.MemoryFetcher

    def spy(**kwargs: object) -> object:
        received.update(kwargs)
        return real_fetcher(**kwargs)

    monkeypatch.setattr(fetcher_module, "MemoryFetcher", spy)
    embedder = FakeEmbedder()
    factory = BlockingFactory(block=False)
    config = knowledge(tmp_path, rerank_backend="local", rerank_model=model_dir(tmp_path))

    read_path = build(
        config,
        graph_executor=SimpleNamespace(),
        embedder=embedder,
        sidecar=SimpleNamespace(),
        factory=factory,
    )

    parameters = set(inspect.signature(real_fetcher).parameters)
    assert set(received) == parameters
    assert [name for name, value in received.items() if value is None] == ["need_gate"]
    assert received["embedder"] is embedder
    assert received["reranker"] is read_path.reranker
    # Nothing started: no refresher task, no load, no executor thread.
    assert read_path.runtime is not None
    assert read_path.runtime._started is False
    assert factory.calls == 0
    assert all(live_threads(executor) == [] for executor in read_path.executors.values())
    assert live_threads(read_path.loader._executor) == []
    close(read_path)


def test_with_no_graph_executor_there_is_no_runtime(tmp_path):
    read_path = build(knowledge(tmp_path))

    assert read_path.runtime is None
    assert read_path.fetcher is not None
    close(read_path)


def test_an_index_that_cannot_open_raises_memory_index_error(tmp_path):
    # A directory where the index file should be.
    config = knowledge(tmp_path, index_path=str(tmp_path))

    with pytest.raises(MemoryIndexError):
        build(config)


# -- The reranker ------------------------------------------------------------------------------


def test_local_unloaded_is_built_on_its_device_with_no_load(tmp_path):
    factory = BlockingFactory(block=False)
    config = knowledge(
        tmp_path, rerank_backend="local", rerank_model=model_dir(tmp_path), rerank_device="cuda"
    )

    read_path = build(config, factory=factory)

    assert isinstance(read_path.reranker, CrossEncoderReranker)
    assert read_path.reranker._device == "cuda"
    assert read_path.reranker.cost_per_pair_ms is None
    assert factory.calls == 0
    close(read_path)


class CudaFailingFactory(BlockingFactory):
    """Fails every load on `cuda`, and on `cpu` too when `cpu_fails`."""

    def __init__(self, *, cpu_fails: bool = False) -> None:
        super().__init__(block=False)
        self.cpu_fails = cpu_fails
        self.devices: list[str] = []

    def __call__(self, model_name: str, *, device: str, local_files_only: bool):
        self.devices.append(device)
        if device == "cuda" or self.cpu_fails:
            raise OSError(f"cannot load on {device}")
        return super().__call__(model_name, device=device, local_files_only=local_files_only)


def test_loading_retries_a_cuda_failure_on_the_cpu_with_one_warning(tmp_path, caplog):
    factory = CudaFailingFactory()
    config = knowledge(
        tmp_path, rerank_backend="local", rerank_model=model_dir(tmp_path), rerank_device="cuda"
    )

    with caplog.at_level(logging.WARNING, logger="backend.memory.rerank_loader"):
        read_path = build(config, factory=factory, load_reranker=True)

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert factory.devices == ["cuda", "cpu"]
    assert isinstance(read_path.reranker, CrossEncoderReranker)
    assert read_path.reranker._device == "cpu"
    assert read_path.reranker.cost_per_pair_ms is not None
    close(read_path)


def test_loading_falls_back_to_null_with_one_error_when_the_cpu_fails_too(tmp_path, caplog):
    factory = CudaFailingFactory(cpu_fails=True)
    config = knowledge(
        tmp_path, rerank_backend="local", rerank_model=model_dir(tmp_path), rerank_device="cuda"
    )

    with caplog.at_level(logging.WARNING, logger="backend.memory.rerank_loader"):
        read_path = build(config, factory=factory, load_reranker=True)

    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert isinstance(read_path.reranker, NullReranker)
    close(read_path)


def test_unloaded_never_retries(tmp_path):
    factory = CudaFailingFactory()
    config = knowledge(
        tmp_path, rerank_backend="local", rerank_model=model_dir(tmp_path), rerank_device="cuda"
    )

    read_path = build(config, factory=factory, load_reranker=False)

    assert factory.devices == []
    assert read_path.reranker._device == "cuda"
    close(read_path)


def test_remote_builds_the_http_reranker(tmp_path):
    config = knowledge(tmp_path, rerank_backend="remote", rerank_url="http://127.0.0.1:9000")

    read_path = build(config)

    assert isinstance(read_path.reranker, HttpReranker)
    close(read_path)


def test_off_gives_the_null_reranker(tmp_path):
    read_path = build(knowledge(tmp_path, rerank_backend="off"))

    assert isinstance(read_path.reranker, NullReranker)
    close(read_path)


def test_the_loader_runs_on_one_memory_rerank_load_thread(tmp_path):
    read_path = build(knowledge(tmp_path))

    assert isinstance(read_path.loader, RerankerLoader)
    assert read_path.loader._reranker is read_path.reranker
    assert read_path.loader._executor._max_workers == 1
    assert read_path.loader._executor._thread_name_prefix == RERANK_LOAD_EXECUTOR
    close(read_path)


# -- Closing -----------------------------------------------------------------------------------


class RecordingLoader:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def close(self) -> None:
        self.calls.append("loader.close")


class RecordingRuntime:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    async def aclose(self) -> None:
        self.calls.append("runtime.aclose")


def test_aclose_closes_the_loader_then_the_runtime_once():
    calls: list[str] = []
    read_path = MemoryReadPath(
        fetcher=SimpleNamespace(),  # type: ignore[arg-type]
        runtime=RecordingRuntime(calls),  # type: ignore[arg-type]
        reranker=NullReranker(),
        loader=RecordingLoader(calls),  # type: ignore[arg-type]
        executors={},
        resources=(lambda: calls.append("resource"),),
    )

    asyncio.run(read_path.aclose())
    asyncio.run(read_path.aclose())

    assert calls == ["loader.close", "runtime.aclose", "resource"]


def test_aclose_without_a_runtime_leaves_no_thread(tmp_path):
    read_path = build(knowledge(tmp_path))
    for executor in read_path.executors.values():
        executor.submit(lambda: None).result(timeout=5)
    read_path.loader._executor.submit(lambda: None).result(timeout=5)

    close(read_path)

    assert all(live_threads(executor) == [] for executor in read_path.executors.values())
    assert live_threads(read_path.loader._executor) == []


# -- The refresher, the need gate, suppression -------------------------------------------------


@pytest.mark.parametrize("periodic", [True, False])
def test_refresh_periodic_sets_the_refreshers_mode(tmp_path, periodic):
    read_path = build(
        knowledge(tmp_path), graph_executor=SimpleNamespace(), refresh_periodic=periodic
    )

    assert read_path.runtime is not None
    assert read_path.runtime._refresher._periodic is periodic
    close(read_path)


def models_root(tmp_path: Path) -> Path:
    """A models root whose lock pins the fact embedder at the shipped gate model's revision."""
    record = load_models()[0]
    root = tmp_path / "models"
    root.mkdir(exist_ok=True)
    (root / "models.lock").write_text(
        "[[model]]\n"
        f'name = "{record.embedder_name}"\n'
        'repo = "sentence-transformers/all-MiniLM-L6-v2"\n'
        f'revision = "{record.embedder_revision}"\n'
        'license = "Apache-2.0"\n'
        f'target = "/opt/models/{record.embedder_name}"\n',
        encoding="utf-8",
    )
    return root


def acting_model(tmp_path: Path) -> Path:
    """The shipped gate model with a source that is not shadow-only; its key is unchanged."""
    data = json.loads(DEFAULT_MODEL_PATH.read_text(encoding="utf-8"))
    for record in data["records"]:
        record["source"] = "H99 2026-11-28: fit to act"
    path = tmp_path / "need_model.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_need_gate_off_builds_none_and_reads_nothing(tmp_path):
    read_path = build(
        knowledge(tmp_path, need_gate="off"),
        models_root=tmp_path / "missing",
        need_model_path=tmp_path / "missing.json",
    )

    assert read_path.fetcher._need_gate is None
    close(read_path)


def test_need_gate_shadow_builds_the_gate_on_the_shared_embedder(tmp_path):
    embedder = FakeEmbedder()

    read_path = build(
        knowledge(tmp_path, need_gate="shadow"),
        embedder=embedder,
        models_root=models_root(tmp_path),
    )

    gate = read_path.fetcher._need_gate
    assert isinstance(gate, NeedGate)
    assert gate.embedder is embedder
    assert read_path.fetcher._need_mode == "shadow"
    close(read_path)


def test_need_gate_on_with_a_shadow_only_model_refuses_to_build(tmp_path):
    with pytest.raises(MemoryConfigError, match=SHADOW_ONLY):
        build(knowledge(tmp_path, need_gate="on"), models_root=models_root(tmp_path))


def test_need_gate_on_with_a_model_fit_to_act_builds_it(tmp_path):
    read_path = build(
        knowledge(tmp_path, need_gate="on"),
        models_root=models_root(tmp_path),
        need_model_path=acting_model(tmp_path),
    )

    assert isinstance(read_path.fetcher._need_gate, NeedGate)
    assert read_path.fetcher._need_mode == "on"
    close(read_path)


def test_need_gate_without_the_embedder_in_the_lock_refuses(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    (root / "models.lock").write_text("", encoding="utf-8")

    with pytest.raises(MemoryConfigError, match="no revision"):
        build(knowledge(tmp_path, need_gate="shadow"), models_root=root)


def test_suppression_reads_real_and_the_process_origin_when_corrections_are_on(tmp_path):
    event_store = SimpleNamespace()

    read_path = build(knowledge(tmp_path, corrections_enabled=True), event_store=event_store)

    suppression = read_path.fetcher._suppression
    assert isinstance(suppression, LoggedSuppression)
    assert suppression._log is event_store
    assert suppression._origins == ("real", ORIGIN)
    close(read_path)


def test_no_suppression_when_corrections_are_off(tmp_path):
    read_path = build(knowledge(tmp_path, corrections_enabled=False))

    assert read_path.fetcher._suppression is None
    close(read_path)


def test_the_note_pool_and_window_need_a_sidecar(tmp_path):
    without = build(knowledge(tmp_path))
    with_sidecar = build(knowledge(tmp_path), sidecar=SimpleNamespace())

    assert without.fetcher._notes is None
    assert without.fetcher._session_window is None
    assert isinstance(with_sidecar.fetcher._notes, VaultCandidates)
    assert isinstance(with_sidecar.fetcher._session_window, SessionWindow)
    close(without)
    close(with_sidecar)
