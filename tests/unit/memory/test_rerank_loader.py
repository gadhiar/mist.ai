"""`RerankerLoader`: every order of request, release, load and close leaves the reranker as asked.

Each test drives the real `CrossEncoderReranker` over a fake model factory whose load blocks on a
semaphore, so the test decides when each load finishes, and so each interleaving the loader must
survive is reached step by step rather than by timing.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from backend.memory.rerank import CrossEncoderReranker
from backend.memory.rerank_loader import RERANK_LOAD_EXECUTOR, RerankerLoader

WAIT_S = 5.0


class FakeModel:
    """A loaded cross-encoder: one zero logit per pair."""

    def predict(
        self,
        sentences: list[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
        activation_fct: Callable[[object], object],
        convert_to_numpy: bool,
    ) -> list[float]:
        return [0.0] * len(sentences)


class BlockingFactory:
    """Loads a `FakeModel`, each load waiting for one permit when `block` is set.

    `started` gets a permit as each load begins, so a test can wait for a load to be in
    progress; `fail` makes the load raise OSError, which the reranker turns into
    MemoryRerankError.
    """

    def __init__(self, *, block: bool = True) -> None:
        self.block = block
        self.fail = False
        self.calls = 0
        self.started = threading.Semaphore(0)
        self.permits = threading.Semaphore(0)

    def __call__(self, model_name: str, *, device: str, local_files_only: bool) -> FakeModel:
        self.calls += 1
        self.started.release()
        if self.block:
            assert self.permits.acquire(timeout=WAIT_S), "the test never let the load finish"
        if self.fail:
            raise OSError("no weights")
        return FakeModel()

    def wait_started(self) -> None:
        assert self.started.acquire(timeout=WAIT_S), "no load started"

    def finish_one(self) -> None:
        self.permits.release()


class RecordingReranker(CrossEncoderReranker):
    """The real reranker, recording what each `reload` returned and able to pause before one."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.reloads: list[bool] = []
        self.pause: threading.Event | None = None
        self.paused = threading.Event()

    def reload(self) -> bool:
        if self.pause is not None:
            self.paused.set()
            assert self.pause.wait(WAIT_S)
            self.pause = None
        result = super().reload()
        self.reloads.append(result)
        return result


def model_dir(tmp_path: Path) -> Path:
    path = tmp_path / "ms-marco-MiniLM-L-6-v2"
    path.mkdir(exist_ok=True)
    return path


def unloaded_reranker(tmp_path: Path, factory: BlockingFactory) -> RecordingReranker:
    return RecordingReranker(
        str(model_dir(tmp_path)), device="cpu", cross_encoder_cls=factory, load=False
    )


def load_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(1, thread_name_prefix=RERANK_LOAD_EXECUTOR)


def drain(executor: ThreadPoolExecutor) -> None:
    """Wait until every job submitted so far has finished: the executor runs one at a time."""
    executor.submit(lambda: None).result(timeout=WAIT_S)


def is_loaded(reranker: CrossEncoderReranker) -> bool:
    return reranker.cost_per_pair_ms is not None


def threads_alive(executor: ThreadPoolExecutor) -> list[threading.Thread]:
    return [thread for thread in executor._threads if thread.is_alive()]


@pytest.fixture
def factory() -> BlockingFactory:
    return BlockingFactory()


def test_request_then_release_during_the_load_ends_released(tmp_path, factory):
    reranker = unloaded_reranker(tmp_path, factory)
    executor = load_executor()
    loader = RerankerLoader(reranker, executor, device="cpu")

    loader.request_load()
    factory.wait_started()
    loader.release()
    factory.finish_one()
    drain(executor)

    assert not is_loaded(reranker)
    assert reranker.reloads == [False]
    assert not loader.wanted
    loader.close()


def test_a_release_before_the_job_starts_means_the_job_never_loads(tmp_path, factory):
    reranker = unloaded_reranker(tmp_path, factory)
    executor = load_executor()
    loader = RerankerLoader(reranker, executor, device="cpu")
    hold = threading.Event()
    executor.submit(hold.wait, WAIT_S)

    loader.request_load()
    loader.release()
    hold.set()
    drain(executor)

    assert factory.calls == 0
    assert not is_loaded(reranker)
    loader.close()


def test_a_release_between_the_flag_check_and_the_generation_read_is_still_honoured(
    tmp_path, factory
):
    factory.block = False
    reranker = unloaded_reranker(tmp_path, factory)
    reranker.pause = threading.Event()
    executor = load_executor()
    loader = RerankerLoader(reranker, executor, device="cpu")

    loader.request_load()
    assert reranker.paused.wait(WAIT_S)
    loader.release()
    reranker.pause.set()
    drain(executor)

    # The load read the generation after the release, so it kept its model; the job then
    # found the flag cleared and released it.
    assert factory.calls == 1
    assert reranker.reloads == [True]
    assert not is_loaded(reranker)


def test_request_release_request_during_one_load_loads_again(tmp_path, factory):
    reranker = unloaded_reranker(tmp_path, factory)
    executor = load_executor()
    loader = RerankerLoader(reranker, executor, device="cpu")

    loader.request_load()
    factory.wait_started()
    loader.release()
    loader.request_load()
    factory.finish_one()
    factory.wait_started()
    factory.finish_one()
    drain(executor)

    assert reranker.reloads[:2] == [False, True]
    assert factory.calls == 2
    assert is_loaded(reranker)
    assert loader.wanted
    loader.close()


def test_two_requests_with_the_model_loaded_load_once(tmp_path, factory):
    factory.block = False
    reranker = unloaded_reranker(tmp_path, factory)
    executor = load_executor()
    loader = RerankerLoader(reranker, executor, device="cpu")

    loader.request_load()
    loader.request_load()
    drain(executor)

    assert factory.calls == 1
    assert reranker.reloads == [True, True]
    assert is_loaded(reranker)
    loader.close()


def test_a_failed_load_logs_one_error_and_the_next_request_loads(tmp_path, factory, caplog):
    factory.block = False
    factory.fail = True
    reranker = unloaded_reranker(tmp_path, factory)
    executor = load_executor()
    loader = RerankerLoader(reranker, executor, device="cuda")

    with caplog.at_level(logging.ERROR, logger="backend.memory.rerank_loader"):
        loader.request_load()
        drain(executor)
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]

    assert len(errors) == 1
    assert "on cuda" in errors[0].getMessage()
    assert "MIST_MEMORY_RERANK_DEVICE=cpu" in errors[0].getMessage()
    assert not is_loaded(reranker)

    factory.fail = False
    loader.request_load()
    drain(executor)

    assert is_loaded(reranker)
    loader.close()


def test_close_during_a_load_ends_released_with_no_thread_left(tmp_path, factory):
    reranker = unloaded_reranker(tmp_path, factory)
    executor = load_executor()
    loader = RerankerLoader(reranker, executor, device="cpu")
    loader.request_load()
    factory.wait_started()

    closing = threading.Thread(target=loader.close)
    closing.start()
    # `close` releases under the lock first, then waits on the executor for the load.
    factory.finish_one()
    closing.join(WAIT_S)

    assert not closing.is_alive()
    assert not is_loaded(reranker)
    assert threads_alive(executor) == []
    assert loader.closed

    loader.request_load()

    assert factory.calls == 1
    assert not loader.wanted


class BlockingReleaseReranker:
    """A reranker whose `release` blocks on an event, to hold the loader's lock mid-release."""

    def __init__(self) -> None:
        self.loaded = False
        self.in_release = threading.Event()
        self.let_release = threading.Event()

    def score(self, query, texts, budget_ms=None):  # pragma: no cover - never scored here
        return []

    def pairs_within(self, budget_ms: float) -> int:  # pragma: no cover
        return 0

    def release(self) -> None:
        self.in_release.set()
        assert self.let_release.wait(WAIT_S)
        self.loaded = False

    def reload(self) -> bool:
        self.loaded = True
        return True


def test_a_request_from_another_thread_waits_for_a_release_in_progress():
    reranker = BlockingReleaseReranker()
    executor = load_executor()
    loader = RerankerLoader(reranker, executor)  # type: ignore[arg-type]
    releasing = threading.Thread(target=loader.release)
    releasing.start()
    assert reranker.in_release.wait(WAIT_S)

    requesting = threading.Thread(target=loader.request_load)
    requesting.start()
    requesting.join(0.2)

    # The request waits for the lock the release holds.
    assert requesting.is_alive()
    assert not reranker.loaded

    reranker.let_release.set()
    releasing.join(WAIT_S)
    requesting.join(WAIT_S)
    drain(executor)

    assert reranker.loaded
    assert loader.wanted
    reranker.in_release.clear()
    reranker.let_release.set()
    loader.close()
