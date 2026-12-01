"""Loads the memory reranker only while the GPU is wanted, on a thread of its own.

The server builds the cross-encoder unloaded and lends the GPU to games (`GpuYield`): a yield
releases the reranker and a resume loads it again. A load takes seconds, so it never runs on the
event loop, on a `GpuYield` callback or on the `memory-model` executor that serves turns; it runs
on the loader's own one-thread executor, `memory-rerank-load`. Turns fetched meanwhile keep the
fused pool order, marked `reranker_unavailable`.

`CrossEncoderReranker.reload` reads the reranker's generation only when it starts, and a release
that lands after that supersedes it (it returns False). A release can also land before a queued
load starts, or between the job's check and the load. The loader therefore keeps what the GPU
callbacks last asked for, a wanted flag, under its own lock, and a job decides under that lock,
after each load, whether to keep the model, drop it, or load again.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx

from backend.errors import MemoryRerankError

from .config import MemoryConfig
from .rerank import CrossEncoderFactory, CrossEncoderReranker, NullReranker, Reranker
from .rerank_remote import HttpReranker

logger = logging.getLogger(__name__)

RERANK_LOAD_EXECUTOR = "memory-rerank-load"


def build_reranker(
    memory: MemoryConfig,
    *,
    load: bool,
    cross_encoder_cls: CrossEncoderFactory | None = None,
    http_client: httpx.Client | None = None,
) -> Reranker:
    """The reranker `memory.rerank_backend` names.

    `local` builds `CrossEncoderReranker` on `rerank_device`, whose device is fixed at
    construction. With `load`, a load that fails on `cuda` is retried once on a CPU instance with
    one WARNING, and a failure on the CPU too gives `NullReranker` with one ERROR: an eval
    runner keeps going on the pool order. Without `load` it is built unloaded with no retry, for
    a `RerankerLoader` to load: a server whose GPU load fails tries the GPU again at the next
    resume rather than moving to the CPU for good. `remote` builds `HttpReranker`; `off` gives
    `NullReranker`.

    Args:
        memory: The memory settings.
        load: Load and calibrate a local model now.
        cross_encoder_cls: Loads a local cross-encoder; None is
            `sentence_transformers.CrossEncoder`.
        http_client: The remote reranker's client; required for `remote`, and closed by its
            owner.

    Raises:
        MemoryRerankError: A local reranker cannot be built unloaded (a missing model
            directory, a bad `tokenizer.json`), or the remote settings are refused.
        ValueError: `remote` without an `http_client`.
    """
    if memory.rerank_backend == "off":
        return NullReranker()
    if memory.rerank_backend == "remote":
        if http_client is None:
            raise ValueError("a remote reranker needs an http_client")
        return HttpReranker(
            http_client,
            base_url=memory.rerank_url or "",
            model=memory.rerank_remote_model,
            timeout_ms=memory.rerank_timeout_ms,
            score_kind=memory.rerank_remote_scores,
            max_pairs=memory.rerank_top_n,
        )
    if cross_encoder_cls is None:
        # Imported here: sentence-transformers loads torch, which only a local reranker needs.
        from sentence_transformers import CrossEncoder

        cross_encoder_cls = CrossEncoder  # type: ignore[assignment]
    if not load:
        return CrossEncoderReranker(
            memory.rerank_model,
            device=memory.rerank_device,
            cross_encoder_cls=cross_encoder_cls,
            load=False,
        )
    try:
        return CrossEncoderReranker(
            memory.rerank_model, device=memory.rerank_device, cross_encoder_cls=cross_encoder_cls
        )
    except MemoryRerankError as exc:
        failure = exc
    if memory.rerank_device == "cuda":
        logger.warning("Memory reranker did not load on cuda (%s); retrying on cpu", failure)
        try:
            return CrossEncoderReranker(
                memory.rerank_model, device="cpu", cross_encoder_cls=cross_encoder_cls
            )
        except MemoryRerankError as exc:
            failure = exc
    logger.error("Memory reranker did not load (%s); the fetch keeps the fused pool order", failure)
    return NullReranker()


class RerankerLoader:
    """Owns every load of one reranker, so a load follows the latest request or release.

    Each public method holds the loader's lock for its whole body, so no call lands between
    another's steps, whichever thread makes it. The lock is held only for quick calls:
    `request_load` submits a job, and the reranker's `release` waits at most for one forward
    pass. A job holds it only to decide, never during a load.

    Args:
        reranker: The reranker to load and release; built unloaded by the server.
        executor: A one-thread executor (`memory-rerank-load`) the loader owns; `close` shuts
            it down.
        device: The reranker's device, named in the ERROR a failed load logs; None when the
            placement has no device (remote or off).
    """

    def __init__(
        self, reranker: Reranker, executor: ThreadPoolExecutor, *, device: str | None = None
    ) -> None:
        self._reranker = reranker
        self._executor = executor
        self._device = device
        self._lock = threading.Lock()
        self._wanted = False
        self._closed = False

    @property
    def wanted(self) -> bool:
        """Whether the last call asked for the model: `request_load` since the last release."""
        return self._wanted

    @property
    def closed(self) -> bool:
        """Whether `close` has run."""
        return self._closed

    def request_load(self) -> None:
        """Ask for the model and submit a job to load it; returns at once.

        Always submits one job, even with the model loaded or a load running: jobs run one at a
        time, and one that finds the model loaded returns at once. Does nothing once closed.
        """
        with self._lock:
            if self._closed:
                return
            self._wanted = True
            self._executor.submit(self._job)

    def release(self) -> None:
        """Stop wanting the model and release it now; a load in progress is superseded."""
        with self._lock:
            self._wanted = False
            self._reranker.release()

    def close(self) -> None:
        """Release the model, refuse later requests, and stop the executor's thread.

        The executor is shut down without the lock, cancelling queued jobs and waiting for a
        running one, which then finds the flag cleared and releases what it loaded.
        """
        with self._lock:
            self._closed = True
            self._wanted = False
            self._reranker.release()
        self._executor.shutdown(wait=True, cancel_futures=True)

    def _job(self) -> None:
        """Load while wanted; keep, drop or load again by what the flag says after each load."""
        while True:
            with self._lock:
                if not self._wanted:
                    return
            try:
                loaded = self._reranker.reload()
            except MemoryRerankError as exc:
                logger.error(
                    "Memory reranker failed to load on %s (%s); turns keep the fused pool order "
                    "until the next resume tries again. If the GPU stays unavailable, set "
                    "MIST_MEMORY_RERANK_DEVICE=cpu",
                    self._device or "its placement",
                    exc,
                )
                return
            with self._lock:
                if not self._wanted:
                    # A release came in during the load, before or after it read the
                    # generation: drop whatever it loaded.
                    self._reranker.release()
                    return
                if loaded:
                    return
            # Superseded by a release, and wanted again since: load once more.


__all__ = ["RERANK_LOAD_EXECUTOR", "RerankerLoader", "build_reranker"]
