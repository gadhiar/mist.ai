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

from backend.errors import MemoryRerankError

from .rerank import Reranker

logger = logging.getLogger(__name__)

RERANK_LOAD_EXECUTOR = "memory-rerank-load"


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


__all__ = ["RERANK_LOAD_EXECUTOR", "RerankerLoader"]
