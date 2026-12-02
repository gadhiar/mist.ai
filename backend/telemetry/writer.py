"""The one writer of scorecard telemetry into `event_store.db`.

Capture runs on the turn path, so it must cost the turn nothing: `submit` puts a record on a
bounded queue and returns, never blocking and never raising. A full queue drops the record and
counts it. A consumer task takes records off the queue in batches, at most `batch` records and
at most `flush_s` after the batch's first record, and writes each batch in one short
`BEGIN IMMEDIATE` transaction.

The writes run on a single worker thread that owns this writer's own `sqlite3` connection, so
the connection is only ever used from that thread and the event loop never waits on the disk.
The shared event store connection is never used: it is driven from event-loop callers without a
lock of its own, the reason `status_intervals.py` keeps its own connection too. The connection
waits up to `busy_timeout_s` for the write lock. It opens the store read-write without creating
it, so a missing store is a failure rather than a new empty database, and it is reopened after
any failure other than a refused row.

A batch that cannot be written (store missing, locked past the timeout, tables absent) is lost:
it is logged once, as one warning, and its records are counted in `failed`, and the next batch
starts over. A row the schema refuses (a duplicate key, a NULL in a NOT NULL column, a value a
CHECK does not list, an update a trigger forbids) is counted in `rejected`, and the rest of its
batch is written. So is a row SQLite cannot bind (a lone surrogate in a string, an integer past
64 bits). Every batch's transaction ends, committed or rolled back, before the next one starts.

`write_now` serves the API writes (flags, sittings, ratings, attestations): it waits for the row
on the same worker thread, so it is ordered with the batches, and raises
`TelemetryUnavailableError` when the row was not stored, refused rows included.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from backend.errors import MistError

from .records import (
    AttestationRecord,
    BargeInRecord,
    FlagRecord,
    GraphSizeSample,
    HostEventRecord,
    ReplyClipDeleted,
    ReplyClipRecord,
    ReviewRatingRecord,
    ReviewSampleRecord,
    SessionClosed,
    SessionOpened,
    SittingRecord,
    TelemetryRecord,
    ToolOutcome,
    TurnRecord,
    UtteranceDropRecord,
    WakeRecord,
)

logger = logging.getLogger(__name__)

DEFAULT_QUEUE_MAX = 2048
DEFAULT_BATCH = 64
DEFAULT_FLUSH_S = 1.0
BUSY_TIMEOUT_S = 5.0

# The table each insert record lands in. The set-once updates are `_SET_ONCE_UPDATES`.
_INSERT_TABLES: dict[type, str] = {
    SessionOpened: "session_endpoints",
    TurnRecord: "turn_telemetry",
    ToolOutcome: "tool_outcomes",
    WakeRecord: "wake_events",
    BargeInRecord: "barge_in_events",
    UtteranceDropRecord: "utterance_drops",
    FlagRecord: "turn_flags",
    SittingRecord: "sitting_events",
    AttestationRecord: "bar_attestations",
    ReviewSampleRecord: "review_samples",
    ReviewRatingRecord: "review_ratings",
    HostEventRecord: "host_events",
    GraphSizeSample: "graph_size_samples",
    ReplyClipRecord: "reply_audio_clips",
}

# Fields whose column name is a Python keyword, so the field carries a trailing underscore.
_COLUMN_FOR_FIELD = {"class_": "class"}

# The records that set a set-once column: the UPDATE, the fields it binds in order, and the
# refusal when no row matches. A second update of the same row is refused by the table's
# trigger, so it is counted as a refused row like any other.
_SET_ONCE_UPDATES: dict[type, tuple[str, tuple[str, ...], str]] = {
    SessionClosed: (
        "UPDATE session_endpoints SET disconnected_at = ? WHERE session_id = ?",
        ("disconnected_at", "session_id"),
        "session_endpoints has no row for the closed session",
    ),
    ReplyClipDeleted: (
        "UPDATE reply_audio_clips SET deleted_at = ? WHERE turn_id = ?",
        ("deleted_at", "turn_id"),
        "reply_audio_clips has no row for the deleted clip",
    ),
}

# What a single row can fail with while the rest of its transaction stands: a constraint or
# trigger refusal, or a value SQLite cannot bind. `sqlite3` raises the last two outside its own
# hierarchy: a `str` holding a lone surrogate cannot be encoded as UTF-8, and an `int` past 64
# bits does not fit SQLite's INTEGER.
_ROW_ERRORS = (
    sqlite3.IntegrityError,
    sqlite3.InterfaceError,
    sqlite3.ProgrammingError,
    UnicodeEncodeError,
    OverflowError,
)

# Everything a write can fail with: a refused or unbindable row, or a failed transaction.
_WRITE_ERRORS = (sqlite3.Error, UnicodeEncodeError, OverflowError)

# Put on the queue by `stop`, after every accepted record, in the slot kept free for it.
_STOP = object()


class TelemetryUnavailableError(MistError):
    """A telemetry row was not stored: the store is missing or locked, or it refused the row."""


@dataclass(frozen=True, slots=True)
class TelemetryCounters:
    """The writer's counts since it was built, for the summary's `capture` block.

    `written` counts stored rows; `dropped` counts records `submit` turned away (queue full,
    writer stopped, not a telemetry record); `failed` counts records in batches that could not
    be written; `rejected` counts rows the schema refused; `queued` is the queue's length now.
    """

    queued: int
    written: int
    dropped: int
    failed: int
    rejected: int


@dataclass(frozen=True, slots=True)
class _BatchResult:
    written: int
    rejected: int
    first_refusal: str | None


def _insert_statement(record_type: type, table: str) -> tuple[str, tuple[str, ...]]:
    """The INSERT for one record type, built once at import from `_INSERT_TABLES`."""
    names = tuple(f.name for f in dataclasses.fields(record_type))
    columns = ", ".join(f'"{_COLUMN_FOR_FIELD.get(name, name)}"' for name in names)
    marks = ", ".join("?" for _ in names)
    # The table and column names are this module's constants; every value is bound.
    return f"INSERT INTO {table} ({columns}) VALUES ({marks})", names  # nosec B608


_INSERTS: dict[type, tuple[str, tuple[str, ...]]] = {
    record_type: _insert_statement(record_type, table)
    for record_type, table in _INSERT_TABLES.items()
}
_RECORD_TYPES = frozenset(_INSERTS) | frozenset(_SET_ONCE_UPDATES)


class TelemetryWriter:
    """Owns every telemetry write; see the module docstring for the contract.

    `submit` may be called from any thread once `start` has run; before that, and always for
    `write_now`, `start` and `stop`, the caller is on the event loop.
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        queue_max: int = DEFAULT_QUEUE_MAX,
        batch: int = DEFAULT_BATCH,
        flush_s: float = DEFAULT_FLUSH_S,
        busy_timeout_s: float = BUSY_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Build a stopped writer; nothing is opened until the first write.

        Args:
            db_path: The event store file. It must exist and carry the telemetry tables
                (the event store's `initialize` creates them); the writer creates neither.
            queue_max: Records `submit` holds before it drops.
            batch: Most records written in one transaction.
            flush_s: Longest a submitted record waits for its batch to fill.
            busy_timeout_s: Longest a write waits for another writer's lock.
            clock: Monotonic seconds, for the batch window.

        Raises:
            ValueError: A size or interval is not positive.
        """
        if queue_max < 1 or batch < 1 or flush_s <= 0 or busy_timeout_s < 0:
            raise ValueError(
                "queue_max and batch must be at least 1, flush_s positive and "
                "busy_timeout_s not negative"
            )
        self._uri = "file:" + quote(str(Path(db_path).resolve())) + "?mode=rw"
        self._queue_max = queue_max
        self._batch = batch
        self._flush_s = flush_s
        self._busy_timeout_s = busy_timeout_s
        self._clock = clock
        # One slot above `queue_max`, kept free by `submit` for the stop sentinel.
        self._queue: asyncio.Queue[object] = asyncio.Queue(maxsize=queue_max + 1)
        self._wakeup = asyncio.Event()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="telemetry-writer")
        self._conn: sqlite3.Connection | None = None  # the worker thread's only
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: int | None = None
        self._task: asyncio.Task[None] | None = None
        self._closing = False
        self._written = 0
        self._dropped = 0
        self._failed = 0
        self._rejected = 0

    # -- event loop side ---------------------------------------------------------------------

    async def start(self) -> None:
        """Start the consumer task. A second call, or a call after `stop`, does nothing."""
        if self._task is not None or self._closing:
            return
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()
        self._task = asyncio.create_task(self._consume(), name="telemetry-writer")

    async def stop(self) -> None:
        """Write every record already accepted, then close the connection and the thread.

        Records submitted from here on are dropped and counted. A second call does nothing.
        """
        if self._closing:
            return
        self._closing = True
        if self._task is not None:
            self._queue.put_nowait(_STOP)
            self._wakeup.set()
            await self._task
        else:
            while not self._queue.empty():
                batch: list[object] = []
                self._drain_into(batch)
                await self._flush(batch)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._close_connection)
        self._executor.shutdown(wait=True)

    def submit(self, record: TelemetryRecord) -> None:
        """Queue `record` for the next batch. Never blocks, never raises.

        A record that cannot be queued (queue full, writer stopping, not a telemetry record)
        is dropped and counted in `dropped`.
        """
        loop = self._loop
        if loop is not None and threading.get_ident() != self._loop_thread:
            try:
                loop.call_soon_threadsafe(self._enqueue, record)
            except RuntimeError:
                # The loop is closed: nothing will ever consume the record.
                self._dropped += 1
            return
        self._enqueue(record)

    async def write_now(self, record: TelemetryRecord) -> None:
        """Store `record` now, waiting for the row.

        Raises:
            TelemetryUnavailableError: The row was not stored: the writer is stopped, the store
                is missing or locked past the busy timeout, or the schema refused the row.
        """
        if type(record) not in _RECORD_TYPES:
            raise TelemetryUnavailableError(f"{type(record).__name__} is not a telemetry record")
        if self._closing:
            raise TelemetryUnavailableError("the telemetry writer is stopped")
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(self._executor, self._write_one, record)
        except _WRITE_ERRORS as exc:
            raise TelemetryUnavailableError(f"telemetry row not stored: {exc}") from exc
        except RuntimeError as exc:
            # The executor shut down between the check above and the call.
            raise TelemetryUnavailableError("the telemetry writer is stopped") from exc
        self._written += result.written

    def counters(self) -> TelemetryCounters:
        """The counts so far; see `TelemetryCounters`."""
        return TelemetryCounters(
            queued=self._queue.qsize(),
            written=self._written,
            dropped=self._dropped,
            failed=self._failed,
            rejected=self._rejected,
        )

    def _enqueue(self, record: object) -> None:
        if (
            self._closing
            or type(record) not in _RECORD_TYPES
            or self._queue.qsize() >= self._queue_max
        ):
            self._dropped += 1
            return
        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            self._dropped += 1
            return
        self._wakeup.set()

    async def _consume(self) -> None:
        stopping = False
        while not stopping:
            first = await self._queue.get()
            if first is _STOP:
                return
            batch: list[object] = [first]
            deadline = self._clock() + self._flush_s
            while len(batch) < self._batch:
                stopping = self._drain_into(batch)
                if stopping or len(batch) >= self._batch:
                    break
                remaining = deadline - self._clock()
                if remaining <= 0:
                    break
                self._wakeup.clear()
                if not self._queue.empty():
                    continue
                try:
                    async with asyncio.timeout(remaining):
                        await self._wakeup.wait()
                except TimeoutError:
                    break
            await self._flush(batch)

    def _drain_into(self, batch: list[object]) -> bool:
        """Move queued records into `batch` up to the batch size; True on the stop sentinel."""
        while len(batch) < self._batch and not self._queue.empty():
            item = self._queue.get_nowait()
            if item is _STOP:
                return True
            batch.append(item)
        return False

    async def _flush(self, batch: Sequence[object]) -> None:
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(self._executor, self._write_batch, batch)
        except _WRITE_ERRORS as exc:
            self._failed += len(batch)
            logger.warning("Telemetry: a batch of %d records was not written: %s", len(batch), exc)
            return
        self._written += result.written
        self._rejected += result.rejected
        if result.rejected:
            logger.warning(
                "Telemetry: the store refused %d of %d records in a batch, first: %s",
                result.rejected,
                len(batch),
                result.first_refusal,
            )

    # -- worker thread side ------------------------------------------------------------------

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(
                self._uri, uri=True, timeout=self._busy_timeout_s, isolation_level=None
            )
        return self._conn

    def _close_connection(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _write_one(self, record: object) -> _BatchResult:
        return self._write([record], strict=True)

    def _write_batch(self, batch: Sequence[object]) -> _BatchResult:
        return self._write(batch, strict=False)

    def _write(self, records: Sequence[object], *, strict: bool) -> _BatchResult:
        """Write `records` in one transaction; a refused row is skipped unless `strict`.

        However the call ends, the transaction ends with it, committed or rolled back, so no
        write lock outlives the batch and keeps other connections waiting.

        Raises:
            sqlite3.Error: The transaction failed and nothing was written; with `strict`, also
                a refused row.
            UnicodeEncodeError: With `strict`, a text value SQLite cannot bind.
            OverflowError: With `strict`, an integer SQLite cannot bind.
        """
        conn = self._connection()
        written = 0
        rejected = 0
        first_refusal: str | None = None
        keep_connection = True
        try:
            conn.execute("BEGIN IMMEDIATE")
            for record in records:
                try:
                    self._apply(conn, record)
                except _ROW_ERRORS as exc:
                    if strict:
                        raise
                    rejected += 1
                    if first_refusal is None:
                        first_refusal = f"{type(record).__name__}: {exc}"
                else:
                    written += 1
            conn.execute("COMMIT")
        except _ROW_ERRORS:
            # A refused row leaves the connection sound: `finally` rolls back and keeps it.
            raise
        except sqlite3.Error:
            keep_connection = False
            raise
        finally:
            if not keep_connection or conn.in_transaction:
                self._abandon(conn, keep_connection=keep_connection)
        return _BatchResult(written=written, rejected=rejected, first_refusal=first_refusal)

    def _apply(self, conn: sqlite3.Connection, record: object) -> None:
        update = _SET_ONCE_UPDATES.get(type(record))
        if update is not None:
            sql, names, missing = update
            cursor = conn.execute(sql, tuple(getattr(record, name) for name in names))
            if cursor.rowcount == 0:
                raise sqlite3.IntegrityError(missing)
            return
        sql, names = _INSERTS[type(record)]
        conn.execute(sql, tuple(getattr(record, name) for name in names))

    def _abandon(self, conn: sqlite3.Connection, *, keep_connection: bool) -> None:
        """Roll back an open transaction; drop the connection unless only a row was refused."""
        try:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        except sqlite3.Error:
            keep_connection = False
        if not keep_connection:
            self._close_connection()
