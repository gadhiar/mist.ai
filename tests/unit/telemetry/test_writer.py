"""The batched telemetry writer, the frozen records and the sink protocols (T1).

Every store is synthetic, built in `tmp_path` by `EventStore.initialize()`, and every record
holds made-up values.
"""

from __future__ import annotations

import asyncio
import dataclasses
import gc
import logging
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from backend.errors import MistError
from backend.event_store.store import EventStore
from backend.telemetry import records as rec
from backend.telemetry import writer as writer_module
from backend.telemetry.sink import (
    NullReplyAudioSink,
    NullTelemetrySink,
    ReplyAudioSink,
    TelemetrySink,
)
from backend.telemetry.writer import TelemetryCounters, TelemetryUnavailableError, TelemetryWriter

_T0 = "2026-12-01T09:00:00.000000+00:00"
_T1 = "2026-12-01T09:05:00.000000+00:00"


def _store(tmp_path: Path) -> Path:
    path = tmp_path / "event_store.db"
    EventStore(db_path=str(path)).initialize()
    return path


def _rows(path: Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(str(path))
    try:
        return [tuple(r) for r in conn.execute(sql, params)]
    finally:
        conn.close()


def _count(path: Path, table: str) -> int:
    return _rows(path, f"SELECT COUNT(*) FROM {table}")[0][0]


async def _until(condition: Callable[[], bool], *, within_s: float = 5.0) -> None:
    deadline = time.monotonic() + within_s
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


def _drop(n: int) -> rec.UtteranceDropRecord:
    return rec.UtteranceDropRecord(
        drop_id=f"d-{n}",
        at=_T0,
        session_id="s-1",
        endpoint="desktop",
        utterance_id=f"u-{n}",
        reason="too_short",
        gpu_state="normal",
        duration_ms=120,
    )


def _one_of_each() -> list[tuple[str, Any]]:
    """One record per insert table, with the table it lands in."""
    return [
        (
            "session_endpoints",
            rec.SessionOpened(
                session_id="s-1",
                endpoint="desktop",
                endpoint_kind="desktop",
                origin="real",
                connected_at=_T0,
            ),
        ),
        (
            "turn_telemetry",
            rec.TurnRecord(
                turn_id="t-1",
                event_id=None,
                session_id="s-1",
                endpoint="desktop",
                endpoint_kind="desktop",
                modality="voice",
                origin="real",
                started_at=_T0,
                ended_at=_T1,
                outcome="interrupted",
                merged_into=None,
                request_text="synthetic request",
                gpu_state="normal",
                power_level="full",
                tts_engine="chatterbox",
                stamps_json='{"first_played": 812}',
                metrics_json='{"ttfa_ms": 640}',
                segments_json='[{"i": 0, "text": "Hello", "samples": 9600, "sent_ms": 700, '
                '"play_ms": 812, "played": true}]',
                played_samples=9600,
                played_words=1,
                cut_reason="barge_in",
                capture_version=1,
            ),
        ),
        (
            "tool_outcomes",
            rec.ToolOutcome(
                turn_id="t-1",
                call_id="c-1",
                tool="set_timer",
                capability="timers",
                status="ok",
                started_ms=400,
                ended_ms=420,
                effect_unknown=False,
                args_summary="5 min",
                data_json='{"seconds": 300}',
            ),
        ),
        (
            "wake_events",
            rec.WakeRecord(
                wake_id="w-1",
                at=_T0,
                session_id="s-1",
                endpoint="room",
                spotter="server",
                keyword="hey_mist",
                score=0.91,
                reference_score=0.5,
                verifier_score=0.8,
                outcome="accepted",
                during_own_speech=True,
                wake_screen_ms=35,
                turn_id="t-1",
            ),
        ),
        (
            "barge_in_events",
            rec.BargeInRecord(
                barge_id="b-1",
                at=_T0,
                session_id="s-1",
                turn_id="t-1",
                source="vad",
                verdict="cut",
                reaction_ms=None,
                self_interruption=False,
                overlap_words=3,
            ),
        ),
        ("utterance_drops", _drop(1)),
        (
            "turn_flags",
            rec.FlagRecord(
                flag_id="f-1",
                at=_T0,
                turn_id="t-1",
                event_id=None,
                source="device",
                endpoint="room",
                reason="wrong_words",
                note="synthetic note",
                retracts=None,
            ),
        ),
        (
            "sitting_events",
            rec.SittingRecord(
                id="si-1",
                at=_T0,
                action="start",
                sitting_id="sit-1",
                label="morning",
                endpoint=None,
                max_minutes=240,
                source="cli",
            ),
        ),
        (
            "bar_attestations",
            rec.AttestationRecord(
                id="a-1",
                at=_T0,
                line="B7",
                row="lights",
                result="value",
                value=9.5,
                note=None,
                source="cli",
            ),
        ),
        (
            "review_samples",
            rec.ReviewSampleRecord(
                sample_id="rs-1",
                iso_week="2026-W49",
                drawn_at=_T0,
                turn_id="t-1",
                class_="voice",
                position=1,
                seed="2026-W49",
                rules_version="1",
            ),
        ),
        (
            "review_ratings",
            rec.ReviewRatingRecord(
                id="rr-1",
                at=_T1,
                sample_id="rs-1",
                words="natural",
                voice="off",
                timing="natural",
                note=None,
            ),
        ),
        (
            "host_events",
            rec.HostEventRecord(
                id="h-1",
                at=_T0,
                kind="restart",
                service="mist-backend",
                cause="probe_failed",
                detail_json="{}",
                ingested_at=_T1,
            ),
        ),
        (
            "graph_size_samples",
            rec.GraphSizeSample(at=_T0, graph_nodes=1200, vault_corpus_files=None, label="daily"),
        ),
        (
            "reply_audio_clips",
            rec.ReplyClipRecord(
                turn_id="t-1",
                path="2026-12-01/t-1.wav",
                sample_rate=24000,
                samples=9600,
                bytes=19244,
                created_at=_T1,
            ),
        ),
    ]


def _column(field: str) -> str:
    return "class" if field == "class_" else field


def _stored(record: Any) -> tuple[Any, ...]:
    """The column values a record should leave, booleans as SQLite stores them."""
    values = []
    for field in dataclasses.fields(record):
        value = getattr(record, field.name)
        values.append(int(value) if isinstance(value, bool) else value)
    return tuple(values)


class TestRecords:
    def test_every_record_is_frozen_and_slotted(self) -> None:
        for _, record in _one_of_each():
            assert dataclasses.is_dataclass(record)
            assert not hasattr(record, "__dict__")
            first = dataclasses.fields(record)[0].name
            with pytest.raises(dataclasses.FrozenInstanceError):
                setattr(record, first, "changed")

    def test_the_union_names_every_record(self) -> None:
        named = {
            rec.SessionOpened,
            rec.SessionClosed,
            rec.TurnRecord,
            rec.ToolOutcome,
            rec.WakeRecord,
            rec.BargeInRecord,
            rec.UtteranceDropRecord,
            rec.FlagRecord,
            rec.SittingRecord,
            rec.AttestationRecord,
            rec.ReviewSampleRecord,
            rec.ReviewRatingRecord,
            rec.HostEventRecord,
            rec.GraphSizeSample,
            rec.ReplyClipRecord,
            rec.ReplyClipDeleted,
        }
        assert set(rec.TelemetryRecord.__args__) == named

    def test_each_insert_record_maps_one_to_one_onto_its_tables_columns(
        self, tmp_path: Path
    ) -> None:
        path = _store(tmp_path)
        set_once = {"session_endpoints": "disconnected_at", "reply_audio_clips": "deleted_at"}
        for table, record in _one_of_each():
            columns = [r[1] for r in _rows(path, f"PRAGMA table_info({table})")]
            if table in set_once:
                columns.remove(set_once[table])
            assert [_column(f.name) for f in dataclasses.fields(record)] == columns, table


class TestWriteNow:
    @pytest.mark.asyncio
    async def test_each_record_lands_in_its_table_with_its_values(self, tmp_path: Path) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path))
        await writer.start()
        try:
            for table, record in _one_of_each():
                await writer.write_now(record)
                columns = ", ".join(f'"{_column(f.name)}"' for f in dataclasses.fields(record))
                assert _rows(path, f"SELECT {columns} FROM {table}") == [_stored(record)], table
        finally:
            await writer.stop()
        assert writer.counters().written == len(_one_of_each())

    @pytest.mark.asyncio
    async def test_session_closed_sets_disconnected_at_once(self, tmp_path: Path) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path))
        await writer.start()
        try:
            opened = dict(_one_of_each())["session_endpoints"]
            await writer.write_now(opened)
            await writer.write_now(rec.SessionClosed(session_id="s-1", disconnected_at=_T1))
            assert _rows(path, "SELECT disconnected_at FROM session_endpoints") == [(_T1,)]
            with pytest.raises(TelemetryUnavailableError):
                await writer.write_now(
                    rec.SessionClosed(session_id="s-1", disconnected_at="2026-12-01T10:00:00Z")
                )
            with pytest.raises(TelemetryUnavailableError):
                await writer.write_now(rec.SessionClosed(session_id="s-9", disconnected_at=_T1))
            assert _rows(path, "SELECT disconnected_at FROM session_endpoints") == [(_T1,)]
        finally:
            await writer.stop()

    @pytest.mark.asyncio
    async def test_reply_clip_deleted_sets_deleted_at_once(self, tmp_path: Path) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path))
        await writer.start()
        try:
            await writer.write_now(dict(_one_of_each())["reply_audio_clips"])
            await writer.write_now(rec.ReplyClipDeleted(turn_id="t-1", deleted_at=_T1))
            assert _rows(path, "SELECT deleted_at FROM reply_audio_clips") == [(_T1,)]
            with pytest.raises(TelemetryUnavailableError):
                await writer.write_now(
                    rec.ReplyClipDeleted(turn_id="t-1", deleted_at="2026-12-01T10:00:00Z")
                )
            with pytest.raises(TelemetryUnavailableError):
                await writer.write_now(rec.ReplyClipDeleted(turn_id="t-9", deleted_at=_T1))
            assert _rows(path, "SELECT deleted_at FROM reply_audio_clips") == [(_T1,)]
        finally:
            await writer.stop()

    @pytest.mark.asyncio
    async def test_a_missing_store_raises_and_is_not_created(self, tmp_path: Path) -> None:
        path = tmp_path / "absent" / "event_store.db"
        writer = TelemetryWriter(str(path))
        await writer.start()
        try:
            with pytest.raises(TelemetryUnavailableError):
                await writer.write_now(_drop(1))
        finally:
            await writer.stop()
        assert not path.exists()
        assert issubclass(TelemetryUnavailableError, MistError)

    @pytest.mark.asyncio
    async def test_a_store_without_the_tables_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "event_store.db"
        sqlite3.connect(str(path)).close()
        writer = TelemetryWriter(str(path))
        with pytest.raises(TelemetryUnavailableError):
            await writer.write_now(_drop(1))
        await writer.stop()

    @pytest.mark.asyncio
    async def test_a_duplicate_raises(self, tmp_path: Path) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path))
        await writer.write_now(_drop(1))
        with pytest.raises(TelemetryUnavailableError):
            await writer.write_now(_drop(1))
        await writer.stop()
        assert _count(path, "utterance_drops") == 1

    @pytest.mark.asyncio
    async def test_write_now_after_stop_raises(self, tmp_path: Path) -> None:
        writer = TelemetryWriter(str(_store(tmp_path)))
        await writer.start()
        await writer.stop()
        with pytest.raises(TelemetryUnavailableError):
            await writer.write_now(_drop(1))


class TestSubmit:
    def test_a_full_queue_drops_the_record_within_a_millisecond(self, tmp_path: Path) -> None:
        writer = TelemetryWriter(str(_store(tmp_path)), queue_max=4)
        for n in range(4):
            writer.submit(_drop(n))
        assert writer.counters().dropped == 0
        gc.disable()
        try:
            started = time.perf_counter()
            writer.submit(_drop(99))
            elapsed = time.perf_counter() - started
        finally:
            gc.enable()
        assert elapsed < 0.001
        counters = writer.counters()
        assert counters.dropped == 1
        assert counters.queued == 4

    @pytest.mark.asyncio
    async def test_a_batch_is_written_when_it_reaches_the_batch_size(self, tmp_path: Path) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path), batch=4, flush_s=60.0)
        await writer.start()
        try:
            for n in range(4):
                writer.submit(_drop(n))
            await _until(lambda: _count(path, "utterance_drops") == 4)
        finally:
            await writer.stop()

    @pytest.mark.asyncio
    async def test_a_partial_batch_is_written_after_the_flush_interval(
        self, tmp_path: Path
    ) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path), batch=64, flush_s=0.05)
        await writer.start()
        try:
            writer.submit(_drop(1))
            await _until(lambda: writer.counters().written == 1)
            assert _count(path, "utterance_drops") == 1
        finally:
            await writer.stop()

    @pytest.mark.asyncio
    async def test_stop_flushes_queued_records(self, tmp_path: Path) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path), batch=64, flush_s=60.0)
        await writer.start()
        for n in range(10):
            writer.submit(_drop(n))
        started = time.monotonic()
        await writer.stop()
        assert time.monotonic() - started < 5.0
        assert _count(path, "utterance_drops") == 10
        assert writer.counters() == TelemetryCounters(
            queued=0, written=10, dropped=0, failed=0, rejected=0
        )

    @pytest.mark.asyncio
    async def test_stop_flushes_more_than_one_batch(self, tmp_path: Path) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path), batch=4, flush_s=60.0)
        await writer.start()
        for n in range(10):
            writer.submit(_drop(n))
        await writer.stop()
        assert _count(path, "utterance_drops") == 10

    @pytest.mark.asyncio
    async def test_stop_flushes_records_queued_before_start(self, tmp_path: Path) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path))
        writer.submit(_drop(1))
        await writer.stop()
        assert _count(path, "utterance_drops") == 1

    @pytest.mark.asyncio
    async def test_a_record_submitted_after_stop_is_dropped(self, tmp_path: Path) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path))
        await writer.start()
        await writer.stop()
        writer.submit(_drop(1))
        assert writer.counters().dropped == 1
        assert _count(path, "utterance_drops") == 0

    @pytest.mark.asyncio
    async def test_a_batch_on_a_locked_store_is_logged_once_and_the_next_succeeds(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path), batch=64, flush_s=0.02, busy_timeout_s=0.05)
        holder = sqlite3.connect(str(path), isolation_level=None)
        await writer.start()
        try:
            holder.execute("BEGIN IMMEDIATE")
            with caplog.at_level(logging.WARNING, logger=writer_module.__name__):
                for n in range(3):
                    writer.submit(_drop(n))
                await _until(lambda: writer.counters().failed == 3)
                holder.execute("ROLLBACK")
                writer.submit(_drop(10))
                writer.submit(_drop(11))
                await _until(lambda: writer.counters().written == 2)
            warnings = [r for r in caplog.records if r.name == writer_module.__name__]
            assert len(warnings) == 1
            assert "locked" in warnings[0].getMessage()
        finally:
            holder.close()
            await writer.stop()
        assert _rows(path, "SELECT drop_id FROM utterance_drops ORDER BY drop_id") == [
            ("d-10",),
            ("d-11",),
        ]

    @pytest.mark.asyncio
    async def test_a_missing_store_counts_failures_and_never_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "absent" / "event_store.db"
        writer = TelemetryWriter(str(path), flush_s=0.02)
        await writer.start()
        try:
            writer.submit(_drop(1))
            await _until(lambda: writer.counters().failed == 1)
        finally:
            await writer.stop()
        assert not path.exists()

    @pytest.mark.asyncio
    async def test_a_rejected_record_does_not_sink_its_batch(self, tmp_path: Path) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path), batch=64, flush_s=60.0)
        await writer.start()
        writer.submit(_drop(1))
        writer.submit(_drop(1))
        writer.submit(_drop(2))
        await writer.stop()
        counters = writer.counters()
        assert (counters.written, counters.rejected, counters.failed) == (2, 1, 0)
        assert _count(path, "utterance_drops") == 2

    @pytest.mark.asyncio
    async def test_a_second_clip_deletion_is_refused_without_sinking_its_batch(
        self, tmp_path: Path
    ) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path), batch=64, flush_s=60.0)
        await writer.start()
        writer.submit(dict(_one_of_each())["reply_audio_clips"])
        writer.submit(rec.ReplyClipDeleted(turn_id="t-1", deleted_at=_T1))
        writer.submit(rec.ReplyClipDeleted(turn_id="t-1", deleted_at="2026-12-01T10:00:00Z"))
        writer.submit(_drop(1))
        await writer.stop()
        counters = writer.counters()
        assert (counters.written, counters.rejected, counters.failed) == (3, 1, 0)
        assert _rows(path, "SELECT deleted_at FROM reply_audio_clips") == [(_T1,)]
        assert _count(path, "utterance_drops") == 1

    @pytest.mark.asyncio
    async def test_submit_from_another_thread_is_written(self, tmp_path: Path) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path), flush_s=0.02)
        await writer.start()
        try:
            await asyncio.to_thread(writer.submit, _drop(1))
            await _until(lambda: writer.counters().written == 1)
        finally:
            await writer.stop()
        assert _count(path, "utterance_drops") == 1


def _another_connection_writes(path: Path, drop_id: str) -> None:
    """Write one row from a second connection that will not wait for a lock."""
    conn = sqlite3.connect(str(path), timeout=0, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO utterance_drops (drop_id, at, session_id, endpoint, utterance_id, "
            "reason, gpu_state, duration_ms) VALUES (?, ?, 's-2', 'desktop', NULL, 'other', "
            "'normal', NULL)",
            (drop_id, _T0),
        )
        conn.execute("COMMIT")
    finally:
        conn.close()


# Records SQLite cannot bind: a lone surrogate cannot be encoded as UTF-8 (a malformed desktop
# text message can carry one), and SQLite's INTEGER holds 64 bits.
_UNBINDABLE = [
    pytest.param(dataclasses.replace(_drop(5), utterance_id="u-\ud800"), id="lone-surrogate"),
    pytest.param(dataclasses.replace(_drop(5), duration_ms=2**64), id="int-over-64-bits"),
]


class TestUnbindableRecords:
    """A record SQLite cannot bind is refused like a schema-refused row, and holds no lock."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", _UNBINDABLE)
    async def test_a_submitted_one_is_rejected_and_the_store_stays_writable(
        self, tmp_path: Path, bad: rec.UtteranceDropRecord
    ) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path), batch=64, flush_s=0.02)
        await writer.start()
        try:
            writer.submit(_drop(1))
            writer.submit(bad)
            writer.submit(_drop(2))
            await _until(lambda: writer.counters().written == 2)
            assert writer.counters().rejected == 1
            _another_connection_writes(path, "other-1")
            writer.submit(_drop(3))
            await _until(lambda: writer.counters().written == 3)
            with pytest.raises(TelemetryUnavailableError):
                await writer.write_now(bad)
            _another_connection_writes(path, "other-2")
            await writer.write_now(_drop(4))
        finally:
            await writer.stop()
        counters = writer.counters()
        assert (counters.written, counters.rejected, counters.failed) == (4, 1, 0)
        assert _rows(path, "SELECT drop_id FROM utterance_drops ORDER BY drop_id") == [
            ("d-1",),
            ("d-2",),
            ("d-3",),
            ("d-4",),
            ("other-1",),
            ("other-2",),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", _UNBINDABLE)
    async def test_write_now_raises_and_leaves_no_lock(
        self, tmp_path: Path, bad: rec.UtteranceDropRecord
    ) -> None:
        path = _store(tmp_path)
        writer = TelemetryWriter(str(path))
        await writer.start()
        try:
            with pytest.raises(TelemetryUnavailableError):
                await writer.write_now(bad)
            _another_connection_writes(path, "other-1")
            await writer.write_now(_drop(1))
            writer.submit(_drop(2))
        finally:
            await writer.stop()
        counters = writer.counters()
        assert (counters.written, counters.rejected, counters.failed) == (2, 0, 0)
        assert _count(path, "utterance_drops") == 3


class TestSinks:
    def test_the_writer_never_names_the_event_store(self) -> None:
        source = Path(writer_module.__file__).read_text(encoding="utf-8")
        assert "EventStore" not in source

    def test_the_writer_is_a_telemetry_sink(self, tmp_path: Path) -> None:
        sink: TelemetrySink = TelemetryWriter(str(tmp_path / "event_store.db"))
        assert callable(sink.submit)
        assert asyncio.iscoroutinefunction(sink.write_now)

    @pytest.mark.asyncio
    async def test_the_null_sink_takes_submits_and_refuses_api_writes(self) -> None:
        sink: TelemetrySink = NullTelemetrySink()
        assert sink.submit(_drop(1)) is None
        with pytest.raises(TelemetryUnavailableError):
            await sink.write_now(_drop(1))

    def test_the_null_reply_audio_sink_is_detached_and_keeps_nothing(self) -> None:
        sink: ReplyAudioSink = NullReplyAudioSink()
        assert sink.attached is False
        assert sink.keep("t-1", b"\x00\x01" * 10, 24000, 10) is None
