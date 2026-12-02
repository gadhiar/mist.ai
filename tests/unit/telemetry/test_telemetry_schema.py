"""The scorecard telemetry tables in `event_store.db` (mist-daily-scorecard T1).

Every store here is synthetic, built in `tmp_path`. The pre-N2 store is built from the part of
`schema.sql` above the telemetry block, which is pinned by hash to the `schema.sql` of 4b237578,
the commit the goal branched from, so it is that commit's schema and not an approximation.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from backend.event_store.store import EventStore
from backend.telemetry import records

_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "backend" / "event_store" / "schema.sql"
_TELEMETRY_MARKER = "-- Scorecard telemetry (mist-daily-scorecard T1)."
# sha256 of `git show 4b237578:backend/event_store/schema.sql`.
_BASE_SCHEMA_SHA256 = "4b92dfca5112cf574056b746fc3e90829aad2b7cdfeea75474f9f9b65dab143f"

_COLUMNS: dict[str, tuple[str, ...]] = {
    "session_endpoints": (
        "session_id",
        "endpoint",
        "endpoint_kind",
        "origin",
        "connected_at",
        "disconnected_at",
    ),
    "turn_telemetry": (
        "turn_id",
        "event_id",
        "session_id",
        "endpoint",
        "endpoint_kind",
        "modality",
        "origin",
        "started_at",
        "ended_at",
        "outcome",
        "merged_into",
        "request_text",
        "gpu_state",
        "power_level",
        "tts_engine",
        "stamps_json",
        "metrics_json",
        "segments_json",
        "played_samples",
        "played_words",
        "cut_reason",
        "capture_version",
    ),
    "utterance_drops": (
        "drop_id",
        "at",
        "session_id",
        "endpoint",
        "utterance_id",
        "reason",
        "gpu_state",
        "duration_ms",
    ),
    "tool_outcomes": (
        "turn_id",
        "call_id",
        "tool",
        "capability",
        "status",
        "started_ms",
        "ended_ms",
        "effect_unknown",
        "args_summary",
        "data_json",
    ),
    "turn_marks": ("turn_id", "name", "ms", "source"),
    "wake_events": (
        "wake_id",
        "at",
        "session_id",
        "endpoint",
        "spotter",
        "keyword",
        "score",
        "reference_score",
        "verifier_score",
        "outcome",
        "during_own_speech",
        "wake_screen_ms",
        "turn_id",
    ),
    "barge_in_events": (
        "barge_id",
        "at",
        "session_id",
        "turn_id",
        "source",
        "verdict",
        "reaction_ms",
        "self_interruption",
        "overlap_words",
    ),
    "turn_flags": (
        "flag_id",
        "at",
        "turn_id",
        "event_id",
        "source",
        "endpoint",
        "reason",
        "note",
        "retracts",
    ),
    "sitting_events": (
        "id",
        "at",
        "action",
        "sitting_id",
        "label",
        "endpoint",
        "max_minutes",
        "source",
    ),
    "bar_attestations": ("id", "at", "line", "row", "result", "value", "note", "source"),
    "review_samples": (
        "sample_id",
        "iso_week",
        "drawn_at",
        "turn_id",
        "class",
        "position",
        "seed",
        "rules_version",
    ),
    "review_ratings": ("id", "at", "sample_id", "words", "voice", "timing", "note"),
    "host_events": ("id", "at", "kind", "service", "cause", "detail_json", "ingested_at"),
    "component_status_intervals": ("id", "component", "status", "started_at", "last_seen_at"),
    "graph_size_samples": ("at", "graph_nodes", "vault_corpus_files", "label"),
    "reply_audio_clips": (
        "turn_id",
        "path",
        "sample_rate",
        "samples",
        "bytes",
        "created_at",
        "deleted_at",
    ),
}

_T0 = "2026-12-01T09:00:00.000000+00:00"

# One valid row per append-only table. UPDATE and DELETE are refused outright on these.
_APPEND_ONLY_ROWS: dict[str, dict[str, Any]] = {
    "turn_telemetry": {
        "turn_id": "t-1",
        "event_id": "evt-1",
        "session_id": "s-1",
        "endpoint": "desktop",
        "endpoint_kind": "desktop",
        "modality": "voice",
        "origin": "real",
        "started_at": _T0,
        "ended_at": _T0,
        "outcome": "completed",
        "merged_into": None,
        "request_text": None,
        "gpu_state": "normal",
        "power_level": "full",
        "tts_engine": "chatterbox",
        "stamps_json": "{}",
        "metrics_json": "{}",
        "segments_json": "[]",
        "played_samples": 0,
        "played_words": 0,
        "cut_reason": None,
        "capture_version": 1,
    },
    "utterance_drops": {
        "drop_id": "d-1",
        "at": _T0,
        "session_id": "s-1",
        "endpoint": "desktop",
        "utterance_id": "u-1",
        "reason": "too_short",
        "gpu_state": "normal",
        "duration_ms": 120,
    },
    "tool_outcomes": {
        "turn_id": "t-1",
        "call_id": "c-1",
        "tool": "set_timer",
        "capability": "timers",
        "status": "ok",
        "started_ms": 10,
        "ended_ms": 20,
        "effect_unknown": 0,
        "args_summary": "5 min",
        "data_json": "{}",
    },
    "turn_marks": {"turn_id": "t-1", "name": "clip_start", "ms": 40, "source": "sonos"},
    "wake_events": {
        "wake_id": "w-1",
        "at": _T0,
        "session_id": "s-1",
        "endpoint": "room",
        "spotter": "endpoint",
        "keyword": "hey_mist",
        "score": 0.9,
        "reference_score": None,
        "verifier_score": None,
        "outcome": "accepted",
        "during_own_speech": 0,
        "wake_screen_ms": None,
        "turn_id": None,
    },
    "barge_in_events": {
        "barge_id": "b-1",
        "at": _T0,
        "session_id": "s-1",
        "turn_id": "t-1",
        "source": "vad",
        "verdict": "cut",
        "reaction_ms": 180,
        "self_interruption": 0,
        "overlap_words": 2,
    },
    "turn_flags": {
        "flag_id": "f-1",
        "at": _T0,
        "turn_id": "t-1",
        "event_id": None,
        "source": "desktop",
        "endpoint": "desktop",
        "reason": "unspecified",
        "note": None,
        "retracts": None,
    },
    "sitting_events": {
        "id": "si-1",
        "at": _T0,
        "action": "start",
        "sitting_id": "sit-1",
        "label": "morning",
        "endpoint": None,
        "max_minutes": 240,
        "source": "cli",
    },
    "bar_attestations": {
        "id": "a-1",
        "at": _T0,
        "line": "B7",
        "row": "lights",
        "result": "pass",
        "value": None,
        "note": None,
        "source": "cli",
    },
    "review_samples": {
        "sample_id": "rs-1",
        "iso_week": "2026-W49",
        "drawn_at": _T0,
        "turn_id": "t-1",
        "class": "voice",
        "position": 1,
        "seed": "2026-W49",
        "rules_version": "1",
    },
    "review_ratings": {
        "id": "rr-1",
        "at": _T0,
        "sample_id": "rs-1",
        "words": "natural",
        "voice": "off",
        "timing": "natural",
        "note": None,
    },
    "host_events": {
        "id": "h-1",
        "at": _T0,
        "kind": "sleep",
        "service": None,
        "cause": None,
        "detail_json": "{}",
        "ingested_at": _T0,
    },
    "graph_size_samples": {
        "at": _T0,
        "graph_nodes": 1200,
        "vault_corpus_files": 40,
        "label": None,
    },
}

_SET_ONCE_ROWS: dict[str, tuple[str, dict[str, Any]]] = {
    "session_endpoints": (
        "disconnected_at",
        {
            "session_id": "s-1",
            "endpoint": "desktop",
            "endpoint_kind": "desktop",
            "origin": "real",
            "connected_at": _T0,
            "disconnected_at": None,
        },
    ),
    "reply_audio_clips": (
        "deleted_at",
        {
            "turn_id": "t-1",
            "path": "2026-12-01/t-1.wav",
            "sample_rate": 24000,
            "samples": 48000,
            "bytes": 96044,
            "created_at": _T0,
            "deleted_at": None,
        },
    ),
}


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.row_factory = sqlite3.Row
    return conn


def _initialized(tmp_path: Path) -> sqlite3.Connection:
    path = tmp_path / "event_store.db"
    EventStore(db_path=str(path)).initialize()
    return _connect(path)


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _insert(conn: sqlite3.Connection, table: str, row: dict[str, Any]) -> None:
    columns = ", ".join(f'"{c}"' for c in row)
    marks = ", ".join("?" for _ in row)
    conn.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", tuple(row.values()))


def _rows(conn: sqlite3.Connection, table: str) -> list[tuple[Any, ...]]:
    return [tuple(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]


def _base_schema() -> str:
    text = _SCHEMA_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    head, marker, _ = text.partition(_TELEMETRY_MARKER)
    assert marker, "schema.sql has no telemetry block marker"
    # The blank line that separates the block from the table above it is not 4b237578's.
    head = head.rstrip("\n") + "\n"
    digest = hashlib.sha256(head.encode("utf-8")).hexdigest()
    assert digest == _BASE_SCHEMA_SHA256, (
        "schema.sql above the telemetry block is no longer 4b237578's schema.sql; pin that "
        "commit's text in this test rather than deriving it from the current file"
    )
    return head


class TestTablesExist:
    def test_a_fresh_store_has_every_telemetry_table_with_its_columns(self, tmp_path: Path) -> None:
        conn = _initialized(tmp_path)
        assert set(_COLUMNS) <= _tables(conn)
        for table, columns in _COLUMNS.items():
            found = tuple(r[1] for r in conn.execute(f"PRAGMA table_info({table})"))
            assert found == columns, table

    def test_a_pre_n2_store_gains_every_table_and_keeps_its_rows(self, tmp_path: Path) -> None:
        path = tmp_path / "event_store.db"
        conn = _connect(path)
        conn.executescript(_base_schema())
        assert not set(_COLUMNS) & _tables(conn)
        conn.execute(
            "INSERT INTO conversation_sessions (session_id, started_at, origin) "
            "VALUES ('s-old', ?, 'real')",
            (_T0,),
        )
        conn.execute(
            "INSERT INTO conversation_turn_events (event_id, session_id, turn_index, timestamp, "
            "user_utterance, system_response, turn_outcome) "
            "VALUES ('evt-old', 's-old', 0, ?, 'synthetic question', 'synthetic answer', "
            "'completed')",
            (_T0,),
        )
        conn.execute(
            "INSERT INTO epoch_ledger (ontology_version, extraction_version, model_hash, "
            "activated_at) VALUES ('1.0.0', '1', 'hash', ?)",
            (_T0,),
        )
        conn.execute(
            "INSERT INTO instance_status_intervals (status, started_at, last_seen_at) "
            "VALUES ('healthy', ?, ?)",
            (_T0, _T0),
        )
        conn.execute(
            "INSERT INTO memory_corrections (correction_id, recorded_at, action, fact_key, "
            "subject_id, subject_name, relation, object_id, object_name, surface, origin) "
            "VALUES ('corr-1', ?, 'forget', 'k', 'a', 'A', 'KNOWS', 'b', 'B', 'cli', 'real')",
            (_T0,),
        )
        old_tables = _tables(conn) - {"sqlite_sequence"}
        before = {table: _rows(conn, table) for table in old_tables}
        conn.close()

        EventStore(db_path=str(path)).initialize()
        EventStore(db_path=str(path)).initialize()

        conn = _connect(path)
        assert set(_COLUMNS) <= _tables(conn)
        after = {table: _rows(conn, table) for table in old_tables}
        assert after == before
        assert before["conversation_turn_events"]
        assert before["memory_corrections"]


class TestAppendOnly:
    @pytest.mark.parametrize("table", sorted(_APPEND_ONLY_ROWS))
    def test_update_is_refused_naming_the_table(self, tmp_path: Path, table: str) -> None:
        conn = _initialized(tmp_path)
        row = _APPEND_ONLY_ROWS[table]
        _insert(conn, table, row)
        column = next(iter(row))
        with pytest.raises(sqlite3.IntegrityError, match=table):
            conn.execute(f'UPDATE {table} SET "{column}" = "{column}" || \'-x\'')
        assert _rows(conn, table) == [tuple(row.values())]

    @pytest.mark.parametrize("table", sorted(_APPEND_ONLY_ROWS))
    def test_delete_is_refused_naming_the_table(self, tmp_path: Path, table: str) -> None:
        conn = _initialized(tmp_path)
        row = _APPEND_ONLY_ROWS[table]
        _insert(conn, table, row)
        with pytest.raises(sqlite3.IntegrityError, match=table):
            conn.execute(f"DELETE FROM {table}")
        assert _rows(conn, table) == [tuple(row.values())]

    def test_every_table_but_the_three_exceptions_is_covered(self) -> None:
        exceptions = set(_SET_ONCE_ROWS) | {"component_status_intervals"}
        assert set(_APPEND_ONLY_ROWS) == set(_COLUMNS) - exceptions


class TestSetOnceColumns:
    @pytest.mark.parametrize("table", sorted(_SET_ONCE_ROWS))
    def test_the_column_is_set_once_from_null_and_never_again(
        self, tmp_path: Path, table: str
    ) -> None:
        conn = _initialized(tmp_path)
        column, row = _SET_ONCE_ROWS[table]
        _insert(conn, table, row)
        conn.execute(f"UPDATE {table} SET {column} = ?", ("2026-12-01T10:00:00+00:00",))
        assert conn.execute(f"SELECT {column} FROM {table}").fetchone()[0] == (
            "2026-12-01T10:00:00+00:00"
        )
        with pytest.raises(sqlite3.IntegrityError, match=table):
            conn.execute(f"UPDATE {table} SET {column} = ?", ("2026-12-01T11:00:00+00:00",))
        with pytest.raises(sqlite3.IntegrityError, match=table):
            conn.execute(f"UPDATE {table} SET {column} = NULL")
        assert conn.execute(f"SELECT {column} FROM {table}").fetchone()[0] == (
            "2026-12-01T10:00:00+00:00"
        )

    @pytest.mark.parametrize("table", sorted(_SET_ONCE_ROWS))
    def test_every_other_column_is_frozen(self, tmp_path: Path, table: str) -> None:
        conn = _initialized(tmp_path)
        column, row = _SET_ONCE_ROWS[table]
        _insert(conn, table, row)
        for other in row:
            if other == column:
                continue
            with pytest.raises(sqlite3.IntegrityError, match=table):
                conn.execute(f"UPDATE {table} SET {other} = {other} || '-x'")
            with pytest.raises(sqlite3.IntegrityError, match=table):
                conn.execute(
                    f"UPDATE {table} SET {other} = {other} || '-x', {column} = ?",
                    ("2026-12-01T10:00:00+00:00",),
                )
        with pytest.raises(sqlite3.IntegrityError, match=table):
            conn.execute(f"UPDATE {table} SET rowid = rowid + 1")
        assert _rows(conn, table) == [tuple(row.values())]

    @pytest.mark.parametrize("table", sorted(_SET_ONCE_ROWS))
    def test_delete_is_refused(self, tmp_path: Path, table: str) -> None:
        conn = _initialized(tmp_path)
        _, row = _SET_ONCE_ROWS[table]
        _insert(conn, table, row)
        with pytest.raises(sqlite3.IntegrityError, match=table):
            conn.execute(f"DELETE FROM {table}")


class TestComponentStatusIntervals:
    def _open(self, tmp_path: Path) -> sqlite3.Connection:
        conn = _initialized(tmp_path)
        conn.execute(
            "INSERT INTO component_status_intervals (component, status, started_at, "
            "last_seen_at) VALUES ('voice', 'up', ?, ?)",
            (_T0, _T0),
        )
        return conn

    def _last_seen(self, conn: sqlite3.Connection) -> str:
        return conn.execute("SELECT last_seen_at FROM component_status_intervals").fetchone()[0]

    def test_last_seen_at_moves_forward_any_number_of_times(self, tmp_path: Path) -> None:
        conn = self._open(tmp_path)
        for stamp in (
            "2026-12-01T09:00:30.000000+00:00",
            "2026-12-01T09:01:00.000000+00:00",
            "2026-12-01T09:01:30.500000+00:00",
            "2026-12-01T09:02:00.000000+00:00",
        ):
            conn.execute("UPDATE component_status_intervals SET last_seen_at = ?", (stamp,))
            assert self._last_seen(conn) == stamp

    def test_a_backward_move_is_refused(self, tmp_path: Path) -> None:
        conn = self._open(tmp_path)
        conn.execute(
            "UPDATE component_status_intervals SET last_seen_at = ?",
            ("2026-12-01T09:05:00.000000+00:00",),
        )
        with pytest.raises(sqlite3.IntegrityError, match="component_status_intervals"):
            conn.execute(
                "UPDATE component_status_intervals SET last_seen_at = ?",
                ("2026-12-01T09:04:59.000000+00:00",),
            )
        assert self._last_seen(conn) == "2026-12-01T09:05:00.000000+00:00"

    def test_a_last_seen_at_that_is_not_a_time_is_refused(self, tmp_path: Path) -> None:
        conn = self._open(tmp_path)
        with pytest.raises(sqlite3.IntegrityError, match="component_status_intervals"):
            conn.execute("UPDATE component_status_intervals SET last_seen_at = 'later'")

    @pytest.mark.parametrize(
        ("column", "value"),
        [
            ("id", 99),
            ("component", "device_listener"),
            ("status", "down"),
            ("started_at", "2026-12-01T08:00:00.000000+00:00"),
        ],
    )
    def test_every_other_column_is_frozen(self, tmp_path: Path, column: str, value: Any) -> None:
        conn = self._open(tmp_path)
        with pytest.raises(sqlite3.IntegrityError, match="component_status_intervals"):
            conn.execute(
                f"UPDATE component_status_intervals SET {column} = ?, last_seen_at = ?",
                (value, "2026-12-01T09:10:00.000000+00:00"),
            )
        assert self._last_seen(conn) == _T0

    def test_delete_is_refused(self, tmp_path: Path) -> None:
        conn = self._open(tmp_path)
        with pytest.raises(sqlite3.IntegrityError, match="component_status_intervals"):
            conn.execute("DELETE FROM component_status_intervals")


class TestEnumeratedColumns:
    """The record module's literal sets and the schema's CHECKs agree, value for value."""

    @pytest.mark.parametrize(
        ("table", "column", "values"),
        [
            ("turn_telemetry", "outcome", records.TURN_OUTCOMES),
            ("wake_events", "spotter", records.WAKE_SPOTTERS),
            ("turn_flags", "source", records.FLAG_SOURCES),
            ("turn_flags", "reason", records.FLAG_REASONS),
            ("sitting_events", "action", records.SITTING_ACTIONS),
            ("bar_attestations", "result", records.ATTESTATION_RESULTS),
            ("review_ratings", "words", records.RATING_VALUES),
            ("review_ratings", "voice", records.RATING_VALUES),
            ("review_ratings", "timing", records.RATING_VALUES),
        ],
    )
    def test_each_listed_value_is_accepted_and_others_are_refused(
        self, tmp_path: Path, table: str, column: str, values: tuple[str, ...]
    ) -> None:
        conn = _initialized(tmp_path)
        row = _APPEND_ONLY_ROWS[table]
        key = next(iter(row))
        for i, value in enumerate(values):
            _insert(conn, table, {**row, key: f"{row[key]}-{i}", column: value})
        with pytest.raises(sqlite3.IntegrityError):
            _insert(conn, table, {**row, key: f"{row[key]}-bad", column: "not-a-value"})

    def test_the_turn_outcomes_are_the_plans_eight(self) -> None:
        assert records.TURN_OUTCOMES == (
            "completed",
            "interrupted",
            "superseded",
            "error",
            "refused_yielded",
            "refused_no_model",
            "merged",
            "held_cancelled",
        )

    def test_a_followup_wake_inserts_and_an_unknown_spotter_is_refused(
        self, tmp_path: Path
    ) -> None:
        # Room listening (N3) writes wake rows under the spotter `followup`; `outcome` has no
        # CHECK, so N3's own outcome names such as `lapsed` store as they are.
        assert records.WAKE_SPOTTERS == ("server", "endpoint", "followup")
        conn = _initialized(tmp_path)
        row = _APPEND_ONLY_ROWS["wake_events"]
        _insert(conn, "wake_events", {**row, "spotter": "followup", "outcome": "lapsed"})
        with pytest.raises(sqlite3.IntegrityError):
            _insert(conn, "wake_events", {**row, "wake_id": "w-2", "spotter": "room"})
        stored = conn.execute("SELECT spotter, outcome FROM wake_events").fetchall()
        assert [tuple(r) for r in stored] == [("followup", "lapsed")]

    def test_review_samples_are_unique_per_week_and_position(self, tmp_path: Path) -> None:
        conn = _initialized(tmp_path)
        row = _APPEND_ONLY_ROWS["review_samples"]
        _insert(conn, "review_samples", row)
        with pytest.raises(sqlite3.IntegrityError):
            _insert(conn, "review_samples", {**row, "sample_id": "rs-2"})
