"""Tests for `EventStore.session_spans` and `EventStore.previous_session`.

Run on a temporary SQLite file, with turns written through the store's own
`append_turn`, so a span's `first_day` is read from the row exactly as
startup catch-up reads it (`str(timestamp)[:10]`).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from backend.event_store.models import ConversationTurnEvent, SessionSpan
from backend.event_store.store import EventStore

ORIGINS = ("real",)


@pytest.fixture()
def store(tmp_path: Path) -> EventStore:
    s = EventStore(db_path=str(tmp_path / "events.db"))
    s.initialize()
    yield s
    s.close()


def _at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 11, day, hour, minute, tzinfo=UTC)


def _session(
    store: EventStore,
    session_id: str,
    turns: list[tuple[datetime, str]],
    *,
    origin: str = "real",
) -> None:
    store.start_session(session_id, input_modality="text", origin=origin)
    for index, (stamp, words) in enumerate(turns):
        store.append_turn(
            ConversationTurnEvent(
                session_id=session_id,
                turn_index=index,
                timestamp=stamp,
                user_utterance=words,
                system_response="ok",
            )
        )


class TestSessionSpans:
    def test_returns_sessions_with_a_turn_in_the_window_newest_first(
        self, store: EventStore
    ) -> None:
        _session(store, "early", [(_at(25, 9), "plan the garden")])
        _session(store, "mid", [(_at(26, 9), "fix the bike"), (_at(26, 10), "and brakes")])
        _session(store, "late", [(_at(26, 21), "talk about vault"), (_at(26, 23, 30), "night")])
        _session(store, "after", [(_at(27, 8), "breakfast plans")])

        spans = store.session_spans(
            _at(26, 0), _at(27, 0), origins=ORIGINS, exclude_session_id=None, limit=5
        )

        assert [span.session_id for span in spans] == ["late", "mid"]

    def test_window_is_closed_open(self, store: EventStore) -> None:
        _session(store, "at-start", [(_at(26, 0), "first light")])
        _session(store, "at-end", [(_at(27, 0), "midnight call")])

        spans = store.session_spans(
            _at(26, 0), _at(27, 0), origins=ORIGINS, exclude_session_id=None, limit=5
        )

        assert [span.session_id for span in spans] == ["at-start"]

    def test_a_session_that_overlaps_the_window_by_one_turn_spans_its_whole_length(
        self, store: EventStore
    ) -> None:
        _session(
            store,
            "overnight",
            [(_at(25, 22), "late chat"), (_at(26, 1), "still here"), (_at(26, 2), "bye")],
        )

        spans = store.session_spans(
            _at(26, 0), _at(27, 0), origins=ORIGINS, exclude_session_id=None, limit=5
        )

        assert spans == [
            SessionSpan(
                session_id="overnight",
                started=_at(25, 22),
                ended=_at(26, 2),
                first_utterance="late chat",
                first_day="2026-11-25",
            )
        ]

    def test_limit_keeps_the_newest(self, store: EventStore) -> None:
        for hour in (8, 10, 12, 14):
            _session(store, f"s{hour}", [(_at(26, hour), "words here")])

        spans = store.session_spans(
            _at(26, 0), _at(27, 0), origins=ORIGINS, exclude_session_id=None, limit=2
        )

        assert [span.session_id for span in spans] == ["s14", "s12"]

    def test_only_the_given_origins(self, store: EventStore) -> None:
        _session(store, "real-one", [(_at(26, 9), "real words")])
        _session(store, "probe", [(_at(26, 10), "probe words")], origin="test")

        spans = store.session_spans(
            _at(26, 0), _at(27, 0), origins=ORIGINS, exclude_session_id=None, limit=5
        )

        assert [span.session_id for span in spans] == ["real-one"]

    def test_excluded_session_is_not_returned(self, store: EventStore) -> None:
        _session(store, "current", [(_at(26, 11), "right now")])
        _session(store, "older", [(_at(26, 9), "earlier today")])

        spans = store.session_spans(
            _at(26, 0), _at(27, 0), origins=ORIGINS, exclude_session_id="current", limit=5
        )

        assert [span.session_id for span in spans] == ["older"]

    def test_a_session_with_no_turns_is_never_returned(self, store: EventStore) -> None:
        store.start_session("empty", input_modality="text", origin="real")

        spans = store.session_spans(
            datetime(2000, 1, 1, tzinfo=UTC),
            datetime(2100, 1, 1, tzinfo=UTC),
            origins=ORIGINS,
            exclude_session_id=None,
            limit=5,
        )

        assert spans == []

    def test_ended_is_ended_at_once_the_session_is_ended(self, store: EventStore) -> None:
        _session(store, "closed", [(_at(26, 9), "short one")])
        store.end_session("closed")
        recorded = store.get_session("closed")
        assert recorded is not None and recorded.ended_at is not None

        (span,) = store.session_spans(
            _at(26, 0), _at(27, 0), origins=ORIGINS, exclude_session_id=None, limit=5
        )

        assert span.ended == recorded.ended_at.astimezone(UTC)

    def test_first_utterance_and_day_come_from_the_lowest_turn_index(
        self, store: EventStore
    ) -> None:
        store.start_session("odd", input_modality="text", origin="real")
        # Written out of index order: the first logged turn is index 0 whatever the row order.
        for index, stamp, words in (
            (1, _at(26, 0, 5), "second thing"),
            (0, _at(25, 23, 59), "opening words"),
        ):
            store.append_turn(
                ConversationTurnEvent(
                    session_id="odd",
                    turn_index=index,
                    timestamp=stamp,
                    user_utterance=words,
                    system_response="ok",
                )
            )

        (span,) = store.session_spans(
            _at(26, 0), _at(27, 0), origins=ORIGINS, exclude_session_id=None, limit=5
        )

        first_row = store.get_turns("odd")[0]
        assert span.first_utterance == "opening words"
        assert span.first_day == str(first_row["timestamp"])[:10] == "2026-11-25"

    def test_first_day_is_the_stored_utc_day_for_a_turn_written_with_an_offset(
        self, store: EventStore
    ) -> None:
        # 01:30 on the 27th at UTC+05:30 is 20:00 UTC on the 26th; the store keeps UTC.
        local = datetime(2026, 11, 27, 1, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        _session(store, "ahead", [(local, "evening chat")])

        (span,) = store.session_spans(
            _at(26, 0), _at(27, 0), origins=ORIGINS, exclude_session_id=None, limit=5
        )

        assert span.first_day == str(store.get_turns("ahead")[0]["timestamp"])[:10]
        assert span.first_day == "2026-11-26"
        assert span.started == _at(26, 20)

    def test_times_are_aware_utc(self, store: EventStore) -> None:
        _session(store, "s", [(_at(26, 9), "words"), (_at(26, 10), "more")])

        (span,) = store.session_spans(
            _at(26, 0), _at(27, 0), origins=ORIGINS, exclude_session_id=None, limit=5
        )

        assert span.started.utcoffset() == timedelta(0)
        assert span.ended.utcoffset() == timedelta(0)

    def test_window_bounds_in_another_zone_select_by_instant(self, store: EventStore) -> None:
        _session(store, "s", [(_at(26, 20), "evening")])
        zone = timezone(timedelta(hours=-5))

        spans = store.session_spans(
            datetime(2026, 11, 26, 14, tzinfo=zone),
            datetime(2026, 11, 26, 16, tzinfo=zone),
            origins=ORIGINS,
            exclude_session_id=None,
            limit=5,
        )

        assert [span.session_id for span in spans] == ["s"]

    def test_naive_bounds_are_refused(self, store: EventStore) -> None:
        with pytest.raises(ValueError, match="aware"):
            store.session_spans(
                datetime(2026, 11, 26),
                datetime(2026, 11, 27),
                origins=ORIGINS,
                exclude_session_id=None,
                limit=5,
            )


class TestPreviousSession:
    def test_returns_the_session_whose_last_turn_is_latest_before(self, store: EventStore) -> None:
        _session(store, "older", [(_at(24, 9), "garden"), (_at(24, 10), "seeds")])
        _session(store, "newer", [(_at(25, 21), "vault talk"), (_at(25, 22), "more vault")])
        _session(store, "current", [(_at(26, 9), "what did we say")])

        span = store.previous_session(_at(26, 9, 1), origins=ORIGINS, exclude_session_id="current")

        assert span == SessionSpan(
            session_id="newer",
            started=_at(25, 21),
            ended=_at(25, 22),
            first_utterance="vault talk",
            first_day="2026-11-25",
        )

    def test_ignores_turns_at_or_after_before(self, store: EventStore) -> None:
        _session(store, "older", [(_at(24, 9), "garden")])
        _session(store, "later", [(_at(26, 12), "afternoon")])

        span = store.previous_session(_at(26, 12), origins=ORIGINS, exclude_session_id=None)

        assert span is not None and span.session_id == "older"

    def test_only_the_given_origins(self, store: EventStore) -> None:
        _session(store, "real-one", [(_at(24, 9), "garden")])
        _session(store, "probe", [(_at(25, 9), "probe")], origin="test")

        span = store.previous_session(_at(26, 0), origins=ORIGINS, exclude_session_id=None)

        assert span is not None and span.session_id == "real-one"

    def test_none_when_no_other_session(self, store: EventStore) -> None:
        _session(store, "current", [(_at(26, 9), "hello")])

        span = store.previous_session(_at(26, 10), origins=ORIGINS, exclude_session_id="current")

        assert span is None
