"""Tests for backend.memory.sources.SessionWindow: session notes for a dated window.

The pool tests run on a fake session log and a fake sidecar, so each one states the spans and
notes it serves. The link tests run on a real EventStore, a real VaultWriter and a real
VaultSidecarIndex on tmp files: a note written where the conversation handler puts it is found
from the event-store row alone.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Collection, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from backend.chat.conversation_handler import ConversationHandler
from backend.chat.session_synthesizer import SessionSynthesis
from backend.errors import SidecarIndexError
from backend.event_store.models import ConversationTurnEvent, SessionSpan
from backend.event_store.store import EventStore
from backend.knowledge.config import SidecarIndexConfig, VaultConfig
from backend.memory.config import MemoryConfig
from backend.memory.models import Candidate, NoteSource, TimeWindow
from backend.memory.ranking import fuse, order_candidates
from backend.memory.sources import (
    NOTE_VECTOR_POOL,
    NOTE_WINDOW_POOL,
    SESSION_WINDOW_K,
    SessionWindow,
)
from backend.memory.temporal import parse_window
from backend.vault.models import parse_frontmatter
from backend.vault.session_paths import session_note_path
from backend.vault.sidecar_index import SessionNoteRow, VaultSidecarIndex
from backend.vault.writer import VaultWriter
from tests.mocks.embeddings import FakeEmbeddingGenerator

_NOW = datetime(2026, 11, 27, 10, 0, tzinfo=UTC)  # a Friday
_ORIGINS = ("real",)
_CURRENT = "current-session"
_ROOMY_S = 5.0


def _span(session_id: str, started: datetime, ended: datetime, words: str = "hello") -> SessionSpan:
    return SessionSpan(
        session_id=session_id,
        started=started.astimezone(UTC),
        ended=ended.astimezone(UTC),
        first_utterance=words,
        first_day=str(started.astimezone(UTC).date()),
    )


def _path_for(session_id: str, first_utterance: str, date: str) -> str:
    return f"/vault/sessions/{date}-{session_id}.md"


def _stem(span: SessionSpan) -> str:
    return f"{span.first_day}-{span.session_id}"


def _row(span: SessionSpan, *, title: str = "", context: str = "", **fields) -> SessionNoteRow:
    values = {
        "path": _path_for(span.session_id, span.first_utterance, span.first_day),
        "stem": _stem(span),
        "title": title or f"Talk {span.session_id}",
        "context_text": context or f"We left off on {span.session_id}.",
        "authored_by": "mist",
    }
    values.update(fields)
    return SessionNoteRow(**values)


class FakeLog:
    """A session log that returns its spans as given and records every call."""

    def __init__(
        self,
        spans: list[SessionSpan] | None = None,
        *,
        previous: SessionSpan | None = None,
        error: Exception | None = None,
    ) -> None:
        self.spans = spans or []
        self.previous = previous
        self.error = error
        self.span_calls: list[dict[str, object]] = []
        self.previous_calls: list[dict[str, object]] = []

    def session_spans(
        self,
        start: datetime,
        end: datetime,
        *,
        origins: tuple[str, ...],
        exclude_session_id: str | None,
        limit: int,
    ) -> list[SessionSpan]:
        self.span_calls.append(
            {
                "start": start,
                "end": end,
                "origins": origins,
                "exclude_session_id": exclude_session_id,
                "limit": limit,
            }
        )
        if self.error is not None:
            raise self.error
        return list(self.spans)

    def previous_session(
        self, before: datetime, *, origins: tuple[str, ...], exclude_session_id: str | None
    ) -> SessionSpan | None:
        self.previous_calls.append(
            {"before": before, "origins": origins, "exclude_session_id": exclude_session_id}
        )
        if self.error is not None:
            raise self.error
        return self.previous


class FakeSidecar:
    """Holds session note rows by stem; `session_notes_readonly` returns those asked for."""

    def __init__(self, rows: list[SessionNoteRow] | None = None, *, error: Exception | None = None):
        self.rows = rows or []
        self.error = error
        self.calls: list[tuple[str, ...]] = []

    async def session_notes_readonly(self, stems: Collection[str]) -> list[SessionNoteRow]:
        self.calls.append(tuple(stems))
        if self.error is not None:
            raise self.error
        wanted = set(stems)
        return [row for row in self.rows if row.stem in wanted]


@pytest.fixture
def executor() -> Iterator[ThreadPoolExecutor]:
    pool = ThreadPoolExecutor(1, thread_name_prefix="memory-index")
    yield pool
    pool.shutdown(wait=True)


def _window_source(
    log: FakeLog,
    sidecar: FakeSidecar,
    executor: ThreadPoolExecutor,
    **kwargs: object,
) -> SessionWindow:
    return SessionWindow(
        log,
        sidecar,  # type: ignore[arg-type]
        note_path_for=_path_for,
        origins=_ORIGINS,
        executor=executor,
        **kwargs,  # type: ignore[arg-type]
    )


async def _gather(
    source: SessionWindow, window: TimeWindow | None, *, now: datetime = _NOW
) -> tuple[TimeWindow | None, list[Candidate]]:
    return await source.gather(window, now=now, session_id=_CURRENT, deadline=_far_deadline())


def _far_deadline() -> float:
    return time.monotonic() + _ROOMY_S


def _with_first_day(span: SessionSpan, first_day: str) -> SessionSpan:
    return SessionSpan(
        session_id=span.session_id,
        started=span.started,
        ended=span.ended,
        first_utterance=span.first_utterance,
        first_day=first_day,
    )


# -- dated windows ----------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        pytest.param("what did we talk about yesterday", id="yesterday"),
        pytest.param("what did I say on Tuesday", id="weekday"),
        pytest.param("what were we planning last week", id="last-week"),
        pytest.param("what did we discuss last night", id="last-night"),
        pytest.param("what did we cover this morning", id="this-morning"),
    ],
)
async def test_a_dated_window_serves_the_notes_of_the_sessions_the_log_names(
    text: str, executor: ThreadPoolExecutor
) -> None:
    window = parse_window(text, now=_NOW, tz=UTC)
    assert window is not None and window.start is not None and window.end is not None
    newer = _span("newer", window.start + timedelta(minutes=30), window.start + timedelta(hours=1))
    older = _span(
        "older", window.start + timedelta(minutes=5), window.start + timedelta(minutes=20)
    )
    log = FakeLog([newer, older])
    sidecar = FakeSidecar([_row(older), _row(newer)])

    returned, candidates = await _gather(_window_source(log, sidecar, executor), window)

    assert returned == window
    assert log.span_calls == [
        {
            "start": window.start,
            "end": window.end,
            "origins": _ORIGINS,
            "exclude_session_id": _CURRENT,
            "limit": SESSION_WINDOW_K,
        }
    ]
    assert [c.source.path for c in candidates] == [_row(newer).path, _row(older).path]
    assert [c.ranks for c in candidates] == [{NOTE_WINDOW_POOL: 1}, {NOTE_WINDOW_POOL: 2}]
    for candidate, span in zip(candidates, (newer, older), strict=True):
        assert candidate.kind == "note"
        assert (candidate.span_start, candidate.span_end) == (span.started, span.ended)
        assert candidate.when == span.ended


@pytest.mark.asyncio
async def test_asks_the_sidecar_once_for_every_session_stem(executor: ThreadPoolExecutor) -> None:
    window = parse_window("yesterday", now=_NOW, tz=UTC)
    assert window is not None and window.start is not None
    spans = [
        _span(
            f"s{n}",
            window.start + timedelta(hours=n),
            window.start + timedelta(hours=n, minutes=30),
        )
        for n in (3, 2, 1)
    ]
    sidecar = FakeSidecar([_row(span) for span in spans])

    await _gather(_window_source(FakeLog(spans), sidecar, executor), window)

    assert sidecar.calls == [tuple(_stem(span) for span in spans)]


@pytest.mark.asyncio
async def test_serves_at_most_k_notes(executor: ThreadPoolExecutor) -> None:
    window = parse_window("last week", now=_NOW, tz=UTC)
    assert window is not None and window.start is not None
    spans = [
        _span(
            f"s{n}", window.start + timedelta(hours=10 - n), window.start + timedelta(hours=11 - n)
        )
        for n in range(SESSION_WINDOW_K + 2)
    ]
    sidecar = FakeSidecar([_row(span) for span in spans])

    _, candidates = await _gather(_window_source(FakeLog(spans), sidecar, executor), window)

    assert len(candidates) == SESSION_WINDOW_K


@pytest.mark.asyncio
async def test_a_session_without_a_completed_note_is_skipped(executor: ThreadPoolExecutor) -> None:
    window = parse_window("yesterday", now=_NOW, tz=UTC)
    assert window is not None and window.start is not None
    noted = _span("noted", window.start + timedelta(hours=9), window.start + timedelta(hours=10))
    bare = _span("bare", window.start + timedelta(hours=11), window.start + timedelta(hours=12))
    sidecar = FakeSidecar([_row(noted)])

    _, candidates = await _gather(_window_source(FakeLog([bare, noted]), sidecar, executor), window)

    assert [c.source.path for c in candidates] == [_row(noted).path]
    assert candidates[0].ranks == {NOTE_WINDOW_POOL: 1}


@pytest.mark.asyncio
async def test_no_window_reads_nothing(executor: ThreadPoolExecutor) -> None:
    log = FakeLog([_span("s", _NOW - timedelta(hours=2), _NOW - timedelta(hours=1))])
    sidecar = FakeSidecar()

    returned, candidates = await _gather(_window_source(log, sidecar, executor), None)

    assert (returned, candidates) == (None, [])
    assert log.span_calls == [] and log.previous_calls == [] and sidecar.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("zone_name", "offset"),
    [
        pytest.param("Asia/Kolkata", timedelta(hours=5, minutes=30), id="ahead-of-utc"),
        pytest.param("America/New_York", timedelta(hours=-5), id="behind-utc"),
    ],
)
async def test_an_evening_session_is_inside_last_night_and_outside_this_morning(
    zone_name: str,
    offset: timedelta,
    executor: ThreadPoolExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MIST_TIMEZONE", zone_name)
    config = MemoryConfig.from_env()
    zone = config.tz
    assert config.tz_name == zone_name
    now = datetime(2026, 11, 27, 9, 0, tzinfo=zone)
    assert now.utcoffset() == offset
    last_night = parse_window("last night", now=now, tz=zone)
    this_morning = parse_window("this morning", now=now, tz=zone)
    assert last_night is not None and this_morning is not None
    evening = _span(
        "evening",
        datetime(2026, 11, 26, 21, 0, tzinfo=zone),
        datetime(2026, 11, 26, 23, 30, tzinfo=zone),
    )
    _, (session_note,) = await _gather(
        _window_source(FakeLog([evening]), FakeSidecar([_row(evening)]), executor),
        last_night,
        now=now,
    )
    # A note from earlier this morning that the content pools rank first.
    morning_note = Candidate(
        kind="note",
        item_id="/vault/notes/breakfast.md#(file)",
        text="Breakfast plans",
        when=now - timedelta(hours=1),
        source=NoteSource(path="/vault/notes/breakfast.md", heading=None, authored_by="mist"),
        ranks={NOTE_VECTOR_POOL: 1},
    )
    fused = fuse([morning_note, session_note])

    in_last_night = order_candidates(fused, None, now=now, window=last_night)
    in_this_morning = order_candidates(fused, None, now=now, window=this_morning)

    assert [s.candidate for s in in_last_night] == [session_note, morning_note]
    assert in_last_night[0].time_term == 1.0
    assert [s.candidate for s in in_this_morning] == [morning_note, session_note]
    assert in_this_morning[1].time_term == 0.0


# -- "last time" ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_last_time_with_a_completed_note_is_bounded_by_that_session(
    executor: ThreadPoolExecutor,
) -> None:
    window = parse_window("what did we say last time", now=_NOW, tz=UTC)
    assert window is not None and window.previous_conversation
    previous = _span("previous", _NOW - timedelta(days=2, hours=3), _NOW - timedelta(days=2))
    log = FakeLog(previous=previous)

    returned, candidates = await _gather(
        _window_source(log, FakeSidecar([_row(previous)]), executor), window
    )

    assert returned is not None
    assert returned.previous_conversation and returned.phrase == window.phrase
    assert returned.start == previous.started
    assert returned.end is not None and previous.ended < returned.end
    assert returned.contains(previous.ended)
    assert log.previous_calls == [
        {"before": _NOW, "origins": _ORIGINS, "exclude_session_id": _CURRENT}
    ]
    assert [c.source.path for c in candidates] == [_row(previous).path]
    ordered = order_candidates(fuse(candidates), None, now=_NOW, window=returned)
    assert ordered[0].window_applied and ordered[0].time_term == 1.0


@pytest.mark.asyncio
async def test_last_time_bounds_a_single_turn_session(executor: ThreadPoolExecutor) -> None:
    window = parse_window("last time", now=_NOW, tz=UTC)
    instant = _NOW - timedelta(days=1)
    previous = _span("previous", instant, instant)

    returned, _ = await _gather(
        _window_source(FakeLog(previous=previous), FakeSidecar([_row(previous)]), executor),
        window,
    )

    assert returned is not None and returned.start == instant and returned.contains(instant)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "previous",
    [
        pytest.param(None, id="no-previous-session"),
        pytest.param(
            _span("unnoted", _NOW - timedelta(days=1, hours=1), _NOW - timedelta(days=1)),
            id="previous-session-without-a-note",
        ),
    ],
)
async def test_last_time_without_a_note_stays_unbounded_and_orders_by_recency(
    previous: SessionSpan | None, executor: ThreadPoolExecutor
) -> None:
    window = parse_window("last time", now=_NOW, tz=UTC)

    returned, candidates = await _gather(
        _window_source(FakeLog(previous=previous), FakeSidecar(), executor), window
    )

    assert returned == window and candidates == []
    recent = Candidate(
        kind="note",
        item_id="/vault/notes/a.md#(file)",
        text="a",
        when=_NOW - timedelta(hours=1),
        source=NoteSource(path="/vault/notes/a.md", heading=None, authored_by="mist"),
        ranks={NOTE_VECTOR_POOL: 2},
    )
    ordered = order_candidates(fuse([recent]), None, now=_NOW, window=returned)
    assert not ordered[0].window_applied


# -- what is never served ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_current_session_is_never_returned(executor: ThreadPoolExecutor) -> None:
    window = parse_window("this morning", now=_NOW, tz=UTC)
    assert window is not None and window.start is not None
    current = _span(_CURRENT, window.start + timedelta(hours=1), window.start + timedelta(hours=2))
    other = _span("other", window.start, window.start + timedelta(minutes=30))
    # A log that ignores the exclusion: the window still leaves the current session out.
    log = FakeLog([current, other])

    _, candidates = await _gather(
        _window_source(log, FakeSidecar([_row(current), _row(other)]), executor), window
    )

    assert [c.source.path for c in candidates] == [_row(other).path]


@pytest.mark.asyncio
async def test_last_time_never_names_the_current_session(executor: ThreadPoolExecutor) -> None:
    window = parse_window("last time", now=_NOW, tz=UTC)
    current = _span(_CURRENT, _NOW - timedelta(hours=1), _NOW)

    returned, candidates = await _gather(
        _window_source(FakeLog(previous=current), FakeSidecar([_row(current)]), executor), window
    )

    assert returned == window and candidates == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "legacy",
    [
        pytest.param("/vault/sessions/{stem}.md", id="absolute"),
        pytest.param("sessions/{stem}.md", id="vault-relative"),
    ],
)
async def test_legacy_note_paths_drop_a_note(legacy: str, executor: ThreadPoolExecutor) -> None:
    window = parse_window("yesterday", now=_NOW, tz=UTC)
    assert window is not None and window.start is not None
    retired = _span("retired", window.start + timedelta(hours=8), window.start + timedelta(hours=9))
    kept = _span("kept", window.start + timedelta(hours=6), window.start + timedelta(hours=7))
    source = _window_source(
        FakeLog([retired, kept]),
        FakeSidecar([_row(retired), _row(kept)]),
        executor,
        legacy_note_paths=frozenset({legacy.format(stem=_stem(retired))}),
    )

    _, candidates = await _gather(source, window)

    assert [c.source.path for c in candidates] == [_row(kept).path]


@pytest.mark.asyncio
async def test_a_rejected_note_is_never_served(executor: ThreadPoolExecutor) -> None:
    window = parse_window("yesterday", now=_NOW, tz=UTC)
    assert window is not None and window.start is not None
    span = _span("s", window.start + timedelta(hours=8), window.start + timedelta(hours=9))

    _, candidates = await _gather(
        _window_source(
            FakeLog([span]), FakeSidecar([_row(span, authored_by="user-rejected")]), executor
        ),
        window,
    )

    assert candidates == []


# -- the text ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_text_is_the_title_and_the_context_on_one_line(executor: ThreadPoolExecutor) -> None:
    window = parse_window("yesterday", now=_NOW, tz=UTC)
    assert window is not None and window.start is not None
    span = _span("s", window.start + timedelta(hours=8), window.start + timedelta(hours=9))
    row = _row(
        span,
        title="Garden beds",
        context="We chose raised beds.\n\nNext time:  pick the  soil.",
    )

    _, (candidate,) = await _gather(
        _window_source(FakeLog([span]), FakeSidecar([row]), executor), window
    )

    assert candidate.text == "Garden beds. We chose raised beds. Next time: pick the soil."
    assert candidate.source == NoteSource(path=row.path, heading=None, authored_by="mist")


@pytest.mark.asyncio
async def test_text_is_cut_at_600_characters_on_a_word_break(
    executor: ThreadPoolExecutor,
) -> None:
    window = parse_window("yesterday", now=_NOW, tz=UTC)
    assert window is not None and window.start is not None
    span = _span("s", window.start + timedelta(hours=8), window.start + timedelta(hours=9))
    context = " ".join(f"word{n:03d}" for n in range(200))  # 1599 characters
    row = _row(span, title="Long talk", context=context)

    _, (candidate,) = await _gather(
        _window_source(FakeLog([span]), FakeSidecar([row]), executor), window
    )

    full = f"Long talk. {context}"
    assert len(candidate.text) <= 600
    assert full.startswith(candidate.text)
    assert full[len(candidate.text)] == " "
    assert len(candidate.text) > 590


# -- failures ---------------------------------------------------------------------------------


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and r.name == "backend.memory.sources"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["yesterday", "last time"])
async def test_a_log_error_gives_no_candidates_and_one_warning(
    text: str, executor: ThreadPoolExecutor, caplog: pytest.LogCaptureFixture
) -> None:
    window = parse_window(text, now=_NOW, tz=UTC)
    log = FakeLog(error=sqlite3.OperationalError("database is locked"))

    with caplog.at_level(logging.WARNING, logger="backend.memory.sources"):
        returned, candidates = await _gather(_window_source(log, FakeSidecar(), executor), window)

    assert (returned, candidates) == (window, [])
    assert len(_warnings(caplog)) == 1


@pytest.mark.asyncio
async def test_a_sidecar_error_gives_no_candidates_and_one_warning(
    executor: ThreadPoolExecutor, caplog: pytest.LogCaptureFixture
) -> None:
    window = parse_window("yesterday", now=_NOW, tz=UTC)
    assert window is not None and window.start is not None
    span = _span("s", window.start + timedelta(hours=8), window.start + timedelta(hours=9))
    sidecar = FakeSidecar(error=SidecarIndexError("sidecar not initialized"))

    with caplog.at_level(logging.WARNING, logger="backend.memory.sources"):
        returned, candidates = await _gather(
            _window_source(FakeLog([span]), sidecar, executor), window
        )

    assert (returned, candidates) == (window, [])
    assert len(_warnings(caplog)) == 1


@pytest.mark.asyncio
async def test_no_sidecar_read_once_the_deadline_has_passed(executor: ThreadPoolExecutor) -> None:
    window = parse_window("yesterday", now=_NOW, tz=UTC)
    assert window is not None and window.start is not None
    span = _span("s", window.start + timedelta(hours=8), window.start + timedelta(hours=9))
    sidecar = FakeSidecar([_row(span)])
    source = _window_source(FakeLog([span]), sidecar, executor, clock=lambda: 100.0)

    returned, candidates = await source.gather(window, now=_NOW, session_id=_CURRENT, deadline=50.0)

    assert (returned, candidates) == (window, [])
    assert sidecar.calls == []


@pytest.mark.asyncio
async def test_a_path_that_cannot_be_derived_skips_that_session(
    executor: ThreadPoolExecutor,
) -> None:
    window = parse_window("yesterday", now=_NOW, tz=UTC)
    assert window is not None and window.start is not None
    good = _span("good", window.start + timedelta(hours=8), window.start + timedelta(hours=9))
    bad = _with_first_day(
        _span("bad", window.start + timedelta(hours=10), window.start + timedelta(hours=11)), ""
    )

    def path_for(session_id: str, first_utterance: str, date: str) -> str:
        if not date:
            raise ValueError("session_date must match YYYY-MM-DD")
        return _path_for(session_id, first_utterance, date)

    source = SessionWindow(
        FakeLog([bad, good]),
        FakeSidecar([_row(good)]),  # type: ignore[arg-type]
        note_path_for=path_for,
        origins=_ORIGINS,
        executor=executor,
    )

    _, candidates = await _gather(source, window)

    assert [c.source.path for c in candidates] == [_row(good).path]


# -- the link: event store row -> note path -> sidecar ----------------------------------------


@pytest_asyncio.fixture
async def vault_writer(tmp_path: Path):
    writer = VaultWriter(
        VaultConfig(
            enabled=True,
            root=str(tmp_path / "vault"),
            default_user_id="user",
            git_auto_init=False,
            session_soft_cap_turns=20,
            session_soft_cap_tokens=6000,
            writer_queue_max_depth=100,
        )
    )
    await writer.start()
    yield writer
    await writer.stop()


@pytest.fixture
def sidecar(tmp_path: Path) -> Iterator[VaultSidecarIndex]:
    index = VaultSidecarIndex(
        SidecarIndexConfig(
            enabled=True,
            db_path=str(tmp_path / "sidecar.db"),
            embedding_dimension=384,
            heading_context_weight=0.3,
            chunk_max_chars=6000,
            rebuild_on_startup=False,
        ),
        FakeEmbeddingGenerator(dimension=384),
    )
    index.initialize()
    yield index
    index.close()


@pytest.fixture
def store(tmp_path: Path) -> Iterator[EventStore]:
    events = EventStore(db_path=str(tmp_path / "events.db"))
    events.initialize()
    yield events
    events.close()


def _handler_path(writer: VaultWriter):
    """`ConversationHandler.derive_session_note_path` bound to a handler holding `writer`.

    The method reads only the handler's vault writer, so a namespace with that one attribute
    stands in for a handler built with every collaborator.
    """
    handler = SimpleNamespace(_vault_writer=writer)

    def derive(session_id: str, first_utterance: str, date: str) -> str | None:
        return ConversationHandler.derive_session_note_path(
            handler,  # type: ignore[arg-type]
            session_id,
            first_utterance,
            date,
        )

    return derive


async def _record_and_note(
    store: EventStore, writer: VaultWriter, sidecar: VaultSidecarIndex
) -> str:
    """Log a two-turn session late on 26 November and write and index its note."""
    session_id = "chat-7f3a"
    store.start_session(session_id, input_modality="text", origin="real")
    for index, (stamp, words) in enumerate(
        (
            (datetime(2026, 11, 26, 21, 0, tzinfo=UTC), "Let us plan the garden beds"),
            (datetime(2026, 11, 26, 21, 40, tzinfo=UTC), "and the compost bin"),
        )
    ):
        store.append_turn(
            ConversationTurnEvent(
                session_id=session_id,
                turn_index=index,
                timestamp=stamp,
                user_utterance=words,
                system_response="ok",
            )
        )
    first = store.get_turns(session_id)[0]
    path = _handler_path(writer)(session_id, first["user_utterance"], str(first["timestamp"])[:10])
    assert path is not None
    synthesis = SessionSynthesis(
        title="Garden planning",
        body=(
            "### What Was Accomplished\n- Chose raised beds\n\n"
            "### Context for Next Session\nRaj wants to order soil before the weekend.\n"
        ),
    )
    written = await writer.write_session_note(path, synthesis)
    frontmatter, body = parse_frontmatter(Path(written).read_text(encoding="utf-8"))
    sidecar.upsert_file(written, body, int(Path(written).stat().st_mtime), frontmatter)
    return written


@pytest.mark.asyncio
async def test_finds_the_note_written_at_the_handler_path_from_the_event_store_row(
    store: EventStore,
    vault_writer: VaultWriter,
    sidecar: VaultSidecarIndex,
    executor: ThreadPoolExecutor,
) -> None:
    written = await _record_and_note(store, vault_writer, sidecar)
    source = SessionWindow(
        store,
        sidecar,
        note_path_for=_handler_path(vault_writer),
        origins=_ORIGINS,
        executor=executor,
    )

    _, candidates = await source.gather(
        parse_window("yesterday", now=_NOW, tz=UTC),
        now=_NOW,
        session_id=_CURRENT,
        deadline=_far_deadline(),
    )

    assert [c.source.path for c in candidates] == [written]
    assert candidates[0].text == "Garden planning. Raj wants to order soil before the weekend."
    assert candidates[0].span_start == datetime(2026, 11, 26, 21, 0, tzinfo=UTC)
    assert candidates[0].span_end == datetime(2026, 11, 26, 21, 40, tzinfo=UTC)


@pytest.mark.asyncio
async def test_finds_the_note_from_paths_derived_over_another_vault_root(
    store: EventStore,
    vault_writer: VaultWriter,
    sidecar: VaultSidecarIndex,
    executor: ThreadPoolExecutor,
    tmp_path: Path,
) -> None:
    written = await _record_and_note(store, vault_writer, sidecar)
    elsewhere = VaultWriter(
        VaultConfig(
            enabled=True,
            root=str(tmp_path / "copied-vault"),
            default_user_id="user",
            git_auto_init=False,
            session_soft_cap_turns=20,
            session_soft_cap_tokens=6000,
            writer_queue_max_depth=100,
        )
    )
    source = SessionWindow(
        store,
        sidecar,
        note_path_for=lambda sid, words, day: session_note_path(elsewhere, sid, words, day),
        origins=_ORIGINS,
        executor=executor,
    )

    _, candidates = await source.gather(
        parse_window("last night", now=_NOW, tz=UTC),
        now=_NOW,
        session_id=_CURRENT,
        deadline=_far_deadline(),
    )

    assert [c.source.path for c in candidates] == [written]
