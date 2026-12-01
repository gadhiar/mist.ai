"""The candidate pools of the memory read path: three fact pools and two vault note pools.

The fetcher (T9) fuses and ranks what these return; nothing here decides currency, fusion or
order beyond each pool's own rank. Pools are produced here, in the read path, never inside a
store (ADR-010 Invariant 4, last clause).

- FactCandidates searches the derived fact index three ways (FTS, vector, entity anchors) and
  returns each fact once with every indexed version, because which version is offered depends
  on the turn's `now`, which T9 applies.
- VaultCandidates queries the vault sidecar on its read-only connection in match-any mode and
  returns one note Candidate per path, minus the notes the block must never show twice or at
  all. It also reads a note's whole text, every chunk of its path, on the same connection, for
  the fetcher's read-time suppression.
- SessionWindow serves the session notes of the conversations a dated phrase names, chosen by
  the sessions' times in the event store and found by their note paths.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import posixpath
import sqlite3
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import PurePosixPath
from typing import Protocol

from backend.errors import SidecarIndexError
from backend.event_store.models import SessionSpan
from backend.interfaces import SidecarIndexProtocol
from backend.vault.models import AuthoredBy
from backend.vault.sidecar_index import SessionNoteRow

from .fact_index import FactGroup, FactIndex
from .fts import query_tokens
from .models import Candidate, NoteSource, TimeWindow

logger = logging.getLogger(__name__)

FTS_POOL = "fts"
VECTOR_POOL = "vector"
ENTITY_POOL = "entity"
FACT_POOLS: tuple[str, ...] = (FTS_POOL, VECTOR_POOL, ENTITY_POOL)

NOTE_VECTOR_POOL = "note_vector"
NOTE_FTS_POOL = "note_fts"
# The session window's pool: session notes chosen by their sessions' times (`SessionWindow`).
NOTE_WINDOW_POOL = "note_window"

# Session notes the window serves for one turn, newest session first; a fixed size, as the
# fetcher's other pool sizes are.
SESSION_WINDOW_K = 3
# A window note's text is cut to this many characters, on a word break.
_SESSION_TEXT_CHARS = 600
# "last time" is bounded by the previous session's span; its end is exclusive, so the bound
# lies this far past the last turn.
_AFTER_LAST_TURN = timedelta(microseconds=1)

DEFAULT_FACT_POOL_SIZE = 20
DEFAULT_NOTE_K = 10

# Entity anchors read the query and this many of the most recent user turns (Design point 4:
# "the last two user utterances"), so a name the user just mentioned anchors a follow-up such
# as "where is it based?".
ANCHOR_TURNS = 2

# The heading part of a file-level chunk's item id. knowledge_retriever.py stamps this value
# for a heading-less chunk and conversation_handler.py maps it back to None, so a note id built
# here names the same chunk the legacy vault path names.
FILE_HEADING = "(file)"

# The note pool asks the sidecar for this many times `k` rows, so the notes it then drops
# (excluded paths, rejected notes) rarely leave it short; it asks again with a doubled count,
# up to `_MAX_FETCH_FACTOR` times `k`, only while it is short and the sidecar had more.
_FETCH_FACTOR = 2
_MAX_FETCH_FACTOR = 8


def note_item_id(path: str, heading: str | None) -> str:
    """The `item_id` of a vault chunk: its path and heading, `(file)` for a file-level chunk.

    The id must name one chunk across turns and across the legacy vault path, which keys a
    chunk by the same path and the same heading value (`FILE_HEADING` when there is none).
    """
    return f"{path}#{heading if heading is not None else FILE_HEADING}"


@dataclass(frozen=True, slots=True)
class FactHit:
    """One fact offered by the fact pools, before T9 picks the version current at `now`.

    Attributes:
        group: The fact with every indexed version (`FactGroup.versions`), as the first pool
            that returned it read it, in pool order fts, vector, entity. Its `matched` and
            `score` are that pool's; the versions are the same in every pool unless the
            refresher committed between two searches.
        ranks: The fact's 1-based rank in each pool that returned it, keyed by pool name
            (`fts`, `vector`, `entity`); a pool that did not return it is absent.
    """

    group: FactGroup
    ranks: Mapping[str, int]

    @property
    def fact_key(self) -> str:
        """The fact's identity, which T9 uses as the Candidate's `item_id`."""
        return self.group.fact_key


class FactCandidates:
    """The three fact pools of Design point 4, searched on the fact index's reader.

    `gather` returns a mapping from `fact_key` to FactHit, in order of first appearance across
    the pools (fts, then vector, then entity). Each FactHit carries the FactGroup with every
    version and the fact's rank in each pool. A fact appears once however many of its versions
    matched, and with all its versions, because currency is T9's: it filters the versions
    against the turn's `now` and offers the fact once, by the version current then, so a fact
    whose only matching version is past still surfaces its current version.

    The searches are synchronous SQLite reads; the fetcher runs `gather` on the
    `memory-index` executor. A database failure raises MemoryIndexError, which the fetcher
    degrades on.

    Args:
        index: The fact index; searches run on its read-only connection.
        fts_limit: Facts in the FTS pool (OR-mode query over text and names).
        vector_limit: Facts in the vector pool (KNN on the query embedding).
        entity_limit: Facts in the entity-anchored pool (a subject or object name occurs in
            the query or the recent user turns).

    Raises:
        ValueError: A pool size is not positive.
    """

    def __init__(
        self,
        index: FactIndex,
        *,
        fts_limit: int = DEFAULT_FACT_POOL_SIZE,
        vector_limit: int = DEFAULT_FACT_POOL_SIZE,
        entity_limit: int = DEFAULT_FACT_POOL_SIZE,
    ) -> None:
        for name, value in (
            ("fts_limit", fts_limit),
            ("vector_limit", vector_limit),
            ("entity_limit", entity_limit),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        self._index = index
        self._fts_limit = fts_limit
        self._vector_limit = vector_limit
        self._entity_limit = entity_limit

    def gather(
        self,
        query_text: str,
        query_embedding: Sequence[float],
        recent_user_turns: Sequence[str] = (),
    ) -> dict[str, FactHit]:
        """Search the three pools and merge them by `fact_key`.

        Args:
            query_text: The user's text for this turn.
            query_embedding: Its embedding, computed once by the fetcher and shared with the
                vault pool.
            recent_user_turns: Earlier user turns, oldest first; the last `ANCHOR_TURNS` of
                them join the query as entity-anchor texts.

        Returns:
            `fact_key` to FactHit, in order of first appearance across fts, vector, entity.

        Raises:
            MemoryIndexError: The index's database fails.
            ValueError: The embedding has the wrong dimension.
        """
        anchor_texts = [
            text
            for text in (query_text, *recent_user_turns[-ANCHOR_TURNS:])
            if text and text.strip()
        ]
        pools: tuple[tuple[str, list[FactGroup]], ...] = (
            (FTS_POOL, self._index.search_fts(query_text, limit=self._fts_limit)),
            (VECTOR_POOL, self._index.search_vector(query_embedding, limit=self._vector_limit)),
            (
                ENTITY_POOL,
                (
                    self._index.search_names(anchor_texts, limit=self._entity_limit)
                    if anchor_texts
                    else []
                ),
            ),
        )
        groups: dict[str, FactGroup] = {}
        ranks: dict[str, dict[str, int]] = {}
        for pool, found in pools:
            for rank, group in enumerate(found, start=1):
                groups.setdefault(group.fact_key, group)
                ranks.setdefault(group.fact_key, {})[pool] = rank
        return {key: FactHit(group=groups[key], ranks=ranks[key]) for key in groups}


class VaultCandidates:
    """The vault note pool: the sidecar's hybrid query, read-only and in match-any mode.

    The query runs on the sidecar's read-only WAL connection (`query_hybrid_readonly`), so a
    turn never waits behind the file watcher's reindex, and in `match="any"` so one query word
    absent from every note does not empty the lexical leg.

    The sidecar returns chunks; the pool yields one `note` Candidate per note path, so one note
    holds one shortlist slot. The candidate is the path's first kept chunk in the sidecar's
    order (its text, item id and heading), and its ranks are the sidecar's own per-leg ranks,
    as two pools: `note_vector` (`vector_rank`) and `note_fts` (`fts_rank`), each the best over
    the path's kept chunks, with a leg that missed every chunk omitted. The sidecar's single
    fused RRF rank is not used: ranking.py fuses every pool with RRF, so a note carrying one
    fused rank would get half the pool count a fact gets and could never collect the agreement
    bonus of two legs. The ranks are the sidecar's as returned, so a dropped note, or a chunk
    folded into its note, leaves a gap in them rather than promoting the next one. The note
    view is N0, the chunk's content, so a note candidate has no `view_text`.

    The lexical leg gets the query's content words only (`fts.query_tokens`, the tokens the
    fact pool's FTS query uses): under OR, a stopword such as "the" matches nearly every note
    and would hand an unrelated note the best FTS rank. The vector leg still embeds the full
    query, which the fetcher passes in.

    `item_id` is `note_item_id(path, heading)`, `(file)` standing for the heading of a
    file-level chunk, while `NoteSource.heading` stays None for such a chunk. `authored_by` is
    read from the frontmatter the sidecar stores with each chunk.

    `when`, the time recency is measured from, is the frontmatter `last_updated`. MIST writes
    it as a date (writer.py, `last_updated=today`), read as midnight in the configured zone
    with `when_is_day` set, so the block names the day and no part of it; a naive datetime is
    read in that zone and an aware one as given. Without a readable `last_updated`, `when` is
    the file mtime the sidecar stored at indexing, in UTC.

    Dropped before the pool is cut to `k`:

    - a note whose `authored_by` is `user-rejected`, the terminal state of a note the user
      deleted or marked invalid (ADR-010): it must never surface;
    - the user profile, which the handler always injects already;
    - rendered episode notes and legacy session notes whose conversation has episodes, passed
      in as path sets (Phase B fills them), because the episode itself is a candidate.

    Paths are compared exactly, after both sides are made vault-relative POSIX paths: the
    sidecar stores whatever path the file watcher or the rebuild built under the vault root,
    while a caller may pass a path relative to the root or under it. A path under neither the
    root as configured nor its absolute form is taken as already vault-relative.

    Args:
        sidecar: The vault sidecar index, initialized.
        vault_root: The vault root the sidecar's paths were built under (`VaultConfig.root`).
        tz: Zone a date-only or naive `last_updated` is read in (`MemoryConfig.tz`).
        k: Notes in the pool.

    Raises:
        ValueError: `k` is not positive.
    """

    def __init__(
        self,
        sidecar: SidecarIndexProtocol,
        *,
        vault_root: str | os.PathLike[str],
        tz: tzinfo,
        k: int = DEFAULT_NOTE_K,
    ) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        self._sidecar = sidecar
        self._paths = _VaultPaths.of(vault_root)
        self._tz = tz
        self._k = k

    async def gather(
        self,
        query_text: str,
        query_embedding: Sequence[float],
        *,
        profile_path: str | None = None,
        rendered_episode_paths: Collection[str] = frozenset(),
        legacy_note_paths: Collection[str] = frozenset(),
    ) -> list[Candidate]:
        """Query the sidecar and return up to `k` note Candidates, one per path, in its order.

        `k` counts paths, not chunks: a fetch whose kept chunks name fewer than `k` paths asks
        again for more rows, as it does when exclusions leave it short.

        Args:
            query_text: The user's text for this turn.
            query_embedding: Its embedding, computed once by the fetcher.
            profile_path: Path of the always-injected user profile, or None when there is none.
            rendered_episode_paths: Vault paths of rendered episode notes.
            legacy_note_paths: Vault paths of legacy session notes superseded by episodes.

        Returns:
            Note Candidates, at most `k` and one per path, ordered by each path's first chunk
            in the sidecar's order (best fused RRF first).

        Raises:
            SidecarIndexError: The sidecar is not initialized or its database fails.
        """
        named = (profile_path, *rendered_episode_paths, *legacy_note_paths)
        excluded = frozenset(self._paths.relative(path) for path in named if path)
        embedding = list(query_embedding)
        lexical_text = " ".join(query_tokens(query_text))
        fetch = self._k * _FETCH_FACTOR
        while True:
            rows = await self._sidecar.query_hybrid_readonly(
                embedding, lexical_text, k=fetch, match="any"
            )
            chunks = ((str(row.get("path")), self._candidate(row, excluded)) for row in rows)
            kept = _one_per_path((path, c) for path, c in chunks if c is not None)
            if len(kept) >= self._k or len(rows) < fetch or fetch >= self._k * _MAX_FETCH_FACTOR:
                return kept[: self._k]
            fetch *= 2

    async def texts(self, paths: Collection[str]) -> dict[str, str]:
        """The whole indexed text of each note path, in one read-only sidecar read.

        Read-time suppression judges a note by all of its chunks, not only the one the pool
        returned (mist-read-path T21), and the fetcher asks once per fetch for every note in
        its shortlist.

        Args:
            paths: Note paths as the candidates carry them (`NoteSource.path`).

        Returns:
            Path to text for each path the sidecar holds.

        Raises:
            SidecarIndexError: The sidecar is not initialized or its database fails.
        """
        return await self._sidecar.path_texts_readonly(list(paths))

    def _candidate(self, row: Mapping[str, object], excluded: frozenset[str]) -> Candidate | None:
        """The Candidate of one sidecar row, or None when the row is dropped."""
        path = str(row.get("path") or "")
        content = str(row.get("content") or "")
        if not path or not content.strip() or self._paths.relative(path) in excluded:
            return None
        frontmatter = _frontmatter(row.get("frontmatter"))
        authored_by = _authored_by(frontmatter)
        if authored_by == AuthoredBy.USER_REJECTED.value:
            return None
        ranks: dict[str, int] = {}
        vector_rank = row.get("vector_rank")
        fts_rank = row.get("fts_rank")
        if isinstance(vector_rank, int):
            ranks[NOTE_VECTOR_POOL] = vector_rank
        if isinstance(fts_rank, int):
            ranks[NOTE_FTS_POOL] = fts_rank
        if not ranks:
            return None
        raw_heading = row.get("heading")
        heading = str(raw_heading) if raw_heading is not None else None
        when, when_is_day = _note_when(frontmatter, row.get("mtime"), self._tz)
        return Candidate(
            kind="note",
            item_id=note_item_id(path, heading),
            text=content,
            when=when,
            source=NoteSource(path=path, heading=heading, authored_by=authored_by),
            ranks=ranks,
            when_is_day=when_is_day,
        )


def _one_per_path(chunks: Iterable[tuple[str, Candidate]]) -> list[Candidate]:
    """Collapse `(path, chunk candidate)` pairs, in the sidecar's order, to one per note path.

    A note stands for itself once, so its chunks do not take several shortlist slots. The
    candidate is the path's first chunk in the sidecar's order, which gives its text, item id,
    heading and time; each pool rank is the best (lowest) over the path's chunks, so a later
    chunk's vector hit is kept when the first chunk was found by FTS alone.
    """
    by_path: dict[str, Candidate] = {}
    for path, chunk in chunks:
        first = by_path.get(path)
        if first is None:
            by_path[path] = chunk
            continue
        ranks = dict(first.ranks)
        for pool, rank in chunk.ranks.items():
            ranks[pool] = min(ranks.get(pool, rank), rank)
        by_path[path] = replace(first, ranks=ranks)
    return list(by_path.values())


@dataclass(frozen=True, slots=True)
class _VaultPaths:
    """Turns a note path into its vault-relative POSIX form, for exact comparison.

    The configured root may be relative to the working directory (the file watcher and the
    rebuild join it as given), so a path is tried against the root as configured and against
    its absolute form.
    """

    roots: tuple[PurePosixPath, ...]

    @classmethod
    def of(cls, vault_root: str | os.PathLike[str]) -> _VaultPaths:
        configured = _posix(os.fspath(vault_root))
        absolute = _posix(os.path.abspath(os.fspath(vault_root)))
        return cls(tuple(dict.fromkeys((configured, absolute))))

    def relative(self, path: str) -> str:
        """`path` relative to the vault root, or `path` itself, normalized, when not under it."""
        posix = _posix(path)
        for root in self.roots:
            try:
                return posix.relative_to(root).as_posix()
            except ValueError:
                continue
        return posix.as_posix()


def _posix(path: str) -> PurePosixPath:
    """`path` with Windows separators turned to `/` and `.` and `..` segments resolved lexically."""
    return PurePosixPath(posixpath.normpath(path.replace("\\", "/")))


def _frontmatter(raw: object) -> Mapping[str, object] | None:
    """A chunk's stored frontmatter as a mapping, or None when absent or unreadable.

    The sidecar stores it as a JSON string (`frontmatter_json`). Malformed JSON or a non-object
    document reads as no frontmatter: the note is still a candidate, with no author and its
    mtime as its time.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            logger.debug("vault candidate frontmatter is not valid JSON; ignoring it")
            return None
    return raw if isinstance(raw, Mapping) else None


def _authored_by(frontmatter: Mapping[str, object] | None) -> str | None:
    """The frontmatter's `authored_by` string, or None when absent or not a string.

    A note without one is ranked with the default confidence of a MIST-written note.
    """
    if frontmatter is None:
        return None
    value = frontmatter.get("authored_by")
    return value if isinstance(value, str) else None


def _note_when(
    frontmatter: Mapping[str, object] | None, mtime: object, tz: tzinfo
) -> tuple[datetime | None, bool]:
    """The time a note's recency is measured from, and whether it names a day.

    The frontmatter `last_updated` first. A date (what MIST writes, naming the user's day, not
    UTC's) is that day's midnight in `tz`, flagged as a day: recency is measured from the
    midnight as before, while the block dates the note by the day alone instead of reading
    "early morning" off the midnight. A naive datetime is read in `tz`, an aware one as given;
    both are instants. The sidecar serializes YAML dates and datetimes with `str`, so a
    datetime may arrive with a space before the time, which `fromisoformat` accepts. Without a
    readable `last_updated`, the stored mtime (integer seconds) as a UTC instant; None when
    that is absent too. Only a date-only `last_updated` is flagged as a day.
    """
    raw = frontmatter.get("last_updated") if frontmatter is not None else None
    if isinstance(raw, str):
        text = raw.strip()
        try:
            day = date.fromisoformat(text)
        except ValueError:
            day = None
        if day is not None:
            return datetime(day.year, day.month, day.day, tzinfo=tz), True
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            parsed = None
        if parsed is not None:
            return (parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=tz)), False
    if isinstance(mtime, int | float) and not isinstance(mtime, bool):
        return datetime.fromtimestamp(mtime, UTC), False
    return None, False


class SessionLog(Protocol):
    """The event store's session reads the session window needs; `EventStore` satisfies it."""

    def session_spans(
        self,
        start: datetime,
        end: datetime,
        *,
        origins: tuple[str, ...],
        exclude_session_id: str | None,
        limit: int,
    ) -> list[SessionSpan]:
        """Sessions with a turn in `[start, end)`, newest `ended` first, at most `limit`."""
        ...

    def previous_session(
        self, before: datetime, *, origins: tuple[str, ...], exclude_session_id: str | None
    ) -> SessionSpan | None:
        """The session whose last turn before `before` is the latest, or None."""
        ...


class SessionWindow:
    """Session notes for the conversations a dated phrase names, chosen by their real times.

    "Yesterday", "last night" or "on Tuesday" name conversations, and MIST already writes a
    summary of each one, its session note. The event store holds each session's exact times,
    so the window asks it which sessions have a turn inside the turn's `TimeWindow` (newest
    first, at most `SESSION_WINDOW_K`, without the current session), derives each one's note
    path with `note_path_for` from the session id, its first logged words and that turn's UTC
    day (the derivation startup catch-up relies on), and asks the sidecar for the completed
    notes among them by file name, in one read.

    Each note becomes one `note` Candidate in pool `note_window`, ranked by its session's
    place: its text is the title and the "Context for Next Session" section on one line, cut
    at `_SESSION_TEXT_CHARS` on a word break; `span_start` and `span_end` are the session's,
    so ranking's window term matches it on overlap; `when` is the session's end. A note in
    `legacy_note_paths` (its conversation has episodes) or written off by the user
    (`authored_by: user-rejected`) is left out.

    "last time" names the previous conversation. The window reads it with `previous_session`
    and, when it has a completed note, returns the window bounded by that session's span,
    keeping `previous_conversation`, with its note as the one candidate. Without a note the
    window stays unbounded, and ranking orders by recency as before.

    A failed read (`sqlite3.Error` from the log, `SidecarIndexError` from the sidecar) logs
    one WARNING and gives no candidates, so the fetch goes on without the window.

    Args:
        log: The session log, read on `executor`.
        sidecar: The vault sidecar; its read runs on the sidecar's own read worker.
        note_path_for: `(session_id, first_utterance, date) -> path or None`, the conversation
            handler's `derive_session_note_path` or `session_paths.session_note_path` over a
            `VaultWriter`; None when the vault is off.
        origins: Session origins to read, as the corrections log is read for suppression.
        executor: The fetcher's `memory-index` executor.
        legacy_note_paths: Session note paths superseded by episodes, compared by file name.
        clock: Monotonic seconds, the clock of `gather`'s `deadline`.

    Raises:
        ValueError: `origins` is empty.
    """

    def __init__(
        self,
        log: SessionLog,
        sidecar: SidecarIndexProtocol,
        *,
        note_path_for: Callable[[str, str, str], str | None],
        origins: tuple[str, ...],
        executor: Executor,
        legacy_note_paths: Collection[str] = frozenset(),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not origins:
            raise ValueError("origins must name at least one session origin")
        self._log = log
        self._sidecar = sidecar
        self._note_path_for = note_path_for
        self._origins = tuple(origins)
        self._executor = executor
        self._legacy_stems = frozenset(self._stem(path) for path in legacy_note_paths)
        self._clock = clock

    async def gather(
        self,
        window: TimeWindow | None,
        *,
        now: datetime,
        session_id: str,
        deadline: float,
    ) -> tuple[TimeWindow | None, list[Candidate]]:
        """The window to rank by and the session note candidates it names.

        Args:
            window: The turn's parsed window, or None when the turn names none.
            now: The turn's instant; "last time" is the session before it.
            session_id: The current session, never served.
            deadline: Monotonic seconds by `clock`; past it, the sidecar is not asked.

        Returns:
            The window, bounded when it was "last time" and that session has a completed note,
            else as given; and at most `SESSION_WINDOW_K` candidates of pool `note_window`.
        """
        if window is None:
            return None, []
        try:
            if window.start is None or window.end is None:
                if not window.previous_conversation:
                    return window, []
                return await self._previous(window, now, session_id, deadline)
            spans = await asyncio.get_running_loop().run_in_executor(
                self._executor,
                functools.partial(
                    self._log.session_spans,
                    window.start,
                    window.end,
                    origins=self._origins,
                    exclude_session_id=session_id,
                    limit=SESSION_WINDOW_K,
                ),
            )
            kept = [span for span in spans if span.session_id != session_id]
            return window, await self._candidates(kept[:SESSION_WINDOW_K], deadline)
        except (sqlite3.Error, SidecarIndexError) as exc:
            logger.warning(
                "memory session window skipped (%r): %s: %s",
                window.phrase,
                type(exc).__name__,
                exc,
            )
            return window, []

    async def _previous(
        self, window: TimeWindow, now: datetime, session_id: str, deadline: float
    ) -> tuple[TimeWindow, list[Candidate]]:
        """For "last time": bounded by the previous session's span when it has a completed note."""
        span = await asyncio.get_running_loop().run_in_executor(
            self._executor,
            functools.partial(
                self._log.previous_session,
                now,
                origins=self._origins,
                exclude_session_id=session_id,
            ),
        )
        if span is None or span.session_id == session_id:
            return window, []
        candidates = await self._candidates([span], deadline)
        if not candidates:
            return window, []
        bounded = replace(window, start=span.started, end=span.ended + _AFTER_LAST_TURN)
        return bounded, candidates

    async def _candidates(self, spans: Sequence[SessionSpan], deadline: float) -> list[Candidate]:
        """The completed notes of `spans`, one candidate each, in the spans' order."""
        by_stem: dict[str, SessionSpan] = {}
        for span in spans:
            try:
                path = self._note_path_for(span.session_id, span.first_utterance, span.first_day)
            except ValueError as exc:
                logger.debug("no note path for session %s: %s", span.session_id, exc)
                continue
            if path is None:
                continue
            stem = self._stem(path)
            if stem not in self._legacy_stems:
                by_stem.setdefault(stem, span)
        if not by_stem or self._clock() > deadline:
            return []
        rows: dict[str, SessionNoteRow] = {}
        for row in await self._sidecar.session_notes_readonly(list(by_stem)):
            rows.setdefault(row.stem, row)
        candidates: list[Candidate] = []
        for stem, span in by_stem.items():
            row = rows.get(stem)
            if row is None or row.authored_by == AuthoredBy.USER_REJECTED.value:
                continue
            text = self._text(row)
            if not text:
                continue
            candidates.append(
                Candidate(
                    kind="note",
                    item_id=note_item_id(row.path, None),
                    text=text,
                    when=span.ended,
                    source=NoteSource(path=row.path, heading=None, authored_by=row.authored_by),
                    ranks={NOTE_WINDOW_POOL: len(candidates) + 1},
                    span_start=span.started,
                    span_end=span.ended,
                )
            )
        return candidates

    @staticmethod
    def _text(row: SessionNoteRow) -> str:
        """The title and the context section on one line, cut on a word break."""
        title = " ".join(row.title.split())
        context = " ".join(row.context_text.split())
        if context == "(none)":  # what the synthesizer writes for an empty section
            context = ""
        if title and context and title[-1] not in ".!?:":
            title += "."
        text = " ".join(part for part in (title, context) if part)
        if len(text) <= _SESSION_TEXT_CHARS:
            return text
        cut = text.rfind(" ", 0, _SESSION_TEXT_CHARS + 1)
        return text[:cut] if cut > 0 else text[:_SESSION_TEXT_CHARS]

    @staticmethod
    def _stem(path: str) -> str:
        """A note path's file name without `.md`, whichever separator the path uses."""
        name = PurePosixPath(path.replace("\\", "/")).name
        return name[: -len(".md")] if name.endswith(".md") else name
