"""Vault sidecar index for semantic and lexical retrieval over vault notes.

Implements `SidecarIndexProtocol` from `backend.interfaces`. Backed by a
SQLite database with two virtual tables:

- `vault_chunks_fts`: FTS5 full-text index over note content and
  heading context (Crosley pattern -- frontmatter fields concatenated
  into the heading_context column with a lower BM25 weight).
- `vault_chunks_vec`: sqlite-vec `vec0` table for embedding-based
  nearest-neighbour retrieval.

Two-tier chunking per file:
- File-level chunk (heading=NULL): the full note body, truncated to
  `config.chunk_max_chars`. Provides coarse recall.
- Heading-block chunks (one per `##` heading): the block of content
  from the heading line to the next sibling-or-shallower heading or EOF.
  Provides pinpoint retrieval. The `## Provenance` section is skipped
  (boilerplate per ADR-010).

Retrieval methods:
- `query_vector`: embedding nearest-neighbour via vec0.
- `query_fts`: BM25 lexical search via FTS5.
- `query_hybrid`: Reciprocal Rank Fusion (RRF) merge of both.
- `query_hybrid_readonly`: the same merge, async, on a second read-only
  connection with its own `vault-sidecar-read` thread.
- `path_texts_readonly`: each named path's whole text, async, on that same
  connection and thread.

The database runs in WAL, so the read-only connection reads the last
committed snapshot while the writer holds a transaction: the memory read
path's per-turn reads never wait behind a filewatcher reindex. Every other
method is sync; async callers (filewatcher, ConversationHandler) route them
through `run_async`, the writer's single worker thread.
"""

import asyncio
import json
import logging
import re
import sqlite3
import struct
import time
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import sqlite_vec

from backend.errors import SidecarIndexError
from backend.interfaces import EmbeddingProvider
from backend.knowledge.config import SidecarIndexConfig

logger = logging.getLogger(__name__)

# Token splitter for FTS5 query construction. A "token" is a maximal run of
# characters that are NOT FTS5 syntax. We deliberately split on every character
# that FTS5 treats as a metacharacter or operator delimiter so that no
# metacharacter can ever leak into the MATCH expression unquoted:
#   "  '  (  )  *  :  .  -  +  ^  ?  and ASCII whitespace
# Everything else (letters, digits, `_`, and any non-ASCII/unicode letter) is a
# token character. Splitting on `.` `-` `+` etc. means a token like "C++" yields
# the bareword "C", and "type:session" yields "type" + "session" -- the real
# content words, each of which is then wrapped as an FTS5 string literal. This
# also neutralizes the bareword operators AND/OR/NOT/NEAR: once a word is wrapped
# in double quotes it is a string literal, not an operator (so "not sure" matches
# the literal words rather than invoking the NOT operator).
_FTS5_TOKEN_SPLIT = re.compile(r'[\s"\'()*:.\-+^?]+')

# SQLite's name for a private in-memory database, which has no file to open a
# second connection on and no WAL.
_MEMORY_PATH = ":memory:"

# Heading regex: one or more '#' followed by a space and heading text.
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

# The Provenance section is boilerplate; skip it during chunking.
_PROVENANCE_HEADING = "Provenance"

# Vault conventions docs and meta/ directories are loaded via ConventionsLoader
# (ADR-014). Indexing them would surface as noise in auto-inject when a query
# semantically matches schema content.
_EXCLUDED_FILENAMES = frozenset({"MIST.md", "CLAUDE.md"})
_EXCLUDED_PARENT_DIRS = frozenset({"meta"})

# Filename suffix for the C-pattern graph-derived user snapshot
# (users/<user_id>-graph-snapshot.md). This is a machine-owned derived cache
# written by VaultWriter.upsert_user_snapshot; indexing it would let it
# compete with the curated users/<user_id>.md in auto-inject retrieval, and
# (via the shared use in scripts/mist_admin vault-rebuild + filewatcher) would
# risk a derived-artifact re-ingestion loop. Suffix-matched (not exact) because
# the user_id stem is dynamic.
_GRAPH_SNAPSHOT_SUFFIX = "-graph-snapshot.md"
_GRAPH_SNAPSHOT_PARENT = "users"


def _is_excluded_from_indexing(path: str | Path) -> bool:
    """Return True if path should not be indexed by the sidecar.

    Vault conventions docs (MIST.md, CLAUDE.md) and meta/ files have
    dedicated load paths (ConventionsLoader) and would surface as noise
    if auto-injected. The C-pattern graph snapshot
    (users/<user_id>-graph-snapshot.md) is a machine-owned derived cache and
    is excluded so it never competes with the curated users/<user_id>.md.

    This function is shared by `upsert_file` (called for both the initial
    index and `mist_admin vault-rebuild`'s bulk sidecar reindex -- R1.3
    retired the separate graph-regeneration scope that used to call it too)
    and the filewatcher's live re-index; excluding the snapshot here covers
    both paths.

    Args:
        path: Vault-relative or absolute path to the note file.

    Returns:
        True if the path should be excluded from sidecar indexing.
    """
    p = Path(path) if not isinstance(path, Path) else path
    if p.name in _EXCLUDED_FILENAMES:
        return True
    if any(part in _EXCLUDED_PARENT_DIRS for part in p.parts):
        return True
    # Graph-derived user snapshot: suffix-match, gated on a `users` parent so a
    # legitimately-named note elsewhere (e.g. research/my-graph-snapshot.md) is
    # still indexable.
    if p.name.endswith(_GRAPH_SNAPSHOT_SUFFIX) and _GRAPH_SNAPSHOT_PARENT in p.parts:
        return True
    return False


MatchMode = Literal["all", "any"]
_MATCH_MODES: frozenset[str] = frozenset({"all", "any"})


def _check_match(match: str) -> None:
    """Refuse a match mode other than `"all"` or `"any"`.

    Any other string would silently fall back to one of the two joins, hiding a caller's typo.
    """
    if match not in _MATCH_MODES:
        raise ValueError(f"match must be 'all' or 'any', got {match!r}")


def _remove_orphan_wal_files(db_path: Path) -> None:
    """Delete the `-wal` and `-shm` of a database file that no longer exists.

    Call it only when `db_path` is missing. Such files belong to a deleted
    database: `mist_admin vault-rebuild` unlinks only the `.db`, and a backend
    still holding the old index open keeps its WAL and its shared-memory index
    on disk. Opening a new database at the same path would read them as its
    own, replaying the old file's frames into the new one, and the new
    database fails with a disk I/O error or an integrity failure. A database
    file that exists keeps its WAL, which may hold its latest commits.

    A process still holding the deleted file keeps its open handles and goes
    on serving the old index until it restarts.
    """
    for suffix in ("-wal", "-shm"):
        sibling = db_path.with_name(db_path.name + suffix)
        if sibling.exists():
            logger.warning(
                "sidecar: removing %s, left by a deleted database at %s", sibling, db_path
            )
            sibling.unlink(missing_ok=True)


def _quote_fts5(text: str, *, match: MatchMode = "all") -> str:
    """Build a robust FTS5 MATCH expression from arbitrary user text.

    Natural-language input routinely contains FTS5 metacharacters (`? " ' ( )
    * : . - + ^`) and bareword operators (`AND OR NOT NEAR`). Feeding such text
    to FTS5 verbatim raises `sqlite3.OperationalError: fts5: syntax error`
    (e.g. a trailing `?` on any question). This builder makes the MATCH
    expression robust to ANY input by:

    1. Tokenizing the text on FTS5 metacharacters and whitespace, dropping
       empty / punctuation-only fragments.
    2. Wrapping each surviving token as an FTS5 string literal -- double-quoted,
       with any embedded `"` doubled (the FTS5 escape for a literal quote).

    Because every token becomes a quoted string literal, bareword operators are
    treated as literal words, never as operators (a user typing "not sure" must
    not be parsed as the NOT operator). Tokens are space-joined, which FTS5
    evaluates as an implicit AND -- preserving the original builder's
    term-combination semantics (multi-word bareword queries were implicitly
    AND-ed). A query with no real tokens (e.g. "???") yields an empty string;
    `query_fts` treats an empty MATCH expression as "no lexical hits" rather
    than issuing it.

    `match="any"` joins the same quoted literals with `OR` instead. The memory
    read path asks for it because a recall query is a sentence: under the AND,
    one word that no note contains empties the lexical leg, while under the OR
    a note sharing any word is a candidate and bm25 ranks the notes sharing the
    most words first. The quoting is the same in both modes, so `OR` here is
    the only operator that can reach FTS5.

    Args:
        text: Raw user-supplied query text.
        match: `"all"` (implicit AND, the default) or `"any"` (OR).

    Returns:
        A MATCH expression of quoted string literals joined by spaces (`"all"`)
        or by ` OR ` (`"any"`), or the empty string if `text` contains no
        FTS5-indexable tokens.

    Raises:
        ValueError: `match` is neither `"all"` nor `"any"`.
    """
    _check_match(match)
    tokens = [tok for tok in _FTS5_TOKEN_SPLIT.split(text) if tok]
    if not tokens:
        return ""
    separator = " OR " if match == "any" else " "
    return separator.join(f'"{tok.replace(chr(34), chr(34) * 2)}"' for tok in tokens)


def _extract_heading_blocks(content: str) -> list[tuple[str, int, str]]:
    """Split note body into heading-block chunks.

    Each block spans from the heading line to the next heading of the same
    or shallower level (lower `#` count) or EOF.  The `## Provenance`
    section is skipped.

    Args:
        content: Full note body text.

    Returns:
        List of `(heading_text, heading_level, block_content)` tuples.
        `block_content` does NOT include the heading line itself.
    """
    matches = list(_HEADING_RE.finditer(content))
    if not matches:
        return []

    blocks: list[tuple[str, int, str]] = []
    for idx, match in enumerate(matches):
        level = len(match.group(1))
        heading_text = match.group(2).strip()

        if heading_text == _PROVENANCE_HEADING:
            continue

        # Block ends at the next heading of same or shallower depth, or EOF.
        block_start = match.end()
        block_end = len(content)
        for next_match in matches[idx + 1 :]:
            next_level = len(next_match.group(1))
            if next_level <= level:
                block_end = next_match.start()
                break

        block_text = content[block_start:block_end].strip()
        blocks.append((heading_text, level, block_text))

    return blocks


def _heading_context(
    heading: str | None,
    note_type: str | None,
    frontmatter: dict | None,
) -> str:
    """Build the heading_context string for BM25 scoring.

    Concatenates heading text, note_type, and top-3 frontmatter tags so that
    structured-field queries (e.g. "mist-session memory") score correctly
    on the heading_context column (weight 0.3) without polluting the main
    content column (weight 1.0).

    Args:
        heading: Heading text, or None for file-level chunks.
        note_type: Value of frontmatter `type` field, or None.
        frontmatter: Raw frontmatter dict, may be None.

    Returns:
        Space-joined context string. Empty string if all inputs are absent.
    """
    parts: list[str] = []
    if heading:
        parts.append(heading)
    if note_type:
        parts.append(note_type)
    if frontmatter:
        tags = frontmatter.get("tags", [])
        if isinstance(tags, list):
            parts.extend(str(t) for t in tags[:3])
    return " ".join(parts)


@dataclass(frozen=True, slots=True)
class SessionNoteRow:
    """A completed session note, as the memory read path's session window serves it.

    Attributes:
        path: The path as the index stores it, absolute or vault-relative as the file
            watcher or the rebuild joined it.
        stem: The file name without `.md` (`<date>-<slug>`), which is what the window matches.
        title: The frontmatter `title`, empty when it has none.
        context_text: The "Context for Next Session" chunk's content, empty when the note has
            no such section.
        authored_by: The frontmatter `authored_by`, None when absent, so the window can leave
            out a note the user rejected.
    """

    path: str
    stem: str
    title: str
    context_text: str
    authored_by: str | None


class VaultSidecarIndex:
    """SQLite-backed two-tier sidecar index for vault note retrieval.

    Lifecycle::

        idx = VaultSidecarIndex(config, embedding_provider)
        idx.initialize()          # creates / opens DB, emits DDL
        idx.upsert_file(...)      # index a note
        results = idx.query_hybrid(embedding, text, k=5)
        idx.close()               # release both connections

    Public methods are synchronous except `run_async`, `query_hybrid_readonly`
    and `path_texts_readonly`. Call the others from async code via `run_async`.

    Implements `SidecarIndexProtocol` from `backend.interfaces`.
    """

    def __init__(
        self,
        config: SidecarIndexConfig,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        """Store config and provider; do NOT open DB here.

        Args:
            config: Sidecar index configuration (db_path, dim, weights, etc.).
            embedding_provider: Satisfies `EmbeddingProvider` protocol.
        """
        self.config = config
        self._embeddings = embedding_provider
        self._conn: sqlite3.Connection | None = None
        # Dedicated single worker thread for async callers (filewatcher,
        # retriever). upsert_file embeds every chunk inside a sqlite
        # transaction -- run on the event loop it stalls heartbeats and
        # voice frames for tens to hundreds of ms per turn. max_workers=1
        # keeps sqlite access serialized.
        self._worker: ThreadPoolExecutor | None = None
        # Read-only second connection and its own single thread, for
        # `query_hybrid_readonly` and `path_texts_readonly`. The writer's
        # worker is shared with the filewatcher's `upsert_file`, which embeds
        # every chunk inside its write transaction, so a turn's query queued
        # there waits for the whole reindex. Under WAL this connection reads the last committed
        # snapshot instead. Both are opened by `initialize` and released by
        # `close`; the connection is used only on the read thread.
        self._reader: sqlite3.Connection | None = None
        self._read_worker: ThreadPoolExecutor | None = None

    def _ensure_worker(self) -> ThreadPoolExecutor:
        if self._worker is None:
            self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vault-sidecar")
        return self._worker

    def _ensure_read_worker(self) -> ThreadPoolExecutor:
        if self._read_worker is None:
            self._read_worker = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="vault-sidecar-read"
            )
        return self._read_worker

    async def run_async(self, fn, /, *args):
        """Run a sidecar operation on the dedicated single worker thread.

        Async callers MUST route every sidecar call through this so blocking
        embedding + sqlite work stays off the event loop and all DB access
        stays serialized on one thread. Sync callers without a running loop
        (CLI rebuild/reindex) keep calling methods directly.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._ensure_worker(), fn, *args)

    def warmup(self) -> None:
        """Eagerly load the embedding model (blocking; call off-loop).

        Without this the first vault event after startup lazy-loads a
        SentenceTransformer on whatever thread fires it.
        """
        self._embeddings.generate_embedding("warmup")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Open or create the SQLite database and emit schema DDL.

        Creates the parent directory if missing. Loads the sqlite-vec
        extension. If `config.rebuild_on_startup` is True, all four
        schema objects are dropped before re-creation.

        A file database is switched to WAL and gets a second, read-only
        connection for `query_hybrid_readonly`, so a reader never waits on
        the writer. When the database file is missing, any `-wal` and `-shm`
        left beside it are removed first (see `_remove_orphan_wal_files`). `:memory:` has neither: a private in-memory database has
        no second connection, and its read-only queries run on the writer.

        Idempotent: safe to call multiple times.

        Raises:
            SidecarIndexError: If the database cannot be opened, cannot use
                WAL, or the schema or the read connection cannot be created.
        """
        conn: sqlite3.Connection | None = None
        try:
            in_memory = self.config.db_path == _MEMORY_PATH
            db_path = Path(self.config.db_path)
            if not in_memory:
                db_path.parent.mkdir(parents=True, exist_ok=True)
                if not db_path.exists():
                    _remove_orphan_wal_files(db_path)

            # check_same_thread=False: the connection is opened on the
            # caller's thread (loop thread at server startup, main thread in
            # the CLI) but production access runs on the dedicated single
            # worker via run_async. Access is serialized -- never concurrent
            # across threads -- which is the contract sqlite actually needs.
            conn = sqlite3.connect(str(db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row

            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)

            if not in_memory:
                mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                if str(mode).lower() != "wal":
                    raise SidecarIndexError(
                        f"sidecar index at {db_path} cannot use WAL (journal mode {mode})"
                    )
                # Under WAL, NORMAL can lose the latest commits on power loss
                # but does not corrupt the file; the index is derived from the
                # vault and rebuildable.
                conn.execute("PRAGMA synchronous=NORMAL")

            if self.config.rebuild_on_startup:
                logger.info("rebuild_on_startup=True -- dropping sidecar schema before recreate")
                self._drop_schema(conn)

            self._create_schema(conn)
            reader = None if in_memory else self._open_reader(db_path)
        except SidecarIndexError:
            if conn is not None:
                conn.close()
            raise
        except (sqlite3.OperationalError, sqlite3.DatabaseError, OSError) as exc:
            if conn is not None:
                conn.close()
            raise SidecarIndexError(f"Failed to initialize sidecar index: {exc}") from exc
        self._close_reader()
        self._conn = conn
        self._reader = reader
        logger.info("VaultSidecarIndex initialized at %s", db_path)

    def _open_reader(self, db_path: Path) -> sqlite3.Connection:
        """Open the read-only connection the `*_readonly` reads run on.

        `mode=ro` makes a stray write fail instead of taking the write lock,
        and refuses to create a missing file. sqlite-vec is loaded because the
        vector leg queries the vec0 table.
        """
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        reader = sqlite3.connect(uri, uri=True, check_same_thread=False)
        try:
            reader.row_factory = sqlite3.Row
            reader.enable_load_extension(True)
            sqlite_vec.load(reader)
            reader.enable_load_extension(False)
        except (sqlite3.OperationalError, sqlite3.DatabaseError, OSError):
            reader.close()
            raise
        return reader

    def _close_reader(self) -> None:
        """Stop the read thread, then close the read connection.

        The thread is joined before the connection closes, so a query still
        running on it never sees its connection closed underneath it. The
        join waits at most for the one query in flight.
        """
        if self._read_worker is not None:
            self._read_worker.shutdown(wait=True)
            self._read_worker = None
        if self._reader is not None:
            try:
                self._reader.close()
            except sqlite3.OperationalError:
                pass
            finally:
                self._reader = None

    def close(self) -> None:
        """Close both connections and both worker threads. Idempotent."""
        self._close_reader()
        if self._worker is not None:
            self._worker.shutdown(wait=False)
            self._worker = None
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.OperationalError:
                pass
            finally:
                self._conn = None

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def upsert_file(
        self,
        path: str,
        content: str,
        mtime: int,
        frontmatter: dict | None = None,
    ) -> int:
        """Index or re-index all chunks for a vault note.

        Produces one file-level chunk (heading=NULL) and one chunk per
        `##...` heading block. The `## Provenance` section is skipped.
        Each chunk is embedded, upserted into `vault_chunks`, then
        mirrored to `vault_chunks_vec` and `vault_chunks_fts`.

        The entire operation runs inside a single transaction; failure
        rolls back all writes for this file.

        Args:
            path: Vault-relative or absolute path to the note file.
                  Used as the join key across all three tables.
            content: Full note body (after frontmatter has been stripped).
            mtime: Unix timestamp (integer seconds) of the file's mtime.
            frontmatter: Parsed frontmatter dict, or None.

        Returns:
            Number of chunks written (file-level + heading-block chunks).

        Raises:
            SidecarIndexError: On any database or embedding error.
        """
        self._require_connection()
        if _is_excluded_from_indexing(path):
            logger.debug("sidecar: skipping excluded path %s", path)
            return 0
        note_type = frontmatter.get("type") if frontmatter else None
        # PyYAML auto-converts ISO dates and datetimes to Python date/datetime
        # objects; default=str stringifies them to ISO-8601 so json.dumps can
        # serialize the frontmatter without round-trip loss. Other non-JSON
        # types fall back to repr() via str() too.
        frontmatter_json = json.dumps(frontmatter, default=str) if frontmatter else None
        dim = self.config.embedding_dimension
        now = int(time.time())

        # Build chunk list: (heading, heading_level, chunk_content)
        chunks: list[tuple[str | None, int | None, str]] = []

        # File-level chunk
        file_content = content[: self.config.chunk_max_chars]
        chunks.append((None, None, file_content))

        # Heading-block chunks
        for heading_text, heading_level, block_content in _extract_heading_blocks(content):
            block_content = block_content[: self.config.chunk_max_chars]
            chunks.append((heading_text, heading_level, block_content))

        try:
            with self._conn:  # type: ignore[union-attr]
                written = 0
                for heading, heading_level, chunk_content in chunks:
                    ctx = _heading_context(heading, note_type, frontmatter)
                    embedding = self._embeddings.generate_embedding(chunk_content)
                    packed = struct.pack(f"<{dim}f", *embedding)

                    chunk_id = self._upsert_chunk_row(
                        path=path,
                        heading=heading,
                        heading_level=heading_level,
                        content=chunk_content,
                        mtime=mtime,
                        frontmatter_json=frontmatter_json,
                        note_type=note_type,
                        created_at=now,
                    )

                    # Mirror to vec table: delete old entry, insert new.
                    self._conn.execute(  # type: ignore[union-attr]
                        "DELETE FROM vault_chunks_vec WHERE rowid = ?", (chunk_id,)
                    )
                    self._conn.execute(  # type: ignore[union-attr]
                        "INSERT INTO vault_chunks_vec(rowid, embedding) VALUES (?, ?)",
                        (chunk_id, packed),
                    )

                    # Mirror to FTS table: delete old, insert new.
                    self._conn.execute(  # type: ignore[union-attr]
                        "DELETE FROM vault_chunks_fts WHERE rowid = ?", (chunk_id,)
                    )
                    self._conn.execute(  # type: ignore[union-attr]
                        "INSERT INTO vault_chunks_fts(rowid, content, heading_context) VALUES (?, ?, ?)",
                        (chunk_id, chunk_content, ctx),
                    )
                    written += 1

        except (
            sqlite3.OperationalError,
            sqlite3.IntegrityError,
            struct.error,
            ValueError,
        ) as exc:
            raise SidecarIndexError(f"upsert_file failed for '{path}': {exc}") from exc

        return written

    def delete_path(self, path: str) -> int:
        """Remove all chunks for a vault note from all three tables.

        Args:
            path: Exact path value used when the chunks were indexed.

        Returns:
            Number of chunks deleted.

        Raises:
            SidecarIndexError: On database error.
        """
        self._require_connection()
        try:
            with self._conn:  # type: ignore[union-attr]
                rows = self._conn.execute(  # type: ignore[union-attr]
                    "SELECT chunk_id FROM vault_chunks WHERE path = ?", (path,)
                ).fetchall()
                count = len(rows)
                for row in rows:
                    cid = row[0]
                    self._conn.execute(  # type: ignore[union-attr]
                        "DELETE FROM vault_chunks_vec WHERE rowid = ?", (cid,)
                    )
                    self._conn.execute(  # type: ignore[union-attr]
                        "DELETE FROM vault_chunks_fts WHERE rowid = ?", (cid,)
                    )
                self._conn.execute(  # type: ignore[union-attr]
                    "DELETE FROM vault_chunks WHERE path = ?", (path,)
                )
            return count
        except (sqlite3.OperationalError, sqlite3.IntegrityError) as exc:
            raise SidecarIndexError(f"delete_path failed for '{path}': {exc}") from exc

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------

    def query_vector(self, embedding: list[float], k: int = 10) -> list[dict]:
        """Return top-k chunks by embedding similarity.

        Args:
            embedding: Query embedding (must match `config.embedding_dimension`).
            k: Maximum results to return.

        Returns:
            List of result dicts, each containing:
            ``{path, heading, content, frontmatter, note_type, score, distance, source,
            mtime}``. ``score`` is ``1.0 / (1.0 + distance)``. ``mtime`` is the
            file mtime (integer seconds) stored at indexing, which the memory
            read path falls back to for a note's recency. Empty list on empty
            index.

        Raises:
            SidecarIndexError: On database error.
        """
        self._require_connection()
        return self._vector_rows(self._conn, embedding, k)  # type: ignore[arg-type]

    def _vector_rows(self, conn: sqlite3.Connection, embedding: list[float], k: int) -> list[dict]:
        """`query_vector` on `conn`, the writer or the read-only connection."""
        dim = self.config.embedding_dimension
        try:
            packed = struct.pack(f"<{dim}f", *embedding)
        except struct.error as exc:
            raise SidecarIndexError(f"Failed to pack embedding: {exc}") from exc

        try:
            rows = conn.execute(
                """
                SELECT vc.path, vc.heading, vc.content, vc.frontmatter_json,
                       vc.note_type, distance, vc.mtime
                FROM vault_chunks_vec
                JOIN vault_chunks vc ON vc.chunk_id = vault_chunks_vec.rowid
                WHERE embedding MATCH ? AND k = ?
                ORDER BY distance
                """,
                (packed, k),
            ).fetchall()
        except (sqlite3.OperationalError, sqlite3.IntegrityError) as exc:
            raise SidecarIndexError(f"query_vector failed: {exc}") from exc

        return [
            {
                "path": row[0],
                "heading": row[1],
                "content": row[2],
                "frontmatter": row[3],
                "note_type": row[4],
                "score": 1.0 / (1.0 + row[5]),
                "distance": row[5],
                "source": "vector",
                "mtime": row[6],
            }
            for row in rows
        ]

    def query_fts(self, text: str, k: int = 10, match: MatchMode = "all") -> list[dict]:
        """Return top-k chunks by BM25 lexical relevance.

        FTS5 returns smaller (more-negative) BM25 scores for better matches.
        Results are returned with ``score = -bm25(...)`` so that higher is
        better, consistent with `query_vector`.

        The MATCH expression is built by `_quote_fts5`, which tokenizes `text`
        and wraps each token as a quoted FTS5 string literal -- robust to any
        natural-language punctuation/operators. A query with no indexable
        tokens (e.g. "???" or "") yields no lexical hits without touching the
        database. If the query somehow still produces an FTS5 error, an empty
        list is returned and a warning is logged.

        Args:
            text: User-supplied search query.
            k: Maximum results to return.
            match: `"all"` requires every token (implicit AND); `"any"` ORs
                them, so one token absent from every note does not empty the
                result (see `_quote_fts5`).

        Returns:
            List of result dicts with the same shape as `query_vector`,
            with ``source="fts"`` and ``distance=None``.

        Raises:
            SidecarIndexError: On unexpected database errors.
            ValueError: `match` is neither `"all"` nor `"any"`.
        """
        self._require_connection()
        return self._fts_rows(self._conn, text, k, match)  # type: ignore[arg-type]

    def _fts_rows(
        self, conn: sqlite3.Connection, text: str, k: int, match: MatchMode
    ) -> list[dict]:
        """`query_fts` on `conn`, the writer or the read-only connection."""
        safe_text = _quote_fts5(text, match=match)
        # No indexable tokens (e.g. an all-punctuation query like "???"): an
        # empty MATCH expression would itself be an FTS5 syntax error. Skip the
        # query entirely -- there are no lexical hits to find.
        if not safe_text:
            return []
        weight = self.config.heading_context_weight

        try:
            rows = conn.execute(
                """
                SELECT vc.path, vc.heading, vc.content, vc.frontmatter_json,
                       vc.note_type,
                       -bm25(vault_chunks_fts, 1.0, ?) as score,
                       vc.mtime
                FROM vault_chunks_fts
                JOIN vault_chunks vc ON vc.chunk_id = vault_chunks_fts.rowid
                WHERE vault_chunks_fts MATCH ?
                ORDER BY score DESC
                LIMIT ?
                """,
                (weight, safe_text, k),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            # FTS5 parse errors surface as OperationalError. Return empty list
            # so retrieval degrades gracefully when a query is malformed.
            logger.warning("query_fts: FTS5 error for query %r: %s", text, exc)
            return []
        except sqlite3.IntegrityError as exc:
            raise SidecarIndexError(f"query_fts failed: {exc}") from exc

        return [
            {
                "path": row[0],
                "heading": row[1],
                "content": row[2],
                "frontmatter": row[3],
                "note_type": row[4],
                "score": row[5],
                "distance": None,
                "source": "fts",
                "mtime": row[6],
            }
            for row in rows
        ]

    def query_hybrid(
        self,
        embedding: list[float],
        text: str,
        k: int = 10,
        rrf_k: int = 60,
        match: MatchMode = "all",
    ) -> list[dict]:
        """Return top-k chunks via Reciprocal Rank Fusion of vector + FTS.

        Runs both retrievers with ``k * 2`` candidates (overshoot for RRF
        quality), merges by summing per-result RRF contributions, and
        returns the top-k by combined RRF score.

        RRF score per rank: ``1.0 / (rrf_k + rank)`` where rank is 1-based.

        Args:
            embedding: Query embedding for the vector retriever.
            text: Query text for the FTS retriever.
            k: Final top-k to return.
            rrf_k: RRF constant (larger = flatter ranking curve).
            match: Token combination of the FTS leg, `"all"` (the default,
                which every existing caller relies on) or `"any"`, which the
                memory read path uses so a sentence-shaped query keeps the
                lexical hits of the words that do occur.

        Returns:
            List of result dicts with ``score=rrf_combined`` (the RRF ordering
            value), ``display_similarity`` (the distance-derived similarity,
            1/(1+distance) in (0, 1], for hits seen by the vector leg, None for
            FTS-only hits) for UI display,
            ``vector_rank``, ``fts_rank`` (None if absent from that list),
            ``sources`` list, and ``mtime`` as in `query_vector`. Empty if both
            retrievers return nothing.

        Raises:
            SidecarIndexError: On database error.
            ValueError: `match` is neither `"all"` nor `"any"`.
        """
        _check_match(match)
        self._require_connection()
        return self._hybrid(self._conn, embedding, text, k, rrf_k, match)  # type: ignore[arg-type]

    async def query_hybrid_readonly(
        self,
        embedding: list[float],
        text: str,
        k: int = 10,
        rrf_k: int = 60,
        match: MatchMode = "all",
    ) -> list[dict]:
        """`query_hybrid` on the read-only connection and the `vault-sidecar-read` thread.

        The writer's single worker also runs the filewatcher's `upsert_file`,
        which embeds every chunk inside its write transaction, so a query
        queued behind it waits for the whole reindex. Under WAL this
        connection reads the last committed snapshot while a write is open,
        so a turn's query returns without waiting; it does not see a write
        that has not committed yet. A `:memory:` index has no second
        connection, so its query runs on the writer's worker instead.

        Arguments and result are those of `query_hybrid`.

        Raises:
            SidecarIndexError: The index is not initialized or the database
                fails.
            ValueError: `match` is neither `"all"` nor `"any"`.
        """
        _check_match(match)
        self._require_connection()
        if self._reader is None:
            return await self.run_async(self.query_hybrid, embedding, text, k, rrf_k, match)
        reader = self._reader
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._ensure_read_worker(),
            self._hybrid_in_snapshot,
            reader,
            embedding,
            text,
            k,
            rrf_k,
            match,
        )

    async def path_texts_readonly(self, paths: Collection[str]) -> dict[str, str]:
        """Each path's whole indexed text, on the read-only connection and its read thread.

        The memory read path judges a note by every chunk of its path, not only the chunk a
        query returned, so a corrected name in another section still suppresses the note
        (mist-read-path T21). A path's text is its chunks' contents in chunk order (the
        file-level chunk, then the heading blocks as first indexed), joined by a blank line;
        each chunk is cut at `chunk_max_chars` as indexed. It runs where
        `query_hybrid_readonly` runs and for the same reason: a `:memory:` index has no
        second connection and reads on the writer's worker.

        Args:
            paths: The stored `path` values, as a query row carries them.

        Returns:
            Path to text, for each path the index holds; a path it does not hold is absent.

        Raises:
            SidecarIndexError: The index is not initialized or the database fails.
        """
        self._require_connection()
        wanted = list(dict.fromkeys(paths))
        if self._reader is None:
            return await self.run_async(self._path_texts, self._conn, wanted)
        reader = self._reader
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._ensure_read_worker(), self._path_texts, reader, wanted
        )

    def _path_texts(self, conn: sqlite3.Connection, paths: list[str]) -> dict[str, str]:
        """`path_texts_readonly`'s read, one statement and so one snapshot, on `conn`."""
        if not paths:
            return {}
        marks = ", ".join("?" * len(paths))
        try:
            rows = conn.execute(
                f"SELECT path, content FROM vault_chunks WHERE path IN ({marks}) "  # nosec B608
                "ORDER BY chunk_id",
                paths,
            ).fetchall()
        except sqlite3.Error as exc:
            raise SidecarIndexError(f"path_texts_readonly failed: {exc}") from exc
        chunks: dict[str, list[str]] = {}
        for row in rows:
            chunks.setdefault(row[0], []).append(row[1])
        return {path: "\n\n".join(parts) for path, parts in chunks.items()}

    async def session_notes_readonly(self, stems: Collection[str]) -> list[SessionNoteRow]:
        """The completed session notes whose file name is one of `stems`, in one read.

        The memory read path's session window derives each session's note path from the event
        store and asks for the notes here. It matches on the stored path's file name
        (`<date>-<slug>.md`), not the whole path, because the stored path is absolute or
        vault-relative as the file watcher or the rebuild joined it, and a caller deriving
        paths over another vault root still gets the same name. Only `mist-session` notes
        whose frontmatter `status` is `completed` are returned: an in-progress or skipped note
        has no summary to serve. It runs where `path_texts_readonly` runs, on the read-only
        connection and its read thread, or on the writer's worker for a `:memory:` index.

        Args:
            stems: File names without `.md`.

        Returns:
            One row per stored path that matches, in index order; the title and the "Context
            for Next Session" chunk come from that path's chunks.

        Raises:
            SidecarIndexError: The index is not initialized or the database fails.
        """
        self._require_connection()
        wanted = list(dict.fromkeys(stems))
        if not wanted:
            return []
        # The section `SessionSynthesizer` writes for picking a conversation back up.
        context_heading = "Context for Next Session"

        def read(conn: sqlite3.Connection) -> list[SessionNoteRow]:
            # LIKE narrows the rows by the name's tail; the exact name is compared below,
            # since LIKE ignores ASCII case and cannot tell `/` from `\` before the name.
            likes = " OR ".join(["path LIKE ? ESCAPE '\\'"] * len(wanted))
            patterns = [
                "%" + stem.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + ".md"
                for stem in wanted
            ]
            try:
                rows = conn.execute(
                    "SELECT path, heading, content, frontmatter_json FROM vault_chunks "  # nosec B608
                    "WHERE note_type = 'mist-session' AND (heading IS NULL OR heading = ?) "
                    f"AND ({likes}) ORDER BY chunk_id",
                    [context_heading, *patterns],
                ).fetchall()
            except sqlite3.Error as exc:
                raise SidecarIndexError(f"session_notes_readonly failed: {exc}") from exc
            names = set(wanted)
            found: dict[str, tuple[str, str | None, str]] = {}
            for path, heading, content, frontmatter_json in rows:
                name = re.split(r"[\\/]", path)[-1]
                if not name.endswith(".md") or name[: -len(".md")] not in names:
                    continue
                stem, stored_json, context = found.get(path, (name[: -len(".md")], None, ""))
                found[path] = (
                    stem,
                    stored_json or frontmatter_json,
                    content if heading is not None else context,
                )
            notes: list[SessionNoteRow] = []
            for path, (stem, frontmatter_json, context) in found.items():
                try:
                    frontmatter = json.loads(frontmatter_json) if frontmatter_json else {}
                except json.JSONDecodeError:
                    frontmatter = {}
                if not isinstance(frontmatter, dict) or frontmatter.get("status") != "completed":
                    continue
                title = frontmatter.get("title")
                authored_by = frontmatter.get("authored_by")
                notes.append(
                    SessionNoteRow(
                        path=path,
                        stem=stem,
                        title=title if isinstance(title, str) else "",
                        context_text=context,
                        authored_by=authored_by if isinstance(authored_by, str) else None,
                    )
                )
            return notes

        if self._reader is None:
            return await self.run_async(read, self._conn)
        reader = self._reader
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._ensure_read_worker(), read, reader)

    def _hybrid_in_snapshot(
        self,
        conn: sqlite3.Connection,
        embedding: list[float],
        text: str,
        k: int,
        rrf_k: int,
        match: MatchMode,
    ) -> list[dict]:
        """`_hybrid` inside one read transaction on the read-only connection.

        The two legs are separate statements; without the transaction a
        reindex committing between them could give one leg the old chunks and
        the other the new ones. A failure to begin or end the transaction is
        a SidecarIndexError like any other read failure, so the fetcher's
        MistError handling covers it.
        """
        try:
            conn.execute("BEGIN")
        except sqlite3.Error as exc:
            raise SidecarIndexError(f"query_hybrid_readonly failed: {exc}") from exc
        ended = False
        try:
            rows = self._hybrid(conn, embedding, text, k, rrf_k, match)
            try:
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                raise SidecarIndexError(f"query_hybrid_readonly failed: {exc}") from exc
            ended = True
            return rows
        finally:
            # A read transaction left open would pin the WAL snapshot this
            # connection reads, so the next query would not see new commits.
            if not ended and conn.in_transaction:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error as exc:
                    logger.warning("query_hybrid_readonly: rollback failed: %s", exc)

    def _hybrid(
        self,
        conn: sqlite3.Connection,
        embedding: list[float],
        text: str,
        k: int,
        rrf_k: int,
        match: MatchMode,
    ) -> list[dict]:
        """The RRF merge of `query_hybrid`, on `conn` (the writer or the reader)."""
        overshoot = k * 2
        vector_results = self._vector_rows(conn, embedding, overshoot)
        fts_results = self._fts_rows(conn, text, overshoot, match)

        # Keyed by (path, heading) -- heading may be None for file-level chunks.
        merged: dict[tuple[str, str | None], dict] = {}

        for rank, result in enumerate(vector_results, start=1):
            key = (result["path"], result["heading"])
            rrf = 1.0 / (rrf_k + rank)
            if key not in merged:
                merged[key] = {
                    "path": result["path"],
                    "heading": result["heading"],
                    "content": result["content"],
                    "frontmatter": result["frontmatter"],
                    "note_type": result["note_type"],
                    "mtime": result["mtime"],
                    "score": 0.0,
                    # display_similarity carries the distance-derived similarity
                    # (1/(1+distance), in (0, 1]) for UI display. Distinct from
                    # `score`, which is the RRF ordering value consumed
                    # downstream. The vector leg is the sole source of this
                    # score; FTS-only hits get None.
                    "display_similarity": result["score"],
                    "vector_rank": rank,
                    "fts_rank": None,
                    "sources": [],
                }
            merged[key]["score"] += rrf
            if "vector" not in merged[key]["sources"]:
                merged[key]["sources"].append("vector")

        for rank, result in enumerate(fts_results, start=1):
            key = (result["path"], result["heading"])
            rrf = 1.0 / (rrf_k + rank)
            if key not in merged:
                merged[key] = {
                    "path": result["path"],
                    "heading": result["heading"],
                    "content": result["content"],
                    "frontmatter": result["frontmatter"],
                    "note_type": result["note_type"],
                    "mtime": result["mtime"],
                    "score": 0.0,
                    # FTS-only hit: no vector score available. A chunk also seen
                    # by the vector leg keeps its score via the else-branch
                    # below, which only updates fts_rank and never touches
                    # display_similarity.
                    "display_similarity": None,
                    "vector_rank": None,
                    "fts_rank": rank,
                    "sources": [],
                }
            else:
                merged[key]["fts_rank"] = rank
            merged[key]["score"] += rrf
            if "fts" not in merged[key]["sources"]:
                merged[key]["sources"].append("fts")

        sorted_results = sorted(merged.values(), key=lambda r: r["score"], reverse=True)
        # Filter out empty-content rows before applying the limit so that the
        # returned list always satisfies the requested count. Without this, empty
        # heading-block chunks (headings with no body text) consume limit slots,
        # leaving the caller with fewer results than configured. The filter is
        # applied here -- the natural owner of the filter+limit invariant --
        # rather than at call sites, so all query paths (auto-inject, retriever)
        # get the same guarantee. The caller's safety-net filter is kept as
        # defense-in-depth but no longer controls list length.
        non_empty = [r for r in sorted_results if (r.get("content") or "").strip()]
        return non_empty[:k]

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def chunk_count(self) -> int:
        """Return the total number of indexed chunks.

        Returns:
            Row count of `vault_chunks`.

        Raises:
            SidecarIndexError: On database error.
        """
        self._require_connection()
        try:
            row = self._conn.execute(  # type: ignore[union-attr]
                "SELECT COUNT(*) FROM vault_chunks"
            ).fetchone()
            return row[0]
        except (sqlite3.OperationalError, sqlite3.IntegrityError) as exc:
            raise SidecarIndexError(f"chunk_count failed: {exc}") from exc

    def distinct_paths(self) -> list[str]:
        """Return the distinct file paths currently indexed.

        One entry per file regardless of how many chunks (file-level plus
        heading-block) that file produced. The startup reconcile in
        `VaultFilewatcher._scan_vault_mtimes` uses this to seed its
        `_known_mtimes` baseline with sidecar-known paths, so a vault file
        deleted while the filewatcher was down lands in the audit's
        vanish-delete set and its orphaned chunks are pruned on the first
        audit pass.

        Returns:
            List of the stored `path` values, exactly as written by
            `upsert_file` (no normalization).

        Raises:
            SidecarIndexError: On database error.
        """
        self._require_connection()
        try:
            rows = self._conn.execute(  # type: ignore[union-attr]
                "SELECT DISTINCT path FROM vault_chunks"
            ).fetchall()
            return [row[0] for row in rows]
        except (sqlite3.OperationalError, sqlite3.IntegrityError) as exc:
            raise SidecarIndexError(f"distinct_paths failed: {exc}") from exc

    def health_check(self) -> bool:
        """Return True if the connection is open and the schema is intact.

        Returns:
            True on healthy state, False on any error or closed connection.
        """
        if self._conn is None:
            return False
        try:
            tables = {
                row[0]
                for row in self._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'index')"
                ).fetchall()
            }
            required = {
                "vault_chunks",
                "vault_chunks_fts",
                "vault_chunks_vec",
                "idx_vault_chunks_path",
            }
            return required.issubset(tables)
        except (sqlite3.OperationalError, sqlite3.DatabaseError):
            return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_connection(self) -> None:
        """Raise SidecarIndexError if the connection is not open."""
        if self._conn is None:
            raise SidecarIndexError(
                "VaultSidecarIndex is not initialized. Call initialize() first."
            )

    def _drop_schema(self, conn: sqlite3.Connection) -> None:
        """Drop all four schema objects if they exist."""
        conn.execute("DROP TABLE IF EXISTS vault_chunks_fts")
        conn.execute("DROP TABLE IF EXISTS vault_chunks_vec")
        conn.execute("DROP INDEX IF EXISTS idx_vault_chunks_path")
        conn.execute("DROP TABLE IF EXISTS vault_chunks")

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        """Emit all four DDL statements. Idempotent via IF NOT EXISTS."""
        dim = self.config.embedding_dimension

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vault_chunks (
                chunk_id    INTEGER PRIMARY KEY,
                path        TEXT    NOT NULL,
                heading     TEXT,
                heading_level INTEGER,
                content     TEXT    NOT NULL,
                mtime       INTEGER NOT NULL,
                frontmatter_json TEXT,
                note_type   TEXT,
                created_at  INTEGER NOT NULL
            )
            """
        )
        # Partial unique indexes handle SQLite's NULL != NULL UNIQUE behavior:
        # - One file-level chunk per path (heading IS NULL).
        # - One heading chunk per (path, heading) pair (heading IS NOT NULL).
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_vault_chunks_path_null_heading
            ON vault_chunks(path)
            WHERE heading IS NULL
            """
        )
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_vault_chunks_path_heading
            ON vault_chunks(path, heading)
            WHERE heading IS NOT NULL
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS vault_chunks_fts USING fts5(
                content,
                heading_context,
                tokenize='porter unicode61'
            )
            """
        )
        conn.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS vault_chunks_vec USING vec0(
                embedding float[{dim}]
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_vault_chunks_path
            ON vault_chunks(path)
            """
        )

    def _upsert_chunk_row(
        self,
        *,
        path: str,
        heading: str | None,
        heading_level: int | None,
        content: str,
        mtime: int,
        frontmatter_json: str | None,
        note_type: str | None,
        created_at: int,
    ) -> int:
        """Insert or update a row in `vault_chunks` and return its chunk_id.

        Uses conditional ON CONFLICT clauses to handle the two distinct
        uniqueness constraints (NULL heading vs. non-NULL heading).

        Args:
            path: Note path.
            heading: Heading text, or None for file-level chunks.
            heading_level: Heading depth (1-6), or None.
            content: Chunk text.
            mtime: File modification timestamp.
            frontmatter_json: Serialised frontmatter, or None.
            note_type: Value of frontmatter `type`, or None.
            created_at: Insertion timestamp.

        Returns:
            The `chunk_id` of the inserted or updated row.
        """
        conn = self._conn  # type: ignore[union-attr]

        if heading is None:
            # File-level chunk: conflict on the partial index (path WHERE heading IS NULL).
            conn.execute(
                """
                INSERT INTO vault_chunks
                    (path, heading, heading_level, content, mtime,
                     frontmatter_json, note_type, created_at)
                VALUES (?, NULL, NULL, ?, ?, ?, ?, ?)
                ON CONFLICT(path) WHERE heading IS NULL DO UPDATE SET
                    content          = excluded.content,
                    mtime            = excluded.mtime,
                    frontmatter_json = excluded.frontmatter_json,
                    note_type        = excluded.note_type
                """,
                (path, content, mtime, frontmatter_json, note_type, created_at),
            )
            row = conn.execute(
                "SELECT chunk_id FROM vault_chunks WHERE path = ? AND heading IS NULL",
                (path,),
            ).fetchone()
        else:
            # Heading-block chunk: conflict on partial index (path, heading WHERE heading IS NOT NULL).
            conn.execute(
                """
                INSERT INTO vault_chunks
                    (path, heading, heading_level, content, mtime,
                     frontmatter_json, note_type, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path, heading) WHERE heading IS NOT NULL DO UPDATE SET
                    heading_level    = excluded.heading_level,
                    content          = excluded.content,
                    mtime            = excluded.mtime,
                    frontmatter_json = excluded.frontmatter_json,
                    note_type        = excluded.note_type
                """,
                (
                    path,
                    heading,
                    heading_level,
                    content,
                    mtime,
                    frontmatter_json,
                    note_type,
                    created_at,
                ),
            )
            row = conn.execute(
                "SELECT chunk_id FROM vault_chunks WHERE path = ? AND heading = ?",
                (path, heading),
            ).fetchone()

        return row[0]
