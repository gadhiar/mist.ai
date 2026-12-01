"""Where a session's note lives, derived without a conversation handler.

A session note's path is a pure function of the session id, the session's
first logged user utterance and that turn's day. Three callers need the same
answer: the live allocation in `ConversationHandler`, startup catch-up
(`backend.vault.session_catchup`), and the memory read path's session window
(`backend.memory.sources.SessionWindow`), which finds a session's note by its
file name. One slug algorithm here keeps them in agreement; a second copy
would diverge silently.
"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .writer import VaultWriter

# Stopwords filtered out of utterance-derived slugs. Mirrors the small
# set used by ExtractionPipeline._compute_significance so slug derivation
# uses the same notion of "significant" tokens.
_SLUG_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "shall",
        "can",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "at",
        "by",
        "from",
        "as",
        "into",
        "and",
        "or",
        "but",
        "if",
        "while",
        "about",
        "up",
        "it",
        "its",
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "they",
        "them",
        "their",
        "this",
        "that",
        "these",
        "those",
        "what",
        "which",
        "who",
        "whom",
        "how",
        "when",
        "where",
        "why",
        "tell",
        "let",
        "please",
        "want",
        "need",
        "so",
        "just",
        "very",
        "much",
        "some",
        "any",
        "all",
        "no",
        "not",
    }
)


def session_note_slug(first_utterance: str, session_id: str) -> str:
    """Derive a kebab-case slug from significant words in the first utterance.

    ADR-010 "Session Slug Generation" specifies extracting the highest-
    confidence Project/Concept/Topic/Goal entity from the first 3
    utterances. Doing that synchronously at Step 0 would require either
    blocking the response on extraction or renaming the file mid-session
    (filewatcher / sidecar disruption). This takes the pragmatic middle
    ground: derive significant non-stopword tokens from the first utterance
    and use them as the slug. The full entity-extraction-driven approach is
    documented as future work pending VaultWriter atomic-rename + filewatcher
    coordination support.

    Algorithm:
    1. Lowercase + tokenize (alphanumeric runs).
    2. Filter stopwords (see `_SLUG_STOPWORDS`) and short tokens (< 3 chars).
    3. Take the first 5 surviving tokens (preserve utterance order so
       subject-verb-object reading is preserved).
    4. Kebab-join.
    5. Cap at 50 chars.
    6. Fallback to a UUID-derived 8-char hex suffix on `session_id`
       when no significant tokens survive (matches ADR-010 fallback).

    Examples:
    - "Tell me about the vault architecture for MIST" -> "vault-architecture-mist"
    - "What's up?" -> "session-<hex8>"  (no significant tokens)
    - "Hi" -> "session-<hex8>"  (single short token)

    Args:
        first_utterance: Raw first user utterance for the session.
        session_id: Used only to seed the deterministic UUID fallback.

    Returns:
        Kebab-case slug, max 50 chars.
    """
    tokens = re.findall(r"[a-z0-9]+", first_utterance.lower())
    significant = [t for t in tokens if len(t) >= 3 and t not in _SLUG_STOPWORDS][:5]

    # 4-char session-id hash suffix guarantees per-session uniqueness even
    # when two sessions open with similar utterances. Stable per session_id.
    digest4 = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:4]

    if not significant:
        # No content tokens -- longer hash for the full identifier.
        digest8 = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8]
        return f"session-{digest8}"

    # Cap content portion to leave room for the hash suffix while staying
    # under the 50-char total budget.
    content_slug = "-".join(significant)
    max_content_len = 50 - len(digest4) - 1  # -1 for the joining hyphen
    return f"{content_slug[:max_content_len]}-{digest4}"


def session_note_path(writer: VaultWriter, session_id: str, first_utterance: str, date: str) -> str:
    """Return the note path for a session under `writer`'s vault root.

    `VaultWriter.session_path` does no I/O, so a writer over any root gives
    the same file name; the session window matches notes by that name, which
    lets an eval runner derive paths from a writer over a copied vault.

    Args:
        writer: The vault writer whose root the path is joined under.
        session_id: External session identifier (seeds the slug's hash).
        first_utterance: The session's first logged user utterance.
        date: `YYYY-MM-DD` day of that first logged turn.

    Returns:
        Absolute path `<root>/sessions/<date>-<slug>.md`.

    Raises:
        ValueError: If `date` is not `YYYY-MM-DD`.
    """
    return writer.session_path(date, session_note_slug(first_utterance, session_id))
