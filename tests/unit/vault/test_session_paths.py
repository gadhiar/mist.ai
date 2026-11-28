"""Tests for backend.vault.session_paths.

The slug cases mirror the ones `test_conversation_handler_vault_integration.py`
pins on `ConversationHandler._derive_session_slug_from_utterance`, so the
module-level function and the handler's delegate are held to one behaviour.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from backend.knowledge.config import VaultConfig
from backend.vault.session_paths import session_note_path, session_note_slug
from backend.vault.writer import VaultWriter


def _writer(root: Path) -> VaultWriter:
    return VaultWriter(
        VaultConfig(
            enabled=True,
            root=str(root),
            default_user_id="raj",
            git_auto_init=False,
            session_soft_cap_turns=20,
            session_soft_cap_tokens=6000,
            writer_queue_max_depth=100,
        )
    )


class TestSessionNoteSlug:
    def test_significant_words_become_slug_with_session_hash(self) -> None:
        slug = session_note_slug("Tell me about the vault architecture for MIST", "sess-001")

        digest4 = hashlib.sha256(b"sess-001").hexdigest()[:4]
        assert slug == f"vault-architecture-mist-{digest4}"

    @pytest.mark.parametrize(
        ("utterance", "session_id"),
        [
            pytest.param("Hi", "abc-123", id="single-short-token"),
            pytest.param("I am the so", "x", id="stopwords-and-short-tokens"),
            pytest.param("!!!???", "x", id="punctuation-only"),
        ],
    )
    def test_no_significant_words_falls_back_to_eight_char_hash(
        self, utterance: str, session_id: str
    ) -> None:
        slug = session_note_slug(utterance, session_id)

        digest8 = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8]
        assert slug == f"session-{digest8}"

    def test_distinct_session_ids_with_similar_words_get_distinct_slugs(self) -> None:
        slug_a = session_note_slug("Hello from session A", "session-a")
        slug_b = session_note_slug("Hello from session B", "session-b")

        assert slug_a != slug_b

    def test_same_inputs_give_the_same_slug(self) -> None:
        first = session_note_slug("Tell me about Python and async", "sess-stable")
        second = session_note_slug("Tell me about Python and async", "sess-stable")

        assert first == second

    def test_slug_caps_at_50_chars(self) -> None:
        long_utterance = (
            "discussing extensive comprehensive complete thorough exhaustive "
            "memory architecture rebuild determinism specification"
        )

        slug = session_note_slug(long_utterance, "sess-long")

        assert len(slug) <= 50
        assert slug.endswith("-" + hashlib.sha256(b"sess-long").hexdigest()[:4])

    def test_slug_only_contains_lowercase_alnum_and_hyphens(self) -> None:
        slug = session_note_slug("What's the BEST! way to handle Foo & Bar?", "x")

        assert all(c in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in slug)

    def test_keeps_only_the_first_five_significant_words(self) -> None:
        slug = session_note_slug("alpha bravo charlie delta echo foxtrot golf", "s")

        assert slug.startswith("alpha-bravo-charlie-delta-echo-")
        assert "foxtrot" not in slug


class TestSessionNotePath:
    def test_joins_writer_root_date_and_slug(self, tmp_path: Path) -> None:
        writer = _writer(tmp_path / "vault")

        path = session_note_path(writer, "sess-001", "walk me through the pipeline", "2026-11-26")

        slug = session_note_slug("walk me through the pipeline", "sess-001")
        assert path == str(tmp_path / "vault" / "sessions" / f"2026-11-26-{slug}.md")

    def test_another_root_gives_the_same_file_name(self, tmp_path: Path) -> None:
        a = session_note_path(_writer(tmp_path / "a"), "s-1", "vault layout", "2026-11-26")
        b = session_note_path(_writer(tmp_path / "b"), "s-1", "vault layout", "2026-11-26")

        assert a != b
        assert Path(a).name == Path(b).name

    def test_rejects_a_date_that_is_not_iso(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            session_note_path(_writer(tmp_path), "s-1", "vault layout", "26/11/2026")
