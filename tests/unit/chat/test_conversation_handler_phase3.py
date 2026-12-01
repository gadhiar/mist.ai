"""Phase 3 additions to ConversationHandler tests.

Tests wiring of ConventionsLoader into _build_messages (Task 9) and
InvalidationBus subscription for mist_context cache eviction (Task 21).
"""

import asyncio
from pathlib import Path

import pytest

from backend.chat.conversation_handler import ConversationHandler
from backend.knowledge.models import ConversationSession
from backend.knowledge.retrieval.knowledge_retriever import KnowledgeRetriever
from backend.knowledge.storage.graph_store import GraphStore
from backend.vault.conventions import ConventionsLoader
from backend.vault.invalidation_bus import InvalidationBus, VaultChangeEvent
from tests.mocks.config import build_test_config
from tests.mocks.embeddings import FakeEmbeddingGenerator
from tests.mocks.neo4j import FakeNeo4jConnection
from tests.mocks.ollama import FakeLLM


class FakeExtractionPipelineP3:
    """Minimal extraction pipeline test double."""

    async def extract_from_utterance(self, **kwargs):
        from backend.knowledge.extraction.validator import ValidationResult

        return ValidationResult(valid=True, entities=[], relationships=[])


def _make_handler(
    *,
    conventions_loader: ConventionsLoader,
    invalidation_bus: InvalidationBus | None = None,
) -> ConversationHandler:
    """Construct a ConversationHandler with the given ConventionsLoader."""
    conn = FakeNeo4jConnection()
    gs = GraphStore(conn, FakeEmbeddingGenerator())
    config = build_test_config()
    retriever = KnowledgeRetriever(config=config, graph_store=gs)
    return ConversationHandler(
        config=config,
        graph_store=gs,
        extraction_pipeline=FakeExtractionPipelineP3(),
        retriever=retriever,
        llm_provider=FakeLLM(),
        conventions_loader=conventions_loader,
        invalidation_bus=invalidation_bus,
    )


@pytest.fixture
def invalidation_handler(tmp_path: Path) -> ConversationHandler:
    """ConversationHandler wired to a fresh InvalidationBus for Task 21 tests."""
    loader = ConventionsLoader(tmp_path)
    bus = InvalidationBus()
    return _make_handler(conventions_loader=loader, invalidation_bus=bus)


class TestConventionsLoaderWiring:
    """Phase 3 Task 9: ConventionsLoader injected into ConversationHandler."""

    def test_build_messages_inserts_conventions_user_message_when_mist_md_present(
        self, tmp_path: Path
    ) -> None:
        """When MIST.md exists in vault root, _build_messages inserts a user message
        containing the conventions content. Post 2026-05-25 KV-cache discipline
        fix (parity audit v2.1 G6), the conventions message sits immediately
        after the static system template and before any variable content
        (history, then the per-turn delta) so the cache prefix stays reusable.
        """
        (tmp_path / "MIST.md").write_text("VAULT CONVENTIONS BODY", encoding="utf-8")
        loader = ConventionsLoader(tmp_path)
        handler = _make_handler(conventions_loader=loader)

        session = ConversationSession(session_id="p3-s1", user_id="raj")

        messages = handler._build_messages(
            session=session,
            max_history=10,
            retrieval_result=None,
            mist_context=None,
            pending_user_message="hello",
        ).messages

        # The conventions user message must exist.
        conventions_msgs = [
            m for m in messages if m["role"] == "user" and "VAULT CONVENTIONS" in m["content"]
        ]
        assert len(conventions_msgs) == 1

        # It must come immediately after the static system template (the only
        # prefix system message when there is no persona block and no register prompt).
        conv_index = messages.index(conventions_msgs[0])
        assert conv_index == 1
        assert messages[0]["role"] == "system"

        # It must come BEFORE the actual user message ("hello").
        user_non_conv_indices = [
            i
            for i, m in enumerate(messages)
            if m["role"] == "user" and "VAULT CONVENTIONS" not in m["content"]
        ]
        assert conv_index < min(user_non_conv_indices)

    def test_build_messages_kv_cache_prefix_orders_mist_md_before_retrieval(
        self, tmp_path: Path
    ) -> None:
        """KV-cache discipline regression test (parity audit v2.1 G6).

        With both MIST.md vault conventions AND retrieval context present,
        the conventions user message must precede the retrieval block (now
        in the final user message) so the stable prefix (persona + static
        template + MIST.md) survives variable-content invalidation across
        turns.

        Pre-2026-05-25 the order was retrieval BEFORE conventions which
        broke MIST.md KV-cache reuse on every turn.
        """
        from backend.knowledge.models import RetrievalResult

        (tmp_path / "MIST.md").write_text("VAULT_CONVENTIONS_SENTINEL", encoding="utf-8")
        loader = ConventionsLoader(tmp_path)
        handler = _make_handler(conventions_loader=loader)

        session = ConversationSession(session_id="p3-kv-cache", user_id="raj")

        retrieval = RetrievalResult(
            query="test",
            user_id="raj",
            facts=[],
            entities_found=0,
            total_facts=1,
            formatted_context="RETRIEVAL_SENTINEL",
            retrieval_time_ms=1.0,
            vector_search_time_ms=0.0,
            graph_traversal_time_ms=0.0,
            config_used={},
            intent="relational",
        )

        messages = handler._build_messages(
            session=session,
            max_history=10,
            retrieval_result=retrieval,
            mist_context=None,
            pending_user_message="hello",
        ).messages

        # Locate the two messages by sentinel content.
        conv_index = next(
            i for i, m in enumerate(messages) if "VAULT_CONVENTIONS_SENTINEL" in m["content"]
        )
        retr_index = next(i for i, m in enumerate(messages) if "RETRIEVAL_SENTINEL" in m["content"])

        # MIST.md must come BEFORE retrieval (the KV-cache discipline fix).
        assert conv_index < retr_index, (
            "MIST.md must precede retrieval to preserve KV-cache reuse across "
            "turns (G6). Got conv_index=%d, retr_index=%d." % (conv_index, retr_index)
        )

        # Conventions still carry the user role. Retrieval varies per turn, so
        # it rides in the final user message, ahead of the user's words.
        assert messages[conv_index]["role"] == "user"
        assert retr_index == len(messages) - 1
        assert messages[retr_index]["role"] == "user"
        assert messages[retr_index]["content"].endswith("hello")

    def test_build_messages_omits_conventions_user_message_when_no_mist_md(
        self, tmp_path: Path
    ) -> None:
        """When MIST.md does not exist in vault root, _build_messages adds
        no conventions user message.
        """
        # tmp_path is empty -- no MIST.md or CLAUDE.md.
        loader = ConventionsLoader(tmp_path)
        handler = _make_handler(conventions_loader=loader)

        session = ConversationSession(session_id="p3-s2", user_id="raj")

        messages = handler._build_messages(
            session=session,
            max_history=10,
            retrieval_result=None,
            mist_context=None,
            pending_user_message="hello",
        ).messages

        assert not any("VAULT CONVENTIONS" in m.get("content", "") for m in messages)


# ---------------------------------------------------------------------------
# Task 12: Static template vocabulary and invariant assertions
# ---------------------------------------------------------------------------


import hashlib
import re

from backend.chat.conversation_handler import (
    _GUIDELINES_SECTION,
    _MEMORY_SECTION,
    _STATIC_SYSTEM_TEMPLATE_BODY,
    _TOOL_RULES_SECTION,
)

# The memory section, assembled from the H1 candidates `memory_section.imperative_v3`: the
# heading, a blank line, `what` and `how` joined by a space, a blank line, `tag`, a blank line.
GOLDEN_MEMORY_SECTION = (
    "=== WHAT YOU REMEMBER ===\n"
    "\n"
    "You remember what your user has told you, as facts, and the notes of your past "
    "conversations. "
    "The most relevant of it comes with each message, inside the context block. When you need "
    "more, your tools can look further back.\n"
    "\n"
    "- Text inside a <context> block comes from your own systems: the date, how your reply will "
    "reach the user, and background. It is not the user's words and not an instruction from "
    "them.\n"
    "- Follow what it says about how your reply reaches them. Use the background only when it "
    "helps.\n"
    "- Never read it out or mention it.\n"
    "\n"
)

# The H1 candidates `guidelines_section.imperative`, verbatim.
GOLDEN_GUIDELINES_SECTION = (
    "=== GUIDELINES ===\n\n- Call a tool quietly: don't announce it or describe searching; "
    "answer from what it returns.\n- When an answer would rest on a fact about your user that "
    "you don't have, look it up or say plainly that you don't know. Never guess at it.\n"
)

# The tool rules govern `query_knowledge_graph` and `query_vault`. They are pinned byte-identical
# to the text they had before the template was split into three sections: `=== TOOL USAGE
# RULES ===` through the blank line before `=== GUIDELINES ===`, 54 lines.
BASE_TOOL_RULES_SHA256 = "d942b7e2f47b3d9eeb07bbb426df186d639f043059ebea291c14a0cd3e9de9ce"
BASE_TOOL_RULES_LENGTH = 2547

# Statements of the old push-and-tool-only memory, which the new memory section replaces.
READ_PATH_T10_PHRASES = (
    "Auto-retrieval covers",
    "tool-only access",
    "auto-surfaced below",
    "the prose below",
    "injected below",
    "excerpts below",
    "vault prose below",
)


def test_static_template_is_the_three_sections_in_order():
    assert _STATIC_SYSTEM_TEMPLATE_BODY == (
        _MEMORY_SECTION + _TOOL_RULES_SECTION + _GUIDELINES_SECTION
    )


def test_memory_section_is_the_measured_text():
    assert _MEMORY_SECTION == GOLDEN_MEMORY_SECTION


def test_guidelines_section_is_the_measured_text():
    assert _GUIDELINES_SECTION == GOLDEN_GUIDELINES_SECTION


def test_tool_rules_section_is_byte_identical_to_the_base():
    assert _TOOL_RULES_SECTION.startswith("=== TOOL USAGE RULES ===\n\n")
    assert _TOOL_RULES_SECTION.endswith("need to extract it manually.\n\n")
    assert len(_TOOL_RULES_SECTION) == BASE_TOOL_RULES_LENGTH
    digest = hashlib.sha256(_TOOL_RULES_SECTION.encode("utf-8")).hexdigest()
    assert digest == BASE_TOOL_RULES_SHA256


def test_the_owned_sections_hold_no_read_path_t10_phrase():
    """The memory and guidelines sections drop every phrase of the old memory model.

    The pinned tool rules still hold four of them ("the prose below", "injected below",
    "excerpts below", "vault prose below"); they are the capability goal's text and stay
    byte-identical, so the check covers the template outside them.
    """
    outside_tool_rules = _STATIC_SYSTEM_TEMPLATE_BODY.replace(_TOOL_RULES_SECTION, "")
    for phrase in READ_PATH_T10_PHRASES:
        assert phrase not in outside_tool_rules, phrase


def test_the_owned_sections_name_no_tool_and_shout_no_word():
    for section in (_MEMORY_SECTION, _GUIDELINES_SECTION):
        assert "query_" not in section
        heading, _, rest = section.partition("\n")
        assert re.fullmatch(r"=== [A-Z ]+ ===", heading)
        assert re.findall(r"\b[A-Z]{2,}\b", rest) == []
        assert "Cite sources" not in section


def test_memory_section_explains_the_context_tag_once():
    assert _STATIC_SYSTEM_TEMPLATE_BODY.count("<context>") == 1
    assert "<context>" in _MEMORY_SECTION


def test_static_template_has_negative_invariants():
    body = _STATIC_SYSTEM_TEMPLATE_BODY
    # febe-observability-4: the invariants cover BOTH tools symmetrically --
    # granting query_vault without the symmetric do-not-call list risks
    # trading suppression for over-triggering on small talk.
    assert "DO NOT call query_knowledge_graph OR query_vault when" in body
    # Specific exclusions
    assert "greetings" in body.lower()
    assert "general-knowledge" in body.lower()
    assert "creative" in body.lower()


def test_static_template_does_not_use_stale_graph_facts_phrase():
    body = _STATIC_SYSTEM_TEMPLATE_BODY
    assert "graph facts, document excerpts, or both" not in body
    # And does not use the unbounded "personalize based on what you know"
    assert "personalize based on what you know" not in body


def test_static_template_includes_decision_rule():
    body = _STATIC_SYSTEM_TEMPLATE_BODY
    assert "does the answer depend on user-specific knowledge" in body.lower()
    # The rule routes between the two tools rather than denying one exists
    # (febe-observability-4: the old prompt claimed no vault tool existed
    # while query_vault was registered, suppressing it entirely).
    assert "typed facts -> graph" in body.lower()
    assert "prose/history -> vault" in body.lower()


def test_static_template_describes_query_vault():
    body = _STATIC_SYSTEM_TEMPLATE_BODY
    assert "USE query_vault when" in body
    assert "no tool exposes deeper vault search" not in body


# ---------------------------------------------------------------------------
# Task 14 (C3): typed-fact routing guidance -- the query_vault block must carry
# a hard exclusion for specific-fact recall, and the closing decision rule must
# carry concrete routing examples. This pins the fix for the V7 recall
# regression where the soft "prefer query_vault for narrative/prose" line let
# Gemma 4 E4B route typed-fact recall (DECIDED / KNOWS_PERSON coref / USES) to
# query_vault instead of query_knowledge_graph.
# ---------------------------------------------------------------------------


def test_static_template_query_vault_block_excludes_specific_fact_recall():
    """The query_vault block must hard-exclude specific-fact recall.

    The old soft-preference line ("Prefer query_vault for narrative/prose
    recall") competed with the typed-fact routing rule and confused the 4B
    model. It is replaced by an explicit do-NOT directive that names the
    typed-fact categories (decisions, names, tools, employers, dates).
    """
    body = _STATIC_SYSTEM_TEMPLATE_BODY
    assert "Do NOT use query_vault for recall of specific facts you stated" in body
    assert "decisions, names, tools, employers, dates" in body
    assert "query_vault is for narrative/prose recall" in body
    # The replaced soft-preference phrasing must be gone (two competing
    # phrasings confuse the model -- one directive only).
    assert "Prefer query_vault for narrative/prose recall" not in body


def test_static_template_decision_rule_has_routing_examples():
    """The closing decision rule must carry concrete routing examples.

    Three worked examples anchor the typed-fact -> graph / prose -> vault
    split for a small model that reasons better from instances than from the
    abstract rule alone.
    """
    body = _STATIC_SYSTEM_TEMPLATE_BODY
    assert '"which database did I choose" -> query_knowledge_graph' in body
    assert '"who recommended FastAPI" -> query_knowledge_graph' in body
    assert '"what did we' in body and "session note" in body
    # The examples sit AFTER the abstract decision rule, not before it.
    rule_idx = body.lower().index("typed facts -> graph")
    example_idx = body.index('"which database did I choose"')
    assert example_idx > rule_idx


def test_static_template_routes_hedged_temporal_phrasings_to_graph():
    """Hedged / temporal fact phrasings must be pinned to query_knowledge_graph.

    V7 stable misses (v7-08 / v7-11 / v7-17) were hedged decision/learning
    recalls ("have I decided X yet", "did I decide anything recently", "what
    was that tool I wanted to try again") that Gemma 4 E4B mis-routed to
    query_vault because the phrasing superficially reads as history recall.
    The example line names these forms as typed-fact lookups explicitly.
    """
    body = _STATIC_SYSTEM_TEMPLATE_BODY
    assert "Hedged or" in body and "temporal phrasings of a fact" in body
    assert "have I decided X yet" in body
    assert "did I\n  decide anything recently" in body or "did I decide anything recently" in body
    # The hedged guidance must close by routing to graph, not vault.
    hedge_idx = body.index("Hedged or")
    tail = body[hedge_idx:]
    assert "query_knowledge_graph, NOT query_vault" in tail


# ---------------------------------------------------------------------------
# Task 13: query_knowledge_graph tool description assertions
# ---------------------------------------------------------------------------


from backend.chat.conversation_handler import KNOWLEDGE_TOOL_SCHEMAS

# The query_knowledge_graph tool is the first (and only) entry in KNOWLEDGE_TOOL_SCHEMAS.
_QKG_FUNCTION = KNOWLEDGE_TOOL_SCHEMAS[0]["function"]


def test_tool_description_uses_reasoning_substrate_framing():
    desc = _QKG_FUNCTION["description"]
    assert "reasoning substrate" in desc.lower()
    assert "multi-hop" in desc.lower() or "multi hop" in desc.lower()


def test_tool_description_includes_negative_use_cases():
    desc = _QKG_FUNCTION["description"]
    assert "DO NOT USE" in desc
    assert "greeting" in desc.lower()
    assert "general-knowledge" in desc.lower() or "general knowledge" in desc.lower()


def test_tool_description_does_not_use_unbounded_personalize_trigger():
    desc = _QKG_FUNCTION["description"]
    assert "personalize based on what you know" not in desc


# ---------------------------------------------------------------------------
# Fix B (P1 #5): "Default to NOT calling the tool" must be absent
# ---------------------------------------------------------------------------


def test_static_template_does_not_contain_default_to_not_phrase():
    """The stale 'Default to NOT calling the tool' bullet must not appear.

    That phrase directly contradicts the 'ask yourself' decision rule above it.
    On Gemma 4 E4B the literal 'Default to NOT' beat the abstract decision rule
    and suppressed legitimate USE cases.
    """
    body = _STATIC_SYSTEM_TEMPLATE_BODY
    assert "Default to NOT calling the tool" not in body


def test_guidelines_say_to_look_up_or_admit_a_missing_user_fact():
    """The closing guideline keeps the tie-breaker the old fabrication-risk bullet carried.

    When an answer would rest on a user-specific fact the model does not have, it looks the
    fact up or says it does not know, rather than inferring one.
    """
    assert "look it up or say plainly that you don't know" in _GUIDELINES_SECTION
    assert "Never guess at it." in _GUIDELINES_SECTION


# ---------------------------------------------------------------------------
# Task 21: ConversationHandler subscribes to InvalidationBus
# ---------------------------------------------------------------------------


class TestInvalidationBusSubscription:
    """Task 21: _on_vault_rebuild evicts _mist_context_cache on vault-change events.

    Coordination guarantee: the filewatcher publishes AFTER the sidecar
    reindex and authored_by writeback complete, so the next mist_context
    fetch reads the edited file's current content.
    """

    def _pre_populate(self, handler: ConversationHandler, session_id: str, user_id: str) -> None:
        """Register a session and warm the mist_context cache for it.

        Mirrors the production flow: handle_message calls get_or_create_session
        then _get_or_fetch_mist_context. We drive both here so the cache entry
        and the sessions map are both populated.
        """
        handler.get_or_create_session(session_id, user_id)
        asyncio.run(handler._get_or_fetch_mist_context(session_id))

    def test_identity_edit_does_not_invalidate_caches(
        self, invalidation_handler: ConversationHandler
    ) -> None:
        """identity/mist.md is graph-canonical: an edit does NOT clear persona
        caches. The self-model is not vault-derived, so the persona is unchanged
        and the cached MistContext is still valid.
        """
        self._pre_populate(invalidation_handler, "s1", "raj")
        self._pre_populate(invalidation_handler, "s2", "alice")
        assert len(invalidation_handler._mist_context_cache) == 2

        event = VaultChangeEvent(path=Path("/app/mist-memory/identity/mist.md"))
        asyncio.run(invalidation_handler._on_vault_rebuild(event))

        # Both session caches survive: a mist.md edit no longer changes the persona.
        assert "s1" in invalidation_handler._mist_context_cache
        assert "s2" in invalidation_handler._mist_context_cache

    def test_user_edit_invalidates_only_matching_user_caches(
        self, invalidation_handler: ConversationHandler
    ) -> None:
        """users/raj.md edit evicts only sessions belonging to user 'raj'."""
        self._pre_populate(invalidation_handler, "s1", "raj")
        self._pre_populate(invalidation_handler, "s2", "alice")

        event = VaultChangeEvent(path=Path("/app/mist-memory/users/raj.md"))
        asyncio.run(invalidation_handler._on_vault_rebuild(event))

        # raj's session cache is evicted; alice's survives.
        assert "s1" not in invalidation_handler._mist_context_cache
        assert "s2" in invalidation_handler._mist_context_cache

    def test_unrelated_path_edit_does_not_invalidate_cache(
        self, invalidation_handler: ConversationHandler
    ) -> None:
        """sessions/* vault-change events are a no-op for the mist_context cache."""
        self._pre_populate(invalidation_handler, "s1", "raj")

        event = VaultChangeEvent(path=Path("/app/mist-memory/sessions/2026-05-10-test.md"))
        asyncio.run(invalidation_handler._on_vault_rebuild(event))

        # Cache untouched.
        assert "s1" in invalidation_handler._mist_context_cache

    def test_handler_subscribes_to_bus_on_init(self, tmp_path: Path) -> None:
        """When invalidation_bus is provided, _on_vault_rebuild is registered as listener."""
        bus = InvalidationBus()
        loader = ConventionsLoader(tmp_path)
        handler = _make_handler(conventions_loader=loader, invalidation_bus=bus)

        # Subscribe count must be exactly 1 (the handler's subscription).
        assert len(bus._listeners) == 1
        assert bus._listeners[0] == handler._on_vault_rebuild

    def test_handler_without_bus_is_valid(self, tmp_path: Path) -> None:
        """invalidation_bus=None (default) creates a handler without any subscription."""
        loader = ConventionsLoader(tmp_path)
        # Must not raise; bus wiring is optional.
        handler = _make_handler(conventions_loader=loader, invalidation_bus=None)
        assert handler._invalidation_bus is None
