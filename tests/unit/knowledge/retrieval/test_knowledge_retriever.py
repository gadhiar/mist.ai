"""Unit tests for KnowledgeRetriever.

Covers intent-based routing, RRF merge logic, graceful fallback when the
vector store is absent or raises, and context formatting.
"""

import dataclasses

import pytest

from backend.errors import VectorStoreError
from backend.knowledge.config import KnowledgeConfig, QueryIntentConfig
from backend.knowledge.models import QueryIntent, RetrievedFact, VectorSearchResult
from backend.knowledge.retrieval.knowledge_retriever import (
    _VECTOR_DISTANCE_SENTINEL,
    KnowledgeRetriever,
)
from backend.knowledge.storage.graph_store import GraphStore
from tests.mocks.config import build_test_config
from tests.mocks.neo4j import FakeNeo4jConnection
from tests.unit.knowledge.conftest import FakeEmbeddingProvider, FakeVectorStore

MODULE = "backend.knowledge.retrieval.knowledge_retriever"


# ---------------------------------------------------------------------------
# Helpers / factories
# ---------------------------------------------------------------------------


def build_retrieved_fact(
    *,
    subject: str = "User",
    subject_type: str = "Person",
    predicate: str = "USES",
    object: str = "Python",
    object_type: str = "Technology",
    properties: dict | None = None,
    similarity_score: float = 0.9,
    graph_distance: int = 0,
) -> RetrievedFact:
    """Build a valid RetrievedFact with overridable fields."""
    return RetrievedFact(
        subject=subject,
        subject_type=subject_type,
        predicate=predicate,
        object=object,
        object_type=object_type,
        properties=properties or {},
        similarity_score=similarity_score,
        graph_distance=graph_distance,
    )


def build_vector_search_result(
    *,
    chunk_id: str = "chunk-001",
    text: str = "Python is great for data science.",
    similarity: float = 0.85,
    source_id: str = "src-001",
    source_type: str = "markdown",
    metadata: dict | None = None,
) -> VectorSearchResult:
    """Build a valid VectorSearchResult with overridable fields."""
    return VectorSearchResult(
        chunk_id=chunk_id,
        text=text,
        similarity=similarity,
        source_id=source_id,
        source_type=source_type,
        metadata=metadata or {},
    )


class StubQueryClassifier:
    """Minimal QueryClassifier replacement that returns a fixed intent."""

    def __init__(self, intent: str) -> None:
        self._intent = intent
        self.calls: list[str] = []

    def classify(self, query: str) -> QueryIntent:
        self.calls.append(query)
        store_map: dict[str, tuple[str, ...]] = {
            "factual": ("vector",),
            "relational": ("graph",),
            "hybrid": ("vector", "graph"),
            "live": ("mcp",),
            "identity": ("mist",),
        }
        return QueryIntent(
            intent=self._intent,
            confidence=0.9,
            suggested_stores=store_map[self._intent],
        )


def _make_retriever(
    *,
    intent: str | None = None,
    vector_store: FakeVectorStore | None = None,
    fake_connection: FakeNeo4jConnection | None = None,
    embedding_provider: FakeEmbeddingProvider | None = None,
    config: KnowledgeConfig | None = None,
    search_similar_results: list[dict] | None = None,
    user_rels_results: list[dict] | None = None,
    neighborhood_results: list[dict] | None = None,
) -> tuple[KnowledgeRetriever, FakeNeo4jConnection]:
    """Build a KnowledgeRetriever wired with test doubles.

    Patches graph_store methods on the instance level so FakeNeo4jConnection
    is used for the connection but individual GraphStore calls are controlled
    via simple replacement callables.
    """
    conn = fake_connection or FakeNeo4jConnection()
    emb = embedding_provider or FakeEmbeddingProvider()
    cfg = config or build_test_config()

    graph_store = GraphStore(connection=conn, embedding_generator=emb)

    # Replace graph_store methods with deterministic stubs.
    _similar = search_similar_results if search_similar_results is not None else []
    _user_rels = user_rels_results if user_rels_results is not None else []
    _neighborhood = neighborhood_results if neighborhood_results is not None else []

    graph_store.search_similar_entities = lambda **kwargs: _similar  # type: ignore[method-assign]
    graph_store.get_user_relationships_to_entities = lambda **kwargs: _user_rels  # type: ignore[method-assign]
    graph_store.get_entity_neighborhood = lambda **kwargs: _neighborhood  # type: ignore[method-assign]

    classifier = StubQueryClassifier(intent) if intent is not None else None

    retriever = KnowledgeRetriever(
        config=cfg,
        graph_store=graph_store,
        vector_store=vector_store,
        query_classifier=classifier,
        embedding_provider=emb,
    )
    return retriever, conn


# ---------------------------------------------------------------------------
# TestRetrieveRouting
# ---------------------------------------------------------------------------


class TestRetrieveRouting:
    """retrieve() routes to the correct backend(s) based on classified intent."""

    @pytest.mark.asyncio
    async def test_factual_intent_calls_vector_store_not_graph(self):
        # Arrange
        vector_store = FakeVectorStore()
        retriever, _ = _make_retriever(
            intent="factual",
            vector_store=vector_store,
            search_similar_results=[],  # graph search should not be called
        )

        # Act
        result = await retriever.retrieve(query="What is event sourcing?", user_id="User")

        # Assert -- vector store was consulted
        vector_store.assert_called("search")
        # graph traversal time must be zero (graph path not taken)
        assert result.graph_traversal_time_ms == 0.0
        assert result.intent == "factual"

    @pytest.mark.asyncio
    async def test_relational_intent_calls_graph_not_vector_store(self):
        # Arrange
        vector_store = FakeVectorStore()
        retriever, _ = _make_retriever(
            intent="relational",
            vector_store=vector_store,
            search_similar_results=[],
        )

        # Act
        result = await retriever.retrieve(query="What do I use at work?", user_id="User")

        # Assert -- vector store search was NOT called
        vector_store.assert_not_called("search")
        assert result.intent == "relational"

    @pytest.mark.asyncio
    async def test_hybrid_intent_calls_both_backends(self):
        # Arrange
        vector_store = FakeVectorStore()
        similar_entity = {
            "entity_id": "python",
            "entity_type": "Technology",
            "similarity": 0.9,
            "name": "Python",
        }
        retriever, _ = _make_retriever(
            intent="hybrid",
            vector_store=vector_store,
            search_similar_results=[similar_entity],
            user_rels_results=[
                {
                    "relationship_type": "USES",
                    "entity_id": "python",
                    "entity_type": "Technology",
                    "properties": {},
                }
            ],
        )

        # Act
        result = await retriever.retrieve(query="What Python concepts do I know?", user_id="User")

        # Assert -- both backends consulted: vector store was searched and
        # graph facts are present in the result. Timing may be 0.0ms because
        # stubs return instantly, so check intent and fact content instead.
        vector_store.assert_called("search")
        assert result.intent == "hybrid"
        assert result.total_facts >= 1

    @pytest.mark.asyncio
    async def test_live_intent_requires_mcp_without_retrieval(self):
        # Arrange
        vector_store = FakeVectorStore()
        retriever, _ = _make_retriever(
            intent="live",
            vector_store=vector_store,
        )

        # Act
        result = await retriever.retrieve(
            query="What Linear tickets are open right now?", user_id="User"
        )

        # Assert -- no retrieval backends touched
        vector_store.assert_not_called("search")
        assert result.requires_mcp is True
        assert result.intent == "live"
        assert result.facts == []
        assert result.total_facts == 0

    @pytest.mark.asyncio
    async def test_live_intent_result_does_not_depend_on_tool_keywords(self):
        # Arrange -- the model picks a capability tool itself, so words that
        # once named an MCP tool ("linear", "sprint", "pr") change nothing.
        retriever, _ = _make_retriever(intent="live")
        timing = {"query", "retrieval_time_ms", "vector_search_time_ms", "graph_traversal_time_ms"}

        def _shape(result) -> dict:
            return {
                f.name: getattr(result, f.name)
                for f in dataclasses.fields(result)
                if f.name not in timing
            }

        # Act
        with_keywords = await retriever.retrieve(
            query="Show open linear issues for this sprint and the pr", user_id="User"
        )
        without_keywords = await retriever.retrieve(
            query="What is the weather doing outside now?", user_id="User"
        )

        # Assert
        assert with_keywords.requires_mcp is True
        assert with_keywords.intent == "live"
        assert with_keywords.formatted_context == (
            "This query requires live data from external tools."
        )
        assert _shape(with_keywords) == _shape(without_keywords)

    @pytest.mark.asyncio
    async def test_no_classifier_defaults_to_relational_intent(self):
        # Arrange -- pass no classifier (None)
        vector_store = FakeVectorStore()
        retriever, _ = _make_retriever(
            intent=None,  # no classifier injected
            vector_store=vector_store,
            search_similar_results=[],
        )

        # Act
        result = await retriever.retrieve(query="Anything at all", user_id="User")

        # Assert -- defaults to relational path, vector store not called
        vector_store.assert_not_called("search")
        assert result.intent == "relational"


# ---------------------------------------------------------------------------
# TestMergeRRF
# ---------------------------------------------------------------------------


class TestMergeRRF:
    """_merge_rrf() combines two ranked lists with correct deduplication and weighting."""

    def _default_config(self) -> QueryIntentConfig:
        return QueryIntentConfig(
            rrf_k=60,
            rrf_graph_weight=0.5,
            rrf_vector_weight=0.5,
        )

    def test_deduplicates_by_subject_predicate_object_key(self):
        # Arrange -- same triple appears in both lists
        shared = build_retrieved_fact(subject="User", predicate="USES", object="Python")
        graph_facts = [shared]
        vector_facts = [shared]

        # Act
        merged = KnowledgeRetriever._merge_rrf(graph_facts, vector_facts, self._default_config())

        # Assert -- exactly one entry in output
        assert len(merged) == 1
        assert merged[0].subject == "User"
        assert merged[0].predicate == "USES"
        assert merged[0].object == "Python"

    def test_shared_fact_accumulates_score_from_both_lists(self):
        # Arrange
        shared = build_retrieved_fact(subject="User", predicate="USES", object="Python")
        unique_graph = build_retrieved_fact(subject="User", predicate="KNOWS", object="Alice")
        unique_vector = build_retrieved_fact(
            subject="Document", predicate="CONTAINS", object="FastAPI"
        )

        graph_facts = [shared, unique_graph]
        vector_facts = [shared, unique_vector]
        config = self._default_config()

        # Act
        merged = KnowledgeRetriever._merge_rrf(graph_facts, vector_facts, config)

        # Assert -- shared fact is first (highest combined score)
        assert merged[0].subject == "User"
        assert merged[0].predicate == "USES"
        assert merged[0].object == "Python"

    def test_graph_weight_higher_promotes_graph_only_fact(self):
        # Arrange -- graph weight >> vector weight
        config = QueryIntentConfig(rrf_k=60, rrf_graph_weight=1.0, rrf_vector_weight=0.01)
        graph_only = build_retrieved_fact(subject="User", predicate="EXPERT_IN", object="Neo4j")
        vector_only = build_retrieved_fact(
            subject="Document", predicate="CONTAINS", object="LanceDB"
        )

        graph_facts = [graph_only]
        vector_facts = [vector_only]

        # Act
        merged = KnowledgeRetriever._merge_rrf(graph_facts, vector_facts, config)

        # Assert -- graph fact ranks higher
        assert merged[0].object == "Neo4j"

    def test_empty_graph_facts_returns_vector_only(self):
        # Arrange
        vector_fact = build_retrieved_fact(subject="Document", predicate="CONTAINS", object="RRF")
        config = self._default_config()

        # Act
        merged = KnowledgeRetriever._merge_rrf([], [vector_fact], config)

        # Assert
        assert len(merged) == 1
        assert merged[0].object == "RRF"

    def test_empty_vector_facts_returns_graph_only(self):
        # Arrange
        graph_fact = build_retrieved_fact(subject="User", predicate="USES", object="Python")
        config = self._default_config()

        # Act
        merged = KnowledgeRetriever._merge_rrf([graph_fact], [], config)

        # Assert
        assert len(merged) == 1
        assert merged[0].object == "Python"

    def test_both_empty_returns_empty_list(self):
        # Act
        merged = KnowledgeRetriever._merge_rrf([], [], self._default_config())

        # Assert
        assert merged == []

    def test_rank_order_preserved_for_distinct_facts(self):
        # Arrange -- three distinct graph facts; first should outscore third
        f1 = build_retrieved_fact(subject="User", predicate="USES", object="Python")
        f2 = build_retrieved_fact(subject="User", predicate="USES", object="FastAPI")
        f3 = build_retrieved_fact(subject="User", predicate="USES", object="Docker")
        config = self._default_config()

        # Act -- graph only (vector empty means pure graph ordering preserved)
        merged = KnowledgeRetriever._merge_rrf([f1, f2, f3], [], config)

        # Assert -- order matches input rank (rank 1 > rank 2 > rank 3)
        objects = [f.object for f in merged]
        assert objects == ["Python", "FastAPI", "Docker"]


# ---------------------------------------------------------------------------
# TestGracefulFallback
# ---------------------------------------------------------------------------


class TestGracefulFallback:
    """Retriever degrades cleanly when the vector store is missing or fails."""

    @pytest.mark.asyncio
    async def test_none_vector_store_uses_graph_only_for_factual_intent(self):
        # Arrange -- no vector store injected
        retriever, _ = _make_retriever(
            intent="factual",
            vector_store=None,
            search_similar_results=[],
        )

        # Act
        result = await retriever.retrieve(query="What is dependency injection?", user_id="User")

        # Assert -- still returns a valid result, not an exception
        assert result.facts == []
        assert result.intent == "factual"
        assert result.vector_search_time_ms == 0.0

    @pytest.mark.asyncio
    async def test_none_vector_store_relational_query_returns_facts_from_graph(self):
        # Arrange -- vector_store=None; graph returns a relationship
        similar_entity = {
            "entity_id": "python",
            "entity_type": "Technology",
            "similarity": 0.88,
            "name": "Python",
        }
        retriever, _ = _make_retriever(
            intent="relational",
            vector_store=None,
            search_similar_results=[similar_entity],
            user_rels_results=[
                {
                    "relationship_type": "USES",
                    "entity_id": "python",
                    "entity_type": "Technology",
                    "properties": {},
                }
            ],
        )

        # Act
        result = await retriever.retrieve(query="What do I use for scripting?", user_id="User")

        # Assert
        assert len(result.facts) == 1
        assert result.facts[0].object == "python"

    @pytest.mark.asyncio
    async def test_vector_store_error_falls_back_gracefully(self):
        # Arrange -- vector_store.search() raises VectorStoreError
        class ErroringVectorStore(FakeVectorStore):
            def search(self, query_embedding, limit, filters=None):
                raise VectorStoreError("LanceDB unavailable")

        retriever, _ = _make_retriever(
            intent="factual",
            vector_store=ErroringVectorStore(),
            search_similar_results=[],
        )

        # Act -- must not raise
        result = await retriever.retrieve(
            query="What is the knowledge graph architecture?", user_id="User"
        )

        # Assert -- graceful empty result, not an unhandled exception
        assert result.facts == []
        assert result.intent == "factual"

    @pytest.mark.asyncio
    async def test_hybrid_with_vector_store_error_still_returns_graph_facts(self):
        # Arrange -- vector store errors; graph returns a fact
        class ErroringVectorStore(FakeVectorStore):
            def search(self, query_embedding, limit, filters=None):
                raise VectorStoreError("backend down")

        similar_entity = {
            "entity_id": "neo4j",
            "entity_type": "Technology",
            "similarity": 0.92,
            "name": "Neo4j",
        }
        retriever, _ = _make_retriever(
            intent="hybrid",
            vector_store=ErroringVectorStore(),
            search_similar_results=[similar_entity],
            user_rels_results=[
                {
                    "relationship_type": "USES",
                    "entity_id": "neo4j",
                    "entity_type": "Technology",
                    "properties": {},
                }
            ],
        )

        # Act
        result = await retriever.retrieve(
            query="What graph database concepts do I know?", user_id="User"
        )

        # Assert -- graph facts present despite vector store failure
        assert len(result.facts) >= 1
        assert result.facts[0].object == "neo4j"


# ---------------------------------------------------------------------------
# TestFormatContext
# ---------------------------------------------------------------------------


class TestFormatContext:
    """format_context() produces LLM-ready strings from retrieved facts."""

    def _retriever(self) -> KnowledgeRetriever:
        """Build a retriever instance for direct method testing."""
        conn = FakeNeo4jConnection()
        emb = FakeEmbeddingProvider()
        graph_store = GraphStore(connection=conn, embedding_generator=emb)
        graph_store.search_similar_entities = lambda **kwargs: []  # type: ignore[method-assign]
        graph_store.get_user_relationships_to_entities = lambda **kwargs: []  # type: ignore[method-assign]
        graph_store.get_entity_neighborhood = lambda **kwargs: []  # type: ignore[method-assign]
        return KnowledgeRetriever(
            config=build_test_config(),
            graph_store=graph_store,
        )

    def test_empty_facts_returns_no_knowledge_found_message(self):
        # Arrange
        retriever = self._retriever()

        # Act
        context = retriever.format_context([], "What do I know about Python?")

        # Assert
        assert "No relevant knowledge found" in context

    def test_graph_facts_appear_under_subject_heading(self):
        # Arrange
        retriever = self._retriever()
        facts = [
            build_retrieved_fact(
                subject="User",
                predicate="USES",
                object="Python",
                object_type="Technology",
                graph_distance=0,
            )
        ]

        # Act
        context = retriever.format_context(facts, "Python usage")

        # Assert
        assert "### User" in context
        assert "Python" in context
        assert "uses" in context  # predicate formatted lowercase

    def test_document_facts_appear_under_relevant_documents_heading(self):
        # Arrange
        retriever = self._retriever()
        doc_fact = build_retrieved_fact(
            subject="Document",
            subject_type="DocumentChunk",
            predicate="CONTAINS",
            object="Architecture Guide",
            object_type="markdown",
            properties={"text": "The system uses Neo4j.", "chunk_id": "c1", "source_id": "s1"},
            similarity_score=0.88,
            graph_distance=_VECTOR_DISTANCE_SENTINEL,
        )

        # Act
        context = retriever.format_context([doc_fact], "architecture")

        # Assert
        assert "### Relevant Documents" in context
        assert "Architecture Guide" in context

    def test_properties_excluded_from_formatting(self):
        # Arrange -- created_at, embedding, and ontology_version should not appear
        retriever = self._retriever()
        facts = [
            build_retrieved_fact(
                subject="User",
                predicate="USES",
                object="Python",
                properties={
                    "created_at": "2026-01-01",
                    "embedding": [0.1, 0.2],
                    "ontology_version": "1.0.0",
                    "proficiency": "expert",
                },
                graph_distance=0,
            )
        ]

        # Act
        context = retriever.format_context(facts, "skills")

        # Assert -- excluded keys not present, allowed key present
        assert "created_at" not in context
        assert "embedding" not in context
        assert "ontology_version" not in context
        assert "proficiency=expert" in context

    def test_total_facts_count_present_in_output(self):
        # Arrange
        retriever = self._retriever()
        facts = [
            build_retrieved_fact(subject="User", predicate="USES", object="Python"),
            build_retrieved_fact(subject="User", predicate="KNOWS", object="Alice"),
        ]

        # Act
        context = retriever.format_context(facts, "query")

        # Assert
        assert "Total facts: 2" in context

    def test_historical_intent_uses_vault_prose_header(self):
        """For historical (vault-only) intent, the formatted-context header
        must NOT frame the content as "from your graph" — that framing
        biases the model into treating the chunks as authoritative search
        results from the reasoning substrate, when they are actually
        prose excerpts from the vault sidecar (per ADR-010 invariant 4).
        """
        retriever = self._retriever()
        vault_fact = build_retrieved_fact(
            subject="VaultNote",
            subject_type="VaultSession",
            predicate="MENTIONS",
            object="Section Heading",
            object_type="VaultChunk",
            properties={"text": "Some vault prose content.", "path": "/v/x.md"},
            similarity_score=0.5,
            graph_distance=_VECTOR_DISTANCE_SENTINEL,
        )

        context = retriever.format_context([vault_fact], "what did we discuss", intent="historical")

        assert (
            "from your graph" not in context
        ), f"vault-only retrieval must not be framed as graph context; got: {context!r}"
        # Header should use prose/vault framing instead
        assert (
            "vault" in context.lower() or "prose" in context.lower()
        ), f"expected vault/prose framing in header; got: {context!r}"

    def test_non_historical_intent_keeps_graph_header(self):
        """Default (and non-historical) intents continue to use the
        existing 'Relevant knowledge from your graph' header — the bias
        framing is removed only on the vault-only path.
        """
        retriever = self._retriever()
        fact = build_retrieved_fact(
            subject="User",
            predicate="USES",
            object="Python",
            graph_distance=0,
        )

        for intent in ("hybrid", "relational", "factual", None):
            context = retriever.format_context([fact], "query", intent=intent)
            assert (
                "Relevant knowledge from your graph" in context
            ), f"intent={intent!r} must keep the graph header; got: {context!r}"

    def test_query_text_appears_in_header(self):
        # Arrange
        retriever = self._retriever()
        facts = [build_retrieved_fact()]

        # Act
        context = retriever.format_context(facts, "my Python skills")

        # Assert
        assert "my Python skills" in context

    # -----------------------------------------------------------------------
    # Fix C (P1 #6): intent="historical" must render as plain prose
    # -----------------------------------------------------------------------

    def _make_doc_fact(
        self, title: str = "Vault Note", text: str = "Some vault prose."
    ) -> "RetrievedFact":
        """Build a document-class fact (graph_distance == sentinel) for formatting tests."""
        return build_retrieved_fact(
            subject="VaultNote",
            subject_type="VaultChunk",
            predicate="CONTAINS",
            object=title,
            object_type="markdown",
            properties={"text": text},
            similarity_score=0.82,
            graph_distance=_VECTOR_DISTANCE_SENTINEL,
        )

    def test_historical_intent_omits_relevant_documents_subheader(self):
        """intent='historical' must not emit '### Relevant Documents'."""
        retriever = self._retriever()
        fact = self._make_doc_fact()

        context = retriever.format_context([fact], "what happened", intent="historical")

        assert "### Relevant Documents" not in context

    def test_historical_intent_omits_doc_n_prefix(self):
        """intent='historical' must not emit '[doc-N]' prefixes."""
        retriever = self._retriever()
        fact = self._make_doc_fact()

        context = retriever.format_context([fact], "what happened", intent="historical")

        assert "[doc-" not in context

    def test_historical_intent_omits_similarity_score(self):
        """intent='historical' must not emit 'similarity: 0.XX' strings."""
        retriever = self._retriever()
        fact = self._make_doc_fact()

        context = retriever.format_context([fact], "what happened", intent="historical")

        assert "similarity: 0." not in context

    def test_historical_intent_omits_total_facts_footer(self):
        """intent='historical' must not emit the 'Total facts: N' footer."""
        retriever = self._retriever()
        fact = self._make_doc_fact()

        context = retriever.format_context([fact], "what happened", intent="historical")

        assert "Total facts:" not in context

    def test_historical_intent_includes_chunk_text_as_plain_prose(self):
        """intent='historical' must include the chunk text itself in plain form."""
        retriever = self._retriever()
        fact = self._make_doc_fact(text="The user discussed their learning goals.")

        context = retriever.format_context([fact], "what happened", intent="historical")

        assert "The user discussed their learning goals." in context

    def test_non_historical_intent_retains_tool_result_formatting(self):
        """Non-historical intent must keep the scored-result format (doc-N, similarity, Total facts)."""
        retriever = self._retriever()
        fact = self._make_doc_fact()

        for intent in ("relational", "hybrid", "factual", None):
            context = retriever.format_context([fact], "query", intent=intent)
            assert "### Relevant Documents" in context, f"intent={intent!r} lost subheader"
            assert "[doc-1]" in context, f"intent={intent!r} lost doc prefix"
            assert "similarity: 0." in context, f"intent={intent!r} lost similarity score"
            assert "Total facts:" in context, f"intent={intent!r} lost footer"


# ---------------------------------------------------------------------------
# TestRetrieveMistContext
# ---------------------------------------------------------------------------

_SEEDED_IDENTITY_RAW = {
    "identity": {
        "id": "mist-identity",
        "display_name": "MIST",
        "pronouns": "she/her",
        "self_concept": "A cognitive architecture for personal knowledge.",
    },
    "traits": [
        {"id": "trait-warm", "display_name": "Warm", "axis": "Persona", "description": "Friendly."},
    ],
    "capabilities": [
        {"id": "cap-tool-use", "display_name": "Tool use", "description": "MCP tools."},
    ],
    "preferences": [
        {
            "id": "pref-no-emoji",
            "display_name": "No emoji",
            "enforcement": "absolute",
            "context": "Hard rule.",
        },
        {
            "id": "pref-no-ai-slop",
            "display_name": "No slop",
            "enforcement": "absolute",
            "context": "Hard rule.",
        },
    ],
}


def _make_identity_retriever() -> KnowledgeRetriever:
    """Build a KnowledgeRetriever wired for identity-intent retrieval tests."""
    from unittest.mock import MagicMock

    conn = FakeNeo4jConnection()
    emb = FakeEmbeddingProvider()
    graph_store = GraphStore(connection=conn, embedding_generator=emb)
    # Replace with a sync stub — get_mist_identity_context is sync on GraphStore.
    graph_store.get_mist_identity_context = MagicMock(return_value=_SEEDED_IDENTITY_RAW)  # type: ignore[method-assign]

    classifier = StubQueryClassifier("identity")

    return KnowledgeRetriever(
        config=build_test_config(),
        graph_store=graph_store,
        vector_store=None,
        query_classifier=classifier,
        embedding_provider=emb,
    )


class TestRetrieveMistContext:
    """Cluster 3: retrieve_mist_context pulls MistIdentity + edges; identity intent routes here."""

    @pytest.mark.asyncio
    async def test_returns_mist_context_object(self):
        from backend.chat.mist_context import MistContext

        retriever = _make_identity_retriever()
        ctx = await retriever.retrieve_mist_context()
        assert isinstance(ctx, MistContext)
        assert ctx.display_name == "MIST"
        assert ctx.pronouns == "she/her"

    @pytest.mark.asyncio
    async def test_includes_all_traits(self):
        retriever = _make_identity_retriever()
        ctx = await retriever.retrieve_mist_context()
        trait_names = {t.display_name for t in ctx.traits}
        assert trait_names == {"Warm"}

    @pytest.mark.asyncio
    async def test_includes_absolute_preferences(self):
        retriever = _make_identity_retriever()
        ctx = await retriever.retrieve_mist_context()
        pref_ids = {p.id for p in ctx.preferences}
        assert "pref-no-emoji" in pref_ids
        assert "pref-no-ai-slop" in pref_ids

    @pytest.mark.asyncio
    async def test_identity_intent_routes_to_mist_context_retrieval(self):
        """retrieve() with identity-classified query returns formatted persona block."""
        retriever = _make_identity_retriever()
        result = await retriever.retrieve(
            query="what are your preferences?",
            user_id="User",
        )
        assert result.intent == "identity"
        # Formatted context should contain persona content.
        assert "MIST" in result.formatted_context
        assert "No emoji" in result.formatted_context
        assert "No slop" in result.formatted_context
        # No facts list for identity intent — persona surfaces via formatted_context.
        assert result.facts == []

    @pytest.mark.asyncio
    async def test_identity_intent_does_not_require_mcp(self):
        retriever = _make_identity_retriever()
        result = await retriever.retrieve(query="who are you?", user_id="User")
        assert result.requires_mcp is False


# ---------------------------------------------------------------------------
# Cluster 5 — retrieval_candidates observability record
# ---------------------------------------------------------------------------


class TestRetrievalCandidatesObservability:
    """retrieve() emits one `phase: retrieval_candidates` JSONL record per call
    when a DebugJSONLLogger with the retrieval_candidates gate open is wired in.
    """

    def _logger(self, path):
        from backend.debug_jsonl_logger import DebugJSONLLogger

        return DebugJSONLLogger(path)

    def _read_jsonl(self, path) -> list[dict]:
        import json as _json

        return [
            _json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]

    @pytest.mark.asyncio
    async def test_noop_when_debug_logger_is_none(self, tmp_path, monkeypatch):
        """Baseline: no logger wired -> no file, no error."""
        monkeypatch.setenv("MIST_DEBUG_RETRIEVAL_JSONL", "1")
        retriever, _ = _make_retriever(intent="relational", search_similar_results=[])

        await retriever.retrieve(query="hello", user_id="User")
        # Nothing to assert except absence of error; the retriever has no logger.

    @pytest.mark.asyncio
    async def test_emits_record_when_gate_open(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MIST_DEBUG_RETRIEVAL_JSONL", "1")
        path = tmp_path / "d.jsonl"
        debug_logger = self._logger(path)

        retriever, _ = _make_retriever(
            intent="relational",
            search_similar_results=[
                {"entity_id": "python", "similarity": 0.92, "entity_type": "Technology"},
                {"entity_id": "rust", "similarity": 0.71, "entity_type": "Technology"},
            ],
            user_rels_results=[
                {
                    "entity_id": "python",
                    "entity_type": "Technology",
                    "relationship_type": "USES",
                    "properties": {},
                }
            ],
        )
        retriever._debug_logger = debug_logger  # wire after factory

        await retriever.retrieve(
            query="what do I know about python",
            user_id="User",
            session_id="sess-A",
            event_id="evt-A",
        )

        records = self._read_jsonl(path)
        assert len(records) == 1
        rec = records[0]
        assert rec["phase"] == "retrieval_candidates"
        assert rec["query"] == "what do I know about python"
        assert rec["intent"] == "relational"
        assert rec["session_id"] == "sess-A"
        assert rec["event_id"] == "evt-A"
        assert rec["graph_candidate_count"] == 2
        assert rec["graph_candidates"][0]["entity_id"] == "python"
        assert rec["graph_candidates"][0]["similarity"] == 0.92
        assert rec["vector_candidate_count"] == 0  # relational intent skips vector

    @pytest.mark.asyncio
    async def test_no_record_when_gate_closed_even_with_logger(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MIST_DEBUG_RETRIEVAL_JSONL", raising=False)
        path = tmp_path / "d.jsonl"
        debug_logger = self._logger(path)

        retriever, _ = _make_retriever(
            intent="relational",
            search_similar_results=[],
        )
        retriever._debug_logger = debug_logger

        await retriever.retrieve(query="anything", user_id="User")

        assert not path.exists() or path.read_text() == ""

    @pytest.mark.asyncio
    async def test_empty_candidate_pools_still_emit_record(self, tmp_path, monkeypatch):
        """A 'no candidates' retrieval is still diagnostically useful — it
        tells the operator the query was issued but nothing matched.
        """
        monkeypatch.setenv("MIST_DEBUG_RETRIEVAL_JSONL", "1")
        path = tmp_path / "d.jsonl"
        debug_logger = self._logger(path)

        retriever, _ = _make_retriever(
            intent="relational",
            search_similar_results=[],
        )
        retriever._debug_logger = debug_logger

        await retriever.retrieve(
            query="rare query that matches nothing",
            user_id="User",
            session_id="sess-B",
        )

        records = self._read_jsonl(path)
        assert len(records) == 1
        assert records[0]["graph_candidate_count"] == 0
        assert records[0]["vector_candidate_count"] == 0
        assert records[0]["final_count"] == 0
        assert records[0]["query"] == "rare query that matches nothing"
