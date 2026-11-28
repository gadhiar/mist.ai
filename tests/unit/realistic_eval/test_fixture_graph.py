"""The fixture graph answers MIST's real retriever from approved life facts, with no Neo4j."""

from __future__ import annotations

import json

import pytest

from backend.factories import build_knowledge_retriever
from backend.knowledge.storage import neo4j_connection
from scripts.realistic_eval.fixture_graph import (
    ConceptEmbedder,
    EmptyVectorStore,
    FixtureGraphStore,
    facts_for_case,
)
from tests.mocks.config import build_test_config

CONCEPTS = {
    "birthday": ["birthday", "born", "birth"],
    "sister": ["sister", "lena"],
    "lake": ["lake", "verna", "trip", "cabin"],
}

FACTS = [
    {
        "schema": "rec-life/1",
        "fact_id": "person.sister",
        "kind": "person",
        "subject": "user",
        "predicate": "has sister",
        "value": "Lena",
        "source_ref": "synthetic",
        "approved_by": "tester",
        "approved_on": "2026-03-01",
    },
    {
        "schema": "rec-life/1",
        "fact_id": "event.sister-birthday",
        "kind": "event",
        "subject": "Lena",
        "predicate": "birthday",
        "value": "June 4",
        "aliases": ["born"],
        "source_ref": "synthetic",
        "approved_by": "tester",
        "approved_on": "2026-03-01",
    },
    {
        "schema": "rec-life/1",
        "fact_id": "event.lake-verna-trip",
        "kind": "event",
        "subject": "user",
        "predicate": "plans trip",
        "value": "Lake Verna",
        "source_ref": "synthetic",
        "approved_by": "tester",
        "approved_on": "2026-03-01",
    },
]


@pytest.fixture
def persona(fixtures_dir):
    return json.loads((fixtures_dir / "synthetic_persona.json").read_text(encoding="utf-8"))


@pytest.fixture
def no_neo4j(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a Neo4jConnection was constructed")

    monkeypatch.setattr(neo4j_connection.Neo4jConnection, "__init__", refuse)


def _store(persona, facts=FACTS):
    return FixtureGraphStore(facts, persona=persona, embedding_generator=ConceptEmbedder(CONCEPTS))


def test_concept_embedder_is_deterministic_and_unit_length():
    embedder = ConceptEmbedder(CONCEPTS)
    first = embedder.generate_embedding("when was lena born")
    assert first == ConceptEmbedder(CONCEPTS).generate_embedding("when was lena born")
    assert len(first) == 384
    assert abs(sum(v * v for v in first) - 1.0) < 1e-9


def test_paraphrase_hits_and_unrelated_query_misses(persona, no_neo4j):
    store = _store(persona)
    hits = store.search_similar_entities("when was my sister born", similarity_threshold=0.3)
    assert hits and hits[0]["entity_id"] in {"Lena", "June 4"}
    assert store.search_similar_entities("quantum chromodynamics", similarity_threshold=0.3) == []


def test_user_relationships_and_neighborhood(persona, no_neo4j):
    store = _store(persona)
    rels = store.get_user_relationships_to_entities("user", ["Lena", "June 4"])
    assert [(r["entity_id"], r["relationship_type"]) for r in rels] == [("Lena", "HAS_SISTER")]
    hood = store.get_entity_neighborhood("Lena", max_hops=2)
    assert {(r["source"], r["relationship"], r["target"]) for r in hood} == {
        ("user", "HAS_SISTER", "Lena"),
        ("Lena", "BIRTHDAY", "June 4"),
    }
    with pytest.raises(ValueError):
        store.get_entity_neighborhood("Lena", max_hops=0)


def test_persona_comes_from_the_export(persona, no_neo4j):
    store = _store(persona)
    assert store.get_mist_identity_context() == persona
    assert store.search_document_chunks("anything") == []


@pytest.mark.asyncio
async def test_real_retriever_reads_the_facts(persona, no_neo4j):
    store = _store(persona)
    retriever = build_knowledge_retriever(
        config=build_test_config(),
        graph_store=store,
        vector_store=EmptyVectorStore(),
        embedding_provider=store.embedding_generator,
    )
    result = await retriever.retrieve("when is lena's birthday", similarity_threshold=0.3)
    assert "June 4" in result.formatted_context
    assert await retriever.retrieve_mist_context() is not None


def test_facts_for_case_keeps_case_order_and_names_missing_ids():
    case = {"state": {"memories": {"facts": ["event.sister-birthday", "person.sister"]}}}
    assert [f["fact_id"] for f in facts_for_case(case, FACTS)] == [
        "event.sister-birthday",
        "person.sister",
    ]
    case["state"]["memories"]["facts"].append("place.nowhere")
    with pytest.raises(KeyError, match="place.nowhere"):
        facts_for_case(case, FACTS)
