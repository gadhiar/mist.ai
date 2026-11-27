"""A graph store over a case's approved life facts, so the real retriever runs with no Neo4j.

The renderer builds MIST's handler through `build_conversation_handler`, which reads
`graph_store.connection` and `graph_store.embedding_generator` and builds a real Neo4j
connection when it is handed no store. `FixtureGraphStore` therefore subclasses `GraphStore`
over `FakeNeo4jConnection`, as `scripts/model_bench/probes/extraction.py` does, and answers
the five methods `KnowledgeRetriever` calls (`search_similar_entities`,
`get_user_relationships_to_entities`, `get_entity_neighborhood`, `search_document_chunks` and
`get_mist_identity_context`) from `rec-life/1` facts and a persona export, so retrieval in C0
is MIST's own code over the case's memory.

A fact is one edge, `subject -[PREDICATE]-> value`, so facts render as structured lines
(subject, predicate, value), never prose. Entity similarity comes from the injected embedder:
the real all-MiniLM-L6-v2 in the backend image, or `ConceptEmbedder` where no model is present.

Public API:
    `ConceptEmbedder(concepts=None, dimension=384)`: a deterministic embedder of fixed vectors.
    `FixtureGraphStore(facts, persona=..., embedding_generator=...)`: the graph store.
    `EmptyVectorStore()`: a vector store with no documents.
    `facts_for_case(case, life_facts)`: the approved facts a case's memory names.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Mapping, Sequence

from backend.interfaces import EmbeddingProvider
from backend.knowledge.storage.graph_store import GraphStore
from backend.knowledge.storage.partitions import USER_ENTITY_ID
from tests.mocks.neo4j import FakeNeo4jConnection

EMBEDDING_DIMENSION = 384
"""The dimension of all-MiniLM-L6-v2, which the vault sidecar's vector table is built for."""

VALUE_ENTITY_TYPE = "Attribute"
"""The entity type of a fact's value end; its subject end takes the fact's kind."""

_TOKEN = re.compile(r"[a-z0-9]+")
_HASH_WEIGHT = 0.3
_BIAS = 0.01


class ConceptEmbedder:
    """Fixed vectors: one dimension per named concept, hashed dimensions for other words.

    A word listed under a concept adds 1.0 to that concept's dimension, so a paraphrase that
    shares a concept with a fact ("born" and "birthday") scores high; any other word adds 0.3 to
    a dimension chosen by its sha256, so unrelated texts score near zero. Every vector carries a
    small constant in its last dimension, so no text embeds to zero, and is scaled to unit
    length. Nothing depends on Python's per-process hash seed.
    """

    def __init__(
        self,
        concepts: Mapping[str, Sequence[str]] | None = None,
        *,
        dimension: int = EMBEDDING_DIMENSION,
    ) -> None:
        names = sorted(concepts or {})
        if len(names) + 2 > dimension:
            raise ValueError(f"{len(names)} concepts do not fit {dimension} dimensions")
        self.dimension = dimension
        self._concept_of: dict[str, int] = {}
        for index, name in enumerate(names):
            for word in (concepts or {})[name]:
                self._concept_of[word.lower()] = index
        self._hashed_from = len(names)

    def generate_embedding(self, text: str) -> list[float]:
        """Embed `text` as the class docstring describes."""
        vector = [0.0] * self.dimension
        span = self.dimension - self._hashed_from - 1
        for token in _TOKEN.findall(text.lower()):
            concept = self._concept_of.get(token)
            if concept is not None:
                vector[concept] += 1.0
                continue
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            vector[self._hashed_from + int.from_bytes(digest[:4], "big") % span] += _HASH_WEIGHT
        vector[-1] += _BIAS
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector]

    def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Embed each text in order."""
        return [self.generate_embedding(text) for text in texts]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


def relationship_type(predicate: str) -> str:
    """The graph relationship type of a predicate: upper snake case, as the ontology writes."""
    return "_".join(_TOKEN.findall(predicate.lower())).upper() or "RELATED_TO"


def facts_for_case(case: Mapping, life_facts: Iterable[Mapping]) -> list[dict]:
    """Return the approved facts the case's memory lists, in the case's order.

    Raises:
        KeyError: The case names a fact id the life-facts sheet does not hold; the message names
            the id only.
    """
    by_id = {fact["fact_id"]: dict(fact) for fact in life_facts}
    wanted = case["state"]["memories"]["facts"]
    missing = [fact_id for fact_id in wanted if fact_id not in by_id]
    if missing:
        raise KeyError(f"life facts missing for the case: {', '.join(missing)}")
    return [by_id[fact_id] for fact_id in wanted]


class FixtureGraphStore(GraphStore):
    """A `GraphStore` whose retriever-facing reads answer from facts, never from Neo4j.

    Writes still reach the inherited `FakeNeo4jConnection`, which records and discards them.
    """

    def __init__(
        self,
        facts: Sequence[Mapping],
        *,
        persona: Mapping,
        embedding_generator: EmbeddingProvider,
    ) -> None:
        super().__init__(FakeNeo4jConnection(), embedding_generator)
        self._facts = [dict(fact) for fact in facts]
        self._persona = persona
        self._entity_types: dict[str, str] = {}
        texts: dict[str, list[str]] = {}
        for fact in self._facts:
            line = _fact_line(fact)
            self._entity_types.setdefault(fact["subject"], str(fact["kind"]).capitalize())
            self._entity_types.setdefault(fact["value"], VALUE_ENTITY_TYPE)
            for entity in (fact["subject"], fact["value"]):
                texts.setdefault(entity, []).append(line)
        # Embedded once, in a fixed order, so every query sees the same vectors.
        self._entity_vectors = {
            entity: embedding_generator.generate_embedding(" ".join(lines))
            for entity, lines in sorted(texts.items())
        }

    @property
    def facts(self) -> list[dict]:
        """The facts this store answers from."""
        return [dict(fact) for fact in self._facts]

    def ensure_mist_identity(self) -> None:
        """Do nothing: the persona comes from the export, not from a seeded node."""

    def get_mist_identity_context(self) -> dict:
        """Return the persona export, which is the live graph's own identity context."""
        return {
            "identity": dict(self._persona.get("identity", {})),
            "traits": [dict(row) for row in self._persona.get("traits", [])],
            "capabilities": [dict(row) for row in self._persona.get("capabilities", [])],
            "preferences": [dict(row) for row in self._persona.get("preferences", [])],
        }

    def search_similar_entities(
        self, query_text: str, limit: int = 10, similarity_threshold: float = 0.7
    ) -> list[dict]:
        """Rank fact entities by cosine similarity to the query, best first, ties by id."""
        query = self.embedding_generator.generate_embedding(query_text)
        scored = [
            (_cosine(query, vector), entity) for entity, vector in self._entity_vectors.items()
        ]
        kept = sorted(
            (pair for pair in scored if pair[0] >= similarity_threshold),
            key=lambda pair: (-pair[0], pair[1]),
        )
        return [
            {
                "entity_id": entity,
                "entity_type": self._entity_types[entity],
                "similarity": score,
                "properties": {"id": entity},
            }
            for score, entity in kept[:limit]
        ]

    def get_user_relationships_to_entities(
        self, user_id: str, entity_ids: list[str], relationship_types: list[str] | None = None
    ) -> list[dict]:
        """Return the facts whose subject is the user and whose value is one of `entity_ids`."""
        wanted = set(entity_ids)
        rows = []
        for fact in self._facts:
            rel = relationship_type(fact["predicate"])
            if not _is_user(fact["subject"], user_id) or fact["value"] not in wanted:
                continue
            if relationship_types and rel not in relationship_types:
                continue
            rows.append(
                {
                    "user_id": user_id,
                    "entity_id": fact["value"],
                    "entity_type": VALUE_ENTITY_TYPE,
                    "relationship_type": rel,
                    "properties": {},
                    "direction": "outgoing",
                }
            )
        return rows

    def get_entity_neighborhood(
        self, entity_id: str, max_hops: int = 2, relationship_types: list[str] | None = None
    ) -> list[dict]:
        """Return every fact edge that touches `entity_id`, one hop each."""
        if not isinstance(max_hops, int) or max_hops < 1 or max_hops > 5:
            raise ValueError(f"max_hops must be an integer between 1 and 5, got {max_hops}")
        rows = []
        for fact in self._facts:
            rel = relationship_type(fact["predicate"])
            if entity_id not in (fact["subject"], fact["value"]):
                continue
            if relationship_types and rel not in relationship_types:
                continue
            rows.append(
                {
                    "path_length": 1,
                    "source": fact["subject"],
                    "source_type": self._entity_types[fact["subject"]],
                    "relationship": rel,
                    "target": fact["value"],
                    "target_type": self._entity_types[fact["value"]],
                    "properties": {},
                }
            )
        return rows

    def search_document_chunks(
        self, query_text: str, limit: int = 5, similarity_threshold: float = 0.7
    ) -> list[dict]:
        """Return nothing: the eval holds no ingested documents."""
        return []


def _fact_line(fact: Mapping) -> str:
    aliases = " ".join(fact.get("aliases") or ())
    parts = (fact["subject"], fact["predicate"], fact["value"], aliases)
    return " ".join(part for part in parts if part)


def _is_user(subject: str, user_id: str) -> bool:
    return subject.casefold() in {user_id.casefold(), USER_ENTITY_ID.casefold()}


class EmptyVectorStore:
    """A `VectorStoreProvider` with no documents, so the factory builds no LanceDB store."""

    def store_chunks(self, chunks: list) -> list[str]:
        """Store nothing; no ids."""
        return []

    def search(
        self, query_embedding: list[float], limit: int = 10, filters: dict | None = None
    ) -> list:
        """Find nothing."""
        return []

    def delete_by_source(self, source_id: str) -> int:
        """Delete nothing."""
        return 0

    def get_chunk(self, chunk_id: str) -> None:
        """Hold no chunk."""
        return None

    def count(self) -> int:
        """Hold no chunks."""
        return 0
