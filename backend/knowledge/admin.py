"""Admin operations for MIST knowledge graph.

Functions for the `scripts/mist_admin.py` CLI: seed application, graph
introspection, full-graph dump, safety-guarded reset, and stack health probes.
All seed writes are idempotent (MERGE with ON CREATE / ON MATCH branches) and
auto-attach seed metadata (confidence=1.0, temporal_status=current,
event_id=seed, provenance=seed, first_seen_at, last_seen_at).

Spec: ~/.claude/plans/nimble-forage-cinder.md Parts 1-3.
"""

from __future__ import annotations

import json
import logging
import socket
import urllib.error
import urllib.request
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from backend.errors import Neo4jConnectionError, Neo4jQueryError, SeedSourceError
from backend.interfaces import GraphConnection
from backend.knowledge.embeddings.embedding_text import embedding_text_for
from backend.knowledge.graph_artifact import GraphArtifactError, build_artifact
from backend.knowledge.ontologies import EDGE_TYPES_BY_NAME, EXTRACTABLE_RELATIONSHIP_TYPES
from backend.knowledge.seed.models import SeedDocument
from backend.knowledge.storage.partitions import (
    ENTITY_LABEL,
    PROVENANCE_LABEL,
    SELF_MODEL_LABEL,
    SELF_MODEL_TYPES,
)
from backend.knowledge.version_stamps import (
    EXTRACTION_VERSION,
    ONTOLOGY_VERSION,
    compose_model_hash,
)

logger = logging.getLogger(__name__)

SEED_METADATA_FIELDS = (
    "confidence",
    "temporal_status",
    "event_id",
    "provenance",
    "first_seen_at",
    "last_seen_at",
)


def _seed_metadata(now_iso: str) -> dict[str, Any]:
    """Return the standard seed-metadata dict applied to every seeded node/rel.

    `first_seen_at` is create-only (see `_split_seed_metadata`); the rest apply on
    both CREATE and MATCH so that re-seeding enforces the YAML as source of truth
    and seed-metadata fields land even if the node was pre-created by a factory
    (e.g., `gs.ensure_mist_identity()` during backend startup).
    """
    return {
        "confidence": 1.0,
        "temporal_status": "current",
        "event_id": "seed",
        "provenance": "seed",
        "first_seen_at": now_iso,
        "last_seen_at": now_iso,
    }


def _split_seed_metadata(meta: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split seed metadata into create-only (first_seen_at) and merge (everything else)."""
    create_only = {"first_seen_at": meta["first_seen_at"]}
    merge = {k: v for k, v in meta.items() if k != "first_seen_at"}
    return create_only, merge


def load_seed_yaml(path: Path | str) -> dict[str, Any]:
    """Load and return the seed_data.yaml contents as a dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Seed file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Seed file must be a YAML mapping at root: {path}")
    return data


# ---------------------------------------------------------------------------
# Seed writers
# ---------------------------------------------------------------------------


def ensure_schema(connection: GraphConnection) -> dict[str, int]:
    """Idempotently create the Neo4j constraints + vector index needed for
    extraction, curation, and hybrid retrieval.

    Mirrors `GraphStore.initialize_schema()` but runs against a raw connection
    so admin seed doesn't require building a full GraphStore (which has heavy
    sentence-transformers dependencies). Index creation uses `IF NOT EXISTS`.
    """
    counts = {"constraints": 0, "indexes": 0, "vector_indexes": 0}
    for cypher in (
        "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (e:__Entity__) REQUIRE e.id IS UNIQUE",
        "CREATE CONSTRAINT provenance_id_unique IF NOT EXISTS FOR (p:__Provenance__) REQUIRE p.id IS UNIQUE",
        "CREATE CONSTRAINT selfmodel_id_unique IF NOT EXISTS FOR (s:__SelfModel__) REQUIRE s.id IS UNIQUE",
    ):
        connection.execute_write(cypher)
        counts["constraints"] += 1
    for cypher in (
        "CREATE INDEX entity_type_idx IF NOT EXISTS FOR (e:__Entity__) ON (e.entity_type)",
        "CREATE INDEX provenance_type_idx IF NOT EXISTS FOR (p:__Provenance__) ON (p.entity_type)",
        "CREATE INDEX selfmodel_type_idx IF NOT EXISTS FOR (s:__SelfModel__) ON (s.entity_type)",
    ):
        connection.execute_write(cypher)
        counts["indexes"] += 1
    # C1: per-predicate relationship range index on the engine's probe key.
    # Neo4j 5 Community supports relationship range indexes; booleans like
    # is_latest_belief are deliberately NOT indexed (poor selectivity) --
    # reads stay entity-anchored.
    for rel_name in EXTRACTABLE_RELATIONSHIP_TYPES:
        connection.execute_write(
            f"CREATE INDEX rel_{rel_name.lower()}_src_utt_idx IF NOT EXISTS "
            f"FOR ()-[r:{rel_name}]-() ON (r.source_utterance_id)"
        )
        counts["indexes"] += 1
    vector_cypher = (
        "CREATE VECTOR INDEX entity_embeddings IF NOT EXISTS "
        "FOR (e:__Entity__) ON e.embedding "
        "OPTIONS {indexConfig: {"
        "`vector.dimensions`: 384, "
        "`vector.similarity_function`: 'cosine'}}"
    )
    try:
        connection.execute_write(vector_cypher)
        counts["vector_indexes"] += 1
    except Neo4jQueryError:
        pass  # Older Neo4j or index already exists with different config.
    return counts


def _find_document_by_partition(documents: list[SeedDocument], partition: str) -> SeedDocument:
    """Return the sole seed document carrying `partition`.

    Raises:
        SeedSourceError: Zero or more than one document carries `partition`.
            R1.4's real source is exactly one identity document
            (`seed/mist.md`, SELF_MODEL_LABEL) and one user document
            (`seed/user.md`, ENTITY_LABEL); ambiguity here is a
            seed-authoring bug, not something to silently resolve by
            picking the first match.
    """
    matches = [d for d in documents if d.partition == partition]
    if len(matches) != 1:
        raise SeedSourceError(
            f"Expected exactly one seed document with partition {partition!r}, "
            f"found {len(matches)} ({[str(d.source_path) for d in matches]})"
        )
    return matches[0]


async def bootstrap_vault_from_seed(
    vault_writer: Any,
    documents: list[SeedDocument],
    rendered_at: str | None = None,
) -> dict[str, str]:
    """Render `identity/mist.md` and `users/<id>.md` from the versioned seed source.

    R1.4 Task 10: repointed from the retired `scripts/seed_data.yaml` dict
    onto `documents: list[SeedDocument]` (`load_seed_documents` over
    `mist-memory/seed/`). Each document's body is written VERBATIM to its
    target vault note rather than assembled from structured per-field dicts
    -- the seed source is authored directly as the note content (`seed/
    mist.md`'s body IS `identity/mist.md`'s body; `seed/user.md`'s body IS
    `users/user.md`'s body; verified byte-identical against both live notes
    before this task landed). The identity document (partition
    SELF_MODEL_LABEL) goes through the new `VaultWriter.upsert_identity_body`;
    the user document (partition ENTITY_LABEL) goes through the existing
    `VaultWriter.upsert_user`, using `source_path.stem` as the user id
    (`mist-memory/seed/user.md` -> user_id `"user"`, matching the retired
    `users/user.md`'s own `user_id` frontmatter field).

    Idempotent. `upsert_identity_body` and `upsert_user` both respect
    `authored_by in {user, user-edit}` and preserve user edits (ADR-010
    Invariant 5).

    Args:
        vault_writer: Started VaultWriter instance.
        documents: Parsed seed documents (`load_seed_documents` output).
        rendered_at: Optional ISO 8601 timestamp string threaded to the
            writer so the seeded identity/user notes are byte-reproducible.
            The seeded `users/<id>.md` is read into the chat system prompt;
            pinning this value makes the F2 replay chain deterministic. None
            means wall-clock -- the unchanged production seed behavior.

    Returns:
        `{"identity_path": <abs>, "user_path": <abs>}`.

    Raises:
        SeedSourceError: `documents` does not carry exactly one
            SELF_MODEL_LABEL document and exactly one ENTITY_LABEL document.
        Whatever VaultWriter raises (typically VaultWriteError on irrecoverable
        filesystem or validation failures). The caller decides whether to
        propagate or swallow.
    """
    identity_doc = _find_document_by_partition(documents, SELF_MODEL_LABEL)
    user_doc = _find_document_by_partition(documents, ENTITY_LABEL)

    identity_path = await vault_writer.upsert_identity_body(
        body_markdown=identity_doc.body,
        source_path=str(identity_doc.source_path),
        rendered_at=rendered_at,
    )
    user_path = await vault_writer.upsert_user(
        user_id=user_doc.source_path.stem,
        body_markdown=user_doc.body,
        rendered_at=rendered_at,
    )
    return {"identity_path": identity_path, "user_path": user_path}


def apply_seed(
    connection: GraphConnection,
    seed_data: dict[str, Any],
    embedding_generator: Any = None,
) -> dict[str, int]:
    """Apply all seed facts idempotently. Returns counts per layer.

    Layers applied in order:
        1. MistIdentity singleton
        2. Traits / Capabilities / Preferences
        3. User entity
        4. Anchor entities
        5. Identity relationships (MistIdentity -> trait/cap/pref)
        6. Anchor relationships (user -> entity)
        7. Embeddings backfill (if `embedding_generator` provided)

    Each MERGE uses ON CREATE SET for immutable bootstrap fields and ON MATCH
    SET for seed-spec fields (Task 3 fix). Immutable properties (e.g., trait
    `mutable: false`) guard against accidental overwrite by the
    InternalKnowledgeDeriver.

    Without embeddings, vector retrieval returns zero matches on seeded
    entities; pass `embedding_generator` to populate the `embedding` property
    from each node's `display_name + description` text.
    """
    now = datetime.now(UTC).isoformat()
    ontology_version = seed_data.get("ontology_version", ONTOLOGY_VERSION)
    counts: dict[str, int] = {}

    schema_counts = ensure_schema(connection)
    counts["schema_objects"] = sum(schema_counts.values())

    counts["mist_identity"] = _seed_mist_identity(
        connection, seed_data["mist_identity"], ontology_version, now
    )
    counts["traits"] = _seed_internal_nodes(
        connection,
        seed_data.get("traits", []),
        label="MistTrait",
        ontology_version=ontology_version,
        now_iso=now,
        immutable=True,
    )
    counts["capabilities"] = _seed_internal_nodes(
        connection,
        seed_data.get("capabilities", []),
        label="MistCapability",
        ontology_version=ontology_version,
        now_iso=now,
    )
    counts["preferences"] = _seed_internal_nodes(
        connection,
        seed_data.get("preferences", []),
        label="MistPreference",
        ontology_version=ontology_version,
        now_iso=now,
    )
    counts["user"] = _seed_anchor_entity(connection, seed_data["user"], ontology_version, now)
    counts["entities"] = sum(
        _seed_anchor_entity(connection, entity, ontology_version, now)
        for entity in seed_data.get("entities", [])
    )
    counts["identity_relationships"] = _seed_identity_relationships(
        connection, seed_data.get("identity_relationships", []), ontology_version, now
    )
    counts["anchor_relationships"] = _seed_anchor_relationships(
        connection, seed_data.get("anchor_relationships", []), ontology_version, now
    )
    if embedding_generator is not None:
        counts["embeddings"] = _backfill_embeddings(connection, embedding_generator)
    return counts


def _backfill_embeddings(connection: GraphConnection, embedding_generator: Any) -> int:
    """Compute + SET embedding property on seeded nodes missing one.

    Uses `embedding_text_for` as the text to embed -- the same builder
    `_backfill_embeddings_for_seed` and `seed.gates.check_embeddings` use
    (I7 Task 1). Only touches nodes whose `provenance = 'seed'` so this is
    safe to re-run.
    """
    query = """
    MATCH (n:__Entity__)
    WHERE n.provenance = 'seed' AND n.embedding IS NULL
    RETURN n.id AS id,
           coalesce(n.display_name, n.name, n.id) AS display_name,
           n.description AS description,
           labels(n) AS labels
    """
    rows = connection.execute_query(query)
    if not rows:
        return 0
    for row in rows:
        text = embedding_text_for(row["display_name"], row["description"], row["id"])
        embedding = embedding_generator.generate_embedding(text)
        connection.execute_write(
            "MATCH (n:__Entity__ {id: $id}) SET n.embedding = $embedding",
            {"id": row["id"], "embedding": list(embedding)},
        )
    return len(rows)


def _backfill_embeddings_for_seed(
    connection: GraphConnection, embedding_generator: Any, seed_version: str
) -> int:
    """Compute + SET embedding property on seeded nodes (either partition) missing one.

    R1.4 Task 10: sibling to `_backfill_embeddings`, additive rather than a
    signature change to that (still separately used and tested) function.
    Matches on `seed_version` across the `:__Entity__|__SelfModel__` label
    union rather than `provenance='seed'` restricted to `:__Entity__`,
    because:

    1. `reseed()`'s wipe-then-apply cycle (Task 5) deletes every
       `seed_version`-stamped node left without a relationship
       (`_WIPE_NODES` in `seed/applier.py`), then recreates it via
       `_MERGE_NODE` (`ON CREATE SET n.created_at = $now, n += $properties`).
       That `properties` map carries the node's authored `SeedNode`
       properties plus `entity_type`, `seed_version`, `provenance='seed'`
       (KG-125) and `updated_at` (`apply_seed_documents`, the `properties =`
       dict in `seed/applier.py`), so both `seed_version` and `provenance`
       hold on every recreated node, in both partitions. What does NOT come
       back is `embedding`: the applier never writes it (`grep -n embedding
       backend/knowledge/seed/applier.py` -> a comment only), and a Neo4j
       node deletion keeps no properties. `seed_version = $seed_version` is
       the narrower of the two predicates: it names exactly the nodes the
       apply this function runs after has just stamped, where
       `provenance = 'seed'` also holds on a seed node of any other seed
       version and on a node the retired `apply_seed` wrote
       (`SEED_METADATA_FIELDS` includes `provenance`).
    2. The self-model partition (`:__SelfModel__`) is never also
       `:__Entity__` (Task 4's partition-routing fix), so
       `_backfill_embeddings`'s `MATCH (n:__Entity__)` structurally cannot
       reach it -- whatever either partition currently holds. That
       disjointness, not any particular node count, is what makes the label
       union required rather than cosmetic: `_backfill_embeddings` alone can
       never protect the self-model's embeddings. (When this function was
       written every embedded node happened to be `:__SelfModel__`; both
       partitions carry embedded nodes today. The counts moved, the argument
       did not.)

    Uses `display_name + description` as the embedded text, same as
    `_backfill_embeddings`; falls back to bare `id` when neither is present
    (a `SeedNode` that authors neither -- lower-quality embedding text, but a
    real one, not a missing one).

    Args:
        connection: Sync graph connection.
        embedding_generator: Provider exposing `generate_embedding(text)`.
        seed_version: The exact stamp `reseed`/`apply_seed_documents` just
            applied -- scopes the backfill to seed-owned nodes only, the
            same discipline the wipe itself uses (Task 5).

    Returns:
        Count of nodes embedded.
    """
    query = """
    MATCH (n:__Entity__|__SelfModel__)
    WHERE n.seed_version = $seed_version AND n.embedding IS NULL
    RETURN n.id AS id,
           coalesce(n.display_name, n.name, n.id) AS display_name,
           n.description AS description
    """
    rows = connection.execute_query(query, {"seed_version": seed_version})
    if not rows:
        return 0
    for row in rows:
        text = embedding_text_for(row["display_name"], row["description"], row["id"])
        embedding = embedding_generator.generate_embedding(text)
        connection.execute_write(
            "MATCH (n:__Entity__|__SelfModel__ {id: $id}) SET n.embedding = $embedding",
            {"id": row["id"], "embedding": list(embedding)},
        )
    return len(rows)


def _seed_mist_identity(
    connection: GraphConnection,
    identity: dict[str, Any],
    ontology_version: str,
    now_iso: str,
) -> int:
    """MERGE the MistIdentity singleton with full seed properties.

    Applies merge-params on both CREATE and MATCH so that properties land even if
    the node was pre-created by `gs.ensure_mist_identity()` during backend
    startup. `first_seen_at` is create-only.
    """
    meta = _seed_metadata(now_iso)
    create_only, merge_meta = _split_seed_metadata(meta)
    merge_params = {
        "ontology_version": ontology_version,
        **{k: v for k, v in identity.items() if k != "id"},
        **merge_meta,
    }
    query = """
    MERGE (m:__SelfModel__:MistIdentity {id: $id})
    ON CREATE SET m += $create_only, m += $merge_params
    ON MATCH SET m += $merge_params
    """
    connection.execute_write(
        query,
        {"id": identity["id"], "create_only": create_only, "merge_params": merge_params},
    )
    return 1


def _seed_internal_nodes(
    connection: GraphConnection,
    items: list[dict[str, Any]],
    label: str,
    ontology_version: str,
    now_iso: str,
    immutable: bool = False,
) -> int:
    """MERGE a list of MistTrait/Capability/Preference nodes.

    Applies merge-params on both branches so re-seeding enforces YAML spec.
    `immutable: false` prevents InternalKnowledgeDeriver from overwriting.
    """
    if not items:
        return 0
    meta = _seed_metadata(now_iso)
    create_only, merge_meta = _split_seed_metadata(meta)
    count = 0
    for item in items:
        merge_params = {
            "entity_type": label,
            "ontology_version": ontology_version,
            **{k: v for k, v in item.items() if k != "id"},
            **merge_meta,
        }
        if immutable:
            merge_params["mutable"] = False
        _assert_known_entity_label(label, context=f"seed node {item.get('id', '?')!r}")
        partition = SELF_MODEL_LABEL if label in SELF_MODEL_TYPES else "__Entity__"
        query = (
            f"MERGE (n:{partition} {{id: $id}}) "
            "ON CREATE SET n += $create_only, n += $merge_params "
            "ON MATCH SET n += $merge_params "
            f"SET n:{label}"
        )
        connection.execute_write(
            query,
            {
                "id": item["id"],
                "create_only": create_only,
                "merge_params": merge_params,
            },
        )
        count += 1
    return count


def _assert_known_entity_label(label: str, *, context: str) -> None:
    """Refuse Cypher label interpolation outside the ontology's node types.

    Labels cannot be parameterized; the closed ontology set is the
    allowlist that makes the f-string interpolation safe
    (deep review cypher-data-integrity-1).
    """
    from backend.knowledge.ontologies import ALL_NODE_TYPE_NAMES

    if label not in ALL_NODE_TYPE_NAMES:
        raise ValueError(
            f"Seed entity label {label!r} ({context}) is not a known ontology "
            "node type; refusing to interpolate it into Cypher."
        )


def _seed_anchor_entity(
    connection: GraphConnection,
    entity: dict[str, Any],
    ontology_version: str,
    now_iso: str,
) -> int:
    """MERGE a User or anchor entity with its scalar properties.

    Applies merge-params on both branches so seed-metadata (provenance,
    confidence, temporal_status, event_id) lands even if extraction pre-created
    the node. Seed acts as source of truth for domain properties (industry,
    category, vram_gb, etc.); extraction-derived fields NOT in seed YAML are
    preserved since Neo4j `+=` is a merge not a replace.
    """
    label = entity["entity_type"]
    _assert_known_entity_label(label, context=f"seed entity {entity.get('id', '?')!r}")
    meta = _seed_metadata(now_iso)
    create_only, merge_meta = _split_seed_metadata(meta)
    merge_params = {
        "ontology_version": ontology_version,
        **{k: v for k, v in entity.items() if k != "id"},
        **merge_meta,
    }
    # Label-safe MERGE: match on :__Entity__ {id} alone and SET the typed
    # label afterwards, so a pre-existing label-less node
    # (extraction-created) is HEALED instead of tripping the
    # entity_id_unique constraint (deep review cypher-data-integrity-2b).
    query = f"""
    MERGE (n:__Entity__ {{id: $id}})
    ON CREATE SET n += $create_only, n += $merge_params
    ON MATCH SET n += $merge_params
    SET n:{label}
    """
    connection.execute_write(
        query,
        {"id": entity["id"], "create_only": create_only, "merge_params": merge_params},
    )
    return 1


def _seed_identity_relationships(
    connection: GraphConnection,
    groups: list[dict[str, Any]],
    ontology_version: str,
    now_iso: str,
) -> int:
    """MERGE MistIdentity -> trait/capability/preference relationships."""
    count = 0
    for group in groups:
        source = group["source"]
        rel_type = group["type"]
        for target in group.get("targets", []):
            count += _merge_relationship(
                connection, source, rel_type, target, ontology_version, now_iso
            )
    return count


def _seed_anchor_relationships(
    connection: GraphConnection,
    rels: list[dict[str, Any]],
    ontology_version: str,
    now_iso: str,
) -> int:
    """MERGE user -> entity anchor relationships."""
    return sum(
        _merge_relationship(
            connection,
            rel["source"],
            rel["type"],
            rel["target"],
            ontology_version,
            now_iso,
        )
        for rel in rels
    )


def _merge_relationship(
    connection: GraphConnection,
    source_id: str,
    rel_type: str,
    target_id: str,
    ontology_version: str,
    now_iso: str,
) -> int:
    """MERGE a single relationship between two existing nodes (each in the
    :__Entity__ or :__SelfModel__ partition).

    Applies merge-params on both branches so seed metadata lands even if the
    relationship was pre-created by extraction. `first_seen_at` is create-only.
    """
    meta = _seed_metadata(now_iso)
    create_only, merge_meta = _split_seed_metadata(meta)
    merge_params = {"ontology_version": ontology_version, **merge_meta}
    # C1: seed edges satisfy the current-belief read filters and the engine's
    # fetch shape. 'seed' is the canonical synthetic source; NULL-valued
    # bitemporal fields are omitted (absent == null for every C1 read).
    create_only = {
        **create_only,
        "source_utterance_id": "seed",
        "recorded_at": now_iso,
        "is_latest_belief": True,
        "correction": False,
        "evidence": ["seed"],
    }
    # MERGE keys the seed VERSION so ON MATCH never clobbers engine-written
    # bitemporal versions between the same pair (post-C1 there can be many
    # edges per pair). Legacy seed edges get version_key='seed' via the
    # one-shot backfill, which the cutover runs BEFORE any re-seed.
    query = f"""
    MATCH (s:__Entity__|__SelfModel__ {{id: $source_id}}), (t:__Entity__|__SelfModel__ {{id: $target_id}})
    MERGE (s)-[r:{rel_type} {{version_key: 'seed'}}]->(t)
    ON CREATE SET r += $create_only, r += $merge_params
    ON MATCH SET r += $merge_params
    """
    result = connection.execute_write(
        query,
        {
            "source_id": source_id,
            "target_id": target_id,
            "create_only": create_only,
            "merge_params": merge_params,
        },
    )
    return 1 if result is not None else 0


# ---------------------------------------------------------------------------
# Graph introspection (stats)
# ---------------------------------------------------------------------------


def count_nodes_by_type(connection: GraphConnection) -> list[dict[str, Any]]:
    """Return node counts grouped by entity_type (excluding non-__Entity__ nodes)."""
    query = """
    MATCH (n:__Entity__)
    RETURN coalesce(n.entity_type, '(unspecified)') AS entity_type, count(n) AS count
    ORDER BY count DESC, entity_type ASC
    """
    return connection.execute_query(query)


def count_relationships_by_type(connection: GraphConnection) -> list[dict[str, Any]]:
    """Return relationship counts grouped by type (only between __Entity__ nodes)."""
    query = """
    MATCH (:__Entity__)-[r]->(:__Entity__)
    RETURN type(r) AS rel_type, count(r) AS count
    ORDER BY count DESC, rel_type ASC
    """
    return connection.execute_query(query)


def get_confidence_distribution(connection: GraphConnection) -> dict[str, Any]:
    """Return avg/min/max confidence across nodes and relationships."""
    node_query = """
    MATCH (n:__Entity__)
    WHERE n.confidence IS NOT NULL
    RETURN avg(n.confidence) AS avg, min(n.confidence) AS min,
           max(n.confidence) AS max, count(n) AS n
    """
    rel_query = """
    MATCH (:__Entity__)-[r]->(:__Entity__)
    WHERE r.confidence IS NOT NULL
    RETURN avg(r.confidence) AS avg, min(r.confidence) AS min,
           max(r.confidence) AS max, count(r) AS n
    """
    nodes = connection.execute_query(node_query)
    rels = connection.execute_query(rel_query)
    return {
        "nodes": nodes[0] if nodes else {},
        "relationships": rels[0] if rels else {},
    }


def find_orphan_relationships(connection: GraphConnection) -> list[dict[str, Any]]:
    """Return relationships where either endpoint is not an __Entity__.

    Strict orphan check (missing endpoints) is enforced by Neo4j referential
    integrity, so this surfaces label/type mismatches and malformed writes.
    """
    query = """
    MATCH (s)-[r]->(t)
    WHERE NOT s:__Entity__ OR NOT t:__Entity__
    RETURN labels(s) AS source_labels, type(r) AS rel_type,
           labels(t) AS target_labels, count(r) AS count
    LIMIT 100
    """
    return connection.execute_query(query)


def count_provenance(connection: GraphConnection) -> dict[str, int]:
    """Return counts of seeded vs derived (non-seed) __Entity__ nodes."""
    query = """
    MATCH (n:__Entity__)
    RETURN coalesce(n.provenance, '(none)') AS provenance, count(n) AS count
    """
    rows = connection.execute_query(query)
    return {row["provenance"]: row["count"] for row in rows}


# The extraction stamps: the three properties the seed-only cutover probe
# (`SEED_ONLY_PROBE_CYPHER` in backend/extraction_backlog/cutover.py) tests
# non-null to find an element an extraction writer touched. Named here rather
# than imported, so backend.knowledge does not depend on
# backend.extraction_backlog.
_EXTRACTION_STAMP_PROPERTIES = ("ontology_version", "extraction_version", "model_hash")


def _extraction_stamped(var: str) -> str:
    """Cypher: `var` carries at least one extraction stamp."""
    return "(" + " OR ".join(f"{var}.{p} IS NOT NULL" for p in _EXTRACTION_STAMP_PROPERTIES) + ")"


# The reset guard: every element `MATCH (n:__Entity__) DETACH DELETE n` would
# remove that lacks the seed applier's markers or carries an extraction
# writer's. It reads markers only -- `provenance`, `seed_version` and the three
# extraction stamps -- so it passes a seed element that a writer changed
# WITHOUT stamping it:
#   - confidence decay and orphan archiving, and `EmbeddingMaintenance`'s
#     embedding writes (registered disabled: `grep -n embedding_maintenance
#     backend/factories.py`): `grep -n 'SET e\.'
#     backend/knowledge/curation/confidence_decay.py
#     backend/knowledge/curation/orphan_detector.py
#     backend/knowledge/curation/embedding_maintenance.py`;
#   - skill proficiency: `grep -n 'SET e.proficiency'
#     backend/knowledge/curation/skill_derivation.py`;
#   - `CurationGraphWriter._upsert_entity`'s ON MATCH (confidence,
#     display_name, description, updated_at; no stamp) when the statement
#     carries no EXTRACTED_FROM clause; with one, the EXTRACTED_FROM edge
#     lacks `seed_version` and is counted: `grep -n 'ON MATCH SET e.confidence'
#     backend/knowledge/curation/graph_writer.py`;
#   - reconciliation on a seed edge: the REINFORCE and CLOSE_TRANSACTION
#     branches, and `_apply_structural`'s MERGE, which is keyed only on
#     (source, type, target) and so can match a seed edge, whose ON MATCH sets
#     confidence, evidence and updated_at with no stamp:
#     `grep -nE 'is ActionKind\.(CLOSE_TRANSACTION|REINFORCE):|ON MATCH SET r.confidence'
#     backend/knowledge/curation/reconciliation.py`;
#   - an unstamped non-seed element a reseed adopted (it gains `seed_version`)
#     before MIS-177 D1. The seed applier now refuses, before any write or
#     wipe, a graph in which this statement counts anything (`grep -n
#     count_reset_guard_elements backend/knowledge/seed/applier.py`), so a
#     seed adopts no element this statement counts, unless a writer creates
#     one between the guard's read and the seed's writes (they share no
#     transaction).
# Against the list above `SEED_ONLY_PROBE_CYPHER` in
# backend/extraction_backlog/cutover.py, entry by entry, the differences are
# `InternalKnowledgeDeriver._apply_operation` and the capability skill fold
# (`CapabilitySkillFold.run`, run by the `capability_skills` job and by every
# rebuild): that list has them, this one does not, because each writes only
# `:__SelfModel__` nodes and MistIdentity edges into that partition (`grep -n
# 'SELF_MODEL_LABEL}' backend/knowledge/extraction/internal_derivation.py
# backend/knowledge/curation/capability_skills.py`; MistIdentity is a
# SELF_MODEL_TYPES member in storage/partitions.py), which reset_graph never
# deletes.
#
# Nodes: every `:__Entity__` node whose provenance is not 'seed' (the rule
# before KG-125, kept so no graph it refused becomes resettable), or that has
# no `seed_version`, or that carries an extraction stamp.
#
# Relationships: every relationship with at least one `:__Entity__` endpoint
# (exactly those the DETACH DELETE removes; the directed pattern matches each
# relationship once, an Entity-Entity one included) that has no
# `seed_version` or carries an extraction stamp. KG-125 gave seed nodes
# `provenance='seed'` (the `properties =` dict in seed/applier.py), so a node
# test alone passes a graph of seed nodes joined by extraction edges, or one
# holding a clamped copy of a seed edge (`provenance='seed'`,
# `seed_origin_version`, no `seed_version`, extraction stamps:
# `grep -n 'r.seed_origin_version = '
# backend/knowledge/curation/reconciliation.py`).
#
# ONE read-only statement. `MATCH ... WITH count(n)` yields one row even on a
# graph with no `:__Entity__` node, and the OPTIONAL MATCH keeps that row when
# no relationship qualifies (`count(r)` then counts no NULL).
RESET_GUARD_CYPHER = (
    "MATCH (n:__Entity__) "
    "WHERE coalesce(n.provenance, '') <> 'seed' "
    "OR n.seed_version IS NULL "
    f"OR {_extraction_stamped('n')} "
    "WITH count(n) AS nodes "
    "OPTIONAL MATCH (s)-[r]->(t) "
    "WHERE (s:__Entity__ OR t:__Entity__) "
    f"AND (r.seed_version IS NULL OR {_extraction_stamped('r')}) "
    "RETURN nodes, count(r) AS relationships"
)


def count_reset_guard_elements(connection: GraphConnection) -> tuple[int, int]:
    """Return (nodes, relationships) a no-flag `reset_graph` must not delete.

    See `RESET_GUARD_CYPHER` for what counts. Fails closed: a missing row or
    column raises rather than reading as zero.

    Raises:
        Neo4jQueryError: The query returned no row, or a row without the
            `nodes` / `relationships` columns.
    """
    rows = connection.execute_query(RESET_GUARD_CYPHER)
    if not rows:
        raise Neo4jQueryError("reset guard query returned no row")
    row = rows[0]
    try:
        return int(row["nodes"]), int(row["relationships"])
    except (KeyError, TypeError, ValueError) as exc:
        raise Neo4jQueryError(f"reset guard query returned an unexpected row: {row!r}") from exc


def count_non_seed_entities(connection: GraphConnection) -> int:
    """Return how many nodes and relationships block a reset without --include-derived.

    The sum of `count_reset_guard_elements`: `:__Entity__` nodes and the
    relationships touching them that lack the seed applier's markers or carry
    an extraction stamp (see `RESET_GUARD_CYPHER`, including what it cannot
    see). No production code calls it: `scripts/mist_admin.py`
    `cmd_graph_reset`, `reset_graph` and the seed applier all call
    `count_reset_guard_elements` directly (`git grep -n -e
    count_reset_guard_elements -e count_non_seed -- scripts backend`). The
    name predates relationships being counted.
    """
    nodes, relationships = count_reset_guard_elements(connection)
    return nodes + relationships


def provenance_counts_by_type(connection: GraphConnection) -> list[dict[str, Any]]:
    """Return node counts grouped by entity_type for :__Provenance__ nodes only."""
    query = """
    MATCH (n:__Provenance__)
    RETURN coalesce(n.entity_type, '(unspecified)') AS entity_type, count(n) AS count
    ORDER BY count DESC, entity_type ASC
    """
    return connection.execute_query(query)


def provenance_relationship_counts_by_type(connection: GraphConnection) -> list[dict[str, Any]]:
    """Return relationship counts for edges between :__Provenance__ nodes."""
    query = """
    MATCH (:__Provenance__)-[r]->(:__Provenance__)
    RETURN type(r) AS rel_type, count(r) AS count
    ORDER BY count DESC, rel_type ASC
    """
    return connection.execute_query(query)


def cross_layer_relationship_counts(connection: GraphConnection) -> list[dict[str, Any]]:
    """Return counts of edges spanning :__Entity__ and :__Provenance__ (both directions)."""
    query = """
    MATCH (s)-[r]->(t)
    WHERE (s:__Entity__ AND t:__Provenance__) OR (s:__Provenance__ AND t:__Entity__)
    RETURN type(r) AS rel_type, count(r) AS count
    ORDER BY count DESC, rel_type ASC
    """
    return connection.execute_query(query)


# ---------------------------------------------------------------------------
# Graph dump
# ---------------------------------------------------------------------------


def _dump_subgraph(connection: GraphConnection, label: str) -> dict[str, list[dict[str, Any]]]:
    """Return nodes and internal relationships for a single label family.

    Strips the ``embedding`` field from node properties. Intended for use
    by ``dump_graph_json``; not part of the public admin API.
    """
    node_query = f"""
    MATCH (n:{label})
    RETURN n.id AS id, labels(n) AS labels, properties(n) AS properties
    ORDER BY n.id
    """
    rel_query = f"""
    MATCH (s:{label})-[r]->(t:{label})
    RETURN s.id AS source, type(r) AS type, t.id AS target,
           properties(r) AS properties
    ORDER BY s.id, type(r), t.id
    """
    nodes = [
        {
            "id": row["id"],
            "labels": [lbl for lbl in row["labels"] if lbl != label],
            "properties": _strip_embedding(row["properties"]),
        }
        for row in connection.execute_query(node_query)
    ]
    relationships = [
        {
            "source": row["source"],
            "type": row["type"],
            "target": row["target"],
            "properties": row["properties"],
        }
        for row in connection.execute_query(rel_query)
    ]
    return {"nodes": nodes, "relationships": relationships}


def dump_full_graph_json(connection: GraphConnection) -> dict[str, Any]:
    """Return the ENTIRE graph, every partition, embeddings retained -- a backup.

    Deliberately NOT a flag on `dump_graph_json`. That function's default output
    is what `canonical_graph_form` serialises
    (`grep -n "payload = dump_graph_json" backend/knowledge/canonical_serialize.py`),
    so widening its scope would silently change what the rebuild determinism
    gate compares. These are different jobs: `dump_graph_json` is an ANALYSIS
    view of the entity subgraph; this is a RESTORABLE copy of everything.

    Three differences from `dump_graph_json`, each deliberate:

    - LABEL-AGNOSTIC. `_dump_subgraph` matches `(n:__Entity__)` and, for edges,
      `(s:L)-[r]->(t:L)` with BOTH endpoints carrying one label. On the live
      graph that captured 11 of 32 nodes and none of the 20 intra-self-model
      relationships. A backup that silently omits two thirds of the graph is
      worse than no backup, because it is reached for in exactly the moment it
      is relied on.
    - EMBEDDINGS RETAINED. `_dump_subgraph` calls `_strip_embedding`, correct
      for an analysis view and wrong here: `canonical_serialize` also excludes
      `embedding`, so a vectorless restore is invisible to every determinism
      gate in the repo and surfaces only as degraded retrieval.
    - COUNTS EMITTED, so a truncated artifact is detectable without a graph to
      compare against.

    Ordering is by node id then by (source, type, target), so two dumps of one
    graph do not differ by row order. Nodes with no `id` property sort last
    under a stable sentinel rather than raising.
    """
    node_query = """
    MATCH (n)
    RETURN n.id AS id, labels(n) AS labels, properties(n) AS properties
    """
    rel_query = """
    MATCH (s)-[r]->(t)
    RETURN s.id AS source, type(r) AS type, t.id AS target, properties(r) AS properties
    """
    nodes = [
        {
            "id": row["id"],
            "labels": sorted(row["labels"]),
            "properties": dict(row["properties"]),
        }
        for row in connection.execute_query(node_query)
    ]
    relationships = [
        {
            "source": row["source"],
            "type": row["type"],
            "target": row["target"],
            "properties": dict(row["properties"]),
        }
        for row in connection.execute_query(rel_query)
    ]
    nodes.sort(key=lambda n: (n["id"] is None, n["id"] or ""))
    relationships.sort(
        key=lambda r: (
            r["source"] is None,
            r["source"] or "",
            r["type"] or "",
            r["target"] or "",
        )
    )
    return {
        "nodes": nodes,
        "relationships": relationships,
        "node_count": len(nodes),
        "rel_count": len(relationships),
    }


# Name of the temporary index `scripts/hydration/snapshot.py` creates to re-link
# relationship endpoints during a hydration restore
# (`grep -n "RESTORE_INDEX_NAME =" scripts/hydration/snapshot.py`). Restated here
# rather than imported: `backend/` must not depend on `scripts/`, and the two
# artifact formats are versioned separately. It is excluded from captured DDL
# because a backup taken after a hydration restore would otherwise record the
# scaffolding index as part of the graph's schema.
HYDRATION_SCAFFOLDING_INDEX = "restore_key_tmp"

# Rows per write transaction during a restore. Entity nodes carry a 384-float
# embedding, so the node batch is sized for payload rather than row count.
_RESTORE_NODE_BATCH = 200
_RESTORE_REL_BATCH = 500


def read_schema_ddl(connection: GraphConnection) -> dict[str, list[str]]:
    """Capture constraint and index DDL as the server itself states it.

    Read from `SHOW CONSTRAINTS` / `SHOW INDEXES` rather than re-derived from
    `GraphStore.initialize_schema`, for two reasons: it records the schema the
    instance ACTUALLY had, including the vector index at its real dimension, and
    it needs no embedding model just to construct a `GraphStore`.

    Three classes of object are excluded, each for its own reason -- the same
    reasoning `scripts/hydration/snapshot.py:_read_schema_ddl` documents:

    - constraint-owned indexes, because creating the constraint creates them, so
      replaying both makes the server reject the second statement;
    - LOOKUP indexes, which the server creates and maintains itself;
    - `HYDRATION_SCAFFOLDING_INDEX`, which is another tool's restore
      scaffolding rather than part of any graph's schema.

    Returns:
        `{"constraints": [<createStatement>, ...], "indexes": [...]}`, each list
        ordered by object name so two captures of one schema do not differ by
        row order.
    """
    constraints = connection.execute_query(
        "SHOW CONSTRAINTS YIELD name, createStatement RETURN name, createStatement ORDER BY name"
    )
    indexes = connection.execute_query(
        "SHOW INDEXES YIELD name, type, owningConstraint, createStatement "
        "WHERE owningConstraint IS NULL AND type <> 'LOOKUP' AND name <> $scaffolding "
        "RETURN name, createStatement ORDER BY name",
        {"scaffolding": HYDRATION_SCAFFOLDING_INDEX},
    )
    return {
        "constraints": [row["createStatement"] for row in constraints],
        "indexes": [row["createStatement"] for row in indexes],
    }


def graph_version_stamps(config: Any) -> dict[str, str]:
    """Return the stamp triple a backup RECORDS about the build that took it.

    Recorded for audit and never enforced on read -- `load_artifact` checks the
    artifact FORMAT version and nothing else. That is the deliberate opposite of
    `SnapshotManifest.assert_fresh`
    (`grep -n "def assert_fresh" scripts/hydration/manifest.py`), which refuses a
    hydration fixture whose stamps drifted from the running code. Correct there,
    because a fixture must match the code under test; wrong here, because a
    disaster-recovery artifact that self-invalidates on an `EXTRACTION_VERSION`
    bump is worse than no artifact at all.

    Args:
        config: A `KnowledgeConfig`. Typed loosely for the same reason
            `compose_model_hash` is -- this reads two of its attributes.
    """
    return {
        "ontology_version": ONTOLOGY_VERSION,
        "extraction_version": EXTRACTION_VERSION,
        "model_hash": compose_model_hash(config),
    }


def dump_full_graph_artifact(
    connection: GraphConnection,
    *,
    source_uri: str,
    database: str | None,
    stamps: dict[str, str],
) -> dict[str, Any]:
    """Capture the whole graph as a versioned, type-preserving artifact.

    `dump_full_graph_json` returns DRIVER-NATIVE values -- a `DateTime` stays a
    `DateTime` -- which is correct for a caller that inspects them and fatal for
    one that serialises them with `json.dumps(..., default=str)`. This wraps that
    payload in `backend.knowledge.graph_artifact`, which tags every value that
    has no JSON form and refuses any value whose round trip is unverified.

    The DDL is captured alongside the data because a restored graph with no
    constraints or vector index is not the graph that was backed up: retrieval
    silently degrades rather than failing.

    Args:
        connection: Graph connection to read from.
        source_uri: The bolt URI being captured, recorded in the artifact so a
            restore operator can see which instance it came from.
        database: The database name, or None when the deployment has one.
        stamps: From `graph_version_stamps`. Recorded, never enforced.

    Returns:
        The artifact dict, ready for `graph_artifact.dumps_artifact`.

    Raises:
        GraphArtifactError: When a property value cannot be round-tripped.
    """
    payload = dump_full_graph_json(connection)
    unanchored = sum(
        1 for rel in payload["relationships"] if rel["source"] is None or rel["target"] is None
    )
    if unanchored:
        # Loud here rather than at restore: the artifact addresses endpoints by
        # the `id` property, so an edge touching an id-less node cannot be
        # expressed and will not come back. The graph is still in front of the
        # operator at capture time; at restore time it is not.
        logger.warning(
            "[graph-backup] %d relationship(s) touch a node with no `id` property. "
            "The artifact addresses endpoints by `id`, so these edges cannot be "
            "restored. Give those nodes an id before relying on this backup.",
            unanchored,
        )
    return build_artifact(
        nodes=payload["nodes"],
        relationships=payload["relationships"],
        schema=read_schema_ddl(connection),
        counts={"nodes": payload["node_count"], "relationships": payload["rel_count"]},
        stamps=stamps,
        source={"uri": source_uri, "database": database},
    )


def _quote_graph_ident(name: str) -> str:
    """Backtick-quote a graph identifier for a restore statement.

    Labels, relationship types and schema object names cannot be parameterized
    in Cypher, so they are interpolated. The values come from an artifact or
    from the target server's own catalogue rather than from a live prompt, but a
    backtick inside one would still break out of the quoting, so it is refused
    rather than escaped.
    """
    if not name or "`" in name:
        raise GraphArtifactError(f"refusing unquotable graph identifier {name!r}")
    return f"`{name}`"


def _label_pattern(labels: Sequence[str]) -> str:
    """Render a multi-label pattern body: backtick-quoted labels joined by colons.

    Its own function because the separator is load-bearing and silent when
    wrong. Joining the quoted labels with an empty string instead of a colon
    puts two backticks in the middle, and a doubled backtick is the escape for a
    literal one inside a quoted identifier -- so Cypher reads the result as ONE
    label whose name contains a backtick. The CREATE then succeeds, the nodes
    come back with a single nonsense label, and the failure surfaces much later
    as relationships whose endpoints do not resolve.
    """
    return ":".join(_quote_graph_ident(label) for label in labels)


def assert_artifact_is_relinkable(artifact: dict[str, Any]) -> None:
    """Refuse an artifact whose relationships cannot be re-anchored, BEFORE writing.

    Restore clears the target first, so a failure discovered half way through
    the load leaves neither the old graph nor the new one. Every endpoint is
    therefore resolved against the node list up front.

    Duplicate ids are refused for the same reason: `MATCH (a {id: $id})` against
    two matching nodes creates the relationship twice, so the restored graph
    would have more edges than the artifact recorded.
    """
    ids: set[str] = set()
    duplicates: set[str] = set()
    for node in artifact["nodes"]:
        node_id = node.get("id")
        if node_id is None:
            continue
        if node_id in ids:
            duplicates.add(node_id)
        ids.add(node_id)
    if duplicates:
        raise GraphArtifactError(
            f"artifact carries {len(duplicates)} duplicated node id(s) "
            f"(e.g. {sorted(duplicates)[:3]}). Relationships are re-anchored by `id`, "
            "so a duplicate would attach every edge to both nodes."
        )

    missing = sorted(
        {
            endpoint
            for rel in artifact["relationships"]
            for endpoint in (rel.get("source"), rel.get("target"))
            if endpoint is None or endpoint not in ids
        },
        key=lambda value: (value is None, value or ""),
    )
    if missing:
        raise GraphArtifactError(
            f"artifact has {len(missing)} relationship endpoint(s) that no node in it "
            f"provides (e.g. {missing[:3]}). A `None` endpoint means the captured node "
            "had no `id` property. Restoring would produce a graph with fewer edges "
            "than the artifact records, so it is refused before anything is written."
        )


def clear_graph(connection: GraphConnection) -> int:
    """Detach-delete every node, in bounded batches.

    Batched rather than one `MATCH (n) DETACH DELETE n`, which builds the whole
    delete in a single transaction and can exhaust heap on a graph large enough
    to be worth backing up.

    DATA ONLY. Deleting every node leaves every constraint and index standing --
    that is exactly how the MIS-140 rehearsal target reached 0 nodes while still
    holding the constraint that then rejected the artifact's DDL. `replace_graph_schema`
    is the other half of the clear; `restore_graph_from_artifact` calls both.

    Returns:
        The number of nodes deleted.
    """
    deleted = 0
    while True:
        rows = connection.execute_write(
            "MATCH (n) WITH n LIMIT 10000 DETACH DELETE n RETURN count(n) AS deleted"
        )
        batch = int(rows[0]["deleted"]) if rows else 0
        deleted += batch
        if batch == 0:
            return deleted


def drop_graph_schema(connection: GraphConnection) -> list[str]:
    """Drop every constraint and every droppable index the TARGET currently holds.

    The drop set is read from the LIVE server, never derived from the artifact.
    A target can carry an object the artifact has never heard of, and that is
    the defect this closes rather than an edge case: the MIS-140 rehearsal
    target held a constraint named `rt_entity_id` over the same
    `(:__Entity__ {id})` schema as the artifact's, under a name that appears
    nowhere in this repository (`grep -rn "rt_entity_id" .` -> no hits). A name
    the repository does not control cannot be anticipated from the artifact
    side, so skipping by name is structurally insufficient.

    Two orderings are load-bearing:

    - Constraints are dropped first. Dropping a constraint drops the index it
      owns, so dropping that index first fails.
    - The index list is read AFTER the constraints are gone, so what it returns
      is exactly what is left to drop.

    LOOKUP indexes are excluded, matching the capture filter in
    `read_schema_ddl` (`grep -n "type <> 'LOOKUP'" backend/knowledge/admin.py`).
    The server creates and maintains them and no artifact re-creates one, so
    dropping a LOOKUP index would permanently strip a server-maintained index
    from the restored graph -- a silent retrieval degradation rather than a
    failure. `HYDRATION_SCAFFOLDING_INDEX` is NOT excluded: unlike a LOOKUP
    index it is another tool's leftover scaffolding, so leaving it standing
    would leave the restored target holding an object the artifact does not
    describe.

    `DROP ... IF EXISTS` rather than a bare DROP, and note that this is not the
    mirror of `CREATE ... IF NOT EXISTS`, which is deliberately not used here:
    `IF NOT EXISTS` is silent when an object of the same name but a DIFFERENT
    definition already exists, which is precisely the case that must not pass
    unnoticed. `IF EXISTS` has no definition to be silent about -- it only
    absorbs the gap between the read and the write.

    Returns:
        The object names dropped: constraints first, then indexes, each group
        ordered by name.
    """
    dropped: list[str] = []

    constraints = connection.execute_query("SHOW CONSTRAINTS YIELD name RETURN name ORDER BY name")
    for row in constraints:
        name = row["name"]
        connection.execute_write(f"DROP CONSTRAINT {_quote_graph_ident(name)} IF EXISTS")
        dropped.append(name)

    indexes = connection.execute_query(
        "SHOW INDEXES YIELD name, type, owningConstraint "
        "WHERE owningConstraint IS NULL AND type <> 'LOOKUP' "
        "RETURN name ORDER BY name"
    )
    for row in indexes:
        name = row["name"]
        connection.execute_write(f"DROP INDEX {_quote_graph_ident(name)} IF EXISTS")
        dropped.append(name)

    return dropped


def _ddl_object_name(statement: str) -> str | None:
    """Pull the object name out of a Neo4j `createStatement`.

    The name follows the CONSTRAINT/INDEX keyword and its POSITION varies, which
    is why this scans instead of indexing: Neo4j 5 emits
    ``CREATE CONSTRAINT `n` FOR ...`` (token 2) but ``CREATE RANGE INDEX `n` FOR
    ...`` and ``CREATE VECTOR INDEX `n` ...`` (token 3). Reading token 2
    unconditionally returns the literal "INDEX" for every index, so no index ever
    matches an existing name and a restore re-creates all of them -- which the
    server rejects with EquivalentSchemaRuleAlreadyExists.
    """
    parts = statement.split()
    if not parts or parts[0].upper() != "CREATE":
        return None
    for position, token in enumerate(parts):
        # Bare keyword only: an object actually NAMED "index" arrives
        # backtick-quoted and must not be mistaken for the keyword.
        if token.upper() in {"CONSTRAINT", "INDEX"} and "`" not in token:
            if position + 1 < len(parts):
                return parts[position + 1].strip("`")
            return None
    return None


def _schema_ddl_by_name(statements: Sequence[str]) -> dict[str, str]:
    """Index captured DDL by the object name each statement creates.

    A statement whose name cannot be parsed is dropped from the index rather
    than keyed on the raw text: it is only used for the divergence REPORT, and a
    statement that cannot be named cannot be compared against one that can.
    """
    indexed: dict[str, str] = {}
    for statement in statements:
        name = _ddl_object_name(statement)
        if name is not None:
            indexed[name] = statement
    return indexed


def report_schema_divergence(
    target: dict[str, list[str]], artifact: dict[str, list[str]]
) -> dict[str, list[str]]:
    """Log how the target's schema differs from the artifact's, BEFORE it is replaced.

    A restore's contract is that the target BECOMES the artifact, so a
    divergence is converged rather than refused: refusing would block recovery
    at exactly the moment someone is recovering. The requirement is that the
    convergence is not silent. Once `drop_graph_schema` has run, the target's
    own schema exists nowhere else, so this log is the only record that it did.

    Two kinds are reported separately because they mean different things:

    - `replaced`: the target and the artifact both define an object of that
      name, with different text. The target's definition is about to be
      discarded in favour of the artifact's.
    - `removed`: the target defines an object the artifact does not name at all.
      This covers the `rt_entity_id` case -- an equivalent constraint under a
      name the artifact never used -- and it is also the fix for schema
      accumulating monotonically across restores.

    The comparison is on the server's own `createStatement` text. Two servers
    rendering one definition differently would be reported as a divergence that
    is not one; that is acceptable because the report is advisory and the action
    taken is identical either way.

    Args:
        target: `read_schema_ddl` output for the live target.
        artifact: The `schema` block of the artifact being restored.

    Returns:
        `{"replaced": [<name>, ...], "removed": [<name>, ...]}`, each sorted.
    """
    target_ddl = _schema_ddl_by_name(
        list(target.get("constraints", [])) + list(target.get("indexes", []))
    )
    artifact_ddl = _schema_ddl_by_name(
        list(artifact.get("constraints", [])) + list(artifact.get("indexes", []))
    )

    replaced = sorted(
        name
        for name, statement in target_ddl.items()
        if name in artifact_ddl and artifact_ddl[name] != statement
    )
    removed = sorted(name for name in target_ddl if name not in artifact_ddl)

    if replaced:
        logger.warning(
            "[graph-restore] %d schema object(s) exist on the target under the same name "
            "with a DIFFERENT definition and are being replaced by the artifact's: %s. "
            "Target definitions discarded: %s",
            len(replaced),
            replaced,
            [target_ddl[name] for name in replaced],
        )
    if removed:
        logger.warning(
            "[graph-restore] %d schema object(s) on the target are not in the artifact "
            "and are being dropped: %s. Definitions discarded: %s",
            len(removed),
            removed,
            [target_ddl[name] for name in removed],
        )

    return {"replaced": replaced, "removed": removed}


def replace_graph_schema(connection: GraphConnection, schema: dict[str, list[str]]) -> int:
    """Make the target's schema EQUAL the artifact's, rather than merged with it.

    Drop-and-recreate, not `CREATE ... IF NOT EXISTS`. The Cypher manual states
    that `IF NOT EXISTS` throws nothing and creates nothing when an object with
    the given name, OR another constraint of the same type and schema under any
    name, already exists -- so it is silent in the same-name-DIFFERENT-definition
    case too, which is the one case that must not pass unnoticed. A second
    reason: captured DDL is the server's own `createStatement` and carries no
    `IF NOT EXISTS`, so adding one means inserting a token at a position that
    differs between CONSTRAINT, RANGE INDEX and VECTOR INDEX -- the same
    positional hazard `_ddl_object_name` records as having already bitten once.

    Order: read the target's schema, report how it diverges, drop it, apply the
    artifact's. The report has to precede the drop because the drop is what
    destroys the evidence.

    Returns:
        The number of artifact statements executed. Drops are deliberately NOT
        counted: this number is surfaced to the operator as "applied N schema
        statements" (`grep -n "schema statements" scripts/mist_admin.py`), and
        folding the target's object count into it would make that line describe
        the target rather than the artifact.
    """
    report_schema_divergence(read_schema_ddl(connection), schema)
    drop_graph_schema(connection)
    return apply_schema_ddl(connection, schema)


def apply_schema_ddl(connection: GraphConnection, schema: dict[str, list[str]]) -> int:
    """Replay captured DDL, skipping anything already present BY NAME.

    Skipping by name rather than catching the server's "equivalent already
    exists" error: an exception-swallowing loop here would also swallow a
    genuinely malformed statement and leave the restored graph silently
    unindexed, which shows up as degraded retrieval rather than as a failure.
    That reasoning is unchanged and is why no `try` appears around the write.

    The skip itself is no longer the restore path's defence. Skipping by name
    could not see an equivalent constraint under a DIFFERENT name, and it made
    schema accumulate monotonically because this function only ever adds.
    `replace_graph_schema` drops the target's schema first, so on that path
    nothing is ever skipped. The check stays for a caller that replays DDL onto
    a target it has not cleared.

    Returns:
        The number of statements actually executed.
    """
    existing = {
        row["name"] for row in connection.execute_query("SHOW CONSTRAINTS YIELD name RETURN name")
    } | {row["name"] for row in connection.execute_query("SHOW INDEXES YIELD name RETURN name")}

    applied = 0
    for statement in list(schema.get("constraints", [])) + list(schema.get("indexes", [])):
        name = _ddl_object_name(statement)
        if name and name in existing:
            continue
        connection.execute_write(statement)
        applied += 1
    return applied


def restore_graph_from_artifact(
    connection: GraphConnection, artifact: dict[str, Any]
) -> dict[str, int]:
    """Load a decoded artifact into a graph, replacing whatever is there.

    DESTRUCTIVE: the target is detach-deleted AND its schema is dropped first,
    so a restore into the wrong instance destroys it. The schema drop is not
    tidiness: node deletion leaves constraints and indexes standing, so a target
    that already carries schema would otherwise reject the artifact's DDL and
    accumulate whatever it held on top of it. See `replace_graph_schema`.
    The caller is responsible for the isolation guard --
    `assert_neo4j_dev_isolated` in `scripts/mist_admin.py` -- because the URI is
    a CLI/config concern and a guard buried here could be bypassed by any other
    caller of this function.

    Takes the output of `graph_artifact.load_artifact`, whose properties are
    already driver-native values. Writing is deliberately plain Cypher: APOC
    would allow dynamic labels in one statement, but a backup that only restores
    onto a plugin-equipped server is a backup with a footnote.

    Args:
        connection: Graph connection to write to.
        artifact: The result of `load_artifact`.

    Returns:
        `{"deleted": int, "schema_statements": int, "nodes": int, "relationships": int}`.
        `schema_statements` counts the ARTIFACT's statements executed, not the
        target's objects dropped; `scripts/backup/restore.py` reads all four keys.

    Raises:
        GraphArtifactError: When an endpoint cannot be re-anchored, a label is
            unquotable, or the server created a number of relationships not
            equal to the batch size -- in which case the graph is partially
            loaded and says so. The check is `created != len(batch)`, not
            `created < len(batch)`: OVER-creation is a real failure mode, not a
            hypothetical one, because relationships are re-anchored by
            `MATCH (a {id: ...})` and two nodes sharing an id would attach every
            edge to both. `assert_artifact_is_relinkable` refuses duplicate ids
            up front, so this arm is the second line of defence rather than the
            first.
    """
    assert_artifact_is_relinkable(artifact)

    deleted = clear_graph(connection)
    schema_statements = replace_graph_schema(connection, artifact.get("schema", {}))

    by_labels: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for node in artifact["nodes"]:
        by_labels.setdefault(tuple(sorted(node.get("labels") or [])), []).append(node)

    node_count = 0
    for labels, group in sorted(by_labels.items()):
        for start in range(0, len(group), _RESTORE_NODE_BATCH):
            batch = group[start : start + _RESTORE_NODE_BATCH]
            rows = [{"props": node.get("properties") or {}} for node in batch]
            if labels:
                statement = (
                    f"UNWIND $rows AS row CREATE (n:{_label_pattern(labels)}) SET n = row.props"
                )
            else:
                # A node with no labels is legal in Neo4j and appears in this
                # graph as an unpartitioned node
                # (`grep -n "(unpartitioned)" backend/knowledge/admin.py`), so it
                # is restored rather than dropped.
                statement = "UNWIND $rows AS row CREATE (n) SET n = row.props"
            connection.execute_write(statement, {"rows": rows})
            node_count += len(batch)

    by_type: dict[str, list[dict[str, Any]]] = {}
    for relationship in artifact["relationships"]:
        by_type.setdefault(relationship["type"], []).append(relationship)

    rel_count = 0
    for rel_type, group in sorted(by_type.items()):
        for start in range(0, len(group), _RESTORE_REL_BATCH):
            batch = group[start : start + _RESTORE_REL_BATCH]
            rows = connection.execute_write(
                "UNWIND $rows AS row "
                "MATCH (a {id: row.source}) MATCH (b {id: row.target}) "
                f"CREATE (a)-[r:{_quote_graph_ident(rel_type)}]->(b) SET r = row.props "
                "RETURN count(r) AS created",
                {
                    "rows": [
                        {
                            "source": rel["source"],
                            "target": rel["target"],
                            "props": rel.get("properties") or {},
                        }
                        for rel in batch
                    ]
                },
            )
            created = int(rows[0]["created"]) if rows else 0
            if created != len(batch):
                raise GraphArtifactError(
                    f"restore created {created} of {len(batch)} {rel_type} relationships. "
                    "An endpoint id did not resolve in the target, so the graph is now "
                    "PARTIALLY LOADED. Re-run the restore against an empty target."
                )
            rel_count += created

    return {
        "deleted": deleted,
        "schema_statements": schema_statements,
        "nodes": node_count,
        "relationships": rel_count,
    }


def count_nodes_by_partition(connection: GraphConnection) -> list[dict[str, Any]]:
    """Return node counts per partition label, including unpartitioned nodes.

    `count_nodes_by_type` is `MATCH (n:__Entity__)` -- its docstring says so --
    which means `graph-stats` reported "11 total" for a 32-node graph and would
    report an unchanged 11 after the entire `:__SelfModel__` partition was
    destroyed. That is the specific blindness that made the 2026-07-31
    live-data-loss incident hard to see, and it is why this exists.

    `(unpartitioned)` is reported rather than dropped: a node carrying no
    partition label is invisible to every partition-scoped query in the
    codebase, so a census that omitted it would reproduce the same class of
    blind spot it is here to close. The counts therefore sum to `MATCH (n)`.
    """
    counts: dict[str, int] = {
        ENTITY_LABEL: 0,
        SELF_MODEL_LABEL: 0,
        PROVENANCE_LABEL: 0,
        "(unpartitioned)": 0,
    }
    rows = connection.execute_query("MATCH (n) RETURN n.id AS id, labels(n) AS labels")
    for row in rows:
        labels = set(row["labels"])
        partitions = labels & {ENTITY_LABEL, SELF_MODEL_LABEL, PROVENANCE_LABEL}
        if not partitions:
            counts["(unpartitioned)"] += 1
            continue
        # A node carrying two partition labels is a defect, not a category --
        # count it under each so the census total still reconciles loudly
        # against `MATCH (n)` rather than hiding the overlap.
        for partition in partitions:
            counts[partition] += 1
    return [{"partition": name, "count": count} for name, count in counts.items()]


def _partition_of(labels: list[str]) -> str:
    """Name the partition a node's label set belongs to, for census bucketing."""
    for label in (ENTITY_LABEL, SELF_MODEL_LABEL, PROVENANCE_LABEL):
        if label in labels:
            return label
    return "(unpartitioned)"


def count_relationships_by_partition(connection: GraphConnection) -> list[dict[str, Any]]:
    """Return relationship counts bucketed by (source partition -> target partition).

    The edge-side twin of `count_nodes_by_partition`.
    `count_relationships_by_type` is scoped to edges whose endpoints are both
    `:__Entity__`, so on the live graph it reported 10 of 30 relationships --
    the 20 intra-self-model edges were invisible, exactly like the 21 nodes
    carrying them.

    Buckets are exclusive (each edge is counted once), so the totals reconcile
    against `MATCH ()-[r]->()`. A cross-partition edge gets its own bucket
    rather than being folded into either endpoint's, because "the self-model
    points at an entity" is the interesting case, not a rounding error.
    """
    rows = connection.execute_query(
        """
        MATCH (s)-[r]->(t)
        RETURN labels(s) AS source_labels, type(r) AS type, labels(t) AS target_labels
        """
    )
    counts: dict[str, int] = {}
    for row in rows:
        key = f"{_partition_of(row['source_labels'])} -> {_partition_of(row['target_labels'])}"
        counts[key] = counts.get(key, 0) + 1
    return [
        {"partitions": name, "count": count}
        for name, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


def dump_graph_json(
    connection: GraphConnection,
    *,
    include_provenance: bool = False,
    include_self_model: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Return the __Entity__ subgraph as a JSON-serializable dict.

    When *include_provenance* is True three additional keys are included:

    - ``provenance``: dict with ``nodes`` and ``relationships`` for the
      ``:__Provenance__`` label family.
    - ``cross_layer_edges``: list of edge dicts spanning ``:__Entity__`` and
      ``:__Provenance__`` (both directions).

    When *include_self_model* is True two further keys are included (MIS-131):

    - ``self_model``: dict with ``nodes`` and ``relationships`` for the
      ``:__SelfModel__`` partition.
    - ``self_model_cross_layer_edges``: edges spanning ``:__Entity__`` and
      ``:__SelfModel__`` (both directions). Neither `_dump_subgraph` call can
      see these -- each requires BOTH endpoints to carry its label -- so
      without this key they stay invisible to the gate exactly as the
      partition itself was.

    The two switches are ORTHOGONAL, not a ladder: a caller wanting the
    self-model is not forced to also take provenance, which is log-derived but
    deliberately not gated.

    Default behaviour (both False) is unchanged — only the entity subgraph is
    returned.
    """
    result = _dump_subgraph(connection, "__Entity__")

    if include_provenance:
        result["provenance"] = _dump_subgraph(connection, "__Provenance__")

        cross_query = """
        MATCH (s)-[r]->(t)
        WHERE (s:__Entity__ AND t:__Provenance__) OR (s:__Provenance__ AND t:__Entity__)
        RETURN s.id AS source, type(r) AS type, t.id AS target,
               properties(r) AS properties
        ORDER BY s.id, type(r), t.id
        """
        result["cross_layer_edges"] = [
            {
                "source": row["source"],
                "type": row["type"],
                "target": row["target"],
                "properties": row["properties"],
            }
            for row in connection.execute_query(cross_query)
        ]

    if include_self_model:
        result["self_model"] = _dump_subgraph(connection, SELF_MODEL_LABEL)

        self_model_cross_query = """
        MATCH (s)-[r]->(t)
        WHERE (s:__Entity__ AND t:__SelfModel__) OR (s:__SelfModel__ AND t:__Entity__)
        RETURN s.id AS source, type(r) AS type, t.id AS target,
               properties(r) AS properties
        ORDER BY s.id, type(r), t.id
        """
        result["self_model_cross_layer_edges"] = [
            {
                "source": row["source"],
                "type": row["type"],
                "target": row["target"],
                "properties": row["properties"],
            }
            for row in connection.execute_query(self_model_cross_query)
        ]

    if include_provenance and include_self_model:
        # The FOURTH clause (MIS-139). The three above cover intra-partition,
        # entity <-> provenance, and entity <-> self-model. Self-model <->
        # provenance was in none of them, so it was absent from the canonical form
        # under EVERY switch combination -- not merely off by default, but
        # unreachable. The ontology permits three such edges from a `MistIdentity`
        # source: `LEARNED_SELF` -> `LearningEvent` (written
        # `:__Provenance__:LearningEvent`, `curation/graph_writer.py`
        # `create_belief_change_learning_event` and the `new_fact` write in
        # `_upsert_entity` / `_create_new_fact_learning_event`, and
        # emitted on a belief change on the live path), `DERIVED_FROM` ->
        # VectorChunk / ExternalSource / VaultNote, and `RELATED_TO` to any
        # provenance target.
        #
        # Requires BOTH switches, unlike the other two which each hang off one.
        # That is not an inconsistency: an edge spans two partitions, and this is
        # the only pair whose BOTH ends are behind a switch. Asking for one end
        # alone and receiving edges into a partition the caller did not ask for
        # would make the surface depend on something the caller cannot see.
        #
        # Structural, with no type filter, both directions -- the same shape as the
        # other two. A type list here would drift from the ontology on the next
        # bump, which is the defect `_CROSS_LAYER_EDGES` was retired for.
        self_model_provenance_query = """
        MATCH (s)-[r]->(t)
        WHERE (s:__SelfModel__ AND t:__Provenance__) OR (s:__Provenance__ AND t:__SelfModel__)
        RETURN s.id AS source, type(r) AS type, t.id AS target,
               properties(r) AS properties
        ORDER BY s.id, type(r), t.id
        """
        result["self_model_provenance_edges"] = [
            {
                "source": row["source"],
                "type": row["type"],
                "target": row["target"],
                "properties": row["properties"],
            }
            for row in connection.execute_query(self_model_provenance_query)
        ]

    return result


def dump_graph_cypher(
    connection: GraphConnection,
    *,
    include_provenance: bool = False,
) -> str:
    """Return the __Entity__ subgraph as a Cypher script of MERGE statements.

    Intended for snapshotting and offline diffing. Embeddings are stripped.
    Re-importing produces a schema-equivalent subgraph.

    When *include_provenance* is True the ``:__Provenance__`` subgraph and
    cross-layer edges are appended as a second section in the script.
    """
    payload = dump_graph_json(connection, include_provenance=include_provenance)
    lines: list[str] = [
        "// MIST graph snapshot (Cypher)",
        f"// generated {datetime.now(UTC).isoformat()}",
        "",
        "// --- :__Entity__ subgraph ---",
    ]
    for node in payload["nodes"]:
        labels = ":".join(["__Entity__", *node["labels"]]) if node["labels"] else "__Entity__"
        props = _cypher_props(node["properties"])
        lines.append(
            f"MERGE (:{labels} {{id: {_cypher_value(node['id'])}}}) ON CREATE SET {props};"
        )
    lines.append("")
    for rel in payload["relationships"]:
        src = _cypher_value(rel["source"])
        tgt = _cypher_value(rel["target"])
        rtype = rel["type"]
        props = _cypher_props(rel["properties"], prefix="r")
        lines.append(
            f"MATCH (s:__Entity__ {{id: {src}}}), (t:__Entity__ {{id: {tgt}}}) "
            f"MERGE (s)-[r:{rtype}]->(t) ON CREATE SET {props};"
        )

    if include_provenance:
        prov = payload["provenance"]
        lines += [
            "",
            "// --- :__Provenance__ subgraph ---",
        ]
        for node in prov["nodes"]:
            labels = (
                ":".join(["__Provenance__", *node["labels"]])
                if node["labels"]
                else "__Provenance__"
            )
            props = _cypher_props(node["properties"])
            lines.append(
                f"MERGE (:{labels} {{id: {_cypher_value(node['id'])}}}) ON CREATE SET {props};"
            )
        lines.append("")
        for rel in prov["relationships"]:
            src = _cypher_value(rel["source"])
            tgt = _cypher_value(rel["target"])
            rtype = rel["type"]
            props = _cypher_props(rel["properties"], prefix="r")
            lines.append(
                f"MATCH (s:__Provenance__ {{id: {src}}}), (t:__Provenance__ {{id: {tgt}}}) "
                f"MERGE (s)-[r:{rtype}]->(t) ON CREATE SET {props};"
            )

        cross = payload["cross_layer_edges"]
        lines += [
            "",
            "// --- cross-layer edges ---",
        ]
        for rel in cross:
            src = _cypher_value(rel["source"])
            tgt = _cypher_value(rel["target"])
            rtype = rel["type"]
            props = _cypher_props(rel["properties"], prefix="r")
            lines.append(
                f"MATCH (s {{id: {src}}}), (t {{id: {tgt}}}) "
                f"MERGE (s)-[r:{rtype}]->(t) ON CREATE SET {props};"
            )

    return "\n".join(lines) + "\n"


def _strip_embedding(properties: dict[str, Any]) -> dict[str, Any]:
    """Strip the `embedding` list (large numeric vector) from property output."""
    return {k: v for k, v in properties.items() if k != "embedding"}


def _cypher_value(value: Any) -> str:
    """Render a Python value as a Cypher literal."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_cypher_value(v) for v in value) + "]"
    escaped = str(value).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def _cypher_props(properties: dict[str, Any], prefix: str = "n") -> str:
    """Render properties dict as `prefix.key = value, ...`."""
    return ", ".join(
        f"{prefix}.{k} = {_cypher_value(v)}"
        for k, v in sorted(properties.items())
        if k != "embedding"
    )


# ---------------------------------------------------------------------------
# Graph reset
# ---------------------------------------------------------------------------


def reset_graph(connection: GraphConnection, include_derived: bool = False) -> dict[str, int]:
    """Wipe __Entity__ nodes and their relationships. Returns counts removed.

    When ``include_derived=True``, also wipes all ``:__Provenance__`` nodes so
    that a full reset produces a clean slate. Without the flag, provenance nodes
    survive the reset — this preserves the "keep seed, wipe conversation"
    pattern used during iterative gauntlet runs.

    Safety: without include_derived this function refuses (raises, deletes
    nothing) when the graph holds any `:__Entity__` node, or any relationship
    touching one, that fails the marker checks: a node whose provenance is
    not 'seed', or a node or relationship with no `seed_version` or with an
    extraction stamp (`RESET_GUARD_CYPHER`). Markers only: an unstamped
    write to a seed element (for example confidence decay, orphan archiving,
    skill proficiency, a REINFORCE) passes, and is wiped; the comment above `RESET_GUARD_CYPHER`
    lists these with their greps.

    Raises:
        Neo4jQueryError: Such nodes or relationships exist and include_derived
            is False, or the guard query failed.
    """
    guarded_nodes, guarded_relationships = count_reset_guard_elements(connection)
    if guarded_nodes + guarded_relationships > 0 and not include_derived:
        raise Neo4jQueryError(
            f"Refusing to reset: {guarded_nodes} non-seed nodes and "
            f"{guarded_relationships} non-seed relationships present (no seed_version, an "
            "extraction stamp, or node provenance other than 'seed'). "
            "Pass include_derived=True to proceed."
        )
    before_nodes = connection.execute_query("MATCH (n:__Entity__) RETURN count(n) AS count")[0][
        "count"
    ]
    before_rels = connection.execute_query(
        "MATCH (:__Entity__)-[r]->(:__Entity__) RETURN count(r) AS count"
    )[0]["count"]
    connection.execute_write("MATCH (n:__Entity__) DETACH DELETE n")

    result: dict[str, int] = {
        "nodes_removed": before_nodes,
        "relationships_removed": before_rels,
        "provenance_nodes_removed": 0,
    }

    if include_derived:
        before_provenance = connection.execute_query(
            "MATCH (n:__Provenance__) RETURN count(n) AS count"
        )[0]["count"]
        connection.execute_write("MATCH (n:__Provenance__) DETACH DELETE n")
        result["provenance_nodes_removed"] = before_provenance

    return result


# ---------------------------------------------------------------------------
# Health probes (stack-status)
# ---------------------------------------------------------------------------


def probe_neo4j(connection: GraphConnection) -> dict[str, Any]:
    """Probe Neo4j connectivity. Returns status dict with diagnostic info."""
    try:
        connection.connect()
        result = connection.execute_query("MATCH (n:__Entity__) RETURN count(n) AS count")
        return {
            "service": "neo4j",
            "status": "healthy",
            "entity_count": result[0]["count"] if result else 0,
            "uri": connection.config.uri,
        }
    except Neo4jConnectionError as e:
        return {"service": "neo4j", "status": "unreachable", "error": str(e)}
    except Neo4jQueryError as e:
        return {"service": "neo4j", "status": "query_failed", "error": str(e)}


def probe_llm(base_url: str, timeout: float = 5.0) -> dict[str, Any]:
    """Probe llama-server /health endpoint."""
    url = f"{base_url.rstrip('/')}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310  # nosec B310
            ok = resp.status == 200
            body = resp.read().decode("utf-8", errors="replace")[:200]
        return {
            "service": "llm",
            "status": "healthy" if ok else f"http_{resp.status}",
            "url": url,
            "body": body,
        }
    except urllib.error.URLError as e:
        return {"service": "llm", "status": "unreachable", "url": url, "error": str(e)}
    except TimeoutError:
        return {"service": "llm", "status": "timeout", "url": url}


# Read cap for the /health body. The endpoint's payload is about 1.1 KiB today
# (it was 92 bytes before per-dependency reporting landed), so 64 KiB leaves
# room for the check set to grow by an order of magnitude while still bounding
# a hostile or broken responder that never stops writing -- `urlopen` imposes
# no size limit of its own, and an admin CLI must not be hung by one.
_HEALTH_BODY_MAX_BYTES = 64 * 1024


def probe_backend(base_url: str, timeout: float = 5.0) -> dict[str, Any]:
    """Probe MIST backend /health endpoint.

    The verdict comes from the parsed body's `status` field, not from the HTTP
    status code. `/health` answers 200 even when it reports a fault, on purpose:
    a 503 would break the hydration handshake, which reports any `HTTPError` as
    "could not be reached" (`scripts/hydration/target.py:91-100`). A reader that
    trusted the code alone would therefore call every fault healthy.

    A body that will not parse, or that carries no top-level string `status`,
    reports `unreadable_body` or `no_status_field` -- distinct from each other
    and from a measured failure, and never healthy. An unverified condition is
    unknown with a reason, which is the rule `/health` itself follows.

    Args:
        base_url: Backend origin, with or without a trailing slash.
        timeout: Socket timeout in seconds.

    Returns:
        A status dict. `status` is the backend's own verdict (`healthy`,
        `degraded`, `yielded`, `unhealthy`), passed through unchanged --
        `yielded` means the backend stopped its LLM on purpose to free the GPU
        -- or one of `http_<code>`, `unreadable_body`,
        `no_status_field`, `unreachable`, `timeout`. `restart_recommended` is
        present whenever the body supplied a usable `status`.
    """
    url = f"{base_url.rstrip('/')}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310  # nosec B310
            http_status = resp.status
            body = resp.read(_HEALTH_BODY_MAX_BYTES).decode("utf-8", errors="replace")
    except urllib.error.URLError as e:
        return {"service": "backend", "status": "unreachable", "url": url, "error": str(e)}
    except TimeoutError:
        return {"service": "backend", "status": "timeout", "url": url}

    result: dict[str, Any] = {"service": "backend", "url": url, "http_status": http_status}

    # `/health` is always 200 today, but a proxy, a crashed worker or an older
    # backend can still answer otherwise, and the code is the honest answer then.
    if http_status != 200:
        result["status"] = f"http_{http_status}"
        result["body"] = body
        return result

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as e:
        result["status"] = "unreadable_body"
        result["error"] = f"response body is not JSON: {e}"
        result["body"] = body
        return result

    if isinstance(payload, dict):
        result["payload"] = payload
    else:
        result["body"] = body

    status_value = payload.get("status") if isinstance(payload, dict) else None
    if not isinstance(status_value, str):
        result["status"] = "no_status_field"
        result["error"] = "response body carries no top-level string 'status'"
        return result

    result["status"] = status_value
    result["restart_recommended"] = bool(payload.get("restart_recommended", False))
    return result


def probe_tcp(host: str, port: int, timeout: float = 3.0) -> bool:
    """Low-level TCP reachability probe. Used when HTTP probes are inappropriate."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# C1 bitemporal backfill (one-shot migration)
# ---------------------------------------------------------------------------

# Seeded persona edges (HAS_TRAIT/HAS_CAPABILITY/HAS_PREFERENCE, plus the
# internal-derivation IS_UNCERTAIN_ABOUT) are not extractable types but are
# written under the same version_key='seed' MERGE contract as anchor edges.
# Backfill MUST stamp them too: an unstamped pre-C1 persona edge never
# matches the seed MERGE, so every re-seed duplicates it
# (deep review read-path-currency-4).
_BACKFILL_INTERNAL_TYPES = (
    "HAS_TRAIT",
    "HAS_CAPABILITY",
    "HAS_PREFERENCE",
    "IS_UNCERTAIN_ABOUT",
)

_BACKFILL_GUARD = "r.source_utterance_id IS NULL AND type(r) IN $backfill_types"


def backfill_bitemporal(
    connection: GraphConnection,
    ontology_version: str,
    dry_run: bool = False,
) -> dict[str, int]:
    """One-shot, idempotent bitemporal backfill for pre-C1 fact edges.

    Stamps the C1 fields on every extractable-type edge that lacks
    `source_utterance_id` (the guard that makes re-runs no-ops). SET-to-NULL
    in Cypher removes a property -- absent equals null for every C1 read, so
    only populated fields materialize:
    - source_utterance_id + version_key: 'seed' for legacy seed edges
      (event_id='seed'), else source_event_id, else a stable
      'legacy-' + elementId(r) marker (design 4.4).
    - recorded_at: the legacy created_at (best available fact-time).
    - recorded_until / is_latest_belief: from the legacy status property
      ('superseded' edges are transaction-closed at their updated_at).
    - valid_to: legacy temporal_status='past' closes at updated_at.
      (valid_from stays absent = open lower bound; the legacy 'future'
      status is dropped -- both documented deviations from design 4.4,
      acceptable at post-reset scale.)
    - ontology_version: corrected to the current version (drift fix, 4.7).

    The graph is small (post-reset scale); a single UPDATE is sufficient --
    APOC batching is unnecessary until edge counts demand it.
    """
    # Undirected predicates the engine reads/writes ONLY in lexical
    # (min)->(max) direction. Closed ontology set -- the f-string TYPE
    # interpolation below is allowlist-bounded (Cypher cannot parameterize
    # relationship types).
    undirected_types = [
        name for name in EXTRACTABLE_RELATIONSHIP_TYPES if not EDGE_TYPES_BY_NAME[name].directional
    ]

    params: dict[str, Any] = {
        "backfill_types": list(EXTRACTABLE_RELATIONSHIP_TYPES) + list(_BACKFILL_INTERNAL_TYPES)
    }
    if dry_run:
        rows = connection.execute_query(
            f"MATCH (:__Entity__)-[r]->(:__Entity__) WHERE {_BACKFILL_GUARD} "
            "RETURN count(r) AS n",
            params,
        )
        reverse_candidates = 0
        for name in undirected_types:
            rev = connection.execute_query(
                f"MATCH (a:__Entity__)-[r:{name}]->(b:__Entity__) "
                "WHERE a.id > b.id RETURN count(r) AS n",
                None,
            )
            reverse_candidates += int(rev[0]["n"]) if rev else 0
        return {
            "candidates": int(rows[0]["n"]) if rows else 0,
            "undirected_reverse_candidates": reverse_candidates,
        }

    params["ontology_version"] = ontology_version
    rows = connection.execute_write(
        f"MATCH (:__Entity__)-[r]->(:__Entity__) WHERE {_BACKFILL_GUARD} "
        "SET r.source_utterance_id = CASE WHEN r.event_id = 'seed' THEN 'seed' "
        "ELSE coalesce(r.source_event_id, 'legacy-' + elementId(r)) END, "
        "r.version_key = CASE WHEN r.event_id = 'seed' THEN 'seed' "
        "ELSE coalesce(r.source_event_id, 'legacy-' + elementId(r)) END, "
        "r.recorded_at = coalesce(r.recorded_at, r.created_at), "
        "r.recorded_until = CASE WHEN r.status = 'superseded' "
        "THEN coalesce(r.updated_at, r.created_at) ELSE NULL END, "
        "r.is_latest_belief = (coalesce(r.status, 'active') <> 'superseded'), "
        "r.correction = false, "
        "r.valid_to = CASE WHEN r.temporal_status = 'past' "
        "THEN coalesce(r.updated_at, r.created_at) ELSE NULL END, "
        "r.ontology_version = $ontology_version "
        "RETURN count(r) AS updated",
        params,
    )

    # Canonicalize legacy undirected edges (design 4.1): a reverse-direction
    # WORKS_WITH/RELATED_TO row is invisible to the engine's same-fact
    # fetches, so re-assertions append a canonical twin instead of
    # reinforcing and the pair coexists as permanent duplicates. MERGE on
    # version_key keeps this idempotent and collision-safe: when a canonical
    # twin already exists, the twin wins and the reverse row is dropped.
    # Runs AFTER stamping so reversed rows carry version_key.
    reversed_total = 0
    for name in undirected_types:
        rev_rows = connection.execute_write(
            f"MATCH (a:__Entity__)-[r:{name}]->(b:__Entity__) WHERE a.id > b.id "
            f"MERGE (b)-[c:{name} {{version_key: r.version_key}}]->(a) "
            "ON CREATE SET c = properties(r) "
            "WITH r DELETE r "
            "RETURN count(r) AS reversed",
            None,
        )
        reversed_total += int(rev_rows[0].get("reversed", 0)) if rev_rows else 0

    return {
        "edges_backfilled": int(rows[0]["updated"]) if rows else 0,
        "undirected_canonicalized": reversed_total,
    }
