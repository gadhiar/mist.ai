# backend/knowledge/storage/partitions.py
"""Canonical Neo4j partition labels and the self-model entity-type set.

Three structural partitions share the graph, each distinguished by a universal
label and kept disjoint by construction (a node carries exactly one partition
label):

- ``__Entity__``    -- user/world facts (the deterministic projection of the
                       utterance log; wiped/rebuilt by R1).
- ``__Provenance__``-- source-anchor metadata (ConversationContext, VaultNote,
                       ExternalSource, ...). Survives an ``__Entity__`` reset
                       because it never carries ``__Entity__``.
- ``__SelfModel__`` -- MIST's self-model (identity/traits/capabilities/
                       preferences/uncertainties). Preserved across rebuilds
                       for the same structural reason.

This module is the single definition of the self-model type set so writers,
schema setup, and the migration agree.
"""

from __future__ import annotations

ENTITY_LABEL = "__Entity__"
PROVENANCE_LABEL = "__Provenance__"
SELF_MODEL_LABEL = "__SelfModel__"

# The stored id of the singleton user node (:__Entity__ {id: "user"}). Neo4j
# property matching is case-sensitive, so every graph read that anchors on the
# user node by id must use exactly this value ("User" matches nothing).
# Writers of this id, established by:
#   grep -n '"id": "user"' backend/knowledge/extraction/prompts.py   (line 49)
#   grep -n '"user_entity_id": USER_ENTITY_ID' backend/knowledge/curation/skill_derivation.py
#     (SkillDerivationJob._create_skill MERGEs {id: $user_entity_id} with this value)
# Readers that take it by id: GraphStore.get_user_relationships_to_entities
# (MATCH (user:__Entity__ {id: $user_id})) via KnowledgeRetriever.retrieve.
USER_ENTITY_ID = "user"

# The five entity types that live in the :__SelfModel__ partition. MistIdentity
# is the singleton root; the other four hang off it via HAS_* edges.
SELF_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "MistIdentity",
        "MistTrait",
        "MistCapability",
        "MistPreference",
        "MistUncertainty",
    }
)

# The id prefix of the `MistCapability` nodes the capability skill fold owns
# (`backend/knowledge/curation/capability_skills.py`), one per tool domain:
# `mist-skill-alarms`. The fold recomputes them from the event store and
# deletes any it no longer derives, so every other writer keeps off these ids:
# Stage 9 leaves them out of its context and refuses an operation on one.
MIST_SKILL_ID_PREFIX = "mist-skill-"


def is_mist_skill_id(entity_id: str) -> bool:
    """Whether `entity_id` names a node the capability skill fold owns.

    One predicate rather than a `startswith` at each reader, so the fold and the
    writers that must leave its nodes alone cannot disagree on the prefix.
    """
    return entity_id.startswith(MIST_SKILL_ID_PREFIX)
