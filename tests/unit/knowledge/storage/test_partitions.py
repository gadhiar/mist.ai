# tests/unit/knowledge/storage/test_partitions.py
"""Unit tests for the partition label constants."""

from backend.knowledge.storage.partitions import (
    ENTITY_LABEL,
    MIST_SKILL_ID_PREFIX,
    PROVENANCE_LABEL,
    SELF_MODEL_LABEL,
    SELF_MODEL_TYPES,
    is_mist_skill_id,
)


def test_partition_labels_are_the_canonical_strings():
    assert ENTITY_LABEL == "__Entity__"
    assert PROVENANCE_LABEL == "__Provenance__"
    assert SELF_MODEL_LABEL == "__SelfModel__"


def test_self_model_types_is_the_five_internal_entity_types():
    assert (
        frozenset(
            {
                "MistIdentity",
                "MistTrait",
                "MistCapability",
                "MistPreference",
                "MistUncertainty",
            }
        )
        == SELF_MODEL_TYPES
    )


def test_self_model_types_is_immutable():
    assert isinstance(SELF_MODEL_TYPES, frozenset)


def test_mist_skill_ids_carry_the_fold_prefix():
    assert MIST_SKILL_ID_PREFIX == "mist-skill-"
    assert is_mist_skill_id("mist-skill-alarms")
    assert is_mist_skill_id(MIST_SKILL_ID_PREFIX + "lights")


def test_other_self_model_ids_are_not_mist_skill_ids():
    for entity_id in ("mist-identity", "cap-search-graph", "skill-alarms", "", "mist-skill"):
        assert not is_mist_skill_id(entity_id)
