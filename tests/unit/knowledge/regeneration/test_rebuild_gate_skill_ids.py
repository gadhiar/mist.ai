"""The rebuild gate leaves the capability skill fold's nodes out of live-versus-rebuilt.

The live fold runs on the curation schedule (daily), so the live graph's
`mist-skill-*` nodes can lag the event store a rebuild just folded. Counting
them would fail the self-model gate, and diffing them would report a
divergence, for a reason that is timing and not derivation. Their determinism
is pinned instead by test_rebuild_skill_fold.py (two rebuilds agree; the live
job and the rebuild agree over one store), and the rebuild-twice gate still
compares them.

Every other self-model node is still counted and compared: the exclusion is
the fold's id prefix and nothing wider.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from backend.knowledge.regeneration.rebuild_gate import (
    RebuildDeterminismError,
    RebuildDivergenceError,
    RebuildVacuityError,
    assert_live_equals_rebuilt,
    assert_rebuild_twice_identical,
    assert_self_model_applied,
    live_vs_rebuilt_report,
)
from backend.knowledge.storage.partitions import MIST_SKILL_ID_PREFIX

_SEED_IDS = ["mist-identity", "mist-trait-warm", "mist-cap-memory"]


def _skill(domain: str, *, ok: int = 3) -> dict[str, Any]:
    return {
        "id": MIST_SKILL_ID_PREFIX + domain,
        "labels": ["MistCapability", "__SelfModel__"],
        "properties": {"display_name": domain.capitalize(), "example_count": ok},
    }


def _has_capability(domain: str) -> dict[str, Any]:
    return {
        "source": "mist-identity",
        "type": "HAS_CAPABILITY",
        "target": MIST_SKILL_ID_PREFIX + domain,
        "properties": {"learned_from": "capability_use"},
    }


def _form(
    *,
    skills: dict[str, int] | None = None,
    self_model_ids: list[str] | None = None,
    entity_ids: tuple[str, ...] = ("rust",),
) -> str:
    """A canonical form, shaped as `canonical_graph_form` writes one."""
    skills = skills or {}
    nodes = [
        {"id": node_id, "labels": ["__SelfModel__"], "properties": {}}
        for node_id in (self_model_ids if self_model_ids is not None else _SEED_IDS)
    ]
    nodes += [_skill(domain, ok=ok) for domain, ok in skills.items()]
    relationships = [
        {
            "source": "mist-identity",
            "type": "HAS_TRAIT",
            "target": "mist-trait-warm",
            "properties": {},
        }
    ]
    relationships += [_has_capability(domain) for domain in skills]
    payload = {
        "nodes": [
            {"id": node_id, "labels": ["__Entity__"], "properties": {}} for node_id in entity_ids
        ],
        "relationships": [],
        "self_model": {
            "nodes": sorted(nodes, key=lambda n: n["id"]),
            "relationships": sorted(relationships, key=lambda r: r["target"]),
        },
        "self_model_cross_layer_edges": [],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


class TestTheSelfModelCountLeavesFoldIdsOut:
    def test_skills_on_one_side_only_do_not_fail_the_count(self):
        assert_self_model_applied(_form(skills={"alarms": 3, "timers": 4}), _form())
        assert_self_model_applied(_form(), _form(skills={"alarms": 3}))

    def test_a_missing_seed_node_still_fails_even_when_a_skill_makes_up_the_count(self):
        rebuilt = _form(self_model_ids=_SEED_IDS[:-1], skills={"alarms": 3})

        with pytest.raises(RebuildVacuityError, match="live carries 3 .* the rebuild carries 2"):
            assert_self_model_applied(_form(), rebuilt)

    def test_a_self_model_of_skills_alone_is_still_empty(self):
        only_skills = _form(self_model_ids=[], skills={"alarms": 3})

        with pytest.raises(RebuildVacuityError, match="both sides carry 0"):
            assert_self_model_applied(only_skills, only_skills)

    def test_an_id_that_only_resembles_the_prefix_is_counted(self):
        live = _form(self_model_ids=[*_SEED_IDS, "mist-skills-index"])

        with pytest.raises(RebuildVacuityError, match="live carries 4"):
            assert_self_model_applied(live, _form())


class TestLiveVersusRebuiltLeavesFoldIdsOut:
    def test_forms_that_differ_only_in_skills_are_equal(self):
        live = _form(skills={"alarms": 3})
        rebuilt = _form(skills={"alarms": 5, "timers": 3})

        assert_live_equals_rebuilt(live, rebuilt)
        assert live_vs_rebuilt_report(live, rebuilt).startswith("live == rebuilt")

    def test_a_skill_edge_left_without_its_node_is_left_out_too(self):
        payload = json.loads(_form())
        payload["self_model"]["relationships"].append(_has_capability("alarms"))
        dangling = json.dumps(payload, sort_keys=True, indent=2) + "\n"

        assert_live_equals_rebuilt(dangling, _form())

    def test_a_differing_self_model_node_still_diverges(self):
        live = _form(skills={"alarms": 3})
        rebuilt = _form(self_model_ids=[*_SEED_IDS, "mist-trait-curious"], skills={"alarms": 3})

        with pytest.raises(RebuildDivergenceError, match="mist-trait-curious"):
            assert_live_equals_rebuilt(live, rebuilt)
        assert live_vs_rebuilt_report(live, rebuilt).startswith("live != rebuilt")

    def test_a_differing_entity_still_diverges(self):
        with pytest.raises(RebuildDivergenceError, match="python"):
            assert_live_equals_rebuilt(_form(), _form(entity_ids=("rust", "python")))

    def test_the_diff_names_no_fold_id(self):
        live = _form(skills={"alarms": 3})
        rebuilt = _form(self_model_ids=[*_SEED_IDS, "mist-trait-curious"], skills={"timers": 3})

        with pytest.raises(RebuildDivergenceError) as excinfo:
            assert_live_equals_rebuilt(live, rebuilt)

        assert MIST_SKILL_ID_PREFIX not in str(excinfo.value)


class TestRebuildTwiceStillComparesFoldIds:
    def test_two_rebuilds_that_differ_in_a_skill_are_not_identical(self):
        """Both builds fold one log, so a difference here is non-determinism."""
        with pytest.raises(RebuildDeterminismError):
            assert_rebuild_twice_identical(_form(skills={"alarms": 3}), _form(skills={"alarms": 4}))
