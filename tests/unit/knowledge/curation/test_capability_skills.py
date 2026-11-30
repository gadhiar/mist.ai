"""MIST's skills, folded from the capability actions the event store recorded.

`fold_skills` is checked as a pure function over `CapabilityAction` values;
`CapabilitySkillFold.run` over a real in-memory event store and a recording
fake executor, since its contract is the Cypher and parameters it sends.
"""

from __future__ import annotations

import json
import math
import threading
from datetime import UTC, datetime
from typing import Any

import pytest

from backend.capabilities.catalog import FIND_TOOLS, USE_TOOL
from backend.capabilities.proposals import CONFIRM_TOOL
from backend.errors import CurationError
from backend.event_store.models import CapabilityAction, ConversationTurnEvent
from backend.event_store.store import EventStore
from backend.extraction_backlog.cutover import SEED_ONLY_PROBE_CYPHER
from backend.knowledge.curation import capability_skills
from backend.knowledge.curation.capability_skills import (
    SKILL_MIN_OK,
    CapabilitySkillFold,
    CapabilitySkillJob,
    MistSkill,
    fold_skills,
)
from backend.knowledge.ontologies.v1_0_0 import MIST_CAPABILITY
from backend.knowledge.storage.partitions import MIST_SKILL_ID_PREFIX, SELF_MODEL_LABEL

ONTOLOGY = "1.4.0"


def _at(hour: int, minute: int = 0) -> str:
    return datetime(2026, 11, 1, hour, minute, tzinfo=UTC).isoformat()


def _act(
    tool: str,
    status: str = "ok",
    *,
    hour: int = 9,
    minute: int = 0,
    session_id: str = "s1",
    turn_index: int = 0,
    capability: str | None = None,
) -> CapabilityAction:
    return CapabilityAction(
        timestamp=_at(hour, minute),
        session_id=session_id,
        turn_index=turn_index,
        tool=tool,
        capability=capability or tool.split(".")[0],
        status=status,
    )


class RecordingExecutor:
    """Records each query and write, and answers like a graph holding `mist-identity`."""

    def __init__(self, *, identity: bool = True) -> None:
        self.identity = identity
        self.queries: list[tuple[str, dict[str, Any] | None]] = []
        self.writes: list[tuple[str, dict[str, Any] | None]] = []

    async def execute_query(
        self, query: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        self.queries.append((query, params))
        if "MistIdentity" in query:
            return [{"id": "mist-identity"}] if self.identity else []
        return []

    async def execute_write(
        self, query: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        self.writes.append((query, params))
        if "MERGE" in query:
            merged = len(params["skills"]) if self.identity and params else 0
            return [{"merged": merged}]
        return []

    def merge_write(self) -> tuple[str, dict[str, Any]]:
        [write] = [w for w in self.writes if "MERGE" in w[0]]
        assert write[1] is not None
        return write[0], write[1]

    def delete_write(self) -> tuple[str, dict[str, Any]]:
        [write] = [w for w in self.writes if "DELETE" in w[0]]
        assert write[1] is not None
        return write[0], write[1]


def _store(turns: list[tuple[str, int, str, list[dict[str, str]]]]) -> EventStore:
    """An in-memory store of capability turns: (session, turn index, timestamp, actions)."""
    store = EventStore(db_path=":memory:")
    store.initialize()
    sessions = sorted({session for session, _, _, _ in turns})
    for session in sessions:
        store.start_session(session, origin="test" if session.startswith("eval") else "real")
    for session, index, stamp, actions in turns:
        store.append_turn(
            ConversationTurnEvent(
                session_id=session,
                turn_index=index,
                timestamp=datetime.fromisoformat(stamp),
                user_utterance="u",
                system_response="r",
                tool_calls=[
                    {
                        "name": actions[0]["tool"] if actions else "find_tools",
                        "args": {},
                        "kind": "capability",
                        "actions": actions,
                    }
                ],
                ontology_version=ONTOLOGY,
                event_id=f"{session}-{index}",
            )
        )
    return store


def _record(tool: str, status: str = "ok") -> dict[str, str]:
    return {"tool": tool, "capability": tool.split(".")[0], "status": status, "args": ""}


def _wilson_lower_bound(ok: int, invalid: int) -> float:
    """The textbook Wilson score lower bound at z = 1.96, written out independently."""
    n = ok + invalid
    p = ok / n
    z = 1.96
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round((centre - margin) / (1 + z * z / n), 4)


class TestFoldSkills:
    def test_a_domain_needs_three_ok_actions(self):
        assert SKILL_MIN_OK == 3
        two = [_act("alarms.set", turn_index=i) for i in range(2)]
        three = [_act("alarms.set", turn_index=i) for i in range(3)]

        assert fold_skills(two) == ()
        assert [s.entity_id for s in fold_skills(three)] == ["mist-skill-alarms"]

    def test_one_skill_per_tool_domain_sorted_by_id(self):
        actions = [
            *[_act("timers.start", turn_index=i) for i in range(3)],
            _act("alarms.set", turn_index=3),
            _act("alarms.cancel", turn_index=4),
            _act("alarms.list", turn_index=5),
            *[_act("clock.now", turn_index=6 + i) for i in range(4)],
        ]

        skills = fold_skills(actions)

        assert [(s.entity_id, s.domain, s.ok) for s in skills] == [
            ("mist-skill-alarms", "alarms", 3),
            ("mist-skill-clock", "clock", 4),
            ("mist-skill-timers", "timers", 3),
        ]

    def test_the_domain_is_the_tool_prefix_not_the_owning_capability(self):
        # alarms owns `timers.start`; the skill is still `timers`.
        actions = [_act("timers.start", capability="alarms", turn_index=i) for i in range(3)]

        assert [s.domain for s in fold_skills(actions)] == ["timers"]

    def test_meta_tools_are_never_a_domain(self):
        assert frozenset({USE_TOOL, FIND_TOOLS, CONFIRM_TOOL}) == capability_skills.META_TOOLS
        actions = [
            _act(name, turn_index=i)
            for i, name in enumerate([USE_TOOL, FIND_TOOLS, CONFIRM_TOOL] * 3)
        ]

        assert fold_skills(actions) == ()

    def test_use_tool_and_confirmation_count_under_the_inner_tool(self):
        """The row records the inner tool for both meta-tools, so their actions
        name `lights.power` and count under `lights`.
        """
        store = _store(
            [
                ("s1", 0, _at(9), [_record("lights.power")]),
                ("s1", 1, _at(10), [_record("lights.power")]),
                ("s1", 2, _at(11), [_record("lights.adjust")]),
            ]
        )
        # Rewrite the first two entries as `use_tool` and `confirmation.decide`
        # calls, the shape the conversation handler stores.
        conn = store._get_connection()
        for index, name in ((0, USE_TOOL), (1, CONFIRM_TOOL)):
            conn.execute(
                "UPDATE conversation_turn_events SET tool_calls = ? WHERE event_id = ?",
                (
                    json.dumps(
                        [
                            {
                                "name": name,
                                "args": {},
                                "kind": "capability",
                                "actions": [_record("lights.power")],
                            }
                        ]
                    ),
                    f"s1-{index}",
                ),
            )
        conn.commit()

        skills = fold_skills(store.list_capability_actions(ONTOLOGY, ("real",)))

        assert [(s.domain, s.ok) for s in skills] == [("lights", 3)]

    def test_example_count_and_proficiency_from_ok_and_invalid_args_only(self):
        actions = [
            *[_act("alarms.set", "ok", turn_index=i) for i in range(8)],
            _act("alarms.set", "invalid_args", turn_index=8),
            _act("alarms.set", "invalid_args", turn_index=9),
            *[
                _act("alarms.set", status, turn_index=10 + i)
                for i, status in enumerate(
                    ["unavailable", "error", "denied", "pending_confirmation", "not_run"]
                )
            ],
        ]

        [skill] = fold_skills(actions)

        assert (skill.ok, skill.invalid_args) == (8, 2)
        # Hand-computed: p = 0.8, n = 10, z = 1.96.
        # centre = 0.8 + 3.8416 / 20 = 0.99208
        # margin = 1.96 * sqrt(0.016 + 3.8416 / 400) = 1.96 * 0.1600125 = 0.3136245
        # bound  = (0.99208 - 0.3136245) / (1 + 0.38416) = 0.6784555 / 1.38416 = 0.4902
        assert skill.proficiency == 0.4902
        assert skill.proficiency == _wilson_lower_bound(8, 2)

    def test_proficiency_with_no_invalid_args(self):
        [skill] = fold_skills([_act("clock.now", turn_index=i) for i in range(3)])

        # p = 1, n = 3: (1 + 0.640267 - 0.640267) / (1 + 1.280533) = 0.4385
        assert skill.proficiency == 0.4385
        assert skill.proficiency == _wilson_lower_bound(3, 0)

    def test_other_statuses_do_not_count_toward_the_threshold(self):
        actions = [
            _act("alarms.set", "ok", turn_index=0),
            _act("alarms.set", "ok", turn_index=1),
            *[
                _act("alarms.set", status, turn_index=2 + i)
                for i, status in enumerate(["error", "unavailable", "invalid_args", "denied"])
            ],
        ]

        assert fold_skills(actions) == ()

    def test_created_at_is_the_turn_that_reached_the_threshold(self):
        actions = [
            _act("alarms.set", "ok", hour=8, turn_index=0),
            _act("alarms.set", "invalid_args", hour=9, turn_index=1),
            _act("alarms.set", "ok", hour=10, turn_index=2),
            _act("alarms.set", "error", hour=11, turn_index=3),
            _act("alarms.set", "ok", hour=12, turn_index=4),
            _act("alarms.set", "ok", hour=13, turn_index=5),
            _act("alarms.set", "invalid_args", hour=14, turn_index=6),
            _act("alarms.set", "denied", hour=15, turn_index=7),
        ]

        [skill] = fold_skills(actions)

        assert skill.created_at == _at(12)
        # The latest counted turn: `invalid_args` counts, `denied` does not.
        assert skill.updated_at == _at(14)

    def test_input_order_does_not_change_the_result(self):
        actions = [
            _act("alarms.set", "ok", hour=8 + i, turn_index=i, session_id=f"s{i % 2}")
            for i in range(5)
        ]

        assert fold_skills(actions) == fold_skills(list(reversed(actions)))
        assert fold_skills(actions)[0].created_at == _at(10)

    def test_mist_skill_is_frozen_and_slotted(self):
        [skill] = fold_skills([_act("clock.now", turn_index=i) for i in range(3)])

        assert isinstance(skill, MistSkill)
        assert not hasattr(skill, "__dict__")
        with pytest.raises(AttributeError):
            skill.ok = 9  # type: ignore[misc]


def _three_alarm_turns() -> EventStore:
    return _store([("s1", i, _at(9 + i), [_record("alarms.set")]) for i in range(3)])


class TestCapabilitySkillFoldRun:
    @pytest.mark.asyncio
    async def test_merges_each_node_with_the_full_property_set(self):
        executor = RecordingExecutor()
        fold = CapabilitySkillFold(_three_alarm_turns(), ontology_version=ONTOLOGY)

        skills = await fold.run(executor)

        query, params = executor.merge_write()
        assert f"MERGE (e:{SELF_MODEL_LABEL} {{id: s.id}})" in query
        assert "SET e:MistCapability" in query
        assert [s.entity_id for s in skills] == ["mist-skill-alarms"]
        [node] = params["skills"]
        assert node["id"] == "mist-skill-alarms"
        assert node["properties"] == {
            "id": "mist-skill-alarms",
            "entity_type": "MistCapability",
            "display_name": "Alarms",
            "knowledge_domain": "internal",
            "status": "active",
            "capability_type": "interaction_pattern",
            "source_type": "inferred",
            "learned_from": "capability_use",
            "proficiency": 0.4385,
            "example_count": 3,
            "created_at": _at(11),
            "updated_at": _at(11),
            "ontology_version": ONTOLOGY,
        }

    @pytest.mark.asyncio
    async def test_node_properties_validate_against_mist_capability(self):
        executor = RecordingExecutor()
        await CapabilitySkillFold(_three_alarm_turns(), ontology_version=ONTOLOGY).run(executor)
        [node] = executor.merge_write()[1]["skills"]
        props = node["properties"]

        assert props["entity_type"] == MIST_CAPABILITY.type_name
        assert props["knowledge_domain"] == MIST_CAPABILITY.knowledge_domain.value
        python_types = {"string": str, "float": float, "int": int}
        for definition in MIST_CAPABILITY.required_properties:
            assert definition.name in props
        for definition in (
            *MIST_CAPABILITY.required_properties,
            *MIST_CAPABILITY.optional_properties,
        ):
            if definition.name not in props:
                continue
            value = props[definition.name]
            assert type(value) is python_types[definition.type], definition.name
            if definition.allowed_values is not None:
                assert value in definition.allowed_values, definition.name

    @pytest.mark.asyncio
    async def test_nodes_carry_no_description(self):
        """The persona renders a capability as its display name and description;
        with none, a fold that changes the counts leaves the persona text alone.
        """
        first = RecordingExecutor()
        await CapabilitySkillFold(_three_alarm_turns(), ontology_version=ONTOLOGY).run(first)
        more = _store([("s1", i, _at(9 + i), [_record("alarms.set")]) for i in range(5)])
        second = RecordingExecutor()
        await CapabilitySkillFold(more, ontology_version=ONTOLOGY).run(second)

        [before] = first.merge_write()[1]["skills"]
        [after] = second.merge_write()[1]["skills"]
        assert "description" not in before["properties"]
        assert "description" not in after["properties"]
        assert "description" not in first.merge_write()[0]
        assert before["properties"]["example_count"] != after["properties"]["example_count"]
        assert before["properties"]["display_name"] == after["properties"]["display_name"]

    @pytest.mark.asyncio
    async def test_merges_the_has_capability_edge_from_mist_identity_with_stamps(self):
        executor = RecordingExecutor()
        await CapabilitySkillFold(_three_alarm_turns(), ontology_version=ONTOLOGY).run(executor)

        query, params = executor.merge_write()
        assert "MATCH (m:MistIdentity {id: 'mist-identity'})" in query
        assert "MERGE (m)-[r:HAS_CAPABILITY]->(e)" in query
        assert "r.ontology_version = $ontology_version" in query
        assert "r.learned_from = $learned_from" in query
        assert params["ontology_version"] == ONTOLOGY
        assert params["learned_from"] == "capability_use"

    def test_the_seed_only_probe_counts_a_stamped_edge(self):
        """`promote --seed-only-graph` refuses any relationship with
        `ontology_version`, so the fold's edge is seen even when a reseed gave
        it a `seed_version`; `SkillDerivationJob`'s bare edge is not.
        """
        assert "r.ontology_version IS NOT NULL" in SEED_ONLY_PROBE_CYPHER

    @pytest.mark.asyncio
    async def test_deletes_fold_nodes_absent_from_the_result(self):
        executor = RecordingExecutor()
        await CapabilitySkillFold(_three_alarm_turns(), ontology_version=ONTOLOGY).run(executor)

        query, params = executor.delete_write()
        assert f"MATCH (e:{SELF_MODEL_LABEL})" in query
        assert "e.id STARTS WITH $prefix" in query
        assert "NOT e.id IN $keep" in query
        assert "DETACH DELETE e" in query
        assert params == {"prefix": MIST_SKILL_ID_PREFIX, "keep": ["mist-skill-alarms"]}

    @pytest.mark.asyncio
    async def test_an_empty_result_deletes_every_fold_node_and_merges_nothing(self):
        executor = RecordingExecutor()
        store = _store([("s1", 0, _at(9), [_record("alarms.set")])])

        skills = await CapabilitySkillFold(store, ontology_version=ONTOLOGY).run(executor)

        assert skills == ()
        assert not [w for w in executor.writes if "MERGE" in w[0]]
        assert executor.delete_write()[1] == {"prefix": MIST_SKILL_ID_PREFIX, "keep": []}

    @pytest.mark.asyncio
    async def test_raises_when_mist_identity_is_absent(self):
        executor = RecordingExecutor(identity=False)
        fold = CapabilitySkillFold(_three_alarm_turns(), ontology_version=ONTOLOGY)

        with pytest.raises(CurationError, match="mist-identity"):
            await fold.run(executor)
        assert executor.writes == []

    @pytest.mark.asyncio
    async def test_raises_when_the_merge_writes_fewer_nodes_than_the_result(self):
        class VanishingIdentity(RecordingExecutor):
            async def execute_write(self, query, params=None):
                self.writes.append((query, params))
                return [{"merged": 0}] if "MERGE" in query else []

        fold = CapabilitySkillFold(_three_alarm_turns(), ontology_version=ONTOLOGY)

        with pytest.raises(CurationError, match="merged 0 of 1"):
            await fold.run(VanishingIdentity())

    @pytest.mark.asyncio
    async def test_reads_real_turns_of_its_ontology_version_only(self):
        store = _store(
            [
                *[("s1", i, _at(9 + i), [_record("alarms.set")]) for i in range(2)],
                *[("eval-1", i, _at(9 + i), [_record("alarms.set")]) for i in range(3)],
            ]
        )

        skills = await CapabilitySkillFold(store, ontology_version=ONTOLOGY).run(
            RecordingExecutor()
        )
        other = await CapabilitySkillFold(_three_alarm_turns(), ontology_version="9.9.9").run(
            RecordingExecutor()
        )

        assert skills == ()
        assert other == ()

    @pytest.mark.asyncio
    async def test_two_runs_over_one_store_send_byte_identical_parameters(self):
        store = _store(
            [
                *[("s1", i, _at(9, i), [_record("alarms.set")]) for i in range(4)],
                *[
                    ("s2", i, _at(10, i), [_record("timers.start", "invalid_args")])
                    for i in range(2)
                ],
                *[("s2", 9 + i, _at(11, i), [_record("timers.start")]) for i in range(3)],
            ]
        )
        first, second = RecordingExecutor(), RecordingExecutor()
        fold = CapabilitySkillFold(store, ontology_version=ONTOLOGY)

        await fold.run(first)
        await fold.run(second)

        assert first.writes == second.writes
        assert json.dumps(first.writes, sort_keys=False) == json.dumps(
            second.writes, sort_keys=False
        )

    @pytest.mark.asyncio
    async def test_reads_the_actions_off_the_event_loop_thread(self):
        """The read decodes every real turn's JSON; on the loop it would stall
        the WebSocket for as long as the log takes to read.
        """

        class ThreadRecordingStore:
            def __init__(self) -> None:
                self.calls: list[tuple[int, str | None, tuple[str, ...] | None]] = []

            def list_capability_actions(
                self, ontology_version: str | None, origins: tuple[str, ...] | None
            ) -> list[CapabilityAction]:
                self.calls.append((threading.get_ident(), ontology_version, origins))
                return [_act("alarms.set", hour=9 + i, turn_index=i) for i in range(3)]

        store = ThreadRecordingStore()
        fold = CapabilitySkillFold(store, ontology_version=ONTOLOGY)  # type: ignore[arg-type]

        skills = await fold.run(RecordingExecutor())

        [(reader, ontology_version, origins)] = store.calls
        assert reader != threading.get_ident()
        assert (ontology_version, origins) == (ONTOLOGY, ("real",))
        assert [s.entity_id for s in skills] == ["mist-skill-alarms"]


class TestCapabilitySkillJob:
    @pytest.mark.asyncio
    async def test_runs_the_fold_on_the_executor_it_was_given(self):
        executor = RecordingExecutor()
        fold = CapabilitySkillFold(_three_alarm_turns(), ontology_version=ONTOLOGY)
        job = CapabilitySkillJob(fold, executor)

        result = await job.run()

        assert [s.entity_id for s in result] == ["mist-skill-alarms"]
        assert executor.merge_write()[1]["skills"][0]["id"] == "mist-skill-alarms"
