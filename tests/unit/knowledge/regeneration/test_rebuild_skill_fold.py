"""The rebuild writes MIST's capability skills, as the live fold does.

`CapabilitySkillJob` folds the event store's capability actions into
`mist-skill-*` `MistCapability` nodes on the live graph. A cutover swaps a
rebuilt staging graph in for live, so a rebuild that did not run the same fold
would drop every skill at promotion. These tests pin that `LogRegenerator`
requires the fold, runs it on staging after the replay loop and before the
journal's terminal row, on a fresh and a resumed job, and finalizes the job as
failed when the fold fails. They also pin that the fold's result is a function
of the log alone: two rebuilds agree, and a rebuild agrees with the live job.

`FakeSkillFold` and `SkillGraph` live here and are imported by the other
`LogRegenerator` construction sites in the unit tier, which test the replay
rather than the fold and need only something that satisfies the constructor.
The regenerators here come from the conftest's `regenerator_factory`.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from backend.errors import CurationError, MistError
from backend.event_store.models import ConversationTurnEvent
from backend.event_store.store import EventStore
from backend.knowledge.curation.capability_skills import (
    CapabilitySkillFold,
    CapabilitySkillJob,
)
from backend.knowledge.extraction_cache import OUTCOME_SKIPPED, SKIP_RATE_LIMITED, ExtractionCache
from backend.knowledge.regeneration.log_regenerator import LogRegenerator
from backend.knowledge.seed.loader import load_seed_documents
from backend.knowledge.storage.partitions import MIST_SKILL_ID_PREFIX, is_mist_skill_id

STAGING_URI = "bolt://mist-neo4j-staging:7687"
LIVE_URI = "bolt://mist-neo4j:7687"

ONTOLOGY = "1.4.0"
EXTRACTION = "2026-06-14-r5"
MODEL_HASH = "test-model-hash"
EPOCH_TS = "2026-11-01T08:00:00+00:00"
JOB_ID = "rebuild-1-skills"

_REPO_ROOT = Path(__file__).resolve().parents[4]


# ---------------------------------------------------------------------------
# Doubles shared with the other construction sites.
# ---------------------------------------------------------------------------


class SkillGraph:
    """An in-memory graph that answers the fold's three statements.

    It holds `mist-identity` unless told not to, applies the merge as the
    Cypher does (`SET e = s.properties` replaces every property; the edge
    from `mist-identity` carries the two stamps) and the delete as a
    `DETACH DELETE` of fold nodes the result no longer keeps. A model of the
    statements, not a Neo4j: what the comparisons below rely on is that one
    fold run gives one state, which the parameters alone decide.
    """

    def __init__(self, *, identity: bool = True) -> None:
        self.identity = identity
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.statements: list[str] = []

    async def execute_query(
        self, query: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        self.statements.append(query)
        if "MistIdentity" in query and self.identity:
            return [{"id": "mist-identity"}]
        return []

    async def execute_write(
        self, query: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        self.statements.append(query)
        params = params or {}
        if "skills" in params:
            if not self.identity:
                return [{"merged": 0}]
            for skill in params["skills"]:
                self.nodes[skill["id"]] = dict(skill["properties"])
                self.edges[("mist-identity", "HAS_CAPABILITY", skill["id"])] = {
                    "ontology_version": params["ontology_version"],
                    "learned_from": params["learned_from"],
                }
            return [{"merged": len(params["skills"])}]
        if "prefix" in params:
            gone = {
                node_id
                for node_id in self.nodes
                if node_id.startswith(params["prefix"]) and node_id not in params["keep"]
            }
            for node_id in gone:
                del self.nodes[node_id]
            self.edges = {
                key: props
                for key, props in self.edges.items()
                if key[0] not in gone and key[2] not in gone
            }
            return []
        raise AssertionError(f"SkillGraph does not model this statement: {query}")


class FakeSkillFold:
    """Stands in for `CapabilitySkillFold` where a test is about the replay.

    Records the executor of each run, so a test can see the fold was handed
    the staging graph, and appends "fold" to a shared order list when given
    one. `error` makes the run raise it, to drive the failure path.
    """

    def __init__(
        self, *, order_sink: list[str] | None = None, error: MistError | None = None
    ) -> None:
        self.executors: list[Any] = []
        self._order_sink = order_sink
        self._error = error

    async def run(self, executor: Any) -> tuple:
        self.executors.append(executor)
        if self._order_sink is not None:
            self._order_sink.append("fold")
        if self._error is not None:
            raise self._error
        return ()


# ---------------------------------------------------------------------------
# A capability log: real turns with recorded actions, all cached as skipped.
# ---------------------------------------------------------------------------


def _at(hour: int) -> str:
    return f"2026-11-01T{hour:02d}:00:00+00:00"


def _record(tool: str, status: str = "ok") -> dict[str, str]:
    return {"tool": tool, "capability": tool.split(".")[0], "status": status, "args": ""}


# (event_id, timestamp, actions). Alarms reach the threshold at 11:00 with one
# refusal for its arguments; timers reach it at 14:00; lights stop at two.
_TURNS: list[tuple[str, str, list[dict[str, str]]]] = [
    ("t-0", _at(9), [_record("alarms.set")]),
    ("t-1", _at(10), [_record("alarms.set"), _record("timers.start")]),
    ("t-2", _at(11), [_record("alarms.list")]),
    ("t-3", _at(12), [_record("alarms.set", "invalid_args"), _record("lights.on")]),
    ("t-4", _at(13), [_record("timers.start"), _record("lights.on")]),
    ("t-5", _at(14), [_record("timers.cancel")]),
]


def _capability_store() -> EventStore:
    store = EventStore(db_path=":memory:")
    store.initialize()
    store.start_session("s-real", input_modality="text", origin="real")
    for index, (event_id, stamp, actions) in enumerate(_TURNS):
        store.append_turn(
            ConversationTurnEvent(
                session_id="s-real",
                turn_index=index,
                timestamp=datetime.fromisoformat(stamp),
                user_utterance="set it",
                system_response="Done.",
                tool_calls=[
                    {
                        "name": actions[0]["tool"],
                        "args": {},
                        "kind": "capability",
                        "actions": actions,
                    }
                ],
                ontology_version=ONTOLOGY,
                event_id=event_id,
            )
        )
    return store


def _skipped_cache() -> ExtractionCache:
    """Every turn cached as a recorded skip, so the replay curates nothing."""
    cache = ExtractionCache(":memory:")
    cache.initialize()
    for event_id, stamp, _ in _TURNS:
        cache.put(
            event_id,
            ONTOLOGY,
            EXTRACTION,
            MODEL_HASH,
            outcome=OUTCOME_SKIPPED,
            skip_reason=SKIP_RATE_LIMITED,
            entities=[],
            relationships=[],
            created_at=stamp,
        )
    return cache


def _epoch() -> dict[str, Any]:
    return {
        "epoch_id": 1,
        "ontology_version": ONTOLOGY,
        "extraction_version": EXTRACTION,
        "model_hash": MODEL_HASH,
        "activated_at": EPOCH_TS,
    }


class _OrderJournal:
    """A durable journal that records its rows into a shared order list."""

    durable = True

    def __init__(self, order_sink: list[str]) -> None:
        self._order_sink = order_sink
        self.finalized: list[dict[str, Any]] = []

    def create(self, **_kwargs: Any) -> None:
        self._order_sink.append("create")

    def checkpoint(self, job_id: str, last_event_id: str, processed: int, updated_at: str) -> None:
        self._order_sink.append(f"checkpoint:{last_event_id}")

    def finalize(self, **kwargs: Any) -> None:
        self._order_sink.append(f"finalize:{kwargs['status']}")
        self.finalized.append(kwargs)


def _regenerator(
    factory: Callable[..., LogRegenerator],
    *,
    store: EventStore,
    fold: Any,
    executor: Any,
    journal: Any,
    order_sink: list[str] | None = None,
) -> LogRegenerator:
    """The conftest's regenerator over the capability log, every turn a cached skip."""
    return factory(
        event_store=store,
        extraction_cache=_skipped_cache(),
        journal=journal,
        order_sink=order_sink,
        skill_fold=fold,
        staging_executor=executor,
    )


async def _rebuild(regenerator: LogRegenerator, **kwargs: Any) -> Any:
    return await regenerator.rebuild(
        staging_uri=STAGING_URI,
        live_uri=LIVE_URI,
        epoch=_epoch(),
        min_seed_nodes=1,
        **kwargs,
    )


def _checkpoints(event_ids: list[str]) -> list[str]:
    return [f"checkpoint:{event_id}" for event_id in event_ids]


# ---------------------------------------------------------------------------
# The constructor.
# ---------------------------------------------------------------------------


class TestTheRegeneratorRequiresTheFold:
    @pytest.mark.parametrize("name", ["staging_skill_fold", "staging_executor"])
    def test_the_fold_and_its_staging_executor_are_required_keyword_only(self, name):
        parameter = inspect.signature(LogRegenerator.__init__).parameters[name]

        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty, (
            f"`{name}` has a default. A rebuild that can be built without the fold "
            "promotes a graph with no skills, and nothing downstream notices: the gate "
            "leaves fold-owned ids out of its comparison."
        )


# ---------------------------------------------------------------------------
# Where the fold runs.
# ---------------------------------------------------------------------------


class TestTheFoldRunsAfterTheReplay:
    @pytest.mark.asyncio
    async def test_a_fresh_run_folds_after_the_last_turn_and_before_finalize(
        self, regenerator_factory
    ):
        order: list[str] = []
        fold = FakeSkillFold(order_sink=order)
        staging = SkillGraph()
        regenerator = _regenerator(
            regenerator_factory,
            store=_capability_store(),
            fold=fold,
            executor=staging,
            journal=_OrderJournal(order),
            order_sink=order,
        )

        await _rebuild(regenerator, job_id=JOB_ID)

        assert order == [
            "create",
            "seed",
            *_checkpoints([event_id for event_id, _, _ in _TURNS]),
            "fold",
            "finalize:completed",
        ]
        assert fold.executors == [staging], "the fold ran on something other than staging"

    @pytest.mark.asyncio
    async def test_a_resumed_run_folds_the_whole_log_after_its_remaining_turns(
        self, regenerator_factory
    ):
        order: list[str] = []
        fold = FakeSkillFold(order_sink=order)
        regenerator = _regenerator(
            regenerator_factory,
            store=_capability_store(),
            fold=fold,
            executor=SkillGraph(),
            journal=_OrderJournal(order),
            order_sink=order,
        )

        await _rebuild(regenerator, job_id=JOB_ID, resume_from="t-2")

        assert order == [
            "seed",
            *_checkpoints(["t-3", "t-4", "t-5"]),
            "fold",
            "finalize:completed",
        ]

    @pytest.mark.asyncio
    async def test_a_resumed_run_writes_the_skills_of_turns_the_first_run_replayed(
        self, regenerator_factory
    ):
        """The fold is a total recompute, so a resume past the threshold turns keeps them."""
        staging = SkillGraph()
        regenerator = _regenerator(
            regenerator_factory,
            store=_capability_store(),
            fold=CapabilitySkillFold(_capability_store(), ontology_version=ONTOLOGY),
            executor=staging,
            journal=_OrderJournal([]),
        )

        await _rebuild(regenerator, job_id=JOB_ID, resume_from="t-4")

        assert sorted(staging.nodes) == [
            MIST_SKILL_ID_PREFIX + "alarms",
            MIST_SKILL_ID_PREFIX + "timers",
        ]


class TestAFoldFailureFailsTheJob:
    @pytest.mark.asyncio
    async def test_a_raising_fold_finalizes_the_job_as_failed_with_its_error(
        self, regenerator_factory
    ):
        order: list[str] = []
        journal = _OrderJournal(order)
        error = CurationError("capability skill fold: no MistIdentity 'mist-identity'")
        regenerator = _regenerator(
            regenerator_factory,
            store=_capability_store(),
            fold=FakeSkillFold(order_sink=order, error=error),
            executor=SkillGraph(),
            journal=journal,
            order_sink=order,
        )

        with pytest.raises(CurationError, match="no MistIdentity"):
            await _rebuild(regenerator, job_id=JOB_ID)

        assert order[-2:] == ["fold", "finalize:failed"]
        [finalized] = journal.finalized
        assert finalized["status"] == "failed"
        assert finalized["job_id"] == JOB_ID
        assert "no MistIdentity" in " ".join(json.loads(finalized["errors"]))

    @pytest.mark.asyncio
    async def test_the_real_fold_refuses_a_staging_graph_without_mist_identity(
        self, regenerator_factory
    ):
        journal = _OrderJournal([])
        staging = SkillGraph(identity=False)
        regenerator = _regenerator(
            regenerator_factory,
            store=_capability_store(),
            fold=CapabilitySkillFold(_capability_store(), ontology_version=ONTOLOGY),
            executor=staging,
            journal=journal,
        )

        with pytest.raises(CurationError, match="mist-identity"):
            await _rebuild(regenerator, job_id=JOB_ID)

        assert [row["status"] for row in journal.finalized] == ["failed"]
        assert staging.nodes == {}


# ---------------------------------------------------------------------------
# The fold's result is a function of the log.
# ---------------------------------------------------------------------------


async def _rebuilt_skills(factory: Callable[..., LogRegenerator], store: EventStore) -> SkillGraph:
    staging = SkillGraph()
    regenerator = _regenerator(
        factory,
        store=store,
        fold=CapabilitySkillFold(store, ontology_version=ONTOLOGY),
        executor=staging,
        journal=_OrderJournal([]),
    )
    await _rebuild(regenerator)
    return staging


class TestTheFoldIsReproducible:
    @pytest.mark.asyncio
    async def test_two_rebuilds_of_one_log_write_identical_fold_nodes(self, regenerator_factory):
        store = _capability_store()

        first = await _rebuilt_skills(regenerator_factory, store)
        second = await _rebuilt_skills(regenerator_factory, store)

        assert sorted(first.nodes) == [
            MIST_SKILL_ID_PREFIX + "alarms",
            MIST_SKILL_ID_PREFIX + "timers",
        ], "precondition: the fixture log must yield skills, or equality proves nothing"
        assert first.nodes == second.nodes
        assert first.edges == second.edges

    @pytest.mark.asyncio
    async def test_the_live_job_and_the_rebuild_write_identical_nodes_and_edges(
        self, regenerator_factory
    ):
        store = _capability_store()
        live = SkillGraph()
        await CapabilitySkillJob(CapabilitySkillFold(store, ontology_version=ONTOLOGY), live).run()

        rebuilt = await _rebuilt_skills(regenerator_factory, store)

        assert live.nodes, "precondition: the live job must write skills"
        assert rebuilt.nodes == live.nodes
        assert rebuilt.edges == live.edges
        alarms = rebuilt.nodes[MIST_SKILL_ID_PREFIX + "alarms"]
        assert alarms["created_at"] == _at(11), "created_at must come from the log"
        assert alarms["example_count"] == 3


# ---------------------------------------------------------------------------
# Why the fold may run after the replay: the seed holds no fold-owned id.
# ---------------------------------------------------------------------------


def _skill_ids_in(seed_dir: Path) -> list[str]:
    documents = load_seed_documents(seed_dir)
    ids = [node.id for document in documents for node in document.nodes]
    ids += [
        endpoint
        for document in documents
        for fact in document.facts
        for endpoint in (fact.subject, fact.object)
    ]
    assert ids, f"precondition: the seed at {seed_dir} must define nodes"
    return sorted({node_id for node_id in ids if is_mist_skill_id(node_id)})


class TestTheSeedHoldsNoFoldOwnedId:
    """The fold and the seed commute only while the seed never writes a fold id.

    The seed's `ON MATCH SET n += $properties` would overwrite a fold node's
    counts, and the fold would delete a seeded `mist-skill-*` node it does not
    derive; either way the order of the two would decide the graph.
    """

    def test_the_dev_instance_seed_defines_no_fold_owned_id(self):
        assert _skill_ids_in(_REPO_ROOT / "tests" / "fixtures" / "dev-instance" / "seed") == []

    @pytest.mark.requires_vault
    def test_the_live_seed_source_defines_no_fold_owned_id(self):
        assert _skill_ids_in(_REPO_ROOT / "mist-memory" / "seed") == []
