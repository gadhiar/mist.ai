"""MIST's skills, folded from the capability actions the event store recorded.

What MIST can do on the user's request, and how reliably, is a fact of the log:
every capability call a turn made is stored with its outcome. This module turns
those outcomes into one `MistCapability` per tool domain (the tool name before
the dot: `alarms`, `timers`, `clock`, `lights`, `music`), so the self-model
says what she can do from what she did.

The fold is a total recompute. `fold_skills` is a pure function from the
actions to the skills, and `CapabilitySkillFold.run` makes the fold-owned nodes
(ids with `MIST_SKILL_ID_PREFIX`) exactly its result: it merges each node and
its `HAS_CAPABILITY` edge and deletes a fold node the result no longer holds.
Nothing depends on the wall clock or on an environment setting, so the live
job and a rebuild over the same log write the same nodes.

`SkillDerivationJob` (`skill_derivation.py`) is a separate writer over the
knowledge tools' usage and is gated by `SKILL_DERIVATION_ENABLED`; this fold
is not, since a rebuild writes these nodes whatever that flag says.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from backend.errors import CurationError
from backend.knowledge.storage.partitions import MIST_SKILL_ID_PREFIX, SELF_MODEL_LABEL

if TYPE_CHECKING:
    from backend.event_store.models import CapabilityAction
    from backend.event_store.store import EventStore
    from backend.knowledge.storage.graph_executor import GraphExecutor

logger = logging.getLogger(__name__)

SKILL_MIN_OK = 3
"""`ok` actions a domain needs before it is a skill.

A code constant, not `SkillDerivationConfig`: a rebuild under any environment
must give the same graph.
"""

# The host's meta-tools: `backend.capabilities.catalog.USE_TOOL` and `FIND_TOOLS`,
# and `backend.capabilities.proposals.CONFIRM_TOOL` (a test pins the three).
# Named here rather than imported so the knowledge layer stays free of the
# capability package. They choose or approve a tool rather than act, and the row
# records the inner tool's action, so none of them is a domain.
META_TOOLS: frozenset[str] = frozenset({"use_tool", "find_tools", "confirmation.decide"})

ORIGINS: tuple[str, ...] = ("real",)
"""Only real use is MIST's skill; eval and synthetic turns are left out."""

LEARNED_FROM = "capability_use"
CAPABILITY_TYPE = "interaction_pattern"
SOURCE_TYPE = "inferred"

_OK = "ok"
_INVALID_ARGS = "invalid_args"
_COUNTED = frozenset({_OK, _INVALID_ARGS})

# z for a two-sided 95% interval, as the Wilson bound is usually quoted.
_WILSON_Z = 1.96

_IDENTITY_QUERY = "MATCH (m:MistIdentity {id: 'mist-identity'}) RETURN m.id AS id LIMIT 1"

# `SET e = s.properties` replaces every property, so a fold node holds exactly
# what the fold computed. The edge carries `ontology_version` and `learned_from`
# so `promote --seed-only-graph`'s probe (`SEED_ONLY_PROBE_CYPHER`) counts it.
_MERGE_CYPHER = (
    "MATCH (m:MistIdentity {id: 'mist-identity'}) "
    "UNWIND $skills AS s "
    f"MERGE (e:{SELF_MODEL_LABEL} {{id: s.id}}) "
    "SET e = s.properties "
    "SET e:MistCapability "
    "MERGE (m)-[r:HAS_CAPABILITY]->(e) "
    "SET r.ontology_version = $ontology_version, r.learned_from = $learned_from "
    "RETURN count(e) AS merged"
)

_DELETE_CYPHER = (
    f"MATCH (e:{SELF_MODEL_LABEL}) "
    "WHERE e.id STARTS WITH $prefix AND NOT e.id IN $keep "
    "DETACH DELETE e"
)


@dataclass(frozen=True, slots=True)
class MistSkill:
    """One tool domain MIST has used successfully at least `SKILL_MIN_OK` times.

    Attributes:
        entity_id: The node id, `MIST_SKILL_ID_PREFIX` and the domain.
        domain: The tool name before the dot, e.g. "alarms".
        ok: Actions that succeeded; the node's `example_count`.
        invalid_args: Actions refused for their arguments, which is MIST's
            error; the other failures (unavailable, error, denied, pending,
            not run) are the world's or the user's and are not counted.
        proficiency: The Wilson 95% lower bound of ok / (ok + invalid_args),
            rounded to 4 places, so a few lucky calls do not read as mastery.
        created_at: The timestamp of the turn that reached `SKILL_MIN_OK`.
        updated_at: The timestamp of the latest counted turn.
    """

    entity_id: str
    domain: str
    ok: int
    invalid_args: int
    proficiency: float
    created_at: str
    updated_at: str


@dataclass(slots=True)
class _Tally:
    ok: int = 0
    invalid_args: int = 0
    created_at: str | None = None
    updated_at: str = ""


def _domain(tool: str) -> str | None:
    """The tool's domain, or None for a meta-tool or a name with no domain."""
    if tool in META_TOOLS:
        return None
    domain, dot, _ = tool.partition(".")
    return domain if dot and domain else None


def _wilson_lower_bound(successes: int, trials: int) -> float:
    p = successes / trials
    z2 = _WILSON_Z * _WILSON_Z
    centre = p + z2 / (2 * trials)
    margin = _WILSON_Z * math.sqrt(p * (1 - p) / trials + z2 / (4 * trials * trials))
    return round((centre - margin) / (1 + z2 / trials), 4)


def fold_skills(actions: Iterable[CapabilityAction]) -> tuple[MistSkill, ...]:
    """The skills the actions show, one per tool domain, sorted by id.

    Pure: the result depends on the actions alone. They are put in replay order
    (timestamp, session, turn index; a stable sort keeps call order within a
    turn) before counting, so `created_at` names the turn that reached the
    threshold whatever order the caller passed them in.

    Args:
        actions: Capability actions, typically
            `EventStore.list_capability_actions`.

    Returns:
        A `MistSkill` for each domain with at least `SKILL_MIN_OK` ok actions.
    """
    ordered = sorted(actions, key=lambda a: (a.timestamp, a.session_id, a.turn_index))
    tallies: dict[str, _Tally] = {}
    for action in ordered:
        if action.status not in _COUNTED:
            continue
        domain = _domain(action.tool)
        if domain is None:
            continue
        tally = tallies.setdefault(domain, _Tally())
        if action.status == _OK:
            tally.ok += 1
            if tally.ok == SKILL_MIN_OK:
                tally.created_at = action.timestamp
        else:
            tally.invalid_args += 1
        tally.updated_at = action.timestamp

    skills: list[MistSkill] = []
    for domain, tally in tallies.items():
        if tally.created_at is None:
            continue
        skills.append(
            MistSkill(
                entity_id=MIST_SKILL_ID_PREFIX + domain,
                domain=domain,
                ok=tally.ok,
                invalid_args=tally.invalid_args,
                proficiency=_wilson_lower_bound(tally.ok, tally.ok + tally.invalid_args),
                created_at=tally.created_at,
                updated_at=tally.updated_at,
            )
        )
    return tuple(sorted(skills, key=lambda s: s.entity_id))


def _node_properties(skill: MistSkill, ontology_version: str) -> dict[str, object]:
    """Every property of a fold node, in a fixed order.

    No `description`: the persona lists each `HAS_CAPABILITY` target by display
    name and description, so with none a fold that changes the counts leaves the
    persona text, and the cached prompt prefix, as it was.
    """
    return {
        "id": skill.entity_id,
        "entity_type": "MistCapability",
        "display_name": skill.domain.capitalize(),
        "knowledge_domain": "internal",
        "status": "active",
        "capability_type": CAPABILITY_TYPE,
        "source_type": SOURCE_TYPE,
        "learned_from": LEARNED_FROM,
        "proficiency": skill.proficiency,
        "example_count": skill.ok,
        "created_at": skill.created_at,
        "updated_at": skill.updated_at,
        "ontology_version": ontology_version,
    }


class CapabilitySkillFold:
    """Recomputes MIST's skills from the event store and applies them exactly.

    Shared by the live curation job and the rebuild, which pass their own
    executor, so both write what one function of the log gives.

    Args:
        event_store: The store whose real-origin capability actions are folded.
        ontology_version: The ontology version whose turns are read, and the
            stamp the nodes and edges carry; a rebuild passes its epoch's.
    """

    def __init__(self, event_store: EventStore, *, ontology_version: str) -> None:
        self._event_store = event_store
        self._ontology_version = ontology_version

    async def run(self, executor: GraphExecutor) -> tuple[MistSkill, ...]:
        """Fold every action in scope and make the fold's nodes exactly the result.

        Args:
            executor: The graph to write: live, or a rebuild's staging graph.

        Returns:
            The skills written, sorted by id.

        Raises:
            CurationError: If `mist-identity` is absent, before anything is
                written, or if the merge wrote fewer nodes than the result
                holds. Without the identity the `HAS_CAPABILITY` edge has no
                source, and a skill with no edge is invisible to the persona.
        """
        # Off the loop: the read decodes the JSON of every real turn in the log, and
        # on the loop it would stall the WebSocket for as long as that takes. The
        # store's one connection is opened with `check_same_thread=False` and SQLite
        # runs serialized (`sqlite3.threadsafety == 3`), as `EventStoreProbe` relies on.
        actions = await asyncio.get_running_loop().run_in_executor(
            None,
            self._event_store.list_capability_actions,
            self._ontology_version,
            ORIGINS,
        )
        skills = fold_skills(actions)

        if not await executor.execute_query(_IDENTITY_QUERY):
            raise CurationError(
                "capability skill fold: no MistIdentity 'mist-identity' in the graph; "
                "a skill needs its HAS_CAPABILITY edge from it"
            )

        if skills:
            rows = await executor.execute_write(
                _MERGE_CYPHER,
                {
                    "skills": [
                        {
                            "id": skill.entity_id,
                            "properties": _node_properties(skill, self._ontology_version),
                        }
                        for skill in skills
                    ],
                    "ontology_version": self._ontology_version,
                    "learned_from": LEARNED_FROM,
                },
            )
            merged = int(rows[0]["merged"]) if rows else 0
            if merged != len(skills):
                raise CurationError(
                    f"capability skill fold merged {merged} of {len(skills)} skills; "
                    "'mist-identity' may have been removed during the run"
                )

        await executor.execute_write(
            _DELETE_CYPHER,
            {"prefix": MIST_SKILL_ID_PREFIX, "keep": [skill.entity_id for skill in skills]},
        )
        logger.info(
            "Capability skill fold: %d actions, %d skills (%s)",
            len(actions),
            len(skills),
            ", ".join(f"{s.domain}={s.ok}/{s.ok + s.invalid_args}" for s in skills) or "none",
        )
        return skills


class CapabilitySkillJob:
    """The curation scheduler's job for the fold: runs it on the live graph.

    A job of its own rather than a step of `SkillDerivationJob`, whose flag
    would otherwise switch live skills off while every rebuild still wrote them.

    Args:
        fold: The fold to run.
        executor: The live graph executor.
    """

    def __init__(self, fold: CapabilitySkillFold, executor: GraphExecutor) -> None:
        self._fold = fold
        self._executor = executor

    async def run(self) -> tuple[MistSkill, ...]:
        """Run the fold on the live graph; the scheduler records the result."""
        return await self._fold.run(self._executor)
