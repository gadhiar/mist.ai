"""R1.2 -- cache-driven log->graph regenerator (proof-first).

Replays the immutable event log (rowid order, epoch-pinned) into a fresh
staging Neo4j, deterministically, with NO in-loop LLM: every turn's extraction
result is pulled from the content-addressed ExtractionCache (coverage REQUIRED).
Each result is curated + reconciled into staging via the existing
`curate_and_store` (dedup + reconcile_turn under the Inv-A9 write lock). The
build-then-swap CUTOVER (deferred) is separate.

The self-model copy-forward + cross-layer re-derivation (R1.2 Task 4) is GONE as
of MIS-130 step A. It read the LIVE graph and MERGEd the `:__SelfModel__`
partition into staging verbatim (`SET x = $props`), so the shipped function was
`f(log, epoch, live_graph)` while the R1 spec claims `f(seed, log, epoch)`.

Step B replaced it with a real seed-apply against staging (`StagingSeeder`),
positioned BEFORE the replay loop rather than where the copy sat after it: the
two writers do not commute, so the position is part of the contract and not a
detail. Two floors run with it and before the first turn -- `assert_seed_applied`
(a node COUNT, so "applied nothing" and "applied something" are different
observables without needing a comparison surface) and
`assert_seed_embeddings_present` (a RE-READ, because `canonical_serialize`
excludes `embedding` and an unembedded graph is byte-identical to a correct one).

What is still owed, as of step B, is step C: the compared surface does not read
the `:__SelfModel__` partition at all (`canonical_graph_form`'s
`include_self_model` defaults False), so the seed-apply is verified by its own
floors and NOT yet by `live == rebuilt`. Do not describe this class as proving
the self-model is reproducible until that lands.

The rebuild NEVER writes to the live GRAPH: `assert_rebuild_target_not_live`
gates the staging URI, and no live connection reaches this class at all any more
-- `rebuild()` takes `live_uri` only as a guard VALUE to compare against, never
as a handle. Pinned by
tests/unit/knowledge/regeneration/test_rebuild_has_no_live_source.py.

That sentence was true and too narrow. It said nothing about the two SQLite
stores this class also holds, and the event store is where the rebuild wrote its
own job/checkpoint rows -- into whichever store it was handed, which for the CLI
is the LIVE one. Progress now goes to an explicitly injected `journal` (see
rebuild_journal.py); the `event_store` dependency is the replay SOURCE and no
row is ever written to it.

Precisely "no rows", not "no bytes": `EventStore._get_connection` runs `PRAGMA
journal_mode=WAL` on every open, which rewrites a non-WAL database's header and
creates `-wal`/`-shm` sidecars. Harmless here -- the live store is already WAL --
but stated exactly, because a too-broad sentence in this same docstring is what
hid the original defect. Neither isolation guard could have caught that defect:
both reason about bolt URIs and cannot see a SQLite path.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from backend.errors import MistError
from backend.knowledge.curation.pipeline import CurationResult
from backend.knowledge.eval_isolation import assert_rebuild_target_not_live
from backend.knowledge.extraction.ontology_extractor import ExtractionResult
from backend.knowledge.extraction_cache import OUTCOME_SKIPPED
from backend.knowledge.regeneration.rebuild_gate import (
    assert_seed_applied,
    assert_seed_embeddings_present,
)
from backend.knowledge.regeneration.rebuild_journal import RebuildJournal

if TYPE_CHECKING:
    from backend.knowledge.curation.capability_skills import CapabilitySkillFold
    from backend.knowledge.storage.graph_executor import GraphExecutor

logger = logging.getLogger(__name__)

# Provenance values a rebuild of the CANONICAL graph replays. Fail-closed:
# `origin` is a guard R1.4 added so probe and eval traffic could be kept out of
# the graph, so the default excludes everything not marked genuine usage. A
# caller that genuinely wants fixture traffic replayed (the golden log, whose
# sessions are `origin='test'` by construction) must say so explicitly.
CANONICAL_ORIGINS: tuple[str, ...] = ("real",)


class ColdCacheError(MistError):
    """Raised when the extraction cache does not cover 100% of the epoch's turns."""


class RebuildScopeError(MistError):
    """The selection matched no turn in a populated log.

    A configuration failure, not a gate failure, and refused before any write.
    See the raise site in `rebuild` for why a warning was not enough. MIS-138.
    """


class RebuildError(MistError):
    """Raised when a rebuild operation cannot proceed."""


@dataclass(frozen=True)
class RebuildReport:
    """Summary returned by LogRegenerator.rebuild on successful completion."""

    job_id: str
    turns_processed: int
    turns_failed: int
    staging_uri: str
    epoch_id: int
    # The DOMAIN the selection ran under, recorded so a run's evidence states it
    # rather than a plan asserting it. `ontology_version` and `origins` are not
    # merely stamps -- both RESTRICT which turns are in the function's domain, and
    # `turns_processed` alone cannot distinguish "replayed the whole log" from
    # "replayed the subset this epoch could see". MIS-138; feeds ADR-023 section 7.
    #
    # Defaulted so existing constructions stay valid; `rebuild` always populates
    # them.
    ontology_version: str | None = None
    origins: tuple[str, ...] = ()
    total_logged: int = 0
    # The seed half of the domain, recorded for the same reason as the three above:
    # `graph = f(seed, log, epoch)` has THREE inputs, and a report naming only the
    # log's two describes a function it did not run. A run whose seed wrote 21 nodes
    # and one whose seed wrote 3 are different derivations that `turns_processed`
    # cannot distinguish. MIS-130 step B; feeds ADR-023 section 7.
    seed_nodes_written: int = 0


class LogRegenerator:
    """Rebuilds a staging entity graph from the event log + extraction cache.

    Dependencies are injected (DI rule): the event store to replay FROM, the
    extraction cache, a curation pipeline already wired to the STAGING graph
    store, and the journal its own progress rows are written TO. The last one is
    required precisely because the first must be the live store -- see
    rebuild_journal.py. The capability skill fold and the staging executor it
    runs on are required too: the live graph's `mist-skill-*` skills are a fold
    of the same event store, and a rebuild must write them to be promotable.
    """

    # No self-model edge-type tuples live here any more (MIS-130 step A). They drove
    # `copy_self_model_partition` and `rederive_self_model_cross_layer_edges`, both
    # retired: the partition they populated was a verbatim photocopy of live, which
    # made the shipped function `f(log, epoch, live_graph)` rather than the spec's
    # `f(seed, log, epoch)`. The replacement is the injected `staging_seeder`, not a
    # shorter or a longer list. See
    # tests/unit/knowledge/regeneration/test_rebuild_has_no_live_source.py.

    def __init__(
        self,
        *,
        event_store,
        extraction_cache,
        staging_curation_pipeline,
        journal: RebuildJournal,
        staging_seeder,
        confidence_scorer,
        temporal_resolver,
        normalizer,
        validator,
        staging_skill_fold: CapabilitySkillFold,
        staging_executor: GraphExecutor,
    ) -> None:
        self._events = event_store
        self._cache = extraction_cache
        self._curation = staging_curation_pipeline
        # REQUIRED for the same reason `journal` is, and the reason is sharper here.
        # `rebuild()` used to reach the `:__SelfModel__` partition by copying it from
        # the LIVE graph; step A deleted that, so between A and B a rebuild produced
        # no self-model at all. A DEFAULTED seeder would make that state reachable
        # again and silent -- and it is the one state MIS-130's hazard paragraph is
        # about, because an empty partition passes determinism (two empty partitions
        # are byte-identical) and passes `live == rebuilt` (the compared surface does
        # not read it). A regenerator that cannot seed cannot be constructed.
        self._seeder = staging_seeder
        # `journal` is REQUIRED, not defaulted to `event_store`, and the REQUIREDNESS
        # is the whole of the protection. A default is what the bug looked like: the
        # replay source must be the LIVE store, so any implicit "journal into the
        # store you were given" sends a dry-run proof's job rows straight to the live
        # ledger. Every caller now states where its progress goes.
        #
        # The `: RebuildJournal` annotation above DOCUMENTS the contract; it does not
        # enforce it. Under `from __future__ import annotations` (:29) the annotation
        # is never evaluated, and nothing here runs `isinstance`, even though the
        # Protocol is `@runtime_checkable` (rebuild_journal.py:32). Verified rather
        # than assumed: `LogRegenerator.__init__.__annotations__` is
        # `{'journal': 'RebuildJournal', ...}` -- the string, unresolved -- and
        # constructing with `journal="not a journal at all"` succeeds, while omitting
        # it raises `TypeError: missing 1 required keyword-only argument: 'journal'`.
        # So a caller that passes the WRONG journal is caught by review and by
        # test_rebuild_cli_is_read_only.py, not here; a caller that passes NONE cannot
        # construct the object at all. Do not read the annotation as a runtime guard.
        self._journal = journal
        # confidence_scorer / temporal_resolver / normalizer / validator are REQUIRED
        # for the same reason `journal` is: a default is how a silently-skipped stage
        # survives. The cache holds RAW Stage-2 output (spec D2) -- replay's whole
        # point is to re-run Stages 3-6 against it under the CURRENT ontology, so an
        # ontology bump is re-derived rather than replaying stale post-Stage-6 state.
        # A caller that forgets one of these four cannot construct a LogRegenerator at
        # all; a caller that passes the wrong one still runs, same non-guarantee as
        # `journal` above.
        self._confidence_scorer = confidence_scorer
        self._temporal_resolver = temporal_resolver
        self._normalizer = normalizer
        self._validator = validator
        # REQUIRED for the reason `staging_seeder` is. The live curation job
        # `capability_skills` writes MIST's `mist-skill-*` skills from the event
        # store, and a cutover swaps this graph in for live; a rebuild built
        # without the fold would promote a graph with no skills, and nothing
        # downstream would say so, because the gate leaves fold-owned ids out of
        # live-versus-rebuilt (rebuild_gate.py, `_without_fold_owned_ids`).
        #
        # The executor is the STAGING graph's, a dependency of its own because
        # `CapabilitySkillFold.run` takes the graph per call: the live job and
        # this regenerator share one fold class and pass their own graph.
        self._skill_fold = staging_skill_fold
        self._staging_executor = staging_executor

    def _assert_cache_coverage(self, turns: list[dict], epoch: dict) -> None:
        namespace = epoch.get("identity_namespace")
        uncached = [
            t["event_id"]
            for t in turns
            if self._cache.get(
                t["event_id"],
                epoch["extraction_version"],
                epoch["model_hash"],
                identity_namespace=namespace,
            )
            is None
        ]
        if uncached:
            raise ColdCacheError(
                f"{len(uncached)} of {len(turns)} turns are uncached for epoch "
                f"{epoch['epoch_id']} (ontology={epoch['ontology_version']}, "
                f"extraction={epoch['extraction_version']}, "
                f"identity_namespace={namespace or '3-part'}). R1.2 is cache-driven; "
                f"warm the cache before rebuilding. First uncached: {uncached[:3]}"
            )

    async def rebuild(
        self,
        *,
        staging_uri: str,
        live_uri: str,
        epoch: dict,
        min_seed_nodes: int,
        job_id: str | None = None,
        resume_from: str | None = None,
        origins: tuple[str, ...] = CANONICAL_ORIGINS,
    ) -> RebuildReport:
        """Replay the log into staging from the cache. Never writes to live.

        Args:
            staging_uri: Bolt URI for the staging Neo4j (must not equal live_uri).
            live_uri: Bolt URI for the live Neo4j (guard only; never written to).
            epoch: Epoch dict with ontology_version, extraction_version, model_hash,
                epoch_id, activated_at, and optionally identity_namespace: the
                cache namespace the epoch's binding names. None or absent is the
                3-part namespace, so a dict built from a bare ledger row reads
                the rows every epoch read before bindings existed; a bound keyed
                epoch's rows are only under its key.
            min_seed_nodes: Floor the seed-apply must clear before the replay loop
                runs. REQUIRED and undefaulted, for the reason MIS-137 gave about
                `--expect-turns`: a defaulted floor is a number nobody chose that
                the run then reports as passed. A caller that has not decided what
                a healthy seed looks like cannot start a rebuild.
            job_id: Optional caller-provided job identifier. For fresh runs this is
                optional (a unique id is generated). For resume runs this is REQUIRED
                (it must match the row created during the initial run).
            resume_from: Event ID to resume after (cursor-based); None for a full run.
                A resume re-applies the seed, above the replay loop, to a staging
                graph that already holds the first run's replayed writes, and the
                seed guard (MIS-177 D1) refuses that graph before any seed write:
                `grep -n '_assert_seed_target_holds_only_seed('
                backend/knowledge/seed/applier.py`. The refusal is kept by
                decision; there is no wipe-then-resume path. Pinned by
                tests/unit/knowledge/regeneration/test_rebuild_resume_seed_guard.py.
            origins: Session provenance values to replay. Defaults to
                `CANONICAL_ORIGINS` (`('real',)`) -- a rebuild of the canonical
                graph must not absorb probe or eval traffic. Pass explicitly to
                replay fixture traffic (`('test',)` for the golden log).

        Returns:
            RebuildReport with job_id, turns_processed, turns_failed, staging_uri,
            and epoch_id.

        Raises:
            ColdCacheError: If any turn in the epoch is not in the extraction cache.
            RebuildError: If resume_from is set but job_id is None, or if resume_from
                is set while `journal` is non-durable (no checkpoint rows were ever
                persisted, so there is no cursor to resume against).
            SeedTargetNotSeedOnlyError: Via the seeder's `apply_seed_documents`,
                when staging already holds data the seed guard counts -- on a
                resume, the first run's replayed writes.
            MistError: Whatever the capability skill fold raised (a
                `CurationError` when staging has no `mist-identity`), after the
                job is finalized as failed with it.
        """
        assert_rebuild_target_not_live(staging_uri, live_uri)

        # Fail-fast resume guard: job_id is required when resuming. Checked here
        # so callers get an immediate error before any event-store reads occur.
        if resume_from is not None and job_id is None:
            raise RebuildError(
                "job_id is required when resuming a rebuild (resume_from is set). "
                "Pass the original job_id returned by the initial rebuild call."
            )

        # A resume reads a cursor the journal was supposed to have persisted. A
        # non-durable journal never wrote one, so the resume would silently replay
        # from `resume_from` against a job row that does not exist and report
        # success. Refuse instead of half-honouring it.
        if resume_from is not None and not self._journal.durable:
            raise RebuildError(
                f"Cannot resume with a non-durable journal ({type(self._journal).__name__}): "
                "no checkpoint rows were ever written, so there is no cursor to resume "
                "against. Resume requires a durable journal (EventStoreRebuildJournal)."
            )

        # The scoping ontology_version comes from the epoch ROW, not from
        # `backend.knowledge.version_stamps.ONTOLOGY_VERSION`. This is not a
        # style preference. The cache keys below are derived from
        # `epoch["ontology_version"]`, so selecting turns under any other
        # authority would ask the cache for a triple the selection was not
        # made under -- exactly the two-authorities drift that caused the
        # 2026-08-02 incident. One epoch row, one triple, one selection.
        #
        # Until this call, `rebuild()` selected EVERY turn ever logged and then
        # demanded the current epoch's cache cover all of them. Any turn from a
        # superseded ontology epoch was a guaranteed miss -> ColdCacheError ->
        # abort before a single node was written. It passed only because the
        # live log is empty. The `epoch` in `graph = f(seed, log, epoch)` had
        # no scoping role at all.
        turns = self._events.get_all_turns_for_reextraction(
            ontology_version=epoch["ontology_version"],
            after_event_id=resume_from,
            origins=origins,
        )
        # Scoping can now select nothing from a non-empty log, which the cache
        # coverage gate would pass vacuously and every downstream assertion
        # would read as "the log was empty". Make that state auditable rather
        # than silent -- a rebuild that replays none of a populated log is
        # almost always a misconfigured epoch or origin, not a real no-op.
        total_logged = self._events.get_turn_count()
        logger.info(
            "Rebuild scope: %d of %d logged turns selected (epoch=%s, ontology=%s, origins=%s)",
            len(turns),
            total_logged,
            epoch["epoch_id"],
            epoch["ontology_version"],
            ",".join(origins),
        )
        if total_logged and not turns:
            # Refusal, not a warning. MIS-138.
            #
            # This was a `logger.warning` and the run continued: the replay no-ops,
            # `_assert_cache_coverage([])` passes vacuously over an empty selection,
            # and every downstream assertion reads the result as "the log was
            # empty". The rebuild reports success having produced nothing.
            #
            # The trigger is not an exotic misconfiguration. `ontology_version` is a
            # DOMAIN FILTER here, and turns are stamped with the version current when
            # they were written -- so the first ontology bump after any turns exist
            # makes this selection empty for every historical turn, permanently.
            # MIST has bumped 1.0.0 -> 1.1.0 -> 1.3.0 -> 1.4.0. A rebuild spanning a
            # bump is therefore the expected case, not the edge case, and warning
            # about it while proceeding is how it would reach a gate.
            #
            # Scoped to a POPULATED log deliberately: selecting nothing from an empty
            # log is correct, and refusing there would reject the one state this
            # cannot diagnose. An empty-log rebuild is the non-vacuity floors' job.
            raise RebuildScopeError(
                f"Rebuild selected 0 of {total_logged} logged turns: no turn matches "
                f"ontology_version={epoch['ontology_version']!r} AND origin in "
                f"({','.join(origins)}). Refusing rather than replaying nothing -- a "
                "no-op replay passes cache coverage vacuously and is indistinguishable "
                "downstream from an empty log. If the log spans an ontology bump, the "
                "historical turns carry the OLD version and this epoch cannot select "
                "them; if the corpus is probe or eval traffic, pass its origin "
                "explicitly."
            )

        self._assert_cache_coverage(turns, epoch)

        if resume_from is None:
            # Fresh run: generate a unique job_id so repeated rebuilds of the same
            # epoch do not collide on the primary key.
            if job_id is None:
                job_id = f"rebuild-{epoch['epoch_id']}-{uuid.uuid4().hex[:8]}"
            started_at = turns[0]["timestamp"] if turns else epoch["activated_at"]
            self._journal.create(
                job_id=job_id,
                target_ontology_version=epoch["ontology_version"],
                source_ontology_version=None,
                total_events=len(turns),
                started_at=started_at,
            )
        # Resume path: job_id was validated above (non-None), so the row
        # already exists in the event store from the initial run.

        processed = 0
        turns_failed = 0
        collected_errors: list[str] = []
        last_ts: str = epoch["activated_at"]

        # SEED-APPLY, ABOVE THIS LOOP -- not after it. MIS-130/MIS-138.
        #
        # ORDER IS LOAD-BEARING and the two writers do not commute:
        #
        #   seed      `ON MATCH SET n += $properties`      (seed/applier.py `_MERGE_NODE`)
        #               -- unconditional clobber of every authored property
        #   extraction `display_name = CASE WHEN size(existing) < size(new) ...`
        #               (curation/graph_writer.py `_upsert_entity`) -- longest-wins
        #
        # Live applies seed FIRST (`mist_admin seed` then `mist_admin hydrate`, per
        # docker-compose.dev-hydration.yml), so replayed facts reconcile ONTO seeded
        # nodes. Seeding AFTER this loop would let `n += $properties` overwrite values
        # the replay resolved by the longest-wins rule, producing a different graph
        # from identical inputs. `display_name` and `description` are in no exclusion
        # frozenset, so the gate sees it -- as a RED it will read as non-determinism.
        #
        # The post-loop position is the trap: it is the natural place to add "one
        # more" step, and it is the wrong side of the loop for this one. The retired
        # copy-forward sat there, so "put the replacement where the old thing was" is
        # precisely the wrong instinct here. The one step that does sit there, the
        # capability skill fold, says at its call why it may.
        #
        # `now_iso` is the EPOCH's activated_at, never the wall clock: the applier
        # takes it explicitly so application is byte-reproducible, and two rebuilds of
        # one epoch must stamp identical created_at/updated_at or
        # `assert_rebuild_twice_identical` fails on wall-clock noise rather than on
        # content -- a RED that says nothing about determinism while looking exactly
        # like one that does.
        seed_result = self._seeder.apply(now_iso=epoch["activated_at"])

        # Both floors run BEFORE the first turn is replayed, because a gate that fires
        # only once the expensive work is done is a report, not a gate. They are two
        # assertions rather than one because neither subsumes the other: a partial
        # apply has nodes AND embeddings, a failed backfill has nodes and NO
        # embeddings, and only the pair tells both apart from a correct run. The
        # embedding one matters disproportionately here because `canonical_serialize`
        # EXCLUDES `embedding`, so an unembedded rebuild is byte-identical to an
        # embedded one and every downstream gate certifies it.
        assert_seed_applied(nodes_written=seed_result.nodes_written, minimum=min_seed_nodes)
        assert_seed_embeddings_present(seed_result.embedding_gate)

        for turn in turns:
            cached = self._cache.get(
                turn["event_id"],
                epoch["extraction_version"],
                epoch["model_hash"],
                identity_namespace=epoch.get("identity_namespace"),
            )
            # coverage was asserted above, so cached is never None here
            if cached["outcome"] == OUTCOME_SKIPPED:
                # A recorded decision, not a gap. The live pipeline looked at
                # this turn and declined; replaying it as a no-op is what makes
                # `live == rebuilt` reachable at all. Re-deciding here would need
                # the wall clock (rate limit) and a model (significance).
                processed += 1
                last_ts = turn["timestamp"]
                self._journal.checkpoint(job_id, turn["event_id"], processed, last_ts)
                continue

            extraction = ExtractionResult(
                entities=cached["entities"],
                relationships=cached["relationships"],
                # The cache holds RAW Stage-2 output (spec D2) -- no source_utterance,
                # since Stage 3's hedge/third-party confidence adjustment is one of the
                # things replay re-derives, not something the cache is trusted for.
                # `turn["user_utterance"]` is byte-identical to what fed the live
                # extraction: `conversation_handler._record_turn_event` writes
                # `user_utterance=user_message` to the event store, and the SAME
                # `user_message` is what `_extract_knowledge_async` passes as
                # `utterance=` on to `pre_process`, whose `original_text=utterance`
                # assignment is unconditional (`preprocessor.py`, no branch rewrites it
                # first). Omitting this left the adjustment permanently inert on
                # replay: `extraction.source_utterance` defaulted to `""`, so
                # `ConfidenceScorer.adjust_confidence`'s hedge-pattern search never
                # matched anything, and a rebuild would silently disagree with the live
                # graph on every hedged or third-party-attributed relationship.
                source_utterance=turn["user_utterance"],
            )
            # Stages 3-6, re-run rather than cached (spec D2). Pure code, no
            # model -- pinned by tests/unit/knowledge/extraction/test_stage_purity.py.
            reference_date = datetime.fromisoformat(turn["timestamp"])
            extraction = self._confidence_scorer.adjust_confidence(extraction)
            extraction = self._temporal_resolver.resolve(extraction, reference_date)
            extraction = await self._normalizer.normalize(extraction)
            vr = self._validator.validate(extraction)

            result: CurationResult = await self._curation.curate_and_store(
                vr,
                event_id=turn["event_id"],
                session_id=turn["session_id"],
                recorded_at=turn["timestamp"],
            )
            if result.stage_errors:
                turns_failed += 1
                collected_errors.extend(result.stage_errors)
            processed += 1
            last_ts = turn["timestamp"]
            self._journal.checkpoint(job_id, turn["event_id"], processed, last_ts)

        # ONLY THE CAPABILITY SKILL FOLD GOES HERE. The self-model copy-forward that
        # used to occupy this position is retired (MIS-130 step A), and the seed-apply
        # that replaced it does not belong on this side of the loop: it must run
        # BEFORE the replay, because seed's `ON MATCH SET n += $properties`
        # (seed/applier.py `_MERGE_NODE`) and extraction's longest-wins
        # `display_name` CASE (graph_writer.py `_upsert_entity`) do not commute. The
        # ordering rationale in full sits above the replay loop, deliberately at the
        # position the step must take rather than at the position the retired one
        # had. A post-loop step is the natural place to add "one more thing", and
        # for anything that writes what the seed or extraction writes it is the
        # wrong side of the loop.
        #
        # The fold may sit here because it writes nothing the seed or the replay
        # writes, so it commutes with both; each reason with the command that shows
        # it:
        #   - the rebuild runs no Stage 9, which writes `:__SelfModel__` nodes on
        #     the live path only (its docstring:
        #     `grep -n 'def resolve_internal_derivation' backend/factories.py`), and
        #     this module imports nothing from the extraction package but the result
        #     type (`grep -n '^from backend.knowledge.extraction\.'
        #     backend/knowledge/regeneration/log_regenerator.py`);
        #   - the replay applies only extraction's cached entities and relationships,
        #     through `curate_and_store`, which merges `:__Entity__` nodes
        #     (`grep -n 'cached\["' backend/knowledge/regeneration/log_regenerator.py`,
        #     `grep -n 'MERGE (e:__Entity__' backend/knowledge/curation/graph_writer.py`);
        #   - the fold writes only `mist-skill-*` ids in `:__SelfModel__`, and their
        #     `HAS_CAPABILITY` edges from `mist-identity`, and deletes only such ids
        #     (`grep -nE 'SELF_MODEL_LABEL\}|STARTS WITH|MIST_SKILL_ID_PREFIX \+'
        #     backend/knowledge/curation/capability_skills.py`);
        #   - the seed holds no `mist-skill-*` id, pinned by
        #     tests/unit/knowledge/regeneration/test_rebuild_skill_fold.py
        #     (`TestTheSeedHoldsNoFoldOwnedId`).
        # It reads `mist-identity`, which the seed writes, so it must follow the
        # seed; after the loop it also follows every replayed turn.
        #
        # It runs on a resumed job too: the fold is a total recompute over the whole
        # log, not over the turns this run replayed. And it runs before `finalize`,
        # so a failed fold is recorded as a failed job rather than a completed one.
        try:
            await self._skill_fold.run(self._staging_executor)
        except MistError as exc:
            collected_errors.append(f"capability skill fold: {exc}")
            self._journal.finalize(
                job_id=job_id,
                status="failed",
                failed=turns_failed,
                errors=json.dumps(collected_errors),
                updated_at=last_ts,
            )
            raise

        final_status = "failed" if turns_failed else "completed"
        self._journal.finalize(
            job_id=job_id,
            status=final_status,
            failed=turns_failed,
            errors=json.dumps(collected_errors) if collected_errors else None,
            updated_at=last_ts,
        )

        return RebuildReport(
            job_id=job_id,
            turns_processed=processed,
            turns_failed=turns_failed,
            staging_uri=staging_uri,
            epoch_id=epoch["epoch_id"],
            ontology_version=epoch["ontology_version"],
            origins=tuple(origins),
            total_logged=total_logged,
            seed_nodes_written=seed_result.nodes_written,
        )
