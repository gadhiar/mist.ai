"""Reachability tests for the curation scheduler's live collaborators.

These assert on the CONSTRUCTED OBJECT GRAPH, never on call arguments. That
distinction is the whole point of the file. A test of the form "assert the
factory was called with tracker=X" would have passed against the defective
2026-08-03 wiring the moment someone passed ANY tracker, because the defect
was not a missing argument -- it was the WRONG INSTANCE:
`build_conversation_handler` created one `ToolUsageTracker` and handed it to
`ConversationHandler`; `build_curation_scheduler` created a second and handed
it to `SkillDerivationJob`. Both objects existed, both were correctly typed,
`.record()` went to one and `detect_patterns()` read the other, and the
feature produced nothing for the life of every process.

The only assertion that separates those two worlds is identity -- `is`, not
`==`, and reached by walking from the scheduler down to the job rather than
by inspecting what a mock received.

`tests/unit/test_composition_root_completeness.py` covers the complementary
static property (the composition root MENTIONS every optional dependency).
Neither file subsumes the other: the guard cannot see runtime values, and
these tests cannot see a call site that was never written.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from backend import factories, server
from backend.chat.conversation_handler import ConversationHandler
from backend.knowledge.extraction.tool_usage_tracker import ToolCallRecord, ToolUsageTracker
from backend.knowledge.retrieval.knowledge_retriever import KnowledgeRetriever
from backend.knowledge.storage.graph_store import GraphStore
from tests.mocks.config import build_test_config
from tests.mocks.embeddings import FakeEmbeddingGenerator
from tests.mocks.neo4j import FakeGraphExecutor, FakeNeo4jConnection
from tests.mocks.ollama import FakeLLM
from tests.unit.conftest import make_test_conventions_loader

FACTORIES = "backend.factories"


class FakeExtractionPipeline:
    """Test double standing in for the real extraction pipeline."""

    async def extract_from_utterance(self, **kwargs):
        from backend.knowledge.extraction.validator import ValidationResult

        return ValidationResult(valid=True, entities=[], relationships=[])


def _make_handler(*, event_store_enabled: bool = True) -> ConversationHandler:
    """Build a real ConversationHandler over fakes, with a real tracker.

    A real handler rather than a stand-in: the whole question these tests
    answer is which attribute of the PRODUCTION class the composition root
    reads, so substituting an object whose attribute names this file chose
    would beg it.
    """
    config = build_test_config(
        event_store_enabled=event_store_enabled,
        event_store_db_path=":memory:",
    )
    graph_store = GraphStore(FakeNeo4jConnection(), FakeEmbeddingGenerator())
    return ConversationHandler(
        config=config,
        graph_store=graph_store,
        extraction_pipeline=FakeExtractionPipeline(),
        retriever=KnowledgeRetriever(config=config, graph_store=graph_store),
        llm_provider=FakeLLM(),
        conventions_loader=make_test_conventions_loader(),
        tool_usage_tracker=ToolUsageTracker(config.skill_derivation),
    )


_HANDLERS_PROVIDER = object()


def _runtime_for(
    handler: ConversationHandler | None, provider: object = _HANDLERS_PROVIDER
) -> SimpleNamespace:
    """The runtime's two fields curation reads: the handler, and the base provider.

    `llm_provider` is the base provider `lifespan` builds and `build_mist_runtime`
    injects into `build_conversation_handler`, the one `/health` probes. It
    defaults to the handler's own `_provider`, which is that same object when no
    conversation role is set.
    """
    if provider is _HANDLERS_PROVIDER:
        provider = handler._provider if handler is not None else None
    return SimpleNamespace(llm_provider=provider, conversation_handler=handler)


def _job(scheduler, name: str):
    """Return the job instance registered under `name`, or fail loudly."""
    for job_config, job in scheduler._jobs:
        if job_config.name == name:
            return job
    registered = [c.name for c, _ in scheduler._jobs]
    raise AssertionError(f"No job named {name!r} on the scheduler. Registered: {registered}")


def _build_scheduler(config, **dependencies):
    """Build a real CurationScheduler with the graph layer faked out.

    Only `build_graph_store` / `build_graph_executor` are patched -- both
    open a live Neo4j connection. Everything downstream of them (the jobs,
    the deriver, the tracker wiring) is the real production construction,
    which is precisely what is under test.
    """
    connection = FakeNeo4jConnection()
    graph_store = GraphStore(connection, FakeEmbeddingGenerator())
    executor = FakeGraphExecutor(connection)

    with (
        patch(f"{FACTORIES}.build_graph_store", return_value=graph_store),
        patch(f"{FACTORIES}.build_graph_executor", return_value=executor),
    ):
        scheduler = factories.build_curation_scheduler(config, **dependencies)
    return scheduler, connection


def _tool_call(index: int) -> ToolCallRecord:
    """A tool call that clusters with its siblings under one context."""
    return ToolCallRecord(
        tool_name="graph_search",
        tool_type="search",
        context="searching the knowledge graph for entities",
        success=True,
        timestamp=datetime.now(UTC),
        session_id="session-wiring-001",
        event_id=f"event-wiring-{index:03d}",
    )


class TestResolveCurationDependencies:
    def test_returns_the_handlers_own_objects(self):
        """The resolver must hand back the live handler's collaborators, not
        equivalents of them.
        """
        handler = _make_handler()
        runtime = _runtime_for(handler)

        deps = server._resolve_curation_dependencies(runtime)

        assert deps.handler_found is True
        assert deps.tracker is handler._tool_usage_tracker
        assert deps.event_store is handler.event_store
        assert deps.llm_provider is runtime.llm_provider

    @pytest.mark.parametrize(
        "runtime",
        [
            pytest.param(None, id="no-runtime"),
            pytest.param(_runtime_for(None, object()), id="no-conversation-handler"),
            pytest.param(SimpleNamespace(llm_provider=object()), id="no-handler-attribute"),
        ],
    )
    def test_reports_handler_not_found_on_every_broken_link(self, runtime):
        """The handler is optional in production (knowledge integration off,
        or its build failed and turns go to `DirectResponder`). Its absence
        must surface as `handler_found=False` -- the signal lifespan logs a
        warning on -- rather than as an AttributeError that the surrounding
        `except Exception` would swallow into "scheduler failed to start".
        """
        deps = server._resolve_curation_dependencies(runtime)

        assert deps.handler_found is False
        assert deps.event_store is None
        assert deps.tracker is None
        assert deps.llm_provider is None

    def test_distinguishes_a_disabled_event_store_from_a_missing_handler(self):
        """`config.event_store.enabled = False` leaves `handler.event_store`
        None legitimately. That must NOT read as broken wiring: the tracker
        and provider still arrive, and `handler_found` stays True so lifespan
        logs "disabled by configuration" rather than "inert".
        """
        handler = _make_handler(event_store_enabled=False)
        assert handler.event_store is None, "precondition: config disabled the store"
        runtime = _runtime_for(handler)

        deps = server._resolve_curation_dependencies(runtime)

        assert deps.handler_found is True
        assert deps.event_store is None
        assert deps.tracker is handler._tool_usage_tracker
        assert deps.llm_provider is runtime.llm_provider


class TestSchedulerObjectGraph:
    def test_skill_job_holds_the_same_tracker_object_the_handler_records_into(self):
        """The 2026-08-03 defect in one assertion. `==` would not catch it:
        two empty ToolUsageTrackers built from the same config are
        indistinguishable by value.
        """
        handler = _make_handler()
        deps = server._resolve_curation_dependencies(_runtime_for(handler))

        scheduler, _ = _build_scheduler(
            handler.config,
            event_store=deps.event_store,
            tracker=deps.tracker,
            llm_provider=deps.llm_provider,
        )

        assert _job(scheduler, "skill_derivation")._tracker is handler._tool_usage_tracker

    def test_reflection_job_holds_the_handlers_event_store_when_enabled(self):
        """With the store enabled, SelfReflectionJob must receive a non-None
        store -- and specifically the handler's, since that is the only one
        live traffic appends turns to.
        """
        handler = _make_handler(event_store_enabled=True)
        assert handler.event_store is not None, "precondition: config enabled the store"
        deps = server._resolve_curation_dependencies(_runtime_for(handler))

        scheduler, _ = _build_scheduler(
            handler.config,
            event_store=deps.event_store,
            tracker=deps.tracker,
            llm_provider=deps.llm_provider,
        )

        reflection_job = _job(scheduler, "self_reflection")
        assert reflection_job._event_store is not None
        assert reflection_job._event_store is handler.event_store

    def test_internal_deriver_uses_the_runtimes_base_provider(self):
        """Supplying the provider is what keeps the deriver's LLM calls on
        the same (possibly instrumented) base provider the extraction
        pipeline uses and `/health` probes, instead of a second one the
        factory builds with no debug logger.
        """
        handler = _make_handler()
        runtime = _runtime_for(handler)
        deps = server._resolve_curation_dependencies(runtime)

        scheduler, _ = _build_scheduler(
            handler.config,
            event_store=deps.event_store,
            tracker=deps.tracker,
            llm_provider=deps.llm_provider,
        )

        assert _job(scheduler, "self_reflection")._deriver._llm is runtime.llm_provider

    def test_curation_keeps_the_base_provider_when_the_conversation_role_is_set(self, monkeypatch):
        """Design review finding 1: with the conversation role set the handler
        holds the role's provider, and curation must not follow it. It takes
        the base the runtime build injected, which the pipeline also holds.
        """
        from backend.knowledge.config import ContextBudgetConfig, LLMConfig
        from tests.unit.knowledge.conftest import FakeVectorStore

        monkeypatch.setenv("LLM_BACKEND", "llamacpp")
        monkeypatch.setenv("MIST_LLM_CONVERSATION_URL", "http://conversation-llm:8081")
        monkeypatch.delenv("MIST_LLM_CONVERSATION_MODEL", raising=False)
        monkeypatch.delenv("MIST_HYDRATION_ISOLATION", raising=False)
        config = build_test_config()
        config.llm = LLMConfig.from_env()
        config.context_budget = ContextBudgetConfig(context_window=8192, enabled=False)
        base = FakeLLM()

        handler = factories.build_conversation_handler(
            config=config,
            llm_provider=base,
            graph_store=GraphStore(FakeNeo4jConnection(), FakeEmbeddingGenerator()),
            vector_store=FakeVectorStore(),
        )
        assert handler._provider is not base, "precondition: the handler holds the role's"
        pipeline_provider = handler._extraction_pipeline._extractor._llm

        deps = server._resolve_curation_dependencies(_runtime_for(handler, base))
        scheduler, _ = _build_scheduler(
            config,
            event_store=deps.event_store,
            tracker=deps.tracker,
            llm_provider=deps.llm_provider,
        )

        assert deps.llm_provider is pipeline_provider
        assert deps.llm_provider is not handler._provider
        assert _job(scheduler, "self_reflection")._deriver._llm is pipeline_provider


class TestLlmJobDeferral:
    """Gaming mode defers the one job that calls the LLM, and only that one."""

    def test_only_self_reflection_requires_the_llm(self):
        handler = _make_handler()
        scheduler, _ = _build_scheduler(handler.config)

        requiring = sorted(c.name for c, _ in scheduler._jobs if c.requires_llm)

        assert requiring == ["self_reflection"]

    def test_defer_llm_jobs_reaches_the_scheduler(self):
        handler = _make_handler()

        def is_yielded() -> bool:
            return True

        scheduler, _ = _build_scheduler(handler.config, defer_llm_jobs=is_yielded)

        assert scheduler._defer_llm_jobs is is_yielded

    def test_defer_llm_jobs_defaults_to_none(self):
        handler = _make_handler()

        scheduler, _ = _build_scheduler(handler.config)

        assert scheduler._defer_llm_jobs is None


def _job_config(scheduler, name: str):
    """Return the `JobConfig` registered under `name`, or None."""
    for job_config, _ in scheduler._jobs:
        if job_config.name == name:
            return job_config
    return None


class TestCapabilitySkillJobWiring:
    """The capability skill fold runs whenever there is an event store to fold."""

    def test_registered_daily_and_enabled_with_skill_derivation_off(self):
        handler = _make_handler()
        handler.config.skill_derivation.enabled = False
        deps = server._resolve_curation_dependencies(_runtime_for(handler))

        scheduler, _ = _build_scheduler(
            handler.config,
            event_store=deps.event_store,
            tracker=deps.tracker,
            llm_provider=deps.llm_provider,
        )

        job_config = _job_config(scheduler, "capability_skills")
        assert job_config is not None
        assert job_config.interval_seconds == 86400
        assert job_config.enabled is True
        assert job_config.requires_llm is False
        assert _job_config(scheduler, "skill_derivation").enabled is False

    def test_the_fold_reads_the_handlers_event_store_at_the_configured_ontology(self):
        from backend.knowledge.curation.capability_skills import CapabilitySkillJob

        handler = _make_handler()
        deps = server._resolve_curation_dependencies(_runtime_for(handler))
        scheduler, connection = _build_scheduler(handler.config, event_store=deps.event_store)

        job = _job(scheduler, "capability_skills")

        assert isinstance(job, CapabilitySkillJob)
        assert job._fold._event_store is handler.event_store
        assert job._fold._ontology_version == handler.config.ontology_version
        assert job._executor.sync is connection

    def test_not_registered_without_an_event_store(self):
        handler = _make_handler(event_store_enabled=False)

        scheduler, _ = _build_scheduler(handler.config)

        assert _job_config(scheduler, "capability_skills") is None

    @pytest.mark.asyncio
    async def test_the_scheduled_job_folds_the_handlers_recorded_actions(self):
        from backend.event_store.models import ConversationTurnEvent

        handler = _make_handler()
        store = handler.event_store
        store.start_session("session-skills", origin="real")
        for index in range(3):
            store.append_turn(
                ConversationTurnEvent(
                    session_id="session-skills",
                    turn_index=index,
                    timestamp=datetime(2026, 11, 1, 9, index, tzinfo=UTC),
                    user_utterance="set an alarm",
                    system_response="Done.",
                    tool_calls=[
                        {
                            "name": "alarms.set",
                            "args": {},
                            "kind": "capability",
                            "actions": [
                                {
                                    "tool": "alarms.set",
                                    "capability": "alarms",
                                    "status": "ok",
                                    "args": "07:00",
                                }
                            ],
                        }
                    ],
                )
            )
        connection = FakeNeo4jConnection(
            query_responses={"MistIdentity": [{"id": "mist-identity"}]},
            write_results=[{"merged": 1}],
        )
        graph_store = GraphStore(connection, FakeEmbeddingGenerator())
        with (
            patch(f"{FACTORIES}.build_graph_store", return_value=graph_store),
            patch(
                f"{FACTORIES}.build_graph_executor",
                return_value=FakeGraphExecutor(connection),
            ),
        ):
            scheduler = factories.build_curation_scheduler(
                handler.config, event_store=handler.event_store
            )

        skills = await _job(scheduler, "capability_skills").run()

        assert [s.entity_id for s in skills] == ["mist-skill-alarms"]
        connection.assert_write_executed("HAS_CAPABILITY")


class TestSkillDerivationIsReachable:
    @pytest.mark.asyncio
    async def test_tool_calls_recorded_on_the_handler_reach_the_schedulers_job(self):
        """End-to-end within the object graph: record through the handler's
        tracker, then run the scheduler's OWN job and require that it saw
        them. This is the property "the parameter was passed" cannot express.
        """
        handler = _make_handler()
        deps = server._resolve_curation_dependencies(_runtime_for(handler))
        scheduler, connection = _build_scheduler(
            handler.config,
            event_store=deps.event_store,
            tracker=deps.tracker,
            llm_provider=deps.llm_provider,
        )

        # skill_threshold is 3 -- three clustered calls make one pattern.
        for index in range(handler.config.skill_derivation.skill_threshold):
            handler._tool_usage_tracker.record(_tool_call(index))
        result = await _job(scheduler, "skill_derivation").run()

        assert result.patterns_detected == 1
        assert result.skills_created == 1
        connection.assert_write_executed("e.entity_type = 'Skill'")

    @pytest.mark.asyncio
    async def test_defaulted_tracker_reproduces_the_2026_08_03_defect(self):
        """Teeth for the assertions above. Built the way `server.py` built it
        until 2026-08-03 -- config only -- the scheduler's job reads a
        different tracker, and the same three recorded calls produce nothing.
        If this test ever starts failing, the identity assertions above have
        stopped proving anything and the factory defaults changed underneath
        them.
        """
        handler = _make_handler()
        scheduler, connection = _build_scheduler(handler.config)

        for index in range(handler.config.skill_derivation.skill_threshold):
            handler._tool_usage_tracker.record(_tool_call(index))
        skill_job = _job(scheduler, "skill_derivation")
        result = await skill_job.run()

        assert skill_job._tracker is not handler._tool_usage_tracker
        assert result.patterns_detected == 0
        assert result.skills_created == 0
        connection.assert_no_writes()

    @pytest.mark.asyncio
    async def test_defaulted_event_store_makes_reflection_inert(self):
        """The other half of the defect: with no event store the reflection
        job returns zeros on its first line, whatever is in the log.
        """
        handler = _make_handler()
        scheduler, _ = _build_scheduler(handler.config)

        result = await _job(scheduler, "self_reflection").run()

        assert result.events_processed == 0
        assert result.operations_applied == 0
        assert result.duration_ms == 0.0
