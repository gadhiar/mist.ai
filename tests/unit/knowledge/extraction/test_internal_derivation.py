"""Tests for InternalKnowledgeDeriver."""

import json

import pytest

from backend.knowledge.extraction.internal_derivation import InternalKnowledgeDeriver
from backend.knowledge.extraction.signal_detector import SignalDetectionResult
from tests.mocks.neo4j import FakeGraphExecutor, FakeNeo4jConnection
from tests.mocks.ollama import FakeLLM


class TestDeriveWithSignals:
    @pytest.mark.asyncio
    async def test_creates_trait_from_feedback(self):
        llm = FakeLLM(
            default_response=json.dumps(
                {
                    "operations": [
                        {
                            "op": "CREATE_TRAIT",
                            "id": "trait-concise-communication",
                            "display_name": "Concise Communication",
                            "trait_category": "communication",
                            "description": "User prefers concise responses",
                            "evidence": "Stop summarizing everything",
                            "confidence": 0.85,
                        }
                    ]
                }
            )
        )
        conn = FakeNeo4jConnection()
        executor = FakeGraphExecutor(connection=conn)

        deriver = InternalKnowledgeDeriver(llm=llm, executor=executor)

        signals = SignalDetectionResult(
            has_signals=True,
            signal_types=frozenset({"feedback"}),
            matched_patterns=("feedback:stop summarizing",),
        )

        result = await deriver.derive(
            utterance="Stop summarizing everything, just give me the answer",
            assistant_response="I understand, I'll be more concise.",
            signals=signals,
            session_id="sess-001",
            event_id="evt-001",
        )

        assert len(result.operations) == 1
        assert result.operations[0]["op"] == "CREATE_TRAIT"
        assert result.operations[0]["id"] == "trait-concise-communication"
        assert result.llm_called
        # Verify graph write happened (MistIdentity link)
        assert len(conn.writes) >= 1


class TestDeriveNoSignals:
    @pytest.mark.asyncio
    async def test_skips_llm_call_without_signals(self):
        llm = FakeLLM()
        executor = FakeGraphExecutor()

        deriver = InternalKnowledgeDeriver(llm=llm, executor=executor)

        signals = SignalDetectionResult(has_signals=False)

        result = await deriver.derive(
            utterance="What's the weather?",
            assistant_response="I don't have weather data.",
            signals=signals,
            session_id="sess-001",
            event_id="evt-001",
        )

        assert len(result.operations) == 0
        assert not result.llm_called
        llm.assert_not_called()


class TestDeriveEmptyResponse:
    @pytest.mark.asyncio
    async def test_handles_empty_operations(self):
        llm = FakeLLM(default_response='{"operations": []}')
        executor = FakeGraphExecutor()

        deriver = InternalKnowledgeDeriver(llm=llm, executor=executor)

        signals = SignalDetectionResult(
            has_signals=True,
            signal_types=frozenset({"feedback"}),
        )

        result = await deriver.derive(
            utterance="good job",
            assistant_response="Thanks!",
            signals=signals,
            session_id="sess-001",
            event_id="evt-001",
        )

        assert len(result.operations) == 0
        assert result.llm_called


class TestDeriveLLMFailure:
    @pytest.mark.asyncio
    async def test_handles_invalid_json(self):
        llm = FakeLLM(default_response="not json at all")
        executor = FakeGraphExecutor()
        deriver = InternalKnowledgeDeriver(llm=llm, executor=executor)

        signals = SignalDetectionResult(
            has_signals=True,
            signal_types=frozenset({"feedback"}),
        )

        result = await deriver.derive(
            utterance="you're great at this",
            assistant_response="Thanks!",
            signals=signals,
            session_id="sess-001",
            event_id="evt-001",
        )

        # Graceful degradation -- no operations, no crash
        assert len(result.operations) == 0
        assert result.llm_called


class TestUpdateOperation:
    @pytest.mark.asyncio
    async def test_update_forwards_fields(self):
        llm = FakeLLM(
            default_response=json.dumps(
                {
                    "operations": [
                        {
                            "op": "UPDATE",
                            "entity_id": "trait-concise-communication",
                            "fields": {"confidence": 0.95, "description": "Updated desc"},
                        }
                    ]
                }
            )
        )
        conn = FakeNeo4jConnection()
        executor = FakeGraphExecutor(connection=conn)
        deriver = InternalKnowledgeDeriver(llm=llm, executor=executor)

        signals = SignalDetectionResult(has_signals=True, signal_types=frozenset({"feedback"}))

        result = await deriver.derive(
            utterance="yes exactly like that, keep it concise",
            assistant_response="Got it.",
            signals=signals,
            session_id="sess-001",
            event_id="evt-001",
        )

        assert len(result.operations) == 1
        assert result.operations[0]["op"] == "UPDATE"
        # entity_id is passed as a parameter, not in the query string
        conn.assert_write_executed("__SelfModel__")
        _, params = conn.writes[0]
        assert params["entity_id"] == "trait-concise-communication"


class TestSelfModelPartition:
    @pytest.mark.asyncio
    async def test_create_trait_writes_selfmodel_partition_and_typed_label(self):
        llm = FakeLLM(
            default_response=json.dumps(
                {
                    "operations": [
                        {
                            "op": "CREATE_TRAIT",
                            "id": "trait-concise",
                            "display_name": "Concise",
                            "description": "Prefers concise responses",
                            "confidence": 0.85,
                        }
                    ]
                }
            )
        )
        conn = FakeNeo4jConnection()
        executor = FakeGraphExecutor(connection=conn)
        deriver = InternalKnowledgeDeriver(llm=llm, executor=executor)
        signals = SignalDetectionResult(
            has_signals=True,
            signal_types=frozenset({"feedback"}),
            matched_patterns=("feedback:concise",),
        )

        await deriver.derive(
            utterance="be concise",
            assistant_response="ok",
            signals=signals,
            session_id="s1",
            event_id="e1",
        )

        create_writes = [q for q, _ in conn.writes if "MERGE (e:" in q]
        assert create_writes, "Expected a node-creating write"
        q = create_writes[0]
        assert "__SelfModel__" in q, f"Self-model node must use :__SelfModel__, got: {q}"
        assert "__Entity__" not in q, f"Self-model node must NOT carry :__Entity__, got: {q}"
        assert "MistTrait" in q, f"Self-model node must carry its typed label, got: {q}"


class TestDeprecateOperation:
    @pytest.mark.asyncio
    async def test_deprecate_sets_status(self):
        llm = FakeLLM(
            default_response=json.dumps(
                {
                    "operations": [
                        {
                            "op": "DEPRECATE",
                            "entity_id": "preference-formal-tone",
                            "reason": "User now prefers casual communication",
                        }
                    ]
                }
            )
        )
        conn = FakeNeo4jConnection()
        executor = FakeGraphExecutor(connection=conn)
        deriver = InternalKnowledgeDeriver(llm=llm, executor=executor)

        signals = SignalDetectionResult(has_signals=True, signal_types=frozenset({"preference"}))

        result = await deriver.derive(
            utterance="actually, you can be more casual with me",
            assistant_response="Sure thing!",
            signals=signals,
            session_id="sess-001",
            event_id="evt-001",
        )

        assert len(result.operations) == 1
        assert result.operations[0]["op"] == "DEPRECATE"
        conn.assert_write_executed("deprecated")


class TestStage9KeepsOffCapabilitySkills:
    """The capability skill fold owns `mist-skill-*` nodes; Stage 9 neither sees nor writes them."""

    @pytest.mark.asyncio
    async def test_derive_refuses_every_operation_on_a_skill_id(self, caplog):
        llm = FakeLLM(
            default_response=json.dumps(
                {
                    "operations": [
                        {
                            "op": "CREATE_CAPABILITY",
                            "id": "mist-skill-alarms",
                            "display_name": "Alarms",
                            "capability_type": "interaction_pattern",
                        },
                        {
                            "op": "UPDATE",
                            "entity_id": "mist-skill-clock",
                            "fields": {"proficiency": 1.0},
                        },
                        {"op": "DEPRECATE", "entity_id": "mist-skill-lights", "reason": "x"},
                        {
                            "op": "CREATE_TRAIT",
                            "id": "trait-concise",
                            "display_name": "Concise",
                        },
                    ]
                }
            )
        )
        conn = FakeNeo4jConnection()
        deriver = InternalKnowledgeDeriver(llm=llm, executor=FakeGraphExecutor(connection=conn))
        signals = SignalDetectionResult(has_signals=True, signal_types=frozenset({"feedback"}))

        with caplog.at_level("WARNING"):
            result = await deriver.derive(
                utterance="you are good with alarms, be concise",
                assistant_response="Thanks.",
                signals=signals,
                session_id="s1",
                event_id="e1",
            )

        assert [op["op"] for op in result.operations] == ["CREATE_TRAIT"]
        assert len(conn.writes) == 1
        _, params = conn.writes[0]
        assert params["entity_id"] == "trait-concise"
        refused = [r for r in caplog.records if "capability skill id" in r.getMessage()]
        assert len(refused) == 3

    @pytest.mark.asyncio
    async def test_the_context_stage_9_sees_leaves_out_skill_ids(self):
        conn = FakeNeo4jConnection(
            query_results=[
                {
                    "id": "trait-concise",
                    "type": "MistTrait",
                    "name": "Concise",
                    "rel_type": "HAS_TRAIT",
                },
                {
                    "id": "mist-skill-alarms",
                    "type": "MistCapability",
                    "name": "Alarms",
                    "rel_type": "HAS_CAPABILITY",
                },
            ]
        )
        deriver = InternalKnowledgeDeriver(llm=FakeLLM(), executor=FakeGraphExecutor(conn))

        rendered = await deriver.fetch_existing_internal_entities()

        query, params = conn.queries[-1]
        assert "NOT e.id STARTS WITH $skill_prefix" in query
        assert params == {"skill_prefix": "mist-skill-"}
        assert "trait-concise" in rendered
        assert "mist-skill" not in rendered
