"""The answer run: the probes on a noisy eval graph, memory on and off (H7).

Everything runs on fakes: an in-memory graph behind the `GraphConnection` shape, a fake
embedder, a fake vector store and a fake model that records every request. The handler is the
real `build_conversation_handler`'s and the read path the real `build_memory_read_path`'s,
called through spies, so the tests see what the runner passes and the turns really fetch. The
unit tier's isolation fixture stays on, so the refusal runs against the default eval
allowlist.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import AsyncGenerator, Generator
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from backend import factories
from backend.knowledge.eval_isolation import EvalIsolationError
from backend.knowledge.storage.graph_store import _CURRENT_FACTS_CYPHER
from backend.knowledge.storage.partitions import USER_ENTITY_ID
from backend.llm.models import LLMRequest, LLMResponse, ToolCall
from backend.llm.provider import StreamingLLMProvider
from backend.memory.config import MemoryConfig
from backend.memory.index_db import open_reader
from scripts.eval_harness import extraction_retrieval
from scripts.eval_harness import memory_answer_run as run_module
from scripts.eval_harness.memory_answers import (
    MEMORY_TOOLS,
    load_answer_probes,
    load_answer_run,
    load_noise_facts,
)
from scripts.eval_harness.memory_recall import load_facts, load_vault_notes
from tests.fakes.memory_fakes import FakeEmbedder
from tests.mocks.config import build_test_config
from tests.mocks.neo4j import FakeGraphExecutor, FakeNeo4jConnection
from tests.unit.knowledge.conftest import FakeVectorStore

EVAL_TARGET = "bolt://mist-neo4j-eval:7687"
LIVE_TARGET = "bolt://mist-neo4j:7687"
TOOL_QUERY_MARK = "gym"
_EDGE_TYPE = re.compile(r"\[r:([A-Z_]+) ")


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def _loop_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class InMemoryGraph(FakeNeo4jConnection):
    """A graph that keeps the runner's entity and edge writes and answers the fact scan.

    Writes are read by their parameters: an entity write carries `node_id`, an edge write
    `version_key`, `source` and `target`, with its type in the statement. The memory index's
    page query is answered from the kept edges; every other read returns no rows.
    """

    def __init__(self) -> None:
        super().__init__(query_router=self._route)
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: dict[str, dict[str, Any]] = {}
        self.wipes = 0
        # Seeding writes (the wipe, entities, edges) made while an event loop ran. The factory's
        # own `ensure_mist_identity` write (factories.py) runs inside the loop and is not counted.
        self.writes_in_loop: list[str] = []
        self.disconnects = 0

    def disconnect(self) -> None:
        self.disconnects += 1
        super().disconnect()

    def execute_write(self, query, params=None):
        super().execute_write(query, params)
        params = params or {}
        seeding = query == extraction_retrieval.WIPE_QUERY or {"node_id", "version_key"} & set(
            params
        )
        if seeding and _loop_running():
            self.writes_in_loop.append(query)
        if query == extraction_retrieval.WIPE_QUERY:
            self.wipes += 1
            self.nodes.clear()
            self.edges.clear()
        elif "node_id" in params:
            self.nodes.setdefault(params["node_id"], dict(params))
        elif "version_key" in params:
            match = _EDGE_TYPE.search(query)
            assert match is not None, query
            if params["source"] in self.nodes and params["target"] in self.nodes:
                self.edges.setdefault(params["version_key"], {**params, "type": match.group(1)})
        return []

    def _route(self, query: str, params: dict | None) -> list[dict] | None:
        if query != _CURRENT_FACTS_CYPHER:
            return None
        params = params or {}
        rows = []
        for key in sorted(self.edges):
            edge = self.edges[key]
            if edge["type"] not in params["allowed_rel_types"] or not edge["is_latest_belief"]:
                continue
            if params["after_key"] is not None and key <= params["after_key"]:
                continue
            source, target = self.nodes[edge["source"]], self.nodes[edge["target"]]
            rows.append(
                {
                    "page_key": key,
                    "subject_id": edge["source"],
                    "subject_name": source["display_name"],
                    "subject_type": source["entity_type"],
                    "rel_type": edge["type"],
                    "object_id": edge["target"],
                    "object_name": target["display_name"],
                    "object_type": target["entity_type"],
                    "version_key": key,
                    "valid_from": edge["valid_from"],
                    "valid_to": edge["valid_to"],
                    "recorded_at": edge["recorded_at"],
                    "confidence": edge["confidence"],
                    "source_utterance_id": edge["source_utterance_id"],
                }
            )
        return rows[: params["limit"]]


class FakeModel(StreamingLLMProvider):
    """Answers every turn with one sentence; calls a memory tool once on a marked query."""

    model = "fake-answer-model"

    def __init__(self) -> None:
        self.requests: list[LLMRequest] = []

    async def generate(
        self, request: LLMRequest, *, stream: bool = False
    ) -> AsyncGenerator[LLMResponse, None]:
        self.requests.append(request)
        user = next(
            (m.get("content") or "" for m in reversed(request.messages) if m["role"] == "user"),
            "",
        )
        answered = any(m["role"] == "tool" for m in request.messages)
        if request.tools and not answered and TOOL_QUERY_MARK in str(user).lower():
            yield LLMResponse(
                content=None,
                tool_calls=[
                    ToolCall(id="call-1", name=MEMORY_TOOLS[0], arguments={"query": "gym"})
                ],
                finish_reason="tool_calls",
                partial=False,
            )
            return
        yield LLMResponse(content="Here is what I remember.", partial=True)
        yield LLMResponse(content=None, finish_reason="stop", partial=False)

    def generate_sync(
        self, request: LLMRequest, *, stream: bool = False
    ) -> Generator[LLMResponse, None, None]:
        raise NotImplementedError("the answer run streams")


class FakeWiring:
    """The runner's external systems: the graph, the embedder, the model, the vector store."""

    def __init__(self) -> None:
        self.graph = InMemoryGraph()
        self.embedding = FakeEmbedder()
        self.model_provider = FakeModel()
        self.connected: list[str] = []
        self.connected_in_loop: bool | None = None
        self.config_env: list[dict[str, str | None]] = []

    def config(self):
        self.config_env.append(
            {name: os.environ.get(name) for name in ("MIST_MEMORY_ENABLED", "MIST_FIXED_CLOCK")}
        )
        config = build_test_config()
        config.memory = replace(MemoryConfig.from_env(), rerank_backend="off")
        return config

    def connect(self, target: str):
        self.connected.append(target)
        self.connected_in_loop = _loop_running()
        return self.graph

    def embedder(self):
        return self.embedding

    def executor(self, connection):
        return FakeGraphExecutor(connection)

    def model(self, config):
        return self.model_provider

    def vector_store(self, config):
        return FakeVectorStore()


class HandlerSpy:
    """`build_conversation_handler`, recording each call and the handler it built."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.handlers: list[Any] = []
        self.attached: list[list[tuple[Any, Any]]] = []

    def __call__(self, config, **kwargs):
        env = {name: os.environ.get(name) for name in ("MIST_MEMORY_ENABLED", "MIST_FIXED_CLOCK")}
        self.calls.append({"config": config, "env": env, **kwargs})
        handler = factories.build_conversation_handler(config, **kwargs)
        seen: list[tuple[Any, Any]] = []
        original = handler.attach_memory_read_path

        def attach(fetcher, serving):
            seen.append((fetcher, serving))
            original(fetcher, serving)

        handler.attach_memory_read_path = attach
        self.handlers.append(handler)
        self.attached.append(seen)
        return handler


class ReadPathSpy:
    """`build_memory_read_path`, recording its arguments and the read path it built."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.built: list[Any] = []
        self.index_rows: list[int] = []

    def __call__(self, config, **kwargs):
        self.calls.append({"config": config, **kwargs})
        # The index lives in the run's scratch directory, so it is read while the run holds it.
        reader = open_reader(
            config.memory.index_path, embedding_model_id=config.embedding.model_name
        )
        try:
            self.index_rows.append(reader.execute("SELECT COUNT(*) FROM facts").fetchone()[0])
        finally:
            reader.close()
        read_path = factories.build_memory_read_path(config, **kwargs)
        self.built.append(read_path)
        return read_path


@pytest.fixture
def fixture() -> run_module.AnswerFixture:
    """The fixture cut to three probes, one of them asking about a gym."""
    full = run_module.load_answer_fixture()
    gym = next(p for p in full.probes if TOOL_QUERY_MARK in p.query.lower())
    probes = (*[p for p in full.probes if p is not gym][:2], gym)
    return replace(full, probes=probes)


@pytest.fixture
def wiring() -> FakeWiring:
    return FakeWiring()


def run(tmp_path: Path, wiring: FakeWiring, fixture, **kwargs):
    handler_spy = kwargs.pop("handler_spy", HandlerSpy())
    read_spy = kwargs.pop("read_spy", ReadPathSpy())
    summary = run_module.run(
        target=EVAL_TARGET,
        out=tmp_path / "out",
        wiring=wiring,
        fixture=fixture,
        handler_builder=handler_spy,
        read_path_builder=read_spy,
        **kwargs,
    )
    return summary, handler_spy, read_spy


# ---------------------------------------------------------------------------
# The refusal
# ---------------------------------------------------------------------------


class TestRefusal:
    def test_the_runner_uses_the_extraction_retrieval_refusal(self) -> None:
        assert run_module.assert_eval_target is extraction_retrieval.assert_eval_target

    @pytest.mark.parametrize("target", [LIVE_TARGET, "bolt://some-other-host:7687"])
    def test_a_target_off_the_eval_allowlist_is_refused_before_anything_runs(
        self, tmp_path: Path, wiring: FakeWiring, target: str
    ) -> None:
        code = run_module.main(["--target", target, "--out", str(tmp_path / "out")], wiring=wiring)

        assert code == 2
        assert wiring.connected == []
        assert wiring.graph.writes == []
        assert not (tmp_path / "out").exists()

    def test_eval_isolation_off_is_refused(
        self, tmp_path: Path, wiring: FakeWiring, monkeypatch, fixture
    ) -> None:
        monkeypatch.delenv("MIST_EVAL_ISOLATION", raising=False)

        with pytest.raises(EvalIsolationError):
            run(tmp_path, wiring, fixture)
        assert wiring.connected == []


# ---------------------------------------------------------------------------
# The graph, the index and the sidecar
# ---------------------------------------------------------------------------


class TestGraphAndStores:
    def test_the_target_is_wiped_then_every_fact_and_noise_fact_written(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        wiring.graph.nodes["left-over"] = {"display_name": "x", "entity_type": "Concept"}

        summary, _, _ = run(tmp_path, wiring, fixture, runs=1)

        assert wiring.graph.wipes == 1
        assert "left-over" not in wiring.graph.nodes
        facts = [*load_facts(), *(n.fact for n in load_noise_facts())]
        assert sorted(wiring.graph.edges) == sorted(f.row_key for f in facts)
        assert summary["graph"] == {
            "entities": len(wiring.graph.nodes),
            "edges": len(facts),
            "noise_edges": len(load_noise_facts()),
        }

    def test_the_graph_is_seeded_before_the_event_loop_starts(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        # Sync Neo4j never runs on the event loop: connect and every seeding write come first.
        run(tmp_path, wiring, fixture, runs=1)

        assert wiring.connected_in_loop is False
        assert wiring.graph.wipes == 1
        assert wiring.graph.writes_in_loop == []

    def test_the_connection_is_closed_when_the_run_ends(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        run(tmp_path, wiring, fixture, runs=1)

        assert wiring.graph.disconnects == 1

    def test_the_connection_is_closed_when_the_run_fails(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        def broken(config, **kwargs):
            raise ValueError("the handler cannot be built")

        with pytest.raises(ValueError, match="cannot be built"):
            run(tmp_path, wiring, fixture, runs=1, handler_spy=broken)
        assert wiring.graph.disconnects == 1

    def test_edges_carry_the_shape_extraction_writes(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        run(tmp_path, wiring, fixture, runs=1)

        fact = load_facts()[0]
        edge = wiring.graph.edges[fact.row_key]
        assert edge["type"] == fact.relation
        assert edge["valid_from"] == fact.valid_from.isoformat()
        assert edge["valid_to"] == (fact.valid_to.isoformat() if fact.valid_to else None)
        assert edge["recorded_at"] == fact.recorded_at.isoformat()
        assert edge["confidence"] == fact.confidence
        assert edge["is_latest_belief"] is True
        # The user is the node extraction writes, so the knowledge tools anchor on it.
        assert edge["source"] == USER_ENTITY_ID
        user = wiring.graph.nodes[USER_ENTITY_ID]
        assert (user["entity_type"], user["display_name"]) == ("User", fact.subject_name)
        assert len(user["embedding"]) == wiring.embedding.dimension

    def test_the_writes_go_through_a_graph_store_on_the_connection(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        _, handlers, _ = run(tmp_path, wiring, fixture, runs=1)

        store = handlers.calls[0]["graph_store"]
        assert store.connection is wiring.graph
        assert store.embedding_generator is wiring.embedding
        # GraphStore.initialize_schema ran on the target before the facts.
        assert any("CREATE CONSTRAINT" in query for query, _ in wiring.graph.writes)

    def test_the_index_is_built_from_the_graph(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        summary, _, reads = run(tmp_path, wiring, fixture, runs=1)

        assert summary["index_rows"] == len(wiring.graph.edges)
        assert reads.index_rows == [len(wiring.graph.edges)]

    def test_the_sidecar_holds_the_vault_notes_and_the_seed_notes(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        summary, handlers, _ = run(tmp_path, wiring, fixture, runs=1)

        seeds = {p.seed_note.path for p in load_answer_probes() if p.seed_note is not None}
        paths = {note.path for note in load_vault_notes()} | seeds
        assert summary["notes"] == len(paths)
        sidecar = handlers.calls[0]["vault_sidecar"]
        assert sidecar is not None


# ---------------------------------------------------------------------------
# The turns
# ---------------------------------------------------------------------------


class TestTurns:
    def test_three_runs_per_arm_each_with_its_own_handler(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        summary, handlers, _ = run(tmp_path, wiring, fixture)

        assert len(handlers.calls) == 6
        assert [c["config"].memory.enabled for c in handlers.calls] == [True] * 3 + [False] * 3
        assert summary["runs"] == 3
        files = sorted(p.name for p in (tmp_path / "out").glob("memory_answers-*.jsonl"))
        assert files == sorted(
            f"memory_answers-{arm}-run{n}.jsonl" for arm in ("on", "off") for n in (1, 2, 3)
        )

    def test_the_handler_is_built_as_the_server_builds_it(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        _, handlers, _ = run(tmp_path, wiring, fixture, runs=1)

        for call in handlers.calls:
            assert call["llm_provider"] is wiring.model_provider
            assert call["graph_store"].connection is wiring.graph
            assert call["vault_sidecar"] is handlers.calls[0]["vault_sidecar"]
            assert call["vault_writer"] is not None
            assert call["config"].event_store.enabled is True
            assert call["config"].event_store.session_origin == "eval"
            assert call["config"].llm.conversation_temperature == 0.0

    def test_temperature_is_zero_on_every_request(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        run(tmp_path, wiring, fixture)

        requests = wiring.model_provider.requests
        assert len(requests) >= 2 * 3 * len(fixture.probes)
        assert {request.temperature for request in requests} == {0.0}

    def test_the_on_arm_attaches_the_read_path_once_per_handler(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        _, handlers, reads = run(tmp_path, wiring, fixture)

        on, off = handlers.attached[:3], handlers.attached[3:]
        assert [len(seen) for seen in on] == [1, 1, 1]
        assert [len(seen) for seen in off] == [0, 0, 0]
        assert len(reads.calls) == 3
        for seen, read_path in zip(on, reads.built, strict=True):
            fetcher, serving = seen[0]
            assert fetcher is read_path.fetcher
            assert (serving().level, serving().tier) == ("full", "top")

    def test_the_read_path_gets_the_arguments_the_plan_pins(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        _, handlers, reads = run(tmp_path, wiring, fixture, runs=1)

        handler = handlers.handlers[0]
        call = reads.calls[0]
        assert call["graph_executor"] is None
        assert call["event_store"] is handler.event_store
        assert call["embedding_generator"] is handler.graph_store.embedding_generator
        assert call["counter"] is handler._prompt_counter
        assert call["placement"] == handler._context_budget_config.delta_placement
        assert call["vault_sidecar"] is handlers.calls[0]["vault_sidecar"]
        assert call["note_path_for"] == handler.derive_session_note_path
        assert call["session_origin"] == "eval"
        profile = handler._resolve_user_profile_path()
        assert call["profile_path"] == (None if profile is None else str(profile))
        assert call["refresh_periodic"] is False
        assert call["load_reranker"] is True

    def test_memory_off_is_set_through_the_environment(
        self, tmp_path: Path, wiring: FakeWiring, fixture, monkeypatch
    ) -> None:
        monkeypatch.setenv("MIST_MEMORY_ENABLED", "true")

        _, handlers, _ = run(tmp_path, wiring, fixture, runs=1)

        assert [c["env"]["MIST_MEMORY_ENABLED"] for c in handlers.calls] == ["true", "false"]
        # The arm's config was read under that environment, and the variable is restored.
        assert [env["MIST_MEMORY_ENABLED"] for env in wiring.config_env][-2:] == [
            "true",
            "false",
        ]
        assert os.environ["MIST_MEMORY_ENABLED"] == "true"

    def test_the_handler_clock_is_the_probes_now(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        _, handlers, _ = run(tmp_path, wiring, fixture, runs=1)

        now = fixture.probes[0].now
        assert {c["env"]["MIST_FIXED_CLOCK"] for c in handlers.calls} == {now.isoformat()}
        assert all(handler._now_fn() == now for handler in handlers.handlers)
        assert "MIST_FIXED_CLOCK" not in os.environ

    def test_each_probe_is_a_new_voice_conversation(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        _, handlers, _ = run(tmp_path, wiring, fixture, runs=1)

        for handler in handlers.handlers:
            sessions = list(handler.sessions)
            assert len(sessions) == len(set(sessions)) == len(fixture.probes)
        requests = wiring.model_provider.requests
        # A voice turn's prompt carries the spoken register; a typed turn's does not.
        assert all("spoken aloud" in json.dumps(r.messages) for r in requests)

    def test_probes_with_differing_nows_are_refused(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        later = replace(
            fixture.probes[0], now=datetime(2026, 3, 17, 9, 0, tzinfo=fixture.now.tzinfo)
        )
        mixed = replace(fixture, probes=(later, *fixture.probes[1:]))

        with pytest.raises(ValueError, match="one `now`"):
            run(tmp_path, wiring, mixed, runs=1)


# ---------------------------------------------------------------------------
# The run files
# ---------------------------------------------------------------------------


class TestRunFiles:
    def test_each_run_file_is_the_scorers_schema_with_the_fetch_timings(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        run(tmp_path, wiring, fixture, runs=1)

        for arm in ("on", "off"):
            path = tmp_path / "out" / f"memory_answers-{arm}-run1.jsonl"
            records = load_answer_run(path)
            assert [r.probe_id for r in records] == [p.probe_id for p in fixture.probes]
            rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
            for row in rows:
                assert set(row) == {"probe_id", "answer", "tool_calls", "memory"}
                assert row["answer"] == "Here is what I remember."
            memory = [row["memory"] for row in rows]
            if arm == "on":
                for entry in memory:
                    assert set(entry) == {"ran", "skip_reason", "degraded_reason", "timings_ms"}
                    assert set(entry["timings_ms"]) == {
                        "stage1",
                        "stage2",
                        "rerank",
                        "queue_wait",
                        "critical_path",
                    }
                assert any(entry["ran"] for entry in memory)
            else:
                assert memory == [None] * len(rows)

    def test_tool_calls_are_recorded_with_their_arguments(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        run(tmp_path, wiring, fixture, runs=1)

        records = load_answer_run(tmp_path / "out" / "memory_answers-off-run1.jsonl")
        by_id = {r.probe_id: r for r in records}
        gym = fixture.probes[-1]
        assert [c.name for c in by_id[gym.probe_id].tool_calls] == [MEMORY_TOOLS[0]]
        assert json.loads(by_id[gym.probe_id].tool_calls[0].arguments) == {"query": "gym"}
        assert all(not by_id[p.probe_id].tool_calls for p in fixture.probes[:-1])

    def test_no_turn_is_committed_so_the_graph_stays_as_seeded(
        self, tmp_path: Path, wiring: FakeWiring, fixture
    ) -> None:
        run(tmp_path, wiring, fixture, runs=1)
        seeded = len(wiring.graph.writes)

        handlers = HandlerSpy()
        run(tmp_path / "again", wiring, fixture, runs=1, handler_spy=handlers)

        assert len(wiring.graph.writes) == 2 * seeded
        for handler in handlers.handlers:
            assert handler._extraction_tasks == {}
