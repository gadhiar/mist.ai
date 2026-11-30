"""Run the answer probes on a noisy eval graph, with the memory read path on and off (H7).

The run builds what the server would hold over the recall fixture plus its noise, then asks
`answer_probes.jsonl` through the real conversation handler:

1. The target. Refused unless it is a disposable eval endpoint, by the extraction retrieval
   runner's refusal (`assert_eval_target`): never live, eval isolation on, and the endpoint on
   the eval allowlist. The check runs before any connection, file or graph write.
2. The graph. The target is wiped (`MATCH (n) DETACH DELETE n`), its schema made
   (`GraphStore.initialize_schema`), and every fact of `facts.jsonl` and `noise_facts.jsonl`
   recorded by the probes' `now` written through a `GraphStore` on it, in the shapes
   extraction writes: one `__Entity__` per id with `entity_type`, `display_name`, its type
   label and an embedding from the store's embedder, and one typed edge per fact version,
   merged on its `version_key` and carrying the bitemporal properties the reconciliation
   engine sets (`valid_from`, `valid_to`, `recorded_at`, `recorded_until`,
   `is_latest_belief`, `confidence`, `source_utterance_id`). The fixture's user is written as
   the user node extraction writes (`USER_ENTITY_ID`, label `User`), so the knowledge tools,
   which anchor on that id, reach her facts, and `GraphFactSource` reads the same edges.
3. The read path's stores. The memory index is built from that graph with
   `mist_admin.rebuild_fact_index`, the full rescan the live refresher runs; the vault sidecar
   from `vault_notes.jsonl` plus each injection probe's seed note, the files that exist at the
   probes' `now`, as `memory_recall_run.py` builds it (`notes_known_at`).
4. The turns. Each arm runs three times by default, each run with a handler of its own built
   by `build_conversation_handler` over the eval graph (the real knowledge tools), the
   sidecar, a vault writer on a scratch vault and an event store of the run's own, with
   `conversation_temperature` 0 and the session origin `eval`. The config is read with
   `MIST_MEMORY_ENABLED` set for the arm and `MIST_FIXED_CLOCK` set to the probes' `now`, so
   dated words resolve against the day the probes are asked. Memory on: the read path is then
   built by `build_memory_read_path` over the handler's own stores, as the lifespan builds it
   (no graph executor, so nothing refreshes the index; `load_reranker=True`), and attached
   once with a resolver fixed at full power. Memory off: `MIST_MEMORY_ENABLED=false` and
   nothing is attached, so the turn takes the legacy vault auto-inject.

   Each probe is a new voice conversation: `open_turn` with origin `voice` and channel `tts`,
   then `stream_turn`. The turn is not committed, so no extraction writes to the eval graph
   and every probe of every run sees the graph as it was seeded.

The output, in `--out`: one `memory_answers.py` run file per arm and run,
`memory_answers-<arm>-run<n>.jsonl`, each record the scorer's `probe_id`, `answer` and
`tool_calls` plus `memory`: the fetch's `ran`, `skip_reason`, `degraded_reason` and
`timings_ms` from the turn's trace, or null when the turn had no fetch (the off arm). Then
`memory_answer_run.json`, counts only: probes, runs, the graph's entities and edges, the index
rows and the notes.

Usage, from the repository root (`/app` in the image), with the eval Neo4j up:
    MIST_EVAL_ISOLATION=1 python -m scripts.eval_harness.memory_answer_run
        --target bolt://mist-neo4j-eval:7687 --out <dir> [--runs N] [--fixture-dir DIR]

Exit 0, or 2 when the target is refused or an input is missing or malformed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.chat.conversation_handler import ConversationHandler  # noqa: E402
from backend.chat.stream_events import Complete  # noqa: E402
from backend.chat.turn_scope import TurnRequest, TurnScope  # noqa: E402
from backend.errors import MistError  # noqa: E402
from backend.factories import MemoryReadPath  # noqa: E402
from backend.interfaces import (  # noqa: E402
    EmbeddingProvider,
    GraphConnection,
    VectorStoreProvider,
)
from backend.knowledge.config import KnowledgeConfig, Neo4jConfig  # noqa: E402
from backend.knowledge.eval_isolation import EvalIsolationError  # noqa: E402
from backend.knowledge.storage.graph_store import GraphStore  # noqa: E402
from backend.knowledge.storage.partitions import USER_ENTITY_ID  # noqa: E402
from backend.knowledge.storage.type_labels import entity_type_label  # noqa: E402
from backend.llm.provider import StreamingLLMProvider  # noqa: E402
from backend.memory.fact_source import QueryExecutor  # noqa: E402
from backend.memory.retrieval_view import FACT_VIEWS  # noqa: E402
from backend.memory.serving import serving_resolver  # noqa: E402
from backend.vault.sidecar_index import VaultSidecarIndex  # noqa: E402
from scripts.eval_harness.extraction_retrieval import (  # noqa: E402
    WIPE_QUERY,
    assert_eval_target,
)
from scripts.eval_harness.memory_answers import (  # noqa: E402
    AnswerProbe,
    load_answer_probes,
    load_noise_facts,
)
from scripts.eval_harness.memory_recall import (  # noqa: E402
    FIXTURE_DIR,
    Fact,
    VaultNote,
    load_facts,
    load_vault_notes,
)

ARMS = ("on", "off")
DEFAULT_RUNS = 3
SUMMARY_FILE = "memory_answer_run.json"
SESSION_ORIGIN = "eval"
MEMORY_ENABLED_ENV = "MIST_MEMORY_ENABLED"
FIXED_CLOCK_ENV = "MIST_FIXED_CLOCK"

# A relationship type is interpolated into the edge statement (Cypher cannot bind one), so
# only the ontology's upper-case spelling is admitted.
_REL_TYPE = re.compile(r"^[A-Z][A-Z_]*$")

_ENTITY_WRITE = """
MERGE (e:__Entity__ {{id: $node_id}})
ON CREATE SET
    e.entity_type = $entity_type,
    e.display_name = $display_name,
    e.confidence = $confidence,
    e.embedding = $embedding,
    e.description = '',
    e.created_at = $now
{label}
"""

# The reconciliation engine's append (`curation/reconciliation.py`): one edge per version,
# merged on its `version_key`, latest belief until a later transaction closes it.
_EDGE_WRITE = """
MATCH (s:__Entity__ {{id: $source}})
MATCH (t:__Entity__ {{id: $target}})
MERGE (s)-[r:{rel_type} {{version_key: $version_key}}]->(t)
ON CREATE SET
    r.source_utterance_id = $source_utterance_id,
    r.valid_from = $valid_from,
    r.valid_to = $valid_to,
    r.recorded_at = $recorded_at,
    r.recorded_until = NULL,
    r.is_latest_belief = $is_latest_belief,
    r.correction = false,
    r.confidence = $confidence,
    r.source_type = 'conversation',
    r.provenance = 'extraction',
    r.created_at = $now,
    r.updated_at = $now
"""


def run_file_name(arm: str, run: int) -> str:
    """The run file of one arm and run, as the scorer's `--run` reads it."""
    return f"memory_answers-{arm}-run{run}.jsonl"


# ---------------------------------------------------------------------------
# The fixture
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AnswerFixture:
    """What the run seeds and asks: clean and noise facts, the notes, and the probes.

    `noise_facts` counts the noise rows at the end of `facts`, for the summary.
    """

    facts: tuple[Fact, ...]
    noise_facts: int
    notes: tuple[VaultNote, ...]
    probes: tuple[AnswerProbe, ...]

    @property
    def now(self) -> datetime:
        """The probes' one `now`, the instant every turn is asked at.

        Raises:
            ValueError: The probes do not share one `now`; the handler's clock is one fixed
                instant per handler (`MIST_FIXED_CLOCK`).
        """
        nows = {probe.now for probe in self.probes}
        if len(nows) != 1:
            raise ValueError(
                f"the answer probes must share one `now` for a fixed handler clock, got {len(nows)}"
            )
        return nows.pop()


def load_answer_fixture(fixture_dir: Path = FIXTURE_DIR) -> AnswerFixture:
    """The recall fixture's facts and notes, the noise facts, and the answer probes.

    The injection probes' seed notes join the vault notes: they are notes the user saved, and
    every one is seeded at once, as the probe file's rules say.
    """
    probes = load_answer_probes(fixture_dir / "answer_probes.jsonl")
    noise = tuple(row.fact for row in load_noise_facts(fixture_dir / "noise_facts.jsonl"))
    seeds = tuple(probe.seed_note for probe in probes if probe.seed_note is not None)
    return AnswerFixture(
        facts=load_facts(fixture_dir / "facts.jsonl") + noise,
        noise_facts=len(noise),
        notes=load_vault_notes(fixture_dir / "vault_notes.jsonl") + seeds,
        probes=probes,
    )


# ---------------------------------------------------------------------------
# The external systems
# ---------------------------------------------------------------------------


class AnswerWiring(Protocol):
    """The external systems a run needs, injected so tests can fake them."""

    def config(self) -> KnowledgeConfig:
        """The knowledge config, read from the environment at each call."""
        ...

    def connect(self, target: str) -> GraphConnection:
        """An open connection to `target`, which the caller has already checked."""
        ...

    def embedder(self) -> EmbeddingProvider:
        """The embedder the graph, the index, the sidecar and the fetch share."""
        ...

    def executor(self, connection: GraphConnection) -> QueryExecutor:
        """An async query executor on `connection`, for the index build's graph scan."""
        ...

    def model(self, config: KnowledgeConfig) -> StreamingLLMProvider | None:
        """The conversation model, or None for the one `build_conversation_handler` builds."""
        ...

    def vector_store(self, config: KnowledgeConfig) -> VectorStoreProvider | None:
        """The vector store, or None for the one `build_conversation_handler` builds."""
        ...


class Neo4jAnswerWiring:
    """The real wiring: the eval Neo4j, the configured embedder and llama-server.

    One embedding model, loaded on first use and shared, as the server shares one between the
    graph store, the index and the fetch.
    """

    def __init__(self) -> None:
        self._embedding_provider: EmbeddingProvider | None = None

    def config(self) -> KnowledgeConfig:
        """Read from the environment on every call, so each arm's overrides are seen."""
        return KnowledgeConfig.from_env()

    def connect(self, target: str) -> GraphConnection:
        """Connect with the configured credentials; `connect` runs the eval guard again."""
        from backend.knowledge.storage.neo4j_connection import Neo4jConnection

        config = self.config()
        connection = Neo4jConnection(
            Neo4jConfig(uri=target, username=config.neo4j.username, password=config.neo4j.password)
        )
        connection.connect()
        return connection

    def embedder(self) -> EmbeddingProvider:
        """Load the configured model once; the graph, the index and the fetch share it."""
        if self._embedding_provider is None:
            from backend.knowledge.embeddings.embedding_generator import EmbeddingGenerator

            config = self.config()
            self._embedding_provider = EmbeddingGenerator(
                config.embedding.model_name, device=config.embedding.resolved_device()
            )
        return self._embedding_provider

    def executor(self, connection: GraphConnection) -> QueryExecutor:
        """Wrap the connection so async code never calls the sync driver directly."""
        from backend.knowledge.storage.graph_executor import GraphExecutor

        return GraphExecutor(connection)

    def model(self, config: KnowledgeConfig) -> StreamingLLMProvider | None:
        """None: `build_conversation_handler` builds the configured provider itself."""
        return None

    def vector_store(self, config: KnowledgeConfig) -> VectorStoreProvider | None:
        """None: `build_conversation_handler` builds the configured vector store itself."""
        return None


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _node_id(entity_id: str, entity_type: str) -> str:
    """The fixture's user becomes the user node extraction writes; every other id stays."""
    return USER_ENTITY_ID if entity_type == "User" else entity_id


def seed_graph(graph_store: GraphStore, facts: Sequence[Fact], *, now: datetime) -> dict[str, int]:
    """Wipe the store's graph and write `facts` as entities and typed edges.

    Every edge is a latest belief: the fixture keeps a superseded or retracted version as a
    closed `valid_to`, not as a closed transaction, so `GraphFactSource` indexes every version
    as the recall harness does and read-time currency picks the one that holds.

    Returns:
        The entities and edges written.

    Raises:
        ValueError: A relation is not an upper-case relationship type.
    """
    connection = graph_store.connection
    connection.execute_write(WIPE_QUERY, {})
    graph_store.initialize_schema()
    stamp = now.isoformat()

    entities: dict[str, tuple[str, str, float]] = {}
    for fact in facts:
        for entity_id, name, entity_type in (
            (fact.subject_id, fact.subject_name, fact.subject_type),
            (fact.object_id, fact.object_name, fact.object_type),
        ):
            node_id = _node_id(entity_id, entity_type)
            if node_id not in entities:
                entities[node_id] = (name, entity_type, fact.confidence)
    for node_id, (name, entity_type, confidence) in entities.items():
        label = entity_type_label(entity_type)
        connection.execute_write(
            _ENTITY_WRITE.format(label=f"SET e:{label}" if label else ""),
            {
                "node_id": node_id,
                "entity_type": entity_type,
                "display_name": name,
                "confidence": confidence,
                "embedding": graph_store.embedding_generator.generate_embedding(
                    f"{node_id} {entity_type}"
                ),
                "now": stamp,
            },
        )

    for fact in facts:
        if not _REL_TYPE.match(fact.relation):
            raise ValueError(f"fact {fact.row_key}: {fact.relation!r} is not a relationship type")
        connection.execute_write(
            _EDGE_WRITE.format(rel_type=fact.relation),
            {
                "source": _node_id(fact.subject_id, fact.subject_type),
                "target": _node_id(fact.object_id, fact.object_type),
                "version_key": fact.row_key,
                "source_utterance_id": fact.source_utterance_id,
                "valid_from": _iso(fact.valid_from),
                "valid_to": _iso(fact.valid_to),
                "recorded_at": _iso(fact.recorded_at),
                "is_latest_belief": True,
                "confidence": fact.confidence,
                "now": stamp,
            },
        )
    return {"entities": len(entities), "edges": len(facts)}


# ---------------------------------------------------------------------------
# The index and the sidecar
# ---------------------------------------------------------------------------


async def build_index(
    executor: QueryExecutor, embedder: EmbeddingProvider, config: KnowledgeConfig, path: Path
) -> int:
    """Build the memory index at `path` from the graph behind `executor`; return its rows."""
    from scripts.mist_admin import rebuild_fact_index

    memory = config.memory
    result = await rebuild_fact_index(
        executor=executor,
        embedder=embedder,
        index_path=path,
        embedding_model_id=config.embedding.model_name,
        tz=memory.tz,
        view=FACT_VIEWS[memory.fact_view],
        debounce_s=memory.refresh_debounce_s,
        rescan_interval_s=memory.rescan_interval_s,
    )
    return result.rows


def build_sidecar(
    path: Path,
    embedder: EmbeddingProvider,
    config: KnowledgeConfig,
    notes: Sequence[VaultNote],
    now: datetime,
) -> tuple[VaultSidecarIndex, int]:
    """A sidecar at `path` holding the note files that exist at `now`; the caller closes it.

    Returns:
        The initialised sidecar and the number of files it holds.
    """
    from scripts.eval_harness.memory_recall_run import notes_known_at

    sidecar = VaultSidecarIndex(replace(config.sidecar_index, db_path=str(path)), embedder)
    sidecar.initialize()
    files = notes_known_at(notes, now)
    for note_path, note in files.items():
        sidecar.upsert_file(note_path, note.content, note.mtime, note.frontmatter)
    return sidecar, len(files)


# ---------------------------------------------------------------------------
# The turns
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def scoped_env(values: Mapping[str, str]) -> Iterator[None]:
    """Set `values` in the environment for the block, then restore what was there."""
    saved = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def arm_config(
    base: KnowledgeConfig, *, target: str, store_dir: Path, index_path: Path, events: Path
) -> KnowledgeConfig:
    """`base` pointed at the run's stores, at temperature 0, with the session origin `eval`.

    `base` was read under the arm's environment, so `memory.enabled` is the arm's.
    """
    return replace(
        base,
        neo4j=replace(base.neo4j, uri=target),
        llm=replace(base.llm, conversation_temperature=0.0),
        event_store=replace(
            base.event_store, enabled=True, db_path=str(events), session_origin=SESSION_ORIGIN
        ),
        vector_store=replace(base.vector_store, data_dir=str(store_dir / "vector_store")),
        vault=replace(base.vault, enabled=True, root=str(store_dir / "vault"), git_auto_init=False),
        memory=replace(base.memory, index_path=str(index_path)),
    )


def trace_memory(scope: TurnScope) -> dict[str, object] | None:
    """The fetch's state and timings from the turn's trace; None when the turn had no fetch."""
    if scope.trace is None:
        return None
    memory = scope.trace.build().get("memory")
    if memory is None:
        return None
    return {
        "ran": memory["ran"],
        "skip_reason": memory["skip_reason"],
        "degraded_reason": memory["degraded_reason"],
        "timings_ms": memory["timings_ms"],
    }


async def answer_probe(
    handler: ConversationHandler, probe: AnswerProbe, session_id: str
) -> dict[str, object]:
    """Ask one probe as the first turn of a new voice conversation; commit nothing."""
    scope = handler.open_turn(
        TurnRequest(session_id=session_id, user_text=probe.query, origin="voice", channel="tts")
    )
    answer = ""
    async with aclosing(handler.stream_turn(scope)) as events:
        async for event in events:
            if isinstance(event, Complete):
                answer = event.final_response
    return {
        "probe_id": probe.probe_id,
        "answer": answer,
        "tool_calls": [{"name": c["name"], "arguments": c["args"]} for c in scope.tool_calls],
        "memory": trace_memory(scope),
    }


def _placement(handler: ConversationHandler) -> str:
    """The handler's delta placement, refused when the block builder does not know it."""
    placement = handler._context_budget_config.delta_placement
    if placement not in ("user_prefix", "system_tail"):
        raise ValueError(f"the memory block's placement must be known, got {placement!r}")
    return placement


async def run_arm(
    *,
    arm: str,
    run: int,
    wiring: AnswerWiring,
    target: str,
    fixture: AnswerFixture,
    graph_store: GraphStore,
    sidecar: VaultSidecarIndex,
    index_path: Path,
    store_dir: Path,
    handler_builder: Callable[..., ConversationHandler],
    read_path_builder: Callable[..., MemoryReadPath],
) -> list[dict[str, object]]:
    """One run of one arm: a handler of its own, every probe, the read path closed after."""
    from backend.vault.writer import VaultWriter

    env = {
        MEMORY_ENABLED_ENV: "true" if arm == "on" else "false",
        FIXED_CLOCK_ENV: fixture.now.isoformat(),
    }
    with scoped_env(env):
        config = arm_config(
            wiring.config(),
            target=target,
            store_dir=store_dir,
            index_path=index_path,
            events=store_dir / f"events-{arm}-run{run}.db",
        )
        handler = handler_builder(
            config,
            llm_provider=wiring.model(config),
            vault_writer=VaultWriter(config.vault),
            vault_sidecar=sidecar,
            graph_store=graph_store,
            vector_store=wiring.vector_store(config),
        )
        if handler.event_store is None:
            raise ValueError("the handler has no event store, so the read path cannot be built")
        read_path = None
        try:
            if arm == "on":
                profile = handler._resolve_user_profile_path()
                read_path = read_path_builder(
                    config,
                    graph_executor=None,
                    embedding_generator=handler.graph_store.embedding_generator,
                    event_store=handler.event_store,
                    vault_sidecar=sidecar,
                    counter=handler._prompt_counter,
                    placement=_placement(handler),
                    profile_path=None if profile is None else str(profile),
                    note_path_for=handler.derive_session_note_path,
                    session_origin=SESSION_ORIGIN,
                    refresh_periodic=False,
                    load_reranker=True,
                )
                handler.attach_memory_read_path(read_path.fetcher, serving_resolver(lambda: "full"))
            return [
                await answer_probe(handler, probe, f"answer-{arm}-run{run}-{probe.probe_id}")
                for probe in fixture.probes
            ]
        finally:
            if read_path is not None:
                await read_path.aclose()
            await handler.aclose()
            handler.event_store.close()


async def run_answers(
    *,
    target: str,
    out: Path,
    wiring: AnswerWiring,
    fixture: AnswerFixture,
    connection: GraphConnection,
    graph_store: GraphStore,
    graph: Mapping[str, int],
    runs: int,
    handler_builder: Callable[..., ConversationHandler],
    read_path_builder: Callable[..., MemoryReadPath],
) -> dict[str, object]:
    """Build the stores over the seeded graph, run both arms and write the run files.

    The graph was seeded before the loop started; nothing here calls sync Neo4j, the index is
    built through the wiring's executor.

    Returns:
        The summary written to `memory_answer_run.json`: counts only.
    """
    now = fixture.now
    embedder = wiring.embedder()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="memory-answer-run-") as scratch:
        store_dir = Path(scratch)
        index_path = store_dir / "memory_index.db"
        base = wiring.config()
        rows = await build_index(wiring.executor(connection), embedder, base, index_path)
        sidecar, notes = build_sidecar(
            store_dir / "vault_sidecar.db", embedder, base, fixture.notes, now
        )
        try:
            files: list[str] = []
            for arm in ARMS:
                for run in range(1, runs + 1):
                    records = await run_arm(
                        arm=arm,
                        run=run,
                        wiring=wiring,
                        target=target,
                        fixture=fixture,
                        graph_store=graph_store,
                        sidecar=sidecar,
                        index_path=index_path,
                        store_dir=store_dir,
                        handler_builder=handler_builder,
                        read_path_builder=read_path_builder,
                    )
                    name = run_file_name(arm, run)
                    (out / name).write_text(
                        "".join(json.dumps(record) + "\n" for record in records), "utf-8"
                    )
                    files.append(name)
        finally:
            sidecar.close()

    summary: dict[str, object] = {
        "probes": len(fixture.probes),
        "runs": runs,
        "arms": list(ARMS),
        "graph": {**graph, "noise_edges": fixture.noise_facts},
        "index_rows": rows,
        "notes": notes,
        "files": files,
    }
    (out / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    return summary


def run(
    *,
    target: str,
    out: Path,
    wiring: AnswerWiring,
    fixture: AnswerFixture,
    runs: int = DEFAULT_RUNS,
    handler_builder: Callable[..., ConversationHandler] | None = None,
    read_path_builder: Callable[..., MemoryReadPath] | None = None,
) -> dict[str, object]:
    """Seed the graph, then run both arms on a new event loop; disconnect on every exit.

    Seeding is sync Neo4j, so it runs here, before `asyncio.run`, never on the loop.

    Args:
        target: The eval Neo4j to wipe and seed.
        out: Where the run files and the summary go; created if absent.
        wiring: The graph, the embedder, the model and the vector store.
        fixture: The facts, notes and probes.
        runs: Runs per arm.
        handler_builder: Stands in for `build_conversation_handler`; None is the backend's.
        read_path_builder: Stands in for `build_memory_read_path`; None is the backend's.

    Returns:
        The summary written to `memory_answer_run.json`: counts only.

    Raises:
        EvalIsolationError: The target is refused.
        ValueError: The probes do not share one `now`, or `runs` is not positive.
    """
    assert_eval_target(target, rebuild=False)
    now = fixture.now
    if runs < 1:
        raise ValueError(f"runs must be positive, got {runs}")
    if handler_builder is None or read_path_builder is None:
        from backend.factories import build_conversation_handler, build_memory_read_path

        handler_builder = handler_builder or build_conversation_handler
        read_path_builder = read_path_builder or build_memory_read_path

    connection = wiring.connect(target)
    try:
        graph_store = GraphStore(connection=connection, embedding_generator=wiring.embedder())
        facts = [fact for fact in fixture.facts if fact.recorded_at <= now]
        graph = seed_graph(graph_store, facts, now=datetime.now(UTC))
        return asyncio.run(
            run_answers(
                target=target,
                out=out,
                wiring=wiring,
                fixture=fixture,
                connection=connection,
                graph_store=graph_store,
                graph=graph,
                runs=runs,
                handler_builder=handler_builder,
                read_path_builder=read_path_builder,
            )
        )
    finally:
        connection.disconnect()


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be positive, got {value}")
    return value


def main(argv: Sequence[str] | None = None, *, wiring: AnswerWiring | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the answer probes, memory on and off.")
    parser.add_argument("--target", required=True, help="Eval Neo4j bolt URI (wiped first).")
    parser.add_argument("--out", required=True, type=Path, help="Output directory.")
    parser.add_argument("--runs", type=_positive_int, default=DEFAULT_RUNS, help="Runs per arm.")
    parser.add_argument("--fixture-dir", type=Path, default=FIXTURE_DIR, help="Fixture directory.")
    args = parser.parse_args(argv)
    try:
        assert_eval_target(args.target, rebuild=False)
        summary = run(
            target=args.target,
            out=args.out,
            wiring=wiring if wiring is not None else Neo4jAnswerWiring(),
            fixture=load_answer_fixture(args.fixture_dir),
            runs=args.runs,
        )
    except (EvalIsolationError, MistError, OSError, ValueError, KeyError) as exc:
        print(f"[memory-answer-run] error: {exc}", file=sys.stderr)
        return 2
    print(
        f"[memory-answer-run] {summary['probes']} probes, {summary['runs']} runs per arm; "
        f"{len(summary['files'])} run files in {args.out}"  # type: ignore[arg-type]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
