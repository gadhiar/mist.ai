"""The runner's memory arms: the fetch over copies, the read-only graph, profile and memory off.

The read path builder is a fake that records its arguments, so each one the plan pins is
asserted; the real handler is built around it with a scripted provider. The read-only graph is
tested against a fake neo4j driver, so no test reaches a real graph.
"""

from __future__ import annotations

import functools
import hashlib
import json
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.knowledge.config import Neo4jConfig, SidecarIndexConfig  # noqa: E402
from backend.llm.models import ToolCall  # noqa: E402
from backend.memory.fetcher import FetchOutcome  # noqa: E402
from backend.memory.models import (  # noqa: E402
    FetchTimings,
    MemoryRequest,
    MemoryResult,
    MemoryStage,
)
from backend.vault.sidecar_index import VaultSidecarIndex  # noqa: E402
from scripts.eval_harness.naturalness import HarnessError, memory, runner  # noqa: E402
from scripts.eval_harness.naturalness.readonly_graph import (  # noqa: E402
    GraphWriteRefusedError,
    ReadOnlyConnection,
)
from tests.mocks.config import build_test_config  # noqa: E402
from tests.mocks.embeddings import FakeEmbeddingGenerator  # noqa: E402
from tests.mocks.streaming_llm import FakeStreamingLLMProvider, ScriptedPass  # noqa: E402

_SEED_FIXTURE = _REPO_ROOT / "tests" / "fixtures" / "dev-instance" / "seed"
_PROFILE_LINE = "Prefers tea to coffee, and short answers."


def _sqlite_file(path: Path) -> Path:
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
    return path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeFetcher:
    """Records each request and returns an empty outcome, so the turn reaches the model."""

    def __init__(self) -> None:
        self.requests: list[MemoryRequest] = []

    async def fetch_outcome(self, request: MemoryRequest) -> FetchOutcome:
        self.requests.append(request)
        b = request.budget_tokens or 0
        timings = FetchTimings()
        stage = MemoryStage(
            ran=True,
            skip_reason=None,
            level=request.serving.level,
            tier=request.serving.tier,
            block_version=2,
            budget_tokens=b,
            tokens=0,
            degraded_reason=None,
            prefetch_reuse="none",
            reranked=0,
            suppressed=0,
            narrative_suppressed=0,
            timings=timings,
            candidates=(),
        )
        return FetchOutcome(
            result=MemoryResult(
                items=(),
                block_text=None,
                tokens=0,
                budget_tokens=b,
                degraded=False,
                degraded_reason=None,
                timings=timings,
                reranked=0,
                suppressed=0,
                narrative_suppressed=0,
                stage=stage,
            )
        )


class FakeReadPath:
    def __init__(self) -> None:
        self.fetcher = FakeFetcher()
        self.closed = 0

    async def aclose(self) -> None:
        self.closed += 1


class FakeBuilder:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.read_path = FakeReadPath()

    def __call__(self, config: Any, **kwargs: Any) -> FakeReadPath:
        self.calls.append((config, kwargs))
        return self.read_path


@pytest.fixture()
def vault(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "live" / "mist-memory"
    shutil.copytree(_SEED_FIXTURE, root / "seed")
    (root / "users").mkdir()
    profile = root / "users" / "test-user.md"
    profile.write_text(f"# Profile\n\n{_PROFILE_LINE}\n", "utf-8")
    index = _sqlite_file(tmp_path / "live" / "memory_index.db")
    events = _sqlite_file(tmp_path / "live" / "event_store.db")
    return {"root": root, "profile": profile, "index": index, "events": events, "base": tmp_path}


def _stores(vault: dict[str, Path]) -> list[str]:
    return ["--memory-index", str(vault["index"]), "--event-store", str(vault["events"])]


def _run(
    vault: dict[str, Path],
    *extra: str,
    builder: Any = None,
    out: Path | None = None,
    first: list[ScriptedPass] | None = None,
) -> tuple[int, FakeStreamingLLMProvider]:
    replies = [ScriptedPass(chunks=["Grand, thanks."], finish_reason="stop") for _ in range(10)]
    provider = FakeStreamingLLMProvider([*(first or []), *replies])
    args = runner.build_parser().parse_args(
        ["--vault", str(vault["root"]), "--out-dir", str(out or vault["base"] / "out"),
         "--conv", "S2", "--channel", "voice", *extra]  # fmt: skip
    )
    code = runner.run_eval(
        args,
        config=build_test_config(vault_root=str(vault["root"]), vault_enabled=True),
        llm_provider=provider,
        embedding_generator=FakeEmbeddingGenerator(),
        memory_builder=builder,
    )
    return code, provider


def _meta(vault: dict[str, Path]) -> dict[str, Any]:
    return json.loads((vault["base"] / "out" / "meta.json").read_text(encoding="utf-8"))


def _prompt(provider: FakeStreamingLLMProvider) -> str:
    return "".join(str(m.get("content")) for m in provider.calls[0].messages)


class TestReadPath:
    def test_the_builder_gets_every_pinned_argument_over_copies(
        self, vault: dict[str, Path]
    ) -> None:
        builder = FakeBuilder()
        before = (_digest(vault["index"]), _digest(vault["events"]))
        code, provider = _run(vault, *_stores(vault), builder=builder)
        assert code == 0
        assert len(provider.calls) == 2  # each of S2's two turns got past the fetch
        assert len(builder.read_path.fetcher.requests) == 2
        assert len(builder.calls) == 1
        config, kwargs = builder.calls[0]
        assert kwargs["graph_executor"] is None
        assert kwargs["session_origin"] == "eval"
        assert kwargs["refresh_periodic"] is False
        assert kwargs["load_reranker"] is True
        assert kwargs["vault_sidecar"] is None  # the run was given no sidecar
        assert kwargs["placement"] == "user_prefix"
        assert kwargs["embedding_generator"] is not None
        assert kwargs["profile_path"].endswith("users/test-user.md")
        assert Path(kwargs["profile_path"]).resolve() != vault["profile"].resolve()
        note_path_for = kwargs["note_path_for"]
        assert isinstance(note_path_for, functools.partial)
        assert note_path_for.func.__name__ == "session_note_path"
        writer = note_path_for.args[0]
        assert Path(writer.config.root).resolve() != vault["root"].resolve()
        assert Path(writer.config.root).name == "vault"
        assert Path(kwargs["event_store"].db_path).resolve() != vault["events"].resolve()
        assert Path(config.memory.index_path).resolve() != vault["index"].resolve()
        assert config.memory.deadline_ms == memory.DEFAULT_DEADLINE_MS == 2000
        assert kwargs["counter"] is not None
        assert builder.read_path.closed == 1
        assert (_digest(vault["index"]), _digest(vault["events"])) == before
        meta = _meta(vault)
        assert meta["memory"] == "attached"
        assert meta["event_store"] == "copy, read path only"
        assert meta["profile"] == "on"

    def test_the_builder_gets_the_runs_sidecar_copy(self, vault: dict[str, Path]) -> None:
        source = vault["base"] / "live" / "sidecar.db"
        index = VaultSidecarIndex(
            SidecarIndexConfig(enabled=True, db_path=str(source)), FakeEmbeddingGenerator()
        )
        index.initialize()
        index.close()
        for suffix in ("-wal", "-shm"):
            Path(f"{source}{suffix}").unlink(missing_ok=True)
        builder = FakeBuilder()
        code, _ = _run(vault, *_stores(vault), "--sidecar", str(source), builder=builder)
        assert code == 0
        sidecar = builder.calls[0][1]["vault_sidecar"]
        assert isinstance(sidecar, VaultSidecarIndex)
        assert Path(sidecar.config.db_path).name == "sidecar.db"
        assert Path(sidecar.config.db_path).resolve() != source.resolve()

    def test_budget_select_k_deadline_and_profile_off(self, vault: dict[str, Path]) -> None:
        builder = FakeBuilder()
        code, provider = _run(
            vault, *_stores(vault), "--memory-budget", "125", "--memory-select-k", "6",
            "--memory-deadline-ms", "900", "--profile", "off", builder=builder,
        )  # fmt: skip
        assert code == 0
        config, kwargs = builder.calls[0]
        assert config.memory.block_tokens == 125
        assert config.memory.select_k == 6
        assert config.memory.deadline_ms == 900
        assert kwargs["profile_path"] is None
        assert _PROFILE_LINE not in _prompt(provider)
        meta = _meta(vault)
        assert meta["profile"] == "off"
        assert (meta["memory_budget"], meta["memory_select_k"]) == (125, 6)
        assert meta["memory_deadline_ms"] == 900

    def test_profile_off_leaves_the_source_profile_byte_unchanged(
        self, vault: dict[str, Path]
    ) -> None:
        before = vault["profile"].read_bytes()
        code, provider = _run(vault, "--profile", "off")
        assert code == 0
        assert _PROFILE_LINE not in _prompt(provider)
        assert vault["profile"].is_file()
        assert vault["profile"].read_bytes() == before

    def test_the_profile_is_injected_by_default(self, vault: dict[str, Path]) -> None:
        _, provider = _run(vault)
        assert _PROFILE_LINE in _prompt(provider)
        assert _meta(vault)["memory"] == "no index"

    def test_no_builder_in_the_image_runs_without_the_fetch(self, vault: dict[str, Path]) -> None:
        code, _ = _run(vault, *_stores(vault), builder=memory.ABSENT)
        assert code == 0
        assert _meta(vault)["memory"] == "unavailable"
        assert memory.resolve_builder(SimpleNamespace()) is memory.ABSENT
        assert memory.resolve_builder(SimpleNamespace(build_memory_read_path=len)) is len

    def test_memory_off_builds_nothing_and_turns_the_auto_inject_off(
        self, vault: dict[str, Path]
    ) -> None:
        builder = FakeBuilder()
        code, _ = _run(vault, *_stores(vault), "--memory", "off", builder=builder)
        assert code == 0
        assert builder.calls == []
        meta = _meta(vault)
        assert meta["memory"] == "off"
        assert meta["auto_inject"] is False

    def test_the_read_path_is_closed_when_the_run_fails(self, vault: dict[str, Path]) -> None:
        builder = FakeBuilder()
        blocked = vault["base"] / "not-a-dir"
        blocked.write_text("x", encoding="utf-8")
        code, _ = _run(vault, *_stores(vault), builder=builder, out=blocked)
        assert code == 2
        assert len(builder.calls) == 1
        assert builder.read_path.closed == 1

    def test_the_store_copies_are_removed_when_aclose_raises(
        self, vault: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The temp root, not `mkdtemp`: patching `mkdtemp` would replace it process-wide.
        monkeypatch.setattr(tempfile, "tempdir", str(vault["base"]))

        async def fail() -> None:
            raise RuntimeError("aclose failed")

        builder = FakeBuilder()
        builder.read_path.aclose = fail  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="aclose failed"):
            _run(vault, *_stores(vault), builder=builder)
        assert len(builder.calls) == 1
        work = Path(builder.calls[0][1]["event_store"].db_path).parent
        assert work.parent == vault["base"] and work.name.startswith("naturalness-")
        assert not work.exists()
        assert list(vault["base"].glob("naturalness-*")) == []

    @pytest.mark.parametrize("flag", ["--memory-index", "--event-store"])
    def test_index_and_event_store_go_together(self, vault: dict[str, Path], flag: str) -> None:
        source = vault["index"] if flag == "--memory-index" else vault["events"]
        builder = FakeBuilder()
        code, provider = _run(vault, flag, str(source), builder=builder)
        assert code == 2
        assert builder.calls == [] and provider.calls == []

    def test_attach_uses_the_handler_seam_when_present(self) -> None:
        attached: list[tuple[Any, Any]] = []
        handler = SimpleNamespace(attach_memory_read_path=lambda f, s: attached.append((f, s)))
        read_path = FakeReadPath()
        assert memory.attach(handler, read_path) == "attached"
        fetcher, serving = attached[0]
        assert fetcher is read_path.fetcher
        profile = serving()
        assert (profile.level, profile.tier) == ("full", "top")
        assert memory.attach(SimpleNamespace(), read_path) == "built, not attached"


class FakeSession:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def run(self, query: str, params: dict | None = None, **kwargs: Any) -> list[Any]:
        self.log.append(query)
        return [SimpleNamespace(data=lambda: {"n": 1})]

    def execute_write(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        self.log.append("WRITE")
        return fn(self)


class FakeDriver:
    def __init__(self) -> None:
        self.sessions: list[dict[str, Any]] = []
        self.log: list[str] = []
        self.closed = False

    def session(self, **kwargs: Any) -> FakeSession:
        self.sessions.append(kwargs)
        return FakeSession(self.log)

    def verify_connectivity(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


@pytest.fixture()
def fake_driver(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    driver = FakeDriver()
    seen: dict[str, Any] = {"driver": driver}

    def make(uri: str, **kwargs: Any) -> FakeDriver:
        seen["uri"] = uri
        return driver

    monkeypatch.setattr("backend.knowledge.storage.neo4j_connection.GraphDatabase.driver", make)
    return seen


class TestReadOnlyGraph:
    @pytest.fixture()
    def connection(self, fake_driver: dict[str, Any]) -> tuple[ReadOnlyConnection, FakeDriver]:
        conn = ReadOnlyConnection(
            Neo4jConfig(uri="bolt://localhost:7688", username="neo4j", password="x")
        )
        conn.connect()
        return conn, fake_driver["driver"]

    def test_every_session_opens_in_read_access_mode(self, connection) -> None:
        from neo4j import READ_ACCESS

        conn, driver = connection
        assert conn.execute_query("MATCH (n) RETURN count(n) AS n") == [{"n": 1}]
        conn.execute_query("MATCH (m) RETURN m")
        assert len(driver.sessions) == 2
        assert all(s["default_access_mode"] == READ_ACCESS for s in driver.sessions)

    def test_a_write_through_the_wrapper_raises(self, connection) -> None:
        conn, driver = connection
        with pytest.raises(GraphWriteRefusedError):
            conn.execute_write("CREATE (n)")
        with (
            pytest.raises(GraphWriteRefusedError),
            conn._driver.session(database="neo4j") as session,
        ):
            session.execute_write(lambda tx: tx.run("CREATE (n)"))
        assert "WRITE" not in driver.log
        assert issubclass(GraphWriteRefusedError, HarnessError)

    def test_the_drivers_execute_query_is_refused(self, connection) -> None:
        conn, driver = connection
        driver.execute_query = lambda *a, **kw: driver.log.append("DRIVER QUERY")
        with pytest.raises(GraphWriteRefusedError):
            conn._driver.execute_query("CREATE (n)")
        assert driver.log == []

    def test_the_runner_connects_from_the_neo4j_environment(
        self,
        vault: dict[str, Path],
        fake_driver: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from neo4j import READ_ACCESS

        monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7688")
        monkeypatch.setenv("NEO4J_PASSWORD", "x")
        # The first turn calls the graph tool, so the turn's reads reach the driver.
        tool = ToolCall(id="c1", name="query_knowledge_graph", arguments={"query": "tea"})
        asks = ScriptedPass(tool_calls=[tool], finish_reason="tool_calls")
        code, _ = _run(vault, "--graph-readonly", first=[asks])
        assert code == 0
        assert fake_driver["uri"] == "bolt://localhost:7688"
        driver = fake_driver["driver"]
        assert len(driver.sessions) >= 1
        assert all(s["default_access_mode"] == READ_ACCESS for s in driver.sessions)
        assert driver.closed is True
        assert _meta(vault)["graph"] == "read-only"
