"""The naturalness runner over the real conversation handler, with a scripted provider.

The handler is the one `build_conversation_handler` wires; only its edges are replaced: a
scripted LLM, a hash embedder, and the runner's own null graph and copied vault. The tests pin
what a run must never do (open the source sidecar in place, write a vault path into a record,
import a module the plan withdrew) and the record contract the judging commands read.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.chat.conversation_handler import KNOWLEDGE_TOOL_SCHEMAS  # noqa: E402
from backend.knowledge.config import (  # noqa: E402
    KnowledgeConfig,
    LLMEndpoint,
    SidecarIndexConfig,
)
from backend.llm.models import ToolCall, UsageMetadata  # noqa: E402
from backend.vault.sidecar_index import VaultSidecarIndex  # noqa: E402
from scripts.eval_harness.naturalness import runner  # noqa: E402
from tests.mocks.config import build_test_config  # noqa: E402
from tests.mocks.embeddings import FakeEmbeddingGenerator  # noqa: E402
from tests.mocks.streaming_llm import FakeStreamingLLMProvider, ScriptedPass  # noqa: E402

_SEED_FIXTURE = _REPO_ROOT / "tests" / "fixtures" / "dev-instance" / "seed"
_RECORD_KEYS = {
    "arm", "seed", "conv", "turn", "channel", "category", "memory", "user", "reference_kind",
    "retrieval", "prefix_chars", "delta_message_chars", "reply", "pre_tool_text",
    "slop_stripped", "tool_calls", "finish", "ttft_ms", "first_segment_ms", "total_ms",
    "reasoning_chars", "usage", "timings", "markers", "error",
}  # fmt: skip
_RETRIEVAL_KEYS = {
    "injected", "label_only", "rows", "delta_chars", "retrieval_ms", "budget",
    "history_kept", "fits",
}  # fmt: skip
_WITHDRAWN = {
    "backend.chat.context_tag",
    "backend.chat.conversation_index",
    "backend.chat.injection_policy",
    "backend.chat.filler_gate",
    "backend.memory.serving",
    "backend.vault.session_paths",
}
_NOTE = "# Garden\n\n## Tomatoes\n\nThe tomatoes went in on the first of the month.\n"


def _passes(n: int = 40) -> list[ScriptedPass]:
    usage = UsageMetadata(prompt_tokens=120, completion_tokens=9, total_tokens=129)
    return [
        ScriptedPass(
            chunks=["Grand, thanks. ", "Quiet day on my end."], finish_reason="stop", usage=usage
        )
        for _ in range(n)
    ]


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def live(tmp_path: Path) -> dict[str, Path]:
    """A stand-in for the live vault and its sidecar, which a run may read but never write."""
    root = tmp_path / "live" / "mist-memory"
    shutil.copytree(_SEED_FIXTURE, root / "seed")
    (root / "sessions").mkdir()
    (root / "sessions" / "2026-11-01-garden.md").write_text(_NOTE, encoding="utf-8")
    db = tmp_path / "live" / "sidecar.db"
    index = VaultSidecarIndex(
        SidecarIndexConfig(enabled=True, db_path=str(db)), FakeEmbeddingGenerator()
    )
    index.initialize()
    index.upsert_file(str(root / "seed" / "mist.md"), "# MIST\n\nShe is curious.\n", 1, None)
    index.upsert_file(str(root / "sessions" / "2026-11-01-garden.md"), _NOTE, 1, None)
    index.upsert_file("notes/tea.md", "# Tea\n\nBarry's, strong.\n", 1, None)
    index.close()
    for suffix in ("-wal", "-shm"):
        Path(f"{db}{suffix}").unlink(missing_ok=True)
    return {"root": root, "db": db, "base": tmp_path}


def _run(live: dict[str, Path], *extra: str, provider: FakeStreamingLLMProvider) -> int:
    out = live["base"] / "out"
    args = runner.build_parser().parse_args(
        ["--vault", str(live["root"]), "--sidecar", str(live["db"]), "--source-root",
         str(live["root"]), "--out-dir", str(out), *extra]  # fmt: skip
    )
    return runner.run_eval(
        args,
        config=build_test_config(),
        llm_provider=provider,
        embedding_generator=FakeEmbeddingGenerator(),
    )


def _records(live: dict[str, Path]) -> list[dict]:
    text = (live["base"] / "out" / "turns.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


class TestImports:
    def test_no_harness_module_imports_a_withdrawn_or_late_module_at_module_level(self) -> None:
        # Every module in the package, since any of them is imported on `main`, where the
        # goal-only modules do not exist.
        modules = sorted(Path(runner.__file__).parent.glob("*.py"))
        assert Path(runner.__file__) in modules
        found: dict[str, set[str]] = {}
        for module in modules:
            tree = ast.parse(module.read_text(encoding="utf-8"))
            imported: set[str] = set()
            for node in tree.body:
                if isinstance(node, ast.Import):
                    imported |= {alias.name for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module)
                    imported |= {f"{node.module}.{alias.name}" for alias in node.names}
            if imported & _WITHDRAWN:
                found[module.name] = imported & _WITHDRAWN
        assert found == {}


class TestRun:
    def test_records_follow_the_contract(self, live: dict[str, Path]) -> None:
        provider = FakeStreamingLLMProvider(_passes())
        code = _run(live, "--label", "cand", "--conv", "S1", "--conv", "T1", provider=provider)
        assert code == 0
        records = _records(live)
        assert [(r["arm"], r["conv"], r["turn"]) for r in records] == [
            ("voice-cand", "S1", 0), ("voice-cand", "S1", 1), ("voice-cand", "S1", 2),
            ("typed-cand", "T1", 0), ("typed-cand", "T1", 1), ("typed-cand", "T1", 2),
        ]  # fmt: skip
        for record in records:
            assert set(record) == _RECORD_KEYS
            assert set(record["retrieval"]) == _RETRIEVAL_KEYS
            assert record["reply"] == "Grand, thanks. Quiet day on my end."
            assert record["error"] is None
            assert record["seed"] == 0
            assert record["markers"]["forced"] == 0
            assert record["usage"]["prompt_tokens"] == 120
            assert record["ttft_ms"] is not None and record["total_ms"] >= record["ttft_ms"]
        assert {r["channel"] for r in records} == {"voice", "text"}
        # The second turn's prompt carries the first turn as history.
        assert records[1]["retrieval"]["history_kept"] >= 2
        summary = json.loads((live["base"] / "out" / "summary.json").read_text(encoding="utf-8"))
        assert summary["arms"]["voice-cand"]["turns"] == 3
        meta = json.loads((live["base"] / "out" / "meta.json").read_text(encoding="utf-8"))
        assert meta["event_store"] == "off"
        assert meta["graph"] == "null"
        assert meta["sidecar"]["quick_check"] == "ok"

    def test_voice_turns_send_thinking_off_and_typed_turns_leave_it_unset(
        self, live: dict[str, Path]
    ) -> None:
        provider = FakeStreamingLLMProvider(_passes())
        _run(live, "--label", "cand", "--conv", "S2", "--conv", "T1", provider=provider)
        voice = [c for c in provider.calls if c.thinking is not None]
        assert len(voice) == 2  # S2 has two voice turns
        assert all(c.thinking.enabled is False for c in voice)
        assert len(provider.calls) == 5

    def test_the_source_sidecar_is_never_opened_in_place(
        self, live: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A read leaves the file's bytes alone and SQLite removes its `-wal` and `-shm` on
        # close, so only the connections themselves show an in-place open.
        opened: set[Path] = set()
        connect = sqlite3.connect

        def recording_connect(database, *args, **kwargs):
            name = str(database)
            if name.startswith("file:"):
                name = name[len("file:") :].split("?", 1)[0]
            if name and name != ":memory:":
                opened.add(Path(name).resolve())
            return connect(database, *args, **kwargs)

        monkeypatch.setattr(sqlite3, "connect", recording_connect)
        before = _file_digest(live["db"])
        _run(live, "--label", "cand", "--conv", "S1", provider=FakeStreamingLLMProvider(_passes()))
        assert opened, "the run opened no database, so the recorder saw nothing"
        given = {live["db"].resolve(), Path(f"{live['db']}-wal").resolve()}
        assert not opened & given
        assert _file_digest(live["db"]) == before
        assert not Path(f"{live['db']}-wal").exists()
        assert not Path(f"{live['db']}-shm").exists()

    def test_no_vault_path_in_any_record(self, live: dict[str, Path]) -> None:
        _run(live, "--label", "cand", "--conv", "K2", provider=FakeStreamingLLMProvider(_passes()))
        text = (live["base"] / "out" / "turns.jsonl").read_text(encoding="utf-8")
        assert str(live["base"]) not in text
        assert "garden" not in text

    def test_dry_run_builds_prompts_without_the_model(self, live: dict[str, Path], capsys) -> None:
        provider = FakeStreamingLLMProvider([])
        assert _run(live, "--conv", "S1", "--dry-run", provider=provider) == 0
        assert provider.calls == []
        lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if "prefix" in x]
        assert [(x["arm"], x["turn"]) for x in lines] == [("voice-after", t) for t in range(3)]
        assert all(x["prefix_chars"] > 0 and x["delta_message_chars"] > 0 for x in lines)
        meta = json.loads((live["base"] / "out" / "meta.json").read_text(encoding="utf-8"))
        assert meta["dry_run"] is True
        assert not (live["base"] / "out" / "turns.jsonl").exists()


class TestCapabilityHost:
    """The runner's silent host behind the merged handler's `CapabilityTurnPort`."""

    def test_every_pass_offers_the_knowledge_tools_and_no_capability_tool(
        self, live: dict[str, Path]
    ) -> None:
        tool = ToolCall(id="c1", name="query_knowledge_graph", arguments={"query": "tomatoes"})
        asks = ScriptedPass(tool_calls=[tool], finish_reason="tool_calls")
        provider = FakeStreamingLLMProvider([asks, *_passes()])
        code = _run(live, "--label", "cand", "--conv", "S1", "--conv", "T1", provider=provider)
        assert code == 0
        records = _records(live)
        assert [(r["conv"], r["turn"]) for r in records] == [
            ("S1", 0), ("S1", 1), ("S1", 2), ("T1", 0), ("T1", 1), ("T1", 2),
        ]  # fmt: skip
        assert all(r["error"] is None for r in records)
        # Six turns, seven passes: the first turn's tool call adds a pass that reads its result.
        assert len(provider.calls) == 7
        assert records[0]["tool_calls"] == ["query_knowledge_graph"]
        assert [m["tool_call_id"] for m in provider.calls[1].messages if m["role"] == "tool"] == [
            "c1"
        ]
        assert all(not r["tool_calls"] for r in records[1:])
        for request in provider.calls:
            assert request.tools == KNOWLEDGE_TOOL_SCHEMAS
        meta = json.loads((live["base"] / "out" / "meta.json").read_text(encoding="utf-8"))
        assert meta["capability_host"] == "silent"


class TestRewrite:
    def test_absolute_paths_move_to_the_copy_and_rows_keep_their_form(
        self, live: dict[str, Path], tmp_path: Path
    ) -> None:
        copy = tmp_path / "copy.db"
        shutil.copyfile(live["db"], copy)
        counts = runner.rewrite_sidecar_paths(copy, str(live["root"]), "/run/vault")
        assert counts == {"paths_rewritten": 2, "paths_relative": 1, "paths_outside_root": 0}
        with sqlite3.connect(copy) as conn:
            paths = {row[0] for row in conn.execute("SELECT DISTINCT path FROM vault_chunks")}
        assert paths == {
            "/run/vault/seed/mist.md",
            "/run/vault/sessions/2026-11-01-garden.md",
            "notes/tea.md",
        }
        assert runner.describe_path("/run/vault/seed/mist.md", "/run/vault") == {
            "folder": "seed",
            "path_form": "absolute",
            "dated": False,
        }
        assert runner.describe_path("/run/vault/sessions/2026-11-01-garden.md", "/run/vault") == {
            "folder": "sessions",
            "path_form": "absolute",
            "dated": True,
        }
        assert runner.describe_path("notes/tea.md", "/run/vault")["path_form"] == "relative"

    def test_a_path_outside_the_root_is_refused(self, live: dict[str, Path]) -> None:
        index = VaultSidecarIndex(
            SidecarIndexConfig(enabled=True, db_path=str(live["db"])), FakeEmbeddingGenerator()
        )
        index.initialize()
        index.upsert_file("/elsewhere/private.md", "# Elsewhere\n\nNot the vault.\n", 1, None)
        index.close()
        provider = FakeStreamingLLMProvider(_passes())
        assert _run(live, "--label", "cand", "--conv", "S1", provider=provider) == 2
        assert provider.calls == []


class TestRecall:
    def test_recall_questions_run_as_single_voice_turns(
        self, live: dict[str, Path], tmp_path: Path
    ) -> None:
        questions = tmp_path / "recall.json"
        rows = [
            {"qid": "c1", "kind": "content", "question": "What did I plant last month?"},
            {"qid": "d1", "kind": "recency", "question": "What did we talk about yesterday?"},
        ]
        questions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        clock_before = os.environ.get("MIST_FIXED_CLOCK")
        provider = FakeStreamingLLMProvider(_passes())
        code = _run(
            live, "--label", "main", "--recall", str(questions), "--today", "2026-11-20",
            provider=provider,
        )  # fmt: skip
        assert code == 0
        records = _records(live)
        assert [(r["arm"], r["seed"], r["conv"], r["turn"], r["channel"]) for r in records] == [
            ("voice-main", 0, "recall-c1", 0, "voice"),
            ("voice-main", 0, "recall-d1", 0, "voice"),
        ]
        assert {r["category"] for r in records} == {"recall"}
        meta = json.loads((live["base"] / "out" / "meta.json").read_text(encoding="utf-8"))
        assert meta["today"] == "2026-11-20"
        assert meta["recall_questions"] == 2
        assert os.environ.get("MIST_FIXED_CLOCK") == clock_before

    def test_a_bad_today_is_refused(self, live: dict[str, Path]) -> None:
        provider = FakeStreamingLLMProvider(_passes())
        assert _run(live, "--label", "main", "--today", "20 Nov", provider=provider) == 2


@dataclasses.dataclass
class _StyledConfig(KnowledgeConfig):
    """A config that carries the persona style, as one built where the styles exist does."""

    persona_style: str = "voice_guide"


def _with_role(config: KnowledgeConfig) -> KnowledgeConfig:
    """`config` with a conversation endpoint, as `MIST_LLM_CONVERSATION_URL` would set."""
    role = LLMEndpoint(base_url="http://role-host:8080", model="conversation-model")
    return dataclasses.replace(
        config, llm=dataclasses.replace(config.llm, roles={"conversation": role})
    )


class TestMain:
    """`main` wires the production edges the way the server does; the edges themselves are fakes."""

    @pytest.fixture()
    def edges(self, monkeypatch: pytest.MonkeyPatch) -> dict:
        import backend.chat.persona_register as persona_register
        import backend.factories as factories
        import backend.knowledge.embeddings as embeddings

        seen: dict = {}

        def build_llm_provider(config, role=None):
            seen.update(provider_config=config, role=role)
            return "provider"

        class _Persona:
            def prompt_line(self) -> str:
                return "register"

        def load(profiles_root, profile, **kwargs):
            seen["persona_kwargs"] = kwargs
            return _Persona()

        def run_eval(args, **kwargs):
            seen["run"] = kwargs
            return 0

        monkeypatch.setattr(factories, "build_llm_provider", build_llm_provider)
        monkeypatch.setattr(embeddings, "EmbeddingGenerator", lambda *a, **k: "embedder")
        monkeypatch.setattr(persona_register.PersonaRegister, "load", load)
        monkeypatch.setattr(runner, "run_eval", run_eval)
        return seen

    @staticmethod
    def _main(monkeypatch: pytest.MonkeyPatch, config, *extra: str) -> int:
        monkeypatch.setattr(runner.KnowledgeConfig, "from_env", lambda: config)
        return runner.main(
            ["--label", "x", "--vault", "v", "--sidecar", "s.db", "--out-dir", "o", *extra]
        )

    def test_an_explicit_server_wins_over_the_conversation_role(
        self, edges: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert (
            self._main(
                monkeypatch, _with_role(build_test_config()), "--server", "http://given:9000"
            )
            == 0
        )
        llm = edges["provider_config"].llm
        assert edges["role"] == "conversation"
        assert llm.endpoint("conversation") == LLMEndpoint(
            base_url="http://given:9000", model="conversation-model"
        )
        assert llm.base_url == "http://given:9000"

    def test_without_server_the_role_url_stands(
        self, edges: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert self._main(monkeypatch, _with_role(build_test_config())) == 0
        endpoint = edges["provider_config"].llm.endpoint("conversation")
        assert endpoint.base_url == "http://role-host:8080"

    def test_the_config_persona_style_reaches_the_register(
        self, edges: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = build_test_config()
        styled = _StyledConfig(
            **{f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init},
        )
        styled.persona_style = "voice_guide"
        assert self._main(monkeypatch, styled) == 0
        assert edges["persona_kwargs"] == {"style": "voice_guide"}
        assert edges["run"]["register_prompt"] == "register"

    def test_a_config_without_the_style_loads_the_register_without_one(
        self, edges: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = build_test_config()
        bare = SimpleNamespace(llm=base.llm, embedding=base.embedding)
        assert self._main(monkeypatch, bare) == 0
        assert edges["persona_kwargs"] == {}
