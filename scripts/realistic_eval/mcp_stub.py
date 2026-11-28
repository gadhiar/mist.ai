"""The stub MCP server: each Claude Code run's MIST tool surface, executed on a fresh world.

    python -m scripts.realistic_eval.mcp_stub --captures <dir> --root <home>
        [--life-facts <jsonl>] [--host 0.0.0.0] [--port 8770] [--embedder real|fake]
        [--log <path under the home>]

A Claude Code arm run (D8) reaches MIST's tools only through this server, at
`http://127.0.0.1:8770/mcp/<run key>`. It uses `mcp`'s low-level `Server` (constructor
callbacks `on_list_tools` and `on_call_tool`) over its streamable HTTP transport, and reads
the run key from the request context's HTTP request path.

Resolving a key. An unknown key is looked up at request time in the `cc-run/1` records under
the data home (`cc.parse.RunIndex`), so the server may start before or after `cc prepare`. The
key's capture is `<captures>/<case id>.json`, conditioned again with
`oracles.apply_condition`; its `pass1` entry's `llm_request` must hash to the record's
`request_sha256`, so the server serves exactly the request `cc prepare` laid out, or refuses.

`tools/list` returns that request's tool array: each tool's name, description and parameter
schema exactly as MIST's request holds them (the schema dict is passed as `input_schema`).
Claude Code adds the `mcp__mist__` prefix itself.

`tools/call` runs through `dispatch.open_dispatcher` on the key's own fixture world, built
from its capture at the key's first request, and built again on a new `initialize` for the key
(a retried run starts fresh). No two keys share a world.

Pins. `render.pinned` is process-wide and does not nest, while `cc_run` runs two keys at once.
The chosen design: one lock serialises every world operation (build, call, close) across keys,
and each operation runs inside `render.pinned(case instant, case seed)` with `uuid.uuid4`
switched to a generator that belongs to the key and continues where the key's last operation
stopped. A key's sequence of clock reads and ids is therefore the one a single pinned session
over the same calls gives (`open_dispatcher(..., pin=True)`), which `test_mcp_stub.py` checks
against a local pinned dispatch of the same calls. Between operations no pin is active, so the
HTTP transport never runs under another key's pins; the `mcp` server takes its session ids from
`from uuid import uuid4`, which the pin does not replace. The cost is that calls never overlap,
which fixture calls (milliseconds) make harmless. A process per key was the alternative; it
isolates pins by construction but costs a backend import per run key at startup.

Each call is logged as one JSON line under the home (`--log`, default `cc/stub/calls.jsonl`):
run key, attempt, sequence, tool, `args_sha256`, ok and error code, never argument or result
text. `ok` is false for an unknown tool, a tool error, or a capability outcome other than `ok`
or `pending_confirmation` (production's confirmation of a model call is the expected path).
The server prints counts only.

DNS-rebinding protection is on, admitting loopback hosts only: the server binds `0.0.0.0`
inside its container so Docker's published port reaches it, and the host publishes the port on
`127.0.0.1` alone.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import random
import re
import shutil
import sys
import tempfile
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.exceptions import MCPError
from starlette.applications import Starlette

from backend.errors import MistError
from backend.interfaces import EmbeddingProvider
from backend.knowledge.config import KnowledgeConfig
from backend.llm.models import ToolCall as LLMToolCall

from . import render
from .cc.parse import RunIndex, RunKeyError, args_sha256
from .dispatch import Dispatcher, ToolResult, open_dispatcher
from .fixture_world import case_now
from .oracles import OracleError, apply_condition
from .schema import RecordFileError, canonical_json, read_json, read_jsonl, sha256_hex

DEFAULT_HOST = "0.0.0.0"  # nosec B104 - inside its container; the host publishes 127.0.0.1 only
DEFAULT_PORT = 8770
DEFAULT_LOG = "cc/stub/calls.jsonl"
MCP_PATH = "/mcp/{run_key}"
SERVER_NAME = "mist"
OK_STATUSES = ("ok", "pending_confirmation")
LOOPBACK_SECURITY = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"],
    allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"],
)
_KEY_PATH = re.compile(r"^/mcp/([^/]+)/?$")
_NOT_FOUND = "Tool not found:"
_TOOL_ERROR = "Tool error:"


class StubError(MistError):
    """A run key the stub cannot serve; the message names the key and the reason only."""


@dataclass(frozen=True, slots=True)
class RunSpec:
    """What one run key serves: its conditioned capture and pass-1 tool array."""

    run_key: str
    capture: Mapping
    tools: tuple[Mapping, ...]


@dataclass
class _KeyWorld:
    """One key's open world, its pins and its attempt."""

    spec: RunSpec
    attempt: int
    stack: contextlib.AsyncExitStack
    workdir: Path
    rng: random.Random
    seed: int
    now: Any
    dispatcher: Dispatcher | None = None
    seq: int = 0


@dataclass
class StubState:
    """Run specs and worlds by key; every world operation holds `lock`."""

    captures: Path
    root: Path
    embedder: EmbeddingProvider
    life_facts: Sequence[Mapping] | None = None
    base_config: KnowledgeConfig | None = None
    capability_env: Mapping[str, str] | None = None
    log_path: Path | None = None
    scratch: Path | None = None
    counts: Counter = field(default_factory=Counter)
    _index: RunIndex | None = None
    _specs: dict[str, RunSpec] = field(default_factory=dict)
    _worlds: dict[str, _KeyWorld] = field(default_factory=dict)
    _attempts: Counter = field(default_factory=Counter)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    # ----------------------------------------------------------------- specs

    def spec(self, key: str) -> RunSpec:
        """The key's run spec, resolved from the records under the home on first use.

        Raises:
            StubError: No record holds the key, the key is ambiguous, the capture is missing,
                the condition cannot be applied, or the request no longer hashes to the
                record's `request_sha256`.
        """
        found = self._specs.get(key)
        if found is not None:
            return found
        if self._index is None:
            self._index = RunIndex(self.root)
        try:
            record = self._index.get(key)
        except RunKeyError as exc:
            raise StubError(str(exc)) from None
        if record is None or record.get("kind") != "arm":
            raise StubError(f"{key}: no arm run under the data home holds this key")
        try:
            capture = read_json(self.captures / f"{record['case_id']}.json")
            conditioned = apply_condition(capture, record["condition"], life_facts=self.life_facts)
        except (RecordFileError, OracleError, KeyError, TypeError):
            raise StubError(f"{key}: the capture cannot be read or conditioned") from None
        entry = next((e for e in conditioned["requests"] if e["site"] == render.SITE_PASS1), None)
        if entry is None or sha256_hex(entry["llm_request"]) != record.get("request_sha256"):
            raise StubError(f"{key}: the conditioned pass-1 request differs from the prepared one")
        tools = tuple(entry["llm_request"].get("tools") or ())
        spec = RunSpec(run_key=key, capture=conditioned, tools=tools)
        self._specs[key] = spec
        return spec

    def tools(self, key: str) -> list[types.Tool]:
        """The key's tools as MCP tools, schemas passed through as the request holds them."""
        return [
            types.Tool(
                name=tool["function"]["name"],
                description=tool["function"].get("description"),
                input_schema=tool["function"].get("parameters") or {"type": "object"},
            )
            for tool in self.spec(key).tools
        ]

    # ----------------------------------------------------------------- worlds

    @contextlib.contextmanager
    def _pins(self, world: _KeyWorld) -> Iterator[None]:
        """`render.pinned` for the key, with ids drawn from the key's own continuing generator."""
        with render.pinned(world.now, world.seed):
            pinned_uuid4 = uuid.uuid4
            uuid.uuid4 = lambda: uuid.UUID(int=world.rng.getrandbits(128), version=4)
            try:
                yield
            finally:
                uuid.uuid4 = pinned_uuid4

    async def _open(self, key: str) -> _KeyWorld:
        spec = self.spec(key)
        case = spec.capture["case"]
        self._attempts[key] += 1
        seed = render.case_seed(case)
        workdir = Path(tempfile.mkdtemp(prefix="mist-stub-", dir=self.scratch))
        world = _KeyWorld(
            spec=spec,
            attempt=self._attempts[key],
            stack=contextlib.AsyncExitStack(),
            workdir=workdir,
            rng=random.Random(seed),
            seed=seed,
            now=case_now(case),
        )
        with self._pins(world):
            world.dispatcher = await world.stack.enter_async_context(
                open_dispatcher(
                    spec.capture,
                    embedder=self.embedder,
                    workdir=workdir / "world",
                    base_config=self.base_config,
                    capability_env=self.capability_env,
                    pin=False,
                )
            )
        self._worlds[key] = world
        self.counts["worlds"] += 1
        return world

    async def _close(self, world: _KeyWorld) -> None:
        with self._pins(world):
            await world.stack.aclose()
        shutil.rmtree(world.workdir, ignore_errors=True)

    async def restart(self, key: str) -> None:
        """A new `initialize` for `key`: close its world, if any, and build a fresh one."""
        async with self._lock:
            old = self._worlds.pop(key, None)
            if old is not None:
                await self._close(old)
                self.counts["retries"] += 1
            await self._open(key)

    async def world(self, key: str) -> _KeyWorld:
        """The key's open world, built now if this is the key's first request."""
        async with self._lock:
            return self._worlds.get(key) or await self._open(key)

    async def call(self, key: str, name: str, arguments: Mapping | None) -> tuple[str, bool]:
        """Run one call on the key's world; return the text the model reads and whether it ran."""
        async with self._lock:
            world = self._worlds.get(key) or await self._open(key)
            world.seq += 1
            tool_call = LLMToolCall(
                id=f"call-{world.seq}", name=name, arguments=dict(arguments or {})
            )
            assert world.dispatcher is not None
            with self._pins(world):
                (result,) = await world.dispatcher.run([tool_call])
            ok, code = outcome(result)
            self._log(world, name, arguments, ok, code)
        self.counts["calls"] += 1
        self.counts["ok" if ok else "failed"] += 1
        return result.content, ok

    def _log(
        self, world: _KeyWorld, name: str, arguments: Mapping | None, ok: bool, code: str | None
    ) -> None:
        if self.log_path is None:
            return
        line = {
            "run_key": world.spec.run_key,
            "attempt": world.attempt,
            "seq": world.seq,
            "tool": name,
            "args_sha256": args_sha256(dict(arguments or {})),
            "ok": ok,
            "error_code": code,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(canonical_json(line) + "\n")

    def world_of(self, key: str) -> _KeyWorld | None:
        """The key's open world, for inspection; None before its first request."""
        return self._worlds.get(key)

    async def aclose(self) -> None:
        """Close every open world."""
        async with self._lock:
            worlds, self._worlds = list(self._worlds.values()), {}
            for world in worlds:
                await self._close(world)

    def summary(self) -> str:
        """Counts only, the one line the server prints."""
        names = ("worlds", "retries", "calls", "ok", "failed", "refused_keys")
        return ", ".join(f"{name} {self.counts[name]}" for name in names)


def outcome(result: ToolResult) -> tuple[bool, str | None]:
    """(ok, error code) of one executed call."""
    if result.kind == "capability" and result.record is not None:
        status = result.record.outcome.status
        return (True, None) if status in OK_STATUSES else (False, status)
    if result.content.startswith(_NOT_FOUND):
        return False, "tool_not_found"
    if result.content.startswith(_TOOL_ERROR):
        return False, "tool_error"
    return True, None


# --------------------------------------------------------------------------- server


def run_key_of(ctx: Any) -> str:
    """The run key in the HTTP request path of a request context.

    Raises:
        MCPError: The request carries no `/mcp/<run key>` path.
    """
    request = getattr(ctx, "request", None)
    path = getattr(getattr(request, "url", None), "path", None)
    match = _KEY_PATH.match(path or "")
    if match is None:
        raise MCPError(code=types.INVALID_PARAMS, message="the URL names no run key")
    return match.group(1)


def build_server(state: StubState) -> Server:
    """The low-level MCP server over `state`."""

    def refuse(key: str, exc: StubError) -> MCPError:
        state.counts["refused_keys"] += 1
        return MCPError(code=types.INVALID_PARAMS, message=str(exc))

    async def on_list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        key = run_key_of(ctx)
        try:
            await state.world(key)
            return types.ListToolsResult(tools=state.tools(key))
        except StubError as exc:
            raise refuse(key, exc) from None

    async def on_call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        key = run_key_of(ctx)
        try:
            text, ok = await state.call(key, params.name, params.arguments)
        except StubError as exc:
            raise refuse(key, exc) from None
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text)], is_error=not ok
        )

    async def on_initialize(ctx: Any, call_next: Any) -> Any:
        if ctx.method == "initialize":
            key = run_key_of(ctx)
            try:
                await state.restart(key)
            except StubError as exc:
                raise refuse(key, exc) from None
        return await call_next(ctx)

    server = Server(
        SERVER_NAME, version="1", on_list_tools=on_list_tools, on_call_tool=on_call_tool
    )
    server.middleware.append(on_initialize)
    return server


def build_app(state: StubState) -> Starlette:
    """The ASGI app: one route, `/mcp/{run_key}`, loopback hosts only."""
    return build_server(state).streamable_http_app(
        streamable_http_path=MCP_PATH, transport_security=LOOPBACK_SECURITY
    )


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.mcp_stub",
        description="Serve each Claude Code run's MIST tools on a fresh fixture world.",
    )
    parser.add_argument("--captures", required=True, type=Path, help="rec-capture/1 directory")
    parser.add_argument("--root", required=True, type=Path, help="the data home")
    parser.add_argument("--life-facts", type=Path, default=None, help="approved rec-life/1 sheet")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--embedder", choices=("real", "fake"), default="real")
    parser.add_argument("--log", default=DEFAULT_LOG, help="call log, relative to --root")
    return parser


def _embedder(kind: str) -> EmbeddingProvider:
    from .capture import _embedder as capture_embedder

    return capture_embedder(kind)


async def serve(state: StubState, host: str, port: int) -> None:
    """Serve until stopped, then close every world and print the counts."""
    import uvicorn

    config = uvicorn.Config(build_app(state), host=host, port=port, log_level="warning")
    try:
        await uvicorn.Server(config).serve()
    finally:
        await state.aclose()
        print(state.summary())


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2
    root = args.root.resolve()
    log = (root / args.log).resolve()
    if not root.is_dir() or not args.captures.is_dir() or not log.is_relative_to(root):
        print("--root and --captures must be directories, and --log under --root", file=sys.stderr)
        return 2
    try:
        life_facts = read_jsonl(args.life_facts) if args.life_facts is not None else None
    except RecordFileError:
        print("--life-facts cannot be read", file=sys.stderr)
        return 2
    state = StubState(
        captures=args.captures,
        root=root,
        embedder=_embedder(args.embedder),
        life_facts=life_facts,
        log_path=log,
    )
    print(f"serving run keys under {MCP_PATH} on port {args.port}")
    asyncio.run(serve(state, args.host, args.port))
    return 0


if __name__ == "__main__":
    sys.exit(main())
