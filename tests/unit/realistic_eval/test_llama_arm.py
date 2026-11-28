"""The llama-server arm replays frozen requests through production's provider chain, timed.

Every request goes to `FakeLlamaServer`, an OpenAI-compatible chat-completions server on the
loopback interface, run on its own thread so the CLI's own event loop can reach it too. It
streams server-sent events as llama-server does: content, reasoning and tool-call deltas
split across chunks, a final usage-only chunk with no choices, and llama-server's
`timings.cache_n`. Captures come from T2's renderer over the synthetic cases, once per module,
with the fake embedder, as `test_oracles.py` builds them.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import socket
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import pytest
import yaml

from backend.llm.adaptive_thinking import AdaptiveThinkingProvider
from backend.llm.llama_server_provider import LlamaServerProvider
from backend.llm.models import LLMRequest
from scripts.realistic_eval import contract, loop, render
from scripts.realistic_eval.arms import llama_arm
from scripts.realistic_eval.schema import canonical_json, sha256_hex
from tests.mocks.config import build_test_config
from tests.unit.realistic_eval.conftest import FIXTURES_DIR, SYNTHETIC_CASES, _load_jsonl
from tests.unit.realistic_eval.test_render import RENDER_COMMIT, case_by_id, embedder, write_inputs

REPO = Path(__file__).resolve().parents[3]
ARMS_EXAMPLE = REPO / "scripts" / "realistic_eval" / "arms.example.json"
COMPOSE = REPO / "deploy" / "daily" / "compose.yml"

TYPED = "F10-g01.r2"
VOICE = "F11-g01.r1"
LIGHTS_DECODER = "lights-decoder"
FAST_PATH = "F1-g01.r1"
FAKE_MODEL_ID = "fake-gemma-4"

# --------------------------------------------------------------------------- the fake server


Event = tuple[float, dict | str]
"""A delay in seconds before the event, then a chunk object (sent as JSON) or a raw string."""


def chunk(delta: Mapping | None = None, *, finish: str | None = None, **extra) -> dict:
    """One `chat.completion.chunk` with a single choice."""
    return {
        "id": "chatcmpl-fake",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": FAKE_MODEL_ID,
        "choices": [{"index": 0, "delta": dict(delta or {}), "finish_reason": finish}],
        **extra,
    }


def usage_chunk(prompt: int, completion: int, cache_n: int | None) -> dict:
    """The final usage-only chunk llama-server sends under `stream_options.include_usage`."""
    body: dict = {
        "id": "chatcmpl-fake",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": FAKE_MODEL_ID,
        "choices": [],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    }
    if cache_n is not None:
        body["timings"] = {"cache_n": cache_n, "prompt_n": prompt - cache_n}
    return body


def text_reply(
    text: str, *, reasoning: str = "", delay: float = 0.0, usage=(40, 3, 30)
) -> list[Event]:
    events: list[Event] = []
    if reasoning:
        events.append((delay, chunk({"role": "assistant", "reasoning_content": reasoning})))
        delay = 0.0
    half = max(1, len(text) // 2)
    events.append((delay, chunk({"role": "assistant", "content": text[:half]})))
    if text[half:]:
        events.append((0.0, chunk({"content": text[half:]})))
    events.append((0.0, chunk(finish="stop")))
    events.append((0.0, usage_chunk(*usage)))
    return events


def calls_reply(
    calls: Iterable[tuple[str, str, str]],
    *,
    reasoning: str = "",
    reasoning_delay: float = 0.0,
    tool_delay: float = 0.0,
    end_delay: float = 0.0,
    usage=(50, 9, 45),
) -> list[Event]:
    """Tool calls as llama-server streams them: id and name first, then arguments in pieces."""
    events: list[Event] = []
    if reasoning:
        events.append(
            (reasoning_delay, chunk({"role": "assistant", "reasoning_content": reasoning}))
        )
    first = True
    for index, (call_id, name, arguments) in enumerate(calls):
        head = {"index": index, "id": call_id, "type": "function", "function": {"name": name}}
        delta = {"tool_calls": [{**head, "function": {"name": name, "arguments": ""}}]}
        if first:
            delta["role"] = "assistant"
        events.append((tool_delay if first else 0.0, chunk(delta)))
        first = False
        cut = max(1, len(arguments) // 2)
        for piece in (arguments[:cut], arguments[cut:]):
            if piece:
                tail = {"index": index, "function": {"arguments": piece}}
                events.append((0.0, chunk({"tool_calls": [tail]})))
    events.append((end_delay, chunk(finish="tool_calls")))
    events.append((0.0, usage_chunk(*usage)))
    return events


Responder = Callable[[dict], list[Event] | int]


class FakeLlamaServer:
    """A loopback OpenAI-compatible server: scripted replies first, then the responder.

    `requests` holds every request body as parsed JSON, in arrival order. A reply that is an
    int is sent as that HTTP status with a JSON error body.
    """

    def __init__(self, responder: Responder | None = None) -> None:
        self.requests: list[dict] = []
        self.paths: list[str] = []
        self.scripts: deque[list[Event] | int] = deque()
        self.responder = responder
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._server: asyncio.base_events.Server | None = None
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def push(self, *replies: list[Event] | int) -> None:
        self.scripts.extend(replies)

    def start(self) -> FakeLlamaServer:
        self._thread.start()
        assert self._ready.wait(10), "the fake server did not start"
        return self

    def stop(self) -> None:
        async def shutdown() -> None:
            assert self._server is not None
            self._server.close()
            await self._server.wait_closed()

        asyncio.run_coroutine_threadsafe(shutdown(), self._loop).result(10)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(10)

    def _serve(self) -> None:
        asyncio.set_event_loop(self._loop)

        async def boot() -> None:
            self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
            sock: socket.socket = self._server.sockets[0]
            self.port = sock.getsockname()[1]
            self._ready.set()

        self._loop.run_until_complete(boot())
        self._loop.run_forever()
        self._loop.close()

    def _reply_for(self, body: dict) -> list[Event] | int:
        if self.scripts:
            return self.scripts.popleft()
        if self.responder is None:
            return 500
        return self.responder(body)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode("latin-1").split("\r\n")
            path = lines[0].split(" ")[1]
            length = 0
            for line in lines[1:]:
                name, _, value = line.partition(":")
                if name.strip().lower() == "content-length":
                    length = int(value.strip())
            body = json.loads(await reader.readexactly(length)) if length else {}
            self.paths.append(path)
            self.requests.append(body)
            reply = self._reply_for(body)
            if isinstance(reply, int):
                payload = json.dumps({"error": {"message": "scripted failure"}}).encode()
                writer.write(
                    f"HTTP/1.1 {reply} Error\r\ncontent-type: application/json\r\n"
                    f"content-length: {len(payload)}\r\nconnection: close\r\n\r\n".encode()
                    + payload
                )
                await writer.drain()
                return
            writer.write(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
                b"cache-control: no-cache\r\nconnection: close\r\n\r\n"
            )
            await writer.drain()
            for delay, event in reply:
                if delay:
                    await asyncio.sleep(delay)
                data = event if isinstance(event, str) else json.dumps(event)
                writer.write(f"data: {data}\n\n".encode())
                await writer.drain()
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()


def wire_site(body: Mapping) -> str:
    """The site a wire request belongs to, read the way `render.site_of` reads a request."""
    if "response_format" in body:
        return "decoder"
    return "pass1" if body.get("tools") else "pass2"


def gold_responder(case: Mapping) -> Responder:
    """Answer each request with the case's gold, as the renderer's recorder did."""
    gold = render.GoldResponder(case)

    def respond(body: dict) -> list[Event]:
        schema = (body.get("response_format") or {}).get("json_schema", {}).get("schema")
        request = LLMRequest(
            messages=body["messages"], tools=body.get("tools"), response_schema=schema
        )
        site = render.site_of(request)
        answer = gold(site, request)
        if answer.tool_calls:
            return calls_reply(
                (call.id, call.name, json.dumps(call.arguments)) for call in answer.tool_calls
            )
        return text_reply(answer.content or "")

    return respond


@pytest.fixture
def server():
    fake = FakeLlamaServer().start()
    try:
        yield fake
    finally:
        fake.stop()


def arm_config(base_url: str, **overrides) -> llama_arm.ArmConfig:
    """An arm sending what the test config's captures sent (`model` is the capture's)."""
    fields = {
        "name": "A-test",
        "base_url": base_url,
        "model": build_test_config().llm.model,
        "model_file": "unsloth/test-model.gguf",
        "image": "ghcr.io/ggml-org/llama.cpp:server-cuda-test",
        "server_args": ("--ctx-size", "32768"),
        "tool_thinking_budget_tokens": build_test_config().llm.tool_thinking_budget_tokens,
    }
    fields.update(overrides)
    return llama_arm.ArmConfig(**fields)


# --------------------------------------------------------------------------- captures


def capture_all(tmp_root: Path) -> dict[str, dict]:
    """Synthetic captures: every case, plus a lights turn the keyword router sends to the decoder."""
    cases = _load_jsonl(SYNTHETIC_CASES)
    inputs = write_inputs(tmp_root / "inputs", FIXTURES_DIR)
    jobs: list[tuple[str, dict]] = [(c["case_id"], c) for c in cases]
    lights = case_by_id(cases, "F1-g01.r2")
    lights["case_id"] = LIGHTS_DECODER
    lights["turn"] = "Could you make the kitchen lights dimmer?"
    lights["gold"]["calls"] = [
        {"name": "lights.adjust", "arguments": {"target": "kitchen", "brightness_pct": 40}}
    ]
    jobs.append((LIGHTS_DECODER, lights))

    async def run() -> dict[str, dict]:
        out = {}
        for index, (key, case) in enumerate(jobs):
            out[key] = await render.capture_case(
                case,
                render.load_memory(inputs, case),
                embedder=embedder(),
                render_commit=RENDER_COMMIT,
                workdir=tmp_root / f"w{index}",
                base_config=build_test_config(),
            )
        return out

    event_loop = asyncio.new_event_loop()
    try:
        return event_loop.run_until_complete(run())
    finally:
        event_loop.close()


@pytest.fixture(scope="module")
def captures(tmp_path_factory) -> dict[str, dict]:
    return capture_all(tmp_path_factory.mktemp("arm-captures"))


def continuation() -> loop.Continuation:
    return loop.Continuation(embedder=embedder(), base_config=build_test_config())


async def replay(
    capture: Mapping,
    base_url: str,
    *,
    condition: str = "C0",
    sampling: str = "production",
    sample: int = 0,
    **arm_overrides,
) -> list[dict]:
    from scripts.realistic_eval import oracles

    arm = llama_arm.build_arm(arm_config(base_url, **arm_overrides))
    try:
        return await loop.run_key(
            arm,
            capture,
            oracles.apply_condition(capture, condition),
            condition=condition,
            sample=sample,
            sampling=sampling,
            continuation=continuation(),
        )
    finally:
        await arm.aclose()


def _request(capture: Mapping, site: str) -> dict:
    (found,) = (r for r in capture["requests"] if r["site"] == site)
    return found


def _merged(kwargs: Mapping) -> dict:
    """The HTTP body the OpenAI client sends for `kwargs`: `extra_body` merged at the top."""
    body = {k: v for k, v in kwargs.items() if k != "extra_body"}
    body.update(kwargs.get("extra_body") or {})
    return body


# --------------------------------------------------------------------------- arm config


def test_arms_example_holds_the_three_local_arms():
    arms = llama_arm.load_arms(ARMS_EXAMPLE)
    assert list(arms) == ["A-E4B", "A-12B", "A-31B"]
    assert arms["A-E4B"].model_file == "unsloth/gemma-4-E4B-it-Q5_K_M.gguf"
    assert "UD-Q4_K_XL" in arms["A-12B"].model_file and "12b" in arms["A-12B"].model_file
    assert "qat-UD-Q4_K_XL" in arms["A-31B"].model_file and "31B" in arms["A-31B"].model_file
    for arm in arms.values():
        assert arm.base_url.startswith("http://")
        assert not Path(arm.model_file).is_absolute() and ".." not in arm.model_file
        assert arm.image == arms["A-E4B"].image
    # The 31B arm offloads layers to the CPU; its latency is not representative (D7).
    offload = arms["A-31B"].server_args
    assert int(offload[offload.index("--n-gpu-layers") + 1]) < 999
    assert arms["A-31B"].latency_representative is False
    assert arms["A-E4B"].latency_representative is True


_ENV_FLAGS = {
    "LLAMA_ARG_N_GPU_LAYERS": "--n-gpu-layers",
    "LLAMA_ARG_CTX_SIZE": "--ctx-size",
    "LLAMA_ARG_FLASH_ATTN": "--flash-attn",
    "LLAMA_ARG_THREADS": "--threads",
    "LLAMA_ARG_THREADS_BATCH": "--threads-batch",
    "LLAMA_ARG_BATCH_SIZE": "--batch-size",
    "LLAMA_ARG_UBATCH_SIZE": "--ubatch-size",
    "LLAMA_ARG_N_PARALLEL": "--parallel",
    "LLAMA_ARG_CACHE_TYPE_K": "--cache-type-k",
    "LLAMA_ARG_CACHE_TYPE_V": "--cache-type-v",
}
_ENV_SWITCHES = {"LLAMA_ARG_METRICS": "--metrics", "LLAMA_ARG_JINJA": "--jinja"}


def _resolve(value: str) -> str:
    """Each `${NAME:-default}` to its default, as compose resolves it with the variable unset."""
    return re.sub(r"\$\{[A-Z_]+:-([^}]*)\}", r"\1", value)


def test_e4b_arm_carries_productions_llama_server_flags():
    service = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]["mist-llm"]
    arm = llama_arm.load_arms(ARMS_EXAMPLE)["A-E4B"]
    args = list(arm.server_args)
    assert arm.image == service["image"]
    env = dict(item.split("=", 1) for item in service["environment"])
    assert arm.model_file == _resolve(env["LLAMA_ARG_MODEL"]).removeprefix("/models/")
    for name, flag in _ENV_FLAGS.items():
        assert args[args.index(flag) + 1] == _resolve(env[name]), flag
    for name, flag in _ENV_SWITCHES.items():
        assert env[name] == "1" and flag in args
    command = [_resolve(str(token)) for token in service["command"]]
    position = args.index(command[0])
    assert args[position : position + len(command)] == command
    for other in ("A-12B", "A-31B"):
        tail = list(llama_arm.load_arms(ARMS_EXAMPLE)[other].server_args)
        assert command[0] in tail and tail[tail.index(command[0]) :][: len(command)] == command


def test_a_single_arm_file_loads_and_a_bad_one_names_the_field(tmp_path):
    single = tmp_path / "arm.json"
    single.write_text(
        json.dumps(
            {
                "name": "A-x",
                "base_url": "http://127.0.0.1:8080",
                "model": "m",
                "model_file": "unsloth/m.gguf",
                "image": "img",
                "server_args": ["--ctx-size", "32768"],
            }
        ),
        encoding="utf-8",
    )
    (arm,) = llama_arm.load_arms(single).values()
    assert arm.tool_thinking_budget_tokens == 1024 and arm.latency_representative is True
    bad = tmp_path / "bad.json"
    ftp = {**json.loads(single.read_text(encoding="utf-8")), "base_url": "ftp://x"}
    bad.write_text(json.dumps(ftp), encoding="utf-8")
    with pytest.raises(llama_arm.ArmConfigError, match="base_url"):
        llama_arm.load_arms(bad)
    bad.write_text(json.dumps({"name": "A-x"}), encoding="utf-8")
    with pytest.raises(llama_arm.ArmConfigError, match="missing base_url"):
        llama_arm.load_arms(bad)
    absolute = json.loads(single.read_text(encoding="utf-8"))
    absolute["model_file"] = "/models/m.gguf"
    bad.write_text(json.dumps(absolute), encoding="utf-8")
    with pytest.raises(llama_arm.ArmConfigError, match="model_file"):
        llama_arm.load_arms(bad)


def test_the_provider_chain_is_productions():
    """`AdaptiveThinkingProvider` around `LlamaServerProvider`, as `build_llm_provider` wraps."""
    arm = llama_arm.build_arm(arm_config("http://127.0.0.1:9"))
    assert isinstance(arm.provider, AdaptiveThinkingProvider)
    assert arm.provider.inner is arm.wire
    assert isinstance(arm.wire, LlamaServerProvider)
    assert arm.provider._budget_tokens == build_test_config().llm.tool_thinking_budget_tokens
    unwrapped = llama_arm.build_arm(arm_config("http://x", tool_thinking_budget_tokens=None))
    assert unwrapped.provider is unwrapped.wire


def test_the_client_seam_the_timer_replaces_is_where_the_provider_calls():
    """The timer replaces `_async_client`; a rename in the provider must fail here."""
    source = LlamaServerProvider.generate.__code__.co_names
    assert "_async_client" in source and "create" in source


# --------------------------------------------------------------------------- C0 fidelity


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [TYPED, VOICE, LIGHTS_DECODER])
async def test_c0_replay_puts_the_captured_kwargs_on_the_wire_at_every_site(captures, server, key):
    capture = captures[key]
    server.responder = gold_responder(capture["case"])
    rows = await replay(capture, server.base_url)

    captured_sites = [r["site"] for r in capture["requests"]]
    assert captured_sites, key
    replayed = [row["site"] for row in rows]
    expected = [{"pass2_gold": "pass2"}.get(site, site) for site in captured_sites]
    assert replayed == expected
    for entry, body in zip(capture["requests"], server.requests, strict=True):
        assert wire_site(body) == {"pass2_gold": "pass2"}.get(entry["site"], entry["site"])
        assert canonical_json(body) == canonical_json(_merged(entry["kwargs"]))
    for row, entry in zip(rows, capture["requests"], strict=True):
        assert row["error"] is None
        assert row["wire_sha256"][0] == sha256_hex(entry["kwargs"])


@pytest.mark.asyncio
async def test_sampling_greedy_zeroes_temperature_and_production_keeps_the_capture(
    captures, server
):
    capture = captures[TYPED]
    pass1 = _request(capture, "pass1")["llm_request"]
    # What production sends: chat at `conversation_temperature` 0.7 and top_p 0.9.
    assert (pass1["temperature"], pass1["top_p"]) == (0.7, 0.9)
    decoder = _request(captures[LIGHTS_DECODER], "decoder")["llm_request"]
    assert (decoder["temperature"], decoder["top_p"]) == (0.0, 0.9)

    server.responder = gold_responder(capture["case"])
    await replay(capture, server.base_url, sampling="greedy")
    assert [b["temperature"] for b in server.requests] == [0.0, 0.0]
    assert [b["top_p"] for b in server.requests] == [0.9, 0.9]
    server.requests.clear()
    await replay(capture, server.base_url, sampling="production")
    assert [b["temperature"] for b in server.requests] == [0.7, 0.7]


# --------------------------------------------------------------------------- latency


@pytest.mark.asyncio
async def test_latency_comes_from_chunk_arrival_usage_and_cache_n(captures, server):
    capture = captures[TYPED]
    calls = [
        (f"call_gold_{i}", c["name"], json.dumps(c["arguments"]))
        for i, c in enumerate(capture["case"]["gold"]["calls"], start=1)
    ]
    server.push(
        calls_reply(
            calls,
            reasoning="thinking",
            reasoning_delay=0.05,
            tool_delay=0.08,
            end_delay=0.05,
            usage=(120, 17, 96),
        ),
        text_reply("Done.", delay=0.04, usage=(150, 4, 140)),
    )
    started = time.perf_counter()
    rows = await replay(capture, server.base_url)
    elapsed_ms = (time.perf_counter() - started) * 1000
    pass1, pass2 = rows
    latency = pass1["latency"]
    assert 45 <= latency["ttft_ms"] < latency["first_tool_ms"] < latency["total_ms"] < elapsed_ms
    assert latency["first_tool_ms"] - latency["ttft_ms"] >= 70
    assert latency["total_ms"] - latency["first_tool_ms"] >= 45
    assert latency["first_content_ms"] is None
    assert (latency["prompt_tokens"], latency["completion_tokens"]) == (120, 17)
    assert latency["cached_tokens"] == 96
    assert latency["attempts"] == 1
    assert pass1["output"]["reasoning_present"] is True
    assert pass1["models_seen"] == [FAKE_MODEL_ID]

    reply = pass2["latency"]
    assert reply["first_tool_ms"] is None
    assert 35 <= reply["ttft_ms"] == reply["first_content_ms"] <= reply["total_ms"]
    assert (reply["prompt_tokens"], reply["completion_tokens"], reply["cached_tokens"]) == (
        150,
        4,
        140,
    )
    assert pass2["output"]["content"] == "Done."
    assert pass2["output"]["reasoning_present"] is False


# --------------------------------------------------------------------------- retry


def _gold_calls(capture: Mapping) -> list[tuple[str, str, str]]:
    return [
        (f"call_gold_{i}", c["name"], json.dumps(c["arguments"]))
        for i, c in enumerate(capture["case"]["gold"]["calls"], start=1)
    ]


@pytest.mark.asyncio
async def test_a_malformed_first_round_is_retried_unbudgeted_as_production_retries(
    captures, server
):
    capture = captures[TYPED]
    (call_id, name, _arguments), *_ = _gold_calls(capture)
    server.push(
        calls_reply([(call_id, name, '{"query": "Lena')], usage=(100, 8, 0)),
        calls_reply(_gold_calls(capture), usage=(100, 12, 90)),
        text_reply("Lena's birthday is June 4."),
    )
    rows = await replay(capture, server.base_url)

    budget = build_test_config().llm.tool_thinking_budget_tokens
    first, retry, reply = server.requests
    assert first["reasoning_budget_tokens"] == budget
    assert "reasoning_budget_tokens" not in retry
    assert canonical_json(first) == canonical_json(_merged(_request(capture, "pass1")["kwargs"]))

    pass1, pass2 = rows
    assert pass1["latency"]["attempts"] == 2
    assert pass1["latency"]["prompt_tokens"] == 200
    assert pass1["latency"]["completion_tokens"] == 20
    assert pass1["latency"]["cached_tokens"] == 90
    assert len(pass1["wire_sha256"]) == 2
    assert [c["name"] for c in pass1["output"]["tool_calls"]] == [
        c[1] for c in _gold_calls(capture)
    ]
    assert pass2["site"] == "pass2" and pass2["error"] is None
    assert "tools" not in reply


@pytest.mark.asyncio
async def test_a_malformed_round_production_does_not_recover_keeps_the_raw_arguments(
    captures, server
):
    capture = captures[TYPED]
    (call_id, name, _arguments), *_ = _gold_calls(capture)
    broken = [(call_id, name, '{"query": "Lena')]
    server.push(calls_reply(broken), calls_reply(broken))
    rows = await replay(capture, server.base_url)

    (pass1,) = rows
    assert len(server.requests) == 2
    assert pass1["error"] is None
    assert pass1["output"]["tool_calls"] == [
        {"id": call_id, "name": name, "arguments": '{"query": "Lena'}
    ]
    offered = frozenset(t["function"]["name"] for t in server.requests[0]["tools"])
    assert contract.malformed_unrecovered(pass1["output"], offered)


@pytest.mark.asyncio
async def test_an_unreachable_server_records_the_error_class_and_no_text(captures):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    rows = await replay(captures[TYPED], f"http://127.0.0.1:{port}")
    (pass1,) = rows
    assert pass1["output"] is None
    assert pass1["error"] == "APIConnectionError"
    assert pass1["latency"]["ttft_ms"] is None and pass1["latency"]["total_ms"] >= 0


@pytest.mark.asyncio
async def test_send_returns_the_final_calls_for_the_continuation(server):
    arm = llama_arm.build_arm(arm_config(server.base_url))
    server.push(calls_reply([("c1", "query_vault", '{"query": "x"}')]))
    request = LLMRequest(
        messages=[{"role": "user", "content": "u"}],
        tools=[{"type": "function", "function": {"name": "query_vault", "parameters": {}}}],
    )
    try:
        result = await arm.send(copy.deepcopy(request))
    finally:
        await arm.aclose()
    assert [(c.id, c.name, c.arguments) for c in result.tool_calls] == [
        ("c1", "query_vault", {"query": "x"})
    ]
    assert result.output["tool_calls"] == [
        {"id": "c1", "name": "query_vault", "arguments": {"query": "x"}}
    ]
    assert result.output["finish_reason"] == "tool_calls"
    assert result.output["extra_rounds"] == 0
