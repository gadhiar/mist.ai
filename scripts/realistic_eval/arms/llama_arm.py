"""A llama-server arm: one frozen request at a time through production's provider chain, timed.

The arm replays a site's pre-wrapper `LLMRequest` exactly as MIST sends it: through
`LlamaServerProvider`, wrapped in `AdaptiveThinkingProvider` when a tool thinking budget is
set, as `backend.factories.build_llm_provider` wraps every role's provider (the conversation
role and the decoder's `interaction` role alike; the wrapper acts only on requests that carry
tools). So the budget on a typed pass 1, and the single unbudgeted retry after a malformed
first round, happen on replay as they happen in production, and a C0 replay's first wire
request is the capture's `kwargs`.

Timing (D7). `TimedLlamaServerProvider` replaces the provider's `_async_client` with a tap
over the same client: each `chat.completions.create` call is one attempt, recorded with the
exact keyword arguments it was given and the arrival time of every streamed chunk. Production
code parses the chunks unchanged. Per site:

- `ttft_ms`: the first chunk carrying any generated token (reasoning, content or a tool-call
  delta); `first_content_ms` the first content token; `first_tool_ms` the first tool-call
  delta; `total_ms` the last chunk. All are measured from the site's start on the attempt
  whose output was kept (the last one), so a retry's cost shows in them.
- `prompt_tokens`, `completion_tokens`, `cached_tokens`: summed over the site's attempts, the
  work the server did for it. Cached tokens are `usage.prompt_tokens_details.cached_tokens`,
  else llama-server's `timings.cache_n`, read with the provider's own parsers.
- `attempts`: how many requests the wrapper sent (2 after a retry).

Output. `content` is the streamed text, `tool_calls` the first round's calls as
{`id`, `name`, `arguments`}. When the last attempt's tool-call arguments are not valid JSON,
production raises `LLMResponseError` and the turn fails; the arm instead records that
attempt's raw calls with `arguments` as the raw string, so the grader can name the contract
failure (`contract.malformed_unrecovered`) rather than lose the output. A transport failure is
an `error`: the exception's class name and HTTP status only, never a response body.

Public API:
    `ArmConfigError`: an arm file that does not load; the message names the field.
    `ArmConfig`: one arm's name, server, model file and `bench_host`-style server flags.
    `load_arms(path)`: every arm in a file, by name, in file order.
    `LATENCY_FIELDS`: the keys of a site's `latency`.
    `SiteResult`: one replayed site's output, latency, models seen, error and wire kwargs.
    `TimedLlamaServerProvider`: `LlamaServerProvider` with the timing tap.
    `LlamaArm(name, wire, provider)`: `send(request)` and `aclose()`.
    `build_arm(config)`: the arm with production's provider chain.
"""

from __future__ import annotations

import contextlib
import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import httpx
import openai

from backend.errors import LLMResponseError, MistError
from backend.llm.adaptive_thinking import AdaptiveThinkingProvider
from backend.llm.llama_server_provider import LlamaServerProvider
from backend.llm.models import LLMRequest, LLMResponse
from backend.llm.models import ToolCall as LLMToolCall
from backend.llm.provider import StreamingLLMProvider

from ..schema import RecordFileError, read_json

DEFAULT_TOOL_THINKING_BUDGET = 1024
"""`LLMConfig.tool_thinking_budget_tokens`'s default (`backend/knowledge/config.py`)."""

LATENCY_FIELDS = (
    "ttft_ms",
    "first_content_ms",
    "first_tool_ms",
    "total_ms",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "attempts",
)

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


class ArmConfigError(MistError):
    """An arm file that does not load; the message names the file and the field."""


# --------------------------------------------------------------------------- config


@dataclass(frozen=True, slots=True)
class ArmConfig:
    """One local arm, as `bench_host` would serve it and the runner would reach it.

    Attributes:
        name: The arm id rows carry (`A-E4B`).
        base_url: llama-server's root URL, without `/v1`.
        model: The `model` field each request sends; production's is `LLM_MODEL`.
        model_file: The GGUF path relative to the models directory (mounted at `/models`).
        image: The pinned llama.cpp server image.
        server_args: llama-server's flags after `-m /models/<model_file>`.
        tool_thinking_budget_tokens: The wrapper's budget; None sends requests unwrapped, as
            production does when the budget is off.
        latency_representative: False when the serving (CPU offload) makes latency unlike a
            deployable one; the latency is still recorded.
        timeout_s: The provider's per-call timeout; None keeps the client default.
    """

    name: str
    base_url: str
    model: str
    model_file: str
    image: str
    server_args: tuple[str, ...]
    tool_thinking_budget_tokens: int | None = DEFAULT_TOOL_THINKING_BUDGET
    latency_representative: bool = True
    timeout_s: float | None = None


_REQUIRED = ("name", "base_url", "model", "model_file", "image", "server_args")
_OPTIONAL = ("tool_thinking_budget_tokens", "latency_representative", "timeout_s")


def _arm_from(data: object, where: str) -> ArmConfig:
    if not isinstance(data, Mapping):
        raise ArmConfigError(f"{where}: an arm must be an object")
    missing = [key for key in _REQUIRED if key not in data]
    if missing:
        raise ArmConfigError(f"{where}: missing {', '.join(missing)}")
    name = data["name"]
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ArmConfigError(f"{where}: name must be an id")
    where = f"{where} ({name})"
    base_url = data["base_url"]
    if not isinstance(base_url, str) or not re.fullmatch(r"https?://[^\s/]+(?:/[^\s]*)?", base_url):
        raise ArmConfigError(f"{where}: base_url must be an http(s) URL")
    if base_url.rstrip("/").endswith("/v1"):
        raise ArmConfigError(f"{where}: base_url is the server root, without /v1")
    for key in ("model", "image"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ArmConfigError(f"{where}: {key} must be a non-empty string")
    model_file = data["model_file"]
    if (
        not isinstance(model_file, str)
        or not model_file.endswith(".gguf")
        or PurePosixPath(model_file).is_absolute()
        or PureWindowsPath(model_file).is_absolute()
        or PureWindowsPath(model_file).drive
        or ".." in PurePosixPath(model_file.replace("\\", "/")).parts
    ):
        raise ArmConfigError(f"{where}: model_file must be a .gguf path relative to /models")
    server_args = data["server_args"]
    if not isinstance(server_args, list) or not all(isinstance(a, str) for a in server_args):
        raise ArmConfigError(f"{where}: server_args must be a list of strings")
    budget = data.get("tool_thinking_budget_tokens", DEFAULT_TOOL_THINKING_BUDGET)
    if budget is not None and (
        isinstance(budget, bool) or not isinstance(budget, int) or budget < 1
    ):
        raise ArmConfigError(f"{where}: tool_thinking_budget_tokens must be a positive int or null")
    representative = data.get("latency_representative", True)
    if not isinstance(representative, bool):
        raise ArmConfigError(f"{where}: latency_representative must be a boolean")
    timeout = data.get("timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool) or not isinstance(timeout, int | float) or timeout <= 0
    ):
        raise ArmConfigError(f"{where}: timeout_s must be a positive number or null")
    return ArmConfig(
        name=name,
        base_url=base_url.rstrip("/"),
        model=data["model"],
        model_file=model_file,
        image=data["image"],
        server_args=tuple(server_args),
        tool_thinking_budget_tokens=budget,
        latency_representative=representative,
        timeout_s=float(timeout) if timeout is not None else None,
    )


def load_arms(path: Path | str) -> dict[str, ArmConfig]:
    """Every arm in `path`: one arm object, or {"arms": [arm, ...]} (keys starting `_` are notes).

    Raises:
        ArmConfigError: The file does not read, or an arm is invalid or named twice.
    """
    try:
        data = read_json(path)
    except RecordFileError as exc:
        raise ArmConfigError(str(exc)) from None
    where = str(path)
    items = data.get("arms") if isinstance(data, Mapping) and "arms" in data else [data]
    if not isinstance(items, list) or not items:
        raise ArmConfigError(f"{where}: arms must be a non-empty list")
    arms: dict[str, ArmConfig] = {}
    for index, item in enumerate(items):
        if isinstance(item, Mapping):
            item = {k: v for k, v in item.items() if not str(k).startswith("_")}
        arm = _arm_from(item, f"{where}: arm {index}")
        if arm.name in arms:
            raise ArmConfigError(f"{where}: arm {arm.name} is named twice")
        arms[arm.name] = arm
    return arms


# --------------------------------------------------------------------------- timing tap


@dataclass(slots=True)
class Attempt:
    """One request the wrapper sent: its kwargs and what streamed back, with arrival times."""

    kwargs: dict
    started: float
    first_token: float | None = None
    first_content: float | None = None
    first_tool: float | None = None
    last_chunk: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    models: list[str] = field(default_factory=list)
    content: list[str] = field(default_factory=list)
    reasoning: bool = False
    finish_reason: str | None = None
    tool_calls: dict[int, dict] = field(default_factory=dict)

    def observe(self, chunk: object, at: float, wire: LlamaServerProvider) -> None:
        """Fold one streamed chunk in, as `LlamaServerProvider.generate` reads it."""
        self.last_chunk = at
        model = getattr(chunk, "model", None)
        if isinstance(model, str) and model and model not in self.models:
            self.models.append(model)
        raw_usage = getattr(chunk, "usage", None)
        usage = wire._with_cache_n(
            wire._parse_usage(raw_usage) if raw_usage else None, wire._cache_n(chunk)
        )
        if usage is not None:
            if usage.prompt_tokens is not None:
                self.prompt_tokens = usage.prompt_tokens
            if usage.completion_tokens is not None:
                self.completion_tokens = usage.completion_tokens
            if usage.cached_prompt_tokens is not None:
                self.cached_tokens = usage.cached_prompt_tokens
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            return
        choice = choices[0]
        delta = choice.delta
        token = False
        if getattr(delta, "reasoning_content", None):
            self.reasoning = True
            token = True
        content = getattr(delta, "content", None)
        if content:
            self.content.append(content)
            if self.first_content is None:
                self.first_content = at
            token = True
        deltas = getattr(delta, "tool_calls", None)
        if deltas:
            wire._accumulate_tool_call_deltas(self.tool_calls, deltas)
            if self.first_tool is None:
                self.first_tool = at
            token = True
        if token and self.first_token is None:
            self.first_token = at
        if getattr(choice, "finish_reason", None):
            self.finish_reason = choice.finish_reason


class _TimedStream:
    """The client's stream, observed chunk by chunk; `close` closes the real stream."""

    def __init__(self, stream: object, attempt: Attempt, wire: LlamaServerProvider) -> None:
        self._stream = stream
        self._iterator = stream.__aiter__()  # type: ignore[attr-defined]
        self._attempt = attempt
        self._wire = wire

    def __aiter__(self) -> _TimedStream:
        return self

    async def __anext__(self) -> object:
        chunk = await self._iterator.__anext__()
        self._attempt.observe(chunk, time.perf_counter(), self._wire)
        return chunk

    async def close(self) -> None:
        close = getattr(self._stream, "close", None)
        if close is not None:
            await close()


class _TimedCompletions:
    def __init__(self, completions: object, wire: TimedLlamaServerProvider) -> None:
        self._completions = completions
        self._wire = wire

    async def create(self, **kwargs: object) -> object:
        """Record the attempt's kwargs and start time, then call the real client."""
        attempt = Attempt(kwargs=json.loads(json.dumps(kwargs)), started=time.perf_counter())
        self._wire.attempts.append(attempt)
        response = await self._completions.create(**kwargs)  # type: ignore[attr-defined]
        if not kwargs.get("stream"):
            attempt.last_chunk = time.perf_counter()
            return response
        return _TimedStream(response, attempt, self._wire)


class _TimedClient:
    """`AsyncOpenAI` as `LlamaServerProvider.generate` uses it: `chat.completions.create`."""

    def __init__(self, client: openai.AsyncOpenAI, wire: TimedLlamaServerProvider) -> None:
        self._client = client
        self.chat = SimpleNamespace(completions=_TimedCompletions(client.chat.completions, wire))

    async def close(self) -> None:
        await self._client.close()


class TimedLlamaServerProvider(LlamaServerProvider):
    """`LlamaServerProvider` whose async client records each attempt; `attempts` holds them."""

    def __init__(self, base_url: str, model: str, *, timeout: float | None = None) -> None:
        super().__init__(base_url, model, timeout=timeout)
        self.attempts: list[Attempt] = []
        self._async_client = _TimedClient(self._async_client, self)  # type: ignore[assignment]

    async def aclose(self) -> None:
        """Close the async client's connections."""
        await self._async_client.close()


# --------------------------------------------------------------------------- the arm


@dataclass(frozen=True, slots=True)
class SiteResult:
    """One replayed site.

    Attributes:
        output: `rec-run/1`'s `output`, or None when the request failed in transport.
        latency: `LATENCY_FIELDS`, each None when not observed.
        models_seen: The `model` ids the server's chunks named, in order.
        error: The transport failure's class name (and HTTP status), else None.
        wire: The kwargs of each attempt, in order; the first is the C0 fidelity reference.
        tool_calls: The parsed first-round calls the continuation runs (empty if malformed).
        malformed: The last attempt's tool-call arguments were not valid JSON.
    """

    output: dict | None
    latency: dict
    models_seen: list[str]
    error: str | None
    wire: tuple[dict, ...]
    tool_calls: list[LLMToolCall]
    malformed: bool


def _error_text(exc: BaseException) -> str:
    status = getattr(exc, "status_code", None)
    return f"{type(exc).__name__} {status}" if isinstance(status, int) else type(exc).__name__


def _sum(values: list[int | None]) -> int | None:
    present = [v for v in values if v is not None]
    return sum(present) if present else None


def _raw_calls(attempt: Attempt) -> list[dict]:
    return [
        {"id": entry["id"] or "", "name": entry["name"] or "", "arguments": entry["arguments"]}
        for _index, entry in sorted(attempt.tool_calls.items())
    ]


class LlamaArm:
    """Sends requests one at a time through the provider chain and times each site.

    Args:
        name: The arm id.
        wire: The timed innermost provider, whose attempts the arm reads.
        provider: The chain requests enter: `wire`, or the wrapper around it.
    """

    def __init__(
        self, name: str, wire: TimedLlamaServerProvider, provider: StreamingLLMProvider
    ) -> None:
        self.name = name
        self.wire = wire
        self.provider = provider

    async def send(self, request: LLMRequest) -> SiteResult:
        """Stream `request` through the chain; never raises for a transport or parse failure."""
        self.wire.attempts.clear()
        started = time.perf_counter()
        parts: list[str] = []
        final: LLMResponse | None = None
        error: str | None = None
        malformed = False
        try:
            async with contextlib.aclosing(self.provider.generate(request, stream=True)) as stream:
                async for response in stream:
                    if response.partial:
                        if response.content:
                            parts.append(response.content)
                    else:
                        final = response
        except LLMResponseError:
            malformed = True
        except (openai.APIError, httpx.HTTPError) as exc:
            error = _error_text(exc)
        ended = time.perf_counter()
        attempts = list(self.wire.attempts)
        self.wire.attempts.clear()
        kept = attempts[-1] if attempts else None

        def ms(at: float | None) -> float | None:
            return None if at is None else round((at - started) * 1000, 3)

        latency = {
            "ttft_ms": ms(kept.first_token) if kept else None,
            "first_content_ms": ms(kept.first_content) if kept else None,
            "first_tool_ms": ms(kept.first_tool) if kept else None,
            "total_ms": ms(kept.last_chunk if kept and kept.last_chunk else ended),
            "prompt_tokens": _sum([a.prompt_tokens for a in attempts]),
            "completion_tokens": _sum([a.completion_tokens for a in attempts]),
            "cached_tokens": _sum([a.cached_tokens for a in attempts]),
            "attempts": len(attempts),
        }
        models: list[str] = []
        for attempt in attempts:
            models += [m for m in attempt.models if m not in models]
        wire = tuple(attempt.kwargs for attempt in attempts)
        if error is not None:
            return SiteResult(None, latency, models, error, wire, [], False)

        calls = list(final.tool_calls or []) if final is not None and not malformed else []
        if malformed and kept is not None:
            tool_calls = _raw_calls(kept)
            content = "".join(parts) or "".join(kept.content)
        else:
            tool_calls = [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in calls]
            content = "".join(parts)
        finish = final.finish_reason if final is not None else None
        if finish is None and kept is not None:
            finish = kept.finish_reason
        reasoning = bool(final is not None and final.reasoning_content)
        output = {
            "content": content,
            "tool_calls": tool_calls,
            "extra_rounds": 0,
            "reasoning_present": reasoning or bool(kept is not None and kept.reasoning),
            "finish_reason": finish,
            "refusal": None,
        }
        return SiteResult(output, latency, models, None, wire, calls, malformed)

    async def aclose(self) -> None:
        """Close the arm's HTTP client."""
        await self.wire.aclose()


def build_arm(config: ArmConfig) -> LlamaArm:
    """The arm with production's chain: the wrapper around the provider when a budget is set."""
    wire = TimedLlamaServerProvider(config.base_url, config.model, timeout=config.timeout_s)
    provider: StreamingLLMProvider = wire
    if config.tool_thinking_budget_tokens is not None:
        provider = AdaptiveThinkingProvider(wire, budget_tokens=config.tool_thinking_budget_tokens)
    return LlamaArm(config.name, wire, provider)
