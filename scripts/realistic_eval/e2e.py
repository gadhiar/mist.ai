"""Drive eval cases end to end through MIST's real turn on a llama-server arm (T7).

    python -m scripts.realistic_eval.e2e --cases <jsonl> --arm <arm.json> --arm-name <name>
        --inputs <dir> --out <jsonl> [--captures <dir>] [--context-profile live|clean]
        [--embedder real|fake] [--temperature greedy|production]

Replay (`run`) answers each frozen site with a gold upstream; this driver lets the arm answer
every site of one real turn, so a case that passes replay but misses here is a chain failure,
and the stage where the run first leaves the gold path names where the chain broke (D6).

The turn is `render.open_session`'s handler and fixture world, pinned as a capture is pinned,
with the arm's provider chain (`arms.llama_arm.build_arm`: `TimedLlamaServerProvider`, wrapped
in `AdaptiveThinkingProvider` as production wraps it) passed as `provider`. `open_session`
installs that one provider as the conversation provider and, through `SingleModelTiers`, as
the decoder's `interaction` tier, so fast path, router, decoder, policy, pass 1, tools and
pass 2 all run as production runs them, on the fixture world, fixture graph and scratch vault.
A multi-turn case gets its history as the renderer gives it.

`ArmTap` sits in front of that chain. It records each request as the handler built it, sends
it at the sampling mode (`greedy`, temperature 0 on every request, so an E2E miss compares with
the greedy replay without sampling noise; `production`, MIST's own sampling) and keeps the
arm's attempts per request. The arm's OpenAI client mints an idempotency key with
`uuid.uuid4` on every request; the tap lets it draw from the unpinned generator, so the
handler's pinned ids (proposal ids in the actions block among them) are the capture's.

Executed calls are observed where they run: capability calls at the host's `_run_calls` (the
fast path, the decode and its repair all go through it), each `ok` when its `ActionRecord`
outcome is `ok`; pass-1 calls from the turn scope's `tool_calls` and `tool_results`, each `ok`
when its result is not one of the handler's error strings.

One `rec-run/1` row per case: `condition` `E2E`, `site` `final`, sample 0. `output.content` is
the reply the turn delivered (`Complete.final_response`) and `output.tool_calls` every call
executed in the turn, the decoder's included, as {`id`, `name`, `arguments`, `ok`, `source`,
`status`}. `latency` is measured from the turn's start: `ttft_ms` and `first_tool_ms` from the
arm's chunk arrival times, `first_content_ms` the first reply text the handler streamed,
`total_ms` the turn's end, and the token counts and `attempts` summed over every request.
Beside the schema's fields a row carries `sampling`, `context_profile`, `capture_sha256` (the
compared capture's, else null) and `e2e`:

- `stages`: `StageRecordingHost.stages()`.
- `departed_at`: the first stage, in pipeline order, that leaves the gold path, or null;
  `departure_reason` names the check. D6 row 3's deterministic stages: the fast path fired
  off the gold's calls; the router routed nothing, or not the gold's capability tools, on an
  act gold; the policy asked for confirmation on an act gold. The model stages, by
  `grade.match_calls` under the case's `call_match`: the decoder's calls against the gold
  capability calls (or a decode that ended the turn where the gold path goes on to pass 1),
  pass 1's calls against the other gold calls (or a pass-1 round production's retry did not
  recover), and pass 2's reply (missing, empty, or carrying a failing contract code).
- `fidelity`: with a capture, the E2E pass-1 request as the handler built it compared with
  the capture's C0 pass-1 `llm_request`, by part (`messages`, `tools`, and `sampling`, every
  other field), each as a match and two sha256 hashes, never text.
- `requests`: per request its site, the sha256 of what was sent and of each attempt's wire
  kwargs, its latency as a replay row gives it, and its error.

Resume: rows are keyed by (case, arm, condition, sample); a rerun skips every case already in
`--out` and runs again a case whose row carries an error. An `--out` holding rows at the other
sampling mode is refused. As in `capture`, the knowledge config is `KnowledgeConfig.from_env()`,
so run it inside the backend container, and no capability environment is passed, so the
capabilities run on the code's default settings over the case's `state.capabilities.enabled`,
the defaults production's daily instance runs on as of 2026-11-27. It prints counts only.
Exit 0 when every case ran clean, 2 on a bad argument or input (nothing is sent), 5 when
some cases failed, with counts per reason.

Public API:
    `FIDELITY_PARTS`, `STAGES`: the fidelity parts and the stages `departed_at` names.
    `ArmTap(arm, sampling)`: the provider the handler is given.
    `run_case(case, memory, arm, *, embedder, workdir, ...)`: one case's row.
    `departure(case, stages, calls, entries, pass2_text)`: the stage and reason, or Nones.
    `fidelity(entries, capture)`: the pass-1 comparison.
    `main(argv)`: the CLI.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import AsyncGenerator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import openai

from backend.capabilities.contracts import ActionRecord
from backend.capabilities.host import CapabilityHost
from backend.chat.stream_events import Complete, Token
from backend.errors import LLMResponseError, MistError
from backend.interfaces import EmbeddingProvider
from backend.knowledge.config import KnowledgeConfig
from backend.llm.models import LLMRequest, LLMResponse
from backend.llm.provider import StreamingLLMProvider

from . import contract
from .arms.llama_arm import LATENCY_FIELDS, ArmConfig, ArmConfigError, Attempt, LlamaArm, build_arm
from .grade import E2E_CONDITION, E2E_SITE, is_capability_tool, match_calls
from .loop import SAMPLING_MODES, RunKey, sampled
from .render import Memory, RenderError, StageRecordingHost, load_memory, open_session, turn_request
from .run import (
    EXIT_BAD_INPUT,
    EXIT_OK,
    EXIT_PARTIAL,
    InputError,
    _append,
    _arm,
    _captures,
    _embedder,
    _existing,
    _rewrite,
)
from .schema import (
    CONTEXT_PROFILES,
    REC_CASE,
    REC_RUN,
    RecordFileError,
    iter_jsonl,
    read_jsonl,
    sha256_hex,
    validate,
)

STAGES = ("fast_path", "router", "decoder", "policy", "pass1", "pass2")
FIDELITY_PARTS = ("messages", "tools", "sampling")
SITE_DECODER, SITE_PASS1, SITE_PASS2, SITE_OTHER = "decoder", "pass1", "pass2", "other"

KNOWLEDGE_ERROR_PREFIXES = ("Tool error:", "Tool not found:", "Error")
"""The strings the handler's tool dispatch returns for a failed call
(`_dispatch_tool_with_observability`, and `_summarize_tool_result`'s error test)."""

_REAL_UUID4 = uuid.uuid4


@contextlib.contextmanager
def _unpinned_ids() -> Iterator[None]:
    """Let the transport draw ids from the real generator while the turn's ids stay pinned."""
    pinned = uuid.uuid4
    uuid.uuid4 = _REAL_UUID4
    try:
        yield
    finally:
        uuid.uuid4 = pinned


# --------------------------------------------------------------------------- the tap


@dataclass(slots=True)
class TapEntry:
    """One request the handler made and what the arm did with it.

    Attributes:
        site: `decoder` (a response schema), `pass1` (tools), `pass2` (the first request with
            neither after pass 1), else `other`.
        llm_request: The request as the handler built it, before sampling, as JSON.
        sent_sha256: The sha256 of the request as sent at the sampling mode.
        started: `time.perf_counter()` when the request entered the tap.
        attempts: The arm's attempts for it, in order (2 after a wrapper retry).
        error: A transport failure's class name and status, else None.
        malformed: The last attempt's tool-call arguments did not parse.
    """

    site: str
    llm_request: dict
    sent_sha256: str
    started: float
    attempts: list[Attempt] = field(default_factory=list)
    finish_reason: str | None = None
    reasoning: bool = False
    error: str | None = None
    malformed: bool = False


def _error_text(exc: BaseException) -> str:
    status = getattr(exc, "status_code", None)
    return f"{type(exc).__name__} {status}" if isinstance(status, int) else type(exc).__name__


class ArmTap(StreamingLLMProvider):
    """The provider both LLM sites of the turn use: record, sample, send through the arm.

    Args:
        arm: The arm whose chain (`arm.provider`) every request goes through.
        sampling: `greedy` or `production` (`loop.sampled`).
    """

    def __init__(self, arm: LlamaArm, sampling: str) -> None:
        if sampling not in SAMPLING_MODES:
            raise ValueError(f"unknown sampling mode {sampling!r}")
        self.arm = arm
        self.sampling = sampling
        self.entries: list[TapEntry] = []
        self.model = arm.wire.model

    def _site(self, request: LLMRequest) -> str:
        if request.response_schema is not None:
            return SITE_DECODER
        if request.tools:
            return SITE_PASS1
        sites = {entry.site for entry in self.entries}
        return SITE_PASS2 if SITE_PASS1 in sites and SITE_PASS2 not in sites else SITE_OTHER

    async def generate(
        self, request: LLMRequest, *, stream: bool = False
    ) -> AsyncGenerator[LLMResponse, None]:
        """Send `request` at the sampling mode through the arm's chain and keep its attempts."""
        sent = sampled(request, self.sampling)
        entry = TapEntry(
            site=self._site(request),
            llm_request=request.model_dump(mode="json"),
            sent_sha256=sha256_hex(sent.model_dump(mode="json")),
            started=time.perf_counter(),
        )
        self.entries.append(entry)
        self.arm.wire.attempts.clear()
        try:
            async with contextlib.aclosing(
                self.arm.provider.generate(sent, stream=stream)
            ) as inner:
                iterator = inner.__aiter__()
                while True:
                    with _unpinned_ids():
                        try:
                            response = await iterator.__anext__()
                        except StopAsyncIteration:
                            break
                    if not response.partial:
                        entry.finish_reason = response.finish_reason
                        entry.reasoning = entry.reasoning or bool(response.reasoning_content)
                    yield response
        except LLMResponseError:
            entry.malformed = True
            raise
        except (openai.APIError, httpx.HTTPError) as exc:
            entry.error = _error_text(exc)
            raise
        finally:
            entry.attempts = list(self.arm.wire.attempts)
            self.arm.wire.attempts.clear()

    def generate_sync(self, request: LLMRequest, *, stream: bool = False):
        """Refuse: the turn pipeline the driver runs is async."""
        raise NotImplementedError("the end-to-end driver runs async turns only")


# --------------------------------------------------------------------------- executed calls


@dataclass(frozen=True, slots=True)
class ExecutedCall:
    """One call the turn executed, where it ran and how it ended."""

    id: str
    name: str
    arguments: object
    source: str
    ok: bool
    status: str | None

    def to_json(self) -> dict:
        """The row's `output.tool_calls` entry."""
        return {
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments,
            "ok": self.ok,
            "source": self.source,
            "status": self.status,
        }


def observe_capability_calls(host: CapabilityHost, log: list[ExecutedCall]) -> None:
    """Wrap this host's `_run_calls` so every capability call it runs lands in `log`.

    `_run_calls` is where the fast path, the decode and its repair, and `invoke` all run their
    calls; each record carries its call's id. The wrapper is on the instance, not the class.
    """
    original = host._run_calls

    async def observed(session_id, items, *args, **kwargs) -> tuple[ActionRecord, ...]:
        records = await original(session_id, items, *args, **kwargs)
        by_id = {record.tool_call_id: record for record in records}
        for call, ctx in items:
            record = by_id.get(call.id)
            status = record.outcome.status if record is not None else None
            log.append(
                ExecutedCall(
                    id=call.id,
                    name=call.name,
                    arguments=_plain(call.arguments),
                    source=ctx.source,
                    ok=status == "ok",
                    status=status,
                )
            )
        return records

    host._run_calls = observed  # type: ignore[method-assign]


def _plain(value: object) -> object:
    return json.loads(json.dumps(value, default=str))


def knowledge_calls(tool_calls: Sequence[Mapping], tool_results: Sequence[Mapping]) -> list:
    """Pass 1's dispatched calls with their results, paired in dispatch order."""
    calls = []
    for call, result in zip(tool_calls, tool_results, strict=False):
        text = str(result.get("result") or "")
        calls.append(
            ExecutedCall(
                id=str(result.get("tool_call_id") or ""),
                name=str(call["name"]),
                arguments=_plain(call["args"]),
                source=SITE_PASS1,
                ok=not text.startswith(KNOWLEDGE_ERROR_PREFIXES),
                status=None,
            )
        )
    return calls


def _raw_calls(attempt: Attempt) -> list[ExecutedCall]:
    """A malformed round's calls as the server sent them, arguments as the raw string."""
    return [
        ExecutedCall(
            id=entry["id"] or "",
            name=entry["name"] or "",
            arguments=entry["arguments"],
            source=SITE_PASS1,
            ok=False,
            status=None,
        )
        for _index, entry in sorted(attempt.tool_calls.items())
    ]


# --------------------------------------------------------------------------- departure


def _match(case: Mapping, gold: Sequence[Mapping], made: Sequence[ExecutedCall]):
    state = case["state"]
    return match_calls(
        gold,
        [{"name": call.name, "arguments": call.arguments} for call in made],
        case["gold"]["call_match"],
        home=state.get("home"),
        zone=state["clock"]["zone"],
        allow=case.get("allow_extra_calls") or (),
        default_area=(state.get("device") or {}).get("area"),
    )


def _off(match, stage: str) -> tuple[str, str] | None:
    if not match.call_correct:
        return stage, f"{stage}_calls"
    if match.args_correct is False:
        return stage, f"{stage}_args"
    return None


def departure(
    case: Mapping,
    stages: Mapping,
    calls: Sequence[ExecutedCall],
    entries: Sequence[TapEntry],
    pass2_text: str,
) -> tuple[str | None, str | None]:
    """The first stage, in pipeline order, where the turn leaves the gold path, and why.

    Args:
        stages: `StageRecordingHost.stages()` of the turn.
        calls: Every executed call, capability calls first, as `run_case` collects them.
        entries: The tap's requests.
        pass2_text: The reply text the handler streamed on pass 2.
    """
    gold = list(case["gold"]["calls"])
    act = case["gold"]["kind"] == "act"
    capability_gold = [c for c in gold if is_capability_tool(str(c["name"]))]
    other_gold = [c for c in gold if not is_capability_tool(str(c["name"]))]
    mode = case["gold"]["call_match"]
    sites = [entry.site for entry in entries]

    def asked(source: str) -> bool:
        return act and any(c.source == source and c.status == "pending_confirmation" for c in calls)

    fast = [c for c in calls if c.source == "fastpath"]
    if fast:
        match = _match(case, gold, fast)
        if not match.call_correct:
            return "fast_path", "fast_path_off_intent"
        if match.args_correct is False:
            return "fast_path", "fast_path_args"
        if asked("fastpath"):
            return "policy", "policy_asked"
        return None, None

    routed = stages.get("routed")
    if act and capability_gold:
        if not routed or not routed["capabilities"]:
            return "router", "router_none"
        offered = set(routed["offered"])
        needed = {str(c["name"]) for c in capability_gold}
        covered = needed <= offered if mode in ("exact", "subset") else bool(needed & offered)
        if not covered:
            return "router", "router_wrong"

    decoded = [c for c in calls if c.source == "model"]
    decoder_ran = SITE_DECODER in sites
    if decoder_ran or capability_gold:
        if not decoder_ran and not _match(case, capability_gold, []).call_correct:
            return "decoder", "decoder_not_reached"
        off = _off(_match(case, capability_gold, decoded), "decoder")
        if off is not None:
            return off
    if asked("model"):
        return "policy", "policy_asked"

    pass1 = [entry for entry in entries if entry.site == SITE_PASS1]
    if not pass1:
        if act and capability_gold:
            return None, None
        if decoder_ran:
            return "decoder", "decoder_ended_turn"
        return "pass1", "pass1_not_reached"
    if any(entry.malformed for entry in pass1):
        return "pass1", "pass1_malformed"
    made = [c for c in calls if c.source == SITE_PASS1]
    off = _off(_match(case, other_gold, made), "pass1")
    if off is not None:
        return off

    if made:
        if SITE_PASS2 not in sites:
            return "pass2", "pass2_not_reached"
        if not pass2_text.strip():
            return "pass2", "pass2_empty"
        if any(code in contract.FAILING_CODES for code in contract.reply_codes(pass2_text)):
            return "pass2", "pass2_contract"
    return None, None


# --------------------------------------------------------------------------- fidelity


def _parts(llm_request: Mapping) -> dict[str, object]:
    rest = {k: v for k, v in llm_request.items() if k not in ("messages", "tools")}
    return {
        "messages": llm_request.get("messages"),
        "tools": llm_request.get("tools"),
        "sampling": rest,
    }


def fidelity(entries: Sequence[TapEntry], capture: Mapping | None) -> dict:
    """The E2E pass-1 request against the capture's C0 pass 1, by part, as hashes only."""
    if capture is None:
        return {"compared": False, "reason": "no_capture"}
    captured = [r for r in capture.get("requests", []) if r.get("site") == "pass1"]
    if not captured:
        return {"compared": False, "reason": "capture_has_no_pass1"}
    own = [entry for entry in entries if entry.site == SITE_PASS1]
    if not own:
        return {"compared": False, "reason": "e2e_has_no_pass1"}
    mine, theirs = _parts(own[0].llm_request), _parts(captured[0]["llm_request"])
    parts = {}
    for part in FIDELITY_PARTS:
        e2e_hash, capture_hash = sha256_hex(mine[part]), sha256_hex(theirs[part])
        parts[part] = {
            "match": e2e_hash == capture_hash,
            "e2e_sha256": e2e_hash,
            "capture_sha256": capture_hash,
        }
    return {
        "compared": True,
        "match": all(p["match"] for p in parts.values()),
        "parts": parts,
    }


# --------------------------------------------------------------------------- latency


def _ms(at: float | None, origin: float) -> float | None:
    return None if at is None else round((at - origin) * 1000, 3)


def _sum(values: Sequence[int | None]) -> int | None:
    present = [v for v in values if v is not None]
    return sum(present) if present else None


def _first(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return min(present) if present else None


def _tokens(attempts: Sequence[Attempt]) -> dict:
    return {
        "prompt_tokens": _sum([a.prompt_tokens for a in attempts]),
        "completion_tokens": _sum([a.completion_tokens for a in attempts]),
        "cached_tokens": _sum([a.cached_tokens for a in attempts]),
        "attempts": len(attempts),
    }


def _site_latency(entry: TapEntry) -> dict:
    """A request's latency as a replay row gives it: from its start, on its kept attempt."""
    kept = entry.attempts[-1] if entry.attempts else None
    return {
        "ttft_ms": _ms(kept.first_token, entry.started) if kept else None,
        "first_content_ms": _ms(kept.first_content, entry.started) if kept else None,
        "first_tool_ms": _ms(kept.first_tool, entry.started) if kept else None,
        "total_ms": _ms(kept.last_chunk, entry.started) if kept else None,
        **_tokens(entry.attempts),
    }


def _turn_latency(
    entries: Sequence[TapEntry], started: float, first_reply: float | None, ended: float
) -> dict:
    attempts = [attempt for entry in entries for attempt in entry.attempts]
    latency = {
        "ttft_ms": _ms(_first([a.first_token for a in attempts]), started),
        "first_content_ms": _ms(first_reply, started),
        "first_tool_ms": _ms(_first([a.first_tool for a in attempts]), started),
        "total_ms": _ms(ended, started),
        **_tokens(attempts),
    }
    return {key: latency[key] for key in LATENCY_FIELDS}


# --------------------------------------------------------------------------- one case


async def run_case(
    case: Mapping,
    memory: Memory,
    arm: LlamaArm,
    *,
    embedder: EmbeddingProvider,
    workdir: Path | str,
    sampling: str = "greedy",
    capture: Mapping | None = None,
    base_config: KnowledgeConfig | None = None,
    capability_env: Mapping[str, str] | None = None,
) -> dict:
    """Run `case`'s turn end to end on `arm` and return its `rec-run/1` row.

    Args:
        memory: `render.load_memory`'s memory for the case.
        workdir: A scratch directory for the session's vault, sidecar and capability database.
        capture: The case's `rec-capture/1`, for the fidelity check; None skips it.
        base_config: The render config; None reads `KnowledgeConfig.from_env()`.
        capability_env: The operator's capability environment; None means empty, as `capture`
            renders.

    Raises:
        RenderError: The session has no stage-recording host.
        MistError: The case's world or session cannot be built.
    """
    tap = ArmTap(arm, sampling)
    executed: list[ExecutedCall] = []
    first_reply: float | None = None
    final: str | None = None
    pass2_parts: list[str] = []
    turn_error = False
    async with open_session(
        case,
        memory,
        embedder=embedder,
        workdir=workdir,
        base_config=base_config,
        capability_env=capability_env,
        provider=tap,
    ) as session:
        host = session.world.host
        if not isinstance(host, StageRecordingHost):
            raise RenderError(f"{case['case_id']}: the session has no stage-recording host")
        observe_capability_calls(host, executed)
        scope = session.handler.open_turn(turn_request(case, session.session_id))
        started = time.perf_counter()
        async with contextlib.aclosing(session.handler.stream_turn(scope)) as events:
            async for event in events:
                if isinstance(event, Token):
                    if event.is_error:
                        turn_error = True
                        continue
                    if event.text and first_reply is None:
                        first_reply = time.perf_counter()
                    if event.pass_num == 2:
                        pass2_parts.append(event.text)
                elif isinstance(event, Complete):
                    final = event.final_response
        ended = time.perf_counter()
        stages = host.stages()
        pass1_calls = knowledge_calls(scope.tool_calls, scope.tool_results)

    entries = tap.entries
    malformed = next((e for e in entries if e.malformed and e.attempts), None)
    if malformed is not None:
        pass1_calls = _raw_calls(malformed.attempts[-1])
    calls = [*executed, *pass1_calls]
    error = next((entry.error for entry in entries if entry.error is not None), None)
    if error is None and turn_error and malformed is None:
        error = "turn_error"
    departed_at, reason = (None, "turn_error") if error else (None, None)
    if error is None:
        departed_at, reason = departure(case, stages, calls, entries, "".join(pass2_parts))

    output = None
    if error is None:
        output = {
            "content": "" if malformed is not None else (final or ""),
            "tool_calls": [call.to_json() for call in calls],
            "extra_rounds": 0,
            "reasoning_present": any(
                entry.reasoning or any(a.reasoning for a in entry.attempts) for entry in entries
            ),
            "finish_reason": entries[-1].finish_reason if entries else None,
            "refusal": None,
        }
    models: list[str] = []
    for entry in entries:
        for attempt in entry.attempts:
            models += [m for m in attempt.models if m not in models]
    return {
        "schema": REC_RUN,
        "case_id": str(case["case_id"]),
        "arm": arm.name,
        "condition": E2E_CONDITION,
        "sample": 0,
        "site": E2E_SITE,
        "sampling": sampling,
        "context_profile": memory.context_profile,
        "capture_sha256": str(capture["sha256"]) if capture is not None else None,
        "request_sha256": sha256_hex([e.sent_sha256 for e in entries]) if entries else None,
        "output": output,
        "latency": _turn_latency(entries, started, first_reply, ended),
        "departures": {},
        "models_seen": models,
        "cost_usd": None,
        "error": error,
        "e2e": {
            "stages": stages,
            "departed_at": departed_at,
            "departure_reason": reason,
            "fidelity": fidelity(entries, capture),
            "requests": [
                {
                    "site": entry.site,
                    "request_sha256": entry.sent_sha256,
                    "wire_sha256": [sha256_hex(a.kwargs) for a in entry.attempts],
                    "latency": _site_latency(entry),
                    "malformed": entry.malformed,
                    "error": entry.error,
                }
                for entry in entries
            ],
        },
    }


# --------------------------------------------------------------------------- the CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.e2e",
        description="Run eval cases end to end through MIST's turn on an arm; prints counts only.",
    )
    parser.add_argument("--cases", required=True, type=Path, help="rec-case/1 JSON lines")
    parser.add_argument("--arm", required=True, type=Path, help="an arm or arms JSON file")
    parser.add_argument("--arm-name", required=True, help="the arm to use")
    parser.add_argument("--inputs", required=True, type=Path, help="the data home's inputs/")
    parser.add_argument("--out", required=True, type=Path, help="rec-run/1 JSON lines")
    parser.add_argument("--captures", type=Path, default=None, help="captures to compare with")
    parser.add_argument("--context-profile", choices=CONTEXT_PROFILES, default=None)
    parser.add_argument("--embedder", choices=("real", "fake"), default="real")
    parser.add_argument("--temperature", choices=SAMPLING_MODES, default="greedy")
    return parser


def _cases(path: Path) -> list[dict]:
    cases: list[dict] = []
    for number, record in iter_jsonl(path):
        if validate(REC_CASE, record):
            raise InputError(f"{path}: line {number} is not a valid case")
        cases.append(record)
    ids = [case["case_id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise InputError(f"{path}: {len(ids) - len(set(ids))} duplicate case ids")
    return cases


class Tally:
    """Counts the run prints: cases, skips, failures, departures, fidelity and requests."""

    def __init__(self) -> None:
        self.run = 0
        self.skipped = 0
        self.failures: Counter[str] = Counter()
        self.departed: Counter[str] = Counter()
        self.fidelity: Counter[str] = Counter()
        self.requests = 0

    def add(self, row: Mapping) -> None:
        """Count one written row."""
        self.run += 1
        self.requests += int(row["latency"].get("attempts") or 0)
        if row["error"] is not None:
            self.failures["turn_error"] += 1
            return
        self.departed[row["e2e"]["departed_at"] or "none"] += 1
        check = row["e2e"]["fidelity"]
        if not check["compared"]:
            self.fidelity["not compared"] += 1
        else:
            self.fidelity["match" if check["match"] else "mismatch"] += 1

    def lines(self, wall: float) -> list[str]:
        """The summary: counts and seconds only, never case, prompt or reply text."""
        departed = ", ".join(f"{stage} {self.departed[stage]}" for stage in (*STAGES, "none"))
        fidelity = ", ".join(
            f"{k} {self.fidelity[k]}" for k in ("match", "mismatch", "not compared")
        )
        lines = [
            f"e2e: cases run {self.run}, skipped done {self.skipped},"
            f" failed {sum(self.failures.values())}",
            f"departed at: {departed}",
            f"fidelity: {fidelity}",
            f"requests {self.requests}, wall seconds {wall:.1f}",
        ]
        lines += [f"  {reason} {count}" for reason, count in sorted(self.failures.items())]
        return lines


async def _run_all(
    cases: Sequence[Mapping],
    config: ArmConfig,
    captures: Mapping[str, Mapping],
    args: argparse.Namespace,
    done: set[RunKey],
) -> Tally:
    tally = Tally()
    embedder = _embedder(args.embedder)
    arm = build_arm(config)
    try:
        for case in cases:
            case_id = str(case["case_id"])
            if RunKey(case_id, config.name, E2E_CONDITION, 0) in done:
                tally.skipped += 1
                continue
            try:
                memory = load_memory(args.inputs, case, context_profile=args.context_profile)
                with tempfile.TemporaryDirectory(prefix="realistic-eval-e2e-") as work:
                    row = await run_case(
                        case,
                        memory,
                        arm,
                        embedder=embedder,
                        workdir=Path(work),
                        sampling=args.temperature,
                        capture=captures.get(case_id),
                    )
            except (MistError, RecordFileError, ValueError, KeyError, OSError) as exc:
                tally.failures[f"case: {type(exc).__name__}"] += 1
                continue
            _append(args.out, [row])
            tally.add(row)
    finally:
        await arm.aclose()
    return tally


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_BAD_INPUT
    started = time.perf_counter()
    try:
        config = _arm(args.arm, args.arm_name)
        cases = _cases(args.cases)
        captures = {str(c["case_id"]): c for c in _captures(args.captures)} if args.captures else {}
        kept, done = _existing(args.out, args.temperature)
    except (InputError, ArmConfigError, RecordFileError) as exc:
        print(f"e2e: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.out.exists() and len(kept) != len(read_jsonl(args.out)):
        _rewrite(args.out, kept)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tally = asyncio.run(_run_all(cases, config, captures, args, done))
    for line in tally.lines(time.perf_counter() - started):
        print(line)
    return EXIT_PARTIAL if tally.failures else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
