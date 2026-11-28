"""Replay one (case, arm, condition, sample) key: every captured site, then the continuation.

`run_key` replays the sites a condition-transformed capture holds (`oracles.apply_condition`),
in capture order, each through the arm. The decoder and pass 1 are replayed from their
`llm_request`; the capture's `pass2_gold` is not, because pass 2 is the continuation of the
arm's own pass 1 (D5):

- the arm's first-round calls run on a fresh fixture world for this key
  (`dispatch.open_dispatcher` in a scratch directory of its own, closed before the next
  request is sent, so no world is held while the model runs);
- `dispatch.pass2_request` builds production's pass 2 from the conditioned pass-1 request, the
  arm's text and calls, and their results; `oracles.transform_request` then applies the
  condition to it, so pass 2 carries the same condition as pass 1; it has no tools;
- when pass 1 makes no call, its content is the reply and there is no pass 2, as in
  production; when pass 1 failed in transport or its calls do not parse, there is none either.

Sampling: `greedy` sends every site at temperature 0 (attribution, D6); `production` sends each
request with its own captured sampling (chat at `conversation_temperature` 0.7 with top_p 0.9,
the decoder at 0.0).

Each site is one `rec-run/1` row with a `site` of `decoder`, `pass1` or `pass2` (what
`grade.REPLAY_SITES` reads). Beside the schema's fields a row carries `request_index` (the
capture request it replays, or null for pass 2), `sampling`, `capture_sha256` (the raw
capture's) and `wire_sha256` (the canonical-JSON sha256 of each attempt's wire kwargs, so a C0
row's first entry can be checked against the capture's `kwargs` without storing the prompt).

Public API:
    `SAMPLING_MODES`, `SITE_DECODER`, `SITE_PASS1`, `SITE_PASS2`.
    `RunKey(case_id, arm, condition, sample)`: a run key; `RunKey.of(row)`.
    `Continuation(embedder, base_config=None, capability_env=None, open_world=...)`.
    `sampled(request, sampling)`: the request as the sampling mode sends it.
    `run_row(key, site, request_index, request, result, *, sampling, capture_sha256)`.
    `run_key(arm, capture, conditioned, *, condition, sample, sampling, continuation,
        life_facts=None)`: the key's rows.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path

from backend.errors import MistError
from backend.interfaces import EmbeddingProvider
from backend.knowledge.config import KnowledgeConfig
from backend.llm.models import LLMRequest

from .arms.llama_arm import LATENCY_FIELDS, LlamaArm, SiteResult
from .dispatch import Dispatcher, open_dispatcher, pass2_request
from .oracles import transform_request
from .render import SITE_DECODER as CAPTURE_DECODER
from .render import SITE_PASS1 as CAPTURE_PASS1
from .render import SITE_PASS2 as CAPTURE_PASS2_GOLD
from .schema import REC_RUN, sha256_hex

SAMPLING_MODES = ("greedy", "production")
SITE_DECODER, SITE_PASS1, SITE_PASS2 = "decoder", "pass1", "pass2"

OpenWorld = Callable[..., AbstractAsyncContextManager[Dispatcher]]


@dataclass(frozen=True, slots=True)
class RunKey:
    """What a rerun skips by: one (case, arm, condition, sample)."""

    case_id: str
    arm: str
    condition: str
    sample: int

    @classmethod
    def of(cls, row: Mapping) -> RunKey:
        """The key a `rec-run/1` row belongs to."""
        return cls(str(row["case_id"]), str(row["arm"]), str(row["condition"]), int(row["sample"]))


@dataclass(frozen=True, slots=True)
class Continuation:
    """What the dispatcher needs to rebuild a capture's world.

    Attributes:
        embedder: The embedder the captures were rendered with.
        base_config: The render config; None reads `KnowledgeConfig.from_env()`.
        capability_env: The capability environment; None means empty.
        open_world: `dispatch.open_dispatcher`, or a test's stand-in with its signature.
    """

    embedder: EmbeddingProvider
    base_config: KnowledgeConfig | None = None
    capability_env: Mapping[str, str] | None = None
    open_world: OpenWorld = field(default=open_dispatcher)


def sampled(request: LLMRequest, sampling: str) -> LLMRequest:
    """`request` as `sampling` sends it: greedy zeroes the temperature, production keeps it."""
    if sampling == "greedy":
        return request.model_copy(update={"temperature": 0.0})
    if sampling == "production":
        return request
    raise ValueError(f"unknown sampling mode {sampling!r}")


def run_row(
    key: RunKey,
    site: str,
    request_index: int | None,
    request: LLMRequest,
    result: SiteResult,
    *,
    sampling: str,
    capture_sha256: str,
) -> dict:
    """One `rec-run/1` row for one site; it names requests by hash only."""
    return {
        "schema": REC_RUN,
        "case_id": key.case_id,
        "arm": key.arm,
        "condition": key.condition,
        "sample": key.sample,
        "site": site,
        "request_index": request_index,
        "sampling": sampling,
        "capture_sha256": capture_sha256,
        "request_sha256": sha256_hex(request.model_dump(mode="json")),
        "wire_sha256": [sha256_hex(kwargs) for kwargs in result.wire],
        "output": result.output,
        "latency": result.latency,
        "departures": {},
        "models_seen": result.models_seen,
        "cost_usd": None,
        "error": result.error,
    }


def _dispatch_failure(error: str) -> SiteResult:
    return SiteResult(
        output=None,
        latency=dict.fromkeys(LATENCY_FIELDS),
        models_seen=[],
        error=error,
        wire=(),
        tool_calls=[],
        malformed=False,
    )


async def run_key(
    arm: LlamaArm,
    capture: Mapping,
    conditioned: Mapping,
    *,
    condition: str,
    sample: int,
    sampling: str,
    continuation: Continuation,
    life_facts: Sequence[Mapping] | None = None,
) -> list[dict]:
    """Replay every site `conditioned` holds, with pass 2 from the arm's own pass 1.

    Args:
        capture: The raw `rec-capture/1` record (the world and the condition's context).
        conditioned: `oracles.apply_condition(capture, condition, ...)`.
        life_facts: The approved sheet C3 and C5 need on a live capture.

    Raises:
        OracleError: The condition cannot be applied to the pass-2 request.
    """
    key = RunKey(str(capture["case_id"]), arm.name, condition, sample)
    capture_sha256 = str(capture["sha256"])
    rows: list[dict] = []
    for index, entry in enumerate(conditioned["requests"]):
        site = entry["site"]
        if site == CAPTURE_PASS2_GOLD:
            continue
        if site not in (CAPTURE_DECODER, CAPTURE_PASS1):
            raise ValueError(f"{key.case_id}: unknown capture site {site!r}")
        request = LLMRequest.model_validate(entry["llm_request"])
        sent = sampled(request, sampling)
        result = await arm.send(sent)
        rows.append(
            run_row(
                key, site, index, sent, result, sampling=sampling, capture_sha256=capture_sha256
            )
        )
        if site == CAPTURE_PASS1 and result.error is None and result.tool_calls:
            rows.append(
                await _pass2(
                    arm,
                    key,
                    capture,
                    request,
                    result,
                    sampling=sampling,
                    continuation=continuation,
                    life_facts=life_facts,
                )
            )
    return rows


async def _pass2(
    arm: LlamaArm,
    key: RunKey,
    capture: Mapping,
    pass1: LLMRequest,
    result: SiteResult,
    *,
    sampling: str,
    continuation: Continuation,
    life_facts: Sequence[Mapping] | None,
) -> dict:
    """Run the arm's calls on a fresh world, then send production's pass 2 under the condition."""
    capture_sha256 = str(capture["sha256"])
    try:
        with tempfile.TemporaryDirectory(prefix="realistic-eval-run-") as work:
            async with continuation.open_world(
                capture,
                embedder=continuation.embedder,
                workdir=Path(work),
                base_config=continuation.base_config,
                capability_env=continuation.capability_env,
            ) as dispatcher:
                results = await dispatcher.run(result.tool_calls)
    except (MistError, OSError) as exc:
        failure = _dispatch_failure(f"dispatch: {type(exc).__name__}")
        return run_row(
            key, SITE_PASS2, None, pass1, failure, sampling=sampling, capture_sha256=capture_sha256
        )
    content = (result.output or {}).get("content") or None
    request = pass2_request(pass1, result.tool_calls, results, content=content)
    request = transform_request(request, key.condition, capture, life_facts=life_facts)
    if request.tools:
        raise ValueError(f"{key.case_id}: the pass-2 request carries tools")
    sent = sampled(request, sampling)
    reply = await arm.send(sent)
    return run_row(
        key, SITE_PASS2, None, sent, reply, sampling=sampling, capture_sha256=capture_sha256
    )
