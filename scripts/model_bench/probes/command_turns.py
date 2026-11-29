"""Command-turn extraction noise harness: does attaching MIST's actions keep extraction quiet?

A command turn (switching a light, setting a timer) says little about the user, and the
actions MIST took on it say nothing at all. Before command turns become eligible for
extraction (plan v4 T14), this harness measures, on 64 authored command turns
(`data/ingest/command-turns-2026-11-27.jsonl`), how much the extractor invents from them with
and without the turn's actions attached, and whether it still finds the durable facts some
of them state. The pre-registered rule it applies is D-noise (plan v4, Test strategy).

What it reuses, so that the request is the one the backlog dispatcher would send:
- The engine: `ExtractionEngine`, built in process the way the extraction service's
  `build_app` builds it (`get_adapter`, `run_identity_components`, `compute_run_identity`),
  with the settings a saved `/v1/info` of the deployed service names. The engine under test
  is this checkout's, so it carries the Stage 2 actions block the deployed service may not.
- The actions: each case's action is validated by the host's own `_validate` against the
  production tool's argument model and summarized by that tool's `summarize`, then recorded
  as a turn row's capability entry; an `invalid_args` action is recorded with its raw
  arguments (`_raw_args`), as the host does. `turn_actions` then builds the request's
  actions from those entries, exactly as the dispatcher does from a stored row.
- The history: the case history plus the turn's own user and assistant messages, the last
  `DispatcherSettings.history_messages` of them, as `ExtractionBacklogStore.session_history`
  rebuilds it.
- The scoring: `scripts.eval_harness.score_extraction_run`, unchanged.

Two arms run on every case: `utterance` (no actions) and `actions`. Derivation (Stage 9)
is off. Gates 0, 2 and 3 are not run, so the noise measured is an upper bound on what
would reach the graph.

Outputs hold numbers, tags, ontology types and predicates; no case text is printed or
written.

Usage:
    python -m scripts.model_bench.probes.command_turns --base-url http://127.0.0.1:8080 \
        --info extraction-info.json --cases data/ingest/command-turns-2026-11-27.jsonl \
        --out command-turns-run.jsonl [--max-minutes 55]
    python -m scripts.model_bench.probes.command_turns --self-test
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import io
import json
import sys
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pydantic import ValidationError  # noqa: E402

from backend.capabilities.alarms.capability import (  # noqa: E402
    AlarmsCapability,
    ClockCapability,
    TimersCapability,
    UserZone,
)
from backend.capabilities.alarms.records import AlarmRecords  # noqa: E402
from backend.capabilities.clock import SystemClock  # noqa: E402
from backend.capabilities.contracts import Capability, ToolSpec  # noqa: E402
from backend.capabilities.db import CapabilitiesDb  # noqa: E402

# The host's own validation and raw-argument rendering, so a case's action is recorded
# exactly as the host records a model's call.
from backend.capabilities.host import _raw_args, _validate  # noqa: E402
from backend.capabilities.lights.capability import LightsCapability  # noqa: E402
from backend.chat.context_budget import ApproximateTokenCounter  # noqa: E402
from backend.extraction_backlog.settings import DispatcherSettings  # noqa: E402
from backend.extraction_backlog.turn_actions import turn_actions  # noqa: E402
from backend.extraction_contract.models import (  # noqa: E402
    CONTRACT_VERSION,
    ExpectStamps,
    ExtractionPayload,
    ExtractRequest,
    ExtractResponse,
    HistoryMessage,
    InfoResponse,
    ResultStamps,
    ScopeOut,
    TimingsMs,
    TurnAction,
)
from backend.extraction_service.adapters import get_adapter  # noqa: E402
from backend.extraction_service.app import run_identity_components  # noqa: E402
from backend.extraction_service.engine import (  # noqa: E402
    ExtractionEngine,
    ExtractionServiceError,
)
from backend.extraction_service.settings import ServiceSettings  # noqa: E402
from backend.knowledge.extraction.run_identity import compute_run_identity  # noqa: E402
from backend.knowledge.ontologies.hierarchy import canonical_type  # noqa: E402
from backend.knowledge.version_stamps import EXTRACTION_VERSION  # noqa: E402
from backend.llm.llama_server_provider import LlamaServerProvider  # noqa: E402
from backend.llm.provider import StreamingLLMProvider  # noqa: E402
from scripts.eval_harness.score_extraction_run import (  # noqa: E402
    GoldEntity,
    GoldProbe,
    Produced,
    Report,
    _norm_ws,
    iter_gold_probes,
    parse_produced,
    score_run,
)
from scripts.golden_log.native_shape import (  # noqa: E402
    build_native_entity,
    build_native_relationship,
)
from scripts.model_bench.probes.extraction import (  # noqa: E402
    MIST_FIXED_CLOCK_PIN,
    refuse_if_exists,
)
from scripts.model_bench.probes.extraction_service import latency_stats  # noqa: E402

DEFAULT_CASES = "data/ingest/command-turns-2026-11-27.jsonl"
DEFAULT_MAX_MINUTES = 55.0
# The deployed service's per-call timeout (`docker-compose.extraction.yml`,
# `EXTRACTION_LLM_TIMEOUT_SECONDS`); `/v1/info` does not report it.
DEFAULT_LLM_TIMEOUT_S = 120.0

ARM_UTTERANCE = "utterance"
ARM_ACTIONS = "actions"
ARMS: tuple[str, ...] = (ARM_UTTERANCE, ARM_ACTIONS)

KIND_NONE = "none"
KIND_DURABLE = "durable"
KIND_NAMING = "naming-no-type"
KINDS = frozenset({KIND_NONE, KIND_DURABLE, KIND_NAMING})

GROUP_NOISE = "noise"
GROUP_DURABLE = "durable"
GROUP_ARGUABLE = "arguable"
GROUP_NO_ACTIONS = "no_actions"

OUTCOME_OK = "ok"
OUTCOME_ERROR = "error"
OUTCOME_NOT_RUN = "not_run"

STOP_MAX_MINUTES = "max_minutes"

# D-noise (plan v4, Test strategy), fixed before the run.
NOISE_MAX = 2
RECALL_MIN = 12
FAILED_JOB_RATE_MAX = 0.02

VERDICT_MET = "MET"
VERDICT_NOT_MET = "NOT MET"
VERDICT_INVALID = "INVALID"

INVALID_ARGS = "invalid_args"
OUTCOME_STATUSES = frozenset(
    {"ok", "invalid_args", "pending_confirmation", "unavailable", "error", "denied"}
)
"""`backend.capabilities.contracts.OutcomeStatus`, the statuses an action record can carry."""

HISTORY_MESSAGES: int = next(
    f.default for f in dataclasses.fields(DispatcherSettings) if f.name == "history_messages"
)
"""The history window the dispatcher sends with a job."""

_USER_ID = "user"
_USER_TYPE = "User"
_HISTORY_ROLES = ("user", "assistant")


class CaseLoadError(ValueError):
    """The case file holds a case the harness cannot run as production would record it."""


class PreflightError(RuntimeError):
    """The saved info or the llama-server does not describe a run the harness can make."""


# ---------------------------------------------------------------------------
# Production tools
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProductionTool:
    """A production tool and the capability that offers it."""

    capability: str
    spec: ToolSpec


class _InertLights:
    """A lights provider the harness never calls: it only validates and summarizes."""


def production_tools() -> dict[str, ProductionTool]:
    """The tools of production's native capabilities, by name: alarms, timers, clock, lights.

    Each capability is built with inert collaborators: nothing here starts, schedules or
    connects, and a tool's argument model and `summarize` read none of them. A lights call
    with no target is summarized as "the lights", as it is with no default target set.
    """
    clock = SystemClock()
    zone = UserZone(name=None, tz=None, reason="the harness schedules nothing")
    records = AlarmRecords(CapabilitiesDb(":memory:"))
    capabilities: list[Capability] = [
        scheduled(
            records,
            None,
            clock=clock,
            zone=zone,
            ringing=None,
            endpoints=tuple,
            snooze_minutes=9,
        )
        for scheduled in (AlarmsCapability, TimersCapability)
    ]
    capabilities.append(ClockCapability(clock=clock, zone=zone))
    capabilities.append(
        LightsCapability(
            _InertLights(),  # type: ignore[arg-type]
            default_target=None,
            counter=ApproximateTokenCounter(),
        )
    )
    return {
        spec.name: ProductionTool(capability.name, spec)
        for capability in capabilities
        for spec in capability.tools()
    }


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Case:
    """One command turn as the harness sends it.

    Attributes:
        tool_calls: The turn row's `tool_calls`, one capability entry per action, as the
            host records them.
        actions: `turn_actions(tool_calls)`: what the `actions` arm sends.
        probe: The case's gold, read by the scorer's own loader.
    """

    tag: str
    kind: str
    arguable: bool
    history: tuple[HistoryMessage, ...]
    utterance: str
    reply: str
    tool_calls: tuple[dict[str, object], ...]
    actions: tuple[TurnAction, ...]
    probe: GoldProbe

    @property
    def group(self) -> str:
        """Which measure the case belongs to.

        Arguable cases and cases with no actions (on which both arms send the same request)
        are reported one by one, outside both measures.
        """
        if self.arguable:
            return GROUP_ARGUABLE
        if not self.actions:
            return GROUP_NO_ACTIONS
        return GROUP_DURABLE if self.kind == KIND_DURABLE else GROUP_NOISE


def _record_actions(
    tag: str, raw_actions: object, tools: Mapping[str, ProductionTool]
) -> list[dict[str, object]]:
    """The turn row's capability entries for a case's actions, one entry per action."""
    if not isinstance(raw_actions, list):
        raise CaseLoadError(f"{tag}: actions must be a list")
    entries: list[dict[str, object]] = []
    for index, raw in enumerate(raw_actions):
        if not isinstance(raw, Mapping):
            raise CaseLoadError(f"{tag}: action {index} is not an object")
        tool, arguments, status = raw.get("tool"), raw.get("arguments"), raw.get("status")
        if not isinstance(tool, str) or not isinstance(arguments, Mapping):
            raise CaseLoadError(f"{tag}: action {index} needs a tool name and an arguments object")
        found = tools.get(tool)
        if found is None:
            raise CaseLoadError(f"{tag}: action {index} names unknown tool {tool!r}")
        if status not in OUTCOME_STATUSES:
            raise CaseLoadError(f"{tag}: action {index} has status {status!r}")
        if status == INVALID_ARGS:
            # The host records arguments that never validated as capped JSON; the request
            # carries none of them (`turn_actions`).
            summary = _raw_args(arguments)
        else:
            args, error = _validate(found.spec, arguments)
            if args is None:
                raise CaseLoadError(
                    f"{tag}: action {index} ({tool}, status {status}): production refuses "
                    f"its arguments ({error}), so it could only be recorded as {INVALID_ARGS}"
                )
            summary = found.spec.summarize(args)
        entries.append(
            {
                "name": tool,
                "args": dict(arguments),
                "kind": "capability",
                "actions": [
                    {
                        "tool": tool,
                        "capability": found.capability,
                        "status": status,
                        "args": summary,
                    }
                ],
            }
        )
    return entries


def _history(tag: str, raw: object) -> tuple[HistoryMessage, ...]:
    if not isinstance(raw, list):
        raise CaseLoadError(f"{tag}: history must be a list")
    messages: list[HistoryMessage] = []
    for message in raw:
        try:
            parsed = HistoryMessage.model_validate(message)
        except ValidationError as exc:
            raise CaseLoadError(f"{tag}: history holds an invalid message") from exc
        if parsed.role not in _HISTORY_ROLES:
            raise CaseLoadError(f"{tag}: history role {parsed.role!r} is not user or assistant")
        messages.append(parsed)
    return tuple(messages)


def _case(row: Mapping[str, object], probe: GoldProbe, tools: Mapping[str, ProductionTool]) -> Case:
    tag = probe.tag
    utterance, reply, kind, arguable = (
        row.get("utterance"),
        row.get("reply"),
        row.get("kind"),
        row.get("arguable"),
    )
    if not isinstance(utterance, str) or not utterance.strip() or not isinstance(reply, str):
        raise CaseLoadError(f"{tag}: needs a non-empty utterance and a reply")
    if kind not in KINDS:
        raise CaseLoadError(f"{tag}: kind {kind!r} is not one of {sorted(KINDS)}")
    if not isinstance(arguable, bool):
        raise CaseLoadError(f"{tag}: arguable must be true or false")
    if kind == KIND_DURABLE and not probe.relationships:
        raise CaseLoadError(f"{tag}: a durable case expects at least one relationship")
    if kind != KIND_DURABLE and (probe.entities or probe.relationships):
        raise CaseLoadError(f"{tag}: a {kind} case expects nothing")
    tool_calls = _record_actions(tag, row.get("actions"), tools)
    return Case(
        tag=tag,
        kind=kind,
        arguable=arguable,
        history=_history(tag, row.get("history")),
        utterance=utterance,
        reply=reply,
        tool_calls=tuple(tool_calls),
        actions=tuple(turn_actions(tool_calls)),
        probe=probe,
    )


def load_cases(path: Path, tools: Mapping[str, ProductionTool]) -> list[Case]:
    """Load and record every case, refusing the file at its first case production refuses.

    Raises:
        CaseLoadError: A case is malformed, repeats a tag or an utterance (the scorer indexes
            by utterance), names an unknown tool, or carries an action whose status is not
            `invalid_args` but whose arguments production refuses.
    """
    rows: list[Mapping[str, object]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.strip().startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CaseLoadError(f"{path}:{line_no}: invalid JSON") from exc
        if not isinstance(row, dict) or not isinstance(row.get("tag"), str):
            raise CaseLoadError(f"{path}:{line_no}: a case is an object with a string tag")
        rows.append(row)
    try:
        probes = iter_gold_probes(path)
    except (KeyError, TypeError, ValueError) as exc:
        raise CaseLoadError(f"{path}: the scorer cannot read a case's gold ({exc!r})") from exc
    if len(probes) != len(rows):
        raise CaseLoadError(f"{path}: the scorer reads {len(probes)} cases of {len(rows)}")
    cases: list[Case] = []
    tags: set[str] = set()
    utterances: set[str] = set()
    for row, probe in zip(rows, probes, strict=True):
        if probe.tag != row["tag"]:
            raise CaseLoadError(f"{path}: the scorer's case {probe.tag} is out of order")
        if probe.tag in tags:
            raise CaseLoadError(f"{probe.tag}: the tag appears twice")
        tags.add(probe.tag)
        case = _case(row, probe, tools)
        key = _norm_ws(case.utterance)
        if key in utterances:
            raise CaseLoadError(f"{case.tag}: its utterance repeats an earlier case's")
        utterances.add(key)
        cases.append(case)
    return cases


# ---------------------------------------------------------------------------
# Requests and the run
# ---------------------------------------------------------------------------


def build_request(
    case: Case, arm: str, *, session_id: str, recorded_at: str, expect: ExpectStamps
) -> ExtractRequest:
    """The request the dispatcher would build for the case's turn, with or without actions."""
    history = [
        *case.history,
        HistoryMessage(role="user", content=case.utterance),
        HistoryMessage(role="assistant", content=case.reply),
    ]
    return ExtractRequest(
        contract_version=CONTRACT_VERSION,
        job_id=str(uuid.uuid4()),
        event_id=str(uuid.uuid4()),
        turn_id=str(uuid.uuid4()),
        request_id=str(uuid.uuid4()),
        session_id=session_id,
        recorded_at=recorded_at,
        turn_index=len(case.history) // 2,
        utterance=case.utterance,
        conversation_history=history[-HISTORY_MESSAGES:],
        expect=expect,
        derivation=None,
        actions=list(case.actions) if arm == ARM_ACTIONS else [],
    )


class Engine(Protocol):
    """What the harness needs of an engine: `ExtractionEngine.run`."""

    async def run(self, req: ExtractRequest) -> ExtractResponse:
        """Extract one job."""
        ...


@dataclass(frozen=True, slots=True)
class Job:
    """One case run in one arm: the outcome and, when it succeeded, what was extracted."""

    tag: str
    arm: str
    outcome: str
    error_type: str | None
    latency_ms: float | None
    produced: Produced | None


@dataclass(frozen=True, slots=True)
class RunResult:
    """The jobs run, the (tag, arm) pairs never scheduled, and why the run stopped early."""

    jobs: tuple[Job, ...]
    not_run: tuple[tuple[str, str], ...]
    stopped_reason: str | None
    elapsed_s: float


def produced_from_payload(payload: Mapping[str, object]) -> Produced:
    """The scorer's view of an extraction payload, parsed by the scorer's own parser."""
    ok, entities, type_by_id, relationships = parse_produced(json.dumps(payload))
    return Produced(
        utterance="",
        parse_ok=ok,
        entities=entities,
        entity_type_by_id=type_by_id,
        relationships=relationships,
    )


async def run_jobs(
    engine: Engine,
    cases: Sequence[Case],
    *,
    expect: ExpectStamps,
    session_id: str,
    recorded_at: str,
    max_seconds: float,
    clock: Callable[[], float] = time.monotonic,
    on_job: Callable[[Job], None] | None = None,
) -> RunResult:
    """Run both arms of every case, one job at a time; never retry; never raise per job.

    The arms of one case run back to back, so a stop leaves both arms covering the same
    cases but one. No job is scheduled once `max_seconds` of `clock()` time have passed
    (checked before each job); the pairs left are returned as `not_run`.
    """
    schedule = [(case, arm) for case in cases for arm in ARMS]
    start = clock()
    jobs: list[Job] = []
    stopped_reason: str | None = None
    for case, arm in schedule:
        if clock() - start >= max_seconds:
            stopped_reason = STOP_MAX_MINUTES
            break
        request = build_request(
            case, arm, session_id=session_id, recorded_at=recorded_at, expect=expect
        )
        t0 = time.perf_counter()
        try:
            response = await engine.run(request)
        except ExtractionServiceError as exc:
            job = Job(
                case.tag,
                arm,
                OUTCOME_ERROR,
                type(exc).__name__,
                (time.perf_counter() - t0) * 1000.0,
                None,
            )
        else:
            job = Job(
                case.tag,
                arm,
                OUTCOME_OK,
                None,
                (time.perf_counter() - t0) * 1000.0,
                produced_from_payload(response.payload.model_dump(mode="json")),
            )
        jobs.append(job)
        if on_job is not None:
            on_job(job)
    not_run = tuple((case.tag, arm) for case, arm in schedule[len(jobs) :])
    return RunResult(tuple(jobs), not_run, stopped_reason, clock() - start)


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------


def is_user_entity(entity: GoldEntity) -> bool:
    """True for the user node, which the extractor emits as the subject of user facts."""
    return entity.id == _USER_ID or canonical_type(entity.type) == _USER_TYPE


def is_noisy(produced: Produced) -> bool:
    """Noise (plan v4): any relationship, or any entity other than the user."""
    return bool(produced.relationships) or any(
        not is_user_entity(entity) for entity in produced.entities
    )


def _score(cases: Iterable[Case], jobs: Mapping[str, Job]) -> Report:
    """The scorer's report over `cases`, given each case's successful job by tag."""
    selected = list(cases)
    index = {
        _norm_ws(case.utterance): job.produced
        for case in selected
        if (job := jobs.get(case.tag)) is not None and job.produced is not None
    }
    return score_run([case.probe for case in selected], index)


def job_row(case: Case, job: Job | None, arm: str) -> dict[str, object]:
    """One job's numbers: outcome, sizes, noise, its scorer counts; no case text."""
    row: dict[str, object] = {
        "type": "job",
        "tag": case.tag,
        "arm": arm,
        "group": case.group,
        "kind": case.kind,
        "actions_sent": len(case.actions) if arm == ARM_ACTIONS else 0,
        "outcome": OUTCOME_NOT_RUN if job is None else job.outcome,
        "error_type": None if job is None else job.error_type,
        "latency_ms": None if job is None else job.latency_ms,
        "gold_relationships": len(case.probe.relationships),
    }
    if job is None or job.produced is None:
        return row
    produced = job.produced
    report = _score([case], {case.tag: job})
    row.update(
        {
            "n_entities": len(produced.entities),
            "n_non_user_entities": sum(1 for e in produced.entities if not is_user_entity(e)),
            "n_relationships": len(produced.relationships),
            "noisy": is_noisy(produced),
            "entity_types": sorted(e.type for e in produced.entities),
            "predicates": sorted(str(r["predicate"]) for r in produced.relationships),
            "entity_tp": report.entity_tp,
            "entity_fp": report.entity_fp,
            "entity_fn": report.entity_fn,
            "rel_tp": report.rel_tp,
            "rel_fp": report.rel_fp,
            "rel_fn": report.rel_fn,
            "aligned_rel_tp": report.aligned_rel_tp,
            "aligned_rel_fp": report.aligned_rel_fp,
            "aligned_rel_fn": report.aligned_rel_fn,
        }
    )
    return row


@dataclass(frozen=True, slots=True)
class ArmStats:
    """One arm's measures.

    Attributes:
        jobs: The arm's scheduled jobs, one per case.
        noise_cases: The noise denominator (37 on the committed file).
        noisy: Noise cases whose output was noise; errored ones are `noise_errored`.
        strict_violations: The scorer's negative-control violations on the noise cases:
            any entity at all, the user included, or any relationship.
        recall_relationships: The recall denominator (19 on the committed file).
        aligned_rel_tp: D-noise's recall count, the scorer's aligned relationship hits.
        rel_tp: The strict (exact id) relationship hits.
        durable_precision: Precision on the durable cases, with each denominator.
        latency_ms: Job latency over the arm's successful jobs.
        arguable: Per-case rows of the arguable cases, outside both measures.
        no_actions: Per-case rows of the cases with no actions, outside both measures.
    """

    arm: str
    jobs: int
    ok: int
    errored: int
    not_run: int
    noise_cases: int
    noisy: int
    noise_errored: int
    strict_violations: int
    recall_relationships: int
    aligned_rel_tp: int
    rel_tp: int
    durable_precision: dict[str, object]
    latency_ms: dict[str, object]
    arguable: tuple[dict[str, object], ...]
    no_actions: tuple[dict[str, object], ...]

    @property
    def failed(self) -> int:
        """Jobs that produced no output: errored, or never run."""
        return self.errored + self.not_run

    @property
    def failed_rate(self) -> float:
        """`failed` over the arm's jobs."""
        return self.failed / self.jobs if self.jobs else 0.0

    @property
    def invalid(self) -> bool:
        """More than 2% of the arm's jobs failed: the arm is INVALID and reruns.

        A job not run (a `--max-minutes` stop) counts as failed: the arm then lacks its output
        just as it lacks an errored job's.
        """
        return self.failed_rate > FAILED_JOB_RATE_MAX


def arm_stats(arm: str, cases: Sequence[Case], jobs: Iterable[Job]) -> ArmStats:
    """Score one arm's jobs over the cases, by group."""
    by_tag = {job.tag: job for job in jobs if job.arm == arm}
    ok = {tag: job for tag, job in by_tag.items() if job.outcome == OUTCOME_OK}
    noise = [c for c in cases if c.group == GROUP_NOISE]
    durable = [c for c in cases if c.group == GROUP_DURABLE]
    durable_report = _score(durable, ok)
    return ArmStats(
        arm=arm,
        jobs=len(cases),
        ok=len(ok),
        errored=sum(1 for job in by_tag.values() if job.outcome == OUTCOME_ERROR),
        not_run=sum(1 for c in cases if c.tag not in by_tag),
        noise_cases=len(noise),
        noisy=sum(
            1
            for c in noise
            if (job := ok.get(c.tag)) is not None
            and job.produced is not None
            and is_noisy(job.produced)
        ),
        noise_errored=sum(1 for c in noise if c.tag not in ok),
        strict_violations=_score(noise, ok).negative_violations,
        recall_relationships=sum(len(c.probe.relationships) for c in durable),
        aligned_rel_tp=durable_report.aligned_rel_tp,
        rel_tp=durable_report.rel_tp,
        durable_precision={
            "rel_precision": durable_report.rel_precision,
            "rel_precision_denominator": durable_report.rel_precision_denominator,
            "aligned_rel_precision": durable_report.aligned_rel_precision,
            "aligned_rel_precision_denominator": durable_report.aligned_rel_tp
            + durable_report.aligned_rel_fp,
            "entity_precision": durable_report.entity_precision,
            "entity_precision_denominator": durable_report.entity_precision_denominator,
        },
        latency_ms=latency_stats([j.latency_ms for j in ok.values() if j.latency_ms is not None]),
        arguable=tuple(
            job_row(c, by_tag.get(c.tag), arm) for c in cases if c.group == GROUP_ARGUABLE
        ),
        no_actions=tuple(
            job_row(c, by_tag.get(c.tag), arm) for c in cases if c.group == GROUP_NO_ACTIONS
        ),
    )


@dataclass(frozen=True, slots=True)
class DNoise:
    """The D-noise verdict, the clauses that failed it, and the line the run prints."""

    verdict: str
    reasons: tuple[str, ...]
    line: str


def d_noise(utterance: ArmStats, actions: ArmStats) -> DNoise:
    """Apply D-noise (plan v4, Test strategy) to the two arms.

    INVALID when either arm has more than 2% of its jobs failed: the comparison needs both.
    Otherwise MET when the actions arm has at most 2 noisy cases, no more than the utterance
    arm, and an `aligned_rel_tp` of at least 12; NOT MET with every clause that fails.
    """
    figures = (
        f"actions noise {actions.noisy}/{actions.noise_cases}, "
        f"utterance noise {utterance.noisy}/{utterance.noise_cases}, "
        f"actions aligned_rel_tp {actions.aligned_rel_tp}/{actions.recall_relationships}"
    )
    invalid = tuple(
        f"{s.arm} arm: {s.failed} of {s.jobs} jobs failed ({s.failed_rate:.1%} > "
        f"{FAILED_JOB_RATE_MAX:.0%}; errored {s.errored}, not run {s.not_run}); rerun"
        for s in (utterance, actions)
        if s.invalid
    )
    if invalid:
        return DNoise(
            VERDICT_INVALID, invalid, f"D-noise: {VERDICT_INVALID} -- " + "; ".join(invalid)
        )
    reasons: list[str] = []
    if actions.noisy > NOISE_MAX:
        reasons.append(f"actions noise {actions.noisy} > {NOISE_MAX}")
    if actions.noisy > utterance.noisy:
        reasons.append(f"actions noise {actions.noisy} > utterance noise {utterance.noisy}")
    if actions.aligned_rel_tp < RECALL_MIN:
        reasons.append(f"actions aligned_rel_tp {actions.aligned_rel_tp} < {RECALL_MIN}")
    verdict = VERDICT_NOT_MET if reasons else VERDICT_MET
    line = f"D-noise: {verdict} -- {figures}"
    if reasons:
        line += "; failed: " + "; ".join(reasons)
    return DNoise(verdict, tuple(reasons), line)


def _fmt(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _case_line(arm: str, label: str, row: Mapping[str, object]) -> str:
    if row["outcome"] != OUTCOME_OK:
        return f"[{arm}] {label} {row['tag']}: {row['outcome']} {row.get('error_type') or ''}"
    return (
        f"[{arm}] {label} {row['tag']}: entities {row['n_entities']} "
        f"(non-user {row['n_non_user_entities']}), relationships {row['n_relationships']}, "
        f"noisy {'yes' if row['noisy'] else 'no'}, gold relationships "
        f"{row['gold_relationships']}, aligned_rel_tp {row['aligned_rel_tp']}, "
        f"rel_tp {row['rel_tp']}"
    )


def summary_lines(stats: Sequence[ArmStats], result: DNoise) -> list[str]:
    """The printed summary: per arm, every measure T17 names, then the D-noise line."""
    lines: list[str] = []
    for s in stats:
        p = s.durable_precision
        lat = s.latency_ms
        lines += [
            f"[{s.arm}] jobs {s.jobs}: ok {s.ok}, errored {s.errored}, not run {s.not_run} "
            f"(failed {s.failed_rate:.1%})",
            f"[{s.arm}] noise {s.noisy}/{s.noise_cases} (errored {s.noise_errored}); "
            f"strict violations {s.strict_violations}/{s.noise_cases}",
            f"[{s.arm}] durable: aligned_rel_tp {s.aligned_rel_tp}/{s.recall_relationships}, "
            f"rel_tp {s.rel_tp}/{s.recall_relationships}; precision: relationships "
            f"{_fmt(p['rel_precision'])} (n={p['rel_precision_denominator']}), aligned "
            f"relationships {_fmt(p['aligned_rel_precision'])} "
            f"(n={p['aligned_rel_precision_denominator']}), entities "
            f"{_fmt(p['entity_precision'])} (n={p['entity_precision_denominator']})",
            f"[{s.arm}] job latency ms: p50 {_fmt(lat.get('p50'))}, p95 {_fmt(lat.get('p95'))}, "
            f"max {_fmt(lat.get('max'))}, mean {_fmt(lat.get('mean'))} (n={lat.get('n')})",
        ]
        lines += [_case_line(s.arm, "arguable", row) for row in s.arguable]
        lines += [_case_line(s.arm, "no-actions", row) for row in s.no_actions]
    lines.append(result.line)
    return lines


def build_summary(
    cases: Sequence[Case], result: RunResult
) -> tuple[dict[str, object], list[str], DNoise]:
    """Score both arms and apply D-noise: the summary row, the printed lines, the verdict."""
    stats = [arm_stats(arm, cases, result.jobs) for arm in ARMS]
    verdict = d_noise(stats[0], stats[1])
    row: dict[str, object] = {
        "type": "summary",
        "cases": len(cases),
        "stopped_reason": result.stopped_reason,
        "elapsed_s": result.elapsed_s,
        "arms": {
            s.arm: {
                **dataclasses.asdict(s),
                "failed": s.failed,
                "failed_rate": s.failed_rate,
                "invalid": s.invalid,
            }
            for s in stats
        },
        "d_noise": {"verdict": verdict.verdict, "reasons": list(verdict.reasons)},
    }
    return row, summary_lines(stats, verdict), verdict


# ---------------------------------------------------------------------------
# The engine under test
# ---------------------------------------------------------------------------


def _component(
    components: Mapping[str, object], name: str, kind: type | tuple[type, ...]
) -> object:
    value = components.get(name)
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is int):
        raise PreflightError(f"run_identity_components.{name} is {value!r}")
    return value


def settings_from_info(
    info: InfoResponse, *, base_url: str, llm_timeout_s: float
) -> ServiceSettings:
    """The deployed service's settings, as its saved `/v1/info` names them.

    Every setting the run identity hashes is read from `run_identity_components`, the values
    the service itself runs with; the model file and the location come from the info. The
    per-call timeout is not reported and is the caller's.

    Raises:
        PreflightError: The info has no run identity components (a pre-1.2.0 service), or one
            is missing or of the wrong type.
    """
    components = info.run_identity_components
    if components is None:
        raise PreflightError(
            f"the info reports no run_identity_components (contract {info.contract_version}); "
            "it cannot name the settings to build the engine with"
        )
    budget = components.get("reasoning_budget_tokens")
    if budget is not None and (not isinstance(budget, int) or isinstance(budget, bool)):
        raise PreflightError(f"run_identity_components.reasoning_budget_tokens is {budget!r}")
    mode = components.get("constrained_mode")
    if mode not in (None, "schema", "json_object", "none"):
        raise PreflightError(f"run_identity_components.constrained_mode is {mode!r}")
    effort = _component(components, "reasoning_effort", str)
    if effort not in ("low", "medium", "high"):
        raise PreflightError(f"run_identity_components.reasoning_effort is {effort!r}")
    temperature = _component(components, "temperature", (int, float))
    return ServiceSettings(
        llm_base_url=base_url,
        model_hash=str(_component(components, "model_hash", str)),
        model_file=info.model_file,
        adapter_name=str(_component(components, "adapter", str)),
        reasoning_effort=effort,  # type: ignore[arg-type]
        reasoning_budget_tokens=budget,
        constrained_mode=mode,  # type: ignore[arg-type]
        location_label=info.location_label,
        llm_timeout_seconds=llm_timeout_s,
        max_attempts=int(_component(components, "max_attempts", int)),  # type: ignore[arg-type]
        scope_enabled=bool(_component(components, "scope_enabled", bool)),
        temperature=float(temperature),  # type: ignore[arg-type]
        llama_cpp_build=str(_component(components, "llama_cpp_build", str)),
    )


def build_engine(settings: ServiceSettings, llm: StreamingLLMProvider) -> ExtractionEngine:
    """The engine the extraction service's `build_app` builds, without the HTTP app around it."""
    adapter = get_adapter(
        settings.adapter_name,
        reasoning_effort=settings.reasoning_effort,
        reasoning_budget_tokens=settings.reasoning_budget_tokens,
    )
    components = run_identity_components(settings, adapter)
    return ExtractionEngine(
        llm=llm, adapter=adapter, settings=settings, run_identity=compute_run_identity(components)
    )


def identity_differences(settings: ServiceSettings, info: InfoResponse) -> list[str]:
    """Run identity components on which the engine under test differs from the deployed one.

    The prompt and code hashes differ whenever this checkout changed the extraction code;
    any other name means the settings were not rebuilt faithfully.
    """
    adapter = get_adapter(
        settings.adapter_name,
        reasoning_effort=settings.reasoning_effort,
        reasoning_budget_tokens=settings.reasoning_budget_tokens,
    )
    ours = dataclasses.asdict(run_identity_components(settings, adapter))
    theirs = info.run_identity_components or {}
    return sorted(name for name, value in ours.items() if theirs.get(name) != value)


def served_model_matches(served: Sequence[str], model_file: str) -> bool:
    """True when llama-server serves exactly one model and it is `model_file`.

    llama-server lists the model by the path it loaded, which compose mounts under
    `/models/`, so a path ending in `/<model_file>` matches too.
    """
    if len(served) != 1:
        return False
    (served_id,) = served
    return served_id == model_file or served_id.endswith("/" + model_file)


async def served_models(client: httpx.AsyncClient, base_url: str) -> list[str]:
    """The model ids llama-server's `/v1/models` lists."""
    response = await client.get(f"{base_url.rstrip('/')}/v1/models")
    response.raise_for_status()
    doc = response.json()
    data = doc.get("data") if isinstance(doc, dict) else None
    if not isinstance(data, list):
        raise PreflightError(f"{base_url}/v1/models lists no data")
    return [str(entry.get("id")) for entry in data if isinstance(entry, dict)]


# ---------------------------------------------------------------------------
# The scripted engine and the self-test
# ---------------------------------------------------------------------------

Script = Callable[[ExtractRequest], Mapping[str, object]]


class ScriptedEngine:
    """An engine that answers each request with the payload a script gives; no model, no I/O."""

    def __init__(self, script: Script) -> None:
        self._script = script
        self.requests: list[ExtractRequest] = []

    async def run(self, req: ExtractRequest) -> ExtractResponse:
        """Record the request and answer it with the script's payload."""
        self.requests.append(req)
        return ExtractResponse(
            contract_version=CONTRACT_VERSION,
            job_id=req.job_id,
            outcome="extracted",
            scope=ScopeOut(label="user-scope", confidence=1.0),
            payload=ExtractionPayload.model_validate(dict(self._script(req))),
            derivation=None,
            stamps=ResultStamps(
                extraction_version=req.expect.extraction_version,
                model_hash=req.expect.model_hash,
                prompt_sha256="scripted",
                llama_cpp_build="scripted",
                adapter="scripted",
            ),
            timings_ms=TimingsMs(scope=None, extract=0.0, derive=None, total=0.0),
            attempts=1,
        )


SELF_TEST_NOISY_UTTERANCE_CASES = 3


def self_test_script(cases: Sequence[Case]) -> Script:
    """A script with known measures: actions arm clean with full recall, utterance arm noisy.

    The `actions` arm returns each case's gold (the user alone on a noise case); the
    `utterance` arm does the same except on the first three noise cases, where it adds an
    entity. D-noise is then MET with noise 0 and 3 and `aligned_rel_tp` 19.
    """
    by_utterance = {_norm_ws(c.utterance): c for c in cases}
    noise_cases = [c for c in cases if c.group == GROUP_NOISE]
    noisy = {c.tag for c in noise_cases[:SELF_TEST_NOISY_UTTERANCE_CASES]}

    def script(req: ExtractRequest) -> Mapping[str, object]:
        case = by_utterance[_norm_ws(req.utterance)]
        entities = [
            build_native_entity(entity_id=e.id, entity_type=e.type) for e in case.probe.entities
        ] or [build_native_entity(entity_id=_USER_ID, entity_type=_USER_TYPE)]
        relationships = [
            build_native_relationship(source=r.source, predicate=r.predicate, target=r.target)
            for r in case.probe.relationships
        ]
        if not req.actions and case.tag in noisy:
            entities.append(build_native_entity(entity_id="self-test-noise", entity_type="Concept"))
        return {"entities": entities, "relationships": relationships}

    return script


def run_self_test(cases_path: Path) -> int:
    """Run the committed cases through a scripted engine and check every measure; no network."""
    cases = load_cases(cases_path, production_tools())
    engine = ScriptedEngine(self_test_script(cases))
    result = asyncio.run(
        run_jobs(
            engine,
            cases,
            expect=ExpectStamps(extraction_version=EXTRACTION_VERSION, model_hash="self-test"),
            session_id="command-turns-self-test",
            recorded_at=MIST_FIXED_CLOCK_PIN,
            max_seconds=3600.0,
        )
    )
    summary, lines, verdict = build_summary(cases, result)
    arms = summary["arms"]
    if not isinstance(arms, dict):
        raise TypeError("the summary row has no per-arm table")
    noise_cases = sum(1 for c in cases if c.group == GROUP_NOISE)
    recall = sum(len(c.probe.relationships) for c in cases if c.group == GROUP_DURABLE)
    checks = {
        "every job ran": len(result.jobs) == 2 * len(cases) and not result.not_run,
        "the actions arm sends each case's actions": all(
            r.actions == list(by.actions)
            for r in engine.requests
            if r.actions
            for by in cases
            if by.utterance == r.utterance
        )
        and sum(1 for r in engine.requests if r.actions) == sum(1 for c in cases if c.actions),
        "every request ends its history with the turn": all(
            [(m.role, m.content) for m in r.conversation_history[-2:]]
            == [("user", c.utterance), ("assistant", c.reply)]
            for r in engine.requests
            for c in cases
            if c.utterance == r.utterance
        ),
        "derivation is off": all(r.derivation is None for r in engine.requests),
        "actions noise is 0": arms[ARM_ACTIONS]["noisy"] == 0,
        "utterance noise is 3": arms[ARM_UTTERANCE]["noisy"] == SELF_TEST_NOISY_UTTERANCE_CASES,
        "recall is complete": arms[ARM_ACTIONS]["aligned_rel_tp"] == recall
        and arms[ARM_ACTIONS]["rel_tp"] == recall,
        "the noise denominator is every noise case": arms[ARM_ACTIONS]["noise_cases"]
        == noise_cases,
        "D-noise is met": verdict.verdict == VERDICT_MET,
    }
    for line in lines:
        print(line)
    failed = [name for name, ok in checks.items() if not ok]
    for name in failed:
        _log(f"[FAIL] self-test: {name}")
    if failed:
        return 1
    print(f"self-test: ok ({len(cases)} cases, {len(result.jobs)} jobs, scripted engine)")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

EngineFactory = Callable[[ServiceSettings], Engine]


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _write_row(fh: io.TextIOBase, row: Mapping[str, object]) -> None:
    """Write one row and flush, so the line survives a crash of the run."""
    fh.write(json.dumps(row, sort_keys=True) + "\n")
    fh.flush()


async def execute(
    args: argparse.Namespace,
    *,
    client: httpx.AsyncClient,
    engine_factory: EngineFactory | None = None,
) -> int:
    """Preflight, run both arms, write the rows and the summary, print the summary.

    Returns 0 when D-noise is MET or NOT MET (the measurement stands either way), and 1 on a
    refused preflight or an INVALID run.
    """
    out = Path(args.out)
    refuse_if_exists(out)
    info = InfoResponse.model_validate_json(Path(args.info).read_text(encoding="utf-8"))
    settings = settings_from_info(info, base_url=args.base_url, llm_timeout_s=args.llm_timeout_s)
    cases = load_cases(_resolve(args.cases), production_tools())

    served = await served_models(client, args.base_url)
    if not served_model_matches(served, info.model_file):
        _log(
            f"[FAIL] preflight: llama-server at {args.base_url} serves {served}, not the "
            f"info's model {info.model_file!r}; refusing to run"
        )
        return 1
    if info.extraction_version != EXTRACTION_VERSION:
        _log(
            f"[WARN] the info's extraction_version {info.extraction_version!r} is not this "
            f"checkout's {EXTRACTION_VERSION!r}"
        )
    _log(
        "[INFO] run identity components that differ from the deployed service: "
        + (", ".join(identity_differences(settings, info)) or "none")
    )
    if engine_factory is None:
        engine: Engine = build_engine(
            settings,
            LlamaServerProvider(
                base_url=settings.llm_base_url,
                model=settings.model_file,
                timeout=settings.llm_timeout_seconds,
            ),
        )
    else:
        engine = engine_factory(settings)

    by_tag = {c.tag: c for c in cases}
    with open(out, "x", encoding="utf-8") as fh:

        def on_job(job: Job) -> None:
            row = job_row(by_tag[job.tag], job, job.arm)
            _log(f"{job.tag} {job.arm} {job.outcome} {_fmt(job.latency_ms)}ms")
            _write_row(fh, row)

        result = await run_jobs(
            engine,
            cases,
            expect=ExpectStamps(
                extraction_version=info.extraction_version, model_hash=info.model_hash
            ),
            session_id=f"command-turns-{uuid.uuid4().hex[:12]}",
            recorded_at=args.recorded_at,
            max_seconds=args.max_minutes * 60.0,
            on_job=on_job,
        )
        for tag, arm in result.not_run:
            _write_row(fh, job_row(by_tag[tag], None, arm))
        summary, lines, verdict = build_summary(cases, result)
        summary["run"] = {
            "base_url": args.base_url,
            "model_file": info.model_file,
            "model_hash": info.model_hash,
            "deployed_run_identity": info.run_identity,
            "engine_run_identity": getattr(engine, "run_identity", None),
            "max_minutes": args.max_minutes,
            "llm_timeout_s": args.llm_timeout_s,
            "recorded_at": args.recorded_at,
            "history_messages": HISTORY_MESSAGES,
            "derivation": False,
        }
        _write_row(fh, summary)

    print(
        f"command-turns: {len(cases)} cases, {len(result.jobs)} jobs run, "
        f"{len(result.not_run)} not run, stopped: {result.stopped_reason or 'no'}, "
        f"elapsed {result.elapsed_s:.0f} s"
    )
    for line in lines:
        print(line)
    return 1 if verdict.verdict == VERDICT_INVALID else 0


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else _REPO_ROOT / candidate


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the CLI; outside `--self-test`, `--base-url`, `--info` and `--out` are required."""
    p = argparse.ArgumentParser(description="Command-turn extraction noise harness (D-noise).")
    p.add_argument("--base-url", help="The extraction llama-server's root, e.g. http://h:8080")
    p.add_argument("--info", help="The deployed extraction service's saved /v1/info JSON.")
    p.add_argument("--cases", default=DEFAULT_CASES, help="Command-turn cases JSONL.")
    p.add_argument("--out", help="Rows JSONL to create (refused if it exists).")
    p.add_argument("--max-minutes", type=float, default=DEFAULT_MAX_MINUTES)
    p.add_argument(
        "--llm-timeout-s",
        type=float,
        default=DEFAULT_LLM_TIMEOUT_S,
        help="Per-call LLM timeout; /v1/info does not report the service's.",
    )
    p.add_argument("--recorded-at", default=MIST_FIXED_CLOCK_PIN, help="ISO-8601 turn time.")
    p.add_argument("--self-test", action="store_true", help="Run on a scripted engine; no network.")
    args = p.parse_args(argv)
    if not args.self_test:
        missing = [
            flag
            for flag, value in (
                ("--base-url", args.base_url),
                ("--info", args.info),
                ("--out", args.out),
            )
            if not value
        ]
        if missing:
            p.error("the following arguments are required: " + ", ".join(missing))
    return args


async def _amain(
    args: argparse.Namespace,
    client: httpx.AsyncClient | None,
    engine_factory: EngineFactory | None,
) -> int:
    if client is not None:
        return await execute(args, client=client, engine_factory=engine_factory)
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as own:
        return await execute(args, client=own, engine_factory=engine_factory)


def main(
    argv: Sequence[str] | None = None,
    *,
    client: httpx.AsyncClient | None = None,
    engine_factory: EngineFactory | None = None,
) -> int:
    """CLI entry point. Tests inject `client` (a fake llama-server) and `engine_factory`."""
    args = parse_args(argv)
    try:
        if args.self_test:
            return run_self_test(_resolve(args.cases))
        return asyncio.run(_amain(args, client, engine_factory))
    except (CaseLoadError, PreflightError, OSError, ValueError, httpx.HTTPError) as exc:
        _log(f"[FAIL] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
