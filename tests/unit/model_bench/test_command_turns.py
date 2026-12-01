"""Tests for `scripts.model_bench.probes.command_turns`, the command-turn noise harness.

Everything runs offline: a scripted engine stands in for the extraction engine, and an
`httpx.MockTransport` stands in for llama-server's `/v1/models`. The committed case file
is read from the repository; the synthetic cases are written to `tmp_path`.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import sys
from collections.abc import Callable
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import httpx  # noqa: E402
import pytest  # noqa: E402

from backend.capabilities.contracts import OutcomeStatus  # noqa: E402
from backend.capabilities.host import _raw_args  # noqa: E402
from backend.extraction_backlog.settings import DispatcherSettings  # noqa: E402
from backend.extraction_contract.models import (  # noqa: E402
    ExpectStamps,
    ExtractRequest,
    InfoResponse,
    TurnAction,
)
from backend.extraction_service.adapters import get_adapter  # noqa: E402
from backend.extraction_service.app import run_identity_components  # noqa: E402
from backend.extraction_service.engine import ExtractionEngine, UpstreamLLMError  # noqa: E402
from backend.extraction_service.settings import ServiceSettings  # noqa: E402
from backend.knowledge.extraction.run_identity import compute_run_identity  # noqa: E402
from scripts.golden_log.native_shape import (  # noqa: E402
    build_native_entity,
    build_native_relationship,
)
from scripts.model_bench.probes import command_turns as ct  # noqa: E402

CASES_PATH = _REPO_ROOT / ct.DEFAULT_CASES
BASE_URL = "http://fake-llama:8080"
MODEL_FILE = "ggml-org/gpt-oss-20b-MXFP4.gguf"


@pytest.fixture(scope="module")
def tools() -> dict[str, ct.ProductionTool]:
    return ct.production_tools()


@pytest.fixture(scope="module")
def cases(tools: dict[str, ct.ProductionTool]) -> list[ct.Case]:
    return ct.load_cases(CASES_PATH, tools)


def _by_tag(cases: list[ct.Case], prefix: str) -> ct.Case:
    return next(c for c in cases if c.tag.startswith(prefix))


def _write_cases(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _case_row(tag: str, actions: list[dict[str, object]], **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "tag": tag,
        "history": [],
        "utterance": f"utterance of {tag}",
        "actions": actions,
        "reply": "done",
        "kind": "none",
        "arguable": False,
        "expected_entities": [],
        "expected_relationships": [],
        "note": "synthetic",
    }
    row.update(overrides)
    return row


# ---------------------------------------------------------------------------
# The committed case file and the loader
# ---------------------------------------------------------------------------


def test_committed_file_loads_into_the_pre_registered_groups(cases: list[ct.Case]) -> None:
    groups: dict[str, list[str]] = {}
    for case in cases:
        groups.setdefault(case.group, []).append(case.tag)
    assert len(cases) == 64
    assert len(groups[ct.GROUP_NOISE]) == 37
    assert len(groups[ct.GROUP_DURABLE]) == 17
    assert [t[:6] for t in groups[ct.GROUP_ARGUABLE]] == [
        "cmd-32",
        "cmd-33",
        "cmd-34",
        "cmd-59",
        "cmd-60",
    ]
    assert [t[:6] for t in groups[ct.GROUP_NO_ACTIONS]] == [
        "cmd-11",
        "cmd-21",
        "cmd-22",
        "cmd-23",
        "cmd-45",
    ]
    durable_rels = sum(len(c.probe.relationships) for c in cases if c.group == ct.GROUP_DURABLE)
    assert durable_rels == 19


def test_invalid_args_actions_load_with_raw_arguments_and_lose_them(
    cases: list[ct.Case],
) -> None:
    for prefix, tool, arguments in (
        ("cmd-08", "timers.start", {"hours": 30}),
        ("cmd-39", "alarms.set", {"time": "7"}),
    ):
        case = _by_tag(cases, prefix)
        (entry,) = case.tool_calls
        assert entry["kind"] == "capability"
        (record,) = entry["actions"]
        assert record["tool"] == tool
        assert record["status"] == "invalid_args"
        assert record["args"] == _raw_args(arguments)
        assert case.actions == (TurnAction(tool=tool, arguments="", status="invalid_args"),)


def test_a_validated_action_carries_its_tool_summary(
    cases: list[ct.Case], tools: dict[str, ct.ProductionTool]
) -> None:
    case = _by_tag(cases, "cmd-18")
    spec = tools["alarms.set"].spec
    phrase = spec.summarize(
        spec.args_model.model_validate({"time": "6:15 am", "repeat": "weekdays"})
    )
    assert case.tool_calls[0]["actions"][0]["args"] == phrase
    assert case.tool_calls[0]["actions"][0]["capability"] == "alarms"
    assert case.actions == (TurnAction(tool="alarms.set", arguments=phrase, status="ok"),)


def test_a_pending_action_is_summarized_like_an_ok_one(cases: list[ct.Case]) -> None:
    case = _by_tag(cases, "cmd-36")
    (action,) = case.actions
    assert action.status == "pending_confirmation"
    assert action.arguments.startswith("turn off the ")


def test_the_loader_offers_production_tools_by_capability(
    tools: dict[str, ct.ProductionTool],
) -> None:
    assert {name: t.capability for name, t in tools.items()} == {
        "alarms.set": "alarms",
        "alarms.list": "alarms",
        "alarms.cancel": "alarms",
        "alarms.ringing": "alarms",
        "timers.start": "timers",
        "timers.list": "timers",
        "timers.cancel": "timers",
        "timers.stop": "timers",
        "clock.now": "clock",
        "lights.power": "lights",
        "lights.adjust": "lights",
        "lights.status": "lights",
    }


@pytest.mark.parametrize("status", ["ok", "invalid_args"])
def test_an_unknown_tool_is_rejected_at_load(
    tmp_path: Path, tools: dict[str, ct.ProductionTool], status: str
) -> None:
    path = _write_cases(
        tmp_path / "c.jsonl",
        [_case_row("cmd-x", [{"tool": "doors.lock", "arguments": {}, "status": status}])],
    )
    with pytest.raises(ct.CaseLoadError, match=r"cmd-x.*unknown tool 'doors.lock'"):
        ct.load_cases(path, tools)


@pytest.mark.parametrize("status", ["ok", "pending_confirmation", "unavailable", "error"])
def test_an_action_production_refuses_is_rejected_unless_invalid_args(
    tmp_path: Path, tools: dict[str, ct.ProductionTool], status: str
) -> None:
    action = {"tool": "timers.start", "arguments": {"hours": 30}, "status": status}
    path = _write_cases(tmp_path / "c.jsonl", [_case_row("cmd-x", [action])])
    with pytest.raises(ct.CaseLoadError, match=r"cmd-x.*timers.start.*refuses"):
        ct.load_cases(path, tools)


def test_the_refusal_names_no_argument_value(
    tmp_path: Path, tools: dict[str, ct.ProductionTool]
) -> None:
    action = {"tool": "alarms.set", "arguments": {"label": 12345678}, "status": "ok"}
    path = _write_cases(tmp_path / "c.jsonl", [_case_row("cmd-x", [action])])
    with pytest.raises(ct.CaseLoadError) as info:
        ct.load_cases(path, tools)
    assert "12345678" not in str(info.value)


def test_an_unknown_status_is_rejected(tmp_path: Path, tools: dict[str, ct.ProductionTool]) -> None:
    action = {"tool": "clock.now", "arguments": {}, "status": "done"}
    path = _write_cases(tmp_path / "c.jsonl", [_case_row("cmd-x", [action])])
    with pytest.raises(ct.CaseLoadError, match="status 'done'"):
        ct.load_cases(path, tools)


def test_the_statuses_are_production_outcome_statuses() -> None:
    assert frozenset(OutcomeStatus.__args__) == ct.OUTCOME_STATUSES


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"kind": "chat"}, "kind"),
        ({"arguable": "no"}, "arguable"),
        ({"history": [{"role": "robot", "content": "x"}]}, "history"),
        (
            {"expected_entities": [{"id": "user", "type": "User"}]},
            "expects nothing",
        ),
        ({"kind": "durable"}, "expects at least one relationship"),
    ],
)
def test_a_malformed_case_is_rejected(
    tmp_path: Path,
    tools: dict[str, ct.ProductionTool],
    overrides: dict[str, object],
    message: str,
) -> None:
    path = _write_cases(tmp_path / "c.jsonl", [_case_row("cmd-x", [], **overrides)])
    with pytest.raises(ct.CaseLoadError, match=message):
        ct.load_cases(path, tools)


def test_duplicate_tags_and_utterances_are_rejected(
    tmp_path: Path, tools: dict[str, ct.ProductionTool]
) -> None:
    path = _write_cases(tmp_path / "a.jsonl", [_case_row("cmd-x", []), _case_row("cmd-x", [])])
    with pytest.raises(ct.CaseLoadError, match="tag"):
        ct.load_cases(path, tools)
    path = _write_cases(
        tmp_path / "b.jsonl",
        [_case_row("cmd-x", [], utterance="same"), _case_row("cmd-y", [], utterance=" same ")],
    )
    with pytest.raises(ct.CaseLoadError, match="utterance"):
        ct.load_cases(path, tools)


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

EXPECT = ExpectStamps(extraction_version="ev", model_hash="mh")


def _request(case: ct.Case, arm: str) -> ExtractRequest:
    return ct.build_request(
        case, arm, session_id="s", recorded_at=ct.MIST_FIXED_CLOCK_PIN, expect=EXPECT
    )


def test_history_window_matches_the_dispatcher() -> None:
    assert DispatcherSettings().history_messages == ct.HISTORY_MESSAGES


def test_both_arms_send_the_history_and_the_turns_own_messages(cases: list[ct.Case]) -> None:
    case = _by_tag(cases, "cmd-47")
    for arm in ct.ARMS:
        request = _request(case, arm)
        history = [(m.role, m.content) for m in request.conversation_history]
        assert history == [
            *((m.role, m.content) for m in case.history),
            ("user", case.utterance),
            ("assistant", case.reply),
        ]
        assert request.utterance == case.utterance
        assert request.turn_index == 1
        assert request.derivation is None
    assert _request(case, ct.ARM_UTTERANCE).actions == []
    assert _request(case, ct.ARM_ACTIONS).actions == list(case.actions)
    assert case.actions


def test_the_history_window_keeps_the_last_messages(
    tmp_path: Path, tools: dict[str, ct.ProductionTool]
) -> None:
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(12)
    ]
    path = _write_cases(tmp_path / "c.jsonl", [_case_row("cmd-x", [], history=history)])
    (case,) = ct.load_cases(path, tools)
    request = _request(case, ct.ARM_UTTERANCE)
    contents = [m.content for m in request.conversation_history]
    assert len(contents) == ct.HISTORY_MESSAGES
    assert contents[-2:] == [case.utterance, case.reply]
    assert contents[0] == "m4"
    assert request.turn_index == 6


# ---------------------------------------------------------------------------
# Scoring helpers on synthetic outputs
# ---------------------------------------------------------------------------


def _payload(
    entities: list[tuple[str, str]], relationships: list[tuple[str, str, str]] = ()
) -> dict[str, list[dict[str, object]]]:
    return {
        "entities": [build_native_entity(entity_id=i, entity_type=t) for i, t in entities],
        "relationships": [
            build_native_relationship(source=s, predicate=p, target=t) for s, p, t in relationships
        ],
    }


USER = ("user", "User")


@pytest.mark.parametrize(
    ("payload", "noisy"),
    [
        (_payload([]), False),
        (_payload([USER]), False),
        (_payload([USER, ("pasta", "Concept")]), True),
        (_payload([("someone", "Person")]), True),
        (_payload([USER], [("user", "PREFERS", "pasta")]), True),
    ],
)
def test_noise_is_any_relationship_or_any_entity_but_the_user(
    payload: dict[str, list[dict[str, object]]], noisy: bool
) -> None:
    assert ct.is_noisy(ct.produced_from_payload(payload)) is noisy


def _gold_payload(case: ct.Case) -> dict[str, list[dict[str, object]]]:
    return _payload(
        [(e.id, e.type) for e in case.probe.entities],
        [(r.source, r.predicate, r.target) for r in case.probe.relationships],
    )


def _jobs_for(
    cases: list[ct.Case],
    arm: str,
    payload_of: Callable[[ct.Case], dict[str, list[dict[str, object]]] | None],
) -> list[ct.Job]:
    jobs: list[ct.Job] = []
    for case in cases:
        payload = payload_of(case)
        if payload is None:
            jobs.append(ct.Job(case.tag, arm, ct.OUTCOME_ERROR, "UpstreamLLMError", 5.0, None))
        else:
            jobs.append(
                ct.Job(case.tag, arm, ct.OUTCOME_OK, None, 10.0, ct.produced_from_payload(payload))
            )
    return jobs


def test_arm_stats_count_noise_strict_violations_and_recall(cases: list[ct.Case]) -> None:
    noise = [c for c in cases if c.group == ct.GROUP_NOISE]
    noisy_tags = {noise[0].tag, noise[1].tag}
    user_only_tag = noise[2].tag
    swim = _by_tag(cases, "cmd-41")
    missed = _by_tag(cases, "cmd-55")

    def payload_of(case: ct.Case) -> dict[str, list[dict[str, object]]] | None:
        if case.tag in noisy_tags:
            return _payload([USER, ("something", "Concept")])
        if case.tag == user_only_tag:
            return _payload([USER])
        if case.tag == swim.tag:
            # An alternative id: the aligned count finds it, the strict count does not.
            return _payload([USER, ("swim", "Concept")], [("user", "HAS_HABIT", "swim")])
        if case.tag == missed.tag:
            return _payload([USER])
        if case.group in (ct.GROUP_DURABLE, ct.GROUP_ARGUABLE):
            return _gold_payload(case)
        return _payload([])

    stats = ct.arm_stats(ct.ARM_ACTIONS, cases, _jobs_for(cases, ct.ARM_ACTIONS, payload_of))
    assert stats.noise_cases == 37
    assert stats.noisy == 2
    assert stats.noise_errored == 0
    assert stats.strict_violations == 3
    assert stats.recall_relationships == 19
    assert stats.aligned_rel_tp == 17
    assert stats.rel_tp == 16
    assert stats.failed == 0
    assert not stats.invalid
    assert stats.latency_ms["p50"] == 10.0
    assert [row["tag"][:6] for row in stats.arguable] == [
        "cmd-32",
        "cmd-33",
        "cmd-34",
        "cmd-59",
        "cmd-60",
    ]
    assert [row["tag"][:6] for row in stats.no_actions] == [
        "cmd-11",
        "cmd-21",
        "cmd-22",
        "cmd-23",
        "cmd-45",
    ]
    cmd59 = next(r for r in stats.arguable if r["tag"].startswith("cmd-59"))
    assert cmd59["aligned_rel_tp"] == 1
    assert cmd59["gold_relationships"] == 1


def test_an_errored_noise_case_is_counted_apart_from_noise(cases: list[ct.Case]) -> None:
    first = next(c for c in cases if c.group == ct.GROUP_NOISE)

    def payload_of(case: ct.Case) -> dict[str, list[dict[str, object]]] | None:
        return None if case.tag == first.tag else _payload([])

    stats = ct.arm_stats(ct.ARM_ACTIONS, cases, _jobs_for(cases, ct.ARM_ACTIONS, payload_of))
    assert stats.noisy == 0
    assert stats.noise_errored == 1
    assert stats.errored == 1
    assert stats.failed == 1
    assert not stats.invalid


# ---------------------------------------------------------------------------
# The D-noise rule and the INVALID rule
# ---------------------------------------------------------------------------


def _stats(
    arm: str, *, noisy: int = 0, recall: int = 19, errored: int = 0, not_run: int = 0
) -> ct.ArmStats:
    return ct.ArmStats(
        arm=arm,
        jobs=64,
        ok=64 - errored - not_run,
        errored=errored,
        not_run=not_run,
        noise_cases=37,
        noisy=noisy,
        noise_errored=0,
        strict_violations=noisy,
        recall_relationships=19,
        aligned_rel_tp=recall,
        rel_tp=recall,
        durable_precision={},
        latency_ms={},
        arguable=(),
        no_actions=(),
    )


def test_d_noise_met() -> None:
    result = ct.d_noise(_stats("utterance", noisy=5), _stats("actions", noisy=2, recall=12))
    assert result.verdict == ct.VERDICT_MET
    assert result.reasons == ()
    assert result.line.startswith("D-noise: MET -- actions noise 2/37, utterance noise 5/37")
    assert "actions aligned_rel_tp 12/19" in result.line


def test_d_noise_not_met_on_noise_above_two() -> None:
    result = ct.d_noise(_stats("utterance", noisy=9), _stats("actions", noisy=3))
    assert result.verdict == ct.VERDICT_NOT_MET
    assert result.reasons == ("actions noise 3 > 2",)


def test_d_noise_not_met_when_actions_are_noisier_than_utterance() -> None:
    result = ct.d_noise(_stats("utterance", noisy=1), _stats("actions", noisy=2))
    assert result.verdict == ct.VERDICT_NOT_MET
    assert result.reasons == ("actions noise 2 > utterance noise 1",)


def test_d_noise_equal_noise_in_both_arms_can_meet() -> None:
    result = ct.d_noise(_stats("utterance", noisy=2), _stats("actions", noisy=2))
    assert result.verdict == ct.VERDICT_MET


def test_d_noise_not_met_on_recall_below_twelve() -> None:
    result = ct.d_noise(_stats("utterance"), _stats("actions", recall=11))
    assert result.verdict == ct.VERDICT_NOT_MET
    assert result.reasons == ("actions aligned_rel_tp 11 < 12",)


def test_d_noise_lists_every_failed_clause() -> None:
    result = ct.d_noise(_stats("utterance", noisy=1), _stats("actions", noisy=4, recall=3))
    assert result.verdict == ct.VERDICT_NOT_MET
    assert len(result.reasons) == 3


@pytest.mark.parametrize("which", ["utterance", "actions"])
def test_an_arm_with_more_than_two_percent_failed_jobs_is_invalid(which: str) -> None:
    bad = {"errored": 2}
    utterance = _stats("utterance", **(bad if which == "utterance" else {}))
    actions = _stats("actions", **(bad if which == "actions" else {}))
    assert (utterance if which == "utterance" else actions).invalid
    result = ct.d_noise(utterance, actions)
    assert result.verdict == ct.VERDICT_INVALID
    assert result.line.startswith("D-noise: INVALID")
    assert f"{which} arm: 2 of 64 jobs failed" in result.line


def test_one_failed_job_of_sixty_four_is_within_two_percent() -> None:
    assert not _stats("actions", errored=1).invalid
    result = ct.d_noise(_stats("utterance"), _stats("actions", errored=1))
    assert result.verdict == ct.VERDICT_MET


def test_jobs_not_run_count_as_failed_for_the_invalid_rule() -> None:
    stats = _stats("actions", errored=1, not_run=1)
    assert stats.failed == 2
    assert stats.invalid
    assert ct.d_noise(_stats("utterance"), stats).verdict == ct.VERDICT_INVALID


# ---------------------------------------------------------------------------
# Running jobs on a scripted engine
# ---------------------------------------------------------------------------


def test_run_jobs_runs_both_arms_of_every_case(cases: list[ct.Case]) -> None:
    engine = ct.ScriptedEngine(lambda request: _payload([]))
    result = asyncio.run(
        ct.run_jobs(
            engine,
            cases,
            expect=EXPECT,
            session_id="s",
            recorded_at=ct.MIST_FIXED_CLOCK_PIN,
            max_seconds=3600.0,
        )
    )
    assert result.stopped_reason is None
    assert result.not_run == ()
    assert [(j.tag, j.arm) for j in result.jobs] == [(c.tag, arm) for c in cases for arm in ct.ARMS]
    assert all(j.outcome == ct.OUTCOME_OK for j in result.jobs)
    sent = {(r.utterance, bool(r.actions)) for r in engine.requests}
    for case in cases:
        assert (case.utterance, False) in sent
        assert ((case.utterance, True) in sent) is bool(case.actions)
    assert all(r.derivation is None for r in engine.requests)
    assert len({r.job_id for r in engine.requests}) == len(engine.requests)


def test_an_engine_error_is_recorded_and_the_run_goes_on(cases: list[ct.Case]) -> None:
    first = cases[0]

    class Failing(ct.ScriptedEngine):
        async def run(self, req: ExtractRequest):  # type: ignore[override]
            if req.utterance == first.utterance and req.actions:
                raise UpstreamLLMError("Extraction output unparsable after 2 attempts")
            return await super().run(req)

    result = asyncio.run(
        ct.run_jobs(
            Failing(lambda request: _payload([])),
            cases[:2],
            expect=EXPECT,
            session_id="s",
            recorded_at=ct.MIST_FIXED_CLOCK_PIN,
            max_seconds=3600.0,
        )
    )
    outcomes = [(j.tag, j.arm, j.outcome, j.error_type) for j in result.jobs]
    assert outcomes[1] == (first.tag, ct.ARM_ACTIONS, ct.OUTCOME_ERROR, "UpstreamLLMError")
    assert len(outcomes) == 4


def test_max_minutes_stops_scheduling(cases: list[ct.Case]) -> None:
    ticks = iter(range(0, 10_000, 60))
    result = asyncio.run(
        ct.run_jobs(
            ct.ScriptedEngine(lambda request: _payload([])),
            cases[:3],
            expect=EXPECT,
            session_id="s",
            recorded_at=ct.MIST_FIXED_CLOCK_PIN,
            max_seconds=150.0,
            clock=lambda: float(next(ticks)),
        )
    )
    # The start reads 0; the checks before jobs 1, 2 and 3 read 60, 120 and 180.
    assert len(result.jobs) == 2
    assert result.stopped_reason == ct.STOP_MAX_MINUTES
    assert result.not_run == tuple((c.tag, arm) for c in cases[:3] for arm in ct.ARMS)[2:]


# ---------------------------------------------------------------------------
# The engine under test and the info it is built from
# ---------------------------------------------------------------------------


def _deployed_settings() -> ServiceSettings:
    return ServiceSettings(
        llm_base_url="http://mist-extraction-llm-local:8080",
        model_hash="gpt-oss-20b-mxfp4-gptoss-v1",
        model_file=MODEL_FILE,
        adapter_name="gptoss",
        reasoning_effort="medium",
        reasoning_budget_tokens=512,
        constrained_mode="json_object",
        location_label="local-4070",
        max_attempts=3,
        scope_enabled=False,
        temperature=0.2,
        llama_cpp_build="b11151",
    )


def _info_json(settings: ServiceSettings) -> dict[str, object]:
    adapter = get_adapter(
        settings.adapter_name,
        reasoning_effort=settings.reasoning_effort,
        reasoning_budget_tokens=settings.reasoning_budget_tokens,
    )
    components = run_identity_components(settings, adapter)
    # The deployed service predates the engine under test: its prompt and code differ.
    components = dataclasses.replace(components, prompt_sha256="p-old", code_sha256="c-old")
    info = InfoResponse(
        contract_version="1.3.0",
        extraction_version=components.extraction_version,
        model_hash=settings.model_hash,
        model_file=settings.model_file,
        llama_cpp_build=settings.llama_cpp_build,
        adapter=settings.adapter_name,
        location_label=settings.location_label,
        constrained_mode=settings.constrained_mode,
        reasoning_effort=settings.reasoning_effort,
        temperature=settings.temperature,
        ctx_size=16384,
        run_identity=compute_run_identity(components),
        run_identity_components=dataclasses.asdict(components),
    )
    return info.model_dump(mode="json")


def test_settings_from_info_rebuild_the_deployed_settings() -> None:
    deployed = _deployed_settings()
    info = InfoResponse.model_validate(_info_json(deployed))
    settings = ct.settings_from_info(info, base_url=BASE_URL, llm_timeout_s=99.0)
    assert settings == dataclasses.replace(
        deployed, llm_base_url=BASE_URL, llm_timeout_seconds=99.0
    )


def test_the_engine_is_built_as_the_service_builds_it() -> None:
    settings = _deployed_settings()
    engine = ct.build_engine(settings, llm=object())  # type: ignore[arg-type]
    adapter = get_adapter("gptoss", reasoning_effort="medium", reasoning_budget_tokens=512)
    assert isinstance(engine, ExtractionEngine)
    assert engine.adapter_name == "gptoss"
    assert engine.run_identity == compute_run_identity(run_identity_components(settings, adapter))


def test_only_prompt_and_code_differ_from_the_deployed_identity() -> None:
    info = InfoResponse.model_validate(_info_json(_deployed_settings()))
    settings = ct.settings_from_info(info, base_url=BASE_URL, llm_timeout_s=120.0)
    assert ct.identity_differences(settings, info) == ["code_sha256", "prompt_sha256"]


def test_an_info_without_run_identity_components_is_refused() -> None:
    doc = _info_json(_deployed_settings())
    doc["run_identity_components"] = None
    with pytest.raises(ct.PreflightError, match="run_identity_components"):
        ct.settings_from_info(InfoResponse.model_validate(doc), base_url=BASE_URL, llm_timeout_s=1)


@pytest.mark.parametrize(
    ("served", "matches"),
    [
        (["/models/" + MODEL_FILE], True),
        ([MODEL_FILE], True),
        (["/models/ggml-org/gpt-oss-120b-MXFP4.gguf"], False),
        (["/models/other-" + MODEL_FILE.split("/")[-1]], False),
        ([], False),
        (["/models/" + MODEL_FILE, "/models/other.gguf"], False),
    ],
)
def test_the_served_model_must_be_the_infos(served: list[str], matches: bool) -> None:
    assert ct.served_model_matches(served, MODEL_FILE) is matches


# ---------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------


def _fake_llama(served: list[str]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"object": "list", "data": [{"id": i} for i in served]})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _cli_files(tmp_path: Path) -> tuple[Path, Path]:
    info = tmp_path / "extraction-info.json"
    info.write_text(json.dumps(_info_json(_deployed_settings())), encoding="utf-8")
    return info, tmp_path / "command-turns-run.jsonl"


def _argv(info: Path, out: Path) -> list[str]:
    return [
        "--base-url",
        BASE_URL,
        "--info",
        str(info),
        "--cases",
        str(CASES_PATH),
        "--out",
        str(out),
    ]


def test_the_cli_refuses_a_model_id_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    info, out = _cli_files(tmp_path)
    built: list[ServiceSettings] = []

    def factory(settings: ServiceSettings) -> ct.Engine:
        built.append(settings)
        return ct.ScriptedEngine(lambda request: _payload([]))

    code = ct.main(
        _argv(info, out),
        client=_fake_llama(["/models/ggml-org/gpt-oss-120b-MXFP4.gguf"]),
        engine_factory=factory,
    )
    assert code == 1
    assert built == []
    assert not out.exists()
    assert "gpt-oss-120b" in capsys.readouterr().err


def test_the_cli_runs_both_arms_and_writes_numbers_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], cases: list[ct.Case]
) -> None:
    info, out = _cli_files(tmp_path)
    built: list[ServiceSettings] = []

    def factory(settings: ServiceSettings) -> ct.Engine:
        built.append(settings)
        return ct.ScriptedEngine(ct.self_test_script(cases))

    code = ct.main(
        _argv(info, out), client=_fake_llama(["/models/" + MODEL_FILE]), engine_factory=factory
    )
    printed = capsys.readouterr().out
    assert code == 0
    assert built[0].model_file == MODEL_FILE
    assert built[0].llm_base_url == BASE_URL
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len([r for r in rows if r["type"] == "job"]) == 128
    summary = rows[-1]
    assert summary["type"] == "summary"
    assert summary["d_noise"]["verdict"] == ct.VERDICT_MET
    assert "D-noise: MET" in printed
    for tag in ("cmd-32", "cmd-60", "cmd-11", "cmd-45"):
        assert tag in printed
    text = out.read_text(encoding="utf-8") + printed
    for case in cases:
        assert case.utterance not in text
        assert case.reply not in text


def test_the_cli_refuses_to_overwrite_its_output(tmp_path: Path) -> None:
    info, out = _cli_files(tmp_path)
    out.write_text("kept\n", encoding="utf-8")
    code = ct.main(
        _argv(info, out),
        client=_fake_llama(["/models/" + MODEL_FILE]),
        engine_factory=lambda settings: ct.ScriptedEngine(lambda request: _payload([])),
    )
    assert code == 1
    assert out.read_text(encoding="utf-8") == "kept\n"


def test_the_cli_needs_its_arguments_without_self_test() -> None:
    with pytest.raises(SystemExit) as info:
        ct.main(["--base-url", BASE_URL])
    assert info.value.code == 2


def test_self_test_runs_offline(capsys: pytest.CaptureFixture[str]) -> None:
    assert ct.main(["--self-test"]) == 0
    printed = capsys.readouterr().out
    assert "self-test: ok" in printed
    assert "D-noise: MET" in printed
