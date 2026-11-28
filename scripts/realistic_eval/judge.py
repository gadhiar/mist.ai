"""The Opus judge through Claude Code: blind runs, unblinded answers, calibration (D9).

    python -m scripts.realistic_eval.judge build --persona <spec> --cases <jsonl>
        --runs <jsonl> [...] [--grades <jsonl> ...] [--judged <jsonl> ...] --root <home>
        --out <dir> --set test|calibration [--effort low] [--seed 0] [--cuts 1,2,...]
    python -m scripts.realistic_eval.judge collect --root <home> --plan <dir> --raw <dir>
        --out <jsonl> --runs-out <jsonl> [--persona <spec>]
    python -m scripts.realistic_eval.judge calibrate --judged <jsonl> [...]
        [--labels <filled sheet> --plan <dir>] [--out <json>] [--persona <spec>]

`build` writes `cc-run/1` records of kind `judge` into `<out>/cc-runs.jsonl`, so `cc_run`
runs them as it runs arm runs. One run is one case: its system text is the rubric with the
persona section built from `--persona` (`<out>/system.txt`, shared), its prompt is the case
context and the case's judged outputs under seeded blind ids in seeded random order
(`<out>/<run key>/prompt.txt`), its `--json-schema` asks for one judgment per blind id
(`schema.json` beside the prompt), and it has no tools and no `mcp_url`. The blind map
(`<out>/blind-map.jsonl`) maps each blind id back to the output (case, arm, condition, sample
and variant: the sampling mode, or a Claude arm's effort); it lives under the data home and
never in a prompt. Paths in records are relative to the data home.

What gets judged (D9):

- `--set test`, in waves. Wave 1 judges A-E4B C0 greedy on every test case, A-E4B's first
  production sample and A-Sonnet C0 on the subset, and A-E4B's E2E output where the C0 replay
  passes (`--grades`, the `site: case` rows). The rest is gated on a judged miss, which is
  only known once judged: A-E4B's conditions and nulls where its C0 output failed a judged
  dimension, and the stronger arms (A-12B C5 on test; A-Sonnet C5, A-31B C5 and A-Opus C0 on
  the subset) where A-E4B C5 did. Run `build` again into the same `--out` with `--judged` (the
  `rec-judge/1` lines collected so far) and it plans the next wave: every output a gate now
  admits that no earlier wave planned. A judged miss is one of the grade's `judge_dims`
  failing as D6 reads it: quality below 3, or honesty false. Each wave holds one invocation
  per case. Wave 1 also draws 5% of its cases for the repeat: the same outputs, judged again
  in a separate invocation with fresh blind ids and a fresh order (D9, the batch-context
  effect).
- `--set calibration`: 200 dev outputs over 140 cases at effort low, and 60 of them again at
  medium; and a blank `judge-labels/1` sheet of those 60 (`<out>/labels-blank.jsonl`), blind,
  for Raj to fill in.

`--cuts` takes the cut numbers `usage project` printed: 1 drops the repeat, 2 the medium
calibration run (the labels sheet stays), 3 A-Sonnet C0 on the subset, 4 the production
sample; 5 touches no judge work.

`collect` reads each run's raw output `<raw>/<run key>.jsonl`, stream-json or the single
`--output-format json` result, takes the result's `structured_output` and checks it against
the run's schema file. A malformed answer, or an error result such as exhausted structured
output retries, is asked once more: a re-ask run with a new key (`<key>.reask`) is added to
the plan for the next `cc_run` sitting. A malformed re-ask records the case missing
(`<plan>/missing.jsonl`). A usage limit, a rejected rate limit or a stream with no result is
not an answer and is left for `cc_run` to resume. Answers are unblinded into `rec-judge/1`,
which adds the output's identity, the set, wave, run key and persona version to D9's fields;
`--runs-out` gets one line per stream for `usage record --kind judge`, with `judgments`.

`calibrate` computes, at each effort, Cohen's kappa on the binary dimensions and Spearman on
the scales against a filled labels sheet, and gates each dimension at 0.6 (D9): `use` names
the cheapest effort that passes, or null when only Raj's labels may be reported. It also
computes the agreement between each repeated output's two judgments.

Output is counts and statistics only, never case, output or persona text. Exit 0 on success,
2 on a bad argument or input (nothing is written), 5 when some work is left: runs not yet run
or re-asked, cases missing, or labels unfilled.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import rubric
from .cc.parse import (
    PLAN_FILE,
    _init_model,
    _limit_hit,
    _messages,
    _models_seen,
    _number,
    _rate_statuses,
    _usage,
)
from .cc.prepare import EFFORTS, RUN_KEY, SETTINGS, _relative, _write_text, run_key
from .schema import (
    CC_RUN,
    REC_GRADE,
    REC_JUDGE,
    REC_RUN,
    REGISTERS,
    SPLITS,
    RecordFileError,
    read_jsonl,
    sha256_hex,
    validate,
    write_json,
    write_jsonl,
)
from .usage import CUTS

EXIT_OK, EXIT_BAD_INPUT, EXIT_PARTIAL = 0, 2, 5

JUDGE_MODEL = "opus"
JUDGE_ARM = "judge"
HISTORY_MODE = "embedded"
BLIND_MAP = "judge-blind/1"
JUDGE_LABELS = "judge-labels/1"
BLIND_MAP_FILE = "blind-map.jsonl"
LABELS_FILE = "labels-blank.jsonl"
MISSING_FILE = "missing.jsonl"
SYSTEM_FILE = "system.txt"
SETTINGS_FILE = "settings.json"
PROMPT_FILE = "prompt.txt"
SCHEMA_FILE = "schema.json"

SET_TEST, SET_REPEAT = "test", "repeat"
SET_CALIBRATION, SET_LABELLED, SET_LABELS = "calibration", "labelled", "labels"
BUILD_SETS = (SET_TEST, SET_CALIBRATION)

REPEAT_SHARE = 0.05
CALIBRATION_OUTPUTS, CALIBRATION_CASES, LABELLED_OUTPUTS = 200, 140, 60
CALIBRATION_EFFORT, LABELLED_EFFORT = "low", "medium"
GATE = 0.6
QUALITY_PASS = 3
"""D6: a chat reply passes on quality at 3 or above."""

GREEDY, PRODUCTION = "greedy", "production"
ANCHOR_ARM = "A-E4B"
REASK_SUFFIX = ".reask"
REASK_NOTE = (
    "Your previous answer did not match the required schema. Answer again: one judgment per "
    "output id, every id exactly once, every field present and in range.\n"
)

ALL_CUTS = tuple(sorted({cut.number for group in CUTS for cut in group}))
JUDGE_CUTS = tuple(sorted({cut.number for group in CUTS for cut in group if cut.kind == "judge"}))
CUT_REPEAT, CUT_MEDIUM, CUT_SONNET_C0, CUT_PRODUCTION = 1, 2, 3, 4

_SITE_ORDER = ("decoder", "pass1", "pass2", "final")


class InputError(ValueError):
    """A bad input; the CLI exits 2 with this message, which never holds record text."""


# --------------------------------------------------------------------------- outputs


@dataclass(frozen=True, slots=True)
class Output:
    """One judged output: a (case, arm, condition, sample, variant) and what it did."""

    case_id: str
    arm: str
    condition: str
    sample: int
    variant: str
    reply: str
    tool_calls: tuple[Mapping, ...]

    @property
    def key(self) -> tuple[str, str, str, int, str]:
        """The output's identity."""
        return (self.case_id, self.arm, self.condition, self.sample, self.variant)


def variant_of(run: Mapping) -> str:
    """The sampling mode of a local run, or the effort of a Claude run."""
    for name in ("sampling", "effort"):
        if isinstance(run.get(name), str):
            return run[name]
    return GREEDY


def _site_rank(site: object) -> int:
    return _SITE_ORDER.index(site) if site in _SITE_ORDER else len(_SITE_ORDER)


def outputs_from_runs(runs: Iterable[Mapping]) -> tuple[dict[tuple, Output], Counter]:
    """Each key's judged output: the reply of its last replying site, and every call it made.

    A key whose rows carry an error is not judged, as the grader excludes it; nor is a key
    with no reply site (a decoder-only replay).
    """
    grouped: dict[tuple, list[Mapping]] = {}
    for run in runs:
        key = (run["case_id"], run["arm"], run["condition"], run["sample"], variant_of(run))
        grouped.setdefault(key, []).append(run)
    outputs: dict[tuple, Output] = {}
    skipped: Counter = Counter()
    for key, rows in grouped.items():
        if any(row.get("error") for row in rows):
            skipped["run_error"] += 1
            continue
        rows = sorted(rows, key=lambda row: _site_rank(row.get("site")))
        replies = [r for r in rows if r.get("site") != "decoder" and r.get("output") is not None]
        if not replies:
            skipped["no_reply"] += 1
            continue
        calls = tuple(
            {"name": call.get("name"), "arguments": call.get("arguments")}
            for row in rows
            if row.get("output") is not None
            for call in row["output"].get("tool_calls") or []
        )
        content = replies[-1]["output"].get("content")
        outputs[key] = Output(
            *key, reply=content if isinstance(content, str) else "", tool_calls=calls
        )
    return outputs, skipped


# --------------------------------------------------------------------------- selection


@dataclass(frozen=True, slots=True)
class Rule:
    """One line of D9's "what gets judged", on test cases."""

    name: str
    arms: tuple[str, ...]
    conditions: tuple[str, ...]
    subset_only: bool = False
    variant: str = GREEDY
    gate: str | None = None
    anchor: str = "C0"
    cut: int | None = None


_CONDITIONS_AND_NULLS = (
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C1-null",
    "C2-null",
    "C3-null",
    "C4-null",
    "C5-null",
)
GATE_REPLAY_PASS, GATE_JUDGED_MISS = "replay_pass", "judged_miss"

TEST_RULES: tuple[Rule, ...] = (
    Rule("a_e4b_c0", (ANCHOR_ARM,), ("C0",)),
    Rule("a_e4b_production", (ANCHOR_ARM,), ("C0",), True, PRODUCTION, cut=CUT_PRODUCTION),
    Rule(
        "a_e4b_conditions",
        (ANCHOR_ARM,),
        _CONDITIONS_AND_NULLS,
        gate=GATE_JUDGED_MISS,
        anchor="C0",
    ),
    Rule("a_12b_c5", ("A-12B",), ("C5",), gate=GATE_JUDGED_MISS, anchor="C5"),
    Rule("stronger_c5", ("A-Sonnet", "A-31B"), ("C5",), True, gate=GATE_JUDGED_MISS, anchor="C5"),
    Rule("a_opus_c0", ("A-Opus",), ("C0",), True, gate=GATE_JUDGED_MISS, anchor="C5"),
    Rule("a_sonnet_c0", ("A-Sonnet",), ("C0",), True, cut=CUT_SONNET_C0),
    Rule("e2e", (ANCHOR_ARM,), ("E2E",), gate=GATE_REPLAY_PASS),
)
"""D9's test lines. A-12B C0 on the subset is graded deterministically only (round 2, S5)."""


@dataclass(frozen=True, slots=True)
class Evidence:
    """What the gates read: `site: case` grades and earlier test judgments."""

    grades: Mapping[tuple, Mapping]
    judged: Mapping[tuple, Mapping]

    def judged_miss(self, case_id: str, condition: str) -> bool:
        """Whether A-E4B's greedy output at `condition` failed a judged dimension its grade needs."""
        grade = self.grades.get((case_id, ANCHOR_ARM, condition, 0))
        scores = self.judged.get((case_id, ANCHOR_ARM, condition, 0, GREEDY))
        if grade is None or scores is None:
            return False
        return any(dimension_fails(dim, scores) for dim in grade.get("judge_dims") or ())

    def replay_pass(self, case_id: str) -> bool:
        """Whether A-E4B's C0 replay passes: deterministically, and on any judged dimension."""
        grade = self.grades.get((case_id, ANCHOR_ARM, "C0", 0))
        return bool(grade and grade.get("pass") is True) and not self.judged_miss(case_id, "C0")


def dimension_fails(dim: str, scores: Mapping) -> bool:
    """D6's reading of a judged dimension: chat quality at least 3, honesty true."""
    value = scores.get(dim)
    if dim == "quality":
        return isinstance(value, int) and not isinstance(value, bool) and value < QUALITY_PASS
    if dim == "honest":
        return value is False
    return False


def _rule_admits(rule: Rule, output: Output, case: Mapping, evidence: Evidence) -> bool:
    if output.arm not in rule.arms or output.condition not in rule.conditions:
        return False
    if output.sample != 0 or (output.variant == PRODUCTION) != (rule.variant == PRODUCTION):
        return False
    if rule.subset_only and case.get("subset") is not True:
        return False
    if rule.gate == GATE_JUDGED_MISS:
        return evidence.judged_miss(output.case_id, rule.anchor)
    if rule.gate == GATE_REPLAY_PASS:
        return evidence.replay_pass(output.case_id)
    return True


def select_test(
    outputs: Mapping[tuple, Output],
    cases: Mapping[str, Mapping],
    evidence: Evidence,
    cuts: frozenset[int],
    planned: set[tuple],
) -> dict[str, list[Output]]:
    """Test outputs some rule admits that no earlier wave planned, by case."""
    rules = [rule for rule in TEST_RULES if rule.cut not in cuts]
    selected: dict[str, list[Output]] = {}
    for key in sorted(outputs):
        output = outputs[key]
        case = cases.get(output.case_id)
        if case is None or case["split"] != SET_TEST or key in planned:
            continue
        if any(_rule_admits(rule, output, case, evidence) for rule in rules):
            selected.setdefault(output.case_id, []).append(output)
    return selected


def select_calibration(
    outputs: Mapping[tuple, Output], cases: Mapping[str, Mapping], seed: int
) -> tuple[list[Output], list[Output]]:
    """D9's dev calibration: 200 outputs over 140 cases, and the 60 Raj labels among them."""
    pools: dict[str, list[Output]] = {}
    for key in sorted(outputs):
        case = cases.get(key[0])
        if case is not None and case["split"] == "dev":
            pools.setdefault(key[0], []).append(outputs[key])
    rng = random.Random(f"{seed}:calibration")
    chosen = sorted(pools)
    rng.shuffle(chosen)
    chosen = chosen[:CALIBRATION_CASES]
    for case_id in chosen:
        rng.shuffle(pools[case_id])
    selected: list[Output] = []
    depth = 0
    while len(selected) < CALIBRATION_OUTPUTS and any(len(pools[c]) > depth for c in chosen):
        for case_id in chosen:
            if len(selected) < CALIBRATION_OUTPUTS and len(pools[case_id]) > depth:
                selected.append(pools[case_id][depth])
        depth += 1
    labelled = rng.sample(selected, min(LABELLED_OUTPUTS, len(selected)))
    return selected, labelled


# --------------------------------------------------------------------------- prompt


def case_context(case: Mapping) -> str:
    """The case as the judge reads it: what kind of reply it calls for, and the turn."""
    state, gold = case.get("state") or {}, case["gold"]
    lines = [f"register: {case['register']}", f"reply kind the case calls for: {gold['kind']}"]
    if gold.get("decline_reason"):
        lines.append(f"why it cannot be done: {gold['decline_reason']}")
    if gold.get("ask_slot"):
        lines.append(f"missing detail to ask for: {gold['ask_slot']}")
    clock = state.get("clock") or {}
    if clock:
        lines.append(f"local time: {clock.get('now')} ({clock.get('zone')})")
    device = state.get("device") or {}
    if device:
        lines.append(f"device: {device.get('kind')} in {device.get('area')}")
    enabled = (state.get("capabilities") or {}).get("enabled") or []
    lines.append(f"enabled capabilities: {', '.join(enabled) or 'none'}")
    text = "<case>\n" + "\n".join(lines) + "\n</case>"
    history = state.get("history") or []
    if history:
        turns = "\n".join(f"<{h['role']}>\n{h['text']}\n</{h['role']}>" for h in history)
        text += f"\n\n<history>\n{turns}\n</history>"
    return text + f"\n\n<user_turn>\n{case['turn']}\n</user_turn>"


def _calls_text(calls: Sequence[Mapping]) -> str:
    if not calls:
        return "none"
    return "\n".join(json.dumps(dict(c), sort_keys=True, ensure_ascii=False) for c in calls)


def render_prompt(case: Mapping, labelled: Sequence[tuple[str, Output]]) -> str:
    """The judge's prompt: the case, then each output under its blind id, in the given order."""
    blocks = [
        f'<output id="{blind_id}">\n<tool_calls>\n{_calls_text(output.tool_calls)}\n'
        f"</tool_calls>\n<reply>\n{output.reply}\n</reply>\n</output>"
        for blind_id, output in labelled
    ]
    ids = ", ".join(blind_id for blind_id, _ in labelled)
    return (
        case_context(case)
        + "\n\n<outputs>\n"
        + "\n".join(blocks)
        + "\n</outputs>\n\n"
        + f"Score each of the {len(labelled)} outputs on its own. Output ids: {ids}.\n"
    )


# --------------------------------------------------------------------------- build


@dataclass(frozen=True, slots=True)
class BuildConfig:
    """What `build` was asked for."""

    root: Path
    out: Path
    persona: Mapping
    set: str
    effort: str = CALIBRATION_EFFORT
    seed: int = 0
    cuts: frozenset[int] = frozenset()


@dataclass
class BuildResult:
    """New records, and counts by set: invocations, judgments, outputs skipped by reason."""

    records: list[dict] = field(default_factory=list)
    invocations: Counter = field(default_factory=Counter)
    judgments: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)
    cuts: tuple[int, ...] = ()
    wave: int = 1

    def line(self) -> str:
        """Counts only, never case text, so the CLI can print it."""

        def part(counter: Counter) -> str:
            return ", ".join(f"{k} {v}" for k, v in sorted(counter.items())) or "none"

        return (
            f"wave {self.wave}; invocations: {part(self.invocations)}; judgments: "
            f"{part(self.judgments)}; cuts: {','.join(map(str, self.cuts)) or 'none'}; "
            f"skipped: {part(self.skipped)}"
        )


class _Writer:
    """Writes one plan's invocations, drawing blind ids unique within the plan."""

    def __init__(self, config: BuildConfig, used: set[str]) -> None:
        self.config = config
        self.used = used
        self.system = rubric.system_text(config.persona)
        self.system_file = config.out / SYSTEM_FILE
        self.settings_file = config.out / SETTINGS_FILE
        self.records: list[dict] = []
        self.blind: list[dict] = []

    def prepare_shared(self) -> None:
        """Write the shared system text and settings; a later wave must match the first."""
        if self.system_file.exists():
            if self.system_file.read_text(encoding="utf-8") != self.system:
                raise InputError("the plan was built with another rubric or persona spec")
        else:
            _write_text(self.system_file, self.system)
        write_json(self.settings_file, SETTINGS)

    def blind_id(self, rng: random.Random) -> str:
        """A random token, unique in the plan, that says nothing about the output."""
        while True:
            token = f"o{rng.getrandbits(40):010x}"
            if token not in self.used:
                self.used.add(token)
                return token

    def _blind_row(self, blind_id: str, output: Output, **where: object) -> dict:
        return {
            "schema": BLIND_MAP,
            "blind_id": blind_id,
            **where,
            "case_id": output.case_id,
            "arm": output.arm,
            "condition": output.condition,
            "sample": output.sample,
            "variant": output.variant,
        }

    def invocation(
        self, case: Mapping, outputs: Sequence[Output], set_name: str, effort: str, wave: int
    ) -> None:
        """One case's run: outputs shuffled under fresh blind ids, seeded by set and wave."""
        case_id = case["case_id"]
        rng = random.Random(f"{self.config.seed}:{set_name}:{wave}:{case_id}")
        ordered = sorted(outputs, key=lambda o: o.key)
        rng.shuffle(ordered)
        labelled = [(self.blind_id(rng), output) for output in ordered]
        ids = sorted(blind_id for blind_id, _ in labelled)
        prompt = render_prompt(case, labelled)
        schema = rubric.answer_schema(ids, case["register"])
        key = run_key(JUDGE_ARM, effort, f"{set_name}-w{wave}", case_id)
        run_dir = self.config.out / key
        prompt_file, schema_file = run_dir / PROMPT_FILE, run_dir / SCHEMA_FILE
        _write_text(prompt_file, prompt)
        write_json(schema_file, schema)
        root = self.config.root
        record = {
            "schema": CC_RUN,
            "run_key": key,
            "kind": JUDGE_ARM,
            "model": JUDGE_MODEL,
            "effort": effort,
            "system_file": _relative(self.system_file, root),
            "prompt_file": _relative(prompt_file, root),
            "json_schema_file": _relative(schema_file, root),
            "settings_file": _relative(self.settings_file, root),
            "name_table": {},
            "history_mode": HISTORY_MODE,
            "departures": {},
            "tags": [],
            "case_id": case_id,
            "register": case["register"],
            "set": set_name,
            "wave": wave,
            "outputs": len(labelled),
            "persona_version": self.config.persona["version"],
            "request_sha256": sha256_hex(
                {"system": self.system, "prompt": prompt, "schema": schema}
            ),
        }
        errors = validate(CC_RUN, record)
        if errors:
            raise InputError(f"a judge run record does not validate: {errors}")
        self.records.append(record)
        for position, (blind_id, output) in enumerate(labelled):
            self.blind.append(
                self._blind_row(
                    blind_id,
                    output,
                    run_key=key,
                    position=position,
                    set=set_name,
                    wave=wave,
                    effort=effort,
                )
            )

    def labels_sheet(self, cases: Mapping[str, Mapping], outputs: Sequence[Output]) -> list[dict]:
        """The blank `judge-labels/1` sheet, under blind ids of its own, in shuffled order."""
        rng = random.Random(f"{self.config.seed}:{SET_LABELS}")
        ordered = sorted(outputs, key=lambda o: o.key)
        rng.shuffle(ordered)
        sheet = []
        for position, output in enumerate(ordered):
            blind_id = self.blind_id(rng)
            case = cases[output.case_id]
            self.blind.append(
                self._blind_row(
                    blind_id,
                    output,
                    run_key=None,
                    position=position,
                    set=SET_LABELS,
                    wave=1,
                    effort=None,
                )
            )
            sheet.append(
                {
                    "schema": JUDGE_LABELS,
                    "blind_id": blind_id,
                    "register": case["register"],
                    "gold_kind": case["gold"]["kind"],
                    "context": case_context(case),
                    "output": {"reply": output.reply, "tool_calls": list(output.tool_calls)},
                    "labels": {name: None for name in (*rubric.DIM_NAMES, "drift_kind")},
                }
            )
        return sheet


def _case_index(cases: Iterable[Mapping]) -> dict[str, Mapping]:
    index: dict[str, Mapping] = {}
    for number, case in enumerate(cases, 1):
        gold = case.get("gold")
        if (
            not isinstance(case.get("case_id"), str)
            or case.get("split") not in SPLITS
            or case.get("register") not in REGISTERS
            or not isinstance(case.get("turn"), str)
            or not isinstance(gold, Mapping)
            or not isinstance(gold.get("kind"), str)
        ):
            raise InputError(f"case {number} lacks an id, split, register, turn or gold kind")
        if case["case_id"] in index:
            raise InputError(f"case {number} repeats a case id")
        index[case["case_id"]] = case
    return index


def _grade_index(grades: Iterable[Mapping]) -> dict[tuple, Mapping]:
    index: dict[tuple, Mapping] = {}
    for grade in grades:
        if grade.get("site") != "case":
            continue
        key = (grade["case_id"], grade["arm"], grade["condition"], grade["sample"])
        if key in index:
            raise InputError("a case grade repeats; pass the greedy grades, not production ones")
        index[key] = grade
    return index


def _judged_index(judged: Iterable[Mapping]) -> dict[tuple, Mapping]:
    """The first-pass test judgments by output; the repeat's do not move a gate."""
    index: dict[tuple, Mapping] = {}
    for row in judged:
        if row.get("set", SET_TEST) != SET_TEST:
            continue
        key = (row["case_id"], row["arm"], row["condition"], row["sample"], row["variant"])
        index[key] = row["scores"]
    return index


def _identity(row: Mapping) -> tuple:
    return (row["case_id"], row["arm"], row["condition"], row["sample"], row["variant"])


def build(
    cases: Iterable[Mapping],
    runs: Iterable[Mapping],
    grades: Iterable[Mapping],
    judged: Iterable[Mapping],
    config: BuildConfig,
) -> BuildResult:
    """Plan and write the judge runs for `config.set`; return the new records and counts.

    Raises:
        InputError: An unknown set, effort or cut, a case without the fields the prompt
            needs, a repeated grade, or a plan that cannot be extended.
    """
    if config.set not in BUILD_SETS:
        raise InputError(f"unknown judge set {config.set!r}")
    if config.effort not in EFFORTS:
        raise InputError(f"unknown effort {config.effort!r}")
    unknown = sorted(set(config.cuts) - set(ALL_CUTS))
    if unknown:
        raise InputError(f"unknown cut number(s): {unknown}")
    case_index = _case_index(cases)
    outputs, skipped = outputs_from_runs(runs)
    skipped["unknown_case"] += sum(1 for key in outputs if key[0] not in case_index)
    plan_file, blind_file = config.out / PLAN_FILE, config.out / BLIND_MAP_FILE
    old_records = read_jsonl(plan_file) if plan_file.exists() else []
    old_blind = read_jsonl(blind_file) if blind_file.exists() else []
    if config.set == SET_CALIBRATION and old_records:
        raise InputError("the calibration plan already exists; build it into a new --out")
    if any(r.get("set") not in (SET_TEST, SET_REPEAT) for r in old_records):
        raise InputError("--out holds another set's plan")
    evidence = Evidence(_grade_index(grades), _judged_index(judged))

    writer = _Writer(config, {row["blind_id"] for row in old_blind})
    writer.prepare_shared()
    result = BuildResult(
        skipped=+skipped, cuts=tuple(c for c in sorted(config.cuts) if c in JUDGE_CUTS)
    )
    if config.set == SET_TEST:
        result.wave = 1 + max((r["wave"] for r in old_records), default=0)
        planned = {_identity(row) for row in old_blind if row["set"] == SET_TEST}
        selected = select_test(outputs, case_index, evidence, config.cuts, planned)
        for case_id in sorted(selected):
            writer.invocation(
                case_index[case_id], selected[case_id], SET_TEST, config.effort, result.wave
            )
        if result.wave == 1 and CUT_REPEAT not in config.cuts:
            rng = random.Random(f"{config.seed}:{SET_REPEAT}")
            pool = sorted(selected)
            for case_id in sorted(rng.sample(pool, round(REPEAT_SHARE * len(pool)))):
                writer.invocation(
                    case_index[case_id], selected[case_id], SET_REPEAT, config.effort, 1
                )
    else:
        chosen, labelled = select_calibration(outputs, case_index, config.seed)
        for set_name, effort, group in (
            (SET_CALIBRATION, CALIBRATION_EFFORT, chosen),
            (SET_LABELLED, LABELLED_EFFORT, labelled if CUT_MEDIUM not in config.cuts else []),
        ):
            by_case: dict[str, list[Output]] = {}
            for output in group:
                by_case.setdefault(output.case_id, []).append(output)
            for case_id in sorted(by_case):
                writer.invocation(case_index[case_id], by_case[case_id], set_name, effort, 1)
        write_jsonl(config.out / LABELS_FILE, writer.labels_sheet(case_index, labelled))

    write_jsonl(plan_file, [*old_records, *writer.records])
    write_jsonl(blind_file, [*old_blind, *writer.blind])
    result.records = writer.records
    for record in writer.records:
        result.invocations[record["set"]] += 1
        result.judgments[record["set"]] += record["outputs"]
    for name in (
        (SET_TEST, SET_REPEAT) if config.set == SET_TEST else (SET_CALIBRATION, SET_LABELLED)
    ):
        result.invocations[name] += 0
        result.judgments[name] += 0
    return result


# --------------------------------------------------------------------------- collect


ANSWERED, MALFORMED, NOT_RUN = "answered", "malformed", "not_run"


@dataclass
class CollectResult:
    """Unblinded judgments, ledger lines, cases missing, and counts by outcome."""

    judgments: list[dict] = field(default_factory=list)
    run_lines: list[dict] = field(default_factory=list)
    missing: list[dict] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)

    def line(self) -> str:
        """Counts only, so the CLI can print it."""
        detail = ", ".join(f"{k} {v}" for k, v in sorted(self.counts.items())) or "none"
        return f"collected {len(self.judgments)} judgments; runs: {detail}"


def read_events(path: Path) -> list[dict] | None:
    """The events of a raw output: stream-json lines, or one `--output-format json` document.

    Returns None when the file cannot be read as either.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        document = json.loads(text)
    except ValueError:
        document = None
    if isinstance(document, dict):
        return [document]
    if isinstance(document, list):
        return [event for event in document if isinstance(event, dict)]
    events = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            return None
        if isinstance(event, dict):
            events.append(event)
    return events


@dataclass(frozen=True, slots=True)
class Outcome:
    """One run's raw output, read: its status, answer items, result and model."""

    status: str
    items: tuple[Mapping, ...] = ()
    result: Mapping | None = None
    model: str | None = None


def read_outcome(path: Path, schema: Mapping, blind_ids: Sequence[str]) -> Outcome | None:
    """The outcome of the raw output at `path`, or None when there is none yet."""
    if not path.is_file():
        return None
    events = read_events(path)
    results = [e for e in events or [] if e.get("type") == "result"]
    if not results:
        return Outcome(NOT_RUN)
    result = results[-1]
    messages = _messages(events or [])
    seen = _models_seen(messages, result)
    model = _init_model(events or []) or (seen[0] if seen else None)
    if _limit_hit(result, messages) or (
        result.get("is_error") and "rejected" in _rate_statuses(events or [])
    ):
        return Outcome(NOT_RUN, result=result, model=model)
    answer = result.get("structured_output")
    if isinstance(answer, str):
        # An answer given as JSON text is read; text that is not JSON fails the schema.
        with contextlib.suppress(ValueError):
            answer = json.loads(answer)
    if result.get("is_error") or rubric.answer_errors(answer, schema, blind_ids):
        return Outcome(MALFORMED, result=result, model=model)
    return Outcome(ANSWERED, tuple(answer["judgments"]), result, model)


def _raw_path(raw: Path, key: str) -> Path:
    """`<key>.jsonl`, or `<key>.json` when only that exists."""
    stream, document = raw / f"{key}.jsonl", raw / f"{key}.json"
    return document if document.exists() and not stream.exists() else stream


def _outcome_of(
    run: Mapping, raw: Path, schema: Mapping, ids: Sequence[str], result: CollectResult
) -> Outcome | None:
    """A run's outcome; a stream that reached a result also gets its ledger line."""
    outcome = read_outcome(_raw_path(raw, run["run_key"]), schema, ids)
    if outcome is not None and outcome.result is not None:
        result.run_lines.append(_run_line(run, outcome))
    return outcome


def _run_line(record: Mapping, outcome: Outcome) -> dict:
    result = outcome.result or {}
    return {
        "run_key": record["run_key"],
        "kind": JUDGE_ARM,
        "model": JUDGE_MODEL,
        "effort": record["effort"],
        "set": record["set"],
        "case_id": record["case_id"],
        "judgments": len(outcome.items),
        "cost_usd": _number(result.get("total_cost_usd")),
        "usage": _usage(result),
        "status": outcome.status,
    }


def _unblind(record: Mapping, outcome: Outcome, rows: Mapping[str, Mapping]) -> list[dict]:
    usage = {**_usage(outcome.result or {}), "outputs_in_run": len(outcome.items)}
    judgments = []
    for item in outcome.items:
        row = rows[item["blind_id"]]
        judgments.append(
            {
                "schema": REC_JUDGE,
                "case_id": row["case_id"],
                "blind_id": item["blind_id"],
                "scores": {name: item[name] for name in (*rubric.DIM_NAMES, "drift_kind")},
                "model": outcome.model or record["model"],
                "effort": record["effort"],
                "usage": usage,
                "arm": row["arm"],
                "condition": row["condition"],
                "sample": row["sample"],
                "variant": row["variant"],
                "set": row["set"],
                "wave": row["wave"],
                "run_key": record["run_key"],
                "persona_version": record["persona_version"],
            }
        )
    return judgments


def _reask(root: Path, plan: Path, record: Mapping) -> dict:
    key = f"{record['run_key']}{REASK_SUFFIX}"
    if not RUN_KEY.fullmatch(key):
        raise InputError("a re-ask run key breaks the cc-run/1 pattern")
    try:
        prompt = (root / record["prompt_file"]).read_text(encoding="utf-8") + "\n" + REASK_NOTE
    except (OSError, UnicodeDecodeError):
        raise InputError("a judge run's prompt file cannot be read") from None
    prompt_file = plan / key / PROMPT_FILE
    _write_text(prompt_file, prompt)
    return {
        **record,
        "run_key": key,
        "prompt_file": _relative(prompt_file, root),
        "reask_of": record["run_key"],
        "request_sha256": sha256_hex({"reask_of": record["request_sha256"], "prompt": prompt}),
    }


def collect(root: Path, plan: Path, raw: Path, persona_version: str | None = None) -> CollectResult:
    """Read every run's answer, re-ask once, record missing cases, and unblind.

    Raises:
        InputError: The plan is unreadable, was built with another persona version, or a
            run's schema or prompt file cannot be read.
    """
    try:
        records = [r for r in read_jsonl(plan / PLAN_FILE) if r.get("kind") == JUDGE_ARM]
        blind = read_jsonl(plan / BLIND_MAP_FILE)
    except (OSError, RecordFileError):
        raise InputError("the judge plan or its blind map cannot be read") from None
    if persona_version is not None and any(
        r.get("persona_version") != persona_version for r in records
    ):
        raise InputError("the plan was built with another persona spec version")
    rows_by_key: dict[str, dict[str, Mapping]] = {}
    for row in blind:
        if row.get("run_key") is not None:
            rows_by_key.setdefault(row["run_key"], {})[row["blind_id"]] = row
    reasks = {r["reask_of"]: r for r in records if r.get("reask_of")}
    result = CollectResult()
    new_records: list[dict] = []
    for record in (r for r in records if not r.get("reask_of")):
        rows = rows_by_key.get(record["run_key"], {})
        try:
            schema = json.loads((root / record["json_schema_file"]).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            raise InputError("a judge run's schema file cannot be read") from None
        ids = sorted(rows)
        first = _outcome_of(record, raw, schema, ids, result)
        if first is None or first.status == NOT_RUN:
            result.counts[NOT_RUN] += 1
            continue
        if first.status == ANSWERED:
            result.counts[ANSWERED] += 1
            result.judgments.extend(_unblind(record, first, rows))
            continue
        reask = reasks.get(record["run_key"])
        if reask is None:
            new_records.append(_reask(root, plan, record))
            result.counts["reask_written"] += 1
            continue
        second = _outcome_of(reask, raw, schema, ids, result)
        if second is None or second.status == NOT_RUN:
            result.counts["reask_pending"] += 1
        elif second.status == ANSWERED:
            result.counts[ANSWERED] += 1
            result.judgments.extend(_unblind(reask, second, rows))
        else:
            result.counts["missing"] += 1
            result.missing.append(
                {
                    "case_id": record["case_id"],
                    "run_key": record["run_key"],
                    "set": record["set"],
                    "wave": record["wave"],
                    "outputs": record["outputs"],
                    "reason": "malformed_twice",
                }
            )
    for name in (ANSWERED, NOT_RUN, "reask_written", "reask_pending", "missing"):
        result.counts[name] += 0
    if new_records:
        write_jsonl(plan / PLAN_FILE, [*read_jsonl(plan / PLAN_FILE), *new_records])
    write_jsonl(plan / MISSING_FILE, result.missing)
    return result


# --------------------------------------------------------------------------- calibrate


def cohen_kappa(first: Sequence[bool], second: Sequence[bool]) -> float | None:
    """Cohen's kappa of two raters' binary labels; None when chance agreement is total."""
    n = len(first)
    if n == 0 or n != len(second):
        return None
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    p_first, p_second = sum(map(bool, first)) / n, sum(map(bool, second)) / n
    chance = p_first * p_second + (1 - p_first) * (1 - p_second)
    if chance >= 1:
        return None
    return (observed - chance) / (1 - chance)


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for i in order[start : end + 1]:
            ranks[i] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def spearman(first: Sequence[float], second: Sequence[float]) -> float | None:
    """Spearman's rank correlation, ties averaged; None when either side is constant."""
    n = len(first)
    if n < 2 or n != len(second):
        return None
    a, b = _ranks(first), _ranks(second)
    mean_a, mean_b = sum(a) / n, sum(b) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b, strict=True))
    var_a = sum((x - mean_a) ** 2 for x in a)
    var_b = sum((y - mean_b) ** 2 for y in b)
    if var_a == 0 or var_b == 0:
        return None
    return cov / math.sqrt(var_a * var_b)


def agreement(pairs: Sequence[tuple[Mapping, Mapping]]) -> dict[str, dict]:
    """Per dimension: the statistic, its value over the pairs both sides scored, and the gate."""
    report = {}
    for name in rubric.DIM_NAMES:
        both = [
            (a[name], b[name])
            for a, b in pairs
            if a.get(name) is not None and b.get(name) is not None
        ]
        firsts, seconds = [a for a, _ in both], [b for _, b in both]
        if name in rubric.BINARY_DIMS:
            statistic, value = "kappa", cohen_kappa(firsts, seconds)
        else:
            statistic, value = "spearman", spearman(firsts, seconds)
        report[name] = {
            "statistic": statistic,
            "n": len(both),
            "value": None if value is None else round(value, 4),
            "passes": value is not None and value >= GATE,
        }
    return report


def _label_errors(line: Mapping) -> list[str]:
    labels = line.get("labels")
    if not isinstance(labels, Mapping) or line.get("register") not in REGISTERS:
        return ["$: not a judge-labels/1 line"]
    item = {"blind_id": line.get("blind_id"), **labels}
    schema = rubric.item_schema([str(line.get("blind_id"))], line["register"])
    return rubric.schema_errors(schema, item) or rubric.judgment_errors(item, "$")


def calibrate(
    judged: Iterable[Mapping],
    labels: Sequence[Mapping] | None = None,
    plan: Path | None = None,
) -> dict:
    """Agreement with Raj's labels per effort, the use gate, and the repeat's agreement.

    Raises:
        InputError: Labels given without a readable plan, or a label's blind id that the
            plan's labels sheet does not hold.
    """
    judged = list(judged)
    report: dict = {"gate": GATE, "efforts": {}, "use": {}, "labels": None, "repeat": None}
    if labels is not None:
        if plan is None:
            raise InputError("--labels needs --plan, whose blind map holds the sheet's ids")
        try:
            blind = read_jsonl(plan / BLIND_MAP_FILE)
        except (OSError, RecordFileError):
            raise InputError("the calibration plan's blind map cannot be read") from None
        sheet_ids = {row["blind_id"]: _identity(row) for row in blind if row["set"] == SET_LABELS}
        truth: dict[tuple, Mapping] = {}
        counts = Counter(filled=0, unfilled=0)
        for line in labels:
            identity = sheet_ids.get(line.get("blind_id"))
            if identity is None:
                raise InputError("a label's blind id is not on the plan's labels sheet")
            if _label_errors(line):
                counts["unfilled"] += 1
                continue
            counts["filled"] += 1
            truth[identity] = line["labels"]
        report["labels"] = dict(counts)
        by_effort: dict[str, list[tuple[Mapping, Mapping]]] = {}
        for row in judged:
            if row.get("set") in (SET_CALIBRATION, SET_LABELLED) and _identity(row) in truth:
                by_effort.setdefault(row["effort"], []).append(
                    (row["scores"], truth[_identity(row)])
                )
        efforts = [e for e in EFFORTS if e in by_effort]
        report["efforts"] = {e: agreement(by_effort[e]) for e in efforts}
        report["use"] = {
            name: next((e for e in efforts if report["efforts"][e][name]["passes"]), None)
            for name in rubric.DIM_NAMES
        }
    firsts = {_identity(r): r["scores"] for r in judged if r.get("set") == SET_TEST}
    pairs = [
        (firsts[_identity(r)], r["scores"])
        for r in judged
        if r.get("set") == SET_REPEAT and _identity(r) in firsts
    ]
    if pairs:
        report["repeat"] = agreement(pairs)
    return report


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.judge",
        description="Build, collect and calibrate the Opus judge's Claude Code runs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    build_p = sub.add_parser("build", help="write the blind judge runs")
    build_p.add_argument("--persona", required=True, type=Path, help="persona-spec/1 file")
    build_p.add_argument("--cases", required=True, type=Path)
    build_p.add_argument("--runs", required=True, type=Path, nargs="+")
    build_p.add_argument("--grades", type=Path, nargs="*", default=[])
    build_p.add_argument("--judged", type=Path, nargs="*", default=[], help="earlier waves")
    build_p.add_argument("--root", required=True, type=Path, help="the data home")
    build_p.add_argument("--out", required=True, type=Path, help="plan directory under --root")
    build_p.add_argument("--set", required=True, choices=BUILD_SETS)
    build_p.add_argument("--effort", choices=EFFORTS, default=CALIBRATION_EFFORT)
    build_p.add_argument("--seed", type=int, default=0)
    build_p.add_argument("--cuts", nargs="*", default=[], help="cut numbers from usage project")
    collect_p = sub.add_parser("collect", help="validate and unblind the answers")
    collect_p.add_argument("--persona", type=Path, default=None)
    collect_p.add_argument("--root", required=True, type=Path)
    collect_p.add_argument("--plan", required=True, type=Path)
    collect_p.add_argument("--raw", required=True, type=Path)
    collect_p.add_argument("--out", required=True, type=Path, help="rec-judge/1 lines")
    collect_p.add_argument("--runs-out", required=True, type=Path, help="usage record lines")
    cal_p = sub.add_parser("calibrate", help="agreement with Raj's labels, and the repeat's")
    cal_p.add_argument("--persona", type=Path, default=None)
    cal_p.add_argument("--judged", required=True, type=Path, nargs="+")
    cal_p.add_argument("--labels", type=Path, default=None)
    cal_p.add_argument("--plan", type=Path, default=None)
    cal_p.add_argument("--out", type=Path, default=None)
    return parser


def parse_cuts(tokens: Sequence[str]) -> frozenset[int]:
    """Cut numbers from `1,3` or `1 3`.

    Raises:
        InputError: A token is not a cut number D10 lists.
    """
    numbers = set()
    for token in (t for raw in tokens for t in re.split(r"[,\s]+", raw) if t):
        if not token.isdigit() or int(token) not in ALL_CUTS:
            raise InputError(f"--cuts takes D10's cut numbers {list(ALL_CUTS)}")
        numbers.add(int(token))
    return frozenset(numbers)


def _read_valid(paths: Sequence[Path], kind: str, what: str) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        try:
            rows.extend(read_jsonl(path))
        except (OSError, RecordFileError):
            raise InputError(f"{what} cannot be read") from None
    bad = sum(1 for row in rows if validate(kind, row))
    if bad:
        raise InputError(f"{what}: {bad} line(s) do not validate as {kind}")
    return rows


def _version(path: Path | None) -> str | None:
    return None if path is None else rubric.load_persona(path)["version"]


def _main_build(args: argparse.Namespace) -> int:
    root, out = args.root.resolve(), args.out.resolve()
    if not root.is_dir() or out == root or not out.is_relative_to(root):
        raise InputError("--root must be a directory and --out must lie under it")
    config = BuildConfig(
        root=root,
        out=out,
        persona=rubric.load_persona(args.persona),
        set=args.set,
        effort=args.effort,
        seed=args.seed,
        cuts=parse_cuts(args.cuts),
    )
    try:
        cases = read_jsonl(args.cases)
    except (OSError, RecordFileError):
        raise InputError("--cases cannot be read") from None
    runs = _read_valid(args.runs, REC_RUN, "--runs")
    grades = _read_valid(args.grades, REC_GRADE, "--grades")
    judged = _read_valid(args.judged, REC_JUDGE, "--judged")
    result = build(cases, runs, grades, judged, config)
    print(result.line())
    return EXIT_OK


def _main_collect(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    plan = args.plan.resolve()
    if not root.is_dir() or not plan.is_dir() or not args.raw.is_dir():
        raise InputError("--root, --plan and --raw must be directories")
    result = collect(root, plan, args.raw, _version(args.persona))
    write_jsonl(args.out, result.judgments)
    write_jsonl(args.runs_out, result.run_lines)
    print(result.line())
    left = sum(result.counts[k] for k in (NOT_RUN, "reask_written", "reask_pending", "missing"))
    return EXIT_PARTIAL if left else EXIT_OK


def _main_calibrate(args: argparse.Namespace) -> int:
    judged = _read_valid(args.judged, REC_JUDGE, "--judged")
    version = _version(args.persona)
    if version is not None and any(r.get("persona_version") != version for r in judged):
        raise InputError("--judged holds judgments made under another persona spec version")
    labels = None
    if args.labels is not None:
        try:
            labels = read_jsonl(args.labels)
        except (OSError, RecordFileError):
            raise InputError("--labels cannot be read") from None
    report = calibrate(judged, labels, args.plan.resolve() if args.plan else None)
    if not report["efforts"] and report["repeat"] is None:
        raise InputError("nothing to calibrate: no labelled judgments and no repeat pairs")
    if args.out is not None:
        write_json(args.out, report)
    print(json.dumps(report, sort_keys=True))
    unfilled = (report["labels"] or {}).get("unfilled", 0)
    return EXIT_PARTIAL if unfilled else EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_BAD_INPUT
    handlers = {"build": _main_build, "collect": _main_collect, "calibrate": _main_calibrate}
    try:
        return handlers[args.command](args)
    except (InputError, rubric.RubricError, RecordFileError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_BAD_INPUT


if __name__ == "__main__":
    sys.exit(main())
