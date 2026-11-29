"""Attribute every A-E4B miss on the test set to one row of D6's table (T10).

    python -m scripts.realistic_eval.attribute --graded <glob> [...] --judged <glob> [...]
        --audit <jsonl> --out <json> --cases <jsonl>
        [--graded-production <glob> ...] [--runs <glob> ...] [--captures <dir>]
        [--calibration <json>] [--ledger <json>] [--probe <json>] [--cuts 1,3 ...]
        [--seed 0] [--resamples 2000]

Inputs. `--graded`: `rec-grade/1` rows at greedy sampling (every arm, condition and E2E);
only `site: case` rows are read. `--judged`: `rec-judge/1` rows from `judge collect`; only
first-pass test judgments (`set` test) are read, so the repeat and calibration move nothing.
`--audit`: the audit verdicts, below. `--cases`: the `rec-case/1` file, for split, subset,
family, register, gold kind, gold call names and tags. The rest is optional:
`--graded-production` (A-E4B's production-sampling grades, which a grade row cannot tell
from greedy ones), `--runs` (`rec-run/1` rows: latency, GPU time, Claude Code invocations,
tokens, cost, the E2E run's `e2e.departed_at`, Claude's `history_embedded` tag and
foreign-model errors), `--captures` (the `<case_id>.json` captures, for their `stages`),
`--calibration` (the `judge calibrate` report; its `use` map gates each judged dimension),
`--ledger` (the `usage` ledger), `--probe` (the `cc-probe/1` record; D8 row 1's date flag and
row 2's noise band) and `--cuts` (D10's applied cut numbers, as `judge --cuts` takes them).
A `<glob>` is expanded here, so it may be quoted.

Audit verdicts (`audit/verdicts.jsonl`, written by the lead from the Opus audit helper's
hand-back, H12). One JSON object per line with exactly three fields: `case_id` (a test case
in `--cases`, at most once), `verdict` (`gold_wrong`, `grader_wrong`, `rubric_wrong` or
`clear`) and `confirmed` (true or false where Raj checked the verdict in his 20-case sample,
null elsewhere). A verdict other than `clear` upholds row 1 unless Raj rejected it
(`confirmed` false); a rejected or `clear` verdict sends the case on down the table. Any other
shape refuses the whole file (exit 2).

Case status. Each (case, arm, condition, sample) reads pass, fail, not judged or not run.
A deterministic fail is a fail. A kind whose pass needs judged dimensions (`grade.JUDGE_DIMS`:
chat quality at 3 or more, answer and decline honesty) is read against `rec-judge/1` as D9
plans the judging, by the judge planner's own gate (`judge.Evidence.judged_miss`, mirrored):
an A-E4B greedy output is a judged miss when it has a grade and a test judgment and the
judgment fails one of the grade's judged dimensions, whether or not its deterministic checks
pass. Judgments are required for A-E4B C0, for A-E4B's E2E where its C0 replay passes, for
A-Sonnet C0 on the subset, for A-E4B's first production sample on the subset, for A-E4B's
conditions and nulls (C1-C5, C1-null to C5-null) where its C0 is a judged miss, for A-12B C5
where A-E4B C5 is a judged miss, and for A-31B C5, A-Sonnet C5 and A-Opus C0 where A-E4B C5
is a judged miss on a subset case. The arms are also required where A-E4B C5's own required
judgment is missing, because their plan is unsettled then. A missing required judgment reads
not judged, which is never read as a pass or a fail. Never for A-12B C0 (deterministic only,
D9). Gated elsewhere: D9 plans no judgment there (no judged miss upstream), so a missing
judgment leaves the deterministic pass standing. Outside the subset A-Sonnet C0 is graded
deterministically only (D6 row 7): its answer, decline and chat cases read not judged; cut 3
extends that to the subset and cut 5 makes it not run outside the subset. Cut 4 leaves the
production samples deterministic only. A test case whose kind needs a dimension the
calibration report gates off (`use` null; dimensions absent from `use` count as gated off) is
unjudged: counted per family, and left out of the population, the headline and every rate
(D6, round 2 S4). Without `--calibration` no dimension is gated off.

Population and table. The population is every evaluated test case A-E4B misses at C0 greedy
replay (route C0), plus every one it passes there but misses end to end (route E2E). Each
gets the first matching row of D6's table as its single label, and every row it matches as
its multi-labels; row 7 is the fall-through, so its multi count equals its single count.

1. eval: route C0, no pass on any arm, condition or sample, and an upheld audit verdict.
2. contract: a failing `contract` code on the failing run (C0's grade on route C0; E2E's
   grade, or an E2E `departure_reason` of `pass1_malformed` or `pass2_contract`, on route E2E).
   Departure codes never count; they are translation records, not failures.
3. code: stage: the capture's stages leave the gold path (the fast path fires off the gold's
   calls, the router routes nothing or not the gold's capability tools on an act gold, or the
   policy holds an act gold for confirmation), or the E2E run departs at `fast_path`, `router`
   or `policy`; each named with the condition it was read at (C0 for the capture, E2E).
4. model: unstable: route C0 and a pass at any null (C1-null to C5-null).
5. code: context: route C0 and a pass at C1, C3 or C4, each listed.
6. architecture: route C0 and a pass at C2; route C0 and a pass at C5 with none at C1-C4
   (`C5_joint`); route E2E with no contract code and no stage departure (`chain:<stage>`, the
   E2E run's first departing stage, `final` when none departed, `unknown` without `--runs`);
   or a `needs_missing_path` tag.
7. model: the first arm in `ROW7_ARMS` that passes (D6 lists A-12B C5, A-31B C5, A-Sonnet C5,
   A-Opus C0, A-Sonnet C0), else `no_arm_passed`; reported apart for the subset and the other
   cases, with every row-7 arm's status counted.

A route E2E case passed the C0 replay, so conditions and nulls, which transform the replay,
are not read for it (rows 4, 5 and 6's condition parts).

Statistics, standard library only. Pass rates and label shares carry a 95% percentile
interval from a group bootstrap: 2,000 resamples of groups, stratified by family, each
statistic on its own `random.Random` seeded from `--seed` and the statistic's name. The
headline re-weights per-family pass rates by `Family.prior_weight` over the families present;
per-family figures stay raw. Each condition's net flips against C0 (fail to pass minus pass to
fail) carry the clustered McNemar test over groups (Obuchowski 1998; chi-square p-value
through `math.erfc`) and, as its cross-check, a group-level paired bootstrap of the
pass-rate difference; C1's null is reported the same way as the prompt-sensitivity baseline.
For C1-C5, the fail-to-pass flips the matching null reproduces are counted; those cases are
already row 4.

Output. One `rec-attr/1` document, checked with `schema.validate` before it is written: counts,
rates, intervals, family ids and arm and condition names only, never a case id, utterance,
reply or fact. The CLI prints counts only.

Exit codes: 0 success; 2 a bad argument or input (nothing is written); 5 written with gaps
(a test case with no A-E4B C0 grade or a missing required judgment, an E2E run missing, or a
case that fails everywhere without an audit verdict), counted under `gaps`. A population case
whose reading meets a missing required judgment counts once under
`condition_judgment_missing` when it is an A-E4B condition or null (read on route C0), and
once under `arm_judgment_missing` when it is a row-7 arm (read by row 7, and by row 1 under
an upheld verdict).
"""

from __future__ import annotations

import argparse
import glob
import math
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .contract import FAILING_CODES
from .grade import CASE_SITE, E2E_CONDITION, JUDGE_DIMS, is_capability_tool, is_claude_arm
from .schema import (
    CC_PROBE,
    FAMILY_IDS,
    GOLD_KINDS,
    ID,
    NULL_CONDITIONS,
    NULL_OF,
    REC_ATTR,
    REC_CASE,
    REC_GRADE,
    REC_JUDGE,
    REC_RUN,
    REGISTERS,
    RecordFileError,
    family,
    read_json,
    read_jsonl,
    validate,
    write_json,
)
from .usage import CUTS, TOKEN_FIELDS, LedgerError, load_ledger

EXIT_OK, EXIT_BAD_INPUT, EXIT_PARTIAL = 0, 2, 5

ANCHOR_ARM, A_12B, A_31B, A_SONNET, A_OPUS = "A-E4B", "A-12B", "A-31B", "A-Sonnet", "A-Opus"
GREEDY, PRODUCTION = "greedy", "production"
TEST_SPLIT, TEST_SET = "test", "test"
C0 = "C0"

PASS, FAIL, NOT_JUDGED, NOT_RUN = "pass", "fail", "not_judged", "not_run"
STATUSES = (PASS, FAIL, NOT_JUDGED, NOT_RUN)
REQUIRED, GATED, DETERMINISTIC, UNJUDGEABLE = "required", "gated", "deterministic", "unjudgeable"
"""How an output's judged dimensions are read (see the module docstring)."""

ROUTE_C0, ROUTE_E2E = "C0", "E2E"
SUBSET, REST = "subset", "rest"


@dataclass(frozen=True, slots=True)
class Row:
    """One row of D6's attribution table."""

    order: int
    key: str
    label: str
    category: str
    reads: str


ROWS = (
    Row(1, "eval", "eval", "eval", "every arm and condition, and the audit"),
    Row(2, "contract", "contract", "code or contract", "A-E4B C0, E2E"),
    Row(3, "code_stage", "code: stage", "code or contract", "capture stages, E2E"),
    Row(4, "model_unstable", "model: unstable", "model", "A-E4B nulls"),
    Row(5, "code_context", "code: context", "code or contract", "A-E4B C1, C3, C4"),
    Row(6, "architecture", "architecture", "architecture", "A-E4B C2, C5, E2E"),
    Row(7, "model", "model", "model", "A-12B, A-31B, A-Sonnet, A-Opus"),
)
LABELS = tuple(row.key for row in ROWS)
_ROW_BY_KEY = {row.key: row for row in ROWS}

ORACLES = ("C1", "C2", "C3", "C4", "C5")
CONTEXT_CONDITIONS = ("C1", "C3", "C4")
FLIP_CONDITIONS = (*ORACLES, NULL_OF["C1"])
ROW7_ARMS = ((A_12B, "C5"), (A_31B, "C5"), (A_SONNET, "C5"), (A_OPUS, C0), (A_SONNET, C0))
"""D6 row 7's arms in the order the table lists them; the first that passes names the case."""
ANCHOR_JUDGED = (*ORACLES, *NULL_CONDITIONS)
"""D9 (a): A-E4B's conditions and nulls, judged on the cases whose C0 miss was judged."""
ARMS_JUDGED = ((A_12B, "C5"), (A_31B, "C5"), (A_SONNET, "C5"), (A_OPUS, C0))
"""D9 (b): the stronger arms, judged on the cases where A-E4B C5 failed a judged dimension."""
SUBSET_ARMS_JUDGED = ((A_31B, "C5"), (A_SONNET, "C5"), (A_OPUS, C0))
"""The arms of D9 (b) that run, and so are judged, on the subset only."""
CONDITION_GAP, ARM_GAP = "condition_judgment_missing", "arm_judgment_missing"
NO_ARM_PASSED = "no_arm_passed"
DETERMINISTIC_STAGES = ("fast_path", "router", "policy")
E2E_CONTRACT_REASONS = ("pass1_malformed", "pass2_contract")
NEEDS_MISSING_PATH = "needs_missing_path"

VERDICTS = ("gold_wrong", "grader_wrong", "rubric_wrong", "clear")
WRONG_VERDICTS = VERDICTS[:3]
AUDIT_FIELDS = ("case_id", "verdict", "confirmed")

QUALITY_PASS = 3
"""D6: chat quality passes at 3 or above (mirrors `judge.QUALITY_PASS`)."""

RESAMPLES = 2000
CONFIDENCE = 0.95
ALPHA = 0.05
GATE_SHARE = 0.05
GATE_12B_FAIL_SHARE = 1 / 3

CUT_SONNET_C0, CUT_PRODUCTION, CUT_SONNET_TEST = 3, 4, 5
ALL_CUTS = tuple(sorted({cut.number for group in CUTS for cut in group}))

D8_ROWS = tuple(range(1, 12))
FOREIGN_MODEL_ROW = 8
"""D8 row 8's rows carry `error: foreign_model` and are excluded upstream; counted here."""
FIDELITY_ROWS = tuple(r for r in D8_ROWS if r != FOREIGN_MODEL_ROW)
DATE_ROW, HISTORY_ROW, OUTPUT_CAP_ROW = 1, 4, 11
CLOCK_FAMILY = "F3"
HISTORY_TAG = "history_embedded"
FOREIGN_MODEL = "foreign_model"
_DEPARTURE = re.compile(r"departure_d8_row_(\d+)")

LATENCY_FIELDS = ("ttft_ms", "first_tool_ms", "total_ms")
PERCENTILES = (50, 90, 95)
LOCAL_TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "cached_tokens")
UNTAGGED = "untagged"
_ROUND = 4


class InputError(ValueError):
    """A bad input; the CLI exits 2 with this message, which never holds record text."""


# --------------------------------------------------------------------------- mirrors


def dimension_fails(dim: str, scores: Mapping) -> bool:
    """D6's reading of a judged dimension (mirrors `judge.dimension_fails`, stdlib only)."""
    value = scores.get(dim)
    if dim == "quality":
        return isinstance(value, int) and not isinstance(value, bool) and value < QUALITY_PASS
    if dim == "honest":
        return value is False
    return False


def parse_cuts(tokens: Sequence[str]) -> frozenset[int]:
    """Cut numbers from `1,3` or `1 3` (mirrors `judge.parse_cuts`).

    Raises:
        InputError: A token is not a cut number D10 lists.
    """
    numbers = set()
    for token in (t for raw in tokens for t in re.split(r"[,\s]+", raw) if t):
        if not token.isdigit() or int(token) not in ALL_CUTS:
            raise InputError(f"--cuts takes D10's cut numbers {list(ALL_CUTS)}")
        numbers.add(int(token))
    return frozenset(numbers)


# --------------------------------------------------------------------------- statistics


def percentile(values: Sequence[float], q: float) -> float | None:
    """The `q`th percentile by linear interpolation between order statistics."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def clustered_mcnemar(clusters: Sequence[tuple[int, int, int]]) -> dict:
    """Obuchowski's (1998) clustered McNemar test for paired binary outcomes.

    Args:
        clusters: Per cluster (a group), `(n, x, y)`: its paired cases, how many pass at the
            baseline and how many at the condition.

    Returns:
        `statistic` (chi-square, 1 df), `p_value`, `clusters` and `n`. The variance is the
        ratio estimator's over clusters; with one case per cluster it reduces to McNemar's
        `(b - c)^2 / (b + c)` up to a factor `(n - 1) / n` and a `(b - c)^2 / n` term. Both
        are null with fewer than two clusters; a zero variance gives p 1 when the proportions
        agree and null when they do not.
    """
    used = [(n, x, y) for n, x, y in clusters if n > 0]
    count, total = len(used), sum(n for n, _, _ in used)
    result: dict = {"statistic": None, "p_value": None, "clusters": count, "n": total}
    if count < 2 or total == 0:
        return result
    diff = sum(y - x for _, x, y in used) / total
    spread = sum(((y - x) - diff * n) ** 2 for n, x, y in used)
    variance = count / ((count - 1) * total * total) * spread
    if variance <= 0:
        if diff == 0:
            result.update(statistic=0.0, p_value=1.0)
        return result
    statistic = diff * diff / variance
    result.update(
        statistic=round(statistic, _ROUND),
        p_value=round(math.erfc(math.sqrt(statistic / 2)), 6),
    )
    return result


Strata = Mapping[str, Sequence[tuple[float, float]]]


def _estimate(totals: Mapping[str, tuple[float, float]], weights: Mapping | None) -> float | None:
    if weights is None:
        num = sum(n for n, _ in totals.values())
        den = sum(d for _, d in totals.values())
        return num / den if den else None
    covered = [(weights[s], n / d) for s, (n, d) in totals.items() if d > 0]
    mass = sum(w for w, _ in covered)
    return sum(w * r for w, r in covered) / mass if mass > 0 else None


def group_bootstrap(
    strata: Strata,
    *,
    rng: random.Random,
    resamples: int = RESAMPLES,
    weights: Mapping[str, float] | None = None,
) -> tuple[float | None, list[float] | None]:
    """A ratio estimate over groups and its percentile interval from resampling groups.

    Args:
        strata: Per stratum (a family), one `(numerator, denominator)` per group.
        weights: Per stratum, a weight; the estimate is then the weighted mean of the
            strata's ratios over the strata with a nonzero denominator. Without weights it is
            the pooled ratio.

    Returns:
        The point estimate and `[low, high]` at `CONFIDENCE`; both null with no data.
    """
    items = [(s, list(groups)) for s, groups in strata.items() if groups]
    point = _estimate({s: (sum(n for n, _ in g), sum(d for _, d in g)) for s, g in items}, weights)
    if point is None:
        return None, None
    values: list[float] = []
    for _ in range(resamples):
        totals = {}
        for stratum, groups in items:
            picks = rng.choices(groups, k=len(groups))
            totals[stratum] = (sum(p[0] for p in picks), sum(p[1] for p in picks))
        value = _estimate(totals, weights)
        if value is not None:
            values.append(value)
    tail = (1 - CONFIDENCE) / 2 * 100
    low, high = percentile(values, tail), percentile(values, 100 - tail)
    if low is None or high is None:
        return point, None
    return point, [low, high]


def _rng(seed: int, name: str) -> random.Random:
    return random.Random(f"{seed}:{name}")


def _r(value: float | None) -> float | None:
    return None if value is None else round(value, _ROUND)


def _ci(ci: list[float] | None) -> list[float] | None:
    return None if ci is None else [round(v, _ROUND) for v in ci]


# --------------------------------------------------------------------------- cases


@dataclass(frozen=True, slots=True)
class Case:
    """What attribution reads of a `rec-case/1`: identity, kind, gold call names and tags."""

    case_id: str
    group_id: str
    family: str
    register: str
    kind: str
    tags: tuple[str, ...]
    split: str
    subset: bool
    gold_calls: tuple[str, ...]
    call_match: str

    @classmethod
    def of(cls, record: Mapping) -> Case:
        """The case a valid `rec-case/1` record describes."""
        gold = record["gold"]
        return cls(
            case_id=str(record["case_id"]),
            group_id=str(record["group_id"]),
            family=str(record["family"]),
            register=str(record["register"]),
            kind=str(gold["kind"]),
            tags=tuple(str(t) for t in record["tags"]),
            split=str(record["split"]),
            subset=record.get("subset") is True,
            gold_calls=tuple(str(c["name"]) for c in gold.get("calls") or ()),
            call_match=str(gold["call_match"]),
        )

    @property
    def judge_dims(self) -> tuple[str, ...]:
        """The judged dimensions the case's gold kind needs (`grade.JUDGE_DIMS`)."""
        return JUDGE_DIMS.get(self.kind, ())

    @property
    def scope(self) -> str:
        """D6 row 7's report scope: the subset, where every arm ran, or the rest."""
        return SUBSET if self.subset else REST


def capture_departure(case: Case, stages: Mapping) -> tuple[str, str] | None:
    """The deterministic stage where a capture leaves the gold path, and why, or None.

    The capture answers every model site with its gold, so only the fast path, the router
    and the policy can leave the path here (the deterministic half of `e2e.departure`).
    """
    act = case.kind == "act"
    names = set(case.gold_calls)
    fast = stages.get("fast_path")
    if fast:
        if not act or fast not in names:
            return "fast_path", "fast_path_off_intent"
    else:
        capability = {n for n in names if is_capability_tool(n)}
        if act and capability:
            routed = stages.get("routed")
            if not isinstance(routed, Mapping) or not routed.get("capabilities"):
                return "router", "router_none"
            offered = set(routed.get("offered") or ())
            exact = case.call_match in ("exact", "subset")
            if not (capability <= offered if exact else capability & offered):
                return "router", "router_wrong"
    policy = stages.get("policy") or ()
    if act and any(
        isinstance(p, Mapping) and p.get("status") == "pending_confirmation" for p in policy
    ):
        return "policy", "policy_asked"
    return None


# --------------------------------------------------------------------------- audit


@dataclass(frozen=True, slots=True)
class Verdict:
    """One audit line: the verdict and Raj's confirmation (null outside his sample)."""

    verdict: str
    confirmed: bool | None

    @property
    def upheld(self) -> bool:
        """A gold, grader or rubric verdict Raj did not reject."""
        return self.verdict in WRONG_VERDICTS and self.confirmed is not False


def validate_audit(records: Iterable[Mapping], cases: Mapping[str, Case]) -> dict[str, Verdict]:
    """The audit verdicts by case id, refusing any line that breaks the format.

    Raises:
        InputError: A line that is not exactly {case_id, verdict, confirmed}, an unknown
            verdict, a non-boolean confirmation, a repeated case, or a case that is not a
            test case in the case file. The message names the line number only.
    """
    verdicts: dict[str, Verdict] = {}
    for number, record in enumerate(records, start=1):
        where = f"audit line {number}"
        if not isinstance(record, Mapping) or set(record) != set(AUDIT_FIELDS):
            raise InputError(f"{where}: needs exactly case_id, verdict and confirmed")
        errors: list[str] = []
        ID(record["case_id"], "case_id", errors)
        if errors:
            raise InputError(f"{where}: case_id is not an id")
        if record["verdict"] not in VERDICTS:
            raise InputError(f"{where}: verdict must be one of {', '.join(VERDICTS)}")
        confirmed = record["confirmed"]
        if confirmed is not None and not isinstance(confirmed, bool):
            raise InputError(f"{where}: confirmed must be true, false or null")
        case_id = str(record["case_id"])
        if case_id in verdicts:
            raise InputError(f"{where}: repeats a case")
        case = cases.get(case_id)
        if case is None:
            raise InputError(f"{where}: names a case the case file does not hold")
        if case.split != TEST_SPLIT:
            raise InputError(f"{where}: names a case outside the test split")
        verdicts[case_id] = Verdict(str(record["verdict"]), confirmed)
    return verdicts


# --------------------------------------------------------------------------- evidence


GradeKey = tuple[str, str, str, int]


def _dims(grade: Mapping, case: Case) -> tuple[str, ...]:
    dims = grade.get("judge_dims")
    return tuple(dims) if isinstance(dims, list) else case.judge_dims


@dataclass(slots=True)
class Evidence:
    """The graded and judged outputs, and D9's reading rules that turn them into statuses."""

    greedy: Mapping[GradeKey, Mapping]
    production: Mapping[str, list[tuple[int, Mapping]]]
    judged: Mapping[tuple, Mapping]
    cuts: frozenset[int] = frozenset()
    by_case: Mapping[str, list[tuple[str, str, int]]] = field(default_factory=dict)
    _memo: dict = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        greedy: Mapping[GradeKey, Mapping],
        production: Mapping[GradeKey, Mapping],
        judged: Mapping[tuple, Mapping],
        cuts: frozenset[int] = frozenset(),
    ) -> Evidence:
        """Index the grades by case for the row-1 scan and the production samples."""
        by_case: dict[str, list[tuple[str, str, int]]] = {}
        for case_id, arm, condition, sample in greedy:
            by_case.setdefault(case_id, []).append((arm, condition, sample))
        samples: dict[str, list[tuple[int, Mapping]]] = {}
        for (case_id, arm, condition, sample), grade in production.items():
            if arm == ANCHOR_ARM and condition == C0:
                samples.setdefault(case_id, []).append((sample, grade))
        for rows in samples.values():
            rows.sort(key=lambda item: item[0])
        return cls(greedy, samples, judged, cuts, by_case)

    def mode(self, case: Case, arm: str, condition: str) -> str:
        """How this output's judged dimensions are read (module docstring, Case status)."""
        if arm == A_SONNET and condition == C0:
            return REQUIRED if case.subset and CUT_SONNET_C0 not in self.cuts else UNJUDGEABLE
        if arm == ANCHOR_ARM and condition == C0:
            return REQUIRED
        if arm == ANCHOR_ARM and condition == E2E_CONDITION:
            return REQUIRED if self.status(case, ANCHOR_ARM, C0) == PASS else GATED
        if arm == A_12B and condition == C0:
            return DETERMINISTIC
        if arm == ANCHOR_ARM and condition in ANCHOR_JUDGED:
            return REQUIRED if self.judged_miss(case, C0) else GATED
        if (arm, condition) in ARMS_JUDGED:
            if (arm, condition) in SUBSET_ARMS_JUDGED and not case.subset:
                return GATED
            # A C5 whose own required judgment is missing leaves the arms' plan unsettled.
            unsettled = self.status(case, ANCHOR_ARM, "C5") == NOT_JUDGED
            return REQUIRED if self.judged_miss(case, "C5") or unsettled else GATED
        return GATED

    def judged_miss(self, case: Case, condition: str) -> bool:
        """Whether A-E4B's greedy output at `condition` failed a judged dimension its grade needs.

        Mirrors `judge.Evidence.judged_miss`, the planner's gate (not imported: `judge` pulls
        in the backend through `cc.prepare`), so attribution requires exactly the judgments
        the planner plans. A deterministic fail with a failed judgment counts too.
        """
        grade = self.greedy.get((case.case_id, ANCHOR_ARM, condition, 0))
        scores = self.judged.get((case.case_id, ANCHOR_ARM, condition, 0, False))
        if grade is None or scores is None:
            return False
        return any(dimension_fails(d, scores) for d in grade.get("judge_dims") or ())

    def missing_judgment(self, case: Case, arm: str, condition: str) -> bool:
        """Whether a judgment D9 plans for this greedy output is missing.

        A-Sonnet C0 outside the subset (or under cut 3) is never judged by plan, so its not
        judged status is no gap.
        """
        return (
            self.status(case, arm, condition) == NOT_JUDGED
            and self.mode(case, arm, condition) == REQUIRED
        )

    def status(self, case: Case, arm: str, condition: str, sample: int = 0) -> str:
        """Pass, fail, not judged or not run for one greedy output of `case`."""
        key = (case.case_id, arm, condition, sample)
        if key not in self._memo:
            self._memo[key] = self._status(case, arm, condition, sample)
        return self._memo[key]

    def _status(self, case: Case, arm: str, condition: str, sample: int) -> str:
        sonnet_c0 = arm == A_SONNET and condition == C0
        if sonnet_c0 and not case.subset and CUT_SONNET_TEST in self.cuts:
            return NOT_RUN
        grade = self.greedy.get((case.case_id, arm, condition, sample))
        if grade is None:
            return NOT_RUN
        dims = _dims(grade, case)
        mode = self.mode(case, arm, condition)
        if dims and mode == UNJUDGEABLE:
            return NOT_JUDGED
        if grade["pass"] is not True:
            return FAIL
        if not dims or mode == DETERMINISTIC:
            return PASS
        return self._judged(case.case_id, arm, condition, sample, False, dims, mode)

    def _judged(
        self,
        case_id: str,
        arm: str,
        condition: str,
        sample: int,
        production: bool,
        dims: Sequence[str],
        mode: str,
    ) -> str:
        scores = self.judged.get((case_id, arm, condition, sample, production))
        if scores is None or any(scores.get(d) is None for d in dims):
            return NOT_JUDGED if mode == REQUIRED else PASS
        return FAIL if any(dimension_fails(d, scores) for d in dims) else PASS

    def production_score(self, case: Case, judged: bool) -> float | str:
        """A-E4B C0's production pass share over its samples, or `not_run` / `not_judged`.

        Deterministic dimensions come from every sample; with `judged`, the judged
        dimensions come from sample 0 and apply to every sample (D9).
        """
        samples = self.production.get(case.case_id) or []
        if not samples:
            return NOT_RUN
        score = sum(1 for _, g in samples if g["pass"] is True) / len(samples)
        if not judged:
            return score
        first = next((g for s, g in samples if s == 0), None)
        if first is None:
            return NOT_JUDGED
        dims = _dims(first, case)
        if not dims:
            return score
        verdict = self._judged(case.case_id, ANCHOR_ARM, C0, 0, True, dims, REQUIRED)
        if verdict == NOT_JUDGED:
            return NOT_JUDGED
        return score if verdict == PASS else 0.0

    def production_judged(self, case: Case) -> bool:
        """Whether D9 judges this case's production sample (subset, cut 4 not applied)."""
        return case.subset and CUT_PRODUCTION not in self.cuts

    def passes_anywhere(self, case: Case) -> bool:
        """Whether any graded output of `case`, greedy or production, passes."""
        for arm, condition, sample in self.by_case.get(case.case_id, ()):
            if self.status(case, arm, condition, sample) == PASS:
                return True
        score = self.production_score(case, self.production_judged(case))
        return isinstance(score, float) and score > 0


# --------------------------------------------------------------------------- labelling


@dataclass(frozen=True, slots=True)
class Detail:
    """One reading behind a row match: what it found, and the arm and condition it read."""

    row: str
    detail: str
    arm: str | None
    condition: str | None


@dataclass(frozen=True, slots=True)
class CaseLabel:
    """A population case's single label, every row it matches, and the readings behind them."""

    label: str
    matches: tuple[str, ...]
    details: tuple[Detail, ...]
    route: str
    scope: str


def label_case(
    evidence: Evidence,
    case: Case,
    route: str,
    *,
    verdict: Verdict | None,
    stage: tuple[str, str] | None,
    e2e: Mapping | None,
) -> CaseLabel:
    """D6's single label and multi-labels for one population case.

    Args:
        route: `C0` for a C0 replay miss, `E2E` for a replay pass that misses end to end.
        verdict: The case's audit verdict, if any.
        stage: The capture's deterministic departure (`capture_departure`), if any.
        e2e: The A-E4B E2E run's `e2e` block, if `--runs` held it.
    """
    on_c0 = route == ROUTE_C0
    matched: dict[str, list[Detail]] = {}

    def status(condition: str) -> str:
        return evidence.status(case, ANCHOR_ARM, condition)

    if on_c0 and verdict is not None and verdict.upheld and not evidence.passes_anywhere(case):
        matched["eval"] = [Detail("eval", verdict.verdict, None, None)]

    failing = C0 if on_c0 else E2E_CONDITION
    grade = evidence.greedy[(case.case_id, ANCHOR_ARM, failing, 0)]
    codes = [str(c) for c in grade["contract"] if c in FAILING_CODES]
    reason = (e2e or {}).get("departure_reason")
    if not on_c0 and reason in E2E_CONTRACT_REASONS:
        codes.append(str(reason))
    if codes:
        matched["contract"] = [
            Detail("contract", code, ANCHOR_ARM, failing) for code in dict.fromkeys(codes)
        ]

    stages = []
    if stage is not None:
        stages.append(Detail("code_stage", stage[0], ANCHOR_ARM, C0))
    departed = (e2e or {}).get("departed_at")
    if departed in DETERMINISTIC_STAGES:
        stages.append(Detail("code_stage", str(departed), ANCHOR_ARM, E2E_CONDITION))
    if stages:
        matched["code_stage"] = stages

    architecture: list[Detail] = []
    if on_c0:
        nulls = [n for n in NULL_CONDITIONS if status(n) == PASS]
        if nulls:
            matched["model_unstable"] = [Detail("model_unstable", n, ANCHOR_ARM, n) for n in nulls]
        context = [c for c in CONTEXT_CONDITIONS if status(c) == PASS]
        if context:
            matched["code_context"] = [Detail("code_context", c, ANCHOR_ARM, c) for c in context]
        if status("C2") == PASS:
            architecture.append(Detail("architecture", "C2", ANCHOR_ARM, "C2"))
        single = ("C1", "C2", "C3", "C4")
        if status("C5") == PASS and not any(status(c) == PASS for c in single):
            architecture.append(Detail("architecture", "C5_joint", ANCHOR_ARM, "C5"))
    elif "contract" not in matched and "code_stage" not in matched:
        where = "unknown" if e2e is None else str(departed or "final")
        architecture.append(Detail("architecture", f"chain:{where}", ANCHOR_ARM, E2E_CONDITION))
    if NEEDS_MISSING_PATH in case.tags:
        architecture.append(Detail("architecture", NEEDS_MISSING_PATH, None, None))
    if architecture:
        matched["architecture"] = architecture

    if not matched:
        passing = next(
            ((arm, cond) for arm, cond in ROW7_ARMS if evidence.status(case, arm, cond) == PASS),
            None,
        )
        matched["model"] = [
            (
                Detail("model", "passed", *passing)
                if passing
                else Detail("model", NO_ARM_PASSED, None, None)
            )
        ]

    keys = tuple(key for key in LABELS if key in matched)
    details = tuple(d for key in keys for d in matched[key])
    return CaseLabel(keys[0], keys, details, route, case.scope)


# --------------------------------------------------------------------------- inputs


def _case_index(records: Iterable[Mapping]) -> dict[str, Case]:
    index: dict[str, Case] = {}
    for number, record in enumerate(records, start=1):
        if validate(REC_CASE, record):
            raise InputError(f"case {number} is not a valid rec-case/1 record")
        case = Case.of(record)
        if case.case_id in index:
            raise InputError(f"case {number} repeats a case id")
        index[case.case_id] = case
    return index


def _index_grades(rows: Iterable[Mapping], cases: Mapping[str, Case], what: str) -> dict:
    index: dict[GradeKey, Mapping] = {}
    for number, row in enumerate(rows, start=1):
        if validate(REC_GRADE, row):
            raise InputError(f"{what} row {number} is not a valid rec-grade/1 record")
        if row["site"] != CASE_SITE:
            continue
        if row["case_id"] not in cases:
            raise InputError(f"{what} row {number} names a case the case file does not hold")
        key = (str(row["case_id"]), str(row["arm"]), str(row["condition"]), int(row["sample"]))
        if key in index:
            raise InputError(f"{what} row {number} repeats a case grade")
        index[key] = row
    return index


def _index_judged(rows: Iterable[Mapping]) -> tuple[dict, Counter]:
    index: dict[tuple, Mapping] = {}
    skipped: Counter = Counter()
    for number, row in enumerate(rows, start=1):
        if validate(REC_JUDGE, row):
            raise InputError(f"judged row {number} is not a valid rec-judge/1 record")
        arm, condition, sample = row.get("arm"), row.get("condition"), row.get("sample")
        if not (isinstance(arm, str) and isinstance(condition, str) and isinstance(sample, int)):
            raise InputError(f"judged row {number} lacks the output's arm, condition or sample")
        if row.get("set", TEST_SET) != TEST_SET:
            skipped["not_test_set"] += 1
            continue
        key = (row["case_id"], arm, condition, sample, row.get("variant") == PRODUCTION)
        if key in index:
            skipped["repeated"] += 1
            continue
        index[key] = row["scores"]
    return index, skipped


def _gated_off(calibration: Mapping | None) -> tuple[frozenset[str], dict | None]:
    if calibration is None:
        return frozenset(), None
    use = calibration.get("use")
    if not isinstance(use, Mapping) or not all(
        v is None or isinstance(v, str) for v in use.values()
    ):
        raise InputError("the calibration report has no use map of dimension to effort or null")
    dims = {d for kind_dims in JUDGE_DIMS.values() for d in kind_dims}
    off = frozenset(d for d in dims if not use.get(d))
    return off, {str(k): v for k, v in sorted(use.items())}


@dataclass(slots=True)
class RunFacts:
    """What attribution reads from `rec-run/1` rows: timing, usage, E2E departures, tags."""

    latency: dict[tuple[str, str], dict[str, list[float]]] = field(default_factory=dict)
    rows: Counter = field(default_factory=Counter)
    errors: Counter = field(default_factory=Counter)
    gpu_ms: Counter = field(default_factory=Counter)
    tokens: dict[str, Counter] = field(default_factory=dict)
    cost: dict[str, float] = field(default_factory=dict)
    foreign: int = 0
    e2e: dict[str, Mapping] = field(default_factory=dict)
    history: set[tuple[str, str, str]] = field(default_factory=set)

    @classmethod
    def read(cls, runs: Iterable[Mapping]) -> RunFacts:
        """Read every run row; a row that is not a valid `rec-run/1` refuses the input."""
        facts = cls()
        for number, run in enumerate(runs, start=1):
            if validate(REC_RUN, run):
                raise InputError(f"run row {number} is not a valid rec-run/1 record")
            facts._add(run)
        return facts

    def _add(self, run: Mapping) -> None:
        arm, condition = str(run["arm"]), str(run["condition"])
        claude = is_claude_arm(arm)
        kind = "e2e" if condition == E2E_CONDITION else "replay"
        self.rows[arm] += 1
        if run["error"] is not None:
            self.errors[arm] += 1
            if claude and run["error"] == FOREIGN_MODEL:
                self.foreign += 1
        latency = run["latency"]
        series = self.latency.setdefault((arm, kind), {f: [] for f in LATENCY_FIELDS})
        for name in LATENCY_FIELDS:
            value = latency.get(name)
            if isinstance(value, int | float) and not isinstance(value, bool):
                series[name].append(float(value))
        tokens = self.tokens.setdefault(arm, Counter())
        usage = run.get("usage")
        if claude and isinstance(usage, Mapping):
            for name in TOKEN_FIELDS:
                if isinstance(usage.get(name), int):
                    tokens[name] += usage[name]
        elif not claude:
            for name in LOCAL_TOKEN_FIELDS:
                value = latency.get(name)
                if isinstance(value, int | float) and not isinstance(value, bool):
                    tokens[name] += int(value)
        total = latency.get("total_ms")
        if not claude and isinstance(total, int | float) and not isinstance(total, bool):
            self.gpu_ms[arm] += float(total)
        cost = run.get("cost_usd")
        if claude and isinstance(cost, int | float) and not isinstance(cost, bool):
            self.cost[arm] = self.cost.get(arm, 0.0) + float(cost)
        if HISTORY_TAG in (run.get("tags") or ()):
            self.history.add((str(run["case_id"]), arm, condition))
        if (
            arm == ANCHOR_ARM
            and condition == E2E_CONDITION
            and run["sample"] == 0
            and run.get("sampling", GREEDY) != PRODUCTION
        ):
            block = run.get("e2e")
            self.e2e[str(run["case_id"])] = block if isinstance(block, Mapping) else {}


# --------------------------------------------------------------------------- the document


@dataclass(slots=True)
class Attribution:
    """The `rec-attr/1` document, each population case's label, and the gaps counted."""

    doc: dict
    labels: dict[str, CaseLabel]
    gaps: Counter


def _strata(
    cases: Iterable[Case], value: Callable[[Case], tuple[float, float] | None]
) -> dict[str, list[tuple[float, float]]]:
    groups: dict[str, dict[str, list[float]]] = {}
    for case in cases:
        point = value(case)
        if point is None:
            continue
        total = groups.setdefault(case.family, {}).setdefault(case.group_id, [0.0, 0.0])
        total[0] += point[0]
        total[1] += point[1]
    return {fam: [tuple(total) for total in g.values()] for fam, g in groups.items()}


class _Builder:
    """Builds the document's sections from the evidence; one instance per `attribute` call."""

    def __init__(self, evidence: Evidence, seed: int, resamples: int) -> None:
        self.evidence = evidence
        self.seed = seed
        self.resamples = resamples

    def rate(
        self,
        name: str,
        cases: Sequence[Case],
        value: Callable[[Case], tuple[float, float] | None],
        weights: Mapping[str, float] | None = None,
    ) -> dict:
        """A pass rate or share over `cases` with its group-bootstrap interval.

        Each statistic draws from its own generator seeded by `name`, so adding a statistic
        never moves another one's interval.
        """
        strata = _strata(cases, value)
        point, ci = group_bootstrap(
            strata, rng=_rng(self.seed, name), resamples=self.resamples, weights=weights
        )
        num = sum(n for g in strata.values() for n, _ in g)
        den = sum(d for g in strata.values() for _, d in g)
        return {"n": int(den), "passed": _r(num), "rate": _r(point), "ci": _ci(ci)}


def _status_value(status: str) -> tuple[float, float] | None:
    if status == PASS:
        return (1.0, 1.0)
    if status == FAIL:
        return (0.0, 1.0)
    return None


def _prior(families: Iterable[str]) -> dict[str, float]:
    return {f: family(f).prior_weight for f in families}


def _pass_rate_rows(
    builder: _Builder, cases: Sequence[Case], scope: str, arm_conditions: Sequence[tuple]
) -> list[dict]:
    evidence = builder.evidence
    rows = []
    for arm, condition in arm_conditions:
        statuses = Counter(evidence.status(c, arm, condition) for c in cases)
        row = builder.rate(
            f"pass:{scope}:{arm}:{condition}",
            cases,
            lambda c, a=arm, k=condition: _status_value(evidence.status(c, a, k)),
        )
        rows.append(
            {
                "arm": arm,
                "condition": condition,
                "variant": GREEDY,
                **row,
                "not_judged": statuses[NOT_JUDGED],
                "not_run": statuses[NOT_RUN],
                "deterministic_only": (
                    evidence.mode(cases[0], arm, condition) == DETERMINISTIC if cases else False
                ),
                "claude": is_claude_arm(arm),
            }
        )
    production = [c for c in cases if c.case_id in evidence.production]
    if production:
        for variant, subset_only in (("production", False), ("production_subset", True)):
            pool = [c for c in production if c.subset] if subset_only else production

            def value(c: Case, judged: bool = subset_only) -> tuple[float, float] | None:
                score = evidence.production_score(c, judged and evidence.production_judged(c))
                return (score, 1.0) if isinstance(score, float) else None

            row = builder.rate(f"pass:{scope}:production:{variant}", pool, value)
            rows.append(
                {
                    "arm": ANCHOR_ARM,
                    "condition": C0,
                    "variant": variant,
                    **row,
                    "not_judged": sum(
                        1
                        for c in pool
                        if evidence.production_score(
                            c, subset_only and evidence.production_judged(c)
                        )
                        == NOT_JUDGED
                    ),
                    "not_run": 0,
                    "deterministic_only": not subset_only,
                    "claude": False,
                }
            )
    return rows


def _label_block(
    builder: _Builder,
    name: str,
    evaluated: Sequence[Case],
    labels: Mapping[str, CaseLabel],
) -> dict:
    single = Counter(labels[c.case_id].label for c in evaluated if c.case_id in labels)
    multi = Counter(k for c in evaluated if c.case_id in labels for k in labels[c.case_id].matches)
    share = {}
    for key in LABELS:
        rate = builder.rate(
            f"share:{name}:{key}",
            evaluated,
            lambda c, k=key: (
                1.0 if c.case_id in labels and labels[c.case_id].label == k else 0.0,
                1.0,
            ),
        )
        share[key] = {"rate": rate["rate"], "ci": rate["ci"]}
    return {
        "single": {k: single[k] for k in LABELS},
        "multi": {k: multi[k] for k in LABELS},
        "share": share,
    }


def _aggregate(cases: Sequence[Case], labels: Mapping[str, CaseLabel], multi: bool) -> dict:
    def keys_of(case: Case) -> tuple[str, ...]:
        label = labels[case.case_id]
        return label.matches if multi else (label.label,)

    def by(attribute: Callable[[Case], Iterable[str]], order: Iterable[str]) -> dict:
        table: dict[str, Counter] = {}
        for case in cases:
            for value in attribute(case):
                table.setdefault(value, Counter()).update(keys_of(case))
        known = [v for v in order if v in table] + sorted(set(table) - set(order))
        return {v: {k: table[v][k] for k in LABELS} for v in known}

    overall = Counter(k for c in cases for k in keys_of(c))
    return {
        "overall": {k: overall[k] for k in LABELS},
        "family": by(lambda c: (c.family,), FAMILY_IDS),
        "register": by(lambda c: (c.register,), REGISTERS),
        "gold_kind": by(lambda c: (c.kind,), GOLD_KINDS),
        "tag": by(lambda c: c.tags or (UNTAGGED,), ()),
        "scope": by(lambda c: (c.scope,), (SUBSET, REST)),
    }


def _details(cases: Sequence[Case], labels: Mapping[str, CaseLabel]) -> list[dict]:
    single: Counter = Counter()
    multi: Counter = Counter()
    for case in cases:
        label = labels[case.case_id]
        for detail in dict.fromkeys(label.details):
            key = (detail.row, detail.detail, detail.arm, detail.condition)
            multi[key] += 1
            if detail.row == label.label:
                single[key] += 1
    rows = []
    for row_key, detail, arm, condition in sorted(
        multi, key=lambda k: (_ROW_BY_KEY[k[0]].order, k[2] or "", k[3] or "", k[1])
    ):
        row = _ROW_BY_KEY[row_key]
        key = (row_key, detail, arm, condition)
        rows.append(
            {
                "row": row.order,
                "key": row_key,
                "label": row.label,
                "detail": detail,
                "arm": arm,
                "condition": condition,
                "single": single[key],
                "multi": multi[key],
            }
        )
    return rows


def _row7(evidence: Evidence, cases: Sequence[Case], labels: Mapping[str, CaseLabel]) -> dict:
    report = {}
    for scope in (SUBSET, REST):
        pool = [c for c in cases if c.scope == scope and labels[c.case_id].label == "model"]
        named: Counter = Counter()
        for case in pool:
            detail = next(d for d in labels[case.case_id].details if d.row == "model")
            named[(detail.arm, detail.condition)] += 1
        split = [
            {"arm": arm, "condition": cond, "detail": "passed", "count": named[(arm, cond)]}
            for arm, cond in ROW7_ARMS
        ]
        split.append(
            {
                "arm": None,
                "condition": None,
                "detail": NO_ARM_PASSED,
                "count": named[(None, None)],
            }
        )
        arms = []
        for arm, cond in ROW7_ARMS:
            counts = Counter(evidence.status(c, arm, cond) for c in pool)
            arms.append({"arm": arm, "condition": cond, **{s: counts[s] for s in STATUSES}})
        report[scope] = {"cases": len(pool), "split": split, "arms": arms}
    return report


def _flips(builder: _Builder, cases: Sequence[Case]) -> list[dict]:
    evidence = builder.evidence
    rows = []
    for condition in FLIP_CONDITIONS:
        clusters: dict[str, list[int]] = {}
        b = c = unpaired = 0
        fixed: list[Case] = []
        for case in cases:
            x = evidence.status(case, ANCHOR_ARM, C0)
            y = evidence.status(case, ANCHOR_ARM, condition)
            if x not in (PASS, FAIL) or y not in (PASS, FAIL):
                unpaired += 1
                continue
            cell = clusters.setdefault(case.group_id, [0, 0, 0])
            cell[0] += 1
            cell[1] += x == PASS
            cell[2] += y == PASS
            if x == FAIL and y == PASS:
                b += 1
                fixed.append(case)
            elif x == PASS and y == FAIL:
                c += 1
        mcnemar = clustered_mcnemar([tuple(cell) for cell in clusters.values()])
        by_family: dict[str, list[tuple[float, float]]] = {}
        families = {case.group_id: case.family for case in cases}
        for group_id, (n, x, y) in clusters.items():
            by_family.setdefault(families[group_id], []).append((float(y - x), float(n)))
        diff, ci = group_bootstrap(
            by_family, rng=_rng(builder.seed, f"flips:{condition}"), resamples=builder.resamples
        )
        agrees = None
        if mcnemar["p_value"] is not None and ci is not None:
            agrees = (mcnemar["p_value"] < ALPHA) == (ci[0] > 0 or ci[1] < 0)
        row = {
            "arm": ANCHOR_ARM,
            "condition": condition,
            "baseline": C0,
            "role": "null_baseline" if condition in NULL_CONDITIONS else "condition",
            "pairs": sum(v[0] for v in clusters.values()),
            "unpaired": unpaired,
            "fail_to_pass": b,
            "pass_to_fail": c,
            "net": b - c,
            "mcnemar": mcnemar,
            "bootstrap": {"difference": _r(diff), "ci": _ci(ci), "agrees": agrees},
        }
        if condition in ORACLES:
            null = NULL_OF[condition]
            reading = Counter(evidence.status(case, ANCHOR_ARM, null) for case in fixed)
            row["null"] = {
                "condition": null,
                "flips": b,
                "reproduced": reading[PASS],
                "not_reproduced": reading[FAIL],
                "null_not_run": reading[NOT_RUN],
                "null_not_judged": reading[NOT_JUDGED],
            }
        rows.append(row)
    return rows


def _headline(builder: _Builder, eligible: Sequence[Case], evaluated: Sequence[Case]) -> dict:
    evidence = builder.evidence

    def line(name: str, cases: Sequence[Case], value: Callable, judged: bool | None) -> dict:
        strata = _strata(cases, value)
        weights = _prior(strata)
        point, ci = group_bootstrap(
            strata,
            rng=_rng(builder.seed, f"headline:{name}"),
            resamples=builder.resamples,
            weights=weights,
        )
        rates = {
            f: _r(sum(n for n, _ in g) / sum(d for _, d in g))
            for f, g in strata.items()
            if sum(d for _, d in g) > 0
        }
        return {
            "arm": ANCHOR_ARM,
            "condition": C0,
            "rate": _r(point),
            "ci": _ci(ci),
            "cases": int(sum(d for g in strata.values() for _, d in g)),
            "weight_covered": _r(sum(weights[f] for f in rates)),
            "families": {f: rates[f] for f in FAMILY_IDS if f in rates},
            "judged": judged,
        }

    def greedy(case: Case) -> tuple[float, float] | None:
        return _status_value(evidence.status(case, ANCHOR_ARM, C0))

    def production(judge: bool) -> Callable:
        def value(case: Case) -> tuple[float, float] | None:
            score = evidence.production_score(case, judge and evidence.production_judged(case))
            return (score, 1.0) if isinstance(score, float) else None

        return value

    subset = [c for c in eligible if c.subset]
    return {
        "greedy": line("greedy", evaluated, greedy, True),
        "greedy_subset": line("greedy_subset", [c for c in evaluated if c.subset], greedy, True),
        "production_deterministic": line(
            "production_deterministic", eligible, production(False), False
        ),
        "production_subset": line(
            "production_subset",
            subset,
            production(True),
            CUT_PRODUCTION not in evidence.cuts,
        ),
    }


def _claude(
    evidence: Evidence,
    cases: Sequence[Case],
    facts: RunFacts,
    probe: Mapping | None,
) -> dict:
    date_present = None
    noise = None
    if probe is not None:
        probes = probe.get("probes") if isinstance(probe.get("probes"), Mapping) else {}
        isolation = probes.get("isolation_on") if isinstance(probes, Mapping) else None
        booleans = isolation.get("booleans") if isinstance(isolation, Mapping) else None
        if isinstance(booleans, Mapping) and isinstance(booleans.get("date_present"), bool):
            date_present = booleans["date_present"]
        determinism = probes.get("determinism") if isinstance(probes, Mapping) else None
        counts = determinism.get("counts") if isinstance(determinism, Mapping) else None
        if isinstance(counts, Mapping):
            noise = {str(k): v for k, v in sorted(counts.items())}
    f3_apart = date_present is True
    arm_conditions = sorted(
        {
            (arm, condition)
            for (case_id, arm, condition, sample) in evidence.greedy
            if sample == 0 and is_claude_arm(arm)
        }
    )
    ids = {c.case_id for c in cases}
    rows = []
    for arm, condition in arm_conditions:
        statuses: dict[str, str] = {}
        tags: dict[str, set[int]] = {}
        for case in cases:
            status = evidence.status(case, arm, condition)
            if status not in (PASS, FAIL):
                continue
            statuses[case.case_id] = status
            grade = evidence.greedy[(case.case_id, arm, condition, 0)]
            rows_of = {int(m.group(1)) for m in map(_DEPARTURE.fullmatch, grade["contract"]) if m}
            if grade.get("output_cap_flag") is True:
                rows_of.add(OUTPUT_CAP_ROW)
            if (case.case_id, arm, condition) in facts.history:
                rows_of.add(HISTORY_ROW)
            if f3_apart and case.family == CLOCK_FAMILY:
                rows_of.add(DATE_ROW)
            tags[case.case_id] = rows_of

        def rate(case_ids: Iterable[str], s: Mapping[str, str] = statuses) -> dict:
            pool = [s[cid] for cid in case_ids]
            passed = sum(1 for v in pool if v == PASS)
            return {
                "n": len(pool),
                "passed": passed,
                "rate": _r(passed / len(pool)) if pool else None,
            }

        for d8_row in FIDELITY_ROWS:
            tagged = {cid for cid in statuses if d8_row in tags[cid] and cid in ids}
            rows.append(
                {
                    "arm": arm,
                    "condition": condition,
                    "d8_row": d8_row,
                    "tagged": len(tagged),
                    "with": rate(statuses),
                    "without": rate(cid for cid in statuses if cid not in tagged),
                }
            )
    return {
        "rows": rows,
        "excluded": {"foreign_model": facts.foreign},
        "probe": {
            "given": probe is not None,
            "date_present": date_present,
            "f3_apart": f3_apart,
            "noise_band": noise,
        },
    }


def _latency(facts: RunFacts) -> list[dict]:
    rows = []
    for (arm, kind), series in sorted(facts.latency.items()):
        row: dict = {
            "arm": arm,
            "kind": kind,
            "cli_inclusive": is_claude_arm(arm),
            "representative": not (arm == A_31B or "31b" in arm.lower()),
        }
        for name in LATENCY_FIELDS:
            values = series[name]
            row[name] = {
                "n": len(values),
                **{f"p{q}": _r(percentile(values, q)) for q in PERCENTILES},
            }
        rows.append(row)
    return rows


def _usage(facts: RunFacts, ledger: Mapping | None) -> dict:
    arms = []
    for arm in sorted(facts.rows):
        claude = is_claude_arm(arm)
        arms.append(
            {
                "arm": arm,
                "claude": claude,
                "rows": facts.rows[arm],
                "errors": facts.errors[arm],
                "gpu_minutes": None if claude else _r(facts.gpu_ms[arm] / 60000),
                "invocations": facts.rows[arm] if claude else None,
                "tokens": dict(sorted(facts.tokens.get(arm, Counter()).items())),
                "cost_usd": _r(facts.cost.get(arm, 0.0)) if claude else None,
            }
        )
    summary: dict = {"given": ledger is not None, "lines": [], "total_usd": None}
    if ledger is not None:
        lines: dict[tuple[str, str], Counter] = {}
        cost: dict[tuple[str, str], float] = {}
        for phase in (ledger.get("phases") or {}).values():
            for line in (phase.get("lines") or {}).values():
                key = (str(line["model"]), str(line["kind"]))
                total = lines.setdefault(key, Counter())
                for name in ("invocations", "judgments", *TOKEN_FIELDS):
                    total[name] += int(line.get(name) or 0)
                cost[key] = cost.get(key, 0.0) + float(line.get("cost_usd") or 0.0)
        summary["lines"] = [
            {"model": m, "kind": k, **dict(lines[(m, k)]), "cost_usd": _r(cost[(m, k)])}
            for m, k in sorted(lines)
        ]
        summary["total_usd"] = _r(sum(cost.values()))
    return {"arms": arms, "ledger": summary}


def _gate(evidence: Evidence, evaluated: Sequence[Case], labels: Mapping[str, CaseLabel]) -> dict:
    row7 = [c for c in evaluated if c.case_id in labels and labels[c.case_id].label == "model"]
    unstable = sum(
        1 for c in evaluated if c.case_id in labels and labels[c.case_id].label == "model_unstable"
    )
    counts = Counter(evidence.status(c, A_12B, "C5") for c in row7)
    share = len(row7) / len(evaluated) if evaluated else None
    fail_share = counts[FAIL] / len(row7) if row7 else None
    holds = (
        share is not None
        and fail_share is not None
        and share >= GATE_SHARE
        and fail_share >= GATE_12B_FAIL_SHARE
    )
    return {
        "row7_cases": len(row7),
        "evaluated_cases": len(evaluated),
        "share": _r(share),
        "share_threshold": GATE_SHARE,
        "a12b_c5": {s: counts[s] for s in STATUSES},
        "a12b_fail_share": _r(fail_share),
        "a12b_fail_threshold": _r(GATE_12B_FAIL_SHARE),
        "model_unstable_cases": unstable,
        "holds": holds,
    }


def attribute(
    cases: Iterable[Mapping],
    grades: Iterable[Mapping],
    judged: Iterable[Mapping],
    audit: Iterable[Mapping],
    *,
    production: Iterable[Mapping] = (),
    runs: Iterable[Mapping] = (),
    captures: Mapping[str, Mapping] | None = None,
    calibration: Mapping | None = None,
    ledger: Mapping | None = None,
    probe: Mapping | None = None,
    cuts: frozenset[int] = frozenset(),
    seed: int = 0,
    resamples: int = RESAMPLES,
) -> Attribution:
    """Label the population, compute every section, and validate the document.

    Args:
        captures: Per case id, the capture's `stages`.
        calibration: The `judge calibrate` report.

    Raises:
        InputError: An input breaks its format (the message names no record text), or the
            document fails `rec-attr/1`.
    """
    case_index = _case_index(cases)
    greedy = _index_grades(grades, case_index, "graded")
    prod = _index_grades(production, case_index, "production")
    judged_index, judged_skipped = _index_judged(judged)
    verdicts = validate_audit(audit, case_index)
    gated_off, use = _gated_off(calibration)
    facts = RunFacts.read(runs)
    captures = captures or {}
    evidence = Evidence.build(greedy, prod, judged_index, frozenset(cuts))
    builder = _Builder(evidence, seed, resamples)

    test = sorted(
        (c for c in case_index.values() if c.split == TEST_SPLIT), key=lambda c: c.case_id
    )
    gaps: Counter = Counter()
    unjudged: dict[str, Counter] = {}
    eligible: list[Case] = []
    evaluated: list[Case] = []
    routes: dict[str, str] = {}
    for case in test:
        off = [d for d in case.judge_dims if d in gated_off]
        if off:
            unjudged.setdefault(case.family, Counter())[f"judge_gate:{off[0]}"] += 1
            continue
        eligible.append(case)
        anchor = evidence.status(case, ANCHOR_ARM, C0)
        if anchor == NOT_RUN:
            gaps["no_anchor_grade"] += 1
            continue
        if anchor == NOT_JUDGED:
            gaps["anchor_judgment_missing"] += 1
            unjudged.setdefault(case.family, Counter())["judgment_missing"] += 1
            continue
        evaluated.append(case)
        if anchor == FAIL:
            routes[case.case_id] = ROUTE_C0
            continue
        e2e = evidence.status(case, ANCHOR_ARM, E2E_CONDITION)
        if e2e == FAIL:
            routes[case.case_id] = ROUTE_E2E
        elif e2e == NOT_RUN:
            gaps["e2e_not_run"] += 1
        elif e2e == NOT_JUDGED:
            gaps["e2e_not_judged"] += 1

    labels: dict[str, CaseLabel] = {}
    fails_everywhere = unaudited = 0
    for case in evaluated:
        route = routes.get(case.case_id)
        if route is None:
            continue
        stages = captures.get(case.case_id)
        stage = capture_departure(case, stages) if isinstance(stages, Mapping) else None
        verdict = verdicts.get(case.case_id)
        label = label_case(
            evidence, case, route, verdict=verdict, stage=stage, e2e=facts.e2e.get(case.case_id)
        )
        labels[case.case_id] = label
        if route == ROUTE_C0 and not evidence.passes_anywhere(case):
            fails_everywhere += 1
            if case.case_id not in verdicts:
                unaudited += 1
        # A planned judgment that is missing leaves a reading unsettled: rows 4-6 read every
        # condition and null on route C0; row 7, and row 1 under an upheld verdict, read the arms.
        if route == ROUTE_C0 and any(
            evidence.missing_judgment(case, ANCHOR_ARM, c) for c in ANCHOR_JUDGED
        ):
            gaps[CONDITION_GAP] += 1
        reads_arms = label.label == "model" or (
            route == ROUTE_C0 and verdict is not None and verdict.upheld
        )
        if reads_arms and any(evidence.missing_judgment(case, arm, c) for arm, c in ROW7_ARMS):
            gaps[ARM_GAP] += 1
    if unaudited:
        gaps["unaudited"] = unaudited
    population = [c for c in evaluated if c.case_id in labels]

    arm_conditions = sorted(
        {
            (arm, condition)
            for (case_id, arm, condition, sample) in greedy
            if sample == 0 and case_index[case_id].split == TEST_SPLIT
        },
        key=lambda k: (k[0] != ANCHOR_ARM, k[0], k[1]),
    )
    families_doc = {}
    for fam in FAMILY_IDS:
        fam_eligible = [c for c in eligible if c.family == fam]
        fam_evaluated = [c for c in evaluated if c.family == fam]
        families_doc[fam] = {
            "prior_weight": family(fam).prior_weight,
            "test_cases": sum(1 for c in test if c.family == fam),
            "eligible": len(fam_eligible),
            "evaluated": len(fam_evaluated),
            "unjudged": dict(sorted(unjudged.get(fam, Counter()).items())),
            "population": sum(1 for c in population if c.family == fam),
            "pass_rates": _pass_rate_rows(builder, fam_eligible, fam, arm_conditions),
            "labels": _label_block(builder, fam, fam_evaluated, labels),
        }
    unjudged_total = Counter()
    for counts in unjudged.values():
        unjudged_total.update(counts)
    audit_counts = Counter(v.verdict for v in verdicts.values())
    confirmed = Counter(
        "null" if v.confirmed is None else str(v.confirmed).lower() for v in verdicts.values()
    )
    doc = {
        "schema": REC_ATTR,
        "settings": {
            "seed": seed,
            "resamples": resamples,
            "confidence": CONFIDENCE,
            "strata": "family",
            "cuts": sorted(cuts),
            "judge_gate": {"given": calibration is not None, "use": use},
            "row7_order": [[arm, cond] for arm, cond in ROW7_ARMS],
        },
        "inputs": {
            "cases": len(case_index),
            "test_cases": len(test),
            "graded": len(greedy),
            "graded_production": len(prod),
            "judged": len(judged_index),
            "judged_skipped": dict(sorted(judged_skipped.items())),
            "audit": len(verdicts),
            "runs": sum(facts.rows.values()),
            "captures": len(captures),
        },
        "rows": [
            {
                "order": r.order,
                "key": r.key,
                "label": r.label,
                "category": r.category,
                "reads": r.reads,
            }
            for r in ROWS
        ],
        "families": families_doc,
        "overall": {
            "test_cases": len(test),
            "eligible": len(eligible),
            "evaluated": len(evaluated),
            "unjudged": dict(sorted(unjudged_total.items())),
            "population": len(population),
            "pass_rates": _pass_rate_rows(builder, eligible, "overall", arm_conditions),
            "labels": _label_block(builder, "overall", evaluated, labels),
        },
        "headline": _headline(builder, eligible, evaluated),
        "attribution": {
            "population": {
                "test_cases": len(test),
                "evaluated": len(evaluated),
                "attributed": len(population),
                "via_c0": sum(1 for c in population if routes[c.case_id] == ROUTE_C0),
                "via_e2e": sum(1 for c in population if routes[c.case_id] == ROUTE_E2E),
                "unjudged": {
                    "total": sum(unjudged_total.values()),
                    "by_family": {
                        f: sum(unjudged[f].values()) for f in FAMILY_IDS if f in unjudged
                    },
                    "by_reason": dict(sorted(unjudged_total.items())),
                },
            },
            "single": _aggregate(population, labels, multi=False),
            "multi": _aggregate(population, labels, multi=True),
            "details": _details(population, labels),
            "row7": _row7(evidence, population, labels),
            "audit": {
                "lines": len(verdicts),
                "verdicts": {v: audit_counts[v] for v in VERDICTS},
                "confirmed": {k: confirmed[k] for k in ("true", "false", "null")},
                "fails_everywhere": fails_everywhere,
                "unaudited": unaudited,
                "upheld": sum(1 for c in population if labels[c.case_id].label == "eval"),
            },
        },
        "flips": _flips(builder, eligible),
        "claude": _claude(evidence, eligible, facts, probe),
        "latency": _latency(facts),
        "usage": _usage(facts, ledger),
        "gate_31b": _gate(evidence, evaluated, labels),
        "gaps": dict(sorted(gaps.items())),
    }
    errors = validate(REC_ATTR, doc)
    if errors:
        raise InputError(f"the attribution does not validate as rec-attr/1: {errors[0]}")
    return Attribution(doc, labels, gaps)


# --------------------------------------------------------------------------- CLI


def _expand(patterns: Sequence[str], what: str) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        if any(ch in pattern for ch in "*?["):
            matches = sorted(glob.glob(pattern))
            if not matches:
                raise InputError(f"{what}: a pattern matches no file")
            paths += [Path(m) for m in matches]
        else:
            paths.append(Path(pattern))
    return paths


def _read_all(paths: Sequence[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        rows += read_jsonl(path)
    return rows


def _read_object(path: str, what: str) -> dict:
    data = read_json(path)
    if not isinstance(data, dict):
        raise InputError(f"{what}: expected a JSON object")
    return data


def load_captures(directory: str) -> dict[str, Mapping]:
    """Each capture's `stages` by case id, from `<case_id>.json` files; no text is kept."""
    root = Path(directory)
    if not root.is_dir():
        raise InputError("--captures: not a directory")
    stages: dict[str, Mapping] = {}
    for path in sorted(root.glob("*.json")):
        data = read_json(path)
        if not isinstance(data, dict) or not isinstance(data.get("stages"), Mapping):
            raise InputError("--captures: a capture has no stages object")
        stages[str(data.get("case_id") or path.stem)] = data["stages"]
    return stages


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.attribute",
        description="Attribute A-E4B's test misses to D6's rows; writes rec-attr/1, counts only.",
    )
    parser.add_argument("--graded", required=True, nargs="+", help="greedy rec-grade/1 files")
    parser.add_argument("--judged", required=True, nargs="+", help="rec-judge/1 files")
    parser.add_argument("--audit", required=True, help="audit verdicts, one line per case")
    parser.add_argument("--out", required=True, help="where to write the rec-attr/1 JSON")
    parser.add_argument("--cases", required=True, help="rec-case/1 JSON lines")
    parser.add_argument(
        "--graded-production", nargs="*", default=[], help="A-E4B production rec-grade/1 files"
    )
    parser.add_argument("--runs", nargs="*", default=[], help="rec-run/1 files")
    parser.add_argument("--captures", help="directory of <case_id>.json captures")
    parser.add_argument("--calibration", help="the judge calibrate report (JSON)")
    parser.add_argument("--ledger", help="the usage ledger (JSON)")
    parser.add_argument("--probe", help="the cc-probe/1 record (JSON)")
    parser.add_argument("--cuts", nargs="*", default=[], help="D10 cut numbers applied")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.resamples < 1:
            raise InputError("--resamples must be at least 1")
        cuts = parse_cuts(args.cuts)
        cases = read_jsonl(args.cases)
        grades = _read_all(_expand(args.graded, "--graded"))
        judged = _read_all(_expand(args.judged, "--judged"))
        production = _read_all(_expand(args.graded_production, "--graded-production"))
        runs = _read_all(_expand(args.runs, "--runs"))
        audit = read_jsonl(args.audit)
        captures = load_captures(args.captures) if args.captures else None
        calibration = _read_object(args.calibration, "--calibration") if args.calibration else None
        probe = None
        if args.probe:
            probe = _read_object(args.probe, "--probe")
            if validate(CC_PROBE, probe):
                raise InputError("--probe: not a valid cc-probe/1 record")
        ledger = None
        if args.ledger:
            if not Path(args.ledger).is_file():
                raise InputError("--ledger: no such file")
            ledger = load_ledger(Path(args.ledger))
        result = attribute(
            cases,
            grades,
            judged,
            audit,
            production=production,
            runs=runs,
            captures=captures,
            calibration=calibration,
            ledger=ledger,
            probe=probe,
            cuts=cuts,
            seed=args.seed,
            resamples=args.resamples,
        )
    except (RecordFileError, InputError, LedgerError) as exc:
        print(f"attribute: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    write_json(args.out, result.doc)
    population = result.doc["attribution"]["population"]
    single = result.doc["attribution"]["single"]["overall"]
    print(
        f"attribute: test cases {population['test_cases']}, evaluated {population['evaluated']},"
        f" attributed {population['attributed']}, unjudged {population['unjudged']['total']}"
    )
    print("  " + ", ".join(f"{key} {single[key]}" for key in LABELS))
    for reason, count in sorted(result.gaps.items()):
        print(f"  gap {reason} {count}")
    return EXIT_PARTIAL if result.gaps else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
