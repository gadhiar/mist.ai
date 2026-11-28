"""The Claude Code usage ledger: measured cost per phase and the projection that keeps $50 (D10).

    python -m scripts.realistic_eval.usage record --ledger <json> --phase <name> --runs <jsonl>
        [--kind arm|judge]
    python -m scripts.realistic_eval.usage project --ledger <json> --phase <name>
        --envelope <usd> [--cut-line <usd>]

`record` adds parsed runs (`rec-run/1` lines from `cc parse`) to a phase: per model and kind,
invocations, judgments, `cost_usd` (Claude Code's `total_cost_usd`) and tokens. A run key
already recorded in the phase is skipped and counted, so re-recording a sitting is harmless.
A judge run line may carry `judgments` (outputs it scored); an arm run counts none.

`project` projects every remaining phase: `--phase` (the one about to start) and every phase
after it in `PHASES` order. A phase's remaining work is its planned invocations and judgments
(D10's counts, after any cut) less what is already recorded in it; its cost uses the measured
unit cost per model and kind where one exists (cost per invocation for an arm; cost per
judgment for the judge, invocation overhead included), else D10's 1-hour-write unit cost. The
projection is the cost already spent plus the remaining phases. Above the cut line ($45) the
cuts apply one at a time in D10's order until the projection is at or under it; above the
envelope after every cut the command exits 3 and Raj decides (Decision 3). It prints the
projection, the cuts applied and the remaining envelope, which is the `--stop-usd` value
`cc_run` takes for the next sitting. Counts only.

Standard library only. Exit 0 within the envelope, 2 on a bad argument or ledger, 3 above the
envelope after every cut.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .schema import RecordFileError, iter_jsonl, read_json, write_json

EXIT_OK, EXIT_BAD_INPUT, EXIT_OVER = 0, 2, 3
LEDGER = "usage-ledger/1"
ENVELOPE_USD = 50.0
CUT_LINE_USD = 45.0
KINDS = ("arm", "judge")
MODELS = ("sonnet", "opus")
TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)

UNIT_USD: dict[tuple[str, str], float] = {
    ("sonnet", "arm"): 0.0163,
    ("opus", "arm"): 0.0427,
    ("opus", "judge"): 0.0092,
}
"""D10's 1-hour-write unit cost per invocation."""
JUDGMENT_USD = 0.0074
"""D10's 1-hour-write unit cost per judgment, on top of the judge's per-invocation cost."""


@dataclass(frozen=True, slots=True)
class Line:
    """One model and kind's planned work in a phase."""

    model: str
    kind: str
    invocations: int
    judgments: int = 0


PHASES: dict[str, tuple[Line, ...]] = {
    # H7: about 50 probe invocations over both models.
    "h7-probes": (Line("sonnet", "arm", 25), Line("opus", "arm", 25)),
    # H8 Claude arms: A-Sonnet dev C0 at low (140) and medium (70); the A-Opus smoke (20).
    "h8-claude-dev": (Line("sonnet", "arm", 210), Line("opus", "arm", 20)),
    # H8 calibration: 140 dev cases at low (200 outputs), about 45 at medium (60 outputs).
    "h8-judge-calibration": (Line("opus", "judge", 185, 260),),
    # H11: A-Sonnet test C0 (560) and subset C5 (240); A-Opus subset C0 (240).
    "h11-claude-test": (Line("sonnet", "arm", 800), Line("opus", "arm", 240)),
    # H12: 560 test cases and 28 repeats; about 2,390 judgments (2,700 less calibration's).
    "h12-judge": (Line("opus", "judge", 588, 2390),),
}


@dataclass(frozen=True, slots=True)
class Cut:
    """One of D10's cuts: work dropped from a phase line."""

    number: int
    what: str
    phase: str
    model: str
    kind: str
    invocations: int
    judgments: int = 0


CUTS: tuple[tuple[Cut, ...], ...] = (
    (Cut(1, "drop the 5% repeat judgments", "h12-judge", "opus", "judge", 28, 50),),
    (
        Cut(2, "drop the medium-effort dev run", "h8-claude-dev", "sonnet", "arm", 70),
        Cut(2, "drop the medium calibration", "h8-judge-calibration", "opus", "judge", 45, 60),
    ),
    (Cut(3, "grade A-Sonnet C0 on the subset only", "h12-judge", "opus", "judge", 0, 240),),
    (Cut(4, "drop production-sample judging", "h12-judge", "opus", "judge", 0, 240),),
    (Cut(5, "cut A-Sonnet test C0 to the subset", "h11-claude-test", "sonnet", "arm", 320),),
)
"""D10's cuts in order; each entry is one cut, which may touch more than one phase."""


class LedgerError(ValueError):
    """A ledger or run file that cannot be used; the message names no run text."""


# --------------------------------------------------------------------------- ledger


def empty_ledger() -> dict:
    return {"schema": LEDGER, "phases": {}}


def load_ledger(path: Path) -> dict:
    """The ledger at `path`, or an empty one when the file does not exist yet.

    Raises:
        LedgerError: The file is not a usage ledger.
    """
    if not path.exists():
        return empty_ledger()
    try:
        data = read_json(path)
    except RecordFileError as exc:
        raise LedgerError(str(exc)) from None
    if not isinstance(data, dict) or data.get("schema") != LEDGER:
        raise LedgerError(f"{path}: not a {LEDGER} document")
    if not isinstance(data.get("phases"), dict) or set(data["phases"]) - set(PHASES):
        raise LedgerError(f"{path}: unknown or malformed phases")
    return data


def _bucket(phase: dict, model: str, kind: str) -> dict:
    lines = phase.setdefault("lines", {})
    return lines.setdefault(
        f"{model}/{kind}",
        {
            "model": model,
            "kind": kind,
            "invocations": 0,
            "judgments": 0,
            "cost_usd": 0.0,
            **{name: 0 for name in TOKEN_FIELDS},
        },
    )


def model_of(run: Mapping) -> str | None:
    for text in (run.get("model"), run.get("arm")):
        lowered = str(text or "").lower()
        for model in MODELS:
            if model in lowered:
                return model
    return None


def record_runs(ledger: dict, phase: str, runs: Iterable[Mapping], kind: str) -> dict[str, int]:
    """Add `runs` to `phase` in `ledger`; return counts (recorded, duplicate, unpriced).

    Raises:
        LedgerError: `phase` or `kind` is unknown, or a run names no model.
    """
    if phase not in PHASES or kind not in KINDS:
        raise LedgerError(f"unknown phase {phase!r} or kind {kind!r}")
    entry = ledger["phases"].setdefault(phase, {"lines": {}, "run_keys": []})
    keys = set(entry.setdefault("run_keys", []))
    counts = {"recorded": 0, "duplicate": 0, "unpriced": 0}
    for run in runs:
        key = run.get("run_key")
        if isinstance(key, str) and key in keys:
            counts["duplicate"] += 1
            continue
        model = model_of(run)
        if model is None:
            raise LedgerError("a run names no Claude model")
        bucket = _bucket(entry, model, kind)
        bucket["invocations"] += 1
        judgments = run.get("judgments")
        if kind == "judge" and isinstance(judgments, int) and judgments > 0:
            bucket["judgments"] += judgments
        cost = run.get("cost_usd")
        if isinstance(cost, int | float) and not isinstance(cost, bool):
            bucket["cost_usd"] = round(bucket["cost_usd"] + float(cost), 6)
        else:
            counts["unpriced"] += 1
        usage = run.get("usage") if isinstance(run.get("usage"), Mapping) else {}
        for name in TOKEN_FIELDS:
            value = usage.get(name)
            if isinstance(value, int) and not isinstance(value, bool):
                bucket[name] += value
        if isinstance(key, str):
            keys.add(key)
            entry["run_keys"].append(key)
        counts["recorded"] += 1
    return counts


# --------------------------------------------------------------------------- projection


def spent(ledger: Mapping) -> float:
    return round(
        sum(
            line["cost_usd"]
            for phase in ledger["phases"].values()
            for line in phase.get("lines", {}).values()
        ),
        6,
    )


def measured_units(ledger: Mapping) -> dict[tuple[str, str], float]:
    """Measured unit cost per (model, kind): per invocation for arms, per judgment for judges."""
    totals: dict[tuple[str, str], list[float]] = {}
    for phase in ledger["phases"].values():
        for line in phase.get("lines", {}).values():
            key = (line["model"], line["kind"])
            units = line["judgments"] if line["kind"] == "judge" else line["invocations"]
            total = totals.setdefault(key, [0.0, 0.0])
            total[0] += line["cost_usd"]
            total[1] += units
    return {key: cost / units for key, (cost, units) in totals.items() if units > 0 and cost > 0}


def _recorded(ledger: Mapping, phase: str, model: str, kind: str) -> tuple[int, int]:
    line = ledger["phases"].get(phase, {}).get("lines", {}).get(f"{model}/{kind}")
    return (line["invocations"], line["judgments"]) if line else (0, 0)


def line_cost(line: Line, done: tuple[int, int], units: Mapping[tuple[str, str], float]) -> float:
    """The cost of a line's remaining work."""
    invocations = max(0, line.invocations - done[0])
    judgments = max(0, line.judgments - done[1])
    measured = units.get((line.model, line.kind))
    if line.kind == "judge":
        if measured is not None:
            return judgments * measured
        return invocations * UNIT_USD[(line.model, line.kind)] + judgments * JUDGMENT_USD
    unit = measured if measured is not None else UNIT_USD[(line.model, line.kind)]
    return invocations * unit


@dataclass(frozen=True, slots=True)
class Projection:
    """A projection over the remaining phases, after the cuts it needed."""

    spent_usd: float
    remaining_usd: float
    cuts: tuple[int, ...]
    envelope_usd: float

    @property
    def total_usd(self) -> float:
        """Spent so far plus the projected remainder."""
        return round(self.spent_usd + self.remaining_usd, 4)

    @property
    def stop_usd(self) -> float:
        """The envelope left to spend: what `cc_run --stop-usd` takes."""
        return round(max(0.0, self.envelope_usd - self.spent_usd), 4)

    @property
    def over(self) -> bool:
        """Whether even every cut leaves the projection above the envelope."""
        return self.total_usd > self.envelope_usd


def remaining_phases(phase: str) -> tuple[str, ...]:
    names = tuple(PHASES)
    return names[names.index(phase) :]


def _plan_with(cuts: Sequence[int]) -> dict[str, list[Line]]:
    plan = {name: list(lines) for name, lines in PHASES.items()}
    for group in CUTS:
        for cut in group:
            if cut.number not in cuts:
                continue
            lines = plan[cut.phase]
            for i, line in enumerate(lines):
                if (line.model, line.kind) == (cut.model, cut.kind):
                    lines[i] = Line(
                        line.model,
                        line.kind,
                        max(0, line.invocations - cut.invocations),
                        max(0, line.judgments - cut.judgments),
                    )
    return plan


def _remaining(ledger: Mapping, phase: str, cuts: Sequence[int]) -> float:
    units = measured_units(ledger)
    plan = _plan_with(cuts)
    return sum(
        line_cost(line, _recorded(ledger, name, line.model, line.kind), units)
        for name in remaining_phases(phase)
        for line in plan[name]
    )


def project(
    ledger: Mapping,
    phase: str,
    envelope: float = ENVELOPE_USD,
    cut_line: float = CUT_LINE_USD,
) -> Projection:
    """Project the remaining phases, applying D10's cuts in order while above `cut_line`.

    Raises:
        LedgerError: `phase` is unknown.
    """
    if phase not in PHASES:
        raise LedgerError(f"unknown phase {phase!r}")
    already = spent(ledger)
    cuts: list[int] = []
    remaining = _remaining(ledger, phase, cuts)
    for group in CUTS:
        if already + remaining <= cut_line:
            break
        cuts.append(group[0].number)
        remaining = _remaining(ledger, phase, cuts)
    return Projection(already, round(remaining, 4), tuple(cuts), envelope)


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.usage",
        description="Record Claude Code usage per phase and project the envelope.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="add parsed runs to a phase")
    rec.add_argument("--ledger", required=True, type=Path)
    rec.add_argument("--phase", required=True, choices=tuple(PHASES))
    rec.add_argument("--runs", required=True, type=Path, help="rec-run/1 JSON lines")
    rec.add_argument("--kind", choices=KINDS, default="arm")
    proj = sub.add_parser("project", help="project every remaining phase")
    proj.add_argument("--ledger", required=True, type=Path)
    proj.add_argument("--phase", required=True, choices=tuple(PHASES))
    proj.add_argument("--envelope", required=True, type=float)
    proj.add_argument("--cut-line", type=float, default=CUT_LINE_USD)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_BAD_INPUT
    try:
        ledger = load_ledger(args.ledger)
        if args.command == "record":
            runs = [run for _, run in iter_jsonl(args.runs)]
            counts = record_runs(ledger, args.phase, runs, args.kind)
            write_json(args.ledger, ledger)
            print(
                f"recorded {counts['recorded']}, duplicate {counts['duplicate']}, "
                f"unpriced {counts['unpriced']}; spent ${spent(ledger):.2f}"
            )
            return EXIT_OK
        projection = project(ledger, args.phase, args.envelope, args.cut_line)
    except (LedgerError, RecordFileError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_BAD_INPUT
    print(
        json.dumps(
            {
                "phase": args.phase,
                "spent_usd": round(projection.spent_usd, 4),
                "remaining_usd": projection.remaining_usd,
                "projected_usd": projection.total_usd,
                "cuts": list(projection.cuts),
                "envelope_usd": args.envelope,
                "stop_usd": projection.stop_usd,
                "over_envelope": projection.over,
            },
            sort_keys=True,
        )
    )
    return EXIT_OVER if projection.over else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
