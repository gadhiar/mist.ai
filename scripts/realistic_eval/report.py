"""Render a `rec-attr/1` attribution into the counts-only markdown report (T10).

    python -m scripts.realistic_eval.report --attr <json> --out <md>

The report restates what `attribute` computed and adds nothing: counts, rates, intervals,
family ids, arm and condition names. It reads no case file, grade or run, so it cannot quote
an utterance, reply or fact; the attribution document it reads holds none either.

Rates print as percentages with their 95% group-bootstrap interval; a missing value prints as
`-`. Claude latency includes the Claude Code CLI around the model call, and A-31B's latency
comes from a host that is not the production one, so both are marked.

Exit codes: 0 written; 2 a missing or unreadable file, or a document that is not
`rec-attr/1` or lacks a section the report reads (nothing is written); 5 written from an
attribution that recorded gaps.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from .schema import REC_ATTR, RecordFileError, read_json, validate

EXIT_OK, EXIT_BAD_INPUT, EXIT_PARTIAL = 0, 2, 5

SECTIONS = (
    "settings",
    "rows",
    "families",
    "overall",
    "headline",
    "attribution",
    "flips",
    "claude",
    "latency",
    "usage",
    "gate_31b",
    "gaps",
)
HEADLINES = (
    ("greedy", "A-E4B C0 greedy, test set"),
    ("greedy_subset", "A-E4B C0 greedy, subset"),
    ("production_deterministic", "A-E4B C0 production sampling, deterministic dims"),
    ("production_subset", "A-E4B C0 production sampling, subset with judged dims"),
)
BREAKDOWNS = (
    ("family", "family"),
    ("register", "register"),
    ("gold_kind", "gold kind"),
    ("tag", "tag"),
    ("scope", "scope"),
)
DASH = "-"


class ReportError(ValueError):
    """The document cannot be rendered; the CLI exits 2 with this message."""


def _v(value: object) -> str:
    if value is None:
        return DASH
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _pct(rate: float | None) -> str:
    return DASH if rate is None else f"{rate * 100:.1f}%"


def _ci(ci: Sequence[float] | None) -> str:
    if not ci:
        return DASH
    return f"[{ci[0] * 100:.1f}, {ci[1] * 100:.1f}]"


def _signed_ci(ci: Sequence[float] | None) -> str:
    if not ci:
        return DASH
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def _table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(_v(cell) for cell in row) + " |" for row in rows]
    return lines


def _labels(doc: Mapping) -> dict[str, str]:
    return {row["key"]: row["label"] for row in doc["rows"]}


def _population(doc: Mapping) -> list[str]:
    population = doc["attribution"]["population"]
    settings = doc["settings"]
    gate = settings["judge_gate"]
    use = gate.get("use") or {}
    lines = ["## Population", ""]
    lines += _table(
        ("count", "cases"),
        (
            ("test cases", population["test_cases"]),
            ("evaluated", population["evaluated"]),
            ("unjudged", population["unjudged"]["total"]),
            ("attributed", population["attributed"]),
            ("missed at C0 replay", population["via_c0"]),
            ("passed C0 replay, missed end to end", population["via_e2e"]),
        ),
    )
    by_family = population["unjudged"]["by_family"]
    if by_family:
        lines += ["", "Unjudged by family:", ""]
        lines += _table(("family", "unjudged"), sorted(by_family.items()))
    lines += [
        "",
        f"Seed {settings['seed']}, {settings['resamples']} group resamples stratified by"
        f" {settings['strata']}; cuts applied: {', '.join(map(str, settings['cuts'])) or 'none'};"
        " judge gate: "
        + (
            ", ".join(f"{dim} {_v(effort) if effort else 'off'}" for dim, effort in use.items())
            if gate["given"]
            else "no calibration report given"
        )
        + ".",
        "",
    ]
    return lines


def _headline(doc: Mapping) -> list[str]:
    lines = [
        "## Headline",
        "",
        "Prior-weighted over the families present; per-family rates raw.",
        "",
    ]
    rows = []
    for key, name in HEADLINES:
        line = doc["headline"].get(key)
        if line is None:
            continue
        rows.append(
            (
                name,
                line["cases"],
                _pct(line["rate"]),
                _ci(line["ci"]),
                _pct(line["weight_covered"]),
            )
        )
    lines += _table(("line", "cases", "rate", "95% CI", "prior weight covered"), rows)
    families = doc["headline"]["greedy"]["families"]
    if families:
        lines += ["", "Greedy, raw by family:", ""]
        lines += _table(("family", "rate"), ((f, _pct(r)) for f, r in families.items()))
    return [*lines, ""]


def _attribution(doc: Mapping) -> list[str]:
    attribution = doc["attribution"]
    labels = _labels(doc)
    single, multi = attribution["single"], attribution["multi"]
    share = doc["overall"]["labels"]["share"]
    lines = ["## Attribution", "", "Single label (first match) and multi-label counts.", ""]
    lines += _table(
        ("row", "single", "multi", "share of evaluated", "95% CI"),
        (
            (
                labels[key],
                single["overall"][key],
                multi["overall"][key],
                _pct(share[key]["rate"]),
                _ci(share[key]["ci"]),
            )
            for key in labels
        ),
    )
    for key, name in BREAKDOWNS:
        table = single[key]
        if not table:
            continue
        lines += ["", f"Single labels by {name}:", ""]
        lines += _table(
            (name, *labels.values()),
            ((value, *(counts[k] for k in labels)) for value, counts in table.items()),
        )
    if attribution["details"]:
        lines += ["", "Readings behind each row:", ""]
        lines += _table(
            ("row", "detail", "arm", "condition", "single", "multi"),
            (
                (d["label"], d["detail"], d["arm"], d["condition"], d["single"], d["multi"])
                for d in attribution["details"]
            ),
        )
    return [*lines, ""]


def _row7(doc: Mapping) -> list[str]:
    lines = ["## Row 7", ""]
    for scope, report in doc["attribution"]["row7"].items():
        lines += [f"{scope.capitalize()}: {report['cases']} row-7 cases.", ""]
        lines += _table(
            ("arm", "condition", "detail", "cases"),
            ((s["arm"], s["condition"], s["detail"], s["count"]) for s in report["split"]),
        )
        lines += [""]
        lines += _table(
            ("arm", "condition", "pass", "fail", "not judged", "not run"),
            (
                (a["arm"], a["condition"], a["pass"], a["fail"], a["not_judged"], a["not_run"])
                for a in report["arms"]
            ),
        )
        lines += [""]
    return lines


def _audit(doc: Mapping) -> list[str]:
    audit = doc["attribution"]["audit"]
    lines = ["## Audit", ""]
    lines += _table(
        ("count", "cases"),
        (
            ("audit lines", audit["lines"]),
            *((f"verdict {k}", n) for k, n in audit["verdicts"].items()),
            *((f"confirmed {k}", n) for k, n in audit["confirmed"].items()),
            ("fail everywhere", audit["fails_everywhere"]),
            ("fail everywhere, unaudited", audit["unaudited"]),
            ("row 1 upheld", audit["upheld"]),
        ),
    )
    return [*lines, ""]


def _flips(doc: Mapping) -> list[str]:
    lines = [
        "## Net flips",
        "",
        "A-E4B against C0, over cases graded at both. Clustered McNemar over groups,"
        " cross-checked by a group-level paired bootstrap of the pass-rate difference.",
        "",
    ]
    rows = []
    for flip in doc["flips"]:
        mcnemar, boot = flip["mcnemar"], flip["bootstrap"]
        null = flip.get("null") or {}
        rows.append(
            (
                flip["condition"],
                flip["pairs"],
                flip["fail_to_pass"],
                flip["pass_to_fail"],
                f"{flip['net']:+d}",
                mcnemar["statistic"],
                mcnemar["p_value"],
                _signed_ci(boot["ci"]),
                boot["agrees"],
                null.get("condition"),
                null.get("reproduced"),
            )
        )
    lines += _table(
        (
            "condition",
            "pairs",
            "fail to pass",
            "pass to fail",
            "net",
            "X2",
            "p",
            "bootstrap 95% CI",
            "agree",
            "null",
            "flips the null reproduces",
        ),
        rows,
    )
    baseline = next((f for f in doc["flips"] if f.get("role") == "null_baseline"), None)
    if baseline is not None:
        lines += [
            "",
            f"{baseline['condition']} is the prompt-sensitivity baseline: net {baseline['net']:+d}.",
        ]
    return [*lines, ""]


def _pass_rows(rows: Iterable[Mapping]) -> list[str]:
    return _table(
        ("arm", "condition", "variant", "n", "rate", "95% CI", "not judged", "not run"),
        (
            (
                r["arm"],
                r["condition"],
                r["variant"],
                r["n"],
                _pct(r["rate"]),
                _ci(r["ci"]),
                r["not_judged"],
                r["not_run"],
            )
            for r in rows
        ),
    )


def _pass_rates(doc: Mapping) -> list[str]:
    return ["## Pass rates", "", *_pass_rows(doc["overall"]["pass_rates"]), ""]


def _families(doc: Mapping) -> list[str]:
    labels = _labels(doc)
    lines = ["## Families", ""]
    lines += _table(
        ("family", "prior", "test", "evaluated", "unjudged", "attributed", *labels.values()),
        (
            (
                fam,
                block["prior_weight"],
                block["test_cases"],
                block["evaluated"],
                sum(block["unjudged"].values()),
                block["population"],
                *(block["labels"]["single"][k] for k in labels),
            )
            for fam, block in doc["families"].items()
        ),
    )
    for fam, block in doc["families"].items():
        if block["pass_rates"]:
            lines += ["", f"{fam} pass rates:", "", *_pass_rows(block["pass_rates"])]
    return [*lines, ""]


def _claude(doc: Mapping) -> list[str]:
    claude = doc["claude"]
    probe = claude["probe"]
    lines = [
        "## Claude fidelity",
        "",
        "Each Claude arm's pass rate with and without the cases a D8 fidelity row tags."
        f" Foreign-model rows excluded upstream: {claude['excluded']['foreign_model']}."
        f" Probe given: {_v(probe['given'])}; date present: {_v(probe['date_present'])};"
        f" F3 reported apart: {_v(probe['f3_apart'])}.",
        "",
    ]
    rows = [
        (
            r["arm"],
            r["condition"],
            r["d8_row"],
            r["tagged"],
            _pct(r["with"]["rate"]),
            _pct(r["without"]["rate"]),
        )
        for r in claude["rows"]
        if r["tagged"]
    ]
    if rows:
        lines += _table(("arm", "condition", "D8 row", "tagged", "with", "without"), rows)
    else:
        lines += ["No fidelity row tags a case."]
    return [*lines, ""]


def _latency(doc: Mapping) -> list[str]:
    lines = ["## Latency", ""]
    rows = []
    for r in doc["latency"]:
        notes = []
        if r["cli_inclusive"]:
            notes.append("CLI-inclusive")
        if not r["representative"]:
            notes.append("not representative")
        for name in ("ttft_ms", "total_ms"):
            series = r[name]
            rows.append(
                (
                    r["arm"],
                    r["kind"],
                    name,
                    series["n"],
                    series["p50"],
                    series["p90"],
                    series["p95"],
                    ", ".join(notes) or DASH,
                )
            )
    lines += _table(("arm", "kind", "measure", "n", "p50", "p90", "p95", "note"), rows)
    return [*lines, ""]


def _usage(doc: Mapping) -> list[str]:
    usage = doc["usage"]
    lines = ["## Usage", ""]
    lines += _table(
        ("arm", "rows", "errors", "GPU minutes", "Claude Code invocations", "tokens", "cost USD"),
        (
            (
                a["arm"],
                a["rows"],
                a["errors"],
                a["gpu_minutes"],
                a["invocations"],
                sum(a["tokens"].values()),
                a["cost_usd"],
            )
            for a in usage["arms"]
        ),
    )
    ledger = usage["ledger"]
    if ledger["given"]:
        lines += ["", f"Ledger, API-equivalent total USD {_v(ledger['total_usd'])}:", ""]
        lines += _table(
            ("model", "kind", "invocations", "judgments", "cost USD"),
            (
                (
                    line["model"],
                    line["kind"],
                    line.get("invocations"),
                    line.get("judgments"),
                    line["cost_usd"],
                )
                for line in ledger["lines"]
            ),
        )
    return [*lines, ""]


def _gate(doc: Mapping) -> list[str]:
    gate = doc["gate_31b"]
    a12b = gate["a12b_c5"]
    lines = ["## A-31B gate", "", "Read from row 7 labels only.", ""]
    lines += _table(
        ("measure", "value"),
        (
            ("row 7 cases", gate["row7_cases"]),
            ("evaluated test cases", gate["evaluated_cases"]),
            ("row 7 share", _pct(gate["share"])),
            ("share threshold", _pct(gate["share_threshold"])),
            ("A-12B C5 fail / pass", f"{a12b['fail']} / {a12b['pass']}"),
            ("A-12B C5 not judged / not run", f"{a12b['not_judged']} / {a12b['not_run']}"),
            ("A-12B C5 fail share", _pct(gate["a12b_fail_share"])),
            ("model: unstable cases (not read)", gate["model_unstable_cases"]),
            ("gate holds", gate["holds"]),
        ),
    )
    return [*lines, ""]


def _gaps(doc: Mapping) -> list[str]:
    gaps = doc["gaps"]
    if not gaps:
        return ["## Gaps", "", "No gaps recorded.", ""]
    return ["## Gaps", "", *_table(("gap", "count"), sorted(gaps.items())), ""]


def render(doc: Mapping) -> str:
    """The markdown report for a `rec-attr/1` document.

    Raises:
        ReportError: The document is not `rec-attr/1` or lacks a field the report reads.
    """
    if not isinstance(doc, Mapping):
        raise ReportError("the attribution is not a JSON object")
    errors = validate(REC_ATTR, doc)
    if errors:
        raise ReportError(f"not a valid rec-attr/1 document: {errors[0]}")
    missing = [s for s in SECTIONS if s not in doc]
    if missing:
        raise ReportError(f"the attribution lacks the {missing[0]} section")
    try:
        lines = ["# Realistic eval: attribution", ""]
        for part in (
            _population,
            _headline,
            _attribution,
            _row7,
            _audit,
            _flips,
            _pass_rates,
            _families,
            _claude,
            _latency,
            _usage,
            _gate,
            _gaps,
        ):
            lines += part(doc)
    except (KeyError, TypeError, AttributeError, IndexError, ValueError) as exc:
        raise ReportError(f"the attribution lacks a field the report reads ({exc!r})") from None
    text = "\n".join(lines).rstrip() + "\n"
    if not text.isascii():
        raise ReportError("the attribution holds a non-ASCII value")
    return text


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.report",
        description="Render a rec-attr/1 attribution as the counts-only markdown report.",
    )
    parser.add_argument("--attr", required=True, help="the rec-attr/1 JSON from attribute")
    parser.add_argument("--out", required=True, help="where to write the markdown")
    args = parser.parse_args(argv)
    try:
        doc = read_json(args.attr)
        text = render(doc)  # type: ignore[arg-type]
    except (RecordFileError, ReportError) as exc:
        print(f"report: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    gaps = sum(doc["gaps"].values())  # type: ignore[index]
    print(f"report: {len(text.splitlines())} lines, gaps {gaps}")
    return EXIT_PARTIAL if gaps else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
