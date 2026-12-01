"""The recall sub-eval: blinded recall sheets and their scorer.

    python -m scripts.eval_harness.naturalness.recall sheet --recall <file> --run-dir <dir> \
        [...] [--ref-run-dir <dir> ...] [--arms a,b] --out-dir <dir> --key-out <file> [--batch N]
    python -m scripts.eval_harness.naturalness.recall score --key <file> --judgements <file> \
        [--judgements-b <file>] [--out <file>]

The recall file holds one JSON object per line: `qid`, `question`, `reference` (what MIST
could draw on to answer), and optionally `kind`, which must agree with the qid, and a fact's ref
as `source`. `runner --recall` plays each question as conv `recall-<qid>`. A
sheet shows each question with its reference once, then seed 0 of every arm's reply, labelled
`r1, r2, ...` in an order shuffled once per question by a fixed hash; the key file maps
`qid r<k>` to the variant. The references are the user's own material, so sheets, keys and
judged lines stay in the run directory.

A recall line reads `<qid> r<k> used|missed|wrong`. The kind comes from the qid: `f...` is a
fact question, `d...` a recency question, anything else content. `score` reports each arm's
marks per kind, a paired sign test on `used` (ties dropped) of every arm against each reference
arm present, overall and per kind, kappa on `used` with a second judge, and the rule inputs.
Exit codes as `score`. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import HarnessError, run_cli
from .score import binom_tail, kappa, write_result
from .worksheet import load_variants, reply_line

RECALL_LINE = re.compile(r"^\s*(\S+)\s+(r\d+)\s+(used|missed|wrong)\s*$", re.I)
RECALL_MARKS = ("used", "missed", "wrong")
# Every arm is sign-tested against each of these the sheet holds: the candidate, production,
# and the same-day control on `main` (G6 reads `voice-after` against `voice-main`).
RECALL_REFERENCES = ("voice-cand", "voice-prod", "voice-main")
RECALL_KINDS = ("all", "content", "fact", "recency")
G6_CONTROL_P = 0.2
"""G6 holds unless the control's win on `used` has p at or below this (v2's rule)."""

_INSTRUCTIONS = (
    "Each question comes with its reference: what MIST could draw on to answer it. Mark every "
    "reply with one word: `used` if it draws correctly on the reference; `missed` if it does "
    "not draw on it, by saying it does not know or by answering generically; `wrong` if it "
    "states something the reference contradicts, or invents. One line per reply: qid label "
    "mark, for example `c01 r2 used`."
)


def recall_kind(qid: str) -> str:
    """`f...` is a fact question, `d...` a recency question; anything else is content."""
    if qid.startswith("f"):
        return "fact"
    return "recency" if qid.startswith("d") else "content"


def read_recall_file(path: Path) -> dict[str, dict[str, Any]]:
    """The recall file's rows by qid.

    Raises:
        HarnessError: A row lacks `qid`, `question` or `reference`, a qid repeats, or a row's
            `kind` disagrees with the kind its qid gives, which the scorer reads.
    """
    rows: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not all(row.get(k) for k in ("qid", "question", "reference")):
            raise HarnessError(f"{path.name}:{number}: needs qid, question and reference")
        if row.get("kind") is not None and row["kind"] != recall_kind(row["qid"]):
            raise HarnessError(
                f"{path.name}:{number}: kind {row['kind']!r} disagrees with qid {row['qid']}, "
                f"which reads as {recall_kind(row['qid'])!r}"
            )
        if row["qid"] in rows:
            raise HarnessError(f"{path.name}:{number}: qid {row['qid']} appears twice")
        rows[row["qid"]] = row
    return rows


def cmd_sheet(args: argparse.Namespace) -> int:
    """Write the blinded recall sheets and the key; print counts."""
    recall = read_recall_file(args.recall)
    arms = set(args.arms.split(",")) if args.arms else None
    variants = load_variants(args.run_dir, arms, judged_only=False, ref_dirs=args.ref_run_dir)
    by_question: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for variant, recs in variants.items():
        if not variant.endswith("#0"):
            continue
        for (conv, _), rec in recs.items():
            if conv.startswith("recall-"):
                by_question[conv[len("recall-") :]][variant] = rec
    unknown = sorted(set(by_question) - set(recall))
    if unknown:
        raise HarnessError(f"questions not in the recall file: {', '.join(unknown)}")
    qids = sorted(by_question)
    key: dict[str, str] = {}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    batches = [qids[i : i + args.batch] for i in range(0, len(qids), args.batch)]
    for number, batch in enumerate(batches, start=1):
        lines = [f"Recall sheet {number} of {len(batches)}. {_INSTRUCTIONS}", ""]
        for qid in batch:
            row = recall[qid]
            present = sorted(by_question[qid])
            random.Random(hashlib.sha256(qid.encode()).hexdigest()).shuffle(present)  # nosec B311
            lines += [
                f"## {qid} ({recall_kind(qid)})",
                f"question: {row['question']}",
                "reference:",
            ]
            lines += ["    " + ln for ln in str(row["reference"]).splitlines() if ln.strip()]
            for position, variant in enumerate(present, start=1):
                key[f"{qid} r{position}"] = variant
                lines.append(f"{qid} r{position}: {reply_line(by_question[qid][variant])}")
            lines.append("")
        (args.out_dir / f"recall-{number:02d}.txt").write_text("\n".join(lines), encoding="utf-8")
    args.key_out.write_text(json.dumps(key, indent=1, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "worksheets": len(batches),
                "questions": len(qids),
                "items": len(key),
                "variants": sorted({v for q in by_question.values() for v in q}),
            }
        )
    )
    return 0


def read_recall_marks(path: Path, key: dict[str, str]) -> dict[str, str]:
    """Recall lines keyed by item.

    Raises:
        HarnessError: A non-blank line is not a recall line or names an item outside the key.
    """
    found: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        match = RECALL_LINE.match(line)
        if not match:
            raise HarnessError(f"{path.name}:{number}: not a recall line")
        item = f"{match.group(1)} {match.group(2)}"
        if item not in key:
            raise HarnessError(f"{path.name}:{number}: {item} is not in the key")
        found[item] = match.group(3).lower()
    return found


def recall_sign(a: dict[str, str], b: dict[str, str], qids: list[str]) -> dict[str, Any]:
    """Paired sign test on `used`, ties dropped: arm `a` against reference `b`."""
    wins = sum(1 for q in qids if a[q] == "used" and b[q] != "used")
    losses = sum(1 for q in qids if b[q] == "used" and a[q] != "used")
    n = wins + losses
    used_delta = (
        round(
            (sum(a[q] == "used" for q in qids) - sum(b[q] == "used" for q in qids)) / len(qids), 3
        )
        if qids
        else None
    )
    return {
        "questions": len(qids),
        "arm_wins": wins,
        "ref_wins": losses,
        "p_arm_better": round(binom_tail(wins, n), 4),
        "p_ref_better": round(binom_tail(losses, n), 4),
        "used_delta": used_delta,
    }


def recall_rules(arms: dict[str, Any], comparisons: dict[str, Any]) -> dict[str, Any]:
    """The recall inputs to the plan's rules; each is present when its arms were judged.

    Recency is counts only, with no test: a handful of days gives too few questions.
    """
    rules: dict[str, Any] = {}
    stats = comparisons.get("voice-after vs voice-main")
    if stats is not None:
        # G6: `voice-after`'s `used` share is no lower than `voice-main`'s by the paired sign
        # test, so each half holds unless the control's win has p <= 0.2. An equal result
        # holds. v3 reads it overall and on fact questions, and G6 needs both halves.
        rules["g6_control_p"] = stats["all"]["p_ref_better"]
        rules["g6_overall_holds"] = rules["g6_control_p"] > G6_CONTROL_P
        rules["g6_fact_control_p"] = stats["fact"]["p_ref_better"]
        rules["g6_fact_questions"] = stats["fact"]["questions"]
        rules["g6_fact_holds"] = rules["g6_fact_control_p"] > G6_CONTROL_P
        rules["g6_holds"] = rules["g6_overall_holds"] and rules["g6_fact_holds"]
    if "voice-after" in arms:
        rules["after_recency_used"] = arms["voice-after"]["recency"]["used"]
        rules["after_recency_questions"] = arms["voice-after"]["recency"]["n"]
    return rules


def cmd_score(args: argparse.Namespace) -> int:
    """Recall rates per arm and kind, the sign tests on `used`, and the rule inputs."""
    key = json.loads(args.key.read_text(encoding="utf-8"))
    judged = read_recall_marks(args.judgements, key)
    missing = sorted(set(key) - set(judged))
    marks: dict[str, dict[str, str]] = defaultdict(dict)
    for item, mark in judged.items():
        qid, _ = item.split()
        marks[key[item].split("#", 1)[0]][qid] = mark
    result: dict[str, Any] = {
        "items": len(judged),
        "missing": len(missing),
        "arms": {},
        "comparisons": {},
    }
    for arm, rows in sorted(marks.items()):
        entry: dict[str, Any] = {}
        for kind in RECALL_KINDS:
            qids = [q for q in rows if kind == "all" or recall_kind(q) == kind]
            counts = Counter(rows[q] for q in qids)
            entry[kind] = {
                "n": len(qids),
                **{m: counts[m] for m in RECALL_MARKS},
                "used_rate": round(counts["used"] / len(qids), 3) if qids else None,
            }
        result["arms"][arm] = entry
    for arm in sorted(marks):
        for ref in RECALL_REFERENCES:
            if ref == arm or ref not in marks:
                continue
            shared = sorted(set(marks[arm]) & set(marks[ref]))
            result["comparisons"][f"{arm} vs {ref}"] = {
                kind: recall_sign(
                    marks[arm],
                    marks[ref],
                    [q for q in shared if kind == "all" or recall_kind(q) == kind],
                )
                for kind in RECALL_KINDS
            }
    result["rules"] = recall_rules(result["arms"], result["comparisons"])
    if args.judgements_b is not None:
        second = read_recall_marks(args.judgements_b, key)
        shared = sorted(set(judged) & set(second))
        result["agreement"] = kappa(
            [judged[i] == "used" for i in shared], [second[i] == "used" for i in shared]
        )
    write_result(result, args.out)
    return 0 if not missing else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="The recall sub-eval: sheets and scorer")
    sub = parser.add_subparsers(dest="command", required=True)
    sheet = sub.add_parser("sheet", help="blinded recall sheets and their key")
    sheet.add_argument("--recall", type=Path, required=True)
    sheet.add_argument("--run-dir", type=Path, action="append", required=True)
    sheet.add_argument("--ref-run-dir", type=Path, action="append", default=None)
    sheet.add_argument("--arms", default=None)
    sheet.add_argument("--out-dir", type=Path, required=True)
    sheet.add_argument("--key-out", type=Path, required=True)
    sheet.add_argument("--batch", type=int, default=10)
    sheet.set_defaults(handler=cmd_sheet)
    score = sub.add_parser("score", help="score judged recall lines against the key")
    score.add_argument("--key", type=Path, required=True)
    score.add_argument("--judgements", type=Path, required=True)
    score.add_argument("--judgements-b", type=Path, default=None)
    score.add_argument("--out", type=Path, default=None)
    score.set_defaults(handler=cmd_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_cli(args.handler, args)


if __name__ == "__main__":
    sys.exit(main())
