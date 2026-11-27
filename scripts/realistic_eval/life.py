"""Turn the user's reviewed life-fact sheet into approved facts (D1).

The fact sheet is staged with a `review` field on every fact. The user marks each one `keep`,
`fix` (after correcting it in place) or `drop`. Only this step stamps `approved_by` and
`approved_on`, and the renderer (T2) reads approved facts only, so a fact the user never
looked at cannot reach a case. A sheet with any fact unmarked, or marked with anything but the
three marks, is refused whole rather than imported in part: a partial import would hide which
facts were skipped.

Usage:
    python -m scripts.realistic_eval.life import <staged.jsonl> --out <life-facts.jsonl>
        [--date YYYY-MM-DD] [--approved-by NAME]

Messages name fact ids and field paths only, never a fact's value. Exit codes: 0 imported;
2 bad argument, unreadable sheet or a refused sheet (nothing is written).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .schema import (
    REC_LIFE,
    REVIEW_MARKS,
    RecordFileError,
    read_jsonl,
    safe_id,
    validate,
    write_jsonl,
)

DEFAULT_APPROVER = "raj"


class LifeSheetError(ValueError):
    """A sheet that cannot be imported; the message lists every problem by fact id and field."""


@dataclass(frozen=True, slots=True)
class ImportResult:
    """The approved facts and how many facts each mark covered."""

    facts: tuple[dict, ...]
    kept: int
    fixed: int
    dropped: int


def _sheet_problems(records: Sequence[Mapping[str, object]]) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        label = safe_id(record) or f"fact {index + 1}"
        if "approved_by" in record or "approved_on" in record:
            problems.append(f"{label}: already approved; import takes a staged sheet")
            continue
        mark = record.get("review")
        if mark is None:
            problems.append(f"{label}: review: unmarked; mark it keep, fix or drop")
            continue
        if mark not in REVIEW_MARKS:
            problems.append(f"{label}: review: unknown mark; expected keep, fix or drop")
            continue
        problems.extend(f"{label}: {error}" for error in validate(REC_LIFE, record))
        if label in seen:
            problems.append(f"{label}: duplicate fact id")
        seen.add(label)
    return problems


def import_sheet(
    records: Iterable[Mapping[str, object]],
    *,
    approved_on: date,
    approved_by: str = DEFAULT_APPROVER,
) -> ImportResult:
    """Approve the facts marked keep or fix; drop the rest.

    Raises:
        LifeSheetError: any fact unmarked, marked with an unknown mark, already approved,
            invalid or duplicated. Nothing is imported in that case.
    """
    sheet = list(records)
    problems = _sheet_problems(sheet)
    if problems:
        raise LifeSheetError("\n".join(problems))

    marks = [record["review"] for record in sheet]
    facts = []
    for record in sheet:
        if record["review"] == "drop":
            continue
        fact = {key: value for key, value in record.items() if key != "review"}
        fact["approved_by"] = approved_by
        fact["approved_on"] = approved_on.isoformat()
        errors = validate(REC_LIFE, fact)
        if errors:
            label = safe_id(fact) or "fact"
            raise LifeSheetError("\n".join(f"{label}: {error}" for error in errors))
        facts.append(fact)
    return ImportResult(
        facts=tuple(facts),
        kept=marks.count("keep"),
        fixed=marks.count("fix"),
        dropped=marks.count("drop"),
    )


def _iso_date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a date as YYYY-MM-DD") from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.life",
        description="Import the reviewed life-fact sheet as approved facts.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("import", help="approve the keep and fix facts of a staged sheet")
    run.add_argument("staged", type=Path, help="the reviewed rec-life/1 sheet")
    run.add_argument("--out", type=Path, required=True, help="approved facts, JSON lines")
    run.add_argument("--date", type=_iso_date, help="approval date; defaults to today")
    run.add_argument("--approved-by", default=DEFAULT_APPROVER)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    approved_on = args.date or date.today()
    try:
        result = import_sheet(
            read_jsonl(args.staged), approved_on=approved_on, approved_by=args.approved_by
        )
    except (RecordFileError, LifeSheetError) as exc:
        print(f"life import: refused, nothing written\n{exc}", file=sys.stderr)
        return 2
    write_jsonl(args.out, result.facts)
    print(
        f"life import: kept {result.kept}, fixed {result.fixed}, dropped {result.dropped}; "
        f"{len(result.facts)} facts approved on {approved_on.isoformat()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
