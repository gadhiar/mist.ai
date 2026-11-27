"""Build `manifest.json` for the data home's diagnostic set (D7).

Later goals compare their own sets against this one, and a report must name exactly which
cases it scored, so the manifest records each case's sha256 as stored, the situation hash its
group publishes, the authoring and persona provenance, and counts per split, family, register,
tag and author.

Every group and case is validated first, and every case must sit in a group of its family. The
manifest is written only when all of that holds, so a refused build leaves the previous
manifest in place.

Usage:
    python -m scripts.realistic_eval.manifest build --root <data home> [--created <iso time>]

Exit codes: 0 written; 2 bad argument, unreadable input or a refused build.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from .schema import (
    REC_CASE,
    REC_GROUP,
    REC_MANIFEST,
    RecordFileError,
    iter_jsonl,
    safe_id,
    sha256_hex,
    situation_sha256,
    validate,
    write_json,
)

MANIFEST_NAME = "manifest.json"


class ManifestError(ValueError):
    """A diagnostic set the manifest cannot describe; the message names ids and fields."""


def _read_dir(directory: Path) -> list[tuple[str, dict]]:
    if not directory.is_dir():
        raise ManifestError(
            f"{directory}: missing; expected diagnostic/groups and diagnostic/cases"
        )
    records: list[tuple[str, dict]] = []
    for path in sorted(directory.glob("*.jsonl")):
        for line, record in iter_jsonl(path):
            records.append((safe_id(record) or f"{path.name}:{line}", record))
    return records


def _checked(kind: str, records: Sequence[tuple[str, dict]], problems: list[str]) -> dict:
    by_id: dict[str, dict] = {}
    for label, record in records:
        problems.extend(f"{label}: {error}" for error in validate(kind, record))
        if label in by_id:
            problems.append(f"{label}: duplicate id")
        by_id[label] = record
    return by_id


def _sorted_counts(counter: Counter) -> dict[str, int]:
    return {key: counter[key] for key in sorted(counter)}


def build_manifest(
    groups: Sequence[tuple[str, dict]],
    cases: Sequence[tuple[str, dict]],
    *,
    created: datetime,
) -> dict:
    """The manifest for labelled groups and cases.

    Raises:
        ManifestError: an invalid or duplicate record, a case whose group is missing or of
            another family, or cases rendered at more than one commit.
    """
    problems: list[str] = []
    group_by_id = _checked(REC_GROUP, groups, problems)
    case_by_id = _checked(REC_CASE, cases, problems)
    if problems:
        raise ManifestError("\n".join(problems))

    for case_id, case in case_by_id.items():
        group = group_by_id.get(case["group_id"])
        if group is None:
            problems.append(f"{case_id}: group {case['group_id']} not found")
        elif group["family"] != case["family"]:
            problems.append(f"{case_id}: family differs from group {case['group_id']}")
    render_commits = {case["provenance"]["render_commit"] for case in case_by_id.values()}
    if len(render_commits) > 1:
        problems.append(
            f"cases come from {len(render_commits)} render commits; render all cases at one commit"
        )
    if problems:
        raise ManifestError("\n".join(problems))

    entries = []
    counts: dict[str, Counter] = {k: Counter() for k in ("split", "family", "register", "tag")}
    authors: Counter = Counter()
    for case_id in sorted(case_by_id):
        case = case_by_id[case_id]
        group = group_by_id[case["group_id"]]
        entries.append(
            {
                "case_id": case_id,
                "sha256": sha256_hex(case),
                "group_id": case["group_id"],
                "situation_sha256": situation_sha256(group),
                "author": group["author"],
                "persona_version": case["provenance"]["persona_version"],
            }
        )
        counts["split"][case["split"]] += 1
        counts["family"][case["family"]] += 1
        counts["register"][case["register"]] += 1
        counts["tag"].update(case["tags"])
        authors[group["author"]] += 1

    return {
        "version": REC_MANIFEST,
        "created": created.isoformat(),
        "render_commit": next(iter(render_commits), None),
        "counts": {
            **{key: _sorted_counts(counter) for key, counter in counts.items()},
            "author": _sorted_counts(authors),
            "totals": {"groups": len(group_by_id), "cases": len(case_by_id)},
        },
        "cases": entries,
    }


def build(root: Path | str, *, created: datetime | None = None) -> dict:
    """Read `<root>/diagnostic/{groups,cases}/*.jsonl` and write `<root>/manifest.json`.

    Raises:
        ManifestError: see `build_manifest`, or a missing directory or unreadable file.
    """
    root = Path(root)
    diagnostic = root / "diagnostic"
    try:
        groups = _read_dir(diagnostic / "groups")
        cases = _read_dir(diagnostic / "cases")
    except RecordFileError as exc:
        raise ManifestError(str(exc)) from None
    manifest = build_manifest(groups, cases, created=created or datetime.now(UTC))

    # Write beside the target and rename, so a reader never sees half a manifest.
    target = root / MANIFEST_NAME
    partial = root / f".{MANIFEST_NAME}.partial"
    write_json(partial, manifest)
    os.replace(partial, target)
    return manifest


def _iso_datetime(text: str) -> datetime:
    try:
        value = datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected an ISO 8601 time with an offset") from None
    if value.tzinfo is None:
        raise argparse.ArgumentTypeError("expected an ISO 8601 time with an offset")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.manifest",
        description="Write manifest.json for the data home's diagnostic set.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("build", help="hash and count the diagnostic groups and cases")
    run.add_argument("--root", type=Path, required=True, help="the data home")
    run.add_argument("--created", type=_iso_datetime, help="creation time; defaults to now")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        manifest = build(args.root, created=args.created)
    except ManifestError as exc:
        print(f"manifest: refused, nothing written\n{exc}", file=sys.stderr)
        return 2
    totals: Mapping[str, int] = manifest["counts"]["totals"]
    print(
        f"manifest: {totals['cases']} cases in {totals['groups']} groups, "
        f"written to {args.root / MANIFEST_NAME}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
