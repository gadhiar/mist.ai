"""Split assignment by group, stratified per family, and the seeded test subset (D4).

A group's two cases are not independent, so the unit of assignment is the group: a seeded
shuffle of each family's groups puts `groups_dev` (5) in dev and the rest (20) in test, and a
seeded draw marks 8 or 9 test groups per family, 120 in all, as the subset every arm runs.

Each family is shuffled with its own seed, derived from the run seed and the family id, and
the subset quotas depend on the run seed only, so a file holding some families (an authoring
task's share) gets exactly the assignment those families get in the full set. Input order
never matters: group ids are sorted before shuffling.

Usage:
    python -m scripts.realistic_eval.splits assign --groups <jsonl> --seed <n>
        [--out <jsonl>] [--partial]
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

from .schema import (
    FAMILIES,
    FAMILY_IDS,
    SUBSET_GROUPS,
    RecordFileError,
    canonical_json,
    read_jsonl,
    write_jsonl,
)

_FAMILY_BY_ID = {f.id: f for f in FAMILIES}
_SEED_PREFIX = "realistic-eval/splits"


class SplitError(ValueError):
    """Groups that cannot be assigned: a bad record, or a family off D4's counts."""


@dataclass(frozen=True, slots=True)
class SplitAssignment:
    """Where one group's two cases go."""

    group_id: str
    family: str
    split: str
    subset: bool


def _members(groups: Iterable[Mapping[str, object]]) -> dict[str, list[str]]:
    """Sorted group ids per family, in D4's family order."""
    members: dict[str, list[str]] = {}
    seen: set[str] = set()
    for index, group in enumerate(groups):
        group_id, family_id = group.get("group_id"), group.get("family")
        if not isinstance(group_id, str) or not group_id:
            raise SplitError(f"group {index + 1}: group_id missing")
        if family_id not in _FAMILY_BY_ID:
            raise SplitError(f"{group_id}: family is not one of F1-F14")
        if group_id in seen:
            raise SplitError(f"{group_id}: duplicate group id")
        seen.add(group_id)
        members.setdefault(str(family_id), []).append(group_id)
    return {fid: sorted(members[fid]) for fid in FAMILY_IDS if fid in members}


def _dev_count(family_id: str, size: int, strict: bool) -> int:
    family = _FAMILY_BY_ID[family_id]
    if size == family.groups_total:
        return family.groups_dev
    if strict:
        raise SplitError(
            f"{family_id}: {size} groups, D4 needs {family.groups_total}; "
            "pass strict=False (--partial) to scale the split"
        )
    # Round half up of size * dev / total, in integers.
    return (2 * size * family.groups_dev + family.groups_total) // (2 * family.groups_total)


def _family_rng(seed: int, *parts: str) -> random.Random:
    # Seeded with a string, so the stream is the same on every platform and Python 3 build.
    return random.Random("/".join((_SEED_PREFIX, str(seed), *parts)))


def assign_splits(
    groups: Iterable[Mapping[str, object]], seed: int, *, strict: bool = True
) -> dict[str, str]:
    """Map each group id to `dev` or `test`.

    Args:
        groups: records carrying `group_id` and `family` (whole `rec-group/1` records work).
        seed: the run seed.
        strict: refuse a family whose group count is not D4's 25; when false, dev takes the
            family's share rounded half up (an authoring task's partial file, a fixture).

    Raises:
        SplitError: a group without an id, with an unknown family or a duplicate id, or, when
            strict, a family off D4's count.
    """
    assignment: dict[str, str] = {}
    for family_id, ids in _members(groups).items():
        dev = _dev_count(family_id, len(ids), strict)
        shuffled = list(ids)
        _family_rng(seed, family_id).shuffle(shuffled)
        for position, group_id in enumerate(shuffled):
            assignment[group_id] = "dev" if position < dev else "test"
    return assignment


def subset_quotas(seed: int, total: int = SUBSET_GROUPS) -> dict[str, int]:
    """Test groups per family in the subset: `total` spread over the 14 families.

    With 120 that is 8 each plus one more for 8 families the seed picks.
    """
    base, extra = divmod(total, len(FAMILY_IDS))
    plus = set(_family_rng(seed, "subset").sample(list(FAMILY_IDS), extra))
    return {fid: base + (1 if fid in plus else 0) for fid in FAMILY_IDS}


def draw_subset(
    test_ids_by_family: Mapping[str, Sequence[str]], seed: int, *, strict: bool = True
) -> frozenset[str]:
    """The subset's group ids: each family's quota drawn from its test groups.

    Raises:
        SplitError: when strict and a family has fewer test groups than its quota.
    """
    quotas = subset_quotas(seed)
    chosen: set[str] = set()
    for family_id, ids in test_ids_by_family.items():
        quota = quotas[family_id]
        pool = sorted(ids)
        if len(pool) < quota:
            if strict:
                raise SplitError(f"{family_id}: {len(pool)} test groups, subset needs {quota}")
            chosen.update(pool)
            continue
        chosen.update(_family_rng(seed, "subset", family_id).sample(pool, quota))
    return frozenset(chosen)


def assign(
    groups: Iterable[Mapping[str, object]], seed: int, *, strict: bool = True
) -> list[SplitAssignment]:
    """Split and subset for every group, in family order then group id.

    This is what `expand` (T11) calls to stamp each case's `split` and `subset`.
    """
    group_list = list(groups)
    members = _members(group_list)
    splits = assign_splits(group_list, seed, strict=strict)
    test_ids = {fid: [gid for gid in ids if splits[gid] == "test"] for fid, ids in members.items()}
    subset = draw_subset(test_ids, seed, strict=strict)
    return [
        SplitAssignment(gid, fid, splits[gid], gid in subset)
        for fid, ids in members.items()
        for gid in ids
    ]


def summary_lines(assignments: Sequence[SplitAssignment]) -> list[str]:
    """Counts per family: dev, test and subset groups."""
    counts = Counter((a.family, a.split) for a in assignments)
    subset = Counter(a.family for a in assignments if a.subset)
    families = [fid for fid in FAMILY_IDS if any(a.family == fid for a in assignments)]
    return [
        f"{fid}: dev {counts[(fid, 'dev')]}, test {counts[(fid, 'test')]}, subset {subset[fid]}"
        for fid in families
    ]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.splits", description=__doc__.split("\n\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("assign", help="assign splits and the subset to a group file")
    run.add_argument("--groups", required=True, help="rec-group/1 JSON-lines file")
    run.add_argument("--seed", required=True, type=int)
    run.add_argument("--out", help="write assignments here; without it they go to stdout")
    run.add_argument(
        "--partial", action="store_true", help="accept families with fewer or more than 25 groups"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Exit 0 on success, 2 on a bad argument or input."""
    args = _parser().parse_args(argv)
    try:
        assignments = assign(read_jsonl(args.groups), args.seed, strict=not args.partial)
    except (RecordFileError, SplitError) as exc:
        print(f"splits: {exc}", file=sys.stderr)
        return 2
    records = [asdict(a) for a in assignments]
    if args.out:
        write_jsonl(args.out, records)
        stream = sys.stdout
    else:
        for record in records:
            print(canonical_json(record))
        stream = sys.stderr
    for line in summary_lines(assignments):
        print(line, file=stream)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
