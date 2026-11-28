"""Expand authored `rec-group/1` situation groups into their two `rec-case/1` cases each.

A group is one situation with two renderings of the user's turn (D3). Each rendering becomes
one case, `<group_id>.r1` and `<group_id>.r2`:

- state: the group's state with the rendering's `state_override` merged over it
  (`schema.merge_state`), its home laid over the home inventory, and the rendering's history;
- gold: the group's gold with `calls` computed by `gold.py` from the intent, the slots, that
  merged state and the tool export;
- split and subset: from `splits.assign`, by group and stratified per family, so a group's
  two cases always share a split; `subset` marks the 240-case subset's groups (D4);
- `set: diagnostic`, `trainable: false`, and provenance with the group's author per authored
  field, `calls` by code, the given persona version and no render commit yet.

The home inventory is the truth about the home: a group's `home` may hold only the entities
whose state matters to it, and every entity it names must exist in the inventory with the
same name, domain and area. The case's home is the whole inventory with those entities'
states and attributes taken from the group, so every case sees the real home.

Every group is checked against `rec-group/1` and every case against `rec-case/1`. A refused
group writes no cases at all: the run reports the refusals (group id, field path, problem;
never a value) and the counts, removes any `cases.jsonl` it would have replaced, and exits 2,
so a half-expanded set is never left for the next step to move.

Usage:
    python -m scripts.realistic_eval.expand --groups <jsonl> --home <json> --tools <json>
        --out <dir> --seed <n> [--persona-version <v>] [--partial]

Output: `<out>/cases.jsonl` and `<out>/summary.json` (counts only). Exit codes: 0 every group
expanded; 2 a bad argument, an unreadable or invalid input, or a refused group.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import splits
from .gold import GoldError, ToolCatalog, ToolsExportError, case_gold
from .schema import (
    HOME,
    REC_CASE,
    REC_GROUP,
    SET_DIAGNOSTIC,
    RecordFileError,
    cell_id,
    merge_state,
    read_json,
    read_jsonl,
    safe_id,
    validate,
    write_json,
    write_jsonl,
)

CASES_FILE = "cases.jsonl"
SUMMARY_FILE = "summary.json"
CALLS_AUTHOR = "code"

GROUP_INVALID = "group_invalid"
HOME_MISMATCH = "home_mismatch"
GOLD_REFUSED = "gold_refused"
CASE_INVALID = "case_invalid"


class ExpandError(ValueError):
    """A rendering whose state does not fit the home inventory; names the field path."""

    def __init__(self, path: str, problem: str) -> None:
        self.path = path
        super().__init__(f"{path}: {problem}")


@dataclass
class Expansion:
    """The cases of every group that expanded, and the refusals of those that did not."""

    cases: list[dict] = field(default_factory=list)
    refusals: list[tuple[str, str, str]] = field(default_factory=list)
    """(group label, reason, message without values)."""
    groups: int = 0


def case_home(inventory: Mapping, home: Mapping, path: str) -> dict:
    """The inventory with the entities a group's home names laid over it.

    Raises:
        ExpandError: an area or entity not in the inventory, or one whose name, domain or
            area differs from it.
    """
    for index, area in enumerate(home["areas"]):
        if area not in inventory["areas"]:
            raise ExpandError(f"{path}.areas[{index}]", "not an area of the home inventory")
    known = {e["entity_id"]: e for e in inventory["entities"]}
    laid: dict[str, Mapping] = {}
    for index, entity in enumerate(home["entities"]):
        where = f"{path}.entities[{index}]"
        base = known.get(entity["entity_id"])
        if base is None:
            raise ExpandError(f"{where}.entity_id", "not in the home inventory")
        for key in ("name", "domain", "area"):
            if entity[key] != base[key]:
                raise ExpandError(f"{where}.{key}", "differs from the home inventory")
        laid[entity["entity_id"]] = entity
    return {
        "areas": list(inventory["areas"]),
        "entities": [
            copy.deepcopy(dict(laid.get(e["entity_id"], e))) for e in inventory["entities"]
        ],
    }


def _case(
    group: Mapping,
    index: int,
    inventory: Mapping,
    tools: ToolCatalog,
    assignment: splits.SplitAssignment,
    persona_version: str | None,
) -> dict:
    rendering = group["renderings"][index]
    state = merge_state(group["situation"]["state"], rendering.get("state_override", {}))
    state["home"] = case_home(inventory, state["home"], "state.home")
    if state["device"]["area"] not in inventory["areas"]:
        raise ExpandError("state.device.area", "not an area of the home inventory")
    state["history"] = copy.deepcopy(rendering["history"])
    author = group["author"]
    return {
        "schema": REC_CASE,
        "case_id": f"{group['group_id']}.r{index + 1}",
        "group_id": group["group_id"],
        "family": group["family"],
        "cell_id": cell_id(group["family"], rendering["register"], rendering["shape"]),
        "split": assignment.split,
        "subset": assignment.subset,
        "register": rendering["register"],
        "shape": rendering["shape"],
        "tags": list(group["tags"]),
        "state": state,
        "turn": rendering["turn"],
        "gold": case_gold(group, state, rendering["turn"], tools),
        "provenance": {
            "author": {
                "situation": author,
                "turn": author,
                "history": author,
                "gold": author,
                "calls": CALLS_AUTHOR,
            },
            "persona_version": persona_version,
            "render_commit": None,
        },
        "set": SET_DIAGNOSTIC,
        "trainable": False,
    }


def expand_groups(
    groups: Sequence[Mapping],
    inventory: Mapping,
    tools: ToolCatalog,
    *,
    seed: int,
    strict: bool = True,
    persona_version: str | None = None,
) -> Expansion:
    """Expand every group; a group that fails anywhere contributes refusals and no case.

    Raises:
        splits.SplitError: a group without an id or family, a duplicate id, or, when strict,
            a family off D4's counts.
    """
    assignments = {a.group_id: a for a in splits.assign(groups, seed, strict=strict)}
    result = Expansion(groups=len(groups))
    for number, group in enumerate(groups, start=1):
        label = safe_id(group) or f"group {number}"
        errors = validate(REC_GROUP, group)
        if errors:
            result.refusals.extend((label, GROUP_INVALID, e) for e in errors)
            continue
        made: list[dict] = []
        for index in range(len(group["renderings"])):
            where = f"renderings[{index}]"
            try:
                case = _case(
                    group, index, inventory, tools, assignments[group["group_id"]], persona_version
                )
            except ExpandError as exc:
                result.refusals.append((label, HOME_MISMATCH, f"{where}: {exc}"))
                break
            except GoldError as exc:
                result.refusals.append(
                    (label, GOLD_REFUSED, f"{where}: {exc.field}: {exc.problem}")
                )
                break
            case_errors = validate(REC_CASE, case)
            if case_errors:
                result.refusals.extend((label, CASE_INVALID, f"{where}: {e}") for e in case_errors)
                break
            made.append(case)
        else:
            result.cases.extend(made)
    return result


def summary(expansion: Expansion) -> dict:
    """Counts only: groups, cases, refusals by reason, and cases by split, family and kind."""
    cases = expansion.cases
    refused_groups = {label: reason for label, reason, _ in reversed(expansion.refusals)}

    def count(key: Callable[[dict], str]) -> dict[str, int]:
        counter = Counter(key(c) for c in cases)
        return {k: counter[k] for k in sorted(counter)}

    return {
        "groups": expansion.groups,
        "cases": len(cases),
        "refused": dict(sorted(Counter(refused_groups.values()).items())),
        "split": count(lambda c: c["split"]),
        "subset_cases": sum(1 for c in cases if c["subset"]),
        "family": count(lambda c: c["family"]),
        "register": count(lambda c: c["register"]),
        "kind": count(lambda c: c["gold"]["kind"]),
        "calls": sum(len(c["gold"]["calls"]) for c in cases),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.expand", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("--groups", required=True, help="rec-group/1 JSON-lines file")
    parser.add_argument("--home", required=True, help="the home inventory `home import` wrote")
    parser.add_argument("--tools", required=True, help="the tool export `export_tools` wrote")
    parser.add_argument("--out", required=True, help="directory for cases.jsonl and summary.json")
    parser.add_argument("--seed", required=True, type=int, help="the split and subset seed")
    parser.add_argument("--persona-version", help="the approved persona spec's version")
    parser.add_argument(
        "--partial", action="store_true", help="accept families with fewer or more than 25 groups"
    )
    return parser


def _load(args: argparse.Namespace) -> tuple[list[dict], dict, ToolCatalog]:
    groups = read_jsonl(args.groups)
    inventory = read_json(args.home)
    errors: list[str] = []
    HOME(inventory, "", errors)
    if errors:
        raise RecordFileError(Path(args.home), None, "not a home inventory: " + "; ".join(errors))
    try:
        tools = ToolCatalog.from_export(read_json(args.tools))
    except ToolsExportError as exc:
        raise RecordFileError(Path(args.tools), None, str(exc)) from None
    return groups, inventory, tools  # type: ignore[return-value]


def main(argv: Sequence[str] | None = None) -> int:
    """Exit 0 when every group expanded, 2 otherwise."""
    args = _parser().parse_args(argv)
    out = Path(args.out)
    try:
        groups, inventory, tools = _load(args)
        expansion = expand_groups(
            groups,
            inventory,
            tools,
            seed=args.seed,
            strict=not args.partial,
            persona_version=args.persona_version,
        )
    except (RecordFileError, splits.SplitError) as exc:
        print(f"expand: {exc}", file=sys.stderr)
        return 2

    counts = summary(expansion)
    write_json(out / SUMMARY_FILE, counts)
    target = out / CASES_FILE
    if expansion.refusals:
        for label, _reason, message in expansion.refusals:
            print(f"expand: {label}: {message}", file=sys.stderr)
        target.unlink(missing_ok=True)
        refused = ", ".join(f"{reason} {n}" for reason, n in counts["refused"].items())
        print(
            f"expand: refused {sum(counts['refused'].values())} of {counts['groups']} groups"
            f" ({refused}); no cases written",
            file=sys.stderr,
        )
        return 2
    partial = out / f".{CASES_FILE}.partial"
    write_jsonl(partial, expansion.cases)
    os.replace(partial, target)
    print(f"expand: {counts['groups']} groups, {counts['cases']} cases, {counts['calls']} calls")
    print("expand: split " + ", ".join(f"{k} {v}" for k, v in counts["split"].items()))
    print(f"expand: subset {counts['subset_cases']} cases")
    print("expand: kind " + ", ".join(f"{k} {v}" for k, v in counts["kind"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
