"""Blinded judge worksheets from one or more run directories.

    python -m scripts.eval_harness.naturalness.worksheet --run-dir <dir> [--run-dir <dir> ...] \
        [--arms <id,id,...>] --out-dir <dir> --key-out <file> [--batch N]

Each conversation is shown once (its turns, users and references), then each variant's replies
as a whole under a label. A variant is `arm#seed`: seed 0 of every arm and seed 1 of the
two-seed arms are judged. Labels are shuffled once per conversation by a fixed hash, so a judge
reads each variant's replies as one conversation (repetition across turns shows) without knowing
which arm wrote them. The key, a separate file, maps `conv turn label` to the variant. A variant
found in two run directories is refused.

This module also holds the run-directory readers the other judging commands share. Standard
library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import EVAL_PATH, HarnessError, load_eval, run_cli

Variants = dict[str, dict[tuple[str, int], dict[str, Any]]]

TWO_SEED_JUDGED = frozenset(
    {
        "voice-prod",
        "voice-cand",
        "typed-prod",
        "typed-cand",
        "voice-after",
        "typed-after",
        "voice-main",
        "typed-main",
    }
)
"""Arms whose seed 1 is judged beside seed 0, for the seed spread: the production and candidate
arms of the probe, and the integrated build (`after`) against its control on `main` (`main`)."""

DIMENSIONS: tuple[str, ...] = (
    "answer_first",
    "register_fit",
    "human_feel",
    "persona",
    "context_use",
    "spoken_fit",
    "correctness",
    "overall",
)
"""The rubric's dimensions, in the order a judge line gives its eight scores."""


def references(data: dict[str, Any]) -> dict[tuple[str, int], tuple[str, str]]:
    """Each turn's reference kind and reference, typed variants (`<id>t`) included."""
    refs: dict[tuple[str, int], tuple[str, str]] = {}
    for conv in data["conversations"]:
        for i, turn in enumerate(conv["turns"]):
            refs[(conv["id"], i)] = (turn.get("reference_kind", "text"), turn["reference"])
            if conv.get("typed_variant"):
                refs[(f"{conv['id']}t", i)] = refs[(conv["id"], i)]
    return refs


def load_variants(
    run_dirs: list[Path],
    arms: set[str] | None,
    judged_only: bool,
    ref_dirs: list[Path] | None = None,
) -> Variants:
    """Records per variant (`arm#seed`) and turn, from one or more run directories.

    With `judged_only`, seed 0 of every arm and seed 1 of the two-seed arms are kept. A variant
    found in two run directories is refused. `ref_dirs` adds each variant of the reference
    directories that no run directory holds, so a rerun of one arm is read beside the first
    runs' other arms.

    Raises:
        HarnessError: A variant appears in more than one run directory.
    """
    variants = _variants_in(run_dirs, arms, judged_only)
    for variant, recs in _variants_in(ref_dirs or [], arms, judged_only).items():
        variants.setdefault(variant, recs)
    return variants


def _variants_in(run_dirs: list[Path], arms: set[str] | None, judged_only: bool) -> Variants:
    variants: Variants = {}
    for run_dir in run_dirs:
        found: Variants = defaultdict(dict)
        with (run_dir / "turns.jsonl").open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if arms is not None and rec["arm"] not in arms:
                    continue
                if judged_only and not (
                    rec["seed"] == 0 or (rec["seed"] == 1 and rec["arm"] in TWO_SEED_JUDGED)
                ):
                    continue
                found[f"{rec['arm']}#{rec['seed']}"][(rec["conv"], rec["turn"])] = rec
        for variant, recs in found.items():
            if variant in variants:
                raise HarnessError(f"{variant} appears in more than one run directory")
            variants[variant] = recs
    return variants


def conversation_turns(variants: Variants) -> dict[str, list[int]]:
    """The turns each conversation has in any variant."""
    turns: dict[str, set[int]] = defaultdict(set)
    for recs in variants.values():
        for conv, turn in recs:
            turns[conv].add(turn)
    return {conv: sorted(ts) for conv, ts in turns.items()}


def reply_line(rec: dict[str, Any] | None) -> str:
    """A reply on one line, as a sheet shows it."""
    if rec is None:
        return "(not run)"
    return rec["reply"].replace("\n", " / ") if rec["reply"] else "(no reply)"


def conversation_header(
    conv: str,
    turns: list[int],
    sample: dict[str, Any],
    refs: dict[tuple[str, int], tuple[str, str]],
    users: dict[int, str],
) -> list[str]:
    """The conversation's heading, then each turn's user words and reference."""
    lines = [f"## {conv} ({sample['channel']}, {sample['category']})"]
    for t in turns:
        kind, reference = refs[(conv, t)]
        lines.append(f"turn {t} user: {users[t]}")
        lines.append(f"turn {t} reference ({kind}): {reference}")
    return lines


def batches_of(items: list[Any], size: int) -> list[list[Any]]:
    """Split `items` into consecutive batches of `size`."""
    if size < 1:
        raise HarnessError(f"--batch must be at least 1, got {size}")
    return [items[i : i + size] for i in range(0, len(items), size)]


def shuffled(items: list[str], seed_text: str) -> list[str]:
    """`items` sorted, then shuffled by a generator seeded with the sha256 of `seed_text`."""
    present = sorted(items)
    random.Random(hashlib.sha256(seed_text.encode()).hexdigest()).shuffle(present)
    return present


_INSTRUCTIONS = (
    "Score every reply with the rubric in conversations.json. Each labelled set (r1, r2, ...) "
    "is one version of the whole conversation: score each turn in the light of that set's own "
    "earlier replies, so repetition across turns (the same opener, the address form or an "
    "Irish phrase on consecutive turns) counts against persona. One line per reply: conv turn "
    "label and eight integers 1-5 in the rubric's order (answer_first register_fit human_feel "
    "persona context_use spoken_fit correctness overall)."
)


def cmd_worksheet(args: argparse.Namespace) -> int:
    """Write the worksheets and the key; print counts."""
    refs = references(load_eval(args.eval))
    arms = set(args.arms.split(",")) if args.arms else None
    variants = load_variants(args.run_dir, arms, judged_only=True)
    convs = conversation_turns(variants)
    key: dict[str, str] = {}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    batches = batches_of(sorted(convs), args.batch)
    for number, batch in enumerate(batches, start=1):
        lines = [f"Worksheet {number} of {len(batches)}. {_INSTRUCTIONS}", ""]
        for conv in batch:
            present = shuffled(
                [v for v in variants if any(c == conv for c, _ in variants[v])], conv
            )
            sample = next(
                variants[present[0]][(conv, t)]
                for t in convs[conv]
                if (conv, t) in variants[present[0]]
            )
            users = {
                t: next(variants[v][(conv, t)]["user"] for v in present if (conv, t) in variants[v])
                for t in convs[conv]
            }
            lines += conversation_header(conv, convs[conv], sample, refs, users)
            for number_in_conv, variant in enumerate(present, start=1):
                label = f"r{number_in_conv}"
                lines.append(f"### {label}")
                for t in convs[conv]:
                    rec = variants[variant].get((conv, t))
                    if rec is not None:
                        key[f"{conv} {t} {label}"] = variant
                    lines.append(f"turn {t} {label}: {reply_line(rec)}")
            lines.append("")
        (args.out_dir / f"worksheet-{number:02d}.txt").write_text(
            "\n".join(lines), encoding="utf-8"
        )
    args.key_out.write_text(json.dumps(key, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({"worksheets": len(batches), "items": len(key), "variants": sorted(variants)}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Blinded naturalness worksheets")
    parser.add_argument("--eval", type=Path, default=EVAL_PATH)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--arms", default="")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--key-out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    return run_cli(cmd_worksheet, build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
