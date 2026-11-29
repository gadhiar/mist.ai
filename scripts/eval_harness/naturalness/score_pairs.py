"""Score forced-choice pair sheets: each pair's second-variant win rate and sign test.

    python -m scripts.eval_harness.naturalness.score_pairs --key <file> --judgements <file> \
        [--judgements-b <file>] [--out <file>]

A pair line reads `<conv> <turn> p<k> X` or `Y`. No tie is allowed, so the sign test drops
nothing. A pair that decides a comparison (`score.DECIDED_BY_PAIR`) gets `adopt` when its
second variant wins at p <= 0.05, else `keep_reference`. Exit codes as `score`. Standard
library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import run_cli
from .score import DECIDED_BY_PAIR, binom_tail, read_pairs, write_result


def cmd_score_pairs(args: argparse.Namespace) -> int:
    """Print (and with `--out` write) the pair scores; exit 1 when key items lack a choice."""
    key = json.loads(args.key.read_text(encoding="utf-8"))
    judged = read_pairs(args.judgements, key)
    missing = sorted(set(key) - set(judged))
    tallies: dict[str, Counter] = defaultdict(Counter)
    for item, choice in judged.items():
        entry = key[item]
        _, second = entry["pair"].split(":")
        tallies[entry["pair"]][entry[choice] == second] += 1
    result: dict[str, Any] = {"items": len(judged), "missing": len(missing), "pairs": {}}
    for spec, tally in sorted(tallies.items()):
        wins, losses = tally[True], tally[False]
        n = wins + losses
        result["pairs"][spec] = {
            "n": n,
            "second_wins": wins,
            "second_win_rate": round(wins / n, 3) if n else None,
            "p_second_better": round(binom_tail(wins, n), 4),
            "p_first_better": round(binom_tail(losses, n), 4),
        }
        if spec in DECIDED_BY_PAIR.values():
            result["pairs"][spec]["decision"] = (
                "adopt" if n and binom_tail(wins, n) <= 0.05 else "keep_reference"
            )
    if args.judgements_b is not None:
        second_judge = read_pairs(args.judgements_b, key)
        shared = sorted(set(judged) & set(second_judge))
        result["agreement"] = {
            "shared_items": len(shared),
            "choice_agreement": (
                round(sum(judged[i] == second_judge[i] for i in shared) / len(shared), 3)
                if shared
                else None
            ),
        }
    write_result(result, args.out)
    return 0 if not missing else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score forced-choice pair sheets")
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--judgements", type=Path, required=True)
    parser.add_argument("--judgements-b", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    return run_cli(cmd_score_pairs, build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
