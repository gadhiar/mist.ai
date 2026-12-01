"""Score judged worksheets: per-variant rates, the seed spread, and each comparison's verdict.

    python -m scripts.eval_harness.naturalness.score --key <file> --judgements <file> \
        [--judgements-b <file>] [--owner <file>] [--run-dir <dir> ...] [--out <file>]

A judge line reads `<conv> <turn> r<k>` and eight integers 1-5 in the rubric's order; an owner
line reads `<conv> <turn> r<k> yes|no`. A line that does not parse, or names an item outside
the key, is refused (exit 2); key items with no judgement give exit 1 after the output.

Each comparison is a paired per-turn sign test on `overall` with ties dropped, between seed 0
of an arm and seed 0 of its reference, plus the natural-rate and correctness deltas. The seed
spread is the largest natural-rate difference between seed 1 and seed 0 of a two-seed arm, and
the verdict rules read it. `--judgements-b` adds a second judge's agreement and kappa on the
natural call; `--owner` adds the owner's agreement with judge A. With `--run-dir`, instrument
parity is read only on turns with no tool call in either record. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import EVAL_PATH, HarnessError, load_eval, run_cli
from .worksheet import DIMENSIONS, TWO_SEED_JUDGED, load_variants

JUDGE_LINE = re.compile(r"^\s*(\S+)\s+(\d+)\s+(r\d+)((?:\s+[1-5]){8})\s*$")
PAIR_LINE = re.compile(r"^\s*(\S+)\s+(\d+)\s+(p\d+)\s+([XY])\s*$")
OWNER_LINE = re.compile(r"^\s*(\S+)\s+(\d+)\s+(r\d+)\s+(yes|no)\s*$", re.I)

Scores = dict[str, dict[tuple[str, str], dict[str, int]]]

# Each judged comparison: arm -> (reference arm, what differs, rule). Rules:
# - core: the arm removes a designed component. "supported" when the reference beats the arm
#   (one-sided sign test p <= 0.05); "harms" when the arm beats the reference (p <= 0.05);
#   "no_worse" when the arm's win has p > 0.2, its natural rate is no more than the seed
#   spread above the reference's, and its correctness mean no more than 0.1 above;
#   otherwise "unclear".
# - adopt_if_better: the arm adds an optional change, adopted only when it beats the
#   reference at p <= 0.05.
# - adopt_if_no_worse: the arm's gain is latency (thinking off) or tokens (half budget);
#   adopted when the reference's win has p > 0.2, the natural rate drops by no more than the
#   seed spread and correctness by no more than 0.1.
# - measured: "push_wins" when the arm beats the reference at p <= 0.05, else
#   "fetch_not_beaten".
# - reported: counts and the sign test, no verdict.
COMPARISONS: dict[str, tuple[str, str, str]] = {
    "voice-cand": ("voice-prod", "the whole voice candidate", "adopt_if_better"),
    "voice-cand-p": ("voice-cand", "persona block and voice guide", "core"),
    "voice-cand-t": ("voice-cand", "static template sections", "core"),
    "voice-cand-r": ("voice-cand", "spoken register", "core"),
    "voice-cand-i": ("voice-cand", "vault push in place of the fetch", "measured"),
    "voice-cand-u": ("voice-cand", "the profile in the prefix", "core"),
    "voice-cand-n": ("voice-cand", "memory at all", "reported"),
    "voice-cand-k": ("voice-cand", "fetch at half budget", "adopt_if_no_worse"),
    "voice-cand-l": ("voice-cand", "tagged context", "core"),
    "voice-cand-g": ("voice-cand", "reasons-first prose", "core"),
    "voice-cand-h": ("voice-cand", "preference wording", "adopt_if_better"),
    "voice-cand-m": ("voice-cand", "MIST.md out of the prefix", "adopt_if_better"),
    "typed-cand": ("typed-prod", "the whole typed candidate", "adopt_if_better"),
    "typed-cand-r": ("typed-cand", "typed register", "core"),
    "typed-prod-off": ("typed-prod", "typed thinking off, production prompt", "adopt_if_no_worse"),
    "typed-cand-off": ("typed-cand", "typed thinking off, candidate prompt", "adopt_if_no_worse"),
    # The integrated build against its same-day control on `main`, both on the merged turn loop.
    "voice-after": ("voice-main", "the integrated build, voice", "adopt_if_better"),
    "typed-after": ("typed-main", "the integrated build, typed", "adopt_if_better"),
}

# The memory arms are also compared on the eval's `memory: none` turns, where the fetch can
# only cost naturalness.
MEMORY_NONE_COMPARED: tuple[str, ...] = (
    "voice-cand-i",
    "voice-cand-u",
    "voice-cand-n",
    "voice-cand-k",
)

# Instrument parity: the shipped build against the candidate the probe measured, judged only on
# turns with no tool call in either record, since tool turns ran a different loop in the probe.
PARITY: dict[str, str] = {"voice-after": "voice-cand", "typed-after": "typed-cand"}

# The two changes whose expected gain is small: the rubric sign test drops ties and cannot
# resolve a few points, so their adoption test is the forced-choice sign test of
# `score_pairs`, which drops nothing. Each pair puts the version without the change first, so
# `p_second_better` is the test; `score` still reports the rubric comparison beside it.
DECIDED_BY_PAIR: dict[str, str] = {
    "typed-cand-r": "typed-cand-r#0:typed-cand#0",
    "voice-cand-h": "voice-cand#0:voice-cand-h#0",
}


def binom_tail(k: int, n: int) -> float:
    """P(X >= k) for X ~ Binomial(n, 1/2); 1.0 when n is 0."""
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n


def read_lines(
    path: Path,
    key: dict[str, Any],
    pattern: re.Pattern[str],
    item_of: Callable[[re.Match[str]], str],
    value_of: Callable[[re.Match[str]], Any],
    what: str,
) -> dict[str, Any]:
    """Parse judge lines keyed by item; a line that does not parse is refused.

    Raises:
        HarnessError: A non-blank line does not match `pattern`, or names an item outside the
            key.
    """
    found: dict[str, Any] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        match = pattern.match(line)
        if not match:
            raise HarnessError(f"{path}:{number}: not a {what} line")
        item = item_of(match)
        if item not in key:
            raise HarnessError(f"{path}:{number}: {item} is not in the key")
        found[item] = value_of(match)
    return found


def _turn_item(match: re.Match[str]) -> str:
    return f"{match.group(1)} {match.group(2)} {match.group(3)}"


def read_judgements(path: Path, key: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Judge lines: the eight rubric scores per `conv turn label`."""
    return read_lines(
        path,
        key,
        JUDGE_LINE,
        _turn_item,
        lambda m: dict(zip(DIMENSIONS, map(int, m.group(4).split()), strict=True)),
        "judge",
    )


def read_owner(path: Path, key: dict[str, Any]) -> dict[str, bool]:
    """Owner lines: natural (yes) or not per `conv turn label`."""
    return read_lines(
        path, key, OWNER_LINE, _turn_item, lambda m: m.group(4).lower() == "yes", "owner"
    )


def read_pairs(path: Path, key: dict[str, Any]) -> dict[str, str]:
    """Pair lines: the chosen side, X or Y, per `conv turn pair`."""
    return read_lines(path, key, PAIR_LINE, _turn_item, lambda m: m.group(4), "pair")


def kappa(a: list[bool], b: list[bool]) -> dict[str, Any]:
    """Observed agreement and Cohen's kappa of two yes/no raters on the same items."""
    n = len(a)
    if n == 0:
        return {"shared_items": 0, "agreement": None, "cohen_kappa": None}
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return {
        "shared_items": n,
        "agreement": round(observed, 3),
        "cohen_kappa": round((observed - expected) / (1 - expected), 3) if expected < 1 else None,
    }


def compare(scores: Scores, arm: str, ref: str) -> dict[str, Any] | None:
    """Paired per-turn sign test on `overall`, ties dropped, plus rate and mean deltas."""
    a, b = scores.get(arm), scores.get(ref)
    if not a or not b:
        return None
    shared = sorted(set(a) & set(b))
    if not shared:
        return None
    wins = sum(1 for t in shared if a[t]["overall"] > b[t]["overall"])
    losses = sum(1 for t in shared if a[t]["overall"] < b[t]["overall"])
    n = wins + losses

    def natural(s: dict[tuple[str, str], dict[str, int]]) -> float:
        return sum(1 for t in shared if s[t]["overall"] >= 4) / len(shared)

    def mean(s: dict[tuple[str, str], dict[str, int]], dim: str) -> float:
        return statistics.mean(s[t][dim] for t in shared)

    return {
        "turns": len(shared),
        "arm_wins": wins,
        "ref_wins": losses,
        "ties": len(shared) - n,
        "p_arm_better": round(binom_tail(wins, n), 4),
        "p_ref_better": round(binom_tail(losses, n), 4),
        "natural_delta": round(natural(a) - natural(b), 3),
        "correctness_delta": round(mean(a, "correctness") - mean(b, "correctness"), 2),
    }


def verdict(rule: str, stats: dict[str, Any], spread: float) -> str:
    """Apply one comparison rule (see `COMPARISONS`) to its statistics."""
    if rule == "core":
        if stats["p_ref_better"] <= 0.05:
            return "supported"
        if stats["p_arm_better"] <= 0.05:
            return "harms"
        if (
            stats["p_arm_better"] > 0.2
            and stats["natural_delta"] <= spread
            and stats["correctness_delta"] <= 0.1
        ):
            return "no_worse"
        return "unclear"
    if rule == "adopt_if_better":
        return "adopt" if stats["p_arm_better"] <= 0.05 else "keep_reference"
    if rule == "adopt_if_no_worse":
        if (
            stats["p_ref_better"] > 0.2
            and -stats["natural_delta"] <= spread
            and -stats["correctness_delta"] <= 0.1
        ):
            return "adopt"
        return "keep_reference"
    if rule == "measured":
        return "push_wins" if stats["p_arm_better"] <= 0.05 else "fetch_not_beaten"
    if rule == "reported":
        return "reported"
    raise HarnessError(f"unknown rule {rule}")


def memory_none_turns(data: dict[str, Any]) -> set[tuple[str, str]]:
    """The eval's `memory: none` turns, as the score key names them (`conv`, `turn`)."""
    turns: set[tuple[str, str]] = set()
    for conv in data["conversations"]:
        for i, turn in enumerate(conv["turns"]):
            if turn.get("memory", "none") == "none":
                turns.add((conv["id"], str(i)))
                if conv.get("typed_variant"):
                    turns.add((f"{conv['id']}t", str(i)))
    return turns


def _subset(scores: Scores, variants: tuple[str, str], keep: Callable[[Any], bool]) -> Scores:
    return {v: {t: d for t, d in scores[v].items() if keep(t)} for v in variants}


def _parity(scores: Scores, run_dirs: list[Path] | None) -> dict[str, Any]:
    tool_turns: dict[str, set[tuple[str, str]]] | None = None
    if run_dirs:
        wanted = {name for pair in PARITY.items() for name in pair}
        tool_turns = {
            variant: {
                (conv, str(turn)) for (conv, turn), rec in recs.items() if rec.get("tool_calls")
            }
            for variant, recs in load_variants(run_dirs, wanted, judged_only=True).items()
        }
    parity: dict[str, Any] = {}
    for arm, twin in PARITY.items():
        a, b = f"{arm}#0", f"{twin}#0"
        if a not in scores or b not in scores:
            continue
        if tool_turns is None:
            parity[arm] = {
                "vs": twin,
                "verdict": "not computed: needs --run-dir, since parity is read on turns with "
                "no tool call in either run",
            }
            continue
        either = tool_turns.get(a, set()) | tool_turns.get(b, set())
        entry: dict[str, Any] = {"vs": twin}
        for side, keep in (
            ("no_tool_turns", lambda t, either=either: t not in either),
            ("tool_turns", lambda t, either=either: t in either),
        ):
            stats = compare(_subset(scores, (a, b), keep), a, b)
            entry[side] = (
                None
                if stats is None
                else {"turns": stats["turns"], "natural_delta": stats["natural_delta"]}
            )
        no_tool = entry["no_tool_turns"]
        entry["within_10_points"] = (
            None if no_tool is None else abs(no_tool["natural_delta"]) <= 0.10
        )
        parity[arm] = entry
    return parity


def cmd_score(args: argparse.Namespace) -> int:
    """Print (and with `--out` write) the score; exit 1 when key items lack a judgement."""
    key = json.loads(args.key.read_text(encoding="utf-8"))
    judged = read_judgements(args.judgements, key)
    missing = sorted(set(key) - set(judged))
    scores: Scores = defaultdict(dict)
    for item, dims in judged.items():
        conv, turn, _ = item.split()
        scores[key[item]][(conv, turn)] = dims
    result: dict[str, Any] = {"items": len(judged), "missing": len(missing), "variants": {}}
    for variant, rows in sorted(scores.items()):
        values = list(rows.values())
        result["variants"][variant] = {
            "n": len(values),
            "natural_rate": round(sum(1 for r in values if r["overall"] >= 4) / len(values), 3),
            "means": {d: round(statistics.mean(r[d] for r in values), 2) for d in DIMENSIONS},
        }
    spreads = {}
    for arm in sorted(TWO_SEED_JUDGED):
        stats = compare(scores, f"{arm}#1", f"{arm}#0")
        if stats is not None:
            spreads[arm] = {
                "natural_delta": stats["natural_delta"],
                "p_seed1_better": stats["p_arm_better"],
                "p_seed0_better": stats["p_ref_better"],
            }
    spread = max((abs(s["natural_delta"]) for s in spreads.values()), default=0.0)
    result["seed_spread"] = {"per_arm": spreads, "natural_rate_spread": spread}
    result["comparisons"] = {}
    for arm, (ref, what, rule) in COMPARISONS.items():
        stats = compare(scores, f"{arm}#0", f"{ref}#0")
        if stats is None:
            continue
        entry = {"vs": ref, "changes": what, "rule": rule, **stats}
        if arm in DECIDED_BY_PAIR:
            entry["rubric_verdict"] = verdict(rule, stats, spread)
            entry["verdict"] = f"decided by score_pairs {DECIDED_BY_PAIR[arm]}"
        else:
            entry["verdict"] = verdict(rule, stats, spread)
        result["comparisons"][arm] = entry
    none_turns = memory_none_turns(load_eval(args.eval))
    for arm in MEMORY_NONE_COMPARED:
        ref = COMPARISONS[arm][0]
        a, b = f"{arm}#0", f"{ref}#0"
        if a not in scores or b not in scores:
            continue
        stats = compare(_subset(scores, (a, b), lambda t: t in none_turns), a, b)
        if stats is not None:
            result.setdefault("memory_none_comparisons", {})[arm] = {"vs": ref, **stats}
    parity = _parity(scores, args.run_dir)
    if parity:
        result["instrument_parity"] = parity
    if args.judgements_b is not None:
        second = read_judgements(args.judgements_b, key)
        shared = sorted(set(judged) & set(second))
        result["agreement"] = {
            **kappa(
                [judged[i]["overall"] >= 4 for i in shared],
                [second[i]["overall"] >= 4 for i in shared],
            ),
            "overall_mean_abs_diff": (
                round(
                    statistics.mean(
                        abs(judged[i]["overall"] - second[i]["overall"]) for i in shared
                    ),
                    2,
                )
                if shared
                else None
            ),
        }
    if args.owner is not None:
        # The owner's natural-or-not marks against judge A's natural calls: a validity check on
        # the judge rather than a second consistency check.
        owner = read_owner(args.owner, key)
        shared = sorted(set(judged) & set(owner))
        result["owner_validity"] = {
            **kappa([judged[i]["overall"] >= 4 for i in shared], [owner[i] for i in shared]),
            "judge_natural": sum(1 for i in shared if judged[i]["overall"] >= 4),
            "owner_natural": sum(1 for i in shared if owner[i]),
        }
    write_result(result, args.out)
    return 0 if not missing else 1


def write_result(result: dict[str, Any], out: Path | None) -> None:
    """Print the result as JSON, and write it to `out` when given."""
    text = json.dumps(result, indent=2)
    print(text)
    if out is not None:
        out.write_text(text, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score judged naturalness worksheets")
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--judgements", type=Path, required=True)
    parser.add_argument("--judgements-b", type=Path, default=None)
    parser.add_argument("--eval", type=Path, default=EVAL_PATH)
    parser.add_argument("--owner", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, action="append", default=None)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    return run_cli(cmd_score, build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
