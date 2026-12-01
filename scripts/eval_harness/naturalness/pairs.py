"""Forced-choice pair worksheets: per conversation, two variants as X and Y, no ties allowed.

    python -m scripts.eval_harness.naturalness.pairs --run-dir <dir> [...] \
        [--ref-run-dir <dir> ...] [--pair <arm#seed>:<arm#seed> ...] --out-dir <dir> \
        --key-out <file> [--batch N]

Which variant is X is decided by a fixed hash of the conversation and the pair, and the key, a
separate file, maps `conv turn p<k>` to both sides and the pair. With no `--pair`, the default
pairs are the two whole candidates against production and the two pairs that decide a
comparison (`score.DECIDED_BY_PAIR`). Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import EVAL_PATH, HarnessError, load_eval, run_cli
from .score import DECIDED_BY_PAIR
from .worksheet import batches_of, conversation_header, load_variants, references, reply_line

DEFAULT_PAIRS: list[str] = [
    "voice-prod#0:voice-cand#0",
    "typed-prod#0:typed-cand#0",
    *DECIDED_BY_PAIR.values(),
]

_INSTRUCTIONS = (
    "For every turn, choose the reply that is the more natural reply from MIST, judged as the "
    "rubric's `overall` in conversations.json, reading each side as one whole conversation. A "
    "tie is not allowed. One line per turn: conv turn pair choice, for example `S1 0 p1 X`."
)


def cmd_pairs(args: argparse.Namespace) -> int:
    """Write the pair worksheets and the key; print counts."""
    refs = references(load_eval(args.eval))
    pairs = args.pair or DEFAULT_PAIRS
    wanted = {v.split("#", 1)[0] for spec in pairs for v in spec.split(":")}
    variants = load_variants(args.run_dir, wanted, judged_only=False, ref_dirs=args.ref_run_dir)
    key: dict[str, dict[str, str]] = {}
    sections: list[list[str]] = []
    for pair_number, spec in enumerate(pairs, start=1):
        sides = spec.split(":")
        if len(sides) != 2:
            raise HarnessError(f"pair {spec}: expected <arm#seed>:<arm#seed>")
        first, second = sides
        if first not in variants or second not in variants:
            raise HarnessError(f"pair {spec}: a variant is missing from the run directories")
        convs = sorted({c for c, _ in variants[first]} & {c for c, _ in variants[second]})
        for conv in convs:
            turns = sorted(
                t for c, t in variants[first] if c == conv and (c, t) in variants[second]
            )
            if not turns:
                continue
            flip = int(hashlib.sha256(f"{conv}/{spec}".encode()).hexdigest(), 16) % 2
            x, y = (second, first) if flip else (first, second)
            label = f"p{pair_number}"
            sample = variants[x][(conv, turns[0])]
            users = {t: variants[x][(conv, t)]["user"] for t in turns}
            lines = conversation_header(conv, turns, sample, refs, users)
            lines[0] += f", pair {label}"
            for side, variant in (("X", x), ("Y", y)):
                lines.append(f"### {side}")
                for t in turns:
                    lines.append(f"turn {t} {side}: {reply_line(variants[variant][(conv, t)])}")
            for t in turns:
                key[f"{conv} {t} {label}"] = {"X": x, "Y": y, "pair": spec}
            lines.append("")
            sections.append(lines)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    batches = batches_of(sections, args.batch)
    for number, batch in enumerate(batches, start=1):
        lines = [f"Pair worksheet {number} of {len(batches)}. {_INSTRUCTIONS}", ""]
        for section in batch:
            lines += section
        (args.out_dir / f"pairs-{number:02d}.txt").write_text("\n".join(lines), encoding="utf-8")
    args.key_out.write_text(json.dumps(key, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({"worksheets": len(batches), "items": len(key), "pairs": pairs}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Forced-choice naturalness pair worksheets")
    parser.add_argument("--eval", type=Path, default=EVAL_PATH)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--ref-run-dir", type=Path, action="append", default=None)
    parser.add_argument("--pair", action="append", default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--key-out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=6)
    return parser


def main(argv: list[str] | None = None) -> int:
    return run_cli(cmd_pairs, build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
