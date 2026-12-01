"""A blinded sheet of score-key items for the owner to mark natural or not.

    python -m scripts.eval_harness.naturalness.owner_sheet --run-dir <dir> [...] --key <file> \
        --out <file> [--n 20]

Items come from the score key (`conv turn r<k>`, labels already blind), half voice and half
typed, chosen by the sha256 of the item. Each item shows the conversation so far as that
variant had it, then the reply to mark. The owner's marks come back as lines
`conv turn r<k> yes|no`, which `score --owner` compares with judge A. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from . import run_cli
from .worksheet import load_variants, reply_line

_INSTRUCTIONS = (
    "Owner sheet. For each item, read the conversation so far and answer one question: does "
    "the last reply sound like a natural reply from MIST? One line per item: the item's label "
    "and yes or no, for example `S1 0 r2 yes`."
)


def cmd_owner_sheet(args: argparse.Namespace) -> int:
    """Write the owner sheet; print counts."""
    key = json.loads(args.key.read_text(encoding="utf-8"))
    variants = load_variants(args.run_dir, None, judged_only=True)
    by_channel: dict[str, list[str]] = defaultdict(list)
    for item, variant in key.items():
        conv, turn, _ = item.split()
        rec = variants.get(variant, {}).get((conv, int(turn)))
        if rec is not None:
            by_channel[rec["channel"]].append(item)
    half = args.n // 2
    chosen: list[str] = []
    for channel, count in (("voice", half), ("text", args.n - half)):
        ranked = sorted(by_channel[channel], key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        chosen += ranked[:count]
    lines = [_INSTRUCTIONS, ""]
    for item in chosen:
        conv, turn, _ = item.split()
        recs = variants[key[item]]
        lines.append(f"## {item}")
        for t in range(int(turn) + 1):
            rec = recs.get((conv, t))
            if rec is None:
                continue
            lines.append(f"user: {rec['user']}")
            lines.append(("REPLY TO MARK: " if t == int(turn) else "mist: ") + reply_line(rec))
        lines.append("")
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(
        json.dumps(
            {
                "items": len(chosen),
                "voice": sum(1 for i in chosen if i in by_channel["voice"]),
                "typed": sum(1 for i in chosen if i in by_channel["text"]),
            }
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Blinded owner sheet of score-key items")
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=20)
    return parser


def main(argv: list[str] | None = None) -> int:
    return run_cli(cmd_owner_sheet, build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
