"""Replay a directory of frozen captures on one llama-server arm, resumably, as `rec-run/1`.

    python -m scripts.realistic_eval.run --captures <dir> --arm <arm.json> --condition <c>
        --samples <k> [--temperature greedy|production] --out <jsonl>
        [--arm-name <name>] [--life-facts <jsonl>] [--embedder real|fake]

`--captures` holds one `<case_id>.json` per case (`capture`'s output). `--arm` is one arm
object, or an arms document such as `arms.example.json`, from which `--arm-name` picks one.
Each capture is put under `--condition` (`oracles.apply_condition`) and replayed `--samples`
times through `loop.run_key`; a fast-path capture holds no request and is graded from the
capture alone, so it is counted and skipped. `--life-facts` is the approved `rec-life/1`
sheet, which C3 and C5 need on a live capture. `--embedder` is the one the captures were
rendered with (`capture`'s flag), for the dispatcher's world.

Resume: rows are keyed by (case, arm, condition, sample, site), and a key's rows are appended
together once the key is done. A rerun skips every key already in `--out` with no error, and
runs again any key whose rows carry an error, after dropping those rows. An `--out` holding
rows at the other sampling mode is refused, so a file never mixes greedy and production rows.

The config is `KnowledgeConfig.from_env()`, so run it inside the backend container. Output is
counts and seconds per request only: no prompt, output or fixture text. Exit 0 when every key
ran clean, 2 on a bad argument or input (nothing is sent), 5 when some keys failed, with
counts per reason.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from backend.errors import MistError
from backend.interfaces import EmbeddingProvider

from .arms.llama_arm import ArmConfig, ArmConfigError, build_arm, load_arms
from .capture import REAL_EMBEDDING_MODEL
from .fixture_graph import ConceptEmbedder
from .loop import SAMPLING_MODES, Continuation, RunKey, run_key
from .oracles import TRANSFORMS, OracleError, apply_condition
from .schema import (
    REC_CAPTURE,
    REC_LIFE,
    REC_RUN,
    RecordFileError,
    canonical_json,
    read_json,
    read_jsonl,
    validate,
)

EXIT_OK, EXIT_BAD_INPUT, EXIT_PARTIAL = 0, 2, 5
NEEDS_LIFE_FACTS = ("C3", "C5")


class InputError(ValueError):
    """A bad argument or input file; the message names the file or flag, never its text."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.run",
        description="Replay frozen captures on a llama-server arm; prints counts only.",
    )
    parser.add_argument("--captures", required=True, type=Path, help="directory of captures")
    parser.add_argument("--arm", required=True, type=Path, help="an arm or arms JSON file")
    parser.add_argument("--arm-name", default=None, help="the arm to use from an arms document")
    parser.add_argument("--condition", required=True, help="C0-C5 or a C-null variant")
    parser.add_argument("--samples", required=True, type=int, help="samples per case, >= 1")
    parser.add_argument("--temperature", choices=SAMPLING_MODES, default="greedy")
    parser.add_argument("--out", required=True, type=Path, help="rec-run/1 JSON lines")
    parser.add_argument("--life-facts", type=Path, default=None, help="approved rec-life/1")
    parser.add_argument("--embedder", choices=("real", "fake"), default="real")
    return parser


# --------------------------------------------------------------------------- inputs


def _arm(path: Path, name: str | None) -> ArmConfig:
    arms = load_arms(path)
    if name is not None:
        if name not in arms:
            raise InputError(f"{path}: no arm named {name}")
        return arms[name]
    if len(arms) != 1:
        raise InputError(f"{path}: holds {len(arms)} arms; pick one with --arm-name")
    return next(iter(arms.values()))


def _captures(directory: Path) -> list[dict]:
    if not directory.is_dir():
        raise InputError(f"{directory}: not a directory")
    records: list[dict] = []
    for path in sorted(directory.glob("*.json")):
        data = read_json(path)
        if not isinstance(data, dict) or validate(REC_CAPTURE, data):
            raise InputError(f"{path.name}: not a valid capture")
        if "case" not in data or "fixtures" not in data:
            raise InputError(f"{path.name}: the capture lacks the renderer's case and fixtures")
        records.append(data)
    ids = [record["case_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise InputError(f"{directory}: {len(ids) - len(set(ids))} duplicate case ids")
    return records


def _life_facts(path: Path | None) -> list[dict] | None:
    if path is None:
        return None
    facts = read_jsonl(path)
    bad = sum(1 for fact in facts if validate(REC_LIFE, fact))
    if bad:
        raise InputError(f"{path}: {bad} invalid life fact(s)")
    return facts


def _existing(out: Path, sampling: str) -> tuple[list[dict], set[RunKey]]:
    """The rows to keep (keys done without error) and those keys."""
    if not out.exists():
        return [], set()
    rows = read_jsonl(out)
    for row in rows:
        if row.get("schema") != REC_RUN:
            raise InputError(f"{out}: holds a record that is not {REC_RUN}")
        if row.get("sampling") != sampling:
            raise InputError(f"{out}: holds rows at another sampling mode")
    failed = {RunKey.of(row) for row in rows if row.get("error") is not None}
    kept = [row for row in rows if RunKey.of(row) not in failed]
    return kept, {RunKey.of(row) for row in kept}


def _embedder(kind: str) -> EmbeddingProvider:
    if kind == "fake":
        return ConceptEmbedder()
    from backend.knowledge.embeddings.embedding_generator import EmbeddingGenerator

    return EmbeddingGenerator(model_name=REAL_EMBEDDING_MODEL)


def _rewrite(out: Path, rows: Sequence[Mapping]) -> None:
    """Replace `out` with `rows`, atomically, so an interrupted rewrite loses nothing."""
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, out)


def _append(out: Path, rows: Sequence[Mapping]) -> None:
    with out.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(canonical_json(row) + "\n" for row in rows))
        handle.flush()
        os.fsync(handle.fileno())


# --------------------------------------------------------------------------- the run


class Tally:
    """Counts the run prints: keys, skips, failures by reason, requests and their seconds."""

    def __init__(self) -> None:
        self.run = 0
        self.skipped = 0
        self.fast_path = 0
        self.failures: Counter[str] = Counter()
        self.requests = 0
        self.seconds = 0.0

    def add_rows(self, rows: Sequence[Mapping]) -> None:
        """Count a key's requests (every attempt) and the seconds its clean sites took."""
        for row in rows:
            latency = row.get("latency") or {}
            attempts = latency.get("attempts")
            if attempts:
                self.requests += int(attempts)
            if row.get("error") is None and latency.get("total_ms") is not None:
                self.seconds += float(latency["total_ms"]) / 1000

    def lines(self, wall: float) -> list[str]:
        """The summary the run prints: counts and seconds only, never request text."""
        per = self.seconds / self.requests if self.requests else 0.0
        lines = [
            f"run: keys run {self.run}, skipped done {self.skipped}, fast path {self.fast_path},"
            f" failed {sum(self.failures.values())}",
            f"requests {self.requests}, seconds per request {per:.2f}, wall seconds {wall:.1f}",
        ]
        lines += [f"  {reason} {count}" for reason, count in sorted(self.failures.items())]
        return lines


async def _run_all(
    captures: Sequence[Mapping],
    config: ArmConfig,
    args: argparse.Namespace,
    done: set[RunKey],
    life_facts: list[dict] | None,
) -> Tally:
    tally = Tally()
    continuation = Continuation(embedder=_embedder(args.embedder))
    arm = build_arm(config)
    try:
        for capture in captures:
            keys = [
                RunKey(str(capture["case_id"]), config.name, args.condition, sample)
                for sample in range(args.samples)
            ]
            if not capture["requests"]:
                tally.fast_path += len(keys)
                continue
            todo = [key for key in keys if key not in done]
            tally.skipped += len(keys) - len(todo)
            if not todo:
                continue
            try:
                conditioned = apply_condition(capture, args.condition, life_facts=life_facts)
            except OracleError:
                tally.failures["oracle"] += len(todo)
                continue
            for key in todo:
                try:
                    rows = await run_key(
                        arm,
                        capture,
                        conditioned,
                        condition=args.condition,
                        sample=key.sample,
                        sampling=args.temperature,
                        continuation=continuation,
                        life_facts=life_facts,
                    )
                except (MistError, ValueError, KeyError, OSError) as exc:
                    tally.failures[f"key: {type(exc).__name__}"] += 1
                    continue
                _append(args.out, rows)
                tally.add_rows(rows)
                tally.run += 1
                if any(row["error"] is not None for row in rows):
                    tally.failures["site_error"] += 1
    finally:
        await arm.aclose()
    return tally


def _prepare(args: argparse.Namespace) -> tuple[ArmConfig, list[dict], list[dict] | None]:
    if args.condition not in TRANSFORMS:
        raise InputError(f"--condition must be one of {', '.join(TRANSFORMS)}")
    if args.samples < 1:
        raise InputError("--samples must be at least 1")
    config = _arm(args.arm, args.arm_name)
    captures = _captures(args.captures)
    life_facts = _life_facts(args.life_facts)
    if args.condition in NEEDS_LIFE_FACTS and life_facts is None:
        live = sum(1 for c in captures if c.get("context_profile") != "clean" and c["requests"])
        if live:
            raise InputError(f"{args.condition} on {live} live capture(s) needs --life-facts")
    return config, captures, life_facts


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_BAD_INPUT
    started = time.perf_counter()
    try:
        config, captures, life_facts = _prepare(args)
        kept, done = _existing(args.out, args.temperature)
    except (InputError, ArmConfigError, RecordFileError) as exc:
        print(f"run: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.out.exists() and len(kept) != len(read_jsonl(args.out)):
        _rewrite(args.out, kept)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tally = asyncio.run(_run_all(captures, config, args, done, life_facts))
    for line in tally.lines(time.perf_counter() - started):
        print(line)
    return EXIT_PARTIAL if tally.failures else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
