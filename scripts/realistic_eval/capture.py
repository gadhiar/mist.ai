"""Freeze the requests MIST builds for each eval case as `rec-capture/1` files.

    python -m scripts.realistic_eval.capture --cases <jsonl> --out <dir> --inputs <dir>
        --render-commit <sha> [--context-profile live|clean] [--embedder real|fake]

`--inputs` is the data home's `inputs/` directory (`live/MIST.md`, `live/users/user.md`,
`live/identity/`, `live/persona-context.json`, `live/persona-context.clean.json`,
`life/life-facts.jsonl`). Each case is rendered once by `render.capture_case` in a scratch
directory of its own and written as canonical JSON to `<out>/<case_id>.json`.
`--context-profile` overrides every case's own profile. `--embedder real` loads
all-MiniLM-L6-v2 from the backend image's `/opt/models`; `fake` is `ConceptEmbedder`, for
tests and machines without the model.

The knowledge config is `KnowledgeConfig.from_env()`, so run it inside the backend container
to render under production's knowledge settings. No capability environment is passed: the
fixture world parses only the variables `fixture_world.capability_config` sets, so the
capabilities run on the code's default settings over the case's `state.capabilities.enabled`.
Production's daily instance, as of 2026-11-27, sets no `MIST_CAPABILITY_POLICY_FILE`, no
`MIST_CAPABILITIES`, no lights default target and no alarm or ring overrides, so it runs on
the same defaults, and a lights act the policy holds for confirmation is held as production
holds it. That instance builds clock, alarms, timers and lights and no music: an unset
`MIST_CAPABILITIES` names all five, but the factory builds music only when a Spotify client id
is set, and none is. That is why the schema's `daily` profile leaves music out.

Output is counts only: no case text, no prompt text. Exit 0 when every case is captured, 2
on a bad argument or a case file that does not read or validate (nothing is rendered), and
5 when some cases fail (the rest are written). A failed case is named on stderr by its id
and the error's class only.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from backend.errors import MistError
from backend.interfaces import EmbeddingProvider

from .fixture_graph import ConceptEmbedder
from .render import RenderError, capture_case, load_memory
from .schema import (
    CONTEXT_PROFILES,
    REC_CASE,
    RecordFileError,
    canonical_json,
    iter_jsonl,
    validate,
)

EXIT_OK, EXIT_BAD_INPUT, EXIT_PARTIAL = 0, 2, 5
REAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.capture",
        description="Render eval cases through MIST's turn and freeze the requests it builds.",
    )
    parser.add_argument("--cases", required=True, type=Path, help="rec-case/1 JSON lines")
    parser.add_argument("--out", required=True, type=Path, help="directory for the captures")
    parser.add_argument("--inputs", required=True, type=Path, help="the data home's inputs/")
    parser.add_argument("--render-commit", required=True, help="the commit rendering the cases")
    parser.add_argument("--context-profile", choices=CONTEXT_PROFILES, default=None)
    parser.add_argument("--embedder", choices=("real", "fake"), default="real")
    return parser


def _read_cases(path: Path) -> list[dict] | None:
    """Every case in the file, or None (with a count on stderr) if any line is bad."""
    cases: list[dict] = []
    bad = 0
    try:
        for _number, record in iter_jsonl(path):
            if validate(REC_CASE, record):
                bad += 1
            else:
                cases.append(record)
    except RecordFileError as exc:
        print(f"case file unreadable: line {exc.line}", file=sys.stderr)
        return None
    ids = [case["case_id"] for case in cases]
    duplicates = len(ids) - len(set(ids))
    if bad or duplicates:
        print(f"case file invalid: {bad} bad, {duplicates} duplicate ids", file=sys.stderr)
        return None
    return cases


def _embedder(kind: str) -> EmbeddingProvider:
    if kind == "fake":
        return ConceptEmbedder()
    from backend.knowledge.embeddings.embedding_generator import EmbeddingGenerator

    return EmbeddingGenerator(model_name=REAL_EMBEDDING_MODEL)


async def _capture_all(
    cases: Sequence[Mapping], args: argparse.Namespace, embedder: EmbeddingProvider
) -> tuple[int, int]:
    captured = failed = 0
    args.out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        case_id = case["case_id"]
        try:
            memory = load_memory(args.inputs, case, context_profile=args.context_profile)
            with tempfile.TemporaryDirectory(prefix="realistic-eval-render-") as work:
                record = await capture_case(
                    case,
                    memory,
                    embedder=embedder,
                    render_commit=args.render_commit,
                    workdir=Path(work),
                )
        except (RenderError, MistError, RecordFileError, ValueError, KeyError, OSError) as exc:
            failed += 1
            print(f"{case_id}: {type(exc).__name__}", file=sys.stderr)
            continue
        path = args.out / f"{case_id}.json"
        path.write_text(canonical_json(record), encoding="utf-8", newline="\n")
        captured += 1
    return captured, failed


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_BAD_INPUT
    cases = _read_cases(args.cases)
    if cases is None:
        return EXIT_BAD_INPUT
    captured, failed = asyncio.run(_capture_all(cases, args, _embedder(args.embedder)))
    print(f"captured {captured}, failed {failed}")
    return EXIT_PARTIAL if failed else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
