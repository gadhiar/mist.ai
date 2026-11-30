"""Time the memory fetch alone, over copies of the stores (H10).

The answer run (`memory_answer_run.py`) times the fetch inside whole turns; this run times it
with nothing else on the path, over the stores a live backend holds, so its figures are the
fetch's own. It never opens a live store: the memory index, the vault sidecar and the event
store are copied, with any write-ahead log, into a temporary directory first, and only the
copies are opened. Each copy must pass `PRAGMA quick_check`, because a write between copying a
file and its log can tear the copy: take it from a stopped backend or at a quiet moment. The
directory goes when the run ends.

The read path is built by `build_memory_read_path`, as the server builds it, with:

- `graph_executor=None`, so there is no runtime and nothing refreshes the index copy;
- the copied `EventStore` and sidecar, the image's embedder (`EmbeddingGenerator` on the
  configured model and device) and the planner's token counter (`ApproximateTokenCounter`);
- `note_path_for=functools.partial(session_note_path, VaultWriter(<VaultConfig on the
  temporary directory>))`, which gives the session notes' file names, all the session window
  matches on;
- `session_origin="eval"`, so the window and suppression read the copy's `real` sessions;
- `profile_path=None`: leaving the profile in the note pool changes at most one candidate, not
  the timing;
- `refresh_periodic=False` and `load_reranker=True`; `aclose()` at the end.

The config is the environment's (`KnowledgeConfig.from_env`) with the memory index at the copy,
`deadline_ms` from `--deadline-ms` and `rerank_device` from `--rerank-device`.

Each fetch is a `MemoryFetcher.fetch_outcome` (`fetch` returns its `.result`, so the timed path
is the same; the outcome adds the fused candidates the window count reads) at full power with
the config's default budget (`MemoryConfig.block_tokens_for` of the full profile). Every
request's `now` is the copy's latest turn time (`max(timestamp)` of its turns), the field the
live turn fills from `_resolve_recorded_at`, so dated words ("yesterday", "last time") resolve
against the day the copy was taken, whenever the run happens. Every call is a new session, so
stage 1 is never reused: the cold case, an upper bound on a later turn of a conversation.
`--warmup N` fetches are made first and discarded; then each query is fetched `--repeat` times.

`--queries` is JSONL, one object per line with a `query` string; other keys are ignored, so a
probe file serves.

The output (`--out`, JSON) holds counts and milliseconds only, never a query, an item or a
path: the number of queries, warm-up fetches, repeats and timed fetches; the deadline and the
budget; the reranker's backend, the device asked for, the device it loaded on and whether it
fell back to the CPU (a run whose reranker fell back is reported as such, never timed as the
GPU); P50, P95 and maximum of each stage of the trace's timings (`stage1`, `stage2`, `rerank`,
`queue_wait`, `critical_path`); the share of fetches degraded, overall and by reason; the pairs
reranked per fetch; and the session window's hits (fused candidates the window pool found) in
total and the fetches with any.

Usage, from the repository root (`/app` in the image):
    python -m scripts.eval_harness.memory_latency_run --memory-index <db> --sidecar <db>
        --event-store <db> --queries <jsonl> --deadline-ms 50 --rerank-device cuda
        --warmup 5 --repeat 3 --out <json>

Exit 0, or 2 when a store or the query file is missing or unusable.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import math
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.chat.context_budget import ApproximateTokenCounter  # noqa: E402
from backend.errors import MistError  # noqa: E402
from backend.factories import MemoryReadPath  # noqa: E402
from backend.interfaces import EmbeddingProvider  # noqa: E402
from backend.knowledge.config import KnowledgeConfig  # noqa: E402
from backend.memory.fetcher import FetchOutcome  # noqa: E402
from backend.memory.models import MemoryRequest, ServingProfile  # noqa: E402
from backend.memory.serving import SERVING_TIER  # noqa: E402
from backend.memory.sources import NOTE_WINDOW_POOL  # noqa: E402

SESSION_ORIGIN = "eval"
STAGES = ("stage1", "stage2", "rerank", "queue_wait", "critical_path")
FULL = ServingProfile("full", SERVING_TIER)


class LatencyRunError(MistError):
    """Raised when a store or the query file cannot be used."""


# ---------------------------------------------------------------------------
# The copies
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StoreCopies:
    """The three stores' copies in the run's temporary directory."""

    index: Path
    sidecar: Path
    event_store: Path


def check_copy(copy: Path) -> None:
    """Refuse a copy that fails `PRAGMA quick_check`.

    The database and its write-ahead log are copied one after the other, so a backend writing
    between the two can leave a copy whose pages disagree. Timing a torn copy would time
    whatever its damage does to the fetch, so the run stops instead.

    Raises:
        LatencyRunError: The copy fails the check or cannot be opened.
    """
    try:
        conn = sqlite3.connect(copy)
        try:
            rows = conn.execute("PRAGMA quick_check").fetchall()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        rows = [(str(exc),)]
    if rows != [("ok",)]:
        raise LatencyRunError(
            f"the copy of {copy.name} fails PRAGMA quick_check ({rows[0][0]}); copy the stores "
            "from a stopped backend or at a quiet moment"
        )


def copy_store(source: Path, directory: Path) -> Path:
    """Copy a sqlite store and its write-ahead log as bytes into `directory`, then check it.

    Raises:
        LatencyRunError: `source` is not a file, or its copy fails `check_copy`.
    """
    if not source.is_file():
        raise LatencyRunError(f"not a file: {source.name}")
    dest = directory / source.name
    shutil.copyfile(source, dest)
    wal = source.with_name(source.name + "-wal")
    if wal.is_file():
        shutil.copyfile(wal, dest.with_name(dest.name + "-wal"))
    check_copy(dest)
    return dest


def copy_stores(index: Path, sidecar: Path, event_store: Path, directory: Path) -> StoreCopies:
    """Copy the three stores, each into a directory of its own so names cannot collide."""
    copies = []
    for name, source in (("index", index), ("sidecar", sidecar), ("event_store", event_store)):
        target = directory / name
        target.mkdir()
        copies.append(copy_store(source, target))
    return StoreCopies(*copies)


def latest_turn(event_store: Path) -> datetime:
    """The latest turn time in the event store at `event_store`, read-only.

    Raises:
        LatencyRunError: The store has no turns or cannot be read.
    """
    uri = f"{event_store.resolve().as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
        try:
            row = conn.execute("SELECT MAX(timestamp) FROM conversation_turn_events").fetchone()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise LatencyRunError(f"the event store copy cannot be read: {exc}") from exc
    if row is None or row[0] is None:
        raise LatencyRunError("the event store copy has no turns, so there is no `now`")
    latest = datetime.fromisoformat(row[0])
    return latest if latest.utcoffset() is not None else latest.replace(tzinfo=UTC)


def load_queries(path: Path) -> tuple[str, ...]:
    """The `query` of each JSONL row.

    Raises:
        LatencyRunError: The file is missing, a row is not an object with a non-empty
            `query`, or there are no rows.
    """
    if not path.is_file():
        raise LatencyRunError(f"not a file: {path.name}")
    queries: list[str] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LatencyRunError(f"queries line {number} is not JSON: {exc.msg}") from exc
        query = row.get("query") if isinstance(row, dict) else None
        if not isinstance(query, str) or not query.strip():
            raise LatencyRunError(f"queries line {number} has no `query` string")
        queries.append(query)
    if not queries:
        raise LatencyRunError("the query file has no queries")
    return tuple(queries)


# ---------------------------------------------------------------------------
# The figures
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], share: float) -> float:
    """The nearest-rank percentile of `values` at `share` (0 to 1]; 0.0 for none."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(share * len(ordered)))
    return float(ordered[rank - 1])


def spread(values: Sequence[float]) -> dict[str, float]:
    """P50, P95 and maximum of `values`."""
    return {
        "p50": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "max": float(max(values)) if values else 0.0,
    }


def window_hits(outcome: FetchOutcome) -> int:
    """The fused candidates the session window found in one fetch."""
    return sum(1 for fused in outcome.fused if NOTE_WINDOW_POOL in fused.candidate.ranks)


def rerank_report(config: KnowledgeConfig, reranker: object) -> dict[str, object]:
    """Where the reranker runs, against where it was asked to.

    `CrossEncoderReranker` fixes its device at construction and keeps it as `_device`; a load
    that failed on `cuda` is retried on a CPU instance, and one that failed there too gives
    `NullReranker`, which has none.
    """
    memory = config.memory
    local = memory.rerank_backend == "local"
    device = getattr(reranker, "_device", None) if local else None
    requested = memory.rerank_device
    return {
        "backend": memory.rerank_backend,
        "requested_device": requested,
        "device": device,
        "cpu_fallback": memory.rerank_backend == "local" and requested != "cpu" and device == "cpu",
    }


def summarise(
    outcomes: Sequence[FetchOutcome],
    *,
    queries: int,
    warmup: int,
    repeat: int,
    config: KnowledgeConfig,
    budget: int,
    rerank: dict[str, object],
) -> dict[str, object]:
    """The report: counts and milliseconds, never a query, an item or a path."""
    timings = [outcome.result.stage.timings for outcome in outcomes]
    by_stage = {
        "stage1": [t.stage1_ms for t in timings],
        "stage2": [t.stage2_ms for t in timings],
        "rerank": [t.rerank_ms for t in timings],
        "queue_wait": [t.queue_wait_ms for t in timings],
        "critical_path": [t.total_ms for t in timings],
    }
    fetches = len(outcomes)
    reasons = Counter(
        str(outcome.result.degraded_reason)
        for outcome in outcomes
        if outcome.result.degraded_reason is not None
    )
    pairs = [float(outcome.result.reranked) for outcome in outcomes]
    hits = [window_hits(outcome) for outcome in outcomes]
    return {
        "queries": queries,
        "warmup": warmup,
        "repeat": repeat,
        "fetches": fetches,
        "deadline_ms": config.memory.deadline_ms,
        "budget_tokens": budget,
        "rerank": rerank,
        "timings_ms": {stage: spread(by_stage[stage]) for stage in STAGES},
        "degraded": {
            "share": sum(reasons.values()) / fetches if fetches else 0.0,
            "by_reason": {reason: count / fetches for reason, count in sorted(reasons.items())},
        },
        "reranked_pairs": {**spread(pairs), "mean": sum(pairs) / fetches if fetches else 0.0},
        "window_hits": {"total": sum(hits), "fetches_with_hits": sum(1 for h in hits if h)},
    }


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def run_config(base: KnowledgeConfig, args: argparse.Namespace, copies: StoreCopies, vault: Path):
    """`base` with the memory index at its copy, the run's deadline and reranker device."""
    return replace(
        base,
        event_store=replace(
            base.event_store, db_path=str(copies.event_store), session_origin=SESSION_ORIGIN
        ),
        vault=replace(base.vault, root=str(vault), git_auto_init=False),
        memory=replace(
            base.memory,
            index_path=str(copies.index),
            deadline_ms=args.deadline_ms,
            rerank_device=args.rerank_device,
        ),
    )


async def run_latency(
    args: argparse.Namespace,
    *,
    base: KnowledgeConfig,
    embedder: EmbeddingProvider,
    builder: Callable[..., MemoryReadPath],
    directory: Path,
) -> dict[str, object]:
    """Copy the stores into `directory`, build the read path over the copies and time it."""
    from backend.event_store.store import EventStore
    from backend.vault.session_paths import session_note_path
    from backend.vault.sidecar_index import VaultSidecarIndex
    from backend.vault.writer import VaultWriter

    queries = load_queries(args.queries)
    copies = copy_stores(args.memory_index, args.sidecar, args.event_store, directory)
    now = latest_turn(copies.event_store)
    config = run_config(base, args, copies, directory / "vault")

    event_store = EventStore(db_path=str(copies.event_store))
    event_store.initialize()
    sidecar = VaultSidecarIndex(
        replace(config.sidecar_index, db_path=str(copies.sidecar)), embedder
    )
    try:
        sidecar.initialize()
        read_path = builder(
            config,
            graph_executor=None,
            embedding_generator=embedder,
            event_store=event_store,
            vault_sidecar=sidecar,
            counter=ApproximateTokenCounter(),
            placement=config.context_budget.delta_placement,
            profile_path=None,
            note_path_for=functools.partial(session_note_path, VaultWriter(config.vault)),
            session_origin=SESSION_ORIGIN,
            refresh_periodic=False,
            load_reranker=True,
        )
        try:
            budget = config.memory.block_tokens_for(FULL)
            calls = 0

            async def fetch(query: str) -> FetchOutcome:
                nonlocal calls
                calls += 1
                return await read_path.fetcher.fetch_outcome(
                    MemoryRequest(
                        session_id=f"latency-{calls}",
                        conversation_id=None,
                        query_text=query,
                        now=now,
                        recent_user_turns=(),
                        turn_index=0,
                        conversation_start=True,
                        budget_tokens=budget,
                        serving=FULL,
                    )
                )

            for n in range(args.warmup):
                await fetch(queries[n % len(queries)])
            outcomes = [await fetch(query) for _ in range(args.repeat) for query in queries]
            return summarise(
                outcomes,
                queries=len(queries),
                warmup=args.warmup,
                repeat=args.repeat,
                config=config,
                budget=budget,
                rerank=rerank_report(config, read_path.reranker),
            )
        finally:
            await read_path.aclose()
    finally:
        sidecar.close()
        event_store.close()


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative, got {value}")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be positive, got {value}")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Time the memory fetch over store copies.")
    parser.add_argument("--memory-index", type=Path, required=True, help="Memory index to copy.")
    parser.add_argument("--sidecar", type=Path, required=True, help="Vault sidecar to copy.")
    parser.add_argument("--event-store", type=Path, required=True, help="Event store to copy.")
    parser.add_argument("--queries", type=Path, required=True, help="JSONL with `query` rows.")
    parser.add_argument("--deadline-ms", type=_positive_int, default=50, help="Fetch deadline.")
    parser.add_argument("--rerank-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--warmup", type=_non_negative_int, default=5, help="Untimed fetches.")
    parser.add_argument("--repeat", type=_positive_int, default=3, help="Fetches per query.")
    parser.add_argument("--out", type=Path, required=True, help="Report file (JSON).")
    return parser


def _default_embedder() -> EmbeddingProvider:
    from backend.knowledge.embeddings.embedding_generator import EmbeddingGenerator

    config = KnowledgeConfig.from_env()
    return EmbeddingGenerator(
        config.embedding.model_name, device=config.embedding.resolved_device()
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    config_factory: Callable[[], KnowledgeConfig] | None = None,
    embedder_factory: Callable[[], EmbeddingProvider] | None = None,
    builder: Callable[..., MemoryReadPath] | None = None,
) -> int:
    args = _parser().parse_args(argv)
    if builder is None:
        from backend.factories import build_memory_read_path

        builder = build_memory_read_path
    try:
        base = (config_factory or KnowledgeConfig.from_env)()
        embedder = (embedder_factory or _default_embedder)()
        with tempfile.TemporaryDirectory(prefix="memory-latency-run-") as scratch:
            report = asyncio.run(
                run_latency(
                    args, base=base, embedder=embedder, builder=builder, directory=Path(scratch)
                )
            )
    except (MistError, OSError, ValueError) as exc:
        print(f"[memory-latency-run] error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    args.out.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    if report["rerank"]["cpu_fallback"]:  # type: ignore[index]
        print(
            "[memory-latency-run] the reranker fell back to the CPU; these are CPU timings",
            file=sys.stderr,
        )
    print(f"[memory-latency-run] {report['fetches']} fetches timed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
