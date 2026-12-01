"""The recall eval's memory arms: the server's read path, built over copies of its stores.

The runner builds the memory read path the way the server does, with the eval's own inputs:
the fact index and the event store are copied first, so a run never opens a live store in
place; there is no graph executor, so nothing refreshes the index during a run; the session
origin is `eval`. The builder and the handler's attach seam are looked up by name, and every
goal-only module is imported inside a function, so the runner still mounts into an image where
they have not landed: an image with no builder records `unavailable`, and a handler with no seam
records `built, not attached`.
"""

from __future__ import annotations

import dataclasses
import functools
import shutil
from pathlib import Path
from typing import Any

from backend.errors import MistError

from . import HarnessError

ABSENT: Any = object()
"""The builder an image without `build_memory_read_path` gives."""

DEFAULT_DEADLINE_MS = 2000
"""The fetch deadline of an eval run: wide, so a slow container does not drop the block."""


def resolve_builder(module: Any) -> Any:
    """The module's `build_memory_read_path`, or `ABSENT` when it has none."""
    return getattr(module, "build_memory_read_path", ABSENT)


def default_builder() -> Any:
    """The backend's builder, resolved at run time."""
    import backend.factories

    return resolve_builder(backend.factories)


def check_flags(args: Any) -> None:
    """Refuse an index without an event store, or the reverse: the read path needs both."""
    if (args.memory_index is None) != (args.event_store is None):
        raise HarnessError("--memory-index and --event-store go together")


def wanted(args: Any) -> bool:
    """Whether this run builds the read path."""
    return args.memory == "on" and args.memory_index is not None


def copy_store(source: Path, dest: Path) -> Path:
    """Copy a sqlite store and its write-ahead log as bytes, so the run opens only the copy."""
    if not source.is_file():
        raise HarnessError(f"not a file: {source.name}")
    shutil.copyfile(source, dest)
    wal = source.with_name(source.name + "-wal")
    if wal.is_file():
        shutil.copyfile(wal, dest.with_name(dest.name + "-wal"))
    return dest


def arm_config(config: Any, args: Any, index_copy: Path | None) -> Any:
    """`config` with the arm's memory settings applied.

    `--memory off` turns the vault auto-inject off and, where the config has the read path's
    settings, the read path too (`voice-cand-n`). Otherwise the deadline, the budget and
    `select_k` are applied, and the index path points at the copy. A config with no `memory`
    field (an image of `main`) is left as it is.

    Raises:
        HarnessError: The memory settings refuse a value, for example `select_k` out of range.
    """
    current = getattr(config, "memory", None)
    if args.memory == "off":
        changes: dict[str, Any] = {"auto_inject_docs": False}
        if current is not None:
            changes["memory"] = dataclasses.replace(current, enabled=False)
        return dataclasses.replace(config, **changes)
    if current is None:
        return config
    settings: dict[str, Any] = {"deadline_ms": args.memory_deadline_ms}
    if index_copy is not None:
        settings["index_path"] = str(index_copy)
    if args.memory_budget is not None:
        settings["block_tokens"] = args.memory_budget
    if args.memory_select_k is not None:
        settings["select_k"] = args.memory_select_k
    try:
        memory = dataclasses.replace(current, **settings)
    except MistError as exc:
        raise HarnessError(f"the memory settings refuse the run's flags: {exc}") from exc
    return dataclasses.replace(config, memory=memory)


def open_event_store(path: Path) -> Any:
    """The event store over the copy; the caller closes it."""
    from backend.event_store.store import EventStore

    store = EventStore(db_path=str(path))
    store.initialize()
    return store


def profile_path(handler: Any) -> str | None:
    """The profile the handler injects, as the server passes it to the builder."""
    resolve = getattr(handler, "_resolve_user_profile_path", None)
    path = resolve() if resolve is not None else None
    return None if path is None else str(path)


def remove_profile(handler: Any, vault_copy: Path) -> int:
    """Remove every profile the handler would inject, inside the vault copy only.

    The note pool reads the sidecar copy, not these files, so it can still serve the profile
    (`voice-cand-u`). Returns how many files went.

    Raises:
        HarnessError: The handler has no profile resolver, or it resolves a file outside the
            vault copy, which the run must never change.
    """
    resolve = getattr(handler, "_resolve_user_profile_path", None)
    if resolve is None:
        raise HarnessError("--profile off needs the handler's profile resolver")
    root = vault_copy.resolve()
    removed = 0
    while (path := resolve()) is not None:
        if not Path(path).resolve().is_relative_to(root):
            raise HarnessError("the profile lies outside the vault copy; --profile off refused")
        Path(path).unlink()
        removed += 1
    return removed


def build(
    builder: Any,
    config: Any,
    *,
    event_store: Any,
    handler: Any,
    embedding_generator: Any,
    vault_sidecar: Any,
    profile_path: str | None,
    vault_root: str,
) -> Any:
    """Build the read path with every argument the plan pins; the caller attaches and closes it.

    Raises:
        HarnessError: The builder refused a setting, the index or the reranker.
    """
    from backend.knowledge.config import VaultConfig
    from backend.vault.session_paths import session_note_path
    from backend.vault.writer import VaultWriter

    writer = VaultWriter(VaultConfig(root=vault_root, git_auto_init=False))
    try:
        return builder(
            config,
            graph_executor=None,
            embedding_generator=embedding_generator,
            event_store=event_store,
            vault_sidecar=vault_sidecar,
            counter=handler._prompt_counter,
            placement=handler._context_budget_config.delta_placement,
            profile_path=profile_path,
            note_path_for=functools.partial(session_note_path, writer),
            session_origin="eval",
            refresh_periodic=False,
            load_reranker=True,
        )
    except MistError as exc:
        raise HarnessError(
            f"the memory read path was not built: {type(exc).__name__}: {exc}"
        ) from exc


def attach(handler: Any, read_path: Any) -> str:
    """Attach the read path's fetcher at full serving; say whether the handler had the seam."""
    seam = getattr(handler, "attach_memory_read_path", None)
    if seam is None:
        return "built, not attached"
    from backend.memory.serving import serving_resolver

    seam(read_path.fetcher, serving_resolver(lambda: "full"))
    return "attached"
