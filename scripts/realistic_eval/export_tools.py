"""Export MIST's tool schemas, as MIST renders them, for the authors and the gold code.

The diagnostic authors (T14-T16) read their intent vocabulary from this file and `gold.py`
checks every gold call against it, so it must be what MIST itself sends, not a hand copy:

- `main_pass`: the function tools the conversation handler sends in pass 1
  (`KNOWLEDGE_TOOL_SCHEMAS`, which `ConversationHandler._tool_schemas` holds);
- `profiles`: per capability profile (`daily`, and `music` for F4's act variants), every
  capability tool's spec in the shape a capture's `tool_surface.capabilities` holds:
  capability, name, description, risk, default policy, `to_args_schema` and the refined
  schema. The daily capabilities come from `fixture_world.open_world` over a shell case, the
  host the renderer captures with; music, which the fixture world cannot run, is MIST's
  `MusicCapability` with no Spotify client, whose specs need none;
- `intents` and `gold_rules`: the vocabulary `gold.py` accepts, built from those schemas.

A lights tool's refined schema carries the target enum of the home it was built over, so pass
`--home` (the `home import` output) for the real catalog; without it the home is empty and the
refined schema equals the plain one.

Usage:
    python -m scripts.realistic_eval.export_tools --out <tools.json> [--home <home-state.json>]

Exit codes: 0 written; 2 bad argument or a home that is not the `HOME` shape.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from backend.capabilities.music.capability import MusicCapability
from backend.capabilities.power import FixedTiers
from backend.chat.conversation_handler import KNOWLEDGE_TOOL_SCHEMAS

from .fixture_world import open_world, tool_surface_of
from .gold import TOOLS_EXPORT, gold_rules, intents_vocabulary
from .schema import CAPABILITY_PROFILES, HOME, RecordFileError, read_json, sha256_hex, write_json

SHELL_NOW = "2026-01-01T12:00:00"
SHELL_ZONE = "UTC"
EMPTY_HOME: dict = {"areas": [], "entities": []}


def _plain(value: object) -> object:
    return json.loads(json.dumps(value))


def _shell_case(home: Mapping) -> dict:
    """The least case `open_world` builds the daily capabilities from."""
    area = home["areas"][0] if home["areas"] else "home"
    return {
        "case_id": "export-tools",
        "state": {
            "clock": {"now": SHELL_NOW, "zone": SHELL_ZONE},
            "device": {"id": "export-desktop", "area": area, "kind": "desktop"},
            "capabilities": {"profile": "daily", "enabled": list(CAPABILITY_PROFILES["daily"])},
            "home": _plain(home),
            "alarms": [],
            "timers": [],
            "memories": {"facts": [], "session_notes": []},
            "history": [],
            "context_profile": "clean",
        },
    }


async def build_export_async(home: Mapping | None) -> dict:
    """The `mist-tools/1` document for `home` (None: an empty home)."""
    home = home if home is not None else EMPTY_HOME
    with tempfile.TemporaryDirectory(prefix="export-tools-") as scratch:
        world = await open_world(
            _shell_case(home),
            capability_env={},
            db_path=str(Path(scratch) / "capabilities.db"),
            tiers=FixedTiers({}),
            session_id="export-tools",
        )
        try:
            daily = _plain(tool_surface_of(world.capabilities))
            # Spotify is reached only when a tool runs; the specs need no client.
            music = MusicCapability(None, device_name=None, clock=world.clock)  # type: ignore[arg-type]
            music_rows = _plain(tool_surface_of([music]))
        finally:
            await world.close()
    profiles = {"daily": daily, "music": [*daily, *music_rows]}  # type: ignore[list-item]
    return {
        "schema": TOOLS_EXPORT,
        "home_sha256": sha256_hex(_plain(home)) if home is not EMPTY_HOME else None,
        "main_pass": _plain(KNOWLEDGE_TOOL_SCHEMAS),
        "profiles": profiles,
        "intents": intents_vocabulary(profiles),  # type: ignore[arg-type]
        "gold_rules": gold_rules(),
    }


def build_export(home: Mapping | None) -> dict:
    """`build_export_async` for synchronous callers (the CLI and the tests' fixtures)."""
    return asyncio.run(build_export_async(home))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.export_tools",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("--out", required=True, help="where to write the tool export JSON")
    parser.add_argument("--home", help="the home inventory `home import` wrote")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Exit 0 when written, 2 on a bad argument or home."""
    args = _parser().parse_args(argv)
    home: object = None
    if args.home:
        try:
            home = read_json(args.home)
        except RecordFileError as exc:
            print(f"export_tools: {exc}", file=sys.stderr)
            return 2
        errors: list[str] = []
        HOME(home, "", errors)
        if errors:
            for error in errors:
                print(f"export_tools: {args.home}: {error}", file=sys.stderr)
            return 2
    export = build_export(home)  # type: ignore[arg-type]
    write_json(args.out, export)
    for profile, rows in export["profiles"].items():
        print(f"export_tools: {profile} {len(rows)} tools")
    print(
        f"export_tools: main pass {len(export['main_pass'])} tools, "
        f"{len(export['intents'])} intents"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
