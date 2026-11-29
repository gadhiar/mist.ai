"""The naturalness eval: an authored conversation set, a runner over the real handler, judging.

`runner.py` plays `conversations.json` (and a recall file) through
`ConversationHandler.stream_turn` and writes `turns.jsonl`, `summary.json` and `meta.json`.
`worksheet.py`, `pairs.py`, `owner_sheet.py` and `recall.py sheet` turn run directories into
blinded judge sheets and key files; `score.py`, `score_pairs.py` and `recall.py score` read the
judges' lines back against the keys. The judging modules use the standard library only, so they
run on the host as well as in the backend image.

Exit codes of every command: 0 ok; 1 judgements missing for some key items (the scorers); 2 bad
input, refused with a one-line message on stderr.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

EVAL_PATH = Path(__file__).resolve().parent / "conversations.json"
"""The authored eval set every command reads by default."""


class HarnessError(RuntimeError):
    """A precondition failed or an input is malformed; the message says which (exit 2)."""


def load_eval(path: Path = EVAL_PATH) -> dict[str, Any]:
    """Read the eval set."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_conversations(data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The eval set's conversations per channel; typed variants join the text channel.

    A conversation with `typed_variant` runs again on the text channel under the id `<id>t`.
    """
    by_channel: dict[str, list[dict[str, Any]]] = {"voice": [], "text": []}
    for conv in data["conversations"]:
        by_channel[conv["channel"]].append(conv)
        if conv.get("typed_variant"):
            by_channel["text"].append({**conv, "id": f"{conv['id']}t", "channel": "text"})
    return by_channel


def run_cli(handler: Callable[[Any], int], args: Any) -> int:
    """Run one command, turning a refused input into exit 2 with a one-line message."""
    try:
        return handler(args)
    except (HarnessError, OSError, ValueError, KeyError) as exc:
        # `json.JSONDecodeError` is a ValueError; a record missing a key is a KeyError.
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
