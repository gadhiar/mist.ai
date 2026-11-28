"""A turn's capability actions, as the extraction request carries them (contract 1.4.0).

`turn_actions` reads a stored turn row's `tool_calls` and returns what MIST did
on the user's request, in call order: one `TurnAction` per action of each
`kind == "capability"` entry. The dispatcher attaches the result to every
request it builds, and a re-extraction epoch rebuilds it from the same stored
row, so a turn's actions are the same input under every epoch.

Left out:
- Knowledge tool calls. Their results are retrieved graph and vault text, and
  feeding them back to extraction would let the graph learn from itself.
- An entry still running when the turn was committed (`effect_unknown`): what
  it did is not known.
- The arguments of an `invalid_args` action. On that status the host records
  the model's raw arguments when they never validated, which are the model's
  words, not the user's or the tool's; after validation the tool's phrase adds
  nothing the utterance lacks.

The function is pure (no I/O, no clock), so the backlog and the command-turn
harness can call it on any row and get the same list.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from backend.extraction_contract.models import TurnAction

MAX_TURN_ACTIONS = 8
"""The most actions one request carries; the rest of a long turn is dropped."""

MAX_TURN_ACTION_ARGUMENT_CHARS = 300
"""The longest `arguments` a request carries, cut on a word boundary."""

_INVALID_ARGS = "invalid_args"


def turn_actions(tool_calls: Sequence[object] | None) -> list[TurnAction]:
    """The capability actions of a turn row's `tool_calls`, at most `MAX_TURN_ACTIONS`.

    A malformed entry or action (not a mapping, or a capability action without
    a string `tool` and `status`) is skipped rather than raised: the row is
    stored data, and one bad record must not stall the backlog on its turn.

    Args:
        tool_calls: The row's parsed `tool_calls` JSON; None for a row that
            recorded none.

    Returns:
        The actions in call order; empty when the row holds none.
    """
    actions: list[TurnAction] = []
    for entry in tool_calls or ():
        if not _is_capability_entry(entry):
            continue
        records = entry.get("actions")
        if not isinstance(records, list):
            continue
        for record in records:
            action = _turn_action(record)
            if action is None:
                continue
            actions.append(action)
            if len(actions) == MAX_TURN_ACTIONS:
                return actions
    return actions


def _is_capability_entry(entry: object) -> bool:
    return (
        isinstance(entry, Mapping)
        and entry.get("kind") == "capability"
        and not entry.get("effect_unknown")
    )


def _turn_action(record: object) -> TurnAction | None:
    if not isinstance(record, Mapping):
        return None
    tool = record.get("tool")
    status = record.get("status")
    if not isinstance(tool, str) or not isinstance(status, str):
        return None
    args = record.get("args")
    if status == _INVALID_ARGS or not isinstance(args, str):
        arguments = ""
    else:
        arguments = _cut(args)
    return TurnAction(tool=tool, arguments=arguments, status=status)


def _cut(text: str) -> str:
    """`text`, cut to `MAX_TURN_ACTION_ARGUMENT_CHARS` at the last word boundary within it.

    A text with no space in the first `MAX_TURN_ACTION_ARGUMENT_CHARS + 1`
    characters is cut at the limit itself.
    """
    if len(text) <= MAX_TURN_ACTION_ARGUMENT_CHARS:
        return text
    head = text[: MAX_TURN_ACTION_ARGUMENT_CHARS + 1]
    boundary = max(head.rfind(" "), head.rfind("\n"), head.rfind("\t"))
    if boundary <= 0:
        return text[:MAX_TURN_ACTION_ARGUMENT_CHARS]
    return head[:boundary].rstrip()
