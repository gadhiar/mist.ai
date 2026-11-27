"""The guard that keeps every diagnostic record out of training data.

The diagnostic set is Claude-authored and is never trained on (R5, R12). Every group and case
carries `set: diagnostic` and `trainable: false`; any builder of training data (v2's train
builder among them) passes each record through `refuse_diagnostic` or `refuse_all`, which raise
on a record that carries either marker, at any depth, so a training example that wraps a case
is refused too. The error names the record's id and never its text.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .schema import SET_DIAGNOSTIC, safe_id


class DiagnosticRecordError(ValueError):
    """A diagnostic record reached a path that would make it training data."""


def _marked(record: Mapping[str, object]) -> bool:
    set_name = record.get("set")
    if isinstance(set_name, str) and set_name.strip().casefold() == SET_DIAGNOSTIC:
        return True
    return "trainable" in record and record["trainable"] is not True


def _find_marked(value: object) -> Mapping[str, object] | None:
    """The first record at any depth that carries a diagnostic marker, else None."""
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, Mapping):
            if _marked(current):
                return current
            stack.extend(reversed(list(current.values())))
        elif isinstance(current, list | tuple):
            stack.extend(reversed(current))
    return None


def is_diagnostic(record: object) -> bool:
    """Whether `record`, or any record nested in it, is marked diagnostic or not trainable."""
    return _find_marked(record) is not None


def refuse_diagnostic(record: object) -> None:
    """Raise when `record` carries `set: diagnostic` or a `trainable` other than true.

    Raises:
        DiagnosticRecordError: naming the marked record's id, or the outer record's id when
            the marked one has none.
    """
    marked = _find_marked(record)
    if marked is None:
        return
    rid = safe_id(marked) or safe_id(record) or "<no id>"
    raise DiagnosticRecordError(
        f"refused: record {rid} belongs to the diagnostic set and is never training data"
    )


def refuse_all(records: Iterable[object]) -> None:
    """`refuse_diagnostic` over every record, stopping at the first refusal."""
    for record in records:
        refuse_diagnostic(record)
