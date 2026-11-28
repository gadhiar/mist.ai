"""Tool names as Claude Code exposes MIST's tools, and back.

Claude Code names an MCP tool `mcp__<server>__<name>` with every character outside
`A-Za-z0-9_-` replaced by `_` (D8 row 6), so `frontend.switch_form` reaches the model as
`mcp__mist__frontend_switch_form`. Two MIST names that sanitise to one exposed name could not
be told apart when the run is parsed, so a run's name table refuses that collision, and every
parsed call maps back through its own run's table rather than by guessing.

Claude Code also requires every schema property name to match `[A-Za-z0-9_.-]{1,64}`; a
schema that breaks it would be rejected or renamed before the model saw it, so the run is
refused instead.

Standard library only.

Public API:
    `SERVER_NAME`, `PREFIX`: the stub's server name in `mcp.json` and the exposed prefix.
    `NameTableError`: a collision or a property name Claude Code would not accept.
    `exposed_name(name)`: the name Claude Code shows the model.
    `name_table(names)`: {exposed name: MIST name} for one run's tools.
    `original_name(exposed, table)`: MIST's name for an exposed name, else the name unchanged.
    `bad_property_names(schema)`: the property names in a JSON schema that break the pattern.
    `check_property_names(tool_name, schema)`: raise on the first tool with a bad name.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

SERVER_NAME = "mist"
PREFIX = f"mcp__{SERVER_NAME}__"
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")
PROPERTY_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_SCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions")
_SCHEMA_ONES = ("items", "additionalProperties", "not", "if", "then", "else", "contains")


class NameTableError(ValueError):
    """A run's tools cannot be exposed to Claude Code unambiguously and unchanged."""


def exposed_name(name: str) -> str:
    """The name Claude Code gives MIST's tool `name` (D8 row 6)."""
    return PREFIX + _UNSAFE.sub("_", name)


def name_table(names: Iterable[str]) -> dict[str, str]:
    """{exposed name: MIST name} for one run's tools.

    Raises:
        NameTableError: Two names expose as one, or a name repeats.
    """
    table: dict[str, str] = {}
    for name in names:
        exposed = exposed_name(name)
        if exposed in table:
            raise NameTableError(f"tools {table[exposed]!r} and {name!r} both expose as {exposed}")
        table[exposed] = name
    return table


def original_name(exposed: str, table: Mapping[str, str]) -> str:
    """MIST's name for `exposed`; a name the table does not hold comes back unchanged."""
    return table.get(exposed, exposed)


def bad_property_names(schema: object) -> list[str]:
    """Every property name in `schema`, at any depth, that breaks `PROPERTY_NAME`."""
    bad: list[str] = []
    _walk(schema, bad)
    return bad


def _walk(schema: object, bad: list[str]) -> None:
    if isinstance(schema, list):
        for item in schema:
            _walk(item, bad)
        return
    if not isinstance(schema, Mapping):
        return
    properties = schema.get("properties")
    if isinstance(properties, Mapping):
        bad.extend(
            str(key)
            for key in properties
            if not (isinstance(key, str) and PROPERTY_NAME.fullmatch(key))
        )
    for key in _SCHEMA_MAPS:
        inner = schema.get(key)
        if isinstance(inner, Mapping):
            for value in inner.values():
                _walk(value, bad)
    for key in (*_SCHEMA_LISTS, *_SCHEMA_ONES):
        if key in schema:
            _walk(schema[key], bad)


def check_property_names(tool_name: str, schema: object) -> None:
    """Raise when `schema` holds a property name Claude Code would not accept.

    Raises:
        NameTableError: The message names the tool and the count, never schema text.
    """
    bad = bad_property_names(schema)
    if bad:
        raise NameTableError(f"tool {tool_name!r}: {len(bad)} property names break the pattern")
