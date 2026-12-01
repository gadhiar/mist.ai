"""Deterministic function schemas and quoted name lists for capability tools.

llama-server turns a JSON schema into a grammar, and the main pass's tools array and the tests
need the same bytes for the same tool on every run: a tools array that changes between turns
also invalidates the cached prompt prefix. Pydantic's own output carries
titles, `$defs` references and `null` branches for optional fields, none of which the grammar
needs, and its enum order follows the declaration, so an enum built from a set would vary by
process as the chat tool definitions' enums do (`KNOWN_ISSUES.md`, tool-schema enum
set-ordering). This module reduces the schema to a closed keyword set in a fixed key order with
sorted enums, and refuses any constraint the grammar cannot express, so a tool author learns of
it at registration rather than through a validation failure at turn time.
"""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Callable, Iterable, Mapping

from backend.errors import CapabilityRegistrationError

from .contracts import ToolSpec

# Output key order. Every schema object is rebuilt in this order, whatever order its input had.
# `description` is kept because the model reads it; the grammar has no use for it.
_KEY_ORDER = (
    "type",
    "description",
    "const",
    "enum",
    "minimum",
    "maximum",
    "items",
    "maxItems",
    "properties",
    "required",
    "additionalProperties",
    "anyOf",
)
_ALLOWED_KEYS = frozenset(_KEY_ORDER)
# Documentation-only keys: dropping them changes nothing a grammar would enforce.
_DROPPED_KEYS = frozenset({"title", "description", "default", "examples"})
_REF_PREFIX = "#/$defs/"

_NAME_LIMIT = 64
# Control characters (which include tab, CR, LF and NEL) and the Unicode line and paragraph
# separators: any of them could start a new line of the prompt inside a description.
_DROPPED_NAME_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})


def to_function_schema(
    spec: ToolSpec,
    refine: Callable[[str, dict[str, object]], dict[str, object]] | None = None,
) -> dict[str, object]:
    """Build the native function-tool schema the main chat pass offers for one tool.

    An optional field becomes a non-required property of its base type with no `null` branch:
    the grammar then lets the model omit it, and Pydantic fills the default. Every object gets
    `additionalProperties: false`, every enum is sorted, and nested models are inlined. Each
    property's `description` is kept, because the model reads it to fill the argument. A
    model's docstring is developer text and is dropped, both at the root and on a nested model:
    only a field's own description reaches the model.

    Args:
        spec: The tool; its name, description and `args_model` are used.
        refine: Applied to the parameters with the tool name, as `Capability.refine_schema`
            is; its output is normalised again, so a description or enum it adds lands in the
            fixed key order and the result is byte-identical across calls and processes.

    Returns:
        `{"type": "function", "function": {"name", "description", "parameters"}}`, in that
        key order, as a new dict safe for the caller to mutate.

    Raises:
        CapabilityRegistrationError: The model or the refinement uses a keyword outside the
            grammar's set (for example `minLength` or `pattern`), or the root is not an object.
    """
    raw = spec.args_model.model_json_schema()
    parameters = _normalise_root(raw, raw.get("$defs", {}), spec.name)
    if refine is not None:
        parameters = _normalise_root(refine(spec.name, parameters), {}, spec.name)
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": parameters,
        },
    }


def quote_names(names: Iterable[str]) -> str:
    """Render names from outside MIST as a list a description can carry safely.

    A light or endpoint name comes from Home Assistant or a device, not from MIST. Each name
    loses its control characters and line breaks, is cut to 64 characters, and is JSON-encoded
    as one string, so a quote inside it ("Kid's room", or a double quote) stays inside its own
    string and cannot end the list or start a line of the prompt.

    Args:
        names: In the order the caller wants them listed.

    Returns:
        The encoded names joined with ", "; an empty string for no names.
    """
    return ", ".join(json.dumps(_clean_name(name), ensure_ascii=False) for name in names)


def _clean_name(name: str) -> str:
    kept = "".join(
        char for char in name if unicodedata.category(char) not in _DROPPED_NAME_CATEGORIES
    )
    return kept[:_NAME_LIMIT]


# -- Normalisation --------------------------------------------------------------------------


def _normalise_root(node: object, defs: object, tool: str) -> dict[str, object]:
    schema = _normalise(node, defs, tool, "", ())
    if schema.get("type") != "object":
        raise CapabilityRegistrationError(f"{tool}: the arguments schema must be an object")
    # The root's description is the arguments model's docstring; the function has its own.
    schema.pop("description", None)
    return schema


def _normalise(
    node: object,
    defs: object,
    tool: str,
    path: str,
    ref_stack: tuple[str, ...],
) -> dict[str, object]:
    where = path or "/"
    if not isinstance(node, Mapping):
        raise CapabilityRegistrationError(f"{tool}: schema at '{where}' is not an object")

    if "$ref" in node:
        target, name = _resolve_ref(node, defs, tool, where, ref_stack)
        return _normalise(target, defs, tool, path, (*ref_stack, name))

    if "anyOf" in node:
        branches = node["anyOf"]
        if not isinstance(branches, list):
            raise CapabilityRegistrationError(f"{tool}: 'anyOf' at '{where}' is not a list")
        kept = [b for b in branches if not (isinstance(b, Mapping) and b.get("type") == "null")]
        if not kept:
            raise CapabilityRegistrationError(f"{tool}: schema at '{where}' allows only null")
        if len(kept) == 1:
            siblings = {k: v for k, v in node.items() if k != "anyOf"}
            return _normalise({**kept[0], **siblings}, defs, tool, path, ref_stack)

    for key in node:
        if key not in _ALLOWED_KEYS and key not in _DROPPED_KEYS and key != "$defs":
            raise CapabilityRegistrationError(
                f"{tool}: schema keyword '{key}' at '{where}' cannot be expressed in the grammar"
            )

    out: dict[str, object] = {}
    for key in _KEY_ORDER:
        if key not in node:
            continue
        value = node[key]
        if key == "type":
            out["type"] = _normalise_type(value, tool, where)
        elif key == "description":
            if not isinstance(value, str):
                raise CapabilityRegistrationError(
                    f"{tool}: 'description' at '{where}' is not a string"
                )
            out["description"] = value
        elif key == "enum":
            out["enum"] = _sorted_enum(value, tool, where)
        elif key == "items":
            out["items"] = _normalise(value, defs, tool, f"{path}/items", ref_stack)
        elif key == "anyOf":
            out["anyOf"] = [
                _normalise(branch, defs, tool, f"{path}/anyOf", ref_stack)
                for branch in value
                if not (isinstance(branch, Mapping) and branch.get("type") == "null")
            ]
        elif key in ("properties", "required", "additionalProperties"):
            continue  # rebuilt together below
        else:
            out[key] = value

    if out.get("type") == "object" or "properties" in node:
        out.update(_normalise_object(node, defs, tool, path, ref_stack))
        out = {key: out[key] for key in _KEY_ORDER if key in out}

    if not any(key in out for key in ("type", "const", "enum", "anyOf")):
        raise CapabilityRegistrationError(f"{tool}: schema at '{where}' has no type")
    return out


def _resolve_ref(
    node: Mapping[str, object], defs: object, tool: str, where: str, ref_stack: tuple[str, ...]
) -> tuple[dict[str, object], str]:
    ref = node["$ref"]
    if not isinstance(ref, str) or not ref.startswith(_REF_PREFIX):
        raise CapabilityRegistrationError(f"{tool}: unsupported reference {ref!r} at '{where}'")
    name = ref.removeprefix(_REF_PREFIX)
    if name in ref_stack:
        raise CapabilityRegistrationError(f"{tool}: recursive model '{name}' at '{where}'")
    target = defs.get(name) if isinstance(defs, Mapping) else None
    if not isinstance(target, Mapping):
        raise CapabilityRegistrationError(f"{tool}: unresolved reference {ref!r} at '{where}'")
    siblings = {k: v for k, v in node.items() if k != "$ref"}
    # A referenced model's or enum's description is its docstring, developer text; only the
    # referencing field's own description, among the siblings, is meant for the model.
    body = {k: v for k, v in target.items() if k != "description"}
    return {**body, **siblings}, name


def _normalise_object(
    node: Mapping[str, object],
    defs: object,
    tool: str,
    path: str,
    ref_stack: tuple[str, ...],
) -> dict[str, object]:
    where = path or "/"
    properties = node.get("properties", {})
    if not isinstance(properties, Mapping):
        raise CapabilityRegistrationError(f"{tool}: 'properties' at '{where}' is not an object")
    required_raw = node.get("required", [])
    if not isinstance(required_raw, list) or not all(isinstance(r, str) for r in required_raw):
        raise CapabilityRegistrationError(f"{tool}: 'required' at '{where}' is not a name list")
    unknown = sorted(set(required_raw) - set(properties))
    if unknown:
        raise CapabilityRegistrationError(
            f"{tool}: required names {unknown} at '{where}' are not properties"
        )
    extra = node.get("additionalProperties", False)
    if not isinstance(extra, bool):
        raise CapabilityRegistrationError(
            f"{tool}: open-ended 'additionalProperties' at '{where}' cannot be expressed"
        )

    normalised = {
        name: _normalise(prop, defs, tool, f"{path}/{name}", ref_stack)
        for name, prop in properties.items()
    }
    required_set = set(required_raw)
    return {
        "type": "object",
        "properties": normalised,
        "required": [name for name in properties if name in required_set],
        "additionalProperties": False,
    }


def _normalise_type(value: object, tool: str, where: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        kept = [t for t in value if t != "null"]
        if len(kept) == 1 and isinstance(kept[0], str):
            return kept[0]
    raise CapabilityRegistrationError(f"{tool}: type {value!r} at '{where}' is not one type")


def _sorted_enum(value: object, tool: str, where: str) -> list[object]:
    if not isinstance(value, list):
        raise CapabilityRegistrationError(f"{tool}: 'enum' at '{where}' is not a list")
    members = [member for member in value if member is not None]
    for member in members:
        if not isinstance(member, str | int | float):
            raise CapabilityRegistrationError(f"{tool}: enum member {member!r} at '{where}'")
    # Sorting by type name first keeps mixed-type enums comparable and still deterministic.
    return sorted(set(members), key=lambda member: (type(member).__name__, member))
