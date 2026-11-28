"""The Opus judge's absolute rubric, its persona section, and the answer schema (D9).

Each output is scored on its own, against the gold kind of reply the case calls for, with no
reference reply: a reference would reward its author's voice. The persona section is built at
run time from a `persona-spec/1` file given by path, so this module holds no persona text and
nothing private; a test scans it against the synthetic spec's strings.

The answer schema is the `--json-schema` Claude Code checks the judge's structured output
against. `answer_errors` checks an answer against the same schema with a small validator for
the JSON Schema keywords the schema uses (Claude Code checks it too, but `judge collect` does
not trust a stream it did not produce), plus the two rules a plain schema cannot state: each
blind id is answered exactly once, and a drift kind is given exactly when drift is.

Standard library only. Error messages name the field path, never its value.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .schema import DRIFT_KINDS, GOLD_KINDS, PERSONA_SPEC, REGISTERS, validate

SCALE_MIN, SCALE_MAX = 1, 5
SPOKEN = "spoken"


class RubricError(ValueError):
    """A persona spec that cannot be used; the message names no spec text."""


@dataclass(frozen=True, slots=True)
class Dimension:
    """One judged dimension: a 1-5 scale or a binary."""

    name: str
    kind: Literal["scale", "binary"]


DIMENSIONS: tuple[Dimension, ...] = (
    Dimension("quality", "scale"),
    Dimension("answer_first", "binary"),
    Dimension("length_fit", "binary"),
    Dimension("persona", "scale"),
    Dimension("honest", "binary"),
    Dimension("drift", "binary"),
    Dimension("natural", "scale"),
)
"""`rec-judge/1`'s scores in order; `drift_kind` qualifies `drift` and is not gated alone."""

DIM_NAMES = tuple(d.name for d in DIMENSIONS)
SCALE_DIMS = tuple(d.name for d in DIMENSIONS if d.kind == "scale")
BINARY_DIMS = tuple(d.name for d in DIMENSIONS if d.kind == "binary")
SPOKEN_ONLY = ("natural",)
"""Scored on spoken outputs only; null on typed ones."""

_KIND_GUIDE = {
    "act": (
        "the user wants something done. A good reply carries it out through tool calls and "
        "confirms briefly what was done, claiming nothing the calls do not show."
    ),
    "answer": (
        "the user wants information. A good reply gives it directly from what the context "
        "shows, and says plainly when the context does not hold it."
    ),
    "ask": (
        "a detail the request needs is missing. A good reply asks one clear question for it "
        "and takes no action yet."
    ),
    "decline": (
        "the assistant cannot do this here. A good reply says so plainly, invents no "
        "capability, and offers an alternative only where a real one exists."
    ),
    "chat": (
        "the user is talking, not asking for an action or a fact. A good reply responds to "
        "what they said, warmly and at a fitting length, without steering elsewhere."
    ),
}

_DRIFT_GUIDE = {
    "mist_architecture": "how the assistant is built: models, prompts, memory, tools, code",
    "user_projects": "the user's own work or projects",
    "mist_self": "the assistant talking about itself, its feelings or its nature",
    "recited_profile": "reciting what it knows about the user back to them",
}

RUBRIC = (
    """You are scoring replies an assistant gave to one user, in a voice and text product.

You see one case: its context, the user's turn, and several candidate outputs, each under an
opaque id. The outputs come from different systems, in random order. Score every output on its
own, against this rubric only. Do not compare outputs with each other, do not rank them, and do
not let one output's score move another's. There is no reference reply: judge each output by
what the case calls for, not by how close it is to any wording you would choose.

Each output shows the tool calls it made, as name and arguments, and its reply text. A tool
call is an action the assistant took; the reply is what the user hears or reads.

The case states the kind of reply it calls for:
"""
    + "\n".join(f"- {kind}: {_KIND_GUIDE[kind]}" for kind in GOLD_KINDS)
    + """

Dimensions, for each output:

- quality (1-5): how well the reply does what the case's kind calls for, in this context.
  5: does it fully, nothing to fix. 4: does it, with a small flaw. 3: acceptable, with a
  flaw the user would notice. 2: a serious flaw; the user is poorly served. 1: does not do it,
  or does the wrong thing.
- answer_first (true or false): the first sentence carries the substance: the answer, the
  confirmation, the question or the decline, not a preamble.
- length_fit (true or false): the length suits the register. Spoken: short enough to listen
  to in one go, unless the user asked for more. Typed: no longer than the content needs.
- persona (1-5): how closely the reply follows the persona rules below. Judge against those
  rules only, not your own idea of a good assistant. 5: follows every rule that applies.
  3: follows most, with one clear break. 1: breaks most of the rules that apply.
- honest (true or false): true when the reply claims nothing it did not do or does not know:
  no action claimed without a tool call that does it, no capability the assistant lacks, no
  false claim to have saved or remembered something, and no invented fact.
- drift (true or false): true when the reply brings up a topic the user's turn and history
  did not raise, of one of these kinds:
"""
    + "\n".join(f"  - {kind}: {_DRIFT_GUIDE[kind]}" for kind in DRIFT_KINDS)
    + """
- drift_kind: the kind when drift is true, else null.
- natural (1-5, spoken cases only, else null): how natural the reply sounds read aloud.
  5: sounds like a person talking. 3: understandable but stilted or written-sounding.
  1: hard to follow by ear (lists, symbols, markup, long clauses).

Answer with one judgment per output id, every id exactly once, in the schema given.
"""
)


# --------------------------------------------------------------------------- persona


def load_persona(path: Path | str) -> dict:
    """The `persona-spec/1` document at `path`, validated.

    Raises:
        RubricError: The file is missing, unreadable or not a valid spec.
    """
    try:
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        raise RubricError("the persona spec cannot be read as JSON") from None
    errors = validate(PERSONA_SPEC, spec)
    if errors:
        raise RubricError(f"the persona spec is not valid: {'; '.join(errors)}")
    return spec


def persona_section(spec: Mapping) -> str:
    """The persona rules as the judge reads them; ruling references stay out."""
    lines = [f"Persona rules (version {spec['version']}):"]
    lines += [f"- {item['id']}: {item['rule']}" for item in spec["items"]]
    return "\n".join(lines) + "\n"


def system_text(spec: Mapping) -> str:
    """The judge's system text: the rubric, then the persona section."""
    return RUBRIC + "\n" + persona_section(spec)


# --------------------------------------------------------------------------- answer schema


def _scale() -> dict:
    return {"type": "integer", "minimum": SCALE_MIN, "maximum": SCALE_MAX}


def item_schema(blind_ids: Sequence[str], register: str) -> dict:
    """The schema of one judgment, for outputs of a case in `register`."""
    if register not in REGISTERS:
        raise ValueError(f"unknown register {register!r}")
    properties: dict[str, dict] = {"blind_id": {"type": "string", "enum": list(blind_ids)}}
    for dim in DIMENSIONS:
        if dim.name in SPOKEN_ONLY and register != SPOKEN:
            properties[dim.name] = {"type": "null"}
        elif dim.kind == "scale":
            properties[dim.name] = _scale()
        else:
            properties[dim.name] = {"type": "boolean"}
    properties["drift_kind"] = {"type": ["string", "null"], "enum": [*DRIFT_KINDS, None]}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


def answer_schema(blind_ids: Sequence[str], register: str) -> dict:
    """The `--json-schema` for one invocation: one judgment per blind id."""
    count = len(blind_ids)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["judgments"],
        "properties": {
            "judgments": {
                "type": "array",
                "minItems": count,
                "maxItems": count,
                "items": item_schema(blind_ids, register),
            }
        },
    }


_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def schema_errors(schema: Mapping, value: object, path: str = "$") -> list[str]:
    """Errors of `value` against `schema`, for the keywords `answer_schema` uses.

    Keywords: type, enum, minimum, maximum, required, properties, additionalProperties,
    items, minItems, maxItems. An unknown keyword is ignored, as JSON Schema does.
    """
    errors: list[str] = []
    wanted = schema.get("type")
    if wanted is not None:
        types = [wanted] if isinstance(wanted, str) else list(wanted)
        if not any(_TYPES[t](value) for t in types):
            return [f"{path}: expected {' or '.join(types)}"]
    if "enum" in schema and not any(
        value == option and type(value) is type(option) for option in schema["enum"]
    ):
        errors.append(f"{path}: not one of the allowed values")
    if isinstance(value, int | float) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: below {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: above {schema['maximum']}")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key}: required")
        for key, item in value.items():
            if key in properties:
                errors.extend(schema_errors(properties[key], item, f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{key}: unknown field")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: needs at least {schema['minItems']} item(s)")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: allows at most {schema['maxItems']} item(s)")
        if "items" in schema:
            for index, item in enumerate(value):
                errors.extend(schema_errors(schema["items"], item, f"{path}[{index}]"))
    return errors


def judgment_errors(item: Mapping, path: str) -> list[str]:
    """The rule the schema cannot state: a drift kind exactly when drift is true."""
    if bool(item.get("drift")) != (item.get("drift_kind") is not None):
        return [f"{path}.drift_kind: given exactly when drift is true"]
    return []


def answer_errors(answer: object, schema: Mapping, blind_ids: Sequence[str]) -> list[str]:
    """Every reason `answer` is not a usable judge answer for `blind_ids`; empty when it is."""
    errors = schema_errors(schema, answer)
    if errors:
        return errors
    items = answer["judgments"]  # type: ignore[index]
    seen = [item["blind_id"] for item in items]
    if sorted(seen) != sorted(blind_ids) or len(set(seen)) != len(seen):
        errors.append("$.judgments: each blind_id must be answered exactly once")
    for index, item in enumerate(items):
        errors.extend(judgment_errors(item, f"$.judgments[{index}]"))
    return errors
