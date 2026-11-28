"""Gold calls computed by code from a group's intent and slots, the case state and the tool export.

Authors write a group's gold as a kind, an intent (a MIST tool name) and slots; they never
write a call (D2). This module turns those into the calls a case's gold carries, against the
case's own state (the group's state with the rendering's `state_override` merged in) and the
argument schemas `export_tools` wrote, so a gold call is one MIST's executor would accept:

- A slot that is a tool argument passes through. A few slots are resolved from the state
  instead: a light `target` (an area, a light's name or entity id, a list of those, `all`,
  or the device's area) becomes the catalog spelling MIST's lights capability resolves; an
  `alarm` or `timer` (a state id) becomes the label or time MIST's cancel takes; `duration_s`
  becomes hours, minutes and seconds; an alarm `time` must be an unambiguous `HH:MM`.
- Every computed call is checked against the exported arguments schema and against
  `contract.executor_error`, which mirrors the rules the grammar cannot express, and a light
  setting against the targeted lights' colour modes. A slot that fails is refused with
  `GoldError`, which names the group id and the slot, never the slot's value.
- An answer gold with required facts and no intent is a memory answer (D3, design review
  finding 14): its calls are `query_vault` and `query_knowledge_graph`, under `call_match`
  `optional`, because auto-inject may already have supplied the fact. The query is the
  `query` slot, or the rendering's turn.
- A decline whose reason is `unknown_fact` carries the same optional memory calls: a memory
  read before "I don't know" is not an action, so D6's no-call rule for declines (no action
  call) does not forbid it, and a model that searches first is not marked wrong.
- Ask, chat and every other decline make no call, and neither does any other answer without
  an intent.

The module is standard library only, like `contract.py`, so `expand` and its tests need no
backend import; `export_tools` imports `intents_vocabulary` and `gold_rules` from here so the
authors read the same vocabulary this code accepts.

Public API:
    `GoldError`, `ToolsExportError`: a refused gold slot; a bad tool export.
    `ToolCatalog.from_export(data)`: the exported schemas.
    `INTENTS`: the act and answer intents the code supports.
    `case_gold(group, state, turn, tools)`: a case's `gold`, calls included.
    `intents_vocabulary(profiles)`, `gold_rules()`: the export's `intents` and `gold_rules`.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import contract
from .schema import CAPABILITY_PROFILES, WEEKDAYS

TOOLS_EXPORT = "mist-tools/1"
"""The `schema` value of the document `export_tools` writes."""

MEMORY_TOOLS = ("query_vault", "query_knowledge_graph")
NO_CALL_KINDS = ("ask", "chat", "decline")
UNKNOWN_FACT = "unknown_fact"
DAY_WORDS = ("today", "tomorrow")
MAX_DURATION_S = contract.MAX_DURATION_S

_HHMM = re.compile(r"(?:[01]\d|2[0-3]):[0-5]\d")
_HERE = "here"
_ALL = "all"
_LIGHT_WORDS = re.compile(r"\s+(?:lights?|lamps?|bulbs?)$")
_COLOUR_MODES = frozenset({"hs", "xy", "rgb", "rgbw", "rgbww"})
_NO_BRIGHTNESS_MODES = frozenset({"onoff", "unknown"})


class GoldError(ValueError):
    """A gold the code cannot compute; names the group id and the field, never its value."""

    def __init__(self, group_id: object, field: str, problem: str) -> None:
        self.group_id = str(group_id)
        self.field = field
        self.problem = problem
        super().__init__(f"{self.group_id}: {field}: {problem}")


class ToolsExportError(ValueError):
    """A tool export that is not a `mist-tools/1` document; names the field path."""

    def __init__(self, path: str, problem: str) -> None:
        super().__init__(f"{path or '<tools>'}: {problem}")


# --------------------------------------------------------------------------- the tool export


@dataclass(frozen=True, slots=True)
class ToolCatalog:
    """The exported schemas: main-pass parameters by tool, capability rows by profile."""

    main_pass: Mapping[str, Mapping]
    profiles: Mapping[str, Mapping[str, Mapping]]

    @classmethod
    def from_export(cls, data: object) -> ToolCatalog:
        """Read the document `export_tools` writes.

        Raises:
            ToolsExportError: the document is not `mist-tools/1` or lacks a schema.
        """
        if not isinstance(data, Mapping) or data.get("schema") != TOOLS_EXPORT:
            raise ToolsExportError("schema", f"must be {TOOLS_EXPORT}")
        main_pass: dict[str, Mapping] = {}
        tools = data.get("main_pass")
        if not isinstance(tools, list):
            raise ToolsExportError("main_pass", "expected a list")
        for index, tool in enumerate(tools):
            function = tool.get("function") if isinstance(tool, Mapping) else None
            name = function.get("name") if isinstance(function, Mapping) else None
            params = function.get("parameters") if isinstance(function, Mapping) else None
            if not isinstance(name, str) or not isinstance(params, Mapping):
                raise ToolsExportError(f"main_pass[{index}]", "expected a function tool")
            main_pass[name] = params
        profiles: dict[str, dict[str, Mapping]] = {}
        raw_profiles = data.get("profiles")
        if not isinstance(raw_profiles, Mapping):
            raise ToolsExportError("profiles", "expected an object")
        for profile in CAPABILITY_PROFILES:
            rows = raw_profiles.get(profile)
            if not isinstance(rows, list):
                raise ToolsExportError(f"profiles.{profile}", "expected a list")
            by_name: dict[str, Mapping] = {}
            for index, row in enumerate(rows):
                where = f"profiles.{profile}[{index}]"
                if not (
                    isinstance(row, Mapping)
                    and isinstance(row.get("name"), str)
                    and isinstance(row.get("capability"), str)
                    and isinstance(row.get("args_schema"), Mapping)
                ):
                    raise ToolsExportError(where, "expected name, capability and args_schema")
                by_name[row["name"]] = row
            profiles[profile] = by_name
        return cls(main_pass=main_pass, profiles=profiles)

    def capability_tools(self, profile: str) -> Mapping[str, Mapping]:
        """The capability tool rows of a profile, by tool name; empty for an unknown one."""
        return self.profiles.get(profile, {})


# --------------------------------------------------------------------------- intents


@dataclass(frozen=True, slots=True)
class IntentRule:
    """How one intent's slots become arguments.

    Attributes:
        capability: The capability whose tool the intent names.
        specials: Slots this module resolves rather than passing through.
        hidden: Arguments an author may not set, because their values exist only inside a
            running MIST (alarm and timer ids).
    """

    capability: str
    specials: tuple[str, ...] = ()
    hidden: tuple[str, ...] = ()

    def passthrough(self, properties: Mapping[str, object]) -> list[str]:
        """The argument names a slot of the same name fills unchanged."""
        return [p for p in properties if p not in self.specials and p not in self.hidden]


INTENTS: dict[str, IntentRule] = {
    "lights.power": IntentRule("lights", ("target",)),
    "lights.adjust": IntentRule("lights", ("target",)),
    "lights.status": IntentRule("lights", ("target",)),
    "alarms.set": IntentRule("alarms", ("time", "day")),
    "alarms.list": IntentRule("alarms"),
    "alarms.cancel": IntentRule("alarms", ("alarm", "time"), hidden=("alarm_id",)),
    "alarms.ringing": IntentRule("alarms"),
    "timers.start": IntentRule("timers", ("duration_s",)),
    "timers.list": IntentRule("timers"),
    "timers.cancel": IntentRule("timers", ("timer",), hidden=("timer_id",)),
    "timers.stop": IntentRule("timers"),
    "clock.now": IntentRule("clock"),
    "music.play": IntentRule("music"),
    "music.control": IntentRule("music"),
    "music.volume": IntentRule("music"),
    "music.now_playing": IntentRule("music"),
}

_TIME_SLOT = {
    "type": "string",
    "pattern": "HH:MM",
    "description": "a 24-hour wall time with a leading zero, such as 06:45",
}
SPECIAL_SLOTS: dict[str, dict[str, object]] = {
    "target": {
        "type": "light_target",
        "description": (
            "an area (its id or name) holding a light, a light's name or entity id, a list of"
            " those (one call each), or 'all' (one call per area with lights and per light with"
            " no area). Omitted or 'here': the device's area for power and adjust (a room"
            " endpoint only), every light for status."
        ),
    },
    "time": _TIME_SLOT,
    "day": {
        "type": "string",
        "values": [*WEEKDAYS, *DAY_WORDS],
        "description": "or an ISO date; with today or a date, the time must still be ahead",
    },
    "alarm": {
        "type": "alarm_ref",
        "description": "the alarm_id of an alarm in the case state; gives its label, else its time",
    },
    "timer": {
        "type": "timer_ref",
        "description": "the timer_id of a labelled timer in the case state; gives its label",
    },
    "duration_s": {
        "type": "integer",
        "minimum": 1,
        "maximum": MAX_DURATION_S,
        "description": "split into hours, minutes and seconds; not with those slots",
    },
}


def _slot_from_schema(prop: Mapping, required: bool | None) -> dict[str, object]:
    out: dict[str, object] = {"type": prop.get("type", "any")}
    if required is not None:
        out["required"] = required
    if "const" in prop:
        out["values"] = [prop["const"]]
    if "enum" in prop:
        out["values"] = list(prop["enum"])
    for key in ("minimum", "maximum"):
        if key in prop:
            out[key] = prop[key]
    if "maxItems" in prop:
        out["max_items"] = prop["maxItems"]
    if isinstance(prop.get("items"), Mapping):
        out["items"] = _slot_from_schema(prop["items"], None)
    return out


def intents_vocabulary(profiles: Mapping[str, Sequence[Mapping]]) -> dict[str, dict]:
    """Every supported intent with its capability, profiles and typed slots.

    Pass-through slots are read from the exported arguments schema, so the vocabulary the
    authors read is the one MIST's argument models define.
    """
    vocabulary: dict[str, dict] = {}
    for name, rule in INTENTS.items():
        offered = [p for p, rows in profiles.items() if any(r["name"] == name for r in rows)]
        if not offered:
            continue
        row = next(r for r in profiles[offered[0]] if r["name"] == name)
        schema = row["args_schema"]
        properties = schema.get("properties", {})
        required = set(schema.get("required", ()))
        slots = {
            p: _slot_from_schema(properties[p], p in required) for p in rule.passthrough(properties)
        }
        for special in rule.specials:
            slots[special] = {**SPECIAL_SLOTS[special], "required": False}
        vocabulary[name] = {
            "capability": rule.capability,
            "profiles": offered,
            "description": row.get("description", ""),
            "slots": dict(sorted(slots.items())),
        }
    return vocabulary


def gold_rules() -> dict[str, object]:
    """The gold rules that are not an intent: the memory answer and the kinds with no call."""
    return {
        "memory_answer": {
            "applies_to": (
                "an answer gold with required_facts and no intent, and a decline gold whose"
                " decline_reason is unknown_fact (F10, F11)"
            ),
            "calls": list(MEMORY_TOOLS),
            "call_match": "optional",
            "slots": {
                "query": {
                    "type": "string",
                    "required": False,
                    "description": "what to search for; the rendering's turn when omitted",
                }
            },
        },
        "no_call_kinds": list(NO_CALL_KINDS),
        "decline_unknown_fact": "the memory answer's optional calls; other declines make none",
        "answer_without_intent": "no call, unless it is a memory answer",
    }


# --------------------------------------------------------------------------- schema check


def _is_type(value: object, kind: str) -> bool:
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "array":
        return isinstance(value, list)
    if kind == "object":
        return isinstance(value, Mapping)
    if kind == "null":
        return value is None
    return True


def schema_errors(value: object, schema: Mapping, path: str = "") -> list[tuple[str, str]]:
    """Check `value` against the closed keyword set `to_args_schema` emits.

    Documentation keys (`description`, `default`, `title`) are ignored, so the main pass's
    function parameters check the same way. Each error is (path, problem), no value.
    """
    errors: list[tuple[str, str]] = []
    if "anyOf" in schema:
        if not any(not schema_errors(value, branch, path) for branch in schema["anyOf"]):
            errors.append((path, "matches none of the allowed forms"))
        return errors
    kinds = schema.get("type")
    if kinds is not None:
        allowed = kinds if isinstance(kinds, list) else [kinds]
        if not any(_is_type(value, k) for k in allowed):
            errors.append((path, f"expected {' or '.join(allowed)}"))
            return errors
    if "const" in schema and value != schema["const"]:
        errors.append((path, "not the allowed value"))
    if "enum" in schema and value not in schema["enum"]:
        errors.append((path, "not one of the allowed values"))
    if isinstance(value, int | float) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append((path, f"must be at least {schema['minimum']}"))
        if "maximum" in schema and value > schema["maximum"]:
            errors.append((path, f"must be at most {schema['maximum']}"))
    if isinstance(value, list):
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append((path, f"takes at most {schema['maxItems']} items"))
        if isinstance(schema.get("items"), Mapping):
            for index, item in enumerate(value):
                errors.extend(schema_errors(item, schema["items"], f"{path}[{index}]"))
    if isinstance(value, Mapping):
        properties = schema.get("properties", {})
        for key in schema.get("required", ()):
            if key not in value:
                errors.append((_join(path, key), "required"))
        for key, item in value.items():
            if key in properties:
                errors.extend(schema_errors(item, properties[key], _join(path, key)))
            elif schema.get("additionalProperties") is False:
                errors.append((_join(path, str(key)), "not an argument of this tool"))
    return errors


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


# --------------------------------------------------------------------------- lights


def area_display(area_id: str) -> str:
    """An area id as the fixture world names it (`fixture_world.area_name`): `Living Room`."""
    return " ".join(part.capitalize() for part in area_id.split("_") if part)


def _key(text: str) -> str:
    folded = text.casefold().replace("'", "").replace("’", "")
    return " ".join(re.sub(r"[\W_]+", " ", folded).split())


def _lights(home: Mapping) -> list[Mapping]:
    return [e for e in home.get("entities", ()) if e.get("domain") == "light"]


def _areas_with_lights(home: Mapping) -> list[str]:
    lit = {e.get("area") for e in _lights(home)}
    return [a for a in home.get("areas", ()) if a in lit]


@dataclass(frozen=True, slots=True)
class _Target:
    """A resolved light target: the catalog spelling and the lights it covers."""

    value: str
    lights: tuple[Mapping, ...]


def _match_target(text: str, home: Mapping) -> _Target | None:
    lights = _lights(home)
    for light in lights:
        if light["entity_id"] == text.strip():
            return _Target(light["name"], (light,))
    key = re.sub(r"^(?:the|my)\s+", "", _key(text))
    for candidate in (key, _LIGHT_WORDS.sub("", key)):
        for light in lights:
            if _key(light["name"]) == candidate:
                return _Target(light["name"], (light,))
        for area in _areas_with_lights(home):
            if candidate in (_key(area_display(area)), _key(area)):
                covered = tuple(e for e in lights if e.get("area") == area)
                return _Target(area_display(area), covered)
    return None


def _device_area_target(gid: str, home: Mapping, state: Mapping) -> _Target:
    device = state["device"]
    if device["kind"] != "room_endpoint":
        raise GoldError(gid, "gold.slots.target", "a desktop turn acts on no area; name the target")
    target = _match_target(device["area"], home)
    if target is None:
        raise GoldError(gid, "gold.slots.target", "the device's area holds no light")
    return target


def _targets(gid: str, intent: str, value: object, state: Mapping) -> list[_Target | None]:
    """The targets a `target` slot names, one call each; None is a status call's no target."""
    home = state["home"]
    if value is None or value == _HERE:
        if value is None and intent == "lights.status":
            return [None]
        return [_device_area_target(gid, home, state)]
    if value == _ALL:
        lights = _lights(home)
        found: list[_Target | None] = [
            _Target(area_display(area), tuple(e for e in lights if e.get("area") == area))
            for area in _areas_with_lights(home)
        ]
        found += [_Target(e["name"], (e,)) for e in lights if e.get("area") is None]
        if not found:
            raise GoldError(gid, "gold.slots.target", "the home holds no light")
        return found
    values = value if isinstance(value, list) else [value]
    if not values or not all(isinstance(v, str) and v.strip() for v in values):
        raise GoldError(gid, "gold.slots.target", "expected a name, a list of names or all")
    resolved: list[_Target | None] = []
    for text in values:
        target = _match_target(text, home)
        if target is None:
            raise GoldError(
                gid, "gold.slots.target", "names no light, and no area holding a light, of the home"
            )
        if all(t is None or t.value != target.value for t in resolved):
            resolved.append(target)
    return resolved


def _supports(light: Mapping, setting: str) -> bool | None:
    modes = (light.get("attributes") or {}).get("supported_color_modes")
    if not isinstance(modes, list):
        return None
    modes_set = {str(m) for m in modes}
    if setting == "color":
        return bool(modes_set & _COLOUR_MODES)
    if setting == "kelvin":
        return bool(modes_set & (_COLOUR_MODES | {"color_temp"}))
    return bool(modes_set - _NO_BRIGHTNESS_MODES)


def _check_settings(gid: str, target: _Target, args: Mapping) -> None:
    """Refuse a setting none of the targeted lights can take, when their modes are known."""
    for setting in ("brightness_pct", "color", "kelvin"):
        if setting not in args:
            continue
        support = [_supports(light, setting) for light in target.lights]
        if support and None not in support and not any(support):
            raise GoldError(gid, f"gold.slots.{setting}", "no targeted light supports it")


# --------------------------------------------------------------------------- alarms and timers


def _case_now(state: Mapping) -> datetime:
    clock = state["clock"]
    now = datetime.fromisoformat(clock["now"])
    if now.tzinfo is not None:
        with contextlib.suppress(ZoneInfoNotFoundError):
            now = now.astimezone(ZoneInfo(clock["zone"]))
        now = now.replace(tzinfo=None)
    return now


def _alarm_time(gid: str, value: object) -> str:
    if not isinstance(value, str) or not _HHMM.fullmatch(value):
        raise GoldError(gid, "gold.slots.time", "must be a 24-hour HH:MM time, such as 06:45")
    return value


def _alarm_day(gid: str, value: object, at: str | None, state: Mapping) -> str:
    if not isinstance(value, str):
        raise GoldError(gid, "gold.slots.day", "expected a string")
    day = value.strip().casefold()
    when: date | None = None
    if day == "today":
        when = _case_now(state).date()
    elif day not in WEEKDAYS and day != "tomorrow":
        try:
            when = date.fromisoformat(day)
        except ValueError:
            raise GoldError(
                gid, "gold.slots.day", "must be a weekday, today, tomorrow or an ISO date"
            ) from None
    if when is not None and at is not None:
        hour, minute = (int(part) for part in at.split(":"))
        if datetime.combine(when, time(hour, minute)) <= _case_now(state):
            raise GoldError(gid, "gold.slots.day", "the time on this day is past the case's clock")
    return day


def _alarm_selector(gid: str, value: object, state: Mapping) -> dict[str, str]:
    alarm = next((a for a in state.get("alarms", ()) if a["alarm_id"] == value), None)
    if alarm is None:
        raise GoldError(gid, "gold.slots.alarm", "names no alarm in the case's state")
    return {"label": alarm["label"]} if alarm.get("label") else {"time": alarm["time"]}


def _timer_selector(gid: str, value: object, state: Mapping) -> dict[str, str]:
    timer = next((t for t in state.get("timers", ()) if t["timer_id"] == value), None)
    if timer is None:
        raise GoldError(gid, "gold.slots.timer", "names no timer in the case's state")
    if not timer.get("label"):
        raise GoldError(gid, "gold.slots.timer", "the timer has no label to name it by; use all")
    return {"label": timer["label"]}


def _duration(gid: str, value: object, slots: Mapping) -> dict[str, int]:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= MAX_DURATION_S:
        raise GoldError(
            gid, "gold.slots.duration_s", f"must be an integer from 1 to {MAX_DURATION_S}"
        )
    if any(unit in slots for unit in ("hours", "minutes", "seconds")):
        raise GoldError(gid, "gold.slots.duration_s", "give the duration once")
    hours, rest = divmod(value, 3600)
    minutes, seconds = divmod(rest, 60)
    parts = {"hours": hours, "minutes": minutes, "seconds": seconds}
    return {unit: amount for unit, amount in parts.items() if amount}


# --------------------------------------------------------------------------- calls


def _validated(gid: str, name: str, args: dict, schema: Mapping, origin: Mapping[str, str]) -> dict:
    for path, problem in schema_errors(args, schema):
        argument = re.split(r"[.\[]", path, maxsplit=1)[0]
        slot = origin.get(argument, argument)
        raise GoldError(gid, f"gold.slots.{slot}" if slot else "gold.slots", problem)
    problem = contract.executor_error(name, args)
    if problem is not None:
        argument, sep, rest = problem.partition(":")
        if sep and argument in origin:
            raise GoldError(gid, f"gold.slots.{origin[argument]}", rest.strip())
        raise GoldError(gid, "gold.slots", problem)
    return args


def _intent_calls(
    gid: str, intent: str, slots: Mapping, state: Mapping, tools: ToolCatalog
) -> list[dict]:
    rule = INTENTS.get(intent)
    if rule is None:
        raise GoldError(gid, "gold.intent", "not an intent the gold code supports")
    capabilities = state["capabilities"]
    if rule.capability not in capabilities["enabled"]:
        raise GoldError(gid, "gold.intent", "the case's capability profile does not enable it")
    row = tools.capability_tools(capabilities["profile"]).get(intent)
    if row is None:
        raise GoldError(gid, "gold.intent", "the tool export does not list it for the profile")
    schema = row["args_schema"]
    passthrough = rule.passthrough(schema.get("properties", {}))
    for name in slots:
        if name not in passthrough and name not in rule.specials:
            raise GoldError(gid, f"gold.slots.{name}", "not a slot of this intent")

    base: dict[str, object] = {name: slots[name] for name in passthrough if name in slots}
    origin = {name: name for name in base}
    if "time" in rule.specials and "time" in slots:
        base["time"] = _alarm_time(gid, slots["time"])
        origin["time"] = "time"
    if "day" in rule.specials and "day" in slots:
        at = base.get("time")
        base["day"] = _alarm_day(gid, slots["day"], at if isinstance(at, str) else None, state)
        origin["day"] = "day"
    if "alarm" in rule.specials and "alarm" in slots:
        for key, value in _alarm_selector(gid, slots["alarm"], state).items():
            if key in base:
                raise GoldError(gid, "gold.slots.alarm", f"names the alarm twice, with {key}")
            base[key], origin[key] = value, "alarm"
    if "timer" in rule.specials and "timer" in slots:
        if "label" in base:
            raise GoldError(gid, "gold.slots.timer", "names the timer twice, with label")
        base.update(_timer_selector(gid, slots["timer"], state))
        origin["label"] = "timer"
    if "duration_s" in rule.specials and "duration_s" in slots:
        for unit, amount in _duration(gid, slots["duration_s"], slots).items():
            base[unit], origin[unit] = amount, "duration_s"

    if "target" not in rule.specials:
        return [{"name": intent, "arguments": _validated(gid, intent, base, schema, origin)}]
    calls = []
    for target in _targets(gid, intent, slots.get("target"), state):
        args = dict(base)
        if target is not None:
            args["target"] = target.value
            _check_settings(gid, target, args)
        calls.append(
            {
                "name": intent,
                "arguments": _validated(gid, intent, args, schema, {**origin, "target": "target"}),
            }
        )
    return calls


def _memory_calls(
    gid: str, gold: Mapping, slots: Mapping, turn: str, tools: ToolCatalog
) -> list[dict]:
    if gold["call_match"] != "optional":
        raise GoldError(gid, "gold.call_match", "a memory search makes its calls optional")
    for name in slots:
        if name != "query":
            raise GoldError(gid, f"gold.slots.{name}", "a memory search takes only query")
    query = slots.get("query", turn)
    if not isinstance(query, str) or not query.strip():
        raise GoldError(gid, "gold.slots.query", "expected a non-empty string")
    calls = []
    for name in MEMORY_TOOLS:
        params = tools.main_pass.get(name)
        if params is None:
            raise GoldError(gid, "gold.required_facts", "the tool export lacks the memory tools")
        calls.append(
            {"name": name, "arguments": _validated(gid, name, {"query": query}, params, {})}
        )
    return calls


def compute_calls(group: Mapping, state: Mapping, turn: str, tools: ToolCatalog) -> list[dict]:
    """The gold calls of one case: its group's gold over the case's merged state.

    Raises:
        GoldError: the gold cannot be expressed as calls MIST would accept.
    """
    gid = group.get("group_id", "<group>")
    gold = group["gold"]
    kind, intent = gold["kind"], gold.get("intent")
    slots = gold.get("slots") or {}
    if not isinstance(slots, Mapping):
        raise GoldError(gid, "gold.slots", "expected an object")
    if kind == "decline" and gold.get("decline_reason") == UNKNOWN_FACT:
        return _memory_calls(gid, gold, slots, turn, tools)
    if kind in NO_CALL_KINDS:
        return []
    if intent is None:
        if kind == "act":
            raise GoldError(gid, "gold.intent", "required for an act gold")
        if kind == "answer" and gold.get("required_facts"):
            return _memory_calls(gid, gold, slots, turn, tools)
        return []
    if kind == "act" and gold["call_match"] == "optional":
        raise GoldError(gid, "gold.call_match", "an act gold cannot make its calls optional")
    return _intent_calls(gid, intent, slots, state, tools)


def case_gold(group: Mapping, state: Mapping, turn: str, tools: ToolCatalog) -> dict:
    """The `gold` of a case: the group's gold fields plus the computed `calls`.

    Raises:
        GoldError: see `compute_calls`.
    """
    gold = json.loads(json.dumps(group["gold"]))
    gold["calls"] = compute_calls(group, state, turn, tools)
    return gold
