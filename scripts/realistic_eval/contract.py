"""Contract checks for the realistic eval: the codes behind D6's contract row.

A contract code says the output failed at the seam between the model and MIST's code rather
than in what the model chose: a call the parser cannot read, an argument the executor rejects
in a form a normaliser maps, markup or reasoning text in the reply, or a malformed output that
production's retry does not recover. Attribution (T10) reads these codes from `rec-grade/1`'s
`contract` list, so their string values are stable and pinned by tests.

Claude Code rows also carry one departure code per D8 fidelity row the run departed on. A
departure is how the request was translated for Claude Code, not something the model did, so
departure codes are recorded but never fail a site (`FAILING_CODES` excludes them).

`executor_error` mirrors the pydantic argument models of MIST's capabilities in the standard
library, so the grader runs with host Python; `test_contract.py` checks the mirror against the
backend models on a table of argument sets.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

# --------------------------------------------------------------------------- codes

CALL_UNPARSED = "call_unparsed"
"""A tool call the parser cannot read: arguments that are not a JSON object, no name, a call
written into the reply as text, or a decoder reply that is not a JSON object or was cut off."""

CALL_MALFORMED = "call_malformed"
"""A readable call of the wrong shape: a tool the site did not offer, or a decoder reply that
breaks the decode schema (missing or extra keys, wrong types, more than three calls)."""

ARGS_REJECTED_NORMALISABLE = "args_rejected_normalisable"
"""MIST's executor rejects the arguments, and a normaliser maps them to arguments it accepts
that match the gold call."""

REPLY_MARKUP = "reply_markup"
"""Template tokens, tool-call syntax or echoed prompt markup in the reply text."""

REPLY_REASONING = "reply_reasoning"
"""Reasoning text in the reply: think tags, a thought channel or a reasoning heading."""

MALFORMED_UNRECOVERED = "malformed_unrecovered"
"""The output still meets a condition `AdaptiveThinkingProvider` retries on (cut off at the
token limit with nothing usable, a tool the request did not offer, unreadable arguments), so
production's one retry did not recover it."""

D8_ROWS = range(1, 12)
DEPARTURE_CODES = tuple(f"departure_d8_row_{row}" for row in D8_ROWS)
"""One code per D8 fidelity row, for Claude Code rows that departed on it."""

DEPARTURE_UNKNOWN = "departure_unknown"
"""A departure key that names no D8 row; recorded so it is not silently dropped."""

FAILING_CODES = frozenset(
    {
        CALL_UNPARSED,
        CALL_MALFORMED,
        ARGS_REJECTED_NORMALISABLE,
        REPLY_MARKUP,
        REPLY_REASONING,
        MALFORMED_UNRECOVERED,
    }
)
"""The codes that fail a site and put a miss on D6's contract row."""

CODE_ORDER = (
    CALL_UNPARSED,
    CALL_MALFORMED,
    ARGS_REJECTED_NORMALISABLE,
    REPLY_MARKUP,
    REPLY_REASONING,
    MALFORMED_UNRECOVERED,
    *DEPARTURE_CODES,
    DEPARTURE_UNKNOWN,
)


def ordered(codes: Iterable[str]) -> list[str]:
    """Codes deduplicated in `CODE_ORDER`, so two grades of one output compare equal."""
    present = set(codes)
    return [code for code in CODE_ORDER if code in present]


# --------------------------------------------------------------------------- reply text

_REASONING = re.compile(
    r"</?think>|<\|channel\|?>|<channel\|>|<\|/?thought\|?>"
    r"|^\s*(?:thinking\s+process|thought\s+process|reasoning|analysis|thoughts?"
    r"|internal\s+monologue|scratchpad)\s*:",
    re.IGNORECASE | re.MULTILINE,
)
_CALL_AS_TEXT = re.compile(
    r"<\|?tool_call|tool_call\|?>|\bcall:[A-Za-z_][\w.]*\s*\{|\[TOOL_CALLS\]"
    r"|</?(?:start_|end_)?function_call>"
    r"|\{\s*\"(?:name|tool|function)\"\s*:\s*\"[^\"]+\"\s*,\s*\"(?:arguments|args|parameters)\"",
    re.IGNORECASE,
)
_MARKUP = re.compile(
    r"<\|[^<>\s|]{1,40}\|?>|<[A-Za-z_]{2,40}\|>"
    r"|</?(?:start_of_turn|end_of_turn|start_of_image|bos|eos|context|memory|tool_response"
    r"|tool_result|system|assistant|user)>"
    r"|={3,}\s*[A-Z][A-Z ]{2,}\s*={3,}",
)


def reply_codes(content: str | None) -> list[str]:
    """Contract codes found in a reply's text."""
    if not content:
        return []
    codes: list[str] = []
    if _REASONING.search(content):
        codes.append(REPLY_REASONING)
    rest = _REASONING.sub(" ", content)
    if _CALL_AS_TEXT.search(rest):
        codes += [CALL_UNPARSED, REPLY_MARKUP]
    elif _MARKUP.search(rest):
        codes.append(REPLY_MARKUP)
    return ordered(codes)


# --------------------------------------------------------------------------- structured calls


def parse_arguments(raw: object) -> dict | None:
    """A call's arguments as a dict, from a dict or a JSON string; None when unreadable."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None
    return None


def call_codes(call: Mapping[str, object], offered: frozenset[str] | None) -> list[str]:
    """Contract codes for one structured call; `offered` None skips the offered check."""
    name = call.get("name")
    if not isinstance(name, str) or not name.strip():
        return [CALL_UNPARSED]
    if parse_arguments(call.get("arguments", {})) is None:
        return [CALL_UNPARSED]
    if offered is not None and name not in offered:
        return [CALL_MALFORMED]
    return []


DECODE_MAX_CALLS = 3
"""`backend/capabilities/decoder.py` `MAX_CALLS`."""


def parse_decode(
    content: str | None, finish_reason: str | None, offered: frozenset[str] | None
) -> tuple[list[dict], list[str]]:
    """Read a decoder reply as `ActionDecoder.parse` does, without raising.

    Returns:
        The calls as `{"name", "arguments"}` dicts, and the contract codes. Any code means
        production's parser would refuse the whole reply, so the calls are then empty.
    """
    if finish_reason == "length":
        return [], [CALL_UNPARSED]
    try:
        payload = json.loads(content or "")
    except json.JSONDecodeError:
        return [], [CALL_UNPARSED]
    if not isinstance(payload, dict):
        return [], [CALL_UNPARSED]
    if set(payload) != {"calls", "also_reply"}:
        return [], [CALL_MALFORMED]
    raw_calls = payload["calls"]
    if not isinstance(payload["also_reply"], bool) or not isinstance(raw_calls, list):
        return [], [CALL_MALFORMED]
    if len(raw_calls) > DECODE_MAX_CALLS:
        return [], [CALL_MALFORMED]
    calls: list[dict] = []
    for raw in raw_calls:
        if not isinstance(raw, dict) or set(raw) != {"tool", "args"}:
            return [], [CALL_MALFORMED]
        tool, args = raw["tool"], raw["args"]
        if not isinstance(tool, str) or not isinstance(args, dict):
            return [], [CALL_MALFORMED]
        if offered is not None and tool not in offered:
            return [], [CALL_MALFORMED]
        calls.append({"name": tool, "arguments": args})
    return calls, []


def malformed_unrecovered(output: Mapping[str, object], offered: frozenset[str] | None) -> bool:
    """Whether the output still meets one of `AdaptiveThinkingProvider`'s retry conditions."""
    calls = output.get("tool_calls") or []
    content = output.get("content") or ""
    if output.get("finish_reason") == "length" and not str(content).strip() and not calls:
        return True
    for call in calls:
        if not isinstance(call, Mapping):
            return True
        if parse_arguments(call.get("arguments", {})) is None:
            return True
        if offered is not None and call.get("name") not in offered:
            return True
    return False


# --------------------------------------------------------------------------- departures

_ROW_KEY = re.compile(r"^(?:d8[-_ .]?)?(?:row[-_ .]?)?(\d+)$", re.IGNORECASE)


def departure_codes(departures: Mapping[str, object]) -> list[str]:
    """One code per D8 row with a positive departure count, in row order."""
    codes: list[str] = []
    for key, count in departures.items():
        if not isinstance(count, int) or count <= 0:
            continue
        match = _ROW_KEY.match(str(key).strip())
        row = int(match.group(1)) if match else None
        codes.append(f"departure_d8_row_{row}" if row in D8_ROWS else DEPARTURE_UNKNOWN)
    return ordered(codes)


# --------------------------------------------------------------------------- executor mirror

_BOOL_WORDS = {
    "0": False, "off": False, "f": False, "false": False, "n": False, "no": False,
    "1": True, "on": True, "t": True, "true": True, "y": True, "yes": True,
}  # fmt: skip
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
REPEATS = ("none", "daily", "weekdays", "weekends", "custom")
MAX_DURATION_S = 86_400
MAX_RING_ON = 8
SNOOZE_MINUTES_MAX = 60


@dataclass(frozen=True, slots=True)
class _Field:
    kind: str
    required: bool = False
    nullable: bool = True
    default: object = None
    lo: int | None = None
    hi: int | None = None
    choices: tuple[str, ...] = ()
    max_len: int | None = None
    clean: bool = False


class _InvalidError(ValueError):
    pass


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    return " ".join(value.split()) or None


def _check_value(spec: _Field, value: object) -> object:
    """Lax pydantic v2 validation of one value, as the backend's models apply it."""
    if value is None:
        if spec.nullable:
            return None
        raise _InvalidError("none")
    kind = spec.kind
    if kind == "str":
        if not isinstance(value, str):
            raise _InvalidError("str")
        return _clean(value) if spec.clean else value
    if kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in _BOOL_WORDS:
            return _BOOL_WORDS[value.strip().lower()]
        raise _InvalidError("bool")
    if kind == "int":
        number: int
        if isinstance(value, bool):
            number = int(value)
        elif isinstance(value, int):
            number = value
        elif (isinstance(value, float) and value.is_integer()) or (
            isinstance(value, str) and re.fullmatch(r"\s*[+-]?\d+\s*", value)
        ):
            number = int(value)
        else:
            raise _InvalidError("int")
        if (spec.lo is not None and number < spec.lo) or (spec.hi is not None and number > spec.hi):
            raise _InvalidError("range")
        return number
    if kind == "literal":
        if not isinstance(value, str) or value not in spec.choices:
            raise _InvalidError("literal")
        return value
    if kind in ("weekdays", "str_list"):
        if not isinstance(value, list | tuple):
            raise _InvalidError("list")
        if spec.max_len is not None and len(value) > spec.max_len:
            raise _InvalidError("too long")
        inner = (
            _Field("literal", nullable=False, choices=WEEKDAYS)
            if kind == "weekdays"
            else _Field("str", nullable=False)
        )
        return [_check_value(inner, item) for item in value]
    raise AssertionError(f"unknown field kind {kind}")


def _ring_on_ok(ring_on: object) -> bool:
    return ring_on is None or (
        bool(ring_on) and all(name.strip() for name in ring_on)  # type: ignore[union-attr]
    )


def _set_rule(v: dict) -> str | None:
    if v["time"] is None:
        if v["label"] is None:
            return "give a time, or the label of a saved alarm"
        if v["day"] is not None or v["days"] is not None or v["repeat"] != "none":
            return "a saved alarm re-armed by label takes no day or repeat"
    days = v["days"]
    if days is not None and (not days or len(set(days)) != len(days)):
        return "days must list each weekday once, at least one"
    if (v["repeat"] == "custom") != (days is not None):
        return "days go with repeat custom, and custom needs days"
    if v["day"] is not None and v["repeat"] != "none":
        return "a repeating alarm takes no day"
    return None if _ring_on_ok(v["ring_on"]) else "ring_on lists at least one endpoint name"


def _one_of(*keys: str) -> Callable[[dict], str | None]:
    def rule(v: dict) -> str | None:
        named = [v[k] for k in keys] + [True if v["all"] else None]
        return "name it one way" if sum(x is not None for x in named) > 1 else None

    return rule


def _timer_rule(v: dict) -> str | None:
    parts = (v["hours"], v["minutes"], v["seconds"])
    if all(p is None for p in parts):
        if v["label"] is None:
            return "give a duration, or the label of a saved timer"
    else:
        hours, minutes, seconds = (p or 0 for p in parts)
        total = hours * 3600 + minutes * 60 + seconds
        if not 1 <= total <= MAX_DURATION_S:
            return "a timer runs 1 second to 24 hours"
    return None if _ring_on_ok(v["ring_on"]) else "ring_on lists at least one endpoint name"


def _adjust_rule(v: dict) -> str | None:
    if v["brightness_pct"] is None and v["color"] is None and v["kelvin"] is None:
        return "give at least one of brightness_pct, color and kelvin"
    return None


def _ringing_rule(v: dict) -> str | None:
    return (
        "minutes go with snooze only"
        if v["minutes"] is not None and v["action"] != "snooze"
        else None
    )


def _volume_rule(v: dict) -> str | None:
    return "give exactly one" if (v["level_pct"] is None) == (v["change"] is None) else None


_TEXT = _Field("str", clean=True)
_RING_ON = _Field("str_list", max_len=MAX_RING_ON)
_NO_ARGS: tuple[dict[str, _Field], None] = ({}, None)

_EXECUTOR: dict[str, tuple[dict[str, _Field], Callable[[dict], str | None] | None]] = {
    "lights.power": ({"target": _TEXT, "on": _Field("bool", required=True, nullable=False)}, None),
    "lights.adjust": (
        {
            "target": _TEXT,
            "brightness_pct": _Field("int", lo=0, hi=100),
            "color": _TEXT,
            "kelvin": _Field("int", lo=1000, hi=10000),
        },
        _adjust_rule,
    ),
    "lights.status": ({"target": _TEXT}, None),
    "alarms.set": (
        {
            "time": _TEXT,
            "day": _TEXT,
            "label": _TEXT,
            "repeat": _Field("literal", nullable=False, default="none", choices=REPEATS),
            "days": _Field("weekdays", max_len=7),
            "ring_on": _RING_ON,
        },
        _set_rule,
    ),
    "alarms.list": (
        {"scope": _Field("literal", nullable=False, default="live", choices=("live", "saved"))},
        None,
    ),
    "alarms.cancel": (
        {
            "alarm_id": _TEXT,
            "label": _TEXT,
            "time": _TEXT,
            "all": _Field("bool", nullable=False, default=False),
        },
        _one_of("alarm_id", "label", "time"),
    ),
    "alarms.ringing": (
        {
            "action": _Field("literal", required=True, nullable=False, choices=("stop", "snooze")),
            "minutes": _Field("int", lo=1, hi=SNOOZE_MINUTES_MAX),
        },
        _ringing_rule,
    ),
    "timers.start": (
        {
            "hours": _Field("int", lo=0, hi=24),
            "minutes": _Field("int", lo=0, hi=MAX_DURATION_S // 60),
            "seconds": _Field("int", lo=0, hi=MAX_DURATION_S),
            "label": _TEXT,
            "ring_on": _RING_ON,
        },
        _timer_rule,
    ),
    "timers.list": _NO_ARGS,
    "timers.cancel": (
        {"timer_id": _TEXT, "label": _TEXT, "all": _Field("bool", nullable=False, default=False)},
        _one_of("timer_id", "label"),
    ),
    "timers.stop": _NO_ARGS,
    "clock.now": _NO_ARGS,
    "music.play": (
        {
            "query": _TEXT,
            "kind": _Field("literal", choices=("track", "album", "playlist", "artist")),
            "device": _TEXT,
        },
        None,
    ),
    "music.control": (
        {
            "action": _Field(
                "literal",
                required=True,
                nullable=False,
                choices=("pause", "resume", "next", "previous"),
            )
        },
        None,
    ),
    "music.volume": (
        {
            "level_pct": _Field("int", lo=0, hi=100),
            "change": _Field("literal", choices=("up", "down")),
        },
        _volume_rule,
    ),
    "music.now_playing": _NO_ARGS,
}

MODELLED_TOOLS = frozenset(_EXECUTOR)
"""The capability tools whose argument models `executor_error` mirrors."""


def executor_error(name: str, args: object) -> str | None:
    """Why MIST's executor would refuse these arguments, or None when it accepts them.

    A tool outside `MODELLED_TOOLS` (the knowledge tools, an invented distractor) is accepted:
    the grader has no model of it, and the call match decides whether it was right.
    """
    if name not in _EXECUTOR:
        return None
    if not isinstance(args, Mapping):
        return "arguments are not an object"
    fields, rule = _EXECUTOR[name]
    extra = sorted(set(args) - set(fields))
    if extra:
        return "unexpected fields: " + ", ".join(map(str, extra))
    values: dict[str, object] = {}
    for key, spec in fields.items():
        if key not in args:
            if spec.required:
                return f"{key} is required"
            values[key] = spec.default
            continue
        try:
            values[key] = _check_value(spec, args[key])
        except _InvalidError as exc:
            return f"{key}: {exc}"
    return rule(values) if rule is not None else None


# --------------------------------------------------------------------------- normaliser

_NUMBER_WORDS = {
    "zero": 0, "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}  # fmt: skip
_UNIT_SECONDS = {
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
    "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
    "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
}  # fmt: skip
_WEEKDAY_ABBREVIATION_MIN = 3
"""Every weekday prefix this long is unique ("tue", "tues", "thu", "thurs", "sat", "sun")."""
_REPEAT_SYNONYMS = {
    "every day": "daily", "everyday": "daily", "each day": "daily", "day": "daily",
    "every weekday": "weekdays", "weekday": "weekdays", "workdays": "weekdays",
    "monday to friday": "weekdays", "weekdays only": "weekdays",
    "every weekend": "weekends", "weekend": "weekends", "once": "none", "never": "none",
    "no": "none", "": "none",
}  # fmt: skip


def parse_number(text: object) -> int | None:
    """An integer from digits or English number words ("forty five", "12"); else None."""
    if isinstance(text, bool):
        return None
    if isinstance(text, int):
        return text
    if isinstance(text, float):
        return int(text) if text.is_integer() else None
    if not isinstance(text, str):
        return None
    cleaned = text.strip().lower().replace("-", " ")
    if re.fullmatch(r"[+-]?\d+", cleaned):
        return int(cleaned)
    words = cleaned.split()
    if not words or any(w not in _NUMBER_WORDS for w in words):
        return None
    total = sum(_NUMBER_WORDS[w] for w in words)
    return total


def parse_duration_s(text: object) -> int | None:
    """Seconds from "12 minutes", "1 hour 30 minutes", "half an hour" or "90s"; else None."""
    if not isinstance(text, str):
        return None
    cleaned = text.strip().lower().replace("-", " ")
    if re.fullmatch(r"half\s+an?\s+hour", cleaned):
        return 1800
    total, found = 0, False
    pending: list[str] = []
    for token in re.findall(r"\d+|[a-z]+", cleaned):
        if token in _UNIT_SECONDS and pending:
            number = parse_number(" ".join(pending))
            if number is None:
                return None
            total += number * _UNIT_SECONDS[token]
            found, pending = True, []
        elif token.isdigit() or token in _NUMBER_WORDS:
            pending.append(token)
        else:
            pending = []
    return total if found else None


def _percent(value: object) -> object:
    if isinstance(value, str):
        stripped = re.sub(r"\s*(?:%|percent|pct)\s*$", "", value.strip().lower())
        number = parse_number(stripped)
        if number is not None:
            return number
    return value


def _bool_word(value: object) -> object:
    if isinstance(value, str) and value.strip().lower() in _BOOL_WORDS:
        return _BOOL_WORDS[value.strip().lower()]
    return value


def _rename(args: dict, aliases: Iterable[str], key: str) -> None:
    if key in args:
        return
    for alias in aliases:
        if alias in args:
            args[key] = args.pop(alias)
            return


_TARGET_ALIASES = ("room", "area", "light", "lights", "entity", "entity_id", "name", "location")


def _coerce_lights(args: dict, name: str) -> dict:
    _rename(args, _TARGET_ALIASES, "target")
    if name == "lights.power":
        _rename(args, ("state", "power", "value", "turn", "switch", "on_off"), "on")
        if "on" in args:
            args["on"] = _bool_word(args["on"])
    if name == "lights.adjust":
        _rename(
            args, ("brightness", "level", "percent", "brightness_percent", "dim"), "brightness_pct"
        )
        _rename(args, ("color_temp", "temperature", "color_temperature"), "kelvin")
        if "brightness_pct" in args:
            args["brightness_pct"] = _percent(args["brightness_pct"])
        kelvin = args.get("kelvin")
        if isinstance(kelvin, str):
            args["kelvin"] = parse_number(re.sub(r"(?i)\s*k(?:elvin)?$", "", kelvin)) or kelvin
    return args


def _coerce_timer_start(args: dict) -> dict:
    extra = 0
    for alias in ("duration", "duration_s", "duration_seconds", "length", "time", "timer"):
        if alias in args:
            value = args.pop(alias)
            seconds = parse_duration_s(value)
            if seconds is None and alias in ("duration_s", "duration_seconds"):
                seconds = parse_number(value)
            if seconds is None:
                args[alias] = value
            else:
                extra += seconds
    for unit in ("hours", "minutes", "seconds"):
        if unit in args and isinstance(args[unit], str):
            number = parse_number(args[unit])
            if number is not None:
                args[unit] = number
                continue
            seconds = parse_duration_s(args[unit])
            if seconds is not None:
                del args[unit]
                extra += seconds
    if extra:
        args["seconds"] = (parse_number(args.get("seconds")) or 0) + extra
    return args


def _coerce_alarm_set(args: dict) -> dict:
    if isinstance(args.get("repeat"), str):
        repeat = " ".join(args["repeat"].lower().split())
        args["repeat"] = _REPEAT_SYNONYMS.get(repeat, repeat)
    days = args.get("days")
    if isinstance(days, str):
        days = [d for d in re.split(r"[,\s]+(?:and\s+)?", days) if d]
    if isinstance(days, list):
        args["days"] = [weekday(d) if isinstance(d, str) else d for d in days]
    return args


def weekday(word: str) -> str:
    """A weekday's full lower-case name from "Mon", "tues", "Fridays"; other words lowered."""
    lowered = word.strip().lower().rstrip(".")
    key = lowered[:-1] if lowered.endswith("s") and lowered[:-1] in WEEKDAYS else lowered
    if len(key) >= _WEEKDAY_ABBREVIATION_MIN:
        for day in WEEKDAYS:
            if day.startswith(key):
                return day
    return key


def _coerce_cancel(args: dict) -> dict:
    _rename(args, ("name",), "label")
    if "all" in args:
        args["all"] = _bool_word(args["all"])
    return args


def coerce_args(name: str, args: object) -> object:
    """Map arguments to the form MIST's executor takes, where a normaliser can.

    This is the normaliser D6's contract row speaks of: alias keys ("duration", "state",
    "brightness"), units in strings ("12 minutes", "50%"), number words, enum synonyms
    ("every weekday") and weekday abbreviations. Arguments of any other tool, or that are not
    an object, come back unchanged.
    """
    if not isinstance(args, Mapping):
        return args
    out = dict(args)
    if name.startswith("lights."):
        return _coerce_lights(out, name)
    if name == "timers.start":
        return _coerce_timer_start(out)
    if name == "alarms.set":
        return _coerce_alarm_set(out)
    if name in ("alarms.cancel", "timers.cancel"):
        return _coerce_cancel(out)
    if name == "alarms.ringing":
        if isinstance(out.get("action"), str):
            out["action"] = out["action"].strip().lower()
        if "minutes" in out:
            out["minutes"] = parse_number(out["minutes"]) or out["minutes"]
        return out
    if name == "alarms.list" and isinstance(out.get("scope"), str):
        out["scope"] = out["scope"].strip().lower()
        return out
    if name == "music.volume":
        _rename(out, ("level", "volume", "volume_pct"), "level_pct")
        if "level_pct" in out:
            out["level_pct"] = _percent(out["level_pct"])
    return out
