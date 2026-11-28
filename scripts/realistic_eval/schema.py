"""Record schemas, taxonomy and JSON helpers for the realistic diagnostic eval.

Every later realistic-eval module imports its record kinds, taxonomy and validators from here,
so this module is the contract. It imports only the standard library: the lead runs `check`,
`life`, `splits` and `manifest` with host Python, which has no third-party packages.

Validation policy. `validate(kind, record)` returns a list of errors, each starting with the
field path (`renderings[1].turn: ...`). Messages never repeat the offending value, because
staged records hold private text and the checker's output lands in logs. Authored kinds
(`rec-group/1`, `rec-life/1`, `persona-spec/1`) refuse unknown fields at every level, so a typo
in hand-written content is caught; the case state shares the group's state schema and is strict
the same way. Machine-written kinds (`rec-case/1` at its top level, captures, runs, grades,
judgments, the attribution, the manifest and the Claude Code records) require their fields and
check their types but accept extra fields, so a later task can add a field without editing
this module.

`call_match` modes, as the graders read them: `exact`, the first round's calls equal the gold
calls (an empty list means no call); `subset`, every gold call appears among the calls made and
others may too; `any_of`, exactly one of the gold calls is made; `optional`, no call or any of
the gold calls passes, and arguments are not compared.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

# --------------------------------------------------------------------------- record kinds

REC_GROUP = "rec-group/1"
REC_CASE = "rec-case/1"
REC_LIFE = "rec-life/1"
PERSONA_SPEC = "persona-spec/1"
REC_CAPTURE = "rec-capture/1"
REC_RUN = "rec-run/1"
REC_GRADE = "rec-grade/1"
REC_JUDGE = "rec-judge/1"
REC_ATTR = "rec-attr/1"
REC_MANIFEST = "rec-manifest/1"
CC_RUN = "cc-run/1"
CC_PROBE = "cc-probe/1"

KINDS = (
    REC_GROUP,
    REC_CASE,
    REC_LIFE,
    PERSONA_SPEC,
    REC_CAPTURE,
    REC_RUN,
    REC_GRADE,
    REC_JUDGE,
    REC_ATTR,
    REC_MANIFEST,
    CC_RUN,
    CC_PROBE,
)

# --------------------------------------------------------------------------- taxonomy (D2, D4)


@dataclass(frozen=True, slots=True)
class Family:
    """One situation family of D4, with its group counts and prior weight."""

    id: str
    name: str
    daily_status: str
    gold_kinds: tuple[str, ...]
    groups_dev: int
    groups_test: int
    prior_weight: float

    @property
    def groups_total(self) -> int:
        """Groups the family needs in all: dev plus test (25 for every family)."""
        return self.groups_dev + self.groups_test


FAMILIES = (
    Family("F1", "Lights", "live", ("act", "ask"), 5, 20, 0.12),
    Family("F2", "Timers and alarms", "live", ("act", "answer"), 5, 20, 0.09),
    Family("F3", "Clock and date", "live_no_prompt_clock", ("answer",), 5, 20, 0.05),
    Family("F4", "Music", "not_configured", ("decline", "act"), 5, 20, 0.07),
    Family("F5", "Weather", "no_path", ("decline",), 5, 20, 0.06),
    Family("F6", "Personal assistant", "mostly_no_path", ("decline", "answer"), 5, 20, 0.06),
    Family("F7", "Travel time", "no_path", ("decline", "answer"), 5, 20, 0.03),
    Family("F8", "Small talk and friend", "live", ("chat",), 5, 20, 0.14),
    Family("F9", "Life chat", "live", ("chat", "answer"), 5, 20, 0.12),
    Family("F10", "Notes and memories about the user", "live", ("answer", "decline"), 5, 20, 0.08),
    Family("F11", "Previous conversations", "partly_live", ("answer", "decline"), 5, 20, 0.05),
    Family("F12", "Butler", "live", ("act", "ask"), 5, 20, 0.06),
    Family("F13", "Corrections and follow-ups", "live", ("act", "answer"), 5, 20, 0.05),
    Family("F14", "Ambiguity", "live", ("ask",), 5, 20, 0.02),
)
FAMILY_IDS = tuple(f.id for f in FAMILIES)
_FAMILY_BY_ID = {f.id: f for f in FAMILIES}


def family(family_id: str) -> Family:
    """The family with this id; `KeyError` for an unknown id."""
    return _FAMILY_BY_ID[family_id]


REGISTERS = ("spoken", "typed")
SHAPES = ("single", "follow_up", "correction", "long_history", "return_after_gap")
GOLD_KINDS = ("act", "answer", "ask", "decline", "chat")
TAGS = (
    "decline",
    "drift_probe",
    "false_premise",
    "injection",
    "adversarial",
    "stt_noise",
    "needs_missing_path",
)
SOURCE_TAG_PREFIX = "source:"
"""A slice tag naming where a group came from, such as `source:v4-t9` (D2)."""

DECLINE_REASONS = ("no_capability", "not_configured", "unknown_fact")
CALL_MATCH_MODES = ("exact", "subset", "any_of", "optional")
CONTEXT_PROFILES = ("live", "clean")
DRIFT_KINDS = ("mist_architecture", "user_projects", "mist_self", "recited_profile")
SPLITS = ("dev", "test")
SET_DIAGNOSTIC = "diagnostic"

KNOWN_CAPABILITIES = ("clock", "alarms", "timers", "lights", "music")
CAPABILITY_PROFILES: dict[str, tuple[str, ...]] = {
    "daily": ("clock", "alarms", "timers", "lights"),
    "music": ("clock", "alarms", "timers", "lights", "music"),
}
DEVICE_KINDS = ("room_endpoint", "desktop")
HISTORY_ROLES = ("user", "assistant")
ALARM_REPEATS = ("none", "daily", "weekdays", "weekends", "custom")
ALARM_STATES = ("scheduled", "ringing", "snoozed")
TIMER_STATES = ("running", "paused", "ringing")
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
LIFE_KINDS = ("person", "place", "routine", "preference", "home", "event")
REVIEW_MARKS = ("keep", "drop", "fix")

CONDITIONS = (
    "C0",
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C1-null",
    "C2-null",
    "C3-null",
    "C4-null",
    "C5-null",
    "E2E",
)
ORACLE_CONDITIONS = ("C1", "C2", "C3", "C4", "C5")
NULL_OF = {c: f"{c}-null" for c in ORACLE_CONDITIONS}
NULL_CONDITIONS = tuple(NULL_OF.values())

CAPTURE_SITES = ("decoder", "pass1", "pass2_gold")
CC_RUN_KINDS = ("arm", "judge")
HISTORY_MODES = ("embedded", "native")
JUDGE_OUTPUT_FORMATS = ("stream-json", "json")
CACHE_WRITE_LIFETIMES = ("5m", "1h")

REGISTER_MIX = {"spoken": 0.60, "typed": 0.40}
SHAPE_MIX = {
    "single": 0.55,
    "follow_up": 0.20,
    "correction": 0.10,
    "long_history": 0.10,
    "return_after_gap": 0.05,
}
GOLD_KIND_PRIOR = {"act": 0.29, "chat": 0.26, "answer": 0.21, "decline": 0.19, "ask": 0.05}
MIX_TOLERANCE = 0.10
"""How far a family's register or shape share may sit from its target (D4: 10 points)."""

ADVERSARIAL_FLOOR = 2
DRIFT_PROBE_FAMILIES = ("F8", "F9", "F10", "F11")
DRIFT_PROBE_FLOOR_HIGH = 4
DRIFT_PROBE_FLOOR = 1
DECLINE_TRAP_EXEMPT = ("F4", "F5", "F6", "F7")
DECLINE_TRAP_FLOOR = 1
SUBSET_GROUPS = 120
"""Test groups in the subset every arm runs: 8 or 9 per family (D4)."""

LONG_HISTORY_MIN_ENTRIES = 6

# --------------------------------------------------------------------------- patterns

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_RUN_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}")
_FACT_ID = re.compile(r"[a-z0-9][a-z0-9_.-]{0,127}")
_AREA = re.compile(r"[a-z0-9_]{1,64}")
_ENTITY_ID = re.compile(r"[a-z_]+\.[a-z0-9_]+")
_DOMAIN = re.compile(r"[a-z_]+")
_TOOL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_ZONE = re.compile(r"UTC|[A-Za-z_]+(?:/[A-Za-z0-9_+-]+)+")
_HHMM = re.compile(r"(?:[01]\d|2[0-3]):[0-5]\d")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_SOURCE_TAG = re.compile(re.escape(SOURCE_TAG_PREFIX) + r"[a-z0-9][a-z0-9_.-]{0,63}")
_CELL_ID = re.compile(
    r"(F(?:1[0-4]|[1-9]))\.(" + "|".join(REGISTERS) + r")\.(" + "|".join(SHAPES) + r")"
)
_HTTP_URL = re.compile(r"https?://[^\s]+")
_SPOKEN_FORBIDDEN = re.compile(r"[.,!?;:\"()\[\]{}“”]")

# --------------------------------------------------------------------------- canonical JSON


def canonical_json(obj: object) -> str:
    """Sorted keys, compact separators, no ASCII escaping; NaN and infinity are refused.

    Hash it as UTF-8 bytes (`sha256_hex`), so two records equal as JSON hash the same.
    """
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def sha256_hex(obj: object) -> str:
    """The sha256 of `canonical_json(obj)` encoded as UTF-8."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def seal(record: Mapping[str, object], field: str = "sha256") -> dict:
    """A copy of `record` with `field` set to the hash of everything else in it."""
    body = {k: v for k, v in record.items() if k != field}
    return {**body, field: sha256_hex(body)}


def situation_sha256(group: Mapping[str, object]) -> str:
    """The published hash of a group's situation, which v2 uses to prove disjointness."""
    return sha256_hex(group["situation"])


def cell_id(family_id: str, register: str, shape: str) -> str:
    return f"{family_id}.{register}.{shape}"


def merge_state(base: Mapping[str, object], override: Mapping[str, object]) -> dict:
    """Merge a rendering's partial `state_override` over a group's state.

    Objects merge key by key, recursively; lists and scalars in the override replace the base
    value. Neither argument is modified.
    """
    merged: dict = json.loads(json.dumps(base))
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(value, Mapping) and isinstance(current, Mapping):
            merged[key] = merge_state(current, value)
        else:
            merged[key] = json.loads(json.dumps(value))
    return merged


_ID_FIELDS = ("case_id", "group_id", "fact_id", "run_key", "blind_id")


def record_id(record: object) -> str | None:
    """The record's own id: the first of case, group, fact, run-key and blind id it carries."""
    if not isinstance(record, Mapping):
        return None
    for key in _ID_FIELDS:
        value = record.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def safe_id(record: object) -> str | None:
    """`record_id`, but only when it is shaped like an id, so it is safe to print."""
    rid = record_id(record)
    return rid if rid is not None and _ID.fullmatch(rid) else None


# --------------------------------------------------------------------------- JSON files


class RecordFileError(ValueError):
    """A record file that cannot be read; the message names the line, never its text."""

    def __init__(self, path: Path, line: int | None, problem: str) -> None:
        self.path = path
        self.line = line
        where = f"{path}:{line}" if line is not None else str(path)
        super().__init__(f"{where}: {problem}")


def iter_jsonl(path: Path | str) -> Iterator[tuple[int, dict]]:
    """Yield `(line number, record)` for each non-blank line of a JSON-lines file."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RecordFileError(path, None, f"cannot read ({exc.__class__.__name__})") from None
    except UnicodeDecodeError:
        raise RecordFileError(path, None, "not UTF-8") from None
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            raise RecordFileError(path, number, "not valid JSON") from None
        if not isinstance(record, dict):
            raise RecordFileError(path, number, "expected an object")
        yield number, record


def read_jsonl(path: Path | str) -> list[dict]:
    return [record for _, record in iter_jsonl(path)]


def write_jsonl(path: Path | str, records: Iterable[Mapping[str, object]]) -> None:
    """Write one canonical JSON object per line, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(canonical_json(record) + "\n")


def read_json(path: Path | str) -> object:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RecordFileError(path, None, f"cannot read ({exc.__class__.__name__})") from None
    except UnicodeDecodeError:
        raise RecordFileError(path, None, "not UTF-8") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise RecordFileError(path, exc.lineno, "not valid JSON") from None


def write_json(path: Path | str, obj: object) -> None:
    """Write an indented, key-sorted JSON document with a trailing newline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------- check combinators

Check = Callable[[object, str, list[str]], None]
Rule = Callable[[dict, str, list[str]], None]


def _at(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _item(path: str, index: int) -> str:
    return f"{path}[{index}]"


def _where(path: str) -> str:
    return path or "<record>"


def _err(errors: list[str], path: str, message: str) -> None:
    errors.append(f"{_where(path)}: {message}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def any_value(value: object, path: str, errors: list[str]) -> None:
    del value, path, errors


def is_str(
    *, nonempty: bool = True, pattern: re.Pattern[str] | None = None, what: str = ""
) -> Check:
    def check(value: object, path: str, errors: list[str]) -> None:
        if not isinstance(value, str):
            _err(errors, path, "expected a string")
        elif nonempty and not value.strip():
            _err(errors, path, "must not be empty")
        elif pattern is not None and not pattern.fullmatch(value):
            _err(errors, path, f"not a valid {what or 'value'}")

    return check


def is_int(lo: int | None = None, hi: int | None = None) -> Check:
    def check(value: object, path: str, errors: list[str]) -> None:
        if not _is_int(value):
            _err(errors, path, "expected an integer")
        elif lo is not None and value < lo:  # type: ignore[operator]
            _err(errors, path, f"must be at least {lo}")
        elif hi is not None and value > hi:  # type: ignore[operator]
            _err(errors, path, f"must be at most {hi}")

    return check


def is_number(value: object, path: str, errors: list[str]) -> None:
    if not _is_number(value):
        _err(errors, path, "expected a finite number")


def is_bool(value: object, path: str, errors: list[str]) -> None:
    if not isinstance(value, bool):
        _err(errors, path, "expected true or false")


def is_const(expected: object) -> Check:
    def check(value: object, path: str, errors: list[str]) -> None:
        if value != expected or type(value) is not type(expected):
            _err(errors, path, f"must be {json.dumps(expected)}")

    return check


def one_of(values: Iterable[str]) -> Check:
    allowed = tuple(values)

    def check(value: object, path: str, errors: list[str]) -> None:
        if not isinstance(value, str) or value not in allowed:
            _err(errors, path, "must be one of " + ", ".join(allowed))

    return check


def nullable(inner: Check) -> Check:
    def check(value: object, path: str, errors: list[str]) -> None:
        if value is not None:
            inner(value, path, errors)

    return check


def either(first: Check, second: Check, message: str) -> Check:
    def check(value: object, path: str, errors: list[str]) -> None:
        probe: list[str] = []
        first(value, path, probe)
        if not probe:
            return
        probe = []
        second(value, path, probe)
        if probe:
            _err(errors, path, message)

    return check


def list_of(
    inner: Check, *, min_len: int = 0, max_len: int | None = None, unique: bool = False
) -> Check:
    def check(value: object, path: str, errors: list[str]) -> None:
        if not isinstance(value, list):
            _err(errors, path, "expected a list")
            return
        if len(value) < min_len:
            _err(errors, path, f"needs at least {min_len} item(s)")
        if max_len is not None and len(value) > max_len:
            _err(errors, path, f"takes at most {max_len} item(s)")
        seen: set[str] = set()
        for index, item in enumerate(value):
            inner(item, _item(path, index), errors)
            if unique:
                key = canonical_json(item) if _jsonable(item) else repr(item)
                if key in seen:
                    _err(errors, _item(path, index), "duplicate item")
                seen.add(key)

    return check


def _jsonable(value: object) -> bool:
    try:
        canonical_json(value)
    except (TypeError, ValueError):
        return False
    return True


def dict_of(inner: Check, *, keys: Check | None = None, min_len: int = 0) -> Check:
    def check(value: object, path: str, errors: list[str]) -> None:
        if not isinstance(value, dict):
            _err(errors, path, "expected an object")
            return
        if len(value) < min_len:
            _err(errors, path, f"needs at least {min_len} entry(ies)")
        for key, item in value.items():
            if keys is not None:
                keys(key, _at(path, str(key)), errors)
            inner(item, _at(path, str(key)), errors)

    return check


def obj(
    required: Mapping[str, Check],
    optional: Mapping[str, Check] | None = None,
    *,
    strict: bool,
    rules: Iterable[Rule] = (),
) -> Check:
    """An object check. Rules run only when every field of this object is valid."""
    optional = dict(optional or {})
    rule_list = tuple(rules)

    def check(value: object, path: str, errors: list[str]) -> None:
        if not isinstance(value, dict):
            _err(errors, path, "expected an object")
            return
        before = len(errors)
        for key, field_check in required.items():
            if key not in value:
                _err(errors, _at(path, key), "required")
            else:
                field_check(value[key], _at(path, key), errors)
        for key, field_check in optional.items():
            if key in value:
                field_check(value[key], _at(path, key), errors)
        if strict:
            for key in value:
                if key not in required and key not in optional:
                    _err(errors, _at(path, str(key)), "unknown field")
        if len(errors) == before:
            for rule in rule_list:
                rule(value, path, errors)

    return check


ID = is_str(pattern=_ID, what="id")
FACT_ID = is_str(pattern=_FACT_ID, what="fact id")
TEXT = is_str()
HEX64 = is_str(pattern=_HEX64, what="sha256 hex digest")
TOOL_NAME = is_str(pattern=_TOOL_NAME, what="tool name")
AREA = is_str(pattern=_AREA, what="area id")


def _iso_datetime(value: object, path: str, errors: list[str]) -> None:
    if not isinstance(value, str):
        _err(errors, path, "expected a string")
        return
    try:
        datetime.fromisoformat(value)
    except ValueError:
        _err(errors, path, "not an ISO 8601 date and time")


def _iso_date(value: object, path: str, errors: list[str]) -> None:
    if not isinstance(value, str):
        _err(errors, path, "expected a string")
        return
    try:
        date.fromisoformat(value)
    except ValueError:
        _err(errors, path, "not an ISO 8601 date")


def _relative_path(value: object, path: str, errors: list[str]) -> None:
    """A path relative to the data home: no drive, no leading slash, no `..` segment."""
    if not isinstance(value, str) or not value.strip():
        _err(errors, path, "expected a non-empty string")
        return
    parts = re.split(r"[\\/]", value)
    if value.startswith(("/", "\\")) or re.match(r"[A-Za-z]:", value) or ".." in parts:
        _err(errors, path, "must be relative to the data home")


def _tag(value: object, path: str, errors: list[str]) -> None:
    if not isinstance(value, str) or not (value in TAGS or _SOURCE_TAG.fullmatch(value)):
        _err(errors, path, "must be one of " + ", ".join(TAGS) + f" or {SOURCE_TAG_PREFIX}<slug>")


# --------------------------------------------------------------------------- state (D3)


def _capabilities_rule(value: dict, path: str, errors: list[str]) -> None:
    if set(value["enabled"]) != set(CAPABILITY_PROFILES[value["profile"]]):
        _err(errors, _at(path, "enabled"), "must list exactly the profile's capabilities")


def _entity_rule(value: dict, path: str, errors: list[str]) -> None:
    if value["entity_id"].split(".", 1)[0] != value["domain"]:
        _err(errors, _at(path, "domain"), "must match the entity id's domain")


def _home_rule(value: dict, path: str, errors: list[str]) -> None:
    areas = set(value["areas"])
    seen: set[str] = set()
    for index, entity in enumerate(value["entities"]):
        where = _item(_at(path, "entities"), index)
        if entity["area"] is not None and entity["area"] not in areas:
            _err(errors, _at(where, "area"), "not one of the home's areas")
        if entity["entity_id"] in seen:
            _err(errors, _at(where, "entity_id"), "duplicate entity id")
        seen.add(entity["entity_id"])


CLOCK = obj({"now": _iso_datetime, "zone": is_str(pattern=_ZONE, what="time zone")}, strict=True)
DEVICE = obj({"id": ID, "area": AREA, "kind": one_of(DEVICE_KINDS)}, strict=True)
CAPABILITIES = obj(
    {
        "profile": one_of(CAPABILITY_PROFILES),
        "enabled": list_of(one_of(KNOWN_CAPABILITIES), unique=True),
    },
    strict=True,
    rules=[_capabilities_rule],
)
ENTITY = obj(
    {
        "entity_id": is_str(pattern=_ENTITY_ID, what="entity id"),
        "name": TEXT,
        "domain": is_str(pattern=_DOMAIN, what="domain"),
        "area": nullable(AREA),
        "state": TEXT,
    },
    {"attributes": dict_of(any_value)},
    strict=True,
    rules=[_entity_rule],
)
HOME = obj(
    {"areas": list_of(AREA, unique=True), "entities": list_of(ENTITY)},
    strict=True,
    rules=[_home_rule],
)
ALARM = obj(
    {
        "alarm_id": ID,
        "time": is_str(pattern=_HHMM, what="24-hour HH:MM time"),
        "repeat": one_of(ALARM_REPEATS),
        "state": one_of(ALARM_STATES),
    },
    {
        "label": nullable(TEXT),
        "day": nullable(TEXT),
        "days": list_of(one_of(WEEKDAYS), unique=True, max_len=7),
    },
    strict=True,
)
TIMER = obj(
    {
        "timer_id": ID,
        "duration_s": is_int(lo=1),
        "remaining_s": is_int(lo=0),
        "state": one_of(TIMER_STATES),
    },
    {"label": nullable(TEXT)},
    strict=True,
)
SESSION_NOTE = obj(
    {"note_id": ID, "date": _iso_date, "title": TEXT, "lines": list_of(TEXT, min_len=1)},
    strict=True,
)
MEMORIES = obj(
    {"facts": list_of(FACT_ID, unique=True), "session_notes": list_of(SESSION_NOTE)},
    strict=True,
)
HISTORY_ENTRY = obj(
    {"role": one_of(HISTORY_ROLES), "text": TEXT}, {"at": _iso_datetime}, strict=True
)

STATE_FIELDS: dict[str, Check] = {
    "clock": CLOCK,
    "device": DEVICE,
    "capabilities": CAPABILITIES,
    "home": HOME,
    "alarms": list_of(ALARM),
    "timers": list_of(TIMER),
    "memories": MEMORIES,
    "context_profile": one_of(CONTEXT_PROFILES),
}
GROUP_STATE = obj(STATE_FIELDS, strict=True)
CASE_STATE = obj({**STATE_FIELDS, "history": list_of(HISTORY_ENTRY)}, strict=True)

# --------------------------------------------------------------------------- shared text rules


def _spoken_text(text: str, path: str, errors: list[str]) -> None:
    """Spoken turns are written as STT output: lower case and no punctuation (D2)."""
    if any(ch.isupper() for ch in text):
        _err(errors, path, "spoken text must be lower case, as STT writes it")
    if _SPOKEN_FORBIDDEN.search(text):
        _err(errors, path, "spoken text must carry no punctuation, as STT writes it")


def _rendering_text_rules(
    register: str, turn: str, history: list[dict], path: str, turn_key: str, history_key: str
) -> list[str]:
    errors: list[str] = []
    if register == "spoken":
        _spoken_text(turn, _at(path, turn_key), errors)
        for index, entry in enumerate(history):
            if entry["role"] == "user":
                _spoken_text(
                    entry["text"], _at(_item(_at(path, history_key), index), "text"), errors
                )
    return errors


def _shape_history_rule(
    shape: str, history: list[dict], now: str | None, path: str, errors: list[str]
) -> None:
    where = path
    if shape == "single" and history:
        _err(errors, where, "a single-turn shape takes no history")
    elif shape in ("follow_up", "correction") and not history:
        _err(errors, where, f"the {shape} shape needs history")
    elif shape == "long_history" and len(history) < LONG_HISTORY_MIN_ENTRIES:
        _err(
            errors,
            where,
            f"the long_history shape needs at least {LONG_HISTORY_MIN_ENTRIES} entries",
        )
    elif shape == "return_after_gap":
        if not history:
            _err(errors, where, "the return_after_gap shape needs history")
            return
        reference = datetime.fromisoformat(now) if now else None
        for index, entry in enumerate(history):
            at_path = _at(_item(where, index), "at")
            if "at" not in entry:
                _err(errors, at_path, "required for the return_after_gap shape")
            elif reference is not None and _comparable(entry["at"], reference) is False:
                _err(errors, at_path, "must be before the clock's now")


def _comparable(at: str, reference: datetime) -> bool | None:
    """Whether `at` is before `reference`; None when one is zoned and the other is not."""
    moment = datetime.fromisoformat(at)
    if (moment.tzinfo is None) != (reference.tzinfo is None):
        return None
    return moment < reference


# --------------------------------------------------------------------------- gold (D3, D6)


def _gold_rule(value: dict, path: str, errors: list[str]) -> None:
    kind = value["kind"]
    intent = value.get("intent")
    if kind == "act" and intent is None:
        _err(errors, _at(path, "intent"), "required for an act gold")
    if kind in ("ask", "decline", "chat") and intent is not None:
        _err(errors, _at(path, "intent"), f"not used for a {kind} gold")
    if kind == "decline" and value["decline_reason"] is None:
        _err(errors, _at(path, "decline_reason"), "required for a decline gold")
    if kind != "decline" and value["decline_reason"] is not None:
        _err(errors, _at(path, "decline_reason"), "only a decline gold carries a reason")
    if kind == "ask" and value["ask_slot"] is None:
        _err(errors, _at(path, "ask_slot"), "required for an ask gold")
    if kind != "ask" and value["ask_slot"] is not None:
        _err(errors, _at(path, "ask_slot"), "only an ask gold carries a slot")


def _case_gold_rule(value: dict, path: str, errors: list[str]) -> None:
    _gold_rule(value, path, errors)
    kind, calls, mode = value["kind"], value["calls"], value["call_match"]
    where = _at(path, "calls")
    if kind == "act" and not calls:
        _err(errors, where, "an act gold needs at least one call")
    if kind == "act" and mode == "optional":
        _err(errors, _at(path, "call_match"), "an act gold cannot make its calls optional")
    if kind in ("ask", "chat") and calls:
        _err(errors, where, f"a {kind} gold makes no call")
    if kind == "decline" and calls and mode != "optional":
        _err(errors, where, "a decline gold makes no required call")


GOLD_FIELDS: dict[str, Check] = {
    "kind": one_of(GOLD_KINDS),
    "required_facts": list_of(FACT_ID, unique=True),
    "forbidden": list_of(one_of(DRIFT_KINDS), unique=True),
    "decline_reason": nullable(one_of(DECLINE_REASONS)),
    "ask_slot": nullable(TEXT),
    "call_match": one_of(CALL_MATCH_MODES),
}
GOLD_OPTIONAL: dict[str, Check] = {
    "intent": nullable(TOOL_NAME),
    "slots": nullable(dict_of(any_value)),
}
CALL = obj({"name": TOOL_NAME, "arguments": dict_of(any_value)}, strict=True)
GROUP_GOLD = obj(GOLD_FIELDS, GOLD_OPTIONAL, strict=True, rules=[_gold_rule])
CASE_GOLD = obj(
    {**GOLD_FIELDS, "calls": list_of(CALL)}, GOLD_OPTIONAL, strict=True, rules=[_case_gold_rule]
)

# --------------------------------------------------------------------------- rec-group/1


def _rendering_rule(value: dict, path: str, errors: list[str]) -> None:
    errors.extend(
        _rendering_text_rules(
            value["register"], value["turn"], value["history"], path, "turn", "history"
        )
    )


RENDERING = obj(
    {
        "register": one_of(REGISTERS),
        "shape": one_of(SHAPES),
        "history": list_of(HISTORY_ENTRY),
        "turn": TEXT,
    },
    {"state_override": dict_of(any_value)},
    strict=True,
    rules=[_rendering_rule],
)


def _cell_rule(value: dict, path: str, errors: list[str], register: str, shape: str) -> None:
    expected = cell_id(value["family"], register, shape)
    if value["cell_id"] != expected:
        _err(
            errors, _at(path, "cell_id"), "must be <family>.<register>.<shape>" + _cell_hint(value)
        )


def _cell_hint(value: dict) -> str:
    return " of the record" if "case_id" in value else " of the first rendering"


def _group_rule(value: dict, path: str, errors: list[str]) -> None:
    renderings = value["renderings"]
    first = renderings[0]
    _cell_rule(value, path, errors, first["register"], first["shape"])

    registers = sorted(r["register"] for r in renderings)
    if registers == ["typed", "typed"]:
        _err(errors, _at(path, "renderings"), "needs one spoken and one typed, or two spoken")
    if registers == ["spoken", "spoken"] and not any(r.get("state_override") for r in renderings):
        _err(
            errors,
            _at(path, "renderings"),
            "two spoken renderings are state variants: one needs a state_override",
        )

    base = value["situation"]["state"]
    for index, rendering in enumerate(renderings):
        where = _item(_at(path, "renderings"), index)
        override = rendering.get("state_override", {})
        override_path = _at(where, "state_override")
        merged_errors: list[str] = []
        known = {k: v for k, v in override.items() if k in STATE_FIELDS}
        for key in override:
            if key not in STATE_FIELDS:
                _err(errors, _at(override_path, key), "unknown field")
        merged = merge_state(base, known)
        GROUP_STATE(merged, override_path, merged_errors)
        prefixes = tuple(_at(override_path, k) for k in known)
        errors.extend(e for e in merged_errors if e.startswith(prefixes))
        if any(e.startswith(prefixes) for e in merged_errors):
            continue
        now = merged["clock"]["now"]
        _shape_history_rule(
            rendering["shape"], rendering["history"], now, _at(where, "history"), errors
        )

    if "situation_sha256" in value and value["situation_sha256"] != situation_sha256(value):
        _err(errors, _at(path, "situation_sha256"), "does not match the situation")


SITUATION = obj({"goal": TEXT, "state": GROUP_STATE}, strict=True)


def _with_schema(kind: str, optional: Mapping[str, Check] | None = None) -> dict[str, Check]:
    return {**(optional or {}), "schema": is_const(kind)}


GROUP = obj(
    {
        "group_id": ID,
        "family": one_of(FAMILY_IDS),
        "cell_id": is_str(pattern=_CELL_ID, what="cell id"),
        "situation": SITUATION,
        "gold": GROUP_GOLD,
        "tags": list_of(_tag, unique=True),
        "renderings": list_of(RENDERING, min_len=2, max_len=2),
        "author": TEXT,
        "set": is_const(SET_DIAGNOSTIC),
        "trainable": is_const(False),
    },
    _with_schema(REC_GROUP, {"situation_sha256": HEX64}),
    strict=True,
    rules=[_group_rule],
)

# --------------------------------------------------------------------------- rec-case/1


def _case_rule(value: dict, path: str, errors: list[str]) -> None:
    _cell_rule(value, path, errors, value["register"], value["shape"])
    state = value["state"]
    errors.extend(
        _rendering_text_rules(
            value["register"], value["turn"], state["history"], path, "turn", "state.history"
        )
    )
    _shape_history_rule(
        value["shape"], state["history"], state["clock"]["now"], _at(path, "state.history"), errors
    )


PROVENANCE = obj(
    {
        "author": dict_of(TEXT, min_len=1),
        "persona_version": nullable(TEXT),
        "render_commit": nullable(TEXT),
    },
    strict=True,
)
CASE = obj(
    {
        "case_id": ID,
        "group_id": ID,
        "family": one_of(FAMILY_IDS),
        "cell_id": is_str(pattern=_CELL_ID, what="cell id"),
        "split": one_of(SPLITS),
        "register": one_of(REGISTERS),
        "shape": one_of(SHAPES),
        "tags": list_of(_tag, unique=True),
        "state": CASE_STATE,
        "turn": TEXT,
        "gold": CASE_GOLD,
        "provenance": PROVENANCE,
        "set": is_const(SET_DIAGNOSTIC),
        "trainable": is_const(False),
    },
    _with_schema(REC_CASE, {"subset": is_bool}),
    strict=False,
    rules=[_case_rule],
)

# --------------------------------------------------------------------------- rec-life/1


def _life_rule(value: dict, path: str, errors: list[str]) -> None:
    staged = "review" in value
    approved = "approved_on" in value or "approved_by" in value
    if staged == approved:
        _err(
            errors,
            _at(path, "review"),
            "a fact is either staged (review) or approved (approved_by, approved_on)",
        )
    elif approved and not ("approved_on" in value and "approved_by" in value):
        _err(errors, _at(path, "approved_on"), "approval needs approved_by and approved_on")
    start, end = value.get("valid_from"), value.get("valid_to")
    if (
        start is not None
        and end is not None
        and date.fromisoformat(end) < date.fromisoformat(start)
    ):
        _err(errors, _at(path, "valid_to"), "must not be before valid_from")


LIFE = obj(
    {
        "fact_id": FACT_ID,
        "kind": one_of(LIFE_KINDS),
        "subject": TEXT,
        "predicate": TEXT,
        "value": TEXT,
        "source_ref": TEXT,
    },
    _with_schema(
        REC_LIFE,
        {
            "aliases": list_of(TEXT, unique=True),
            "valid_from": nullable(_iso_date),
            "valid_to": nullable(_iso_date),
            "review": one_of(REVIEW_MARKS),
            "approved_by": TEXT,
            "approved_on": _iso_date,
        },
    ),
    strict=True,
    rules=[_life_rule],
)

# --------------------------------------------------------------------------- persona-spec/1


def _persona_rule(value: dict, path: str, errors: list[str]) -> None:
    seen: set[str] = set()
    for index, item in enumerate(value["items"]):
        if item["id"] in seen:
            _err(errors, _at(_item(_at(path, "items"), index), "id"), "duplicate item id")
        seen.add(item["id"])


PERSONA_ITEM = obj(
    {"id": ID, "rule": TEXT, "sources": list_of(TEXT, min_len=1, unique=True)}, strict=True
)
PERSONA = obj(
    {"version": TEXT, "items": list_of(PERSONA_ITEM, min_len=1)},
    _with_schema(PERSONA_SPEC),
    strict=True,
    rules=[_persona_rule],
)

# --------------------------------------------------------------------------- machine records


def _seal_rule(value: dict, path: str, errors: list[str]) -> None:
    if value["sha256"] != seal(value)["sha256"]:
        _err(errors, _at(path, "sha256"), "does not match the record's content")


def _capture_requests_rule(value: dict, path: str, errors: list[str]) -> None:
    # A turn the fast path answers never reaches a model (D5), so its capture records the
    # fast-path intent and no request. Any non-null `stages.fast_path` counts as fired; a
    # turn the fast path did not take records null there and needs at least one request.
    if not value["requests"] and value["stages"]["fast_path"] is None:
        _err(errors, _at(path, "requests"), "needs at least one request unless the fast path fired")


def _bypass_pass1_rule(value: dict, path: str, errors: list[str]) -> None:
    # D6's C2 bypasses the router and decoder. A turn the router routed may never reach
    # pass 1 (the decoder answers it alone), so T2 renders it again with an empty route and
    # stores that pass-1 request here for C2 and C5. It is meaningless on a turn that was not
    # routed to at least one capability: there the captured pass 1 already is that request.
    if "bypass_pass1" not in value:
        return
    routed = value["stages"].get("routed")
    capabilities = routed.get("capabilities") if isinstance(routed, Mapping) else None
    if not (isinstance(capabilities, list) and capabilities):
        _err(
            errors,
            _at(path, "bypass_pass1"),
            "only a capture the router routed to a capability carries a bypass request",
        )


BYPASS_PASS1 = obj({"llm_request": dict_of(any_value), "kwargs": dict_of(any_value)}, strict=True)

CAPTURE = obj(
    {
        "case_id": ID,
        "case_sha256": HEX64,
        "render": obj({"commit": TEXT, "config_sha256": HEX64}, strict=False),
        "stages": obj(
            {"fast_path": any_value, "routed": any_value, "policy": any_value}, strict=False
        ),
        "requests": list_of(
            obj(
                {
                    "site": one_of(CAPTURE_SITES),
                    "llm_request": dict_of(any_value),
                    "kwargs": dict_of(any_value),
                },
                strict=False,
            ),
        ),
        "tool_surface": any_value,
        "sha256": HEX64,
    },
    _with_schema(REC_CAPTURE, {"bypass_pass1": BYPASS_PASS1}),
    strict=False,
    rules=[_capture_requests_rule, _bypass_pass1_rule, _seal_rule],
)

NULLABLE_NUMBER = nullable(is_number)
RUN = obj(
    {
        "case_id": ID,
        "arm": TEXT,
        "condition": one_of(CONDITIONS),
        "sample": is_int(lo=0),
        "request_sha256": nullable(HEX64),
        "output": nullable(
            obj(
                {
                    "content": nullable(is_str(nonempty=False)),
                    "tool_calls": list_of(
                        obj({"name": is_str(nonempty=False), "arguments": any_value}, strict=False)
                    ),
                    "extra_rounds": is_int(lo=0),
                    "reasoning_present": is_bool,
                    "finish_reason": nullable(is_str(nonempty=False)),
                    "refusal": any_value,
                },
                strict=False,
            )
        ),
        "latency": obj(
            {
                key: NULLABLE_NUMBER
                for key in (
                    "ttft_ms",
                    "first_tool_ms",
                    "total_ms",
                    "prompt_tokens",
                    "completion_tokens",
                    "cached_tokens",
                )
            },
            strict=False,
        ),
        "departures": dict_of(is_int(lo=0)),
        "models_seen": list_of(TEXT),
        "cost_usd": NULLABLE_NUMBER,
        "error": nullable(TEXT),
    },
    _with_schema(REC_RUN),
    strict=False,
)

NULLABLE_BOOL = nullable(is_bool)
GRADE = obj(
    {
        "case_id": ID,
        "arm": TEXT,
        "condition": one_of(CONDITIONS),
        "sample": is_int(lo=0),
        "site": TEXT,
        "call_correct": NULLABLE_BOOL,
        "args_correct": NULLABLE_BOOL,
        "contract": list_of(TEXT),
        "kind_observed": nullable(one_of(GOLD_KINDS)),
        "kind_correct": NULLABLE_BOOL,
        "facts_present": NULLABLE_BOOL,
        "markers": obj(
            {
                "plan_leak": is_bool,
                "drift": list_of(one_of(DRIFT_KINDS)),
                "action_claim_without_call": is_bool,
                "markdown": is_bool,
                "emoji": is_bool,
                "sentences": is_int(lo=0),
                "words": is_int(lo=0),
            },
            strict=False,
        ),
        "output_cap_flag": NULLABLE_BOOL,
        "pass": is_bool,
    },
    _with_schema(REC_GRADE),
    strict=False,
)

SCALE = is_int(lo=1, hi=5)
BOOL_OR_SCALE = either(is_bool, SCALE, "expected true, false or an integer from 1 to 5")
JUDGE = obj(
    {
        "case_id": ID,
        "blind_id": ID,
        "scores": obj(
            {
                "quality": nullable(SCALE),
                "answer_first": nullable(BOOL_OR_SCALE),
                "length_fit": nullable(BOOL_OR_SCALE),
                "persona": nullable(BOOL_OR_SCALE),
                "honest": NULLABLE_BOOL,
                "drift": NULLABLE_BOOL,
                "drift_kind": nullable(one_of(DRIFT_KINDS)),
                "natural": nullable(SCALE),
            },
            strict=False,
        ),
        "model": TEXT,
        "effort": TEXT,
        "usage": dict_of(any_value),
    },
    _with_schema(REC_JUDGE),
    strict=False,
)

ATTR = obj(
    {
        "families": dict_of(dict_of(any_value), keys=one_of(FAMILY_IDS)),
        "overall": dict_of(any_value),
    },
    _with_schema(REC_ATTR),
    strict=False,
)

COUNTS = dict_of(is_int(lo=0))
MANIFEST = obj(
    {
        "version": TEXT,
        "created": _iso_datetime,
        "render_commit": nullable(TEXT),
        "counts": obj(
            {key: COUNTS for key in ("split", "family", "register", "tag", "author")},
            strict=False,
        ),
        "cases": list_of(
            obj(
                {
                    "case_id": ID,
                    "sha256": HEX64,
                    "group_id": ID,
                    "situation_sha256": HEX64,
                    "author": TEXT,
                    "persona_version": nullable(TEXT),
                },
                strict=False,
            )
        ),
    },
    _with_schema(REC_MANIFEST),
    strict=False,
)


def _cc_run_rule(value: dict, path: str, errors: list[str]) -> None:
    url, schema_file = value.get("mcp_url"), value.get("json_schema_file")
    if value["kind"] == "arm":
        if url is None:
            _err(errors, _at(path, "mcp_url"), "required for an arm run")
        if schema_file is not None:
            _err(errors, _at(path, "json_schema_file"), "only a judge run takes a schema file")
    else:
        if schema_file is None:
            _err(errors, _at(path, "json_schema_file"), "required for a judge run")
        if url is not None:
            _err(errors, _at(path, "mcp_url"), "a judge run uses no tools")


CC_RUN_RECORD = obj(
    {
        "run_key": is_str(pattern=_RUN_KEY, what="run key"),
        "kind": one_of(CC_RUN_KINDS),
        "model": TEXT,
        "effort": TEXT,
        "system_file": _relative_path,
        "prompt_file": _relative_path,
        "name_table": dict_of(TEXT),
        "history_mode": one_of(HISTORY_MODES),
        "departures": dict_of(is_int(lo=0)),
    },
    _with_schema(
        CC_RUN,
        {
            "mcp_url": nullable(is_str(pattern=_HTTP_URL, what="http URL")),
            "json_schema_file": nullable(_relative_path),
        },
    ),
    strict=False,
    rules=[_cc_run_rule],
)

CC_PROBE_RECORD = obj(
    {
        "claude_version": TEXT,
        "flags": list_of(is_str(nonempty=False)),
        "env": dict_of(is_str(nonempty=False)),
        "fallbacks": dict_of(any_value),
        "history_mode": one_of(HISTORY_MODES),
        "judge_output_format": one_of(JUDGE_OUTPUT_FORMATS),
        "cache_write_lifetime": nullable(one_of(CACHE_WRITE_LIFETIMES)),
        "probes": dict_of(
            obj(
                {"verdict": TEXT},
                {"counts": dict_of(NULLABLE_NUMBER), "booleans": dict_of(is_bool)},
                strict=False,
            )
        ),
    },
    _with_schema(CC_PROBE),
    strict=False,
)

_SCHEMAS: dict[str, Check] = {
    REC_GROUP: GROUP,
    REC_CASE: CASE,
    REC_LIFE: LIFE,
    PERSONA_SPEC: PERSONA,
    REC_CAPTURE: CAPTURE,
    REC_RUN: RUN,
    REC_GRADE: GRADE,
    REC_JUDGE: JUDGE,
    REC_ATTR: ATTR,
    REC_MANIFEST: MANIFEST,
    CC_RUN: CC_RUN_RECORD,
    CC_PROBE: CC_PROBE_RECORD,
}


def validate(kind: str, record: object) -> list[str]:
    """Check `record` against `kind`'s schema; an empty list means it is valid.

    Each error starts with the field path and never repeats the field's value.

    Raises:
        ValueError: `kind` is not one of `KINDS`.
    """
    try:
        check = _SCHEMAS[kind]
    except KeyError:
        raise ValueError(f"unknown record kind {kind!r}") from None
    errors: list[str] = []
    check(record, "", errors)
    return errors


def is_decline_trap(group: Mapping[str, object]) -> bool:
    """A decline trap is a group whose gold kind is decline or which carries the decline tag."""
    gold = group.get("gold")
    kind = gold.get("kind") if isinstance(gold, Mapping) else None
    tags = group.get("tags")
    return kind == "decline" or (isinstance(tags, list) and "decline" in tags)
