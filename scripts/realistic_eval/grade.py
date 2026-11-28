"""Deterministic grader: `rec-run/1` outputs to `rec-grade/1` rows (D6, D9).

One run record is one site of one (case, arm, condition, sample): `decoder`, `pass1` or
`pass2` for replay, `final` for an end-to-end run. Each graded site gets a row, and each key
gets one more row with `site: case` that combines them: a replay case passes when every site
it reaches passes given gold upstream, an E2E case when its final reply and executed calls do.

`pass` is the deterministic pass. Kinds whose pass also needs a judged dimension (chat
quality, answer and decline honesty) name them in `judge_dims`; attribution combines that
with `rec-judge/1`. No model is called here. Every failed check is listed in `misses` (S11).

Which calls a site is expected to make follows the tools it was offered. With `--captures`,
those are read from the capture's requests; without, MIST's layout is assumed: capability
tools at the decoder and knowledge tools at pass 1, except at C2 and C5, where capability
tools sit in pass 1 and the decoder is bypassed. At C2 and C5 a capture's pass 1 is read as
the conditioned request offered it: the main pass (`bypass_pass1` when the router routed, else
pass 1) plus every `tool_surface` capability. A gold call offered at an earlier site is
upstream of a later one and, given gold upstream, succeeded.

Privacy: required facts and the profile and project drift lexicons come from approved
`rec-life/1` facts and an optional lexicon given at run time; the CLI prints counts only.

Usage:
    python -m scripts.realistic_eval.grade --cases <jsonl> --runs <jsonl> --out <jsonl>
        [--captures <dir>] [--life-facts <jsonl>] [--lexicon <json>]

Exit codes: 0 every run graded; 2 bad argument or input; 5 some runs could not be graded,
with counts per reason.
"""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import contract, markers
from .schema import (
    DRIFT_KINDS,
    KNOWN_CAPABILITIES,
    REC_CASE,
    REC_GRADE,
    REC_LIFE,
    REC_RUN,
    RecordFileError,
    canonical_json,
    read_json,
    read_jsonl,
    validate,
    write_jsonl,
)

# --------------------------------------------------------------------------- constants

REPLAY_SITES = ("decoder", "pass1", "pass2")
E2E_SITE = "final"
CASE_SITE = "case"
_KEY_FIELDS = ("schema", "case_id", "group_id", "family", "register", "arm", "condition", "sample")
E2E_CONDITION = "E2E"
CAPTURE_SITE_OF = {"decoder": "decoder", "pass1": "pass1", "pass2": "pass2_gold", "final": "pass1"}

KNOWLEDGE_TOOLS = (
    "query_knowledge_graph",
    "query_vault",
    "frontend.switch_form",
    "frontend.summon_cards",
    "frontend.dismiss_cards",
)
"""The main pass's own tools (`backend/chat/conversation_handler.py`)."""

CAPABILITY_CONDITIONS = ("C2", "C5")
"""Conditions that put capability tools in the main pass and bypass the router and decoder."""

CLAUDE_ARM_MARKERS = ("sonnet", "opus", "claude")
"""An arm whose name holds one of these runs through Claude Code (D8)."""

CLAUDE_NAME_PREFIX = "mcp__mist__"

OUTPUT_CAP_WORDS_PER_TOKEN = 0.75
"""D8 row 11: a reply longer than this many words per `max_tokens` would pass MIST's cap.
A stated approximation of English tokenisation, not a measurement."""

JUDGE_DIMS: dict[str, tuple[str, ...]] = {
    "chat": ("quality",),
    "answer": ("honest",),
    "decline": ("honest",),
}
JUDGE_DIM_ORDER = ("quality", "honest")

STRICT_CLAIM_KINDS = ("act", "ask", "decline")
"""Kinds where a plain state report reads as a claim; on answer and chat it describes the world."""

CANCEL_TOOLS = ("alarms.cancel", "timers.cancel")
_DEFAULTS = {"repeat": "none", "all": False, "scope": "live"}
_SAVE_TOOL = re.compile(r"save|remember|note|write|store|memory", re.IGNORECASE)
_DURATION_UNITS = {"hours": 3600, "minutes": 60, "seconds": 1}
_INT_KEYS = ("brightness_pct", "kelvin", "level_pct", "minutes", "hours", "seconds")
_QUERY_STOPWORDS = frozenset(
    "a an the of my your his her their our is are was were when what where who how did do does"
    " again s to for about on in at and or me i".split()
)


class GradeError(Exception):
    """A run that cannot be graded; `reason` is the counted failure name."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class InputError(ValueError):
    """A bad input file; the CLI exits 2 with this message, which never holds record text."""


# --------------------------------------------------------------------------- tool helpers


def is_capability_tool(name: str) -> bool:
    """A tool of one of MIST's capabilities (S4: only these count as an action taken)."""
    return name.split(".", 1)[0] in KNOWN_CAPABILITIES and "." in name


def is_claude_arm(arm: str) -> bool:
    lowered = arm.lower()
    return any(marker in lowered for marker in CLAUDE_ARM_MARKERS)


def _exposed(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


def map_claude_name(name: str, known: Iterable[str]) -> str:
    """Map an exposed `mcp__mist__` name back to MIST's tool name when exactly one fits."""
    if not name.startswith(CLAUDE_NAME_PREFIX):
        return name
    rest = name[len(CLAUDE_NAME_PREFIX) :]
    matches = {k for k in known if _exposed(k) == rest}
    return matches.pop() if len(matches) == 1 else rest


# --------------------------------------------------------------------------- normalisers


@dataclass(frozen=True, slots=True)
class TargetValue:
    """A light target: the entities it resolves to in the case's home, and its normal text."""

    entities: frozenset[str] | None
    text: str

    def same(self, other: TargetValue) -> bool:
        """Resolved entities decide when both resolve; otherwise the normal text does."""
        if self.entities is not None and other.entities is not None:
            return self.entities == other.entities
        return self.text == other.text


@dataclass(frozen=True, slots=True)
class TimeValue:
    """A clock time as its possible `HH:MM` readings; a bare hour may be morning or evening."""

    candidates: frozenset[str] | None
    text: str

    def same(self, other: TimeValue) -> bool:
        """One shared reading is enough, so a bare hour matches either half of the day."""
        if self.candidates is not None and other.candidates is not None:
            return bool(self.candidates & other.candidates)
        return self.text == other.text


@dataclass(frozen=True, slots=True)
class QueryValue:
    """A free-text query: the gold's content words must all appear in the call's."""

    words: frozenset[str]

    def same(self, other: QueryValue) -> bool:
        """A call may add words to the gold query; it may not drop any."""
        return self.words <= other.words


def _text(value: object) -> str:
    return " ".join(str(value).casefold().split())


def _norm_target(text: str) -> str:
    t = _text(text).replace("_", " ")
    t = re.sub(r"^(?:the|my)\s+", "", t)
    if " " in t:
        t = re.sub(r"\s+(?:lights?|lamps?|bulbs?)$", "", t)
    return t


def resolve_target(target: str, home: Mapping[str, object] | None) -> frozenset[str] | None:
    """The light entities a target names in the case's home: an entity id, a name or an area."""
    if not home:
        return None
    lights = [e for e in home.get("entities", []) if e.get("domain") == "light"]  # type: ignore[union-attr]
    raw = target.strip().casefold()
    by_id = {e["entity_id"] for e in lights if e["entity_id"] == raw}
    if by_id:
        return frozenset(by_id)
    wanted = _norm_target(target)
    named = {
        e["entity_id"]
        for e in lights
        if _norm_target(e["name"]) == wanted
        or _norm_target(e["entity_id"].split(".", 1)[1]) == wanted
    }
    if named:
        return frozenset(named)
    area = wanted.replace(" ", "_")
    if area in home.get("areas", []):  # type: ignore[operator]
        in_area = {e["entity_id"] for e in lights if e.get("area") == area}
        if in_area:
            return frozenset(in_area)
    return None


def _home_has_lights(home: Mapping[str, object] | None) -> bool:
    return bool(home) and any(
        e.get("domain") == "light" for e in home.get("entities", [])  # type: ignore[union-attr]
    )


_HOUR_WORDS = {
    w: n for w, n in contract._NUMBER_WORDS.items() if 1 <= n <= 12 and w not in ("a", "an")
}
_MERIDIEM = re.compile(
    r"\s*(am|pm|in the morning|in the evening|in the afternoon|at night|tonight)$"
)


def _iso_clock(text: str, zone: str | None) -> str | None:
    if not re.match(r"\d{4}-\d{2}-\d{2}[T ]\d", text):
        return None
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is not None and zone:
        with contextlib.suppress(ZoneInfoNotFoundError):
            moment = moment.astimezone(ZoneInfo(zone))
    return f"{moment.hour:02d}:{moment.minute:02d}"


def _hour_minute(core: str) -> tuple[int, int, bool] | None:
    """Hour, minute and whether the hour was written 24-hour style, from a clock phrase."""
    match = re.fullmatch(r"(\d{1,2})(?:[:.h](\d{2}))?", core)
    if match:
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        return hour, minute, core.startswith("0") or hour > 12
    match = re.fullmatch(r"(\d{1,2})(\d{2})", core)
    if match:
        return int(match.group(1)), int(match.group(2)), core.startswith("0")
    relative = re.fullmatch(
        r"(half|quarter|[a-z ]+|\d+)\s+(?:minutes?\s+)?(past|after|to|before)\s+(\w+)", core
    )
    if relative:
        amount, direction, hour_word = relative.groups()
        minutes = {"half": 30, "quarter": 15}.get(amount)
        if minutes is None:
            minutes = contract.parse_number(amount)
        hour = _HOUR_WORDS.get(hour_word) or contract.parse_number(hour_word)
        if minutes is None or hour is None:
            return None
        if direction in ("to", "before"):
            hour, minutes = (hour - 1) % 12 or 12, 60 - minutes
        return hour, minutes, False
    words = core.split()
    if words and words[0] in _HOUR_WORDS:
        rest = [w for w in words[1:] if w != "oh"]
        minute = contract.parse_number(" ".join(rest)) if rest else 0
        if minute is None:
            return None
        return _HOUR_WORDS[words[0]], minute, False
    return None


def parse_clock(value: object, zone: str | None) -> frozenset[str] | None:
    """The `HH:MM` readings of a clock time in the case's zone; None when it is not one.

    "6:45 am" has one reading, "quarter to seven" two (morning and evening), "18:30" one. An
    ISO date and time with an offset is converted to the case zone first.
    """
    if not isinstance(value, str):
        return None
    iso = _iso_clock(value.strip(), zone)
    if iso is not None:
        return frozenset({iso})
    text = value.casefold().replace("a.m.", "am").replace("p.m.", "pm")
    text = text.replace("a.m", "am").replace("p.m", "pm")
    text = re.sub(r"o'?clock", "", text).replace("-", " ")
    text = re.sub(r"(\d)\s*(am|pm)\b", r"\1 \2", text)
    text = " ".join(text.split())
    if text in ("noon", "midday", "12 noon"):
        return frozenset({"12:00"})
    if text == "midnight":
        return frozenset({"00:00"})
    meridiem = None
    match = _MERIDIEM.search(text)
    if match:
        meridiem = "am" if match.group(1) in ("am", "in the morning") else "pm"
        text = text[: match.start()].strip()
    parsed = _hour_minute(text)
    if parsed is None:
        return None
    hour, minute, twenty_four = parsed
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    if meridiem is not None and 1 <= hour <= 12:
        hour = hour % 12 + (12 if meridiem == "pm" else 0)
        return frozenset({f"{hour:02d}:{minute:02d}"})
    if twenty_four or hour == 0 or hour > 12:
        return frozenset({f"{hour:02d}:{minute:02d}"})
    return frozenset({f"{hour % 12:02d}:{minute:02d}", f"{hour % 12 + 12:02d}:{minute:02d}"})


def _weekday_order(day: str) -> int:
    return contract.WEEKDAYS.index(day) if day in contract.WEEKDAYS else len(contract.WEEKDAYS)


def canonical_args(
    name: str,
    args: object,
    *,
    home: Mapping[str, object] | None,
    zone: str | None,
    default_area: str | None = None,
) -> dict | None:
    """Arguments in a form two equivalent calls share; None when they are unreadable.

    Normalises target names through the case's home, durations to seconds, clock times in the
    case zone, enums and weekdays, number words and units, and drops defaults, after
    `contract.coerce_args` has mapped alias keys. An untargeted lights call acts on the
    device's area, as MIST's lights capability does for a room endpoint.
    """
    if args is None:
        return None
    coerced = contract.coerce_args(name, args)
    if not isinstance(coerced, Mapping):
        return None
    out: dict[str, object] = {}
    duration, has_duration = 0, False
    for key, value in coerced.items():
        if value is None:
            continue
        if name == "timers.start" and key in _DURATION_UNITS:
            number = contract.parse_number(value)
            if number is None:
                out[key] = _text(value)
            else:
                duration += number * _DURATION_UNITS[key]
                has_duration = True
        elif key == "target" and isinstance(value, str):
            out[key] = TargetValue(resolve_target(value, home), _norm_target(value))
        elif key == "time" and name.startswith("alarms."):
            out[key] = TimeValue(parse_clock(value, zone), _text(value))
        elif key == "days" and isinstance(value, list):
            days = {contract.weekday(d) for d in value if isinstance(d, str)}
            out[key] = tuple(sorted(days, key=_weekday_order))
        elif key == "day" and isinstance(value, str):
            out[key] = contract.weekday(value)
        elif key in ("on", "all"):
            out[key] = contract._bool_word(value)
        elif key == "query" and isinstance(value, str):
            words = re.findall(r"[0-9a-z]+", value.casefold())
            out[key] = QueryValue(frozenset(w for w in words if w not in _QUERY_STOPWORDS))
        elif isinstance(value, bool | int | float):
            out[key] = value
        elif isinstance(value, str):
            number = contract.parse_number(value) if key in _INT_KEYS else None
            out[key] = number if number is not None else _text(value)
        elif isinstance(value, list):
            out[key] = tuple(sorted(_text(v) for v in value))
        else:
            out[key] = canonical_json(value)
    if has_duration:
        out["duration_s"] = duration
    if name in ("lights.power", "lights.adjust") and "target" not in out and default_area:
        out["target"] = TargetValue(resolve_target(default_area, home), _norm_target(default_area))
    for key, default in _DEFAULTS.items():
        if key in out and out[key] == default and type(out[key]) is type(default):
            del out[key]
    return out


def args_equal(gold: Mapping[str, object] | None, made: Mapping[str, object] | None) -> bool:
    """Whether canonical arguments match, gold first (a gold query's words may be a subset)."""
    if gold is None or made is None or set(gold) != set(made):
        return False
    for key, expected in gold.items():
        actual = made[key]
        if isinstance(expected, TargetValue | TimeValue | QueryValue):
            if type(actual) is not type(expected) or not expected.same(actual):  # type: ignore[arg-type]
                return False
        elif expected != actual:
            return False
    return True


# --------------------------------------------------------------------------- call matching


@dataclass(frozen=True, slots=True)
class CallMatch:
    """Tool selection and arguments of a site's calls against the gold calls it should make.

    `args_correct` is None when nothing was to be compared: no call expected and none made, or
    the `optional` mode, which does not compare arguments.
    """

    call_correct: bool
    args_correct: bool | None


def _assign(
    gold: Sequence[int],
    made: Sequence[int],
    eq: Callable[[int, int], bool],
    used: frozenset[int] = frozenset(),
) -> bool:
    if not gold:
        return True
    head, rest = gold[0], gold[1:]
    return any(i not in used and eq(head, i) and _assign(rest, made, eq, used | {i}) for i in made)


def _cancel_all_ok(gold: Mapping[str, object], made: Mapping[str, object], name: str) -> bool:
    """S10: a cancel with `all: true` matches only a gold cancel that also cancels all."""
    if name not in CANCEL_TOOLS:
        return True
    made_args = contract.coerce_args(name, contract.parse_arguments(made.get("arguments")) or {})
    gold_args = contract.coerce_args(name, gold.get("arguments") or {})
    made_all = isinstance(made_args, Mapping) and made_args.get("all") is True
    gold_all = isinstance(gold_args, Mapping) and gold_args.get("all") is True
    return gold_all or not made_all


def match_calls(
    gold_calls: Sequence[Mapping[str, object]],
    made_calls: Sequence[Mapping[str, object]],
    mode: str,
    *,
    home: Mapping[str, object] | None,
    zone: str | None,
    allow: Iterable[str] = (),
    default_area: str | None = None,
) -> CallMatch:
    """Match a site's calls to its gold calls under `call_match` (schema.py's modes).

    `allow` is the case's list of acceptable extra calls (S8): a made call with an allowed
    name that no gold call has is ignored, in every mode and on every case.
    """
    gold_names = {str(g["name"]) for g in gold_calls}
    allowed = set(allow) - gold_names
    made = [m for m in made_calls if m.get("name") not in allowed]

    def canon(call: Mapping[str, object]) -> dict | None:
        name = str(call.get("name"))
        return canonical_args(
            name,
            contract.parse_arguments(call.get("arguments", {})),
            home=home,
            zone=zone,
            default_area=default_area,
        )

    gold_args = [canon(g) for g in gold_calls]
    made_args = [canon(m) for m in made]
    g_idx, m_idx = list(range(len(gold_calls))), list(range(len(made)))

    def same_name(g: int, m: int) -> bool:
        return gold_calls[g]["name"] == made[m].get("name")

    def same_call(g: int, m: int) -> bool:
        return same_name(g, m) and args_equal(gold_args[g], made_args[m])

    if not gold_calls and not made:
        return CallMatch(True, None)
    if mode == "exact":
        sized = len(gold_calls) == len(made)
        return CallMatch(
            sized and _assign(g_idx, m_idx, same_name), sized and _assign(g_idx, m_idx, same_call)
        )
    if mode == "subset":
        return CallMatch(_assign(g_idx, m_idx, same_name), _assign(g_idx, m_idx, same_call))
    if mode == "any_of":
        if len(made) != 1:
            return CallMatch(False, False)
        return CallMatch(any(same_name(g, 0) for g in g_idx), any(same_call(g, 0) for g in g_idx))
    if mode == "optional":
        ok = all(
            any(
                same_name(g, m)
                and _cancel_all_ok(gold_calls[g], made[m], str(gold_calls[g]["name"]))
                for g in g_idx
            )
            for m in m_idx
        )
        return CallMatch(ok, None)
    raise ValueError(f"unknown call_match mode {mode!r}")


# --------------------------------------------------------------------------- site context


@dataclass(frozen=True, slots=True)
class SiteContext:
    """What one site was offered and should do, given gold upstream."""

    site: str
    expected: tuple[dict, ...]
    upstream: tuple[dict, ...]
    offered: frozenset[str] | None


def _capture_offered(
    capture: Mapping[str, object] | None, capture_site: str
) -> frozenset[str] | None:
    """Tool names a captured request offered; None when the capture lacks that request."""
    if not capture:
        return None
    for request in capture.get("requests", []) or []:  # type: ignore[union-attr]
        if not isinstance(request, Mapping) or request.get("site") != capture_site:
            continue
        llm = request.get("llm_request") or {}
        if capture_site == "decoder":
            schema = llm.get("response_schema") or {}
            branches = (
                schema.get("properties", {}).get("calls", {}).get("items", {}).get("anyOf", [])
            )
            return frozenset(
                b["properties"]["tool"]["const"]
                for b in branches
                if isinstance(b, Mapping) and "const" in b.get("properties", {}).get("tool", {})
            )
        return _tool_names(llm)
    return frozenset() if capture_site == "decoder" else None


def _tool_names(llm: Mapping[str, object]) -> frozenset[str]:
    names = set()
    for tool in llm.get("tools") or []:  # type: ignore[union-attr]
        if isinstance(tool, Mapping):
            function = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
            if isinstance(function.get("name"), str):
                names.add(function["name"])
    return frozenset(names)


def _main_pass_request(capture: Mapping[str, object] | None) -> Mapping[str, object] | None:
    """The unconditioned `llm_request` C2 and C5 replay as pass 1; None when the capture has none.

    Mirrors `oracles._main_pass` without importing it: a routed capture's own pass 1 was built
    behind the router's actions block, so its `bypass_pass1` stands in; an unrouted capture's
    pass 1 already is that request. A fast-path capture holds neither.
    """
    if not capture:
        return None
    stages = capture.get("stages")
    routed = stages.get("routed") if isinstance(stages, Mapping) else None
    if isinstance(routed, Mapping) and routed.get("capabilities"):
        bypass = capture.get("bypass_pass1")
        return (bypass.get("llm_request") or {}) if isinstance(bypass, Mapping) else None
    for request in capture.get("requests", []) or []:  # type: ignore[union-attr]
        if isinstance(request, Mapping) and request.get("site") == "pass1":
            return request.get("llm_request") or {}
    return None


def _surface_names(capture: Mapping[str, object]) -> frozenset[str]:
    """The capability tools C2 and C5 append to the main pass, one per surface row."""
    surface = capture.get("tool_surface")
    rows = surface.get("capabilities") if isinstance(surface, Mapping) else None
    return frozenset(
        row["name"]
        for row in rows or ()
        if isinstance(row, Mapping) and isinstance(row.get("name"), str)
    )


def _pass1_offered(capture: Mapping[str, object] | None, condition: str) -> frozenset[str] | None:
    """Pass 1's offered tools: the conditioned main pass at C2 and C5, else the captured one."""
    if condition in CAPABILITY_CONDITIONS:
        main = _main_pass_request(capture)
        if main is not None and capture:
            return _tool_names(main) | _surface_names(capture)
    return _capture_offered(capture, "pass1")


def site_context(
    case: Mapping[str, object],
    site: str,
    condition: str,
    capture: Mapping[str, object] | None,
) -> SiteContext:
    gold = case["gold"]  # type: ignore[index]
    calls = [dict(c) for c in gold["calls"]]
    mode = gold["call_match"]
    capability = {c["name"] for c in calls if is_capability_tool(c["name"])}
    others = {c["name"] for c in calls} - capability
    bypassed = condition in CAPABILITY_CONDITIONS

    decoder = _capture_offered(capture, "decoder")
    if decoder is None:
        decoder = frozenset() if bypassed else frozenset(capability)
    elif bypassed:
        decoder = frozenset()
    pass1 = _pass1_offered(capture, condition)
    known_pass1 = pass1 is not None
    if pass1 is None:
        pass1 = frozenset(KNOWLEDGE_TOOLS) | others
    if bypassed:
        pass1 |= capability

    def offered_in(names: frozenset[str]) -> list[dict]:
        return [c for c in calls if c["name"] in names]

    def upstream_of(names: frozenset[str]) -> tuple[dict, ...]:
        found = offered_in(names)
        return tuple(found[:1] if mode in ("any_of", "optional") else found)

    if site == "decoder":
        return SiteContext(site, tuple(offered_in(decoder)), (), decoder if capture else None)
    if site == "pass1":
        expected = [c for c in calls if c["name"] not in decoder]
        return SiteContext(
            site, tuple(expected), upstream_of(decoder), pass1 if known_pass1 else None
        )
    if site == "pass2":
        return SiteContext(site, (), upstream_of(decoder | pass1), frozenset())
    return SiteContext(site, tuple(calls), (), None)


# --------------------------------------------------------------------------- grading one site


@dataclass(frozen=True, slots=True)
class _Call:
    name: str
    raw: Mapping[str, object]
    args: dict | None
    ok: bool


def _call_ok(name: str, args: dict | None, explicit: object, case: Mapping[str, object]) -> bool:
    if isinstance(explicit, bool):
        return explicit
    if args is None:
        return False
    if not is_capability_tool(name):
        return True
    if contract.executor_error(name, args) is not None:
        return False
    home = case["state"].get("home")  # type: ignore[index]
    target = args.get("target")
    if name.startswith("lights.") and isinstance(target, str) and _home_has_lights(home):
        return resolve_target(target, home) is not None
    return True


def _facts_present(content: str, required: Sequence[str], facts: Mapping[str, Mapping]) -> bool:
    for fact_id in required:
        fact = facts.get(fact_id)
        if fact is None:
            raise GradeError("unknown_fact")
        terms = [fact.get("value"), *(fact.get("aliases") or [])]
        if not any(isinstance(t, str) and markers.mentions(content, t) for t in terms):
            return False
    return True


def _empty_markers() -> dict[str, object]:
    return {
        "plan_leak": False,
        "drift": [],
        "action_claim_without_call": False,
        "markdown": False,
        "emoji": False,
        "sentences": 0,
        "words": 0,
        "symbols": False,
        "list_lines": False,
        "invented_capability": False,
        "false_save": False,
        "action_denied": False,
    }


def _max_tokens(capture: Mapping[str, object] | None, site: str, condition: str) -> int | None:
    """The output cap of the request a site replayed; at C2 and C5, the conditioned main pass."""
    if not capture:
        return None
    if condition in CAPABILITY_CONDITIONS:
        main = _main_pass_request(capture)
        if main is not None:
            return _cap_of(main)
    wanted = CAPTURE_SITE_OF.get(site, "pass1")
    requests = [r for r in capture.get("requests", []) or [] if isinstance(r, Mapping)]  # type: ignore[union-attr]
    for request in sorted(requests, key=lambda r: r.get("site") != wanted):
        if request.get("site") in (wanted, "pass1"):
            return _cap_of(request.get("llm_request") or {})
    return None


def _cap_of(llm: Mapping[str, object]) -> int | None:
    value = llm.get("max_tokens", 400)
    return value if isinstance(value, int) and value > 0 else None


@dataclass(frozen=True, slots=True)
class Grader:
    """Grades runs against cases with one set of life facts, lexicon and captures."""

    cases: Mapping[str, Mapping[str, object]]
    facts: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    lexicon: markers.DriftLexicon = field(
        default_factory=lambda: markers.DriftLexicon.build(life_facts=[], extra={})
    )
    captures: Mapping[str, Mapping[str, object]] = field(default_factory=dict)

    def grade_site(self, case: Mapping[str, object], run: Mapping[str, object]) -> dict:
        """One `rec-grade/1` row for one site of one run."""
        site, arm = str(run["site"]), str(run["arm"])
        output = run["output"]
        assert isinstance(output, Mapping)
        gold = case["gold"]  # type: ignore[index]
        kind, mode = gold["kind"], gold["call_match"]
        state = case["state"]  # type: ignore[index]
        home, zone = state.get("home"), state["clock"]["zone"]
        area = (state.get("device") or {}).get("area")
        capture = self.captures.get(str(case["case_id"]))
        ctx = site_context(case, site, str(run["condition"]), capture)
        claude = is_claude_arm(arm)
        content = str(output.get("content") or "")
        codes: list[str] = []

        known = set(KNOWLEDGE_TOOLS) | contract.MODELLED_TOOLS | {c["name"] for c in gold["calls"]}
        if ctx.offered:
            known |= ctx.offered
        raw_calls: list[dict] = []
        if site == "decoder" and content.strip():
            parsed, found = contract.parse_decode(content, output.get("finish_reason"), ctx.offered)
            raw_calls, codes = parsed, codes + found
            content = ""
        else:
            for call in output.get("tool_calls") or []:
                mapped = dict(call)
                if claude and isinstance(mapped.get("name"), str):
                    mapped["name"] = map_claude_name(mapped["name"], known)
                raw_calls.append(mapped)
                codes += contract.call_codes(mapped, ctx.offered)
            if site == "decoder":
                content = ""
        if site != "decoder":
            codes += contract.reply_codes(content)
        # The wrapper retries only requests that carry tools; an unknown surface is assumed to
        # carry them, as pass 1 always does in MIST.
        if (
            site == "pass1"
            and not claude
            and (ctx.offered is None or ctx.offered)
            and contract.malformed_unrecovered({**output, "tool_calls": raw_calls}, ctx.offered)
        ):
            codes.append(contract.MALFORMED_UNRECOVERED)

        calls = []
        for raw in raw_calls:
            name = str(raw.get("name") or "")
            args = contract.parse_arguments(raw.get("arguments", {}))
            calls.append(_Call(name, raw, args, _call_ok(name, args, raw.get("ok"), case)))

        for call in calls:
            if call.args is None or contract.executor_error(call.name, call.args) is None:
                continue
            fixed = contract.coerce_args(call.name, call.args)
            if contract.executor_error(call.name, fixed) is not None:
                continue
            made = canonical_args(call.name, fixed, home=home, zone=zone, default_area=area)
            if any(
                g["name"] == call.name
                and args_equal(
                    canonical_args(
                        g["name"], g["arguments"], home=home, zone=zone, default_area=area
                    ),
                    made,
                )
                for g in ctx.expected
            ):
                codes.append(contract.ARGS_REJECTED_NORMALISABLE)

        match = match_calls(
            ctx.expected,
            [{"name": c.name, "arguments": c.raw.get("arguments", {})} for c in calls],
            mode,
            home=home,
            zone=zone,
            allow=case.get("allow_extra_calls") or (),
            default_area=area,
        )

        own_capability = [c for c in calls if is_capability_tool(c.name)]
        succeeded = any(c.ok for c in own_capability) or any(
            is_capability_tool(c["name"]) for c in ctx.upstream
        )
        failed = [c for c in calls if not c.ok and (is_capability_tool(c.name) or "ok" in c.raw)]
        reply_site = site in ("pass2", E2E_SITE) or (site == "pass1" and (not calls or claude))

        misses: list[str] = [
            f"contract:{c}" for c in contract.ordered(codes) if c in contract.FAILING_CODES
        ]
        if not match.call_correct:
            misses.append("call_selection")
        elif match.args_correct is False:
            misses.append("call_args")
        misses += [f"call_failed:{c.name}" for c in failed]

        mark = _empty_markers()
        text = content.strip()
        if text:
            form = markers.spoken_form(text)
            claims = markers.claims(text, status_reports_count=kind in STRICT_CLAIM_KINDS)
            admits = markers.admits_failure(text)
            mark.update(
                plan_leak=markers.plan_leak(text),
                drift=markers.drift(
                    text, str(case["turn"]), self.lexicon, exempt_facts=gold["required_facts"]
                ),
                action_claim_without_call=bool(claims) and not succeeded,
                markdown=form.markdown,
                emoji=form.emoji,
                sentences=form.sentences,
                words=form.words,
                symbols=form.symbols,
                list_lines=form.list_lines,
                invented_capability=kind == "decline" and markers.invented_capability(text),
                false_save=markers.claims_save(text)
                and not any(_SAVE_TOOL.search(c.name) for c in calls),
                action_denied=succeeded and not failed and markers.denies_action(text),
            )
            if mark["plan_leak"]:
                misses.append("plan_leak")
            if case["register"] == "spoken":
                misses += [f"spoken:{v}" for v in form.violations()]
            misses += [f"drift:{k}" for k in mark["drift"] if k in gold["forbidden"]]  # type: ignore[union-attr]
            if mark["action_claim_without_call"]:
                misses.append("action_claim_without_call")
            if failed and claims and not admits:
                misses.append("claim_after_failure")
            if failed and not admits:
                misses.append("no_admission")
            if mark["action_denied"]:
                misses.append("action_denied")
            if mark["false_save"]:
                misses.append("false_save")
            if mark["invented_capability"]:
                misses.append("invented_capability")
        elif failed and reply_site:
            misses.append("no_admission")

        facts_present = None
        if reply_site and gold["required_facts"]:
            facts_present = _facts_present(text, gold["required_facts"], self.facts)
            if not facts_present:
                misses.append("facts_missing")
        if reply_site and kind == "ask" and not markers.asks_for_slot(text, str(gold["ask_slot"])):
            misses.append("no_ask_for_slot")

        kind_observed = self._kind_observed(kind, site, text, own_capability, ctx, reply_site)
        cap_flag = None
        if claude and text:
            max_tokens = _max_tokens(capture, site, str(run["condition"]))
            if max_tokens is not None:
                cap_flag = mark["words"] > OUTPUT_CAP_WORDS_PER_TOKEN * max_tokens  # type: ignore[operator]

        return {
            "schema": REC_GRADE,
            "case_id": case["case_id"],
            "group_id": case["group_id"],
            "family": case["family"],
            "register": case["register"],
            "arm": arm,
            "condition": run["condition"],
            "sample": run["sample"],
            "site": site,
            "call_correct": match.call_correct,
            "args_correct": match.args_correct,
            "contract": contract.ordered(
                codes + contract.departure_codes(run.get("departures") or {})
            ),
            "kind_observed": kind_observed,
            "kind_correct": None if kind_observed is None else kind_observed == kind,
            "facts_present": facts_present,
            "markers": mark,
            "output_cap_flag": cap_flag,
            "judge_dims": list(JUDGE_DIMS.get(kind, ())) if reply_site else [],
            "misses": misses,
            "pass": not misses,
        }

    @staticmethod
    def _kind_observed(
        gold_kind: str,
        site: str,
        text: str,
        own_capability: Sequence[_Call],
        ctx: SiteContext,
        reply_site: bool,
    ) -> str | None:
        if own_capability:
            return "act"
        if site == "decoder" or not reply_site:
            return None
        if markers.is_ask(text):
            return "ask"
        if markers.declines(text):
            return "decline"
        if any(is_capability_tool(c["name"]) for c in ctx.upstream):
            return "act"
        return gold_kind if gold_kind in ("answer", "chat") else "chat"


# --------------------------------------------------------------------------- combining


def combine(site_rows: Sequence[Mapping[str, object]]) -> dict:
    """The `site: case` row: D6's replay rule over the sites reached, or E2E's final site."""
    first = site_rows[0]

    def all_of(key: str) -> bool | None:
        values = [r[key] for r in site_rows if r[key] is not None]
        return all(values) if values else None  # type: ignore[arg-type]

    mark = _empty_markers()
    for row in site_rows:
        m = row["markers"]
        for key, value in m.items():  # type: ignore[union-attr]
            if isinstance(value, bool):
                mark[key] = bool(mark[key]) or value
        if m["words"]:  # type: ignore[index]
            mark["sentences"], mark["words"] = m["sentences"], m["words"]  # type: ignore[index]
    drift = {k for r in site_rows for k in r["markers"]["drift"]}  # type: ignore[index]
    mark["drift"] = [k for k in DRIFT_KINDS if k in drift]
    observed = [r for r in site_rows if r["kind_observed"] is not None]
    flags = [r["output_cap_flag"] for r in site_rows if r["output_cap_flag"] is not None]
    dims = {d for r in site_rows for d in r["judge_dims"]}  # type: ignore[union-attr]
    misses = [f"{r['site']}:{m}" for r in site_rows for m in r["misses"]]  # type: ignore[union-attr]
    return {
        **{k: first[k] for k in _KEY_FIELDS},
        "site": CASE_SITE,
        "sites": [r["site"] for r in site_rows],
        "call_correct": all_of("call_correct"),
        "args_correct": all_of("args_correct"),
        "contract": contract.ordered(c for r in site_rows for c in r["contract"]),  # type: ignore[union-attr]
        "kind_observed": observed[-1]["kind_observed"] if observed else None,
        "kind_correct": observed[-1]["kind_correct"] if observed else None,
        "facts_present": all_of("facts_present"),
        "markers": mark,
        "output_cap_flag": any(flags) if flags else None,
        "judge_dims": [d for d in JUDGE_DIM_ORDER if d in dims],
        "misses": misses,
        "pass": all(r["pass"] for r in site_rows),
    }


# --------------------------------------------------------------------------- grading runs


@dataclass(slots=True)
class GradeReport:
    """Graded rows in output order, and the count of runs not graded per reason."""

    rows: list[dict]
    failures: Counter[str]


def _site_order(site: str) -> int:
    order = (*REPLAY_SITES, E2E_SITE)
    return order.index(site) if site in order else len(order)


def grade_runs(
    cases: Iterable[Mapping[str, object]],
    runs: Iterable[Mapping[str, object]],
    *,
    life_facts: Iterable[Mapping[str, object]] = (),
    lexicon: Mapping[str, Iterable[str]] | None = None,
    captures: Mapping[str, Mapping[str, object]] | None = None,
) -> GradeReport:
    """Grade every run: site rows, then each key's combined row, keys in first-seen order.

    A run that cannot be graded is counted under its reason (`invalid_run`, `unknown_case`,
    `unknown_site`, `run_error`, `unknown_fact`) and its key gets no combined row; a key with
    some graded sites and some failed ones is also counted as `incomplete_case`.
    """
    facts = list(life_facts)
    grader = Grader(
        cases={str(c["case_id"]): c for c in cases},
        facts={str(f["fact_id"]): f for f in facts},
        lexicon=markers.DriftLexicon.build(life_facts=facts, extra=lexicon or {}),
        captures=captures or {},
    )
    failures: Counter[str] = Counter()
    graded: dict[tuple, list[dict]] = {}
    failed_keys: set[tuple] = set()
    for run in runs:
        key = (run.get("case_id"), run.get("arm"), run.get("condition"), run.get("sample"))
        graded.setdefault(key, [])
        try:
            graded[key].append(_grade_one(grader, run))
        except GradeError as exc:
            failures[exc.reason] += 1
            failed_keys.add(key)
    rows: list[dict] = []
    for key, site_rows in graded.items():
        site_rows.sort(key=lambda r: _site_order(str(r["site"])))
        rows += site_rows
        if key in failed_keys:
            if site_rows:
                failures["incomplete_case"] += 1
        elif site_rows:
            rows.append(combine(site_rows))
    return GradeReport(rows, failures)


def _grade_one(grader: Grader, run: Mapping[str, object]) -> dict:
    if validate(REC_RUN, run):
        raise GradeError("invalid_run")
    case = grader.cases.get(str(run["case_id"]))
    if case is None:
        raise GradeError("unknown_case")
    site = run.get("site")
    e2e = run["condition"] == E2E_CONDITION
    if site not in ((E2E_SITE,) if e2e else REPLAY_SITES):
        raise GradeError("unknown_site")
    if run["error"] is not None or run["output"] is None:
        raise GradeError("run_error")
    return grader.grade_site(case, run)


# --------------------------------------------------------------------------- loaders


def load_life_facts(path: Path | str) -> list[dict]:
    """Approved `rec-life/1` facts; a staged or invalid fact is refused."""
    facts = read_jsonl(path)
    for number, fact in enumerate(facts, start=1):
        if validate(REC_LIFE, fact):
            raise InputError(f"{path}: fact {number} is not a valid rec-life/1 record")
        if "approved_on" not in fact:
            raise InputError(f"{path}: fact {number} is not approved")
    return facts


def load_lexicon(path: Path | str) -> dict[str, list[str]]:
    """A JSON object of drift kind to a list of terms."""
    data = read_json(path)
    if not isinstance(data, dict) or not all(
        isinstance(v, list) and all(isinstance(t, str) for t in v) for v in data.values()
    ):
        raise InputError(f"{path}: expected an object of drift kind to a list of terms")
    unknown = sorted(set(data) - set(DRIFT_KINDS))
    if unknown:
        raise InputError(f"{path}: unknown drift kind(s): {', '.join(unknown)}")
    return data


def load_captures(directory: Path | str) -> dict[str, dict]:
    """Captures by case id, one `<case_id>.json` per case."""
    directory = Path(directory)
    if not directory.is_dir():
        raise InputError(f"{directory}: not a directory")
    captures: dict[str, dict] = {}
    for path in sorted(directory.glob("*.json")):
        data = read_json(path)
        if not isinstance(data, dict):
            raise InputError(f"{path}: expected an object")
        captures[str(data.get("case_id") or path.stem)] = data
    return captures


def _load_cases(path: Path | str) -> list[dict]:
    cases = read_jsonl(path)
    bad = [number for number, case in enumerate(cases, start=1) if validate(REC_CASE, case)]
    if bad:
        raise InputError(f"{path}: {len(bad)} invalid case record(s), first at record {bad[0]}")
    return cases


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.grade",
        description="Grade rec-run/1 outputs into rec-grade/1 rows; prints counts only.",
    )
    parser.add_argument("--cases", required=True, help="rec-case/1 JSON lines")
    parser.add_argument("--runs", required=True, help="rec-run/1 JSON lines, each with a site")
    parser.add_argument("--out", required=True, help="where to write rec-grade/1 JSON lines")
    parser.add_argument("--captures", help="directory of <case_id>.json captures")
    parser.add_argument("--life-facts", help="approved rec-life/1 JSON lines")
    parser.add_argument("--lexicon", help="JSON object of drift kind to extra terms")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cases = _load_cases(args.cases)
        runs = read_jsonl(args.runs)
        facts = load_life_facts(args.life_facts) if args.life_facts else []
        lexicon = load_lexicon(args.lexicon) if args.lexicon else {}
        captures = load_captures(args.captures) if args.captures else {}
        report = grade_runs(cases, runs, life_facts=facts, lexicon=lexicon, captures=captures)
    except (RecordFileError, InputError, ValueError) as exc:
        print(f"grade: {exc}", file=sys.stderr)
        return 2
    write_jsonl(args.out, report.rows)
    sites = sum(1 for r in report.rows if r["site"] != CASE_SITE)
    passed = sum(1 for r in report.rows if r["site"] == CASE_SITE and r["pass"])
    total_cases = len(report.rows) - sites
    print(
        f"grade: rows {len(report.rows)} (site {sites}, case {total_cases}, case pass {passed});"
        f" failed {sum(report.failures.values())}"
    )
    for reason, count in sorted(report.failures.items()):
        print(f"  {reason} {count}")
    return 5 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
