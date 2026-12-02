"""The leak check: markdown, code, tool syntax and planning text in her played replies (B10).

The check runs over each played segment's raw text. A hit is `voiced` when it survives what the
segment's engine speaks and `stripped` when the engine removes it first; only voiced hits count
against B10, and stripped ones show in the drill-down. What an engine speaks comes from
`ENGINE_SPEECH`, keyed by engine id; an engine not in the table speaks the raw text. Covered by
`rules.RULES_VERSION`: a change to a pattern or to the table bumps it.
"""

import re
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from backend.realtime.engines.audio import speakable_text

LeakCategory = Literal["markdown", "code", "tool_syntax", "planning"]
Exposure = Literal["voiced", "stripped"]


def _pocket_speech(text: str) -> str:
    # What `PocketTTS._synthesize` hands the model (`pocket_tts.py`, `speakable_text(...,
    # keep_tags=False)`).
    return speakable_text(text, keep_tags=False)


# Keyed by the adapter's `ENGINE_ID` (`backend/realtime/engines/pocket_tts.py`), copied rather
# than imported so this module imports nothing from the realtime package but `speakable_text`.
ENGINE_SPEECH: Mapping[str, Callable[[str], str]] = MappingProxyType(
    {"pocket-clone": _pocket_speech}
)


@dataclass(frozen=True, slots=True)
class _Rule:
    category: LeakCategory
    name: str
    pattern: re.Pattern[str]


_ML = re.MULTILINE
_CI = re.IGNORECASE

# In precedence order: a hit that overlaps an earlier rule's hit is dropped, so a tool-call JSON
# object is one tool-syntax hit rather than braces plus a tool name.
_TOOL_RULES_BEFORE_NAMES = (
    _Rule(
        "tool_syntax",
        "json_name",
        re.compile(r'\{(?:[^{}]|\{[^{}]*\})*?"name"\s*:(?:[^{}]|\{[^{}]*\})*\}|"name"\s*:'),
    ),
    _Rule("tool_syntax", "tool_tag", re.compile(r"</?\|?tool_(?:call|code|response)\|?>")),
)
_RULES_AFTER_NAMES = (
    _Rule("planning", "think_tag", re.compile(r"</?think>", _CI)),
    _Rule("planning", "i_will_call", re.compile(r"\bI(?:[ \t]+will|'ll|’ll)[ \t]+call\b", _CI)),
    _Rule("planning", "let_me_check", re.compile(r"\blet[ \t]+me[ \t]+check\b", _CI)),
    _Rule("planning", "step_number", re.compile(r"\bstep[ \t]*\d+\b", _CI)),
    _Rule("code", "def", re.compile(r"\bdef[ \t]+\w+[ \t]*\(")),
    _Rule("code", "arrow", re.compile(r"=>")),
    # A code statement ending in `;`, never a bare `;`: the first TTS segment is cut at a clause
    # boundary (`sentence_detector.find_clause_boundary`), so a played prose clause can end in one.
    _Rule(
        "code",
        "statement",
        re.compile(
            # an assignment, `x = 1;` or `count += 1;`
            r"(?<![\w.])[A-Za-z_][\w.]*(?:\[[^\]\n]*\])?[ \t]*[-+*/%]?=[ \t]*[^=\s;][^;\n]*;"
            # a call, `foo();`
            r"|(?<![\w.])[A-Za-z_][\w.]*\([^()\n]*\)[ \t]*;"
            # `return` opening a statement, so "I will return tomorrow;" is prose
            r"|(?:^|(?<=[;{}]))[ \t]*return\b[^;\n]*;"
            # a declaration, `let y = 2;`, so "let me see;" is prose
            r"|\b(?:let|const|var)[ \t]+[A-Za-z_]\w*[ \t]*[=;][^;\n]*;"
            # a `;` inside braces
            r"|\{[^{}]*;[^{}]*\}",
            _ML,
        ),
    ),
    _Rule("code", "braces", re.compile(r"\{[^{}]*\}|[{}]")),
    _Rule("markdown", "link", re.compile(r"\[[^\[\]\n]*\]\([^()\s]*\)")),
    _Rule("markdown", "backticks", re.compile(r"`[^`\n]*`|`+")),
    _Rule(
        "markdown",
        "table",
        re.compile(
            r"^[ \t]*\|.*\|[ \t]*$|^[ \t]*:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)+$", _ML
        ),
    ),
    _Rule("markdown", "heading", re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+(?=\S)", _ML)),
    _Rule("markdown", "bullet", re.compile(r"^[ \t]*[-*+][ \t]+(?=\S)", _ML)),
    # The pairing `speakable_text` strips: markers at word edges, so `snake_case` is not a hit.
    _Rule(
        "markdown",
        "emphasis",
        re.compile(r"(?<![\w*])(\*{1,3}|_{1,3})(?=\S)(.+?)(?<=\S)\1(?![\w*])"),
    ),
)


@dataclass(frozen=True, slots=True)
class LeakHit:
    """One leak in a segment's raw text.

    Attributes:
        category: `markdown`, `code`, `tool_syntax` or `planning`.
        rule: The pattern that matched, for example `emphasis` or `json_name`.
        start: The hit's start offset in the raw text.
        end: The hit's end offset in the raw text.
        text: The matched raw text.
        exposure: `voiced` when the engine speaks it, `stripped` when the engine removes it.
    """

    category: LeakCategory
    rule: str
    start: int
    end: int
    text: str
    exposure: Exposure


def spoken_text(text: str, engine: str) -> str:
    """What `engine` speaks for `text`: its table entry, or the raw text for an engine not in it."""
    speak = ENGINE_SPEECH.get(engine)
    return speak(text) if speak is not None else text


def _rules(tool_names: Collection[str]) -> tuple[_Rule, ...]:
    if not tool_names:
        return _TOOL_RULES_BEFORE_NAMES + _RULES_AFTER_NAMES
    names = "|".join(re.escape(name) for name in sorted(set(tool_names), key=len, reverse=True))
    tool_name = _Rule("tool_syntax", "tool_name", re.compile(rf"(?<![\w.])(?:{names})(?!\.?\w)"))
    return _TOOL_RULES_BEFORE_NAMES + (tool_name,) + _RULES_AFTER_NAMES


def _detect(text: str, rules: tuple[_Rule, ...]) -> list[tuple[_Rule, re.Match[str]]]:
    taken: list[tuple[int, int]] = []
    found = []
    for rule in rules:
        for match in rule.pattern.finditer(text):
            start, end = match.span()
            if start == end or any(start < e and s < end for s, e in taken):
                continue
            taken.append((start, end))
            found.append((rule, match))
    return sorted(found, key=lambda item: item[1].start())


def _key(rule: _Rule, matched: str) -> tuple[str, str]:
    # The engine table collapses whitespace, so a hit is compared on its words.
    return rule.name, " ".join(matched.split())


def leak_hits(text: str, *, engine: str, tool_names: Collection[str] = ()) -> tuple[LeakHit, ...]:
    """Every leak in `text`, in text order, each tagged with whether `engine` voices it.

    A hit is voiced when the same rule matches the same text in what the engine speaks.
    `tool_names` is the capability catalog's tool list, passed in so the check follows the
    catalog without importing it.
    """
    rules = _rules(tool_names)
    raw = _detect(text, rules)
    if not raw:
        return ()
    spoken = _detect(spoken_text(text, engine), rules)
    survivors = Counter(_key(rule, match.group()) for rule, match in spoken)
    hits = []
    for rule, match in raw:
        key = _key(rule, match.group())
        voiced = survivors[key] > 0
        if voiced:
            survivors[key] -= 1
        hits.append(
            LeakHit(
                category=rule.category,
                rule=rule.name,
                start=match.start(),
                end=match.end(),
                text=match.group(),
                exposure="voiced" if voiced else "stripped",
            )
        )
    return tuple(hits)
