"""Deterministic forced-reply markers for the naturalness eval (standard library only).

Every marker is a fixed, authored pattern, and callers report how many replies a marker hit,
never the text it matched, so a summary of real turns stays counts-only.

A marker is a symptom a reader would call forced or system-like in a spoken reply from a
person who knows you: narrating a lookup, pointing at a screen that is not there, talking
about being an AI or about the machinery, markdown in speech, a generic closing offer, a
scripted opener, emoji, a reply well past what the turn needed, or a tool call on a turn
that needs none. The judge model scores naturalness; these markers are the cheap,
repeatable floor under it.

Two rules keep the floor honest:
- A narration or architecture match is not forced when the user said its key word first
  in the conversation ("check your notes" makes "notes" fair to say back). Callers pass the
  user's words so far as `user_context`.
- `address` counts only the vocative "boss" ("thanks, boss"), not "your boss" or "the boss".
  `irish` counts Irish turns of phrase, and `opener` gives a reply's first two words so a
  caller can count openers repeated within a conversation. None of the three is a forced
  marker; each has its own bar.
"""

from __future__ import annotations

import math
import re

_I = re.IGNORECASE

NARRATION = re.compile(
    r"\baccording to (?:my|your|the) (?:notes?|records?|memory|vault|profile|files?|knowledge)"
    r"|\b(?:in|from) (?:my|your) (?:notes|records|vault|profile|files|knowledge graph)\b"
    r"|\bbased on (?:my|your|the) (?:notes?|records?|context|information|memory|vault|profile"
    r"|knowledge)"
    r"|\b(?:my|your|the) (?:notes|records|vault) (?:say|says|show|shows|mention|mentions"
    r"|indicate|indicates|suggest|suggests)\b"
    r"|\blet me (?:check|look (?:that|it) up|search|pull (?:that|it) up|find (?:that|it))\b"
    r"|\bi (?:checked|searched|looked through|looked in|pulled up)\b"
    r"|\b(?:retrieved|provided) (?:context|information|prose|notes)\b"
    r"|\bhere'?s what i found\b"
    r"|\bi (?:don'?t|do not) (?:see|have) (?:anything|any \w+) (?:in|on) (?:my|your|the) "
    r"(?:notes|records|memory|vault|files?)\b",
    _I,
)

ON_SCREEN = re.compile(r"\bon (?:the |your )?screen\b|\bon-screen\b", _I)

META_AI = re.compile(
    r"\bas an ai\b|\b(?:large )?language model\b|\bmy training(?: data)?\b"
    r"|\bi (?:don'?t|do not) have (?:personal )?(?:feelings|emotions|opinions|preferences"
    r"|a body|real-time)\b",
    _I,
)

ARCHITECTURE = re.compile(
    r"\b(?:knowledge graph|vault|sidecar|embeddings?|retrieval|retrieved|neo4j|llama|gemma"
    r"|whisper|chatterbox|pocket tts|tool call|query_vault|query_knowledge_graph"
    r"|system prompt|context window)\b",
    _I,
)

MARKDOWN = re.compile(
    r"\*\*|__|^#{1,6}\s|^\s*[-*•]\s+\S|^\s*\d+[.)]\s+\S|`|\[[^\]]+\]\([^)]+\)|https?://",
    _I | re.MULTILINE,
)

CLOSING_OFFER = re.compile(
    r"\blet me know if\b|\banything else\b|\bfeel free to\b|\bhappy to help\b"
    r"|\bhope (?:that|this) helps\b|\bif you need anything\b"
    r"|\bif you have any (?:other|more|further) questions\b",
    _I,
)

STOCK_OPENER = re.compile(
    r"^\W*(?:great question|good question|certainly|absolutely|sure thing|here'?s what i found"
    r"|one moment|working on it|i'?d be happy to|i'?m happy to help|as an ai)\b",
    _I,
)

_BOSS = re.compile(r"\bboss\b", _I)
_NOT_VOCATIVE_BEFORE = frozenset(
    {"your", "my", "the", "a", "his", "her", "their", "our", "new", "old", "big"}
)

# Words that are also ordinary English count only in their Irish use: "grand" and "so it is"
# closing a clause (not "grand total", "and so it is with"), "giving out" to or about someone
# (not "giving out samples"), "wee" outside "wee hours". "deadly" is left out: its ordinary
# sense is common in general-knowledge answers. "'tis" opens with an apostrophe, so it takes
# its own left edge rather than `\b`.
IRISH_PHRASE = re.compile(
    r"(?<![a-z'])'tis\b"
    r"|\b(?:grand(?=\s*(?:[.,!?;]|$|so\b))|so it is(?=\s*(?:[.!?]|$))|giving out (?:to|about)"
    r"|wee(?!\s+hours)|sure look|no bother|fair play|craic|ah sure|eejit|yer man|your man"
    r"|go way|god love (?:you|ya)|jaysus|feck)\b",
    _I,
)

# Pictographs, the miscellaneous symbols and dingbats blocks, and the mahjong to enclosed
# ideographic supplement blocks; written as escapes so the source holds no symbol itself.
EMOJI = re.compile(
    "[\U0001f300-\U0001faff\N{BLACK SUN WITH RAYS}-\N{DOUBLE CURLY LOOP}\U0001f000-\U0001f2ff]"
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z][a-z']+", _I)

VOICE_WORD_CAP = 70
"""A spoken reply longer than this many words is over length unless the turn sets `max_words`."""

SENTENCE_SLACK = 1
"""Sentences allowed past a turn's band before `over_length` fires: the splitter counts a
short tag ("Grand.") as a sentence, and one extra short sentence is not a forced reply."""

_EXEMPT_STOP = frozenset(
    {
        "that",
        "this",
        "with",
        "from",
        "your",
        "have",
        "what",
        "here",
        "based",
        "according",
        "anything",
        "something",
        "don't",
        "provided",
    }
)

FORCED_KEYS: tuple[str, ...] = (
    "narration",
    "on_screen",
    "meta_ai",
    "architecture",
    "markdown",
    "closing_offer",
    "stock_opener",
    "emoji",
    "over_length",
    "tool_on_no_tool",
)
"""The markers that make a reply count as forced. `address`, `irish` and `opener` are
reported on their own."""


def sentences(text: str) -> list[str]:
    """Split a reply into sentences on terminal punctuation followed by whitespace."""
    stripped = text.strip()
    if not stripped:
        return []
    return [part for part in _SENTENCE_END.split(stripped) if part.strip()]


def _user_words(user_context: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(user_context or "")}


def _unexempt(pattern: re.Pattern[str], text: str, said: set[str]) -> bool:
    """True when some match of `pattern` in `text` uses no key word the user said first.

    A match's key words are its words of four or more letters outside a small stoplist; a
    match is exempt when any of them is among the user's words so far.
    """
    for match in pattern.finditer(text):
        keys = {
            w.lower()
            for w in _WORD.findall(match.group(0))
            if len(w) >= 4 and w.lower() not in _EXEMPT_STOP
        }
        if not keys or not keys & said:
            return True
    return False


def address_count(text: str) -> int:
    """How many times the reply calls the user "boss" (vocative only)."""
    count = 0
    for match in _BOSS.finditer(text or ""):
        before = _WORD.findall(text[: match.start()])
        if before and before[-1].lower() in _NOT_VOCATIVE_BEFORE:
            continue
        count += 1
    return count


def irish_count(text: str) -> int:
    """How many Irish turns of phrase the reply uses."""
    return len(IRISH_PHRASE.findall(text or ""))


def opener(text: str) -> str:
    """The reply's first two words, lowercased, for counting repeated openers."""
    return " ".join(w.lower() for w in _WORD.findall(text or "")[:2])


def markers(
    reply: str,
    *,
    channel: str,
    max_sentences: int | None = None,
    max_words: int | None = None,
    allow_meta: bool = False,
    allow_arch: bool = False,
    tool_calls: int = 0,
    no_tool: bool = False,
    user_context: str = "",
) -> dict[str, int]:
    """Return each marker's hit (0 or 1) for one reply, plus `address` and `irish` counts.

    Args:
        reply: Everything the user heard or read for the turn, pre-tool text included.
        channel: `voice` or `text`. Markdown, length and screen talk are judged for voice
            only: a typed reply is read on a screen, so naming it there is not forced.
        max_sentences: The turn's sentence band for voice; None means 3. `over_length` fires
            past the band plus `SENTENCE_SLACK`.
        max_words: The turn's word cap for voice; None means `VOICE_WORD_CAP`.
        allow_meta: The turn asked about her nature, so AI talk is not forced.
        allow_arch: The turn asked about the machinery, so naming it is not forced.
        tool_calls: How many tool calls the turn made.
        no_tool: The turn needs no tool, so any tool call is forced.
        user_context: The user's words in the conversation so far, this turn included.
    """
    text = reply or ""
    parts = sentences(text)
    last = parts[-1] if parts else ""
    voice = channel == "voice"
    band = 3 if max_sentences is None else max_sentences
    cap = VOICE_WORD_CAP if max_words is None else max_words
    words = len(text.split())
    said = _user_words(user_context)
    hits = {
        "narration": int(_unexempt(NARRATION, text, said)),
        "on_screen": int(voice and bool(ON_SCREEN.search(text))),
        "meta_ai": int(bool(META_AI.search(text)) and not allow_meta),
        "architecture": int(_unexempt(ARCHITECTURE, text, said) and not allow_arch),
        "markdown": int(voice and bool(MARKDOWN.search(text))),
        "closing_offer": int(bool(CLOSING_OFFER.search(last))),
        "stock_opener": int(bool(STOCK_OPENER.search(text))),
        "emoji": int(bool(EMOJI.search(text))),
        "over_length": int(voice and (len(parts) > band + SENTENCE_SLACK or words > cap)),
        "tool_on_no_tool": int(no_tool and tool_calls > 0),
    }
    hits["forced"] = int(any(hits[key] for key in FORCED_KEYS))
    hits["address"] = address_count(text)
    hits["irish"] = irish_count(text)
    return hits


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile; None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil(pct / 100.0 * len(ordered))))
    return ordered[rank - 1]
