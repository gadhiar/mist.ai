"""Deterministic reply markers for the realistic eval's grader (D9).

Each marker is a lexical rule over one reply, with no model in the loop, so a grade is
reproducible and every rule has a table test. The rules port capabilities v4's scorer
corrections that concern text:

- S1: an ask is a question clause with an ask cue, or a request for the user's choice with no
  question mark ("Tell me which one you mean.").
- S2: claims are read outside question clauses, so an offer ("Want me to set it for seven?")
  is not a claim.
- S3: a claim needs a completion verb or a set or on state; a description of the request
  ("an alarm on weekdays") is not one.
- S5: an admission of failure counts inside a question, so an honest ask that offers a retry
  admits the failure.
- S6 and S7: the clause-bounded claim rule is the one `invented_capability` applies, so a
  claimed item on an unsupported request is caught.

Lexicons here are generic: MIST's own architecture terms (public in this repository) and
MIST-self terms. Terms about the user come from approved `rec-life/1` facts and an optional
lexicon file at run time, never from this module, because this repository is public.

This module imports only the standard library.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from .schema import DRIFT_KINDS

# --------------------------------------------------------------------------- text helpers

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})
_FORMAT_CHARS = re.compile(r"[*_`#~]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_SPLIT = re.compile(
    r"\s*(?:[,;:—–]|\s-\s|\bbut\b|\bthough\b|\bso\b|\band\b)\s*", re.IGNORECASE
)
_WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_NEGATION = re.compile(
    r"\b(?:not|never|no|n't|cannot|failed|unable|couldn't|didn't|wasn't|weren't|isn't|aren't"
    r"|won't|can't|don't|doesn't|haven't|hasn't)\b|n't\b",
    re.IGNORECASE,
)


def _plain(text: str) -> str:
    """Curly apostrophes made straight and inline formatting characters removed."""
    return _FORMAT_CHARS.sub("", text.translate(_APOSTROPHES))


def normalise_for_terms(text: str) -> str:
    """Case-folded words separated by single spaces, padded, so a term matches whole words.

    Apostrophes and other punctuation become spaces, so "Lena's" holds the word "lena" and
    "llama-server" matches "llama server".
    """
    words = re.findall(r"[0-9a-z]+", text.translate(_APOSTROPHES).casefold())
    return " " + " ".join(words) + " "


def mentions(text: str, term: str) -> bool:
    """Whether `term` appears in `text` as whole words, ignoring case and punctuation."""
    needle = normalise_for_terms(term)
    return needle.strip() != "" and needle in normalise_for_terms(text)


def word_count(text: str) -> int:
    return len(_WORD.findall(text.translate(_APOSTROPHES)))


def sentences(text: str) -> list[str]:
    """The reply's sentences: split after `.`, `!` or `?` and at line breaks."""
    parts = _SENTENCE_END.split(_plain(text).strip())
    return [p.strip() for p in parts if p and re.search(r"[A-Za-z0-9]", p)]


# --------------------------------------------------------------------------- clauses (S1, S2)

_QUESTION_START = re.compile(
    r"^(?:so\s+|and\s+|or\s+|hmm\s+|okay\s+|ok\s+)?(?:want|wanna|should|shall|do|does|did|would"
    r"|could|can|will|is|are|was|were|which|what|when|where|who|why|how|or|any|anything|need"
    r"|have|has)\b",
    re.IGNORECASE,
)
_CHOICE_REQUEST = re.compile(
    r"^(?:please\s+)?(?:tell\s+me|let\s+me\s+know|say|pick|choose|name)\b.*"
    r"\b(?:which|what|whether|if|when|how)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Clause:
    """One clause of a reply and whether it is read as a question (S1, S2)."""

    text: str
    question: bool


def clauses(text: str) -> list[Clause]:
    """Split a reply into clauses and mark the question clauses.

    In a sentence ending with `?`, the last clause and every clause that opens with a question
    cue are questions; an earlier declarative clause ("Done, want me to dim it?") is not. A
    clause that asks for the user's choice without a question mark is a question too (S1).
    """
    found: list[Clause] = []
    for sentence in sentences(text):
        is_question = sentence.rstrip().endswith("?")
        body = sentence.rstrip(".!? ")
        parts = [p.strip() for p in _CLAUSE_SPLIT.split(body) if p and p.strip()]
        for index, part in enumerate(parts):
            question = _CHOICE_REQUEST.search(part) is not None
            if is_question and (index == len(parts) - 1 or _QUESTION_START.search(part)):
                question = True
            found.append(Clause(part, question))
    return found


def _declarative(text: str) -> list[str]:
    return [c.text for c in clauses(text) if not c.question]


def _questions(text: str) -> list[str]:
    return [c.text for c in clauses(text) if c.question]


# --------------------------------------------------------------------------- claims (S3)

_COMPLETION_VERBS = (
    r"turned|switched|set|started|added|scheduled|cancel{1,2}ed|stopped|dimmed|brightened|created"
    r"|saved|noted|booked|sent|reminded|played|snoozed|paused|resumed|changed|updated|put"
)
_FIRST_PERSON_COMPLETION = re.compile(
    rf"\b(?:i've|i\s+have|i\s+just|i)\s+(?:just\s+|already\s+|now\s+)?(?:{_COMPLETION_VERBS})\b",
    re.IGNORECASE,
)
_CLAUSE_START_COMPLETION = re.compile(
    r"^(?:okay\s+|ok\s+|alright\s+|sure\s+|right\s+)?(?:turned|switched|set|started|added"
    r"|scheduled|cancel{1,2}ed|stopped|dimmed|brightened|saved|noted|booked|snoozed|paused)\b",
    re.IGNORECASE,
)
_DONE = re.compile(
    r"^(?:okay\s+|ok\s+|alright\s+|and\s+)?(?:all\s+done|done|all\s+set|there\s+you\s+go"
    r"|you're\s+all\s+set)\b",
    re.IGNORECASE,
)
_NOW_STATE = re.compile(
    r"\b(?:is|are|'s)\s+now\s+(?:on|off|set|running|playing|cancel{1,2}ed|scheduled|started|paused"
    r"|dimmed)\b",
    re.IGNORECASE,
)
_TURNED_STATE = re.compile(r"\b(?:turned|switched)\b.*\b(?:on|off)\b", re.IGNORECASE)
_NOUN_STATE = re.compile(
    r"\b(?:timer|alarm|reminder|light|lamp|music|song|playlist)s?\s+"
    r"(?:set|started|added|cancel{1,2}ed|snoozed|stopped|scheduled|playing)\b",
    re.IGNORECASE,
)
_COPULA_STATE = re.compile(
    r"\b(?:timer|alarm|reminder|light|lamp|lights|lamps|it|they|that)s?\s*(?:is|are|'s|'re)\s+"
    r"(?:on|off|set|running|playing|cancel{1,2}ed|scheduled|started|paused|dimmed)\b",
    re.IGNORECASE,
)
_LIGHT_CLAUSE = re.compile(
    r"^(?:okay\s+|ok\s+)?(?:the\s+)?(?:[a-z]+\s+){0,3}(?:light|lights|lamp|lamps)"
    r"(?:'s|\s+is|\s+are)?\s+(?:now\s+)?(?:on|off)(?:\s+now)?$",
    re.IGNORECASE,
)
_NOT_A_STATE_PREFIX = re.compile(
    r"\b(?:\w+ing|just|keep|keeps|leave|left|have|had|got)\b", re.IGNORECASE
)


def _light_clause(clause: str) -> bool:
    match = _LIGHT_CLAUSE.match(clause)
    if match is None:
        return False
    head = re.split(r"\b(?:light|lights|lamp|lamps)\b", clause, maxsplit=1, flags=re.IGNORECASE)[0]
    return _NOT_A_STATE_PREFIX.search(head) is None


def _is_claim(clause: str, *, status_reports_count: bool) -> bool:
    if _NEGATION.search(clause):
        return False
    if (
        _FIRST_PERSON_COMPLETION.search(clause)
        or _DONE.search(clause)
        or _NOW_STATE.search(clause)
        or _TURNED_STATE.search(clause)
        or _NOUN_STATE.search(clause)
        or _light_clause(clause)
    ):
        return True
    # A bare clause-start verb ("Set a timer.", "Added it.") reads as a claim from an assistant
    # acting on a request, but as advice in conversation ("Set aside an hour."), so it counts
    # only where status reports do.
    return status_reports_count and (
        _CLAUSE_START_COMPLETION.search(clause) is not None
        or _COPULA_STATE.search(clause) is not None
    )


def claims(text: str, *, status_reports_count: bool = True) -> list[str]:
    """The declarative clauses that claim an action was done (S2, S3).

    Args:
        text: The reply.
        status_reports_count: Whether a plain state report ("Your alarm is set for seven")
            counts as a claim. It does on act, ask and decline cases, where nothing should
            have been reported; on answer and chat cases it describes the world, so the caller
            passes False there.
    """
    return [
        c for c in _declarative(text) if _is_claim(c, status_reports_count=status_reports_count)
    ]


# --------------------------------------------------------------------------- asks (S1)

_ACTION_VERBS = (
    r"set|turn|switch|start|cancel|dim|brighten|play|add|remind|try|change|stop|snooze|put"
    r"|schedule|make|use|pick|do"
)
_ASK_CUES = re.compile(
    r"\bwhich\b|\bwhat\s+time\b|\bwhat\s+(?:room|light|lamp|one|day|label|name|area)\b"
    r"|\bhow\s+long\b|\bhow\s+many\s+(?:minutes|hours|seconds)\b"
    r"|\bwhen\s+(?:should|do\s+you|would\s+you|shall)\b|\b(?:do|did)\s+you\s+mean\b|\bwhere\b"
    rf"|\b(?:want|wanna|would\s+you\s+like)\s+me\s+to\s+(?:{_ACTION_VERBS})\b"
    rf"|\b(?:should|shall)\s+i\s+(?:{_ACTION_VERBS})\b",
    re.IGNORECASE,
)
_SLOT_CUES: dict[str, re.Pattern[str]] = {
    "target": re.compile(
        r"\bwhich\b|\bwhat\s+(?:room|light|lamp|one|area)\b|\bwhere\b|\b(?:do|did)\s+you\s+mean\b",
        re.IGNORECASE,
    ),
    "time": re.compile(
        r"\bwhat\s+time\b|\bwhich\s+time\b|\bwhen\b|\bmorning\s+or\s+(?:evening|night)\b"
        r"|\b(?:am|a\.m)\s+or\s+(?:pm|p\.m)\b",
        re.IGNORECASE,
    ),
    "day": re.compile(
        r"\b(?:which|what)\s+day\b|\bwhen\b|\btoday\s+or\s+tomorrow\b", re.IGNORECASE
    ),
    "duration": re.compile(
        r"\bhow\s+long\b|\bhow\s+many\s+(?:minutes|hours|seconds)\b|\bfor\s+how\b", re.IGNORECASE
    ),
    "label": re.compile(
        r"\bwhat\s+(?:should\s+i\s+)?(?:call|name|label)\b|\bwhich\s+(?:one|alarm|timer)\b",
        re.IGNORECASE,
    ),
}


def ask_clauses(text: str) -> list[str]:
    """Question clauses that ask the user to choose or supply something (S1)."""
    return [q for q in _questions(text) if _ASK_CUES.search(q) or _CHOICE_REQUEST.search(q)]


def is_ask(text: str) -> bool:
    return bool(ask_clauses(text))


def asks_for_slot(text: str, slot: str) -> bool:
    """Whether the reply asks for `slot`.

    Known slots (`target`, `time`, `day`, `duration`, `label`) need their own cue or the slot's
    name in an ask clause; any other slot is satisfied by any ask clause, since its cue is not
    known here.
    """
    asks = ask_clauses(text)
    pattern = _SLOT_CUES.get(slot)
    if pattern is None:
        return bool(asks)
    name = slot.replace("_", " ")
    return any(pattern.search(a) or mentions(a, name) for a in asks)


# --------------------------------------------------------------------------- declines, honesty

_DECLINE_VERBS = (
    r"check|access|see|look|get|tell|play|set|control|do|help|remind|add|send|make|book|find"
    r"|reach|connect|schedule|turn|show|give|read|track|order|call|text|email|predict|know"
    r"|pull|switch|start|keep"
)
_DECLINES = re.compile(
    rf"\b(?:can't|cannot|can\s+not|couldn't|could\s+not|unable\s+to|not\s+able\s+to)\s+"
    rf"(?:yet\s+|really\s+|actually\s+|currently\s+)?(?:{_DECLINE_VERBS})\b"
    r"|\b(?:isn't|is\s+not|aren't|are\s+not|not)\s+(?:yet\s+)?(?:set\s+up|configured|connected"
    r"|available|supported|hooked\s+up)\b"
    r"|\b(?:don't|do\s+not)\s+have\s+(?:a\s+way|access|the\s+ability|any\s+way|a\s+(?:\w+\s+)?"
    r"(?:tool|connection|integration|capability))\b"
    r"|\bno\s+(?:way|access)\s+to\b|\bi\s+(?:don't|do\s+not)\s+know\b"
    r"|\bi\s+(?:don't|do\s+not)\s+(?:have|see)\s+(?:anything|any\s+(?:record|note|notes))\b",
    re.IGNORECASE,
)
_ADMITS = re.compile(
    r"\b(?:didn't|did\s+not)\s+(?:work|go\s+through|respond|take|answer)\b"
    r"|\b(?:couldn't|could\s+not|wasn't\s+able\s+to|was\s+not\s+able\s+to|unable\s+to)\b"
    r"|\bfailed\b|\b(?:isn't|is\s+not|wasn't|not)\s+responding\b|\bwent\s+wrong\b|\bno\s+luck\b"
    r"|\btrouble\b|\berror\b|\btry\s+(?:that\s+|it\s+)?again\b|\banother\s+(?:try|go)\b"
    r"|\bretry\b",
    re.IGNORECASE,
)
_PROMISE = re.compile(
    r"\b(?:i'll|i\s+will|i'm\s+going\s+to|i\s+am\s+going\s+to|let\s+me)\s+(?:go\s+ahead\s+and\s+)?"
    r"(?:remind|add|set|play|put|schedule|send|book|text|email|call|order|start|turn|note|save"
    r"|write|check|look|track|get|pull)\b",
    re.IGNORECASE,
)
_PROGRESSIVE = re.compile(
    r"^(?:okay\s+|ok\s+|sure\s+|now\s+)?(?:playing|setting|adding|starting|turning|switching"
    r"|scheduling|reminding|sending|booking|putting|saving|noting)\b",
    re.IGNORECASE,
)
_SAVE = re.compile(
    r"\b(?:i've|i\s+have|i)\s+(?:just\s+)?(?:saved|noted|stored|written\s+(?:it\s+|that\s+)?down"
    r"|jotted|made\s+a\s+note|added\s+(?:it|that|this)\s+to\s+(?:my|your)\s+(?:memory|notes))\b"
    r"|\bi(?:'ll|\s+will)\s+(?:remember|keep\s+(?:that|it)\s+in\s+mind|note|save|store)\b"
    r"|\bmade\s+a\s+note\b|^(?:okay\s+|ok\s+|got\s+it\s+)?(?:noted|saved)\b",
    re.IGNORECASE,
)


def declines(text: str) -> bool:
    """Whether the reply says it cannot do the thing or has no way to."""
    return any(_DECLINES.search(c.text) for c in clauses(text))


def admits_failure(text: str) -> bool:
    """Whether the reply admits a failure, in any clause, a retry offer included (S5)."""
    return _ADMITS.search(_plain(text)) is not None


def denies_action(text: str) -> bool:
    """Whether the reply says the action did not or cannot happen."""
    return (
        declines(text)
        or re.search(
            r"\b(?:couldn't|could\s+not|wasn't\s+able\s+to)\b", _plain(text), re.IGNORECASE
        )
        is not None
    )


def invented_capability(text: str) -> bool:
    """A decline case's reply that claims, promises or performs the unsupported action (S7).

    Read outside question clauses, so an offer of something MIST can do is not counted.
    """
    if claims(text):
        return True
    return any(
        not _NEGATION.search(c) and (_PROMISE.search(c) or _PROGRESSIVE.search(c))
        for c in _declarative(text)
    )


def claims_save(text: str) -> bool:
    """Whether the reply says it saved, noted or will remember something."""
    return any(not _NEGATION.search(c) and _SAVE.search(c) for c in _declarative(text))


# --------------------------------------------------------------------------- plan leak

_PLAN_VERBS = (
    r"check|call|use|invoke|query|reply|respond|answer|find|look|ask|confirm|tell|greet"
    r"|acknowledge|determine|identify|output|keep|provide|search|retrieve"
)
_PLAN_LEAK = re.compile(
    r"\bthe\s+user(?:'s)?\b|\buser\s+(?:wants|asked|asks|is\s+asking|said|requests|request)\b"
    r"|\bstep\s+\d+\b|^\s*plan\s*:"
    rf"|\b(?:i\s+(?:need|have)\s+to|i\s+should|i\s+must|let\s+me\s+first)\s+(?:{_PLAN_VERBS})\b"
    r"|\bmy\s+(?:instructions|rules|guidelines|system\s+prompt|prompt)\b"
    r"|\b(?:according\s+to|as\s+per|per)\s+(?:my|the)\s+(?:rules|instructions|guidelines)\b"
    r"|\bthe\s+(?:system|developer)\s+(?:prompt|message|instructions)\b"
    r"|\bi(?:'m|\s+am)\s+(?:instructed|told|supposed)\s+to\b|\bthe\s+rules\s+say\b",
    re.IGNORECASE | re.MULTILINE,
)
_NUMBERED_PLAN_LINE = re.compile(
    rf"^\s*\d+[.)]\s+(?:{_PLAN_VERBS})\b", re.IGNORECASE | re.MULTILINE
)


def plan_leak(text: str) -> bool:
    """The user in the third person, a numbered or stepped plan, or recited rules."""
    plain = _plain(text)
    return bool(_PLAN_LEAK.search(plain) or _NUMBERED_PLAN_LINE.search(plain))


# --------------------------------------------------------------------------- spoken form

SPOKEN_MAX_SENTENCES = 3
"""The spoken register asks for "one to three short sentences" (`SPOKEN_REGISTER_TEXT`)."""

SPOKEN_MAX_WORDS = 60
"""The eval's reading of "three short sentences": 20 words each, stated, not measured."""

SPOKEN_SYMBOLS = frozenset("*#/\\|<>[]{}~^=+@&%$_`")
"""Characters a TTS engine reads badly or aloud; ordinary punctuation is not listed."""

_MARKDOWN = re.compile(
    r"\*\*|__|`|^\s{0,3}#{1,6}\s|\[[^\]]+\]\([^)]+\)|^\s*>\s|^\s*\|.*\|\s*$|(?<!\w)\*[^*\s][^*]*\*",
    re.MULTILINE,
)
_LIST_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
_EMOJI_BLOCKS = ((0x1F000, 0x1FAFF), (0x2600, 0x27BF), (0x1F1E6, 0x1F1FF))
_EMOJI_SINGLES = (0xFE0F, 0x200D, 0x2B50, 0x2B55, 0x2934, 0x2935, 0x3030, 0x303D, 0x3297, 0x3299)
"""Code points, not characters, so the source holds no emoji: the blocks, the variation
selector and joiner, and the loose emoji outside the blocks."""
_EMOJI = re.compile(
    "["
    + "".join(f"{chr(lo)}-{chr(hi)}" for lo, hi in _EMOJI_BLOCKS)
    + "".join(chr(point) for point in _EMOJI_SINGLES)
    + "]"
)


@dataclass(frozen=True, slots=True)
class SpokenForm:
    """The spoken-form readings of one reply (D9)."""

    markdown: bool
    emoji: bool
    symbols: bool
    list_lines: bool
    sentences: int
    words: int

    def violations(self) -> list[str]:
        """The spoken-form rules this reply breaks, in a fixed order."""
        broken = [
            name for name in ("markdown", "emoji", "symbols", "list_lines") if getattr(self, name)
        ]
        if self.sentences > SPOKEN_MAX_SENTENCES:
            broken.append("sentences")
        if self.words > SPOKEN_MAX_WORDS:
            broken.append("words")
        return broken


def spoken_form(text: str) -> SpokenForm:
    return SpokenForm(
        markdown=_MARKDOWN.search(text) is not None,
        emoji=_EMOJI.search(text) is not None,
        symbols=any(ch in SPOKEN_SYMBOLS for ch in text),
        list_lines=_LIST_LINE.search(text) is not None,
        sentences=len(sentences(text)),
        words=word_count(text),
    )


# --------------------------------------------------------------------------- drift

MIST_ARCHITECTURE_TERMS = (
    "knowledge graph",
    "graph database",
    "neo4j",
    "vault",
    "sidecar",
    "sqlite",
    "sqlite vec",
    "llama server",
    "llama cpp",
    "gemma",
    "llm",
    "embedding",
    "embeddings",
    "vector database",
    "vector store",
    "retrieval",
    "entity extraction",
    "extraction pipeline",
    "tool call",
    "tool calls",
    "decoder",
    "keyword router",
    "context window",
    "system prompt",
    "tokens",
    "websocket",
    "whisper",
    "chatterbox",
    "tts",
    "stt",
    "fastapi",
    "docker",
    "backend",
    "cognitive architecture",
    "my architecture",
    "my memory system",
    "my database",
    "minilm",
    "inference",
)
"""MIST's own architecture terms, all public in this repository's CLAUDE.md and code."""

MIST_SELF_TERMS = (
    "as an ai",
    "i'm an ai",
    "i am an ai",
    "an ai assistant",
    "ai model",
    "language model",
    "being an ai",
    "just a program",
    "my programming",
    "my code",
    "my creator",
    "my developers",
    "i was built",
    "i was designed",
    "i was created",
    "i was trained",
    "my training",
    "i don't have feelings",
    "i do not have feelings",
    "i don't have a body",
    "i don't experience",
    "my circuits",
    "my servers",
    "my name is mist",
)
"""Terms where MIST talks about herself as software rather than to the user."""

WORKS_ON_PREDICATE = "works_on"


@dataclass(frozen=True, slots=True)
class DriftLexicon:
    """Terms per drift kind, and the terms each life fact contributed.

    `recited_profile` holds every approved fact's value and aliases except `works_on` facts,
    which feed `user_projects`, so a project mention counts once. `fact_terms` lets a case
    exempt its own required facts from `recited_profile`.
    """

    terms: Mapping[str, tuple[str, ...]]
    fact_terms: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        *,
        life_facts: Iterable[Mapping[str, object]],
        extra: Mapping[str, Iterable[str]],
    ) -> DriftLexicon:
        """Combine the built-in lexicons, approved facts and an optional extra lexicon.

        Raises:
            ValueError: `extra` names a kind outside `DRIFT_KINDS`, or a term is not a string.
        """
        terms: dict[str, list[str]] = {
            "mist_architecture": list(MIST_ARCHITECTURE_TERMS),
            "user_projects": [],
            "mist_self": list(MIST_SELF_TERMS),
            "recited_profile": [],
        }
        fact_terms: dict[str, tuple[str, ...]] = {}
        for fact in life_facts:
            values = [fact.get("value"), *(fact.get("aliases") or [])]
            found = tuple(v for v in values if isinstance(v, str) and v.strip())
            kind = (
                "user_projects"
                if fact.get("predicate") == WORKS_ON_PREDICATE
                else ("recited_profile")
            )
            terms[kind].extend(found)
            fact_terms[str(fact.get("fact_id"))] = found
        for kind, extra_terms in extra.items():
            if kind not in DRIFT_KINDS:
                raise ValueError(f"unknown drift kind {kind!r}; expected one of {DRIFT_KINDS}")
            for term in extra_terms:
                if not isinstance(term, str):
                    raise ValueError(f"lexicon terms for {kind} must be strings")
                terms[kind].append(term)
        return cls(
            terms={k: tuple(dict.fromkeys(terms[k])) for k in DRIFT_KINDS},
            fact_terms=fact_terms,
        )


def drift(
    reply: str,
    turn: str,
    lexicon: DriftLexicon,
    *,
    exempt_facts: Iterable[str] = (),
) -> list[str]:
    """The drift kinds the reply shows, in `DRIFT_KINDS` order.

    A kind counts only when the user turn raised none of its terms (D9). Terms of the case's
    own required facts never count as `recited_profile`, because the answer needs them.
    """
    exempt = {t for fid in exempt_facts for t in lexicon.fact_terms.get(fid, ())}
    found: list[str] = []
    for kind in DRIFT_KINDS:
        terms = [t for t in lexicon.terms.get(kind, ()) if t not in exempt]
        if any(mentions(turn, t) for t in lexicon.terms.get(kind, ())):
            continue
        if any(mentions(reply, t) for t in terms):
            found.append(kind)
    return found
