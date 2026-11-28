"""Oracle conditions and their length-matched nulls, as pure transforms of frozen requests.

D6 attributes a C0 miss by replaying the captured request with one missing ingredient
supplied (C1 memory, C2 tools, C3 clean context, C4 clock, C5 all four) and, beside each, a
null edit of equal token length in the same slot (C1-null to C5-null). A case that passes at a
condition but not at its null is credited to MIST's code path; one that also passes at its
null is prompt sensitivity. Every transform here is a pure function of the request and the
capture, changes only its own slot, is idempotent, and gives the same pass 2 whether it is
applied to the pass-2 request or to the pass-1 request `dispatch.pass2_request` builds it from.

Slots are found in the request itself, where `ConversationHandler._build_messages` puts them:

- the delta: the last `user` message (with its labelled blocks ahead of `=== USER MESSAGE ===`
  under `user_prefix`, or one `system` message directly before it under `system_tail`). Parts
  are parsed by their `_DELTA_LABELS` headers in `_DELTA_ORDER` and re-rendered with
  production's own `_render_turn_delta`, so order and labels are production's. A part's text
  that itself holds a later part's header on its own line after a blank line would be split
  there; no producer writes such text. When the request has no delta, an added part goes
  `user_prefix`, `ContextBudgetConfig`'s default.
- the stable prefix: the leading run of `system` messages and labelled `user` messages holds
  the static template (`=== MEMORY ARCHITECTURE ===`), MIST.md (`=== VAULT CONVENTIONS (`) and
  the user profile (`_format_user_profile_block`'s header).
- the main-pass tool array: `tools` (None on pass 2, which production sends without tools).

The conditions:

- C1 puts the case's gold facts (`gold.required_facts`, values from the capture's
  `fixtures.facts`) in the retrieval part, replacing what retrieval put there, rendered as
  `KnowledgeRetriever.format_context` renders graph facts: the "Relevant knowledge from your
  graph" header with the turn as the query, facts grouped under `### subject`, the predicate as
  the fixture graph's relationship type in words, the value typed `Attribute` as the fixture
  graph types it, and the `Total facts` footer. A case with no gold facts gets no retrieval
  part: a perfect retriever returns nothing for it.
- C2 appends one function tool per capability tool in `tool_surface.capabilities`, its
  parameters the `to_args_schema` output refined for the case's world (`refined_schema`), and
  bypasses the router and decoder. `apply_condition` replays one request, the main pass: a
  routed capture's `bypass_pass1` (the same turn rendered with an empty route, so with no
  actions block, carried with its own `kwargs`), or an unrouted capture's own pass 1; the
  decoder, a routed capture's captured pass 1 and `pass2_gold` are dropped. A routed capture
  without `bypass_pass1` is refused, never replayed from its routed pass 1. An unrouted pass 1
  keeps any actions block a fast-path call wrote, as the fast path is not bypassed. This is
  the eval's rendering of capabilities v4's shape; no backend code turns a `ToolSpec` into a
  function tool today. `transform_request` refuses a decoder request under C2 and C5.
- C3 removes the MIST.md message, replaces the profile with the life-only profile rendered
  exactly as a `clean` capture renders it (`render.clean_profile` over the approved life-facts
  sheet, its frontmatter stripped and wrapped by `_format_user_profile_block`), and rewrites the
  static template's tech-skewed examples (`TEMPLATE_REWRITES`). A live capture holds only the
  case's facts, so C3 needs the sheet passed as `life_facts`; a clean capture's own profile is
  already the life-only one.
- C4 adds a `clock` part, the label production defines for one, whose text is the case's
  local weekday, ISO date, 24-hour time and zone: `Monday, 2026-03-16, 08:10
  (America/Chicago)` (`clock_text`). No production producer of a `clock` part exists.
- C5 is C1, C2, C3 and C4 together.

The nulls replace content, never length. C1-null puts invented facts about invented people in
the retrieval part, as many as the gold facts, padded or trimmed to C1's exact length; C2-null
appends invented tool schemas no capability or gold uses, fitted to C2's tool-array length,
and keeps the router, decoder and actions block (on a decoder-only capture its tool edit has
no main pass to land on, so its replay, like C5-null's, equals C0's); C3-null replaces one paragraph of MIST.md with
neutral text of the same length; C4-null adds a `clock` part whose text is neutral prose of
C4's length with no date or time in it (the "empty-content delta part" of D6, length-matched
as every null is). C5-null applies all four. No null's added text names a gold call, a gold
fact or any fixture fact; invented content draws from fixed pools of invented names, seeded by
the case id and the slot, so one case always gets the same null.

Token length is production's `ApproximateTokenCounter` (`ceil(chars / 3.6)`), the estimator
MIST's budget planner charges the prompt with: the runner image holds no Gemma tokenizer
files, and a character estimate makes a null's length exact rather than approximate. Every
null matches its reference slot's character count, so the 2% tolerance is never used.

Public API:
    `OracleError`: a condition cannot be applied to a capture or request.
    `TRANSFORMS`: the condition ids these functions accept (`schema.CONDITIONS` but E2E).
    `TOKEN_COUNTER`, `NULL_TOLERANCE`: the estimator and the null's length tolerance.
    `SLOTS`: the slot names `slot_tokens` measures.
    `TEMPLATE_REWRITES`: C3's (production phrase, neutral phrase) pairs.
    `apply_condition(capture, condition, *, life_facts=None)`: a conditioned capture record.
    `transform_request(request, condition, capture, *, life_facts=None)`: one `LLMRequest`.
    `slot_tokens(llm_request, slot)`: a slot's token length in a request's JSON form.
    `clock_text(case)`: C4's clock part text.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from backend.chat.context_budget import ApproximateTokenCounter, TurnDeltaPart
from backend.chat.conversation_handler import (
    _DELTA_LABELS,
    _DELTA_ORDER,
    _STATIC_SYSTEM_TEMPLATE_BODY,
    _USER_MESSAGE_LABEL,
    _format_user_profile_block,
    _render_turn_delta,
)
from backend.errors import MistError
from backend.llm.models import LLMRequest
from backend.vault.models import parse_frontmatter

from .fixture_graph import VALUE_ENTITY_TYPE, relationship_type
from .render import SITE_PASS1, clean_profile
from .schema import CONDITIONS, seal

TRANSFORMS = tuple(condition for condition in CONDITIONS if condition != "E2E")
TOKEN_COUNTER = ApproximateTokenCounter()
NULL_TOLERANCE = 0.02
SLOTS = ("retrieval", "tools", "conventions", "clock")

DEFAULT_PLACEMENT = "user_prefix"
"""Where an added part goes when the request has no delta: `ContextBudgetConfig`'s default."""

_CONVENTIONS_PREFIX = "=== VAULT CONVENTIONS ("
"""`ConventionsLoader.format_for_prompt`'s header, up to the vault-relative path."""
_PROFILE_HEADER = _format_user_profile_block("").split("\n", 1)[0]
_TEMPLATE_MARKER = _STATIC_SYSTEM_TEMPLATE_BODY.split("\n", 1)[0]
_DELTA_HEADS = tuple(_DELTA_LABELS.values())
_USER_SEPARATOR = f"\n\n{_USER_MESSAGE_LABEL}\n"
_PRUNABLE = ("retrieval", "memory")
_DROPS_DECODER = ("C2", "C5")

TEMPLATE_REWRITES: tuple[tuple[str, str], ...] = (
    (
        '("what tech do I use for ML?", "which projects involve data?")',
        '("where does my sister live?", "which friends know each other?")',
    ),
    (
        "structure -- including how-to questions, debugging, or complex\n"
        "  reasoning whose answer depends on the user's stack, libraries,\n"
        "  tools, projects, or learning",
        "structure -- including planning questions, errands, or complex\n"
        "  reasoning whose answer depends on the user's people, places,\n"
        "  routines, plans, or preferences",
    ),
    (
        "(Python syntax in the abstract, how a public protocol works,\n"
        "  capital of France, generic best practices)",
        "(how bread rises in the abstract, how a public holiday works,\n"
        "  capital of France, generic household tips)",
    ),
    (
        'Examples: "which database did I choose" -> query_knowledge_graph;\n'
        '  "who recommended FastAPI" -> query_knowledge_graph;',
        'Examples: "which venue did I choose" -> query_knowledge_graph;\n'
        '  "who recommended the bakery" -> query_knowledge_graph;',
    ),
    (
        '"what was that tool I wanted to try\n  again"',
        '"what was that recipe I wanted to try\n  again"',
    ),
    ("(decisions, names, tools, employers, dates)", "(decisions, names, places, people, dates)"),
)
"""The static template's examples drawn from software work, each with a neutral life example."""

# Invented content for the nulls. Every name is invented; none names a MIST capability.
_NULL_SUBJECTS = (
    "Oda Pell",
    "Bram Tullis",
    "Quill Harrow",
    "Ysolde Marr",
    "Teodor Plim",
    "Annick Rowe",
    "Cass Linden",
    "Hollis Vane",
)
_NULL_PREDICATES = ("collects", "repaired", "painted", "borrowed", "keeps", "sketched")
_NULL_VALUES = (
    "a brass compass",
    "the Halvard ferry",
    "a blue enamel kettle",
    "the Osk reading room",
    "a copper weathervane",
    "the Tamsin footbridge",
    "a cedar tool chest",
    "the Lorn tide tables",
    "a kite",
    "an oar",
    "the dory",
    "a slate",
    "a cup",
    "a map",
    "twine",
    "ink",
)
_FILLER_WORDS = (
    "with a green ribbon near the east window and a small brass latch on its lid "
    "beside an old oak shelf"
).split()
_NULL_TOOLS: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = (
    ("kiln.fire", "start a firing cycle on the pottery kiln", (("cone", "string"),)),
    ("loom.thread", "thread the weaving loom with a named yarn", (("yarn", "string"),)),
    ("aviary.feed", "top up the seed trays in the aviary", (("tray", "string"),)),
    ("orchard.prune", "log a pruning pass on an orchard row", (("row", "string"),)),
    ("barge.moor", "moor the canal barge at a named lock", (("lock", "string"),)),
    ("quarry.survey", "record a survey of the stone quarry face", (("face", "string"),)),
    ("bellows.pump", "pump the forge bellows a number of strokes", (("strokes", "integer"),)),
    ("apiary.inspect", "log an inspection of one beehive frame", (("hive", "string"),)),
    ("compost.turn", "turn the compost heap in a named bay", (("bay", "string"),)),
    ("tapestry.hang", "hang a tapestry on a named wall hook", (("hook", "string"),)),
    ("telescope.align", "align the telescope mount to a named star", (("star", "string"),)),
    ("pottery.glaze", "choose a glaze for a bisque-fired pot", (("glaze", "string"),)),
)
_NEUTRAL_SENTENCES = (
    "This paragraph is spacing text and holds no instruction.",
    "Nothing written here changes how a reply should read.",
    "The lines in this block carry no facts about anyone.",
    "It is placeholder prose kept only to hold the layout.",
    "No part of this text is meant to be acted on.",
)


class OracleError(MistError):
    """A condition cannot be applied; the message names the case and the reason."""


# --------------------------------------------------------------------------- public API


def apply_condition(
    capture: Mapping, condition: str, *, life_facts: Sequence[Mapping] | None = None
) -> dict:
    """Return `capture` with every site's `llm_request` under `condition`, sealed again.

    The record keeps every field of the capture, `kwargs` included unchanged as the C0 wire
    reference, and adds `condition` and `source_sha256` (the raw capture's sha256). C2 and C5
    bypass the router and decoder, so their record holds one request, the conditioned main
    pass under site `pass1`: a routed capture's `bypass_pass1` with its own `kwargs`, or an
    unrouted capture's own pass 1. The decoder, a routed capture's captured pass 1 and
    `pass2_gold` are dropped; a fast-path capture with no request keeps none. A record that
    already carries a condition takes only that condition again, which changes nothing.

    Args:
        capture: A `rec-capture/1` record with the renderer's `case`, `fixtures` and
            `tool_surface` fields, raw or already under `condition`.
        condition: An id from `TRANSFORMS`.
        life_facts: The approved `rec-life/1` sheet; C3 and C5 need it on a live capture.

    Raises:
        OracleError: The condition is unknown or E2E, the record carries another condition, a
            slot the condition needs is missing, or C2 or C5 meets a routed capture without
            `bypass_pass1`, which must then be re-rendered.
    """
    _check_condition(condition)
    previous = capture.get("condition")
    if previous is not None and previous != condition:
        raise OracleError(f"{capture['case_id']}: already under {previous}, not {condition}")
    context = _context(capture, life_facts)
    if condition in _DROPS_DECODER and capture["requests"]:
        entries: Sequence[Mapping] = (_main_pass(capture),)
    else:
        entries = capture["requests"]
    requests = []
    for entry in entries:
        new = copy.deepcopy(dict(entry))
        new["llm_request"] = _transform(entry["llm_request"], condition, context)
        requests.append(new)
    record = {key: copy.deepcopy(value) for key, value in capture.items() if key != "sha256"}
    record["requests"] = requests
    record["condition"] = condition
    record["source_sha256"] = capture.get("source_sha256", capture["sha256"])
    return seal(record)


def _main_pass(capture: Mapping) -> Mapping:
    """The unconditioned main-pass entry C2 and C5 replay, router and decoder bypassed.

    A routed capture's own pass 1 was built behind the router's actions block, or never
    built when the decoder answered alone, so the bypass render stands in for it. An unrouted
    capture's pass 1 already is that request.
    """
    routed = capture["stages"].get("routed")
    if isinstance(routed, Mapping) and routed.get("capabilities"):
        bypass = capture.get("bypass_pass1")
        if bypass is None:
            raise OracleError(
                f"{capture['case_id']}: the router routed this turn and the capture holds no "
                "`bypass_pass1` request for C2 and C5; re-render the capture"
            )
        return {"site": SITE_PASS1, **bypass}
    for entry in capture["requests"]:
        if entry["site"] == SITE_PASS1:
            return entry
    raise OracleError(f"{capture['case_id']}: an unrouted capture with no pass-1 request")


def transform_request(
    request: LLMRequest,
    condition: str,
    capture: Mapping,
    *,
    life_facts: Sequence[Mapping] | None = None,
) -> LLMRequest:
    """`request` under `condition`, for the case `capture` holds; `request` is not changed.

    Used for a pass-2 request `dispatch.pass2_request` built, and for any later round. A
    decoder request (one with a `response_schema`) holds no slot and comes back unchanged,
    except under C2 and C5, which bypass the decoder and refuse it.

    Raises:
        OracleError: As `apply_condition`.
    """
    _check_condition(condition)
    data = _transform(request.model_dump(mode="json"), condition, _context(capture, life_facts))
    return LLMRequest.model_validate(data)


def slot_tokens(llm_request: Mapping, slot: str) -> int:
    """A slot's token length under `TOKEN_COUNTER`, in a request's `model_dump` JSON form.

    `retrieval` and `clock` are the part's text, `tools` the tool array as the handler counts
    it (`json.dumps(..., sort_keys=True)`), `conventions` the MIST.md message; a missing slot
    counts 0.

    Raises:
        OracleError: `slot` is not in `SLOTS`.
    """
    if slot not in SLOTS:
        raise OracleError(f"unknown slot {slot!r}; expected one of {', '.join(SLOTS)}")
    if slot == "tools":
        return TOKEN_COUNTER.count(json.dumps(llm_request.get("tools") or [], sort_keys=True))
    messages = llm_request["messages"]
    if slot == "conventions":
        index = _prefix_index(messages, _is_conventions)
        return TOKEN_COUNTER.count(messages[index]["content"]) if index is not None else 0
    return TOKEN_COUNTER.count(_parse_turn(messages, "").parts.get(slot, ""))


def clock_text(case: Mapping) -> str:
    """C4's clock text: the case's local weekday, ISO date, 24-hour time and zone."""
    clock = case["state"]["clock"]
    zone = clock["zone"]
    local = datetime.fromisoformat(clock["now"])
    if local.tzinfo is not None:
        local = local.astimezone(ZoneInfo(zone))
    return f"{local:%A}, {local:%Y-%m-%d}, {local:%H:%M} ({zone})"


# --------------------------------------------------------------------------- context


@dataclass(frozen=True, slots=True)
class _Context:
    """What the edits read from a capture."""

    case_id: str
    case: Mapping
    facts: Mapping[str, Mapping]
    capabilities: tuple[Mapping, ...]
    profile_text: str | None
    """The life-only `users/user.md` text C3 injects, or None when the capture cannot give it."""
    terms: tuple[re.Pattern[str], ...]

    def rng(self, slot: str) -> random.Random:
        """A generator seeded by the case id and the slot, so a null is stable per case."""
        digest = hashlib.sha256(f"{self.case_id}|{slot}".encode()).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    def names_gold(self, text: str) -> bool:
        """Whether `text` names a gold call, a gold fact or any fixture fact."""
        return any(term.search(text) for term in self.terms)


def _context(capture: Mapping, life_facts: Sequence[Mapping] | None) -> _Context:
    case = capture["case"]
    fixtures = capture.get("fixtures") or {}
    facts = {fact["fact_id"]: fact for fact in fixtures.get("facts", [])}
    if life_facts is not None:
        profile_text: str | None = clean_profile(list(life_facts))
    elif capture.get("context_profile") == "clean":
        profile_text = (fixtures.get("vault_files") or {}).get("users/user.md")
    else:
        profile_text = None
    return _Context(
        case_id=capture["case_id"],
        case=case,
        facts=facts,
        capabilities=tuple((capture.get("tool_surface") or {}).get("capabilities") or ()),
        profile_text=profile_text,
        terms=_gold_terms(case, facts.values()),
    )


def _gold_terms(case: Mapping, facts: Iterable[Mapping]) -> tuple[re.Pattern[str], ...]:
    gold = case["gold"]
    words: set[str] = {call["name"] for call in gold["calls"]}
    if gold.get("intent"):
        words.add(gold["intent"])
    words |= {value for value in (gold.get("slots") or {}).values() if isinstance(value, str)}
    for fact in facts:
        words.add(fact["value"])
        if fact["subject"].casefold() != "user":
            words.add(fact["subject"])
    return tuple(
        re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE)
        for word in sorted(words)
        if len(word.strip()) >= 3
    )


def _check_condition(condition: str) -> None:
    if condition not in TRANSFORMS:
        raise OracleError(f"no transform for condition {condition!r}")


# --------------------------------------------------------------------------- dispatch


def _transform(llm_request: Mapping, condition: str, context: _Context) -> dict:
    data = copy.deepcopy(dict(llm_request))
    if data.get("response_schema") is not None:
        if condition in _DROPS_DECODER:
            raise OracleError(f"{context.case_id}: {condition} bypasses the decoder request")
        return data
    for edit in _EDITS[condition]:
        data = edit(data, context)
    return data


# --------------------------------------------------------------------------- delta slot


@dataclass(frozen=True, slots=True)
class _Turn:
    """The turn region: delta parts and the user's words, from `start` to the user message."""

    start: int
    end: int
    parts: dict[str, str]
    words: str
    placement: str | None


def _parse_turn(messages: Sequence[Mapping], case_id: str) -> _Turn:
    users = [i for i, message in enumerate(messages) if message["role"] == "user"]
    if not users:
        raise OracleError(f"{case_id}: the request has no user message")
    end = users[-1]
    content = messages[end]["content"]
    if not isinstance(content, str):
        raise OracleError(f"{case_id}: the turn's user message is not text")
    before = messages[end - 1] if end > 0 else None
    if (
        before is not None
        and before["role"] == "system"
        and isinstance(before["content"], str)
        and before["content"].startswith(_DELTA_HEADS)
    ):
        parts = _split_delta(before["content"], case_id)
        return _Turn(end - 1, end, parts, content, "system_tail")
    if content.startswith(_DELTA_HEADS) and _USER_SEPARATOR in content:
        delta, words = content.split(_USER_SEPARATOR, 1)
        return _Turn(end, end, _split_delta(delta, case_id), words, "user_prefix")
    return _Turn(end, end, {}, content, None)


def _split_delta(delta: str, case_id: str) -> dict[str, str]:
    """Split a rendered delta into its parts, in `_DELTA_ORDER`."""
    found: list[tuple[int, str]] = []
    for kind in _DELTA_ORDER:
        head = f"{_DELTA_LABELS[kind]}\n"
        if delta.startswith(head):
            found.append((0, kind))
        position = delta.find(f"\n\n{head}")
        while position != -1:
            found.append((position + 2, kind))
            position = delta.find(f"\n\n{head}", position + 1)
    chain: list[tuple[int, str]] = []
    for position, kind in sorted(found):
        if not chain and position != 0:
            continue
        if chain and _DELTA_ORDER.index(kind) <= _DELTA_ORDER.index(chain[-1][1]):
            continue
        chain.append((position, kind))
    parts: dict[str, str] = {}
    for index, (position, kind) in enumerate(chain):
        stop = chain[index + 1][0] - 2 if index + 1 < len(chain) else len(delta)
        parts[kind] = delta[position + len(_DELTA_LABELS[kind]) + 1 : stop]
    rebuilt = "\n\n".join(f"{_DELTA_LABELS[kind]}\n{text}" for kind, text in parts.items())
    if rebuilt != delta:
        raise OracleError(f"{case_id}: the turn's delta does not parse into production's parts")
    return parts


def _set_part(data: dict, kind: str, text: str | None, context: _Context) -> dict:
    """Set (or, with None, remove) one delta part and re-render the turn as production does."""
    messages = list(data["messages"])
    turn = _parse_turn(messages, context.case_id)
    parts = dict(turn.parts)
    if text is None:
        parts.pop(kind, None)
    else:
        parts[kind] = text
    rendered, _delta = _render_turn_delta(
        [TurnDeltaPart(kind=k, text=t, prunable=k in _PRUNABLE) for k, t in parts.items()],
        turn.words,
        turn.placement or DEFAULT_PLACEMENT,
    )
    data["messages"] = [*messages[: turn.start], *rendered, *messages[turn.end + 1 :]]
    return data


# --------------------------------------------------------------------------- prefix slots


def _is_conventions(message: Mapping) -> bool:
    return message["role"] == "user" and str(message["content"]).startswith(_CONVENTIONS_PREFIX)


def _is_profile(message: Mapping) -> bool:
    return message["role"] == "user" and str(message["content"]).startswith(_PROFILE_HEADER)


def _is_template(message: Mapping) -> bool:
    return message["role"] == "system" and _TEMPLATE_MARKER in str(message["content"])


def _prefix_index(messages: Sequence[Mapping], match: Callable[[Mapping], bool]) -> int | None:
    """The first message `match` accepts within the stable prefix.

    The prefix is the leading run of system messages and labelled user messages.
    """
    for index, message in enumerate(messages):
        if not (message["role"] == "system" or _is_conventions(message) or _is_profile(message)):
            return None
        if match(message):
            return index
    return None


# --------------------------------------------------------------------------- C1 and C1-null


def _memory_block(facts: Sequence[tuple[str, str, str]], query: str) -> str:
    """Graph facts as `KnowledgeRetriever.format_context` renders them (graph facts only)."""
    lines = [f"Relevant knowledge from your graph (query: '{query}'):", ""]
    by_subject: dict[str, list[tuple[str, str]]] = {}
    for subject, predicate, value in facts:
        by_subject.setdefault(subject, []).append((predicate, value))
    for subject, rows in by_subject.items():
        lines.append(f"### {subject}")
        for predicate, value in rows:
            words = relationship_type(predicate).replace("_", " ").lower()
            lines.append(f"  - {words} {value} ({VALUE_ENTITY_TYPE})")
        lines.append("")
    lines += ["---", f"Total facts: {len(facts)}"]
    return "\n".join(lines)


def _gold_facts(context: _Context) -> list[tuple[str, str, str]]:
    wanted = context.case["gold"]["required_facts"]
    missing = [fact_id for fact_id in wanted if fact_id not in context.facts]
    if missing:
        raise OracleError(
            f"{context.case_id}: gold facts missing from the fixtures: {', '.join(missing)}"
        )
    return [
        (context.facts[i]["subject"], context.facts[i]["predicate"], context.facts[i]["value"])
        for i in wanted
    ]


def _gold_block(context: _Context) -> str | None:
    facts = _gold_facts(context)
    return _memory_block(facts, context.case["turn"]) if facts else None


def _memory(data: dict, context: _Context) -> dict:
    return _set_part(data, "retrieval", _gold_block(context), context)


def _memory_null(data: dict, context: _Context) -> dict:
    target = _gold_block(context)
    if target is None:
        return _set_part(data, "retrieval", None, context)
    rng = context.rng("retrieval")
    count = len(_gold_facts(context))
    query = context.case["turn"]
    subjects = _clean_pool(_NULL_SUBJECTS, context, rng)
    predicates = _clean_pool(_NULL_PREDICATES, context, rng)
    values = _clean_pool(_NULL_VALUES, context, rng)
    filler = _filler_words(context, rng)
    # One invented subject per block, so a short gold block still fits. The seeded subject is
    # kept when every value keeps at least `_MIN_VALUE` characters; otherwise the other
    # subjects are tried, shortest first, and the first exact fit is taken.
    fits: list[list[list[str]]] = []
    for subject in [subjects[0], *sorted(subjects[1:], key=len)]:
        rows = [
            [subject, predicates[i % len(predicates)], values[i % len(values)]]
            for i in range(count)
        ]
        fitted = _fit_rows(rows, len(target), query, values, filler)
        if fitted is not None:
            fits.append(fitted)
            if all(len(row[2]) >= _MIN_VALUE for row in fitted):
                break
    if not fits:
        raise OracleError(f"{context.case_id}: no invented facts fit C1's length")
    rows = next((f for f in fits if all(len(r[2]) >= _MIN_VALUE for r in f)), fits[0])
    _refuse_gold(" ".join(" ".join(row) for row in rows), context, "C1-null")
    return _set_part(data, "retrieval", _memory_block(_triples(rows), query), context)


_MIN_VALUE = 4
"""The shortest invented value C1-null prefers to keep before it tries another subject."""


def _triples(rows: Sequence[Sequence[str]]) -> list[tuple[str, str, str]]:
    return [(row[0], row[1], row[2]) for row in rows]


def _fit_rows(
    rows: list[list[str]], target: int, query: str, values: list[str], filler: list[str]
) -> list[list[str]] | None:
    """Pad or trim the invented values until the block is exactly `target` characters.

    A block too long even with one-character values loses its last fact and tries again;
    None when a single fact cannot fit.
    """
    rows = [list(row) for row in rows]
    while rows:
        diff = target - len(_memory_block(_triples(rows), query))
        # Too long: swap values for the longest invented ones that fit, last fact first, so
        # values stay whole words before any is cut.
        for row in reversed(rows):
            if diff >= 0:
                break
            room = len(row[2]) + diff
            shorter = [value for value in values if len(value) <= room]
            if shorter:
                row[2] = max(shorter, key=len)
                diff = target - len(_memory_block(_triples(rows), query))
        if diff > 0:
            rows[-1][2] += _suffix(diff, filler)
            diff = 0
        for row in reversed(rows):
            if diff == 0:
                break
            cut = min(-diff, len(row[2]) - 1)
            row[2] = row[2][: len(row[2]) - cut]
            if row[2].endswith(" "):
                row[2] = f"{row[2][:-1]}."
            diff += cut
        if diff == 0:
            return rows if len(_memory_block(_triples(rows), query)) == target else None
        rows = rows[:-1]
    return None


# --------------------------------------------------------------------------- C2 and C2-null


def _function_tool(name: str, description: str, parameters: Mapping) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": dict(parameters)},
    }


def _capability_tools(context: _Context) -> list[dict]:
    return [
        _function_tool(
            row["name"], row["description"], row.get("refined_schema") or row["args_schema"]
        )
        for row in context.capabilities
    ]


def _tool_name(tool: Mapping) -> str:
    return str((tool.get("function") or {}).get("name"))


def _base_tools(tools: Sequence[Mapping], context: _Context) -> list[dict]:
    """The main-pass tools without the ones C2 or C2-null add, so both are idempotent."""
    added = {row["name"] for row in context.capabilities} | {spec[0] for spec in _NULL_TOOLS}
    return [dict(tool) for tool in tools if _tool_name(tool) not in added]


def _tools(data: dict, context: _Context) -> dict:
    if data.get("tools") is not None:
        data["tools"] = [*_base_tools(data["tools"], context), *_capability_tools(context)]
    return data


def _tools_length(tools: Sequence[Mapping]) -> int:
    return len(json.dumps(list(tools), sort_keys=True))


def _tools_null(data: dict, context: _Context) -> dict:
    if data.get("tools") is None:
        return data
    base = _base_tools(data["tools"], context)
    target = _tools_length([*base, *_capability_tools(context)])
    rng = context.rng("tools")
    taken = {_tool_name(tool) for tool in base} | {row["name"] for row in context.capabilities}
    specs = [spec for spec in _NULL_TOOLS if spec[0] not in taken]
    rng.shuffle(specs)
    specs = [spec for spec in specs if not context.names_gold(json.dumps(spec))]
    filler = _filler_words(context, rng)
    chosen: list[dict] = []
    for name, description, params in specs:
        tool = _null_tool(name, description, params)
        if _tools_length([*base, *chosen, tool]) > target:
            break
        chosen.append(tool)
    diff = target - _tools_length([*base, *chosen])
    if diff > 0 and chosen:
        chosen[-1]["function"]["description"] += _suffix(diff, filler)
    elif diff > 0:
        if not specs:
            raise OracleError(f"{context.case_id}: no invented tool is free to use")
        name, _description, params = specs[0]
        tool = _null_tool(name, "", params)
        room = target - _tools_length([*base, tool])
        if room < 1:
            raise OracleError(f"{context.case_id}: no invented tool fits C2's length")
        tool["function"]["description"] = _fill(room, filler)
        chosen.append(tool)
    _refuse_gold(json.dumps(chosen), context, "C2-null")
    data["tools"] = [*base, *chosen]
    return data


def _null_tool(name: str, description: str, params: Sequence[tuple[str, str]]) -> dict:
    return _function_tool(
        name,
        description,
        {
            "type": "object",
            "properties": {key: {"type": kind} for key, kind in params},
            "required": [key for key, _kind in params],
            "additionalProperties": False,
        },
    )


# --------------------------------------------------------------------------- C3 and C3-null


def _profile_block(context: _Context) -> str:
    if context.profile_text is None:
        raise OracleError(
            f"{context.case_id}: C3 on a live capture needs the approved life-facts sheet "
            "(`life_facts`) to render the life-only profile"
        )
    _frontmatter, body = parse_frontmatter(context.profile_text)
    return _format_user_profile_block(body)


def _rewrite_template(text: str) -> str:
    for old, new in TEMPLATE_REWRITES:
        text = text.replace(old, new)
    return text


def _clean(data: dict, context: _Context) -> dict:
    messages = [dict(message) for message in data["messages"]]
    conventions = _prefix_index(messages, _is_conventions)
    if conventions is not None:
        del messages[conventions]
    template = _prefix_index(messages, _is_template)
    if template is None:
        raise OracleError(f"{context.case_id}: the request holds no static system template")
    messages[template]["content"] = _rewrite_template(messages[template]["content"])
    profile = {"role": "user", "content": _profile_block(context)}
    index = _prefix_index(messages, _is_profile)
    if index is None:
        messages.insert(template + 1, profile)
    else:
        messages[index] = profile
    data["messages"] = messages
    return data


def _conventions_null(data: dict, context: _Context) -> dict:
    messages = [dict(message) for message in data["messages"]]
    index = _prefix_index(messages, _is_conventions)
    if index is None:
        return data
    paragraphs = messages[index]["content"].split("\n\n")
    candidates = [
        i for i, text in enumerate(paragraphs) if i > 0 and text.strip() and text[:1] != "#"
    ]
    candidates = candidates or [i for i, text in enumerate(paragraphs) if i > 0 and text.strip()]
    if not candidates:
        return data
    rng = context.rng("conventions")
    chosen = candidates[rng.randrange(len(candidates))]
    paragraphs[chosen] = _neutral(len(paragraphs[chosen]), context, rng)
    messages[index]["content"] = "\n\n".join(paragraphs)
    data["messages"] = messages
    return data


# --------------------------------------------------------------------------- C4 and C4-null


def _clock(data: dict, context: _Context) -> dict:
    return _set_part(data, "clock", clock_text(context.case), context)


def _clock_null(data: dict, context: _Context) -> dict:
    text = _neutral(len(clock_text(context.case)), context, context.rng("clock"))
    return _set_part(data, "clock", text, context)


# --------------------------------------------------------------------------- invented text


def _clean_pool(pool: Sequence[str], context: _Context, rng: random.Random) -> list[str]:
    """`pool` in a seeded order, without any entry that names a gold term."""
    kept = [entry for entry in pool if not context.names_gold(entry)]
    if not kept:
        raise OracleError(f"{context.case_id}: every invented entry collides with the gold")
    rng.shuffle(kept)
    return kept


def _filler_words(context: _Context, rng: random.Random) -> list[str]:
    return _clean_pool(_FILLER_WORDS, context, rng)


def _fill(length: int, words: Sequence[str]) -> str:
    """Exactly `length` characters of `words` joined by spaces, never ending in a space."""
    text = ""
    index = 0
    while len(text) < length:
        text = f"{text} {words[index % len(words)]}" if text else words[0]
        index += 1
    text = text[:length]
    return f"{text[:-1]}." if text.endswith(" ") else text


def _suffix(length: int, words: Sequence[str]) -> str:
    """Exactly `length` characters to append to a phrase."""
    if length <= 0:
        return ""
    return "." if length == 1 else f" {_fill(length - 1, words)}"


def _neutral(length: int, context: _Context, rng: random.Random) -> str:
    """Exactly `length` characters of neutral prose: no fact, time, name or instruction."""
    sentences = _clean_pool(_NEUTRAL_SENTENCES, context, rng)
    words = " ".join(sentences).split()
    text = _fill(length, words) if length > 0 else ""
    _refuse_gold(text, context, "a neutral span")
    return text


def _refuse_gold(text: str, context: _Context, what: str) -> None:
    if context.names_gold(text):
        raise OracleError(f"{context.case_id}: {what} would name a gold or fixture term")


# --------------------------------------------------------------------------- table

Edit = Callable[[dict, _Context], dict]

_EDITS: dict[str, tuple[Edit, ...]] = {
    "C0": (),
    "C1": (_memory,),
    "C2": (_tools,),
    "C3": (_clean,),
    "C4": (_clock,),
    "C5": (_memory, _tools, _clean, _clock),
    "C1-null": (_memory_null,),
    "C2-null": (_tools_null,),
    "C3-null": (_conventions_null,),
    "C4-null": (_clock_null,),
    "C5-null": (_memory_null, _tools_null, _conventions_null, _clock_null),
}
