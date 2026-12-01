"""The capability tools the main chat pass offers, under a resident token budget.

Each registered `ToolSpec` becomes a native function schema (`schema.to_function_schema`) after
its capability's `refine_schema` adds live text. The tools array is part of the cached prompt
prefix, so the surface changes only when a refined schema does: every `surface()` call re-runs
the refinements and hashes them, and residency and the surface object are rebuilt only when
that hash changes.

Residency charges each capability its static schema tokens plus its `refine_allowance_tokens`,
the worst case its refinement may reach, so a new light or endpoint never moves a tool on or
off the surface. Past the budget, the tools that are not resident are listed in a discovery
index for the static prompt and reached through two meta-tools, `find_tools` and `use_tool`,
whose schemas never change with residency. The catalog names no capability's tool: pinning and
usage come from the specs and the action log.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from backend.errors import CapabilityRegistrationError

from .contracts import Capability, ToolSpec
from .schema import to_function_schema

if TYPE_CHECKING:
    # Only the protocol is needed, for annotations: the catalog calls nothing but `count`.
    from backend.chat.context_budget import TokenCounter

logger = logging.getLogger(__name__)

FIND_TOOLS = "find_tools"
USE_TOOL = "use_tool"

DISCOVERY_HEADER = (
    "=== MORE TOOLS ===\n"
    "MIST also has these tools. They are not attached: call one through use_tool with its "
    "name; find_tools returns a tool's parameters."
)
"""The first lines of the discovery index; the tool or capability lines follow it."""

# Above any cosine plus word share (each at most 1), so an exact name stays first.
_EXACT_SCORE = 3.0
# Words too common to tell tools apart, as the H1 probe's lexical search dropped them.
_SEARCH_STOP = frozenset(
    "a an and are be can could do does for from i in is it me my of off on or please some that"
    " the this to up what whats will with would you".split()
)


class Embedder(Protocol):
    """Turns texts into vectors for `find`; one vector per text, in order."""

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one embedding per text."""
        ...


@dataclass(frozen=True, slots=True)
class ToolSurface:
    """What a turn offers the model, read once per turn and sent on every pass of it.

    The schema dicts are shared with the catalog's cache: callers must not mutate them.

    Attributes:
        schemas: The resident tools' function schemas in registration order, then the
            `find_tools` and `use_tool` schemas when any tool is not resident.
        index: The discovery index for the static prompt: one line per tool off the surface,
            or one per capability when those lines do not fit. None when every tool is
            resident.
        fingerprint: The sha256 of the canonical JSON of `schemas` and `index`.
    """

    schemas: tuple[dict[str, object], ...]
    index: str | None
    fingerprint: str


@dataclass(frozen=True, slots=True)
class ToolMatch:
    """One `find` result.

    Attributes:
        name: The tool's name, as `use_tool` takes it.
        score: Cosine similarity, when there is an embedder, plus the share of the query's
            words the tool's text holds; higher ranks first.
        schema: The tool's function schema as the surface would serve it, refined when its
            refinement fits; shared with the catalog's cache, so callers must not mutate it.
    """

    name: str
    score: float
    schema: dict[str, object]


def meta_tool_schemas() -> tuple[dict[str, object], dict[str, object]]:
    """Return fresh `find_tools` and `use_tool` function schemas, in that order.

    `use_tool`'s `tool` is a free string, not an enum of the tools off the surface, so its
    schema, and with it the cached prefix, is the same at any residency.
    """
    find_tools: dict[str, object] = {
        "type": "function",
        "function": {
            "name": FIND_TOOLS,
            "description": (
                "Search MIST's tools that are not attached, by what the user wants done or by a "
                "tool's name from MORE TOOLS. Returns each matching tool with its parameters."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What the user wants done, in a few words, or a tool name.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }
    use_tool: dict[str, object] = {
        "type": "function",
        "function": {
            "name": USE_TOOL,
            "description": (
                "Run one of MIST's tools that is not attached: give its name, from MORE TOOLS "
                "or find_tools, and its arguments."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tool": {
                        "type": "string",
                        "description": "The tool's name, as MORE TOOLS or find_tools gives it.",
                    },
                    "arguments": {
                        "type": "object",
                        "description": "The tool's arguments, as its parameters describe them.",
                    },
                },
                "required": ["tool", "arguments"],
                "additionalProperties": False,
            },
        },
    }
    return find_tools, use_tool


def schema_tokens(schema: Mapping[str, object], counter: TokenCounter) -> int:
    """Count one function schema's tokens the way the budget planner counts the tools array.

    The planner counts `json.dumps` of the whole array (`context_budget.py`,
    `_tools_schema_tokens`); counting each schema the same way keeps the catalog's measure and
    the planner's in step.
    """
    return counter.count(json.dumps(schema))


@dataclass(frozen=True, slots=True)
class _Entry:
    capability: Capability
    spec: ToolSpec
    order: int
    static_schema: dict[str, object]
    static_tokens: int


@dataclass(frozen=True, slots=True)
class _Built:
    surface: ToolSurface
    resident: frozenset[str]
    served: Mapping[str, dict[str, object]]


class CapabilityCatalog:
    """Builds the tool surface from the registered capabilities and answers name lookups."""

    def __init__(
        self,
        capabilities: Sequence[Capability],
        *,
        counter: TokenCounter,
        resident_token_budget: int,
        usage: Callable[[], Mapping[str, int]],
        embedder: Embedder | None,
    ) -> None:
        """Register the capabilities and their tools, in order.

        Args:
            capabilities: In registration order, which is the surface's order and breaks
                usage ties.
            counter: Counts schema and index tokens.
            resident_token_budget: The most tokens the capability tools, the meta-tools and
                the discovery index may cost together; pinned tools are resident beyond it.
            usage: Each tool's call count over the last 30 days, by tool name; read whenever
                residency is rebuilt.
            embedder: Ranks `find` by cosine as well as by word overlap; None ranks by word
                overlap alone.

        Raises:
            CapabilityRegistrationError: Two capabilities share a name, two tools share a
                name, a tool takes a meta-tool's name, or a tool's schema uses a keyword
                outside the grammar's set.
        """
        self._counter = counter
        self._budget = resident_token_budget
        self._usage = usage
        self._embedder = embedder
        self._capabilities: list[Capability] = []
        self._entries: list[_Entry] = []
        self._by_tool: dict[str, _Entry] = {}
        self._by_capability: dict[str, list[_Entry]] = {}
        self._oversized: dict[str, object] = {}
        self._key: str | None = None
        self._built: _Built | None = None
        # Tool-text embeddings by text: a refined description is a new text, embedded once.
        self._vectors: dict[str, Sequence[float]] = {}
        for capability in capabilities:
            self._register(capability)

    def surface(self) -> ToolSurface:
        """Return the tool surface, rebuilt only when a refined schema has changed.

        Every call re-runs each capability's `refine_schema` (in-memory text, no I/O) and
        hashes the schemas it would serve. With the same hash as the last call, it returns the
        same object; otherwise it reads `usage` and rebuilds residency, the index and the
        fingerprint.
        """
        return self._current().surface

    def find(self, query: str, limit: int = 5) -> tuple[ToolMatch, ...]:
        """Rank the tools off the surface for `find_tools`.

        A query that is exactly a registered tool's name returns that tool first, resident or
        not, as the discovery index invites the model to search by name. The other tools off
        the surface are scored by cosine similarity between the query and the tool's text
        (name, description and parameter descriptions) when there is an embedder, plus the
        share of the query's words that text holds; a tool scoring 0 or less is left out.

        Args:
            query: What the user wants done, or a tool name.
            limit: The most matches returned.

        Returns:
            Up to `limit` matches, best first; ties keep registration order. Empty for a blank
            query or while every tool is resident and the query names none.
        """
        if not query.strip() or limit <= 0:
            return ()
        built = self._current()
        wanted = query.strip().casefold()
        exact = next((e for e in self._entries if e.spec.name.casefold() == wanted), None)
        candidates = [
            entry
            for entry in self._entries
            if entry.spec.name not in built.resident and entry is not exact
        ]
        texts = [_tool_text(built.served[entry.spec.name]) for entry in candidates]
        scores = self._lexical_scores(query, texts)
        if self._embedder is not None and candidates:
            for position, similarity in enumerate(self._similarities(query, texts)):
                scores[position] += similarity
        ranked = sorted(
            ((score, entry) for score, entry in zip(scores, candidates, strict=True) if score > 0),
            key=lambda pair: (-pair[0], pair[1].order),
        )
        matches = [
            ToolMatch(name=entry.spec.name, score=score, schema=built.served[entry.spec.name])
            for score, entry in ranked
        ]
        if exact is not None:
            matches.insert(
                0,
                ToolMatch(
                    name=exact.spec.name, score=_EXACT_SCORE, schema=built.served[exact.spec.name]
                ),
            )
        return tuple(matches[:limit])

    def lookup(self, name: str) -> tuple[Capability, ToolSpec] | None:
        """Return the capability that owns tool `name` and its spec, resident or not.

        None for a name no capability registered, the meta-tools' included.
        """
        entry = self._by_tool.get(name)
        if entry is None:
            return None
        return entry.capability, entry.spec

    def _current(self) -> _Built:
        served = self._served_schemas()
        key = _digest(list(served.values()))
        if self._built is None or key != self._key:
            self._built = self._build(served)
            self._key = key
        return self._built

    # -- Discovery ------------------------------------------------------------------------

    def _lexical_scores(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return, for each text, the share of the query's words it holds."""
        wanted = _search_words(query)
        if not wanted:
            return [0.0] * len(texts)
        return [len(wanted & _search_words(text)) / len(wanted) for text in texts]

    def _similarities(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return the cosine between the query and each text, embedding each text once."""
        embedder = self._embedder
        if embedder is None:
            return [0.0] * len(texts)
        missing = list(dict.fromkeys(text for text in texts if text not in self._vectors))
        if missing:
            self._vectors.update(zip(missing, embedder.embed(missing), strict=True))
        # Keep only the current texts, so a description that keeps changing cannot grow the
        # cache without bound.
        self._vectors = {text: self._vectors[text] for text in texts}
        (query_vector,) = embedder.embed([query])
        return [_cosine(query_vector, self._vectors[text]) for text in texts]

    # -- Registration ---------------------------------------------------------------------

    def _register(self, capability: Capability) -> None:
        if capability.name in self._by_capability:
            raise CapabilityRegistrationError(f"capability '{capability.name}' is registered twice")
        entries: list[_Entry] = []
        for spec in capability.tools():
            if spec.name in (FIND_TOOLS, USE_TOOL):
                raise CapabilityRegistrationError(
                    f"capability '{capability.name}': tool '{spec.name}' takes a meta-tool's name"
                )
            if spec.name in self._by_tool or any(e.spec.name == spec.name for e in entries):
                raise CapabilityRegistrationError(f"tool '{spec.name}' is registered twice")
            static = to_function_schema(spec)
            entry = _Entry(
                capability=capability,
                spec=spec,
                order=len(self._entries) + len(entries),
                static_schema=static,
                static_tokens=schema_tokens(static, self._counter),
            )
            entries.append(entry)
        self._capabilities.append(capability)
        self._by_capability[capability.name] = entries
        self._entries.extend(entries)
        self._by_tool.update((entry.spec.name, entry) for entry in entries)

    # -- Refinement -----------------------------------------------------------------------

    def _served_schemas(self) -> dict[str, dict[str, object]]:
        """Return every tool's schema as the surface would serve it, in registration order."""
        served: dict[str, dict[str, object]] = {}
        for capability in self._capabilities:
            served.update(self._capability_schemas(capability))
        return served

    def _capability_schemas(self, capability: Capability) -> dict[str, dict[str, object]]:
        """Return the capability's refined schemas, or its static ones when those do not fit.

        Refined schemas that cost more than the static ones plus `refine_allowance_tokens`, or
        that the normaliser refuses, are replaced by the static schemas, with one warning per
        change of the refused output.
        """
        entries = self._by_capability[capability.name]
        static = {entry.spec.name: entry.static_schema for entry in entries}
        try:
            refined = {
                entry.spec.name: to_function_schema(entry.spec, capability.refine_schema)
                for entry in entries
            }
        except CapabilityRegistrationError as exc:
            self._warn_once(
                capability.name,
                ("refine error", str(exc)),
                "Capability %s refinement is invalid (%s); using its unrefined schemas",
                capability.name,
                exc,
            )
            return static
        limit = sum(entry.static_tokens for entry in entries) + capability.refine_allowance_tokens
        measured = sum(schema_tokens(schema, self._counter) for schema in refined.values())
        if measured <= limit:
            self._oversized.pop(capability.name, None)
            return refined
        self._warn_once(
            capability.name,
            ("oversized", _digest(list(refined.values()))),
            "Capability %s refined schemas need %d tokens, over its %d (static schemas plus "
            "refine allowance); using its unrefined schemas",
            capability.name,
            measured,
            limit,
        )
        return static

    def _warn_once(self, name: str, key: object, message: str, *args: object) -> None:
        if self._oversized.get(name) == key:
            return
        self._oversized[name] = key
        logger.warning(message, *args)

    # -- Residency ------------------------------------------------------------------------

    def _build(self, served: Mapping[str, dict[str, object]]) -> _Built:
        resident = self._resident()
        off = [entry for entry in self._entries if entry.spec.name not in resident]
        schemas = [
            served[entry.spec.name] for entry in self._entries if entry.spec.name in resident
        ]
        index: str | None = None
        if off:
            schemas.extend(meta_tool_schemas())
            index = self._index(resident, off)
        surface = ToolSurface(
            schemas=tuple(schemas),
            index=index,
            fingerprint=_digest({"schemas": schemas, "index": index}),
        )
        return _Built(surface=surface, resident=frozenset(resident), served=dict(served))

    def _resident(self) -> set[str]:
        """Choose the resident tools by the charges of the class docstring.

        Pinned tools first, whatever they cost. Past the budget, the meta-tools and the
        smallest index (a line for each capability with a tool that is not pinned) are
        reserved, and the other tools follow by 30-day usage, ties by registration order. A
        tool that does not fit is skipped, so a smaller one ranked after it can still fit.
        """
        allowances = {
            capability.name: capability.refine_allowance_tokens for capability in self._capabilities
        }
        total = sum(entry.static_tokens for entry in self._entries) + sum(allowances.values())
        if total <= self._budget:
            return {entry.spec.name for entry in self._entries}

        resident: set[str] = set()
        charged: set[str] = set()
        used = 0

        def cost(entry: _Entry) -> int:
            name = entry.capability.name
            return entry.static_tokens + (0 if name in charged else allowances[name])

        def admit(entry: _Entry, tokens: int) -> None:
            nonlocal used
            resident.add(entry.spec.name)
            charged.add(entry.capability.name)
            used += tokens

        for entry in self._entries:
            if entry.spec.pinned:
                admit(entry, cost(entry))
        unpinned = [entry for entry in self._entries if not entry.spec.pinned]
        if not unpinned:
            return resident

        reserve = self._meta_tokens() + self._counter.count(
            _render_index(self._capability_lines(unpinned))
        )
        counts = self._usage()
        ranked = sorted(unpinned, key=lambda entry: (-counts.get(entry.spec.name, 0), entry.order))
        for entry in ranked:
            tokens = cost(entry)
            if used + reserve + tokens <= self._budget:
                admit(entry, tokens)
        return resident

    def _index(self, resident: set[str], off: Sequence[_Entry]) -> str:
        """Render the per-tool index if it fits what residency left, else the per-capability one."""
        used = 0
        charged: set[str] = set()
        for entry in self._entries:
            if entry.spec.name in resident:
                used += entry.static_tokens
                if entry.capability.name not in charged:
                    charged.add(entry.capability.name)
                    used += entry.capability.refine_allowance_tokens
        left = self._budget - used - self._meta_tokens()
        per_tool = _render_index(
            [f"- {entry.spec.name}: {_first_sentence(entry.spec)}" for entry in off]
        )
        if self._counter.count(per_tool) <= left:
            return per_tool
        return _render_index(self._capability_lines(off))

    def _capability_lines(self, entries: Sequence[_Entry]) -> list[str]:
        named = {entry.capability.name for entry in entries}
        return [
            f"- {capability.name}: {_one_line(capability.description)}"
            for capability in self._capabilities
            if capability.name in named
        ]

    def _meta_tokens(self) -> int:
        return sum(schema_tokens(schema, self._counter) for schema in meta_tool_schemas())


def _render_index(lines: Sequence[str]) -> str:
    return DISCOVERY_HEADER + "\n" + "\n".join(lines)


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _first_sentence(spec: ToolSpec) -> str:
    text = _one_line(spec.description)
    head, dot, _ = text.partition(". ")
    return head + "." if dot else text


def _tool_text(schema: Mapping[str, object]) -> str:
    """Return what `find` matches a tool on: its name, description and parameter descriptions."""
    function = schema.get("function")
    if not isinstance(function, Mapping):
        return ""
    parts = [str(function.get("name", "")), str(function.get("description", ""))]
    parameters = function.get("parameters")
    properties = parameters.get("properties") if isinstance(parameters, Mapping) else None
    if isinstance(properties, Mapping):
        parts.extend(
            str(prop["description"])
            for prop in properties.values()
            if isinstance(prop, Mapping) and "description" in prop
        )
    return " ".join(parts)


def _search_words(text: str) -> set[str]:
    """Return the casefolded words `find` compares, without stop words or a plural `s`.

    A tool name splits at its dots and underscores, and "plants" meets "plant".
    """
    words = re.findall(r"[^\W_]+", text.casefold())
    return {
        word[:-1] if len(word) > 3 and word.endswith("s") else word
        for word in words
        if word not in _SEARCH_STOP
    }


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


def _digest(value: object) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
