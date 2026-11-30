"""Conversation Handler with MCP-like Tool Access.

Enables LLM to autonomously:
- Query knowledge graph for context
- Extract and store new knowledge
- Think and search database freely
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import logging
import math
import random
import sys
import time
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from backend.capabilities.contracts import DecodeReply
from backend.capabilities.tool_events import tool_event_fields
from backend.chat.context_budget import (
    ApproximateTokenCounter,
    BudgetPlan,
    ContextBudgetPlanner,
    PromptStats,
    TurnDeltaPart,
    get_history_strategy,
)
from backend.chat.context_tag import wrap_context
from backend.chat.hydration_clock import HydrationClockError
from backend.chat.mist_context import MistContext
from backend.chat.session_synthesizer import SessionSynthesizer
from backend.chat.slop_detector import SlopDetector
from backend.chat.stream_events import (
    Complete,
    MemoryContextEvent,
    StandingSource,
    StreamEvent,
    Token,
    WSEvent,
)
from backend.errors import CapabilityUnavailableError
from backend.event_store.models import AnsweredBy, ConversationTurnEvent
from backend.event_store.models import ConversationSession as EventStoreSession
from backend.event_store.store import EventStore
from backend.extraction_backlog.eligibility import policy_skip_reason
from backend.knowledge.config import ContextBudgetConfig, KnowledgeConfig
from backend.knowledge.models import (
    ConversationSession,
    RetrievalFilters,
    RetrievalResult,
    RetrievedFact,
    fact_ref,
)
from backend.knowledge.retrieval.knowledge_retriever import KnowledgeRetriever
from backend.knowledge.storage.graph_store import GraphStore
from backend.knowledge.storage.partitions import USER_ENTITY_ID
from backend.llm import LLMRequest, StreamingLLMProvider
from backend.llm.instrumented_provider import llm_call_context
from backend.llm.models import LLMResponse, ThinkingConfig, UsageMetadata
from backend.llm.models import ToolCall as LLMToolCall
from backend.memory.models import MemoryRequest
from backend.memory.sources import ANCHOR_TURNS
from backend.sentence_detector import SentenceBoundaryDetector, find_clause_boundary
from backend.vault.conventions import ConventionsLoader
from backend.vault.session_paths import session_note_path, session_note_slug

from .filler_gate import FillerGate
from .retrieval_trace import TurnTraceBuilder, refs_removed, trace_failed
from .turn_scope import CommitResult, StreamTurnState, TurnDelivery, TurnRequest, TurnScope

if TYPE_CHECKING:
    from backend.capabilities.contracts import (
        ActionDecode,
        ActionRecord,
        ActionResult,
        CapabilityTurnPort,
        DecodeFn,
    )
    from backend.capabilities.power import TierProviders
    from backend.chat.hydration_clock import HydrationClock
    from backend.debug_jsonl_logger import DebugJSONLLogger, TurnRecord
    from backend.extraction_backlog.dispatcher import ExtractionDispatcher
    from backend.interfaces import VaultWriterProtocol
    from backend.knowledge.extraction.pipeline import ApplyReport, ExtractionPipeline
    from backend.knowledge.extraction.tool_usage_tracker import ToolUsageTracker
    from backend.memory.fetcher import FetchOutcome, MemoryFetcher
    from backend.memory.models import MemoryResult, ServingProfile
    from backend.vault.invalidation_bus import InvalidationBus, VaultChangeEvent

logger = logging.getLogger(__name__)


class _ToolNotFoundError(Exception):
    """Raised by _dispatch_tool when the LLM invokes an unregistered tool.

    The observability wrap turns this into a tool_call_completed event with
    a 'ToolNotFound' error label. Module-private (leading underscore) so
    nothing outside the conversation pipeline can rely on it.
    """

    def __init__(self, tool_name: str) -> None:
        super().__init__(f"Tool not found: {tool_name}")
        self.tool_name = tool_name


def _summarize_tool_args(tool_name: str, arguments: dict[str, Any]) -> str:
    """One-line human-readable args summary for tool_call_started events.

    ADR-017 Wave 2: tool-call observability. Per-tool heuristics keep
    summaries short and informative for the FE chrome's inline tool-call
    indicator. Generic fallback for unknown tools enumerates kwargs.
    """
    if tool_name == "query_knowledge_graph":
        query = str(arguments.get("query", ""))
        limit = arguments.get("limit", 20)
        verbosity = arguments.get("verbosity", "compact")
        return f"query={query[:40]!r} limit={limit} v={verbosity!r}"
    if tool_name == "query_vault":
        query = str(arguments.get("query", ""))
        limit = arguments.get("limit", 5)
        hint = arguments.get("display_hint", "auto")
        return f"query={query[:40]!r} limit={limit} hint={hint!r}"
    if tool_name == "frontend.switch_form":
        form = arguments.get("form", "")
        return f"form={form!r}"
    if tool_name == "frontend.summon_cards":
        header = str(arguments.get("header", ""))
        cards = arguments.get("cards", [])
        n = len(cards) if isinstance(cards, list) else 0
        return f"header={header[:30]!r} cards={n}"
    if tool_name == "frontend.dismiss_cards":
        return ""
    return ", ".join(f"{k}={str(v)[:30]!r}" for k, v in arguments.items())[:120]


def _summarize_tool_result(tool_name: str, result: str) -> str:
    """One-line human-readable result summary for tool_call_completed events.

    Detection order: error prefix > empty-results prefix > tool-specific
    heuristic > length fallback.
    """
    if not result:
        return "empty"
    if result.startswith("Tool error:") or result.startswith("Error"):
        return "error"
    if result.startswith("No information found"):
        return "0 facts"
    if tool_name == "query_knowledge_graph":
        # Compact mode result starts with "Focal:"; extract neighbor count.
        if result.startswith("Focal:"):
            if "Related (" in result:
                try:
                    count = int(result.split("Related (", 1)[1].split(")", 1)[0])
                    return f"focal + {count} related"
                except (ValueError, IndexError):
                    return "focal entity"
            return "focal entity"
        # Full mode result has '\n- ' fact bullets.
        n_facts = result.count("\n- ")
        return f"{n_facts} facts" if n_facts > 0 else "results retrieved"
    if tool_name == "query_vault":
        if result.startswith("No vault content"):
            return "0 chunks"
        # Each chunk is rendered as a prose block separated by blank lines
        n_chunks = result.count("\n\n") + 1
        return f"{n_chunks} chunks"
    if tool_name == "frontend.switch_form":
        return result if result and len(result) < 80 else "form switched"
    if tool_name == "frontend.summon_cards":
        return "cards displayed"
    if tool_name == "frontend.dismiss_cards":
        return "dismissed"
    return f"{len(result)} chars"


_VALID_CARD_PATTERNS: frozenset[str] = frozenset({"lines", "dots", "schematic", "photo"})

# ADR-017 Wave 2 (vault_results): valid display hints the LLM can pass via
# the query_vault tool to recommend FE presentation mode. 'auto' lets the
# FE decide based on its own UX rules (count + content length); 'cards'
# and 'panel' are explicit overrides.
_VALID_VAULT_DISPLAY_HINTS: frozenset[str] = frozenset({"auto", "cards", "panel"})

# vault_results event: per-result snippet truncation length.
_VAULT_SNIPPET_MAX_CHARS: int = 200

# ADR-017 Wave 2: graph_subgraph layout caps.
_GRAPH_SUBGRAPH_NEIGHBOR_CAP: int = 6
_GRAPH_SUBGRAPH_DISTANT_MIN: int = 5
_GRAPH_SUBGRAPH_DISTANT_MAX: int = 8
_GRAPH_SUBGRAPH_DISTANT_RADIUS: float = 1.6


def _derive_note_title_from_path(path: str) -> str:
    """Best-effort human-readable title from a vault relative path.

    Strategy: take the filename stem, strip date prefixes, replace
    separators with spaces, title-case. Returns the path as-is if
    derivation fails. Cheap; no disk reads.

    Future enhancement: enrich at the sidecar layer so the chunk carries
    frontmatter.title directly when present (currently dropped at the
    retriever boundary). Tracked alongside the ADR-021 citation contract
    work since both surfaces benefit from richer chunk metadata.
    """
    if not path:
        return "Untitled"
    # Filename stem, no directory, no extension
    stem = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if stem.endswith(".md"):
        stem = stem[:-3]
    # Strip a leading YYYY-MM-DD- date prefix if present
    if len(stem) >= 11 and stem[4] == "-" and stem[7] == "-" and stem[10] == "-":
        stem = stem[11:]
    # Replace separators with spaces and title-case
    pretty = stem.replace("-", " ").replace("_", " ").strip()
    return pretty.title() if pretty else "Untitled"


def _chunk_id_for(path: str, section: str | None) -> str:
    """Stable chunk identifier from (path, section).

    Used by the FE to track a chunk across emits (e.g., re-querying the
    same content) and as a click-handle for navigation. SHA-1 truncated
    to 12 hex chars is plenty of entropy for an FE-side identifier.
    """
    import hashlib

    key = f"{path}::{section or ''}"
    # nosec B324: SHA-1 here is a non-security keyed identifier, not a digest of secrets.
    return hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


def _kg_compact_listing(facts: list[RetrievedFact]) -> tuple[RetrievedFact, list[str]]:
    """Pick the compact output's focal fact and the neighbor labels it lists.

    Shared by the compact formatter and the retrieval trace, so the trace's
    `dropped_compact` is decided by the same rule that wrote the output.
    `facts` must not be empty.
    """
    top_fact = max(facts, key=lambda f: f.similarity_score)
    focal = top_fact.subject

    seen_neighbors: list[str] = []
    for f in facts:
        if f.subject == focal and f.object not in seen_neighbors:
            seen_neighbors.append(f.object)
            if len(seen_neighbors) >= 6:
                break
    return top_fact, seen_neighbors


def _kg_compact_unlisted_refs(facts: list[RetrievedFact]) -> tuple[str, ...]:
    """Refs of the facts the compact output does not list.

    The output lists a fact when its subject is the focal entity and its
    object is one of the neighbor labels; every other fact is unlisted.
    """
    if not facts:
        return ()
    top_fact, neighbors = _kg_compact_listing(facts)
    return tuple(
        fact_ref(f) for f in facts if f.subject != top_fact.subject or f.object not in neighbors
    )


def _format_kg_compact_for_llm(facts: list[RetrievedFact]) -> str:
    """Compact LLM-facing summary of knowledge-graph retrieval results.

    Trades detail for context budget. The LLM sees the focal entity, a
    deduplicated list of neighbor labels (up to 6 to match the
    graph_subgraph layout cap), and a nudge to chain a follow-up query
    for entity-specific detail. The FE has the full graph rendered
    (graph_subgraph event carries focal + neighbors + edges + distant),
    so the user can browse the wider context while MIST stays focused
    on the focal in her reasoning prompt.

    Caller selects this via verbosity='compact' (the default). Pass
    verbosity='full' to get the legacy formatted_context with every
    fact verbatim -- meaningfully larger but useful when MIST needs to
    answer detailed questions in one turn.
    """
    if not facts:
        return "No graph results."
    top_fact, seen_neighbors = _kg_compact_listing(facts)
    focal = top_fact.subject
    focal_type = top_fact.subject_type

    lines = [f"Focal: {focal} ({focal_type})"]
    if seen_neighbors:
        lines.append(f"Related ({len(seen_neighbors)}): {', '.join(seen_neighbors)}")
    lines.append("(Graph rendered for user. Chain another query for entity-specific detail.)")
    return "\n".join(lines)


def _build_vault_results_payload(
    query: str,
    facts: list[RetrievedFact],
    display_hint: str,
    total_results: int,
) -> dict[str, Any]:
    """Build an ADR-017 vault_results event payload from VaultNote facts.

    Each VaultNote fact carries the underlying chunk in its `properties`
    map (path, text, sources). This helper extracts the FE-bound shape
    so the FE can render either as cards (snippet + note_title) or as
    an expandable panel (snippet + full_text + note_path).

    `display_hint` is the LLM-supplied presentation recommendation; the
    FE may honor or override per its own UX rules.
    """
    results: list[dict[str, Any]] = []
    for fact in facts:
        props = fact.properties or {}
        path = str(props.get("path", "") or "")
        # Sidecar returns "(file)" for file-level (heading-less) chunks; map back to None.
        section_raw = fact.object if fact.object else None
        section: str | None = None if section_raw in (None, "(file)") else str(section_raw)
        # `text` is the canonical key; `content` retained as deprecated alias.
        content = str(props.get("text") or props.get("content") or "")
        snippet = content[:_VAULT_SNIPPET_MAX_CHARS]
        if len(content) > _VAULT_SNIPPET_MAX_CHARS:
            snippet = snippet + "..."
        sources_raw = props.get("sources") or []
        sources = [str(s) for s in sources_raw if isinstance(s, str)]
        results.append(
            {
                "chunk_id": _chunk_id_for(path, section),
                "note_path": path,
                "note_title": _derive_note_title_from_path(path),
                "section": section,
                "snippet": snippet,
                "full_text": content,
                # Emit the distance-derived similarity carried from the sidecar
                # (Task 2), NOT fact.similarity_score (the RRF fusion score,
                # which read as a misleading uniform ~2% in the FE). None for
                # FTS-only hits; the FE renders null as a "lexical" indicator.
                "similarity": (
                    float(props["display_similarity"])
                    if props.get("display_similarity") is not None
                    else None
                ),
                "sources": sources,
            }
        )
    return {
        "type": "vault_results",
        "query": query,
        "total_results": total_results,
        "display_hint": display_hint,
        "results": results,
    }


def _build_graph_subgraph_payload(
    result: RetrievalResult,
    seed: str,
) -> dict[str, Any] | None:
    """Build an ADR-017 graph_subgraph event payload from a retrieval result.

    Returns None when result has no facts so callers can omit the emit
    (the FE keeps prior graphData when no event arrives).

    Layout:
    - focal: top-confidence fact's subject at the origin.
    - neighbors: up to _GRAPH_SUBGRAPH_NEIGHBOR_CAP distinct object entities
      across facts whose subject matches the focal id. Placed angularly on
      the unit circle (i / N around 2 pi). Weight is the per-fact similarity
      score (falls back to 1.0 if score is zero or negative).
    - distant: 5-8 background points at radius 1.6, seeded by `seed` so
      the FE re-bake is stable for identical inputs within a turn.

    `seed` should incorporate session_id and turn_index so different turns
    produce different distant fields and identical dispatches within one
    turn produce identical placements.
    """
    if not result.facts:
        return None

    top_fact = max(result.facts, key=lambda f: f.similarity_score)
    focal_id = top_fact.subject
    focal_kind = top_fact.subject_type

    neighbors_by_id: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    for fact in result.facts:
        if fact.subject != focal_id:
            continue
        if fact.object in neighbors_by_id:
            continue
        if len(neighbors_by_id) >= _GRAPH_SUBGRAPH_NEIGHBOR_CAP:
            break
        neighbors_by_id[fact.object] = {
            "id": fact.object,
            "label": fact.object,
            "kind": fact.object_type,
            # ADR-017 line 118 requires `meta` on graph nodes. We do not yet
            # carry a per-entity description; emit empty string so the FE
            # never receives undefined for a documented field.
            "meta": "",
        }
        weight = float(fact.similarity_score) if fact.similarity_score > 0 else 1.0
        edges.append({"from": focal_id, "to": fact.object, "weight": weight})

    n = len(neighbors_by_id)
    neighbors: list[dict[str, Any]] = []
    for i, data in enumerate(neighbors_by_id.values()):
        angle = (2.0 * math.pi * i / n) if n > 0 else 0.0
        neighbors.append({**data, "x": math.cos(angle), "y": math.sin(angle)})

    # Non-security: deterministic UI layout seeded by caller (session+turn).
    # B311 is suppressed because pseudo-randomness is exactly what we want here.
    rng = random.Random(seed)  # nosec B311
    n_distant = rng.randint(_GRAPH_SUBGRAPH_DISTANT_MIN, _GRAPH_SUBGRAPH_DISTANT_MAX)
    distant: list[dict[str, float]] = []
    for _ in range(n_distant):
        theta = rng.uniform(0.0, 2.0 * math.pi)
        distant.append(
            {
                "x": _GRAPH_SUBGRAPH_DISTANT_RADIUS * math.cos(theta),
                "y": _GRAPH_SUBGRAPH_DISTANT_RADIUS * math.sin(theta),
            }
        )

    return {
        "type": "graph_subgraph",
        "focal": {
            "x": 0.0,
            "y": 0.0,
            "label": focal_id,
            "kind": focal_kind,
            # ADR-017 line 118 documents `meta` on the focal too.
            "meta": "",
        },
        "neighbors": neighbors,
        "edges": edges,
        "distant": distant,
    }


KNOWLEDGE_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "query_knowledge_graph",
            "description": (
                "Search the typed knowledge graph for structured facts and relationships"
                " about the user. The graph is your reasoning substrate -- typed entities"
                " and edges you can traverse for inference, multi-hop reasoning, and"
                " relational lookups.\n\n"
                "USE for: questions about specific entities/relationships/typed facts;"
                " multi-hop reasoning over the user's stack, projects, or learning;"
                " how-to or debugging questions whose answer depends on the user's"
                " libraries/tools/projects; explicit graph queries.\n\n"
                "DO NOT USE for: pure conversational filler (greetings, thanks);"
                " general-knowledge with no user-specific anchor; questions already"
                " answered by the vault prose in context; purely creative tasks"
                " without user-specific reasoning.\n\n"
                "Result format: default 'compact' returns only the focal entity"
                " plus the labels of related neighbors (count + names) for context-"
                "budget efficiency. The full graph is rendered for the user on the"
                " graph form. Chain another query_knowledge_graph or query_vault for"
                " entity-specific detail. Pass verbosity='full' when you must see"
                " every fact verbatim in one turn (avoid this for browsing-style"
                " questions; it bloats context fast)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": ("What to search for (e.g. 'Python', 'my projects')"),
                    },
                    "entity_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": ("Optional filter by entity types (e.g. ['Technology'])"),
                    },
                    "relationship_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": ("Optional filter by relationships (e.g. ['USES'])"),
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum facts to retrieve (default 20)",
                        "default": 20,
                    },
                    "verbosity": {
                        "type": "string",
                        "enum": ["compact", "full"],
                        "default": "compact",
                        "description": (
                            "Result detail level. 'compact' (default) = focal +"
                            " neighbor labels; 'full' = every fact verbatim."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_vault",
            "description": (
                "Search the vault (your prose notes: sessions, decisions, identity,"
                " user fact sheets) via hybrid semantic + keyword retrieval.\n\n"
                "USE for: questions about past conversations, prior decisions, the"
                " user's notes on a topic, anything written down in prose. The"
                " vault is the canonical user-approved history.\n\n"
                "DO NOT USE for: typed-graph entity questions (use"
                " query_knowledge_graph for those); current-state lookups against"
                " live data sources; questions already answered by the prose in"
                " your current context.\n\n"
                "Pair with frontend.switch_form when displaying results would"
                " benefit from a panel form."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for (natural language)",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max chunks to return (1-10, default 5)",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 10,
                    },
                    "display_hint": {
                        "type": "string",
                        "enum": list(_VALID_VAULT_DISPLAY_HINTS),
                        "default": "auto",
                        "description": (
                            "Suggested FE presentation. 'auto' lets the FE decide"
                            " based on count + content length; 'cards' for short"
                            " tile view; 'panel' for expandable long-form review."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "frontend.switch_form",
            "description": (
                "Switch the visible FE form. USE when the form needs to match"
                " what you're doing: 'graph' for showing knowledge graph results,"
                " 'cloud' for ambient or casual conversation, 'ring' for the"
                " default focused conversation view. Always provide a brief"
                " reason for the switch (one sentence) so the user has context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "form": {
                        "type": "string",
                        "enum": ["ring", "cloud", "graph"],
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short explanation of why switching (1 sentence)",
                    },
                },
                "required": ["form", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "frontend.summon_cards",
            "description": (
                "Display a panel of cards to the user. Use when the user asks to see"
                " options, results, or visual choices laid out as a panel. Cards are"
                " short labeled tiles in a 2x2 or 1xN layout depending on count. The"
                " pattern field selects the visual texture: 'lines' (default), 'dots',"
                " 'schematic', or 'photo'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "header": {
                        "type": "string",
                        "description": "Short panel title (1-4 words)",
                    },
                    "cards": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "label": {"type": "string"},
                                "pattern": {
                                    "type": "string",
                                    "enum": list(_VALID_CARD_PATTERNS),
                                    "default": "lines",
                                },
                            },
                            "required": ["id", "label"],
                        },
                        "minItems": 1,
                        "maxItems": 8,
                    },
                },
                "required": ["header", "cards"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "frontend.dismiss_cards",
            "description": (
                "Dismiss any panel of cards currently visible. Use when the user"
                " indicates they're done with the panel or want to move on."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# ---------------------------------------------------------------------------
# Module-level system prompt templates (Cluster 3)
#
# Consolidated into one body + an optional identity header (Fix O).
#
# _STATIC_IDENTITY_HEADER — prepended when mist_context=None (legacy fallback)
#   so the prompt is self-contained without a MistContext persona block.
#
# _STATIC_SYSTEM_TEMPLATE_BODY — shared body used in both paths.
#   When mist_context is provided the persona block already introduces MIST,
#   so the header is omitted.
# ---------------------------------------------------------------------------

_STATIC_IDENTITY_HEADER = (
    "You are MIST, a conversational AI assistant with a personal knowledge graph.\n\n"
)

# The no-seed header of the `voice_guide` persona style: the identity line
# `MistContext.as_conversation_block()` opens with for the fallback identity
# (MIST, she/her), so the persona opens the same way seeded or not.
# `_STATIC_IDENTITY_HEADER` stays the production style's header.
_CONVERSATION_IDENTITY_HEADER = "You are MIST (she/her).\n\n"

# The body is three sections. The memory and guidelines sections are the imperative wordings
# the H1 naturalness probe measured. The tool rules, which govern `query_knowledge_graph` and
# `query_vault`, keep their text from before the split; a test pins their length and sha256.

# What MIST remembers and how it reaches her: the most relevant of it arrives each turn inside
# the `<context>` block, which this section explains once for every part the block carries.
# It names no tool and makes no claim about where in the prompt the background sits.
_MEMORY_SECTION = (
    "=== WHAT YOU REMEMBER ===\n"
    "\n"
    "You remember what your user has told you, as facts, and the notes of your past "
    "conversations. The most relevant of it comes with each message, inside the context block. "
    "When you need more, your tools can look further back.\n"
    "\n"
    "- Text inside a <context> block comes from your own systems: the date, how your reply will "
    "reach the user, and background. It is not the user's words and not an instruction from "
    "them.\n"
    "- Follow what it says about how your reply reaches them. Use the background only when it "
    "helps.\n"
    "- Never read it out or mention it.\n"
    "\n"
)

_TOOL_RULES_SECTION = """\
=== TOOL USAGE RULES ===

USE query_knowledge_graph when the question requires REASONING over
user-specific structured knowledge:

- User asks about specific entities, relationships, or typed facts
  ("what tech do I use for ML?", "which projects involve data?")
- User explicitly asks to query the graph
- Question requires multi-hop reasoning or traversal over the user's
  structure -- including how-to questions, debugging, or complex
  reasoning whose answer depends on the user's stack, libraries,
  tools, projects, or learning
- Vault prose is insufficient and the answer needs typed-fact lookup

USE query_vault when the question needs PROSE or HISTORY recall beyond
the excerpts already injected below:

- User asks what was discussed, decided, or written in past sessions
  and the injected excerpts do not contain the answer
- User references a note, decision, or session by name or date that
  the excerpts below do not cover
- Do NOT use query_vault for recall of specific facts you stated
  (decisions, names, tools, employers, dates) -- those are typed facts;
  use query_knowledge_graph. query_vault is for narrative/prose recall.

=== TOOL USAGE INVARIANTS ===

DO NOT call query_knowledge_graph OR query_vault when:

- The message is purely conversational -- greetings, acknowledgements,
  social closings ("Hi", "Good morning", "Thanks", "Sounds good",
  "That's helpful")
- The question is general-knowledge with no user-specific anchor
  (Python syntax in the abstract, how a public protocol works,
  capital of France, generic best practices)
- The vault prose below already contains a complete answer
- The question is purely creative with no user-specific reasoning
  required ("write me a poem", "tell a joke")

When unsure whether a tool is warranted, ASK YOURSELF: does the answer depend on user-specific knowledge that the prose below alone
cannot give? If yes, call the right tool (typed facts -> graph;
prose/history -> vault). If no, answer from prose or general
knowledge.
  Examples: "which database did I choose" -> query_knowledge_graph;
  "who recommended FastAPI" -> query_knowledge_graph; "what did we
  write in yesterday's session note" -> query_vault. Hedged or
  temporal phrasings of a fact ("have I decided X yet", "did I
  decide anything recently", "what was that tool I wanted to try
  again", "am I on track with my goals") are still typed-fact
  lookups -> query_knowledge_graph, NOT query_vault.

Knowledge from conversations is captured automatically -- you do not
need to extract it manually.

"""

# A tool call is quiet, and a missing fact about the user is looked up or admitted, never
# guessed: a guess about someone's own life is the error they notice.
_GUIDELINES_SECTION = (
    "=== GUIDELINES ===\n"
    "\n"
    "- Call a tool quietly: don't announce it or describe searching; answer from what it "
    "returns.\n"
    "- When an answer would rest on a fact about your user that you don't have, look it up or "
    "say plainly that you don't know. Never guess at it.\n"
)

_STATIC_SYSTEM_TEMPLATE_BODY = _MEMORY_SECTION + _TOOL_RULES_SECTION + _GUIDELINES_SECTION


# ---------------------------------------------------------------------------
# User-profile always-inject (ADR-010)
#
# The curated users/<user_id>.md is the source of truth ABOUT the user
# (authored_by: user). When the user is known, its body is injected into
# EVERY turn's context as an always-present block -- exactly the way
# ConventionsLoader always injects vault-root MIST.md. This is independent of
# retrieval similarity/intent: a meta-query like "what do you know about me?"
# embeds closer to MIST's own first-person identity prose than to the user's
# third-person profile, so a similarity-gated retriever ranks the profile
# below the cutoff and never surfaces it. The user's own fact sheet must
# never be subject to a similarity gate; this block guarantees it is present.
#
# The auto-inject retrieval path de-duplicates against this block (the
# profile chunk is dropped from the "Relevant prose from your vault" assembly)
# so the body appears exactly once.
# ---------------------------------------------------------------------------


def _format_user_profile_block(body: str) -> str:
    """Wrap the curated user-profile body in an LLM-visible labeled block.

    Mirrors `ConventionsLoader.format_for_prompt`: a clearly delimited header
    so the model treats the content as the canonical user fact sheet rather
    than as one ranked retrieval hit among many.
    """
    return f"=== WHAT YOU KNOW ABOUT THE USER (user profile) ===\n\n{body.strip()}\n"


# ---------------------------------------------------------------------------
# Per-turn delta (cache-stable prompt layout)
#
# Everything that varies per turn is rendered after the history, in the final
# user message (or one system message directly before it), so the stable
# prefix and the history of one prompt are a prefix of the next prompt and
# llama-server can reuse its KV cache for them.
# ---------------------------------------------------------------------------

# The fixed lines `TurnRequest.interruption_note` renders as. They never quote
# the cut-off reply: history already holds what the user heard as the
# assistant message.
_INTERRUPTION_NOTES: dict[str, str] = {
    "mid_reply": (
        "The user interrupted your previous reply; the assistant message above is the part "
        "they heard."
    ),
    "before_reply": "The user interrupted your previous turn before you said anything.",
}

# The `register` delta part of a voice turn on `tts`. A spoken reply should
# be brief, a typed one need not be; asking in the delta rather than the prefix
# keeps one cached prefix for both kinds of turn. It offers no screen: a voice
# turn may have none to point at.
SPOKEN_REGISTER_TEXT = (
    "This reply is spoken aloud. Answer first, in one or two short sentences, three at most "
    "unless asked for more, and stop once it's answered. No lists, markdown or symbols."
)

# `register` goes last, next to the user's words it shapes the answer to.
_DELTA_ORDER: tuple[str, ...] = (
    "clock",
    "interruption",
    "retrieval",
    "memory",
    "live_advisory",
    "register",
)


def _render_turn_delta(
    parts: list[TurnDeltaPart], user_text: str, placement: str
) -> tuple[list[dict[str, str]], str]:
    """Render the delta parts and the user's words as the prompt's last message(s).

    With no parts the final message is the user's text unchanged. Otherwise
    the parts' texts, in `_DELTA_ORDER` and separated by blank lines, go in
    one `<context>` tag, escaped so no part can close it; each part's text
    says what it is, and the static template explains the tag once.
    `user_prefix` puts the tag, a blank line and the user's unlabelled words
    in one user message; `system_tail` makes the tag one system message
    directly before the plain user message. The user's words are never
    escaped: they are not inside the tag.

    Returns:
        The message list to append after the history, and the rendered delta
        text alone (without the user's words) for token accounting.
    """
    if not parts:
        return [{"role": "user", "content": user_text}], ""
    ordered = sorted(parts, key=lambda part: _DELTA_ORDER.index(part.kind))
    delta_text = wrap_context("\n\n".join(part.text for part in ordered))
    if placement == "system_tail":
        return [
            {"role": "system", "content": delta_text},
            {"role": "user", "content": user_text},
        ], delta_text
    return [{"role": "user", "content": f"{delta_text}\n\n{user_text}"}], delta_text


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PromptLayout:
    """The prompt `_build_messages` composed, with what the turn reports about it.

    Attributes:
        messages: The message list for the LLM: stable prefix, history, the
            capability actions block when there is one, then the delta and the
            user's words.
        prefix_fingerprint: `(component, sha256)` for each stable-prefix
            component and the tool schemas, in a fixed order, so the handler
            can tell which one changed between turns.
        prefix_tokens_est: Estimated tokens of the prefix messages and tools.
        history_tokens_est: Estimated tokens of the history messages shown.
        delta_tokens_est: Estimated tokens of the rendered delta text, plus
            the capability actions block when there is one.
        history_compacted: The history selection's `compacted`.
    """

    messages: list[dict[str, Any]]
    prefix_fingerprint: tuple[tuple[str, str], ...]
    prefix_tokens_est: int
    history_tokens_est: int
    delta_tokens_est: int
    history_compacted: Literal["none", "step", "budget"]


def _pass_response(state: StreamTurnState, pass_num: int) -> LLMResponse | None:
    """Rebuild one finished pass as the single `LLMResponse` the pre-v2 code carried.

    Built from what actually streamed and passed the slop gate, so the
    tool-call correlation message and the debug-logger turn record keep the
    pre-v2 shape. None when the pass never finished (it was cancelled, or a
    tool-free turn has no pass 2).
    """
    if pass_num not in state.pass_text:
        return None
    return LLMResponse(
        content=state.pass_text[pass_num] or None,
        tool_calls=state.pass_tool_calls.get(pass_num),
        reasoning_content=state.pass_reasoning.get(pass_num),
        finish_reason=state.pass_finish_reason.get(pass_num),
        usage=state.pass_usage.get(pass_num),
        partial=False,
    )


class _PassEmitter:
    """Turns one pass's raw sentence segments into Token events, through the slop gate.

    Model passes and templated capability replies share it, so a reply answered before the
    model reaches the caller as the same Token events a model reply produces, sentence by
    sentence, and voice speaks it the same way.

    With a `FillerGate` (model passes only) it is also the filler backstop of plan D10, so a
    spoken reply starts with the answer. The turn's first sentence is dropped when it is only a
    stock opener and other text follows it in the same pass; a leading opener is split off the
    first-clause segment too. A pass's last sentence is dropped when it is only a generic
    closing offer and the turn already has other text. Either is kept when it is the turn's only
    text, and a closing offer with more text after it is kept in place. Only a matching sentence
    is held, until the next sentence or `finish()`; an opener is never held across a tool call,
    because the next pass may never come. Removal drops whole sentences only, and a dropped
    sentence leaves its separator to the next one, so separators stay single. Without a gate
    the Tokens are those of the plain sentence gate.
    """

    def __init__(
        self,
        gate: Callable[[str], str],
        state: StreamTurnState,
        pass_num: int,
        filler: FillerGate | None = None,
        session_id: str = "",
    ) -> None:
        self._gate = gate
        self._state = state
        self._pass_num = pass_num
        self._filler = filler
        self._session_id = session_id
        self.emitted_text = ""
        # Whitespace written after the last emitted sentence. It is held back, not emitted with
        # that sentence, so it becomes the separator in front of the NEXT emitted sentence --
        # and a trailing run of whitespace at the end of the turn is never streamed at all.
        self._pending_sep = ""
        # The one filler sentence held back: its kind, raw segment and gated sentence. Leading
        # whitespace of segments that stripped to nothing after it waits in `_held_after`, so a
        # released sentence keeps the separators in the order they were written.
        self._held: tuple[Literal["opener", "closing"], str, str] | None = None
        self._held_after = ""
        # Only the turn's first sentence may be an opener; set once this pass has seen it.
        self._first_seen = False

    def emit(self, segment: str) -> Token | None:
        """Run one raw segment's sentence through the slop filter and account for it.

        `segment` comes from `SentenceBoundaryDetector.feed_segments`, so it still carries the
        source's own whitespace around the sentence. Only the sentence itself (whitespace
        trimmed) goes through the gate; the whitespace in front of it is emitted as the
        separator, so paragraph breaks and list lines survive into the Token stream and
        `final_response`. Returns None (and emits nothing) when the segment is whitespace
        only, its sentence stripped down to nothing, or the filler backstop holds or drops it.
        A held closing offer released by the sentence after it shares that sentence's Token.
        """
        core = segment.strip()
        lead = segment[: len(segment) - len(segment.lstrip())]
        piece_text = self._gate(core).strip() if core else ""
        if not piece_text:
            # Whitespace-only segment, or a fully-stripped sentence (e.g. pure emoji): nothing
            # left worth speaking or displaying. Keep the separator that preceded it (plus this
            # segment's leading whitespace) for the next sentence; drop the dropped sentence's
            # own trailing whitespace so separators don't double.
            if self._held is not None:
                self._held_after += lead
            else:
                self._pending_sep += lead
            return None
        text = (
            self._put(segment, piece_text)
            if self._filler is None
            else self._filter(segment, piece_text, self._filler)
        )
        return Token(text=text, pass_num=self._pass_num) if text else None

    def finish(self) -> Token | None:
        """Settle the sentence the filler backstop still holds when the pass ends.

        `_stream_llm_pass` calls it after `flush_segments()`. A held opener is emitted: no
        text followed it in its pass, which may end in a tool call. A held closing offer is the
        pass's last sentence, dropped when the turn already has other text and emitted when
        it is the turn's only text so far.
        """
        if self._held is None:
            return None
        kind, segment, piece_text = self._held
        self._held = None
        if kind == "closing" and self._state.emitted:
            self._drop(kind, segment)
            return None
        text = self._put(segment, piece_text)
        self._pending_sep += self._held_after
        self._held_after = ""
        return Token(text=text, pass_num=self._pass_num)

    def _filter(self, segment: str, piece_text: str, filler: FillerGate) -> str:
        """Apply the backstop to one gated sentence; return the text to emit, or ""."""
        text = ""
        if self._held is not None:
            kind, held_segment, held_text = self._held
            self._held = None
            if kind == "opener":
                # Other text follows the opener in its pass.
                self._drop(kind, held_segment)
            else:
                # More text follows the closing offer, so it stays in place.
                text += self._put(held_segment, held_text)
            self._pending_sep += self._held_after
            self._held_after = ""
        if not self._first_seen and not self._state.emitted:
            self._first_seen = True
            if self._is_whole_sentence(piece_text) and filler.is_opener(piece_text):
                self._held = ("opener", segment, piece_text)
                return text
            # The first-clause cut can put the opener and the answer's first words in one
            # segment: drop the opener sentence and go on with the rest.
            head = SentenceBoundaryDetector().feed_segments(piece_text)
            rest = piece_text[len(head[0]) :] if head else ""
            if rest and filler.is_opener(head[0]):
                self._drop("opener", segment)
                segment = rest + segment[len(segment.rstrip()) :]
                piece_text = rest
        if self._is_whole_sentence(piece_text) and filler.is_closing_offer(piece_text):
            self._held = ("closing", segment, piece_text)
            return text
        return text + self._put(segment, piece_text)

    def leading_opener_length(self, text: str) -> int:
        """The length of a stock opener that starts the turn at the head of `text`, else 0.

        On a `tts` turn `_stream_llm_pass` cuts that opener off as its own segment before it
        cuts the first clause. The emitter then holds and drops it, and the first clause is
        measured from the answer's start, as `SpeechSegmenter` measures the first Token, so the
        first Token and the first TTS segment still end at the same character. Measured with the
        opener in place, the clause would be cut too early in the answer, and the segmenter would
        wait for the end of the sentence. Always 0 without a gate.
        """
        if self._filler is None or self._first_seen or self._state.emitted:
            return 0
        head = SentenceBoundaryDetector().feed_segments(text)
        if head and self._filler.is_opener(head[0]):
            return len(head[0])
        return 0

    @staticmethod
    def _is_whole_sentence(piece_text: str) -> bool:
        """False for a first clause cut at a comma, semicolon, colon or dash.

        Such a clause starts a longer sentence, and removal never splits a sentence.
        """
        return piece_text.rstrip("\"')}]")[-1:] not in {",", ";", ":", "-", "–", "—"}

    def _drop(self, kind: Literal["opener", "closing"], segment: str) -> None:
        """Drop a held filler sentence as the slop gate drops a stripped one, and log it."""
        self._pending_sep += segment[: len(segment) - len(segment.lstrip())]
        logger.info(
            "[FILLER] dropped=%s session=%s pass=%d", kind, self._session_id, self._pass_num
        )

    def _put(self, segment: str, piece_text: str) -> str:
        """Emit one gated sentence: account for it and return it with its separator."""
        lead = segment[: len(segment) - len(segment.lstrip())]
        sep = self._pending_sep + lead
        self._pending_sep = segment[len(segment.rstrip()) :]
        if not self._state.emitted:
            # First text of the turn: no leading whitespace.
            sep = ""
        elif not self.emitted_text and not sep:
            # First text of a later pass, which began without any whitespace: keep the
            # pre-existing single-space pass joint.
            sep = " "
        text = sep + piece_text
        self._state.emitted += text
        self.emitted_text += text if self.emitted_text else piece_text
        return text


@dataclass(slots=True)
class _PreTurnResult:
    """What the capability pre-LLM step decided, read by the turn after it.

    `answered` is True when the turn is complete without the model. `utterance` is the text
    the rest of the turn routes and decodes: the user message, or the remainder after a
    handled leading "yes". The session keeps the whole user message either way.

    `used` collects the capability of every call the turn made, on either path, in order and
    without repeats, for the one `record_turn` the turn reports.
    """

    utterance: str
    answered: bool = False
    used: list[str] = field(default_factory=list)

    def note_records(self, records: Sequence[ActionRecord]) -> None:
        """Add the capabilities of `records` that `used` does not hold yet."""
        for record in records:
            if record.capability not in self.used:
                self.used.append(record.capability)


@dataclass(slots=True)
class _ActionsOutcome:
    """What the model-path capability step decided; `result` is None when nothing was decoded."""

    result: ActionResult | None = None


@dataclass(frozen=True, slots=True)
class CapabilityOnlyTurn:
    """What `ConversationHandler.handle_capability_only` made of one message at the off level.

    `handled` says whether the host's model-free step answered the message, so the caller
    does not have to infer it from the shape of `events`. An unhandled message can still
    carry events: the session's in-turn payloads that the pre-LLM step drained, such as the
    `action_resolved` of a proposal the message superseded. They are the host's, and every
    connected client needs them, whether or not the message is then refused.

    Attributes:
        handled: True when the message was answered and recorded as a turn.
        events: For a handled message, the turn's events in the order
            `handle_message_streaming` yields them (tool-event pairs and drained payloads,
            the reply as Tokens, then one Complete). For an unhandled one, only the drained
            payloads as `WSEvent`s, in order, with no Token and no Complete.
    """

    handled: bool
    events: tuple[StreamEvent, ...]


# Statuses whose completed tool event carries no `error`: the call ran, or waits for a yes.
_NON_ERROR_STATUSES = frozenset({"ok", "pending_confirmation"})

# The user side of a decision made on screen, as it enters the session's history. A decision
# arrives as a button press, not as words, so the entry says so rather than inventing speech;
# and history keeps its user/assistant alternation, which chat templates require.
_DECISION_NOTES: dict[str, str] = {
    "approve": "(Approved on screen.)",
    "reject": "(Rejected on screen.)",
}


def _capability_tool_events(
    record: ActionRecord, redact: Callable[[str], str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the `tool_call_started` and `tool_call_completed` pair for one capability call.

    The field set is `_dispatch_tool_with_observability`'s, plus `capability` and `risk` on the
    first and `capability` and `status` on the second, plus `tool_event_fields` for each
    phase. Capability calls never pass through `_dispatch_tool`, so this is their only source
    of the pair. The host already redacts summaries and reasons; they pass through `redact`
    again here because these payloads go to every connected client.
    """
    outcome = record.outcome
    error: str | None = None
    if outcome.status not in _NON_ERROR_STATUSES:
        error = redact(f"{outcome.status}: {outcome.reason or outcome.summary}")
    started = {
        "type": "tool_call_started",
        "tool_call_id": record.tool_call_id,
        "name": record.tool,
        "args_summary": redact(record.args_summary),
        "capability": record.capability,
        "risk": record.risk,
        **tool_event_fields(record, "started", redact=redact),
    }
    completed = {
        "type": "tool_call_completed",
        "tool_call_id": record.tool_call_id,
        "name": record.tool,
        "duration_ms": record.duration_ms,
        "result_summary": redact(outcome.summary),
        "error": error,
        "capability": record.capability,
        "status": outcome.status,
        **tool_event_fields(record, "completed", redact=redact),
    }
    return started, completed


class ConversationHandler:
    """Handles conversations with knowledge graph integration.

    Uses MCP-like tool access pattern:
    - LLM decides autonomously when to query or extract
    - Tools available: query_knowledge_graph, extract_knowledge
    - No separate intent classification (LLM is smart enough)
    """

    def __init__(
        self,
        config: KnowledgeConfig,
        graph_store: GraphStore,
        extraction_pipeline: ExtractionPipeline,
        retriever: KnowledgeRetriever,
        llm_provider: StreamingLLMProvider,
        conventions_loader: ConventionsLoader,
        tool_usage_tracker: ToolUsageTracker | None = None,
        debug_logger: DebugJSONLLogger | None = None,
        budget_planner: ContextBudgetPlanner | None = None,
        vault_writer: VaultWriterProtocol | None = None,
        invalidation_bus: InvalidationBus | None = None,
        now_fn: Callable[[], datetime] | None = None,
        hydration_clock: HydrationClock | None = None,
        session_origin: str = "real",
        extraction_dispatcher: ExtractionDispatcher | None = None,
        register_prompt: str | None = None,
        filler_gate: FillerGate | None = None,
    ) -> None:
        """Initialize conversation handler.

        Args:
            config: Knowledge system configuration
            graph_store: Neo4j graph store
            extraction_pipeline: Pipeline for automatic knowledge extraction.
            retriever: Pre-built knowledge retriever (supports hybrid retrieval).
            llm_provider: LLM inference provider (StreamingLLMProvider).
            conventions_loader: ConventionsLoader for vault-root MIST.md auto-load
                (ADR-014). Inserted as a user message in every turn's prompt between
                system messages and conversation history.
            tool_usage_tracker: Optional tracker for recording tool calls for
                skill derivation. When None, tool usage is not recorded.
            debug_logger: Optional DebugJSONLLogger for per-turn structured
                observability. Produced by `DebugJSONLLogger.from_env()`; when
                `MIST_DEBUG_JSONL` is unset the logger yields no-op records.
            budget_planner: Optional ContextBudgetPlanner (Cluster 6). When
                None and `config.context_budget.enabled` is True, one is
                constructed from `config.context_budget`. When disabled,
                retrieval is not pruned and the history strategy selects the
                window with no token limit.
            vault_writer: Optional VaultWriterProtocol (Cluster 8 Phase 5).
                When set, `end_session` renders one synthesis-only session
                note (R1.3.1). None disables the vault layer entirely.
            invalidation_bus: Optional InvalidationBus (Phase 3 Task 21). When
                set, the handler subscribes `_on_vault_rebuild` to receive
                vault-change events from the filewatcher and evict stale
                `_mist_context_cache` entries. When None, no subscription is
                registered and the cache is not driven by vault edits.
            now_fn: Injectable clock returning a tz-aware datetime. Used at the
                C-pattern user-snapshot writeback (`_maybe_refresh_user_vault`)
                to stamp `rendered_at`. Defaults to `lambda: datetime.now(UTC)`
                (real wall-clock -- unchanged production behavior). The replay
                path injects a FIXED clock so the user-snapshot timestamp is
                reproducible and the greedy chat reply does not diverge run to
                run (wired in `backend.factories.build_conversation_handler`).
            hydration_clock: B2. When present, `_record_turn_event` stamps the
                CORPUS's authored timestamp for `(session_id, turn_index)`
                instead of reading a clock, so a hydration run reproduces the
                golden log's gap ladder rather than collapsing 87 turns onto
                the moment the run happened. None in production and in eval;
                only a hydration-isolated process builds one (wired in
                `backend.factories.build_hydration_clock`).
            session_origin: Provenance forwarded to `EventStore.start_session`
                (R1.4 Task 10, closing a gap T3 left open -- the `origin`
                column existed but nothing ever set it). "real" (default)
                is genuine usage; the eval harness / probe traffic sets
                "test" via `MIST_SESSION_ORIGIN`, wired in
                `KnowledgeConfig.event_store.session_origin` ->
                `backend.factories.build_conversation_handler`.
            extraction_dispatcher: Optional T2a extraction-backlog dispatcher.
                When set, a recorded turn only WAKES the dispatcher, which
                extracts it out of process in log order; no in-process
                extraction task is created. When None (admin scripts, benches,
                most tests), the in-process `_extract_knowledge_async` path runs
                exactly as before. May also be attached after construction with
                `attach_extraction_dispatcher`.
            register_prompt: The fixed register line every turn shares (how
                MIST speaks and addresses the user), built by the caller; the
                handler only places it. Placed in the stable prefix right after
                the persona block and charged as fixed cost, because it is the
                same on every turn and so belongs to the cached prefix. None
                adds nothing. The per-turn ask for a short spoken reply is a
                separate `register` delta part, not this.
            filler_gate: The patterns of the filler backstop at the stream gate
                (`_PassEmitter`), which drops a stock opener or a generic closing
                offer from a model pass. A value, not an external system. When
                None and `config.filler_backstop` is on, the default gate is
                built; when None and it is off, model passes stream as written.
        """
        self._register_prompt = register_prompt
        if filler_gate is None and config.filler_backstop:
            filler_gate = FillerGate.default()
        self._filler_gate = filler_gate
        self.config = config
        # Injectable clock (DI seam). Default = real wall-clock so production
        # behavior is unchanged; the replay path supplies a fixed value.
        self._now_fn: Callable[[], datetime] = now_fn or (lambda: datetime.now(UTC))
        # B2: authored per-turn timestamps for a hydration run. None in
        # production and in eval; only a hydration-isolated process builds one.
        self._hydration_clock = hydration_clock
        # R1.4 Task 10: provenance forwarded to EventStore.start_session so
        # harness/probe traffic can be excluded from an R1.6 rebuild.
        self._session_origin = session_origin
        self.graph_store = graph_store
        self._extraction_pipeline = extraction_pipeline
        self.retriever = retriever
        self._conventions_loader = conventions_loader
        self._tool_usage_tracker = tool_usage_tracker
        self._debug_logger = debug_logger

        # Cluster 8 Phase 5: optional vault layer write integration. When set,
        # end_session renders one synthesis-only session note via
        # VaultWriter.write_session_note. None means vault layer disabled.
        # R1.3.1: the per-turn append retired with the DERIVED_FROM->VaultNote
        # contract (ADR-011 amended) -- the vault is written once, at session
        # end, not on every turn.
        self._vault_writer = vault_writer

        # Maps external session_id -> pre-allocated vault note path. Filled
        # lazily on first turn via vault_writer.session_path(...). Stable
        # for the session lifetime.
        self._vault_paths: dict[str, str] = {}

        # In-flight background extraction tasks (task -> session_id). Strong
        # references keep them GC-safe; end_session drains a session's tasks
        # before the Summary/status flip, and aclose() drains everything at
        # shutdown so cancellation cannot land mid commit-protocol (which
        # would retire a belief without writing its successor).
        self._extraction_tasks: dict[asyncio.Task, str] = {}
        # Always-on extraction-failure counter (independent of the
        # MIST_DEBUG_JSONL gate) so a persistent failure is countable.
        self._extraction_failures: int = 0
        # T2a: when attached, recorded turns go to the extraction backlog
        # instead of an in-process task. See `attach_extraction_dispatcher`.
        self._extraction_dispatcher: ExtractionDispatcher | None = None
        if extraction_dispatcher is not None:
            self.attach_extraction_dispatcher(extraction_dispatcher)

        # Cluster 6: budget-aware context assembly. Planner constructed from
        # config when not injected; legacy behavior preserved when disabled.
        if budget_planner is not None:
            self._budget_planner: ContextBudgetPlanner | None = budget_planner
        elif getattr(config, "context_budget", None) and config.context_budget.enabled:
            self._budget_planner = ContextBudgetPlanner(config.context_budget)
        else:
            self._budget_planner = None

        # Prompt layout settings and the history strategy. With the planner
        # disabled the strategy still chooses the history window (with no
        # token limit), so the stepped window keeps the prompt cache-stable
        # either way.
        if self._budget_planner is not None:
            self._context_budget_config = self._budget_planner.config
            self._history_strategy = self._budget_planner.history_strategy
            self._prompt_counter = self._budget_planner.counter
        else:
            self._context_budget_config = (
                getattr(config, "context_budget", None) or ContextBudgetConfig()
            )
            self._history_strategy = get_history_strategy(
                self._context_budget_config.history_strategy
            )
            self._prompt_counter = ApproximateTokenCounter()
        # Session id -> the previous turn's `PromptLayout.prefix_fingerprint`,
        # to detect and name a stable-prefix change (see `_note_prefix_change`).
        self._prefix_fingerprints: dict[str, tuple[tuple[str, str], ...]] = {}

        # LLM provider (replaces ChatOllama)
        self._provider = llm_provider

        # R1.3.1: session-end synthesis, sourced from event-store turns rather
        # than live session state, so the same synthesizer instance also
        # serves Task 6's startup catch-up (no in-memory session to read from
        # there). Public attribute -- catch-up reaches this instance instead
        # of constructing a second one.
        self.session_synthesizer = SessionSynthesizer(
            llm_provider,
            temperature=self.config.llm.conversation_temperature,
            max_tokens=self.config.llm.conversation_max_tokens,
        )

        # Tool configuration
        self._tool_schemas = KNOWLEDGE_TOOL_SCHEMAS

        # Active sessions
        self.sessions: dict[str, ConversationSession] = {}

        # Event store (Layer 1) -- append-only conversation log
        self.event_store: EventStore | None = None
        es_config = config.event_store
        if es_config.enabled:
            try:
                self.event_store = EventStore(db_path=es_config.db_path)
                self.event_store.initialize()
                # R1.4 Task 7 built `ensure_initial_epoch` (SEVEN unit tests in
                # `TestEnsureInitialEpoch`, all correct, idempotent) and never
                # called it from production --
                # verified 2026-08-01: a repo-wide grep found the method only
                # in `store.py` and its own test module, and the live
                # `epoch_ledger` held 0 rows despite R1.4's record stating a
                # provisional epoch had been written. `rebuild()` reads
                # `epoch["activated_at"]` and the stamp triple, so with no row
                # there is nothing for R1.6's `live == rebuilt` closure to
                # rebuild against.
                #
                # Here rather than in `mist_admin.py`, which also constructs an
                # EventStore: this is the one path production always takes, and
                # the CLI's is only taken when someone runs a subcommand.
                #
                # `now_iso` from the injected clock, never a clock read inside
                # the store -- the method's own docstring records why (R1.3.1
                # shipped a `datetime.now()` fallback that drifted across UTC
                # midnight and mis-dated the only note MIST had ever written).
                # `_now_fn` is assigned well above this block, so it is bound.
                #
                # Inside this `try` deliberately: every realistic failure mode
                # (a broken/unwritable SQLite file) already fails
                # `initialize()` one line up, so a separate handler would guard
                # against nothing while adding a bare `except Exception` the
                # error-handling convention forbids.
                # Stamps passed EXPLICITLY from the config this process is
                # actually stamping writes with. Left to its defaults,
                # `ensure_initial_epoch` performs a SECOND, independent
                # `KnowledgeConfig.from_env()` read inside the store, and writes
                # the BARE `config.model_hash` -- while `build_curation_pipeline`
                # stamps edges with the composed form. Review finding L4
                # (2026-08-02): the epoch triple and the writer triple differed
                # on 2 of 3 fields, and since `LogRegenerator` keys the
                # extraction cache off the EPOCH row, that is a permanent
                # `ColdCacheError` on every rebuild rather than a mislabel.
                from backend.knowledge.version_stamps import compose_model_hash

                self.event_store.ensure_initial_epoch(
                    now_iso=self._now_fn().isoformat(),
                    ontology_version=self.config.ontology_version,
                    extraction_version=self.config.extraction_version,
                    model_hash=compose_model_hash(self.config),
                )
                logger.info("Event store enabled at %s", self.event_store.db_path)
            except Exception as e:
                logger.error("Failed to initialize event store: %s", e, exc_info=True)
                self.event_store = None

        # Cluster 3: MistContext cached per session for persona injection.
        # Populated on first handle_message for a given session; stable until
        # clear_session or process restart.
        self._mist_context_cache: dict[str, MistContext] = {}

        # Phase 3 Task 21: optional InvalidationBus subscription.
        # When set, _on_vault_rebuild is called after each vault-file edit
        # (filewatcher -> bus) to evict stale cache entries.
        self._invalidation_bus: InvalidationBus | None = invalidation_bus
        if invalidation_bus is not None:
            invalidation_bus.subscribe(self._on_vault_rebuild)

        # Cluster 3: response post-filter for slop patterns
        self._slop_detector = SlopDetector()
        self._slop_max_regen_attempts = 2

        # Source of `TurnScope.turn_index`. Per-turn state (the ADR-017
        # FE-bound event buffer, session id, turn index, retrieval trace)
        # lives on the `TurnScope` each turn creates, not on this shared
        # handler, so overlapping turns cannot see each other's events or
        # trace. The counter itself stays handler-wide and monotonic: a
        # session's graph seeds keep the values they had when the index was a
        # handler attribute.
        self._turn_indices = itertools.count(1)

        # Capabilities: None until `attach_capability_host`, and every turn is today's turn
        # while it is None. `_capability_history` holds, per session, the history entries of
        # decisions made between turns (`decide_proposal`), merged at the next turn's start.
        # `_capability_tiers` serves the action decode; while it is None no turn is routed.
        self._capability_host: CapabilityTurnPort | None = None
        self._capability_tiers: TierProviders | None = None
        self._capability_history: dict[str, list[tuple[str, str]]] = {}
        # `TurnScope.turn_index` of each streamed turn a capability's template answered with no
        # model pass, so `commit_turn` records it as `answered_by="capability"` and keeps it out
        # of extraction. Held here rather than on `TurnScope` because the scope is the contract
        # the realtime controller shares; `commit_turn` removes the index, and the text path
        # removes it again in its `finally` for a turn that never commits.
        self._capability_answered_turns: set[int] = set()

        # The memory read path: None until `attach_memory_read_path`, and every turn runs the
        # vault auto-inject while either is None. `_memory_serving` gives the serving profile
        # of the moment, read once at each turn's start.
        self._memory_fetcher: MemoryFetcher | None = None
        self._memory_serving: Callable[[], ServingProfile] | None = None

        logger.info("ConversationHandler initialized with model: %s", llm_provider.model)

    async def _handle_query_knowledge_graph(
        self,
        scope: TurnScope,
        /,
        query: str,
        entity_types: list[str] | None = None,
        relationship_types: list[str] | None = None,
        limit: int = 20,
        verbosity: str = "compact",
    ) -> str:
        """Execute the query_knowledge_graph tool.

        ADR-017 Wave 2: on successful retrieval with at least one fact,
        appends a graph_subgraph WS event to `scope`'s buffer, seeded with
        `scope.graph_seed`, so the FE graph form can render the focal +
        neighbors. Empty retrievals skip the emit (the FE keeps prior
        graphData).

        `scope` is positional-only, like every tool handler's, which keeps
        it out of the keyword namespace the LLM's arguments arrive in: a
        model-supplied `scope` argument fails with a `TypeError` naming the
        positional-only parameter.

        LLM-context split (BE/FE differentiation):
        - 'compact' (default): the LLM-facing result is the focal entity
          plus a deduped neighbor-label list (up to 6). Optimizes for
          context budget. MIST chains a follow-up query for entity-specific
          detail.
        - 'full': the LLM-facing result is the legacy formatted_context
          with every fact verbatim. Use when answering a single-turn
          detailed question where chaining isn't practical.

        In both modes the FE receives the same graph_subgraph payload.
        """
        if verbosity not in ("compact", "full"):
            raise ValueError(f"invalid verbosity: {verbosity!r}; must be 'compact' or 'full'")
        try:
            tool_result, result = await self._query_knowledge_graph(
                scope, query, entity_types, relationship_types, limit, verbosity
            )
        except Exception as e:
            logger.error("Error querying knowledge graph: %s", e)
            return f"Error searching knowledge graph: {e!s}"

        # Fed after the `try`, so no trace error can be caught there and
        # change the tool result the model gets.
        self._feed_trace(
            scope,
            lambda trace: trace.tool_retrieved(
                "query_knowledge_graph",
                call=scope.tool_call_index,
                limit=limit,
                candidates=result.candidates,
                unlisted_refs=(
                    _kg_compact_unlisted_refs(result.facts) if verbosity == "compact" else ()
                ),
            ),
        )
        return tool_result

    async def _query_knowledge_graph(
        self,
        scope: TurnScope,
        query: str,
        entity_types: list[str] | None,
        relationship_types: list[str] | None,
        limit: int,
        verbosity: str,
    ) -> tuple[str, RetrievalResult]:
        """Run the `query_knowledge_graph` retrieval; return the tool result and the retrieval."""
        filters = None
        if entity_types or relationship_types:
            filters = RetrievalFilters(
                entity_types=entity_types,
                relationship_types=relationship_types,
            )

        result = await self.retriever.retrieve(
            query=query, user_id=USER_ENTITY_ID, limit=limit, filters=filters
        )

        if result.total_facts == 0:
            return (
                f"No information found for query: '{query}'. "
                "You may want to ask the user about this topic."
            ), result

        # ADR-017 Wave 2: emit graph_subgraph alongside the textual
        # tool result so the FE renders the focal + depth-1 neighborhood
        # for this query. Seed RNG with session+turn for layout stability.
        graph_payload = _build_graph_subgraph_payload(result, seed=scope.graph_seed)
        if graph_payload is not None:
            scope.emit(graph_payload)

        if verbosity == "full":
            return result.formatted_context, result
        return _format_kg_compact_for_llm(result.facts), result

    async def _handle_query_vault(
        self,
        scope: TurnScope,
        /,
        query: str,
        limit: int = 5,
        display_hint: str = "auto",
    ) -> str:
        """Execute the query_vault tool.

        Routes the query through the existing retriever with
        force_intent='historical' so it lands on the vault sidecar
        exclusively (ADR-010 invariant 4 -- prose queries target vault,
        not graph). Emits a vault_results WS event with structured chunk
        data for FE rendering while returning the LLM-facing formatted
        text from the retriever.
        """
        if display_hint not in _VALID_VAULT_DISPLAY_HINTS:
            raise ValueError(
                f"invalid display_hint: {display_hint!r};"
                f" must be one of {sorted(_VALID_VAULT_DISPLAY_HINTS)}"
            )
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if limit < 1 or limit > 10:
            raise ValueError(f"limit must be between 1 and 10; got {limit}")

        try:
            tool_result, result, facts_before = await self._query_vault(
                scope, query, limit, display_hint
            )
        except Exception as e:
            logger.error("Error querying vault: %s", e)
            return f"Error searching vault: {e!s}"

        # Fed after the `try`, so no trace error can be caught there and
        # change the tool result the model gets.
        self._trace_vault_tool(scope, result, facts_before, limit)
        return tool_result

    async def _query_vault(
        self, scope: TurnScope, query: str, limit: int, display_hint: str
    ) -> tuple[str, RetrievalResult, list[RetrievedFact]]:
        """Run the `query_vault` retrieval.

        Returns the tool result, the retrieval, and the facts the retriever
        selected before the profile dedup, which the trace compares with the
        retrieval's facts after it.
        """
        result = await self.retriever.retrieve(
            query=query,
            user_id=USER_ENTITY_ID,
            limit=limit,
            force_intent="historical",
        )
        # The dedup below replaces `result.facts` with a new list, so this
        # one still names every fact the retriever selected.
        facts_before = result.facts

        # Zero-result short-circuit: skip the vault_results emit so the FE
        # keeps prior state, and signal absence to the LLM. Has to run
        # before the emit branch to avoid the "FE sees results panel +
        # LLM tells user no results" inconsistency.
        if result.total_facts == 0:
            return (
                (
                    f"No vault content found for query: '{query}'."
                    " You may want to ask the user about this topic."
                ),
                result,
                facts_before,
            )

        # The curated profile is ALWAYS-injected as its own block; the
        # tool path must mirror the auto-inject dedup or the body appears
        # twice in one prompt (deep review phase1-conversation-2). The
        # sidecar keeps the profile indexed on purpose -- only the
        # injection layer dedups.
        profile_path = self._resolve_user_profile_path()
        if profile_path is not None:
            is_profile = self._profile_fact_matcher(profile_path)
            kept = [f for f in result.facts if not is_profile(f)]
            if len(kept) != len(result.facts):
                result.facts = kept
                result.total_facts = len(kept)
                if not kept:
                    return (
                        (
                            f"No vault content found for query: '{query}'."
                            " You may want to ask the user about this topic."
                        ),
                        result,
                        facts_before,
                    )
                result.formatted_context = self.retriever.format_context(
                    kept, query, intent=result.intent
                )

        vault_facts = [f for f in result.facts if f.subject == "VaultNote"]
        if vault_facts:
            scope.emit(
                _build_vault_results_payload(
                    query=query,
                    facts=vault_facts,
                    display_hint=display_hint,
                    total_results=result.total_facts,
                )
            )
        return result.formatted_context, result, facts_before

    def _trace_auto_inject(
        self,
        trace: TurnTraceBuilder,
        attempted: bool,
        retrieval_result: RetrievalResult | None,
        *,
        memory: bool = False,
    ) -> None:
        """Feed the auto-inject outcome: skipped and why, or the candidates it saw.

        A None result after an attempt means the retrieval raised: the
        handler maps every auto-inject failure to None. `memory` marks a turn
        on the memory read path, which runs no auto-inject.
        """
        limit = self.config.auto_inject_limit
        if memory:
            trace.auto_inject_skipped("memory", limit=None)
        elif not attempted:
            reason = "disabled" if not self.config.auto_inject_docs else "short_message"
            trace.auto_inject_skipped(reason, limit=None)
        elif retrieval_result is None:
            trace.auto_inject_skipped("error", limit=limit)
        else:
            trace.auto_inject_ran(retrieval_result.candidates, limit=limit)

    def _trace_vault_tool(
        self,
        scope: TurnScope,
        result: RetrievalResult,
        facts_before: list[RetrievedFact],
        limit: int,
    ) -> None:
        """Feed one `query_vault` retrieval to the turn's trace, with its profile dedup."""
        self._feed_trace(
            scope,
            lambda trace: trace.tool_retrieved(
                "query_vault",
                call=scope.tool_call_index,
                limit=limit,
                candidates=result.candidates,
                deduped_refs=refs_removed(facts_before, result.facts),
            ),
        )

    def _feed_trace(
        self, scope: TurnScope | None, feed: Callable[[TurnTraceBuilder], None]
    ) -> None:
        """Run one feed against `scope`'s trace builder, if it has one.

        A no-op without a scope (a direct `_build_messages` call), on a scope
        with no builder (built outside `open_turn`, or already committed),
        or once the turn's trace has failed. The trace records a turn; it
        must never change or break one. A builder error marks the turn's
        trace failed, logged by class only so no fact text reaches the log,
        and later feeds this turn are skipped.
        """
        if scope is None or scope.trace is None or scope.trace_failed:
            return
        try:
            feed(scope.trace)
        except (TypeError, ValueError, KeyError) as exc:
            scope.trace_failed = True
            logger.error("[TRACE] Retrieval trace builder failed: %s", type(exc).__name__)

    def _turn_trace_payload(self, scope: TurnScope) -> dict[str, Any] | None:
        """Render `scope`'s trace for `retrieval_context["trace"]`.

        None when the scope has no builder. `trace_failed()` when a feed or
        the render failed, so the row still says a trace was attempted.
        """
        trace = scope.trace
        if trace is None:
            return None
        if scope.trace_failed:
            return trace_failed()
        try:
            return trace.build()
        except (TypeError, ValueError, KeyError) as exc:
            scope.trace_failed = True
            logger.error("[TRACE] Retrieval trace render failed: %s", type(exc).__name__)
            return trace_failed()

    async def _handle_switch_form(self, scope: TurnScope, /, form: str, reason: str) -> str:
        """Execute the frontend.switch_form tool.

        Appends a form_switch WS event with the target form + reason per
        the ADR-017 canonical shape. Returns a short summary to the LLM
        so the final-pass response can reference the switch contextually.
        """
        if form not in ("ring", "cloud", "graph"):
            raise ValueError(f"invalid form: {form!r}; must be one of ['ring', 'cloud', 'graph']")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string")
        scope.emit(
            {
                "type": "form_switch",
                "form": form,
                "reason": reason,
            }
        )
        return f"Switched to {form} form"

    async def _handle_summon_cards(
        self, scope: TurnScope, /, header: str, cards: list[dict[str, Any]]
    ) -> str:
        """Execute the frontend.summon_cards tool.

        Normalizes each card's pattern (default 'lines'), validates against
        the closed enum, then appends a cards_summon WS event to `scope`'s
        buffer per ADR-017 Wave 2. Returns a short string to the LLM so the
        final-pass response can reference what was displayed.
        """
        if not isinstance(cards, list) or not cards:
            raise ValueError("cards must be a non-empty list")
        normalized: list[dict[str, str]] = []
        for raw in cards:
            if not isinstance(raw, dict):
                raise ValueError(f"card must be an object; got {type(raw).__name__}")
            card_id = raw.get("id")
            label = raw.get("label")
            if not isinstance(card_id, str) or not card_id:
                raise ValueError("card.id must be a non-empty string")
            if not isinstance(label, str) or not label:
                raise ValueError("card.label must be a non-empty string")
            pattern = raw.get("pattern", "lines")
            if pattern not in _VALID_CARD_PATTERNS:
                raise ValueError(
                    f"invalid card.pattern: {pattern!r};"
                    f" must be one of {sorted(_VALID_CARD_PATTERNS)}"
                )
            normalized.append({"id": card_id, "label": label, "pattern": pattern})
        scope.emit({"type": "cards_summon", "panel": {"header": header, "cards": normalized}})
        return f"Displayed {len(normalized)} cards"

    async def _handle_dismiss_cards(self, scope: TurnScope, /) -> str:
        """Execute the frontend.dismiss_cards tool.

        Appends a cards_dismiss WS event (empty payload per ADR-017) to
        `scope`'s buffer. Returns a short string to the LLM.
        """
        scope.emit({"type": "cards_dismiss"})
        return "Dismissed cards panel"

    async def _dispatch_tool(self, scope: TurnScope, tool_call: LLMToolCall) -> str:
        """Dispatch a tool call to its handler, within the turn's `scope`.

        Raises ToolNotFoundError when the LLM calls a tool name not in the
        handler registry. The observability wrap catches and emits as a
        tool_call_completed with error set; the LLM-facing result is the
        sentinel string so the LLM can self-correct on the next turn.
        """
        handlers = {
            "query_knowledge_graph": self._handle_query_knowledge_graph,
            "query_vault": self._handle_query_vault,
            "frontend.switch_form": self._handle_switch_form,
            "frontend.summon_cards": self._handle_summon_cards,
            "frontend.dismiss_cards": self._handle_dismiss_cards,
        }
        handler = handlers.get(tool_call.name)
        if handler is None:
            raise _ToolNotFoundError(tool_call.name)
        return await handler(scope, **tool_call.arguments)

    async def _dispatch_tool_with_observability(
        self, scope: TurnScope, tool_call: LLMToolCall
    ) -> str:
        """Dispatch a tool call with FE-bound observability events.

        Appends tool_call_started before _dispatch_tool runs and
        tool_call_completed after (success or failure) into `scope`'s WS
        event buffer. Returns the tool result string; on exception,
        substitutes a "Tool error: ..." sentinel and records a sanitized
        error label on the completed event (type name + message; no
        repr() that could leak module paths or internal state).

        Duration via perf_counter to avoid wall-clock drift, in integer
        milliseconds. Events drain via handle_message_streaming as WSEvent
        yields per ADR-017 Wave 2.
        """
        # Propagate the provider-assigned id so FE events, message history,
        # and JSONL records all join on ONE tool_call_id (ADR-017 UUID
        # convention); mint only when the provider sent none.
        tool_call_id = tool_call.id or str(uuid.uuid4())
        scope.tool_call_index += 1
        scope.emit(
            {
                "type": "tool_call_started",
                "tool_call_id": tool_call_id,
                "name": tool_call.name,
                "args_summary": _summarize_tool_args(tool_call.name, tool_call.arguments),
            }
        )
        start = time.perf_counter()
        error: str | None = None
        try:
            tool_result = await self._dispatch_tool(scope, tool_call)
        except _ToolNotFoundError as exc:
            tool_result = (
                f"Tool not found: {exc.tool_name}." " Pick a tool from the registered catalog."
            )
            error = f"ToolNotFound: {exc.tool_name}"
        except Exception as exc:
            tool_result = f"Tool error: {type(exc).__name__}: {exc}"
            # Sanitized FE-facing error: type name + message only. repr(exc)
            # would leak module paths, internal kwargs, and Python frame
            # detail that the FE has no business displaying.
            error = f"{type(exc).__name__}: {exc}"
        duration_ms = int((time.perf_counter() - start) * 1000)
        scope.emit(
            {
                "type": "tool_call_completed",
                "tool_call_id": tool_call_id,
                "name": tool_call.name,
                "duration_ms": duration_ms,
                "result_summary": _summarize_tool_result(tool_call.name, tool_result),
                "error": error,
            }
        )
        return tool_result

    async def _run_dispatched_tool(self, scope: TurnScope, tool_call: LLMToolCall) -> str:
        """Run one dispatched tool to completion and put its result on `scope`.

        Runs as its own task (see `stream_turn`), so it finishes, and its
        result reaches `scope.tool_results` for the commit, even when the
        stream that dispatched it was cancelled. Tool usage is recorded here
        for the same reason.

        ADR-017 Wave 2: `_dispatch_tool_with_observability` emits
        tool_call_started before `_dispatch_tool` runs and
        tool_call_completed after (success or failure) into the scope's
        buffer; the stream drains them right after the tool returns.
        """
        tool_result = await self._dispatch_tool_with_observability(scope, tool_call)
        scope.tool_results.append(
            {
                "name": tool_call.name,
                "result": tool_result,
                "tool_call_id": tool_call.id,
            }
        )

        # Record tool usage for skill derivation
        if self._tool_usage_tracker is not None:
            from backend.knowledge.extraction.tool_usage_tracker import (
                ToolCallRecord,
                classify_tool_type,
            )

            self._tool_usage_tracker.record(
                ToolCallRecord(
                    tool_name=tool_call.name,
                    tool_type=classify_tool_type(tool_call.name),
                    context=str(tool_call.arguments)[:500],
                    success=not tool_result.startswith("Tool not found:"),
                    timestamp=datetime.now(UTC),
                    session_id=scope.session_id,
                    event_id="",
                )
            )
        return tool_result

    def get_or_create_session(self, session_id: str, user_id: str = "User") -> ConversationSession:
        """Get existing session or create new one."""
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationSession(session_id=session_id, user_id=user_id)
            logger.info(f"Created new session: {session_id}")

        return self.sessions[session_id]

    async def _get_or_fetch_mist_context(self, session_id: str) -> MistContext:
        """Return cached MistContext for the session or fetch + cache on miss.

        Fresh persona retrieval once per session lifetime; stable thereafter.
        Clear by calling clear_session(session_id) or restarting the handler.

        Failures from retrieve_mist_context (missing method, graph errors, etc.)
        fall back to an empty MistContext with a warning log so existing tests
        and callers with minimally-mocked retrievers remain green.
        """
        cached = self._mist_context_cache.get(session_id)
        if cached is not None:
            return cached
        try:
            ctx = await self.retriever.retrieve_mist_context()
        except AttributeError as e:
            # Legacy retriever without the method — fall back to empty persona.
            logger.warning(
                "retrieve_mist_context unavailable on retriever for session %s: %s; "
                "using empty persona.",
                session_id,
                e,
            )
            ctx = MistContext(
                display_name="MIST",
                pronouns="she/her",
                self_concept="",
                traits=[],
                capabilities=[],
                preferences=[],
            )
        self._mist_context_cache[session_id] = ctx
        return ctx

    async def _on_vault_rebuild(self, event: VaultChangeEvent) -> None:
        """Evict mist_context cache entries affected by a vault edit.

        Subscribed to InvalidationBus on __init__ (when bus is provided).
        Coordination guarantee: the filewatcher publishes AFTER the sidecar
        reindex and authored_by writeback complete, so the next mist_context
        fetch reads the edited file's current content.

        R1.3: a vault edit writes no graph facts, so this is purely a
        read-path concern -- the cached persona/profile prose is what goes
        stale, not any graph state.

        Eviction rules:
        - users/<user>.md  -> clear sessions whose user_id matches the stem
        - other paths      -> no-op (identity/* is graph-canonical; sessions/*,
          decisions/*, etc. do not affect the persona cache)
        """
        parts = event.path.parts

        if "users" in parts:
            user_id = event.path.stem
            # Targeted eviction: keep caches for sessions belonging to other users.
            # user_id is resolved from self.sessions, which is populated by
            # get_or_create_session (called on every handle_message). Sessions
            # with no entry in self.sessions have no associated user_id and are
            # left untouched (conservative: don't evict what we can't classify).
            stale_sids = {
                sid
                for sid, session in self.sessions.items()
                if session.user_id == user_id and sid in self._mist_context_cache
            }
            for sid in stale_sids:
                del self._mist_context_cache[sid]
            if stale_sids:
                logger.info(
                    "_on_vault_rebuild: users/%s.md edited; evicted %d session cache(s): %s",
                    user_id,
                    len(stale_sids),
                    sorted(stale_sids),
                )
            return

        # Other paths (sessions/*, decisions/*) do not affect mist_context.
        logger.debug("_on_vault_rebuild: path=%s; no mist_context eviction needed", event.path)

    def _build_request(
        self,
        *,
        call_site: str,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> LLMRequest:
        """Construct an LLMRequest and dump kwargs on Pydantic validation failure.

        Cluster 5 pre-validation observability: when the Pydantic BaseModel
        validator raises (e.g. a future Bug C-class tool_calls schema drift),
        this method emits a `phase: "llm_request_raw"` record containing the
        raw kwargs BEFORE re-raising. The record is gated on
        `MIST_DEBUG_LLM_REQUESTS=1`; when the gate is off this is a cheap
        no-op pass-through to `LLMRequest(**kwargs)`.

        `call_site` is a short string identifying the construction location
        (e.g. "chat.initial", "chat.final", "chat.regen"). It is only used as
        metadata on the debug record.
        """
        try:
            return LLMRequest(**kwargs)
        except Exception as exc:  # noqa: BLE001 — want to dump for any validation failure
            if self._debug_logger is not None:
                # Best-effort safe serialization: messages and tools may contain
                # objects that don't JSON-serialize cleanly, but _emit uses
                # default=str to stringify non-serializable values.
                self._debug_logger.record_llm_request_dump(
                    request_dict=kwargs,
                    error_message=repr(exc),
                    call_site=call_site,
                    session_id=session_id,
                )
            raise

    async def _post_filter_response(
        self,
        initial_response: str,
        messages: list[dict],
        session_id: str,
    ) -> str:
        """Scan LLM response for critical slop. On detection, regenerate with a strict
        rider up to _slop_max_regen_attempts times. Fallback after cap:
        SlopDetector.strip_fixable mechanical cleanup + WARNING log.

        Regeneration uses conversation_temperature - 0.2 (floor 0.3) to tighten
        constraint-following without going fully deterministic, and tools=None
        because style correction does not need tool calls.
        """
        current_response = initial_response if initial_response is not None else ""

        for _attempt in range(self._slop_max_regen_attempts):
            findings = self._slop_detector.detect(current_response, severity_floor="critical")
            if not findings:
                return current_response

            violation_names = sorted({f.pattern_name for f in findings})
            rider_content = (
                f"Your previous response contained slop patterns: {', '.join(violation_names)}. "
                f"Regenerate the same semantic answer without these patterns. "
                f"Remember the HARD RULES: no emoji, no symbols, no arrows, plain text only."
            )

            rider_messages = [
                *messages,
                {"role": "assistant", "content": current_response},
                {"role": "user", "content": rider_content},
            ]
            rider_temp = max(0.3, round(self.config.llm.conversation_temperature - 0.2, 10))
            rider_request = self._build_request(
                call_site="chat.regen",
                session_id=session_id,
                messages=rider_messages,
                tools=None,
                temperature=rider_temp,
                max_tokens=self.config.llm.conversation_max_tokens,
            )
            with llm_call_context(
                session_id=session_id,
                call_site="chat.regen",
                pass_num=_attempt + 1,
            ):
                rider_response = await self._provider.invoke(rider_request)
            current_response = rider_response.content or ""

        # Cap reached with critical findings still present
        logger.warning(
            "Slop post-filter cap reached (session=%s); falling back to strip_fixable",
            session_id,
        )
        return self._slop_detector.strip_fixable(current_response)

    def _gate_sentence_text(self, sentence: str, *, session_id: str) -> str:
        """Enforce the critical slop floor on one sentence-gated chunk.

        Streaming counterpart to `_post_filter_response`'s regenerate-the-
        whole-response loop: once a sentence has already been yielded to
        the caller (and, on the voice path, possibly already spoken),
        there is no "regenerate and try again" option left. A critical
        finding is mechanically stripped in place
        (`SlopDetector.strip_fixable`) and logged at WARNING with the
        matched pattern names; a clean sentence passes through unchanged.
        """
        findings = self._slop_detector.detect(sentence, severity_floor="critical")
        if not findings:
            return sentence
        violation_names = sorted({f.pattern_name for f in findings})
        logger.warning(
            "Streaming slop gate: critical pattern(s) %s stripped (session=%s)",
            violation_names,
            session_id,
        )
        return self._slop_detector.strip_fixable(sentence)

    def open_turn(self, request: TurnRequest) -> TurnScope:
        """Create the `TurnScope` for a turn that is starting.

        `next()` on the counter has no await around it, so two turns starting
        concurrently always get distinct indices. The session object is
        created here if it is new, but no history is written: the user's
        message reaches history only through `commit_turn`, so a turn
        cancelled without trace leaves none.

        Raises:
            ValueError: `request.origin` is `system`. No producer of
                MIST-initiated turns exists yet, and recording one as a user
                turn would put words in the user's mouth.
        """
        if request.origin == "system":
            raise ValueError("origin 'system' is reserved: nothing produces system turns yet")
        self.get_or_create_session(request.session_id, request.user_id)
        scope = TurnScope(
            session_id=request.session_id,
            turn_index=next(self._turn_indices),
            request=request,
        )
        if not request.held:
            scope.dispatch_gate.set()
        scope.trace = TurnTraceBuilder()
        return scope

    def prefetch(self, session_id: str, partial_text: str | None) -> None:
        """Hint that a turn for `session_id` is forming; returns at once.

        The turn controller calls this synchronously on speech start (`partial_text`
        None), each partial transcript and each endpoint candidate. With the memory
        read path attached and enabled, it schedules `MemoryFetcher.prefetch` on the
        running loop and returns before that runs, so a hint never delays the
        controller's mailbox. The fetcher keeps one prefetch per session, cancels one
        for older words, and serves the turn's fetch from it when the final words
        match; the turn never awaits it. Without a fetcher, or with memory disabled,
        there is nothing to prefetch.

        The task needs no reference kept here: `MemoryFetcher.prefetch` has no
        `await`, so it finishes in the step the loop already holds, and the fetch it
        starts runs in the fetcher's own tasks.
        """
        fetcher = self._memory_fetcher
        if fetcher is None or not self.config.memory.enabled:
            return None
        asyncio.get_running_loop().create_task(
            fetcher.prefetch(session_id, partial_text), name=f"memory-prefetch-hint-{session_id}"
        )
        return None

    async def _stream_llm_pass(
        self,
        request: LLMRequest,
        *,
        session_id: str,
        call_site: str,
        pass_num: int,
        state: StreamTurnState,
        first_clause_min_chars: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream one LLM pass, sentence-gating content through the slop filter.

        Consumes `self._provider.generate(request, stream=True)`: partial
        chunks carry content deltas only, and the terminal chunk
        (partial=False) carries tool_calls/finish_reason/usage/
        reasoning_content per the StreamingLLMProvider contract
        (backend/llm/provider.py). v1 fake-streamed the finished reply one
        character at a time; v2 streams the provider's real SSE and gates
        content on sentence boundaries (`SentenceBoundaryDetector`) so
        `SlopDetector` always inspects a complete sentence before anything
        reaches the caller, then runs it through `_gate_sentence_text`.
        The detector's `feed_segments` API is used rather than `feed`, so
        the whitespace the model wrote between sentences (newlines, blank
        lines before a list) is carried through as each Token's leading
        separator instead of being collapsed to one space.

        Pass-1 content that streams in before a tool-call decision is
        surfaced live, exactly like any other content -- it is not held
        back pending the final chunk. The pre-streaming code silently
        dropped this text from the user-visible reply (it went into the
        tool-call correlation message only); once the LLM can stream a
        token before it decides to call a tool, holding that token back
        would mean buffering the entire pass just to find out whether a
        tool call follows, which defeats the point of streaming and the
        provider's own content/tool_calls separation (tool-call fragments
        arrive via the delta's `tool_calls` field, never `content`, so what
        streams here is always human-directed text). This is pinned by
        `tests/unit/chat/test_handle_message_streaming.py`.

        Mutates `state` in place (async generators cannot `return` a
        value) with the pass's emitted text, tool_calls, finish_reason,
        usage, reasoning_content, time-to-first-token, and total duration.
        The caller reads `state` after this generator is exhausted.

        The provider stream is iterated inside `contextlib.aclosing`, so a
        cancellation or `aclose()` of this generator closes the provider's
        generator (and its HTTP stream) in the same task, not several loop
        ticks later in the asyncgen finalizer.

        With `first_clause_min_chars` set (a `tts` turn), the turn's first
        emission is cut at `find_clause_boundary` instead of the sentence end,
        so speech can start while the model is still writing the sentence.
        TTS cuts its first segment with the same function, so the first Token
        and the first segment end at the same character. "First" is read
        from `state.emitted`, which spans both passes: a pass 1 that only
        called a tool leaves the early cut to pass 2. The clause goes through
        the same slop gate as a sentence, and everything after it is
        sentence-gated as before.

        Args:
            request: The pass's LLM request.
            session_id: The turn's session, for logs.
            call_site: The pass's `llm_call_context` call site.
            pass_num: 1 for the initial pass, 2 for the post-tool pass.
            state: The turn's accumulator, mutated in place.
            first_clause_min_chars: The earliest index the first clause may
                be cut at; None keeps sentence gating throughout.

        Yields:
            Token events, `pass_num=pass_num`, for the first clause when one
            is cut early and for each gated sentence (including the trailing
            partial sentence flushed at end of stream).
        """
        gate = SentenceBoundaryDetector()
        emitter = _PassEmitter(
            lambda sentence: self._gate_sentence_text(sentence, session_id=session_id),
            state,
            pass_num,
            filler=self._filler_gate,
            session_id=session_id,
        )
        # Text held for the first clause while no Token of the turn exists;
        # it reaches `gate` only once the clause is out.
        clause_buffer = ""
        # Set once a leading opener is cut off the first clause (filler backstop only).
        opener_cut = False
        tool_calls: list[LLMToolCall] | None = None
        finish_reason: str | None = None
        usage: UsageMetadata | None = None
        reasoning_content: str | None = None
        t_start = time.monotonic()
        first_token_at: float | None = None

        def _feed(content: str) -> list[Token]:
            """Cut the first clause early while the turn has no Token yet, else
            sentence-gate.

            The clause segment takes the whitespace that follows it in the
            buffer, as a sentence segment does, so that whitespace becomes the
            next Token's separator. A clause the slop gate strips to nothing
            leaves the turn without a Token, so the next clause is cut early
            in its place.
            """
            nonlocal clause_buffer, opener_cut
            tokens: list[Token] = []
            if first_clause_min_chars is not None and not state.emitted:
                clause_buffer += content
                while not state.emitted:
                    # A leading stock opener is its own segment, so the first clause is
                    # measured from the answer, as the TTS segmenter measures it.
                    opener = emitter.leading_opener_length(clause_buffer)
                    if opener:
                        token = emitter.emit(clause_buffer[:opener])
                        clause_buffer = clause_buffer[opener:]
                        opener_cut = True
                        if token is not None:
                            tokens.append(token)
                        continue
                    # After an opener cut, the whitespace that followed it may arrive in a
                    # later chunk and start the buffer. TTS skips it before measuring, so the
                    # clause is measured past it too.
                    skip = len(clause_buffer) - len(clause_buffer.lstrip()) if opener_cut else 0
                    cut = find_clause_boundary(clause_buffer[skip:], first_clause_min_chars)
                    if cut is None:
                        return tokens
                    cut += skip
                    after = clause_buffer[cut:]
                    end = cut + len(after) - len(after.lstrip())
                    segment, clause_buffer = clause_buffer[:end], clause_buffer[end:]
                    token = emitter.emit(segment)
                    if token is not None:
                        tokens.append(token)
                content, clause_buffer = clause_buffer, ""
            for segment in gate.feed_segments(content):
                token = emitter.emit(segment)
                if token is not None:
                    tokens.append(token)
            return tokens

        with llm_call_context(session_id=session_id, call_site=call_site, pass_num=pass_num):
            async with aclosing(self._provider.generate(request, stream=True)) as chunks:
                async for chunk in chunks:
                    if chunk.partial:
                        if not chunk.content:
                            continue
                        if first_token_at is None:
                            first_token_at = time.monotonic()
                        for token in _feed(chunk.content):
                            yield token
                        continue
                    # Terminal chunk: content is always None by contract; everything
                    # else the partials did NOT carry lives here.
                    tool_calls = chunk.tool_calls
                    finish_reason = chunk.finish_reason
                    usage = chunk.usage
                    reasoning_content = chunk.reasoning_content

        # A first clause that never reached a boundary is sentence-gated with
        # the rest of the stream.
        if clause_buffer:
            for segment in gate.feed_segments(clause_buffer):
                token = emitter.emit(segment)
                if token is not None:
                    yield token
        for segment in gate.flush_segments():
            token = emitter.emit(segment)
            if token is not None:
                yield token
        # The filler backstop settles a sentence it still holds at the pass's end.
        token = emitter.finish()
        if token is not None:
            yield token

        duration_ms = (time.monotonic() - t_start) * 1000
        ttft_ms = (first_token_at - t_start) * 1000 if first_token_at is not None else None
        logger.info(
            "[STREAM] pass=%d session=%s ttft_ms=%s duration_ms=%.1f",
            pass_num,
            session_id,
            f"{ttft_ms:.1f}" if ttft_ms is not None else "n/a",
            duration_ms,
        )
        state.pass_text[pass_num] = emitter.emitted_text
        state.pass_tool_calls[pass_num] = tool_calls
        state.pass_finish_reason[pass_num] = finish_reason
        state.pass_usage[pass_num] = usage
        state.pass_reasoning[pass_num] = reasoning_content
        state.pass_ttft_ms[pass_num] = ttft_ms
        state.pass_duration_ms[pass_num] = duration_ms

    def _template_tokens(
        self, text: str, *, session_id: str, state: StreamTurnState, pass_num: int = 1
    ) -> list[Token]:
        """Split a templated reply into the Token events a model reply of that text would give.

        The text goes through the same sentence gate and slop filter as a streamed pass, as
        `pass_num` (a notice after pass 2 carries 2), and is added to `state.emitted`, so
        `Complete.final_response` stays the concatenation of every Token. The filler backstop
        does not apply: a template is authored text, not a model's.
        """
        gate = SentenceBoundaryDetector()
        emitter = _PassEmitter(
            lambda sentence: self._gate_sentence_text(sentence, session_id=session_id),
            state,
            pass_num,
            filler=None,
        )
        segments = [*gate.feed_segments(text), *gate.flush_segments()]
        return [token for segment in segments if (token := emitter.emit(segment)) is not None]

    async def _capability_pre_llm(
        self,
        host: CapabilityTurnPort,
        *,
        session_id: str,
        turn_id: str,
        received_at: float,
        state: StreamTurnState,
        result: _PreTurnResult,
    ) -> AsyncIterator[StreamEvent]:
        """Ask the host to answer the turn before the model, and stream what it answered.

        Runs `host.pre_llm` on `result.utterance`. A handled resolution yields a tool-event
        pair per record, its own and the session's drained in-turn payloads, then its reply as
        Tokens. A remainder (the text after a leading "yes") runs through `pre_llm` once more in
        the same turn, as the Design doc's pre-LLM order says; a remainder on that second
        resolution is not re-entered, because the first pass already popped the proposal.

        The session's in-turn payloads are drained after every `pre_llm` call, handled or not,
        because a superseded proposal buffers its `action_resolved` and then lets the turn
        continue.

        Mutates `result` (async generators cannot return a value): `answered` when no model
        call is needed, else `utterance` is the text the rest of the turn reads.
        """
        for attempt in (1, 2):
            resolution = await host.pre_llm(
                session_id, turn_id, result.utterance, received_at=received_at
            )
            if resolution is None or not resolution.handled:
                for payload in host.drain_events(session_id):
                    yield WSEvent(payload=payload)
                return
            result.note_records(resolution.records)
            for record in resolution.records:
                for payload in _capability_tool_events(record, host.redact):
                    yield WSEvent(payload=payload)
            for payload in (*resolution.events, *host.drain_events(session_id)):
                yield WSEvent(payload=payload)
            for token in self._template_tokens(
                resolution.reply or "", session_id=session_id, state=state
            ):
                yield token
            remainder = (resolution.remainder or "").strip()
            if not remainder:
                result.answered = True
                return
            if attempt == 2:
                logger.warning(
                    "Capability pre-LLM: a remainder on the second resolution is not re-entered"
                    " (session=%s)",
                    session_id,
                )
                result.answered = True
                return
            result.utterance = remainder

    async def _capability_actions(
        self,
        host: CapabilityTurnPort,
        *,
        session: ConversationSession,
        turn_id: str,
        received_at: float,
        pre: _PreTurnResult,
        outcome: _ActionsOutcome,
    ) -> AsyncIterator[StreamEvent]:
        """Route the turn through the host and run the actions its decode chooses.

        `plan_turn` reads `pre.utterance` (the remainder after a handled "yes", else the user
        message) and, as `recent`, the session's stored messages before this turn's user
        message. Neither carries retrieval, profile or memory text, so the decode prompt never
        holds the main prompt's context. A plan with no decode leaves the turn as today's, with
        no `run_actions` call.

        Otherwise each record yields its tool-event pair, then the result's payloads and the
        session's drained ones follow, all before any main-pass text: every call has its
        outcome before the model speaks.

        Mutates `outcome` (async generators cannot return a value) with the `ActionResult`, and
        `pre.used` with the records' capabilities.
        """
        session_id = session.session_id
        # `stream_turn` writes no history, so every stored message predates this turn's user
        # message; the decode receives the utterance separately.
        recent = [(m.role, m.content) for m in session.messages]
        plan = host.plan_turn(session_id, pre.utterance, recent, received_at=received_at)
        if plan.decode is None:
            return
        result = await host.run_actions(
            session_id, turn_id, pre.utterance, plan, self._capability_decoder(session_id)
        )
        outcome.result = result
        pre.note_records(result.records)
        for record in result.records:
            for payload in _capability_tool_events(record, host.redact):
                yield WSEvent(payload=payload)
        for payload in (*result.events, *host.drain_events(session_id)):
            yield WSEvent(payload=payload)

    def _capability_decoder(self, session_id: str) -> DecodeFn:
        """Bind the action decode to this turn's session, as the host's `DecodeFn`."""

        async def decode(request: ActionDecode) -> DecodeReply:
            return await self._run_capability_decode(request, session_id=session_id)

        return decode

    async def _run_capability_decode(self, decode: ActionDecode, *, session_id: str) -> DecodeReply:
        """Run one constrained action decode on the interaction tier and join its content.

        The tier's provider is read at call time, not at attach time, because the tier can
        go away between turns (a power level that forbids it, a model being reloaded). The
        decode sends no tools and switches thinking off (`enabled=False`): the JSON-schema
        grammar is the whole answer, and reasoning tokens would only delay it. It does not
        send a zero budget, which on Gemma 4 force-closes the thinking channel rather than
        turning thinking off.

        The stream is closed through `contextlib.aclosing` whichever way the loop ends, as
        `adaptive_thinking.py` closes its streams. When the host's decode timeout cancels this
        coroutine, the provider's HTTP stream therefore closes at once; llama-server has one
        slot, so an orphaned decode would otherwise hold back the turn's main pass.

        Raises:
            CapabilityUnavailableError: No capability tiers are attached, or the interaction
                tier has no provider now. `run_actions` turns it into its decode-failure notice.
        """
        tiers = self._capability_tiers
        provider = tiers.provider("interaction") if tiers is not None else None
        if provider is None:
            raise CapabilityUnavailableError("the interaction model tier is not available")
        request = self._build_request(
            call_site="chat.capability_actions",
            session_id=session_id,
            messages=[dict(message) for message in decode.messages],
            tools=None,
            response_schema=dict(decode.response_schema),
            thinking=ThinkingConfig(enabled=False),
            temperature=decode.temperature,
            max_tokens=decode.max_tokens,
        )
        parts: list[str] = []
        finish_reason: str | None = None
        with llm_call_context(session_id=session_id, call_site="chat.capability_actions"):
            async with aclosing(provider.generate(request, stream=True)) as stream:
                async for chunk in stream:
                    if chunk.content:
                        parts.append(chunk.content)
                    if not chunk.partial:
                        finish_reason = chunk.finish_reason
        return DecodeReply(content="".join(parts), finish_reason=finish_reason)

    async def handle_message(
        self, user_message: str, session_id: str, user_id: str = "User", max_history: int = 10
    ) -> str:
        """Handle a user message with autonomous tool use.

        T3/v2: thin consumer of `handle_message_streaming`, the canonical
        pipeline as of this change. Drains the stream and returns the
        terminal `Complete` event's `final_response`. Admin, bench, and
        hydration callers see identical behavior to the pre-v2
        implementation:

        - The hydration re-raise is unchanged in effect: when a hydration
          clock is attached, `handle_message_streaming` re-raises instead of
          catching, and that exception propagates out of the `async for`
          below exactly as it would out of any other iteration -- this
          method adds no try/except of its own.
        - On any other exception `stream_turn` takes its error path and
          `handle_message_streaming` commits the turn with outcome `error`
          (session messages, event-store record); this method never sees or
          handles that exception, it just receives the resulting Complete.

        LLM decides autonomously whether to:
        1. Query knowledge graph for context
        2. Extract knowledge from user message
        3. Both
        4. Neither (just respond)

        Args:
            user_message: User's message
            session_id: Session identifier
            user_id: User identifier
            max_history: Maximum conversation history to include

        Returns:
            Assistant's response
        """
        final_response = ""
        async for event in self.handle_message_streaming(
            user_message=user_message,
            session_id=session_id,
            user_id=user_id,
            max_history=max_history,
        ):
            if isinstance(event, Complete):
                final_response = event.final_response
        return final_response

    async def handle_message_streaming(
        self,
        user_message: str,
        session_id: str,
        user_id: str = "User",
        max_history: int = 10,
    ) -> AsyncIterator[StreamEvent]:
        """Streaming canonical conversation pipeline.

        T3/v2: this is now the canonical pipeline; `handle_message` is a
        thin consumer that joins this generator's output (see its
        docstring). v1 wrapped `handle_message` and fake-streamed the
        finished reply one character at a time, discarding the ~5s
        LLM-side streaming benefit the provider already offers
        (`StreamingLLMProvider.generate(..., stream=True)`,
        backend/llm/provider.py). v2 streams the provider's real SSE
        through `_stream_llm_pass`, gated to sentence boundaries so the
        slop filter always inspects a complete sentence.

        Retrieval, mist context injection, and message assembly are
        unchanged from pre-v2 `handle_message` (copied verbatim below).
        Tool dispatch is unchanged from pre-v2 too
        (`_dispatch_tool_with_observability`, tool usage tracking, message
        correlation) except that the resulting `tool_call_started` /
        `tool_call_completed` WS events are now yielded immediately after
        each dispatch instead of being buffered for one drain at the end
        of the turn -- the end-of-stream drain in `stream_turn` is now a
        safety net against an orphaned `tool_call_started`, not the
        primary delivery path.

        Since MIS-127 the pipeline itself is `stream_turn`, which writes
        nothing durable, and the recording is `commit_turn`; this method is
        `open_turn` + `stream_turn` + `commit_turn` for a typed message
        whose every token was delivered.

        Slop filtering is the one materially different piece. Pre-v2
        `_post_filter_response` could regenerate the entire response (up
        to `_slop_max_regen_attempts` times) when a critical pattern
        appeared, because nothing had left the process yet.
        `_stream_llm_pass` gates content into complete sentences and
        checks each one with `SlopDetector.detect(..., severity_floor=
        "critical")` as it streams; once a sentence has been yielded to
        the caller (and, on the voice path, possibly already spoken),
        whole-response regeneration is no longer an option. A clean
        sentence streams through unchanged; a sentence with a critical
        finding is stripped in place (`SlopDetector.strip_fixable`) with a
        WARNING logged naming the pattern(s). `_post_filter_response` (the
        regen loop) is kept as a method -- unused by this pipeline now, but
        still exercised directly by its own test coverage and available to
        any other caller that wants whole-response regeneration.
        `Complete.final_response` is exactly the concatenation of every
        Token piece this generator yields (both passes, and the error Token
        on the error path); that same string is what gets stored in session
        history and the event log -- there is no separate post-filter pass
        reconciling a different value. Token pieces carry the model's own
        inter-sentence whitespace (see `_stream_llm_pass`), so paragraph
        and list line breaks survive into all three. On a non-hydration
        exception the text "I encountered an error: ..." is streamed as a
        Token (after any sentences that already streamed, separated by a
        blank line) before Complete, so the user sees what is recorded.

        Pass-1 content streamed before a tool-call decision is surfaced to
        the caller live, pass_num=1, as it arrives -- see
        `_stream_llm_pass`'s docstring for why (briefly: the provider
        never mixes tool-call fragments into `content`, so anything that
        streams there is always human-directed text, and holding it back
        would mean buffering the whole pass just to find out whether a
        tool call follows). This is a deliberate behavior change from the
        pre-v2 code, which silently dropped pass-1 content from the
        user-visible reply on the tool-call path (kept only for the
        tool-call correlation message). Pinned by
        `tests/unit/chat/test_handle_message_streaming.py::TestPass1ContentBeforeToolCall`.

        With a capability host attached (`attach_capability_host`), the turn
        first asks `host.pre_llm`. A ringing item, a proposal decision or a
        fast-path intent is answered there: its tool events and its templated
        reply stream like a normal reply's, the turn is committed with no
        extraction, and no LLM call is made (`_capability_pre_llm`). Otherwise,
        with tiers attached too, the host routes the turn and runs the calls a
        constrained decode chooses (`_capability_actions`): calls that answer
        the turn alone stream their templated reply in place of the main
        passes; calls that also need an answer give today's passes an actions
        block and append their notices after the final text. With no calls the
        turn is today's, plus any decode-failure notice. Without a host the turn
        is today's. Either way `stream_turn`'s `try` covers prompt assembly
        too, so an exception from `_get_or_fetch_mist_context` or
        `_build_messages` gets the committed error turn.

        Thinking and Filler events are reserved for future iterations and
        are not emitted here.

        Args:
            user_message: User's message.
            session_id: Session identifier.
            user_id: User identifier.
            max_history: Maximum conversation history to include.

        Yields:
            WSEvent events (tool_call_started/completed etc., as they
            happen), Token events (one per gated sentence, pass_num 1 or
            2, plus one error Token on the error path), and a single
            terminal Complete event.
        """
        # MIS-127: `open_turn` + `stream_turn` + `commit_turn`. A text caller
        # that drains the stream delivered every token, so the turn commits
        # as `completed` (or `error` when the stream took its error path)
        # with the streamed text as delivered. The commit runs before
        # Complete is passed on, so a caller that stops at Complete still
        # finds the turn recorded. A caller that stops before Complete
        # commits nothing. That includes stopping at the error Token, which
        # the error path yields before Complete; before the split, the error
        # turn was recorded before that Token was yielded.
        scope = self.open_turn(
            TurnRequest(
                session_id=session_id,
                user_text=user_message,
                origin="text",
                channel="text",
                user_id=user_id,
                max_history=max_history,
            )
        )
        try:
            async with aclosing(self.stream_turn(scope)) as events:
                async for event in events:
                    if isinstance(event, Complete):
                        self.commit_turn(
                            scope,
                            TurnDelivery(
                                outcome="error" if scope.error is not None else "completed",
                                delivered_text=event.final_response,
                                stt_model=None,
                                tts_model=None,
                            ),
                        )
                    yield event
        finally:
            # `commit_turn` removes the turn's capability mark; a turn that
            # stopped before Complete commits nothing, so it is removed here.
            self._capability_answered_turns.discard(scope.turn_index)

    async def stream_turn(self, scope: TurnScope) -> AsyncIterator[StreamEvent]:
        """Run one opened turn's pipeline and stream its events; write nothing durable.

        Retrieval, prompt assembly, both LLM passes and tool dispatch, as
        `handle_message_streaming` describes. Session history and the event
        log are left untouched: the user's message is put into the prompt
        without being added to history, and everything the commit needs
        (generated text, tool calls and results, the context window, the
        retrieval result) is kept on `scope`. So a turn cancelled at any
        point leaves no trace until the caller decides how to commit it.

        Capabilities are the exception, because what they write has happened
        whatever becomes of this turn. Decisions made on screen since the
        last turn (`decide_proposal`) enter history before the prompt is
        built, and a capability call has its effect when it runs. With a host
        attached, the turn therefore waits for `scope.dispatch_gate` before
        its first host call, as tool dispatch waits for it, so a held turn
        makes no capability call and can still be cancelled without trace. A
        turn a capability's template answered is marked for `commit_turn`,
        which records it with `answered_by="capability"` and no extraction.

        Cancellation-safe: `CancelledError` and `GeneratorExit` pass through
        untouched (only `Exception` reaches the error path), nothing yields
        inside an `except` or `finally` block, so `aclose()` never raises
        `RuntimeError`, and each LLM pass is iterated inside
        `contextlib.aclosing` so the provider's stream closes in the same
        task.

        Args:
            scope: The scope `open_turn` returned.

        Yields:
            WSEvent, Token and a terminal Complete, as
            `handle_message_streaming` describes. On the memory read path, also
            one `MemoryContextEvent`: before the model's first token, or after
            the template's events when the capability step answers the turn.

        Raises:
            ValueError: `scope` was not created by `open_turn`.
        """
        if scope.request is None:
            raise ValueError("stream_turn needs a scope created by open_turn")
        session_id = scope.request.session_id
        user_message = scope.request.user_text
        user_id = scope.request.user_id
        max_history = scope.request.max_history
        # The monotonic time the turn started, from which capability calls
        # measure their `turn_ms`.
        received_at = time.monotonic()
        # Read once, so a host attached mid-turn changes only later turns.
        host = self._capability_host

        session = self.get_or_create_session(session_id, user_id)
        # The session's earlier user turns, oldest first, before this turn merges any decision
        # made on screen: a decision is a button press, not words, so it is no turn of the
        # user's. Their count is the memory request's per-session turn index.
        decision_notes = set(_DECISION_NOTES.values())
        prior_user_turns = [
            message.content
            for message in session.messages
            if message.role == "user" and message.content not in decision_notes
        ]

        # Decisions made on screen since the last turn enter history before
        # this turn's prompt is built, so they precede the user's message. In-memory
        # appends only: no I/O and no capability code, so this stays outside
        # the turn's `try`.
        for role, content in self._capability_history.pop(session_id, []):
            session.add_message(role, content)

        start = time.monotonic()
        state = scope.stream
        tool_calls_used = 0
        # Pass in flight, so an error Token carries the pass it interrupted.
        current_pass = 1
        # Set on the error path; yielded after the drain below, not from
        # inside the except block (see the comment there).
        error_token: Token | None = None
        pre = _PreTurnResult(utterance=user_message)
        # One id for every host call this turn makes, pre-LLM and model path.
        turn_id = str(uuid.uuid4())
        actions = _ActionsOutcome()
        retrieval_result: RetrievalResult | None = None
        mist_context: MistContext | None = None
        # A spoken turn waits on the model's first words, so it sends its
        # voice thinking setting on both passes. A budget of 0 switches thinking off
        # (`enabled=False`) instead of sending a zero budget: on Gemma 4 a zero
        # budget force-closes the thinking channel and the model writes its plan
        # into the spoken reply. Either way thinking is caller-set, which stops
        # `AdaptiveThinkingProvider` budgeting and retrying the pass. A typed
        # turn leaves thinking unset, as before.
        thinking: ThinkingConfig | None = None
        if scope.request.origin == "voice":
            voice_budget = self.config.llm.voice_thinking_budget_tokens
            thinking = (
                ThinkingConfig(budget_tokens=voice_budget)
                if voice_budget > 0
                else ThinkingConfig(enabled=False)
            )
        # One output limit for the turn: every model pass sends it, the planner
        # reserves it and the memory allowance is planned against it, so the
        # memory block and the prompt are sized to the same reply room. A typed
        # turn's limit includes the thinking budget (`LLMConfig.output_limit`).
        output_limit = self.config.llm.output_limit(scope.request.origin)
        first_clause_min_chars = (
            self.config.llm.voice_first_segment_min_chars
            if scope.request.channel == "tts"
            else None
        )

        # The memory read path, read once so an attach mid-turn changes only later turns.
        # With it, the turn fetches memory in place of the vault auto-inject.
        memory_fetcher = self._memory_fetcher
        memory_serving = self._memory_serving
        memory_on = (
            memory_fetcher is not None and memory_serving is not None and self.config.memory.enabled
        )
        memory_profile: ServingProfile | None = None
        memory_task: asyncio.Task[FetchOutcome] | None = None
        # The turn's fact-time, read once for the request and the date line.
        fact_time: datetime | None = None

        def memory_allowance(context: MistContext | None) -> int | None:
            """The delta allowance `_build_messages` will plan this turn's memory part against.

            The inputs are the prompt's as `_build_messages` builds them, apart from the
            capability actions block, which is not known until the capability step: a block
            planned smaller than this is repacked there.
            """
            planner = self._budget_planner
            if planner is None:
                return None
            voice_guide = self.config.persona_style == "voice_guide"
            if context is None:
                persona_text = None
                static_text = (
                    _CONVERSATION_IDENTITY_HEADER if voice_guide else _STATIC_IDENTITY_HEADER
                ) + _STATIC_SYSTEM_TEMPLATE_BODY
            else:
                persona_text = (
                    context.as_conversation_block()
                    if voice_guide
                    else context.as_system_prompt_block()
                )
                static_text = _STATIC_SYSTEM_TEMPLATE_BODY
            if host is not None:
                static_text = f"{static_text}\n{host.static_sentence()}"
            _, profile_block = self._load_user_profile_block()
            conventions_content = self._conventions_loader.load_vault_root()
            conventions_message = (
                self._conventions_loader.format_for_prompt(conventions_content)
                if conventions_content is not None
                else None
            )
            parts: list[TurnDeltaPart] = []
            if self.config.date_line and fact_time is not None:
                today = fact_time.astimezone(self.config.memory.tz).date()
                parts.append(
                    TurnDeltaPart(
                        kind="clock",
                        text=(
                            f"Today is {today.strftime('%A')}, {today.day} "
                            f"{today.strftime('%B')} {today.year}."
                        ),
                        prunable=False,
                    )
                )
            if scope.request is not None and scope.request.interruption_note is not None:
                parts.append(
                    TurnDeltaPart(
                        kind="interruption",
                        text=_INTERRUPTION_NOTES[scope.request.interruption_note],
                        prunable=False,
                    )
                )
            if (
                scope.request is not None
                and scope.request.origin == "voice"
                and scope.request.channel == "tts"
            ):
                parts.append(
                    TurnDeltaPart(kind="register", text=SPOKEN_REGISTER_TEXT, prunable=False)
                )
            return planner.delta_allowance(
                persona_text=persona_text,
                static_text=static_text,
                history=[],
                tools=self._tool_schemas,
                max_output_tokens=output_limit,
                extra_fixed_texts=[
                    t
                    for t in (self._register_prompt, conventions_message, profile_block)
                    if t is not None
                ],
                delta_parts=parts,
            )

        # The turn's `try` covers capability code, retrieval, the mist context
        # and prompt assembly as well as the passes: an unexpected exception
        # from any of them takes the error path below rather than escaping
        # the generator with the user's message unanswered.
        try:
            if memory_on and memory_fetcher is not None and memory_serving is not None:
                memory_profile = memory_serving()
                if memory_profile.level == "off":
                    off_tier = memory_profile.tier
                    self._feed_trace(
                        scope,
                        lambda trace: trace.memory_skipped("off", level="off", tier=off_tier),
                    )
                else:
                    # First in the turn, so the fetch runs beside the dispatch gate and the
                    # capability step. Under a hydration clock the fact-time is the corpus's
                    # authored time, keyed as `_record_turn_event` keys it; otherwise it is
                    # the handler's clock, and the event store is not read.
                    if self._hydration_clock is not None:
                        fact_time = self._resolve_recorded_at(
                            session_id, self._event_turn_index(session_id)
                        )
                    else:
                        fact_time = self._now_fn()
                    mist_context = await self._get_or_fetch_mist_context(session_id)
                    memory_request = MemoryRequest(
                        session_id=session_id,
                        conversation_id=session_id,
                        query_text=user_message,
                        now=fact_time,
                        recent_user_turns=tuple(prior_user_turns[-ANCHOR_TURNS:]),
                        turn_index=len(prior_user_turns),
                        conversation_start=not prior_user_turns,
                        budget_tokens=memory_allowance(mist_context),
                        serving=memory_profile,
                    )
                    memory_task = asyncio.create_task(memory_fetcher.fetch_outcome(memory_request))

            if host is not None:
                # A capability call has its effect when it runs, so a held
                # turn makes none until the controller releases it.
                await scope.dispatch_gate.wait()
                async for stream_event in self._capability_pre_llm(
                    host,
                    session_id=session_id,
                    turn_id=turn_id,
                    received_at=received_at,
                    state=state,
                    result=pre,
                ):
                    if (
                        isinstance(stream_event, WSEvent)
                        and stream_event.payload.get("type") == "tool_call_started"
                    ):
                        tool_calls_used += 1
                    yield stream_event

            if not pre.answered:
                # When pre-LLM handled a leading "yes" and left a remainder,
                # `pre.utterance` holds it for routing and the action decode;
                # retrieval and the prompt still read the whole user message.
                #
                # Auto-inject runs against the vault sidecar only, per ADR-010
                # invariant 4 ("No semantic read cross-pollination. Reasoning
                # queries target graph. Prose/history queries target vault
                # sidecar."). The vault carries canonical user-approved prose
                # (sessions, decisions, identity, user fact sheets) and
                # MIST-architecture documents. Graph traversal is the explicit
                # `query_knowledge_graph` tool's job.
                #
                # Pre-fix history: auto-inject was running against the merged
                # graph + vector + sidecar pipeline, which leaked graph hits
                # into pass 1's system prompt as "Relevant knowledge from your
                # graph (query: <user query>)". The model treated that framing
                # as a definitive search result, producing FN (skipped tool when
                # off-topic graph hits looked personal) and FP (tool-called when
                # any user-related graph fact surfaced for an unrelated query).
                # Bias compounded as the graph filled with extracted noise.
                #
                # `force_intent="historical"` bypasses the query classifier and
                # routes the retriever exclusively to the vault sidecar. Graph
                # is left untouched here — reserved for the tool path.
                #
                # A turn on the memory read path runs none: its memory block is
                # the turn's recall.
                auto_inject_enabled = (
                    not memory_on
                    and self.config.auto_inject_docs
                    and len(user_message.split()) >= 3
                )
                if auto_inject_enabled:
                    try:
                        retrieval_result = await self.retriever.retrieve(
                            query=user_message,
                            user_id=user_id,
                            limit=self.config.auto_inject_limit,
                            similarity_threshold=self.config.auto_inject_threshold,
                            session_id=session_id,
                            force_intent="historical",
                        )
                        logger.info(
                            "[AUTO-RAG] Vault-only retrieval: chunks=%d (intent=%s)",
                            retrieval_result.document_chunks_used,
                            retrieval_result.intent,
                        )
                    except Exception as e:
                        logger.error("[AUTO-RAG] Error during vault-only retrieval: %s", e)
                        retrieval_result = None
                # Fed after the retrieval's own `try`, so a trace error can never be
                # caught there and turn into a failed retrieval.
                self._feed_trace(
                    scope,
                    lambda trace: self._trace_auto_inject(
                        trace, auto_inject_enabled, retrieval_result, memory=memory_on
                    ),
                )

                if memory_task is None:
                    # A turn that started a fetch read it first, for the fetch's budget.
                    mist_context = await self._get_or_fetch_mist_context(session_id)

                # Capability actions on the model path. Without tiers there is
                # no decode to run, so the turn is not routed at all.
                if host is not None and self._capability_tiers is not None:
                    async for stream_event in self._capability_actions(
                        host,
                        session=session,
                        turn_id=turn_id,
                        received_at=received_at,
                        pre=pre,
                        outcome=actions,
                    ):
                        if (
                            isinstance(stream_event, WSEvent)
                            and stream_event.payload.get("type") == "tool_call_started"
                        ):
                            tool_calls_used += 1
                        yield stream_event
                    result = actions.result
                    if result is not None and result.records and not result.also_reply:
                        # The calls answer the turn: their template is the reply,
                        # and no main pass runs.
                        for token in self._template_tokens(
                            result.reply or "", session_id=session_id, state=state
                        ):
                            yield token
                        pre.answered = True

            if host is not None:
                # Once per turn, so the router's stickiness ages by turns.
                host.record_turn(session_id, pre.used)

            if pre.answered:
                # A command answered from a template: `commit_turn` records it
                # with no extraction scheduled, because the text is a command
                # and the reply a template, not knowledge.
                self._capability_answered_turns.add(scope.turn_index)
                if memory_task is not None and memory_profile is not None:
                    # No prompt reads the block, so the fetch is not waited for.
                    memory_task.cancel()
                    await asyncio.gather(memory_task, return_exceptions=True)
                    answered = memory_profile
                    self._feed_trace(
                        scope,
                        lambda trace: trace.memory_skipped(
                            "capability_answered", level=answered.level, tier=answered.tier
                        ),
                    )
                if memory_profile is not None:
                    # After the template's reply: the turn carried no memory, and says why.
                    # At power off no fetch ran, and the level is the reason.
                    yield MemoryContextEvent(
                        turn_id=turn_id,
                        level=memory_profile.level,
                        tier=memory_profile.tier,
                        budget_tokens=0,
                        tokens=0,
                        degraded_reason=(
                            "capability_answered" if memory_task is not None else None
                        ),
                        items=(),
                        standing=(),
                    )
            else:
                # On a turn whose calls also need an answer, the passes read
                # the actions block; with no calls the prompt is today's.
                action_result = actions.result
                memory_result: MemoryResult | None = None
                fit_memory: Callable[[int], MemoryResult | None] | None = None
                # The standing documents `_build_messages` places, for the memory event.
                standing: list[StandingSource] = []
                if memory_task is not None and memory_fetcher is not None:
                    outcome = await memory_task
                    memory_result = outcome.result
                    # The result the prompt was built with: the fetch's, its repack, or
                    # the block dropped for want of room.
                    memory_served = [memory_result]
                    fetcher = memory_fetcher

                    def fit_memory(budget_tokens: int) -> MemoryResult | None:
                        """A block within `budget_tokens`: one repack, then none at all."""
                        if len(memory_served) == 1:
                            repacked = fetcher.repack(outcome, budget_tokens)
                            memory_served.append(repacked)
                            if repacked.block_text:
                                return repacked
                        served = memory_served[-1]
                        stage = served.stage
                        dropped = replace(
                            served,
                            items=(),
                            block_text=None,
                            tokens=0,
                            degraded=True,
                            degraded_reason="context_budget",
                            stage=replace(
                                stage,
                                tokens=0,
                                degraded_reason="context_budget",
                                candidates=tuple(
                                    (
                                        replace(c, disposition="dropped_budget", item=None)
                                        if c.disposition == "injected"
                                        else c
                                    )
                                    for c in stage.candidates
                                ),
                            ),
                        )
                        memory_served.append(dropped)
                        return None

                layout = self._build_messages(
                    session,
                    max_history,
                    retrieval_result=retrieval_result,
                    mist_context=mist_context,
                    max_output_tokens=output_limit,
                    pending_user_message=user_message,
                    interruption_note=scope.request.interruption_note,
                    scope=scope,
                    origin=scope.request.origin,
                    channel=scope.request.channel,
                    capability_block=(
                        action_result.block
                        if action_result is not None and action_result.records
                        else None
                    ),
                    memory_result=memory_result,
                    fit_memory=fit_memory,
                    fact_time=fact_time,
                    standing=standing,
                )
                if scope.context_built is not None:
                    # The prompt is built: the caller's `context_built` mark ends here.
                    scope.context_built()
                carried: MemoryResult | None = None
                if memory_result is not None:
                    carried = memory_served[-1]
                    final_stage = carried.stage
                    self._feed_trace(scope, lambda trace: trace.memory_ran(final_stage))
                if memory_profile is not None:
                    # Before the model's first token, even for an empty block: the result the
                    # prompt was built with, or nothing at power off.
                    yield MemoryContextEvent(
                        turn_id=turn_id,
                        level=memory_profile.level,
                        tier=memory_profile.tier,
                        budget_tokens=carried.budget_tokens if carried is not None else 0,
                        tokens=carried.tokens if carried is not None else 0,
                        degraded_reason=carried.degraded_reason if carried is not None else None,
                        items=carried.items if carried is not None else (),
                        standing=tuple(standing),
                    )
                messages = list(layout.messages)
                scope.context_window = messages
                scope.retrieval_result = retrieval_result
                first_prompt = session_id not in self._prefix_fingerprints
                scope.prompt_stats = PromptStats(
                    prefix_tokens_est=layout.prefix_tokens_est,
                    history_tokens_est=layout.history_tokens_est,
                    delta_tokens_est=layout.delta_tokens_est,
                    prompt_tokens=None,
                    cached_tokens=None,
                    prefix_changed=self._note_prefix_change(session_id, layout.prefix_fingerprint),
                    history_compacted=layout.history_compacted,
                )
                # What must be new to the server's cache: the whole prompt when the session
                # has none cached or its prefix moved; otherwise the previous exchange, this
                # turn's delta and the user's words.
                counter = self._prompt_counter
                user_tokens_est = counter.count(user_message)
                if first_prompt or scope.prompt_stats.prefix_changed:
                    expected_uncached_est = (
                        layout.prefix_tokens_est
                        + layout.history_tokens_est
                        + layout.delta_tokens_est
                        + user_tokens_est
                    )
                else:
                    expected_uncached_est = (
                        counter.count_messages(session.get_history(2))
                        + layout.delta_tokens_est
                        + user_tokens_est
                    )

                # LLM autonomously decides to use tools
                logger.info(f"Processing message in session {session_id}")

                request = self._build_request(
                    call_site="chat.initial",
                    session_id=session_id,
                    messages=messages,
                    tools=self._tool_schemas,
                    temperature=self.config.llm.conversation_temperature,
                    max_tokens=output_limit,
                    thinking=thinking,
                )
                async with aclosing(
                    self._stream_llm_pass(
                        request,
                        session_id=session_id,
                        call_site="chat.initial",
                        pass_num=1,
                        state=state,
                        first_clause_min_chars=first_clause_min_chars,
                    )
                ) as pass1_events:
                    async for stream_event in pass1_events:
                        yield stream_event

                pass1_response = _pass_response(state, 1)
                # Pass 1 is the request this layout was built for; pass 2 adds
                # tool messages, so its counts describe a longer prompt.
                pass1_usage = state.pass_usage.get(1)
                if pass1_usage is not None:
                    scope.prompt_stats = replace(
                        scope.prompt_stats,
                        prompt_tokens=pass1_usage.prompt_tokens,
                        cached_tokens=pass1_usage.cached_prompt_tokens,
                    )
                    recorded_stats = scope.prompt_stats
                    self._feed_trace(
                        scope,
                        lambda trace: trace.prompt_recorded(
                            recorded_stats, expected_uncached_est=expected_uncached_est
                        ),
                    )

                if pass1_response is not None and pass1_response.tool_calls:
                    logger.info("[TOOLS] LLM made %d tool calls", len(pass1_response.tool_calls))

                    # A held turn may still be cancelled without trace, so it
                    # streams but dispatches nothing until the controller sets
                    # the gate. A cancel here dispatches and records nothing.
                    await scope.dispatch_gate.wait()

                    # Execute tool calls
                    for tc in pass1_response.tool_calls:
                        logger.info("[TOOLS] Executing tool: %s", tc.name)
                        logger.info("[TOOLS]   Args: %s", tc.arguments)

                        # Listed on the scope at dispatch, before the await, so a
                        # turn cancelled while the tool runs still records it.
                        scope.tool_dispatched = True
                        scope.tool_calls.append({"name": tc.name, "args": tc.arguments})

                        # Each tool runs as its own task held by the scope and is
                        # awaited through `asyncio.shield`: cancelling this stream
                        # (a barge-in) must not abandon a tool that may already
                        # have had effects. The controller waits for it with
                        # `scope.wait_tools` and commits its real result.
                        tool_task = asyncio.create_task(self._run_dispatched_tool(scope, tc))
                        scope.tool_tasks.append(tool_task)
                        tool_result = await asyncio.shield(tool_task)
                        for payload in scope.drain_ws_events():
                            if payload.get("type") == "tool_call_started":
                                tool_calls_used += 1
                            yield WSEvent(payload=payload)

                        # Log the result (truncated if too long)
                        result_preview = (
                            tool_result[:200] + "..." if len(tool_result) > 200 else tool_result
                        )
                        logger.info("[TOOLS]   Result: %s", result_preview)

                    # Build assistant message with tool_calls for correlation
                    assistant_msg = {
                        "role": "assistant",
                        "content": pass1_response.content or "",
                        "tool_calls": [tc.to_openai_dict() for tc in pass1_response.tool_calls],
                    }
                    messages.append(assistant_msg)

                    for result in scope.tool_results:
                        messages.append(
                            {
                                "role": "tool",
                                "content": result["result"],
                                "tool_call_id": result["tool_call_id"],
                            }
                        )

                    # Get final response with tool results
                    logger.info("[TOOLS] Generating final response with tool results...")
                    final_request = self._build_request(
                        call_site="chat.final",
                        session_id=session_id,
                        messages=messages,
                        temperature=self.config.llm.conversation_temperature,
                        max_tokens=output_limit,
                        thinking=thinking,
                    )
                    current_pass = 2
                    async with aclosing(
                        self._stream_llm_pass(
                            final_request,
                            session_id=session_id,
                            call_site="chat.final",
                            pass_num=2,
                            state=state,
                            first_clause_min_chars=first_clause_min_chars,
                        )
                    ) as pass2_events:
                        async for stream_event in pass2_events:
                            yield stream_event

                    logger.info(
                        "[TOOLS] Final response: %s...",
                        (state.pass_text.get(2) or "")[:100],
                    )

                # else: no-tool path -- pass 1 declined to tool-call, its
                # streamed content (already in state.emitted) is the final
                # answer. Vault-only auto-inject was already provided in pass
                # 1's context; graph access is reserved for the tool path that
                # pass 1 declined to take. Single LLM call — no pass 2.

                # T3/v2: slop filtering already happened inline, per gated
                # sentence, inside _stream_llm_pass -- state.emitted IS the
                # post-filter text. No separate post-filter call here (see the
                # docstring above for why whole-response regeneration is no
                # longer available once content has streamed). Recording is
                # `commit_turn`'s job, after the caller knows what was delivered.
                #
                # Each capability notice follows the final text, so the user
                # hears a pending, failed or undecoded action whatever the
                # model wrote about it.
                if action_result is not None:
                    for notice in action_result.notices:
                        for token in self._template_tokens(
                            notice, session_id=session_id, state=state, pass_num=current_pass
                        ):
                            yield token

        except Exception as e:
            # HYDRATION ABORTS; live recovers. Recording an error turn is right
            # when a human is on the other end: the error text is streamed to
            # them as a Token below, so the recorded turn is exactly what they
            # saw, and the transcript stays honest. During hydration it is
            # contamination: the turn would be written with the corpus's
            # AUTHORED timestamp and origin='real', making a fabricated "I
            # encountered an error" turn structurally indistinguishable from a
            # genuine one, and the `live == rebuilt` gate would compare it
            # without complaint. Worse, `handle_message` returns that string
            # NORMALLY, so `run_chat` scores the turn ok=True and `mist_admin
            # hydrate` reports "Complete".
            if self._hydration_clock is not None:
                raise
            logger.error(f"Error handling message: {e}", exc_info=True)
            error_msg = f"I encountered an error: {str(e)}"
            if host is not None:
                # Capability errors can carry a token or key in their text;
                # this text is streamed to the client and kept in history.
                error_msg = host.redact(error_msg)
            # Sentences that streamed before the failure have already reached
            # the user, so the error text is appended after them (as its own
            # paragraph) rather than replacing them. A commit of this turn
            # records the full concatenation of every Token, error included --
            # the same string `Complete.final_response` carries.
            error_text = ("\n\n" if state.emitted else "") + error_msg
            state.emitted += error_text
            scope.error = error_msg
            error_token = Token(text=error_text, pass_num=current_pass, is_error=True)
        finally:
            # A turn cancelled or failed before its prompt took the block leaves no fetch
            # running behind it. No yield here (see the docstring).
            if memory_task is not None and not memory_task.done():
                memory_task.cancel()

        # ADR-017 Wave 2 safety net: any WS event not already drained inline
        # above (normally none -- see the per-dispatch drain in the tool loop)
        # is drained here so tool_call_started never orphans a missing
        # tool_call_completed after the error path. Not in a `finally`: a
        # yield there would run while a cancellation propagates, handing the
        # consumer an event in place of its `CancelledError`, and a yield
        # after `GeneratorExit` makes `aclose()` raise `RuntimeError`. A
        # cancelled turn's undrained events stay on the scope.
        for payload in scope.drain_ws_events():
            if payload.get("type") == "tool_call_started":
                tool_calls_used += 1
            yield WSEvent(payload=payload)
        # The same net for the host's in-turn buffer, and outside a `finally`
        # for the same reason: a payload buffered before a capability call
        # raised still reaches this turn's client.
        if host is not None:
            for payload in host.drain_events(session_id):
                yield WSEvent(payload=payload)

        # The error Token is yielded here, after the drain, rather than from
        # inside the except block, so a consumer's `aclose()` at this yield
        # raises GeneratorExit outside the exception handler (not chained to
        # the provider error as its __context__).
        if error_token is not None:
            yield error_token

        duration_ms = (time.monotonic() - start) * 1000

        yield Complete(
            final_response=state.emitted,
            tool_calls_used=tool_calls_used,
            duration_ms=duration_ms,
        )

    async def handle_capability_only(self, text: str, session_id: str) -> CapabilityOnlyTurn | None:
        """Answer `text` from the capability host alone, for while gaming mode holds the GPU.

        Runs only `host.pre_llm`, through `_capability_pre_llm` (a ringing item, a proposal
        decision, the fast path), so no path here reaches the provider, retrieval or the
        action decode. A handled message is committed as `commit_turn` commits a streamed turn
        the pre-LLM step answered: history (after any decisions made on screen), the vault
        path, and the event-store row with `answered_by="capability"`, so no extraction is
        scheduled. A leading "yes" that resolved a proposal counts as handled even when its
        remainder is not, because the proposal already ran; the remainder gets no answer.

        A message nothing handles is not recorded: no history, no row, no turn index and no
        `record_turn`, so the caller can refuse it as before. The pre-LLM step may still have
        superseded a live proposal, which buffers its `action_resolved`. `drain_events` clears
        that buffer, so a later turn cannot send it; the result carries those payloads for the
        caller to send before its refusal, so no client keeps showing the proposal as waiting.

        Returns:
            None only when no host is attached. Otherwise a `CapabilityOnlyTurn`: handled, with
            the turn's events as `handle_message_streaming` yields them for the same turn
            (tool-event pairs and drained payloads, the reply as Tokens, then one Complete);
            or unhandled, with only the `WSEvent`s of the payloads the pre-LLM step drained.
        """
        host = self._capability_host
        if host is None:
            return None
        received_at = time.monotonic()
        state = StreamTurnState()
        pre = _PreTurnResult(utterance=text)
        events: list[StreamEvent] = []
        tool_calls_used = 0
        async for stream_event in self._capability_pre_llm(
            host,
            session_id=session_id,
            turn_id=str(uuid.uuid4()),
            received_at=received_at,
            state=state,
            result=pre,
        ):
            if (
                isinstance(stream_event, WSEvent)
                and stream_event.payload.get("type") == "tool_call_started"
            ):
                tool_calls_used += 1
            events.append(stream_event)
        # `_capability_pre_llm` replaces `utterance` only after a handled resolution that left a
        # remainder; a remainder is a strict suffix of the message, so it never equals it.
        if not pre.answered and pre.utterance == text:
            # Only the unhandled branch of `_capability_pre_llm` ran, and it yields drained
            # payloads alone.
            return CapabilityOnlyTurn(handled=False, events=tuple(events))

        host.record_turn(session_id, pre.used)
        session = self.get_or_create_session(session_id)
        for role, content in self._capability_history.pop(session_id, []):
            session.add_message(role, content)
        # Opened only now, so an unhandled message takes no turn index. The scope carries the
        # streamed text and a fresh trace builder, and the commit writes what `commit_turn`
        # writes for a streamed turn the pre-LLM step answered.
        scope = self.open_turn(
            TurnRequest(session_id=session_id, user_text=text, origin="text", channel="text")
        )
        scope.stream = state
        self._capability_answered_turns.add(scope.turn_index)
        self.commit_turn(
            scope,
            TurnDelivery(
                outcome="completed",
                delivered_text=state.emitted,
                stt_model=None,
                tts_model=None,
            ),
        )
        events.extend(WSEvent(payload=payload) for payload in host.drain_events(session_id))
        events.append(
            Complete(
                final_response=state.emitted,
                tool_calls_used=tool_calls_used,
                duration_ms=(time.monotonic() - received_at) * 1000,
            )
        )
        return CapabilityOnlyTurn(handled=True, events=tuple(events))

    def commit_turn(self, scope: TurnScope, delivery: TurnDelivery) -> CommitResult:
        """Write a streamed turn to session history and the event log, once.

        `delivery.delivered_text` (what reached the user) becomes the
        assistant message in history and the row's `system_response`; when
        the outcome is not `completed`, the full generated text is kept
        beside it in `generated_response`, even when the two are equal (as
        on a text turn's error), and extraction never reads it. So
        the conversation and the rebuilt graph follow what the user heard,
        and the rest stays inspectable. A cut-off reply reaches the model
        through the next request's `interruption_note`, not by rewriting
        this message.

        Synchronous on purpose: no await between the first write and the
        last, so a cancellation cannot leave a half-written turn.
        Idempotent per scope: a second call returns the first result and
        writes nothing.

        An `error` outcome records as the error path always has: history,
        and a row without context window, retrieval or tool calls; no
        extraction. A turn `stream_turn` marked as answered by a
        capability's template records history, the vault path and a row with
        `answered_by="capability"`, also without context window, retrieval
        or tool calls (no model pass ran); no debug turn record and no
        extraction. Every other outcome records as a completed turn does:
        the session's vault path is primed, the row carries the context
        window, retrieval context and tool calls, the debug turn record is
        flushed, and extraction is woken or started.

        Args:
            scope: The turn's scope, after `stream_turn` finished or was
                cancelled.
            delivery: What the caller delivered and the outcome to record.

        Returns:
            `CommitResult(True, event_id, None)` on a recorded row;
            `CommitResult(False, None, None)` with the event store disabled;
            `CommitResult(False, None, error)` when the write failed. The
            write failure is logged by `_record_turn_event` and never raised,
            so a broken store cannot end a conversation.

        Raises:
            ValueError: `scope` was not created by `open_turn`.
            HydrationClockError: Only under a hydration clock, from
                `_record_turn_event`, which never swallows it.
        """
        if scope.commit_result is not None:
            return scope.commit_result
        if scope.request is None:
            raise ValueError("commit_turn needs a scope created by open_turn")
        # Removed whatever the outcome, so the mark never outlives its turn.
        answered_by_capability = scope.turn_index in self._capability_answered_turns
        self._capability_answered_turns.discard(scope.turn_index)
        request = scope.request
        session_id = request.session_id
        user_message = request.user_text
        session = self.get_or_create_session(session_id, request.user_id)
        tool_calls = [dict(entry) for entry in scope.tool_calls] or None
        if tool_calls and delivery.tool_effect_unknown:
            # A tool still running (or cancelled) at commit may or may not
            # have had its effect; the row says so rather than guessing.
            for entry, task in zip(tool_calls, scope.tool_tasks, strict=False):
                if not task.done() or task.cancelled():
                    entry["effect_unknown"] = True
        tool_results = list(scope.tool_results) or None
        generated_response = None if delivery.outcome == "completed" else scope.generated_text
        outcome_fields = {
            "turn_outcome": delivery.outcome,
            "generated_response": generated_response,
            "turn_modality": request.origin,
            "stt_model": delivery.stt_model,
            "tts_model": delivery.tts_model,
        }

        # Rendered once for both write paths below, then dropped, so a feed
        # after the commit (a shielded tool finishing late, a direct
        # `_build_messages` call) reaches no builder.
        trace = self._turn_trace_payload(scope)
        scope.trace = None

        session.add_message("user", user_message)
        if delivery.outcome == "error":
            session.add_message("assistant", delivery.delivered_text)
            event_id, _recorded_at = self._record_turn_event(
                session_id=session_id,
                user_message=user_message,
                assistant_message=delivery.delivered_text,
                trace=trace,
                **outcome_fields,
            )
            scope.commit_result = self._commit_result(event_id)
            return scope.commit_result

        if answered_by_capability:
            # A command answered from a template: recorded as a turn, with no
            # extraction scheduled, because the text is a command and the
            # reply a template, not knowledge. The vault path is still
            # allocated, so `end_session` has a path to write to.
            session.add_message("assistant", delivery.delivered_text)
            self._get_or_allocate_vault_path(session_id, first_utterance=user_message)
            event_id, _recorded_at = self._record_turn_event(
                session_id=session_id,
                user_message=user_message,
                assistant_message=delivery.delivered_text,
                trace=trace,
                answered_by="capability",
                **outcome_fields,
            )
            scope.commit_result = self._commit_result(event_id)
            return scope.commit_result

        session.add_message(
            "assistant",
            delivery.delivered_text,
            tool_calls=tool_calls,
            tool_results=tool_results,
        )

        # --- Step 0: Vault path cache priming ---
        # Pure path computation, no I/O. The path is not threaded into
        # extraction (R1.3: the vault is not a fact source); allocation
        # happens here so the slug is derived from the first utterance
        # rather than the opaque session_id, and stays stable for the
        # session's lifetime (read later by `end_session`).
        #
        # R1.3.1: there is no more per-turn vault write to prime a cache
        # for -- the vault is written once, at session end. The call is
        # kept purely so `end_session` has a path to write to; the
        # return value is deliberately discarded here.
        self._get_or_allocate_vault_path(session_id, first_utterance=user_message)

        # --- Event Store Write (Layer 1) ---
        # Synchronous, <5ms target. Happens BEFORE any async extraction.
        # R1.3.1: this is also the sole source `end_session` reads from
        # to synthesize the session-end vault note -- there is no
        # separate per-turn vault write to keep in sync with it.
        event_id, recorded_at = self._record_turn_event(
            session_id=session_id,
            user_message=user_message,
            assistant_message=delivery.delivered_text,
            context_window=scope.context_window,
            retrieval_result=scope.retrieval_result,
            tool_calls=tool_calls,
            trace=trace,
            **outcome_fields,
        )

        # Debug JSONL: record this turn and attach the TurnRecord to the
        # background extraction task so the extraction phase flushes a
        # second JSONL line keyed by event_id. A pass that never finished
        # (the turn was cancelled during it) has no response to record.
        turn_record = None
        if self._debug_logger is not None and event_id:
            turn_record = self._debug_logger.begin_turn(
                event_id=event_id,
                session_id=session_id,
                user_id=request.user_id,
                utterance=user_message,
            )
            if scope.retrieval_result is not None:
                turn_record.record_retrieval(scope.retrieval_result)
            for pass_num in (1, 2):
                pass_response = _pass_response(scope.stream, pass_num)
                if pass_response is not None:
                    turn_record.record_llm_response(
                        pass_response,
                        pass_num=pass_num,
                        timing_ms=scope.stream.pass_duration_ms.get(pass_num, 0.0),
                    )
            turn_record.flush_turn()

        # Fire-and-forget background extraction. Tracked so end_session/
        # aclose can drain instead of abandoning to GC.
        #
        # T2a: with an extraction dispatcher attached, the turn is already
        # durable in the event log, which IS the backlog -- waking the
        # dispatcher is all that is needed, and extraction runs out of
        # process, in log order. The in-process task below (main chat
        # model) is the path only when no dispatcher is attached.
        if event_id and self._extraction_dispatcher is not None:
            self._extraction_dispatcher.wake()
        elif event_id:
            task = asyncio.create_task(
                self._extract_knowledge_async(
                    utterance=user_message,
                    conversation_history=session.get_history(request.max_history),
                    event_id=event_id,
                    session_id=session_id,
                    turn_record=turn_record,
                    recorded_at=recorded_at,
                )
            )
            self._extraction_tasks[task] = session_id
            task.add_done_callback(lambda t: self._extraction_tasks.pop(t, None))

        scope.commit_result = self._commit_result(event_id)
        return scope.commit_result

    def _commit_result(self, event_id: str | None) -> CommitResult:
        """Tell a disabled event store from a failed write.

        `_record_turn_event` returns `(None, None)` in both cases, so the
        store itself is checked, not the return value. A disabled store is
        not a failure: the controller must not report it as
        `record_failed`.
        """
        if self.event_store is None:
            return CommitResult(recorded=False, event_id=None, error=None)
        if event_id is None:
            return CommitResult(
                recorded=False,
                event_id=None,
                error="event store write failed; the handler log has the cause",
            )
        return CommitResult(recorded=True, event_id=event_id, error=None)

    async def _extract_knowledge_async(
        self,
        utterance: str,
        conversation_history: list[dict[str, str]],
        event_id: str,
        session_id: str,
        turn_record: TurnRecord | None = None,
        recorded_at: str | None = None,
    ) -> None:
        """Fire-and-forget background extraction.

        Called via asyncio.create_task after every user turn.
        Failures are logged but never propagated.

        If `turn_record` is supplied, records extraction outcome + graph writes
        to the per-turn JSONL debug log (phase: "extraction", keyed by event_id).
        """
        _ex_start = time.time()
        try:
            # Propagate session_id + event_id to every nested extraction LLM
            # call (extraction.ontology, extraction.scope_classifier,
            # extraction.internal_derivation). The inner llm_call_context
            # blocks in those extractors only set call_site, and the
            # ContextVar merges with inner-precedence -- so this outer set
            # populates session_id + event_id on the emitted llm_call records
            # without changing extractor signatures. asyncio.create_task
            # captures the current ContextVar copy via copy_context(), so
            # this works even though extraction is fire-and-forget.
            with llm_call_context(session_id=session_id, event_id=event_id):
                result = await self._extraction_pipeline.extract_from_utterance(
                    utterance=utterance,
                    conversation_history=conversation_history,
                    event_id=event_id,
                    session_id=session_id,
                    recorded_at=recorded_at,
                )
            # Log results at debug level. Result may be ValidationResult
            # (has .entities/.relationships) or CurationResult (has .write_result
            # with counts). Handle both without importing concrete types.
            if hasattr(result, "entities"):
                # ValidationResult path (curation disabled)
                entity_count = len(result.entities)
                rel_count = len(result.relationships)
            elif hasattr(result, "write_result"):
                # CurationResult path (curation enabled). Relationship counts
                # live on reconcile_result since the C2 cutover.
                wr = result.write_result
                entity_count = wr.entities_created + wr.entities_updated
                rr = result.reconcile_result
                rel_count = rr.appended + rr.structural
            else:
                entity_count = 0
                rel_count = 0

            if entity_count or rel_count:
                logger.debug(
                    "Background extraction: %d entities, %d relationships from '%s'",
                    entity_count,
                    rel_count,
                    utterance[:60],
                )

            if turn_record is not None:
                turn_record.record_extraction(
                    result,
                    duration_ms=(time.time() - _ex_start) * 1000,
                    parse_ok=True,
                )
                turn_record.flush_extraction()

            # ADR-011 bucket 1 / C-pattern: re-render users/<user_id>.md when
            # extraction touched user-scope (User entity or User-source/target
            # edge). Fire-and-forget; failures are logged but never propagate.
            # Skipped when vault layer disabled or extraction touched no
            # user-scope state. The graph snapshot reflects post-curation state
            # because curation completed before this point.
            await self._maybe_refresh_user_vault(result)
        except Exception as e:
            # Always-on structured signal: counter + ids + full traceback.
            # With the debug-JSONL gate off (default), this containment is the
            # ONLY record of a persistent extraction failure (Neo4j down, LLM
            # schema regression) while the user-visible reply keeps flowing.
            self._extraction_failures += 1
            logger.error(
                "Background extraction failed (non-fatal) "
                "[session=%s event=%s failure_count=%d]: %s",
                session_id,
                event_id,
                self._extraction_failures,
                e,
                exc_info=True,
            )
            if turn_record is not None:
                turn_record.record_extraction(
                    None,
                    duration_ms=(time.time() - _ex_start) * 1000,
                    parse_ok=False,
                )
                turn_record.flush_extraction()

    async def end_session(self, session_id: str | None = None) -> None:
        """Render the session-end vault note for one (or all) active session(s).

        R1.3.1: replaces the old append/synthesize/flip sequence with a
        single full-render write. For each target session:

        1. Drain in-flight background extraction tasks so nothing can land
           after the note is written.
        2. Synthesize the session from its event-store turns.
        3. Render the note via `VaultWriter.write_session_note` -- one write,
           idempotent, safe to retry on the next boot's catch-up.

        Failure-isolated per Invariant 6: a write failure is logged but never
        propagated to the caller.

        Args:
            session_id: Specific session to end. When None, ends every
                tracked session_id.
        """
        if self._vault_writer is None:
            return

        targets: list[str]
        if session_id is None:
            targets = list(self._vault_paths.keys())
        else:
            targets = [session_id] if session_id in self._vault_paths else []

        for sid in targets:
            path = self._vault_paths.get(sid)
            if not path:
                continue
            # Drain the session's in-flight extraction tasks first so a
            # background task cannot race the note write below (FE
            # heartbeat-loss reconnects routinely hit this window).
            await self._drain_extraction_tasks(session_id=sid)
            # A resumed conversation must allocate a FRESH note: end_session
            # means the session is over regardless of whether this call
            # manages to write a note, so the path is evicted unconditionally
            # here rather than only on the success path -- otherwise a
            # session that never clears the synthesis threshold leaves a
            # stale entry in `_vault_paths` forever (unbounded growth) and a
            # later reconnect under the same session_id would silently reuse
            # it instead of allocating fresh.
            self._vault_paths.pop(sid, None)

            if self.event_store is None:
                # A session with a vault path (i.e. it was live) but the
                # event store is disabled (EVENT_STORE_ENABLED=false) or
                # failed to initialize (see __init__'s except clause).
                # Distinct from a genuinely quiet session: this is a
                # structural gap that silently drops every note for its
                # duration, so it gets a warning rather than the
                # below-threshold debug line below.
                logger.warning(
                    "Session %s has a vault path but the event store is "
                    "disabled; no session note will be written",
                    sid,
                )
                turns = []
            else:
                # Since the R1.3.1 fix-round id-namespace collapse, `sid`
                # IS the event store's session_id -- no local mapping to
                # resolve. A session that never got a turn recorded simply
                # returns an empty list here (get_turns on an unknown
                # session_id is not an error).
                turns = self.event_store.get_turns(sid)
                if not turns:
                    logger.warning(
                        "Session %s has a vault path but no event-store "
                        "turns were recorded; no session note will be "
                        "written",
                        sid,
                    )

            # Capability-only turns are commands and templates, not part of
            # what the session was about. A session of only those gives
            # `synthesize([])`, which returns None with no model call. The
            # note keeps the path allocated at the first turn, whichever it was.
            synthesis = await self.session_synthesizer.synthesize(
                [t for t in turns if policy_skip_reason(t.get("answered_by")) is None]
            )
            if synthesis is None:
                logger.debug("Session %s below synthesis threshold; writing no vault note", sid)
                continue
            try:
                await self._vault_writer.write_session_note(
                    vault_note_path=path,
                    synthesis=synthesis,
                    related_entities=[],
                )
                logger.debug("Session note written for %s at %s", sid, path)
            except Exception as exc:  # noqa: BLE001 -- Invariant 6
                logger.warning(
                    "Session note write failed for %s (non-fatal, swallowed "
                    "per Invariant 6): %s",
                    sid,
                    exc,
                )

    async def _drain_extraction_tasks(
        self, session_id: str | None = None, timeout: float = 60.0
    ) -> None:
        """Await in-flight extraction tasks (optionally one session's).

        Bounded by `timeout` so a hung llama-server cannot block shutdown;
        tasks still running after the bound are cancelled (their writes are
        MERGE-idempotent and replay convergently on a later re-extraction).

        With an extraction dispatcher attached, first waits up to `timeout` for
        the backlog to drain (once attached, no new in-process tasks are
        created, so the task wait below normally returns at once). The backlog
        is one ordered queue, not per-session, so `session_id` does not narrow
        that wait. It returns at once when the dispatcher cannot progress
        (service unreachable,
        stalled, epoch mismatch, disabled): nothing is lost by not waiting,
        because every pending turn stays durable in the log.
        """
        if self._extraction_dispatcher is not None:
            drained = await self._extraction_dispatcher.drain(timeout)
            if not drained:
                logger.info(
                    "Extraction backlog not drained (state=%s); pending turns stay "
                    "in the log for the dispatcher",
                    self._extraction_dispatcher.state,
                )
        tasks = [
            t
            for t, sid in list(self._extraction_tasks.items())
            if not t.done() and (session_id is None or sid == session_id)
        ]
        if not tasks:
            return
        done, pending = await asyncio.wait(tasks, timeout=timeout)
        for t in pending:
            t.cancel()
        if pending:
            logger.warning(
                "Cancelled %d extraction task(s) still running after %.0fs drain timeout",
                len(pending),
                timeout,
            )

    def attach_extraction_dispatcher(self, dispatcher: ExtractionDispatcher) -> None:
        """Route recorded turns to the T2a extraction backlog from now on.

        Late binding exists because the dispatcher needs this handler's
        extraction pipeline and event store, which `build_conversation_handler`
        builds inside the handler chain; the server attaches it after the
        handler exists (`backend/server.py`). The dispatcher's lifecycle
        (start/stop) belongs to the caller, not to this handler.

        Registers `_on_extraction_applied` so the ADR-011 bucket-1 user-note
        refresh that `_extract_knowledge_async` performs after in-process
        extraction also runs after a backlog apply.
        """
        self._extraction_dispatcher = dispatcher
        dispatcher.add_apply_listener(self._on_extraction_applied)

    def attach_memory_read_path(
        self, fetcher: MemoryFetcher, serving: Callable[[], ServingProfile]
    ) -> None:
        """Fetch memory on every turn from the next one on, in place of the vault auto-inject.

        Late binding, as for the extraction dispatcher: the read path is built from this
        handler's own stores, so the server attaches it once the handler exists
        (`backend/server.py`). With `config.memory.enabled` false the turn stays on the legacy
        path whatever is attached.

        Args:
            fetcher: Serves each turn's memory block.
            serving: The serving profile of the moment; each turn reads it once, at its start.
        """
        self._memory_fetcher = fetcher
        self._memory_serving = serving

    def attach_capability_host(
        self, host: CapabilityTurnPort, *, tiers: TierProviders | None = None
    ) -> None:
        """Answer capability commands through `host` from the next turn on.

        Late binding, as for `attach_extraction_dispatcher`: the server builds the host
        before the handler exists and attaches it afterwards. The host's lifecycle belongs to
        the caller. Until a host is attached, every turn is today's turn.

        Args:
            host: The capability port every turn asks first.
            tiers: Serves the action decode from its `interaction` tier, read at each decode.
                With None there is no decode tier, so only the pre-LLM pass runs and the turn
                is never routed; a decode asked for anyway raises `CapabilityUnavailableError`.
        """
        self._capability_host = host
        self._capability_tiers = tiers

    async def decide_proposal(
        self, session_id: str, proposal_id: str, decision: Literal["approve", "reject"]
    ) -> list[dict[str, Any]]:
        """Resolve a live proposal from the client's `action_decision`, outside any turn.

        A decision can arrive while a turn of the same session is between awaits, so it never
        writes session history itself: the decision and its reply are queued and merged into
        history at the start of the session's next turn, before that turn's user message.
        Nothing is queued when the host resolved nothing (the proposal had expired, was
        superseded or belongs to another session).

        Returns:
            The payloads to send: a tool-event pair per call the approval ran, then the
            host's `action_resolved` payload. Empty when nothing was resolved.

        Raises:
            CapabilityUnavailableError: No capability host is attached.
        """
        host = self._capability_host
        if host is None:
            raise CapabilityUnavailableError("no capability host is attached")
        resolution = await host.decide(session_id, proposal_id, decision)
        if not resolution.handled:
            logger.info(
                "Proposal decision resolved nothing (session=%s): %s",
                session_id,
                resolution.reply,
            )
            return []
        self._capability_history.setdefault(session_id, []).extend(
            [("user", _DECISION_NOTES[decision]), ("assistant", resolution.reply or "")]
        )
        payloads: list[dict[str, Any]] = []
        for record in resolution.records:
            payloads.extend(_capability_tool_events(record, host.redact))
        payloads.extend(dict(payload) for payload in resolution.events)
        return payloads

    async def _on_extraction_applied(self, report: ApplyReport) -> None:
        """Backlog apply listener: refresh the user note from the curation result."""
        if report.curation_result is not None:
            await self._maybe_refresh_user_vault(report.curation_result)

    async def aclose(self) -> None:
        """Drain all in-flight extraction tasks (server shutdown hook).

        Without the drain, loop teardown cancels extraction mid
        commit-protocol -- which can permanently retire a belief without
        writing its successor.
        """
        await self._drain_extraction_tasks(session_id=None)

    async def _maybe_refresh_user_vault(self, extraction_result: Any) -> None:
        """C-pattern user.md auto-render trigger (ADR-011 bucket 1).

        Inspects the extraction result for any User-scope state change. If
        present and vault layer is enabled, queries a 1-hop graph snapshot
        of the User entity + outbound neighbors, renders the markdown body,
        and calls VaultWriter.upsert_user. Fire-and-forget; never raises.

        Skipped when:
        - Vault writer is None (vault layer disabled)
        - Extraction touched zero user-scope entities/relationships
        - Result type doesn't expose validated_entities/relationships
          (defensive fallback for unexpected pipeline shapes)
        """
        if self._vault_writer is None:
            return
        # Curation-enabled path returns CurationResult with
        # validated_entities/relationships (added 2026-05-06). The
        # validation-only path returns ValidationResult which has the same
        # field names. We accept both via duck-typing.
        entities = getattr(extraction_result, "validated_entities", None)
        relationships = getattr(extraction_result, "validated_relationships", None)
        if entities is None and hasattr(extraction_result, "entities"):
            entities = extraction_result.entities
        if relationships is None and hasattr(extraction_result, "relationships"):
            relationships = extraction_result.relationships
        if entities is None and relationships is None:
            return
        entities = entities or []
        relationships = relationships or []

        from backend.vault.user_snapshot import (
            extraction_touched_user_scope,
            query_user_snapshot,
            render_user_snapshot_body,
        )

        user_id = self._user_id_for_vault()
        if not extraction_touched_user_scope(entities, relationships, user_id=user_id):
            return

        try:
            from backend.knowledge.storage.graph_executor import GraphExecutor

            executor = GraphExecutor(self.graph_store.connection)
            # Injected clock (DI seam): production default is wall-clock; the
            # replay path supplies a FIXED instant so the snapshot's rendered_at
            # -- and therefore the currency-filter $now bound below -- is
            # reproducible across runs (see ConversationHandler.now_fn).
            rendered_at = self._now_fn().isoformat()
            snapshot = await query_user_snapshot(executor, user_id, rendered_at)
            body_md = render_user_snapshot_body(snapshot)
            # Write to the SEPARATE machine-owned derived snapshot file
            # (users/<user_id>-graph-snapshot.md), NOT the hand-curated
            # users/<user_id>.md. The curated profile is user-authoritative
            # (ADR-010 Invariant 5) and must never be clobbered by the
            # C-pattern writeback.
            await self._vault_writer.upsert_user_snapshot(
                user_id=user_id, body_markdown=body_md, rendered_at=rendered_at
            )
            logger.debug(
                "User vault refreshed (C-pattern): user_id=%s, %d edge types in snapshot",
                user_id,
                len(snapshot.edges_by_type),
            )
        except Exception as exc:  # noqa: BLE001
            # ADR-010 Invariant 6: vault write failure is recoverable; never
            # propagate to the conversation pipeline.
            logger.warning(
                "User vault refresh failed (non-fatal, swallowed per Invariant 6): %s",
                exc,
            )

    def _user_id_for_vault(self) -> str:
        """Return the canonical user_id for vault writes.

        Returns "user" by default to match the seed-bootstrap convention
        (`mist-memory/seed/user.md`'s filename stem is the User entity's
        `id`, and `users/user.md` is what bootstrap_vault_from_seed writes
        to disk).
        `VaultConfig.default_user_id` is honored ONLY if it has been
        explicitly set to something other than the dataclass default "raj"
        (which is vestigial and inconsistent with seed behavior). This keeps
        single-user MIST predictable until VaultConfig is reconciled.
        """
        vault_config = getattr(self.config, "vault", None)
        if vault_config is not None:
            default_uid = getattr(vault_config, "default_user_id", None)
            if default_uid and default_uid not in ("raj",):
                return default_uid
        return "user"

    def _resolve_user_profile_path(self) -> Path | None:
        """Locate the curated `users/<user_id>.md` profile file on disk.

        Resolution order:
        1. Exact-case match `users/<resolved_user_id>.md` under the vault root.
        2. Case-insensitive fallback: the first file in `users/` whose stem
           equals the resolved user_id ignoring case. This handles the casing
           nuance where a request carries user_id "User" while the seed writes
           `users/user.md` to disk (`_user_id_for_vault` already lower-cases
           to "user" by default, but a configured `default_user_id` may differ
           in case from the on-disk filename).

        Returns the resolved `Path`, or None when the vault layer is disabled,
        no matching file exists, or the vault root / users dir is absent.
        Never raises.
        """
        try:
            vault_cfg = self.config.vault
            # Profile injection is a vault feature: with the layer disabled
            # the default root still points at the REAL mist-memory, and an
            # ungated read leaks the live profile into vault-less contexts
            # (surfaced by the budget-accounting fix: unit tests were
            # silently injecting the live curated profile).
            if vault_cfg is None or not vault_cfg.enabled:
                return None
            vault_root = Path(vault_cfg.root)
        except (AttributeError, TypeError):
            return None

        user_id = self._user_id_for_vault()
        users_dir = vault_root / "users"

        exact = users_dir / f"{user_id}.md"
        if exact.is_file():
            return exact

        # Case-insensitive fallback within users/.
        try:
            if not users_dir.is_dir():
                return None
            target = user_id.casefold()
            for candidate in sorted(users_dir.glob("*.md")):
                if candidate.stem.casefold() == target:
                    return candidate
        except OSError:
            return None
        return None

    def _load_user_profile_block(self) -> tuple[Path | None, str | None]:
        """Load + format the known user's curated profile for always-injection.

        Reads `users/<resolved_user_id>.md` (see `_resolve_user_profile_path`),
        strips the YAML frontmatter via `parse_frontmatter`, and wraps the
        markdown body in the labeled profile block. The profile is ~400 words,
        so this is a small always-on read; the OS page cache makes the per-turn
        cost negligible.

        Returns `(resolved_path, formatted_block)` on success, or
        `(None, None)` when the profile file is absent, unreadable, or has an
        empty body. Graceful by contract: callers inject nothing on None and
        never error (ADR-010 Invariant 6 -- vault-read failure is recoverable).
        """
        path = self._resolve_user_profile_path()
        if path is None:
            return None, None
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not read user profile %s (non-fatal): %s", path, exc)
            return None, None

        # Lazy import to avoid a module-level vault dependency in the hot path.
        from backend.vault.models import parse_frontmatter

        _frontmatter, body = parse_frontmatter(raw)
        if not body or not body.strip():
            return None, None
        return path, _format_user_profile_block(body)

    def _profile_fact_matcher(self, profile_path: Path):
        """Build a predicate matching facts sourced from the curated profile.

        Path matching is tolerant of the sidecar storing vault-RELATIVE paths
        (e.g. "users/user.md") while `profile_path` is absolute: we compare
        the normalized POSIX tail "users/<filename>". Shared by the
        auto-inject dedup AND the query_vault tool path so the profile body
        can never appear twice in one prompt.
        """
        try:
            vault_root = Path(self.config.vault.root)
            profile_rel = profile_path.relative_to(vault_root).as_posix()
        except (AttributeError, TypeError, ValueError):
            # profile_path not under vault_root (unexpected); fall back to the
            # users/<name> tail which is what the sidecar stores anyway.
            profile_rel = f"users/{profile_path.name}"

        profile_name = profile_path.name

        def _is_profile_fact(fact: RetrievedFact) -> bool:
            raw_path = str((fact.properties or {}).get("path", "") or "")
            if not raw_path:
                return False
            norm = raw_path.replace("\\", "/")
            return (
                norm == profile_rel
                or norm.endswith(f"/users/{profile_name}")
                or (norm == f"users/{profile_name}")
            )

        return _is_profile_fact

    def _dedup_profile_from_retrieval(
        self, retrieval_result: RetrievalResult, profile_path: Path
    ) -> None:
        """Drop the user-profile chunk from a retrieval result, in place.

        The curated profile is always-injected as its own block, so any copy
        the auto-inject retrieved must be removed to avoid a duplicate body.
        Filters `retrieval_result.facts` by source path, then re-renders
        `formatted_context` from the surviving facts via the retriever's
        canonical formatter so the budget-planner path (re-renders from facts)
        and the legacy path (reads formatted_context) stay consistent.
        """
        _is_profile_fact = self._profile_fact_matcher(profile_path)

        kept = [f for f in retrieval_result.facts if not _is_profile_fact(f)]
        if len(kept) == len(retrieval_result.facts):
            return  # profile chunk not in the auto-inject; nothing to dedup.

        dropped = len(retrieval_result.facts) - len(kept)
        retrieval_result.facts = kept
        retrieval_result.total_facts = len(kept)
        # document_chunks_used is best-effort metadata; decrement so it stays
        # consistent with the surviving vault chunks (floor at 0).
        retrieval_result.document_chunks_used = max(
            0, retrieval_result.document_chunks_used - dropped
        )
        # Re-render the LLM-facing context from the surviving facts via the
        # retriever's canonical public renderer (the exact function that
        # produced the original), preserving the historical "Relevant prose"
        # framing.
        retrieval_result.formatted_context = self.retriever.format_context(
            kept, retrieval_result.query, intent=retrieval_result.intent
        )
        logger.debug(
            "[USER-PROFILE] Deduped %d profile chunk(s) from auto-inject (path=%s)",
            dropped,
            profile_path,
        )

    def _resolve_recorded_at(self, session_id: str, turn_index: int) -> datetime:
        """Fact-time for one turn: authored under hydration, injected clock otherwise.

        Production and eval both take the `_now_fn` arm -- production's default
        is wall-clock and eval's is MIST_FIXED_CLOCK's single pinned instant, and
        neither changes behaviour by this method existing.

        The hydration arm is keyed rather than sequential on purpose. A
        sequential clock couples to call ORDER, so one extra `now_fn()` call
        anywhere in a turn shifts every later turn silently and the run still
        completes -- a wrong timeline that fails GREEN, since both sides of the
        gate read the timestamp back out of the event store. Keying on
        `(session_id, turn_index)` cannot desync, and a miss raises rather than
        falling back (see `HydrationClock.recorded_at_for`).

        Note the key's `turn_index` comes from the event store's `turn_count`,
        not from the corpus. That the two agree is exactly the property the
        fail-closed miss is there to check.
        """
        if self._hydration_clock is not None:
            return self._hydration_clock.recorded_at_for(session_id, turn_index)
        return self._now_fn()

    @staticmethod
    def _turn_index_of(es_session: EventStoreSession | None) -> int:
        """The event-store index the session's next turn is recorded under.

        Kept pure, taking the already-read session, so `_record_turn_event`
        keeps its single `get_session` read and still knows whether to call
        `start_session`: a helper that returned only the index would hide
        that, and `start_session` on an existing session raises an
        IntegrityError the method swallows, dropping every later turn.
        """
        return 0 if es_session is None else es_session.turn_count

    def _event_turn_index(self, session_id: str) -> int:
        """The hydration clock's key for the session's next turn, read before the turn commits.

        The same index `_record_turn_event` records the turn under, so a
        read earlier in the turn and the commit key `_resolve_recorded_at`
        identically. `TurnScope.turn_index` is not that key: it is the
        handler-wide counter, starting at 1 and shared across sessions.

        Raises:
            HydrationClockError: the handler has no event store, so there is
                no `turn_count` to key the clock on. Only a hydration-clock
                caller reads this, and a hydration run without an event store
                cannot keep its timeline.
        """
        if self.event_store is None:
            raise HydrationClockError(
                f"No event store to key the hydration clock for session={session_id!r}: "
                "the corpus is keyed on the event store's turn_count. Refusing."
            )
        return self._turn_index_of(self.event_store.get_session(session_id))

    def _record_turn_event(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        context_window: list[dict[str, str]] | None = None,
        retrieval_result: RetrievalResult | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        *,
        trace: dict[str, Any] | None = None,
        turn_outcome: str | None = None,
        generated_response: str | None = None,
        turn_modality: str | None = None,
        stt_model: str | None = None,
        tts_model: str | None = None,
        answered_by: AnsweredBy = "model",
    ) -> tuple[str | None, str | None]:
        """Record a conversation turn to the event store.

        Synchronous write, targets <5ms. Failures are logged but never
        propagated -- the event store must not break the conversation flow.

        The outcome fields are keyword-only with `None` defaults so the
        other caller, `scripts/mist_admin.py`'s extraction-only path, and
        test doubles with the older signature keep working unchanged.

        Args:
            session_id: External session identifier.
            user_message: Raw user utterance.
            assistant_message: Raw system response.
            context_window: The full message list sent to the LLM.
            retrieval_result: Hybrid retrieval result from auto-RAG, if any.
            tool_calls: Tool calls made during this turn, if any.
            trace: The turn's retrieval trace, written to
                `retrieval_context["trace"]` beside the auto-RAG keys, which
                keep their own condition. None (callers outside a turn, such
                as the extraction-only admin path) leaves `retrieval_context`
                as it was.
            turn_outcome: `completed`, `interrupted`, `superseded` or
                `error`; None when the caller does not say.
            generated_response: The full generated text. `commit_turn`
                passes it for every outcome other than `completed`, whether
                or not it equals `assistant_message` (on a text turn that
                ended in an error the two are the same text); None when the
                outcome is `completed` or the caller does not pass it.
            turn_modality: `voice` or `text`. The session's first recorded
                turn also sets `conversation_sessions.input_modality`
                (`text` when None).
            stt_model: Speech-to-text model for a voice turn.
            tts_model: Text-to-speech model for a spoken reply.
            answered_by: `"capability"` only for a turn a capability's template
                answered with no model pass; such a turn stays out of
                extraction, self-reflection and session notes
                (`backend.extraction_backlog.eligibility`). The default
                `"model"` keeps every other caller's turns eligible, the error
                backstop's included, since its exception can come from
                anywhere in the turn.

        Returns:
            (event_id, recorded_at_iso) on success -- recorded_at is the event's
            UTC-aware timestamp, the fact-time authority for bitemporal edges
            (C1). (None, None) when the event store is disabled or on failure.
        """
        if self.event_store is None:
            return None, None

        try:
            # Ensure an event store session exists for this session_id. Since
            # the R1.3.1 fix-round id-namespace collapse, the event store's
            # session_id IS this session_id -- no separate uuid4 minted, no
            # local id-mapping cache to maintain. A cheap `get_session` read
            # doubles as both the existence check and the turn_index source.
            es_session = self.event_store.get_session(session_id)
            if es_session is None:
                # A session's modality is its first turn's; later turns of
                # another modality carry their own in `turn_modality`.
                self.event_store.start_session(
                    session_id,
                    input_modality=turn_modality or "text",
                    origin=self._session_origin,
                )
            turn_index = self._turn_index_of(es_session)

            # Build retrieval_context from RetrievalResult if present
            retrieval_context = None
            if retrieval_result and retrieval_result.total_facts > 0:
                retrieval_context = {
                    "intent": retrieval_result.intent,
                    "requires_mcp": retrieval_result.requires_mcp,
                    "fact_count": retrieval_result.total_facts,
                    "document_chunks_used": retrieval_result.document_chunks_used,
                }
            if trace is not None:
                retrieval_context = {**(retrieval_context or {}), "trace": trace}

            # UTC-aware fact-time: this exact instant becomes recorded_at on
            # every bitemporal edge the turn produces (never wall-clock at
            # write time, design 4.2).
            #
            # B2: this read used to be `datetime.now(UTC)` directly, BYPASSING
            # the `_now_fn` DI seam three lines under a comment saying it must
            # not be a wall-clock read. Routing it through `_resolve_recorded_at`
            # closes that bypass and is what lets a hydration run stamp the
            # corpus's authored timeline instead of the moment it ran.
            recorded_at = self._resolve_recorded_at(session_id, turn_index)
            event = ConversationTurnEvent(
                session_id=session_id,
                turn_index=turn_index,
                timestamp=recorded_at,
                user_utterance=user_message,
                system_response=assistant_message,
                context_window=context_window,
                retrieval_context=retrieval_context,
                tool_calls=tool_calls,
                stt_model=stt_model,
                tts_model=tts_model,
                llm_model=self._provider.model,
                llm_parameters={"temperature": 0.7},
                ontology_version=self.config.ontology_version,
                turn_outcome=turn_outcome,
                generated_response=generated_response,
                turn_modality=turn_modality,
                answered_by=answered_by,
            )

            event_id = self.event_store.append_turn(event)
            logger.debug("Recorded turn event %s for session %s", event_id, session_id)
            return event_id, recorded_at.isoformat()

        except HydrationClockError:
            # NOT swallowed, unlike everything below. The blanket handler exists
            # so an event-store failure cannot break a live conversation; a
            # missing authored timestamp is a different kind of thing. It means
            # the run has desynced from its corpus, and swallowing it would let
            # hydration complete while silently dropping turns -- producing a
            # graph the gate would then compare, and pass, against a corpus it
            # no longer matches. Only reachable when a hydration clock is
            # injected, which never happens outside a hydration-isolated
            # process (`factories.build_hydration_clock`).
            raise

        except Exception as e:
            # Log but never propagate -- event store failure must not
            # break the conversation.
            logger.error(
                "Failed to record turn event for session %s: %s",
                session_id,
                e,
                exc_info=True,
            )
            return None, None

    def _get_or_allocate_vault_path(
        self,
        session_id: str,
        first_utterance: str | None = None,
    ) -> str | None:
        """Return the pre-allocated vault session-note path for `session_id`.

        ADR-010 Cluster 8 Phase 6 Step 0: pure path computation done once per
        session lifetime, returned synchronously so the same path is reused
        when `end_session` renders the session note (R1.3.1: the note is
        written once, at session end, not per turn). Callers that only need
        the caching side effect (priming the slug for later `session_id`-only
        lookups) may discard the return value.

        Returns None when the vault layer is disabled (`vault_writer is None`),
        which causes downstream callers to skip the vault write entirely.
        Path computation never raises; on slug-derivation edge cases it falls
        back to the kebab-case sanitizer with `"session"` as the ultimate
        fallback.

        Phase 9 slug improvement: when `first_utterance` is supplied on the
        first call for this session, the slug is derived from significant
        words in the utterance (stopwords filtered, top tokens kebab-joined)
        instead of sanitizing the opaque `session_id`. This produces
        human-readable session-note filenames like
        `2026-04-22-vault-architecture.md` rather than
        `2026-04-22-2dc1-...-id.md`. The slug is fixed at first allocation
        and never changes for the session.

        Args:
            session_id: External session identifier.
            first_utterance: Optional first user message in the session,
                used to derive a content-meaningful slug. When None, falls
                back to sanitizing `session_id` (Phase 5/6 behavior).

        Returns:
            Absolute vault note path, or None if vault layer is disabled.
        """
        if self._vault_writer is None:
            return None

        cached = self._vault_paths.get(session_id)
        if cached is not None:
            return cached

        from datetime import UTC, datetime

        today = datetime.now(UTC).date().isoformat()
        if first_utterance is not None:
            slug = self._derive_session_slug_from_utterance(first_utterance, session_id)
        else:
            slug = self._derive_session_slug(session_id)
        path = self._vault_writer.session_path(today, slug)
        self._vault_paths[session_id] = path
        return path

    def derive_session_note_path(
        self, session_id: str, first_utterance: str, date: str
    ) -> str | None:
        """Derive where a session's note belongs without allocating or caching.

        Startup catch-up (`backend.vault.session_catchup.SessionNoteCatchup`)
        needs the path for a session that never got one -- the process that
        would have allocated it via `_get_or_allocate_vault_path` is gone.
        This uses the live path's slug derivation
        (`backend.vault.session_paths`) so a catch-up note and a live note
        for the same session land at the same place -- a second slug
        algorithm would diverge silently.

        Deliberately does NOT touch `_vault_paths`: catch-up must not prime
        the live allocation cache for a session that is already over.

        Args:
            session_id: External session identifier (used only as the
                deterministic-fallback seed inside slug derivation).
            first_utterance: The session's first user utterance, used to
                derive a content-meaningful slug.
            date: `YYYY-MM-DD` the session occurred on, per
                `VaultWriter.session_path`.

        Returns:
            Absolute vault note path, or None if the vault layer is
            disabled (`_vault_writer is None`).
        """
        if self._vault_writer is None:
            return None
        return session_note_path(self._vault_writer, session_id, first_utterance, date)

    def _derive_session_slug(self, session_id: str) -> str:
        """Sanitize a session_id into a vault-compatible kebab-case slug.

        Used as a fallback when the first utterance is not available
        (e.g. legacy callers, tests). Phase 9 introduced
        `_derive_session_slug_from_utterance` as the preferred path.
        """
        import re

        slug = re.sub(r"[^a-z0-9-]+", "-", session_id.lower()).strip("-")
        if not slug:
            slug = "session"
        # Truncate to a reasonable length
        return slug[:50]

    def _derive_session_slug_from_utterance(
        self,
        utterance: str,
        session_id: str,
    ) -> str:
        """Derive a kebab-case slug from significant words in the first utterance.

        Delegates to `backend.vault.session_paths.session_note_slug`, the one
        slug algorithm the live allocation, startup catch-up and the memory
        read path's session window share; its docstring holds the algorithm.

        Args:
            utterance: Raw first user utterance for the session.
            session_id: Used only to seed the deterministic hash fallback.

        Returns:
            Kebab-case slug, max 50 chars.
        """
        return session_note_slug(utterance, session_id)

    def _format_document_context(self, doc_results: list[dict[str, Any]]) -> str:
        """Format document search results for injection into context.

        Args:
            doc_results: List of document chunks from search_documents()

        Returns:
            Formatted string for system context
        """
        if not doc_results:
            return ""

        lines = ["=== MIST Documentation (Relevant Excerpts) ===\n"]

        for i, result in enumerate(doc_results, 1):
            source = result.get("source_title", "Unknown Document")
            text = result.get("text", "")
            similarity = result.get("similarity", 0.0)

            lines.append(f"[{i}] From: {source} (relevance: {similarity:.2f})")
            lines.append(f"{text}\n")

        lines.append("=" * 50)

        return "\n".join(lines)

    def _build_messages(
        self,
        session: ConversationSession,
        max_history: int,
        retrieval_result: RetrievalResult | None = None,
        mist_context: MistContext | None = None,
        max_output_tokens: int = 400,
        *,
        pending_user_message: str,
        interruption_note: Literal["mid_reply", "before_reply"] | None = None,
        scope: TurnScope | None = None,
        origin: Literal["voice", "text", "system"] = "text",
        channel: Literal["tts", "text"] = "text",
        capability_block: str | None = None,
        memory_result: MemoryResult | None = None,
        fit_memory: Callable[[int], MemoryResult | None] | None = None,
        fact_time: datetime | None = None,
        standing: list[StandingSource] | None = None,
    ) -> PromptLayout:
        """Compose the turn's prompt in cache-stable order.

        llama-server reuses its KV cache up to the first token that differs
        from the previous prompt, so the layout keeps everything that varies
        per turn at the end:

          1. Stable prefix: persona block (MistContext, when provided),
             register prompt (when the handler has one), static system
             template (with the capability host's action-honesty sentence
             when a host is attached), MIST.md conventions, user profile.
          2. History: the window the history strategy selects from the
             session's full history (`stable_window` moves its start only
             in steps), raw user text as stored.
          3. Capability actions block (when this turn's calls also need an
             answer), as one system message: it varies per turn, so it opens
             the tail, ahead of the delta.
          4. Delta and user text: the date line (`config.date_line`, today
             in `config.memory.tz`, no time of day), the interruption note,
             retrieval context, the memory block,
             live-data advisory and, on a voice turn on `tts`, the
             spoken-reply register in one `<context>` tag in the final user
             message ahead of the user's words (`delta_placement`
             `user_prefix`), or as one system message directly before it
             (`system_tail`). Nothing else follows the history.

        The history window is chosen over the session history plus the
        pending user message, so the window counts the turn's own message;
        that message is always sent, as the final user message, even when
        the budget has no room left for history.

        When `self._budget_planner` is not None it prunes retrieval to the
        delta budget and history by strategy so the prompt fits within
        `config.context_budget.context_window - max_output_tokens - reserves`.
        Without it, retrieval is sent whole and the strategy selects the
        window with no token limit.

        Args:
            session: Conversation session.
            max_history: History message cap handed to the history strategy.
            retrieval_result: Optional hybrid retrieval result from auto-RAG.
            mist_context: Optional MistContext to prepend as persona block:
                `as_system_prompt_block()` in the `production` persona style,
                `as_conversation_block()` in `voice_guide`
                (`config.persona_style`). When None, falls back to the full
                static template behind the style's identity header.
            max_output_tokens: Expected output budget for the coming LLM call.
                Subtracted from the total budget so pruning leaves headroom.
            pending_user_message: The current turn's user message, not yet
                in session history (`stream_turn` writes no history; the
                commit adds it, raw).
            interruption_note: The request's note about the previous turn
                being cut off, rendered as one fixed line in the delta.
            scope: The turn whose trace receives the profile-dedup and
                budget feeds. None (a direct call outside a turn) feeds
                nothing.
            origin: Who produced the input. With `channel` it decides the
                `register` part: only a voice turn's delta asks for a short
                spoken reply. A typed reply spoken on request (protocol
                2.1.0) is shown as text too, so it keeps the written
                register and is spoken in full.
            channel: Where the reply goes. A voice turn on `tts` carries the
                `register` part; on `text` it carries none.
            capability_block: The actions block of this turn's capability calls
                (`ActionResult.block`). It is never pruned, so the planner
                charges it as a fixed segment, and the layout counts it in
                `delta_tokens_est`; None, the default, leaves the messages as
                they are without capabilities.
            memory_result: The turn's memory fetch. Its block, when it has
                text, is the delta's `memory` part, charged whole: the planner
                gives it the retrieval allowance, and a turn on the memory
                read path has no retrieval.
            fit_memory: Called with the plan's retrieval budget while the
                memory part does not fit, for a block that does; None drops
                the part. Without it, a part that does not fit is dropped.
            fact_time: The turn's fact-time, when the caller already read it,
                for the date line; None reads it here.
            standing: Receives, in prompt order, a `StandingSource` for each
                standing document the prefix carries (the self-model, MIST.md,
                the user profile), so the turn can name them to the client
                without reading them a second time. None records nothing.

        Returns:
            The `PromptLayout`: the messages plus the prefix fingerprint and
            token estimates the turn reports.
        """
        # Compute persona + static text first so the planner can account for them.
        # The persona style picks the identity block and the no-seed header;
        # production keeps the contract block and the static header.
        voice_guide = self.config.persona_style == "voice_guide"
        if mist_context is None:
            persona_text = None
        elif voice_guide:
            persona_text = mist_context.as_conversation_block()
        else:
            persona_text = mist_context.as_system_prompt_block()
        if mist_context is not None:
            static_template = _STATIC_SYSTEM_TEMPLATE_BODY
        elif voice_guide:
            static_template = _CONVERSATION_IDENTITY_HEADER + _STATIC_SYSTEM_TEMPLATE_BODY
        else:
            static_template = _STATIC_IDENTITY_HEADER + _STATIC_SYSTEM_TEMPLATE_BODY
        if self._capability_host is not None:
            # The action-honesty sentence is the same on every turn, so the
            # static template, and the cached prompt prefix, stay identical.
            static_template = f"{static_template}\n{self._capability_host.static_sentence()}"

        # Always-inject the known user's curated profile (ADR-010). Resolved
        # once here so the same path drives BOTH the dedup below and the
        # injection further down. `profile_block` is the labeled context block
        # (None when no profile file exists -- graceful skip); `profile_path`
        # is the resolved on-disk file used to dedup the auto-inject copy.
        profile_path, profile_block = self._load_user_profile_block()

        # Dedup against the auto-inject: drop the profile's own chunk from the
        # retrieval result so the body is injected exactly once (at the
        # always-present block above), never duplicated inside the "Relevant
        # prose from your vault" assembly. Mutating `retrieval_result` in place
        # (facts + formatted_context) ensures BOTH the budget-planner path
        # (which re-renders from facts) and the legacy path (which reads
        # formatted_context) observe the deduped result consistently. The
        # sidecar INDEX is untouched -- the profile stays retrievable for
        # content queries (e.g. "Slalom"); only the injection layer dedups.
        if profile_path is not None and retrieval_result is not None:
            # The dedup assigns a new list, so `facts_before` keeps the old one.
            facts_before = retrieval_result.facts
            self._dedup_profile_from_retrieval(retrieval_result, profile_path)
            self._feed_trace(
                scope,
                lambda trace: trace.auto_inject_profile_dedup(
                    refs_removed(facts_before, retrieval_result.facts)
                ),
            )

        # Delta parts charged whole: the date line, the interruption note and
        # the live-data advisory. Retrieval is added after planning, pruned to
        # what is left.
        whole_parts: list[TurnDeltaPart] = []
        if self.config.date_line:
            # The turn's fact-time, read once. Under a hydration clock it is the
            # corpus's authored time, keyed as `_record_turn_event` keys it, so
            # the prompt names the day the turn is recorded on; otherwise it is
            # the handler's clock, and the event store is not read.
            if fact_time is not None:
                now = fact_time
            elif scope is not None and self._hydration_clock is not None:
                now = self._resolve_recorded_at(
                    scope.session_id, self._event_turn_index(scope.session_id)
                )
            else:
                now = self._now_fn()
            today = now.astimezone(self.config.memory.tz).date()
            whole_parts.append(
                TurnDeltaPart(
                    kind="clock",
                    text=(
                        f"Today is {today.strftime('%A')}, {today.day} "
                        f"{today.strftime('%B')} {today.year}."
                    ),
                    prunable=False,
                )
            )
        if interruption_note is not None:
            whole_parts.append(
                TurnDeltaPart(
                    kind="interruption",
                    text=_INTERRUPTION_NOTES[interruption_note],
                    prunable=False,
                )
            )
        if retrieval_result and retrieval_result.requires_mcp and retrieval_result.suggested_tools:
            whole_parts.append(
                TurnDeltaPart(
                    kind="live_advisory",
                    text=(
                        "This query appears to request real-time information. Consider using\n"
                        "available tools for current data rather than relying on stored "
                        "knowledge.\nSuggested tools: %s"
                        % ", ".join(retrieval_result.suggested_tools)
                    ),
                    prunable=False,
                )
            )
        if origin == "voice" and channel == "tts":
            whole_parts.append(
                TurnDeltaPart(kind="register", text=SPOKEN_REGISTER_TEXT, prunable=False)
            )

        # The full history plus the pending message: the strategy chooses the
        # window, so the start can stay put across turns instead of sliding.
        full_history = [
            *session.get_history(None),
            {"role": "user", "content": pending_user_message},
        ]

        # Pre-load the conventions block so the planner can charge it as a
        # fixed segment (it is appended unconditionally below). Formatted
        # form is what gets counted -- that is what lands in the message.
        conventions_content = self._conventions_loader.load_vault_root()
        conventions_message = (
            self._conventions_loader.format_for_prompt(conventions_content)
            if conventions_content is not None
            else None
        )

        # The memory block, charged whole against the retrieval allowance.
        memory_part = (
            TurnDeltaPart(kind="memory", text=memory_result.block_text, prunable=False)
            if memory_result is not None and memory_result.block_text
            else None
        )

        # --- Cluster 6: budget planning ---
        if self._budget_planner is not None:
            planner = self._budget_planner

            def planned(part: TurnDeltaPart | None) -> BudgetPlan:
                return planner.plan(
                    persona_text=persona_text,
                    static_text=static_template,
                    retrieval_result=retrieval_result,
                    history=full_history,
                    tools=self._tool_schemas,
                    max_output_tokens=max_output_tokens,
                    # Always-injected blocks below MUST be charged as fixed cost
                    # or they silently eat the 8K quality envelope past the
                    # 256-token safety margin (deep review phase1-conversation-1).
                    extra_fixed_texts=[
                        t
                        for t in (
                            self._register_prompt,
                            conventions_message,
                            profile_block,
                            capability_block,
                        )
                        if t is not None
                    ],
                    max_history=max_history,
                    delta_parts=whole_parts if part is None else [*whole_parts, part],
                )

            plan = planned(memory_part)
            # A block packed to the allowance before the capability step can meet a
            # smaller one; it is rebuilt to the plan's budget, and dropped if it still
            # does not fit.
            while memory_part is not None and not plan.memory_fits:
                fitted = fit_memory(plan.retrieval_budget) if fit_memory is not None else None
                memory_part = (
                    TurnDeltaPart(kind="memory", text=fitted.block_text, prunable=False)
                    if fitted is not None and fitted.block_text
                    else None
                )
                plan = planned(memory_part)
            retrieval_text = plan.pruned_retrieval_text
            window = plan.pruned_history
            history_compacted = plan.history_compacted
            # Covers the minimal fallback too: a plan that does not fit is
            # recorded with `fits` false, and its facts as `dropped_no_fit`.
            # `history_raw` counts the list the planner chose the window
            # from, so `history_kept` (the window) never exceeds it.
            self._feed_trace(
                scope, lambda trace: trace.budget_planned(plan, history_raw=len(full_history))
            )
            if not plan.fits:
                logger.warning(
                    "[BUDGET] Context budget exceeded: fixed_cost=%d total_budget=%d. "
                    "Degrading to minimal prompt (no retrieval, no history).",
                    plan.fixed_cost,
                    plan.total_budget,
                )
            elif plan.facts_dropped or plan.history_compacted == "budget":
                logger.info(
                    "[BUDGET] Pruned: retrieval=%d used / %d budget (%d facts kept, %d dropped) | "
                    "history=%d used / %d budget (%d kept / %d in session) | fixed_cost=%d "
                    "total=%d",
                    plan.retrieval_used,
                    plan.retrieval_budget,
                    plan.facts_kept,
                    plan.facts_dropped,
                    plan.history_used,
                    plan.history_budget,
                    len(window),
                    len(full_history),
                    plan.fixed_cost,
                    plan.total_budget,
                )
        else:
            # Budget disabled: full retrieval text; the strategy still picks
            # the window, with no token limit.
            retrieval_text = (
                retrieval_result.formatted_context
                if retrieval_result and retrieval_result.total_facts > 0
                else None
            )
            selection = self._history_strategy.select(
                full_history,
                sys.maxsize,
                self._prompt_counter,
                max_messages=max_history,
                high_water_factor=self._context_budget_config.history_high_water_factor,
            )
            window = selection.messages
            history_compacted = selection.compacted

        # The window is a tail of `full_history`, whose last element is the
        # pending message. That message is sent below as the final user
        # message, with the delta, whether or not the window kept it.
        window_start = len(full_history) - len(window)
        history = full_history[min(window_start, len(full_history) - 1) : -1]

        parts = list(whole_parts)
        if retrieval_text:
            if retrieval_result:
                logger.info(
                    "[AUTO-RAG] Injecting retrieval context: intent=%s, facts=%d, chunks=%d",
                    retrieval_result.intent,
                    retrieval_result.total_facts,
                    retrieval_result.document_chunks_used,
                )
            parts.append(TurnDeltaPart(kind="retrieval", text=retrieval_text, prunable=True))
        if memory_part is not None:
            parts.append(memory_part)
        final_messages, delta_text = _render_turn_delta(
            parts, pending_user_message, self._context_budget_config.delta_placement
        )

        # --- Compose messages ---
        # Ordering rationale (KV-cache discipline, G6 in parity audit v2.1):
        # llama.cpp's KV cache is prefix-based -- once a token mismatches, all
        # subsequent positions must re-process. So stable content goes at the
        # front and everything that varies per turn goes last:
        #   1. Persona block       (stable within session; cached MistContext)
        #   1b. Register prompt    (fixed for the handler's lifetime)
        #   2. Static template     (stable across all sessions)
        #   3. MIST.md             (stable across turns; mtime-cached)
        #   3b. User profile       (stable until the profile file changes)
        #   4. History             (append-only between stepped window moves)
        #   4b. Capability block   (VARIES per turn: this turn's call outcomes)
        #   5. Delta + user text   (VARIES per turn: note, retrieval, advisory)
        # Before the cache-stable layout, retrieval and the advisory sat
        # between the prefix and the history, so a new retrieval block broke
        # the cache for the whole history on every turn.
        messages: list[dict[str, str]] = []

        # 1. Persona block (Cluster 3)
        if persona_text is not None:
            messages.append({"role": "system", "content": persona_text})

        # 1b. Register prompt: the same on every turn, so it is prefix.
        if self._register_prompt is not None:
            messages.append({"role": "system", "content": self._register_prompt})

        # 2. Static system template
        messages.append({"role": "system", "content": static_template})

        # 3. Vault conventions (ADR-014): MIST.md auto-load as user message.
        # Mirrors Claude Code's CLAUDE.md user-message-after-system-prompt
        # position. Placed in the stable prefix to preserve KV-cache reuse
        # across turns (parity audit v2.1 G6). Omitted when no conventions
        # file exists (vault-less or test contexts).
        if conventions_message is not None:
            messages.append({"role": "user", "content": conventions_message})

        # 3b. User profile (ADR-010): always-inject the known user's curated
        # users/<user_id>.md body, independent of retrieval similarity/intent
        # -- the analog of the MIST.md conventions always-inject above. Placed
        # in the stable prefix (before history and the delta) so it does not
        # break KV-cache reuse across turns, and deduped against the
        # auto-inject earlier so the body appears exactly once. Omitted when
        # no profile file exists (graceful skip).
        if profile_block is not None:
            logger.debug("[USER-PROFILE] Injecting curated profile from %s", profile_path)
            messages.append({"role": "user", "content": profile_block})

        if standing is not None:
            # The standing documents just placed, named by kind and ref, without text.
            if mist_context is not None:
                standing.append(
                    StandingSource(
                        kind="self_model", ref=mist_context.vault_note_path or "mist-identity"
                    )
                )
            if conventions_message is not None:
                standing.append(StandingSource(kind="conventions", ref="MIST.md"))
            if profile_block is not None and profile_path is not None:
                # `_resolve_user_profile_path` builds the path under the vault root.
                try:
                    profile_ref = profile_path.relative_to(Path(self.config.vault.root))
                except ValueError:
                    profile_ref = Path(profile_path.name)
                standing.append(StandingSource(kind="profile", ref=profile_ref.as_posix()))

        prefix_messages = list(messages)

        # 4. Conversation history (raw, as stored)
        messages.extend(history)

        # 4b. Capability actions block: this turn's call outcomes, already
        # decided, so the model describes them rather than deciding them. It
        # varies per turn, so it opens the tail after the history, ahead of
        # the delta.
        if capability_block:
            messages.append({"role": "system", "content": capability_block})

        # 5. The delta and the user's words, last.
        messages.extend(final_messages)

        tools_json = json.dumps(self._tool_schemas, sort_keys=True)
        counter = self._prompt_counter
        # The actions block sits in the tail with the delta, so it counts there.
        delta_tokens_est = counter.count(delta_text)
        if capability_block:
            delta_tokens_est += counter.count(capability_block)
        return PromptLayout(
            messages=messages,
            prefix_fingerprint=(
                ("persona", _sha256(persona_text or "")),
                ("register prompt", _sha256(self._register_prompt or "")),
                ("static template", _sha256(static_template)),
                ("MIST.md conventions", _sha256(conventions_message or "")),
                ("user profile", _sha256(profile_block or "")),
                ("tool schemas", _sha256(tools_json)),
            ),
            prefix_tokens_est=counter.count_messages(prefix_messages) + counter.count(tools_json),
            history_tokens_est=counter.count_messages(history),
            delta_tokens_est=delta_tokens_est,
            history_compacted=history_compacted,
        )

    def _note_prefix_change(
        self, session_id: str, fingerprint: tuple[tuple[str, str], ...]
    ) -> bool:
        """Record this turn's stable-prefix fingerprint; log and report a change.

        A changed prefix means llama-server re-processes the whole prompt,
        so the log names which component moved. The persona comes from the
        per-session `MistContext` cache, so a changed persona means that
        entry was evicted and refetched with new content. The first turn of a session has nothing to compare against
        and reports no change.

        Args:
            session_id: The session the turn belongs to.
            fingerprint: `PromptLayout.prefix_fingerprint` for this turn.

        Returns:
            True when the session had a previous fingerprint and it differs.
        """
        previous = self._prefix_fingerprints.get(session_id)
        self._prefix_fingerprints[session_id] = fingerprint
        if previous is None or previous == fingerprint:
            return False
        old = dict(previous)
        changed = [name for name, digest in fingerprint if old.get(name) != digest]
        logger.info(
            "[PROMPT] Stable prefix changed for session %s: %s",
            session_id,
            ", ".join(changed),
        )
        return True

    def clear_session(self, session_id: str):
        """Clear a conversation session."""
        if session_id in self.sessions:
            del self.sessions[session_id]
            # End event store session. Since the R1.3.1 fix-round
            # id-namespace collapse, session_id IS the event store's
            # session_id, so there is no local mapping to check first --
            # `end_session` is itself a safe no-op (with a logged warning)
            # if this session_id never got a turn recorded.
            if self.event_store:
                try:
                    self.event_store.end_session(session_id)
                except Exception as e:
                    logger.error("Failed to end event store session: %s", e)
            # Evict cached MistContext so the next session gets a fresh fetch.
            self._mist_context_cache.pop(session_id, None)
            self._prefix_fingerprints.pop(session_id, None)
            logger.info(f"Cleared session: {session_id}")

    def get_session_info(self, session_id: str) -> dict[str, Any] | None:
        """Get information about a session."""
        if session_id not in self.sessions:
            return None

        session = self.sessions[session_id]
        return {
            "session_id": session.session_id,
            "user_id": session.user_id,
            "started_at": session.started_at.isoformat(),
            "message_count": len(session.messages),
            "last_message": session.messages[-1].content if session.messages else None,
        }
