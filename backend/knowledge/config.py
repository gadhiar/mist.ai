"""Knowledge System Configuration.

Central configuration for Neo4j connection, embedding models, and extraction settings.
"""

import os
import re
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from dotenv import load_dotenv

from backend.knowledge.version_stamps import EXTRACTION_VERSION, ONTOLOGY_VERSION
from backend.memory.config import MemoryConfig

load_dotenv()


@dataclass
class Neo4jConfig:
    """Neo4j database configuration."""

    uri: str = "bolt://localhost:7687"  # Default Neo4j Desktop URI
    username: str = "neo4j"
    password: str = os.getenv("NEO4J_PASSWORD")
    database: str = "neo4j"  # Default database name

    @classmethod
    def from_env(cls) -> "Neo4jConfig":
        """Load configuration from environment variables."""
        return cls(
            uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            username=os.getenv("NEO4J_USERNAME", "neo4j"),
            password=os.getenv("NEO4J_PASSWORD"),
            database=os.getenv("NEO4J_DATABASE", "neo4j"),
        )


@dataclass
class EmbeddingConfig:
    """Embedding model configuration."""

    model_name: str = "all-MiniLM-L6-v2"  # Fast, local model
    dimension: int = 384  # MiniLM embedding dimension
    # `cpu` by default so the model takes no GPU memory from a game or the
    # LLM; `auto` defers to sentence-transformers, which picks CUDA when present.
    device: str = "cpu"

    @classmethod
    def from_env(cls) -> "EmbeddingConfig":
        """Load configuration from environment variables.

        Raises:
            ValueError: `EMBEDDING_DEVICE` is not `auto`, `cpu`, `cuda` or
                `cuda:<n>`. A typo fails at startup rather than surfacing as a
                torch error on the first embedding, or silently on the GPU.
        """
        device = os.getenv("EMBEDDING_DEVICE", "cpu")
        if device not in ("auto", "cpu", "cuda") and not re.fullmatch(r"cuda:[0-9]+", device):
            raise ValueError(
                f"EMBEDDING_DEVICE must be auto, cpu, cuda or cuda:<n>, got {device!r}"
            )
        return cls(
            model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
            dimension=int(os.getenv("EMBEDDING_DIMENSION", "384")),
            device=device,
        )

    def resolved_device(self) -> str | None:
        """Return the device to pass to `EmbeddingGenerator`, None for `auto`.

        None is what tells sentence-transformers to choose the device itself.
        """
        return None if self.device == "auto" else self.device


# A role is a caller of the LLM that may run on its own server and model. Each
# role reads `MIST_LLM_<ROLE>_URL` and `MIST_LLM_<ROLE>_MODEL`, so adding one is
# a new value here and its two variables, with no new code path.
LLMRole = Literal["conversation"]
LLM_ROLES: tuple[LLMRole, ...] = ("conversation",)

# How the conversation prompt renders the persona. `production` is the seeded
# identity with its rules and the casual-register line; `voice_guide` is the
# identity without rules and the voice guide in `personality.yaml`. One value
# drives both halves, so the identity block and the register line cannot mix.
PersonaStyle = Literal["production", "voice_guide"]
PERSONA_STYLES: tuple[PersonaStyle, ...] = ("production", "voice_guide")


@dataclass(frozen=True, slots=True)
class LLMEndpoint:
    """One llama-server (or Ollama) host and the model id requests name on it."""

    base_url: str
    model: str


@dataclass
class LLMConfig:
    """LLM model configuration.

    Temperature is split into two scopes:
    - `temperature` (default 0.0) is used by the extraction pipeline for
      JSON reliability. Extraction call sites read this field.
    - `conversation_temperature` (default 0.7) is used by ConversationHandler
      for natural assistant voice. Conversation call sites read this field.

    Keeping the original `temperature` field as extraction-default avoids
    a rename that would churn through 10+ extraction call sites.

    `model` and `base_url` are the base endpoint: extraction and curation
    always use it. `roles` holds an endpoint only for a role whose URL
    variable is set, so an unset role resolves to the base through
    `endpoint` and nothing changes for it. `backend` and the sampling fields
    apply to every endpoint.
    """

    model: str = "gemma-4-e4b"
    base_url: str = "http://localhost:8080"  # llama-server default
    temperature: float = 0.0  # Deterministic for extraction
    conversation_temperature: float = 0.7  # Natural voice for conversation
    # Cluster 6: max_tokens for conversation calls. Defaulted to 1024 (up from
    # the historical 400) after the 2026-04-21 V6 diagnostic showed 15/30 V6
    # turns were "GHOST" — completion_tokens=400 with empty content and no
    # tool_calls, indicating truncated tool-call JSON cut off at max_tokens.
    # 1024 gives tool-call emission room to complete.
    conversation_max_tokens: int = 1024
    backend: str = "llamacpp"  # "llamacpp" or "ollama"
    # MIS-171 T4 decision 6: tool-dispatch turns (LLMRequest.tools set, no
    # caller-set thinking) get a bounded reasoning_budget_tokens on the first
    # attempt, consumed by backend.llm.adaptive_thinking.AdaptiveThinkingProvider
    # (wired outermost in backend.factories.build_llm_provider). `None` means
    # "off" -- the wrapper is not installed at all. A non-None value is only
    # ever sent when the caller left `LLMRequest.thinking` unset; it never
    # overrides an explicit thinking config.
    tool_thinking_budget_tokens: int | None = 1024
    # A typed turn's output limit. A typed turn leaves thinking unset, so its
    # reasoning comes out of the same `max_tokens` as its reply; `None` derives
    # the limit at each turn in `output_limit`, so it follows a later change to
    # `conversation_max_tokens` or the thinking budget.
    typed_max_tokens: int | None = None
    # A spoken reply cannot start before its first words exist, so a voice
    # turn sends its voice thinking setting on both passes: a positive value
    # is sent as the reasoning budget, and 0 turns thinking off
    # (`ThinkingConfig(enabled=False)`), not a zero budget, which on Gemma 4
    # force-closes the thinking channel and puts the model's plan in the
    # reply. Being caller-set, either form keeps `AdaptiveThinkingProvider`
    # from budgeting and retrying the turn.
    voice_thinking_budget_tokens: int = 0
    # The earliest character a `tts` turn's first emission may be cut at, so
    # the first spoken segment is long enough to sound like a phrase.
    voice_first_segment_min_chars: int = 40
    # Only roles whose URL variable is set. A factory, not an env read: the
    # class-level `os.getenv` defaults elsewhere in this module are baked in
    # at import (KNOWN_ISSUES.md), so the role variables are read in
    # `from_env` alone.
    roles: dict[str, LLMEndpoint] = field(default_factory=dict)

    def endpoint(self, role: LLMRole | None) -> LLMEndpoint:
        """The endpoint `role` calls: its own when set, else the base.

        Raises:
            ValueError: `role` is not None and not in `LLM_ROLES`. A typo
                would otherwise fall back to the base without a sign.
        """
        if role is not None and role not in LLM_ROLES:
            raise ValueError(f"Unknown LLM role {role!r}; known roles: {', '.join(LLM_ROLES)}")
        if role is not None and role in self.roles:
            return self.roles[role]
        return LLMEndpoint(base_url=self.base_url, model=self.model)

    def output_limit(self, origin: str) -> int:
        """The `max_tokens` a turn of `origin` sends and the planner reserves.

        A voice turn sends its thinking setting itself, so it keeps
        `conversation_max_tokens`. Any other turn leaves thinking to
        `AdaptiveThinkingProvider`, which may spend `tool_thinking_budget_tokens`
        before the reply starts, so its limit is the voice reply's room plus
        that budget unless `typed_max_tokens` sets it; a typed reply sharing
        the voice limit with its thinking could end at `finish_reason=length`.
        Derived here, at each call, rather than when the config is built, so
        the limit follows a later change to either field.
        """
        if origin == "voice":
            return self.conversation_max_tokens
        if self.typed_max_tokens is not None:
            return self.typed_max_tokens
        return self.conversation_max_tokens + (self.tool_thinking_budget_tokens or 0)

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Load configuration from environment variables.

        Raises:
            ValueError: A role's model variable is set without its URL
                variable, or a role's URL is not an `http` or `https` URL
                with a host. Both fail at startup rather than at the first
                turn's LLM call. Also when `MIST_VOICE_THINKING_BUDGET_TOKENS`
                or `MIST_VOICE_FIRST_SEGMENT_MIN_CHARS` is not a whole number
                of zero or more, or when `LLM_TYPED_MAX_TOKENS` is set and is
                not a whole number of 1 or more.
        """
        backend = os.getenv("LLM_BACKEND", "llamacpp")
        default_url = "http://localhost:11434" if backend == "ollama" else "http://localhost:8080"
        raw_thinking_budget = os.getenv("MIST_TOOL_THINKING_BUDGET", "1024").strip()
        tool_thinking_budget_tokens = (
            None if raw_thinking_budget.lower() == "off" else int(raw_thinking_budget)
        )
        model = os.getenv("MODEL", "gemma-4-e4b")
        return cls(
            model=model,
            base_url=os.getenv("LLM_SERVER_URL", default_url),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
            conversation_temperature=float(os.getenv("LLM_CONVERSATION_TEMPERATURE", "0.7")),
            conversation_max_tokens=int(os.getenv("LLM_CONVERSATION_MAX_TOKENS", "1024")),
            backend=backend,
            tool_thinking_budget_tokens=tool_thinking_budget_tokens,
            typed_max_tokens=cls._typed_max_tokens_from_env(),
            voice_thinking_budget_tokens=cls._non_negative_int_from_env(
                "MIST_VOICE_THINKING_BUDGET_TOKENS", 0
            ),
            voice_first_segment_min_chars=cls._non_negative_int_from_env(
                "MIST_VOICE_FIRST_SEGMENT_MIN_CHARS", 40
            ),
            roles=cls._roles_from_env(default_model=model),
        )

    @staticmethod
    def _non_negative_int_from_env(name: str, default: int) -> int:
        """Read a count that must be zero or more, naming `name` when it is not.

        `ThinkingConfig` refuses a negative budget, so a negative budget would
        otherwise fail every voice turn, far from the setting; a negative
        minimum length can only be a typo. Either fails at startup with the
        variable named, as does a value `int()` cannot read.
        """
        raw = os.getenv(name, "").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(f"{name} must be a whole number, got {raw!r}") from None
        if value < 0:
            raise ValueError(f"{name} must be zero or more, got {value}")
        return value

    @staticmethod
    def _typed_max_tokens_from_env() -> int | None:
        """Read `LLM_TYPED_MAX_TOKENS`; unset or blank leaves the limit derived.

        A limit below 1, or a value `int()` cannot read, is refused at startup
        with the variable named.
        """
        name = "LLM_TYPED_MAX_TOKENS"
        raw = os.getenv(name, "").strip()
        if not raw:
            return None
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(f"{name} must be a whole number, got {raw!r}") from None
        if value < 1:
            raise ValueError(f"{name} must be 1 or more, got {value}")
        return value

    @staticmethod
    def _roles_from_env(default_model: str) -> dict[str, LLMEndpoint]:
        """Read each role's endpoint; a role with no URL is left out.

        An empty or blank variable counts as unset, as a `.env` line `NAME=`
        leaves it.
        """
        roles: dict[str, LLMEndpoint] = {}
        for role in LLM_ROLES:
            url_var = f"MIST_LLM_{role.upper()}_URL"
            model_var = f"MIST_LLM_{role.upper()}_MODEL"
            url = os.getenv(url_var, "").strip()
            role_model = os.getenv(model_var, "").strip()
            if not url:
                if role_model:
                    raise ValueError(
                        f"{model_var} is set but {url_var} is not; set both or neither"
                    )
                continue
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.netloc:
                raise ValueError(f"{url_var} must be an http or https URL with a host, got {url!r}")
            roles[role] = LLMEndpoint(base_url=url, model=role_model or default_model)
        return roles


@dataclass
class ExtractionConfig:
    """Entity extraction configuration."""

    # Extraction settings
    extract_node_properties: bool = True  # Extract node descriptions
    extract_relationship_properties: bool = True  # Extract edge descriptions

    # Ontology constraints (None = dynamic extraction)
    allowed_nodes: list[str] | None = None
    allowed_relationships: list[str] | None = None

    # LLM instructions for extraction
    additional_instructions: str = """
    Extract entities and relationships from this conversational statement.

    CRITICAL RULES:
    1. ALWAYS create a "User" entity for first-person pronouns (I, me, my, mine)
    2. The User is the SUBJECT performing actions - relationships flow FROM User TO other entities
    3. Relationship direction MUST be correct: subject -[VERB]-> object
       - "Sarah taught me React" -> Sarah -[TAUGHT]-> User (subject is Sarah), User -[LEARNED]-> React
       - "I use Python" -> User -[USES]-> Python (NOT Python uses anything)
       - "I work on Project" -> User -[WORKS_ON]-> Project

    Entity Guidelines:
    - Extract: tools, technologies, projects, topics, skills, people, organizations
    - Do NOT extract: dates, durations, numbers, quantities as entities (use as relationship properties)
    - Avoid creating "X of Y" entities - extract the main entity only (not "packaging system of Python")
    - Use consistent entity types: Tool, Technology, Project, Topic, Skill, Person, Organization

    Relationship Guidelines:
    - Core relationships: USES, PREFERS, WORKS_ON, KNOWS_ABOUT, INTERESTED_IN, DISLIKES, STRUGGLES_WITH
    - Teaching: TAUGHT, LEARNED, TEACHES, LEARNS_FROM
    - Skill level: EXPERT_IN, PROFICIENT_IN, BEGINNER_IN, LEARNING
    - Temporal: USED_TO_USE, PLANS_TO_LEARN (capture time in properties)
    - Negation: DOES_NOT_USE, AVOIDS, HAS_NOT_WORKED_WITH
    - Multi-entity: "I use X with Y" -> User -[USES]-> X, User -[USES]-> Y, X -[WORKS_WITH]-> Y

    Property Capture:
    - Temporal info: "for 3 months" -> {{duration: "3 months"}}
    - Time: "next month" -> {{when: "next month"}}
    - Proficiency: "expert", "beginner" -> {{proficiency: "expert"}}
    - Context: "in production", "daily" -> {{context: "in production"}}

    Common Patterns:
    - "I have trouble with X" -> User -[STRUGGLES_WITH]-> X
    - "I'm good at X" -> User -[PROFICIENT_IN]-> X
    - "X for Y" when both are tools -> User -[USES]-> X, X -[USED_FOR]-> Y
    - "X with Y" -> create relationships to BOTH, plus X -[WORKS_WITH]-> Y if applicable
    - "prefer X over Y" -> User -[PREFERS]-> X (do NOT create relationship with Y)
    """

    # Confidence thresholds
    min_extraction_confidence: float = 0.5  # Don't store extractions below this

    # Significance gate -- utterances scoring below this are skipped
    significance_threshold: float = 0.3

    # Rate limiting -- max extraction calls per minute
    rate_limit_max_per_minute: int = 30

    # Input deduplication -- skip near-duplicate utterances
    dedup_similarity_threshold: float = 0.95
    dedup_cache_size: int = 200
    dedup_cache_ttl_seconds: int = 300

    @classmethod
    def from_env(cls) -> "ExtractionConfig":
        """Load configuration from environment variables."""
        return cls(
            extract_node_properties=os.getenv("EXTRACT_NODE_PROPERTIES", "true").lower() == "true",
            extract_relationship_properties=os.getenv("EXTRACT_REL_PROPERTIES", "true").lower()
            == "true",
            min_extraction_confidence=float(os.getenv("MIN_EXTRACTION_CONFIDENCE", "0.5")),
            significance_threshold=float(os.getenv("SIGNIFICANCE_THRESHOLD", "0.3")),
            rate_limit_max_per_minute=int(os.getenv("RATE_LIMIT_MAX_PER_MINUTE", "30")),
            dedup_similarity_threshold=float(os.getenv("DEDUP_SIMILARITY_THRESHOLD", "0.95")),
            dedup_cache_size=int(os.getenv("DEDUP_CACHE_SIZE", "200")),
            dedup_cache_ttl_seconds=int(os.getenv("DEDUP_CACHE_TTL_SECONDS", "300")),
        )


@dataclass
class VectorStoreConfig:
    """Vector store configuration."""

    backend: str = "lancedb"
    data_dir: str = "data/vector_store"
    similarity_threshold: float = 0.6
    batch_size: int = 100
    collection_name: str = "mist_knowledge"

    @classmethod
    def from_env(cls) -> "VectorStoreConfig":
        """Load configuration from environment variables."""
        return cls(
            backend=os.getenv("VECTOR_STORE_BACKEND", "lancedb"),
            data_dir=os.getenv("VECTOR_STORE_DATA_DIR", "data/vector_store"),
            similarity_threshold=float(os.getenv("VECTOR_STORE_SIMILARITY_THRESHOLD", "0.6")),
            batch_size=int(os.getenv("VECTOR_STORE_BATCH_SIZE", "100")),
            collection_name=os.getenv("VECTOR_STORE_COLLECTION", "mist_knowledge"),
        )


@dataclass
class EventStoreConfig:
    """Event store (Layer 1) configuration."""

    enabled: bool = True  # Master switch for event store recording
    db_path: str | None = None  # Defaults to ~/.mist/event_store.db
    audio_dir: str | None = None  # Defaults to ~/.mist/audio/
    # R1.4 Task 10: closes the gap T3 left open -- the `origin` column
    # (EventStore.start_session) existed but nothing ever set it to
    # anything but its "real" default, so harness/probe traffic recorded
    # as real and would have polluted an R1.6 rebuild. Default direction is
    # deliberate: a deployment that forgets to set this is counted as real
    # rather than silently excluded from a future rebuild.
    session_origin: str = "real"

    @classmethod
    def from_env(cls) -> "EventStoreConfig":
        """Load configuration from environment variables."""
        return cls(
            enabled=os.getenv("EVENT_STORE_ENABLED", "true").lower() == "true",
            db_path=os.getenv("EVENT_STORE_DB_PATH"),
            audio_dir=os.getenv("EVENT_STORE_AUDIO_DIR"),
            session_origin=os.getenv("MIST_SESSION_ORIGIN", "real"),
        )


@dataclass
class IngestionConfig:
    """Document ingestion pipeline configuration."""

    chunk_size: int = 512
    chunk_overlap: int = 64
    batch_size: int = 100
    dedup_window_days: int = 30

    @classmethod
    def from_env(cls) -> "IngestionConfig":
        """Load configuration from environment variables."""
        return cls(
            chunk_size=int(os.getenv("INGESTION_CHUNK_SIZE", "512")),
            chunk_overlap=int(os.getenv("INGESTION_CHUNK_OVERLAP", "64")),
            batch_size=int(os.getenv("INGESTION_BATCH_SIZE", "100")),
            dedup_window_days=int(os.getenv("INGESTION_DEDUP_WINDOW_DAYS", "30")),
        )


@dataclass
class QueryIntentConfig:
    """Configuration for query intent classification.

    Includes RRF (Reciprocal Rank Fusion) parameters used by
    KnowledgeRetriever when merging graph and vector results
    during hybrid retrieval.
    """

    hybrid_threshold: float = 0.4
    confidence_base: float = 0.5
    confidence_per_match: float = 0.1
    min_confidence: float = 0.3

    # RRF merge parameters
    # rrf_k lowered from 60 to 15 for steeper rank separation on broad
    # queries (Task 2). Smaller k weights the top ranks more heavily, so
    # high-ranked hits dominate the fused score instead of the long flat
    # tail that k=60 produced. Override via the RRF_K env var.
    rrf_k: int = 15
    rrf_vector_weight: float = 0.5
    rrf_graph_weight: float = 0.5
    max_vector_results: int = 20
    max_graph_results: int = 20

    # ADR-010 Cluster 8 Phase 9: vault sidecar as a third RRF retriever.
    # Default weights mirror the ADR table:
    #   historical 0.2/0.7/0.1, structural 0.7/0.2/0.1,
    #   identity 0.5/0.1/0.4, hybrid 0.4/0.4/0.2.
    # We expose hybrid + historical defaults here. structural maps to
    # the existing `relational` intent (graph-only path, no merge).
    rrf_vault_weight: float = 0.4  # hybrid-intent default
    max_vault_results: int = 20
    rrf_historical_graph_weight: float = 0.2
    rrf_historical_vector_weight: float = 0.1
    rrf_historical_vault_weight: float = 0.7

    @classmethod
    def from_env(cls) -> "QueryIntentConfig":
        """Load configuration from environment variables."""
        return cls(
            hybrid_threshold=float(os.getenv("QUERY_HYBRID_THRESHOLD", "0.4")),
            confidence_base=float(os.getenv("QUERY_CONFIDENCE_BASE", "0.5")),
            confidence_per_match=float(os.getenv("QUERY_CONFIDENCE_PER_MATCH", "0.1")),
            min_confidence=float(os.getenv("QUERY_MIN_CONFIDENCE", "0.3")),
            rrf_k=int(os.getenv("RRF_K", "15")),
            rrf_vector_weight=float(os.getenv("RRF_VECTOR_WEIGHT", "0.5")),
            rrf_graph_weight=float(os.getenv("RRF_GRAPH_WEIGHT", "0.5")),
            max_vector_results=int(os.getenv("MAX_VECTOR_RESULTS", "20")),
            max_graph_results=int(os.getenv("MAX_GRAPH_RESULTS", "20")),
            rrf_vault_weight=float(os.getenv("RRF_VAULT_WEIGHT", "0.4")),
            max_vault_results=int(os.getenv("MAX_VAULT_RESULTS", "20")),
            rrf_historical_graph_weight=float(os.getenv("RRF_HISTORICAL_GRAPH_WEIGHT", "0.2")),
            rrf_historical_vector_weight=float(os.getenv("RRF_HISTORICAL_VECTOR_WEIGHT", "0.1")),
            rrf_historical_vault_weight=float(os.getenv("RRF_HISTORICAL_VAULT_WEIGHT", "0.7")),
        )


@dataclass
class ContextBudgetConfig:
    """Cluster 6: budget-aware context assembly for ConversationHandler._build_messages.

    The model's usable attention window is usually smaller than its configured
    context window. Gemma 4 E4B at 32K ctx_size still degrades quality past
    its trained context (~8K). This config caps the total prompt budget and
    splits the remainder (after the stable prefix and tools) between the
    per-turn delta and history.

    - `context_window` is the hard ceiling; output `max_tokens` is subtracted.
      MIS-171 T4: this may be the literal string `"auto"` after `from_env()`
      (the new default when `MIST_CTX_BUDGET_WINDOW` is unset or `"auto"`) --
      an unresolved sentinel meaning "read the server's real n_ctx at
      startup". A raw `ContextBudgetConfig(...)` construction (tests, the
      eval harness) still defaults to and accepts a concrete int directly, and
      an explicit `MIST_CTX_BUDGET_WINDOW` integer always wins over "auto".
      `backend.factories.resolve_context_budget_window` performs the "auto"
      -> int resolution; `ContextBudgetPlanner.__init__` refuses a
      non-int `context_window` so an unresolved config can never silently
      reach the arithmetic in `plan()`.
    - `output_reserve_tokens` additionally reserves headroom for the completion.
    - `safety_margin_tokens` is extra headroom for tokenizer inaccuracy.
    - `retrieval_budget_ratio` caps retrieval at this share of the budget
      left after the prefix; retrieval is also held to the delta reserve.
    - `history_strategy` names a strategy registered in
      `backend.chat.context_budget`: `stable_window` (the default) or
      `sliding_window`.
    - `turn_delta_max_tokens` is the token cap for the per-turn delta (the
      context that varies every turn: clock, interruption, retrieval, memory,
      active and register). The planner reserves it whole on every
      turn, so the history budget does not move when the delta does.
    - `delta_placement` is where that delta goes: `user_prefix`, ahead of
      the user's words in the final user message, or `system_tail`, a system
      message directly before the final user message.
    - `history_high_water_factor` is how far, as a multiple of the history
      message cap, `stable_window` lets the window grow before its start
      steps forward. Below 1.0 the window could never hold the cap.

    Raises:
        ValueError: `delta_placement` is not one of the two placements, or
            `history_high_water_factor` is below 1.0.
    """

    context_window: int | str = (
        8192  # Effective usable window; "auto" after from_env() means unresolved
    )
    output_reserve_tokens: int = 512  # Headroom for completion output
    safety_margin_tokens: int = 256  # Absorbs tokenizer estimation error
    retrieval_budget_ratio: float = 0.4  # 40% of flex budget to retrieval
    history_strategy: str = "stable_window"  # stable_window | sliding_window
    enabled: bool = True  # Master switch; False keeps legacy behavior
    turn_delta_max_tokens: int = 1000
    delta_placement: str = "user_prefix"  # user_prefix | system_tail, checked below
    history_high_water_factor: float = 2.0

    def __post_init__(self) -> None:
        """Reject a placement or high-water factor the prompt layout cannot use."""
        if self.delta_placement not in ("user_prefix", "system_tail"):
            raise ValueError(
                f"delta_placement must be 'user_prefix' or 'system_tail' "
                f"(MIST_CTX_BUDGET_DELTA_PLACEMENT), got {self.delta_placement!r}"
            )
        if self.history_high_water_factor < 1.0:
            raise ValueError(
                f"history_high_water_factor must be at least 1.0 "
                f"(MIST_CTX_BUDGET_HISTORY_HIGH_WATER), got {self.history_high_water_factor!r}"
            )

    @classmethod
    def from_env(cls) -> "ContextBudgetConfig":
        """Load context-budget configuration from environment variables.

        `MIST_CTX_BUDGET_WINDOW` unset or literal `"auto"` (case-insensitive,
        the new default) yields the unresolved `"auto"` sentinel -- see the
        class docstring. Any other value must parse as an int and wins over
        auto-detection.
        """
        raw_window = os.getenv("MIST_CTX_BUDGET_WINDOW", "auto").strip()
        context_window: int | str = "auto" if raw_window.lower() == "auto" else int(raw_window)
        return cls(
            context_window=context_window,
            output_reserve_tokens=int(os.getenv("MIST_CTX_BUDGET_OUTPUT_RESERVE", "512")),
            safety_margin_tokens=int(os.getenv("MIST_CTX_BUDGET_SAFETY", "256")),
            retrieval_budget_ratio=float(os.getenv("MIST_CTX_BUDGET_RETRIEVAL_RATIO", "0.4")),
            history_strategy=os.getenv("MIST_CTX_BUDGET_HISTORY_STRATEGY", "stable_window"),
            enabled=os.getenv("MIST_CTX_BUDGET_ENABLED", "true").lower() == "true",
            turn_delta_max_tokens=int(os.getenv("MIST_CTX_BUDGET_TURN_DELTA_MAX_TOKENS", "1000")),
            delta_placement=os.getenv("MIST_CTX_BUDGET_DELTA_PLACEMENT", "user_prefix"),
            history_high_water_factor=float(os.getenv("MIST_CTX_BUDGET_HISTORY_HIGH_WATER", "2.0")),
        )


@dataclass(frozen=True, slots=True)
class ScopeClassifierConfig:
    """Configuration for Stage 1.5 subject-scope classifier (Cluster 1).

    The classifier is a small LLM call that tags each utterance as
    user-scope, system-scope, or third-party so the extraction prompt
    can weight its output correctly. This addresses Bug I/J extraction
    drift where MIST-self-reference utterances were mislabeled as
    user-scope facts.

    - `enabled` master switch. When False the pipeline skips Stage 1.5
      and the extractor treats subject_scope as "unknown".
    - `temperature` kept at 0.0 for deterministic classification.
    - `max_tokens` capped at 96 -- the expected JSON payload is ~40 tokens.
    - `timeout_seconds` soft upper bound before the call is considered
      failed and scope is returned as "unknown".
    """

    enabled: bool = True
    temperature: float = 0.0
    max_tokens: int = 96
    timeout_seconds: float = 5.0

    @classmethod
    def from_env(cls) -> "ScopeClassifierConfig":
        """Load scope-classifier configuration from environment variables."""
        return cls(
            enabled=os.getenv("MIST_SCOPE_CLASSIFIER_ENABLED", "true").lower() == "true",
            temperature=float(os.getenv("MIST_SCOPE_CLASSIFIER_TEMPERATURE", "0.0")),
            max_tokens=int(os.getenv("MIST_SCOPE_CLASSIFIER_MAX_TOKENS", "96")),
            timeout_seconds=float(os.getenv("MIST_SCOPE_CLASSIFIER_TIMEOUT_SECONDS", "5.0")),
        )


@dataclass(frozen=True, slots=True)
class VaultConfig:
    """Cluster 8 / ADR-010: vault layer (canonical user-approved history).

    The vault is a markdown corpus rendered to disk at `root`. MIST appends
    session-note turns and the user can edit prose directly with Obsidian or
    any text editor. The sidecar index (`SidecarIndexConfig`) and filewatcher
    (`FilewatcherConfig`) are paired subsystems that complete the layer.

    Defaults match ADR-010 implementation defaults section: container-relative
    `mist-memory/` root with host-side bind mount controlled by docker-compose
    `VAULT_HOST_PATH`. Session soft caps drive auto-split behavior.

    The default user id (`raj`) is used to bootstrap `users/<id>.md` from
    the versioned seed source (`mist-memory/seed/`) on first run; MIST
    currently only models a single user, so this is not yet user-selectable
    per request.
    """

    enabled: bool = True
    root: str = "mist-memory"
    default_user_id: str = "raj"
    git_auto_init: bool = True
    session_soft_cap_turns: int = 20
    session_soft_cap_tokens: int = 6000
    writer_queue_max_depth: int = 100

    @classmethod
    def from_env(cls) -> "VaultConfig":
        """Load vault configuration from environment variables."""
        return cls(
            enabled=os.getenv("MIST_VAULT_ENABLED", "true").lower() == "true",
            root=os.getenv("MIST_VAULT_ROOT", "mist-memory"),
            default_user_id=os.getenv("MIST_VAULT_DEFAULT_USER_ID", "raj"),
            git_auto_init=os.getenv("MIST_VAULT_GIT_AUTO_INIT", "true").lower() == "true",
            session_soft_cap_turns=int(os.getenv("MIST_VAULT_SESSION_SOFT_CAP_TURNS", "20")),
            session_soft_cap_tokens=int(os.getenv("MIST_VAULT_SESSION_SOFT_CAP_TOKENS", "6000")),
            writer_queue_max_depth=int(os.getenv("MIST_VAULT_WRITER_QUEUE_MAX_DEPTH", "100")),
        )


@dataclass(frozen=True, slots=True)
class SidecarIndexConfig:
    """Cluster 8 / ADR-010: SQLite-backed sidecar index for the vault.

    Holds two-tier chunks (file-level and heading-block-level) with paired
    FTS5 + vec0 virtual tables. The index is rebuilt on vault file changes
    via the filewatcher and is the retrieval substrate for the `historical`
    query intent.

    `embedding_dimension` MUST match `EmbeddingConfig.dimension` -- the vec0
    table is created with a fixed schema and a mismatch produces silent
    retrieval failure. Defaulted here to keep the layer self-contained;
    cross-validated at builder wiring time.

    `heading_context_weight` is the BM25 weight for the heading-context FTS
    column relative to content (1.0). 0.3 is the Crosley pattern default
    (frontmatter-as-heading-context, hybrid-retriever-obsidian post).
    """

    enabled: bool = True
    db_path: str = "data/vault_sidecar.db"
    embedding_dimension: int = 384
    heading_context_weight: float = 0.3
    chunk_max_chars: int = 6000
    rebuild_on_startup: bool = False

    @classmethod
    def from_env(cls) -> "SidecarIndexConfig":
        """Load sidecar-index configuration from environment variables."""
        return cls(
            enabled=os.getenv("MIST_SIDECAR_ENABLED", "true").lower() == "true",
            db_path=os.getenv("MIST_SIDECAR_DB_PATH", "data/vault_sidecar.db"),
            embedding_dimension=int(os.getenv("MIST_SIDECAR_EMBEDDING_DIMENSION", "384")),
            heading_context_weight=float(os.getenv("MIST_SIDECAR_HEADING_CONTEXT_WEIGHT", "0.3")),
            chunk_max_chars=int(os.getenv("MIST_SIDECAR_CHUNK_MAX_CHARS", "6000")),
            rebuild_on_startup=os.getenv("MIST_SIDECAR_REBUILD_ON_STARTUP", "false").lower()
            == "true",
        )


@dataclass(frozen=True, slots=True)
class FilewatcherConfig:
    """Cluster 8 / ADR-010: watchdog-based filewatcher for vault edits.

    Runs in a dedicated daemon thread inside the backend process. Bridges
    to async via `loop.call_soon_threadsafe`. On vault file changes, schedules
    a debounced sidecar reindex; on vault-note edits made outside MIST, marks
    the corresponding `mist-session` / `mist-user` note as `authored_by:
    user-edit` and publishes a read-path cache-invalidation event. R1.3
    retired the graph subgraph rebuild this used to also queue.

    `observer_type` selects the watchdog observer backend:
      - `auto`: PollingObserver on Windows/WSL2 bind mounts; Inotify on
        native Linux; FSEvents on macOS. Resolution lives in
        `backend/vault/filewatcher.py`.
      - `polling` / `inotify` / `fsevents`: explicit override for deployments
        where auto-detection is wrong.

    `debounce_ms` collapses bursts (e.g. Obsidian's atomic-replace-on-save
    delete+create within ~100ms). 500ms is the ADR-010 default.

    SLO-driven audit interval (Phase 5.5 Fix B):
    `staleness_slo_seconds` is the ADR-010 <5s staleness budget for sidecar
    lag behind vault content under normal load. `audit_interval_seconds` is
    derived from `staleness_slo_seconds` -- the audit job runs at half the SLO
    (`staleness_slo_seconds // 2`) so that dropped events are caught within the
    SLO budget. Operators can override `audit_interval_seconds` explicitly via
    `MIST_FILEWATCHER_AUDIT_INTERVAL_SECONDS`; that value wins over the SLO-
    derived default. This replaces the previous hardcoded 60 s audit default
    which was unrelated to the SLO and made `staleness_slo_seconds` dead config.
    """

    enabled: bool = True
    observer_type: str = "auto"
    debounce_ms: int = 500
    staleness_slo_seconds: int = 5
    audit_interval_seconds: int = 2  # Default: staleness_slo_seconds // 2 (5 // 2 = 2)

    @classmethod
    def from_env(cls) -> "FilewatcherConfig":
        """Load filewatcher configuration from environment variables.

        `audit_interval_seconds` is derived from `staleness_slo_seconds // 2`
        when `MIST_FILEWATCHER_AUDIT_INTERVAL_SECONDS` is not explicitly set.
        An explicit env-var value always wins over the SLO-derived default.
        """
        staleness_slo = int(os.getenv("MIST_FILEWATCHER_STALENESS_SLO_SECONDS", "5"))
        explicit_audit = os.getenv("MIST_FILEWATCHER_AUDIT_INTERVAL_SECONDS")
        audit_interval = int(explicit_audit) if explicit_audit is not None else staleness_slo // 2
        return cls(
            enabled=os.getenv("MIST_FILEWATCHER_ENABLED", "true").lower() == "true",
            observer_type=os.getenv("MIST_FILEWATCHER_OBSERVER_TYPE", "auto"),
            debounce_ms=int(os.getenv("MIST_FILEWATCHER_DEBOUNCE_MS", "500")),
            staleness_slo_seconds=staleness_slo,
            audit_interval_seconds=audit_interval,
        )


@dataclass
class SkillDerivationConfig:
    """Configuration for skill derivation from tool usage patterns."""

    window_size: int = 50
    skill_threshold: int = 3
    capability_threshold: int = 5
    lookback_days: int = 7
    similarity_threshold: float = 0.7
    enabled: bool = True

    @classmethod
    def from_env(cls) -> "SkillDerivationConfig":
        """Load configuration from environment variables."""
        return cls(
            window_size=int(os.getenv("SKILL_WINDOW_SIZE", "50")),
            skill_threshold=int(os.getenv("SKILL_MIN_SESSION_USES", "3")),
            capability_threshold=int(os.getenv("SKILL_CAPABILITY_THRESHOLD", "5")),
            lookback_days=int(os.getenv("SKILL_LOOKBACK_DAYS", "7")),
            similarity_threshold=float(os.getenv("SKILL_SIMILARITY_THRESHOLD", "0.7")),
            enabled=os.getenv("SKILL_DERIVATION_ENABLED", "true").lower() == "true",
        )


@dataclass
class KnowledgeConfig:
    """Complete knowledge system configuration."""

    neo4j: Neo4jConfig
    llm: LLMConfig
    embedding: EmbeddingConfig
    extraction: ExtractionConfig

    # Event store (Layer 1)
    event_store: EventStoreConfig = None  # type: ignore[assignment]

    # Vector store (Layer 2)
    vector_store: VectorStoreConfig = None  # type: ignore[assignment]

    # Ingestion pipeline
    ingestion: IngestionConfig = None  # type: ignore[assignment]

    # Query intent classification
    query_intent: QueryIntentConfig = None  # type: ignore[assignment]

    # Skill derivation from tool usage
    skill_derivation: SkillDerivationConfig = None  # type: ignore[assignment]

    # Cluster 6: budget-aware context assembly
    context_budget: ContextBudgetConfig = None  # type: ignore[assignment]

    # Cluster 1: Stage 1.5 subject-scope classifier
    scope_classifier: ScopeClassifierConfig = None  # type: ignore[assignment]

    # Cluster 8 / ADR-010: vault-native memory architecture (Phase 1)
    vault: VaultConfig = None  # type: ignore[assignment]
    sidecar_index: SidecarIndexConfig = None  # type: ignore[assignment]
    filewatcher: FilewatcherConfig = None  # type: ignore[assignment]

    # mist-read-path: the memory read path (backend/memory)
    memory: MemoryConfig = None  # type: ignore[assignment]

    # Feature flags
    enable_knowledge_integration: bool = True  # Master switch for knowledge system

    # System settings
    enable_versioning: bool = True  # Track ontology versions
    enable_provenance: bool = True  # Track extraction provenance

    # ADR-010 Cluster 8 Phase 8: rebuild determinism stamps. Stamped on every
    # EXTRACTED_FROM->ConversationContext edge (R1.3 moved this anchor from
    # DERIVED_FROM->VaultNote) so a future consumer can detect version drift
    # and migrate forward when ontology / extraction prompt / model changes.
    # `mist_admin vault-rebuild` no longer reads these -- R1.3 made it a
    # sidecar-only reindex with no graph-side comparison; no command consumes
    # the drift signal today.
    #
    # `ontology_version` and `extraction_version` describe CODE, so they are
    # NOT env-configurable: they are read from `backend.knowledge.version_stamps`,
    # which derives the ontology stamp from the active ontology object itself.
    # An env override let a deployment pin a stamp that disagreed with the code
    # actually running, which is exactly the drift this collapse removes --
    # `extraction_cache.cache_key` turns such a disagreement into a hard miss.
    #
    # `model_hash` names the LLM binary actually running extraction (recipe +
    # quantization + weights). That genuinely varies per deployment, so it stays
    # env-configurable via MIST_MODEL_HASH.
    ontology_version: str = ONTOLOGY_VERSION
    extraction_version: str = EXTRACTION_VERSION
    model_hash: str = "gemma-4-e4b-q5-k-m-carteakey-full-v1"

    # Auto-RAG configuration
    auto_inject_docs: bool = True  # Enable/disable auto-injection
    auto_inject_limit: int = 3  # Number of chunks to auto-inject
    auto_inject_threshold: float = (
        0.4  # Similarity threshold for auto-injection (lowered for permissive matching)
    )

    # The persona render (`MIST_PERSONA_STYLE`). The handler reads it for the
    # identity block and the server passes it to `PersonaRegister.load` for the
    # register line, so one value reaches both.
    persona_style: PersonaStyle = "production"

    # The per-turn date line (`MIST_DATE_LINE`): the `clock` part that tells the
    # model today's date in `memory.tz`. It rides in the delta, so turning it off
    # leaves the cached prefix as it is.
    date_line: bool = True

    # The filler backstop at the stream gate (`MIST_FILLER_BACKSTOP`): a model
    # pass drops a stock opener or a generic closing offer when the rest of the
    # turn carries the answer. Off, model passes stream as written.
    filler_backstop: bool = True

    def __post_init__(self):
        """Ensure sub-configs are never None."""
        if self.event_store is None:
            self.event_store = EventStoreConfig()
        if self.vector_store is None:
            self.vector_store = VectorStoreConfig()
        if self.ingestion is None:
            self.ingestion = IngestionConfig()
        if self.query_intent is None:
            self.query_intent = QueryIntentConfig()
        if self.skill_derivation is None:
            self.skill_derivation = SkillDerivationConfig()
        if self.context_budget is None:
            self.context_budget = ContextBudgetConfig()
        if self.scope_classifier is None:
            self.scope_classifier = ScopeClassifierConfig()
        if self.vault is None:
            self.vault = VaultConfig()
        if self.sidecar_index is None:
            self.sidecar_index = SidecarIndexConfig()
        if self.filewatcher is None:
            self.filewatcher = FilewatcherConfig()
        if self.memory is None:
            self.memory = MemoryConfig()

    @classmethod
    def from_env(cls) -> "KnowledgeConfig":
        """Load complete configuration from environment.

        Raises:
            ValueError: `MIST_PERSONA_STYLE` is set to a value outside
                `PERSONA_STYLES`, so a typo stops the backend at startup
                rather than falling back to a persona nobody chose.
        """
        persona_style = os.getenv("MIST_PERSONA_STYLE", "").strip() or "production"
        if persona_style not in PERSONA_STYLES:
            raise ValueError(
                f"MIST_PERSONA_STYLE must be one of {', '.join(PERSONA_STYLES)}, "
                f"not {persona_style!r}"
            )
        return cls(
            neo4j=Neo4jConfig.from_env(),
            llm=LLMConfig.from_env(),
            embedding=EmbeddingConfig.from_env(),
            extraction=ExtractionConfig.from_env(),
            event_store=EventStoreConfig.from_env(),
            vector_store=VectorStoreConfig.from_env(),
            ingestion=IngestionConfig.from_env(),
            query_intent=QueryIntentConfig.from_env(),
            skill_derivation=SkillDerivationConfig.from_env(),
            context_budget=ContextBudgetConfig.from_env(),
            scope_classifier=ScopeClassifierConfig.from_env(),
            vault=VaultConfig.from_env(),
            sidecar_index=SidecarIndexConfig.from_env(),
            filewatcher=FilewatcherConfig.from_env(),
            memory=MemoryConfig.from_env(),
            enable_knowledge_integration=os.getenv("ENABLE_KNOWLEDGE_INTEGRATION", "true").lower()
            == "true",
            enable_versioning=os.getenv("ENABLE_VERSIONING", "true").lower() == "true",
            enable_provenance=os.getenv("ENABLE_PROVENANCE", "true").lower() == "true",
            # ontology_version / extraction_version are deliberately absent:
            # they describe code, so the dataclass defaults (derived from
            # version_stamps) are the only authority. Only model_hash, which
            # names a deployed model file, is overridable.
            model_hash=os.getenv("MIST_MODEL_HASH", "gemma-4-e4b-q5-k-m-carteakey-full-v1"),
            auto_inject_docs=os.getenv("AUTO_INJECT_DOCS", "true").lower() == "true",
            auto_inject_limit=int(os.getenv("AUTO_INJECT_LIMIT", "3")),
            auto_inject_threshold=float(os.getenv("AUTO_INJECT_THRESHOLD", "0.4")),
            persona_style=persona_style,
            date_line=os.getenv("MIST_DATE_LINE", "true").lower() == "true",
            filler_backstop=os.getenv("MIST_FILLER_BACKSTOP", "true").lower() == "true",
        )


# Global config instance
_config: KnowledgeConfig | None = None


def get_config() -> KnowledgeConfig:
    """Get global knowledge system configuration."""
    global _config
    if _config is None:
        _config = KnowledgeConfig.from_env()
    return _config


def set_config(config: KnowledgeConfig):
    """Set global knowledge system configuration."""
    global _config
    _config = config
