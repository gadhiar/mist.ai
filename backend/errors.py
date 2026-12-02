"""Custom exception hierarchy for MIST.AI backend.

All MIST-specific exceptions inherit from MistError, which itself inherits
from the built-in Exception. This allows callers to catch broad categories
(e.g., all Neo4j errors) or the entire MIST tree via MistError.

Hierarchy:

    MistError
    +-- Neo4jConnectionError
    +-- Neo4jQueryError
    +-- LLMConnectionError
    +-- LLMResponseError
    +-- ExtractionError
    +-- ExtractionValidationError
    +-- NormalizationError
    +-- CurationError
    +-- InternalDerivationError
    +-- EmbeddingError
    +-- VectorStoreError
    +-- IngestionError
    +-- MemoryIndexError
    +-- MemoryRerankError
    +-- MemoryCorrectionError
    +-- MemoryConfigError
    +-- ColdSummaryError
    +-- VaultWriteError
    +-- SidecarIndexError
    +-- FilewatcherError
    +-- SeedSourceError
    +-- SeedTargetNotSeedOnlyError
    +-- CapabilityError
        +-- CapabilityConfigError
        +-- CapabilityRegistrationError
        +-- CapabilityUnavailableError
        +-- CapabilityInvocationError
        +-- CapabilityStoreError
        +-- TimeParseError
        +-- SecretMissingError
        +-- McpError
        |   +-- McpTransportError
        |   +-- McpProtocolError
        +-- SpotifyError
            +-- SpotifyAuthError
            +-- SpotifyApiError

Usage:
    from backend.errors import Neo4jConnectionError

    try:
        driver.verify_connectivity()
    except Exception as exc:
        raise Neo4jConnectionError("Failed to reach Neo4j") from exc
"""


class MistError(Exception):
    """Base exception for all MIST.AI backend errors."""


# -- Neo4j / graph database ------------------------------------------------


class Neo4jConnectionError(MistError):
    """Raised when a connection to Neo4j cannot be established or is lost."""


class Neo4jQueryError(MistError):
    """Raised when a Cypher query fails or returns unexpected results."""


# -- LLM backend -------------------------------------------------------------


class LLMConnectionError(MistError):
    """Raised when the LLM service is unreachable or refuses a connection."""


class LLMResponseError(MistError):
    """Raised when the LLM service returns an invalid or unparsable response."""


# -- Knowledge pipeline ----------------------------------------------------


class ExtractionError(MistError):
    """Raised when entity or relation extraction from text fails."""


class ExtractionValidationError(MistError):
    """Raised when extracted data fails structural or semantic validation."""


class NormalizationError(MistError):
    """Raised when entity normalization or deduplication fails."""


class CurationError(MistError):
    """Curation pipeline stage failure (dedup, conflict resolution, graph write)."""


class InternalDerivationError(MistError):
    """Internal knowledge derivation failure (signal detection, LLM call, entity creation)."""


# -- Embeddings ------------------------------------------------------------


class EmbeddingError(MistError):
    """Raised when generating or storing a vector embedding fails."""


# -- Vector store --------------------------------------------------------------


class VectorStoreError(MistError):
    """Vector store operation failed."""


# -- Ingestion ----------------------------------------------------------------


class IngestionError(MistError):
    """Document ingestion pipeline failure."""


# -- Vault (ADR-010, Cluster 8) -----------------------------------------------


class VaultWriteError(MistError):
    """Raised when a vault write operation fails irrecoverably.

    Wraps the underlying cause (OSError, ValidationError, yaml.YAMLError).
    Caught at VaultWriter boundary; never propagates into the chat path
    per ADR-010 Invariant 6 (graph rebuildable from event store on
    vault write failure).
    """


class SidecarIndexError(MistError):
    """Raised when a vault sidecar index operation fails irrecoverably.

    Wraps the underlying cause (sqlite3.OperationalError,
    sqlite3.IntegrityError, struct.error). Caught at builder boundary
    or upstream retrieval router; never propagates into chat path.
    """


class FilewatcherError(MistError):
    """Raised when filewatcher setup or runtime fails irrecoverably.

    Wraps the underlying cause (ImportError on observer backend,
    OSError on observer.start). Caught at builder/lifecycle boundary;
    a missing filewatcher degrades to "no live reindex" (audit job +
    explicit reindex CLI cover the gap).
    """


# -- Seed source (R1.4) -------------------------------------------------------


class SeedSourceError(MistError):
    """The seed source is missing, malformed, or internally inconsistent."""


class SeedTargetNotSeedOnlyError(MistError):
    """The graph a seed would write already holds non-seed or extraction-written data.

    Raised by the seed applier before any write or wipe (MIS-177 D1): seeding
    over such a graph adopts its elements and the next wipe deletes them.
    """


# -- Memory read path (backend/memory) ----------------------------------------


class MemoryIndexError(MistError):
    """The derived memory index cannot be opened, read or written.

    Covers a missing or corrupt `memory_index.db`, a sqlite_vec load failure
    and an embedding-model mismatch. The fetcher turns it into an empty
    result marked `index_error` and the factory rebuilds the index, so it
    never reaches the turn.
    """


class MemoryRerankError(MistError):
    """A reranker failed to load or to score.

    The fetcher keeps the pool order and marks the result
    `reranker_unavailable`, so a reranker fault costs ranking quality, not
    the turn.
    """


class MemoryCorrectionError(MistError):
    """A memory correction (forget or correct) cannot be recorded or applied."""


class MemoryConfigError(MistError):
    """A memory read-path setting is invalid.

    Raised at config time, naming the variable or field, so a bad setting
    fails startup instead of degrading recall silently.
    """


class ColdSummaryError(MistError):
    """A rebuild needs episode summaries the summary cache does not hold.

    Lists the missing keys; the operator reruns with `--allow-summarize`
    rather than the rebuild calling a model unasked.
    """


# -- Capabilities (lights, music, alarms; ADR-025) ------------------------------


class CapabilityError(MistError):
    """Base for capability-layer failures.

    A capability raises a subclass for a failure that should become a `ToolOutcome`
    status (`error`, `unavailable` or `invalid_args`) reported to the user, rather than
    an unexpected exception.
    """


class CapabilityConfigError(CapabilityError):
    """A capability environment variable or the policy file is invalid."""


class CapabilityRegistrationError(CapabilityError):
    """A capability or tool cannot be registered: too many tools, too large, or a bad schema."""


class CapabilityUnavailableError(CapabilityError):
    """The capability's provider cannot be reached right now; the outcome is `unavailable`."""


class CapabilityInvocationError(CapabilityError):
    """A tool call failed after it reached its provider; the outcome is `error`."""


class CapabilityStoreError(CapabilityError):
    """The capabilities database cannot be opened, migrated or written."""


class TimeParseError(CapabilityError):
    """A spoken time or duration could not be parsed; the message names the input."""


class SecretMissingError(CapabilityError):
    """A secret is configured but cannot be read, for example an unreadable secret file."""


class McpError(CapabilityError):
    """Base for Model Context Protocol client failures."""


class McpTransportError(McpError):
    """The MCP transport failed: connect, session or call I/O."""


class McpProtocolError(McpError):
    """The MCP server answered with something the client cannot use."""


class SpotifyError(CapabilityError):
    """Base for Spotify Web API failures."""


class SpotifyAuthError(SpotifyError):
    """No usable Spotify token: missing, revoked, or refused on refresh."""


class SpotifyApiError(SpotifyError):
    """A Spotify Web API call answered with an error status.

    `reason` is a short machine word (`premium_required`, `no_active_device`,
    `rate_limited`) that the music capability turns into an outcome reason.
    """

    def __init__(self, status: int, reason: str) -> None:
        super().__init__(f"Spotify API error {status}: {reason}")
        self.status = status
        self.reason = reason


class MusicPlayerError(CapabilityError):
    """A music provider could not do what was asked of a speaker.

    `reason` is one of `REASONS`; the music capability gives each its own result, so a provider
    behind `MusicPlayers` changes nothing the model reads. A provider raises `rejected` for any
    failure it cannot name more exactly. `retry_after_s` goes with `rate_limited`, when known.
    """

    REASONS = frozenset(
        {
            "no_active_player",
            "unknown_speaker",
            "unreachable",
            "not_authorized",
            "premium_required",
            "rate_limited",
            "rejected",
        }
    )

    def __init__(self, reason: str, *, retry_after_s: float | None = None) -> None:
        if reason not in self.REASONS:
            raise ValueError(f"a music player error has no reason {reason!r}")
        super().__init__(reason)
        self.reason = reason
        self.retry_after_s = retry_after_s
