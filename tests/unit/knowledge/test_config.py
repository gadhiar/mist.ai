"""Tests for backend.knowledge.config."""

import dataclasses
import os
from contextlib import contextmanager
from datetime import UTC

import pytest

from backend.knowledge.config import (
    LLM_ROLES,
    PERSONA_STYLES,
    ContextBudgetConfig,
    FilewatcherConfig,
    KnowledgeConfig,
    LLMConfig,
    LLMEndpoint,
    SidecarIndexConfig,
    VaultConfig,
)
from backend.memory.config import MEMORY_ENV_VARS, MemoryConfig
from tests.mocks.config import build_test_config


@contextmanager
def _env(**values):
    original = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in original.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class TestLLMConfigTemperatureSplit:
    """Cluster 3: LLMConfig has separate extraction and conversation temperatures."""

    def test_default_conversation_temperature_is_07(self):
        config = LLMConfig()
        assert config.conversation_temperature == 0.7

    def test_default_extraction_temperature_is_00(self):
        config = LLMConfig()
        assert config.temperature == 0.0

    def test_from_env_reads_llm_conversation_temperature(self):
        with _env(LLM_CONVERSATION_TEMPERATURE="0.5", LLM_TEMPERATURE=None):
            config = LLMConfig.from_env()
        assert config.conversation_temperature == 0.5
        assert config.temperature == 0.0  # extraction default unchanged

    def test_from_env_conversation_defaults_when_unset(self):
        with _env(LLM_CONVERSATION_TEMPERATURE=None, LLM_TEMPERATURE=None):
            config = LLMConfig.from_env()
        assert config.conversation_temperature == 0.7
        assert config.temperature == 0.0

    def test_fields_are_independent(self):
        with _env(LLM_TEMPERATURE="0.2", LLM_CONVERSATION_TEMPERATURE="0.9"):
            config = LLMConfig.from_env()
        assert config.temperature == 0.2
        assert config.conversation_temperature == 0.9


class TestLLMConfigToolThinkingBudget:
    """MIS-171 T4 decision 6: LLMConfig.tool_thinking_budget_tokens."""

    def test_default_is_1024(self):
        config = LLMConfig()
        assert config.tool_thinking_budget_tokens == 1024

    def test_from_env_default_when_unset(self):
        with _env(MIST_TOOL_THINKING_BUDGET=None):
            config = LLMConfig.from_env()
        assert config.tool_thinking_budget_tokens == 1024

    def test_from_env_reads_explicit_int(self):
        with _env(MIST_TOOL_THINKING_BUDGET="2048"):
            config = LLMConfig.from_env()
        assert config.tool_thinking_budget_tokens == 2048

    def test_from_env_off_disables(self):
        with _env(MIST_TOOL_THINKING_BUDGET="off"):
            config = LLMConfig.from_env()
        assert config.tool_thinking_budget_tokens is None

    def test_from_env_off_is_case_insensitive(self):
        with _env(MIST_TOOL_THINKING_BUDGET="OFF"):
            config = LLMConfig.from_env()
        assert config.tool_thinking_budget_tokens is None


class TestLLMConfigOutputLimit:
    """A typed turn's limit holds the voice reply's room plus the thinking budget."""

    def test_voice_turn_gets_the_conversation_limit(self):
        config = LLMConfig(conversation_max_tokens=1024, typed_max_tokens=3000)
        assert config.output_limit("voice") == 1024

    def test_typed_limit_defaults_to_none(self):
        assert LLMConfig().typed_max_tokens is None

    def test_typed_turn_gets_the_set_limit(self):
        config = LLMConfig(conversation_max_tokens=1024, typed_max_tokens=3000)
        assert config.output_limit("text") == 3000

    def test_unset_typed_limit_adds_the_thinking_budget(self):
        config = LLMConfig(conversation_max_tokens=1024, tool_thinking_budget_tokens=512)
        assert config.output_limit("text") == 1536

    def test_unset_typed_limit_with_thinking_off_is_the_conversation_limit(self):
        config = LLMConfig(conversation_max_tokens=1024, tool_thinking_budget_tokens=None)
        assert config.output_limit("text") == 1024

    def test_derived_limit_follows_a_change_after_the_build(self):
        config = LLMConfig(conversation_max_tokens=1024, tool_thinking_budget_tokens=1024)
        config.conversation_max_tokens = 2048
        assert config.output_limit("text") == 3072
        assert config.output_limit("voice") == 2048

    def test_from_env_reads_the_typed_limit(self):
        with _env(LLM_TYPED_MAX_TOKENS="3000"):
            config = KnowledgeConfig.from_env()
        assert config.llm.typed_max_tokens == 3000
        assert config.llm.output_limit("text") == 3000

    @pytest.mark.parametrize("raw", [None, "", "  "])
    def test_from_env_unset_or_blank_leaves_it_derived(self, raw):
        with _env(LLM_TYPED_MAX_TOKENS=raw):
            config = KnowledgeConfig.from_env()
        assert config.llm.typed_max_tokens is None

    @pytest.mark.parametrize("raw", ["0", "-5", "lots"])
    def test_from_env_refuses_a_limit_below_one(self, raw):
        with _env(LLM_TYPED_MAX_TOKENS=raw), pytest.raises(ValueError, match="LLM_TYPED_MAX"):
            KnowledgeConfig.from_env()


class TestLLMConfigRoles:
    """T39: a role reads its own endpoint, and an unset role is the base endpoint."""

    _ROLE_VARS = {"MIST_LLM_CONVERSATION_URL": None, "MIST_LLM_CONVERSATION_MODEL": None}

    def test_roles_vocabulary(self):
        assert LLM_ROLES == ("conversation",)

    def test_endpoint_is_frozen_and_slotted(self):
        endpoint = LLMEndpoint(base_url="http://a:1", model="m")
        with pytest.raises(dataclasses.FrozenInstanceError):
            endpoint.model = "other"  # type: ignore[misc]
        assert not hasattr(endpoint, "__dict__")

    def test_default_has_no_roles_and_every_endpoint_is_the_base(self):
        config = LLMConfig(base_url="http://base:8080", model="base-model")
        base = LLMEndpoint(base_url="http://base:8080", model="base-model")
        assert config.roles == {}
        assert config.endpoint(None) == base
        assert config.endpoint("conversation") == base

    def test_role_endpoint_wins_when_set(self):
        conversation = LLMEndpoint(base_url="http://conv:8081", model="small")
        config = LLMConfig(
            base_url="http://base:8080", model="base-model", roles={"conversation": conversation}
        )
        assert config.endpoint("conversation") == conversation
        assert config.endpoint(None) == LLMEndpoint(base_url="http://base:8080", model="base-model")

    def test_unknown_role_raises(self):
        with pytest.raises(ValueError, match="recall"):
            LLMConfig().endpoint("recall")  # type: ignore[arg-type]

    def test_from_env_without_role_variables_has_no_roles(self):
        with _env(**self._ROLE_VARS):
            config = LLMConfig.from_env()
        assert config.roles == {}

    def test_from_env_url_alone_takes_the_base_model(self):
        with _env(
            MIST_LLM_CONVERSATION_URL="http://conv:8081",
            MIST_LLM_CONVERSATION_MODEL=None,
            MODEL="base-model",
        ):
            config = LLMConfig.from_env()
        assert config.roles == {
            "conversation": LLMEndpoint(base_url="http://conv:8081", model="base-model")
        }

    def test_from_env_url_and_model(self):
        with _env(
            MIST_LLM_CONVERSATION_URL="https://conv:8081",
            MIST_LLM_CONVERSATION_MODEL="small",
            MODEL="base-model",
        ):
            config = LLMConfig.from_env()
        assert config.roles["conversation"] == LLMEndpoint(
            base_url="https://conv:8081", model="small"
        )

    def test_from_env_empty_url_is_unset(self):
        with _env(MIST_LLM_CONVERSATION_URL="  ", MIST_LLM_CONVERSATION_MODEL=None):
            config = LLMConfig.from_env()
        assert config.roles == {}

    def test_model_without_url_raises_naming_the_model_variable(self):
        with (
            _env(MIST_LLM_CONVERSATION_URL=None, MIST_LLM_CONVERSATION_MODEL="small"),
            pytest.raises(ValueError, match="MIST_LLM_CONVERSATION_MODEL"),
        ):
            LLMConfig.from_env()

    @pytest.mark.parametrize("url", ["ftp://conv:8081", "conv:8081", "http://"])
    def test_url_without_http_scheme_and_host_raises_naming_the_url_variable(self, url):
        with (
            _env(MIST_LLM_CONVERSATION_URL=url, MIST_LLM_CONVERSATION_MODEL=None),
            pytest.raises(ValueError, match="MIST_LLM_CONVERSATION_URL"),
        ):
            LLMConfig.from_env()

    def test_role_variables_are_read_by_from_env_not_at_class_level(self):
        """KNOWN_ISSUES.md records class-level `os.getenv` defaults as a trap:
        they are baked in at import. Setting the variables after import must
        reach `from_env` and must not reach the bare constructor.
        """
        with _env(MIST_LLM_CONVERSATION_URL="http://conv:8081", MIST_LLM_CONVERSATION_MODEL=None):
            assert LLMConfig().roles == {}
            assert "conversation" in LLMConfig.from_env().roles

    def test_instances_do_not_share_a_roles_dict(self):
        first, second = LLMConfig(), LLMConfig()
        first.roles["conversation"] = LLMEndpoint(base_url="http://a:1", model="m")
        assert second.roles == {}


class TestContextBudgetConfigWindowSentinel:
    """MIS-171 T4 decision A: context_window "auto" resolution sentinel."""

    def test_default_raw_construction_is_int_8192(self):
        """Direct construction (tests, eval harness) keeps the concrete int default."""
        config = ContextBudgetConfig()
        assert config.context_window == 8192

    def test_from_env_default_is_auto_sentinel(self):
        with _env(MIST_CTX_BUDGET_WINDOW=None):
            config = ContextBudgetConfig.from_env()
        assert config.context_window == "auto"

    def test_from_env_literal_auto_is_auto_sentinel(self):
        with _env(MIST_CTX_BUDGET_WINDOW="auto"):
            config = ContextBudgetConfig.from_env()
        assert config.context_window == "auto"

    def test_from_env_auto_is_case_insensitive(self):
        with _env(MIST_CTX_BUDGET_WINDOW="AUTO"):
            config = ContextBudgetConfig.from_env()
        assert config.context_window == "auto"

    def test_from_env_explicit_int_wins(self):
        with _env(MIST_CTX_BUDGET_WINDOW="8192"):
            config = ContextBudgetConfig.from_env()
        assert config.context_window == 8192


_VAULT_ENV_KEYS = (
    "MIST_VAULT_ENABLED",
    "MIST_VAULT_ROOT",
    "MIST_VAULT_DEFAULT_USER_ID",
    "MIST_VAULT_GIT_AUTO_INIT",
    "MIST_VAULT_SESSION_SOFT_CAP_TURNS",
    "MIST_VAULT_SESSION_SOFT_CAP_TOKENS",
    "MIST_VAULT_WRITER_QUEUE_MAX_DEPTH",
)

_SIDECAR_ENV_KEYS = (
    "MIST_SIDECAR_ENABLED",
    "MIST_SIDECAR_DB_PATH",
    "MIST_SIDECAR_EMBEDDING_DIMENSION",
    "MIST_SIDECAR_HEADING_CONTEXT_WEIGHT",
    "MIST_SIDECAR_CHUNK_MAX_CHARS",
    "MIST_SIDECAR_REBUILD_ON_STARTUP",
)

_FILEWATCHER_ENV_KEYS = (
    "MIST_FILEWATCHER_ENABLED",
    "MIST_FILEWATCHER_OBSERVER_TYPE",
    "MIST_FILEWATCHER_DEBOUNCE_MS",
    "MIST_FILEWATCHER_STALENESS_SLO_SECONDS",
    "MIST_FILEWATCHER_AUDIT_INTERVAL_SECONDS",
)


def _clear(*keys):
    return {k: None for k in keys}


class TestVaultConfigDefaults:
    """Cluster 8 / ADR-010: VaultConfig defaults match the ADR implementation defaults."""

    def test_defaults_match_adr_010(self):
        # Arrange / Act
        config = VaultConfig()

        # Assert
        assert config.enabled is True
        assert config.root == "mist-memory"
        assert config.default_user_id == "raj"
        assert config.git_auto_init is True
        assert config.session_soft_cap_turns == 20
        assert config.session_soft_cap_tokens == 6000
        assert config.writer_queue_max_depth == 100

    def test_is_frozen(self):
        config = VaultConfig()
        try:
            config.root = "other"  # type: ignore[misc]
        except (AttributeError, Exception) as exc:
            assert "frozen" in str(exc).lower() or "cannot assign" in str(exc).lower()
        else:
            raise AssertionError("VaultConfig should be frozen but allowed mutation")


class TestVaultConfigFromEnv:
    """VaultConfig.from_env reads MIST_VAULT_* environment variables."""

    def test_from_env_uses_defaults_when_unset(self):
        with _env(**_clear(*_VAULT_ENV_KEYS)):
            config = VaultConfig.from_env()
        assert config == VaultConfig()

    def test_from_env_reads_root_override(self):
        with _env(**{**_clear(*_VAULT_ENV_KEYS), "MIST_VAULT_ROOT": "/custom/vault"}):
            config = VaultConfig.from_env()
        assert config.root == "/custom/vault"

    def test_from_env_reads_disabled_flag(self):
        with _env(**{**_clear(*_VAULT_ENV_KEYS), "MIST_VAULT_ENABLED": "false"}):
            config = VaultConfig.from_env()
        assert config.enabled is False

    def test_from_env_reads_session_soft_caps_as_int(self):
        with _env(
            **{
                **_clear(*_VAULT_ENV_KEYS),
                "MIST_VAULT_SESSION_SOFT_CAP_TURNS": "30",
                "MIST_VAULT_SESSION_SOFT_CAP_TOKENS": "9000",
            }
        ):
            config = VaultConfig.from_env()
        assert config.session_soft_cap_turns == 30
        assert config.session_soft_cap_tokens == 9000

    def test_from_env_reads_default_user_id(self):
        with _env(**{**_clear(*_VAULT_ENV_KEYS), "MIST_VAULT_DEFAULT_USER_ID": "alice"}):
            config = VaultConfig.from_env()
        assert config.default_user_id == "alice"

    def test_from_env_reads_writer_queue_max_depth(self):
        with _env(
            **{
                **_clear(*_VAULT_ENV_KEYS),
                "MIST_VAULT_WRITER_QUEUE_MAX_DEPTH": "250",
            }
        ):
            config = VaultConfig.from_env()
        assert config.writer_queue_max_depth == 250


class TestSidecarIndexConfigDefaults:
    """SidecarIndexConfig defaults match the ADR-010 sidecar schema section."""

    def test_defaults_match_adr_010(self):
        config = SidecarIndexConfig()

        assert config.enabled is True
        assert config.db_path == "data/vault_sidecar.db"
        assert config.embedding_dimension == 384
        assert config.heading_context_weight == 0.3
        assert config.chunk_max_chars == 6000
        assert config.rebuild_on_startup is False

    def test_embedding_dimension_matches_minilm_default(self):
        # The SidecarIndexConfig.embedding_dimension MUST match
        # EmbeddingConfig.dimension (384 for all-MiniLM-L6-v2). vec0 schema is
        # fixed at table-create time; mismatch produces silent retrieval failure.
        from backend.knowledge.config import EmbeddingConfig

        assert SidecarIndexConfig().embedding_dimension == EmbeddingConfig().dimension


class TestSidecarIndexConfigFromEnv:
    """SidecarIndexConfig.from_env reads MIST_SIDECAR_* environment variables."""

    def test_from_env_uses_defaults_when_unset(self):
        with _env(**_clear(*_SIDECAR_ENV_KEYS)):
            config = SidecarIndexConfig.from_env()
        assert config == SidecarIndexConfig()

    def test_from_env_reads_db_path(self):
        with _env(**{**_clear(*_SIDECAR_ENV_KEYS), "MIST_SIDECAR_DB_PATH": "/data/sidecar.db"}):
            config = SidecarIndexConfig.from_env()
        assert config.db_path == "/data/sidecar.db"

    def test_from_env_reads_embedding_dimension_as_int(self):
        with _env(**{**_clear(*_SIDECAR_ENV_KEYS), "MIST_SIDECAR_EMBEDDING_DIMENSION": "768"}):
            config = SidecarIndexConfig.from_env()
        assert config.embedding_dimension == 768

    def test_from_env_reads_heading_context_weight_as_float(self):
        with _env(
            **{
                **_clear(*_SIDECAR_ENV_KEYS),
                "MIST_SIDECAR_HEADING_CONTEXT_WEIGHT": "0.5",
            }
        ):
            config = SidecarIndexConfig.from_env()
        assert config.heading_context_weight == 0.5

    def test_from_env_reads_rebuild_on_startup(self):
        with _env(
            **{
                **_clear(*_SIDECAR_ENV_KEYS),
                "MIST_SIDECAR_REBUILD_ON_STARTUP": "true",
            }
        ):
            config = SidecarIndexConfig.from_env()
        assert config.rebuild_on_startup is True


class TestFilewatcherConfigDefaults:
    """FilewatcherConfig defaults match the ADR-010 filewatcher strategy section.

    Phase 5.5 Fix B: audit_interval_seconds is now derived from
    staleness_slo_seconds // 2 (2 s at the default 5 s SLO) so that
    dropped events are caught within the SLO budget. The previous hardcoded
    60 s default made staleness_slo_seconds dead config.
    """

    def test_defaults_match_adr_010(self):
        config = FilewatcherConfig()

        assert config.enabled is True
        assert config.observer_type == "auto"
        assert config.debounce_ms == 500
        assert config.staleness_slo_seconds == 5
        # audit_interval_seconds == staleness_slo_seconds // 2 at default SLO
        assert config.audit_interval_seconds == config.staleness_slo_seconds // 2


class TestFilewatcherConfigFromEnv:
    """FilewatcherConfig.from_env reads MIST_FILEWATCHER_* environment variables."""

    def test_from_env_uses_defaults_when_unset(self):
        with _env(**_clear(*_FILEWATCHER_ENV_KEYS)):
            config = FilewatcherConfig.from_env()
        assert config == FilewatcherConfig()

    def test_from_env_reads_observer_type(self):
        with _env(
            **{
                **_clear(*_FILEWATCHER_ENV_KEYS),
                "MIST_FILEWATCHER_OBSERVER_TYPE": "polling",
            }
        ):
            config = FilewatcherConfig.from_env()
        assert config.observer_type == "polling"

    def test_from_env_reads_debounce_ms_as_int(self):
        with _env(**{**_clear(*_FILEWATCHER_ENV_KEYS), "MIST_FILEWATCHER_DEBOUNCE_MS": "1000"}):
            config = FilewatcherConfig.from_env()
        assert config.debounce_ms == 1000

    def test_from_env_reads_staleness_slo(self):
        with _env(
            **{
                **_clear(*_FILEWATCHER_ENV_KEYS),
                "MIST_FILEWATCHER_STALENESS_SLO_SECONDS": "10",
            }
        ):
            config = FilewatcherConfig.from_env()
        assert config.staleness_slo_seconds == 10

    def test_from_env_reads_audit_interval(self):
        with _env(
            **{
                **_clear(*_FILEWATCHER_ENV_KEYS),
                "MIST_FILEWATCHER_AUDIT_INTERVAL_SECONDS": "120",
            }
        ):
            config = FilewatcherConfig.from_env()
        assert config.audit_interval_seconds == 120

    def test_from_env_reads_disabled_flag(self):
        with _env(**{**_clear(*_FILEWATCHER_ENV_KEYS), "MIST_FILEWATCHER_ENABLED": "false"}):
            config = FilewatcherConfig.from_env()
        assert config.enabled is False


class TestKnowledgeConfigVaultWiring:
    """KnowledgeConfig __post_init__ and from_env wire vault subsystems."""

    def test_post_init_defaults_vault_subconfigs(self):
        # Arrange: pass only required sub-configs, leave Cluster 8 trio as None.
        from backend.knowledge.config import (
            EmbeddingConfig,
            ExtractionConfig,
            Neo4jConfig,
        )

        # Act
        config = KnowledgeConfig(
            neo4j=Neo4jConfig(),
            llm=LLMConfig(),
            embedding=EmbeddingConfig(),
            extraction=ExtractionConfig(),
        )

        # Assert
        assert isinstance(config.vault, VaultConfig)
        assert isinstance(config.sidecar_index, SidecarIndexConfig)
        assert isinstance(config.filewatcher, FilewatcherConfig)

    def test_from_env_loads_all_three_vault_configs(self):
        cleared = {
            **_clear(*_VAULT_ENV_KEYS),
            **_clear(*_SIDECAR_ENV_KEYS),
            **_clear(*_FILEWATCHER_ENV_KEYS),
        }
        with _env(**cleared):
            config = KnowledgeConfig.from_env()

        assert config.vault == VaultConfig()
        assert config.sidecar_index == SidecarIndexConfig()
        assert config.filewatcher == FilewatcherConfig()

    def test_post_init_preserves_explicit_vault_config(self):
        # Arrange
        from backend.knowledge.config import (
            EmbeddingConfig,
            ExtractionConfig,
            Neo4jConfig,
        )

        custom = VaultConfig(root="/tmp/custom-vault", enabled=False)

        # Act
        config = KnowledgeConfig(
            neo4j=Neo4jConfig(),
            llm=LLMConfig(),
            embedding=EmbeddingConfig(),
            extraction=ExtractionConfig(),
            vault=custom,
        )

        # Assert
        assert config.vault is custom
        assert config.vault.root == "/tmp/custom-vault"
        assert config.vault.enabled is False


class TestKnowledgeConfigMemoryWiring:
    """KnowledgeConfig nests MemoryConfig as `memory` (mist-read-path T2)."""

    def test_post_init_defaults_memory(self):
        from backend.knowledge.config import (
            EmbeddingConfig,
            ExtractionConfig,
            Neo4jConfig,
        )

        config = KnowledgeConfig(
            neo4j=Neo4jConfig(),
            llm=LLMConfig(),
            embedding=EmbeddingConfig(),
            extraction=ExtractionConfig(),
        )

        assert config.memory == MemoryConfig()

    def test_from_env_builds_memory_without_a_tz_database(self):
        """An unset MIST_TIMEZONE gives `datetime.timezone.utc`, which needs no zone database."""
        with _env(**_clear(*MEMORY_ENV_VARS)):
            config = KnowledgeConfig.from_env()

        assert config.memory == MemoryConfig()
        assert config.memory.tz is UTC

    def test_from_env_reads_memory_variables(self):
        with _env(**{**_clear(*MEMORY_ENV_VARS), "MIST_MEMORY_BLOCK_TOKENS": "320"}):
            config = KnowledgeConfig.from_env()

        assert config.memory.block_tokens == 320


class TestRebuildDeterminismStamps:
    """ADR-010 Phase 8 config fields used to stamp entity-provenance edges so a
    consumer can detect ontology / extraction prompt / model drift.

    `ontology_version` and `extraction_version` are code-owned and read from
    `backend.knowledge.version_stamps`; only `model_hash`, which names a
    deployed model file, is env-configurable. The single-authority contract
    itself is pinned in tests/unit/knowledge/test_version_stamps.py.
    """

    def test_default_extraction_version_is_the_single_authority(self):
        from backend.knowledge.config import (
            EmbeddingConfig,
            ExtractionConfig,
            Neo4jConfig,
        )
        from backend.knowledge.version_stamps import EXTRACTION_VERSION

        config = KnowledgeConfig(
            neo4j=Neo4jConfig(),
            llm=LLMConfig(),
            embedding=EmbeddingConfig(),
            extraction=ExtractionConfig(),
        )

        assert config.extraction_version == EXTRACTION_VERSION

    def test_default_model_hash_matches_active_llm(self):
        from backend.knowledge.config import (
            EmbeddingConfig,
            ExtractionConfig,
            Neo4jConfig,
        )

        config = KnowledgeConfig(
            neo4j=Neo4jConfig(),
            llm=LLMConfig(),
            embedding=EmbeddingConfig(),
            extraction=ExtractionConfig(),
        )

        # Default identifies the active Gemma 4 E4B Q5 K M build.
        assert config.model_hash == "gemma-4-e4b-q5-k-m-carteakey-full-v1"

    def test_from_env_ignores_extraction_version_override(self):
        """The override is deleted: it is what let a deployment pin a stamp the
        running code disagreed with, and extraction_cache turns that
        disagreement into a hard miss rather than a mislabel.
        """
        from backend.knowledge.version_stamps import EXTRACTION_VERSION

        with _env(EXTRACTION_VERSION="2027-01-01-r3"):
            config = KnowledgeConfig.from_env()

        assert config.extraction_version == EXTRACTION_VERSION

    def test_from_env_reads_model_hash_override(self):
        with _env(MIST_MODEL_HASH="custom-llama-7b-v2"):
            config = KnowledgeConfig.from_env()

        assert config.model_hash == "custom-llama-7b-v2"

    def test_from_env_falls_back_to_default_when_unset(self):
        from backend.knowledge.version_stamps import EXTRACTION_VERSION

        with _env(EXTRACTION_VERSION=None, MIST_MODEL_HASH=None):
            config = KnowledgeConfig.from_env()

        assert config.extraction_version == EXTRACTION_VERSION
        assert config.model_hash == "gemma-4-e4b-q5-k-m-carteakey-full-v1"


class TestKnowledgeConfigPersonaStyle:
    """`MIST_PERSONA_STYLE` picks the persona render; production stays the default.

    The eval runners and the tests build from the defaults, so a default other than
    `production` would measure a persona the daily instance does not run.
    """

    def test_the_two_styles(self):
        assert PERSONA_STYLES == ("production", "voice_guide")

    def test_a_test_config_has_the_production_style(self):
        assert build_test_config().persona_style == "production"

    def test_from_env_unset_is_production(self):
        with _env(MIST_PERSONA_STYLE=None):
            assert KnowledgeConfig.from_env().persona_style == "production"

    def test_from_env_blank_is_production(self):
        with _env(MIST_PERSONA_STYLE="  "):
            assert KnowledgeConfig.from_env().persona_style == "production"

    def test_from_env_reads_voice_guide(self):
        with _env(MIST_PERSONA_STYLE="voice_guide"):
            assert KnowledgeConfig.from_env().persona_style == "voice_guide"

    def test_from_env_strips_the_value(self):
        with _env(MIST_PERSONA_STYLE=" voice_guide\n"):
            assert KnowledgeConfig.from_env().persona_style == "voice_guide"

    def test_from_env_reads_production(self):
        with _env(MIST_PERSONA_STYLE="production"):
            assert KnowledgeConfig.from_env().persona_style == "production"

    @pytest.mark.parametrize("value", ["voice-guide", "Voice_Guide", "guide"])
    def test_from_env_refuses_an_unknown_value_naming_the_variable(self, value):
        with (
            _env(MIST_PERSONA_STYLE=value),
            pytest.raises(ValueError, match="MIST_PERSONA_STYLE") as raised,
        ):
            KnowledgeConfig.from_env()
        message = str(raised.value)
        assert "production" in message
        assert "voice_guide" in message
        assert repr(value) in message


class TestKnowledgeConfigDateLine:
    """`MIST_DATE_LINE` turns the per-turn date line off; it is on by default."""

    def test_default_is_on(self):
        assert build_test_config().date_line is True

    def test_from_env_unset_is_on(self):
        with _env(MIST_DATE_LINE=None):
            assert KnowledgeConfig.from_env().date_line is True

    @pytest.mark.parametrize("value", ["false", "False", "FALSE"])
    def test_from_env_false_turns_it_off(self, value):
        with _env(MIST_DATE_LINE=value):
            assert KnowledgeConfig.from_env().date_line is False

    def test_from_env_true_keeps_it_on(self):
        with _env(MIST_DATE_LINE="true"):
            assert KnowledgeConfig.from_env().date_line is True


class TestEmbeddingConfigDeviceDefault:
    """The embedding model stays off the GPU unless `EMBEDDING_DEVICE` asks for it.

    A game holding the GPU must not have to share it with MiniLM, so the
    default is `cpu` both on the dataclass and when the variable is unset.
    """

    def test_dataclass_default_is_cpu(self):
        from backend.knowledge.config import EmbeddingConfig

        assert EmbeddingConfig().device == "cpu"
        assert EmbeddingConfig().resolved_device() == "cpu"

    def test_from_env_default_is_cpu(self):
        from backend.knowledge.config import EmbeddingConfig

        with _env(EMBEDDING_DEVICE=None):
            config = EmbeddingConfig.from_env()

        assert config.device == "cpu"
        assert config.resolved_device() == "cpu"
