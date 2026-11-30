"""Tests for `load_capabilities_config` over every capability environment variable."""

from __future__ import annotations

import dataclasses
import logging

import pytest

from backend.capabilities import config as config_module
from backend.capabilities.config import (
    AlarmSettings,
    CapabilitiesConfig,
    LightsSettings,
    MusicSettings,
    load_capabilities_config,
)
from backend.errors import CapabilityConfigError

FAKE_TOKEN = "fake-ha-token-for-tests"

FULL_ENV = {
    "MIST_CAPABILITIES_ENABLED": "true",
    "MIST_CAPABILITIES": "clock, lights ,music",
    "MIST_TIMEZONE": "Etc/UTC",
    "MIST_CAPABILITIES_DB_PATH": "/tmp/caps.db",
    "MIST_CAPABILITY_POLICY_FILE": "/tmp/policy.yaml",
    "MIST_CAPABILITY_TOOL_TIMEOUT_S": "4.5",
    "MIST_CAPABILITY_PROPOSAL_TTL_S": "30",
    "MIST_CAPABILITY_RESIDENT_TOKEN_BUDGET": "3000",
    "MIST_ALARM_RING_TIMEOUT_S": "300",
    "MIST_ALARM_SNOOZE_MINUTES": "5",
    "MIST_ALARM_MISSED_GRACE_S": "120",
    "MIST_RING_FALLBACK_AFTER_S": "45",
    "MIST_HA_MCP_URL": "http://ha.example.invalid:8123/api/mcp",
    "MIST_HA_TOKEN": FAKE_TOKEN,
    "MIST_LIGHTS_DEFAULT_TARGET": "living room",
    "MIST_SPOTIFY_CLIENT_ID": "fake-client-id",
    "MIST_SPOTIFY_REDIRECT_URI": "http://127.0.0.1:9999/callback",
    "MIST_SPOTIFY_TOKEN_PATH": "/tmp/spotify_token.json",
    "MIST_SPOTIFY_DEVICE": "Desk speaker",
}

# The variables the deleted router and decoder read, each with a value it once refused.
INERT_ENV = {
    "MIST_CAPABILITY_FAST_PATH": "maybe",
    "MIST_CAPABILITY_DECODE_TIMEOUT_S": "inf",
    "MIST_CAPABILITY_WAKE_WORDS": "mist , hey mist",
    "MIST_CAPABILITY_ROUTER_STICKY_TURNS": "-1",
    "MIST_CAPABILITY_ROUTER_EMBEDDING_THRESHOLD": "1.5",
    "MIST_CAPABILITY_TOOL_TOKEN_BUDGET": "0",
}

CONFIG_LOGGER = "backend.capabilities.config"


@pytest.fixture(autouse=True)
def _fresh_process(monkeypatch):
    """Each test starts as a new process would, with no inert variable warned about yet."""
    monkeypatch.setattr(config_module, "_warned_inert", set())


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == CONFIG_LOGGER and r.levelno == logging.WARNING
    ]


class TestDefaults:
    def test_empty_environment_gives_every_default(self):
        config = load_capabilities_config({})

        assert config == CapabilitiesConfig(
            enabled=False,
            capabilities=("clock", "alarms", "timers", "lights", "music"),
            timezone=None,
            db_path="data/capabilities.db",
            policy_file=None,
            tool_timeout_s=8.0,
            proposal_ttl_s=60.0,
            resident_token_budget=3359,
            alarms=AlarmSettings(
                ring_timeout_s=600.0,
                snooze_minutes=9,
                missed_grace_s=900.0,
                fallback_after_s=30.0,
            ),
            lights=LightsSettings(ha_mcp_url=None, ha_token_configured=False, default_target=None),
            music=MusicSettings(
                spotify_client_id=None,
                spotify_redirect_uri="http://127.0.0.1:8888/callback",
                spotify_token_path="data/secrets/spotify_token.json",
                spotify_device=None,
            ),
        )

    def test_blank_values_count_as_unset(self):
        env = {name: "  " for name in FULL_ENV}

        assert load_capabilities_config(env) == load_capabilities_config({})

    def test_config_is_frozen(self):
        config = load_capabilities_config({})

        with pytest.raises(dataclasses.FrozenInstanceError):
            config.enabled = True  # type: ignore[misc]


class TestEveryVariable:
    def test_full_environment_is_parsed(self):
        config = load_capabilities_config(FULL_ENV)

        assert config == CapabilitiesConfig(
            enabled=True,
            capabilities=("clock", "lights", "music"),
            timezone="Etc/UTC",
            db_path="/tmp/caps.db",
            policy_file="/tmp/policy.yaml",
            tool_timeout_s=4.5,
            proposal_ttl_s=30.0,
            resident_token_budget=3000,
            alarms=AlarmSettings(
                ring_timeout_s=300.0,
                snooze_minutes=5,
                missed_grace_s=120.0,
                fallback_after_s=45.0,
            ),
            lights=LightsSettings(
                ha_mcp_url="http://ha.example.invalid:8123/api/mcp",
                ha_token_configured=True,
                default_target="living room",
            ),
            music=MusicSettings(
                spotify_client_id="fake-client-id",
                spotify_redirect_uri="http://127.0.0.1:9999/callback",
                spotify_token_path="/tmp/spotify_token.json",
                spotify_device="Desk speaker",
            ),
        )

    def test_token_file_variable_also_counts_as_configured(self):
        config = load_capabilities_config({"MIST_HA_TOKEN_FILE": "/run/secrets/ha_token"})

        assert config.lights.ha_token_configured is True

    def test_config_never_holds_the_token_value(self):
        config = load_capabilities_config(FULL_ENV)

        assert FAKE_TOKEN not in repr(config)


class TestValidation:
    def test_unknown_capability_name_is_refused(self):
        with pytest.raises(CapabilityConfigError, match="weather"):
            load_capabilities_config({"MIST_CAPABILITIES": "clock,weather"})

    def test_duplicate_capability_names_collapse_in_order(self):
        config = load_capabilities_config({"MIST_CAPABILITIES": "music,clock,music"})

        assert config.capabilities == ("music", "clock")

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("true", True, id="true"),
            pytest.param("TRUE", True, id="upper"),
            pytest.param("1", True, id="one"),
            pytest.param("yes", True, id="yes"),
            pytest.param("on", True, id="on"),
            pytest.param("false", False, id="false"),
            pytest.param("0", False, id="zero"),
            pytest.param("no", False, id="no"),
            pytest.param("off", False, id="off"),
        ],
    )
    def test_enabled_reads_as_a_boolean(self, raw, expected):
        config = load_capabilities_config({"MIST_CAPABILITIES_ENABLED": raw})

        assert config.enabled is expected

    def test_invalid_boolean_is_refused(self):
        with pytest.raises(CapabilityConfigError, match="MIST_CAPABILITIES_ENABLED"):
            load_capabilities_config({"MIST_CAPABILITIES_ENABLED": "maybe"})

    @pytest.mark.parametrize(
        ("name", "raw"),
        [
            pytest.param("MIST_CAPABILITY_TOOL_TIMEOUT_S", "fast", id="timeout-not-a-number"),
            pytest.param("MIST_CAPABILITY_TOOL_TIMEOUT_S", "0", id="timeout-zero"),
            pytest.param("MIST_CAPABILITY_PROPOSAL_TTL_S", "-1", id="ttl-negative"),
            pytest.param("MIST_CAPABILITY_RESIDENT_TOKEN_BUDGET", "0", id="resident-zero"),
            pytest.param("MIST_CAPABILITY_RESIDENT_TOKEN_BUDGET", "-1", id="resident-negative"),
            pytest.param("MIST_CAPABILITY_RESIDENT_TOKEN_BUDGET", "2.5", id="resident-not-int"),
            pytest.param("MIST_ALARM_RING_TIMEOUT_S", "0", id="ring-zero"),
            pytest.param("MIST_ALARM_SNOOZE_MINUTES", "61", id="snooze-over-60"),
            pytest.param("MIST_ALARM_MISSED_GRACE_S", "-5", id="grace-negative"),
        ],
    )
    def test_invalid_number_is_refused_naming_the_variable(self, name, raw):
        with pytest.raises(CapabilityConfigError, match=name):
            load_capabilities_config({name: raw})


class TestInertVariables:
    """The router's and decoder's variables configure nothing; a set one is warned about."""

    @pytest.mark.parametrize("name", sorted(INERT_ENV))
    def test_a_set_variable_warns_once_naming_it(self, name, caplog):
        with caplog.at_level(logging.WARNING, logger=CONFIG_LOGGER):
            load_capabilities_config({name: INERT_ENV[name]})

        (message,) = _warnings(caplog)
        assert name in message
        assert "ignored" in message

    @pytest.mark.parametrize("name", sorted(INERT_ENV))
    def test_an_unset_or_blank_variable_logs_nothing(self, name, caplog):
        with caplog.at_level(logging.WARNING, logger=CONFIG_LOGGER):
            load_capabilities_config({})
            load_capabilities_config({name: "  "})

        assert _warnings(caplog) == []

    @pytest.mark.parametrize("name", sorted(INERT_ENV))
    def test_a_second_load_does_not_warn_again(self, name, caplog):
        with caplog.at_level(logging.WARNING, logger=CONFIG_LOGGER):
            load_capabilities_config({name: INERT_ENV[name]})
            assert len(_warnings(caplog)) == 1
            caplog.clear()

            load_capabilities_config({name: INERT_ENV[name]})

        assert _warnings(caplog) == []

    def test_a_value_once_refused_is_ignored(self):
        config = load_capabilities_config({**FULL_ENV, **INERT_ENV})

        assert config == load_capabilities_config(FULL_ENV)


class TestDurationBounds:
    """Durations that feed date arithmetic have an upper bound; the others stay unbounded."""

    def test_ring_timeout_at_its_bound_loads(self):
        config = load_capabilities_config({"MIST_ALARM_RING_TIMEOUT_S": "3600"})

        assert config.alarms.ring_timeout_s == 3600.0

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param("3601", id="bound-plus-one"),
            pytest.param("1e12", id="date-overflow"),
        ],
    )
    def test_ring_timeout_above_its_bound_is_refused(self, raw):
        with pytest.raises(CapabilityConfigError) as excinfo:
            load_capabilities_config({"MIST_ALARM_RING_TIMEOUT_S": raw})

        assert str(excinfo.value) == (
            f"MIST_ALARM_RING_TIMEOUT_S='{raw}' is out of range (<= 3600 s)"
        )

    def test_proposal_ttl_at_its_bound_loads(self):
        config = load_capabilities_config({"MIST_CAPABILITY_PROPOSAL_TTL_S": "600"})

        assert config.proposal_ttl_s == 600.0

    def test_proposal_ttl_above_its_bound_is_refused(self):
        with pytest.raises(CapabilityConfigError) as excinfo:
            load_capabilities_config({"MIST_CAPABILITY_PROPOSAL_TTL_S": "601"})

        assert str(excinfo.value) == (
            "MIST_CAPABILITY_PROPOSAL_TTL_S='601' is out of range (<= 600 s)"
        )

    def test_settings_without_date_arithmetic_stay_unbounded(self):
        config = load_capabilities_config(
            {
                "MIST_ALARM_MISSED_GRACE_S": "1e12",
                "MIST_CAPABILITY_TOOL_TIMEOUT_S": "1e12",
            }
        )

        assert config.alarms.missed_grace_s == 1e12
        assert config.tool_timeout_s == 1e12


class TestRingFallback:
    """`MIST_RING_FALLBACK_AFTER_S`: how long an endpoint waits before it rings on its own."""

    def test_defaults_to_30_seconds(self):
        assert load_capabilities_config({}).alarms.fallback_after_s == 30.0

    @pytest.mark.parametrize(("raw", "expected"), [("5", 5.0), ("42.5", 42.5), ("300", 300.0)])
    def test_reads_a_value_inside_5_to_300_seconds(self, raw, expected):
        config = load_capabilities_config(
            {"MIST_RING_FALLBACK_AFTER_S": raw, "MIST_ALARM_MISSED_GRACE_S": "900"}
        )

        assert config.alarms.fallback_after_s == expected

    @pytest.mark.parametrize("raw", ["4.9", "0", "300.5", "-1", "soon", "inf"])
    def test_a_value_outside_5_to_300_seconds_is_refused(self, raw):
        with pytest.raises(CapabilityConfigError, match="MIST_RING_FALLBACK_AFTER_S"):
            load_capabilities_config({"MIST_RING_FALLBACK_AFTER_S": raw})

    def test_a_delay_not_below_the_effective_grace_window_is_refused_naming_both(self):
        with pytest.raises(CapabilityConfigError) as excinfo:
            load_capabilities_config(
                {"MIST_ALARM_MISSED_GRACE_S": "0", "MIST_RING_FALLBACK_AFTER_S": "120"}
            )

        message = str(excinfo.value)
        assert "MIST_RING_FALLBACK_AFTER_S" in message
        assert "MIST_ALARM_MISSED_GRACE_S" in message

    @pytest.mark.parametrize(
        ("grace", "fallback", "loads"),
        [
            # A grace under 60 s is raised to 60 s, the window the scheduler applies.
            pytest.param("0", "59", True, id="under-the-floor"),
            pytest.param("0", "60", False, id="at-the-floor"),
            pytest.param("120", "119", True, id="under-the-window"),
            pytest.param("120", "120", False, id="at-the-window"),
        ],
    )
    def test_the_bound_is_the_effective_window(self, grace, fallback, loads):
        env = {"MIST_ALARM_MISSED_GRACE_S": grace, "MIST_RING_FALLBACK_AFTER_S": fallback}

        if loads:
            assert load_capabilities_config(env).alarms.fallback_after_s == float(fallback)
        else:
            with pytest.raises(CapabilityConfigError, match="MIST_ALARM_MISSED_GRACE_S"):
                load_capabilities_config(env)
