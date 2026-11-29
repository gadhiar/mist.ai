"""Capability settings, parsed once from the environment into frozen dataclasses.

Parsing takes the environment as a mapping, never `os.environ` directly, so the caller decides
what is read and tests pass a plain dict. A blank value counts as unset, because compose
interpolation of an unset variable yields an empty string. Secret values are not read here:
`EnvSecretSource` reads them, and this module records only whether one is configured.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from backend.errors import CapabilityConfigError

KNOWN_CAPABILITIES = ("clock", "alarms", "timers", "lights", "music")

_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off"})

# Upper bounds for the durations that feed date arithmetic. The scheduler adds the ring timeout
# to an alarm's `fired_at`, and `ProposalStore` builds a `timedelta` from the TTL and adds it to
# the current time; an unbounded value overflows `datetime` there. An alarm still ringing an
# hour after it fired has gone unheard, and a proposal's expiry is what keeps a late "yes" from
# approving an action the user no longer has in mind, so both bounds stay in minutes.
# The missed-grace window and the tool and decode timeouts feed no date arithmetic and stay
# unbounded.
RING_TIMEOUT_MAX_S = 3600.0
PROPOSAL_TTL_MAX_S = 600.0

RESIDENT_TOKEN_BUDGET_DEFAULT = 3359
"""Tokens of capability tool schemas the main pass carries before tools go behind discovery.

The unit is the catalog's own (A26): `catalog.schema_tokens` of each function schema, which with
`ApproximateTokenCounter` is the schema's JSON length over 3.6 characters, rounded up. It charges
the capability tool schemas, the pinned confirmation tool included, plus each capability's
`refine_allowance_tokens`; past the budget the meta-tools and the discovery index are charged
too. The knowledge tools the chat handler adds are not in its scope.
Every production tool fits under it. The ceiling is 3359 in this unit: the H1 probe's 40-tool
arm less its knowledge tools, whose indirect selection and false calls were worse than the
13-tool arm's.
`tests/unit/capabilities/test_resident_budget.py` fails when a tool no longer fits.
"""


@dataclass(frozen=True, slots=True)
class RouterSettings:
    """Router stickiness and the embedding stage's threshold (None keeps the stage off)."""

    sticky_turns: int
    embedding_threshold: float | None


@dataclass(frozen=True, slots=True)
class AlarmSettings:
    """Ring timeout, default snooze, the late-ring grace window and the endpoint fallback delay.

    `fallback_after_s` is how long an endpoint that cannot reach the owner waits past an alarm's
    time before it rings on its own (`MIST_RING_FALLBACK_AFTER_S`). `alarm_state` sends all four,
    so every endpoint rings, times out and snoozes by the owner's rules.
    """

    ring_timeout_s: float
    snooze_minutes: int
    missed_grace_s: float
    fallback_after_s: float


@dataclass(frozen=True, slots=True)
class LightsSettings:
    """Home Assistant MCP endpoint and the default light target.

    `ha_token_configured` says whether `MIST_HA_TOKEN` or `MIST_HA_TOKEN_FILE` is set, so a
    caller can name the missing variable without this object ever holding the token.
    """

    ha_mcp_url: str | None
    ha_token_configured: bool
    default_target: str | None


@dataclass(frozen=True, slots=True)
class MusicSettings:
    """Spotify PKCE client, redirect URI, token file and fallback device."""

    spotify_client_id: str | None
    spotify_redirect_uri: str
    spotify_token_path: str
    spotify_device: str | None


@dataclass(frozen=True, slots=True)
class CapabilitiesConfig:
    """Every capability environment variable, parsed and validated."""

    enabled: bool
    capabilities: tuple[str, ...]
    timezone: str | None
    db_path: str
    policy_file: str | None
    tool_timeout_s: float
    proposal_ttl_s: float
    tool_token_budget: int
    resident_token_budget: int
    fast_path: bool
    decode_timeout_s: float
    wake_words: tuple[str, ...]
    router: RouterSettings
    alarms: AlarmSettings
    lights: LightsSettings
    music: MusicSettings


def load_capabilities_config(env: Mapping[str, str]) -> CapabilitiesConfig:
    """Parse the capability variables from `env`.

    Args:
        env: The environment to read, usually `os.environ` passed in by the caller.

    Returns:
        The parsed configuration; unset or blank variables take their documented defaults.

    Raises:
        CapabilityConfigError: A value does not parse or is out of range, or
            `MIST_CAPABILITIES` names an unknown capability. The message names the variable.
            `MIST_RING_FALLBACK_AFTER_S` must also be below the effective grace window, so an
            endpoint's own ring always starts before the owner would mark the alarm missed;
            that refusal names both variables.
    """
    missed_grace_s = _seconds(env, "MIST_ALARM_MISSED_GRACE_S", default=900.0, allow_zero=True)
    fallback_after_s = _seconds(env, "MIST_RING_FALLBACK_AFTER_S", default=30.0, high=300.0)
    if fallback_after_s < 5.0:
        raise CapabilityConfigError(
            f"MIST_RING_FALLBACK_AFTER_S={_text(env, 'MIST_RING_FALLBACK_AFTER_S')!r} is out of "
            "range (5..300 s)"
        )
    # The scheduler's grace window is never under 60 s (`alarms.notifier.effective_grace_s`,
    # which this module cannot import: that package imports these settings).
    grace_window_s = max(60.0, missed_grace_s)
    if fallback_after_s >= grace_window_s:
        raise CapabilityConfigError(
            f"MIST_RING_FALLBACK_AFTER_S={fallback_after_s:g} must be below the effective grace "
            f"window of {grace_window_s:g} s (MIST_ALARM_MISSED_GRACE_S={missed_grace_s:g}, "
            "never under 60 s), so an endpoint's own ring starts before the alarm counts as missed"
        )
    return CapabilitiesConfig(
        enabled=_bool(env, "MIST_CAPABILITIES_ENABLED", default=False),
        capabilities=_capabilities(env),
        timezone=_text(env, "MIST_TIMEZONE"),
        db_path=_text(env, "MIST_CAPABILITIES_DB_PATH") or "data/capabilities.db",
        policy_file=_text(env, "MIST_CAPABILITY_POLICY_FILE"),
        tool_timeout_s=_seconds(env, "MIST_CAPABILITY_TOOL_TIMEOUT_S", default=8.0),
        proposal_ttl_s=_seconds(
            env, "MIST_CAPABILITY_PROPOSAL_TTL_S", default=60.0, high=PROPOSAL_TTL_MAX_S
        ),
        tool_token_budget=_int(env, "MIST_CAPABILITY_TOOL_TOKEN_BUDGET", default=1200, low=1),
        resident_token_budget=_int(
            env,
            "MIST_CAPABILITY_RESIDENT_TOKEN_BUDGET",
            default=RESIDENT_TOKEN_BUDGET_DEFAULT,
            low=1,
        ),
        fast_path=_bool(env, "MIST_CAPABILITY_FAST_PATH", default=True),
        decode_timeout_s=_seconds(env, "MIST_CAPABILITY_DECODE_TIMEOUT_S", default=10.0),
        wake_words=_list(
            env, "MIST_CAPABILITY_WAKE_WORDS", default=("mist", "hey mist", "ok mist", "okay mist")
        ),
        router=RouterSettings(
            sticky_turns=_int(env, "MIST_CAPABILITY_ROUTER_STICKY_TURNS", default=2, low=0),
            embedding_threshold=_threshold(env, "MIST_CAPABILITY_ROUTER_EMBEDDING_THRESHOLD"),
        ),
        alarms=AlarmSettings(
            ring_timeout_s=_seconds(
                env, "MIST_ALARM_RING_TIMEOUT_S", default=600.0, high=RING_TIMEOUT_MAX_S
            ),
            snooze_minutes=_int(env, "MIST_ALARM_SNOOZE_MINUTES", default=9, low=1, high=60),
            missed_grace_s=missed_grace_s,
            fallback_after_s=fallback_after_s,
        ),
        lights=LightsSettings(
            ha_mcp_url=_text(env, "MIST_HA_MCP_URL"),
            ha_token_configured=bool(
                _text(env, "MIST_HA_TOKEN") or _text(env, "MIST_HA_TOKEN_FILE")
            ),
            default_target=_text(env, "MIST_LIGHTS_DEFAULT_TARGET"),
        ),
        music=MusicSettings(
            spotify_client_id=_text(env, "MIST_SPOTIFY_CLIENT_ID"),
            spotify_redirect_uri=_text(env, "MIST_SPOTIFY_REDIRECT_URI")
            or "http://127.0.0.1:8888/callback",
            spotify_token_path=_text(env, "MIST_SPOTIFY_TOKEN_PATH")
            or "data/secrets/spotify_token.json",
            spotify_device=_text(env, "MIST_SPOTIFY_DEVICE"),
        ),
    )


def _text(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name, "").strip()
    return value or None


def _list(env: Mapping[str, str], name: str, *, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = _text(env, name)
    if raw is None:
        return default
    return tuple(entry.strip() for entry in raw.split(",") if entry.strip())


def _capabilities(env: Mapping[str, str]) -> tuple[str, ...]:
    names = _list(env, "MIST_CAPABILITIES", default=KNOWN_CAPABILITIES)
    unknown = sorted(set(names) - set(KNOWN_CAPABILITIES))
    if unknown:
        raise CapabilityConfigError(
            f"MIST_CAPABILITIES names unknown capabilities {unknown}; "
            f"known: {', '.join(KNOWN_CAPABILITIES)}"
        )
    return tuple(dict.fromkeys(names))


def _bool(env: Mapping[str, str], name: str, *, default: bool) -> bool:
    raw = _text(env, name)
    if raw is None:
        return default
    word = raw.casefold()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    raise CapabilityConfigError(
        f"{name}={raw!r} is not a boolean (true/false, 1/0, yes/no, on/off)"
    )


def _int(
    env: Mapping[str, str], name: str, *, default: int, low: int, high: int | None = None
) -> int:
    raw = _text(env, name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise CapabilityConfigError(f"{name}={raw!r} is not an integer") from exc
    if value < low or (high is not None and value > high):
        bound = f"{low}..{high}" if high is not None else f">= {low}"
        raise CapabilityConfigError(f"{name}={value} is out of range ({bound})")
    return value


def _seconds(
    env: Mapping[str, str],
    name: str,
    *,
    default: float,
    allow_zero: bool = False,
    high: float | None = None,
) -> float:
    raw = _text(env, name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise CapabilityConfigError(f"{name}={raw!r} is not a number of seconds") from exc
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        bound = ">= 0" if allow_zero else "> 0"
        raise CapabilityConfigError(f"{name}={raw!r} must be a finite number {bound}")
    if high is not None and value > high:
        raise CapabilityConfigError(f"{name}={raw!r} is out of range (<= {high:g} s)")
    return value


def _threshold(env: Mapping[str, str], name: str) -> float | None:
    raw = _text(env, name)
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise CapabilityConfigError(f"{name}={raw!r} is not a number") from exc
    if not -1.0 <= value <= 1.0:
        raise CapabilityConfigError(f"{name}={raw!r} is not a cosine similarity (-1..1)")
    return value
