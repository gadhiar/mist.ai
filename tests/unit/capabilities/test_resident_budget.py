"""The default resident token budget holds every production tool (A21, amended by A26).

The budget is in the catalog's own unit: `catalog.schema_tokens` of each function schema, which
with `ApproximateTokenCounter` is the schema's JSON length over 3.6 characters, rounded up. It
charges the capability tool schemas, the pinned confirmation tool included, plus each
capability's `refine_allowance_tokens`. The knowledge tools the chat handler adds are not in its
scope.

A host is built through the composition root over every capability in `KNOWN_CAPABILITIES`,
with fake providers: a fake Home Assistant for lights, an unused Spotify client id for music, and
a fixed zone for alarms, timers and the clock. Every one of their tools must be on the surface
under the default budget, with no discovery index, so a longer description that pushes a tool
behind discovery fails here rather than silently. Run with `-rP -k charged_total` to print each
capability's charge and the total.
"""

from __future__ import annotations

import io
import struct
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import pytest_asyncio

from backend import factories
from backend.capabilities.catalog import schema_tokens
from backend.capabilities.config import KNOWN_CAPABILITIES, load_capabilities_config
from backend.capabilities.host import HostSettings
from backend.capabilities.proposals import CONFIRM_TOOL, ConfirmationCapability
from backend.capabilities.replies import NoAddress
from backend.capabilities.schema import to_function_schema
from backend.capabilities.secrets import EnvSecretSource, SecretRegistry
from backend.chat.context_budget import ApproximateTokenCounter
from backend.factories import CapabilityBuild, build_capability_host
from tests.unit.capabilities.fakes import FakeClock, FakePower, FakeTiers, RecordingEventSink
from tests.unit.capabilities.mcp.fake_home_assistant import FakeHomeAssistant

HA_URL = "http://homeassistant.local:8123/api/mcp"
HA_TOKEN = "ha-token-value-0123456789"  # noqa: S105 - a fake token
ZONE_NAME = "Test/Zone"


def _fixed_zone() -> ZoneInfo:
    """A UTC-offset `ZoneInfo` from TZif v1 bytes, so no tz database is needed."""
    header = b"TZif" + b"\0" + b"\0" * 15 + struct.pack(">6l", 0, 0, 0, 0, 1, 4)
    body = struct.pack(">lBB", 0, 0, 0) + b"TST\0"
    return ZoneInfo.from_file(io.BytesIO(header + body), key=ZONE_NAME)


@pytest_asyncio.fixture
async def every_capability(monkeypatch, tmp_path: Path):
    """Build the host over every known capability, and stop and close it at teardown."""
    monkeypatch.setenv("MIST_EVAL_ISOLATION", "0")
    monkeypatch.delenv("MIST_HYDRATION_ISOLATION", raising=False)
    monkeypatch.delenv("MIST_ALLOWED_ORIGINS", raising=False)
    zone = _fixed_zone()
    monkeypatch.setattr(factories, "resolve_user_timezone", lambda environ: zone)
    config = load_capabilities_config(
        {
            "MIST_CAPABILITIES_ENABLED": "true",
            "MIST_CAPABILITIES_DB_PATH": str(tmp_path / "capabilities.db"),
            "MIST_CAPABILITIES": ",".join(KNOWN_CAPABILITIES),
            "MIST_TIMEZONE": ZONE_NAME,
            "MIST_HA_MCP_URL": HA_URL,
            "MIST_SPOTIFY_CLIENT_ID": "spotify-client-id",
            "MIST_SPOTIFY_TOKEN_PATH": str(tmp_path / "spotify_token.json"),
        }
    )
    build: CapabilityBuild = build_capability_host(
        config,
        event_sink=RecordingEventSink(),
        secret_source=EnvSecretSource({"MIST_HA_TOKEN": HA_TOKEN}, lambda path: ""),
        secret_registry=SecretRegistry(),
        clock=FakeClock(),
        embedder=None,
        token_counter=ApproximateTokenCounter(),
        transport_factory=lambda url, token: FakeHomeAssistant().transport(),
        power=FakePower(),
        tiers=FakeTiers(),
        register=NoAddress(),
        desktop_present=lambda: False,
    )
    yield build
    if build.host is not None:
        await build.host.stop()
    await build.close()


class TestDefaultResidentBudget:
    def test_the_build_holds_every_known_capability(self, every_capability):
        assert tuple(capability.name for capability in every_capability.capabilities) == (
            KNOWN_CAPABILITIES
        )

    def test_the_default_budget_is_3359_tokens(self, every_capability):
        assert HostSettings().resident_token_budget == 3359

    def test_every_tool_is_resident_and_no_index_is_built(self, every_capability):
        surface = every_capability.host.tool_surface()

        tools = [
            spec.name for capability in every_capability.capabilities for spec in capability.tools()
        ]
        names = [schema["function"]["name"] for schema in surface.schemas]
        assert tools
        assert names[: len(tools)] == tools
        assert surface.index is None
        assert "find_tools" not in names and "use_tool" not in names

    def test_the_charged_total_decides_whether_an_index_is_built(self, every_capability):
        """Print each capability's resident charge and their total, in the catalog's unit.

        A capability is charged its static schemas by `schema_tokens` plus its refine
        allowance; the pinned confirmation tool is charged its schema on the surface. Run with
        `-rP` to see the lines. The catalog builds no index exactly when the total fits.
        """
        counter = ApproximateTokenCounter()
        surface = every_capability.host.tool_surface()

        total = 0
        for capability in every_capability.capabilities:
            static = sum(
                schema_tokens(to_function_schema(spec), counter) for spec in capability.tools()
            )
            allowance = capability.refine_allowance_tokens
            print(f"charge {capability.name} {static} + {allowance} = {static + allowance}")
            total += static + allowance
        (confirm,) = (
            schema for schema in surface.schemas if schema["function"]["name"] == CONFIRM_TOOL
        )
        static = schema_tokens(confirm, counter)
        allowance = ConfirmationCapability.refine_allowance_tokens
        print(f"charge {ConfirmationCapability.name} {static} + {allowance} = {static + allowance}")
        total += static + allowance
        print(f"charge total {total}")

        assert (surface.index is None) == (total <= HostSettings().resident_token_budget)

    @pytest.mark.parametrize("name", KNOWN_CAPABILITIES)
    def test_each_known_capability_has_a_tool_on_the_surface(self, every_capability, name):
        surface = every_capability.host.tool_surface()
        names = [schema["function"]["name"] for schema in surface.schemas]

        (capability,) = (c for c in every_capability.capabilities if c.name == name)
        assert {spec.name for spec in capability.tools()} <= set(names)
