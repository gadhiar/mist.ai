"""Tests for the capability catalog: the tool surface, residency under a budget and discovery."""

from __future__ import annotations

import dataclasses
import json
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from backend.capabilities.catalog import (
    DISCOVERY_HEADER,
    FIND_TOOLS,
    USE_TOOL,
    CapabilityCatalog,
    ToolSurface,
    meta_tool_schemas,
    schema_tokens,
)
from backend.capabilities.contracts import Capability, ToolSpec
from backend.capabilities.schema import quote_names, to_function_schema
from backend.errors import CapabilityRegistrationError
from tests.unit.capabilities.fakes import FakeCapability, make_tool_spec

CATALOG_LOGGER = "backend.capabilities.catalog"


class CharCounter:
    """One token per character, so a test can work out exactly what fits a budget."""

    def count(self, text: str) -> int:
        return len(text)

    def count_message(self, message: dict[str, object]) -> int:
        return len(str(message.get("content") or ""))


COUNTER = CharCounter()


class LampArgs(BaseModel):
    target: str | None = Field(default=None, description="A lamp by name.")


def _spec(name: str, description: str, *, pinned: bool = False, args=None) -> ToolSpec:
    spec = make_tool_spec(name, args or LampArgs, description=description)
    return dataclasses.replace(spec, pinned=True) if pinned else spec


def _cap(name: str, description: str, *specs: ToolSpec, allowance: int = 0) -> FakeCapability:
    capability = FakeCapability(name, tools=specs, description=description)
    capability.refine_allowance_tokens = allowance
    return capability


def _catalog(
    capabilities: Sequence[Capability],
    budget: int = 1_000_000,
    *,
    usage: Mapping[str, int] | None = None,
    embedder=None,
) -> CapabilityCatalog:
    counts = dict(usage or {})
    return CapabilityCatalog(
        capabilities,
        counter=COUNTER,
        resident_token_budget=budget,
        usage=lambda: counts,
        embedder=embedder,
    )


def _tokens(*specs: ToolSpec) -> int:
    return sum(schema_tokens(to_function_schema(spec), COUNTER) for spec in specs)


def _meta_tokens() -> int:
    return sum(schema_tokens(schema, COUNTER) for schema in meta_tool_schemas())


def _index(*lines: str) -> str:
    return DISCOVERY_HEADER + "\n" + "\n".join(lines)


def _names(surface: ToolSurface) -> list[str]:
    return [schema["function"]["name"] for schema in surface.schemas]  # type: ignore[index]


# Detail after each first sentence, so every tool costs more than the meta-tools and the
# index together and a small budget genuinely leaves tools off the surface.
DETAIL = " It keeps a record of each change it makes during the day." * 16

# A three-capability catalog: one pinned tool, five tools in all, invented names.
RING = _spec("alpha.ring", "Stop the alpha bell." + DETAIL, pinned=True)
ALPHA_SET = _spec(
    "alpha.set", "Set an alpha bell for a time of day on any day of the week." + DETAIL
)
BETA_ONE = _spec("beta.one", "Water the garden plants from the rain tank or the mains." + DETAIL)
BETA_TWO = _spec("beta.two", "Read the soil moisture." + DETAIL)
GAMMA_ONE = _spec("gamma.one", "Open the gate." + DETAIL)
PER_TOOL_INDEX_LINES = (
    "- alpha.set: Set an alpha bell for a time of day on any day of the week.",
    "- beta.one: Water the garden plants from the rain tank or the mains.",
)
ALPHA_LINE = "- alpha: Bells that ring at set times."
BETA_LINE = "- beta: The garden."
GAMMA_LINE = "- gamma: The front gate."


def _three() -> list[FakeCapability]:
    return [
        _cap("alpha", "Bells that ring at set times.", RING, ALPHA_SET),
        _cap("beta", "The garden.", BETA_ONE, BETA_TWO),
        _cap("gamma", "The front gate.", GAMMA_ONE),
    ]


# Usage ranks beta.two, then gamma.one, then alpha.set; beta.one is never used.
USAGE = {"beta.two": 9, "gamma.one": 4, "alpha.set": 1}
# Reserved past the budget: every capability with a tool that is not pinned has a line.
RESERVED_INDEX = len(_index(ALPHA_LINE, BETA_LINE, GAMMA_LINE))
# The budget that holds the pinned tool, the reservation and the two most used tools, and
# nothing else: every other tool costs more than the per-capability index line it frees.
SMALL_BUDGET = _tokens(RING, BETA_TWO, GAMMA_ONE) + _meta_tokens() + RESERVED_INDEX


class TestSurfaceWhileEverythingFits:
    def test_holds_every_tool_in_registration_order_with_no_index_or_meta_tools(self):
        surface = _catalog(_three()).surface()

        assert _names(surface) == ["alpha.ring", "alpha.set", "beta.one", "beta.two", "gamma.one"]
        assert surface.index is None

    def test_schemas_are_the_tools_function_schemas(self):
        surface = _catalog(_three()).surface()

        assert surface.schemas[2] == to_function_schema(BETA_ONE)

    def test_a_budget_of_exactly_the_catalog_still_holds_every_tool(self):
        budget = _tokens(RING, ALPHA_SET, BETA_ONE, BETA_TWO, GAMMA_ONE)

        surface = _catalog(_three(), budget).surface()

        assert surface.index is None
        assert len(surface.schemas) == 5

    def test_g2_a_fake_capability_registered_in_a_test_appears_on_the_surface(self):
        # G2: a new capability needs its registration and nothing else; no catalog edit.
        newcomer = _cap("delta", "A capability no file names.", _spec("delta.go", "Go."))

        surface = _catalog([*_three(), newcomer]).surface()

        assert _names(surface)[-1] == "delta.go"
        assert surface.schemas[-1] == to_function_schema(newcomer.tool_specs[0])


class TestSurfaceFingerprint:
    def test_two_calls_with_no_change_return_the_same_object(self):
        catalog = _catalog(_three())

        first = catalog.surface()
        second = catalog.surface()

        assert second is first
        assert second.fingerprint == first.fingerprint

    def test_fingerprint_is_the_sha256_of_the_schemas_and_index(self):
        surface = _catalog(_three()).surface()

        assert re.fullmatch(r"[0-9a-f]{64}", surface.fingerprint)

    def test_every_call_reruns_refine_schema(self):
        capabilities = _three()
        seen: list[str] = []

        def refine(tool: str, schema: dict[str, object]) -> dict[str, object]:
            seen.append(tool)
            return schema

        capabilities[1].refine_fn = refine
        catalog = _catalog(capabilities)

        catalog.surface()
        catalog.surface()

        assert seen == ["beta.one", "beta.two", "beta.one", "beta.two"]

    def test_a_changed_refined_description_changes_the_object_and_the_fingerprint(self):
        capabilities = _three()
        names = ["desk"]

        def refine(tool: str, schema: dict[str, object]) -> dict[str, object]:
            schema["properties"]["target"]["description"] = "Lamps: " + quote_names(names)  # type: ignore[index]
            return schema

        capabilities[1].refine_fn = refine
        capabilities[1].refine_allowance_tokens = 200
        catalog = _catalog(capabilities)
        first = catalog.surface()

        names.append("hall")
        second = catalog.surface()

        assert second is not first
        assert second.fingerprint != first.fingerprint
        target = second.schemas[2]["function"]["parameters"]["properties"]["target"]  # type: ignore[index]
        assert target["description"] == 'Lamps: "desk", "hall"'


class TestRefineAllowance:
    def _oversized(self, text: str):
        def refine(tool: str, schema: dict[str, object]) -> dict[str, object]:
            schema["properties"]["target"]["description"] = text  # type: ignore[index]
            return schema

        return refine

    def test_refined_schemas_over_the_allowance_are_served_unrefined(self):
        capabilities = _three()
        capabilities[1].refine_fn = self._oversized("x" * 500)
        capabilities[1].refine_allowance_tokens = 10

        surface = _catalog(capabilities).surface()

        assert surface.schemas[2] == to_function_schema(BETA_ONE)
        assert surface.schemas[3] == to_function_schema(BETA_TWO)

    def test_refined_schemas_within_the_allowance_are_served_refined(self):
        capabilities = _three()
        capabilities[1].refine_fn = self._oversized("A lamp: " + quote_names(["desk"]))
        capabilities[1].refine_allowance_tokens = 100

        surface = _catalog(capabilities).surface()

        target = surface.schemas[2]["function"]["parameters"]["properties"]["target"]  # type: ignore[index]
        assert target["description"] == 'A lamp: "desk"'

    def test_logs_one_line_per_change_of_the_oversized_refinement(self, caplog):
        capabilities = _three()
        capabilities[1].refine_fn = self._oversized("x" * 500)
        capabilities[1].refine_allowance_tokens = 10
        catalog = _catalog(capabilities)

        with caplog.at_level(logging.WARNING, logger=CATALOG_LOGGER):
            catalog.surface()
            catalog.surface()
            first_count = len(caplog.records)
            capabilities[1].refine_fn = self._oversized("y" * 500)
            catalog.surface()
            catalog.surface()

        assert first_count == 1
        assert len(caplog.records) == 2
        assert "beta" in caplog.records[0].getMessage()

    def test_an_invalid_refinement_is_served_unrefined_and_logged_once(self, caplog):
        def refine(tool: str, schema: dict[str, object]) -> dict[str, object]:
            schema["properties"]["target"] = {"type": "string", "pattern": ".*"}  # type: ignore[index]
            return schema

        capabilities = _three()
        capabilities[1].refine_fn = refine
        catalog = _catalog(capabilities)

        with caplog.at_level(logging.WARNING, logger=CATALOG_LOGGER):
            first = catalog.surface()
            catalog.surface()

        assert first.schemas[2] == to_function_schema(BETA_ONE)
        assert len(caplog.records) == 1

    def test_a_new_light_never_moves_a_tool_on_or_off_the_surface(self):
        names = ["desk"]

        def refine(tool: str, schema: dict[str, object]) -> dict[str, object]:
            schema["properties"]["target"]["description"] = "Lamps: " + quote_names(names)  # type: ignore[index]
            return schema

        lamps = _cap(
            "lamps",
            "The lamps.",
            _spec("lamps.power", "Turn lamps on or off."),
            _spec("lamps.status", "Report the lamps."),
            allowance=120,
        )
        lamps.refine_fn = refine
        other = _cap(
            "other", "Other things.", _spec("other.a", "Do a." + DETAIL), _spec("other.b", "Do b.")
        )
        budget = (
            _tokens(*lamps.tool_specs)
            + 120
            + _meta_tokens()
            + len(_index("- lamps: The lamps.", "- other: Other things."))
        )
        catalog = _catalog([lamps, other], budget)
        before = catalog.surface()

        names.extend(["hall", "porch", "reading corner"])
        after = catalog.surface()

        assert after.fingerprint != before.fingerprint
        assert (
            _names(after) == _names(before) == ["lamps.power", "lamps.status", FIND_TOOLS, USE_TOOL]
        )


class TestResidencyUnderASmallBudget:
    def test_pinned_and_most_used_tools_stay_in_registration_order_then_meta_tools(self):
        surface = _catalog(_three(), SMALL_BUDGET, usage=USAGE).surface()

        assert _names(surface) == ["alpha.ring", "beta.two", "gamma.one", FIND_TOOLS, USE_TOOL]

    def test_meta_tools_are_appended_as_their_schemas(self):
        surface = _catalog(_three(), SMALL_BUDGET, usage=USAGE).surface()

        assert surface.schemas[-2:] == meta_tool_schemas()

    def test_a_pinned_tool_is_resident_with_a_budget_of_zero(self):
        surface = _catalog(_three(), 0, usage=USAGE).surface()

        assert _names(surface) == ["alpha.ring", FIND_TOOLS, USE_TOOL]

    def test_ties_in_usage_fall_back_to_registration_order(self):
        budget = _tokens(RING, ALPHA_SET, BETA_ONE) + _meta_tokens() + RESERVED_INDEX

        surface = _catalog(_three(), budget, usage={}).surface()

        assert _names(surface) == ["alpha.ring", "alpha.set", "beta.one", FIND_TOOLS, USE_TOOL]

    def test_a_tool_that_does_not_fit_is_skipped_for_a_smaller_one_that_does(self):
        big = _spec("beta.big", "A tool with a long text." + DETAIL * 2)
        capabilities = [
            _cap("alpha", "Bells that ring at set times.", RING),
            _cap("beta", "The garden.", big),
            _cap("gamma", "The front gate.", GAMMA_ONE),
        ]
        reserved = len(_index(BETA_LINE, GAMMA_LINE))
        budget = _tokens(RING, GAMMA_ONE) + _meta_tokens() + reserved

        surface = _catalog(capabilities, budget, usage={"beta.big": 50}).surface()

        assert _names(surface) == ["alpha.ring", "gamma.one", FIND_TOOLS, USE_TOOL]

    def test_a_capability_allowance_is_charged_once_with_its_first_resident_tool(self):
        capabilities = _three()
        capabilities[1].refine_allowance_tokens = 40
        budget = _tokens(RING, BETA_ONE, BETA_TWO) + 40 + _meta_tokens() + RESERVED_INDEX

        surface = _catalog(capabilities, budget, usage={"beta.one": 2, "beta.two": 1}).surface()

        assert _names(surface) == ["alpha.ring", "beta.one", "beta.two", FIND_TOOLS, USE_TOOL]

    @pytest.mark.parametrize(
        ("room", "resident"),
        [pytest.param(40, True, id="room-for-the-allowance"), pytest.param(39, False, id="short")],
    )
    def test_a_tool_is_charged_its_capability_allowance(self, room, resident):
        capabilities = _three()
        capabilities[1].refine_allowance_tokens = 40
        budget = _tokens(RING, BETA_ONE) + room + _meta_tokens() + RESERVED_INDEX

        surface = _catalog(capabilities, budget, usage={"beta.one": 2}).surface()

        assert ("beta.one" in _names(surface)) is resident

    def test_every_tool_pinned_gives_no_index_and_no_meta_tools(self):
        capabilities = [_cap("alpha", "Bells that ring at set times.", RING)]

        surface = _catalog(capabilities, 0).surface()

        assert _names(surface) == ["alpha.ring"]
        assert surface.index is None


class TestDiscoveryIndex:
    def test_header_is_pinned(self):
        assert DISCOVERY_HEADER == (
            "=== MORE TOOLS ===\n"
            "MIST also has these tools. They are not attached: call one through use_tool with "
            "its name; find_tools returns a tool's parameters."
        )

    def test_lists_one_line_per_capability_when_tool_lines_do_not_fit(self):
        surface = _catalog(_three(), SMALL_BUDGET, usage=USAGE).surface()

        assert surface.index == _index(ALPHA_LINE, BETA_LINE)

    def test_lists_each_tool_off_the_surface_by_first_sentence_when_that_fits(self):
        per_tool = _index(*PER_TOOL_INDEX_LINES)
        slack = len(per_tool) - RESERVED_INDEX
        assert 0 < slack < _tokens(ALPHA_SET)

        surface = _catalog(_three(), SMALL_BUDGET + slack, usage=USAGE).surface()

        assert _names(surface) == ["alpha.ring", "beta.two", "gamma.one", FIND_TOOLS, USE_TOOL]
        assert surface.index == per_tool

    def test_the_index_never_pushes_a_tool_off_the_surface(self):
        # The per-tool index alone would cost more than a tool; residency still keeps the tool.
        surface = _catalog(_three(), SMALL_BUDGET, usage=USAGE).surface()

        assert "gamma.one" in _names(surface)

    def test_a_multi_line_description_is_one_index_line(self):
        wrapped = _spec("beta.one", "Water the garden\n  plants and beds." + DETAIL)
        capabilities = [
            _cap("alpha", "Bells that ring at set times.", RING),
            _cap("beta", "The garden.", wrapped),
        ]
        per_tool = _index("- beta.one: Water the garden plants and beds.")
        budget = _tokens(RING) + _meta_tokens() + len(per_tool)

        surface = _catalog(capabilities, budget).surface()

        assert surface.index == per_tool

    def test_the_fingerprint_covers_the_index(self):
        small = _catalog(_three(), SMALL_BUDGET, usage=USAGE).surface()
        slack = len(_index(*PER_TOOL_INDEX_LINES)) - RESERVED_INDEX
        larger = _catalog(_three(), SMALL_BUDGET + slack, usage=USAGE).surface()

        assert small.schemas == larger.schemas
        assert small.fingerprint != larger.fingerprint


class TestMetaTools:
    def test_use_tool_takes_a_free_string_tool_and_an_object_of_arguments(self):
        use_tool = next(s for s in meta_tool_schemas() if s["function"]["name"] == USE_TOOL)  # type: ignore[index]

        parameters = use_tool["function"]["parameters"]  # type: ignore[index]
        assert parameters["properties"]["tool"]["type"] == "string"
        assert "enum" not in parameters["properties"]["tool"]
        assert parameters["properties"]["arguments"]["type"] == "object"
        assert parameters["required"] == ["tool", "arguments"]

    def test_use_tool_schema_is_the_same_at_any_residency(self):
        zero = _catalog(_three(), 0, usage=USAGE).surface()
        small = _catalog(_three(), SMALL_BUDGET, usage=USAGE).surface()

        assert json.dumps(zero.schemas[-1]) == json.dumps(small.schemas[-1])
        assert zero.schemas[-1]["function"]["name"] == USE_TOOL  # type: ignore[index]

    def test_find_tools_takes_a_required_query(self):
        find_tools = meta_tool_schemas()[0]

        assert find_tools["function"]["name"] == FIND_TOOLS  # type: ignore[index]
        assert find_tools["function"]["parameters"]["required"] == ["query"]  # type: ignore[index]


class TestLookup:
    def test_returns_the_owning_capability_and_spec_resident_or_not(self):
        capabilities = _three()
        catalog = _catalog(capabilities, SMALL_BUDGET, usage=USAGE)

        assert catalog.lookup("beta.one") == (capabilities[1], BETA_ONE)

    @pytest.mark.parametrize("name", ["nothing.here", FIND_TOOLS, USE_TOOL, ""])
    def test_an_unregistered_name_returns_none(self, name):
        assert _catalog(_three()).lookup(name) is None


class TestRegistration:
    def test_a_tool_name_registered_twice_is_refused(self):
        capabilities = [_cap("alpha", "A.", RING), _cap("beta", "B.", RING)]

        with pytest.raises(CapabilityRegistrationError, match="alpha.ring"):
            _catalog(capabilities)

    def test_a_capability_registered_twice_is_refused(self):
        capabilities = [_cap("alpha", "A.", RING), _cap("alpha", "A.", ALPHA_SET)]

        with pytest.raises(CapabilityRegistrationError, match="alpha"):
            _catalog(capabilities)

    @pytest.mark.parametrize("name", [FIND_TOOLS, USE_TOOL])
    def test_a_tool_named_for_a_meta_tool_is_refused(self, name):
        with pytest.raises(CapabilityRegistrationError, match=name):
            _catalog([_cap("alpha", "A.", _spec(name, "Shadows a meta-tool."))])

    def test_a_tool_schema_outside_the_keyword_set_is_refused(self):
        class Named(BaseModel):
            name: str = Field(min_length=1)

        with pytest.raises(CapabilityRegistrationError, match="minLength"):
            _catalog([_cap("alpha", "A.", _spec("alpha.named", "Named.", args=Named))])

    def test_the_catalog_names_no_real_tool(self):
        source = Path(__file__).resolve().parents[3] / "backend" / "capabilities" / "catalog.py"

        assert re.findall(r"alarms\.|timers\.|lights\.", source.read_text(encoding="utf-8")) == []


class FakeEmbedder:
    """Maps each text onto three axes by the words it holds, so cosine is predictable."""

    AXES = (("cold", "chilly", "heating", "warm"), ("gate", "door"), ("plants", "garden"))

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(tuple(texts))
        return [self._vector(text.lower()) for text in texts]

    def _vector(self, text: str) -> list[float]:
        return [float(sum(word in text for word in axis)) for axis in self.AXES] + [0.01]


WATER = _spec("home.water", "Water the plants in the garden.")


def _discovery_catalog(embedder=None) -> CapabilityCatalog:
    capabilities = [
        _cap("alpha", "Bells that ring at set times.", RING),
        _cap(
            "home",
            "The home.",
            _spec("home.heat", "Set the heating. Takes a room."),
            _spec("home.gate", "Open the gate. Closes after a minute."),
            WATER,
            _spec("home.gate_log", "List who opened the gate today."),
        ),
    ]
    return _catalog(capabilities, 0, embedder=embedder)


def _found(matches) -> list[str]:
    return [match.name for match in matches]


class TestFind:
    def test_an_exact_tool_name_ranks_first(self):
        catalog = _discovery_catalog()

        matches = catalog.find("home.gate_log")

        assert _found(matches)[0] == "home.gate_log"

    def test_an_exact_name_ranks_first_over_a_tool_sharing_its_words(self):
        catalog = _discovery_catalog()

        matches = catalog.find("home.gate")

        assert _found(matches)[0] == "home.gate"
        assert "home.gate_log" in _found(matches)

    def test_an_exact_name_of_a_resident_tool_is_found(self):
        catalog = _discovery_catalog()

        assert _found(catalog.find("alpha.ring")) == ["alpha.ring"]

    def test_lexical_overlap_alone_ranks_with_no_embedder(self):
        catalog = _discovery_catalog()

        matches = catalog.find("water my garden plants")

        assert _found(matches)[0] == "home.water"

    def test_with_no_embedder_a_query_sharing_no_word_finds_nothing(self):
        catalog = _discovery_catalog()

        assert catalog.find("it is chilly in here") == ()

    def test_cosine_from_the_embedder_finds_a_tool_sharing_no_word(self):
        catalog = _discovery_catalog(FakeEmbedder())

        matches = catalog.find("it is chilly in here")

        assert _found(matches)[0] == "home.heat"

    def test_cosine_and_lexical_overlap_add(self):
        # "gate" gives both gate tools the same cosine; "who", "opened" and "today" add
        # word overlap for one of them.
        catalog = _discovery_catalog(FakeEmbedder())

        matches = catalog.find("who opened the gate today")

        assert _found(matches)[:2] == ["home.gate_log", "home.gate"]
        assert matches[0].score > matches[1].score

    def test_tool_texts_are_embedded_once_across_calls(self):
        embedder = FakeEmbedder()
        catalog = _discovery_catalog(embedder)

        catalog.find("chilly")
        catalog.find("the gate")

        assert [len(call) for call in embedder.calls] == [4, 1, 1]

    def test_returns_full_function_schemas(self):
        catalog = _discovery_catalog()

        (match, *_) = catalog.find("home.water")

        assert match.schema == to_function_schema(WATER)

    def test_returns_the_refined_schema_the_surface_would_serve(self):
        def refine(tool: str, schema: dict[str, object]) -> dict[str, object]:
            schema["properties"]["target"]["description"] = "Beds: " + quote_names(["roses"])  # type: ignore[index]
            return schema

        capabilities = _three()
        capabilities[1].refine_fn = refine
        capabilities[1].refine_allowance_tokens = 100
        catalog = _catalog(capabilities, SMALL_BUDGET, usage=USAGE)

        (match,) = catalog.find("water the garden plants from the rain tank")[:1]

        assert match.name == "beta.one"
        target = match.schema["function"]["parameters"]["properties"]["target"]  # type: ignore[index]
        assert target["description"] == 'Beds: "roses"'

    def test_returns_only_tools_off_the_surface(self):
        catalog = _catalog(_three(), SMALL_BUDGET, usage=USAGE)

        found = _found(catalog.find("the gate, the soil moisture and an alpha bell"))

        assert found == ["alpha.set"]

    def test_respects_the_limit(self):
        catalog = _discovery_catalog()

        assert len(catalog.find("home gate water heat", limit=2)) == 2

    def test_finds_nothing_while_every_tool_is_resident(self):
        catalog = _catalog(_three())

        assert catalog.find("water the garden plants") == ()

    def test_a_blank_query_finds_nothing(self):
        assert _discovery_catalog(FakeEmbedder()).find("   ") == ()
