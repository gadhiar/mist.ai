"""Tests for the light target catalog, the lights view of the home registry's snapshot."""

from __future__ import annotations

import pytest

from backend.capabilities.home_registry import HomeEntity, HomeSnapshot
from backend.capabilities.lights.catalog import (
    ALL_LIGHTS,
    EMPTY_CATALOG,
    LightCatalog,
    LightTarget,
    all_lights,
)
from tests.unit.capabilities.fakes import DEFAULT_START


def _light(*names: str, areas: tuple[str, ...] = (), state: str | None = "off") -> HomeEntity:
    return HomeEntity(names=names, domain="light", areas=areas, state=state)


# Synthetic names only: three domains, and a fan alone in the Hall.
SNAPSHOT = HomeSnapshot(
    entities=(
        _light("Bedroom Lamp", areas=("Bedroom",)),
        _light("Ceiling Light", "Big Light", areas=("Kitchen",), state="on"),
        _light("Desk Strip", state="unavailable"),
        HomeEntity(names=("Kettle",), domain="switch", areas=("Kitchen",), state="off"),
        HomeEntity(names=("Hall Fan",), domain="fan", areas=("Hall",), state="on"),
        _light("Sofa Lamp", areas=("Living Room",), state="on"),
    ),
    refreshed_at=DEFAULT_START,
)
CATALOG = LightCatalog.from_snapshot(SNAPSHOT)


class TestFromSnapshot:
    def test_keeps_the_lights_of_the_snapshot_only(self):
        assert CATALOG.lights == SNAPSHOT.of_domain("light")
        assert [light.names[0] for light in CATALOG.lights] == [
            "Bedroom Lamp",
            "Ceiling Light",
            "Desk Strip",
            "Sofa Lamp",
        ]

    def test_names_include_aliases_and_areas_are_those_holding_a_light(self):
        assert CATALOG.names == (
            "Bedroom Lamp",
            "Big Light",
            "Ceiling Light",
            "Desk Strip",
            "Sofa Lamp",
        )
        assert CATALOG.areas == ("Bedroom", "Kitchen", "Living Room")

    def test_an_empty_snapshot_gives_the_empty_catalog(self):
        empty = HomeSnapshot(entities=(), refreshed_at=None)

        assert LightCatalog.from_snapshot(empty) == EMPTY_CATALOG


class TestCatalog:
    def test_targets_are_names_and_areas_sorted_without_case_duplicates(self):
        catalog = LightCatalog(
            lights=(
                _light("kitchen", areas=("Kitchen",), state="on"),
                _light("Bedroom Lamp", areas=("Bedroom",)),
            )
        )
        assert catalog.targets() == ("Bedroom", "Bedroom Lamp", "kitchen")

    def test_resolve_ignores_case_and_prefers_a_light_name(self):
        assert CATALOG.resolve("bedroom lamp") == LightTarget(kind="name", value="Bedroom Lamp")
        assert CATALOG.resolve("  LIVING   room ") == LightTarget(kind="area", value="Living Room")
        assert CATALOG.resolve("big light") == LightTarget(kind="name", value="Big Light")
        assert CATALOG.resolve("garage") is None

    def test_an_area_without_a_light_does_not_resolve(self):
        assert CATALOG.resolve("hall") is None

    def test_lights_for_a_target(self):
        kitchen = CATALOG.lights_for(LightTarget(kind="area", value="Kitchen"))
        assert [light.names[0] for light in kitchen] == ["Ceiling Light"]
        lamp = CATALOG.lights_for(LightTarget(kind="name", value="Sofa Lamp"))
        assert [light.names[0] for light in lamp] == ["Sofa Lamp"]
        assert len(CATALOG.lights_for(None)) == 4

    def test_empty_catalog(self):
        assert EMPTY_CATALOG.is_empty
        assert not CATALOG.is_empty
        assert EMPTY_CATALOG.resolve("bedroom") is None


class TestAllLights:
    @pytest.mark.parametrize("said", ["all lights", "All the lights", "every light", "all"])
    def test_the_all_lights_phrases_resolve_to_every_light(self, said):
        assert CATALOG.resolve(said) == LightTarget(kind="all", value=ALL_LIGHTS)
        assert all_lights(said) == LightTarget(kind="all", value="all lights")

    def test_a_light_named_like_the_phrase_wins(self):
        catalog = LightCatalog(lights=(_light("All"),))

        assert catalog.resolve("all") == LightTarget(kind="name", value="All")

    def test_other_words_are_not_the_all_lights_target(self):
        assert all_lights("all bedroom lights") is None
        assert all_lights("lights") is None

    def test_the_all_lights_target_covers_every_light(self):
        assert CATALOG.lights_for(LightTarget(kind="all", value=ALL_LIGHTS)) == CATALOG.lights

    def test_described_targets_add_all_lights_sorted_and_targets_stay_as_they_were(self):
        assert CATALOG.described_targets() == (
            "all lights",
            "Bedroom",
            "Bedroom Lamp",
            "Big Light",
            "Ceiling Light",
            "Desk Strip",
            "Kitchen",
            "Living Room",
            "Sofa Lamp",
        )
        assert ALL_LIGHTS not in CATALOG.targets()
        assert EMPTY_CATALOG.described_targets() == ()


class TestMatchingKey:
    """The catalog's own key keeps the matching the fast path relied on."""

    @pytest.mark.parametrize(
        ("name", "said"),
        [
            pytest.param("Kid's Lamp", "kids lamp", id="ascii-apostrophe"),
            pytest.param("Kid’s Lamp", "KIDS LAMP", id="curly-apostrophe"),
            pytest.param("Bedroom Two", "bedroom 2", id="number-word"),
            pytest.param("Lamp 21", "lamp twenty one", id="compound-number-word"),
            pytest.param("Hall-Light (Upstairs)", "hall light upstairs", id="punctuation"),
            pytest.param("Reading   Lamp", " reading lamp ", id="spacing"),
        ],
    )
    def test_resolves_the_same_light_however_it_is_written(self, name, said):
        catalog = LightCatalog(lights=(_light(name),))

        assert catalog.resolve(said) == LightTarget(kind="name", value=name)
