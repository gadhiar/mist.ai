"""`serving_resolver`: each power level serves the profile of that level, read at each call."""

from __future__ import annotations

import pytest

from backend.memory.config import MemoryConfig
from backend.memory.models import ServingProfile
from backend.memory.serving import serving_resolver


@pytest.mark.parametrize("level", ["full", "low", "off"])
def test_each_level_maps_to_its_profile_at_the_top_tier(level):
    resolve = serving_resolver(lambda: level)

    assert resolve() == ServingProfile(level, "top")


# `full` serves the configured budget, whatever its default; this test is about the mapping.
@pytest.mark.parametrize(
    ("level", "tokens"), [("full", MemoryConfig().block_tokens), ("low", 0), ("off", 0)]
)
def test_each_profile_serves_its_levels_budget(level, tokens):
    config = MemoryConfig()

    assert config.block_tokens_for(serving_resolver(lambda: level)()) == tokens


def test_the_level_is_read_at_each_call():
    current = ["full"]
    resolve = serving_resolver(lambda: current[0])

    first = resolve()
    current[0] = "off"
    second = resolve()

    assert first.level == "full"
    assert second.level == "off"
