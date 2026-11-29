"""The serving profile each turn's memory fetch runs at, read from the process's power level.

The power level moves with gaming mode while the server runs, so the resolver reads it at each
call rather than once at startup: a turn after a yield is served at that turn's level.
"""

from __future__ import annotations

from collections.abc import Callable

from .models import ServingLevel, ServingProfile, ServingTier

# One model answers every turn (`SingleModelTiers`), so every profile is the top tier's.
SERVING_TIER: ServingTier = "top"


def serving_resolver(level: Callable[[], ServingLevel]) -> Callable[[], ServingProfile]:
    """A callable giving the `ServingProfile` of `level()`'s level with tier `top`.

    `full` serves `block_tokens`, `low` serves `block_tokens_low` and `off` serves nothing
    (`MemoryConfig.block_tokens_for`).

    Args:
        level: The process's power level, read at each call; the lifespan passes
            `PowerState.level`, whose `PowerLevel` is the same three values as `ServingLevel`.
    """

    def resolve() -> ServingProfile:
        return ServingProfile(level(), SERVING_TIER)

    return resolve


__all__ = ["SERVING_TIER", "serving_resolver"]
