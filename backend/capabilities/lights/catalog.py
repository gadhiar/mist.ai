"""The catalog of light targets: the lights view of the home registry's snapshot.

A target is a light's name or alias, or an area holding a light, as Home Assistant reported them
(`HomeSnapshot.of_domain("light")`). The capability resolves a call's free-string target here
and writes the targets into its tools' target description; the fast path and the router read
them too until they are removed.

Matching ignores case, apostrophes, punctuation and spacing, and reads number words as digits,
so "Kid's Lamp" matches "kids lamp" and "Bedroom Two" matches "bedroom 2", the forms the fast
path hands over. The key is this module's own: it does not strip courtesies or rewrite times as
the utterance normaliser does, since a name is not an utterance.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from ..home_registry import HomeEntity, HomeSnapshot

LIGHT_DOMAIN = "light"

LIGHT_LIST_NOT_LOADED = "the light list has not loaded yet"
"""Why a call is `unavailable` while Home Assistant lists `GetLiveContext` and no read answered."""

# The ASCII apostrophe, the left and right single quotation marks and the modifier apostrophe.
_APOSTROPHES = re.compile("['‘’ʼ]")
_PUNCTUATION = re.compile(r"[^\w\s]")
_UNITS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


@dataclass(frozen=True, slots=True)
class LightTarget:
    """A target resolved against the catalog: a light by name, or every light in an area.

    Attributes:
        kind: Which Home Assistant slot carries `value`.
        value: The catalog's spelling, or the user's words when there is no catalog.
    """

    kind: Literal["name", "area"]
    value: str


@dataclass(frozen=True, slots=True)
class LightCatalog:
    """The lights of one home registry snapshot."""

    lights: tuple[HomeEntity, ...] = ()

    @classmethod
    def from_snapshot(cls, snapshot: HomeSnapshot) -> LightCatalog:
        """Return the catalog of the snapshot's lights."""
        return cls(lights=snapshot.of_domain(LIGHT_DOMAIN))

    @property
    def is_empty(self) -> bool:
        """True when no light is known, as before the first read."""
        return not self.lights

    @property
    def names(self) -> tuple[str, ...]:
        """Every light name and alias, sorted ignoring case, without case duplicates."""
        return _unique(name for light in self.lights for name in light.names)

    @property
    def areas(self) -> tuple[str, ...]:
        """Every area holding a light, sorted ignoring case, without case duplicates."""
        return _unique(area for light in self.lights for area in light.areas)

    def targets(self) -> tuple[str, ...]:
        """Return the names and areas together, sorted ignoring case, without case duplicates."""
        return _unique((*self.names, *self.areas))

    def resolve(self, text: str) -> LightTarget | None:
        """Match `text` to a light name, else an area (module docstring for the matching).

        A name wins over an area spelled the same, because it is the narrower action.
        """
        key = _key(text)
        for name in self.names:
            if _key(name) == key:
                return LightTarget(kind="name", value=name)
        for area in self.areas:
            if _key(area) == key:
                return LightTarget(kind="area", value=area)
        return None

    def lights_for(self, target: LightTarget | None) -> tuple[HomeEntity, ...]:
        """Return the lights a target covers; every light for None."""
        if target is None:
            return self.lights
        key = _key(target.value)
        field = "names" if target.kind == "name" else "areas"
        return tuple(
            light
            for light in self.lights
            if any(_key(value) == key for value in getattr(light, field))
        )


EMPTY_CATALOG = LightCatalog()


def _key(text: str) -> str:
    words = _PUNCTUATION.sub(" ", _APOSTROPHES.sub("", text.casefold())).split()
    return " ".join(_digits(words))


def _digits(words: list[str]) -> list[str]:
    """Turn number words from zero to ninety-nine into digits ("twenty one" gives "21")."""
    out: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        following = words[index + 1] if index + 1 < len(words) else ""
        if word in _TENS and 0 < _UNITS.get(following, 0) < 10:
            out.append(str(_TENS[word] + _UNITS[following]))
            index += 2
            continue
        number = _TENS.get(word, _UNITS.get(word))
        out.append(word if number is None else str(number))
        index += 1
    return out


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    seen: dict[str, str] = {}
    for value in values:
        seen.setdefault(_key(value), value)
    return tuple(sorted(seen.values(), key=lambda value: (_key(value), value)))
