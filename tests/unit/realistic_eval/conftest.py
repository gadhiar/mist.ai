"""Synthetic fixtures shared by the realistic-eval tests.

Every name, place and utterance in `fixtures/` is invented. The fixture files hold one
situation group per family F1-F14, each rendered once spoken and once typed, so 28 cases,
with the full state a case carries (clock and zone, device and area, capability profile,
home, alarms, timers, memories, history and context profile). Later tasks load them through
these fixtures; each loaded fixture is a fresh copy, so a test may mutate what it gets.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_GROUPS = FIXTURES_DIR / "synthetic_groups.jsonl"
SYNTHETIC_CASES = FIXTURES_DIR / "synthetic_cases.jsonl"
SYNTHETIC_PERSONA_SPEC = FIXTURES_DIR / "synthetic_persona_spec.json"


def _load_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@pytest.fixture
def fixtures_dir() -> Path:
    """The directory holding the synthetic fixture files."""
    return FIXTURES_DIR


@pytest.fixture
def synthetic_groups_path() -> Path:
    """Path of the synthetic `rec-group/1` file (14 groups, one per family)."""
    return SYNTHETIC_GROUPS


@pytest.fixture
def synthetic_cases_path() -> Path:
    """Path of the synthetic `rec-case/1` file (28 cases, two per group)."""
    return SYNTHETIC_CASES


@pytest.fixture
def synthetic_persona_spec_path() -> Path:
    """Path of the synthetic `persona-spec/1` document."""
    return SYNTHETIC_PERSONA_SPEC


@pytest.fixture
def synthetic_groups() -> list[dict]:
    """The synthetic groups, freshly loaded for each test."""
    return _load_jsonl(SYNTHETIC_GROUPS)


@pytest.fixture
def synthetic_cases() -> list[dict]:
    """The synthetic cases, freshly loaded for each test."""
    return _load_jsonl(SYNTHETIC_CASES)


@pytest.fixture
def synthetic_persona_spec() -> dict:
    """The synthetic persona spec, freshly loaded for each test."""
    return json.loads(SYNTHETIC_PERSONA_SPEC.read_text(encoding="utf-8"))
