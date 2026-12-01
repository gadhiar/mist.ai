"""Tests for the repository's personality config and the prompt lines it renders."""

import re
from pathlib import Path

import yaml

from backend.chat.persona_register import PersonaRegister

VOICE_PROFILES_DIR = Path(__file__).parent.parent.parent / "voice_profiles"


def _load_personality(profile_name: str) -> dict:
    """Load personality config for a voice profile."""
    config_path = VOICE_PROFILES_DIR / profile_name / "personality.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


class TestPersonalityConfig:
    """Test personality config loading and prompt generation."""

    def test_mist_personality_exists(self):
        config = _load_personality("mist")
        assert config, "mist/personality.yaml should exist and be non-empty"

    def test_mist_has_required_fields(self):
        config = _load_personality("mist")
        assert config.get("name") == "M.I.S.T"
        assert isinstance(config["character"], str)
        assert config["character"].strip()
        assert isinstance(config["voice_guide"], list)
        assert len(config["voice_guide"]) == 8
        assert all(isinstance(line, str) and line.strip() for line in config["voice_guide"])

    def test_mist_drops_the_keys_no_code_reads(self):
        config = _load_personality("mist")
        assert set(config) == {"name", "address_form", "character", "voice_guide"}

    def test_mist_addresses_the_user_as_boss(self):
        config = _load_personality("mist")
        assert config["address_form"] == "boss"

    def test_mist_prompt_line_names_the_address_form_once(self):
        line = PersonaRegister.load(VOICE_PROFILES_DIR, "mist").prompt_line()
        assert line.count("boss") == 1

    def test_mist_guide_names_the_address_form_on_one_line(self):
        config = _load_personality("mist")
        holding = [line for line in config["voice_guide"] if "{address_form}" in line]
        assert len(holding) == 1

    def test_no_guide_entry_or_character_holds_three_capitals_in_a_row(self):
        """Capitals for emphasis read as shouting to the model; the guide uses none."""
        config = _load_personality("mist")
        for text in [config["character"], *config["voice_guide"]]:
            assert not re.search(r"[A-Z]{3,}", text), text

    def test_mist_voice_guide_prompt_line_holds_the_character_and_every_line(self):
        config = _load_personality("mist")
        line = PersonaRegister.load(VOICE_PROFILES_DIR, "mist", style="voice_guide").prompt_line()
        assert line.startswith(config["character"] + "\n\nHow you talk:\n")
        assert line.count("\n- ") == len(config["voice_guide"])
        assert line.count("boss") == 1
        assert "{address_form}" not in line

    def test_mist_is_the_only_personality(self):
        profiles = sorted(p.name for p in VOICE_PROFILES_DIR.iterdir() if p.is_dir())
        assert profiles == ["mist"]
