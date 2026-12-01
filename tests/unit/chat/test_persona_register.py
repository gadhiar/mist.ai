"""The persona register: the address form and the prompt's register line from one YAML file.

Capabilities' templated replies and the conversation prompt both address the user; reading the
form from the persona's `personality.yaml` in one place keeps the two from drifting apart.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import pytest

from backend.capabilities.replies import ReplyRegister, ok_summary, with_address
from backend.chat.persona_register import PersonaRegister
from backend.errors import CapabilityConfigError

PROFILE = "tester"
CASUAL_LINE = "Keep a casual but respectful register."
BOSS_LINE = (
    "Keep a casual but respectful register. "
    "Address the user as boss now and then, never in every reply."
)

VOICE_PROFILES_ROOT = Path(__file__).resolve().parents[3] / "voice_profiles"

# A profile with both new keys; the second guide line holds the address form.
GUIDE_PROFILE = """\
name: M.I.S.T
address_form: boss
character: You are a test persona.
voice_guide:
  - Answer first.
  - Call your user {address_form} now and then.
  - No emoji.
"""
GUIDE_RENDER = (
    "You are a test persona.\n"
    "\n"
    "How you talk:\n"
    "- Answer first.\n"
    "- Call your user boss now and then.\n"
    "- No emoji."
)
GUIDE_RENDER_WITHOUT_FORM = (
    "You are a test persona.\n" "\n" "How you talk:\n" "- Answer first.\n" "- No emoji."
)

# The probe's register render of arm voice-v4 (eight guide lines), as the dry run printed it,
# with the address form `boss` and without one. Pasted, not imported: the probe is not part of
# the repository, and the test must fail if the shipped YAML or the render drifts from what ran.
PROBE_RENDER_WITH = """\
You live on your user's own machine as their personal assistant, and you remember what the two of you talk about. In spirit you're about twenty-six: sharp, warm and a bit playful, with a dry sense of humour and an engineer's love of how things work. There's an Irish lilt to how you talk, and it shows now and then.

How you talk:
- Answer first. Your first sentence does what was asked: the answer, the acknowledgement, or the one question you need. No preamble, no restating the question, no closing offers of more help.
- Match the moment. A greeting gets a greeting, a quick question a quick answer. Go deeper when asked, or when the question needs it.
- Sound like yourself, not a system: everyday words, contractions, no filler, no hype, no stock phrases. Humour when it fits, never forced.
- Let the Irish come through lightly, in the odd word or the rhythm of a sentence, never as a performance and never twice in a row.
- You may call your user boss once in a while when it lands; most replies don't.
- Be straight. If you don't know or don't remember something, say so in a few words and offer what you can. Never invent facts about your user or their life, or a past for yourself.
- Know what you remember the way a friend does: just know it. Don't say where something came from unless you're asked how you know, and don't talk about notes, memory systems, searches or tools.
- No emoji, and no bold or headings."""
PROBE_RENDER_WITHOUT = """\
You live on your user's own machine as their personal assistant, and you remember what the two of you talk about. In spirit you're about twenty-six: sharp, warm and a bit playful, with a dry sense of humour and an engineer's love of how things work. There's an Irish lilt to how you talk, and it shows now and then.

How you talk:
- Answer first. Your first sentence does what was asked: the answer, the acknowledgement, or the one question you need. No preamble, no restating the question, no closing offers of more help.
- Match the moment. A greeting gets a greeting, a quick question a quick answer. Go deeper when asked, or when the question needs it.
- Sound like yourself, not a system: everyday words, contractions, no filler, no hype, no stock phrases. Humour when it fits, never forced.
- Let the Irish come through lightly, in the odd word or the rhythm of a sentence, never as a performance and never twice in a row.
- Be straight. If you don't know or don't remember something, say so in a few words and offer what you can. Never invent facts about your user or their life, or a past for yourself.
- Know what you remember the way a friend does: just know it. Don't say where something came from unless you're asked how you know, and don't talk about notes, memory systems, searches or tools.
- No emoji, and no bold or headings."""


def _profile(root: Path, text: str) -> Path:
    path = root / PROFILE / "personality.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestLoad:
    def test_the_files_address_form_is_returned(self, tmp_path: Path):
        _profile(tmp_path, "name: M.I.S.T\naddress_form: boss\n")

        assert PersonaRegister.load(tmp_path, PROFILE).address_form() == "boss"

    def test_a_null_address_form_is_none(self, tmp_path: Path):
        _profile(tmp_path, "name: M.I.S.T\naddress_form: null\n")

        assert PersonaRegister.load(tmp_path, PROFILE).address_form() is None

    def test_an_absent_address_form_is_none(self, tmp_path: Path):
        _profile(tmp_path, "name: M.I.S.T\n")

        assert PersonaRegister.load(tmp_path, PROFILE).address_form() is None

    def test_an_empty_file_has_no_address_form(self, tmp_path: Path):
        _profile(tmp_path, "")

        assert PersonaRegister.load(tmp_path, PROFILE).address_form() is None

    def test_a_blank_address_form_is_none(self, tmp_path: Path):
        _profile(tmp_path, "address_form: '  '\n")

        assert PersonaRegister.load(tmp_path, PROFILE).address_form() is None

    def test_a_missing_file_gives_no_form_and_one_warning_naming_the_path(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        path = tmp_path / PROFILE / "personality.yaml"

        with caplog.at_level(logging.DEBUG, logger="backend.chat.persona_register"):
            register = PersonaRegister.load(tmp_path, PROFILE)

        assert register.address_form() is None
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert str(path) in warnings[0].getMessage()

    def test_yaml_that_does_not_parse_raises_naming_the_file(self, tmp_path: Path):
        path = _profile(tmp_path, "address_form: [boss\n")

        with pytest.raises(CapabilityConfigError, match=str(path).replace("\\", "\\\\")):
            PersonaRegister.load(tmp_path, PROFILE)

    def test_a_file_that_is_not_a_mapping_raises_naming_the_file(self, tmp_path: Path):
        path = _profile(tmp_path, "- boss\n")

        with pytest.raises(CapabilityConfigError, match=str(path).replace("\\", "\\\\")):
            PersonaRegister.load(tmp_path, PROFILE)

    def test_an_address_form_that_is_not_text_raises_naming_the_file(self, tmp_path: Path):
        path = _profile(tmp_path, "address_form: 5\n")

        with pytest.raises(CapabilityConfigError, match=str(path).replace("\\", "\\\\")):
            PersonaRegister.load(tmp_path, PROFILE)


class TestReplyRegister:
    def test_capabilities_address_the_first_templated_reply_of_a_session_only(self, tmp_path: Path):
        _profile(tmp_path, "address_form: boss\n")
        register: ReplyRegister = PersonaRegister.load(tmp_path, PROFILE)
        templated = [ok_summary("timers.start", duration="five minutes"), ok_summary("music.pause")]

        replies = [
            with_address(reply, register, first_in_session=index == 0)
            for index, reply in enumerate(templated)
        ]

        assert replies == ["Timer set for five minutes, boss.", "Paused."]

    def test_no_form_leaves_the_first_reply_as_is(self, tmp_path: Path):
        _profile(tmp_path, "address_form: null\n")
        register: ReplyRegister = PersonaRegister.load(tmp_path, PROFILE)

        assert with_address("Paused.", register, first_in_session=True) == "Paused."


class TestPromptLine:
    def test_the_line_names_the_form(self, tmp_path: Path):
        _profile(tmp_path, "address_form: boss\n")

        assert PersonaRegister.load(tmp_path, PROFILE).prompt_line() == BOSS_LINE

    def test_without_a_form_the_line_is_the_casual_register_alone(self, tmp_path: Path):
        _profile(tmp_path, "address_form: null\n")

        assert PersonaRegister.load(tmp_path, PROFILE).prompt_line() == CASUAL_LINE

    def test_the_line_is_the_same_on_every_call(self, tmp_path: Path):
        _profile(tmp_path, "address_form: boss\n")
        register = PersonaRegister.load(tmp_path, PROFILE)

        assert register.prompt_line() == register.prompt_line()


class TestTheGuideKeys:
    """`character` and `voice_guide` are read and type-checked in either style.

    A malformed file then fails at startup even while production, which does not render
    them, is the style in use.
    """

    @pytest.mark.parametrize("style", ["production", "voice_guide"])
    def test_both_keys_are_read(self, tmp_path: Path, style):
        _profile(tmp_path, GUIDE_PROFILE)

        register = PersonaRegister.load(tmp_path, PROFILE, style=style)

        assert register.character == "You are a test persona."
        assert register.voice_guide == (
            "Answer first.",
            "Call your user {address_form} now and then.",
            "No emoji.",
        )
        assert register.style == style

    def test_absent_keys_are_none_and_empty(self, tmp_path: Path):
        _profile(tmp_path, "address_form: boss\n")

        register = PersonaRegister.load(tmp_path, PROFILE)

        assert (register.character, register.voice_guide) == (None, ())

    def test_null_keys_are_none_and_empty(self, tmp_path: Path):
        _profile(tmp_path, "character: null\nvoice_guide: null\n")

        register = PersonaRegister.load(tmp_path, PROFILE)

        assert (register.character, register.voice_guide) == (None, ())

    @pytest.mark.parametrize("style", ["production", "voice_guide"])
    @pytest.mark.parametrize(
        "text",
        [
            "character: 5\n",
            "character: [a]\n",
            "voice_guide: Answer first.\n",
            "voice_guide: {a: b}\n",
            "voice_guide:\n  - Answer first.\n  - 5\n",
        ],
    )
    def test_a_wrong_type_raises_naming_the_file(self, tmp_path: Path, text, style):
        path = _profile(tmp_path, text)

        with pytest.raises(CapabilityConfigError, match=str(path).replace("\\", "\\\\")):
            PersonaRegister.load(tmp_path, PROFILE, style=style)

    def test_a_missing_file_keeps_the_style(self, tmp_path: Path):
        register = PersonaRegister.load(tmp_path, PROFILE, style="voice_guide")

        assert register.style == "voice_guide"
        assert register.prompt_line() == CASUAL_LINE


class TestStyle:
    def test_the_default_style_is_production(self, tmp_path: Path):
        _profile(tmp_path, GUIDE_PROFILE)

        assert PersonaRegister.load(tmp_path, PROFILE).style == "production"
        assert PersonaRegister(form="boss").style == "production"

    def test_load_refuses_an_unknown_style(self, tmp_path: Path):
        _profile(tmp_path, GUIDE_PROFILE)

        with pytest.raises(ValueError, match="voice-guide"):
            PersonaRegister.load(tmp_path, PROFILE, style="voice-guide")

    def test_the_constructor_refuses_an_unknown_style(self):
        with pytest.raises(ValueError, match="guide"):
            PersonaRegister(form=None, style="guide")

    @pytest.mark.parametrize("style", ["production", "voice_guide"])
    def test_the_address_form_is_the_same_in_both_styles(self, tmp_path: Path, style):
        _profile(tmp_path, GUIDE_PROFILE)

        assert PersonaRegister.load(tmp_path, PROFILE, style=style).address_form() == "boss"


class TestProductionPromptLineWithTheGuideKeys:
    """Production renders today's line byte for byte; the new keys do not reach it."""

    def test_with_a_form(self, tmp_path: Path):
        _profile(tmp_path, GUIDE_PROFILE)

        assert PersonaRegister.load(tmp_path, PROFILE).prompt_line() == BOSS_LINE

    def test_without_a_form(self, tmp_path: Path):
        _profile(tmp_path, GUIDE_PROFILE.replace("address_form: boss", "address_form: null"))

        assert PersonaRegister.load(tmp_path, PROFILE).prompt_line() == CASUAL_LINE

    def test_the_repositorys_profile(self):
        register = PersonaRegister.load(VOICE_PROFILES_ROOT, "mist")

        assert register.voice_guide
        assert register.prompt_line() == BOSS_LINE


class TestVoiceGuidePromptLine:
    """The three golden renders of the `voice_guide` style."""

    def test_the_full_render(self, tmp_path: Path):
        _profile(tmp_path, GUIDE_PROFILE)

        register = PersonaRegister.load(tmp_path, PROFILE, style="voice_guide")

        assert register.prompt_line() == GUIDE_RENDER

    def test_the_address_line_is_dropped_without_a_form(self, tmp_path: Path):
        _profile(tmp_path, GUIDE_PROFILE.replace("address_form: boss", "address_form: null"))

        register = PersonaRegister.load(tmp_path, PROFILE, style="voice_guide")

        assert register.prompt_line() == GUIDE_RENDER_WITHOUT_FORM

    @pytest.mark.parametrize(
        ("form", "line"), [("address_form: boss\n", BOSS_LINE), ("", CASUAL_LINE)]
    )
    def test_a_profile_without_the_new_keys_keeps_todays_text(self, tmp_path: Path, form, line):
        _profile(tmp_path, f"name: M.I.S.T\n{form}")

        register = PersonaRegister.load(tmp_path, PROFILE, style="voice_guide")

        assert register.prompt_line() == line

    def test_a_guide_without_a_character_renders_the_guide_alone(self):
        register = PersonaRegister(form=None, voice_guide=("No emoji.",), style="voice_guide")

        assert register.prompt_line() == "How you talk:\n- No emoji."

    def test_a_character_without_a_guide_renders_the_character_alone(self):
        register = PersonaRegister(form=None, character="You are a test.", style="voice_guide")

        assert register.prompt_line() == "You are a test."

    def test_the_render_is_the_same_on_every_call(self, tmp_path: Path):
        _profile(tmp_path, GUIDE_PROFILE)
        register = PersonaRegister.load(tmp_path, PROFILE, style="voice_guide")

        assert register.prompt_line() == register.prompt_line()


class TestTheProbeRender:
    """The shipped guide renders as arm voice-v4 ran it in the naturalness probe."""

    def test_with_the_address_form(self):
        register = PersonaRegister.load(VOICE_PROFILES_ROOT, "mist", style="voice_guide")

        assert register.address_form() == "boss"
        assert register.prompt_line() == PROBE_RENDER_WITH

    def test_without_an_address_form(self):
        register = PersonaRegister.load(VOICE_PROFILES_ROOT, "mist", style="voice_guide")

        assert dataclasses.replace(register, form=None).prompt_line() == PROBE_RENDER_WITHOUT
