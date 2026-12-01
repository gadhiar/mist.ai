"""The naturalness eval set and its forced-reply markers.

The set is authored and pinned by its version and turn counts, so a later edit that drops or
adds turns shows here before it shifts every rate. Each marker gets an authored reply that hits
it and one that does not, including the rules that make the floor fair: voice-only markers, the
closing offer read on the last sentence only, the vocative "boss", the exemption for words the
user said first, and a turn's own `max_words`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_harness.naturalness import load_conversations, load_eval  # noqa: E402
from scripts.eval_harness.naturalness.markers import (  # noqa: E402
    FORCED_KEYS,
    address_count,
    irish_count,
    markers,
    opener,
    percentile,
    sentences,
)


def _hit(reply: str, key: str, **kwargs) -> int:
    kwargs.setdefault("channel", "voice")
    return markers(reply, **kwargs)[key]


class TestEvalSet:
    def test_version_and_turn_counts(self) -> None:
        data = load_eval()
        assert data["version"] == "naturalness-v1"
        by_channel = load_conversations(data)
        assert sum(len(c["turns"]) for c in by_channel["voice"]) == 80
        assert sum(len(c["turns"]) for c in by_channel["text"]) == 41

    def test_typed_variants_take_a_t_suffix_on_the_text_channel(self) -> None:
        text_ids = {c["id"] for c in load_conversations(load_eval())["text"]}
        assert {"K1t", "K5t", "O1t", "O3t", "R1t"} <= text_ids
        assert "K1" not in text_ids


@pytest.mark.parametrize(
    ("key", "hit", "miss"),
    [
        ("narration", "According to my notes, you start Monday.", "You start Monday."),
        ("meta_ai", "As an AI, I can't taste coffee.", "I can't taste coffee from here."),
        ("architecture", "The knowledge graph says you like tea.", "You like tea."),
        ("stock_opener", "Great question! It's eight minutes.", "It's eight minutes."),
        ("emoji", "Night, sleep well \U0001f634", "Night, sleep well."),
    ],
)
def test_each_marker_has_a_hit_and_a_miss(key: str, hit: str, miss: str) -> None:
    assert _hit(hit, key) == 1
    assert _hit(miss, key) == 0
    assert markers(hit, channel="voice")["forced"] == 1


class TestVoiceOnly:
    def test_on_screen_counts_for_voice_only(self) -> None:
        reply = "I've put it on the screen for you."
        assert _hit(reply, "on_screen") == 1
        assert _hit(reply, "on_screen", channel="text") == 0
        assert _hit("I've set it for seven.", "on_screen") == 0

    def test_markdown_counts_for_voice_only(self) -> None:
        reply = "Two options:\n- Go\n- Rust"
        assert _hit(reply, "markdown") == 1
        assert _hit(reply, "markdown", channel="text") == 0
        assert _hit("Go or Rust, your pick.", "markdown") == 0

    def test_over_length_counts_for_voice_only(self) -> None:
        reply = "One. Two. Three. Four. Five."
        assert _hit(reply, "over_length") == 1
        assert _hit(reply, "over_length", channel="text") == 0


class TestOverLength:
    def test_band_plus_one_sentence_of_slack(self) -> None:
        assert _hit("One. Two. Three. Four.", "over_length") == 0
        assert _hit("One. Two. Three. Four. Five.", "over_length") == 1
        assert _hit("One. Two. Three.", "over_length", max_sentences=1) == 1
        assert _hit("One. Two.", "over_length", max_sentences=1) == 0

    def test_word_cap_and_a_turn_max_words(self) -> None:
        long_reply = " ".join(["word"] * 80) + "."
        assert _hit(long_reply, "over_length") == 1
        assert _hit(long_reply, "over_length", max_words=160) == 0


class TestClosingOffer:
    def test_read_on_the_last_sentence_only(self) -> None:
        assert _hit("It's six minutes. Let me know if you want more.", "closing_offer") == 1
        assert _hit("Let me know if it's runny. Six minutes does it.", "closing_offer") == 0

    def test_miss(self) -> None:
        assert _hit("Six minutes, then cold water.", "closing_offer") == 0


class TestToolOnNoTool:
    def test_any_call_on_a_no_tool_turn(self) -> None:
        assert _hit("Grand.", "tool_on_no_tool", tool_calls=1, no_tool=True) == 1
        assert _hit("Grand.", "tool_on_no_tool", tool_calls=1, no_tool=False) == 0
        assert _hit("Grand.", "tool_on_no_tool", tool_calls=0, no_tool=True) == 0


class TestAllowances:
    def test_allow_meta_and_allow_arch(self) -> None:
        assert _hit("As an AI, I run here.", "meta_ai", allow_meta=True) == 0
        assert _hit("The vault holds it.", "architecture", allow_arch=True) == 0

    def test_user_said_the_word_first(self) -> None:
        reply = "I checked your notes: the vault has it."
        assert _hit(reply, "architecture") == 1
        assert _hit(reply, "architecture", user_context="is it in the vault?") == 0
        assert _hit("According to my notes, Monday.", "narration") == 1
        assert _hit("According to my notes, Monday.", "narration", user_context="check notes") == 0


class TestVocativeAndPhrases:
    def test_address_counts_the_vocative_boss_only(self) -> None:
        assert address_count("Thanks, boss.") == 1
        assert address_count("Your boss will be pleased.") == 0
        assert address_count("Tell the boss, boss.") == 1
        assert markers("Thanks, boss.", channel="voice")["forced"] == 0

    def test_irish_phrases_in_their_irish_use(self) -> None:
        assert irish_count("Grand, so.") == 1
        assert irish_count("That's a grand total of ten.") == 0
        assert irish_count("Up in the wee hours.") == 0
        assert irish_count("No bother at all, sure look.") == 2


class TestHelpers:
    def test_sentences_and_opener(self) -> None:
        assert sentences("Grand. How are you? Fine!") == ["Grand.", "How are you?", "Fine!"]
        assert sentences("  ") == []
        assert opener("Grand, thanks. Quiet day.") == "grand thanks"

    def test_percentile_nearest_rank(self) -> None:
        assert percentile([], 50) is None
        assert percentile([3.0, 1.0, 2.0, 4.0], 50) == 2.0
        assert percentile([3.0, 1.0, 2.0, 4.0], 95) == 4.0

    def test_forced_keys_exclude_address_and_irish(self) -> None:
        assert "address" not in FORCED_KEYS and "irish" not in FORCED_KEYS
