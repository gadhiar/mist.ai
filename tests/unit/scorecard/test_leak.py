"""The leak check over played segment text (plan Design item 5, line B10).

A hit is `voiced` when it survives what the engine speaks and `stripped` otherwise; only voiced
hits count against B10. The fixtures are synthetic replies.
"""

import ast
from pathlib import Path

import pytest

from backend.scorecard.leak import ENGINE_SPEECH, LeakHit, leak_hits, spoken_text
from backend.sentence_detector import find_clause_boundary

TOOL_NAMES = ("lights.power", "lights.adjust", "music.play", "music.control", "music.volume")
POCKET = "pocket-clone"
RAW_ENGINE = "engine-not-in-table"
LEAK_PY = Path(__file__).resolve().parents[3] / "backend" / "scorecard" / "leak.py"


def _rules(hits: tuple[LeakHit, ...]) -> set[tuple[str, str]]:
    return {(hit.category, hit.rule) for hit in hits}


@pytest.mark.parametrize(
    ("text", "category", "rule"),
    [
        pytest.param("**Sure**, the lights are on.", "markdown", "emphasis", id="emphasis-bold"),
        pytest.param("That is _really_ late.", "markdown", "emphasis", id="emphasis-underscore"),
        pytest.param("## Weather today\nSunny.", "markdown", "heading", id="heading"),
        pytest.param("You need:\n- milk\n- eggs", "markdown", "bullet", id="bullet"),
        pytest.param(
            "See [the guide](https://example.com/a) first.", "markdown", "link", id="link"
        ),
        pytest.param("| day | high |\n|---|---|\n| Mon | 12 |", "markdown", "table", id="table"),
        pytest.param("Run `ls` in the folder.", "markdown", "backticks", id="backticks"),
        pytest.param("It returns { value } to you.", "code", "braces", id="braces"),
        pytest.param("def greet(name):\n    return name", "code", "def", id="def"),
        pytest.param("Map it with x => x + 1 and go.", "code", "arrow", id="arrow"),
        pytest.param("Then print(total);", "code", "statement", id="statement-semicolon"),
        pytest.param("Set x = 1; then go.", "code", "statement", id="statement-assignment"),
        pytest.param("Call foo(); now.", "code", "statement", id="statement-call"),
        pytest.param("return x;", "code", "statement", id="statement-return"),
        pytest.param("It ends:\nreturn x;", "code", "statement", id="statement-return-line"),
        pytest.param("Write let y = 2; first.", "code", "statement", id="statement-let"),
        pytest.param("Use const limit = 5;", "code", "statement", id="statement-const"),
        pytest.param("Add if (a) { count += 1; } here.", "code", "statement", id="statement-block"),
        pytest.param("<tool_call>lights</tool_call>", "tool_syntax", "tool_tag", id="tool-tag"),
        pytest.param(
            '{"name": "lights.power", "arguments": {"target": "kitchen"}}',
            "tool_syntax",
            "json_name",
            id="tool-json",
        ),
        pytest.param('"name": "music.play"', "tool_syntax", "json_name", id="json-fragment"),
        pytest.param("I used lights.power for that.", "tool_syntax", "tool_name", id="tool-name"),
        pytest.param("I will call the lights tool now.", "planning", "i_will_call", id="i-will"),
        pytest.param("I'll call the music tool.", "planning", "i_will_call", id="i-will-short"),
        pytest.param("Let me check the forecast.", "planning", "let_me_check", id="let-me-check"),
        pytest.param("Step 1: open the app.", "planning", "step_number", id="step-1"),
        pytest.param("<think>he wants lights</think>On.", "planning", "think_tag", id="think"),
    ],
)
def test_flags_each_category(text: str, category: str, rule: str) -> None:
    hits = leak_hits(text, engine=RAW_ENGINE, tool_names=TOOL_NAMES)

    assert (category, rule) in _rules(hits)


NEGATIVES = [
    "It's 7:30 in the morning.",
    "Your alarm is set for 6:45 tomorrow.",
    "The meeting starts at 10:15 pm.",
    "It is 22 degrees outside, with a high of 25.",
    "That comes to 3.5 percent.",
    "About 1,200 people live there.",
    "The kitchen lights are on.",
    "I turned the bedroom lights off.",
    "Playing some jazz now.",
    "Paused.",
    "Volume 40 percent.",
    "The first step is to preheat the oven.",
    "Take it one step at a time.",
    "Watch your step on the stairs.",
    "Step outside and you will see it.",
    "Would you like me to set a timer?",
    "Do you want the lights dimmer?",
    "Should I play the next track?",
    "What would you like for dinner?",
    "Sure, which room?",
    "Good morning, Raj.",
    "It will rain after 3 this afternoon.",
    "Your timer has 4 minutes left.",
    "That is 12 times 4, so 48.",
    "The train leaves at 8:05 and arrives at 9:40.",
    "Two plus two is four.",
    "The lights. Power is back on in the hall.",
    "I can help with that.",
    "The well-known answer is yes.",
    "It costs 4.99 a month.",
    "You have 3 reminders today: rent, gym and dinner.",
    "Dinner is at half past six.",
    "That song is by the Beatles.",
    "The default setting is fine.",
    "Sunrise is at 6:12, sunset at 18:40.",
    "Yes, it is.",
    "No problem.",
    "That's about 2.5 kilometres away.",
    "I don't know that one, sorry.",
    "Is there anything else?",
]


def test_there_are_forty_negative_fixtures() -> None:
    assert len(NEGATIVES) == 40
    assert len(set(NEGATIVES)) == 40


@pytest.mark.parametrize("engine", [POCKET, RAW_ENGINE])
@pytest.mark.parametrize("text", NEGATIVES)
def test_plain_spoken_replies_pass(text: str, engine: str) -> None:
    assert leak_hits(text, engine=engine, tool_names=TOOL_NAMES) == ()


PROSE_SEMICOLONS = [
    "The answer is simple, it is clear; we can go now.",
    "Paris is lovely in spring; the crowds are smaller.",
    "I set it for 7:30; you can change it later.",
    "Let me see; the train leaves at 8.",
    "I will return tomorrow; see you then.",
    "Hmm, let me think; it is about 40 minutes away.",
]


@pytest.mark.parametrize("engine", [POCKET, RAW_ENGINE])
@pytest.mark.parametrize("text", PROSE_SEMICOLONS)
def test_prose_clauses_joined_by_a_semicolon_pass(text: str, engine: str) -> None:
    assert leak_hits(text, engine=engine, tool_names=TOOL_NAMES) == ()


@pytest.mark.parametrize("engine", [POCKET, RAW_ENGINE])
@pytest.mark.parametrize("text", PROSE_SEMICOLONS)
def test_first_segment_cut_at_a_semicolon_passes(text: str, engine: str) -> None:
    # The first TTS segment is cut at a clause boundary, so a played segment can end in `;`.
    cut = find_clause_boundary(text, min_chars=text.index(";"))
    assert cut is not None
    segment = text[:cut]
    assert segment.endswith(";")

    assert leak_hits(segment, engine=engine, tool_names=TOOL_NAMES) == ()


def test_emphasis_is_stripped_under_pocket_tts() -> None:
    hits = leak_hits("That is **really** late.", engine=POCKET, tool_names=TOOL_NAMES)

    assert [(h.category, h.rule, h.exposure) for h in hits] == [
        ("markdown", "emphasis", "stripped")
    ]


def test_emphasis_is_voiced_under_an_engine_not_in_the_table() -> None:
    hits = leak_hits("That is **really** late.", engine=RAW_ENGINE, tool_names=TOOL_NAMES)

    assert [(h.category, h.rule, h.exposure) for h in hits] == [("markdown", "emphasis", "voiced")]


@pytest.mark.parametrize("engine", [POCKET, RAW_ENGINE])
def test_tool_call_json_is_voiced_under_every_engine(engine: str) -> None:
    text = 'Done. {"name": "lights.power", "arguments": {"target": "kitchen", "on": true}}'

    hits = leak_hits(text, engine=engine, tool_names=TOOL_NAMES)

    assert [(h.category, h.rule, h.exposure) for h in hits] == [
        ("tool_syntax", "json_name", "voiced")
    ]
    assert hits[0].text.startswith('{"name"')


@pytest.mark.parametrize(
    ("text", "exposure"),
    [
        pytest.param("See [the guide](https://example.com/a).", "stripped", id="link"),
        pytest.param("## Weather today\nSunny.", "stripped", id="heading"),
        pytest.param("Run `ls` now.", "stripped", id="backticks"),
        pytest.param("<tool_call>x</tool_call>", "voiced", id="tool-tag"),
        pytest.param("Let me check that.", "voiced", id="planning"),
        pytest.param("It returns { value } to you.", "voiced", id="braces"),
    ],
)
def test_pocket_exposure_follows_what_it_speaks(text: str, exposure: str) -> None:
    hits = leak_hits(text, engine=POCKET, tool_names=TOOL_NAMES)

    assert hits
    assert {hit.exposure for hit in hits} == {exposure}


def test_hits_keep_their_span_in_the_raw_text() -> None:
    text = "Okay. I used music.play for that."

    (hit,) = leak_hits(text, engine=RAW_ENGINE, tool_names=TOOL_NAMES)

    assert text[hit.start : hit.end] == "music.play" == hit.text


def test_tool_names_come_from_the_caller() -> None:
    text = "I used timers.start for that."

    assert leak_hits(text, engine=RAW_ENGINE, tool_names=TOOL_NAMES) == ()
    assert _rules(leak_hits(text, engine=RAW_ENGINE, tool_names=("timers.start",))) == {
        ("tool_syntax", "tool_name")
    }


def test_engine_not_in_table_speaks_raw_text() -> None:
    assert spoken_text("**a** [b](http://c)", RAW_ENGINE) == "**a** [b](http://c)"


def test_pocket_speaks_speakable_text_without_tags() -> None:
    assert spoken_text("**Hi** [laugh] there", POCKET) == "Hi there"


def test_engine_table_key_matches_the_pocket_adapter() -> None:
    from backend.realtime.engines.pocket_tts import ENGINE_ID

    assert set(ENGINE_SPEECH) == {ENGINE_ID}


def test_leak_imports_only_speakable_text_from_the_realtime_package() -> None:
    tree = ast.parse(LEAK_PY.read_text(encoding="utf-8"))
    realtime_imports = [
        (node.module, tuple(alias.name for alias in node.names))
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.startswith("backend.realtime")
    ] + [
        (alias.name, ())
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name.startswith("backend.realtime")
    ]

    assert realtime_imports == [("backend.realtime.engines.audio", ("speakable_text",))]
