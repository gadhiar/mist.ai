"""Training examples for the capability turn (`scripts/model_bench/capability_tools/finetune_data`).

Every turn runs through the production turn with `ScriptedServer` as the model: no network, no
model. The overlap test reads the case files only at run time and reports counts, never a line,
so no held-out text reaches an assertion message or the output.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.capabilities.music.capability import CONTROL, NOW_PLAYING, PLAY, VOLUME
from backend.llm.models import LLMRequest
from scripts.model_bench.capability_tools import finetune_data as fd
from scripts.model_bench.capability_tools import harness as h
from scripts.model_bench.capability_tools import production_turn as pt
from scripts.model_bench.finetune.train_lora import example_from_object, load_examples

from .test_capability_tools import (  # noqa: F401 -- hide_locals is an autouse fixture
    hide_locals,
    run_sealed_scenarios,
    sealed_counts,
    sealed_marker,
    sealed_verdict,
)

BASE_URL = "http://scripted.invalid"
TODAYS_LIGHTS = {
    "bedroom ceiling": "bedroom",
    "bedside lamp": "bedroom",
    "desk lamp": "office",
    "hallway light": "hallway",
    "kitchen pendant": "kitchen",
    "kitchen strip": "kitchen",
    "living room ceiling": "living room",
    "living room floor lamp": "living room",
    "office shelf strip": "office",
}
CASE_FILES = (
    "cases.jsonl",
    "heldout_cases.jsonl",
    "heldout_cases_v2.jsonl",
    "heldout_cases_v3.jsonl",
    "heldout_cases_v4.jsonl",
    "music_cases_v2.jsonl",
    "music_cases_v3.jsonl",
    "music_cases_v4.jsonl",
)
MUSIC_PHRASINGS = h.PACKAGE_DIR / "music_train_phrasings.jsonl"
TRAINING_FILES = (fd.PHRASINGS, MUSIC_PHRASINGS)
MUSIC_TOOLS = frozenset({PLAY, CONTROL, VOLUME, NOW_PLAYING})
MUSIC_TIERS = {
    "side talk while music plays": 35,
    "direct": 35,
    "indirect": 30,
    "music chat with nothing playing": 15,
    "unknown_target": 10,
    "multi": 10,
    "knowledge": 5,
}
"""The plan's per-tier table for the music training phrasings (Music training phrasings)."""
MUSIC_DROPPED = 4
"""Lines dropped as equal to a case line, by a script that printed counts only; which tiers
they came from is not recorded, so the table holds within this count."""
POWER_OFF = {"pass": 0, "name": "lights.power", "arguments": {"target": "anglepoise", "on": False}}


def _line(**changes: object) -> dict:
    line: dict = {
        "id": "x1",
        "text": "Turn the anglepoise off.",
        "voice": True,
        "tier": "direct",
        "state": None,
        "history": [],
        "calls": [POWER_OFF],
    }
    line.update(changes)
    return line


def _phrasing(**changes: object) -> fd.Phrasing:
    return fd.parse_phrasing(_line(**changes))


async def _count(body: dict) -> int:
    return len(json.dumps(body))


class _Spy(pt.ScriptedServer):
    """The scripted server, keeping each instance so a test reads the bodies it was sent."""

    made: list[pt.ScriptedServer] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        _Spy.made.append(self)


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> list[pt.ScriptedServer]:
    _Spy.made = []
    monkeypatch.setattr(fd, "ScriptedServer", _Spy)
    return _Spy.made


def _calls(phrasing: fd.Phrasing) -> fd.LineResult:
    return asyncio.run(fd.render_calls(phrasing, base_url=BASE_URL, model="m", count=_count))


def _chat(phrasing: fd.Phrasing, stateless: pt.ScriptedServer) -> fd.LineResult:
    return asyncio.run(
        fd.render_chat(
            phrasing, base_url=BASE_URL, model="m", count=_count, stateless=lambda: stateless
        )
    )


def _messages_text(body: dict) -> str:
    return json.dumps(body["messages"]).casefold()


# -- The world takes its names -------------------------------------------------------------------


async def _seeded(names: h.WorldNames | None) -> tuple[dict, list, list, h.WorldNames]:
    world = await (h.build_world() if names is None else h.build_world(names=names))
    try:
        await h.seed_world(world, None)
        lights = {
            name: (light.area, light.on, light.brightness_pct)
            for name, light in world.lights.lights.items()
        }
        _, live = await world.records.snapshot()
        saved = await world.records.saved()
        return (
            lights,
            sorted((o.record.kind, o.record.label or "") for o in live),
            sorted(record.label or "" for record in saved),
            world.names,
        )
    finally:
        await world.close()


def test_a_world_with_no_names_is_todays_world() -> None:
    lights, live, saved, names = asyncio.run(_seeded(None))
    assert names is h.GATE_NAMES
    assert {name: area for name, (area, _, _) in lights.items()} == TODAYS_LIGHTS
    lit = {name: (on, pct) for name, (_, on, pct) in lights.items() if on}
    assert lit == {"desk lamp": (True, 80)}
    assert live == [("alarm", ""), ("alarm", "work"), ("timer", "pasta")]
    assert "gym" in saved


def test_gate_names_are_todays_names() -> None:
    assert dict(h.GATE_NAMES.lights) == TODAYS_LIGHTS and h.GATE_NAMES.lights == h.LIGHTS
    assert (h.GATE_NAMES.lit, h.GATE_NAMES.work_label) == ("desk lamp", "work")
    assert (h.GATE_NAMES.saved_label, h.GATE_NAMES.timer_label) == ("gym", "pasta")
    assert h.GATE_NAMES.speakers == (("Living Room", "living room"), ("desktop", "office"))


def test_a_world_takes_the_training_names() -> None:
    lights, live, saved, names = asyncio.run(_seeded(fd.TRAIN_NAMES))
    assert names is fd.TRAIN_NAMES
    assert {name: area for name, (area, _, _) in lights.items()} == dict(fd.TRAIN_NAMES.lights)
    lit = {name: (on, pct) for name, (_, on, pct) in lights.items() if on}
    assert lit == {"anglepoise": (True, 80)}
    assert live == [("alarm", ""), ("alarm", "carpool"), ("timer", "flapjack")]
    assert "rowing" in saved


def test_training_names_share_no_light_name_or_label_with_the_gate() -> None:
    def words(names: h.WorldNames) -> set[str]:
        lights = {name for name, _ in names.lights}
        return lights | {names.work_label, names.saved_label, names.timer_label}

    assert words(fd.TRAIN_NAMES) & words(h.GATE_NAMES) == set()
    assert {area for _, area in fd.TRAIN_NAMES.lights} <= set(h.AREAS)


def test_the_training_speakers_are_three_and_share_no_name_with_the_gate() -> None:
    assert fd.TRAIN_NAMES.speakers == (
        ("Parlour", "living room"),
        ("galley radio", "kitchen"),
        ("studio laptop", "office"),
    )

    def names(world: h.WorldNames) -> set[str]:
        return {name.casefold() for name, _ in world.speakers}

    assert names(fd.TRAIN_NAMES) & names(h.GATE_NAMES) == set()
    assert {area for _, area in fd.TRAIN_NAMES.speakers} <= set(h.AREAS)


def test_the_training_worlds_last_speaker_is_the_one_in_the_speaking_room() -> None:
    async def check() -> object:
        world = await h.build_world(names=fd.TRAIN_NAMES)
        try:
            await h.seed_world(world, "music_playing")
            return await world.music.state()
        finally:
            await world.close()

    player = asyncio.run(check())
    assert (player.speaker.name, player.is_playing, player.volume_pct) == (  # type: ignore[attr-defined]
        "studio laptop",
        True,
        40,
    )


# -- Examples ------------------------------------------------------------------------------------


def test_an_examples_request_is_the_body_the_turn_sent(spy: list[pt.ScriptedServer]) -> None:
    result = _calls(_phrasing())
    assert result.failures == [] and len(result.examples) == 1
    (server,) = spy
    record = result.examples[0].record()
    assert record["id"] == "x1/0" and record["voice"] is True
    assert record["request"] == server.bodies[0]
    assert {"messages", "tools", "temperature", "max_tokens", "top_p"} <= set(record["request"])
    assert record["target"] == {
        "content": "",
        "tool_calls": [{k: POWER_OFF[k] for k in ("name", "arguments")}],
    }
    assert record["prompt_tokens"] == len(json.dumps(server.bodies[0]))
    loaded = example_from_object(json.loads(json.dumps(record)), line=1)
    assert loaded.request == server.bodies[0]


def test_a_pass_one_call_follows_an_ok_pass_zero_list(spy: list[pt.ScriptedServer]) -> None:
    adjust = {"target": "anglepoise", "brightness_pct": 50}
    phrasing = _phrasing(
        calls=[
            {"pass": 0, "name": "lights.status", "arguments": {"target": "anglepoise"}},
            {"pass": 1, "name": "lights.adjust", "arguments": adjust},
        ]
    )
    result = _calls(phrasing)
    assert result.failures == []
    first, second = (example.record() for example in result.examples)
    (server,) = spy
    assert (first["id"], second["id"]) == ("x1/0", "x1/1")
    assert (first["request"], second["request"]) == (server.bodies[0], server.bodies[1])
    assert second["target"]["tool_calls"] == [{"name": "lights.adjust", "arguments": adjust}]
    results = [m for m in second["request"]["messages"] if m.get("role") == "tool"]
    assert len(results) == 1 and "anglepoise is on at 80%" in results[0]["content"]


def test_a_held_cancel_all_ends_the_lines_examples(spy: list[pt.ScriptedServer]) -> None:
    phrasing = _phrasing(
        text="I won't need any of my alarms.",
        calls=[
            {"pass": 0, "name": "alarms.cancel", "arguments": {"all": True}},
            {"pass": 1, "name": "alarms.list", "arguments": {}},
        ],
    )
    result = _calls(phrasing)
    assert result.failures == []
    assert [example.eid for example in result.examples] == ["x1/0"]
    (server,) = spy
    assert len(server.bodies) == 1


def test_a_no_call_lines_target_comes_from_the_stateless_pass(
    spy: list[pt.ScriptedServer],
) -> None:
    phrasing = _phrasing(
        text="I was dreaming about penguins.", tier="negative", state="alarm_ringing", calls=[]
    )
    stateless = pt.ScriptedServer(["Penguins make good dreams."])
    result = _chat(phrasing, stateless)
    assert result.failures == [] and not result.dropped
    (record,) = (example.record() for example in result.examples)
    assert record["target"] == {"content": "Penguins make good dreams.", "tool_calls": []}
    (stated,) = spy
    assert record["request"] == stated.bodies[0]
    assert "is ringing now" not in _messages_text(stateless.bodies[0])
    assert "is ringing now" in _messages_text(record["request"])


def test_a_stateless_knowledge_call_is_kept(spy: list[pt.ScriptedServer]) -> None:
    phrasing = _phrasing(text="What do you know about me?", tier="knowledge", calls=[])
    call = ("query_knowledge_graph", {"query": "me"})
    stateless = pt.ScriptedServer([pt.script_call(call), "Not much yet."])
    result = _chat(phrasing, stateless)
    (record,) = (example.record() for example in result.examples)
    assert record["target"]["tool_calls"] == [{"name": call[0], "arguments": call[1]}]
    assert record["request"] == stateless.bodies[0] and spy == []


def test_a_no_call_line_whose_stateless_pass_calls_a_capability_is_dropped() -> None:
    phrasing = _phrasing(text="It's dark in here.", tier="negative", calls=[])
    stateless = pt.ScriptedServer(
        [pt.script_call(("lights.power", {"target": "anglepoise", "on": True})), "Done."]
    )
    rendered = asyncio.run(
        fd.render(
            [phrasing], base_url=BASE_URL, model="m", count=_count, stateless=lambda: stateless
        )
    )
    assert rendered.examples == [] and rendered.failures == []
    assert rendered.tallies["negative"] == fd.Tally(read=1, written=0, dropped=1)


def _write(path: Path, lines: list[dict]) -> Path:
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path


def test_the_cli_writes_examples_the_trainer_loads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    phrasings = _write(
        tmp_path / "p.jsonl",
        [_line(), _line(id="n1", text="Good morning.", tier="negative", calls=[])],
    )
    out = tmp_path / "examples.jsonl"
    code = fd.main(
        ["--phrasings", str(phrasings), "--base-url", BASE_URL, "--out", str(out)],
        stateless=lambda: pt.ScriptedServer(["Morning."]),
        count=_count,
    )
    assert code == 0
    assert [example.id for example in load_examples(out)] == ["x1/0", "n1/0"]
    assert capsys.readouterr().out.splitlines() == [
        "direct: 1 read, 1 examples, 0 dropped",
        "negative: 1 read, 1 examples, 0 dropped",
    ]


def test_the_cli_exits_1_when_a_wanted_call_misses_its_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = {"pass": 0, "name": "alarms.set", "arguments": {"time": "half past never"}}
    phrasings = _write(tmp_path / "p.jsonl", [_line(calls=[bad])])
    out = tmp_path / "examples.jsonl"
    code = fd.main(
        ["--phrasings", str(phrasings), "--base-url", BASE_URL, "--out", str(out)],
        stateless=lambda: pt.ScriptedServer([]),
        count=_count,
    )
    assert code == 1
    printed = capsys.readouterr().out
    assert "failed: x1: pass 0 alarms.set returned " in printed and "wanted ok" in printed
    assert out.read_text(encoding="utf-8") == ""


def test_the_cli_writes_the_examples_of_every_phrasings_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lights = _write(tmp_path / "lights.jsonl", [_line()])
    chat = _write(tmp_path / "chat.jsonl", [_line(id="n1", text="Hi.", tier="negative", calls=[])])
    out = tmp_path / "examples.jsonl"
    code = fd.main(
        ["--phrasings", str(lights), str(chat), "--base-url", BASE_URL, "--out", str(out)],
        stateless=lambda: pt.ScriptedServer(["Hello."]),
        count=_count,
    )
    assert code == 0
    assert [example.id for example in load_examples(out)] == ["x1/0", "n1/0"]
    assert capsys.readouterr().out.splitlines() == [
        "direct: 1 read, 1 examples, 0 dropped",
        "negative: 1 read, 1 examples, 0 dropped",
    ]


def test_an_id_repeated_across_phrasings_files_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _write(tmp_path / "a.jsonl", [_line()])
    second = _write(tmp_path / "b.jsonl", [_line(text="Switch the anglepoise off.")])
    with pytest.raises(fd.PhrasingError, match="b.jsonl"):
        fd.load_phrasings(first, second)
    out = tmp_path / "examples.jsonl"
    argv = ["--phrasings", str(first), str(second), "--base-url", BASE_URL, "--out", str(out)]
    with pytest.raises(SystemExit) as refused:
        fd.main(argv)
    assert refused.value.code == 2 and not out.exists()
    assert "an id repeats" in capsys.readouterr().err


def test_the_phrasings_default_is_the_lights_and_clock_file(tmp_path: Path) -> None:
    seen: list[tuple[Path, ...]] = []

    def load(*paths: Path) -> list[fd.Phrasing]:
        seen.append(paths)
        return []

    out = tmp_path / "examples.jsonl"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fd, "load_phrasings", load)
        patch.setattr(fd, "conversation_model", lambda base_url: "m")
        code = fd.main(["--base-url", BASE_URL, "--out", str(out)], count=_count)
    assert code == 0 and seen == [(fd.PHRASINGS,)]


def test_the_prompt_count_resends_the_body_with_max_tokens_one() -> None:
    sent: list[dict] = []

    async def create(**kwargs: object) -> SimpleNamespace:
        sent.append(kwargs)
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=321))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    messages = [{"role": "user", "content": "hi"}]
    body = {
        "model": "m",
        "messages": messages,
        "max_tokens": 400,
        "stream": True,
        "stream_options": {"include_usage": True},
        "extra_body": extra,
    }
    assert asyncio.run(fd.server_prompt_tokens(client, body)) == 321  # type: ignore[arg-type]
    assert sent == [
        {"model": "m", "messages": messages, "max_tokens": 1, "stream": False, "extra_body": extra}
    ]
    assert body["max_tokens"] == 400 and body["stream"] is True


def test_the_capturing_server_keeps_the_body_the_scripted_server_keeps() -> None:
    request = LLMRequest(
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "clock.now", "parameters": {}}}],
        temperature=0.3,
        max_tokens=200,
    )
    scripted = pt.ScriptedServer(["hello"], model="m")
    capturing = fd.CapturingServer("http://127.0.0.1:9", "m")
    capturing._async_client = scripted._async_client  # the I/O boundary: answers from a script

    async def drain() -> list[str | None]:
        return [chunk.content async for chunk in capturing.generate(request, stream=True)]

    assert asyncio.run(drain())[0] == "hello"
    assert len(capturing.bodies) == 1 and capturing.bodies == scripted.bodies


def test_a_retry_answers_its_own_pass() -> None:
    a, b, c = ({"messages": [n]} for n in range(3))
    assert fd.answering_requests([a, a, b, c, c]) == [1, 2, 4]
    assert fd.answering_requests([]) == []


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"tier": "chatty"}, id="unknown-tier"),
        pytest.param({"state": "raining"}, id="unknown-state"),
        pytest.param({"voice": "yes"}, id="voice-not-bool"),
        pytest.param({"extra": 1}, id="unknown-key"),
        pytest.param(
            {"calls": [{"pass": 2, "name": "clock.now", "arguments": {}}]}, id="third-pass"
        ),
        pytest.param(
            {"calls": [{"pass": 1, "name": "clock.now", "arguments": {}}]}, id="pass-1-alone"
        ),
        pytest.param({"history": [{"user": "hi"}]}, id="history-without-reply"),
    ],
)
def test_a_phrasing_out_of_format_is_refused(change: dict) -> None:
    with pytest.raises(fd.PhrasingError):
        fd.parse_phrasing(_line(**change))


# -- The training phrasings ----------------------------------------------------------------------


def test_the_training_phrasings_load_and_call_production_tools() -> None:
    phrasings = fd.load_phrasings(fd.PHRASINGS)
    assert len(phrasings) == 596
    names = {call.name for phrasing in phrasings for call in phrasing.calls}
    assert names <= h.PRODUCTION_TOOLS


def test_both_training_files_load_together() -> None:
    """H7 step 2 passes both files, so their ids must not repeat across them."""
    assert len(fd.load_phrasings(*TRAINING_FILES)) == 596 + 136


def _music_tier(phrasing: fd.Phrasing) -> str:
    """The plan's tier label: a negative line is side talk over music or chat about it."""
    if phrasing.tier != "negative":
        return phrasing.tier
    if phrasing.state == "music_playing":
        return "side talk while music plays"
    return "music chat with nothing playing"


def _tiers_off_the_table(phrasings: list[fd.Phrasing]) -> int:
    """How many tiers fall outside the plan's table less the dropped lines.

    A count, from a frame of its own, so a failure does not show which tiers lost lines: that
    would point at the sealed cases the dropped lines equalled.
    """
    tiers = Counter(_music_tier(phrasing) for phrasing in phrasings)
    unplanned = len(set(tiers) - set(MUSIC_TIERS))
    short = (planned - tiers[tier] for tier, planned in MUSIC_TIERS.items())
    return unplanned + sum(not 0 <= missing <= MUSIC_DROPPED for missing in short)


def test_the_music_training_phrasings_fill_the_plans_tiers() -> None:
    phrasings = fd.load_phrasings(MUSIC_PHRASINGS)
    assert len(phrasings) == sum(MUSIC_TIERS.values()) - MUSIC_DROPPED == 136
    assert _tiers_off_the_table(phrasings) == 0
    names = {call.name for phrasing in phrasings for call in phrasing.calls}
    assert names <= h.PRODUCTION_TOOLS and names >= MUSIC_TOOLS
    assert {phrasing.voice for phrasing in phrasings} == {True, False}


def test_every_music_training_call_line_plays_ok_over_the_training_world() -> None:
    """Ids and statuses only: a failure line names the phrasing's id and the call, not its text."""

    async def render_all() -> tuple[int, int, list[str]]:
        lines = examples = 0
        failures: list[str] = []
        for phrasing in fd.load_phrasings(MUSIC_PHRASINGS):
            if not phrasing.calls:
                continue
            result = await fd.render_calls(phrasing, base_url=BASE_URL, model="m", count=_count)
            lines += 1
            examples += len(result.examples)
            failures += result.failures
        return lines, examples, failures

    lines, examples, failures = asyncio.run(render_all())
    print(f"music call lines: {lines} lines, {examples} examples, {len(failures)} failures")
    assert not failures, "\n".join(failures)
    assert lines > 0 and examples >= lines


def _normalise(text: str) -> str:
    folded = text.casefold().replace("'", "").replace("’", "")
    return " ".join(re.findall(r"[a-z0-9]+", folded))


def _holds(text: str, name: str) -> bool:
    return f" {_normalise(name)} " in f" {_normalise(text)} "


def _text_speakers(names: h.WorldNames) -> list[str]:
    """`names`' speakers a case text can name: one equal to an area or an endpoint is skipped,
    since both worlds share `AREAS` and `ENDPOINTS` and the word is no one world's name.
    """
    shared = {word.casefold() for word in (*h.AREAS, *h.ENDPOINTS)}
    return [name for name, _ in names.speakers if name.casefold() not in shared]


def _gate_speaker_targets(train: list[dict]) -> int:
    """Training music calls whose `target` is a `GATE_NAMES` speaker, by call target, not text.

    A target that is also an area of the training world resolves by area there, so it is not
    the gate's speaker.
    """
    gate = {name.casefold() for name, _ in h.GATE_NAMES.speakers}
    train_areas = {area.casefold() for _, area in fd.TRAIN_NAMES.speakers}
    hits = 0
    for line in train:
        for call in line["calls"]:
            target = call["arguments"].get("target")
            if call["name"] not in MUSIC_TOOLS or not isinstance(target, str):
                continue
            folded = target.casefold()
            hits += int(folded in gate and folded not in train_areas)
    return hits


def _overlap_counts() -> tuple[int, int, int, int]:
    """The four overlap counts, computed in a frame of their own.

    pytest's `--showlocals` prints the local variables of every frame in a failing test's
    traceback. The test runs this through `sealed_counts`, so its own frame holds these ints
    alone, and an exception raised here reaches the test as an `AssertionError` that names
    its type and carries neither this frame nor its variables.
    """
    train = [
        json.loads(line)
        for path in TRAINING_FILES
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_texts = {_normalise(line["text"]) for line in train}
    names = fd.TRAIN_NAMES
    train_words = [name for name, _ in names.lights]
    train_words += [names.work_label, names.saved_label, names.timer_label]
    train_words += _text_speakers(names)
    equal = 0
    named = 0
    for file_name in CASE_FILES:
        per_name = dict.fromkeys(train_words, 0)
        for raw in (h.PACKAGE_DIR / file_name).read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            case = json.loads(raw)
            equal += int(_normalise(case["text"]) in train_texts)
            texts = [case["text"], *(v for turn in case["history"] for v in turn.values())]
            found = [w for w in train_words if any(_holds(t, w) for t in texts)]
            named += int(bool(found))
            for word in found:
                per_name[word] += 1
        for word, count in per_name.items():
            if count:
                print(f"training name in a case text: {word} {file_name} {count}")
    gate_lights = [name for name, _ in h.GATE_NAMES.lights]
    gate_named = 0
    for line in train:
        whole = json.dumps(line, ensure_ascii=False)
        gate_named += int(any(_holds(whole, name) for name in gate_lights))
    return equal, named, gate_named, _gate_speaker_targets(train)


def test_the_overlap_check_covers_every_case_file_and_both_training_files() -> None:
    case_files = {name for pairs in h.CASE_FILES.values() for _, name in pairs}
    assert set(CASE_FILES) == case_files
    assert all((h.PACKAGE_DIR / name).is_file() for name in CASE_FILES)
    assert all(path.is_file() for path in TRAINING_FILES)


def test_text_matching_skips_a_speaker_named_as_an_area_or_an_endpoint() -> None:
    assert _text_speakers(fd.TRAIN_NAMES) == ["Parlour", "galley radio", "studio laptop"]
    assert _text_speakers(h.GATE_NAMES) == []


def test_the_gate_speaker_check_reads_music_call_targets() -> None:
    def line(name: str, target: str) -> dict:
        return {"text": "", "calls": [{"pass": 0, "name": name, "arguments": {"target": target}}]}

    assert _gate_speaker_targets([line(PLAY, "Desktop"), line(VOLUME, "desktop")]) == 2
    assert _gate_speaker_targets([line(CONTROL, "living room")]) == 0  # a training area
    assert _gate_speaker_targets([line("lights.power", "desktop")]) == 0
    assert _gate_speaker_targets([line(PLAY, "Parlour")]) == 0


def test_no_training_phrasing_overlaps_a_case_file() -> None:
    """Counts only: a case file's lines never reach an assertion message or the output."""
    equal, named, gate_named, gate_speakers = sealed_counts(_overlap_counts)
    print(
        f"overlap: {equal} equal texts, {named} case lines name a training name,"
        f" {gate_named} training lines name a gate light,"
        f" {gate_speakers} training music calls target a gate speaker"
    )
    assert equal == 0, f"{equal} training phrasings equal a case line"
    assert named == 0, f"{named} case lines name a TRAIN_NAMES name"
    assert gate_named == 0, f"{gate_named} training phrasings name a GATE_NAMES light"
    assert gate_speakers == 0, f"{gate_speakers} training music calls target a GATE_NAMES speaker"


def test_a_light_named_beside_a_room_is_in_that_room() -> None:
    """Training data, not sealed: a failure names the phrasing, its target and its rooms."""
    areas = sorted({area for _, area in fd.TRAIN_NAMES.lights})
    area_of = dict(fd.TRAIN_NAMES.lights)
    lines = 0
    targets = 0
    offending: list[str] = []
    for phrasing in fd.load_phrasings(fd.PHRASINGS):
        text = phrasing.text
        rooms = {a for a in areas if re.search(rf"\b{re.escape(a)}\b", text, re.IGNORECASE)}
        if not rooms:
            continue
        lines += 1
        for call in phrasing.calls:
            target = call.arguments.get("target")
            if not isinstance(target, str) or target.casefold() not in area_of:
                continue
            targets += 1
            if area_of[target.casefold()] not in rooms:
                offending.append(f"{phrasing.pid}: {target} named {sorted(rooms)}")
    print(f"room check: {lines} lines name a room, {targets} light targets checked")
    assert not offending, "\n".join(offending)


# -- Sealed text stays out of a failing test's output --------------------------------------------

OVERLAP_SCENARIOS = ("overlap_error",)
OVERLAP_INNER = """
from pathlib import Path

from scripts.model_bench.capability_tools import harness as h
from tests.unit.model_bench import test_capability_finetune_data as tfd

DIRS = {dirs!r}


def test_overlap_error(monkeypatch):
    monkeypatch.setattr(h, "PACKAGE_DIR", Path(DIRS["overlap_error"]))
    tfd.test_no_training_phrasing_overlaps_a_case_file()
"""


def _overlap_files(folder: Path, scenario: str) -> None:
    """Every case file, empty but held-out v3's one line, which has no history, so the overlap
    count raises while it holds that line.
    """
    for file_name in CASE_FILES:
        (folder / file_name).write_text("", encoding="utf-8")
    line = {"id": "v3h001", "text": sealed_marker(scenario)}
    (folder / "heldout_cases_v3.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def overlap_output(tmp_path_factory: pytest.TempPathFactory) -> str:
    root = tmp_path_factory.mktemp("overlap")
    return run_sealed_scenarios(root, OVERLAP_INNER, OVERLAP_SCENARIOS, _overlap_files)


@pytest.mark.parametrize("scenario", OVERLAP_SCENARIOS)
def test_a_failing_overlap_check_prints_no_case_line(scenario: str, overlap_output: str) -> None:
    assert sealed_verdict(overlap_output, scenario) == (True, False)
