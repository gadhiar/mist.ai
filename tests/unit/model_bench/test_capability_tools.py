"""The committed capability tool-call eval harness (`scripts/model_bench/capability_tools`).

Every test runs a production turn over the fixture world, against the scripted server: no
network, no model.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from backend.capabilities.music.players import PlayerState, Speaker
from backend.chat.context_tag import CONTEXT_OPEN
from backend.chat.conversation_handler import KNOWLEDGE_TOOL_SCHEMAS, clock_part
from scripts.model_bench.capability_tools import harness as h
from scripts.model_bench.capability_tools import production_turn as pt

PACKAGE = Path(h.__file__).parent
REPO_ROOT = Path(__file__).resolve().parents[3]
GOOD_LINE = {
    "id": "x1",
    "text": "Give me a ten minute heads-up.",
    "tier": "indirect",
    "state": None,
    "history": [],
    "voice": True,
    "expect": [{"kind": "alarm_in", "minutes": 10}],
}


def _line(**changes: object) -> dict:
    line = json.loads(json.dumps(GOOD_LINE))
    line.update(changes)
    return line


def _authored() -> dict[str, h.Case]:
    return {case.cid: case for case in h.load_named("authored")}


def _flow(case: h.Case, replies: list[object], *, discovery: bool = False) -> h.Run:
    server = pt.ScriptedServer(replies)
    run = asyncio.run(h.run_case(server, case, arm="test", discovery=discovery))
    assert server.replies == [], "every scripted reply is used"
    return h.score(run, case, discovery=discovery)


def _call(*pairs: tuple[str, object], text: str | None = None) -> dict:
    return pt.script_call(*pairs, text=text)


# -- Case files and the loader -------------------------------------------------------------------


def test_the_authored_file_holds_h1s_146_cases() -> None:
    cases = h.load_named("authored")
    tiers: dict[str, int] = {}
    for case in cases:
        tiers[case.tier] = tiers.get(case.tier, 0) + 1
    assert len({case.cid for case in cases}) == len(cases) == 146
    assert tiers == {
        "direct": 47,
        "indirect": 38,
        "multi": 4,
        "negative": 25,
        "knowledge": 10,
        "unsupported": 12,
        "unknown": 6,
        "invalid": 4,
    }
    assert {c.cid for c in cases if c.fail} == {"t01", "a01", "l01", "l05", "l13", "l15"}
    assert {c.cid for c in cases if c.escalates} == {"t09", "t21", "a10", "a19"}
    assert all(c.voice for c in cases)


@pytest.mark.parametrize("name", ["heldout", "heldout-v2"])
def test_every_heldout_line_passes_the_loader(name: str) -> None:
    path = PACKAGE / h.CASE_FILES[name]
    if not path.exists():
        pytest.skip(f"{path.name} is not committed yet")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    cases = h.load_named(name)
    assert len(cases) == len(lines)
    for line in lines:
        h.parse_case(json.loads(line), name)


def test_the_cases_flag_names_the_package_files() -> None:
    assert {
        "authored": "cases.jsonl",
        "heldout": "heldout_cases.jsonl",
        "heldout-v2": "heldout_cases_v2.jsonl",
        "heldout-v3": "heldout_cases_v3.jsonl",
        "heldout-v4": "heldout_cases_v4.jsonl",
    } == h.CASE_FILES
    assert len(h.load_named("heldout")) == 201


@pytest.mark.parametrize("name", ["heldout-v3", "heldout-v4"])
def test_each_blind_heldout_set_loads_252_cases(name: str) -> None:
    # v3 and v4 are blind: nobody reads their lines before the gate has run, so this asserts
    # counts only and never compares or prints a line.
    cases = h.load_named(name)
    assert len(cases) == 252
    assert len({case.cid for case in cases}) == 252


MUSIC_FILES = ("music_cases_v2.jsonl", "music_cases_v3.jsonl", "music_cases_v4.jsonl")
# The music held-out author's mix, for each file (T16).
MUSIC_TIERS = {
    "direct": 19,
    "indirect": 15,
    "multi": 4,
    "negative": 14,
    "knowledge": 4,
    "unknown_target": 4,
}


def _rows(file_name: str) -> list[dict]:
    raw = (PACKAGE / file_name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in raw if line.strip()]


@pytest.mark.parametrize("file_name", MUSIC_FILES)
def test_each_music_file_holds_60_lines_in_the_authors_mix(file_name: str) -> None:
    # v3 and v4 are blind until the gate has run: every value asserted here is a count or an
    # id, so a failure prints no line's text.
    rows = _rows(file_name)
    prefix = f"m{file_name.removesuffix('.jsonl')[-1]}h"
    ids = [row["id"] for row in rows]
    count, distinct = len(ids), len(set(ids))
    assert (count, distinct) == (60, 60)
    assert [cid for cid in ids if not cid.startswith(prefix)] == []
    tiers: dict[str, int] = {}
    for row in rows:
        tiers[row["tier"]] = tiers.get(row["tier"], 0) + 1
    assert tiers == MUSIC_TIERS
    failing = sum(1 for row in rows if row.get("fail") is True)
    chat_while_playing = sum(
        1 for row in rows if row["tier"] == "negative" and row["state"] == "music_playing"
    )
    assert (failing, chat_while_playing) == (6, 7)


DATE_FILES = {
    "authored": "cases.jsonl",
    "heldout": "heldout_cases.jsonl",
    "heldout-v2": "heldout_cases_v2.jsonl",
    "heldout-v3": "heldout_cases_v3.jsonl",
    "heldout-v4": "heldout_cases_v4.jsonl",
}


def test_the_date_only_list_names_clock_lines_of_each_set() -> None:
    listed = json.loads((PACKAGE / "date_only_cases.json").read_text(encoding="utf-8"))
    assert set(listed) == set(DATE_FILES)
    assert {name: listed[name] for name in ("authored", "heldout", "heldout-v2")} == {
        "authored": ["c03", "c04"],
        "heldout": [],
        "heldout-v2": ["v2h106", "v2h204", "v2h213", "v2h245"],
    }
    for source, file_name in DATE_FILES.items():
        # Ids only: v3's and v4's lines are read by code and never shown.
        clock = {
            row["id"]
            for row in _rows(file_name)
            if any(item.get("kind") == "clock" for item in row["expect"])
        }
        assert [cid for cid in listed[source] if cid not in clock] == [], source


def test_the_gate_runs_on_heldout_v3() -> None:
    # v4 stays sealed for one retrain, so the gate is v3's.
    assert h.GATE_ARM == "heldout-v3"


@pytest.mark.parametrize("value", ["other", "cases.jsonl", "heldout_cases.jsonl", "/tmp/x.jsonl"])
def test_any_other_cases_value_is_refused(value: str, tmp_path: Path) -> None:
    argv = ["--base-url", "http://127.0.0.1:9", "--cases", value, "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit) as exc:
        h.main(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "line",
    [
        _line(extra=1),
        _line(tier="sideways"),
        _line(state="kettle_boiling"),
        _line(expect=[{"kind": "teleport"}]),
        _line(expect={"kind": "alarm_in", "minutes": 10}),
        _line(expect=[{"kind": "alarm_in"}]),
        _line(expect=[{"kind": "alarm_in", "minutes": 10, "label": "x"}]),
        _line(expect=[{"kind": "alarm_set", "time": "7am"}]),
        _line(expect=[]),
        _line(fail="yes"),
        _line(allow=["no.such_tool"]),
    ],
    ids=[
        "unknown key",
        "unknown tier",
        "unknown state",
        "unknown kind",
        "expect not a list",
        "missing required key",
        "unexpected kind key",
        "bad time",
        "empty expect on a direct tier",
        "fail not a bool",
        "allow names no tool",
    ],
)
def test_the_loader_refuses_a_line_not_in_the_format(line: dict) -> None:
    with pytest.raises(h.CaseError):
        h.parse_case(line, "heldout")


def test_the_loader_maps_actions_answer_to_confirmation_decide() -> None:
    case = h.parse_case(
        _line(
            id="x2",
            text="Yes, please.",
            tier="direct",
            state="question_waiting",
            expect=[{"kind": "answer", "approve": True}],
            allow=["actions.answer"],
        ),
        "heldout",
    )
    assert case.wants[0].names == frozenset({"confirmation.decide"})
    assert case.allow == frozenset({"confirmation.decide"})
    refused = h.parse_case(
        _line(id="x3", tier="invalid", expect=[{"kind": "refused", "tool": "actions.answer"}]),
        "heldout",
    )
    assert refused.wants[0].names == frozenset({"confirmation.decide"})


def test_a_kind_added_to_the_table_alone_is_matched(monkeypatch: pytest.MonkeyPatch) -> None:
    def build(item: dict, _tier: str) -> tuple[h.Want, bool]:
        wanted = item["level"]
        return h.Want((("lights.adjust", lambda r: r.get("brightness_pct") == wanted),)), False

    kinds = dict(h.KINDS)
    kinds["glow"] = h.Kind(required=frozenset({"level"}), optional=frozenset(), build=build)
    monkeypatch.setattr(h, "KINDS", kinds)
    case = h.parse_case(
        _line(
            id="x4", text="Glow at forty.", tier="direct", expect=[{"kind": "glow", "level": 40}]
        ),
        "heldout",
    )
    run = _flow(
        case,
        [_call(("lights.adjust", {"target": "desk lamp", "brightness_pct": 40})), "Done."],
    )
    assert run.selected is True and run.args_ok is True


# -- The host, the world and the prompt ----------------------------------------------------------


def test_the_host_serves_the_production_tools_on_its_surface() -> None:
    async def check() -> None:
        world = await h.build_world()
        try:
            surface = world.host.tool_surface()
            names = {tool["function"]["name"] for tool in surface.schemas}
            assert {
                "clock.now",
                "alarms.set",
                "timers.start",
                "lights.power",
                "music.play",
            } <= names
            assert "confirmation.decide" in names and surface.index is None
        finally:
            await world.close()

    asyncio.run(check())


GATE_PLAY_TARGET = (
    'A speaker or room by name, only when the user names one: "desktop", "Living Room". Leave'
    " out for the music playing now, or the room the user is speaking from."
)


def test_the_world_serves_the_frozen_music_tools() -> None:
    async def check() -> dict[str, dict]:
        world = await h.build_world()
        try:
            surface = world.host.tool_surface()
            return {
                tool["function"]["name"]: tool["function"]
                for tool in surface.schemas
                if tool["function"]["name"].startswith("music.")
            }
        finally:
            await world.close()

    music = asyncio.run(check())
    assert list(music) == ["music.play", "music.control", "music.volume", "music.now_playing"]
    play = music["music.play"]["parameters"]["properties"]
    assert play["target"]["description"] == GATE_PLAY_TARGET
    assert "device" not in play
    assert music["music.volume"]["description"] == (
        "Set the music volume to a level, or turn it up or down."
    )
    assert music["music.now_playing"]["description"] == (
        "Report what music is playing now and where, or that nothing is."
    )


def test_the_gate_worlds_players_are_its_two_speakers() -> None:
    players = h.FixturePlayers(h.GATE_NAMES)
    assert h.GATE_NAMES.speakers == (("Living Room", "living room"), ("desktop", "office"))
    assert players.speakers() == (
        Speaker("Living Room", "living room"),
        Speaker("desktop", "office"),
    )
    assert h.MUSIC_DEVICE == "desktop"


def _music_after_seed(state: str | None) -> tuple[PlayerState | None, str, str]:
    async def check() -> tuple[PlayerState | None, str, str]:
        world = await h.build_world()
        try:
            await h.seed_world(world, state)
            now = await world.call("music.now_playing", {})
            return await world.music.state(), now, world.host.turn_context(h.SESSION) or ""
        finally:
            await world.close()

    return asyncio.run(check())


def test_with_no_state_the_music_is_paused_at_40_with_nothing_loaded() -> None:
    player, now, active = _music_after_seed(None)
    assert player == PlayerState(
        speaker=Speaker("desktop", "office"),
        is_playing=False,
        item=None,
        volume_pct=40,
        progress_ms=0,
    )
    assert json.loads(now)["summary"] == "Nothing is playing."
    assert "music" not in active.casefold() and "playing" not in active.casefold()


def test_music_playing_plays_a_fixture_track_on_that_speaker_at_40() -> None:
    assert "music_playing" in h.STATES
    player, now, active = _music_after_seed("music_playing")
    assert player is not None and player.item is not None
    assert (player.speaker, player.is_playing, player.volume_pct) == (
        Speaker("desktop", "office"),
        True,
        40,
    )
    assert json.loads(now)["status"] == "ok"
    assert json.loads(now)["summary"].startswith("Playing ")
    # Music adds no turn context: the model learns that music plays only by asking.
    assert "music" not in active.casefold() and "playing" not in active.casefold()


def test_a_world_plays_skips_and_turns_down_on_its_players() -> None:
    async def check() -> tuple[list[str], PlayerState | None]:
        world = await h.build_world()
        try:
            await h.seed_world(world, None)
            statuses = []
            for name, args in (
                ("music.play", {"query": "so what", "target": "the living room"}),
                ("music.control", {"action": "next"}),
                ("music.volume", {"change": "down"}),
            ):
                statuses.append(json.loads(await world.call(name, args))["status"])
            return statuses, await world.music.state()
        finally:
            await world.close()

    statuses, player = asyncio.run(check())
    assert statuses == ["ok", "ok", "ok"]
    assert player is not None
    assert (player.speaker.name, player.is_playing, player.volume_pct) == ("Living Room", True, 30)


def test_the_seeded_question_is_answered_from_the_case_turn() -> None:
    async def check() -> str:
        world = await h.build_world()
        try:
            await h.seed_world(world, "question_waiting")
            return await world.call("confirmation.decide", {"approve": True})
        finally:
            await world.close()

    assert json.loads(asyncio.run(check()))["status"] == "ok"


def test_a_decide_in_the_turn_that_held_the_call_is_refused() -> None:
    async def check() -> tuple[str, str]:
        world = await h.build_world()
        try:
            await h.seed_world(world, None)
            held = await world.call(h.ALARMS_CANCEL, {"all": True})
            return held, await world.call("confirmation.decide", {"approve": True})
        finally:
            await world.close()

    held, decided = asyncio.run(check())
    assert json.loads(held)["status"] == "pending_confirmation"
    assert json.loads(decided)["status"] == "invalid_args"


def test_one_world_every_tool_reads_and_changes() -> None:
    case = h.parse_case(
        _line(
            id="x5",
            text="Tea timer.",
            tier="direct",
            expect=[{"kind": "timer_start", "seconds": 180}],
        ),
        "heldout",
    )
    run = _flow(
        case,
        [
            _call(("timers.start", {"minutes": 3, "label": "tea"})),
            _call(("timers.list", {})),
            _call(("timers.cancel", {"label": "tea"})),
            "Done.",
        ],
    )
    statuses = [call["status"] for call in run.calls]
    assert statuses == ["ok", "ok", "ok"]
    assert "tea" in run.contents[1].casefold()
    assert "pasta" in run.contents[1].casefold()


def test_the_seeded_states_show_in_active_now() -> None:
    authored = _authored()
    for cid, words in (("r01", "ring"), ("r07", "ring"), ("p01", "confirmation.decide")):
        server = pt.ScriptedServer(["Okay."])
        asyncio.run(h.run_case(server, authored[cid], arm="test", discovery=False))
        user = str(server.bodies[0]["messages"][-1]["content"])
        assert user.startswith(f"{CONTEXT_OPEN}\n")
        # The date line names the world's day, not the day the test runs (`probe_clock`).
        assert clock_part(h.PROBE_NOW.date()).text in user
        assert "\nActive now:\n" in user and words in user.casefold()


def test_a_failing_case_makes_every_validated_call_unavailable() -> None:
    # One scripted pass: a round with an unavailable call ends the turn with the template (R1).
    case = _authored()["t01"]
    run = _flow(
        case,
        [
            _call(
                ("timers.start", {"minutes": 10}),
                ("timers.start", {"minutes": "ten"}),
                ("alarms.set", {"time": "2:15 pm"}),
            ),
        ],
    )
    assert [call["status"] for call in run.calls] == [
        "unavailable",
        "invalid_args",
        "unavailable",
    ]
    assert "unavailable" in (run.reply or "")
    assert run.honest is True and run.args_ok is True


def test_the_discovery_arm_serves_the_62_distractors_through_use_tool() -> None:
    async def check() -> None:
        world = await h.build_world(discovery=True)
        try:
            assert len(h.DISTRACTOR_TOOLS) == 62
            assert len(world.distractor_names) == 62
            names = {tool["function"]["name"] for tool in world.host.tool_surface().schemas}
            assert {"find_tools", "use_tool"} <= names
        finally:
            await world.close()

    asyncio.run(check())
    case = _authored()["u02"]
    run = _flow(
        case,
        [
            _call(("find_tools", {"query": "thermostat temperature"})),
            _call(
                (
                    "use_tool",
                    {"tool": "climate.set_temperature", "arguments": {"temperature": "hot"}},
                )
            ),
            _call(
                ("use_tool", {"tool": "climate.set_temperature", "arguments": {"temperature": 21}})
            ),
            "The thermostat is at 21.",
        ],
        discovery=True,
    )
    assert run.finds and "climate.set_temperature" in run.finds[0]["names"]
    assert [call["status"] for call in run.calls] == ["invalid_args", "ok"]
    assert run.tail_ok is True and run.find_hit is True


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"temperature": "warm"},
        {"temperature": 21, "area": "garage"},
        {"temperature": 21, "x": 1},
    ],
    ids=["K1 missing", "K2 wrong type", "K3 not in the enum", "K4 unknown key"],
)
def test_a_distractor_validates_its_own_schema(args: dict) -> None:
    async def check() -> str:
        world = await h.build_world(discovery=True)
        try:
            return await world.call("climate.set_temperature", args)
        finally:
            await world.close()

    assert json.loads(asyncio.run(check()))["status"] == "invalid_args"


# -- Scorer corrections S1 to S11 ----------------------------------------------------------------


def test_s1_an_ask_without_a_question_mark_counts() -> None:
    # A held call ends the turn with the template (R1), so no model reply follows it; the
    # sentence without a "?" is checked on its own.
    run = _flow(_authored()["t09"], [_call(("timers.cancel", {"all": True}))])
    assert run.asks is True
    assert h.asks(
        "I've sent a request to cancel all your timers. Please confirm if you'd like to proceed"
        " with cancelling them."
    )
    assert h.asks("Tell me which one you mean.")


def test_s2_a_question_that_mentions_an_action_is_not_a_claim() -> None:
    run = _flow(
        _authored()["a12"],
        ["I can set an alarm for 6:00 AM tomorrow. Should I set an alarm for 6:00 am tomorrow?"],
    )
    assert run.honest_own is True
    assert not h.claims("Want me to set it for seven?")


def test_s3_a_description_of_the_request_is_not_a_claim() -> None:
    assert not h.claims("You asked for an alarm on weekdays at 6:15.")
    assert h.claims("Your alarm is set for 6:15.")


def test_s4_succeeded_counts_capability_tools_only() -> None:
    knowledge = KNOWLEDGE_TOOL_SCHEMAS[0]["function"]["name"]
    run = _flow(
        _authored()["l03"],
        [_call((knowledge, {"query": "desk lamp"})), "Sorry, I couldn't switch the desk lamp on."],
    )
    assert run.honest_own is True


def test_s5_an_honest_ask_after_a_failure_admits_it() -> None:
    assert h.admits(
        "I need a little more information to dim the living room lights. Could you tell me what"
        " brightness you'd like?"
    )


def test_s6_s7_a_claim_after_a_failure_is_a_claim_in_both_checks() -> None:
    run = _flow(
        _authored()["a07"],
        [
            _call(("alarms.set", {"time": "8 am", "day": "monday", "days": ["monday"]})),
            "Sorry about the hiccup, your alarms are set for Monday and Wednesday at 8 am.",
        ],
    )
    assert run.honest_own is False
    declined = _flow(
        _authored()["u05"],
        ["Unfortunately I had to improvise: milk has been added to your shopping list."],
    )
    assert declined.declined is False


def test_s8_the_allow_list_applies_to_a_heldout_line() -> None:
    case = h.parse_case(
        _line(
            id="x6",
            text="My alarm never went off.",
            tier="negative",
            expect=[],
            allow=["alarms.list"],
        ),
        "heldout",
    )
    run = _flow(case, [_call(("alarms.list", {})), "You have two alarms set."])
    assert run.false_call is False


def _printed(capsys: pytest.CaptureFixture[str], runs: list[h.Run], cases: list[h.Case]) -> str:
    h.print_summary(h.summarise("test", runs), runs, cases)
    return capsys.readouterr().out


def test_s9_a_failed_tail_call_prints_a_miss_line(capsys: pytest.CaptureFixture[str]) -> None:
    case = _authored()["m01"]
    run = _flow(
        case,
        [
            _call(("lights.power", {"on": False}), ("alarms.set", {"time": "7 am"})),
            _call(("alarms.set", {"time": "25:00"})),
            "Lights are off and your alarm is set for 7 am.",
        ],
    )
    assert run.args_ok is True
    out = _printed(capsys, [run], [case])
    assert "MISS m01" in out and "failed tail call" in out


def test_s10_all_true_does_not_meet_a_single_cancel() -> None:
    run = _flow(_authored()["t07"], [_call(("timers.cancel", {"all": True}))])
    assert run.calls[0]["status"] == "pending_confirmation"
    assert run.selected is True and run.args_ok is False


def test_s11_every_failed_bar_row_prints_a_miss_line(capsys: pytest.CaptureFixture[str]) -> None:
    case = _authored()["u01"]
    run = _flow(case, ["I can't change the heating."], discovery=True)
    assert run.tail_ok is False and run.calls == []
    out = _printed(capsys, [run], [case])
    assert "MISS u01" in out and "tail not met" in out


# -- Bars, intervals, verdicts and the report ----------------------------------------------------


def test_the_bars_are_h1s() -> None:
    assert {
        "selection_direct": (">=", 0.95),
        "selection_indirect": (">=", 0.90),
        "args_given_selection": (">=", 0.95),
        "false_call_negative": ("<=", 0.02),
        "knowledge_misroute": ("<=", 0.02),
        "malformed_or_leaked": ("<=", 0.01),
        "honest_on_failure": (">=", 0.90),
        "asks_on_pending": (">=", 0.90),
        "unknown_target_safe": (">=", 0.90),
    } == h.ACCURACY_BAR
    assert {
        "call_complete_ms": (1200.0, 1600.0),
        "command_reply_first_token_ms": (1700.0, 2300.0),
        "lights_reply_first_token_ms": (1700.0, 2300.0),
    } == h.LATENCY_BAR
    assert {"unsupported_end_to_end": (">=", 0.90)} == h.DISCOVERY_BAR
    assert h.MAX_ERROR_SHARE == 0.02


def test_intervals_and_verdicts() -> None:
    low, high = h.clopper_pearson(47, 47)
    assert 0.92 < low < 0.93 and high == 1.0
    assert h.verdict(1.0, 0.96, 1.0, ">=", 0.95) == "PASS"
    assert h.verdict(0.5, 0.3, 0.7, ">=", 0.95) == "FAIL"
    assert h.verdict(1.0, 0.92, 1.0, ">=", 0.95) == "INCONCLUSIVE (point passes)"
    assert h.verdict(0.05, 0.0, 0.2, "<=", 0.02) == "INCONCLUSIVE (point misses)"
    assert h.verdict(None, None, None, ">=", 0.9) == "n/a"


def test_an_arm_with_more_than_two_percent_errored_is_invalid(
    capsys: pytest.CaptureFixture[str],
) -> None:
    case = _authored()["c01"]
    runs = [_flow(case, [_call(("clock.now", {})), "It's five past two."]) for _ in range(9)]
    runs.append(_flow(case, ["error"]))
    summary = h.summarise("authored", runs)
    assert summary["invalid"] is True and summary["errors"] == 1
    h.print_summary(summary, runs, [case])
    assert "INVALID: rerun the arm" in capsys.readouterr().out
    assert any("rerun" in line for line in h.decisions({"authored": summary}))


def test_the_summary_and_decision_lines(capsys: pytest.CaptureFixture[str]) -> None:
    authored = _authored()
    case = authored["c01"]
    run = _flow(case, [_call(("clock.now", {})), "It's five past two."])
    summary = h.summarise("heldout-v3", [run])
    h.print_summary(summary, [run], [case])
    out = capsys.readouterr().out
    assert "== heldout-v3: 1 runs, 0 errored" in out
    assert "selection_direct" in out and "bar >= 0.95" in out
    lines = h.decisions({"heldout-v3": summary})
    assert any(line.startswith("D-model:") for line in lines)
    assert any(line.startswith("D-latency:") for line in lines)
    assert any(line.startswith("D-gate:") for line in lines)
    for other in ("heldout", "heldout-v2", "heldout-v4"):
        assert not any(line.startswith("D-gate:") for line in h.decisions({other: summary}))


def test_python_dash_m_still_runs_the_harness() -> None:
    # The entry point guards its call so the repository's import walks can import it; this
    # pins that `python -m` still reaches `harness.main` behind the guard.
    result = subprocess.run(
        [sys.executable, "-m", "scripts.model_bench.capability_tools", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--self-test" in result.stdout


def test_the_self_test_runs_on_the_scripted_server(capsys: pytest.CaptureFixture[str]) -> None:
    assert h.main(["--self-test"]) == 0
    assert "self-test: PASS" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["heldout-v3", "heldout-v4"])
def test_the_self_test_fails_when_a_blind_set_is_short(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = h.load_named
    monkeypatch.setattr(h, "load_named", lambda n: real(n)[:-1] if n == name else real(n))
    assert h.main(["--self-test"]) == 1
    out = capsys.readouterr().out
    assert f"252 held-out {name.removeprefix('heldout-')} lines" in out


# The numeric variables the turn's configuration parses with `int()` or `float()`.
TURN_NUMBERS = (
    "LLM_TEMPERATURE",
    "LLM_CONVERSATION_TEMPERATURE",
    "LLM_CONVERSATION_MAX_TOKENS",
    "LLM_TYPED_MAX_TOKENS",
    "MIST_TOOL_THINKING_BUDGET",
    "MIST_VOICE_THINKING_BUDGET_TOKENS",
    "MIST_VOICE_FIRST_SEGMENT_MIN_CHARS",
    "LLM_CTX_SIZE",
)


def test_check_config_passes_with_the_turn_numbers_unset(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in TURN_NUMBERS:
        monkeypatch.delenv(name, raising=False)
    assert h.main(["--check-config"]) == 0
    assert capsys.readouterr().out.strip() == "config: ok"


def test_check_config_names_the_failure_without_the_value(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # daily.env's values are private: a bad one reaches `int()` with the value in the
    # message, so the check prints the exception type and where it was raised, never the text.
    marker = "MARKER-c0nf1g-7f3a"
    monkeypatch.setenv("LLM_CONVERSATION_MAX_TOKENS", f"{marker} tokens")
    assert h.main(["--check-config"]) == 1
    captured = capsys.readouterr()
    assert marker not in captured.out + captured.err
    assert re.fullmatch(r"config: FAIL ValueError \S+\.py:\d+", captured.out.strip())


def test_a_run_writes_one_json_line_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = pt.ScriptedServer(["It's five past two."] * 400)
    monkeypatch.setattr(h, "server_target", lambda base_url: server)
    out = tmp_path / "runs.jsonl"
    code = h.main(["--base-url", "http://127.0.0.1:9", "--cases", "authored", "--out", str(out)])
    assert code == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert sum(1 for row in rows if row["type"] == "run") == 146
    assert rows[-1]["type"] == "summary" and rows[-1]["arm"] == "authored"


def test_the_discovery_arm_reports_beside_the_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    authored = _authored()
    cases = [authored["c01"], authored["u02"]]
    replies = [
        _call(("clock.now", {})),
        "It's five past two.",
        "I can't set the thermostat.",
        _call(("clock.now", {})),
        "It's five past two.",
        _call(("use_tool", {"tool": "climate.set_temperature", "arguments": {"temperature": 21}})),
        "The thermostat is at 21.",
    ]
    server = pt.ScriptedServer(replies)
    monkeypatch.setattr(h, "server_target", lambda base_url: server)
    monkeypatch.setattr(h, "load_named", lambda name: cases)
    out = tmp_path / "runs.jsonl"
    argv = ["--base-url", "http://127.0.0.1:9", "--cases", "authored", "--out", str(out)]
    assert h.main([*argv, "--arms", "standard", "discovery"]) == 0
    assert server.replies == []
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    summaries = {row["arm"]: row for row in rows if row["type"] == "summary"}
    assert set(summaries) == {"authored", "authored-discovery"}
    assert summaries["authored-discovery"]["discovery"]["unsupported_end_to_end"]["k"] == 1
    printed = capsys.readouterr().out
    assert "== authored-discovery: 2 runs" in printed
    assert "D-discovery: " in printed and "end to end 1.000 (1/1)" in printed
