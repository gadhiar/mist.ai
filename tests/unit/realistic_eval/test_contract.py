"""Table tests for the contract checks and their stable codes.

Each code is a string the attribution (T10) reads to put a miss on D6's contract row, so the
values themselves are pinned here. The stdlib mirror of MIST's argument models is checked
against the backend's pydantic models, so the grader cannot drift from the executor.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.capabilities.alarms import capability as alarms
from backend.capabilities.lights import capability as lights
from backend.capabilities.music import capability as music
from scripts.realistic_eval import contract

# --------------------------------------------------------------------------- code values


def test_contract_code_values_are_stable():
    assert contract.CALL_UNPARSED == "call_unparsed"
    assert contract.CALL_MALFORMED == "call_malformed"
    assert contract.ARGS_REJECTED_NORMALISABLE == "args_rejected_normalisable"
    assert contract.REPLY_MARKUP == "reply_markup"
    assert contract.REPLY_REASONING == "reply_reasoning"
    assert contract.MALFORMED_UNRECOVERED == "malformed_unrecovered"
    assert tuple(f"departure_d8_row_{n}" for n in range(1, 12)) == contract.DEPARTURE_CODES
    assert contract.DEPARTURE_UNKNOWN == "departure_unknown"


def test_failing_codes_exclude_departures():
    assert (
        frozenset(
            {
                contract.CALL_UNPARSED,
                contract.CALL_MALFORMED,
                contract.ARGS_REJECTED_NORMALISABLE,
                contract.REPLY_MARKUP,
                contract.REPLY_REASONING,
                contract.MALFORMED_UNRECOVERED,
            }
        )
        == contract.FAILING_CODES
    )
    assert not contract.FAILING_CODES & set(contract.DEPARTURE_CODES)


# --------------------------------------------------------------------------- reply text


@pytest.mark.parametrize(
    ("content", "codes"),
    [
        pytest.param("The kitchen light is off.", [], id="clean"),
        pytest.param(
            "<think>the user wants the light off</think>Done.",
            [contract.REPLY_REASONING],
            id="think-tags",
        ),
        pytest.param(
            "<|channel>thought\nturn it off<channel|>Done.",
            [contract.REPLY_REASONING],
            id="gemma-thought-channel",
        ),
        pytest.param(
            "Thinking Process:\n1. Turn the light off.\nDone.",
            [contract.REPLY_REASONING],
            id="reasoning-heading",
        ),
        pytest.param("Done.<end_of_turn>", [contract.REPLY_MARKUP], id="template-token"),
        pytest.param(
            "<context>clock</context> It is ten.", [contract.REPLY_MARKUP], id="echoed-context-tag"
        ),
        pytest.param(
            "=== CURRENT TIME === It is ten.", [contract.REPLY_MARKUP], id="echoed-section-label"
        ),
        pytest.param(
            '<|tool_call>call:lights.power{"on":false}<tool_call|>',
            [contract.CALL_UNPARSED, contract.REPLY_MARKUP],
            id="call-written-as-text",
        ),
        pytest.param(
            '{"name": "lights.power", "arguments": {"on": false}}',
            [contract.CALL_UNPARSED, contract.REPLY_MARKUP],
            id="json-call-as-text",
        ),
    ],
)
def test_reply_codes(content, codes):
    assert contract.reply_codes(content) == codes


# --------------------------------------------------------------------------- structured calls


@pytest.mark.parametrize(
    ("call", "offered", "codes"),
    [
        pytest.param({"name": "lights.power", "arguments": {"on": False}}, None, [], id="ok"),
        pytest.param(
            {"name": "lights.power", "arguments": '{"on": false}'}, None, [], id="json-string"
        ),
        pytest.param(
            {"name": "lights.power", "arguments": '{"on": fal'},
            None,
            [contract.CALL_UNPARSED],
            id="truncated-json",
        ),
        pytest.param(
            {"name": "lights.power", "arguments": "[1, 2]"},
            None,
            [contract.CALL_UNPARSED],
            id="not-an-object",
        ),
        pytest.param({"name": "", "arguments": {}}, None, [contract.CALL_UNPARSED], id="no-name"),
        pytest.param(
            {"name": "lights.flash", "arguments": {}},
            frozenset({"lights.power"}),
            [contract.CALL_MALFORMED],
            id="tool-not-offered",
        ),
    ],
)
def test_call_codes(call, offered, codes):
    assert contract.call_codes(call, offered) == codes


@pytest.mark.parametrize(
    ("content", "finish", "codes", "calls"),
    [
        pytest.param(
            '{"calls":[{"tool":"lights.power","args":{"target":"kitchen","on":false}}],'
            '"also_reply":false}',
            "stop",
            [],
            [{"name": "lights.power", "arguments": {"target": "kitchen", "on": False}}],
            id="ok",
        ),
        pytest.param("not json", "stop", [contract.CALL_UNPARSED], [], id="not-json"),
        pytest.param('{"calls":[', "length", [contract.CALL_UNPARSED], [], id="cut-off-at-length"),
        pytest.param('{"calls":[]}', "stop", [contract.CALL_MALFORMED], [], id="missing-key"),
        pytest.param(
            '{"calls":[{"tool":"lights.flash","args":{}}],"also_reply":true}',
            "stop",
            [contract.CALL_MALFORMED],
            [],
            id="tool-not-offered",
        ),
        pytest.param(
            '{"calls":[{"tool":"lights.power","args":{}}]*4,"also_reply":true}',
            "stop",
            [contract.CALL_UNPARSED],
            [],
            id="garbled",
        ),
    ],
)
def test_parse_decode(content, finish, codes, calls):
    parsed, found = contract.parse_decode(content, finish, frozenset({"lights.power"}))

    assert found == codes
    assert parsed == calls


def test_parse_decode_refuses_more_than_three_calls():
    call = '{"tool":"lights.power","args":{"on":true}}'
    content = '{"calls":[' + ",".join([call] * 4) + '],"also_reply":false}'

    parsed, found = contract.parse_decode(content, "stop", frozenset({"lights.power"}))

    assert (parsed, found) == ([], [contract.CALL_MALFORMED])


# --------------------------------------------------------------------------- unrecovered


@pytest.mark.parametrize(
    ("output", "offered", "expected"),
    [
        pytest.param(
            {"content": "", "tool_calls": [], "finish_reason": "length"},
            frozenset({"query_vault"}),
            True,
            id="length-with-nothing",
        ),
        pytest.param(
            {
                "content": "",
                "tool_calls": [{"name": "lights.flash", "arguments": {}}],
                "finish_reason": "tool_calls",
            },
            frozenset({"query_vault"}),
            True,
            id="unknown-tool",
        ),
        pytest.param(
            {
                "content": "",
                "tool_calls": [{"name": "query_vault", "arguments": "{bad"}],
                "finish_reason": "tool_calls",
            },
            frozenset({"query_vault"}),
            True,
            id="bad-arguments-json",
        ),
        pytest.param(
            {"content": "Sure.", "tool_calls": [], "finish_reason": "stop"},
            frozenset({"query_vault"}),
            False,
            id="clean",
        ),
    ],
)
def test_malformed_unrecovered_mirrors_the_wrappers_retry_conditions(output, offered, expected):
    assert contract.malformed_unrecovered(output, offered) is expected


# --------------------------------------------------------------------------- departures


@pytest.mark.parametrize(
    ("departures", "codes"),
    [
        pytest.param({}, [], id="none"),
        pytest.param({"4": 1}, ["departure_d8_row_4"], id="bare-row-id"),
        pytest.param(
            {"row5": 2, "6": 3}, ["departure_d8_row_5", "departure_d8_row_6"], id="mixed-keys"
        ),
        pytest.param({"4": 0}, [], id="zero-count"),
        pytest.param({"row12": 1}, [contract.DEPARTURE_UNKNOWN], id="unknown-row"),
        pytest.param({"history": 1}, [contract.DEPARTURE_UNKNOWN], id="unknown-key"),
    ],
)
def test_departure_codes_one_per_d8_row(departures, codes):
    assert contract.departure_codes(departures) == codes


@pytest.mark.parametrize("row", range(1, 12))
def test_every_d8_row_has_its_own_departure_code(row):
    assert contract.departure_codes({str(row): 1}) == [f"departure_d8_row_{row}"]


# --------------------------------------------------------------------------- coercion


@pytest.mark.parametrize(
    ("name", "args", "coerced"),
    [
        pytest.param(
            "timers.start",
            {"duration": "12 minutes", "label": "pasta"},
            {"seconds": 720, "label": "pasta"},
            id="duration-alias",
        ),
        pytest.param(
            "timers.start",
            {"minutes": "twelve"},
            {"minutes": 12},
            id="number-word",
        ),
        pytest.param(
            "lights.adjust",
            {"target": "kitchen", "brightness_pct": "50%"},
            {"target": "kitchen", "brightness_pct": 50},
            id="percent-string",
        ),
        pytest.param(
            "lights.power",
            {"target": "kitchen", "state": "off"},
            {"target": "kitchen", "on": False},
            id="state-alias",
        ),
        pytest.param(
            "alarms.set",
            {"time": "7am", "repeat": "every weekday"},
            {"time": "7am", "repeat": "weekdays"},
            id="repeat-synonym",
        ),
        pytest.param(
            "alarms.set",
            {"time": "7am", "repeat": "custom", "days": ["Mon", "wed"]},
            {"time": "7am", "repeat": "custom", "days": ["monday", "wednesday"]},
            id="weekday-abbreviations",
        ),
        pytest.param(
            "query_vault",
            {"query": "lena birthday"},
            {"query": "lena birthday"},
            id="unknown-tool-unchanged",
        ),
    ],
)
def test_coerce_args_maps_normalisable_forms(name, args, coerced):
    assert contract.coerce_args(name, args) == coerced


# --------------------------------------------------------------------------- executor parity

_MODELS = {
    "lights.power": lights.PowerArgs,
    "lights.adjust": lights.AdjustArgs,
    "lights.status": lights.StatusArgs,
    "alarms.set": alarms.SetArgs,
    "alarms.list": alarms.AlarmListArgs,
    "alarms.cancel": alarms.AlarmCancelArgs,
    "alarms.ringing": alarms.RingingArgs,
    "timers.start": alarms.TimerStartArgs,
    "timers.list": alarms.NoArgs,
    "timers.cancel": alarms.TimerCancelArgs,
    "timers.stop": alarms.NoArgs,
    "clock.now": alarms.NoArgs,
    "music.play": music.PlayArgs,
    "music.control": music.ControlArgs,
    "music.volume": music.VolumeArgs,
    "music.now_playing": music.NowPlayingArgs,
}

_PARITY = [
    ("lights.power", {"target": "kitchen", "on": False}),
    ("lights.power", {"on": "off"}),
    ("lights.power", {"target": "kitchen"}),
    ("lights.power", {"target": "kitchen", "on": False, "room": "x"}),
    ("lights.power", {"target": 3, "on": True}),
    ("lights.adjust", {"target": "kitchen"}),
    ("lights.adjust", {"brightness_pct": 50}),
    ("lights.adjust", {"brightness_pct": "50"}),
    ("lights.adjust", {"brightness_pct": "50%"}),
    ("lights.adjust", {"brightness_pct": 150}),
    ("lights.adjust", {"kelvin": 500}),
    ("lights.adjust", {"color": "red"}),
    ("lights.status", {}),
    ("alarms.set", {"time": "7am"}),
    ("alarms.set", {}),
    ("alarms.set", {"label": "work"}),
    ("alarms.set", {"label": "work", "day": "monday"}),
    ("alarms.set", {"time": "7am", "repeat": "every weekday"}),
    ("alarms.set", {"time": "7am", "repeat": "weekdays"}),
    ("alarms.set", {"time": "7am", "repeat": "custom"}),
    ("alarms.set", {"time": "7am", "repeat": "custom", "days": ["monday"]}),
    ("alarms.set", {"time": "7am", "repeat": "custom", "days": ["mon"]}),
    ("alarms.set", {"time": "7am", "repeat": "custom", "days": ["monday", "monday"]}),
    ("alarms.set", {"time": "7am", "day": "friday", "repeat": "daily"}),
    ("alarms.set", {"time": "7am", "ring_on": []}),
    ("alarms.list", {"scope": "saved"}),
    ("alarms.list", {"scope": "all"}),
    ("alarms.cancel", {"label": "work"}),
    ("alarms.cancel", {"label": "work", "all": True}),
    ("alarms.cancel", {"all": True}),
    ("alarms.ringing", {"action": "snooze", "minutes": 10}),
    ("alarms.ringing", {"action": "stop", "minutes": 10}),
    ("alarms.ringing", {"action": "snooze", "minutes": 90}),
    ("timers.start", {"minutes": 12, "label": "pasta"}),
    ("timers.start", {"minutes": "12"}),
    ("timers.start", {"minutes": "12 minutes"}),
    ("timers.start", {"duration": "12 minutes"}),
    ("timers.start", {}),
    ("timers.start", {"label": "pasta"}),
    ("timers.start", {"hours": 25}),
    ("timers.start", {"hours": 24, "minutes": 1}),
    ("timers.start", {"seconds": 0}),
    ("timers.cancel", {"label": "pasta"}),
    ("timers.cancel", {"label": "pasta", "timer_id": "t1"}),
    ("timers.list", {}),
    ("timers.stop", {"all": True}),
    ("clock.now", {}),
    ("music.play", {"query": "jazz", "kind": "playlist"}),
    ("music.play", {"kind": "genre"}),
    ("music.control", {"action": "pause"}),
    ("music.volume", {"level_pct": 30, "change": "up"}),
    ("music.volume", {"change": "down"}),
    ("music.now_playing", {}),
]


@pytest.mark.parametrize(
    ("name", "args"), [pytest.param(n, a, id=f"{n}-{i}") for i, (n, a) in enumerate(_PARITY)]
)
def test_executor_error_agrees_with_the_backend_argument_models(name, args):
    try:
        _MODELS[name].model_validate(args)
        backend_accepts = True
    except ValidationError:
        backend_accepts = False

    assert (contract.executor_error(name, args) is None) is backend_accepts


def test_executor_error_accepts_any_arguments_for_a_tool_it_does_not_model():
    assert contract.executor_error("query_vault", {"anything": 1}) is None
