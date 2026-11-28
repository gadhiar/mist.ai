"""`turn_actions` turns a turn row's capability tool calls into the request's actions.

Only what MIST did on the user's request reaches extraction: the actions of
each capability entry, in call order. Knowledge tool calls carry retrieved
graph and vault text, so attaching them would let the graph learn from itself;
an entry still running at commit has no known effect. An `invalid_args`
action loses its arguments, since on that status they can be the model's raw
text rather than the tool's own phrase.
"""

from __future__ import annotations

import pytest

from backend.extraction_backlog.turn_actions import (
    MAX_TURN_ACTION_ARGUMENT_CHARS,
    MAX_TURN_ACTIONS,
    turn_actions,
)
from backend.extraction_contract.models import TurnAction


def _action(tool: str, status: str = "ok", args: str = "", capability: str = "") -> dict:
    return {
        "tool": tool,
        "capability": capability or tool.split(".")[0],
        "status": status,
        "args": args,
    }


def _capability_entry(*actions: dict, name: str = "use_tool") -> dict:
    return {"name": name, "args": {}, "kind": "capability", "actions": list(actions)}


def _knowledge_entry(name: str = "search_memory") -> dict:
    return {"name": name, "args": {"query": "the user's dentist"}, "kind": "knowledge"}


def test_a_capability_entry_gives_one_action_per_record_in_call_order():
    tool_calls = [
        _capability_entry(
            _action("alarms.set", args="set an alarm for 6:15 am on weekdays"),
            _action("timers.start", status="unavailable", args="start a 10 minute timer"),
            name="alarms.set",
        ),
        _capability_entry(_action("lights.set", args="turn the desk lamp off")),
    ]

    actions = turn_actions(tool_calls)

    assert actions == [
        TurnAction(
            tool="alarms.set", arguments="set an alarm for 6:15 am on weekdays", status="ok"
        ),
        TurnAction(tool="timers.start", arguments="start a 10 minute timer", status="unavailable"),
        TurnAction(tool="lights.set", arguments="turn the desk lamp off", status="ok"),
    ]


@pytest.mark.parametrize(
    "tool_calls",
    [
        pytest.param(None, id="null-tool-calls"),
        pytest.param([], id="no-tool-calls"),
        pytest.param([_knowledge_entry(), _knowledge_entry("read_note")], id="knowledge-only"),
        pytest.param(
            [{"name": "search_memory", "args": {"query": "the user's dentist"}}],
            id="legacy-entry-without-kind",
        ),
        pytest.param([_capability_entry(name="find_tools")], id="capability-without-actions"),
    ],
)
def test_a_row_without_capability_actions_gives_none(tool_calls):
    assert turn_actions(tool_calls) == []


def test_knowledge_entries_are_left_out_around_capability_ones():
    tool_calls = [
        _knowledge_entry(),
        _capability_entry(_action("alarms.set", args="set an alarm for 7:00 am")),
        _knowledge_entry("read_note"),
    ]

    assert turn_actions(tool_calls) == [
        TurnAction(tool="alarms.set", arguments="set an alarm for 7:00 am", status="ok")
    ]


def test_an_entry_still_running_at_commit_gives_none():
    running = _capability_entry(_action("alarms.set", args="set an alarm for 7:00 am"))
    running["effect_unknown"] = True
    done = _capability_entry(_action("timers.start", args="start a 5 minute timer"))

    assert turn_actions([running, done]) == [
        TurnAction(tool="timers.start", arguments="start a 5 minute timer", status="ok")
    ]


def test_an_invalid_args_action_keeps_its_tool_and_status_and_loses_its_arguments():
    raw = '{"time":"quarter past six","repeat":"weekdays plz"}'

    actions = turn_actions([_capability_entry(_action("alarms.set", "invalid_args", raw))])

    assert actions == [TurnAction(tool="alarms.set", arguments="", status="invalid_args")]


def test_only_the_first_eight_actions_are_kept():
    tool_calls = [
        _capability_entry(*(_action(f"timers.start_{i}", args=f"timer {i}") for i in range(5))),
        _capability_entry(*(_action(f"timers.start_{i}", args=f"timer {i}") for i in range(5, 11))),
    ]

    actions = turn_actions(tool_calls)

    assert MAX_TURN_ACTIONS == 8
    assert [a.tool for a in actions] == [f"timers.start_{i}" for i in range(8)]


def test_the_cap_counts_actions_after_invalid_args_and_skipped_entries():
    running = _capability_entry(_action("alarms.set", args="set an alarm"))
    running["effect_unknown"] = True
    tool_calls = [
        _knowledge_entry(),
        running,
        _capability_entry(*(_action(f"t.{i}", "invalid_args", "{}") for i in range(10))),
    ]

    actions = turn_actions(tool_calls)

    assert [a.tool for a in actions] == [f"t.{i}" for i in range(8)]
    assert all(a.arguments == "" for a in actions)


def test_arguments_at_the_limit_are_kept_whole():
    text = "x" * 296 + " end"

    (action,) = turn_actions([_capability_entry(_action("notes.add", args=text))])

    assert MAX_TURN_ACTION_ARGUMENT_CHARS == len(text) == 300
    assert action.arguments == text


def test_long_arguments_are_cut_at_the_last_word_boundary_within_the_limit():
    words = [f"item{i:03d}" for i in range(60)]  # 7 characters each, 59 spaces between
    text = " ".join(words)

    (action,) = turn_actions([_capability_entry(_action("notes.add", args=text))])

    # 37 words take 37 * 7 + 36 = 295 characters; a 38th would reach 303.
    assert action.arguments == " ".join(words[:37])
    assert len(action.arguments) <= MAX_TURN_ACTION_ARGUMENT_CHARS


def test_a_cut_that_falls_just_before_a_space_keeps_the_whole_last_word():
    text = "a" * 300 + " tail"

    (action,) = turn_actions([_capability_entry(_action("notes.add", args=text))])

    assert action.arguments == "a" * 300


def test_long_arguments_with_no_space_are_cut_at_the_limit():
    text = "x" * 450

    (action,) = turn_actions([_capability_entry(_action("notes.add", args=text))])

    assert action.arguments == "x" * MAX_TURN_ACTION_ARGUMENT_CHARS


def test_a_malformed_action_is_skipped_rather_than_failing_the_turn():
    tool_calls = [
        _capability_entry(
            "not a record",
            {"capability": "alarms", "status": "ok", "args": "no tool"},
            {"tool": "alarms.set", "capability": "alarms", "args": "no status"},
            _action("timers.start", args="start a 5 minute timer"),
        ),
        {"name": "use_tool", "kind": "capability", "actions": "not a list"},
        "not an entry",
    ]

    assert turn_actions(tool_calls) == [
        TurnAction(tool="timers.start", arguments="start a 5 minute timer", status="ok")
    ]


def test_the_builder_imports_nothing_that_could_do_io():
    import ast
    import inspect

    from backend.extraction_backlog import turn_actions as module

    tree = ast.parse(inspect.getsource(module))
    imported = {
        node.module if isinstance(node, ast.ImportFrom) else alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    }

    assert imported <= {"__future__", "collections.abc", "backend.extraction_contract.models"}


def test_the_row_is_not_modified():
    entry = _capability_entry(_action("alarms.set", "invalid_args", '{"time":"6"}'))
    before = repr(entry)

    turn_actions([entry])

    assert repr(entry) == before
