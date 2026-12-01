"""`EventStore.list_capability_actions`: the capability actions MIST's skills fold over.

Real in-memory SQLite, as in `test_store.py`: the method's whole contract is
which rows it selects and in what order, which a fake store would restate.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime

import pytest

from backend.event_store.models import CapabilityAction, ConversationTurnEvent
from backend.event_store.store import EventStore


@pytest.fixture()
def store() -> EventStore:
    s = EventStore(db_path=":memory:")
    s.initialize()
    return s


def _action(tool: str, status: str, capability: str | None = None) -> dict[str, str]:
    return {
        "tool": tool,
        "capability": capability or tool.split(".")[0],
        "status": status,
        "args": "",
    }


def _turn(
    session_id: str,
    turn_index: int,
    hour: int,
    tool_calls: list[dict] | None,
    *,
    ontology_version: str = "1.4.0",
    minute: int = 0,
) -> ConversationTurnEvent:
    return ConversationTurnEvent(
        session_id=session_id,
        turn_index=turn_index,
        timestamp=datetime(2026, 11, 1, hour, minute, tzinfo=UTC),
        user_utterance="u",
        system_response="r",
        tool_calls=tool_calls,
        ontology_version=ontology_version,
        event_id=f"{session_id}-{turn_index}",
    )


class TestCapabilityAction:
    def test_is_a_frozen_slotted_dataclass_with_the_contract_fields(self):
        action = CapabilityAction(
            timestamp="2026-11-01T09:00:00+00:00",
            session_id="s",
            turn_index=0,
            tool="alarms.set",
            capability="alarms",
            status="ok",
        )

        assert [f.name for f in dataclasses.fields(action)] == [
            "timestamp",
            "session_id",
            "turn_index",
            "tool",
            "capability",
            "status",
        ]
        assert not hasattr(action, "__dict__")
        with pytest.raises(dataclasses.FrozenInstanceError):
            action.status = "error"  # type: ignore[misc]


class TestListCapabilityActions:
    def test_one_action_per_record_of_each_capability_entry_in_call_order(self, store):
        store.start_session("s1", origin="real")
        store.append_turn(
            _turn(
                "s1",
                0,
                9,
                [
                    {"name": "graph_search", "args": {}, "kind": "knowledge"},
                    {
                        "name": "alarms.set",
                        "args": {},
                        "kind": "capability",
                        "actions": [_action("alarms.set", "ok")],
                    },
                    {
                        "name": "use_tool",
                        "args": {},
                        "kind": "capability",
                        "actions": [
                            _action("timers.start", "invalid_args", capability="alarms"),
                            _action("timers.start", "ok", capability="alarms"),
                        ],
                    },
                ],
            )
        )

        actions = store.list_capability_actions("1.4.0", ("real",))

        assert actions == [
            CapabilityAction(
                timestamp="2026-11-01T09:00:00+00:00",
                session_id="s1",
                turn_index=0,
                tool="alarms.set",
                capability="alarms",
                status="ok",
            ),
            CapabilityAction(
                timestamp="2026-11-01T09:00:00+00:00",
                session_id="s1",
                turn_index=0,
                tool="timers.start",
                capability="alarms",
                status="invalid_args",
            ),
            CapabilityAction(
                timestamp="2026-11-01T09:00:00+00:00",
                session_id="s1",
                turn_index=0,
                tool="timers.start",
                capability="alarms",
                status="ok",
            ),
        ]

    def test_an_effect_unknown_entry_carries_no_action(self, store):
        store.start_session("s1", origin="real")
        store.append_turn(
            _turn(
                "s1",
                0,
                9,
                [
                    {
                        "name": "lights.power",
                        "args": {},
                        "kind": "capability",
                        "actions": [_action("lights.power", "ok")],
                        "effect_unknown": True,
                    },
                    {"name": "lights.status", "args": {}, "kind": "capability"},
                ],
            )
        )

        assert store.list_capability_actions("1.4.0", ("real",)) == []

    def test_rows_with_no_tool_calls_or_malformed_records_give_nothing(self, store):
        store.start_session("s1", origin="real")
        store.append_turn(_turn("s1", 0, 9, None))
        store.append_turn(
            _turn(
                "s1",
                1,
                10,
                [
                    {
                        "name": "clock.now",
                        "args": {},
                        "kind": "capability",
                        "actions": ["not a mapping", {"tool": "clock.now"}, {"status": "ok"}],
                    },
                    {"name": "clock.now", "args": {}, "kind": "capability", "actions": "x"},
                ],
            )
        )

        assert store.list_capability_actions("1.4.0", ("real",)) == []

    def test_ordered_by_timestamp_then_session_then_turn_index(self, store):
        store.start_session("s-a", origin="real")
        store.start_session("s-b", origin="real")
        calls = [
            {
                "name": "clock.now",
                "args": {},
                "kind": "capability",
                "actions": [_action("clock.now", "ok")],
            }
        ]
        # Appended out of replay order on purpose.
        store.append_turn(_turn("s-b", 0, 11, calls))
        store.append_turn(_turn("s-b", 1, 9, calls))
        store.append_turn(_turn("s-a", 0, 9, calls))
        store.append_turn(_turn("s-a", 1, 8, calls))

        keys = [
            (a.timestamp[11:16], a.session_id, a.turn_index)
            for a in store.list_capability_actions("1.4.0", ("real",))
        ]

        assert keys == [
            ("08:00", "s-a", 1),
            ("09:00", "s-a", 0),
            ("09:00", "s-b", 1),
            ("11:00", "s-b", 0),
        ]

    def test_real_origin_leaves_out_eval_and_synthetic_turns(self, store):
        calls = [
            {
                "name": "alarms.set",
                "args": {},
                "kind": "capability",
                "actions": [_action("alarms.set", "ok")],
            }
        ]
        store.start_session("s-real", origin="real")
        store.start_session("s-test", origin="test")
        store.start_session("s-seed", origin="seed")
        store.append_turn(_turn("s-real", 0, 9, calls))
        store.append_turn(_turn("s-test", 0, 9, calls))
        store.append_turn(_turn("s-seed", 0, 9, calls))

        actions = store.list_capability_actions("1.4.0", ("real",))

        assert [a.session_id for a in actions] == ["s-real"]

    def test_scoped_to_the_ontology_version_as_the_rebuild_is(self, store):
        calls = [
            {
                "name": "alarms.set",
                "args": {},
                "kind": "capability",
                "actions": [_action("alarms.set", "ok")],
            }
        ]
        store.start_session("s1", origin="real")
        store.append_turn(_turn("s1", 0, 9, calls, ontology_version="1.4.0"))
        store.append_turn(_turn("s1", 1, 10, calls, ontology_version="1.0.0"))

        actions = store.list_capability_actions("1.4.0", ("real",))

        assert [a.turn_index for a in actions] == [0]
        assert [
            a.turn_index for a in store.list_capability_actions(ontology_version=None, origins=None)
        ] == [0, 1]

    def test_selects_the_same_turns_as_get_all_turns_for_reextraction(self, store):
        calls = [
            {
                "name": "alarms.set",
                "args": {},
                "kind": "capability",
                "actions": [_action("alarms.set", "ok")],
            }
        ]
        store.start_session("s-real", origin="real")
        store.start_session("s-test", origin="test")
        for index, session in enumerate(["s-real", "s-test", "s-real"]):
            store.append_turn(_turn(session, index, 9 + index, calls))

        turns = store.get_all_turns_for_reextraction(ontology_version="1.4.0", origins=("real",))
        actions = store.list_capability_actions("1.4.0", ("real",))

        assert [(t["session_id"], t["turn_index"]) for t in turns] == [
            (a.session_id, a.turn_index) for a in actions
        ]

    def test_an_empty_origins_tuple_is_rejected(self, store):
        with pytest.raises(ValueError, match="non-empty"):
            store.list_capability_actions("1.4.0", ())
