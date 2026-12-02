"""T2: each session's endpoint is recorded, and `MIST_TELEMETRY` picks the sink.

A desktop connection is served by the real `/ws` endpoint over `install_runtime`'s fakes; the
room session's records are pinned in `tests/unit/realtime/test_turn_telemetry.py`, through the
device listener. All text is synthetic.
"""

from __future__ import annotations

import dataclasses
import logging
from types import SimpleNamespace

import pytest

from backend import server
from backend.factories import build_telemetry_sink
from backend.knowledge.config import EventStoreConfig, KnowledgeConfig
from backend.realtime.registry import SessionRegistry
from backend.telemetry import NullTelemetrySink, TelemetryWriter
from backend.telemetry.records import SessionClosed, SessionOpened, TurnRecord
from tests.unit.realtime.turn_fakes import RaisingTelemetrySink, RecordingTelemetrySink
from tests.unit.test_session_id_propagation import (  # noqa: F401 -- autouse fixtures
    RecordingConversationHandler,
    connect,
    install_runtime,
    no_runtime,
    reset_session_context,
)


def _install(monkeypatch, sink: object, *, origin: str = "real") -> None:
    install_runtime(monkeypatch, RecordingConversationHandler())
    services = dataclasses.replace(
        server.runtime.services, telemetry=sink, session_origin=origin
    )
    server.runtime.services = services
    monkeypatch.setattr(server, "session_registry", SessionRegistry(services))


@pytest.mark.asyncio
async def test_a_desktop_session_records_its_open_and_close_around_its_turns(monkeypatch):
    sink = RecordingTelemetrySink()
    _install(monkeypatch, sink, origin="test")
    connection = await connect()
    (started,) = [f for f in connection.ws.frames if f["type"] == "session_started"]

    await connection.send({"type": "text", "text": "hello"})
    await connection.leave()

    kinds = [type(record) for record in sink.records]
    assert kinds[0] is SessionOpened and kinds[-1] is SessionClosed
    assert TurnRecord in kinds
    opened, closed = sink.of(SessionOpened)[0], sink.of(SessionClosed)[0]
    assert (opened.session_id, opened.endpoint, opened.endpoint_kind, opened.origin) == (
        started["session_id"],
        "desktop",
        "desktop",
        "test",
    )
    assert closed.session_id == opened.session_id
    assert closed.disconnected_at >= opened.connected_at
    (turn,) = sink.turns
    assert (turn.session_id, turn.endpoint, turn.origin) == (opened.session_id, "desktop", "test")


@pytest.mark.asyncio
async def test_a_sink_raising_mist_error_never_stops_a_session(monkeypatch, caplog):
    sink = RaisingTelemetrySink()
    _install(monkeypatch, sink)

    with caplog.at_level(logging.WARNING):
        connection = await connect()
        await connection.send({"type": "text", "text": "hello"})
        await connection.leave()

    assert "stream_complete" in [f["type"] for f in connection.ws.frames]
    messages = [r.getMessage() for r in caplog.records]
    assert any("SessionOpened dropped" in m for m in messages)
    assert any("SessionClosed dropped" in m for m in messages)


# -- `MIST_TELEMETRY` --------------------------------------------------------------------------


def _config(tmp_path, **event_store: object) -> KnowledgeConfig:
    """A configuration with only the event store the builder reads."""
    store = EventStoreConfig(db_path=str(tmp_path / "event_store.db"))
    config = SimpleNamespace(event_store=dataclasses.replace(store, **event_store))
    return config  # type: ignore[return-value]


@pytest.mark.parametrize("environ", [{}, {"MIST_TELEMETRY": "on"}, {"MIST_TELEMETRY": " ON "}])
def test_telemetry_is_on_by_default_and_writes_to_the_event_store(tmp_path, environ):
    sink = build_telemetry_sink(_config(tmp_path), environ=environ)
    assert isinstance(sink, TelemetryWriter)


def test_mist_telemetry_off_builds_the_null_sink(tmp_path):
    sink = build_telemetry_sink(_config(tmp_path), environ={"MIST_TELEMETRY": "off"})
    assert isinstance(sink, NullTelemetrySink)


def test_an_unclear_switch_is_read_as_off_with_a_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="backend.factories"):
        sink = build_telemetry_sink(_config(tmp_path), environ={"MIST_TELEMETRY": "yes"})
    assert isinstance(sink, NullTelemetrySink)
    assert any("MIST_TELEMETRY" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "event_store", [{"enabled": False}, {"db_path": ":memory:"}], ids=["disabled", "in-memory"]
)
def test_with_no_event_store_file_to_write_to_telemetry_is_off(tmp_path, event_store):
    sink = build_telemetry_sink(_config(tmp_path, **event_store), environ={})
    assert isinstance(sink, NullTelemetrySink)
