"""Gaming mode as the server wires it: the power gate on `/ws`, `health_status`, and the boot.

It also holds the manual stop with no model: `alarm_action` from the app's connection and from
a room endpoint's, through the server to a real alarm stack.

`lifespan` builds the gate from gaming mode's `GpuYield` (`_build_power`, `_capability_tiers`,
`_build_power_gate`) and every session applies it (T22's `PowerGatedResponder`). These tests
drive the real `websocket_endpoint` with that gate over a real `GpuYield` on a temporary
marker, with the fakes of `tests/unit/test_session_id_propagation.py`.

Protocol 1.4.0's server-side gate and the threaded voice path are gone; each invariant their
tests pinned is pinned here or by T22's realtime tests:

- a typed turn while yielded is refused with the yield's message: here, and
  `realtime/test_session_power.py::TestTypedTurns::test_the_refusal_names_the_yield_while_gpu_yield_is_yielded`;
- `resume_failed` refused with its own message: the realtime reload never leaves `GpuYield` in
  `resume_failed` (`realtime/test_power.py::TestReload::test_a_real_gpu_yield_is_normal_after_a_failing_reload`),
  so `gpu_yield_refusal` names the missing model then
  (`test_session_power.py::TestPowerGate::test_the_yield_refusal_names_the_missing_model_otherwise`);
- every typed turn while yielded, a command included, gets the refusal alone and reaches neither
  the model nor a capability: here, and
  `TestTypedTurns::test_every_typed_message_streams_the_refusal_alone_and_reaches_no_capability`
  (its `FailingResponder` fails any model call);
- a manual stop needs no model (Raj's ruling, 27 Nov): `alarm_action` stops or snoozes a ringing
  alarm and stops a ringing timer, from the app's connection and from an endpoint's, and opens
  no turn: here;
- audio while yielded is refused: `audio` is no protocol 2 message (T1); voice at `off` is
  `test_session_power.py::TestVoiceAtOff`;
- turns reach the model when not yielded: here, and
  `TestTypedTurns::test_at_off_with_a_provider_a_typed_question_still_reaches_it`;
- `interrupt` while yielded: `realtime/test_session.py::TestDispatch`; `reset_vad` is removed (T1);
- a voice turn past the gate when the engines were released (main's yielded-GPU error):
  `realtime/test_power.py::TestSessionCut::test_a_tts_turn_in_synthesis_is_cut_whole_and_recorded_interrupted`
  and `TestSlots::test_an_empty_slot_refuses_work_with_a_speech_engine_error`;
- the bridge's `generation_lock`, `latest_user_input` respawn and put-completion ordering: removed
  with the bridge; a session's turns are its controller's, one at a time.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import sys
import threading
from collections.abc import Mapping
from datetime import UTC, time, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from backend import server
from backend.capabilities.action_log import ActionLog
from backend.capabilities.alarms.capability import SchedulerAlarmControl
from backend.capabilities.alarms.records import AlarmRecords, ArmRequest, Occurrence
from backend.capabilities.alarms.ringing import DESKTOP, RingRouter
from backend.capabilities.alarms.scheduler import AlarmScheduler
from backend.capabilities.config import AlarmSettings
from backend.capabilities.db import CapabilitiesDb
from backend.capabilities.host import CapabilityHost, HostSettings
from backend.capabilities.policy import PolicyTable
from backend.capabilities.secrets import SecretRegistry
from backend.chat.context_budget import ApproximateTokenCounter
from backend.devices.limiter import AuthLimiter
from backend.devices.listener import build_device_app
from backend.devices.registry import DeviceRegistry
from backend.factories import CapabilityBuild, build_mist_runtime
from backend.gpu_yield import YIELDED_MESSAGE, GpuYield
from backend.memory.rerank_loader import RerankerLoader
from backend.realtime.power import NO_MODEL_MESSAGE
from backend.realtime.registry import SessionRegistry
from backend.realtime.runtime import TorchGpuMeter
from tests.unit.capabilities.fakes import FakeCapability, RecordingEventSink
from tests.unit.capabilities.fakes import FakeClock as CapabilityClock
from tests.unit.devices.test_device_turn import DeviceClient
from tests.unit.devices.test_listener import ROOM, entry, secret_for, write_registry
from tests.unit.devices.test_listener import FakeClock as ListenerClock
from tests.unit.memory.test_rerank_loader import (
    WAIT_S,
    BlockingFactory,
    drain,
    is_loaded,
    load_executor,
    unloaded_reranker,
)
from tests.unit.realtime.test_runtime import (
    FakeProvider,
    HandlerFactory,
    Loaders,
    inline_lanes,
    knowledge_config,
    settings,
)
from tests.unit.realtime.turn_fakes import RecordingTelemetrySink, settle
from tests.unit.test_session_id_propagation import (  # noqa: F401 -- autouse fixtures
    RecordingConversationHandler,
    connect,
    drain_capability_calls,
    install_runtime,
    no_runtime,
    reset_session_context,
)

PROVIDER = object()
DEVICE = "example-room"
"""The room endpoint `ROOM`'s token names."""


def _noop() -> None:
    return None


def _marker(tmp_path: Path) -> Path:
    return tmp_path / "gpu-yielded"


def yielded_gpu(tmp_path: Path) -> GpuYield:
    _marker(tmp_path).write_text('{"v": 1}', encoding="utf-8")
    return GpuYield(_marker(tmp_path), _noop, _noop, poll_s=2.0)


def normal_gpu(tmp_path: Path) -> GpuYield:
    return GpuYield(_marker(tmp_path), _noop, _noop, poll_s=2.0)


def _gate(monkeypatch, gpu: GpuYield | None):
    """The gate exactly as `lifespan` builds it, over `gpu`."""
    monkeypatch.setattr(server, "_gpu_yield", gpu)
    power = server._build_power(gpu)
    return server._build_power_gate(power, server._capability_tiers(power), gpu)


def _errors(frames: list[dict]) -> list[dict]:
    return [frame for frame in frames if frame["type"] == "error"]


def _names(frames: list[dict]) -> list[str]:
    return [str(frame["type"]) for frame in frames]


# -- Typed turns through the gate ------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["tell me a story", "set a timer for 10 minutes", "stop"])
async def test_every_typed_turn_while_yielded_gets_the_yield_refusal_alone(
    monkeypatch, tmp_path, text
):
    handler = RecordingConversationHandler()
    install_runtime(
        monkeypatch,
        handler,
        power_gate=_gate(monkeypatch, yielded_gpu(tmp_path)),
        llm_provider=PROVIDER,
    )
    connection = await connect()

    await connection.send({"type": "text", "text": text})
    await connection.leave()

    frames = connection.ws.frames
    errors = _errors(frames)
    assert [(e["kind"], e["message"], e["retriable"]) for e in errors] == [
        ("server", YIELDED_MESSAGE, True)
    ]
    assert [name for name in _names(frames) if name.startswith("stream_")] == [
        "stream_start",
        "stream_complete",
    ]
    assert handler.requests == [], "the model path was reached while yielded"


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [True, False], ids=["gaming-mode-normal", "no-gaming-mode"])
async def test_a_typed_turn_reaches_the_model_when_not_yielded(monkeypatch, tmp_path, configured):
    handler = RecordingConversationHandler()
    gpu = normal_gpu(tmp_path) if configured else None
    install_runtime(monkeypatch, handler, power_gate=_gate(monkeypatch, gpu), llm_provider=PROVIDER)
    connection = await connect()

    await connection.send({"type": "text", "text": "hello"})
    await connection.leave()

    assert [r.user_text for r in handler.requests] == ["hello"]
    assert _errors(connection.ws.frames) == []
    assert "stream_complete" in _names(connection.ws.frames)


@pytest.mark.asyncio
async def test_before_the_runtime_has_a_provider_the_refusal_names_the_missing_model(
    monkeypatch, tmp_path
):
    handler = RecordingConversationHandler()
    install_runtime(monkeypatch, handler, power_gate=_gate(monkeypatch, normal_gpu(tmp_path)))
    connection = await connect()

    await connection.send({"type": "text", "text": "hello"})
    await connection.leave()

    assert [e["message"] for e in _errors(connection.ws.frames)] == [NO_MODEL_MESSAGE]
    assert handler.requests == []


# -- Telemetry: the gate's GPU state names the refusal -------------------------------------------


@pytest.mark.parametrize(
    ("make", "state"),
    [(yielded_gpu, "yielded"), (normal_gpu, "normal"), (None, "normal")],
    ids=["yielded", "normal", "no-gaming-mode"],
)
def test_the_gate_reads_gaming_modes_state_for_telemetry(monkeypatch, tmp_path, make, state):
    gpu = make(tmp_path) if make is not None else None
    assert _gate(monkeypatch, gpu).gpu_state() == state


def _record_telemetry(monkeypatch) -> RecordingTelemetrySink:
    """Give the installed runtime's sessions a recording telemetry sink."""
    sink = RecordingTelemetrySink()
    services = dataclasses.replace(server.runtime.services, telemetry=sink)
    server.runtime.services = services
    monkeypatch.setattr(server, "session_registry", SessionRegistry(services))
    return sink


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make", "outcome"),
    [(yielded_gpu, "refused_yielded"), (normal_gpu, "refused_no_model")],
    ids=["yielded", "no-model"],
)
async def test_a_refused_typed_turn_is_recorded_with_why_it_was_refused(
    monkeypatch, tmp_path, make, outcome
):
    install_runtime(
        monkeypatch, RecordingConversationHandler(), power_gate=_gate(monkeypatch, make(tmp_path))
    )
    sink = _record_telemetry(monkeypatch)
    connection = await connect()

    await connection.send({"type": "text", "text": "what is on today"})
    await connection.leave()

    (turn,) = sink.turns
    assert (turn.outcome, turn.event_id, turn.request_text) == (
        outcome,
        None,
        "what is on today",
    )
    assert turn.gpu_state == ("yielded" if outcome == "refused_yielded" else "normal")


# -- A manual stop with no model (Raj's ruling, 27 Nov) --------------------------------------
# `alarm_action` reaches `host.alarm_action` through `_on_capability_message`, never through a
# turn, so it needs no model. The host here is real, over the real alarm store, scheduler and
# control, with a ring router over two recording endpoints, so "every endpoint" is what the
# router tells each sink.

ALARM_SETTINGS = AlarmSettings(
    ring_timeout_s=600.0, snooze_minutes=9, missed_grace_s=900.0, fallback_after_s=30.0
)


class RecordingRingSink:
    """One endpoint the router rings: records each stop and each `alarm_state` it is passed."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.stopped_ids: list[str] = []
        self.states: list[dict[str, object]] = []

    def present(self) -> bool:
        return True

    async def ring(self, occurrence: Occurrence, ring_timeout_s: float, *, fallback: bool) -> bool:
        return True

    async def stopped(self, occurrence_id: str) -> None:
        self.stopped_ids.append(occurrence_id)

    async def state_changed(self, payload: Mapping[str, object]) -> None:
        self.states.append(dict(payload))

    def ringing(self) -> list[object]:
        """The ids the last `alarm_state` this endpoint was passed says are ringing."""
        return [entry["alarm_id"] for entry in self.states[-1]["ringing"]]  # type: ignore[index]


class AlarmStack:
    """A real host over a real alarm store, scheduler and control, with a ringing alarm and timer.

    The occurrences are armed and fired through `AlarmRecords` as the scheduler fires them; the
    scheduler then runs, so the control takes actions, on a clock that does not move.
    """

    def __init__(self, path: Path) -> None:
        self.db = CapabilitiesDb(str(path))
        self.records = AlarmRecords(self.db)
        self.records.migrate()
        self.clock = CapabilityClock()
        self.sinks = [RecordingRingSink(DESKTOP), RecordingRingSink(DEVICE)]
        router = RingRouter(self.sinks, self.records, self.clock, ALARM_SETTINGS, UTC)
        self.scheduler = AlarmScheduler(self.records, self.clock, router, ALARM_SETTINGS, UTC)
        control = SchedulerAlarmControl(
            self.records, self.scheduler, self.clock, ALARM_SETTINGS, UTC
        )
        alarms = FakeCapability("alarms")
        self.host = CapabilityHost(
            [alarms],
            counter=ApproximateTokenCounter(),
            policy=PolicyTable.from_specs(list(alarms.tools()), None),
            secrets=SecretRegistry(),
            action_log=ActionLog(self.db),
            event_sink=RecordingEventSink(),
            clock=self.clock,
            settings=HostSettings(),
            alarm_control=control,
        )
        self.alarm_id = ""
        self.timer_id = ""

    async def start(self) -> AlarmStack:
        now = self.clock.now()
        alarm = ArmRequest(
            kind="alarm",
            fire_at=now,
            wall_time=time(now.hour, now.minute),
            duration_s=None,
            label=None,
            days=None,
        )
        timer = ArmRequest(
            kind="timer", fire_at=now, wall_time=None, duration_s=600, label=None, days=None
        )
        armed_at = now - timedelta(minutes=10)
        for request in (alarm, timer):
            result = await self.records.arm(request, at=armed_at, tz=UTC, source="fastpath")
            occurrence_id = result.occurrence.occurrence_id
            fired = await self.records.fire(
                occurrence_id, outcome="ringing", at=now, late_by_s=0.0, next_fire_at=None
            )
            assert fired
            if request.kind == "alarm":
                self.alarm_id = occurrence_id
            else:
                self.timer_id = occurrence_id
        await self.scheduler.start()
        return self

    async def close(self) -> None:
        await self.host.stop()
        await self.scheduler.stop()
        self.db.close()

    async def live(self) -> dict[str, Occurrence]:
        _, occurrences = await self.records.snapshot()
        return {o.occurrence_id: o for o in occurrences}

    async def event_endpoints(self, occurrence_id: str) -> list[tuple[str, str | None]]:
        """The `(kind, endpoint)` of each trail event after the occurrence fired."""

        def read(conn) -> list[tuple[str, str | None]]:
            sql = "SELECT kind, endpoint FROM alarm_events WHERE occurrence_id = ? ORDER BY seq"
            return [tuple(row) for row in conn.execute(sql, (occurrence_id,)).fetchall()]

        events = await self.db.run(read)
        kinds = [kind for kind, _ in events]
        return events[kinds.index("fired") + 1 :]


@pytest_asyncio.fixture
async def alarm_stack(monkeypatch, tmp_path):
    """Install the stack's host as `lifespan` leaves it, with a fresh broadcast queue."""
    built = await AlarmStack(tmp_path / "capabilities.db").start()
    monkeypatch.setattr(server, "_capability_build", CapabilityBuild(built.host, None))
    monkeypatch.setattr(server, "message_queue", asyncio.Queue())
    yield built
    await built.close()


@pytest.fixture
def no_model_runtime(monkeypatch, tmp_path):
    """A runtime with no `interaction` provider: every turn would be refused."""
    handler = RecordingConversationHandler()
    gate = _gate(monkeypatch, normal_gpu(tmp_path))
    install_runtime(monkeypatch, handler, power_gate=gate)
    assert gate.model_available() is False
    return handler


class AppSide:
    """The app's `/ws` connection, attributed to `desktop`."""

    endpoint = DESKTOP

    async def open(self, tmp_path: Path) -> None:
        self.connection = await connect()

    async def send(self, message: dict[str, object]) -> None:
        await self.connection.send(message)

    def frames(self) -> list[dict[str, object]]:
        return self.connection.ws.frames

    async def close(self) -> None:
        await self.connection.leave()


class EndpointSide:
    """A room endpoint's connection through the real device app, attributed to its name."""

    endpoint = DEVICE

    async def open(self, tmp_path: Path) -> None:
        path = tmp_path / "registry.json"
        write_registry(path, [entry(DEVICE, secret_for(1))])
        clock = ListenerClock()
        app = build_device_app(
            DeviceRegistry.load(path), server._serve_session, AuthLimiter(clock), clock
        )
        self.client = DeviceClient(app, f"Bearer {ROOM}")
        await settle()
        assert self.client.accepted

    async def send(self, message: dict[str, object]) -> None:
        self.client.send(message)
        await settle()
        await drain_capability_calls()

    def frames(self) -> list[dict[str, object]]:
        return self.client.messages()

    async def close(self) -> None:
        if not self.client.task.done():
            self.client.leave()
            await self.client.ended()


SIDES = [
    pytest.param(AppSide, id="from-the-app"),
    pytest.param(EndpointSide, id="from-an-endpoint"),
]


async def _manual(side_type, tmp_path: Path, message: dict[str, object]):
    """Send `message` from a new connection; wait for its one `alarm_action_result`.

    The session hands the message to the server on its own task, and the store writes on a
    worker thread, so the result is waited for rather than expected after one settle.
    """
    side = side_type()
    await side.open(tmp_path)
    try:
        await side.send(message)
        async with asyncio.timeout(5):
            while not [f for f in side.frames() if f["type"] == "alarm_action_result"]:
                await asyncio.sleep(0.01)
                await drain_capability_calls()
        return side, side.frames()
    finally:
        await side.close()


def _assert_no_turn(handler: RecordingConversationHandler, frames: list[dict[str, object]]) -> None:
    """No turn opened, no model call, no refusal envelope."""
    assert handler.requests == []
    assert _errors(frames) == []
    assert not [name for name in _names(frames) if name.startswith("stream_")]
    assert NO_MODEL_MESSAGE not in json.dumps(frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("side_type", SIDES)
async def test_a_manual_stop_ends_a_ringing_alarm_on_every_endpoint_with_no_model(
    no_model_runtime, alarm_stack, tmp_path, side_type
):
    message = {"type": "alarm_action", "alarm_id": alarm_stack.alarm_id, "action": "stop"}

    side, frames = await _manual(side_type, tmp_path, {**message, "request_id": "r1"})

    (result,) = (f for f in frames if f["type"] == "alarm_action_result")
    assert (result["request_id"], result["outcome"]) == ("r1", "ok")
    assert alarm_stack.alarm_id not in await alarm_stack.live()
    for sink in alarm_stack.sinks:
        assert sink.stopped_ids == [alarm_stack.alarm_id]
        assert sink.ringing() == [alarm_stack.timer_id]
    assert await alarm_stack.event_endpoints(alarm_stack.alarm_id) == [("stopped", side.endpoint)]
    _assert_no_turn(no_model_runtime, frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("side_type", SIDES)
async def test_a_manual_snooze_reschedules_a_ringing_alarm_with_no_model(
    no_model_runtime, alarm_stack, tmp_path, side_type
):
    message = {"type": "alarm_action", "alarm_id": alarm_stack.alarm_id, "action": "snooze"}

    side, frames = await _manual(side_type, tmp_path, {**message, "minutes": 5})

    (result,) = (f for f in frames if f["type"] == "alarm_action_result")
    assert result["outcome"] == "ok"
    snoozed = (await alarm_stack.live())[alarm_stack.alarm_id]
    assert snoozed.state == "snoozed"
    assert snoozed.next_fire_at == alarm_stack.clock.now() + timedelta(minutes=5)
    for sink in alarm_stack.sinks:
        assert sink.stopped_ids == [alarm_stack.alarm_id]
        assert sink.ringing() == [alarm_stack.timer_id]
    assert await alarm_stack.event_endpoints(alarm_stack.alarm_id) == [("snoozed", side.endpoint)]
    _assert_no_turn(no_model_runtime, frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("side_type", SIDES)
async def test_a_manual_stop_ends_a_ringing_timer_with_no_model(
    no_model_runtime, alarm_stack, tmp_path, side_type
):
    message = {"type": "alarm_action", "alarm_id": alarm_stack.timer_id, "action": "stop"}

    side, frames = await _manual(side_type, tmp_path, message)

    (result,) = (f for f in frames if f["type"] == "alarm_action_result")
    assert result["outcome"] == "ok"
    assert alarm_stack.timer_id not in await alarm_stack.live()
    for sink in alarm_stack.sinks:
        assert sink.stopped_ids == [alarm_stack.timer_id]
        assert sink.ringing() == [alarm_stack.alarm_id]
    assert await alarm_stack.event_endpoints(alarm_stack.timer_id) == [("stopped", side.endpoint)]
    _assert_no_turn(no_model_runtime, frames)


# -- health_status ---------------------------------------------------------------------------


async def _first_health_status(monkeypatch) -> dict:
    queue: asyncio.Queue = asyncio.Queue()
    monkeypatch.setattr(server, "message_queue", queue)
    task = asyncio.create_task(server.health_status_loop(interval_seconds=0))
    try:
        payload = await asyncio.wait_for(queue.get(), timeout=5.0)
    finally:
        task.cancel()
    return json.loads(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("build", "expected_llm"),
    [
        pytest.param(yielded_gpu, False, id="yielded"),
        pytest.param(normal_gpu, True, id="normal"),
        pytest.param(None, True, id="no-gaming-mode"),
    ],
)
async def test_health_status_llm_is_false_while_yielded(monkeypatch, tmp_path, build, expected_llm):
    monkeypatch.setattr(server, "_gpu_yield", build(tmp_path) if build is not None else None)
    monkeypatch.setattr(server, "runtime", SimpleNamespace(agent_available=True))

    payload = await _first_health_status(monkeypatch)

    assert payload == {"type": "health_status", "llm": expected_llm, "agent": True, "local": True}


@pytest.mark.asyncio
async def test_health_status_reads_no_llm_and_no_agent_before_the_runtime_is_built(monkeypatch):
    monkeypatch.setattr(server, "_gpu_yield", None)
    monkeypatch.setattr(server, "runtime", None)

    payload = await _first_health_status(monkeypatch)

    assert payload == {"type": "health_status", "llm": False, "agent": False, "local": True}


@pytest.mark.asyncio
async def test_health_status_agent_is_false_when_turns_are_answered_without_memory(monkeypatch):
    monkeypatch.setattr(server, "_gpu_yield", None)
    monkeypatch.setattr(server, "runtime", SimpleNamespace(agent_available=False))

    payload = await _first_health_status(monkeypatch)

    assert (payload["llm"], payload["agent"]) == (True, False)


# -- The boot --------------------------------------------------------------------------------


def _build_at_boot(
    monkeypatch, gpu: GpuYield | None
) -> tuple[Loaders, FakeProvider, HandlerFactory]:
    """`build_mist_runtime` with the gate `lifespan` builds, over fake loaders and provider."""
    no_device = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", no_device)
    loaders = Loaders()
    provider = FakeProvider()
    factory = HandlerFactory()
    build_mist_runtime(
        knowledge_config(),  # type: ignore[arg-type]
        voice_settings=settings(),
        llm_provider=provider,  # type: ignore[arg-type]
        handler_factory=factory,
        engine_loaders=loaders.build(),
        gpu_meter=TorchGpuMeter(lambda: no_device),
        lanes=inline_lanes(),
        power_gate=_gate(monkeypatch, gpu),
        torch_loader=lambda: no_device,
    )
    return loaders, provider, factory


def test_a_boot_with_the_marker_present_builds_no_cuda_engine_and_skips_the_warmup(
    monkeypatch, tmp_path
):
    """Main's `load_all_models(yielded=True)`: no GPU model, no LLM warm-up, embeddings warmed."""
    loaders, provider, factory = _build_at_boot(monkeypatch, yielded_gpu(tmp_path))

    assert loaders.calls, "the CPU engines still load"
    assert not [call for call in loaders.calls if call.endswith("@cuda")]
    assert provider.warmups == []
    assert factory.embedder.warmed == 1


def test_a_boot_without_the_marker_tries_cuda_first_and_warms_the_llm(monkeypatch, tmp_path):
    loaders, provider, factory = _build_at_boot(monkeypatch, normal_gpu(tmp_path))

    assert [call for call in loaders.calls if call.endswith("@cuda")]
    assert len(provider.warmups) == 1
    assert factory.embedder.warmed == 1


# -- The memory reranker in gaming mode --------------------------------------------------------
#
# The real `RerankerLoader` and `CrossEncoderReranker` over a fake model factory whose load
# blocks until the test lets it finish, published as `lifespan` publishes it, with the speech
# engines faked on `server.runtime`.


class SpeechEngines:
    """`server.runtime` for the GPU callbacks: records each call, and can hold the reload."""

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls
        self.hold_reload: threading.Event | None = None
        self.in_reload = threading.Event()

    def release_gpu_engines(self) -> int:
        self.calls.append("speech.release")
        return 0

    def reload_gpu_engines(self) -> None:
        self.in_reload.set()
        if self.hold_reload is not None:
            assert self.hold_reload.wait(WAIT_S)
        self.calls.append("speech.reload")


class RecordingLoader:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def release(self) -> None:
        self.calls.append(f"loader.release wanted={server._gpu_engines_wanted}")

    def request_load(self) -> None:
        self.calls.append(f"loader.request_load wanted={server._gpu_engines_wanted}")


@pytest.fixture
def gpu_state(monkeypatch):
    """No runtime and no read path published, with the GPU wanted, restored afterwards."""
    monkeypatch.setattr(server, "runtime", None)
    monkeypatch.setattr(server, "_memory_read_path", None)
    monkeypatch.setattr(server, "_gpu_engines_wanted", True)


def _read_path(tmp_path: Path, factory: BlockingFactory) -> SimpleNamespace:
    reranker = unloaded_reranker(tmp_path, factory)
    loader = RerankerLoader(reranker, load_executor(), device="cuda")
    return SimpleNamespace(loader=loader, reranker=reranker)


def _settle(read_path: SimpleNamespace) -> None:
    drain(read_path.loader._executor)


def test_release_frees_the_speech_engines_then_the_reranker(gpu_state, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(server, "runtime", SpeechEngines(calls))
    monkeypatch.setattr(server, "_memory_read_path", SimpleNamespace(loader=RecordingLoader(calls)))

    server._release_gpu_engines()

    assert calls == ["speech.release", "loader.release wanted=False"]
    assert server._gpu_engines_wanted is False


def test_reload_returns_with_the_speech_engines_before_the_reranker_loads(
    gpu_state, monkeypatch, tmp_path
):
    calls: list[str] = []
    monkeypatch.setattr(server, "runtime", SpeechEngines(calls))
    monkeypatch.setattr(server, "_gpu_engines_wanted", False)
    factory = BlockingFactory()
    read_path = _read_path(tmp_path, factory)
    server._publish_memory_read_path(read_path)  # type: ignore[arg-type]

    server._reload_gpu_engines()
    factory.wait_started()

    # Returned while the load is still blocked.
    assert calls == ["speech.reload"]
    assert server._gpu_engines_wanted is True
    assert not is_loaded(read_path.reranker)
    factory.finish_one()
    _settle(read_path)
    assert is_loaded(read_path.reranker)
    read_path.loader.close()


@pytest.mark.asyncio
async def test_a_failed_reranker_load_logs_one_error_and_gaming_mode_keeps_polling(
    gpu_state, monkeypatch, tmp_path, caplog
):
    _marker(tmp_path).write_text('{"v": 1}', encoding="utf-8")
    gpu = GpuYield(
        _marker(tmp_path), server._release_gpu_engines, server._reload_gpu_engines, poll_s=2.0
    )
    monkeypatch.setattr(server, "_gpu_engines_wanted", not gpu.is_yielded())
    factory = BlockingFactory(block=False)
    factory.fail = True
    read_path = _read_path(tmp_path, factory)
    server._publish_memory_read_path(read_path)  # type: ignore[arg-type]
    _marker(tmp_path).unlink()

    with caplog.at_level(logging.ERROR):
        await gpu.poll_once()
        _settle(read_path)

    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "MIST_MEMORY_RERANK_DEVICE=cpu" in errors[0].getMessage()
    assert gpu.state() == "normal"
    assert not is_loaded(read_path.reranker)
    read_path.loader.close()


@pytest.mark.parametrize("publish_during_the_speech_reload", [True, False])
def test_a_resume_running_while_the_read_path_is_published_ends_loaded(
    gpu_state, monkeypatch, tmp_path, publish_during_the_speech_reload
):
    calls: list[str] = []
    speech = SpeechEngines(calls)
    monkeypatch.setattr(server, "runtime", speech)
    # Booted yielded: publishing alone would load nothing.
    monkeypatch.setattr(server, "_gpu_engines_wanted", False)
    factory = BlockingFactory(block=False)
    read_path = _read_path(tmp_path, factory)

    if publish_during_the_speech_reload:
        # Publishing lands before the callback's flag step.
        speech.hold_reload = threading.Event()
        resuming = threading.Thread(target=server._reload_gpu_engines)
        resuming.start()
        assert speech.in_reload.wait(WAIT_S)
        server._publish_memory_read_path(read_path)  # type: ignore[arg-type]
        speech.hold_reload.set()
        resuming.join(WAIT_S)
    else:
        # The callback's flag step lands before publishing.
        server._reload_gpu_engines()
        server._publish_memory_read_path(read_path)  # type: ignore[arg-type]
    _settle(read_path)

    assert is_loaded(read_path.reranker)
    assert factory.calls == 1
    read_path.loader.close()


@pytest.mark.asyncio
async def test_a_yield_during_the_startup_load_leaves_the_reranker_released(gpu_state, tmp_path):
    gpu = GpuYield(
        _marker(tmp_path), server._release_gpu_engines, server._reload_gpu_engines, poll_s=2.0
    )
    factory = BlockingFactory()
    read_path = _read_path(tmp_path, factory)
    server._publish_memory_read_path(read_path)  # type: ignore[arg-type]
    factory.wait_started()

    _marker(tmp_path).write_text('{"v": 1}', encoding="utf-8")
    await gpu.poll_once()
    factory.finish_one()
    _settle(read_path)

    assert gpu.state() == "yielded"
    assert not is_loaded(read_path.reranker)
    read_path.loader.close()


@pytest.mark.asyncio
async def test_resume_yield_and_resume_within_one_load_leave_it_loaded(
    gpu_state, monkeypatch, tmp_path
):
    _marker(tmp_path).write_text('{"v": 1}', encoding="utf-8")
    gpu = GpuYield(
        _marker(tmp_path), server._release_gpu_engines, server._reload_gpu_engines, poll_s=2.0
    )
    monkeypatch.setattr(server, "_gpu_engines_wanted", not gpu.is_yielded())
    factory = BlockingFactory()
    read_path = _read_path(tmp_path, factory)
    server._publish_memory_read_path(read_path)  # type: ignore[arg-type]

    _marker(tmp_path).unlink()
    await gpu.poll_once()
    factory.wait_started()
    _marker(tmp_path).write_text('{"v": 1}', encoding="utf-8")
    await gpu.poll_once()
    _marker(tmp_path).unlink()
    await gpu.poll_once()
    factory.finish_one()
    factory.wait_started()
    factory.finish_one()
    _settle(read_path)

    assert gpu.state() == "normal"
    assert is_loaded(read_path.reranker)
    read_path.loader.close()


@pytest.mark.asyncio
async def test_a_backend_that_boots_yielded_loads_the_reranker_at_the_first_resume(
    gpu_state, monkeypatch, tmp_path
):
    _marker(tmp_path).write_text('{"v": 1}', encoding="utf-8")
    gpu = GpuYield(
        _marker(tmp_path), server._release_gpu_engines, server._reload_gpu_engines, poll_s=2.0
    )
    # As `lifespan` sets it when it builds the watcher.
    monkeypatch.setattr(server, "_gpu_engines_wanted", not gpu.is_yielded())
    factory = BlockingFactory(block=False)
    read_path = _read_path(tmp_path, factory)

    server._publish_memory_read_path(read_path)  # type: ignore[arg-type]
    _settle(read_path)

    assert factory.calls == 0

    _marker(tmp_path).unlink()
    await gpu.poll_once()
    _settle(read_path)

    assert is_loaded(read_path.reranker)
    read_path.loader.close()


def test_lifespan_reads_the_flag_from_the_watcher_when_it_builds_it():
    source = inspect.getsource(server.lifespan)

    build = source.index("_gpu_yield = _build_gpu_yield(")
    flag = source.index("_gpu_engines_wanted = _gpu_yield is None or not _gpu_yield.is_yielded()")
    poll = source.index("_gpu_yield.run_forever()")

    assert build < flag < poll
