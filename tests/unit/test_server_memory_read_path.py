"""The server's memory read path: `_start_memory_read_path`, publishing, and the shutdown order.

Most tests drive the helpers `lifespan` calls with fakes, as `test_server_catchup_lifecycle.py`
does. The order tests at the end run the real `lifespan` on `lifespan_harness` from
`test_server_health_wiring.py`, with the dispatcher's start and the read path's build faked, and
record what each step of startup and shutdown saw.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from types import SimpleNamespace

import pytest

from backend import server
from backend.errors import MemoryConfigError, MemoryIndexError, MemoryRerankError
from backend.memory.models import ServingProfile
from backend.realtime.degraded import DirectResponder
from tests.unit.test_server_health_wiring import (  # noqa: F401 -- the fixture
    FakeIdleDispatcher,
    lifespan_harness,
)


class Recorder:
    """One list of calls shared by every fake, each with the thread it ran on."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.threads: dict[str, threading.Thread] = {}

    def add(self, name: str) -> None:
        self.calls.append(name)
        self.threads[name] = threading.current_thread()


class FakeLoader:
    def __init__(self, recorder: Recorder) -> None:
        self.recorder = recorder

    def request_load(self) -> None:
        self.recorder.add("request_load")

    def release(self) -> None:
        self.recorder.add("release")


class FakeMemoryRuntime:
    def __init__(self, recorder: Recorder) -> None:
        self.recorder = recorder
        self.dirty = 0

    async def start(self) -> None:
        self.recorder.add("start")

    def mark_dirty(self) -> None:
        self.dirty += 1


class FakeDispatcher:
    def __init__(self, recorder: Recorder) -> None:
        self.recorder = recorder
        self.listeners: list[object] = []

    def add_apply_listener(self, listener: object) -> None:
        self.recorder.add("listener")
        self.listeners.append(listener)


def fake_read_path(recorder: Recorder) -> SimpleNamespace:
    return SimpleNamespace(
        fetcher=SimpleNamespace(name="fetcher"),
        runtime=FakeMemoryRuntime(recorder),
        loader=FakeLoader(recorder),
    )


def note_path_for(session_id: str, first_utterance: str, first_day: str) -> str | None:
    return None


def handler(recorder: Recorder | None = None, **overrides: object) -> SimpleNamespace:
    """The live handler's fields the read path is built from; `attached` records each attach."""
    attached: list[tuple[object, object]] = []

    def attach_memory_read_path(fetcher: object, serving: object) -> None:
        attached.append((fetcher, serving))
        if recorder is not None:
            recorder.add("attach")

    fields: dict[str, object] = {
        "attached": attached,
        "attach_memory_read_path": attach_memory_read_path,
        "event_store": SimpleNamespace(name="event-store"),
        "graph_store": SimpleNamespace(
            connection=SimpleNamespace(name="connection"),
            embedding_generator=SimpleNamespace(name="embedder"),
        ),
        "_prompt_counter": SimpleNamespace(name="counter"),
        "_context_budget_config": SimpleNamespace(delta_placement="system_tail"),
        "_session_origin": "real",
        "derive_session_note_path": note_path_for,
        "_resolve_user_profile_path": lambda: None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def runtime_for(conversation_handler: object | None, responder: object | None = None):
    return SimpleNamespace(
        conversation_handler=conversation_handler,
        responder=responder if responder is not None else conversation_handler,
    )


def config(*, enabled: bool = True) -> SimpleNamespace:
    return SimpleNamespace(memory=SimpleNamespace(enabled=enabled))


@pytest.fixture
def recorder(monkeypatch) -> Recorder:
    """A fresh recorder, with the builder and the graph executor faked and the globals reset."""
    rec = Recorder()
    rec.kwargs = {}  # type: ignore[attr-defined]
    rec.read_path = fake_read_path(rec)  # type: ignore[attr-defined]

    def build(knowledge_config, **kwargs):
        rec.add("build")
        rec.kwargs.update(kwargs)  # type: ignore[attr-defined]
        return rec.read_path  # type: ignore[attr-defined]

    def build_graph_executor(knowledge_config, connection):
        return SimpleNamespace(executor_over=connection)

    monkeypatch.setattr(server, "build_memory_read_path", build)
    monkeypatch.setattr(server, "build_graph_executor", build_graph_executor)
    monkeypatch.setattr(server, "_memory_read_path", None)
    monkeypatch.setattr(server, "_gpu_engines_wanted", True)
    return rec


async def start(runtime, *, dispatcher=None, knowledge_config=None, sidecar=None):
    return await server._start_memory_read_path(
        runtime,
        knowledge_config or config(),
        level=lambda: "full",
        vault_sidecar=sidecar,
        dispatcher=dispatcher,
    )


def direct_responder() -> DirectResponder:
    return DirectResponder.__new__(DirectResponder)


@pytest.mark.parametrize(
    ("runtime", "knowledge_config"),
    [
        (runtime_for(handler()), config(enabled=False)),
        (runtime_for(None, direct_responder()), config()),
        (runtime_for(handler(event_store=None)), config()),
        (runtime_for(handler(graph_store=None)), config()),
    ],
    ids=["memory-off", "direct-responder", "no-event-store", "no-graph-store"],
)
@pytest.mark.asyncio
async def test_returns_none_with_one_warning(recorder, caplog, runtime, knowledge_config):
    with caplog.at_level(logging.WARNING, logger="backend.server"):
        result = await start(runtime, knowledge_config=knowledge_config)

    assert result is None
    assert recorder.calls == []
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1
    live = runtime.conversation_handler
    if live is not None:
        assert live.attached == []


@pytest.mark.asyncio
async def test_builds_off_the_loop_publishes_starts_listens_then_attaches(recorder):
    live = handler(recorder)
    dispatcher = FakeDispatcher(recorder)
    sidecar = SimpleNamespace(name="sidecar")
    loop_thread = threading.current_thread()

    result = await start(runtime_for(live), dispatcher=dispatcher, sidecar=sidecar)

    assert result is recorder.read_path
    assert recorder.calls == ["build", "request_load", "start", "listener", "attach"]
    [(fetcher, serving)] = live.attached
    assert fetcher is recorder.read_path.fetcher
    assert serving() == ServingProfile("full", "top")
    assert recorder.threads["build"] is not loop_thread
    assert recorder.threads["request_load"] is not loop_thread
    assert server._memory_read_path is recorder.read_path
    kwargs = recorder.kwargs
    assert kwargs["graph_executor"].executor_over is live.graph_store.connection
    assert kwargs["embedding_generator"] is live.graph_store.embedding_generator
    assert kwargs["event_store"] is live.event_store
    assert kwargs["counter"] is live._prompt_counter
    assert kwargs["placement"] == "system_tail"
    assert kwargs["note_path_for"] is note_path_for
    assert kwargs["session_origin"] == "real"
    assert kwargs["vault_sidecar"] is sidecar
    assert kwargs["load_reranker"] is False

    await dispatcher.listeners[0](SimpleNamespace())

    assert recorder.read_path.runtime.dirty == 1


@pytest.mark.asyncio
async def test_the_attached_resolver_reads_the_power_level_at_each_call(recorder):
    live = handler(recorder)
    levels = iter(["full", "low", "off"])

    await server._start_memory_read_path(
        runtime_for(live),
        config(),
        level=lambda: next(levels),
        vault_sidecar=None,
        dispatcher=None,
    )

    [(_, serving)] = live.attached
    assert [serving().level for _ in range(3)] == ["full", "low", "off"]


@pytest.mark.asyncio
async def test_a_read_path_without_a_runtime_is_still_attached(recorder):
    recorder.read_path.runtime = None
    live = handler(recorder)

    await start(runtime_for(live))

    assert recorder.calls == ["build", "request_load", "attach"]
    assert live.attached[0][0] is recorder.read_path.fetcher


@pytest.mark.asyncio
async def test_publishing_while_the_gpu_is_not_wanted_requests_no_load(recorder, monkeypatch):
    monkeypatch.setattr(server, "_gpu_engines_wanted", False)

    await start(runtime_for(handler()))

    assert recorder.calls == ["build", "start"]
    assert server._memory_read_path is recorder.read_path


@pytest.mark.parametrize(("has_dispatcher", "periodic"), [(False, True), (True, False)])
@pytest.mark.asyncio
async def test_refreshes_on_the_timer_only_without_a_dispatcher(recorder, has_dispatcher, periodic):
    dispatcher = FakeDispatcher(recorder) if has_dispatcher else None

    await start(runtime_for(handler()), dispatcher=dispatcher)

    assert recorder.kwargs["refresh_periodic"] is periodic


@pytest.mark.asyncio
async def test_a_config_error_propagates(recorder, monkeypatch):
    def build(knowledge_config, **kwargs):
        raise MemoryConfigError("on with a shadow-only model")

    monkeypatch.setattr(server, "build_memory_read_path", build)

    with pytest.raises(MemoryConfigError):
        await start(runtime_for(handler()))


@pytest.mark.asyncio
async def test_an_unknown_placement_raises_naming_it_before_any_build(recorder):
    live = handler(_context_budget_config=SimpleNamespace(delta_placement="system_head"))

    with pytest.raises(MemoryConfigError, match="'system_head'"):
        await start(runtime_for(live))

    assert recorder.calls == []
    assert server._memory_read_path is None


@pytest.mark.parametrize("error", [MemoryIndexError, MemoryRerankError])
@pytest.mark.asyncio
async def test_an_index_or_reranker_error_logs_one_error_and_returns_none(
    recorder, monkeypatch, caplog, error
):
    def build(knowledge_config, **kwargs):
        raise error("cannot build")

    monkeypatch.setattr(server, "build_memory_read_path", build)
    live = handler()

    with caplog.at_level(logging.ERROR, logger="backend.server"):
        result = await start(runtime_for(live))

    assert result is None
    assert server._memory_read_path is None
    assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 1
    assert live.attached == []


def test_publishing_waits_for_the_lock(recorder):
    read_path = fake_read_path(recorder)

    with server._gpu_engines_lock:
        publishing = threading.Thread(target=server._publish_memory_read_path, args=(read_path,))
        publishing.start()
        publishing.join(0.2)
        assert publishing.is_alive()
        assert server._memory_read_path is None
    publishing.join(5)

    assert server._memory_read_path is read_path
    assert recorder.calls == ["request_load"]


def test_taking_the_read_path_leaves_none_for_a_later_resume(recorder, monkeypatch):
    monkeypatch.setattr(server, "runtime", None)
    read_path = fake_read_path(recorder)
    server._publish_memory_read_path(read_path)
    recorder.calls.clear()

    taken = server._publish_memory_read_path(None)
    server._reload_gpu_engines()

    assert taken is read_path
    assert server._memory_read_path is None
    assert recorder.calls == []


# -- The order in the real `lifespan` ------------------------------------------------------------


def _gpu_yield_task() -> asyncio.Task:
    (task,) = (t for t in asyncio.all_tasks() if t.get_name() == "gpu-yield")
    return task


class OrderedRuntime:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def start(self) -> None:
        self.events.append("read path started")

    def mark_dirty(self) -> None:
        return None


class OrderedReadPath:
    """The built read path: records, as it closes, what shutdown had done by then."""

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.fetcher = SimpleNamespace(name="fetcher")
        self.runtime = OrderedRuntime(events)
        self.loader = SimpleNamespace(request_load=lambda: None, release=lambda: None)
        self.published_at_close: object = "not closed"
        self.gpu_yield_cancels_at_close: int | None = None

    async def aclose(self) -> None:
        await asyncio.sleep(0)
        self.published_at_close = server._memory_read_path
        self.gpu_yield_cancels_at_close = _gpu_yield_task().cancelling()
        self.events.append("read path closed")


class OrderedDispatcher(FakeIdleDispatcher):
    """The started dispatcher: records its listener, and as its stop ends, what was published."""

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.listeners: list[object] = []
        self.published_at_stop: object = "not stopped"

    def add_apply_listener(self, listener: object) -> None:
        self.events.append("listener added")
        self.listeners.append(listener)

    async def stop(self) -> None:
        await asyncio.sleep(0)
        self.published_at_stop = server._memory_read_path
        self.events.append("dispatcher stopped")


@pytest.fixture
def ordered_lifespan(lifespan_harness, monkeypatch, tmp_path):  # noqa: F811 -- the fixture
    """`lifespan_harness` with a handler the read path can be built over, and gaming mode on.

    The dispatcher's start and the read path's build are faked; `_start_memory_read_path` and
    `_publish_memory_read_path` run for real. `MIST_OPS_DIR` is set, so the gpu-yield task
    exists; with no marker in it the poll stays `normal`.
    """
    events: list[str] = []
    read_path = OrderedReadPath(events)
    dispatcher = OrderedDispatcher(events)
    built_kwargs: dict[str, object] = {}

    async def start_dispatcher(start):
        events.append("dispatcher started")
        return dispatcher

    def build(knowledge_config, **kwargs):
        events.append("read path built")
        built_kwargs.update(kwargs)
        return read_path

    monkeypatch.setattr(server, "_start_extraction_dispatcher_recording_failure", start_dispatcher)
    monkeypatch.setattr(server, "build_memory_read_path", build)
    monkeypatch.setattr(server, "build_graph_executor", lambda config, connection: object())
    monkeypatch.setattr(server, "_memory_read_path", None)
    monkeypatch.setattr(server, "_gpu_engines_wanted", server._gpu_engines_wanted)
    monkeypatch.setenv("MIST_MEMORY_ENABLED", "true")
    monkeypatch.setenv("MIST_OPS_DIR", str(tmp_path))
    live = lifespan_harness.handler
    for name, value in vars(handler()).items():
        setattr(live, name, value)
    live.attach_memory_read_path = lambda fetcher, serving: events.append("read path attached")
    lifespan_harness.configure(tts_enabled=False)
    return SimpleNamespace(
        events=events, read_path=read_path, dispatcher=dispatcher, built_kwargs=built_kwargs
    )


@pytest.mark.asyncio
async def test_lifespan_starts_the_read_path_after_the_dispatcher_and_hands_it_over(
    ordered_lifespan,
):
    async with server.lifespan(server.app):
        published = server._memory_read_path
        events = list(ordered_lifespan.events)

    assert events == [
        "dispatcher started",
        "read path built",
        "read path started",
        "listener added",
        "read path attached",
    ]
    assert published is ordered_lifespan.read_path
    # The read path got the started dispatcher: it listens on it and refreshes only on its marks.
    assert len(ordered_lifespan.dispatcher.listeners) == 1
    assert ordered_lifespan.built_kwargs["refresh_periodic"] is False


@pytest.mark.asyncio
async def test_lifespan_stops_the_dispatcher_takes_closes_then_cancels_the_gpu_yield(
    ordered_lifespan,
):
    async with server.lifespan(server.app):
        gpu_yield = _gpu_yield_task()
        del ordered_lifespan.events[:]

    read_path = ordered_lifespan.read_path
    assert ordered_lifespan.events == ["dispatcher stopped", "read path closed"]
    # Still published when the dispatcher's stop ended, so the take came after it ...
    assert ordered_lifespan.dispatcher.published_at_stop is read_path
    # ... and taken (published None) before `aclose` ran.
    assert read_path.published_at_close is None
    # The gpu-yield task was not yet cancelled while the read path closed, and is after.
    assert read_path.gpu_yield_cancels_at_close == 0
    assert gpu_yield.cancelled()
    assert server._memory_read_path is None
