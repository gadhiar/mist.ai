"""A Neo4j connection the recall eval can point at a real graph without being able to write to it.

The knowledge tools read the graph the way the server does, so a run against a real graph has
to be unable to change it. Two layers refuse a write: every session opens with
`default_access_mode=READ_ACCESS`, so the server rejects a write Cypher statement, and the
write entry points (`execute_write` on the connection, `execute_query` on the driver, which opens
its own session, and `execute_write` and `write_transaction` on a session) raise
`GraphWriteRefusedError` before anything reaches the driver. The eval isolation check of
`Neo4jConnection.connect` still runs first.
"""

from __future__ import annotations

from typing import Any

from backend.errors import MistError
from backend.knowledge.storage.neo4j_connection import Neo4jConnection

from . import HarnessError

_REFUSAL = "the naturalness eval opens the graph read-only"


class GraphWriteRefusedError(HarnessError):
    """Something tried to write through the read-only graph connection."""


def _refuse(*_args: Any, **_kwargs: Any) -> Any:
    raise GraphWriteRefusedError(_REFUSAL)


class _ReadOnlySession:
    """A driver session whose write entry points raise; reads pass through."""

    def __init__(self, session: Any) -> None:
        self._session = session

    def __enter__(self) -> _ReadOnlySession:
        self._session.__enter__()
        return self

    def __exit__(self, *exc: object) -> Any:
        return self._session.__exit__(*exc)

    execute_write = _refuse
    write_transaction = _refuse

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


class _ReadOnlyDriver:
    """A driver whose every session opens in read access mode."""

    def __init__(self, driver: Any) -> None:
        self._driver = driver

    def session(self, **kwargs: Any) -> _ReadOnlySession:
        from neo4j import READ_ACCESS

        kwargs["default_access_mode"] = READ_ACCESS
        return _ReadOnlySession(self._driver.session(**kwargs))

    # The driver's own `execute_query` opens a write-routed session outside `session()`.
    execute_query = _refuse

    def __getattr__(self, name: str) -> Any:
        return getattr(self._driver, name)


class ReadOnlyConnection(Neo4jConnection):
    """`Neo4jConnection` with the eval isolation check kept and every write refused."""

    def connect(self) -> None:
        """Connect as the parent does (isolation check first), then wrap the driver."""
        super().connect()
        if self._driver is not None and not isinstance(self._driver, _ReadOnlyDriver):
            self._driver = _ReadOnlyDriver(self._driver)  # type: ignore[assignment]

    def execute_write(self, query: str, params: dict | None = None) -> list[dict]:
        """Refuse: the eval never writes to the graph."""
        raise GraphWriteRefusedError(_REFUSAL)


def connect_from_env() -> ReadOnlyConnection:
    """A connected read-only connection to the graph the `NEO4J_*` environment names.

    Raises:
        HarnessError: The isolation check refuses the endpoint, or the connection fails.
    """
    from backend.knowledge.config import Neo4jConfig
    from backend.knowledge.eval_isolation import EvalIsolationError

    connection = ReadOnlyConnection(Neo4jConfig.from_env())
    try:
        connection.connect()
    except (MistError, EvalIsolationError) as exc:
        raise HarnessError(f"--graph-readonly does not connect: {exc}") from exc
    return connection
