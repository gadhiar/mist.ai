"""Tests for `scripts/daily/instance.py`: switch, up, down, status and backup arming.

Every Docker call goes through the injected runner, every sleep and poll through an injected
clock, and every HTTP read through an injected fetcher, so no test needs Docker, sleeps or
reaches a network. Instance roots and the registry live under `tmp_path`.
"""

from __future__ import annotations

import ast
import http.server
import json
import os
import re
import threading
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts.daily import instance

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "daily" / "instance.py"
README = REPO_ROOT / "deploy" / "daily" / "README.md"
HEALTH = REPO_ROOT / "backend" / "health.py"

FIXED_NOW = datetime(2026, 10, 23, 9, 30, 5, tzinfo=UTC)
TAG = "daily-2026.10.23"
OLD_TAG = "daily-2026.10.01"
IMAGE_ID = "sha256:" + "a" * 64
OLD_IMAGE_ID = "sha256:" + "c" * 64
OTHER_ID = "sha256:" + "b" * 64
SHA = "0123456789abcdef0123456789abcdef01234567"
MARKER = ".mist-live-instance"
DOCKER_INFO = ("docker", "info", "--format", "{{.ServerVersion}}")
NETWORK_INSPECT = ("docker", "network", "inspect", "mist-llm-share")
NETWORK_CREATE = ("docker", "network", "create", "mist-llm-share")
INSPECT_FORMAT = "{{.Name}} {{.Image}} {{json .Config.Labels}}"


class FakeRunner:
    """Answers each exact argv with a canned result and records every call.

    A list answers successive calls in order and then repeats its last entry. An argv with no
    canned answer fails the test, so every Docker call a command makes is one the test expected.
    `events`, when shared with the clock, records calls and sleeps in one order.
    """

    def __init__(self, responses=None, events: list | None = None, on_call=None):
        self.responses = dict(responses or {})
        self.calls: list[list[str]] = []
        self.events = events if events is not None else []
        self.on_call = on_call

    def __call__(self, argv, *, stdin=None):
        self.calls.append(list(argv))
        self.events.append(("run", list(argv)))
        if self.on_call is not None:
            self.on_call(list(argv))
        key = tuple(argv)
        if key not in self.responses:
            raise AssertionError(f"unexpected command: {list(argv)}")
        answer = self.responses[key]
        if isinstance(answer, list):
            return answer.pop(0) if len(answer) > 1 else answer[0]
        return answer


class FakeClock:
    """Monotonic time that only moves when the code sleeps."""

    def __init__(self, events: list | None = None):
        self.now = 1000.0
        self.sleeps: list[float] = []
        self.events = events if events is not None else []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.events.append(("sleep", seconds))
        self.now += seconds


class FakeFetch:
    """Answers URLs with canned bytes, or raises `OSError` for an unknown one."""

    def __init__(self, pages: dict[str, bytes] | None = None):
        self.pages = dict(pages or {})
        self.urls: list[str] = []

    def __call__(self, url: str, timeout: float) -> bytes:
        self.urls.append(url)
        if url not in self.pages:
            raise OSError(f"connection refused: {url}")
        return self.pages[url]


def ok(stdout: bytes | str = b"") -> instance.CommandResult:
    if isinstance(stdout, str):
        stdout = stdout.encode()
    return instance.CommandResult(returncode=0, stdout=stdout, stderr=b"")


def fail(code: int = 1, stderr: bytes = b"boom") -> instance.CommandResult:
    return instance.CommandResult(returncode=code, stdout=b"", stderr=stderr)


@pytest.fixture(autouse=True)
def registry(tmp_path, monkeypatch) -> Path:
    """Point the registry at a scratch file so no test can read `~/.mist/live-instances`."""
    path = tmp_path / "registry" / "live-instances"
    monkeypatch.setenv("MIST_LIVE_INSTANCES_FILE", str(path))
    return path


@pytest.fixture
def home(tmp_path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path


@dataclass
class Root:
    path: Path
    instance: str
    project: str

    @property
    def env(self) -> Path:
        return self.path / "daily.env"

    @property
    def ops(self) -> Path:
        return self.path / "ops"

    def compose_file(self, tag: str = TAG) -> Path:
        return self.path / "release" / tag / "deploy" / "daily" / "compose.yml"

    def base(self, tag: str = TAG) -> list[str]:
        return [
            "docker",
            "compose",
            "-p",
            self.project,
            "-f",
            str(self.compose_file(tag)),
            "--env-file",
            str(self.env),
        ]


def add_release(root: Root, tag: str, image_id: str = IMAGE_ID, scripts: dict | None = None):
    compose = root.compose_file(tag)
    compose.parent.mkdir(parents=True, exist_ok=True)
    compose.write_text("name: mist-daily\n", encoding="utf-8")
    # Every test release carries the LoRA overlay, as a release from this source does, so the
    # cases with `LLM_LORA_FILE` unset show the variable, not the file, keeps it off.
    (compose.parent / "compose.lora.yml").write_text("services: {}\n", encoding="utf-8")
    daily = root.path / "release" / tag / "scripts" / "daily"
    daily.mkdir(parents=True, exist_ok=True)
    for name, data in (scripts or {}).items():
        (daily / name).write_bytes(data)
    record = {"tag": tag, "commit": SHA, "image_id": image_id, "built_at": "2026-10-23T09:00:00Z"}
    (root.ops / f"release-{tag}.json").write_text(json.dumps(record), encoding="utf-8")


def make_root(
    tmp_path: Path,
    registry: Path,
    *,
    name: str = "daily",
    instance_name: str = "daily",
    tag: str = TAG,
    backup: str | None = None,
    extra: str = "",
) -> Root:
    path = (tmp_path / "instances" / name).resolve()
    for sub in (
        "state",
        "mist-memory",
        "logs",
        "ops",
        "models",
        "release",
        "retired",
        "bin",
        "secrets",
    ):
        (path / sub).mkdir(parents=True, exist_ok=True)
    marker = json.dumps({"v": 1, "instance": instance_name, "created_at": "2026-10-01T00:00:00Z"})
    for directory in (path, path / "state", path / "mist-memory"):
        (directory / MARKER).write_text(marker + "\n", encoding="utf-8")
    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.open("a", encoding="utf-8") as handle:
        handle.write(f"{path}\n")
    lines = [
        "# daily.env for a test instance",
        f"MIST_RELEASE_TAG={tag}",
        f"MIST_DAILY_ROOT={path.as_posix()}",
        f"MIST_INSTANCE_NAME={instance_name}",
        "NEO4J_PASSWORD=<neo4j-password>",
        "MIST_DAILY_NEO4J_VOLUME=placeholder-volume",
        f"MODELS_DIR={(path / 'models').as_posix()}",
    ]
    if backup is not None:
        lines.append(f"MIST_BACKUP_HOST_PATH={backup}")
    text = "\n".join(lines) + "\n" + extra
    (path / "daily.env").write_text(text, encoding="utf-8", newline="")
    root = Root(path=path, instance=instance_name, project=f"mist-{instance_name}")
    add_release(root, tag)
    return root


@pytest.fixture
def backup_dir(tmp_path) -> Path:
    path = (tmp_path / "backups").resolve()
    path.mkdir()
    return path


@pytest.fixture
def daily(tmp_path, registry, backup_dir) -> Root:
    return make_root(tmp_path, registry, backup=str(backup_dir))


@pytest.fixture
def make_ctx(home):
    def _make(runner=None, clock: FakeClock | None = None, fetch=None) -> instance.Context:
        clock = clock if clock is not None else FakeClock()
        return instance.Context(
            runner=runner if runner is not None else FakeRunner(),
            clock=lambda: FIXED_NOW,
            home=home,
            script_path=SCRIPT,
            sleep=clock.sleep,
            monotonic=clock.monotonic,
            fetch=fetch if fetch is not None else FakeFetch(),
        )

    return _make


def run(ctx: instance.Context, *argv: str) -> int:
    return instance.main(list(argv), ctx)


def image_inspect(tag: str) -> tuple[str, ...]:
    return ("docker", "image", "inspect", "--format", "{{.Id}}", f"mist-backend:{tag}")


def project_ps(project: str) -> tuple[str, ...]:
    return (
        "docker",
        "ps",
        "--all",
        "--quiet",
        "--no-trunc",
        "--filter",
        f"label=com.docker.compose.project={project}",
    )


def container_inspect(cid: str) -> tuple[str, ...]:
    return ("docker", "inspect", "--format", INSPECT_FORMAT, cid)


def inspect_line(name: str, image_id: str, labels: dict) -> instance.CommandResult:
    return ok(f"/{name} {image_id} {json.dumps(labels)}\n")


def labels_for(root: Root, service: str, config_file: str | None = None) -> dict:
    return {
        "com.docker.compose.project": root.project,
        "com.docker.compose.service": service,
        "com.docker.compose.project.config_files": config_file or str(root.compose_file()),
        "org.opencontainers.image.revision": SHA,
    }


def containers_responses(root: Root, mismatched: dict[str, str] | None = None) -> dict:
    """The listing and inspection of the project's three containers."""
    mismatched = mismatched or {}
    responses: dict = {}
    ids = []
    for service in ("mist-neo4j", "mist-llm", "mist-backend"):
        cid = f"id-{service}"
        ids.append(cid)
        labels = labels_for(root, service, mismatched.get(service))
        responses[container_inspect(cid)] = inspect_line(
            f"{root.project}-{service}-1", IMAGE_ID, labels
        )
    responses[project_ps(root.project)] = ok("\n".join(ids) + "\n")
    return responses


def extraction_label_ps(project: str, service: str) -> tuple[str, ...]:
    return (
        *project_ps(project),
        "--filter",
        f"label=com.docker.compose.service={service}",
    )


def up_responses(root: Root, services=("mist-neo4j", "mist-llm", "mist-backend")) -> dict:
    responses = {
        DOCKER_INFO: ok("27.0.0\n"),
        image_inspect(TAG): ok(IMAGE_ID + "\n"),
        NETWORK_INSPECT: ok("[]"),
        (*root.base(), "up", "-d", *services): ok(),
        (*root.base(), "--profile", "backup", "up", "-d", "mist-backup"): ok(),
        # `switch` lists the extraction containers by label before it moves daily.env; these
        # releases predate night extraction, so `up` itself makes no extraction call.
        extraction_label_ps(root.project, "mist-extraction-llm"): ok(),
        extraction_label_ps(root.project, "mist-extraction"): ok(),
    }
    responses.update(containers_responses(root))
    return responses


def compose_calls(runner: FakeRunner) -> list[list[str]]:
    return [call for call in runner.calls if call[:2] == ["docker", "compose"]]


def set_env_line(root: Root, line: str) -> None:
    with root.env.open("a", encoding="utf-8", newline="") as handle:
        handle.write(line + "\n")


# --- Configuration refusals ------------------------------------------------------------------


def command_args(command: str, root: Root) -> list[str]:
    if command == "switch":
        return ["switch", TAG, "--root", str(root.path)]
    return [command, "--root", str(root.path)]


def switch_ready(root: Root) -> None:
    """Make `switch TAG` possible: daily.env names the old tag, both releases exist."""
    add_release(root, OLD_TAG, OLD_IMAGE_ID)
    text = root.env.read_text(encoding="utf-8")
    root.env.write_text(text.replace(f"MIST_RELEASE_TAG={TAG}", f"MIST_RELEASE_TAG={OLD_TAG}"))


CHECKED_COMMANDS = ("switch", "up", "arm-backups", "backup-now")


@pytest.mark.parametrize("command", CHECKED_COMMANDS)
@pytest.mark.parametrize(
    "line",
    [
        "MIST_DAILY_WS_PORT=8011",
        "MIST_DAILY_BOLT_PORT=7697",
        "MIST_DAILY_NEO4J_HTTP_PORT=7475",
    ],
)
def test_daily_refuses_a_non_canonical_port_before_any_docker_call(make_ctx, daily, command, line):
    switch_ready(daily)
    set_env_line(daily, line)
    before = daily.env.read_bytes()
    runner = FakeRunner()
    assert run(make_ctx(runner), *command_args(command, daily)) == 2
    assert runner.calls == []
    assert daily.env.read_bytes() == before
    assert not (daily.ops / "backups-armed").exists()


@pytest.mark.parametrize("command", CHECKED_COMMANDS)
@pytest.mark.parametrize("instance_name", ["daily", "rehearsal"])
@pytest.mark.parametrize(
    "line",
    [
        "MIST_DAILY_WS_PORT=8002",
        "MIST_DAILY_BOLT_PORT=7688",
        "MIST_DAILY_BOLT_PORT=7689",
        "MIST_DAILY_NEO4J_HTTP_PORT=7690",
    ],
)
def test_any_instance_refuses_an_allowlisted_port_before_any_docker_call(
    make_ctx, tmp_path, registry, backup_dir, command, instance_name, line
):
    root = make_root(
        tmp_path, registry, name=instance_name, instance_name=instance_name, backup=str(backup_dir)
    )
    switch_ready(root)
    set_env_line(root, line)
    runner = FakeRunner()
    assert run(make_ctx(runner), *command_args(command, root)) == 2
    assert runner.calls == []


def test_a_rehearsal_may_use_other_ports(make_ctx, tmp_path, registry, backup_dir):
    root = make_root(
        tmp_path, registry, name="rehearsal", instance_name="rehearsal", backup=str(backup_dir)
    )
    set_env_line(root, "MIST_DAILY_WS_PORT=8011")
    set_env_line(root, "MIST_DAILY_BOLT_PORT=7697")
    runner = FakeRunner(up_responses(root))
    assert run(make_ctx(runner), "up", "--root", str(root.path)) == 0


def test_daily_accepts_the_canonical_ports_spelled_out(make_ctx, daily):
    for line in ("MIST_DAILY_WS_PORT=8001", "MIST_DAILY_BOLT_PORT=7687"):
        set_env_line(daily, line)
    set_env_line(daily, "MIST_DAILY_NEO4J_HTTP_PORT=7474")
    runner = FakeRunner(up_responses(daily))
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 0


def backup_path_cases(tmp_path: Path, root: Root) -> dict[str, Path]:
    other = (tmp_path / "other-root").resolve()
    other.mkdir()
    registry_file = Path(os.environ["MIST_LIVE_INSTANCES_FILE"])
    with registry_file.open("a", encoding="utf-8") as handle:
        handle.write(f"{other}\n")
    marked = (tmp_path / "marked").resolve()
    marked.mkdir()
    (marked / MARKER).write_text("{}", encoding="utf-8")
    repo = (tmp_path / "repo").resolve()
    (repo / ".git").mkdir(parents=True)
    return {
        "instance root": root.path / "backups",
        "the root itself": root.path,
        "registered root": other / "backups",
        "marked directory": marked / "nested" / "backups",
        "git work tree": repo / "backups",
    }


@pytest.mark.parametrize("command", CHECKED_COMMANDS)
@pytest.mark.parametrize(
    "case",
    ["instance root", "the root itself", "registered root", "marked directory", "git work tree"],
)
def test_refuses_a_backup_host_path_inside_a_protected_tree_before_any_docker_call(
    make_ctx, tmp_path, daily, command, case, capsys
):
    switch_ready(daily)
    target = backup_path_cases(tmp_path, daily)[case]
    text = daily.env.read_text(encoding="utf-8")
    text = re.sub(
        r"^MIST_BACKUP_HOST_PATH=.*$", f"MIST_BACKUP_HOST_PATH={target}", text, flags=re.M
    )
    daily.env.write_text(text, encoding="utf-8")
    runner = FakeRunner()
    assert run(make_ctx(runner), *command_args(command, daily)) == 2
    assert runner.calls == []
    assert "MIST_BACKUP_HOST_PATH" in capsys.readouterr().err


@pytest.mark.parametrize("command", CHECKED_COMMANDS)
def test_refuses_an_image_that_differs_from_the_release_record(make_ctx, daily, command, capsys):
    if command == "switch":
        switch_ready(daily)
    before = daily.env.read_bytes()
    runner = FakeRunner(
        {
            DOCKER_INFO: ok("27.0.0\n"),
            image_inspect(TAG): ok(OTHER_ID + "\n"),
        }
    )
    assert run(make_ctx(runner), *command_args(command, daily)) == 2
    # Only read-only probes ran: nothing was started, stopped, created or run.
    assert all(call[:2] != ["docker", "compose"] for call in runner.calls)
    assert all("network" not in call for call in runner.calls)
    assert daily.env.read_bytes() == before
    assert not (daily.ops / "backups-armed").exists()
    err = capsys.readouterr().err
    assert OTHER_ID in err and IMAGE_ID in err
    assert f"release-build {TAG}" in err


def test_refuses_a_release_with_no_record(make_ctx, daily):
    (daily.ops / f"release-{TAG}.json").unlink()
    runner = FakeRunner({DOCKER_INFO: ok("27.0.0\n"), image_inspect(TAG): ok(IMAGE_ID + "\n")})
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 2
    assert compose_calls(runner) == []


@pytest.mark.parametrize("value", ["<release-tag>", "", "../escape"])
def test_up_refuses_a_daily_env_without_a_release_tag(make_ctx, daily, value):
    text = daily.env.read_text(encoding="utf-8")
    daily.env.write_text(text.replace(f"MIST_RELEASE_TAG={TAG}", f"MIST_RELEASE_TAG={value}"))
    runner = FakeRunner()
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 2
    assert runner.calls == []


def test_up_refuses_a_root_without_its_marker(make_ctx, daily):
    (daily.path / MARKER).unlink()
    runner = FakeRunner()
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 2
    assert runner.calls == []


def test_up_refuses_a_missing_release_directory(make_ctx, daily, capsys):
    text = daily.env.read_text(encoding="utf-8")
    daily.env.write_text(
        text.replace(f"MIST_RELEASE_TAG={TAG}", "MIST_RELEASE_TAG=daily-2026.09.01")
    )
    runner = FakeRunner()
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 2
    assert runner.calls == []
    assert "release-build daily-2026.09.01" in capsys.readouterr().err


# --- switch ----------------------------------------------------------------------------------


def switch_responses(root: Root, *, backend_running: bool = True, backup: int = 0) -> dict:
    responses = up_responses(root)
    responses[image_inspect(OLD_TAG)] = ok(OLD_IMAGE_ID + "\n")
    running = [{"Service": "mist-backend", "State": "running", "Name": "mist-daily-mist-backend-1"}]
    responses[
        ("docker", "compose", "-p", root.project, "ps", "--status", "running", "--format", "json")
    ] = ok(json.dumps(running if backend_running else []))
    responses[
        (
            *root.base(OLD_TAG),
            "--profile",
            "backup",
            "run",
            "--rm",
            "mist-backup",
            "python",
            "-m",
            "scripts.backup.scheduler",
            "--once",
        )
    ] = (
        ok(b"backup ok\n") if backup == 0 else fail(backup, b"backup failed")
    )
    return responses


def backup_run_call(root: Root, tag: str) -> list[str]:
    return [
        *root.base(tag),
        "--profile",
        "backup",
        "run",
        "--rm",
        "mist-backup",
        "python",
        "-m",
        "scripts.backup.scheduler",
        "--once",
    ]


def test_switch_refuses_a_tag_with_no_release_directory(make_ctx, daily):
    switch_ready(daily)
    before = daily.env.read_bytes()
    runner = FakeRunner()
    assert run(make_ctx(runner), "switch", "daily-2026.11.01", "--root", str(daily.path)) == 2
    assert runner.calls == []
    assert daily.env.read_bytes() == before


def test_switch_refuses_a_tag_with_no_image(make_ctx, daily, capsys):
    switch_ready(daily)
    before = daily.env.read_bytes()
    runner = FakeRunner({image_inspect(TAG): fail(1, b"No such image")})
    assert run(make_ctx(runner), "switch", TAG, "--root", str(daily.path)) == 2
    assert runner.calls == [list(image_inspect(TAG))]
    assert daily.env.read_bytes() == before
    assert f"release-build {TAG}" in capsys.readouterr().err


def test_switch_refuses_a_rehearsal_tag_on_the_daily_instance(make_ctx, daily):
    add_release(daily, "rehearsal-0123456")
    before = daily.env.read_bytes()
    runner = FakeRunner()
    assert run(make_ctx(runner), "switch", "rehearsal-0123456", "--root", str(daily.path)) == 2
    assert runner.calls == []
    assert daily.env.read_bytes() == before


@pytest.mark.parametrize("tag", ["latest", "../daily-2026.10.23", "daily-2026.10.23/x"])
def test_switch_refuses_a_tag_off_both_patterns(make_ctx, daily, tag):
    runner = FakeRunner()
    assert run(make_ctx(runner), "switch", tag, "--root", str(daily.path)) == 2
    assert runner.calls == []


def test_switch_accepts_a_rehearsal_tag_on_a_rehearsal_instance(make_ctx, tmp_path, registry):
    root = make_root(
        tmp_path, registry, name="rehearsal", instance_name="rehearsal", tag="rehearsal-0123456"
    )
    add_release(root, TAG)
    runner = FakeRunner(up_responses(root))
    assert run(make_ctx(runner), "switch", TAG, "--root", str(root.path)) == 0
    assert f"MIST_RELEASE_TAG={TAG}\n" in root.env.read_text(encoding="utf-8")


def test_switch_rewrites_only_the_release_tag_line(make_ctx, daily):
    switch_ready(daily)
    # CRLF on one line, trailing spaces, a commented copy of the key and no final newline: every
    # byte but the tag value must survive.
    original = (
        daily.env.read_bytes()
        + b"# MIST_RELEASE_TAG=commented-out\r\n"
        + b"MIST_TIMEZONE=Europe/London   \r\n"
        + b"MIST_BACKUP_RETAIN=7"
    )
    daily.env.write_bytes(original)
    runner = FakeRunner(switch_responses(daily))
    assert run(make_ctx(runner), "switch", TAG, "--root", str(daily.path)) == 0
    expected = original.replace(
        f"MIST_RELEASE_TAG={OLD_TAG}\n".encode(), f"MIST_RELEASE_TAG={TAG}\n".encode()
    )
    assert daily.env.read_bytes() == expected


def test_switch_copies_the_release_scripts_into_bin(make_ctx, daily):
    switch_ready(daily)
    scripts = {
        "instance.py": b"# instance from the release\nprint('x')\r\n",
        "gamewatch.py": b"# watcher from the release\n",
        "README.txt": b"not python",
    }
    add_release(daily, TAG, scripts=scripts)
    (daily.path / "bin" / "instance.py").write_bytes(b"# the old release's copy\n")
    runner = FakeRunner(switch_responses(daily))
    assert run(make_ctx(runner), "switch", TAG, "--root", str(daily.path)) == 0
    bin_dir = daily.path / "bin"
    assert (bin_dir / "instance.py").read_bytes() == scripts["instance.py"]
    assert (bin_dir / "gamewatch.py").read_bytes() == scripts["gamewatch.py"]
    assert not (bin_dir / "README.txt").exists()


def test_switch_backs_up_first_then_rewrites_then_runs_up(make_ctx, daily):
    switch_ready(daily)
    seen_tags: dict[str, str] = {}

    def on_call(argv):
        if "scheduler" in " ".join(argv):
            seen_tags["at backup"] = daily.env.read_text(encoding="utf-8")

    runner = FakeRunner(switch_responses(daily), on_call=on_call)
    assert run(make_ctx(runner), "switch", TAG, "--root", str(daily.path)) == 0
    # The backup runs on the release that wrote the data, before daily.env moves.
    assert f"MIST_RELEASE_TAG={OLD_TAG}" in seen_tags["at backup"]
    backup_index = runner.calls.index(backup_run_call(daily, OLD_TAG))
    up_index = runner.calls.index(
        [*daily.base(), "up", "-d", "mist-neo4j", "mist-llm", "mist-backend"]
    )
    assert backup_index < up_index


def test_switch_stops_with_the_backup_exit_code_and_changes_nothing(make_ctx, daily):
    switch_ready(daily)
    before = daily.env.read_bytes()
    add_release(daily, TAG, scripts={"instance.py": b"new\n"})
    runner = FakeRunner(switch_responses(daily, backup=3))
    assert run(make_ctx(runner), "switch", TAG, "--root", str(daily.path)) == 3
    assert daily.env.read_bytes() == before
    assert not (daily.path / "bin" / "instance.py").exists()
    assert [*daily.base(), "up", "-d", "mist-neo4j", "mist-llm", "mist-backend"] not in runner.calls


def test_switch_skip_backup_runs_no_backup(make_ctx, daily):
    switch_ready(daily)
    runner = FakeRunner(switch_responses(daily))
    assert run(make_ctx(runner), "switch", TAG, "--root", str(daily.path), "--skip-backup") == 0
    assert backup_run_call(daily, OLD_TAG) not in runner.calls
    assert not any("ps" in call and "--status" in call for call in runner.calls)


def test_switch_runs_no_backup_while_the_backend_is_stopped(make_ctx, daily):
    switch_ready(daily)
    runner = FakeRunner(switch_responses(daily, backend_running=False))
    assert run(make_ctx(runner), "switch", TAG, "--root", str(daily.path)) == 0
    assert backup_run_call(daily, OLD_TAG) not in runner.calls


def test_switch_runs_no_backup_without_a_backup_host_path(make_ctx, tmp_path, registry):
    root = make_root(tmp_path, registry, backup=None)
    switch_ready(root)
    runner = FakeRunner(switch_responses(root))
    assert run(make_ctx(runner), "switch", TAG, "--root", str(root.path)) == 0
    assert backup_run_call(root, OLD_TAG) not in runner.calls
    assert not any("--status" in call for call in runner.calls)


def test_switch_names_the_state_when_up_fails_afterwards(make_ctx, daily, capsys):
    switch_ready(daily)
    responses = switch_responses(daily)
    responses[(*daily.base(), "up", "-d", "mist-neo4j", "mist-llm", "mist-backend")] = fail()
    runner = FakeRunner(responses)
    assert run(make_ctx(runner), "switch", TAG, "--root", str(daily.path)) == 1
    assert f"MIST_RELEASE_TAG={TAG}" in daily.env.read_text(encoding="utf-8")
    err = capsys.readouterr().err
    assert "daily.env" in err and TAG in err


def test_switch_refuses_a_daily_env_without_one_release_tag_line(make_ctx, daily):
    switch_ready(daily)
    text = daily.env.read_text(encoding="utf-8")
    daily.env.write_text(text + f"MIST_RELEASE_TAG={OLD_TAG}\n", encoding="utf-8")
    before = daily.env.read_bytes()
    runner = FakeRunner()
    assert run(make_ctx(runner), "switch", TAG, "--root", str(daily.path)) == 2
    assert runner.calls == []
    assert daily.env.read_bytes() == before


# --- up --------------------------------------------------------------------------------------


def test_up_starts_the_three_services_in_one_call(make_ctx, daily):
    runner = FakeRunner(up_responses(daily))
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 0
    assert compose_calls(runner) == [
        [*daily.base(), "up", "-d", "mist-neo4j", "mist-llm", "mist-backend"]
    ]


def test_up_leaves_mist_llm_out_while_the_gpu_is_yielded(make_ctx, daily):
    (daily.ops / "gpu-yielded").write_text('{"v": 1}', encoding="utf-8")
    runner = FakeRunner(up_responses(daily, services=("mist-neo4j", "mist-backend")))
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 0
    assert compose_calls(runner) == [[*daily.base(), "up", "-d", "mist-neo4j", "mist-backend"]]


def test_up_starts_mist_backup_in_a_second_call_when_armed(make_ctx, daily):
    (daily.ops / "backups-armed").write_text("{}", encoding="utf-8")
    runner = FakeRunner(up_responses(daily))
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 0
    assert compose_calls(runner) == [
        [*daily.base(), "up", "-d", "mist-neo4j", "mist-llm", "mist-backend"],
        [*daily.base(), "--profile", "backup", "up", "-d", "mist-backup"],
    ]


def test_up_reports_a_failed_backup_start_without_stopping_the_rest(make_ctx, daily, capsys):
    (daily.ops / "backups-armed").write_text("{}", encoding="utf-8")
    responses = up_responses(daily)
    responses[(*daily.base(), "--profile", "backup", "up", "-d", "mist-backup")] = fail()
    runner = FakeRunner(responses)
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 1
    assert compose_calls(runner) == [
        [*daily.base(), "up", "-d", "mist-neo4j", "mist-llm", "mist-backend"],
        [*daily.base(), "--profile", "backup", "up", "-d", "mist-backup"],
    ]
    assert "mist-backup" in capsys.readouterr().err


def test_up_waits_for_docker_on_the_injected_clock(make_ctx, daily):
    responses = up_responses(daily)
    responses[DOCKER_INFO] = [fail(), fail(), ok("27.0.0\n")]
    runner = FakeRunner(responses)
    clock = FakeClock()
    assert run(make_ctx(runner, clock), "up", "--root", str(daily.path)) == 0
    assert runner.calls[:3] == [list(DOCKER_INFO)] * 3
    assert len(clock.sleeps) == 2


def test_up_gives_up_on_docker_after_wait_minutes(make_ctx, daily, capsys):
    runner = FakeRunner({DOCKER_INFO: fail()})
    clock = FakeClock()
    code = run(make_ctx(runner, clock), "up", "--root", str(daily.path), "--wait-minutes", "2")
    assert code == 1
    assert all(call == list(DOCKER_INFO) for call in runner.calls)
    assert 120 <= sum(clock.sleeps) < 130
    assert "docker" in capsys.readouterr().err.lower()


def test_up_waits_ten_minutes_by_default(make_ctx, daily):
    runner = FakeRunner({DOCKER_INFO: fail()})
    clock = FakeClock()
    assert run(make_ctx(runner, clock), "up", "--root", str(daily.path)) == 1
    assert 600 <= sum(clock.sleeps) < 610


def test_up_creates_the_share_network_when_missing(make_ctx, daily):
    responses = up_responses(daily)
    responses[NETWORK_INSPECT] = fail(1, b"network mist-llm-share not found")
    responses[NETWORK_CREATE] = ok("netid\n")
    runner = FakeRunner(responses)
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 0
    assert runner.calls.index(list(NETWORK_CREATE)) < runner.calls.index(
        [*daily.base(), "up", "-d", "mist-neo4j", "mist-llm", "mist-backend"]
    )


def test_up_uses_the_configured_share_network_name(make_ctx, daily):
    set_env_line(daily, "MIST_LLM_SHARE_NETWORK=other-share")
    responses = up_responses(daily)
    del responses[NETWORK_INSPECT]
    responses[("docker", "network", "inspect", "other-share")] = ok("[]")
    runner = FakeRunner(responses)
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 0


def test_up_fails_when_the_share_network_cannot_be_created(make_ctx, daily):
    responses = up_responses(daily)
    responses[NETWORK_INSPECT] = fail()
    responses[NETWORK_CREATE] = fail()
    runner = FakeRunner(responses)
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 1
    assert compose_calls(runner) == []


def test_up_names_each_container_from_another_compose_file(make_ctx, daily, capsys):
    responses = up_responses(daily)
    responses.update(containers_responses(daily, {"mist-backend": "/elsewhere/docker-compose.yml"}))
    runner = FakeRunner(responses)
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 1
    err = capsys.readouterr().err
    assert "mist-daily-mist-backend-1" in err
    assert "/elsewhere/docker-compose.yml" in err
    assert "mist-daily-mist-llm-1" not in err


def test_up_counts_a_label_naming_two_files_as_a_mismatch(make_ctx, daily):
    responses = up_responses(daily)
    both = f"{daily.compose_file()},/elsewhere/override.yml"
    responses.update(containers_responses(daily, {"mist-neo4j": both}))
    runner = FakeRunner(responses)
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 1


def test_up_fails_when_compose_up_fails(make_ctx, daily):
    responses = up_responses(daily)
    responses[(*daily.base(), "up", "-d", "mist-neo4j", "mist-llm", "mist-backend")] = fail()
    runner = FakeRunner(responses)
    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 1


# --- down and the no-volume-deletion rule ----------------------------------------------------


def test_down_stops_the_project_including_mist_backup_and_extraction(make_ctx, daily):
    stop = (*daily.base(), "--profile", "backup", "--profile", "extraction", "stop")
    runner = FakeRunner({stop: ok()})
    assert run(make_ctx(runner), "down", "--root", str(daily.path)) == 0
    assert runner.calls == [list(stop)]


def test_down_stops_by_project_when_the_release_is_gone(make_ctx, daily):
    text = daily.env.read_text(encoding="utf-8")
    daily.env.write_text(
        text.replace(f"MIST_RELEASE_TAG={TAG}", "MIST_RELEASE_TAG=daily-2026.09.01")
    )
    stop = ("docker", "compose", "-p", "mist-daily", "stop")
    runner = FakeRunner({stop: ok()})
    assert run(make_ctx(runner), "down", "--root", str(daily.path)) == 0
    assert runner.calls == [list(stop)]


def string_lists(source: str) -> list[list[str]]:
    """Every list or tuple display in `source`, as its string constants."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.List | ast.Tuple):
            found.append(
                [
                    elt.value
                    for elt in node.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                ]
            )
    return found


def test_no_argv_construction_can_delete_a_volume():
    source = SCRIPT.read_text(encoding="utf-8")
    module = ast.parse(source)
    constants = {
        node.value
        for node in ast.walk(module)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    # No flag that removes volumes and no `prune`, anywhere in the module.
    assert not constants & {"-v", "--volumes", "prune"}
    for items in string_lists(source):
        assert "down" not in items, items

    # `volume` only as `volume inspect` or `volume create` (the restore drill's), in every list
    # or tuple display and every call's positional arguments. The sole argument of a
    # `.get(...)` is a key, not an argv; a subscript key is never scanned.
    def word(node: ast.AST | None) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None

    for node in ast.walk(module):
        if isinstance(node, ast.List | ast.Tuple):
            elements = list(node.elts)
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and len(node.args) == 1
                and not node.keywords
            ):
                continue
            elements = list(node.args)
        else:
            continue
        for position, element in enumerate(elements):
            if word(element) != "volume":
                continue
            after = elements[position + 1] if position + 1 < len(elements) else None
            shown = ast.unparse(after) if after is not None else "nothing"
            assert word(after) in ("inspect", "create"), f"line {node.lineno}: volume, {shown}"


def test_every_command_argv_recorded_here_is_volume_safe(make_ctx, daily):
    """The runtime argv of each operation, as a second check beside the source scan."""
    (daily.ops / "backups-armed").write_text("{}", encoding="utf-8")
    runner = FakeRunner(
        {
            **up_responses(daily),
            (*daily.base(), "--profile", "backup", "--profile", "extraction", "stop"): ok(),
        }
    )
    ctx = make_ctx(runner)
    assert run(ctx, "up", "--root", str(daily.path)) == 0
    assert run(ctx, "down", "--root", str(daily.path)) == 0
    for call in runner.calls:
        assert "-v" not in call and "--volumes" not in call
        assert "down" not in call and "rm" not in call
        assert call[:3] != ["docker", "volume", "rm"]


# --- arm-backups, disarm-backups, backup-now -------------------------------------------------


def test_arm_backups_writes_the_marker_and_starts_mist_backup(make_ctx, daily):
    start = (*daily.base(), "--profile", "backup", "up", "-d", "mist-backup")
    runner = FakeRunner({image_inspect(TAG): ok(IMAGE_ID + "\n"), start: ok()})
    assert run(make_ctx(runner), "arm-backups", "--root", str(daily.path)) == 0
    assert (daily.ops / "backups-armed").is_file()
    assert compose_calls(runner) == [list(start)]


def test_arm_backups_names_the_state_when_the_start_fails(make_ctx, daily, capsys):
    start = (*daily.base(), "--profile", "backup", "up", "-d", "mist-backup")
    runner = FakeRunner({image_inspect(TAG): ok(IMAGE_ID + "\n"), start: fail()})
    assert run(make_ctx(runner), "arm-backups", "--root", str(daily.path)) == 1
    assert (daily.ops / "backups-armed").is_file()
    assert "backups-armed" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["arm-backups", "backup-now"])
def test_backup_commands_refuse_without_a_backup_host_path(make_ctx, tmp_path, registry, command):
    root = make_root(tmp_path, registry, backup=None)
    runner = FakeRunner()
    assert run(make_ctx(runner), command, "--root", str(root.path)) == 2
    assert runner.calls == []
    assert not (root.ops / "backups-armed").exists()


def test_disarm_backups_removes_the_marker_and_stops_mist_backup(make_ctx, daily):
    (daily.ops / "backups-armed").write_text("{}", encoding="utf-8")
    stop = (*daily.base(), "--profile", "backup", "stop", "mist-backup")
    runner = FakeRunner({stop: ok()})
    assert run(make_ctx(runner), "disarm-backups", "--root", str(daily.path)) == 0
    assert not (daily.ops / "backups-armed").exists()
    assert runner.calls == [list(stop)]


def test_disarm_backups_names_the_state_when_the_stop_fails(make_ctx, daily, capsys):
    (daily.ops / "backups-armed").write_text("{}", encoding="utf-8")
    stop = (*daily.base(), "--profile", "backup", "stop", "mist-backup")
    runner = FakeRunner({stop: fail()})
    assert run(make_ctx(runner), "disarm-backups", "--root", str(daily.path)) == 1
    assert not (daily.ops / "backups-armed").exists()
    assert "mist-backup" in capsys.readouterr().err


@pytest.mark.parametrize("code", [0, 3])
def test_backup_now_runs_one_attempt_and_returns_its_exit_code(make_ctx, daily, code):
    once = tuple(backup_run_call(daily, TAG))
    runner = FakeRunner(
        {image_inspect(TAG): ok(IMAGE_ID + "\n"), once: ok() if code == 0 else fail(code)}
    )
    assert run(make_ctx(runner), "backup-now", "--root", str(daily.path)) == code
    assert compose_calls(runner) == [list(once)]


# --- status ----------------------------------------------------------------------------------


def health_payload(llm_status="up", llm_reason="ok") -> dict:
    return {
        "status": "degraded",
        "restart_recommended": False,
        "checks": {
            "neo4j": {"status": "up", "reason": "ok", "stale": False},
            "llm": {"status": llm_status, "reason": llm_reason, "stale": False},
            "backup": {"status": "down", "reason": "backup_never_run", "stale": False},
            "extraction_service": {"status": None, "reason": "disabled_by_config", "stale": True},
        },
        "extraction": {"pending": 4},
    }


def usage_payload() -> dict:
    return {
        "timezone": "UTC",
        "origin": "real",
        "days": [
            {"date": "2026-10-21", "real_turns": 0},
            {"date": "2026-10-22", "real_turns": 12},
            {"date": "2026-10-23", "real_turns": 3},
        ],
    }


HEALTH_URL = "http://127.0.0.1:8001/health"
USAGE_URL = "http://127.0.0.1:8001/usage/turns-per-day?days=7"


def status_responses(root: Root, *, backend_image: str = IMAGE_ID, mismatched=None) -> dict:
    responses = containers_responses(root, mismatched)
    ps = [
        {"ID": "id-mist-neo4j", "Service": "mist-neo4j", "State": "running", "Image": "neo4j:5"},
        {
            "ID": "id-mist-backend",
            "Service": "mist-backend",
            "State": "running",
            "Image": f"mist-backend:{TAG}",
        },
    ]
    # Newline-delimited objects, as current compose prints them.
    responses[(*root.base(), "ps", "--format", "json")] = ok("\n".join(json.dumps(p) for p in ps))
    responses[container_inspect("id-mist-backend")] = inspect_line(
        "mist-daily-mist-backend-1", backend_image, labels_for(root, "mist-backend")
    )
    responses[
        ("docker", "image", "inspect", "--format", "{{json .Config.Labels}}", backend_image)
    ] = ok(json.dumps({"org.opencontainers.image.revision": SHA}) + "\n")
    return responses


def status_fetch() -> FakeFetch:
    return FakeFetch(
        {
            HEALTH_URL: json.dumps(health_payload()).encode(),
            USAGE_URL: json.dumps(usage_payload()).encode(),
        }
    )


def test_status_prints_only_the_specified_lines(make_ctx, daily, capsys):
    (daily.ops / "gpu-yielded").write_text(
        json.dumps({"v": 1, "since": "2026-10-23T08:00:00Z", "by": "watcher"}), encoding="utf-8"
    )
    runner = FakeRunner(status_responses(daily))
    code = run(make_ctx(runner, fetch=status_fetch()), "status", "--root", str(daily.path))
    assert code == 0
    assert capsys.readouterr().out.splitlines() == [
        f"backend: tag {TAG}, image {IMAGE_ID} match, revision {SHA}",
        "gaming-mode: yielded since 2026-10-23T08:00:00Z by watcher",
        f"extraction: none in release {TAG}",
        "health: degraded",
        "  neo4j: up ok",
        "  llm: up ok",
        "  backup: down backup_never_run",
        "  extraction_service: null disabled_by_config",
        "turns-per-day: 2026-10-21 0, 2026-10-22 12, 2026-10-23 3",
        "days used: 2 of 3",
    ]


def test_status_prints_no_gate_line(make_ctx, daily, capsys):
    runner = FakeRunner(status_responses(daily))
    run(make_ctx(runner, fetch=status_fetch()), "status", "--root", str(daily.path))
    assert not [line for line in capsys.readouterr().out.splitlines() if line.startswith("gate")]


def test_status_reports_days_that_are_not_a_list_as_unreadable(make_ctx, daily, capsys):
    payload = {**usage_payload(), "days": {"2026-10-23": 3}}
    fetch = FakeFetch(
        {
            HEALTH_URL: json.dumps(health_payload()).encode(),
            USAGE_URL: json.dumps(payload).encode(),
        }
    )
    runner = FakeRunner(status_responses(daily))
    run(make_ctx(runner, fetch=fetch), "status", "--root", str(daily.path))
    assert capsys.readouterr().out.splitlines()[-1] == "turns-per-day: unreadable"


def test_status_reports_an_image_mismatch(make_ctx, daily, capsys):
    runner = FakeRunner(status_responses(daily, backend_image=OTHER_ID))
    run(make_ctx(runner, fetch=status_fetch()), "status", "--root", str(daily.path))
    first = capsys.readouterr().out.splitlines()[0]
    assert first == f"backend: tag {TAG}, image {OTHER_ID} MISMATCH, revision {SHA}"


def test_status_names_each_container_from_another_compose_file_and_exits_1(make_ctx, daily, capsys):
    runner = FakeRunner(
        status_responses(daily, mismatched={"mist-llm": "/elsewhere/docker-compose.yml"})
    )
    code = run(make_ctx(runner, fetch=status_fetch()), "status", "--root", str(daily.path))
    assert code == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == (
        "config-file mismatch: mist-daily-mist-llm-1 uses /elsewhere/docker-compose.yml"
    )
    assert lines[2].startswith("gaming-mode: ")


def test_status_reads_the_configured_port(make_ctx, tmp_path, registry):
    root = make_root(tmp_path, registry, name="rehearsal", instance_name="rehearsal")
    set_env_line(root, "MIST_DAILY_WS_PORT=8011")
    fetch = FakeFetch()
    runner = FakeRunner(status_responses(root))
    run(make_ctx(runner, fetch=fetch), "status", "--root", str(root.path))
    assert fetch.urls == [
        "http://127.0.0.1:8011/health",
        "http://127.0.0.1:8011/usage/turns-per-day?days=7",
    ]


def test_status_says_so_when_the_backend_and_endpoints_are_down(make_ctx, daily, capsys):
    responses = status_responses(daily)
    responses[(*daily.base(), "ps", "--format", "json")] = ok("[]")
    runner = FakeRunner(responses)
    run(make_ctx(runner, fetch=FakeFetch()), "status", "--root", str(daily.path))
    assert capsys.readouterr().out.splitlines() == [
        "backend: not running",
        "gaming-mode: normal",
        f"extraction: none in release {TAG}",
        "health: unreachable",
        "turns-per-day: unreachable",
    ]


def test_status_exits_1_when_the_container_listing_fails(make_ctx, daily, capsys):
    responses = status_responses(daily)
    responses[project_ps(daily.project)] = fail(1, b"daemon busy")
    runner = FakeRunner(responses)
    code = run(make_ctx(runner, fetch=status_fetch()), "status", "--root", str(daily.path))
    assert code == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("config-file check: failed (")
    assert "daemon busy" in lines[1]
    # The rest of the report still prints.
    assert lines[2].startswith("gaming-mode: ")
    assert lines[3].startswith("extraction: ")
    assert lines[4] == "health: degraded"


# --- The loopback fetch ----------------------------------------------------------------------


class _Pages(http.server.BaseHTTPRequestHandler):
    seen: list[str] = []

    def do_GET(self):  # noqa: N802 - the name http.server dispatches to
        type(self).seen.append(self.path)
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/health")
            self.end_headers()
            return
        body = b'{"status": "healthy"}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def loopback_server():
    _Pages.seen = []
    server = http.server.HTTPServer(("127.0.0.1", 0), _Pages)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_opener_has_no_proxy_even_when_the_environment_sets_one(monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, "http://proxy.invalid:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    # The default opener picks the proxy up from the environment...
    default = urllib.request.build_opener()
    assert any(isinstance(h, urllib.request.ProxyHandler) for h in default.handlers)
    # ...the loopback opener has no proxy handler at all: `ProxyHandler({})` registers no
    # protocol, so the opener drops it, and it displaces the default one.
    opener = instance.loopback_opener()
    assert not any(isinstance(h, urllib.request.ProxyHandler) for h in opener.handlers)
    assert not any(
        type(h) is urllib.request.HTTPRedirectHandler for h in opener.handlers
    ), "the default redirect handler is still installed"


def test_fetch_reads_loopback_directly_despite_a_proxy_setting(monkeypatch, loopback_server):
    # Port 9 on loopback refuses connections, so a fetch through this proxy would fail.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    assert instance.urllib_fetch(f"{loopback_server}/health", 5.0) == b'{"status": "healthy"}'
    assert _Pages.seen == ["/health"]


def test_fetch_refuses_a_redirect_as_an_error(loopback_server):
    with pytest.raises(OSError):
        instance.urllib_fetch(f"{loopback_server}/redirect", 5.0)
    # The redirect target was never requested.
    assert _Pages.seen == ["/redirect"]


# --- README ----------------------------------------------------------------------------------


def readme_section(title: str) -> str:
    text = README.read_text(encoding="utf-8")
    match = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert match is not None, f"README has no '## {title}' section"
    return match.group(1)


def test_readme_commands_section_covers_each_new_command():
    section = readme_section("Commands")
    for command in (
        "switch",
        "--skip-backup",
        "up",
        "--wait-minutes",
        "down",
        "status",
        "gaming-mode on",
        "gaming-mode off",
        "gaming-mode status",
        "arm-backups",
        "disarm-backups",
        "backup-now",
    ):
        assert command in section, command


def test_readme_says_switch_always_backs_up_unless_skip_backup():
    """Ruling (a): compose interpolation always requires the backup path, so `switch` always
    backs up a running instance unless `--skip-backup` is given.
    """
    section = " ".join(readme_section("Commands").split())
    assert "`compose.yml` declares `${MIST_BACKUP_HOST_PATH:?...}`" in section
    assert (
        "In practice `MIST_BACKUP_HOST_PATH` is therefore always set, and `switch` always backs "
        "up a running instance first. Pass `--skip-backup` to switch without that backup"
    ) in section


def test_readme_says_status_exits_1_when_the_containers_cannot_be_listed():
    section = " ".join(readme_section("Commands").split())
    status_row = next(line for line in section.split("| `") if line.startswith("status`"))
    assert "each container from another compose file (then exit 1)" in status_row
    assert "exits 1 too when the project's containers cannot be listed" in status_row


def test_readme_gaming_mode_section():
    section = readme_section("Gaming mode")
    for phrase in ("Whisper", "mist-llm", "keeps running", "yielded", "healthy", "CUDA context"):
        assert phrase in section, phrase


ITEM_3_REASONS = (
    "unavailable_at_boot",
    "disabled_by_config",
    "unreachable",
    "query_failed",
    "service_degraded",
    "epoch_mismatch",
    "stalled",
    "backlog_overdue",
    "dead_lettered",
    "backup_never_run",
    "backup_failed",
    "backup_overdue",
    "gpu_yielded",
    "resume_failed",
)


def test_readme_reading_health_gives_each_reason_and_remedy():
    section = readme_section("Reading /health")
    health_source = HEALTH.read_text(encoding="utf-8")
    for reason in ITEM_3_REASONS:
        assert f'"{reason}"' in health_source, f"{reason} is not a reason in backend/health.py"
        assert f"`{reason}`" in section, reason
    assert (
        "docker compose -p mist-daily exec -T mist-backend python -m "
        "backend.extraction_backlog.admin retry-dead-letters"
    ) in section
    assert "MSYS_NO_PATHCONV=1" in section
    assert "gaming-mode off" in section


def test_readme_claims_nothing_unmeasured_about_two_llama_servers():
    assert "one llama-server is what the 12 GB card holds" not in README.read_text(encoding="utf-8")


def test_readme_start_after_power_on_section():
    section = readme_section("Start after power-on")
    for phrase in (
        "(a)",
        "(c)",
        "register-signin-task.ps1",
        "-LockAtSignIn",
        "unregister-signin-task.ps1",
        "Start when you sign in",
        "Autologon",
        "LSA secret",
        "DefaultPassword",
        "plain text",
        "seconds after the desktop",
        "On resume, display logon screen",
        "unrecorded",
        "/usage/uptime",
    ):
        assert phrase in section, phrase


# --- The sign-in task scripts ----------------------------------------------------------------
#
# The runner has no PowerShell, so the scripts are checked by parsing their text.

WINDOWS_DIR = REPO_ROOT / "deploy" / "daily" / "windows"
REGISTER = WINDOWS_DIR / "register-signin-task.ps1"
UNREGISTER = WINDOWS_DIR / "unregister-signin-task.ps1"
TASK_NAME = "MIST daily instance"


def ps_header(path: Path) -> str:
    match = re.search(r"<#(.*?)#>", path.read_text(encoding="utf-8"), re.S)
    assert match is not None, f"{path.name} has no <# ... #> header comment"
    return match.group(1)


def ps_code(path: Path) -> str:
    """The script without comments, with each backtick line continuation joined."""
    text = re.sub(r"<#.*?#>", "", path.read_text(encoding="utf-8"), flags=re.S)
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    return re.sub(r"`\n\s*", " ", "\n".join(lines))


def ps_statements(code: str, command: str) -> list[str]:
    return [line for line in code.splitlines() if re.search(rf"(?<![\w-]){command}\b", line)]


def balanced_group(text: str, start: int) -> str:
    """The text from the bracket at `start` to its matching close, outside quoted strings."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    stack: list[str] = []
    quote: str | None = None
    for index in range(start, len(text)):
        char = text[index]
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in "'\"":
            quote = char
        elif char in pairs:
            stack.append(pairs[char])
        elif char in pairs.values():
            assert stack and stack.pop() == char, f"unbalanced {char} at {index}"
            if not stack:
                return text[start : index + 1]
    raise AssertionError(f"no close for the bracket at {start}")


@pytest.mark.parametrize("path", [REGISTER, UNREGISTER], ids=lambda p: p.name)
def test_sign_in_scripts_are_ascii_with_balanced_brackets(path):
    data = path.read_bytes()
    # Windows PowerShell 5.1 reads a file without a byte-order mark in the ANSI code page.
    assert data.isascii()
    code = ps_code(path)
    depth = 0
    quote = None
    for char in code:
        if quote is not None:
            quote = None if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char in "({[":
            depth += 1
        elif char in ")}]":
            depth -= 1
            assert depth >= 0
    assert depth == 0 and quote is None


def test_register_script_takes_python_root_and_the_lock_switch():
    code = ps_code(REGISTER)
    param = balanced_group(code, code.index("param("))
    assert re.search(r"\[string\]\s*\$Python\b", param)
    assert re.search(r"\[string\]\s*\$Root\b", param)
    assert re.search(r"\[switch\]\s*\$LockAtSignIn\b", param)


def test_register_script_registers_one_task_with_the_specified_settings():
    code = ps_code(REGISTER)
    calls = [
        call
        for call in ps_statements(code, "Register-ScheduledTask")
        if f"-TaskName '{TASK_NAME}'" in call
    ]
    assert len(calls) == 1, calls
    call = calls[0]
    assert "-Trigger $Trigger" in call and "-Action $Actions" in call
    assert "-Principal $Principal" in call
    settings_at = call.index("-Settings (New-ScheduledTaskSettingsSet")
    settings = balanced_group(call, call.index("(", settings_at))
    assert "-ExecutionTimeLimit ([TimeSpan]::Zero)" in settings
    assert "-AllowStartIfOnBatteries" in settings
    assert "-DontStopIfGoingOnBatteries" in settings


def test_register_script_triggers_at_the_current_users_sign_in_without_a_credential():
    code = ps_code(REGISTER)
    assert re.search(r"New-ScheduledTaskTrigger -AtLogOn -User \$User\b", code)
    assert "[System.Security.Principal.WindowsIdentity]::GetCurrent().Name" in code
    assert re.search(r"New-ScheduledTaskPrincipal -UserId \$User -LogonType Interactive\b", code)
    for forbidden in (
        "-Password",
        "Get-Credential",
        "ConvertTo-SecureString",
        "AutoAdminLogon",
        "DefaultPassword",
        "Winlogon",
        "Set-ItemProperty",
        "New-ItemProperty",
        "reg add",
        "Autologon",
    ):
        assert forbidden.lower() not in code.lower(), forbidden


def test_register_script_runs_up_from_the_roots_bin():
    code = ps_code(REGISTER)
    assert '\'"{0}/bin/instance.py" up --root "{0}"\' -f $RootPath' in code
    up_actions = [
        line
        for line in ps_statements(code, "New-ScheduledTaskAction")
        if "-Argument $UpArgument" in line
    ]
    assert len(up_actions) == 1
    assert "-Execute $PythonPath" in up_actions[0]


def test_register_script_locks_first_only_inside_the_lock_switch_block():
    code = ps_code(REGISTER)
    lock = "New-ScheduledTaskAction -Execute 'rundll32.exe' -Argument 'user32.dll,LockWorkStation'"
    assert code.count(lock) == 1
    block_at = code.index("if ($LockAtSignIn) ")
    block = balanced_group(code, code.index("{", block_at))
    assert lock in block
    # The lock action is added to the list before the `up` action.
    assert code.index(lock) < code.index("-Argument $UpArgument")
    assert "$Actions = @()" in code


def test_register_script_prints_the_schtasks_query_line():
    code = ps_code(REGISTER)
    assert f"schtasks.exe /query /tn '{TASK_NAME}'" in code
    assert code.index("Register-ScheduledTask") < code.index("schtasks.exe /query")


def test_register_script_header_says_how_to_run_it_and_what_it_depends_on():
    header = ps_header(REGISTER)
    assert "powershell -ExecutionPolicy Bypass -File" in header
    assert re.search(r"Docker\s+Desktop's own \"Start when you sign in\" setting", header)
    assert re.search(
        r"-LockAtSignIn is for a machine Raj has set to sign\s+in automatically", header
    )
    assert "stores no credential and does not turn automatic sign-in on" in header


def test_unregister_script_removes_the_task():
    code = ps_code(UNREGISTER)
    removals = ps_statements(code, "Unregister-ScheduledTask")
    ours = [r for r in removals if f"-TaskName '{TASK_NAME}' -Confirm:$false" in r]
    assert len(ours) == 1
    # The other removals are T14's gaming watch task (tests/unit/daily/test_gamewatch.py) and
    # the extraction window task (tests/unit/daily/test_night_task.py).
    assert [r for r in removals if r not in ours] == [
        r
        for r in removals
        if "-TaskName 'MIST gaming watch' -Confirm:$false" in r
        or "-TaskName 'MIST extraction window' -Confirm:$false" in r
    ]
    assert len(removals) == 3
    assert "powershell -ExecutionPolicy Bypass -File" in ps_header(UNREGISTER)


# --- The device overlay (item 11) ------------------------------------------------------------
#
# With `MIST_DAILY_DEVICE_BIND` set, every compose call adds the overlay and its profile, `up`
# starts the forwarder in its own call and retries it on the injected clock, and the config-file
# check holds mist-backend and the forwarder to the overlay. With it unset, nothing changes but a
# leftover forwarder's removal.

DEVICE_BIND = "192.168.1.20"
FORWARDER = "mist-device-forward"
STATE_FORMAT = "{{.State.Status}}"


def overlay_file(root: Root, tag: str = TAG) -> Path:
    return root.path / "release" / tag / "deploy" / "daily" / "compose.devices.yml"


def devices_base(root: Root, tag: str = TAG) -> list[str]:
    return [*root.base(tag), "-f", str(overlay_file(root, tag)), "--profile", "devices"]


def both_files(root: Root, tag: str = TAG) -> str:
    return f"{root.compose_file(tag)},{overlay_file(root, tag)}"


def enable_devices(root: Root, tmp_path: Path, *, device_dir: bool = True) -> None:
    set_env_line(root, f"MIST_DAILY_DEVICE_BIND={DEVICE_BIND}")
    if device_dir:
        set_env_line(root, f"MIST_DEVICE_DIR={(tmp_path / 'device-dir').as_posix()}")


def listing_responses(root: Root, labels_by_service: dict[str, str]) -> dict:
    """The project listing and one inspection per service, each with its config-file label."""
    responses: dict = {}
    ids = []
    for service, files in labels_by_service.items():
        cid = f"id-{service}"
        ids.append(cid)
        labels = labels_for(root, service, files)
        responses[container_inspect(cid)] = inspect_line(
            f"{root.project}-{service}-1", IMAGE_ID, labels
        )
    responses[project_ps(root.project)] = ok("\n".join(ids) + "\n")
    return responses


def devices_up_responses(root: Root, forward=None) -> dict:
    base = devices_base(root)
    responses = {
        DOCKER_INFO: ok("27.0.0\n"),
        image_inspect(TAG): ok(IMAGE_ID + "\n"),
        NETWORK_INSPECT: ok("[]"),
        (*base, "up", "-d", "mist-neo4j", "mist-llm", "mist-backend"): ok(),
        (*base, "--profile", "backup", "up", "-d", "mist-backup"): ok(),
        (*base, "up", "-d", FORWARDER): forward if forward is not None else ok(),
    }
    responses.update(
        listing_responses(
            root,
            {
                "mist-neo4j": str(root.compose_file()),
                "mist-llm": str(root.compose_file()),
                "mist-backend": both_files(root),
                FORWARDER: both_files(root),
            },
        )
    )
    return responses


@pytest.fixture
def devices_daily(tmp_path, daily) -> Root:
    enable_devices(daily, tmp_path)
    return daily


# Instance.compose


def test_compose_adds_the_overlay_and_profile_only_when_the_bind_is_set(make_ctx, daily, tmp_path):
    ctx = make_ctx()
    assert instance._load_instance(daily.path, ctx).compose() == daily.base()

    enable_devices(daily, tmp_path)

    assert instance._load_instance(daily.path, ctx).compose() == devices_base(daily)


def test_an_empty_bind_counts_as_unset(make_ctx, daily):
    set_env_line(daily, "MIST_DAILY_DEVICE_BIND=")
    assert instance._load_instance(daily.path, make_ctx()).compose() == daily.base()


def test_down_with_the_bind_set_stops_the_forwarder_too(make_ctx, devices_daily):
    stop = (
        *devices_base(devices_daily),
        "--profile",
        "backup",
        "--profile",
        "extraction",
        "stop",
    )
    runner = FakeRunner({stop: ok()})

    assert run(make_ctx(runner), "down", "--root", str(devices_daily.path)) == 0

    assert runner.calls == [list(stop)]


# _check_ports


@pytest.mark.parametrize("command", CHECKED_COMMANDS)
@pytest.mark.parametrize(
    "bind",
    [
        pytest.param("0.0.0.0", id="all-addresses"),
        pytest.param("8.8.8.8", id="public"),
        pytest.param("127.0.0.1", id="loopback"),
        pytest.param("169.254.1.1", id="link-local"),
        pytest.param("192.168.1", id="not-an-address"),
        pytest.param("fd00::1", id="ipv6"),
    ],
)
def test_refuses_a_device_bind_that_is_not_a_private_ipv4_address(
    make_ctx, tmp_path, daily, command, bind, capsys
):
    switch_ready(daily)
    set_env_line(daily, f"MIST_DAILY_DEVICE_BIND={bind}")
    set_env_line(daily, f"MIST_DEVICE_DIR={(tmp_path / 'device-dir').as_posix()}")
    before = daily.env.read_bytes()
    runner = FakeRunner()

    assert run(make_ctx(runner), *command_args(command, daily)) == 2

    assert runner.calls == []
    assert daily.env.read_bytes() == before
    assert "MIST_DAILY_DEVICE_BIND" in capsys.readouterr().err


@pytest.mark.parametrize("command", CHECKED_COMMANDS)
@pytest.mark.parametrize("port", ["8001", "8002", "7688", "7689", "7690", "0", "65536", "84x3"])
def test_refuses_a_device_port_that_is_the_websocket_an_allowlisted_or_no_port(
    make_ctx, devices_daily, command, port, capsys
):
    switch_ready(devices_daily)
    set_env_line(devices_daily, f"MIST_DAILY_DEVICE_PORT={port}")
    runner = FakeRunner()

    assert run(make_ctx(runner), *command_args(command, devices_daily)) == 2

    assert runner.calls == []
    assert "MIST_DAILY_DEVICE_PORT" in capsys.readouterr().err


@pytest.mark.parametrize("command", CHECKED_COMMANDS)
@pytest.mark.parametrize("line", [None, "MIST_DEVICE_DIR="])
def test_refuses_the_bind_without_a_device_dir(make_ctx, tmp_path, daily, command, line, capsys):
    switch_ready(daily)
    enable_devices(daily, tmp_path, device_dir=False)
    if line is not None:
        set_env_line(daily, line)
    runner = FakeRunner()

    assert run(make_ctx(runner), *command_args(command, daily)) == 2

    assert runner.calls == []
    assert "MIST_DEVICE_DIR" in capsys.readouterr().err


@pytest.mark.parametrize("bind", ["10.1.2.3", "172.16.0.9", "172.31.255.1", "192.168.1.20"])
def test_up_accepts_a_private_bind_with_a_device_dir(make_ctx, tmp_path, daily, bind):
    set_env_line(daily, f"MIST_DAILY_DEVICE_BIND={bind}")
    set_env_line(daily, f"MIST_DEVICE_DIR={(tmp_path / 'device-dir').as_posix()}")
    set_env_line(daily, "MIST_DAILY_DEVICE_PORT=8443")
    runner = FakeRunner(devices_up_responses(daily))

    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 0


# _foreign_containers


def foreign(root: Root, ctx, labels_by_service: dict[str, str]) -> list[str]:
    """`_foreign_containers` over one container per entry; an empty service has no label."""
    inst = instance._load_instance(root.path, ctx)
    containers = []
    for service, files in labels_by_service.items():
        labels = {"com.docker.compose.project.config_files": files}
        if service:
            labels["com.docker.compose.service"] = service
        name = f"{root.project}-{service or 'unlabelled'}-1"
        containers.append(instance.ContainerInfo(name, IMAGE_ID, labels))
    return instance._foreign_containers(inst, containers)


@pytest.mark.parametrize("service", ["mist-neo4j", "mist-llm", "mist-backup", ""])
def test_with_the_bind_set_a_container_keeps_its_old_one_file_label(
    make_ctx, devices_daily, service
):
    assert foreign(devices_daily, make_ctx(), {service: str(devices_daily.compose_file())}) == []


@pytest.mark.parametrize(
    "service", ["mist-neo4j", "mist-llm", "mist-backup", "", "mist-backend", FORWARDER]
)
def test_with_the_bind_set_the_two_file_label_passes(make_ctx, devices_daily, service):
    assert foreign(devices_daily, make_ctx(), {service: both_files(devices_daily)}) == []


@pytest.mark.parametrize("service", ["mist-backend", FORWARDER])
def test_with_the_bind_set_the_backend_and_forwarder_need_the_overlay(
    make_ctx, devices_daily, service
):
    found = foreign(devices_daily, make_ctx(), {service: str(devices_daily.compose_file())})

    assert found == [f"mist-daily-{service}-1 uses {devices_daily.compose_file()}"]


@pytest.mark.parametrize("service", ["mist-neo4j", "mist-llm", "mist-backup", "", FORWARDER])
def test_with_the_bind_unset_a_container_keeps_its_two_file_label(make_ctx, daily, service):
    assert foreign(daily, make_ctx(), {service: both_files(daily)}) == []


def test_with_the_bind_unset_the_backend_must_not_carry_the_overlay(make_ctx, daily):
    found = foreign(daily, make_ctx(), {"mist-backend": both_files(daily)})

    assert found == [f"mist-daily-mist-backend-1 uses {both_files(daily)}"]


@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("bind", [False, True])
@pytest.mark.parametrize("service", ["mist-neo4j", "mist-llm", "mist-backend", FORWARDER, ""])
@pytest.mark.parametrize(
    "files",
    [
        pytest.param(lambda root: "/elsewhere/docker-compose.yml", id="foreign-file"),
        pytest.param(
            lambda root: f"{root.compose_file()},/elsewhere/override.yml", id="foreign-second"
        ),
        pytest.param(lambda root: str(root.compose_file(OLD_TAG)), id="old-release"),
        pytest.param(lambda root: both_files(root, OLD_TAG), id="old-release-overlay"),
        pytest.param(lambda root: f"{overlay_file(root)},{root.compose_file()}", id="reversed"),
        pytest.param(lambda root: "", id="no-label"),
    ],
)
def test_a_foreign_file_or_another_releases_files_still_fail(
    make_ctx, tmp_path, daily, lora, bind, service, files
):
    if bind:
        enable_devices(daily, tmp_path)
    if lora:
        enable_lora(daily)
    assert len(foreign(daily, make_ctx(), {service: files(daily)})) == 1


# instance_up


def test_up_starts_the_forwarder_in_its_own_call_after_the_services(
    make_ctx, devices_daily, capsys
):
    (devices_daily.ops / "backups-armed").write_text("{}", encoding="utf-8")
    runner = FakeRunner(devices_up_responses(devices_daily))

    assert run(make_ctx(runner), "up", "--root", str(devices_daily.path)) == 0

    base = devices_base(devices_daily)
    assert compose_calls(runner) == [
        [*base, "up", "-d", "mist-neo4j", "mist-llm", "mist-backend"],
        [*base, "--profile", "backup", "up", "-d", "mist-backup"],
        [*base, "up", "-d", FORWARDER],
    ]
    assert f"started {FORWARDER}" in capsys.readouterr().out


def test_up_retries_the_forwarder_every_30_seconds_until_it_starts(make_ctx, devices_daily):
    forward = [fail(1, b"cannot assign requested address"), fail(), ok()]
    runner = FakeRunner(devices_up_responses(devices_daily, forward))
    clock = FakeClock()

    assert run(make_ctx(runner, clock), "up", "--root", str(devices_daily.path)) == 0

    forward_call = [*devices_base(devices_daily), "up", "-d", FORWARDER]
    assert compose_calls(runner).count(forward_call) == 3
    assert clock.sleeps == [30.0, 30.0]


def test_up_gives_up_on_the_forwarder_at_the_wait_minutes_deadline(make_ctx, devices_daily, capsys):
    refused = fail(1, b"cannot assign requested address")
    runner = FakeRunner(devices_up_responses(devices_daily, refused))
    clock = FakeClock()
    args = ("up", "--root", str(devices_daily.path), "--wait-minutes", "2")

    assert run(make_ctx(runner, clock), *args) == 1

    base = devices_base(devices_daily)
    calls = compose_calls(runner)
    # The services started once, before the first forwarder attempt, and stay up.
    assert calls[0] == [*base, "up", "-d", "mist-neo4j", "mist-llm", "mist-backend"]
    assert calls[1:] == [[*base, "up", "-d", FORWARDER]] * 5
    assert clock.sleeps == [30.0] * 4
    err = capsys.readouterr().err
    assert f"release {TAG} is up, but: {FORWARDER} did not start" in err
    assert "cannot assign requested address" in err


def test_the_forwarder_deadline_counts_from_the_start_of_up(make_ctx, devices_daily):
    responses = devices_up_responses(devices_daily, fail())
    responses[DOCKER_INFO] = [fail()] * 7 + [ok("27.0.0\n")]
    runner = FakeRunner(responses)
    clock = FakeClock()
    args = ("up", "--root", str(devices_daily.path), "--wait-minutes", "2")

    assert run(make_ctx(runner, clock), *args) == 1

    # Docker took 35 of the 120 seconds, which leaves the forwarder four attempts, not five.
    forward_call = [*devices_base(devices_daily), "up", "-d", FORWARDER]
    assert compose_calls(runner).count(forward_call) == 4
    assert clock.sleeps == [5.0] * 7 + [30.0] * 3


def test_up_without_the_bind_starts_no_forwarder_and_removes_nothing(make_ctx, daily):
    runner = FakeRunner(up_responses(daily))

    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 0

    assert not any(FORWARDER in call for call in runner.calls)
    assert not any("rm" in call for call in runner.calls)


def test_up_without_the_bind_removes_a_leftover_forwarder(make_ctx, daily, capsys):
    responses = up_responses(daily)
    responses.update(
        listing_responses(
            daily,
            {
                "mist-neo4j": str(daily.compose_file()),
                "mist-llm": str(daily.compose_file()),
                "mist-backend": str(daily.compose_file()),
                FORWARDER: both_files(daily),
            },
        )
    )
    remove = ("docker", "rm", "-f", f"mist-daily-{FORWARDER}-1")
    responses[remove] = ok()
    runner = FakeRunner(responses)

    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 0

    assert runner.calls[-1] == list(remove)
    assert runner.calls.count(list(project_ps(daily.project))) == 1
    assert f"removed the leftover {FORWARDER}" in capsys.readouterr().out


def test_up_reports_a_leftover_forwarder_it_could_not_remove(make_ctx, daily, capsys):
    responses = up_responses(daily)
    responses.update(
        listing_responses(
            daily, {"mist-backend": str(daily.compose_file()), FORWARDER: both_files(daily)}
        )
    )
    responses[("docker", "rm", "-f", f"mist-daily-{FORWARDER}-1")] = fail(1, b"in use")
    runner = FakeRunner(responses)

    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 1

    err = capsys.readouterr().err
    assert FORWARDER in err and "in use" in err


def test_up_with_the_bind_set_flags_a_backend_without_the_overlay(make_ctx, devices_daily, capsys):
    responses = devices_up_responses(devices_daily)
    responses.update(
        listing_responses(devices_daily, {"mist-backend": str(devices_daily.compose_file())})
    )
    runner = FakeRunner(responses)

    assert run(make_ctx(runner), "up", "--root", str(devices_daily.path)) == 1

    err = capsys.readouterr().err
    assert "mist-daily-mist-backend-1" in err
    assert str(overlay_file(devices_daily)) in err


# cmd_status


def forwarder_state(root: Root, state: str) -> dict:
    argv = ("docker", "inspect", "--format", STATE_FORMAT, f"{root.project}-{FORWARDER}-1")
    return {argv: ok(state + "\n")}


def devices_status_responses(root: Root, state: str | None) -> dict:
    responses = status_responses(root)
    ps = responses.pop((*root.base(), "ps", "--format", "json"))
    responses[(*devices_base(root), "ps", "--format", "json")] = ps
    labels = {
        "mist-neo4j": str(root.compose_file()),
        "mist-llm": str(root.compose_file()),
        "mist-backend": both_files(root),
    }
    if state is not None:
        labels[FORWARDER] = both_files(root)
        responses.update(forwarder_state(root, state))
    responses.update(listing_responses(root, labels))
    return responses


@pytest.mark.parametrize(
    ("state", "line"),
    [
        ("running", "device-forward: running"),
        ("exited", "device-forward: exited"),
        ("created", "device-forward: exited (created)"),
        (None, "device-forward: absent"),
    ],
)
def test_status_prints_the_forwarders_state(make_ctx, devices_daily, capsys, state, line):
    runner = FakeRunner(devices_status_responses(devices_daily, state))

    code = run(make_ctx(runner, fetch=status_fetch()), "status", "--root", str(devices_daily.path))

    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("backend: tag ")
    assert lines[1] == line
    assert lines[2].startswith("gaming-mode: ")


def test_status_says_the_forwarder_state_is_unknown_when_the_listing_fails(
    make_ctx, devices_daily, capsys
):
    responses = devices_status_responses(devices_daily, "running")
    responses[project_ps(devices_daily.project)] = fail(1, b"daemon busy")
    runner = FakeRunner(responses)
    ctx = make_ctx(runner, fetch=status_fetch())

    assert run(ctx, "status", "--root", str(devices_daily.path)) == 1

    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("config-file check: failed (")
    assert lines[2] == "device-forward: unknown (the containers could not be listed)"


def test_status_without_the_bind_names_a_leftover_forwarder(make_ctx, daily, capsys):
    responses = status_responses(daily)
    responses.update(
        listing_responses(
            daily, {"mist-backend": str(daily.compose_file()), FORWARDER: both_files(daily)}
        )
    )
    responses.update(forwarder_state(daily, "running"))
    runner = FakeRunner(responses)

    run(make_ctx(runner, fetch=status_fetch()), "status", "--root", str(daily.path))

    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "device-forward: running (MIST_DAILY_DEVICE_BIND is unset; up removes it)"


# --- The LoRA overlay (T12) ------------------------------------------------------------------
#
# With `LLM_LORA_FILE` set and the release carrying `compose.lora.yml`, every compose call adds
# the overlay after the base file and before the device overlay, and `up` and `switch` refuse a
# release without it while the variable is set. The config-file checks accept the release's own
# files in that order, and hold mist-llm to the overlay exactly when compose adds it.

LORA_ADAPTER = "adapters/mist-capabilities-lora.gguf"
CHAT_SERVICES = ("mist-neo4j", "mist-llm", "mist-backend")
LLM_HEALTHY = ok(json.dumps([{"Service": "mist-llm", "State": "running", "Health": "healthy"}]))


def lora_file(root: Root, tag: str = TAG) -> Path:
    return root.path / "release" / tag / "deploy" / "daily" / "compose.lora.yml"


def lora_base(root: Root, tag: str = TAG) -> list[str]:
    return [*root.base(tag), "-f", str(lora_file(root, tag))]


def label(*paths: Path | str) -> str:
    return ",".join(str(path) for path in paths)


def enable_lora(root: Root, value: str = LORA_ADAPTER) -> None:
    set_env_line(root, f"LLM_LORA_FILE={value}")


def drop_lora_overlay(root: Root, tag: str = TAG) -> None:
    lora_file(root, tag).unlink()


RELEASE_SETS = {
    "base": lambda root: label(root.compose_file()),
    "base-lora": lambda root: label(root.compose_file(), lora_file(root)),
    "base-devices": lambda root: label(root.compose_file(), overlay_file(root)),
    "base-lora-devices": lambda root: label(
        root.compose_file(), lora_file(root), overlay_file(root)
    ),
}

LORA_FOREIGN_SETS = {
    "out-of-order": lambda root: label(root.compose_file(), overlay_file(root), lora_file(root)),
    "overlay-first": lambda root: label(lora_file(root), root.compose_file()),
    "old-release-overlay": lambda root: label(root.compose_file(), lora_file(root, OLD_TAG)),
    "outside-the-release": lambda root: label(
        root.compose_file(), root.path / "deploy" / "daily" / "compose.lora.yml"
    ),
}

OTHER_FOREIGN_SETS = {
    "foreign-file": lambda root: "/elsewhere/docker-compose.yml",
    "old-release": lambda root: str(root.compose_file(OLD_TAG)),
    "old-release-overlays": lambda root: label(
        root.compose_file(OLD_TAG), lora_file(root, OLD_TAG), overlay_file(root, OLD_TAG)
    ),
    "reversed": lambda root: label(overlay_file(root), lora_file(root), root.compose_file()),
    "no-label": lambda root: "",
}


def backup_run_with(prefix: list[str], root: Root, tag: str) -> tuple[str, ...]:
    """The pre-switch backup run under `prefix` instead of the release's bare compose file."""
    return (*prefix, *backup_run_call(root, tag)[len(root.base(tag)) :])


def lora_up_responses(root: Root, llm_files: str | None = None) -> dict:
    """`up` with the overlay on; mist-llm was recreated with it, the others kept their label."""
    base = lora_base(root)
    responses = {
        DOCKER_INFO: ok("27.0.0\n"),
        image_inspect(TAG): ok(IMAGE_ID + "\n"),
        NETWORK_INSPECT: ok("[]"),
        (*base, "up", "-d", *CHAT_SERVICES): ok(),
        (*base, "--profile", "backup", "up", "-d", "mist-backup"): ok(),
        extraction_label_ps(root.project, "mist-extraction-llm"): ok(),
        extraction_label_ps(root.project, "mist-extraction"): ok(),
    }
    llm = llm_files if llm_files is not None else RELEASE_SETS["base-lora"](root)
    responses.update(
        listing_responses(
            root,
            {
                "mist-neo4j": str(root.compose_file()),
                "mist-llm": llm,
                "mist-backend": str(root.compose_file()),
            },
        )
    )
    return responses


# Instance.compose


def test_compose_is_unchanged_while_the_adapter_is_unset(make_ctx, daily):
    assert lora_file(daily).is_file()

    assert instance._load_instance(daily.path, make_ctx()).compose() == daily.base()


@pytest.mark.parametrize("line", ["LLM_LORA_FILE=", 'LLM_LORA_FILE="   "'])
def test_a_blank_adapter_counts_as_unset(make_ctx, daily, line):
    set_env_line(daily, line)

    assert instance._load_instance(daily.path, make_ctx()).compose() == daily.base()


def test_compose_adds_the_lora_overlay_after_the_base_file(make_ctx, daily):
    enable_lora(daily)

    assert instance._load_instance(daily.path, make_ctx()).compose() == lora_base(daily)


def test_compose_puts_the_lora_overlay_before_the_device_overlay(make_ctx, devices_daily):
    enable_lora(devices_daily)

    assert instance._load_instance(devices_daily.path, make_ctx()).compose() == [
        *lora_base(devices_daily),
        "-f",
        str(overlay_file(devices_daily)),
        "--profile",
        "devices",
    ]


def test_compose_leaves_the_overlay_out_on_a_release_without_it(make_ctx, daily):
    drop_lora_overlay(daily)
    enable_lora(daily)

    assert instance._load_instance(daily.path, make_ctx()).compose() == daily.base()


# up, switch, down, status and gaming-mode off


def test_up_with_the_adapter_starts_the_services_with_the_overlay_and_exits_0(
    make_ctx, daily, capsys
):
    enable_lora(daily)
    (daily.ops / "backups-armed").write_text("{}", encoding="utf-8")
    runner = FakeRunner(lora_up_responses(daily))

    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 0

    assert compose_calls(runner) == [
        [*lora_base(daily), "up", "-d", *CHAT_SERVICES],
        [*lora_base(daily), "--profile", "backup", "up", "-d", "mist-backup"],
    ]
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("llm", ["base", "base-devices"])
def test_up_with_the_adapter_flags_an_llm_without_the_overlay(make_ctx, daily, capsys, llm):
    enable_lora(daily)
    runner = FakeRunner(lora_up_responses(daily, RELEASE_SETS[llm](daily)))

    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 1

    err = capsys.readouterr().err
    assert "mist-daily-mist-llm-1" in err
    assert str(lora_file(daily)) in err
    assert "mist-daily-mist-neo4j-1" not in err


def test_up_without_the_adapter_flags_an_llm_still_on_the_overlay(make_ctx, daily, capsys):
    responses = up_responses(daily)
    responses.update(containers_responses(daily, {"mist-llm": RELEASE_SETS["base-lora"](daily)}))
    runner = FakeRunner(responses)

    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 1

    assert "mist-daily-mist-llm-1" in capsys.readouterr().err


def test_up_refuses_a_release_without_the_overlay_while_the_adapter_is_set(make_ctx, daily, capsys):
    drop_lora_overlay(daily)
    enable_lora(daily)
    runner = FakeRunner()

    assert run(make_ctx(runner), "up", "--root", str(daily.path)) == 2

    assert runner.calls == []
    err = capsys.readouterr().err
    assert "LLM_LORA_FILE" in err and TAG in err


def test_switch_with_the_adapter_starts_the_new_release_with_its_overlay(make_ctx, daily):
    switch_ready(daily)
    enable_lora(daily)
    responses = switch_responses(daily)
    responses[backup_run_with(lora_base(daily, OLD_TAG), daily, OLD_TAG)] = ok(b"backup ok\n")
    responses.update(lora_up_responses(daily))
    runner = FakeRunner(responses)

    assert run(make_ctx(runner), "switch", TAG, "--root", str(daily.path)) == 0

    assert [*lora_base(daily), "up", "-d", *CHAT_SERVICES] in runner.calls
    assert [*daily.base(), "up", "-d", *CHAT_SERVICES] not in runner.calls


def test_switch_to_a_release_without_the_overlay_refuses_up_while_the_adapter_is_set(
    make_ctx, daily, capsys
):
    switch_ready(daily)
    drop_lora_overlay(daily)
    enable_lora(daily)
    responses = switch_responses(daily)
    responses[backup_run_with(lora_base(daily, OLD_TAG), daily, OLD_TAG)] = ok(b"backup ok\n")
    runner = FakeRunner(responses)

    assert run(make_ctx(runner), "switch", TAG, "--root", str(daily.path)) == 1

    assert not any("up" in call for call in compose_calls(runner))
    err = capsys.readouterr().err
    assert "LLM_LORA_FILE" in err and TAG in err


def test_down_and_status_run_on_a_release_without_the_overlay(make_ctx, daily, capsys):
    drop_lora_overlay(daily)
    enable_lora(daily)
    stop = (*daily.base(), "--profile", "backup", "--profile", "extraction", "stop")

    assert run(make_ctx(FakeRunner({stop: ok()})), "down", "--root", str(daily.path)) == 0

    runner = FakeRunner(status_responses(daily))
    code = run(make_ctx(runner, fetch=status_fetch()), "status", "--root", str(daily.path))
    assert code == 0
    assert "config-file mismatch" not in capsys.readouterr().out


def test_status_with_the_adapter_prints_no_config_file_mismatch(make_ctx, daily, capsys):
    enable_lora(daily)
    responses = status_responses(daily, mismatched={"mist-llm": RELEASE_SETS["base-lora"](daily)})
    responses[(*lora_base(daily), "ps", "--format", "json")] = responses.pop(
        (*daily.base(), "ps", "--format", "json")
    )
    runner = FakeRunner(responses)

    code = run(make_ctx(runner, fetch=status_fetch()), "status", "--root", str(daily.path))

    assert code == 0
    assert "config-file mismatch" not in capsys.readouterr().out


@pytest.mark.parametrize("has_overlay", [True, False])
def test_gaming_mode_off_starts_mist_llm_with_the_overlay_when_the_adapter_is_set(
    make_ctx, daily, has_overlay
):
    if not has_overlay:
        drop_lora_overlay(daily)
    enable_lora(daily)
    (daily.ops / "gpu-yielded").write_text(
        json.dumps({"v": 1, "since": "2026-10-23T08:00:00Z", "by": "manual"}), encoding="utf-8"
    )
    prefix = lora_base(daily) if has_overlay else daily.base()
    start = (*prefix, "up", "-d", "mist-llm")
    runner = FakeRunner({start: ok(), (*prefix, "ps", "--format", "json", "mist-llm"): LLM_HEALTHY})

    assert run(make_ctx(runner), "gaming-mode", "off", "--root", str(daily.path)) == 0

    assert runner.calls[0] == list(start)
    assert not (daily.ops / "gpu-yielded").exists()


# _foreign_containers


@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("bind", [False, True])
@pytest.mark.parametrize("service", ["mist-neo4j", "mist-backup", ""])
@pytest.mark.parametrize("files", list(RELEASE_SETS.values()), ids=list(RELEASE_SETS))
def test_a_service_with_no_exact_rule_may_carry_any_of_the_releases_file_sets(
    make_ctx, tmp_path, daily, lora, bind, service, files
):
    if bind:
        enable_devices(daily, tmp_path)
    if lora:
        enable_lora(daily)

    assert foreign(daily, make_ctx(), {service: files(daily)}) == []


@pytest.mark.parametrize("bind", [False, True])
@pytest.mark.parametrize(
    ("lora", "files", "passes"),
    [
        (True, "base-lora", True),
        (True, "base-lora-devices", True),
        (True, "base", False),
        (True, "base-devices", False),
        (False, "base", True),
        (False, "base-devices", True),
        (False, "base-lora", False),
        (False, "base-lora-devices", False),
    ],
)
def test_mist_llm_carries_the_lora_overlay_exactly_when_compose_adds_it(
    make_ctx, tmp_path, daily, bind, lora, files, passes
):
    if bind:
        enable_devices(daily, tmp_path)
    if lora:
        enable_lora(daily)

    found = foreign(daily, make_ctx(), {"mist-llm": RELEASE_SETS[files](daily)})

    assert found == ([] if passes else [f"mist-daily-mist-llm-1 uses {RELEASE_SETS[files](daily)}"])


def test_mist_llm_keeps_one_file_while_the_release_has_no_overlay(make_ctx, daily):
    drop_lora_overlay(daily)
    enable_lora(daily)

    assert foreign(daily, make_ctx(), {"mist-llm": str(daily.compose_file())}) == []
    assert len(foreign(daily, make_ctx(), {"mist-llm": RELEASE_SETS["base-lora"](daily)})) == 1


@pytest.mark.parametrize(
    ("bind", "files", "passes"),
    [
        (True, "base-lora-devices", True),
        (True, "base-lora", False),
        (False, "base-lora", True),
        (False, "base-lora-devices", False),
    ],
)
def test_the_backend_rule_is_unchanged_with_the_adapter_on(
    make_ctx, tmp_path, daily, bind, files, passes
):
    enable_lora(daily)
    if bind:
        enable_devices(daily, tmp_path)

    found = foreign(daily, make_ctx(), {"mist-backend": RELEASE_SETS[files](daily)})

    assert (found == []) is passes


@pytest.mark.parametrize("lora", [False, True])
def test_the_forwarder_may_carry_the_lora_overlay_beside_the_device_overlay(
    make_ctx, devices_daily, lora
):
    if lora:
        enable_lora(devices_daily)
    files = RELEASE_SETS["base-lora-devices"](devices_daily)

    assert foreign(devices_daily, make_ctx(), {FORWARDER: files}) == []
    assert (
        len(
            foreign(
                devices_daily, make_ctx(), {FORWARDER: RELEASE_SETS["base-lora"](devices_daily)}
            )
        )
        == 1
    )


@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("bind", [False, True])
@pytest.mark.parametrize(
    "service", ["mist-neo4j", "mist-llm", "mist-backend", FORWARDER, "mist-backup", ""]
)
@pytest.mark.parametrize("files", list(LORA_FOREIGN_SETS.values()), ids=list(LORA_FOREIGN_SETS))
def test_the_lora_overlays_own_foreign_cases_fail_on_every_service(
    make_ctx, tmp_path, daily, lora, bind, service, files
):
    if bind:
        enable_devices(daily, tmp_path)
    if lora:
        enable_lora(daily)

    assert len(foreign(daily, make_ctx(), {service: files(daily)})) == 1


# _is_current

CONFIG_HASH = "f" * 64


def extraction_container(
    service: str, files: str, *, config_hash: str = CONFIG_HASH, image_id: str = IMAGE_ID
) -> instance.ExtractionContainer:
    labels = {
        "com.docker.compose.project.config_files": files,
        instance.CONFIG_HASH_LABEL: config_hash,
    }
    return instance.ExtractionContainer(
        f"id-{service}", service, image_id, "running", "healthy", labels
    )


EXTRACTION_SERVICES = [instance.EXTRACTION_SERVICE, instance.EXTRACTION_LLM_SERVICE]


@pytest.mark.parametrize("service", EXTRACTION_SERVICES)
@pytest.mark.parametrize("files", list(RELEASE_SETS.values()), ids=list(RELEASE_SETS))
def test_an_extraction_container_from_any_of_the_releases_file_sets_is_current(
    make_ctx, daily, service, files
):
    inst = instance._load_instance(daily.path, make_ctx())
    container = extraction_container(service, files(daily))

    assert instance._is_current(inst, container, CONFIG_HASH, IMAGE_ID) is True


@pytest.mark.parametrize("service", EXTRACTION_SERVICES)
@pytest.mark.parametrize(
    "files",
    [*LORA_FOREIGN_SETS.values(), *OTHER_FOREIGN_SETS.values()],
    ids=[*LORA_FOREIGN_SETS, *OTHER_FOREIGN_SETS],
)
def test_an_extraction_container_from_other_files_is_stale(make_ctx, daily, service, files):
    inst = instance._load_instance(daily.path, make_ctx())
    container = extraction_container(service, files(daily))

    assert instance._is_current(inst, container, CONFIG_HASH, IMAGE_ID) is False


@pytest.mark.parametrize("files", list(RELEASE_SETS.values()), ids=list(RELEASE_SETS))
def test_an_extraction_container_with_another_hash_or_image_is_stale(make_ctx, daily, files):
    inst = instance._load_instance(daily.path, make_ctx())
    other_hash = extraction_container(
        instance.EXTRACTION_LLM_SERVICE, files(daily), config_hash="0"
    )
    other_image = extraction_container(instance.EXTRACTION_SERVICE, files(daily), image_id=OTHER_ID)

    assert instance._is_current(inst, other_hash, CONFIG_HASH, IMAGE_ID) is False
    assert instance._is_current(inst, other_image, CONFIG_HASH, IMAGE_ID) is False
