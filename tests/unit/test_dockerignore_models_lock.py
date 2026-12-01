"""Guard: the build context carries the files the Dockerfiles copy from `docker/`, and no others.

The backend Dockerfile copies `docker/backend/models.lock` into the model layer (plan T12), and
`docker/llm-finetune/train.Dockerfile` copies `docker/llm-finetune/requirements-train.txt`, but
`.dockerignore` excludes the whole `docker/` tree. Each file comes back by the same chained
re-include `docker/extraction/requirements.txt` uses: un-exclude the directory, re-exclude
everything directly inside it, re-include the one file. These tests parse `.dockerignore` with
Docker's matching rules and check that the models lock and the trainer's requirements are in the
context while every other path under `docker/backend/` and `docker/llm-finetune/` (the
Dockerfile, a host `.env`, a nested directory) stays out, and that every `COPY` source of the
trainer's Dockerfile is in the context.

Hermetic: parses the files only; no docker build.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERIGNORE_PATH = REPO_ROOT / ".dockerignore"
LOCK = "docker/backend/models.lock"
EXTRACTION_REQUIREMENTS = "docker/extraction/requirements.txt"
CHAIN = ["!docker/backend/", "docker/backend/*", "!docker/backend/models.lock"]
TRAIN_DOCKERFILE = REPO_ROOT / "docker" / "llm-finetune" / "train.Dockerfile"
TRAIN_REQUIREMENTS = "docker/llm-finetune/requirements-train.txt"
TRAIN_CHAIN = [
    "!docker/llm-finetune/",
    "docker/llm-finetune/*",
    "!docker/llm-finetune/requirements-train.txt",
]


def _translate(pattern: str) -> re.Pattern[str]:
    """Docker's pattern as a regex: `*` and `?` stop at `/`, `**` crosses it."""
    out, index = "", 0
    while index < len(pattern):
        char = pattern[index]
        if pattern.startswith("**/", index):
            out += "(?:.*/)?"
            index += 3
            continue
        if pattern.startswith("**", index):
            out += ".*"
            index += 2
            continue
        if char == "*":
            out += "[^/]*"
        elif char == "?":
            out += "[^/]"
        elif char == "[":
            end = pattern.index("]", index)
            out += pattern[index : end + 1]
            index = end
        else:
            out += re.escape(char)
        index += 1
    return re.compile(rf"^{out}$")


def _patterns() -> list[tuple[bool, str, re.Pattern[str]]]:
    """(exception, cleaned pattern, regex) for each `.dockerignore` line, in order.

    Docker trims each line, skips blanks and `#` comments, treats a leading `!` as an
    exception, and cleans the pattern the way Go's `filepath.Clean` does, so a trailing `/`
    is dropped and a leading `/` is ignored.
    """
    patterns = []
    for raw in DOCKERIGNORE_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        exception = line.startswith("!")
        pattern = line[1:].strip() if exception else line
        pattern = os.path.normpath(pattern).replace("\\", "/").lstrip("/")
        patterns.append((exception, pattern, _translate(pattern)))
    return patterns


def _excluded(path: str) -> bool:
    """moby/patternmatcher's `MatchesOrParentMatches`: the last pattern matching the path or
    one of its parent directories decides, and an exception pattern un-excludes.
    """
    parts = path.split("/")
    candidates = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    excluded = False
    for exception, _pattern, regex in _patterns():
        if any(regex.match(candidate) for candidate in candidates):
            excluded = not exception
    return excluded


def _files_under(directory: str) -> list[str]:
    root = REPO_ROOT / directory
    return sorted(
        path.relative_to(REPO_ROOT).as_posix() for path in root.rglob("*") if path.is_file()
    )


def _rules() -> list[str]:
    """`.dockerignore`'s rule lines, stripped, without blanks and comments, in order."""
    return [
        line.strip()
        for line in DOCKERIGNORE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _copy_sources(dockerfile: Path) -> list[str]:
    """The context sources of every `COPY` in `dockerfile`, with continuations joined.

    Flags (`--chown=...`) are dropped and the last argument, the destination, is not a source.
    A `COPY --from=<stage>` reads another stage, not the context, so it contributes nothing.
    """
    joined: list[str] = []
    pending = ""
    for raw in dockerfile.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not pending and (not line or line.startswith("#")):
            continue
        if line.endswith("\\"):
            pending += line[:-1].strip() + " "
            continue
        joined.append(pending + line)
        pending = ""
    sources = []
    for instruction in joined:
        words = instruction.split()
        if words[0].upper() != "COPY":
            continue
        if any(word.startswith("--from=") for word in words[1:]):
            continue
        arguments = [word for word in words[1:] if not word.startswith("--")]
        sources.extend(source.rstrip("/") for source in arguments[:-1])
    return sources


class TestMatcher:
    """The matcher reproduces the existing rules before it is trusted with the new ones."""

    @pytest.mark.parametrize(
        "path",
        ["docker/backend/Dockerfile", "docker/extraction/Dockerfile", ".git/HEAD", "a.wav"],
    )
    def test_excluded(self, path: str) -> None:
        assert _excluded(path)

    @pytest.mark.parametrize(
        "path", [EXTRACTION_REQUIREMENTS, "requirements.txt", "backend/server.py", "x/a.wav"]
    )
    def test_included(self, path: str) -> None:
        assert not _excluded(path)


class TestModelsLockContext:
    def test_lock_is_in_the_build_context(self) -> None:
        assert not _excluded(LOCK)

    def test_checker_script_is_in_the_build_context(self) -> None:
        assert not _excluded("scripts/check_models_lock.py")

    @pytest.mark.parametrize(
        "path",
        [
            "docker/backend/Dockerfile",
            "docker/backend/.env",
            "docker/backend/models.lock.bak",
            "docker/backend/README.md",
            "docker/backend/sub/models.lock",
            "docker/backend/sub/file.txt",
        ],
    )
    def test_every_other_path_under_docker_backend_stays_out(self, path: str) -> None:
        assert _excluded(path)

    def test_the_repository_docker_tree_contributes_only_the_three_files(self) -> None:
        """Of every file under `docker/` in the checkout, only the three re-included ones ship."""
        files = _files_under("docker")
        assert LOCK in files and "docker/backend/Dockerfile" in files
        assert TRAIN_REQUIREMENTS in files

        included = {path for path in files if not _excluded(path)}

        assert included == {EXTRACTION_REQUIREMENTS, LOCK, TRAIN_REQUIREMENTS}

    def test_the_chain_is_the_only_rule_naming_docker_backend(self) -> None:
        """The three chained lines, in order and after `docker/`, and no other rule, so the
        re-include cannot widen beyond the lock and nothing outside `docker/backend/` moves.
        """
        lines = _rules()
        naming = [line for line in lines if "docker/backend" in line]

        assert naming == CHAIN
        assert lines.index("docker/") < lines.index(CHAIN[0])


class TestTrainerRequirementsContext:
    """`train.Dockerfile` builds from the repository root, so its `COPY` sources must survive
    `.dockerignore`: the trainer's requirements come back by the chained re-include.
    """

    def test_requirements_are_in_the_build_context(self) -> None:
        assert not _excluded(TRAIN_REQUIREMENTS)

    @pytest.mark.parametrize(
        "path",
        [
            "docker/llm-finetune/train.Dockerfile",
            "docker/llm-finetune/.env",
            "docker/llm-finetune/requirements-train.txt.bak",
            "docker/llm-finetune/README.md",
            "docker/llm-finetune/sub/requirements-train.txt",
            "docker/llm-finetune/sub/file.txt",
        ],
    )
    def test_every_other_path_under_docker_llm_finetune_stays_out(self, path: str) -> None:
        assert _excluded(path)

    def test_the_chain_is_the_only_rule_naming_docker_llm_finetune(self) -> None:
        """The three chained lines, in order and after `docker/`, and no other rule, so the
        re-include cannot widen beyond the requirements file.
        """
        lines = _rules()
        naming = [line for line in lines if "docker/llm-finetune" in line]

        assert naming == TRAIN_CHAIN
        assert lines.index("docker/") < lines.index(TRAIN_CHAIN[0])

    def test_every_copy_source_of_the_trainer_dockerfile_is_in_the_build_context(self) -> None:
        """A source directory's files ship too, so a later `COPY` of an excluded path fails here
        rather than at the next `docker build`.
        """
        sources = _copy_sources(TRAIN_DOCKERFILE)
        assert TRAIN_REQUIREMENTS in sources

        missing = []
        for source in sources:
            path = REPO_ROOT / source
            assert path.exists(), f"COPY source {source} is not in the checkout"
            paths = [source]
            if path.is_dir():
                paths += [p for p in _files_under(source) if p.endswith(".py")]
            missing += [p for p in paths if _excluded(p)]

        assert missing == []
