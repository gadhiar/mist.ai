"""Contract of the opt-in LoRA overlay, `deploy/daily/compose.lora.yml`.

Hermetic: parses the committed YAML, the env example, the README and llama-server's captured
help; no docker, no network. Compose replaces a `command` sequence from an overlay rather than
merging it, so the overlay repeats the base command; these tests pin that the repeat stays equal,
that the adapter is the only addition, and that the base file stays free of the adapter, so an
unset `LLM_LORA_FILE` leaves today's server byte-equal.
"""

import re
from pathlib import Path

import pytest
import yaml

from scripts.daily import instance

REPO_ROOT = Path(__file__).resolve().parents[3]
DAILY_DIR = REPO_ROOT / "deploy" / "daily"
OVERLAY_PATH = DAILY_DIR / "compose.lora.yml"
COMPOSE_PATH = DAILY_DIR / "compose.yml"
ENV_EXAMPLE_PATH = DAILY_DIR / "daily.env.example"
README_PATH = DAILY_DIR / "README.md"
SERVER_HELP = REPO_ROOT / "tests/unit/model_bench/fixtures/host/llama_server_help_b11151.txt"

LLM = "mist-llm"
VARIABLE = "LLM_LORA_FILE"
ADAPTER_ARGS = ["--lora", "/models/${LLM_LORA_FILE:?set LLM_LORA_FILE in daily.env}"]
EXAMPLE_ASSIGNMENT = re.compile(r"^(#\s*)?([A-Z][A-Z0-9_]*)=(.*)$")


@pytest.fixture(scope="module")
def overlay() -> dict:
    return yaml.safe_load(OVERLAY_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))


def _readme_section(title: str) -> str:
    text = README_PATH.read_text(encoding="utf-8")
    start = text.index(f"\n## {title}\n")
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else len(text)]


def test_the_overlay_changes_only_the_llm_command(overlay):
    assert set(overlay) == {"services"}
    assert set(overlay["services"]) == {LLM}
    assert set(overlay["services"][LLM]) == {"command"}


def test_the_overlay_command_is_the_base_command_then_the_adapter(overlay, compose):
    base = compose["services"][LLM]["command"]

    assert overlay["services"][LLM]["command"] == [*base, *ADAPTER_ARGS]


def test_the_adapter_is_read_from_the_models_mount_the_model_uses(compose):
    service = compose["services"][LLM]

    assert "${MODELS_DIR:?set MODELS_DIR in daily.env}:/models:ro" in service["volumes"]
    assert ADAPTER_ARGS[1].startswith("/models/")


def test_the_base_compose_file_still_knows_nothing_of_the_adapter():
    text = COMPOSE_PATH.read_text(encoding="utf-8")
    for word in (VARIABLE, "--lora", "compose.lora.yml"):
        assert word not in text, word


def test_llama_server_takes_the_adapter_as_an_argument_with_no_environment_variable():
    lines = SERVER_HELP.read_text(encoding="utf-8").splitlines()
    (index,) = (i for i, line in enumerate(lines) if line.startswith("--lora FNAME"))
    entry = [lines[index]]
    for line in lines[index + 1 :]:
        if not line.startswith(" "):
            break
        entry.append(line)

    assert "LoRA adapter" in " ".join(entry)
    assert "(env:" not in " ".join(entry)


def test_the_release_carries_the_overlay_where_the_cli_looks_for_it():
    assert instance.LORA_COMPOSE_FILE == "deploy/daily/compose.lora.yml"
    assert REPO_ROOT.joinpath(*instance.LORA_COMPOSE_FILE.split("/")) == OVERLAY_PATH
    assert instance.LORA_COMPOSE_FILE.startswith(instance.RELEASE_EXTRACT_PREFIXES)


def test_the_env_example_offers_the_adapter_commented_out():
    found = {}
    for line in ENV_EXAMPLE_PATH.read_text(encoding="utf-8").splitlines():
        match = EXAMPLE_ASSIGNMENT.match(line.strip())
        if match:
            found[match.group(2)] = (bool(match.group(1)), match.group(3))

    commented, value = found[VARIABLE]
    assert commented is True, "LLM_LORA_FILE must be commented out, so no adapter loads"
    assert re.fullmatch(r"<[a-z0-9][a-z0-9-]*>", value), value


def test_the_readme_lists_the_variable():
    rows = [line for line in _readme_section("Variables").splitlines() if f"`{VARIABLE}`" in line]

    assert len(rows) == 1
    assert "compose.lora.yml" in rows[0]


def test_the_readme_says_how_to_turn_the_adapter_on_and_off():
    section = " ".join(_readme_section("LoRA adapter").split())

    for phrase in (VARIABLE, "compose.lora.yml", "MODELS_DIR", "instance.py up", "switch"):
        assert phrase in section, phrase
