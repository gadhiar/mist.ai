"""docker/llm-finetune/: the LoRA training image, checked statically (H7 step 1 builds it).

Read as `tests/unit/voice_data/test_dockerfiles.py` reads the voice images: instructions with
comments dropped and continuations joined. The image builds standalone from the repository root
(`docker build -f docker/llm-finetune/train.Dockerfile --build-arg GIT_SHA=<sha> .`): one FROM
pinned by digest and no BASE_IMAGE; every requirement pinned with `==` and its license named;
llama.cpp's converter and gguf-py checked out at the b11151 tag's full commit; and a build record
that refuses an empty `GIT_SHA`.
"""

from __future__ import annotations

import re
from pathlib import Path

from scripts.model_bench.finetune import train_lora

REPO = Path(__file__).resolve().parents[3]
FINETUNE_DIR = REPO / "docker" / "llm-finetune"
DOCKERFILE = FINETUNE_DIR / "train.Dockerfile"
REQUIREMENTS = FINETUNE_DIR / "requirements-train.txt"
VENV = "/opt/venv-finetune"
LLAMA_CPP = "/opt/llama.cpp"
B11151 = "bd4f514db14d87fded667787a7a963bfbaa98e89"
RECORD = "/etc/mist-finetune-image.json"
PIN = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[A-Za-z0-9.+!-]+)"
    r"\s+#\s+license:\s+(?P<license>\S.*)"
)
INDEX = re.compile(r"--extra-index-url https://download\.pytorch\.org/whl/cu\d+")
LICENSES = {
    "Apache-2.0",
    "BSD-3-Clause",
    "MIT",
    "MPL-2.0 AND MIT",
    "PSF-2.0",
}
STACK = {
    "torch",
    "transformers",
    "tokenizers",
    "safetensors",
    "huggingface-hub",
    "accelerate",
    "peft",
    "bitsandbytes",
    "numpy",
    "jinja2",
}


def instructions(path: Path) -> list[str]:
    """Return the Dockerfile's instructions, comments dropped and continuations joined."""
    joined: list[str] = []
    pending = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not pending and (not line or line.startswith("#")):
            continue
        if line.endswith("\\"):
            pending += line[:-1].strip() + " "
            continue
        joined.append(pending + line)
        pending = ""
    assert not pending, f"{path.name} ends inside a continuation"
    return joined


def requirement_lines() -> list[str]:
    lines = REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def test_the_directory_holds_one_image_and_one_requirements_file() -> None:
    assert sorted(p.name for p in FINETUNE_DIR.iterdir()) == [
        "requirements-train.txt",
        "train.Dockerfile",
    ]


def test_image_builds_standalone_from_a_digest_pinned_base() -> None:
    steps = instructions(DOCKERFILE)
    [base] = [s for s in steps if s.startswith("FROM ")]
    assert steps[0] == base
    assert re.fullmatch(r"FROM \S+:\S+@sha256:[0-9a-f]{64}", base), base
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert "BASE_IMAGE" not in text


def test_no_step_copies_the_whole_context_or_fetches_with_add() -> None:
    for step in instructions(DOCKERFILE):
        words = step.split()
        sources = [w for w in words[1:-1] if not w.startswith("--")]
        if words[0] == "COPY":
            assert not set(sources) & {".", "./"}, step
        assert words[0] != "ADD", step


def test_requirements_install_into_the_venv() -> None:
    steps = instructions(DOCKERFILE)
    target = "/opt/mist-finetune/requirements/requirements-train.txt"
    assert f"COPY docker/llm-finetune/requirements-train.txt {target}" in steps
    [install] = [s for s in steps if f"-r {target}" in s]
    assert f"python3.11 -m venv {VENV}" in install
    assert f"{VENV}/bin/pip install --no-cache-dir -r {target}" in install


def test_llama_cpp_is_checked_out_at_the_b11151_commit() -> None:
    steps = instructions(DOCKERFILE)
    [clone] = [s for s in steps if "github.com/ggml-org/llama.cpp" in s]
    assert (
        f"git clone --filter=blob:none https://github.com/ggml-org/llama.cpp {LLAMA_CPP}" in clone
    )
    assert f"git -C {LLAMA_CPP} checkout --detach {B11151}" in clone
    assert clone.index("git clone") < clone.index("checkout --detach")
    # gguf-py comes from the same tree, with its dependencies pinned in requirements-train.txt.
    assert f"{VENV}/bin/pip install --no-cache-dir --no-deps {LLAMA_CPP}/gguf-py" in clone
    assert clone.index("checkout --detach") < clone.index("gguf-py")
    assert train_lora.LLAMA_CPP_COMMIT == B11151
    assert str(train_lora.CONVERTER) == f"{LLAMA_CPP}/convert_lora_to_gguf.py"


def test_build_record_refuses_an_empty_git_sha() -> None:
    steps = instructions(DOCKERFILE)
    assert steps.count("ARG GIT_SHA") == 1
    arg = steps.index("ARG GIT_SHA")
    for step in steps[:arg]:
        assert "GIT_SHA" not in step, step
    [record] = [s for s in steps if RECORD in s]
    assert steps.index(record) == arg + 1
    assert record.startswith('RUN test -n "$GIT_SHA" && ')
    assert record.endswith(f' "$GIT_SHA" {B11151}')
    # The sha is the last thing the venv and llama.cpp layers see, so a new commit reuses them.
    installs = [i for i, s in enumerate(steps) if "pip install" in s]
    assert installs and max(installs) < arg


def test_code_is_copied_after_the_record_and_checked_last() -> None:
    steps = instructions(DOCKERFILE)
    record = next(i for i, s in enumerate(steps) if RECORD in s)
    copies = [s for s in steps[record:] if s.startswith("COPY scripts/")]
    assert copies == [
        "COPY scripts/model_bench/__init__.py /opt/mist-finetune/code/scripts/model_bench/__init__.py",
        "COPY scripts/model_bench/finetune/ /opt/mist-finetune/code/scripts/model_bench/finetune/",
    ]
    pth = f"{VENV}/lib/python3.11/site-packages/mist-finetune-code.pth"
    assert f"RUN printf '%s\\n' /opt/mist-finetune/code > {pth}" in steps[:record]
    final = steps[-1]
    assert final.startswith(f"RUN {VENV}/bin/python -I -c "), final
    for module in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "gguf"):
        assert re.search(rf"\b{module}\b", final), module
    assert "transformers.models.gemma4" in final
    assert f"{VENV}/bin/python {LLAMA_CPP}/convert_lora_to_gguf.py --help" in final
    assert f"{VENV}/bin/python -I -m scripts.model_bench.finetune.train_lora --help" in final


def test_requirements_header_says_the_pins_are_unverified_until_h7_step_1() -> None:
    lines = REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    header = " ".join(line.lstrip("# ") for line in lines if line.startswith("#"))
    assert lines[0].startswith("#")
    assert "unverified until H7 step 1" in " ".join(header.split())


def test_every_requirement_is_pinned_with_its_license() -> None:
    names: set[str] = set()
    for line in requirement_lines():
        if INDEX.fullmatch(line):
            continue
        match = PIN.fullmatch(line)
        assert match, line
        assert match.group("license") in LICENSES, line
        names.add(match.group("name").lower())
    missing = sorted(STACK - names)
    assert not missing, missing


def test_torch_comes_from_one_cuda_index() -> None:
    indexes = [line for line in requirement_lines() if INDEX.fullmatch(line)]
    assert len(indexes) == 1
