# mist-llm-finetune: a LoRA trainer for the interactive model (Gemma 4 E4B) and llama.cpp's LoRA
# converter at the served build, b11151.
#
# Standalone, from the repository root (H7 step 1):
#   docker build -f docker/llm-finetune/train.Dockerfile --build-arg GIT_SHA=<sha>
#     -t mist-llm-finetune:<sha> .
# and run with the GPU and no network, the worktree mounted at /work:
#   docker run --rm --gpus all --network none -v <wt>:/work:ro -v <drafts>/finetune:/finetune
#     -w /work mist-llm-finetune:<sha> python -m scripts.model_bench.finetune.train_lora <command>
#
# One venv, /opt/venv-finetune, serves training and conversion. llama.cpp's own converter pins
# (transformers 4.57.6, torch 2.11.0 CPU) cannot load Gemma 4, and the LoRA converter needs only
# torch, safetensors, numpy, gguf-py and the base's config.json, so a second venv would hold a
# second torch for no gain. gguf-py is installed from the same b11151 tree as the converter, with
# --no-deps; its dependencies are pinned in requirements-train.txt. The final step imports the
# stack and runs the converter's --help, so a pin that breaks either fails the build.
#
# llama.cpp b11151 is commit bd4f514db14d87fded667787a7a963bfbaa98e89 (the tag's object, a
# commit). The base image is the CUDA 12.8 runtime the voice images pin by digest
# (docker/voice-data/base.Dockerfile); torch's cu128 wheels bring their own CUDA libraries.
FROM docker.io/nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04@sha256:17e2934e1fa96152b14f78078bfbafd0f00f391df995dc6c641a720fce1202bb

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PATH=/opt/venv-finetune/bin:$PATH

# Ubuntu 22.04 ships Python 3.10, so 3.11 comes from the deadsnakes PPA, as in the voice images.
RUN apt-get update \
 && apt-get install -y --no-install-recommends software-properties-common gpg-agent ca-certificates \
 && add-apt-repository -y ppa:deadsnakes/ppa \
 && apt-get update \
 && apt-get install -y --no-install-recommends python3.11 python3.11-venv python3.11-dev build-essential git \
 && rm -rf /var/lib/apt/lists/*

COPY docker/llm-finetune/requirements-train.txt /opt/mist-finetune/requirements/requirements-train.txt
RUN python3.11 -m venv /opt/venv-finetune \
 && /opt/venv-finetune/bin/pip install --no-cache-dir -r /opt/mist-finetune/requirements/requirements-train.txt

RUN git clone --filter=blob:none https://github.com/ggml-org/llama.cpp /opt/llama.cpp \
 && git -C /opt/llama.cpp checkout --detach bd4f514db14d87fded667787a7a963bfbaa98e89 \
 && /opt/venv-finetune/bin/pip install --no-cache-dir --no-deps /opt/llama.cpp/gguf-py

RUN printf '%s\n' /opt/mist-finetune/code > /opt/venv-finetune/lib/python3.11/site-packages/mist-finetune-code.pth

ARG GIT_SHA
RUN test -n "$GIT_SHA" \
 && python3.11 -I -c 'import hashlib, json, pathlib, sys; reqs = sorted(pathlib.Path("/opt/mist-finetune/requirements").glob("*.txt")); record = {"image": "mist-llm-finetune", "git_sha": sys.argv[1], "llama_cpp_commit": sys.argv[2], "requirements": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in reqs}}; pathlib.Path("/etc/mist-finetune-image.json").write_text(json.dumps(record, indent=1) + "\n")' "$GIT_SHA" bd4f514db14d87fded667787a7a963bfbaa98e89

COPY scripts/model_bench/__init__.py /opt/mist-finetune/code/scripts/model_bench/__init__.py
COPY scripts/model_bench/finetune/ /opt/mist-finetune/code/scripts/model_bench/finetune/
RUN /opt/venv-finetune/bin/python -I -c 'import torch, transformers, transformers.models.gemma4, peft, bitsandbytes, accelerate, safetensors, gguf' \
 && /opt/venv-finetune/bin/python /opt/llama.cpp/convert_lora_to_gguf.py --help \
 && /opt/venv-finetune/bin/python -I -m scripts.model_bench.finetune.train_lora --help
