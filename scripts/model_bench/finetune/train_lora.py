"""Train a LoRA adapter for Gemma 4 E4B on requests MIST's production chat turn sent.

`python -m scripts.model_bench.finetune.train_lora <command>`, in the `mist-llm-finetune` image
with the GPU and no network (plan mist-tool-call-precision v2, T11 and H7):

- `check --base <dir> --data <jsonl>` renders each example's `request` with the base tokenizer's
  chat template and compares the token count with the server's `prompt_tokens`, so the trainer
  is shown to train on the prompt llama-server saw before any GPU time is spent.
- `smoke --base <dir> --tokens <n>` loads the base as `train` does and runs one LoRA step on one
  synthetic sequence of `n` tokens, printing the load mode and the peak GPU memory.
- `train --base <dir> --data <jsonl> --out <dir> --max-hours <h> --max-seq <n>` trains the
  adapter with loss on the target's tokens only, computing logits only at the positions that
  predict them: Gemma's vocabulary of about 262k makes full-sequence logits the largest buffer.
- `convert --adapter <dir> --base <dir> --out <file.gguf>` runs llama.cpp's
  `convert_lora_to_gguf.py` from the served build, b11151, so llama-server's `--lora` reads it.

The examples are T10's (`scripts/model_bench/capability_tools/finetune_data.py`), one JSON
object a line: `{"id", "voice", "request", "target": {"content", "tool_calls"}, "prompt_tokens"}`.

torch, transformers, peft and bitsandbytes are imported inside the functions that need them: the
worker image that runs the unit tests has none of the training stack, and the tests drive every
part that does not touch a model.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import random
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

LLAMA_CPP_COMMIT = "bd4f514db14d87fded667787a7a963bfbaa98e89"
"""llama.cpp b11151, the build `mist-llm` serves; the image checks the converter out here."""

LLAMA_CPP_DIR = Path("/opt/llama.cpp")
CONVERTER = LLAMA_CPP_DIR / "convert_lora_to_gguf.py"

GIB = 1024**3
TRAIN_RESERVE_BYTES = 3 * GIB
"""GPU memory kept free beyond the weights for activations, LoRA state and target logits.

An estimate: `smoke` at the longest length is what shows a load mode fits.
"""

SMOKE_TARGET_TOKENS = 1024
"""Target positions in the smoke sequence: above H1's longest generation, 884 tokens."""

PROJECTIONS = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)
TOWER_MARKERS = ("vision", "audio", "multi_modal")
"""A module whose path has a segment containing one of these is outside the language model."""

LoadMode = Literal["bf16", "4-bit"]


@dataclass(frozen=True, slots=True)
class Hyperparameters:
    """The training settings, recorded in `train.json`."""

    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    learning_rate: float = 1e-4
    epochs: int = 2
    gradient_accumulation: int = 8
    warmup_fraction: float = 0.05
    max_grad_norm: float = 1.0
    seed: int = 20261201


HYPERPARAMETERS = Hyperparameters()


class ExampleError(ValueError):
    """An examples file line that is not in T10's format."""


class RenderError(ValueError):
    """An example whose target the chat template does not render after its prompt."""


class ChatTokenizer(Protocol):
    """The part of a Hugging Face tokenizer the renderer uses."""

    bos_token_id: int | None

    def apply_chat_template(self, conversation: list[dict], **kwargs: object) -> str:
        """Render a conversation with the model's chat template."""
        ...

    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]:
        """Return the token ids of `text`."""
        ...


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One capability call the target makes."""

    name: str
    arguments: dict


@dataclass(frozen=True, slots=True)
class Example:
    """One trained pass: the request the turn sent and the reply to learn."""

    id: str
    voice: bool
    request: dict
    target_content: str
    target_tool_calls: tuple[ToolCall, ...]
    prompt_tokens: int

    @property
    def messages(self) -> list[dict]:
        """The request's messages, as the server received them."""
        return self.request["messages"]

    @property
    def tools(self) -> list[dict] | None:
        """The request's tools, or None when it sent none."""
        return self.request.get("tools")

    @property
    def template_kwargs(self) -> dict:
        """The `chat_template_kwargs` the request sent in `extra_body`, as llama-server reads them."""
        return (self.request.get("extra_body") or {}).get("chat_template_kwargs") or {}


@dataclass(frozen=True, slots=True)
class Rendered:
    """An example's tokens: the prompt, then the target the loss is taken on."""

    id: str
    input_ids: tuple[int, ...]
    prompt_len: int

    @property
    def length(self) -> int:
        """Prompt plus target tokens."""
        return len(self.input_ids)

    @property
    def loss_mask(self) -> tuple[int, ...]:
        """1 on each target token, 0 on each prompt token."""
        return (0,) * self.prompt_len + (1,) * (self.length - self.prompt_len)


@dataclass(frozen=True, slots=True)
class CheckResult:
    """How many prompts were rendered, and each whose count differs from the server's."""

    rendered: int
    mismatched: tuple[tuple[str, int, int], ...]


# --- the example loader ---------------------------------------------------------------------


def _require(condition: bool, line: int, what: str) -> None:
    if not condition:
        raise ExampleError(f"line {line}: {what}")


def example_from_object(obj: object, *, line: int) -> Example:
    """Validate one parsed line; errors name the line and the key, never a value."""
    _require(isinstance(obj, dict), line, "not a JSON object")
    assert isinstance(obj, dict)
    for key in ("id", "voice", "request", "target", "prompt_tokens"):
        _require(key in obj, line, f"missing {key!r}")
    _require(isinstance(obj["id"], str) and bool(obj["id"]), line, "'id' is not a non-empty string")
    _require(isinstance(obj["voice"], bool), line, "'voice' is not a boolean")
    tokens = obj["prompt_tokens"]
    _require(
        isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0,
        line,
        "'prompt_tokens' is not a non-negative integer",
    )
    request = obj["request"]
    _require(isinstance(request, dict), line, "'request' is not an object")
    messages = request.get("messages")
    _require(
        isinstance(messages, list) and all(isinstance(m, dict) for m in messages),
        line,
        "'request.messages' is not a list of objects",
    )
    tools = request.get("tools")
    _require(tools is None or isinstance(tools, list), line, "'request.tools' is not a list")
    extra = request.get("extra_body")
    _require(
        extra is None or isinstance(extra, dict), line, "'request.extra_body' is not an object"
    )
    kwargs = (extra or {}).get("chat_template_kwargs")
    _require(
        kwargs is None or isinstance(kwargs, dict),
        line,
        "'request.extra_body.chat_template_kwargs' is not an object",
    )
    target = obj["target"]
    _require(isinstance(target, dict), line, "'target' is not an object")
    _require(isinstance(target.get("content"), str), line, "'target.content' is not a string")
    calls = target.get("tool_calls")
    _require(isinstance(calls, list), line, "'target.tool_calls' is not a list")
    parsed: list[ToolCall] = []
    for call in calls:
        _require(
            isinstance(call, dict)
            and isinstance(call.get("name"), str)
            and isinstance(call.get("arguments"), dict),
            line,
            "a 'target.tool_calls' entry is not {name: string, arguments: object}",
        )
        parsed.append(ToolCall(name=call["name"], arguments=call["arguments"]))
    return Example(
        id=obj["id"],
        voice=obj["voice"],
        request=request,
        target_content=target["content"],
        target_tool_calls=tuple(parsed),
        prompt_tokens=tokens,
    )


def load_examples(path: Path) -> list[Example]:
    """Read T10's examples file; any malformed line or a repeated id refuses the whole file."""
    examples: list[Example] = []
    seen: set[str] = set()
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ExampleError(f"line {number}: not JSON ({error.msg})") from error
        example = example_from_object(obj, line=number)
        if example.id in seen:
            raise ExampleError(f"line {number}: duplicate id {example.id}")
        seen.add(example.id)
        examples.append(example)
    if not examples:
        raise ExampleError(f"no examples in {path}")
    return examples


# --- rendering ------------------------------------------------------------------------------


def template_messages(messages: Sequence[dict]) -> list[dict]:
    """Return a copy of the messages with JSON-string tool-call arguments parsed to objects.

    The OpenAI client sends a history call's `arguments` as a JSON string; llama-server parses
    it before its template renders the call, so the trainer hands the template the same object.
    """
    out = copy.deepcopy(list(messages))
    for message in out:
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict) or not isinstance(function.get("arguments"), str):
                continue
            try:
                parsed = json.loads(function["arguments"])
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                function["arguments"] = parsed
    return out


def target_message(example: Example) -> dict:
    """The target as the assistant message a chat template renders."""
    message: dict = {"role": "assistant", "content": example.target_content}
    if example.target_tool_calls:
        message["tool_calls"] = [
            {"type": "function", "function": {"name": c.name, "arguments": dict(c.arguments)}}
            for c in example.target_tool_calls
        ]
    return message


def _render_text(
    tokenizer: ChatTokenizer, example: Example, messages: list[dict], *, generation: bool
) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tools=example.tools,
        add_generation_prompt=generation,
        tokenize=False,
        **example.template_kwargs,
    )


def _encode(tokenizer: ChatTokenizer, text: str) -> list[int]:
    """Tokenize a rendered conversation with exactly one BOS at its start.

    llama-server drops a template's leading BOS text and adds the vocabulary's BOS itself, so a
    template that writes `<bos>` and one that does not both reach the model with one BOS.
    """
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    bos = tokenizer.bos_token_id
    if bos is not None and (not ids or ids[0] != bos):
        ids.insert(0, bos)
    return ids


def prompt_ids(tokenizer: ChatTokenizer, example: Example) -> list[int]:
    """The request's prompt as the server renders it, with the generation prompt.

    The request's tools and `chat_template_kwargs` go to the template as llama-server passes them.
    """
    messages = template_messages(example.messages)
    return _encode(tokenizer, _render_text(tokenizer, example, messages, generation=True))


def render_example(tokenizer: ChatTokenizer, example: Example) -> Rendered:
    """The prompt's tokens followed by the target's, as the template renders the reply.

    The target is what the template appends for the assistant message, so the model learns the
    text it would have generated. A template that renders the conversation with the reply
    differently from the prompt (a thinking channel opened only for generation, say) would
    train on a prompt the server never sent, so that example is refused.
    """
    prompt = prompt_ids(tokenizer, example)
    messages = [*template_messages(example.messages), target_message(example)]
    full = _encode(tokenizer, _render_text(tokenizer, example, messages, generation=False))
    if full[: len(prompt)] != prompt:
        raise RenderError(f"{example.id}: the target is not rendered after its prompt")
    if len(full) == len(prompt):
        raise RenderError(f"{example.id}: no target tokens")
    return Rendered(id=example.id, input_ids=tuple(full), prompt_len=len(prompt))


def target_positions(
    input_ids: Sequence[int], loss_mask: Sequence[int]
) -> tuple[list[int], list[int]]:
    """The positions whose logits predict each target token, and those tokens.

    Position `i - 1` predicts token `i`, so these are the only positions the language-model
    head is run on.
    """
    if len(input_ids) != len(loss_mask):
        raise ValueError("input_ids and loss_mask differ in length")
    if loss_mask and loss_mask[0]:
        raise ValueError("the first token cannot be a target: no position predicts it")
    positions = [i - 1 for i, keep in enumerate(loss_mask) if keep]
    labels = [input_ids[i] for i, keep in enumerate(loss_mask) if keep]
    return positions, labels


def select_by_length(
    rendered: Iterable[Rendered], max_seq: int
) -> tuple[list[Rendered], list[Rendered]]:
    """Split examples into those at most `max_seq` tokens long and those refused."""
    kept: list[Rendered] = []
    refused: list[Rendered] = []
    for item in rendered:
        (kept if item.length <= max_seq else refused).append(item)
    return kept, refused


def check_examples(tokenizer: ChatTokenizer, examples: Iterable[Example]) -> CheckResult:
    """Render each prompt and list each whose count differs from the server's `prompt_tokens`."""
    rendered = 0
    mismatched: list[tuple[str, int, int]] = []
    for example in examples:
        count = len(prompt_ids(tokenizer, example))
        rendered += 1
        if count != example.prompt_tokens:
            mismatched.append((example.id, count, example.prompt_tokens))
    return CheckResult(rendered=rendered, mismatched=tuple(mismatched))


# --- the base weights -----------------------------------------------------------------------


def weight_bytes(base: Path) -> int:
    """The size of the base's safetensors files: the bf16 weights' size in memory."""
    files = sorted(base.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {base}")
    return sum(f.stat().st_size for f in files)


def choose_load_mode(*, weight_bytes: int, free_bytes: int) -> LoadMode:
    """bf16 when the weights and the training reserve fit the free GPU memory, else 4-bit."""
    return "bf16" if weight_bytes + TRAIN_RESERVE_BYTES <= free_bytes else "4-bit"


def architecture(base: Path) -> str:
    """The model class the base's `config.json` names, loaded so its weight names are kept."""
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    names = config.get("architectures")
    if not isinstance(names, list) or not names or not isinstance(names[0], str):
        raise ValueError(f"{base / 'config.json'} names no architectures")
    return names[0]


def lora_target_modules(linear_names: Iterable[str]) -> list[str]:
    """The language model's attention and MLP projections, by full module name.

    Full names keep the vision and audio towers out, whose layers can share the projection
    names; llama-server applies the adapter to the text model only.
    """
    targets = [
        name
        for name in linear_names
        if name.rsplit(".", 1)[-1] in PROJECTIONS
        and not any(marker in part for part in name.split(".") for marker in TOWER_MARKERS)
    ]
    if not targets:
        raise ValueError("no LoRA target: the model has no language-model projection")
    return targets


def convert_command(adapter: Path, base: Path, out: Path) -> list[str]:
    """llama.cpp's LoRA converter on the adapter, writing f16 tensors."""
    return [
        sys.executable,
        str(CONVERTER),
        "--base",
        str(base),
        "--outfile",
        str(out),
        "--outtype",
        "f16",
        str(adapter),
    ]


def load_tokenizer(base: Path) -> ChatTokenizer:
    """The base's tokenizer; it must carry the chat template the renderer applies."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(base))
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(f"the tokenizer in {base} has no chat template")
    return tokenizer


# --- host memory: the placement rule, the hooks and the spill verdict -------------------------


HOST_MEMORY_MODULES = ("model.language_model.embed_tokens_per_layer",)
"""Modules kept in host memory while training, by their name in the loaded model.

E4B's per-layer embedding table is [262144, 10752], 5.25 GiB in bf16, and bitsandbytes quantises
linear layers only, so on the GPU it alone takes about half the 12 GB card. It is a lookup at
the model's input, outside the checkpointed decoder layers, so host memory serves it with one
transfer of the looked-up rows per forward. `embed_tokens` stays on the GPU: the output head
shares its weight.
"""

COMPUTE_DEVICE = 0
"""The GPU every module not in host memory loads on."""

DeviceMap = dict[str, int | str]


class HostMemoryError(RuntimeError):
    """A module meant for host memory whose weight is not a CPU tensor of the module's shape."""


@dataclass(frozen=True, slots=True)
class HostModule:
    """A module held in host memory, as `smoke` prints it and `train.json` records it."""

    name: str
    device: str
    dtype: str


def host_memory_device_map(
    tensor_names: Iterable[str],
    *,
    hosts: Sequence[str] = HOST_MEMORY_MODULES,
    device: int = COMPUTE_DEVICE,
) -> DeviceMap:
    """The `device_map` that puts each host module the model has on the CPU, the rest on `device`.

    `tensor_names` are the model's parameter and buffer names. A model without a host module
    gets today's `{"": device}`. Otherwise the map has no root key: each module on the path to
    a host module is split into its children and its own tensors, each child or tensor mapped
    whole. accelerate's dispatch gives a root key that is not offloaded a hook that places every
    submodule on its device (from memory, unverified for accelerate 1.8.1), which would copy the
    table to the GPU at load, the copy this map exists to prevent.
    """
    names = list(tensor_names)
    present = [h for h in hosts if any(n.startswith(h + ".") for n in names)]
    if not present:
        return {"": device}
    device_map: DeviceMap = {}

    def split(prefix: str) -> None:
        dot = f"{prefix}." if prefix else ""
        children: dict[str, bool] = {}
        for name in names:
            if not name.startswith(dot):
                continue
            head, sep, _ = name[len(dot) :].partition(".")
            path = dot + head
            children[path] = children.get(path, False) or bool(sep)
        for path, is_module in children.items():
            if path in present:
                device_map[path] = "cpu"
            elif is_module and any(h.startswith(path + ".") for h in present):
                split(path)
            else:
                device_map[path] = device

    split("")
    return device_map


def host_modules(device_map: DeviceMap) -> tuple[str, ...]:
    """The modules a `device_map` puts in host memory."""
    return tuple(name for name, place in device_map.items() if place == "cpu")


def _move(value: object, device: object) -> object:
    to = getattr(value, "to", None)
    return to(device) if callable(to) else value


def _ids_to_host(module: object, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """Forward pre-hook: the token ids go to the CPU, where the table is."""
    return (
        tuple(_move(a, "cpu") for a in args),
        {k: _move(v, "cpu") for k, v in kwargs.items()},
    )


def _output_to(device: object) -> Callable[[object, tuple, object], object]:
    """Forward hook: only the looked-up rows cross to the decoder's device."""

    def hook(module: object, args: tuple, output: object) -> object:
        return _move(output, device)

    return hook


def _hook_weights_map(hook: object) -> object:
    """The data accelerate's offload hook keeps for its module, or None.

    A `SequentialHook` holds its hooks in `hooks`; the offload hook among them carries the map.
    """
    for candidate in (hook, *getattr(hook, "hooks", ())):
        weights_map = getattr(candidate, "weights_map", None)
        if weights_map is not None:
            return weights_map
    return None


def keep_in_host_memory(module: object, compute_device: object) -> None:
    """Hold `module`'s weight in host memory in bf16 and move only its output to the GPU.

    accelerate's offload hook would copy the whole table to `compute_device` on every forward,
    so it is removed as accelerate's `remove_hook_from_module` does (`detach_hook`, the forward
    restored, both attributes deleted), without importing accelerate, so the tests run without
    it. An offloaded weight is left on `meta`; its data is in the hook's `weights_map` (from
    memory, unverified for accelerate 1.8.1), so it is restored from there. The module is hooked
    itself, not a call site, since the model calls it from more than one place.
    """
    import torch

    weight = module.weight
    shape = tuple(weight.shape)  # a meta weight keeps the shape the checkpoint loaded into
    hook = getattr(module, "_hf_hook", None)
    weights_map = _hook_weights_map(hook)
    if hook is not None:
        hook.detach_hook(module)
        del module._hf_hook
    if hasattr(module, "_old_forward"):
        module.forward = module._old_forward
        del module._old_forward
    weight = module.weight
    if weight.device.type == "meta":
        data = weights_map.get("weight") if weights_map is not None else None
        if data is None:
            raise HostMemoryError("the weight is on meta and the offload hook kept no data for it")
        module.weight = torch.nn.Parameter(data, requires_grad=weight.requires_grad)
        weight = module.weight
    if weight.device.type != "cpu" or tuple(weight.shape) != shape:
        raise HostMemoryError(
            f"the weight is a {weight.device.type} tensor of shape {tuple(weight.shape)}, "
            f"not a CPU tensor of shape {shape}"
        )
    module.to(device="cpu", dtype=torch.bfloat16)
    module.register_forward_pre_hook(_ids_to_host, with_kwargs=True)
    module.register_forward_hook(_output_to(compute_device))


def spills(*, peak_reserved_bytes: int, free_bytes: int) -> bool:
    """Whether a step reserved more GPU memory than was free at load.

    Past that, the Windows driver spills to shared system memory and a step slows many times
    over; the allocator cap should turn that into an out-of-memory error first, and this check
    shows it held.
    """
    return peak_reserved_bytes > free_bytes


# --- the GPU path (the trainer stack is imported here) ---------------------------------------


@dataclass(frozen=True, slots=True)
class LoadInfo:
    """How the base was loaded, recorded by `smoke` and in `train.json`."""

    mode: LoadMode
    architecture: str
    weight_bytes: int
    free_bytes: int
    total_bytes: int
    host_modules: tuple[HostModule, ...]
    peak_allocated_at_load: int
    peak_reserved_at_load: int
    peak_host_bytes_at_load: int


@dataclass(frozen=True, slots=True)
class RunCounters:
    """How far a `train` run got, whatever stopped it, and the plan it ran to.

    `planned` is the plan in force when the run stopped: the re-plan once the first step was
    measured, else `planned_before_measure`. `first_step_seconds` is None when no step finished.
    `examples_seen` counts the examples that went into a finished optimizer step.
    """

    steps: int
    planned: int
    planned_before_measure: int
    warmup: int
    first_step_seconds: float | None
    first_step_tokens: int
    examples_seen: int
    stopped_by: str
    gpu_hours: float
    peak_allocated_bytes: int
    peak_reserved_bytes: int


def train_record(
    *,
    info: LoadInfo,
    counters: RunCounters,
    examples_read: int,
    examples_trained: int,
    refused: int,
    max_seq: int,
    max_hours: float,
    data_file: str,
    data_sha256: str,
    hp: Hyperparameters = HYPERPARAMETERS,
) -> dict:
    """`train.json`: the same record for a finished run and one stopped by out-of-memory.

    `stopped_by` is `epochs` when the run finished the steps `--epochs` asks for, `plan` when
    it finished a plan the hours had cut, `max-hours` when the deadline came first, and
    `out-of-memory`. The first step's seconds over its tokens is the pace the plan was set at.
    """
    measured = counters.first_step_seconds is not None
    return {
        "hyperparameters": asdict(hp),
        "load_mode": info.mode,
        "architecture": info.architecture,
        "weight_bytes": info.weight_bytes,
        "free_bytes_at_load": info.free_bytes,
        "host_memory_modules": [asdict(m) for m in info.host_modules],
        "peak_gpu_bytes_allocated": counters.peak_allocated_bytes,
        "peak_gpu_bytes_reserved": counters.peak_reserved_bytes,
        "examples_read": examples_read,
        "examples_trained": examples_trained,
        "examples_refused_longer_than_max_seq": refused,
        "max_seq": max_seq,
        "data_file": data_file,
        "data_sha256": data_sha256,
        "first_step_seconds": counters.first_step_seconds,
        "first_step_tokens": counters.first_step_tokens,
        "planned_steps_before_measure": counters.planned_before_measure,
        "planned_steps_after_measure": counters.planned if measured else None,
        "planned_steps": counters.planned,
        "warmup_steps": counters.warmup,
        "optimizer_steps": counters.steps,
        "examples_seen": counters.examples_seen,
        "stopped_by": counters.stopped_by,
        "max_hours": max_hours,
        "gpu_hours": round(counters.gpu_hours, 4),
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
    }


def _load_base(base: Path, hp: Hyperparameters) -> tuple[object, LoadInfo]:
    """Load the base in bf16 or 4-bit as the free GPU memory allows, with LoRA attached.

    The allocator is capped at the memory free at load before any weight loads, so an
    allocation past it raises out-of-memory instead of spilling to shared system memory.
    """
    import resource

    import torch
    import transformers
    from peft import LoraConfig, get_peft_model

    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(free / total, COMPUTE_DEVICE)
    size = weight_bytes(base)
    mode = choose_load_mode(weight_bytes=size, free_bytes=free)
    name = architecture(base)
    model_class = getattr(transformers, name)
    # The placement rule needs every parameter and buffer name before any weight loads: a
    # skeleton on `meta` has them and allocates nothing.
    with torch.device("meta"):
        skeleton = model_class(transformers.AutoConfig.from_pretrained(str(base)))
    names = [n for n, _ in skeleton.named_parameters(remove_duplicate=False)]
    names += [n for n, _ in skeleton.named_buffers(remove_duplicate=False)]
    del skeleton
    device_map = host_memory_device_map(names)
    hosts = host_modules(device_map)
    kwargs: dict = {"dtype": torch.bfloat16, "device_map": device_map}
    if mode == "4-bit":
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            # bitsandbytes refuses a cpu entry without it; it loads that module in float32.
            llm_int8_enable_fp32_cpu_offload=bool(hosts),
        )
    model = model_class.from_pretrained(str(base), **kwargs)
    modules = dict(model.named_modules())
    held: list[HostModule] = []
    for host in hosts:
        module = modules.get(host)
        if module is None:
            raise HostMemoryError(f"{host} is mapped to the cpu but is not in the loaded model")
        keep_in_host_memory(module, torch.device("cuda", COMPUTE_DEVICE))
        held.append(
            HostModule(
                name=host,
                device=str(module.weight.device),
                dtype=str(module.weight.dtype).removeprefix("torch."),
            )
        )
    # A tensor the map names on its own belongs to a module split around a host module, which
    # no dispatch hook places; a buffer that is not in the checkpoint is not loaded there either.
    for key, place in device_map.items():
        owner, _, leaf = key.rpartition(".")
        if place == "cpu" or key in modules or owner not in modules:
            continue
        buffer = dict(modules[owner].named_buffers(recurse=False)).get(leaf)
        if buffer is not None:
            setattr(modules[owner], leaf, buffer.to(place))
    # Frozen base in its load dtype: peft's prepare_model_for_kbit_training would cast every
    # unquantized tensor, the large embeddings included, to float32.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    linear = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    config = LoraConfig(
        r=hp.rank,
        lora_alpha=hp.alpha,
        lora_dropout=hp.dropout,
        target_modules=lora_target_modules(linear),
        bias="none",
    )
    torch.manual_seed(hp.seed)
    model = get_peft_model(model, config)
    info = LoadInfo(
        mode=mode,
        architecture=name,
        weight_bytes=size,
        free_bytes=free,
        total_bytes=total,
        host_modules=tuple(held),
        peak_allocated_at_load=torch.cuda.max_memory_allocated(),
        peak_reserved_at_load=torch.cuda.max_memory_reserved(),
        # KiB on Linux, where the trainer image runs.
        peak_host_bytes_at_load=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    # The step's peak is then its own, not the load's.
    torch.cuda.reset_peak_memory_stats()
    return model, info


def _example_loss(model: object, input_ids: Sequence[int], loss_mask: Sequence[int]) -> object:
    """Cross-entropy on the target tokens, with logits computed at their positions only."""
    import torch
    import torch.nn.functional as F  # noqa: N812

    positions, labels = target_positions(input_ids, loss_mask)
    device = next(p for p in model.parameters() if p.requires_grad).device
    ids = torch.tensor([list(input_ids)], device=device)
    kwargs: dict = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "logits_to_keep": torch.tensor(positions, device=device),
        "use_cache": False,
    }
    if "token_type_ids" in inspect.signature(model.get_base_model().forward).parameters:
        kwargs["token_type_ids"] = torch.zeros_like(ids)
    logits = model(**kwargs).logits
    if logits.shape[-2] != len(positions):
        raise RuntimeError(
            f"the model computed logits at {logits.shape[-2]} positions, not the "
            f"{len(positions)} target positions: logits_to_keep was not applied"
        )
    return F.cross_entropy(logits[0].float(), torch.tensor(labels, device=device))


def _gib(value: int) -> str:
    return f"{value / GIB:.2f} GiB"


def _smoke(base: Path, tokens: int) -> int:
    import torch

    if not torch.cuda.is_available():
        print("smoke: FAIL no CUDA device")
        return 1

    def print_peaks(label: str) -> None:
        print(
            f"{label} {_gib(torch.cuda.max_memory_allocated())} allocated, "
            f"{_gib(torch.cuda.max_memory_reserved())} reserved"
        )

    tokenizer = load_tokenizer(base)
    try:
        model, info = _load_base(base, HYPERPARAMETERS)
    except torch.cuda.OutOfMemoryError:
        print("smoke: FAIL out of GPU memory while loading, capped at the memory free at load")
        print_peaks("smoke: peak at load")
        return 1
    print(f"smoke: load {info.mode} ({info.architecture})")
    print(
        f"smoke: weights {_gib(info.weight_bytes)}, free at load {_gib(info.free_bytes)} "
        f"of {_gib(info.total_bytes)}, allocator capped there"
    )
    for held in info.host_modules:
        print(f"smoke: host memory {held.name} on {held.device}, {held.dtype}")
    if not info.host_modules:
        print("smoke: host memory none")
    print(
        f"smoke: peak at load {_gib(info.peak_allocated_at_load)} allocated, "
        f"{_gib(info.peak_reserved_at_load)} reserved, "
        f"host resident {_gib(info.peak_host_bytes_at_load)}"
    )
    text = "The kitchen light is on and the alarm for work rings at seven. "
    ids = _encode(tokenizer, text)
    while len(ids) < tokens:
        ids.extend(tokenizer.encode(text, add_special_tokens=False))
    ids = ids[:tokens]
    targets = min(SMOKE_TARGET_TOKENS, tokens - 1)
    mask = (0,) * (tokens - targets) + (1,) * targets
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=HYPERPARAMETERS.learning_rate
    )
    started = time.monotonic()
    try:
        loss = _example_loss(model, ids, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], HYPERPARAMETERS.max_grad_norm
        )
        optimizer.step()
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        print(f"smoke: FAIL out of GPU memory in the step, capped at {_gib(info.free_bytes)}")
        print_peaks("smoke: peak in the step")
        return 1
    seconds = time.monotonic() - started
    value = loss.item()
    reserved = torch.cuda.max_memory_reserved()
    print_peaks("smoke: peak in the step")
    print(
        f"smoke: {tokens} tokens, {targets} target positions, loss {value:.4f}, "
        f"step {seconds:.1f} s"
    )
    if not math.isfinite(value):
        print(f"smoke: FAIL loss is {value}")
        return 1
    if spills(peak_reserved_bytes=reserved, free_bytes=info.free_bytes):
        print(
            f"smoke: FAIL peak reserved {_gib(reserved)} exceeds the "
            f"{_gib(info.free_bytes)} free at load"
        )
        return 1
    print("smoke: ok")
    return 0


def _lr_factor(step: int, warmup: int, total: int) -> float:
    """The learning rate's share of its peak after `step` scheduler steps.

    A linear warm-up over `warmup` steps, then a linear decay that reaches zero at `total`, so
    the plan's last optimizer step leaves the rate at zero.
    """
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


PLAN_MARGIN = 0.05
"""The share of the hours left after the first step that the re-plan leaves unplanned.

A later step can run slower than the first step's pace predicts; `--max-hours` still stops the
run then, but before its decay has ended.
"""

StopReason = Literal["epochs", "plan", "max-hours"]


def seeded_order(kept: Sequence[Rendered], *, epochs: int, seed: int) -> list[Rendered]:
    """Every epoch's examples in the order they train: one seeded shuffle an epoch.

    The whole order is drawn before the first step, from one generator, so the re-plan sums
    the lengths of the examples the run will actually take, in the order it takes them.
    """
    rng = random.Random(seed)
    order: list[Rendered] = []
    for _ in range(epochs):
        epoch = list(kept)
        rng.shuffle(epoch)
        order.extend(epoch)
    return order


def step_tokens(lengths: Sequence[int], accumulation: int) -> list[int]:
    """The tokens each optimizer step trains on, `accumulation` examples a step.

    The last step takes the examples left over, so the list's length is the steps the epochs
    ask for.
    """
    return [sum(lengths[i : i + accumulation]) for i in range(0, len(lengths), accumulation)]


def warmup_steps(planned: int, fraction: float) -> int:
    """The warm-up: `fraction` of the plan, at least one step."""
    return max(1, round(planned * fraction))


def fit_plan(
    tokens: Sequence[int],
    *,
    first_step_seconds: float,
    seconds_left: float,
    margin: float = PLAN_MARGIN,
) -> int:
    """The optimizer steps to plan once the first has run, counting it.

    The pace is the first step's seconds over its tokens. The steps after it are priced at that
    pace by their own tokens, in order, and the plan ends before the first that would not
    finish inside `seconds_left` less `margin` of it. `tokens` holds the steps the epochs ask
    for, so the plan is the smaller of those and the steps that fit the hours.
    """
    if not tokens or tokens[0] <= 0:
        raise ValueError("no first step to measure the pace by")
    pace = first_step_seconds / tokens[0]
    budget = seconds_left * (1 - margin)
    spent = 0.0
    planned = 1
    for count in tokens[1:]:
        spent += pace * count
        if spent > budget:
            break
        planned += 1
    return planned


def stop_after_step(
    *, steps: int, planned: int, cut: bool, now: float, deadline: float
) -> StopReason | None:
    """Why the run stops after its `steps`-th optimizer step, or None to go on.

    A run that has reached its plan stops on it: `plan` when the hours cut the plan (`cut`),
    `epochs` when the epochs set it. Otherwise the deadline stops a run whose pace slowed.
    """
    if steps >= planned:
        return "plan" if cut else "epochs"
    if now >= deadline:
        return "max-hours"
    return None


def _train(
    *,
    base: Path,
    data: Path,
    out: Path,
    max_hours: float,
    max_seq: int,
    examples: Sequence[Example],
    kept: Sequence[Rendered],
    refused: int,
    hp: Hyperparameters = HYPERPARAMETERS,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Train to the plan `--epochs` asks for, re-planned once to fit `--max-hours`.

    The first optimizer step is timed from the first example's forward to the optimizer's
    update; its pace sets the plan (`fit_plan`), and the warm-up and decay are set to that plan
    before the scheduler takes its first step, so a run that ends on its plan has annealed.
    """
    import torch

    if not torch.cuda.is_available():
        print("train: FAIL no CUDA device")
        return 1
    started = clock()
    deadline = started + max_hours * 3600
    model, info = _load_base(base, hp)
    print(f"train: load {info.mode} ({info.architecture})")
    for held in info.host_modules:
        print(f"train: host memory {held.name} on {held.device}, {held.dtype}")
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=hp.learning_rate, weight_decay=0.0)
    order = seeded_order(kept, epochs=hp.epochs, seed=hp.seed)
    tokens = step_tokens([item.length for item in order], hp.gradient_accumulation)
    planned_before = len(tokens)
    planned = planned_before
    warmup = warmup_steps(planned, hp.warmup_fraction)
    # The lambda reads `warmup` and `planned` when called, so the re-plan reaches it.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _lr_factor(step, warmup, planned)
    )
    model.train()
    steps = 0
    micro = 0
    seen = 0
    first_seconds: float | None = None
    window: list[float] = []
    stopped_by = "epochs"

    def optimizer_step() -> None:
        nonlocal steps, seen, planned, warmup, first_seconds
        torch.nn.utils.clip_grad_norm_(trainable, hp.max_grad_norm)
        optimizer.step()
        steps += 1
        seen = micro
        if steps == 1:
            now = clock()
            first_seconds = now - step_started
            planned = fit_plan(
                tokens, first_step_seconds=first_seconds, seconds_left=deadline - now
            )
            warmup = warmup_steps(planned, hp.warmup_fraction)
            print(
                f"train: first step {first_seconds:.1f} s for {tokens[0]} tokens; "
                f"plan {planned_before} -> {planned} steps, warm-up {warmup}",
                flush=True,
            )
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if steps % 10 == 0 or steps == planned:
            hours = (clock() - started) / 3600
            mean = sum(window) / len(window)
            print(f"train: step {steps}/{planned} loss {mean:.4f} at {hours:.2f} h", flush=True)
            window.clear()

    loss = None
    step_started = clock()
    try:
        for item in order:
            loss = _example_loss(model, item.input_ids, item.loss_mask)
            (loss / hp.gradient_accumulation).backward()
            window.append(loss.item())
            micro += 1
            if micro % hp.gradient_accumulation and micro < len(order):
                continue
            optimizer_step()
            stop = stop_after_step(
                steps=steps,
                planned=planned,
                cut=planned < planned_before,
                now=clock(),
                deadline=deadline,
            )
            if stop is not None:
                stopped_by = stop
                break
    except torch.cuda.OutOfMemoryError:
        # The allocator is capped at the memory free at load, so this is where a spill would
        # have been. The steps done so far are saved, so the run still reports how far it got.
        stopped_by = "out-of-memory"
        print(f"train: FAIL out of GPU memory after {steps} of {planned} steps", flush=True)
    if stopped_by == "out-of-memory":
        loss = None
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    counters = RunCounters(
        steps=steps,
        planned=planned,
        planned_before_measure=planned_before,
        warmup=warmup,
        first_step_seconds=None if first_seconds is None else round(first_seconds, 3),
        first_step_tokens=tokens[0],
        examples_seen=seen,
        stopped_by=stopped_by,
        gpu_hours=(clock() - started) / 3600,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    record = train_record(
        info=info,
        counters=counters,
        examples_read=len(examples),
        examples_trained=len(kept),
        refused=refused,
        max_seq=max_seq,
        max_hours=max_hours,
        data_file=data.name,
        data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
        hp=hp,
    )
    (out / "train.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"train: saved {steps} steps to {out} ({stopped_by}, {counters.gpu_hours:.2f} GPU hours)")
    return 1 if stopped_by == "out-of-memory" else 0


# --- the commands ---------------------------------------------------------------------------


def cmd_check(args: argparse.Namespace) -> int:
    try:
        examples = load_examples(args.data)
    except ExampleError as error:
        print(f"check: FAIL {error}")
        return 1
    result = check_examples(load_tokenizer(args.base), examples)
    for example_id, rendered, server in result.mismatched:
        print(f"check: {example_id} rendered {rendered}, server {server}")
    print(f"check: {result.rendered} rendered, {len(result.mismatched)} mismatched")
    return 1 if result.mismatched else 0


def cmd_smoke(args: argparse.Namespace) -> int:
    return _smoke(args.base, args.tokens)


def cmd_train(args: argparse.Namespace) -> int:
    if (args.out / "adapter_config.json").exists():
        print(f"train: FAIL {args.out} already holds an adapter")
        return 1
    try:
        examples = load_examples(args.data)
    except ExampleError as error:
        print(f"train: FAIL {error}")
        return 1
    tokenizer = load_tokenizer(args.base)
    rendered: list[Rendered] = []
    errors: list[RenderError] = []
    for example in examples:
        try:
            rendered.append(render_example(tokenizer, example))
        except RenderError as error:
            errors.append(error)
    for error in errors:
        print(f"train: {error}")
    if errors:
        print(f"train: FAIL {len(errors)} of {len(examples)} examples not rendered")
        return 1
    kept, refused = select_by_length(rendered, args.max_seq)
    for item in refused:
        print(f"train: refused {item.id}, {item.length} tokens")
    print(f"train: {len(kept)} kept, {len(refused)} refused longer than --max-seq {args.max_seq}")
    if not kept:
        print("train: FAIL no example left to train on")
        return 1
    return _train(
        base=args.base,
        data=args.data,
        out=args.out,
        max_hours=args.max_hours,
        max_seq=args.max_seq,
        examples=examples,
        kept=kept,
        refused=len(refused),
        hp=replace(HYPERPARAMETERS, epochs=args.epochs),
    )


def cmd_convert(args: argparse.Namespace) -> int:
    if not (args.adapter / "adapter_config.json").is_file():
        print(f"convert: FAIL no adapter_config.json in {args.adapter}")
        return 1
    done = subprocess.run(convert_command(args.adapter, args.base, args.out), check=False)
    if done.returncode == 0:
        print(f"convert: wrote {args.out}")
    return done.returncode


def _at_least(minimum: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return value

    return parse


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError("must be above 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.model_bench.finetune.train_lora", description=__doc__.split("\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="compare rendered prompts with the server's counts")
    check.add_argument("--base", type=Path, required=True)
    check.add_argument("--data", type=Path, required=True)
    check.set_defaults(handler=cmd_check)

    smoke = commands.add_parser("smoke", help="one LoRA step on a synthetic sequence")
    smoke.add_argument("--base", type=Path, required=True)
    smoke.add_argument("--tokens", type=_at_least(2), required=True)
    smoke.set_defaults(handler=cmd_smoke)

    train = commands.add_parser("train", help="train the adapter")
    train.add_argument("--base", type=Path, required=True)
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--max-hours", type=_positive_float, required=True)
    train.add_argument("--max-seq", type=_at_least(1), required=True)
    train.add_argument(
        "--epochs",
        type=_at_least(1),
        default=HYPERPARAMETERS.epochs,
        help="passes over the examples to plan; --max-hours can cut the plan",
    )
    train.set_defaults(handler=cmd_train)

    convert = commands.add_parser("convert", help="convert the adapter to GGUF for llama-server")
    convert.add_argument("--adapter", type=Path, required=True)
    convert.add_argument("--base", type=Path, required=True)
    convert.add_argument("--out", type=Path, required=True)
    convert.set_defaults(handler=cmd_convert)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
