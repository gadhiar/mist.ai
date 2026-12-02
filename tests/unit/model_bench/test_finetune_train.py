"""The LoRA trainer's logic, without the trainer stack.

The worker image has transformers 4.57.6 with no `gemma4` module and no peft, trl, datasets or
accelerate, so these tests drive the parts that need none of them: argument parsing, the example
loader, rendering over a fake tokenizer (the loss mask and the positions whose logits are
computed), the `--max-seq` refusal, the `check` arithmetic, the bf16 or 4-bit choice, the LoRA
target names and the converter's command line. Whether the pinned stack loads and trains E4B is
H7 step 1's `smoke`.

T14's host-memory parts run on torch alone: the placement rule, `keep_in_host_memory` on a small
embedding with a `meta` compute device and a fake accelerate hook, the spill verdict and the
out-of-memory record. Whether transformers accepts the `cpu` mapping, and the real peak, are H7
step 1b's to show.
"""

from __future__ import annotations

import dataclasses
import json
import random
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from scripts.model_bench.finetune import train_lora as tl

REPO = Path(__file__).resolve().parents[3]
BOS = 2


class FakeTokenizer:
    """A character tokenizer with one special token and a small chat template.

    `<bos>` is one token (id 2); every other character is its code point. The template writes
    the tools, then each message as `<role>content` plus its tool calls and `<end>`, and the
    generation prompt is `<assistant>`, so a prompt render is a prefix of the render with the
    assistant's message appended, as a well-formed chat template is.
    """

    bos_token_id = BOS
    chat_template = "fake"

    def __init__(self, *, write_bos: bool = True, generation_prompt: str = "<assistant>") -> None:
        self.write_bos = write_bos
        self.generation_prompt = generation_prompt
        self.calls: list[dict] = []

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        add_generation_prompt: bool = False,
        tokenize: bool = False,
        **kwargs: object,
    ) -> str:
        assert tokenize is False
        self.calls.append(
            {"messages": messages, "tools": tools, "generation": add_generation_prompt, **kwargs}
        )
        out = "<bos>" if self.write_bos else ""
        if tools:
            out += "[" + ",".join(t["function"]["name"] for t in tools) + "]"
        if kwargs.get("enable_thinking") is False:
            out += "{no-thinking}"
        for message in messages:
            out += f"<{message['role']}>{message.get('content') or ''}"
            for call in message.get("tool_calls") or []:
                function = call["function"]
                args = function["arguments"]
                assert isinstance(args, dict), "the template is given argument objects"
                out += f"call:{function['name']}{json.dumps(args, sort_keys=True)}"
            out += "<end>"
        if add_generation_prompt:
            out += self.generation_prompt
        return out

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False
        ids: list[int] = []
        rest = text
        while rest:
            if rest.startswith("<bos>"):
                ids.append(BOS)
                rest = rest[len("<bos>") :]
            else:
                ids.append(ord(rest[0]))
                rest = rest[1:]
        return ids


TOOLS = [{"type": "function", "function": {"name": "stop_alarm", "parameters": {}}}]


def example_object(**overrides: object) -> dict:
    obj: dict = {
        "id": "p001/0",
        "voice": True,
        "request": {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "stop it"},
            ],
            "tools": TOOLS,
            "temperature": 0.7,
            "max_tokens": 512,
            "top_p": 0.95,
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_budget_tokens": 0,
            },
        },
        "target": {"content": "", "tool_calls": [{"name": "stop_alarm", "arguments": {}}]},
        "prompt_tokens": 0,
    }
    obj.update(overrides)
    return obj


def write_jsonl(path: Path, objects: list[object]) -> Path:
    path.write_text("".join(json.dumps(o) + "\n" for o in objects), encoding="utf-8")
    return path


def one_example(**overrides: object) -> tl.Example:
    return tl.example_from_object(example_object(**overrides), line=1)


# --- argument parsing -----------------------------------------------------------------------


def test_parser_reads_each_command_as_interfaces_gives_it() -> None:
    parser = tl.build_parser()
    check = parser.parse_args(["check", "--base", "/b", "--data", "/d.jsonl"])
    assert (check.command, check.base, check.data) == ("check", Path("/b"), Path("/d.jsonl"))
    smoke = parser.parse_args(["smoke", "--base", "/b", "--tokens", "6144"])
    assert (smoke.command, smoke.base, smoke.tokens) == ("smoke", Path("/b"), 6144)
    train = parser.parse_args(
        [
            "train",
            *("--base", "/b", "--data", "/d.jsonl", "--out", "/o"),
            *("--max-hours", "4", "--max-seq", "6144"),
        ]
    )
    assert (train.command, train.out, train.max_hours, train.max_seq) == (
        "train",
        Path("/o"),
        4.0,
        6144,
    )
    # Two epochs unless asked otherwise, as `Hyperparameters.epochs` is.
    assert train.epochs == 2 == tl.HYPERPARAMETERS.epochs
    one = parser.parse_args(
        [
            "train",
            *("--base", "/b", "--data", "/d.jsonl", "--out", "/o"),
            *("--max-hours", "6.5", "--max-seq", "6144", "--epochs", "1"),
        ]
    )
    assert (one.max_hours, one.epochs) == (6.5, 1)
    convert = parser.parse_args(["convert", "--adapter", "/a", "--base", "/b", "--out", "/x.gguf"])
    assert (convert.command, convert.adapter, convert.base, convert.out) == (
        "convert",
        Path("/a"),
        Path("/b"),
        Path("/x.gguf"),
    )


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["check", "--base", "/b"],
        ["smoke", "--base", "/b"],
        ["smoke", "--base", "/b", "--tokens", "1"],
        ["train", "--base", "/b", "--data", "/d", "--out", "/o", "--max-hours", "4"],
        ["train", "--base", "/b", "--data", "/d", "--out", "/o", "--max-seq", "6144"],
        [
            *("train", "--base", "/b", "--data", "/d", "--out", "/o"),
            *("--max-hours", "0", "--max-seq", "6144"),
        ],
        [
            *("train", "--base", "/b", "--data", "/d", "--out", "/o"),
            *("--max-hours", "4", "--max-seq", "0"),
        ],
        [
            *("train", "--base", "/b", "--data", "/d", "--out", "/o"),
            *("--max-hours", "4", "--max-seq", "6144", "--epochs", "0"),
        ],
        [
            *("train", "--base", "/b", "--data", "/d", "--out", "/o"),
            *("--max-hours", "4", "--max-seq", "6144", "--epochs", "1.5"),
        ],
        ["convert", "--adapter", "/a", "--base", "/b"],
    ],
)
def test_parser_refuses_a_missing_or_non_positive_argument(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        tl.build_parser().parse_args(argv)
    assert raised.value.code == 2


# --- the example loader ---------------------------------------------------------------------


def test_loader_reads_the_example_format(tmp_path: Path) -> None:
    second = example_object(
        id="p002/1",
        voice=False,
        target={
            "content": "",
            "tool_calls": [{"name": "set_light", "arguments": {"name": "lamp", "on": True}}],
        },
        prompt_tokens=77,
    )
    path = write_jsonl(tmp_path / "e.jsonl", [example_object(), second])
    examples = tl.load_examples(path)
    assert [e.id for e in examples] == ["p001/0", "p002/1"]
    assert [e.voice for e in examples] == [True, False]
    assert examples[1].prompt_tokens == 77
    assert examples[1].target_tool_calls == (
        tl.ToolCall(name="set_light", arguments={"name": "lamp", "on": True}),
    )
    assert examples[0].tools == TOOLS
    assert examples[0].template_kwargs == {"enable_thinking": False}


def test_loader_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    path.write_text("\n" + json.dumps(example_object()) + "\n\n", encoding="utf-8")
    assert len(tl.load_examples(path)) == 1


def test_loader_accepts_a_request_without_tools_or_template_kwargs(tmp_path: Path) -> None:
    obj = example_object()
    del obj["request"]["tools"]
    del obj["request"]["extra_body"]
    obj["target"] = {"content": "Sure.", "tool_calls": []}
    [example] = tl.load_examples(write_jsonl(tmp_path / "e.jsonl", [obj]))
    assert example.tools is None
    assert example.template_kwargs == {}
    assert example.target_content == "Sure."


def _broken(key_path: tuple[str, ...], value: object) -> dict:
    obj = example_object()
    holder = obj
    for key in key_path[:-1]:
        holder = holder[key]
    if value is KeyError:
        del holder[key_path[-1]]
    else:
        holder[key_path[-1]] = value
    return obj


@pytest.mark.parametrize(
    ("key_path", "value"),
    [
        (("id",), KeyError),
        (("id",), 7),
        (("voice",), "yes"),
        (("request",), KeyError),
        (("request", "messages"), KeyError),
        (("request", "messages"), "hi"),
        (("request", "tools"), {"a": 1}),
        (("request", "extra_body"), []),
        (("request", "extra_body", "chat_template_kwargs"), "x"),
        (("target",), KeyError),
        (("target", "content"), None),
        (("target", "tool_calls"), KeyError),
        (("target", "tool_calls"), [{"name": "x"}]),
        (("target", "tool_calls"), [{"name": "x", "arguments": "{}"}]),
        (("prompt_tokens",), KeyError),
        (("prompt_tokens",), "12"),
        (("prompt_tokens",), True),
        (("prompt_tokens",), -1),
    ],
)
def test_loader_refuses_a_malformed_line_naming_its_line(
    tmp_path: Path, key_path: tuple[str, ...], value: object
) -> None:
    path = write_jsonl(tmp_path / "e.jsonl", [example_object(id="ok/0"), _broken(key_path, value)])
    with pytest.raises(tl.ExampleError, match=r"line 2"):
        tl.load_examples(path)


def test_loader_refuses_invalid_json_a_duplicate_id_and_an_empty_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(tl.ExampleError, match=r"line 1"):
        tl.load_examples(bad)
    dup = write_jsonl(tmp_path / "dup.jsonl", [example_object(), example_object()])
    with pytest.raises(tl.ExampleError, match=r"line 2.*p001/0"):
        tl.load_examples(dup)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(tl.ExampleError, match="no examples"):
        tl.load_examples(empty)


# --- rendering, the loss mask and the target positions --------------------------------------


def test_prompt_render_passes_the_requests_tools_and_template_kwargs() -> None:
    tokenizer = FakeTokenizer()
    ids = tl.prompt_ids(tokenizer, one_example())
    [call] = tokenizer.calls
    assert call["tools"] == TOOLS
    assert call["generation"] is True
    assert call["enable_thinking"] is False
    text = "<bos>[stop_alarm]{no-thinking}<system>sys<end><user>stop it<end><assistant>"
    assert ids == tokenizer.encode(text, add_special_tokens=False)
    assert ids[0] == BOS and ids.count(BOS) == 1


def test_prompt_render_adds_one_bos_when_the_template_writes_none() -> None:
    with_bos = tl.prompt_ids(FakeTokenizer(write_bos=True), one_example())
    without = tl.prompt_ids(FakeTokenizer(write_bos=False), one_example())
    assert with_bos == without
    assert without[0] == BOS and without.count(BOS) == 1


def test_history_tool_call_arguments_reach_the_template_as_objects() -> None:
    obj = example_object()
    obj["request"]["messages"] += [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "list_alarms", "arguments": '{"state": "ringing"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "[]"},
    ]
    tokenizer = FakeTokenizer()
    tl.prompt_ids(tokenizer, tl.example_from_object(obj, line=1))
    sent = tokenizer.calls[0]["messages"][2]["tool_calls"][0]["function"]["arguments"]
    assert sent == {"state": "ringing"}
    # The loaded request is left as the server received it.
    assert obj["request"]["messages"][2]["tool_calls"][0]["function"]["arguments"] == (
        '{"state": "ringing"}'
    )


def test_render_marks_only_the_targets_tokens() -> None:
    tokenizer = FakeTokenizer()
    example = one_example()
    rendered = tl.render_example(tokenizer, example)
    prompt = tl.prompt_ids(FakeTokenizer(), example)
    target = tokenizer.encode("<assistant>call:stop_alarm{}<end>", add_special_tokens=False)
    target = target[len("<assistant>") :]
    assert rendered.input_ids[: len(prompt)] == tuple(prompt)
    assert rendered.input_ids[len(prompt) :] == tuple(target)
    assert rendered.prompt_len == len(prompt)
    assert rendered.loss_mask == (0,) * len(prompt) + (1,) * len(target)
    assert rendered.length == len(prompt) + len(target)
    # The appended message is the target, as an assistant turn with argument objects.
    final = tokenizer.calls[-1]
    assert final["generation"] is False
    assert final["messages"][-1] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": "stop_alarm", "arguments": {}}}],
    }


def test_render_of_a_reply_without_calls_has_no_tool_calls_key() -> None:
    tokenizer = FakeTokenizer()
    rendered = tl.render_example(
        tokenizer, one_example(target={"content": "Hi.", "tool_calls": []})
    )
    assert tokenizer.calls[-1]["messages"][-1] == {"role": "assistant", "content": "Hi."}
    target = rendered.input_ids[rendered.prompt_len :]
    assert target == tuple(ord(c) for c in "Hi.<end>")


def test_render_refuses_a_target_not_rendered_after_its_prompt() -> None:
    # A generation prompt the full render does not repeat (a thinking channel opened only for
    # generation, say) would train on a prompt the server never sent.
    tokenizer = FakeTokenizer(generation_prompt="<assistant><think>")
    with pytest.raises(tl.RenderError, match="p001/0"):
        tl.render_example(tokenizer, one_example())


def test_render_refuses_a_target_with_no_tokens() -> None:
    # A template that drops the final assistant message renders the prompt twice.
    class Same(FakeTokenizer):
        def apply_chat_template(self, messages: list[dict], **kwargs: object) -> str:
            if not kwargs.get("add_generation_prompt"):
                messages = messages[:-1]
                kwargs["add_generation_prompt"] = True
            return super().apply_chat_template(messages, **kwargs)

    with pytest.raises(tl.RenderError, match="no target tokens"):
        tl.render_example(Same(), one_example())


def test_target_positions_are_the_positions_that_predict_each_target_token() -> None:
    ids = (2, 10, 11, 12, 20, 21, 22)
    mask = (0, 0, 0, 0, 1, 1, 1)
    positions, labels = tl.target_positions(ids, mask)
    assert positions == [3, 4, 5]
    assert labels == [20, 21, 22]


def test_target_positions_refuse_a_mask_on_the_first_token_or_of_the_wrong_length() -> None:
    with pytest.raises(ValueError, match="first"):
        tl.target_positions((1, 2), (1, 1))
    with pytest.raises(ValueError, match="length"):
        tl.target_positions((1, 2, 3), (0, 1))


def test_target_positions_over_a_rendered_example_select_exactly_the_target() -> None:
    rendered = tl.render_example(FakeTokenizer(), one_example())
    positions, labels = tl.target_positions(rendered.input_ids, rendered.loss_mask)
    assert positions == list(range(rendered.prompt_len - 1, rendered.length - 1))
    assert labels == list(rendered.input_ids[rendered.prompt_len :])


# --- the --max-seq refusal ------------------------------------------------------------------


def test_max_seq_refuses_only_examples_longer_than_it() -> None:
    rendered = [tl.Rendered(id=f"e{n}", input_ids=(1,) * n, prompt_len=1) for n in (5, 10, 7, 8)]
    kept, refused = tl.select_by_length(rendered, max_seq=7)
    assert [r.id for r in kept] == ["e5", "e7"]
    assert [r.id for r in refused] == ["e10", "e8"]


def test_train_prints_the_refused_count_and_stops_when_nothing_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tl, "load_tokenizer", lambda base: FakeTokenizer())
    data = write_jsonl(tmp_path / "e.jsonl", [example_object()])
    code = tl.main(
        [
            *("train", "--base", str(tmp_path), "--data", str(data), "--out", str(tmp_path / "o")),
            *("--max-hours", "1", "--max-seq", "8"),
        ]
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "train: 0 kept, 1 refused longer than --max-seq 8" in out
    assert not (tmp_path / "o").exists()


def test_train_stops_on_a_render_error_before_loading_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        tl, "load_tokenizer", lambda base: FakeTokenizer(generation_prompt="<assistant><t>")
    )
    data = write_jsonl(tmp_path / "e.jsonl", [example_object()])
    code = tl.main(
        [
            *("train", "--base", str(tmp_path), "--data", str(data), "--out", str(tmp_path / "o")),
            *("--max-hours", "1", "--max-seq", "6144"),
        ]
    )
    assert code == 1
    assert "train: FAIL" in capsys.readouterr().out


# --- check ----------------------------------------------------------------------------------


def test_check_counts_rendered_and_mismatched_prompts() -> None:
    tokenizer = FakeTokenizer()
    right = len(tl.prompt_ids(tokenizer, one_example()))
    examples = [
        one_example(id="a/0", prompt_tokens=right),
        one_example(id="b/0", prompt_tokens=right + 1),
        one_example(id="c/0", prompt_tokens=right),
        one_example(id="d/0", prompt_tokens=right - 3),
    ]
    result = tl.check_examples(tokenizer, examples)
    assert result.rendered == 4
    assert result.mismatched == (("b/0", right, right + 1), ("d/0", right, right - 3))


def test_check_command_prints_the_summary_and_exits_on_a_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tl, "load_tokenizer", lambda base: FakeTokenizer())
    right = len(tl.prompt_ids(FakeTokenizer(), one_example()))
    good = write_jsonl(
        tmp_path / "good.jsonl",
        [
            example_object(id="a/0", prompt_tokens=right),
            example_object(id="b/0", prompt_tokens=right),
        ],
    )
    assert tl.main(["check", "--base", str(tmp_path), "--data", str(good)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "check: 2 rendered, 0 mismatched"
    bad = write_jsonl(
        tmp_path / "bad.jsonl",
        [example_object(id="a/0", prompt_tokens=right), example_object(id="b/0", prompt_tokens=5)],
    )
    assert tl.main(["check", "--base", str(tmp_path), "--data", str(bad)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "check: 2 rendered, 1 mismatched"
    assert f"check: b/0 rendered {right}, server 5" in out


def test_check_command_exits_1_on_a_malformed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tl, "load_tokenizer", lambda base: FakeTokenizer())
    bad = tmp_path / "bad.jsonl"
    bad.write_text("[]\n", encoding="utf-8")
    assert tl.main(["check", "--base", str(tmp_path), "--data", str(bad)]) == 1
    assert "check: FAIL" in capsys.readouterr().out


# --- the load mode and the LoRA targets -----------------------------------------------------

GIB = 1024**3


def test_load_mode_is_bf16_only_when_weights_and_reserve_fit_free_memory() -> None:
    reserve = tl.TRAIN_RESERVE_BYTES
    assert tl.choose_load_mode(weight_bytes=8 * GIB, free_bytes=8 * GIB + reserve) == "bf16"
    assert tl.choose_load_mode(weight_bytes=8 * GIB, free_bytes=8 * GIB + reserve - 1) == "4-bit"
    # E4B's bf16 safetensors on the 12 GB card: 4-bit.
    assert tl.choose_load_mode(weight_bytes=15 * GIB, free_bytes=11 * GIB) == "4-bit"


def test_weight_bytes_sums_the_safetensors_files(tmp_path: Path) -> None:
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"a" * 10)
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"b" * 5)
    (tmp_path / "tokenizer.json").write_bytes(b"c" * 100)
    assert tl.weight_bytes(tmp_path) == 15


def test_weight_bytes_refuses_a_directory_without_safetensors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="safetensors"):
        tl.weight_bytes(tmp_path)


def test_architecture_comes_from_the_config(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["Gemma4ForConditionalGeneration"]}), encoding="utf-8"
    )
    assert tl.architecture(tmp_path) == "Gemma4ForConditionalGeneration"
    (tmp_path / "config.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="architectures"):
        tl.architecture(tmp_path)


def test_lora_targets_the_language_models_projections_only() -> None:
    names = [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.k_proj",
        "model.language_model.layers.0.self_attn.v_proj",
        "model.language_model.layers.0.self_attn.o_proj",
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.up_proj",
        "model.language_model.layers.0.mlp.down_proj",
        "model.language_model.layers.0.per_layer_input_gate",
        "model.vision_tower.encoder.layers.0.self_attn.q_proj",
        "model.audio_tower.conformer.0.attention.attn.q_proj",
        "model.embed_vision.embedding_projection",
        "model.multi_modal_projector.down_proj",
        "lm_head",
    ]
    assert tl.lora_target_modules(names) == names[:7]


def test_lora_targets_refuse_a_model_with_none() -> None:
    with pytest.raises(ValueError, match="no LoRA target"):
        tl.lora_target_modules(["lm_head", "model.vision_tower.q_proj"])


# --- convert --------------------------------------------------------------------------------


def test_converter_command_line_is_llama_cpps_lora_converter() -> None:
    command = tl.convert_command(
        Path("/finetune/adapter"), Path("/finetune/base"), Path("/f/a.gguf")
    )
    assert command == [
        sys.executable,
        "/opt/llama.cpp/convert_lora_to_gguf.py",
        "--base",
        "/finetune/base",
        "--outfile",
        "/f/a.gguf",
        "--outtype",
        "f16",
        "/finetune/adapter",
    ]


def test_convert_runs_the_converter_and_returns_its_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    seen: list[list[str]] = []

    def fake_run(command: list[str], check: bool) -> subprocess.CompletedProcess[bytes]:
        assert check is False
        seen.append(command)
        return subprocess.CompletedProcess(command, 3)

    monkeypatch.setattr(tl.subprocess, "run", fake_run)
    argv = ["convert", "--adapter", str(adapter), "--base", "/b", "--out", str(tmp_path / "x.gguf")]
    assert tl.main(argv) == 3
    assert seen == [tl.convert_command(adapter, Path("/b"), tmp_path / "x.gguf")]


def test_convert_refuses_a_directory_without_an_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tl.subprocess, "run", lambda *a, **k: pytest.fail("converter ran"))
    argv = ["convert", "--adapter", str(tmp_path), "--base", "/b", "--out", str(tmp_path / "x")]
    assert tl.main(argv) == 1
    assert "convert: FAIL" in capsys.readouterr().out


# --- host memory: the placement rule --------------------------------------------------------

TABLE = "model.language_model.embed_tokens_per_layer"

E4B_TENSORS = [
    "model.language_model.embed_tokens.weight",
    "model.language_model.embed_tokens.embed_scale",
    f"{TABLE}.weight",
    f"{TABLE}.embed_scale",
    "model.language_model.layers.0.self_attn.q_proj.weight",
    "model.language_model.layers.1.mlp.down_proj.weight",
    "model.language_model.norm.weight",
    "model.language_model.rotary_emb.inv_freq",
    "model.language_model.per_layer_projection_scale",
    "model.vision_tower.encoder.layers.0.self_attn.q_proj.weight",
    "model.audio_tower.conformer.0.attention.attn.q_proj.weight",
    "lm_head.weight",
]


def test_placement_puts_the_table_on_the_cpu_and_every_other_module_on_gpu_0() -> None:
    device_map = tl.host_memory_device_map(E4B_TENSORS)
    assert device_map == {
        "model.language_model.embed_tokens": 0,
        TABLE: "cpu",
        "model.language_model.layers": 0,
        "model.language_model.norm": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.per_layer_projection_scale": 0,
        "model.vision_tower": 0,
        "model.audio_tower": 0,
        "lm_head": 0,
    }
    # No root key: every tensor is placed by exactly one entry, the table's by the cpu one.
    assert "" not in device_map
    for name in E4B_TENSORS:
        owners = [k for k in device_map if name == k or name.startswith(k + ".")]
        assert len(owners) == 1, name
    assert tl.host_modules(device_map) == (TABLE,)


def test_placement_of_a_base_without_the_table_is_todays() -> None:
    names = [n for n in E4B_TENSORS if not n.startswith(TABLE + ".")]
    # A module whose name only starts with the table's is not the table.
    names.append(f"{TABLE}_gate.weight")
    device_map = tl.host_memory_device_map(names)
    assert device_map == {"": 0}
    assert tl.host_modules(device_map) == ()


# --- host memory: keep_in_host_memory ---------------------------------------------------------


def test_keep_in_host_memory_keeps_the_weight_on_the_cpu_and_moves_the_output() -> None:
    torch = pytest.importorskip("torch")
    module = torch.nn.Embedding(16, 4)
    tl.keep_in_host_memory(module, "meta")
    assert module.weight.device.type == "cpu"
    assert module.weight.dtype == torch.bfloat16
    ids = torch.tensor([[1, 5, 15]])
    out = module(ids)
    assert out.device.type == "meta"
    assert tuple(out.shape) == (1, 3, 4)
    assert module.weight.device.type == "cpu"


class Spy:
    """A tensor stand-in that records each `.to()` call."""

    def __init__(self) -> None:
        self.moves: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def to(self, *args: object, **kwargs: object) -> Spy:
        self.moves.append((args, kwargs))
        return self


def test_the_pre_hook_moves_the_token_ids_to_the_cpu() -> None:
    ids = Spy()
    args, kwargs = tl._ids_to_host(None, (ids,), {})
    assert args == (ids,)
    assert kwargs == {}
    assert ids.moves == [(("cpu",), {})]


class FakeHook:
    """What `keep_in_host_memory` reads of accelerate's offload hook."""

    def __init__(self, weights_map: dict) -> None:
        self.weights_map = weights_map
        self.detached: list[object] = []

    def detach_hook(self, module: object) -> object:
        self.detached.append(module)
        return module


def _offloaded(torch: object, weights_map: dict) -> tuple[object, FakeHook]:
    """An embedding as accelerate's offload hook leaves it: weight on meta, forward wrapped."""
    module = torch.nn.Embedding(16, 4, device="meta")
    hook = FakeHook(weights_map)
    module._hf_hook = hook
    module._old_forward = module.forward

    def wrapped(*args: object, **kwargs: object) -> object:
        raise AssertionError("accelerate's forward wrapper ran")

    module.forward = wrapped
    return module, hook


def test_hook_removal_restores_the_forward_and_a_meta_weight_from_the_map() -> None:
    torch = pytest.importorskip("torch")
    data = torch.randn(16, 4)
    module, hook = _offloaded(torch, {"weight": data})
    tl.keep_in_host_memory(module, "meta")
    assert hook.detached == [module]
    assert "_hf_hook" not in vars(module)
    assert "_old_forward" not in vars(module)
    assert module.weight.device.type == "cpu"
    assert module.weight.dtype == torch.bfloat16
    assert torch.equal(module.weight, data.to(torch.bfloat16))
    out = module(torch.tensor([3, 4]))
    assert out.device.type == "meta"


def test_hook_removal_raises_when_no_data_is_left() -> None:
    torch = pytest.importorskip("torch")
    module, _ = _offloaded(torch, {})
    with pytest.raises(tl.HostMemoryError, match="no data"):
        tl.keep_in_host_memory(module, "meta")
    bare = torch.nn.Embedding(16, 4, device="meta")
    with pytest.raises(tl.HostMemoryError, match="no data"):
        tl.keep_in_host_memory(bare, "meta")


def test_hook_removal_raises_on_data_not_of_the_modules_shape() -> None:
    torch = pytest.importorskip("torch")
    module, _ = _offloaded(torch, {"weight": torch.randn(16, 3)})
    with pytest.raises(tl.HostMemoryError, match="shape"):
        tl.keep_in_host_memory(module, "meta")


# --- the spill verdict and the out-of-memory record -------------------------------------------


def test_spill_verdict_is_over_at_one_byte_above_the_free_memory_at_load() -> None:
    free = 10 * GIB
    assert tl.spills(peak_reserved_bytes=free - 1, free_bytes=free) is False
    assert tl.spills(peak_reserved_bytes=free, free_bytes=free) is False
    assert tl.spills(peak_reserved_bytes=free + 1, free_bytes=free) is True


def load_info(**overrides: object) -> tl.LoadInfo:
    fields: dict = {
        "mode": "4-bit",
        "architecture": "Gemma4ForConditionalGeneration",
        "weight_bytes": 15 * GIB,
        "free_bytes": 10 * GIB,
        "total_bytes": 12 * GIB,
        "host_modules": (tl.HostModule(name=TABLE, device="cpu", dtype="bfloat16"),),
        "peak_allocated_at_load": 4 * GIB,
        "peak_reserved_at_load": 5 * GIB,
        "peak_host_bytes_at_load": 11 * GIB,
    }
    fields.update(overrides)
    return tl.LoadInfo(**fields)


def test_the_out_of_memory_record_carries_the_steps_done_and_the_peaks() -> None:
    counters = tl.RunCounters(
        steps=12,
        planned=90,
        planned_before_measure=95,
        warmup=4,
        first_step_seconds=180.0,
        first_step_tokens=34_800,
        examples_seen=96,
        stopped_by="out-of-memory",
        gpu_hours=0.5,
        peak_allocated_bytes=9 * GIB,
        peak_reserved_bytes=10 * GIB,
    )
    record = tl.train_record(
        info=load_info(),
        counters=counters,
        examples_read=400,
        examples_trained=380,
        refused=20,
        max_seq=6144,
        max_hours=4.0,
        data_file="examples.jsonl",
        data_sha256="ab" * 32,
    )
    assert record["stopped_by"] == "out-of-memory"
    assert (record["optimizer_steps"], record["planned_steps"]) == (12, 90)
    assert record["peak_gpu_bytes_allocated"] == 9 * GIB
    assert record["peak_gpu_bytes_reserved"] == 10 * GIB
    assert record["free_bytes_at_load"] == 10 * GIB
    assert record["host_memory_modules"] == [{"name": TABLE, "device": "cpu", "dtype": "bfloat16"}]
    assert record["gpu_hours"] == 0.5
    assert record["examples_refused_longer_than_max_seq"] == 20
    assert record["hyperparameters"] == dataclasses.asdict(tl.HYPERPARAMETERS)
    json.dumps(record)


def test_train_saves_the_adapter_and_records_an_out_of_memory_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora = torch.nn.Parameter(torch.ones(2))
            self.saved: list[str] = []

        def save_pretrained(self, path: str) -> None:
            self.saved.append(path)

    model = Model()
    micro = 0

    def fake_loss(model: object, input_ids: object, loss_mask: object) -> object:
        nonlocal micro
        micro += 1
        if micro > tl.HYPERPARAMETERS.gradient_accumulation:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return model.lora.sum()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    # With CUDA reported, AdamW asks whether a graph capture is underway; there is no driver.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 7)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: 8)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(tl, "_load_base", lambda base, hp: (model, load_info()))
    monkeypatch.setattr(tl, "_example_loss", fake_loss)
    data = write_jsonl(tmp_path / "e.jsonl", [example_object()])
    kept = [tl.Rendered(id=f"e{n}", input_ids=(1, 2), prompt_len=1) for n in range(20)]
    out = tmp_path / "adapter"
    code = tl._train(
        base=tmp_path,
        data=data,
        out=out,
        max_hours=1.0,
        max_seq=6144,
        examples=[one_example()],
        kept=kept,
        refused=0,
    )
    assert code == 1
    assert model.saved == [str(out)]
    record = json.loads((out / "train.json").read_text(encoding="utf-8"))
    assert record["stopped_by"] == "out-of-memory"
    assert record["optimizer_steps"] == 1
    assert record["peak_gpu_bytes_reserved"] == 8
    assert "train: FAIL out of GPU memory" in capsys.readouterr().out


# --- the schedule: the plan, its re-plan from the first step's pace, and the stop -------------

DECISION_8_EXAMPLES = 850
DECISION_8_TOKENS = 4_350
"""H7 step 3's projection: about 850 examples of about 4,350 tokens, about 25 s each."""


def items(lengths: list[int]) -> list[tl.Rendered]:
    return [
        tl.Rendered(id=f"e{n}", input_ids=(1,) * size, prompt_len=1)
        for n, size in enumerate(lengths)
    ]


def test_train_passes_epochs_to_the_trainer_in_its_hyperparameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tl, "load_tokenizer", lambda base: FakeTokenizer())
    seen: dict = {}

    def fake_train(**kwargs: object) -> int:
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(tl, "_train", fake_train)
    data = write_jsonl(tmp_path / "e.jsonl", [example_object()])
    argv = [
        *("train", "--base", str(tmp_path), "--data", str(data), "--out", str(tmp_path / "o")),
        *("--max-hours", "6.5", "--max-seq", "6144"),
    ]
    assert tl.main([*argv, "--epochs", "1"]) == 0
    assert seen["hp"] == dataclasses.replace(tl.HYPERPARAMETERS, epochs=1)
    assert seen["max_hours"] == 6.5
    assert tl.main(argv) == 0
    assert seen["hp"] == tl.HYPERPARAMETERS


def test_the_seeded_order_is_one_shuffle_an_epoch_from_one_generator() -> None:
    kept = items([10 + n for n in range(12)])
    order = tl.seeded_order(kept, epochs=3, seed=7)
    assert len(order) == 36
    for epoch in range(3):
        assert sorted(order[epoch * 12 : (epoch + 1) * 12], key=lambda r: r.id) == sorted(
            kept, key=lambda r: r.id
        )
    assert order == tl.seeded_order(kept, epochs=3, seed=7)
    # The order the loop trains is the order the re-plan sums: today's per-epoch shuffles.
    rng = random.Random(7)
    expected: list[tl.Rendered] = []
    for _ in range(3):
        epoch = list(kept)
        rng.shuffle(epoch)
        expected += epoch
    assert order == expected


def test_step_tokens_sum_each_steps_examples_and_the_last_takes_the_rest() -> None:
    assert tl.step_tokens([1, 2, 3, 4, 5, 6, 7], 3) == [6, 15, 7]
    assert tl.step_tokens([5, 5], 8) == [10]
    assert len(tl.step_tokens([DECISION_8_TOKENS] * DECISION_8_EXAMPLES, 8)) == 107


def test_a_plan_the_hours_do_not_cut_keeps_the_epochs_steps() -> None:
    # Option (b): one epoch of about 6 hours under --max-hours 6.5; the epoch sets the plan.
    tokens = tl.step_tokens([DECISION_8_TOKENS] * DECISION_8_EXAMPLES, 8)
    first = 25.0 * 8  # 200 s for the first step's eight examples
    load = 300.0
    left = 6.5 * 3600 - load - first
    assert tl.fit_plan(tokens, first_step_seconds=first, seconds_left=left) == len(tokens) == 107


def test_a_plan_the_hours_cut_is_the_steps_that_fit_before_them_less_the_margin() -> None:
    # Option (a): one epoch under --max-hours 4; the hours set the plan.
    tokens = tl.step_tokens([DECISION_8_TOKENS] * DECISION_8_EXAMPLES, 8)
    first = 200.0
    left = 4 * 3600 - 450.0 - first  # 13,750 s; 95% is 13,062.5 s, or 65 more 200 s steps
    assert tl.fit_plan(tokens, first_step_seconds=first, seconds_left=left) == 66
    # Without the margin, 68 more steps would fit.
    assert tl.fit_plan(tokens, first_step_seconds=first, seconds_left=left, margin=0.0) == 69


def test_the_margin_drops_the_steps_that_fit_only_in_the_last_5_percent() -> None:
    tokens = [1_000] * 20
    # 10 s a step: 9 more steps take 90 s, all inside 100 s and 95 s.
    assert tl.fit_plan(tokens[:10], first_step_seconds=10.0, seconds_left=100.0) == 10
    # 90 s left: 9 more steps fit before the hours, 8 before 95% of them.
    assert tl.fit_plan(tokens, first_step_seconds=10.0, seconds_left=90.0) == 9
    # No time left: the plan is the step already taken.
    assert tl.fit_plan(tokens, first_step_seconds=10.0, seconds_left=-5.0) == 1


def test_the_plan_prices_each_step_by_its_tokens_in_the_seeded_order() -> None:
    # 10 s for 1,000 tokens: a step of 8,000 tokens costs 80 s, more than the 47.5 s budget,
    # and the shorter step after it does not move ahead of it.
    tokens = [1_000, 8_000, 1_000]
    assert tl.fit_plan(tokens, first_step_seconds=10.0, seconds_left=50.0) == 1
    assert tl.fit_plan([1_000, 2_000, 1_000], first_step_seconds=10.0, seconds_left=50.0) == 3
    with pytest.raises(ValueError, match="step"):
        tl.fit_plan([], first_step_seconds=1.0, seconds_left=10.0)


def test_warmup_is_5_percent_of_the_cut_plan_and_the_decay_ends_at_it() -> None:
    planned = 66
    warmup = tl.warmup_steps(planned, tl.HYPERPARAMETERS.warmup_fraction)
    assert warmup == 3
    assert tl.warmup_steps(10, 0.05) == 1
    factors = [tl._lr_factor(step, warmup, planned) for step in range(planned + 1)]
    assert factors[:warmup] == [1 / 3, 2 / 3, 1.0]
    assert factors[warmup] == 1.0
    assert all(a > b for a, b in zip(factors[warmup:], factors[warmup + 1 :], strict=False))
    # The plan's last step trains at a small rate and leaves it at zero: annealed.
    assert 0 < factors[planned - 1] < 0.02
    assert factors[planned] == 0.0


def test_a_step_stops_the_run_on_its_plan_or_the_hours() -> None:
    def stop(steps: int, now: float, *, cut: bool = False) -> str | None:
        return tl.stop_after_step(steps=steps, planned=6, cut=cut, now=now, deadline=100.0)

    assert stop(5, 50.0) is None
    assert stop(6, 50.0) == "epochs"
    assert stop(6, 50.0, cut=True) == "plan"
    assert stop(3, 100.0) == "max-hours"
    # A run that ends its plan as the hours run out has finished its plan.
    assert stop(6, 120.0, cut=True) == "plan"


def test_max_hours_still_stops_a_run_whose_pace_slows() -> None:
    tokens = [1_000] * 20
    deadline = 200.0
    now = 10.0  # the first step, 10 s
    planned = tl.fit_plan(tokens, first_step_seconds=now, seconds_left=deadline - now)
    assert planned == 19
    steps = 1
    stopped = None
    while stopped is None:
        steps += 1
        now += 20.0  # twice the first step's pace
        stopped = tl.stop_after_step(
            steps=steps, planned=planned, cut=planned < len(tokens), now=now, deadline=deadline
        )
    assert (stopped, steps) == ("max-hours", 11)


def run_counters(**overrides: object) -> tl.RunCounters:
    fields: dict = {
        "steps": 66,
        "planned": 66,
        "planned_before_measure": 107,
        "warmup": 3,
        "first_step_seconds": 201.25,
        "first_step_tokens": 34_800,
        "examples_seen": 528,
        "stopped_by": "plan",
        "gpu_hours": 3.9,
        "peak_allocated_bytes": 9 * GIB,
        "peak_reserved_bytes": 10 * GIB,
    }
    fields.update(overrides)
    return tl.RunCounters(**fields)


def record_of(counters: tl.RunCounters, hp: tl.Hyperparameters = tl.HYPERPARAMETERS) -> dict:
    return tl.train_record(
        info=load_info(),
        counters=counters,
        examples_read=850,
        examples_trained=850,
        refused=0,
        max_seq=6144,
        max_hours=4.0,
        data_file="examples.jsonl",
        data_sha256="ab" * 32,
        hp=hp,
    )


def test_the_record_carries_the_pace_both_plans_and_the_examples_seen() -> None:
    hp = dataclasses.replace(tl.HYPERPARAMETERS, epochs=1)
    record = record_of(run_counters(), hp)
    assert record["hyperparameters"]["epochs"] == 1
    assert record["first_step_seconds"] == 201.25
    assert record["first_step_tokens"] == 34_800
    assert record["planned_steps_before_measure"] == 107
    assert record["planned_steps_after_measure"] == 66
    assert record["planned_steps"] == 66
    assert record["warmup_steps"] == 3
    assert record["examples_seen"] == 528
    assert record["optimizer_steps"] == 66
    assert record["stopped_by"] == "plan"
    json.dumps(record)


def test_a_run_stopped_before_its_first_step_records_no_measure() -> None:
    counters = run_counters(
        steps=0, planned=107, first_step_seconds=None, examples_seen=0, warmup=5
    )
    record = record_of(dataclasses.replace(counters, stopped_by="out-of-memory"))
    assert record["first_step_seconds"] is None
    assert record["planned_steps_before_measure"] == 107
    assert record["planned_steps_after_measure"] is None
    assert record["planned_steps"] == 107


class Clock:
    """A monotonic clock the fake loss advances."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def run_fake_train(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    kept: list[tl.Rendered],
    max_hours: float,
    seconds_per_token: Callable[[int], float],
    hp: tl.Hyperparameters = tl.HYPERPARAMETERS,
) -> tuple[int, dict, float]:
    """Run `_train` on a one-parameter model with a fake clock.

    Each example's loss advances the clock by its tokens times `seconds_per_token(n)`, n being
    the example's place in the run from 1. Returns the exit code, `train.json`, the learning
    rate the optimizer was left at.
    """
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora = torch.nn.Parameter(torch.ones(2))

        def save_pretrained(self, path: str) -> None:
            pass

    model = Model()
    clock = Clock()
    micro = 0

    def fake_loss(model: object, input_ids: object, loss_mask: object) -> object:
        nonlocal micro
        micro += 1
        clock.now += len(input_ids) * seconds_per_token(micro)
        return model.lora.sum()

    made: list[object] = []

    class Recorded(torch.optim.AdamW):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 7)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: 8)
    monkeypatch.setattr(torch.optim, "AdamW", Recorded)
    monkeypatch.setattr(tl, "_load_base", lambda base, hp: (model, load_info()))
    monkeypatch.setattr(tl, "_example_loss", fake_loss)
    data = write_jsonl(tmp_path / "e.jsonl", [example_object()])
    out = tmp_path / "adapter"
    code = tl._train(
        base=tmp_path,
        data=data,
        out=out,
        max_hours=max_hours,
        max_seq=6144,
        examples=[one_example()],
        kept=kept,
        refused=0,
        hp=hp,
        clock=clock,
    )
    record = json.loads((out / "train.json").read_text(encoding="utf-8"))
    [optimizer] = made
    return code, record, optimizer.param_groups[0]["lr"]


def test_a_run_the_hours_cut_ends_on_its_plan_annealed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 40 examples of 100 tokens at 1 s each, eight a step: two epochs plan 10 steps of 8 s.
    # 56 s of hours leave 48 s after the first step; 95% of that holds 5 more steps.
    code, record, lr = run_fake_train(
        tmp_path,
        monkeypatch,
        kept=items([100] * 40),
        max_hours=56 / 3600,
        seconds_per_token=lambda n: 0.01,
    )
    assert code == 0
    assert record["first_step_seconds"] == pytest.approx(8.0)
    assert record["first_step_tokens"] == 800
    assert record["planned_steps_before_measure"] == 10
    assert record["planned_steps_after_measure"] == record["planned_steps"] == 6
    assert record["warmup_steps"] == 1
    assert record["optimizer_steps"] == 6
    assert record["examples_seen"] == 48
    assert record["stopped_by"] == "plan"
    assert lr == 0.0
    assert "for 800 tokens; plan 10 -> 6 steps, warm-up 1" in capsys.readouterr().out


def test_a_run_the_epochs_plan_ends_on_its_last_partial_step_annealed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hp = dataclasses.replace(tl.HYPERPARAMETERS, epochs=1)
    code, record, lr = run_fake_train(
        tmp_path,
        monkeypatch,
        kept=items([100] * 37),
        max_hours=1.0,
        seconds_per_token=lambda n: 0.01,
        hp=hp,
    )
    assert code == 0
    assert record["hyperparameters"]["epochs"] == 1
    assert record["planned_steps_before_measure"] == record["planned_steps"] == 5
    assert record["optimizer_steps"] == 5
    assert record["examples_seen"] == 37
    assert record["stopped_by"] == "epochs"
    assert lr == 0.0


def test_a_run_whose_pace_slows_stops_at_max_hours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The plan is 6 steps, as above; then each example takes four times as long.
    code, record, lr = run_fake_train(
        tmp_path,
        monkeypatch,
        kept=items([100] * 40),
        max_hours=56 / 3600,
        seconds_per_token=lambda n: 0.01 if n <= 8 else 0.04,
    )
    assert code == 0
    assert record["planned_steps"] == 6
    assert record["optimizer_steps"] == 3
    assert record["examples_seen"] == 24
    assert record["stopped_by"] == "max-hours"
    assert lr > 0


# --- the import contract ----------------------------------------------------------------------


def test_module_imports_without_the_trainer_stack() -> None:
    # The worker image has no peft, trl, datasets or accelerate; the module imports them inside
    # the functions that train, so importing it pulls in none of them, nor torch or transformers.
    code = (
        "import sys, scripts.model_bench.finetune.train_lora; "
        "heavy = {'torch', 'transformers', 'peft', 'trl', 'datasets', 'accelerate', "
        "'bitsandbytes'} & set(sys.modules); print(sorted(heavy))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_llama_cpp_commit_is_the_b11151_tags_commit() -> None:
    commit = tl.LLAMA_CPP_COMMIT
    converter = tl.CONVERTER
    assert commit == "bd4f514db14d87fded667787a7a963bfbaa98e89"
    assert converter == Path("/opt/llama.cpp/convert_lora_to_gguf.py")
