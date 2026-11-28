"""`cc prepare` lays out each conditioned pass-1 request for Claude Code, and `names` maps tools.

Captures come from T2's renderer over the synthetic cases with the fake embedder, as
`test_oracles.py` builds them, and are written as the `capture` CLI writes them
(`<captures>/<case id>.json`). `capture_dir` is shared with `test_mcp_stub.py`.
"""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest

from scripts.realistic_eval import oracles, render
from scripts.realistic_eval.cc import names, prepare
from scripts.realistic_eval.cc.parse import PLAN_FILE
from scripts.realistic_eval.schema import CC_RUN, canonical_json, seal, sha256_hex, validate
from tests.mocks.config import build_test_config
from tests.unit.realistic_eval.conftest import FIXTURES_DIR, SYNTHETIC_CASES, _load_jsonl
from tests.unit.realistic_eval.test_render import (
    LIFE_FACTS,
    RENDER_COMMIT,
    case_by_id,
    embedder,
    write_inputs,
)

TYPED = "F10-g01.r2"
HISTORY = "F11-g01.r2"
FAST_PATH = "F1-g01.r1"
DECODER_ONLY = "F1-g01.r2"
"""Rendered with a dimmer turn and a `lights.adjust` gold, so only the decoder runs."""
CASES = (TYPED, HISTORY, FAST_PATH)


# --------------------------------------------------------------------------- captures


def capture_all(tmp_root: Path) -> dict[str, dict]:
    """Capture the module's cases once: typed, with history, fast path and decoder-only."""
    cases = _load_jsonl(SYNTHETIC_CASES)
    inputs = write_inputs(tmp_root / "inputs", FIXTURES_DIR)
    jobs = [case_by_id(cases, case_id) for case_id in CASES]
    lights = case_by_id(cases, DECODER_ONLY)
    lights["turn"] = "Could you make the kitchen lights dimmer?"
    lights["gold"]["calls"] = [
        {"name": "lights.adjust", "arguments": {"target": "kitchen", "brightness_pct": 40}}
    ]
    jobs.append(lights)

    async def run() -> dict[str, dict]:
        out = {}
        for index, case in enumerate(jobs):
            out[case["case_id"]] = await render.capture_case(
                case,
                render.load_memory(inputs, case),
                embedder=embedder(),
                render_commit=RENDER_COMMIT,
                workdir=tmp_root / f"w{index}",
                base_config=build_test_config(),
            )
        return out

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(run())
    finally:
        loop.close()


def without_bypass(capture: dict) -> dict:
    """A routed capture rendered before `bypass_pass1` existed, under its own case id."""
    stale = copy.deepcopy(capture)
    stale.pop("bypass_pass1", None)
    stale["case_id"] = f"{capture['case_id']}_stale"
    return seal(stale)


def write_captures(directory: Path, captures: dict[str, dict]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for case_id, capture in captures.items():
        (directory / f"{case_id}.json").write_text(canonical_json(capture), encoding="utf-8")
    return directory


@pytest.fixture(scope="module")
def captures(tmp_path_factory) -> dict[str, dict]:
    return capture_all(tmp_path_factory.mktemp("cc-captures"))


@pytest.fixture
def home(tmp_path) -> Path:
    root = tmp_path / "home"
    root.mkdir()
    return root


def _plan(home: Path, condition: str = "C0", model: str = "sonnet") -> prepare.Plan:
    return prepare.Plan(
        root=home,
        out=home / "cc" / "plans" / f"{model}-{condition}",
        model=model,
        effort="low",
        condition=condition,
        mcp_base="http://127.0.0.1:8770",
    )


def _pass1(capture: dict, condition: str = "C0") -> dict:
    conditioned = oracles.apply_condition(capture, condition, life_facts=LIFE_FACTS)
    (entry,) = (e for e in conditioned["requests"] if e["site"] == "pass1")
    return entry["llm_request"]


def _leading_system(messages: list[dict]) -> list[str]:
    out = []
    for message in messages:
        text = message["content"]
        if message["role"] != "system" or text.startswith(prepare._DELTA_HEADS):
            break
        if text.startswith(prepare._BLOCK_HEADER):
            break
        out.append(text)
    return out


# --------------------------------------------------------------------------- layout


def test_system_text_is_the_leading_system_messages_joined_exactly(captures, home):
    records, counts = prepare.prepare_all([captures[TYPED]], _plan(home))
    (record,) = records
    request = _pass1(captures[TYPED])
    system = (home / record["system_file"]).read_text(encoding="utf-8")
    leading = _leading_system(request["messages"])
    assert leading, "MIST's request opens with system messages"
    assert system == prepare.SYSTEM_JOIN.join(leading)


def test_prompt_holds_every_later_message_labelled_in_mists_order(captures, home):
    records, _ = prepare.prepare_all([captures[HISTORY]], _plan(home))
    (record,) = records
    request = _pass1(captures[HISTORY])
    prompt = (home / record["prompt_file"]).read_text(encoding="utf-8")
    later = request["messages"][len(_leading_system(request["messages"])) :]
    positions = [prompt.index(message["content"]) for message in later]
    assert positions == sorted(positions), "blocks follow MIST's message order"
    assert prompt.rstrip("\n").endswith(f"<mist_turn>\n{later[-1]['content']}\n</mist_turn>")
    assert '<mist_context kind="vault_conventions">' in prompt
    assert '<mist_context kind="user_profile">' in prompt
    assert "<mist_history>\n<user>\n" in prompt and "<assistant>\n" in prompt


def test_departures_count_d8_rows_four_five_six_and_ten(captures, home):
    records, _ = prepare.prepare_all([captures[HISTORY], captures[TYPED]], _plan(home))
    by_case = {r["case_id"]: r for r in records}
    for case_id, record in by_case.items():
        request = _pass1(captures[case_id])
        later = request["messages"][len(_leading_system(request["messages"])) : -1]
        history = [
            m
            for m in later
            if m["role"] in ("user", "assistant")
            and not m["content"].startswith((prepare._CONVENTIONS_PREFIX, prepare._PROFILE_HEADER))
        ]
        assert record["departures"] == {
            "d8_row_4": len(history),
            "d8_row_5": len(later) - len(history),
            "d8_row_6": len(request["tools"]),
            "d8_row_10": 0,
        }
    assert by_case[HISTORY]["departures"]["d8_row_4"] == len(
        captures[HISTORY]["case"]["state"]["history"]
    )
    assert by_case[HISTORY]["tags"] == ["history_embedded"]
    assert by_case[TYPED]["departures"]["d8_row_4"] == 0 and by_case[TYPED]["tags"] == []


def test_record_files_and_paths(captures, home):
    plan = _plan(home)
    (record,), _ = prepare.prepare_all([captures[TYPED]], plan)
    assert validate(CC_RUN, record) == []
    for field in ("system_file", "prompt_file", "mcp_file", "settings_file"):
        assert not Path(record[field]).is_absolute() and ".." not in record[field]
        assert (home / record[field]).is_file()
    key = record["run_key"]
    assert key == f"A-Sonnet.low.C0.{TYPED}"
    assert record["mcp_url"] == f"http://127.0.0.1:8770/mcp/{key}"
    assert json.loads((home / record["mcp_file"]).read_text(encoding="utf-8")) == {
        "mcpServers": {"mist": {"type": "http", "url": record["mcp_url"]}}
    }
    assert json.loads((home / record["settings_file"]).read_text(encoding="utf-8")) == {
        "disableAllHooks": True,
        "switchModelsOnFlag": False,
    }
    assert (record["arm"], record["condition"], record["sample"]) == ("A-Sonnet", "C0", 0)
    assert record["request_sha256"] == sha256_hex(_pass1(captures[TYPED]))
    assert record["history_mode"] == "embedded"
    plan_lines = (plan.out / PLAN_FILE).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in plan_lines] == [record]


def test_the_name_table_maps_every_exposed_tool_back(captures, home):
    (record,), _ = prepare.prepare_all([captures[TYPED]], _plan(home))
    tools = [t["function"]["name"] for t in _pass1(captures[TYPED])["tools"]]
    assert sorted(record["name_table"].values()) == sorted(tools)
    assert record["name_table"]["mcp__mist__frontend_switch_form"] == "frontend.switch_form"


def test_prepare_never_reads_kwargs(captures, home):
    capture = copy.deepcopy(captures[TYPED])
    for entry in capture["requests"]:
        entry["kwargs"] = {"messages": [{"role": "system", "content": "not this"}]}
    first, _ = prepare.prepare_all([captures[TYPED]], _plan(home, model="sonnet"))
    second, _ = prepare.prepare_all([capture], _plan(home, model="opus"))
    for a, b in zip(first, second, strict=True):
        for field in ("system_file", "prompt_file"):
            assert (home / a[field]).read_bytes() == (home / b[field]).read_bytes()
        assert a["request_sha256"] == b["request_sha256"]


def test_c2_puts_the_capability_tools_in_the_layout(captures, home):
    (record,), _ = prepare.prepare_all([captures[TYPED]], _plan(home, "C2"))
    request = _pass1(captures[TYPED], "C2")
    assert record["departures"]["d8_row_6"] == len(request["tools"])
    capabilities = {row["name"] for row in captures[TYPED]["tool_surface"]["capabilities"]}
    assert capabilities and capabilities <= set(record["name_table"].values())
    assert record["condition"] == "C2" and record["run_key"].startswith("A-Sonnet.low.C2.")


def test_c5_builds_from_the_pass1_entry(captures, home):
    (record,), _ = prepare.prepare_all(
        [captures[HISTORY]], _plan(home, "C5"), life_facts=LIFE_FACTS
    )
    assert record["request_sha256"] == sha256_hex(_pass1(captures[HISTORY], "C5"))


# --------------------------------------------------------------------------- skips and refusals


def test_no_pass1_entry_is_skipped_by_reason_and_oracle_errors_are_refused(captures, home):
    everything = [captures[c] for c in (TYPED, FAST_PATH, DECODER_ONLY)]
    records, counts = prepare.prepare_all(everything, _plan(home))
    assert len(records) == 1
    assert dict(counts.skipped) == {"fast_path": 1, "decoder_only": 1}
    assert not counts.refused
    # C2 sends a routed capture's `bypass_pass1`; one rendered without it is refused.
    records, counts = prepare.prepare_all(
        [*everything, without_bypass(captures[DECODER_ONLY])], _plan(home, "C2")
    )
    assert dict(counts.refused) == {"oracle": 1}
    assert dict(counts.skipped) == {"fast_path": 1}
    assert sorted(r["case_id"] for r in records) == sorted([TYPED, DECODER_ONLY])


def test_a_decoder_only_routed_capture_is_prepared_under_c2_from_its_bypass_request(captures, home):
    (record,), counts = prepare.prepare_all([captures[DECODER_ONLY]], _plan(home, "C2"))
    assert not counts.refused and not counts.skipped
    assert captures[DECODER_ONLY]["bypass_pass1"] is not None
    assert record["request_sha256"] == sha256_hex(_pass1(captures[DECODER_ONLY], "C2"))
    capabilities = {r["name"] for r in captures[DECODER_ONLY]["tool_surface"]["capabilities"]}
    assert capabilities and capabilities <= set(record["name_table"].values())
    assert record["departures"]["d8_row_10"] == 0, "C2 drops the decoder"


def test_a_run_key_repeated_within_a_plan_is_refused(captures, home):
    first = copy.deepcopy(captures[TYPED])
    first["case_id"] = f"{TYPED}:dup"
    second = copy.deepcopy(captures[TYPED])
    second["case_id"] = f"{TYPED}_dup"
    records, counts = prepare.prepare_all([seal(first), seal(second)], _plan(home))
    assert [r["run_key"] for r in records] == [f"A-Sonnet.low.C0.{TYPED}_dup"]
    assert records[0]["case_id"] == f"{TYPED}:dup"
    assert dict(counts.refused) == {"duplicate_run_key": 1}


def test_run_keys_map_colons_and_match_the_cc_run_pattern():
    key = prepare.run_key("A-Opus", "medium", "C1-null", "F10-g01.r2:clean")
    assert key == "A-Opus.medium.C1-null.F10-g01.r2_clean"
    assert prepare.RUN_KEY.fullmatch(key)


# --------------------------------------------------------------------------- CLI


def _cli(captures_dir: Path, home: Path, out: Path, *extra: str) -> int:
    return prepare.main(
        [
            "--captures",
            str(captures_dir),
            "--root",
            str(home),
            "--model",
            "sonnet",
            "--effort",
            "low",
            "--condition",
            "C0",
            "--out",
            str(out),
            *extra,
        ]
    )


def test_cli_prepares_counts_and_exits_zero(captures, home, tmp_path, capsys):
    directory = write_captures(tmp_path / "captures", captures)
    assert _cli(directory, home, home / "cc" / "plans" / "dev") == 0
    printed = capsys.readouterr().out
    assert "prepared 2" in printed and "fast_path 1" in printed and "decoder_only 1" in printed
    for text in ("Lena", "MEMORY ARCHITECTURE"):
        assert text not in printed


def test_cli_refuses_an_out_outside_the_home(captures, home, tmp_path):
    directory = write_captures(tmp_path / "captures", {TYPED: captures[TYPED]})
    assert _cli(directory, home, tmp_path / "elsewhere") == 2
    assert _cli(directory, home, home) == 2
    assert not (tmp_path / "elsewhere").exists()


def test_cli_refuses_native_history_naming_h7(captures, home, tmp_path, capsys):
    directory = write_captures(tmp_path / "captures", {TYPED: captures[TYPED]})
    assert _cli(directory, home, home / "p", "--history-mode", "native") == 2
    assert "H7" in capsys.readouterr().err


def test_cli_exits_partial_when_some_are_refused(captures, home, tmp_path):
    stale = without_bypass(captures[DECODER_ONLY])
    directory = write_captures(tmp_path / "captures", {**captures, stale["case_id"]: stale})
    code = prepare.main(
        [
            "--captures",
            str(directory),
            "--root",
            str(home),
            "--model",
            "opus",
            "--effort",
            "low",
            "--condition",
            "C2",
            "--out",
            str(home / "p"),
        ]
    )
    assert code == 5


# --------------------------------------------------------------------------- names


def test_exposed_names_replace_characters_outside_the_allowed_set():
    assert names.exposed_name("frontend.switch_form") == "mcp__mist__frontend_switch_form"
    assert names.exposed_name("query_vault") == "mcp__mist__query_vault"
    table = names.name_table(["lights.power", "query_vault"])
    assert names.original_name("mcp__mist__lights_power", table) == "lights.power"
    assert names.original_name("EndConversation", table) == "EndConversation"


def test_a_name_collision_is_refused():
    with pytest.raises(names.NameTableError):
        names.name_table(["lights.power", "lights_power"])
    with pytest.raises(names.NameTableError):
        names.name_table(["query_vault", "query_vault"])


def test_property_names_are_checked_at_every_depth():
    schema = {
        "type": "object",
        "properties": {
            "ok_name": {"type": "string"},
            "bad name": {"type": "string"},
            "nested": {"type": "object", "properties": {"x" * 65: {"type": "integer"}}},
            "list": {"type": "array", "items": {"properties": {"fine.dot-ok": {}}}},
        },
        "anyOf": [{"properties": {"also bad!": {}}}],
    }
    assert sorted(names.bad_property_names(schema)) == sorted(["bad name", "x" * 65, "also bad!"])
    with pytest.raises(names.NameTableError):
        names.check_property_names("t", schema)


def test_every_exported_schema_has_acceptable_property_names(captures):
    checked = 0
    for capture in captures.values():
        surface = capture["tool_surface"]
        for tool in surface["main_pass"] or []:
            names.check_property_names(tool["function"]["name"], tool["function"]["parameters"])
            checked += 1
        for row in surface["capabilities"]:
            for key in ("args_schema", "refined_schema"):
                if row.get(key) is not None:
                    names.check_property_names(row["name"], row[key])
                    checked += 1
    assert checked > 10
