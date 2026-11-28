"""`run` replays a capture directory on one arm, resumably, and prints counts only."""

from __future__ import annotations

import json
from collections.abc import Mapping

import pytest

from scripts.realistic_eval import run
from scripts.realistic_eval.schema import REC_RUN, canonical_json, read_jsonl, validate
from tests.unit.realistic_eval.test_llama_arm import (
    FAST_PATH,
    LIGHTS_DECODER,
    TYPED,
    VOICE,
    FakeLlamaServer,
    capture_all,
    gold_responder,
)
from tests.unit.realistic_eval.test_render import LIFE_FACTS

CHOSEN = (TYPED, VOICE, LIGHTS_DECODER, FAST_PATH)


@pytest.fixture(scope="module", name="captures")
def captures_fixture(tmp_path_factory) -> dict[str, dict]:
    return capture_all(tmp_path_factory.mktemp("cli-captures"))


@pytest.fixture(name="server")
def server_fixture():
    fake = FakeLlamaServer().start()
    try:
        yield fake
    finally:
        fake.stop()


def multi_gold(records: list[Mapping]):
    """Answer each request with the gold of the case whose turn it carries."""
    by_turn = {r["case"]["turn"]: gold_responder(r["case"]) for r in records}

    def respond(body: dict):
        for turn, responder in by_turn.items():
            if any(turn in str(m.get("content")) for m in body["messages"]):
                return responder(body)
        raise AssertionError("a request carried no known turn")

    return respond


@pytest.fixture
def capture_dir(captures, tmp_path):
    directory = tmp_path / "captures"
    directory.mkdir()
    for key in CHOSEN:
        record = captures[key]
        path = directory / f"{record['case_id']}.json"
        path.write_text(canonical_json(record), encoding="utf-8")
    return directory


def write_arm(path, base_url: str, **overrides) -> str:
    arm = {
        "name": "A-test",
        "base_url": base_url,
        "model": "test-model",
        "model_file": "unsloth/test-model.gguf",
        "image": "ghcr.io/ggml-org/llama.cpp:server-cuda-test",
        "server_args": ["--ctx-size", "32768"],
        **overrides,
    }
    path.write_text(json.dumps(arm), encoding="utf-8")
    return str(path)


def args(capture_dir, arm, out, *extra, condition="C0", samples=1):
    return [
        "--captures",
        str(capture_dir),
        "--arm",
        str(arm),
        "--condition",
        condition,
        "--samples",
        str(samples),
        "--out",
        str(out),
        "--embedder",
        "fake",
        *extra,
    ]


def _keys(rows):
    return [(r["case_id"], r["arm"], r["condition"], r["sample"], r["site"]) for r in rows]


def test_runs_every_key_and_prints_counts_only(captures, capture_dir, server, tmp_path, capsys):
    server.responder = multi_gold([captures[k] for k in CHOSEN])
    arm = write_arm(tmp_path / "arm.json", server.base_url)
    out = tmp_path / "runs.jsonl"

    code = run.main(args(capture_dir, arm, out, "--temperature", "production", samples=2))
    printed = capsys.readouterr()
    assert code == 0, printed.err
    rows = read_jsonl(out)
    assert all(validate(REC_RUN, row) == [] for row in rows)
    keys = _keys(rows)
    assert len(keys) == len(set(keys))
    expected_sites = {TYPED: ["pass1", "pass2"], LIGHTS_DECODER: ["decoder"]}
    for case_id, sites in expected_sites.items():
        for sample in (0, 1):
            got = [k[4] for k in keys if k[0] == case_id and k[3] == sample]
            assert got == sites, (case_id, sample)
    assert not any(k[0] == FAST_PATH for k in keys)
    assert {r["sampling"] for r in rows} == {"production"}

    text = printed.out + printed.err
    assert "fast path 2" in text and "keys run 6" in text and "failed 0" in text
    assert "seconds per request" in text
    for key in CHOSEN:
        assert captures[key]["case"]["turn"] not in text
    assert "Okay." not in text


def test_a_rerun_skips_keys_already_in_out(captures, capture_dir, server, tmp_path, capsys):
    server.responder = multi_gold([captures[k] for k in CHOSEN])
    arm = write_arm(tmp_path / "arm.json", server.base_url)
    out = tmp_path / "runs.jsonl"
    assert run.main(args(capture_dir, arm, out)) == 0
    before = out.read_bytes()
    sent = len(server.requests)
    capsys.readouterr()

    assert run.main(args(capture_dir, arm, out)) == 0
    assert len(server.requests) == sent
    assert out.read_bytes() == before
    assert "keys run 0" in capsys.readouterr().out

    # One more sample runs only the new keys.
    assert run.main(args(capture_dir, arm, out, samples=2)) == 0
    keys = _keys(read_jsonl(out))
    assert len(keys) == len(set(keys))
    assert {k[3] for k in keys} == {0, 1}


def test_failed_keys_exit_5_and_a_rerun_replaces_them(captures, capture_dir, tmp_path, capsys):
    failing = FakeLlamaServer().start()  # no responder: every request is a 500
    try:
        arm = write_arm(tmp_path / "arm.json", failing.base_url)
        out = tmp_path / "runs.jsonl"
        assert run.main(args(capture_dir, arm, out)) == 5
    finally:
        failing.stop()
    printed = capsys.readouterr().out
    assert "failed 3" in printed
    rows = read_jsonl(out)
    assert rows and all(r["error"] == "InternalServerError 500" for r in rows)

    good = FakeLlamaServer(multi_gold([captures[k] for k in CHOSEN])).start()
    try:
        arm = write_arm(tmp_path / "arm.json", good.base_url)
        assert run.main(args(capture_dir, arm, out)) == 0
    finally:
        good.stop()
    rows = read_jsonl(out)
    assert all(r["error"] is None for r in rows)
    keys = _keys(rows)
    assert len(keys) == len(set(keys))
    assert {k[0] for k in keys} == {TYPED, VOICE, LIGHTS_DECODER}


def test_c3_needs_the_life_facts_on_live_captures(captures, capture_dir, server, tmp_path):
    server.responder = multi_gold([captures[k] for k in CHOSEN])
    arm = write_arm(tmp_path / "arm.json", server.base_url)
    out = tmp_path / "runs.jsonl"
    assert run.main(args(capture_dir, arm, out, condition="C3")) == 2
    assert not out.exists() and server.requests == []

    facts = tmp_path / "life.jsonl"
    facts.write_text("".join(json.dumps(f) + "\n" for f in LIFE_FACTS), encoding="utf-8")
    assert run.main(args(capture_dir, arm, out, "--life-facts", str(facts), condition="C3")) == 0
    assert {r["condition"] for r in read_jsonl(out)} == {"C3"}


@pytest.mark.parametrize(
    "problem", ["condition", "captures", "arm", "samples", "sampling_mix", "bad_capture"]
)
def test_bad_input_exits_2(capture_dir, tmp_path, problem, capsys):
    arm = write_arm(tmp_path / "arm.json", "http://127.0.0.1:9")
    out = tmp_path / "runs.jsonl"
    extra: list[str] = []
    condition, samples, captures_path = "C0", 1, capture_dir
    if problem == "condition":
        condition = "E2E"
    elif problem == "captures":
        captures_path = tmp_path / "missing"
    elif problem == "arm":
        arm = write_arm(tmp_path / "arm.json", "ftp://nowhere")
    elif problem == "samples":
        samples = 0
    elif problem == "sampling_mix":
        row = {"schema": REC_RUN, "case_id": TYPED, "arm": "A-test", "condition": "C0"}
        out.write_text(json.dumps({**row, "sample": 0, "sampling": "greedy"}) + "\n")
        extra = ["--temperature", "production"]
    elif problem == "bad_capture":
        (capture_dir / "broken.json").write_text("{", encoding="utf-8")
    before = out.read_bytes() if out.exists() else None
    assert (
        run.main(args(captures_path, arm, out, *extra, condition=condition, samples=samples)) == 2
    )
    assert (out.read_bytes() if out.exists() else None) == before
    capsys.readouterr()


def test_an_arms_document_needs_a_name(captures, capture_dir, tmp_path, server):
    one = tmp_path / "one.json"
    write_arm(one, server.base_url)
    arm = json.loads(one.read_text(encoding="utf-8"))
    document = tmp_path / "arms.json"
    document.write_text(json.dumps({"arms": [arm, {**arm, "name": "A-other"}]}))
    out = tmp_path / "runs.jsonl"
    assert run.main(args(capture_dir, document, out)) == 2
    server.responder = multi_gold([captures[k] for k in CHOSEN])
    assert run.main(args(capture_dir, document, out, "--arm-name", "A-other")) == 0
    assert {r["arm"] for r in read_jsonl(out)} == {"A-other"}
