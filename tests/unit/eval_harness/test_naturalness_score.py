"""The naturalness judging commands: blinding, line formats, sign tests, verdicts and exits.

Run directories and judge lines are built by hand, so each statistic is worked out here and
compared exactly: the sign-test tail is checked against its binomial sum, and the verdicts
against the rules `score.COMPARISONS` documents.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_harness.naturalness import (  # noqa: E402  # noqa: E402
    owner_sheet,
    pairs,
    score,
    score_pairs,
    worksheet,
)
from scripts.eval_harness.naturalness.score import binom_tail, kappa, verdict  # noqa: E402

CONVS = ("S1", "K2", "T1")  # voice, voice, typed: real ids, so the references resolve


def _record(arm: str, seed: int, conv: str, turn: int, reply: str) -> dict:
    return {
        "arm": arm,
        "seed": seed,
        "conv": conv,
        "turn": turn,
        "channel": "text" if arm.startswith("typed") or conv.startswith("T") else "voice",
        "category": "small_talk",
        "user": f"user words {conv} {turn}",
        "reply": reply,
        "tool_calls": [],
    }


def _run_dir(root: Path, name: str, records: list[dict]) -> Path:
    run = root / name
    run.mkdir()
    (run / "turns.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    return run


def _opaque(arm: str, seed: int) -> str:
    """A reply tag that does not name the arm, so any label a sheet shows is a leak."""
    return hashlib.sha256(f"{arm}#{seed}".encode()).hexdigest()[:8]


def _arm_records(arm: str, seeds: range = range(1)) -> list[dict]:
    return [
        _record(arm, seed, conv, turn, f"reply {_opaque(arm, seed)} {conv} {turn}")
        for seed in seeds
        for conv in CONVS
        for turn in range(2)
    ]


def _judge_line(item: str, overall: int, correctness: int = 4) -> str:
    return f"{item} 4 4 4 4 4 4 {correctness} {overall}"


class TestSignTest:
    def test_tail_against_a_hand_computation(self) -> None:
        # P(X >= 8), X ~ Bin(10, 1/2) = (C(10,8) + C(10,9) + C(10,10)) / 2^10 = 56 / 1024.
        assert binom_tail(8, 10) == pytest.approx(56 / 1024)
        assert binom_tail(9, 10) == pytest.approx(11 / 1024)
        assert binom_tail(0, 0) == 1.0

    def test_kappa(self) -> None:
        # Observed 3/4; marginals 1/2 and 3/4; expected 1/2*3/4 + 1/2*1/4 = 1/2; kappa 1/2.
        result = kappa([True, True, False, False], [True, True, True, False])
        assert result == {"shared_items": 4, "agreement": 0.75, "cohen_kappa": 0.5}
        assert kappa([], [])["cohen_kappa"] is None


class TestVerdicts:
    def _stats(self, **change: float) -> dict:
        return {
            "p_arm_better": 0.5,
            "p_ref_better": 0.5,
            "natural_delta": 0.0,
            "correctness_delta": 0.0,
            **change,
        }

    def test_core(self) -> None:
        assert verdict("core", self._stats(p_ref_better=0.04), 0.05) == "supported"
        assert verdict("core", self._stats(p_arm_better=0.04), 0.05) == "harms"
        assert verdict("core", self._stats(natural_delta=0.05), 0.05) == "no_worse"
        assert verdict("core", self._stats(natural_delta=0.06), 0.05) == "unclear"
        assert verdict("core", self._stats(p_arm_better=0.1), 0.05) == "unclear"

    def test_adoption_rules(self) -> None:
        assert verdict("adopt_if_better", self._stats(p_arm_better=0.05), 0.0) == "adopt"
        assert verdict("adopt_if_better", self._stats(p_arm_better=0.06), 0.0) == "keep_reference"
        assert verdict("adopt_if_no_worse", self._stats(natural_delta=-0.02), 0.03) == "adopt"
        assert (
            verdict("adopt_if_no_worse", self._stats(natural_delta=-0.04), 0.03) == "keep_reference"
        )
        assert verdict("measured", self._stats(p_arm_better=0.01), 0.0) == "push_wins"
        assert verdict("reported", self._stats(), 0.0) == "reported"


class TestWorksheet:
    def test_blinded_sheets_and_key(self, tmp_path: Path) -> None:
        run = _run_dir(
            tmp_path,
            "run",
            _arm_records("voice-cand", range(3)) + _arm_records("voice-cand-p"),
        )
        key_path = tmp_path / "key.json"
        code = worksheet.main(
            ["--run-dir", str(run), "--out-dir", str(tmp_path / "sheets"),
             "--key-out", str(key_path), "--batch", "2"]  # fmt: skip
        )
        assert code == 0
        key = json.loads(key_path.read_text(encoding="utf-8"))
        # Seed 0 and 1 of a two-seed arm, seed 0 of the rest; seed 2 is not judged.
        assert set(key.values()) == {"voice-cand#0", "voice-cand#1", "voice-cand-p#0"}
        assert len(key) == 3 * len(CONVS) * 2
        sheets = sorted((tmp_path / "sheets").glob("worksheet-*.txt"))
        assert len(sheets) == 2
        text = "".join(s.read_text(encoding="utf-8") for s in sheets)
        assert "voice-cand" not in text
        assert "turn 0 reference (text): Grand, thanks." in text
        # The same conversation is shuffled the same way every time.
        again = tmp_path / "key2.json"
        worksheet.main(
            ["--run-dir", str(run), "--out-dir", str(tmp_path / "s2"), "--key-out", str(again)]
        )
        assert json.loads(again.read_text(encoding="utf-8")) == key

    def test_duplicate_variant_across_run_dirs_exits_2(self, tmp_path: Path) -> None:
        first = _run_dir(tmp_path, "a", _arm_records("voice-cand"))
        second = _run_dir(tmp_path, "b", _arm_records("voice-cand"))
        code = worksheet.main(
            ["--run-dir", str(first), "--run-dir", str(second), "--out-dir",
             str(tmp_path / "s"), "--key-out", str(tmp_path / "k.json")]  # fmt: skip
        )
        assert code == 2


def _score_setup(tmp_path: Path, arm_overall: list[int], ref_overall: list[int]) -> tuple:
    key: dict[str, str] = {}
    lines: list[str] = []
    for i, (a, r) in enumerate(zip(arm_overall, ref_overall, strict=True)):
        key[f"C{i} 0 r1"] = "voice-cand#0"
        key[f"C{i} 0 r2"] = "voice-prod#0"
        lines += [_judge_line(f"C{i} 0 r1", a), _judge_line(f"C{i} 0 r2", r)]
    key_path = tmp_path / "key.json"
    key_path.write_text(json.dumps(key), encoding="utf-8")
    judged = tmp_path / "judged.txt"
    judged.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return key_path, judged


class TestScore:
    def test_comparison_against_a_hand_computation(self, tmp_path: Path, capsys) -> None:
        # Eight arm wins, two losses: p_arm_better = 56/1024 = 0.0547, just above 0.05.
        key_path, judged = _score_setup(tmp_path, [5] * 8 + [3] * 2, [4] * 10)
        out = tmp_path / "score.json"
        code = score.main(["--key", str(key_path), "--judgements", str(judged), "--out", str(out)])
        assert code == 0
        result = json.loads(out.read_text(encoding="utf-8"))
        entry = result["comparisons"]["voice-cand"]
        assert (entry["arm_wins"], entry["ref_wins"], entry["ties"]) == (8, 2, 0)
        assert entry["p_arm_better"] == 0.0547
        assert entry["p_ref_better"] == round(1013 / 1024, 4)
        assert entry["natural_delta"] == round(0.8 - 1.0, 3)
        assert entry["verdict"] == "keep_reference"
        assert result["variants"]["voice-cand#0"]["natural_rate"] == 0.8

    def test_nine_of_ten_adopts(self, tmp_path: Path) -> None:
        key_path, judged = _score_setup(tmp_path, [5] * 9 + [3], [4] * 10)
        out = tmp_path / "score.json"
        score.main(["--key", str(key_path), "--judgements", str(judged), "--out", str(out)])
        entry = json.loads(out.read_text(encoding="utf-8"))["comparisons"]["voice-cand"]
        assert entry["p_arm_better"] == round(11 / 1024, 4)
        assert entry["verdict"] == "adopt"

    def test_seed_spread_feeds_the_verdicts(self, tmp_path: Path) -> None:
        key = {"C0 0 r1": "voice-cand#0", "C0 0 r2": "voice-cand#1",
               "C1 0 r1": "voice-cand#0", "C1 0 r2": "voice-cand#1"}  # fmt: skip
        key_path = tmp_path / "key.json"
        key_path.write_text(json.dumps(key), encoding="utf-8")
        judged = tmp_path / "j.txt"
        judged.write_text(
            "\n".join(
                [_judge_line("C0 0 r1", 4), _judge_line("C0 0 r2", 3),
                 _judge_line("C1 0 r1", 4), _judge_line("C1 0 r2", 4)]  # fmt: skip
            ),
            encoding="utf-8",
        )
        out = tmp_path / "s.json"
        score.main(["--key", str(key_path), "--judgements", str(judged), "--out", str(out)])
        spread = json.loads(out.read_text(encoding="utf-8"))["seed_spread"]
        assert spread["natural_rate_spread"] == 0.5
        assert spread["per_arm"]["voice-cand"]["natural_delta"] == -0.5

    def test_malformed_judge_line_exits_2(self, tmp_path: Path) -> None:
        key_path, judged = _score_setup(tmp_path, [5], [4])
        judged.write_text("C0 0 r1 4 4 4 4 4 4 4\n", encoding="utf-8")  # seven scores
        assert score.main(["--key", str(key_path), "--judgements", str(judged)]) == 2
        judged.write_text("C0 0 r1 4 4 4 4 4 4 4 9\n", encoding="utf-8")  # out of range
        assert score.main(["--key", str(key_path), "--judgements", str(judged)]) == 2
        judged.write_text(_judge_line("Z9 0 r1", 4) + "\n", encoding="utf-8")  # not in key
        assert score.main(["--key", str(key_path), "--judgements", str(judged)]) == 2

    def test_missing_items_exit_1(self, tmp_path: Path) -> None:
        key_path, judged = _score_setup(tmp_path, [5, 5], [4, 4])
        judged.write_text(_judge_line("C0 0 r1", 5) + "\n", encoding="utf-8")
        out = tmp_path / "s.json"
        code = score.main(["--key", str(key_path), "--judgements", str(judged), "--out", str(out)])
        assert code == 1
        assert json.loads(out.read_text(encoding="utf-8"))["missing"] == 3

    def test_second_judge_and_owner_kappa(self, tmp_path: Path) -> None:
        key_path, judged = _score_setup(tmp_path, [5, 3], [4, 2])
        second = tmp_path / "b.txt"
        second.write_text(
            "\n".join(
                [_judge_line("C0 0 r1", 5), _judge_line("C0 0 r2", 2),
                 _judge_line("C1 0 r1", 3), _judge_line("C1 0 r2", 2)]  # fmt: skip
            ),
            encoding="utf-8",
        )
        owner = tmp_path / "owner.txt"
        owner.write_text("C0 0 r1 yes\nC1 0 r1 YES\n", encoding="utf-8")
        out = tmp_path / "s.json"
        code = score.main(
            ["--key", str(key_path), "--judgements", str(judged), "--judgements-b",
             str(second), "--owner", str(owner), "--out", str(out)]  # fmt: skip
        )
        assert code == 0
        result = json.loads(out.read_text(encoding="utf-8"))
        # A natural: C0 r1, C0 r2; B natural: C0 r1 only. Agreement 3/4.
        assert result["agreement"]["agreement"] == 0.75
        assert result["agreement"]["overall_mean_abs_diff"] == 0.5
        # Owner marked two items natural; judge A called one of them natural.
        assert result["owner_validity"]["shared_items"] == 2
        assert result["owner_validity"]["owner_natural"] == 2
        assert result["owner_validity"]["judge_natural"] == 1

    def test_parity_needs_run_dirs_and_reads_no_tool_turns(self, tmp_path: Path) -> None:
        key = {}
        lines = []
        for i in range(4):
            key[f"S1 {i} r1"] = "voice-after#0"
            key[f"S1 {i} r2"] = "voice-cand#0"
            lines += [_judge_line(f"S1 {i} r1", 4), _judge_line(f"S1 {i} r2", 4 if i else 2)]
        key_path = tmp_path / "key.json"
        key_path.write_text(json.dumps(key), encoding="utf-8")
        judged = tmp_path / "j.txt"
        judged.write_text("\n".join(lines), encoding="utf-8")
        out = tmp_path / "s.json"
        score.main(["--key", str(key_path), "--judgements", str(judged), "--out", str(out)])
        parity = json.loads(out.read_text(encoding="utf-8"))["instrument_parity"]
        assert parity["voice-after"]["verdict"].startswith("not computed")
        records = [_record("voice-after", 0, "S1", t, "x") for t in range(4)]
        records += [_record("voice-cand", 0, "S1", t, "y") for t in range(4)]
        records[4]["tool_calls"] = ["query_vault"]  # voice-cand's turn 0 called a tool
        run = _run_dir(tmp_path, "run", records)
        score.main(
            ["--key", str(key_path), "--judgements", str(judged), "--run-dir", str(run),
             "--out", str(out)]  # fmt: skip
        )
        entry = json.loads(out.read_text(encoding="utf-8"))["instrument_parity"]["voice-after"]
        assert entry["no_tool_turns"] == {"turns": 3, "natural_delta": 0.0}
        assert entry["tool_turns"] == {"turns": 1, "natural_delta": 1.0}
        assert entry["within_10_points"] is True


class TestPairs:
    def test_pair_sheets_and_the_deciding_pair(self, tmp_path: Path) -> None:
        run = _run_dir(tmp_path, "run", _arm_records("voice-cand") + _arm_records("voice-cand-h"))
        key_path = tmp_path / "key.json"
        code = pairs.main(
            ["--run-dir", str(run), "--pair", "voice-cand#0:voice-cand-h#0", "--out-dir",
             str(tmp_path / "p"), "--key-out", str(key_path)]  # fmt: skip
        )
        assert code == 0
        key = json.loads(key_path.read_text(encoding="utf-8"))
        assert len(key) == len(CONVS) * 2
        assert "voice-cand" not in (tmp_path / "p" / "pairs-01.txt").read_text(encoding="utf-8")
        # Choose voice-cand-h on every item: 6 of 6, p = 1/64.
        lines = []
        for item, entry in key.items():
            side = "X" if entry["X"] == "voice-cand-h#0" else "Y"
            lines.append(f"{item} {side}")
        judged = tmp_path / "pj.txt"
        judged.write_text("\n".join(lines), encoding="utf-8")
        out = tmp_path / "ps.json"
        code = score_pairs.main(
            ["--key", str(key_path), "--judgements", str(judged), "--out", str(out)]
        )
        assert code == 0
        entry = json.loads(out.read_text(encoding="utf-8"))["pairs"]["voice-cand#0:voice-cand-h#0"]
        assert entry["second_wins"] == 6
        assert entry["p_second_better"] == round(1 / 64, 4)
        assert entry["decision"] == "adopt"

    def test_malformed_pair_line_exits_2_and_missing_exits_1(self, tmp_path: Path) -> None:
        key_path = tmp_path / "key.json"
        key_path.write_text(
            json.dumps(
                {
                    "S1 0 p1": {"X": "a#0", "Y": "b#0", "pair": "a#0:b#0"},
                    "S1 1 p1": {"X": "b#0", "Y": "a#0", "pair": "a#0:b#0"},
                }
            ),  # fmt: skip
            encoding="utf-8",
        )
        judged = tmp_path / "pj.txt"
        judged.write_text("S1 0 p1 Z\n", encoding="utf-8")
        assert score_pairs.main(["--key", str(key_path), "--judgements", str(judged)]) == 2
        judged.write_text("S1 0 p1 X\n", encoding="utf-8")
        assert score_pairs.main(["--key", str(key_path), "--judgements", str(judged)]) == 1


class TestOwnerSheet:
    def test_half_voice_half_typed(self, tmp_path: Path) -> None:
        run = _run_dir(tmp_path, "run", _arm_records("voice-cand") + _arm_records("typed-cand"))
        key_path = tmp_path / "key.json"
        worksheet.main(
            ["--run-dir", str(run), "--out-dir", str(tmp_path / "s"), "--key-out", str(key_path)]
        )
        out = tmp_path / "owner.txt"
        assert (
            owner_sheet.main(
                ["--run-dir", str(run), "--key", str(key_path), "--out", str(out), "--n", "4"]
            )
            == 0
        )
        text = out.read_text(encoding="utf-8")
        assert text.count("REPLY TO MARK: ") == 4
        assert "cand" not in text
