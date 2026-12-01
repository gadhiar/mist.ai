"""The recall sub-eval: blinded sheets, the recall-line format, rates by kind and sign tests.

Questions, references and replies are authored here; each statistic is worked out by hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_harness.naturalness import recall  # noqa: E402

QUESTIONS = [
    {"qid": "c01", "question": "What am I growing?", "reference": "Tomatoes, planted on the 1st."},
    {"qid": "c02", "question": "What tea do I drink?", "reference": "Strong black tea."},
    {"qid": "d01", "question": "What did we cover yesterday?", "reference": "The garden plan."},
]


def _recall_file(tmp_path: Path, rows: list[dict] = QUESTIONS) -> Path:
    path = tmp_path / "recall.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _run_dir(tmp_path: Path, name: str, arms: list[str], qids: list[str]) -> Path:
    run = tmp_path / name
    run.mkdir()
    records = [
        {
            "arm": arm,
            "seed": 0,
            "conv": f"recall-{qid}",
            "turn": 0,
            "channel": "voice",
            "category": "recall",
            "user": "q",
            "reply": f"reply {index} to {qid}",
            "tool_calls": [],
        }
        for index, arm in enumerate(arms)
        for qid in qids
    ]
    (run / "turns.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), "utf-8")
    return run


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _key_and_marks(tmp_path: Path, marks: dict[str, dict[str, str]]) -> tuple[Path, Path]:
    """A key with one item per arm and question, and the judge's lines for every item."""
    key: dict[str, str] = {}
    lines: list[str] = []
    for position, (arm, rows) in enumerate(sorted(marks.items()), start=1):
        for qid, mark in rows.items():
            key[f"{qid} r{position}"] = f"{arm}#0"
            lines.append(f"{qid} r{position} {mark}")
    key_path = tmp_path / "key.json"
    key_path.write_text(json.dumps(key), encoding="utf-8")
    return key_path, _write(tmp_path / "marks.txt", lines)


class TestSheet:
    def test_blinded_sheet_and_key(self, tmp_path: Path) -> None:
        run = _run_dir(tmp_path, "run", ["voice-after", "voice-main"], ["c01", "c02", "d01"])
        key_path = tmp_path / "key.json"
        code = recall.main(
            ["sheet", "--recall", str(_recall_file(tmp_path)), "--run-dir", str(run),
             "--out-dir", str(tmp_path / "s"), "--key-out", str(key_path)]  # fmt: skip
        )
        assert code == 0
        key = json.loads(key_path.read_text(encoding="utf-8"))
        assert len(key) == 6
        assert set(key.values()) == {"voice-after#0", "voice-main#0"}
        text = (tmp_path / "s" / "recall-01.txt").read_text(encoding="utf-8")
        assert "voice-" not in text
        assert "## d01 (recency)" in text and "## c01 (content)" in text
        assert "    Tomatoes, planted on the 1st." in text

    def test_a_question_missing_from_the_recall_file_exits_2(self, tmp_path: Path) -> None:
        run = _run_dir(tmp_path, "run", ["voice-after"], ["c01", "c09"])
        code = recall.main(
            ["sheet", "--recall", str(_recall_file(tmp_path)), "--run-dir", str(run),
             "--out-dir", str(tmp_path / "s"), "--key-out", str(tmp_path / "k.json")]  # fmt: skip
        )
        assert code == 2


class TestScore:
    def test_rates_sign_tests_and_g6(self, tmp_path: Path) -> None:
        # Six content questions and two recency ones. voice-after uses five content answers
        # the control misses, ties one, and both use one recency answer.
        content = [f"c{i:02d}" for i in range(1, 7)]
        after = {q: "used" for q in content} | {"d01": "used", "d02": "missed"}
        main = {q: "missed" for q in content[:5]} | {"c06": "used", "d01": "used", "d02": "wrong"}
        key_path, marks = _key_and_marks(tmp_path, {"voice-after": after, "voice-main": main})
        out = tmp_path / "score.json"
        assert recall.main(["score", "--key", str(key_path), "--judgements", str(marks),
                            "--out", str(out)]) == 0  # fmt: skip
        result = json.loads(out.read_text(encoding="utf-8"))
        assert result["arms"]["voice-after"]["content"] == {
            "n": 6, "used": 6, "missed": 0, "wrong": 0, "used_rate": 1.0,
        }  # fmt: skip
        assert result["arms"]["voice-main"]["recency"]["wrong"] == 1
        stats = result["comparisons"]["voice-after vs voice-main"]
        # Five wins, no loss: P(X >= 5), X ~ Bin(5, 1/2) = 1/32.
        assert stats["all"]["arm_wins"] == 5 and stats["all"]["ref_wins"] == 0
        assert stats["all"]["p_arm_better"] == round(1 / 32, 4)
        assert stats["content"]["used_delta"] == round(5 / 6, 3)
        rules = result["rules"]
        # The control wins none of the five: P(X >= 0), X ~ Bin(5, 1/2) = 1.
        assert rules["g6_control_p"] == 1.0
        assert rules["g6_holds"] is True
        assert rules["after_recency_used"] == 1
        assert rules["after_recency_questions"] == 2


def _g6(tmp_path: Path, after_wins: int, control_wins: int, ties: int = 1) -> dict:
    """The rules for a run where each arm uses the answers it wins and both use the ties."""
    after: dict[str, str] = {}
    main: dict[str, str] = {}
    for i in range(after_wins):
        after[f"c{i:02d}"], main[f"c{i:02d}"] = "used", "missed"
    for i in range(after_wins, after_wins + control_wins):
        after[f"c{i:02d}"], main[f"c{i:02d}"] = "missed", "used"
    for i in range(after_wins + control_wins, after_wins + control_wins + ties):
        after[f"c{i:02d}"] = main[f"c{i:02d}"] = "used"
    key_path, marks = _key_and_marks(tmp_path, {"voice-after": after, "voice-main": main})
    out = tmp_path / "score.json"
    assert (
        recall.main(
            ["score", "--key", str(key_path), "--judgements", str(marks), "--out", str(out)]
        )
        == 0
    )
    return json.loads(out.read_text(encoding="utf-8"))["rules"]


class TestG6:
    """G6: `voice-after` uses memory no less than `voice-main`; it fails only on a control win."""

    def test_an_equal_result_holds(self, tmp_path: Path) -> None:
        rules = _g6(tmp_path, after_wins=2, control_wins=2)
        # P(X >= 2), X ~ Bin(4, 1/2) = (6 + 4 + 1) / 16 = 0.6875.
        assert rules["g6_control_p"] == 0.6875
        assert rules["g6_holds"] is True

    def test_all_ties_hold(self, tmp_path: Path) -> None:
        rules = _g6(tmp_path, after_wins=0, control_wins=0, ties=3)
        # No discordant pair: the test has nothing to reject, p = 1.
        assert rules["g6_control_p"] == 1.0
        assert rules["g6_holds"] is True

    def test_a_control_win_at_p_at_most_0_2_fails(self, tmp_path: Path) -> None:
        rules = _g6(tmp_path, after_wins=0, control_wins=3)
        # P(X >= 3), X ~ Bin(3, 1/2) = 1/8 = 0.125.
        assert rules["g6_control_p"] == 0.125
        assert rules["g6_holds"] is False

    def test_a_control_win_at_p_above_0_2_holds(self, tmp_path: Path) -> None:
        rules = _g6(tmp_path, after_wins=1, control_wins=3)
        # P(X >= 3), X ~ Bin(4, 1/2) = (4 + 1) / 16 = 0.3125.
        assert rules["g6_control_p"] == 0.3125
        assert rules["g6_holds"] is True

    def test_after_wins_short_of_significance_still_hold(self, tmp_path: Path) -> None:
        rules = _g6(tmp_path, after_wins=4, control_wins=0)
        # The control wins none: P(X >= 0) = 1. G6 asks for no loss, not for a win.
        assert rules["g6_control_p"] == 1.0
        assert rules["g6_holds"] is True


def _score(tmp_path: Path, marks: dict[str, dict[str, str]]) -> dict:
    key_path, judged = _key_and_marks(tmp_path, marks)
    out = tmp_path / "score.json"
    assert recall.main(
        ["score", "--key", str(key_path), "--judgements", str(judged), "--out", str(out)]
    ) == 0  # fmt: skip
    return json.loads(out.read_text(encoding="utf-8"))


class TestThreeKinds:
    """Content, fact and recency questions, kind read from the qid; G6 overall and on facts."""

    @staticmethod
    def _marks() -> dict[str, dict[str, str]]:
        # Content: voice-after wins c01-c04. Facts: the control wins f01-f03, f04 is a tie.
        # Recency: both use d01.
        after: dict[str, str] = {}
        main: dict[str, str] = {}
        for qid in ("c01", "c02", "c03", "c04"):
            after[qid], main[qid] = "used", "missed"
        for qid in ("f01", "f02", "f03"):
            after[qid], main[qid] = "missed", "used"
        after["f04"] = main["f04"] = "used"
        after["d01"] = main["d01"] = "used"
        after["f03"] = "wrong"
        return {"voice-after": after, "voice-main": main}

    def test_kinds_come_from_the_qid(self) -> None:
        assert recall.RECALL_KINDS == ("all", "content", "fact", "recency")
        assert [recall.recall_kind(q) for q in ("c01", "f01", "d01", "x7")] == [
            "content", "fact", "recency", "content",
        ]  # fmt: skip

    def test_rates_per_kind_and_the_fact_sign_test(self, tmp_path: Path) -> None:
        result = _score(tmp_path, self._marks())
        after = result["arms"]["voice-after"]
        assert after["fact"] == {"n": 4, "used": 1, "missed": 2, "wrong": 1, "used_rate": 0.25}
        assert after["content"]["used"] == 4 and after["content"]["n"] == 4
        assert after["recency"] == {"n": 1, "used": 1, "missed": 0, "wrong": 0, "used_rate": 1.0}
        assert after["all"]["n"] == 9
        stats = result["comparisons"]["voice-after vs voice-main"]
        assert (stats["fact"]["arm_wins"], stats["fact"]["ref_wins"]) == (0, 3)
        # P(X >= 3), X ~ Bin(3, 1/2) = 1/8.
        assert stats["fact"]["p_ref_better"] == 0.125
        assert (stats["all"]["arm_wins"], stats["all"]["ref_wins"]) == (4, 3)

    def test_g6_fails_on_facts_while_it_holds_overall(self, tmp_path: Path) -> None:
        rules = _score(tmp_path, self._marks())["rules"]
        # Overall the control wins 3 of 7: P(X >= 3), X ~ Bin(7, 1/2) = 99/128.
        assert rules["g6_control_p"] == round(99 / 128, 4)
        assert rules["g6_overall_holds"] is True
        assert rules["g6_fact_control_p"] == 0.125
        assert rules["g6_fact_holds"] is False
        assert rules["g6_holds"] is False

    def test_g6_holds_when_both_halves_hold(self, tmp_path: Path) -> None:
        marks = self._marks()
        marks["voice-after"].update(f01="used", f02="used", f03="used")
        rules = _score(tmp_path, marks)["rules"]
        assert rules["g6_fact_control_p"] == 1.0
        assert rules["g6_overall_holds"] is True and rules["g6_fact_holds"] is True
        assert rules["g6_holds"] is True

    def test_the_sheet_names_the_fact_kind(self, tmp_path: Path) -> None:
        rows = QUESTIONS + [
            {"qid": "f01", "kind": "fact", "question": "Where do I work?", "reference": "At home.",
             "source": "fact:abc"},
        ]  # fmt: skip
        run = _run_dir(tmp_path, "run", ["voice-after"], ["c01", "f01"])
        code = recall.main(
            ["sheet", "--recall", str(_recall_file(tmp_path, rows)), "--run-dir", str(run),
             "--out-dir", str(tmp_path / "s"), "--key-out", str(tmp_path / "k.json")]  # fmt: skip
        )
        assert code == 0
        text = (tmp_path / "s" / "recall-01.txt").read_text(encoding="utf-8")
        assert "## f01 (fact)" in text
        assert "fact:abc" not in text

    def test_a_kind_that_disagrees_with_the_qid_exits_2(self, tmp_path: Path) -> None:
        rows = [{"qid": "c01", "kind": "fact", "question": "Where?", "reference": "Home."}]
        run = _run_dir(tmp_path, "run", ["voice-after"], ["c01"])
        code = recall.main(
            ["sheet", "--recall", str(_recall_file(tmp_path, rows)), "--run-dir", str(run),
             "--out-dir", str(tmp_path / "s"), "--key-out", str(tmp_path / "k.json")]  # fmt: skip
        )
        assert code == 2


class TestJudgeLines:

    def test_second_judge_kappa(self, tmp_path: Path) -> None:
        key_path, marks = _key_and_marks(
            tmp_path, {"voice-cand": {"c01": "used", "c02": "missed", "d01": "used"}}
        )
        second = _write(tmp_path / "b.txt", ["c01 r1 used", "c02 r1 wrong", "d01 r1 missed"])
        out = tmp_path / "score.json"
        recall.main(["score", "--key", str(key_path), "--judgements", str(marks),
                     "--judgements-b", str(second), "--out", str(out)])  # fmt: skip
        agreement = json.loads(out.read_text(encoding="utf-8"))["agreement"]
        assert agreement["shared_items"] == 3
        assert agreement["agreement"] == round(2 / 3, 3)

    @pytest.mark.parametrize(
        "line", ["c01 r1 maybe", "c01 used", "c01 r1 used extra", "c09 r1 used"]
    )
    def test_a_malformed_recall_line_exits_2(self, tmp_path: Path, line: str) -> None:
        key_path, _ = _key_and_marks(tmp_path, {"voice-cand": {"c01": "used"}})
        bad = _write(tmp_path / "bad.txt", [line])
        assert recall.main(["score", "--key", str(key_path), "--judgements", str(bad)]) == 2

    def test_missing_items_exit_1(self, tmp_path: Path) -> None:
        key_path, _ = _key_and_marks(tmp_path, {"voice-cand": {"c01": "used", "c02": "used"}})
        partial = _write(tmp_path / "p.txt", ["c01 r1 used"])
        assert recall.main(["score", "--key", str(key_path), "--judgements", str(partial)]) == 1
