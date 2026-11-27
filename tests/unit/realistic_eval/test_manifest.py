"""`manifest build`: per-case hashes and counts over the data home's diagnostic set.

The manifest is what later goals compare against, so each case's sha256 must be the hash of
the case as stored, each situation hash the hash a group publishes, and the counts the counts
of the cases on disk.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from datetime import UTC, datetime

import pytest

from scripts.realistic_eval import manifest, schema

CREATED = datetime(2026, 3, 30, 12, 0, tzinfo=UTC)


@pytest.fixture
def home(tmp_path, synthetic_groups_path, synthetic_cases_path):
    (tmp_path / "diagnostic" / "groups").mkdir(parents=True)
    (tmp_path / "diagnostic" / "cases").mkdir(parents=True)
    shutil.copy(synthetic_groups_path, tmp_path / "diagnostic" / "groups" / "synthetic.jsonl")
    shutil.copy(synthetic_cases_path, tmp_path / "diagnostic" / "cases" / "synthetic.jsonl")
    return tmp_path


def _rewrite(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_build_writes_a_valid_manifest(home):
    manifest.build(home, created=CREATED)

    written = json.loads((home / "manifest.json").read_text(encoding="utf-8"))
    assert schema.validate(schema.REC_MANIFEST, written) == []
    assert written["version"] == schema.REC_MANIFEST
    assert written["created"] == "2026-03-30T12:00:00+00:00"


def test_each_case_carries_its_hashes(home, synthetic_groups, synthetic_cases):
    result = manifest.build(home, created=CREATED)

    groups = {g["group_id"]: g for g in synthetic_groups}
    entries = {e["case_id"]: e for e in result["cases"]}
    assert set(entries) == {c["case_id"] for c in synthetic_cases}
    for case in synthetic_cases:
        entry = entries[case["case_id"]]
        assert entry["sha256"] == schema.sha256_hex(case)
        assert entry["group_id"] == case["group_id"]
        assert entry["situation_sha256"] == schema.situation_sha256(groups[case["group_id"]])
        assert entry["author"] == "synthetic"
        assert entry["persona_version"] is None


def test_counts_per_split_family_register_tag_and_author(home, synthetic_cases):
    counts = manifest.build(home, created=CREATED)["counts"]

    assert counts["split"] == dict(Counter(c["split"] for c in synthetic_cases))
    assert counts["family"] == {f: 2 for f in schema.FAMILY_IDS}
    assert counts["register"] == {"spoken": 14, "typed": 14}
    assert counts["tag"] == dict(Counter(t for c in synthetic_cases for t in c["tags"]))
    assert counts["author"] == {"synthetic": 28}
    assert counts["totals"] == {"groups": 14, "cases": 28}


def test_build_is_deterministic(home):
    first = manifest.build(home, created=CREATED)
    second = manifest.build(home, created=CREATED)

    assert first == second


def test_one_render_commit_is_recorded(home, synthetic_cases):
    for case in synthetic_cases:
        case["provenance"]["render_commit"] = "263da4fb"
    _rewrite(home / "diagnostic" / "cases" / "synthetic.jsonl", synthetic_cases)

    assert manifest.build(home, created=CREATED)["render_commit"] == "263da4fb"


def test_mixed_render_commits_are_refused(home, synthetic_cases):
    synthetic_cases[0]["provenance"]["render_commit"] = "263da4fb"
    synthetic_cases[1]["provenance"]["render_commit"] = "d85c29ec"
    _rewrite(home / "diagnostic" / "cases" / "synthetic.jsonl", synthetic_cases)

    with pytest.raises(manifest.ManifestError, match="render commit"):
        manifest.build(home, created=CREATED)


def test_a_case_without_its_group_is_refused(home, synthetic_groups):
    _rewrite(home / "diagnostic" / "groups" / "synthetic.jsonl", synthetic_groups[1:])

    with pytest.raises(manifest.ManifestError, match="F1-g01.r1"):
        manifest.build(home, created=CREATED)


def test_a_case_whose_family_differs_from_its_group_is_refused(home, synthetic_cases):
    synthetic_cases[0]["family"] = "F2"
    synthetic_cases[0]["cell_id"] = "F2.spoken.single"
    _rewrite(home / "diagnostic" / "cases" / "synthetic.jsonl", synthetic_cases)

    with pytest.raises(manifest.ManifestError, match="F1-g01.r1"):
        manifest.build(home, created=CREATED)


def test_an_invalid_case_is_refused_by_field(home, synthetic_cases):
    synthetic_cases[3]["split"] = "train"
    _rewrite(home / "diagnostic" / "cases" / "synthetic.jsonl", synthetic_cases)

    with pytest.raises(manifest.ManifestError, match="F2-g01.r2: split:"):
        manifest.build(home, created=CREATED)


def test_groups_and_cases_are_read_from_every_file(home, synthetic_groups, synthetic_cases):
    groups_dir = home / "diagnostic" / "groups"
    cases_dir = home / "diagnostic" / "cases"
    _rewrite(groups_dir / "synthetic.jsonl", synthetic_groups[:7])
    _rewrite(groups_dir / "more.jsonl", synthetic_groups[7:])
    _rewrite(cases_dir / "synthetic.jsonl", synthetic_cases[:14])
    _rewrite(cases_dir / "more.jsonl", synthetic_cases[14:])

    assert len(manifest.build(home, created=CREATED)["cases"]) == 28


# --------------------------------------------------------------------------- CLI


def test_cli_builds_the_manifest(home, capsys):
    code = manifest.main(["build", "--root", str(home), "--created", "2026-03-30T12:00:00+00:00"])

    assert code == 0
    assert (home / "manifest.json").exists()
    assert "28 cases" in capsys.readouterr().out


def test_cli_missing_directories_exit_2(tmp_path, capsys):
    assert manifest.main(["build", "--root", str(tmp_path)]) == 2
    assert "diagnostic" in capsys.readouterr().err


def test_cli_refusal_exits_2_and_keeps_the_old_manifest(home, synthetic_groups):
    (home / "manifest.json").write_text("{}\n", encoding="utf-8")
    _rewrite(home / "diagnostic" / "groups" / "synthetic.jsonl", synthetic_groups[1:])

    assert manifest.main(["build", "--root", str(home)]) == 2
    assert (home / "manifest.json").read_text(encoding="utf-8") == "{}\n"
