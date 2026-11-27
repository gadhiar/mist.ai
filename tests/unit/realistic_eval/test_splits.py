"""Split assignment by group, stratified per family, and the seeded 120-group subset.

The two cases of a group are not independent, so a group must never span dev and test, and
each family must land exactly on D4's 5 dev and 20 test groups. The property tests use the
standard library's `random` with fixed seeds, because the runner image has no `hypothesis`.
"""

from __future__ import annotations

import json
import random
import string
from collections import Counter

import pytest

from scripts.realistic_eval import schema, splits


def _random_id(rng: random.Random) -> str:
    return "g-" + "".join(rng.choices(string.ascii_lowercase + string.digits, k=10))


def _family_groups(family_id: str, rng: random.Random, n: int = 25) -> list[dict]:
    ids: set[str] = set()
    while len(ids) < n:
        ids.add(_random_id(rng))
    return [{"group_id": f"{family_id}-{gid}", "family": family_id} for gid in ids]


def _full_set(rng: random.Random) -> list[dict]:
    return [g for fid in schema.FAMILY_IDS for g in _family_groups(fid, rng)]


def test_every_synthetic_family_splits_five_dev_twenty_test():
    """Property: 1,000 synthetic families, each a seeded shuffle into exactly 5 and 20."""
    rng = random.Random(20261127)

    for _ in range(1000):
        family_id = rng.choice(schema.FAMILY_IDS)
        groups = _family_groups(family_id, rng)
        seed = rng.randrange(2**31)

        assignment = splits.assign_splits(groups, seed)

        assert set(assignment) == {g["group_id"] for g in groups}
        assert Counter(assignment.values()) == {"dev": 5, "test": 20}
        assert splits.assign_splits(list(reversed(groups)), seed) == assignment


def test_a_family_split_ignores_the_other_families():
    """An authoring task's file holds some families; their splits must equal the full set's."""
    rng = random.Random(7)
    groups = _full_set(rng)
    full = splits.assign_splits(groups, 11)

    for family_id in ("F1", "F9", "F14"):
        alone = [g for g in groups if g["family"] == family_id]

        assert splits.assign_splits(alone, 11) == {
            g["group_id"]: full[g["group_id"]] for g in alone
        }


def test_the_seed_changes_the_split():
    rng = random.Random(3)
    groups = _family_groups("F2", rng)

    results = {tuple(sorted(splits.assign_splits(groups, seed).items())) for seed in range(20)}

    assert len(results) > 1


def test_strict_assignment_refuses_a_family_off_d4_count():
    groups = _family_groups("F5", random.Random(1), n=24)

    with pytest.raises(splits.SplitError, match="F5"):
        splits.assign_splits(groups, 1)


def test_partial_assignment_scales_dev_by_family_share():
    rng = random.Random(1)
    groups = _family_groups("F5", rng, n=10) + _family_groups("F6", rng, n=1)

    assignment = splits.assign_splits(groups, 1, strict=False)

    by_family = Counter((g["family"], assignment[g["group_id"]]) for g in groups)
    assert by_family[("F5", "dev")] == 2
    assert by_family[("F5", "test")] == 8
    assert by_family[("F6", "test")] == 1


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        pytest.param([{"group_id": "a", "family": "F1"}] * 2, "duplicate", id="duplicate"),
        pytest.param([{"group_id": "a", "family": "F99"}], "family", id="unknown-family"),
        pytest.param([{"family": "F1"}], "group_id", id="no-id"),
    ],
)
def test_bad_groups_are_refused(groups, message):
    with pytest.raises(splits.SplitError, match=message):
        splits.assign_splits(groups, 1, strict=False)


def test_subset_quotas_are_eight_or_nine_and_total_120():
    for seed in range(200):
        quotas = splits.subset_quotas(seed)

        assert set(quotas) == set(schema.FAMILY_IDS)
        assert sum(quotas.values()) == 120
        assert set(quotas.values()) <= {8, 9}


def test_subset_draws_from_test_groups_per_family_quota():
    rng = random.Random(99)
    for seed in range(25):
        groups = _full_set(rng)

        result = splits.assign(groups, seed)

        subset = [a for a in result if a.subset]
        per_family = Counter(a.family for a in subset)
        assert len(subset) == 120
        assert all(a.split == "test" for a in subset)
        assert per_family == splits.subset_quotas(seed)


def test_subset_is_stable_across_runs_and_input_order():
    groups = _full_set(random.Random(5))

    first = splits.assign(groups, 42)
    second = splits.assign(list(reversed(groups)), 42)

    assert first == second


def test_subset_of_one_family_ignores_the_others():
    groups = _full_set(random.Random(8))
    full = {a.group_id: a for a in splits.assign(groups, 4)}
    alone = [g for g in groups if g["family"] == "F12"]

    partial = splits.assign(alone, 4, strict=False)

    assert all(a == full[a.group_id] for a in partial)


def test_assignment_is_a_frozen_dataclass():
    result = splits.assign(_full_set(random.Random(2)), 1)

    with pytest.raises((AttributeError, TypeError)):
        result[0].split = "dev"  # type: ignore[misc]


def test_assign_reads_groups_records(synthetic_groups):
    result = splits.assign(synthetic_groups, 1, strict=False)

    assert {a.group_id for a in result} == {g["group_id"] for g in synthetic_groups}
    assert all(a.split == "test" for a in result)


# --------------------------------------------------------------------------- CLI


def _write_groups(path, groups):
    path.write_text("".join(json.dumps(g) + "\n" for g in groups), encoding="utf-8")


def test_cli_writes_assignments(tmp_path, capsys):
    groups_path = tmp_path / "groups.jsonl"
    out = tmp_path / "splits.jsonl"
    groups = _full_set(random.Random(6))
    _write_groups(groups_path, groups)

    code = splits.main(["assign", "--groups", str(groups_path), "--seed", "3", "--out", str(out)])

    written = schema.read_jsonl(out)
    printed = capsys.readouterr().out
    assert code == 0
    assert len(written) == 350
    assert Counter(r["split"] for r in written) == {"dev": 70, "test": 280}
    assert sum(r["subset"] for r in written) == 120
    assert "F1: dev 5, test 20, subset" in printed


def test_cli_prints_jsonl_without_out(tmp_path, capsys):
    groups_path = tmp_path / "groups.jsonl"
    _write_groups(groups_path, _family_groups("F3", random.Random(1)))

    code = splits.main(["assign", "--groups", str(groups_path), "--seed", "3"])

    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    assert len(lines) == 25
    assert all(json.loads(line)["family"] == "F3" for line in lines)


def test_cli_refuses_a_partial_family_without_the_flag(tmp_path, capsys):
    groups_path = tmp_path / "groups.jsonl"
    _write_groups(groups_path, _family_groups("F3", random.Random(1), n=3))

    refused = splits.main(["assign", "--groups", str(groups_path), "--seed", "3"])
    accepted = splits.main(["assign", "--groups", str(groups_path), "--seed", "3", "--partial"])

    assert refused == 2
    assert accepted == 0
    assert "F3" in capsys.readouterr().err


def test_cli_bad_file_exits_2(tmp_path, capsys):
    groups_path = tmp_path / "groups.jsonl"
    groups_path.write_text("{not json\n", encoding="utf-8")

    code = splits.main(["assign", "--groups", str(groups_path), "--seed", "3"])

    assert code == 2
    assert ":1:" in capsys.readouterr().err
