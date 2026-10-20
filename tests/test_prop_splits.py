"""Leakage properties of the splits, over 200 seeded random rating sets (ties, duplicate pairs, single-rating users)."""
import random

import pytest

from mlab.contracts import Rating
from mlab.data import dedupe_latest
from mlab.split import global_time_split, leave_last_out
from tests.randgen import SEEDS, rand_ratings


def _pairs(rs):
    return {(r.user, r.item) for r in rs}


@pytest.mark.parametrize("seed", SEEDS)
def test_global_split_no_time_leak_no_pair_overlap(seed):
    rng = random.Random(seed)
    rs = rand_ratings(rng)
    frac = rng.choice([0.1, 0.2, 0.5, 0.9])  # 0.0 / 1.0 are rejected, see test_global_split_rejects_degenerate_fractions
    train, test = global_time_split(rs, frac)
    if train and test:
        assert max(r.ts for r in train) <= min(r.ts for r in test), "train must not be later than test"
        assert max(r.ts for r in train) < min(r.ts for r in test), "ties at the cutoff must all land in train"
    assert not _pairs(train) & _pairs(test)
    # nothing lost, nothing invented: a partition of the deduped input
    assert sorted(train + test, key=lambda r: (r.user, r.item)) == sorted(dedupe_latest(rs), key=lambda r: (r.user, r.item))
    if rs:
        assert train, "train never empty for non-empty input"
        n = len(dedupe_latest(rs))
        assert len(test) <= n - max(1, int(n * (1 - frac))), "test fraction may shrink on ties, never grow"


@pytest.mark.parametrize("frac", [0.0, 1.0])
def test_global_split_rejects_degenerate_fractions(frac):
    with pytest.raises(ValueError):
        global_time_split(rand_ratings(random.Random(0)), frac)


@pytest.mark.parametrize("seed", SEEDS)
def test_leave_last_out_picks_latest_per_user(seed):
    rs = rand_ratings(random.Random(seed))
    train, test = leave_last_out(rs)
    deduped = dedupe_latest(rs)
    assert not _pairs(train) & _pairs(test)
    assert sorted(train + test, key=lambda r: (r.user, r.item)) == sorted(deduped, key=lambda r: (r.user, r.item))
    assert len({r.user for r in test}) == len(test), "at most one test row per user"
    for t in test:
        mine = [r for r in deduped if r.user == t.user]
        assert t.ts == max(r.ts for r in mine), "test row is the user's max-ts rating"
        assert all(r.ts <= t.ts for r in train if r.user == t.user), "no same-user train row after the test row"
        if sum(r.ts == t.ts for r in mine) > 1:  # documented tie-break: highest item id
            assert t.item == max(r.item for r in mine if r.ts == t.ts)
    # users with >= 2 distinct items are tested; single-item users stay wholly in train
    by_user = {}
    for r in deduped:
        by_user.setdefault(r.user, []).append(r)
    assert {r.user for r in test} == {u for u, v in by_user.items() if len(v) >= 2}


def test_dedupe_keeps_latest_and_later_input_wins_ties():
    rs = [Rating(1, 1, 5.0, 10), Rating(1, 1, 1.0, 3), Rating(2, 2, 2.0, 7), Rating(2, 2, 4.0, 7)]
    out = {(r.user, r.item): r for r in dedupe_latest(rs)}
    assert out[(1, 1)].value == 5.0 and out[(2, 2)].value == 4.0


@pytest.mark.parametrize("split", [global_time_split, leave_last_out])
def test_split_input_order_irrelevant_to_leakage_invariants(split):
    for seed in range(50):
        rng = random.Random(seed)
        rs = rand_ratings(rng, dups=False)
        shuffled = rs[:]
        rng.shuffle(shuffled)
        a, b = split(rs), split(shuffled)
        # with unique pairs, tie order is the only freedom; set of (user,item) per side may differ only via ts ties,
        # so assert sizes + disjointness rather than identity
        assert len(a[0]) + len(a[1]) == len(b[0]) + len(b[1]) == len(rs)
        assert not _pairs(b[0]) & _pairs(b[1])


@pytest.mark.parametrize("split", [global_time_split, leave_last_out])
def test_split_empty(split):
    assert split([]) == ([], [])
