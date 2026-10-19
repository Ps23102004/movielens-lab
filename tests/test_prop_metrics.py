"""Metric properties over seeded random rankings (incl. duplicate ids in recs, k beyond the list/catalogue)."""
import math
import random

import pytest

from mlab import metrics as M
from mlab.baselines import PopularityRecommender, RandomRecommender
from mlab.evaluate import evaluate
from mlab.split import leave_last_out
from tests.randgen import SEEDS, rand_dataset

BOUNDED = [M.hit_rate, M.recall_at_k, M.precision_at_k, M.ndcg_at_k, M.map_at_k]


def _case(seed):
    rng = random.Random(seed)
    cat = list(range(1, rng.randint(1, 30) + 1))
    recs = [rng.choice(cat) for _ in range(rng.randint(0, 40))]  # duplicates on purpose
    relevant = set(rng.sample(cat, rng.randint(0, len(cat))))
    return rng, cat, recs, relevant, rng.choice([1, 2, 3, 5, 10, 50, 1000])


@pytest.mark.parametrize("seed", SEEDS)
def test_metrics_bounded_in_unit_interval(seed):
    _, _, recs, rel, k = _case(seed)
    for f in BOUNDED:
        v = f(recs, rel, k)
        assert 0.0 <= v <= 1.0 + 1e-12, (f.__name__, v)
        assert not math.isnan(v)


@pytest.mark.parametrize("seed", SEEDS)
def test_ideal_ranking_scores_one(seed):
    rng, cat, _, rel, k = _case(seed)
    if not rel:
        return
    rest = [i for i in cat if i not in rel]
    rng.shuffle(rest)
    ideal = rng.sample(sorted(rel), len(rel)) + rest  # all relevant first, any order
    assert M.ndcg_at_k(ideal, rel, k) == pytest.approx(1.0)
    assert M.map_at_k(ideal, rel, k) == pytest.approx(1.0)
    assert M.hit_rate(ideal, rel, k) == 1.0
    assert M.precision_at_k(ideal, rel, k) == pytest.approx(min(len(rel), k) / k)
    assert M.recall_at_k(ideal, rel, k) == pytest.approx(min(len(rel), k) / len(rel))


@pytest.mark.parametrize("seed", SEEDS)
def test_worst_ranking_scores_zero(seed):
    _, cat, _, rel, k = _case(seed)
    miss = [i for i in cat if i not in rel]
    for f in BOUNDED:
        assert f(miss, rel, k) == 0.0


@pytest.mark.parametrize("seed", SEEDS)
def test_tail_beyond_k_is_ignored(seed):
    rng, _, recs, rel, k = _case(seed)
    recs = list(dict.fromkeys(recs))  # dedup happens before the cut at k, so use unique ids
    head, tail = recs[:k], recs[k:]
    for f in BOUNDED:
        base = f(recs, rel, k)
        assert f(head + rng.sample(tail, len(tail)), rel, k) == base
        assert f(head + [10_000 + n for n in range(len(tail))], rel, k) == base
        assert f(head, rel, k) == base


@pytest.mark.parametrize("seed", SEEDS)
def test_permuting_irrelevant_items_among_irrelevant_slots_changes_nothing(seed):
    rng, _, recs, rel, k = _case(seed)
    recs = list(dict.fromkeys(recs))  # unique so slot positions are unambiguous
    slots = [n for n, i in enumerate(recs) if i not in rel]
    vals = [recs[n] for n in slots]
    rng.shuffle(vals)
    perm = recs[:]
    for n, v in zip(slots, vals):
        perm[n] = v
    for f in BOUNDED:
        assert f(perm, rel, k) == pytest.approx(f(recs, rel, k))


@pytest.mark.parametrize("seed", SEEDS)
def test_recall_and_hit_monotone_in_k(seed):
    _, _, recs, rel, _ = _case(seed)
    prev_r = prev_h = 0.0
    for k in range(0, 45):
        r, h = M.recall_at_k(recs, rel, k), M.hit_rate(recs, rel, k)
        assert r >= prev_r - 1e-12 and h >= prev_h
        prev_r, prev_h = r, h


@pytest.mark.parametrize("seed", SEEDS)
def test_k_larger_than_catalogue_and_list(seed):
    _, cat, recs, rel, _ = _case(seed)
    big = 10 * len(cat) + 7
    uniq = list(dict.fromkeys(recs))
    hits = sum(i in rel for i in uniq)
    assert M.recall_at_k(recs, rel, big) == (hits / len(rel) if rel else 0.0)
    assert M.precision_at_k(recs, rel, big) == pytest.approx(hits / big)  # short lists are penalised, not padded
    for f in BOUNDED:
        assert 0.0 <= f(recs, rel, big) <= 1.0 + 1e-12


def test_degenerate_inputs():
    for f in BOUNDED:
        assert f([], {1}, 5) == 0.0
        assert f([1, 2], set(), 5) == 0.0
        assert f([1, 2], {1}, 0) == 0.0
        assert f([], set(), 0) == 0.0


def test_duplicates_in_recs_do_not_inflate():
    assert M.recall_at_k([1, 1, 1, 1], {1, 2}, 4) == 0.5
    assert M.precision_at_k([1, 1, 1, 1], {1, 2}, 4) == 0.25
    assert M.ndcg_at_k([1, 1, 1], {1}, 3) == 1.0
    assert M.map_at_k([1, 1, 1], {1}, 3) == 1.0


@pytest.mark.parametrize("seed", range(40))
def test_coverage_and_novelty_ranges(seed):
    rng = random.Random(seed)
    n_cat = rng.randint(1, 20)
    lists = [[rng.randint(1, n_cat) for _ in range(rng.randint(0, 6))] for _ in range(rng.randint(0, 8))]
    assert 0.0 <= M.item_coverage(lists, n_cat) <= 1.0
    n_users = rng.randint(1, 10)
    counts = {i: rng.randint(1, n_users) for i in range(1, n_cat + 1)}
    assert M.novelty(lists, counts, n_users) >= 0.0
    assert M.item_coverage([], 0) == 0.0 and M.novelty([], {}, 1) == 0.0


@pytest.mark.parametrize("seed", range(60))
def test_evaluate_rows_are_bounded(seed):
    ratings, movies, _ = rand_dataset(seed)
    train, test = leave_last_out(ratings)
    for k in (1, 3, 50):
        for row in evaluate([PopularityRecommender(), RandomRecommender(seed)], train, test, movies, k=k, threshold=3.0):
            for key, v in row.items():
                if key in ("model", "users"):
                    continue
                assert v >= 0.0 and not math.isnan(v), (key, v)
                if key != "novelty":
                    assert v <= 1.0 + 1e-12, (key, v)


def test_evaluate_threshold_boundary_is_inclusive():
    from mlab.contracts import Movie, Rating
    movies = [Movie(i, f"M{i}", None, ()) for i in (1, 2, 3)]
    train = [Rating(1, 1, 5.0, 1), Rating(2, 1, 5.0, 1), Rating(2, 2, 5.0, 2)]
    for value, users in ((4.0, 1), (3.99, 0), (4.5, 1)):
        test = [Rating(1, 3, value, 9)]
        row = evaluate([PopularityRecommender()], train, test, movies, k=3, threshold=4.0)[0]
        assert row["users"] == users, value
