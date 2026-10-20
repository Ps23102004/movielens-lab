"""Recommender properties over 200 seeded random datasets: exclusion, determinism, cold start, kNN similarity shape."""
import numpy as np
import pytest

from mlab.baselines import PopularityRecommender, RandomRecommender
from mlab.contracts import Movie, Rating
from mlab.recommenders import ALS, GenreProfile, Hybrid, ItemKNN
from tests.randgen import SEEDS, rand_dataset

# factories, so every fit gets fresh state; small ALS/kNN settings keep 200 seeds fast
FACTORIES = {
    "popularity": lambda s: PopularityRecommender(),
    "random": lambda s: RandomRecommender(s),
    "item-knn": lambda s: ItemKNN(shrink=2.0, neighbours=3),
    "als-explicit": lambda s: ALS(factors=4, iters=4, seed=s),
    "als-implicit": lambda s: ALS(implicit=True, factors=4, iters=4, seed=s),
    "genre": lambda s: GenreProfile(),
    "hybrid": lambda s: Hybrid([(ItemKNN(shrink=2.0), 1.0), (ALS(implicit=True, factors=4, iters=4, seed=s), 1.0),
                                (GenreProfile(), 0.5)]),
}
RANKING = [n for n in FACTORIES if n not in ("popularity", "random")]  # BaseRecommender subclasses rank the whole catalogue


def _seen(train):
    out = {}
    for r in train:
        out.setdefault(r.user, set()).add(r.item)
    return out


@pytest.mark.parametrize("name", FACTORIES)
def test_never_returns_seen_items_200_seeds(name):
    for seed in SEEDS:
        train, movies, rng = rand_dataset(seed)
        rec = FACTORIES[name](seed).fit(train, movies)
        catalogue = {m.item for m in movies} | {r.item for r in train}
        seen = _seen(train)
        for u in list(seen) + [9999]:  # 9999 = cold-start user
            ex = set(seen.get(u, set())) | set(rng.sample(sorted(catalogue), rng.randint(0, len(catalogue))))
            ex |= {-5, 777}  # ids outside the catalogue must be harmless
            k = rng.choice([0, 1, 3, 10, 500])
            out = rec.recommend(u, k, ex)
            ctx = (name, seed, u, k)
            assert not set(out) & ex, ctx
            assert len(out) == len(set(out)) <= max(k, 0), ctx
            assert set(out) <= catalogue, ctx
            if name in RANKING:  # these rank every catalogue item, so the list is only short when the catalogue is
                assert len(out) == min(k, len(catalogue - ex)), ctx


@pytest.mark.parametrize("name", FACTORIES)
def test_deterministic_under_fixed_seed(name):
    for seed in range(0, 200, 4):
        train, movies, _ = rand_dataset(seed)
        a = FACTORIES[name](seed).fit(train, movies)
        b = FACTORIES[name](seed).fit(list(reversed(train)) if name in ("popularity",) else train, movies)
        users = sorted({r.user for r in train}) + [9999]
        for u in users:
            assert a.recommend(u, 5, set()) == b.recommend(u, 5, set()), (name, seed, u)
            assert a.recommend(u, 5, set()) == a.recommend(u, 5, set()), (name, seed, u)  # repeat call, same object


@pytest.mark.parametrize("seed", range(30))
def test_random_recommender_independent_of_query_order(seed):
    train, movies, _ = rand_dataset(seed)
    r = RandomRecommender(seed).fit(train, movies)
    users = list(range(1, 8))
    fwd = {u: r.recommend(u, 4, set()) for u in users}
    back = {u: r.recommend(u, 4, set()) for u in reversed(users)}
    assert fwd == back


@pytest.mark.parametrize("name", FACTORIES)
def test_prefix_consistency_and_exclude_filters_full_ranking(name):
    """recommend(k) is a prefix of recommend(big); excluding items = filtering them out of the unexcluded ranking."""
    if name == "random":
        pytest.skip("random samples from the post-exclusion pool, so rankings are not nested")
    for seed in range(0, 200, 3):
        train, movies, rng = rand_dataset(seed)
        rec = FACTORIES[name](seed).fit(train, movies)
        for u in sorted({r.user for r in train})[:3] + [9999]:
            full = rec.recommend(u, 1000, set())
            assert rec.recommend(u, 3, set()) == full[:3]
            ex = set(rng.sample(full, len(full) // 2)) if full else set()
            assert rec.recommend(u, 4, ex) == [i for i in full if i not in ex][:4], (name, seed, u)


@pytest.mark.parametrize("name", FACTORIES)
def test_cold_start_user_and_unseen_item_never_crash(name):
    train = [Rating(1, 1, 5.0, 1), Rating(1, 2, 3.0, 2), Rating(2, 2, 4.0, 3)]
    movies = [Movie(1, "A (1990)", 1990, ("Drama",)), Movie(2, "B (1991)", 1991, ()), Movie(3, "C", None, ("Comedy", "Drama"))]
    rec = FACTORIES[name](0).fit(train, movies)
    for u in (3, 0, -1, 10**12):
        out = rec.recommend(u, 3, set())
        assert isinstance(out, list) and len(out) <= 3
    assert rec.recommend(1, 5, {99, 1}) is not None  # excluded id not in catalogue
    assert rec.recommend(1, 0, set()) == []


@pytest.mark.parametrize("name", [
    pytest.param("popularity", marks=pytest.mark.xfail(strict=True, reason="BUG: PopularityRecommender.recommend(k<0) slices [:k] and "
                                                       "returns all-but-last-|k| items instead of [] (BaseRecommender returns [])")),
    pytest.param("random", marks=pytest.mark.xfail(strict=True, reason="BUG: RandomRecommender.recommend(k<0) raises ValueError "
                                                    "from random.sample (BaseRecommender returns [])")),
    "item-knn", "als-explicit", "als-implicit", "genre", "hybrid"])
def test_negative_k_returns_empty(name):
    train = [Rating(1, i, 4.0, i) for i in (1, 2)] + [Rating(2, i, 4.0, i) for i in (2, 3, 4, 5, 6)]
    movies = [Movie(i, f"M{i}", None, ("Drama",)) for i in range(1, 8)]
    assert FACTORIES[name](0).fit(train, movies).recommend(1, -2, set()) == []


@pytest.mark.parametrize("name", [n for n in FACTORIES if n not in ("popularity", "random")])
def test_train_item_missing_from_movie_catalogue(name):
    train = [Rating(1, 1, 5.0, 1), Rating(1, 42, 4.0, 2), Rating(2, 42, 4.0, 3), Rating(2, 1, 2.0, 4)]
    movies = [Movie(1, "A (1990)", 1990, ("Drama",)), Movie(2, "B (1991)", 1991, ("Comedy",))]
    out = FACTORIES[name](0).fit(train, movies).recommend(1, 10, {1, 42})
    assert out == [2]


@pytest.mark.parametrize("name", FACTORIES)
def test_empty_train_does_not_crash(name):
    movies = [Movie(1, "A (1990)", 1990, ("Drama",)), Movie(2, "B", None, ())]
    rec = FACTORIES[name](0).fit([], movies)
    out = rec.recommend(1, 5, {1})
    assert set(out) <= {2}


@pytest.mark.parametrize("seed", range(60))
def test_knn_similarity_symmetric_zero_diagonal(seed):
    train, movies, _ = rand_dataset(seed)
    knn = ItemKNN(shrink=float(seed % 4), neighbours=10_000).fit(train, movies)  # no truncation -> must be symmetric
    S = knn.S
    assert np.allclose(S, S.T, atol=1e-6)
    assert np.all(np.diag(S) == 0)
    assert np.all(np.abs(S) <= 1 + 1e-6) and np.all(np.isfinite(S))
    # ratings are positive, so cosine is non-negative; unrated items have all-zero rows
    assert np.all(S >= -1e-9)
    assert np.all(S[knn.n_ratings == 0] == 0) and np.all(S[:, knn.n_ratings == 0] == 0)


@pytest.mark.parametrize("seed", range(60))
def test_knn_neighbour_truncation_keeps_diagonal_zero_and_row_cap(seed):
    train, movies, _ = rand_dataset(seed)
    nb = 1 + seed % 3
    S = ItemKNN(shrink=1.0, neighbours=nb).fit(train, movies).S
    assert np.all(np.diag(S) == 0)
    assert np.all((S != 0).sum(axis=1) <= nb)


@pytest.mark.parametrize("seed", range(40))
def test_collaborative_models_never_recommend_unrated_items_before_rated_ones(seed):
    """_mask_unrated sends items nobody rated to -inf, so any rated, unexcluded item must come first."""
    train, movies, _ = rand_dataset(seed)
    if not train:
        return
    for make in (lambda: ItemKNN(), lambda: ALS(factors=4, iters=3, seed=seed), lambda: ALS(implicit=True, factors=4, iters=3, seed=seed)):
        rec = make().fit(train, movies)
        rated = {r.item for r in train}
        u = train[0].user
        out = rec.recommend(u, 1000, set())
        flags = [i in rated for i in out]
        assert flags == sorted(flags, reverse=True), "a never-rated item outranks a rated one"


@pytest.mark.parametrize("seed", range(40))
def test_hybrid_single_component_preserves_component_order(seed):
    """RRF over one component must be a strictly order-preserving transform of that component's ranking."""
    train, movies, _ = rand_dataset(seed)
    if not train:
        return
    knn = ItemKNN(shrink=2.0)
    hyb = Hybrid([(knn, 1.0)]).fit(train, movies)
    for u in sorted({r.user for r in train}):
        assert hyb.recommend(u, 1000, set()) == [int(i) for i in knn.items[knn.ranking(u, set())]], (seed, u)


@pytest.mark.parametrize("seed", range(40))
def test_hybrid_item_ranked_first_by_all_components_ranks_first(seed):
    train, movies, _ = rand_dataset(seed)
    if not train:
        return
    comps = [(ItemKNN(shrink=2.0), 1.0), (ALS(implicit=True, factors=4, iters=3, seed=seed), 1.0), (GenreProfile(), 0.5)]
    hyb = Hybrid(comps).fit(train, movies)
    for u in sorted({r.user for r in train}):
        tops = {int(rec.items[rec.ranking(u, set())[0]]) for rec, _ in comps}
        if len(tops) == 1:
            assert hyb.recommend(u, 1, set()) == [tops.pop()], (seed, u)
