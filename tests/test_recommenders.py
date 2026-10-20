import numpy as np
import pytest

from mlab.contracts import Movie, Rating
from mlab.recommenders import ALS, GenreProfile, Hybrid, ItemKNN
from tests.tiny_loader import load_tiny

# Hand-counted ratings >= 3.5 per item in the tiny fixture: 2:3 1:2 4:2 3:1 6:1 7:1 8:1 5:0 (item 1 has 6 ratings, but 4 are low);
# ties break by item id.
POP_ORDER = [2, 1, 4, 3, 6, 7, 8, 5]
ALL = [ItemKNN, lambda: ALS(implicit=False, factors=4), lambda: ALS(implicit=True, factors=4), GenreProfile, Hybrid]


@pytest.fixture
def data():
    return load_tiny()


def fitted(make, ratings, movies):
    return make().fit(ratings, movies)


@pytest.mark.parametrize("make", ALL)
def test_excluded_never_returned(make, data):
    rec = fitted(make, *data)
    for user in range(1, 7):
        exclude = {r.item for r in data[0] if r.user == user}
        out = rec.recommend(user, 8, exclude)
        assert not set(out) & exclude
        assert len(out) == len(set(out)) == 8 - len(exclude)


@pytest.mark.parametrize("make", ALL)
def test_deterministic_with_seed(make, data):
    a = fitted(make, *data).recommend(1, 5, set())
    b = fitted(make, *data).recommend(1, 5, set())
    assert a == b


@pytest.mark.parametrize("make", ALL)
def test_cold_start_user_gets_popularity(make, data):
    rec = fitted(make, *data)
    assert rec.recommend(999, 8, set()) == POP_ORDER
    assert rec.recommend(999, 3, {1}) == [2, 4, 3]


@pytest.mark.parametrize("make", ALL)
def test_k_larger_than_catalogue_and_nonpositive_k(make, data):
    rec = fitted(make, *data)
    out = rec.recommend(1, 1000, set())
    assert sorted(out) == list(range(1, 9))
    assert rec.recommend(1, 0, set()) == []
    assert rec.recommend(1, 3, set(range(1, 9))) == []


@pytest.mark.parametrize("make", ALL)
def test_user_with_one_rating(make, data):
    ratings, movies = data
    rec = fitted(make, ratings + [Rating(99, 3, 5.0, 2000)], movies)
    out = rec.recommend(99, 7, {3})
    assert 3 not in out and len(out) == 7


def test_one_rating_user_content_follows_genre(data):
    ratings, movies = data
    rec = GenreProfile().fit(ratings + [Rating(99, 3, 5.0, 2000)], movies)  # Alien: Horror|Sci-Fi
    assert rec.recommend(99, 1, {3}) == [5]  # The Matrix shares Sci-Fi; nothing else does


@pytest.mark.parametrize("make", ALL)
def test_item_nobody_rated(make, data):
    ratings, movies = data
    movies = movies + [Movie(9, "Ghost (2020)", 2020, ("Drama",))]
    rec = fitted(make, ratings, movies)
    out = rec.recommend(1, 20, set())
    assert sorted(out) == list(range(1, 10))
    if not isinstance(rec, GenreProfile | Hybrid):
        assert out[-1] == 9  # collaborative signal cannot place it above rated items


def test_rated_item_missing_from_movies_is_kept(data):
    ratings, movies = data
    rec = GenreProfile().fit(ratings + [Rating(1, 50, 5.0, 3000)], movies)
    assert 50 in rec.recommend(2, 20, set())


def test_content_ranks_by_genre_taste(data):
    # User 1 likes Toy Story/Nemo/Shrek (Romance via Shrek), hates Heat/Matrix/Se7en: Casablanca before Alien.
    assert GenreProfile().fit(*data).recommend(1, 2, {1, 2, 4, 5, 7, 8}) == [6, 3]


def test_knn_scores_follow_co_rating(data):
    # Users 2 and 3 love Heat (2) and dislike Toy Story (1); user 5 likes Heat too. For a new user who only
    # loved Heat, item-kNN should place Heat's co-liked neighbours above Toy Story.
    ratings, movies = data
    knn = ItemKNN(shrink=0.0, neighbours=50).fit(ratings + [Rating(99, 2, 5.0, 2000)], movies)
    s = knn._scores(knn.uidx[99])
    assert s[knn.iidx[2]] == 0.0  # self-similarity removed
    assert s[knn.iidx[6]] > s[knn.iidx[1]]  # Casablanca (liked by Heat fans 5) vs Toy Story (disliked by Heat fans)


def test_als_explicit_fits_train_better_than_mean(data):
    ratings, movies = data
    rec = ALS(implicit=False, factors=4, reg=0.01, iters=30).fit(ratings, movies)
    pred = np.array([rec.Q[rec.iidx[r.item]] @ rec.P[rec.uidx[r.user]] + rec.mu for r in ratings])
    y = np.array([r.value for r in ratings])
    assert np.sqrt(np.mean((pred - y) ** 2)) < 0.5 * y.std()


def test_als_seed_changes_factors_not_validity(data):
    a = ALS(factors=4, seed=1).fit(*data)
    b = ALS(factors=4, seed=2).fit(*data)
    assert not np.allclose(a.Q, b.Q)


def test_duplicate_rating_keeps_latest(data):
    ratings, movies = data
    rec = ItemKNN().fit(ratings + [Rating(1, 1, 1.0, 9999)], movies)
    assert rec.R[rec.uidx[1], rec.iidx[1]] == 1.0


def test_knn_zero_shrink_has_no_nan(data):
    assert not np.isnan(ItemKNN(shrink=0.0).fit(*data).S).any()


def test_hybrid_default_als_matches_compare_script_config():
    als = [r for r, _ in Hybrid().components if isinstance(r, ALS)]
    assert len(als) == 1 and als[0].implicit and als[0].min_rating == 4.0


def test_knn_scores_without_upcasting_similarity_matrix(data):
    rec = ItemKNN().fit(*data)
    seen = []

    class Spy(np.ndarray):  # records the dtype S is multiplied with
        def __matmul__(self, other):
            seen.append(other.dtype)
            return super().__matmul__(other)

    exact = rec.S.astype(np.float64)
    rec.S = rec.S.view(Spy)
    for user in range(1, 7):
        row = rec.users.index(user)
        got = rec._scores(row)
        want = rec._mask_unrated(exact @ rec.W[row].toarray().ravel())
        assert got.dtype == np.float64 and np.allclose(got, want, atol=1e-5, equal_nan=True)
    assert seen and set(seen) == {np.dtype(np.float32)}


# ---- low ratings are not a positive signal ----------------------------------------------------------------------------
def _dislike_scenario():
    """Fans like every horror film and every comedy; the target user gave three horror films 1 star and nothing else.
    Comedies are the popular ones, so a model that learns nothing from the target falls back to comedies."""
    movies = [Movie(i, f"Horror {i} (1990)", 1990, ("Horror",)) for i in range(1, 6)]
    movies += [Movie(i, f"Comedy {i} (1990)", 1990, ("Comedy",)) for i in range(6, 11)]
    ratings, ts = [], 0
    for u in range(10, 18):  # horror fans, who also rate comedies
        for i in range(1, 11):
            ts += 1
            ratings.append(Rating(u, i, 5.0 if i <= 5 else 4.0, ts))
    for u in range(20, 26):  # extra comedy raters make comedies more popular than horror
        for i in range(6, 11):
            ts += 1
            ratings.append(Rating(u, i, 4.0, ts))
    for i in (1, 2, 3):
        ts += 1
        ratings.append(Rating(99, i, 1.0, ts))
    return ratings, movies


@pytest.mark.parametrize("make", [ItemKNN, lambda: ALS(implicit=False, factors=4), lambda: ALS(implicit=True, factors=4), GenreProfile,
                                  Hybrid], ids=["item-knn", "als-explicit", "als-implicit", "genre-profile", "hybrid"])
def test_one_star_ratings_do_not_pull_in_the_same_genre(make):
    ratings, movies = _dislike_scenario()
    top = make().fit(ratings, movies).recommend(99, 3, {1, 2, 3})
    assert top and not set(top) & {4, 5}, top  # the unseen horror films must not lead; comedies do


@pytest.mark.parametrize("make", [ItemKNN, GenreProfile], ids=["item-knn", "genre-profile"])
def test_four_star_ratings_still_pull_in_the_same_genre(make):
    ratings, movies = _dislike_scenario()
    ratings = [Rating(r.user, r.item, 4.5, r.ts) if r.user == 99 else r for r in ratings]
    assert set(make().fit(ratings, movies).recommend(99, 2, {1, 2, 3})) == {4, 5}  # control: the same user liking them flips it


def test_mixed_user_low_rating_above_own_mean_is_not_positive():
    ratings, movies = _dislike_scenario()
    ratings = [r for r in ratings if r.user != 99] + [Rating(99, 1, 1.0, 900), Rating(99, 2, 1.0, 901), Rating(99, 3, 2.0, 902)]
    rec = ItemKNN().fit(ratings, movies)
    row = rec.uidx[99]
    w = rec.W[row].toarray().ravel()
    assert (w[[rec.iidx[1], rec.iidx[2], rec.iidx[3]]] <= 0).all()  # 2 stars is above the mean of 1.33 but still not "liked"


def test_all_equal_ratings_are_plus_one_when_high_and_minus_one_when_low():
    ratings, movies = _dislike_scenario()
    rec = ItemKNN().fit(ratings, movies)
    w = rec.W[rec.uidx[99]].toarray().ravel()
    assert [w[rec.iidx[i]] for i in (1, 2, 3)] == [-1.0, -1.0, -1.0]  # 1 star, no contrast: a dislike, not "no signal" and not a like
    fan = rec.W[rec.uidx[25]].toarray().ravel()  # six comedy raters who gave 4.0 everywhere
    assert [fan[rec.iidx[i]] for i in range(6, 11)] == [1.0] * 5


def test_popularity_counts_only_positive_ratings_everywhere():
    """Item 1: five 1-star ratings; item 2: two 5-star ratings. Learned recommenders (cold-start fallback) and the baseline agree."""
    from mlab.baselines import PopularityRecommender
    movies = [Movie(1, "Hated (2000)", 2000, ("Drama",)), Movie(2, "Liked (2000)", 2000, ("Drama",)), Movie(3, "Unseen (2000)", 2000, ("Drama",))]
    ratings = [Rating(u, 1, 1.0, u) for u in range(1, 6)] + [Rating(u, 2, 5.0, 10 + u) for u in (1, 2)]
    assert PopularityRecommender().fit(ratings, movies).recommend(99, 3, set())[:2] == [2, 1]  # hated item still listed, last
    assert ItemKNN().fit(ratings, movies).recommend(99, 3, set())[0] == 2
    assert GenreProfile().fit(ratings, movies).recommend(99, 3, set())[0] == 2


def test_items_rated_only_low_are_still_ranked_not_dropped():
    from mlab.baselines import PopularityRecommender
    movies = [Movie(i, f"M{i} (2000)", 2000, ("Drama",)) for i in (1, 2)]
    ratings = [Rating(1, 1, 5.0, 1), Rating(1, 2, 1.0, 2)]
    assert PopularityRecommender().fit(ratings, movies).recommend(9, 5, set()) == [1, 2]
