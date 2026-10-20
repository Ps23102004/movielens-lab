import math
from pathlib import Path

import pytest

from mlab import metrics as M
from mlab.baselines import PopularityRecommender, RandomRecommender
from mlab.contracts import Movie, Rating
from mlab.data import dedupe_latest, load
from mlab.evaluate import evaluate, format_table
from mlab.split import global_time_split, leave_last_out

TINY = Path(__file__).parent / "fixtures" / "tiny"
R = Rating


def test_load_tiny():
    ratings, movies, tags = load(TINY)
    assert len(ratings) == 30 and len(movies) == 8
    assert ratings[0] == R(1, 1, 4.5, 1000)
    assert movies[0] == Movie(1, "Toy Story (1995)", 1995, ("Adventure", "Animation", "Children", "Comedy", "Fantasy"))
    assert tags[1] == ["funny"] and tags[4] == ["pixar"]


# ---- metrics, hand computed. recs=[3,1,2,9], relevant={1,2,5}, k=3 -> top3=[3,1,2], hits at ranks 2 and 3
RECS, REL = [3, 1, 2, 9], {1, 2, 5}


def test_recall_precision_hit():
    assert M.recall_at_k(RECS, REL, 3) == pytest.approx(2 / 3)  # 2 hits / 3 relevant
    assert M.precision_at_k(RECS, REL, 3) == pytest.approx(2 / 3)  # 2 hits / k=3
    assert M.hit_rate(RECS, REL, 3) == 1.0
    assert M.hit_rate(RECS, REL, 1) == 0.0  # rank-1 item 3 is a miss


def test_ndcg():
    # DCG = 1/log2(3) + 1/log2(4) = 0.63093 + 0.5 ; IDCG (3 relevant, k=3) = 1 + 0.63093 + 0.5
    assert M.ndcg_at_k(RECS, REL, 3) == pytest.approx(1.13093 / 2.13093, abs=1e-4)  # 0.5307
    assert M.ndcg_at_k([1, 2, 5], REL, 3) == pytest.approx(1.0)  # perfect ranking


def test_map():
    # AP = (1/2 + 2/3) / min(3,3) = 1.16667/3
    assert M.map_at_k(RECS, REL, 3) == pytest.approx(0.388889, abs=1e-5)


def test_metrics_edge_cases():
    for f in (M.recall_at_k, M.precision_at_k, M.ndcg_at_k, M.map_at_k, M.hit_rate):
        assert f([1, 2], set(), 5) == 0.0  # no relevant items
        assert f([], {1}, 5) == 0.0  # empty recs (cold/empty user)
        assert f([1], {1}, 0) == 0.0  # k=0
    # k larger than list/catalogue: precision still divides by k (short lists penalised): 1 hit / k=10
    assert M.precision_at_k([1, 2], {1}, 10) == pytest.approx(0.1)
    assert M.recall_at_k([1, 2], {1}, 10) == 1.0
    # ndcg ideal with 1 relevant and k=10 is just 1.0 at rank 1
    assert M.ndcg_at_k([7, 1], {1}, 10) == pytest.approx(1 / math.log2(3))


def test_duplicate_recs_collapsed():
    # [1,1,2] -> [1,2]; one relevant item {1}: no double counting
    assert M.recall_at_k([1, 1, 2], {1}, 3) == 1.0
    assert M.precision_at_k([1, 1, 2], {1}, 2) == 0.5
    assert M.map_at_k([1, 1, 2], {1}, 3) == 1.0


def test_coverage_novelty():
    assert M.item_coverage([[1, 2], [2, 3]], 6) == pytest.approx(0.5)  # {1,2,3} / 6
    assert M.item_coverage([], 0) == 0.0
    # n_users=4; item 1 rated by 2 -> 1 bit; item 2 by 1 -> 2 bits; mean over 3 slots = (1+2+2)/3? slots [1,2],[2] -> 1+2+2
    assert M.novelty([[1, 2], [2]], {1: 2, 2: 1}, 4) == pytest.approx(5 / 3)
    assert M.novelty([[9]], {}, 4) == pytest.approx(2.0)  # unseen item floors at 1/4 -> 2 bits
    assert M.novelty([], {}, 4) == 0.0


# ---- splits
def test_global_split_no_future_leakage():
    ratings, _, _ = load(TINY)
    train, test = global_time_split(ratings)
    # 30 ratings, cutoff = row index int(30*0.8)-1 = 23 -> ts 1023: 24 train, 6 test
    assert (len(train), len(test)) == (24, 6)
    assert max(r.ts for r in train) < min(r.ts for r in test)
    assert sorted(train + test, key=lambda r: r.ts) == sorted(ratings, key=lambda r: r.ts)


def test_global_split_ties_never_straddle_cutoff():
    rs = [R(u, 1, 5.0, 100) for u in range(5)] + [R(9, 2, 5.0, 200), R(8, 2, 5.0, 300)]
    train, test = global_time_split(rs, 0.2)
    assert max(r.ts for r in train) < min(r.ts for r in test)


def test_global_split_empty_and_shuffled():
    assert global_time_split([]) == ([], [])
    ratings, _, _ = load(TINY)
    a = global_time_split(ratings)
    b = global_time_split(list(reversed(ratings)))
    assert set(a[0]) == set(b[0]) and set(a[1]) == set(b[1])


def test_leave_last_out():
    ratings, _, _ = load(TINY)
    train, test = leave_last_out(ratings)
    assert len(test) == 6 and len(train) == 24
    for t in test:
        assert all((r.ts, r.item) < (t.ts, t.item) for r in train if r.user == t.user)
    assert {(t.user, t.item) for t in test} == {(1, 8), (2, 7), (3, 7), (4, 8), (5, 8), (6, 7)}


def test_leave_last_out_single_rating_user_and_ties():
    rs = [R(1, 5, 4.0, 10), R(2, 3, 4.0, 50), R(2, 9, 4.0, 50), R(2, 4, 4.0, 40)]
    train, test = leave_last_out(rs)
    assert R(1, 5, 4.0, 10) in train and all(t.user != 1 for t in test)  # lone user stays in train
    assert test == [R(2, 9, 4.0, 50)]  # tie on ts -> highest item id is test
    assert R(2, 3, 4.0, 50) in train


def test_duplicate_ratings_keep_latest_and_do_not_leak():
    rs = [R(1, 1, 2.0, 5), R(1, 1, 5.0, 9), R(1, 2, 3.0, 7)]
    assert dedupe_latest(rs) == [R(1, 1, 5.0, 9), R(1, 2, 3.0, 7)]
    train, test = leave_last_out(rs)
    assert test == [R(1, 1, 5.0, 9)] and train == [R(1, 2, 3.0, 7)]  # item 1 not in both


# ---- baselines
MOVIES = [Movie(i, f"m{i}", None, ()) for i in range(1, 6)]


def test_popularity_order_ties_and_exclude():
    train = [R(1, 3, 5, 1), R(2, 3, 5, 2), R(3, 3, 5, 3), R(1, 2, 5, 4), R(2, 2, 5, 5), R(1, 4, 5, 6), R(2, 5, 5, 7)]
    p = PopularityRecommender().fit(train, MOVIES)  # counts 3:3, 2:2, 4:1, 5:1 (tie -> lower id first)
    assert p.recommend(9, 3, set()) == [3, 2, 4]
    assert p.recommend(9, 3, {3}) == [2, 4, 5]
    assert p.recommend(9, 100, set()) == [3, 2, 4, 5]  # k > known items: no padding


def test_random_seeded_excludes_and_short_catalogue():
    a = RandomRecommender(seed=1).fit([], MOVIES)
    b = RandomRecommender(seed=1).fit([], MOVIES)
    assert a.recommend(7, 3, {1}) == b.recommend(7, 3, {1})
    assert 1 not in a.recommend(7, 4, {1}) and len(set(a.recommend(7, 4, {1}))) == 4
    assert sorted(a.recommend(7, 99, {1})) == [2, 3, 4, 5]  # k > catalogue
    assert a.recommend(7, 5, set(range(1, 6))) == []


# ---- evaluate end to end, hand computed
def test_evaluate_hand_case():
    movies = MOVIES[:3]
    train = [R(1, 1, 5, 1), R(1, 2, 5, 2), R(2, 1, 5, 3), R(2, 3, 5, 4), R(3, 1, 5, 5)]
    test = [R(3, 2, 5.0, 9), R(3, 3, 2.0, 10)]  # item 3 rated 2.0 < threshold: not relevant
    # popularity counts 1:3, 2:1, 3:1 -> order [1,2,3]; only user 3 evaluated, exclude {1} -> recs [2,3]; relevant {2}
    row = evaluate([PopularityRecommender()], train, test, movies, k=2)[0]
    assert row["users"] == 1
    assert row["recall@2"] == 1.0 and row["hit@2"] == 1.0 and row["ndcg@2"] == 1.0 and row["map@2"] == 1.0
    assert row["precision@2"] == 0.5
    assert row["coverage"] == pytest.approx(2 / 3)  # {2,3} of 3 movies
    assert row["novelty"] == pytest.approx(math.log2(3))  # 3 train users; items 2,3 each rated by 1 -> log2(3)


def test_evaluate_skips_users_without_relevant_and_seen_items():
    train = [R(1, 1, 5, 1)]
    test = [R(1, 1, 5.0, 2)]  # already seen in train -> unreachable, user has no relevant items
    row = evaluate([PopularityRecommender()], train, test, MOVIES, k=3)[0]
    assert row["users"] == 0 and row["recall@3"] == 0.0


def test_evaluate_and_table_on_tiny():
    ratings, movies, _ = load(TINY)
    for split in (global_time_split, leave_last_out):
        train, test = split(ratings)
        rows = evaluate([RandomRecommender(0), PopularityRecommender()], train, test, movies, k=3)
        assert [r["model"] for r in rows] == ["random", "popularity"]
        assert all(0 <= r["recall@3"] <= 1 and 0 <= r["coverage"] <= 1 for r in rows)
        assert format_table(rows).count("\n") == 3


def test_split_fraction_must_be_open_interval():
    rs = [Rating(1, i, 4.0, i) for i in range(10)]
    for bad in (0, 1, -0.1, 1.5):
        with pytest.raises(ValueError):
            global_time_split(rs, test_frac=bad)
    assert global_time_split(rs, test_frac=0.5)[1]  # a legal value still works


def test_run_eval_default_data_is_repo_relative_not_cwd_relative():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_eval", Path(__file__).parent.parent / "scripts" / "run_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = Path(mod.DEFAULT_DATA)
    assert d.is_absolute() and d == Path(__file__).parent.parent / "data" / "ml-latest-small"


def _load_script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent.parent / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_loader_treats_no_genres_listed_as_empty(tmp_path):
    (tmp_path / "movies.csv").write_text("movieId,title,genres\n1,Blank (2000),(no genres listed)\n2,Real (2001),Drama|Comedy\n")
    from mlab.data import load_movies
    assert [m.genres for m in load_movies(tmp_path)] == [(), ("Drama", "Comedy")]


def test_eval_search_headline_excludes_title_kind_but_keeps_per_kind(capsys):
    es = _load_script("eval_search")

    class Stub:
        name = "stub"

        def search(self, q, k, user=None):
            return [1] if q == "hit" else []

    qs = [{"q": "hit", "kind": "title", "relevant": ["A"]}, {"q": "miss", "kind": "filter", "relevant": ["A"]}]
    es.report("t", [Stub()], qs, {"A": 1}, 10)
    row = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("stub"))
    cols = row.split()
    assert cols[1:5] == ["0.000", "0.000", "0.500", "0.500"]  # headline = filter only; (all) keeps the title hit
    assert "1.00/1.00" in cols and "0.00/0.00" in cols  # per-kind table keeps both kinds


def test_unseen_search_measure_can_fail():
    us = _load_script("eval_unseen_search")
    movies = [Movie(1, "Batman (1989)", 1989, ("Action",)), Movie(2, "Gigi (1958)", 1958, ("Musical",)),
              Movie(3, "Oklahoma! (1955)", 1955, ("Musical",))]

    class Fixed:
        def __init__(self, out):
            self.out = out

        def search(self, q, k, user=None):
            return self.out

    hard = ("batman 1950s", [], 1950, 1959, "batman", True)  # no such film: the right answer is zero results
    assert us.score_query(Fixed([]), movies, hard) == (0, 0, 0, 1.0)  # zero results are right when nothing matches
    assert us.score_query(Fixed([1]), movies, hard)[3] == 0.0  # a filter-dropping answer fails
    musical = ("musical 1950s", ["Musical"], 1950, 1959, None, False)
    assert us.score_query(Fixed([]), movies, musical) == (2, 0, 0, 0.0)  # zero results when matches exist score 0, not 1.0
    assert us.score_query(Fixed([2, 1]), movies, musical)[3] == 0.5
    assert us.score_query(Fixed([2, 3]), movies, musical)[3] == 1.0
