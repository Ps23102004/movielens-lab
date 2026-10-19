"""Compare recommenders under both splits.  python3 scripts/compare_recommenders.py [--data DIR] [--k 10]

Needs feature/data-eval merged (mlab.data, mlab.split, mlab.metrics, mlab.evaluate, mlab.baselines). Written against that
branch's in-progress API (load, global_time_split, leave_last_out, evaluate, format_table, PopularityRecommender,
RandomRecommender); the planner must re-check these names after the merge. Fails clearly if they are absent."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from mlab.baselines import PopularityRecommender, RandomRecommender
    from mlab.data import load
    from mlab.evaluate import evaluate, format_table
    from mlab.split import global_time_split, leave_last_out
except ImportError as e:
    sys.exit(f"compare_recommenders.py needs the feature/data-eval modules (mlab.data/split/metrics/evaluate/baselines): {e}")
from mlab.recommenders import ALS, GenreProfile, Hybrid, ItemKNN

MODELS = [
    lambda: RandomRecommender(seed=0), PopularityRecommender, ItemKNN,
    lambda: ALS(implicit=False), lambda: ALS(implicit=True, min_rating=4.0), GenreProfile, Hybrid,
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ml-latest-small")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=4.0)
    a = ap.parse_args(argv)
    ratings, movies, _ = load(a.data)
    print(f"data={a.data} ratings={len(ratings)} movies={len(movies)} k={a.k} relevant=rating>={a.threshold}")
    for name, split in (("global-time (80/20)", global_time_split), ("leave-last-out", leave_last_out)):
        train, test = split(ratings)
        print(f"\n### {name}: train={len(train)} test={len(test)}\n")
        print(format_table(evaluate([m() for m in MODELS], train, test, movies, a.k, a.threshold)))


if __name__ == "__main__":
    main()
