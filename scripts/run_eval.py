"""Results table for recommenders under both splits.  python3 scripts/run_eval.py [--data DIR] [--k 10]
Add models by appending to MODELS (factories returning Recommender objects)."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mlab.baselines import PopularityRecommender, RandomRecommender  # noqa: E402
from mlab.data import load  # noqa: E402
from mlab.evaluate import evaluate, format_table  # noqa: E402
from mlab.split import global_time_split, leave_last_out  # noqa: E402

DEFAULT_DATA = str(ROOT / "data" / "ml-latest-small")  # not cwd-relative: works from any directory
MODELS = [lambda: RandomRecommender(seed=0), PopularityRecommender]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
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
