# movielens-lab

Small, honest recommender + smart-search experiments on public MovieLens data (GroupLens, ml-latest-small, about 100k ratings, 600 users, 9.7k movies).
Not Amazon data, not Prime. The point is a reproducible, leakage-free evaluation and methods that beat simple baselines by measured margins.

Dataset: https://grouplens.org/datasets/movielens/ (research use, no redistribution): `scripts/get_data.sh` downloads it into `data/` (gitignored). Never commit it.
Run tests: `python3 -m pytest -q`. Python 3.11+, numpy/scipy/pytest only unless a feature branch justifies more in its PR notes.
