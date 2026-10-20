# movielens-lab

Small, honest recommender + smart-search experiments on public MovieLens data (GroupLens, ml-latest-small, about 100k ratings, 600 users, 9.7k movies).
MovieLens only: this is not Amazon data and there is no comparison with Prime Video search or recommendations; nothing here says anything about Prime.
The point is a reproducible evaluation of simple recommenders and a small search stack on a public dataset. Numbers are single runs on one small dataset, mostly without confidence intervals, and are not evidence that any method beats another.

Splits (details and caveats in `docs/RESULTS-baselines.md`):
- `global_time_split` (earliest 80% of ratings train, the rest test; every train timestamp is strictly earlier than every test timestamp) is the only time-leakage-free protocol here, but it leaves just 116 of 610 users with test ratings, so its numbers are noisy.
- `leave_last_out` (each user's latest rating is the test item) is **not** leakage-free: train still holds other users' ratings made after that user's test rating, so popularity-based signals use future information, and for 94 of 610 users the latest timestamp is tied, so the held-out item is partly arbitrary.

Dataset: https://grouplens.org/datasets/movielens/ (research use, no redistribution): `scripts/get_data.sh` downloads it into `data/` (gitignored). Never commit it.
Run tests: `python3 -m pytest -q`. Python 3.11+, numpy/scipy/pytest only unless a feature branch justifies more in its PR notes.
