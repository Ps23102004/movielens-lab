# Unseen data: MovieLens 100K (1998, 943 users, 1,682 films)
Nothing was tuned on this dataset: same code and hyperparameters as on ml-latest-small. Data from files.grouplens.org (not committed).
Reproduce: `curl -fsSLO https://files.grouplens.org/datasets/movielens/ml-100k.zip` into `data/`, unzip, then
`python3 scripts/convert_ml100k.py data/ml-100k data/ml-100k-csv`,
`python3 scripts/compare_recommenders.py --data data/ml-100k-csv` (full table: `docs/UNSEEN-ML100K-recommenders.txt`),
`PYTHONPATH=. python3 scripts/eval_unseen_search.py data/ml-100k-csv` (output: `docs/UNSEEN-ML100K-search.txt`).

## Recommenders, recall@10 (single run, no confidence intervals)
| split | users | popularity | item-kNN | ALS implicit | hybrid | ALS explicit | genre profile |
|---|---|---|---|---|---|---|---|
| global-time 80/20 | 290 | 0.085 | 0.077 | 0.085 | 0.083 | 0.067 | 0.065 |
| leave-last-out | 459 | 0.061 | 0.083 | 0.109 | 0.100 | 0.011 | 0.039 |

Same pattern as on ml-latest-small: on the leakage-free global-time split nothing beats popularity; on leave-last-out (which lets other users' later ratings into training) the collaborative models do better. With 290-459 users and no intervals, treat differences under about 0.02 as noise.

## Search on an unseen catalogue
- Title self-retrieval (title without year as the query): hit@10 1677/1682 = 0.997. Misses are short titles made of words the parser treats as filters ("Kids", "War, The", "Show, The").
- Filter compliance on 12 genre/decade queries: every returned film satisfies the parsed filter (worst 1.00).
- Found and fixed on this data: MovieLens 100K spells the genre "Children's", which matched nothing ("children animation" returned 0 results). `gkey` now maps it; tests in `tests/test_genre_keys.py`.
- Not measured: relevance for vague or mood queries (no labels exist for this catalogue).
