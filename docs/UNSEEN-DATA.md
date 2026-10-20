# Unseen data: MovieLens 100K (1998, 943 users, 1,682 films)
Same code and hyperparameters as on ml-latest-small; no hyperparameter was tuned on this data. **Not fully held-out, though:** after looking at this data I made one code change, the `Children's` genre alias in `gkey` (see below), and the committed search numbers come from the code after that fix. Later fixes in this repo (title/article matching, filter handling, low-rating handling) were also made after these results were first seen, so treat the numbers as a sanity check on a second catalogue, not as a blind test. Data from files.grouplens.org (not committed).
Reproduce: `curl -fsSLO https://files.grouplens.org/datasets/movielens/ml-100k.zip` into `data/`, unzip, then
`python3 scripts/convert_ml100k.py data/ml-100k data/ml-100k-csv`,
`python3 scripts/compare_recommenders.py --data data/ml-100k-csv` (full table: `docs/UNSEEN-ML100K-recommenders.txt`),
`python3 scripts/eval_unseen_search.py data/ml-100k-csv` (output: `docs/UNSEEN-ML100K-search.txt`).

## Recommenders, recall@10 (single run, no confidence intervals)
Users evaluated: 290 of 943 under global-time 80/20 (only users with relevant test ratings after the cutoff), 459 of 943 under leave-last-out (users with a relevant held-out item).

| split | users | popularity | item-kNN | ALS implicit | hybrid | ALS explicit | genre profile |
|---|---|---|---|---|---|---|---|
| global-time 80/20 | 290 | 0.083 | 0.070 | 0.077 | 0.075 | 0.059 | 0.057 |
| leave-last-out | 459 | 0.057 | 0.083 | 0.109 | 0.098 | 0.011 | 0.039 |

Re-run after the low-rating fix (ratings below 3.5 are not a positive signal) and after popularity was changed to count only ratings >= 3.5; recall values moved by up to 0.008 (item-kNN global-time 0.078 to 0.070, popularity leave-last-out 0.061 to 0.057). Same pattern as on ml-latest-small: on the leakage-free global-time split nothing beats popularity; on leave-last-out (which lets other users' later ratings into training) the collaborative models do better. With 290-459 users and no intervals, treat differences under about 0.02 as noise.

## Search on an unseen catalogue
- **Title self-retrieval** (title without year and without ", The" as the query): hit@10 1679/1682 = 0.998 after the fixes in this branch. The three misses ("Kids", "War, The", "Show, The") are one-word titles that are also genre or stop words; a bare "war" is treated as a genre request on purpose. The earlier run on the same data had five misses (1677/1682): those three plus two multi-word titles, "City of Lost Children, The" and "Awfully Big Adventure, An". Those two were not short titles: their words "children" and "adventure" were read as genre filters because the title was only recognised with its article typed. Title matching now ignores a leading or trailing article, which recovered both.
- **Filter compliance** (`scripts/eval_unseen_search.py`): each of 30 queries has a hand-written expected filter (catalogue genre names, year range, optional title word) that does not use the parser. A query scores the share of returned films inside that set; zero results score 1.0 only if no film satisfies the filter, else 0.0. 10 of the queries are "hard" (the right answer is zero or very few results, e.g. "batman 1950s": there is no 1950s Batman film in this catalogue). Result on the fixed code: all 30 queries score 1.00 (hard queries too; none returned fewer films than exist), see `docs/UNSEEN-ML100K-search.txt`. This is 30 hand-picked queries on one catalogue, not a proof of compliance.
- **The measure can fail**: the previous version of this check checked results against the parser's own output and counted zero results as 1.0, so it could not fail. Run with the new measure against the code before this branch (commit 4d1f595, which retried a failed filter without the filter), it scores mean 0.900 and 0.00 on "batman 1950s", "zombie 1940s" and "star 1960s", each returning 8-10 films that break the filter.
- Found and fixed on this data earlier: MovieLens 100K spells the genre "Children's", which matched nothing ("children animation" returned 0 results). `gkey` now maps it; tests in `tests/test_genre_keys.py`.
- Not measured: relevance for vague or mood queries (no labels exist for this catalogue). The expected filters were written by me from the genre list and year range; a different author might write different ones.
