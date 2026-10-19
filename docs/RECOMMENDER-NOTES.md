# Recommender notes

Code: `mlab/recommenders/`. All classes implement `mlab.contracts.Recommender` through `BaseRecommender`.
**No accuracy numbers are in this file: none were run.** Run `scripts/compare_recommenders.py` after `feature/data-eval` is merged.

## Shared behaviour
- Catalogue = movies in `movies` plus any rated item. Duplicate (user, item) ratings: the newest by `ts` wins.
- Ranking = sort by (score desc, train popularity desc, item id asc). Fully deterministic; only ALS uses randomness (`seed`).
- `exclude` is removed after ranking, so it can never leak into the output. `k <= 0` gives `[]`; `k` above the catalogue gives all non-excluded items.
- Cold start: a user absent from `train` has no scores, so the result is pure popularity (number of train ratings).
- Items nobody rated: collaborative models score them `-inf` (they rank last, by id); the genre model can still rank them.
- Preference weight `w_ui = r_ui - mean_u`. A user whose ratings are all equal (including exactly one rating) has no contrast, so `w_ui = 1`.

## Item-kNN (`ItemKNN`, shrink=10, neighbours=50)
`sim(i,j) = cos(r_.i, r_.j) * n_ij / (n_ij + shrink)` on raw rating columns; `n_ij` = number of co-raters. Shrinkage pulls
similarities backed by few co-raters toward 0. Each item keeps its `neighbours` highest similarities. Score `s(i|u) = sum_j sim(i,j) w_uj`
(unnormalised sum, usual for top-N). Memory: dense float32 items x items (~0.4 GB matrix; peak process RSS about 1.8 GB measured on ml-latest-small fit).

## ALS (`ALS`, factors=32, reg=0.1, iters=15)
- Explicit: minimise `sum_obs (r - mu - p_u.q_i)^2 + reg (n_u |p_u|^2 + n_i |q_i|^2)` (ALS-WR); each half-step solves a `factors x factors` ridge system per row. Rank by predicted rating.
- Implicit (Hu, Koren, Volinsky): preference 1 for every rating `>= min_rating`, confidence `1 + alpha` (alpha=20), `A = Y'Y + alpha Y_u'Y_u + reg I`, `b = (1+alpha) sum Y_u`. Rank by `p_u.q_i`. `min_rating=0` treats every rating as an interaction; `compare_recommenders.py` uses `min_rating=4.0`.
- Init `N(0, 0.1)` from `default_rng(seed)`; unrated item factors stay 0.

## Genre profile (`GenreProfile`)
Item vector = genre multi-hot times `idf_g = ln((1+N)/(1+df_g)) + 1`, L2-normalised. User profile = `sum_i w_ui x_i`; score = cosine. Zero profile falls back to popularity.

## Hybrid (`Hybrid`)
Weighted reciprocal-rank fusion of component rankings: `score(i) = sum_c w_c / (60 + rank_c(i))`. Default: item-kNN 1.0, implicit ALS 1.0, genre profile 0.5.

## Hyperparameters
Chosen a priori from common defaults. **They are not tuned on MovieLens**; tuning needs a validation split separate from the test split.
