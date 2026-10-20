# Recommender notes

Code: `mlab/recommenders/`. All classes implement `mlab.contracts.Recommender` through `BaseRecommender`.
Hyperparameters were not tuned and **all numbers below are single runs with no confidence intervals or significance tests**; they are
not evidence that any model is better than another. See "One run on real data" at the end.

## Shared behaviour
- Catalogue = movies in `movies` plus any rated item. Duplicate (user, item) ratings: the newest by `ts` wins.
- Ranking = sort by (score desc, train popularity desc, item id asc). Fully deterministic; only ALS uses randomness (`seed`).
- `exclude` is removed after ranking, so it can never leak into the output. `k <= 0` gives `[]`; `k` above the catalogue gives all non-excluded items.
- Cold start: a user absent from `train` has no scores, so the result is pure popularity (number of train ratings).
- Items nobody rated: collaborative models score them `-inf` (they rank last, by id); the genre model can still rank them.
- Preference weight `w_ui = r_ui - mean_u`, with one rule on top: **a rating below 3.5 is never a positive signal** (`POSITIVE = 3.5` in
  `mlab/recommenders/base.py`; low ratings get `min(w, 0)`). A user whose ratings are all equal (including exactly one rating) has no contrast, so
  `w_ui = +1` if the rating is >= 3.5 and `-1` otherwise. Before this rule a user who rated three horror films 1 star got other horror films as
  their top recommendations (all-equal ratings counted as +1; a 2 above a mean of 1.33 counted as liked). The 3.5 cut-off is a plain choice for
  a 0.5-5 scale, not tuned. Item-kNN and the genre profile (and so the hybrid) use these weights; implicit ALS uses `min_rating` (below).

## Item-kNN (`ItemKNN`, shrink=10, neighbours=50)
`sim(i,j) = cos(r_.i, r_.j) * n_ij / (n_ij + shrink)` on raw rating columns; `n_ij` = number of co-raters. Shrinkage pulls
similarities backed by few co-raters toward 0. Each item keeps its `neighbours` highest similarities. Score `s(i|u) = sum_j sim(i,j) w_uj`
(unnormalised sum, usual for top-N). Memory: dense float32 items x items (~0.4 GB matrix; peak process RSS about 1.07 GB measured on the ml-latest-small fit, `resource.getrusage` maxrss, fit takes about 2 s). Scoring multiplies that float32 matrix by a float32 user vector; with a float64 vector numpy upcast the whole matrix on every `recommend()` call, which made a full comparison run take about 21 min.

## ALS (`ALS`, factors=32, reg=0.1, iters=15)
- Explicit: minimise `sum_obs (r - mu - p_u.q_i)^2 + reg (n_u |p_u|^2 + n_i |q_i|^2)` (ALS-WR); each half-step solves a `factors x factors` ridge system per row. Rank by predicted rating.
- Implicit (Hu, Koren, Volinsky): preference 1 for every rating `>= min_rating`, confidence `1 + alpha` (alpha=20), `A = Y'Y + alpha Y_u'Y_u + reg I`, `b = (1+alpha) sum Y_u`. Rank by `p_u.q_i`. The default `min_rating` is 3.5 (same rule as above; `min_rating=0` would treat 1-star ratings as interactions); `compare_recommenders.py` and the hybrid use `min_rating=4.0`. Explicit ALS predicts the rating itself, so a low rating already lowers the predicted score.
- Init `N(0, 0.1)` from `default_rng(seed)`; unrated item factors stay 0.

## Genre profile (`GenreProfile`)
Item vector = genre multi-hot times `idf_g = ln((1+N)/(1+df_g)) + 1`, L2-normalised. User profile = `sum_i w_ui x_i`; score = cosine. Zero profile falls back to popularity.

## Hybrid (`Hybrid`)
Weighted reciprocal-rank fusion of component rankings: `score(i) = sum_c w_c / (60 + rank_c(i))`. Default: item-kNN 1.0, implicit ALS (`min_rating=4.0`, the same configuration `compare_recommenders.py` evaluates) 1.0, genre profile 0.5.

## Hyperparameters
Chosen a priori from common defaults. **They are not tuned on MovieLens**; tuning needs a validation split separate from the test split.

## One run on real data (MovieLens ml-latest-small, not Amazon/Prime)
Command: `python3 scripts/compare_recommenders.py` (after `sh scripts/get_data.sh`), Python 3.14.8, about 50 s wall time. Re-run after two changes: ratings below 3.5 are no longer a positive signal, and popularity (the baseline and every model's tie-break/cold-start order) now counts only ratings >= 3.5. Versus the earlier run, popularity moved (leave-last-out recall 0.0634 to 0.0551), the genre profile moved (0.0083 to 0.0110), the other rows changed only in the last digits of coverage/novelty. Output, verbatim
(columns beyond recall@10 omitted here; split definitions and the leave-last-out caveats are in `RESULTS-baselines.md`):

    global-time (80/20), 116 users evaluated      leave-last-out, 363 users evaluated
    model          recall@10  coverage  novelty    recall@10  coverage  novelty
    random            0.0009    0.1114   7.5737       0.0000    0.3091   7.4674
    popularity        0.0617    0.0076   1.3091       0.0551    0.0100   1.4386
    item-knn          0.0629    0.0209   1.6429       0.0992    0.0700   2.5406
    als-explicit      0.0551    0.0210   2.4677       0.0083    0.1089   6.4553
    als-implicit      0.0593    0.0216   1.6411       0.0882    0.0714   2.5660
    genre-profile     0.0577    0.0260   2.2454       0.0110    0.1695   5.3067
    hybrid-rrf        0.0605    0.0219   1.6471       0.1240    0.0713   2.5593

How to read it (and what not to read into it):
- **Explicit ALS and the genre profile score near random under leave-last-out** (recall 0.0083 = 3 of 363 users for explicit ALS and 0.0110 = 4 of 363 for the genre profile, versus 0.0000 for random and
  0.0551 for popularity). Their coverage (0.11, 0.17) and novelty (6.46, 5.31, close to random's 7.47) say they mostly recommend obscure items,
  which is consistent with the explanation that predicted-rating and genre-cosine scores favour rarely rated films with few, high ratings or a niche genre mix, while
  the held-out items are mostly ones other people also rated. I have not run an ablation, so that explanation is a hypothesis, not a finding.
  Under the global-time split the same models land close to popularity (0.055, 0.058), so the gap depends on the protocol.
- Under global-time only 116 users are evaluated and the six non-random models span 0.055 to 0.063 recall; with that sample the ordering is noise.
- Under leave-last-out, one test item per user: a binomial standard error is about 0.013 to 0.017 at these recall values (95% roughly +-0.03), so the intervals
  of popularity, item-knn, implicit ALS and the hybrid overlap in pairs; no paired test was run. Read the table as "these run end to end and give plausible values", not as a ranking.
- Popularity gets future information under leave-last-out (see `RESULTS-baselines.md`), which flatters the popularity row.
- ItemKNN, implicit ALS and Hybrid use hyperparameters picked a priori, not tuned.
