# Plan (planner session). Roles, branches, definition of done

Rules for every session: honest numbers only (no claim without a committed run), no data committed, no pushes to any remote,
each feature on its own branch in its own worktree, commits small, report what was NOT verified. Never edit `mlab/contracts.py`;
add modules. Tests must be offline and use `tests/fixtures/tiny` or tmp files, except `scripts/` that need `data/`.

| Branch | Role | Deliverable |
|---|---|---|
| feature/data-eval | implementer A | `mlab/data.py` (load csv from a dir, return Rating/Movie/tags), `mlab/split.py` (global-time split and per-user leave-last-out; NO future leakage), `mlab/metrics.py` (Recall@k, Precision@k, NDCG@k, MAP@k, hit rate, item coverage, novelty), `mlab/evaluate.py` + `scripts/run_eval.py` printing a results table, baselines `random` and `popularity` implementing Recommender. Hand-computed metric tests. |
| feature/recommender | implementer B | Recommenders implementing `Recommender`: item-kNN (cosine, shrinkage), implicit/explicit matrix factorization (ALS, numpy), content/genre profile, and a simple hybrid. Cold-start fallback to popularity. Never returns excluded items. Tests on tiny fixture. |
| feature/smart-search | implementer C | Searchers implementing `Searcher`: BM25 over title+genres+tags, query parsing for year/genre filters ("sci-fi 90s", "animated family"), optional dense retrieval through local Ollama `qwen3-embedding:0.6b` (cache embeddings; must degrade gracefully when Ollama is down), reciprocal-rank fusion, optional personalised re-rank using a user's liked genres. A small hand-labelled query set (`data_eval/queries.json`, 30+ queries written by you from titles/genres, not copied) and Recall@10/MRR eval. |

After the implementers finish: reviewer session (independent, different model, reads diffs, tries to break them), tester session (leakage tests, property tests, mutation checks like the Focus Auditor repo's `scripts/mutation_check.py`), fixer session (fixes only confirmed findings). Integration branch `integration` merges reviewed branches; the planner decides. Final report: results table with baselines, confidence notes, limits.

Done = tests green, `scripts/run_eval.py` reproduces the table from a fresh `scripts/get_data.sh`, README says what is and is not claimed (MovieLens is not Amazon; ratings are explicit, Prime signals differ).
