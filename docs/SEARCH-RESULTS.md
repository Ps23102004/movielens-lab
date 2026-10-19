# Smart search results (MovieLens ml-latest-small, 9,742 movies)

Not Amazon/Prime data. These numbers say how well the search code finds movies *I labelled* as relevant on MovieLens titles, genres and tags. They are not evidence about Prime search.

## Reproduce

```sh
sh scripts/get_data.sh                      # data/ is gitignored, never committed
ollama pull qwen3-embedding:0.6b            # local only; no cloud calls
python3 scripts/eval_search.py              # first run embeds 9.7k docs: about 6 min on the author's Mac, then cached in data/emb_cache
python3 -m pytest -q                        # 33 offline tests, no data/Ollama needed
```
If Ollama is down the dense and fused rows print `n/a` instead of numbers.

## Systems

| name | what |
|---|---|
| title-substring | movies whose title contains the whole query, most-rated first (naive baseline) |
| bm25-noparse | BM25 over title+genres+tags, query used as raw words (no filters, no synonyms) |
| bm25 | same BM25 + query parser (genre/decade/before/after filters, synonyms like scary=Horror, animated family=Animation AND Children), ties broken by rating count |
| dense | `qwen3-embedding:0.6b` cosine over "title. genres. tags" text, same parser filters applied |
| fused | reciprocal rank fusion (k=60) of bm25 + dense; for pure-filter queries (no residual words) BM25 only |

Metrics at k=10: Recall@10 = hits in top 10 / min(#relevant, 10); MRR = 1/rank of first relevant in top 10 (0 if none). Mean over 37 queries.

## Results (committed run: `data_eval/run2.txt`)

```
system             Recall@10     MRR       describe      filter        mood         tag       title
title-substring        0.180   0.189      0.00/0.00   0.00/0.00   0.00/0.00   0.00/0.00   0.95/1.00
bm25-noparse           0.247   0.358      0.10/0.25   0.02/0.11   0.10/0.42   0.37/0.61   0.88/0.73
bm25                   0.389   0.601      0.12/0.31   0.49/0.80   0.14/0.70   0.37/0.61   0.88/0.73
dense                  0.305   0.388      0.30/0.33   0.04/0.04   0.10/0.29   0.22/0.48   0.88/1.00
fused                  0.427   0.620      0.22/0.38   0.49/0.80   0.18/0.64   0.37/0.67   0.88/0.74
kinds (per-kind cells are Recall/MRR): describe=12 filter=10 mood=5 tag=3 title=7 queries
```

### What happened, including the change I made after seeing results
- Run 1 (`data_eval/run1.txt`, fused = plain RRF of both lists): fused Recall@10 0.362 / MRR 0.561, *worse* than BM25 (0.389 / 0.601). Cause: on pure-filter queries ("sci-fi 90s") dense ranks the filtered set by embedding similarity to the words "sci-fi 90s", which prefers obscure films, while BM25's popularity tie-break surfaces well-known ones. Dense filter Recall was 0.04 vs BM25 0.49.
- Fix (run 2): fused skips dense when the parsed query has no residual words. This was chosen after looking at run 1 on the same 37 queries, so the fused 0.427 is **not a clean held-out number**; it is tuned to this set in one respect. The a-priori reason (no text left to embed) is the only justification I have.
- The filter queries' strong BM25 score comes largely from the popularity prior, not from understanding. Labels were written by someone who names well-known films first, so popularity-ordered systems are favoured by construction.
- Real wins that look robust: parser vs no parser (bm25 0.389 vs bm25-noparse 0.247; filter queries 0.49 vs 0.02), and dense being the best system on natural-language descriptions ("describe": 0.30 vs BM25 0.12) with fusion in between at 0.22.
- Dense is weak on "mood" and "tag" queries and no better than BM25 on titles for Recall; MRR on titles is best for dense alone (1.00 vs 0.74), probably because 7 queries are too few to say more.

## Honest limits
- 37 queries, one labeller (me), written from my own knowledge of films and then checked only for existing in the catalogue. Per-kind cells have 3 to 12 queries; differences of a few hundredths are noise.
- Relevant sets are short hand-picked lists (5 to 10 titles), not exhaustive. A correct but unlabelled film counts as a miss, so absolute Recall is underestimated, especially for filter queries (e.g. dozens of valid pre-1970 war films exist; I listed 10).
- Popularity for tie-breaking comes from rating counts over *all* ratings in the dataset; fine for a search eval (no train/test split is involved) but the labels favour popular films.
- Personalised re-rank (liked-genres profile) is implemented and unit-tested for reordering behaviour only; it has **no quality evaluation**.
- Dense numbers depend on the specific local model and doc text template; not tuned, single configuration, no seeds involved (deterministic apart from model build).
- Parser is rule-based English only; "late 90s" is read as the whole 90s, "2001" as plain text not a year filter, hard genre filter means "scary comedy" requires both Horror and Comedy.
- MovieLens tags are sparse (3.6k tags over 9.7k movies); mood queries for movies without tags have only title/genre text to match.
