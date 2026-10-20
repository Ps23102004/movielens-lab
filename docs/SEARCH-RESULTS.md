# Smart search results (MovieLens ml-latest-small, 9,742 movies)

Not Amazon/Prime data. These numbers say how well the search code finds movies *I labelled* as relevant on MovieLens titles, genres and tags. They are not evidence about Prime search.

## Reproduce

```sh
sh scripts/get_data.sh                      # data/ is gitignored, never committed
ollama pull qwen3-embedding:0.6b            # local only; no cloud calls
python3 scripts/eval_search.py              # main set + free-form set; first run embeds 9.7k docs (about 8.5 min on the author's Mac, then cached in data/emb_cache)
python3 -m pytest -q                        # offline tests (58 in tests/test_search.py), no data/Ollama needed
```
If Ollama is down the dense and fused rows print `n/a` instead of numbers. The committed outputs are `data_eval/run1.txt` and `run2.txt` (before the fixes below, old script format) and `data_eval/run3.txt` (after them, `python3 scripts/eval_search.py`).

## Systems

| name | what |
|---|---|
| title-substring | movies whose title contains the whole query, most-rated first (naive baseline) |
| bm25-noparse | BM25 over title+genres+tags, query used as raw words (no filters, no synonyms) |
| bm25 | same BM25 + query parser (genre/decade/before/after filters, synonyms like scary=Horror, animated family=Animation AND Children), ties broken by rating count |
| dense | `qwen3-embedding:0.6b` cosine over "title. genres. tags" text, same parser filters applied |
| fused | reciprocal rank fusion (k=60) of bm25 + dense; for pure-filter queries (no residual words) BM25 only |

Metrics at k=10: Recall@10 = hits in top 10 / min(#relevant, 10); MRR = 1/rank of first relevant in top 10 (0 if none). Mean over the queries of a set. Headline columns exclude the 7 bare-franchise `title` queries ("toy story"-style, nearly every system gets them); `R(all)`/`MRR(all)` and the per-kind cells keep them.

## Results (`data_eval/run3.txt`, code after the review fixes)

Main set: 37 queries I wrote earlier. Most `filter` and `mood` queries use the parser's own vocabulary (`PHRASES`, `EXPAND`, genre words in `mlab/search/query.py`), so that part of the set measures the parser against a baseline that does not know those words, not how well the system understands users.

```
system             Recall@10     MRR   R(all)  MRR(all)       describe      filter        mood         tag       title
title-substring        0.000   0.000    0.180     0.189      0.00/0.00   0.00/0.00   0.00/0.00   0.00/0.00   0.95/1.00
bm25-noparse           0.100   0.270    0.247     0.358      0.10/0.25   0.02/0.11   0.10/0.42   0.37/0.61   0.88/0.73
bm25                   0.274   0.570    0.389     0.601      0.12/0.31   0.49/0.80   0.14/0.70   0.37/0.61   0.88/0.73
dense                  0.171   0.245    0.305     0.388      0.30/0.33   0.04/0.04   0.10/0.29   0.22/0.48   0.88/1.00
fused                  0.325   0.591    0.430     0.620      0.24/0.38   0.49/0.80   0.18/0.64   0.37/0.67   0.88/0.74
kinds (per-kind cells are Recall/MRR): describe=12 filter=10 mood=5 tag=3 title=7 queries
```

Free-form set (`data_eval/queries_freeform.json`): 10 paraphrases that avoid the parser's vocabulary, e.g. "toys that come alive when nobody is watching", "dinosaurs brought back to life by scientists", "lawyers argue a murder case in front of a jury". I wrote them, and their labels, **before running any system on them**, and did not change them or the code after seeing the numbers. Reported separately because the main set cannot answer "does it work on wording the parser was not built for".

```
system             Recall@10     MRR
title-substring        0.000   0.000
bm25-noparse           0.081   0.225
bm25                   0.049   0.150
dense                  0.293   0.378
fused                  0.292   0.348
```

What this does and does not show:
- Outside the parser's vocabulary the parser contributes nothing: bm25 with the parser is 0.049 vs 0.081 without it (a difference of one or two hits in a list of 10 queries; noise, not a finding that the parser hurts). The "parser vs no parser" gap on the main set (0.389 vs 0.247 over all kinds, filter queries 0.49 vs 0.02) holds **by construction**: those queries were written in the parser's vocabulary. It says the parser does what it was written to do, not that it is a robust win on real user wording.
- On the free-form set dense and fused are both about 0.29 and BM25 is near zero (shared-word overlap between a paraphrase and the title/genre/tag text is low). With 10 queries and one labeller this is a pointer, not a measurement: one more correct title per query moves Recall by roughly 0.1.
- Fused skips dense only for pure-filter queries, and no free-form query has filters, so on that set fused is the untuned reciprocal-rank fusion. It ties dense (0.292 vs 0.293), so I have no evidence on this set that fusion adds anything over dense alone.

### What happened, including the change I made after seeing results
- Run 1 (`data_eval/run1.txt`, fused = plain RRF of both lists): fused Recall@10 0.362 / MRR 0.561 on the main set, *worse* than BM25 (0.389 / 0.601). Cause: on pure-filter queries ("sci-fi 90s") dense ranks the filtered set by embedding similarity to the words "sci-fi 90s", which prefers obscure films, while BM25's popularity tie-break surfaces well-known ones. Dense filter Recall was 0.04 vs BM25 0.49.
- Fix (run 2): fused skips dense when the parsed query has no residual words. This was chosen after looking at run 1 on the same 37 queries, so **the fused 0.427 (0.430 in run 3, all 37 queries) was tuned on the very queries it is reported on and is not a held-out number**; the untuned figure is run 1's 0.362. The a-priori reason (no text left to embed) is the only justification I have. Only the free-form set above is free of that tuning, and there the skip rule is inactive.
- Run 3 differs from run 2 only by the code changes made after review (title-aware parsing, no filter-violating padding, 2-digit decade handling; run 3 also had an unfiltered retry when a filter matched nothing, since removed because it dropped filters). Main-set numbers are unchanged for bm25 and dense; fused moved 0.427 to 0.430 (describe queries 0.22 to 0.24). I did not isolate which change moved it.
- The filter queries' strong BM25 score comes largely from the popularity prior, not from understanding. Labels were written by someone who names well-known films first, so popularity-ordered systems are favoured by construction.
- Dense is weak on "mood" and "tag" queries and no better than BM25 on titles for Recall; MRR on titles is best for dense alone (1.00 vs 0.74), probably because 7 queries are too few to say more.
- Dropping the 7 `title` queries from the headline lowers every system's number (bm25 0.389 to 0.274, fused 0.430 to 0.325), since those near-trivial queries were inflating the average.

## Honest limits
- 37 + 10 queries, one labeller (me), written from my own knowledge of films and then checked only for existing in the catalogue. Per-kind cells have 3 to 12 queries; differences of a few hundredths are noise.
- Relevant sets are short hand-picked lists (5 to 10 titles), not exhaustive. A correct but unlabelled film counts as a miss, so absolute Recall is underestimated, especially for filter queries (e.g. dozens of valid pre-1970 war films exist; I listed 10).
- Popularity for tie-breaking comes from rating counts over *all* ratings in the dataset; fine for a search eval (no train/test split is involved) but the labels favour popular films.
- Personalised re-rank (liked-genres profile) is implemented and unit-tested for reordering behaviour only; it has **no quality evaluation**.
- Dense numbers depend on the specific local model and doc text template; not tuned, single configuration, no seeds involved (deterministic apart from model build).
- Parser is rule-based English only; "late 90s" is read as the whole 90s, "2001" as plain text not a year filter, hard genre filter means "scary comedy" requires both Horror and Comedy. A bare "20s" (also "comedy before the 20s") is ambiguous (1920s or 2020s): the parser ignores it and applies no year filter instead of guessing, so write "1920s". Year handling: decades ("1990s", "90s", "'90s", "the 90s") and ranges ("1990-2000s" = 1990..2009, "80s-90s", "between 1990 and 1995") are alternatives and form a real union of intervals ("50s or 90s" does not admit the 70s, "1990-1992 1994-1996" does not admit 1993); adjacent periods merge ("80s or 90s" = 1980..1999). before/after/since/until/by narrow every interval: "before 1950" and "before the 1950s" both mean up to 1949; "after the 80s" means 1990 on, "since the 80s" means 1980 on; "until"/"by" include the named year or whole decade ("by the 90s" = up to 1999). The bound word is consumed and never searched as a term. Not supported: "late/early 90s" (read as the whole 90s), "mid-90s", "last decade", relative or open-ended phrases other than the bound words above. A multi-word query that spells a catalogue title ("scary movie", "war games", "the kid") is searched as that title instead of a genre request (only when the whole query is a title, with or without its leading/trailing article or a trailing year). A parsed genre/year filter is never dropped: "batman 1950s" returns nothing rather than the 1989 and 1997 films. These fixes were checked on a handful of examples and unit tests, not measured on a query set. BM25 no longer pads a short filtered list with movies that break the filter, so such queries can return fewer than k results.
- MovieLens tags are sparse (3.6k tags over 9.7k movies); mood queries for movies without tags have only title/genre text to match.
