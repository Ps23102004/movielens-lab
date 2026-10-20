"""Search checks on a catalogue the parser/BM25 were never tuned on (default: MovieLens 100K, converted).
1) title self-retrieval: query = the title without its year, hit@10 = the film is in the top 10;
2) filter compliance: for genre/decade queries, the share of returned films that satisfy the parsed filter (must be 1.0).
No hand labels, so no labeller bias; it measures lookup and filter correctness, not relevance for vague queries.
Usage: python3 scripts/eval_unseen_search.py data/ml-100k-csv"""
import re
import sys

from mlab.data import load
from mlab.search.bm25 import Bm25Searcher
from mlab.search.query import parse
from mlab.search.text import gkey


def main(d="data/ml-100k-csv"):
    _, movies, tags = load(d)
    s = Bm25Searcher()
    s.index(movies, tags)
    by = {m.item: m for m in movies}
    hits = 0
    misses = []
    for m in movies:
        q = re.sub(r"\s*\(\d{4}\)\s*$", "", m.title)
        q = re.sub(r",\s*(The|A|An)$", "", q)
        top = s.search(q, 10)
        if m.item in top:
            hits += 1
        else:
            misses.append(m.title)
    print(f"title self-retrieval hit@10: {hits}/{len(movies)} = {hits/len(movies):.4f}")
    print("first misses:", misses[:8])
    queries = ["comedy 90s", "action 1980s", "horror", "children animation", "drama 1970s", "sci-fi 90s", "romance comedy",
               "documentary", "war 1960s", "western", "thriller 1990s", "musical"]
    worst = 1.0
    for q in queries:
        p = parse(q)
        top = s.search(q, 10)
        ok = 0
        for i in top:
            m = by[i]
            have = {gkey(g) for g in m.genres}
            g_ok = all(g in have for g in p.genres)
            y_ok = (p.year_min is None or (m.year is not None and m.year >= p.year_min)) and \
                   (p.year_max is None or (m.year is not None and m.year <= p.year_max))
            ok += g_ok and y_ok
        share = ok / len(top) if top else 1.0
        worst = min(worst, share)
        print(f"{q!r}: {len(top)} results, filter compliance {share:.2f}")
    print(f"worst filter compliance: {worst:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
