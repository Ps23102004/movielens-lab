"""Recall@10 / MRR of the search systems on data_eval/queries.json. Needs data/ (scripts/get_data.sh) and, for dense/fused,
a local Ollama with qwen3-embedding:0.6b (otherwise those rows are reported as unavailable, never faked).
Run from repo root:  python3 scripts/eval_search.py [--data data/ml-latest-small] [--queries data_eval/queries.json] [--k 10]"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlab.contracts import Movie  # noqa: E402
from mlab.search import Bm25Searcher, DenseSearcher, HybridSearcher, OllamaEmbedder  # noqa: E402
from mlab.search.text import fold  # noqa: E402


def load(data: Path):
    movies = []
    for r in csv.DictReader(open(data / "movies.csv", encoding="utf-8")):
        m = re.search(r"\((\d{4})\)\s*$", r["title"])
        movies.append(Movie(int(r["movieId"]), r["title"], int(m.group(1)) if m else None, tuple(r["genres"].split("|"))))
    tags: dict[int, list[str]] = {}
    for r in csv.DictReader(open(data / "tags.csv", encoding="utf-8")):
        tags.setdefault(int(r["movieId"]), []).append(r["tag"])
    pop = Counter(int(r["movieId"]) for r in csv.DictReader(open(data / "ratings.csv", encoding="utf-8")))
    return movies, tags, dict(pop)


class SubstringBaseline:
    name = "title-substring"

    def __init__(self, popularity):
        self.pop = popularity

    def index(self, movies, tags):
        self.rows = [(fold(m.title), m.item) for m in movies]
        return self

    def search(self, query, k, user=None):
        q = fold(query).strip()
        hits = [i for t, i in self.rows if q and q in t]
        return sorted(hits, key=lambda i: -self.pop.get(i, 0))[:k]


def score(system, queries, title2id, k):
    rec, rr, per = [], [], []
    for q in queries:
        rel = {title2id[t] for t in q["relevant"]}
        top = system.search(q["q"], k)
        hits = [i in rel for i in top]
        r = sum(hits) / min(len(rel), k)
        m = next((1 / (n + 1) for n, h in enumerate(hits) if h), 0.0)
        rec.append(r), rr.append(m), per.append((q["kind"], r, m))
    return rec, rr, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ml-latest-small")
    ap.add_argument("--queries", default="data_eval/queries.json")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--cache", default="data/emb_cache", help="dense embedding cache dir (inside gitignored data/)")
    a = ap.parse_args()
    movies, tags, pop = load(Path(a.data))
    queries = json.load(open(a.queries, encoding="utf-8"))
    title2id = {m.title: m.item for m in movies}
    missing = [t for q in queries for t in q["relevant"] if t not in title2id]
    if missing:
        sys.exit(f"labels not in catalogue: {missing}")
    emb = OllamaEmbedder()
    systems = [SubstringBaseline(pop), Bm25Searcher(popularity=pop, parse_queries=False), Bm25Searcher(popularity=pop),
               DenseSearcher(emb, a.cache, popularity=pop), HybridSearcher(emb, a.cache, popularity=pop)]
    systems[1].name = "bm25-noparse"
    kinds = sorted({q["kind"] for q in queries})
    print(f"{len(queries)} queries, {len(movies)} movies, k={a.k}\n")
    print(f"{'system':<18}{'Recall@'+str(a.k):>10}{'MRR':>8}   " + "".join(f"{k:>12}" for k in kinds) + "   (per-kind Recall/MRR)")
    for s in systems:
        s.index(movies, tags)
        if getattr(s, "available", None) is False or getattr(s, "dense_available", None) is False:
            print(f"{s.name:<18}{'n/a (Ollama or model unavailable)':>40}")
            continue
        rec, rr, per = score(s, queries, title2id, a.k)
        cells = []
        for kd in kinds:
            sel = [(r, m) for k2, r, m in per if k2 == kd]
            cells.append(f"{sum(r for r, _ in sel)/len(sel):.2f}/{sum(m for _, m in sel)/len(sel):.2f}")
        print(f"{s.name:<18}{sum(rec)/len(rec):>10.3f}{sum(rr)/len(rr):>8.3f}   " + "".join(f"{c:>12}" for c in cells))
    print("\nkind counts: " + ", ".join(f"{k}={sum(q['kind']==k for q in queries)}" for k in kinds))


if __name__ == "__main__":
    main()
