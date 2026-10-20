"""Recall@10 / MRR of the search systems on data_eval/queries.json (+ the free-form set queries_freeform.json, reported
separately). Needs data/ (scripts/get_data.sh) and, for dense/fused, a local Ollama with qwen3-embedding:0.6b (otherwise those
rows are reported as unavailable, never faked).
  python3 scripts/eval_search.py [--data DIR] [--queries FILE] [--freeform FILE] [--k 10]
The headline Recall/MRR columns exclude the bare-franchise 'title' kind (7 near-trivial queries, every system aces them);
the 'all' columns and the per-kind cells keep it."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mlab.data import load  # noqa: E402
from mlab.search import Bm25Searcher, DenseSearcher, HybridSearcher, OllamaEmbedder  # noqa: E402
from mlab.search.text import fold  # noqa: E402

HEADLINE_EXCLUDES = {"title"}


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


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def report(label, systems, queries, title2id, k):
    kinds = sorted({q["kind"] for q in queries})
    print(f"\n== {label}: {len(queries)} queries, k={k} ==")
    print(f"{'system':<18}{'Recall@'+str(k):>10}{'MRR':>8}{'R(all)':>9}{'MRR(all)':>10}   " + "".join(f"{kd:>12}" for kd in kinds) + "   (per-kind Recall/MRR)")
    for s in systems:
        if getattr(s, "available", None) is False or getattr(s, "dense_available", None) is False:
            print(f"{s.name:<18}{'n/a (Ollama or model unavailable)':>40}")
            continue
        rec, rr, per = score(s, queries, title2id, k)
        keep = [n for n, (kd, _, _) in enumerate(per) if kd not in HEADLINE_EXCLUDES]
        cells = []
        for kd in kinds:
            sel = [(r, m) for k2, r, m in per if k2 == kd]
            cells.append(f"{mean([r for r, _ in sel]):.2f}/{mean([m for _, m in sel]):.2f}")
        print(f"{s.name:<18}{mean([rec[n] for n in keep]):>10.3f}{mean([rr[n] for n in keep]):>8.3f}{mean(rec):>9.3f}{mean(rr):>10.3f}   "
              + "".join(f"{c:>12}" for c in cells))
    print("kind counts: " + ", ".join(f"{kd}={sum(q['kind'] == kd for q in queries)}" for kd in kinds)
          + f"   (headline excludes: {', '.join(sorted(HEADLINE_EXCLUDES))})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "ml-latest-small"))
    ap.add_argument("--queries", default=str(ROOT / "data_eval" / "queries.json"))
    ap.add_argument("--freeform", default=str(ROOT / "data_eval" / "queries_freeform.json"), help="paraphrases outside the parser's vocabulary; '' to skip")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--cache", default=str(ROOT / "data" / "emb_cache"), help="dense embedding cache dir (inside gitignored data/)")
    a = ap.parse_args()
    ratings, movies, tags = load(a.data)
    pop = dict(Counter(r.item for r in ratings))
    title2id = {m.title: m.item for m in movies}
    sets = [("main set", json.load(open(a.queries, encoding="utf-8")))]
    if a.freeform:
        sets.append(("free-form set (worded outside the parser's vocabulary)", json.load(open(a.freeform, encoding="utf-8"))))
    missing = [t for _, qs in sets for q in qs for t in q["relevant"] if t not in title2id]
    if missing:
        sys.exit(f"labels not in catalogue: {missing}")
    emb = OllamaEmbedder()
    systems = [SubstringBaseline(pop), Bm25Searcher(popularity=pop, parse_queries=False), Bm25Searcher(popularity=pop),
               DenseSearcher(emb, a.cache, popularity=pop), HybridSearcher(emb, a.cache, popularity=pop)]
    systems[1].name = "bm25-noparse"
    for s in systems:
        s.index(movies, tags)
    print(f"{len(movies)} movies")
    for label, qs in sets:
        report(label, systems, qs, title2id, a.k)


if __name__ == "__main__":
    main()
