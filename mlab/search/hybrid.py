"""BM25 + dense fused by reciprocal rank fusion; silently BM25-only when dense is unavailable."""
from mlab.search.base import BaseSearcher
from mlab.search.bm25 import Bm25Searcher
from mlab.search.dense import DenseSearcher

RRF_K = 60


class HybridSearcher(BaseSearcher):
    name = "fused"

    def __init__(self, embedder=None, cache_dir=None, **kw):
        super().__init__(**kw)
        child = {k: v for k, v in kw.items() if k in ("popularity", "parse_queries")}
        self.bm25 = Bm25Searcher(**child)
        self.dense = DenseSearcher(embedder, cache_dir, **child)

    @property
    def dense_available(self) -> bool:
        return self.dense.available

    def index(self, movies, tags):
        super().index(movies, tags)
        self.bm25.index(movies, tags)
        self.dense.index(movies, tags)
        return self

    def _ranked(self, query: str, depth: int) -> list[int]:
        d = max(depth, 100)
        score: dict[int, float] = {}
        # pure filter queries ("sci-fi 90s") have no text to embed; BM25's popularity ordering beats dense there (run1 vs run2)
        lists = [self.bm25._ranked(query, d)]
        if self._parsed(query).terms:
            lists.append(self.dense._ranked(query, d))
        for lst in lists:
            for r, i in enumerate(lst):
                score[i] = score.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
        return sorted(score, key=lambda i: -score[i])[:depth]
