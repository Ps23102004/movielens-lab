"""BM25 over title + genres + tags, numpy only."""
from collections import defaultdict

import numpy as np

from mlab.search.base import BaseSearcher
from mlab.search.text import gkey, tokenize


class Bm25Searcher(BaseSearcher):
    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75, pad_outside_filter: bool = False, **kw):
        super().__init__(**kw)
        self.k1, self.b = k1, b
        self.pad = pad_outside_filter  # off: a short filtered list stays short rather than showing movies that break the filter

    def _build(self) -> None:
        post: dict[str, dict[int, int]] = defaultdict(dict)
        lens = np.zeros(len(self.movies))
        for n, m in enumerate(self.movies):
            toks = tokenize(m.title) * 2 + [gkey(g) for g in m.genres] + [t for tg in self.tags.get(m.item, []) for t in tokenize(tg)]
            lens[n] = len(toks)
            for t in toks:
                post[t][n] = post[t].get(n, 0) + 1
        N = len(self.movies)
        self.avgdl = lens.mean() if N else 1.0
        self.lens = lens
        self.post = {t: (np.fromiter(d.keys(), dtype=np.int64), np.fromiter(d.values(), dtype=np.float64)) for t, d in post.items()}
        self.idf = {t: np.log(1 + (N - len(v[0]) + 0.5) / (len(v[0]) + 0.5)) for t, v in self.post.items()}

    def scores(self, terms) -> np.ndarray:
        s = np.zeros(len(self.movies))
        for t in terms:
            if t in self.post:
                idx, tf = self.post[t]
                s[idx] += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens[idx] / self.avgdl))
        return s

    def _order(self, cand: np.ndarray, s: np.ndarray) -> np.ndarray:
        return cand[np.lexsort((-self.pop[cand], -s[cand]))]  # score first, popularity breaks ties

    def _ranked(self, query: str, depth: int) -> list[int]:
        p = self._parsed(query)
        if p.empty:
            return []
        mask = self._mask(p)
        s = self.scores(p.terms)
        hit = s > 0 if p.terms else np.ones_like(mask)
        if p.terms and self.parse_queries and not (mask & hit).any() and (p.genres or p.year_min is not None or p.year_max is not None):
            # the filter plus the residual words match nothing ("mystery men 1999": Mystery Men is not a Mystery); the
            # parse probably ate part of a title, so retry with the raw words and no filter
            p = self._raw(query)
            mask, s = np.ones(len(self.movies), dtype=bool), self.scores(p.terms)
            hit = s > 0
        out = self._order(np.flatnonzero(mask & hit), s)
        if self.pad and len(out) < depth and not mask.all():  # filtered set too small: pad with text matches outside the filter
            out = np.concatenate([out, self._order(np.flatnonzero(~mask & (s > 0)), s)])
        return [int(i) for i in self.ids[out[:depth]]]
