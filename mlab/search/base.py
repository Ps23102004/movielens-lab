"""Shared catalogue handling: year/genre masks, popularity tie-break, optional liked-genres personalised re-rank."""
from typing import Sequence

import numpy as np

from mlab.contracts import Movie
from mlab.search.query import Parsed, parse, title_keys
from mlab.search.text import gkey, tokenize


class BaseSearcher:
    name = "base"

    def __init__(self, liked_genres: dict[int, Sequence[str]] | None = None, popularity: dict[int, int] | None = None,
                 personalise_weight: float = 0.2, parse_queries: bool = True):
        self.profiles = {u: {gkey(g) for g in gs} for u, gs in (liked_genres or {}).items()}
        self.popularity = popularity
        self.alpha = personalise_weight
        self.parse_queries = parse_queries

    def index(self, movies: Sequence[Movie], tags: dict[int, list[str]]):
        self.movies = list(movies)
        self.ids = np.array([m.item for m in self.movies], dtype=np.int64)
        self.years = np.array([m.year if m.year is not None else -1 for m in self.movies])
        self.gkeys = [frozenset(gkey(g) for g in m.genres) for m in self.movies]
        # default popularity prior = number of tags (the only crowd signal the Searcher contract carries)
        self.pop = np.array([self.popularity.get(m.item, 0) if self.popularity is not None else len(tags.get(m.item, ()))
                             for m in self.movies], dtype=np.float64)
        self.tags = tags
        self._titles = title_keys(m.title for m in self.movies)
        self._build()
        return self

    def _build(self) -> None: ...

    def _parsed(self, query: str) -> Parsed:
        if self.parse_queries:
            return parse(query, self._titles)
        return self._raw(query)

    @staticmethod
    def _raw(query: str) -> Parsed:
        return Parsed(tuple(tokenize(query)))

    def _mask(self, p: Parsed) -> np.ndarray:
        m = np.ones(len(self.movies), dtype=bool)
        if p.years:
            ok = np.zeros(len(self.movies), dtype=bool)
            for lo, hi in p.years:  # union of intervals; year-less movies (-1) never pass because lo >= 0
                ok |= (self.years >= lo) & (self.years <= hi)
            m &= ok
        if p.genres:
            m &= np.array([p.genres <= g for g in self.gkeys], dtype=bool)
        return m

    def _ranked(self, query: str, depth: int) -> list[int]:
        raise NotImplementedError

    def search(self, query: str, k: int, user: int | None = None) -> list[int]:
        if k <= 0 or not query.strip():
            return []
        liked = self.profiles.get(user) if user is not None else None
        ranked = self._ranked(query, max(k, 50) if liked else k)
        if liked and ranked:
            pos = {int(i): n for n, i in enumerate(self.ids)}
            def score(rank_item):
                r, i = rank_item
                g = self.gkeys[pos[i]]
                return 60 / (60 + r) + self.alpha * (len(g & liked) / len(g) if g else 0)
            ranked = [i for _, i in sorted(enumerate(ranked), key=lambda ri: -score(ri))]
        return ranked[:k]
