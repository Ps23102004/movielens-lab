"""Shared plumbing: index maps, rating matrix, popularity, deterministic top-k with exclusion and cold-start fallback."""
from typing import Sequence

import numpy as np
from scipy import sparse

from mlab.contracts import Movie, Rating


POSITIVE = 3.5  # ratings below this are never a positive signal, however the user's own mean compares


class BaseRecommender:
    name = "base"

    def fit(self, train: Sequence[Rating], movies: Sequence[Movie]) -> "BaseRecommender":
        self.movies = {m.item: m for m in movies}
        self.items = np.array(sorted(set(self.movies) | {r.item for r in train}), dtype=np.int64)
        self.iidx = {int(i): n for n, i in enumerate(self.items)}
        self.users = sorted({r.user for r in train})
        self.uidx = {u: n for n, u in enumerate(self.users)}
        latest: dict[tuple[int, int], Rating] = {}  # duplicate (user,item): keep the newest
        for r in train:
            old = latest.get((r.user, r.item))
            if old is None or (r.ts, r.value) >= (old.ts, old.value):
                latest[(r.user, r.item)] = r
        rows = [self.uidx[u] for u, _ in latest]
        cols = [self.iidx[i] for _, i in latest]
        vals = [r.value for r in latest.values()]
        shape = (len(self.uidx), len(self.items))
        self.R = sparse.csr_matrix((vals, (rows, cols)), shape=shape, dtype=np.float64)
        self.n_ratings = np.asarray((self.R != 0).sum(axis=0)).ravel().astype(np.float64)  # every rating, whatever its value
        # popularity = positive ratings (>= POSITIVE): a film rated 1 star by 200 people is not a popular recommendation
        self.pop = np.asarray((self.R >= POSITIVE).sum(axis=0)).ravel().astype(np.float64)
        self.W = self._preference_weights()
        self._fit()
        return self

    def _preference_weights(self) -> sparse.csr_matrix:
        """Per-user taste signal: rating minus the user's mean, but a rating below POSITIVE (3.5) can never be positive.
        A user whose ratings are all equal (incl. a single rating) has no contrast, so they count +1 if the rating is
        >= POSITIVE and -1 otherwise (three 1-star horror films are a dislike, not a taste for horror)."""
        W = self.R.copy()
        for u in range(W.shape[0]):
            a, b = W.indptr[u], W.indptr[u + 1]
            if b == a:
                continue
            r = W.data[a:b].copy()
            d = r - r.mean()
            if not np.any(d != 0):
                d = np.where(r >= POSITIVE, 1.0, -1.0)
            W.data[a:b] = np.where(r < POSITIVE, np.minimum(d, 0.0), d)
        return W

    def _fit(self) -> None:
        pass

    def _scores(self, user_row: int) -> np.ndarray | None:
        """Score per catalogue item for a known user, or None to use the popularity fallback."""
        return None

    def _mask_unrated(self, s: np.ndarray) -> np.ndarray:
        s[self.n_ratings == 0] = -np.inf  # collaborative signals say nothing about items nobody rated
        return s

    def ranking(self, user: int, exclude: set[int]) -> np.ndarray:
        """Catalogue positions, best first, excluded items removed. Ties break by popularity then item id."""
        row = self.uidx.get(user)
        s = None if row is None else self._scores(row)
        if s is None:
            s = np.zeros(len(self.items))
        order = np.lexsort((self.items, -self.pop, -s))
        if exclude:
            order = order[~np.isin(self.items[order], list(exclude))]
        return order

    def recommend(self, user: int, k: int, exclude: set[int]) -> list[int]:
        if k <= 0:
            return []
        return [int(i) for i in self.items[self.ranking(user, exclude)[:k]]]
