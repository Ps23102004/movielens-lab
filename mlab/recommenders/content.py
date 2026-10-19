import numpy as np

from .base import BaseRecommender


class GenreProfile(BaseRecommender):
    """Content-based: item = idf-weighted genre vector (unit length); user profile = sum of w_ui * item vector, with the
    same mean-centred weights as item-kNN; score = cosine(profile, item). Works for items nobody rated."""

    name = "genre-profile"

    def _fit(self) -> None:
        genres = sorted({g for m in self.movies.values() for g in m.genres})
        gi = {g: n for n, g in enumerate(genres)}
        X = np.zeros((len(self.items), len(genres)))
        for item, pos in self.iidx.items():
            for g in self.movies[item].genres if item in self.movies else ():
                X[pos, gi[g]] = 1.0
        idf = np.log((1 + len(self.items)) / (1 + X.sum(axis=0))) + 1.0
        X *= idf
        norm = np.linalg.norm(X, axis=1, keepdims=True)
        self.X = X / np.where(norm == 0, 1.0, norm)

    def _scores(self, user_row: int) -> np.ndarray | None:
        profile = np.asarray(self.W[user_row] @ self.X).ravel()
        n = np.linalg.norm(profile)
        return None if n == 0 else self.X @ (profile / n)
