import numpy as np

from .base import BaseRecommender


class ItemKNN(BaseRecommender):
    """Item-item collaborative filtering. sim(i,j) = cosine(rating columns) * n_ij / (n_ij + shrink), n_ij = co-raters.
    Score(i | u) = sum_j sim(i,j) * w_uj over u's rated items j, keeping each item's `neighbours` most similar items."""

    name = "item-knn"

    def __init__(self, shrink: float = 10.0, neighbours: int = 50):
        self.shrink, self.neighbours = shrink, neighbours

    def _fit(self) -> None:
        R = self.R.astype(np.float32)
        B = (R != 0).astype(np.float32)
        S = (R.T @ R).toarray()  # ponytail: dense items x items float32 (~0.4GB on ml-latest-small); sparse top-k above ~30k items
        norm = np.sqrt(np.diag(S)).copy()
        norm[norm == 0] = 1.0
        S /= norm[:, None]
        S /= norm[None, :]
        n = (B.T @ B).toarray()
        S *= n
        n += self.shrink
        np.maximum(n, 1.0, out=n)  # n_ij = 0 with shrink = 0 would be 0/0; the numerator is 0 there anyway
        S /= n
        np.fill_diagonal(S, 0.0)
        if self.neighbours < S.shape[1]:
            for i in range(S.shape[0]):
                drop = np.argpartition(S[i], -self.neighbours)[:-self.neighbours]
                S[i, drop] = 0.0
        self.S = S

    def _scores(self, user_row: int) -> np.ndarray | None:
        w = self.W[user_row].toarray().ravel()
        return self._mask_unrated((self.S @ w.astype(np.float32)).astype(np.float64))  # float32 @ float64 would upcast the whole S per call
