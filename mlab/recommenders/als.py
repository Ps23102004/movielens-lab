import numpy as np

from .base import POSITIVE, BaseRecommender


class ALS(BaseRecommender):
    """Alternating least squares matrix factorisation in numpy.
    explicit: min sum_obs (r - mu - p.q)^2 + reg*(n_u|p|^2 + n_i|q|^2)  (ALS-WR), rank by predicted rating.
    implicit: Hu-Koren-Volinsky; preference 1 for every rating >= min_rating, confidence 1 + alpha, rank by p.q."""

    def __init__(self, implicit: bool = False, factors: int = 32, reg: float = 0.1, iters: int = 15,
                 alpha: float = 20.0, min_rating: float = POSITIVE, seed: int = 0):
        self.implicit, self.factors, self.iters, self.alpha, self.min_rating, self.seed = (
            implicit, factors, iters, alpha, min_rating, seed)
        self.reg = reg
        self.name = "als-implicit" if implicit else "als-explicit"

    def _fit(self) -> None:
        R = self.R.copy()
        if self.implicit:
            R.data[R.data < self.min_rating] = 0.0
            R.eliminate_zeros()
        self.mu = 0.0 if self.implicit else float(R.data.mean()) if R.nnz else 0.0
        Ru, Ri = R.tocsr(), R.T.tocsr()
        rng = np.random.default_rng(self.seed)
        f = self.factors
        self.P = np.zeros((Ru.shape[0], f))
        self.Q = rng.normal(0, 0.1, (Ri.shape[0], f))
        self.Q[np.diff(Ri.indptr) == 0] = 0.0  # items nobody rated stay at zero
        for _ in range(self.iters):
            self.P = self._half(Ru, self.Q)
            self.Q = self._half(Ri, self.P)

    def _half(self, M, other: np.ndarray) -> np.ndarray:
        f = self.factors
        out = np.zeros((M.shape[0], f))
        eye = np.eye(f)
        gram = other.T @ other if self.implicit else None
        for r in range(M.shape[0]):
            a, b = M.indptr[r], M.indptr[r + 1]
            if a == b:
                continue
            Y = other[M.indices[a:b]]
            if self.implicit:
                A = gram + self.alpha * Y.T @ Y + self.reg * eye
                rhs = (1 + self.alpha) * Y.sum(axis=0)
            else:
                A = Y.T @ Y + self.reg * (b - a) * eye
                rhs = Y.T @ (M.data[a:b] - self.mu)
            out[r] = np.linalg.solve(A, rhs)
        return out

    def _scores(self, user_row: int) -> np.ndarray | None:
        return self._mask_unrated(self.Q @ self.P[user_row] + self.mu)
