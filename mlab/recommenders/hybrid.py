import numpy as np

from .base import BaseRecommender
from .als import ALS
from .content import GenreProfile
from .knn import ItemKNN


class Hybrid(BaseRecommender):
    """Weighted reciprocal-rank fusion: score(i) = sum_c w_c / (rrf_k + rank_c(i)) over component rankings."""

    name = "hybrid-rrf"

    def __init__(self, components=None, rrf_k: int = 60):
        # implicit ALS counts only ratings >= 4.0 as interactions, the same configuration scripts/compare_recommenders.py reports
        self.components = components or [(ItemKNN(), 1.0), (ALS(implicit=True, min_rating=4.0), 1.0), (GenreProfile(), 0.5)]
        self.rrf_k = rrf_k

    def _fit(self) -> None:
        for rec, _ in self.components:
            rec.fit(self._train, list(self.movies.values()))

    def fit(self, train, movies):
        self._train = list(train)
        return super().fit(train, movies)

    def _scores(self, user_row: int) -> np.ndarray | None:
        user = self.users[user_row]
        s = np.zeros(len(self.items))
        for rec, w in self.components:
            order = rec.ranking(user, set())
            s[order] += w / (self.rrf_k + np.arange(1, len(order) + 1))
        return s
