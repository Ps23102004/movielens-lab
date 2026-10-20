"""Non-personalised baselines implementing contracts.Recommender."""
import random
from collections import Counter

from mlab.contracts import Movie, Rating
from mlab.recommenders.base import POSITIVE


class PopularityRecommender:
    name = "popularity"

    def fit(self, train, movies):
        c = Counter(r.item for r in train if r.value >= POSITIVE)  # same "liked" threshold as the learned recommenders
        seen = {r.item for r in train}  # items rated only low stay in the list (last) so recommend() can still fill k
        self._order = sorted(seen, key=lambda i: (-c[i], i))  # ties: lower item id first
        return self

    def recommend(self, user, k, exclude):
        return [i for i in self._order if i not in exclude][:k]


class RandomRecommender:
    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, train, movies):
        self._items = sorted({m.item for m in movies})
        return self

    def recommend(self, user, k, exclude):
        # per-user rng: result does not depend on the order users are queried in
        pool = [i for i in self._items if i not in exclude]
        return random.Random(self.seed * 1_000_003 + user).sample(pool, min(k, len(pool)))
