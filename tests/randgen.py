"""Seeded random datasets for the property-style tests (hypothesis is not a dependency). Small on purpose: tiny
ts ranges and few users/items force ties, duplicates, single-rating users and unrated catalogue items."""
import random

from mlab.contracts import Movie, Rating

GENRES = ["Action", "Comedy", "Drama", "Sci-Fi", "Horror", "Animation", "Children", "Romance"]
SEEDS = range(200)


def rand_ratings(rng: random.Random, max_users: int = 7, max_items: int = 9, max_rows: int = 40,
                 ts_range: int = 12, dups: bool = True) -> list[Rating]:
    n_u, n_i = rng.randint(1, max_users), rng.randint(1, max_items)
    rows = [Rating(rng.randint(1, n_u), rng.randint(1, n_i), rng.choice([0.5, 1, 2, 3, 3.5, 4, 4.5, 5]),
                   rng.randint(0, ts_range)) for _ in range(rng.randint(0, max_rows))]
    if not dups:
        rows = list({(r.user, r.item): r for r in rows}.values())
    return rows


def rand_movies(rng: random.Random, n_items: int, extra: int = 0) -> list[Movie]:
    """Catalogue 1..n_items (+ `extra` items nobody rated)."""
    out = []
    for i in range(1, n_items + extra + 1):
        gs = tuple(sorted(rng.sample(GENRES, rng.randint(0, 3))))
        year = rng.choice([None, 1950, 1985, 1990, 1994, 1999, 2000, 2005, 2015])
        out.append(Movie(i, f"Film {i}" + (f" ({year})" if year else ""), year, gs))
    return out


def rand_dataset(seed: int, **kw):
    rng = random.Random(seed)
    ratings = rand_ratings(rng, **kw)
    n_items = max([r.item for r in ratings], default=1)
    return ratings, rand_movies(rng, n_items, extra=rng.randint(0, 3)), rng
