"""Load a MovieLens csv dir (ratings.csv, movies.csv, optional tags.csv) into contract types."""
import csv
import re
from pathlib import Path
from typing import Sequence

from mlab.contracts import Movie, Rating

_YEAR = re.compile(r"\((\d{4})\)\s*$")


def load_ratings(d) -> list[Rating]:
    with open(Path(d) / "ratings.csv", newline="", encoding="utf-8") as f:
        return [Rating(int(r["userId"]), int(r["movieId"]), float(r["rating"]), int(r["timestamp"]))
                for r in csv.DictReader(f)]


def load_movies(d) -> list[Movie]:
    out = []
    with open(Path(d) / "movies.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = _YEAR.search(r["title"])
            g = () if r["genres"] in ("", "(no genres listed)") else tuple(r["genres"].split("|"))
            out.append(Movie(int(r["movieId"]), r["title"], int(m.group(1)) if m else None, g))
    return out


def load_tags(d) -> dict[int, list[str]]:
    p = Path(d) / "tags.csv"
    tags: dict[int, list[str]] = {}
    if p.exists():
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                tags.setdefault(int(r["movieId"]), []).append(r["tag"])
    return tags


def load(d) -> tuple[list[Rating], list[Movie], dict[int, list[str]]]:
    return load_ratings(d), load_movies(d), load_tags(d)


def dedupe_latest(ratings: Sequence[Rating]) -> list[Rating]:
    """One rating per (user, item): the one with the greatest ts (later in input wins ties)."""
    best: dict[tuple[int, int], Rating] = {}
    for r in ratings:
        k = (r.user, r.item)
        if k not in best or r.ts >= best[k].ts:
            best[k] = r
    return list(best.values())
