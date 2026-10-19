"""Minimal fixture loader so recommender tests do not depend on feature/data-eval's mlab.data."""
import csv
from pathlib import Path

from mlab.contracts import Movie, Rating

TINY = Path(__file__).parent / "fixtures" / "tiny"


def load_tiny():
    with open(TINY / "ratings.csv") as f:
        ratings = [Rating(int(r["userId"]), int(r["movieId"]), float(r["rating"]), int(r["timestamp"])) for r in csv.DictReader(f)]
    with open(TINY / "movies.csv") as f:
        movies = []
        for r in csv.DictReader(f):
            title = r["title"]
            year = int(title[-5:-1]) if title.endswith(")") and title[-5:-1].isdigit() else None
            movies.append(Movie(int(r["movieId"]), title, year, tuple(r["genres"].split("|"))))
    return ratings, movies
