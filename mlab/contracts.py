"""Shared interfaces. Every feature branch implements these so branches merge without conflicts. Do not change a signature
without telling the planner session; add new modules instead of editing this one."""
from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class Rating:
    user: int
    item: int
    value: float
    ts: int


@dataclass(frozen=True)
class Movie:
    item: int
    title: str
    year: int | None
    genres: tuple[str, ...]


class Recommender(Protocol):
    name: str

    def fit(self, train: Sequence[Rating], movies: Sequence[Movie]) -> "Recommender": ...

    def recommend(self, user: int, k: int, exclude: set[int]) -> list[int]:
        """Top-k item ids for a user, best first, never containing anything in `exclude` (already seen)."""


class Searcher(Protocol):
    name: str

    def index(self, movies: Sequence[Movie], tags: dict[int, list[str]]) -> "Searcher": ...

    def search(self, query: str, k: int, user: int | None = None) -> list[int]:
        """Top-k item ids for a text query, best first. `user` enables optional personalised re-ranking."""
