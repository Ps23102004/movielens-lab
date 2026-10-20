"""Genre spellings from a second dataset (MovieLens 100K) must hit the same parser keys (found on unseen data)."""
from mlab.contracts import Movie
from mlab.search.bm25 import Bm25Searcher
from mlab.search.query import parse
from mlab.search.text import gkey


def test_aliases_match_parser_keys():
    assert gkey("Children's") == "children" == next(iter(parse("kids").genres))
    assert gkey("Film-Noir") in parse("film noir").genres
    assert gkey("Sci-Fi") in parse("sci-fi").genres


def test_childrens_genre_is_searchable():
    movies = [Movie(1, "Toy Story (1995)", 1995, ("Animation", "Children's", "Comedy")), Movie(2, "Heat (1995)", 1995, ("Action",))]
    s = Bm25Searcher()
    s.index(movies, {})
    assert s.search("children animation", 5) == [1]


def test_film_noir_genre_is_searchable():
    movies = [Movie(1, "Chinatown (1974)", 1974, ("Film-Noir", "Mystery")), Movie(2, "Heat (1995)", 1995, ("Action",))]
    s = Bm25Searcher()
    s.index(movies, {})
    assert s.search("film noir", 5) == [1]
