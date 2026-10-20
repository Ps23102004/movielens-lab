"""Genre spellings from a second dataset (MovieLens 100K) must hit the same parser keys (found on unseen data)."""
from mlab.contracts import Movie
from mlab.search.bm25 import Bm25Searcher
from mlab.search.query import parse
from mlab.search.text import gkey


def test_childrens_alias_matches_parser_key():
    assert gkey("Children's") == "children"  # without the alias this is "childrens"
    assert gkey("Children's") in parse("kids").genres


def test_childrens_genre_is_searchable():
    movies = [Movie(1, "Toy Story (1995)", 1995, ("Animation", "Children's", "Comedy")), Movie(2, "Heat (1995)", 1995, ("Action",))]
    s = Bm25Searcher()
    s.index(movies, {})
    assert s.search("children animation", 5) == [1]
