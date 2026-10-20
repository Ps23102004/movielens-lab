import csv
import http.client
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from mlab.contracts import Movie
from mlab.search import Bm25Searcher, DenseSearcher, EmbedUnavailable, HybridSearcher, OllamaEmbedder, parse
from mlab.search.query import title_keys
from mlab.search.text import gkey
from mlab.search.text import words

TINY = Path(__file__).parent / "fixtures" / "tiny"


def load_tiny():
    movies = []
    for r in csv.DictReader(open(TINY / "movies.csv", encoding="utf-8")):
        title, year = r["title"], None
        if title.endswith(")") and title[-5:-1].isdigit():
            year = int(title[-5:-1])
        movies.append(Movie(int(r["movieId"]), title, year, tuple(r["genres"].split("|"))))
    tags: dict[int, list[str]] = {}
    for r in csv.DictReader(open(TINY / "tags.csv", encoding="utf-8")):
        tags.setdefault(int(r["movieId"]), []).append(r["tag"])
    return movies, tags


class FakeEmbedder:
    """Hashed bag-of-words; deterministic, offline. Counts calls so cache tests can assert."""
    model = "fake"

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        v = np.zeros((len(texts), 64), dtype=np.float32)
        for n, t in enumerate(texts):
            for w in words(t):
                v[n, hash(w) % 64] += 1
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


class DownEmbedder:
    model = "down"

    def embed(self, texts):
        raise EmbedUnavailable("down")


@pytest.fixture
def tiny():
    return load_tiny()


# ---- parser -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("q,genres,lo,hi,terms", [
    ("sci-fi 90s", {"scifi"}, 1990, 1999, ()),
    ("Science Fiction 1990s", {"scifi"}, 1990, 1999, ()),
    ("scary 1980s", {"horror"}, 1980, 1989, ()),
    ("'80s horror", {"horror"}, 1980, 1989, ()),
    ("00s comedy", {"comedy"}, 2000, 2009, ()),
    ("20s drama", {"drama"}, None, None, ()),  # 1920s or 2020s: ambiguous, so no year filter (finding 7)
    ("'20s drama", {"drama"}, None, None, ()),
    ("1920s drama", {"drama"}, 1920, 1929, ()),
    ("2020s drama", {"drama"}, 2020, 2029, ()),
    ("70s drama", {"drama"}, 1970, 1979, ()),
    ("animated family movies", {"animation", "children"}, None, None, ()),
    ("action before 1980", {"action"}, None, 1979, ()),
    ("drama since 2010", {"drama"}, 2010, None, ()),
    ("1994-1999 thriller", {"thriller"}, 1994, 1999, ()),
    ("rom-com", {"romance", "comedy"}, None, None, ()),
    ("1995 toy", set(), None, None, ("1995", "toy")),
    ("film noir", {"filmnoir"}, None, None, ()),
])
def test_parse(q, genres, lo, hi, terms):
    p = parse(q)
    assert (set(p.genres), p.year_min, p.year_max, p.terms) == (genres, lo, hi, terms)


def test_parse_empty_and_stopwords():
    assert parse("").empty and parse("   ").empty and parse("the movie").empty


def test_parse_contradictory_range_is_empty_not_crash():
    p = parse("before 1950 after 1990")
    assert p.year_min == 1991 and p.year_max == 1949


# ---- bm25 ---------------------------------------------------------------------------------------------------------
def test_filters_and_ranking(tiny):
    s = Bm25Searcher().index(*tiny)
    assert s.search("sci-fi 90s", 10) == [5]  # Matrix only; Alien is 1979
    assert set(s.search("animated family", 10)) == {1, 4, 7}
    assert s.search("scary", 3)[0] == 3
    assert s.search("toy story", 3)[0] == 1


def test_empty_filter_result_and_empty_query(tiny):
    s = Bm25Searcher().index(*tiny)
    assert s.search("scary 1980s", 5) == []
    assert s.search("", 5) == [] and s.search("   ", 5) == [] and s.search("the movies", 5) == []
    assert s.search("toy", 0) == [] and s.search("toy", -1) == []


def test_k_larger_than_catalogue(tiny):
    s = Bm25Searcher().index(*tiny)
    out = s.search("animation", 1000)
    assert len(out) == 3 and len(set(out)) == 3


def test_no_padding_outside_filter_by_default(tiny):
    s = Bm25Searcher().index(*tiny)
    assert s.search("sci-fi 90s matrix alien", 5) == [5]  # Alien (1979) matches the text but breaks the year filter
    assert s.search("animated family toy story alien", 10) == [1]  # nor does an Alien-only match pad a genre-filtered list


def test_pad_with_text_matches_outside_filter(tiny):
    s = Bm25Searcher(pad_outside_filter=True).index(*tiny)
    out = s.search("sci-fi 90s matrix alien", 5)  # Matrix passes the filter; Alien (1979) is padded after it
    assert out[:1] == [5] and 3 in out


def test_unicode_and_accents():
    movies = [Movie(1, "Amélie (2001)", 2001, ("Comedy", "Romance")), Movie(2, "千と千尋の神隠し (2001)", 2001, ("Animation",)),
              Movie(3, "Heat (1995)", 1995, ("Action",))]
    s = Bm25Searcher().index(movies, {})
    assert s.search("AMELIE", 3) == [1] and s.search("amélie", 3) == [1]
    assert s.search("千と千尋の神隠し", 3) == [2]
    assert s.search("😀", 3) == []


def test_movie_without_year_or_genres():
    movies = [Movie(1, "Untitled", None, ()), Movie(2, "Other (2000)", 2000, ("Drama",))]
    s = Bm25Searcher().index(movies, {1: ["weird"]})
    assert s.search("weird", 3) == [1] and s.search("2000s", 3) == [2] and s.search("before 1999", 3) == []


def test_empty_catalogue():
    assert Bm25Searcher().index([], {}).search("anything", 5) == []


def test_noparse_ablation_ignores_filters(tiny):
    s = Bm25Searcher(parse_queries=False).index(*tiny)
    assert s.search("sci-fi 90s", 5) != [5]  # 90s is just a token here; proves the flag does something


def test_personalised_rerank(tiny):
    movies, tags = tiny
    plain = Bm25Searcher().index(movies, tags)
    base = plain.search("animation", 3)
    liked = Bm25Searcher(liked_genres={9: ["Romance"], 8: ["Fantasy"]}).index(movies, tags)
    assert liked.search("animation", 3, user=None) == base
    assert liked.search("animation", 3, user=12345) == base  # unknown user -> no change
    assert liked.search("animation", 3, user=9)[0] == 7  # Shrek is the only Romance-tagged animation
    assert set(liked.search("animation", 3, user=9)) == set(base)  # reorders, never adds or drops


def test_explicit_popularity_beats_tag_count(tiny):
    s = Bm25Searcher(popularity={4: 100, 1: 5, 7: 1}).index(*tiny)
    assert s.search("animated", 3) == [4, 1, 7]


# ---- dense / fusion -----------------------------------------------------------------------------------------------
def test_dense_with_fake_embedder(tiny):
    d = DenseSearcher(FakeEmbedder()).index(*tiny)
    assert d.available and d.search("Alien Horror Sci-Fi", 1) == [3]
    assert d.search("sci-fi 90s", 1) == [5]  # filter applies to dense too


def test_dense_cache_roundtrip(tiny, tmp_path):
    e = FakeEmbedder()
    DenseSearcher(e, cache_dir=tmp_path).index(*tiny)
    assert e.calls == 1
    d2 = DenseSearcher(e, cache_dir=tmp_path).index(*tiny)
    assert e.calls == 1 and d2.available  # second index read from disk, no embed call
    assert len(list(tmp_path.glob("*.npy"))) == 1


def test_dense_down_returns_nothing_and_fused_falls_back(tiny):
    movies, tags = tiny
    d = DenseSearcher(DownEmbedder()).index(movies, tags)
    assert not d.available and d.search("alien", 3) == []
    h = HybridSearcher(DownEmbedder()).index(movies, tags)
    assert not h.dense_available
    assert h.search("alien", 3) == Bm25Searcher().index(movies, tags).search("alien", 3)


def test_query_embedding_failure_after_index(tiny):
    class Flaky(FakeEmbedder):
        def embed(self, texts):
            if len(texts) == 1:
                raise EmbedUnavailable("went down")
            return super().embed(texts)
    h = HybridSearcher(Flaky()).index(*tiny)
    assert h.dense_available and h.search("alien", 3)[0] == 3


def test_fusion_combines_both_lists(tiny):
    h = HybridSearcher(FakeEmbedder()).index(*tiny)
    out = h.search("alien horror", 8)
    assert out[0] == 3 and len(set(out)) == len(out)


# ---- real HTTP against a local mock of Ollama /api/embed ---------------------------------------------------------
@pytest.fixture
def mock_ollama():
    fe = FakeEmbedder()
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body["model"], len(body["input"])))
            if body["model"] == "bad":
                self.send_response(500); self.end_headers(); return
            out = json.dumps({"embeddings": fe.embed(body["input"]).tolist()}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", seen
    srv.shutdown()


def test_ollama_embedder_against_mock(mock_ollama, tiny):
    url, seen = mock_ollama
    h = HybridSearcher(OllamaEmbedder(url=url, batch=3)).index(*tiny)
    assert h.dense_available and h.search("alien horror", 1) == [3]
    assert seen[0] == ("/api/embed", "qwen3-embedding:0.6b", 3) and sum(n for *_, n in seen) >= 8  # batched


def test_ollama_server_error_and_connection_refused(mock_ollama, tiny):
    url, _ = mock_ollama
    assert not DenseSearcher(OllamaEmbedder(model="bad", url=url)).index(*tiny).available
    assert not DenseSearcher(OllamaEmbedder(url="http://127.0.0.1:9", timeout=2)).index(*tiny).available  # nothing listens on :9
    with pytest.raises(EmbedUnavailable):
        OllamaEmbedder(url="http://127.0.0.1:9", timeout=2).embed(["x"])


def test_fused_skips_dense_for_pure_filter_queries(tiny):
    h = HybridSearcher(FakeEmbedder()).index(*tiny)
    b = Bm25Searcher().index(*tiny)
    assert h.search("animated family", 5) == b.search("animated family", 5)


# ---- genre/stop words inside titles (finding 3) --------------------------------------------------------------------
TITLE_CATALOGUE = [
    Movie(1, "Scary Movie (2000)", 2000, ("Comedy",)), Movie(2, "Scream (1996)", 1996, ("Horror", "Mystery")),
    Movie(3, "Halloween (1978)", 1978, ("Horror",)),
    Movie(4, "Mystery Men (1999)", 1999, ("Action", "Comedy", "Fantasy")), Movie(5, "Gosford Park (2001)", 2001, ("Mystery",)),
    Movie(6, "Funny Games (1997)", 1997, ("Drama", "Thriller")), Movie(7, "Funny Girl (1968)", 1968, ("Comedy", "Musical")),
    Movie(8, "WarGames (1983)", 1983, ("Drama", "Sci-Fi", "Thriller")), Movie(9, "Paths of Glory (1957)", 1957, ("War",)),
    Movie(10, "Platoon (1986)", 1986, ("Drama", "War")),
    Movie(11, "Kid, The (1921)", 1921, ("Comedy", "Drama")), Movie(12, "Toy Story (1995)", 1995, ("Animation", "Children")),
    Movie(13, "Good Will Hunting (1997)", 1997, ("Drama",)), Movie(14, "Great Escape, The (1963)", 1963, ("Action", "War")),
    Movie(15, "Twelve Monkeys (a.k.a. 12 Monkeys) (1995)", 1995, ("Sci-Fi", "Thriller")),
]
# decoys (the genre readings of the queries) are far more popular than the titles, so the old parse put them first
TITLE_POP = {1: 1, 2: 100, 3: 90, 4: 1, 5: 100, 6: 1, 7: 100, 8: 1, 9: 100, 10: 90, 11: 1, 12: 50, 13: 1, 14: 1, 15: 1}


@pytest.fixture
def titles():
    return Bm25Searcher(popularity=TITLE_POP).index(TITLE_CATALOGUE, {})


@pytest.mark.parametrize("q,item", [("scary movie", 1), ("mystery men", 4), ("funny games", 6), ("war games", 8), ("the kid", 11),
                                    ("Scary Movie", 1), ("the great escape", 14), ("12 monkeys", 15), ("mystery men before 2000", 4)])
def test_titles_containing_genre_words_win(titles, q, item):
    assert titles.search(q, 1) == [item]


def test_genre_queries_still_filter(titles):
    assert titles.search("scary", 5) == [2, 3]  # Horror, most popular first
    assert titles.search("war", 5) == [9, 10, 14]
    assert titles.search("funny 1960s", 5) == [7]
    assert titles.search("mystery", 5) == [2, 5]  # no title spells just "mystery"


def test_parse_title_fallback_is_catalogue_driven():
    keys = title_keys(m.title for m in TITLE_CATALOGUE)
    assert parse("scary movie").genres == {"horror"}  # without a catalogue the genre reading stands
    p = parse("scary movie", keys)
    assert p.genres == frozenset() and p.terms == ("scary", "movie")
    assert parse("war games", keys).terms == ("war", "game", "wargame") and not parse("war games", keys).genres  # "WarGames" via spacing
    assert parse("horror", keys).genres == {"horror"}  # one word is never promoted to a title


def test_title_with_bare_year_still_found_without_dropping_filters(titles):
    # "1999" is plain text; the whole query "mystery men 1999" is a title plus its year, so the genre reading is skipped
    assert titles.search("mystery men 1999", 1) == [4]
    assert titles.search("scary 1980s", 5) == []  # no residual words: a plain empty filter result stays empty
    assert titles.search("scary movie before 1990", 5) == []  # the whole query is a title, but its year filter survives


FILTER_FIRST = [Movie(1, "Batman (1989)", 1989, ("Action", "Crime")), Movie(2, "Batman & Robin (1997)", 1997, ("Action", "Adventure")),
                Movie(3, "Zombie Flesh (1979)", 1979, ("Horror",)), Movie(4, "Rebecca (1940)", 1940, ("Drama", "Mystery")),
                Movie(5, "Gaslight (1944)", 1944, ("Drama", "Thriller")), Movie(6, "Pinocchio (1940)", 1940, ("Animation", "Children"))]


@pytest.mark.parametrize("q,want", [("batman 1950s", []), ("zombie 1940s", []), ("batman 1980s", [1]), ("batman before 1950", []),
                                    ("batman since 1990", [2]), ("zombie horror 1980s", []), ("batman comedy", [])])
def test_a_parsed_filter_is_never_dropped_when_nothing_matches(q, want):
    assert Bm25Searcher().index(FILTER_FIRST, {}).search(q, 5) == want, q
    p = parse(q)
    for s in (DenseSearcher(FakeEmbedder()), HybridSearcher(FakeEmbedder())):  # semantic: may return neighbours, never filter-breakers
        out = s.index(FILTER_FIRST, {}).search(q, 5)
        assert all((p.year_min is None or m.year >= p.year_min) and (p.year_max is None or m.year <= p.year_max)
                   and p.genres <= {gkey(g) for g in m.genres} for m in FILTER_FIRST if m.item in out), (s.name, q, out)


def test_quality_words_kept_when_nothing_else_remains():
    assert parse("good").terms == ("good",) and parse("the best").terms == ("best",) and parse("like").terms == ("like",)
    assert parse("new").terms == ("new",) and parse("old great").terms == ("old", "great")
    assert parse("best horror 1980s").terms == () and parse("best horror 1980s").genres == {"horror"}  # still dropped here
    assert parse("great escape").terms == ("escape",)
    assert parse("the movie").empty


def test_quality_word_only_query_searches(titles):
    assert titles.search("good", 3) == [13]


# ---- dense cache and transport failures (finding 5) ---------------------------------------------------------------------
@pytest.mark.parametrize("junk", [b"garbage, not an npy file", b"", b"\x93NUMPY\x01\x00truncated"])
def test_dense_corrupt_cache_is_rebuilt(tiny, tmp_path, junk):
    e = FakeEmbedder()
    DenseSearcher(e, cache_dir=tmp_path).index(*tiny)
    (path,) = tmp_path.glob("*.npy")
    path.write_bytes(junk)
    d = DenseSearcher(e, cache_dir=tmp_path).index(*tiny)
    assert d.available and e.calls == 2  # re-embedded instead of crashing
    assert DenseSearcher(e, cache_dir=tmp_path).index(*tiny).available and e.calls == 2  # and the cache was healed


def test_dense_wrong_shape_cache_is_rebuilt(tiny, tmp_path):
    e = FakeEmbedder()
    DenseSearcher(e, cache_dir=tmp_path).index(*tiny)
    (path,) = tmp_path.glob("*.npy")
    np.save(path, np.zeros((2, 3), dtype=np.float32))
    assert DenseSearcher(e, cache_dir=tmp_path).index(*tiny).available and e.calls == 2


def test_embedder_maps_http_client_errors(monkeypatch):
    def incomplete(*a, **k):
        raise http.client.IncompleteRead(b"par", 10)
    monkeypatch.setattr("urllib.request.urlopen", incomplete)
    with pytest.raises(EmbedUnavailable):
        OllamaEmbedder().embed(["x"])
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: io.BytesIO(b"null"))  # valid JSON, wrong shape -> TypeError
    with pytest.raises(EmbedUnavailable):
        OllamaEmbedder().embed(["x"])


def test_dense_survives_incomplete_read_at_index_time(tiny, monkeypatch):
    def incomplete(*a, **k):
        raise http.client.IncompleteRead(b"")
    monkeypatch.setattr("urllib.request.urlopen", incomplete)
    d = DenseSearcher(OllamaEmbedder()).index(*tiny)
    assert not d.available and d.search("alien", 3) == []


# ---- dense and fused honour the parsed year/genre filters like BM25 -------------------------------------------------
FILTER_CATALOGUE = [Movie(1, "Ghost House (1990)", 1990, ("Horror",)), Movie(2, "Ghost Laughs (1991)", 1991, ("Comedy",)),
                    Movie(3, "Ghost Tale (1975)", 1975, ("Horror",))]


@pytest.mark.parametrize("q,want", [("ghost horror", {1, 3}), ("ghost comedy", {2}), ("ghost since 1990", {1, 2}),
                                    ("ghost horror since 1980", {1}), ("horror before 1970", set())])
def test_dense_and_fused_return_fewer_than_k_rather_than_break_the_filter(q, want):
    for s in (Bm25Searcher(), DenseSearcher(FakeEmbedder()), HybridSearcher(FakeEmbedder())):
        out = s.index(FILTER_CATALOGUE, {}).search(q, 3)
        assert set(out) == want and len(out) == len(want), (s.name, q, out)


def test_fused_pure_filter_query_ignores_dense_order():
    class Rigged:  # documents sit on the axes in catalogue order; every query points at the *least* popular movie
        model = "rigged"

        def embed(self, texts):
            if len(texts) == 1:
                return np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
            return np.eye(3, dtype=np.float32)[:len(texts)]

    movies = [Movie(i, f"Spook {i} (1990)", 1990, ("Horror",)) for i in (1, 2, 3)]
    pop = {1: 3, 2: 2, 3: 1}
    bm25 = Bm25Searcher(popularity=pop).index(movies, {}).search("horror", 3)
    assert bm25 == [1, 2, 3]
    assert DenseSearcher(Rigged(), popularity=pop).index(movies, {}).search("horror", 3)[0] == 3  # dense alone disagrees
    assert HybridSearcher(Rigged(), popularity=pop).index(movies, {}).search("horror", 3) == bm25  # fused: filter-only, BM25 order


# ---- title protection does not depend on the article being typed ---------------------------------------------------------
ARTICLE_CATALOGUE = [Movie(1, "City of Lost Children, The (1995)", 1995, ("Adventure", "Sci-Fi")),
                     Movie(2, "Home Alone (1990)", 1990, ("Children", "Comedy")), Movie(3, "Lost Boys, The (1987)", 1987, ("Horror",)),
                     Movie(4, "The Kid Detective (2020)", 2020, ("Comedy", "Mystery")), Movie(5, "Kid, The (1921)", 1921, ("Drama",)),
                     Movie(6, "Funny Games (1997)", 1997, ("Thriller",)), Movie(7, "Funny Girl (1968)", 1968, ("Comedy", "Musical"))]
ARTICLE_POP = {1: 1, 2: 100, 3: 5, 4: 1, 5: 1, 6: 1, 7: 100}


@pytest.mark.parametrize("q,item", [("city of lost children", 1), ("the city of lost children", 1), ("City Of Lost Children, The", 1),
                                    ("kid detective", 4), ("the kid detective", 4), ("lost boys", 3), ("the funny games", 6)])
def test_title_found_with_or_without_leading_or_trailing_article(q, item):
    s = Bm25Searcher(popularity=ARTICLE_POP).index(ARTICLE_CATALOGUE, {})
    assert s.search(q, 1) == [item], q


def test_article_variants_in_title_keys():
    keys = title_keys(["City of Lost Children, The (1995)", "The Kid Detective (2020)", "Amour, L' (2012)"])
    assert {"the city of lost children", "city of lost children", "the kid detective", "kid detective", "l amour", "amour"} <= keys


# ---- several decades/years in one query are a real union of intervals ------------------------------------------------
@pytest.mark.parametrize("q,years", [
    ("80s or 90s comedy", ((1980, 1999),)), ("comedy 1980s 1990s", ((1980, 1999),)), ("comedy 1990s 1980s", ((1980, 1999),)),
    ("comedy 1980s and 1990s", ((1980, 1999),)), ("1985-1987 or 1990s comedy", ((1985, 1987), (1990, 1999))),
    ("comedy 1970s 1980s 1990s", ((1970, 1999),)),
    ("1990-1992 1994-1996 comedy", ((1990, 1992), (1994, 1996))),  # 1993 is NOT in the union
    ("50s or 90s comedy", ((1950, 1959), (1990, 1999))),  # the 60s-80s are NOT in the union
    ("comedy 1980s 1990s since 1985", ((1985, 1999),)),  # bounds narrow every interval
    ("comedy 1980s 1990s before 1995", ((1980, 1994),)),
    ("comedy 1950s 1990s since 1995", ((1995, 1999),)),
    ("1990s since 1995", ((1995, 1999),)),
])
def test_parse_several_decades_union(q, years):
    assert parse(q).years == years


def test_non_contiguous_decades_are_not_a_hull():
    movies = [Movie(i, f"Film {y} ({y})", y, ("Comedy",)) for i, y in enumerate((1955, 1975, 1993, 1995, 2003), 1)]
    s = Bm25Searcher().index(movies, {})
    assert {movies[i - 1].year for i in s.search("comedy 50s or 90s", 10)} == {1955, 1993, 1995}  # not 1975
    assert {movies[i - 1].year for i in s.search("comedy 1990-1992 1994-1996", 10)} == {1995}  # not 1993


def test_search_two_decades_returns_both():
    movies = [Movie(1, "Alpha (1984)", 1984, ("Comedy",)), Movie(2, "Beta (1993)", 1993, ("Comedy",)), Movie(3, "Gamma (1975)", 1975, ("Comedy",)),
              Movie(4, "Delta (1991)", 1991, ("Drama",))]
    for q in ("80s or 90s comedy", "comedy 1980s 1990s"):
        assert set(Bm25Searcher().index(movies, {}).search(q, 5)) == {1, 2}, q
