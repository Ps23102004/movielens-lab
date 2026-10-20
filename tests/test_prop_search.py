"""Search properties: parser fuzz, filters honoured by BM25, empty queries, Ollama-down fallback (mocked urlopen)."""
import io
import json
import random
import re
import urllib.error

import numpy as np
import pytest

from mlab.contracts import Movie
from mlab.search import Bm25Searcher, DenseSearcher, EmbedUnavailable, HybridSearcher, OllamaEmbedder, parse
from mlab.search.query import GENRE_WORDS
from mlab.search.text import gkey, tokenize
from tests.randgen import GENRES, rand_movies

# ---- parser fuzz --------------------------------------------------------------------------------------------------
ODD = ["", " ", "\t\n", "\x00", "﻿", "‮", "\U0001f600", "é", "é", "ǅ", "ß", "İ", "ﬁ", "٣", "९९", "'", '"', "\\", "(", ")",
       "[", "*", "+", "?", "|", "^", "$", ".", "-", "–", "_", "0s", "'90s", "90's", "1990-", "-1990", "1990-1980", "1990 to 1980",
       "before", "after 2999", "until 0", "since 99999999999999999999", "9999999999999999999999s", "\ud800", "\udfff", "%s", "{0}",
       "<script>", "sci-fi", "sf", "rom com", "film noir", "mind-bending", "feel good", "1800s", "2020s", "2030s", "190s"]


def _fuzz_strings(n=1500):
    rng = random.Random(1234)
    pools = [ODD, [chr(c) for c in range(32, 127)], [chr(rng.randint(0x80, 0x2FFF)) for _ in range(300)],
             [chr(rng.randint(0x1F300, 0x1FAFF)) for _ in range(50)], list(GENRE_WORDS), ["1994", "1999", "2001", "19", "20", "s"]]
    for _ in range(n):
        pool = rng.choice(pools)
        yield rng.choice(["", " ", "-"]).join(rng.choice(rng.choice(pools)) if rng.random() < 0.3 else rng.choice(pool)
                                               for _ in range(rng.randint(0, 12)))
    yield "a" * 100_000
    yield "1990-" * 20_000
    yield "".join(chr(c) for c in (rng.randint(0, 0x10FFFF) for _ in range(5000)) if not 0xD800 <= c <= 0xDFFF)


def test_parse_never_raises_and_output_is_well_formed():
    known = {g for gs in GENRE_WORDS.values() for g in gs}
    for q in _fuzz_strings():
        p = parse(q)
        assert all(isinstance(t, str) and t for t in p.terms), repr(q[:60])
        assert p.genres <= known, repr(q[:60])
        assert all(y is None or isinstance(y, int) for y in (p.year_min, p.year_max))
        assert parse(q) == p, "parse is deterministic"
        assert isinstance(p.empty, bool)


def test_parse_whitespace_and_case_insensitive():
    for q in ["Sci-Fi 90s", "sci-fi   90s", "\tSCI-FI\n90S", "sci-fi 90s  "]:
        assert parse(q) == parse("sci-fi 90s")


@pytest.mark.parametrize("q,genres,lo,hi,terms", [
    ("sci-fi 90s", {"scifi"}, 1990, 1999, ()),
    ("action before 1980", {"action"}, None, 1979, ()),
    ("drama since 2010", {"drama"}, 2010, None, ()),
    ("1994-1999 thriller", {"thriller"}, 1994, 1999, ()),
    ("foo bar 1995", set(), None, None, ("foo", "bar", "1995")),
])
def test_parse_expected_value_and_order_free(q, genres, lo, hi, terms):
    p = parse(q)
    assert (set(p.genres), p.year_min, p.year_max, p.terms) == (genres, lo, hi, terms)
    # shuffle whitespace-separated units, keeping "before 1980"-style bounds as one unit; the parse must not depend on order
    units = re.findall(r"(?:before|after|since|until) \d{4}|\S+", q)
    rng = random.Random(7)
    for _ in range(10):
        rng.shuffle(units)
        shuffled = parse(" ".join(units))
        assert (shuffled.genres, shuffled.year_min, shuffled.year_max, sorted(shuffled.terms)) == (p.genres, lo, hi, sorted(terms)), units


# ---- BM25: filters in the parsed query are respected --------------------------------------------------------------
def _catalogue(seed, n=150):
    rng = random.Random(seed)
    movies = rand_movies(rng, n)
    vocab = ["story", "night", "love", "dark", "city", "war", "star", "dream", "road", "ghost"]
    movies = [type(m)(m.item, f"{rng.choice(vocab)} {rng.choice(vocab)} ({m.year})" if m.year else f"{rng.choice(vocab)} {rng.choice(vocab)}",
                      m.year, m.genres) for m in movies]
    tags = {m.item: [rng.choice(vocab + ["pixar", "twist"]) for _ in range(rng.randint(0, 3))] for m in movies}
    return movies, tags, rng


def _passes(m, p):
    if p.years and not (m.year is not None and any(lo <= m.year <= hi for lo, hi in p.years)):
        return False
    return p.genres <= {gkey(g) for g in m.genres}


def _rand_query(rng):
    parts = [rng.choice(["story", "night", "dark", "ghost", "love", "city", "road", "pixar", ""]) for _ in range(rng.randint(0, 2))]
    parts += rng.sample(["sci-fi", "scary", "funny", "animated", "family", "action", "drama", "romance", "90s", "1980s", "00s",
                         "before 1995", "after 1985", "since 2000", "until 1999", "1985-2000"], rng.randint(0, 3))
    rng.shuffle(parts)
    return " ".join(parts)


@pytest.mark.parametrize("seed", range(40))
def test_bm25_results_respect_parsed_filters(seed):
    movies, tags, rng = _catalogue(seed)
    by_id = {m.item: m for m in movies}
    s = Bm25Searcher().index(movies, tags)
    for _ in range(25):
        q = _rand_query(rng)
        p = parse(q)
        k = rng.choice([1, 3, 10, 40, 500])
        out = s.search(q, k)
        if p.empty:
            assert out == [], q
            continue
        assert len(out) == len(set(out)) <= k and set(out) <= set(by_id)
        n_in = sum(_passes(m, p) and (not p.terms or s.scores(p.terms)[n] > 0) for n, m in enumerate(movies))
        # contract: no padding and no unfiltered retry, so every result passes the filter and the list is as long as the matches allow
        assert all(_passes(by_id[i], p) for i in out), (q, out)
        assert len(out) == min(k, n_in), (q, k, n_in)


@pytest.mark.parametrize("seed", range(10))
def test_bm25_deterministic_and_prefix_consistent(seed):
    movies, tags, rng = _catalogue(seed)
    s = Bm25Searcher().index(movies, tags)
    for _ in range(20):
        q = _rand_query(rng)
        assert s.search(q, 30) == Bm25Searcher().index(movies, tags).search(q, 30)
        assert s.search(q, 5) == s.search(q, 30)[:5]


def test_personalised_search_keeps_filter_hits_when_enough():
    for seed in range(10):
        movies, tags, rng = _catalogue(seed)
        by_id = {m.item: m for m in movies}
        s = Bm25Searcher(liked_genres={1: rng.sample(GENRES, 3)}).index(movies, tags)
        for _ in range(25):
            q = _rand_query(rng)
            p = parse(q)
            n_in = sum(_passes(m, p) and (not p.terms or s.scores(p.terms)[n] > 0) for n, m in enumerate(movies))
            if n_in >= 3 and not p.empty:
                assert all(_passes(by_id[i], p) for i in s.search(q, 3, user=1)), (seed, q, n_in)


@pytest.mark.parametrize("seed", range(10))
def test_personalised_search_without_padding_stays_in_filter(seed):
    """Control for the test above: when the filtered set is >= the 50-deep rerank window nothing can leapfrog."""
    movies, tags, rng = _catalogue(seed, 400)
    by_id = {m.item: m for m in movies}
    s = Bm25Searcher(liked_genres={1: rng.sample(GENRES, 3)}).index(movies, tags)
    p = parse("since 1985")
    assert sum(_passes(m, p) for m in movies) >= 60
    assert all(_passes(by_id[i], p) for i in s.search("since 1985", 5, user=1))


# ---- empty / degenerate queries -----------------------------------------------------------------------------------
def _all_searchers(movies, tags, embedder=None):
    class Fake:
        model = "fake"

        def embed(self, texts):
            v = np.ones((len(texts), 4), dtype=np.float32)
            return v / 2

    e = embedder or Fake()
    return [Bm25Searcher().index(movies, tags), DenseSearcher(e).index(movies, tags), HybridSearcher(e).index(movies, tags)]


@pytest.mark.parametrize("q", ["", " ", "\n\t ", "the", "the of and a", "movie film movies", "!!!", "---", "...", "​", "()", "'", "😀"])
def test_empty_or_contentless_query_returns_nothing(q):
    movies, tags, _ = _catalogue(0, 30)
    for s in _all_searchers(movies, tags):
        assert s.search(q, 10) == [], (s.name, q)
        assert s.search(q, 10, user=1) == []


def test_k_zero_negative_and_huge():
    movies, tags, _ = _catalogue(1, 30)
    for s in _all_searchers(movies, tags):
        assert s.search("story", 0) == [] and s.search("story", -5) == []
        out = s.search("story", 10**6)
        assert len(out) == len(set(out)) <= len(movies)


def test_fuzz_queries_never_crash_any_searcher():
    movies, tags, _ = _catalogue(2, 40)
    searchers = _all_searchers(movies, tags)
    for q in list(_fuzz_strings(300))[:300]:
        for s in searchers:
            out = s.search(q, 7)
            assert isinstance(out, list) and len(out) <= 7


def test_empty_catalogue_bm25():
    assert Bm25Searcher().index([], {}).search("anything", 5) == []


@pytest.mark.parametrize("which", [1, 2], ids=["dense", "fused"])
@pytest.mark.xfail(strict=True, reason="BUG: DenseSearcher on an empty catalogue builds a (0, 1) matrix, so any real query vector "
                                       "(dim > 1) raises ValueError in matmul instead of returning []")
def test_empty_catalogue_dense_and_fused(which):
    assert _all_searchers([], {})[which].search("anything", 5) == []


# ---- Ollama down / hostile endpoint, mocked at urlopen ------------------------------------------------------------
class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _patch_urlopen(monkeypatch, behaviour):
    import mlab.search.dense as dense
    monkeypatch.setattr(dense.urllib.request, "urlopen", behaviour)


def _raise(exc):
    def f(*a, **k):
        raise exc
    return f


DOWN = [urllib.error.URLError("connection refused"), ConnectionRefusedError(), TimeoutError(), OSError("net unreachable"),
        urllib.error.HTTPError("http://x", 503, "unavailable", {}, io.BytesIO(b"nope"))]


@pytest.mark.parametrize("exc", DOWN, ids=lambda e: type(e).__name__)
def test_ollama_down_embedder_raises_embed_unavailable(monkeypatch, exc):
    _patch_urlopen(monkeypatch, _raise(exc))
    with pytest.raises(EmbedUnavailable):
        OllamaEmbedder().embed(["x"])


@pytest.mark.parametrize("exc", DOWN, ids=lambda e: type(e).__name__)
def test_ollama_down_fused_equals_bm25(monkeypatch, exc):
    _patch_urlopen(monkeypatch, _raise(exc))
    movies, tags, rng = _catalogue(3, 60)
    h = HybridSearcher(OllamaEmbedder()).index(movies, tags)
    d = DenseSearcher(OllamaEmbedder()).index(movies, tags)
    b = Bm25Searcher().index(movies, tags)
    assert not h.dense_available and not d.available
    for _ in range(30):
        q = _rand_query(rng)
        assert d.search(q, 10) == []
        assert h.search(q, 10) == b.search(q, 10), q


def test_ollama_goes_down_between_index_and_query(monkeypatch):
    movies, tags, rng = _catalogue(4, 40)
    state = {"up": True}

    def urlopen(req, timeout=None):
        if not state["up"]:
            raise urllib.error.URLError("went away")
        n = len(json.loads(req.data)["input"])
        return _Resp(json.dumps({"embeddings": np.random.default_rng(0).random((n, 8)).tolist()}).encode())

    _patch_urlopen(monkeypatch, urlopen)
    h = HybridSearcher(OllamaEmbedder()).index(movies, tags)
    b = Bm25Searcher().index(movies, tags)
    assert h.dense_available
    state["up"] = False
    for q in ["story night", "dark ghost", "love city 90s"]:
        assert h.search(q, 10) == b.search(q, 10)


MALFORMED = {
    "not json": b"<html>proxy error</html>",
    "empty body": b"",
    "missing key": b'{"error": "model not found"}',
    "short list": b'{"embeddings": [[1.0, 0.0]]}',
}


@pytest.mark.parametrize("body", MALFORMED.values(), ids=MALFORMED.keys())
def test_ollama_malformed_200_response_is_soft_failure(monkeypatch, body):
    _patch_urlopen(monkeypatch, lambda req, timeout=None: _Resp(body))
    with pytest.raises(EmbedUnavailable):
        OllamaEmbedder().embed(["a", "b", "c"])
    movies, tags, _ = _catalogue(5, 20)
    assert not DenseSearcher(OllamaEmbedder()).index(movies, tags).available


# Hostile-but-valid JSON the embedder promises to turn into EmbedUnavailable ("fails soft") but does not.
BAD_SHAPES = {
    "top-level list": (b'[[1.0, 0.0], [0.0, 1.0]]', "json.load(r)['embeddings'] on a list raises TypeError, which is not caught"),
    "embeddings null": (b'{"embeddings": null}', "out.extend(None) raises TypeError, which is not caught"),
    "ragged vectors": (b'{"embeddings": [[1.0, 0.0], [1.0]]}', "np.asarray on ragged rows raises ValueError outside the try block"),
    "non-numeric": (b'{"embeddings": [["a", "b"], ["c", "d"]]}', "np.asarray(dtype=float32) raises ValueError outside the try block"),
}


# TypeError is now mapped to EmbedUnavailable; ragged/non-numeric rows still raise ValueError from np.asarray outside the try.
STILL_BROKEN = pytest.mark.xfail(strict=True, reason="BUG: OllamaEmbedder.embed leaks ValueError from np.asarray on malformed-but-valid JSON, "
                                                     "so DenseSearcher.index / HybridSearcher.index crash instead of falling back to BM25")


@pytest.mark.parametrize("body,why", [pytest.param(*v, id=k, marks=[STILL_BROKEN] if k in ("ragged vectors", "non-numeric") else [])
                                      for k, v in BAD_SHAPES.items()])
def test_ollama_hostile_json_shapes_fail_soft(monkeypatch, body, why):
    _patch_urlopen(monkeypatch, lambda req, timeout=None: _Resp(body))
    movies, tags, _ = _catalogue(6, 10)
    with pytest.raises(EmbedUnavailable):
        OllamaEmbedder().embed(["a", "b"])
    assert not HybridSearcher(OllamaEmbedder()).index(movies, tags).dense_available


@pytest.mark.parametrize("seed", range(20))
def test_bm25_orders_by_score_then_popularity(seed):
    movies, tags, rng = _catalogue(seed)
    s = Bm25Searcher().index(movies, tags)
    pos = {m.item: n for n, m in enumerate(movies)}
    for _ in range(20):
        q = " ".join(rng.sample(["story", "night", "dark", "ghost", "love", "city", "road", "pixar", "twist"], rng.randint(1, 3)))
        p = parse(q)
        out = s.search(q, 200)
        sc = s.scores(p.terms)
        keys = [(-sc[pos[i]], -s.pop[pos[i]]) for i in out]
        assert keys == sorted(keys), q


def test_parse_multiple_bounds_take_the_tightest():
    assert parse("since 1990 since 1995").year_min == 1995
    assert parse("after 1990 since 1985").year_min == 1991
    assert parse("before 2000 until 1990").year_max == 1990
    assert parse("before 2000 before 1990").year_max == 1989
    p = parse("1990s since 1995")
    assert (p.year_min, p.year_max) == (1995, 1999)


@pytest.mark.parametrize("seed", range(10))
def test_dense_and_fused_results_respect_parsed_filters(seed):
    movies, tags, rng = _catalogue(seed)
    by_id = {m.item: m for m in movies}
    bm25, dense, fused = _all_searchers(movies, tags)
    for _ in range(25):
        q = _rand_query(rng)
        p = parse(q)
        k = rng.choice([1, 5, 40, 500])
        assert all(_passes(by_id[i], p) for i in dense.search(q, k)), ("dense", q)
        assert all(_passes(by_id[i], p) for i in fused.search(q, k)), ("fused", q)


# ---- parser and filters checked against HAND-WRITTEN expectations (not against parse() itself) -------------------------------
# (query, genre keys, year intervals, ...) written by hand; () = no year filter; lo > hi = matches nothing
INDEPENDENT = [
    ("comedy before 1950s", {"comedy"}, ((0, 1949),)),
    ("comedy before the 90s", {"comedy"}, ((0, 1989),)),
    ("comedy before the 1990s", {"comedy"}, ((0, 1989),)),
    ("drama after the 80s", {"drama"}, ((1990, 9999),)),
    ("drama after the 1980s", {"drama"}, ((1990, 9999),)),
    ("horror since the 70s", {"horror"}, ((1970, 9999),)),
    ("war until the 60s", {"war"}, ((0, 1969),)),
    ("war by 1950", {"war"}, ((0, 1950),)),
    ("action by the 90s", {"action"}, ((0, 1999),)),
    ("comedy 1990-2000s", {"comedy"}, ((1990, 2009),)),
    ("comedy 80s-90s", {"comedy"}, ((1980, 1999),)),
    ("comedy 50s or 90s", {"comedy"}, ((1950, 1959), (1990, 1999))),
    ("drama 1990-1992 2000-2005", {"drama"}, ((1990, 1992), (2000, 2005))),
    ("comedy 1990-1992 1994-1996", {"comedy"}, ((1990, 1992), (1994, 1996))),
    ("between 1990 and 1995 thriller", {"thriller"}, ((1990, 1995),)),
    ("between the 80s and the 90s comedy", {"comedy"}, ((1980, 1999),)),
    ("comedy 20s", {"comedy"}, ()),
    ("comedy before the 20s", {"comedy"}, ()),
    ("scary 1980s 2000s", {"horror"}, ((1980, 1989), (2000, 2009))),
    ("sci-fi 90s since 1995", {"scifi"}, ((1995, 1999),)),
    ("romance 1970s 1990s before 1995", {"romance"}, ((1970, 1979), (1990, 1994))),
    ("western '60s", {"western"}, ((1960, 1969),)),
    ("comedy after 1990", {"comedy"}, ((1991, 9999),)),
    ("comedy 00s", {"comedy"}, ((2000, 2009),)),
    ("comedy before 1950 after 1990", {"comedy"}, ((1991, 1949),)),
]


@pytest.mark.parametrize("q,genres,years", INDEPENDENT, ids=[x[0] for x in INDEPENDENT])
def test_parse_matches_hand_written_expectation(q, genres, years):
    p = parse(q)
    assert (set(p.genres), p.years) == (genres, years)
    assert p.terms == ()  # no stray "before", "the", "s" or "2000s" left behind as search words


_KEYS = {"comedy": "Comedy", "drama": "Drama", "horror": "Horror", "war": "War", "action": "Action", "thriller": "Thriller",
         "romance": "Romance", "western": "Western", "scifi": "Sci-Fi"}


def _grid():
    return [Movie(1 + n, f"Film {n} ({y})", y, (g,)) for n, (y, g) in
            enumerate((y, g) for y in range(1900, 2019) for g in _KEYS.values())]


@pytest.mark.parametrize("q,genres,years", INDEPENDENT, ids=[x[0] for x in INDEPENDENT])
def test_search_returns_exactly_the_hand_written_filter(q, genres, years):
    movies = _grid()

    class Fake:
        model = "fake"

        def embed(self, texts):
            return np.ones((len(texts), 4), dtype=np.float32) / 2

    want = {m.item for m in movies if {_KEYS[g] for g in genres} <= set(m.genres)
            and (not years or any(lo <= m.year <= hi for lo, hi in years))}
    for s in (Bm25Searcher().index(movies, {}), DenseSearcher(Fake()).index(movies, {})):
        assert set(s.search(q, 10_000)) == want, (s.name, q)
    assert bool(want) == (q != "comedy before 1950 after 1990")  # only the contradictory query is empty; the rest select something
