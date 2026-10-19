import csv
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from mlab.contracts import Movie
from mlab.search import Bm25Searcher, DenseSearcher, EmbedUnavailable, HybridSearcher, OllamaEmbedder, parse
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
    ("20s drama", {"drama"}, 1920, 1929, ()),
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


def test_pad_with_text_matches_outside_filter(tiny):
    s = Bm25Searcher().index(*tiny)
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
