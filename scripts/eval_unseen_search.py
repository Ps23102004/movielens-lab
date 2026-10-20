"""Search checks on a catalogue the parser/BM25 were never tuned on (default: MovieLens 100K, converted).
1) title self-retrieval: query = the title without its year (and ", The"), hit@10 = the film is in the top 10;
2) filter compliance: every query carries a HAND-WRITTEN expected filter (catalogue genre names, year range, optional title
   word) that does not go through the parser. Score of a query = share of returned films inside that expected set; zero results score
   1.0 only when no film in the catalogue satisfies the expected filter, otherwise 0.0. 'hard' queries are ones where the right
   answer is zero or very few results (e.g. "batman 1950s"), so a system that drops or loosens a filter to find something fails them.
No relevance labels: this measures lookup and filter correctness, not whether results suit a vague query.
Usage: python3 scripts/eval_unseen_search.py [data/ml-100k-csv]"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlab.data import load  # noqa: E402
from mlab.search.bm25 import Bm25Searcher  # noqa: E402

K = 10
# (query, expected genres as spelled in the catalogue, year_min, year_max, title word that must appear or None, hard?)
QUERIES = [
    ("comedy 90s", ["Comedy"], 1990, 1999, None, False),
    ("action 1980s", ["Action"], 1980, 1989, None, False),
    ("horror", ["Horror"], None, None, None, False),
    ("children animation", ["Children's", "Animation"], None, None, None, False),
    ("drama 1970s", ["Drama"], 1970, 1979, None, False),
    ("sci-fi 90s", ["Sci-Fi"], 1990, 1999, None, False),
    ("romance comedy", ["Romance", "Comedy"], None, None, None, False),
    ("documentary", ["Documentary"], None, None, None, False),
    ("war 1960s", ["War"], 1960, 1969, None, False),
    ("western", ["Western"], None, None, None, False),
    ("thriller 1990s", ["Thriller"], 1990, 1999, None, False),
    ("musical", ["Musical"], None, None, None, False),
    ("scary 1980s", ["Horror"], 1980, 1989, None, False),
    ("kids animated movies", ["Children's", "Animation"], None, None, None, False),
    ("funny films before 1950", ["Comedy"], None, 1949, None, False),
    ("film noir 1990s", ["Film-Noir"], 1990, 1999, None, False),
    ("crime after 1995", ["Crime"], 1996, None, None, False),
    ("romantic comedy since 1995", ["Romance", "Comedy"], 1995, None, None, False),
    ("animated 1940s", ["Animation"], 1940, 1949, None, False),
    ("mystery until 1950", ["Mystery"], None, 1950, None, False),
    # hard: nothing (or almost nothing) in the catalogue satisfies the filter
    ("batman 1950s", [], 1950, 1959, "batman", True),
    ("zombie 1940s", [], 1940, 1949, "zombie", True),
    ("star 1960s", [], 1960, 1969, "star", True),
    ("western 2000s", ["Western"], 2000, 2009, None, True),
    ("comedy 2010s", ["Comedy"], 2010, 2019, None, True),
    ("sci-fi before 1950", ["Sci-Fi"], None, 1949, None, True),
    ("documentary 1930s", ["Documentary"], 1930, 1939, None, True),
    ("horror 1930s", ["Horror"], 1930, 1939, None, True),
    ("batman 1990s", [], 1990, 1999, "batman", True),
    ("alien 1980s", [], 1980, 1989, "alien", True),
]


def expected(movies, genres, lo, hi, word):
    return {m.item for m in movies if all(g in m.genres for g in genres)
            and (lo is None or (m.year is not None and m.year >= lo)) and (hi is None or (m.year is not None and m.year <= hi))
            and (word is None or word in m.title.lower())}


def score_query(searcher, movies, spec):
    """(#films satisfying the hand-written filter, #returned, #returned inside it, score)."""
    q, genres, lo, hi, word, _ = spec
    exp = expected(movies, genres, lo, hi, word)
    out = searcher.search(q, K)
    inside = sum(i in exp for i in out)
    return len(exp), len(out), inside, (inside / len(out) if out else (1.0 if not exp else 0.0))


def main(d=None):
    d = d or str(Path(__file__).resolve().parent.parent / "data" / "ml-100k-csv")
    _, movies, tags = load(d)
    s = Bm25Searcher().index(movies, tags)
    hits, misses = 0, []
    for m in movies:
        q = re.sub(r",\s*(The|A|An)$", "", re.sub(r"\s*\(\d{4}\)\s*$", "", m.title))
        if m.item in s.search(q, K):
            hits += 1
        else:
            misses.append(m.title)
    print(f"title self-retrieval hit@{K}: {hits}/{len(movies)} = {hits / len(movies):.4f}")
    print("misses:", misses)
    print(f"\nfilter compliance against hand-written expected filters ({len(QUERIES)} queries, k={K})")
    print(f"{'query':<30}{'expected':>9}{'returned':>9}{'inside':>7}{'score':>7}{'short':>7}  hard")
    scores, short, perfect = [], 0, 0
    for spec in QUERIES:
        q, hard = spec[0], spec[5]
        n_exp, n_out, inside, score = score_query(s, movies, spec)
        is_short = n_out < min(K, n_exp)  # matching films exist that the search did not return
        short += is_short
        perfect += score == 1.0
        scores.append(score)
        print(f"{q:<30}{n_exp:>9}{n_out:>9}{inside:>7}{score:>7.2f}{'yes' if is_short else '':>7}  {'hard' if hard else ''}")
    hard_scores = [sc for sc, spec in zip(scores, QUERIES) if spec[5]]
    print(f"\nmean compliance {sum(scores) / len(scores):.3f}, worst {min(scores):.2f}, {perfect}/{len(scores)} queries at 1.00; "
          f"hard queries mean {sum(hard_scores) / len(hard_scores):.3f}; {short} queries returned fewer than min(k, matching films)")


if __name__ == "__main__":
    main(*sys.argv[1:])
