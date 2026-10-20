"""Poor man's mutation test: break one line at a time in a throwaway copy of the repo and require the suite to fail.
A mutant that survives means the tests do not guard that line. Usage: python3 scripts/mutation_check.py [-j N]
Killed = pytest exit code 1 (tests failed). Exit codes 2-5 (collection/usage/internal error) and timeouts prove nothing."""
import os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

MUTANTS = [
    # --- splits / leakage
    ("mlab/split.py", "[r for r in rs if r.ts > cutoff]", "[r for r in rs if r.ts >= cutoff]", "global split: test overlaps train at the cutoff"),
    ("mlab/split.py", "[r for r in rs if r.ts <= cutoff]", "[r for r in rs if r.ts < cutoff]", "global split: ties at cutoff dropped from train"),
    ("mlab/split.py", "rs = sorted(dedupe_latest(ratings), key=lambda r: r.ts)", "rs = sorted(dedupe_latest(ratings), key=lambda r: -r.ts)", "global split: time order reversed"),
    ("mlab/split.py", "test.append(rs[-1])", "test.append(rs[0])", "leave-last-out picks earliest rating"),
    ("mlab/split.py", "key=lambda r: (r.ts, r.item))", "key=lambda r: (r.item, r.ts))", "leave-last-out sorts by item before time"),
    ("mlab/split.py", "if len(rs) < 2:", "if len(rs) < 1:", "leave-last-out empties single-rating users' train"),
    ("mlab/data.py", "r.ts >= best[k].ts", "r.ts <= best[k].ts", "dedupe keeps the earliest rating"),
    ("mlab/data.py", "r.ts >= best[k].ts", "r.ts > best[k].ts", "dedupe: earlier input wins ties"),
    # --- metrics
    ("mlab/metrics.py", "for r, i in enumerate(_topk(recs, k)) if i in relevant)", "for r, i in enumerate(_topk(recs, k)) if True)", "ndcg counts non-relevant hits"),
    ("mlab/metrics.py", "/ len(relevant) if relevant else 0.0", "/ k if relevant else 0.0", "recall divides by k"),
    ("mlab/metrics.py", "i in relevant for i in _topk(recs, k)) / k if k > 0", "i in relevant for i in _topk(recs, k)) / max(len(recs), 1) if k > 0", "precision divides by len(recs)"),
    ("mlab/metrics.py", "range(min(len(relevant), k)))", "range(len(relevant)))", "ndcg ideal ignores k"),
    ("mlab/metrics.py", "1 / math.log2(r + 2) for r, i in", "1 / math.log2(r + 3) for r, i in", "ndcg discount off by one"),
    ("mlab/metrics.py", "d = min(len(relevant), k)", "d = len(relevant)", "map denominator ignores k"),
    ("mlab/metrics.py", "        if i not in seen:", "        if True:", "duplicates in recs inflate metrics"),
    ("mlab/metrics.py", "return float(any(i in relevant", "return float(all(i in relevant", "hit_rate requires every item to hit"),
    ("mlab/metrics.py", "hits += 1\n            s += hits / r", "hits += 1\n            s += 1 / r", "map uses 1/r instead of precision@r"),
    ("mlab/evaluate.py", "if r.value >= threshold and r.item not in seen[r.user]:", "if r.value >= threshold:", "evaluate: seen items count as relevant"),
    ("mlab/evaluate.py", "if r.value >= threshold and", "if r.value > threshold and", "evaluate: threshold boundary excluded"),
    # --- recommenders
    ("mlab/baselines.py", "return [i for i in self._order if i not in exclude][:k]", "return [i for i in self._order][:k]", "popularity ignores exclude"),
    ("mlab/baselines.py", "pool = [i for i in self._items if i not in exclude]", "pool = [i for i in self._items]", "random ignores exclude"),
    ("mlab/recommenders/base.py", "        if exclude:\n            order = order[~np.isin(self.items[order], list(exclude))]", "        if False:\n            order = order[~np.isin(self.items[order], list(exclude))]", "base ranking drops the exclude filter"),
    ("mlab/recommenders/base.py", "order = order[~np.isin(", "order = order[np.isin(", "base ranking keeps only excluded items"),
    ("mlab/recommenders/base.py", "s[self.n_ratings == 0] = -np.inf", "s[self.n_ratings == 0] = np.inf", "unrated items ranked first"),
    ("mlab/recommenders/base.py", "order = np.lexsort((self.items, -self.pop, -s))", "order = np.lexsort((self.items, -self.pop, s))", "ranking ascending by score"),
    ("mlab/recommenders/base.py", "(self.R >= POSITIVE).sum(axis=0)", "(self.R != 0).sum(axis=0)", "recommender popularity counts low ratings"),
    ("mlab/baselines.py", "for r in train if r.value >= POSITIVE)", "for r in train)", "popularity baseline counts low ratings"),
    ("mlab/recommenders/base.py", "d = np.where(r >= POSITIVE, 1.0, -1.0)", "d = np.zeros_like(r)", "constant-rating users get no signal"),
    ("mlab/recommenders/knn.py", "np.fill_diagonal(S, 0.0)", "pass", "item-knn: item is its own neighbour"),
    ("mlab/recommenders/knn.py", "S /= norm[None, :]", "pass", "item-knn similarity not symmetric"),
    ("mlab/recommenders/als.py", "rng = np.random.default_rng(self.seed)", "rng = np.random.default_rng()", "als ignores its seed"),
    ("mlab/recommenders/als.py", "rhs = Y.T @ (M.data[a:b] - self.mu)", "rhs = Y.T @ M.data[a:b]", "als-explicit forgets the global mean"),
    ("mlab/recommenders/hybrid.py", "s[order] += w / (self.rrf_k + np.arange(1, len(order) + 1))", "s[order] += w / (self.rrf_k - np.arange(1, len(order) + 1))", "hybrid rrf rewards bad ranks"),
    # --- search
    ("mlab/search/bm25.py", "mask = self._mask(p)", "mask = np.ones(len(self.movies), dtype=bool)", "bm25 drops all filters"),
    ("mlab/search/bm25.py", "hit = s > 0 if p.terms else np.ones_like(mask)", "hit = np.ones_like(mask)", "bm25 returns non-matching text"),
    ("mlab/search/bm25.py", "cand[np.lexsort((-self.pop[cand], -s[cand]))]", "cand[np.lexsort((-self.pop[cand], s[cand]))]", "bm25 ranks worst match first"),
    ("mlab/search/base.py", "p.genres <= g for g in self.gkeys", "bool(p.genres & g) for g in self.gkeys", "genre filter is any-of, not all-of"),
    ("mlab/search/base.py", "ok |= (self.years >= lo) & (self.years <= hi)", "ok |= (self.years > lo) & (self.years <= hi)", "year interval lower end exclusive"),
    ("mlab/search/base.py", "ok |= (self.years >= lo) & (self.years <= hi)", "ok |= (self.years >= lo) & (self.years < hi)", "year interval upper end exclusive"),
    ("mlab/search/base.py", "ok = np.zeros(len(self.movies), dtype=bool)", "ok = np.ones(len(self.movies), dtype=bool)", "year filter admits every movie"),
    ("mlab/search/query.py", "MIN_YEAR, MAX_YEAR = 0, 9999", "MIN_YEAR, MAX_YEAR = -1, 9999", "year-less movies pass an upper-bound-only filter"),
    ("mlab/search/query.py", "uppers.append(lo - 1)", "uppers.append(lo)", "'before 1980' includes 1980"),
    ("mlab/search/query.py", "lowers.append(hi + 1)", "lowers.append(lo)", "'after the 80s' includes the 80s"),
    ("mlab/search/query.py", "(before|until|after|since|by)", "(until|after|since|by)", "'before YEAR' no longer recognised"),
    ("mlab/search/query.py", r"(before|until|after|since|by)\s+(?:the\s+)?", r"(before|until|after|since|by)\s+", "'the' after a bound word not skipped"),
    ("mlab/search/query.py", "if out and a <= out[-1][1] + 1:", "if out and a <= MAX_YEAR:", "non-contiguous periods merge into a hull"),
    ("mlab/search/query.py", "max(a, max(lowers, default=MIN_YEAR))", "max(a, min(lowers, default=MIN_YEAR))", "lower bounds take the loosest"),
    ("mlab/search/query.py", "min(b, min(uppers, default=MAX_YEAR))", "min(b, max(uppers, default=MAX_YEAR))", "upper bounds take the loosest"),
    ("mlab/search/query.py", "_PER = r\"(?:(?:1[89]\\d|20[0-2])0'?s|", "_PER = r\"(?:", "four-digit decades not recognised"),
    ("mlab/search/query.py", "    if d[0] == \"2\":", "    if False:", "20s guessed as 1920s"),
    ("mlab/search/query.py", "return Parsed(tuple(plain), frozenset(), years)", "return Parsed(tuple(plain), frozenset(), ())", "title match drops the year filter"),
    ("mlab/search/base.py", "if k <= 0 or not query.strip():", "if not query.strip():", "negative k not rejected"),
    ("mlab/search/bm25.py", "pad_outside_filter: bool = False", "pad_outside_filter: bool = True", "bm25 pads past the filter by default"),
    ("mlab/search/query.py", "(toks, toks[1:] if toks and toks[0] in ARTICLES else [])", "(toks, [])", "title keys lose the article-less spelling"),
    ("mlab/recommenders/base.py", "W.data[a:b] = np.where(r < POSITIVE, np.minimum(d, 0.0), d)", "W.data[a:b] = d", "below-3.5 rating can be a positive weight"),
    ("mlab/recommenders/base.py", "d = np.where(r >= POSITIVE, 1.0, -1.0)", "d = np.ones_like(r)", "constant low ratings count as liked"),
    ("mlab/recommenders/als.py", "min_rating: float = POSITIVE", "min_rating: float = 0.0", "implicit ALS counts 1-star as an interaction"),
    ("mlab/search/dense.py", "except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:", "except (ValueError, KeyError, TypeError, http.client.HTTPException) as e:", "ollama down is not caught"),
    ("mlab/search/dense.py", "order = order[self._mask(p)[order]]", "order = order", "dense ignores filters"),
    ("mlab/search/dense.py", "if len(out) != len(texts):", "if False:", "embedding count mismatch accepted"),
    ("mlab/search/hybrid.py", "if self._parsed(query).terms:", "if True:", "fused embeds pure-filter queries"),
    ("mlab/search/hybrid.py", "return sorted(score, key=lambda i: -score[i])[:depth]", "return sorted(score, key=lambda i: score[i])[:depth]", "fused ranks worst first"),
    ("mlab/search/text.py", "if not unicodedata.combining(c))", "if True)", "accents not folded"),
]


def pytest_cmd():
    return [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"]


IGNORE = shutil.ignore_patterns(".git", ".venv*", ".serena", ".claude", "data", "__pycache__", ".pytest_cache", "*.pyc")


def run_mutant(root, mutant):
    path, old, new, why = mutant
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(root, tmp + "/r", ignore=IGNORE)
        f = f"{tmp}/r/{path}"
        src = open(f, encoding="utf-8").read()
        if src.count(old) != 1:  # exactly one hit, or we may be mutating the wrong line
            return "STALE", path, why, f"pattern found {src.count(old)}x"
        open(f, "w", encoding="utf-8").write(src.replace(old, new, 1))
        try:
            r = subprocess.run(pytest_cmd(), cwd=f"{tmp}/r", capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return "TIMEOUT", path, why, ""
        # 1 = tests failed; 2-5 = collection/usage/internal errors, which prove nothing about the tests
        return ("killed" if r.returncode == 1 else "SURVIVED"), path, why, f"exit {r.returncode}"


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    jobs = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 4
    base = subprocess.run(pytest_cmd(), cwd=root, capture_output=True, text=True)
    if base.returncode != 0:  # a mutant only counts as killed against a green baseline
        sys.exit("baseline suite is not green; refusing to run mutants\n" + base.stdout[-800:])
    with ThreadPoolExecutor(jobs) as ex:
        results = list(ex.map(lambda m: run_mutant(root, m), MUTANTS))
    for status, path, why, note in results:
        print(f"{status:8}", path, "-", why, f"({note})" if status != "killed" else "")
    survived = [r for r in results if r[0] != "killed"]
    print(f"\n{len(MUTANTS) - len(survived)}/{len(MUTANTS)} mutants killed")
    sys.exit(1 if survived else 0)


if __name__ == "__main__":
    main()
