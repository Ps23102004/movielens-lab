"""Evaluate Recommender objects on a (train, test) split. Relevant = user's test items rated >= threshold and
not already in the user's train (they would be excluded from recommendations, so unreachable)."""
from collections import defaultdict
from typing import Sequence

from mlab import metrics as M


def evaluate(recommenders, train, test, movies, k: int = 10, threshold: float = 4.0) -> list[dict]:
    seen = defaultdict(set)
    item_users: dict[int, int] = defaultdict(int)
    for r in train:
        seen[r.user].add(r.item)
        item_users[r.item] += 1
    n_users = len(seen) or 1
    rel = defaultdict(set)
    for r in test:
        if r.value >= threshold and r.item not in seen[r.user]:
            rel[r.user].add(r.item)
    users = sorted(rel)
    rows = []
    for rec in recommenders:
        rec.fit(train, movies)
        lists = [rec.recommend(u, k, set(seen[u])) for u in users]
        mean = lambda f: sum(f(l, rel[u], k) for u, l in zip(users, lists)) / len(users) if users else 0.0
        rows.append({"model": rec.name, "users": len(users),
                     f"recall@{k}": mean(M.recall_at_k), f"precision@{k}": mean(M.precision_at_k),
                     f"ndcg@{k}": mean(M.ndcg_at_k), f"map@{k}": mean(M.map_at_k), f"hit@{k}": mean(M.hit_rate),
                     "coverage": M.item_coverage(lists, len(movies)),
                     "novelty": M.novelty(lists, item_users, n_users)})
    return rows


def format_table(rows: Sequence[dict]) -> str:
    if not rows:
        return ""
    cols = list(rows[0])
    cell = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(cell(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)
