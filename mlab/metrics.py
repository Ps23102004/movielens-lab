"""Ranking metrics for one user's ranked list `recs` against a set of relevant item ids. Binary relevance.
Duplicates in `recs` are collapsed (first occurrence kept) before cutting at k."""
import math
from typing import Iterable, Sequence


def _topk(recs: Sequence[int], k: int) -> list[int]:
    seen, out = set(), []
    for i in recs:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out[:k]


def hit_rate(recs, relevant: set[int], k: int) -> float:
    return float(any(i in relevant for i in _topk(recs, k)))


def recall_at_k(recs, relevant: set[int], k: int) -> float:
    return sum(i in relevant for i in _topk(recs, k)) / len(relevant) if relevant else 0.0


def precision_at_k(recs, relevant: set[int], k: int) -> float:
    # denominator is k (not len(recs)): returning fewer than k items is penalised
    return sum(i in relevant for i in _topk(recs, k)) / k if k > 0 else 0.0


def ndcg_at_k(recs, relevant: set[int], k: int) -> float:
    dcg = sum(1 / math.log2(r + 2) for r, i in enumerate(_topk(recs, k)) if i in relevant)
    idcg = sum(1 / math.log2(r + 2) for r in range(min(len(relevant), k)))
    return dcg / idcg if idcg else 0.0


def map_at_k(recs, relevant: set[int], k: int) -> float:
    """AP@k = sum_{hits at rank r} precision@r / min(|relevant|, k)."""
    hits, s = 0, 0.0
    for r, i in enumerate(_topk(recs, k), 1):
        if i in relevant:
            hits += 1
            s += hits / r
    d = min(len(relevant), k)
    return s / d if d else 0.0


def item_coverage(all_recs: Iterable[Sequence[int]], n_catalogue: int) -> float:
    """Share of the catalogue appearing in at least one user's list."""
    return len({i for rs in all_recs for i in rs}) / n_catalogue if n_catalogue else 0.0


def novelty(all_recs: Iterable[Sequence[int]], item_users: dict[int, int], n_users: int) -> float:
    """Mean self-information -log2(p(item)) over all recommended slots, p = share of train users who rated it.
    Items never rated in train get p = 1/n_users (a floor, avoids infinity). Higher = less popular."""
    vals = [-math.log2(max(item_users.get(i, 0), 1) / n_users) for rs in all_recs for i in rs]
    return sum(vals) / len(vals) if vals else 0.0
