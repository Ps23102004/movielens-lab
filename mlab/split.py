"""Splits. global_time_split has no time leakage; leave_last_out does not (other users' later ratings stay in train). Both dedupe (user,item) first, keeping the latest rating."""
from collections import defaultdict
from typing import Sequence

from mlab.contracts import Rating
from mlab.data import dedupe_latest


def global_time_split(ratings: Sequence[Rating], test_frac: float = 0.2) -> tuple[list[Rating], list[Rating]]:
    """Cutoff = ts of the last train row in time order; train has ts <= cutoff, test has ts > cutoff strictly.
    Ties at the cutoff go to train, so the test fraction can be smaller than asked (never larger)."""
    if not 0 < test_frac < 1:
        raise ValueError(f"test_frac must be in (0, 1), got {test_frac}")
    rs = sorted(dedupe_latest(ratings), key=lambda r: r.ts)
    if not rs:
        return [], []
    cutoff = rs[max(0, int(len(rs) * (1 - test_frac)) - 1)].ts
    return [r for r in rs if r.ts <= cutoff], [r for r in rs if r.ts > cutoff]


def leave_last_out(ratings: Sequence[Rating]) -> tuple[list[Rating], list[Rating]]:
    """Each user's latest rating (ties: highest item id) is test; the rest is train.
    Users with a single rating stay entirely in train. Note train of user A may be later than test of user B:
    this split is per-user chronological, not global."""
    by_user: dict[int, list[Rating]] = defaultdict(list)
    for r in dedupe_latest(ratings):
        by_user[r.user].append(r)
    train, test = [], []
    for u in sorted(by_user):
        rs = sorted(by_user[u], key=lambda r: (r.ts, r.item))
        if len(rs) < 2:
            train += rs
        else:
            train += rs[:-1]
            test.append(rs[-1])
    return train, test
