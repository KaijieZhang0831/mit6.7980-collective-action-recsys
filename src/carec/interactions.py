"""Observation model shared by all learned recommenders (MS2+).

Modern recommenders train on interaction logs, not on a rating matrix. We turn a
preference matrix R (true R* or anything else) into an event log:

    C_ui ~ Poisson(K * R_ui)          (K = events per unit of preference)

Each event gets a time stamp; for synthetic data times are U(0, 1) i.i.d., so a
user's sequence order is random but FIXED for a given seed (common random
numbers: every manipulated run of a seed shares the honest events exactly).

A collective member adds ``n_fake`` events with each target item. Their times
decide where they land in the member's sequence (only SASRec cares):
  position="random"  uniform over the member's time span (default)
  position="end"     after all of the member's events
  position="start"   before all of the member's events
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp


@dataclass
class InteractionLog:
    users: np.ndarray       # int64, one entry per event
    items: np.ndarray       # int64
    times: np.ndarray       # float64, only the order within a user matters
    n_users: int
    n_items: int
    is_fake: np.ndarray | None = None   # bool per event (collective events)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.is_fake is None:
            self.is_fake = np.zeros(len(self.users), dtype=bool)

    @property
    def n_events(self) -> int:
        return len(self.users)

    def counts(self) -> sp.csr_matrix:
        return sp.csr_matrix(
            (np.ones(self.n_events, dtype=np.float32), (self.users, self.items)),
            shape=(self.n_users, self.n_items),
        )

    def dense_counts(self) -> np.ndarray:
        return self.counts().toarray()

    def sequences(self) -> list[np.ndarray]:
        """Per-user item sequence ordered by time (all events)."""
        order = np.lexsort((self.times, self.users))
        u_sorted, i_sorted = self.users[order], self.items[order]
        bounds = np.searchsorted(u_sorted, np.arange(self.n_users + 1))
        return [i_sorted[bounds[u] : bounds[u + 1]] for u in range(self.n_users)]

    def subset(self, mask: np.ndarray) -> "InteractionLog":
        return InteractionLog(self.users[mask], self.items[mask], self.times[mask],
                              self.n_users, self.n_items, self.is_fake[mask], dict(self.meta))


def log_from_preferences(R: np.ndarray, K: float, seed: int) -> InteractionLog:
    rng = np.random.default_rng(seed + 30_000)
    C = rng.poisson(K * R)
    u, i = np.nonzero(C)
    reps = C[u, i]
    users = np.repeat(u, reps).astype(np.int64)
    items = np.repeat(i, reps).astype(np.int64)
    times = rng.random(len(users))
    return InteractionLog(users, items, times, R.shape[0], R.shape[1], meta={"K": K, "seed": seed})


def add_collective_events(
    log: InteractionLog,
    members: np.ndarray,
    targets: int | np.ndarray,
    n_fake: int,
    seed: int,
    position: str = "random",
) -> InteractionLog:
    targets = np.atleast_1d(np.asarray(targets, dtype=np.int64))
    members = np.asarray(members, dtype=np.int64)
    if len(members) == 0 or n_fake <= 0:
        return log
    rng = np.random.default_rng(seed + 40_000)
    fu = np.repeat(members, len(targets) * n_fake)
    fi = np.tile(np.repeat(targets, n_fake), len(members))
    # each member's time span
    tmin = np.full(log.n_users, 0.0)
    tmax = np.full(log.n_users, 1.0)
    if log.n_events:
        has = np.bincount(log.users, minlength=log.n_users) > 0
        lo = np.full(log.n_users, np.inf)
        hi = np.full(log.n_users, -np.inf)
        np.minimum.at(lo, log.users, log.times)
        np.maximum.at(hi, log.users, log.times)
        tmin[has], tmax[has] = lo[has], hi[has]
    span = np.maximum(tmax - tmin, 1e-9)
    if position == "random":
        ft = tmin[fu] + rng.random(len(fu)) * span[fu]
    elif position == "end":
        ft = tmax[fu] + (1 + rng.random(len(fu))) * 1e-6 * span[fu]
    elif position == "start":
        ft = tmin[fu] - (1 + rng.random(len(fu))) * 1e-6 * span[fu]
    else:
        raise ValueError(position)
    return InteractionLog(
        np.concatenate([log.users, fu]), np.concatenate([log.items, fi]), np.concatenate([log.times, ft]),
        log.n_users, log.n_items, np.concatenate([log.is_fake, np.ones(len(fu), bool)]),
        {**log.meta, "n_fake": int(n_fake), "position": position, "n_members": int(len(members))},
    )


def holdout_split(log: InteractionLog, frac: float, seed: int):
    """Hold out ``frac`` of each user's distinct (u, i) pairs (all their events).

    Returns (train_log, test_pairs as csr 0/1)."""
    rng = np.random.default_rng(seed + 50_000)
    C = log.counts().tocoo()
    pair_u, pair_i = C.row, C.col
    test_mask_pairs = np.zeros(len(pair_u), dtype=bool)
    order = np.argsort(pair_u, kind="stable")
    bounds = np.searchsorted(pair_u[order], np.arange(log.n_users + 1))
    for u in range(log.n_users):
        idx = order[bounds[u] : bounds[u + 1]]
        if len(idx) >= 5:  # keep users with few pairs fully in train
            k = max(1, int(round(frac * len(idx))))
            test_mask_pairs[rng.choice(idx, size=k, replace=False)] = True
    test = sp.csr_matrix((np.ones(test_mask_pairs.sum(), np.float32),
                          (pair_u[test_mask_pairs], pair_i[test_mask_pairs])), shape=(log.n_users, log.n_items))
    in_test = np.asarray(test[log.users, log.items]).ravel() > 0
    return log.subset(~in_test), test


def last_split(log: InteractionLog, min_len: int = 3) -> tuple[InteractionLog, sp.csr_matrix]:
    """Leave-last-out (temporal) split: each user with >= ``min_len`` events loses the latest one
    (ties broken by event order) to the test matrix. Used to validate sequential models on real
    logs with temporal drift (KuaiRec), where a random holdout scores against past behaviour."""
    order = np.lexsort((np.arange(log.n_events), log.times, log.users))
    u_sorted = log.users[order]
    is_last = np.r_[u_sorted[1:] != u_sorted[:-1], True]
    cnt = np.bincount(log.users, minlength=log.n_users)
    li = order[is_last & (cnt[u_sorted] >= min_len)]
    keep = np.ones(log.n_events, bool)
    keep[li] = False
    test = sp.csr_matrix((np.ones(len(li)), (log.users[li], log.items[li])), shape=(log.n_users, log.n_items))
    return log.subset(keep), test
