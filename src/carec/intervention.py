"""Collective interventions: who joins, and what they report.

Naming: in this repo ``alpha`` is the *fraction of majority users* in the
collective (project notation). The paper's alpha (learner's singular-value
threshold) is called ``tau`` everywhere in code.
"""
from __future__ import annotations

import numpy as np

from carec.data.synthetic import SyntheticData

COMPOSITIONS = ("random", "stratified", "concentrated", "heavy", "light")


def select_collective(
    data: SyntheticData,
    alpha: float,
    composition: str = "random",
    seed: int = 0,
) -> np.ndarray:
    """Pick round(alpha * |U_maj|) majority users.

    composition (TA feedback #2: who is in the collective matters):
      random       uniform over majority users
      stratified   same fraction from every majority taste cluster
                   (the paper's toy example: "half of users who like item 1 and
                   half of users who like item 2")
      concentrated fill clusters one at a time, largest cluster first
      heavy        users with the largest total true rating first
      light        users with the smallest total true rating first
    """
    if composition not in COMPOSITIONS:
        raise ValueError(f"unknown composition {composition!r}; choose from {COMPOSITIONS}")
    pool = data.maj_users
    n_sel = int(round(alpha * len(pool)))
    if n_sel <= 0:
        return np.array([], dtype=int)
    rng = np.random.default_rng(seed + 20_000)

    if composition == "random":
        return np.sort(rng.choice(pool, size=n_sel, replace=False))

    if composition in ("heavy", "light"):
        activity = data.meta.get("activity")  # e.g. #training events (real data)
        base = np.asarray(activity)[pool] if activity is not None else data.R[pool].sum(axis=1)
        act = base + rng.random(len(pool)) * 1e-9  # random tie-break
        order = np.argsort(-act if composition == "heavy" else act)
        return np.sort(pool[order[:n_sel]])

    clusters = data.user_cluster[pool]
    ids, sizes = np.unique(clusters, return_counts=True)
    if composition == "stratified":
        chosen = []
        # largest-remainder rounding so the total is exactly n_sel
        quotas = alpha * sizes
        base = np.floor(quotas).astype(int)
        extra = n_sel - base.sum()
        base[np.argsort(-(quotas - base))[:extra]] += 1
        for c, q in zip(ids, base):
            members = pool[clusters == c]
            chosen.append(rng.choice(members, size=min(q, len(members)), replace=False))
        return np.sort(np.concatenate(chosen))

    # concentrated
    chosen = []
    remaining = n_sel
    for c in ids[np.argsort(-sizes)]:
        members = rng.permutation(pool[clusters == c])
        take = members[:remaining]
        chosen.append(take)
        remaining -= len(take)
        if remaining == 0:
            break
    return np.sort(np.concatenate(chosen))


def apply_collective(
    R_true: np.ndarray,
    members: np.ndarray,
    targets: int | np.ndarray,
    eta: float | np.ndarray,
    mode: str = "set",
) -> np.ndarray:
    """Return the reported matrix R~.

    mode="set": members report r~[u, i] = eta for each target i (paper).
    mode="add": members report r*[u, i] + eta.
    ``eta`` may be a scalar or an array broadcastable to (len(members), len(targets))
    (e.g. v1's Goodreads rule eta_u = 2/3 * r*_{u, fav}).
    Multiple targets support the multi-item amplification of TA feedback #3.
    """
    R = R_true.copy()
    targets = np.atleast_1d(targets)
    if len(members) == 0:
        return R
    idx = np.ix_(members, targets)
    eta_arr = np.broadcast_to(np.asarray(eta, dtype=float), (len(members), len(targets)))
    if mode == "set":
        R[idx] = eta_arr
    elif mode == "add":
        R[idx] = R[idx] + eta_arr
    else:
        raise ValueError(f"mode must be 'set' or 'add', got {mode!r}")
    return R
