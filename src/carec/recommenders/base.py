"""Common recommender interface.

Every recommender is fit on the *reported* matrix R~ and exposes ``scores()``
(an m x n estimate R^). Top-k selection lives here so that all models share
the same tie-breaking rule.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Recommender(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, R_reported: np.ndarray) -> "Recommender":
        ...

    @abstractmethod
    def scores(self) -> np.ndarray:
        """Estimated preference matrix R^ (m x n)."""

    def recommend_top1(self, rng: np.random.Generator | None = None, rtol: float = 1e-9) -> np.ndarray:
        return top1_popular_tiebreak(self.scores(), rng=rng, rtol=rtol)


def top1_popular_tiebreak(
    S: np.ndarray, rng: np.random.Generator | None = None, rtol: float = 1e-9
) -> np.ndarray:
    """Paper's rule: argmax_i S[u, i]; ties -> largest column l1 norm of S
    (||R^_i||_1, "most popular"); remaining ties -> uniform at random.

    Ties are detected with tolerance rtol * max|S| because truncated-SVD
    reconstructions of all-zero rows are ~1e-16, not exactly 0.
    If rng is None, the remaining ties are broken by lowest index (deterministic).
    """
    m, n = S.shape
    tol = rtol * max(np.abs(S).max(), 1e-300)
    pop = np.abs(S).sum(axis=0)
    pop_tol = rtol * max(pop.max(), 1e-300)
    row_max = S.max(axis=1, keepdims=True)
    is_top = S >= row_max - tol
    out = np.empty(m, dtype=int)

    # fast path: unique argmax
    n_top = is_top.sum(axis=1)
    uniq = n_top == 1
    out[uniq] = np.argmax(is_top[uniq], axis=1)
    for u in np.flatnonzero(~uniq):
        cand = np.flatnonzero(is_top[u])
        p = pop[cand]
        cand = cand[p >= p.max() - pop_tol]
        out[u] = cand[0] if (rng is None or len(cand) == 1) else rng.choice(cand)
    return out
