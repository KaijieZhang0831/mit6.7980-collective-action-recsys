"""Truncated-SVD recommender = the paper's "tau-loss tolerant learner".

k* = min k s.t. sigma_{k+1}(R~) <= tau  (number of singular values > tau),
R^ = sum_{j<=k*} sigma_j u_j v_j^T.
(Paper calls the threshold alpha; renamed to tau here to avoid clashing with
the collective fraction.)
"""
from __future__ import annotations

import numpy as np

from carec.recommenders.base import Recommender


class TruncatedSVDRecommender(Recommender):
    name = "svd"

    def __init__(self, tau: float | None = None, rank: int | None = None):
        if (tau is None) == (rank is None):
            raise ValueError("give exactly one of tau (threshold rule) or rank (fixed)")
        self.tau = tau
        self.fixed_rank = rank

    def fit(self, R_reported: np.ndarray) -> "TruncatedSVDRecommender":
        U, s, Vt = np.linalg.svd(R_reported, full_matrices=False)
        self.singular_values_ = s
        if self.fixed_rank is not None:
            k = int(self.fixed_rank)
        else:
            k = int((s > self.tau).sum())
        self.k_ = k
        self.R_hat_ = (U[:, :k] * s[:k]) @ Vt[:k]
        return self

    def scores(self) -> np.ndarray:
        return self.R_hat_
