"""A "world" = true preferences + honest interaction log + group labels.

Synthetic worlds come from the MS1 block generator; the KuaiRec world is built
in ``carec.data.kuairec``. Every world exposes the same fields so the MS2
runner is dataset-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from carec.data.synthetic import (
    BlockConfig,
    SyntheticData,
    add_niche_mainstream,
    add_taste_overlap,
    make_block_matrix,
)
from carec.interactions import InteractionLog, log_from_preferences
from carec.recommenders.svd import TruncatedSVDRecommender
from carec.theory import default_tau


@dataclass
class World:
    data: SyntheticData          # true preferences R (eval users x items) + groups + target
    log: InteractionLog          # honest training log (may cover more users/items than R)
    eval_users: np.ndarray       # log user ids of the rows of data.R
    eval_items: np.ndarray       # log item ids of the columns of data.R
    target_item_log: int         # target id in log item space
    K: float = 5.0               # events per unit preference (synthetic observation model)
    svd_tau: float | None = None
    item_feats: list | None = None
    n_item_feats: int = 0
    welfare_topk: int | None = None   # None: paper's top-1 welfare (synthetic); k: top-k DCG welfare (real data)
    svd_spectrum: np.ndarray | None = None
    info: dict = field(default_factory=dict)


def synthetic_world(cfg: dict, seed: int) -> World:
    bc = dict(cfg["block"])
    if "picky_rating" in bc:
        bc["picky_rating"] = tuple(bc["picky_rating"])
    data = make_block_matrix(BlockConfig(**bc), seed)
    tau = default_tau(data, cfg.get("tau_position", 0.2))
    if cfg.get("overlap"):
        data = add_taste_overlap(data, seed, **cfg["overlap"])
    if cfg.get("niche_mainstream"):
        data = add_niche_mainstream(data, seed, tuple(cfg["niche_mainstream"]["scale"]))
    K = float(cfg.get("K", 5.0))
    log = log_from_preferences(data.R, K, seed)
    data.meta["activity"] = np.bincount(log.users, minlength=data.m)
    idx_u, idx_i = np.arange(data.m), np.arange(data.n)
    return World(data, log, idx_u, idx_i, int(data.target_item), K, tau,
                 info={"n_events": log.n_events, "m": data.m, "n": data.n, **{k: v for k, v in data.meta.items()
                                                                              if k in ("k_maj", "sigma_kmaj", "sigma1_min", "has_gap")}})


class _LowRankSVD:
    """tau rule on the top-q randomized SVD (torch.svd_lowrank, fixed seed)."""

    def __init__(self, tau: float, q: int = 512, niter: int = 10):
        self.tau, self.q, self.niter = tau, q, niter

    def fit(self, X: np.ndarray):
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        T = torch.as_tensor(X, dtype=torch.float32, device=dev)
        torch.manual_seed(0)
        U, s, V = torch.svd_lowrank(T, q=self.q, niter=self.niter)
        k = int((s > self.tau).sum().item())
        if k >= self.q:
            raise RuntimeError(f"all {self.q} computed singular values exceed tau; increase q")
        self.k_ = k
        self.singular_values_ = s.cpu().numpy()
        self.R_hat_ = ((U[:, :k] * s[:k]) @ V[:, :k].T).cpu().numpy()
        return self

    def scores(self):
        return self.R_hat_


class _TorchSVD:
    """Same tau rule as TruncatedSVDRecommender, computed with torch (GPU if available)."""

    def __init__(self, tau: float):
        self.tau = tau

    def fit(self, X: np.ndarray):
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        T = torch.as_tensor(X, dtype=torch.float32, device=dev)
        U, s, Vh = torch.linalg.svd(T, full_matrices=False)
        k = int((s > self.tau).sum().item())
        self.k_ = k
        self.singular_values_ = s.cpu().numpy()
        self.R_hat_ = ((U[:, :k] * s[:k]) @ Vh[:k]).cpu().numpy()
        return self

    def scores(self):
        return self.R_hat_


def svd_tau_for_rank(spectrum: np.ndarray, rank: int) -> float:
    """Threshold between sigma_rank and sigma_{rank+1} of the honest matrix, so the
    honest learner keeps exactly ``rank`` directions (platform's tuned choice)."""
    return float((spectrum[rank - 1] + spectrum[rank]) / 2)


class SVDOnLog:
    """Paper's tau-threshold truncated SVD on the observed count matrix C / K."""

    name = "svd"

    def __init__(self, tau: float, K: float):
        self.tau, self.K = tau, K
        self.history_ = []
        self.fit_seconds_ = 0.0

    def fit(self, log: InteractionLog, val_fn=None):
        import time
        t0 = time.time()
        X = log.dense_counts() / self.K
        if X.size > 5_000_000:
            # Large real-data matrices (KuaiRec 7176 x 10728): randomized SVD on the GPU, top 512
            # triplets, 10 power iterations (~0.2 s). Checked against a float64 LAPACK spectrum:
            # max relative error <= 1.9e-5 on the top 129 singular values, >= 37x smaller than half
            # the gap at every candidate rank (8..128). A full GPU SVD pinned the GPU at ~98%
            # (above the 80% cap) and a full CPU SVD takes 80-150 s per run.
            self.inner = _LowRankSVD(self.tau).fit(X)
        else:
            self.inner = TruncatedSVDRecommender(tau=self.tau).fit(X)
        self.fit_seconds_ = time.time() - t0
        self.history_ = [{"k_star": int(self.inner.k_)}]
        if val_fn is not None:
            self.history_[0].update(val_fn(self))
        return self

    def scores(self):
        return self.inner.scores()

    def describe(self):
        return {"model": "svd", "tau": self.tau, "K": self.K}
