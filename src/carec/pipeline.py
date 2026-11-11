"""One simulation trial: R* -> (collective) -> R~ -> recommender -> welfare on R*."""
from __future__ import annotations

from typing import Callable

import numpy as np

from carec.data.synthetic import SyntheticData
from carec.intervention import apply_collective
from carec.recommenders import Recommender, TruncatedSVDRecommender
from carec.welfare import user_utilities, welfare_report


def run_trial(
    data: SyntheticData,
    collective: np.ndarray,
    eta: float,
    make_recommender: Callable[[], Recommender],
    targets: int | np.ndarray | None = None,
    mode: str = "set",
    tie_seed: int | None = 0,
    baseline_util: np.ndarray | None = None,
    return_util: bool = False,
) -> dict:
    """If ``baseline_util`` (per-user true utility under honest reporting) is
    given, also report Pareto statistics relative to it."""
    targets = data.target_item if targets is None else targets
    R_rep = apply_collective(data.R, collective, targets, eta, mode=mode) if eta > 0 else data.R
    rec = make_recommender().fit(R_rep)
    rng = None if tie_seed is None else np.random.default_rng(tie_seed)
    recs = rec.recommend_top1(rng=rng)
    out = welfare_report(data, recs, collective=collective, R_reported=R_rep)
    out["eta"] = float(eta)
    out["collective_size"] = int(len(collective))
    if isinstance(rec, TruncatedSVDRecommender):
        out["k_star"] = rec.k_
    util = user_utilities(data.R, recs)
    if baseline_util is not None:
        tol = 1e-9
        worse = util < baseline_util - tol
        better = util > baseline_util + tol
        out["n_worse"] = int(worse.sum())
        out["n_better"] = int(better.sum())
        out["n_worse_majority"] = int(worse[data.maj_users].sum())
        out["sw_gain"] = float(util.sum() - baseline_util.sum())
        # success: Pareto improvement with a strict gain for the target group
        out["pareto_success"] = bool(out["n_worse"] == 0 and better[data.picky_users].any())
        # weaker: target group gains and total welfare strictly rises
        out["net_success"] = bool(out["sw_gain"] > tol and better[data.picky_users].any())
    if return_util:
        out["_util"] = util
    return out


def honest_utilities(data: SyntheticData, make_recommender: Callable[[], Recommender], tie_seed: int | None = 0):
    rec = make_recommender().fit(data.R)
    rng = None if tie_seed is None else np.random.default_rng(tie_seed)
    return user_utilities(data.R, rec.recommend_top1(rng=rng))


def svd_factory(tau: float) -> Callable[[], Recommender]:
    return lambda: TruncatedSVDRecommender(tau=tau)
