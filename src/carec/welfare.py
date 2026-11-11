"""Welfare metrics, always evaluated on the TRUE matrix R*.

Paper: SW = sum_u r*_{u, rec(u)}. We also report per-group sums, mean
normalized utility (r*_{u,rec} / max_i r*_{u,i}) and hit rate (rec is one of
u's true favourites), plus the engagement-learner utility sum(R~).
"""
from __future__ import annotations

import numpy as np

from carec.data.synthetic import SyntheticData


def user_utilities(R_true: np.ndarray, recs: np.ndarray) -> np.ndarray:
    return R_true[np.arange(R_true.shape[0]), recs]


def welfare_report(
    data: SyntheticData,
    recs: np.ndarray,
    collective: np.ndarray | None = None,
    R_reported: np.ndarray | None = None,
    rtol: float = 1e-9,
) -> dict:
    R = data.R
    util = user_utilities(R, recs)
    best = R.max(axis=1)
    norm = np.divide(util, best, out=np.zeros_like(util), where=best > 0)
    hit = util >= best - rtol * np.maximum(best, 1e-300)

    groups = dict(data.groups())
    groups["all"] = np.arange(data.m)
    if collective is not None:
        coll = np.asarray(collective, dtype=int)
        groups["collective"] = coll
        groups["majority_noncollective"] = np.setdiff1d(data.maj_users, coll)

    out: dict[str, float] = {}
    for g, idx in groups.items():
        if len(idx) == 0:
            out.update({f"sw_{g}": 0.0, f"norm_{g}": np.nan, f"hit_{g}": np.nan})
            continue
        out[f"sw_{g}"] = float(util[idx].sum())
        out[f"norm_{g}"] = float(norm[idx].mean())
        out[f"hit_{g}"] = float(hit[idx].mean())
    out["sw_max_all"] = float(best.sum())
    out["frac_rec_target"] = float((recs == data.target_item).mean())
    if R_reported is not None:
        out["engagement"] = float(np.abs(R_reported).sum())
    return out
