"""Closed-form quantities from Fedorova, Kitch & Podimata (v3 numbering).

Notation map (paper -> code):
  alpha (learner threshold)          -> tau
  sigma_{k_maj}(R*_maj)              -> sigma
  n_bar (# majority items)           -> n_bar
  ||R*_{i*}||_2^2                    -> asv
  AV(R*, U_coll) = max_{i<=n_bar} sum_{u in U_coll} r*_{u,i}  -> av
  kappa = min_{u in U_maj} max_i r*_{u,i}                     -> kappa
  |U_coll|                           -> c

Sufficient conditions (Cor. 3.1 v3 / Cor. 3.2 v1):
  tau > sigma_1(R*_min),  0 < eta < kappa,
  tau^2 < min(sigma^2, eta^2 c + asv) - eta sqrt(n_bar) av.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from carec.data.synthetic import SyntheticData, block_spectrum


@dataclass
class TheoryParams:
    sigma: float
    tau: float
    n_bar: int
    asv: float
    av: float
    kappa: float
    c: int
    sigma1_min: float

    def as_alg1_args(self):
        return (self.sigma, self.tau, self.n_bar, self.asv, self.av, self.kappa, self.c)


def theory_params(data: SyntheticData, collective: np.ndarray, tau: float) -> TheoryParams:
    R = data.R
    spec = block_spectrum(data)
    coll = np.asarray(collective, dtype=int)
    av = float(R[np.ix_(coll, data.maj_items)].sum(axis=0).max()) if len(coll) else 0.0
    return TheoryParams(
        sigma=spec["sigma_kmaj"],
        tau=float(tau),
        n_bar=len(data.maj_items),
        asv=float((R[:, data.target_item] ** 2).sum()),
        av=av,
        kappa=float(R[data.maj_users].max(axis=1).min()),
        c=len(coll),
        sigma1_min=spec["sigma1_min"],
    )


def gap_upper(p: TheoryParams, eta: float) -> float:
    """Right end of G(R*, U_coll, eta); nan if the radicand is negative."""
    rad = min(p.sigma**2, eta**2 * p.c + p.asv) - eta * math.sqrt(p.n_bar) * p.av
    return math.sqrt(rad) if rad > 0 else float("nan")


def f_margin(p: TheoryParams, eta: float) -> float:
    """f(z; eta) of Thm 3.4: > 0 iff the tau-condition of Cor. 3.1 holds."""
    return min(p.sigma**2, eta**2 * p.c + p.asv) - eta * math.sqrt(p.n_bar) * p.av - p.tau**2


def sufficient(p: TheoryParams, eta: float) -> bool:
    return (p.tau > p.sigma1_min) and (0 < eta < p.kappa) and (f_margin(p, eta) > 0)


def sufficient_eta_intervals(p: TheoryParams) -> list[tuple[float, float]]:
    """Exact set {eta : sufficient(p, eta)} as a union of open intervals."""
    if p.tau <= p.sigma1_min or p.c == 0:
        return []
    root_n = math.sqrt(p.n_bar) * p.av
    # (a) sigma^2 - eta*root_n - tau^2 > 0
    hi = p.kappa if root_n == 0 else min(p.kappa, (p.sigma**2 - p.tau**2) / root_n)
    if hi <= 0:
        return []
    # (b) c eta^2 - root_n eta + (asv - tau^2) > 0
    d = root_n**2 + 4 * p.c * (p.tau**2 - p.asv)
    if d < 0:
        return [(0.0, hi)]
    r_lo = (root_n - math.sqrt(d)) / (2 * p.c)
    r_hi = (root_n + math.sqrt(d)) / (2 * p.c)
    out = []
    if r_lo > 0:
        out.append((0.0, min(r_lo, hi)))
    if r_hi < hi:
        out.append((max(r_hi, 0.0), hi))
    return [(a, b) for a, b in out if b > a]


def alg1_eta(sigma, tau, n_bar, asv, av, kappa, c) -> float:
    """Algorithm 1 ("Effective eta Finder"), as written in the paper.

    NB: the authors' notebook (github.com/mckitch24/recsys) returns 0 when
    d < 0; the paper's algorithm returns the midpoint of (N_up/2, N_up). We
    follow the paper.
    """
    root_n = math.sqrt(n_bar) * av
    if c <= 0:
        return 0.0
    n_up = min((sigma**2 - tau**2) / root_n, kappa) if root_n > 0 else kappa
    d = n_bar * av**2 + 4 * c * (tau**2 - asv)
    if d < 0:
        n_lo = n_up / 2
    else:
        n_lo = (root_n + math.sqrt(d)) / (2 * c)
    if n_lo < n_up:
        return (n_lo + n_up) / 2
    if d >= 0:
        n_up = min((root_n - math.sqrt(d)) / (2 * c), n_up)
    if n_up > 0:
        return n_up / 2
    return 0.0


def default_tau(data: SyntheticData, position: float = 0.5) -> float:
    """A threshold inside the honest gap (sigma_1(R_min), sigma_kmaj(R_maj)),
    interpolated geometrically: position=0 -> lower end, 1 -> upper end."""
    spec = block_spectrum(data)
    lo, hi = spec["sigma1_min"], spec["sigma_kmaj"]
    if not lo < hi:
        raise ValueError(f"no singular value gap: sigma1_min={lo:.3g} >= sigma_kmaj={hi:.3g}")
    return float(lo ** (1 - position) * hi**position)
