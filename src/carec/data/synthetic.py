"""Synthetic preference matrices.

Two generators:

* ``make_block_matrix`` — the majority–minority (2-block-diagonal) matrix of
  Fedorova, Kitch & Podimata (Def. 2.2 / Def. "Majority-minority matrix"), with a
  *picky* minority group that likes only the target item i* (Def. "Picky Users").
  Ratings are in [0, 1]. The majority block has exact rank ``k_maj`` (taste
  clusters), so a learner whose threshold sits in the singular value gap keeps
  exactly the majority subspace (Prop. "k* = k_maj").
* ``add_taste_overlap`` — breaks disjointness: minority users get small ratings
  on majority items and/or majority users get small ratings on (non-target)
  minority items. Groups are then defined by each user's favourite item, as in
  the paper's appendix "popularity gap" class. The theory no longer applies
  directly — this is the first step along the "user/item representation" axis
  (TA feedback #1).

Everything returned is a ``SyntheticData`` with the true matrix ``R`` and index
arrays for each group, so welfare can be computed against the truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class BlockConfig:
    # majority block
    m_maj: int = 1000          # majority users
    n_maj: int = 40            # majority (popular) items
    k_maj: int = 4             # majority taste clusters = rank of R_maj
    # minority block (excluding the picky group)
    m_min: int = 60            # non-picky minority users
    n_min: int = 20            # minority items other than i*
    k_min: int = 3             # minority taste clusters
    # picky group: users whose only positive rating is the target item i*
    m_picky: int = 10
    picky_rating: tuple[float, float] = (0.6, 1.0)  # r*_{u,i*} ~ U(lo, hi)
    # cluster profiles: each cluster has a favourite item rated 1.0 and
    # ``profile_density`` of its other items rated U(profile_low, profile_high)
    profile_density: float = 0.3
    profile_low: float = 0.1
    profile_high: float = 0.7
    # per-user intensity multiplier s_u ~ U(intensity_low, 1)
    intensity_low: float = 0.5
    # cluster sizes: Dirichlet concentration (large = balanced)
    cluster_concentration: float = 5.0


@dataclass
class SyntheticData:
    R: np.ndarray                       # true preferences R*, shape (m, n)
    maj_users: np.ndarray               # indices of majority users
    min_users: np.ndarray               # minority users that are NOT picky
    picky_users: np.ndarray             # picky group U_{i*}
    maj_items: np.ndarray
    min_items: np.ndarray               # includes the target item
    target_item: int                    # i*
    user_cluster: np.ndarray            # taste-cluster id per user (-1 = picky)
    meta: dict = field(default_factory=dict)

    @property
    def m(self) -> int:
        return self.R.shape[0]

    @property
    def n(self) -> int:
        return self.R.shape[1]

    def groups(self) -> dict[str, np.ndarray]:
        return {
            "majority": self.maj_users,
            "picky": self.picky_users,
            "other_minority": self.min_users,
        }


def _cluster_profiles(k: int, n_items: int, cfg: BlockConfig, rng) -> np.ndarray:
    """k x n_items nonnegative profiles, each with a unique favourite (=1.0).

    Favourites are distinct across clusters when k <= n_items, which keeps the
    profiles linearly independent (rank k) with probability 1.
    """
    if k > n_items:
        raise ValueError(f"k={k} clusters need at least k items, got {n_items}")
    H = np.zeros((k, n_items))
    favs = rng.choice(n_items, size=k, replace=False)
    for c in range(k):
        mask = rng.random(n_items) < cfg.profile_density
        H[c, mask] = rng.uniform(cfg.profile_low, cfg.profile_high, size=mask.sum())
        H[c, favs[c]] = 1.0
    return H


def _cluster_block(m_users: int, k: int, n_items: int, cfg: BlockConfig, rng):
    H = _cluster_profiles(k, n_items, cfg, rng)
    probs = rng.dirichlet(np.full(k, cfg.cluster_concentration))
    # every cluster gets at least one user so rank is exactly k
    assign = np.concatenate([np.arange(k), rng.choice(k, size=m_users - k, p=probs)])
    rng.shuffle(assign)
    s = rng.uniform(cfg.intensity_low, 1.0, size=m_users)
    return s[:, None] * H[assign], assign


def make_block_matrix(cfg: BlockConfig, seed: int) -> SyntheticData:
    rng = np.random.default_rng(seed)
    n_min_total = cfg.n_min + 1  # + target item
    m = cfg.m_maj + cfg.m_min + cfg.m_picky
    n = cfg.n_maj + n_min_total
    R = np.zeros((m, n))

    # majority block: users [0, m_maj), items [0, n_maj)
    R_maj, c_maj = _cluster_block(cfg.m_maj, cfg.k_maj, cfg.n_maj, cfg, rng)
    R[: cfg.m_maj, : cfg.n_maj] = R_maj

    # minority block (non-picky): users after majority, items [n_maj+1, n)
    u0 = cfg.m_maj
    target = cfg.n_maj  # i* is the first minority item
    R_min, c_min = _cluster_block(cfg.m_min, cfg.k_min, cfg.n_min, cfg, rng)
    R[u0 : u0 + cfg.m_min, target + 1 :] = R_min

    # picky users: only rate i*
    p0 = u0 + cfg.m_min
    R[p0:, target] = rng.uniform(*cfg.picky_rating, size=cfg.m_picky)

    user_cluster = np.concatenate([c_maj, cfg.k_maj + c_min, -np.ones(cfg.m_picky, int)])
    data = SyntheticData(
        R=R,
        maj_users=np.arange(cfg.m_maj),
        min_users=np.arange(u0, u0 + cfg.m_min),
        picky_users=np.arange(p0, m),
        maj_items=np.arange(cfg.n_maj),
        min_items=np.arange(cfg.n_maj, n),
        target_item=target,
        user_cluster=user_cluster,
        meta={"generator": "block", "seed": seed, "config": cfg.__dict__.copy()},
    )
    data.meta.update(block_spectrum(data))
    return data


def block_spectrum(data: SyntheticData, tol: float = 1e-9) -> dict:
    """Singular values that define the paper's gaps (on the TRUE matrix)."""
    R = data.R
    R_maj = R[np.ix_(data.maj_users, data.maj_items)]
    min_rows = np.concatenate([data.min_users, data.picky_users])
    R_min = R[np.ix_(min_rows, data.min_items)]
    s_maj = np.linalg.svd(R_maj, compute_uv=False)
    s_min = np.linalg.svd(R_min, compute_uv=False)
    k_maj = int((s_maj > tol * s_maj[0]).sum())
    return {
        "k_maj": k_maj,
        "sigma_kmaj": float(s_maj[k_maj - 1]),      # sigma_{k_maj}(R_maj)
        "sigma1_min": float(s_min[0]),              # sigma_1(R_min)
        "has_gap": bool(s_min[0] < s_maj[k_maj - 1]),
    }


def add_taste_overlap(
    data: SyntheticData,
    seed: int,
    min_on_maj_prob: float = 0.3,
    maj_on_min_prob: float = 0.0,
    max_cross_rating: float = 0.4,
) -> SyntheticData:
    """Partially-overlapping-taste variant (breaks the block structure).

    * each (non-picky minority user, majority item) pair gets a rating
      U(0, max_cross_rating * user's max) with prob ``min_on_maj_prob``;
    * each (majority user, minority item other than i*) pair likewise with
      prob ``maj_on_min_prob``.
    Picky users stay picky and nobody truly likes i* except them, so the
    target group and the intervention are unchanged. Cross ratings are capped
    below each user's own max, so every user's favourite (and group) is kept.
    """
    if not 0 <= max_cross_rating < 1:
        raise ValueError("max_cross_rating must be in [0, 1) to keep favourites")
    rng = np.random.default_rng(seed + 10_000)
    R = data.R.copy()
    row_max = R.max(axis=1)

    nontarget_min_items = data.min_items[data.min_items != data.target_item]
    for users, items, p in (
        (data.min_users, data.maj_items, min_on_maj_prob),
        (data.maj_users, nontarget_min_items, maj_on_min_prob),
    ):
        if p <= 0:
            continue
        mask = rng.random((len(users), len(items))) < p
        vals = rng.uniform(0, max_cross_rating, size=mask.shape) * row_max[users, None]
        sub = R[np.ix_(users, items)]
        R[np.ix_(users, items)] = np.where(mask & (sub == 0), vals, sub)

    out = SyntheticData(
        R=R,
        maj_users=data.maj_users,
        min_users=data.min_users,
        picky_users=data.picky_users,
        maj_items=data.maj_items,
        min_items=data.min_items,
        target_item=data.target_item,
        user_cluster=data.user_cluster,
        meta={
            **data.meta,
            "generator": "block+overlap",
            "overlap": {
                "min_on_maj_prob": min_on_maj_prob,
                "maj_on_min_prob": maj_on_min_prob,
                "max_cross_rating": max_cross_rating,
            },
        },
    )
    return out


def add_niche_mainstream(
    data: SyntheticData,
    seed: int,
    scale: tuple[float, float] = (0.3, 0.7),
) -> SyntheticData:
    """Target-group users who also consume mainstream content.

    Each picky user keeps i* as the strict favourite but additionally gets the
    majority-item ratings of a random majority user, scaled by U(scale).
    ``scale[1]`` must stay below the smallest picky rating so i* remains the
    favourite (appendix "popularity gap" class: groups defined by favourite item).
    This is the setting where popularity bias, not rank truncation, can hide i*.
    """
    rng = np.random.default_rng(seed + 70_000)
    R = data.R.copy()
    t = data.target_item
    if scale[1] >= R[data.picky_users, t].min():
        raise ValueError("scale upper bound must be below every picky user's rating of i*")
    donors = rng.choice(data.maj_users, size=len(data.picky_users))
    s = rng.uniform(*scale, size=len(data.picky_users))
    R[np.ix_(data.picky_users, data.maj_items)] = s[:, None] * R[np.ix_(donors, data.maj_items)]
    out = SyntheticData(
        R=R, maj_users=data.maj_users, min_users=data.min_users, picky_users=data.picky_users,
        maj_items=data.maj_items, min_items=data.min_items, target_item=t, user_cluster=data.user_cluster,
        meta={**data.meta, "generator": data.meta.get("generator", "block") + "+niche_mainstream",
              "niche_mainstream": {"scale": list(scale)}},
    )
    return out


def paper_toy_matrix(m_maj: int = 100, m_min: int = 10) -> SyntheticData:
    """Example "very simple majority-minority matrix" (v1 App., Ex. ex:matrix).

    4 items, binary; m_maj users like item 0, m_maj like item 1, m_min like
    item 2 (the picky item i*), m_min like item 3. Singular value gap is
    (sqrt(m_min), sqrt(m_maj)).
    """
    blocks = [m_maj, m_maj, m_min, m_min]
    m = sum(blocks)
    R = np.zeros((m, 4))
    start = 0
    for j, b in enumerate(blocks):
        R[start : start + b, j] = 1.0
        start += b
    data = SyntheticData(
        R=R,
        maj_users=np.arange(2 * m_maj),
        min_users=np.arange(2 * m_maj + m_min, m),
        picky_users=np.arange(2 * m_maj, 2 * m_maj + m_min),
        maj_items=np.array([0, 1]),
        min_items=np.array([2, 3]),
        target_item=2,
        user_cluster=np.repeat(np.arange(4), blocks),
        meta={"generator": "paper_toy", "m_maj": m_maj, "m_min": m_min},
    )
    data.meta.update(block_spectrum(data))
    return data
