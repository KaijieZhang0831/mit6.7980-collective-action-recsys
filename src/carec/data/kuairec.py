"""KuaiRec world (Gao et al. 2022, https://kuairec.com/).

* Evaluation users/items = the fully observed small matrix (1411 users x 3327 videos).
  True preference R*_ui = clip(watch_ratio_ui, 0, cap) / cap  (cap = 2: watch_ratio >= 2
  is KuaiRec's usual "like" threshold). The few missing cells get the user's median.
* Training log = ALL big-matrix impressions with watch_ratio >= pos_threshold (all 7176 users,
  all 10728 videos; organic, popularity-biased exposure), ordered by timestamp. KuaiRec excludes
  the small-matrix block (small users x small videos) from the big matrix, so eval users' history
  lies on other videos; recommendation candidates and welfare are restricted to the 3327 small videos.
* ``reveal_frac`` > 0 (used from 2026-11-10): because of that excluded block, eval users had NO
  training event on any eval video, so a collective's fake events were the only eval-user x
  eval-video links and pushed i* to almost every eval user regardless of preferences. We now add
  a random ``reveal_frac`` share of each eval user's small-matrix positives (watch_ratio >=
  pos_threshold, with their small-matrix timestamps) to the training log, never on any of the
  target videos. Revealed items are "seen": excluded from recommendations and from welfare.
* Target i*: a video that is unpopular in the training log but that a small group of
  small-matrix users truly ranks in their top ``group_quantile`` fraction. One target per
  "seed" (different seeds = different target videos), chosen deterministically.
* Taste clusters for the collective-composition rules: k-means on users' category mix.

Preprocessed arrays are cached in ``data/kuairec/cache.npz``.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from carec.data.synthetic import SyntheticData
from carec.interactions import InteractionLog

ROOT_DIRS = ["KuaiRec 2.0/data", "KuaiRec/data", "data", "."]


def _find(base: Path, name: str) -> Path:
    for d in ROOT_DIRS:
        p = base / d / name
        if p.exists():
            return p
    hits = list(base.rglob(name))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"{name} not found under {base}")


def _kmeans(X: np.ndarray, k: int, seed: int, iters: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        newC = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return lab


def load_kuairec(base: str | Path, pos_threshold: float = 2.0, cap: float = 2.0) -> dict:
    base = Path(base)
    cache = base / f"cache_pos{pos_threshold}_cap{cap}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    small = pd.read_csv(_find(base, "small_matrix.csv"))
    big = pd.read_csv(_find(base, "big_matrix.csv"), usecols=["user_id", "video_id", "timestamp", "watch_ratio"])
    cats = pd.read_csv(_find(base, "item_categories.csv"))

    eval_users = np.sort(small.user_id.unique())
    eval_items = np.sort(small.video_id.unique())
    # true preferences on the small matrix
    piv = small.pivot_table(index="user_id", columns="video_id", values="watch_ratio", aggfunc="mean")
    piv = piv.reindex(index=eval_users, columns=eval_items)
    missing = int(piv.isna().sum().sum())
    piv = piv.apply(lambda r: r.fillna(r.median()), axis=1)
    R = (np.clip(piv.values, 0, cap) / cap).astype(np.float32)

    # training log: whole big matrix, positives only
    b = big[big.watch_ratio >= pos_threshold].copy()
    b = b.dropna(subset=["timestamp"])
    log_users = np.sort(big.user_id.unique())
    log_items = np.sort(np.union1d(big.video_id.unique(), eval_items))
    u_index = {u: j for j, u in enumerate(log_users)}
    i_index = {i: j for j, i in enumerate(log_items)}
    lu = b.user_id.map(u_index).values.astype(np.int64)
    li = b.video_id.map(i_index).values.astype(np.int64)
    lt = b.timestamp.values.astype(np.float64)
    eval_users_log = np.array([u_index[u] for u in eval_users], dtype=np.int64)
    eval_items_log = np.array([i_index[i] for i in eval_items], dtype=np.int64)
    overlap = int(((b.user_id.isin(eval_users)) & (b.video_id.isin(eval_items))).sum())

    # item categories (list like "[8]" or "[27, 9]") for all log items
    cats = cats.set_index("video_id").reindex(log_items)
    feat = [ast.literal_eval(x) if isinstance(x, str) else [] for x in cats["feat"].values]
    n_cat = max((max(f) for f in feat if f), default=0) + 1
    feat = [f if f else [0] for f in feat]

    out = dict(R=R, eval_users=eval_users, eval_items=eval_items, log_users=log_users, log_items=log_items,
               eval_users_log=eval_users_log, eval_items_log=eval_items_log, block_overlap=np.array(overlap),
               lu=lu, li=li, lt=lt, n_cat=np.array(n_cat),
               feat=np.array(feat, dtype=object), missing_small=np.array(missing),
               n_big_rows=np.array(len(big)), n_small_rows=np.array(len(small)))
    np.savez(cache, **out)
    return out


def small_positives(base: str | Path, raw: dict, pos_threshold: float) -> dict:
    """Small-matrix positives (eval-space user/item index, timestamp); cached."""
    base = Path(base)
    cache = base / f"small_pos{pos_threshold}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    small = pd.read_csv(_find(base, "small_matrix.csv"), usecols=["user_id", "video_id", "timestamp", "watch_ratio"])
    small = small[small.watch_ratio >= pos_threshold]
    small = small.groupby(["user_id", "video_id"], as_index=False).agg(timestamp=("timestamp", "min"))
    ui = {u: j for j, u in enumerate(raw["eval_users"])}
    ii = {i: j for j, i in enumerate(raw["eval_items"])}
    t = small.timestamp.values.astype(np.float64)
    if np.isnan(t).any():  # fill with the user's median small-matrix time
        med = small.groupby("user_id").timestamp.transform("median").values
        t = np.where(np.isnan(t), med, t)
        t = np.where(np.isnan(t), np.nanmedian(t), t)
    out = dict(u=small.user_id.map(ui).values.astype(np.int64), i=small.video_id.map(ii).values.astype(np.int64), t=t)
    np.savez(cache, **out)
    return out


def pick_targets(raw: dict, n_targets: int, pop_quantile: float, group_quantile: float,
                 group_size: tuple[int, int], seed: int = 0) -> list[dict]:
    """Deterministic list of (target item, target group) candidates."""
    R = raw["R"]
    n_items = R.shape[1]
    pop_log = np.bincount(raw["li"], minlength=len(raw["log_items"]))
    pop = pop_log[raw["eval_items_log"]]
    # users' true top `group_quantile` threshold
    thr = np.quantile(R, 1 - group_quantile, axis=1)
    lovers = (R >= thr[:, None]) & (R > 0)
    # how many eval users already have a positive training event with the item
    seen = np.zeros_like(R, dtype=bool)
    pos_u = {u: j for j, u in enumerate(raw["eval_users_log"])}
    pos_i = {i: j for j, i in enumerate(raw["eval_items_log"])}
    m = np.isin(raw["lu"], raw["eval_users_log"]) & np.isin(raw["li"], raw["eval_items_log"])
    if m.any():
        seen[np.fromiter((pos_u[u] for u in raw["lu"][m]), int), np.fromiter((pos_i[i] for i in raw["li"][m]), int)] = True
    cand = []
    pop_cut = np.quantile(pop[pop > 0], pop_quantile)
    for i in range(n_items):
        g = np.flatnonzero(lovers[:, i] & ~seen[:, i])
        if 0 < pop[i] <= pop_cut and group_size[0] <= len(g) <= group_size[1]:
            cand.append((i, g))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cand))
    chosen, used_cats = [], set()
    feat = raw["feat"][raw["eval_items_log"]]
    for j in order:
        i, g = cand[j]
        c = tuple(feat[i])
        if c in used_cats:
            continue
        used_cats.add(c)
        chosen.append({"item": int(i), "group": g, "pop": int(pop[i]), "cats": list(c)})
        if len(chosen) == n_targets:
            break
    return chosen


def kuairec_world(cfg: dict, seed: int):
    """``seed`` indexes the target video (and seeds training)."""
    from carec.worlds import World
    raw = load_kuairec(cfg["path"], cfg.get("pos_threshold", 2.0), cfg.get("cap", 2.0))
    tcfg = cfg.get("targets", {})
    targets = pick_targets(raw, tcfg.get("n", 3), tcfg.get("pop_quantile", 0.25), tcfg.get("group_quantile", 0.01),
                           tuple(tcfg.get("group_size", [15, 45])), tcfg.get("seed", 0))
    tg = targets[seed % len(targets)]
    R = raw["R"]
    m, n = R.shape
    picky = np.sort(tg["group"])
    maj = np.setdiff1d(np.arange(m), picky)
    lu, li, lt = raw["lu"], raw["li"], raw["lt"]
    n_log_users, n_log_items = len(raw["log_users"]), len(raw["log_items"])
    reveal = float(cfg.get("reveal_frac", 0.0))
    n_revealed = 0
    if reveal > 0:
        sp_ = small_positives(cfg["path"], raw, cfg.get("pos_threshold", 2.0))
        all_targets = {t["item"] for t in targets}           # hide every target video (same log for all seeds)
        keep = ~np.isin(sp_["i"], list(all_targets))
        rng = np.random.default_rng(cfg.get("reveal_seed", 0))
        keep &= rng.random(len(keep)) < reveal                # each positive revealed independently
        ru, ri, rt = sp_["u"][keep], sp_["i"][keep], sp_["t"][keep]
        lu = np.concatenate([lu, raw["eval_users_log"][ru]])
        li = np.concatenate([li, raw["eval_items_log"][ri]])
        lt = np.concatenate([lt, rt])
        n_revealed = int(keep.sum())
    log = InteractionLog(lu, li, lt, n_log_users, n_log_items,
                         meta={"source": "kuairec_big_matrix" + (f"+small_reveal{reveal}" if reveal > 0 else "")})
    target_log = int(raw["eval_items_log"][tg["item"]])
    # taste clusters on eval users from their category mix in the training log
    feat = raw["feat"]
    n_cat = int(raw["n_cat"])
    item_cat = np.zeros((n_log_items, n_cat), dtype=np.float32)
    for i, f in enumerate(feat):
        item_cat[i, f] = 1.0 / len(f)
    pos_u = {u: j for j, u in enumerate(raw["eval_users_log"])}
    sel = np.isin(lu, raw["eval_users_log"])
    eu = np.fromiter((pos_u[u] for u in lu[sel]), int, sel.sum())
    mix = np.zeros((m, n_cat), dtype=np.float32)
    np.add.at(mix, eu, item_cat[li[sel]])
    activity = mix.sum(1)
    mix = mix / np.maximum(activity[:, None], 1e-9)
    clusters = _kmeans(mix, cfg.get("n_clusters", 8), 0)
    data = SyntheticData(
        R=R, maj_users=maj, min_users=np.array([], dtype=int), picky_users=picky,
        maj_items=np.array([], dtype=int), min_items=np.arange(n), target_item=int(tg["item"]),
        user_cluster=clusters,
        meta={"generator": "kuairec", "activity": np.bincount(eu, minlength=m), "target": {k: v for k, v in tg.items() if k != "group"},
              "group_size": int(len(picky))},
    )
    # SVD threshold support: honest spectrum of the (log users x items) count matrix
    world = World(data=data, log=log, eval_users=raw["eval_users_log"], eval_items=raw["eval_items_log"],
                  target_item_log=target_log, K=1.0, svd_tau=None,
                  item_feats=[list(f) for f in feat], n_item_feats=n_cat, welfare_topk=cfg.get("welfare_topk", 10),
                  info={"n_events": int(log.n_events), "n_log_users": n_log_users, "n_log_items": n_log_items, "n_eval_items": n,
                        "block_overlap_events": int(raw["block_overlap"]), "revealed_small_events": n_revealed,
                        "reveal_frac": reveal, "target": data.meta["target"],
                        "group_size": int(len(picky)), "missing_small": int(raw["missing_small"])})
    # exact float64 honest spectrum (CPU LAPACK, ~80 s once, cached). A float32 GPU svdvals was
    # found to be off by up to 6e-4 relative, comparable to the gaps that define the threshold.
    tag = f"_reveal{reveal}s{cfg.get('reveal_seed', 0)}" if reveal > 0 else ""
    sp_path = Path(cfg["path"]) / f"spectrum_pos{cfg.get('pos_threshold', 2.0)}{tag}_fp64.npy"
    if sp_path.exists():
        world.svd_spectrum = np.load(sp_path)
    else:
        s = np.linalg.svd(log.dense_counts().astype(np.float64), compute_uv=False)
        np.save(sp_path, s)
        world.svd_spectrum = s
    return world
