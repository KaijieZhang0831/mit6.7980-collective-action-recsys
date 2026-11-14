"""KuaiRec: how close is each collective (composition x alpha x seed) to the target group in taste,
and does that closeness track the grid outcome?  Training-free; reuses the exact collectives of the grid
(carec.intervention.select_collective with the same seed).

Hypothesis being checked (11-11): on KuaiRec, heavy / concentrated collectives need far fewer members than
light ones (opposite of the synthetic SVD finding) because active users' tastes overlap the target group's.

Per-user features (eval-user index space, every eval user; saved so further metrics can be added):
  activity        #training events of the user (= composition rule for heavy / light)
  pref_t          true preference for the target video i* (small matrix, in [0, 1])
  pct_t           percentile of i* in the user's own true preferences
  true_cos        cosine( user's centred true-preference row, target group's centred mean row )
  true_cos_pair   mean cosine to each target-group member (centred true rows)
  true_cos_dc(_pair)  same on double-centred rows (user mean and video mean removed): distinctive taste
  log_cos         cosine( user's binary training-item vector, target group's summed item vector )
  log_cos_idf     same with IDF item weights log(n_users / df_i)
  svd16_cos / svd64_cos  cosine to the target-group mean in the rank-16 / rank-64 truncated SVD
                  user space of the honest binary training matrix (rank 16 = tuned SVD rank)
  cat_cos         cosine of category mixes (the k-means input for the cluster compositions)
  cluster_match   share of the target group in the user's k-means taste cluster
  t_typical       mean over the user's training items of the share of target-group users who consumed it
  t_lift          mean over the user's training items of log((share in target group + e) / (share in all users + e))
Collective features = means over members. Association = Spearman between a collective feature and the
outcome across the 5 compositions within each (model, n_fake, seed, alpha) cell, averaged over cells
(controls for target video and collective size); also pooled within (model, n_fake, alpha) over 15 points.

usage: python experiments/ms2_kuairec_overlap.py [--grid results/ms2/tables/grid_runs_flat.csv]
out:   results/ms2_kuairec_overlap/{user_features_s*.csv, collective_features.csv, joined.csv,
       assoc_within.csv, assoc_pooled.csv, by_composition.csv, summary.md, run.log}
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from scipy.sparse.linalg import svds
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FEATS = ["activity", "log_activity", "pref_t", "pct_t", "true_cos", "true_cos_pair", "true_cos_dc", "true_cos_dc_pair", "log_cos", "log_cos_idf",
         "svd16_cos", "svd64_cos", "cat_cos", "cluster_match", "t_typical", "t_lift"]
OUTCOMES = ["y_target", "d_target", "frac_rec_target", "d_norm_maj_noncoll", "d_norm_collective", "success", "success_net"]


def _cos_rows(X, v):
    """cosine of each row of X (dense or sparse) with vector v."""
    v = np.asarray(v, dtype=np.float64).ravel()
    num = np.asarray(X @ v).ravel()
    if sp.issparse(X):
        nx = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    else:
        nx = np.linalg.norm(X, axis=1)
    den = nx * np.linalg.norm(v)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def user_features(world, lg) -> pd.DataFrame:
    data = world.data
    R = data.R.astype(np.float64)
    m, n = R.shape
    T = np.asarray(data.picky_users, int)
    t = int(data.target_item)
    log = world.log
    eu_log = np.asarray(world.eval_users, int)
    # binary training matrix (log users x log items), honest log (no fake events)
    B = log.counts().tocsr()
    B.data[:] = 1.0
    Be = B[eu_log]                                   # eval users' rows
    df = np.asarray(B.sum(0)).ravel()                # #users per item
    n_users = B.shape[0]
    f = {}
    f["activity"] = np.asarray(data.meta["activity"], float)
    f["log_activity"] = np.log1p(f["activity"])
    f["pref_t"] = R[:, t]
    f["pct_t"] = (R < R[:, [t]]).mean(1)
    Rc = R - R.mean(1, keepdims=True)
    f["true_cos"] = _cos_rows(Rc, Rc[T].mean(0))
    Rn = Rc / np.maximum(np.linalg.norm(Rc, axis=1, keepdims=True), 1e-12)
    f["true_cos_pair"] = (Rn @ Rn[T].T).mean(1)
    # double-centred (remove each video's mean appeal too): distinctive taste, not the shared popularity profile
    Rd = Rc - Rc.mean(0, keepdims=True)
    f["true_cos_dc"] = _cos_rows(Rd, Rd[T].mean(0))
    Rdn = Rd / np.maximum(np.linalg.norm(Rd, axis=1, keepdims=True), 1e-12)
    f["true_cos_dc_pair"] = (Rdn @ Rdn[T].T).mean(1)
    tvec = np.asarray(Be[T].sum(0)).ravel()
    f["log_cos"] = _cos_rows(Be, tvec)
    idf = np.log(n_users / np.maximum(df, 1))
    Bi = Be @ sp.diags(idf)
    f["log_cos_idf"] = _cos_rows(Bi, tvec * idf)
    t0 = time.time()
    for k in (16, 64):
        U, s, _ = svds(B.astype(np.float64), k=k, random_state=0)
        Z = (U * s)[eu_log]
        f[f"svd{k}_cos"] = _cos_rows(Z, Z[T].mean(0))
    lg.info(f"  svds 16+64 on {B.shape} nnz={B.nnz}: {time.time() - t0:.1f}s")
    # category mix (same construction as the k-means input in carec.data.kuairec)
    feats = world.item_feats
    item_cat = np.zeros((B.shape[1], world.n_item_feats))
    for i, fl in enumerate(feats):
        item_cat[i, fl] = 1.0 / len(fl)
    mix = np.asarray(Be @ item_cat)
    mix = mix / np.maximum(mix.sum(1, keepdims=True), 1e-12)
    f["cat_cos"] = _cos_rows(mix, mix[T].mean(0))
    cl = np.asarray(data.user_cluster, int)
    pT = np.bincount(cl[T], minlength=cl.max() + 1) / len(T)
    f["cluster_match"] = pT[cl]
    shareT = np.asarray(Be[T].sum(0)).ravel() / len(T)
    shareA = df / n_users
    act = np.maximum(np.asarray(Be.sum(1)).ravel(), 1)
    f["t_typical"] = np.asarray(Be @ shareT).ravel() / act
    lift = np.log((shareT + 1e-3) / (shareA + 1e-3))
    f["t_lift"] = np.asarray(Be @ lift).ravel() / act
    df_u = pd.DataFrame(f)
    df_u.insert(0, "eval_user", np.arange(m))
    df_u.insert(1, "in_target_group", np.isin(np.arange(m), T))
    df_u.insert(2, "in_pool", np.isin(np.arange(m), data.maj_users))
    df_u.insert(3, "cluster", cl)
    return df_u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ms2_kuairec.yaml")
    ap.add_argument("--grid", default="results/ms2/tables/grid_runs_flat.csv",
                    help="analyzed grid table(s); several allowed, comma-separated (e.g. + an ablation)")
    ap.add_argument("--out", default="results/ms2_kuairec_overlap")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("overlap")
    for h in (logging.FileHandler(out / "run.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        lg.addHandler(h)
    lg.setLevel(logging.INFO)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    dcfg = cfg["datasets"]["kuairec"]
    grid = cfg["grid"]
    lg.info(f"=== overlap start config={args.config} grid={args.grid}")
    from carec.data.kuairec import kuairec_world
    from carec.intervention import select_collective
    rows, users = [], []
    for seed in cfg["seeds"]:
        t0 = time.time()
        world = kuairec_world({**dcfg, "path": str(ROOT / dcfg["path"])}, seed)
        data = world.data
        uf = user_features(world, lg)
        uf.insert(0, "seed", seed)
        uf.to_csv(out / f"user_features_s{seed}.csv", index=False)
        users.append(uf)
        pool = uf[uf.in_pool]
        T = uf[uf.in_target_group]
        lg.info(f"seed {seed}: target item {data.target_item} (log {world.target_item_log}) |T|={len(T)} |pool|={len(pool)} "
                f"T activity median {T.activity.median():.0f} vs pool {pool.activity.median():.0f}; {time.time() - t0:.1f}s")
        F = uf[FEATS].to_numpy()
        for comp in grid["compositions"]:
            for alpha in grid["alphas"]:
                mem = select_collective(data, alpha, comp, seed)
                rec = {"seed": seed, "composition": comp, "alpha": alpha, "n_members": len(mem),
                       "members_in_T": int(np.isin(mem, data.picky_users).sum())}
                rec.update({f: float(v) for f, v in zip(FEATS, F[mem].mean(0))} if len(mem) else {f: np.nan for f in FEATS})
                rows.append(rec)
        # pool baseline (alpha = 1 of any composition) for reference
        rows.append({"seed": seed, "composition": "_pool", "alpha": 1.0, "n_members": len(pool), "members_in_T": 0,
                     **pool[FEATS].mean().to_dict()})
        rows.append({"seed": seed, "composition": "_target_group", "alpha": np.nan, "n_members": len(T), "members_in_T": len(T),
                     **T[FEATS].mean().to_dict()})
    cf = pd.DataFrame(rows)
    cf.to_csv(out / "collective_features.csv", index=False)
    assert (cf.members_in_T == 0)[~cf.composition.eq("_target_group")].all(), "collective overlaps target group"

    # composition table: features averaged over seeds, at small alpha (where compositions differ most) and overall
    comp = cf[~cf.composition.str.startswith("_")]
    by = comp.groupby(["composition", "alpha"])[["n_members"] + FEATS].mean().reset_index()
    by.to_csv(out / "by_composition.csv", index=False)

    # outcomes
    gs = []
    for gpath in args.grid.split(","):
        g = pd.read_csv(ROOT / gpath.strip())
        g = g[(g.dataset == "kuairec") & (g.composition != "honest")]
        tag = Path(gpath).parts[-3] if len(Path(gpath).parts) >= 3 else gpath
        if tag != "ms2":
            g = g.assign(model=g.model + "@" + tag)
        gs.append(g)
    g = pd.concat(gs, ignore_index=True)
    keep = ["model", "seed", "composition", "alpha", "n_fake"] + [c for c in OUTCOMES if c in g]
    j = g[keep].merge(comp, on=["seed", "composition", "alpha"], how="left")
    j.to_csv(out / "joined.csv", index=False)
    lg.info(f"joined {len(j)} runs; models {sorted(j.model.unique())}; runs per model "
            f"{j.groupby('model').size().to_dict()}")

    # association 1: within (model, n_fake, seed, alpha) across the 5 compositions, averaged
    wrows = []
    for (mdl, nf), gm in j.groupby(["model", "n_fake"]):
        for oc in ["y_target", "frac_rec_target", "d_norm_maj_noncoll"]:
            for feat in FEATS:
                rs = []
                for _, cell in gm.groupby(["seed", "alpha"]):
                    if cell[oc].nunique() > 1 and cell[feat].nunique() > 1:
                        rs.append(spearmanr(cell[feat], cell[oc]).statistic)
                wrows.append({"model": mdl, "n_fake": nf, "outcome": oc, "feature": feat, "n_cells": len(rs),
                              "rho_mean": float(np.nanmean(rs)) if rs else np.nan,
                              "frac_pos": float(np.mean(np.array(rs) > 0)) if rs else np.nan})
    aw = pd.DataFrame(wrows)
    aw.to_csv(out / "assoc_within.csv", index=False)
    # association 2: pooled within (model, n_fake, alpha) over 15 (composition x seed) points
    prows = []
    for (mdl, nf, a), cell in j.groupby(["model", "n_fake", "alpha"]):
        for feat in FEATS:
            if cell.y_target.nunique() > 1:
                prows.append({"model": mdl, "n_fake": nf, "alpha": a, "feature": feat,
                              "rho": spearmanr(cell[feat], cell.y_target).statistic, "n": len(cell)})
    ap_ = pd.DataFrame(prows)
    ap_.to_csv(out / "assoc_pooled.csv", index=False)

    # summary
    lines = ["# KuaiRec: collective vs target-group taste overlap", "",
             f"generated {time.strftime('%Y-%m-%d %H:%M')} by experiments/ms2_kuairec_overlap.py; grid tables: {args.grid}", "",
             "## Target group vs pool (means over the 3 seeds)", "",
             cf[cf.composition.isin(["_target_group", "_pool"])].groupby("composition")[["n_members"] + FEATS].mean()
             .round(4).to_markdown(), "",
             "## Collective features by composition (alpha = 0.05 / 0.1 / 0.2, mean over seeds)", ""]
    for a in (0.05, 0.1, 0.2):
        lines += [f"### alpha = {a}", "", by[by.alpha == a].set_index("composition")[["n_members"] + FEATS].round(4).to_markdown(), ""]
    lines += ["## Within-cell Spearman (5 compositions, same seed & alpha), n_fake = 10, outcome y_target", "",
              aw[(aw.n_fake == 10) & (aw.outcome == "y_target")].pivot(index="feature", columns="model", values="rho_mean")
              .round(3).to_markdown(), "",
              "## Same, outcome d_norm_maj_noncoll (spillover cost; higher = less harm)", "",
              aw[(aw.n_fake == 10) & (aw.outcome == "d_norm_maj_noncoll")].pivot(index="feature", columns="model", values="rho_mean")
              .round(3).to_markdown(), ""]
    # collinearity: Spearman between collective features over all (seed, composition, alpha) collectives
    cc = comp[FEATS].corr(method="spearman")
    K7 = ["activity", "svd16_cos", "log_cos_idf", "cluster_match", "pref_t", "true_cos", "true_cos_dc", "t_typical"]
    cc.to_csv(out / "feature_corr.csv")
    lines += ["## Feature collinearity (Spearman over all 135 collectives)", "",
              cc.loc[K7, K7].round(2).to_markdown(), ""]
    # outcome by composition next to two features (n_fake = 10)
    oc = (j[j.n_fake == 10].groupby(["model", "composition", "alpha"])
          [["y_target", "frac_rec_target", "d_norm_maj_noncoll", "activity", "svd16_cos", "cluster_match"]].mean().reset_index())
    oc.to_csv(out / "outcome_by_composition_n10.csv", index=False)
    for a in (0.02, 0.05, 0.1):
        lines += [f"## Outcome by composition, n_fake = 10, alpha = {a} (mean over seeds)", "",
                  oc[oc.alpha == a].pivot(index="composition", columns="model", values="y_target").round(3).to_markdown(), ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({"config": args.config, "grid": args.grid, "features": FEATS,
                                               "outcomes": OUTCOMES, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    lg.info("=== overlap done")


if __name__ == "__main__":
    main()
