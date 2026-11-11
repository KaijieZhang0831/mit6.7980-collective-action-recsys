"""Aggregate MS1 results into one small JSON for the summary page.

Usage: python experiments/ms1_export_viz.py --res results/ms1 --gr results/ms1_goodreads --out results/ms1/viz_data.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from carec.data import paper_toy_matrix
from carec.intervention import apply_collective, select_collective
from carec.recommenders import TruncatedSVDRecommender


def r(x, d=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), d)


def eta_block(e: pd.DataFrame, th: pd.DataFrame, d: str) -> dict:
    g = e[e.dataset == d].copy()
    honest = g[g.eta == 0].set_index("seed")["sw_all"]
    g["sw_rel"] = 100 * (g.sw_all / g.seed.map(honest) - 1)
    agg = g.groupby("eta").agg(maj=("hit_majority", "mean"), picky=("hit_picky", "mean"),
                               coll=("hit_collective", "mean"), sw=("sw_rel", "mean"),
                               pareto=("pareto_success", "mean"), k=("k_star", "mean")).reset_index()
    t = th[th.dataset == d]
    out = {"eta": [r(x, 3) for x in agg.eta], **{c: [r(x, 3) for x in agg[c]] for c in ["maj", "picky", "coll", "sw", "pareto", "k"]},
           "alpha": r(g.alpha.iloc[0], 2)}
    if "eta_star" in t and t.eta_star.notna().any():
        ivs = [json.loads(x)[0] for x in t.theory_intervals.dropna() if json.loads(x)]
        out["theory"] = [r(np.mean([a for a, _ in ivs]), 3), r(np.mean([b for _, b in ivs]), 3)] if ivs else None
        out["eta_star"] = r(t.eta_star[t.eta_star > 0].mean(), 3) if (t.eta_star > 0).any() else None
        out["kappa"] = r(t.kappa.mean(), 3)
    ok = g[g.pareto_success].groupby("seed").eta.agg(["min", "max"])
    out["empirical"] = [r(ok["min"].mean(), 3), r(ok["max"].mean(), 3)] if len(ok) else None
    out["empirical_seeds"] = int(len(ok))
    return out


def toy_spectra() -> dict:
    data = paper_toy_matrix(100, 10)
    tau = math.sqrt(15)
    res = {"tau": r(tau, 3)}
    cases = {"honest": (np.array([], int), 0.0),
             "stratified": (select_collective(data, 0.5, "stratified", 0), 0.7),
             "concentrated": (select_collective(data, 0.5, "concentrated", 0), 0.7)}
    for name, (coll, eta) in cases.items():
        R = apply_collective(data.R, coll, data.target_item, eta) if eta > 0 else data.R
        m = TruncatedSVDRecommender(tau=tau).fit(R)
        recs = m.recommend_top1()
        res[name] = {"sv": [r(s, 3) for s in m.singular_values_], "k": m.k_,
                     "picky_get_target": r((recs[data.picky_users] == data.target_item).mean(), 3)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/ms1")
    ap.add_argument("--gr", default="results/ms1_goodreads")
    ap.add_argument("--out", default="results/ms1/viz_data.json")
    args = ap.parse_args()
    res = Path(args.res)
    e = pd.read_csv(res / "eta_sweep.csv")
    th = pd.read_csv(res / "theory.csv")
    a = pd.read_csv(res / "alpha_sweep.csv", low_memory=False)
    a["theory_sufficient"] = a.theory_sufficient.map({True: True, False: False, "True": True, "False": False})
    n_eta = a.eta.nunique()

    out = {"eta_sweep": {d: eta_block(e, th, d) for d in ["toy", "clean", "rich", "rich_overlap"]}}
    win = (a.groupby(["dataset", "composition", "alpha", "seed"]).pareto_success.sum() / n_eta).groupby(
        ["dataset", "composition", "alpha"]).mean().reset_index()
    thw = (a.groupby(["dataset", "composition", "alpha", "seed"]).theory_sufficient.apply(
        lambda s: (s == True).sum()) / n_eta).groupby(["dataset", "composition", "alpha"]).mean().reset_index()  # noqa: E712
    out["window"] = {}
    for d in win.dataset.unique():
        out["window"][d] = {}
        for c in win.composition.unique():
            w = win[(win.dataset == d) & (win.composition == c)].sort_values("alpha")
            tw = thw[(thw.dataset == d) & (thw.composition == c)].sort_values("alpha")
            out["window"][d][c] = {"alpha": [r(x, 2) for x in w.alpha], "emp": [r(x, 3) for x in w.pareto_success],
                                   "theory": [r(x, 3) for x in tw.theory_sufficient]}
    ts = a.theory_sufficient == True  # noqa: E712
    out["checks"] = {"trials": int(len(a)), "theory_true": int(ts.sum()),
                     "theory_true_not_pareto": int((ts & ~a.pareto_success).sum())}
    out["toy_spectra"] = toy_spectra()

    gr = Path(args.gr)
    if (gr / "replication.csv").exists():
        rep = pd.read_csv(gr / "replication.csv")
        info = json.loads((gr / "data_info.json").read_text(encoding="utf-8"))
        sub = rep[(rep.row_order == "quicksort") & (rep.tiebreak == "argmax")]
        gcols = [c for c in rep.columns if c.startswith("grp_")]
        out["goodreads"] = {
            "m": info["m"], "sv": [r(x, 0) for x in info["singular_values"][:4]],
            "users": info["users_per_group"],
            "rows": [{"fraction": x["fraction"], "target": x["target"], "total": r(x["total_pct"], 2),
                      "paper": r(x["paper_total_pct"], 1), "s2t": r(x["sigma2_tilde"], 0), "paper_s2t": r(x["paper_sigma2_tilde"], 0),
                      "k0": int(x["k_honest"]), "k1": int(x["k_collective"]), "n_worse": int(x["n_worse"]),
                      "groups": {c.replace("grp_", ""): r(x[c], 1) for c in gcols}}
                     for x in sub.to_dict("records")],
            "variants": [{"row_order": x.row_order, "tiebreak": x.tiebreak, "fraction": x.fraction, "target": x.target,
                          "total": r(x.total_pct, 2)} for x in rep.itertuples()],
        }
        sw = pd.read_csv(gr / "sweep.csv")
        agg = sw.groupby(["learner", "target", "alpha"]).agg(
            total=("total_pct", "mean"), lo=("total_pct", "min"), hi=("total_pct", "max"),
            minority=("minority_pct", "mean"), n_worse=("n_worse", "mean"), k=("k_collective", "mean")).reset_index()
        out["goodreads"]["sweep"] = {
            t: {l: {c: [r(v, 3) for v in agg[(agg.target == t) & (agg.learner == l)][c]]
                    for c in ["alpha", "total", "lo", "hi", "minority", "n_worse", "k"]}
                for l in agg.learner.unique()}
            for t in agg.target.unique()}
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("wrote", args.out, Path(args.out).stat().st_size, "bytes")


if __name__ == "__main__":
    main()
