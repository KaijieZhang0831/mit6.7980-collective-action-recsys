"""Aggregate MS2 JSONL records into tables, figures and a summary.

Usage: python experiments/ms2_analyze.py --res results/ms2
Writes results/ms2/{tables/*.csv, figures/*.png, summary.md, viz_data.json}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODELS = ["svd", "mf", "twotower", "lightgcn", "sasrec"]
MLABEL = {"svd": "SVD (τ)", "mf": "MF-BPR", "twotower": "Two-tower", "lightgcn": "LightGCN", "sasrec": "SASRec", "pop": "Popularity"}
COMPS = ["random", "stratified", "concentrated", "heavy", "light"]
COL = {"random": "#2a78d6", "stratified": "#eb6834", "concentrated": "#1baf7a", "heavy": "#eda100", "light": "#e87ba4"}
MCOL = {"svd": "#52514e", "mf": "#2a78d6", "twotower": "#eb6834", "lightgcn": "#1baf7a", "sasrec": "#6250d6"}
DLABEL = {"syn_block": "Synthetic: block (paper assumptions)", "syn_overlap": "Synthetic: overlapping tastes",
          "syn_niche": "Synthetic: niche lovers also watch mainstream", "kuairec": "KuaiRec"}

plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
                     "axes.edgecolor": "#c3c2b7", "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "legend.frameon": False,
                     "lines.linewidth": 2})


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def load(res: Path):
    grid, sanity, noise, tuned = [], [], [], {}
    for ds_dir in sorted(p for p in res.iterdir() if p.is_dir() and p.name not in ("logs", "figures", "tables")):
        for f in sorted((ds_dir / "runs").glob("*.jsonl")) if (ds_dir / "runs").exists() else []:
            grid += read_jsonl(f)
        sanity += read_jsonl(ds_dir / "sanity.jsonl")
        noise += read_jsonl(ds_dir / "noise.jsonl")
        if (ds_dir / "tuned.json").exists():
            tuned[ds_dir.name] = json.loads((ds_dir / "tuned.json").read_text(encoding="utf-8"))
    drop = ["history", "params", "describe"]
    g = pd.DataFrame([{k: v for k, v in r.items() if k not in drop} for r in grid])
    return g, pd.DataFrame(sanity), pd.DataFrame(noise), tuned


def add_success(g: pd.DataFrame, noise: pd.DataFrame) -> pd.DataFrame:
    """Join honest baselines and the noise floor; define success flags."""
    if g.empty:
        return g
    hon = g[g.composition == "honest"].set_index(["dataset", "model", "seed"])
    col = g[g.composition != "honest"].copy()
    key = list(zip(col.dataset, col.model, col.seed))
    for c in ["hit_picky", "norm_picky", "norm_majority", "norm_majority_noncollective", "sw_all", "tgt_top10_picky"]:
        if c in hon:
            col[f"h_{c}"] = [hon[c].get(k, np.nan) for k in key]
    # majority non-collective welfare in the honest run = honest majority norm restricted to the same users;
    # use the per-run honest_* copy where present
    floor, pfloor = {}, {}
    if not noise.empty:
        floor = noise.groupby(["dataset", "model"]).abs_diff_norm_majority.max().to_dict()
        pfloor = noise.groupby(["dataset", "model"]).abs_diff_hit_picky.max().to_dict()
    col["noise_floor"] = [floor.get((d, m), 0.0) for d, m in zip(col.dataset, col.model)]
    col["picky_noise_floor"] = [pfloor.get((d, m), 0.0) for d, m in zip(col.dataset, col.model)]
    col["d_hit_picky"] = col.hit_picky - col.h_hit_picky
    col["d_tgt10_picky"] = col.tgt_top10_picky - col.h_tgt_top10_picky
    col["d_norm_picky"] = col.norm_picky - col.h_norm_picky
    # exact: honest welfare of the SAME users (stored per run)
    col["d_norm_maj_noncoll"] = col.norm_majority_noncollective - col.h_norm_majority_noncollective
    col["d_norm_collective"] = col.norm_collective - col.h_norm_collective
    col["d_sw_pct"] = 100 * col.sw_gain / col.h_sw_all
    # success: the target group is mostly served AND the gain over honest exceeds the run-to-run noise
    # in the target group's hit rate AND the non-collective majority loses no more than its noise floor
    # minimum effect: +0.1 hit rate (3 of 30 target users) and above the honest run-to-run noise
    # target-group metric: synthetic picky users' favourite IS i*, so hit_picky (top-1 = favourite) is the
    # target metric; on KuaiRec hit_* means "own favourite unseen video in top-k", so use i* in top-10 instead.
    # (KuaiRec noise runs did not record a top-10 target diff; honest target rates are ~0, so the 0.1 minimum applies.)
    is_kr = col.dataset.eq("kuairec")
    col["y_target"] = np.where(is_kr, col.tgt_top10_picky, col.hit_picky)
    col["d_target"] = np.where(is_kr, col.d_tgt10_picky, col.d_hit_picky)
    col.loc[is_kr, "picky_noise_floor"] = 0.0
    gain = col.d_target > np.maximum(col.picky_noise_floor, 0.1)
    col["success"] = (col.y_target >= 0.5) & gain & (col.d_norm_maj_noncoll >= -col.noise_floor)
    col["success_net"] = (col.sw_gain > 0) & gain
    col["pareto_strict"] = (col.n_worse == 0) & (col.n_better_picky > 0)
    return col


def table_sanity(s: pd.DataFrame) -> pd.DataFrame:
    if s.empty:
        return s
    t = s.groupby(["dataset", "model"]).agg(recall20=("recall@20", "mean"), recall20_sd=("recall@20", "std"),
                                             ndcg20=("ndcg@20", "mean"), ndcg20_sd=("ndcg@20", "std"),
                                             n_seeds=("seed", "nunique")).reset_index()
    if "last_ndcg@20" in s:  # temporal leave-last-out (KuaiRec)
        t2 = s.groupby(["dataset", "model"]).agg(last_recall20=("last_recall@20", "mean"),
                                                  last_ndcg20=("last_ndcg@20", "mean")).reset_index()
        t = t.merge(t2, on=["dataset", "model"], how="left")
    return t


def table_honest(g: pd.DataFrame) -> pd.DataFrame:
    h = g[g.composition == "honest"]
    if h.empty:
        return h
    return h.groupby(["dataset", "model"]).agg(hit_picky=("hit_picky", "mean"), tgt10_picky=("tgt_top10_picky", "mean"),
                                               norm_picky=("norm_picky", "mean"), hit_majority=("hit_majority", "mean"),
                                               norm_majority=("norm_majority", "mean"), n=("seed", "nunique")).reset_index()


def fig_success_vs_alpha(c: pd.DataFrame, ds: str, n_fake: int, out: Path, metric="success"):
    sub = c[(c.dataset == ds) & (c.n_fake == n_fake)]
    models = [m for m in MODELS if m in sub.model.unique()]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(3.1 * len(models), 2.9), sharey=True, squeeze=False)
    for j, m in enumerate(models):
        ax = axes[0, j]
        for comp in COMPS:
            s = sub[(sub.model == m) & (sub.composition == comp)].groupby("alpha")[metric].mean()
            if len(s):
                ax.plot(s.index, s.values, color=COL[comp], label=comp, marker="o", ms=3)
        ax.set_xscale("log")
        ax.set_title(MLABEL[m], loc="left")
        ax.set_xlabel("collective fraction α")
        ax.set_ylim(-0.03, 1.03)
    axes[0, 0].set_ylabel(f"{metric.replace('_', ' ')} rate (seeds)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"{DLABEL.get(ds, ds)} — n_fake = {n_fake} (η = {n_fake / 5:g} for synthetic)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"success_{metric}_{ds}_n{n_fake}.png", dpi=150)
    plt.close(fig)


def fig_delta_curves(c: pd.DataFrame, ds: str, comp: str, out: Path):
    sub = c[(c.dataset == ds) & (c.composition == comp)]
    models = [m for m in MODELS if m in sub.model.unique()]
    nf = sorted(sub.n_fake.unique())
    if not models:
        return
    fig, axes = plt.subplots(3, len(nf), figsize=(3.0 * len(nf), 7.2), sharex=True, squeeze=False)
    rows = [("y_target", "target group: i* in top-10" if ds == "kuairec" else "target group: top-1 = i*"), ("d_norm_maj_noncoll", "Δ welfare, non-collective majority"),
            ("d_norm_collective", "Δ welfare, collective members")]
    for j, n in enumerate(nf):
        for r, (col, lab) in enumerate(rows):
            ax = axes[r, j]
            for m in models:
                s = sub[(sub.model == m) & (sub.n_fake == n)].groupby("alpha")[col].agg(["mean", "std"])
                if len(s):
                    ax.plot(s.index, s["mean"], color=MCOL[m], label=MLABEL[m], marker="o", ms=3)
                    ax.fill_between(s.index, s["mean"] - s["std"].fillna(0), s["mean"] + s["std"].fillna(0), color=MCOL[m], alpha=0.12, lw=0)
            ax.set_xscale("log")
            if r == 0:
                ax.set_title(f"n_fake = {n}", loc="left")
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
            if r == 2:
                ax.set_xlabel("collective fraction α")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{DLABEL.get(ds, ds)} — composition: {comp}", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"curves_{ds}_{comp}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/ms2")
    args = ap.parse_args()
    res = Path(args.res)
    figs, tabs = res / "figures", res / "tables"
    figs.mkdir(exist_ok=True)
    tabs.mkdir(exist_ok=True)
    g, s, nz, tuned = load(res)
    c = add_success(g, nz)
    ts = table_sanity(s)
    th = table_honest(g) if not g.empty else pd.DataFrame()
    ts.to_csv(tabs / "sanity.csv", index=False)
    th.to_csv(tabs / "honest_baselines.csv", index=False)
    if not nz.empty:
        nz.groupby(["dataset", "model"]).agg(floor_max=("abs_diff_norm_majority", "max"), floor_mean=("abs_diff_norm_majority", "mean"),
                                             frac_changed=("frac_users_util_changed", "mean")).reset_index().to_csv(tabs / "noise_floor.csv", index=False)
    if not c.empty:
        c.to_csv(tabs / "grid_runs_flat.csv", index=False)
        agg = c.groupby(["dataset", "model", "composition", "alpha", "n_fake"]).agg(
            success=("success", "mean"), success_net=("success_net", "mean"), pareto=("pareto_strict", "mean"),
            hit_picky=("hit_picky", "mean"), d_hit_picky=("d_hit_picky", "mean"), d_tgt10=("d_tgt10_picky", "mean"),
            y_target=("y_target", "mean"), d_target=("d_target", "mean"),
            d_maj=("d_norm_maj_noncoll", "mean"), d_coll=("d_norm_collective", "mean"), d_sw_pct=("d_sw_pct", "mean"),
            n_worse=("n_worse", "mean"), seeds=("seed", "nunique")).reset_index()
        agg.to_csv(tabs / "grid_agg.csv", index=False)
        for ds in c.dataset.unique():
            for n in sorted(c[c.dataset == ds].n_fake.unique()):
                fig_success_vs_alpha(c, ds, n, figs, "success")
                fig_success_vs_alpha(c, ds, n, figs, "success_net")
            for comp in COMPS:
                fig_delta_curves(c, ds, comp, figs)
    L = ["# MS2 summary (auto-generated by experiments/ms2_analyze.py)", ""]
    if tuned:
        L += ["## Tuned hyper-parameters (validation NDCG@20, seed 0 split)", "", "```json", json.dumps(tuned, indent=1), "```", ""]
    if not ts.empty:
        L += ["## Accuracy sanity check (held-out 20%, 3 seeds)", "", ts.round(4).to_markdown(index=False), ""]
    if not nz.empty:
        L += ["## Run-to-run noise floor (|Δ norm majority| between two training seeds)", "",
              pd.read_csv(tabs / "noise_floor.csv").round(4).to_markdown(index=False), ""]
    if not th.empty:
        L += ["## Honest baselines (is the target group suppressed?)", "", th.round(3).to_markdown(index=False), ""]
    if not c.empty:
        L += [f"## Grid: {len(c)} collective runs", ""]
        best = (c.groupby(["dataset", "model", "composition"]).apply(
            lambda d: pd.Series({"min_alpha_success(any n)": d[d.success].alpha.min() if d.success.any() else np.nan,
                                 "success_rate": d.success.mean(), "net_rate": d.success_net.mean(), "pareto_rate": d.pareto_strict.mean()}),
            include_groups=False).reset_index())
        best.to_csv(tabs / "success_by_composition.csv", index=False)
        L += [best.round(3).to_markdown(index=False), ""]
    (res / "summary.md").write_text("\n".join(L), encoding="utf-8")
    import sys; sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L[:80]))


if __name__ == "__main__":
    main()
