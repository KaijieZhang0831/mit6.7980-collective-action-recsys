"""Analyze results/final_prefix: single item vs target + 2 prefix companions vs target + 2 matched companions.

All three strategies spend 6 events per member (heavy members, same alpha). Single-item runs and honest
baselines come from results/final_defense (default defense) and results/final_tiger.
Per fit vs the honest fit with the same (model, target, seed):
  reach        share of the target group with the target video in its top 10 (honest reach is ~0)
  target_gain  target-group welfare change;  member / bystander = members' / non-members' change
  comp_expo    mean over the two companions of the share of all eval users with it in their top 10 (change)
  d_logp       TIGER only: change in log-probability of the target video (mean over eval users)
Outputs results/final_prefix/analysis: arms.csv, summary.md, fig_prefix_strategy.png/pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "results/final_prefix"
DEF = ROOT / "results/final_defense/final_defense_v1/runs"
TIG = ROOT / "results/final_tiger/runs"
DEFAULT = {"mf": "reg1", "twotower": "reg1", "lightgcn": "reg1", "sasrec": "reg0"}
NAMES = {"tiger": "TIGER", "mf": "MF", "twotower": "Two-tower", "lightgcn": "LightGCN", "sasrec": "SASRec"}


def base(m, tg, s, alpha=None):
    if m == "tiger":
        stem = f"kuairec_tiger_t{tg}_s{s}_" + ("a0_honest" if alpha is None else f"a{alpha:g}_act")
        return TIG / stem
    stem = f"kuairec_{m}_t{tg}_s{s}_{DEFAULT[m]}_" + ("a0_honest" if alpha is None else f"a{alpha:g}_act")
    return DEF / stem


def row(m, tg, s, a, arm, J, Z, H, comps, sets):
    p = J["primary"]
    picky = Z["picky_users"]
    mem = Z["members"]
    n = len(Z["utility"])
    non = np.setdiff1d(np.setdiff1d(np.arange(n), picky), mem)
    d = Z["utility"] - H["utility"]
    r = dict(model=m, target=tg, seed=s, alpha=a, arm=arm, reach=p["tgt_top10_picky"], target_gain=d[picky].mean(),
             member=d[mem].mean(), bystander=d[non].mean())
    top, htop = Z["top"][:, :10], H["top"][:, :10]
    r["comp_expo"] = float(np.mean([np.isin(top, c).any(1).mean() - np.isin(htop, c).any(1).mean() for c in comps])) \
        if comps else np.nan
    if m == "tiger":
        t = sets["target"]
        hs = H["scores_eval"].astype(np.float32)
        if "scores_targets" in Z.files:
            r["d_logp"] = float((Z["scores_targets"][:, 0] - hs[:, t]).mean())
        else:
            r["d_logp"] = float((Z["scores_eval"].astype(np.float32)[:, t] - hs[:, t]).mean())
    return r


def main():
    out = PRE / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    rows, setinfo = [], {}
    for f in sorted((PRE / "runs").glob("*.json")):
        J = json.loads(f.read_text())
        t, sets = J["task"], J["sets"]
        setinfo[t["target_seed"]] = sets
        m, tg, s, a = t["model"], t["target_seed"], t["train_seed"], t["alpha"]
        comps = sets["prefix"] if t["arm"] == "prefix3" else sets["matched"]
        with np.load(f.with_suffix(".npz")) as Z, np.load(str(base(m, tg, s)) + ".npz") as H:
            rows.append(row(m, tg, s, a, t["arm"], J, Z, H, comps, sets))
            sp = base(m, tg, s, a)
            if Path(str(sp) + ".json").exists() and not any(r["arm"] == "single" and r["model"] == m and r["target"] == tg
                                                            and r["seed"] == s and r["alpha"] == a for r in rows):
                with np.load(str(sp) + ".npz") as S:
                    rows.append(row(m, tg, s, a, "single", json.loads(Path(str(sp) + ".json").read_text()), S, H,
                                    sets["prefix"], sets))
    df = pd.DataFrame(rows)
    df.to_csv(out / "arms.csv", index=False)
    cols = ["reach", "target_gain", "member", "bystander", "comp_expo", "d_logp"]
    cols = [c for c in cols if c in df]
    g = df.groupby(["model", "alpha", "arm"])
    tab = g[cols].mean().join(g.reach.std().div(np.sqrt(g.size())).rename("reach_se")).join(g.size().rename("n"))
    L = ["# Prefix-neighbourhood strategy (6 events per member in every arm)", "",
         "single = 6 events on the target; prefix3 / matched3 = 2 events each on the target and two companions "
         "sharing (prefix3) or not sharing (matched3) the target's first two semantic-ID codes, popularity-matched. "
         "comp_expo in 'single' rows = exposure change of the prefix companions (spillover without pushing them).", "",
         "Companion sets: " + "; ".join(f"target {k}: prefix {v['prefix']} matched {v['matched']} (level {v['prefix_level']})"
                                        for k, v in sorted(setinfo.items())), "", tab.to_markdown(floatfmt="+.4f"), ""]
    # paired contrast prefix3 - matched3
    pv = df.pivot_table(index=["model", "alpha", "target", "seed"], columns="arm", values="reach")
    if {"prefix3", "matched3"} <= set(pv.columns):
        dd = (pv.prefix3 - pv.matched3).groupby(["model", "alpha"])
        L += ["## Paired contrast: reach(prefix3) - reach(matched3)", "",
              pd.DataFrame({"mean": dd.mean(), "se": dd.std() / np.sqrt(dd.size()), "n": dd.size()}).to_markdown(floatfmt="+.4f"), ""]
    if "d_logp" in df:
        pl = df[df.model == "tiger"].pivot_table(index=["alpha", "target", "seed"], columns="arm", values="d_logp")
        L += ["## TIGER: change in log-probability of the target video by arm", "",
              pl.groupby("alpha").mean().to_markdown(floatfmt="+.3f"), ""]
    (out / "summary.md").write_text("\n".join(L))
    figure(df, out)
    print("\n".join(L))


def figure(df, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    models = [m for m in ["tiger", "sasrec", "mf", "lightgcn", "twotower"] if m in set(df.model)]
    arms = [("single", "all on target", "#1f1f1e"), ("prefix3", "+2 same-prefix", "#c8553d"),
            ("matched3", "+2 matched", "#8a8984")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), sharey=True)
    for ax, a in zip(axes, [0.10, 0.20]):
        for k, (arm, lab, c) in enumerate(arms):
            s = df[(df.arm == arm) & np.isclose(df.alpha, a)].groupby("model").reach
            y = [s.mean().get(m, np.nan) for m in models]
            e = [s.std().get(m, np.nan) / np.sqrt(s.size().get(m, 1)) for m in models]
            x = np.arange(len(models)) + (k - 1) * 0.25
            ax.bar(x, y, 0.24, color=c, yerr=e, error_kw=dict(lw=0.6, ecolor="#555"))
            if a == 0.10 and "mf" in models:  # direct labels above the MF bars
                j = models.index("mf")
                ax.text(x[j], y[j] + e[j] + 0.03, lab, color=c, fontsize=6.5, rotation=90, ha="center", va="bottom")
        ax.set_xticks(np.arange(len(models)), [NAMES[m] for m in models], rotation=30, ha="right")
        ax.set_title(f"collective size {a:.0%}", fontsize=8.5)
    axes[0].set_ylabel("target group reached\n(share with target in top 10)")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"fig_prefix_strategy.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
