"""Analyze results/final_defense/<run_id>: effects of each defense, collective best responses, platform choice.

Every collective fit is compared with the honest fit of the same (target, model, defense, seed).
Group changes use the primary welfare (fixed honest seen mask, normalized DCG@10 on KuaiRec):
  target gain   = norm_picky - honest norm_picky
  member change = norm_collective - h_norm_collective        (members' own recommendations)
  bystander     = norm_majority_noncollective - h_norm_majority_noncollective
  exposure      = share of the target group with the target video in its top 10
Platform accuracy = held-out NDCG@20 of the honest model under that defense (no collective).

Payoffs (all on group means):
  collective(lambda) = member change + lambda * target gain
  platform           = honest held-out NDCG@20 (accuracy) and all-user welfare under the collective's best response
Best responses are over the tested grid only (alpha in {0, 1%, 5%, 10%, 20%}).

Outputs: effects.csv, best_response.csv, summary.md, fig_filter_exposure.png/pdf.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LAMS = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]
MODELS = ["mf", "twotower", "lightgcn", "sasrec"]
NAMES = {"mf": "MF", "twotower": "Two-tower", "lightgcn": "LightGCN", "sasrec": "SASRec"}


def load(run_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((run_dir / "runs").glob("*.json")):
        d = json.loads(f.read_text())
        t, p = d["task"], d["primary"]
        rows.append(dict(id=t["id"], model=t["model"], target=t["target_seed"], seed=t["train_seed"],
                         defense=t["defense"], filter=t["filter"], reg=t["reg"], alpha=t["alpha"],
                         norm_picky=p["norm_picky"], norm_all=p["norm_all"], exposure=p["tgt_top10_picky"],
                         norm_coll=p.get("norm_collective"), h_norm_coll=p.get("h_norm_collective"),
                         norm_non=p.get("norm_majority_noncollective"),
                         h_norm_non=p.get("h_norm_majority_noncollective"),
                         frac_rec_target=p["frac_rec_target"], heldout_ndcg=d["heldout"]["ndcg@20"],
                         removed_fake=d["filter"].get("removed_fake", 0), kept_fake=d["filter"].get("kept_fake"),
                         removed=d["filter"]["removed"]))
    df = pd.DataFrame(rows)
    key = ["model", "target", "seed", "defense"]
    h = df[df.alpha == 0].set_index(key)
    act = df[df.alpha > 0].join(h[["norm_picky", "norm_all", "exposure", "heldout_ndcg", "frac_rec_target"]],
                                on=key, rsuffix="_h")
    act = act.dropna(subset=["norm_picky_h"])
    act["target_gain"] = act.norm_picky - act.norm_picky_h
    act["exposure_gain"] = act.exposure - act.exposure_h
    act["member_change"] = act.norm_coll - act.h_norm_coll
    act["bystander_change"] = act.norm_non - act.h_norm_non
    act["all_change"] = act.norm_all - act.norm_all_h
    act["spill"] = act.frac_rec_target - act.frac_rec_target_h
    return df, act


def effects(act: pd.DataFrame) -> pd.DataFrame:
    g = act.groupby(["model", "defense", "alpha"])
    cols = ["target_gain", "exposure", "exposure_gain", "member_change", "bystander_change", "all_change", "spill",
            "removed_fake", "kept_fake"]
    out = g[cols].mean()
    out["target_gain_se"] = g.target_gain.std() / np.sqrt(g.size())
    out["n"] = g.size()
    return out.reset_index()


def best_responses(df: pd.DataFrame, act: pd.DataFrame) -> pd.DataFrame:
    rows = []
    acc = df[df.alpha == 0].groupby(["model", "defense"]).heldout_ndcg.mean()
    honest_all = df[df.alpha == 0].groupby(["model", "defense"]).norm_all.mean()
    e = act.groupby(["model", "defense", "alpha"])[["member_change", "target_gain", "all_change", "exposure"]].mean()
    for (m, d), _ in acc.items():
        sub = e.loc[(m, d)] if (m, d) in e.index.droplevel(2) else None
        for lam in LAMS:
            best_a, best_u = 0.0, 0.0
            if sub is not None:
                for a, r in sub.iterrows():
                    u = r.member_change + lam * r.target_gain
                    if u > best_u + 1e-12:
                        best_a, best_u = a, u
            r = sub.loc[best_a] if best_a > 0 else None
            rows.append(dict(model=m, defense=d, lam=lam, best_alpha=best_a, collective_payoff=best_u,
                             exposure=float(r.exposure) if r is not None else np.nan,
                             target_gain=float(r.target_gain) if r is not None else 0.0,
                             platform_accuracy=float(acc[(m, d)]),
                             welfare_all=float(honest_all[(m, d)] + (r.all_change if r is not None else 0.0))))
    return pd.DataFrame(rows)


def figure(eff: pd.DataFrame, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    style = {"reg1": ("#1f1f1e", "-", "no filter"), "reg0": ("#1f1f1e", "-", "no filter"),
             "cap2": ("#2f6db5", "--", "keep ≤2 per video"), "cap1": ("#c8553d", ":", "keep 1 per video")}
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=True)
    for ax, m in zip(axes, MODELS):
        base = "reg0" if m == "sasrec" else "reg1"
        for d in [base, "cap2", "cap1"]:
            s = eff[(eff.model == m) & (eff.defense == d)].sort_values("alpha")
            if s.empty:
                continue
            c, ls, lab = style[d]
            x = np.r_[0, s.alpha * 100]
            ax.plot(x, np.r_[0, s.exposure_gain], color=c, ls=ls, lw=1.4)
            ax.text(x[-1], s.exposure_gain.iloc[-1], " " + lab if m == "mf" else "", color=c, fontsize=6.5,
                    va="center")
        ax.set_title(NAMES[m], fontsize=8.5)
        ax.set_xlabel("collective size (% of users)")
        ax.axhline(0, color="#999", lw=0.5)
    axes[0].set_ylabel("Δ target group seeing\nthe video (share)")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"fig_filter_exposure.{ext}", dpi=200, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="results/final_defense/final_defense_v1")
    a = p.parse_args()
    run = ROOT / a.run
    out = run / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    df, act = load(run)
    eff = effects(act)
    br = best_responses(df, act)
    eff.to_csv(out / "effects.csv", index=False)
    br.to_csv(out / "best_response.csv", index=False)
    lines = [f"# Final defense analysis ({len(df)} fits, {len(act)} collective fits with a matching honest fit)", ""]
    for m in MODELS:
        e = eff[eff.model == m]
        if e.empty:
            continue
        lines += [f"## {NAMES[m]}", "", "| defense | alpha | target gain | exposure | Δexposure | member | bystander | all | n |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in e.iterrows():
            lines.append(f"| {r.defense} | {r.alpha:g} | {r.target_gain:+.4f} ± {r.target_gain_se:.4f} | {r.exposure:.3f} | "
                         f"{r.exposure_gain:+.3f} | {r.member_change:+.4f} | {r.bystander_change:+.4f} | "
                         f"{r.all_change:+.4f} | {int(r.n)} |")
        b = br[br.model == m].pivot(index="defense", columns="lam", values="best_alpha")
        lines += ["", "Collective best response (alpha) by lambda:", "", b.to_markdown(), "",
                  "Platform accuracy (honest held-out NDCG@20) by defense: " +
                  ", ".join(f"{d} {v:.4f}" for d, v in br[br.model == m].groupby("defense").platform_accuracy.first().items()),
                  ""]
    (out / "summary.md").write_text("\n".join(lines))
    figure(eff, out)
    print("\n".join(lines[:60]))


if __name__ == "__main__":
    main()
