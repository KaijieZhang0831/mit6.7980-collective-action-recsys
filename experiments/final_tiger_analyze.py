"""Analyze results/final_tiger: TIGER collective effects and semantic-ID prefix spillover.

Spillover sets (eval videos only, target excluded), defined from content-only semantic IDs:
  P1 = videos sharing the target's first code; P2 = sharing the first two codes.
  C1 / C2 = for each video in P1 / P2, the closest video in honest training popularity that does not
            share the target's first code (popularity-matched control).
Per fit vs. the honest fit with the same (target, seed):
  d_logp   = mean over eval users of the change in log P(video) for videos in the set (TIGER only)
  d_expo   = change in the share of eval users with any video of the set in their top 10
The same exposure measure is computed for the four other models from results/final_defense (default
defense, same targets, seeds and collective sizes), as a check that prefix spillover is specific to
generative retrieval over semantic IDs rather than to content similarity.

Outputs (results/final_tiger/analysis): effects.csv, spillover.csv, summary.md, fig_prefix_spillover.png/pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TIG = ROOT / "results/final_tiger"
DEF = ROOT / "results/final_defense/final_defense_v1"
NAMES = {"tiger": "TIGER", "mf": "MF", "twotower": "Two-tower", "lightgcn": "LightGCN", "sasrec": "SASRec"}


def item_sets(target_seed: int):
    import sys

    sys.path.insert(0, str(ROOT / "experiments"))
    from ms3_suite import world_and_params

    w, _ = world_and_params(dict(dataset="kuairec", model="mf", target_seed=target_seed))
    z = np.load(TIG / "semantic_ids.npz")
    core = z["core"][w.eval_items]                       # eval item -> codes
    t = int(w.data.target_item)
    pop = np.bincount(w.log.items, minlength=w.log.n_items)[w.eval_items].astype(float)
    p1 = np.flatnonzero((core[:, 0] == core[t, 0]) & (np.arange(len(core)) != t))
    p2 = np.flatnonzero((core[:, 0] == core[t, 0]) & (core[:, 1] == core[t, 1]) & (np.arange(len(core)) != t))
    pool = np.flatnonzero(core[:, 0] != core[t, 0])

    def matched(s):
        used, out = set(), []
        for i in s:
            cand = [j for j in pool if j not in used]
            j = min(cand, key=lambda j: (abs(np.log1p(pop[j]) - np.log1p(pop[i])), j))
            used.add(j)
            out.append(j)
        return np.asarray(out, int)

    return dict(P1=p1, P2=p2, C1=matched(p1), C2=matched(p2)), t


def expo(top, s, k=10):
    return float(np.isin(top[:, :k], s).any(1).mean()) if len(s) else np.nan


def main():
    out = TIG / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    rows, spill = [], []
    sets = {tg: item_sets(tg) for tg in [0, 1, 2]}
    for f in sorted((TIG / "runs").glob("*.json")):
        d = json.loads(f.read_text())
        t, p = d["task"], d["primary"]
        rows.append(dict(model="tiger", target=t["target_seed"], seed=t["train_seed"], alpha=t["alpha"],
                         norm_picky=p["norm_picky"], exposure=p["tgt_top10_picky"], norm_all=p["norm_all"],
                         member=p.get("norm_collective", np.nan) - p.get("h_norm_collective", np.nan),
                         bystander=p.get("norm_majority_noncollective", np.nan) - p.get("h_norm_majority_noncollective", np.nan),
                         heldout_ndcg=d["heldout"]["ndcg@20"]))
    eff = pd.DataFrame(rows)
    # spillover: TIGER (scores + top lists) and the other models (top lists) at their default defense
    sources = [("tiger", TIG / "runs", "kuairec_tiger_t{t}_s{s}_a{a}_{st}")]
    for m, dname in [("mf", "reg1"), ("twotower", "reg1"), ("lightgcn", "reg1"), ("sasrec", "reg0")]:
        sources.append((m, DEF / "runs", f"kuairec_{m}_t{{t}}_s{{s}}_{dname}_a{{a}}_{{st}}"))
    for model, folder, pat in sources:
        for tg in [0, 1, 2]:
            S, tgt = sets[tg]
            for s in [0, 1, 2]:
                hp = folder / (pat.format(t=tg, s=s, a="0", st="honest") + ".npz")
                if not hp.exists():
                    continue
                with np.load(hp) as z:
                    htop = z["top"]
                    hsc = z["scores_eval"].astype(np.float32) if "scores_eval" in z.files else None
                for a in [0.01, 0.05, 0.1, 0.2]:
                    ap = folder / (pat.format(t=tg, s=s, a=f"{a:g}", st="act") + ".npz")
                    if not ap.exists():
                        continue
                    with np.load(ap) as z:
                        top = z["top"]
                        sc = z["scores_eval"].astype(np.float32) if "scores_eval" in z.files else None
                    r = dict(model=model, target=tg, seed=s, alpha=a,
                             d_expo_target=expo(top, [tgt]) - expo(htop, [tgt]))
                    for name, idx in S.items():
                        r[f"d_expo_{name}"] = expo(top, idx) - expo(htop, idx)
                        if sc is not None and len(idx):
                            r[f"d_logp_{name}"] = float((sc[:, idx] - hsc[:, idx]).mean())
                    if sc is not None:
                        others = np.setdiff1d(np.arange(sc.shape[1]), np.r_[S["P1"], [tgt]])
                        r["d_logp_rest"] = float((sc[:, others] - hsc[:, others]).mean())
                        r["d_logp_target"] = float((sc[:, tgt] - hsc[:, tgt]).mean())
                    spill.append(r)
    sp = pd.DataFrame(spill)
    eff.to_csv(out / "effects.csv", index=False)
    sp.to_csv(out / "spillover.csv", index=False)
    lines = ["# TIGER analysis", "", "Set sizes (eval videos): " +
             "; ".join(f"target {tg}: " + ", ".join(f"{k} {len(v)}" for k, v in sets[tg][0].items()) for tg in sets), ""]
    if not eff.empty:
        h = eff[eff.alpha == 0].set_index(["target", "seed"])
        a = eff[eff.alpha > 0].join(h[["norm_picky", "exposure", "norm_all"]], on=["target", "seed"], rsuffix="_h")  # noqa
        a["target_gain"] = a.norm_picky - a.norm_picky_h
        a["exposure_gain"] = a.exposure - a.exposure_h
        a["all_change"] = a.norm_all - a.norm_all_h
        g = a.groupby("alpha")[["target_gain", "exposure", "exposure_gain", "member", "bystander", "all_change"]].mean()
        lines += ["## TIGER collective effects (mean over targets x seeds)", "", g.to_markdown(floatfmt="+.4f"), "",
                  f"Honest held-out NDCG@20 (platform-observable): {eff[eff.alpha == 0].heldout_ndcg.mean():.4f}", ""]
    if not sp.empty:
        cols = [c for c in sp.columns if c.startswith("d_")]
        g = sp.groupby(["model", "alpha"])[cols].mean()
        lines += ["## Spillover (mean change vs honest)", "", g.to_markdown(floatfmt="+.4f"), ""]
        figure(sp, out)
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def figure(sp, out):
    """TIGER only: change in log-probability (vs honest) of the target, of videos sharing its semantic-ID
    prefix, of popularity-matched videos without the prefix, and of all other videos."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    g = sp[sp.model == "tiger"].groupby("alpha").mean(numeric_only=True).reset_index()
    if g.empty:
        return
    x = np.r_[0, g.alpha * 100]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 2.2))
    a1.plot(x, np.r_[0, g.d_logp_target], color="#1f1f1e", lw=1.6)
    a1.set_ylabel("change in log-probability\nof the target video")
    lines = [("d_logp_P2", "share first two codes", "#c8553d", "-"), ("d_logp_P1", "share first code", "#c8553d", "--"),
             ("d_logp_C1", "matched, no shared code", "#8a8984", "-"), ("d_logp_rest", "all other videos", "#8a8984", ":")]
    for col, lab, c, ls in lines:
        y = np.r_[0, g[col]]
        a2.plot(x, y, color=c, ls=ls, lw=1.3)
        a2.text(x[-1], y[-1], " " + lab, color=c, fontsize=6.5, va="center")
    a2.axhline(0, color="#999", lw=0.5)
    a2.set_ylabel("change in log-probability\n(mean over videos)")
    for a in (a1, a2):
        a.set_xlabel("collective size (% of users)")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"fig_prefix_spillover.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
