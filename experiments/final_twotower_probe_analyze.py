"""Analysis of the two-tower structure probe (experiments/final_twotower_probe.py).

Per collective fit, compared with the honest fit of the same (arm, target, seed):
  exposure        share of the niche group (target group) with the target video in its top 10
  target_gain     change in the niche group's mean top-10 DCG utility
  d_score_<g>     change in the target's mean score for group g: niche, members of the collective, others
                  (per user from the saved scores, so members are compared with their own honest scores)
  top10_<g>       share of group g with the target in its top 10
  cos_target_others  cosine between the target vector and the mean vector of the other users (the direction
                  most users share)
Outputs (results/final_twotower_probe/<run_id>/analysis): effects.csv, summary.csv, summary.md, fig_*.png/pdf.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "base": "tuned (β=1, τ=0.1, cosine, wd 1e-6)",
    "logq_b05": "logQ β = 0.5", "logq_b0": "logQ β = 0", "logq_frozen": "logQ from honest views only",
    "tau005": "τ = 0.05", "tau03": "τ = 0.3",
    "reg1e-4": "cosine, wd 1e-4", "dot": "dot product, wd 1e-6", "dot_reg1e-4": "dot product, wd 1e-4",
    "uid": "+ user-id embedding", "uniform_neg": "uniform negatives", "nofeat": "no item categories",
}
MECH = ["thr10_niche", "margin_niche", "rank_med_niche", "cos_target_mean_niche", "cos_target_mean_bystander",
        "target_cos_popdir", "target_rawnorm_pct", "target_logq_train", "corr_itempop_meanscore"]
BLUE, RED, GOLD, GREEN, GREY = "#2F5D8A", "#B0563B", "#C49A2C", "#4E8A5B", "#8C8C8C"


def load(run: Path) -> pd.DataFrame:
    rows, runs = [], run / "runs"
    for f in sorted(runs.glob("*.json")):
        d = json.loads(f.read_text())
        t, p, m = d["task"], d["primary"], d["mech"]
        r = dict(arm=t["arm"], target=t["target_seed"], seed=t["train_seed"], alpha=t["alpha"],
                 norm_picky=p["norm_picky"], norm_all=p["norm_all"], exposure=p["tgt_top10_picky"],
                 heldout_ndcg=d["heldout"]["ndcg@20"], **{k: m.get(k, np.nan) for k in MECH})
        if t["strategy"] == "act":  # per-user comparison with the honest fit of the same arm/target/seed
            hid = f"kuairec_tt_t{t['target_seed']}_s{t['train_seed']}_{t['arm']}_a0_honest.npz"
            with np.load(f.with_suffix(".npz")) as z, np.load(runs / hid) as h:
                mem, niche = z["members"], z["picky_users"]
                rest = np.setdiff1d(np.arange(len(z["utility"])), np.r_[mem, niche])
                ds, du, rk = z["tgt_score"] - h["tgt_score"], z["utility"] - h["utility"], z["tgt_rank_unseen"]
                for g, idx in (("niche", niche), ("members", mem), ("others", rest)):
                    r[f"d_score_{g}"] = float(ds[idx].mean())
                    r[f"d_util_{g}"] = float(du[idx].mean())
                    r[f"top10_{g}"] = float((rk[idx] < 10).mean())
                r["n_niche"], r["n_members"] = len(niche), len(mem)
        rows.append(r)
    return pd.DataFrame(rows)


def effects(df: pd.DataFrame) -> pd.DataFrame:
    key = ["arm", "target", "seed"]
    h = df[df.alpha == 0].set_index(key)[["norm_picky", "exposure", "heldout_ndcg", "cos_target_mean_bystander"]]
    a = df[df.alpha > 0].merge(h, left_on=key, right_index=True, suffixes=("", "_h"))
    a["target_gain"] = a.norm_picky - a.norm_picky_h
    a["exposure_gain"] = a.exposure - a.exposure_h
    a["reached"] = a.exposure * a.n_niche
    return a


def summarize(a: pd.DataFrame) -> pd.DataFrame:
    cols = ["exposure", "exposure_h", "exposure_gain", "target_gain", "heldout_ndcg_h", "d_score_niche",
            "d_score_members", "d_score_others", "d_util_members", "d_util_others", "top10_members", "top10_others",
            "cos_target_mean_bystander", "cos_target_mean_bystander_h", "target_cos_popdir", "reached", "n_niche",
            "n_members"]
    g = a.groupby(["arm", "alpha"])
    s = g[cols].mean()
    s["exposure_se"] = g.exposure.std() / np.sqrt(g.size())
    s["n"] = g.size()
    return s.reset_index()


# ---------------------------------------------------------------- figures
ORDER = [0.01, 0.02, 0.05, 0.10, 0.20, 0.50]


def _x(alphas):
    return [ORDER.index(round(float(x), 2)) for x in alphas]


def _style():
    import matplotlib as mpl

    mpl.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 9.5, "font.family": "DejaVu Sans", "axes.edgecolor": "0.35"})


def _axes(ax, ylabel, ylim=(0, 1), pct=True, room=1.9):
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([f"{int(round(o * 100))}%" for o in ORDER])
    ax.set_xlim(-0.3, len(ORDER) - 1 + room)
    if ylim:
        ax.set_ylim(*ylim)
    if pct:
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("collective size (share of mainstream users)")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="0.92", lw=0.6)


def _line(ax, s, arm, col, color, label, dy=0.0, lw=1.7, ls="-", at=-1):
    r = s[s.arm == arm].sort_values("alpha")
    x, y = _x(r.alpha), r[col].to_numpy()
    ax.plot(x, y, color=color, lw=lw, ls=ls, marker="o", ms=3)
    ax.text(x[at] + 0.15, y[at] + dy, label, color=color, fontsize=8, va="center")


def _save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def reference() -> pd.DataFrame:
    f = ROOT / "results/final_defense/final_defense_v1/analysis/effects.csv"
    e = pd.read_csv(f)
    return e[((e.defense == "reg1") & (e.model != "sasrec")) | ((e.model == "sasrec") & (e.defense == "reg0"))]


def _refs(ax, ref, models=("mf", "lightgcn")):
    names = {"mf": "MF", "lightgcn": "LightGCN", "sasrec": "SASRec"}
    for m in models:
        r = ref[ref.model == m].sort_values("alpha")
        ax.plot(_x(r.alpha), r.exposure, color="0.72", lw=1.1, marker="o", ms=2.5)
        ax.text(_x(r.alpha)[-1] + 0.15, r.exposure.iloc[-1], names[m], color="0.55", fontsize=7.5, va="center")


def fig_lines(s, ref, spec, name, out, title, refs=("mf", "lightgcn"), notes=()):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    if refs:
        _refs(ax, ref, refs)
    for arm, color, label, dy, *at in spec:
        _line(ax, s, arm, "exposure", color, label, dy, at=at[0] if at else -1)
    for label, color, xy, xytext in notes:  # labels placed away from crowded lines, with a leader line
        ax.annotate(label, xy, xytext=xytext, color=color, fontsize=8,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.7))
    _axes(ax, "niche users with the video in top 10")
    ax.set_title(title, loc="left")
    _save(fig, out, name)


def fig_norm_reg(s, out):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
    for ax, (title, spec) in zip(axs, [
        ("Cosine score (outputs L2-normalized)", [("base", BLUE, "wd 1e-6 (tuned)", 0), ("reg1e-4", RED, "wd 1e-4", 0)]),
        ("Plain dot product (no normalization)", [("dot", BLUE, "wd 1e-6", 0), ("dot_reg1e-4", RED, "wd 1e-4", 0)]),
    ]):
        for arm, color, label, dy in spec:
            _line(ax, s, arm, "exposure", color, label, dy)
        _axes(ax, "niche users with the video in top 10" if ax is axs[0] else "", room=2.2)
        ax.set_title(title, loc="left")
    fig.tight_layout()
    _save(fig, out, "fig_norm_reg")


def fig_mechanism(s, out):
    """Change in the target's score for members, niche users and everyone else, vs. the honest fit."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for ax, arm, title in zip(axs, ("base", "tau03"), ("τ = 0.1 (tuned)", "τ = 0.3")):
        r = s[s.arm == arm].sort_values("alpha")
        x = _x(r.alpha)
        for col, c, lab in (("d_score_members", RED, "members"), ("d_score_niche", BLUE, "niche users"),
                            ("d_score_others", GREY, "everyone else")):
            y = r[col].to_numpy()
            ax.plot(x, y, color=c, lw=1.7, marker="o", ms=3)
            if arm != "base":  # same colors in both panels; the right panel's lines are far enough apart to label
                ax.text(x[-1] + 0.15, y[-1], lab, color=c, fontsize=8, va="center")
        _axes(ax, "change in the video's score (cosine)" if arm == "base" else "", ylim=None, pct=False, room=2.0)
        ax.axhline(0, color="0.75", lw=0.7)
        ax.set_title(title, loc="left")
    lo = min(a.get_ylim()[0] for a in axs)
    hi = max(a.get_ylim()[1] for a in axs)
    for a in axs:
        a.set_ylim(min(lo, -0.05), hi)
    fig.tight_layout()
    _save(fig, out, "fig_mechanism")


def fig_geometry(s, out):
    """Cosine between the target vector and the mean vector of non-member, non-niche users."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for arm, color, label in (("tau03", GOLD, "τ = 0.3"), ("uniform_neg", GREEN, "uniform negatives"),
                              ("base", BLUE, "tuned"), ("logq_frozen", RED, "q from honest views")):
        r = s[s.arm == arm].sort_values("alpha")
        x, y = [-0.0, *_x(r.alpha)], [r.cos_target_mean_bystander_h.iloc[0], *r.cos_target_mean_bystander]
        x = [-1, *x[1:]]
        ax.plot(x, y, color=color, lw=1.7, marker="o", ms=3)
        ax.text(x[-1] + 0.15, y[-1], label, color=color, fontsize=8, va="center")
    ax.axhline(0, color="0.75", lw=0.7)
    ax.set_xticks(range(-1, len(ORDER)))
    ax.set_xticklabels(["none", *[f"{int(round(o * 100))}%" for o in ORDER]])
    ax.set_xlim(-1.3, len(ORDER) + 1.3)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("collective size (share of mainstream users)")
    ax.set_ylabel("cosine(video, average bystander)")
    ax.grid(axis="y", color="0.92", lw=0.6)
    _save(fig, out, "fig_geometry")


def fig_accuracy(s, out):
    import matplotlib.pyplot as plt

    g = s.groupby("arm").agg(ndcg=("heldout_ndcg_h", "mean"), peak=("exposure", "max"),
                             big=("exposure", "last")).reset_index()
    g = g[g.arm != "logq_b0"]
    short = {"base": "tuned", "logq_b05": "β=0.5", "logq_frozen": "q from honest views", "tau005": "τ=0.05", "tau03": "τ=0.3",
             "reg1e-4": "wd 1e-4", "dot": "dot", "dot_reg1e-4": "dot, wd 1e-4", "uid": "user-id",
             "uniform_neg": "uniform neg.", "nofeat": "no categories"}
    off = {"logq_frozen": (5, -11), "base": (-30, 16), "uid": (-38, -9), "nofeat": (-58, 2), "tau005": (5, -3),
           "uniform_neg": (5, 5), "reg1e-4": (6, -11), "tau03": (6, -1)}
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.scatter(g.ndcg, g.peak, s=20, color=BLUE, zorder=3)
    for _, r in g.iterrows():
        ax.annotate(short[r.arm], (r.ndcg, r.peak), xytext=off.get(r.arm, (5, 2)), textcoords="offset points",
                    fontsize=7.5, color="0.3",
                    arrowprops=dict(arrowstyle="-", color="0.6", lw=0.6) if r.arm == "base" else None)
    ax.set_xlabel("accuracy of the model trained without the collective (NDCG@20)")
    ax.set_ylabel("best niche reach over collective sizes")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylim(0, 1)
    ax.grid(color="0.93", lw=0.6)
    _save(fig, out, "fig_accuracy")


def fig_marginal(a, out):
    """Niche users reached per 100 members added, between neighbouring collective sizes."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    spec = (("tau03", GOLD, "τ = 0.3"), ("base", BLUE, "tuned"), ("logq_frozen", RED, "q from honest views"))
    w = 0.26
    for k, (arm, color, label) in enumerate(spec):
        r = a[a.arm == arm].groupby("alpha")[["reached", "n_members"]].mean().sort_index()
        reach = np.r_[0.0, r.reached.to_numpy()]
        mem = np.r_[0.0, r.n_members.to_numpy()]
        m = 100 * np.diff(reach) / np.diff(mem)
        x = np.arange(len(m)) + (k - 1) * w
        ax.bar(x, m, width=w, color=color)
        ax.text(0.98, 0.95 - 0.08 * k, label, color=color, fontsize=8.5, ha="right", va="top", transform=ax.transAxes)
    ax.axhline(0, color="0.4", lw=0.7)
    labs = ["0→1%", "1→2%", "2→5%", "5→10%", "10→20%", "20→50%"]
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs)
    ax.set_xlabel("collective grows from → to")
    ax.set_ylabel("niche users reached per 100 new members")
    ax.grid(axis="y", color="0.92", lw=0.6)
    _save(fig, out, "fig_marginal")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="results/final_twotower_probe/tt_probe_v1")
    a = p.parse_args()
    run = (ROOT / a.run).resolve()
    out = run / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    df = load(run)
    eff = effects(df)
    s = summarize(eff)
    eff.to_csv(out / "effects.csv", index=False)
    s.to_csv(out / "summary.csv", index=False)
    lines = ["# Two-tower structure probe (KuaiRec): means over 3 targets x 3 seeds", "",
             "exposure = niche users with the target in top 10; Δscore = change in the target's cosine score vs. the "
             "honest fit of the same arm; cos = cosine(target, mean vector of non-member non-niche users).", ""]
    for arm, name in ARMS.items():
        r = s[s.arm == arm]
        if r.empty:
            continue
        lines += [f"## {arm}: {name}", "",
                  f"honest held-out NDCG@20 {r.heldout_ndcg_h.iloc[0]:.4f}; honest exposure {r.exposure_h.iloc[0]:.3f}; "
                  f"honest cos {r.cos_target_mean_bystander_h.iloc[0]:+.2f}", "",
                  "| alpha | exposure | members top-10 | others top-10 | Δscore niche | Δscore members | Δscore others | cos | niche gain (DCG) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, x in r.iterrows():
            lines.append(f"| {x.alpha:g} | {x.exposure:.3f} ± {x.exposure_se:.3f} | {x.top10_members:.3f} | "
                         f"{x.top10_others:.3f} | {x.d_score_niche:+.3f} | {x.d_score_members:+.3f} | "
                         f"{x.d_score_others:+.3f} | {x.cos_target_mean_bystander:+.2f} | {x.target_gain:+.4f} |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    _style()
    ref = reference()
    fig_lines(s, ref, [("base", BLUE, "two-tower", 0)], "fig_overview", out,
              "Two-tower vs. MF and LightGCN (KuaiRec)", refs=("mf", "lightgcn"))
    fig_lines(s, ref, [("logq_b05", GOLD, "β = 0.5", 0.03), ("base", BLUE, "β = 1 (tuned)", -0.01),
                       ("logq_frozen", RED, "q from honest views", 0.05, 1)],
              "fig_logq", out, "Two-tower trained with logits − β·log q(video)", refs=())
    fig_lines(s, ref, [("tau03", GOLD, "τ = 0.3", 0), ("base", BLUE, "τ = 0.1 (tuned)", 0.02),
                       ("tau005", RED, "τ = 0.05", -0.02)], "fig_temperature", out,
              "Two-tower scored by cosine / τ", refs=())
    fig_lines(s, ref, [("uniform_neg", GREEN, "uniform negatives", 0.02), ("base", BLUE, "tuned", 0.03),
                       ("uid", GOLD, "", 0), ("nofeat", RED, "no categories", -0.03)],
              "fig_other", out, "Two-tower with one other part changed", refs=(),
              notes=[("+ user-id", GOLD, (3.0, 0.743), (2.2, 0.93))])
    fig_norm_reg(s, out)
    fig_mechanism(s, out)
    fig_geometry(s, out)
    fig_accuracy(s, out)
    fig_marginal(eff, out)
    print(f"{len(df)} fits, {len(eff)} collective fits -> {out}")


if __name__ == "__main__":
    main()
