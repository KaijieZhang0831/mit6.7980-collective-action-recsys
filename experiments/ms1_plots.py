"""Figures + summary table for Milestone 1 (reads results/ms1/*.csv).

Usage: python experiments/ms1_plots.py --res results/ms1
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

# categorical slots in fixed order (dataviz reference palette, light mode)
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
     "magenta": "#e87ba4", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
     "grid": "#e1e0d9", "surface": "#fcfcfb", "band": "#e8e7e1"}
GROUPS = [("majority", "Majority", C["blue"]), ("picky", "Picky (target) group", C["orange"]),
          ("other_minority", "Other minority", C["aqua"]), ("collective", "Collective members", C["yellow"])]
COMPS = [("random", C["blue"]), ("stratified", C["orange"]), ("concentrated", C["aqua"]),
         ("heavy", C["yellow"]), ("light", C["magenta"])]
TITLES = {"toy": "Paper toy matrix (v1 App.)", "clean": "Random block, paper-like",
          "rich": "Random block, richer", "rich_overlap": "Overlapping tastes"}

plt.rcParams.update({
    "figure.facecolor": C["surface"], "axes.facecolor": C["surface"], "savefig.facecolor": C["surface"],
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": C["ink2"], "xtick.color": C["muted"],
    "ytick.color": C["muted"], "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "axes.titlecolor": C["ink"], "legend.frameon": False, "lines.linewidth": 2,
})


def mean_band(ax, g, x, y, color, label):
    s = g.groupby(x)[y].agg(["mean", "std"]).reset_index()
    ax.plot(s[x], s["mean"], color=color, label=label)
    ax.fill_between(s[x], s["mean"] - s["std"].fillna(0), s["mean"] + s["std"].fillna(0),
                    color=color, alpha=0.15, linewidth=0)


def fig_eta_sweep(e: pd.DataFrame, th: pd.DataFrame, out: Path):
    ds = [d for d in TITLES if d in e.dataset.unique()]
    fig, axes = plt.subplots(len(ds), 3, figsize=(12, 2.7 * len(ds)), squeeze=False)
    for r, d in enumerate(ds):
        g = e[e.dataset == d]
        t = th[th.dataset == d]
        honest = g[g.eta == 0].set_index("seed")["sw_all"]
        g = g.assign(sw_rel=100 * (g.sw_all / g.seed.map(honest) - 1))
        a0, a1, a2 = axes[r]
        # theory shading + eta*
        for ax in axes[r]:
            if "theory_intervals" in t and t.theory_intervals.notna().any():
                for ivs in t.theory_intervals.dropna():
                    for lo, hi in json.loads(ivs):
                        ax.axvspan(lo, hi, color=C["band"], alpha=0.5, linewidth=0, zorder=0)
                es = t.eta_star[t.eta_star > 0]
                if len(es):
                    ax.axvline(es.median(), color=C["ink2"], ls="--", lw=1, zorder=1)
                if t.kappa.notna().any():
                    ax.axvline(t.kappa.median(), color=C["muted"], ls=":", lw=1, zorder=1)
        for key, lab, col in GROUPS:
            mean_band(a0, g, "eta", f"hit_{key}", col, lab)
        a0.set_ylim(-0.03, 1.03)
        a0.set_ylabel("share given true favourite")
        a0.set_title(f"{TITLES[d]}  (alpha = {g.alpha.iloc[0]:.2f})", loc="left")
        mean_band(a1, g, "eta", "sw_rel", C["blue"], "Total welfare")
        ps = g.groupby("eta").pareto_success.mean()
        a1.set_ylabel("total welfare vs honest (%)")
        a1.set_title("Total welfare change", loc="left")
        a1b_y = a1.get_ylim()
        succ = ps[ps > 0]
        if len(succ):
            a1.scatter(succ.index, np.full(len(succ), a1b_y[0]), s=10, color=C["orange"],
                       marker="|", label="Pareto success (any seed)")
        mean_band(a2, g, "eta", "k_star", C["ink2"], "k*")
        a2.set_ylabel("learned rank k*")
        a2.set_title("Rank kept by the learner", loc="left")
        for ax in axes[r]:
            ax.set_xlabel("uprating value eta")
        best = g.groupby("eta").sw_rel.mean()
        a1.annotate(f"peak +{best.max():.1f}% at eta={best.idxmax():.2f}", xy=(best.idxmax(), best.max()),
                    xytext=(0.98, 0.95), textcoords="axes fraction", ha="right", va="top",
                    fontsize=8, color=C["ink2"])
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h1, l1 = axes[0, 1].get_legend_handles_labels()
    fig.legend(h0 + h1[1:], l0 + l1[1:], loc="upper center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.003, "Grey band: theory's sufficient eta interval (Cor. 3.1) per seed. "
             "Dashed: Alg. 1 eta* (median over seeds). Dotted: kappa. Bands: +-1 sd over 5 seeds.",
             color=C["ink2"], fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.975))
    fig.savefig(out / "fig_eta_sweep.png", dpi=150)
    plt.close(fig)


def fig_heatmaps(a: pd.DataFrame, out: Path, metric: str = "pareto_success"):
    ds = [d for d in TITLES if d in a.dataset.unique()]
    comps = [c for c, _ in COMPS if c in a.composition.unique()]
    fig, axes = plt.subplots(len(ds), len(comps), figsize=(2.6 * len(comps), 2.3 * len(ds)),
                             squeeze=False, sharex=True, sharey=True)
    for r, d in enumerate(ds):
        for c, comp in enumerate(comps):
            ax = axes[r, c]
            g = a[(a.dataset == d) & (a.composition == comp)]
            piv = g.groupby(["alpha", "eta"])[metric].mean().unstack("eta")
            im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=1,
                           extent=[piv.columns.min(), piv.columns.max(), piv.index.min(), piv.index.max()])
            th = g.theory_sufficient
            if th.notna().any() and (th == True).any():  # noqa: E712
                tp = g.assign(ts=(th == True).astype(float)).groupby(["alpha", "eta"]).ts.mean().unstack("eta")  # noqa: E712
                ax.contour(tp.columns, tp.index, tp.values, levels=[0.5], colors=[C["orange"]], linewidths=1.5)
            ax.grid(False)
            if r == 0:
                ax.set_title(comp, loc="left")
            if c == 0:
                ax.set_ylabel(f"{TITLES[d]}\ncollective fraction alpha", fontsize=8)
            if r == len(ds) - 1:
                ax.set_xlabel("eta")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01)
    cb.set_label(f"{metric.replace('_', ' ')} rate (5 seeds)")
    fig.text(0.01, 0.003, "Orange contour: region where the theory's sufficient conditions hold (majority of seeds).",
             color=C["ink2"], fontsize=8)
    fig.savefig(out / f"fig_alpha_eta_{metric}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_window_vs_alpha(a: pd.DataFrame, out: Path):
    ds = [d for d in TITLES if d in a.dataset.unique()]
    n_eta = a.eta.nunique()
    fig, axes = plt.subplots(1, len(ds), figsize=(3.2 * len(ds), 2.8), squeeze=False, sharey=True)
    for i, d in enumerate(ds):
        ax = axes[0, i]
        g = a[a.dataset == d]
        w = g.groupby(["composition", "alpha", "seed"]).pareto_success.sum().div(n_eta).reset_index()
        for comp, col in COMPS:
            mean_band(ax, w[w.composition == comp], "alpha", "pareto_success", col, comp)
        ax.set_title(TITLES[d], loc="left")
        ax.set_xlabel("collective fraction alpha")
        if i == 0:
            ax.set_ylabel("share of eta grid with\nPareto success")
            ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig_success_window_vs_alpha.png", dpi=150)
    plt.close(fig)


def summary(e: pd.DataFrame, th: pd.DataFrame, a: pd.DataFrame, out: Path):
    lines = ["# MS1 summary (auto-generated by experiments/ms1_plots.py)", ""]
    lines.append("| dataset | honest k* | honest picky hit | alpha | theory interval (mean) | Alg.1 eta* (mean) "
                 "| Pareto at eta* (seeds) | SW gain at eta* | empirical Pareto eta range (mean) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for d in [d for d in TITLES if d in e.dataset.unique()]:
        g = e[e.dataset == d]
        t = th[th.dataset == d]
        h = g[g.eta == 0]
        rng = []
        for s, gs in g.groupby("seed"):
            ok = gs[gs.pareto_success]
            if len(ok):
                rng.append((ok.eta.min(), ok.eta.max()))
        emp = (f"[{np.mean([x for x, _ in rng]):.2f}, {np.mean([y for _, y in rng]):.2f}] ({len(rng)}/5 seeds)"
               if rng else "none")
        if "eta_star" in t and t.eta_star.notna().any():
            ivs = [json.loads(x) for x in t.theory_intervals.dropna()]
            ivs = [iv[0] for iv in ivs if iv]
            tint = f"[{np.mean([x for x, _ in ivs]):.3f}, {np.mean([y for _, y in ivs]):.3f}] ({len(ivs)}/5)" if ivs else "empty"
            es = t.eta_star
            pareto = t.get("at_eta_star_pareto_success")
            npar = int(pareto.fillna(False).astype(bool).sum()) if pareto is not None else 0
            gain = t.get("at_eta_star_sw_gain")
            gain_s = f"{gain.mean():.2f}" if gain is not None and gain.notna().any() else "-"
            row = (f"| {d} | {h.k_star.mean():.1f} | {h.hit_picky.mean():.2f} | {g.alpha.iloc[0]:.2f} | {tint} | "
                   f"{es.mean():.3f} | {npar}/5 | {gain_s} | {emp} |")
        else:
            row = f"| {d} | {h.k_star.mean():.1f} | {h.hit_picky.mean():.2f} | {g.alpha.iloc[0]:.2f} | n/a | n/a | n/a | - | {emp} |"
        lines.append(row)
    if a is not None:
        ts = a.theory_sufficient == True  # noqa: E712
        viol = int((ts & ~a.pareto_success).sum())
        lines += ["", f"Alpha sweep: {len(a)} trials; theory-sufficient trials: {int(ts.sum())}; "
                  f"of those NOT Pareto-successful: {viol}.", ""]
        lines.append("Pareto-success window (share of eta grid), mean over seeds, by composition and alpha:")
        lines.append("")
        n_eta = a.eta.nunique()
        for d in [d for d in TITLES if d in a.dataset.unique()]:
            w = (a[a.dataset == d].groupby(["composition", "alpha", "seed"]).pareto_success.sum() / n_eta)
            w = w.groupby(["composition", "alpha"]).mean().unstack("composition")
            w = w.iloc[::3]
            lines += [f"**{d}**", "", w.round(2).to_markdown(), ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/ms1")
    args = ap.parse_args()
    res = Path(args.res)
    figs = res / "figures"
    figs.mkdir(exist_ok=True)
    e = pd.read_csv(res / "eta_sweep.csv")
    th = pd.read_csv(res / "theory.csv")
    a = pd.read_csv(res / "alpha_sweep.csv", low_memory=False) if (res / "alpha_sweep.csv").exists() else None
    if a is not None:
        a["theory_sufficient"] = a.theory_sufficient.map({True: True, False: False, "True": True, "False": False})
    fig_eta_sweep(e, th, figs)
    if a is not None:
        fig_heatmaps(a, figs, "pareto_success")
        fig_heatmaps(a, figs, "net_success")
        fig_window_vs_alpha(a, figs)
    summary(e, th, a, res)
    print("wrote", sorted(p.name for p in figs.iterdir()), "and summary.md")


if __name__ == "__main__":
    main()
