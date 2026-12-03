"""Participation game on the MS2 grid (stretch goal of the check-in plan). CPU only, no training.

Each majority user decides whether to join a collective of randomly chosen majority users.
Payoff of user i:  own normalized welfare change  +  lam * (total normalized welfare change of the
target group).  lam is how much i values one target user's welfare relative to its own.

From the MS2 grid (composition = random) we read, for every collective size alpha:
  c(alpha)  mean welfare change of members        (norm_collective - h_norm_collective)
  n(alpha)  mean welfare change of non-members     (norm_majority_noncollective - h_norm_majority_noncollective)
  b(alpha)  mean welfare change of the target group (norm_picky - honest_norm_picky); G = T * b
with m majority users and T target users.

Quantities reported (per dataset, model, n_fake, alpha; mean over the 3 seeds / target items):
  private  = c - n : how much better a member is than a non-member at the same alpha (lam = 0)
  lam_team = -(alpha*c + (1-alpha)*n) / G : altruism at which the majority, deciding together, prefers
             alpha over no collective (0 if the majority does not lose; nan if G <= 0)
  lam_ind  = m * (n - c) / (T * b')  : altruism at which one more member is willing to join at alpha
             (b' = finite difference of b over the alpha grid, alpha = 0 -> b = 0); 0 if n - c <= 0,
             nan if b' <= 0.
Equilibria on the grid for a list of lam: team-optimal alpha (argmax of alpha*c + (1-alpha)*n + lam*G,
alpha = 0 gives 0) and Nash-stable alphas (no member wants to leave, no non-member wants to join,
using the left / right finite differences of b). These are grid statements, not exact equilibria.

Note on welfare protocol: MS2 welfare excludes items a user interacted with in the run's own training
log, so a member is never recommended the target it promoted. MS3's primary protocol fixes the honest
seen mask instead; under that protocol members can be recommended the target.

usage: .venv/Scripts/python.exe experiments/final_participation_game.py
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAMS = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
SYN_M, SYN_T = 2000, 30  # configs/ms2_synthetic.yaml: m_maj, m_picky


def kuairec_sizes(overlap_log: Path) -> dict[int, tuple[int, int]]:
    """seed -> (m, T) from the overlap run log ('seed 0: ... |T|=29 |pool|=1382')."""
    out = {}
    for line in overlap_log.read_text(encoding="utf-8").splitlines():
        mm = re.search(r"seed (\d+): .*\|T\|=(\d+) \|pool\|=(\d+)", line)
        if mm:
            out[int(mm.group(1))] = (int(mm.group(3)), int(mm.group(2)))
    return out


def per_run(grid: pd.DataFrame, ksz: dict) -> pd.DataFrame:
    g = grid[grid.composition == "random"].copy()
    g["c"] = g.norm_collective - g.h_norm_collective
    g["n"] = g.norm_majority_noncollective - g.h_norm_majority_noncollective
    g["b"] = g.norm_picky - g.honest_norm_picky
    is_k = g.dataset == "kuairec"
    g["m"] = np.where(is_k, g.seed.map(lambda s: ksz[s][0]), SYN_M)
    g["T"] = np.where(is_k, g.seed.map(lambda s: ksz[s][1]), SYN_T)
    g["G"] = g["T"] * g["b"]
    return g[["dataset", "model", "n_fake", "alpha", "seed", "m", "T", "c", "n", "b", "G"]]


def per_alpha(r: pd.DataFrame) -> pd.DataFrame:
    agg = r.groupby(["dataset", "model", "n_fake", "alpha"]).agg(
        seeds=("seed", "nunique"), m=("m", "mean"), T=("T", "mean"),
        c=("c", "mean"), c_se=("c", "sem"), n=("n", "mean"), n_se=("n", "sem"),
        b=("b", "mean"), b_se=("b", "sem"), G=("G", "mean")).reset_index()
    rows = []
    for _, s in agg.groupby(["dataset", "model", "n_fake"]):
        s = s.sort_values("alpha").copy()
        a = np.r_[0.0, s.alpha.to_numpy()]
        bb = np.r_[0.0, s.b.to_numpy()]
        s["b_slope"] = np.diff(bb) / np.diff(a)  # left finite difference of b(alpha)
        s["n0"] = s.n.fillna(0.0)  # alpha = 1 has no non-members
        s["private"] = s.c - s.n
        maj = s.alpha * s.c + (1 - s.alpha) * s.n0
        s["majority_mean"] = maj
        s["lam_team"] = np.where(maj >= 0, 0.0, np.where(s.G > 0, -maj / s.G, np.nan))
        need = s.m * (s.n - s.c)
        s["lam_ind"] = np.where(need <= 0, 0.0,
                                np.where(s.b_slope > 0, need / (s["T"] * s.b_slope), np.nan))
        rows.append(s)
    return pd.concat(rows, ignore_index=True)


def equilibria(pa: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (ds, mdl, nf), s in pa.groupby(["dataset", "model", "n_fake"]):
        s = s.sort_values("alpha")
        a = s.alpha.to_numpy()
        c, n0, G, T, m = s.c.to_numpy(), s.n0.to_numpy(), s.G.to_numpy(), s["T"].mean(), s.m.mean()
        n = s.n.to_numpy()
        b = s.b.to_numpy()
        slope_l = s.b_slope.to_numpy()  # b'(alpha) from the left
        slope_r = np.r_[slope_l[1:], np.nan]  # from the right
        for lam in LAMS:
            team = np.r_[0.0, a * c + (1 - a) * n0 + lam * G]
            team_alpha = float(np.r_[0.0, a][int(np.nanargmax(team))])
            # alpha = 0 is stable if the first member would not join: c(a1) - 0 + lam*T*b'(0+)/m <= 0
            stable = []
            if c[0] + lam * T * slope_l[0] / m <= 0:
                stable.append(0.0)
            for k in range(len(a)):
                gain_l = c[k] - (n[k] if np.isfinite(n[k]) else n[k - 1]) + lam * T * slope_l[k] / m
                stays = gain_l >= 0  # a member does not want to leave
                if k == len(a) - 1:
                    joins_blocked = True  # nobody left to join
                else:
                    joins_blocked = c[k] - n[k] + lam * T * slope_r[k] / m <= 0
                if stays and joins_blocked:
                    stable.append(float(a[k]))
            out.append(dict(dataset=ds, model=mdl, n_fake=nf, lam=lam, team_alpha=team_alpha,
                            team_target_gain=float(np.r_[0.0, b][int(np.nanargmax(team))]),
                            nash_alphas=" ".join(f"{x:g}" for x in stable) or "none",
                            nash_max=max(stable) if stable else np.nan))
    return pd.DataFrame(out)


def fmt(x, nd=3):
    return "–" if not np.isfinite(x) else (f"{x:.{nd}f}" if abs(x) < 1e4 else f"{x:.1e}")


def summary_md(pa: pd.DataFrame, eq: pd.DataFrame, nf: int) -> str:
    L = ["# Participation game on the MS2 grid", "",
         "Auto-generated by `experiments/final_participation_game.py` from `results/ms2/tables/grid_runs_flat.csv`.",
         f"Random composition, n_fake = {nf} unless stated. c = member, n = non-member, b = target-group mean "
         "normalized welfare change vs honest; private = c − n. Means over 3 seeds (synthetic) or 3 target items "
         "(KuaiRec). See the script docstring for definitions.", ""]
    for ds in ["syn_niche", "syn_block", "syn_overlap", "kuairec"]:
        s = pa[(pa.dataset == ds) & (pa.n_fake == nf)]
        if s.empty:
            continue
        L += [f"## {ds}", "", "| model | α | b (target) | c (member) | n (non-member) | private c−n | λ_team | λ_ind |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for _, r in s.sort_values(["model", "alpha"]).iterrows():
            L.append(f"| {r.model} | {r.alpha:g} | {fmt(r.b)} | {fmt(r.c)} | {fmt(r.n)} | {fmt(r.private)} | "
                     f"{fmt(r.lam_team, 2)} | {fmt(r.lam_ind, 2)} |")
        L += ["", "Equilibria on the grid (team-optimal α vs Nash-stable α):", "",
              "| model | λ | team α | target gain at team α | Nash-stable α |", "|---|---:|---:|---:|---|"]
        e = eq[(eq.dataset == ds) & (eq.n_fake == nf)]
        for _, r in e.sort_values(["model", "lam"]).iterrows():
            L.append(f"| {r.model} | {r.lam:g} | {r.team_alpha:g} | {fmt(r.team_target_gain)} | {r.nash_alphas} |")
        L.append("")
    return "\n".join(L)


def figure(pa: pd.DataFrame, out: Path, nf: int):
    """Who pays: member vs non-member welfare change, mean over the four learned models."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "savefig.dpi": 300, "pdf.fonttype": 42})
    learned = ["mf", "twotower", "lightgcn", "sasrec"]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4))
    for ax, ds, title in zip(axes, ["syn_niche", "kuairec"], ["Synthetic", "KuaiRec"]):
        s = pa[(pa.dataset == ds) & (pa.n_fake == nf) & pa.model.isin(learned) & (pa.alpha < 1)]
        g = s.groupby("alpha")[["c", "n"]].mean()
        x = g.index * 100
        ax.axhline(0, color="#9a9993", lw=0.6)
        ax.plot(x, g.c, color="#c4501f", lw=1.6, marker="o", ms=2.5)
        ax.plot(x, g.n, color="#1c5cab", lw=1.6, marker="o", ms=2.5)
        ax.text(x[-1] * 1.08, g.c.iloc[-1], "members", color="#c4501f", va="center", fontsize=7.5)
        ax.text(x[-1] * 1.08, g.n.iloc[-1], "non-members", color="#1c5cab", va="center", fontsize=7.5)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50])
        ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
        ax.minorticks_off()
        ax.set_xlim(0.85, 200)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_xlabel("Collective size (% of majority users)")
    axes[0].set_ylabel("Welfare change vs. no collective")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out / "fig_who_pays.png", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out / "fig_who_pays.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid", default="results/ms2/tables/grid_runs_flat.csv")
    p.add_argument("--overlap-log", default="results/ms2_kuairec_overlap/run.log")
    p.add_argument("--out", default="results/final_participation_game")
    p.add_argument("--n-fake", type=int, default=10, help="n_fake shown in summary.md (CSVs hold all)")
    a = p.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "run.log", encoding="utf-8"), logging.StreamHandler()])
    t0 = time.time()
    logging.info("=== participation game start grid=%s", a.grid)
    ksz = kuairec_sizes(ROOT / a.overlap_log)
    logging.info("KuaiRec sizes (seed -> m, T): %s; synthetic m=%d T=%d", ksz, SYN_M, SYN_T)
    grid = pd.read_csv(ROOT / a.grid, low_memory=False)
    r = per_run(grid, ksz)
    logging.info("runs used (random composition): %d", len(r))
    pa = per_alpha(r)
    eq = equilibria(pa)
    pa.to_csv(out / "per_alpha.csv", index=False)
    eq.to_csv(out / "equilibria.csv", index=False)
    (out / "summary.md").write_text(summary_md(pa, eq, a.n_fake), encoding="utf-8")
    figure(pa, out, a.n_fake)
    (out / "meta.json").write_text(json.dumps(dict(grid=a.grid, lams=LAMS, syn_m=SYN_M, syn_T=SYN_T,
                                                   kuairec_sizes=ksz, time=time.strftime("%F %T")), indent=2))
    logging.info("=== done in %.1fs -> %s", time.time() - t0, out)


if __name__ == "__main__":
    main()
