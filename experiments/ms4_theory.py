"""MS4 theory: regularization vs. the collective size needed to succeed (truncated SVD).

The learner's regularization strength is the singular-value threshold tau. For each
tau (geometric position in the honest gap (sigma_1(R_min), sigma_kmaj)), collective
fraction alpha and seed we record
  * theory: some eta in (0, kappa) satisfies Cor. 3.1's sufficient conditions;
  * empirical: Pareto success for some eta on the grid kappa * (1..n)/n (eta <= kappa).

Proposition (checked numerically): Cor. 3.1 requires tau^2 < g(c, eta) with g
independent of tau, so the feasible (c, eta) set is nested-decreasing in tau. The
theory's minimum collective size is non-decreasing and its maximum non-increasing in
tau; the window closes at tau_bar^2 = sup g.

Usage:
  python experiments/ms4_theory.py --config configs/ms4_theory.yaml --out results/ms4_theory
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ms1_svd_reproduction import build_dataset, grid  # noqa: E402

from carec.data import block_spectrum  # noqa: E402
from carec.intervention import select_collective  # noqa: E402
from carec.pipeline import honest_utilities, run_trial, svd_factory  # noqa: E402
from carec.theory import sufficient_eta_intervals, theory_params  # noqa: E402


def sweep_task(args):
    specs, seed, position, cfg = args
    data, _ = build_dataset(cfg["dataset"], specs, seed)
    spec = block_spectrum(data)
    tau = float(spec["sigma1_min"] ** (1 - position) * spec["sigma_kmaj"] ** position)
    fac = svd_factory(tau)
    base = honest_utilities(data, fac)
    kappa = float(data.R[data.maj_users].max(axis=1).min())
    etas = kappa * np.arange(1, cfg["n_eta"] + 1) / cfg["n_eta"]
    rows = []
    for alpha in grid(cfg["alphas"]):
        coll = select_collective(data, alpha, cfg["composition"], seed)
        ok = [e for e in etas if run_trial(data, coll, e, fac, baseline_util=base)["pareto_success"]]
        rows.append(dict(seed=seed, tau_pos=round(float(position), 6), tau=tau, kappa=kappa,
                         alpha=round(float(alpha), 6), c=int(len(coll)),
                         theory=bool(sufficient_eta_intervals(theory_params(data, coll, tau))),
                         pareto=bool(ok), eta_lo=min(ok) if ok else np.nan, eta_hi=max(ok) if ok else np.nan))
    return rows


def per_seed(df: pd.DataFrame) -> pd.DataFrame:
    def ends(g, col):
        a = g.loc[g[col], "alpha"]
        return (a.min(), a.max()) if len(a) else (np.nan, np.nan)

    rows = []
    for (pos, seed), g in df.groupby(["tau_pos", "seed"]):
        (tlo, thi), (plo, _) = ends(g, "theory"), ends(g, "pareto")
        rows.append(dict(tau_pos=pos, seed=seed, tau=g["tau"].iloc[0], theory_lo=tlo, theory_hi=thi, pareto_min=plo))
    return pd.DataFrame(rows)


def aggregate(ps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pos, g in ps.groupby("tau_pos"):
        r = dict(tau_pos=pos, tau=g["tau"].mean(), n_seeds=len(g), theory_seeds=int(g["theory_lo"].notna().sum()))
        for col in ["theory_lo", "theory_hi", "pareto_min"]:
            v = g[col].dropna().to_numpy(float)
            r[col] = v.mean() if len(v) else np.nan
            r[col + "_ci"] = (student_t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def checks(df: pd.DataFrame, ps: pd.DataFrame) -> dict:
    nested = viol = 0
    for _, g in df.groupby("seed"):
        sets = [set(gg.loc[gg.theory, "alpha"]) for _, gg in g.groupby("tau_pos")]  # groupby sorts tau_pos
        for a, b in zip(sets, sets[1:]):
            nested += 1
            viol += not b <= a
    steps = drops = 0
    for _, s in ps.groupby("seed"):
        v = s.sort_values("tau_pos")["pareto_min"].dropna().to_numpy(float)
        steps += max(len(v) - 1, 0)
        drops += int((np.diff(v) < -1e-12).sum())
    return dict(theory_nesting=dict(pairs=nested, violations=viol),
                empirical_min_alpha=dict(steps=steps, decreases=drops))


def plot(agg: pd.DataFrame, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID, AXIS, BLUE, AQUA = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#00b894"
    x = agg["tau_pos"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    full = (agg["theory_seeds"] == agg["n_seeds"]).to_numpy()
    if full.any():
        lo, hi = 100 * agg["theory_lo"].to_numpy()[full], 100 * agg["theory_hi"].to_numpy()[full]
        ax.fill_between(x[full], lo, hi, color=AQUA, alpha=0.18, linewidth=0)
        ax.plot(x[full], lo, color=AQUA, linewidth=1.2)
        ax.plot(x[full], hi, color=AQUA, linewidth=1.2)
        ax.text(x[full][0] + 0.01, (lo[0] + hi[0]) / 2, "Theory: sufficient\nwindow (Cor. 3.1)",
                fontsize=8, color=INK, va="center")
    y, ci = 100 * agg["pareto_min"].to_numpy(), 100 * agg["pareto_min_ci"].fillna(0).to_numpy()
    ax.fill_between(x, y - ci, y + ci, color=BLUE, alpha=0.14, linewidth=0)
    ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=4)
    ax.text(x[-1] + 0.015, y[-1], "Simulated:\nmin α for\nPareto success", fontsize=8, color=INK, va="center")
    ax.set_xlim(0, 1.15)
    ax.set_ylim(0, None)
    ax.set_xlabel("Regularization: τ position in honest gap  (0 = σ₁(R_min), 1 = σ_kmaj)", fontsize=9, color=INK2)
    ax.set_ylabel("Collective size α (% of majority users)", fontsize=9, color=INK2)
    ax.set_title("Stronger regularization raises the collective size needed (truncated SVD)",
                 fontsize=10.5, color=INK, loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def write_summary(agg, chk, cfg, out: Path):
    pct = lambda m, hw=np.nan: "—" if not np.isfinite(m) else f"{100 * m:.0f}%" + (f" ± {100 * hw:.0f}" if np.isfinite(hw) and hw > 0 else "")
    L = ["# MS4 theory: regularization vs. needed collective size (truncated SVD)", "",
         "Auto-generated by `experiments/ms4_theory.py`.",
         f"Data `{cfg['dataset']}`, {cfg['composition']} collective, η ≤ κ, {len(cfg['seeds'])} seeds (mean ± 95% t-CI).",
         "α = collective share of majority users; τ position = geometric position in (σ₁(R_min), σ_kmaj).", "",
         "**Proposition.** Cor. 3.1 requires τ² < g(c, η) = min(σ², η²c + ‖R*_{i*}‖²) − η√n̄·AV(U_coll), with g",
         "independent of τ. So the feasible (c, η) set shrinks as τ grows: the minimum collective size the",
         "sufficient condition needs is non-decreasing in τ, its maximum non-increasing, and the window closes",
         "at τ̄² = sup g. Stronger regularization never lowers the size the sufficient condition requires.", "",
         f"Check: theory window nested across adjacent τ in {chk['theory_nesting']['pairs'] - chk['theory_nesting']['violations']}"
         f"/{chk['theory_nesting']['pairs']} pairs. Simulated min α decreased in {chk['empirical_min_alpha']['decreases']}"
         f"/{chk['empirical_min_alpha']['steps']} τ steps (monotonicity is not implied by the proposition).", "",
         "| τ pos | τ | theory window | simulated min α (Pareto) |", "|---:|---:|---|---|"]
    for _, r in agg.iterrows():
        win = f"[{pct(r.theory_lo)}, {pct(r.theory_hi)}] ({int(r.theory_seeds)}/{int(r.n_seeds)} seeds)" if r.theory_seeds else "empty"
        L.append(f"| {r.tau_pos:.2f} | {r.tau:.2f} | {win} | {pct(r.pareto_min, r.pareto_min_ci)} |")
    L += ["", "Cor. 3.1 is only sufficient, so its window is conservative: simulated success persists above its",
          "upper end and below its lower end."]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ms4_theory.yaml")
    ap.add_argument("--out", default="results/ms4_theory")
    ap.add_argument("--replot", action="store_true", help="reuse grid.csv")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    specs = yaml.safe_load(Path(cfg["datasets_from"]).read_text(encoding="utf-8"))["datasets"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.replot:
        df = pd.read_csv(out / "grid.csv")
    else:
        workers = max(1, int((os.cpu_count() or 2) * cfg.get("resource_fraction", 0.5)))
        tasks = [(specs, s, float(p), cfg) for s in cfg["seeds"] for p in grid(cfg["tau_positions"])]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            df = pd.DataFrame([r for chunk in ex.map(sweep_task, tasks) for r in chunk])
        df.to_csv(out / "grid.csv", index=False)
    ps = per_seed(df)
    agg = aggregate(ps)
    ps.to_csv(out / "per_seed.csv", index=False)
    agg.to_csv(out / "thresholds.csv", index=False)
    chk = checks(df, ps)
    plot(agg, out / "figures" / "fig_tau_alpha.png")
    write_summary(agg, chk, cfg, out)
    (out / "run_info.json").write_text(json.dumps(dict(config=cfg, checks=chk, seconds=time.time() - t0), indent=2),
                                       encoding="utf-8")
    print(json.dumps(dict(cells=len(df), seconds=round(time.time() - t0, 1), **chk)), flush=True)


if __name__ == "__main__":
    sys.exit(main())
