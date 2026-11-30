"""MS4 analysis: collective best responses and the platform's Stackelberg choice on the tested grid.

Reads <run>/runs/*.json written by experiments/ms4_run.py (partial runs are fine: only
(model, level, seed) blocks with all three strategies are used). No training.

Payoffs (defaults; change with flags):
  collective member  u_C(s; d, lam) = lam * dParticipant + (1 - lam) * dTarget
                     dParticipant = participants' mean nDCG@10 change, dTarget = target group's,
                     both vs the honest model under the SAME defense level d; honest -> 0.
  platform           u_P(d; w) = W(d, s*) - w * max(0, A_ref - A(d, s*))
                     W = mean true-preference nDCG@10 over all eval users (fixed honest mask),
                     A = held-out nDCG@20 on unrevealed small-matrix positives (platform-observable),
                     A_ref = A of the honest model at the tuned (default) level.
The platform anticipates s*(d) = argmax_s mean-over-seeds u_C (Stackelberg leader); results are
best responses within the tested finite grid, not equilibria over all strategies.

Usage:
  python experiments/ms4_analyze.py --run results/ms4/ms4_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
MODEL_ORDER = ["mf", "twotower", "lightgcn", "sasrec"]


def load_runs(run: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((run / "runs").glob("*.json")):
        d = json.loads(f.read_text())
        t, p, h = d["task"], d["primary"], d["heldout"]
        rows.append(dict(model=t["model"], level=t["level"], reg=t["reg"], seed=t["train_seed"], alpha=t["alpha"],
                         strategy="honest" if t["strategy"] == "honest" else f"a{t['alpha']:g}",
                         W=p["norm_all"], target=p["norm_picky"], exposure=p["tgt_top10_picky"],
                         participant=p.get("norm_collective", np.nan), h_participant=p.get("h_norm_collective", np.nan),
                         nonpart=p.get("norm_majority_noncollective", np.nan),
                         h_nonpart=p.get("h_norm_majority_noncollective", np.nan),
                         n_worse=p.get("n_worse", np.nan), n_better=p.get("n_better", np.nan),
                         A=h[next(k for k in h if k.startswith("ndcg@"))], recall=h[next(k for k in h if k.startswith("recall@"))]))
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, level, seed, strategy) with gains vs the honest fit of the same block."""
    out = []
    for (m, lv, s), g in df.groupby(["model", "level", "seed"]):
        if "honest" not in set(g.strategy) or len(g) < g.strategy.nunique() or g.strategy.nunique() < 3:
            continue  # incomplete block
        h = g[g.strategy == "honest"].iloc[0]
        for _, r in g.iterrows():
            act = r.strategy != "honest"
            out.append(dict(model=m, level=lv, reg=r.reg, seed=s, strategy=r.strategy, alpha=r.alpha,
                            W=r.W, A=r.A, recall=r.recall,
                            d_target=r.target - h.target if act else 0.0,
                            d_exposure=r.exposure - h.exposure if act else 0.0,
                            d_participant=r.participant - r.h_participant if act else 0.0,
                            d_nonparticipant=r.nonpart - r.h_nonpart if act else 0.0,
                            d_W=r.W - h.W if act else 0.0, d_A=r.A - h.A if act else 0.0,
                            pareto=bool(act and r.n_worse == 0 and r.n_better > 0)))
    return pd.DataFrame(out)


def ci(x) -> tuple[float, float]:
    v = np.asarray(x, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan
    hw = student_t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return float(v.mean()), float(hw)


def gains_table(pr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, lv, st), g in pr[pr.strategy != "honest"].groupby(["model", "level", "strategy"]):
        r = dict(model=m, level=lv, reg=g.reg.iloc[0], strategy=st, n_seeds=len(g), pareto=int(g.pareto.sum()))
        for col in ["d_target", "d_exposure", "d_participant", "d_nonparticipant", "d_W", "d_A"]:
            r[col], r[col + "_ci"] = ci(g[col])
        rows.append(r)
    return pd.DataFrame(rows)


def best_responses(pr: pd.DataFrame, lams) -> pd.DataFrame:
    rows = []
    for (m, lv), g in pr.groupby(["model", "level"]):
        for lam in lams:
            u = g.assign(u=lam * g.d_participant + (1 - lam) * g.d_target).groupby("strategy").u.mean()
            best = u.idxmax()
            rows.append(dict(model=m, level=lv, lam=lam, best=best, payoff=float(u[best]),
                             **{f"u_{k}": float(v) for k, v in u.items()}))
    return pd.DataFrame(rows)


def stackelberg(pr: pd.DataFrame, br: pd.DataFrame, lams, ws, default_level: dict) -> pd.DataFrame:
    rows = []
    mean = pr.groupby(["model", "level", "strategy"])[["W", "A", "d_target", "d_participant"]].mean()
    for m in sorted(pr.model.unique(), key=MODEL_ORDER.index):
        levels = sorted(pr[pr.model == m].level.unique())
        dflt = default_level[m]
        if (m, dflt, "honest") not in mean.index:
            continue
        a_ref = mean.loc[(m, dflt, "honest"), "A"]
        for lam in lams:
            resp = {lv: br[(br.model == m) & (br.level == lv) & (br.lam == lam)].best.iloc[0] for lv in levels}
            for w in ws:
                pay = {lv: mean.loc[(m, lv, resp[lv]), "W"] - w * max(0.0, a_ref - mean.loc[(m, lv, resp[lv]), "A"])
                       for lv in levels}
                d_star = max(pay, key=pay.get)
                s_star = resp[d_star]
                s_dflt = resp.get(dflt)
                rows.append(dict(model=m, lam=lam, w=w, d_star=d_star, collective_at_d_star=s_star,
                                 platform_payoff=pay[d_star],
                                 target_gain_at_d_star=float(mean.loc[(m, d_star, s_star), "d_target"]),
                                 collective_at_default=s_dflt,
                                 target_gain_at_default=float(mean.loc[(m, dflt, s_dflt), "d_target"]) if s_dflt else np.nan))
    return pd.DataFrame(rows)


def plot_gains(gt: pd.DataFrame, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    colors = {"a0.01": "#257de0", "a0.05": "#f47230"}
    labels = {"a0.01": "α = 1%", "a0.05": "α = 5%"}
    models = [m for m in MODEL_ORDER if m in set(gt.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.1 * len(models), 3.4), dpi=200, sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        g = gt[gt.model == m]
        for (st, c), off in zip(colors.items(), (-0.07, 0.07)):  # dodge so the two CIs don't overlap
            r = g[g.strategy == st].sort_values("level")
            if r.empty:
                continue
            ax.errorbar(r.level + off, r.d_target, yerr=r.d_target_ci.fillna(0), color=c, marker="o", markersize=4,
                        linewidth=2, capsize=3, label=labels[st])
        regs = g.drop_duplicates("level").sort_values("level")
        ax.set_xticks(regs.level, [f"{v:g}" for v in regs.reg], fontsize=7)
        ax.set_title(m, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("reg (defense)", fontsize=8, color=INK2)
    axes[0][0].set_ylabel("Target-group nDCG@10 gain\nvs honest at same reg", fontsize=8, color=INK2)
    leg = axes[0][0].legend(fontsize=8, frameon=False, loc="upper left")
    for txt in leg.get_texts():
        txt.set_color(INK2)
    fig.suptitle("Collective's gain for the target group under each platform defense (mean ± 95% CI)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def write_summary(out: Path, pr, gt, br, sk, lams, ws, n_runs):
    f = lambda m, hw: "—" if not np.isfinite(m) else f"{m:+.4f}" + (f" ± {hw:.4f}" if np.isfinite(hw) else "")
    L = ["# MS4 results: strategic platform (KuaiRec, target 0)", "",
         f"Auto-generated by `experiments/ms4_analyze.py` from {n_runs} fits; complete (model, level, seed) blocks: "
         f"{pr.groupby(['model', 'level', 'seed']).ngroups}. Gains are vs the honest model under the same defense level; "
         "mean ± 95% t-CI over training seeds.", "",
         "Payoffs: collective u_C = λ·ΔnDCG(participants) + (1−λ)·ΔnDCG(target group), honest = 0. "
         "Platform u_P = W − w·max(0, A_ref − A), W = mean true-preference nDCG@10, A = held-out nDCG@20, "
         "A_ref = honest model at the tuned level. Best responses are within the tested grid only.", "",
         "## Gains by defense level", "",
         "| model | reg | strategy | seeds | Δ target | Δ participants | Δ total W | Δ held-out A | Pareto |",
         "|---|---:|---|---:|---|---|---|---|---:|"]
    for _, r in gt.sort_values(["model", "level", "strategy"], key=lambda c: c.map(MODEL_ORDER.index) if c.name == "model" else c).iterrows():
        L.append(f"| {r.model} | {r.reg:g} | {r.strategy} | {r.n_seeds} | {f(r.d_target, r.d_target_ci)} | "
                 f"{f(r.d_participant, r.d_participant_ci)} | {f(r.d_W, r.d_W_ci)} | {f(r.d_A, r.d_A_ci)} | {r.pareto}/{r.n_seeds} |")
    L += ["", "## Platform's choice (Stackelberg on the grid)", "",
          "| model | λ | w | platform picks reg level | collective then plays | target gain there | target gain at tuned reg |",
          "|---|---:|---:|---:|---|---|---|"]
    for _, r in sk.iterrows():
        L.append(f"| {r.model} | {r.lam:g} | {r.w:g} | {int(r.d_star)} | {r.collective_at_d_star} | "
                 f"{r.target_gain_at_d_star:+.4f} | {r.target_gain_at_default:+.4f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/ms4/ms4_v1")
    ap.add_argument("--config", default="configs/ms4_defense.yaml")
    ap.add_argument("--lams", default="0,0.25,0.5,0.75,1")
    ap.add_argument("--ws", default="0,1,10")
    a = ap.parse_args()
    run = Path(a.run)
    cfg = yaml.safe_load(Path(a.config).read_text())
    lams = [float(x) for x in a.lams.split(",")]
    ws = [float(x) for x in a.ws.split(",")]
    df = load_runs(run)
    if df.empty:
        raise SystemExit(f"no finished fits in {run}/runs")
    pr = paired(df)
    if pr.empty:
        raise SystemExit("no complete (model, level, seed) block yet")
    out = run / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    gt, br = gains_table(pr), best_responses(pr, lams)
    sk = stackelberg(pr, br, lams, ws, cfg["default_level"])
    for name, tab in [("paired", pr), ("gains", gt), ("best_response", br), ("stackelberg", sk)]:
        tab.to_csv(out / f"{name}.csv", index=False)
    plot_gains(gt, out / "fig_target_gain_by_defense.png")
    write_summary(out, pr, gt, br, sk, lams, ws, len(df))
    print(json.dumps(dict(fits=len(df), blocks=pr.groupby(["model", "level", "seed"]).ngroups, out=str(out))))


if __name__ == "__main__":
    main()
