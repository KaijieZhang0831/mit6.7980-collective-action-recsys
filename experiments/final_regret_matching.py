"""Regret-matching dynamics in the measured participation game (CPU only, a few seconds).

Players: the m majority users of KuaiRec. Each round every player joins or stays out. With k other
players joining, alpha_k = k / m and
    u(join | k) = c(alpha_{k+1}) - e + r_i + lam * G(alpha_{k+1})
    u(stay | k) = n(alpha_k)               + lam * G(alpha_k)
c, n, G are the measured member / non-member / target-group changes from
results/final_defense/final_defense_v1/game/per_alpha.csv (MF, default defense reg1, 'hidden' protocol,
the setting behind the participation thresholds), linearly interpolated over the alpha grid with value 0
at alpha = 0 and held constant beyond the largest measured alpha.

Dynamics: unconditional regret matching. Each player keeps the cumulative regret of each action against
what it played, R_i(a) += u_i(a, k_-i) - u_i(a_t, k_-i), and plays a with probability proportional to
max(R_i(a), 0) (uniform if no regret is positive). Rounds start from uniform play.

Scenarios (an organizer designates the 10% most active majority users, as in the experiments):
  none        no organizer; every player starts at 50/50
  recommend   the organizer recommends 'join' to the designated 10% (a correlated signal, payoffs unchanged)
  pay         the organizer pays each designated player r when it joins, with r just above the smallest
              transfer that makes joining dominant for them (mechanism design)
Only the designated players receive the recommendation or the transfer; the others behave as in 'none'.

Outputs results/final_regret_matching/: trajectories.csv, summary.md, fig_regret_matching.png/pdf.
usage: python experiments/final_regret_matching.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results/final_defense/final_defense_v1/game/per_alpha.csv"
OUT = ROOT / "results/final_regret_matching"
E, LAM = 0.03, 1.0       # cost of joining (NDCG@10 units) and altruism: inside the free-riding gap
ROUNDS, SEEDS, SHARE = 400, 5, 0.10


def payoff_curves():
    pa = pd.read_csv(SRC)
    r = pa[(pa.dataset == "hidden") & (pa.model == "mf/reg1")].sort_values("alpha")
    a = np.r_[0.0, r.alpha.to_numpy()]
    m = int(round(r.m.iloc[0]))
    f = {k: np.r_[0.0, r[k].to_numpy()] for k in ("c", "n", "G")}
    al = np.arange(m + 1) / m
    return m, {k: np.interp(al, a, v) for k, v in f.items()}, r


def utilities(cur, k_minus):
    """u(join), u(stay) for each player, given the number of OTHER players who join."""
    uj = cur["c"][k_minus + 1] - E + LAM * cur["G"][k_minus + 1]
    us = cur["n"][k_minus] + LAM * cur["G"][k_minus]
    return uj, us


def run(m, cur, designated, transfer, rng):
    R = np.zeros((m, 2))                               # cumulative regret of (join, stay)
    rows = []
    for t in range(ROUNDS):
        pos = np.maximum(R, 0)
        tot = pos.sum(1)
        pj = np.where(tot > 0, pos[:, 0] / np.where(tot > 0, tot, 1), 0.5)
        act = rng.random(m) < pj                       # True = join
        k_minus = act.sum() - act
        uj, us = utilities(cur, k_minus)
        uj = uj + transfer * designated
        played = np.where(act, uj, us)
        R[:, 0] += uj - played
        R[:, 1] += us - played
        rows.append(dict(round=t + 1, join_all=act.mean(),
                         join_designated=act[designated].mean() if designated.any() else np.nan,
                         join_others=act[~designated].mean()))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m, cur, src = payoff_curves()
    k = np.arange(m)
    uj, us = utilities(cur, k)
    gap = uj - us                                      # gain from joining, by number of others joining
    r_min = float(max(0.0, -gap.min()))
    designated = np.zeros(m, bool)
    designated[: int(round(SHARE * m))] = True         # players are ordered most active first
    scen = {"none": (np.zeros(m, bool), 0.0), "recommend": (designated, 0.0), "pay": (designated, r_min * 1.05)}
    tr = []
    for name, (des, r) in scen.items():
        for s in range(SEEDS):
            d = run(m, cur, des, r, np.random.default_rng(s))
            d["scenario"], d["seed"] = name, s
            tr.append(d)
    tr = pd.concat(tr, ignore_index=True)
    tr.to_csv(OUT / "trajectories.csv", index=False)
    last = tr[tr["round"] > ROUNDS - 50].groupby("scenario")[["join_all", "join_designated", "join_others"]].mean()
    first_zero = (tr[tr.scenario == "none"].groupby("seed")
                  .apply(lambda d: int(d.loc[d.join_all == 0, "round"].min()) if (d.join_all == 0).any() else -1,
                         include_groups=False))
    meta = dict(m=m, e=E, lam=LAM, rounds=ROUNDS, seeds=SEEDS, designated=int(designated.sum()),
                max_gain_from_joining=float(gap.max()), r_min=r_min, r_paid=r_min * 1.05,
                lam_team_at_10pct=float(src.loc[np.isclose(src.alpha, 0.1), "lam_team"].iloc[0]))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    lines = ["# Regret matching in the measured participation game", "",
             "Auto-generated by `experiments/final_regret_matching.py`. MF, default defense, 'hidden' protocol; "
             f"m = {m} players, e = {E}, lambda = {LAM}, {ROUNDS} rounds, {SEEDS} seeds.", "",
             f"Largest gain from joining over all k: {gap.max():+.5f} (< 0, so joining is strictly dominated). "
             f"Team threshold at 10%: lambda_team = {meta['lam_team_at_10pct']:.4f} < lambda, so the majority as a team "
             "would want a collective (free-riding gap).", "",
             f"Smallest transfer that makes joining dominant: r_min = {r_min:.5f}; paid r = {r_min * 1.05:.5f}.", "",
             "## Share joining, mean of the last 50 rounds", "", last.to_markdown(floatfmt=".3f"), "",
             f"'none': first round with nobody joining, by seed: {first_zero.to_dict()}", ""]
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    figure(tr)


def figure(tr):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    spec = [("none", "join_all", "no organizer (all players)", "#8a8984", "-", 22),
            ("recommend", "join_designated", "recommended 10%, no transfer", "#c8553d", "--", 9),
            ("pay", "join_designated", "recommended 10%, paid r", "#c8553d", "-", 90)]
    shown = tr[tr["round"] <= 40]
    for sc, col, lab, c, ls, y in spec:
        g = shown[shown.scenario == sc].groupby("round")[col].mean() * 100
        ax.plot(g.index, g.values, color=c, ls=ls, lw=1.5)
        ax.text(40, y, lab, color=c, fontsize=7, ha="right", va="center")
    ax.set_xlim(1, 40)
    ax.set_ylim(-3, 105)
    ax.set_xlabel("round of play")
    ax.set_ylabel("share joining (%)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_regret_matching.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
