"""Final: platform defense -> individual participation -> outcome, on the final defense grid (CPU only).

Joins the two halves of the strategic story. The platform picks a defense (MS4/final grid); then each
majority user decides alone whether to join the collective (participation game, as in
experiments/final_participation_game.py); we report who pays, the altruism needed for the team vs for
one individual, and the grid Nash equilibria under every defense.

Two welfare protocols for members (non-members and the target group are identical in both):
  shown   the platform may recommend a video the user already interacted with (fixed honest seen mask;
          MS3/MS4 primary). Members, who interacted with the target, can be shown it.
  hidden  the platform hides what the user interacted with in this run, so members never get the target;
          their top 10 is the stored top-20 list without the target, scored against ideal DCG over videos
          they have not seen (target excluded).
Group changes vs the honest run under the same defense, mean over 3 targets x 5 seeds:
  c = member, n = non-member majority, b = target-group mean; G = T * b; m = majority size.
Members are MS3 'heavy' users (most active first), so alpha orders who joins; the marginal joiner's
change is approximated by the member / non-member means.

Outputs results/final_defense/final_defense_v1/game/: per_alpha.csv, equilibria.csv, summary.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_participation_game import LAMS, equilibria  # noqa: E402
from ms3_suite import world_and_params  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/final_defense/final_defense_v1"
K = 10


def hidden_utility(top20, R, seen_rows, users, target):
    """Members' utility when the platform hides the target they interacted with."""
    disc = 1.0 / np.log2(np.arange(2, K + 2))
    out = np.empty(len(users))
    for j, u in enumerate(users):
        lst = [i for i in top20[u] if i != target][:K]
        dcg = float((R[u, lst] * disc[:len(lst)]).sum())
        r = R[u].copy()
        r[seen_rows[u]] = -np.inf
        r[target] = -np.inf
        ideal = np.sort(r)[::-1][:K]
        idcg = float((np.maximum(ideal, 0) * disc).sum())
        out[j] = dcg / idcg if idcg > 0 else 0.0
    return out


def _at(s, a, col, honest_col=None):
    """Value of col at collective size a (a = 0 -> honest value)."""
    if a == 0:
        return float(s[honest_col].mean()) if honest_col else 0.0
    return float(s.loc[np.isclose(s.alpha, a), col].iloc[0])


def stackelberg(pa, eq):
    rows = []
    for proto in pa.dataset.unique():
        for model in sorted({m.split("/")[0] for m in pa.model}):
            P = pa[(pa.dataset == proto) & pa.model.str.startswith(model + "/")]
            naive = P.groupby("model").acc_h.mean().idxmax()
            for lam in [0.1, 1.0, 10.0]:
                E = eq[(eq.dataset == proto) & eq.model.str.startswith(model + "/") & np.isclose(eq.lam, lam)]
                for resp in ["team", "nash", "nash_min"]:
                    def size(md):
                        e = E[E.model == md].iloc[0]
                        if resp == "team":
                            return e.team_alpha
                        vals = [float(v) for v in str(e.nash_alphas).split()] if e.nash_alphas != "none" else []
                        return (max(vals) if resp == "nash" else min(vals)) if vals else 0.0
                    for obj in ["accuracy", "welfare"]:
                        best, val = None, -np.inf
                        for md, s in P.groupby("model"):
                            a = size(md)
                            v = _at(s, a, "acc_a", "acc_h") if obj == "accuracy" else _at(s, a, "all_a", "all_h")
                            if v > val + 1e-12:
                                best, val = md, v
                        sb, sn = P[P.model == best], P[P.model == naive]
                        ab, an = size(best), size(naive)
                        rows.append(dict(protocol=proto, model=model, lam=lam, response=resp, objective=obj,
                                         defense=best.split("/")[1], alpha=ab, reach=_at(sb, ab, "expo"),
                                         naive_defense=naive.split("/")[1], naive_alpha=an, naive_reach=_at(sn, an, "expo")))
    return pd.DataFrame(rows)


def price_of_anarchy(pa, eq):
    rows = []
    for (proto, md), s in pa.groupby(["dataset", "model"]):
        m, d = md.split("/")
        if d != {"mf": "reg1", "twotower": "reg1", "lightgcn": "reg1", "sasrec": "reg0"}[m]:
            continue
        s = s.sort_values("alpha")
        for lam in [0.1, 1.0, 10.0]:
            e = eq[(eq.dataset == proto) & (eq.model == md) & np.isclose(eq.lam, lam)].iloc[0]
            pay = lambda a: 0.0 if a == 0 else float((s.alpha * s.c + (1 - s.alpha) * s.n + lam * s.G)[np.isclose(s.alpha, a)].iloc[0])
            vals = [float(v) for v in str(e.nash_alphas).split()] if e.nash_alphas != "none" else [0.0]
            worst = min(vals, key=pay)
            rows.append(dict(protocol=proto, model=md, lam=lam, team_alpha=e.team_alpha, team_payoff=pay(e.team_alpha),
                             nash_alpha=worst, nash_payoff=pay(worst), gap=pay(e.team_alpha) - pay(worst),
                             team_reach=_at(s, e.team_alpha, "expo"), nash_reach=_at(s, worst, "expo")))
    return pd.DataFrame(rows)


def figure(pa, out):
    """(a) member vs non-member change at alpha = 10%, default defense; circles = seen videos may be re-shown,
    squares = hidden. (b) altruism needed for the team vs for one individual (shown protocol, median over the
    alpha grid, log scale). Marker meaning goes in the caption, not in the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    models = [("mf/reg1", "MF"), ("lightgcn/reg1", "LightGCN"), ("twotower/reg1", "Two-tower")]
    x = pa[np.isclose(pa.alpha, 0.1)].set_index(["dataset", "model"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.3))
    for k, (md, name) in enumerate(models):
        for j, (proto, mk) in enumerate([("shown", "o"), ("hidden", "s")]):
            r = x.loc[(proto, md)]
            xx = k + (j - 0.5) * 0.3
            a1.plot([xx, xx], [r.n, r.c], color="#bbb", lw=1, zorder=1)
            a1.scatter([xx], [r.c], color="#c8553d", marker=mk, s=22, zorder=2)
            a1.scatter([xx], [r.n], color="#2f6db5", marker=mk, s=22, zorder=2)
    a1.axhline(0, color="#999", lw=0.5)
    a1.set_xticks(range(len(models)), [n for _, n in models])
    a1.set_ylabel("change in own recommendations\n(collective of 10%)")
    a1.text(2.25, x.loc[("shown", "twotower/reg1")].c, "members", color="#c8553d", fontsize=6.5, va="center")
    a1.text(2.25, x.loc[("shown", "twotower/reg1")].n, "non-members", color="#2f6db5", fontsize=6.5, va="center")
    # median over the alpha grid of the finite thresholds (two-tower's b' < 0 at 10%, so lam_ind is undefined there)
    s = pa[pa.dataset == "shown"].replace([np.inf, -np.inf], np.nan).groupby("model")[["lam_team", "lam_ind"]].median()
    for k, (md, name) in enumerate(models):
        a2.scatter([k], [s.loc[md].lam_team], color="#1f1f1e", s=22)
        a2.scatter([k], [s.loc[md].lam_ind], color="#c8553d", s=22)
        a2.plot([k, k], [s.loc[md].lam_team, s.loc[md].lam_ind], color="#bbb", lw=1, zorder=0)
    a2.set_yscale("log")
    a2.set_xticks(range(len(models)), [n for _, n in models])
    a2.set_ylabel("altruism λ needed")
    a2.text(2.15, s.loc["twotower/reg1"].lam_team, "majority as a team", fontsize=6.5, va="center")
    a2.text(2.15, s.loc["twotower/reg1"].lam_ind, "one user alone", color="#c8553d", fontsize=6.5, va="center")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"fig_game.{ext}", dpi=200, bbox_inches="tight")


def main():
    out = RUN / "game"
    out.mkdir(parents=True, exist_ok=True)
    if "--figure-only" in sys.argv:
        return figure(pd.read_csv(out / "per_alpha.csv"), out)
    worlds = {}
    for tg in [0, 1, 2]:
        w, _ = world_and_params(dict(dataset="kuairec", model="mf", target_seed=tg))
        pu = {u: j for j, u in enumerate(w.eval_users)}
        pi = {i: j for j, i in enumerate(w.eval_items)}
        sel = np.isin(w.log.users, w.eval_users) & np.isin(w.log.items, w.eval_items)
        seen = [[] for _ in w.eval_users]
        for u, i in zip(w.log.users[sel], w.log.items[sel]):
            seen[pu[u]].append(pi[i])
        worlds[tg] = dict(R=w.data.R, seen=[np.unique(s) for s in seen], picky=np.asarray(w.data.picky_users),
                          target=int(w.data.target_item), n=len(w.eval_users))
    rows = []
    for f in sorted((RUN / "runs").glob("*_act.json")):
        J = json.loads(f.read_text())
        t = J["task"]
        W = worlds[t["target_seed"]]
        hid = f"kuairec_{t['model']}_t{t['target_seed']}_s{t['train_seed']}_{t['defense']}_a0_honest"
        H = json.loads((RUN / "runs" / (hid + ".json")).read_text())
        with np.load(f.with_suffix(".npz")) as z, np.load(RUN / "runs" / (hid + ".npz")) as h:
            ua, uh, top, mem = z["utility"], h["utility"], z["top"], z["members"]
        maj = np.setdiff1d(np.arange(W["n"]), W["picky"])
        non = np.setdiff1d(maj, mem)
        d = ua - uh
        c_hidden = hidden_utility(top, W["R"], W["seen"], mem, W["target"]) - uh[mem]
        for proto, c in [("shown", d[mem].mean()), ("hidden", c_hidden.mean())]:
            rows.append(dict(dataset=proto, model=f"{t['model']}/{t['defense']}", n_fake=6, target=t["target_seed"],
                             seed=t["train_seed"], alpha=t["alpha"], c=c, n=d[non].mean(), b=d[W["picky"]].mean(),
                             T=len(W["picky"]), m=len(maj), all_h=H["primary"]["norm_all"],
                             all_a=J["primary"]["norm_all"], acc_h=H["heldout"]["ndcg@20"],
                             acc_a=J["heldout"]["ndcg@20"], expo=J["primary"]["tgt_top10_picky"]))
    r = pd.DataFrame(rows)
    cols = ["c", "n", "b", "T", "m", "all_h", "all_a", "acc_h", "acc_a", "expo"]
    pa = r.groupby(["dataset", "model", "n_fake", "alpha"])[cols].mean().reset_index()
    pa["n0"] = pa.n
    pa["G"] = pa["T"] * pa.b
    parts = []
    for _, s in pa.groupby(["dataset", "model"]):
        s = s.sort_values("alpha").copy()
        a, b = np.r_[0.0, s.alpha], np.r_[0.0, s.b]
        s["b_slope"] = np.diff(b) / np.diff(a)
        maj = s.alpha * s.c + (1 - s.alpha) * s.n
        s["lam_team"] = np.where(maj >= 0, 0.0, np.where(s.G > 0, -maj / s.G, np.nan))
        need = s.n - s.c
        s["lam_ind"] = np.where(need <= 0, 0.0, np.where(s.b_slope > 0, s.m * need / (s["T"] * s.b_slope), np.nan))
        parts.append(s)
    pa = pd.concat(parts)
    eq = equilibria(pa)
    pa.to_csv(out / "per_alpha.csv", index=False)
    eq.to_csv(out / "equilibria.csv", index=False)
    L = ["# Defense x participation game (final defense grid)", "",
         "Auto-generated by `experiments/final_defense_game.py`. c / n / b = member / non-member / target-group "
         "mean change vs honest under the same defense (mean of 3 targets x 5 seeds). 'shown': platform may "
         "recommend already-seen videos (MS3/MS4 primary); 'hidden': it hides them, so members never get the target.",
         "", "## Who pays (alpha = 10%)", "", "| protocol | model/defense | member c | non-member n | target b | "
         "lam_team | lam_ind |", "|---|---|---|---|---|---|---|"]
    for _, x in pa[pa.alpha == 0.1].sort_values(["model", "dataset"]).iterrows():
        L.append(f"| {x.dataset} | {x.model} | {x.c:+.4f} | {x.n:+.4f} | {x.b:+.4f} | {x.lam_team:.3g} | {x.lam_ind:.3g} |")
    L += ["", "## Largest grid Nash equilibrium (collective size) by lambda", "",
          "| protocol | model/defense | " + " | ".join(f"λ={l:g}" for l in LAMS) + " |",
          "|---|---|" + "---|" * len(LAMS)]
    for (proto, md), s in eq.groupby(["dataset", "model"]):
        L.append(f"| {proto} | {md} | " + " | ".join("–" if not np.isfinite(v) else f"{v:g}" for v in s.nash_max) + " |")
    L += ["", "## Team optimum by lambda", "", "| protocol | model/defense | " +
          " | ".join(f"λ={l:g}" for l in LAMS) + " |", "|---|---|" + "---|" * len(LAMS)]
    for (proto, md), s in eq.groupby(["dataset", "model"]):
        L.append(f"| {proto} | {md} | " + " | ".join(f"{v:g}" for v in s.team_alpha) + " |")
    st = stackelberg(pa, eq)
    st.to_csv(out / "stackelberg.csv", index=False)
    L += ["", "## Stackelberg: platform commits to a defense, majority users respond", "",
          "Follower response: 'team' = coordinated optimum, 'nash' = largest grid Nash equilibrium, 'nash_min' = smallest "
          "(both from individual decisions). Platform objective 'accuracy' = held-out NDCG@20 with the collective present, "
          "'welfare' = all-user normalized DCG@10. 'naive' = defense with the best honest accuracy (platform ignores "
          "collectives). Target reach = share of the target group with the target video in its top 10.", "",
          "| protocol | model | λ | response | objective | Stackelberg defense | collective size | target reach | "
          "naive defense | size under naive | reach under naive |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in st.iterrows():
        L.append(f"| {x.protocol} | {x.model} | {x.lam:g} | {x.response} | {x.objective} | {x.defense} | {x.alpha:g} | "
                 f"{x.reach:.2f} | {x.naive_defense} | {x.naive_alpha:g} | {x.naive_reach:.2f} |")
    poa = price_of_anarchy(pa, eq)
    poa.to_csv(out / "price_of_anarchy.csv", index=False)
    L += ["", "## Price of anarchy for the majority (default defense)", "",
          "Majority payoff per user = alpha*c + (1-alpha)*n + lambda*G. Gap = team-optimum payoff minus the worst grid "
          "Nash equilibrium payoff; reach = target-group reach in each.", "",
          "| protocol | model/defense | λ | team size | team payoff | worst Nash size | Nash payoff | gap | reach team | "
          "reach Nash |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in poa.iterrows():
        L.append(f"| {x.protocol} | {x.model} | {x.lam:g} | {x.team_alpha:g} | {x.team_payoff:+.4f} | {x.nash_alpha:g} | "
                 f"{x.nash_payoff:+.4f} | {x.gap:+.4f} | {x.team_reach:.2f} | {x.nash_reach:.2f} |")
    (out / "summary.md").write_text("\n".join(L))
    figure(pa, out)
    print("\n".join(L))


if __name__ == "__main__":
    main()
