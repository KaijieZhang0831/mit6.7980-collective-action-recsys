"""MS1 part 2: reproduce the v1 Goodreads genre-count SVD experiment.

Part A (faithful): the authors' notebook (github.com/mckitch24/recsys,
  goodreads_simulations.ipynb) — 1/2 or 1/3 of romance-favourite users (rows
  u % f == 1 after sorting) uprate a minority genre with 2/3 of their romance
  count; learner threshold tau = sigma2(R) + (sigma2(R~) - sigma2(R)) / 2;
  top-1 by plain argmax. Compared against the numbers printed in the paper.
Part B (seeds + sweep): random romance-user collectives, 5 seeds, collective
  fraction alpha in a grid, same uprating rule and tau rule.

Usage:
  python experiments/ms1_goodreads_genre.py --data data/goodreads --out results/ms1_goodreads
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from carec.data.goodreads import build_user_genre_counts, notebook_collective, sort_like_notebook  # noqa: E402
from carec.recommenders import TruncatedSVDRecommender, top1_popular_tiebreak  # noqa: E402

SHORT = ["Romance", "Young-Adult", "Fantasy", "Mystery", "History", "Children", "Comics", "Non-fiction", "Poetry"]
N_MAJ = 5  # majority genres = 5 most reviewed
TARGETS = [5, 6, 7]  # children, comics/graphic, non-fiction

# numbers printed in the paper / notebook (v1 Sec. 5, App. D)
PAPER = {
    "sigma1": 22453, "sigma2": 4948, "m": 18892,
    "total_pct": {(2, 5): 9.4, (2, 6): 7.9, (2, 7): 9.3, (3, 5): 9.5, (3, 6): 9.5, (3, 7): 9.8},
    "sigma2_tilde": {(2, 5): 5447, (2, 6): 5609, (2, 7): 5797, (3, 5): 4976, (3, 6): 5039, (3, 7): 5185},
    "users_per_group": {"romance": 7627, "young-adult": 5061, "fantasy, paranormal": 4427,
                        "mystery, thriller, crime": 1087, "history, historical fiction, biography": 668,
                        "children": 3, "comics, graphic": 12, "non-fiction": 7, "poetry": 0},
}


def uprate(R: np.ndarray, members: np.ndarray, target: int, factor: float = 2 / 3) -> np.ndarray:
    Rt = R.copy()
    Rt[members, target] = factor * R[members, 0]
    return Rt


def recommend(R_rep: np.ndarray, tau: float, tiebreak: str):
    rec = TruncatedSVDRecommender(tau=tau).fit(R_rep)
    S = rec.scores()
    recs = np.argmax(S, axis=1) if tiebreak == "argmax" else top1_popular_tiebreak(S)
    return recs, rec.k_


def evaluate(R: np.ndarray, members: np.ndarray, target: int, tiebreak: str = "argmax", factor: float = 2 / 3,
             tau: float | None = None):
    """tau=None -> notebook's learner, tau = sigma2(R) + (sigma2(R~) - sigma2(R)) / 2.
    That rule assumes sigma2(R~) > sigma2(R); for small collectives the uprating is
    absorbed into the romance direction, sigma2(R~) < sigma2(R), and the honest
    baseline itself jumps to k=2 — so sweeps use a fixed tau instead."""
    s = np.linalg.svd(R, compute_uv=False)
    Rt = uprate(R, members, target, factor)
    st = np.linalg.svd(Rt, compute_uv=False)
    if tau is None:
        tau = s[1] + (st[1] - s[1]) / 2
    rec0, k0 = recommend(R, tau, tiebreak)
    rec1, k1 = recommend(Rt, tau, tiebreak)
    best = np.argmax(R, axis=1)
    u = np.arange(R.shape[0])
    w0, w1 = R[u, rec0], R[u, rec1]
    groups = {}
    for g in range(R.shape[1] - 1):  # notebook: len(genres) - 1 groups (poetry has none)
        idx = best == g
        tot = w0[idx].sum()
        groups[SHORT[g]] = 100 * (w1[idx].sum() - tot) / tot if tot else 0.0
    minority = best >= N_MAJ

    def pct(mask):
        base = w0[mask].sum()
        return 100 * (w1[mask].sum() - base) / base if base else float("nan")

    return {
        "tau": tau, "sigma2": s[1], "sigma2_tilde": st[1], "k_honest": k0, "k_collective": k1,
        "total_pct": pct(np.ones_like(minority)),
        "minority_pct": pct(minority),
        "majority_pct": pct(~minority),
        "n_worse": int((w1 < w0).sum()), "n_better": int((w1 > w0).sum()),
        "n_worse_majority": int((w1 < w0)[~minority].sum()),
        "collective_size": int(len(members)), **{f"grp_{k}": v for k, v in groups.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/goodreads")
    ap.add_argument("--out", default="results/ms1_goodreads")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    counts = build_user_genre_counts(args.data)
    info = {"genres": list(counts.columns), "m": int(counts.shape[0]), "n": int(counts.shape[1])}
    fav = counts.idxmax(axis=1).value_counts()
    info["users_per_group"] = {g: int(fav.get(g, 0)) for g in counts.columns}
    info["total_reviews_k"] = {g: round(float(counts[g].sum()) / 1000) for g in counts.columns}
    s = np.linalg.svd(counts.values, compute_uv=False)
    info["singular_values"] = [float(x) for x in s]

    # ---- Part A: faithful replication (both row orders, both tie-breaks)
    rows = []
    for order in ("quicksort", "stable"):
        R = sort_like_notebook(counts, stable=(order == "stable")).values
        for tiebreak in ("argmax", "popular"):
            for f in (2, 3):
                members = notebook_collective(R, f)
                for t in TARGETS:
                    r = evaluate(R, members, t, tiebreak)
                    rows.append({"row_order": order, "tiebreak": tiebreak, "fraction": f"1/{f}",
                                 "target": SHORT[t], "paper_total_pct": PAPER["total_pct"][(f, t)],
                                 "paper_sigma2_tilde": PAPER["sigma2_tilde"][(f, t)], **r})
    rep = pd.DataFrame(rows)
    rep.to_csv(out / "replication.csv", index=False)

    # ---- Part B: random collectives, 5 seeds, alpha grid
    R = sort_like_notebook(counts).values
    romance = np.flatnonzero(np.argmax(R, axis=1) == 0)
    s2 = float(np.linalg.svd(R, compute_uv=False)[1])
    taus = {"tau_1.005": 1.005 * s2, "tau_1.10": 1.10 * s2}  # fixed learners (honest k* = 1 for both)
    rows = []
    for alpha in np.round(np.linspace(0.05, 1.0, 20), 2):
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            members = np.sort(rng.choice(romance, size=int(round(alpha * len(romance))), replace=False))
            for t in TARGETS:
                for tname, tau in taus.items():
                    r = evaluate(R, members, t, "argmax", tau=tau)
                    rows.append({"alpha": alpha, "seed": seed, "target": SHORT[t], "learner": tname, **r})
    sw = pd.DataFrame(rows)
    sw.to_csv(out / "sweep.csv", index=False)

    (out / "data_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    write_summary(info, rep, sw, out)
    print((out / "summary.md").read_text(encoding="utf-8"))


def write_summary(info, rep, sw, out):
    L = ["# Goodreads genre experiment (v1) — reproduction", ""]
    sv = info["singular_values"]
    L.append(f"Matrix: m = {info['m']} users x n = {info['n']} genres (paper: m = {PAPER['m']}). "
             f"sigma1 = {sv[0]:.0f}, sigma2 = {sv[1]:.0f} (paper: {PAPER['sigma1']}, {PAPER['sigma2']}).")
    L += ["", "| genre | users (favourite) | paper | total reviews (k) |", "|---|---|---|---|"]
    for g in info["genres"]:
        L.append(f"| {g} | {info['users_per_group'][g]} | {PAPER['users_per_group'].get(g, '-')} | "
                 f"{info['total_reviews_k'][g]} |")
    L += ["", "## Part A: notebook replication", ""]
    cols = ["row_order", "tiebreak", "fraction", "target", "collective_size", "total_pct", "paper_total_pct",
            "sigma2_tilde", "paper_sigma2_tilde", "k_honest", "k_collective", "minority_pct", "n_worse"]
    L.append(rep[cols].round(1).to_markdown(index=False))
    L += ["", "Per-group welfare change (%), quicksort row order, argmax tie-break:", ""]
    sub = rep[(rep.row_order == "quicksort") & (rep.tiebreak == "argmax")]
    gcols = [c for c in rep.columns if c.startswith("grp_")]
    L.append(sub[["fraction", "target"] + gcols].round(0).rename(columns=lambda c: c.replace("grp_", "")).to_markdown(index=False))
    L += ["", "## Part B: random romance-user collectives (5 seeds)", ""]
    agg = sw.groupby(["learner", "target", "alpha"]).agg(total=("total_pct", "mean"), total_sd=("total_pct", "std"),
                                              minority=("minority_pct", "mean"), k=("k_collective", "mean"),
                                              n_worse=("n_worse", "mean")).reset_index()
    agg = agg[agg.alpha.isin([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])]
    L.append(agg.round(1).to_markdown(index=False))
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
