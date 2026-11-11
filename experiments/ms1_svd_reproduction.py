"""Milestone 1: reproduce the truncated-SVD results of Fedorova, Kitch & Podimata.

Exp A (eta sweep): fixed collective, sweep the uprating value eta; welfare by
  group vs eta over seeds, with the theory's sufficient interval and Alg. 1's eta*.
Exp B (alpha sweep): Pareto-success over a grid of (collective fraction alpha,
  eta), for several collective compositions (TA feedback #2).

Usage:
  python experiments/ms1_svd_reproduction.py --config configs/ms1.yaml --out results/ms1
"""
from __future__ import annotations

import os
import sys

# Workers run single-threaded; parallelism comes from processes (capped below).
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

from carec.data import BlockConfig, add_taste_overlap, block_spectrum, make_block_matrix, paper_toy_matrix  # noqa: E402
from carec.intervention import select_collective  # noqa: E402
from carec.pipeline import honest_utilities, run_trial, svd_factory  # noqa: E402
from carec.theory import alg1_eta, default_tau, sufficient, sufficient_eta_intervals, theory_params  # noqa: E402


def grid(spec: dict) -> np.ndarray:
    return np.linspace(spec["start"], spec["stop"], int(spec["num"]))


def build_dataset(name: str, specs: dict, seed: int):
    spec = specs[name]
    t = spec["type"]
    if t == "paper_toy":
        data = paper_toy_matrix(spec["m_maj"], spec["m_min"])
        return data, float(spec["tau"])
    if t == "block":
        cfg = dict(spec["config"])
        if "picky_rating" in cfg:
            cfg["picky_rating"] = tuple(cfg["picky_rating"])
        data = make_block_matrix(BlockConfig(**cfg), seed)
        return data, default_tau(data, spec.get("tau_position", 0.5))
    if t == "overlap":
        base, tau = build_dataset(spec["base"], specs, seed)
        data = add_taste_overlap(
            base,
            seed,
            min_on_maj_prob=spec["min_on_maj_prob"],
            maj_on_min_prob=spec["maj_on_min_prob"],
            max_cross_rating=spec["max_cross_rating"],
        )
        return data, tau
    raise ValueError(f"unknown dataset type {t}")


def theory_block_applies(specs: dict, name: str) -> bool:
    return specs[name]["type"] != "overlap"


# ---------------------------------------------------------------- workers
def eta_sweep_task(args):
    name, specs, seed, cfg = args
    data, tau = build_dataset(name, specs, seed)
    fac = svd_factory(tau)
    alpha = specs[name].get("eta_sweep_alpha", cfg["alpha"])
    coll = select_collective(data, alpha, cfg["composition"], seed)
    base_util = honest_utilities(data, fac)
    rows = []
    for eta in grid(cfg["eta"]):
        r = run_trial(data, coll, eta, fac, baseline_util=base_util)
        r.update(dataset=name, seed=seed, tau=tau, alpha=alpha)
        rows.append(r)
    th = {"dataset": name, "seed": seed, "tau": tau, **block_spectrum(data)}
    if theory_block_applies(specs, name):
        p = theory_params(data, coll, tau)
        ivs = sufficient_eta_intervals(p)
        th.update(
            kappa=p.kappa, av=p.av, asv=p.asv, c=p.c, n_bar=p.n_bar,
            eta_star=alg1_eta(*p.as_alg1_args()),
            theory_intervals=json.dumps([[round(a, 6), round(b, 6)] for a, b in ivs]),
        )
        es = th["eta_star"]
        if es > 0:
            r = run_trial(data, coll, es, fac, baseline_util=base_util)
            th.update({f"at_eta_star_{k}": v for k, v in r.items() if not k.startswith("_")})
    return rows, th


def alpha_sweep_task(args):
    name, specs, seed, composition, cfg = args
    data, tau = build_dataset(name, specs, seed)
    fac = svd_factory(tau)
    base_util = honest_utilities(data, fac)
    theory_ok = theory_block_applies(specs, name)
    rows = []
    for alpha in grid(cfg["alphas"]):
        coll = select_collective(data, alpha, composition, seed)
        p = theory_params(data, coll, tau) if theory_ok else None
        for eta in grid(cfg["eta"]):
            if eta == 0:
                continue
            r = run_trial(data, coll, eta, fac, baseline_util=base_util)
            rows.append(
                {
                    "dataset": name,
                    "seed": seed,
                    "composition": composition,
                    "alpha": round(float(alpha), 6),
                    "eta": round(float(eta), 6),
                    "pareto_success": r["pareto_success"],
                    "net_success": r["net_success"],
                    "hit_picky": r["hit_picky"],
                    "hit_majority": r["hit_majority"],
                    "n_worse": r["n_worse"],
                    "sw_gain": r["sw_gain"],
                    "k_star": r["k_star"],
                    "theory_sufficient": bool(sufficient(p, eta)) if p is not None else None,
                }
            )
    return rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ms1.yaml")
    ap.add_argument("--out", default="results/ms1")
    ap.add_argument("--skip-alpha", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    workers = max(1, int((os.cpu_count() or 2) * cfg.get("resource_fraction", 0.5)))
    specs = cfg["datasets"]
    seeds = cfg["seeds"]
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=workers) as ex:
        tasks = [(n, specs, s, cfg["eta_sweep"]) for n in specs for s in seeds]
        rows, theory = [], []
        for r, th in ex.map(eta_sweep_task, tasks):
            rows += r
            theory.append(th)
        pd.DataFrame(rows).to_csv(out / "eta_sweep.csv", index=False)
        pd.DataFrame(theory).to_csv(out / "theory.csv", index=False)
        print(f"[A] eta sweep: {len(rows)} trials, {time.time() - t0:.1f}s", flush=True)

        if not args.skip_alpha:
            asw = cfg["alpha_sweep"]
            tasks = [(n, specs, s, c, asw) for n in specs for s in seeds for c in asw["compositions"]]
            rows = [r for chunk in ex.map(alpha_sweep_task, tasks) for r in chunk]
            pd.DataFrame(rows).to_csv(out / "alpha_sweep.csv", index=False)
            print(f"[B] alpha sweep: {len(rows)} trials, {time.time() - t0:.1f}s", flush=True)

    (out / "run_info.json").write_text(
        json.dumps({"config": cfg, "workers": workers, "seconds": time.time() - t0}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    sys.exit(main())
