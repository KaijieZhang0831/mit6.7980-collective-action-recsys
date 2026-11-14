"""KuaiRec two-tower: logQ on (main) vs logQ off vs logQ frozen at honest popularity (11-11).

Reads the run JSONLs directly (the ablation dirs have no sanity/noise phases of their own), so it works
on partial results. Arms (label -> results dir):
  logq_on        results/ms2                                  (main grid, no dumps)
  logq_on_rerun  results/ms2_kuairec_twotower_dumps           (same config re-run with dumps; reproducibility)
  logq_off       results/ms2_ablation_kuairec_twotower_nologq (re-tuned; does not train well on KuaiRec)
  logq_frozen    results/ms2_ablation_kuairec_twotower_logqfrozen (logQ from honest events only)
Outputs (results/ms2_kuairec_twotower_logq_compare/):
  runs.csv          one row per (arm, run): grid keys + summary metrics (+ dump-based metrics if present)
  curves.csv        mean over seeds per (arm, composition, n_fake, alpha)
  repro.csv         logq_on vs logq_on_rerun, per run_id differences
  summary.md, run.log
Dump-based metrics (need the per-run npz): target group's median unseen rank of i*, share with i* in top-50,
mean reciprocal rank; share of all eval users with i* in top-50; median raw rank of i* over all log users.
usage: python experiments/ms2_kuairec_twotower_logq_compare.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ARMS = {"logq_on": "results/ms2", "logq_on_rerun": "results/ms2_kuairec_twotower_dumps",
        "logq_off": "results/ms2_ablation_kuairec_twotower_nologq",
        "logq_frozen": "results/ms2_ablation_kuairec_twotower_logqfrozen"}
KEYS = ["seed", "composition", "alpha", "n_fake"]
OUT = ROOT / "results" / "ms2_kuairec_twotower_logq_compare"


def load_runs(arm, d):
    rows = []
    for f in sorted((ROOT / d / "kuairec" / "runs").glob("twotower_s*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("phase") != "grid":
                continue
            rows.append({"arm": arm, "run_id": r["run_id"], **{k: r[k] for k in KEYS},
                         "y_target": r["tgt_top10_picky"], "frac_rec_target": r["frac_rec_target"],
                         "tgt_top10_all": r.get("tgt_top10_all"), "norm_maj_noncoll": r.get("norm_majority_noncollective"),
                         "h_norm_maj_noncoll": r.get("h_norm_majority_noncollective"), "norm_coll": r.get("norm_collective"),
                         "h_norm_coll": r.get("h_norm_collective"), "sw_gain": r.get("sw_gain"),
                         "norm_all": r.get("norm_all"), "dump": r.get("dump"), "logq": r.get("params", {}).get("logq"),
                         "logq_exclude_fake": r.get("params", {}).get("logq_exclude_fake", False),
                         "epochs": r.get("params", {}).get("epochs"), "lr": r.get("params", {}).get("lr"),
                         "temperature": r.get("params", {}).get("temperature")})
    df = pd.DataFrame(rows)
    if len(df):
        df["d_norm_maj_noncoll"] = df.norm_maj_noncoll - df.h_norm_maj_noncoll
        df["d_norm_coll"] = df.norm_coll - df.h_norm_coll
    return df


def dump_metrics(df, arm_dir, worlds):
    out = []
    for r in df.itertuples():
        if not isinstance(r.dump, str):
            out.append({})
            continue
        z = np.load(ROOT / arm_dir / "kuairec" / r.dump)
        T = worlds[r.seed].data.picky_users
        rk = z["tgt_rank_unseen"]
        rT = rk[T]
        rT = rT[rT >= 0]
        top = z["top"]
        t = worlds[r.seed].data.target_item
        out.append({"tg_median_rank": float(np.median(rT)) if len(rT) else np.nan,
                    "tg_top50": float((rT < 50).mean()) if len(rT) else np.nan,
                    "tg_mrr": float((1.0 / (rT + 1)).mean()) if len(rT) else np.nan,
                    "all_top50": float((top == t).any(1).mean()),
                    "raw_rank_median_all_log_users": float(np.median(z["tgt_rank_raw_all_log_users"]))})
    return pd.DataFrame(out, index=df.index)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("cmp")
    for h in (logging.FileHandler(OUT / "run.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        lg.addHandler(h)
    lg.setLevel(logging.INFO)
    cfg = yaml.safe_load((ROOT / "configs/ms2_kuairec.yaml").read_text(encoding="utf-8"))
    from carec.data.kuairec import kuairec_world
    dcfg = {**cfg["datasets"]["kuairec"], "path": str(ROOT / cfg["datasets"]["kuairec"]["path"])}
    worlds = {s: kuairec_world(dcfg, s) for s in cfg["seeds"]}
    parts = []
    for arm, d in ARMS.items():
        df = load_runs(arm, d)
        lg.info(f"{arm}: {len(df)} grid runs from {d}")
        if len(df):
            df = pd.concat([df, dump_metrics(df, d, worlds)], axis=1)
            parts.append(df)
    runs = pd.concat(parts, ignore_index=True)
    runs.to_csv(OUT / "runs.csv", index=False)
    met = [c for c in ["y_target", "frac_rec_target", "d_norm_maj_noncoll", "d_norm_coll", "sw_gain", "tg_median_rank",
                       "tg_top50", "tg_mrr", "all_top50", "raw_rank_median_all_log_users"] if c in runs]
    cur = runs[runs.composition != "honest"].groupby(["arm", "composition", "n_fake", "alpha"])[met].mean().reset_index()
    cur.to_csv(OUT / "curves.csv", index=False)
    # reproducibility: main vs rerun
    a = runs[runs.arm == "logq_on"].set_index("run_id")
    b = runs[runs.arm == "logq_on_rerun"].set_index("run_id")
    common = a.index.intersection(b.index)
    rep = pd.DataFrame({m: (b.loc[common, m] - a.loc[common, m]) for m in ["y_target", "frac_rec_target", "norm_all"]})
    rep.to_csv(OUT / "repro.csv")
    lines = ["# KuaiRec two-tower: logQ on / off / frozen", "", f"generated {time.strftime('%Y-%m-%d %H:%M')} by "
             "experiments/ms2_kuairec_twotower_logq_compare.py", "",
             "## Runs per arm and training params", "",
             runs.groupby("arm").agg(n=("run_id", "size"), logq=("logq", "first"), exclude_fake=("logq_exclude_fake", "first"),
                                     lr=("lr", "first"), temperature=("temperature", "first"), epochs=("epochs", "first"))
             .to_markdown(), "",
             f"## Reproducibility (logq_on re-run vs main, {len(common)} common runs)", "",
             (rep.abs().describe().round(4).to_markdown() if len(common) else "(no common runs yet)"), "",
             "## Honest runs (mean over seeds)", "",
             runs[runs.composition == "honest"].groupby("arm")[[m for m in met if m not in ("d_norm_coll", "sw_gain")] + ["norm_all"]]
             .mean().round(4).to_markdown(), ""]
    for comp in ["random", "heavy"]:
        for nf in (1, 10):
            sub = cur[(cur.composition == comp) & (cur.n_fake == nf)]
            for m in ["y_target", "frac_rec_target", "d_norm_maj_noncoll"] + (["tg_median_rank"] if "tg_median_rank" in sub else []):
                lines += [f"## {comp}, n_fake = {nf}: {m} (mean over seeds)", "",
                          sub.pivot(index="alpha", columns="arm", values=m).round(3).to_markdown(), ""]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    lg.info(f"wrote {OUT}")


if __name__ == "__main__":
    main()
