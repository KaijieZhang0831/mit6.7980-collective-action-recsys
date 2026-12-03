"""Final: does a generative recommender reward pushing the target's semantic-ID neighbourhood?

Same total budget as the single-item runs (6 events per member, heavy members, random positions),
split over the target plus two companion videos (2 events each):
  prefix3   companions share the target's first two semantic-ID codes (first code if fewer than two
            such eval videos exist), closest to the target in honest training popularity
  matched3  companions share no code prefix with the target, each popularity-matched to a prefix companion
Semantic IDs come from item content only (results/final_tiger/semantic_ids.npz). For the four
non-generative models a shared prefix only means similar content (MS3 found category-related and
matched companions equivalent there), so a prefix3 > matched3 gap that appears only for TIGER is
specific to generative retrieval over semantic IDs.

Honest baselines are reused: results/final_defense (default defense, filter none) for MF, two-tower,
LightGCN, SASRec; results/final_tiger for TIGER. Single-item runs at the same alpha come from the same
folders. Grid: 5 models x 3 targets x seeds 0-2 x {prefix3, matched3} x alpha {0.10, 0.20} = 180 fits.

Usage: python experiments/final_prefix_run.py --shard s --nshards S --procs P   |   --status
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ms2_run import _json_default, eval_world  # noqa: E402
from ms3_suite import atomic_json, world_and_params  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/final_prefix"
DEF = ROOT / "results/final_defense/final_defense_v1/runs"
TIG = ROOT / "results/final_tiger"
MODELS = ["tiger", "lightgcn", "sasrec", "mf", "twotower"]
COST = {"tiger": 25, "lightgcn": 9, "sasrec": 1, "mf": 1, "twotower": 1}
DEFAULT = {"mf": "reg1", "twotower": "reg1", "lightgcn": "reg1", "sasrec": "reg0"}


def fits():
    out = []
    for m in MODELS:
        for tg in [0, 1, 2]:
            for s in [0, 1, 2]:
                for arm in ["prefix3", "matched3"]:
                    for a in [0.10, 0.20]:
                        out.append(dict(dataset="kuairec", model=m, target_seed=tg, train_seed=s, arm=arm, alpha=a,
                                        id=f"kuairec_{m}_t{tg}_s{s}_{arm}_a{a:g}"))
    out.sort(key=lambda f: -COST[f["model"]])
    return out


def companion_sets(w):
    z = np.load(TIG / "semantic_ids.npz")
    core = z["core"][w.eval_items]
    t = int(w.data.target_item)
    pop = np.bincount(w.log.items, minlength=w.log.n_items)[w.eval_items].astype(float)
    idx = np.arange(len(core))
    p2 = idx[(core[:, 0] == core[t, 0]) & (core[:, 1] == core[t, 1]) & (idx != t)]
    p1 = idx[(core[:, 0] == core[t, 0]) & (idx != t)]
    cand, level = (p2, 2) if len(p2) >= 2 else (p1, 1)
    rel = sorted(cand, key=lambda i: (abs(np.log1p(pop[i]) - np.log1p(pop[t])), i))[:2]
    used, mat = {t, *rel}, []
    pool = idx[core[:, 0] != core[t, 0]]
    for r in rel:
        j = min((i for i in pool if i not in used), key=lambda i: (abs(np.log1p(pop[i]) - np.log1p(pop[r])), i))
        used.add(j)
        mat.append(int(j))
    info = dict(prefix_level=level, target=t, prefix=[int(i) for i in rel], matched=mat,
                pop={int(i): int(pop[i]) for i in [t, *rel, *mat]},
                codes={int(i): core[i].tolist() for i in [t, *rel, *mat]})
    return {"prefix3": [t, *map(int, rel)], "matched3": [t, *mat]}, info


def run_fit(f):
    import torch

    from carec.interactions import add_collective_events
    from carec.intervention import select_collective

    m = f["model"]
    w, params = world_and_params(dict(f, model="mf" if m == "tiger" else m))
    sets, info = companion_sets(w)
    targets = sets[f["arm"]]
    members = select_collective(w.data, f["alpha"], "heavy", f["target_seed"])
    lg = add_collective_events(w.log, w.eval_users[members], w.eval_items[targets], 2, f["target_seed"], "random")
    assert lg.n_events - w.log.n_events == 6 * len(members)
    random.seed(f["train_seed"])
    np.random.seed(f["train_seed"])
    torch.manual_seed(f["train_seed"])
    if m == "tiger":
        import final_tiger_run as ft

        z = np.load(TIG / "semantic_ids.npz")
        ckpt = Path(os.environ["HOME"]) / "orcd/scratch/mit6.7980/tiger_ckpt" / (f["id"] + ".pt")
        model, training = ft.train(lg, z["tokens"], int(z["vocab"]), f["train_seed"], ft.CFG["steps"], ckpt=ckpt)
        model = ft.Scores(model, z["tokens"], lg.sequences(), w.eval_users, w.log.n_users)
        hp = TIG / "runs" / f"kuairec_tiger_t{f['target_seed']}_s{f['train_seed']}_a0_honest.npz"
    else:
        from ms4_run import fit_model

        cfg = yaml.safe_load((ROOT / "configs/final_defense.yaml").read_text())
        params = dict(params, reg=float(cfg["reg_levels"][m][cfg["default_level"][m]]))
        model, training = fit_model(w, dict(f, id=f["id"]), lg, params, 0.0)
        hp = DEF / f"kuairec_{m}_t{f['target_seed']}_s{f['train_seed']}_{DEFAULT[m]}_a0_honest.npz"
    with np.load(hp) as zz:
        base_util = zz["utility"].copy()
    primary, util = eval_world(w, model, members, base_util, train_log=w.log, dump_k=20)
    dump = primary.pop("_dump")
    S = np.asarray(model.scores())[np.ix_(w.eval_users, w.eval_items)]
    runs = OUT / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    tmp = runs / (f["id"] + ".npz.tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, utility=util.astype(np.float64), top=dump["top"], members=np.asarray(members, int),
                            targets=np.asarray(targets), picky_users=w.data.picky_users,
                            scores_targets=np.maximum(S[:, sets["prefix3"] + sets["matched3"][1:]], -6e4).astype(np.float32))
    tmp.replace(runs / (f["id"] + ".npz"))
    atomic_json(runs / (f["id"] + ".json"), dict(
        task=f, sets=info, primary=primary, training={k: v for k, v in training.items() if k != "history"},
        honest_from=str(hp.relative_to(ROOT)), device=torch.cuda.get_device_name(0), torch=torch.__version__,
        job_id=os.environ.get("SLURM_JOB_ID"), completed_at=time.time(),
        note="6 events per member split 2/2/2 over target + 2 companions; primary welfare: fixed honest seen mask"))
    print(json.dumps(dict(stage="completed", id=f["id"], norm_picky=primary["norm_picky"],
                          tgt_top10_picky=primary["tgt_top10_picky"]), default=_json_default), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--procs", type=int, default=1)
    p.add_argument("--proc", type=int, default=-1)
    p.add_argument("--status", action="store_true")
    p.add_argument("--sets", action="store_true", help="print companion sets for the three targets")
    a = p.parse_args()
    os.chdir(ROOT)
    allf = fits()
    if a.status:
        done = [f for f in allf if (OUT / "runs" / (f["id"] + ".json")).exists()]
        print(f"{len(done)}/{len(allf)} done")
        return
    if a.sets:
        for tg in [0, 1, 2]:
            w, _ = world_and_params(dict(dataset="kuairec", model="mf", target_seed=tg))
            print(tg, json.dumps(companion_sets(w)[1]))
        return
    if a.proc < 0:
        ps = [subprocess.Popen([sys.executable, "-u", __file__, *sys.argv[1:], "--proc", str(k)]) for k in range(a.procs)]
        sys.exit(max(pr.wait() for pr in ps))
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(0.9, 0.9 / a.procs))
    mine = [f for j, f in enumerate(allf) if j % a.nshards == a.shard][a.proc::a.procs]
    for f in mine:
        if (OUT / "runs" / (f["id"] + ".json")).exists():
            continue
        try:
            run_fit(f)
        except Exception:
            atomic_json(OUT / "errors" / f"{f['id']}_{os.environ.get('SLURM_JOB_ID', 'local')}.json",
                        dict(task=f, traceback=traceback.format_exc(), time=time.time()))
            traceback.print_exc()
    print("WORKER_DONE", flush=True)


if __name__ == "__main__":
    main()
