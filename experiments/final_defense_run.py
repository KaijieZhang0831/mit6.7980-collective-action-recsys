"""Final: platform defenses (regularization and a repeat-interaction filter) x collective size, KuaiRec.

Design: configs/final_defense.yaml. Reuses the MS4 fit / evaluation path (experiments/ms4_run.py)
unchanged; the only new step is `apply_filter`, which the platform applies to the training log of
every run (honest and collective alike) before fitting.

Work is split into groups (target, model, defense, seed); a group holds the honest fit and its four
collective fits, run in that order. Groups are assigned to (array task, worker process) round-robin,
so no file locks are needed on the shared filesystem. Each fit writes runs/<id>.npz then
runs/<id>.json (completion marker, written last); a preempted job reruns only unfinished fits.

Usage:
  python experiments/final_defense_run.py --check                         # data checks, no training
  python experiments/final_defense_run.py --shard 3 --nshards 24 --procs 4  # one GPU, 4 workers
  python experiments/final_defense_run.py --status
"""
from __future__ import annotations

import argparse
import hashlib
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
from ms3_suite import atomic_json, make_condition, world_and_params  # noqa: E402
from ms4_run import fit_model, heldout_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COST = {"mf": 1, "twotower": 1, "sasrec": 2, "lightgcn": 20}


# ---------------------------------------------------------------- defenses
def defenses(cfg: dict, model: str) -> list[dict]:
    out = [dict(name=f"reg{lv}", level=lv, reg=float(r), filter="none")
           for lv, r in enumerate(cfg["reg_levels"][model])]
    lv = cfg["default_level"][model]
    out += [dict(name=f, level=lv, reg=float(cfg["reg_levels"][model][lv]), filter=f) for f in cfg["filters"]]
    return out


def apply_filter(lg, name: str):
    """Keep at most `cap` events per (user, item), earliest first. Uses only what a platform logs."""
    if name == "none":
        return lg, dict(filter="none", removed=0, removed_fake=0)
    cap = int(name.removeprefix("cap"))
    order = np.lexsort((np.arange(lg.n_events), lg.times, lg.items, lg.users))
    u, i = lg.users[order], lg.items[order]
    new = np.r_[True, (u[1:] != u[:-1]) | (i[1:] != i[:-1])]
    start = np.maximum.accumulate(np.where(new, np.arange(len(u)), 0))
    rank = np.arange(len(u)) - start
    keep = np.zeros(lg.n_events, bool)
    keep[order[rank < cap]] = True
    stats = dict(filter=name, removed=int((~keep).sum()), removed_fake=int((~keep & lg.is_fake).sum()),
                 kept_fake=int((keep & lg.is_fake).sum()))
    return lg.subset(keep), stats


# ---------------------------------------------------------------- tasks
def groups(cfg: dict) -> list[list[dict]]:
    out = []
    for target in cfg["targets"]:
        for seed in cfg["train_seeds"]:
            for model in cfg["models"]:
                for d in defenses(cfg, model):
                    g = []
                    for alpha in [0.0, *cfg["alphas"]]:
                        t = dict(dataset="kuairec", model=model, target_seed=target, train_seed=seed,
                                 defense=d["name"], level=d["level"], reg=d["reg"], filter=d["filter"],
                                 alpha=float(alpha), strategy="honest" if alpha == 0 else "act")
                        t["id"] = f"kuairec_{model}_t{target}_s{seed}_{d['name']}_a{alpha:g}_{t['strategy']}"
                        g.append(t)
                    out.append(g)
    # target 0 first, then seed order; heavy models spread evenly by the round-robin assignment
    out.sort(key=lambda g: (g[0]["target_seed"], g[0]["train_seed"], -COST[g[0]["model"]], g[0]["defense"]))
    return out


def source_hash(cfg_path: Path) -> str:
    paths = [Path(__file__), ROOT / "experiments/ms4_run.py", ROOT / "experiments/ms3_suite.py",
             ROOT / "experiments/ms2_run.py", cfg_path, ROOT / "results/ms2/kuairec/tuned.json"]
    paths += sorted((ROOT / "src/carec").rglob("*.py"))
    h = hashlib.sha256()
    for p in paths:
        h.update(str(p.resolve().relative_to(ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------- one fit
_WORLD: dict = {}


def run_task(t: dict, cfg: dict, out: Path, digest: str):
    import torch

    key = t["target_seed"], t["model"]
    if key not in _WORLD:
        import ms4_run

        _WORLD.clear()
        ms4_run._HELDOUT.clear()  # held-out split is built from the current world's honest log
        _WORLD[key] = world_and_params(t)
    w, params = _WORLD[key]
    params = dict(params, reg=t["reg"])
    cond = dict(t, condition="honest" if t["strategy"] == "honest" else cfg["ms3_condition"])
    lg, members, targets, intervention = make_condition(w, cond)
    lg, fstats = apply_filter(lg, t["filter"])
    base_util = None
    if t["strategy"] != "honest":
        hid = f"kuairec_{t['model']}_t{t['target_seed']}_s{t['train_seed']}_{t['defense']}_a0_honest"
        with np.load(out / "runs" / (hid + ".npz")) as z:
            base_util = z["utility"].copy()
    torch.manual_seed(t["train_seed"])
    np.random.seed(t["train_seed"])
    random.seed(t["train_seed"])
    print(json.dumps({"stage": "start", "id": t["id"], "filter": fstats}), flush=True)
    model, training = fit_model(w, t, lg, params, float(cfg.get("duty", 0.0)))
    # primary welfare: fixed honest seen mask (unfiltered honest log), as in MS3/MS4
    primary, util = eval_world(w, model, members, base_util, train_log=w.log, dump_k=cfg["dump_k"])
    dump = primary.pop("_dump")
    heldout = heldout_metrics(w, model, cfg["heldout_k"])
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    tmp = runs / (t["id"] + ".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, utility=util.astype(np.float64), top=dump["top"], tgt_rank_unseen=dump["tgt_rank_unseen"],
                            members=np.asarray(members, int), picky_users=w.data.picky_users)
    tmp.replace(runs / (t["id"] + ".npz"))
    result = dict(task=t, run_id=cfg["run_id"], source_hash=digest, params=params, intervention=intervention,
                  filter=fstats, primary=primary, heldout=heldout, training=training,
                  device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                  torch=torch.__version__, job_id=os.environ.get("SLURM_JOB_ID"), completed_at=time.time(),
                  note="primary welfare: fixed honest seen mask; gains vs honest under the same defense")
    atomic_json(runs / (t["id"] + ".json"), result)
    print(json.dumps({"stage": "completed", "id": t["id"], "norm_picky": primary["norm_picky"],
                      "fit_seconds": training["fit_seconds"]}, default=_json_default), flush=True)
    del model, lg
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def worker(cfg, my_groups, out, digest, procs):
    import torch

    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4")) // max(1, procs)))
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(0.9, 0.9 / max(1, procs)))
    else:
        raise SystemExit("No CUDA device")
    for g in my_groups:
        for t in g:
            if (out / "runs" / (t["id"] + ".json")).exists():
                continue
            try:
                run_task(t, cfg, out, digest)
            except Exception:
                atomic_json(out / "errors" / f"{t['id']}_{os.environ.get('SLURM_JOB_ID', 'local')}.json",
                            dict(task=t, traceback=traceback.format_exc(), time=time.time()))
                traceback.print_exc()
                break  # later fits in this group need the honest baseline; move to the next group
    print("WORKER_DONE", flush=True)


def check(cfg):
    """Data checks for the filter on every target (no training)."""
    rep = []
    for target in cfg["targets"]:
        t = dict(dataset="kuairec", model="mf", target_seed=target, train_seed=0)
        w, _ = world_and_params(t)
        C = w.log.counts().tocoo()
        vals, cnts = np.unique(C.data, return_counts=True)
        row = dict(target=target, honest_events=int(w.log.n_events), pairs=int(C.nnz),
                   per_pair_counts={int(v): int(c) for v, c in zip(vals, cnts)})
        for alpha in cfg["alphas"]:
            lg, members, *_ = make_condition(w, dict(t, alpha=alpha, condition=cfg["ms3_condition"]))
            for f in cfg["filters"]:
                _, s = apply_filter(lg, f)
                row[f"a{alpha:g}_{f}"] = dict(members=len(members), fake=int(lg.is_fake.sum()), **s)
        _, s = apply_filter(w.log, "cap1")
        row["honest_cap1_removed"] = s["removed"]
        rep.append(row)
        print(json.dumps(row), flush=True)
    return rep


def status(cfg, out):
    allt = [t for g in groups(cfg) for t in g]
    done = [t for t in allt if (out / "runs" / (t["id"] + ".json")).exists()]
    print(f"{len(done)}/{len(allt)} fits done in {out}")
    for m in cfg["models"]:
        mine = [t for t in allt if t["model"] == m]
        print(f"  {m:9s} {sum(t in done for t in mine)}/{len(mine)}")
    errs = list((out / "errors").glob("*.json")) if (out / "errors").exists() else []
    print(f"  error files: {len(errs)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/final_defense.yaml")
    p.add_argument("--out", default=None)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--procs", type=int, default=1)
    p.add_argument("--proc", type=int, default=-1, help=argparse.SUPPRESS)
    p.add_argument("--check", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    os.chdir(ROOT)
    cfg_path = Path(a.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    out = Path(a.out or f"results/final_defense/{cfg['run_id']}").resolve()
    if a.status:
        return status(cfg, out)
    if a.check:
        atomic_json(out / "filter_check.json", check(cfg))
        return
    if a.smoke:  # one MF group under the strictest filter, separate output folder
        out = out.parent / "smoke"
        g = [g for g in groups(cfg) if g[0]["model"] == "mf" and g[0]["defense"] == "cap1"][0]
        worker(cfg, [[g[0], g[-1]]], out, source_hash(cfg_path), 1)
        return
    digest = source_hash(cfg_path)
    proto = out / "protocol.json"
    if proto.exists():
        old = json.loads(proto.read_text())["source_hash"]
        if old != digest:
            raise SystemExit(f"Code/config changed since {out} was started ({old[:12]} -> {digest[:12]})")
    elif a.proc <= 0:
        atomic_json(proto, dict(run_id=cfg["run_id"], source_hash=digest, config=cfg,
                                n_fits=sum(len(g) for g in groups(cfg)), started=time.time()))
    gs = groups(cfg)
    if a.proc < 0:  # launcher: one process per worker slot on this GPU
        cmd = [sys.executable, "-u", __file__, *sys.argv[1:]]
        ps = [subprocess.Popen(cmd + ["--proc", str(k)]) for k in range(a.procs)]
        sys.exit(max(pr.wait() for pr in ps))
    # shard = groups j with j % nshards == shard; worker k of this GPU takes every procs-th of them,
    # so the number of workers per GPU can differ between shards (bigger GPUs run more workers)
    mine = [g for j, g in enumerate(gs) if j % a.nshards == a.shard][a.proc::a.procs]
    print(json.dumps({"stage": "worker", "shard": a.shard, "proc": a.proc, "procs": a.procs, "groups": len(mine)}),
          flush=True)
    worker(cfg, mine, out, digest, a.procs)


if __name__ == "__main__":
    main()
