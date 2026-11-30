"""MS4 strategic platform: fit every (model, defense level, seed, collective strategy) on KuaiRec.

Design: configs/ms4_defense.yaml. Reuses the MS3 world, intervention and welfare code
unchanged (ms3_suite / ms2_run are imported, not modified, so the frozen MS3 source
fingerprint stays valid). Differences from the MS3 fit path: the platform's `reg` is
overridden per defense level, and the GPU duty-cycle sleep is configurable (0 on a
dedicated GPU).

Each task writes <out>/runs/<id>.json (metrics) and <id>.npz (per-user utility, top-k
list, members) atomically; a killed fit leaves no completion marker and simply reruns.
Interventions start only after the honest fit with the same (model, level, seed) exists.

Usage:
  # one GPU, 4 concurrent worker processes (e.g. a rented H100)
  python experiments/ms4_run.py --procs 4
  # CPU smoke test (1 epoch, two cheap models, one seed and level)
  python experiments/ms4_run.py --allow-cpu --models mf,twotower --seeds 0 --levels 1 --epochs 1 --out results/ms4/smoke
  # list tasks / progress
  python experiments/ms4_run.py --status
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import gc
import hashlib
import json
import math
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
from ms2_run import _json_default, eval_world, make_train_config  # noqa: E402
from ms3_suite import atomic_json, make_condition, world_and_params  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPEED = {"mf": 0, "twotower": 1, "lightgcn": 2, "sasrec": 3}


# ---------------------------------------------------------------- tasks
def manifest(cfg: dict) -> list[dict]:
    tasks = []
    for seed in cfg["train_seeds"]:
        for model in cfg["models"]:
            for level, reg in enumerate(cfg["defense"][model]):
                for alpha in [0.0, *cfg["alphas"]]:
                    t = dict(dataset="kuairec", model=model, target_seed=cfg["target_seed"], train_seed=seed,
                             level=level, reg=float(reg), alpha=float(alpha),
                             strategy="honest" if alpha == 0 else "act")
                    t["id"] = f"kuairec_{model}_t{t['target_seed']}_s{seed}_d{level}_a{alpha:g}_{t['strategy']}"
                    tasks.append(t)
    # complete seeds first (so 3 seeds are done before seeds 3-4 start), fast models first
    tasks.sort(key=lambda t: (t["train_seed"], SPEED[t["model"]], t["level"], t["alpha"]))
    return tasks


def honest_id(t: dict) -> str:
    return f"kuairec_{t['model']}_t{t['target_seed']}_s{t['train_seed']}_d{t['level']}_a0_honest"


def source_hash(cfg_path: Path) -> str:
    paths = [Path(__file__), ROOT / "experiments/ms3_suite.py", ROOT / "experiments/ms2_run.py", cfg_path]
    paths += sorted((ROOT / "src/carec").rglob("*.py"))
    paths += [ROOT / "results/ms2/kuairec/tuned.json"]
    h = hashlib.sha256()
    for p in paths:
        h.update(str(p.resolve().relative_to(ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------- fitting
def fit_model(w, t: dict, lg, params: dict, duty: float):
    """MS3 fixed-budget fit (ms3_suite.fit_model) with configurable duty; CPU-safe."""
    import torch

    cfg = make_train_config(params, t["train_seed"])
    cfg.extra["duty"] = duty
    if t["model"] != "twotower":
        from carec.recommenders.batched import BatchedTrainer, BatchedView, honest_budget

        tr = BatchedTrainer(t["model"], cfg, [lg], honest_budget(t["model"], w.log, cfg.maxlen))
        orig, counter = getattr(tr, "_step_" + t["model"]), [0]

        def step():
            loss = orig()
            counter[0] += 1
            if counter[0] == 1 or counter[0] % 2000 == 0:
                print(json.dumps({"stage": "step", "id": t["id"], "step": counter[0]}), flush=True)
            return loss

        setattr(tr, "_step_" + t["model"], step)
        tr.fit()
        return BatchedView(tr, 0), dict(steps=tr.steps_, fit_seconds=tr.fit_seconds_, history=tr.history_,
                                        config=dataclasses.asdict(cfg))
    import torch.nn.functional as F

    from carec.recommenders.batched import _Sampler
    from carec.recommenders.neural import TwoTower

    cuda = torch.cuda.is_available()

    class FixedBudgetTwoTower(TwoTower):  # same architecture/loss; honest-log number of steps per epoch
        def _epoch(self, rng):
            if not hasattr(self, "sampler"):
                self.sampler = _Sampler(self.log.n_events, cfg.batch_size, cfg.seed)
            losses = []
            for _ in range(math.ceil(w.log.n_events / cfg.batch_size)):
                ts = time.time()
                idx = self.sampler.next()
                u = torch.as_tensor(self.log.users[idx], device=self.dev)
                i = torch.as_tensor(self.log.items[idx], device=self.dev)
                uv = self._user_vec(u, self._hist_sum(), exclude_items=i)
                iv = self._item_vec(i)
                logits = uv @ iv.T / cfg.temperature
                if cfg.logq:
                    logits = logits - self.logq[i].unsqueeze(0)
                same = (i[:, None] == i[None, :]) & ~torch.eye(len(i), dtype=torch.bool, device=self.dev)
                loss = F.cross_entropy(logits.masked_fill(same, -1e9), torch.arange(len(i), device=self.dev))
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                if duty > 0:
                    if cuda:
                        torch.cuda.synchronize()
                    time.sleep((time.time() - ts) * duty)
                losses.append(float(loss.detach()))
            return float(np.mean(losses))

    tr = FixedBudgetTwoTower(cfg, w.item_feats, w.n_item_feats).fit(lg)
    return tr, dict(steps=cfg.epochs * math.ceil(w.log.n_events / cfg.batch_size), fit_seconds=tr.fit_seconds_,
                    history=tr.history_, config=dataclasses.asdict(cfg))


# ---------------------------------------------------------------- platform-observable accuracy
_HELDOUT: dict = {}


def heldout_metrics(w, model, k: int) -> dict:
    """Recall/NDCG@k on small-matrix positives NOT revealed to training (what a platform can log).
    Honest training items are excluded from ranking, as in the primary welfare."""
    import scipy.sparse as sp

    from carec.data.kuairec import load_kuairec, small_positives
    from carec.evaluation import recall_ndcg

    if "test" not in _HELDOUT:
        kcfg = yaml.safe_load((ROOT / "configs/ms2_kuairec.yaml").read_text())["datasets"]["kuairec"]
        raw = load_kuairec(kcfg["path"], kcfg.get("pos_threshold", 2.0), kcfg.get("cap", 2.0))
        pos = small_positives(kcfg["path"], raw, kcfg.get("pos_threshold", 2.0))
        train = w.log.counts().tocsr()[w.eval_users]          # eval users x log items
        rows, cols = pos["u"], w.eval_items[pos["i"]]
        test = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=train.shape)
        test.data[:] = 1.0
        seen = train.copy()
        seen.data[:] = 1.0
        test = (test - test.multiply(seen)).tocsr()           # drop revealed (training) positives
        test.eliminate_zeros()
        _HELDOUT.update(train=train, test=test.tocsr())
    S = np.asarray(model.scores())[w.eval_users]
    return recall_ndcg(S, _HELDOUT["train"], _HELDOUT["test"], k)


# ---------------------------------------------------------------- one task
def run_task(t: dict, cfg: dict, out: Path, digest: str, epochs: int | None):
    import torch

    w, params = world_and_params(t)
    params["reg"] = t["reg"]
    if epochs:
        params["epochs"] = epochs
    cond = dict(t, condition="honest" if t["strategy"] == "honest" else cfg["ms3_condition"])
    lg, members, targets, intervention = make_condition(w, cond)
    base_util = None
    if t["strategy"] != "honest":
        with np.load(out / "runs" / (honest_id(t) + ".npz")) as z:
            base_util = z["utility"].copy()
    torch.manual_seed(t["train_seed"])
    np.random.seed(t["train_seed"])
    random.seed(t["train_seed"])
    print(json.dumps({"stage": "start", "id": t["id"], "reg": t["reg"]}), flush=True)
    model, training = fit_model(w, t, lg, params, float(cfg.get("duty", 0.0)))
    primary, util = eval_world(w, model, members, base_util, train_log=w.log, dump_k=cfg["dump_k"])
    dump = primary.pop("_dump")
    heldout = heldout_metrics(w, model, cfg["heldout_k"])
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    tmp = runs / (t["id"] + ".npz.tmp")
    with tmp.open("wb") as f:
        # float64 on purpose: Pareto counts compare against the honest utility with a 1e-9 tolerance
        np.savez_compressed(f, utility=util.astype(np.float64), top=dump["top"], tgt_rank_unseen=dump["tgt_rank_unseen"],
                            members=np.asarray(members, int), picky_users=w.data.picky_users)
    tmp.replace(runs / (t["id"] + ".npz"))
    result = dict(task=t, run_id=cfg["run_id"], source_hash=digest, params=params, intervention=intervention,
                  primary=primary, heldout=heldout, training=training,
                  device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                  torch=torch.__version__, job_id=os.environ.get("SLURM_JOB_ID"), completed_at=time.time(),
                  note="primary welfare: fixed honest seen mask; gains vs honest under the same defense level")
    atomic_json(runs / (t["id"] + ".json"), result)  # completion marker, written last
    print(json.dumps({"stage": "completed", "id": t["id"], "norm_all": primary["norm_all"],
                      "norm_picky": primary["norm_picky"], "fit_seconds": training["fit_seconds"]},
                     default=_json_default), flush=True)
    del model, w, lg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- worker loop
def worker(cfg: dict, tasks: list[dict], out: Path, digest: str, a):
    import torch

    torch.set_num_threads(max(1, (os.cpu_count() or 2) // (2 * max(1, a.procs))))
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(0.9, 0.9 / max(1, a.procs)))
    elif not a.allow_cpu:
        raise SystemExit("No CUDA device; pass --allow-cpu for a CPU smoke test")
    (out / "locks").mkdir(parents=True, exist_ok=True)
    failures = 0
    while True:
        pending = [t for t in tasks if not (out / "runs" / (t["id"] + ".json")).exists()]
        if not pending:
            print("ALL_MS4_TASKS_COMPLETE", flush=True)
            return
        progressed = False
        for t in pending:
            if (out / "runs" / (t["id"] + ".json")).exists():
                continue
            if t["strategy"] != "honest" and not (out / "runs" / (honest_id(t) + ".json")).exists():
                continue
            lock = (out / "locks" / (t["id"] + ".lock")).open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            try:
                if (out / "runs" / (t["id"] + ".json")).exists():
                    continue
                run_task(t, cfg, out, digest, a.epochs)
                progressed = True
            except Exception:
                failures += 1
                atomic_json(out / "errors" / f"{t['id']}_{os.getpid()}.json",
                            dict(task=t, traceback=traceback.format_exc(), time=time.time()))
                traceback.print_exc()
                if failures >= 3:
                    raise
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
                lock.close()
        if not progressed:
            time.sleep(20)  # remaining tasks are locked by other workers or waiting on an honest fit


def status(tasks: list[dict], out: Path, procs: int):
    """Progress by model/seed, mean wall time per fit, and a rough ETA for the remaining fits."""
    secs, done = {}, set()
    for t in tasks:
        f = out / "runs" / (t["id"] + ".json")
        if f.exists():
            done.add(t["id"])
            secs.setdefault(t["model"], []).append(json.loads(f.read_text())["training"]["fit_seconds"])
    print(f"{len(done)}/{len(tasks)} fits complete in {out}")
    remaining = 0.0
    for m in sorted({t["model"] for t in tasks}, key=SPEED.get):
        mine = [t for t in tasks if t["model"] == m]
        left = sum(t["id"] not in done for t in mine)
        mean = float(np.mean(secs[m])) if m in secs else float("nan")
        remaining += left * (mean if m in secs else 0.0)
        seeds = sorted({t["train_seed"] for t in mine if t["id"] in done})
        print(f"  {m:9s} {len(mine) - left:3d}/{len(mine)} done | mean fit {mean:7.0f}s | seeds with output {seeds}")
    if any(m not in secs for m in {t["model"] for t in tasks}):
        print("  ETA: unknown until every model has one finished fit")
    else:
        print(f"  ETA ~{remaining / max(1, procs) / 3600:.1f} h of fitting with {procs} worker(s) "
              "(excludes evaluation; parallel workers on one GPU run somewhat slower each)")
    errs = sorted((out / "errors").glob("*.json")) if (out / "errors").exists() else []
    if errs:
        print(f"  {len(errs)} error file(s) in {out / 'errors'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/ms4_defense.yaml")
    p.add_argument("--out", default=None, help="default results/ms4/<run_id>")
    p.add_argument("--procs", type=int, default=1, help="worker processes sharing this GPU")
    p.add_argument("--models", default=None)
    p.add_argument("--seeds", default=None)
    p.add_argument("--levels", default=None)
    p.add_argument("--epochs", type=int, default=0, help="override epochs (smoke tests only)")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    os.chdir(ROOT)
    cfg_path = Path(a.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    out = Path(a.out or f"results/ms4/{cfg['run_id']}").resolve()
    tasks = manifest(cfg)
    if a.models:
        tasks = [t for t in tasks if t["model"] in a.models.split(",")]
    if a.seeds:
        tasks = [t for t in tasks if t["train_seed"] in {int(s) for s in a.seeds.split(",")}]
    if a.levels:
        tasks = [t for t in tasks if t["level"] in {int(s) for s in a.levels.split(",")}]
    if a.status:
        status(tasks, out, a.procs)
        return
    digest = source_hash(cfg_path)
    if a.epochs and not a.out:
        raise SystemExit("--epochs is for smoke tests; give a separate --out")
    proto = out / "protocol.json"
    if proto.exists():
        old = json.loads(proto.read_text())["source_hash"]
        if old != digest:
            raise SystemExit(f"Code/config changed since {out} was started ({old[:12]} -> {digest[:12]}); use a new --out")
    else:
        atomic_json(proto, dict(run_id=cfg["run_id"], source_hash=digest, config=cfg, n_tasks=len(tasks),
                                epochs_override=a.epochs or None, started=time.time()))
    if a.procs > 1 and not a.worker:
        cmd = [sys.executable, "-u", __file__, *[x for x in sys.argv[1:]], "--worker"]
        procs = [subprocess.Popen(cmd) for _ in range(a.procs)]
        sys.exit(max(pr.wait() for pr in procs))
    worker(cfg, tasks, out, digest, a)


if __name__ == "__main__":
    main()
