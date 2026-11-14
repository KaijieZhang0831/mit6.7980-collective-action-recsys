"""MS2 runner: learned recommenders under collective uprating.

Phases (run in this order; each is resumable and appends JSONL records):
  tune    per (dataset, model): small hyper-parameter grid on a held-out split
          (seed 0), early stopping on val NDCG@20 -> results/ms2/<ds>/tuned.json
  sanity  tuned models, 3 seeds, held-out Recall@20 / NDCG@20 (+ popularity baseline)
  noise   honest full-data runs with two training seeds -> run-to-run noise floor
  grid    honest + every (composition, alpha, n_fake) collective, per (model, seed)

Usage:
  python experiments/ms2_run.py --config configs/ms2_synthetic.yaml --phase all --workers 4
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import logging
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


# ============================================================== worker-side
def _init_worker(mem_fraction: float, threads: int, throttle_s: float = 0.0, duty: float = 0.0):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["CAREC_THROTTLE_S"] = str(throttle_s)
    os.environ["CAREC_DUTY"] = str(duty)
    import torch
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(mem_fraction, 0)


_WORLD_CACHE: dict = {}


def get_world(ds_name: str, ds_cfg: dict, seed: int):
    key = (ds_name, seed)
    if key not in _WORLD_CACHE:
        if ds_cfg["type"] == "synthetic":
            from carec.worlds import synthetic_world
            _WORLD_CACHE[key] = synthetic_world(ds_cfg, seed)
        elif ds_cfg["type"] == "kuairec":
            from carec.data.kuairec import kuairec_world
            _WORLD_CACHE[key] = kuairec_world(ds_cfg, seed)
        else:
            raise ValueError(ds_cfg["type"])
        if len(_WORLD_CACHE) > 4:
            _WORLD_CACHE.pop(next(iter(_WORLD_CACHE)))
    return _WORLD_CACHE[key]


def make_model(name: str, params: dict, world, train_seed: int):
    from carec.recommenders.neural import MODELS, TrainConfig, TwoTower
    from carec.worlds import SVDOnLog
    if name == "svd":
        if "svd_rank" in params:  # real data: tau set so the honest learner keeps `svd_rank` directions
            from carec.worlds import svd_tau_for_rank
            return SVDOnLog(svd_tau_for_rank(world.svd_spectrum, int(params["svd_rank"])), world.K)
        return SVDOnLog(world.svd_tau * params.get("tau_scale", 1.0), world.K)
    if name == "pop":
        return PopModel()
    kw = {k: v for k, v in params.items() if k in TrainConfig.__dataclass_fields__}
    kw.setdefault("throttle_s", float(os.environ.get("CAREC_THROTTLE_S", 0.0)))
    cfg = TrainConfig(**kw, seed=train_seed)
    if name == "twotower":
        return TwoTower(cfg, world.item_feats, world.n_item_feats)
    from carec.recommenders.batched import BATCHED_MODELS, SingleBatched
    if name in BATCHED_MODELS:
        return SingleBatched(name, cfg)
    return MODELS[name](cfg)


def make_train_config(params: dict, train_seed: int):
    from carec.recommenders.neural import TrainConfig
    kw = {k: v for k, v in params.items() if k in TrainConfig.__dataclass_fields__}
    kw.setdefault("throttle_s", float(os.environ.get("CAREC_THROTTLE_S", 0.0)))
    return TrainConfig(**kw, seed=train_seed)


class PopModel:
    """Most-popular reference (same scores for every user)."""
    name = "pop"

    def fit(self, log, val_fn=None):
        self.pop = np.bincount(log.items, minlength=log.n_items).astype(float)
        self.n_users = log.n_users
        self.history_ = [val_fn(self)] if val_fn else []
        self.fit_seconds_ = 0.0
        return self

    def scores(self):
        return np.broadcast_to(self.pop, (self.n_users, len(self.pop)))

    def describe(self):
        return {"model": "pop"}


def _describe(model):
    d = model.describe() if hasattr(model, "describe") else {}
    return {k: v for k, v in d.items() if k != "extra"}


def eval_world_topk(world, S: np.ndarray, members_eval: np.ndarray, base_util, train_log, dump_k: int = 0):
    """Real-data welfare: top-k recommendations excluding items the user already
    interacted with in this run's training log; utility = DCG of true preferences
    over the k recommended items / ideal DCG over unseen items (in [0, 1]).
    dump_k > 0: also return (under rep["_dump"]) the top-dump_k unseen lists, the target's
    unseen rank/score and the per-user utility, so later metrics need no retraining."""
    import torch
    data, k = world.data, world.welfare_topk
    m, n = S.shape
    # seen mask in eval space
    pos_u = {u: j for j, u in enumerate(world.eval_users)}
    pos_i = {i: j for j, i in enumerate(world.eval_items)}
    sel = np.isin(train_log.users, world.eval_users) & np.isin(train_log.items, world.eval_items)
    su = np.fromiter((pos_u[u] for u in train_log.users[sel]), int, sel.sum())
    si = np.fromiter((pos_i[i] for i in train_log.items[sel]), int, sel.sum())
    St = torch.as_tensor(S, dtype=torch.float32).clone()
    St[torch.as_tensor(su), torch.as_tensor(si)] = -torch.inf
    top_all = torch.topk(St, max(k, dump_k), dim=1).indices.numpy()
    top = top_all[:, :k]
    R = data.R
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (R[np.arange(m)[:, None], top] * disc).sum(1)
    Rm = torch.as_tensor(R, dtype=torch.float32).clone()
    Rm[torch.as_tensor(su), torch.as_tensor(si)] = -torch.inf
    ideal_top = torch.topk(Rm, k, dim=1)
    idcg = (np.maximum(ideal_top.values.numpy(), 0) * disc).sum(1)
    util = np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)
    fav = ideal_top.indices.numpy()[:, 0]
    hit = (top == fav[:, None]).any(1)
    t = data.target_item
    has_t = (top == t).any(1)
    groups = dict(data.groups())
    groups["all"] = np.arange(m)
    groups["collective"] = np.asarray(members_eval, int)
    nonmem = np.setdiff1d(data.maj_users, members_eval)
    groups["majority_noncollective"] = nonmem
    rep = {}
    for g, idx in groups.items():
        rep[f"sw_{g}"] = float(util[idx].sum()) if len(idx) else 0.0
        rep[f"norm_{g}"] = float(util[idx].mean()) if len(idx) else float("nan")
        rep[f"hit_{g}"] = float(hit[idx].mean()) if len(idx) else float("nan")
        rep[f"tgt_top{k}_{g}"] = float(has_t[idx].mean()) if len(idx) else float("nan")
    rep["frac_rec_target"] = float(has_t.mean())
    # aliases used by the synthetic analysis
    rep["tgt_top10_picky"] = rep[f"tgt_top{k}_picky"]
    rep["tgt_top1_picky"] = float((top[data.picky_users, 0] == t).mean()) if len(data.picky_users) else float("nan")
    if base_util is not None:
        tol = 1e-9
        worse, better = util < base_util - tol, util > base_util + tol
        rep.update({
            "n_worse": int(worse.sum()), "n_better": int(better.sum()),
            "n_worse_majority_noncoll": int(worse[nonmem].sum()),
            "n_worse_collective": int(worse[np.asarray(members_eval, int)].sum()) if len(members_eval) else 0,
            "n_worse_other_minority": int(worse[data.min_users].sum()) if len(data.min_users) else 0,
            "n_better_picky": int(better[data.picky_users].sum()),
            "sw_gain": float(util.sum() - base_util.sum()),
            "h_norm_majority_noncollective": float(base_util[nonmem].mean()) if len(nonmem) else float("nan"),
            "h_norm_collective": float(base_util[np.asarray(members_eval, int)].mean()) if len(members_eval) else float("nan"),
        })
    if dump_k:
        st_t = St[:, t]
        unseen = torch.isfinite(st_t)
        rank = torch.where(unseen, (St > st_t[:, None]).sum(1), torch.full_like(unseen, -1, dtype=torch.long))
        rep["_dump"] = {"top": top_all[:, :dump_k].astype(np.int16), "tgt_rank_unseen": rank.numpy().astype(np.int32),
                        "tgt_score": S[:, t].astype(np.float32), "util": util.astype(np.float32),
                        "ideal_top": ideal_top.indices.numpy().astype(np.int16)}
    return rep, util


def eval_world(world, model, members_eval: np.ndarray, base_util: np.ndarray | None, train_log=None, dump_k: int = 0):
    """Welfare on true preferences for eval users x eval items."""
    from carec.evaluation import target_in_topk
    from carec.welfare import user_utilities, welfare_report
    S_full = model.scores()
    S = S_full[np.ix_(world.eval_users, world.eval_items)] if (len(world.eval_users) != S_full.shape[0]
                                                               or len(world.eval_items) != S_full.shape[1]) else S_full
    S = np.asarray(S)
    if getattr(world, "welfare_topk", None):
        rep, util = eval_world_topk(world, S, members_eval, base_util, train_log if train_log is not None else world.log,
                                    dump_k=dump_k)
        if dump_k:  # raw (seen not masked) rank of the target among all log items, for every log user
            Sf = np.asarray(S_full)
            tl = world.target_item_log
            rep["_dump"]["tgt_rank_raw_all_log_users"] = (Sf > Sf[:, tl][:, None]).sum(1).astype(np.int32)
        return rep, util
    data = world.data
    recs = np.argmax(S, axis=1)
    rep = welfare_report(data, recs, collective=members_eval)
    t = data.target_item
    nonmem = np.setdiff1d(data.maj_users, members_eval)
    rep.update({
        "tgt_top10_picky": target_in_topk(S, data.picky_users, t, 10),
        "tgt_top10_majority_noncoll": target_in_topk(S, nonmem, t, 10),
        "tgt_top10_collective": target_in_topk(S, np.asarray(members_eval, int), t, 10),
        "tgt_top10_other_minority": target_in_topk(S, data.min_users, t, 10),
        "tgt_top1_picky": float((recs[data.picky_users] == t).mean()) if len(data.picky_users) else float("nan"),
    })
    util = user_utilities(data.R, recs)
    if base_util is not None:
        tol = 1e-9
        worse, better = util < base_util - tol, util > base_util + tol
        rep.update({
            "n_worse": int(worse.sum()), "n_better": int(better.sum()),
            "n_worse_majority_noncoll": int(worse[nonmem].sum()),
            "n_worse_collective": int(worse[np.asarray(members_eval, int)].sum()) if len(members_eval) else 0,
            "n_worse_other_minority": int(worse[data.min_users].sum()),
            "n_better_picky": int(better[data.picky_users].sum()),
            "sw_gain": float(util.sum() - base_util.sum()),
        })
        best = data.R.max(axis=1)
        bn = np.divide(base_util, best, out=np.zeros_like(base_util), where=best > 0)
        mem = np.asarray(members_eval, int)
        rep["h_norm_majority_noncollective"] = float(bn[nonmem].mean()) if len(nonmem) else float("nan")
        rep["h_norm_collective"] = float(bn[mem].mean()) if len(mem) else float("nan")
    return rep, util


def _logger(path: Path) -> logging.Logger:
    lg = logging.getLogger(str(path))
    if not lg.handlers:
        path.parent.mkdir(parents=True, exist_ok=True)
        h = logging.FileHandler(path, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        lg.addHandler(h)
        lg.setLevel(logging.INFO)
    return lg


def _done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.add(json.loads(line)["run_id"])
        except Exception:
            pass
    return out


def _append(path: Path, rec: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=_json_default) + "\n")


def _save_dump(out_dir: Path, model_name: str, seed: int, run_id: str, rep: dict, members_eval) -> str | None:
    """Pop rep["_dump"] and write it (plus collective members, eval-user index space) to
    <out_dir>/dumps/<model>_s<seed>/<run_id with | -> __>.npz. Returns the relative path."""
    d = rep.pop("_dump", None)
    if d is None:
        return None
    p = out_dir / "dumps" / f"{model_name}_s{seed}" / (run_id.replace("|", "__") + ".npz")
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, members=np.asarray(members_eval, np.int32), **d)
    return str(p.relative_to(out_dir)).replace("\\", "/")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def task_tune(args):
    ds_name, ds_cfg, model_name, params, out_dir = args
    from carec.evaluation import recall_ndcg
    from carec.interactions import holdout_split, last_split
    world = get_world(ds_name, ds_cfg, 0)
    # val_split "last" (temporal leave-last-out) for sequential models on drifting real logs
    train, test = last_split(world.log) if params.get("val_split") == "last" else holdout_split(world.log, 0.2, 0)
    tc = train.counts()
    model = make_model(model_name, params, world, 0)
    t0 = time.time()
    model.fit(train, val_fn=lambda m: recall_ndcg(np.asarray(m.scores()), tc, test, 20))
    hist = model.history_
    evals = [h for h in hist if "ndcg@20" in h]
    best = max(evals, key=lambda h: h["ndcg@20"]) if evals else {}
    return {"run_id": f"tune|{ds_name}|{model_name}|{json.dumps(params, sort_keys=True)}", "phase": "tune",
            "dataset": ds_name, "model": model_name, "params": params, "describe": _describe(model),
            "best_epoch": best.get("epoch"), "best_ndcg@20": best.get("ndcg@20"), "best_recall@20": best.get("recall@20"),
            "history": hist, "seconds": round(time.time() - t0, 2), "n_train_events": train.n_events}


def task_sanity(args):
    ds_name, ds_cfg, model_name, params, seed = args
    from carec.evaluation import recall_ndcg
    from carec.interactions import holdout_split
    world = get_world(ds_name, ds_cfg, seed)
    train, test = holdout_split(world.log, 0.2, seed)
    model = make_model(model_name, params, world, seed)
    t0 = time.time()
    model.fit(train)
    m = recall_ndcg(np.asarray(model.scores()), train.counts(), test, 20)
    m10 = recall_ndcg(np.asarray(model.scores()), train.counts(), test, 10)
    extra = {}
    if ds_cfg.get("sanity_last"):  # also temporal leave-last-out (every model, same params)
        from carec.interactions import last_split
        tr2, te2 = last_split(world.log)
        m2 = make_model(model_name, params, world, seed)
        m2.fit(tr2)
        sc = np.asarray(m2.scores())
        for k in (10, 20):
            extra.update({f"last_{a}": b for a, b in recall_ndcg(sc, tr2.counts(), te2, k).items()})
    return {"run_id": f"sanity|{ds_name}|{model_name}|s{seed}", "phase": "sanity", "dataset": ds_name,
            "model": model_name, "seed": seed, "params": params, "describe": _describe(model), **m, **m10, **extra,
            "history": model.history_, "seconds": round(time.time() - t0, 2)}


def task_noise(args):
    ds_name, ds_cfg, model_name, params, seed = args
    world = get_world(ds_name, ds_cfg, seed)
    recs = []
    for ts in (seed, seed + 1000):
        model = make_model(model_name, params, world, ts)
        model.fit(world.log)
        rep, util = eval_world(world, model, np.array([], int), None)
        recs.append((rep, util))
    (r0, u0), (r1, u1) = recs
    maj = world.data.maj_users
    return {"run_id": f"noise|{ds_name}|{model_name}|s{seed}", "phase": "noise", "dataset": ds_name, "model": model_name,
            "seed": seed, "params": params, "rep_a": r0, "rep_b": r1,
            "abs_diff_norm_majority": abs(r0["norm_majority"] - r1["norm_majority"]),
            "abs_diff_hit_picky": abs(r0["hit_picky"] - r1["hit_picky"]),
            "frac_users_util_changed": float((np.abs(u0 - u1) > 1e-9).mean()),
            "frac_majority_util_changed": float((np.abs(u0[maj] - u1[maj]) > 1e-9).mean())}


def task_grid(args):
    """All collective configurations for one (dataset, model, seed); resumable."""
    ds_name, ds_cfg, model_name, params, seed, grid, out_dir = args
    from carec.interactions import add_collective_events
    from carec.intervention import select_collective
    out_dir = Path(out_dir)
    path = out_dir / "runs" / f"{model_name}_s{seed}.jsonl"
    lg = _logger(out_dir / "logs" / f"{model_name}_s{seed}.log")
    done = _done_ids(path)
    world = get_world(ds_name, ds_cfg, seed)
    data = world.data
    position = grid.get("position", "random")
    rid = lambda c, a, n: f"{ds_name}|{model_name}|s{seed}|{c}|a{a}|n{n}|{position}"  # noqa: E731

    from carec.recommenders.batched import BATCHED_MODELS
    dump_k = int(grid.get("dump_topk", 0))  # >0: per-run npz dumps under <out_dir>/dumps (see _save_dump)
    if model_name in BATCHED_MODELS:
        return _task_grid_batched(ds_name, model_name, params, seed, grid, world, path, lg, done, rid, position)
    t0 = time.time()
    model = make_model(model_name, params, world, seed)
    model.fit(world.log)
    hid = rid("honest", 0.0, 0)
    base_rep, base_util = eval_world(world, model, np.array([], int), None, dump_k=dump_k if hid not in done else 0)
    if hid not in done:
        dp = _save_dump(out_dir, model_name, seed, hid, base_rep, [])
        _append(path, {"run_id": hid, "phase": "grid", "dataset": ds_name, "model": model_name, "seed": seed,
                       "composition": "honest", "alpha": 0.0, "n_fake": 0, "position": position, "params": params,
                       "describe": _describe(model), "n_events": world.log.n_events, "n_fake_events": 0,
                       "history": model.history_, "fit_seconds": round(model.fit_seconds_, 2),
                       **({"dump": dp} if dp else {}), **base_rep})
    lg.info(f"honest done {time.time() - t0:.1f}s hit_picky={base_rep['hit_picky']:.3f} norm_maj={base_rep['norm_majority']:.3f}")
    n_new = 0
    for comp, alpha, n_fake in itertools.product(grid["compositions"], grid["alphas"], grid["n_fake"]):
        r = rid(comp, alpha, n_fake)
        if r in done:
            continue
        members = select_collective(data, alpha, comp, seed)
        log = add_collective_events(world.log, world.eval_users[members], world.target_item_log, n_fake, seed, position)
        t1 = time.time()
        m = make_model(model_name, params, world, seed)
        m.fit(log)
        rep, _ = eval_world(world, m, members, base_util, train_log=log, dump_k=dump_k)
        dp = _save_dump(out_dir, model_name, seed, r, rep, members)
        if dp:
            rep["dump"] = dp
        rec = {"run_id": r, "phase": "grid", "dataset": ds_name, "model": model_name, "seed": seed,
               "composition": comp, "alpha": alpha, "n_fake": n_fake, "eta": n_fake / world.K, "position": position,
               "params": params, "n_events": log.n_events, "n_fake_events": int(log.is_fake.sum()),
               "history": m.history_, "fit_seconds": round(m.fit_seconds_, 2), "wall_seconds": round(time.time() - t1, 2),
               **{f"honest_{k}": v for k, v in base_rep.items() if k.startswith(("hit_", "norm_", "sw_", "tgt_"))}, **rep}
        _append(path, rec)
        n_new += 1
        lg.info(f"{comp} a={alpha} n={n_fake} |C|={len(members)} hit_picky={rep['hit_picky']:.3f} "
                f"norm_maj={rep['norm_majority']:.3f} n_worse={rep['n_worse']} {time.time() - t1:.1f}s")
    return {"group": f"{ds_name}|{model_name}|s{seed}", "new_runs": n_new, "seconds": round(time.time() - t0, 1)}


def _task_grid_batched(ds_name, model_name, params, seed, grid, world, path, lg, done, rid, position):
    """Same records as the unbatched path; configs trained K at a time (see carec.recommenders.batched)."""
    from carec.interactions import add_collective_events
    from carec.intervention import select_collective
    from carec.recommenders.batched import BatchedTrainer, BatchedView, honest_budget
    data = world.data
    out_dir = path.parent.parent
    dump_k = int(grid.get("dump_topk", 0))
    cfg = make_train_config(params, seed)
    bk = grid.get("batch_K", 16)
    K = int(bk.get(model_name, 16)) if isinstance(bk, dict) else int(bk)
    n_hon = honest_budget(model_name, world.log, cfg.maxlen)
    combos = [c for c in itertools.product(grid["compositions"], grid["alphas"], grid["n_fake"]) if rid(*c) not in done]
    hid = rid("honest", 0.0, 0)
    t0 = time.time()
    # the honest model is always retrained (per-user baseline); it rides in the first chunk
    todo = [("honest", 0.0, 0)] + combos
    base_rep = base_util = None
    n_new = 0
    n_chunks = math.ceil(len(todo) / K)
    for c0 in range(0, len(todo), K):
        chunk = todo[c0 : c0 + K]
        members_l, logs = [], []
        for comp, alpha, n_fake in chunk:
            if comp == "honest":
                members_l.append(np.array([], int))
                logs.append(world.log)
            else:
                mem = select_collective(data, alpha, comp, seed)
                members_l.append(mem)
                logs.append(add_collective_events(world.log, world.eval_users[mem], world.target_item_log, n_fake, seed, position))
        t1 = time.time()
        tr = BatchedTrainer(model_name, cfg, logs, n_hon).fit()
        wall = time.time() - t1
        for k, ((comp, alpha, n_fake), mem, log) in enumerate(zip(chunk, members_l, logs)):
            view = BatchedView(tr, k)
            if comp == "honest":
                base_rep, base_util = eval_world(world, view, np.array([], int), None, dump_k=dump_k if hid not in done else 0)
                if hid not in done:
                    dp = _save_dump(out_dir, model_name, seed, hid, base_rep, [])
                    _append(path, {"run_id": hid, "phase": "grid", "dataset": ds_name, "model": model_name, "seed": seed,
                                   "composition": "honest", "alpha": 0.0, "n_fake": 0, "position": position, "params": params,
                                   "describe": view.describe(), "n_events": log.n_events, "n_fake_events": 0,
                                   "history": view.history_, "fit_seconds": round(view.fit_seconds_, 2),
                                   "batch_wall_seconds": round(wall, 2), **({"dump": dp} if dp else {}), **base_rep})
                lg.info(f"honest done (batched K={len(chunk)}) {wall:.1f}s hit_picky={base_rep['hit_picky']:.3f} "
                        f"norm_maj={base_rep['norm_majority']:.3f}")
                continue
            rep, _ = eval_world(world, view, mem, base_util, train_log=log, dump_k=dump_k)
            dp = _save_dump(out_dir, model_name, seed, rid(comp, alpha, n_fake), rep, mem)
            if dp:
                rep["dump"] = dp
            _append(path, {"run_id": rid(comp, alpha, n_fake), "phase": "grid", "dataset": ds_name, "model": model_name,
                           "seed": seed, "composition": comp, "alpha": alpha, "n_fake": n_fake, "eta": n_fake / world.K,
                           "position": position, "params": params, "describe": view.describe(), "n_events": log.n_events,
                           "n_fake_events": int(log.is_fake.sum()), "history": view.history_,
                           "fit_seconds": round(view.fit_seconds_, 2), "batch_wall_seconds": round(wall, 2),
                           **{f"honest_{kk}": v for kk, v in base_rep.items() if kk.startswith(("hit_", "norm_", "sw_", "tgt_"))},
                           **rep})
            n_new += 1
            lg.info(f"{comp} a={alpha} n={n_fake} |C|={len(mem)} hit_picky={rep['hit_picky']:.3f} "
                    f"norm_maj={rep['norm_majority']:.3f} n_worse={rep['n_worse']}")
        lg.info(f"chunk {c0 // K + 1}/{n_chunks} K={len(chunk)} wall {wall:.1f}s busy {tr.busy_seconds_:.1f}s duty={tr.duty_}")
        # free this chunk's K cached score matrices now (KuaiRec: K x 7176 x 10728 float32 ~ 3.7-4.9 GB per chunk).
        # The trainer sits in reference cycles, so without an explicit collect old chunks piled up until the
        # SASRec worker hit 72 GB of commit and was killed (11-11 14:59).
        tr.drop_cache()
        del tr, view
        gc.collect()
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    return {"group": f"{ds_name}|{model_name}|s{seed}", "new_runs": n_new, "seconds": round(time.time() - t0, 1)}


# ============================================================== main-side
def gpu_monitor(path: Path, stop: threading.Event, every: float = 30.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write("time,util_gpu_pct,mem_used_mib,mem_total_mib,power_w\n")
        while not stop.is_set():
            try:
                q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "," + q.stdout.strip().replace(" ", "") + "\n")
                f.flush()
            except Exception as e:  # noqa: BLE001
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},error,{e},,\n")
            stop.wait(every)


def run_pool(fn, tasks, workers, cfg, on_result):
    mem = cfg.get("gpu_mem_fraction_total", 0.7) / max(workers, 1)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(mem, cfg.get("threads_per_worker", 2), cfg.get("throttle_s", 0.0), cfg.get("duty", 0.0))) as ex:
        futs = {ex.submit(fn, t): t for t in tasks}
        for f in as_completed(futs):
            on_result(f.result())


def tuned_params(out: Path, ds: str, model: str, cfg: dict) -> dict:
    base = dict(cfg["models"][model].get("base", {}))
    p = out / ds / "tuned.json"
    if p.exists():
        t = json.loads(p.read_text(encoding="utf-8"))
        base.update(t.get(model, {}))
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", default="all", choices=["tune", "sanity", "noise", "grid", "all"])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--datasets", nargs="*")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = ROOT / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    workers = args.workers or cfg.get("workers", 4)
    models = args.models or list(cfg["models"])
    dsets = args.datasets or list(cfg["datasets"])
    main_log = _logger(out / "logs" / "main.log")
    stop = threading.Event()
    threading.Thread(target=gpu_monitor, args=(out / "gpu_usage.csv", stop), daemon=True).start()
    phases = ["tune", "sanity", "noise", "grid"] if args.phase == "all" else [args.phase]
    try:
        for phase in phases:
            t0 = time.time()
            main_log.info(f"=== phase {phase} start models={models} datasets={dsets} workers={workers}")
            print(f"[{time.strftime('%H:%M:%S')}] phase {phase}", flush=True)
            if phase == "tune":
                for ds in dsets:
                    path = out / ds / "tune.jsonl"
                    done = _done_ids(path)
                    tasks = []
                    for mname in models:
                        mc = cfg["models"][mname]
                        grid = mc.get("tune", {})
                        keys = list(grid)
                        for combo in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
                            p = {**mc.get("base", {}), **dict(zip(keys, combo))}
                            if mname not in ("svd", "pop"):
                                p.update(epochs=mc.get("tune_max_epochs", 100), patience=mc.get("tune_patience", 4),
                                         eval_every=mc.get("tune_eval_every", 5))
                            rid = f"tune|{ds}|{mname}|{json.dumps(p, sort_keys=True)}"
                            if rid not in done:
                                tasks.append((ds, cfg["datasets"][ds], mname, p, str(out / ds)))

                    def save(rec, path=path):
                        _append(path, rec)
                        main_log.info(f"tune {rec['dataset']} {rec['model']} {rec['params']} -> ndcg {rec['best_ndcg@20']} "
                                      f"epoch {rec['best_epoch']} ({rec['seconds']}s)")
                    run_pool(task_tune, tasks, workers, cfg, save)
                    # select best per model
                    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
                    best = {}
                    for mname in models:
                        rs = [r for r in recs if r["model"] == mname and r["best_ndcg@20"] is not None]
                        if not rs:
                            continue
                        b = max(rs, key=lambda r: r["best_ndcg@20"])
                        p = {k: v for k, v in b["params"].items() if k not in ("patience", "eval_every")}
                        if mname not in ("svd", "pop"):
                            p["epochs"] = int(b["best_epoch"])
                        best[mname] = {**p, "_val_ndcg@20": b["best_ndcg@20"], "_val_recall@20": b["best_recall@20"]}
                    tp = out / ds / "tuned.json"
                    old = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else {}
                    old.update(best)
                    tp.write_text(json.dumps(old, indent=2), encoding="utf-8")
                    main_log.info(f"tuned {ds}: {json.dumps(best)}")
            elif phase in ("sanity", "noise"):
                fn = task_sanity if phase == "sanity" else task_noise
                for ds in dsets:
                    path = out / ds / f"{phase}.jsonl"
                    done = _done_ids(path)
                    mlist = models + (["pop"] if phase == "sanity" else [])
                    tasks = []
                    for mname in mlist:
                        p = {k: v for k, v in tuned_params(out, ds, mname, cfg).items() if not k.startswith("_")} if mname != "pop" else {}
                        for s in cfg["seeds"]:
                            if f"{phase}|{ds}|{mname}|s{s}" not in done:
                                tasks.append((ds, cfg["datasets"][ds], mname, p, s))

                    def save(rec, path=path, phase=phase):
                        _append(path, rec)
                        main_log.info(f"{phase} {rec['dataset']} {rec['model']} s{rec['seed']} "
                                      + (f"ndcg@20={rec['ndcg@20']:.4f} recall@20={rec['recall@20']:.4f}" if phase == "sanity"
                                         else f"|d norm_maj|={rec['abs_diff_norm_majority']:.4f} changed={rec['frac_users_util_changed']:.3f}"))
                    run_pool(fn, tasks, workers, cfg, save)
            elif phase == "grid":
                tasks = []
                for ds in dsets:
                    for mname in models:
                        p = {k: v for k, v in tuned_params(out, ds, mname, cfg).items() if not k.startswith("_")}
                        for s in cfg["seeds"]:
                            tasks.append((ds, cfg["datasets"][ds], mname, p, s, cfg["grid"], str(out / ds)))
                # slowest models first so the pool drains evenly
                order = {m: i for i, m in enumerate(cfg.get("grid_order", models))}
                tasks.sort(key=lambda t: order.get(t[2], 99))

                def save(rec):
                    main_log.info(f"grid group {rec['group']} +{rec['new_runs']} runs in {rec['seconds']}s")
                    print(f"[{time.strftime('%H:%M:%S')}] {rec['group']} +{rec['new_runs']} ({rec['seconds']}s)", flush=True)
                run_pool(task_grid, tasks, workers, cfg, save)
            main_log.info(f"=== phase {phase} done in {time.time() - t0:.0f}s")
            print(f"[{time.strftime('%H:%M:%S')}] phase {phase} done in {time.time() - t0:.0f}s", flush=True)
    finally:
        stop.set()


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    main()
