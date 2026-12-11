"""Final: two-tower structure probe on KuaiRec. Which part of the two-tower model makes its response to the
collective differ from MF / LightGCN / SASRec?

Design: configs/final_twotower_probe.yaml. Each arm changes one piece of the tuned two-tower (logQ strength,
temperature, output normalization, weight decay, user-id embedding, negative sampling, item features).
Data, collective selection, fixed training budget (honest-log steps per epoch) and welfare evaluation are the
final_defense / MS4 path unchanged. Each fit also records where the target sits in the embedding space
(`mech` in the run json): its score for the niche group, the collective and bystanders, the 10th-best score
the niche group sees, its alignment with the popularity direction, and the logQ term it got in training.

Work is split into groups (target, seed, arm) = honest fit + one fit per alpha, assigned round-robin to
(shard, worker). Each fit writes runs/<id>.npz then runs/<id>.json (completion marker).

Usage:
  python experiments/final_twotower_probe.py --shard 3 --nshards 12 --procs 4
  python experiments/final_twotower_probe.py --status
  python experiments/final_twotower_probe.py --smoke          # a few 20-step fits on CPU, separate folder
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np
import yaml

try:  # ms4_run imports fcntl (cluster file locks); not used on this path, absent on Windows
    import fcntl  # noqa: F401
except ImportError:
    sys.modules["fcntl"] = types.ModuleType("fcntl")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ms2_run import _json_default, eval_world, make_train_config  # noqa: E402
from ms3_suite import atomic_json, make_condition, world_and_params  # noqa: E402
from ms4_run import heldout_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROBE_KEYS = {"logq_beta", "normalize", "negatives", "item_features"}  # not TrainConfig fields


# ---------------------------------------------------------------- model
def probe_class():
    import torch
    import torch.nn.functional as F

    from carec.recommenders.batched import _Sampler
    from carec.recommenders.neural import TwoTower

    class ProbeTwoTower(TwoTower):
        """Tuned two-tower with one piece switchable. Same fixed step budget as ms4_run.fit_model."""

        def __init__(self, cfg, item_feats, n_item_feats, probe: dict, n_steps_epoch: int, max_steps: int = 0):
            super().__init__(cfg, item_feats, n_item_feats)
            self.beta = float(probe.get("logq_beta", 1.0))
            self.normalize = bool(probe.get("normalize", True))
            self.negatives = probe.get("negatives", "inbatch")
            self.n_steps_epoch, self.max_steps, self.steps_ = n_steps_epoch, max_steps, 0

        def _norm(self, x):
            return F.normalize(x, dim=-1) if self.normalize else x

        def _user_vec(self, u, hist_sum, exclude_items=None):
            h, cnt = hist_sum[u], self.h_len[u]
            if exclude_items is not None:
                h, cnt = h - self.net.Hist(exclude_items), cnt - 1
            h = h / cnt.clamp(min=1).unsqueeze(-1)
            x = torch.cat([self.net.Uid(u), h], -1) if self.net.use_uid else h
            return self._norm(self.net.ut(x))

        def _item_raw(self, i):
            x = self.net.Iid(i)
            if self.net.Ifeat is not None:
                x = torch.cat([x, self.net.Ifeat(self.f_idx, self.f_off)[i]], -1)
            return self.net.it(x)

        def _item_vec(self, i):
            return self._norm(self._item_raw(i))

        def _epoch(self, rng):
            cfg = self.cfg
            if not hasattr(self, "sampler"):
                self.sampler = _Sampler(self.log.n_events, cfg.batch_size, cfg.seed)
                self.gen = torch.Generator(device=self.dev).manual_seed(cfg.seed + 70_000)
            losses = []
            for _ in range(self.n_steps_epoch):
                if self.max_steps and self.steps_ >= self.max_steps:
                    break
                idx = self.sampler.next()
                u = torch.as_tensor(self.log.users[idx], device=self.dev)
                i = torch.as_tensor(self.log.items[idx], device=self.dev)
                uv = self._user_vec(u, self._hist_sum(), exclude_items=i)
                iv = self._item_vec(i)
                ar = torch.arange(len(i), device=self.dev)
                if self.negatives == "uniform":  # positive vs uniformly sampled items; logQ is a constant here
                    neg = torch.randint(self.log.n_items, (cfg.batch_size,), device=self.dev, generator=self.gen)
                    nl = (uv @ self._item_vec(neg).T / cfg.temperature).masked_fill(neg[None, :] == i[:, None], -1e9)
                    logits = torch.cat([(uv * iv).sum(-1, keepdim=True) / cfg.temperature, nl], 1)
                    loss = F.cross_entropy(logits, torch.zeros_like(ar))
                else:
                    logits = uv @ iv.T / cfg.temperature
                    if cfg.logq and self.beta:
                        logits = logits - self.beta * self.logq[i].unsqueeze(0)
                    same = (i[:, None] == i[None, :]) & ~torch.eye(len(i), dtype=torch.bool, device=self.dev)
                    loss = F.cross_entropy(logits.masked_fill(same, -1e9), ar)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                self.steps_ += 1
                losses.append(float(loss.detach()))
            return float(np.mean(losses)) if losses else float("nan")

        @torch.no_grad()
        def vectors(self):
            """User vectors (all log users), item vectors and raw (pre-normalization) item norms."""
            hs = self._hist_sum()
            U = torch.cat([self._user_vec(torch.arange(s, min(s + 4096, self.log.n_users), device=self.dev), hs)
                           for s in range(0, self.log.n_users, 4096)])
            raw = self._item_raw(torch.arange(self.log.n_items, device=self.dev))
            return U.float().cpu().numpy(), self._norm(raw).float().cpu().numpy(), raw.norm(dim=-1).float().cpu().numpy()

    return ProbeTwoTower


def fit(w, t: dict, lg, params: dict, max_steps: int = 0):
    probe = {k: v for k, v in t["probe"].items() if k in PROBE_KEYS}
    cfg = make_train_config(dict(params, **{k: v for k, v in t["probe"].items() if k not in PROBE_KEYS}),
                            t["train_seed"])
    feats = probe.get("item_features", True)
    cls = probe_class()
    model = cls(cfg, w.item_feats if feats else None, w.n_item_feats if feats else 0, probe,
                math.ceil(w.log.n_events / cfg.batch_size), max_steps).fit(lg)
    return model, dict(steps=model.steps_, fit_seconds=model.fit_seconds_, history=model.history_,
                       config=dataclasses.asdict(cfg), probe=probe)


# ---------------------------------------------------------------- mechanism read-out
def mechanism(w, model, lg, members, dump, save: bool):
    """Where the target item sits relative to the niche group, the collective and bystanders."""
    data = w.data
    U, I, raw = model.vectors()
    Ue, Ie, rawe = U[w.eval_users], I[w.eval_items], raw[w.eval_items]
    t = int(data.target_item)
    S = Ue @ Ie.T
    niche = np.asarray(data.picky_users, int)
    mem = np.asarray(members, int)
    bys = np.setdiff1d(data.maj_users, mem)
    pop = np.bincount(w.log.items, minlength=w.log.n_items)[w.eval_items].astype(float)
    p = (pop[:, None] * Ie).sum(0) / pop.sum()          # popularity direction (view-weighted mean item vector)
    ph = p / max(np.linalg.norm(p), 1e-12)
    it = Ie[t]

    def cos(a, b):
        return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))

    top = dump["top"]
    thr10 = S[np.arange(len(S)), top[:, 9]]               # 10th-best unseen score (honest seen mask)
    rank = dump["tgt_rank_unseen"]
    out = {}
    for g, idx in (("niche", niche), ("collective", mem), ("bystander", bys)):
        if not len(idx):
            continue
        out[f"score_{g}"] = float(S[idx, t].mean())
        out[f"thr10_{g}"] = float(thr10[idx].mean())
        out[f"margin_{g}"] = float((S[idx, t] - thr10[idx]).mean())
        out[f"rank_med_{g}"] = float(np.median(rank[idx]))
        out[f"cos_target_mean_{g}"] = cos(it, Ue[idx].mean(0))
        out[f"userpop_{g}"] = float((Ue[idx] @ ph).mean())       # how much the group's users point at popularity
        out[f"score_popcomp_{g}"] = float((Ue[idx] @ ph).mean() * (it @ ph))
    honest_q = pop / pop.sum()
    lq = np.bincount(lg.items, minlength=lg.n_items)[w.eval_items].astype(float)
    out.update(
        target_pop_honest=float(pop[t]), target_pop_train=float(lq[t]),
        target_logq_train=float(np.log(max(lq[t] / lq.sum(), 1e-12))),
        target_logq_honest=float(np.log(max(honest_q[t], 1e-12))),
        target_cos_popdir=cos(it, p),
        target_rawnorm=float(rawe[t]), item_rawnorm_median=float(np.median(rawe)),
        target_rawnorm_pct=float((rawe < rawe[t]).mean()),
        user_norm_median=float(np.median(np.linalg.norm(Ue, axis=1))),
        corr_itempop_meanscore=float(np.corrcoef(np.log1p(pop), S.mean(0))[0, 1]),
    )
    vec = dict(U=Ue.astype(np.float16), I=Ie.astype(np.float16), raw=rawe.astype(np.float16)) if save else {}
    return out, vec


# ---------------------------------------------------------------- tasks
def groups(cfg: dict) -> list[list[dict]]:
    out = []
    for target in cfg["targets"]:
        for seed in cfg["train_seeds"]:
            for arm, probe in cfg["arms"].items():
                g = []
                for alpha in [0.0, *cfg["alphas"]]:
                    strat = "honest" if alpha == 0 else "act"
                    t = dict(dataset="kuairec", model="twotower", target_seed=target, train_seed=seed, arm=arm,
                             probe=probe, alpha=float(alpha), strategy=strat)
                    t["id"] = f"kuairec_tt_t{target}_s{seed}_{arm}_a{alpha:g}_{strat}"
                    g.append(t)
                out.append(g)
    out.sort(key=lambda g: (g[0]["train_seed"], g[0]["target_seed"], g[0]["arm"]))
    return out


def source_hash(cfg_path: Path) -> str:
    paths = [Path(__file__), ROOT / "experiments/ms4_run.py", ROOT / "experiments/ms3_suite.py",
             ROOT / "experiments/ms2_run.py", cfg_path, ROOT / "results/ms2/kuairec/tuned.json"]
    paths += sorted((ROOT / "src/carec").rglob("*.py"))
    h = hashlib.sha256()
    for p in paths:
        h.update(str(p.resolve().relative_to(ROOT)).encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


_WORLD: dict = {}


def run_task(t: dict, cfg: dict, out: Path, digest: str, max_steps: int = 0):
    import torch

    if t["target_seed"] not in _WORLD:
        import ms4_run

        _WORLD.clear()
        ms4_run._HELDOUT.clear()
        _WORLD[t["target_seed"]] = world_and_params(t)
    w, params = _WORLD[t["target_seed"]]
    cond = dict(t, condition="honest" if t["strategy"] == "honest" else cfg["ms3_condition"])
    lg, members, targets, intervention = make_condition(w, cond)
    base_util = None
    if t["strategy"] != "honest":
        hid = f"kuairec_tt_t{t['target_seed']}_s{t['train_seed']}_{t['arm']}_a0_honest"
        with np.load(out / "runs" / (hid + ".npz")) as z:
            base_util = z["utility"].copy()
    torch.manual_seed(t["train_seed"])
    np.random.seed(t["train_seed"])
    random.seed(t["train_seed"])
    print(json.dumps({"stage": "start", "id": t["id"]}), flush=True)
    model, training = fit(w, t, lg, params, max_steps)
    primary, util = eval_world(w, model, members, base_util, train_log=w.log, dump_k=cfg["dump_k"])
    dump = primary.pop("_dump")
    sv = cfg.get("save_vectors", {})
    save = t["target_seed"] == sv.get("target") and t["train_seed"] == sv.get("seed")
    mech, vec = mechanism(w, model, lg, members, dump, save)
    heldout = heldout_metrics(w, model, cfg["heldout_k"])
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    tmp = runs / (t["id"] + ".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, utility=util.astype(np.float64), top=dump["top"], tgt_rank_unseen=dump["tgt_rank_unseen"],
                            tgt_score=dump["tgt_score"], members=np.asarray(members, int),
                            picky_users=w.data.picky_users, **vec)
    tmp.replace(runs / (t["id"] + ".npz"))
    result = dict(task=t, run_id=cfg["run_id"], source_hash=digest, params=params, intervention=intervention,
                  primary=primary, mech=mech, heldout=heldout, training=training,
                  device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                  torch=torch.__version__, job_id=os.environ.get("SLURM_JOB_ID"), completed_at=time.time())
    atomic_json(runs / (t["id"] + ".json"), result)
    print(json.dumps({"stage": "completed", "id": t["id"], "norm_picky": primary["norm_picky"],
                      "margin_niche": mech["margin_niche"], "fit_seconds": training["fit_seconds"]},
                     default=_json_default), flush=True)
    del model, lg
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def worker(cfg, my_groups, out, digest, procs, max_steps=0, need_cuda=True):
    import torch

    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4")) // max(1, procs)))
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(0.9, 0.9 / max(1, procs)))
    elif need_cuda:
        raise SystemExit("No CUDA device")
    for g in my_groups:
        for t in g:
            if (out / "runs" / (t["id"] + ".json")).exists():
                continue
            try:
                run_task(t, cfg, out, digest, max_steps)
            except Exception:
                atomic_json(out / "errors" / f"{t['id']}_{os.environ.get('SLURM_JOB_ID', 'local')}.json",
                            dict(task=t, traceback=traceback.format_exc(), time=time.time()))
                traceback.print_exc()
                break
    print("WORKER_DONE", flush=True)


def status(cfg, out):
    allt = [t for g in groups(cfg) for t in g]
    done = {t["id"] for t in allt if (out / "runs" / (t["id"] + ".json")).exists()}
    print(f"{len(done)}/{len(allt)} fits done in {out}")
    for arm in cfg["arms"]:
        mine = [t for t in allt if t["arm"] == arm]
        print(f"  {arm:12s} {sum(t['id'] in done for t in mine)}/{len(mine)}")
    errs = list((out / "errors").glob("*.json")) if (out / "errors").exists() else []
    print(f"  error files: {len(errs)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/final_twotower_probe.yaml")
    p.add_argument("--out", default=None)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--procs", type=int, default=1)
    p.add_argument("--proc", type=int, default=-1, help=argparse.SUPPRESS)
    p.add_argument("--status", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    os.chdir(ROOT)
    cfg_path = Path(a.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    out = Path(a.out or f"results/final_twotower_probe/{cfg['run_id']}").resolve()
    if a.status:
        return status(cfg, out)
    if a.smoke:  # honest + one collective fit for a few arms, 20 steps each, CPU allowed
        out = out.parent / "smoke"
        gs = [g for g in groups(cfg) if g[0]["target_seed"] == 0 and g[0]["train_seed"] == 0
              and g[0]["arm"] in ("base", "dot", "uniform_neg", "nofeat", "logq_b0")]
        worker(cfg, [[g[0], g[3]] for g in gs], out, source_hash(cfg_path), 1, max_steps=20, need_cuda=False)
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
    if a.proc < 0:
        cmd = [sys.executable, "-u", __file__, *sys.argv[1:]]
        ps = [subprocess.Popen(cmd + ["--proc", str(k)]) for k in range(a.procs)]
        sys.exit(max(pr.wait() for pr in ps))
    mine = [g for j, g in enumerate(gs) if j % a.nshards == a.shard][a.proc::a.procs]
    print(json.dumps({"stage": "worker", "shard": a.shard, "proc": a.proc, "procs": a.procs, "groups": len(mine)}),
          flush=True)
    worker(cfg, mine, out, digest, a.procs)


if __name__ == "__main__":
    main()
