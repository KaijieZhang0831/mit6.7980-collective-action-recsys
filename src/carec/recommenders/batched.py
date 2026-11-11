"""Train K independent models of the same architecture at once ("batched configs").

Each config k has its own interaction log (honest or with collective events), its
own parameters and its own Adam state; nothing is shared, so the result equals K
separate trainings except for one deliberate change:

  Training budget is a fixed number of optimizer steps for every config,
  steps = epochs x ceil(N_honest / batch), where N_honest is the honest log size
  (events for MF/LightGCN, trainable users for SASRec). Each config draws its
  batches from its own shuffled log (reshuffled when exhausted). So every config,
  honest or manipulated, gets the same number of updates; a collective's fake
  events change what the batches contain, not how long the model trains.

All configs in a call share the init seed and sampling seed (common random numbers),
matching the unbatched runner where a grid group uses one training seed.

Why: these models are tiny, so single-model training is bound by Python/kernel-
launch overhead (~30% GPU utilization); stacking K configs gives ~8x throughput.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state, vmap

from carec.interactions import InteractionLog
from carec.recommenders.neural import TrainConfig, _SASNet, sasrec_windows


class _Sampler:
    """Per-config event (or user) stream: shuffled, reshuffled when exhausted."""

    def __init__(self, n: int, batch: int, seed: int):
        self.n, self.batch = n, batch
        self.rng = np.random.default_rng(seed + 60_000)
        self.perm, self.pos = self.rng.permutation(n), 0

    def next(self) -> np.ndarray:
        out = []
        need = self.batch
        while need > 0:
            take = self.perm[self.pos : self.pos + need]
            out.append(take)
            self.pos += len(take)
            need -= len(take)
            if self.pos >= self.n:
                self.perm, self.pos = self.rng.permutation(self.n), 0
        return np.concatenate(out)


class BatchedTrainer:
    name = "batched"

    def __init__(self, model: str, cfg: TrainConfig, logs: list[InteractionLog], honest_n: int | None = None):
        self.model, self.cfg, self.logs = model, cfg, logs
        self.K = len(logs)
        self.m, self.n = logs[0].n_users, logs[0].n_items
        self.honest_n = honest_n
        self.dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.history_: list[dict] = []
        self._cache: dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------ driver
    def fit(self, val_fn=None):
        """val_fn(view_of_config_0) -> metrics dict; used for tuning (K=1) with
        early stopping on ndcg@20 every ``eval_every`` epochs (best state restored)."""
        import os
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        getattr(self, f"_build_{self.model}")()
        if self.honest_n is None:  # single-log use: budget from that log
            self.honest_n = len(self.user_lists[0]) if self.model == "sasrec" else self.logs[0].n_events
        if self.model == "sasrec":
            per_epoch = math.ceil(self.honest_n / self.bs_users)
        else:
            per_epoch = math.ceil(self.honest_n / cfg.batch_size)
        steps = cfg.epochs * per_epoch
        step_fn = getattr(self, f"_step_{self.model}")
        duty = float(cfg.extra.get("duty", os.environ.get("CAREC_DUTY", 0.0)))
        t0, busy = time.time(), 0.0
        losses = []
        best, best_state, bad = -math.inf, None, 0
        for st in range(1, steps + 1):
            self.train_mode(True)
            ts = time.time()
            loss = step_fn()
            if duty > 0:
                torch.cuda.synchronize()
            dt = time.time() - ts
            busy += dt
            if duty > 0:          # sleep a fixed fraction of each step (GPU duty-cycle cap)
                time.sleep(dt * duty)
            if cfg.throttle_s > 0:
                time.sleep(cfg.throttle_s)
            losses.append(loss)
            if st % per_epoch == 0:
                ep = st // per_epoch
                lv = torch.stack(losses).mean(0).tolist()
                losses = []
                rec = {"epoch": ep, "loss_per_config": [round(x, 5) for x in lv], "sec": round(time.time() - t0, 2)}
                if val_fn is not None and (ep % cfg.eval_every == 0 or ep == cfg.epochs):
                    self.train_mode(False)
                    self.drop_cache()
                    m = val_fn(BatchedView(self, 0, partial=True))
                    rec.update(m)
                    if m.get("ndcg@20", 0.0) > best:
                        best, bad, best_state = m["ndcg@20"], 0, self._state()
                        rec["best"] = True
                    else:
                        bad += 1
                    self.history_.append(rec)
                    if cfg.patience and bad >= cfg.patience:
                        break
                    continue
                self.history_.append(rec)
        if best_state is not None and cfg.patience:
            self._load(best_state)
        self.train_mode(False)
        self.drop_cache()
        self.fit_seconds_ = time.time() - t0
        self.steps_ = steps
        self.busy_seconds_ = busy
        self.duty_ = duty
        return self

    def _tensors(self):
        if self.model == "mf":
            return {"U": self.U, "I": self.I}
        if self.model == "lightgcn":
            return {"E": self.E}
        return self.params

    def _state(self):
        return {k: v.detach().clone() for k, v in self._tensors().items()}

    def _load(self, state):
        with torch.no_grad():
            for k, v in self._tensors().items():
                v.copy_(state[k])

    def train_mode(self, on: bool):
        if self.model == "sasrec":
            self.base.train(on)

    def scores(self, k: int) -> np.ndarray:
        if k not in self._cache:
            with torch.no_grad():
                self._cache[k] = getattr(self, f"_score_{self.model}")(k).float().cpu().numpy()
        return self._cache[k]

    def drop_cache(self):
        self._cache.clear()
        if hasattr(self, "_prop_cache"):
            del self._prop_cache

    # ------------------------------------------------------------------ MF-BPR
    def _build_mf(self):
        K, m, n, d = self.K, self.m, self.n, self.cfg.dim
        g = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        U = torch.randn(m, d, generator=g) * 0.1
        I = torch.randn(n, d, generator=g) * 0.1
        self.U = U.unsqueeze(0).repeat(K, 1, 1).to(self.dev).requires_grad_()
        self.I = I.unsqueeze(0).repeat(K, 1, 1).to(self.dev).requires_grad_()
        self.opt = torch.optim.Adam([self.U, self.I], lr=self.cfg.lr)
        self._event_samplers()

    def _event_samplers(self):
        self.samplers = [_Sampler(lg.n_events, self.cfg.batch_size, self.cfg.seed) for lg in self.logs]
        self.neg_rngs = [np.random.default_rng(self.cfg.seed + 61_000) for _ in self.logs]
        self.ev_u = [torch.as_tensor(lg.users, device=self.dev) for lg in self.logs]
        self.ev_i = [torch.as_tensor(lg.items, device=self.dev) for lg in self.logs]

    def _event_batch(self):
        us, is_, js = [], [], []
        for k in range(self.K):
            idx = torch.as_tensor(self.samplers[k].next(), device=self.dev)
            us.append(self.ev_u[k][idx])
            is_.append(self.ev_i[k][idx])
            js.append(torch.as_tensor(self.neg_rngs[k].integers(0, self.n, size=len(idx)), device=self.dev))
        return torch.stack(us), torch.stack(is_), torch.stack(js)  # [K, B]

    def _bpr_loss(self, eu, ei, ej):
        x = (eu * ei).sum(-1) - (eu * ej).sum(-1)              # [K, B]
        B = x.shape[1]
        reg = (eu.pow(2).sum((1, 2)) + ei.pow(2).sum((1, 2)) + ej.pow(2).sum((1, 2))) / B
        per_k = -F.logsigmoid(x).mean(1) + self.cfg.reg * reg  # [K]
        return per_k

    def _step_mf(self):
        u, i, j = self._event_batch()
        kk = torch.arange(self.K, device=self.dev).unsqueeze(1)
        per_k = self._bpr_loss(self.U[kk, u], self.I[kk, i], self.I[kk, j])
        self.opt.zero_grad(set_to_none=True)
        per_k.sum().backward()   # sum of per-config means == independent trainings
        self.opt.step()
        return per_k.detach()

    def _score_mf(self, k):
        return self.U[k] @ self.I[k].T

    # ------------------------------------------------------------------ LightGCN
    def _build_lightgcn(self):
        K, m, n, d = self.K, self.m, self.n, self.cfg.dim
        N = m + n
        g = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        E = torch.randn(N, d, generator=g) * 0.1
        self.E = E.unsqueeze(0).repeat(K, 1, 1).reshape(K * N, d).to(self.dev).requires_grad_()
        rows, cols, vals = [], [], []
        for k, lg in enumerate(self.logs):
            C = lg.counts()
            C.data[:] = 1.0
            A = sp.bmat([[None, C], [C.T, None]], format="coo")
            deg = np.asarray(A.sum(1)).ravel()
            dinv = np.zeros_like(deg)
            nz = deg > 0
            dinv[nz] = deg[nz] ** -0.5
            rows.append(A.row + k * N)
            cols.append(A.col + k * N)
            vals.append(dinv[A.row] * A.data * dinv[A.col])
        idx = torch.as_tensor(np.vstack([np.concatenate(rows), np.concatenate(cols)]), dtype=torch.long)
        self.A = torch.sparse_coo_tensor(idx, torch.as_tensor(np.concatenate(vals), dtype=torch.float32),
                                         (K * N, K * N)).coalesce().to(self.dev)
        self.N = N
        self.opt = torch.optim.Adam([self.E], lr=self.cfg.lr)
        self._event_samplers()

    def _propagate(self):
        e = self.E
        acc = e
        for _ in range(self.cfg.n_layers):
            e = torch.sparse.mm(self.A, e)
            acc = acc + e
        out = (acc / (self.cfg.n_layers + 1)).view(self.K, self.N, -1)
        return out[:, : self.m], out[:, self.m :]

    def _step_lightgcn(self):
        u, i, j = self._event_batch()
        Uf, If = self._propagate()
        kk = torch.arange(self.K, device=self.dev).unsqueeze(1)
        eu, ei, ej = Uf[kk, u], If[kk, i], If[kk, j]
        x = (eu * ei).sum(-1) - (eu * ej).sum(-1)
        E0 = self.E.view(self.K, self.N, -1)
        B = u.shape[1]
        reg = (E0[kk, u].pow(2).sum((1, 2)) + E0[kk, self.m + i].pow(2).sum((1, 2)) + E0[kk, self.m + j].pow(2).sum((1, 2))) / B
        per_k = -F.logsigmoid(x).mean(1) + self.cfg.reg * reg
        self.opt.zero_grad(set_to_none=True)
        per_k.sum().backward()
        self.opt.step()
        return per_k.detach()

    def _score_lightgcn(self, k):
        if not hasattr(self, "_prop_cache"):
            with torch.no_grad():
                self._prop_cache = self._propagate()
        U, I = self._prop_cache
        return U[k] @ I[k].T

    # ------------------------------------------------------------------ SASRec
    def _build_sasrec(self):
        cfg, K = self.cfg, self.K
        nets = []
        for _ in range(K):
            torch.manual_seed(cfg.seed)  # same init for every config (common random numbers)
            nets.append(_SASNet(self.n, cfg.dim, cfg.maxlen, cfg.n_blocks, cfg.n_heads, cfg.dropout))
        params, bufs = stack_module_state(nets)
        self.params = {k: v.to(self.dev).detach().requires_grad_() for k, v in params.items()}
        self.bufs = {k: v.to(self.dev) for k, v in bufs.items()}
        self.base = copy.deepcopy(nets[0]).to("meta")
        self.base.train(True)
        self.opt = torch.optim.Adam(self.params.values(), lr=cfg.lr, betas=(0.9, 0.98), weight_decay=cfg.reg)
        L = cfg.maxlen
        self.bs_users = max(32, cfg.batch_size // L)
        Xs, Ys, Ps, users = [], [], [], []
        for lg in self.logs:
            X, Y, P = sasrec_windows(lg.sequences(), L, cfg.sas_windows)
            Xs.append(X), Ys.append(Y), Ps.append(P)
            users.append(np.flatnonzero((Y > 0).any(1)))   # training rows (users or windows)
        R = max(len(x) for x in Xs)                          # configs may have different row counts
        Xs = [np.pad(x, ((0, R - len(x)), (0, 0))) for x in Xs]
        Ys = [np.pad(y, ((0, R - len(y)), (0, 0))) for y in Ys]
        self.X = torch.as_tensor(np.stack(Xs), device=self.dev)
        self.Y = torch.as_tensor(np.stack(Ys), device=self.dev)
        self.P = torch.as_tensor(np.stack(Ps), device=self.dev)
        self.user_lists = [torch.as_tensor(u, device=self.dev) for u in users]
        self.samplers = [_Sampler(len(u), self.bs_users, cfg.seed) for u in users]
        self._fwd = vmap(lambda p, b, x: functional_call(self.base, (p, b), (x,)), randomness="same")  # same dropout masks across configs (paired comparison)

    def _step_sasrec(self):
        K = self.K
        ub = torch.stack([self.user_lists[k][torch.as_tensor(self.samplers[k].next(), device=self.dev)] for k in range(K)])
        kk = torch.arange(K, device=self.dev).unsqueeze(1)
        x, y = self.X[kk, ub], self.Y[kk, ub]                     # [K, B, L]
        neg = torch.randint(1, self.n + 1, y.shape, device=self.dev)
        h = self._fwd(self.params, self.bufs, x)                 # [K, B, L, d]
        W = self.params["item.weight"]                           # [K, n+1, d]
        kk3 = torch.arange(K, device=self.dev).view(K, 1, 1)
        pos_l = (h * W[kk3, y]).sum(-1)
        neg_l = (h * W[kk3, neg]).sum(-1)
        mask = (y > 0).float()
        bce = F.binary_cross_entropy_with_logits
        lp = bce(pos_l, torch.ones_like(pos_l), reduction="none")
        ln = bce(neg_l, torch.zeros_like(neg_l), reduction="none")
        per_k = ((lp + ln) * mask).sum((1, 2)) / mask.sum((1, 2)).clamp(min=1)
        self.opt.zero_grad(set_to_none=True)
        per_k.sum().backward()
        self.opt.step()
        return per_k.detach()

    def _score_sasrec(self, k):
        p = {name: v[k] for name, v in self.params.items()}
        b = {name: v[k] for name, v in self.bufs.items()}
        self.base.train(False)
        out = []
        W = p["item.weight"][1:]
        for s in range(0, self.m, 1024):
            h = functional_call(self.base, (p, b), (self.P[k, s : s + 1024],))[:, -1]
            out.append(h @ W.T)
        return torch.cat(out)


BATCHED_MODELS = ("mf", "lightgcn", "sasrec")


class BatchedView:
    """Adapter so a single config of a BatchedTrainer looks like a fitted model."""

    def __init__(self, trainer: BatchedTrainer, k: int, partial: bool = False):
        self.t, self.k = trainer, k
        self.history_ = [{**{kk: vv for kk, vv in h.items() if kk != "loss_per_config"}, "loss": h["loss_per_config"][k]}
                         for h in trainer.history_]
        self.fit_seconds_ = 0.0 if partial else trainer.fit_seconds_ / trainer.K

    def scores(self):
        return self.t.scores(self.k)

    def describe(self):
        from dataclasses import asdict
        return {"model": self.t.model, "batched_K": self.t.K, "steps": getattr(self.t, "steps_", None),
                "duty": getattr(self.t, "duty_", None),
                **{k: v for k, v in asdict(self.t.cfg).items() if k != "extra"}}


class SingleBatched:
    """One config through the batched code path (tune / sanity / noise phases)."""

    def __init__(self, model: str, cfg: TrainConfig):
        self.model, self.cfg = model, cfg
        self.name = model

    def fit(self, log: InteractionLog, val_fn=None):
        self.t = BatchedTrainer(self.model, self.cfg, [log]).fit(val_fn=val_fn)
        v = BatchedView(self.t, 0)
        self.history_, self.fit_seconds_ = v.history_, v.fit_seconds_
        return self

    def scores(self):
        return self.t.scores(0)

    def describe(self):
        return BatchedView(self.t, 0).describe()


def honest_budget(model: str, log: InteractionLog, maxlen: int) -> int:
    """N_honest used for the step budget (events, or trainable users for SASRec)."""
    if model != "sasrec":
        return log.n_events
    return int((np.bincount(log.users, minlength=log.n_users) >= 2).sum())
