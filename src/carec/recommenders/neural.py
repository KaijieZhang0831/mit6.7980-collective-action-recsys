"""Learned recommenders for MS2: MF-BPR, two-tower (sampled softmax + logQ),
LightGCN, SASRec. All train on an ``InteractionLog`` and expose ``scores()``
(n_users x n_items numpy array) so they plug into the same welfare code as SVD.

Every model records a per-epoch history (loss, and validation metrics if a
validation callback is given) in ``self.history_`` for the run logs.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from carec.interactions import InteractionLog
from carec.recommenders.base import Recommender


@dataclass
class TrainConfig:
    dim: int = 64
    lr: float = 1e-3
    reg: float = 1e-4            # L2 on embeddings used in the batch (BPR models) / weight decay
    epochs: int = 50
    batch_size: int = 4096
    seed: int = 0
    device: str = "cuda"
    # model-specific
    n_layers: int = 3            # LightGCN
    temperature: float = 0.05    # two-tower
    logq: bool = True            # two-tower logQ correction
    logq_exclude_fake: bool = False  # two-tower: logQ popularity from honest events only (collective events
                                     # don't change the correction; ablation 11-11)
    use_uid: bool = False        # two-tower: add a user-id embedding to the user tower (memorizes; off = YouTube-DNN style)
    hidden: int = 128            # two-tower MLP hidden
    maxlen: int = 50             # SASRec
    sas_windows: str = "last"    # SASRec training rows: "last" = last maxlen+1 events per user (original
                                 # SASRec); "all" = whole sequence cut into consecutive maxlen+1 windows
    n_blocks: int = 2            # SASRec
    n_heads: int = 1             # SASRec
    dropout: float = 0.2         # SASRec / two-tower
    eval_every: int = 5          # epochs between validation callbacks
    throttle_s: float = 0.0      # sleep after each optimizer step (keeps GPU utilization under a cap)
    patience: int = 0            # >0: early stop on validation metric
    extra: dict = field(default_factory=dict)


def _seed_all(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))


class TorchRecommender(Recommender):
    name = "torch"

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.history_: list[dict] = []
        self._scores = None

    # -- subclass API
    def _build(self, log: InteractionLog):
        raise NotImplementedError

    def _epoch(self, rng: np.random.Generator) -> float:
        raise NotImplementedError

    @torch.no_grad()
    def _score_all(self) -> torch.Tensor:
        raise NotImplementedError

    def _after_step(self):
        if self.cfg.throttle_s > 0:
            time.sleep(self.cfg.throttle_s)

    # -- shared driver
    def fit(self, log: InteractionLog, val_fn=None) -> "TorchRecommender":
        cfg = self.cfg
        _seed_all(cfg.seed)
        self.dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.log = log
        self._build(log)
        rng = np.random.default_rng(cfg.seed + 60_000)
        best, best_state, bad = -math.inf, None, 0
        t0 = time.time()
        for ep in range(1, cfg.epochs + 1):
            self.train_mode(True)
            loss = self._epoch(rng)
            rec = {"epoch": ep, "loss": float(loss), "sec": round(time.time() - t0, 2)}
            if val_fn is not None and (ep % cfg.eval_every == 0 or ep == cfg.epochs):
                self.train_mode(False)
                self._scores = None
                m = val_fn(self)
                rec.update(m)
                key = m.get("ndcg@20", 0.0)
                if key > best:
                    best, bad = key, 0
                    best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                    rec["best"] = True
                else:
                    bad += 1
                if cfg.patience and bad >= cfg.patience:
                    self.history_.append(rec)
                    break
            self.history_.append(rec)
        if best_state is not None and cfg.patience:
            self.load_state_dict(best_state)
        self.train_mode(False)
        self._scores = None
        self.fit_seconds_ = time.time() - t0
        return self

    def scores(self) -> np.ndarray:
        if self._scores is None:
            self._scores = self._score_all().float().cpu().numpy()
        return self._scores

    # helpers for subclasses that are nn.Module containers
    def modules_(self) -> list[nn.Module]:
        return [self.net]

    def train_mode(self, on: bool):
        for m in self.modules_():
            m.train(on)

    def state_dict(self):
        return self.net.state_dict()

    def load_state_dict(self, sd):
        self.net.load_state_dict(sd)

    def n_params(self) -> int:
        return sum(p.numel() for m in self.modules_() for p in m.parameters())

    def describe(self) -> dict:
        return {"model": self.name, "n_params": self.n_params(), **asdict(self.cfg)}


# ----------------------------------------------------------------------------- MF-BPR
class _MFNet(nn.Module):
    def __init__(self, n_users, n_items, dim):
        super().__init__()
        self.U = nn.Embedding(n_users, dim)
        self.I = nn.Embedding(n_items, dim)
        nn.init.normal_(self.U.weight, std=0.1)
        nn.init.normal_(self.I.weight, std=0.1)


def _bpr_batches(log: InteractionLog, batch: int, rng: np.random.Generator):
    """One epoch = one pass over all events in random order; uniform negatives."""
    perm = rng.permutation(log.n_events)
    for s in range(0, len(perm), batch):
        idx = perm[s : s + batch]
        neg = rng.integers(0, log.n_items, size=len(idx))
        yield log.users[idx], log.items[idx], neg


class MFBPR(TorchRecommender):
    name = "mf"

    def _build(self, log):
        self.net = _MFNet(log.n_users, log.n_items, self.cfg.dim).to(self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)

    def _epoch(self, rng):
        tot, n = 0.0, 0
        for u, i, j in _bpr_batches(self.log, self.cfg.batch_size, rng):
            u, i, j = (torch.as_tensor(x, device=self.dev) for x in (u, i, j))
            eu, ei, ej = self.net.U(u), self.net.I(i), self.net.I(j)
            x = (eu * ei).sum(-1) - (eu * ej).sum(-1)
            loss = -F.logsigmoid(x).mean() + self.cfg.reg * (eu.pow(2).sum() + ei.pow(2).sum() + ej.pow(2).sum()) / len(u)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            self._after_step()
            tot += loss.item() * len(u)
            n += len(u)
        return tot / max(n, 1)

    @torch.no_grad()
    def _score_all(self):
        return self.net.U.weight @ self.net.I.weight.T


# ----------------------------------------------------------------------------- LightGCN
def _norm_adj(log: InteractionLog, dev) -> torch.Tensor:
    C = log.counts()
    C.data[:] = 1.0  # binary graph (standard LightGCN)
    m, n = C.shape
    A = sp.bmat([[None, C], [C.T, None]], format="coo")
    deg = np.asarray(A.sum(1)).ravel()
    dinv = np.where(deg > 0, deg ** -0.5, 0.0)
    vals = dinv[A.row] * A.data * dinv[A.col]
    idx = torch.as_tensor(np.vstack([A.row, A.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.as_tensor(vals, dtype=torch.float32), (m + n, m + n)).coalesce().to(dev)


class _LGNNet(nn.Module):
    def __init__(self, n_users, n_items, dim):
        super().__init__()
        self.E = nn.Embedding(n_users + n_items, dim)
        nn.init.normal_(self.E.weight, std=0.1)


class LightGCN(TorchRecommender):
    name = "lightgcn"

    def _build(self, log):
        self.net = _LGNNet(log.n_users, log.n_items, self.cfg.dim).to(self.dev)
        self.A = _norm_adj(log, self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)

    def _propagate(self):
        e = self.net.E.weight
        out = [e]
        for _ in range(self.cfg.n_layers):
            e = torch.sparse.mm(self.A, e)
            out.append(e)
        e = torch.stack(out, 0).mean(0)
        return e[: self.log.n_users], e[self.log.n_users :]

    def _epoch(self, rng):
        tot, n = 0.0, 0
        m = self.log.n_users
        for u, i, j in _bpr_batches(self.log, self.cfg.batch_size, rng):
            u, i, j = (torch.as_tensor(x, device=self.dev) for x in (u, i, j))
            U, I = self._propagate()
            x = (U[u] * I[i]).sum(-1) - (U[u] * I[j]).sum(-1)
            e0 = self.net.E.weight
            reg = (e0[u].pow(2).sum() + e0[m + i].pow(2).sum() + e0[m + j].pow(2).sum()) / len(u)
            loss = -F.logsigmoid(x).mean() + self.cfg.reg * reg
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            self._after_step()
            tot += loss.item() * len(u)
            n += len(u)
        return tot / max(n, 1)

    @torch.no_grad()
    def _score_all(self):
        U, I = self._propagate()
        return U @ I.T


# ----------------------------------------------------------------------------- Two-tower
class _TwoTowerNet(nn.Module):
    """User tower: [user-id emb, mean of history item embs] -> MLP.
    Item tower: [item-id emb (+ optional item feature emb)] -> MLP. L2-normalized."""

    def __init__(self, n_users, n_items, dim, hidden, dropout, n_item_feats=0, use_uid=False):
        super().__init__()
        self.use_uid = use_uid
        self.Uid = nn.Embedding(n_users, dim)
        self.Hist = nn.Embedding(n_items, dim)
        self.Iid = nn.Embedding(n_items, dim)
        self.Ifeat = nn.EmbeddingBag(n_item_feats, dim, mode="mean") if n_item_feats else None
        for e in (self.Uid, self.Hist, self.Iid):
            nn.init.normal_(e.weight, std=0.1)
        self.ut = nn.Sequential(nn.Linear((2 if use_uid else 1) * dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, dim))
        in_i = dim * (2 if n_item_feats else 1)
        self.it = nn.Sequential(nn.Linear(in_i, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, dim))


class TwoTower(TorchRecommender):
    name = "twotower"

    def __init__(self, cfg: TrainConfig, item_feats: list[list[int]] | None = None, n_item_feats: int = 0):
        super().__init__(cfg)
        self.item_feats = item_feats
        self.n_item_feats = n_item_feats

    def _build(self, log):
        cfg = self.cfg
        self.net = _TwoTowerNet(log.n_users, log.n_items, cfg.dim, cfg.hidden, cfg.dropout, self.n_item_feats, cfg.use_uid).to(self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.reg)
        C = log.counts()
        C.data[:] = 1.0
        self.hist = C.tocsr()
        # user history as (flat items, offsets) for EmbeddingBag(sum)
        self.h_idx = torch.as_tensor(self.hist.indices, dtype=torch.long, device=self.dev)
        self.h_off = torch.as_tensor(self.hist.indptr[:-1], dtype=torch.long, device=self.dev)
        self.h_len = torch.as_tensor(np.diff(self.hist.indptr), dtype=torch.float32, device=self.dev)
        pop_items = log.items[~log.is_fake] if self.cfg.logq_exclude_fake else log.items
        pop = np.bincount(pop_items, minlength=log.n_items).astype(np.float64)
        self.logq = torch.as_tensor(np.log(np.maximum(pop / pop.sum(), 1e-12)), dtype=torch.float32, device=self.dev)
        if self.item_feats is not None:
            flat = np.concatenate([np.asarray(f, dtype=np.int64) for f in self.item_feats])
            offs = np.cumsum([0] + [len(f) for f in self.item_feats[:-1]])
            self.f_idx = torch.as_tensor(flat, device=self.dev)
            self.f_off = torch.as_tensor(offs, dtype=torch.long, device=self.dev)

    def _hist_sum(self):
        return F.embedding_bag(self.h_idx, self.net.Hist.weight, self.h_off, mode="sum")

    def _user_vec(self, u, hist_sum, exclude_items=None):
        h = hist_sum[u]
        cnt = self.h_len[u]
        if exclude_items is not None:  # leave the positive out of its own history
            h = h - self.net.Hist(exclude_items)
            cnt = cnt - 1
        h = h / cnt.clamp(min=1).unsqueeze(-1)
        x = torch.cat([self.net.Uid(u), h], -1) if self.net.use_uid else h
        return F.normalize(self.net.ut(x), dim=-1)

    def _item_vec(self, i):
        x = self.net.Iid(i)
        if self.net.Ifeat is not None:
            all_f = self.net.Ifeat(self.f_idx, self.f_off)
            x = torch.cat([x, all_f[i]], -1)
        return F.normalize(self.net.it(x), dim=-1)

    def _epoch(self, rng):
        tot, n = 0.0, 0
        perm = rng.permutation(self.log.n_events)
        bs = self.cfg.batch_size
        for s in range(0, len(perm), bs):
            idx = perm[s : s + bs]
            u = torch.as_tensor(self.log.users[idx], device=self.dev)
            i = torch.as_tensor(self.log.items[idx], device=self.dev)
            uv = self._user_vec(u, self._hist_sum(), exclude_items=i)
            iv = self._item_vec(i)
            logits = uv @ iv.T / self.cfg.temperature
            if self.cfg.logq:
                logits = logits - self.logq[i].unsqueeze(0)
            # duplicates of the same item in the batch are not negatives for each other
            same = (i.unsqueeze(0) == i.unsqueeze(1)) & ~torch.eye(len(i), dtype=torch.bool, device=self.dev)
            logits = logits.masked_fill(same, -1e9)
            loss = F.cross_entropy(logits, torch.arange(len(i), device=self.dev))
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            self._after_step()
            tot += loss.item() * len(idx)
            n += len(idx)
        return tot / max(n, 1)

    @torch.no_grad()
    def _score_all(self):
        hs = self._hist_sum()
        U = torch.cat([self._user_vec(torch.arange(s, min(s + 4096, self.log.n_users), device=self.dev), hs)
                       for s in range(0, self.log.n_users, 4096)])
        I = self._item_vec(torch.arange(self.log.n_items, device=self.dev))
        return U @ I.T


# ----------------------------------------------------------------------------- SASRec
class _SASBlock(nn.Module):
    """Single-head causal self-attention block written with plain Linear layers
    (equivalent to nn.MultiheadAttention with 1 head, but vmap-able for batched
    multi-config training). Query = LN(x), key/value = x, as in the original SASRec."""

    def __init__(self, dim, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        for lin in (self.q, self.k, self.v):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
        nn.init.zeros_(self.o.bias)
        self.attn_drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim), nn.Dropout(dropout))

    def forward(self, x, causal):
        qx = self.ln1(x)
        q, k, v = self.q(qx), self.k(x), self.v(x)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        att = att.masked_fill(causal, float("-inf")).softmax(-1)
        x = qx + self.o(self.attn_drop(att) @ v)
        return x + self.ff(self.ln2(x))


class _SASNet(nn.Module):
    def __init__(self, n_items, dim, maxlen, n_blocks, n_heads, dropout):
        super().__init__()
        if n_heads != 1:
            raise ValueError("this SASRec implementation is single-head (as in the original paper's default)")
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)  # 0 = pad, item k -> k+1
        self.pos = nn.Embedding(maxlen, dim)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(_SASBlock(dim, dropout) for _ in range(n_blocks))
        self.ln = nn.LayerNorm(dim)
        nn.init.normal_(self.item.weight, std=0.1)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def forward(self, seq):  # seq: (B, L) with 0 pad on the left
        L = seq.shape[-1]
        x = self.item(seq) * math.sqrt(self.item.embedding_dim)
        x = x + self.pos.weight[:L]
        x = self.drop(x)
        keep = (seq != 0).unsqueeze(-1).to(x.dtype)
        x = x * keep
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=seq.device), 1)
        for b in self.blocks:
            x = b(x, causal) * keep
        return self.ln(x)


def sasrec_windows(seqs, L: int, mode: str = "last"):
    """Training rows for SASRec (items shifted by +1; 0 = padding, left-padded).

    mode "last": one row per user = the last L+1 events (original SASRec; earlier events unused).
    mode "all":  each sequence is cut from the end into consecutive windows of L+1 events that
                 overlap by one event, so every transition s[t] -> s[t+1] is a target exactly once.
    Returns X, Y [rows, L] and P [n_users, L] (inference input = last L events of each user)."""
    if mode not in ("last", "all"):
        raise ValueError(mode)
    Xr, Yr = [], []
    P = np.zeros((len(seqs), L), dtype=np.int64)
    for u, s in enumerate(seqs):
        s = np.asarray(s, dtype=np.int64) + 1
        t = s[-L:]
        if len(t):
            P[u, L - len(t):] = t
        e = len(s)
        while e >= 2:
            w = s[max(0, e - L - 1):e]
            x = np.zeros(L, dtype=np.int64); y = np.zeros(L, dtype=np.int64)
            x[L - len(w) + 1:] = w[:-1]
            y[L - len(w) + 1:] = w[1:]
            Xr.append(x); Yr.append(y)
            if mode == "last":
                break
            e -= L
        if mode == "last" and e < 2:   # keep one (empty) row per user so rows == users
            Xr.append(np.zeros(L, dtype=np.int64)); Yr.append(np.zeros(L, dtype=np.int64))
    return np.stack(Xr), np.stack(Yr), P


class SASRec(TorchRecommender):
    name = "sasrec"

    def _build(self, log):
        cfg = self.cfg
        self.net = _SASNet(log.n_items, cfg.dim, cfg.maxlen, cfg.n_blocks, cfg.n_heads, cfg.dropout).to(self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, betas=(0.9, 0.98), weight_decay=cfg.reg)
        X, Y, P = sasrec_windows(log.sequences(), cfg.maxlen, cfg.sas_windows)
        self.X = torch.as_tensor(X, device=self.dev)
        self.Y = torch.as_tensor(Y, device=self.dev)
        self.P = torch.as_tensor(P, device=self.dev)
        self.train_users = np.flatnonzero((Y > 0).any(1))   # training rows (users or windows)

    def _epoch(self, rng):
        tot, n = 0.0, 0
        bs = max(32, self.cfg.batch_size // self.cfg.maxlen)
        users = rng.permutation(self.train_users)
        for s in range(0, len(users), bs):
            ub = torch.as_tensor(users[s : s + bs], device=self.dev)
            x, y = self.X[ub], self.Y[ub]
            neg = torch.randint(1, self.log.n_items + 1, y.shape, device=self.dev)
            h = self.net(x)
            pos_l = (h * self.net.item(y)).sum(-1)
            neg_l = (h * self.net.item(neg)).sum(-1)
            mask = y > 0
            loss = (F.binary_cross_entropy_with_logits(pos_l[mask], torch.ones_like(pos_l[mask]))
                    + F.binary_cross_entropy_with_logits(neg_l[mask], torch.zeros_like(neg_l[mask])))
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            self._after_step()
            tot += loss.item() * int(mask.sum())
            n += int(mask.sum())
        return tot / max(n, 1)

    @torch.no_grad()
    def _score_all(self):
        out = []
        W = self.net.item.weight[1:]
        for s in range(0, self.log.n_users, 1024):
            h = self.net(self.P[s : s + 1024])[:, -1]
            out.append(h @ W.T)
        return torch.cat(out)


MODELS = {"mf": MFBPR, "lightgcn": LightGCN, "twotower": TwoTower, "sasrec": SASRec}
