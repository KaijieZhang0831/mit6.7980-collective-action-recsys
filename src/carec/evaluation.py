"""Accuracy (held-out Recall/NDCG) and welfare (true preferences) for score matrices."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch


def topk_excluding(scores: np.ndarray, exclude: sp.csr_matrix | None, k: int) -> np.ndarray:
    S = torch.as_tensor(scores)
    if exclude is not None:
        ex = exclude.tocoo()
        S = S.clone()
        S[torch.as_tensor(ex.row, dtype=torch.long), torch.as_tensor(ex.col, dtype=torch.long)] = -torch.inf
    return torch.topk(S, k, dim=1).indices.numpy()


def recall_ndcg(scores: np.ndarray, train: sp.csr_matrix, test: sp.csr_matrix, k: int = 20) -> dict:
    """Standard full-ranking metrics over users with >= 1 test item; train items excluded."""
    top = topk_excluding(scores, train, k)
    test = test.tocsr()
    users = np.flatnonzero(np.diff(test.indptr) > 0)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    rec, ndcg = [], []
    for u in users:
        truth = set(test.indices[test.indptr[u] : test.indptr[u + 1]])
        hits = np.array([i in truth for i in top[u]], dtype=float)
        rec.append(hits.sum() / min(len(truth), k))
        idcg = disc[: min(len(truth), k)].sum()
        ndcg.append((hits * disc).sum() / idcg)
    return {f"recall@{k}": float(np.mean(rec)), f"ndcg@{k}": float(np.mean(ndcg)), "n_eval_users": int(len(users))}


def target_in_topk(scores: np.ndarray, users: np.ndarray, target: int, k: int = 10) -> float:
    if len(users) == 0:
        return float("nan")
    s = np.asarray(scores[users], dtype=np.float64)
    tol = 1e-9 * max(np.abs(s).max(), 1e-12)
    # pessimistic under ties: every other item scoring >= target - tol is ranked above it
    rank = (s >= s[:, [target]] - tol).sum(1) - 1
    return float((rank < k).mean())
