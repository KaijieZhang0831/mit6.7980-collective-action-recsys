"""MS2 plumbing: observation model, collective events, holdout split, top-k welfare helpers."""
import numpy as np

from carec.data import BlockConfig, make_block_matrix
from carec.data.synthetic import add_niche_mainstream
from carec.evaluation import recall_ndcg, target_in_topk
from carec.interactions import add_collective_events, holdout_split, log_from_preferences


def _world():
    d = make_block_matrix(BlockConfig(m_maj=200, n_maj=30, k_maj=3, m_min=30, n_min=10, k_min=2, m_picky=8,
                                      picky_rating=(0.8, 1.0)), 0)
    return d, log_from_preferences(d.R, 5, 0)


def test_common_random_numbers():
    d, a = _world()
    b = log_from_preferences(d.R, 5, 0)
    assert np.array_equal(a.users, b.users) and np.array_equal(a.items, b.items) and np.array_equal(a.times, b.times)
    assert a.counts().sum() == a.n_events


def test_collective_events_keep_honest_part_and_positions():
    d, log = _world()
    mem = np.array([0, 3, 7])
    for pos in ("random", "end", "start"):
        new = add_collective_events(log, mem, d.target_item, 4, 0, pos)
        assert new.n_events == log.n_events + 12
        assert np.array_equal(new.users[: log.n_events], log.users)
        assert new.is_fake.sum() == 12 and (new.items[new.is_fake] == d.target_item).all()
        seqs = new.sequences()
        for u in mem:
            s = seqs[u]
            if pos == "end":
                assert (s[-4:] == d.target_item).all()
            if pos == "start":
                assert (s[:4] == d.target_item).all()


def test_holdout_split_partitions_pairs():
    d, log = _world()
    tr, te = holdout_split(log, 0.2, 0)
    C = log.counts()
    trC = tr.counts()
    assert (te.multiply(trC)).nnz == 0                     # disjoint pairs
    assert trC.nnz + te.nnz == C.nnz                       # every pair kept somewhere
    assert tr.n_events + int(C.multiply(te).sum()) == log.n_events


def test_metrics_and_ties():
    S = np.array([[0.9, 0.1, 0.5], [0.0, 0.0, 0.0]])
    assert target_in_topk(S, np.array([0]), 2, 1) == 0.0
    assert target_in_topk(S, np.array([0]), 2, 2) == 1.0
    assert target_in_topk(S, np.array([1]), 2, 2) == 0.0  # all tied -> pessimistic miss
    import scipy.sparse as sp
    train = sp.csr_matrix(np.array([[1, 0, 0], [0, 0, 0]], dtype=np.float32))
    test = sp.csr_matrix(np.array([[0, 0, 1], [0, 0, 0]], dtype=np.float32))
    m = recall_ndcg(S, train, test, 1)
    assert m["recall@1"] == 1.0 and m["n_eval_users"] == 1


def test_niche_mainstream_keeps_favourite():
    d, _ = _world()
    n = add_niche_mainstream(d, 0, (0.3, 0.7))
    assert (n.R[n.picky_users].argmax(1) == n.target_item).all()
    assert (n.R[np.ix_(n.picky_users, n.maj_items)] > 0).any()


def test_last_split_and_sasrec_windows():
    import numpy as np
    from carec.interactions import InteractionLog, last_split
    from carec.recommenders.neural import sasrec_windows
    users = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    items = np.array([5, 6, 7, 1, 2, 3, 4, 8, 9])
    times = np.array([0.3, 0.1, 0.2, 0.5, 0.4, 0.9, 0.1, 0.2, 0.3])
    log = InteractionLog(users, items, times, 3, 10)
    tr, te = last_split(log, min_len=3)
    assert te.nnz == 2 and te[0, 5] == 1 and te[2, 3] == 1      # latest event of users with >= 3 events
    assert tr.n_events == 7 and te[1].nnz == 0
    seqs = [np.arange(n) for n in (0, 1, 7, 12)]
    X, Y, P = sasrec_windows(seqs, 4, "all")
    assert int((Y > 0).sum()) == sum(max(n - 1, 0) for n in (0, 1, 7, 12))
    X1, Y1, _ = sasrec_windows(seqs, 4, "last")
    assert len(X1) == 4 and int((Y1 > 0).sum()) == 0 + 0 + 4 + 4
