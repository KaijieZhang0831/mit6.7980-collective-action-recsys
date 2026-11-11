"""Checks against numbers stated in Fedorova, Kitch & Podimata."""
import math

import numpy as np
import pytest

from carec.data import BlockConfig, add_taste_overlap, block_spectrum, make_block_matrix, paper_toy_matrix
from carec.intervention import COMPOSITIONS, apply_collective, select_collective
from carec.pipeline import run_trial, svd_factory
from carec.recommenders import top1_popular_tiebreak
from carec.theory import alg1_eta, default_tau, sufficient, sufficient_eta_intervals, theory_params


# --- v1 Appendix "Simple Robustness Example": m_maj=100, m_min=10, tau=sqrt(15),
# half of the users of item 1 and of item 2 join. Paper: eta* ~= .886,
# all eta in [0.78, 1) satisfy f(eta) > 0.
@pytest.fixture
def toy():
    data = paper_toy_matrix(100, 10)
    coll = np.concatenate([np.arange(0, 50), np.arange(100, 150)])
    return data, coll, math.sqrt(15)


def test_toy_gap(toy):
    data, _, _ = toy
    spec = block_spectrum(data)
    assert spec["sigma_kmaj"] == pytest.approx(10.0)
    assert spec["sigma1_min"] == pytest.approx(math.sqrt(10))


def test_alg1_matches_paper(toy):
    data, coll, tau = toy
    p = theory_params(data, coll, tau)
    assert (p.sigma, p.n_bar, p.asv, p.av, p.kappa, p.c) == pytest.approx((10, 2, 10, 50, 1, 100))
    assert alg1_eta(*p.as_alg1_args()) == pytest.approx(0.886, abs=1e-3)
    (lo, hi), = sufficient_eta_intervals(p)
    assert lo == pytest.approx(0.772, abs=1e-3) and hi == pytest.approx(1.0)


def test_toy_honest_then_collective(toy):
    data, coll, tau = toy
    honest = run_trial(data, coll, 0.0, svd_factory(tau))
    assert honest["k_star"] == 2
    assert honest["hit_majority"] == 1.0 and honest["sw_picky"] == 0.0 and honest["sw_all"] == 200
    eta = alg1_eta(*theory_params(data, coll, tau).as_alg1_args())
    res = run_trial(data, coll, eta, svd_factory(tau))
    assert res["k_star"] == 3
    assert res["hit_majority"] == 1.0 and res["hit_picky"] == 1.0
    assert res["sw_all"] == pytest.approx(210)


def test_tiebreak_prefers_popular_column():
    S = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    # row 0 ties items 0/1 -> item 1 has larger column l1 norm
    # row 1 all-zero tie -> most popular item 1
    assert list(top1_popular_tiebreak(S)) == [1, 1, 1]
    # float noise below tolerance still counts as a tie
    S2 = S.copy()
    S2[1] = [1e-17, -1e-17, 2e-17]
    assert top1_popular_tiebreak(S2)[1] == 1


@pytest.mark.parametrize("seed", range(3))
def test_block_generator_theory_holds(seed):
    data = make_block_matrix(BlockConfig(), seed)
    assert data.meta["has_gap"]
    tau = default_tau(data, 0.3)
    honest = run_trial(data, np.array([], int), 0.0, svd_factory(tau))
    assert honest["k_star"] == data.meta["k_maj"]
    assert honest["hit_majority"] == 1.0 and honest["sw_picky"] == 0.0  # Thm 3.1
    coll = select_collective(data, 0.5, "random", seed)
    p = theory_params(data, coll, tau)
    eta = alg1_eta(*p.as_alg1_args())
    if eta > 0:  # Thm 3.2/3.3: sufficient conditions => Pareto improvement
        assert sufficient(p, eta)
        res = run_trial(data, coll, eta, svd_factory(tau))
        assert res["hit_majority"] == 1.0 and res["hit_picky"] == 1.0


CLEAN = BlockConfig(m_maj=1000, n_maj=4, k_maj=4, m_min=60, n_min=3, k_min=3, m_picky=15,
                    profile_density=0.0, intensity_low=0.9, picky_rating=(0.9, 1.0),
                    cluster_concentration=200)


@pytest.mark.parametrize("seed", range(5))
def test_alg1_on_clean_blocks_5_seeds(seed):
    """MS1 deliverable: Thm 3.1 + Thm 3.2/3.3 on random block matrices, 5 seeds."""
    data = make_block_matrix(CLEAN, seed)
    tau = default_tau(data, 0.2)
    coll = select_collective(data, 0.5, "stratified", seed)
    p = theory_params(data, coll, tau)
    eta = alg1_eta(*p.as_alg1_args())
    assert eta > 0 and sufficient(p, eta)
    honest = run_trial(data, coll, 0.0, svd_factory(tau))
    res = run_trial(data, coll, eta, svd_factory(tau))
    assert honest["sw_picky"] == 0.0 and honest["k_star"] == 4
    assert res["k_star"] == 5 and res["hit_majority"] == 1.0 and res["hit_picky"] == 1.0
    assert res["sw_all"] > honest["sw_all"]


@pytest.mark.parametrize("comp", COMPOSITIONS)
def test_collective_sizes(comp):
    data = make_block_matrix(BlockConfig(), 0)
    for a in (0.0, 0.1, 0.37, 1.0):
        c = select_collective(data, a, comp, 0)
        assert len(c) == round(a * len(data.maj_users))
        assert len(np.unique(c)) == len(c) and np.isin(c, data.maj_users).all()


def test_apply_collective_multi_target():
    R = np.zeros((4, 5))
    R2 = apply_collective(R, np.array([0, 2]), np.array([3, 4]), 0.5)
    assert R2[[0, 2]][:, [3, 4]].tolist() == [[0.5, 0.5], [0.5, 0.5]]
    assert R2.sum() == 2.0 and R.sum() == 0.0


def test_overlap_keeps_groups():
    data = make_block_matrix(BlockConfig(), 1)
    ov = add_taste_overlap(data, 1, min_on_maj_prob=0.5, maj_on_min_prob=0.2)
    fav = ov.R.argmax(axis=1)
    assert np.isin(fav[ov.maj_users], ov.maj_items).all()
    assert np.isin(fav[ov.min_users], ov.min_items).all()
    assert (ov.R[:, ov.target_item] > 0).sum() == len(ov.picky_users)
