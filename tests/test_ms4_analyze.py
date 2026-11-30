"""MS4 analysis on fabricated run files: pairing, best responses and the platform's choice."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _write(runs: Path, model, level, seed, alpha, target, part, W, A):
    strat = "honest" if alpha == 0 else "act"
    p = dict(norm_all=W, norm_picky=target, tgt_top10_picky=target, norm_collective=part, h_norm_collective=0.5,
             norm_majority_noncollective=0.5, h_norm_majority_noncollective=0.5,
             n_worse=0 if alpha else None, n_better=1 if alpha else None)
    d = dict(task=dict(model=model, level=level, reg=[1e-3, 1e-2, 1e-1][level], train_seed=seed, alpha=alpha,
                       strategy=strat), primary=p, heldout={"ndcg@20": A, "recall@20": A})
    (runs / f"{model}_{level}_{seed}_{alpha}.json").write_text(json.dumps(d))


def test_analysis_end_to_end(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    for model in ["mf", "sasrec"]:
        for level in range(3):
            for seed in range(3):
                # stronger reg (higher level) shrinks the collective's target gain and costs accuracy
                gain = 0.10 / (1 + level)
                A = 0.20 - 0.02 * level
                _write(runs, model, level, seed, 0.0, 0.30, 0.5, 0.40, A)
                _write(runs, model, level, seed, 0.01, 0.30 + gain / 2, 0.49, 0.40, A)
                _write(runs, model, level, seed, 0.05, 0.30 + gain, 0.45, 0.40, A)
    r = subprocess.run([sys.executable, str(ROOT / "experiments/ms4_analyze.py"), "--run", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    br = pd.read_csv(tmp_path / "analysis/best_response.csv")
    # fully altruistic collective acts with 5%; fully selfish one stays honest
    assert set(br[br.lam == 0].best) == {"a0.05"} and set(br[br.lam == 1].best) == {"honest"}
    sk = pd.read_csv(tmp_path / "analysis/stackelberg.csv")
    # W is flat, so with an accuracy penalty the platform keeps the tuned/weak level (no accuracy loss)
    assert (sk[sk.w > 0].d_star <= 1).all()
    assert (tmp_path / "analysis/fig_target_gain_by_defense.png").exists()
    assert "Platform's choice" in (tmp_path / "analysis/summary.md").read_text()
