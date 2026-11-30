"""MS4 theory: Cor. 3.1's feasible collective sizes shrink as the SVD threshold tau grows."""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from ms4_theory import sweep_task  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_theory_window_nested_and_min_alpha_rises():
    cfg = yaml.safe_load((ROOT / "configs/ms4_theory.yaml").read_text())
    cfg.update(alphas={"start": 0.02, "stop": 1.0, "num": 25}, n_eta=15)
    specs = yaml.safe_load((ROOT / cfg["datasets_from"]).read_text())["datasets"]
    low, high = (sweep_task((specs, 0, p, cfg)) for p in (0.1, 0.5))
    feas = lambda rows: {r["alpha"] for r in rows if r["theory"]}
    assert feas(high) and feas(high) <= feas(low)
    min_alpha = lambda rows: min(r["alpha"] for r in rows if r["pareto"])
    assert min_alpha(high) >= min_alpha(low)
