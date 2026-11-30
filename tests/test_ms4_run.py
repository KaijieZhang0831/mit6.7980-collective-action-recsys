"""MS4 runner: the task manifest matches configs/ms4_defense.yaml (no data or training needed)."""
import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from ms4_run import honest_id, manifest  # noqa: E402


def test_manifest_shape_and_order():
    cfg = yaml.safe_load((ROOT / "configs/ms4_defense.yaml").read_text())
    tasks = manifest(cfg)
    n_levels = {len(v) for v in cfg["defense"].values()}
    assert n_levels == {3}
    assert len(tasks) == len(cfg["models"]) * 3 * (1 + len(cfg["alphas"])) * len(cfg["train_seeds"]) == 180
    assert len({t["id"] for t in tasks}) == len(tasks)
    # seeds finish in order, and each intervention comes after its honest baseline
    seeds = [t["train_seed"] for t in tasks]
    assert seeds == sorted(seeds)
    pos = {t["id"]: i for i, t in enumerate(tasks)}
    for t in tasks:
        if t["strategy"] == "act":
            assert pos[honest_id(t)] < pos[t["id"]]
        assert t["reg"] == cfg["defense"][t["model"]][t["level"]]
