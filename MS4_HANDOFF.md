# MS4 handoff

MS4 can proceed with the four core models. Existing MS3 checkpoints and TIGER are not prerequisites. Train a fresh honest baseline and intervention models for each defense setting; asymmetric warm starts change the comparison.

## MS3 status

- Completed 615/615 fits and 20/20 quality checks (four models, five training seeds).
- KuaiRec: three targets, training seeds 0–4, heavy participants, participation rates 1% and 5%.
- SASRec position experiment: three added events per member at start, random, or end; also evaluated in three independent syn_niche worlds.
- Multi-item experiment: six total events per member, allocated as one item × six or three items × two. Compare category-related items with category-disjoint, popularity-matched controls. Category similarity is not semantic-ID prefix sharing.
- Each condition trains with K=1. Target/world seeds are separate from training seeds; membership and insertion randomness remain fixed across training repeats. Interventions use the honest training-update budget.
- Primary welfare fixes the honest candidate mask and ideal DCG. Run-specific seen masks are secondary.
- Frozen training-source fingerprint: `a9d85c89642203e3da09424e82172f51ff10d7244186c3eb48112ccd2f7ef58e`.
- Aggregate tables and figures are available in [results/ms3](results/ms3/README.md). Per-user outputs, checkpoints, raw run records, and logs remain on FASRC.

TIGER has a lightweight baseline and diagnostic audit, but no prefix intervention experiment. The original 0.10 quality gate was uncalibrated. On the same checkpoint, beam-40 NDCG@20 was 0.01138, exact catalog scoring was 0.02790, and user-balanced popularity was 0.01920. This single-seed diagnostic establishes neither method failure nor stable personalization. Other models use different evaluation splits, so their absolute scores are not directly comparable. The original stopping label in `experiments/ms3_tiger_pilot.py` is a historical pilot decision, not a final scientific conclusion. The proposal permits proceeding with the four core models.

## Reusable interfaces

- `experiments/ms2_run.py`: `get_world`, `make_train_config`, `eval_world`.
- `experiments/ms3_suite.py`: `world_and_params`, `target_sets`, `make_condition`, `fit_model`; `manifest()` lists the tested strategies.
- `src/carec/recommenders/batched.py`: `BatchedTrainer`, `BatchedView`, `honest_budget`.
- `src/carec/interactions.py`: `InteractionLog`, `add_collective_events`.
- `src/carec/intervention.py`: `select_collective`.
- `configs/ms3_protocol.md`: MS3 protocol.
- `results/ms2/*/tuned.json`: inherited model hyperparameters.

Use separate MS4 files, such as `experiments/ms4_run.py`, `configs/ms4_*.yaml`, and `results/ms4/`. The default MS3 `run_task` writes to `results/ms3/full_v1`; use distinct run IDs and output paths for each defense.

## Suggested MS4 experiment

1. Fix a defense parameter d. Start with a grid over `cfg.reg`, then consider filters based on observable interactions.
2. Train the honest baseline and candidate collective strategies under d. Record exposure, target welfare, participant costs, social welfare, and recommendation accuracy.
3. Measure intervention gains against the honest baseline under the same d.
4. Select a best response using an explicit collective payoff, then compare defenses using an explicit platform payoff.
5. Report best responses within the tested finite grid; this does not establish equilibrium over all strategies.

Keep the original honest seen-item sets, evaluation candidates, held-out labels, and welfare denominators fixed. Removing a training event does not mean the user never saw that item. Keep the honest-derived update budget consistent across defenses and strategies where possible. Filtering by simulator-only `is_fake` labels is an oracle upper bound. Choose defenses without tuning on the test set. Specify whether payoffs use group means or sums, and distinguish altruism from regularization in the notation.

None of the 540 tested interventions achieved strict Pareto improvement. Exposure promotion alone does not establish welfare improvement. SASRec end insertion remains a candidate, but five-seed intervals are wide; the initial single-seed pilot is not the final result. Splitting the budget reduces interactions assigned to the primary target, so worse primary-target outcomes do not imply losses for all related beneficiaries. Only 1% and 5% participation with heavy members were tested; this cannot identify a global critical participation rate. Synthetic welfare uses top-1 utility, while KuaiRec uses unseen normalized DCG@10; do not pool their absolute scales.

## Environment and data

Recorded environment: Python 3.12.8 and PyTorch 2.9.0+cu126. Example Linux/CUDA setup:

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ".[dev]" -r requirements/ms3-core.txt
python -m pytest -q
~~~

Place KuaiRec's `big_matrix.csv`, `small_matrix.csv`, and `item_categories.csv` in `data/kuairec/`, or use the download/preparation helper on a compute node:

~~~bash
python experiments/ms3_prepare_data.py --download --prepare
~~~

Sources: [KuaiRec](https://kuairec.com/) and [Zenodo record 18164998](https://zenodo.org/records/18164998). The helper verifies the published archive MD5.

Current settings: `pos_threshold=2`, `cap=2`, `reveal_frac=0.2`, `reveal_seed=0`. Prepared data has 980,071 honest events and a 1,411 × 3,327 evaluation matrix. Target log IDs are 5686, 641, and 10003. Build caches and spectral inputs in a compute allocation; rebuild affected caches if these data definitions change.

## Continuous GPU execution

`examples/ms3_long.sbatch` and `experiments/ms3_launch_long.py` provide a 12-hour MS3 reproduction template with at most two concurrent GPUs. Adapt the account and partitions to your cluster, then submit from the repository root. The launcher reads the controller's actual time limit to avoid early exit caused by stale projected-end environment values.

~~~bash
python experiments/ms3_launch_long.py --self-test
sbatch examples/ms3_long.sbatch
~~~

The template writes to `results/ms3/reproduction`, preserving existing outputs. Reuse the scheduling approach for MS4 with its own defense manifest and runner.

`experiments/ms3_verify_release.py` optionally checks the retained FASRC artifacts. It requires manifests and per-run results that are not tracked in Git; running it is not required to start MS4.
