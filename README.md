# Collective action across recommender architectures

MIT 6.7980 project. Does the result of Fedorova, Kitch & Podimata (arXiv 2506.04525) —
a collective of majority users uprating a niche item can improve minority welfare
under a truncated-SVD recommender — carry over to modern recommenders (MF, two-tower,
LightGCN, SASRec, TIGER-style generative), and how might a platform respond?

## MS3 complete → MS4 handoff

Four core models: **615/615** MS3 fits and **20/20** quality checks complete.
[Start MS4 here](MS4_HANDOFF.md): reusable interfaces, fixed-budget/evaluation protocol,
environment and data setup. MS4 does not require MS3 weights or completed TIGER experiments.
[MS3 tables and figures](results/ms3/README.md) are included; large artifacts remain on FASRC.

## MS4: strategic platform (check-in Dec 1)

- **Theory (CPU, ~20 s):** `python experiments/ms4_theory.py` → `results/ms4_theory/` (summary, figure).
  In the truncated-SVD model, a larger threshold τ (stronger regularization) shrinks Cor. 3.1's feasible
  collective sizes; the simulated minimum α for Pareto success rises from 2% to 16% on `clean` data.
- **Experiment (GPU):** `configs/ms4_defense.yaml` = 4 models × 3 `reg` levels × {honest, α=1%, α=5%} × 5 seeds
  = 180 fits on KuaiRec target 0. On a rented GPU: `bash examples/ms4_rented_gpu.sh 4` (setup, data,
  smoke test, background run); progress/ETA: `python experiments/ms4_run.py --status --procs 4`.
  Copy `results/ms4/ms4_v1` home before releasing the machine.
- **Results (180/180 fits, H100, 2026-11-30):** `python experiments/ms4_analyze.py --run results/ms4/ms4_v1`
  → [`results/ms4/ms4_v1/analysis/summary.md`](results/ms4/ms4_v1/analysis/summary.md). No intervention is a
  strict Pareto improvement (0/120). Only TwoTower shows a clear target-group gain (+0.03–0.05 nDCG@10 at α=5%),
  paid for by participants (≈ −0.10). Strong `reg` removes the effect only for LightGCN, where reg=0.01 is also the
  welfare- and accuracy-best setting. The tested TwoTower `reg` range barely changes the model, so its defense
  test is uninformative. Per-user `.npz` outputs are gitignored and stay local.

## Setup

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"   # Linux/macOS: .venv/bin/python
```

Resource policy: experiments use at most 50% of CPU threads / GPU memory
(`resource_fraction` in configs; `carec.resources.limit_resources()` for torch code).

## Layout

```
src/carec/
  data/synthetic.py      majority–minority block generator, picky group, overlap variant, paper toy matrix
  intervention.py        collective selection (random/stratified/concentrated/heavy/light) + R* -> R~
  recommenders/          common interface + top-1 with the paper's popularity tie-break; truncated SVD
  welfare.py             welfare on the TRUE matrix: per group sum / normalized / hit rate, engagement
  theory.py              Cor. 3.1 sufficient conditions, exact sufficient-eta set, Algorithm 1
  pipeline.py            one trial: R* -> R~ -> fit -> recommend -> welfare (+ Pareto vs honest)
  resources.py           CPU/GPU caps
configs/ms1.yaml         Milestone 1 config
experiments/
  ms1_svd_reproduction.py   Exp A (eta sweep) + Exp B (alpha x eta x composition)
  ms1_plots.py              figures + results/ms1/summary.md
tests/test_ms1.py        checks against numbers stated in the paper
```

## Notation

| paper | code | meaning |
|---|---|---|
| alpha | `tau` | learner's singular-value threshold: k* = #{sigma_j(R~) > tau} |
| U_coll / U_EA | `collective` | majority users who uprate |
| (no symbol) | `alpha` | fraction of majority users in the collective |
| eta | `eta` | value reported for the target item i* |
| picky users U_{i*} | `picky_users` | minority users who like only i* |

## Milestone 1: reproduce the SVD results

```bash
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe experiments/ms1_svd_reproduction.py --config configs/ms1.yaml --out results/ms1
.venv/Scripts/python.exe experiments/ms1_plots.py --res results/ms1
```

Runs in ~30 s on 14 CPU processes (123k SVD trials). Outputs: `results/ms1/{eta_sweep,theory,alpha_sweep}.csv`,
`results/ms1/figures/*.png`, `results/ms1/summary.md`.

Datasets in `configs/ms1.yaml`:
- `toy` — the paper's 4-item example (v1 App.): tests check Alg. 1's eta* = 0.886, sufficient interval
  (0.772, 1), SW 200 -> 210, k* 2 -> 3.
- `clean` — random block matrices close to the paper's assumptions (5 seeds).
- `rich` — more items, graded ratings, heterogeneous user intensity (theory's conditions fail).
- `rich_overlap` — partially overlapping tastes (block structure broken; theory n/a).

Goodreads genre experiment (v1 Sec. 5): download the two UCSD Book Graph files into `data/goodreads/`
(gitignored; mirror used by the dataset's own download script), then run:

```bash
curl -L -o data/goodreads/goodreads_reviews_spoiler.json.gz https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_reviews_spoiler.json.gz
curl -L -o data/goodreads/goodreads_book_genres_initial.json.gz https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_book_genres_initial.json.gz
.venv/Scripts/python.exe experiments/ms1_goodreads_genre.py --data data/goodreads --out results/ms1_goodreads
```

`src/carec/data/goodreads.py` streams the files and reproduces the authors' notebook matrix exactly
(18,892 users x 9 genres, sigma1 = 22,453, sigma2 = 4,948). `experiments/ms1_export_viz.py` aggregates both
experiments into `results/ms1/viz_data.json` for the summary page.

Implementation choices where the paper is silent: ties use relative tolerance 1e-9; remaining ties after the
popularity rule go to the lowest index (seeded random also supported); uprating *sets* r~ = eta; welfare is
the realized (not expected) value. Algorithm 1 follows the paper; the authors' notebook
(github.com/mckitch24/recsys) returns 0 when the discriminant is negative, which differs from the paper.
