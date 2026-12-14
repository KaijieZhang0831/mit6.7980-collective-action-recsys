# Collective action across recommender architectures

MIT 6.7980 (Fall 2026) final project. Fedorova, Kitch and Podimata (arXiv 2506.04525) show that under truncated SVD a small collective of mainstream users who uprate a niche item can get it recommended to the niche group without anyone losing. We test whether this still holds with deployed recommenders (MF-BPR, two-tower retrieval, LightGCN, SASRec and a TIGER-style generative recommender), with members who care about their own feed, and with a platform that can react. The simulator runs on synthetic taste-block worlds and on KuaiRec's fully observed block, so true preferences are known. Whether a collective can move the model depends on the architecture. On KuaiRec members pay with their own recommendations, so joining is a dominated strategy in the participation game, and the regularization the platform already prefers for accuracy neutralizes the collective on every model but two-tower.

The simulator package is `src/carec` (data loaders, recommenders, collective intervention, welfare and theory). Each experiment has its own script in `experiments/` (`ms1_*` to `ms4_*`, then `final_*`) and writes its outputs and `summary.md` to `results/`; run configurations are in `configs/`. The report source is in `report/` and AI use is described in `AI_STATEMENT.md`.

## Setup

Recorded environment: Python 3.12.8 and PyTorch 2.9.0. Example Linux/CUDA setup:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ".[dev]" -r requirements/ms3-core.txt
python -m pytest -q
```

MS1 (truncated SVD) needs only `pip install -e ".[dev]"`. TIGER additionally needs `transformers`.

KuaiRec: place `big_matrix.csv`, `small_matrix.csv` and `item_categories.csv` in `data/kuairec/`, or download them ([KuaiRec](https://kuairec.com/), [Zenodo record 18164998](https://zenodo.org/records/18164998)) and build the caches with

```bash
python experiments/ms3_prepare_data.py --download --prepare
```

`data/` is gitignored, and so are per-user `.npz` outputs; the summaries, tables and figures in `results/` are tracked.

Resource policy: experiments use at most 50% of CPU threads / GPU memory
(`resource_fraction` in configs; `carec.resources.limit_resources()` for torch code).

## Layout

```
src/carec/
  data/synthetic.py      majority–minority block generator, picky group, overlap variant, paper toy matrix
  data/kuairec.py        KuaiRec world: big matrix as training log, small matrix as true preferences
  data/goodreads.py      Goodreads user x genre matrix (paper Sec. 5)
  worlds.py              true preferences + honest interaction log + group labels
  interactions.py        interaction-log observation model shared by the learned recommenders
  intervention.py        collective selection (random/stratified/concentrated/heavy/light) + fake interactions
  recommenders/          svd.py (the paper's learner), neural.py (MF-BPR, two-tower, LightGCN, SASRec), batched.py
  welfare.py             welfare on the TRUE matrix: per group sum / normalized / hit rate, engagement
  evaluation.py          held-out accuracy (Recall/NDCG) and welfare for score matrices
  theory.py              Cor. 3.1 sufficient conditions, exact sufficient-eta set, Algorithm 1
  pipeline.py            one trial: R* -> R~ -> fit -> recommend -> welfare (+ Pareto vs honest)
  resources.py           CPU/GPU caps
configs/                 one config per experiment; ms3_protocol.md is the MS3 protocol record
experiments/             ms1_*, ms2_*, ms3_*, ms4_*, final_* (run and analysis scripts)
examples/                SLURM / rented-GPU launch scripts for the GPU experiments
results/                 outputs, one folder per experiment, each with a summary.md
report/                  LaTeX source of the final report
tests/                   unit tests (MS1 numbers from the paper, MS2, MS4)
```

## Reproducing the report

| Report section | Run | Analysis | Results |
|---|---|---|---|
| 5.1 reproduction (MS1) | `ms1_svd_reproduction.py`, `ms1_goodreads_genre.py` | `ms1_plots.py` | `results/ms1`, `results/ms1_goodreads` |
| 5.2 architecture sweep (MS2) | `ms2_run.py --config configs/ms2_{synthetic,kuairec}.yaml --phase all` | `ms2_analyze.py` | `results/ms2` |
| 5.2 two-tower logQ ablations | `ms2_run.py --config configs/ms2_ablation_*.yaml` | `ms2_kuairec_twotower_logq_compare.py` | `results/ms2_ablation_*`, `results/ms2_kuairec_twotower_logq_compare` |
| 5.2 two-tower probe | `final_twotower_probe.py` | `final_twotower_probe_analyze.py` | `results/final_twotower_probe` |
| 5.3 composition: collective activity vs outcome | `ms2_kuairec_overlap.py` (CPU, reuses the MS2 grid) | | `results/ms2_kuairec_overlap` |
| 5.3 allocation and timing (MS3) | `ms3_suite.py` via `ms3_launch_long.py` | `ms3_summarize.py`, `ms3_export.py` | `results/ms3` |
| 5.3 prefix strategy | `final_prefix_run.py` | `final_prefix_analyze.py` | `results/final_prefix` |
| 5.4–5.6 defense grid, participation game, Stackelberg | `final_defense_run.py` | `final_defense_analyze.py`, `final_defense_game.py` | `results/final_defense/final_defense_v1` |
| 5.5 regret matching | `final_regret_matching.py` (CPU) | | `results/final_regret_matching` |
| 5.6 theory (MS4) | `ms4_theory.py` (CPU) | | `results/ms4_theory` |
| Appendix Table 4, first defense experiment (MS4) | `ms4_run.py` | `ms4_analyze.py` | `results/ms4/ms4_v1` |
| 5.7 generative retrieval | `final_tiger_run.py --prep`, `--quality 30000`, `--task k` | `final_tiger_analyze.py` | `results/final_tiger` |

All scripts are in `experiments/`. The GPU runs are split into shards (`--shard s --nshards S --procs P`, `--status` for progress); `examples/final_*.sbatch` and `examples/ms3_long.sbatch` are the SLURM templates used, and `examples/ms4_rented_gpu.sh` sets up the MS4 run on a rented GPU. The earlier participation-game analysis on the MS2 grid is `final_participation_game.py` (`results/final_participation_game`).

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
