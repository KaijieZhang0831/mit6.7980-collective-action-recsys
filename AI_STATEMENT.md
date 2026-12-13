# AI usage statement

## Chris Chen: MS4, strategic platform (Nov 29 – Dec 1, 2026)

### What Chris did

- **Experiment design.** Chris set the research questions for MS4 and made every design decision:
  - Scope: drop TIGER and semantic-ID spillover from MS4 and the final report.
  - Theory: simplify to hard truncated SVD, `clean` data, Pareto success as the outcome, a stratified collective, η ≤ κ, and 5 seeds.
  - GPU experiment: KuaiRec target 0; MF, TwoTower, LightGCN and SASRec; 3 `reg` levels per model; honest vs. α = 1% vs. α = 5%; 5 seeds (180 fits).
  - Arms left out: the SASRec end-insertion arm, and a stronger TwoTower `reg` grid after the first results.
- **Brainstorming.** Chris worked out how MS4 builds on MS3 and how to read the platform-vs-collective game.
  - Claude Code served as a sounding board. It summarized the proposal's MS4 requirements, listed design options with their trade-offs, and estimated compute cost.
  - Chris chose among those options and simplified the design further than Claude Code first proposed.
- **Compute.** Chris chose, rented and paid for the GPU (one NVIDIA H100 80 GB on vast.ai), gave Claude Code SSH access with a dedicated key, and released the machine after the results were copied home.
- **Results and report.** Chris checked the MS4 results, wrote the MS4 section of the report, and sketched its figures.

### What Claude Code did

**1. Infrastructure (code generation).** Claude Code wrote all MS4 code from Chris's design. It reused the existing MS1–MS3 code (`src/carec/theory.py`, `experiments/ms2_run.py`, `experiments/ms3_suite.py`) without changing it.

| File | Purpose |
|---|---|
| `configs/ms4_theory.yaml`, `experiments/ms4_theory.py` | τ × α sweep for truncated SVD. Checks the Cor. 3.1 sufficient condition against simulated Pareto success, then runs automated nesting and monotonicity checks, makes the figure, and writes the summary. |
| `configs/ms4_defense.yaml`, `experiments/ms4_run.py` | 180-fit defense experiment. Covers the task manifest, multiple workers per GPU with file locks, atomic writes, skip/resume, a protocol-hash guard against mixing runs, held-out accuracy, and `--status` with an ETA. |
| `examples/ms4_rented_gpu.sh` | One-command setup for a rented GPU: environment, KuaiRec download and checksum, a 1-epoch smoke test of all models, then the background run. |
| `experiments/ms4_analyze.py` | Gains paired against the honest fit of the same seed, the collective's best response for each λ, the platform's Stackelberg choice for each accuracy weight w, the figure, CSVs and `summary.md`. |
| `tests/test_ms4_theory.py`, `tests/test_ms4_run.py`, `tests/test_ms4_analyze.py` | Unit tests for the three scripts above. |
| `README.md` (MS4 section) | How to run each part, plus a short results paragraph. |

**2. Debugging.** Claude Code found and fixed problems in its own code and setup. Notable fixes:
- It saved the honest utilities as float64, because float32 would have broken the 1e-9 tie tolerance in the Pareto counts.
- It reverted a soft-threshold SVD class it had added to `src/carec`, because the class would have changed the MS3 source fingerprint.
- It fixed SSH and shell-quoting problems in its monitoring commands.

**3. Running and monitoring the experiment.** Claude Code did the following over SSH on the rented machine:
- Deployed the code with `git archive` (no repository credentials were placed on the machine).
- Ran the setup script, checked the smoke test, and launched the full run as 4 detached workers on one H100, so it kept running if the SSH session dropped.
- Polled progress, ETA and failures until all 180 fits finished.
- Copied `results/ms4/ms4_v1` back, checked the local copy was complete, and told Chris the instance could be deleted.

**4. Analysis and writing.** Claude Code ran the analysis and drafted the text summaries:
- It ran `ms4_theory.py` (on CPU) and `ms4_analyze.py`. These produced `results/ms4_theory/summary.md`, `results/ms4/ms4_v1/analysis/summary.md` and both MS4 figures.
- It drafted the README results paragraph and a written interpretation of the results.
- It did not write the MS4 report section. Chris wrote that section and decided what to report, including the limitations: the TwoTower `reg` grid is uninformative, and the SASRec participant gain is unexplained.

**5. Proofreading.** Claude Code edited the MS4 report section and checked its figures:
- It fixed grammar errors and rewrote some sentences for clarity. It did not change the content.
- It checked the quality of the MS4 figures.

### Checks

- **Automated (run by Claude Code, Chris saw the outputs):**
  - MS4 unit tests pass.
  - The theory script's own checks pass: the feasible sets are nested in τ in 45/45 cases, and the minimum α never decreases (0/45 cases).
  - The smoke test ran all four models before the full run.
  - One protocol hash covers the whole run, so no fit mixes code or config versions.
  - All 180/180 runs have their completion marker.
  - The MS3 source fingerprint is unchanged.
- **By hand (Chris):** Chris checked the MS4 results before writing the report section and sketching its figures.
- **Not independently checked:**
  - The per-user `.npz` outputs (gitignored, kept locally) were produced and read only by the scripts.
  - Nobody re-derived any number outside the scripts.
  - The SASRec result where participants and welfare rise is not explained.

## Kaijie Zhang: MS1, MS2 and final supplementary experiments (Nov – Dec 2026)

**Tools.** Claude Code 2.1.33x, model Claude Opus 5.5.

**What Kaijie did.** Kaijie set the research questions and made the design decisions for each phase:
- **MS1:** Kaijie reproduced the truncated-SVD results of Fedorova et al. on synthetic data and compared different ways of forming the collective. He found two things:
  - The theoretical guarantee is much narrower than the range where the collective actually succeeds.
  - A collective drawn from a single taste group can have its effect absorbed by the model.

  He also redid the paper's Goodreads experiment.
- **MS2:** Kaijie replaced the SVD recommender with four learned recommenders and kept everything else fixed. He varied the collective's size and makeup on synthetic data and on KuaiRec. He also defined the success criterion and designed an ablation of the two-tower model.
- **Final phase:** Kaijie designed five analyses:
  - platform defenses at different collective sizes;
  - the participation game, covering free-riding, coordination, and who pays the cost;
  - the platform–collective game and its equilibria;
  - a generative recommender;
  - a deep dive into why the two-tower model responds differently.

Kaijie also chose the follow-up experiments and reviewed the results. He caught logic errors in the analysis, such as how members' costs were counted in the coordination-game argument.

**What Claude Code did.**
- **Code generation.** Claude Code wrote the code for Kaijie's designs:
  - **MS1:** the simulation pipeline and the paper's theoretical conditions. It also converted the authors' Goodreads notebook and checked that the result matched the original.
  - **MS2:** training and evaluation for the four learned recommenders, including tuning and sanity checks.
  - **Final phase:** the experiment and analysis scripts. These scripts can resume interrupted runs and keep results from different code versions separate.
  - **Tests:** unit tests for the simulation code.
- **Running and monitoring.** Claude Code launched the experiments and tracked their progress. It resumed interrupted runs and checked that all results were complete before analysis.

## Yikai Zhang: MS3, collective strategies and externalities (Nov – Dec 2026)

**Tools.** OpenAI Codex.

**What Yikai did.** Yikai led MS3, building on the models and experimental pipeline from MS1 and MS2.

- **Experiment scope and priorities.** Yikai directed the work toward understanding how the collective should act and who is affected. The experiments compared concentrating interactions on one target versus spreading them across multiple items, and placing interactions at different positions in a user's history. They also evaluated effects on participants, target users, and non-participants.
- **Compute and execution decisions.** Yikai provided access to Harvard FASRC and directed the experiment schedule. He prioritized the main MS3 experiments, requested longer GPU allocations to reduce repeated queuing, and decided to proceed with the completed results without making the TIGER extension a dependency.
- **Investigation and interpretation.** Yikai questioned unexpectedly weak TIGER results and requested checks of the implementation and evaluation before interpreting them. He reviewed the main findings through discussions of the experimental setup, metrics, and plots, focusing on what the results meant for users.
- **Team coordination and presentation.** Yikai coordinated the MS4 handoff, clarified whether teammates needed model weights or reproducible code and results, and requested that the summary tables and figures be committed. He also developed and refined the presentation explanations, including concrete examples to explain recommendation spillovers and the participation problem.

**What Codex did.**

- **Code generation.** Codex helped implement and debug the MS3 experiment, evaluation, and plotting scripts, and assisted with documentation and speaker-note drafts.
- **Running and monitoring.** Codex prepared the FASRC environment, launched and monitored experiments, resumed interrupted runs, and organized the outputs for analysis and the MS4 handoff.

## Steven Ge: presentation and report (Nov 30 – Dec 13, 2026)

**Tools.** Claude Code (Claude desktop app), model Claude Opus 5.5.

**What Steven did.** Steven decided the storyline of the talk and the report and which results go in the main text and which in the appendix. He decided that the report states only numbers traceable to files under `results/`, so numbers that appeared on slides but are not in the repository are not used. He edited the slides and speaker notes with the team, assembled the members' sections and contributions, and reviewed the final text.

**What Claude Code did.**
- **Slides.** Built the presentation deck from the team's edited slide file and drafted speaker notes, which the team then edited.
- **Report drafting.** Generated the report skeleton from the repository's results files, drafted the abstract, introduction, discussion and conclusion and the summaries of results sections for the owners to revise, converted the members' AI statements into the report's AI usage section, and fitted the main text to the page limit.
- **Consistency checks.** Traced each number in the report to a results file (recorded next to each claim in the LaTeX source) and checked numbers added by teammates against those files.

**Checks.** In the LaTeX source every claim in the main text names the results file it comes from, and figures are loaded from `results/` unchanged. Steven read the text against those files, and the report compiles with no undefined references or citations.
