# Final report

Workshop-paper style (NeurIPS-like, single column). `main.tex` is a skeleton: every section has
its owner in a `% OWNER:` comment, red `[TODO: …]` text for what still has to be written, and grey
`src` pointers to the file under `results/` that the number or figure comes from. Nothing in the
report should state a number that cannot be traced to one of those files.

## Build

```bash
cd report && tectonic main.tex
```

`tectonic` is installed on Steven's machine; `pdflatex main && bibtex main && pdflatex main && pdflatex main`
works too. Figures are loaded from `../results/` directly, so no copying is needed for figures that
are already in the repository. Formatting is the NeurIPS 2025 style (`neurips_2025.sty` in this
folder, loaded with the `[final]` option so author names show). The first-page foot line is set to
the course, not a NeurIPS track. If the course hands out another year's style file, swap the `.sty`
and the `\usepackage` line; nothing else depends on it.

## Section owners

| Section | Owner | Draws on |
|---|---|---|
| Abstract, 1 Introduction, 2 Related work, 6 Discussion, 7 Conclusion | Steven | slides 1–2, 14–15 |
| 3 Model (setting, players, payoffs, equilibrium concepts) | Chris, with Kaijie for payoff definitions | slide 3, `experiments/final_participation_game.py`, `final_defense_game.py` |
| 4 Experimental setup | Kaijie | slide 4, `configs/`, `results/ms2/summary.md` |
| 5.1 Reproduction, 5.2 Architecture and mechanism | Kaijie | `results/ms1*`, `results/ms2*` |
| 5.3 Collective strategy | Calvin (Yikai) | `results/ms3`, `results/ms2_kuairec_overlap`, `results/final_prefix` |
| 5.4 Externalities | Calvin, numbers from Kaijie | `results/final_participation_game`, `results/final_defense/.../game` |
| 5.5 Participation game | Kaijie (numbers) + Chris (equilibrium analysis) | `results/final_participation_game` |
| 5.6 Platform's reply | Chris (theory) + Kaijie (defense sweep) | `results/ms4_theory`, `results/final_defense` |
| 5.7 Generative retrieval | Kaijie | `results/final_tiger` |
| Contributions, AI statement | everyone writes their own lines; Steven assembles | — |
| Appendix tables | Kaijie and Calvin | `results/*/summary.md`, `exports/*.csv` |

## Figures still missing from the repository

The slide deck uses five figures that are not under `results/`: `fig2_success_vs_size`
(slide 5), `d_side_effects` (slide 8), `d_thresholds` (slide 9), `fig6_platform_response`
(slide 12) and the TIGER reach/log-prob figure (slide 13). Kaijie: please add the plotting script
and PNG/PDF for each under `report/figures/` so the report can cite them and they can be regenerated.

## Requirements checklist (from the course brief)

- [ ] Workshop-paper format; length within the limit the course states (TODO: confirm the page limit)
- [ ] Every statistical claim says what was averaged over (seeds, targets), the interval type (95% t-CI or ±1 s.e.) and that comparisons are not multiplicity-adjusted
- [ ] Course concepts named where they are used: Stackelberg leader–follower, learner's best response, algorithmic collective action, public goods / free-riding, price of anarchy, correlated equilibrium, mechanism design, no-regret learning
- [ ] Per-member contributions section
- [ ] Extensive AI usage statement (tools, what for, what was checked by hand)
- [ ] The 380e vs 38e thresholds (slides 9 and 13) are reconciled: say explicitly that one uses welfare-based B and the other reach-based B
- [ ] Limitations section covers: one-shot retraining, single-stage recommender, grid equilibria, proxy preferences, narrow two-tower regularization range, TIGER grid size
- [ ] References checked (the `.bib` has TODO notes on unverified entries)

## Timeline

- Presentation: 8 or 10 December 2026 (slides frozen 7 December)
- Report: due after the presentation (TODO: exact date). Suggested: section drafts in by the
  day after the talk, Steven integrates, one round of comments, submit.
