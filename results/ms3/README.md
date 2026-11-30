# MS3 results

Completed **615/615 core fits** and **20/20 held-out quality checks**.
The frozen training-source fingerprint is
`a9d85c89642203e3da09424e82172f51ff10d7244186c3eb48112ccd2f7ef58e`.

## Tables

- [Full numerical report](full_v1/summary.md): per-target intervention summaries.
- [Structured report](full_v1/summary.json): 540 intervention rows, 108 five-seed summary cells, 960 paired-contrast entries, and descriptive honest-training variation.
- [Per-seed intervention metrics](exports/interventions.csv).
- [Summary means and confidence intervals](exports/summary.csv).
- [Paired between-strategy contrasts](exports/paired_contrasts.csv).
- [Honest-training variation](exports/honest_training_variation.csv): dependent seed pairs, not independent replicates.
- [Held-out recommendation quality](exports/quality.csv): four models, five training seeds each; [structured quality metrics](quality_summary.json).
- [Manifest](full_v1/manifest.json) and [protocol record](full_v1/protocol.json): experiment definitions and provenance.

CSV cells are blank where a metric is unavailable. In particular, synthetic experiments do not have the KuaiRec companion-group metrics; the corresponding contrast entries have zero valid seeds, not zero effects.

## Figures

PNG previews and PDF versions are provided in [figures/](figures/).

### SASRec position

Three events per member. Points and 95% Student-t intervals use five training seeds separately for each target/world and participation rate.

![KuaiRec position experiment](figures/position_kuairec.png)

![Synthetic niche position experiment](figures/position_syn_niche.png)

Synthetic welfare uses top-1 utility; KuaiRec uses normalized DCG@10. Their absolute welfare scales are different.

### Fixed-budget multi-item intervention

Six total events per member: one item × six versus three items × two. The upper panels measure exposure of the original target among its original target group. Lower panels use the same fixed related-item beneficiary group across all strategies, including the single-item and matched controls.

![Multi-item experiment at 1% participation](figures/multi_item_alpha01.png)

![Multi-item experiment at 5% participation](figures/multi_item_alpha05.png)

Related items are selected by category similarity. Matched controls are category-disjoint and popularity-matched; these are not semantic-ID prefix experiments.

### Held-out quality

![Held-out recommendation quality](figures/quality.png)

Quality checks use temporal leave-last-out, full-item ranking, and seen-item exclusion. This differs from the welfare protocol and from the TIGER pilot; do not directly rank scores across these protocols.

## Interpretation and scope

- 615 fits comprise 75 honest controls and 540 interventions: KuaiRec SASRec 195, KuaiRec MF/TwoTower/LightGCN 105 each, and synthetic niche SASRec 105.
- Three targets/worlds, five training seeds, heavy participants, and participation rates 1% and 5%.
- Primary welfare fixes the honest seen-item mask and ideal-DCG denominator across strategies.
- No strict Pareto improvement was observed in the 540 tested interventions. This is a finite-grid result, not an impossibility theorem.
- Exposure gains do not imply welfare gains. A loss for the original target does not establish a loss for every beneficiary of a multi-item strategy.
- Confidence intervals describe training randomness within a fixed target/world. They do not establish generalization over all targets, and the many comparisons are not multiplicity-adjusted.
- TIGER has only a lightweight baseline and diagnostic audit, with no prefix intervention results. Its original beam-40 score underestimated exact catalog scoring; the historical quality gate is not evidence that TIGER fails on KuaiRec.

See [MS4_HANDOFF.md](../../MS4_HANDOFF.md) for reusable interfaces and defense-specific controls. MS4 does not require the retained MS3 checkpoints.

## Regeneration

On FASRC, run these commands in a CPU compute allocation from the repository root:

~~~bash
python experiments/ms3_summarize.py
python experiments/ms3_export.py
python experiments/ms3_verify_release.py --deep --require-models
~~~

The summarizer requires the retained per-run JSON/NPZ files and data caches. The exporter uses `full_v1/summary.json` and either the retained `quality_v1/*.json` records or the published `quality_summary.json`. Figures and CSV tables can therefore be regenerated from the published summaries alone. Models are only needed for the optional `--require-models` verification.

Only aggregate tables, figures, and experiment definitions are tracked here. Raw datasets, per-user arrays, checkpoints, and training logs remain on FASRC; no new training is needed to regenerate this report.
