# MS3 protocol, 2026-11-26

Primary data: KuaiRec, inherited three niche target videos; five independent
training seeds 0–4 for each target. Secondary: three syn_niche worlds, each with
five training seeds. Target/world seed is distinct from training seed.

Heavy collective composition, alpha = 0.01, 0.05 of majority users.
SASRec positions: three events/member, start/random/end, honest control.
Multi-item: six total events/member, one target × six versus three targets × two.
Related set = original target plus two highest category-Jaccard companions,
tie-broken by honest training popularity distance. Matched control = original
target plus two category-disjoint items matched to companions' log popularity.
Do not use held-out preference labels to choose companions. Three-item related
means category-related, never a learned semantic-ID prefix.
Multi-item comparison uses random insertion for SASRec; other models ignore time.
Models: MF, TwoTower, LightGCN, SASRec. Tuned MS2 hyperparameters, fixed update
budget based on honest log (SASRec inherits honest trainable-user budget).
All fits use K=1, resetting initialization/sampling/dropout RNG per condition.
TwoTower uses the same architecture/loss with fixed full-batch sampled steps.

Primary welfare holds honest seen-item mask and ideal DCG denominator fixed
across conditions. Secondary repeats inherited run-specific seen masking.
This avoids attributing removal of low-preference fake targets from candidates
to better recommendations. True preferences are never modified.
Save individual utility/top lists, full checkpoints, training history, hardware,
source digest and job ID. Completion marker is atomic and follows artifacts.

615 individual fits. Analysis: paired intervention-minus-honest differences;
report five-seed confidence intervals separately for each target, then descriptive
averages over targets; no treating different targets as interchangeable seeds.
Primary endpoints: original target-group exposure, group normalized welfare,
participant/nonparticipant welfare deltas, n_worse/Pareto, and multi-item
macro per-target exposure / union-group any-target exposure. Position contrasts
paired within training seed. Keep the initial K=4 pilot separate.
No significance claim from searching for a winning seed or high alpha.

TIGER: bounded feasibility work; proceed to prefix spillovers only after legitimate
content-derived IDs and held-out quality beat popularity on the same split.
If not viable, document the failed gate and retain four core models.

Participant tie-breaking and random insertion seed equal the fixed target/world seed,
held constant across the five independent training seeds. It is recorded separately.
