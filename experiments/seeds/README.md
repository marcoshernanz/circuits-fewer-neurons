# Seed experiment: is the SVA gap between λ = 0.1 and λ = 1 bigger than seed noise?

Task names and measures are defined in `experiments/tasks/README.md`. SVA-PP is subject-verb agreement across a prepositional phrase (the paper's agreement task), SVA-RC is agreement across an object relative clause, a template seed is the paper's prompt set, λ is the weight decay, and η is the peak learning rate. Seed 0 is the pilot (`experiments/pilot/`).

Under the decision rule, which was fixed before any result came in, **the effect is real**: at λ = 1 the SVA circuit is 2.67× smaller (95% CI 1.61–4.43), in 6 of 6 seed pairs. Results are [below](#results).

The sections "Why this experiment comes next", "Design", and "Primary outcome and decision rule" and the estimate under "Time" are the plan as written before the runs. "The next experiment, as sketched before the results" was written before the results were in, and its first line was added later.

**As run.** These are the changes from the plan below. Those down to "Extension rule" were made before any new run finished. The later ones are dated, and the post hoc ones touch only secondary outcomes.
- **Hardware.** One `g7e.4xlarge` GPU instance. It runs one training process at a time. Two processes sharing the GPU reached 204k tokens/s together, against 224k for one alone. The runs take about 34 hours in all.
- **Run order.** Seed by seed, λ = 0.1 then λ = 1, so finished pairs accumulate.
- **Checkpoints.** 24 per run: steps 50, 100, 200, 300, 400, 500, 600, 800 and 1,000, then every 250 steps from 1,250 to 4,500, and 4,768.
- **Branch states.** Kept at steps 1,250, 2,000 and 2,750. They must coincide with the 250-step state saves.
- **Training logs.** Also record weight norms by parameter kind every 50 steps, and per tensor at every checkpoint, for the effective-LR follow-up.
- **SVA scoring.** 1,024 pairs to rank neurons, 512 to measure necessity and sufficiency, and a k grid of 2^(i/4) up to the crossing.
- **Relative-clause template.** "The author(s) that the guard(s) saw is/are". The relative-clause noun is plural in half of the pairs, so it acts as an attractor.
- **Template seeds 1–3** are scored for SVA-PP, SVA-RC and greater-than on the last three checkpoints: 4,250, 4,500 and 4,768.
- **Seed 0** is the pilot. Only its final checkpoint exists here, rescored with the same settings. So the secondary "mean of the last 3 checkpoints" outcomes use seeds 1–5 only.
- **Extension rule, now specific.** With 10 pairs, "effect is real" needs at least 8 of 10 above 1. "No effect" stays at most half.
- **Added after the first run (2026-11-08 03:10 UTC), before any new λ = 1 result.**
  - A replication-only secondary: the primary ratio over seeds 1–5 alone. Seed 0 is the pilot, which produced the hypothesis, and it kept the file order of the windows. Seed 1 at λ = 0.1 reached a validation loss 0.035 lower than the pilot's, so the file order is not neutral.
  - The top-neuron overlap is compared with chance only. Different seeds have different initializations, so neuron indices across seeds do not correspond.
- **Added after the first new pair (2026-11-08 06:40 UTC), post hoc, secondary only.**
  - At λ = 1, greater-than necessity tops out near 0.6 even with every final-position MLP neuron included. So its absolute 0.5 threshold sits near the ceiling, and k50 swings between neighboring checkpoints: 585, 2,714 and 1,318 for seed 1.
  - The analysis now also reports the smallest k that reaches half of the curve's own maximum, and the ceiling itself.
  - SVA curves reach about 1.05 in every run, so the primary outcome is unaffected.
- **Added after the third pair (2026-11-08 13:00 UTC), post hoc, secondary only.**
  - **Seed 2 is unstable at the end.** Its λ = 1 run swings between 53 and 172 neurons over the second half, and only drops to 47 at the last checkpoint. All four templates agree, so the fluctuation is in the model, not the measurement. So the analysis also reports:
    - the ratio over a late window of 6 checkpoints, steps 3,500–4,768, with template seed 0;
    - a threshold-free concentration, the mean of min(necessity, sufficiency) at k = 16, 32, 64, 128 and 256.
  - **Exact-ablation ranking** (`exact_k50.py`, `exact_all.sh`). This recomputes k50 on the same pairs, with the top 4,096 candidates re-ranked by the drop in the gap when each one alone is mean-ablated. It tests whether attribution patching ranks better at one λ than the other.
  - **What the exact ranking showed.**
    - It gives larger k50 than attribution almost everywhere. Neurons that matter one at a time are not the ones that matter together.
    - The excess is similar at both λ in seeds 0 and 1. In seed 2 it is much larger at λ = 1: 157–448 against 47–130 neurons.
    - So attribution does not favor λ = 1.
- **Added after the last pair (2026-11-09), post hoc, secondary only.**
  - k at thresholds of 0.3, 0.4, 0.6 and 0.7 instead of 0.5.
  - A loss-matched comparison. λ = 1 ends at a lower validation loss, so it is also compared at the last checkpoint where its loss has not yet dropped below λ = 0.1's final loss.
  - Leave-one-pair-out for the primary outcome.
- **Code.** `run.sh` (queue and backups), `score_loop.py` (scoring as checkpoints appear) and `analyze.py` (decision rule and figures). Everything is backed up to the public bucket `hf://buckets/marcoshernanz/wd-circuit-sparsity`, under `seeds`.

## Results

Full numbers are in `results/summary.md`, made by `python experiments/seeds/analyze.py experiments/seeds/results`. The figure is `figures/seeds.png`.

### Primary outcome: the effect is real

| seed | SVA-PP k50, λ = 0.1 | λ = 1 | ratio |
|---|---|---|---|
| 0 (pilot) | 86.9 | 41.4 | 2.10× |
| 1 | 65.6 | 24.0 | 2.74× |
| 2 | 52.6 | 42.9 | 1.23× |
| 3 | 67.5 | 23.0 | 2.94× |
| 4 | 54.6 | 10.6 | 5.16× |
| 5 | 77.3 | 22.8 | 3.39× |

- **Ratio.** 2.67× (95% CI 1.61–4.43), with 6 of 6 pairs above 1. The SD of the per-seed log ratio is 0.48, close to the 0.4–0.55 assumed in the power analysis. The sign-flip permutation p is 0.031, the smallest possible with 6 pairs.
- **All three conditions hold:** ratio ≥ 1.5×, the CI excludes 1, and at least 5 of 6 pairs are positive. So no extension.
- **Without the pilot.** Seeds 1–5 alone give 2.80× (1.46–5.36), 5 of 5.
- **Leaving out any one pair** gives 2.34–3.12×. The lowest lower bound is 1.33×.

![Seeds](figures/seeds.png)

### Secondary outcomes

| outcome | pairs | ratio λ = 0.1 / λ = 1 | 95% CI | above 1 |
|---|---|---|---|---|
| SVA-PP, mean of last 3 checkpoints | 5 | 2.46× | 1.04–5.81 | 4 |
| SVA-RC, final | 6 | 2.16× | 1.18–3.95 | 6 |
| SVA-RC, mean of last 3 | 5 | 2.14× | 0.95–4.84 | 4 |
| Greater-than k50, final | 6 | 0.67× | 0.33–1.35 | 2 |
| Greater-than, k at half its ceiling, final (post hoc) | 6 | 1.34× | 0.92–1.94 | 5 |
| Generic neuron k50, final | 6 | 0.68× | 0.61–0.77 | 0 |
| SVA-PP relative to generic | 6 | 3.90× | 2.33–6.51 | 6 |

- **The relative-clause template replicates.** It is 2.2× smaller at λ = 1, in 6 of 6 pairs.
- **Not a global sparsification.**
  - The generic next-token baseline needs 1.47× *more* neurons at λ = 1, in every pair (geometric means 17,800 against 12,200).
  - Relative to it, SVA shrinks 3.9×.
  - The public sweeps (`pilots/public-sweeps/`) showed the same pattern: generic up 1.1–1.4×, SVA down about 3.9× relative to it.
- **Greater-than is not clearly smaller.**
  - Raw k50 goes the other way (0.67×), but at λ = 1 its 0.5 threshold sits near the ceiling. The best min(necessity, sufficiency) over all k is only 1.15× higher at λ = 1 (6 of 6 pairs).
  - Measured at half its own ceiling, λ = 1 is 1.34× smaller (5 of 6), but the CI includes 1.
  - λ = 1 is better at the task: the probability difference is 0.68–0.85 against 0.50–0.72.
- **λ = 1 makes circuit size more seed-dependent.** The SD of ln k50 across seeds is:

  | task | λ = 0.1 | λ = 1 |
  |---|---|---|
  | SVA-PP | 0.19 | 0.51 |
  | SVA-RC | 0.13 | 0.62 |
  | greater-than | 0.22 | 0.62 |

  At λ = 0.1, the SVA-PP spread is smaller than the 0.32–0.40 seen across PolyPythias seeds (an earlier pilot, not included in this repository).
- **Paired runs share their circuit.** The top 64 neurons overlap 0.42 on average between λ = 0.1 and λ = 1 of the same seed (0.33–0.47; chance 0.003).
- **λ = 1 also has lower validation loss**, by 0.051–0.054 in every pair: 3.210–3.213 against 3.263–3.267. The pilot, which kept the file order, ends 0.035 higher at both λ, with the same gap.

### Robustness checks (post hoc)

| check | pairs | ratio | 95% CI | above 1 |
|---|---|---|---|---|
| k at min(nec, suf) ≥ 0.3 | 6 | 1.87× | 1.06–3.31 | 5 |
| k at ≥ 0.4 | 6 | 2.49× | 1.64–3.77 | 6 |
| k at ≥ 0.6 | 6 | 2.41× | 1.34–4.35 | 6 |
| k at ≥ 0.7 | 6 | 1.90× | 1.19–3.03 | 6 |
| late window, 6 checkpoints from step 3,500, template seed 0 | 5 | 2.30× | 0.87–6.09 | 4 |
| exact-ablation ranking, final | 6 | 2.17× | 0.69–6.76 | 5 |
| exact-ablation ranking, late window | 5 | 1.90× | 0.45–8.06 | 4 |
| λ = 1 at matched validation loss (step 3,750), template seed 0 | 5 | 1.86× | 0.63–5.49 | 4 |

- **Threshold.** The ratio stays at 1.9–2.5× for thresholds from 0.3 to 0.7, and every CI excludes 1.
- **Threshold-free.** The mean of min(necessity, sufficiency) over k = 16–256 is higher at λ = 1 in 6 of 6 pairs: +0.11 (95% CI +0.05 to +0.17).
- **Seed 2 is the exception, and the cause of every wide interval above.**
  - From 1.3B tokens on, its λ = 1 circuit is *larger* than its λ = 0.1 one at 7 of 10 checkpoints (template seed 0), down to 0.37×. It turns smaller only at the end.
  - Under exact-ablation ranking its λ = 1 run needs 170 neurons against 62, a ratio of 0.36×.
  - In the other 4 trained seeds the ratio stays between 1.5× and 6.3× at every checkpoint from 1.2B tokens on.
  - Under the final-checkpoint measure fixed in advance, seed 2 is positive but small (1.23×).
- **Loss-matched.**
  - λ = 1 reaches λ = 0.1's final loss around step 3,750, where its circuit is still 1.86× smaller (4 of 5, with seed 2 the exception).
  - Over its last 1,000 steps, λ = 0.1's k50 falls only 1.15× (75 to 66) while its loss falls 0.04.
  - So the 0.05 loss gap can account for little of the 2.7× ratio.
- **Ranking.**
  - The exact ranking keeps the direction in 5 of 6 pairs. Ratios per seed: 1.65, 3.35, 0.36, 2.77, 9.96 and 1.86×.
  - So attribution patching does not create the effect.

### When the runs separate

- **Before about 0.9B tokens** the per-seed ratio is about 1 (geometric mean 0.89–1.05).
- **From then on it rises during the learning-rate decay:** 1.3× at 0.9B, 2.1× at 1.3B and 2.8× at the end.
  - 0.9B tokens is where ∫ηλ reaches 0.86 at λ = 1. The pilot separated a little later, after 1.1B tokens (∫ηλ 1.0).
  - Both λ learn the task at the same time: SVA accuracy passes 0.9 at steps 500–800 in every run. The difference is how far the circuit consolidates afterward.
- **The attribution participation ratio** separates earlier, from about 0.6B tokens: 1.5× at 0.66B, against 1.0× up to 0.3B.
- **Weight norm** is 372 at λ = 0.1 against 189 at λ = 1 at the end, with the same value in every seed to within 2.

### What this does and does not show

- **Shown.** At this scale and recipe, raising λ from 0.1 to 1 makes the SVA circuit 2–3× smaller, for both templates, measured on the same pairs and against seed noise. The generic baseline grows at the same time.
- **Not shown:**
  - other model sizes, data, optimizers or LR schedules;
  - any λ other than 0.1 and 1;
  - that the effect holds for circuits beyond SVA (greater-than is unclear);
  - why it happens.
- **Seed noise at λ = 1 is large.** One pair in six showed the reverse for most of the late phase, so single-seed comparisons of circuit size are unreliable at this λ.

## Why this experiment comes next

- **The pilot.** It found SVA k50 1.9× smaller at λ = 1, with the generic baseline not shrinking (`experiments/pilot/`). But it had one seed per λ.
- **Seed noise.** In PolyPythias, SVA k50 varies about 3× across seeds at fixed hyperparameters (SD of ln k50 0.32–0.40; a pilot on the PolyPythia seeds, not included in this repository). So the pilot alone cannot tell the effect from seed noise.
- **Gate.** Every later question needs the effect to be real first: the mechanism, the dose–response and U-shape, scale, and downstream consequences. So this experiment comes first.
- **Generality.** Greater-than did not shrink in the pilot, so this experiment also scores more than one task.

## Design

- **Arms.** λ ∈ {0.1, 1} × seeds 1–5. The pilot is seed 0, so there are 6 seed pairs and 10 new runs.
- **Recipe.** Exactly the pilot's: 153M Llama-style model, 2.5B FineWeb-Edu GPT-2 tokens, AdamW (0.9, 0.95), peak LR 6e-4, 10% warmup, cosine to 0.1×, batch 2¹⁹ tokens.
- **What a seed changes.** Both the initialization and the data order: a seeded permutation of the 1,024-token windows of the same 2.5B tokens. Seed 0 keeps the pilot's order.
- **Pairing.** Within a seed, both λ share the initialization and the data order. The pilot showed paired runs share about half of their top neurons, so the comparison is paired.
- **Checkpoints.** About 28 per run: log-spaced up to step 1,000, then every 200 steps from 1,600 to 4,768. The second half is where the runs separate.
- **Branch states.** Full resumable state (model and optimizer) is saved at steps 1,200, 2,081 and 2,743, for the follow-up's switch and branch arms.
- **Storage.** Every checkpoint and score is backed up to the bucket as the run goes.

### Scoring, per checkpoint

1. **SVA with a prepositional-phrase distractor.** This is the primary task. Changes from the pilot:
   - a finer k grid, 2^(i/4) instead of powers of two;
   - 512 evaluation pairs instead of 192;
   - 4 template seeds on the last 3 checkpoints, 1 elsewhere;
   - the top 1,024 neurons saved.
2. **SVA across an object relative clause** (new scorer, same method). Secondary.
3. **Greater-than** (`experiments/pilot/gt_k50.py`). Secondary.
4. **Generic neuron and head baselines, per-token n50, and induction heads**, as in the pilot. Secondary.

## Primary outcome and decision rule

- **Primary outcome.** For each seed s, r_s = ln k50(λ = 0.1) − ln k50(λ = 1). Here k50 is the SVA-PP k50 at the final checkpoint, averaged as the geometric mean over 4 template seeds. The summary is the geometric-mean ratio exp(mean r_s), with a paired t 95% interval, over the 6 pairs.
- **Effect is real** if all three hold:
  - the ratio is ≥ 1.5×;
  - the 95% interval excludes 1×;
  - at least 5 of 6 pairs have r_s > 0.
- **No effect** if the ratio is < 1.25× or at most 3 of 6 pairs have r_s > 0. Stop the "weight decay shrinks circuits" line. Write it up as a negative result, together with the seed-noise finding for circuit metrics.
- **Anything else is inconclusive.** Add seeds 6–9 (8 runs) and apply the same rule to 10 pairs, with no further extensions.

**Power.** With a seed SD of ln k50 around 0.40 and a positive pairing correlation, the paired SD of r_s should be about 0.4–0.55. A true 1.9× effect then gives t ≈ 3–4 with 6 pairs. A true 1.5× effect lands in the inconclusive band, which the extension resolves.

**Reported regardless, without gating:**
- the same ratio for the last-3-checkpoint mean;
- ratios for SVA-RC and greater-than;
- the SVA ratio relative to the generic neuron baseline;
- the unpaired seed SD at each λ;
- when the trajectories separate, by k50 and by attribution participation ratio;
- top-neuron overlap between paired runs.

## Time

- **Estimate.** About 17 hours on two `g7e.2xlarge` instances, or about 34 hours on one `g7e.4xlarge`.
- **As run.**
  - One `g7e.4xlarge` for 33.1 hours, from 2026-11-07 23:28 to 2026-11-09 08:32 UTC.
  - There was no interruption, and scoring kept pace with training.

## The next experiment, as sketched before the results

It was run, in changed form, as experiment 3 (`experiments/mechanism/`).

- **Dose and U-shape.** λ ∈ {0, 0.3, 3} on 3 of the seeds.
- **λ against ηλ.**
  - (2η, λ/2) and (η/2, 2λ) at the λ = 1 dose, 2 seeds each.
  - If size follows ηλ, the timescale/effective-LR view holds. If it follows λ, a norm-constraint view holds.
- **Effective learning rate.**
  - Run λ = 0 with an LR schedule chosen so η_t/‖W‖ matches the λ = 1 run, as in D'Angelo et al. 2310.04415 and Liu et al. 2608.24814.
  - If that reproduces the small circuit, weight decay acts through the effective learning rate, not as a penalty.
- **Annealing.**
  - Constant LR at λ ∈ {0.1, 1}, with cooldown branches.
  - Bergsma et al. 2502.15938 find weight decay helps the loss only when the LR decays. If the circuit gap also needs the decay, annealing is part of the mechanism.
- **Switch at 45%.** Branch from the saved states, 0.1 → 1 and 1 → 0.1. Does the final circuit follow the λ in force during the second half?
