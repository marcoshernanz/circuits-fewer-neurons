# Experiment 3: tuned learning rates and mechanism

Experiments 1 and 2 are `experiments/pilot/` and `experiments/seeds/` (the "seed experiment"). Measures are defined in `experiments/tasks/README.md` (k50 under "Measure", SVA-PP and SVA-RC under "Notation"). SVA-PP is the paper's agreement task, a template seed is the paper's prompt set, λ is the weight decay, η is the peak learning rate, and a cell is one combination of λ, η, and schedule.

Run 2026-11-09 to 2026-11-10: 54 runs on eight GPUs in about 20 hours. The plan as written before the runs is the text from "Why these questions" to "Amendments before the runs", together with "Analyses on the existing 12 runs", "Time", and "Code changes needed" near the end. "As run" was written while the runs went. The summary that follows (the three questions with their short answers), "Results (2026-11-10)", and "What comes after" were written after the runs.

The seed experiment showed that λ = 1 makes the SVA circuit 2.7× smaller than λ = 0.1 at η = 6e-4 (`experiments/seeds/`). This experiment asks three questions:

1. **Does the effect survive when each λ gets its own best learning rate?**
2. **Which quantity does it follow:** λ, the product ηλ, the effective learning rate η/‖W‖, or the learning-rate decay?
3. **Is the late phase of training enough?**

All three are answered by new runs that share the seed experiment's recipe, initializations and data orders. The new runs pair with the 12 existing ones.

**The answers, in short:**

1. **Inconclusive.** With each λ at its best η, λ = 1 gives a circuit 1.33× smaller (95% CI 0.87–2.02), against 2.80× at η = 6e-4 (seeds 1–5). Most of the effect at η = 6e-4 came from λ = 0.1 being further from its best learning rate.
2. **None of the four views as stated.** η moves circuit size about three times as much as λ does in log terms, and the gap opens without any learning-rate decay. Post hoc, the effective learning rate η/‖W‖ summed over training fits better than η or ∫ηλ, and better than the loss through training; at the final checkpoint the loss fits as well or better (see the stress tests). That is not yet tested by an intervention.
3. **No.** Raising λ to 1 at step 2,000 gives about a quarter of the effect, and lowering it to 0.1 at the same step keeps about half.

## Why these questions

**The learning rate is probably under-tuned.**
- η = 6e-4 is GPT-3-small's value, chosen for a 300B-token horizon. At our 2.5B tokens, published optima for 125–160M models are higher:
  - about 1.3e-3 (Bjorck et al. 2409.19913, Table 9);
  - about 1.7e-3 (DeepSeek's fit, 2401.02954, Eq. 1–2);
  - about 1e-3 (Hägele et al. 2405.18392).
- Bergsma et al.'s timescale τ = 1/(ηλT) (2505.13738) is 3.5 at λ = 0.1 and 0.35 at λ = 1. Their optimum near our tokens per parameter is about 0.2. So the loss-optimal λ at η = 6e-4 is about 1.6, and λ = 1 is the better-tuned model of the two, which fits its 0.05 lower loss.
- A comparison at one learning rate cannot say whether the effect survives tuning each model. Han et al. vary weight decay and learning rate jointly in pretraining (2602.11137 v2).

**Better-trained models may simply have smaller circuits.**
- At λ = 0.1 the circuit also shrinks over training, from 183 neurons at step 1,250 to 66 at the end. The fastest fall is during the LR decay.
- So weight decay deepens a consolidation that happens anyway.
- Our loss-matched comparison (1.86×) has a CI that includes 1. A λ = 0.1 run at a higher learning rate, with lower loss, separates "lower loss" from "more decay".

**The mechanism views make different predictions:**
- (a) A norm penalty at a stationary point: set by λ, approached at rate ηλ (Lyu et al. 2311.18817; the AdamW fixed point in Wang & Aitchison 2405.13698).
- (b) A timescale or dose view: set by ∫ηλ after the task is learned (Wang & Aitchison; Kosson et al. 2305.17212).
- (c) The effective learning rate η/‖W‖ (D'Angelo et al. 2310.04415; 2608.24814).
- (d) An interaction with LR annealing (2310.04415; Bergsma et al. 2502.15938, App. C.6).

**What the existing runs already rule out or suggest:**
- η alone cannot be the cause: the two runs share η and differ 2.7×.
- Per-neuron weight norm does not pick out the circuit. At λ = 1 the top-16 SVA neurons sit at the 62nd–72nd percentile of norm within their layer, against about the 50th at λ = 0.1, and no neuron dies. So the circuit is not simply what is left after decay shrinks other neurons.

## Arms

All runs use the seed experiment's recipe unless stated (`experiments/seeds/run.sh`): 153M Llama-style, 2.5B FineWeb-Edu tokens, AdamW (0.9, 0.95), 10% warmup, cosine to 0.1×. The 24 checkpoints and scoring are unchanged.

**A. Switches from the saved states** (seeds 1–5; branches from `state_step{N}.pt`):

| arm | branch | steps run | runs |
|---|---|---|---|
| A1 | λ = 1 → 0.1 at step 2,000 | 2,768 | 5 |
| A2 | λ = 0.1 → 1 at step 2,000 | 2,768 | 5 |
| A3 (optional) | λ = 1 → 0.1 at step 1,250, before any gap | 3,518 | 5 |

At step 2,000 the per-seed ratio is about 1.2×. At step 1,250 it is 1.0×.

**B. η × λ grid** (seeds 1–3, from scratch):

| arm | η | λ | ηλ | purpose |
|---|---|---|---|---|
| B1 | 1.2e-3 | 0.1 | 1.2e-4 | best LR for λ = 0.1 |
| B2 | 2.4e-3 | 0.1 | 2.4e-4 | best LR for λ = 0.1 |
| B3 | 3e-4 | 1 | 3e-4 | best LR for λ = 1 |
| B4 | 1.2e-3 | 1 | 1.2e-3 | best LR for λ = 1 |
| B5 | 1.2e-3 | 0.5 | 6e-4 | same ηλ as (6e-4, 1) |
| B6 | 3e-4 | 2 | 6e-4 | same ηλ as (6e-4, 1) |

With the existing (6e-4, 0.1) and (6e-4, 1) arms, there are 8 cells and 30 runs.

**C. Schedule** (seeds 1–3): warmup–stable–decay. The LR is held at 6e-4 to 80% of training, then decays linearly to 0.1× (Hägele et al. find a 20% cooldown matches cosine). λ ∈ {0.1, 1}, 6 runs. The checkpoints of the stable phase are the constant-LR arm.

## Predictions

The numbers are the final SVA-PP k50 ratio against the λ = 0.1 run of the same seed. At η = 6e-4, λ = 1 gives 2.7×.

| view | A2: 0.1 → 1 | A1: 1 → 0.1 | B: η up at λ = 0.1 | B5 vs B6 (same ηλ) | C: constant-LR phase |
|---|---|---|---|---|---|
| (a) λ, at a stationary point | most of 2.7× | about 1.2× | no change | B6 smaller | gap opens |
| (b) dose ∫ηλ | about 2.2× | about 1.2× | partial shrink | equal | gap opens and grows |
| (c) effective LR η/‖W‖ | about 1.7× | ≥ 1.7× (inherits a small norm) | shrinks | about equal | gap opens |
| (d) annealing × weight decay | partial | partial | small | equal | no gap until the cooldown |

The most diagnostic contrast is the asymmetry between A1 and A2. Views (a) and (b) predict A2 well above A1. View (c) predicts them about equal.

## Outcomes, fixed before the runs

1. **Tuned comparison (primary).**
   - For each λ ∈ {0.1, 1}, the tuned η is the one with the lowest final validation loss, averaged over seeds, among the tested values.
   - Seeds 4–5 are then added to the two tuned cells if they lack them (at most 4 runs).
   - The outcome is the ratio of geometric-mean SVA-PP k50 (4 template seeds, final checkpoint) between the two tuned cells, with a Welch interval on ln k50.
   - **The effect survives tuning** if the ratio is ≥ 1.5× and its 95% CI excludes 1. **It does not** if the ratio is < 1.25×. Otherwise it is inconclusive.
2. **Switch asymmetry.**
   - Per seed, take ln k50 of the λ = 0.1 run minus ln k50 of each branch, giving r_A2 and r_A1. The outcome is the mean of r_A2 − r_A1 over 5 seeds, with a paired t interval.
   - Above 0 with a CI excluding 0 favors (a) or (b) over (c).
3. **λ against ηλ.**
   - Fit ln k50 = α + β ln η + γ ln λ with a seed effect over all 30 grid runs, on the final checkpoint and template seed 0.
   - β ≈ γ favors (b) or (c). β ≈ 0 with γ > 0 favors (a).
   - A U-shape in λ would break the linear fit. So also report each cell.
4. **Annealing.** The ratio between λ = 0.1 and λ = 1 in arm C at the end of the stable phase (step 3,814) and at the end of the cooldown, each over 3 seeds.

Secondary, reported regardless: SVA-RC; the threshold-free concentration; k at thresholds 0.3–0.7; validation loss; weight norms by kind; greater-than; and the generic baseline.

**Power.**
- The seed SD of ln k50 is about 0.15 at λ = 0.1 and 0.5–0.8 at λ = 1. Pairing within a seed does not reduce it (correlation about 0).
- So low-decay cells need about 3 seeds and high-decay cells about 5.
- The switch branches share their first 2,000 steps with their parents, which should reduce the noise. The 30-run regression gives a standard error of about 0.12 for β and γ, against γ ≈ 0.43 implied by the 2.7× per decade of λ.

## Amendments before the runs (2026-11-09)

Written after the code was built and before any run of this experiment. They replace the plan above where they differ.

1. **Bracket cells.** Published optima put the loss-optimal η near the top of both ranges: about 1.7e-3 or more at λ = 0.1 (DeepSeek's fit, with our larger batch), and about 1e-3 at λ = 1 (Bergsma et al.'s τ ≈ 0.2). So each λ gets one more η above its range: (4.8e-3, 0.1) and (2.4e-3, 1). Each starts with seed 1 only.
2. **Order.** Wave 1 is seed 1 of all eight new grid cells, one per GPU. After one run length, the loss landscape and the stability of the highest rates are known, while seeds 2–3 still lie ahead.
3. **The tuned rule, made exact.**
   - Final validation loss is `val_loss` in the step-4,768 checkpoint.
   - A bracket cell is extended to seeds 2–3 if its seed-1 loss is the lowest seed-1 loss at its λ. Otherwise it stays a one-seed cell: it is reported and used in the regression, but it is not a candidate. The seed spread of final loss is about 0.0015 (seeds 1–5 at η = 6e-4), far below the gaps expected between η values a factor of 2 apart.
   - The tuned η of each λ is the candidate with the lowest mean final loss over seeds 1–3. If that is the highest η tested, it is reported as the edge of the range; there is no further step.
   - The two tuned cells are completed to seeds 1–5.
   - **Seed 0 is left out of every comparison in this experiment.** It is the pilot, and its data order differs (file order). The primary ratio uses seeds 1–5 in both cells.
4. **Warmup–stable–decay.** The cooldown starts at step 3,750 (78.6% of training) rather than 3,814. The stable phase then ends exactly at a checkpoint step of the cosine runs and at a state save. The C runs keep `state_step3750.pt` for later branches, for example a cooldown with another λ. Outcome 4 compares the arms at step 3,750 and step 4,768. The step-3,750 checkpoint of the C runs is also scored with template seeds 1–3.
5. **Same-λ re-runs.** Seeds 1–5 at λ = 1 and seeds 1–2 at λ = 0.1 are repeated from their step-2,000 state with the same λ. This measures how far k50 moves when a run is repeated from the same state, because GPU arithmetic is not exactly reproducible and training can amplify small differences. That is the noise floor of the switch contrast, and a check on whether the seed spread at λ = 1 is partly chaos rather than initialization. They run only if the smoke test shows that two GPU runs from the same state differ. (It did: a same-λ branch of seed 1 at λ = 1 matched its parent's loss to 1e-5 after 10 steps, but the gap grew about tenfold every 20 steps, to 4e-3 by step 2,100. So all five λ = 1 seeds are re-run, not two.)
6. **A3 is conditional.** The switch 1 → 0.1 at step 1,250 runs only if A1 keeps most of the effect: a geometric-mean ratio of at least 1.5× against λ = 0.1 over seeds 1–5. If A1 loses the effect, the late phase is needed and an earlier switch tells nothing new.
7. **Compute.** 43 jobs (118.4 GPU-hours) in the first plan, plus up to about 30 GPU-hours of follow-ups (tuned seeds 4–5, bracket seeds 2–3, A3), about 17–20 hours on 8 GPUs.

## As run

- **Smoke test (2026-11-09, one `g7e.4xlarge`, 25 minutes).** Five short jobs: two same-λ branches and one 1 → 0.1 switch from seed 1's step-2,000 state (100 steps each), 100 steps of the (4.8e-3, 0.1) cell, and a 100-step WSD run. Every job trained, was scored, was backed up and verified, and the instance powered itself off.
  - The branches kept the parent's learning rate and ∫ηλ. The switch recorded λ 1 → 0.1 in `branch.json`, and its weight norms grew faster (`gate_proj` 64.1 against 61.7 at step 2,100).
  - The grid run's warmup reached 1.0e-3 at step 100, as 4.8e-3 · 100/477 should. The WSD run held 6e-4 to its decay start, then fell linearly.
  - The two same-λ branches differed (amendment 5).
- **Launch (2026-11-09).** g1–g8, the eight instances (job lists in `jobs/`), started: g1–g7 at 13:59 UTC, and g8 at 14:03. Training settled at about 212k tokens/s, so a full run takes about 3.3 hours.
- **Wave 1 (finished 17:22 UTC).** Final validation loss of seed 1 in each cell. The η = 6e-4 values are the seed experiment's seed-1 runs.

  | λ \ η | 3e-4 | 6e-4 | 1.2e-3 | 2.4e-3 | 4.8e-3 |
  |---|---|---|---|---|---|
  | 0.1 | | 3.2639 | 3.1929 | 3.1621 | **3.1594** |
  | 0.5 | | | 3.1660 | | |
  | 1 | 3.3730 | 3.2115 | **3.1611** | 3.1821 | |
  | 2 | 3.3424 | | | | |

  - η = 6e-4 was far from the loss optimum at both λ, by 0.10 at λ = 0.1 and 0.05 at λ = 1. The seed spread of final loss is about 0.0015. At their best η, the two λ reach nearly the same loss (3.159 and 3.161).
  - No run diverged, including (4.8e-3, 0.1).
  - **Bracket rule.** At λ = 0.1, the bracket cell (4.8e-3) has the lowest seed-1 loss, so it gets seeds 2–3 and becomes a candidate. At λ = 1, the bracket cell (2.4e-3) does not, so it stays a one-seed cell.
  - **Ahead of the tuned rule.** At λ = 1, η = 1.2e-3 leads 6e-4 by 0.05, about 30 times the seed spread, so it will be the tuned cell. Its seeds 4–5 were added at this point. At λ = 0.1, the choice between 2.4e-3 and 4.8e-3 (0.003 apart) waits for seeds 2–3.
  - Seeds 2–3 of (4.8e-3, 0.1) were put right after the running branch on g6 and g7 (`fleet.sh insert`). Seeds 4–5 of (1.2e-3, 1) were appended to g8 and g1.
- **Interim look at k50, wave 1 (seed 1 only; post hoc, no decision uses it).** Final SVA-PP k50, geometric mean over template seeds 0–3:

  | λ \ η | 3e-4 | 6e-4 | 1.2e-3 | 2.4e-3 | 4.8e-3 |
  |---|---|---|---|---|---|
  | 0.1 | | 66 | 31 | 15 | 10 |
  | 0.5 | | | 19 | | |
  | 1 | 174 | 24 | 13 | 14 (step 4,500) | |
  | 2 | 229 | | | | |

  - Circuit size falls steeply with η: about 2× per doubling at λ = 0.1, and 7× from 3e-4 to 6e-4 at λ = 1. Across λ at a fixed η the drop is smaller (2.4–2.7× per decade at η = 6e-4 and 1.2e-3), and at η = 3e-4, λ = 2 is not smaller than λ = 1.
  - **At each λ's best η the gap closes.** λ = 0.1 at 2.4e-3 or 4.8e-3 gives 15 or 10, against 13 at λ = 1 and 1.2e-3. With one seed, this suggests that much of the 2.7× at η = 6e-4 comes from λ = 0.1 being further from its optimal η. Seeds 2–5 decide (outcome 1).
  - It is not a matter of loss alone. λ = 0.1 at 4.8e-3 already has k50 ≈ 11 at step 1,000 (loss 3.71), while λ = 0.1 at 6e-4 ends at 66 with loss 3.26.
  - SVA-RC k50 follows SVA-PP (10–15 at the best η, 98 and 68 at η = 6e-4). The generic-neuron k50 does not (about 13k–23k, rising with η if anything). So the effect is specific to the agreement circuit, not a global change in how sparse the network is.
- **A1 and the A3 rule (A1 finished 19:19 UTC).** A1 (λ 1 → 0.1 at step 2,000) ends with k50 34, 95, 34, 16 and 32 for seeds 1–5, against 66, 53, 68, 55 and 77 at λ = 0.1 throughout, and 24, 43, 23, 11 and 23 at λ = 1 throughout. The geometric-mean ratio against λ = 0.1 is 1.77× (95% CI 0.75–4.14; seed 2 goes the other way). That is above the 1.5× threshold of amendment 6, so **A3 runs**: λ 1 → 0.1 at step 1,250, seeds 1–5, from the seed experiment's `state_step1250.pt`. It was appended to g2, g3, g4, g5 and g8 (2.4 hours each).
- **The tuned η at λ = 0.1 (00:30 UTC, 2026-11-10).** Final loss over seeds 1–3: 3.1570 at 4.8e-3 (3.1594, 3.1592, 3.1523) and 3.1597 at 2.4e-3 (3.1621, 3.1597, 3.1573). 4.8e-3 is lower in each seed. 1.2e-3 is about 0.035 higher on seeds 1–2, and its seed 3 (still training) cannot close that gap, since seeds of the same cell differ by about 0.002. So **4.8e-3 is the tuned η at λ = 0.1**, at the top of the tested range. Its seeds 4–5 were appended to g6 and g7.
- **Same-λ re-runs are near copies, not new samples.** After the early divergence seen in the smoke test, the re-runs of seeds 3 and 4 at λ = 1 stay within about 1e-3 in loss and 0.01% in weight norm of their originals. Final k50 on template seed 0 still differs for seed 3 (22.0 against 29.1), though not for seed 4 (10.6 for both). So part of k50's checkpoint-to-checkpoint jumpiness is the measurement's sensitivity, and the λ = 1 seed spread (SD 0.5 in ln k50) is not chaos after step 2,000.
- **End of the run (10:21 UTC, 2026-11-10).** The last instance powered off about 20.4 hours after the launch. All 54 jobs were trained, scored and backed up.
  - The scores, logs and per-checkpoint training states (norms, loss, learning rate) of every run are in `results/` (63 MB, no weights). The checkpoints are in the public bucket `hf://buckets/marcoshernanz/wd-circuit-sparsity`, under `mechanism/runs/`.
- **Job lists.** `jobs/g1.txt` to `g8.txt` are the job lists of the eight instances, written by `plan.py`, and `jobs/smoke.txt` is that of the smoke test. The jobs added during the run are in the lists: seeds 2–3 of (4.8e-3, 0.1) right after the second job on g6 and g7, the others at the end. So the count and hours in the first line of each list are those of the first plan. Run names are `sSEED_wdλ` followed by `_lrη`, `_wsd`, or `toλ'_atSTEP` for a switch or re-run. A branch's `--parent` is the saved state it starts from, as a path in the bucket (for example `seeds/s1_wd1.0/state_step2000.pt`).

## Results (2026-11-10)

- **Runs.** 54 new runs: 26 in the grid, 15 switches, 7 same-λ re-runs and 6 with the warmup–stable–decay schedule. All finished and were fully scored, and none diverged. With the seed experiment's runs of seeds 1–5, the analysis reads 64 runs.
- **Where the numbers are.** `results/summary.md` (written by `analyze.py`) has the outcomes fixed before the runs. `results/posthoc_efflr.md` (written by `posthoc_efflr.py`) has the post hoc analysis. `results/peak_or_sum.md` (`peak_or_sum.py`, post hoc, written later): held against cosine at the same peak, and the peak learning rate against time at the peak, for the rule tasks; it also reads the later runs at other sizes and at η = 9.6e-3.
- **k50** is SVA-PP at the final checkpoint, as the geometric mean over template seeds 0–3 and then over seeds, unless stated.

### The grid

![Loss and circuit size over the grid, the switches, the re-runs and the schedule arm](figures/mechanism.png)

Top row: final loss and k50 against η, and k50 against ηλ. Bottom row: k50 through training for the switches, the re-runs against their originals, and the two schedules.

C is the summed effective learning rate, defined under "Post hoc" below. Concentration is the threshold-free measure (mean of min(necessity, sufficiency) over k = 16–256; higher means fewer neurons carry the effect).

| λ | η | seeds | final loss | k50 | SD of ln k50 | SVA-RC k50 | concentration | C |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 6e-4 | 5 | 3.2652 | 62.9 | 0.16 | 97.1 | 0.509 | 0.0089 |
| 0.1 | 1.2e-3 | 3 | 3.1942 | 29.4 | 0.42 | 45.0 | 0.593 | 0.0136 |
| 0.1 | 2.4e-3 | 3 | 3.1597 | 17.4 | 0.19 | 19.4 | 0.662 | 0.0180 |
| 0.1 | **4.8e-3** (tuned) | 5 | 3.1579 | 15.8 | 0.34 | 19.1 | 0.720 | 0.0229 |
| 0.5 | 1.2e-3 | 3 | 3.1652 | 13.0 | 0.34 | 14.2 | 0.711 | 0.0181 |
| 1 | 3e-4 | 3 | 3.3747 | 176.9 | 0.06 | 210.8 | 0.356 | 0.0068 |
| 1 | 6e-4 | 5 | 3.2122 | 22.5 | 0.50 | 42.1 | 0.625 | 0.0140 |
| 1 | **1.2e-3** (tuned) | 5 | 3.1604 | 11.9 | 0.11 | 15.4 | 0.759 | 0.0237 |
| 1 | 2.4e-3 | 1 | 3.1821 | 14.6 | — | 18.3 | 0.731 | 0.0367 |
| 2 | 3e-4 | 3 | 3.3422 | 136.6 | 0.66 | 175.0 | 0.404 | 0.0095 |

- **The learning rate moves circuit size far more than λ does.** At λ = 0.1 the circuit is 4.0× smaller at η = 4.8e-3 than at 6e-4. At λ = 1 it is 15× smaller at 1.2e-3 than at 3e-4. Across λ at η = 6e-4 the difference is 2.8×.
- **There is a floor near 12–16 neurons.** No cell is below 11.9, and going past the best η at λ = 1 does not shrink the circuit further (14.6 at 2.4e-3, one seed).
- **The large seed spread at λ = 1 belongs to η = 6e-4.** The SD of ln k50 is 0.50 there and 0.11 at the tuned η. The spread is largest in the cells that sit on the steep part of the curve.

### Outcome 1: the tuned comparison (primary)

- **Tuned η.** By mean final loss over seeds 1–3, λ = 0.1 is best at 4.8e-3 (3.1570, against 3.1597 at 2.4e-3), which is the highest η tested. λ = 1 is best at 1.2e-3 (3.1610, against 3.2125 at 6e-4).
- **Result: 1.33× (95% CI 0.87–2.02; 5 seeds per cell).** k50 is 15.8 at λ = 0.1 and 11.9 at λ = 1. By the rule fixed in advance this is **inconclusive**: the ratio is between 1.25× and 1.5×, and the CI includes 1.
- **The other measures agree.**
  - Thresholds 0.3–0.7 give 1.18×, 1.23×, 1.33×, 1.33× and 1.32×. At η = 6e-4 they give 1.82× to 2.80×.
  - The concentration difference is +0.039, against +0.116 at η = 6e-4.
  - SVA-RC: 1.24× (CI 0.70–2.21).
- **So most of the 2.8× at η = 6e-4 came from the learning rate.** At that η, λ = 0.1 is 8× below its best η and λ = 1 is 2× below its own. The two tuned cells also end at nearly the same loss (3.158 and 3.160).

### Outcome 2: switching λ at step 2,000

| seed | λ = 0.1 | λ = 1 | A1: 1 → 0.1 | A2: 0.1 → 1 | A3: 1 → 0.1 at step 1,250 |
|---|---|---|---|---|---|
| 1 | 65.6 | 24.0 | 33.5 | 50.6 | 45.5 |
| 2 | 52.6 | 42.9 | 95.4 | 42.2 | 97.9 |
| 3 | 67.5 | 23.0 | 33.9 | 43.7 | 47.7 |
| 4 | 54.6 | 10.6 | 16.4 | 42.7 | 23.2 |
| 5 | 77.3 | 22.8 | 31.9 | 71.7 | 44.9 |
| geometric mean | 62.9 | 22.5 | 35.6 | 49.1 | 46.7 |

- **Ratios against λ = 0.1 throughout:** A1 1.77× (CI 0.75–4.14), A2 1.28× (1.09–1.50), A3 1.35× (0.68–2.68). λ = 1 throughout gives 2.80×.
- **Asymmetry r_A2 − r_A1 = −0.32 (CI −1.19 to 0.54).** It is not above 0, so there is no support for views (a) or (b).
- **The late phase is not enough (question 3).** Raising λ to 1 for the last 58% of training gives about a quarter of the full effect in log terms. Starting at λ = 1 and dropping to 0.1 at the same step keeps about half of it. So the first 2,000 steps matter at least as much as the rest, although the gap is not yet visible at step 2,000.
- **Against the plain run of the same seed, both switches are clear:** A1 is larger than λ = 1 in 5 of 5 seeds (1.58×, paired CI 1.24–2.02), and A2 is smaller than λ = 0.1 in 5 of 5 (0.78×, 0.67–0.92).

### Same-λ re-runs

- Re-runs from the step-2,000 state end as near copies: the same final loss to 1e-4, and the same k50 to 1% in 6 of 7 runs (seed 3 at λ = 1 gives 23.0 and 28.7).
- The re-run SD of ln k50 is 0.00 at λ = 0.1 and 0.07 at λ = 1, against seed SDs of 0.16 and 0.50. So the seed spread is set before step 2,000 (by the initialization and data order), and the switch contrasts are not limited by re-run noise.

### Outcome 3: λ against ηλ

- Over the 36 grid runs: ln k50 = α − (1.03 ± 0.15) ln η − (0.32 ± 0.11) ln λ, with a seed effect (template seed 0). The mean over template seeds 0–3 gives −1.02 and −0.30.
- The two coefficients differ by 0.71 ± 0.13. So circuit size does not follow the product ηλ, and it does not follow λ alone: η counts about three times as much as λ in log terms.
- The two cells with the same ηλ as (6e-4, 1) end far apart: 13.0 at (1.2e-3, 0.5) and 136.6 at (3e-4, 2), against 22.5.

### Outcome 4: annealing

- With the learning rate held at 6e-4, the gap is already open at step 3,750, before the cooldown: 3.03× (seeds 2.62, 5.03, 2.11). At the end it is 2.37× (1.99, 3.34, 1.99).
- So the gap does not need the learning-rate decay. View (d) is contradicted.
- Holding the learning rate high makes both circuits smaller than under the cosine schedule: 0.54× at λ = 0.1 and 0.49× at λ = 1, against the cosine run of the same seed (smaller in 3 of 3 seeds each; both CIs include 1).
- Under the cosine schedule the ratio at step 3,750 is 1.51× (seeds 1–3, template seed 0), so the constant learning rate opens the gap earlier.

### Secondary outcomes

- **The generic baseline does not shrink with η or λ.** Its k50 is 12,000–21,000 neurons and rises with η if anything. So the changes above are specific to the agreement circuit.
- **Greater-than follows η, and at the tuned cells it goes the other way.** Its curve never reaches 0.5 in some cells, so the measure is k at half of its own ceiling.
  - It falls with η at both λ: from 197 (6e-4) to 27 (4.8e-3) at λ = 0.1, and from 202 (3e-4) to 69 (1.2e-3) and 27 (2.4e-3, one seed) at λ = 1.
  - At the tuned cells the λ = 0.1 circuit is the smaller one: 27 against 69 (0.39×, CI 0.25–0.62; smaller in each of the 5 seeds). At η = 6e-4 the ratio is 1.30× (0.78–2.15).
  - Its ceiling also falls with η (0.84 to 0.59), so the measure is less clean than for SVA.
  - The regression of outcome 3 gives −0.90 ± 0.10 for ln η and −0.20 ± 0.07 for ln λ. So greater-than depends on η about as SVA does, and less on λ.
- **Weight norms.** The MLP matrices end with norm 724 at (4.8e-3, 0.1) and 104 at (1.2e-3, 1). The two cells differ 7× in norm and 1.33× in k50, so the norm itself does not set circuit size.

### The outcomes against the predictions

| contrast | result | (a) λ | (b) ∫ηλ | (c) η/‖W‖ | (d) annealing |
|---|---|---|---|---|---|
| A2: 0.1 → 1 | 1.28× | no (most of 2.7×) | no (2.2×) | below (1.7×) | "partial" |
| A1: 1 → 0.1 | 1.77×, wide CI | above (1.2×) | above (1.2×) | yes (≥ 1.7×) | "partial" |
| η up at λ = 0.1 | 4× smaller | no (no change) | more than "partial" | yes | no (small) |
| same ηλ: (1.2e-3, 0.5) against (3e-4, 2) | 13.0 against 136.6 | no (the second smaller) | no (equal) | no (about equal) | no (equal) |
| constant-LR phase | gap opens, 3.0× | yes | yes | yes | no |

- **No view predicted everything.** (a), (b) and (d) are each contradicted by more than one contrast.
- **(c) fits most of it,** and its one clear miss has a known cause. The prediction "about equal" for the two cells of equal ηλ assumed that the weight norm reaches its equilibrium, where η/‖W‖ depends only on ηλ. It does not within 4,768 steps at small ηλ. The measured C of those cells is 0.0181 and 0.0095, which puts them in the observed order.

### Post hoc: what does circuit size follow?

None of this was fixed before the runs. It uses 57 runs (the grid, the switches and the schedule arm of seeds 1–5, without the re-runs).

**The quantity.** AdamW moves each weight by about η per step, whatever the gradient's scale. So η/‖W‖ is the relative change of the weights in one step. C = Σ_t η_t/‖W_t‖, with W the MLP matrices together, is how far the weights have turned over training. Weight decay raises it by keeping ‖W‖ small, and a higher η raises it directly.

![Circuit size against the summed effective learning rate and against loss](figures/efflr.png)

1. **Over runs at the final checkpoint, C and final loss explain k50 about equally well, and η and ∫ηλ worse.**

   | predictor of ln k50 | R² | R² with ln λ added | coefficient of ln λ |
   |---|---|---|---|
   | ln η | 0.42 | 0.51 | −0.25 ± 0.10 |
   | ln ∫ηλ | 0.19 | 0.59 | +0.72 ± 0.12 |
   | ln C (MLP matrices) | 0.71 | 0.77 | +0.09 ± 0.06 |
   | ln C (all matrices) | 0.73 | 0.78 | +0.01 ± 0.06 |
   | final loss | 0.76 | 0.89 | −0.16 ± 0.04 |

   - Given C, λ adds nothing. Given loss, a higher λ still means a smaller circuit.
   - C and loss are correlated at −0.86, so the grid alone cannot separate them. In the grid, loss fits better (R² 0.87 against 0.76).
2. **The switch and schedule runs separate them, in favor of C** (R² 0.50 against 0.28 over those 21 runs). Against the plain η = 6e-4 run of the same seed:

   | run | against | k50 ratio (paired 95% CI) | loss difference | C ratio | k50 moves with |
   |---|---|---|---|---|---|
   | 1 → 0.1 at 2,000 | λ = 1 | 1.58× (1.24–2.02), 5 of 5 | −0.009 (lower) | 0.92 | C |
   | 0.1 → 1 at 2,000 | λ = 0.1 | 0.78× (0.67–0.92), 5 of 5 | +0.001 | 1.09 | C |
   | λ = 0.1, WSD | λ = 1 | 1.15× (0.70–1.87), 2 of 3 | −0.004 (lower) | 0.91 | C |
   | 1 → 0.1 at 1,250 | λ = 1 | 2.08× (1.89–2.28), 5 of 5 | +0.004 | 0.82 | both |

   The run that switches to λ = 0.1 reaches a lower loss than λ = 1 throughout, with a larger circuit in every seed.
3. **Through training, C fits and loss does not.** Over 909 checkpoints from step 1,000 on (template seed 0), ln C gives R² 0.76, validation loss 0.43 and ln step 0.23. Plotted against C, the trajectories of most cells fall close to one curve (figure, bottom left). The η = 3e-4 cells run above it, and (2.4e-3, 1) leaves it at the floor. Plotted against loss they fan out (bottom right): λ = 0.1 at η = 4.8e-3 already has k50 = 27 at step 1,000, with loss 3.70.
4. **What C does not explain.**
   - Both η = 3e-4 cells are 1.5–2.2× above the fit, and (2.4e-3, 1) is 2.7× above it (the floor).
   - Among grid cells matched in C to within 10%, the higher λ has the smaller circuit in three pairs (1.31×, 1.34× and 1.33×; each CI includes 1) and the larger one in the fourth (0.46×; λ = 2 at η = 3e-4). So a residual effect of λ of about 1.3× is possible and unresolved.
   - Greater-than follows η about as well as C (R² 0.59 and 0.55).
   - C was chosen after seeing the data, and the evidence is correlational.

### Post hoc: stress tests of that account

`stress_efflr.py` writes `results/stress_efflr.md`. Like the section above, none of it was fixed before the runs.

1. **At the final checkpoint, loss predicts SVA circuit size better than C.**

   | predictor of ln k50 | R², 57 runs | R², cell left out of the fit | R², cell means | R², grid runs |
   |---|---|---|---|---|
   | ln η | 0.42 | 0.12 | 0.55 | 0.52 |
   | ln Σ η | 0.47 | 0.17 | 0.62 | 0.52 |
   | ln C | 0.71 | 0.67 | 0.79 | 0.76 |
   | final loss | 0.76 | 0.73 | 0.91 | 0.87 |

   - C does predict cells it was not fitted on, so it is not a fit cell by cell.
   - With loss in the fit, C adds nothing over the grid (−0.46 ± 0.29), and loss stays (+9.8 ± 1.8).
   - k50 is steep in loss: about 12 per nat, so 0.1 nat goes with a 3.4× change in circuit size.
2. **The data do not pick out the form of C.**
   - Σ η^p/‖W‖^q fits equally for p = q between 0.5 and 2 (R² 0.70–0.71). The ratio η/‖W‖ matters; its power is not identified.
   - C from any one kind of matrix fits as well as from the MLP (0.68–0.72).
   - Through training, Σ η puts the cells on one curve as well as C does (spread 0.25 against 0.32; loss 0.73; step 0.88). The norm helps only at the final checkpoint.
   - At the same C during training, cells with a higher η have smaller circuits (C = 0.0089: 35 neurons at η = 4.8e-3, 66 at 6e-4, 155 at 3e-4).
3. **SVA circuit size stops falling near 14 neurons.**
   - Over the 22 runs with C below 0.017, ln k50 falls with ln C at a slope of −2.7 ± 0.4.
   - Over the 20 runs above it (6 cells), the slope is −0.2 ± 0.4, and k50 is 14.2 (SD of ln k50 0.26).
   - So the cells differ mainly in how far they got toward a common floor. At η = 6e-4, λ = 1 got further than λ = 0.1.
4. **A residual effect of λ of about 1.3× shows up four ways, none of them independent of the others.**
   - The primary comparison: 1.33× (0.87–2.02).
   - With loss held fixed over the grid: 1.41× smaller per 10× of λ (1.13–1.76).
   - Three of the four pairs matched in C: 1.31×, 1.34×, 1.33×.
   - Among the runs at the floor: 1.27× (t = 2.1).
5. **Task strength does not explain it.** The final logit difference (3.5–4.7) has R² 0.03 with ln k50.
6. **Greater-than behaves differently: it follows the learning rate itself.**

   | fit of ln k over grid runs | SVA-PP | SVA-RC | greater-than |
   |---|---|---|---|
   | loss and ln η: coefficient of loss | +14.1 ± 1.5 | +12.4 ± 1.8 | −1.4 ± 2.0 |
   | loss and ln η: coefficient of ln η | +0.18 ± 0.12 | −0.01 ± 0.15 | −0.85 ± 0.16 |
   | ln η and ln λ: coefficient of ln λ | −0.30 ± 0.11 | −0.33 ± 0.10 | −0.20 ± 0.07 |

   - Given the learning rate, loss says nothing about the greater-than circuit. Given loss, the learning rate says nothing about the SVA circuits.
   - At the highest learning rate the greater-than circuit is set early and stays: at λ = 0.1 and η = 4.8e-3 it has 23 neurons at step 1,500 and 27 at the end. At lower learning rates it keeps falling through most of training and stops well above that (150–200 at η = 6e-4). So "set early" describes the highest η only (see the next section).
   - At a fixed η, a 10× higher λ makes it 1.57× smaller (1.11–2.22). At the tuned cells it is 2.57× *larger* at λ = 1 (t = 4.7), because λ = 1 is tuned at a 4× lower η.
   - Caveat: its measure is k at half of its own ceiling, and the ceiling moves with training (0.84 to 0.59).
7. **Seeds.** The SD of ln k50 within cells is 0.39. No seed is large or small in every cell, and pairing by seed does not reduce the spread. With 5 seeds per cell a comparison detects 1.6–1.9×; with 10, 1.4–1.6×.

**What this leaves of the account.**
- **Holds:** the learning rate is the main lever on circuit size, for both tasks; weight decay at a fixed η acts in the same direction as a higher η; ∫ηλ and the weight norm fail.
- **Does not hold as written:** that C is *the* quantity. For SVA, any measure of how far training has gone does about as well, and loss does better at the end. For greater-than, η itself does better than C.
- **Still separates C from loss:** the switch 1 → 0.1 (lower loss, larger circuit, 5 of 5 seeds), and the trajectories (a high η gives a small circuit early, at a high loss).
- **The simplest reading:** SVA circuits shrink toward a floor as training proceeds, and a higher η or λ gets there sooner. Greater-than circuits shrink more slowly and end at a size that follows the learning rate; only η = 4.8e-3 brings them to about 25 neurons. Two tasks cannot say which is typical.

### Post hoc: the learning rate or the loss?

`lr_or_loss.py` writes `results/lr_or_loss.md`. Not fixed before the runs. Final loss is the best predictor of the final SVA circuit (above), so the first objection to "the learning rate sets circuit size" is that a small circuit only shows a well-trained model. Five checks on the existing runs:

1. **Through training, cells at the same validation loss have very different circuits, ordered by learning rate.**

   | validation loss | SVA-PP: 2× η makes k50 | greater-than: 2× η makes k |
   |---|---|---|
   | 3.6 | 1.78× smaller (10 cells) | 2.18× smaller (7 cells) |
   | 3.45 | 1.86× smaller (10) | 1.94× smaller (10) |
   | 3.3 | 1.43× smaller (8) | 2.07× smaller (8) |
   | 3.2 | 1.07× smaller (6) | 1.83× smaller (6) |

   - Over all checkpoints of the grid cells, loss alone explains little of ln k (R² 0.36 for SVA-PP, 0.16 for greater-than). With ln η and ln λ added it is 0.89 and 0.87, and the coefficient of ln η is −0.95 for both tasks: at a given loss, circuit size goes roughly as 1/η.
   - For SVA the learning rate stops mattering once the loss is near 3.2, where the cells reach the floor. For greater-than it matters at every loss.
   - Caution: the loss during training also depends on the learning rate at that moment (next point), so the same loss is not the same progress.
2. **When the learning rate is decayed, the loss falls and the circuit barely moves.** In the constant-rate runs at λ = 1, the decay after step 3,750 lowers the loss from 3.379 to 3.184, while SVA-PP k50 goes from 17.7 to 14.0 and greater-than k from 73 to 71. Across runs, 0.2 nat of final loss goes with a 10× change in k50.
   - So a worse loss can come with a smaller circuit: the λ = 1 constant-rate run at step 3,750 (loss 3.379, 17.7 neurons) has a 3.7× smaller SVA circuit (2.9–4.7) than λ = 0.1, η = 6e-4 at its end (loss 3.265, 66 neurons).
3. **At the same peak learning rate, holding it longer gives smaller circuits.** Constant-then-decay against cosine at η = 6e-4: SVA-PP 1.6× (λ = 1) and 1.9× (λ = 0.1) smaller (Welch against all cosine runs of the cell; under Outcome 4, the paired ratios of the held schedule over cosine for seeds 1–3 are 0.49× (λ = 1) and 0.54× (λ = 0.1)), greater-than 2.0× (1.3–3.0) at λ = 1 and 1.2× at λ = 0.1. Three seeds, so only the greater-than ratio at λ = 1 has an interval that excludes 1. The peak is not the whole story; how long the learning rate stays high counts.
4. **At the same final loss, the learning rate still sets the greater-than circuit.** Four cells end within 0.01 of the best loss.

   | cell | runs | final loss | SVA-PP | SVA-RC | greater-than |
   |---|---|---|---|---|---|
   | λ = 0.5, η = 1.2e-3 | 3 | 3.165 | 13.0 | 14.2 | 91 |
   | λ = 1, η = 1.2e-3 | 5 | 3.160 | 11.9 | 15.4 | 69 |
   | λ = 0.1, η = 2.4e-3 | 3 | 3.160 | 17.4 | 19.4 | 72 |
   | λ = 0.1, η = 4.8e-3 | 5 | 3.158 | 15.8 | 19.1 | 27 |

   - Greater-than is 2.57× smaller at η = 4.8e-3 than at λ = 1, η = 1.2e-3 (1.62–4.08), at the same loss. SVA is at its floor in all four.
   - Within λ = 0.1, between 2.4e-3 and 4.8e-3, the ratio is 2.68× but not resolved (0.23–31; one of the three seeds at 2.4e-3 has 21 neurons, the others 149 and 116).
5. **The ordering by learning rate holds at every threshold** (`results/summary.md`). At λ = 0.1, from η = 6e-4 to 4.8e-3 the SVA circuit is 1.6× smaller at a threshold of 0.3, 4.0× at 0.5 and 5.4× at 0.7. At 0.7 it still falls between 2.4e-3 and 4.8e-3 (83 to 43), so the floor of 14 belongs to the threshold of 0.5.

**What this adds.** Circuit size is not a readout of the loss. Through training it follows how much learning rate the run has had, and at the end of training the greater-than circuit differs 2.6× between equally good models. What is still confounded: in point 4 the cells also differ in λ, and the within-λ pair is too noisy at 3 seeds.

### What the results mean

- **The seed experiment's claim is shown only at its learning rate.** At η = 6e-4, λ = 1 makes the SVA circuit 2.8× smaller. With each λ at its own best η, the difference is 1.33× with a CI from 0.87 to 2.02, and for greater-than it reverses.
- **Circuit size depends mainly on how training was run, and the learning rate is the stronger lever.** A fixed η across a λ sweep, as in the public sweeps and in `experiments/pilot/` and `experiments/seeds/`, confounds the two.
- **A candidate account:** the circuit becomes compact as the weights' summed relative movement grows, and weight decay matters only through that. It matches D'Angelo et al. (2310.04415), who find that weight decay acts on the loss through the effective learning rate, and Andriushchenko et al. (2210.05337), who find that large steps lead to sparse features. It is not tested by an intervention, and the stress tests above narrow it: the data support "the learning rate, and weight decay through it", not C in particular.

### Limits

- **The tuned η at λ = 0.1 is the edge of the range.** The loss is nearly flat between 2.4e-3 and 4.8e-3 (0.003), so the optimum may lie higher.
- **Five seeds cannot resolve 1.33×.** With the observed spread (SD of ln k50 0.34 and 0.11), about 10 seeds per cell would be needed for a CI that excludes 1 at that ratio.
- **One model size, one dataset, one training length.** Within a longer run, the norm would come closer to equilibrium and C would depend more on ηλ.
- **Seeds 1–3 carry most cells,** and every cell reuses the same initializations and data orders.

## Analyses on the existing 12 runs (planned alongside)

Not run as part of this experiment. More tasks (item 2, with another list of tasks) were later scored on all runs in `experiments/tasks/`. These need no new training.

1. **Estimation noise against seed noise.**
   - Bootstrap the prompts 100 times per final checkpoint.
   - Recompute k50 with resample and zero ablation.
   - Recompute necessity with downstream layers frozen to their clean activations, which removes self-repair (Rushing & Nanda 2402.15390).
   - If the bootstrap SD at λ = 1 is close to its seed SD of 0.5, the seed spread is measurement noise. The 2.7× has to survive every variant.
2. **More tasks.**
   - First screen accuracy on all 12 final checkpoints.
   - Then k50 for anaphor number agreement, determiner–noun agreement, gendered pronouns (non-number), and the SVA variants of Marks et al. 2403.19647 (simple, within and across a relative clause).
   - Predict in advance that number-agreement tasks shrink. If gendered pronouns also shrink, the claim widens beyond number features.
3. **Gradient signal-to-noise, from the saved optimizer states.**
   - AdamW's fixed point sets each weight to about −E[g]/(λ√E[g²]). So strong decay keeps weights in proportion to their gradient's signal-to-noise ratio.
   - A rare feature carried by a busy neuron should then decay away, while specialist neurons keep it.
   - Test this with exp_avg and exp_avg_sq at steps 1,250, 2,000 and 2,750. Did the neurons that leave the λ = 1 circuit have busier gradients than those that stay?
4. **A payoff.**
   - Steer number by clamping the top-k subject neurons. Measure the k needed for 90% flips and the KL divergence elsewhere.
   - Compare the selectivity of ablation at a matched share of the effect removed, not at k50.
   - A residual-direction steering baseline checks whether compactness belongs to the neuron basis.

## Time

This is the plan. The actual time is under "As run".

- **Time.** The runs are independent, so wall time falls with the number of GPUs while the GPU-hours stay the same, as long as every GPU is a `g7e.4xlarge`. Neither the code nor the numerics leave a meaningful per-run speedup: the trainer is already compiled, fused and in bf16 at about 50% of peak, and FP8 or a larger batch would break comparability with the 12 existing runs.

  | GPUs at once | wall time, A1–A2, B, C and the tuned seeds (112 GPU-hours) |
  |---|---|
  | 1 | 4.7 days |
  | 2 | 2.3 days |
  | 4 | 1.2 days |
  | 8 | 0.7 days |
- **Order.**
  1. A first: branches are short and give the first answer within a day, or within 2 hours on 8 GPUs.
  2. Then B2 as a stability probe at η = 2.4e-3. Watch for loss spikes; a diverged run is recorded, not repeated.
  3. Then the rest of B, and C.

## Code changes needed

All of this is done (`train/train.py`, `run.sh`, `fleet.sh`, `watch.sh`, `plan.py`, `score_loop.py`, `analyze.py`, and the tests `test_train.py` and `test_run.sh`). The list is kept as the plan was written.

- **`train/train.py`.**
  - After loading a state, set each group's `weight_decay` to `--wd`. Otherwise a branch silently keeps the old λ.
  - Add `--branch_from PATH` to start from a saved state in a new directory.
  - Add `--schedule wsd` with `--cooldown_frac`.
- **`run.sh`.** Accept per-job η and schedule, and branch jobs.
- **Several instances at once.**
  - Each instance syncs to its own bucket prefix. `run.sh` writes its status files (`TRAINING_DONE`, `ERRORS`, `score_loop.out`) at the top of `~/runs`, so instances sharing a prefix would overwrite each other's. `hf sync` never deletes remote files by default, so run directories themselves would not collide.
  - A launcher starts N spot instances with a job list each. A watcher checks all of them and requeues the jobs of a lost instance.
- **Scorers.** `analyze.py` gains the grid regression and the switch contrast.

## What comes after

Written after the runs. Step 1 was run as `experiments/tasks/` and step 3 as `experiments/edge/`. Steps 2 and 4 were not run. An order written right after the runs was replaced after the stress tests and is not kept.

**The claim to test (revised 2026-11-10, after `lr_or_loss.py`).** **The learning rate sets the size of task circuits in language-model pretraining.**
- A higher learning rate, or one held high for longer, gives circuits up to 15× smaller, and not only because the model is better: at the same loss the circuits still differ.
- Weight decay acts mostly through it. Sweeps of weight decay at a fixed learning rate overstate what weight decay does: at tuned learning rates the effect of λ is at most about 1.3× for SVA and reverses for greater-than.
- Consequences: comparisons of circuits across models or recipes are confounded by the learning rate (Pythia's falls with model size), and the learning rate is a free lever for getting smaller circuits.
- C is kept as one description of "how much learning rate the run has had", not as the claim.
- The direction is expected from work on large steps and sparse features in vision and toy models. What is new is the setting, the causal measure, the comparison at equal loss and the consequence for weight decay.

1. **More tasks on the stored checkpoints (no new training).** Every run's 24 checkpoints are in the bucket with weights (313 GB; the 54 final ones are 17 GB).
   - Question: do circuits usually shrink toward a floor with training (SVA), or keep the size the learning rate set (greater-than)? Two tasks cannot say.
   - Candidates the model may solve: determiner–noun agreement, reflexive number, a/an, gendered pronouns, closing brackets or quotes. Each needs an accuracy gate first.
   - Also a measure of whether size matters: the loss on ordinary text when the circuit's k50 neurons are removed.
   - Two checks against the objection that a high learning rate only makes a few very large neurons: whether the neurons of the small circuits have unusually large activations or weights, and whether the late circuit of a run is a subset of its early one.
2. **A causal test of the effective learning rate (6 runs).** Hold λ fixed and set η_t so that η_t/‖W_mlp,t‖ follows the recorded curve of another run of the same seed, as D'Angelo et al. did for the loss (2310.04415).
   - λ = 0.1 on the curve of λ = 1 at η = 6e-4, and the reverse, seeds 1–3. `train/train.py` needs an option that reads a target curve and sets η_t from the current norm.
   - SVA prediction: λ = 0.1 on the λ = 1 curve ends near 22 neurons, not 63.
   - Greater-than separates η from η/‖W‖: to follow the curve, the λ = 0.1 run needs a higher η than the λ = 1 run had (its norm ends 2.2× larger). If greater-than follows η itself, its circuit ends below that of λ = 1 (about 150); if it follows η/‖W‖, at it.
   - Limits: matching the curve also matches the loss (Liu et al. 2608.24814), so this does not separate C from loss. With 3 seeds it can show a 2× effect, not rule out 1.3×.
3. **Learning rates at and above the optimum (5 runs).** These test the claim directly: does the circuit follow the learning rate when the loss does not improve, or gets worse?
   - η = 9.6e-3 at λ = 0.1, seed 1. The loss SD within a cell is 0.002, so one run tells whether 4.8e-3 is the optimum. Only if the loss is lower do seeds 2–5 follow.
   - Seeds 4–5 at λ = 0.1, η = 2.4e-3. With 5 seeds each, the pair 2.4e-3 against 4.8e-3 has the same λ and the same loss (3.160 and 3.158). Greater-than is 72 against 27 neurons now, unresolved at 3 seeds.
   - Seeds 2–3 at λ = 1, η = 2.4e-3, which is above that λ's optimum. Seed 1 has a worse loss than η = 1.2e-3 (3.182 against 3.160) and a smaller greater-than circuit (27 against 69).
   - Prediction if the learning rate sets the size: greater-than stays 2× or more smaller at the higher η in both pairs, and SVA stays at its floor.
4. **Twice the training length at η = 6e-4 (6 runs).** λ = 0.1 and λ = 1, seeds 1–3, 5B tokens.
   - If SVA circuits shrink toward a floor, the 2.8× gap closes: λ = 0.1 should end below 30 neurons (from 63) and λ = 1 near 14.
   - If greater-than keeps what the learning rate set, its sizes stay near 200 and 150.
   - This tests whether the fixed-η effect of weight decay is a head start that more training removes, and whether training time can stand in for the learning rate. If it can, the claim is that the learning rate sets how fast circuits shrink; if not, that it sets where they end.

**Step 1, 2026-11-11 (`experiments/tasks/README.md`, "Results").**
- Four of five new tasks follow the learning rate. None is at a floor at the same loss, so SVA is the special case. The stored fact (`capital`) grows with the learning rate.
- Weight decay at η = 6e-4 does little to the new circuits. So the second bullet of the claim above becomes: weight decay matters little next to the learning rate, and its fixed-η effect is mostly SVA's.
- Step 3 gains value: its pairs are now measured on eight tasks, and at λ = 1, η = 2.4e-3 the `capital` circuit of seed 1 has 7,309 neurons, which two more seeds would confirm or not.
- Step 2 loses value: it tests how weight decay acts on SVA. Decide on it after step 3.
- Still open in step 1: the new tasks through training, the loss when a circuit is removed, and the two checks on large neurons and subsets.

**Order and gate.** Step 1 first. Then step 3, since it bears on the claim most directly, then step 2. After those: go on to step 4 only if the new tasks follow the learning rate as SVA or greater-than do and step 3 lands near its prediction. If the tasks scatter with no pattern, stop and write up what there is.

**After those:** the key contrast at about 400M parameters (λ = 0.1 and 1 at one η, and each at its best η). It was run in changed form as `experiments/size/`, at λ = 0.1 only.

**Not planned.**
- More seeds at the tuned cells. Ten per cell would detect 1.4×, and a 1.3× effect would not change the claim.
- The smaller-initialization and per-matrix decay probes. They refine C, which is no longer the claim.
