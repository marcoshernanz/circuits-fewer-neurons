# Learning rates at and above the optimum

Task names and measures are defined in `experiments/tasks/README.md`. `dn` is the determiner task of the paper, a template seed is the paper's prompt set, λ is the weight decay, and η is the peak learning rate.

Below this paragraph, everything down to "As run" was written before the launch, except the section marked as added after it. Result: the claim of question 1 holds; the answers are in "Results". Two more seeds at η = 9.6e-3 were run the same day: "Second launch", near the end.

Five more runs of the recipe of experiment 3 (`experiments/mechanism/`; 153M parameters, 2.5B tokens, cosine, 4,768 steps). They test the claim that the learning rate sets circuit size where the loss cannot explain it: between two learning rates that reach the same loss at the same weight decay, and above the best learning rate, where the loss gets worse.

## Runs

| run | cell | what it adds |
|---|---|---|
| `s4_wd0.1_lr2.4e-3`, `s5_wd0.1_lr2.4e-3` | λ = 0.1, η = 2.4e-3 | seeds 4–5; the cell then has five seeds, like λ = 0.1, η = 4.8e-3 |
| `s2_wd1.0_lr2.4e-3`, `s3_wd1.0_lr2.4e-3` | λ = 1, η = 2.4e-3 | seeds 2–3 of a cell that has one run |
| `s1_wd0.1_lr9.6e-3` | λ = 0.1, η = 9.6e-3 | a new cell, twice the highest learning rate tried at λ = 0.1 |

- Same code, arguments, seeds (initialization and data order) and checkpoints as the grid of experiment 3 (`experiments/mechanism/run.sh`). One run per instance.
- Scored on the instance as before: SVA-PP, SVA-RC and greater-than on all 24 checkpoints, four template seeds on the last three.
- Scored afterward on a laptop (Apple M4), with `experiments/tasks/score_stored.py` and `EDGE=1`: the nine tasks of `experiments/tasks/` on the final checkpoint, four template seeds, and the checks on neuron sizes and removal cost.
- Checkpoints and logs: the public bucket `hf://buckets/marcoshernanz/wd-circuit-sparsity`, under `edge/runs/NAME` and `edge/hosts/e{1..7}`. Local results: `experiments/edge/results/`. The earlier analyses do not read these runs unless `EDGE=1` is set, so their tables stay as recorded.

## Measures

- **k** of a task on a run: as in `experiments/tasks/` (k50 at the source position, geometric mean over four template seeds; a run counts for a task if accuracy is at least 0.85 on clean and corrupted prompts on every template seed). Greater-than by its own measure, as before.
- **Rule index** of a run: the geometric mean of its k on `dn`, `gender`, `bracket` and greater-than. These are the four tasks that follow the learning rate and are not at a floor. `verb` is left out (weak, and one run fails its gate); SVA is left out (at its floor of about 14 neurons in all these cells) and reported separately. A run that fails the gate on one of the four has no index. (Added after the results: the paper's main count leaves out greater-than. On the three rules, the two comparisons fixed in advance give 2.67 (1.60 to 4.43) and 3.03 (1.87 to 4.91) (paper §5.2). The paper's Table 7 reports the values below, which include greater-than.)
- **Fact index** of a run: the geometric mean of its k on `capital`, `language` and `city`.
- Ratios between cells: Welch's test on ln k, 95% interval, as in the earlier analyses. Where both cells have the same seeds, the paired ratio is also reported.

## Questions and rules

**1. The same loss at the same weight decay.** λ = 0.1, η = 2.4e-3 over η = 4.8e-3, five seeds each.
- Condition: the mean final losses of the two cells differ by less than 0.005 nat (now 3.160 and 3.158; the step from η = 1.2e-3 to 2.4e-3 is 0.034).
- **The claim holds** if the ratio of the rule index has its 95% interval above 1.
- A test on the new runs alone: each of the two has a rule index above the largest of the five runs at η = 4.8e-3 (35 neurons).
- Per task: the ratio and its interval for `dn`, `gender`, `bracket`, greater-than, `verb`, SVA-PP and SVA-RC, and how many of the first four are resolved.

**2. Above the optimum at λ = 1.** η = 1.2e-3 (five seeds) over η = 2.4e-3 (three seeds).
- Condition: the loss at η = 2.4e-3 is worse, with the interval of the difference away from zero.
- **Greater-than follows the learning rate above the optimum** if the ratio has its interval above 1.
- The rule index, `dn`, `gender`, `bracket` and SVA: ratio and interval, no rule.

**3. Are the very large fact circuits at λ = 1, η = 2.4e-3 a property of the cell?** The mean fact index at λ = 1, η = 1.2e-3 is 471 neurons; seed 1 at η = 2.4e-3 has 7,091. (Added after the results: the stored table gives 472. The thresholds below were set from 471.)
- **Of the cell** if both new seeds have a fact index of at least three times 471 (1,413).
- **Of the run** if both are below twice 471 (942).
- **Mixed** otherwise.
- Then the slope of ln k on ln η over the grid is computed again for each fact task with the three runs of the cell, with and without the run at η = 9.6e-3, by the rule of `experiments/tasks/` (a task follows the learning rate if the interval is below zero).

**4. Twice the highest learning rate at λ = 0.1.** η = 9.6e-3, one run, against the five runs at η = 4.8e-3.
- If it diverges, that is the answer: 9.6e-3 is outside the stable range.
- Loss: lower than every one of the five (3.152–3.162), within their range, or worse than every one.
- Each task and both indices: below the smallest of the five, within their range, or above the largest.
- More seeds at η = 9.6e-3 would be proposed only if its loss is lower than every run at η = 4.8e-3.

## What was known when this was written

Final checkpoints, geometric means (per-seed values in brackets where they matter).

| | λ = 0.1, η = 2.4e-3 (3 seeds) | λ = 0.1, η = 4.8e-3 (5) | λ = 1, η = 1.2e-3 (5) | λ = 1, η = 2.4e-3 (seed 1) |
|---|---|---|---|---|
| final loss | 3.160 | 3.158 (3.152–3.162) | 3.160 | 3.182 |
| rule index | 52 (52, 50, 53) | 20 (17, 35, 20, 14, 20) | 46 (51, 56, 27, 65, 41) | 51 |
| `dn` | 75 | 46 | 72 | 138 |
| `gender` | 39 | 10 | 41 | 79 |
| `bracket` | 33 | 14 | 22 | 22 |
| greater-than | 72 (21, 149, 116) | 27 | 69 | 27 |
| `verb` | 1,134 | 188 (4 runs) | 182 | 760 |
| SVA-PP | 17 | 16 | 12 | 15 |
| fact index | 1,451 | 1,073 (925–1,224) | 471 | 7,091 |

- Question 1 on the eight runs there are: rule index 2.55× (1.68–3.86). Per task: `gender` 4.1× (1.2–14.2), `bracket` 2.4× (0.65–8.8), greater-than 2.7× (0.23–31), `dn` 1.6× (0.48–5.6), SVA-PP 1.10× (0.69–1.75).
- **The rule index was defined after seeing these eight runs.** For them the question is post hoc. The two new runs are the test fixed in advance.
- Question 2 on seed 1: greater-than is 2.5× smaller at η = 2.4e-3. `dn` and `gender` are 1.9× larger, `bracket` the same, and the rule index 0.91×.
- The training loss of seed 1 at λ = 1, η = 2.4e-3 has no spike (largest rise between two logged steps 0.12, at step 500), so its large fact circuits do not come from a visible instability.

## Predictions

1. **The claim holds.** Index ratio between 2 and 3. Both new runs have an index above 35. `gender` and `bracket` are resolved; greater-than is above 2× but may stay unresolved, since seed 1 has 21 neurons against 149 and 116; `dn` is 1.3–2× and unresolved. SVA is at its floor in both cells (0.8–1.3×). The fact circuits stay 1.2–1.5× larger at η = 2.4e-3.
2. **The loss is worse at η = 2.4e-3, and only greater-than follows the learning rate there** (about 2.5× smaller, resolved). The rule index does not fall further (ratio between 0.6 and 1.4, interval includes 1). SVA stays at its floor (0.7–1.3×).
3. **Of the cell** (held with about two chances in three). The spread of the fact circuits between seeds is small everywhere else (SD of ln k 0.15–0.24), and a 15× jump in one run by chance would be more than ten of those.
4. **The run trains** (about 70%) **and its loss is worse than every run at η = 4.8e-3.** Greater-than is at or below 20 neurons. The rule index is within the range of the five runs at η = 4.8e-3 (14–35), not below it. The fact index is above the largest of the five (1,224); this one is a guess.

## What the answers change

- **Question 1 holds:** the paper's equal-loss evidence is a pair within one weight decay at five seeds on a pooled measure, next to the pair across weight decays. This is the form of the claim that neither the loss nor λ can explain.
- **Question 1 fails** (interval includes 1): the claim "apart from the loss" rests on the pair across weight decays and on the curves through training, and must be worded that way.
- **Questions 2 and 4** set the range of the claim. If the circuits stop shrinking above the best learning rate, the claim is "up to the best learning rate", and the last doubling (2.4e-3 to 4.8e-3 at λ = 0.1) is where it ends.
- **Question 3** decides how the fact tasks are described: "fact circuits become very large above the best learning rate" (of the cell) or "one run is an outlier" (of the run).

## Limits known in advance

- Question 2 has three seeds against five, and questions 3 and 4 rest on two runs and one.
- The two cells of question 1 are both at or near the best loss. That the loss is equal is what makes the comparison clean, and also means it says nothing about learning rates below the optimum.
- One model size, one dataset, one training length.

## Added after the launch, before any result (2026-11-12, 08:20 UTC; training was at step 300 of 4,768)

While the runs trained, a check on the stored curves showed that k50 misreads the fact tasks at the higher learning rates (`experiments/tasks/README.md`, part D): the neurons at the source position hold only 0.5–0.7 of a fact there, so the 0.5 threshold sits just under the ceiling of the curve. The 7,091 neurons of the fact index at λ = 1, η = 2.4e-3 are mostly that; with k_cap (half of the curve's ceiling, the ceiling counted as at most 1) the same run has 1,026 against 444 in the cell below.

- The questions, rules and predictions above stay as written and are answered with k50.
- `analyze.py` also reports each new run's ceilings and repeats every question with k_cap (its section 6). For `dn`, `gender` and `bracket` k_cap is k50, and greater-than is measured that way already, so the rule index is the same number.
- What question 3 then asks with k_cap, stated now: do the new seeds at λ = 1, η = 2.4e-3 have a low ceiling (seed 1: 0.53) and a fact index of about twice the cell below (seed 1: 2.3×)? Prediction: yes to both, ceilings below 0.7.
- On the eight runs of question 1 that exist, the fact index with k_cap is 1.56× larger at η = 2.4e-3 than at 4.8e-3 (1.44–1.68), the direction of the rule tasks. Prediction for the two new runs: a fact index with k_cap above the largest of the five runs at η = 4.8e-3.

## As run (2026-11-12)

- Five `g7e.4xlarge` GPU instances, one run each, launched 08:06 UTC. Training ran 08:10–11:26 UTC at about 212k tokens a second. Every instance scored its run, copied it to the bucket and powered off by 11:28. No interruption and no error.
- The nine tasks and the checks were scored on the laptop, 11:33–13:06 UTC (180 scorings, none failed).
- Two follow-ups were then scored on the laptop, 13:09–13:45 UTC: `capital`, `language` and `dn` at steps 500, 1000, 2000 and 3000 of the three runs at λ = 1, η = 2.4e-3 and of the run at η = 9.6e-3, and the last position on the five new final checkpoints (`POSNS=last`), template seed 0.
- `python experiments/edge/analyze.py` writes `results/edge.md` and `figures/edge.{pdf,png}`. `EDGE=1 python experiments/tasks/robust.py` writes `experiments/tasks/results/robust_edge.md` (ceilings and measures with the new runs in).

Two changes to the analysis after the results came in:

1. **A curve that stays below 0.5 has no k50.** This happens in `s3_wd1.0_lr2.4e-3`: `capital` on three of four template seeds (ceilings 0.50–0.51) and `verb` on all four (0.44–0.46). The first version of `analyze.py` dropped such a run from the task, as `experiments/tasks/analyze.py` does, and printed "fails the gate", which it does not (accuracy is 1.00). Now it prints "no k50", the run keeps its ceiling and its k_cap, and for question 3 its fact index is a lower bound, with 16,384 (the largest k on the curves) in place of each missing k50. `robust.py` has the same change; one earlier run gains a `verb` k_cap there (36 runs instead of 35; the slope of `verb` with k_cap is −1.06 (−1.43 to −0.69), was −1.13).
2. **Section 7 of `results/edge.md`** was added after the results: the two columns of the grid by learning rate, the same loss on the two sides of the optimum, and the loss as a covariate.

## Results

![Final loss and circuit size against the peak learning rate](figures/edge.png)

The new runs (k50; geometric mean over four template seeds):

| run | final loss | rule index | `dn` | `gender` | `bracket` | greater-than | SVA-PP | SVA-RC | fact index | fact index, k_cap | fact ceiling |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `s4_wd0.1_lr2.4e-3` | 3.158 | 44 | 81 | 49 | 20 | 46 | 29 | 28 | 1,010 | 488 | 0.79 |
| `s5_wd0.1_lr2.4e-3` | 3.162 | 61 | 78 | 72 | 54 | 46 | 49 | 103 | 1,598 | 575 | 0.73 |
| `s2_wd1.0_lr2.4e-3` | 3.178 | 16 | 38 | 2 | 21 | 39 | 16 | 22 | 4,909 | 1,127 | 0.59 |
| `s3_wd1.0_lr2.4e-3` | 3.179 | 25 | 74 | 5 | 37 | 27 | 13 | 15 | no k50 | 1,156 | 0.56 |
| `s1_wd0.1_lr9.6e-3` | 3.196 | 9 | 13 | 4 | 5 | 18 | 7 | 8 | 1,731 | 252 | 0.64 |

Every run passes the accuracy gate on every task (lowest accuracy 0.89, on `dn`).

**1. The same loss at the same weight decay: the claim holds.**

- Condition met: final loss 3.1598 at η = 2.4e-3 and 3.1579 at η = 4.8e-3, difference +0.0019 (−0.0027 to +0.0065).
- Rule index: 52 against 20 neurons, **2.55× (1.70–3.84)**; paired by seed 2.55× (1.69–3.85). Per run: 52, 50, 53, 44, 61 against 17, 35, 20, 14, 20.
- Both new runs (44 and 61) are above the largest run at η = 4.8e-3 (35). This is the part fixed before any of its data existed.
- Per task: `gender` 4.83× (1.56–14.9) and `bracket` 2.35× (1.15–4.82) are resolved; `dn` 1.67× (0.95–2.93) and greater-than 2.24× (0.86–5.83) are not. `verb` 2.25× (1.07–4.76) with k_cap. SVA-PP 1.50× (0.81–2.77), SVA-RC 1.54× (0.60–3.92).
- Fact index: 1.29× (1.00–1.66) with k50, and 1.57× (1.44–1.70) with k_cap. The two new runs have 488 and 575 with k_cap, above the largest at η = 4.8e-3 (356), as predicted.

**2. Above the optimum at λ = 1: greater-than follows the learning rate; the rest is not resolved.**

- Condition met: final loss 3.1604 at η = 1.2e-3 and 3.1797 at η = 2.4e-3 (3.178, 3.179, 3.182), difference +0.0192 (+0.0147 to +0.0238).
- Greater-than: 69 against 30 neurons, **2.26× (1.39–3.68)**.
- Rule index 1.68× (0.51–5.61). `dn` 0.98× (0.24–4.04) and `bracket` 0.86× (0.20–3.68) do not move. `gender` has 79, 2 and 5 neurons in the three runs at η = 2.4e-3, so its ratio says nothing (4.2×, 0.07–239).
- SVA-PP is 0.81× (0.66–0.99): slightly larger at the higher learning rate, where the loss is worse. SVA-RC 0.85× (0.57–1.26).

**3. The fact circuits at λ = 1, η = 2.4e-3: of the cell.**

- Fact index with k50: 7,091 (seed 1), 4,909 (seed 2) and at least 7,185 (seed 3), against 472 at η = 1.2e-3. Both new seeds are above 1,413.
- With k_cap: 1,026, 1,127 and 1,156 against 444, **2.5× larger** (η = 1.2e-3 over η = 2.4e-3: 0.40×, 0.35–0.46). The fact ceiling is 0.53, 0.59 and 0.56, against 0.94–0.98 in the cell below. Both predictions added after the launch hold.
- So in this cell the neurons at the source position hold about half of a fact, and that half is spread over 2.5 times as many neurons. It is the only cell where a fact circuit is larger than at the lowest learning rates.
- Slopes over the grid with the new runs, k50: `capital` +0.43 (+0.20 to +0.67), `language` +0.49 (+0.24 to +0.74), `city` +0.42 (+0.18 to +0.67). By the rule of `experiments/tasks/` the fact tasks still do not follow the learning rate. With k_cap the fact index has −0.12 (−0.25 to +0.00), against −1.07 (−1.22 to −0.92) for the rule index.

**4. Twice the highest learning rate at λ = 0.1: it trains, the loss is worse, and the circuits are smaller still.**

- No divergence. Final loss 3.196, worse than every run at η = 4.8e-3 (3.152–3.162). By the rule, no more seeds are proposed for tuning.
- Rule index 9, below every run at η = 4.8e-3 (14–35). `dn` 13 (27–70) and `bracket` 5 (10–25) are below every one; `gender` 4 (3–34) and greater-than 18 (17–36) are within the range.
- SVA-PP 7 and SVA-RC 8, below every run at η = 4.8e-3 (10–21 and 10–37). The SVA circuits were taken to be at a floor of about 14 neurons; they are not.
- Fact index 1,731 with k50, above every one (925–1,224); 252 with k_cap, below every one (318–356). The fact ceiling is 0.64.

### Predictions against results

| | predicted | found |
|---|---|---|
| 1 | the claim holds, ratio 2–3 | holds, 2.55× |
| 1 | both new runs above 35 | 44 and 61 |
| 1 | `gender` and `bracket` resolved; greater-than above 2× and maybe unresolved; `dn` 1.3–2× and unresolved | as predicted (4.83×, 2.35×; 2.24× unresolved; 1.67× unresolved) |
| 1 | SVA 0.8–1.3× | 1.50× and 1.54×, unresolved: **outside the range** |
| 1 | fact circuits 1.2–1.5× larger at η = 2.4e-3 | 1.29× |
| 2 | loss worse at η = 2.4e-3; greater-than about 2.5× smaller, resolved | +0.019; 2.26×, resolved |
| 2 | rule index ratio 0.6–1.4, interval includes 1 | 1.68× (0.51–5.61): the interval includes 1, **the estimate is outside the range** |
| 2 | SVA 0.7–1.3× | 0.81× and 0.85× |
| 3 | of the cell | of the cell |
| 3, k_cap | ceilings below 0.7, fact index about twice the cell below | 0.56–0.59, 2.5× |
| 4 | trains; loss worse than every run at η = 4.8e-3 | both |
| 4 | greater-than at or below 20 | 18 |
| 4 | rule index within 14–35, not below | 9: **wrong, the circuits shrank further** |
| 4 | fact index above 1,224 | 1,731 |

The two misses on the rule tasks go the same way: the circuits kept shrinking above the best learning rate by more than predicted.

### Beyond the questions (not fixed in advance)

**The column λ = 0.1 over 16× of learning rate.** The loss falls, flattens and rises; the rule circuits shrink at every step.

| η | runs | final loss | rule index | SVA-PP | `verb`, k_cap | fact index, k_cap | fact ceiling |
|---|---|---|---|---|---|---|---|
| 6e-4 | 5 | 3.265 | 164 | 63 | 568 | 559 | 0.99 |
| 1.2e-3 | 3 | 3.194 | 82 | 29 | 286 | 561 | 0.90 |
| 2.4e-3 | 5 | 3.160 | 52 | 24 | 268 | 524 | 0.74 |
| 4.8e-3 | 5 | 3.158 | 20 | 16 | 119 | 334 | 0.73 |
| 9.6e-3 | 1 | 3.196 | 9 | 7 | 36 | 252 | 0.64 |

- **The same loss on the two sides of the optimum.** η = 1.2e-3 (three runs, loss 3.193–3.197) and η = 9.6e-3 (one run, 3.196) end at the same loss, 8× apart in learning rate. The run at η = 9.6e-3 is below every run at η = 1.2e-3 on every measure: rule index 9 against 82 (41–143), 9.6×; `dn` 10×, `gender` 12×, `bracket` 12×, greater-than 5.5×, SVA-PP 4.3×, SVA-RC 5.6×, `verb` 7.9×, fact index with k_cap 2.2×. One run on one side.
- **The fact circuits at λ = 0.1** do not move up to η = 2.4e-3 (559, 561, 524) and shrink above it (334, 252), while their ceiling falls from 0.99 to 0.64.
- **The column λ = 1:** rule index 234, 154, 46, 27 and fact index with k_cap 710, 547, 444, 1,102 at η = 3e-4, 6e-4, 1.2e-3, 2.4e-3; fact ceiling 1.00, 0.98, 0.97, 0.56.

**The loss as a covariate.** Least squares of ln k on ln η, ln λ and the final loss over the 41 grid runs (`results/edge.md`, section 7).

| measure | R², loss alone | R², ln η and ln λ | ln η, with the loss in the fit | final loss, per 0.01 nat |
|---|---|---|---|---|
| rule index | 0.55 | 0.86 | −1.06 (−1.30 to −0.82) | +0.00 (−0.03 to +0.03) |
| greater-than | 0.41 | 0.77 | −1.04 (−1.30 to −0.78) | −0.02 (−0.05 to +0.01) |
| `verb`, k_cap | 0.39 | 0.57 | −0.96 (−1.44 to −0.47) | +0.01 (−0.04 to +0.07) |
| SVA-PP | 0.78 | 0.61 | −0.24 (−0.51 to +0.02) | +0.11 (+0.08 to +0.14) |
| SVA-RC | 0.72 | 0.65 | −0.44 (−0.75 to −0.13) | +0.09 (+0.05 to +0.13) |

- For the rule index, greater-than and `verb`, the loss adds nothing once the learning rate is in the fit, and the slope on the learning rate stays near −1.
- For the SVA circuits the loss still predicts the final size better than the learning rate does, as experiment 3 found. The five new runs move it toward the learning rate (the slope on ln η with the loss in the fit was −0.01 for SVA-PP and −0.26 for SVA-RC on the 36 runs), and for SVA-RC it is now resolved. The evidence that it is not the loss for SVA is still the curves through training and the switches of experiment 3, plus the one run at η = 9.6e-3.
- Weight decay at a fixed learning rate: the coefficient of ln λ is −0.19 (−0.30 to −0.07) for the rule index, so 10× more weight decay goes with a circuit 1.5× smaller, against about 12× for 10× more learning rate.

### Two follow-ups on the stored checkpoints (after the results)

Template seed 0; `experiments/tasks/results/robust_edge.md`, sections 5 and 6.

**When does the fact curve change at λ = 1, η = 2.4e-3?** `capital` on earlier checkpoints of the three runs, and of the run at η = 9.6e-3 (step 500 fails the accuracy gate everywhere).

| cell | measure | step 1000 | step 2000 | step 3000 | end |
|---|---|---|---|---|---|
| λ = 1, η = 2.4e-3 (3 runs) | ceiling | 0.65 | 0.53 | 0.51 | 0.54 |
| | k_cap | 347 | 682 | 897 | 1,285 |
| λ = 1, η = 1.2e-3 (3 runs) | ceiling | 1.00 | 1.00 | 0.99 | 0.98 |
| | k_cap | 244 | 304 | 381 | 448 |
| λ = 0.1, η = 9.6e-3 (1 run) | ceiling | 0.71 | 0.61 | 0.61 | 0.63 |
| | k_cap | 90 | 130 | 205 | 273 |
| λ = 0.1, η = 4.8e-3 (3 runs) | ceiling | 0.74 | 0.70 | 0.70 | 0.73 |
| | k_cap | 151 | 226 | 300 | 361 |

- **The ceiling is set in the first 2,000 steps, while the learning rate is high, and does not come back when the learning rate decays.** In each of the three runs at λ = 1, η = 2.4e-3 it is 0.60–0.72 at step 1000 and 0.51–0.55 at step 2000.
- **The fact circuit grows through training in every cell at η ≥ 1.2e-3**, by 1.8× to 3.7×. The odd cell is larger from step 1000 (347 against 244 and 151) and grows the most.
- `dn` in the same runs: 103 neurons at step 1000, 44 at step 2000 and 68 at the end at λ = 1, η = 2.4e-3, against 177, 121 and 75 at η = 1.2e-3. So above the best learning rate at λ = 1 the `dn` circuit is smaller for most of training and ends at the same size, which is why question 2 finds no difference at the end. At λ = 0.1, η = 9.6e-3 it has 11 neurons at step 1000 and 13 at the end.

**The neurons at the last token.** Ceiling of `capital` there, mean over the runs of a cell: 0.45 (λ = 0.1, η = 6e-4), 0.32 (2.4e-3, now five runs), 0.28 (4.8e-3), 0.20 (9.6e-3); 0.44 (λ = 1, η = 6e-4), 0.32 (1.2e-3), 0.42 (2.4e-3, three runs).

- At λ = 0.1 the last token's neurons hold less of a fact at every step up in learning rate, the run at η = 9.6e-3 included. The missing part is not there.
- At λ = 1, η = 2.4e-3 they hold more than in the cell below in each of the three seeds on `capital` (0.43, 0.48, 0.35 against 0.38, 0.34, 0.24), and about the same or more on `language` and `city`. So in this cell part of the fact does sit later in the prompt. Three seeds, one template seed.

### What it changes

- **The claim, as it can now be written:** at a fixed weight decay and training length, the peak learning rate sets the size of rule circuits, by about a factor of two per doubling over 16× of learning rate (slope −1.07, 41 runs), on both sides of the best learning rate, and the final loss does not explain it. The equal-loss pair within one weight decay stands at five seeds each (2.55×, 1.70–3.84).
- **The range.** At λ = 0.1 the circuits keep shrinking past the best learning rate (one run). At λ = 1 only greater-than is resolved there. So "also above the best learning rate" holds for greater-than at both λ and for the other rule tasks at λ = 0.1 on one run.
- **SVA.** It is not at a floor, and it is the one task family where the final loss competes with the learning rate. This needs to be stated, with the through-training evidence for it.
- **Facts.** "Fact circuits become very large above the best learning rate" is wrong as a general statement: they are 2.5× larger at λ = 1, η = 2.4e-3 in all three seeds, and smaller at λ = 0.1, η = 9.6e-3. What holds everywhere is that the neurons at the source position hold less of a fact as the learning rate rises (ceiling 1.0 down to 0.56–0.64), and that the learning rate does little to the size of what they do hold (slope −0.12 against −1.07).

### Limits

- One run at η = 9.6e-3. The comparison across the optimum (9.6×) has no interval on that side.
- Three seeds at λ = 1, η = 2.4e-3, and `gender` there spans 2 to 79 neurons.
- What makes λ = 1, η = 2.4e-3 different for facts is not identified. The follow-ups say when (the first 2,000 steps) and that more of the fact sits at the last token there, not why. It is the cell with the largest product of learning rate and weight decay, and the only one above the best learning rate at λ = 1; the design does not separate the two.
- Section 7 and the k_cap reading were not fixed before the runs were designed. The rule index was defined after seeing eight of the ten runs of question 1; the two new runs are the part fixed in advance.
- One model size, one dataset, one training length.

## Second launch: seeds 2 and 3 at λ = 0.1, η = 9.6e-3 (2026-11-12)

This section down to "As run, second launch" was written before the launch. Result: the rule circuits keep shrinking above the best learning rate (2.43×, 1.52–3.89); the three runs at η = 9.6e-3 have a rule index of 9, 10 and 7 against 82 at η = 1.2e-3 (9.9×, 2.45–39.9), but their mean loss is 0.0095 nat lower, more than the 0.005 allowed, so by the rule that comparison is not called equal-loss.

**Why.** The rule of question 4 proposes more seeds at η = 9.6e-3 only if its loss beats η = 4.8e-3, and it does not. They are run for another reason, which came out of the result: η = 1.2e-3 and η = 9.6e-3 at λ = 0.1 end at the same loss on the two sides of the best learning rate, and the one run at 9.6e-3 has circuits 4–12× smaller. That comparison, and "the circuits keep shrinking above the best learning rate", rest on one run.

**Runs.** `s2_wd0.1_lr9.6e-3` and `s3_wd0.1_lr9.6e-3`, as `s1_wd0.1_lr9.6e-3` (jobs `e6.txt`, `e7.txt`). The cell then has seeds 1–3, the same seeds as λ = 0.1, η = 1.2e-3. Scored as the first five. `analyze.py` reads them in its section 8 only, so sections 1–7 stay as recorded.

**Questions and rules.** Measures as above: the rule index with k50; `verb` and the fact index with k_cap.

5. **The same loss on the two sides of the optimum:** η = 1.2e-3 over η = 9.6e-3, three seeds each.
   - Condition: the mean final losses differ by less than 0.005 nat (now 3.194, and 3.196 for seed 1).
   - **Holds** if the ratio of the rule index has its 95% interval above 1 (Welch on logs; the ratio paired by seed is reported next to it).
   - On the new runs alone: each has a rule index below the smallest of the three runs at η = 1.2e-3 (41).
   - If the condition fails, the ratio is reported with the loss difference next to it and is not called an equal-loss comparison.
6. **Above the optimum:** η = 4.8e-3 (five seeds) over η = 9.6e-3 (three).
   - Condition: the loss at η = 9.6e-3 is worse, with the interval of the difference away from zero.
   - **The rule circuits keep shrinking above the best learning rate** if the ratio of the rule index has its interval above 1.
7. Reported without a rule: each task's ratio for both comparisons; SVA-PP of each run against the smallest run at η = 4.8e-3 (9.6); the fact index with k_cap and the fact ceiling; the fits of section 7 with the two runs in.
8. A run that diverges is reported as such, and the comparisons use the runs that finish. With one new run the rules of 5 and 6 are applied to two runs at η = 9.6e-3.

**What is known.** Seed 1 at η = 9.6e-3: loss 3.196, rule index 9, SVA-PP 7, fact index with k_cap 252, fact ceiling 0.64. η = 1.2e-3: rule index 94, 143 and 41 by seed (geometric mean 82). η = 4.8e-3: 17, 35, 20, 14, 20. The comparisons of 5 and 6 were chosen after seeing seed 1; the two new runs are the part fixed in advance.

**Predictions.**
- Both runs train (about 90%), with a final loss of 3.19–3.20. The condition of 5 is met and that of 6 too.
- Each new run has a rule index between 6 and 14. So 5 holds, with a ratio of 6–12× and a lower bound above 2, and both runs are below 41.
- 6 holds (about 70%): the ratio is about 2×, but with three runs against five and a spread of 14–35 at η = 4.8e-3 the interval may reach 1.
- SVA-PP is 5–10 in both runs, so below or at the smallest run at η = 4.8e-3.
- Fact index with k_cap 220–290, fact ceiling 0.60–0.68.

**What the answers change.** If 5 holds, the paper can state the equal-loss comparison across the best learning rate with an interval, next to the one within the flat part (question 1). If the new runs come out near η = 4.8e-3 (rule index 14–35), seed 1 was a low draw: "keeps shrinking above the best learning rate" is dropped at λ = 0.1 and the claim ends at the best learning rate.

### As run, second launch (2026-11-12)

- Two `g7e.4xlarge` GPU instances, launched 19:33 UTC. Training ran 19:41–22:57 UTC at about 213k tokens a second. Both scored their run, copied it to the bucket and powered off by 23:00. No interruption and no error.
- The nine tasks and the checks were scored on the laptop, 23:08–23:47 UTC (72 scorings, none failed).
- `python experiments/edge/analyze.py` writes section 8 of `results/edge.md`. The part of section 8 under "Added after the results" was written after seeing the losses.

### Results of the second launch

| run | final loss | rule index | dn | gender | bracket | greater-than | SVA-PP | SVA-RC | verb (k_cap) | fact index (k_cap) | fact ceiling |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `s1_wd0.1_lr9.6e-3` (first launch) | 3.1963 | 9 | 13 | 4 | 5 | 18 | 7 | 8 | 36 | 252 | 0.64 |
| `s2_wd0.1_lr9.6e-3` | 3.1820 | 10 | 19 | 2 | 10 | 33 | 13 | 15 | 32 | 153 | 0.65 |
| `s3_wd0.1_lr9.6e-3` | 3.1756 | 7 | 19 | 2 | 3 | 16 | 12 | 14 | 105 | 234 | 0.65 |

Both runs pass the accuracy gate on every task (lowest: `dn` 0.91).

**5. The same loss on the two sides of the optimum: the condition is not met, so this is not an equal-loss comparison.**
- Final loss: 3.1942 at η = 1.2e-3 and 3.1846 at η = 9.6e-3. The side above the optimum is 0.0095 nat lower (interval −0.034 to +0.015); the rule allowed 0.005. Seed 1 turned out to be the worst of the three seeds at η = 9.6e-3.
- Rule index, η = 1.2e-3 over η = 9.6e-3: 82 against 8, 9.89× (2.45–39.9); paired by seed 9.89× (3.47–28.2). The interval is above 1. Both new runs (10 and 7) are below the smallest run at η = 1.2e-3 (41).
- By task: `dn` 7.6× (3.3–17.8), `gender` 22.7× (3.8–134), `bracket` 11.8× (1.4–99.6), greater-than 4.7× (1.5–15.2), SVA-PP 2.8× (1.1–6.9), SVA-RC 3.8× (1.8–7.9), fact index with k_cap 2.7× (1.5–4.8); `verb` with k_cap 5.8× (0.8–43) is not resolved.
- What can be said: at a loss that is slightly lower, not equal, the rule circuits above the optimum are about ten times smaller.

**6. Above the optimum: the rule circuits keep shrinking.**
- Condition met: the loss at η = 9.6e-3 is worse than at η = 4.8e-3 by 0.0268 nat (+0.0026 to +0.0509).
- Rule index, η = 4.8e-3 over η = 9.6e-3: 20 against 8, **2.43× (1.52–3.89)**; paired over seeds 1–3 2.76× (1.32–5.77). **Holds.**
- By task: `dn` 2.7× (1.7–4.5) and `gender` 4.0× (1.1–14.3) are resolved; `bracket` 2.5× (0.8–7.6), greater-than 1.3× (0.6–2.7), SVA-PP 1.5× (0.7–3.1), SVA-RC 1.6× (0.8–3.3), `verb` with k_cap 2.4× (0.7–8.8) and the fact index with k_cap 1.6× (0.8–3.1) are not.

**7. Without a rule.**
- SVA-PP by run: 6.9, 13.5, 12.5. The two new runs are above the smallest run at η = 4.8e-3 (9.6), so seed 1 was a low draw on this task. SVA shrinks from η = 1.2e-3 to 9.6e-3; from 4.8e-3 to 9.6e-3 it is not resolved.
- Facts: fact index with k_cap 252, 153, 234 (geometric mean 208) and fact ceiling 0.64, 0.65, 0.65. The column λ = 0.1 is now 559, 561, 524, 334, 208 by learning rate: flat up to η = 2.4e-3, smaller at and above the best learning rate.
- Fits over the 43 grid runs (ln k on ln η and ln λ; then with the final loss added):

| measure | R², loss alone | R², ln η and ln λ | ln η | ln λ | ln η with the loss | final loss, per 0.01 nat |
|---|---|---|---|---|---|---|
| rule index | 0.50 | 0.89 | −1.09 (−1.22 to −0.95) | −0.19 (−0.30 to −0.07) | −1.09 (−1.29 to −0.90) | −0.00 (−0.03 to +0.02) |
| greater-than | 0.40 | 0.78 | −0.87 (−1.03 to −0.72) | −0.19 (−0.33 to −0.06) | −0.93 (−1.16 to −0.70) | −0.01 (−0.04 to +0.02) |
| SVA-PP | 0.78 | 0.59 | −0.85 (−1.09 to −0.62) | −0.27 (−0.47 to −0.08) | −0.27 (−0.49 to −0.06) | +0.10 (+0.08 to +0.13) |
| SVA-RC | 0.72 | 0.64 | −0.95 (−1.19 to −0.72) | −0.31 (−0.51 to −0.11) | −0.45 (−0.70 to −0.19) | +0.09 (+0.06 to +0.12) |
| `verb` (k_cap) | 0.39 | 0.60 | −1.02 (−1.30 to −0.74) | −0.25 (−0.49 to −0.02) | −0.93 (−1.33 to −0.53) | +0.02 (−0.04 to +0.07) |
| fact index (k_cap) | 0.17 | 0.38 | −0.19 (−0.32 to −0.07) | +0.06 (−0.04 to +0.17) | −0.21 (−0.39 to −0.03) | −0.00 (−0.03 to +0.02) |

  Against the 41 runs: the rule index is unchanged (slope −1.07 before, loss coefficient +0.00). On SVA-PP the learning rate now has a resolved slope with the loss in the fit (−0.27; it was −0.24, −0.51 to +0.02), and the loss still carries most of it. The fact index with k_cap now has a resolved slope (−0.19; it was −0.12, −0.25 to +0.00), about a sixth of that of the rule index; by task (`experiments/tasks/results/robust_edge.md`) `capital` −0.16 (−0.29 to −0.03), `language` −0.19 (−0.31 to −0.06), `city` −0.24 (−0.35 to −0.12).

### Predictions against results, second launch

| prediction | result | |
|---|---|---|
| both runs train | both trained | held |
| final loss 3.19–3.20 | 3.182, 3.176 | missed |
| the condition of 5 is met | 0.0095 nat apart | missed |
| the condition of 6 is met | +0.027 (+0.003 to +0.051) | held |
| each new run has a rule index of 6–14 | 10, 7 | held |
| ratio of 5 is 6–12× with a lower bound above 2; both runs below 41 | 9.9× (2.45–39.9); both below | held |
| 6 holds, ratio about 2× | 2.43× (1.52–3.89) | held |
| SVA-PP 5–10 in both runs | 13.5, 12.5 | missed |
| fact index with k_cap 220–290 | 153, 234 | one of two |
| fact ceiling 0.60–0.68 | 0.65, 0.65 | held |

The circuit sizes came out as predicted. What we got wrong is the loss: we took seed 1's loss as typical of the cell, and it is the worst of three.

### The loss on the two sides of the optimum (added after the results)

Not fixed in advance; section 8 of `results/edge.md`, last part.

- **The loss at η = 9.6e-3 varies between seeds two to five times more than in the other cells** (3.176–3.196, a range of 0.021; the other cells at λ = 0.1 have ranges of 0.004–0.010). The difference is there at step 500, just after the warmup (validation loss 4.374, 4.318, 4.272 for seeds 1, 2, 3), and shrinks without changing order (3.807, 3.781, 3.768 at step 1000; 3.196, 3.183, 3.176 at the end). There is no later jump in the training loss. The rule index does not follow it: 9, 10, 7.
- **The two cells below the optimum bracket the loss of η = 9.6e-3, and both have much larger rule circuits.** η = 1.2e-3 has a loss 0.0095 higher and a rule index 9.9× larger (2.45–39.9). η = 2.4e-3 has a loss 0.0248 lower (every run there beats every run at η = 9.6e-3: 3.1621 at worst against 3.1756 at best) and a rule index 6.21× larger (4.05–9.53; paired 6.20×, 3.44–11.2).
- The largest rule index at η = 9.6e-3 is 10. The smallest of the 13 runs at λ = 0.1 with η of 2.4e-3 or less is 41, and their losses (3.157–3.267) cover those of the three runs.
- If the loss alone set the rule index, a run above the optimum would have the rule index of a run below it with the same loss: 84, 70 and 64 for the three runs, read off a straight line between the neighboring cells. They have 9, 10 and 7, so 7–10× less.
- Without `gender`, which is down to 2 neurons at η = 9.6e-3 and cannot shrink much more: the geometric mean of `dn`, `bracket` and greater-than is 11, 19, 10, and the three ratios stay resolved (η = 1.2e-3: 7.5×, 2.2–26; η = 2.4e-3: 4.2×, 2.1–8.6; η = 4.8e-3: 2.05×, 1.06–3.99).

### What the second launch changes

- **"The rule circuits keep shrinking above the best learning rate" now holds at λ = 0.1 with an interval** (2.43×, 1.52–3.89, three seeds against five), at a loss that is resolved as worse. Seed 1 was not a low draw on the rule index. By task it is resolved for `dn` and `gender` only.
- **The comparison across the optimum is not an equal-loss comparison.** The equal-loss comparison stays that of question 1 (η = 2.4e-3 against 4.8e-3, 2.55×). What the three runs add is the bracket: a cell with a slightly higher loss and a cell with a clearly lower loss, both below the optimum, both with rule circuits 6–10× larger. No reading in which the loss sets the size fits that.
- **The slope is unchanged:** −1.09 (−1.22 to −0.95) over 43 runs, a factor of 2.1 per doubling; at λ = 0.1 the rule index goes 164, 82, 52, 20, 8 over 16× of learning rate.
- **SVA.** Not smaller at η = 9.6e-3 than at 4.8e-3 within noise. Over the grid the learning rate keeps a small resolved slope next to the loss.
- **Facts.** "The learning rate does little to the size of what the source-position neurons hold" needs a qualifier: below the best learning rate the size does not change (559, 561, 524), at and above it the circuit is smaller (334, 208), and over the grid the slope is −0.19, a sixth of the rule slope. The ceiling result is unchanged (0.65 in all three runs).

### Limits after the second launch

- Three seeds at η = 9.6e-3 and at η = 1.2e-3; the intervals on that comparison are wide (2.45–39.9).
- The bracket, the loss-alone line and the reading without `gender` were chosen after seeing the losses.
- `gender` is at 2 neurons in the two new runs, the smallest value the measure gives in practice, so its ratios there are bounded.
- Above the optimum only λ = 0.1 has runs at 2× the best learning rate; at λ = 1 the one cell above it (η = 2.4e-3) resolves greater-than only.
- One model size, one dataset, one training length.

## How to run

```
ENV="BUCKET=hf://buckets/marcoshernanz/wd-circuit-sparsity/edge" bash experiments/mechanism/fleet.sh launch e1 ZONE experiments/edge/jobs/e1.txt     # e1 ... e5; e6 and e7 for the second launch
B=marcoshernanz/wd-circuit-sparsity/edge bash experiments/mechanism/watch.sh STATEDIR e1 e2 e3 e4 e5
hf sync hf://buckets/marcoshernanz/wd-circuit-sparsity/edge/runs experiments/edge/results --exclude '*.safetensors' --exclude '*.pt' --exclude '*tokenizer*' --exclude 'vocab.json' --exclude 'merges.txt' --exclude 'special_tokens_map.json'
EDGE=1 CHECKS=1 TASKS=dn,gender,bracket,capital,verb,language,city,continent,capital4 python experiments/tasks/score_stored.py 4768 0,1,2,3 'lr9.6e-3|s[45]_wd0.1_lr2.4e-3|s[23]_wd1.0_lr2.4e-3'
python experiments/edge/analyze.py
```

`fleet.sh` starts cloud GPU instances and needs your own account settings (the scripts read them from environment variables); the first two lines document how the runs were made. `hf sync` copies the logs and scores of the runs from the public bucket into `results/`, and `score_stored.py` downloads each final checkpoint from it.
