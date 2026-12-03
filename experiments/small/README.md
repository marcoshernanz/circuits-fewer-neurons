# A third model size

Task names and measures are defined in `experiments/tasks/README.md`. `dn` is the determiner task of the paper, a template seed is the paper's prompt set, λ is the weight decay, and η is the peak learning rate.

The circuits behind the rule index shrink with the learning rate at 90M parameters (rule index with greater-than, slope −0.67, −0.88 to −0.46; on the paper's three rules −0.66), and they shrink where the loss gets worse. The slopes of the three sizes are in order (−0.67, −0.98, −1.38 with greater-than; −0.66, −0.99, −1.47 without); the step from 90M to 153M is not resolved by itself. For the fact circuits both steps are resolved: at 90M they do not shrink at all.

Below this paragraph, everything down to "Checked before launch" was written before any run. "As run" and what follows it were written after.

## Why

The second model size (`experiments/size/`) showed the fall of the rule circuits with the learning rate at 371M parameters and two differences from the 153M model, both found after the runs:
- the rule circuits shrink more steeply with the learning rate: slope −1.38 against −0.98 at the same learning rates, difference −0.40 (−0.69 to −0.12);
- the fact circuits shrink too: slope −0.73 against −0.22, difference −0.51 (−0.70 to −0.33).

Two sizes that differ cannot show a trend. A third size, on the other side of the 153M model, can: if the slope gets steeper as the model grows, the smaller model should have the flattest one. That experiment's plan named this as the step to take if the slopes differed.

## Runs

Eight runs, all at λ = 0.1: η = 6e-4, 2.4e-3, 4.8e-3 and 9.6e-3, seeds 1 and 2.

| | 90M (new) | 153M | 371M |
|---|---|---|---|
| width, layers | 576, 9 | 768, 12 | 1152, 18 |
| heads, key/value heads | 9, 3 | 12, 4 | 18, 6 |
| MLP width | 1536 | 2048 | 3072 |
| parameters | 89.8M | 152.8M | 370.7M |
| parameters outside the embeddings | 31.9M | 75.5M | 254.8M |
| MLP neurons | 13,824 | 24,576 | 55,296 |

- **The model** is the 153M one with width and depth both multiplied by 0.75, as the 371M one is that model times 1.5: the same head size (64) and the same ratios.
- **Everything else is the same** as at 153M: data and data order by seed, 2.5B tokens, 4,768 steps of 524,288 tokens in micro-batches of 64, AdamW, 10% warmup, cosine to 0.1× of the peak, gradient clipping at 1.
- **Checkpoints with weights** at steps 50, 500, 1000, 1500, 2000, 3000, 4000 and 4768, as at 371M.
- **Names:** `d576_sSEED_wd0.1_lrETA`; jobs `jobs/y1.txt` to `y8.txt`; prefix `small/` in the public bucket `hf://buckets/marcoshernanz/wd-circuit-sparsity`, which holds the checkpoints.

**Why these learning rates.**
- 6e-4, 2.4e-3 and 4.8e-3 are the three the 371M runs have, so the slope can be compared across the three sizes over the same range.
- 9.6e-3 is the highest the 153M model was run at (three seeds). With it, the 90M and 153M models are compared over 16× of learning rate, which makes that comparison much tighter. It also shows whether the smaller model trains where the larger one (371M) does not.

**Why two seeds.** As at 371M. Three seeds at three learning rates would cost about the same as this design and compare the 90M model with the 153M one less precisely than two seeds at four.

## Measures

As in `experiments/size/` (`experiments/size/measures.py`), on the final checkpoint, four template seeds. The k grid of `task_k50.py` ends at 8,192 at this size (the largest power of two within two thirds of the neurons).

- **Rule index:** geometric mean of k on `dn`, `gender`, `bracket` and greater-than.
- **Fact index:** geometric mean of k_cap on `capital`, `language` and `city`. Fact ceiling: their mean ceiling.
- **Slope:** of ln k on ln η. "The shared learning rates" are 6e-4, 2.4e-3 and 4.8e-3. At 153M the reference is every run at λ = 0.1 (five seeds at the shared learning rates, three at 9.6e-3).
- **Size of a model** in the fits: its parameters outside the embeddings (31.9M, 75.5M, 254.8M). The embeddings do not grow the same way as the rest, and they are 64% of the 90M model.

The paper's main count leaves out greater-than; its slopes are in `paper/numbers.txt`.

## Questions and rules

1. **Does the rule circuit shrink with the learning rate at 90M?**
   - Fit ln(rule index) on ln η over the six new runs at the shared learning rates.
   - **Holds** if the 95% interval of the slope is below zero.
2. **Does the slope steepen with model size?** Two levels, since the 371M runs already carry part of the answer.
   - (a) **In the order of the sizes:** one fit of the runs of the three sizes at the shared learning rates, ln k = a(size) + (b + c·x)·ln η, with x the logarithm of the model's size. The interval of c is below zero, and the three slopes are in order (90M flattest, 371M steepest).
   - (b) **At each step:** the step from 153M to 371M is resolved already (−0.40, −0.69 to −0.12). The step from 90M to 153M is resolved if the slope at 153M minus the slope at 90M, over the learning rates the two share (all four, if 9.6e-3 trains), has its 95% interval below zero.
   - Verdicts: (b) and c below zero: **holds at each step**. Only (a): **in the order of the sizes, the lower step not resolved**. The slope at 90M resolved as steeper than at 153M: **against a trend**. Anything else: **no trend shown**.
   - (a) alone is weak: if the 90M model had the same slope as the 153M one, it would still pass about half the time, because the 371M runs make c negative. That is why (b) is separate.
   - Reported next to it without a rule: the same without `gender`, which carries much of the difference at 371M.
3. **Do fact circuits follow the learning rate more in larger models?** The same two levels and verdicts as rule 2, for the fact index (k_cap). Reported with it: the fact ceiling by learning rate at the three sizes.
4. **Is it the loss, at 90M?** The two highest learning rates with two finished runs each.
   - Condition: the final loss is worse at the higher learning rate, in both seeds.
   - **Holds** if both runs at the higher learning rate have a smaller rule index than both at the lower one. If the condition is not met, no verdict.
5. **Without a rule:** the rule index at η = 6e-4 as a count and as a share of the MLP neurons (see "What is known"); the slope for each task at the three sizes; SVA; the loss.
6. **If a rule task fails the accuracy gate or has no k50 in one of the new runs,** the rule index is taken over the remaining rule tasks, in all runs of the three sizes, and the output says which.
7. **If η = 9.6e-3 does not train.** A run there is stopped if its loss becomes non-finite, or if its validation loss at step 1000 is above that of the same seed's run at η = 6e-4. If either happens to either seed, both runs at 9.6e-3 are stopped and nothing is run in their place. Rule 2 (b) then uses the three shared learning rates.
8. **A run that diverges later** is reported and left out; rule 1 needs at least four runs.

`analyze.py` implements these rules and was tested on stand-in runs before any run of this experiment existed.

## What is known

At λ = 0.1 (geometric means; 153M over five seeds, three at 9.6e-3; 371M over two):

| | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| final loss, 153M | 3.265 | 3.160 | 3.158 | 3.185 |
| final loss, 371M | 3.069 | 2.979 | 2.990 | does not train |
| rule index, 153M | 164 | 52 | 20 | 8.3 |
| rule index, 371M | 315 | 59 | 17 | |
| fact index (k_cap), 153M | 559 | 524 | 334 | 208 |
| fact index (k_cap), 371M | 1,402 | 531 | 301 | |
| fact ceiling, 153M | 0.99 | 0.74 | 0.73 | 0.65 |
| fact ceiling, 371M | 0.95 | 0.89 | 0.83 | |

- **Slopes at the shared learning rates:** rule index −0.98 (−1.15 to −0.82) at 153M and −1.38 (−1.64 to −1.13) at 371M; fact index −0.22 (−0.33 to −0.11) and −0.73 (−0.85 to −0.62). At 153M over the four learning rates: −1.05 (−1.18 to −0.92) and −0.32 (−0.44 to −0.20).
- **Where the two sizes differ is η = 6e-4.** There the larger model's rule circuits have twice the neurons, about the same share of its MLP neurons (0.57% against 0.67%). At 2.4e-3 and 4.8e-3 the counts are the same or lower. If a circuit takes a share of the network at a low learning rate, the 90M model has about 90 neurons there; if it takes a number of neurons, about 164.
- **A line through the two slopes** against the logarithm of the size gives −0.70 for the rule index at 90M and +0.14 for the fact index.
- **Accuracy:** `dn` is the rule task nearest the gate of 0.85 (lowest 0.88 at 153M, 0.89 at 371M). The other rule tasks are at 0.96 or above.

Nothing is known about the 90M model. It has not been trained.

## Predictions

- **Speed:** 300–370k tokens a second, so about 2 hours of training a run. On a laptop (Apple M4) one training step takes 1.7× less time than at 153M; for the 371M model the laptop overstated the ratio by about a fifth.
- **η = 9.6e-3 trains in both seeds:** 85%.
- **Loss:** 0.11 to 0.16 nat above the 153M model at each learning rate: 3.38–3.43 at 6e-4, 3.27–3.32 at 2.4e-3 and at 4.8e-3. Best at 4.8e-3 (55%), 9.6e-3 (25%) or 2.4e-3 (20%).
- **Rule 1 holds** (90%). Slope at the shared learning rates between −0.6 and −1.0.
- **Rule 2:** the slope at 90M is flatter than −0.98 (65%). In the order of the sizes, (a): 60%. The lower step resolved, (b): 35%.
- **Rule index by cell:** 80–160 at 6e-4, 35–65 at 2.4e-3, 15–35 at 4.8e-3, 7–18 at 9.6e-3.
- **Rule 3:** the fact slope at 90M is flatter than −0.22 (65%); the lower step resolved (30%). The fact ceiling at 2.4e-3 is below the 0.74 of the 153M model (60%).
- **Rule 4:** its condition is met (50%); if it is, the rule holds (75%).
- **Every rule task passes the gate in all eight runs:** 65%. If one fails, it is `dn`.
- **SVA-PP** has a negative slope, with 30–60 neurons at 6e-4.

## What the answers change

- **Rule 1 holds:** the effect is shown at three model sizes over a factor of eight in parameters outside the embeddings.
- **Rule 2 holds at each step:** the paper says that the learning rate sets circuit size more strongly in larger models, with a number for how much per doubling of the model. This is a stronger and more useful claim than a fixed factor: it says what to expect at the sizes people train.
- **In the order of the sizes only:** the paper reports the three slopes and that they are in order, and claims the difference only between the smallest and the largest.
- **No trend shown, or against a trend:** the paper says the slope is between about −1 and −1.4 and differs between sizes without an order. The steeper slope at 371M then needs another explanation; the first candidate is that the larger model is nearer the learning rate at which it stops training.
- **Rule 3:** whether "facts follow the learning rate less than rules" has a size at which it stops being true, and in which direction.
- **The rule index at 6e-4:** near 90 supports "a share of the network at a low learning rate"; near 164 says the 371M model is the odd one.

## Limits known in advance

- Two seeds a cell and one weight decay.
- Three sizes, each the same model scaled in width and depth together. Width and depth are not separated.
- The same data and training length. The smaller model is nearer converged at the same number of tokens, so size and progress of training are not separated either.
- The 90M model is mostly embeddings (64% of its parameters).
- Counts of neurons are compared across models with different numbers of neurons. The slopes do not depend on that.
- Rule 2 (a) passes easily for the reason given with it.
- The trend rules were written after seeing that the two existing sizes differ.

## Order of the runs

- **Estimate:** eight runs of about 2.4 hours (training, setup and the instance's scoring).
- **Order:**
  1. One instance first (`y7`, η = 9.6e-3, seed 1).
  2. When its step-50 checkpoint has been scored without error and its speed is known (about 15 minutes), the other seven.
  3. If it trains at under 250k tokens a second, it is stopped and nothing else is launched.
  4. At step 1000 (about 25 minutes in) rule 7 is applied to the two runs at 9.6e-3.
- **After the runs:** the nine tasks are scored on the laptop, about 2 hours for the eight final checkpoints.

## How to run

```
ENV="BUCKET=hf://buckets/marcoshernanz/wd-circuit-sparsity/small" bash experiments/mechanism/fleet.sh launch y7 ZONE experiments/small/jobs/y7.txt     # then y1 ... y6, y8
B=marcoshernanz/wd-circuit-sparsity/small bash experiments/mechanism/watch.sh STATEDIR y1 y2 y3 y4 y5 y6 y7 y8
hf sync hf://buckets/marcoshernanz/wd-circuit-sparsity/small/runs experiments/small/results --exclude '*.safetensors' --exclude '*.pt' --exclude '*tokenizer*' --exclude 'vocab.json' --exclude 'merges.txt' --exclude 'special_tokens_map.json'
SIZE=small CHECKS=1 TASKS=dn,gender,bracket,capital,verb,language,city,continent,capital4 python experiments/tasks/score_stored.py 4768 0,1,2,3
python experiments/small/analyze.py
```

`run.sh` and `fleet.sh` are those of experiment 3; the job lines override the model's shape. Each instance scores SVA and greater-than on its checkpoints, copies the run to the bucket and powers off. `fleet.sh` starts cloud GPU instances and needs your own account settings (the scripts read them from environment variables); the first two lines document how the runs were made. `hf sync` copies the logs and scores of the runs from the public bucket into `results/`, and `score_stored.py` downloads each final checkpoint from it.

## Checked before launch (on the laptop)

- `train.py` builds the model with the job's arguments: 89,811,648 parameters, 31,861,440 outside the embeddings. It trained four small steps on the CPU and wrote checkpoints in the usual format.
- On such a checkpoint: `task_k50.py` runs and its grid ends at 8,192; `sweep_k50.py` (SVA), `gt_k50.py` and `heads_k50.py` run. `confound.py` and `checks.py` read the model's shape from its configuration, as at 371M, where they ran.
- `score_stored.py` with `SIZE=small` lists a run of this experiment placed in `results/`, looks for its checkpoint under `small/runs` in the bucket and writes to `results/tasks/`. With `SIZE=1` and without `SIZE` it behaves as before.
- `experiments/size/analyze.py` gives the same tables after its measures moved to `measures.py`.
- `analyze.py` was run on eight stand-in runs (153M runs at λ = 1 copied under the new names), then on none. Every section and the figure were produced. The stand-ins were removed.
- Not checked, because it needs the GPU: speed at this size. That is what step 1 of the order is for.

## As run (2026-11-14)

- **08:39 UTC:** `y7` (η = 9.6e-3, seed 1) launched. It trained at 283k tokens a second while the first checkpoint was being scored and at 304k otherwise. The five scorers ran on the step-50 checkpoint without error.
- **08:49 UTC:** the other seven launched.
- **09:24 UTC: the runs at η = 9.6e-3 pass the stop criterion of rule 7.** Validation loss at step 1000 by seed: 3.988 and 3.972 at η = 6e-4; 3.767 and 3.775 at 2.4e-3; 3.809 and 3.796 at 4.8e-3; 3.849 and 3.834 at 9.6e-3. The smaller model trains at the learning rate at which the 371M model does not.
- **11:00 UTC** `y7` and **11:09 UTC** the other seven finished: trained, scored on the instance, copied to the bucket and powered off. No instance was interrupted. All eight end with a finite loss. In all, 18.75 instance-hours.
- **11:15 to 13:03 UTC:** the nine tasks scored on the laptop for the eight final checkpoints (13 minutes a run).

## Results

Tables: `results/small.md` (sections 1 to 5 are the analysis as written before the runs; section 6 was added after them). Figure: `figures/small.png`.

![Final loss and circuit size against the peak learning rate at three model sizes](figures/small.png)

| η | seed | final loss | rule index | dn | gender | bracket | greater-than | SVA-PP | fact index (k_cap) | fact ceiling |
|---|---|---|---|---|---|---|---|---|---|---|
| 6e-4 | 1 | 3.422 | 132 | 124 | 137 | 65 | 270 | 22 | 469 | 0.97 |
| 6e-4 | 2 | 3.413 | 119 | 184 | 141 | 62 | 122 | 54 | 347 | 0.98 |
| 2.4e-3 | 1 | 3.298 | 37 | 36 | 47 | 32 | 34 | 9.4 | 244 | 0.96 |
| 2.4e-3 | 2 | 3.295 | 42 | 54 | 50 | 15 | 75 | 12 | 239 | 0.98 |
| 4.8e-3 | 1 | 3.300 | 33 | 19 | 72 | 22 | 41 | 11 | 338 | 0.60 |
| 4.8e-3 | 2 | 3.296 | 32 | 14 | 69 | 22 | 51 | 13 | 471 | 0.49 |
| 9.6e-3 | 1 | 3.313 | 9.9 | 24 | 1.1 | 27 | 14 | 7.9 | 406 | 0.56 |
| 9.6e-3 | 2 | 3.306 | 7.3 | 14 | 1.3 | 11 | 14 | 11 | 405 | 0.54 |

Every rule task passes the accuracy gate in all eight runs (lowest: `dn`, 0.89), so the rule index is over all four tasks.

**Rule 1 holds.** The slope of ln(rule index) on ln η over the six runs at the shared learning rates is −0.67 (−0.88 to −0.46).
- Over all eight runs it is −0.89 (−1.16 to −0.62). The eight runs are in the order of the learning rate.

**Rule 2: in the order of the sizes, the lower step not resolved.**
- (a) holds. The slopes at the shared learning rates are −0.67 (90M), −0.98 (153M) and −1.38 (371M). In the fit of the three sizes, c = −0.34 (−0.49 to −0.19): the slope changes by −0.24 per doubling of the parameters outside the embeddings.
- (b) does not. The slope at 153M minus the slope at 90M, over the four learning rates the two share, is −0.16 (−0.40 to +0.08).
- Without `gender` (no rule): −0.76, −0.89, −1.14, with c = −0.18 (−0.31 to −0.05).

**Rule 3: holds at each step.** The fact circuits follow the learning rate more in larger models.
- Slopes of the fact index (k_cap) at the shared learning rates: −0.06 (−0.49 to +0.37) at 90M, −0.22 at 153M, −0.73 at 371M; c = −0.34 (−0.47 to −0.20).
- 153M minus 90M over four learning rates: −0.34 (−0.56 to −0.13).
- At 90M the fact index goes 403, 241, 399, 406: it does not shrink. The fact ceiling goes 0.98, 0.97, 0.54, 0.55 (see the limits on what k_cap means there).

**Rule 4 holds.** It applies to η = 4.8e-3 against 9.6e-3.
- Condition: the loss is worse at 9.6e-3 in both seeds, by 0.013 and 0.010 nat. It is met.
- Both runs at 9.6e-3 have a smaller rule index (9.9, 7.3) than both at 4.8e-3 (33, 32): 3.8× between the means.
- As at 371M, this is an ordering of four runs, which chance gives one time in six.

**Without a rule (item 5).**
- **The rule index at η = 6e-4** is 125 neurons, 0.90% of the MLP neurons. The two readings set out beforehand gave about 90 (a share of the network) and about 164 (a number of neurons); it is between them. Over the three sizes the count goes 125, 164, 315 and the share 0.90%, 0.67%, 0.57%.
- **The loss** is best at 2.4e-3 (3.297) and 4.8e-3 (3.298), which do not differ, then 9.6e-3 (3.309), then 6e-4 (3.418). The 90M model is 0.12 to 0.15 nat above the 153M one at each learning rate.
- **SVA-PP** goes 35, 11, 12, 9.4 neurons: it falls 3× to 2.4e-3 and then stays, as at 371M.
- **By task,** `gender` is not monotone at this size: 139, 48, 70, 1.2. It is larger at 4.8e-3 than at 2.4e-3 in both seeds, and one neuron at 9.6e-3. `bracket` stops shrinking at 2.4e-3 (64, 22, 22, 18).

### The three sizes compared (added after the results, no rule)

Numbers from section 6 of `results/small.md`.

- **The order of the slopes does not depend on the threshold.** For `dn`, `gender` and `bracket` at thresholds 0.3, 0.4, 0.5 and 0.6 the three slopes are in order at each one (at 0.5: −0.66, −0.99, −1.47), with the interval of c below zero.
- **The step from 90M to 153M is resolved under some readings and not others, so it is not established.**
  - Rule index: −0.16 (−0.40 to +0.08) over four learning rates; −0.31 (−0.59 to −0.03) over the three shared ones.
  - Without `gender`: −0.21 (−0.41 to −0.00) over four; −0.13 (−0.39 to +0.13) over three.
  - By task over four learning rates, only `bracket` differs (−0.60, −0.98 to −0.22). `dn`, `gender` and greater-than have the same slope at the two sizes (differences of −0.02, −0.02 and 0.00).
  - Over four learning rates the two models are close: −0.89 at 90M against −1.05 at 153M. The difference that is firm is between the 371M model and the smallest: −0.71 (−0.99 to −0.44).
- **Why three and four learning rates disagree: `gender`.** Its circuit drops to one or two neurons at some learning rate, and that learning rate is lower in a larger model: one neuron at 9.6e-3 at 90M (70 at 4.8e-3); 10 neurons at 4.8e-3 and 2 at 9.6e-3 at 153M; 3 neurons at 4.8e-3 at 371M. Over the three shared learning rates the 90M model has not made that drop yet.
- **Larger models have larger circuits at a low learning rate and the same at a high one.** Rule index without `gender`:

  | | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
  |---|---|---|---|---|
  | 90M | 120 | 37 | 25 | 16 |
  | 153M | 169 | 53 | 26 | 13 |
  | 371M | 322 | 76 | 29 | |
  | exponent on the number of MLP neurons | +0.72 (+0.39 to +1.05) | +0.51 (+0.24 to +0.79) | +0.11 (−0.28 to +0.50) | |

  This is the steeper slope of the larger model read the other way: it comes from larger circuits at the low end, not from smaller ones at the high end. With `gender` the exponents are +0.68, +0.28 and −0.46 (−0.93 to +0.01).
- **Rule 4 rests mostly on `gender`.** Without it the index is 26, 25 at 4.8e-3 and 21, 13 at 9.6e-3: still both below both, by 1.5× instead of 3.8×. `gender` alone goes from 72, 69 to 1.1, 1.3.
- **From 2.4e-3 to 4.8e-3 little happens to the rule circuits at 90M** (39 to 33 neurons; `dn` falls, `gender` rises), at the same loss. At 153M this is the step with a 2.6× fall at the same loss.
- **Facts at 90M: at η = 4.8e-3 and above, the source-position neurons no longer hold the fact in a small set.**
  - The ceiling of the fact curves falls from 0.96–0.98 to 0.49–0.60, in both seeds and all three fact tasks. On `capital` the curve is still rising slowly at the end of the grid (0.58 with 8,192 of the 13,824 neurons).
  - At a fixed threshold of 0.4 the fact circuit goes 279, 168, 1,538, 1,557 neurons: nine times larger above 2.4e-3. At 371M it goes 999, 418, 276.
  - Rule 3's lower step holds at fixed thresholds too: −0.57, −0.64 and −0.51 at 0.3, 0.4 and 0.5, each interval below zero.
  - The ceiling falls with the learning rate at every size, and less in a larger model: slope of its logarithm −0.24, −0.15, −0.06.
  - This state (ceiling near 0.55, thousands of neurons at the 0.5 threshold) is the one the 153M model has at λ = 1, η = 2.4e-3.
- **The smaller model takes a high learning rate best.** At 9.6e-3 the loss is 0.013 nat above the best at 90M and 0.027 at 153M; the 371M model does not train there.
- **The spread between the two seeds of a cell** is 0.12 in ln(rule index), as at 371M.

## Predictions against results

| prediction | result | |
|---|---|---|
| 300–370k tokens a second | 304k (283k while scoring) | held |
| η = 9.6e-3 trains in both seeds (85%) | both train | held |
| loss 3.38–3.43 at 6e-4, 3.27–3.32 at 2.4e-3 and 4.8e-3 | 3.418, 3.297, 3.298 | held |
| loss best at 4.8e-3 (55%), 9.6e-3 (25%), 2.4e-3 (20%) | 2.4e-3, by 0.002 over 4.8e-3 | a tie between the first and the third |
| rule 1 holds (90%) | holds | held |
| slope between −0.6 and −1.0 | −0.67 | held |
| slope flatter than −0.98 (65%) | −0.67 | held |
| rule 2 (a) holds (60%) | holds | held |
| rule 2 (b) holds (35%) | not resolved | the likelier outcome |
| rule index 80–160, 35–65, 15–35, 7–18 | 125, 39, 33, 8.5 | held |
| fact slope flatter than −0.22 (65%) | −0.06 | held |
| the lower step resolved for facts (30%) | resolved | the less likely outcome |
| fact ceiling at 2.4e-3 below 0.74 (60%) | 0.97 | missed |
| rule 4's condition met (50%) | met | |
| rule 4 holds, given it (75%) | holds | held |
| every rule task passes the gate (65%) | every one | held |
| SVA-PP: negative slope, 30–60 neurons at 6e-4 | −0.58 (−1.13 to −0.02), 35 | held |

13 of the 16 predictions with a side held. The rule circuits came out as predicted, cell by cell. What we had wrong is the facts: we expected the ceiling to fall at a lower learning rate in the smaller model, as it does from 371M to 153M. It holds to 2.4e-3 and then falls by half. We also did not expect `gender` to grow between 2.4e-3 and 4.8e-3.

## What this changes

- **The fall of the rule circuits with the learning rate holds at three model sizes,** over a factor of eight in parameters outside the embeddings: the rule circuits shrink with the learning rate at each, and at each they still shrink where the loss gets worse.
- **The factor per doubling of the learning rate grows with the size:** 1.6, 2.0 and 2.6 over the shared learning rates. Of the outcomes listed in "What the answers change", this is the third: the three slopes are reported as in order, and the difference is claimed only between the smallest and the largest model. The fit of rule 2 (a) gives a steepening of 0.24 per doubling of the model, which the paper reports (Appendix C) with the caveat that this part of the rule passes about half the time by chance.
- **A better description than the slope** (post hoc): at a low learning rate a rule circuit takes more neurons in a larger model; at a high one it takes about the same number at every size (25 to 29 at 4.8e-3 without `gender`). The learning rate sets a size the circuit is pressed down to, and the model's size matters where that pressure is weak.
- **Facts: the dependence on model size has a direction.** In the 371M model the fact circuits shrink with the learning rate and keep the fact. In the 90M model they do not shrink, and above 2.4e-3 the source-position neurons lose half of it. The 153M model is between. "Facts follow the learning rate less than rules" is true at each size; how they follow it goes from one kind of change to the other as the model grows.
- **The explanation by nearness to the breaking point is still open.** The model furthest from the learning rate at which it stops training has the flattest slope, and the nearest has the steepest. That is what this explanation predicts too, so these runs do not separate it from an effect of size.

## Limits

- Two seeds a cell, one weight decay.
- The lower step of rule 2 is not resolved, and whether it would be changes with the choice of three or four learning rates and with `gender`. The trend over three sizes passes mainly because of the 371M runs, as the rule said it could.
- `gender` is not monotone in the learning rate at 90M. The rule index at 4.8e-3, and rule 4, depend on it.
- At 90M and η of 4.8e-3 or more, the fact index (k_cap) counts the neurons for half of a ceiling of about 0.55, and the grid ends at 59% of the neurons. It is not the same quantity as at the lower learning rates. Rule 3 was checked at fixed thresholds for this reason.
- Counts compared across sizes (the table by size above) are post hoc, and the three models differ in more than the number of neurons: the smaller one is nearer converged after the same tokens, and 64% of it is embeddings.
- The trend rules were written after seeing that the two existing sizes differ.
- The checks on neuron sizes and on the loss with a circuit removed were computed for the eight runs (`results/tasks/checks/`) and are not analyzed here.
