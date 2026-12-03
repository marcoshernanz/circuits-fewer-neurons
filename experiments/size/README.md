# A second model size

Task names and measures are defined in `experiments/tasks/README.md`. `dn` is the determiner task of the paper, a template seed is the paper's prompt set, λ is the weight decay, and η is the peak learning rate.

Both decision rules hold at 371M parameters: the circuits behind the rule index shrink with the learning rate (rule index with greater-than, slope −1.38, −1.64 to −1.13; on the paper's three rules −1.47, −1.83 to −1.11), and they shrink where the loss gets worse. The slope is steeper than at 153M, and the fact circuits shrink too, which they hardly do at 153M. The highest learning rate (9.6e-3) did not train at this size and was replaced by 4.8e-3 under rule 5.

Below this paragraph, everything down to "Checked before launch" was written before any run, except rule 7. "As run" and the results follow it.

## Why

Every result so far is on one model: 153M parameters, 2.5B tokens of FineWeb-Edu. The claim is that the peak learning rate sets the size of rule circuits, by about a factor of two per doubling (slope −1.09 of ln size on ln η over 43 runs), on both sides of the best learning rate and apart from the loss. The first question is whether this is a property of that one model. This experiment asks it of a model 2.4× larger, with nothing else changed.

## Runs

Six runs, all at λ = 0.1: η = 6e-4, 2.4e-3 and 9.6e-3, seeds 1 and 2.

| | 153M (so far) | 371M (new) |
|---|---|---|
| width, layers | 768, 12 | 1152, 18 |
| heads, key/value heads | 12, 4 | 18, 6 |
| MLP width | 2048 | 3072 |
| parameters | 152.8M (75.5M outside the embeddings) | 370.7M (254.8M outside the embeddings) |
| MLP neurons | 24,576 | 55,296 |

- **The model** is the earlier one with width and depth both multiplied by 1.5: the same head size (64), the same ratio of key/value heads and of MLP width to model width.
- **Everything else is the same:** data and data order by seed, 2.5B tokens, 4,768 steps of 524,288 tokens, AdamW, 10% warmup, cosine to 0.1× of the peak, gradient clipping at 1.
- **One technical difference:** micro-batches of 32 sequences instead of 64 (`--micro 32`, 16 per step instead of 8), so that training and scoring fit in memory together. The step is the same 512 sequences. `--val_batches 40` keeps the validation loss on the same 1,280 sequences.
- **Checkpoints with weights** at steps 50, 500, 1000, 1500, 2000, 3000, 4000 and 4768 (0.74 GB each). Step 50 is there to test the scorers early.
- **Names:** `d1152_sSEED_wd0.1_lrETA`; jobs `jobs/z1.txt` to `z8.txt` (`z7` and `z8` are the replacements under rule 5); prefix `size/` in the public bucket `hf://buckets/marcoshernanz/wd-circuit-sparsity`, which holds the checkpoints.

**Why these three learning rates.**
- A 16× range gives the tightest slope six runs can give, and all three are on the 153M grid, so the sizes can be compared run for run (seeds 1 and 2 exist there at each).
- The best learning rate at 153M is 2.4e-3 to 4.8e-3. We expect it a little lower for the larger model, so 2.4e-3 should be near the best and 9.6e-3 above it. That is what rule 2 needs: a step where the loss gets worse.
- The risk is that η = 9.6e-3 does not train at this size. The rule for that is below.

**Why only λ = 0.1.** The claim is about the learning rate. Weight decay at a second size would need a second column, and six runs cannot carry both.

**Why two seeds.** At 153M the spread of ln(rule index) between seeds of a cell is 0.31. With six runs over 16× of learning rate that gives the slope an interval of about ±0.3. The same six runs at 153M (seeds 1 and 2) give −1.02 (−1.24 to −0.80).

## Measures

As in `experiments/edge/`, on the final checkpoint, four template seeds:
- **k** of a run on a task: geometric mean of k50 over the template seeds, if accuracy is at least 0.85 on the clean and on the corrupted prompts on every one. Greater-than: k at half of its curve's maximum.
- **Rule index:** geometric mean of k on `dn`, `gender`, `bracket` and greater-than.
- **`verb` and the fact tasks** (`capital`, `language`, `city`) with k_cap, the smallest k where the curve reaches half of its ceiling. Fact index: their geometric mean. Fact ceiling: their mean ceiling.
- SVA-PP and SVA-RC: k50 as before.

The paper's main count leaves out greater-than; its slopes are in `paper/numbers.txt`.

One change to the scorer, made before any run: the k grid of `task_k50.py` went up to 2^14 = 16,384 neurons, which is two thirds of the 153M model's. It now goes up to the largest power of two within two thirds of the model's neurons: 16,384 as before at 153M, 32,768 at 371M. Nothing changes for the earlier runs.

## Questions and rules

1. **Does the rule circuit shrink with the learning rate at this size?**
   - Fit ln(rule index) on ln η over the six runs.
   - **Holds** if the 95% interval of the slope is below zero.
   - Reported next to it: whether the interval contains −1.09, the slope at 153M.
2. **Is it the loss?** The two highest learning rates with two finished runs each (2.4e-3 and 9.6e-3 as designed).
   - Condition: the final loss is worse at the higher learning rate, in both seeds.
   - **Holds** if both runs at the higher learning rate have a smaller rule index than both runs at the lower one.
   - With two runs a cell no interval is worth reporting. By chance alone this ordering happens one time in six, so on its own it is weak; it counts as a repeat of what 153M shows with intervals.
   - If the condition is not met, the comparison is reported without a verdict.
3. **Without a rule:** the step from 6e-4 to 2.4e-3; the slope for each task, SVA-PP, SVA-RC, `verb` and the fact index; the fact ceiling; each cell against the 153M runs of the same seeds and learning rate.
4. **If a rule task fails the accuracy gate or has no k50 in one of the six runs,** the rule index is taken over the remaining rule tasks, in all runs of both sizes, and the output says which.
5. **If η = 9.6e-3 does not train.** A run there is stopped if its loss becomes non-finite, or if its validation loss at step 1000 is above that of the same seed's run at η = 6e-4 (at 153M it was 0.05 below: 3.807 against 3.861). If either happens to either seed, both runs at 9.6e-3 are stopped and η = 4.8e-3 is run in their place (`jobs/z7.txt`, `z8.txt`). Rules 1 and 2 then apply to 6e-4, 2.4e-3 and 4.8e-3. The stopped runs are reported.
6. **A run that diverges later** is reported and left out; the rules apply to the runs that finish, and rule 1 needs at least four.

7. **Added 2026-11-13 at 13:10 UTC, when the replacements had just been launched and had no data.** The stop criterion of rule 5 applies to the runs at η = 4.8e-3 as well. If either of them fails it, both are stopped, nothing is launched in their place without a new decision, and rule 1 is applied to the four runs at 6e-4 and 2.4e-3.

`analyze.py` implements these rules and was tested on stand-in runs before any run of this experiment existed.

## What is known

The 153M runs with the same seeds and learning rates:

| η | final loss (seeds 1, 2) | rule index | SVA-PP | fact index (k_cap) | fact ceiling |
|---|---|---|---|---|---|
| 6e-4 | 3.264, 3.265 | 130, 187 | 66, 53 | 583, 435 | 0.99, 1.00 |
| 2.4e-3 | 3.162, 3.160 | 52, 50 | 15, 21 | 523, 539 | 0.72, 0.72 |
| 9.6e-3 | 3.196, 3.182 | 9, 10 | 7, 13 | 252, 153 | 0.64, 0.65 |

Slopes on these six runs: rule index −1.02 (−1.24 to −0.80), `dn` −0.93, `gender` −1.45, `bracket` −1.04, greater-than −0.66 (−1.41 to +0.09), SVA-PP −0.65, fact index −0.34 (−0.70 to +0.03).

Nothing is known about the larger model. It has not been trained, and its best learning rate is a guess.

## Predictions

- **Speed:** 75–90k tokens a second, so 8 to 9.5 hours a run. On a laptop (Apple M4) one training step of the larger model takes 2.4× as long; by parameter count it is 2.7×.
- **η = 9.6e-3 trains in both seeds:** about 60%. If it does, its loss is worse than at 2.4e-3 in both seeds (85%).
- **Loss:** best at η = 2.4e-3 (75%). 3.03–3.10 there, 3.12–3.19 at 6e-4, 3.07–3.20 at 9.6e-3.
- **Rule 1 holds** (90%). Slope between −0.8 and −1.3, with −1.09 inside the interval (75%).
- **Rule index by cell:** 120–350 at 6e-4, 35–110 at 2.4e-3, 5–25 at 9.6e-3. At the same learning rate the larger model's rule circuit is between 0.8× and 2× that of the smaller one.
- **Rule 2 holds,** given its condition (80%).
- **Every rule task passes the gate in all six runs** (85%).
- **SVA-PP** has a negative slope, flatter than the rule index (−0.4 to −0.9).
- **Facts:** the fact ceiling falls with the learning rate (about 1.0, 0.7, 0.65), and the fact index with k_cap changes by less than 1.5× between 6e-4 and 2.4e-3.

## What the answers change

- **Rule 1 holds with −1.09 inside the interval:** the paper states the effect at two model sizes with the same slope.
- **Rule 1 holds, but the slope is clearly different:** the learning rate sets circuit size at both sizes, and how steeply depends on the model. Then a third size is needed to see the trend: the same model at 0.75× width and depth (89.8M parameters).
- **Rule 1 does not hold:** the claim is about one model, and what differs between the sizes is the next question.
- **Rule 2 holds:** "apart from the loss" repeats at the second size. If its condition is not met (the best learning rate is higher than expected), the second size shows the effect only below the best learning rate.
- **Across sizes at the same learning rate:** whether the larger model's circuits have more neurons bears on work that compares circuits across model sizes (Tigges et al., 2407.10827), where the learning rate fell with size.

## Limits known in advance

- Two seeds a cell and one weight decay.
- The same data and training length. The larger model sees the same 2.5B tokens, so it is further from converged.
- Rule 2 is an ordering of four runs.
- The comparisons of 2 and 5 were designed without knowing the best learning rate at this size.
- Counts of neurons are compared across models with different numbers of neurons (55,296 against 24,576). The slope does not depend on that; the comparison at the same learning rate does.
- The fact curves go up to 32,768 of 55,296 neurons (59%) against 16,384 of 24,576 (67%).

## Order of the runs

- **Estimate:** six runs of about 9 hours.
- **Order:**
  1. One instance first (`z5`, η = 9.6e-3, seed 1).
  2. When its step-50 checkpoint has been scored without error and its speed is known (about 20 minutes), the other five.
  3. If it trains at under 65k tokens a second, it is stopped and nothing else is launched.
- **After the runs:** the nine tasks are scored on the laptop, about 80 seconds per task and template seed, so about 5 hours for the six final checkpoints.

## How to run

```
ENV="BUCKET=hf://buckets/marcoshernanz/wd-circuit-sparsity/size" bash experiments/mechanism/fleet.sh launch z5 ZONE experiments/size/jobs/z5.txt     # then z1, z2, z3, z4, z6
B=marcoshernanz/wd-circuit-sparsity/size bash experiments/mechanism/watch.sh STATEDIR z1 z2 z3 z4 z5 z6
hf sync hf://buckets/marcoshernanz/wd-circuit-sparsity/size/runs experiments/size/results --exclude '*.safetensors' --exclude '*.pt' --exclude '*tokenizer*' --exclude 'vocab.json' --exclude 'merges.txt' --exclude 'special_tokens_map.json'
SIZE=1 CHECKS=1 TASKS=dn,gender,bracket,capital,verb,language,city,continent,capital4 python experiments/tasks/score_stored.py 4768 0,1,2,3
python experiments/size/analyze.py
```

`run.sh` and `fleet.sh` are those of experiment 3; the job lines override the model's shape. Each instance scores SVA and greater-than on its checkpoints, copies the run to the bucket and powers off. `fleet.sh` starts cloud GPU instances and needs your own account settings (the scripts read them from environment variables); the first two lines document how the runs were made. `hf sync` copies the logs and scores of the runs from the public bucket into `results/`, and `score_stored.py` downloads each final checkpoint from it.

## Checked before launch (on the laptop)

- `train.py` builds the model with the job's arguments: 370,747,008 parameters, 254,846,592 outside the embeddings. It trained four small steps on the CPU and wrote checkpoints in the usual format.
- On such a checkpoint: `task_k50.py` runs and its grid ends at 32,768; `sweep_k50.py` (SVA), `gt_k50.py` and `heads_k50.py` run and report 18 layers of 3,072 neurons. `confound.py` reads the model's shape from its configuration like the others; it was started and not waited for (slow on the laptop).
- `score_stored.py` with `SIZE=1` lists a run of this experiment placed in `results/`, looks for its checkpoint under `size/runs` in the bucket and uses `results/tasks/` for its output. Without `SIZE=1` it behaves as before.
- `analyze.py` was run on six stand-in runs (153M runs at λ = 1 copied under the new names), then on none. The stand-ins were removed.
- Not checked, because it needs the GPU: speed and memory at this size. That is what step 1 of the order is for.

## As run (2026-11-13)

- **11:23 UTC:** `z5` (η = 9.6e-3, seed 1) launched. It trained at 93k tokens a second while the first checkpoint was being scored and at 104k otherwise. The five scorers ran on the step-50 checkpoint without error; training and scoring together used 55 of 96 GB.
- **11:36 UTC:** the other five launched.
- **13:05 UTC: both runs at η = 9.6e-3 stopped under rule 5.** Their validation loss at step 1000 was 6.618 (seed 1) and 6.703 (seed 2), against 3.672 and 3.666 at η = 6e-4. Neither was non-finite.
  - Both followed the other runs until step 300 (training loss 5.02 and 4.94, with the learning rate at 6e-3 on its way up).
  - Between steps 350 and 450, as the learning rate passed 7e-3 to 9e-3, the loss turned upward and the gradient norm rose from about 0.3 to above 1 (17 at one point in seed 1). The loss then stayed between 6 and 6.7.
  - At 153M the same learning rate trained in all three seeds. The larger model does not train at it with this warmup.
  - Their logs, scores and checkpoints at steps 50, 500 and 1000 are in the bucket under `size/runs/`, and their logs and scores in `results/`, each with a `STOPPED` file.
- **13:06 UTC:** `z7` and `z8` (η = 4.8e-3, seeds 1 and 2) launched in their place. Rules 1 and 2 apply to 6e-4, 2.4e-3 and 4.8e-3, an 8× range instead of 16×.
- **Validation loss at step 1000:** 3.672 and 3.666 at η = 6e-4, 3.565 and 3.551 at η = 2.4e-3.
- **14:34 UTC: the runs at η = 4.8e-3 pass the stop criterion.** Validation loss at step 1000: 3.604 and 3.612, below the 3.672 and 3.666 of η = 6e-4 and above the 3.565 and 3.551 of η = 2.4e-3. They continue.
- **18:20 to 18:25 UTC:** the four runs at η = 6e-4 and 2.4e-3 finished and were scored on their instances; the instances powered off. **19:53 UTC:** the same for the two runs at η = 4.8e-3. No instance was lost and no host logged an error.
- **Final validation loss (seeds 1, 2):** 3.071 and 3.067 at η = 6e-4; 2.983 and 2.975 at η = 2.4e-3; 2.990 and 2.991 at η = 4.8e-3.
- **Instance-hours:** 44.0, 3.3 of them on the two stopped runs.
- **Scoring on the laptop:** the nine tasks on the six final checkpoints, about 18:30 to 02:41 UTC (about 65 minutes a run with the checks). No scorer failed.

## Results

Tables: `results/size.md` (sections 1 to 4 are the analysis as written before the runs; section 5 was added after them). Figure: `figures/size.png`.

![Final loss and circuit size against the peak learning rate at two model sizes](figures/size.png)

| η | seed | final loss | rule index | dn | gender | bracket | greater-than | SVA-PP | fact index (k_cap) | fact ceiling |
|---|---|---|---|---|---|---|---|---|---|---|
| 6e-4 | 1 | 3.071 | 304 | 266 | 281 | 196 | 585 | 124 | 1,460 | 0.95 |
| 6e-4 | 2 | 3.067 | 325 | 365 | 305 | 166 | 606 | 137 | 1,346 | 0.95 |
| 2.4e-3 | 1 | 2.983 | 51 | 69 | 19 | 49 | 107 | 18 | 503 | 0.90 |
| 2.4e-3 | 2 | 2.975 | 68 | 112 | 42 | 38 | 120 | 44 | 560 | 0.88 |
| 4.8e-3 | 1 | 2.990 | 17 | 57 | 2.3 | 9.1 | 71 | 22 | 273 | 0.84 |
| 4.8e-3 | 2 | 2.991 | 16 | 34 | 4.0 | 10 | 49 | 29 | 333 | 0.82 |

Every rule task passes the accuracy gate in all six runs (lowest: `dn`, 0.89), so the rule index is over all four tasks.

**Rule 1 holds.** The slope of ln(rule index) on ln η over the six runs is −1.38 (−1.64 to −1.13). The six runs are in the order of the learning rate.
- −1.09, the slope at 153M over 43 runs, is outside the interval, just above its upper end.

**Rule 2 holds.** It applies to η = 2.4e-3 against 4.8e-3 (rule 5).
- Condition: the loss is worse at 4.8e-3 in both seeds, by 0.008 and 0.015 nat. It is met, by a small margin.
- Both runs at 4.8e-3 have a smaller rule index (17, 16) than both at 2.4e-3 (51, 68): 3.6× between the means.
- By chance alone this ordering happens one time in six; it repeats what 153M shows with intervals.

**The step below (no rule).** From 6e-4 to 2.4e-3 the loss improves by 0.09 nat and the rule index falls 5.3× (315 to 59).

**The loss.** Best at η = 2.4e-3 (2.979), then 4.8e-3 (2.990), then 6e-4 (3.069). At each learning rate the larger model is 0.17 to 0.20 nat better than the 153M one.

### The two sizes compared (added after the results, no rule)

The 153M reference here is every run at λ = 0.1 at the same three learning rates (15 runs, five seeds).

- **The slope is steeper at 371M:** −1.38 (−1.64 to −1.13) against −0.98 (−1.15 to −0.82). Difference −0.40 (−0.69 to −0.12). Per doubling of the learning rate that is a factor of 2.6 against 2.0.
  - Every measure has a steeper slope at 371M. Among the single rule tasks only `gender` resolves it (−2.13 against −1.25); at 4.8e-3 its circuit is 2 to 4 neurons.
  - Without `gender` the rule index has −1.14 (−1.31 to −0.97) against −0.89 (−1.05 to −0.73): difference −0.25 (−0.51 to +0.02), not resolved.
  - With other thresholds than 0.5 (`dn`, `gender`, `bracket`): −1.39, −1.46, −1.47, −1.28 at thresholds 0.3, 0.4, 0.5, 0.6, against −1.16, −1.13, −0.99, −0.75 at 153M. The difference is resolved at 0.4, 0.5 and 0.6.
- **Where the sizes differ is the low learning rate.** At η = 6e-4 the larger model's rule circuits have twice the neurons (315 against 164), about the same share of the MLP neurons (0.57% against 0.67%). At 2.4e-3 they have the same number (59 against 52), and at 4.8e-3 somewhat fewer (17 against 20).
- **Fact circuits shrink with the learning rate at 371M.** The fact index (k_cap) goes 1,402, 531, 301: slope −0.73 (−0.85 to −0.62), against −0.22 (−0.33 to −0.11) at 153M. Difference −0.51 (−0.70 to −0.33), the same for each of the three fact tasks.
  - The difference is again at η = 6e-4: 1,402 against 559 neurons there, then 531 against 524 and 301 against 334.
  - The ceiling of the fact curves falls less: 0.95, 0.89, 0.83, against 1.00, 0.74, 0.73 at 153M. The source-position neurons of the larger model keep most of a fact at every learning rate.
  - At fixed thresholds (0.3 to 0.6) the fact circuits of the larger model shrink with the learning rate at every one (−0.67 to −0.40); those of the smaller one are flat or grow (+0.01 to +0.62).
- **SVA-PP** shrinks 4.6× from 6e-4 to 2.4e-3 and then stays (130, 28, 25 neurons). At 153M it falls less at first and a little more after (63, 24, 16).
- **The spread between the two seeds of a cell** is 0.12 in ln(rule index), against 0.24 at 153M over five seeds at the same three learning rates.
- **The larger model does not train at η = 9.6e-3** with this warmup; the smaller one does. So the range of learning rates that train is narrower, and the best learning rate is nearer the low end of the 153M best (2.4e-3 rather than 2.4e-3 to 4.8e-3).

## Predictions against results

| prediction | result | |
|---|---|---|
| 75–90k tokens a second | 93k while scoring, 104k otherwise | missed (faster) |
| η = 9.6e-3 trains in both seeds (60%) | neither trains | missed |
| loss best at 2.4e-3 (75%) | best at 2.4e-3 | held |
| loss 3.03–3.10 at 2.4e-3, 3.12–3.19 at 6e-4 | 2.98, 3.07 | missed (both lower) |
| rule 1 holds (90%) | holds | held |
| slope between −0.8 and −1.3 | −1.38 | missed (steeper) |
| −1.09 inside the interval (75%) | outside (upper end −1.13) | missed |
| rule index 120–350 at 6e-4, 35–110 at 2.4e-3 | 315, 59 | held |
| 371M over 153M at the same learning rate: 0.8–2× | 2.02×, 1.17×, 0.68× (the same seeds) | one of three inside |
| rule 2 holds, given its condition (80%) | holds | held |
| every rule task passes the gate (85%) | every one | held |
| SVA-PP slope −0.4 to −0.9 | −0.84 | held |
| fact ceiling about 1.0, 0.7 | 0.95, 0.89 | missed |
| fact index changes less than 1.5× from 6e-4 to 2.4e-3 | 2.6× | missed |

The direction and the rules came out as predicted. What we had wrong is how alike the two sizes would be: the larger model learns better, breaks at a lower learning rate, has a steeper slope, and treats facts differently.

## What this changes

- **The effect is not a property of one model.** At 2.4× the parameters the learning rate sets the size of rule circuits in the same direction, more steeply, and again where the loss gets worse.
- **"About a factor of two per doubling" is the 153M number.** At 371M it is about 2.6. The effect is a factor of 2 to 2.6, larger for the larger model. Two sizes do not make a trend; of the outcomes listed in "What the answers change", this is the second one (the slope differs), and it calls for a third size.
- **The claim about facts was a claim about the 153M model.** There the learning rate lowers how much of a fact the source-position neurons hold and hardly changes how many neurons hold it. At 371M it mostly does the second: the neurons keep 0.83 to 0.95 of the fact and their number falls 4.7× over 8× of learning rate. Facts still follow the learning rate less steeply than rules (about half the slope).
- **Circuits compared across model sizes at one learning rate** can come out larger, equal or smaller in the larger model, depending on the learning rate: 2.0×, 1.2× and 0.7× here (the same seeds).

## Limits

- Two seeds a cell, one weight decay, three learning rates over 8×.
- The difference in slope between the sizes was not a rule fixed in advance. It is resolved for the rule index (−0.40, −0.69 to −0.12) and not without `gender`.
- Rule 2's condition is met by 0.008 and 0.015 nat, and its verdict is an ordering of four runs.
- The larger model saw the same 2.5B tokens, so it is further from converged. At η = 6e-4 this may matter most: whether its large circuits there would shrink with more training is not known.
- Whether the learning rate should be compared across sizes as it is, or relative to the largest one that trains, is open. The larger model breaks between 4.8e-3 and 9.6e-3; where the smaller one breaks is not known (above 9.6e-3).
- The checks on neuron sizes and on the loss with a circuit removed were computed for the six runs (`results/tasks/checks/`) and are not analyzed here.
