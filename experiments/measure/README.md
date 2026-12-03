# What the neuron count measures

Task names and measures are defined in `experiments/tasks/README.md`. `dn` is the determiner task of the paper, a template seed is the paper's prompt set, λ is the weight decay, and η is the peak learning rate.

**Rule A: not the ranking. Rule B: neurons only.** A higher learning rate writes a rule's feature in fewer neurons, with any ranking tried. It does not write it in fewer directions, and it spreads it over more layers. Below this paragraph, everything down to "As run" was written before the launch; the rules and predictions before any checkpoint was scored.

The result so far: at low weight decay a higher learning rate gives rule circuits of fewer neurons. k50 counts MLP neurons at the source token, ranked by attribution. Two objections apply to that count:

1. **The ranking.** Attribution may rank neurons worse in the models trained at a low learning rate. Then their circuits only look larger.
2. **The basis.** For `dn`, `gender` and `bracket` the measure counts how one two-valued feature is written at one position. A high learning rate may only line that feature up with single neurons. The feature and what the model does with it would be the same, and "smaller circuit" would be the wrong name.

This step measures both on stored checkpoints. No training.

## Checkpoints

- **Ours:** the final checkpoints of the 35 runs at λ = 0.1 on the learning-rate axis.
  - 153M: 21 runs (η = 6e-4, 2.4e-3, 4.8e-3 with five seeds; 1.2e-3 and 9.6e-3 with three).
  - 90M: 8 runs (four learning rates, two seeds).
  - 371M: 6 runs (η = 6e-4, 2.4e-3, 4.8e-3, two seeds).
- **Public:** the ten models of the OLMo-2 grid at λ = 0 and 0.1 (1.48B parameters; `experiments/public/`), where the learning-rate effect replicated.

Tasks: `dn`, `gender`, `bracket` (the rule index), and `capital` on our runs as a control. Template seeds 0 and 1. The accuracy gate is the usual one: 0.85 on the clean and on the corrupted prompts, on both template seeds.

## Measures

All at the source position, on the same pairs as k50 (1,024 to rank, 512 others to measure), in `experiments/tasks/task_k50.py` with `MEASURES` set.

**Neurons, three rankings.** The count is always the smallest k where necessity and sufficiency both reach 0.5.
- `attr`: by attribution, as before. It must reproduce the stored k50.
- `exact`: the first 2,048 neurons of the attribution ranking, put in the order of their exact effect one at a time. A neuron's effect is the smaller of its necessity (it alone set to its mean) and its sufficiency (it alone patched in from the corrupted run), on 64 pairs. The seeds experiment used this ranking for weight decay; it gave larger counts at both λ.
- `mask`: by a mask learned to keep necessity and sufficiency above 0.6 with as few neurons as possible, over every neuron at the position. Neurons are ranked by the mask's logit. The optimizer's settings are fixed on test checkpoints before the launch and listed under "Known before the launch".
- `best`: the smallest of the three for each unit. It is an upper bound on the smallest set that exists.
- Our 153M runs get all three. The other sizes and the public models get `attr` only, with the directions below.

**Directions, which do not depend on the neuron basis.** What the MLP of a layer writes at the source position is a vector in the residual stream. Units are directions in that space instead of neurons.
- For each layer, the directions are the right singular vectors of the clean-minus-corrupted differences of the MLP's output on the ranking pairs.
- A unit is one direction of one layer. Patching a unit replaces the output's component along it, with the mean's (necessity) or the corrupted run's (sufficiency). Units are ranked by attribution, the same formula in the rotated coordinates.
- **d50** is the smallest number of units where both measures reach 0.5. It is an upper bound on the directions needed, in one basis that does not know about neurons.
- **L50** is the same with whole layers as units: how many layers' MLPs at the source are needed. Layers are taken in the order of their effect alone on the measuring pairs. (Changed while testing, before the launch: attribution misranks whole layers. It put the first layer eleventh of twelve where that layer alone carries the effect.)
- **One direction a layer**: necessity and sufficiency when the best direction of every layer is patched, next to the values with the whole output patched.

`capital` is there to show that d50 is not small by construction: a fact with some thirty answers should need many directions.

## Rules

Slopes are least squares of the log of a run's index on ln η over the runs of one size, with 95% intervals from the t distribution. A run's index is the geometric mean over `dn`, `gender` and `bracket` of its value on each (itself the geometric mean over the two template seeds). Both rules are judged on the 21 runs at 153M. The other sizes and the public models are reported with the same thresholds and not judged.

**Rule A, the ranking.** b_attr is the slope of the index under `attr`, b_best under `best`. (On the stored scores of four template seeds b_attr is −1.11. The −0.98 in `experiments/size/` and `experiments/small/` includes greater-than as a fourth task and is over the three learning rates shared with the 371M model (15 runs). Over the four learning rates shared with the 90M model (18 runs) the four-task index has −1.05.)
- **Not the ranking:** the interval of b_best excludes zero and b_best is at least half as steep as b_attr.
- **The ranking:** the interval of b_best includes zero and b_best is less than half as steep as b_attr.
- Anything else is unresolved.

**Rule B, the basis.** b_dir is the slope of the index of d50.
- **In directions too:** b_dir ≤ −0.25 and its interval excludes zero. That is half as many directions or fewer over the 16× range of learning rates, where neurons fall about 16×.
- **Neurons only:** the whole interval of b_dir lies above −0.25.
- Anything else is unresolved.

What each outcome does to the paper:
- A "the ranking": the learning-rate effect is withdrawn as a result about circuits and reported as a property of attribution.
- A "not the ranking", B "neurons only": the paper says a higher learning rate writes a rule's feature in fewer neurons, and says that in directions nothing shrinks. It does not say "smaller circuit" without "in neurons".
- A "not the ranking", B "in directions too": "smaller circuit" stands.

## From the stored scores

On the scores of `experiments/tasks/results`, `experiments/size/results/tasks` and `experiments/small/results/tasks` (four template seeds), for the same 35 runs. Reported next to the slopes above, not judged by a rule:
- **No threshold:** the area above the curve of min(necessity, sufficiency), clipped to 0–1, over k = 1 to 4,096 on a log scale, written as a count: 2 to the power of the area in octaves.
- **The floor:** `gender` reaches k50 = 1 at high learning rates, and one neuron is the least the measure can return. The slope is fitted again with those runs as censored at 1 (a Tobit fit; interval from resampling runs).
- **By task and leaving one task out** of the index.
- **Resampling runs** for the interval of the index's slope, as a check on the t interval.

## Predictions

Written before any checkpoint was scored with the new measures.

1. `exact` gives larger counts than `attr` at every learning rate (90%). `mask` lands within 0.5–1.5× of `attr` (60%).
2. Rule A comes out "not the ranking" (85%), with b_best between −0.7 and −1.2.
3. d50 is 4 or less for `dn`, `gender` and `bracket` in most runs (75%). Rule B comes out "neurons only" (60%), "in directions too" (20%), unresolved (20%).
4. `capital` needs at least 8 directions in most runs (70%).
5. In the public models at λ ≤ 0.1 the slope of the direction index lies above −0.25 (60%).

Our expectation, then: the effect is real in neurons and absent in directions, and the paper should say "written in fewer neurons".

## Known before the launch

The scorer was tested on a laptop (Apple M4) on two pilot finals (seed 0, η = 6e-4; not among the 35 runs) and on one of the 35, `s1_wd0.1_lr4.8e-3`. Template seed 0 only. This was after the rules and predictions above were committed.

| checkpoint | task | `attr` | `exact` | `mask` | d50 | L50 | one direction a layer / whole output |
|---|---|---|---|---|---|---|---|
| pilot, η = 6e-4 | `gender` | 187 | 117 | 95 | 1.4 | 1.0 | 0.97 / 1.00 |
| pilot, η = 6e-4 | `dn` | 195 | | | 3.6 | 1.0 | 0.78 / 0.99 |
| pilot, η = 6e-4 | `capital` | 593 | | | 4.3 | 1.0 | 0.18 / 1.00 |
| s1, η = 4.8e-3 | `gender` | 2.0 | | 2.0 | 1.4 | 1.5 | 0.76 / 0.85 |
| s1, η = 4.8e-3 | `dn` | 68 | | 36 | 6.2 | 5.9 | 0.61 / 0.89 |

- The default path of `task_k50.py` still gives the stored k50 to every digit (`dn` 68.07372768814014, `gender` 1.9727588334563804 on `s1_wd0.1_lr4.8e-3`). With `CHUNK=256` the directions come out the same (d50 1.425 both ways).
- The mask's settings were the first ones tried and were not tuned: 300 steps of Adam at 0.1 on batches of 128 pairs, penalty weight 10, margin 0.6, initial logit 3. It finds sets about half the size of attribution's at the low learning rate and the same two neurons at the high one.
- Prediction 1 already fails on one unit: `exact` is smaller than `attr` there.
- Prediction 4 looks wrong: at η = 6e-4 the first layer's MLP alone carries each task, `capital` included, so d50 is small for a fact too. What separates `capital` is that one direction a layer carries 0.18 of it.
- Not expected: on the one high-learning-rate checkpoint `dn` needs more directions and more layers than on the pilot, not fewer. The rules do not have a name for "more"; it would fall under "neurons only".

## Time

One `g7e.4xlarge` GPU instance. Planned: under 90 minutes. The instance shuts itself down after 140 minutes whatever happens.

## As run

- One `g7e.4xlarge` GPU instance, 08:37 to 09:19 UTC on 2026-11-16, four workers (`experiments/measure/run.sh`). It terminated itself.
- All 45 checkpoints were scored, 340 units. No errors.
- **One stop on the way.** After 24 minutes the workers were stalled on the CPU: the singular value decomposition of a 1,024 × 1,152 matrix took 20 s instead of 0.1 s, because four workers each ran eight threads on 16 cores. The scorer now does it on the GPU and `run.sh` gives each worker four threads. The workers were restarted; finished units were kept. The 153M runs were scored before the restart (decomposition on the CPU), the rest after (on the GPU). The directions are the same either way up to rounding.
- **Precision.** `attr` here (bf16) over the stored k50 (float32, the laptop), same pairs: geometric mean 1.001, range 0.93–1.06 over 278 units.
- The scores are in `results/` (one file a checkpoint) and in the public bucket `hf://buckets/marcoshernanz/wd-circuit-sparsity` under `scores/measure/`. `python experiments/measure/analyze.py` writes `results/measure.md`, which has every table.

## Results

### The ranking (rule A)

Rule index at 153M, geometric mean over seeds:

| ranking | η = 6e-4 | 1.2e-3 | 2.4e-3 | 4.8e-3 | 9.6e-3 | slope of ln index on ln η |
|---|---|---|---|---|---|---|
| `attr` | 157 | 77 | 50 | 19 | 6.1 | −1.11 (−1.30 to −0.92) |
| `exact` | 102 | 65 | 51 | 19 | 7.4 | −0.90 (−1.10 to −0.70) |
| `mask` | 73 | 46 | 36 | 14 | 5.3 | −0.89 (−1.08 to −0.71) |
| `best` | 73 | 46 | 36 | 14 | 5.3 | −0.89 (−1.08 to −0.71) |

- **Rule A: not the ranking.** b_best = −0.89 (−1.08 to −0.71), against half of b_attr = −0.56. It holds for each task: `dn` −0.70 (−0.86 to −0.55), `gender` −1.21 (−1.53 to −0.90), `bracket` −0.76 (−1.01 to −0.51).
- **But a fifth of the slope was the ranking.** The learned mask's set is larger than attribution's in one of 126 units, and it is smaller by more at a low learning rate: 0.46 of attribution's count at η = 6e-4, then 0.60, 0.72, 0.75 and 0.86 at 9.6e-3. From the lowest to the highest learning rate the index falls 14× with the best ranking and 26× with attribution.
- So the counts by attribution are too high, by about 2× where circuits are large. The mask's counts belong next to them in the paper.

### Directions and layers (rule B)

Index over `dn`, `gender` and `bracket`, geometric mean over seeds. Slopes are of the log on ln η.

| | lowest η | | | | highest η | slope |
|---|---|---|---|---|---|---|
| **153M** (η = 6e-4 to 9.6e-3) | | | | | | |
| neurons | 157 | 77 | 50 | 19 | 6.1 | −1.11 (−1.30 to −0.92) |
| directions, d50 | 3.4 | 3.0 | 3.3 | 3.2 | 2.8 | −0.04 (−0.13 to +0.04) |
| layers, L50 | 1.0 | 1.8 | 2.3 | 2.4 | 2.3 | +0.32 (+0.22 to +0.43) |
| **public, λ = 0 and 0.1** (η = 2e-4 to 3.2e-3) | | | | | | |
| neurons | 574 | 376 | 88 | 41 | 74 | −0.91 (−1.39 to −0.43) |
| directions, d50 | 5.5 | 5.0 | 5.5 | 5.9 | 5.5 | +0.03 (−0.04 to +0.10) |
| layers, L50 | 3.8 | 3.3 | 3.8 | 4.5 | 3.8 | +0.06 (−0.06 to +0.18) |

- **Rule B: neurons only.** b_dir = −0.04 (−0.13 to +0.04) at 153M, all of it above −0.25. About three directions carry a rule at every learning rate, while the neurons fall 26×.
- **The other sizes and the public models say the same** (not judged). 90M: +0.11 (−0.06 to +0.28). 371M: −0.16 (−0.24 to −0.07), a small fall, from 5.7 to 4.1 directions, still inside "neurons only". Public: +0.03 (−0.04 to +0.10) over nine models. The tenth, λ = 0.1 at η = 3.2e-3, has no d50 for `dn`: with everything the MLPs write at the source patched, only 0.38 of the effect moves.
- **Not predicted: more layers at a higher learning rate.** L50 rises from 1.0 to 2.3 at 153M, +0.32 (+0.22 to +0.43), and at 90M, +0.27 (+0.08 to +0.46). At the lowest learning rate the MLP of the first layer alone carries a rule: patching what it writes at the source moves 0.91 of the effect at 153M, and 0.13 to 0.40 at the higher learning rates, where no one layer carries the rule. At 90M the first layer carries it up to η = 2.4e-3 (0.93, 0.95) and not above (0.26, 0.17). At 371M it does not at any learning rate (0.34, 0.23, 0.11). The public models do not show the rise (L50 about 3.8 at every learning rate).
- **By task, at 153M.** `gender` takes one or two directions and `bracket` two or three, at every learning rate. `dn` takes 4.6 to 7.9, and one direction a layer carries 0.6–0.8 of it. The counts are higher in larger models: at 371M `gender` takes 2.2–4.2, `bracket` 3.0–4.4 and `dn` about 10; in the public models `gender` takes 2.8–4.7 and `bracket` 5–7, except about 3,000 in the model at λ = 0.1, η = 3.2e-3.
- **The control.** `capital` needs many directions except at the lowest learning rate: 4.6, 14, 67, 95 and 222 at 153M, slope +1.48 (+1.27 to +1.69). (The paper counts the fact's directions to half of the height its curve reaches, which gives 4.4 at the lowest learning rate and 8 to 17 at the others.) One direction a layer carries 0.1–0.2 of a fact, against 0.6–1.0 of a rule. So d50 is not small by construction. At η = 6e-4 it is small for a fact too, because there the first layer alone carries everything.

### Two probes of the mask afterward (locally, one checkpoint)

An objection to rule A: at η = 6e-4 the first layer alone carries a rule, yet only 5–12% of the attribution-ranked circuit sits there, and the mask was not tuned. A better search might find a much smaller set at the low learning rate and flatten the slope. On the pilot final (seed 0, η = 6e-4; not one of the 35 runs), template seed 0:

| task | `attr` | mask, 300 steps | mask, 900 steps | mask over the first layer only |
|---|---|---|---|---|
| `gender` | 187 | 95 | 95 | 104 |
| `dn` | 195 | | | 165 |

Three times the steps find the same count, and a mask that may use only the first layer needs as many neurons as one that may use them all. So the hundred neurons at a low learning rate are not a failure of the search, on this checkpoint. Not done: other penalties, other checkpoints.

### From the stored scores

Slopes of ln on ln η at 90M, 153M and 371M (four template seeds):

| | 90M | 153M | 371M |
|---|---|---|---|
| rule index (`dn`, `gender`, `bracket`), k50 | −0.90 (−1.20 to −0.61) | −1.11 (−1.30 to −0.92) | −1.47 (−1.83 to −1.11) |
| the same, interval from resampling runs | −1.28 to −0.62 | −1.24 to −0.94 | −2.33 to −1.18 |
| without a threshold (area above the curve) | −0.53 (−0.69 to −0.37) | −0.73 (−0.87 to −0.59) | −0.96 (−1.19 to −0.73) |
| index without `dn` | −0.94 (−1.49 to −0.39) | −1.24 (−1.49 to −0.98) | −1.74 (−2.24 to −1.23) |
| index without `gender` | −0.64 (−0.89 to −0.40) | −0.96 (−1.14 to −0.78) | −1.14 (−1.38 to −0.91) |
| index without `bracket` | −1.13 (−1.57 to −0.68) | −1.13 (−1.32 to −0.94) | −1.53 (−1.95 to −1.11) |

- The effect does not need the 0.5 threshold, though it is about a third smaller without it. It does not rest on one task.
- The floor of one neuron is not reached in our runs: one of 140 `gender` units is at one neuron. The censored fit gives the same slopes. The floor matters in the public models, not here.

### Predictions

| | prediction | outcome |
|---|---|---|
| 1 | `exact` larger than `attr` at every learning rate (90%) | **failed**: larger in 38 of 126 units, in none at η = 6e-4 |
| 1 | `mask` within 0.5–1.5× of `attr` (60%) | held in 99 of 126 units; at η = 6e-4 the mean is 0.46 |
| 2 | rule A "not the ranking", b_best between −0.7 and −1.2 (85%) | **held**: −0.89 |
| 3 | d50 of 4 or less in most runs (75%) | held for `gender` and `bracket`, **failed for `dn`** (4 of 35 runs); 69 of 105 in all |
| 3 | rule B "neurons only" (60%) | **held** |
| 4 | `capital` needs at least 8 directions in most runs (70%) | held in 20 of 35; not at the lowest learning rate at 153M, and in no 90M run |
| 5 | public: slope of the direction index above −0.25 (60%) | **held**: +0.03 (−0.04 to +0.10) |

### A fixed number of neurons (after the results, no rule)

`budget.py` writes `results/budget.md` from the stored scores of the 21 runs at 153M: how much of each rule the first 4, 16, 64, and 256 attribution-ranked neurons control, how far the neuron sets of two template seeds overlap, and how much two rules share (paper §5.5).

### Reading

- **The objection about the basis is right.** What the learning rate changes is how many neurons a rule's feature is written in. The feature takes about three directions of the residual stream at every learning rate, in our runs and in the public grid. "A smaller circuit" is the wrong name for that; "written in fewer neurons" is the right one.
- **The objection about the ranking is a fifth right.** The effect is there with a learned mask, 14× over the range instead of 26×.
- **A higher learning rate does not make the computation more local.** In our runs it moves the feature out of the first layer and into two to five layers, each with few neurons.
- **For the paper.** The point about method gets a second half. Counts of neurons compared across models follow the learning rate; counts of directions, for these rules, do not. Anyone comparing circuit sizes across models should report a count that does not depend on the neuron basis.
- **Limits.** For a feature with two values the clean-minus-corrupted differences of a layer lie close to one direction, so d50 was likely to come out small whatever the learning rate; rule B could have failed only through the number of layers. `capital` is not a matched control. The neuron count with the learned mask is the firmer of the two results. The public slopes here are on two template seeds and k50; `experiments/public/` has four template seeds and k_cap, and the two give −0.91 and −1.01 for the neurons at λ ≤ 0.1. d50 is an upper bound in one basis, from one decomposition. Patching what an early layer writes also changes what every later layer computes, so a direction of the first layer counts for all that follows from it. One template family a task, two template seeds here. The layers result is post hoc.
