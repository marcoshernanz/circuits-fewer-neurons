# The optimizer: 48 public checkpoints

Task names and measures are defined in `experiments/tasks/README.md`. `dn` is the determiner task of the paper, and a template seed is the paper's prompt set.

**All 48 checkpoints at 130m scored. Rule 1 (the optimizer family): unresolved for neurons, with no difference at the point estimate (0.99×); not judged for directions. Rule 2 (the token budget): the neuron count falls. Like recipes differ 2× to 9.5×.** The direction count cannot be read in these models (see "Results"). The rules and predictions were written after the pilot on four of the 48 checkpoints (below) and before any checkpoint was scored with the full settings. The pilot's values are not used.

## Why

The measure check (`../measure/`) says a higher learning rate writes a rule's feature in fewer neurons and in the same
directions. The obvious cause is Adam: its update is taken coordinate by coordinate, so it could favor the neuron basis,
and more so at a larger step. The test would be to train with an optimizer that has no preferred basis for a weight
matrix (Muon) and see whether the neuron count stops moving. Before training such a model, the same
question can be put to checkpoints that another group already trained.

## The checkpoints

Wen, Hall, Ma and Liang, "Fantastic Pretraining Optimizers and Where to Find Them" (2509.02046), Hub organization
`OptimizerStudy`. One Llama-style architecture (32 layers, width 512, MLP width 2048, SiLU, Llama-3 tokenizer; "130m"
counts the parameters outside the embeddings), one data mix (that of OLMo 2), eleven optimizers, each at its own best
hyperparameters from their sweeps. Names are `{optimizer}_{size}_{n}`; n is the multiple of 20 tokens a parameter, so at
130m n = 1, 2, 4, 8, 16 is 2B, 5B, 10B, 21B, 42B tokens. (These are the model cards' figures. 20 tokens a parameter at 130m is
about 2.6B, and the paper's Appendix C gives the slopes with the exact multiples.)

- Adam family: `adamw`, `nadamw`, `mars`, `cautious`, `mini` (learning rate 0.008 in nearly every card, ε between 1e-10
  and 1e-25, so close to sign descent), `lion` (sign descent), `sophia`.
- Matrix optimizers: `muon` and `scion` (orthogonalized updates on the matrices; AdamW or sign descent on the embeddings
  and the head), `soape` (Adam in Shampoo's eigenbasis, in blocks of 256), `kron` (PSGD).
- 48 checkpoints at 130m (five token budgets for `adamw`, `nadamw`, `muon`, `soape`; four for the rest), and the same at
  300m, 520m and 1.2b. Loss on C4 at 130m: within 0.09 nats of each other at 2B tokens, within 0.03 at 21B.
- What they cannot do: each optimizer comes at one learning rate, so they cannot show a slope in the learning rate. A
  second series (`adam_{1B..128B}_{lr}`, `muon_{...}`) has one learning rate for each token budget, the two confounded.

The scorer runs on them unchanged (`layers[i].mlp.down_proj`), and the four models of the pilot below pass the accuracy gate on both tasks.

## Pilot

`gender` and `dn`, template seed 0, 512 ranking and 256 measuring pairs (half the usual), directions on, at 2B tokens:

```
TASKS=gender,dn TSEEDS=0 POSNS=src MEASURES=dirs CHUNK=128 NTR=512 NEV=256 \
  python experiments/tasks/task_k50.py pilot/NAME.json NAME=PATH
```

| model (2B tokens) | `gender` neurons | `gender` d50 | `dn` neurons | `dn` d50 |
|---|---|---|---|---|
| `adamw_130m_1` | 212 | 12.5 | 55 | 12.0 |
| `nadamw_130m_1` | 7.5 | 2.9 | 155 | 23.7 |
| `muon_130m_1` | 12.8 | 4.0 | 196 | 122 |
| `scion_130m_1` | 104 | 2.4 | 338 | not reached |

Of 65,536 MLP neurons. Scores in `pilot/`.

## Reading

- **No sign that the optimizer family sets the count.** If Adam's coordinate-wise step were the cause, Muon and Scion
  would need many more neurons than the Adam family. On `gender` Muon (13) sits between AdamW (212) and NAdamW (7.5); on
  `dn` the two matrix optimizers are higher (196, 338 against 55, 155), by about as much as the two Adam runs differ from
  each other.
- **Two near-identical recipes differ by 28× on one task.** AdamW and NAdamW share the learning rate, the weight decay
  and the batch; `gender` takes 212 neurons in one and 7.5 in the other. One run each and one template seed, so it
  bounds nothing, but it says what a design with two seeds a cell would be up against.
- **The direction count is not small by construction.** `dn` needs 122 directions in the Muon model and never reaches
  0.5 in the Scion one. In our 153M runs it needs 5 to 8.
- These are four models, one template seed, half-size samples. They decide nothing about the claim; they are enough to
  decide whether to train.

## What follows

- **Do not train.** The pilot gives the hypothesis no support, the scatter between like recipes is as large
  as the effect looked for, the neuron basis of an MLP is preferred by its activation function whatever the optimizer
  (Bird, 2505.13471), and Muon here would need its own learning-rate sweep and a new code path in the trainer.
- **Score all 48 checkpoints at 130m instead.**
  Three rule tasks, two template seeds, neurons and directions. It answers, with rules written first: (1) do the matrix
  optimizers differ from the Adam family in neurons, in directions, or in neither (18 against 30 models); (2) does the
  neuron count fall with the token budget in tuned models (five budgets, eleven optimizers), which our public length
  series left unresolved; (3) how far apart are like recipes. Each outcome is usable: a difference is evidence on the
  cause, no difference with a large scatter is the method point on models tuned by someone else.

## The scoring: rules, written before it

**What is scored.** The 48 checkpoints of `models.txt` (every `OptimizerStudy/*_130m_*`), with `score.py`: `dn`, `gender`
and `bracket`, template seeds 0 and 1, 1024 ranking and 512 measuring pairs, neurons by attribution (k50) and directions
(d50, L50, `one`), `CHUNK=256` as for the other public models. No learned mask and no exact ranking: 65,536 neurons a
model and 48 models; the check of the measure found the mask moves the count by 0.46 to 0.86 and not the conclusion.

**Quantities.** A model passes a task if accuracy is at least 0.85 clean and corrupted on both template seeds. Its value
on a task is the geometric mean over the two seeds; its index N (neurons) or D (directions) the geometric mean over the
three tasks. A model enters an index only if it passes all three and the count is reached on all six units. If more than
a quarter of the models lack D, the rules on directions are not judged and `one` (what the best direction of every layer
carries, the smaller of necessity and sufficiency) is reported in their place.

**Families.** `adam`: adamw, nadamw, mars, cautious, mini, lion, sophia (30 models). `matrix`: muon, scion, kron, soape
(18). SOAP runs Adam in another basis, in blocks of 256, so its place is arguable: it is `matrix` in the rule and every
number is also given without it. The four pilot models are part of the 48; their pilot values (one seed, half samples)
are not used.

**Rule 1: the optimizer family.** Fit ln N = a_tokens + b [matrix], one intercept for each token budget. The test is a
permutation over optimizers: all 330 ways to call four of the eleven `matrix`, two-sided. The interval is a bootstrap over
optimizers within family.
- **"More neurons under the matrix optimizers"** if b ≥ ln 2 and p < 0.05. This is what "Adam's coordinate-wise step is
  the cause" predicts, together with no such difference in D.
- **"Fewer"** if b ≤ −ln 2 and p < 0.05.
- **"No difference by family"** if the whole interval is inside (−ln 2, +ln 2).
- **Unresolved** otherwise.
The same fit and words for D.

**Rule 2: the token budget.** Fit ln N = a_optimizer + c ln(tokens), one intercept for each optimizer; interval by
bootstrap over optimizers. **"Falls with the budget"** if the interval is below zero; **"rises"** if above;
**"flat"** if inside (−0.25, +0.25); unresolved otherwise. The same for D. The budget is not the only thing that
changes along it: each optimizer was tuned again at each budget (the batch doubles at 21B for some, Muon's learning rate
halves after 2B). The public length series had c = −0.53 (−0.77 to −0.30); our runs through training, −0.41 ± 0.12.

**Rule 3: like recipes (no verdict, a number).** adamw, nadamw, mars, cautious and mini share the learning rate (0.008;
`mars` 0.016 at 2B), the weight decay and nearly everything else. At each budget, the largest over the smallest N among
them, and the standard deviation of ln N around the budget's mean, next to the same between our own seeds (2–3×).

**Not tested.** The slope in the learning rate: one learning rate an optimizer, and their scales differ.

**Predictions.**
1. All 48 pass the gate on the three tasks: 80%. The four in the pilot pass on two.
2. Rule 1 for N: "no difference by family" 35%, unresolved 45%, "more" 15%, "fewer" 5%. Best guess b = +0.3.
3. Rule 1 for D: not "more" and not "fewer": 85%.
4. Rule 2 for N: "falls" 60%, best guess c = −0.3; unresolved 30%; flat or rises 10%.
5. Rule 2 for D: "flat" 50%; d50 is not reached somewhere on `dn` in at least three models: 60%.
6. Rule 3: the five differ by more than 3× at three or more of the four budgets they share: 60%.

**What each outcome does to the paper.** "More" for N with nothing for D: evidence on the cause, from tuned models of
another group; then the training experiment is worth running. "No difference" or unresolved with a large spread
under rule 3: the optimizer is not shown to matter, and the spread between like recipes goes into the method point.
"Falls" under rule 2: the training-length effect holds in tuned models under eleven optimizers.

**Time.** One g7e.4xlarge GPU instance, four workers (`experiments/optimizers/run.sh`), about half an hour; it shuts
itself down after 100 minutes whatever happens.

## As run

- One `g6e.4xlarge` GPU instance (an L40S, not the g7e.4xlarge planned), 13:06 to about 15:03 UTC on 2026-11-16, with four
  workers at first and eight after 12 minutes, under a guard raised to 120 minutes. The instance terminated itself.
- All 48 checkpoints scored, 288 units, no errors. Scores in `results/` (one file a checkpoint) and in the public bucket
  `hf://buckets/marcoshernanz/wd-circuit-sparsity` under `scores/optimizers/`. `python experiments/optimizers/analyze.py` writes `results/optimizers.md`, which has every
  table. Its last section ("Not in the rules") was added after the scores were seen.

## Results

Every model passes the gate on the three tasks.

### Neurons

The index (geometric mean over `dn`, `gender`, `bracket`), of 65,536 MLP neurons:

| optimizer | family | 2B | 5B | 10B | 21B | 42B |
|---|---|---|---|---|---|---|
| `adamw` | adam | 181 | 98 | 50 | 79 | 60 |
| `cautious` | adam | 172 | 66 | 101 | 40 | |
| `lion` | adam | 194 | 40 | 139 | 39 | |
| `mars` | adam | 116 | 67 | 363 | 67 | |
| `mini` | adam | 326 | 128 | 192 | 67 | |
| `nadamw` | adam | 58 | 63 | 38 | 40 | 25 |
| `sophia` | adam | 232 | 190 | 152 | 36 | |
| `kron` | matrix | 41 | 40 | 104 | 50 | |
| `muon` | matrix | 75 | 64 | 27 | 59 | 55 |
| `scion` | matrix | 272 | 522 | 278 | 232 | |
| `soape` | matrix | 56 | 92 | 76 | 73 | 67 |
| **adam, geometric mean** | | 163 | 83 | 116 | 50 | 38 |
| **matrix, geometric mean** | | 83 | 105 | 88 | 84 | 60 |

- **Rule 1: unresolved, and the point estimate is no difference.** b = −0.01 (−0.63 to +0.78), p = 0.99: the matrix
  optimizers take 0.99× the neurons of the Adam family. The interval's upper end passes ln 2 = 0.69, so the rule does
  not say "no difference". Without `soape`: +0.04 (−0.71 to +1.13). By task: `dn` +0.19, `gender` −0.20, `bracket`
  −0.01, none near significance. "More neurons under the matrix optimizers", which is what "Adam's coordinate-wise step
  is the cause" predicts, has no support. Three of the four matrix optimizers sit at or below the Adam family; `scion`
  alone is high (232 to 522).
- **Rule 2: falls with the budget.** c = −0.24 (−0.39 to −0.11) over the 48 models. About half the slope of the public
  length series (−0.53) and of our runs through training (−0.41). By task: `dn` −0.24 (−0.37 to −0.12), `gender` −0.59
  (−0.96 to −0.28), `bracket` +0.11 (−0.10 to +0.28), so not on `bracket`.
- **Rule 3: like recipes differ 5.6×, 2.0×, 9.5× and 2.0×** at 2B, 5B, 10B and 21B tokens (adamw, nadamw, mars,
  cautious, mini; the pooled spread is 1.83×, a standard deviation of 0.60 in ln). On `gender` alone: 37×, 5.3×, 131×
  and 2.7×. Our own seeds of one recipe differ 1.3× to 4.0× at 153M and weight decay 0.1 (rule 3 was written with 2–3×, the
  figure known then). So at two budgets five near-identical recipes are as far apart as seeds, and at
  two they are much further.
- **Over all 48 models the index runs from 25 to 522, 21×.** One architecture, one data mix, each recipe tuned by its
  authors, losses within 0.09 nats at a budget.

### Directions: not readable here

- **d50 is not reached in 49 of 288 units** (`bracket` 32, `dn` 13, `gender` 4), so 19 models have no direction index
  and the rules on directions are not judged, as written. In their place, what one direction a layer carries: 0.58 at
  2B tokens falling to about 0.45 at 42B, the same in both families (b = −0.02, −0.10 to +0.04).
- **Why (found after the scores).** With everything the MLPs write at the source patched (`full`), these models move
  0.65 of a rule's effect on average (0.71 at 2B, 0.61–0.64 from 10B on; `bracket` 0.56). In the 45 checkpoints of the
  measure check it is 0.90, and 0.8 or more in 93% of units; here in 8%. The threshold of 0.5 is then close to the
  ceiling, and d50 follows the ceiling, not the optimizer:

  | `full` of the unit | units with a d50 | d50, geometric mean | units without |
  |---|---|---|---|
  | below 0.5 | 4 | 3,557 | 29 |
  | 0.5 to 0.6 | 17 | 2,084 | 18 |
  | 0.6 to 0.7 | 112 | 136 | 2 |
  | 0.7 to 0.8 | 83 | 14 | 0 |
  | 0.8 and above | 23 | 3.4 | 0 |

  Where the MLPs at the source carry 0.8 or more, a rule takes 3.4 directions, the figure of our runs. Elsewhere d50
  measures how far the ceiling is above 0.5. The rise of the direction index with the budget among the 29 models that
  have one (+0.87) is this and no more.
- **The neuron count leans on the ceiling too**, less: ln N and a model's mean `full` correlate −0.47 over the 48
  models. `full` falls a little with the budget, which would raise N; N falls all the same.
- **For the measure.** In a deep narrow model (32 layers, width 512) a third of a rule's effect does not pass through
  the MLPs at the source token. Both counts should be given with `full`, and d50 read only where `full` is high (0.8).
  This was not a condition before; it is one now.

### A lead, not a result: the fall with the budget is in the Adam family

The analysis written before the scores had rule 2 by family as two columns and no test between them. After the scores:

| | slope of ln N on ln(tokens) |
|---|---|
| Adam family (30 models) | −0.39 (−0.55 to −0.26) |
| matrix optimizers (18 models) | −0.01 (−0.11 to +0.11) |

- By optimizer: `adamw` −0.33, `cautious` −0.52, `lion` −0.49, `mars` 0.00, `mini` −0.57, `nadamw` −0.28, `sophia`
  −0.73; `kron` +0.19, `muon` −0.10, `scion` −0.12, `soape` +0.02.
- The difference, +0.38, has p = 0.015 by the permutation of rule 1 (330 labelings); 0.027 without the 42B models;
  0.027 with the model's `full` held fixed.
- This is why rule 1 sees nothing on average: at 2B tokens the Adam family uses more neurons (163 against 83), at 21B
  fewer (50 against 84).
- It would fit "a coordinate-wise optimizer writes a rule into fewer neurons as training goes on, and an optimizer
  with no preferred basis for a matrix does not". It was seen after the scores, among several things looked at, with
  four optimizers on one side. It is a lead. The same study has 44 checkpoints at 300m (width 768, the same eleven
  optimizers and budgets), not scored: a rule written first could test it there.

### Predictions

| | prediction | outcome |
|---|---|---|
| 1 | all 48 pass the gate (80%) | **held** |
| 2 | rule 1, neurons: unresolved 45%, no difference 35%; best guess b = +0.3 | unresolved, as the likeliest guess; b = −0.01, not +0.3 |
| 3 | rule 1, directions: not "more" and not "fewer" (85%) | not judged (19 models without D); among the 29 with one, +0.22, p = 0.67 |
| 4 | rule 2, neurons: falls (60%), c about −0.3 | **held**: −0.24 |
| 5 | rule 2, directions: flat (50%) | not judged; among the 29 it rises, so it would have **failed** |
| 5 | d50 not reached on `dn` in at least three models (60%) | **held**: nine models |
| 6 | the five like recipes differ by more than 3× at three or more of four budgets (60%) | **failed**: at two of four |

### Reading

- **The optimizer family is not shown to set the neuron count.** By the text written first, the training experiment
  (Muon against Adam) is not run.
- **The training-length effect holds in tuned models of another group**, at half the size found before, and by a post
  hoc split only under the Adam family, where it is −0.39, next to our −0.41.
- **For the point about method.** In 48 models of one architecture and one data mix, tuned by their authors to nearly
  the same loss, the neuron count of the same three rules runs over 21×, and over 2× to 9.5× among five recipes that
  differ in a detail of Adam. A neuron count compared across two models says little unless the recipe is the same and
  seeds are shown.
- **Limits.** One checkpoint a cell: no seeds, so recipe and seed cannot be told apart in rule 3. Two template seeds,
  attribution only (the mask would lower the counts by 0.5–0.9×). The budget is confounded with re-tuning at each
  budget. The direction result of the measure check is neither confirmed nor contradicted here.
