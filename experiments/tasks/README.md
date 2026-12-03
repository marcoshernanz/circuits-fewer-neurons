# More tasks on the stored checkpoints

The first batch was scored on 2026-11-11. All 57 final checkpoints are scored on the five tasks and four template seeds. Four of the five tasks follow the learning rate; the stored fact (`capital`) goes the other way. "Results (2026-11-11)" has the numbers; everything before it was written before the scoring. A second batch followed (2026-11-11 and 2026-11-12): more fact tasks (A), neuron sizes and the cost of removing a circuit (B), and circuits through training (C). Its design was written before the scoring; its results are the last section. In short: the fact exception is a pattern, the small circuits are not just a few large neurons, and the fact circuits follow the learning rate early in training and grow later at the higher learning rates. A check added afterward (D) shows that the growth of the fact circuits with the learning rate comes from the 0.5 threshold of k50: at the higher learning rates the neurons at the source position hold only 0.5–0.7 of a fact, and with a measure that allows for it the learning rate does little to a fact circuit.

Experiment 3 (`experiments/mechanism/`) ended with a claim: **the learning rate sets the size of task circuits.** It rests on two tasks that behave differently:

- **SVA** (two templates): the circuit shrinks toward a floor of about 12–20 neurons. Cells with the same final loss have the same size, whatever their learning rate.
- **Greater-than**: the circuit keeps the size the learning rate set. At the same final loss, a 4× higher learning rate gives a circuit 2.6× smaller.

Two tasks cannot say which is the usual case, or whether the learning rate matters at all beyond them. This step measures five more tasks on the final checkpoints of the same 57 runs. No new training.

Notation. λ is the weight decay and η the peak learning rate; a cell is one (λ, η, schedule) setting, and the grid is its 36 cosine runs. SVA-PP and SVA-RC are subject–verb agreement across a prepositional phrase and across a relative clause. A template seed is what the paper calls a prompt set. k_cap (section D) is the paper's half-height count.

## Tasks

Each task is a set of prompt pairs. The clean and the corrupted prompt differ in one token, the **source**. Each pair has a good and a bad next token, and for the corrupted prompt the bad one is right. The metric is log p(good) − log p(bad) at the last position.

| task | clean prompt → good / bad | source |
|---|---|---|
| `dn` | "The teacher saw these old" → " books" / " book" | this/these, that/those |
| `gender` | "The king said that" → " he" / " she" | the gendered noun |
| `bracket` | "The results (see Table 3" → ")" / "]" | the opening bracket |
| `capital` | "The capital of France is" → " Paris" / " Rome" | the country |
| `verb` | "The man will never" → " go" / " gone" | will/has |

- They cover agreement (`dn`), a lexical feature (`gender`), a symbol to be closed (`bracket`), a stored fact (`capital`) and verb morphology (`verb`).
- Two more were tried on the pilot runs and dropped, because the model does not solve them: next day or month ("The day after Monday is", accuracy 0.67) and indirect-object identification (accuracy 0.45).

## Measure

As for SVA (`pilots/public-sweeps/sweep_k50.py`), in `task_k50.py`:

- Units are the 24,576 MLP neurons at one position, the source. For SVA that position is the subject.
- Neurons are ranked by attribution, (activation − mean) × gradient of the clean metric, on 1,024 pairs.
- **k50** is the smallest k with min(necessity, sufficiency) ≥ 0.5 on 512 measuring pairs, drawn independently from the same templates, so some are also ranking pairs (`results/overlap.txt`, written by `overlap.py`, gives the share). Necessity is the share of the clean metric lost when the top k are mean-ablated. Sufficiency is the share of the clean-minus-corrupted metric moved when they are patched in from the corrupted run.
- A run's value is the geometric mean of k50 over template seeds 0–3.
- **Check against the old scorer.** With the SVA-PP template, `task_k50.py` gives the same k50 as `sweep_k50.py` to every digit, on both pilot finals and two template seeds (45.558, 41.481, 86.010, 97.466).
- The last position was tried too and dropped: for `gender`, `bracket` and `capital` its neurons never reach 0.5 (ceilings 0.32–0.47), so k50 is not defined there.

**Gate.** A run counts for a task if accuracy is at least 0.85 on the clean and on the corrupted prompts, on every template seed. A task counts if at least 52 of the 57 runs pass.

- The gate was 0.9 until the pilot table below. `dn` sits at 0.90–0.94 on the pilot finals, so a gate at 0.9 would pass or drop a run on noise. It was lowered to 0.85 before any of the 57 runs was scored with the full settings.
- The analysis is repeated at 0.9 as a check (`GATE=0.9`).
- A task that does not count is reported and left out of the counts below.

## What was known before fixing this

- **The pilot finals** (seed 0, λ = 0.1 and λ = 1 at η = 6e-4; not among the 57 runs) were used to write and test the tasks. Geometric mean of k50 over template seeds 0–3, and the lowest accuracy:

  | task | λ = 0.1 | λ = 1 | lowest accuracy |
  |---|---|---|---|
  | `dn` | 195 | 238 | 0.895 |
  | `gender` | 194 | 208 | 0.986 |
  | `bracket` | 80 | 155 | 1.000 |
  | `capital` | 594 | 520 | 0.996 |
  | `verb` | 757 | 922 | 1.000 |

  - The four template seeds agree closely: the SD of ln k across them is about 0.07.
  - On this one seed, four of the five circuits are smaller at λ = 0.1, the opposite of SVA-PP at the same learning rate (2.80× larger at λ = 0.1 over five seeds). One seed per λ cannot say whether that is noise.

- **Three of the 57 runs**, scored with 64 and 32 pairs while testing the download loop, on template seed 0:
  - `gender`: 1.8 at (λ = 0.1, η = 4.8e-3), 143 at (λ = 1, η = 6e-4), 110 at (λ = 1 → 0.1 at step 1,250);
  - `bracket`: 14, 61 and 63 in the same order.
  - So one run already hints that `gender` and `bracket` are much smaller at the highest learning rate.

## Questions, and what is fixed in advance

Cells are those of experiment 3 (`experiments/mechanism/efflr_runs.py`): 57 runs in 15 cells, 36 of them in the cosine grid. Ratios are of geometric means with a 95% interval (Welch on logs), as before.

1. **Does the circuit follow the learning rate?** Per task, the slope of ln k on ln η over the 36 grid runs, with ln λ as a second regressor.
   - A task **follows the learning rate** if the slope is negative with its 95% interval below zero.
   - For reference, the same fit is reported for SVA-PP, SVA-RC and greater-than.
2. **At the same loss, does the learning rate still matter?** The two best-tuned cells have the same final loss: λ = 1 at η = 1.2e-3 (3.160) and λ = 0.1 at η = 4.8e-3 (3.158), five runs each. The ratio of their sizes, lower learning rate over higher:
   - interval above 1: the circuit **keeps the size the learning rate set**, like greater-than (2.57×, 1.62–4.08);
   - interval that includes 1 and excludes 2: the circuit is **at a floor**, like SVA-PP (0.75×, 0.50–1.15);
   - interval below 1: **weight decay itself matters**. The higher λ gives the smaller circuit at tuned learning rates, although its learning rate is 4× lower;
   - interval that includes both 1 and 2: unresolved.
3. **Does a weight-decay sweep at a fixed learning rate overstate weight decay?** The ratio λ = 0.1 over λ = 1 at η = 6e-4 (five runs each), against the same ratio with each λ at its best learning rate (λ = 0.1 at η = 4.8e-3 over λ = 1 at η = 1.2e-3, the inverse of question 2's number). For SVA-PP these are 2.80× and 1.33×.
4. **Loss or learning rate?** Across all runs, R² of ln k on the final loss, on ln η and ln λ, and the coefficient of ln η given the other two.

Also reported, without a rule: the schedule (cosine against a held learning rate), the switches, and how the tasks correlate across runs.

**Predictions.**
- If the learning rate sets circuit size in general: at least four of the five tasks follow the learning rate, or all but one of those that count (question 1), and at η = 6e-4 the λ ratio is above 1 and larger than the tuned ratio for most of them (question 3).
- Question 2 is open. It is the question this step exists to answer.

**What the result changes.**
- Four or five tasks follow the learning rate: the claim stands on seven or eight tasks, and the follow-up runs go ahead in the order of `experiments/mechanism/README.md` ("What comes after").
- Two or fewer: the claim is about SVA and greater-than only. That is too narrow for a general claim, and the plan is rethought before any more runs.
- Three: mixed. The paper would have to say which kinds of task follow the learning rate, and the next step is more tasks, not more runs.

## Limits known in advance

- The templates are narrow and synthetic, and all prompts are 5–7 tokens long.
- Only one position is measured. A circuit that moves to other positions or into attention would look smaller here.
- Only final checkpoints. Whether these circuits shrink through training, as SVA's does, needs the earlier checkpoints (313 GB in the public bucket `hf://buckets/marcoshernanz/wd-circuit-sparsity`, a few hours on a GPU).
- The cells have 1 to 5 runs. Ratios between 3-run cells resolve about 2×, not 1.3×.

## How to run

- `python experiments/tasks/score_stored.py 4768 0,1,2,3` from the repo root. For each run it downloads the final checkpoint from the bucket (set by `BUCKET` near the top of the script), scores it and deletes the weights. A restart skips what is done. 23 s per task and template seed on an idle M4, 45 s in practice, so about 3.5 hours per template seed.
- `python experiments/tasks/analyze.py` writes `results/tasks.md`.

## Results (2026-11-11)

- `results/tasks.md` has every table, and `results/tasks_gate0.9.md` the same at the stricter gate.
- `results/tasks_t0.md` is the preview on template seed 0 alone, kept for the record. One reading changed since: `dn` at the same loss is unresolved, not "keeps the size".

![Circuit size against the peak learning rate, eight tasks](figures/tasks.png)

Small dots are runs of the cosine grid, large dots are cell means. Blue is λ = 0.1 and orange is λ = 1.

**The gate.** All five tasks count.
- `dn`, `gender`, `bracket` and `capital` pass on 57 of 57 runs. `verb` passes on 56: one run at λ = 0.1, η = 4.8e-3 has no finite k50.
- The lowest accuracy is 0.88 for `dn` and 0.97 or more for the others.
- **Noise.** The SD of ln k across template seeds is 0.03–0.08. Across training seeds within a cell it is 0.18 (`capital`), 0.36 (`dn`), 0.48 (`gender`), 0.76 (`verb`) and 0.84 (`bracket`). So ratios between cells are wide for `bracket` and `verb`.

**Question 1. Four of the five tasks follow the learning rate.**

| task | slope of ln k on ln η (95% interval) | a 2× higher η gives | follows η |
|---|---|---|---|
| `dn` | −0.83 (−1.03 to −0.63) | 1.8× smaller | yes |
| `gender` | −1.14 (−1.43 to −0.84) | 2.2× smaller | yes |
| `bracket` | −1.23 (−1.64 to −0.83) | 2.3× smaller | yes |
| `verb` | −0.62 (−1.09 to −0.15) | 1.5× smaller | yes |
| `capital` | +0.33 (+0.08 to +0.58) | 1.3× larger | no |
| SVA-PP | −1.03 (−1.33 to −0.73) | 2.0× smaller | yes |
| SVA-RC | −1.13 (−1.42 to −0.84) | 2.2× smaller | yes |
| greater-than | −0.90 (−1.11 to −0.70) | 1.9× smaller | yes |

- **From η = 6e-4 to 4.8e-3 at λ = 0.1** (5 runs each) the circuit is 4.7× smaller for `dn` (3.1–7.2), 15.6× for `gender` (5.0–48.7), 8.0× for `bracket` (4.5–14.4) and 3.1× for `verb` (1.5–6.3). For `capital` it is 2.1× larger (1.6–2.9).
- **`dn`, `gender` and `bracket` behave like the old tasks.** Their slopes are within the range of SVA and greater-than, and across runs they correlate 0.7–0.8 with both.
- **`verb` follows weakly.** It passes the rule, but its cell means are not monotone (573, 502, 1,134 and 188 neurons at λ = 0.1), the slope at λ = 0.1 alone is −0.38 ± 0.27, and η and λ explain 17% of its variance.
- **`capital` goes the other way,** and it is not noise: its seed spread is the smallest of all. The cells at λ = 0.1 have 583, 749, 1,635 and 1,249 neurons, and the one run at λ = 1, η = 2.4e-3 has 7,309. It does not correlate with the other tasks (−0.01 with SVA-PP).

**Question 2. At the same loss, no new task is at a floor.** Ratio of λ = 1, η = 1.2e-3 over λ = 0.1, η = 4.8e-3:

| task | ratio (95% interval) | reading by the rule |
|---|---|---|
| `gender` | 4.25× (1.12–16.13) | keeps the size the learning rate set |
| `dn` | 1.56× (0.97–2.49) | unresolved |
| `bracket` | 1.58× (0.37–6.72) | unresolved |
| `verb` | 0.97× (0.24–3.91) | unresolved |
| `capital` | 0.37× (0.31–0.45) | "weight decay matters" |
| SVA-PP | 0.75× (0.50–1.15) | floor |
| greater-than | 2.57× (1.62–4.08) | keeps the size the learning rate set |

- **The label for `capital` is wrong.** The rule did not foresee a circuit that grows with the learning rate. In the fit, λ has no weight for `capital` (+0.01 ± 0.09); the cell with the higher learning rate is the larger one.
- **Within λ = 0.1 at the same loss** (η = 2.4e-3 over 4.8e-3, 3 against 5 runs): `gender` 4.09× (1.18–14.17), `bracket` 2.38× (0.65–8.75), `dn` 1.62× (0.48–5.55), `verb` 6.03× (0.44–83).
- **Question 4 points the same way.** With the final loss and ln λ held fixed over all 57 runs, the coefficient of ln η is −0.58 ± 0.10 for `dn`, −1.03 ± 0.15 for `gender` and −0.79 ± 0.22 for `bracket`. It is −0.81 ± 0.13 for greater-than and −0.08 ± 0.10 for SVA-PP. For `verb` it is −0.29 ± 0.23.
- **R² of ln k on the loss alone, and on ln η with ln λ:** `dn` 0.56 and 0.68, `gender` 0.43 and 0.70, `bracket` 0.41 and 0.50, `verb` 0.17 and 0.17, `capital` 0.01 and 0.28. SVA-PP has 0.76 and 0.46, greater-than 0.33 and 0.63.
- **Reading.** Three new tasks side with greater-than: the learning rate counts beyond the loss. SVA, where the final size reads off the loss, looks like the special case. Only `gender` is resolved by the pair of cells fixed in advance.

**Question 3. The prediction failed.** The effect of weight decay at a fixed learning rate does not carry over from SVA.

| task | λ = 0.1 over λ = 1 at η = 6e-4 | at η = 1.2e-3 | each λ at its best η |
|---|---|---|---|
| `dn` | 0.94× (0.68–1.30) | 1.79× (0.78–4.11) | 0.64× (0.40–1.03) |
| `gender` | 1.21× (0.81–1.82) | 1.32× (0.24–7.35) | 0.24× (0.06–0.89) |
| `bracket` | 0.88× (0.40–1.93) | 2.95× (0.37–23.32) | 0.63× (0.15–2.69) |
| `capital` | 0.99× (0.71–1.37) | 1.61× (1.28–2.02) | 2.68× (2.22–3.25) |
| `verb` | 0.55× (0.33–0.94) | 2.75× (0.37–20.49) | 1.03× (0.26–4.16) |
| SVA-PP | 2.80× (1.53–5.14) | 2.47× (0.91–6.68) | 1.33× (0.87–2.02) |
| greater-than | 1.30× (0.78–2.15) | 1.46× (0.44–4.79) | 0.39× (0.25–0.62) |

- **At η = 6e-4, weight decay does nothing to four of the new circuits,** and `verb` is smaller at the lower λ.
- **At η = 1.2e-3 the direction is SVA's,** but only `capital` is resolved (3 against 5 runs).
- **Over the grid,** the coefficient of ln λ is between −0.07 and −0.23 for the four tasks that follow η, and none is beyond two standard errors. For SVA-PP it is −0.30 ± 0.11 and for greater-than −0.20 ± 0.07.
- **With each λ at its best learning rate, the lower weight decay gives the smaller circuit** for `gender` (4.2×), greater-than (2.6×) and, nearly resolved, `dn` (1.6×). The reason is that its best learning rate is 4× higher.
- So the 2.7× effect of weight decay that started this project belongs mostly to SVA.

**Reported without a rule.**
- **The schedule.** A learning rate held at its peak gives smaller circuits than cosine decay at the same peak. Cosine over held: `gender` 1.31× (1.12–1.53) at λ = 0.1 and 2.09× (1.27–3.47) at λ = 1; `dn` 1.53× and 1.87×, `bracket` 1.67× and 2.98×, `verb` 1.29× and 2.48×, all unresolved; `capital` 1.15× and 0.99×.
- **The switches.** Changing λ during training moves none of the new circuits (ratios to the grid cell 0.82–1.27; `verb` 0.63× for 0.1 → 1, unresolved). For SVA-PP the switch 0.1 → 1 gave 2.19×.

**The check at a gate of 0.9.** `dn` then passes on 49 of 57 runs and does not count, so three of four tasks follow the learning rate. On its 30 passing grid runs the slope of `dn` is the same (−0.82, −1.04 to −0.60). No other number changes.

**What it changes.**
- **By the rule fixed in advance, the claim stands on seven tasks:** SVA-PP, SVA-RC, greater-than, `dn`, `gender`, `bracket` and `verb`.
- **The claim needs a boundary.** The tasks that follow the learning rate are rules: agreement, a lexical feature, a bracket to close, a verb form, a comparison. The one stored fact does not. One task cannot say whether facts in general behave so.
- **"Weight decay acts mostly through the learning rate" is too strong.** That account was built on SVA. For the new tasks weight decay at a fixed learning rate does little, and the comparison at tuned learning rates favors the lower λ. The simpler statement fits all the tasks: the learning rate sets the size, and weight decay matters little next to it.
- **The steps of `experiments/mechanism/README.md` ("What comes after") change in value.**
  - Step 3 (learning rates at and above the optimum) gains. Five seeds at λ = 0.1, η = 2.4e-3 would make the same-loss pair within one λ resolve about 2×, where `gender` (4.1×), `bracket` (2.4×) and greater-than (2.7×) now sit. Two more seeds at λ = 1, η = 2.4e-3 would say whether the 7,309 neurons of `capital` there are real.
  - Step 2 (the causal test of the effective learning rate) loses. It tests how weight decay acts on SVA, which is now the exception.

**Not explained.**
- Why the `capital` circuit grows with the learning rate. A guess, not tested: the fact for each of the 30 countries sits in its own neurons, so k50 over many countries counts a union, and that union need not shrink when single rules do.
- Whether the smaller circuits are smaller in the whole network. Only the source position is measured.

**Still open on the stored checkpoints.**
- Whether the new circuits shrink through training, as SVA's does. This needs the earlier checkpoints of a few cells.
- Whether size matters: the loss on ordinary text when a circuit's k50 neurons are removed.
- Whether the small circuits are a few unusually large neurons, and whether a run's late circuit is a subset of its early one.

## Second batch: more facts, and three checks (design, 2026-11-11)

The first batch left one exception (`capital`) and three open questions, all answerable on the stored checkpoints. This section was written before the scoring; the pilots it rests on are listed in each part.

### A. Is `capital` a pattern for facts, or a one-off?

Three more tasks that ask for a stored fact, and one variant of `capital`:

| task | clean prompt → good / bad | source | items |
|---|---|---|---|
| `language` | "The official language of France is" → " French" / " Italian" | the country | 30 countries, 26 languages |
| `city` | "The city of Paris is in" → " France" / " Italy" | the city | 45 cities, 31 countries |
| `continent` | "The country of France is in" → " Europe" / " Asia" | the country | 39 countries, 3 continents |
| `capital4` | `capital` on four of its 30 countries, drawn by the template seed | the country | 4 |

- Same measure, same gate (0.85 on every template seed, 52 of 57 runs), template seeds 0–3, the 57 final checkpoints.
- `continent` sits near the gate (0.86–0.96 on three checkpoints), so it may not count.

**Tried and dropped** (two pilot finals and one of the 57 runs, template seed 0):
- `opposite` ("The opposite of hot is"), `past` ("Today we go and yesterday we") and `plural` ("There is one book here and there are two"). The model solves them (accuracy 0.93–1.00), but the neurons at the source carry little of the task: k50 is 2,069–7,644, a tenth to a third of all neurons, and the top 1,024 reach a necessity of only 0.14–0.33. That number counts a large part of the network, not a circuit.
- `color` ("The color of grass is"): accuracy 0.57.
- A second template for `continent` ("France is a country in"): the same accuracy (0.88–0.90) and size (185–189). The first was kept.

**What was known before fixing this.** Template seed 0; the first two columns are the pilot finals (seed 0, not among the 57), the third is one of the 57 runs.

| task | λ = 0.1, η = 6e-4 | λ = 1, η = 6e-4 | λ = 0.1, η = 4.8e-3 (seed 1) |
|---|---|---|---|
| `language` | 623 | 581 | 1,612 |
| `city` | 501 | 672 | 723 |
| `continent` | 268 | 288 | 363 |
| `capital4` (four template seeds) | 255 | 279 | 414 |
| `capital` (cell means, first batch) | 583 | 591 | 1,249 |

- So on one run at the highest learning rate all three fact circuits are larger than on the pilots, `language` by 2.6×. This hints at "pattern".
- `capital4` is 2–3× smaller than `capital` with 30 countries, and on that one run it is still larger at the high learning rate (1.6×).

**Rule.** The fit of question 1: the slope of ln k on ln η over the 36 grid runs, with ln λ. A task **follows the learning rate** if the 95% interval is below zero, and **goes the other way** if it is above zero.
- **Pattern:** none of the new fact tasks that count follows the learning rate. The boundary of the claim is then "rules, not stored facts".
- **One-off:** every new fact task that counts follows it, and at least two count. `capital` is then an oddity of that task.
- **Mixed:** anything else. The boundary is not "facts", and the write-up has to say so.
- **Prediction:** pattern, and `language` goes the other way.

**`capital4`, a diagnostic without a rule.** The guess under "Not explained" was that k50 over many countries counts a union of per-country neurons. With four countries the union is small.
- If `capital4` follows the learning rate while `capital` does not, the exception is about the number of items, not about facts.
- If `capital4` behaves like `capital`, the guess is wrong: a fact circuit grows with the learning rate even for a few items.
- Its countries change with the template seed, so its spread across template seeds is larger (189–332 on one pilot final) and the four seeds matter more here.

Questions 2 and 3 are reported for the new tasks as tables, without a rule.

### B. Are the small circuits a few large neurons, and what does removing a circuit cost?

`checks.py`, on the 57 final checkpoints, with 16,384 tokens of ordinary text (64 windows of 256 tokens from the validation shard).

- **The size of a neuron** is what it writes into the residual stream: the standard deviation of its activation over the text times the norm of its output weights.
- **Concentration** is the participation ratio of the squared sizes, (Σs²)² / Σs⁴. It is the number of neurons that would hold the same total if they were equal. Also reported: the share held by the largest 1% of neurons, and the loss increase when the 64, 256 and 1,024 largest are removed.
- **Removing a circuit:** its neurons are set to their mean activation at every position, and the loss on the text is compared with the intact model on the same tokens. The circuit is the first ⌈k50⌉ neurons of the task's ranking on template seed 0. Two controls: random neurons with the same count per layer (3 draws), and neurons of the same size (for each circuit neuron, the nearest unused one in size within its layer).
- Circuits: the nine tasks of this folder, SVA-PP, SVA-RC and greater-than (from the rankings stored in experiment 3; greater-than by its own measure).

Questions:
1. **Does a higher learning rate concentrate the network?** The slope of ln(participation ratio) on ln η over the grid, with ln λ.
2. **Is a small circuit just the large neurons?**
   - Where the circuit's neurons stand: their median size percentile within their layer, and the share of them among the largest 1% of their layer, by cell.
   - The fit of question 1 with ln(participation ratio) added. **Concentration accounts for the learning rate** on a task if the interval of the ln η coefficient then includes zero and that of the participation ratio does not.
   - The correlation of ln k with ln(participation ratio) within cells, where the learning rate is fixed.
3. **Does a smaller circuit cost less to remove?** By cell: the loss increase in total and per neuron, against both controls. No rule. Two readings to tell apart:
   - the small circuit is a few neurons that ordinary text also leans on (a high cost per neuron, above the same-size control);
   - the small circuit is specific to its task (a cost near that of random neurons).

**What was known before fixing this** (the one run at λ = 0.1, η = 4.8e-3 used to test the script):
- The participation ratio is 981 of 24,576. The third and fourth layers have a few giant neurons (participation ratios 33 and 3.2 of 2,048), the largest 1% hold 20% of the squared size, and removing the 64 largest costs 0.11 nats (random 64: 0.002).
- SVA's 10 neurons are at the 96th–97th percentile of their layers and `gender`'s 2 neurons at the 99th, but none is among the largest 1% of the network.
- Removing SVA-PP's 10 neurons costs 0.0046 nats: 3× the same-size control and about 8× random neurons (0.0016 and 0.0006). For the fact tasks the cost is about that of same-size neurons.
- Random draws of 2–16 neurons differ by about 1e-4 nats, so a cost of 1e-3 is measurable.

**Limits.** Removal at every position is a cruder cut than the one that defines k50 (one position). A circuit above 1,024 neurons is cut to the stored ranking and flagged (`capital` and `language` at high learning rates). One template seed. The windows are 256 tokens, so the loss is higher than the run's validation loss (3.31 against 3.16 on that run).

### C. Do the new circuits shrink through training, and by dropping neurons?

- **Cells:** λ = 0.1 at η = 6e-4 and 4.8e-3, λ = 1 at η = 6e-4 and 1.2e-3, seeds 1–3 of each.
- **Checkpoints:** steps 500, 1000, 1500, 2000, 3000, 4000 and the final one. Template seed 0. The five tasks of the first batch and the four above.
- A task counts at a checkpoint if accuracy there is at least 0.85.

Questions:
1. **Does the circuit shrink through training?** For each cell, k50 at each step over k50 at the end. For SVA-PP this is 1.7–9× from step 1000 where the learning rate is 6e-4 or more.
2. **When does the learning rate show?** The ratio between the cells at each step.
3. **Is the final circuit inside the early one?** `subset.py`: the share of the final circuit that is in the circuit of an earlier step, against chance (the earlier circuit's size over 24,576).

**What was known before fixing this.** The SVA rankings of every checkpoint were stored in experiment 3, so `subset.py` already ran on them (`results/subset.md`):

| cell | SVA-PP k50, step 1000 → end | share of the final circuit inside the one at step 1000 |
|---|---|---|
| λ = 0.1, η = 6e-4 | 199 → 66 | 0.65 |
| λ = 0.1, η = 1.2e-3 | 134 → 32 | 0.81 |
| λ = 0.1, η = 2.4e-3 | 46 → 18 | 0.91 |
| λ = 0.1, η = 4.8e-3 | 27 → 16 | 0.79 |
| λ = 1, η = 6e-4 | 211 → 23 | 0.70 |
| λ = 1, η = 1.2e-3 | 104 → 12 | 0.95 |
| λ = 1, η = 3e-4 | 266 → 180 | 0.35 |
| λ = 2, η = 3e-4 | 288 → 137 | 0.38 |

- Chance is at most 0.012 everywhere, and SVA-RC is alike (0.59–0.94; 0.33 and 0.40 at η = 3e-4).
- So where the SVA circuit shrinks, it shrinks by dropping neurons from an early circuit, not by building a new one. At η = 3e-4 it hardly shrinks, and there more of it is replaced.
- Greater-than is left out: its stored rankings are 512 long and often shorter than the circuit.

**Prediction.** `dn`, `gender` and `bracket` behave like SVA: they shrink, more at the higher learning rate, and the final circuit is mostly inside the early one. The fact circuits do not shrink.

### Order of the runs

One queue on a laptop (Apple M4), about a day:
1. the 57 finals: the four new tasks on template seed 0, then `checks.py` (about 8 minutes a run);
2. the 72 earlier checkpoints of part C, nine tasks (about 7 minutes each);
3. the 57 finals: template seeds 1–3 of the four new tasks.

```
CHECKS=1 TASKS=language,city,continent,capital4 python experiments/tasks/score_stored.py 4768 0
TASKS=dn,gender,bracket,capital,verb,language,city,continent,capital4 python experiments/tasks/score_stored.py 2000,1000,3000,4000,1500,500 0 '^s[123]_wd(0\.1(_lr4\.8e-3)?|1\.0(_lr1\.2e-3)?)$'
TASKS=language,city,continent,capital4 python experiments/tasks/score_stored.py 4768 1,2,3
```

## Second batch: results

### B. Neuron sizes and the cost of removing a circuit (2026-11-11)

All 57 final checkpoints, template seed 0. Tables: `results/checks.md` (written by `analyze_checks.py`); raw numbers in `results/checks/`.

**1. A higher learning rate concentrates the network.** Yes, and so does more weight decay.

| cell | participation ratio (of 24,576) | share of the largest 1% | loss increase without the 64 largest | without 1,024 random |
|---|---|---|---|---|
| λ = 1, η = 3e-4 | 7,404 | 0.09 | 0.040 | 0.047 |
| λ = 0.1, η = 6e-4 | 4,125 | 0.11 | 0.060 | 0.043 |
| λ = 1, η = 6e-4 | 1,569 | 0.16 | 0.092 | 0.036 |
| λ = 0.1, η = 1.2e-3 | 440 | 0.22 | 0.081 | 0.045 |
| λ = 0.1, η = 4.8e-3 | 410 | 0.25 | 0.095 | 0.047 |
| λ = 1, η = 1.2e-3 | 49 | 0.33 | 0.137 | 0.034 |

- Share of the largest 1% over the 36 grid runs: ln η +0.54 (+0.40 to +0.68), ln λ +0.17 (+0.07 to +0.28), R² 0.66.
- Participation ratio: ln η −1.98 (−2.64 to −1.32), ln λ −0.78 (−1.26 to −0.30), R² 0.53. It is set by a handful of giant neurons in layers 3–5 and 11–12 (within-layer ratios down to 1–4 of 2,048) and varies a lot between runs of a cell, so the share of the largest 1% is the sturdier number.
- The 64 largest neurons matter: removing them costs 0.04–0.16 nats, from about what 1,024 random neurons cost (η = 3e-4) to five times as much.

**2. A small circuit is not just the large neurons.** By the rule, concentration accounts for the learning rate on none of the twelve tasks.

| task | ln η alone | ln η with ln(participation ratio) | ln(participation ratio) | within cells |
|---|---|---|---|---|
| SVA-PP | −1.04 (−1.33 to −0.74) | −0.71 (−1.11 to −0.30) | +0.17 (+0.02 to +0.32) | −0.03 |
| SVA-RC | −1.12 (−1.41 to −0.83) | −0.79 (−1.19 to −0.39) | +0.17 (+0.02 to +0.32) | −0.07 |
| greater-than | −0.90 (−1.10 to −0.70) | −0.96 (−1.25 to −0.67) | −0.03 (−0.14 to +0.08) | −0.01 |
| `dn` | −0.84 (−1.04 to −0.65) | −0.74 (−1.02 to −0.45) | +0.05 (−0.05 to +0.16) | −0.08 |
| `gender` | −1.15 (−1.46 to −0.84) | −1.46 (−1.89 to −1.03) | −0.16 (−0.32 to +0.00) | −0.43 |
| `bracket` | −1.23 (−1.65 to −0.82) | −1.22 (−1.83 to −0.60) | +0.01 (−0.22 to +0.24) | −0.25 |
| `verb` | −0.62 (−1.10 to −0.14) | −0.56 (−1.27 to +0.14) | +0.03 (−0.23 to +0.29) | −0.22 |

- For SVA the participation ratio takes about a third of the slope, and its own interval is just above zero. With the share of the largest 1% instead (not fixed in advance) it takes about half: ln η −0.56 (−1.02 to −0.10) for SVA-PP. The learning rate stays below zero either way.
- Within a cell, where the learning rate is fixed, a more concentrated run does not have a smaller SVA circuit (correlation −0.03 and −0.07 over 56 runs). So the part the concentration takes across cells is likely just the two moving together with η and λ.
- For the other five tasks concentration takes nothing.
- **Where the neurons stand.** The SVA neurons are large for their layer where the circuit is small: median percentile 0.63 at η = 3e-4, 0.76 at λ = 0.1 and η = 6e-4, 0.93–0.99 from η = 1.2e-3; a fifth to a half of them are among the largest 1% of their layer there (0.03–0.09 at the low rates). `dn` goes from 0.59 to 0.83 and `gender` from 0.60 to 0.84. Greater-than (0.44–0.70) and the fact tasks (0.49–0.72) are ordinary neurons everywhere.

**3. A smaller circuit does not cost less to remove where ordinary text uses the task.** Loss increase ×1000 with the circuit removed, and the number of neurons in brackets:

| task | λ = 1, η = 3e-4 | λ = 0.1, η = 6e-4 | λ = 0.1, η = 1.2e-3 | λ = 0.1, η = 4.8e-3 | λ = 1, η = 1.2e-3 |
|---|---|---|---|---|---|
| SVA-PP | 10.7 (180) | 8.0 (66) | 8.3 (33) | 11.2 (17) | 7.7 (13) |
| SVA-RC | 12.6 (218) | 11.3 (100) | 9.4 (48) | 12.8 (21) | 9.5 (16) |
| `dn` | 19.7 (344) | 11.6 (215) | 8.0 (127) | 5.1 (46) | 10.7 (72) |
| greater-than | 10.5 (198) | 9.9 (194) | 5.3 (96) | 1.8 (27) | 3.9 (67) |
| `gender` | 12.0 (189) | 7.0 (146) | 2.8 (50) | 0.8 (9) | 2.8 (41) |
| `capital` | 79.4 (669) | 62.7 (576) | 50.1 (740) | 61.7 (1,024, cut) | 55.3 (464) |

Slopes on ln η over the grid runs, with ln λ:

| task | total cost | cost per neuron | cost over that of same-size neurons |
|---|---|---|---|
| SVA-PP | +0.01 (−0.13 to +0.15) | +1.04 (+0.81 to +1.27) | +0.91 (+0.61 to +1.21) |
| SVA-RC | −0.01 (−0.14 to +0.12) | +1.10 (+0.88 to +1.32) | +0.90 (+0.62 to +1.18) |
| `dn` | −0.34 (−0.49 to −0.19) | +0.50 (+0.36 to +0.64) | +0.42 (+0.27 to +0.58) |
| `bracket` | −0.44 (−0.73 to −0.15) | +0.77 (+0.32 to +1.22) | +0.48 (+0.08 to +0.88) |
| `verb` | −0.35 (−0.60 to −0.10) | +0.26 (+0.08 to +0.45) | +0.26 (+0.17 to +0.36) |
| greater-than | −0.70 (−0.90 to −0.51) | +0.19 (−0.03 to +0.41) | −0.11 (−0.30 to +0.09) |
| `gender` | −1.07 (−1.33 to −0.80) | +0.07 (−0.11 to +0.25) | −0.14 (−0.34 to +0.07) |
| `capital` | −0.16 (−0.28 to −0.05) | −0.28 (−0.42 to −0.14) | +0.02 (−0.08 to +0.12) |
| `language` | −0.15 (−0.27 to −0.04) | −0.23 (−0.37 to −0.10) | +0.06 (−0.02 to +0.14) |
| `city` | −0.23 (−0.35 to −0.11) | −0.30 (−0.44 to −0.17) | −0.02 (−0.10 to +0.06) |

- **SVA: the same cost in fewer neurons.** Removing the SVA-PP circuit costs 7–11 thousandths of a nat in every cell while the circuit goes from 180 neurons to 13. The cost per neuron rises one for one with the learning rate. Against neurons of the same size it is 1.0–1.5× in the five cells with the largest circuits and 4–9× in the five with the smallest; against random neurons 1.3–10× and 11–26×. So at a high learning rate the SVA neurons are few, large, and each one matters for ordinary text well beyond its size. This is the first reading of the design.
- **`dn`, `bracket`, `verb`: the same direction, weaker.** The cost per neuron rises, and the total falls less than the circuit shrinks.
- **Greater-than and `gender`: the second reading.** The cost per neuron is flat and near that of same-size neurons, so the total falls with the circuit. Their neurons are specific to the task, and ordinary text has little of it.
- **Facts: ordinary neurons.** A fact circuit costs what the same number of same-size neurons cost (0.6–1.2× in every cell), and that does not move with the learning rate.

**Limits.** One template seed. Removal at every position, on 16,384 tokens. Fact circuits above 1,024 neurons are cut to the stored ranking (`capital` and `language` at η of 2.4e-3 and above, all four at λ = 1, η = 2.4e-3), so their total cost there is understated. `verb` has 35 of 36 grid runs. The loss on these 256-token windows is 0.15 above the runs' validation loss.

### A. More fact tasks (2026-11-12)

`results/facts.md` and `figures/facts.png`, written by `TASKS=language,city,continent,capital,capital4 NAME=facts python experiments/tasks/analyze.py`. All 57 final checkpoints on four template seeds, with no failure. `results/facts_t0.md` is the earlier look at template seed 0 alone; it reads the same.

| task | runs passing | counts | slope on ln η (36 grid runs) | same loss, 4× the learning rate |
|---|---|---|---|---|
| `language` | 57 | yes | +0.30 (+0.05 to +0.55) | 0.39× (0.29–0.53) |
| `city` | 57 | yes | +0.24 (−0.01 to +0.48) | 0.59× (0.40–0.86) |
| `continent` | 45 | no | +0.16 (−0.07 to +0.39; 28 runs) | 0.64× (0.49–0.83) |
| `capital4` (diagnostic) | 57 | | +0.20 (+0.02 to +0.38) | 0.59× (0.50–0.69) |
| `capital` (first batch) | 57 | | +0.33 (+0.08 to +0.58) | 0.37× (0.31–0.45) |
| for comparison: `dn`, `gender`, `bracket`, SVA, greater-than | | | −0.83 to −1.23 | |

The last column is λ = 1 at η = 1.2e-3 over λ = 0.1 at η = 4.8e-3: below 1, the cell with the higher learning rate has the larger circuit.

**By the rule: pattern.** Two new fact tasks count, `language` and `city`, and neither follows the learning rate. `continent` does not count (45 of 57 runs pass the gate) and does not follow it either. The prediction held: pattern, and `language` goes the other way (its interval is above zero).

**`capital4` behaves like `capital`.** With four countries the circuit is 2–3× smaller (221–581 neurons against 444–1,635, leaving out the one run at λ = 1, η = 2.4e-3), and it still does not follow the learning rate. So the exception is not about the number of items, and the guess that k50 only counts a union of per-country neurons does not explain it.
- The neurons are tied to the items all the same. Two sets of four countries share 0.33 of their circuits (0.29–0.39 by cell; chance is 0.01–0.02). Two sets of prompts over the same 30 countries share 0.90 (`results/subset.md`, last table).

**What the slope hides (`results/facts.md`, section 9; not fixed in advance).** The fact circuits do not grow with the learning rate everywhere.

| cell | final loss | `language` | `city` | `capital` | `capital4` |
|---|---|---|---|---|---|
| λ = 0.1, η = 6e-4 | 3.265 | 544 | 577 | 583 | 262 |
| λ = 0.1, η = 1.2e-3 | 3.194 | 646 | 806 | 749 | 338 |
| λ = 0.1, η = 2.4e-3 | 3.160 | 1,367 | 1,373 | 1,635 | 581 |
| λ = 0.1, η = 4.8e-3 | 3.158 | 1,089 | 905 | 1,249 | 404 |
| λ = 0.5, η = 1.2e-3 | 3.165 | 376 | 495 | 444 | 221 |
| λ = 1, η = 3e-4 | 3.375 | 656 | 833 | 681 | 294 |
| λ = 1, η = 6e-4 | 3.212 | 543 | 571 | 591 | 307 |
| λ = 1, η = 1.2e-3 | 3.160 | 425 | 532 | 465 | 239 |
| λ = 1, η = 2.4e-3 (one run) | 3.182 | 6,824 | 7,149 | 7,309 | 1,574 |
| λ = 2, η = 3e-4 | 3.342 | 750 | 754 | 823 | 370 |

- **At λ = 0.1 they grow with the learning rate**: slope +0.24 to +0.41 on the four tasks with 57 runs, every interval above zero. The step is between η = 1.2e-3 and 2.4e-3 (about 2×); from 2.4e-3 to 4.8e-3 they come down again (1.3–1.5×).
- **At λ = 1 they shrink a little up to η = 1.2e-3**: slope −0.17 to −0.32 on the four tasks with 57 runs (`language` −0.32 (−0.49 to −0.14), `capital` −0.28 (−0.47 to −0.09); `city` and `capital4` touch zero). That is 1.1–1.25× smaller for a 2× higher learning rate, where the other tasks get 1.8–3.6× smaller.
- **The one run at λ = 1, η = 2.4e-3 is 7–16× larger than the cell below it (λ = 1, η = 1.2e-3)** on every fact task. It carries much of the positive slope over the grid: without it the slopes are +0.02 to +0.16 and every interval includes zero. The verdict is the same either way, since no fact task follows the learning rate with or without that run.
- So the fair statement is not "fact circuits grow with the learning rate". It is: **the size of a fact circuit depends on the learning rate weakly and with no single sign**, and something makes it much larger in the cells with the highest learning rate for their λ.
- An order that fits nine of the ten cells, seen after the fact and not tested: by η/λ the sizes fall from λ = 2, η = 3e-4 to λ = 0.5, η = 1.2e-3 and rise again through the λ = 0.1 cells. The run at λ = 1, η = 2.4e-3 does not fit it.

**Reported without a rule.**
- At a fixed learning rate weight decay does nothing to the fact circuits at η = 6e-4 (λ = 0.1 over λ = 1: 0.84–1.01×) and λ = 0.1 is 1.4–1.7× larger at η = 1.2e-3. Tuned against tuned, λ = 0.1 has the larger fact circuit by 1.6–2.7×, the reverse of greater-than (0.39×).
- The schedule (cosine against held) and the switches of λ leave them where they were (0.9–1.2×, every interval includes 1 but `continent` in one cell).
- The final loss explains nothing of their size across the 57 runs (R² 0.00–0.01, against 0.76 for SVA-PP), and they do not correlate with SVA-PP (−0.11 to +0.06).
- Spread of ln k: 0.03–0.06 across template seeds (`capital4` 0.12), 0.15–0.24 across training seeds.

### C. Circuits through training (2026-11-11)

`results/subset.md`, written by `TASKS=dn,gender,bracket,verb,capital,language,city,continent,capital4 python experiments/tasks/subset.py`. 72 earlier checkpoints of 12 runs were scored, with no failure. Template seed 0, three runs a cell (SVA: five; `verb` at λ = 0.1, η = 4.8e-3 and `continent`: two or three).

**How much the measure moves by itself.** On the same final checkpoint, the circuit from other prompts (template seeds 1–3) holds 0.90–0.97 of the circuit from template seed 0 for the tasks of the first batch (`capital` 0.90, `verb` 0.94, the others 0.94–0.97; no cell below 0.86). `language` and `city` hold 0.85 (no cell below 0.79). `capital4` is left out of this check, because its template seeds draw different countries. Chance is 0.03 at most. So an overlap of 0.3 between two checkpoints is a real change of neurons, not noise of the ranking.

**1. Does the circuit shrink through training?** k50 at step 1000 → at the end (in brackets: at step 500, where the task passes the gate there).

| task | λ = 0.1, η = 6e-4 | λ = 0.1, η = 4.8e-3 | λ = 1, η = 6e-4 | λ = 1, η = 1.2e-3 |
|---|---|---|---|---|
| SVA-PP | 199 → 66 (299) | 27 → 16 (73) | 211 → 23 (250) | 104 → 12 (241) |
| `dn` | 194 → 201 | 64 → 52 (86) | 234 → 188 | 177 → 75 (156) |
| `gender` | 106 → 138 | 48 → 9 | 156 → 118 | 81 → 43 (99) |
| `bracket` | 93 → 102 (115) | 21 → 17 (39) | 99 → 104 (128) | 27 → 15 (90) |
| `verb` | 686 → 628 (424) | 176 → 305 (146) | 649 → 953 (454) | 353 → 145 (744) |
| `capital` | 621 → 497 | 384 → 1,233 | 600 → 532 | 247 → 462 |
| `language` | 678 → 528 | 386 → 1,228 | 663 → 532 | 275 → 479 |
| `city` | 761 → 541 | 384 → 876 | 643 → 558 | 312 → 580 |
| `capital4` | 210 → 209 | 175 → 344 | 195 → 268 | 168 → 255 |
| `continent` (does not count) | 242 → 200 | 214 → 288 | 340 → 309 | 153 → 220 |

- **SVA is the only task whose circuit shrinks in every cell** (1.7–9× from step 1000).
- **`dn`, `gender` and `bracket` shrink only at the higher learning rates**: 1.2–5× from step 1000, 1.7–6× from step 500. At η = 6e-4 they end at the size they had at step 1000 (0.8–1.3×).
- **The fact circuits grow at the higher learning rates**: 2.3–3.2× at λ = 0.1, η = 4.8e-3 (`capital4` 2.0×) and 1.5–1.9× at λ = 1, η = 1.2e-3. At η = 6e-4 they end 0.7–0.9× the size at step 1000 (`capital4` 1.0–1.4×), after a dip somewhere between step 1500 and 3000.
- `verb` has no single direction: it grows in two cells, shrinks 2.4× in one and stays in one.

**2. When does the learning rate show?** k50 at the lower learning rate over k50 at the higher one (above 1: the higher learning rate has the smaller circuit). The full table is in `results/subset.md`.

| task | cells | step 1000 | 2000 | 3000 | end |
|---|---|---|---|---|---|
| SVA-PP | λ = 0.1: η = 6e-4 over 4.8e-3 | 7.4 | 7.0 | 5.0 | 4.1 |
| | λ = 1: η = 6e-4 over 1.2e-3 | 2.0 | 3.4 | 3.0 | 1.9 |
| `dn` | λ = 0.1 | 3.0 | 3.6 | 3.5 | 3.9 |
| | λ = 1 | 1.3 | 2.1 | 2.1 | 2.5 |
| `gender` | λ = 0.1 | 2.2 | 5.9 | 8.5 | 16 |
| | λ = 1 | 1.9 | 1.8 | 2.0 | 2.8 |
| `bracket` | λ = 0.1 | 4.5 | 5.6 | 5.8 | 6.1 |
| | λ = 1 | 3.6 | 7.6 | 8.8 | 7.0 |
| `capital` | λ = 0.1 | 1.6 | 0.53 | 0.38 | 0.40 |
| | λ = 1 | 2.4 | 1.2 | 1.1 | 1.15 |
| `language` | λ = 0.1 | 1.8 | 0.63 | 0.42 | 0.43 |
| | λ = 1 | 2.4 | 1.35 | 1.15 | 1.1 |
| `city` | λ = 0.1 | 2.0 | 0.72 | 0.53 | 0.62 |
| | λ = 1 | 2.1 | 1.2 | 1.0 | 0.96 |
| `capital4` | λ = 0.1 | 1.2 | 0.61 | 0.55 | 0.61 |
| | λ = 1 | 1.2 | 1.2 | 1.1 | 1.05 |

- **From the first checkpoint where a task is learned, the higher learning rate has the smaller circuit, on every task**, the facts included (1.2–2.4× at step 1000 for the fact tasks that count).
- For `dn`, `gender` and `bracket` the gap is there by step 500–1000 and stays or widens. For SVA it is widest around step 1000–2000 and narrows as the low-learning-rate circuits shrink too.
- **The fact tasks start the same way and then turn around.** At λ = 0.1 the order is reversed by step 1500 and the 8× higher learning rate ends with a circuit 1.6–2.5× larger. At λ = 1 the 2× higher learning rate loses its lead and ends about level (0.96–1.15×).
- So the exception of the fact tasks at the end of training is not a learning rate that never mattered. It is something that happens to fact circuits later in training, and more at the higher learning rate.

**3. Is the final circuit inside the early one?** Two shares, at step 1000: "inside" is the share of the final circuit that is in the circuit of step 1000, as fixed in advance. "kept" is the share of the circuit of step 1000 that is in the final one. It was added after seeing the fact circuits grow: where the final circuit is the larger one, "inside" cannot exceed the early size over the final size.

| task | | λ = 0.1, η = 6e-4 | λ = 0.1, η = 4.8e-3 | λ = 1, η = 6e-4 | λ = 1, η = 1.2e-3 |
|---|---|---|---|---|---|
| SVA-PP | inside | 0.65 | 0.79 | 0.70 | 0.95 |
| `dn` | inside | 0.31 | 0.59 | 0.32 | 0.51 |
| `gender` | inside | 0.23 | 0.68 | 0.34 | 0.51 |
| `bracket` | inside | 0.28 | 0.53 | 0.27 | 0.63 |
| `capital` | inside | 0.32 | 0.26 | 0.29 | 0.31 |
| | kept | 0.26 | 0.68 | 0.29 | 0.58 |
| `language` | kept | 0.25 | 0.68 | 0.27 | 0.55 |
| `city` | kept | 0.24 | 0.64 | 0.27 | 0.54 |
| `capital4` | kept | 0.19 | 0.50 | 0.22 | 0.35 |

- **At the higher learning rates, half to two thirds of the smaller circuit is in the larger one**, whichever way the size goes. `dn`, `gender` and `bracket` shrink into the circuit of step 1000 (0.51–0.68 inside). The fact circuits grow around it (0.54–0.68 of it kept; `capital4` 0.35–0.50). `capital` and `language` at λ = 0.1, η = 4.8e-3 end above the 1,024 stored neurons, so their "kept" is a lower bound.
- **At η = 6e-4 the circuit keeps its size and changes its neurons**: about 0.3 either way, for every task but SVA (0.16–0.34).
- The change is gradual in every cell. "Inside" rises step by step: 0.2–0.7 at step 1000, 0.3–0.9 at step 2000, 0.5–0.9 at step 3000 and 0.75–0.92 at step 4000.
- SVA is more nested than any of them where it shrinks (0.65–0.95), and it is the only task that is nested at η = 6e-4.

**How the prediction fared.** Half right.
- `dn`, `gender` and `bracket` shrink more at the higher learning rate: right. That they shrink like SVA: wrong at η = 6e-4, where they do not shrink at all, and weaker elsewhere.
- That the final circuit is mostly inside the early one: 0.51–0.68 at the higher learning rates, about 0.3 at η = 6e-4. Wrong for the lower learning rate.
- That the fact circuits do not shrink: right, and short of what happens. They grow at the higher learning rates.

**What this changes.**
- SVA's "shrinks toward a floor" is SVA's. On `dn`, `gender` and `bracket` the learning rate sets most of the size by step 1000, as on greater-than, and at η = 6e-4 the size then stays.
- The fact tasks follow the learning rate early and stop following it later. Why the fact circuits grow is not tested here. Two things to check before saying more: whether the accuracy and the logit gap on the fact tasks keep rising over the same steps, and whether the neurons added are the large ones of part B (the first is answered in D, below).
- Limits: one template seed, three runs a cell, four cells, and no checkpoint between the ones stored. The two learning rates of a pair are compared at the same step, not at the same loss.

### D. The 0.5 threshold and the ceiling of the fact curves (2026-11-12, not fixed in advance)

`results/robust.md`, written by `robust.py` from the stored curves; no new scoring. Found while checking why the fact circuits grow. It does not change any verdict reached by a rule fixed in advance, but it changes how the fact tasks should be read.

**What was found.** k50 asks for half of the answer. For the fact tasks at the higher learning rates, the neurons at the source position cannot give much more than half, however many are taken. The "ceiling" is the largest min(necessity, sufficiency) on a run's curve, with up to 16,384 of the 24,576 neurons.

| cell | final loss | `capital` ceiling | k50 | k_cap | share of the answer in the first 256 neurons |
|---|---|---|---|---|---|
| λ = 0.1, η = 6e-4 | 3.265 | 1.00 | 583 | 580 | 0.32 |
| λ = 0.1, η = 1.2e-3 | 3.194 | 0.90 | 749 | 582 | 0.29 |
| λ = 0.1, η = 2.4e-3 | 3.160 | 0.72 | 1,635 | 560 | 0.26 |
| λ = 0.1, η = 4.8e-3 | 3.158 | 0.72 | 1,249 | 359 | 0.32 |
| λ = 0.5, η = 1.2e-3 | 3.165 | 0.99 | 444 | 438 | 0.37 |
| λ = 1, η = 3e-4 | 3.375 | 1.00 | 681 | 679 | 0.29 |
| λ = 1, η = 6e-4 | 3.212 | 0.98 | 591 | 574 | 0.30 |
| λ = 1, η = 1.2e-3 | 3.160 | 0.98 | 465 | 451 | 0.34 |
| λ = 1, η = 2.4e-3 (one run) | 3.182 | 0.53 | 7,309 | 1,062 | 0.16 |
| λ = 2, η = 3e-4 | 3.342 | 0.95 | 823 | 741 | 0.26 |

- **k_cap** is the smallest k where the curve reaches half of its ceiling, with the ceiling counted as at most 1. It is k50 wherever the ceiling is 1 or more, and it is the measure greater-than has had since experiment 3 for the same reason (its curve tops out near 0.6 at λ = 1).
- `language` and `city` have the same ceilings as `capital` to within 0.03 in every cell. `capital4` and `continent` fall less (0.93–0.97 at λ = 0.1, η ≥ 2.4e-3; 0.79 and 0.76 in the single run).
- The ceiling falls with the learning rate on the fact tasks: −0.12 per e-fold of η (−0.16 to −0.08) for `capital`, nine runs below 0.8, all at η ≥ 2.4e-3.
- The rule tasks have no such ceiling: `dn`, `gender` and `bracket` are at 0.98–1.16 in all 57 runs. `verb` has one (0.45–1.02, four runs below 0.8).

**Slope of ln k on ln η over the grid, by measure** (95% interval):

| task | threshold 0.3 | k50 | k_cap | share in the first 256 neurons (slope of the value) |
|---|---|---|---|---|
| `dn` | −0.95 (−1.18 to −0.72) | −0.83 (−1.03 to −0.63) | −0.83 (−1.03 to −0.63) | +0.145 (+0.110 to +0.179) |
| `gender` | −1.57 (−1.93 to −1.21) | −1.14 (−1.43 to −0.84) | −1.15 (−1.44 to −0.86) | +0.075 (+0.050 to +0.100) |
| `bracket` | −1.41 (−1.79 to −1.03) | −1.23 (−1.64 to −0.83) | −1.24 (−1.64 to −0.83) | +0.093 (+0.056 to +0.129) |
| `verb` | −1.17 (−1.76 to −0.59) | −0.62 (−1.09 to −0.15) | −1.06 (−1.43 to −0.69) | +0.110 (+0.055 to +0.165) |
| `capital` | +0.06 (−0.13 to +0.25) | +0.33 (+0.08 to +0.58) | −0.19 (−0.30 to −0.08) | +0.002 (−0.023 to +0.026) |
| `language` | +0.04 (−0.15 to +0.23) | +0.30 (+0.05 to +0.55) | −0.19 (−0.30 to −0.08) | +0.004 (−0.022 to +0.030) |
| `city` | +0.01 (−0.18 to +0.21) | +0.24 (−0.01 to +0.48) | −0.24 (−0.35 to −0.12) | +0.007 (−0.018 to +0.032) |
| `capital4` | +0.03 (−0.13 to +0.19) | +0.20 (+0.02 to +0.38) | +0.07 (−0.07 to +0.21) | −0.018 (−0.049 to +0.012) |
| `continent` (does not count) | −0.09 (−0.31 to +0.14) | +0.16 (−0.07 to +0.39) | +0.04 (−0.13 to +0.21) | −0.014 (−0.052 to +0.023) |

**What it changes.**
- **The rule tasks are the same under every measure.** The slopes of `dn`, `gender` and `bracket` are −0.7 to −1.6 at every threshold from 0.3 to 0.6, and k_cap is k50 for them.
- **`verb` follows the learning rate as strongly as the others.** With k_cap its slope is −1.06 (−1.43 to −0.69), and from η = 6e-4 to 4.8e-3 at λ = 0.1 its circuit is 4.8× smaller (2.4–9.4), not 3.1×. Its weak k50 slope was its ceiling.
- **"Fact circuits grow with the learning rate" was the threshold meeting a falling ceiling.** At a threshold of 0.3, and by the share of the answer in the first 256 neurons, the fact circuits do not depend on the learning rate at all. With k_cap they get slightly smaller with it on `capital`, `language` and `city` (−0.19 to −0.24, intervals below zero: 1.14–1.18× per doubling, against 1.8–2.4× for the rule tasks), and not on `capital4` or `continent`.
- **The same loss at different learning rates** (λ = 1, η = 1.2e-3 over λ = 0.1, η = 4.8e-3): 0.37–0.59× with k50 becomes 1.20–1.57× with k_cap on `capital`, `language` and `city`, the direction of the rule tasks; `capital4` stays below 1 (0.77×).
- **By the rule fixed in advance the verdict of part A stays "pattern"**: no fact task follows the learning rate on k50. What the facts show is better said as: **the learning rate does little to the size of a fact circuit, between nothing and a fifth of what it does to a rule circuit depending on the measure; what it changes is how much of the fact the neurons at the source position hold.**
- **The single run at λ = 1, η = 2.4e-3 is different on every measure**, not only by its ceiling of 0.53: its first 256 neurons hold 0.16 of the answer against 0.34 in the cell below, and its k_cap is 1,062 against 451.
- **Through training** (section 5 of `results/robust.md`, on the 12 runs of part C and seed 1 of λ = 1, η = 2.4e-3): the ceiling at λ = 0.1, η = 4.8e-3 is 0.74 at step 1000 already and stays. The fact circuits still grow there with k_cap (`capital` 151 → 361; at λ = 1, η = 1.2e-3, where the ceiling is 1, 244 → 448). But the order of the learning rates does not turn around as it does with k50: at λ = 0.1 the higher learning rate has the smaller fact circuit from step 1000 (151 against 621) to the end (361 against 496). So of part C, "the fact circuits grow at the higher learning rates" stands, and "the order is reversed by step 1500" belongs to k50.
- The logit gap of the fact tasks rises through training in every cell (`capital` 2.6–4.7 at step 1000, 6.9–8.5 at the end), so the growth comes while the model gets more sure of the answer.

The paper uses k_cap (its half-height count) for `verb`, `capital`, and greater-than, and k50 for the three rule tasks. Its slopes for the verb form and the fact (Table 8) are over the 21 runs at λ = 0.1 of its main comparison, which include two later runs at η = 2.4e-3 and three at 9.6e-3 (`experiments/edge/`). The slopes here are over the 36 grid runs, with ln λ in the fit.

**Corrected the same day.** One run at λ = 0.1, η = 4.8e-3 has no k50 on `verb`: its curve tops out at 0.45. It was left out of every `verb` column at first, as `analyze.py` leaves it out. `robust.py` now keeps such a run for the ceiling, k_cap and the other thresholds it reaches, so the `verb` numbers above are over 36 grid runs, not 35 (k_cap slope −1.06, was −1.13; the factor at λ = 0.1 4.8×, was 5.8×).

**With the five later runs** (`experiments/edge/README.md`; `results/robust_edge.md`).
- The cell λ = 1, η = 2.4e-3 now has three seeds, and all three are as the single run was: ceiling 0.53–0.59, k_cap of the three fact tasks 1,026–1,156 against 444 in the cell below. One of them has no k50 on `capital`.
- λ = 0.1, η = 9.6e-3 (its first seed) has a ceiling of 0.64 and the smallest fact circuits of the column by k_cap (252).
- The last position, with the new runs: at λ = 0.1 the ceiling of `capital` there keeps falling (0.20 at η = 9.6e-3; 0.32 at η = 2.4e-3 over five runs). At λ = 1, η = 2.4e-3 it is 0.42 over three seeds against 0.32 in the cell below, higher in each seed.
- With the two further seeds at λ = 0.1, η = 9.6e-3 (43 grid runs) the slopes are −0.16 (`capital`, −0.29 to −0.03), −0.19 (`language`, −0.31 to −0.06) and −0.24 (`city`, −0.35 to −0.12), all below zero: "slightly smaller with the learning rate" stands, at about a sixth of the slope of the rule tasks. At λ = 0.1 the fact circuits are flat up to η = 2.4e-3 and smaller at 4.8e-3 and 9.6e-3 (k_cap 334 and 208 against 524–561). The ceiling in the three runs at η = 9.6e-3 is 0.63–0.65.

**Where the rest of a fact sits: not in the neurons at the last position** (`results/robust.md`, section 6; 16 final checkpoints, template seed 0, `POSNS=last`).
- The neurons at the last token hold less of a fact at the higher learning rates, not more: their ceiling for `capital` is 0.45 at λ = 0.1, η = 6e-4, 0.36 at η = 2.4e-3 and 0.28 at η = 4.8e-3 (`language` 0.40, 0.29, 0.22; `city` 0.36, 0.25, 0.21). At λ = 1 it is 0.44 at η = 6e-4 and 0.32 at η = 1.2e-3.
- The single run at λ = 1, η = 2.4e-3 has 0.43 there, against 0.32 in the cell below. With the two later seeds (`results/robust_edge.md`) it is 0.42 over three seeds, against 0.32.
- So at the higher learning rates the MLP neurons hold less of a fact at both positions that can be measured. What holds the rest is not known. The attention path from the source token is the candidate, and this scorer cannot measure it.
- For comparison, `dn` has 0.79–0.96 at the last position in every cell and `gender` 0.28–0.40.
