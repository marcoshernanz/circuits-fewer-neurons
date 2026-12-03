# Public models: the learning rate, weight decay and training length in other people's runs

Task names and measures are defined in `experiments/tasks/README.md`. `dn` is the determiner task of the paper, a template seed is the paper's prompt set, λ is the weight decay, and η is the peak learning rate.

All 40 models are scored. **Rule 1 is unresolved** (b = −0.42, −0.90 to +0.05): at weight decay 0 and 0.1 the circuits of the three rules shrink with the learning rate as in our runs, at 0.6 and 1 they shrink and then grow again. Rule 2 is not judged. **Rule 3 is unresolved** (c = −0.53, −0.77 to −0.30; nearly all of it one task). The results are in the last two sections. Below this paragraph, everything down to "Checked before scoring" was written before any of these models was scored on any task of `task_k50.py`. (Two of them, the `th135` models, were scored on SVA with the old scorer on 2026-11-05; those numbers are in `pilots/public-sweeps/`.)

## Why

Every run behind the claim is ours: one recipe, one dataset, at most 371M parameters and 2.5B tokens. Two sets of public models let the claim be tested without training.

- **A grid of learning rate by weight decay at 1.48B parameters.** `sbordt/OLMo-2-1B-1x-WD{0,01,06,1}-LR{02,08,16,32}` and the same four weight decays at the default learning rate: OLMo-2 (16 layers, 2,048 wide, 8,192 MLP neurons a layer, QK-norm), 30B tokens of the OLMo mix, AdamW, warmup and cosine. Peak learning rates 2e-4, 4e-4 (default), 8e-4, 1.6e-3, 3.2e-3; weight decay 0, 0.1, 0.6, 1. Twenty models, one seed each. Ten of the twenty match recipes in Han et al. (2602.11137): the nine with λ ≥ 0.1 and η ≤ 8e-4 (App. E) and λ = 0 at the default learning rate (Table 3, which also lists the seven further weight decays below, so seventeen of the 27 models in all). The other ten are on the Hub without a description, and 1.6e-3 and 3.2e-3 are read off the names (`LR16`, `LR32`). (Corrected after the scoring: an earlier version said that only the nine were in Han et al.) Seven more weight decays at the default learning rate (0.2 to 0.9) are scored too.
- **A series in training length at one learning rate.** `zhenting/evolm-0.5B-{10,20,40,80,160,320}BT` and `evolm-1B-{20,40,80,160,320}BT` (EvoLM, 2506.16029): Llama-2 architecture, FineWeb-Edu, λ = 0.1, peak learning rate 2.5e-4 (0.5B) and 2e-4 (1B), batch of 512 sequences of 2,048 tokens, 10% warmup, cosine to a tenth. Each length is its own run with its own full schedule. Eleven models, one seed each. `th135/llama-0.5B-10BT-weightdecay0.1-seed42` and `th135/llama-1B-20BT-weightdecay0.1-seed42` are the same recipe at the shortest length from another group, and count as second runs there.

`models.txt` lists the 40 models.

## What is measured

`score_public.py` downloads a model, runs `experiments/tasks/task_k50.py` on it and deletes it. The scorer is the one used for our runs, with two changes that leave our scores as they were (checked to every digit on `d576_s1_wd0.1_lr2.4e-3`): a word counts as one token if it adds one token after "The", which is the old test for the GPT-2 tokenizer and works for the others; and where prompts of a task come out at more than one length, the most common length is kept.

- **Tasks:** `dn`, `gender`, `bracket`, `verb`, `capital`, `language`, `city`, and `pp` (SVA with a prepositional phrase, the template of the old scorer). Template seeds 0–3, 1,024 pairs to rank and 512 to measure. All eight give valid pairs in both tokenizers.
- **Not measured:** greater-than (its two-digit year tokens do not exist in these tokenizers) and SVA with a relative clause.
- **Units:** MLP neurons at the source token, 131,072 in the OLMo-2 models, 64,320 in EvoLM 0.5B and 107,712 in EvoLM 1B.
- **Size of a circuit:** k_cap, the smallest k where min(necessity, sufficiency) reaches half of its ceiling, the ceiling counted as at most 1; geometric mean over the four template seeds. It is k50 where the ceiling is 1 or more.
- **Gate:** accuracy at least 0.85 on the clean and on the corrupted prompts, on every template seed.
- **Rule index of a model:** the geometric mean of `dn`, `gender` and `bracket`. It is the rule index of our runs without greater-than; in our runs the two behave alike (slopes −0.76, −0.89, −1.14 without `gender`, −0.67, −0.98, −1.38 with all four). (Added after the scoring: the first three slopes leave out `gender`, not greater-than. On `dn`, `gender`, and `bracket` alone, the slopes are −0.66, −0.99, and −1.47; see `paper/numbers.txt`.)
- **Fact index:** the geometric mean of `capital`, `language` and `city`, given with the mean ceiling of their curves.
- **Loss:** the mean next-token loss on 32,768 tokens of wikitext-103 validation text. Comparable between models with one tokenizer.

## Rules

Fixed before scoring. Intervals are 95%, from the residuals of the fit; there are no seeds.

**Rule 1: the learning rate (the grid).** Fit ln(rule index) = a_λ + b ln η over the grid models that pass the gate on the three tasks, with one intercept for each weight decay. It needs at least 12 models, with at least three learning rates at each of at least three weight decays; otherwise it cannot be judged.
- **Holds** if the interval of b is below zero.
- **Not there** if the interval includes zero and excludes −0.67, the flattest slope of our three sizes.
- **Unresolved** otherwise.

**Rule 2: weight decay next to it (the grid).** Judged only if rule 1 holds. D = a_1 − a_0.1 is the change in ln(rule index) over a factor of ten in weight decay at a fixed learning rate; b ln 10 is the change over a factor of ten in learning rate.
- **Weight decay matters little next to the learning rate** if |D| is less than half of |b| ln 10.
- **As much** if |D| is at least |b| ln 10.
- **Less, not little** in between.

**Rule 3: training length (EvoLM).** Fit ln(rule index) = a_size + c ln(tokens) over the thirteen models, with one intercept for each model size. Our slopes on ln η are −0.67 to −1.38, and in our runs time at a fixed peak has −0.41 ± 0.12 (`experiments/mechanism/results/peak_or_sum.md`).
- **Length counts at least half as much as the learning rate** if the interval of c is below −0.4.
- **Length counts less than half as much** if the interval of c is above −0.4; with zero inside the interval, add "no shrinking detected".
- **Unresolved** otherwise.

**What is reported whatever comes out:** every model's sizes, accuracies, ceilings and loss; b for each weight decay by itself and for each task; the same fits for `pp`, `verb` and the fact index; the rule index at thresholds 0.3 to 0.6; the weight-decay row at the default learning rate; the loss by cell, and which learning rate is best at each weight decay.

**What this cannot show.** One seed a cell. No checkpoints through training. The grid has 12 times our tokens and another architecture, so a difference from our runs has several possible causes. In EvoLM the warmup and the whole schedule stretch with the length, as they would in a longer run of ours; the summed learning rate is proportional to the tokens.

## Predictions

Written before scoring, with a probability where the outcome is uncertain.

**The grid.**
1. At least 16 of the 20 models pass the gate on `dn`, `gender` and `bracket`. The models at η = 3.2e-3 are the doubtful ones; one or more of them fails or is plainly degraded: 35%.
2. Rule 1 holds: 70%. b between −0.3 and −0.9, best guess −0.55: flatter than in our runs. The reason is the training length. These models have had 12 times our tokens, and in our runs more time at a fixed peak shrinks circuits too, about half as fast.
3. Given rule 1, rule 2 gives "matters little": 60%. D between −0.6 and +0.2 (λ = 1 between 1.8× smaller and 1.2× larger than λ = 0.1).
4. `pp` has a flatter slope than the rule index (−0.1 to −0.5), and a larger effect of weight decay: at the two lowest learning rates λ = 1 has the smaller `pp` circuit by 1.3–3×: 60%. This is what the fixed-learning-rate sweeps showed for SVA.
5. The fact curves have a ceiling of 0.8 or more at η ≤ 8e-4, and the fact index falls with the learning rate (slope −0.2 to −0.8), as in our largest model: 55%.
6. The best loss at λ = 0.1 is at 8e-4 or 1.6e-3, above the default: 65%.

**EvoLM.**
7. c between −0.35 and +0.05, best guess −0.15. Rule 3 gives "less than half as much": 55%; "at least half as much": 15%; unresolved: 30%. That circuits grow with length (interval above zero), as Gao et al. (2511.13653) report for pruned circuits in weight-sparse models: 5%.
8. `pp` shrinks with length, c between −0.2 and −0.6: 65%. SVA is the task that shrinks through training in our runs and in Pythia.
9. No prediction for the fact circuits.

**If the predictions fail.** If rule 1 gives "not there", the claim is limited to our recipe and training length until the reason is found; the first candidate is the training length (circuits already small at every learning rate), which the sizes themselves would show. If rule 3 gives "at least half as much", the main sentence of the paper becomes one about the learning rate a run has had, not its peak, and runs of our own at other token counts would test it under control.

## Running it

- **On a GPU:** `run.sh` scores the 27 OLMo-2 models, three at a time, with the scores copied every five minutes to the public bucket `hf://buckets/marcoshernanz/wd-circuit-sparsity`, under `scores/public`. `bash experiments/public/launch.sh ZONE` starts it on one `g7e.4xlarge` cloud instance, which terminates itself at the end, or after 8 hours; `launch.sh` needs your own account settings (it reads them from environment variables). The estimate was 5–8 minutes a model.
- **Two precisions.** A laptop (Apple M4) scores in float32, the GPU in bf16. Fixed before the launch: the grid is analyzed from GPU scores only, so the 22 units of `OLMo-2-1B-1x-WD01-LR32` scored on the laptop are kept apart in `results_mac/` and that model is scored again whole; `evolm-0.5B-10BT` is scored again on the GPU into `results_bf16/`. The two pairs are the comparison of the precisions.
- **On the laptop:** every model fits in the low-memory mode of the scorer (`CHUNK`, set by `score_public.py`), but slowly: 75 minutes a 0.5B model, 2.8 hours a 1B model, about 3 hours a 1.48B model (5.5 minutes a unit). The grid is for a GPU.

## Checked before scoring

- The edited scorer reproduces the stored scores of `d576_s1_wd0.1_lr2.4e-3` on `dn`, `gender`, `bracket` and `capital` (the same k50, curve and ranking).
- With the tokenizers of the two sets, each of the eight tasks gives valid pairs for every draw; in the Llama tokenizer `gender` and `pp` come out at two lengths (88% and 95% at the common one).
- The scorer runs end to end on small untrained OLMo-2 and Llama models with the real tokenizers.
- All 40 repositories exist (2026-11-14).

## As run

- **2026-11-14, the laptop (16 GB).** The scorer has a low-memory mode (`CHUNK`): the same means, attribution scores, and curves, summed 128 prompts at a time. On `d576_s1_wd0.1_lr2.4e-3` this mode and the one that takes all pairs at once agree (the same k50 to three decimals, the same top 1,024 neurons, curves within 1e-7). The laptop scores in that mode: 2.3 minutes a unit, 75 minutes a 0.5B model.
- **Order.** The seven 0.5B models first (`score_public.py '0\.5B'`), then the six 1B models of the length series (`score_public.py 'evolm-1B|llama-1B'`).
- **The grid on the laptop, begun and stopped (2026-11-15).** `OLMo-2-1B-1x-WD01-LR32` has `dn`, `gender`, `bracket`, `verb`, `capital` and the first two template seeds of `language`, in float32; the rest was scored on the GPU in bf16 (below), and one EvoLM model and this one were scored again there to compare the two. Seen so far in it: `dn` about 1,250 neurons with a ceiling of 0.82–0.89, `gender` 11, `bracket` about 200, a `verb` ceiling of 0.20 and a `capital` ceiling of 0.65.
- **Scored (2026-11-15):** the thirteen models of the length series; the 0.5B ones in about 75 minutes each (7.5 hours for the six scored after the first), the 1B ones in 17 hours (2.8 hours a model, 4,896 neurons a layer in 22 layers). `results/public.md` has the tables; the scores are also in the bucket under `scores/public/results`.
- **The grid on a GPU (2026-11-15, 23:08 to 00:00 UTC).** One `g7e.4xlarge` GPU instance, 52 minutes: `evolm-0.5B-10BT` again in 2 minutes, then the 27 OLMo-2 models on three workers, about 5 minutes a model each. No errors; the instance terminated itself. Logs: bucket, `scores/public/logs`.
- **The two precisions agree.** k50 in bf16 over k50 in float32: 0.999 (0.978 to 1.018) over the 32 units of `evolm-0.5B-10BT`, 0.998 (0.988 to 1.016) over the 18 units with a k50 of `OLMo-2-1B-1x-WD01-LR32` (`results/public.md`, section 5).

## Results: the length series

All eight tasks pass the gate in all thirteen models (lowest accuracy 0.89, on `dn`). The ceilings are 0.83 or more except `verb` in the 1B model at 160B tokens (0.63).

| model | tokens (B) | rule index | dn | gender | bracket | verb | SVA-PP | fact index | loss |
|---|---|---|---|---|---|---|---|---|---|
| 0.5B | 10 | 355 | 500 | 427 | 210 | 1,113 | 56 | 1,512 | 3.277 |
| 0.5B (second run) | 10 | 288 | 493 | 299 | 162 | 1,206 | 43 | 1,354 | 3.159 |
| 0.5B | 20 | 343 | 650 | 292 | 213 | 1,069 | 16 | 1,994 | 3.139 |
| 0.5B | 40 | 286 | 446 | 127 | 413 | 1,269 | 8.5 | 1,764 | 3.023 |
| 0.5B | 80 | 155 | 197 | 61 | 307 | 1,967 | 6.7 | 1,913 | 2.945 |
| 0.5B | 160 | 43 | 235 | 1.0 | 332 | 2,616 | 5.3 | 1,833 | 2.951 |
| 0.5B | 320 | 97 | 300 | 9.8 | 310 | 2,244 | 7.2 | 1,820 | 2.914 |
| 1B | 20 | 192 | 454 | 53 | 293 | 2,463 | 32 | 2,300 | 2.930 |
| 1B (second run) | 20 | 373 | 663 | 504 | 155 | 1,728 | 43 | 2,223 | 2.985 |
| 1B | 40 | 212 | 324 | 59 | 501 | 4,389 | 11 | 2,072 | 2.847 |
| 1B | 80 | 94 | 246 | 6.5 | 517 | 4,292 | 9.2 | 1,425 | 2.741 |
| 1B | 160 | 43 | 171 | 4.1 | 117 | 6,320 | 9.4 | 1,070 | 2.738 |
| 1B | 320 | 77 | 447 | 2.2 | 467 | 5,600 | 6.1 | 2,444 | 2.706 |

Slope on ln(tokens), one intercept for each size; the last two columns are each size by itself (post hoc):

| measure | c, thirteen models | 0.5B | 1B |
|---|---|---|---|
| rule index | −0.53 (−0.77 to −0.30) | −0.49 (−0.86 to −0.13) | −0.60 (−1.09 to −0.11) |
| `gender` | −1.50 (−2.08 to −0.93) | −1.41 | −1.67 |
| SVA-PP | −0.61 (−0.84 to −0.39) | −0.61 | −0.62 |
| `dn` | −0.23 (−0.43 to −0.03) | −0.25 | −0.21 |
| `bracket` | +0.14 (−0.12 to +0.40) | +0.17 | +0.08 |
| `verb` | +0.30 (+0.18 to +0.42) | +0.25 | +0.39 |
| fact index | 0.00 (−0.13 to +0.14) | +0.06 | −0.10 |
| `dn` and `bracket` (post hoc) | −0.05 (−0.22 to +0.13) | −0.04 | −0.06 |

- **Rule 3: unresolved.** c = −0.53 (−0.77 to −0.30). The interval is below zero, so the rule index does shrink with training length, and it has −0.4 inside, so the rule cannot say whether length counts at least half as much as the learning rate. Each doubling of the training makes the index 1.45× smaller.
- **Nearly all of the fall of the index is one task.** `gender` goes from hundreds of neurons to 1–10 at both sizes; `dn` falls a little by itself (−0.23, −0.43 to −0.03) and `bracket` does not. In the 0.5B model at 160B tokens one neuron carries half of the effect or more on every template seed (0.61 by necessity and 0.53 by sufficiency on seed 0); at 320B the best neuron carries 0.33 and it takes 7 to 12. Without `gender` the index of `dn` and `bracket` does not move: −0.05 (−0.22 to +0.13).
- **The threshold matters for that reason.** Where one neuron carries about half of the effect the curve is flat near 0.5; the rule index has c = −0.58, −0.57, −0.53, −0.28 at thresholds 0.3, 0.4, 0.5, 0.6. The interval is below zero at all four.
- **SVA with a prepositional phrase shrinks** from 32–56 neurons to 5–11, nearly all of it by 40B tokens.
- **`verb` grows** with length at both sizes, `bracket` does not move, and the fact index does not move.
- **The two sizes agree** task by task.
- **Two runs described as one recipe differ a great deal in `gender`.** At 0.5B and 10B tokens: 427 and 299 neurons. At 1B and 20B tokens: 53 and 504, a factor of 9.5, with the rule index a factor of 1.9 apart. The other tasks differ by 1.0–1.9×. The second runs are from another group (the weight-decay study of Han et al., 2602.11137); their loss on this text differs by 0.12 and 0.05 nat, in opposite directions, so the recipes may differ in something not described. Either way the size of the `gender` circuit at a given length is not settled by the recipe: when it collapses onto a few neurons varies from run to run.

**The predictions.**
- 7 failed. The guess was c between −0.35 and +0.05, best −0.15; it is −0.53, and −0.35 is inside the interval only just. Of the outcomes given a probability, "unresolved" (30%) is the one that happened.
- 8 held in direction and missed its range by 0.01: SVA-PP has c = −0.61 against −0.2 to −0.6.
- 9: no prediction was made for the facts; they do not move.

**Reading.**
- At a fixed peak learning rate, 16 to 32 times the training shrinks two of the five circuits measured, by 5–8× (SVA-PP) and by 24× or more (`gender`), and leaves `dn` within a factor of two, `bracket` unchanged and `verb` larger. An index over tasks hides this; sizes are given by task.
- Next to our own runs through training at a fixed peak (`experiments/mechanism/results/peak_or_sum.md`; post hoc, and not the same quantity: checkpoints within runs whose learning rate is decaying, with standard errors that treat them as independent): the index has −0.41 ± 0.12 there, and its three tasks are in the same order as here, `gender` (−0.68 ± 0.17), `dn` (−0.35 ± 0.10), `bracket` least (−0.20 ± 0.25). Both say that the amount of training counts for `gender` and SVA and little for `bracket`. How it compares with the peak learning rate is what rule 3 asked, and rule 3 is unresolved.
- So "the learning rate sets the size of rule circuits" holds at a fixed training length, and has to be written that way. Whether the peak has an effect of its own at an equal summed learning rate is still open: in EvoLM the peak is fixed and the sum grows with the tokens. Runs at four times and at a quarter of the tokens would be the test, judged by task.

## Results: the grid

All 20 models pass the gate on `dn`, `gender` and `bracket` (lowest accuracy 0.90). `pp` fails it in two (λ = 0.6 at η = 1.6e-3, λ = 1 at 3.2e-3). `results/public.md` has every table; sections 1 to 4 are as written before scoring, section 5 was added after.

Rule index (neurons), and the loss on wikitext:

| λ | η = 2e-4 | 4e-4 | 8e-4 | 1.6e-3 | 3.2e-3 | slope by itself |
|---|---|---|---|---|---|---|
| 0 | 548 | 316 | 68 | 35 | 29 | −1.16 (−1.74 to −0.59) |
| 0.1 | 591 | 344 | 116 | 46 | 83 | −0.86 (−1.62 to −0.09) |
| 0.6 | 604 | 168 | 100 | 218 | 299 | −0.16 (−1.25 to +0.92) |
| 1 | 380 | 58 | 208 | 225 | 1,064 | +0.49 (−1.03 to +2.01) |

| λ | η = 2e-4 | 4e-4 | 8e-4 | 1.6e-3 | 3.2e-3 |
|---|---|---|---|---|---|
| 0 | 3.444 | 3.256 | 3.167 | 3.122 | 3.084 |
| 0.1 | 3.424 | 3.244 | 3.155 | 3.106 | 3.086 |
| 0.6 | 3.356 | 3.212 | 3.150 | 3.146 | 3.254 |
| 1 | 3.338 | 3.210 | 3.206 | 3.265 | 3.422 |

**By the rules.**
- **Rule 1: unresolved.** b = −0.42 (−0.90 to +0.05) over the 20 models. The interval has zero inside, and −0.67 inside. With fixed thresholds instead of k_cap the slope is −0.55 (−0.99 to −0.10) at 0.3, −0.34 (−0.89 to +0.22) at 0.4, −0.18 (−0.76 to +0.39) at 0.5 and −0.03 (−0.55 to +0.49) at 0.6: weaker the higher the threshold.
- **Rule 2: not judged,** since rule 1 does not hold.

**What the tables show (post hoc from here on; one seed a cell).**
- **At weight decay 0 and 0.1 the rule circuits shrink with the learning rate, as in our runs.** The index falls 19× and 7× over the 16× of learning rate; the slope over these ten models is −1.01 (−1.37 to −0.65), against −0.67, −0.98 and −1.38 at our three sizes. Every task has its interval below zero by itself (`dn` −0.63, `gender` −1.68, `bracket` −0.72, `verb` −0.73) except SVA-PP (+0.02). At these weight decays the loss is still improving at the highest learning rate, so all five are at or below the best one.
- **At weight decay 0.6 and 1 the circuits shrink, then grow again.** The smallest index is at η = 8e-4 (λ = 0.6) and 4e-4 (λ = 1); above that it is 2 to 18 times larger. The turn comes near η λ of 5e-4 and before the loss turns: at λ = 1 the loss is the same at 4e-4 and 8e-4 (3.210, 3.206) and the index goes from 58 to 208 (`dn` 149 to 771, `bracket` 250 to 914). In our runs at λ = 1 this did not happen up to η = 2.4e-3, at a twelfth of the tokens.
- **Up to the best learning rate of each weight decay** (17 models) the slope is −0.88 (−1.26 to −0.49).
- **Weight decay is not a small effect here, and its sign depends on the learning rate.** At η = 2e-4 it does little (548, 591, 604, 380). At the default 4e-4 the index is 290–420 up to λ = 0.4 and 53–58 from λ = 0.8, six times smaller. At 1.6e-3 the high weight decays have circuits 6 times larger than λ = 0, and at 3.2e-3 10 and 36 times larger. "Weight decay matters little next to the learning rate", from our runs, does not carry over to these models. The row at the default learning rate is the pattern of the public sweeps this project started from.
- **The fact circuits shrink with the learning rate,** slope −0.71 (−0.98 to −0.43), and −0.90 at λ ≤ 0.1 (5,900 neurons to 400–730), as in our 371M model. Their ceilings are 0.68–0.83 at λ ≤ 0.1 and fall to 0.43 at λ = 1, η = 3.2e-3.
- **SVA with a prepositional phrase does not follow the learning rate:** 12 to 57 neurons in 17 of the 18 models that pass the gate, +0.02 at λ ≤ 0.1.
- **`verb`:** −0.46 (−0.71 to −0.20), but its ceiling falls to 0.08–0.37 at the high learning rates with λ ≥ 0.1, so there k_cap is half of very little.
- **The threshold:** over all 20 the slope of the index is −0.55 at 0.3 and −0.03 at 0.6.

**The predictions:** one of the five that can be judged held.
- 1 held: all 20 pass the gate. The models at 3.2e-3 with λ ≥ 0.6 are degraded in loss (3.254, 3.422).
- 2 failed: rule 1 was given 70% to hold. b is inside the range guessed (−0.3 to −0.9).
- 3: not judged.
- 4 failed: SVA-PP has no negative slope, and λ = 1 has the smaller SVA-PP circuit at the lowest learning rate only (12 against 57; 18 against 16 at 4e-4).
- 5 failed: the fact slope is in its range, but the ceilings are below 0.8 in four of the twelve cells at η ≤ 8e-4.
- 6 failed: the best loss at λ = 0.1 is at 3.2e-3, the highest learning rate, not at 8e-4 or 1.6e-3.

**Reading.**
- The learning-rate effect of our runs is there in another group's models, at four times the parameters of our largest model and twelve times our tokens, where the weight decay is 0 or 0.1. That is a split made after seeing the table, with one seed a cell.
- It is not a law over the plane of learning rate and weight decay. With a high weight decay and a high learning rate the circuits grow again, and weight decay moves the index by 6× in one direction and up to 36× in the other.
- What holds over everything scored here: the size of a circuit measured this way moves by one to two orders of magnitude with the learning rate, with weight decay and with training length, and up to 9.5× between two groups' runs of what is described as one recipe (1.3× to 4.0× between our own seeds of one recipe at 153M and λ = 0.1). A comparison of circuit sizes across models needs the learning rate, the weight decay, and the training length held fixed, and more than one run per recipe.
