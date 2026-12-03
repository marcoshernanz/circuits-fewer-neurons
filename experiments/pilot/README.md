# Pilot: does weight decay shrink the SVA circuit in models we train ourselves?

Task names and measures are defined in `experiments/tasks/README.md`. SVA is subject-verb agreement across a prepositional phrase (the paper's agreement task), k50 is the paper's count of neurons for one task, a template seed is the paper's prompt set, λ is the weight decay, and η is the peak learning rate.

Run 2026-11-07. "Purpose" and "Expectations" were written before the runs. "Setup" describes the runs as made.

## Purpose

This is an exploratory pilot. It comes before the main experiment with seeds. It has four questions:

1. Does a model of about 125M parameters, trained on 2.5B tokens, learn subject–verb agreement (SVA) with a prepositional-phrase distractor well enough to score it (accuracy ≥ 0.9)? An earlier pilot with a much smaller model did not.
2. Is there a visible gap in SVA k50 between λ = 0.1 and λ = 1?
3. When does the gap open: during acquisition, or later as the learning rate decays?
4. How much compute does a run take? The answer sets the size of the main experiment.

Both runs share the initialization seed and the data order, so the only difference between them is λ. With one seed per λ, the pilot cannot separate an effect of λ from run-to-run noise. It can only show whether the main experiment is worth running and how to size it.

## Expectations, written before the results

- **Acquisition.** Both models learn SVA. Pythia-70m and Pythia-160m reach high agreement accuracy within about 2B tokens.
- **The gap.** If the public-sweep pattern carries over, final SVA k50 at λ = 1 is at least 2× smaller than at λ = 0.1, and the generic neuron k50 does not shrink as much. In the public sweeps, λ = 1 shrank SVA by 1.7–5.1× against the median over λ ≤ 0.1.
- **Timing.** If weight decay acts as a slow drift, the gap opens late, once ∫η_t λ dt exceeds about 0.5. If it shapes acquisition, the gap is there from the first scorable checkpoint.
- **Noise.** If the gap is under 1.5×, it is inside the range the public sweeps show between nearby λ values. The pilot then counts as inconclusive, not negative.

## Setup

| | |
|---|---|
| Model | Llama-style decoder (RMSNorm, RoPE, SwiGLU, GQA); d = 768, 12 layers, 12 heads, 4 KV heads, FFN 2048. 75.5M non-embedding parameters, 153M in total (untied 50,304-token embeddings). |
| Data | FineWeb-Edu sample-10BT, GPT-2 tokens (`kjj0/finewebedu10B-gpt2`). The first 2.5B tokens, in order, as 1,024-token windows. |
| Optimizer | AdamW, β = (0.9, 0.95), ε = 1e-8, peak LR 6e-4, 10% linear warmup, cosine to 6e-5, clip 1, batch 2¹⁹ tokens, 4,768 steps. Weight decay is applied to all matrices, embeddings included, and not to norm gains. |
| Arms | λ ∈ {0.1, 1}. ∫η_t λ dt ≈ 0.16 and 1.6. Han et al.'s λ = 1 runs reach about 1.3 at 0.5B and 2.1 at 1B. |
| Checkpoints | 21 log-spaced steps from 25 to 4,768. |
| Scoring | `pilots/public-sweeps/{sweep_k50,heads_k50,confound}.py`, unchanged apart from loading local paths and prepending BOS for GPT-2. |
| Hardware | One NVIDIA RTX PRO 6000 Blackwell (96 GB), about 219k tokens/s, so about 3.3 h per run. |

Run with `setup.sh`, then `run.sh`, on the instance. `analyze.py` reads the results and writes the table and figure.

## Results

Every number is in `results/table.md`; the figure is `figures/pilot.pdf`.

![Pilot results](figures/pilot.png)

**1. Acquisition: yes.** Both models learn SVA with the distractor between 270M and 360M tokens (accuracy 0.62–0.72 at 274M, 0.90–0.91 at 361M) and stay at 0.95–1.00 afterward. A 153M model on 2.5B tokens is enough. Induction is learned at about the same time. IOI is not: accuracy stays at 0.37–0.44 (the models prefer the repeated name), so IOI k50 is not interpretable here.

**2. The gap: about 2×, and circuit-specific.** Final SVA k50, at the same accuracy:

| | λ = 0.1 | λ = 1 | ratio |
|---|---|---|---|
| SVA k50, template seed 0 | 86.9 | 40.4 | 2.2× |
| SVA k50, mean of 4 template seeds (range) | 91.1 (83–101) | 47.2 (40–61) | 1.9× |
| generic neuron k50, mean of last 3 checkpoints | 11,640 | 15,440 | 0.75× |
| induction k50 (heads) | 3.1 | 1.9 | 1.6× |
| generic head k50 | 75 | 61 | 1.2× |
| validation loss | 3.299 | 3.248 | |
| weight norm (init 247) | 373 | 190 | |

The template-seed ranges do not overlap. The generic neuron baseline moves the other way: at λ = 1 the generic effect needs 1.3× *more* neurons. So relative to the baseline, SVA shrinks about 2.6×. This is the public-sweep pattern again. The raw 1.9× is inside the 1.7–5.1× range seen there. Heads look like the public sweeps too: induction shrinks a bit more than generic heads, too little to call circuit-specific.

**3. Timing: late, during the learning-rate decay.** Until 1.1B tokens (step 2081) the two runs have the same SVA k50, within checkpoint noise. Template means at step 2081 are 190 and 207. The gap opens after that:

| tokens | ∫ηλ at λ = 1 | SVA k50, λ = 0.1 | SVA k50, λ = 1 | ratio |
|---|---|---|---|---|
| 1.09B | 1.01 | 190 | 207 | 0.9× |
| 1.44B | 1.26 | 124 | 100 | 1.2× |
| 1.90B | 1.46 | 95 | 56 | 1.7× |
| 2.50B | 1.56 | 91 | 47 | 1.9× |

(mean over 4 template seeds)

Both runs consolidate in the second half of training, while the learning rate anneals: λ = 0.1 by 2.1×, λ = 1 by 4.4×.

The onset depends on the metric:
- k50 is a threshold metric: it moves only once necessity at a given k crosses 50%.
- The participation ratio of the attributions is smooth. It separates earlier and steadily: λ = 0.1 over λ = 1 is 1.0× at 0.36B tokens, 1.2× at 0.63B, 1.3× at 1.09B, 1.6× at 1.44B and 2.2× at 2.5B.

So the safer reading is this: weight decay does not change acquisition, and the difference builds up after it, mostly in the second half. The follow-up below shows the same late differential shrinking on a second task.

Two confounds are left open:
- In this schedule, the late phase is also the low-learning-rate phase. A constant-LR or warmup–stable–decay run would separate "∫ηλ accumulates" from "the learning rate drops".
- Before 1B tokens, SVA k50 jumps by ±30% between checkpoints. An early gap smaller than that would not be visible.

**4. Compute.** Each run trains in 3.3 h at about 219k tokens/s on one GPU (a g7e.4xlarge instance). Scoring all 21 checkpoints takes about 10 minutes. The pilot as a whole used 6.95 instance-hours, with setup, the template-seed rescoring and copying checkpoints off the instance included.

### Follow-up checks on the saved checkpoints (2026-11-07)

These ran on a laptop (Apple M4), on steps 1197, 2081 and 4768 of each run. Results are in `results/followup/`.

**The two runs use largely the same neurons.**
- They share the initialization and the data order. 45–60% of the top 32–256 SVA neurons are the same in both runs at every checkpoint.
- The λ = 1 circuit is mostly a pruned version of the λ = 0.1 one:
  - 68% of its top 40 neurons are in λ = 0.1's top 87;
  - 90% are in its top 1024.
- So the pilot's two runs are strongly correlated. Their difference says little about seed-to-seed variance. A paired design (same seed for every λ) will be much more precise than comparing unpaired runs.

**Greater-than: no smaller circuit at λ = 1.**
- Task: "The war lasted from the year 1732 to the year 17__". Units are MLP neurons at the final position; scorer `gt_k50.py`.
- Both models learn it. p(later year) − p(earlier year) on the clean prompts is 0.63 at λ = 0.1 and 0.66 at λ = 1 (mean over the five template seeds).
- k50, geometric mean over 5 template seeds (prompt noise about ±5%):

  | step | tokens | λ = 0.1 | λ = 1 |
  |---|---|---|---|
  | 1197 | 0.63B | 513 | 1303 |
  | 2081 | 1.09B | 549 | 816 |
  | 4768 | 2.50B | 379 | 415 |

- At the end the two are the same size.
- The λ = 1 circuit started 2.5× larger and shrank 3.1× from 0.63B tokens to the end, against 1.4× at λ = 0.1. So the extra late shrinking at λ = 1 appears on both tasks, but only SVA ends smaller.
- The attribution participation ratio is 2.1× lower at λ = 1 on greater-than too. Concentrated attributions do not always mean fewer causally needed neurons.
- Greater-than is a distributed computation: k50 is about 400 neurons, and 1024 neurons give only 60–70% necessity. It may be a different kind of circuit from SVA.

**SVA across a relative clause** ("The author(s) that the guard likes is/are") is learned by both models (accuracy 1.00 at all three steps). It can serve as a third neuron-level task.

**Seed noise from PolyPythias** (a check on the public PolyPythia checkpoints, not included in this repository). At fixed hyperparameters, SVA k50 varies about 3× across 10 seeds of Pythia-70m and Pythia-160m (SD of ln k50 0.32–0.40). The pilot's 1.9× is within that range.

### What this does and does not show

It shows that, in a model we trained ourselves, changing only λ from 0.1 to 1 halves the SVA circuit while the generic baseline does not shrink. It also shows when the difference appears.

It does not show that this is beyond seed noise. Both runs share one initialization and one data order, which removes some noise but leaves the seed-to-seed spread of k50 unknown. Among the public λ ≤ 0.01 checkpoints that spread was about 2.5×. The main experiment needs several seeds per λ.

### For the main experiment

- **Size.** A main experiment could have, e.g., 4–5 λ values × 5 seeds, plus learning-rate and schedule controls.
- **Score densely late in training.** The interesting part is the last 60% of training, so the checkpoint grid should be dense there, not log-spaced.
- **A schedule control.** Add a constant-LR (or WSD) arm, to separate cumulative decay from annealing.
- **Drop IOI** at this scale.
- **Checkpoints.** Only six checkpoints of the pilot were kept (steps 1197, 2081 and 4768 of each run), and they are in the public bucket `hf://buckets/marcoshernanz/wd-circuit-sparsity`, under `pilot/`.
