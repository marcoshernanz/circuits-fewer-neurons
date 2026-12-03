# Experiment 3, post hoc: the learning rate or the loss?

57 runs. Nothing here was fixed before the runs. Through training, k is measured on template seed 0; final values are geometric means over template seeds 0–3. Greater-than k is the number of neurons at half of its own ceiling, at checkpoints where the clean metric exceeds 0.3.

## 1. Circuit size at the same validation loss, through training

Grid cells (cosine schedule). Each entry is SVA-PP k50 / greater-than k when the cell's mean validation loss passes the value in the column (interpolated in ln k; — where the cell does not pass it or the task is not yet done).

| cell | loss 3.6 | loss 3.45 | loss 3.3 | loss 3.2 | final loss |
|---|---|---|---|---|---|
| lambda 1, eta 3e-4 | 218/— | 207/289 | —/— | —/— | 3.375 |
| lambda 2, eta 3e-4 | 223/329 | 151/193 | —/— | —/— | 3.342 |
| lambda 0.1, eta 6e-4 | 159/341 | 125/274 | 70/201 | —/— | 3.265 |
| lambda 1, eta 6e-4 | 160/382 | 75/234 | 34/173 | —/— | 3.212 |
| lambda 0.1, eta 1.2e-3 | 109/208 | 65/108 | 40/104 | 34/97 | 3.194 |
| lambda 0.5, eta 1.2e-3 | 64/185 | 32/117 | 20/95 | 14/97 | 3.165 |
| lambda 1, eta 1.2e-3 | 59/— | 28/106 | 16/60 | 13/62 | 3.160 |
| lambda 0.1, eta 2.4e-3 | 40/— | 31/74 | 22/57 | 20/64 | 3.160 |
| lambda 1, eta 2.4e-3 | 38/24 | 17/14 | 18/27 | 14/35 | 3.182 |
| lambda 0.1, eta 4.8e-3 | 26/30 | 19/24 | 17/23 | 16/24 | 3.158 |

Slope of ln k on ln η across the cells that pass each loss (and what a 2× higher η does):

| loss | SVA-PP | greater-than |
|---|---|---|
| 3.6 | -0.84 ± 0.07 (1.78× smaller; 10 cells) | -1.12 ± 0.26 (2.18× smaller; 7 cells) |
| 3.45 | -0.90 ± 0.13 (1.86× smaller; 10 cells) | -0.95 ± 0.20 (1.94× smaller; 10 cells) |
| 3.3 | -0.51 ± 0.21 (1.43× smaller; 8 cells) | -1.05 ± 0.15 (2.07× smaller; 8 cells) |
| 3.2 | -0.10 ± 0.31 (1.07× smaller; 6 cells) | -0.87 ± 0.22 (1.83× smaller; 6 cells) |

- SVA-PP, all 174 checkpoint means of the grid cells: loss alone R2 0.36; loss, ln η and ln λ together 0.89, with ln η -0.95 ± 0.03 and ln λ -0.22 ± 0.02 (checkpoints of one run are not independent, so the errors are too small).
- greater-than, all 141 checkpoint means of the grid cells: loss alone R2 0.16; loss, ln η and ln λ together 0.87, with ln η -0.95 ± 0.04 and ln λ -0.22 ± 0.03 (checkpoints of one run are not independent, so the errors are too small).
- Caution: during training the loss also depends on the learning rate at that moment (section 2), so "the same loss" is not the same progress. The comparisons at the end of training (sections 3 and 4) do not have this problem to the same degree.

## 2. The decay at the end of the constant-rate runs

The warmup-stable-decay runs hold η = 6e-4 until step 3,750 and then decay it. The loss falls during the decay. Mean loss and geometric-mean k (template seed 0) before the decay and at the end:

| cell | loss at 3,750 | loss at end | SVA-PP k50 at 3,750 | at end | greater-than k at 3,750 | at end |
|---|---|---|---|---|---|---|
| lambda 0.1, WSD | 3.339 | 3.208 | 57.3 | 33.9 | 139.2 | 166.5 |
| lambda 1, WSD | 3.379 | 3.184 | 17.7 | 14.0 | 73.2 | 71.1 |

A worse loss with a smaller circuit: λ = 1 at constant η, step 3,750 (loss 3.379, SVA-PP k50 17.7), against the end of cosine runs (template seed 0):

- lambda 0.1, eta 6e-4: loss 3.265, k50 65.7; larger by 3.71× (2.91–4.71), t = 14.2.
- lambda 0.1, eta 1.2e-3: loss 3.194, k50 32.0; larger by 1.81× (0.68–4.80), t = 2.3.
- lambda 1, eta 6e-4: loss 3.212, k50 23.2; larger by 1.31× (0.69–2.50), t = 1.1.

## 3. The schedule at the same peak learning rate

Cosine against warmup-stable-decay at η = 6e-4: same peak, same steps, more summed learning rate when it is held. Ratio of final circuit sizes, cosine over held (95% interval, Welch on logs):

| λ | loss, cosine | loss, held | SVA-PP | SVA-RC | greater-than |
|---|---|---|---|---|---|
| 0.1 | 3.265 | 3.208 | 1.91× (0.78–4.65), t = 2.7 | 1.86× (0.45–7.62), t = 1.8 | 1.20× (0.41–3.47), t = 0.5 |
| 1 | 3.212 | 3.184 | 1.61× (0.86–3.03), t = 1.9 | 2.08× (0.69–6.21), t = 1.7 | 1.97× (1.28–3.02), t = 4.3 |

## 4. The same final loss at different learning rates

Cells whose final loss is within 0.01 of the best. Final circuit sizes (geometric mean), then ratios against the cell with the highest learning rate (λ = 0.1, η = 4.8e-3).

| cell | runs | final loss | SVA-PP | SVA-RC | greater-than |
|---|---|---|---|---|---|
| lambda 0.5, eta 1.2e-3 | 3 | 3.1652 | 13.0 | 14.2 | 90.8 |
| lambda 1, eta 1.2e-3 | 5 | 3.1604 | 11.9 | 15.4 | 68.9 |
| lambda 0.1, eta 2.4e-3 | 3 | 3.1597 | 17.4 | 19.4 | 71.8 |
| lambda 0.1, eta 4.8e-3 | 5 | 3.1579 | 15.8 | 19.1 | 26.8 |

| cell, against lambda 0.1, eta 4.8e-3 | SVA-PP | SVA-RC | greater-than |
|---|---|---|---|
| lambda 0.5, eta 1.2e-3 | 0.82× (0.42–1.61), t = -0.8 | 0.75× (0.36–1.54), t = -1.0 | 3.39× (0.93–12.40), t = 3.3 |
| lambda 1, eta 1.2e-3 | 0.75× (0.50–1.15), t = -1.8 | 0.81× (0.45–1.44), t = -0.9 | 2.57× (1.62–4.08), t = 4.7 |
| lambda 0.1, eta 2.4e-3 | 1.10× (0.69–1.75), t = 0.5 | 1.02× (0.56–1.87), t = 0.1 | 2.68× (0.23–31.50), t = 1.6 |

Greater-than k by run in these cells (seed: k): lambda 0.5, eta 1.2e-3: 1: 52, 2: 171, 3: 85; lambda 1, eta 1.2e-3: 1: 40, 2: 82, 3: 92, 4: 62, 5: 83; lambda 0.1, eta 2.4e-3: 1: 21, 2: 149, 3: 116; lambda 0.1, eta 4.8e-3: 1: 29, 2: 36, 3: 33, 4: 17, 5: 24.
