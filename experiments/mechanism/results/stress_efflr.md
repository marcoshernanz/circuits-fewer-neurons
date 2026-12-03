# Experiment 3, post hoc: stress tests of the effective-learning-rate account

57 runs in 15 cells (36 grid runs in 10 cells). Nothing here was fixed before the runs. k50 is SVA-PP unless a section says otherwise. Standard errors treat runs as independent.

## 1. Predicting the final k50

ln k50 = a + b x. "Left-out cell": each cell is predicted from a fit on the other cells, so a predictor cannot score by fitting cell by cell. "Cell means": R2 over the cell means, which removes the seed noise no predictor could explain.

| predictor x | R2, runs | R2, left-out cell | R2, cell means | R2, grid runs | grid, left-out cell |
|---|---|---|---|---|---|
| ln eta (peak) | 0.42 | 0.12 | 0.55 | 0.52 | 0.11 |
| ln sum of eta | 0.47 | 0.17 | 0.62 | 0.52 | 0.11 |
| ln C = sum of eta/‖W‖, MLP matrices | 0.71 | 0.67 | 0.79 | 0.76 | 0.69 |
| ln C, every matrix | 0.73 | 0.69 | 0.82 | 0.78 | 0.71 |
| ln sum of (eta/‖W‖)^2 | 0.70 | 0.64 | 0.79 | 0.76 | 0.67 |
| ln sum of eta/‖W‖^2 | 0.14 | -0.07 | 0.17 | 0.10 | -0.29 |
| ln peak eta/‖W‖ | 0.56 | 0.42 | 0.67 | 0.67 | 0.48 |
| ln final ‖W‖ | 0.12 | -0.08 | 0.16 | 0.16 | -0.19 |
| final validation loss | 0.76 | 0.73 | 0.91 | 0.87 | 0.85 |

Two predictors (coefficients in the order named):

| predictors | runs | R2 | R2, left-out cell | coefficients |
|---|---|---|---|---|
| ln C and loss | all | 0.79 | 0.77 | -0.80 ± 0.26, +7.74 ± 1.69 |
| ln C and loss | grid | 0.88 | 0.85 | -0.46 ± 0.29, +9.82 ± 1.75 |
| ln eta and loss | grid | 0.88 | 0.85 | +0.18 ± 0.12, +14.06 ± 1.46 |
| ln eta and ln lambda | grid | 0.61 | 0.15 | -1.03 ± 0.15, -0.30 ± 0.11 |
| ln C and ln lambda | grid | 0.77 | 0.65 | -1.88 ± 0.18, +0.09 ± 0.07 |
| loss and ln lambda | grid | 0.90 | 0.89 | +13.14 ± 0.79, -0.15 ± 0.05 |

- With loss held fixed, a 10× higher lambda goes with a circuit 1.41× smaller (1.13–1.76, two standard errors).
- Without the one run at lambda 1, eta 2.4e-3 (the only cell past its best eta): R2 0.74 for ln C, 0.76 for loss.

## 2. Which clock?

R2 over runs of ln k50 on ln of the sum over steps of eta^p / ‖W‖^q (MLP matrices). C is p = q = 1; the sum of eta is p = 1, q = 0.

| p | q = 0 | q = 0.5 | q = 1 | q = 1.5 | q = 2 | q = 3 |
|---|---|---|---|---|---|---|
| 0.5 | 0.48 | 0.70 | 0.07 | 0.00 | 0.02 | 0.06 |
| 1 | 0.47 | 0.61 | 0.71 | 0.46 | 0.14 | 0.00 |
| 1.5 | 0.47 | 0.56 | 0.65 | 0.71 | 0.62 | 0.22 |
| 2 | 0.46 | 0.53 | 0.60 | 0.66 | 0.70 | 0.57 |
| 3 | 0.46 | 0.50 | 0.54 | 0.58 | 0.62 | 0.68 |

- Free fit on ln(sum of eta) and ln(eta-weighted mean of 1/‖W‖), whose sum is ln C: coefficients -1.81 ± 0.17 and -1.75 ± 0.26, R2 0.71. C predicts that the two are equal.
- C from one kind of matrix alone: R2 0.70 (q_proj), 0.68 (k_proj), 0.69 (v_proj), 0.69 (o_proj), 0.72 (gate_proj), 0.71 (up_proj), 0.71 (down_proj), 0.69 (embed_tokens), 0.71 (lm_head).

## 3. Through training: which clock puts the cells on one curve?

Each cell has a curve of ln k50 (template seed 0, mean over seeds, checkpoints from step 500 where every seed passes the accuracy gate; for greater-than, k at half of its ceiling where its clean metric is above 0.3) against a clock. At each value of the clock reached by at least 3 cells, take the SD of ln k50 across those cells; the table gives its mean. If k50 were a function of the clock alone, it would be near the seed noise of a cell mean (about 0.2).

| clock | SVA-PP, grid cells | SVA-PP, all cells | greater-than, grid cells |
|---|---|---|---|
| ln C, MLP matrices | 0.32 | 0.25 | 0.34 |
| ln C, every matrix | 0.28 | 0.23 | 0.33 |
| ln sum of (eta/‖W‖)^2 | 0.24 | 0.24 | 0.50 |
| ln sum of eta | 0.25 | 0.22 | 0.23 |
| validation loss | 0.73 | 0.66 | 0.84 |
| ln step | 0.88 | 0.79 | 0.89 |
| (no clock: SD over all points) | 0.98 | 0.94 | 0.84 |

k through training (geometric mean over seeds, template seed 0), greater-than / SVA-PP:

| cell | step 1500 | step 2000 | step 3000 | step 4000 | step 4768 |
|---|---|---|---|---|---|
| lambda 1, eta 3e-4 | — | — | 253 / 215 | 241 / 204 | 198 / 180 |
| lambda 2, eta 3e-4 | 357 / 238 | — | 176 / 174 | 183 / 157 | 175 / 137 |
| lambda 0.1, eta 6e-4 | 401 / 164 | — | 253 / 86 | 205 / 64 | 193 / 66 |
| lambda 1, eta 6e-4 | 430 / 185 | 246 / 111 | 186 / 50 | 155 / 31 | 140 / 23 |
| lambda 0.1, eta 1.2e-3 | 159 / 85 | 103 / 64 | 104 / 42 | 102 / 35 | 95 / 32 |
| lambda 0.5, eta 1.2e-3 | 138 / 59 | 116 / 32 | 102 / 20 | 100 / 15 | 85 / 14 |
| lambda 1, eta 1.2e-3 | 160 / 56 | 92 / 33 | 69 / 17 | 65 / 13 | 67 / 12 |
| lambda 0.1, eta 2.4e-3 | 72 / 31 | 78 / 28 | 48 / 23 | 59 / 19 | 65 / 18 |
| lambda 1, eta 2.4e-3 | 66 / 34 | 57 / 35 | 30 / 16 | 28 / 15 | 28 / 15 |
| lambda 0.1, eta 4.8e-3 | 23 / 22 | 23 / 19 | 22 / 17 | 25 / 16 | 27 / 16 |

## 4. k50 at the same C during training

k50 (template seed 0, interpolated on the cell curve) and validation loss when the cell reaches each C. Cells in order of eta.

| cell | C = 0.0068 | C = 0.0089 | C = 0.0136 | C = 0.018 |
|---|---|---|---|---|
| lambda 0.1, eta 4.8e-3 | 55 (loss 4.06) | 35 (loss 3.85) | 24 (loss 3.56) | 18 (loss 3.40) |
| lambda 0.1, eta 2.4e-3 | 63 (loss 3.78) | 42 (loss 3.63) | 25 (loss 3.40) | 17 (loss 3.16) |
| lambda 1, eta 2.4e-3 | 62 (loss 4.05) | 54 (loss 3.91) | 35 (loss 3.74) | 35 (loss 3.65) |
| lambda 0.1, eta 1.2e-3 | 110 (loss 3.60) | 73 (loss 3.47) | — | — |
| lambda 0.5, eta 1.2e-3 | 86 (loss 3.67) | 59 (loss 3.56) | 26 (loss 3.38) | 14 (loss 3.17) |
| lambda 1, eta 1.2e-3 | 104 (loss 3.75) | 70 (loss 3.65) | 36 (loss 3.51) | 21 (loss 3.39) |
| lambda 0.1, eta 6e-4 | 123 (loss 3.44) | 66 (loss 3.27) | — | — |
| lambda 1, eta 6e-4 | 128 (loss 3.57) | 87 (loss 3.47) | 30 (loss 3.24) | — |
| lambda 1, eta 3e-4 | 184 (loss 3.38) | — | — | — |
| lambda 2, eta 3e-4 | 185 (loss 3.53) | 155 (loss 3.39) | — | — |

Does k50 stop falling? Final k50 against the final C over the runs with one lambda throughout, split at C = 0.017:

- C below 0.017: 22 runs in 6 cells, slope of ln k50 on ln C -2.74 ± 0.39, geometric mean k50 52.6, SD of ln k50 0.85.
- C of 0.017 or more: 20 runs in 6 cells, slope of ln k50 on ln C -0.18 ± 0.36, geometric mean k50 14.2, SD of ln k50 0.26.
- Among the runs with C of 0.017 or more, lambda 0.1 (8 runs) against lambda 0.5 or 1 (12 runs): 1.27× larger at lambda 0.1 (t = 2.1; the split and the comparison were chosen after seeing the data).

## 5. Is the circuit small because the task is solved more strongly?

- Final logit difference (clean prompts): 3.52 to 4.66; accuracy 0.984 to 1.000.
- ln k50 on the logit difference: R2 0.03. Next to ln C its coefficient is -0.05 ± 0.24.

## 6. The other measures

R2 over runs (and for left-out cells) of ln of each measure on one predictor; b is the slope. Greater-than is k at half of its own ceiling. The generic baseline is the k50 of the neurons that matter most for the loss on ordinary text; it is not reached within the range of k in some runs, which are left out of its rows (so its rows understate how large it gets).

| measure | runs | ln eta | ln C | loss |
|---|---|---|---|---|
| SVA-PP k50 | 57 | 0.42 (0.12), b -0.74 | 0.71 (0.67), b -1.84 | 0.76 (0.73), b +12.14 |
| SVA-RC k50 | 57 | 0.49 (0.24), b -0.84 | 0.74 (0.71), b -1.99 | 0.70 (0.65), b +12.44 |
| greater-than k | 57 | 0.59 (0.55), b -0.76 | 0.55 (0.45), b -1.41 | 0.33 (0.16), b +7.02 |
| generic k50 | 52 | 0.21 (0.02), b +0.13 | 0.38 (0.22), b +0.28 | 0.28 (0.02), b -1.55 |
| SVA-PP participation ratio | 57 | 0.10 (-0.06), b -0.27 | 0.25 (0.19), b -0.82 | 0.28 (0.21), b +5.55 |

Two predictors over the grid runs (R2, then the coefficients in the order named):

| measure | loss and ln eta | ln C and ln eta | ln eta and ln lambda | loss and ln lambda |
|---|---|---|---|---|
| SVA-PP k50 | 0.88: +14.06 ± 1.46, +0.18 ± 0.12 | 0.76: -1.82 ± 0.32, -0.05 ± 0.16 | 0.61: -1.03 ± 0.15, -0.30 ± 0.11 | 0.90: +13.14 ± 0.79, -0.15 ± 0.05 |
| SVA-RC k50 | 0.82: +12.39 ± 1.84, -0.01 ± 0.15 | 0.78: -1.79 ± 0.32, -0.14 ± 0.16 | 0.67: -1.13 ± 0.14, -0.33 ± 0.10 | 0.84: +13.35 ± 1.02, -0.14 ± 0.06 |
| greater-than k | 0.68: -1.44 ± 1.96, -0.85 ± 0.16 | 0.70: -0.52 ± 0.30, -0.53 ± 0.15 | 0.73: -0.90 ± 0.10, -0.20 ± 0.07 | 0.41: +6.80 ± 1.57, +0.04 ± 0.10 |
| generic k50 | 0.34: -1.35 ± 0.78, +0.03 ± 0.08 | 0.49: +0.37 ± 0.11, -0.04 ± 0.06 | 0.50: +0.21 ± 0.04, +0.10 ± 0.03 | 0.46: -1.86 ± 0.39, +0.06 ± 0.03 |
| SVA-PP participation ratio | 0.39: +6.68 ± 2.13, +0.14 ± 0.18 | 0.36: -0.97 ± 0.35, +0.07 ± 0.17 | 0.26: -0.45 ± 0.13, -0.16 ± 0.10 | 0.40: +5.89 ± 1.25, -0.09 ± 0.08 |

Cell means of the measures (geometric; the generic baseline over the runs where it is reached, with their number):

| cell | runs | SVA-PP k50 | SVA-RC k50 | greater-than k | generic k50 | SVA-PP participation ratio |
|---|---|---|---|---|---|---|
| lambda 1, eta 3e-4 | 3 | 176.9 | 210.8 | 201.5 | 12005.5 (3) | 377.8 |
| lambda 2, eta 3e-4 | 3 | 136.6 | 175.0 | 183.8 | 18353.1 (3) | 133.7 |
| lambda 0.1, eta 6e-4 | 5 | 62.9 | 97.1 | 196.9 | 12371.4 (5) | 148.6 |
| lambda 1, eta 6e-4 | 5 | 22.5 | 42.1 | 152.0 | 18315.5 (5) | 95.6 |
| lambda 0.1, eta 1.2e-3 | 3 | 29.4 | 45.0 | 100.6 | 18727.3 (3) | 130.0 |
| lambda 0.5, eta 1.2e-3 | 3 | 13.0 | 14.2 | 90.8 | 17369.2 (3) | 72.9 |
| lambda 1, eta 1.2e-3 | 5 | 11.9 | 15.4 | 68.9 | 17917.2 (5) | 84.7 |
| lambda 0.1, eta 2.4e-3 | 3 | 17.4 | 19.4 | 71.8 | 20184.9 (1) | 76.7 |
| lambda 1, eta 2.4e-3 | 1 | 14.6 | 18.3 | 27.1 | 20798.4 (1) | 64.4 |
| lambda 0.1, eta 4.8e-3 | 5 | 15.8 | 19.1 | 26.8 | 20062.6 (2) | 91.0 |
| lambda 0.1, WSD | 3 | 33.0 | 52.2 | 164.2 | 13590.6 (3) | 84.4 |
| lambda 1 -> 0.1 at 1250 | 5 | 46.7 | 72.3 | 163.7 | 17079.1 (5) | 113.8 |
| lambda 1 -> 0.1 at 2000 | 5 | 35.6 | 61.3 | 155.6 | 17606.9 (5) | 100.9 |
| lambda 0.1 -> 1 at 2000 | 5 | 49.1 | 82.5 | 186.0 | 15945.5 (5) | 141.8 |
| lambda 1, WSD | 3 | 13.9 | 20.3 | 77.2 | 18134.8 (3) | 66.0 |

- Greater-than at a fixed learning rate: a 10× higher lambda goes with a circuit 1.57× smaller (1.11–2.22); a 2× higher learning rate, 1.87× smaller.
- Greater-than at the two tuned cells: 2.57× larger at lambda 1 than at lambda 0.1 (t = 4.7), where SVA-PP is 1.33× smaller.

## 7. Seeds

- SD of ln k50 within cells: 0.39. Within cells, C and loss barely vary (SD of ln C 0.002, of loss 0.0018), so neither explains the seed spread.
- Mean residual of ln k50 by seed over the cells with one lambda throughout (a switch run shares its start with its parent): seed 1 +0.06 (12 runs), seed 2 +0.04 (11 runs), seed 3 -0.05 (11 runs), seed 4 -0.18 (4 runs), seed 5 +0.03 (4 runs).
- Pairing by seed. SD of the per-seed log ratio between two grid cells with the same eta (the unpaired value is in brackets):
  - lambda 0.1, eta 6e-4 against lambda 1, eta 6e-4 (5 seeds): ratio 2.80, SD 0.52 (0.52).
  - lambda 0.1, eta 1.2e-3 against lambda 1, eta 1.2e-3 (3 seeds): ratio 2.50, SD 0.50 (0.44).
  - lambda 0.5, eta 1.2e-3 against lambda 1, eta 1.2e-3 (3 seeds): ratio 1.10, SD 0.24 (0.36).
  - lambda 1, eta 3e-4 against lambda 2, eta 3e-4 (3 seeds): ratio 1.30, SD 0.63 (0.66).
  - lambda 0.1, eta 4.8e-3 against lambda 1, eta 1.2e-3 (5 seeds): ratio 1.33, SD 0.43 (0.36).

## 8. How many seeds a comparison needs

Smallest ratio between two cells that n seeds per cell detect in 80% of experiments at the two-sided 5% level, for the SDs of ln k50 seen in these cells (normal approximation, so slightly optimistic at n = 3).

| cells (SD of ln k50) | n = 3 | n = 5 | n = 10 | n = 15 |
|---|---|---|---|---|
| lambda 0.1, eta 4.8e-3 (0.34) against lambda 1, eta 1.2e-3 (0.11) | 1.79× | 1.57× | 1.38× | 1.30× |
| lambda 0.1, eta 6e-4 (0.16) against lambda 1, eta 6e-4 (0.50) | 2.33× | 1.92× | 1.59× | 1.46× |
| lambda 0.1, eta 1.2e-3 (0.42) against lambda 1, eta 1.2e-3 (0.11) | 2.02× | 1.72× | 1.47× | 1.37× |
