# Experiment 3, post hoc: what does circuit size follow?

57 runs in 15 cells. None of this was fixed before the runs. The standard errors treat runs as independent, which runs of one cell are not, so they are a rough guide.

## 1. Fits over runs at the final checkpoint

ln k50 = a + b x, one predictor at a time. The last two columns add ln lambda as a second predictor, over the 42 runs that keep one lambda throughout.

| predictor x | R2 | Spearman | b | R2 with ln lambda | coefficient of ln lambda |
|---|---|---|---|---|---|
| ln eta | 0.42 | -0.69 | -0.74 ± 0.12 | 0.51 | -0.25 ± 0.10 |
| ln dose (integral of eta*lambda) | 0.19 | -0.51 | -0.42 ± 0.12 | 0.59 | +0.72 ± 0.12 |
| ln C, MLP matrices | 0.71 | -0.88 | -1.84 ± 0.16 | 0.77 | +0.09 ± 0.06 |
| ln C, all matrices | 0.73 | -0.86 | -1.71 ± 0.14 | 0.78 | +0.01 ± 0.06 |
| validation loss | 0.76 | +0.85 | 12.14 ± 0.93 | 0.89 | -0.16 ± 0.04 |

- ln C (MLP) and loss together: R2 0.79, coefficients -0.80 ± 0.26 and 7.74 ± 1.69. The two are correlated at -0.86.
- grid runs only (36): R2 0.76 for ln C (MLP), 0.87 for loss.
- switch and WSD runs only (21): R2 0.50 for ln C (MLP), 0.28 for loss.

## 2. Cells in order of C

Means over seeds (k50: geometric mean). "k50 / fit" divides by the one-predictor fit on ln C (MLP) from section 1.

| cell | n | C (MLP) | final loss | k50 | k50 / fit |
|---|---|---|---|---|---|
| lambda 1, eta 3e-4 | 3 | 0.0068 | 3.3747 | 176.9 | 1.52 |
| lambda 0.1, eta 6e-4 | 5 | 0.0089 | 3.2652 | 62.9 | 0.88 |
| lambda 2, eta 3e-4 | 3 | 0.0095 | 3.3422 | 136.6 | 2.15 |
| lambda 0.1 -> 1 at 2000 | 5 | 0.0097 | 3.2666 | 49.1 | 0.80 |
| lambda 1 -> 0.1 at 1250 | 5 | 0.0116 | 3.2157 | 46.7 | 1.05 |
| lambda 0.1, WSD | 3 | 0.0127 | 3.2084 | 33.0 | 0.88 |
| lambda 1 -> 0.1 at 2000 | 5 | 0.0129 | 3.2033 | 35.6 | 0.98 |
| lambda 0.1, eta 1.2e-3 | 3 | 0.0136 | 3.1942 | 29.4 | 0.88 |
| lambda 1, eta 6e-4 | 5 | 0.0140 | 3.2122 | 22.5 | 0.72 |
| lambda 0.1, eta 2.4e-3 | 3 | 0.0180 | 3.1597 | 17.4 | 0.88 |
| lambda 0.5, eta 1.2e-3 | 3 | 0.0181 | 3.1652 | 13.0 | 0.66 |
| lambda 1, WSD | 3 | 0.0216 | 3.1837 | 13.9 | 0.99 |
| lambda 0.1, eta 4.8e-3 | 5 | 0.0229 | 3.1579 | 15.8 | 1.24 |
| lambda 1, eta 1.2e-3 | 5 | 0.0237 | 3.1604 | 11.9 | 1.00 |
| lambda 1, eta 2.4e-3 | 1 | 0.0367 | 3.1821 | 14.6 | 2.74 |

## 3. Grid cells with nearly the same C and a different lambda

Every pair of cosine-schedule cells whose C (MLP) differ by less than 10%. Ratio: k50 at the lower lambda over k50 at the higher.

| lower lambda | higher lambda | C | final loss | k50 | ratio (95% Welch interval) |
|---|---|---|---|---|---|
| lambda 0.1, eta 6e-4 | lambda 2, eta 3e-4 | 0.0089, 0.0095 | 3.2652, 3.3422 | 62.9, 136.6 | 0.46 (0.10-2.20) |
| lambda 0.1, eta 1.2e-3 | lambda 1, eta 6e-4 | 0.0136, 0.0140 | 3.1942, 3.2122 | 29.4, 22.5 | 1.31 (0.56-3.05) |
| lambda 0.1, eta 2.4e-3 | lambda 0.5, eta 1.2e-3 | 0.0180, 0.0181 | 3.1597, 3.1652 | 17.4, 13.0 | 1.34 (0.66-2.70) |
| lambda 0.1, eta 4.8e-3 | lambda 1, eta 1.2e-3 | 0.0229, 0.0237 | 3.1579, 3.1604 | 15.8, 11.9 | 1.33 (0.87-2.02) |

## 4. Switch and schedule runs against the plain eta = 6e-4 run of the same seed

Loss and C move in opposite directions in these comparisons, or only one of them moves. "Predicts" names the quantity whose change has the sign of the change in k50 (lower loss or higher C should both mean a smaller circuit).

| run | against | n | k50 ratio (95% paired interval) | seeds above 1 | loss difference | C ratio | predicts |
|---|---|---|---|---|---|---|---|
| lambda 1 -> 0.1 at 2000 | lambda 1 | 5 | 1.58 (1.24-2.02) | 5 of 5 | -0.0089 | 0.92 | C |
| lambda 1 -> 0.1 at 1250 | lambda 1 | 5 | 2.08 (1.89-2.28) | 5 of 5 | +0.0035 | 0.82 | both |
| lambda 0.1 -> 1 at 2000 | lambda 0.1 | 5 | 0.78 (0.67-0.92) | 0 of 5 | +0.0014 | 1.09 | C |
| lambda 0.1, WSD | lambda 1 | 3 | 1.15 (0.70-1.87) | 2 of 3 | -0.0042 | 0.91 | C |
| lambda 0.1, WSD | lambda 0.1 | 3 | 0.54 (0.15-1.97) | 0 of 3 | -0.0569 | 1.43 | both |
| lambda 1, WSD | lambda 1 | 3 | 0.49 (0.19-1.22) | 0 of 3 | -0.0288 | 1.54 | both |

## 5. Every checkpoint from step 1000 on

909 checkpoints of 57 runs, k50 on template seed 0. Checkpoints of one run are far from independent, so R2 is a description only.

| predictor x at the checkpoint | R2 | b | R2 with ln lambda | coefficient of ln lambda |
|---|---|---|---|---|
| ln C, MLP matrices | 0.76 | -1.54 | 0.79 | +0.09 |
| ln C, all matrices | 0.79 | -1.54 | 0.81 | +0.04 |
| validation loss | 0.43 | 3.37 | 0.45 | +0.05 |
| ln step | 0.23 | -1.01 | 0.23 | +0.16 |

k50 on template seed 0 (geometric mean over seeds), and validation loss, at four steps:

| cell | k50 at 1000 | k50 at 2000 | k50 at 3000 | k50 at 4768 | loss at 1000 | loss at 2000 | loss at 3000 | loss at 4768 |
|---|---|---|---|---|---|---|---|---|
| lambda 1, eta 3e-4 | — | 236 | 215 | 180 | 4.159 | 3.672 | 3.496 | 3.375 |
| lambda 0.1, eta 6e-4 | 199 | 134 | 86 | 66 | 3.863 | 3.513 | 3.370 | 3.265 |
| lambda 2, eta 3e-4 | — | 250 | 174 | 137 | 4.152 | 3.664 | 3.484 | 3.342 |
| lambda 0.1, eta 1.2e-3 | 134 | 64 | 42 | 32 | 3.734 | 3.444 | 3.307 | 3.194 |
| lambda 1, eta 6e-4 | 211 | 111 | 50 | 23 | 3.846 | 3.505 | 3.352 | 3.212 |
| lambda 0.1, eta 2.4e-3 | 46 | 28 | 23 | 18 | 3.687 | 3.417 | 3.281 | 3.160 |
| lambda 0.5, eta 1.2e-3 | 122 | 32 | 20 | 14 | 3.746 | 3.455 | 3.309 | 3.165 |
| lambda 0.1, eta 4.8e-3 | 27 | 19 | 17 | 16 | 3.702 | 3.435 | 3.297 | 3.158 |
| lambda 1, eta 1.2e-3 | 104 | 33 | 17 | 12 | 3.753 | 3.486 | 3.333 | 3.160 |
| lambda 1, eta 2.4e-3 | 60 | 35 | 16 | 15 | 3.811 | 3.570 | 3.405 | 3.182 |
