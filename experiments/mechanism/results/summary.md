# Experiment 3: results

Runs read: 64 (64 finished, diverged: none).
All k50 values are SVA-PP at the final checkpoint, geometric mean over template seeds 0-3, unless stated.

## The eta x lambda grid

| lambda | eta | eta*lambda | seeds | final val loss (mean) | k50 (geometric mean over seeds) | SD of ln k50 |
|---|---|---|---|---|---|---|
| 0.1 | 6e-4 | 6.0e-05 | 1,2,3,4,5 | 3.2652 | 62.9 | 0.16 |
| 0.1 | 1.2e-3 | 1.2e-04 | 1,2,3 | 3.1942 | 29.4 | 0.42 |
| 0.1 | 2.4e-3 | 2.4e-04 | 1,2,3 | 3.1597 | 17.4 | 0.19 |
| 0.1 | 4.8e-3 | 4.8e-04 | 1,2,3,4,5 | 3.1579 | 15.8 | 0.34 |
| 0.5 | 1.2e-3 | 6.0e-04 | 1,2,3 | 3.1652 | 13.0 | 0.34 |
| 1 | 3e-4 | 3.0e-04 | 1,2,3 | 3.3747 | 176.9 | 0.06 |
| 1 | 6e-4 | 6.0e-04 | 1,2,3,4,5 | 3.2122 | 22.5 | 0.50 |
| 1 | 1.2e-3 | 1.2e-03 | 1,2,3,4,5 | 3.1604 | 11.9 | 0.11 |
| 1 | 2.4e-3 | 2.4e-03 | 1 | 3.1821 | 14.6 | — |
| 2 | 3e-4 | 6.0e-04 | 1,2,3 | 3.3422 | 136.6 | 0.66 |

## 1. Tuned comparison (primary)

- lambda 0.1: candidates by mean final loss over seeds 1-3: 4.8e-3 (3.1570), 2.4e-3 (3.1597), 1.2e-3 (3.1942), 6e-4 (3.2653)
  The tuned eta 4.8e-3 is the highest tested: the edge of the range.
- lambda 1, eta 2.4e-3: bracket cell, seed-1 loss 3.1821 not the lowest at this lambda, so not a candidate.
- lambda 1: candidates by mean final loss over seeds 1-3: 1.2e-3 (3.1610), 6e-4 (3.2125), 3e-4 (3.3747)

**Ratio k50(lambda 0.1, eta 4.8e-3) / k50(lambda 1, eta 1.2e-3) = 1.33** (95% Welch CI 0.87-2.02, df 4.8; n = 5 and 5). By the rule, the effect **is inconclusive**.

## 2. Switches at step 2000

Per seed, r = ln k50(lambda 0.1 full run) - ln k50(branch). Ratios are exp(r).

| seed | k50 lambda 0.1 | k50 lambda 1 | A1: 1 -> 0.1 | A2: 0.1 -> 1 | ratio A1 | ratio A2 | r_A2 - r_A1 |
|---|---|---|---|---|---|---|---|
| 1 | 65.6 | 24.0 | 33.5 | 50.6 | 1.96 | 1.30 | -0.41 |
| 2 | 52.6 | 42.9 | 95.4 | 42.2 | 0.55 | 1.24 | 0.81 |
| 3 | 67.5 | 23.0 | 33.9 | 43.7 | 1.99 | 1.55 | -0.25 |
| 4 | 54.6 | 10.6 | 16.4 | 42.7 | 3.33 | 1.28 | -0.96 |
| 5 | 77.3 | 22.8 | 31.9 | 71.7 | 2.42 | 1.08 | -0.81 |

- A1 (1 -> 0.1): geometric-mean ratio against lambda 0.1 1.77 (0.75-4.14), n = 5.
- A2 (0.1 -> 1): geometric-mean ratio against lambda 0.1 1.28 (1.09-1.50), n = 5.
- **Asymmetry r_A2 - r_A1 = -0.32** (95% CI -1.19 to 0.54, n = 5). The CI includes 0.
- A3 rule: A1 keeps 1.77x against lambda 0.1; A3 runs (threshold 1.5x).
- A3 (1 -> 0.1 at step 1250), seed 1: k50 45.5, ratio against lambda 0.1 1.44, against A1 0.74
- A3 (1 -> 0.1 at step 1250), seed 2: k50 97.9, ratio against lambda 0.1 0.54, against A1 0.97
- A3 (1 -> 0.1 at step 1250), seed 3: k50 47.7, ratio against lambda 0.1 1.42, against A1 0.71
- A3 (1 -> 0.1 at step 1250), seed 4: k50 23.2, ratio against lambda 0.1 2.35, against A1 0.71
- A3 (1 -> 0.1 at step 1250), seed 5: k50 44.9, ratio against lambda 0.1 1.72, against A1 0.71
- A3: geometric-mean ratio against lambda 0.1 1.35 (0.68-2.68), n = 5.

## Same-lambda re-runs from step 2000

d = ln k50(re-run) - ln k50(original run). Both continue from the same state, so var(d) = 2 var(re-run noise).

- lambda 0.1, seed 1: original 65.6, re-run 65.5, ratio 1.00; final loss 3.2639 vs 3.2638
- lambda 0.1, seed 2: original 52.6, re-run 52.7, ratio 1.00; final loss 3.2650 vs 3.2650
- lambda 0.1: re-run noise SD of ln k50 0.00 (from 2 pairs), against a seed SD of 0.16 over seeds 1-5.
- lambda 1, seed 1: original 24.0, re-run 24.1, ratio 1.00; final loss 3.2115 vs 3.2115
- lambda 1, seed 2: original 42.9, re-run 43.3, ratio 1.01; final loss 3.2130 vs 3.2131
- lambda 1, seed 3: original 23.0, re-run 28.7, ratio 1.25; final loss 3.2132 vs 3.2132
- lambda 1, seed 4: original 10.6, re-run 10.6, ratio 1.00; final loss 3.2105 vs 3.2105
- lambda 1, seed 5: original 22.8, re-run 23.1, ratio 1.01; final loss 3.2129 vs 3.2130
- lambda 1: re-run noise SD of ln k50 0.07 (from 5 pairs), against a seed SD of 0.50 over seeds 1-5.

## 3. lambda against eta*lambda

- template seed 0 (fixed before the runs): b (ln eta) = -1.03 +- 0.15, g (ln lambda) = -0.32 +- 0.11, b - g = -0.71 +- 0.13; residual SD 0.64, 36 runs, 29 df.
- mean over template seeds 0-3: b (ln eta) = -1.02 +- 0.15, g (ln lambda) = -0.30 +- 0.11, b - g = -0.72 +- 0.13; residual SD 0.64, 36 runs, 29 df.
- Signs: k50 falls as lambda rises, so the shrink shows as g < 0. b = g favors (b) or (c); b = 0 with g < 0 favors (a).

## 4. Annealing (warmup-stable-decay arm)

- step 3750: WSD ratio lambda 0.1 / lambda 1 = 3.03 (seeds: 2.62, 5.03, 2.11); cosine runs, template seed 0: 1.51
- step 4768: WSD ratio lambda 0.1 / lambda 1 = 2.37 (seeds: 1.99, 3.34, 1.99); cosine runs, template seed 0: 2.21

## Secondary outcomes (final checkpoint)

Greater-than: k at half of its own ceiling, and the ceiling (the largest min(necessity, sufficiency) over k), both on template seeds 0-3.

| run group | n | SVA-RC k50 | greater-than k at half ceiling | greater-than ceiling | generic k50 | val loss |
|---|---|---|---|---|---|---|
| lambda 0.1, eta 6e-4 | 5 | 97.1 | 197 | 0.84 | 12371 | 3.2652 |
| lambda 0.1, eta 1.2e-3 | 3 | 45.0 | 101 | 0.75 | 18727 | 3.1942 |
| lambda 0.1, eta 2.4e-3 | 3 | 19.4 | 72 | 0.59 | 20185 | 3.1597 |
| lambda 0.1, eta 4.8e-3 | 5 | 19.1 | 27 | 0.63 | 20063 | 3.1579 |
| lambda 0.5, eta 1.2e-3 | 3 | 14.2 | 91 | 0.65 | 17369 | 3.1652 |
| lambda 1, eta 3e-4 | 3 | 210.8 | 202 | 0.84 | 12005 | 3.3747 |
| lambda 1, eta 6e-4 | 5 | 42.1 | 152 | 0.74 | 18316 | 3.2122 |
| lambda 1, eta 1.2e-3 | 5 | 15.4 | 69 | 0.68 | 17917 | 3.1604 |
| lambda 1, eta 2.4e-3 | 1 | 18.3 | 27 | 0.59 | 20798 | 3.1821 |
| lambda 2, eta 3e-4 | 3 | 175.0 | 184 | 0.82 | 18353 | 3.3422 |
| lambda 1 -> 0.1 at 1250 | 5 | 72.3 | 164 | 0.78 | 17079 | 3.2157 |
| lambda 1 -> 0.1 at 2000 | 5 | 61.3 | 156 | 0.75 | 17607 | 3.2033 |
| lambda 0.1 -> 1 at 2000 | 5 | 82.5 | 186 | 0.84 | 15945 | 3.2666 |
| lambda 0.1, WSD | 3 | 52.2 | 164 | 0.68 | 13591 | 3.2084 |
| lambda 1, WSD | 3 | 20.3 | 77 | 0.60 | 18135 | 3.1837 |

Weight norms at the final checkpoint (Frobenius norm over all matrices of a kind, mean over seeds):

| run group | embedding | attention | MLP | unembedding | all |
|---|---|---|---|---|---|
| lambda 0.1, eta 6e-4 | 182.3 | 108.9 | 192.1 | 237.1 | 371.7 |
| lambda 0.1, eta 1.2e-3 | 272.7 | 158.5 | 289.3 | 291.3 | 517.7 |
| lambda 0.1, eta 2.4e-3 | 431.6 | 255.2 | 475.5 | 416.7 | 806.9 |
| lambda 0.1, eta 4.8e-3 | 628.7 | 396.4 | 724.4 | 597.4 | 1197.5 |
| lambda 0.5, eta 1.2e-3 | 150.0 | 95.0 | 163.4 | 172.4 | 296.6 |
| lambda 1, eta 3e-4 | 78.9 | 56.4 | 89.3 | 159.2 | 206.6 |
| lambda 1, eta 6e-4 | 78.6 | 57.2 | 86.9 | 136.3 | 188.6 |
| lambda 1, eta 1.2e-3 | 91.0 | 66.0 | 103.9 | 120.0 | 194.5 |
| lambda 1, eta 2.4e-3 | 104.5 | 74.0 | 123.3 | 123.8 | 216.7 |
| lambda 2, eta 3e-4 | 45.6 | 39.4 | 52.9 | 130.3 | 153.0 |
| lambda 1 -> 0.1 at 1250 | 145.8 | 91.0 | 154.4 | 207.0 | 310.2 |
| lambda 1 -> 0.1 at 2000 | 120.9 | 79.2 | 129.6 | 181.4 | 265.7 |
| lambda 0.1 -> 1 at 2000 | 112.7 | 72.7 | 122.0 | 165.9 | 245.8 |
| lambda 0.1, WSD | 222.3 | 130.1 | 232.9 | 257.8 | 432.5 |
| lambda 1, WSD | 93.0 | 64.6 | 102.3 | 123.6 | 196.3 |

## Thresholds other than 0.5, and a threshold-free concentration

k at each threshold of min(necessity, sufficiency), geometric mean over template seeds 0-3 and then over seeds. Concentration: mean of min(necessity, sufficiency) over k = 16-256, higher = fewer neurons carry the effect.

| lambda | eta | n | k at 0.3 | k at 0.4 | k at 0.5 | k at 0.6 | k at 0.7 | concentration |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 6e-4 | 5 | 13.4 | 28.7 | 62.9 | 125.5 | 232.8 | 0.509 |
| 0.1 | 1.2e-3 | 3 | 9.2 | 15.3 | 29.4 | 66.6 | 146.3 | 0.593 |
| 0.1 | 2.4e-3 | 3 | 7.1 | 10.8 | 17.4 | 33.0 | 82.8 | 0.662 |
| 0.1 | 4.8e-3 | 5 | 8.2 | 11.1 | 15.8 | 23.0 | 42.8 | 0.720 |
| 0.5 | 1.2e-3 | 3 | 5.5 | 8.6 | 13.0 | 22.1 | 52.9 | 0.711 |
| 1 | 3e-4 | 3 | 51.9 | 102.5 | 176.9 | 278.9 | 422.0 | 0.356 |
| 1 | 6e-4 | 5 | 7.3 | 11.8 | 22.5 | 48.5 | 116.2 | 0.625 |
| 1 | 1.2e-3 | 5 | 6.9 | 9.0 | 11.9 | 17.2 | 32.5 | 0.759 |
| 1 | 2.4e-3 | 1 | 7.6 | 10.6 | 14.6 | 21.8 | 34.9 | 0.731 |
| 2 | 3e-4 | 3 | 21.0 | 62.9 | 136.6 | 242.3 | 398.1 | 0.404 |

- eta 6e-4 at both: ratio lambda 0.1 / lambda 1 by threshold, 0.3: 1.82, 0.4: 2.44, 0.5: 2.80, 0.6: 2.59, 0.7: 2.00; concentration lambda 1 minus lambda 0.1 +0.116.
- tuned eta at each: ratio lambda 0.1 / lambda 1 by threshold, 0.3: 1.18, 0.4: 1.23, 0.5: 1.33, 0.6: 1.33, 0.7: 1.32; concentration lambda 1 minus lambda 0.1 +0.039.

