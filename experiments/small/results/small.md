# A third model size (90M parameters)

8 runs at 90M parameters and λ = 0.1. Reference: 21 runs at 153M and 6 at 371M, both at λ = 0.1. The learning rates the three sizes share: 6e-4, 2.4e-3, 4.8e-3 (6 runs at 90M, 15 runs at 153M, 6 runs at 371M). Final checkpoint (step 4768). Rule index: geometric mean of k on dn, gender, bracket, greater-than.

## The runs

| run | final loss | rule index | dn | gender | bracket | greater-than | SVA-PP | SVA-RC | verb (k_cap) | fact index (k_cap) | fact ceiling |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `d576_s1_wd0.1_lr6e-4` | 3.4224 | 132 | 124 | 137 | 65 | 270 | 22 | 35 | 550 | 469 | 0.97 |
| `d576_s2_wd0.1_lr6e-4` | 3.4134 | 119 | 184 | 141 | 62 | 122 | 54 | 68 | 429 | 347 | 0.98 |
| `d576_s1_wd0.1_lr2.4e-3` | 3.2978 | 37 | 36 | 47 | 32 | 34 | 9.4 | 10 | 18 | 244 | 0.96 |
| `d576_s2_wd0.1_lr2.4e-3` | 3.2955 | 42 | 54 | 50 | 15 | 75 | 12 | 11 | 25 | 239 | 0.98 |
| `d576_s1_wd0.1_lr4.8e-3` | 3.3004 | 33 | 19 | 72 | 22 | 41 | 11 | 11 | 80 | 338 | 0.60 |
| `d576_s2_wd0.1_lr4.8e-3` | 3.2959 | 32 | 14 | 69 | 22 | 51 | 13 | 15 | 68 | 471 | 0.49 |
| `d576_s1_wd0.1_lr9.6e-3` | 3.3131 | 9.9 | 24 | 1.1 | 27 | 14 | 7.9 | 10 | 124 | 406 | 0.56 |
| `d576_s2_wd0.1_lr9.6e-3` | 3.3058 | 7.3 | 14 | 1.3 | 11 | 14 | 11 | 13 | 70 | 405 | 0.54 |

Lowest accuracy over the four template seeds (clean and corrupted prompts):

| run | dn | gender | bracket | verb | capital | language | city | capital4 | continent |
|---|---|---|---|---|---|---|---|---|---|
| `d576_s1_wd0.1_lr6e-4` | 0.89 | 0.97 | 1.00 | 1.00 | 1.00 | 0.96 | 0.97 | 1.00 | 0.68 |
| `d576_s2_wd0.1_lr6e-4` | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 | 0.99 | 1.00 | 0.75 |
| `d576_s1_wd0.1_lr2.4e-3` | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 1.00 | 0.93 |
| `d576_s2_wd0.1_lr2.4e-3` | 0.89 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 0.91 |
| `d576_s1_wd0.1_lr4.8e-3` | 0.92 | 0.96 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0.95 |
| `d576_s2_wd0.1_lr4.8e-3` | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 1.00 | 0.92 |
| `d576_s1_wd0.1_lr9.6e-3` | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 0.98 |
| `d576_s2_wd0.1_lr9.6e-3` | 0.89 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0.97 |

`d576_s1_wd0.1_lr6e-4`: continent fails the gate (0.68).

`d576_s2_wd0.1_lr4.8e-3`: capital has no k50; city has no k50.

`d576_s2_wd0.1_lr6e-4`: continent fails the gate (0.75).

## By learning rate, the three sizes

Means over the runs of a cell (geometric for the neuron counts); the number of runs in brackets.

| final loss | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| 90M | 3.4179 (2) | 3.2966 (2) | 3.2982 (2) | 3.3094 (2) |
| 153M | 3.2652 (5) | 3.1598 (5) | 3.1579 (5) | 3.1846 (3) |
| 371M | 3.0688 (2) | 2.9789 (2) | 2.9905 (2) | — |

| rule index | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| 90M | 125 (2) | 39 (2) | 33 (2) | 8.5 (2) |
| 153M | 164 (5) | 52 (5) | 20 (5) | 8.3 (3) |
| 371M | 315 (2) | 59 (2) | 17 (2) | — |

| fact index (k_cap) | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| 90M | 403 (2) | 241 (2) | 399 (2) | 406 (2) |
| 153M | 559 (5) | 524 (5) | 334 (5) | 208 (3) |
| 371M | 1,402 (2) | 531 (2) | 301 (2) | — |

| fact ceiling | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| 90M | 0.98 (2) | 0.97 (2) | 0.54 (2) | 0.55 (2) |
| 153M | 0.99 (5) | 0.74 (5) | 0.73 (5) | 0.65 (3) |
| 371M | 0.95 (2) | 0.89 (2) | 0.83 (2) | — |

Rule index as a share of the MLP neurons (13,824, 24,576 and 55,296): η = 6e-4: 0.90%, 0.67%, 0.57%; η = 2.4e-3: 0.28%, 0.21%, 0.11%; η = 4.8e-3: 0.24%, 0.08%, 0.03% (90M, 153M, 371M).

## 1. Does the rule circuit shrink with the learning rate at 90M?

Slope of ln(rule index) on ln η over the new runs at the shared learning rates: **-0.67 (-0.88 to -0.46; 6 runs)**.

**Holds** (rule: the 95% interval is below zero).

Over every learning rate of the new runs: -0.89 (-1.16 to -0.62; 8 runs). At 153M over the same learning rates: -1.05 (-1.18 to -0.92; 18 runs).

The new runs from the largest rule index to the smallest: η = 6e-4 (seed 1, 132), η = 6e-4 (seed 2, 119), η = 2.4e-3 (seed 2, 42), η = 2.4e-3 (seed 1, 37), η = 4.8e-3 (seed 1, 33), η = 4.8e-3 (seed 2, 32), η = 9.6e-3 (seed 1, 9.9), η = 9.6e-3 (seed 2, 7.3). They are in the order of the learning rate.

## 2. Does the slope of the rule circuit steepen with model size?

Slope of ln(rule index) on ln η at the shared learning rates: 90M -0.67 (-0.88 to -0.46; 6 runs); 153M -0.98 (-1.15 to -0.82; 15 runs); 371M -1.38 (-1.64 to -1.13; 6 runs).

One fit of the three sizes, ln k = a(size) + (b + c·x)·ln η with x = ln(parameters outside the embeddings, relative to 153M): **c = -0.34 (-0.49 to -0.19; 27 runs)**. Per doubling of the parameters the slope changes by -0.24.

The step from 90M to 153M by itself: slope at 153M minus slope at 90M over the learning rates the two share (6e-4, 2.4e-3, 4.8e-3, 9.6e-3): **-0.16 (-0.40 to +0.08)**.

**In the order of the sizes, the lower step not resolved** (rule a: the interval of c is below zero and the three slopes are in order; the difference between 90M and 153M has zero in its interval).

Differences between pairs at the shared learning rates, each from one fit of the two: 153M minus 90M -0.31 (-0.59 to -0.03); 371M minus 153M -0.40 (-0.69 to -0.12); 371M minus 90M -0.71 (-0.99 to -0.44).

Without gender (no rule): slopes 90M -0.76 (-0.92 to -0.61; 6 runs); 153M -0.89 (-1.05 to -0.73; 15 runs); 371M -1.14 (-1.31 to -0.97; 6 runs); c = -0.18 (-0.31 to -0.05; 27 runs).

## 3. Do fact circuits follow the learning rate more in larger models?

Slope of ln(fact index (k_cap)) on ln η at the shared learning rates: 90M -0.06 (-0.49 to +0.37; 6 runs); 153M -0.22 (-0.33 to -0.11; 15 runs); 371M -0.73 (-0.85 to -0.62; 6 runs).

One fit of the three sizes, ln k = a(size) + (b + c·x)·ln η with x = ln(parameters outside the embeddings, relative to 153M): **c = -0.34 (-0.47 to -0.20; 27 runs)**. Per doubling of the parameters the slope changes by -0.23.

The step from 90M to 153M by itself: slope at 153M minus slope at 90M over the learning rates the two share (6e-4, 2.4e-3, 4.8e-3, 9.6e-3): **-0.34 (-0.56 to -0.13)**.

**Holds at each step** (rule b: the slope at 153M is steeper than at 90M, with the interval of the difference below zero; and the interval of c is below zero).

Differences between pairs at the shared learning rates, each from one fit of the two: 153M minus 90M -0.16 (-0.42 to +0.10); 371M minus 153M -0.51 (-0.70 to -0.33); 371M minus 90M -0.68 (-1.05 to -0.31).

Fact ceiling by learning rate: 90M 0.98, 0.97, 0.54; 153M 0.99, 0.74, 0.73; 371M 0.95, 0.89, 0.83 (η = 6e-4, 2.4e-3, 4.8e-3).

## 4. Is it the loss, at 90M? The two highest learning rates

**η = 4.8e-3 against η = 9.6e-3.** Final loss at η = 9.6e-3 minus that at η = 4.8e-3, by seed: +0.0126 (seed 1), +0.0099 (seed 2).

Rule index: 33, 32 at η = 4.8e-3 and 9.9, 7.3 at η = 9.6e-3; ratio of the geometric means 3.84×. Every run at the higher learning rate is below every run at the lower one.

Condition (the loss is worse at the higher learning rate in every seed): met. **Holds** (rule: every run at the higher learning rate has a smaller rule index than every run at the lower one).

## 5. By task (no rule)

Slope of ln k on ln η at the shared learning rates, and how it changes with size (c of the fit of section 2).

| measure | 90M | 153M | 371M | c |
|---|---|---|---|---|
| rule index | -0.67 (-0.88 to -0.46; 6 runs) | -0.98 (-1.15 to -0.82; 15 runs) | -1.38 (-1.64 to -1.13; 6 runs) | -0.34 (-0.49 to -0.19; 27 runs) |
| rule index without gender | -0.76 (-0.92 to -0.61; 6 runs) | -0.89 (-1.05 to -0.73; 15 runs) | -1.14 (-1.31 to -0.97; 6 runs) | -0.18 (-0.31 to -0.05; 27 runs) |
| dn | -1.05 (-1.40 to -0.70; 6 runs) | -0.74 (-0.94 to -0.54; 15 runs) | -0.94 (-1.29 to -0.58; 6 runs) | +0.03 (-0.18 to +0.24; 27 runs) |
| gender | -0.39 (-0.84 to +0.06; 6 runs) | -1.25 (-1.68 to -0.83; 15 runs) | -2.13 (-2.83 to -1.43; 6 runs) | -0.82 (-1.20 to -0.44; 27 runs) |
| bracket | -0.54 (-0.97 to -0.11; 6 runs) | -0.99 (-1.28 to -0.70; 15 runs) | -1.35 (-1.77 to -0.93; 6 runs) | -0.38 (-0.64 to -0.11; 27 runs) |
| greater-than | -0.70 (-1.29 to -0.11; 6 runs) | -0.94 (-1.27 to -0.62; 15 runs) | -1.12 (-1.33 to -0.92; 6 runs) | -0.20 (-0.49 to +0.09; 27 runs) |
| SVA-PP | -0.58 (-1.13 to -0.02; 6 runs) | -0.67 (-0.89 to -0.45; 15 runs) | -0.84 (-1.39 to -0.28; 6 runs) | -0.13 (-0.37 to +0.11; 27 runs) |
| SVA-RC | -0.71 (-1.30 to -0.12; 6 runs) | -0.79 (-1.11 to -0.48; 15 runs) | -1.00 (-1.59 to -0.41; 6 runs) | -0.14 (-0.45 to +0.17; 27 runs) |
| verb (k_cap) | -1.10 (-2.51 to +0.31; 6 runs) | -0.72 (-1.01 to -0.44; 15 runs) | -1.07 (-1.74 to -0.40; 6 runs) | -0.02 (-0.44 to +0.40; 27 runs) |
| fact index (k_cap) | -0.06 (-0.49 to +0.37; 6 runs) | -0.22 (-0.33 to -0.11; 15 runs) | -0.73 (-0.85 to -0.62; 6 runs) | -0.34 (-0.47 to -0.20; 27 runs) |
| capital (k_cap) | -0.02 (-0.54 to +0.50; 6 runs) | -0.20 (-0.32 to -0.08; 15 runs) | -0.74 (-0.86 to -0.62; 6 runs) | -0.36 (-0.51 to -0.20; 27 runs) |
| language (k_cap) | +0.00 (-0.46 to +0.47; 6 runs) | -0.19 (-0.30 to -0.08; 15 runs) | -0.68 (-0.85 to -0.50; 6 runs) | -0.33 (-0.48 to -0.19; 27 runs) |
| city (k_cap) | -0.15 (-0.47 to +0.17; 6 runs) | -0.26 (-0.39 to -0.13; 15 runs) | -0.78 (-0.92 to -0.65; 6 runs) | -0.32 (-0.45 to -0.18; 27 runs) |

Geometric mean by learning rate (90M, then 153M and 371M in brackets):

| measure | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| rule index | 125 (164, 315) | 39 (52, 59) | 33 (20, 17) | 8.5 (8.3, —) |
| dn | 151 (216, 311) | 44 (77, 88) | 16 (46, 44) | 18 (17, —) |
| gender | 139 (150, 293) | 48 (46, 29) | 70 (9.6, 3.0) | 1.2 (2.4, —) |
| bracket | 64 (113, 181) | 22 (33, 44) | 22 (14, 9.7) | 18 (5.6, —) |
| greater-than | 182 (197, 595) | 50 (60, 113) | 46 (27, 59) | 14 (21, —) |
| SVA-PP | 35 (63, 130) | 11 (24, 28) | 12 (16, 25) | 9.4 (11, —) |
| SVA-RC | 49 (97, 212) | 10 (29, 35) | 13 (19, 29) | 11 (12, —) |
| verb (k_cap) | 485 (568, 1,189) | 21 (268, 465) | 74 (119, 112) | 93 (49, —) |
| fact index (k_cap) | 403 (559, 1,402) | 241 (524, 531) | 399 (334, 301) | 406 (208, —) |

## 6. Added after the results (no rule)

**The step from 90M to 153M under other choices.** Slope at 153M minus slope at 90M, over the four learning rates the two share and over the three all sizes share:

| measure | 90M, four η | 153M, four η | difference, four η | difference, three η |
|---|---|---|---|---|
| rule index | -0.89 (-1.16 to -0.62; 8 runs) | -1.05 (-1.18 to -0.92; 18 runs) | -0.16 (-0.40 to +0.08) | -0.31 (-0.59 to -0.03) |
| rule index without gender | -0.72 (-0.87 to -0.57; 8 runs) | -0.92 (-1.05 to -0.80; 18 runs) | -0.21 (-0.41 to -0.00) | -0.13 (-0.39 to +0.13) |
| dn | -0.83 (-1.15 to -0.51; 8 runs) | -0.86 (-1.02 to -0.69; 18 runs) | -0.02 (-0.32 to +0.27) | +0.31 (-0.05 to +0.66) |
| gender | -1.42 (-2.54 to -0.29; 8 runs) | -1.44 (-1.78 to -1.10; 18 runs) | -0.02 (-0.80 to +0.76) | -0.86 (-1.57 to -0.16) |
| bracket | -0.46 (-0.78 to -0.13; 8 runs) | -1.06 (-1.29 to -0.83; 18 runs) | -0.60 (-0.98 to -0.22) | -0.44 (-0.94 to +0.06) |
| greater-than | -0.86 (-1.22 to -0.51; 8 runs) | -0.86 (-1.11 to -0.61; 18 runs) | +0.00 (-0.41 to +0.41) | -0.24 (-0.83 to +0.34) |
| SVA-PP | -0.46 (-0.79 to -0.14; 8 runs) | -0.65 (-0.82 to -0.48; 18 runs) | -0.19 (-0.49 to +0.11) | -0.09 (-0.52 to +0.33) |
| SVA-RC | -0.52 (-0.90 to -0.14; 8 runs) | -0.77 (-1.00 to -0.54; 18 runs) | -0.25 (-0.65 to +0.15) | -0.08 (-0.65 to +0.49) |
| dn, gender, bracket at threshold 0.3 | -0.91 (-1.03 to -0.78; 8 runs) | -1.08 (-1.22 to -0.95; 18 runs) | -0.18 (-0.39 to +0.04) | -0.23 (-0.53 to +0.06) |
| dn, gender, bracket at threshold 0.4 | -0.94 (-1.15 to -0.73; 8 runs) | -1.13 (-1.26 to -1.00; 18 runs) | -0.18 (-0.41 to +0.04) | -0.32 (-0.64 to -0.01) |
| dn, gender, bracket at threshold 0.5 | -0.90 (-1.20 to -0.61; 8 runs) | -1.12 (-1.29 to -0.95; 18 runs) | -0.21 (-0.51 to +0.08) | -0.33 (-0.67 to +0.01) |
| dn, gender, bracket at threshold 0.6 | -0.62 (-0.85 to -0.39; 8 runs) | -1.00 (-1.22 to -0.78; 18 runs) | -0.38 (-0.73 to -0.02) | -0.26 (-0.60 to +0.08) |

dn, gender and bracket at other thresholds, slopes at the shared learning rates (90M, 153M, 371M) and c: 0.3: -0.93, -1.16, -1.39, c = -0.22 (-0.37 to -0.07); 0.4: -0.81, -1.13, -1.46, c = -0.31 (-0.47 to -0.14); 0.5: -0.66, -0.99, -1.47, c = -0.39 (-0.57 to -0.21); 0.6: -0.49, -0.75, -1.28, c = -0.38 (-0.58 to -0.18).

**Rule 4 without gender.** Index of dn, bracket and greater-than: 26, 25 at η = 4.8e-3 and 21, 13 at η = 9.6e-3; ratio 1.54×. gender by itself: 72, 69 and 1.1, 1.3.

**The count against the size of the model, at each learning rate.** Geometric means, and the exponent p of count ∝ (MLP neurons)^p from a fit over the runs of the sizes that have the learning rate:

| rule index | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| 90M | 125 | 39 | 33 | 8.5 |
| 153M | 164 | 52 | 20 | 8.3 |
| 371M | 315 | 59 | 17 | — |
| exponent p | +0.68 (+0.40 to +0.96) | +0.28 (+0.05 to +0.52) | -0.46 (-0.93 to +0.01) | -0.05 (-1.11 to +1.02) |

| rule index without gender | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| 90M | 120 | 37 | 25 | 16 |
| 153M | 169 | 53 | 26 | 13 |
| 371M | 322 | 76 | 29 | — |
| exponent p | +0.72 (+0.39 to +1.05) | +0.51 (+0.24 to +0.79) | +0.11 (-0.28 to +0.50) | -0.47 (-2.16 to +1.23) |

| SVA-PP | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| 90M | 35 | 11 | 12 | 9.4 |
| 153M | 63 | 24 | 16 | 11 |
| 371M | 130 | 28 | 25 | — |
| exponent p | +0.94 (+0.49 to +1.40) | +0.64 (-0.19 to +1.48) | +0.56 (+0.09 to +1.02) | +0.19 (-1.48 to +1.86) |

| fact index (k_cap) | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| 90M | 403 | 241 | 399 | 406 |
| 153M | 559 | 524 | 334 | 208 |
| 371M | 1,402 | 531 | 301 | — |
| exponent p | +0.92 (+0.60 to +1.25) | +0.51 (+0.07 to +0.94) | -0.19 (-0.39 to -0.00) | -1.16 (-2.26 to -0.06) |

**The fact circuits at fixed thresholds.** Geometric mean over capital, language and city of the smallest k at which the curve reaches the threshold (runs with a value in brackets):

| threshold 0.3 | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| 90M | 172 (2) | 101 (2) | 555 (2) | 550 (2) |
| 153M | 209 (5) | 306 (5) | 196 (5) | 167 (3) |
| 371M | 597 (2) | 244 (2) | 146 (2) | — |

Slopes at the shared learning rates: 90M +0.43 (-0.66 to +1.51; 6 runs); 153M +0.01 (-0.16 to +0.19; 15 runs); 371M -0.67 (-0.82 to -0.53; 6 runs). c = -0.53 (-0.81 to -0.26; 27 runs). 153M minus 90M over four learning rates: -0.57 (-0.94 to -0.20).

| threshold 0.4 | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| 90M | 279 (2) | 168 (2) | 1,538 (2) | 1,557 (2) |
| 153M | 360 (5) | 651 (5) | 437 (5) | 473 (3) |
| 371M | 999 (2) | 418 (2) | 276 (2) | — |

Slopes at the shared learning rates: 90M +0.65 (-0.66 to +1.96; 6 runs); 153M +0.14 (-0.04 to +0.32; 15 runs); 371M -0.62 (-0.76 to -0.48; 6 runs). c = -0.61 (-0.93 to -0.30; 27 runs). 153M minus 90M over four learning rates: -0.64 (-1.06 to -0.21).

| threshold 0.5 | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 | η = 9.6e-3 |
|---|---|---|---|---|
| 90M | 421 (2) | 257 (2) | 2,377 (1) | 3,892 (2) |
| 153M | 568 (5) | 1,377 (5) | 1,072 (5) | 1,536 (3) |
| 371M | 1,564 (2) | 708 (2) | 503 (2) | — |

Slopes at the shared learning rates: 90M +0.44 (-1.21 to +2.08; 5 runs); 153M +0.35 (+0.17 to +0.54; 15 runs); 371M -0.55 (-0.71 to -0.39; 6 runs). c = -0.53 (-0.84 to -0.21; 26 runs). 153M minus 90M over four learning rates: -0.51 (-0.94 to -0.09).

**The fact ceiling** (mean over the three fact tasks), by run: 90M η = 6e-4: 0.97/0.98, η = 2.4e-3: 0.96/0.98, η = 4.8e-3: 0.60/0.49, η = 9.6e-3: 0.56/0.54; 153M η = 6e-4: 0.99/1.00/1.00/0.99/0.99, η = 1.2e-3: 0.89/0.89/0.91, η = 2.4e-3: 0.72/0.72/0.76/0.79/0.73, η = 4.8e-3: 0.72/0.73/0.76/0.72/0.75, η = 9.6e-3: 0.64/0.65/0.65; 371M η = 6e-4: 0.95/0.95, η = 2.4e-3: 0.90/0.88, η = 4.8e-3: 0.84/0.82.

Slope of ln(fact ceiling) on ln η over every run of a size: 90M -0.24 (-0.40 to -0.08; 8 runs); 153M -0.15 (-0.18 to -0.13; 21 runs); 371M -0.06 (-0.09 to -0.04; 6 runs).

**Spread between seeds:** standard deviation of ln(rule index) within a cell: 0.12 at 90M, 0.31 at 153M, 0.12 at 371M.
