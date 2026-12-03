# A second model size (371M parameters)

6 runs at 371M parameters and λ = 0.1; reference: 21 runs at 153M parameters and λ = 0.1, of which 6 have the seeds and learning rates of the new runs. Final checkpoint (step 4768); measures as in `experiments/edge/`. Rule index: geometric mean of k on dn, gender, bracket, greater-than.

Not in the analysis: `d1152_s1_wd0.1_lr9.6e-3` was stopped (rule 5): stopped by hand 2026-11-13 13:05:59 at step 1150: rule 5 of experiments/size/README.md, validation loss at step 1000 above that of the run at eta 6e-4 with the same seed.

Not in the analysis: `d1152_s2_wd0.1_lr9.6e-3` was stopped (rule 5): stopped by hand 2026-11-13 13:05:59 at step 1020: rule 5 of experiments/size/README.md, validation loss at step 1000 above that of the run at eta 6e-4 with the same seed.

## The runs

| run | final loss | rule index | dn | gender | bracket | greater-than | SVA-PP | SVA-RC | verb (k_cap) | fact index (k_cap) | fact ceiling |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `d1152_s1_wd0.1_lr6e-4` | 3.0709 | 304 | 266 | 281 | 196 | 585 | 124 | 181 | 1,434 | 1,460 | 0.95 |
| `d1152_s2_wd0.1_lr6e-4` | 3.0666 | 325 | 365 | 305 | 166 | 606 | 137 | 248 | 985 | 1,346 | 0.95 |
| `d1152_s1_wd0.1_lr2.4e-3` | 2.9825 | 51 | 69 | 19 | 49 | 107 | 18 | 22 | 420 | 503 | 0.90 |
| `d1152_s2_wd0.1_lr2.4e-3` | 2.9753 | 68 | 112 | 42 | 38 | 120 | 44 | 56 | 514 | 560 | 0.88 |
| `d1152_s1_wd0.1_lr4.8e-3` | 2.9904 | 17 | 57 | 2.3 | 9.1 | 71 | 22 | 26 | 70 | 273 | 0.84 |
| `d1152_s2_wd0.1_lr4.8e-3` | 2.9906 | 16 | 34 | 4.0 | 10 | 49 | 29 | 33 | 178 | 333 | 0.82 |

Lowest accuracy over the four template seeds (clean and corrupted prompts):

| run | dn | gender | bracket | verb | capital | language | city | capital4 | continent |
|---|---|---|---|---|---|---|---|---|---|
| `d1152_s1_wd0.1_lr6e-4` | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0.83 |
| `d1152_s2_wd0.1_lr6e-4` | 0.89 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0.91 |
| `d1152_s1_wd0.1_lr2.4e-3` | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0.91 |
| `d1152_s2_wd0.1_lr2.4e-3` | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0.96 |
| `d1152_s1_wd0.1_lr4.8e-3` | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0.97 |
| `d1152_s2_wd0.1_lr4.8e-3` | 0.91 | 0.96 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0.96 |

`d1152_s1_wd0.1_lr6e-4`: continent fails the gate (0.83).

## By learning rate, both sizes

| η | 371M: runs | final loss | rule index (by run) | 153M, the same seeds: final loss | rule index (by run) | 153M, every seed: runs | final loss | rule index | rule index, 371M over 153M (the same seeds) |
|---|---|---|---|---|---|---|---|---|---|
| 6e-4 | 2 | 3.0688 | 315 (304, 325) | 3.2644 | 156 (130, 187) | 5 | 3.2652 | 164 | 2.02× |
| 2.4e-3 | 2 | 2.9789 | 59 (51, 68) | 3.1609 | 51 (52, 50) | 5 | 3.1598 | 52 | 1.17× |
| 4.8e-3 | 2 | 2.9905 | 17 (17, 16) | 3.1593 | 24 (17, 35) | 5 | 3.1579 | 20 | 0.68× |

## 1. Does the rule circuit shrink with the learning rate at this size?

Slope of ln(rule index) on ln η over the new runs: **-1.38 (-1.64 to -1.13; 6 runs)**.

**Holds** (rule: the 95% interval is below zero). The slope at 153M over 43 runs, -1.09, is outside the interval.

The same fit at 153M: on the runs with the same seeds and learning rates -0.88 (-1.27 to -0.50; 6 runs); on every run at λ = 0.1 -1.05 (-1.20 to -0.90; 21 runs).

The new runs from the largest rule index to the smallest: η = 6e-4 (seed 2, 325), η = 6e-4 (seed 1, 304), η = 2.4e-3 (seed 2, 68), η = 2.4e-3 (seed 1, 51), η = 4.8e-3 (seed 1, 17), η = 4.8e-3 (seed 2, 16). They are in the order of the learning rate.

## 2. Is it the loss? The two highest learning rates

**η = 2.4e-3 against η = 4.8e-3.**

Final loss at η = 4.8e-3 minus that at η = 2.4e-3, by seed: +0.0079 (seed 1), +0.0153 (seed 2).
Rule index: 51, 68 at η = 2.4e-3 and 17, 16 at η = 4.8e-3; ratio of the geometric means 3.56×. Every run at the higher learning rate is below every run at the lower one.

Condition (the loss is worse at the higher learning rate in every seed): met. **Holds** (rule: every run at the higher learning rate has a smaller rule index than every run at the lower one).

## 3. The step below (no rule)

**η = 6e-4 against η = 2.4e-3.**

Final loss at η = 2.4e-3 minus that at η = 6e-4, by seed: -0.0884 (seed 1), -0.0914 (seed 2).
Rule index: 304, 325 at η = 6e-4 and 51, 68 at η = 2.4e-3; ratio of the geometric means 5.31×. Every run at the higher learning rate is below every run at the lower one.

## 4. By task (no rule)

Slope of ln k on ln η, with its 95% interval.

| measure | 371M | 153M, the same seeds and learning rates | 153M, every run at λ = 0.1 |
|---|---|---|---|
| rule index | -1.38 (-1.64 to -1.13; 6 runs) | -0.88 (-1.27 to -0.50; 6 runs) | -1.05 (-1.20 to -0.90; 21 runs) |
| dn | -0.94 (-1.29 to -0.58; 6 runs) | -0.65 (-1.13 to -0.17; 6 runs) | -0.85 (-1.01 to -0.70; 21 runs) |
| gender | -2.13 (-2.83 to -1.43; 6 runs) | -1.25 (-2.60 to +0.10; 6 runs) | -1.41 (-1.74 to -1.08; 21 runs) |
| bracket | -1.35 (-1.77 to -0.93; 6 runs) | -0.88 (-1.57 to -0.19; 6 runs) | -1.07 (-1.33 to -0.81; 21 runs) |
| greater-than | -1.12 (-1.33 to -0.92; 6 runs) | -0.75 (-1.69 to +0.20; 6 runs) | -0.86 (-1.09 to -0.62; 21 runs) |
| SVA-PP | -0.84 (-1.39 to -0.28; 6 runs) | -0.73 (-1.14 to -0.33; 6 runs) | -0.62 (-0.79 to -0.46; 21 runs) |
| SVA-RC | -1.00 (-1.59 to -0.41; 6 runs) | -0.96 (-1.46 to -0.47; 6 runs) | -0.75 (-0.95 to -0.54; 21 runs) |
| verb (k_cap) | -1.07 (-1.74 to -0.40; 6 runs) | -0.77 (-1.16 to -0.38; 6 runs) | -0.81 (-1.08 to -0.55; 21 runs) |
| fact index (k_cap) | -0.73 (-0.85 to -0.62; 6 runs) | -0.15 (-0.43 to +0.12; 6 runs) | -0.33 (-0.43 to -0.22; 21 runs) |

Geometric mean by learning rate, 371M (153M with the same seeds in brackets):

| measure | η = 6e-4 | η = 2.4e-3 | η = 4.8e-3 |
|---|---|---|---|
| rule index | 315 (156) | 59 (51) | 17 (24) |
| dn | 311 (206) | 88 (56) | 44 (59) |
| gender | 293 (147) | 29 (52) | 3.0 (9.3) |
| bracket | 181 (127) | 44 (41) | 9.7 (20) |
| greater-than | 595 (154) | 113 (57) | 59 (32) |
| SVA-PP | 130 (59) | 28 (18) | 25 (13) |
| SVA-RC | 212 (101) | 35 (19) | 29 (15) |
| verb (k_cap) | 1,189 (578) | 465 (276) | 112 (107) |
| fact index (k_cap) | 1,402 (504) | 531 (531) | 301 (341) |
| fact ceiling | 0.95 (0.99) | 0.89 (0.72) | 0.83 (0.73) |

## 5. Added after the results: the two sizes compared (no rule)

The 153M column is every run at λ = 0.1 at the learning rates of the new runs (15 runs, five seeds). The difference is the slope at 371M minus that at 153M, with its 95% interval, from one fit of both sizes.

| measure | 371M | 153M at the same learning rates | difference | difference, the same seeds only |
|---|---|---|---|---|
| rule index | -1.38 (-1.64 to -1.13; 6 runs) | -0.98 (-1.15 to -0.82; 15 runs) | -0.40 (-0.69 to -0.12) | -0.50 (-0.88 to -0.12) |
| rule index without gender | -1.14 (-1.31 to -0.97; 6 runs) | -0.89 (-1.05 to -0.73; 15 runs) | -0.25 (-0.51 to +0.02) | -0.38 (-0.63 to -0.12) |
| dn | -0.94 (-1.29 to -0.58; 6 runs) | -0.74 (-0.94 to -0.54; 15 runs) | -0.19 (-0.55 to +0.16) | -0.28 (-0.78 to +0.21) |
| gender | -2.13 (-2.83 to -1.43; 6 runs) | -1.25 (-1.68 to -0.83; 15 runs) | -0.87 (-1.62 to -0.13) | -0.88 (-2.14 to +0.38) |
| bracket | -1.35 (-1.77 to -0.93; 6 runs) | -0.99 (-1.28 to -0.70; 15 runs) | -0.36 (-0.86 to +0.13) | -0.47 (-1.14 to +0.20) |
| greater-than | -1.12 (-1.33 to -0.92; 6 runs) | -0.94 (-1.27 to -0.62; 15 runs) | -0.18 (-0.71 to +0.35) | -0.38 (-1.18 to +0.43) |
| SVA-PP | -0.84 (-1.39 to -0.28; 6 runs) | -0.67 (-0.89 to -0.45; 15 runs) | -0.17 (-0.59 to +0.26) | -0.10 (-0.67 to +0.46) |
| SVA-RC | -1.00 (-1.59 to -0.41; 6 runs) | -0.79 (-1.11 to -0.48; 15 runs) | -0.21 (-0.78 to +0.36) | -0.04 (-0.68 to +0.60) |
| verb (k_cap) | -1.07 (-1.74 to -0.40; 6 runs) | -0.72 (-1.01 to -0.44; 15 runs) | -0.35 (-0.89 to +0.19) | -0.30 (-0.95 to +0.34) |
| fact index (k_cap) | -0.73 (-0.85 to -0.62; 6 runs) | -0.22 (-0.33 to -0.11; 15 runs) | -0.51 (-0.70 to -0.33) | -0.58 (-0.82 to -0.33) |
| capital (k_cap) | -0.74 (-0.86 to -0.62; 6 runs) | -0.20 (-0.32 to -0.08; 15 runs) | -0.54 (-0.74 to -0.34) | -0.62 (-0.88 to -0.36) |
| language (k_cap) | -0.68 (-0.85 to -0.50; 6 runs) | -0.19 (-0.30 to -0.08; 15 runs) | -0.48 (-0.68 to -0.29) | -0.58 (-0.83 to -0.34) |
| city (k_cap) | -0.78 (-0.92 to -0.65; 6 runs) | -0.26 (-0.39 to -0.13; 15 runs) | -0.52 (-0.73 to -0.31) | -0.53 (-0.81 to -0.25) |

Geometric mean by learning rate, and the factor per doubling of the learning rate between neighboring cells:

| measure | 371M, η = 6e-4 | 371M, η = 2.4e-3 | 371M, η = 4.8e-3 | per doubling | 153M, η = 6e-4 | 153M, η = 2.4e-3 | 153M, η = 4.8e-3 | per doubling |
|---|---|---|---|---|---|---|---|---|
| rule index | 315 | 59 | 17 | 2.30×, 3.56× | 164 | 52 | 20 | 1.78×, 2.55× |
| rule index without gender | 322 | 76 | 29 | 2.06×, 2.57× | 169 | 53 | 26 | 1.78×, 2.06× |
| fact index (k_cap) | 1,402 | 531 | 301 | 1.63×, 1.76× | 559 | 524 | 334 | 1.03×, 1.57× |

Rule index as a share of the MLP neurons (55,296 at 371M, 24,576 at 153M): η = 6e-4: 0.57% against 0.67%; η = 2.4e-3: 0.11% against 0.21%; η = 4.8e-3: 0.03% against 0.08%.

Fact tasks, k_cap and ceiling by learning rate (371M, then 153M at every seed):

| task | 371M, η = 6e-4 | 371M, η = 2.4e-3 | 371M, η = 4.8e-3 | 153M, η = 6e-4 | 153M, η = 2.4e-3 | 153M, η = 4.8e-3 |
|---|---|---|---|---|---|---|
| capital | 1,506 / 0.96 | 545 / 0.89 | 321 / 0.82 | 580 / 1.00 | 547 / 0.74 | 359 / 0.72 |
| language | 1,203 / 0.97 | 561 / 0.89 | 283 / 0.84 | 538 / 1.00 | 515 / 0.75 | 342 / 0.74 |
| city | 1,521 / 0.92 | 490 / 0.89 | 301 / 0.83 | 561 / 0.99 | 510 / 0.73 | 303 / 0.74 |

Other thresholds. k50 is the smallest k where min(necessity, sufficiency) reaches 0.5. The same with 0.3, 0.4 and 0.6, for the three rule tasks scored with `task_k50.py` (dn, gender, bracket; geometric mean) and for the three fact tasks (a fixed threshold instead of half of the ceiling):

| measure | 371M | 153M at the same learning rates | difference |
|---|---|---|---|
| dn, gender, bracket, threshold 0.3 | -1.39 (-1.61 to -1.18; 6 runs) | -1.16 (-1.34 to -0.99; 15 runs) | -0.23 (-0.53 to +0.06) |
| dn, gender, bracket, threshold 0.4 | -1.46 (-1.71 to -1.21; 6 runs) | -1.13 (-1.32 to -0.94; 15 runs) | -0.33 (-0.65 to -0.01) |
| dn, gender, bracket, threshold 0.5 | -1.47 (-1.83 to -1.11; 6 runs) | -0.99 (-1.20 to -0.79; 15 runs) | -0.48 (-0.84 to -0.11) |
| dn, gender, bracket, threshold 0.6 | -1.28 (-1.79 to -0.76; 6 runs) | -0.75 (-0.95 to -0.56; 15 runs) | -0.52 (-0.91 to -0.14) |
| capital, language, city, threshold 0.3 | -0.67 (-0.82 to -0.53; 6 runs) | +0.01 (-0.16 to +0.19; 15 runs) | -0.69 (-0.97 to -0.41) |
| capital, language, city, threshold 0.4 | -0.62 (-0.76 to -0.48; 6 runs) | +0.14 (-0.04 to +0.32; 15 runs) | -0.76 (-1.05 to -0.47) |
| capital, language, city, threshold 0.5 | -0.55 (-0.71 to -0.39; 6 runs) | +0.35 (+0.17 to +0.54; 15 runs) | -0.90 (-1.20 to -0.60) |
| capital, language, city, threshold 0.6 | -0.40 (-0.59 to -0.21; 6 runs) | +0.62 (+0.44 to +0.80; 15 runs) | -1.02 (-1.32 to -0.72) |

Spread of ln(rule index) between seeds of a cell: 0.12 at 371M (two seeds), 0.24 at 153M (five seeds).
