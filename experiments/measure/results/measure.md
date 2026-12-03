# What the neuron count measures

Scored: 8 runs at 90M, 21 runs at 153M, 6 runs at 371M, 10 public models. Template seeds 0 and 1; a run's value on a task is the geometric mean over them, its index the geometric mean over `dn`, `gender` and `bracket`. Cells are geometric means over seeds.

## 1. Neurons, by ranking (153M)

| ranking | η = 0.0006 | η = 0.0012 | η = 0.0024 | η = 0.0048 | η = 0.0096 | slope of ln index on ln η |
|---|---|---|---|---|---|---|
| `attr` | 157 | 77 | 50 | 19 | 6.1 | -1.11 (-1.30 to -0.92; 21 runs) |
| `exact` | 102 | 65 | 51 | 19 | 7.4 | -0.90 (-1.10 to -0.70; 21 runs) |
| `mask` | 73 | 46 | 36 | 14 | 5.3 | -0.89 (-1.08 to -0.71; 21 runs) |
| `best` | 73 | 46 | 36 | 14 | 5.3 | -0.89 (-1.08 to -0.71; 21 runs) |

| task | ranking | η = 0.0006 | η = 0.0012 | η = 0.0024 | η = 0.0048 | η = 0.0096 | slope |
|---|---|---|---|---|---|---|---|
| `dn` | `attr` | 221 | 131 | 81 | 47 | 17 | -0.86 (-1.02 to -0.70; 21 runs) |
| `dn` | `exact` | 173 | 138 | 112 | 64 | 29 | -0.59 (-0.81 to -0.38; 21 runs) |
| `dn` | `mask` | 98 | 64 | 50 | 28 | 12 | -0.70 (-0.86 to -0.55; 21 runs) |
| `dn` | `best` | 98 | 64 | 50 | 28 | 12 | -0.70 (-0.86 to -0.55; 21 runs) |
| `gender` | `attr` | 148 | 51 | 45 | 9.4 | 2.4 | -1.41 (-1.74 to -1.07; 21 runs) |
| `gender` | `exact` | 106 | 42 | 42 | 8.9 | 2.4 | -1.28 (-1.61 to -0.95; 21 runs) |
| `gender` | `mask` | 83 | 38 | 37 | 8.3 | 2.3 | -1.21 (-1.53 to -0.90; 21 runs) |
| `gender` | `best` | 83 | 38 | 37 | 8.3 | 2.3 | -1.21 (-1.53 to -0.90; 21 runs) |
| `bracket` | `attr` | 118 | 69 | 35 | 15 | 5.7 | -1.07 (-1.33 to -0.81; 21 runs) |
| `bracket` | `exact` | 58 | 46 | 28 | 12 | 5.9 | -0.82 (-1.08 to -0.56; 21 runs) |
| `bracket` | `mask` | 47 | 41 | 26 | 12 | 5.6 | -0.76 (-1.01 to -0.51; 21 runs) |
| `bracket` | `best` | 47 | 41 | 26 | 12 | 5.6 | -0.76 (-1.01 to -0.51; 21 runs) |

**Rule A: not the ranking.** b_attr = -1.11 (-1.30 to -0.92; 21 runs); b_best = -0.89 (-1.08 to -0.71; 21 runs); half of b_attr is -0.56.

Over 126 units: `exact` / `attr` = 0.91, `mask` / `attr` = 0.65 (geometric means); `exact` is the larger in 38, `mask` in 1. By learning rate, `mask` / `attr`: 0.0006: 0.46, 0.0012: 0.60, 0.0024: 0.72, 0.0048: 0.75, 0.0096: 0.86. The learned mask itself (logit above 0) has a median of 56 neurons and keeps min(necessity, sufficiency) at a median of 0.60 on the measuring pairs.

## 2. Directions

**90M.**

| measure | η = 0.0006 | η = 0.0024 | η = 0.0048 | η = 0.0096 | slope of ln on ln η |
|---|---|---|---|---|---|
| neurons (`attr`), index | 110 | 37 | 30 | 7.4 | -0.90 (-1.20 to -0.59; 8 runs) |
| directions (d50), index | 2.0 | 1.8 | 2.7 | 2.5 | +0.11 (-0.06 to +0.28; 8 runs) |
| layers (L50), index | 1.0 | 1.0 | 2.0 | 1.9 | +0.27 (+0.08 to +0.46; 8 runs) |
| `dn`: neurons | 154 | 44 | 17 | 19 | -0.83 (-1.17 to -0.49; 8 runs) |
| `dn`: d50 | 3.1 | 3.3 | 4.2 | 5.7 | +0.21 (-0.10 to +0.51; 8 runs) |
| `dn`: L50 | 1.0 | 1.0 | 2.3 | 3.9 | +0.50 (+0.21 to +0.78; 8 runs) |
| `dn`: one direction a layer / whole output | 0.84 / 0.96 | 0.68 / 0.99 | 0.68 / 0.83 | 0.59 / 0.81 | |
| `gender`: neurons | 136 | 48 | 72 | 1.2 | -1.41 (-2.55 to -0.27; 8 runs) |
| `gender`: d50 | 1.0 | 1.0 | 2.5 | 1.0 | +0.11 (-0.31 to +0.54; 8 runs) |
| `gender`: L50 | 1.0 | 1.0 | 2.7 | 1.0 | +0.12 (-0.29 to +0.53; 8 runs) |
| `gender`: one direction a layer / whole output | 0.99 / 0.98 | 0.97 / 0.99 | 0.67 / 0.70 | 0.75 / 0.81 | |
| `bracket`: neurons | 64 | 23 | 23 | 18 | -0.45 (-0.76 to -0.15; 8 runs) |
| `bracket`: d50 | 2.4 | 1.6 | 1.9 | 2.7 | +0.02 (-0.25 to +0.28; 8 runs) |
| `bracket`: L50 | 1.0 | 1.0 | 1.3 | 1.7 | +0.19 (+0.01 to +0.36; 8 runs) |
| `bracket`: one direction a layer / whole output | 0.98 / 0.98 | 0.97 / 0.98 | 0.83 / 0.88 | 0.77 / 0.83 | |
| `capital`: neurons | 432 | 240 | 2,964 | 4,607 | +0.91 (+0.03 to +1.79; 7 runs) |
| `capital`: d50 | 4.7 | 5.6 | — | — | +0.13 (-0.23 to +0.48; 4 runs) |
| `capital`: L50 | 1.0 | 1.0 | — | — | +0.00 (+0.00 to +0.00; 4 runs) |
| `capital`: one direction a layer / whole output | 0.20 / 0.99 | 0.16 / 1.00 | 0.07 / 0.42 | 0.06 / 0.41 | |

**153M.**

| measure | η = 0.0006 | η = 0.0012 | η = 0.0024 | η = 0.0048 | η = 0.0096 | slope of ln on ln η |
|---|---|---|---|---|---|---|
| neurons (`attr`), index | 157 | 77 | 50 | 19 | 6.1 | -1.11 (-1.30 to -0.92; 21 runs) |
| directions (d50), index | 3.4 | 3.0 | 3.3 | 3.2 | 2.8 | -0.04 (-0.13 to +0.04; 21 runs) |
| layers (L50), index | 1.0 | 1.8 | 2.3 | 2.4 | 2.3 | +0.32 (+0.22 to +0.43; 21 runs) |
| `dn`: neurons | 221 | 131 | 81 | 47 | 17 | -0.86 (-1.02 to -0.70; 21 runs) |
| `dn`: d50 | 6.9 | 7.5 | 7.9 | 7.1 | 4.6 | -0.09 (-0.22 to +0.04; 21 runs) |
| `dn`: L50 | 1.0 | 4.0 | 4.8 | 4.9 | 4.1 | +0.53 (+0.29 to +0.76; 21 runs) |
| `dn`: one direction a layer / whole output | 0.80 / 0.98 | 0.69 / 0.87 | 0.61 / 0.83 | 0.64 / 0.88 | 0.68 / 0.87 | |
| `gender`: neurons | 148 | 51 | 45 | 9.4 | 2.4 | -1.41 (-1.74 to -1.07; 21 runs) |
| `gender`: d50 | 1.8 | 1.1 | 1.7 | 1.9 | 2.0 | +0.08 (-0.10 to +0.26; 21 runs) |
| `gender`: L50 | 1.0 | 1.0 | 1.6 | 1.7 | 1.8 | +0.25 (+0.18 to +0.32; 21 runs) |
| `gender`: one direction a layer / whole output | 0.97 / 0.99 | 0.91 / 0.93 | 0.82 / 0.87 | 0.76 / 0.86 | 0.78 / 0.87 | |
| `bracket`: neurons | 118 | 69 | 35 | 15 | 5.7 | -1.07 (-1.33 to -0.81; 21 runs) |
| `bracket`: d50 | 3.2 | 3.2 | 2.6 | 2.5 | 2.3 | -0.12 (-0.22 to -0.03; 21 runs) |
| `bracket`: L50 | 1.0 | 1.5 | 1.7 | 1.7 | 1.6 | +0.19 (+0.07 to +0.30; 21 runs) |
| `bracket`: one direction a layer / whole output | 0.97 / 0.98 | 0.84 / 0.90 | 0.83 / 0.88 | 0.81 / 0.87 | 0.81 / 0.86 | |
| `capital`: neurons | 582 | 747 | 1,426 | 1,247 | 1,845 | +0.40 (+0.29 to +0.52; 21 runs) |
| `capital`: d50 | 4.6 | 14 | 67 | 95 | 222 | +1.48 (+1.27 to +1.69; 19 runs) |
| `capital`: L50 | 1.0 | 1.0 | 3.5 | 4.5 | 8.1 | +0.80 (+0.66 to +0.95; 20 runs) |
| `capital`: one direction a layer / whole output | 0.21 / 1.00 | 0.15 / 0.87 | 0.10 / 0.65 | 0.11 / 0.62 | 0.10 / 0.51 | |

**371M.**

| measure | η = 0.0006 | η = 0.0024 | η = 0.0048 | slope of ln on ln η |
|---|---|---|---|---|
| neurons (`attr`), index | 256 | 49 | 11 | -1.46 (-1.83 to -1.10; 6 runs) |
| directions (d50), index | 5.7 | 4.8 | 4.1 | -0.16 (-0.24 to -0.07; 6 runs) |
| layers (L50), index | 2.0 | 2.7 | 3.3 | +0.23 (-0.00 to +0.45; 6 runs) |
| `dn`: neurons | 309 | 92 | 46 | -0.91 (-1.29 to -0.54; 6 runs) |
| `dn`: d50 | 10 | 9.9 | 11 | +0.02 (-0.13 to +0.17; 6 runs) |
| `dn`: L50 | 4.8 | 5.4 | 8.9 | +0.27 (-0.35 to +0.90; 6 runs) |
| `dn`: one direction a layer / whole output | 0.73 / 0.95 | 0.61 / 0.89 | 0.59 / 0.86 | |
| `gender`: neurons | 293 | 29 | 3.0 | -2.13 (-2.84 to -1.42; 6 runs) |
| `gender`: d50 | 4.2 | 3.5 | 2.2 | -0.29 (-0.66 to +0.07; 6 runs) |
| `gender`: L50 | 1.1 | 1.6 | 1.6 | +0.19 (-0.04 to +0.43; 6 runs) |
| `gender`: one direction a layer / whole output | 0.93 / 0.94 | 0.81 / 0.93 | 0.78 / 0.89 | |
| `bracket`: neurons | 185 | 44 | 10 | -1.34 (-1.75 to -0.93; 6 runs) |
| `bracket`: d50 | 4.4 | 3.2 | 3.0 | -0.19 (-0.36 to -0.01; 6 runs) |
| `bracket`: L50 | 1.6 | 2.2 | 2.5 | +0.21 (+0.13 to +0.29; 6 runs) |
| `bracket`: one direction a layer / whole output | 0.92 / 0.94 | 0.82 / 0.90 | 0.80 / 0.89 | |
| `capital`: neurons | 1,643 | 714 | 541 | -0.54 (-0.72 to -0.37; 6 runs) |
| `capital`: d50 | 35 | 40 | 67 | +0.28 (+0.02 to +0.55; 6 runs) |
| `capital`: L50 | 1.3 | 1.8 | 4.5 | +0.54 (+0.16 to +0.93; 6 runs) |
| `capital`: one direction a layer / whole output | 0.17 / 0.92 | 0.13 / 0.83 | 0.12 / 0.74 | |

**Rule B: neurons only.** b_dir = -0.04 (-0.13 to +0.04; 21 runs) at 153M; the threshold is −0.25.

## 3. The public grid at weight decay 0 and 0.1

| weight decay | measure | η = 0.0002 | η = 0.0004 | η = 0.0008 | η = 0.0016 | η = 0.0032 | slope |
|---|---|---|---|---|---|---|---|
| 0 | attr | 555 | 373 | 67 | 36 | 38 | -1.11 (-1.86 to -0.37; 5 runs) |
| 0 | d50 | 5.3 | 5.3 | 5.1 | 5.5 | 5.5 | +0.02 (-0.02 to +0.05; 5 runs) |
| 0 | L50 | 3.7 | 3.4 | 4.0 | 4.0 | 3.8 | +0.03 (-0.06 to +0.12; 5 runs) |
| 0.1 | attr | 594 | 379 | 115 | 47 | 146 | -0.71 (-1.77 to +0.36; 5 runs) |
| 0.1 | d50 | 5.8 | 4.8 | 5.8 | 6.3 | — | +0.06 (-0.29 to +0.41; 4 runs) |
| 0.1 | L50 | 4.0 | 3.2 | 3.6 | 5.1 | — | +0.12 (-0.43 to +0.67; 4 runs) |
| both | attr | 574 | 376 | 88 | 41 | 74 | -0.91 (-1.39 to -0.43; 10 runs) |
| both | d50 | 5.5 | 5.0 | 5.5 | 5.9 | 5.5 | +0.03 (-0.04 to +0.10; 9 runs) |
| both | L50 | 3.8 | 3.3 | 3.8 | 4.5 | 3.8 | +0.06 (-0.06 to +0.18; 9 runs) |

| task | measure | η = 0.0002 | η = 0.0004 | η = 0.0008 | η = 0.0016 | η = 0.0032 | slope |
|---|---|---|---|---|---|---|---|
| `dn` | attr | 535 | 537 | 235 | 76 | 474 | -0.32 (-1.04 to +0.41; 10 runs) |
| `dn` | d50 | 5.0 | 6.6 | 10 | 9.0 | 9.4 | +0.27 (+0.11 to +0.44; 9 runs) |
| `dn` | L50 | 4.5 | 4.5 | 7.9 | 12 | 10 | +0.42 (+0.21 to +0.63; 9 runs) |
| `gender` | attr | 525 | 139 | 12 | 4.6 | 8.3 | -1.69 (-2.38 to -0.99; 10 runs) |
| `gender` | d50 | 4.7 | 2.8 | 3.3 | 3.3 | 3.9 | -0.03 (-0.30 to +0.24; 10 runs) |
| `gender` | L50 | 3.3 | 2.6 | 2.2 | 2.7 | 3.1 | -0.01 (-0.24 to +0.21; 10 runs) |
| `bracket` | attr | 672 | 713 | 247 | 196 | 103 | -0.73 (-1.07 to -0.39; 10 runs) |
| `bracket` | d50 | 7.3 | 6.9 | 4.8 | 6.9 | 147 | +0.87 (-0.50 to +2.24; 10 runs) |
| `bracket` | L50 | 3.8 | 3.1 | 3.2 | 2.7 | 3.8 | -0.01 (-0.18 to +0.16; 10 runs) |

## 4. The recomputed counts against the stored ones

`attr` here (GPU, bf16) over the stored k50 (Apple M4, float32), same pairs: geometric mean 1.001, range 0.929–1.055, 278 units.

## 5. From the stored scores (four template seeds)

| measure | 90M | 153M | 371M |
|---|---|---|---|
| rule index, k50 | -0.90 (-1.20 to -0.61; 8 runs) | -1.11 (-1.30 to -0.92; 21 runs) | -1.47 (-1.83 to -1.11; 6 runs) |
| rule index without a threshold (area above the curve) | -0.53 (-0.69 to -0.37; 8 runs) | -0.73 (-0.87 to -0.59; 21 runs) | -0.96 (-1.19 to -0.73; 6 runs) |
| `dn`, k50 | -0.83 (-1.15 to -0.51; 8 runs) | -0.85 (-1.01 to -0.70; 21 runs) | -0.94 (-1.29 to -0.58; 6 runs) |
| `gender`, k50 | -1.42 (-2.54 to -0.29; 8 runs) | -1.41 (-1.74 to -1.08; 21 runs) | -2.13 (-2.83 to -1.43; 6 runs) |
| `bracket`, k50 | -0.46 (-0.78 to -0.13; 8 runs) | -1.07 (-1.33 to -0.81; 21 runs) | -1.35 (-1.77 to -0.93; 6 runs) |
| `dn`, area | -0.55 (-0.85 to -0.26; 8 runs) | -0.60 (-0.72 to -0.47; 21 runs) | -0.63 (-0.94 to -0.33; 6 runs) |
| `gender`, area | -0.74 (-1.22 to -0.26; 8 runs) | -0.91 (-1.10 to -0.73; 21 runs) | -1.44 (-1.97 to -0.91; 6 runs) |
| `bracket`, area | -0.30 (-0.59 to -0.01; 8 runs) | -0.69 (-0.90 to -0.48; 21 runs) | -0.81 (-1.14 to -0.48; 6 runs) |
| index without `dn` | -0.94 (-1.49 to -0.39; 8 runs) | -1.24 (-1.49 to -0.98; 21 runs) | -1.74 (-2.24 to -1.23; 6 runs) |
| index without `gender` | -0.64 (-0.89 to -0.40; 8 runs) | -0.96 (-1.14 to -0.78; 21 runs) | -1.14 (-1.38 to -0.91; 6 runs) |
| index without `bracket` | -1.13 (-1.57 to -0.68; 8 runs) | -1.13 (-1.32 to -0.94; 21 runs) | -1.53 (-1.95 to -1.11; 6 runs) |
| rule index, k50, interval from resampling runs | -0.90 (-1.28 to -0.62) | -1.11 (-1.24 to -0.94) | -1.47 (-2.33 to -1.18) |
| `gender`, units at one neuron censored (Tobit; resampling runs) | -1.44 (-3.00 to -0.33) | -1.41 (-1.63 to -1.16) | -2.13 (-3.74 to -1.58) |

- 90M: 1 of 32 `gender` units are at one neuron.
- 153M: 0 of 84 `gender` units are at one neuron.
- 371M: 0 of 24 `gender` units are at one neuron.

## 6. After seeing the scores (post hoc)

**Where the neurons of a circuit sit** (stored rankings; the first ⌈k50⌉ neurons of each unit, four template seeds): the share in the first layer, and the number of layers a circuit of equal shares would use (1 / Σ share²).

**90M.**

| task | η = 0.0006 | η = 0.0024 | η = 0.0048 | η = 0.0096 |
|---|---|---|---|---|
| `dn` | 0.12, 6.2 | 0.17, 6.0 | 0.09, 4.8 | 0.07, 5.8 |
| `gender` | 0.29, 4.9 | 0.52, 3.3 | 0.23, 5.7 | 0.19, 1.9 |
| `bracket` | 0.10, 5.4 | 0.22, 4.4 | 0.20, 5.8 | 0.06, 4.8 |

**153M.**

| task | η = 0.0006 | η = 0.0012 | η = 0.0024 | η = 0.0048 | η = 0.0096 |
|---|---|---|---|---|---|
| `dn` | 0.05, 8.8 | 0.04, 7.9 | 0.06, 8.3 | 0.04, 8.6 | 0.00, 7.0 |
| `gender` | 0.12, 6.8 | 0.18, 7.1 | 0.28, 5.7 | 0.16, 4.6 | 0.00, 3.0 |
| `bracket` | 0.06, 7.1 | 0.08, 6.8 | 0.13, 6.3 | 0.10, 6.4 | 0.09, 3.6 |

**371M.**

| task | η = 0.0006 | η = 0.0024 | η = 0.0048 |
|---|---|---|---|
| `dn` | 0.02, 10.6 | 0.07, 11.3 | 0.01, 11.2 |
| `gender` | 0.07, 11.4 | 0.25, 8.1 | 0.00, 2.9 |
| `bracket` | 0.04, 9.5 | 0.09, 8.5 | 0.10, 6.3 |

**What each layer does alone** (this run): min(necessity, sufficiency) with everything the MLP of one layer writes at the source patched, mean over tasks, seeds and template seeds.

**90M.**

| layer | η = 0.0006 | η = 0.0024 | η = 0.0048 | η = 0.0096 |
|---|---|---|---|---|
| 0 | 0.93 | 0.95 | 0.26 | 0.17 |
| 1 | 0.10 | 0.07 | 0.07 | 0.07 |
| 2 | 0.11 | 0.06 | 0.07 | 0.24 |
| 3 | 0.10 | 0.15 | 0.11 | 0.08 |
| 4 | 0.11 | 0.12 | 0.14 | 0.05 |
| 5 | 0.10 | 0.07 | 0.04 | 0.04 |
| 6 | 0.08 | 0.04 | 0.06 | 0.03 |
| 7 | 0.03 | 0.01 | 0.02 | 0.01 |
| 8 | 0.00 | 0.00 | 0.00 | 0.00 |

**153M.**

| layer | η = 0.0006 | η = 0.0012 | η = 0.0024 | η = 0.0048 | η = 0.0096 |
|---|---|---|---|---|---|
| 0 | 0.91 | 0.40 | 0.25 | 0.17 | 0.13 |
| 1 | 0.13 | 0.07 | 0.07 | 0.11 | 0.09 |
| 2 | 0.10 | 0.07 | 0.07 | 0.09 | 0.05 |
| 3 | 0.10 | 0.09 | 0.06 | 0.05 | 0.04 |
| 4 | 0.09 | 0.07 | 0.05 | 0.07 | 0.06 |
| 5 | 0.11 | 0.13 | 0.10 | 0.06 | 0.11 |
| 6 | 0.09 | 0.07 | 0.08 | 0.05 | 0.06 |
| 7 | 0.06 | 0.05 | 0.06 | 0.04 | 0.03 |
| 8 | 0.05 | 0.03 | 0.04 | 0.03 | 0.05 |
| 9 | 0.04 | 0.02 | 0.02 | 0.01 | 0.01 |
| 10 | 0.01 | 0.01 | 0.01 | 0.00 | 0.01 |
| 11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

**371M.**

| layer | η = 0.0006 | η = 0.0024 | η = 0.0048 |
|---|---|---|---|
| 0 | 0.34 | 0.23 | 0.11 |
| 1 | 0.09 | 0.07 | 0.12 |
| 2 | 0.08 | 0.04 | 0.08 |
| 3 | 0.08 | 0.06 | 0.02 |
| 4 | 0.06 | 0.03 | 0.03 |
| 5 | 0.05 | 0.01 | 0.01 |
| 6 | 0.05 | 0.05 | 0.03 |
| 7 | 0.05 | 0.05 | 0.02 |
| 8 | 0.05 | 0.02 | 0.01 |
| 9 | 0.05 | 0.04 | 0.01 |
| 10 | 0.04 | 0.08 | 0.06 |
| 11 | 0.02 | 0.02 | 0.02 |
| 12 | 0.02 | 0.02 | 0.00 |
| 13 | 0.01 | 0.00 | 0.07 |
| 14 | 0.01 | -0.01 | -0.01 |
| 15 | 0.00 | 0.02 | 0.01 |
| 16 | 0.00 | 0.00 | 0.00 |
| 17 | 0.00 | 0.00 | 0.00 |

