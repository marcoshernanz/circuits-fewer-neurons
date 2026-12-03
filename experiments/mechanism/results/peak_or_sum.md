# Peak or summed learning rate (post hoc, stored scores)

## 1. Held learning rate against cosine, same peak (eta = 6e-4), final checkpoint

Ratio cosine / held of the same seed (seeds 1-3; 95% interval, t on the logs). The held runs have 1.57x the summed
learning rate; a slope of -1 on the summed learning rate would give 1.57x.

| lambda | dn | gender | bracket | greater-than | the three without greater-than | all four |
|---|---|---|---|---|---|---|
| 0.1 | 1.41x (0.75-2.64) | 1.24x (1.19-1.29) | 1.54x (0.78-3.07) | 1.00x (0.39-2.56) | 1.39x (0.91-2.14) | 1.28x (0.73-2.23) |
| 1 | 1.60x (0.49-5.20) | 2.05x (1.13-3.71) | 2.46x (0.56-10.82) | 1.72x (0.69-4.29) | 2.01x (0.95-4.24) | 1.93x (1.34-2.79) |

## 2. Through training (72 checkpoints from step 1000 on, 6 cells, template seed 0)

ln k = a + b ln(peak eta) + c ln(summed eta / peak eta) + d ln(lambda). If only the summed learning rate mattered, b = c.

| task | R2 | b (peak) | c (time at that peak) | d |
|---|---|---|---|---|
| dn | 0.77 | -0.70 ± 0.05 | -0.35 ± 0.10 | -0.04 ± 0.04 |
| gender | 0.73 | -1.08 ± 0.09 | -0.68 ± 0.17 | -0.12 ± 0.07 |
| bracket | 0.49 | -1.04 ± 0.13 | -0.20 ± 0.25 | -0.34 ± 0.10 |
| greater-than | 0.88 | -1.05 ± 0.05 | -0.83 ± 0.10 | -0.09 ± 0.04 |
| dn, gender, bracket | 0.77 | -0.94 ± 0.06 | -0.41 ± 0.12 | -0.17 ± 0.05 |

Geometric mean of dn, gender and bracket by cell and step:

| lambda, eta | 1000 | 1500 | 2000 | 3000 | 4000 | 4768 |
|---|---|---|---|---|---|---|
| 0.1, 0.0006 | 134 | 169 | 136 | 132 | 149 | 141 |
| 0.1, 0.0048 | 40 | 33 | 28 | 24 | 22 | 20 |
| 0.1, 0.0096 |  |  |  |  |  | 7 |
| 1, 0.0006 | 153 | 177 | 158 | 127 | 139 | 132 |
| 1, 0.0012 | 70 | 54 | 51 | 39 | 36 | 36 |
| 1, 0.0024 |  |  |  |  |  | 25 |

## 3. SVA-PP and greater-than through training, lambda = 0.1, seeds 1-2 (template seed 0)

| model | eta | task | 1000 | 1500 | 2000 | 3000 | 4000 | 4768 |
|---|---|---|---|---|---|---|---|---|
| 90M | 0.0006 | SVA-PP | 116 | 87 | 67 | 41 | 37 | 33 |
| 90M | 0.0024 | SVA-PP | 41 | 28 | 17 | 12 | 11 | 11 |
| 90M | 0.0048 | SVA-PP | 26 | 17 | 16 | 14 | 12 | 12 |
| 90M | 0.0096 | SVA-PP | 14 | 10 | 12 | 11 | 10 | 10 |
| 90M | 0.0006 | greater-than | 296 | 327 | 279 | 190 | 176 | 178 |
| 90M | 0.0024 | greater-than | 128 | 99 | 59 | 65 | 45 | 45 |
| 90M | 0.0048 | greater-than | 55 | 31 | 34 | 33 | 41 | 40 |
| 90M | 0.0096 | greater-than | 22 | 17 | 8 | 12 | 13 | 13 |
| 153M | 0.0006 | SVA-PP | 187 | 148 | 114 | 75 | 56 | 62 |
| 153M | 0.0024 | SVA-PP | 46 | 35 | 33 | 23 | 19 | 18 |
| 153M | 0.0048 | SVA-PP | 23 | 18 | 17 | 16 | 13 | 14 |
| 153M | 0.0096 | SVA-PP | 17 | 14 | 12 | 11 | 10 | 10 |
| 153M | 0.0006 | greater-than | 591 | 418 | 243 | 206 | 154 | 146 |
| 153M | 0.0024 | greater-than | 156 | 74 | 71 | 41 | 44 | 50 |
| 153M | 0.0048 | greater-than | 48 | 23 | 22 | 27 | 32 | 32 |
| 153M | 0.0096 | greater-than | 33 | 27 | 13 | 19 | 19 | 22 |
| 371M | 0.0006 | SVA-PP | 413 | 337 | 294 | 157 | 125 | 135 |
| 371M | 0.0024 | SVA-PP | 155 | 97 | 68 | 40 | 30 | 29 |
| 371M | 0.0048 | SVA-PP | 39 | 37 | 40 | 24 | 31 | 26 |
| 371M | 0.0006 | greater-than | 991 | 649 | 567 | 761 | 571 | 602 |
| 371M | 0.0024 | greater-than | 328 | 132 | 99 | 122 | 105 | 104 |
| 371M | 0.0048 | greater-than | 89 | 29 | 28 | 40 | 57 | 59 |
