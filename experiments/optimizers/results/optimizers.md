# The optimizer family, the token budget and like recipes

Scored: 48 of 48 models at 130m (`dn`, `gender`, `bracket`; template seeds 0 and 1). A model's value on a task is the geometric mean over the seeds, its index the geometric mean over the three tasks.

Gate (accuracy at least 0.85 clean and corrupted on both seeds): every scored model passes on the three tasks.
neurons (k50): index for 48 models.
directions (d50): index for 29 models; not reached on some unit: `adamw_130m_4`, `adamw_130m_16`, `cautious_130m_2`, `cautious_130m_4`, `cautious_130m_8`, `mars_130m_2`, `mars_130m_4`, `mars_130m_8`, `mini_130m_4`, `nadamw_130m_2`, `sophia_130m_2`, `sophia_130m_4`, `kron_130m_4`, `muon_130m_16`, `scion_130m_1`, `scion_130m_2`, `scion_130m_4`, `scion_130m_8`, `soape_130m_16`.

## Neurons: the index

| optimizer | family | 2B | 5B | 10B | 21B | 42B |
|---|---|---|---|---|---|---|
| `adamw` | adam | 181 | 98 | 50 | 79 | 60 |
| `cautious` | adam | 172 | 66 | 101 | 40 |  |
| `lion` | adam | 194 | 40 | 139 | 39 |  |
| `mars` | adam | 116 | 67 | 363 | 67 |  |
| `mini` | adam | 326 | 128 | 192 | 67 |  |
| `nadamw` | adam | 58 | 63 | 38 | 40 | 25 |
| `sophia` | adam | 232 | 190 | 152 | 36 |  |
| `kron` | matrix | 41 | 40 | 104 | 50 |  |
| `muon` | matrix | 75 | 64 | 27 | 59 | 55 |
| `scion` | matrix | 272 | 522 | 278 | 232 |  |
| `soape` | matrix | 56 | 92 | 76 | 73 | 67 |
| **adam, mean** | | 163 | 83 | 116 | 50 | 38 |
| **matrix, mean** | | 83 | 105 | 88 | 84 | 60 |

## Directions: the index

| optimizer | family | 2B | 5B | 10B | 21B | 42B |
|---|---|---|---|---|---|---|
| `adamw` | adam | 41 | 81 | — | 255 | — |
| `cautious` | adam | 12 | — | — | — |  |
| `lion` | adam | 13 | 53 | 51 | 116 |  |
| `mars` | adam | 13 | — | — | — |  |
| `mini` | adam | 29 | 235 | — | 246 |  |
| `nadamw` | adam | 9.6 | — | 55 | 23 | 66 |
| `sophia` | adam | 17 | — | — | 54 |  |
| `kron` | matrix | 9.6 | 24 | — | 221 |  |
| `muon` | matrix | 18 | 27 | 101 | 431 | — |
| `scion` | matrix | — | — | — | — |  |
| `soape` | matrix | 48 | 22 | 204 | 309 | — |
| **adam, mean** | | 17 | 100 | 53 | 98 | 66 |
| **matrix, mean** | | 20 | 24 | 144 | 309 | — |

## What one direction a layer carries (mean over tasks)

| optimizer | family | 2B | 5B | 10B | 21B | 42B |
|---|---|---|---|---|---|---|
| `adamw` | adam | 0.56 | 0.50 | 0.48 | 0.49 | 0.46 |
| `cautious` | adam | 0.61 | 0.52 | 0.38 | 0.47 |  |
| `lion` | adam | 0.58 | 0.53 | 0.50 | 0.53 |  |
| `mars` | adam | 0.54 | 0.54 | 0.45 | 0.43 |  |
| `mini` | adam | 0.54 | 0.51 | 0.44 | 0.49 |  |
| `nadamw` | adam | 0.66 | 0.56 | 0.55 | 0.53 | 0.48 |
| `sophia` | adam | 0.53 | 0.45 | 0.41 | 0.54 |  |
| `kron` | matrix | 0.61 | 0.58 | 0.43 | 0.52 |  |
| `muon` | matrix | 0.65 | 0.59 | 0.57 | 0.42 | 0.37 |
| `scion` | matrix | 0.49 | 0.33 | 0.34 | 0.30 |  |
| `soape` | matrix | 0.56 | 0.58 | 0.50 | 0.51 | 0.45 |
| **adam, mean** | | 0.58 | 0.52 | 0.46 | 0.50 | 0.47 |
| **matrix, mean** | | 0.58 | 0.52 | 0.46 | 0.44 | 0.41 |

## By task

| task | measure | family | 2B | 5B | 10B | 21B | 42B |
|---|---|---|---|---|---|---|---|
| `dn` | neurons (k50) | adam | 115 (7) | 82 (7) | 72 (7) | 55 (7) | 58 (2) |
| `dn` | neurons (k50) | matrix | 123 (4) | 112 (4) | 72 (4) | 95 (4) | 47 (2) |
| `dn` | directions (d50) | adam | 25 (7) | 43 (7) | 63 (5) | 196 (5) | 393 (2) |
| `dn` | directions (d50) | matrix | 43 (3) | 53 (3) | 1,446 (3) | 1,512 (3) | 1,405 (1) |
| `gender` | neurons (k50) | adam | 100 (7) | 8.9 (7) | 29 (7) | 4.9 (7) | 4.3 (2) |
| `gender` | neurons (k50) | matrix | 12 (4) | 30 (4) | 13 (4) | 9.9 (4) | 6.8 (2) |
| `gender` | directions (d50) | adam | 7.2 (7) | 5.5 (7) | 26 (7) | 4.6 (7) | 5.7 (2) |
| `gender` | directions (d50) | matrix | 2.7 (4) | 4.4 (3) | 3.5 (3) | 28 (4) | 19 (2) |
| `bracket` | neurons (k50) | adam | 375 (7) | 781 (7) | 753 (7) | 465 (7) | 229 (2) |
| `bracket` | neurons (k50) | matrix | 400 (4) | 342 (4) | 747 (4) | 632 (4) | 688 (2) |
| `bracket` | directions (d50) | adam | 27 (7) | 1,706 (3) | 1,042 (3) | 1,120 (6) | 21 (1) |
| `bracket` | directions (d50) | matrix | 67 (3) | 61 (3) | 1,222 (2) | 3,222 (3) | — |

Geometric means; in brackets the number of models with the count reached.

## Rule 1: the optimizer family

b of ln(index) = a_tokens + b [matrix]; interval by bootstrap over optimizers within family; p by permutation of the family labels over optimizers.

| measure | b | verdict | without `soape` | verdict |
|---|---|---|---|---|
| neurons (k50) | -0.01 (-0.63 to +0.78; p = 0.994; 48 models): 0.99× | unresolved | +0.04 (-0.71 to +1.13; p = 0.942; 43 models): 1.04× | unresolved |
| directions (d50) | +0.22 (-0.51 to +1.00; p = 0.667; 29 models): 1.24× | not judged | +0.01 (-0.71 to +0.73; p = 1.000; 25 models): 1.01× |  |
| layers (L50) | -0.17 (-0.28 to -0.05; p = 0.108; 39 models): 0.84× |  | -0.17 (-0.31 to -0.04; p = 0.222; 34 models): 0.85× |  |
| one direction a layer (share) | -0.02 (-0.10 to +0.04; p = 0.661; 48 models) | | -0.03 (-0.14 to +0.04; p = 0.442; 43 models) | |

- `dn`: neurons +0.19 (-0.25 to +0.80; p = 0.530; 48 models): 1.21×; directions +1.41 (+0.60 to +2.12; p = 0.050; 39 models): 4.12×.
- `gender`: neurons -0.20 (-1.41 to +1.32; p = 0.791; 48 models): 0.82×; directions -0.13 (-0.91 to +1.13; p = 0.782; 46 models): 0.88×.
- `bracket`: neurons -0.01 (-0.58 to +0.49; p = 0.982; 48 models): 0.99×; directions -0.12 (-1.26 to +1.40; p = 0.942; 31 models): 0.89×.

**Rule 1, neurons: unresolved. Directions: not judged (d50 missing in more than a quarter of the models).**

## Rule 2: the token budget

c of ln(index) = a_optimizer + c ln(tokens); interval by bootstrap over optimizers.

| measure | all optimizers | verdict | adam family | matrix family |
|---|---|---|---|---|
| neurons (k50) | -0.24 (-0.39 to -0.11; 48 models) | falls with the budget | -0.39 (-0.55 to -0.26; 30 models) | -0.01 (-0.11 to +0.11; 18 models) |
| directions (d50) | +0.87 (+0.67 to +1.11; 29 models) |  | +0.68 (+0.56 to +0.83; 18 models) | +1.23 (+0.96 to +1.37; 11 models) |
| layers (L50) | +0.05 (-0.02 to +0.11; 39 models) |  | -0.00 (-0.07 to +0.08; 26 models) | +0.13 (+0.08 to +0.19; 13 models) |
| one direction a layer (share) | -0.05 (-0.07 to -0.03; 48 models) |  | -0.04 (-0.05 to -0.02; 30 models) | -0.07 (-0.09 to -0.04; 18 models) |

- `dn`: neurons -0.24 (-0.37 to -0.12; 48 models); directions +1.14 (+0.75 to +1.48; 39 models).
- `gender`: neurons -0.59 (-0.96 to -0.28; 48 models); directions +0.37 (+0.00 to +0.87; 46 models).
- `bracket`: neurons +0.11 (-0.10 to +0.28; 48 models); directions +1.44 (+0.81 to +2.05; 31 models).

**Rule 2, neurons: falls with the budget. Directions: not judged.**

## Rule 3: like recipes

`adamw`, `nadamw`, `mars`, `cautious`, `mini` at each budget: the largest over the smallest, and exp of the standard deviation of the logs.

| measure | 2B | 5B | 10B | 21B | 42B | pooled spread |
|---|---|---|---|---|---|---|
| neurons (k50) | 5.6× (5) | 2.0× (5) | 9.5× (5) | 2.0× (5) | — | 1.83× |
| directions (d50) | 4.2× (5) | — | — | 10.9× (3) | — | 2.57× |
| neurons, `dn` | 5.3× (5) | 3.3× (5) | 2.9× (5) | 1.5× (5) | — | 1.64× |
| neurons, `gender` | 37.1× (5) | 5.3× (5) | 131.4× (5) | 2.7× (5) | — | 3.92× |
| neurons, `bracket` | 3.4× (5) | 2.1× (5) | 6.5× (5) | 4.2× (5) | — | 1.83× |

In brackets the number of the five with a value. Pooled spread: exp of the standard deviation of ln around each budget's mean.

Over all 48 models the neuron index runs from 25 to 522 (21×).
The direction index runs from 9.6 to 431 (45×).
Correlation of ln N and ln D over 29 models: -0.23.

## Not in the rules (added after the scores were seen)

**What d50 follows here.** `full` is the smaller of necessity and sufficiency with everything the MLPs write at the source patched: the most any set of directions can reach. d50 is not reached in 49 of 288 units (`dn` 13, `gender` 4, `bracket` 32); in 29 of them `full` is itself below 0.5.

| `full`, mean over units | 2B | 5B | 10B | 21B | 42B |
|---|---|---|---|---|---|
| adam | 0.71 | 0.68 | 0.62 | 0.65 | 0.64 |
| matrix | 0.70 | 0.68 | 0.59 | 0.59 | 0.64 |
| `dn` | 0.70 | 0.70 | 0.62 | 0.63 | 0.65 |
| `gender` | 0.75 | 0.72 | 0.66 | 0.69 | 0.70 |
| `bracket` | 0.67 | 0.60 | 0.55 | 0.57 | 0.56 |

| `full` of the unit | units with a d50 | d50, geometric mean | units without |
|---|---|---|---|
| 0.0 to 0.5 | 4 | 3,557 | 29 |
| 0.5 to 0.6 | 17 | 2,084 | 18 |
| 0.6 to 0.7 | 112 | 136 | 2 |
| 0.7 to 0.8 | 83 | 14 | 0 |
| 0.8 to 1.0 | 23 | 3.4 | 0 |

Correlation of ln d50 with `full` over the 239 units with a d50: -0.70.

**Does the fall with the budget differ by family?** The slope of rule 2 for each optimizer: `adamw` -0.33, `cautious` -0.52, `lion` -0.49, `mars` -0.00, `mini` -0.57, `nadamw` -0.28, `sophia` -0.73, `kron` +0.19, `muon` -0.10, `scion` -0.12, `soape` +0.02.
Matrix minus adam: +0.38, p = 0.015 by the permutation of rule 1 (330 labelings, two-sided). Without the 42B models: +0.41, p = 0.027.
The difference of the two families' mean ln N at each budget (matrix minus adam): 2B -0.68, 5B +0.24, 10B -0.28, 21B +0.51, 42B +0.45.
With the model's mean `full` held fixed (ln N = a_optimizer + c ln tokens + d [matrix] ln tokens + e `full`): c = -0.48, d = +0.32, e = -2.92; p of d = 0.027.
Correlation of ln N with the model's mean `full` over 48 models: -0.47.
