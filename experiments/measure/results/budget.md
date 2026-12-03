# What a fixed number of neurons controls (153M, λ = 0.1)

The smaller of necessity and sufficiency with the first k attribution-ranked neurons patched; mean over runs and four template seeds.

| η | runs | `dn`, k = 4 | `dn`, k = 16 | `dn`, k = 64 | `dn`, k = 256 | `gender`, k = 4 | `gender`, k = 16 | `gender`, k = 64 | `gender`, k = 256 | `bracket`, k = 4 | `bracket`, k = 16 | `bracket`, k = 64 | `bracket`, k = 256 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0006 | 5 | 0.05 | 0.12 | 0.26 | 0.54 | 0.07 | 0.16 | 0.34 | 0.61 | 0.11 | 0.21 | 0.41 | 0.66 |
| 0.0012 | 3 | 0.08 | 0.21 | 0.38 | 0.64 | 0.24 | 0.35 | 0.49 | 0.68 | 0.18 | 0.29 | 0.48 | 0.69 |
| 0.0024 | 5 | 0.11 | 0.25 | 0.47 | 0.70 | 0.26 | 0.39 | 0.53 | 0.69 | 0.23 | 0.40 | 0.57 | 0.73 |
| 0.0048 | 5 | 0.10 | 0.29 | 0.56 | 0.80 | 0.42 | 0.53 | 0.63 | 0.75 | 0.35 | 0.53 | 0.67 | 0.79 |
| 0.0096 | 3 | 0.14 | 0.48 | 0.74 | 0.86 | 0.59 | 0.71 | 0.77 | 0.85 | 0.44 | 0.62 | 0.75 | 0.84 |

## The neuron sets

The first n neurons of a unit, n its k50 rounded. Same rule, two template seeds: intersection over union. Two rules, same template seed: the share of the smaller set that is in both.

| η | `dn`, two template seeds | `gender`, two template seeds | `bracket`, two template seeds | two rules |
|---|---|---|---|---|
| 0.0006 | 0.87 | 0.85 | 0.90 | 0.009 |
| 0.0012 | 0.87 | 0.83 | 0.89 | 0.003 |
| 0.0024 | 0.86 | 0.86 | 0.89 | 0.003 |
| 0.0048 | 0.91 | 0.85 | 0.91 | 0.000 |
| 0.0096 | 0.92 | 1.00 | 0.97 | 0.000 |
