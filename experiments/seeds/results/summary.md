## Primary outcome: SVA (prepositional phrase) k50 at the final checkpoint, λ = 0.1 over λ = 1

| seed | k50 λ = 0.1 | k50 λ = 1 | ratio |
|---|---|---|---|
| 0 | 86.9 | 41.4 | 2.10× |
| 1 | 65.6 | 24.0 | 2.74× |
| 2 | 52.6 | 42.9 | 1.23× |
| 3 | 67.5 | 23.0 | 2.94× |
| 4 | 54.6 | 10.6 | 5.16× |
| 5 | 77.3 | 22.8 | 3.39× |

Geometric-mean ratio 2.67× (95% CI 1.61–4.43), 6 of 6 seeds above 1, SD of the per-seed log ratio 0.48, sign-flip permutation p = 0.031.

Decision rule (6 pairs): **effect is real**.
Leaving out one pair at a time: ratio 2.34–3.12×, lowest lower CI bound 1.33× (post hoc).

## Secondary outcomes

| outcome | pairs | ratio λ = 0.1 / λ = 1 | 95% CI | seeds above 1 | permutation p |
|---|---|---|---|---|---|
| SVA-PP, seeds 1+ only (replication) | 5 | 2.80× | 1.46–5.36 | 5 | 0.062 |
| SVA-PP, mean of last 3 checkpoints | 5 | 2.46× | 1.04–5.81 | 4 | 0.125 |
| SVA-RC, final | 6 | 2.16× | 1.18–3.95 | 6 | 0.031 |
| SVA-RC, mean of last 3 | 5 | 2.14× | 0.95–4.84 | 4 | 0.125 |
| Greater-than, final | 6 | 0.67× | 0.33–1.35 | 2 | 0.250 |
| Greater-than, mean of last 3 | 5 | 0.60× | 0.24–1.50 | 1 | 0.250 |
| Greater-than, k at half its own ceiling, final (post hoc) | 6 | 1.34× | 0.92–1.94 | 5 | 0.094 |
| Greater-than, k at half its own ceiling, mean of last 3 (post hoc) | 5 | 1.34× | 0.82–2.20 | 4 | 0.188 |
| Greater-than ceiling, max of min(nec, suf), final (post hoc) | 6 | 1.15× | 1.04–1.26 | 6 | 0.031 |
| SVA-PP, late window 3,500-4,768, template seed 0 (post hoc) | 5 | 2.30× | 0.87–6.09 | 4 | 0.125 |
| SVA-PP, exact-ablation ranking, final (post hoc) | 6 | 2.17× | 0.69–6.76 | 5 | 0.125 |
| SVA-PP, exact-ablation ranking, late window (post hoc) | 5 | 1.90× | 0.45–8.06 | 4 | 0.312 |
| SVA-PP, attribution ranking on the same pairs, late window | 5 | 2.30× | 0.87–6.09 | 4 | 0.125 |
| SVA-PP, λ = 1 at the checkpoint matching λ = 0.1's final validation loss, template seed 0 (post hoc) | 5 | 1.86× | 0.63–5.49 | 4 | 0.250 |
| SVA-PP, k at min(nec, suf) ≥ 0.3 instead of 0.5, final (post hoc) | 6 | 1.87× | 1.06–3.31 | 5 | 0.062 |
| SVA-PP, k at min(nec, suf) ≥ 0.4 instead of 0.5, final (post hoc) | 6 | 2.49× | 1.64–3.77 | 6 | 0.031 |
| SVA-PP, k at min(nec, suf) ≥ 0.6 instead of 0.5, final (post hoc) | 6 | 2.41× | 1.34–4.35 | 6 | 0.031 |
| SVA-PP, k at min(nec, suf) ≥ 0.7 instead of 0.5, final (post hoc) | 6 | 1.90× | 1.19–3.03 | 6 | 0.031 |
| Generic neuron baseline, final | 6 | 0.68× | 0.61–0.77 | 0 | 0.031 |
| SVA-PP relative to generic baseline | 6 | 3.90× | 2.33–6.51 | 6 | 0.031 |

Loss-matched λ = 1 checkpoints: seed 1: step 3750, seed 2: step 3750, seed 3: step 3750, seed 4: step 3750, seed 5: step 3750.

Threshold-free concentration (post hoc): mean of min(necessity, sufficiency) over k = 16, 32, 64, 128, 256 (SVA-PP, template seed 0), λ = 1 minus λ = 0.1; positive means λ = 1 concentrates the effect in fewer neurons.

- final: 6 pairs, mean difference +0.112 (95% CI +0.053 to +0.170), 6 positive; per seed 0: +0.094, 1: +0.110, 2: +0.020, 3: +0.131, 4: +0.192, 5: +0.124
- late window: 5 pairs, mean difference +0.092 (95% CI -0.019 to +0.203), 4 positive; per seed 1: +0.099, 2: -0.059, 3: +0.125, 4: +0.181, 5: +0.113

## Seed spread at fixed λ (SD of ln k50 across seeds, final checkpoint, template-averaged)

- sva_pp, λ = 0.1: n = 6, geometric mean 66.4, SD of ln 0.19, range 52.6–86.9
- sva_pp, λ = 1.0: n = 6, geometric mean 24.9, SD of ln 0.51, range 10.6–42.9
- sva_rc, λ = 0.1: n = 6, geometric mean 93.9, SD of ln 0.13, range 79.5–105.1
- sva_rc, λ = 1.0: n = 6, geometric mean 43.4, SD of ln 0.62, range 14.3–88.0
- gt, λ = 0.1: n = 6, geometric mean 356.8, SD of ln 0.22, range 269.8–490.7
- gt, λ = 1.0: n = 6, geometric mean 530.7, SD of ln 0.62, range 269.2–1321.7

## Per run, final checkpoint

| seed | λ | val loss | SVA-PP acc | SVA-RC acc | GT p diff | SVA-PP k50 | SVA-RC k50 | GT k50 | gen. neuron k50 | induction k50 | ‖W‖ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.1 | 3.299 | 1.00 | 0.98 | 0.64 | 86.9 | 79.5 | 380 | 11420 | 3.1 | 373 |
| 0 | 1.0 | 3.248 | 0.98 | 0.97 | 0.68 | 41.4 | 50.7 | 425 | 15566 | 1.9 | 190 |
| 1 | 0.1 | 3.264 | 1.00 | 0.96 | 0.60 | 65.6 | 103.5 | 281 | 12751 | 2.5 | 372 |
| 1 | 1.0 | 3.211 | 1.00 | 0.98 | 0.85 | 24.0 | 63.4 | 1322 | 17822 | 2.0 | 188 |
| 2 | 0.1 | 3.265 | 0.99 | 0.97 | 0.62 | 52.6 | 97.8 | 375 | 12147 | 2.1 | 372 |
| 2 | 1.0 | 3.213 | 1.00 | 0.97 | 0.78 | 42.9 | 88.0 | 850 | 19331 | 2.1 | 189 |
| 3 | 0.1 | 3.267 | 1.00 | 0.97 | 0.50 | 67.5 | 105.1 | 270 | 10862 | 3.2 | 372 |
| 3 | 1.0 | 3.213 | 1.00 | 0.98 | 0.68 | 23.0 | 35.0 | 269 | 17613 | 3.1 | 189 |
| 4 | 0.1 | 3.263 | 0.99 | 0.97 | 0.72 | 54.6 | 80.7 | 491 | 11097 | 2.5 | 372 |
| 4 | 1.0 | 3.210 | 1.00 | 0.97 | 0.76 | 10.6 | 14.3 | 582 | 17929 | 3.4 | 189 |
| 5 | 0.1 | 3.267 | 0.99 | 0.97 | 0.67 | 77.3 | 100.7 | 389 | 15523 | 1.6 | 372 |
| 5 | 1.0 | 3.213 | 1.00 | 0.98 | 0.76 | 22.8 | 47.4 | 299 | 18946 | 1.2 | 189 |

## Top-64 SVA-PP neuron overlap between paired runs at the final checkpoint

- same seed, λ = 0.1 vs 1: mean 0.42 over 6 pairs (0.47, 0.33, 0.44, 0.45, 0.44, 0.39); chance is 0.0026

