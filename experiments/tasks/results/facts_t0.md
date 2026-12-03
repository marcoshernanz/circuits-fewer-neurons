# More tasks on the final checkpoints of experiment 3 (task set facts; template seed 0)

57 runs, final checkpoint (step 4768). New tasks: language, city, continent, capital, capital4 (`task_k50.py`), k50 at the source position, geometric mean over template seeds 0. A run counts for a task if clean and corrupted accuracy are at least 0.85 on every template seed, and a task counts if at least 52 runs pass. SVA and greater-than are repeated from experiment 3 for comparison.

## 1. Accuracy gate

| task | runs scored | runs passing | counts | lowest accuracy | median accuracy |
|---|---|---|---|---|---|
| language | 57 | 57 | yes | 0.97 | 0.99 |
| city | 57 | 57 | yes | 0.96 | 1.00 |
| continent | 57 | 45 | no | 0.67 | 0.91 |
| capital | 57 | 57 | yes | 0.99 | 1.00 |
| capital4 | 57 | 57 | yes | 1.00 | 1.00 |

Spread of k50 across the four template seeds within a run, and across training seeds within a cell (SD of ln k, pooled):

| task | template seeds | training seeds |
|---|---|---|
| language | — | 0.19 |
| city | — | 0.25 |
| continent | — | 0.20 |
| capital | — | 0.18 |
| capital4 | — | 0.18 |

## 2. The questions fixed in advance

Question 1: slope of ln k on ln η over the grid runs, with ln λ as a second regressor (95% interval); the task follows the learning rate if the interval is below zero. Question 2: λ = 1 at η = 1.2e-3 over λ = 0.1 at η = 4.8e-3, two cells with the same loss. Question 3: λ = 0.1 over λ = 1 at η = 6e-4, and with each λ at its best learning rate (the inverse of question 2).

| task | 1: slope on ln η | follows η | 2: same loss, 4× the learning rate | reading | 3: λ at η = 6e-4 | λ tuned |
|---|---|---|---|---|---|---|
| language | +0.30 (+0.04 to +0.56; 36 runs) | no | 0.36× (0.26–0.50), t = -7.9 | weight decay matters | 1.03× (0.81–1.32), t = 0.3 | 2.75× (2.00–3.79), t = 7.9 |
| city | +0.23 (-0.02 to +0.47; 36 runs) | no | 0.60× (0.40–0.89), t = -3.3 | weight decay matters | 1.01× (0.76–1.36), t = 0.1 | 1.67× (1.12–2.48), t = 3.3 |
| continent | +0.15 (-0.08 to +0.38; 28 runs) | no | 0.65× (0.49–0.85), t = -3.7 | weight decay matters | 0.81× (0.51–1.29), t = -1.3 | 1.54× (1.17–2.03), t = 3.7 |
| capital | +0.33 (+0.09 to +0.57; 36 runs) | no | 0.37× (0.31–0.43), t = -14.4 | weight decay matters | 0.97× (0.70–1.36), t = -0.2 | 2.74× (2.31–3.24), t = 14.4 |
| capital4 | +0.24 (+0.05 to +0.43; 36 runs) | no | 0.70× (0.56–0.86), t = -4.0 | weight decay matters | 0.80× (0.56–1.15), t = -1.4 | 1.44× (1.16–1.78), t = 4.0 |
| SVA-PP | -1.03 (-1.33 to -0.73; 36 runs) | yes | 0.75× (0.50–1.15), t = -1.8 | floor | 2.80× (1.53–5.14), t = 4.4 | 1.33× (0.87–2.02), t = 1.8 |
| SVA-RC | -1.13 (-1.42 to -0.84; 36 runs) | yes | 0.81× (0.45–1.44), t = -0.9 | floor | 2.31× (0.98–5.42), t = 2.7 | 1.24× (0.70–2.21), t = 0.9 |
| greater-than | -0.90 (-1.11 to -0.70; 36 runs) | yes | 2.57× (1.62–4.08), t = 4.7 | keeps the size η set | 1.30× (0.78–2.15), t = 1.2 | 0.39× (0.25–0.62), t = -4.7 |

New tasks that count and follow the learning rate: 0 of 4. Readings of question 2: keeps the size η set: 0, floor: 0, weight decay matters: 4, unresolved: 0.

## 3. Circuit size by cell

Geometric mean k per cell (number of runs passing the gate in brackets where not all do).

| cell | runs | final loss | language | city | continent | capital | capital4 | SVA-PP | SVA-RC | greater-than |
|---|---|---|---|---|---|---|---|---|---|---|
| lambda 0.1, eta 6e-4 | 5 | 3.265 | 592 | 578 | 243 (4) | 575 | 243 | 63 | 97 | 197 |
| lambda 0.1, eta 1.2e-3 | 3 | 3.194 | 690 | 818 | 346 (2) | 740 | 365 | 29 | 45 | 101 |
| lambda 0.1, eta 2.4e-3 | 3 | 3.160 | 1497 | 1410 | 395 (2) | 1632 | 635 | 17 | 19 | 72 |
| lambda 0.1, eta 4.8e-3 | 5 | 3.158 | 1214 | 891 | 315 | 1269 | 375 | 16 | 19 | 27 |
| lambda 0.5, eta 1.2e-3 | 3 | 3.165 | 399 | 494 | 205 (2) | 441 | 241 | 13 | 14 | 91 |
| lambda 1, eta 3e-4 | 3 | 3.375 | 724 | 837 | 302 (1) | 669 | 277 | 177 | 211 | 202 |
| lambda 1, eta 6e-4 | 5 | 3.212 | 572 | 571 | 299 | 590 | 303 | 22 | 42 | 152 |
| lambda 1, eta 1.2e-3 | 5 | 3.160 | 441 | 535 | 204 | 464 | 261 | 12 | 15 | 69 |
| lambda 1, eta 2.4e-3 | 1 | 3.182 | 7696 | 6990 | 1530 | 6471 | 1713 | 15 | 18 | 27 |
| lambda 2, eta 3e-4 | 3 | 3.342 | 814 | 769 | 298 (1) | 801 | 343 | 137 | 175 | 184 |
| lambda 0.1 -> 1 at 2000 | 5 | 3.267 | 628 | 635 | 263 (4) | 620 | 273 | 49 | 83 | 186 |
| lambda 0.1, WSD | 3 | 3.208 | 502 | 577 | 244 (2) | 504 | 227 | 33 | 52 | 164 |
| lambda 1 -> 0.1 at 1250 | 5 | 3.216 | 535 | 530 | 309 (4) | 536 | 265 | 47 | 72 | 164 |
| lambda 1 -> 0.1 at 2000 | 5 | 3.203 | 544 | 536 | 287 | 537 | 278 | 36 | 61 | 156 |
| lambda 1, WSD | 3 | 3.184 | 569 | 636 | 238 (2) | 592 | 341 | 14 | 20 | 77 |

## 4. The learning rate at a fixed weight decay

Slope of ln k on ln η over the runs of the cosine grid at one λ (± standard error; in brackets what a 2× higher η does, and the runs).

| task | λ = 0.1 (η 6e-4 to 4.8e-3) | λ = 1 (η 3e-4 to 2.4e-3) | both, with ln λ: ln η | ln λ |
|---|---|---|---|---|
| language | +0.39 ± 0.08 (1.31× larger; 16) | +0.35 ± 0.32 (1.27× larger; 14) | +0.30 ± 0.13 | +0.01 ± 0.09 |
| city | +0.24 ± 0.09 (1.18× larger; 16) | +0.34 ± 0.31 (1.27× larger; 14) | +0.23 ± 0.12 | +0.04 ± 0.09 |
| continent | +0.12 ± 0.08 (1.09× larger; 13) | +0.31 ± 0.31 (1.24× larger; 12) | +0.15 ± 0.11 | +0.03 ± 0.08 |
| capital | +0.43 ± 0.08 (1.35× larger; 16) | +0.37 ± 0.30 (1.29× larger; 14) | +0.33 ± 0.12 | +0.01 ± 0.09 |
| capital4 | +0.25 ± 0.10 (1.19× larger; 16) | +0.37 ± 0.21 (1.29× larger; 14) | +0.24 ± 0.09 | +0.06 ± 0.07 |
| SVA-PP | -0.67 ± 0.09 (1.59× smaller; 16) | -1.46 ± 0.27 (2.75× smaller; 14) | -1.03 ± 0.15 | -0.30 ± 0.11 |
| SVA-RC | -0.81 ± 0.10 (1.75× smaller; 16) | -1.49 ± 0.25 (2.82× smaller; 14) | -1.13 ± 0.14 | -0.33 ± 0.10 |
| greater-than | -0.93 ± 0.16 (1.90× smaller; 16) | -0.91 ± 0.14 (1.88× smaller; 14) | -0.90 ± 0.10 | -0.20 ± 0.07 |

Step by step at λ = 0.1: ratio of circuit sizes, the lower η over the higher (95% interval, Welch on logs).

| task | 6e-4 / 1.2e-3 | 1.2e-3 / 2.4e-3 | 2.4e-3 / 4.8e-3 | 6e-4 / 4.8e-3 |
|---|---|---|---|---|
| language | 0.86× (0.69–1.07), t = -1.9 | 0.46× (0.29–0.74), t = -6.9 | 1.23× (0.82–1.85), t = 1.3 | 0.49× (0.35–0.68), t = -5.1 |
| city | 0.71× (0.53–0.95), t = -3.0 | 0.58× (0.36–0.94), t = -3.4 | 1.58× (0.96–2.61), t = 3.1 | 0.65× (0.51–0.82), t = -4.4 |
| continent | 0.70× (0.44–1.12), t = -2.2 | 0.88× (0.19–4.04), t = -0.8 | 1.25× (0.49–3.23), t = 1.2 | 0.77× (0.49–1.22), t = -1.4 |
| capital | 0.78× (0.57–1.06), t = -2.0 | 0.45× (0.35–0.59), t = -11.4 | 1.29× (1.09–1.51), t = 4.0 | 0.45× (0.34–0.61), t = -6.5 |
| capital4 | 0.66× (0.44–1.00), t = -2.5 | 0.58× (0.39–0.85), t = -4.1 | 1.69× (1.27–2.26), t = 4.7 | 0.65× (0.46–0.92), t = -3.0 |
| SVA-PP | 2.14× (0.83–5.53), t = 3.0 | 1.69× (0.70–4.10), t = 2.0 | 1.10× (0.69–1.75), t = 0.5 | 3.99× (2.62–6.07), t = 8.2 |
| SVA-RC | 2.16× (1.70–2.75), t = 9.0 | 2.32× (1.45–3.71), t = 5.6 | 1.02× (0.56–1.87), t = 0.1 | 5.10× (2.88–9.04), t = 7.6 |
| greater-than | 1.96× (0.60–6.38), t = 1.8 | 1.40× (0.16–12.22), t = 0.5 | 2.68× (0.23–31.50), t = 1.6 | 7.35× (4.58–11.78), t = 9.8 |

## 5. Weight decay: at a fixed learning rate, and tuned against tuned

Ratio of circuit sizes, λ = 0.1 over λ = 1. Fixed: both at η = 6e-4, and both at η = 1.2e-3. Tuned: each λ at the learning rate with its lowest loss, λ = 0.1 at η = 4.8e-3 (loss 3.158) over λ = 1 at η = 1.2e-3 (loss 3.160).

| task | η = 6e-4 | η = 1.2e-3 | tuned |
|---|---|---|---|
| language | 1.03× (0.81–1.32), t = 0.3 | 1.56× (1.35–1.81), t = 8.3 | 2.75× (2.00–3.79), t = 7.9 |
| city | 1.01× (0.76–1.36), t = 0.1 | 1.53× (1.01–2.31), t = 2.6 | 1.67× (1.12–2.48), t = 3.3 |
| continent | 0.81× (0.51–1.29), t = -1.3 | 1.69× (1.35–2.12), t = 6.2 | 1.54× (1.17–2.03), t = 3.7 |
| capital | 0.97× (0.70–1.36), t = -0.2 | 1.60× (1.27–2.01), t = 6.1 | 2.74× (2.31–3.24), t = 14.4 |
| capital4 | 0.80× (0.56–1.15), t = -1.4 | 1.40× (0.95–2.06), t = 2.8 | 1.44× (1.16–1.78), t = 4.0 |
| SVA-PP | 2.80× (1.53–5.14), t = 4.4 | 2.47× (0.91–6.68), t = 3.6 | 1.33× (0.87–2.02), t = 1.8 |
| SVA-RC | 2.31× (0.98–5.42), t = 2.7 | 2.93× (2.10–4.08), t = 8.0 | 1.24× (0.70–2.21), t = 0.9 |
| greater-than | 1.30× (0.78–2.15), t = 1.2 | 1.46× (0.44–4.79), t = 1.0 | 0.39× (0.25–0.62), t = -4.7 |

## 6. The same final loss at different learning rates

Cells whose final loss is within 0.01 of the best (lambda 0.1, eta 2.4e-3: 3.1597, lambda 0.1, eta 4.8e-3: 3.1579, lambda 0.5, eta 1.2e-3: 3.1652, lambda 1, eta 1.2e-3: 3.1604). Ratio of circuit sizes against lambda 0.1, eta 4.8e-3.

| task | lambda 0.1, eta 2.4e-3 | lambda 0.5, eta 1.2e-3 | lambda 1, eta 1.2e-3 |
|---|---|---|---|
| language | 1.23× (0.82–1.85), t = 1.3 | 0.33× (0.24–0.45), t = -8.6 | 0.36× (0.26–0.50), t = -7.9 |
| city | 1.58× (0.96–2.61), t = 3.1 | 0.55× (0.47–0.65), t = -9.5 | 0.60× (0.40–0.89), t = -3.3 |
| continent | 1.25× (0.49–3.23), t = 1.2 | 0.65× (0.46–0.91), t = -3.5 | 0.65× (0.49–0.85), t = -3.7 |
| capital | 1.29× (1.09–1.51), t = 4.0 | 0.35× (0.30–0.41), t = -16.7 | 0.37× (0.31–0.43), t = -14.4 |
| capital4 | 1.69× (1.27–2.26), t = 4.7 | 0.64× (0.52–0.79), t = -5.5 | 0.70× (0.56–0.86), t = -4.0 |
| SVA-PP | 1.10× (0.69–1.75), t = 0.5 | 0.82× (0.42–1.61), t = -0.8 | 0.75× (0.50–1.15), t = -1.8 |
| SVA-RC | 1.02× (0.56–1.87), t = 0.1 | 0.75× (0.36–1.54), t = -1.0 | 0.81× (0.45–1.44), t = -0.9 |
| greater-than | 2.68× (0.23–31.50), t = 1.6 | 3.39× (0.93–12.40), t = 3.3 | 2.57× (1.62–4.08), t = 4.7 |

## 7. The schedule at the same peak learning rate, and the switches

Cosine over warmup-stable-decay at η = 6e-4 (the held rate has more summed learning rate), and the switch runs against the grid cell of their final λ at η = 6e-4 (switch over grid).

| task | cosine / held, λ = 0.1 | cosine / held, λ = 1 | lambda 1 -> 0.1 at 1250 / grid | lambda 1 -> 0.1 at 2000 / grid | lambda 0.1 -> 1 at 2000 / grid |
|---|---|---|---|---|---|
| language | 1.18× (0.75–1.85), t = 1.1 | 1.01× (0.61–1.67), t = 0.0 | 0.90× (0.65–1.27), t = -0.7 | 0.92× (0.69–1.22), t = -0.7 | 1.10× (0.85–1.42), t = 0.8 |
| city | 1.00× (0.53–1.88), t = 0.0 | 0.90× (0.45–1.77), t = -0.5 | 0.92× (0.66–1.28), t = -0.6 | 0.93× (0.68–1.26), t = -0.6 | 1.11× (0.81–1.52), t = 0.8 |
| continent | 1.00× (0.31–3.19), t = -0.0 | 1.26× (1.04–1.52), t = 3.3 | 1.27× (0.78–2.05), t = 1.6 | 1.18× (0.75–1.85), t = 1.0 | 0.88× (0.59–1.32), t = -0.9 |
| capital | 1.14× (0.71–1.82), t = 0.8 | 1.00× (0.74–1.34), t = -0.0 | 0.93× (0.64–1.36), t = -0.4 | 0.93× (0.66–1.32), t = -0.5 | 1.05× (0.76–1.45), t = 0.4 |
| capital4 | 1.07× (0.64–1.79), t = 0.3 | 0.89× (0.69–1.15), t = -1.2 | 1.09× (0.77–1.56), t = 0.6 | 1.15× (0.81–1.63), t = 0.9 | 0.90× (0.64–1.27), t = -0.7 |
| SVA-PP | 1.91× (0.78–4.65), t = 2.7 | 1.61× (0.86–3.03), t = 1.9 | 0.74× (0.40–1.38), t = -1.2 | 0.57× (0.26–1.22), t = -2.0 | 2.19× (1.19–4.02), t = 3.2 |
| SVA-RC | 1.86× (0.45–7.62), t = 1.8 | 2.08× (0.69–6.21), t = 1.7 | 0.74× (0.42–1.31), t = -1.4 | 0.63× (0.31–1.27), t = -1.8 | 1.96× (0.83–4.60), t = 2.1 |
| greater-than | 1.20× (0.41–3.47), t = 0.5 | 1.97× (1.28–3.02), t = 4.3 | 0.83× (0.44–1.56), t = -0.7 | 0.79× (0.42–1.50), t = -0.9 | 1.22× (0.67–2.23), t = 0.8 |

## 8. What predicts circuit size across all runs

R2 of ln k over the runs that pass the gate, on the final loss alone, on ln η and ln λ (peak η, final λ), and on all three; then the rank correlation of each task with SVA-PP and with greater-than across runs.

| task | runs | loss | ln η, ln λ | all three | ln η given loss and ln λ | with SVA-PP | with greater-than |
|---|---|---|---|---|---|---|---|
| language | 57 | 0.00 | 0.24 | 0.44 | +0.68 ± 0.11 | +0.10 | -0.11 |
| city | 57 | 0.00 | 0.17 | 0.30 | +0.51 ± 0.11 | +0.00 | -0.32 |
| continent | 45 | 0.00 | 0.07 | 0.11 | +0.22 ± 0.10 | +0.02 | -0.08 |
| capital | 57 | 0.02 | 0.30 | 0.47 | +0.67 ± 0.10 | -0.01 | -0.19 |
| capital4 | 57 | 0.04 | 0.22 | 0.25 | +0.34 ± 0.09 | -0.25 | -0.27 |
| SVA-PP | 57 | 0.76 | 0.46 | 0.83 | -0.08 ± 0.10 | +1.00 | +0.65 |
| SVA-RC | 57 | 0.70 | 0.54 | 0.79 | -0.30 ± 0.12 | +0.97 | +0.68 |
| greater-than | 57 | 0.33 | 0.63 | 0.63 | -0.81 ± 0.13 | +0.65 | +1.00 |

## 9. Without the one run at λ = 1, η = 2.4e-3

Not fixed in advance. That cell has one run, at the highest learning rate of λ = 1. Slope of ln k on ln η (95% interval): over the grid without that run (with ln λ), at λ = 1 without it (η 3e-4 to 1.2e-3), and at λ = 0.1 (η 6e-4 to 4.8e-3).

| task | grid without the run | λ = 1 without the run | λ = 0.1 |
|---|---|---|---|
| language | +0.13 (-0.07 to +0.32; 35 runs) | -0.36 (-0.53 to -0.19; 13 runs) | +0.39 (+0.23 to +0.56; 16 runs) |
| city | +0.06 (-0.12 to +0.24; 35 runs) | -0.30 (-0.64 to +0.04; 13 runs) | +0.24 (+0.06 to +0.43; 16 runs) |
| continent | +0.01 (-0.14 to +0.16; 27 runs) | -0.39 (-0.63 to -0.15; 11 runs) | +0.12 (-0.06 to +0.30; 13 runs) |
| capital | +0.18 (-0.01 to +0.36; 35 runs) | -0.27 (-0.46 to -0.08; 13 runs) | +0.43 (+0.26 to +0.59; 16 runs) |
| capital4 | +0.13 (-0.02 to +0.27; 35 runs) | -0.06 (-0.27 to +0.15; 13 runs) | +0.25 (+0.03 to +0.46; 16 runs) |
| SVA-PP | -1.07 (-1.38 to -0.76; 35 runs) | -1.84 (-2.40 to -1.29; 13 runs) | -0.67 (-0.87 to -0.47; 16 runs) |
| SVA-RC | -1.17 (-1.48 to -0.87; 35 runs) | -1.85 (-2.39 to -1.30; 13 runs) | -0.81 (-1.03 to -0.59; 16 runs) |
| greater-than | -0.88 (-1.10 to -0.66; 35 runs) | -0.81 (-1.18 to -0.44; 13 runs) | -0.93 (-1.26 to -0.59; 16 runs) |
