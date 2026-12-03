# More tasks on the final checkpoints of experiment 3 (task set facts)

57 runs, final checkpoint (step 4768). New tasks: language, city, continent, capital, capital4 (`task_k50.py`), k50 at the source position, geometric mean over template seeds 0, 1, 2, 3. A run counts for a task if clean and corrupted accuracy are at least 0.85 on every template seed, and a task counts if at least 52 runs pass. SVA and greater-than are repeated from experiment 3 for comparison.

## 1. Accuracy gate

| task | runs scored | runs passing | counts | lowest accuracy | median accuracy |
|---|---|---|---|---|---|
| language | 57 | 57 | yes | 0.97 | 0.99 |
| city | 57 | 57 | yes | 0.96 | 1.00 |
| continent | 57 | 45 | no | 0.64 | 0.91 |
| capital | 57 | 57 | yes | 0.99 | 1.00 |
| capital4 | 57 | 57 | yes | 0.87 | 1.00 |

Spread of k50 across the four template seeds within a run, and across training seeds within a cell (SD of ln k, pooled):

| task | template seeds | training seeds |
|---|---|---|
| language | 0.06 | 0.19 |
| city | 0.04 | 0.24 |
| continent | 0.04 | 0.20 |
| capital | 0.03 | 0.18 |
| capital4 | 0.12 | 0.15 |

## 2. The questions fixed in advance

Question 1: slope of ln k on ln η over the grid runs, with ln λ as a second regressor (95% interval); the task follows the learning rate if the interval is below zero. Question 2: λ = 1 at η = 1.2e-3 over λ = 0.1 at η = 4.8e-3, two cells with the same loss. Question 3: λ = 0.1 over λ = 1 at η = 6e-4, and with each λ at its best learning rate (the inverse of question 2).

| task | 1: slope on ln η | follows η | 2: same loss, 4× the learning rate | reading | 3: λ at η = 6e-4 | λ tuned |
|---|---|---|---|---|---|---|
| language | +0.30 (+0.05 to +0.55; 36 runs) | no | 0.39× (0.29–0.53), t = -7.8 | weight decay matters | 1.00× (0.78–1.29), t = 0.0 | 2.56× (1.90–3.44), t = 7.8 |
| city | +0.24 (-0.01 to +0.48; 36 runs) | no | 0.59× (0.40–0.86), t = -3.6 | weight decay matters | 1.01× (0.75–1.35), t = 0.1 | 1.70× (1.17–2.48), t = 3.6 |
| continent | +0.16 (-0.07 to +0.39; 28 runs) | no | 0.64× (0.49–0.83), t = -4.0 | weight decay matters | 0.84× (0.53–1.33), t = -1.1 | 1.57× (1.21–2.03), t = 4.0 |
| capital | +0.33 (+0.08 to +0.58; 36 runs) | no | 0.37× (0.31–0.45), t = -12.6 | weight decay matters | 0.99× (0.71–1.37), t = -0.1 | 2.68× (2.22–3.25), t = 12.6 |
| capital4 | +0.20 (+0.02 to +0.38; 36 runs) | no | 0.59× (0.50–0.69), t = -7.6 | weight decay matters | 0.85× (0.65–1.13), t = -1.3 | 1.69× (1.44–1.99), t = 7.6 |
| SVA-PP | -1.03 (-1.33 to -0.73; 36 runs) | yes | 0.75× (0.50–1.15), t = -1.8 | floor | 2.80× (1.53–5.14), t = 4.4 | 1.33× (0.87–2.02), t = 1.8 |
| SVA-RC | -1.13 (-1.42 to -0.84; 36 runs) | yes | 0.81× (0.45–1.44), t = -0.9 | floor | 2.31× (0.98–5.42), t = 2.7 | 1.24× (0.70–2.21), t = 0.9 |
| greater-than | -0.90 (-1.11 to -0.70; 36 runs) | yes | 2.57× (1.62–4.08), t = 4.7 | keeps the size η set | 1.30× (0.78–2.15), t = 1.2 | 0.39× (0.25–0.62), t = -4.7 |

New tasks that count and follow the learning rate: 0 of 4. Readings of question 2: keeps the size η set: 0, floor: 0, weight decay matters: 4, unresolved: 0.

## 3. Circuit size by cell

Geometric mean k per cell (number of runs passing the gate in brackets where not all do).

| cell | runs | final loss | language | city | continent | capital | capital4 | SVA-PP | SVA-RC | greater-than |
|---|---|---|---|---|---|---|---|---|---|---|
| lambda 0.1, eta 6e-4 | 5 | 3.265 | 544 | 577 | 255 (4) | 583 | 262 | 63 | 97 | 197 |
| lambda 0.1, eta 1.2e-3 | 3 | 3.194 | 646 | 806 | 359 (2) | 749 | 338 | 29 | 45 | 101 |
| lambda 0.1, eta 2.4e-3 | 3 | 3.160 | 1367 | 1373 | 404 (2) | 1635 | 581 | 17 | 19 | 72 |
| lambda 0.1, eta 4.8e-3 | 5 | 3.158 | 1089 | 905 | 335 | 1249 | 404 | 16 | 19 | 27 |
| lambda 0.5, eta 1.2e-3 | 3 | 3.165 | 376 | 495 | 211 (2) | 444 | 221 | 13 | 14 | 91 |
| lambda 1, eta 3e-4 | 3 | 3.375 | 656 | 833 | 314 (1) | 681 | 294 | 177 | 211 | 202 |
| lambda 1, eta 6e-4 | 5 | 3.212 | 543 | 571 | 304 | 591 | 307 | 22 | 42 | 152 |
| lambda 1, eta 1.2e-3 | 5 | 3.160 | 425 | 532 | 213 | 465 | 239 | 12 | 15 | 69 |
| lambda 1, eta 2.4e-3 | 1 | 3.182 | 6824 | 7149 | 1599 | 7309 | 1574 | 15 | 18 | 27 |
| lambda 2, eta 3e-4 | 3 | 3.342 | 750 | 754 | 300 (1) | 823 | 370 | 137 | 175 | 184 |
| lambda 0.1 -> 1 at 2000 | 5 | 3.267 | 580 | 634 | 272 (4) | 623 | 282 | 49 | 83 | 186 |
| lambda 0.1, WSD | 3 | 3.208 | 465 | 578 | 260 (2) | 507 | 236 | 33 | 52 | 164 |
| lambda 1 -> 0.1 at 1250 | 5 | 3.216 | 503 | 532 | 310 (4) | 543 | 273 | 47 | 72 | 164 |
| lambda 1 -> 0.1 at 2000 | 5 | 3.203 | 512 | 535 | 290 | 544 | 281 | 36 | 61 | 156 |
| lambda 1, WSD | 3 | 3.184 | 546 | 635 | 245 (2) | 598 | 328 | 14 | 20 | 77 |

## 4. The learning rate at a fixed weight decay

Slope of ln k on ln η over the runs of the cosine grid at one λ (± standard error; in brackets what a 2× higher η does, and the runs).

| task | λ = 0.1 (η 6e-4 to 4.8e-3) | λ = 1 (η 3e-4 to 2.4e-3) | both, with ln λ: ln η | ln λ |
|---|---|---|---|---|
| language | +0.38 ± 0.08 (1.30× larger; 16) | +0.36 ± 0.31 (1.29× larger; 14) | +0.30 ± 0.12 | +0.02 ± 0.09 |
| city | +0.25 ± 0.08 (1.19× larger; 16) | +0.35 ± 0.32 (1.27× larger; 14) | +0.24 ± 0.12 | +0.04 ± 0.09 |
| continent | +0.13 ± 0.08 (1.09× larger; 13) | +0.32 ± 0.31 (1.25× larger; 12) | +0.16 ± 0.11 | +0.03 ± 0.08 |
| capital | +0.41 ± 0.08 (1.33× larger; 16) | +0.39 ± 0.31 (1.31× larger; 14) | +0.33 ± 0.12 | +0.01 ± 0.09 |
| capital4 | +0.24 ± 0.07 (1.18× larger; 16) | +0.28 ± 0.21 (1.21× larger; 14) | +0.20 ± 0.09 | +0.03 ± 0.06 |
| SVA-PP | -0.67 ± 0.09 (1.59× smaller; 16) | -1.46 ± 0.27 (2.75× smaller; 14) | -1.03 ± 0.15 | -0.30 ± 0.11 |
| SVA-RC | -0.81 ± 0.10 (1.75× smaller; 16) | -1.49 ± 0.25 (2.82× smaller; 14) | -1.13 ± 0.14 | -0.33 ± 0.10 |
| greater-than | -0.93 ± 0.16 (1.90× smaller; 16) | -0.91 ± 0.14 (1.88× smaller; 14) | -0.90 ± 0.10 | -0.20 ± 0.07 |

Step by step at λ = 0.1: ratio of circuit sizes, the lower η over the higher (95% interval, Welch on logs).

| task | 6e-4 / 1.2e-3 | 1.2e-3 / 2.4e-3 | 2.4e-3 / 4.8e-3 | 6e-4 / 4.8e-3 |
|---|---|---|---|---|
| language | 0.84× (0.68–1.05), t = -2.1 | 0.47× (0.30–0.74), t = -6.9 | 1.26× (0.85–1.84), t = 1.5 | 0.50× (0.37–0.68), t = -5.2 |
| city | 0.72× (0.55–0.93), t = -3.1 | 0.59× (0.36–0.95), t = -3.5 | 1.52× (0.92–2.50), t = 2.9 | 0.64× (0.51–0.80), t = -4.7 |
| continent | 0.71× (0.44–1.14), t = -2.1 | 0.89× (0.20–3.91), t = -0.7 | 1.21× (0.39–3.70), t = 1.0 | 0.76× (0.48–1.20), t = -1.6 |
| capital | 0.78× (0.58–1.05), t = -2.1 | 0.46× (0.35–0.61), t = -11.9 | 1.31× (1.08–1.59), t = 3.9 | 0.47× (0.35–0.63), t = -6.2 |
| capital4 | 0.78× (0.59–1.02), t = -2.3 | 0.58× (0.48–0.71), t = -7.7 | 1.44× (1.21–1.71), t = 5.2 | 0.65× (0.50–0.85), t = -4.0 |
| SVA-PP | 2.14× (0.83–5.53), t = 3.0 | 1.69× (0.70–4.10), t = 2.0 | 1.10× (0.69–1.75), t = 0.5 | 3.99× (2.62–6.07), t = 8.2 |
| SVA-RC | 2.16× (1.70–2.75), t = 9.0 | 2.32× (1.45–3.71), t = 5.6 | 1.02× (0.56–1.87), t = 0.1 | 5.10× (2.88–9.04), t = 7.6 |
| greater-than | 1.96× (0.60–6.38), t = 1.8 | 1.40× (0.16–12.22), t = 0.5 | 2.68× (0.23–31.50), t = 1.6 | 7.35× (4.58–11.78), t = 9.8 |

## 5. Weight decay: at a fixed learning rate, and tuned against tuned

Ratio of circuit sizes, λ = 0.1 over λ = 1. Fixed: both at η = 6e-4, and both at η = 1.2e-3. Tuned: each λ at the learning rate with its lowest loss, λ = 0.1 at η = 4.8e-3 (loss 3.158) over λ = 1 at η = 1.2e-3 (loss 3.160).

| task | η = 6e-4 | η = 1.2e-3 | tuned |
|---|---|---|---|
| language | 1.00× (0.78–1.29), t = 0.0 | 1.52× (1.31–1.76), t = 7.5 | 2.56× (1.90–3.44), t = 7.8 |
| city | 1.01× (0.75–1.35), t = 0.1 | 1.51× (1.03–2.23), t = 2.7 | 1.70× (1.17–2.48), t = 3.6 |
| continent | 0.84× (0.53–1.33), t = -1.1 | 1.68× (1.29–2.19), t = 5.6 | 1.57× (1.21–2.03), t = 4.0 |
| capital | 0.99× (0.71–1.37), t = -0.1 | 1.61× (1.28–2.02), t = 6.3 | 2.68× (2.22–3.25), t = 12.6 |
| capital4 | 0.85× (0.65–1.13), t = -1.3 | 1.42× (1.18–1.70), t = 4.9 | 1.69× (1.44–1.99), t = 7.6 |
| SVA-PP | 2.80× (1.53–5.14), t = 4.4 | 2.47× (0.91–6.68), t = 3.6 | 1.33× (0.87–2.02), t = 1.8 |
| SVA-RC | 2.31× (0.98–5.42), t = 2.7 | 2.93× (2.10–4.08), t = 8.0 | 1.24× (0.70–2.21), t = 0.9 |
| greater-than | 1.30× (0.78–2.15), t = 1.2 | 1.46× (0.44–4.79), t = 1.0 | 0.39× (0.25–0.62), t = -4.7 |

## 6. The same final loss at different learning rates

Cells whose final loss is within 0.01 of the best (lambda 0.1, eta 2.4e-3: 3.1597, lambda 0.1, eta 4.8e-3: 3.1579, lambda 0.5, eta 1.2e-3: 3.1652, lambda 1, eta 1.2e-3: 3.1604). Ratio of circuit sizes against lambda 0.1, eta 4.8e-3.

| task | lambda 0.1, eta 2.4e-3 | lambda 0.5, eta 1.2e-3 | lambda 1, eta 1.2e-3 |
|---|---|---|---|
| language | 1.26× (0.85–1.84), t = 1.5 | 0.35× (0.25–0.47), t = -8.5 | 0.39× (0.29–0.53), t = -7.8 |
| city | 1.52× (0.92–2.50), t = 2.9 | 0.55× (0.46–0.64), t = -9.1 | 0.59× (0.40–0.86), t = -3.6 |
| continent | 1.21× (0.39–3.70), t = 1.0 | 0.63× (0.48–0.83), t = -4.4 | 0.64× (0.49–0.83), t = -4.0 |
| capital | 1.31× (1.08–1.59), t = 3.9 | 0.36× (0.29–0.43), t = -14.6 | 0.37× (0.31–0.45), t = -12.6 |
| capital4 | 1.44× (1.21–1.71), t = 5.2 | 0.55× (0.47–0.63), t = -11.1 | 0.59× (0.50–0.69), t = -7.6 |
| SVA-PP | 1.10× (0.69–1.75), t = 0.5 | 0.82× (0.42–1.61), t = -0.8 | 0.75× (0.50–1.15), t = -1.8 |
| SVA-RC | 1.02× (0.56–1.87), t = 0.1 | 0.75× (0.36–1.54), t = -1.0 | 0.81× (0.45–1.44), t = -0.9 |
| greater-than | 2.68× (0.23–31.50), t = 1.6 | 3.39× (0.93–12.40), t = 3.3 | 2.57× (1.62–4.08), t = 4.7 |

## 7. The schedule at the same peak learning rate, and the switches

Cosine over warmup-stable-decay at η = 6e-4 (the held rate has more summed learning rate), and the switch runs against the grid cell of their final λ at η = 6e-4 (switch over grid).

| task | cosine / held, λ = 0.1 | cosine / held, λ = 1 | lambda 1 -> 0.1 at 1250 / grid | lambda 1 -> 0.1 at 2000 / grid | lambda 0.1 -> 1 at 2000 / grid |
|---|---|---|---|---|---|
| language | 1.17× (0.73–1.86), t = 1.0 | 0.99× (0.62–1.60), t = -0.0 | 0.92× (0.66–1.30), t = -0.5 | 0.94× (0.70–1.27), t = -0.5 | 1.07× (0.82–1.39), t = 0.6 |
| city | 1.00× (0.54–1.85), t = -0.0 | 0.90× (0.47–1.71), t = -0.5 | 0.92× (0.68–1.26), t = -0.6 | 0.93× (0.69–1.25), t = -0.6 | 1.11× (0.81–1.52), t = 0.8 |
| continent | 0.98× (0.25–3.80), t = -0.1 | 1.24× (1.02–1.52), t = 3.2 | 1.22× (0.75–1.97), t = 1.3 | 1.14× (0.72–1.80), t = 0.8 | 0.89× (0.58–1.38), t = -0.7 |
| capital | 1.15× (0.71–1.86), t = 0.8 | 0.99× (0.74–1.32), t = -0.1 | 0.93× (0.64–1.36), t = -0.4 | 0.93× (0.66–1.31), t = -0.5 | 1.05× (0.77–1.45), t = 0.4 |
| capital4 | 1.11× (0.72–1.72), t = 0.7 | 0.94× (0.76–1.15), t = -0.8 | 1.04× (0.78–1.40), t = 0.3 | 1.07× (0.82–1.41), t = 0.6 | 0.92× (0.70–1.21), t = -0.7 |
| SVA-PP | 1.91× (0.78–4.65), t = 2.7 | 1.61× (0.86–3.03), t = 1.9 | 0.74× (0.40–1.38), t = -1.2 | 0.57× (0.26–1.22), t = -2.0 | 2.19× (1.19–4.02), t = 3.2 |
| SVA-RC | 1.86× (0.45–7.62), t = 1.8 | 2.08× (0.69–6.21), t = 1.7 | 0.74× (0.42–1.31), t = -1.4 | 0.63× (0.31–1.27), t = -1.8 | 1.96× (0.83–4.60), t = 2.1 |
| greater-than | 1.20× (0.41–3.47), t = 0.5 | 1.97× (1.28–3.02), t = 4.3 | 0.83× (0.44–1.56), t = -0.7 | 0.79× (0.42–1.50), t = -0.9 | 1.22× (0.67–2.23), t = 0.8 |

## 8. What predicts circuit size across all runs

R2 of ln k over the runs that pass the gate, on the final loss alone, on ln η and ln λ (peak η, final λ), and on all three; then the rank correlation of each task with SVA-PP and with greater-than across runs.

| task | runs | loss | ln η, ln λ | all three | ln η given loss and ln λ | with SVA-PP | with greater-than |
|---|---|---|---|---|---|---|---|
| language | 57 | 0.00 | 0.24 | 0.42 | +0.64 ± 0.11 | +0.06 | -0.14 |
| city | 57 | 0.00 | 0.18 | 0.30 | +0.52 ± 0.11 | -0.00 | -0.32 |
| continent | 45 | 0.00 | 0.08 | 0.13 | +0.24 ± 0.10 | +0.02 | -0.07 |
| capital | 57 | 0.01 | 0.28 | 0.45 | +0.67 ± 0.10 | -0.01 | -0.19 |
| capital4 | 57 | 0.01 | 0.20 | 0.27 | +0.36 ± 0.08 | -0.11 | -0.25 |
| SVA-PP | 57 | 0.76 | 0.46 | 0.83 | -0.08 ± 0.10 | +1.00 | +0.65 |
| SVA-RC | 57 | 0.70 | 0.54 | 0.79 | -0.30 ± 0.12 | +0.97 | +0.68 |
| greater-than | 57 | 0.33 | 0.63 | 0.63 | -0.81 ± 0.13 | +0.65 | +1.00 |

## 9. Without the one run at λ = 1, η = 2.4e-3

Not fixed in advance. That cell has one run, at the highest learning rate of λ = 1. Slope of ln k on ln η (95% interval): over the grid without that run (with ln λ), at λ = 1 without it (η 3e-4 to 1.2e-3), and at λ = 0.1 (η 6e-4 to 4.8e-3).

| task | grid without the run | λ = 1 without the run | λ = 0.1 |
|---|---|---|---|
| language | +0.13 (-0.06 to +0.32; 35 runs) | -0.32 (-0.49 to -0.14; 13 runs) | +0.38 (+0.22 to +0.55; 16 runs) |
| city | +0.07 (-0.10 to +0.24; 35 runs) | -0.30 (-0.62 to +0.02; 13 runs) | +0.25 (+0.08 to +0.43; 16 runs) |
| continent | +0.02 (-0.13 to +0.16; 27 runs) | -0.37 (-0.60 to -0.14; 11 runs) | +0.13 (-0.05 to +0.30; 13 runs) |
| capital | +0.16 (-0.02 to +0.35; 35 runs) | -0.28 (-0.47 to -0.09; 13 runs) | +0.41 (+0.25 to +0.58; 16 runs) |
| capital4 | +0.09 (-0.05 to +0.23; 35 runs) | -0.17 (-0.35 to +0.01; 13 runs) | +0.24 (+0.09 to +0.40; 16 runs) |
| SVA-PP | -1.07 (-1.38 to -0.76; 35 runs) | -1.84 (-2.40 to -1.29; 13 runs) | -0.67 (-0.87 to -0.47; 16 runs) |
| SVA-RC | -1.17 (-1.48 to -0.87; 35 runs) | -1.85 (-2.39 to -1.30; 13 runs) | -0.81 (-1.03 to -0.59; 16 runs) |
| greater-than | -0.88 (-1.10 to -0.66; 35 runs) | -0.81 (-1.18 to -0.44; 13 runs) | -0.93 (-1.26 to -0.59; 16 runs) |
