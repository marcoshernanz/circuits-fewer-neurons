# More tasks on the final checkpoints of experiment 3 (template seed 0)

57 runs, final checkpoint (step 4768). New tasks: dn, gender, bracket, capital, verb (`task_k50.py`), k50 at the source position, geometric mean over template seeds 0. A run counts for a task if clean and corrupted accuracy are at least 0.85 on every template seed, and a task counts if at least 52 runs pass. SVA and greater-than are repeated from experiment 3 for comparison.

## 1. Accuracy gate

| task | runs scored | runs passing | counts | lowest accuracy | median accuracy |
|---|---|---|---|---|---|
| dn | 57 | 57 | yes | 0.89 | 0.93 |
| gender | 57 | 57 | yes | 0.97 | 1.00 |
| bracket | 57 | 57 | yes | 1.00 | 1.00 |
| capital | 57 | 57 | yes | 0.99 | 1.00 |
| verb | 57 | 56 | yes | 0.99 | 1.00 |

Spread of k50 across the four template seeds within a run, and across training seeds within a cell (SD of ln k, pooled):

| task | template seeds | training seeds |
|---|---|---|
| dn | — | 0.38 |
| gender | — | 0.51 |
| bracket | — | 0.85 |
| capital | — | 0.18 |
| verb | — | 0.77 |

## 2. The questions fixed in advance

Question 1: slope of ln k on ln η over the grid runs, with ln λ as a second regressor (95% interval); the task follows the learning rate if the interval is below zero. Question 2: λ = 1 at η = 1.2e-3 over λ = 0.1 at η = 4.8e-3, two cells with the same loss. Question 3: λ = 0.1 over λ = 1 at η = 6e-4, and with each λ at its best learning rate (the inverse of question 2).

| task | 1: slope on ln η | follows η | 2: same loss, 4× the learning rate | reading | 3: λ at η = 6e-4 | λ tuned |
|---|---|---|---|---|---|---|
| dn | -0.84 (-1.04 to -0.65; 36 runs) | yes | 1.58× (1.01–2.49), t = 2.4 | keeps the size η set | 0.97× (0.69–1.35), t = -0.3 | 0.63× (0.40–0.99), t = -2.4 |
| gender | -1.15 (-1.46 to -0.84; 36 runs) | yes | 4.49× (1.10–18.31), t = 2.5 | keeps the size η set | 1.19× (0.78–1.80), t = 1.1 | 0.22× (0.05–0.91), t = -2.5 |
| bracket | -1.23 (-1.65 to -0.82; 36 runs) | yes | 1.57× (0.37–6.60), t = 0.8 | unresolved | 0.87× (0.39–1.93), t = -0.4 | 0.64× (0.15–2.69), t = -0.8 |
| capital | +0.33 (+0.09 to +0.57; 36 runs) | no | 0.37× (0.31–0.43), t = -14.4 | weight decay matters | 0.97× (0.70–1.36), t = -0.2 | 2.74× (2.31–3.24), t = 14.4 |
| verb | -0.62 (-1.10 to -0.14; 35 runs) | yes | 0.93× (0.21–4.05), t = -0.1 | unresolved | 0.55× (0.31–0.97), t = -2.6 | 1.07× (0.25–4.67), t = 0.1 |
| SVA-PP | -1.03 (-1.33 to -0.73; 36 runs) | yes | 0.75× (0.50–1.15), t = -1.8 | floor | 2.80× (1.53–5.14), t = 4.4 | 1.33× (0.87–2.02), t = 1.8 |
| SVA-RC | -1.13 (-1.42 to -0.84; 36 runs) | yes | 0.81× (0.45–1.44), t = -0.9 | floor | 2.31× (0.98–5.42), t = 2.7 | 1.24× (0.70–2.21), t = 0.9 |
| greater-than | -0.90 (-1.11 to -0.70; 36 runs) | yes | 2.57× (1.62–4.08), t = 4.7 | keeps the size η set | 1.30× (0.78–2.15), t = 1.2 | 0.39× (0.25–0.62), t = -4.7 |

New tasks that count and follow the learning rate: 4 of 5. Readings of question 2: keeps the size η set: 2, floor: 0, weight decay matters: 1, unresolved: 2.

## 3. Circuit size by cell

Geometric mean k per cell (number of runs passing the gate in brackets where not all do).

| cell | runs | final loss | dn | gender | bracket | capital | verb | SVA-PP | SVA-RC | greater-than |
|---|---|---|---|---|---|---|---|---|---|---|
| lambda 0.1, eta 6e-4 | 5 | 3.265 | 215 | 146 | 110 | 575 | 586 | 63 | 97 | 197 |
| lambda 0.1, eta 1.2e-3 | 3 | 3.194 | 127 | 49 | 64 | 740 | 504 | 29 | 45 | 101 |
| lambda 0.1, eta 2.4e-3 | 3 | 3.160 | 74 | 38 | 33 | 1632 | 1178 | 17 | 19 | 72 |
| lambda 0.1, eta 4.8e-3 | 5 | 3.158 | 45 | 9 | 14 | 1269 | 193 (4) | 16 | 19 | 27 |
| lambda 0.5, eta 1.2e-3 | 3 | 3.165 | 69 | 57 | 17 | 441 | 283 | 13 | 14 | 91 |
| lambda 1, eta 3e-4 | 3 | 3.375 | 344 | 189 | 219 | 669 | 1012 | 177 | 211 | 202 |
| lambda 1, eta 6e-4 | 5 | 3.212 | 222 | 123 | 127 | 590 | 1065 | 22 | 42 | 152 |
| lambda 1, eta 1.2e-3 | 5 | 3.160 | 71 | 40 | 22 | 464 | 180 | 12 | 15 | 69 |
| lambda 1, eta 2.4e-3 | 1 | 3.182 | 116 | 73 | 22 | 6471 | 832 | 15 | 18 | 27 |
| lambda 2, eta 3e-4 | 3 | 3.342 | 376 | 228 | 244 | 801 | 1340 | 137 | 175 | 184 |
| lambda 0.1 -> 1 at 2000 | 5 | 3.267 | 247 | 153 | 120 | 620 | 658 | 49 | 83 | 186 |
| lambda 0.1, WSD | 3 | 3.208 | 145 | 111 | 66 | 504 | 436 | 33 | 52 | 164 |
| lambda 1 -> 0.1 at 1250 | 5 | 3.216 | 221 | 123 | 100 | 536 | 612 | 47 | 72 | 164 |
| lambda 1 -> 0.1 at 2000 | 5 | 3.203 | 205 | 122 | 112 | 537 | 691 | 36 | 61 | 156 |
| lambda 1, WSD | 3 | 3.184 | 113 | 58 | 42 | 592 | 402 | 14 | 20 | 77 |

## 4. The learning rate at a fixed weight decay

Slope of ln k on ln η over the runs of the cosine grid at one λ (± standard error; in brackets what a 2× higher η does, and the runs).

| task | λ = 0.1 (η 6e-4 to 4.8e-3) | λ = 1 (η 3e-4 to 2.4e-3) | both, with ln λ: ln η | ln λ |
|---|---|---|---|---|
| dn | -0.75 ± 0.10 (1.68× smaller; 16) | -0.91 ± 0.19 (1.88× smaller; 14) | -0.84 ± 0.10 | -0.10 ± 0.07 |
| gender | -1.28 ± 0.21 (2.44× smaller; 16) | -0.87 ± 0.29 (1.83× smaller; 14) | -1.15 ± 0.15 | -0.07 ± 0.11 |
| bracket | -0.99 ± 0.16 (1.98× smaller; 16) | -1.52 ± 0.38 (2.86× smaller; 14) | -1.23 ± 0.20 | -0.22 ± 0.15 |
| capital | +0.43 ± 0.08 (1.35× larger; 16) | +0.37 ± 0.30 (1.29× larger; 14) | +0.33 ± 0.12 | +0.01 ± 0.09 |
| verb | -0.38 ± 0.28 (1.30× smaller; 15) | -0.87 ± 0.44 (1.83× smaller; 14) | -0.62 ± 0.24 | -0.12 ± 0.17 |
| SVA-PP | -0.67 ± 0.09 (1.59× smaller; 16) | -1.46 ± 0.27 (2.75× smaller; 14) | -1.03 ± 0.15 | -0.30 ± 0.11 |
| SVA-RC | -0.81 ± 0.10 (1.75× smaller; 16) | -1.49 ± 0.25 (2.82× smaller; 14) | -1.13 ± 0.14 | -0.33 ± 0.10 |
| greater-than | -0.93 ± 0.16 (1.90× smaller; 16) | -0.91 ± 0.14 (1.88× smaller; 14) | -0.90 ± 0.10 | -0.20 ± 0.07 |

Step by step at λ = 0.1: ratio of circuit sizes, the lower η over the higher (95% interval, Welch on logs).

| task | 6e-4 / 1.2e-3 | 1.2e-3 / 2.4e-3 | 2.4e-3 / 4.8e-3 | 6e-4 / 4.8e-3 |
|---|---|---|---|---|
| dn | 1.69× (0.60–4.79), t = 2.1 | 1.72× (0.50–5.93), t = 1.3 | 1.64× (0.46–5.83), t = 1.3 | 4.76× (3.19–7.12), t = 10.2 |
| gender | 2.98× (0.28–32.29), t = 1.9 | 1.28× (0.18–9.30), t = 0.4 | 4.32× (1.12–16.72), t = 2.6 | 16.45× (4.69–57.66), t = 6.2 |
| bracket | 1.72× (0.17–17.89), t = 0.9 | 1.93× (0.23–16.47), t = 0.9 | 2.36× (0.62–9.08), t = 2.1 | 7.86× (4.42–13.98), t = 8.3 |
| capital | 0.78× (0.57–1.06), t = -2.0 | 0.45× (0.35–0.59), t = -11.4 | 1.29× (1.09–1.51), t = 4.0 | 0.45× (0.34–0.61), t = -6.5 |
| verb | 1.16× (0.11–12.21), t = 0.3 | 0.43× (0.03–5.25), t = -1.0 | 6.10× (0.48–77.25), t = 2.4 | 3.03× (1.32–6.96), t = 3.8 |
| SVA-PP | 2.14× (0.83–5.53), t = 3.0 | 1.69× (0.70–4.10), t = 2.0 | 1.10× (0.69–1.75), t = 0.5 | 3.99× (2.62–6.07), t = 8.2 |
| SVA-RC | 2.16× (1.70–2.75), t = 9.0 | 2.32× (1.45–3.71), t = 5.6 | 1.02× (0.56–1.87), t = 0.1 | 5.10× (2.88–9.04), t = 7.6 |
| greater-than | 1.96× (0.60–6.38), t = 1.8 | 1.40× (0.16–12.22), t = 0.5 | 2.68× (0.23–31.50), t = 1.6 | 7.35× (4.58–11.78), t = 9.8 |

## 5. Weight decay: at a fixed learning rate, and tuned against tuned

Ratio of circuit sizes, λ = 0.1 over λ = 1. Fixed: both at η = 6e-4, and both at η = 1.2e-3. Tuned: each λ at the learning rate with its lowest loss, λ = 0.1 at η = 4.8e-3 (loss 3.158) over λ = 1 at η = 1.2e-3 (loss 3.160).

| task | η = 6e-4 | η = 1.2e-3 | tuned |
|---|---|---|---|
| dn | 0.97× (0.69–1.35), t = -0.3 | 1.77× (0.73–4.30), t = 2.0 | 0.63× (0.40–0.99), t = -2.4 |
| gender | 1.19× (0.78–1.80), t = 1.1 | 1.23× (0.18–8.21), t = 0.3 | 0.22× (0.05–0.91), t = -2.5 |
| bracket | 0.87× (0.39–1.93), t = -0.4 | 2.91× (0.36–23.54), t = 1.3 | 0.64× (0.15–2.69), t = -0.8 |
| capital | 0.97× (0.70–1.36), t = -0.2 | 1.60× (1.27–2.01), t = 6.1 | 2.74× (2.31–3.24), t = 14.4 |
| verb | 0.55× (0.31–0.97), t = -2.6 | 2.80× (0.38–20.44), t = 1.3 | 1.07× (0.25–4.67), t = 0.1 |
| SVA-PP | 2.80× (1.53–5.14), t = 4.4 | 2.47× (0.91–6.68), t = 3.6 | 1.33× (0.87–2.02), t = 1.8 |
| SVA-RC | 2.31× (0.98–5.42), t = 2.7 | 2.93× (2.10–4.08), t = 8.0 | 1.24× (0.70–2.21), t = 0.9 |
| greater-than | 1.30× (0.78–2.15), t = 1.2 | 1.46× (0.44–4.79), t = 1.0 | 0.39× (0.25–0.62), t = -4.7 |

## 6. The same final loss at different learning rates

Cells whose final loss is within 0.01 of the best (lambda 0.1, eta 2.4e-3: 3.1597, lambda 0.1, eta 4.8e-3: 3.1579, lambda 0.5, eta 1.2e-3: 3.1652, lambda 1, eta 1.2e-3: 3.1604). Ratio of circuit sizes against lambda 0.1, eta 4.8e-3.

| task | lambda 0.1, eta 2.4e-3 | lambda 0.5, eta 1.2e-3 | lambda 1, eta 1.2e-3 |
|---|---|---|---|
| dn | 1.64× (0.46–5.83), t = 1.3 | 1.54× (0.47–5.04), t = 1.2 | 1.58× (1.01–2.49), t = 2.4 |
| gender | 4.32× (1.12–16.72), t = 2.6 | 6.44× (1.84–22.53), t = 3.7 | 4.49× (1.10–18.31), t = 2.5 |
| bracket | 2.36× (0.62–9.08), t = 2.1 | 1.25× (0.01–120.31), t = 0.2 | 1.57× (0.37–6.60), t = 0.8 |
| capital | 1.29× (1.09–1.51), t = 4.0 | 0.35× (0.30–0.41), t = -16.7 | 0.37× (0.31–0.43), t = -14.4 |
| verb | 6.10× (0.48–77.25), t = 2.4 | 1.46× (0.04–60.97), t = 0.4 | 0.93× (0.21–4.05), t = -0.1 |
| SVA-PP | 1.10× (0.69–1.75), t = 0.5 | 0.82× (0.42–1.61), t = -0.8 | 0.75× (0.50–1.15), t = -1.8 |
| SVA-RC | 1.02× (0.56–1.87), t = 0.1 | 0.75× (0.36–1.54), t = -1.0 | 0.81× (0.45–1.44), t = -0.9 |
| greater-than | 2.68× (0.23–31.50), t = 1.6 | 3.39× (0.93–12.40), t = 3.3 | 2.57× (1.62–4.08), t = 4.7 |

## 7. The schedule at the same peak learning rate, and the switches

Cosine over warmup-stable-decay at η = 6e-4 (the held rate has more summed learning rate), and the switch runs against the grid cell of their final λ at η = 6e-4 (switch over grid).

| task | cosine / held, λ = 0.1 | cosine / held, λ = 1 | lambda 1 -> 0.1 at 1250 / grid | lambda 1 -> 0.1 at 2000 / grid | lambda 0.1 -> 1 at 2000 / grid |
|---|---|---|---|---|---|
| dn | 1.48× (0.76–2.89), t = 2.3 | 1.96× (0.50–7.75), t = 1.8 | 1.03× (0.83–1.27), t = 0.3 | 0.96× (0.69–1.33), t = -0.3 | 1.11× (0.79–1.56), t = 0.7 |
| gender | 1.32× (1.09–1.59), t = 3.8 | 2.12× (1.28–3.50), t = 3.7 | 0.84× (0.62–1.15), t = -1.4 | 0.83× (0.56–1.24), t = -1.2 | 1.25× (0.82–1.90), t = 1.4 |
| bracket | 1.67× (0.32–8.88), t = 1.0 | 3.04× (0.43–21.49), t = 1.8 | 0.91× (0.37–2.26), t = -0.2 | 1.02× (0.41–2.55), t = 0.0 | 0.95× (0.41–2.17), t = -0.2 |
| capital | 1.14× (0.71–1.82), t = 0.8 | 1.00× (0.74–1.34), t = -0.0 | 0.93× (0.64–1.36), t = -0.4 | 0.93× (0.66–1.32), t = -0.5 | 1.05× (0.76–1.45), t = 0.4 |
| verb | 1.34× (0.59–3.09), t = 1.2 | 2.65× (0.48–14.78), t = 1.9 | 1.05× (0.63–1.72), t = 0.2 | 1.18× (0.81–1.71), t = 1.0 | 0.62× (0.34–1.12), t = -1.9 |
| SVA-PP | 1.91× (0.78–4.65), t = 2.7 | 1.61× (0.86–3.03), t = 1.9 | 0.74× (0.40–1.38), t = -1.2 | 0.57× (0.26–1.22), t = -2.0 | 2.19× (1.19–4.02), t = 3.2 |
| SVA-RC | 1.86× (0.45–7.62), t = 1.8 | 2.08× (0.69–6.21), t = 1.7 | 0.74× (0.42–1.31), t = -1.4 | 0.63× (0.31–1.27), t = -1.8 | 1.96× (0.83–4.60), t = 2.1 |
| greater-than | 1.20× (0.41–3.47), t = 0.5 | 1.97× (1.28–3.02), t = 4.3 | 0.83× (0.44–1.56), t = -0.7 | 0.79× (0.42–1.50), t = -0.9 | 1.22× (0.67–2.23), t = 0.8 |

## 8. What predicts circuit size across all runs

R2 of ln k over the runs that pass the gate, on the final loss alone, on ln η and ln λ (peak η, final λ), and on all three; then the rank correlation of each task with SVA-PP and with greater-than across runs.

| task | runs | loss | ln η, ln λ | all three | ln η given loss and ln λ | with SVA-PP | with greater-than |
|---|---|---|---|---|---|---|---|
| dn | 57 | 0.56 | 0.68 | 0.73 | -0.58 ± 0.10 | +0.75 | +0.78 |
| gender | 57 | 0.42 | 0.70 | 0.70 | -1.06 ± 0.15 | +0.69 | +0.69 |
| bracket | 57 | 0.41 | 0.49 | 0.53 | -0.78 ± 0.22 | +0.69 | +0.76 |
| capital | 57 | 0.02 | 0.30 | 0.47 | +0.67 ± 0.10 | -0.01 | -0.19 |
| verb | 56 | 0.17 | 0.16 | 0.19 | -0.27 ± 0.23 | +0.41 | +0.36 |
| SVA-PP | 57 | 0.76 | 0.46 | 0.83 | -0.08 ± 0.10 | +1.00 | +0.65 |
| SVA-RC | 57 | 0.70 | 0.54 | 0.79 | -0.30 ± 0.12 | +0.97 | +0.68 |
| greater-than | 57 | 0.33 | 0.63 | 0.63 | -0.81 ± 0.13 | +0.65 | +1.00 |

## 9. Without the one run at λ = 1, η = 2.4e-3

Not fixed in advance. That cell has one run, at the highest learning rate of λ = 1. Slope of ln k on ln η (95% interval): over the grid without that run (with ln λ), at λ = 1 without it (η 3e-4 to 1.2e-3), and at λ = 0.1 (η 6e-4 to 4.8e-3).

| task | grid without the run | λ = 1 without the run | λ = 0.1 |
|---|---|---|---|
| dn | -0.90 (-1.10 to -0.71; 35 runs) | -1.18 (-1.56 to -0.80; 13 runs) | -0.75 (-0.96 to -0.54; 16 runs) |
| gender | -1.25 (-1.56 to -0.94; 35 runs) | -1.17 (-1.88 to -0.47; 13 runs) | -1.28 (-1.74 to -0.82; 16 runs) |
| bracket | -1.26 (-1.70 to -0.82; 35 runs) | -1.75 (-2.74 to -0.75; 13 runs) | -0.99 (-1.34 to -0.64; 16 runs) |
| capital | +0.18 (-0.01 to +0.36; 35 runs) | -0.27 (-0.46 to -0.08; 13 runs) | +0.43 (+0.26 to +0.59; 16 runs) |
| verb | -0.72 (-1.22 to -0.21; 34 runs) | -1.38 (-2.42 to -0.33; 13 runs) | -0.38 (-0.98 to +0.22; 15 runs) |
| SVA-PP | -1.07 (-1.38 to -0.76; 35 runs) | -1.84 (-2.40 to -1.29; 13 runs) | -0.67 (-0.87 to -0.47; 16 runs) |
| SVA-RC | -1.17 (-1.48 to -0.87; 35 runs) | -1.85 (-2.39 to -1.30; 13 runs) | -0.81 (-1.03 to -0.59; 16 runs) |
| greater-than | -0.88 (-1.10 to -0.66; 35 runs) | -0.81 (-1.18 to -0.44; 13 runs) | -0.93 (-1.26 to -0.59; 16 runs) |
