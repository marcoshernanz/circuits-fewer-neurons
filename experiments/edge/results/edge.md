# Learning rates at and above the optimum

62 runs, of which 5 are new (section 8 adds the runs of a second launch). Final checkpoint (step 4768); k is the geometric mean of k50 over four template seeds, with a gate of 0.85 on accuracy. Rule index: geometric mean of k on dn, gender, bracket and greater-than. Fact index: geometric mean of k on capital, language and city. Ratios: Welch on ln k, 95% interval.

## The new runs

| run | final loss | rule index | dn | gender | bracket | greater-than | verb | SVA-PP | SVA-RC | fact index | capital | language | city | capital4 | continent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `s4_wd0.1_lr2.4e-3` | 3.1579 | 44 | 81 | 49 | 20 | 46 | 1,377 | 29 | 28 | 1,010 | 974 | 1,002 | 1,056 | 412 | 362 |
| `s5_wd0.1_lr2.4e-3` | 3.1620 | 61 | 78 | 72 | 54 | 46 | 828 | 49 | 103 | 1,598 | 1,403 | 1,493 | 1,948 | 527 | 550 |
| `s1_wd0.1_lr9.6e-3` | 3.1963 | 9 | 13 | 4 | 5 | 18 | 177 | 7 | 8 | 1,731 | 1,914 | 1,708 | 1,588 | 654 | 459 |
| `s2_wd1.0_lr2.4e-3` | 3.1776 | 16 | 38 | 2 | 21 | 39 | 1,698 | 16 | 22 | 4,909 | 5,295 | 5,048 | 4,425 | 1,242 | 1,102 |
| `s3_wd1.0_lr2.4e-3` | 3.1793 | 25 | 74 | 5 | 37 | 27 | no k50 | 13 | 15 | no k50 | no k50 | 4,531 | 5,513 | 1,919 | 1,021 |

Lowest accuracy over the four template seeds (clean and corrupted prompts):

| run | dn | gender | bracket | verb | capital | language | city | capital4 | continent |
|---|---|---|---|---|---|---|---|---|---|
| `s4_wd0.1_lr2.4e-3` | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 0.91 |
| `s5_wd0.1_lr2.4e-3` | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.92 |
| `s1_wd0.1_lr9.6e-3` | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.91 |
| `s2_wd1.0_lr2.4e-3` | 0.89 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 |
| `s3_wd1.0_lr2.4e-3` | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.92 |

## 1. The same loss at the same weight decay: λ = 0.1, η = 2.4e-3 over η = 4.8e-3

Final loss: 3.1598 (5 runs) and 3.1579 (5 runs); difference +0.0019 (-0.0027 to +0.0065). Condition (less than 0.005 apart): met.

Rule index: 2.55× (1.70–3.84), t = 5.9. **The claim holds** (rule: the interval is above 1).

- `s4_wd0.1_lr2.4e-3`: rule index 44, above the largest of the runs at η = 4.8e-3 (35).
- `s5_wd0.1_lr2.4e-3`: rule index 61, above the largest of the runs at η = 4.8e-3 (35).
- Per run: η = 2.4e-3 52, 50, 53, 44, 61; η = 4.8e-3 17, 35, 20, 14, 20 (by seed).
- Of dn, gender, bracket and greater-than, resolved above 1: 2 of 4.

| task | η = 2.4e-3 (runs) | η = 4.8e-3 (runs) | η = 2.4e-3 over η = 4.8e-3 | the same seeds, paired |
|---|---|---|---|---|
| rule index | 52 (5) | 20 (5) | 2.55× (1.70–3.84), t = 5.9 | 2.55× (1.69–3.85; 5 seeds) |
| dn | 77 (5) | 46 (5) | 1.67× (0.95–2.93), t = 2.1 | 1.67× (0.80–3.46; 5 seeds) |
| gender | 46 (5) | 10 (5) | 4.83× (1.56–14.94), t = 3.4 | 4.83× (1.19–19.72; 5 seeds) |
| bracket | 33 (5) | 14 (5) | 2.35× (1.15–4.82), t = 2.8 | 2.35× (1.01–5.49; 5 seeds) |
| greater-than | 60 (5) | 27 (5) | 2.24× (0.86–5.83), t = 2.2 | 2.24× (0.96–5.25; 5 seeds) |
| verb | 1,107 (5) | 188 (4) | 5.88× (1.95–17.72), t = 3.9 | 4.14× (1.00–17.16; 4 seeds) |
| SVA-PP | 24 (5) | 16 (5) | 1.50× (0.81–2.77), t = 1.5 | 1.50× (0.72–3.09; 5 seeds) |
| SVA-RC | 29 (5) | 19 (5) | 1.54× (0.60–3.92), t = 1.1 | 1.54× (0.50–4.74; 5 seeds) |
| fact index | 1,377 (5) | 1,072 (5) | 1.29× (1.00–1.66), t = 2.4 | 1.29× (0.93–1.78; 5 seeds) |
| capital | 1,430 (5) | 1,249 (5) | 1.14× (0.86–1.53), t = 1.1 | 1.14× (0.75–1.74; 5 seeds) |
| language | 1,307 (5) | 1,089 (5) | 1.20× (0.87–1.66), t = 1.3 | 1.20× (0.83–1.75; 5 seeds) |
| city | 1,397 (5) | 905 (5) | 1.54× (1.10–2.16), t = 3.2 | 1.54× (1.08–2.20; 5 seeds) |
| capital4 | 532 (5) | 404 (5) | 1.32× (1.07–1.62), t = 3.1 | 1.32× (0.95–1.81; 5 seeds) |
| continent | 425 (4) | 335 (5) | 1.27× (0.89–1.80), t = 1.7 | 1.32× (0.78–2.23; 4 seeds) |

## 2. Above the optimum at λ = 1: η = 1.2e-3 over η = 2.4e-3

Final loss: 3.1604 at η = 1.2e-3 (5 runs) and 3.1797 at η = 2.4e-3 (3 runs: 3.1776, 3.1793, 3.1821); difference +0.0192 (+0.0147 to +0.0238). Condition (worse at η = 2.4e-3, interval away from zero): met.

Greater-than: 2.26× (1.39–3.68), t = 4.2. **Greater-than follows the learning rate above the optimum** (rule: the interval is above 1).

| task | η = 1.2e-3 (runs) | η = 2.4e-3 (runs) | η = 1.2e-3 over η = 2.4e-3 | the same seeds, paired |
|---|---|---|---|---|
| rule index | 46 (5) | 27 (3) | 1.68× (0.51–5.61), t = 1.4 | 1.57× (0.28–8.79; 3 seeds) |
| dn | 72 (5) | 73 (3) | 0.98× (0.24–4.05), t = -0.0 | 1.05× (0.13–8.70; 3 seeds) |
| gender | 41 (5) | 10 (3) | 4.20× (0.07–239.41), t = 1.2 | 4.55× (0.06–347.24; 3 seeds) |
| bracket | 22 (5) | 26 (3) | 0.86× (0.20–3.68), t = -0.3 | 0.57× (0.01–47.80; 3 seeds) |
| greater-than | 69 (5) | 30 (3) | 2.26× (1.39–3.68), t = 4.2 | 2.20× (0.77–6.32; 3 seeds) |
| verb | 182 (5) | 1,136 (2) | 0.16× (0.03–0.95), t = -2.8 | 0.30× (0.00–24567.48; 2 seeds) |
| SVA-PP | 12 (5) | 15 (3) | 0.81× (0.66–0.99), t = -2.8 | 0.80× (0.47–1.34; 3 seeds) |
| SVA-RC | 15 (5) | 18 (3) | 0.85× (0.57–1.26), t = -1.1 | 0.78× (0.47–1.32; 3 seeds) |
| fact index | 472 (5) | 5,900 (2) | 0.08× (0.02–0.40), t = -13.0 | 0.09× (0.05–0.15; 2 seeds) |
| capital | 465 (5) | 6,221 (2) | 0.07× (0.01–0.40), t = -15.7 | 0.08× (0.02–0.26; 2 seeds) |
| language | 425 (5) | 5,384 (3) | 0.08× (0.05–0.12), t = -19.0 | 0.09× (0.05–0.15; 3 seeds) |
| city | 532 (5) | 5,587 (3) | 0.10× (0.06–0.16), t = -12.0 | 0.10× (0.06–0.17; 3 seeds) |
| capital4 | 239 (5) | 1,554 (3) | 0.15× (0.10–0.25), t = -14.0 | 0.15× (0.08–0.30; 3 seeds) |
| continent | 213 (5) | 1,216 (3) | 0.18× (0.11–0.29), t = -11.2 | 0.17× (0.16–0.19; 3 seeds) |

| run at η = 2.4e-3 | final loss | rule index | dn | gender | bracket | greater-than | verb | SVA-PP | SVA-RC | fact index | capital | language | city | capital4 | continent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seed 1 | 3.1821 | 51 | 138 | 79 | 22 | 27 | 760 | 15 | 18 | 7,091 | 7,309 | 6,824 | 7,149 | 1,574 | 1,599 |
| seed 2 | 3.1776 | 16 | 38 | 2 | 21 | 39 | 1,698 | 16 | 22 | 4,909 | 5,295 | 5,048 | 4,425 | 1,242 | 1,102 |
| seed 3 | 3.1793 | 25 | 74 | 5 | 37 | 27 | — | 13 | 15 | — | — | 4,531 | 5,513 | 1,919 | 1,021 |

## 3. The fact circuits at λ = 1, η = 2.4e-3

Fact index at λ = 1, η = 1.2e-3: 472 (geometric mean of 5 runs). Thresholds fixed in advance: 1,413 (three times) and 942 (twice). Fact index at η = 2.4e-3 by seed: seed 1: 7,091, seed 2: 4,909, seed 3: at least 7,185.

`s3_wd1.0_lr2.4e-3` has no k50 on capital: on some template seeds the curve stays below 0.5 up to the largest k (16,384). Its fact index is given as a lower bound, with 16,384 in place of each missing k50; on the tasks that have one: language 4,531, city 5,513.

**Verdict: of the cell.**

Slope of ln k on ln η over the grid runs, with ln λ (95% interval); a task follows the learning rate if the interval is below zero.

| task | the 36 runs of experiment 3 | with the new runs up to η = 4.8e-3 | with η = 9.6e-3 too |
|---|---|---|---|
| capital | +0.33 (+0.08 to +0.58; 36 runs) | +0.43 (+0.18 to +0.69; 39 runs) | +0.43 (+0.20 to +0.67; 40 runs) |
| language | +0.30 (+0.05 to +0.55; 36 runs) | +0.49 (+0.22 to +0.76; 40 runs) | +0.49 (+0.24 to +0.74; 41 runs) |
| city | +0.24 (-0.01 to +0.48; 36 runs) | +0.43 (+0.17 to +0.69; 40 runs) | +0.42 (+0.18 to +0.67; 41 runs) |
| capital4 | +0.20 (+0.02 to +0.38; 36 runs) | +0.35 (+0.15 to +0.55; 40 runs) | +0.35 (+0.17 to +0.54; 41 runs) |
| continent | +0.16 (-0.07 to +0.39; 28 runs) | +0.30 (+0.06 to +0.54; 32 runs) | +0.29 (+0.07 to +0.51; 33 runs) |
| fact index | +0.29 (+0.04 to +0.53; 36 runs) | +0.40 (+0.14 to +0.65; 39 runs) | +0.40 (+0.17 to +0.63; 40 runs) |
| rule index | -1.03 (-1.20 to -0.85; 36 runs) | -1.06 (-1.23 to -0.90; 40 runs) | -1.07 (-1.22 to -0.92; 41 runs) |
| dn | -0.83 (-1.03 to -0.63; 36 runs) | -0.84 (-1.01 to -0.66; 40 runs) | -0.87 (-1.04 to -0.71; 41 runs) |
| gender | -1.14 (-1.43 to -0.84; 36 runs) | -1.33 (-1.66 to -1.01; 40 runs) | -1.33 (-1.63 to -1.03; 41 runs) |
| bracket | -1.23 (-1.64 to -0.83; 36 runs) | -1.16 (-1.53 to -0.80; 40 runs) | -1.16 (-1.50 to -0.83; 41 runs) |
| greater-than | -0.90 (-1.11 to -0.70; 36 runs) | -0.92 (-1.11 to -0.74; 40 runs) | -0.91 (-1.08 to -0.74; 41 runs) |
| verb | -0.62 (-1.09 to -0.15; 35 runs) | -0.46 (-0.92 to +0.00; 38 runs) | -0.47 (-0.90 to -0.05; 39 runs) |
| SVA-PP | -1.03 (-1.33 to -0.73; 36 runs) | -0.96 (-1.23 to -0.69; 40 runs) | -0.94 (-1.19 to -0.69; 41 runs) |
| SVA-RC | -1.13 (-1.42 to -0.84; 36 runs) | -1.05 (-1.33 to -0.78; 40 runs) | -1.03 (-1.29 to -0.78; 41 runs) |

## 4. Twice the highest learning rate at λ = 0.1: η = 9.6e-3

Final loss 3.1963, against 3.1523–3.1620 for the 5 runs at η = 4.8e-3: worse than every one.

| task | η = 9.6e-3 | η = 4.8e-3: geometric mean (range) | where it stands | η = 2.4e-3: geometric mean |
|---|---|---|---|---|
| rule index | 9 | 20 (14–35) | below every one | 52 |
| dn | 13 | 46 (27–70) | below every one | 77 |
| gender | 4 | 10 (3–34) | within their range | 46 |
| bracket | 5 | 14 (10–25) | below every one | 33 |
| greater-than | 18 | 27 (17–36) | within their range | 60 |
| verb | 177 | 188 (104–311) | within their range | 1,107 |
| SVA-PP | 7 | 16 (10–21) | below every one | 24 |
| SVA-RC | 8 | 19 (10–37) | below every one | 29 |
| fact index | 1,731 | 1,072 (925–1,224) | above every one | 1,377 |
| capital | 1,914 | 1,249 (1,066–1,532) | above every one | 1,430 |
| language | 1,708 | 1,089 (837–1,453) | above every one | 1,307 |
| city | 1,588 | 905 (759–1,073) | above every one | 1,397 |
| capital4 | 654 | 404 (345–474) | above every one | 532 |
| continent | 459 | 335 (273–424) | above every one | 425 |

## 5. Reported without a rule

Cells of the cosine grid with the new runs in: geometric mean of k (runs passing the gate).

| cell | runs | final loss | rule index | dn | gender | bracket | greater-than | verb | SVA-PP | SVA-RC | fact index | capital | language | city | capital4 | continent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lambda 0.1, eta 6e-4 | 5 | 3.265 | 164 | 216 | 150 | 113 | 197 | 573 | 63 | 97 | 568 | 583 | 544 | 577 | 262 | 255 (4) |
| lambda 0.1, eta 1.2e-3 | 3 | 3.194 | 82 | 128 | 54 | 66 | 101 | 502 | 29 | 45 | 731 | 749 | 646 | 806 | 338 | 359 (2) |
| lambda 0.1, eta 2.4e-3 | 5 | 3.160 | 52 | 77 | 46 | 33 | 60 | 1,107 | 24 | 29 | 1,377 | 1,430 | 1,307 | 1,397 | 532 | 425 (4) |
| lambda 0.1, eta 4.8e-3 | 5 | 3.158 | 20 | 46 | 10 | 14 | 27 | 188 (4) | 16 | 19 | 1,072 | 1,249 | 1,089 | 905 | 404 | 335 |
| lambda 0.1, eta 9.6e-3 | 1 | 3.196 | 9 | 13 | 4 | 5 | 18 | 177 | 7 | 8 | 1,731 | 1,914 | 1,708 | 1,588 | 654 | 459 |
| lambda 0.5, eta 1.2e-3 | 3 | 3.165 | 52 | 73 | 58 | 18 | 91 | 283 | 13 | 14 | 436 | 444 | 376 | 495 | 221 | 211 (2) |
| lambda 1, eta 3e-4 | 3 | 3.375 | 234 | 347 | 195 | 218 | 202 | 998 | 177 | 211 | 720 | 681 | 656 | 833 | 294 | 314 (1) |
| lambda 1, eta 6e-4 | 5 | 3.212 | 154 | 229 | 124 | 129 | 152 | 1,035 | 22 | 42 | 568 | 591 | 543 | 571 | 307 | 304 |
| lambda 1, eta 1.2e-3 | 5 | 3.160 | 46 | 72 | 41 | 22 | 69 | 182 | 12 | 15 | 472 | 465 | 425 | 532 | 239 | 213 |
| lambda 1, eta 2.4e-3 | 3 | 3.180 | 27 | 73 | 10 | 26 | 30 | 1,136 (2) | 15 | 18 | 5,900 (2) | 6,221 (2) | 5,384 | 5,587 | 1,554 | 1,216 |
| lambda 2, eta 3e-4 | 3 | 3.342 | 251 | 376 | 234 | 243 | 184 | 1,283 | 137 | 175 | 775 | 823 | 750 | 754 | 370 | 300 (1) |

The step below the pair of question 1, λ = 0.1, η = 1.2e-3 over η = 2.4e-3 (the loss differs: 3.194 and 3.160):

| task | η = 1.2e-3 (runs) | η = 2.4e-3 (runs) | η = 1.2e-3 over η = 2.4e-3 | the same seeds, paired |
|---|---|---|---|---|
| rule index | 82 (3) | 52 (5) | 1.59× (0.35–7.24), t = 1.3 | 1.59× (0.31–8.19; 3 seeds) |
| dn | 128 (3) | 77 (5) | 1.67× (0.74–3.76), t = 1.7 | 1.72× (0.15–20.19; 3 seeds) |
| gender | 54 (3) | 46 (5) | 1.16× (0.18–7.38), t = 0.3 | 1.37× (0.54–3.50; 3 seeds) |
| bracket | 66 (3) | 33 (5) | 1.98× (0.22–17.53), t = 1.1 | 1.96× (0.13–28.98; 3 seeds) |
| greater-than | 101 (3) | 60 (5) | 1.67× (0.50–5.57), t = 1.1 | 1.40× (0.25–7.74; 3 seeds) |
| verb | 502 (3) | 1,107 (5) | 0.45× (0.06–3.29), t = -1.1 | 0.44× (0.00–105.90; 3 seeds) |
| SVA-PP | 29 (3) | 24 (5) | 1.25× (0.54–2.88), t = 0.7 | 1.69× (0.70–4.06; 3 seeds) |
| SVA-RC | 45 (3) | 29 (5) | 1.54× (0.62–3.83), t = 1.3 | 2.32× (1.58–3.39; 3 seeds) |
| fact index | 731 (3) | 1,377 (5) | 0.53× (0.41–0.69), t = -6.1 | 0.50× (0.29–0.88; 3 seeds) |
| capital | 749 (3) | 1,430 (5) | 0.52× (0.39–0.70), t = -5.4 | 0.46× (0.34–0.62; 3 seeds) |
| language | 646 (3) | 1,307 (5) | 0.49× (0.38–0.63), t = -7.7 | 0.47× (0.28–0.80; 3 seeds) |
| city | 806 (3) | 1,397 (5) | 0.58× (0.41–0.82), t = -3.9 | 0.59× (0.25–1.40; 3 seeds) |
| capital4 | 338 (3) | 532 (5) | 0.64× (0.51–0.79), t = -5.1 | 0.58× (0.43–0.78; 3 seeds) |
| continent | 359 (2) | 425 (4) | 0.84× (0.59–1.21), t = -1.3 | — |

Through training, template seed 0: SVA-PP k50 (where accuracy is at least 0.9) and greater-than (k at half of the curve's maximum), geometric mean over the runs of a cell.

| cell | task | step 500 | step 1000 | step 1500 | step 2000 | step 3000 | step 4000 | step 4768 |
|---|---|---|---|---|---|---|---|---|
| λ = 0.1, η = 2.4e-3 | SVA-PP | 170 | 65 | 44 | 36 | 30 | 26 | 24 |
| λ = 0.1, η = 2.4e-3 | greater-than | 293 | 137 | 67 | 67 | 43 | 49 | 55 |
| λ = 0.1, η = 4.8e-3 | SVA-PP | 73 | 27 | 22 | 19 | 17 | 16 | 16 |
| λ = 0.1, η = 4.8e-3 | greater-than | 157 | 46 | 23 | 23 | 22 | 25 | 27 |
| λ = 0.1, η = 9.6e-3 | SVA-PP | 35 | 14 | 9 | 8 | 7 | 6 | 7 |
| λ = 0.1, η = 9.6e-3 | greater-than | 67 | 37 | 24 | 8 | 17 | 19 | 16 |
| λ = 1, η = 1.2e-3 | SVA-PP | 241 (3) | 104 | 56 | 33 | 17 | 13 | 12 |
| λ = 1, η = 1.2e-3 | greater-than | 551 | 316 | 160 | 92 | 69 | 65 | 67 |
| λ = 1, η = 2.4e-3 | SVA-PP | 76 (2) | 45 | 36 | 32 | 21 | 16 | 15 |
| λ = 1, η = 2.4e-3 | greater-than | 382 | 95 | 54 | 46 | 22 | 31 | 30 |

## 6. With k_cap: half of the ceiling of each curve (added after the launch, before any result)

For the fact tasks and `verb` the neurons at the source position cannot always account for half of the answer (`experiments/tasks/results/robust.md`), and k50 then counts far more neurons than the circuit has. k_cap is the smallest k where the curve reaches half of its ceiling, the ceiling counted as at most 1; it is k50 where the ceiling is 1 or more. Greater-than is measured that way already.

The new runs: ceiling of each task, and k_cap.

| run | verb ceiling | capital ceiling | language ceiling | city ceiling | capital4 ceiling | continent ceiling | rule index k_cap | dn k_cap | gender k_cap | bracket k_cap | verb k_cap | fact index k_cap | capital k_cap | language k_cap | city k_cap | capital4 k_cap | continent k_cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `s4_wd0.1_lr2.4e-3` | 0.69 | 0.80 | 0.80 | 0.77 | 1.00 | 1.03 | 44 | 81 | 49 | 20 | 252 | 488 | 495 | 491 | 479 | 407 | 362 |
| `s5_wd0.1_lr2.4e-3` | 0.83 | 0.75 | 0.74 | 0.70 | 0.94 | 0.96 | 61 | 78 | 72 | 54 | 501 | 575 | 562 | 551 | 613 | 442 | 497 |
| `s1_wd0.1_lr9.6e-3` | 0.76 | 0.64 | 0.63 | 0.64 | 0.82 | 0.85 | 9 | 13 | 4 | 5 | 36 | 252 | 275 | 249 | 232 | 316 | 245 |
| `s2_wd1.0_lr2.4e-3` | 0.66 | 0.58 | 0.59 | 0.60 | 0.86 | 0.83 | 16 | 38 | 2 | 21 | 114 | 1,127 | 1,238 | 1,172 | 986 | 844 | 638 |
| `s3_wd1.0_lr2.4e-3` | 0.45 | 0.50 | 0.62 | 0.58 | 0.78 | 0.88 | 25 | 74 | 5 | 36 | 112 | 1,156 | 1,589 | 1,056 | 922 | 1,084 | 700 |

Mean ceiling of `capital`, `language` and `city` by run, in the cells of the questions: λ = 0.1, η = 2.4e-3: 0.72, 0.72, 0.76, 0.79, 0.73; λ = 0.1, η = 4.8e-3: 0.72, 0.73, 0.76, 0.72, 0.75; λ = 0.1, η = 9.6e-3: 0.64; λ = 1, η = 1.2e-3: 0.94, 0.98, 0.98, 0.98, 0.98; λ = 1, η = 2.4e-3: 0.53, 0.59, 0.56.

Question 1, λ = 0.1, η = 2.4e-3 over η = 4.8e-3:

| task | η = 2.4e-3 (runs) | η = 4.8e-3 (runs) | η = 2.4e-3 over η = 4.8e-3 | the same seeds, paired |
|---|---|---|---|---|
| rule index | 52 (5) | 20 (5) | 2.55× (1.70–3.84), t = 5.9 | 2.55× (1.69–3.85; 5 seeds) |
| dn | 77 (5) | 46 (5) | 1.67× (0.95–2.93), t = 2.1 | 1.67× (0.80–3.46; 5 seeds) |
| gender | 46 (5) | 10 (5) | 4.84× (1.57–14.91), t = 3.5 | 4.84× (1.19–19.69; 5 seeds) |
| bracket | 33 (5) | 14 (5) | 2.35× (1.15–4.82), t = 2.8 | 2.35× (1.01–5.49; 5 seeds) |
| verb | 268 (5) | 119 (5) | 2.25× (1.07–4.76), t = 2.5 | 2.25× (0.81–6.25; 5 seeds) |
| fact index | 524 (5) | 334 (5) | 1.57× (1.44–1.70), t = 12.9 | 1.57× (1.43–1.72; 5 seeds) |
| capital | 547 (5) | 359 (5) | 1.52× (1.40–1.66), t = 11.1 | 1.52× (1.32–1.75; 5 seeds) |
| language | 515 (5) | 342 (5) | 1.51× (1.33–1.71), t = 7.7 | 1.51× (1.34–1.70; 5 seeds) |
| city | 510 (5) | 303 (5) | 1.68× (1.44–1.97), t = 7.7 | 1.68× (1.46–1.94; 5 seeds) |
| capital4 | 445 (5) | 310 (5) | 1.43× (1.27–1.62), t = 7.1 | 1.43× (1.21–1.70; 5 seeds) |
| continent | 394 (4) | 279 (5) | 1.41× (1.05–1.89), t = 2.9 | 1.46× (0.91–2.35; 4 seeds) |

Question 2, λ = 1, η = 1.2e-3 over η = 2.4e-3:

| task | η = 1.2e-3 (runs) | η = 2.4e-3 (runs) | η = 1.2e-3 over η = 2.4e-3 | the same seeds, paired |
|---|---|---|---|---|
| rule index | 46 (5) | 27 (3) | 1.72× (0.55–5.37), t = 1.5 | 1.60× (0.30–8.58; 3 seeds) |
| dn | 72 (5) | 73 (3) | 0.98× (0.24–4.05), t = -0.0 | 1.05× (0.13–8.70; 3 seeds) |
| gender | 41 (5) | 9 (3) | 4.43× (0.10–201.94), t = 1.3 | 4.81× (0.08–294.65; 3 seeds) |
| bracket | 22 (5) | 25 (3) | 0.88× (0.21–3.77), t = -0.2 | 0.59× (0.01–48.57; 3 seeds) |
| verb | 116 (5) | 81 (3) | 1.43× (0.30–6.88), t = 0.6 | 1.18× (0.01–244.49; 3 seeds) |
| fact index | 444 (5) | 1,102 (3) | 0.40× (0.35–0.46), t = -16.7 | 0.42× (0.28–0.63; 3 seeds) |
| capital | 451 (5) | 1,278 (3) | 0.35× (0.22–0.56), t = -8.5 | 0.35× (0.17–0.75; 3 seeds) |
| language | 409 (5) | 1,066 (3) | 0.38× (0.32–0.46), t = -13.0 | 0.41× (0.33–0.53; 3 seeds) |
| city | 477 (5) | 981 (3) | 0.49× (0.39–0.61), t = -8.1 | 0.51× (0.32–0.80; 3 seeds) |
| capital4 | 239 (5) | 911 (3) | 0.26× (0.19–0.36), t = -13.7 | 0.26× (0.13–0.51; 3 seeds) |
| continent | 213 (5) | 702 (3) | 0.30× (0.24–0.38), t = -13.3 | 0.30× (0.20–0.44; 3 seeds) |

Question 3, the fact index with k_cap at λ = 1: η = 1.2e-3 444 (geometric mean); η = 2.4e-3 by seed: seed 1: 1,026, seed 2: 1,127, seed 3: 1,156.

Question 4, η = 9.6e-3 against the runs at η = 4.8e-3:

| task | η = 9.6e-3 | η = 4.8e-3: geometric mean (range) | where it stands |
|---|---|---|---|
| rule index | 9 | 20 (14–35) | below every one |
| dn | 13 | 46 (27–70) | below every one |
| gender | 4 | 10 (3–33) | within their range |
| bracket | 5 | 14 (10–25) | below every one |
| verb | 36 | 119 (55–253) | below every one |
| fact index | 252 | 334 (318–356) | below every one |
| capital | 275 | 359 (329–390) | below every one |
| language | 249 | 342 (303–376) | below every one |
| city | 232 | 303 (263–333) | below every one |
| capital4 | 316 | 310 (282–359) | within their range |
| continent | 245 | 279 (244–347) | within their range |

Slope of ln k_cap on ln η over the grid runs, with ln λ (95% interval):

| task | the 36 runs of experiment 3 | with the new runs up to η = 4.8e-3 | with η = 9.6e-3 too |
|---|---|---|---|
| rule index | -1.03 (-1.21 to -0.85; 36 runs) | -1.07 (-1.23 to -0.91; 40 runs) | -1.07 (-1.22 to -0.92; 41 runs) |
| dn | -0.83 (-1.03 to -0.63; 36 runs) | -0.84 (-1.01 to -0.66; 40 runs) | -0.87 (-1.04 to -0.71; 41 runs) |
| gender | -1.15 (-1.44 to -0.86; 36 runs) | -1.34 (-1.66 to -1.02; 40 runs) | -1.34 (-1.64 to -1.04; 41 runs) |
| bracket | -1.24 (-1.64 to -0.83; 36 runs) | -1.17 (-1.53 to -0.80; 40 runs) | -1.17 (-1.50 to -0.83; 41 runs) |
| verb | -1.06 (-1.43 to -0.69; 36 runs) | -1.03 (-1.36 to -0.70; 40 runs) | -1.05 (-1.35 to -0.74; 41 runs) |
| fact index | -0.21 (-0.31 to -0.10; 36 runs) | -0.09 (-0.22 to +0.04; 40 runs) | -0.12 (-0.25 to +0.00; 41 runs) |
| capital | -0.19 (-0.30 to -0.08; 36 runs) | -0.06 (-0.20 to +0.08; 40 runs) | -0.09 (-0.23 to +0.04; 41 runs) |
| language | -0.19 (-0.30 to -0.08; 36 runs) | -0.08 (-0.21 to +0.06; 40 runs) | -0.11 (-0.24 to +0.02; 41 runs) |
| city | -0.24 (-0.35 to -0.12; 36 runs) | -0.14 (-0.27 to -0.01; 40 runs) | -0.17 (-0.29 to -0.05; 41 runs) |
| capital4 | +0.07 (-0.07 to +0.21; 36 runs) | +0.19 (+0.04 to +0.35; 40 runs) | +0.17 (+0.02 to +0.32; 41 runs) |
| continent | +0.04 (-0.13 to +0.21; 28 runs) | +0.15 (-0.04 to +0.33; 32 runs) | +0.11 (-0.06 to +0.28; 33 runs) |

## 7. Added after the results

Not fixed in advance. k_cap for `verb` and the fact tasks; the fact ceiling is the mean ceiling of `capital`, `language` and `city`.

The column λ = 0.1: geometric mean of the runs of each cell.

| η | runs | final loss | rule index | dn | gender | bracket | greater-than | SVA-PP | SVA-RC | verb (k_cap) | fact index (k_cap) | fact ceiling |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6e-4 | 5 | 3.265 | 164 | 216 | 150 | 113 | 197 | 63 | 97 | 568 | 559 | 0.99 |
| 1.2e-3 | 3 | 3.194 | 82 | 128 | 54 | 66 | 101 | 29 | 45 | 286 | 561 | 0.90 |
| 2.4e-3 | 5 | 3.160 | 52 | 77 | 46 | 33 | 60 | 24 | 29 | 268 | 524 | 0.74 |
| 4.8e-3 | 5 | 3.158 | 20 | 46 | 10 | 14 | 27 | 16 | 19 | 119 | 334 | 0.73 |
| 9.6e-3 | 1 | 3.196 | 9 | 13 | 4 | 5 | 18 | 7 | 8 | 36 | 252 | 0.64 |

The column λ = 1: geometric mean of the runs of each cell.

| η | runs | final loss | rule index | dn | gender | bracket | greater-than | SVA-PP | SVA-RC | verb (k_cap) | fact index (k_cap) | fact ceiling |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3e-4 | 3 | 3.375 | 234 | 347 | 195 | 218 | 202 | 177 | 211 | 966 | 710 | 1.00 |
| 6e-4 | 5 | 3.212 | 154 | 229 | 124 | 129 | 152 | 22 | 42 | 729 | 547 | 0.98 |
| 1.2e-3 | 5 | 3.160 | 46 | 72 | 41 | 22 | 69 | 12 | 15 | 116 | 444 | 0.97 |
| 2.4e-3 | 3 | 3.180 | 27 | 73 | 10 | 26 | 30 | 15 | 18 | 81 | 1,102 | 0.56 |

The same loss on the two sides of the optimum at λ = 0.1: η = 1.2e-3 (3 runs, final loss 3.193, 3.193, 3.197) and η = 9.6e-3 (one run, 3.196).

| task | η = 1.2e-3: geometric mean (range) | η = 9.6e-3 | η = 1.2e-3 over η = 9.6e-3 | where the run at η = 9.6e-3 stands |
|---|---|---|---|---|
| rule index | 82 (41–143) | 9 | 9.6× | below every one |
| dn | 128 (81–179) | 13 | 10.0× | below every one |
| gender | 54 (20–103) | 4 | 12.3× | below every one |
| bracket | 66 (21–162) | 5 | 12.5× | below every one |
| greater-than | 101 (62–190) | 18 | 5.5× | below every one |
| SVA-PP | 29 (19–43) | 7 | 4.3× | below every one |
| SVA-RC | 45 (41–52) | 8 | 5.6× | below every one |
| verb (k_cap) | 286 (97–660) | 36 | 7.9× | below every one |
| fact index (k_cap) | 561 (519–640) | 252 | 2.2× | below every one |

Does the loss carry anything the learning rate does not? Least squares on the grid runs: ln k on the final loss alone; on ln η and ln λ; and on all three (95% intervals). First the 36 runs of experiment 3, then with the five new runs.

| measure | runs | R², loss alone | R², ln η and ln λ | ln η | ln λ | R², all three | ln η (with the loss) | final loss, per 0.01 nats |
|---|---|---|---|---|---|---|---|---|
| rule index | 36 | 0.63 | 0.84 | -1.03 (-1.20 to -0.85) | -0.15 (-0.28 to -0.02) | 0.84 | -0.96 (-1.27 to -0.65) | +0.01 (-0.02 to +0.04) |
| rule index | 41 | 0.55 | 0.86 | -1.07 (-1.22 to -0.92) | -0.19 (-0.30 to -0.07) | 0.86 | -1.06 (-1.30 to -0.82) | +0.00 (-0.03 to +0.03) |
| greater-than | 36 | 0.41 | 0.73 | -0.90 (-1.11 to -0.70) | -0.20 (-0.35 to -0.04) | 0.75 | -1.13 (-1.48 to -0.78) | -0.03 (-0.07 to +0.01) |
| greater-than | 41 | 0.41 | 0.77 | -0.91 (-1.08 to -0.74) | -0.20 (-0.33 to -0.07) | 0.78 | -1.04 (-1.30 to -0.78) | -0.02 (-0.05 to +0.01) |
| SVA-PP | 36 | 0.87 | 0.61 | -1.03 (-1.33 to -0.73) | -0.30 (-0.52 to -0.08) | 0.90 | -0.01 (-0.28 to +0.26) | +0.13 (+0.10 to +0.16) |
| SVA-PP | 41 | 0.78 | 0.61 | -0.94 (-1.19 to -0.69) | -0.28 (-0.48 to -0.09) | 0.83 | -0.24 (-0.51 to +0.02) | +0.11 (+0.08 to +0.14) |
| SVA-RC | 36 | 0.82 | 0.67 | -1.13 (-1.42 to -0.84) | -0.33 (-0.54 to -0.12) | 0.85 | -0.26 (-0.60 to +0.07) | +0.11 (+0.08 to +0.15) |
| SVA-RC | 41 | 0.72 | 0.65 | -1.03 (-1.29 to -0.78) | -0.32 (-0.52 to -0.12) | 0.79 | -0.44 (-0.75 to -0.13) | +0.09 (+0.05 to +0.13) |
| verb (k_cap) | 36 | 0.43 | 0.53 | -1.06 (-1.43 to -0.69) | -0.24 (-0.51 to +0.04) | 0.54 | -0.88 (-1.53 to -0.23) | +0.02 (-0.05 to +0.09) |
| verb (k_cap) | 41 | 0.39 | 0.57 | -1.05 (-1.35 to -0.74) | -0.25 (-0.49 to -0.02) | 0.58 | -0.96 (-1.44 to -0.47) | +0.01 (-0.04 to +0.07) |
| fact index (k_cap) | 36 | 0.39 | 0.41 | -0.21 (-0.31 to -0.10) | +0.00 (-0.08 to +0.08) | 0.44 | -0.11 (-0.29 to +0.08) | +0.01 (-0.01 to +0.03) |
| fact index (k_cap) | 41 | 0.18 | 0.27 | -0.12 (-0.25 to +0.00) | +0.07 (-0.03 to +0.17) | 0.28 | -0.06 (-0.25 to +0.14) | +0.01 (-0.01 to +0.03) |

## 8. Second launch: seeds 2 and 3 at λ = 0.1, η = 9.6e-3

| run | final loss | rule index | dn | gender | bracket | greater-than | SVA-PP | SVA-RC | verb (k_cap) | fact index (k_cap) | fact ceiling |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `s1_wd0.1_lr9.6e-3` | 3.1963 | 9 | 13 | 4 | 5 | 18 | 7 | 8 | 36 | 252 | 0.64 |
| `s2_wd0.1_lr9.6e-3` | 3.1820 | 10 | 19 | 2 | 10 | 33 | 13 | 15 | 32 | 153 | 0.65 |
| `s3_wd0.1_lr9.6e-3` | 3.1756 | 7 | 19 | 2 | 3 | 16 | 12 | 14 | 105 | 234 | 0.65 |

Lowest accuracy over the four template seeds: `s2_wd0.1_lr9.6e-3` dn 0.91, gender 1.00, bracket 1.00, verb 1.00, capital 1.00, language 0.99, city 0.99, capital4 1.00, continent 0.95; `s3_wd0.1_lr9.6e-3` dn 0.91, gender 1.00, bracket 1.00, verb 1.00, capital 1.00, language 0.98, city 0.99, capital4 1.00, continent 0.97.

**The same loss on the two sides of the optimum: η = 1.2e-3 over η = 9.6e-3.**

Final loss: 3.1942 at η = 1.2e-3 (3 runs) and 3.1846 at η = 9.6e-3 (3 runs: 3.1963, 3.1820, 3.1756); η = 9.6e-3 minus η = 1.2e-3: -0.0095 (-0.0343 to +0.0152). Condition (less than 0.005 apart): not met.

Rule index: 9.89× (2.45–39.91), t = 6.0. **Holds** (rule: the interval is above 1).
- `s2_wd0.1_lr9.6e-3`: rule index 10, below the smallest of the runs at η = 1.2e-3 (41).
- `s3_wd0.1_lr9.6e-3`: rule index 7, below the smallest of the runs at η = 1.2e-3 (41).

| task | η = 1.2e-3 (runs) | η = 9.6e-3 (runs) | η = 1.2e-3 over η = 9.6e-3 | the same seeds, paired |
|---|---|---|---|---|
| rule index | 82 (3) | 8 (3) | 9.89× (2.45–39.91), t = 6.0 | 9.89× (3.47–28.22; 3 seeds) |
| dn | 128 (3) | 17 (3) | 7.63× (3.28–17.76), t = 7.4 | 7.63× (2.12–27.45; 3 seeds) |
| gender | 54 (3) | 2 (3) | 22.66× (3.83–134.01), t = 5.3 | 22.66× (3.35–153.35; 3 seeds) |
| bracket | 66 (3) | 6 (3) | 11.75× (1.39–99.59), t = 3.6 | 11.75× (3.12–44.22; 3 seeds) |
| greater-than | 101 (3) | 21 (3) | 4.71× (1.46–15.18), t = 3.9 | 4.71× (2.31–9.59; 3 seeds) |
| SVA-PP | 29 (3) | 11 (3) | 2.79× (1.13–6.88), t = 3.2 | 2.79× (0.69–11.36; 3 seeds) |
| SVA-RC | 45 (3) | 12 (3) | 3.81× (1.84–7.90), t = 6.5 | 3.81× (1.99–7.29; 3 seeds) |
| verb (k_cap) | 286 (3) | 49 (3) | 5.78× (0.77–43.29), t = 2.6 | 5.78× (0.11–315.00; 3 seeds) |
| fact index (k_cap) | 561 (3) | 208 (3) | 2.70× (1.53–4.76), t = 5.9 | 2.70× (1.50–4.83; 3 seeds) |

**Above the optimum: η = 4.8e-3 over η = 9.6e-3.**

Final loss: 3.1579 at η = 4.8e-3 (5 runs) and 3.1846 at η = 9.6e-3 (3 runs: 3.1963, 3.1820, 3.1756); η = 9.6e-3 minus η = 4.8e-3: +0.0268 (+0.0026 to +0.0509). Condition (worse at η = 9.6e-3, interval away from zero): met.

Rule index: 2.43× (1.52–3.89), t = 4.6. **Holds** (rule: the interval is above 1).

| task | η = 4.8e-3 (runs) | η = 9.6e-3 (runs) | η = 4.8e-3 over η = 9.6e-3 | the same seeds, paired |
|---|---|---|---|---|
| rule index | 20 (5) | 8 (3) | 2.43× (1.52–3.89), t = 4.6 | 2.76× (1.32–5.77; 3 seeds) |
| dn | 46 (5) | 17 (3) | 2.73× (1.65–4.54), t = 4.9 | 3.15× (0.96–10.40; 3 seeds) |
| gender | 10 (5) | 2 (3) | 4.04× (1.14–14.33), t = 2.7 | 3.98× (0.04–362.73; 3 seeds) |
| bracket | 14 (5) | 6 (3) | 2.52× (0.83–7.63), t = 2.6 | 3.05× (1.95–4.76; 3 seeds) |
| greater-than | 27 (5) | 21 (3) | 1.26× (0.58–2.74), t = 0.9 | 1.52× (0.67–3.47; 3 seeds) |
| SVA-PP | 16 (5) | 11 (3) | 1.50× (0.73–3.08), t = 1.6 | 1.49× (1.10–2.02; 3 seeds) |
| SVA-RC | 19 (5) | 12 (3) | 1.61× (0.80–3.28), t = 1.7 | 1.69× (0.66–4.33; 3 seeds) |
| verb (k_cap) | 119 (5) | 49 (3) | 2.41× (0.66–8.75), t = 1.9 | 2.89× (1.95–4.28; 3 seeds) |
| fact index (k_cap) | 334 (5) | 208 (3) | 1.60× (0.84–3.07), t = 3.0 | 1.60× (0.72–3.57; 3 seeds) |

SVA-PP by run at η = 9.6e-3: 6.9, 13.5, 12.5; the smallest of the runs at η = 4.8e-3 is 9.6.

The fits of section 7 with these runs in (43 grid runs):

| measure | runs | R², loss alone | R², ln η and ln λ | ln η | ln λ | ln η (with the loss) | final loss, per 0.01 nats |
|---|---|---|---|---|---|---|---|
| rule index | 43 | 0.50 | 0.89 | -1.09 (-1.22 to -0.95) | -0.19 (-0.30 to -0.07) | -1.09 (-1.29 to -0.90) | -0.00 (-0.03 to +0.02) |
| greater-than | 43 | 0.40 | 0.78 | -0.87 (-1.03 to -0.72) | -0.19 (-0.33 to -0.06) | -0.93 (-1.16 to -0.70) | -0.01 (-0.04 to +0.02) |
| SVA-PP | 43 | 0.78 | 0.59 | -0.85 (-1.09 to -0.62) | -0.27 (-0.47 to -0.08) | -0.27 (-0.49 to -0.06) | +0.10 (+0.08 to +0.13) |
| SVA-RC | 43 | 0.72 | 0.64 | -0.95 (-1.19 to -0.72) | -0.31 (-0.51 to -0.11) | -0.45 (-0.70 to -0.19) | +0.09 (+0.06 to +0.12) |
| verb (k_cap) | 43 | 0.39 | 0.60 | -1.02 (-1.30 to -0.74) | -0.25 (-0.49 to -0.02) | -0.93 (-1.33 to -0.53) | +0.02 (-0.04 to +0.07) |
| fact index (k_cap) | 43 | 0.17 | 0.38 | -0.19 (-0.32 to -0.07) | +0.06 (-0.04 to +0.17) | -0.21 (-0.39 to -0.03) | -0.00 (-0.03 to +0.02) |

**Added after the results: the loss on the two sides of the optimum.** Not fixed in advance. The cells at λ = 0.1, with the range over runs:

| η | runs | final loss, mean (range) | rule index, geometric mean (range) |
|---|---|---|---|
| 6e-4 | 5 | 3.2652 (3.2633–3.2671) | 164 (130–193) |
| 1.2e-3 | 3 | 3.1942 (3.1927–3.1969) | 82 (41–143) |
| 2.4e-3 | 5 | 3.1598 (3.1573–3.1621) | 52 (44–61) |
| 4.8e-3 | 5 | 3.1579 (3.1523–3.1620) | 20 (14–35) |
| 9.6e-3 | 3 | 3.1846 (3.1756–3.1963) | 8 (7–10) |

η = 2.4e-3 over η = 9.6e-3: the final loss at η = 9.6e-3 is worse by +0.0248 (-0.0006 to +0.0502), and every run at η = 9.6e-3 has a worse loss than every run at η = 2.4e-3 (3.1756 against 3.1621). Rule index: 6.21× (4.05–9.53), t = 13.9; the same seeds, paired: 6.20× (3.44–11.18; 3 seeds).

The largest rule index at η = 9.6e-3 is 10; the smallest of the 13 runs at λ = 0.1 and η of 2.4e-3 or less is 41. Their losses run from 3.1573 to 3.2671, which covers the three at η = 9.6e-3.

If the loss alone set the rule index, a run above the optimum would have the rule index of a run below it with the same loss. That value, from a straight line in ln(rule index) against the final loss between the means of the two neighboring cells below the optimum:

| run | final loss | rule index from the loss alone | rule index | ratio |
|---|---|---|---|---|
| `s1_wd0.1_lr9.6e-3` | 3.1963 | 84 | 9 | 9.8× |
| `s2_wd0.1_lr9.6e-3` | 3.1820 | 70 | 10 | 7.0× |
| `s3_wd0.1_lr9.6e-3` | 3.1756 | 64 | 7 | 9.6× |

Validation loss through training of the runs at η = 9.6e-3 (seed 1, seed 2, seed 3): step 500: 4.374, 4.318, 4.272; step 1000: 3.807, 3.781, 3.768; step 2000: 3.522, 3.506, 3.496; step 3000: 3.367, 3.353, 3.346; step 4000: 3.245, 3.233, 3.226; step 4750: 3.196, 3.183, 3.176.
