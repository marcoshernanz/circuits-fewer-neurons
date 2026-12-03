# Stress tests of the effective-learning-rate account of experiment 3 (post hoc, like posthoc_efflr.py).
# posthoc_efflr.py found that the final SVA-PP k50 follows C = sum_t eta_t / ||W_mlp,t||. This asks how far that can be
# trusted from the 57 runs alone:
#   1 does C predict a cell that was left out of the fit, and how do the other candidates do (other clocks, loss)?
#   2 which form of the clock do the data pick out (exponents, matrices)?
#   3 through training, which clock makes the k50 curves of different cells fall on one curve?
#   4 at the same C during training, do cells have the same k50, and does k50 stop falling?
#   5 is the circuit small because the task is solved more strongly?
#   6 do the other measures follow the same quantities?
#   7 seeds: is a seed large or small in every cell, and does pairing by seed help?
#   8 how many seeds a comparison needs.
# Usage (repo root): python experiments/mechanism/stress_efflr.py [RESULTS_DIR]     Writes RESULTS_DIR/stress_efflr.md.
import json, math, os
import numpy as np
from efflr_runs import R, FINAL, MLP, gmean, load, runs, cells, fit, k_half, final

out = []
say = lambda s='': out.append(s)
RS = list(runs.values()); GRID = np.array([r['kind'] == 'grid' for r in RS])
cellof = np.array([r['cell'] for r in RS]); CELLS = sorted(cells)
y = np.log([r['k'] for r in RS])
mlp = lambda ts: math.sqrt(sum(ts['norms'][m] ** 2 for m in MLP))
GT_GATE = 0.3


def clock(r, f):
    """{step: sum of f(train_state) up to that step}, by the trapezoid rule on the checkpoints (f rises from 0)."""
    st = r['st']; steps = sorted(st); c = {steps[0]: 0.5 * steps[0] * f(st[steps[0]])}
    for a, b in zip(steps, steps[1:]): c[b] = c[a] + (b - a) * 0.5 * (f(st[a]) + f(st[b]))
    return c


def loco(yy, cs, *xs):
    """R2 of predictions for each cell from a fit on the other cells."""
    A = np.c_[(np.ones(len(yy)),) + xs]; pred = np.zeros(len(yy))
    for c in set(cs):
        m = cs == c; b, *_ = np.linalg.lstsq(A[~m], yy[~m], rcond=None); pred[m] = A[m] @ b
    return 1 - ((yy - pred) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()


def bycell(v, m=None):
    m = np.ones(len(v), bool) if m is None else m
    return np.array([v[m & (cellof == c)].mean() for c in CELLS if (m & (cellof == c)).any()])


for r in RS:
    r['S'] = clock(r, lambda ts: ts['lr']); r['C2'] = clock(r, lambda ts: (ts['lr'] / mlp(ts)) ** 2)
    # greater-than k through training (template seed 0), at checkpoints where the model does the task (grid cells only below)
    r['g'] = {s: k_half(v['curve']) for s, v in load(f"{r['dir']}/gt.json").items() if v['metric_clean'] > GT_GATE}
P = {'ln eta (peak)': np.log([r['lr'] for r in RS]),
     'ln sum of eta': np.log([r['S'][FINAL] for r in RS]),
     'ln C = sum of eta/‖W‖, MLP matrices': np.log([r['C'][FINAL] for r in RS]),
     'ln C, every matrix': np.log([r['Ctot'][FINAL] for r in RS]),
     'ln sum of (eta/‖W‖)^2': np.log([r['C2'][FINAL] for r in RS]),
     'ln sum of eta/‖W‖^2': np.log([clock(r, lambda ts: ts['lr'] / mlp(ts) ** 2)[FINAL] for r in RS]),
     'ln peak eta/‖W‖': np.log([max(ts['lr'] / mlp(ts) for ts in r['st'].values()) for r in RS]),
     'ln final ‖W‖': np.log([mlp(r['st'][FINAL]) for r in RS]),
     'final validation loss': np.array([r['loss'] for r in RS])}
lC, loss, leta = P['ln C = sum of eta/‖W‖, MLP matrices'], P['final validation loss'], P['ln eta (peak)']
llam = np.log([r['lam'] for r in RS])          # the final lambda; used over grid runs only

say('# Experiment 3, post hoc: stress tests of the effective-learning-rate account')
say()
say(f'{len(RS)} runs in {len(CELLS)} cells ({GRID.sum()} grid runs in {len(bycell(y, GRID))} cells). Nothing here was fixed before the runs. '
    'k50 is SVA-PP unless a section says otherwise. Standard errors treat runs as independent.')
say()
say('## 1. Predicting the final k50')
say()
say('ln k50 = a + b x. "Left-out cell": each cell is predicted from a fit on the other cells, so a predictor cannot score by '
    'fitting cell by cell. "Cell means": R2 over the cell means, which removes the seed noise no predictor could explain.')
say()
say('| predictor x | R2, runs | R2, left-out cell | R2, cell means | R2, grid runs | grid, left-out cell |')
say('|---|---|---|---|---|---|')
for k, x in P.items():
    say(f'| {k} | {fit(y, x)[0]:.2f} | {loco(y, cellof, x):.2f} | {fit(bycell(y), bycell(x))[0]:.2f} | {fit(y[GRID], x[GRID])[0]:.2f} | '
        f'{loco(y[GRID], cellof[GRID], x[GRID]):.2f} |')
say()
say('Two predictors (coefficients in the order named):')
say()
say('| predictors | runs | R2 | R2, left-out cell | coefficients |')
say('|---|---|---|---|---|')
for label, m, xs in (('ln C and loss', ~np.zeros(len(y), bool), (lC, loss)), ('ln C and loss', GRID, (lC, loss)), ('ln eta and loss', GRID, (leta, loss)),
                     ('ln eta and ln lambda', GRID, (leta, llam)), ('ln C and ln lambda', GRID, (lC, llam)), ('loss and ln lambda', GRID, (loss, llam))):
    r2, b, se = fit(y[m], *[x[m] for x in xs])
    say(f"| {label} | {'grid' if m is GRID else 'all'} | {r2:.2f} | {loco(y[m], cellof[m], *[x[m] for x in xs]):.2f} | "
        + ', '.join(f'{bi:+.2f} ± {si:.2f}' for bi, si in zip(b[1:], se[1:])) + ' |')
r2, b, se = fit(y[GRID], loss[GRID], llam[GRID])
say()
say(f'- With loss held fixed, a 10× higher lambda goes with a circuit {math.exp(-b[2] * math.log(10)):.2f}× smaller '
    f'({math.exp(-(b[2] + 2 * se[2]) * math.log(10)):.2f}–{math.exp(-(b[2] - 2 * se[2]) * math.log(10)):.2f}, two standard errors).')
ok = np.array([r['cell'] != 'lambda 1, eta 2.4e-3' for r in RS])
say(f'- Without the one run at lambda 1, eta 2.4e-3 (the only cell past its best eta): R2 {fit(y[ok], lC[ok])[0]:.2f} for ln C, '
    f'{fit(y[ok], loss[ok])[0]:.2f} for loss.')

say()
say('## 2. Which clock?')
say()
say('R2 over runs of ln k50 on ln of the sum over steps of eta^p / ‖W‖^q (MLP matrices). C is p = q = 1; the sum of eta is p = 1, q = 0.')
say()
QS = (0, 0.5, 1, 1.5, 2, 3)
say('| p | ' + ' | '.join(f'q = {q:g}' for q in QS) + ' |')
say('|---|' + '---|' * len(QS))
for p in (0.5, 1, 1.5, 2, 3):
    say(f'| {p:g} | ' + ' | '.join(f"{fit(y, np.log([clock(r, lambda ts: ts['lr'] ** p / mlp(ts) ** q)[FINAL] for r in RS]))[0]:.2f}" for q in QS) + ' |')
x1 = P['ln sum of eta']; r2, b, se = fit(y, x1, lC - x1)
say()
say(f'- Free fit on ln(sum of eta) and ln(eta-weighted mean of 1/‖W‖), whose sum is ln C: coefficients {b[1]:.2f} ± {se[1]:.2f} and '
    f'{b[2]:.2f} ± {se[2]:.2f}, R2 {r2:.2f}. C predicts that the two are equal.')
kinds = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'embed_tokens', 'lm_head')
ck = {k: fit(y, np.log([clock(r, lambda ts: ts['lr'] / ts['norms'][k])[FINAL] for r in RS]))[0] for k in kinds}
say('- C from one kind of matrix alone: R2 ' + ', '.join(f'{v:.2f} ({k})' for k, v in ck.items()) + '.')

say()
say('## 3. Through training: which clock puts the cells on one curve?')
say()
say('Each cell has a curve of ln k50 (template seed 0, mean over seeds, checkpoints from step 500 where every seed passes the accuracy '
    f'gate; for greater-than, k at half of its ceiling where its clean metric is above {GT_GATE}) against a clock. At each value of the clock reached by at least 3 cells, take the SD of ln k50 across those cells; the table '
    'gives its mean. If k50 were a function of the clock alone, it would be near the seed noise of a cell mean (about 0.2).')
say()
X = {'ln C, MLP matrices': lambda r, s: math.log(r['C'][s]), 'ln C, every matrix': lambda r, s: math.log(r['Ctot'][s]),
     'ln sum of (eta/‖W‖)^2': lambda r, s: math.log(r['C2'][s]), 'ln sum of eta': lambda r, s: math.log(r['S'][s]),
     'validation loss': lambda r, s: r['st'][s]['val_loss'], 'ln step': lambda r, s: math.log(s)}


def curve(rs, f, key='k0'):
    steps = [s for s in sorted(rs[0]['st']) if s >= 500 and all(s in r[key] and s in r['st'] for r in rs)]
    x = np.array([np.mean([f(r, s) for r in rs]) for s in steps]); o = np.argsort(x)
    return x[o], np.array([np.mean([math.log(r[key][s]) for r in rs]) for s in steps])[o]


def spread(cs, f, key='k0'):
    T = [curve(cells[c], f, key) for c in cs]; sd, n = [], []
    for x in np.linspace(min(t[0][0] for t in T), max(t[0][-1] for t in T), 200):
        v = [np.interp(x, xs, ys) for xs, ys in T if xs[0] <= x <= xs[-1]]
        if len(v) >= 3: sd.append(np.std(v, ddof=1)); n.append(len(v))
    return np.average(sd, weights=n)


gridc = [c for c in CELLS if cells[c][0]['kind'] == 'grid']
say('| clock | SVA-PP, grid cells | SVA-PP, all cells | greater-than, grid cells |')
say('|---|---|---|---|')
for k, f in X.items(): say(f'| {k} | {spread(gridc, f):.2f} | {spread(CELLS, f):.2f} | {spread(gridc, f, "g"):.2f} |')
allpts = lambda cs, key='k0': np.std(np.concatenate([curve(cells[c], X['ln step'], key)[1] for c in cs]), ddof=1)
say(f'| (no clock: SD over all points) | {allpts(gridc):.2f} | {allpts(CELLS):.2f} | {allpts(gridc, "g"):.2f} |')
say()
say('k through training (geometric mean over seeds, template seed 0), greater-than / SVA-PP:')
say()
TS = (1500, 2000, 3000, 4000, FINAL)
say('| cell | ' + ' | '.join(f'step {t}' for t in TS) + ' |')
say('|---|' + '---|' * len(TS))
for c in sorted(gridc, key=lambda c: (cells[c][0]['lr'], cells[c][0]['lam'])):
    say(f'| {c} | ' + ' | '.join(f"{gmean([r['g'][t] for r in cells[c]]):.0f} / {gmean([r['k0'][t] for r in cells[c]]):.0f}"
                                 if all(t in r['g'] and t in r['k0'] for r in cells[c]) else '—' for t in TS) + ' |')

say()
say('## 4. k50 at the same C during training')
say()
say('k50 (template seed 0, interpolated on the cell curve) and validation loss when the cell reaches each C. Cells in order of eta.')
say()
CS = (0.0068, 0.0089, 0.0136, 0.018)
say('| cell | ' + ' | '.join(f'C = {c}' for c in CS) + ' |')
say('|---|' + '---|' * len(CS))
for c in sorted(gridc, key=lambda c: (-cells[c][0]['lr'], cells[c][0]['lam'])):
    xs, ys = curve(cells[c], X['ln C, MLP matrices'])
    steps = [s for s in sorted(cells[c][0]['st']) if s >= 500 and all(s in r['k0'] for r in cells[c])]
    ls = np.array([np.mean([r['st'][s]['val_loss'] for r in cells[c]]) for s in steps]); cx = np.array([np.mean([math.log(r['C'][s]) for r in cells[c]]) for s in steps])
    row = [f'{math.exp(np.interp(math.log(C), xs, ys)):.0f} (loss {np.interp(math.log(C), cx, ls):.2f})' if xs[0] <= math.log(C) <= xs[-1] + 1e-9 else '—' for C in CS]
    say(f'| {c} | ' + ' | '.join(row) + ' |')

Cf = np.array([r['C'][FINAL] for r in RS]); own = np.array([r['kind'] != 'switch' for r in RS]); CUT = 0.017
hi, lo = own & (Cf >= CUT), own & (Cf < CUT); low = np.array([r['lam'] < 0.3 for r in RS])
say()
say(f'Does k50 stop falling? Final k50 against the final C over the runs with one lambda throughout, split at C = {CUT}:')
say()
for label, m in ((f'C below {CUT}', lo), (f'C of {CUT} or more', hi)):
    r2, b, se = fit(y[m], lC[m])
    say(f'- {label}: {m.sum()} runs in {len(set(cellof[m]))} cells, slope of ln k50 on ln C {b[1]:+.2f} ± {se[1]:.2f}, geometric mean k50 {math.exp(y[m].mean()):.1f}, '
        f'SD of ln k50 {y[m].std(ddof=1):.2f}.')
a, b = y[hi & low], y[hi & ~low]; d = a.mean() - b.mean(); sed = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
say(f'- Among the runs with C of {CUT} or more, lambda 0.1 ({len(a)} runs) against lambda 0.5 or 1 ({len(b)} runs): {math.exp(d):.2f}× larger at lambda 0.1 '
    f'(t = {d / sed:.1f}; the split and the comparison were chosen after seeing the data).')

say()
say('## 5. Is the circuit small because the task is solved more strongly?')
say()
gap = np.array([final(r, 'sva_pp', 'gap') for r in RS]); acc = np.array([load(f"{r['dir']}/sva_pp.json")[FINAL]['acc'] for r in RS])
r2, b, se = fit(y, lC, gap)
say(f'- Final logit difference (clean prompts): {gap.min():.2f} to {gap.max():.2f}; accuracy {acc.min():.3f} to {acc.max():.3f}.')
say(f'- ln k50 on the logit difference: R2 {fit(y, gap)[0]:.2f}. Next to ln C its coefficient is {b[2]:+.2f} ± {se[2]:.2f}.')

say()
say('## 6. The other measures')
say()
say('R2 over runs (and for left-out cells) of ln of each measure on one predictor; b is the slope. Greater-than is k at half of its own ceiling. '
    'The generic baseline is the k50 of the neurons that matter most for the loss on ordinary text; it is not reached within the '
    'range of k in some runs, which are left out of its rows (so its rows understate how large it gets).')
say()


def generic(r):
    d = json.load(open(f"{r['dir']}/conf.json")); return [v for k, v in d.items() if k.endswith(f'step{FINAL}')][0]['gen_neuron']['k50']


M = {'SVA-PP k50': np.exp(y), 'SVA-RC k50': np.array([final(r, 'sva_rc', 'k50') for r in RS]),
     'greater-than k': np.array([final(r, 'gt', 'k_half') for r in RS]), 'generic k50': np.array([generic(r) for r in RS], float),
     'SVA-PP participation ratio': np.array([final(r, 'sva_pp', 'pr') for r in RS])}
say('| measure | runs | ln eta | ln C | loss |')
say('|---|---|---|---|---|')
for k, v in M.items():
    f = np.isfinite(v); yy = np.log(v[f])
    say(f'| {k} | {f.sum()} | ' + ' | '.join(f'{fit(yy, x[f])[0]:.2f} ({loco(yy, cellof[f], x[f]):.2f}), b {fit(yy, x[f])[1][1]:+.2f}' for x in (leta, lC, loss)) + ' |')
say()
say('Two predictors over the grid runs (R2, then the coefficients in the order named):')
say()
PAIRS = (('loss and ln eta', loss, leta), ('ln C and ln eta', lC, leta), ('ln eta and ln lambda', leta, llam), ('loss and ln lambda', loss, llam))
say('| measure | ' + ' | '.join(p[0] for p in PAIRS) + ' |')
say('|---|' + '---|' * len(PAIRS))
for k, v in M.items():
    f = GRID & np.isfinite(v); yy = np.log(v[f]); row = []
    for _, a, b in PAIRS:
        r2, co, se = fit(yy, a[f], b[f]); row.append(f'{r2:.2f}: {co[1]:+.2f} ± {se[1]:.2f}, {co[2]:+.2f} ± {se[2]:.2f}')
    say(f'| {k} | ' + ' | '.join(row) + ' |')
say()
say('Cell means of the measures (geometric; the generic baseline over the runs where it is reached, with their number):')
say()
say('| cell | runs | ' + ' | '.join(M) + ' |')
say('|---|---|' + '---|' * len(M))
for c in sorted(CELLS, key=lambda c: (cells[c][0]['kind'] != 'grid', cells[c][0]['lr'], cells[c][0]['lam'])):
    m = cellof == c; row = []
    for k, v in M.items():
        f = m & np.isfinite(v)
        row.append('—' if not f.any() else f'{gmean(v[f]):.1f}' + (f' ({f.sum()})' if k == 'generic k50' else ''))
    say(f'| {c} | {m.sum()} | ' + ' | '.join(row) + ' |')
r2, co, se = fit(np.log(M['greater-than k'][GRID]), leta[GRID], llam[GRID])
say()
say(f'- Greater-than at a fixed learning rate: a 10× higher lambda goes with a circuit {math.exp(-co[2] * math.log(10)):.2f}× smaller '
    f'({math.exp(-(co[2] + 2 * se[2]) * math.log(10)):.2f}–{math.exp(-(co[2] - 2 * se[2]) * math.log(10)):.2f}); a 2× higher learning rate, '
    f'{2 ** -co[1]:.2f}× smaller.')
ta, tb = (np.log(M['greater-than k'][cellof == c]) for c in ('lambda 0.1, eta 4.8e-3', 'lambda 1, eta 1.2e-3'))
d = tb.mean() - ta.mean(); sed = math.sqrt(ta.var(ddof=1) / len(ta) + tb.var(ddof=1) / len(tb))
say(f'- Greater-than at the two tuned cells: {math.exp(d):.2f}× larger at lambda 1 than at lambda 0.1 (t = {d / sed:.1f}), '
    'where SVA-PP is 1.33× smaller.')

say()
say('## 7. Seeds')
say()
res = y - np.array([y[cellof == c].mean() for c in cellof]); seeds = np.array([r['seed'] for r in RS])
say(f'- SD of ln k50 within cells: {math.sqrt((res ** 2).sum() / (len(y) - len(CELLS))):.2f}. Within cells, C and loss barely vary '
    f'(SD of ln C {np.std(lC - np.array([lC[cellof == c].mean() for c in cellof])):.3f}, of loss {np.std(loss - np.array([loss[cellof == c].mean() for c in cellof])):.4f}), '
    'so neither explains the seed spread.')
say('- Mean residual of ln k50 by seed over the cells with one lambda throughout (a switch run shares its start with its parent): '
    + ', '.join(f'seed {s} {res[own & (seeds == s)].mean():+.2f} ({(own & (seeds == s)).sum()} runs)' for s in sorted(set(seeds))) + '.')
say('- Pairing by seed. SD of the per-seed log ratio between two grid cells with the same eta (the unpaired value is in brackets):')
for a, b in (('lambda 0.1, eta 6e-4', 'lambda 1, eta 6e-4'), ('lambda 0.1, eta 1.2e-3', 'lambda 1, eta 1.2e-3'), ('lambda 0.5, eta 1.2e-3', 'lambda 1, eta 1.2e-3'),
             ('lambda 1, eta 3e-4', 'lambda 2, eta 3e-4'), ('lambda 0.1, eta 4.8e-3', 'lambda 1, eta 1.2e-3')):
    ka = {r['seed']: math.log(r['k']) for r in cells[a]}; kb = {r['seed']: math.log(r['k']) for r in cells[b]}; ss = sorted(set(ka) & set(kb))
    d = np.array([ka[s] - kb[s] for s in ss]); un = math.sqrt(np.var([ka[s] for s in ss], ddof=1) + np.var([kb[s] for s in ss], ddof=1))
    say(f'  - {a} against {b} ({len(ss)} seeds): ratio {math.exp(d.mean()):.2f}, SD {d.std(ddof=1):.2f} ({un:.2f}).')

say()
say('## 8. How many seeds a comparison needs')
say()
say('Smallest ratio between two cells that n seeds per cell detect in 80% of experiments at the two-sided 5% level, for the SDs of ln k50 '
    'seen in these cells (normal approximation, so slightly optimistic at n = 3).')
say()
say('| cells (SD of ln k50) | n = 3 | n = 5 | n = 10 | n = 15 |')
say('|---|---|---|---|---|')
sd = lambda c: np.std(np.log([r['k'] for r in cells[c]]), ddof=1)
for a, b in (('lambda 0.1, eta 4.8e-3', 'lambda 1, eta 1.2e-3'), ('lambda 0.1, eta 6e-4', 'lambda 1, eta 6e-4'), ('lambda 0.1, eta 1.2e-3', 'lambda 1, eta 1.2e-3')):
    say(f'| {a} ({sd(a):.2f}) against {b} ({sd(b):.2f}) | ' + ' | '.join(f'{math.exp(2.8 * math.sqrt((sd(a) ** 2 + sd(b) ** 2) / n)):.2f}×' for n in (3, 5, 10, 15)) + ' |')

text = '\n'.join(out) + '\n'
open(os.path.join(R, 'stress_efflr.md'), 'w').write(text)
print(text)
