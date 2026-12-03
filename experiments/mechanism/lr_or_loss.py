# Experiment 3, post hoc: is a small circuit just a well-trained model, or does the learning rate set its size apart from the loss?
# Final loss predicts the final SVA-PP k50 better than anything else (stress_efflr.py, section 1). This asks whether circuit
# size is therefore only a readout of the loss:
#   1 through training, do cells have the same circuit size when they have the same validation loss?
#   2 when the learning rate is decayed at the end of the constant-rate runs, the loss falls; does the circuit follow?
#   3 at the same peak learning rate, does the schedule (held constant against cosine) change the circuit?
#   4 between cells with the same final loss, does the learning rate still change the circuit?
# Usage (repo root): python experiments/mechanism/lr_or_loss.py [RESULTS_DIR]     Writes RESULTS_DIR/lr_or_loss.md.
import math, os
import numpy as np
from efflr_runs import R, FINAL, gmean, load, runs, cells, fit, k_half, final, welch

out = []
say = lambda s='': out.append(s)
RS = list(runs.values())
GT_GATE = 0.3
LOSSES = (3.6, 3.45, 3.3, 3.2)
for r in RS:
    r['g'] = {s: k_half(v['curve']) for s, v in load(f"{r['dir']}/gt.json").items() if v['metric_clean'] > GT_GATE}
    r['gt'], r['rc'] = final(r, 'gt', 'k_half'), final(r, 'sva_rc', 'k50')
GRIDC = sorted((c for c in cells if cells[c][0]['kind'] == 'grid'), key=lambda c: (cells[c][0]['lr'], cells[c][0]['lam']))
FINALS = (('SVA-PP', 'k'), ('SVA-RC', 'rc'), ('greater-than', 'gt'))
mloss = lambda c, s=FINAL: np.mean([r['st'][s]['val_loss'] for r in cells[c]])
ratio = lambda a, b: '{:.2f}× ({:.2f}–{:.2f}), t = {:.1f}'.format(*welch(a, b))


def curve(c, key):
    """Mean validation loss and mean ln k of a cell at the checkpoints where every run has both (template seed 0)."""
    rs = cells[c]; steps = [s for s in sorted(rs[0]['st']) if s >= 500 and all(s in r[key] and s in r['st'] for r in rs)]
    x = np.array([mloss(c, s) for s in steps]); o = np.argsort(x)
    return x[o], np.array([np.mean([math.log(r[key][s]) for r in rs]) for s in steps])[o]


def at_loss(c, key, L):
    x, v = curve(c, key)
    return float(np.interp(L, x, v)) if len(x) > 1 and x[0] <= L <= x[-1] else None


say('# Experiment 3, post hoc: the learning rate or the loss?')
say()
say(f'{len(RS)} runs. Nothing here was fixed before the runs. Through training, k is measured on template seed 0; final values are '
    'geometric means over template seeds 0–3. Greater-than k is the number of neurons at half of its own ceiling, at checkpoints '
    f'where the clean metric exceeds {GT_GATE}.')
say()
say('## 1. Circuit size at the same validation loss, through training')
say()
say('Grid cells (cosine schedule). Each entry is SVA-PP k50 / greater-than k when the cell\'s mean validation loss passes the value '
    'in the column (interpolated in ln k; — where the cell does not pass it or the task is not yet done).')
say()
say('| cell | ' + ' | '.join(f'loss {L}' for L in LOSSES) + ' | final loss |')
say('|---|' + '---|' * (len(LOSSES) + 1))
for c in GRIDC:
    row = []
    for L in LOSSES:
        a, b = at_loss(c, 'k0', L), at_loss(c, 'g', L)
        row.append('/'.join('—' if v is None else f'{math.exp(v):.0f}' for v in (a, b)))
    say(f'| {c} | ' + ' | '.join(row) + f' | {mloss(c):.3f} |')
say()
say('Slope of ln k on ln η across the cells that pass each loss (and what a 2× higher η does):')
say()
say('| loss | SVA-PP | greater-than |')
say('|---|---|---|')
for L in LOSSES:
    row = []
    for key in ('k0', 'g'):
        p = np.array([(math.log(cells[c][0]['lr']), at_loss(c, key, L)) for c in GRIDC if at_loss(c, key, L) is not None])
        r2, b, se = fit(p[:, 1], p[:, 0]); row.append(f'{b[1]:+.2f} ± {se[1]:.2f} ({2 ** -b[1]:.2f}× smaller; {len(p)} cells)')
    say(f'| {L} | ' + ' | '.join(row) + ' |')
say()
for key, name in (('k0', 'SVA-PP'), ('g', 'greater-than')):
    Y, Lo, E, La = [], [], [], []
    for c in GRIDC:
        x, v = curve(c, key)
        Y += list(v); Lo += list(x); E += [math.log(cells[c][0]['lr'])] * len(x); La += [math.log(cells[c][0]['lam'])] * len(x)
    Y, Lo, E, La = map(np.array, (Y, Lo, E, La)); r2, b, se = fit(Y, Lo, E, La)
    say(f'- {name}, all {len(Y)} checkpoint means of the grid cells: loss alone R2 {fit(Y, Lo)[0]:.2f}; loss, ln η and ln λ together '
        f'{r2:.2f}, with ln η {b[2]:+.2f} ± {se[2]:.2f} and ln λ {b[3]:+.2f} ± {se[3]:.2f} (checkpoints of one run are not independent, '
        'so the errors are too small).')
say('- Caution: during training the loss also depends on the learning rate at that moment (section 2), so "the same loss" '
    'is not the same progress. The comparisons at the end of training (sections 3 and 4) do not have this problem to the same degree.')
say()
say('## 2. The decay at the end of the constant-rate runs')
say()
say('The warmup-stable-decay runs hold η = 6e-4 until step 3,750 and then decay it. The loss falls during the decay. '
    'Mean loss and geometric-mean k (template seed 0) before the decay and at the end:')
say()
say('| cell | loss at 3,750 | loss at end | SVA-PP k50 at 3,750 | at end | greater-than k at 3,750 | at end |')
say('|---|---|---|---|---|---|---|')
for c in ('lambda 0.1, WSD', 'lambda 1, WSD'):
    rs = cells[c]; g = lambda key, s: gmean([r[key][s] for r in rs])
    say(f'| {c} | {mloss(c, 3750):.3f} | {mloss(c):.3f} | {g("k0", 3750):.1f} | {g("k0", FINAL):.1f} | {g("g", 3750):.1f} | {g("g", FINAL):.1f} |')
say()
W = cells['lambda 1, WSD']; kw = [r['k0'][3750] for r in W]
say(f'A worse loss with a smaller circuit: λ = 1 at constant η, step 3,750 (loss {mloss("lambda 1, WSD", 3750):.3f}, SVA-PP k50 {gmean(kw):.1f}), '
    'against the end of cosine runs (template seed 0):')
say()
for c in ('lambda 0.1, eta 6e-4', 'lambda 0.1, eta 1.2e-3', 'lambda 1, eta 6e-4'):
    kc = [r['k0'][FINAL] for r in cells[c]]
    say(f'- {c}: loss {mloss(c):.3f}, k50 {gmean(kc):.1f}; larger by {ratio(kc, kw)}.')
say()
say('## 3. The schedule at the same peak learning rate')
say()
say('Cosine against warmup-stable-decay at η = 6e-4: same peak, same steps, more summed learning rate when it is held. '
    'Ratio of final circuit sizes, cosine over held (95% interval, Welch on logs):')
say()
say('| λ | loss, cosine | loss, held | ' + ' | '.join(n for n, _ in FINALS) + ' |')
say('|---|---|---|' + '---|' * len(FINALS))
for lam in ('0.1', '1'):
    a, b = f'lambda {lam}, eta 6e-4', f'lambda {lam}, WSD'
    say(f'| {lam} | {mloss(a):.3f} | {mloss(b):.3f} | ' + ' | '.join(ratio([r[k] for r in cells[a]], [r[k] for r in cells[b]]) for _, k in FINALS) + ' |')
say()
say('## 4. The same final loss at different learning rates')
say()
say('Cells whose final loss is within 0.01 of the best. Final circuit sizes (geometric mean), then ratios against the cell with the '
    'highest learning rate (λ = 0.1, η = 4.8e-3).')
say()
best = min(mloss(c) for c in GRIDC); near = [c for c in GRIDC if mloss(c) - best < 0.01]; ref = 'lambda 0.1, eta 4.8e-3'
say('| cell | runs | final loss | ' + ' | '.join(n for n, _ in FINALS) + ' |')
say('|---|---|---|' + '---|' * len(FINALS))
for c in near:
    say(f'| {c} | {len(cells[c])} | {mloss(c):.4f} | ' + ' | '.join(f'{gmean([r[k] for r in cells[c]]):.1f}' for _, k in FINALS) + ' |')
say()
say('| cell, against ' + ref + ' | ' + ' | '.join(n for n, _ in FINALS) + ' |')
say('|---|' + '---|' * len(FINALS))
for c in near:
    if c != ref: say(f'| {c} | ' + ' | '.join(ratio([r[k] for r in cells[c]], [r[k] for r in cells[ref]]) for _, k in FINALS) + ' |')
say()
say('Greater-than k by run in these cells (seed: k): ' + '; '.join(f'{c}: ' + ', '.join(f'{r["seed"]}: {r["gt"]:.0f}' for r in cells[c]) for c in near) + '.')

text = '\n'.join(out) + '\n'
open(os.path.join(R, 'lr_or_loss.md'), 'w').write(text)
print(text)
