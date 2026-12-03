# The checks of the second batch on the final checkpoints (checks.py): how concentrated the neurons' sizes are, where each
# task's circuit stands among them, and what removing the circuit costs on ordinary text.
# Reads results/checks/RUN.json, results/RUN.json (the accuracy gate of this folder's tasks) and the runs of experiment 3.
# A run counts for a task if the task passes its gate on template seed 0: accuracy of at least 0.85 clean and corrupted
# for the tasks of this folder, 0.9 for SVA (as in experiment 3), none for greater-than.
# Usage (repo root): python experiments/tasks/analyze_checks.py      Writes experiments/tasks/results/checks.md.
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.join(HERE, '..', 'mechanism'))
from efflr_runs import FINAL, gmean, runs, cells, fit, load, tq      # noqa: E402

R = os.path.join(HERE, 'results')
NAMES = {'sva_pp': 'SVA-PP', 'sva_rc': 'SVA-RC', 'gt': 'greater-than'}
TASKS = ('sva_pp', 'sva_rc', 'gt', 'dn', 'gender', 'bracket', 'verb', 'capital', 'capital4', 'language', 'city', 'continent')
nm = lambda t: NAMES.get(t, t)
out = []
say = lambda s='': out.append(s)
head = lambda first, cols: (say('| ' + ' | '.join((first,) + tuple(cols)) + ' |'), say('|---|' + '---|' * len(cols)))
RS = []
for r in runs.values():
    spec, p = f"{r['name']}/ckpt/step{FINAL}", os.path.join(R, 'checks', r['name'] + '.json')
    d = json.load(open(p)).get(spec) if os.path.exists(p) else None
    if not d: continue
    own = json.load(open(os.path.join(R, r['name'] + '.json'))).get(spec, {})
    r['chk'], r['c'] = d, {}
    for t, v in d['tasks'].items():
        if t in ('sva_pp', 'sva_rc'): ok = load(os.path.join(r['dir'], t + '.json'))[FINAL]['acc'] >= 0.9
        elif t == 'gt': ok = True
        else: o = own.get(f'{t}/t0/src'); ok = bool(o) and min(o['acc'], o['acc_s']) >= 0.85
        if ok: r['c'][t] = v
    RS.append(r)
GRID = [r for r in RS if r['kind'] == 'grid']
CELLS = {c: [r for r in v if 'chk' in r] for c, v in cells.items()}
GRIDC = sorted((c for c in CELLS if CELLS[c] and CELLS[c][0]['kind'] == 'grid'), key=lambda c: (CELLS[c][0]['lam'], CELLS[c][0]['lr']))
OTHER = sorted(c for c in CELLS if CELLS[c] and c not in GRIDC)
short = lambda c: c.replace('lambda ', 'λ ').replace('eta ', 'η ')
ci = lambda b, se, df, i: f'{b[i]:+.2f} ({b[i] - tq(df) * se[i]:+.2f} to {b[i] + tq(df) * se[i]:+.2f})'
lg = lambda rs, f: np.log([f(r) for r in rs])
X = lambda rs: (lg(rs, lambda r: r['lr']), lg(rs, lambda r: r['lam']))

say('# Checks on the final checkpoints: neuron sizes, and the cost of removing a circuit')
say()
say(f'{len(RS)} runs, final checkpoint (step {FINAL}), {RS[0]["chk"]["n_tok"]:,} tokens of ordinary text. The size of a neuron is the standard deviation of its '
    'activation times the norm of its output weights. The participation ratio of the squared sizes is the number of equal neurons that would hold the same total; '
    'there are 24,576 neurons, 2,048 in a layer. Loss increases are in nats per token (shown ×1000), on the same tokens as the intact model. '
    'Circuits are the first ⌈k50⌉ neurons of each task\'s ranking on template seed 0. Written by `analyze_checks.py`.')
say()
say('## 1. How concentrated are the neurons\' sizes?')
say()
head('cell', ('runs', 'loss', 'participation ratio', 'share of the largest 1%', '64 largest removed', '256', '1,024', '1,024 random removed'))
for c in GRIDC + OTHER:
    rs = CELLS[c]; ch = [r['chk'] for r in rs]
    say(f'| {short(c)} | {len(rs)} | {np.mean([x["loss"] for x in ch]):.3f} | {gmean([x["pr"] for x in ch]):.0f} | {np.mean([x["top1"] for x in ch]):.2f} | '
        + ' | '.join(f'{1000 * np.mean([x["big"][K][0] for x in ch]):.0f}' for K in ('64', '256', '1024')) + f' | {1000 * np.mean([x["big"]["1024"][1] for x in ch]):.0f} |')
say()
r2, b, se = fit(lg(GRID, lambda r: r['chk']['pr']), *X(GRID)); df = len(GRID) - 3
say(f'Over the {len(GRID)} grid runs, ln(participation ratio) on ln η and ln λ: ln η {ci(b, se, df, 1)}, ln λ {ci(b, se, df, 2)}, R² {r2:.2f}. '
    f'A 2× higher η multiplies the participation ratio by {2 ** b[1]:.2f}.')
r2, b, se = fit(lg(GRID, lambda r: r['chk']['top1']), *X(GRID))
say(f'The same for the share of the largest 1%: ln η {ci(b, se, df, 1)}, ln λ {ci(b, se, df, 2)}, R² {r2:.2f}.')
say()
say('Participation ratio within each layer (geometric mean over the runs of a cell; of 2,048):')
say()
head('cell', tuple(str(l + 1) for l in range(12)))
for c in GRIDC + OTHER:
    say(f'| {short(c)} | ' + ' | '.join(f'{gmean([r["chk"]["pr_layer"][l] for r in CELLS[c]]):.0f}' for l in range(12)) + ' |')
say()
say('## 2. Does concentration account for the learning rate?')
say()
say('Per task over the grid runs that pass the gate: the coefficient of ln η in the fit of ln k on ln η and ln λ (k is k50 on template seed 0), then the same '
    'with ln(participation ratio) added. "Accounts": the interval of ln η then includes zero and that of the participation ratio does not. '
    'Last column: the correlation of ln k with ln(participation ratio) within cells (cells of three runs or more, all 57 runs; cell means removed).')
say()
head('task', ('runs', 'ln η alone', 'ln η with the ratio', 'ln(participation ratio)', 'accounts', 'within cells (runs)'))
for t in TASKS:
    rs = [r for r in GRID if t in r['c']]
    if len(rs) < 10: say(f'| {nm(t)} | {len(rs)} |' + ' — |' * 5); continue
    y = lg(rs, lambda r: r['c'][t]['k50']); _, b0, se0 = fit(y, *X(rs)); _, b, se = fit(y, *X(rs), lg(rs, lambda r: r['chk']['pr']))
    h1, h3 = tq(len(rs) - 4) * se[1], tq(len(rs) - 4) * se[3]
    acc = 'yes' if abs(b[1]) < h1 and abs(b[3]) > h3 else 'no'
    a, c2 = [], []
    for c, v in CELLS.items():
        v = [r for r in v if t in r['c']]
        if len(v) < 3: continue
        yk, yp = np.log([r['c'][t]['k50'] for r in v]), np.log([r['chk']['pr'] for r in v]); a += list(yk - yk.mean()); c2 += list(yp - yp.mean())
    say(f'| {nm(t)} | {len(rs)} | {ci(b0, se0, len(rs) - 3, 1)} | {ci(b, se, len(rs) - 4, 1)} | {ci(b, se, len(rs) - 4, 3)} | {acc} | {np.corrcoef(a, c2)[0, 1]:+.2f} ({len(a)}) |')
say()
say('The same with two other measures of concentration in place of the participation ratio (not fixed in advance; the participation ratio is set by a handful of '
    'giant neurons and varies a lot between runs of a cell): the share of the largest 1%, and the mean over the layers of ln(participation ratio within the layer).')
say()
head('task', ('ln η with the share of the largest 1%', 'ln(share)', 'ln η with the per-layer ratio', 'per-layer ratio'))
for t in TASKS:
    rs = [r for r in GRID if t in r['c']]
    if len(rs) < 10: continue
    y, row = lg(rs, lambda r: r['c'][t]['k50']), []
    for z in (lg(rs, lambda r: r['chk']['top1']), np.array([np.mean(np.log(r['chk']['pr_layer'])) for r in rs])):
        _, b, se = fit(y, *X(rs), z); row += [ci(b, se, len(rs) - 4, 1), ci(b, se, len(rs) - 4, 3)]
    say(f'| {nm(t)} | ' + ' | '.join(row) + ' |')
say()
say('## 3. Where the circuit\'s neurons stand in size')
say()
for key, title, fmt in (('pct', 'Median size percentile of the circuit\'s neurons within their layer (0.5 for random neurons)', '%.2f'),
                        ('in_top1l', 'Share of the circuit\'s neurons among the largest 1% of their layer (0.01 for random neurons)', '%.2f'),
                        ('rel', 'Median size of the circuit\'s neurons over the median size of their layer', '%.2f')):
    say(title + ', mean over the runs of a cell:'); say()
    head('task', tuple(short(c) for c in GRIDC))
    for t in TASKS:
        say(f'| {nm(t)} | ' + ' | '.join((fmt % np.mean([r['c'][t][key] for r in CELLS[c] if t in r['c']])) if any(t in r['c'] for r in CELLS[c]) else '—' for c in GRIDC) + ' |')
    say()
say('Mean layer of the circuit\'s neurons (1 to 12):'); say()
head('task', tuple(short(c) for c in GRIDC))
for t in TASKS:
    ml = lambda r: np.dot(r['c'][t]['layers'], np.arange(1, 13)) / sum(r['c'][t]['layers'])
    say(f'| {nm(t)} | ' + ' | '.join(f'{np.mean([ml(r) for r in CELLS[c] if t in r["c"]]):.1f}' if any(t in r['c'] for r in CELLS[c]) else '—' for c in GRIDC) + ' |')
say()
say('## 4. What removing a circuit costs on ordinary text')
say()
say('Loss increase ×1000 when the circuit is removed (mean over the runs of a cell; in brackets the number of neurons removed, geometric mean). '
    'A star: the circuit of at least one run is longer than the stored ranking and was cut to it.')
say()
cellv = lambda c, t: [r['c'][t] for r in CELLS[c] if t in r['c']]
star = lambda v: '*' if any(x['capped'] for x in v) else ''
head('task', tuple(short(c) for c in GRIDC))
for t in TASKS:
    say(f'| {nm(t)} | ' + ' | '.join(f'{1000 * np.mean([x["d"] for x in v]):.1f} ({gmean([x["n"] for x in v]):.0f}{star(v)})' if v else '—' for v in (cellv(c, t) for c in GRIDC)) + ' |')
say()
for key, title in (('d_rand', 'the same number of random neurons in the same layers'), ('d_size', 'neurons of the same size')):
    say(f'The same cost over that of {title} (ratio of the cell means):'); say()
    head('task', tuple(short(c) for c in GRIDC))
    for t in TASKS:
        say(f'| {nm(t)} | ' + ' | '.join(f'{np.mean([x["d"] for x in v]) / np.mean([np.mean(x[key]) for x in v]):.1f}' if v else '—' for v in (cellv(c, t) for c in GRIDC)) + ' |')
    say()
say('Cost per neuron ×1e6 (the cell mean of the cost over the number of neurons removed):'); say()
head('task', tuple(short(c) for c in GRIDC))
for t in TASKS:
    say(f'| {nm(t)} | ' + ' | '.join(f'{1e6 * np.mean([x["d"] / x["n"] for x in v]):.0f}' if v else '—' for v in (cellv(c, t) for c in GRIDC)) + ' |')
say()
say('Slopes on ln η over the grid runs, with ln λ (95% interval): of the total cost, of the cost per neuron, and of the cost over that of same-size neurons. '
    'Runs where a cost is not positive are left out (the number of runs used is in brackets).')
say()
head('task', ('total cost', 'per neuron', 'over same-size neurons'))
for t in TASKS:
    row = []
    for f in (lambda x: x['d'], lambda x: x['d'] / x['n'], lambda x: x['d'] / x['d_size'] if x['d_size'] > 0 else -1):
        rs = [r for r in GRID if t in r['c'] and f(r['c'][t]) > 0]
        if len(rs) < 10: row.append('—'); continue
        _, b, se = fit(lg(rs, lambda r: f(r['c'][t])), *X(rs)); row.append(f'{ci(b, se, len(rs) - 3, 1)} ({len(rs)})')
    say(f'| {nm(t)} | ' + ' | '.join(row) + ' |')
text = '\n'.join(out) + '\n'
open(os.path.join(R, 'checks.md'), 'w').write(text)
print(text)
