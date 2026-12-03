# More tasks on the final checkpoints of experiment 3: does the learning rate set circuit size on them too?
# Reads experiments/tasks/results/RUN.json (score_stored.py) and the runs of experiment 3 (experiments/mechanism/efflr_runs.py).
# A run's circuit size on a task is the geometric mean of k50 over the template seeds; the run counts for the task only if
# every template seed has accuracy of at least GATE on the clean and on the corrupted prompts and a finite k50.
# Usage (repo root): python experiments/tasks/analyze.py      Writes experiments/tasks/results/tasks.md.
# A task counts if at least NEED of the 57 runs pass.
# The last section repeats the slopes without the one run at lambda = 1, eta = 2.4e-3 (a cell of a single run).
# Environment: TSEEDS (default 0,1,2,3), the template seeds to use, and GATE (default 0.85); with other values the file is
# tasks_tSEEDS.md or tasks_gateGATE.md. TASKS (default dn,gender,bracket,capital,verb) and NAME (default tasks) give another
# set of tasks its own file and figure: TASKS=language,city,continent,capital,capital4 NAME=facts for the second batch.
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.join(HERE, '..', 'mechanism'))
from efflr_runs import FINAL, gmean, runs, cells, fit, final, welch, spearman, tq      # noqa: E402

R = os.path.join(HERE, 'results')
NEW, NAME = tuple(os.environ.get('TASKS', 'dn,gender,bracket,capital,verb').split(',')), os.environ.get('NAME', 'tasks')
OLD = (('SVA-PP', 'pp'), ('SVA-RC', 'rc'), ('greater-than', 'gt'))
TS, GATE = tuple(int(t) for t in os.environ.get('TSEEDS', '0,1,2,3').split(',')), float(os.environ.get('GATE', 0.85))
NEED = 52
out = []
say = lambda s='': out.append(s)
RS = list(runs.values())
for r in RS:
    r['pp'], r['rc'], r['gt'] = r['k'], final(r, 'sva_rc', 'k50'), final(r, 'gt', 'k_half')
    p = os.path.join(R, r['name'] + '.json')
    d = json.load(open(p)).get(f"{r['name']}/ckpt/step{FINAL}", {}) if os.path.exists(p) else {}
    r['acc'] = {}
    for t in NEW:
        v = [d.get(f'{t}/t{s}/src') for s in TS]
        if not all(v): continue
        r['acc'][t] = min(min(x['acc'], x['acc_s']) for x in v)
        if r['acc'][t] >= GATE and all(x['k50'] == x['k50'] for x in v):
            r[t] = gmean([x['k50'] for x in v]); r[t + '_ts'] = [x['k50'] for x in v]
ALLT = tuple((t, t) for t in NEW) + OLD
have = lambda c, k: [r[k] for r in cells[c] if k in r]
full = lambda c, k: len(have(c, k)) == len(cells[c])                    # every run of the cell passes the gate
mloss = lambda c: np.mean([r['loss'] for r in cells[c]])
g = lambda c, k: f'{gmean(have(c, k)):.0f}' + ('' if full(c, k) else f' ({len(have(c, k))})') if have(c, k) else '—'
ratio = lambda a, b: '{:.2f}× ({:.2f}–{:.2f}), t = {:.1f}'.format(*welch(a, b)) if min(len(a), len(b)) > 1 else '—'
head = lambda first, cols: (say('| ' + ' | '.join((first,) + tuple(cols)) + ' |'), say('|---|' + '---|' * len(cols)))
GRIDC = sorted((c for c in cells if cells[c][0]['kind'] == 'grid'), key=lambda c: (cells[c][0]['lam'], cells[c][0]['lr']))
OTHER = sorted(c for c in cells if c not in GRIDC)
cell = lambda lam, lr: f'lambda {lam}, eta {lr}'
GRID = [r for r in RS if r['kind'] == 'grid']

VARIANT = [f'task set {NAME}'] * (NAME != 'tasks') + [f'template seed{"s" * (len(TS) > 1)} {", ".join(map(str, TS))}'] * (TS != (0, 1, 2, 3)) + [f'accuracy gate {GATE}'] * (GATE != 0.85)
say('# More tasks on the final checkpoints of experiment 3' + (f' ({"; ".join(VARIANT)})' if VARIANT else ''))
say()
say(f'{len(RS)} runs, final checkpoint (step {FINAL}). New tasks: {", ".join(NEW)} (`task_k50.py`), k50 at the source position, geometric mean '
    f'over template seeds {", ".join(map(str, TS))}. A run counts for a task if clean and corrupted accuracy are at least {GATE} on every template seed, and a task counts if at least {NEED} runs pass. '
    'SVA and greater-than are repeated from experiment 3 for comparison.')
say()
say('## 1. Accuracy gate')
say()
head('task', ('runs scored', 'runs passing', 'counts', 'lowest accuracy', 'median accuracy'))
COUNTS = [t for t in NEW if sum(t in r for r in RS) >= NEED]
for t in NEW:
    a = [r['acc'][t] for r in RS if t in r['acc']]
    say(f'| {t} | {len(a)} | {sum(t in r for r in RS)} | {"yes" if t in COUNTS else "no"} | {min(a):.2f} | {np.median(a):.2f} |' if a else f'| {t} | 0 | 0 | no | — | — |')
say()
say('Spread of k50 across the four template seeds within a run, and across training seeds within a cell (SD of ln k, pooled):')
say()
head('task', ('template seeds', 'training seeds'))
for t in NEW:
    w = [np.var(np.log(r[t + '_ts']), ddof=1) for r in RS if t in r and len(TS) > 1]
    b = [np.var(np.log(have(c, t)), ddof=1) for c in cells if len(have(c, t)) > 2]
    say(f'| {t} | ' + ' | '.join(f'{math.sqrt(np.mean(v)):.2f}' if v else '—' for v in (w, b)) + ' |')
say()
say('## 2. The questions fixed in advance')
say()
say('Question 1: slope of ln k on ln η over the grid runs, with ln λ as a second regressor (95% interval); the task follows the learning rate if '
    'the interval is below zero. Question 2: λ = 1 at η = 1.2e-3 over λ = 0.1 at η = 4.8e-3, two cells with the same loss. Question 3: λ = 0.1 over '
    'λ = 1 at η = 6e-4, and with each λ at its best learning rate (the inverse of question 2).')
say()
head('task', ('1: slope on ln η', 'follows η', '2: same loss, 4× the learning rate', 'reading', '3: λ at η = 6e-4', 'λ tuned'))
verdicts = {}
for n, k in ALLT:
    rs = [r for r in GRID if k in r]; a, b = have(cell('1', '1.2e-3'), k), have(cell('0.1', '4.8e-3'), k)
    if len(rs) < 8 or min(len(a), len(b)) < 2: say(f'| {n} |' + ' — |' * 6); continue
    _, c, se = fit(np.log([r[k] for r in rs]), np.log([r['lr'] for r in rs]), np.log([r['lam'] for r in rs])); h = tq(len(rs) - 3) * se[1]
    m, lo, hi, _ = welch(a, b)
    verdicts[n] = ('yes' if c[1] + h < 0 else 'no', 'keeps the size η set' if lo > 1 else 'weight decay matters' if hi < 1 else 'floor' if hi < 2 else 'unresolved')
    say(f'| {n} | {c[1]:+.2f} ({c[1] - h:+.2f} to {c[1] + h:+.2f}; {len(rs)} runs) | {verdicts[n][0]} | {ratio(a, b)} | {verdicts[n][1]} | '
        f'{ratio(have(cell("0.1", "6e-4"), k), have(cell("1", "6e-4"), k))} | {ratio(b, a)} |')
say()
new = [verdicts[t] for t in COUNTS if t in verdicts]
say(f'New tasks that count and follow the learning rate: {sum(v[0] == "yes" for v in new)} of {len(new)}. Readings of question 2: '
    + ', '.join(f'{x}: {sum(v[1] == x for v in new)}' for x in ('keeps the size η set', 'floor', 'weight decay matters', 'unresolved')) + '.')
say()
say('## 3. Circuit size by cell')
say()
say('Geometric mean k per cell (number of runs passing the gate in brackets where not all do).')
say()
head('cell', ('runs', 'final loss') + tuple(n for n, _ in ALLT))
for c in GRIDC + OTHER:
    say(f'| {c} | {len(cells[c])} | {mloss(c):.3f} | ' + ' | '.join(g(c, k) for _, k in ALLT) + ' |')
say()
say('## 4. The learning rate at a fixed weight decay')
say()
say('Slope of ln k on ln η over the runs of the cosine grid at one λ (± standard error; in brackets what a 2× higher η does, and the runs).')
say()
head('task', ('λ = 0.1 (η 6e-4 to 4.8e-3)', 'λ = 1 (η 3e-4 to 2.4e-3)', 'both, with ln λ: ln η', 'ln λ'))
for n, k in ALLT:
    row = []
    for lam in (0.1, 1.0):
        rs = [r for r in GRID if r['lam'] == lam and k in r]
        if len(rs) < 4: row.append('—'); continue
        _, b, se = fit(np.log([r[k] for r in rs]), np.log([r['lr'] for r in rs]))
        row.append(f'{b[1]:+.2f} ± {se[1]:.2f} ({2 ** abs(b[1]):.2f}× {"smaller" if b[1] < 0 else "larger"}; {len(rs)})')
    rs = [r for r in GRID if k in r]
    if len(rs) > 5:
        _, b, se = fit(np.log([r[k] for r in rs]), np.log([r['lr'] for r in rs]), np.log([r['lam'] for r in rs]))
        row += [f'{b[1]:+.2f} ± {se[1]:.2f}', f'{b[2]:+.2f} ± {se[2]:.2f}']
    else: row += ['—', '—']
    say(f'| {n} | ' + ' | '.join(row) + ' |')
say()
say('Step by step at λ = 0.1: ratio of circuit sizes, the lower η over the higher (95% interval, Welch on logs).')
say()
LRS = ('6e-4', '1.2e-3', '2.4e-3', '4.8e-3')
head('task', tuple(f'{a} / {b}' for a, b in zip(LRS, LRS[1:])) + ('6e-4 / 4.8e-3',))
for n, k in ALLT:
    say(f'| {n} | ' + ' | '.join(ratio(have(cell('0.1', a), k), have(cell('0.1', b), k)) for a, b in list(zip(LRS, LRS[1:])) + [(LRS[0], LRS[-1])]) + ' |')
say()
say('## 5. Weight decay: at a fixed learning rate, and tuned against tuned')
say()
say('Ratio of circuit sizes, λ = 0.1 over λ = 1. Fixed: both at η = 6e-4, and both at η = 1.2e-3. Tuned: each λ at the learning rate '
    f'with its lowest loss, λ = 0.1 at η = 4.8e-3 (loss {mloss(cell("0.1", "4.8e-3")):.3f}) over λ = 1 at η = 1.2e-3 (loss {mloss(cell("1", "1.2e-3")):.3f}).')
say()
head('task', ('η = 6e-4', 'η = 1.2e-3', 'tuned'))
for n, k in ALLT:
    say(f'| {n} | ' + ' | '.join(ratio(have(cell('0.1', a), k), have(cell('1', b), k)) for a, b in (('6e-4', '6e-4'), ('1.2e-3', '1.2e-3'), ('4.8e-3', '1.2e-3'))) + ' |')
say()
say('## 6. The same final loss at different learning rates')
say()
best = min(mloss(c) for c in GRIDC); near = [c for c in GRIDC if mloss(c) - best < 0.01]; ref = cell('0.1', '4.8e-3')
say(f'Cells whose final loss is within 0.01 of the best ({", ".join(f"{c}: {mloss(c):.4f}" for c in near)}). Ratio of circuit sizes against {ref}.')
say()
head('task', tuple(c for c in near if c != ref))
for n, k in ALLT:
    say(f'| {n} | ' + ' | '.join(ratio(have(c, k), have(ref, k)) for c in near if c != ref) + ' |')
say()
say('## 7. The schedule at the same peak learning rate, and the switches')
say()
say('Cosine over warmup-stable-decay at η = 6e-4 (the held rate has more summed learning rate), and the switch runs against the '
    'grid cell of their final λ at η = 6e-4 (switch over grid).')
say()
SW = ('lambda 1 -> 0.1 at 1250', 'lambda 1 -> 0.1 at 2000', 'lambda 0.1 -> 1 at 2000')
head('task', ('cosine / held, λ = 0.1', 'cosine / held, λ = 1') + tuple(f'{c} / grid' for c in SW))
for n, k in ALLT:
    row = [ratio(have(cell(lam, '6e-4'), k), have(f'lambda {lam}, WSD', k)) for lam in ('0.1', '1')]
    row += [ratio(have(c, k), have(cell(c.split(' -> ')[1].split(' ')[0], '6e-4'), k)) for c in SW]
    say(f'| {n} | ' + ' | '.join(row) + ' |')
say()
say('## 8. What predicts circuit size across all runs')
say()
say('R2 of ln k over the runs that pass the gate, on the final loss alone, on ln η and ln λ (peak η, final λ), and on all three; '
    'then the rank correlation of each task with SVA-PP and with greater-than across runs.')
say()
head('task', ('runs', 'loss', 'ln η, ln λ', 'all three', 'ln η given loss and ln λ', 'with SVA-PP', 'with greater-than'))
for n, k in ALLT:
    rs = [r for r in RS if k in r]
    if len(rs) < 8: say(f'| {n} | {len(rs)} |' + ' — |' * 6); continue
    y, lo, e, la = (np.array(v) for v in ([math.log(r[k]) for r in rs], [r['loss'] for r in rs], [math.log(r['lr']) for r in rs], [math.log(r['lam']) for r in rs]))
    r3, b, se = fit(y, lo, e, la)
    say(f'| {n} | {len(rs)} | {fit(y, lo)[0]:.2f} | {fit(y, e, la)[0]:.2f} | {r3:.2f} | {b[2]:+.2f} ± {se[2]:.2f} | '
        f'{spearman(y, [r["pp"] for r in rs]):+.2f} | {spearman(y, [r["gt"] for r in rs]):+.2f} |')
say()
say('## 9. Without the one run at λ = 1, η = 2.4e-3')
say()
say('Not fixed in advance. That cell has one run, at the highest learning rate of λ = 1. Slope of ln k on ln η (95% interval): over the grid without '
    'that run (with ln λ), at λ = 1 without it (η 3e-4 to 1.2e-3), and at λ = 0.1 (η 6e-4 to 4.8e-3).')
say()
head('task', ('grid without the run', 'λ = 1 without the run', 'λ = 0.1'))
lone = lambda r: r['lam'] == 1 and abs(r['lr'] - 2.4e-3) < 1e-9
for n, k in ALLT:
    row = []
    for rs, lam in (([r for r in GRID if k in r and not lone(r)], True), ([r for r in GRID if k in r and r['lam'] == 1 and not lone(r)], False),
                    ([r for r in GRID if k in r and r['lam'] == 0.1], False)):
        if len(rs) < 8: row.append('—'); continue
        xs = (np.log([r['lr'] for r in rs]),) + ((np.log([r['lam'] for r in rs]),) if lam else ())
        _, c, se = fit(np.log([r[k] for r in rs]), *xs); h = tq(len(rs) - len(xs) - 1) * se[1]
        row.append(f'{c[1]:+.2f} ({c[1] - h:+.2f} to {c[1] + h:+.2f}; {len(rs)} runs)')
    say(f'| {n} | ' + ' | '.join(row) + ' |')

text = '\n'.join(out) + '\n'
open(os.path.join(R, NAME + ('' if TS == (0, 1, 2, 3) else '_t' + ''.join(map(str, TS))) + ('' if GATE == 0.85 else f'_gate{GATE}') + '.md'), 'w').write(text)
print(text)

# ---- figure: circuit size against the peak learning rate over the cosine grid, one panel per task
if TS == (0, 1, 2, 3) and GATE == 0.85:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullFormatter

    BLUE, ORANGE, GREY, INK = '#2a78d6', '#eb6834', '#8c8c8c', '#1a1a1a'       # as in experiments/mechanism
    color = lambda lam: {0.1: BLUE, 1.0: ORANGE}.get(lam, GREY)
    TITLE = {'dn': 'dn: these → books', 'gender': 'gender: king → he', 'bracket': 'bracket: ( → )', 'capital': 'capital: France → Paris',
             'verb': 'verb: will → go', 'language': 'language: France → French', 'city': 'city: Paris → France',
             'continent': 'continent: France → Europe', 'capital4': 'capital4: four countries', 'SVA-PP': 'SVA-PP (experiment 3)', 'SVA-RC': 'SVA-RC (experiment 3)', 'greater-than': 'greater-than (experiment 3)'}
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 10, 'axes.titlelocation': 'left'})
    fig, ax = plt.subplots(2, 4, figsize=(13, 6.6), sharex=True, sharey=True)
    plain = FuncFormatter(lambda v, _: f'{v:g}')
    for a, (n, k) in zip(ax.flat, ALLT):
        for r in GRID:
            if k in r: a.scatter(r['lr'], r[k], s=12, color=color(r['lam']), alpha=0.35, linewidths=0)
        for lam in (0.1, 1.0):
            cs = [c for c in GRIDC if cells[c][0]['lam'] == lam and have(c, k)]
            a.plot([cells[c][0]['lr'] for c in cs], [gmean(have(c, k)) for c in cs], color=color(lam), lw=1.4, marker='o', ms=6, mec='white', mew=1, zorder=3)
        for c in GRIDC:
            if cells[c][0]['lam'] not in (0.1, 1.0) and have(c, k):
                a.scatter(cells[c][0]['lr'], gmean(have(c, k)), s=44, color=GREY, edgecolors='white', linewidths=1, zorder=3)
        rs = [r for r in GRID if k in r]
        if len(rs) < 8: a.set_title(TITLE.get(n, n), pad=17); continue
        _, c, se = fit(np.log([r[k] for r in rs]), np.log([r['lr'] for r in rs]), np.log([r['lam'] for r in rs])); h = tq(len(rs) - 3) * se[1]
        a.set_title(TITLE.get(n, n), pad=17); a.text(0, 1.015, f'slope on ln η: {c[1]:+.2f} ({c[1] - h:+.2f} to {c[1] + h:+.2f})', transform=a.transAxes, ha='left', va='bottom', fontsize=8, color='#555555')
        a.set_xscale('log'); a.set_yscale('log'); a.grid(True, which='major', color='#e6e6e6', lw=0.6)
        a.set_xticks([3e-4, 6e-4, 1.2e-3, 2.4e-3, 4.8e-3]); a.set_xticklabels(['3e-4', '6e-4', '1.2e-3', '2.4e-3', '4.8e-3'], fontsize=8); a.xaxis.set_minor_formatter(NullFormatter())
        a.set_yticks([3, 10, 30, 100, 300, 1000, 3000]); a.yaxis.set_major_formatter(plain); a.yaxis.set_minor_formatter(NullFormatter())
    for a in ax[1]: a.set_xlabel('peak learning rate η')
    for a in ax[:, 0]: a.set_ylabel('k50 (neurons)')
    handle = lambda **kw: Line2D([], [], **kw)
    ax[0, 0].legend(handles=[handle(marker='o', color=BLUE, label='λ = 0.1'), handle(marker='o', color=ORANGE, label='λ = 1'),
                             handle(marker='o', ls='', color=GREY, label='λ = 0.5 or 2')], frameon=False, fontsize=8, loc='lower left')
    fig.suptitle('Circuit size at the end of training against the peak learning rate (cosine grid; small dots are runs, large ones cell means)', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    FIG = os.path.join(HERE, 'figures'); os.makedirs(FIG, exist_ok=True)
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, f'{NAME}.{ext}'), dpi=150, metadata={'CreationDate': None} if ext == 'pdf' else None)
