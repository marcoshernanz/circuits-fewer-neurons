# How much do the results on the tasks of this folder depend on the 0.5 threshold of k50?
# k50 is the smallest k where min(necessity, sufficiency) reaches 0.5. If the neurons at the source position can never
# account for much more than half of the answer, that threshold sits under the ceiling of the curve and k50 explodes
# without the circuit having changed much. This script reports, from the stored curves (results/RUN.json):
#   ceiling  the largest min(necessity, sufficiency) on the curve (k up to 16,384 of the 24,576 neurons)
#   k30..k60 the smallest k (log-interpolated) where the curve reaches 0.3, 0.4, 0.5, 0.6
#   k_half   the smallest k where the curve reaches half of its own ceiling (the measure used for greater-than since
#            experiment 3, for the same reason)
#   k_cap    the same with the ceiling counted as at most 1: the threshold is 0.5 where the ceiling is 1 or more (k50),
#            and half of the ceiling below that
#   m256     min(necessity, sufficiency) with the 256 highest-ranked neurons: a measure with no threshold
# Per run: mean over template seeds 0-3 (geometric for the k's); a k that is not reached on a template seed leaves the
# run out of that column. Gate as in analyze.py (accuracy of at least 0.85 on every template seed).
# The last section gives the ceilings of the neurons at the last position, where those were scored (POSNS=last).
# Usage (repo root): python experiments/tasks/robust.py      Writes results/robust.md; with EDGE=1 the five later runs are in and it writes results/robust_edge.md.
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.join(HERE, '..', 'mechanism'))
from efflr_runs import FINAL, gmean, runs, cells, fit, welch, tq      # noqa: E402

R, GATE = os.path.join(HERE, 'results'), 0.85
TASKS = ('dn', 'gender', 'bracket', 'verb', 'capital', 'language', 'city', 'capital4', 'continent')
FACTS = ('capital', 'language', 'city', 'capital4')
THR = (0.3, 0.4, 0.5, 0.6)
KS = tuple(f'k{int(100 * t)}' for t in THR) + ('k_half', 'k_cap')
STEPS = (500, 1000, 1500, 2000, 3000, 4000, FINAL)
out = []
say = lambda s='': out.append(s)
head = lambda first, cols: (say('| ' + ' | '.join((first,) + tuple(cols)) + ' |'), say('|---|' + '---|' * len(cols)))
fmt = lambda v: f'{v:,.0f}' if v >= 100 else f'{v:.0f}'


def k_at(curve, th):
    """Smallest k (log-interpolated) where min(nec, suf) reaches th; None if the curve never does."""
    prev = None
    for k, v in sorted((int(k), min(v)) for k, v in curve.items()):
        if v >= th:
            if prev is None: return float(k)
            k0, v0 = prev; t = (th - v0) / (v - v0 + 1e-9)
            return 2 ** (math.log2(k0) + t * (math.log2(k) - math.log2(k0)))
        prev = (k, v)
    return None


def measures(vs):
    """The measures of one run on one task at one checkpoint, from the entries of its template seeds."""
    cs = [v['curve'] for v in vs]; top = [max(min(p) for p in c.values()) for c in cs]
    ks = {f'k{int(100 * t)}': [k_at(c, t) for c in cs] for t in THR}
    ks['k_half'] = [k_at(c, tp / 2) for c, tp in zip(cs, top)]
    ks['k_cap'] = [k_at(c, min(tp, 1) / 2) for c, tp in zip(cs, top)]
    m = {a: (gmean(b) if all(b) else None) for a, b in ks.items()}
    m.update(ceiling=float(np.mean(top)), gap=float(np.mean([v['gap'] for v in vs])), m256=float(np.mean([min(c['256']) for c in cs])))
    return m


ok = lambda vs: all(vs) and min(min(v['acc'], v['acc_s']) for v in vs) >= GATE        # a curve that stays below 0.5 has no k50 but has the other measures
RS = list(runs.values())
for r in RS:
    p = os.path.join(R, r['name'] + '.json'); d = json.load(open(p)) if os.path.exists(p) else {}
    r['m'], r['ms'] = {}, {}
    fin = d.get(f"{r['name']}/ckpt/step{FINAL}", {})
    for t in TASKS:
        vs = [fin.get(f'{t}/t{s}/src') for s in range(4)]
        if ok(vs): r['m'][t] = measures(vs)
        for s in STEPS:                                                # through training: template seed 0 only
            vs = [d.get(f"{r['name']}/ckpt/step{s}", {}).get(f'{t}/t0/src')]
            if ok(vs): r['ms'][t, s] = measures(vs)

GRID = [r for r in RS if r['kind'] == 'grid']
GRIDC = sorted((c for c in cells if cells[c][0]['kind'] == 'grid'), key=lambda c: (cells[c][0]['lam'], cells[c][0]['lr']))


def slope(t, key, logy=True, rs=GRID):
    q = [r for r in rs if t in r['m'] and r['m'][t][key] is not None]
    if len(q) < 8: return '—'
    y = np.array([r['m'][t][key] for r in q]); y = np.log(y) if logy else y
    _, c, se = fit(y, np.log([r['lr'] for r in q]), np.log([r['lam'] for r in q])); h = tq(len(q) - 3) * se[1]
    f = '{:+.2f} ({:+.2f} to {:+.2f}; {})' if logy else '{:+.3f} ({:+.3f} to {:+.3f}; {})'
    return f.format(c[1], c[1] - h, c[1] + h, len(q))


say('# The 0.5 threshold and the ceiling of the curves')
say()
say(f'{len(RS)} runs, final checkpoint, four template seeds; written by `robust.py`. "Ceiling": the largest min(necessity, sufficiency) on a curve, '
    'with up to 16,384 neurons at the source position. k30 to k60: the smallest k where the curve reaches that threshold (k50 is the measure of this folder). '
    'k_half: the smallest k where it reaches half of its own ceiling. k_cap: the same with the ceiling counted as at most 1. m256: min(necessity, sufficiency) with the first 256 neurons.')
say()
say('## 1. Ceilings')
say()
head('task', ('runs', 'median', 'lowest', 'highest', 'runs with a ceiling below 0.8', 'slope of the ceiling on ln η (grid, with ln λ)'))
for t in TASKS:
    c = [r['m'][t]['ceiling'] for r in RS if t in r['m']]
    say(f'| {t} | {len(c)} | {np.median(c):.2f} | {min(c):.2f} | {max(c):.2f} | {sum(x < 0.8 for x in c)} | {slope(t, "ceiling", logy=False)} |')
say()
say('Mean ceiling by cell of the cosine grid:')
say()
head('cell', ('runs', 'final loss') + TASKS)
for c in GRIDC:
    say(f'| {c} | {len(cells[c])} | {np.mean([r["loss"] for r in cells[c]]):.3f} | ' +
        ' | '.join(f'{np.mean([r["m"][t]["ceiling"] for r in cells[c] if t in r["m"]]):.2f}' if any(t in r['m'] for r in cells[c]) else '—' for t in TASKS) + ' |')

say()
say('## 2. The slope on the learning rate, by measure')
say()
say('Slope of ln k on ln η over the grid runs, with ln λ (95% interval; runs). For m256 the slope is of the value itself, and a positive slope means a more concentrated circuit.')
say()
head('task', KS + ('m256',))
for t in TASKS:
    say(f'| {t} | ' + ' | '.join(slope(t, k) for k in KS) + f' | {slope(t, "m256", logy=False)} |')

say()
say('## 3. The fact tasks by cell')
say()
for t in FACTS:
    say(f'`{t}`:')
    say()
    head('cell', ('runs', 'ceiling', 'logit gap', 'k30', 'k50', 'k_half', 'k_cap', 'm256'))
    for c in GRIDC:
        ms = [r['m'][t] for r in cells[c] if t in r['m']]
        if not ms: continue
        g = lambda k: (fmt(gmean([m[k] for m in ms if m[k]])) + ('' if all(m[k] for m in ms) else f' ({sum(1 for m in ms if m[k])})')) if any(m[k] for m in ms) else '—'
        a = lambda k: f'{np.mean([m[k] for m in ms]):.2f}'
        say(f'| {c} | {len(ms)} | {a("ceiling")} | {a("gap")} | {g("k30")} | {g("k50")} | {g("k_half")} | {g("k_cap")} | {a("m256")} |')
    say()

say('## 4. The comparisons of `analyze.py` with k_half')
say()
say('Ratios of k_half (Welch on logs, 95% interval). Same loss: λ = 1, η = 1.2e-3 over λ = 0.1, η = 4.8e-3 (below 1: the cell with the higher learning rate has the larger circuit). '
    'Weight decay: λ = 0.1 over λ = 1 at η = 6e-4. Learning rate: η = 6e-4 over η = 4.8e-3 at λ = 0.1 (above 1: smaller at the higher learning rate).')
say()
cell = lambda lam, lr: cells[f'lambda {lam}, eta {lr}']
kh = lambda c, t, key='k_half': [r['m'][t][key] for r in c if t in r['m'] and r['m'][t][key]]
rt = lambda a, b: '{:.2f}× ({:.2f}–{:.2f})'.format(*welch(a, b)[:3]) if min(len(a), len(b)) > 1 else '—'
head('task', ('same loss, k50', 'same loss, k_half', 'same loss, k_cap', 'weight decay at η = 6e-4, k_half', 'η = 6e-4 over 4.8e-3 at λ = 0.1, k50', 'the same, k_half', 'the same, k_cap'))
for t in TASKS:
    say(f'| {t} | {rt(kh(cell(1, "1.2e-3"), t, "k50"), kh(cell(0.1, "4.8e-3"), t, "k50"))} | {rt(kh(cell(1, "1.2e-3"), t), kh(cell(0.1, "4.8e-3"), t))} | {rt(kh(cell(1, "1.2e-3"), t, "k_cap"), kh(cell(0.1, "4.8e-3"), t, "k_cap"))} | '
        f'{rt(kh(cell(0.1, "6e-4"), t), kh(cell(1, "6e-4"), t))} | {rt(kh(cell(0.1, "6e-4"), t, "k50"), kh(cell(0.1, "4.8e-3"), t, "k50"))} | {rt(kh(cell(0.1, "6e-4"), t), kh(cell(0.1, "4.8e-3"), t))} | {rt(kh(cell(0.1, "6e-4"), t, "k_cap"), kh(cell(0.1, "4.8e-3"), t, "k_cap"))} |')

say()
n5 = sum(1 for r in RS if any(s != FINAL for _, s in r['ms']))
say(f'## 5. Through training (template seed 0, the {n5} runs with earlier checkpoints)')
say()
say('Per cell and step, mean over the runs that pass the gate: the ceiling, the logit gap between the right and the wrong answer, k50, k_half and k_cap (geometric means).')
say()
C4 = (('λ = 0.1, η = 6e-4', cell(0.1, '6e-4')), ('λ = 0.1, η = 4.8e-3', cell(0.1, '4.8e-3')), ('λ = 0.1, η = 9.6e-3', cells.get('lambda 0.1, eta 9.6e-3', [])),
      ('λ = 1, η = 6e-4', cell(1, '6e-4')), ('λ = 1, η = 1.2e-3', cell(1, '1.2e-3')), ('λ = 1, η = 2.4e-3', cell(1, '2.4e-3')))
for t in ('capital', 'language', 'city', 'capital4', 'dn', 'gender', 'bracket'):
    say(f'`{t}`:')
    say()
    head('cell', ('measure',) + tuple(f'step {s}' for s in STEPS))
    for name, c in C4:
        rs = [r for r in c if (t, 1000) in r['ms']]                      # the runs whose earlier checkpoints were scored
        if not rs: continue
        for key, f in (('ceiling', lambda v: f'{np.mean(v):.2f}'), ('gap', lambda v: f'{np.mean(v):.1f}'), ('k50', lambda v: fmt(gmean(v))), ('k_half', lambda v: fmt(gmean(v))), ('k_cap', lambda v: fmt(gmean(v)))):
            row = []
            for s in STEPS:
                v = [r['ms'][t, s][key] for r in rs if (t, s) in r['ms'] and r['ms'][t, s][key] is not None]
                row.append(f(v) if v else '—')
            say(f'| {name} ({len(rs)}) | {key} | ' + ' | '.join(row) + ' |')
    say()

say('## 6. The neurons at the last position (template seed 0)')
say()
say('The same curves for the neurons at the last token of the prompt (`POSNS=last`). Mean over the runs of a cell: the ceiling at the source and at the last position, '
    'and the share of the answer in the first 256 neurons at the last position.')
say()
LT = ('capital', 'language', 'city', 'dn', 'gender')
head('cell', ('runs',) + tuple(f'{t}: source / last / first 256 at last' for t in LT))
for c in GRIDC:
    rows = {t: [] for t in LT}
    for r in cells[c]:
        fin = json.load(open(os.path.join(R, r['name'] + '.json'))).get(f"{r['name']}/ckpt/step{FINAL}", {})
        for t in LT:
            a, b = fin.get(f'{t}/t0/src'), fin.get(f'{t}/t0/last')
            if a and b: rows[t].append((max(min(p) for p in a['curve'].values()), max(min(p) for p in b['curve'].values()), min(b['curve']['256'])))
    if not rows[LT[0]]: continue
    say(f'| {c} | {len(rows[LT[0]])} | ' + ' | '.join('{:.2f} / {:.2f} / {:.2f}'.format(*np.mean(rows[t], axis=0)) for t in LT) + ' |')

text = '\n'.join(out) + '\n'
open(os.path.join(R, 'robust_edge.md' if os.environ.get('EDGE') == '1' else 'robust.md'), 'w').write(text)
print(text)
