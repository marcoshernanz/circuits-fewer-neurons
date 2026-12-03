# Does a circuit shrink by dropping neurons, or is it replaced? For each run and task, the final circuit (the first
# ceil(k50) neurons of the ranking at step 4768, template seed 0) is compared with the circuit at each earlier checkpoint:
#   inside  the share of the final circuit that is in the earlier circuit
#   kept    the share of the earlier circuit that is in the final circuit (the one to read where the circuit grows:
#           "inside" cannot exceed the earlier size over the final size)
#   listed  the share of the final circuit that is in the earlier ranking at all (its stored length: 1024 neurons)
#   chance  the size of the earlier circuit over the number of neurons (what "inside" would be for unrelated circuits)
# A checkpoint counts where the task's accuracy is at least GATE (0.9 for SVA, as in the mechanism experiment; 0.85 for
# the tasks of this folder) and k50 is defined; a circuit longer than the stored ranking is cut to it.
# SVA-PP and SVA-RC come from the runs' own score files (24 checkpoints, all 57 runs); the tasks of this folder from
# results/RUN.json, where earlier checkpoints were scored. Output: results/subset.md.
# Two more tables at the end: k50 of the lower-learning-rate cell over the higher one at each step (the cells of part C),
# and the noise of the measure: how much of a final circuit is in the final circuit of the same run on other prompts.
import json, math, os, sys, warnings
import numpy as np

warnings.simplefilter('ignore', RuntimeWarning)             # a step where no run of a cell passes the gate: an empty cell in the table

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.join(HERE, '..', 'mechanism'))
from efflr_runs import runs, load, FINAL                                           # noqa: E402

STEPS = [500, 1000, 1500, 2000, 3000, 4000, 4768]
NEURONS = 12 * 2048


def sva(r, f):
    d = load(os.path.join(r['dir'], f))
    if r['kind'] == 'switch':                                                      # before the branch: the parent's
        for s, v in load(os.path.join(os.path.dirname(r['dir']), '..', '..', 'seeds', 'results', r['parent'], f)).items():
            if s <= r['at']: d.setdefault(s, v)
    return {s: v for s, v in d.items() if v.get('acc', 0) >= 0.9}


def own(name, task):
    p = os.path.join(HERE, 'results', name + '.json')
    d = {int(k.rsplit('step', 1)[1]): v.get(f'{task}/t0/src') for k, v in (json.load(open(p)) if os.path.exists(p) else {}).items()}
    return {s: v for s, v in d.items() if v and min(v['acc'], v['acc_s']) >= 0.85}


def circuit(v):
    return set(v['top'][:int(math.ceil(v['k50']))]) if v and v.get('k50') and v['k50'] == v['k50'] else None


lines = ['# Is the final circuit inside the earlier ones?', '',
         'Per cell: mean over runs (geometric for k50). "inside": the share of the final circuit that is in the circuit of that',
         'step; "kept": the share of that step\'s circuit that is in the final one; "listed": the share of the final circuit that',
         'is in that step\'s ranking of 1,024 neurons; "chance": what "inside" would be for an unrelated circuit of the earlier',
         'size. A circuit longer than the stored ranking is cut to it. Written by `subset.py`.', '']
TASKS = [('SVA-PP', lambda n, r: sva(r, 'sva_pp.json')), ('SVA-RC', lambda n, r: sva(r, 'sva_rc.json'))]
OWN = os.environ.get('TASKS', 'dn,gender,bracket,verb,capital,language,city,continent,capital4').split(',')
TASKS += [(t, (lambda t: lambda n, r: own(n, t))(t)) for t in OWN]
summary, kcell = [], {}
for task, get in TASKS:
    cells = {}
    for name, r in sorted(runs.items()):
        d = get(name, r); CT = circuit(d.get(FINAL))
        if not CT: continue
        row = []
        for s in STEPS:
            C = circuit(d.get(s))
            row.append((d[s]['k50'], len(CT & C) / len(CT), len(CT & set(d[s]['top'])) / len(CT), min(len(C) / NEURONS, 1), len(CT & C) / len(C)) if C else (np.nan,) * 5)
        if sum(x[0] == x[0] for x in row) >= 4: cells.setdefault((r['kind'] != 'grid', r['lam'], r['lr'], r['cell']), []).append(row)
    if not cells: continue
    lines += [f'## {task}', '', '| cell | runs | | ' + ' | '.join(str(s) for s in STEPS) + ' |', '|---|---|---|' + '---|' * len(STEPS)]
    for key, rows in sorted(cells.items()):
        a = np.array(rows, dtype=float)
        k, ins, lst, ch, kept = np.exp(np.nanmean(np.log(a[:, :, 0]), 0)), np.nanmean(a[:, :, 1], 0), np.nanmean(a[:, :, 2], 0), np.nanmean(a[:, :, 3], 0), np.nanmean(a[:, :, 4], 0)
        f = lambda xs, fmt: ' | '.join('' if x != x else fmt % x for x in xs)
        lines += [f'| {key[3]} | {len(rows)} | k50 | {f(k, "%.0f")} |', f'| | | inside | {f(ins, "%.2f")} |', f'| | | kept | {f(kept, "%.2f")} |',
                  f'| | | listed | {f(lst, "%.2f")} |', f'| | | chance | {f(ch, "%.3f")} |']
        kcell[task, key[3]] = k
        if not key[0]: summary.append((task, key[3], len(rows), k[1], k[-1], ins[1], kept[1], ch[1]))
    lines.append('')
lines += ['## At step 1000 (grid cells)', '', '| task | cell | runs | k50 at 1000 | k50 at the end | final circuit inside the one at 1000 | circuit at 1000 kept to the end | chance |', '|---|---|---|---|---|---|---|---|']
lines += ['| %s | %s | %d | %.0f | %.0f | %.2f | %.2f | %.3f |' % s for s in summary if s[3] == s[3]]
# When does the learning rate show? k50 of the cell with the lower learning rate over k50 of the one with the higher.
lines += ['', '## Lower learning rate over higher, by step', '',
          'k50 of the first cell over k50 of the second (the cells of part C). Above 1: the higher learning rate has the smaller circuit.', '',
          '| task | cells | ' + ' | '.join(str(s) for s in STEPS) + ' |', '|---|---|' + '---|' * len(STEPS)]
for task, _ in TASKS:
    for lam, lo, hi in (('0.1', '6e-4', '4.8e-3'), ('1', '6e-4', '1.2e-3')):
        a, b = kcell.get((task, f'lambda {lam}, eta {lo}')), kcell.get((task, f'lambda {lam}, eta {hi}'))
        if a is not None and b is not None:
            lines.append(f'| {task} | lambda {lam}: eta {lo} over {hi} | ' + ' | '.join('' if x != x else '%.2f' % x for x in a / b) + ' |')

# The noise of the measure: the same checkpoint (the final one) on another set of prompts (template seeds 1-3).
lines += ['', '## The same checkpoint, other prompts', '',
          'The share of the final circuit of template seed 0 that is in the final circuit of template seeds 1, 2 and 3 of the same',
          'run: what "inside" is when nothing but the prompts changes. Mean over runs and seeds; the range is over cells.', '',
          '| task | runs | mean | lowest cell | highest cell |', '|---|---|---|---|---|']
for task in OWN:
    cells = {}
    for name, r in sorted(runs.items()):
        p = os.path.join(HERE, 'results', name + '.json')
        d = (json.load(open(p)) if os.path.exists(p) else {}).get(f'{name}/ckpt/step{FINAL}', {})
        ok = lambda v: v and min(v['acc'], v['acc_s']) >= 0.85
        c0 = circuit(d.get(f'{task}/t0/src')) if ok(d.get(f'{task}/t0/src')) else None
        o = [len(c0 & c) / len(c0) for c in (circuit(d.get(f'{task}/t{s}/src')) for s in (1, 2, 3) if ok(d.get(f'{task}/t{s}/src'))) if c] if c0 else []
        if o: cells.setdefault(r['cell'], []).append(np.mean(o))
    if cells:
        m = [np.mean(v) for v in cells.values()]
        lines.append('| %s | %d | %.2f | %.2f | %.2f |' % (task, sum(len(v) for v in cells.values()), np.mean(sum(cells.values(), [])), min(m), max(m)))
open(os.path.join(HERE, 'results', 'subset.md'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
