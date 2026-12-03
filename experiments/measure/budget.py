# What a fixed number of neurons controls, how alike the neuron sets of two template seeds are, and how much two
# rules share. From the stored scores of experiments/tasks/results (153M, lambda = 0.1, final checkpoints, four template
# seeds); no model is run. Writes results/budget.md. Usage (repo root): python experiments/measure/budget.py
import collections, glob, itertools, json, math, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RULES, KS = ('dn', 'gender', 'bracket'), (4, 16, 64, 256)
runs = collections.defaultdict(list)
for f in glob.glob(os.path.join(HERE, '..', 'tasks', 'results', 's*_wd0.1*.json')):
    m = re.fullmatch(r's\d+_wd0\.1(?:_lr([\d.e-]+))?', os.path.basename(f)[:-5])
    if not m: continue
    d = json.load(open(f)); final = [k for k in d if k.endswith('step4768')]
    if final: runs[float(m.group(1) or 6e-4)].append(d[final[0]])
out = ['# What a fixed number of neurons controls (153M, λ = 0.1)', '',
       'The smaller of necessity and sufficiency with the first k attribution-ranked neurons patched; mean over runs and four template seeds.', '',
       '| η | runs | ' + ' | '.join(f'`{t}`, k = {k}' for t in RULES for k in KS) + ' |', '|---|---|' + '---|' * (len(RULES) * len(KS))]
rest = ['', '## The neuron sets', '', 'The first n neurons of a unit, n its k50 rounded. Same rule, two template seeds: intersection over union. Two rules, same template seed: the share of the smaller set that is in both.', '',
        '| η | ' + ' | '.join(f'`{t}`, two template seeds' for t in RULES) + ' | two rules |', '|---|---|---|---|---|']
for lr in sorted(runs):
    cells, jac, shared = [], [], []
    for t in RULES:
        us = [[v[k] for k in sorted(v) if k.startswith(t + '/t') and k.endswith('/src')] for v in runs[lr]]
        cells += [f'{np.mean([min(u["curve"][str(k)]) for r in us for u in r if str(k) in u["curve"]]):.2f}' for k in KS]
        sets = [[set(u['top'][:max(1, round(u['k50']))]) for u in r] for r in us]
        jac.append(f'{np.mean([len(a & b) / len(a | b) for r in sets for a, b in itertools.combinations(r, 2)]):.2f}')
    for v in runs[lr]:
        for s in range(4):
            ss = [set(v[f'{t}/t{s}/src']['top'][:max(1, round(v[f'{t}/t{s}/src']['k50']))]) for t in RULES if f'{t}/t{s}/src' in v]
            shared += [len(a & b) / min(len(a), len(b)) for a, b in itertools.combinations(ss, 2)]
    out.append(f'| {lr:g} | {len(runs[lr])} | ' + ' | '.join(cells) + ' |')
    rest.append(f'| {lr:g} | ' + ' | '.join(jac) + f' | {np.mean(shared):.3f} |')
open(os.path.join(HERE, 'results', 'budget.md'), 'w').write('\n'.join(out + rest) + '\n'); print('\n'.join(out + rest))
