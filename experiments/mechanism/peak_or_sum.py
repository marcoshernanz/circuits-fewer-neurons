# Post hoc, on stored scores: do the rule circuits follow the peak learning rate or the learning rate summed over steps?
# 1. The warmup-stable-decay runs against the cosine runs of the same seed and peak (eta = 6e-4): the summed learning rate
#    differs by 1.57x, the peak not at all.
# 2. Through training (the 72 earlier checkpoints of experiments/tasks/, template seed 0, and the finals): ln k on
#    ln(peak eta) and ln(summed eta / peak eta), the second being time at a fixed peak.
# 3. SVA-PP and greater-than through training at the three model sizes (instance scores, template seed 0).
# Writes results/peak_or_sum.md. Run from the repo root: python experiments/mechanism/peak_or_sum.py
import glob, json, math, os, re, sys
import numpy as np
os.environ['EDGE'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = sys.argv[:1]; sys.path.insert(0, HERE)
from efflr_runs import runs, load, k_half, gmean, fit, tq      # noqa: E402
T = os.path.join(HERE, '..', 'tasks', 'results')
out = ['# Peak or summed learning rate (post hoc, stored scores)', '']


def summed(r, step):
    """Learning rate summed over the steps up to `step`, from the run's log."""
    L = {}
    for line in open(f"{r['dir']}/log.jsonl"):
        d = json.loads(line)
        if 'lr' in d: L[d['step']] = d['lr']
    s = sorted(L)
    return sum(L[a] * (b - a) for a, b in zip(s, s[1:] + [s[-1] + 10]) if a <= step)


def rule(name, step, seeds=(0, 1, 2, 3)):
    """{task: k50} for dn, gender and bracket (geometric mean over template seeds), None if a task fails the gate."""
    f = f'{T}/{name}.json'
    td = json.load(open(f)).get(f'{name}/ckpt/step{step}', {}) if os.path.exists(f) else {}
    k = {}
    for t in ('dn', 'gender', 'bracket'):
        v = [td.get(f'{t}/t{s}/src') for s in seeds]
        if not all(v) or any(min(x['acc'], x['acc_s']) < 0.85 or x['k50'] != x['k50'] for x in v): return None
        k[t] = gmean([x['k50'] for x in v])
    return k


def gt(d, step, files=('gt', 'gt_t1', 'gt_t2', 'gt_t3')):
    vs = [load(f'{d}/{f}.json').get(step) for f in files]
    return gmean([k_half(v['curve']) for v in vs]) if all(vs) else None


out += ['## 1. Held learning rate against cosine, same peak (eta = 6e-4), final checkpoint', '',
        'Ratio cosine / held of the same seed (seeds 1-3; 95% interval, t on the logs). The held runs have 1.57x the summed',
        'learning rate; a slope of -1 on the summed learning rate would give 1.57x.', '',
        '| lambda | dn | gender | bracket | greater-than | the three without greater-than | all four |', '|---|---|---|---|---|---|---|']
for lam in (0.1, 1.0):
    lr = {k: [] for k in ('dn', 'gender', 'bracket', 'gt', 'r3', 'idx')}
    for s in (1, 2, 3):
        a, b = runs[f's{s}_wd{lam}'], runs[f's{s}_wd{lam}_wsd']
        ka, kb = rule(a['name'], 4768), rule(b['name'], 4768); ka['gt'], kb['gt'] = gt(a['dir'], 4768), gt(b['dir'], 4768)
        for t in ('dn', 'gender', 'bracket', 'gt'): lr[t].append(math.log(ka[t] / kb[t]))
        lr['r3'].append(np.mean([lr[t][-1] for t in ('dn', 'gender', 'bracket')])); lr['idx'].append(np.mean([lr[t][-1] for t in ('dn', 'gender', 'bracket', 'gt')]))
    cell = lambda v: (lambda m, h: f'{math.exp(m):.2f}x ({math.exp(m - h):.2f}-{math.exp(m + h):.2f})')(np.mean(v), tq(2) * np.std(v, ddof=1) / math.sqrt(3))
    out.append(f'| {lam:g} | ' + ' | '.join(cell(lr[k]) for k in ('dn', 'gender', 'bracket', 'gt', 'r3', 'idx')) + ' |')

rows = []
for name, r in runs.items():
    f = f'{T}/{name}.json'
    if r['kind'] != 'grid' or not os.path.exists(f): continue
    steps = sorted({int(re.search(r'step(\d+)', k).group(1)) for k in json.load(open(f))})
    for st in steps if len(steps) > 2 else []:
        k = rule(name, st, seeds=(0,)); g = gt(r['dir'], st, files=('gt',))
        if st >= 1000 and k and g: rows.append((r['lam'], r['lr'], st, summed(r, st), k['dn'], k['gender'], k['bracket'], g))
A = np.array(rows)
out += ['', f'## 2. Through training ({len(rows)} checkpoints from step 1000 on, {len({(x[0], x[1]) for x in rows})} cells, template seed 0)', '',
        'ln k = a + b ln(peak eta) + c ln(summed eta / peak eta) + d ln(lambda). If only the summed learning rate mattered, b = c.', '',
        '| task | R2 | b (peak) | c (time at that peak) | d |', '|---|---|---|---|---|']
ys = dict(dn=np.log(A[:, 4]), gender=np.log(A[:, 5]), bracket=np.log(A[:, 6]), **{'greater-than': np.log(A[:, 7])})
ys['dn, gender, bracket'] = (ys['dn'] + ys['gender'] + ys['bracket']) / 3
for t, y in ys.items():
    r2, b, se = fit(y, np.log(A[:, 1]), np.log(A[:, 3] / A[:, 1]), np.log(A[:, 0]))
    out.append(f'| {t} | {r2:.2f} | ' + ' | '.join(f'{b[i]:+.2f} ± {se[i]:.2f}' for i in (1, 2, 3)) + ' |')
cells = {}
for x in rows: cells.setdefault((x[0], x[1]), {}).setdefault(int(x[2]), []).append(np.mean(np.log(x[4:7])))
out += ['', 'Geometric mean of dn, gender and bracket by cell and step:', '', '| lambda, eta | ' + ' | '.join(map(str, (1000, 1500, 2000, 3000, 4000, 4768))) + ' |', '|---|' + '---|' * 6]
for c in sorted(cells): out.append(f'| {c[0]:g}, {c[1]:g} | ' + ' | '.join(f'{math.exp(np.mean(cells[c][s])):.0f}' if s in cells[c] else '' for s in (1000, 1500, 2000, 3000, 4000, 4768)) + ' |')

out += ['', '## 3. SVA-PP and greater-than through training, lambda = 0.1, seeds 1-2 (template seed 0)', '',
        '| model | eta | task | ' + ' | '.join(map(str, (1000, 1500, 2000, 3000, 4000, 4768))) + ' |', '|---|---|---|' + '---|' * 6]
for label, pats in (('90M', ['../small/results/d576_s*']), ('153M', ['../seeds/results/s[12]_wd0.1', 'results/s[12]_wd0.1_lr[24].[48]e-3', '../edge/results/s[12]_wd0.1_lr9.6e-3']),
                    ('371M', ['../size/results/d1152_s*'])):
    c = {}
    for d in sorted(sum((glob.glob(os.path.join(HERE, p)) for p in pats), [])):
        m = re.search(r'lr([\d.e-]+)$', d); lr = float(m[1]) if m else 6e-4
        if lr == 9.6e-3 and label == '371M': continue
        pp, g = load(f'{d}/sva_pp.json'), load(f'{d}/gt.json')
        for s in (1000, 1500, 2000, 3000, 4000, 4768):
            if s in pp and pp[s].get('acc', 0) >= 0.9 and pp[s].get('k50') == pp[s].get('k50'): c.setdefault((lr, 'SVA-PP'), {}).setdefault(s, []).append(pp[s]['k50'])
            if s in g: c.setdefault((lr, 'greater-than'), {}).setdefault(s, []).append(k_half(g[s]['curve']))
    for key in sorted(c, key=lambda k: (k[1], k[0])):
        out.append(f'| {label} | {key[0]:g} | {key[1]} | ' + ' | '.join(f'{gmean(c[key][s]):.0f}' if s in c[key] else '' for s in (1000, 1500, 2000, 3000, 4000, 4768)) + ' |')
open(os.path.join(HERE, 'results', 'peak_or_sum.md'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
