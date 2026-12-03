# What the neuron count measures: the rules of README.md.
# Reads results/NAME.json (score.py: the measures of experiments/tasks/task_k50.py on the final checkpoints of the runs at
# lambda = 0.1 and on the public grid at weight decay 0 and 0.1) and, for the last section, the stored scores of the same
# runs on four template seeds. Writes results/measure.md.
# Usage (repo root): python experiments/measure/analyze.py [RESULTS_DIR]
import functools, json, math, os, re, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
R, GATE, RULES, SIZES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results'), 0.85, ('dn', 'gender', 'bracket'), ('90M', '153M', '371M')
STORED = {'153M': '../tasks/results', '371M': '../size/results/tasks', '90M': '../small/results/tasks'}
gmean = lambda xs: math.exp(np.mean(np.log(xs)))
fmt = lambda v: '—' if v is None else f'{v:,.0f}' if v >= 100 else f'{v:.0f}' if v >= 10 else f'{v:.1f}'
out = []
say = lambda s='': out.append(s)
head = lambda *cols: (say('| ' + ' | '.join(cols) + ' |'), say('|---|' + '---|' * (len(cols) - 1)))
lines = lambda f: [l.split() for l in open(os.path.join(HERE, f)) if l.strip() and not l.startswith('#')]


@functools.lru_cache(None)
def tq(df, q=0.975):
    """Student-t quantile, from the density integrated over the angle a, with t = sqrt(df) tan(a): no tail is cut off."""
    a = (np.arange(2000000) + 0.5) * (math.pi / 4000000); cdf = np.cumsum(np.cos(a) ** (df - 1))
    return float(math.sqrt(df) * math.tan(a[np.searchsorted(0.5 + 0.5 * cdf / cdf[-1], q)]))


def read(path, spec, tasks, seeds):
    """{task: [unit of each template seed]} for the tasks that pass the gate on every seed; {} if the file is missing."""
    d = json.load(open(path)).get(spec, {}) if os.path.exists(path) else {}
    us = {t: [d.get(f'{t}/t{s}/src') for s in seeds] for t in tasks}
    return {t: v for t, v in us.items() if all(v) and min(min(u['acc'], u['acc_s']) for u in v) >= GATE}


MEAS = dict(attr=lambda u: u['k50'], exact=lambda u: u['exact']['k50'], mask=lambda u: u['mask']['k50'],
            best=lambda u: min(u['k50'], u['exact']['k50'], u['mask']['k50']), d50=lambda u: u['dirs']['d50'], L50=lambda u: u['dirs']['L50'])


def fill(r, us):
    """Put a run's value of every measure on every task (geometric mean over template seeds), and the index over the rule tasks."""
    for m, f in MEAS.items():
        for t, v in us.items():
            try: ks = [f(u) for u in v]
            except KeyError: continue
            if all(k == k and k > 0 for k in ks): r[f'{m}/{t}'] = gmean(ks)
        if all(f'{m}/{t}' in r for t in RULES): r[m] = gmean([r[f'{m}/{t}'] for t in RULES])
    for t, v in us.items():
        if all('dirs' in u for u in v): r[f'one/{t}'] = float(np.mean([min(u['dirs']['one']) for u in v])); r[f'full/{t}'] = float(np.mean([min(u['dirs']['full']) for u in v]))
    return r


def slope(rs, k, by=None):
    """Slope of ln k on ln eta with its 95% interval (t) and the number of runs; None with fewer than four runs.
    With `by`, the fit has one intercept for each value of r[by] (the weight decays of the public grid)."""
    rs = [r for r in rs if k in r]
    if len(rs) < 4 or len({r['lr'] for r in rs}) < 2: return None
    gs = sorted({r[by] for r in rs}) if by else [None]
    X, y = np.array([[math.log(r['lr'])] + [float(not by or r[by] == g) for g in gs] for r in rs]), np.log([r[k] for r in rs])
    c = np.linalg.lstsq(X, y, rcond=None)[0]; df = len(y) - X.shape[1]
    res = y - X @ c; se = math.sqrt(res @ res / df * np.linalg.inv(X.T @ X)[0, 0]); h = tq(df) * se
    return float(c[0]), float(c[0] - h), float(c[0] + h), len(rs)


show = lambda s: '—' if s is None else f'{s[0]:+.2f} ({s[1]:+.2f} to {s[2]:+.2f}; {s[3]} runs)'
at = lambda rs, lr: [r for r in rs if r['lr'] == lr]
cell = lambda rs, lr, k: fmt(gmean([r[k] for r in at(rs, lr) if k in r])) if any(k in r for r in at(rs, lr)) else '—'

runs = {z: [] for z in SIZES}
for name, _, size, lr in lines('checkpoints.txt'):
    us = read(f'{R}/{name}.json', f'{name}/ckpt/step4768', RULES + ('capital',), (0, 1))
    if us: runs[size].append(fill(dict(name=name, lr=float(lr), seed=int(re.search(r's(\d)_', name)[1])), us))
public = []
for repo, kind, _, lr, wd, _ in lines('../public/models.txt'):
    us = read(f"{R}/{repo.replace('/', '__')}.json", repo, RULES, (0, 1)) if kind == 'grid' and float(wd) <= 0.1 else {}
    if us: public.append(fill(dict(name=repo, lr=float(lr), wd=float(wd)), us))
n = {z: len(runs[z]) for z in SIZES}
say('# What the neuron count measures\n')
say(f"Scored: {', '.join(f'{n[z]} runs at {z}' for z in SIZES)}, {len(public)} public models. Template seeds 0 and 1; a run's value on a task is "
    'the geometric mean over them, its index the geometric mean over `dn`, `gender` and `bracket`. Cells are geometric means over seeds.\n')

say('## 1. Neurons, by ranking (153M)\n')
ref = runs['153M']; lrs = sorted({r['lr'] for r in ref})
head('ranking', *[f'η = {lr:g}' for lr in lrs], 'slope of ln index on ln η')
for m in ('attr', 'exact', 'mask', 'best'): say(f"| `{m}` | " + ' | '.join(cell(ref, lr, m) for lr in lrs) + f' | {show(slope(ref, m))} |')
say()
head('task', 'ranking', *[f'η = {lr:g}' for lr in lrs], 'slope')
for t in RULES:
    for m in ('attr', 'exact', 'mask', 'best'): say(f"| `{t}` | `{m}` | " + ' | '.join(cell(ref, lr, f'{m}/{t}') for lr in lrs) + f" | {show(slope(ref, f'{m}/{t}'))} |")
say()
a, b = slope(ref, 'attr'), slope(ref, 'best')
if a and b:
    v = 'not the ranking' if (b[1] > 0 or b[2] < 0) and b[0] <= a[0] / 2 else 'the ranking' if b[1] <= 0 <= b[2] and b[0] > a[0] / 2 else 'unresolved'
    say(f'**Rule A: {v}.** b_attr = {show(a)}; b_best = {show(b)}; half of b_attr is {a[0] / 2:+.2f}.\n')
units = [(u, r) for r in ref for t in RULES for u in read(f"{R}/{r['name']}.json", f"{r['name']}/ckpt/step4768", (t,), (0, 1)).get(t, []) if 'exact' in u and 'mask' in u]
if units:
    rat = lambda f: gmean([f(u) / u['k50'] for u, _ in units if f(u) == f(u)])
    say(f"Over {len(units)} units: `exact` / `attr` = {rat(MEAS['exact']):.2f}, `mask` / `attr` = {rat(MEAS['mask']):.2f} (geometric means); "
        f"`exact` is the larger in {sum(u['exact']['k50'] > u['k50'] for u, _ in units)}, `mask` in {sum(u['mask']['k50'] > u['k50'] for u, _ in units)}. "
        f"By learning rate, `mask` / `attr`: " + ', '.join(f"{lr:g}: {gmean([u['mask']['k50'] / u['k50'] for u, r in units if r['lr'] == lr]):.2f}" for lr in lrs) + '. '
        f"The learned mask itself (logit above 0) has a median of {np.median([u['mask']['n'] for u, _ in units]):.0f} neurons and keeps "
        f"min(necessity, sufficiency) at a median of {np.median([min(u['mask']['at']) for u, _ in units]):.2f} on the measuring pairs.\n")

say('## 2. Directions\n')
for z in SIZES:
    rs = runs[z]; ls = sorted({r['lr'] for r in rs})
    if not rs: continue
    say(f'**{z}.**\n'); head('measure', *[f'η = {lr:g}' for lr in ls], 'slope of ln on ln η')
    for m, nm in (('attr', 'neurons (`attr`), index'), ('d50', 'directions (d50), index'), ('L50', 'layers (L50), index')):
        say(f'| {nm} | ' + ' | '.join(cell(rs, lr, m) for lr in ls) + f' | {show(slope(rs, m))} |')
    for t in RULES + ('capital',):
        for m, nm in (('attr', 'neurons'), ('d50', 'd50'), ('L50', 'L50')):
            say(f'| `{t}`: {nm} | ' + ' | '.join(cell(rs, lr, f'{m}/{t}') for lr in ls) + f" | {show(slope(rs, f'{m}/{t}'))} |")
        say(f'| `{t}`: one direction a layer / whole output | ' + ' | '.join(
            f"{np.mean([r[f'one/{t}'] for r in at(rs, lr) if f'one/{t}' in r]):.2f} / {np.mean([r[f'full/{t}'] for r in at(rs, lr) if f'full/{t}' in r]):.2f}"
            if any(f'one/{t}' in r for r in at(rs, lr)) else '—' for lr in ls) + ' | |')
    say()
d = slope(ref, 'd50')
if d:
    v = 'in directions too' if d[0] <= -0.25 and d[2] < 0 else 'neurons only' if d[1] > -0.25 else 'unresolved'
    say(f'**Rule B: {v}.** b_dir = {show(d)} at 153M; the threshold is −0.25.\n')

if public:
    say('## 3. The public grid at weight decay 0 and 0.1\n')
    ls = sorted({r['lr'] for r in public})
    head('weight decay', 'measure', *[f'η = {lr:g}' for lr in ls], 'slope')
    for wd in sorted({r['wd'] for r in public}):
        rs = [r for r in public if r['wd'] == wd]
        for m in ('attr', 'd50', 'L50'): say(f'| {wd:g} | {m} | ' + ' | '.join(cell(rs, lr, m) for lr in ls) + f' | {show(slope(rs, m))} |')
    for m in ('attr', 'd50', 'L50'): say(f'| both | {m} | ' + ' | '.join(cell(public, lr, m) for lr in ls) + f' | {show(slope(public, m, "wd"))} |')
    say()
    head('task', 'measure', *[f'η = {lr:g}' for lr in ls], 'slope')
    for t in RULES:
        for m in ('attr', 'd50', 'L50'): say(f'| `{t}` | {m} | ' + ' | '.join(cell(public, lr, f'{m}/{t}') for lr in ls) + f" | {show(slope(public, f'{m}/{t}', 'wd'))} |")
    say()

say('## 4. The recomputed counts against the stored ones\n')
pairs = []
for z in SIZES:
    for r in runs[z]:
        old = read(os.path.join(HERE, STORED[z], r['name'] + '.json'), f"{r['name']}/ckpt/step4768", RULES + ('capital',), (0, 1))
        new = read(f"{R}/{r['name']}.json", f"{r['name']}/ckpt/step4768", RULES + ('capital',), (0, 1))
        pairs += [u['k50'] / o['k50'] for t in old if t in new for u, o in zip(new[t], old[t]) if u['k50'] == u['k50'] and o['k50'] == o['k50']]
if pairs: say(f'`attr` here (GPU, bf16) over the stored k50 (Apple M4, float32), same pairs: geometric mean {gmean(pairs):.3f}, range {min(pairs):.3f}–{max(pairs):.3f}, {len(pairs)} units.\n')

say('## 5. From the stored scores (four template seeds)\n')
stored = {z: [] for z in SIZES}
for name, _, size, lr in lines('checkpoints.txt'):
    us = read(os.path.join(HERE, STORED[size], name + '.json'), f'{name}/ckpt/step4768', RULES, (0, 1, 2, 3))
    if not us: continue
    r = dict(name=name, lr=float(lr), units=us)
    for t, v in us.items():
        if all(u['k50'] == u['k50'] for u in v): r[t] = gmean([u['k50'] for u in v])
        area = [sum(1 - min(max(min(u['curve'][str(2 ** e)]), 0), 1) for e in range(13)) for u in v]      # octaves above the curve, k = 1 to 4,096
        r['area/' + t] = 2 ** float(np.mean(area))
    for k, ts in [('idx', RULES), ('area', RULES)] + [(f'no {t}', tuple(x for x in RULES if x != t)) for t in RULES]:
        pre = 'area/' if k == 'area' else ''
        if all(pre + t in r for t in ts): r[k] = gmean([r[pre + t] for t in ts])
    stored[size].append(r)


def boot(rs, f, draws=300):
    """95% interval of f(runs) from resampling runs."""
    g = np.random.default_rng(0); vs = [f([rs[i] for i in g.integers(len(rs), size=len(rs))]) for _ in range(draws)]
    return np.percentile([v for v in vs if v is not None and v == v], [2.5, 97.5])


def tobit(rs, t):
    """Slope of ln k50 on ln eta over the units of task t, a unit at k50 = 1 counted as 'one or less' (maximum likelihood)."""
    x = torch.tensor([math.log(r['lr']) for r in rs for u in r['units'][t]], dtype=torch.float64)
    y = torch.tensor([math.log(u['k50']) for r in rs for u in r['units'][t]], dtype=torch.float64); cen = y <= 0
    if len({v for v in x.tolist()}) < 2: return None
    p = torch.tensor([y.mean().item(), 0.0, math.log(y.std().item() + 0.1)], dtype=torch.float64, requires_grad=True); opt = torch.optim.LBFGS([p], max_iter=50, line_search_fn='strong_wolfe')
    N = torch.distributions.Normal(0, 1); xm = x.mean()

    def nll():
        opt.zero_grad(); z = (y - p[0] - p[1] * (x - xm)) / p[2].clamp(-4, 4).exp()
        l = -(torch.where(cen, N.cdf(z).clamp_min(1e-300).log(), N.log_prob(z) - p[2])).sum(); l.backward(); return l
    try: opt.step(nll)
    except ValueError: return None                          # the fit left the reals: no estimate from this sample
    return p[1].item()


head('measure', *SIZES)
rows = [('rule index, k50', 'idx'), ('rule index without a threshold (area above the curve)', 'area')] + [(f'`{t}`, k50', t) for t in RULES] + \
       [(f'`{t}`, area', 'area/' + t) for t in RULES] + [(f'index without `{t}`', f'no {t}') for t in RULES]
for nm, k in rows: say(f'| {nm} | ' + ' | '.join(show(slope(stored[z], k)) for z in SIZES) + ' |')
ci = lambda z, f: (lambda v, iv: '—' if v is None else f'{v:+.2f} ({iv[0]:+.2f} to {iv[1]:+.2f})')(f(stored[z]), boot(stored[z], f)) if stored[z] else '—'
say('| rule index, k50, interval from resampling runs | ' + ' | '.join(ci(z, lambda rs: (slope(rs, 'idx') or [None])[0]) for z in SIZES) + ' |')
say('| `gender`, units at one neuron censored (Tobit; resampling runs) | ' + ' | '.join(ci(z, lambda rs: tobit(rs, 'gender') if all('gender' in r['units'] for r in rs) else None) for z in SIZES) + ' |')
say()
for z in SIZES:
    us = [u for r in stored[z] for u in r['units'].get('gender', [])]
    if us: say(f"- {z}: {sum(u['k50'] <= 1 for u in us)} of {len(us)} `gender` units are at one neuron.")

say('\n## 6. After seeing the scores (post hoc)\n')
say('**Where the neurons of a circuit sit** (stored rankings; the first ⌈k50⌉ neurons of each unit, four template seeds): the share in the first layer, '
    'and the number of layers a circuit of equal shares would use (1 / Σ share²).\n')
for z in SIZES:
    ls = sorted({r['lr'] for r in stored[z]})
    if not ls: continue
    say(f'**{z}.**\n'); head('task', *[f'η = {lr:g}' for lr in ls])
    for t in RULES:
        c = []
        for lr in ls:
            v = []
            for r in at(stored[z], lr):
                for u in r['units'].get(t, []):
                    k = min(math.ceil(u['k50']), len(u['top'])); sh = np.bincount(np.array(u['top'][:k]) // u['FF'], minlength=u['L']) / k
                    v.append((sh[0], 1 / (sh ** 2).sum()))
            c.append(f'{np.mean([x[0] for x in v]):.2f}, {np.mean([x[1] for x in v]):.1f}' if v else '—')
        say(f'| `{t}` | ' + ' | '.join(c) + ' |')
    say()
say('**What each layer does alone** (this run): min(necessity, sufficiency) with everything the MLP of one layer writes at the source patched, mean over tasks, seeds and template seeds.\n')
for z in SIZES:
    rs = runs[z]; ls = sorted({r['lr'] for r in rs})
    if not rs: continue
    al = {lr: np.mean([u['dirs']['alone'] for r in at(rs, lr) for t in RULES
                       for u in read(f"{R}/{r['name']}.json", f"{r['name']}/ckpt/step4768", (t,), (0, 1)).get(t, []) if 'dirs' in u], 0) for lr in ls}
    say(f'**{z}.**\n'); head('layer', *[f'η = {lr:g}' for lr in ls])
    for l in range(len(al[ls[0]])): say(f'| {l} | ' + ' | '.join(f'{al[lr][l]:.2f}' for lr in ls) + ' |')
    say()
open(os.path.join(R, 'measure.md'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
