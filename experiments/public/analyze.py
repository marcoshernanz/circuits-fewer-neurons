# The public models (README.md): the rules fixed before scoring, and the tables that go with them.
# Reads models.txt and results/REPO.json (score_public.py); writes results/public.md.
# Usage (repo root): python experiments/public/analyze.py [RESULTS_DIR]
# Sections 1-4 were written before any model was scored and tested on made-up results (test_analyze.py).
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
GATE, RULE, FACT, THR = 0.85, ('dn', 'gender', 'bracket'), ('capital', 'language', 'city'), (0.3, 0.4, 0.5, 0.6)
gmean = lambda xs: math.exp(np.mean(np.log(xs)))
fmt = lambda v: '' if v is None else f'{v:,.0f}' if v >= 100 else f'{v:.0f}' if v >= 10 else f'{v:.1f}'


def tq(df, q=0.975):
    """Student-t quantile, from the density integrated over the angle a, with t = sqrt(df) tan(a): no tail is cut off."""
    a = (np.arange(2000000) + 0.5) * (math.pi / 4000000); cdf = np.cumsum(np.cos(a) ** (df - 1))
    return float(math.sqrt(df) * math.tan(a[np.searchsorted(0.5 + 0.5 * cdf / cdf[-1], q)]))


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


def read(repo):
    """One model's measures: k_cap by task (None where the gate fails), ceilings, accuracies, the indices, the loss."""
    f = os.path.join(R, repo.replace('/', '__') + '.json')
    if not os.path.exists(f): return None
    d = json.load(open(f)).get(repo, {}); m = dict(k={}, top={}, acc={}, loss=(d.get('loss') or {}).get('per_token'))
    for t in RULE + FACT + ('verb', 'pp'):
        v = [d.get(f'{t}/t{s}/src') for s in range(4)]
        if not all(v): continue
        m['acc'][t] = min(min(x['acc'], x['acc_s']) for x in v)
        top = [max(min(p) for p in x['curve'].values()) for x in v]; m['top'][t] = float(np.mean(top))
        if m['acc'][t] < GATE: m['k'][t] = None; continue
        kc = [k_at(x['curve'], min(tp, 1) / 2) for x, tp in zip(v, top)]; m['k'][t] = gmean(kc) if all(kc) else None
        for th in THR:
            kt = [k_at(x['curve'], th) for x in v]; m['k'][f'{t}@{th}'] = gmean(kt) if all(kt) else None
    idx = lambda ts, suf='': gmean([m['k'][t + suf] for t in ts]) if all(m['k'].get(t + suf) for t in ts) else None
    m['k']['rule'], m['k']['fact'] = idx(RULE), idx(FACT)
    for th in THR: m['k'][f'rule@{th}'] = idx(RULE, f'@{th}')
    m['ftop'] = float(np.mean([m['top'][t] for t in FACT])) if all(t in m['top'] for t in FACT) else None
    return m


def slope(ms, key, x, group):
    """ln k = a_group + b x: (b, half-width of its 95% interval, {group: a}, n), over the models that have the measure."""
    ms = [m for m in ms if m['k'].get(key)]; gs = sorted({m[group] for m in ms})
    if len(ms) < len(gs) + 2: return None
    X = np.array([[float(m[group] == g) for g in gs] + [math.log(m[x])] for m in ms]); y = np.log([m['k'][key] for m in ms])
    if np.linalg.matrix_rank(X) < X.shape[1]: return None
    beta, *_ = np.linalg.lstsq(X, y, rcond=None); df = len(ms) - X.shape[1]; s2 = ((y - X @ beta) ** 2).sum() / df
    return beta[-1], tq(df) * math.sqrt(s2 * np.linalg.inv(X.T @ X)[-1, -1]), dict(zip(gs, beta[:-1])), len(ms)


show = lambda f: 'not enough models' if f is None else f'{f[0]:+.2f} ({f[0] - f[1]:+.2f} to {f[0] + f[1]:+.2f}; {f[3]} models)'
models = []
for line in open(os.path.join(HERE, 'models.txt')):
    if not line.strip() or line.startswith('#'): continue
    repo, kind, size, eta, lam, tokens = line.split(); m = read(repo)
    if m: models.append(dict(m, repo=repo, kind=kind, size=size, eta=float(eta), lam=float(lam), tokens=float(tokens)))
grid, row = [m for m in models if m['kind'] == 'grid'], [m for m in models if m['kind'] in ('grid', 'row') and m['eta'] == 4e-4]
length = [m for m in models if m['kind'] in ('length', 'seed')]
out = ['# Public models', '', f'{len(models)} of 40 models scored: {len(grid)} of the grid, {len(row) - sum(m in grid for m in row)} more weight decays at the default learning rate, {len(length)} of the length series.', '']

# 1. Rule 1: the learning rate
out += ['## 1. Rule 1: the rule index against the learning rate (the grid)', '']
ok = [m for m in grid if m['k'].get('rule')]; f = slope(grid, 'rule', 'eta', 'lam')
per = {lam: len({m['eta'] for m in ok if m['lam'] == lam}) for lam in sorted({m['lam'] for m in ok})}
if len(ok) < 12 or sum(n >= 3 for n in per.values()) < 3 or f is None: verdict1 = 'cannot be judged'
elif f[0] + f[1] < 0: verdict1 = 'holds'
elif not (f[0] - f[1] <= -0.67 <= f[0] + f[1]): verdict1 = 'not there'
else: verdict1 = 'unresolved'
out += [f'- Models passing the gate on the three tasks: {len(ok)} of {len(grid)} (learning rates by weight decay: {per}).', f'- b = {show(f)}.', f'- **Rule 1: {verdict1}.**', '']
etas, lams = sorted({m['eta'] for m in grid}), sorted({m['lam'] for m in grid})
cell = lambda lam, eta: next((m for m in grid if m['lam'] == lam and m['eta'] == eta), None)
for title, get in (('rule index', lambda m: fmt(m['k'].get('rule'))), ('SVA-PP', lambda m: fmt(m['k'].get('pp'))), ('fact index', lambda m: fmt(m['k'].get('fact'))),
                   ('fact ceiling', lambda m: '' if m['ftop'] is None else f"{m['ftop']:.2f}"), ('loss', lambda m: '' if m['loss'] is None else f"{m['loss']:.3f}"),
                   ('lowest accuracy on dn, gender, bracket', lambda m: f"{min(m['acc'][t] for t in RULE):.2f}" if all(t in m['acc'] for t in RULE) else '')):
    out += [f'{title}:', '', '| λ | ' + ' | '.join(f'η = {e:g}' for e in etas) + ' |', '|---|' + '---|' * len(etas)]
    out += [f'| {lam:g} | ' + ' | '.join(get(c) if (c := cell(lam, e)) else '' for e in etas) + ' |' for lam in lams] + ['']
out += ['Slope on ln η with one intercept for each weight decay:', '', '| measure | b |', '|---|---|']
out += [f'| {name} | {show(slope(grid, key, "eta", "lam"))} |' for name, key in [('rule index', 'rule')] + [(t, t) for t in RULE + ('verb', 'pp')] + [('fact index', 'fact')] + [(f'rule index at threshold {th}', f'rule@{th}') for th in THR]]
out += ['', 'By weight decay (one line through its learning rates):', '', '| λ | rule index | SVA-PP |', '|---|---|---|']
for lam in lams:
    sub = [dict(m, one=0) for m in grid if m['lam'] == lam]; out.append(f'| {lam:g} | {show(slope(sub, "rule", "eta", "one"))} | {show(slope(sub, "pp", "eta", "one"))} |')

# 2. Rule 2: weight decay next to the learning rate
out += ['', '## 2. Rule 2: weight decay next to the learning rate (the grid)', '']
if verdict1 != 'holds' or 0.1 not in f[2] or 1.0 not in f[2]: out += ['Not judged: rule 1 does not hold, or a weight decay is missing.']
else:
    D, dec = f[2][1.0] - f[2][0.1], abs(f[0]) * math.log(10)
    verdict2 = 'weight decay matters little next to the learning rate' if abs(D) < dec / 2 else 'as much' if abs(D) >= dec else 'less, not little'
    out += [f'- D = a_1 − a_0.1 = {D:+.2f} (λ = 1 over λ = 0.1 at a fixed learning rate: {math.exp(D):.2f}×). A factor of ten in learning rate: {-dec:+.2f} ({math.exp(-dec):.2f}×).', f'- **Rule 2: {verdict2}.**']
    out += ['- Intercepts by weight decay, relative to λ = 0.1: ' + ', '.join(f'λ = {g:g}: {a - f[2][0.1]:+.2f}' for g, a in f[2].items()) + '.']
    fp = slope(grid, 'pp', 'eta', 'lam')
    if fp and 0.1 in fp[2] and 1.0 in fp[2]: out.append(f'- SVA-PP: D = {fp[2][1.0] - fp[2][0.1]:+.2f}, b = {show(fp)}.')
out += ['', 'The weight decays at the default learning rate (η = 4e-4):', '', '| λ | rule index | SVA-PP | fact index | loss |', '|---|---|---|---|---|']
out += [f"| {m['lam']:g} | {fmt(m['k'].get('rule'))} | {fmt(m['k'].get('pp'))} | {fmt(m['k'].get('fact'))} | {'' if m['loss'] is None else format(m['loss'], '.3f')} |" for m in sorted(row, key=lambda m: m['lam'])]
pos = [dict(m, one=0) for m in row if m['lam'] > 0]
out += ['', f'Slope of ln(rule index) on ln λ there (λ > 0): {show(slope(pos, "rule", "lam", "one"))}; SVA-PP: {show(slope(pos, "pp", "lam", "one"))}.']

# 3. Rule 3: training length
out += ['', '## 3. Rule 3: the rule index against training length (EvoLM)', '']
c = slope(length, 'rule', 'tokens', 'size')
if c is None: verdict3 = 'cannot be judged'
elif c[0] + c[1] < -0.4: verdict3 = 'length counts at least half as much as the learning rate'
elif c[0] - c[1] > -0.4: verdict3 = 'length counts less than half as much' + (', no shrinking detected' if c[0] + c[1] >= 0 else '')
else: verdict3 = 'unresolved'
out += [f'- c = {show(c)}.', f'- **Rule 3: {verdict3}.**', '', '| model | tokens (B) | rule index | dn | gender | bracket | verb | SVA-PP | fact index | fact ceiling | loss |', '|---|---|---|---|---|---|---|---|---|---|---|']
for m in sorted(length, key=lambda m: (m['size'], m['tokens'], m['kind'])):
    out.append(f"| {m['size']}{' (second run)' if m['kind'] == 'seed' else ''} | {m['tokens']:g} | " + ' | '.join(fmt(m['k'].get(t)) for t in ('rule',) + RULE + ('verb', 'pp', 'fact')) +
               f" | {'' if m['ftop'] is None else format(m['ftop'], '.2f')} | {'' if m['loss'] is None else format(m['loss'], '.3f')} |")
out += ['', 'Slope on ln(tokens) with one intercept for each size:', '', '| measure | c |', '|---|---|']
out += [f'| {name} | {show(slope(length, key, "tokens", "size"))} |' for name, key in [('rule index', 'rule')] + [(t, t) for t in RULE + ('verb', 'pp')] + [('fact index', 'fact')] + [(f'rule index at threshold {th}', f'rule@{th}') for th in THR]]

# 4. The gate
out += ['', '## 4. Models and tasks that fail the gate', '']
bad = [f"`{m['repo']}`: " + ', '.join(f'{t} {a:.2f}' for t, a in m['acc'].items() if a < GATE) for m in models if any(a < GATE for a in m['acc'].values())]
out += bad or ['None.']
# 5. Added after the grid was scored (post hoc): the grid by task, and the slope where the weight decay is low
out += ['', '## 5. After seeing the grid (post hoc)', '', 'k_cap and the ceiling of the curve, by task:', '']
for t in RULE + ('verb', 'pp') + FACT:
    out += [f'`{t}`:', '', '| λ | ' + ' | '.join(f'η = {e:g}' for e in etas) + ' |', '|---|' + '---|' * len(etas)]
    out += [f'| {lam:g} | ' + ' | '.join(f"{fmt(c['k'].get(t)) or '–'} ({c['top'][t]:.2f})" if (c := cell(lam, e)) and t in c['top'] else '' for e in etas) + ' |' for lam in lams] + ['']
for m in grid: m['k']['dn+bracket'] = gmean([m['k']['dn'], m['k']['bracket']]) if m['k'].get('dn') and m['k'].get('bracket') else None
best = {lam: min((c['loss'], e) for e in etas if (c := cell(lam, e)) and c['loss'] is not None)[1] for lam in lams if any(cell(lam, e) for e in etas)}
low, upto = [m for m in grid if m['lam'] <= 0.1], [m for m in grid if m['lam'] in best and m['eta'] <= best[m['lam']]]
out += ['The learning rate with the best loss at each weight decay: ' + ', '.join(f'λ = {lam:g}: {e:g}' for lam, e in best.items()) + '.', '',
        'Slope on ln η with one intercept for each weight decay, over parts of the grid:', '', '| measure | all 20 | λ ≤ 0.1 | η up to the best of its λ |', '|---|---|---|---|']
out += [f'| {name} | ' + ' | '.join(show(slope(ms, key, 'eta', 'lam')) for ms in (grid, low, upto)) + ' |'
        for name, key in [('rule index', 'rule'), ('dn and bracket', 'dn+bracket')] + [(t, t) for t in RULE + ('verb', 'pp')] + [('fact index', 'fact')]]
out += ['', 'The grid in the order of η × λ (λ > 0):', '', '| η λ | η | λ | rule index | dn | gender | bracket | loss |', '|---|---|---|---|---|---|---|---|']
out += [f"| {m['eta'] * m['lam']:.1e} | {m['eta']:g} | {m['lam']:g} | " + ' | '.join(fmt(m['k'].get(t)) for t in ('rule',) + RULE) + f" | {m['loss']:.3f} |"
        for m in sorted((m for m in grid if m['lam'] > 0 and m['loss'] is not None), key=lambda m: m['eta'] * m['lam'])]
# the two precisions: the same model scored in float32 on an Apple M4 and in bf16 on the GPU
pairs = [('zhenting/evolm-0.5B-10BT', R, R + '_bf16'), ('sbordt/OLMo-2-1B-1x-WD01-LR32', R + '_mac', R)]
rows = []
for repo, d32, d16 in pairs:
    f = repo.replace('/', '__') + '.json'
    if not (os.path.exists(os.path.join(d32, f)) and os.path.exists(os.path.join(d16, f))): continue
    x, y = json.load(open(os.path.join(d32, f)))[repo], json.load(open(os.path.join(d16, f)))[repo]
    r = [math.log(y[k]['k50'] / x[k]['k50']) for k in x if k != 'loss' and k in y and (x[k].get('k50') or 0) > 0 and (y[k].get('k50') or 0) > 0]
    dc = max(abs(u - v) for k in x if k != 'loss' and k in y for kk in x[k]['curve'] if kk in y[k]['curve'] for u, v in zip(x[k]['curve'][kk], y[k]['curve'][kk]))
    rows.append(f'| `{repo}` | {len(r)} | {math.exp(np.mean(r)):.3f} | {math.exp(min(r)):.3f} to {math.exp(max(r)):.3f} | {dc:.3f} |')
if rows: out += ['', 'bf16 on the GPU against float32 on an Apple M4, the same model:', '', '| model | units with a k50 in both | k50 ratio, geometric mean | range | largest difference between curves |', '|---|---|---|---|---|'] + rows
open(os.path.join(R, 'public.md'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
