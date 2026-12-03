# The optimizer family, the token budget and like recipes: the rules of README.md ("The scoring").
# Reads results/REPO.json (score.py) and models.txt. Writes results/optimizers.md.
# Usage (repo root): python experiments/optimizers/analyze.py [RESULTS_DIR]
import itertools, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R, GATE, RULES, SEEDS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results'), 0.85, ('dn', 'gender', 'bracket'), (0, 1)
BOOT = 100000                                                # resamples of each bootstrap
LIKE, LN2 = ('adamw', 'nadamw', 'mars', 'cautious', 'mini'), math.log(2)
gmean = lambda xs: math.exp(np.mean(np.log(xs)))
fmt = lambda v: '—' if v is None else f'{v:,.0f}' if v >= 100 else f'{v:.0f}' if v >= 10 else f'{v:.1f}'
out = []
say = lambda s='': out.append(s)
head = lambda *cols: (say('| ' + ' | '.join(cols) + ' |'), say('|---|' + '---|' * (len(cols) - 1)))
MEAS = dict(N=lambda u: u['k50'], D=lambda u: u['dirs']['d50'], L=lambda u: u['dirs']['L50'])

models = []
for l in open(os.path.join(HERE, 'models.txt')):
    if not l.strip() or l.startswith('#'): continue
    repo, opt, fam, tok, lr, wd, bs = l.split()
    m = dict(repo=repo, opt=opt, fam=fam, tok=int(tok), lr=lr, name=repo.split('/')[1]); models.append(m)
    f = os.path.join(R, repo.replace('/', '__') + '.json')
    d = json.load(open(f)).get(repo, {}) if os.path.exists(f) else {}
    us = {t: [d.get(f'{t}/t{s}/src') for s in SEEDS] for t in RULES}
    m['scored'] = all(all(v) for v in us.values())
    m['fail'] = [t for t, v in us.items() if all(v) and min(min(u['acc'], u['acc_s']) for u in v) < GATE]
    us = {t: v for t, v in us.items() if all(v) and t not in m['fail']}
    for k, f in MEAS.items():
        for t, v in us.items():
            ks = [f(u) for u in v]
            if all(x == x and x > 0 for x in ks): m[f'{k}/{t}'] = gmean(ks)
        if all(f'{k}/{t}' in m for t in RULES): m[k] = gmean([m[f'{k}/{t}'] for t in RULES])
    for t, v in us.items(): m[f'one/{t}'] = float(np.mean([min(u['dirs']['one']) for u in v]))
    if all(f'one/{t}' in m for t in RULES): m['one'] = float(np.mean([m[f'one/{t}'] for t in RULES]))
    m['us'] = [(t, u) for t, v in us.items() for u in v]
TOKS, OPTS = sorted({m['tok'] for m in models}), sorted({m['opt'] for m in models}, key=lambda o: ([m['fam'] for m in models if m['opt'] == o][0], o))
FAM = {m['opt']: m['fam'] for m in models}
val = lambda m, k: m[k] if k == 'one' else math.log(m[k])     # counts enter in logs, the share `one` as it is


def family(ms, k, matrix):
    """b of value = a_tokens + b [matrix]: the mean over token budgets of the difference of the two families' means."""
    ds = []
    for t in TOKS:
        a, b = [val(m, k) for m in ms if m['tok'] == t and m['opt'] in matrix], [val(m, k) for m in ms if m['tok'] == t and m['opt'] not in matrix]
        if a and b: ds.append((np.mean(a) - np.mean(b), 1 / (1 / len(a) + 1 / len(b))))
    return sum(d * w for d, w in ds) / sum(w for _, w in ds) if ds else None


def rule1(k, drop=()):
    """b, its interval (bootstrap over optimizers within family), the two-sided permutation p, the number of models."""
    ms = [m for m in models if k in m and m['opt'] not in drop]; opts = sorted({m['opt'] for m in ms}); mat = {o for o in opts if FAM[o] == 'matrix'}
    b = family(ms, k, mat)
    if b is None or len(mat) < 2 or len(opts) - len(mat) < 2: return None
    perms = [family(ms, k, set(c)) for c in itertools.combinations(opts, len(mat))]
    p = float(np.mean([abs(x) >= abs(b) - 1e-12 for x in perms if x is not None]))
    rng, bs = np.random.default_rng(0), []
    by = {o: [m for m in ms if m['opt'] == o] for o in opts}
    for _ in range(BOOT):
        pick = [rng.choice(sorted(g)) for g in (mat, set(opts) - mat) for _ in g]
        x = family([dict(m, opt=f'{o}#{i}') for i, o in enumerate(pick) for m in by[o]], k, {f'{o}#{i}' for i, o in enumerate(pick) if o in mat})
        if x is not None: bs.append(x)
    return b, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), p, len(ms)


def within(ms, k):
    """c of value = a_optimizer + c ln(tokens)."""
    xs, ys = [], []
    for o in {m['opt'] for m in ms}:
        g = [m for m in ms if m['opt'] == o]
        if len(g) < 2: continue
        x, y = np.log([m['tok'] for m in g]), np.array([val(m, k) for m in g]); xs += list(x - x.mean()); ys += list(y - y.mean())
    xs, ys = np.array(xs), np.array(ys)
    return float(xs @ ys / (xs @ xs)) if len(xs) and xs @ xs > 0 else None


def rule2(k, keep=None):
    ms = [m for m in models if k in m and (keep is None or m['opt'] in keep)]; opts = sorted({m['opt'] for m in ms}); c = within(ms, k)
    if c is None or len(opts) < 3: return None
    rng, by, bs = np.random.default_rng(0), {o: [m for m in ms if m['opt'] == o] for o in opts}, []
    for _ in range(BOOT):
        x = within([dict(m, opt=f'{o}#{i}') for i, o in enumerate(rng.choice(opts, len(opts))) for m in by[o]], k)
        if x is not None: bs.append(x)
    return c, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(ms)


def word1(s):
    if s is None: return 'not judged'
    b, lo, hi, p, _ = s
    return 'more under the matrix optimizers' if b >= LN2 and p < 0.05 else 'fewer under the matrix optimizers' if b <= -LN2 and p < 0.05 else 'no difference by family' if -LN2 < lo and hi < LN2 else 'unresolved'


def word2(s):
    if s is None: return 'not judged'
    c, lo, hi, _ = s
    return 'falls with the budget' if hi < 0 else 'rises with the budget' if lo > 0 else 'flat' if -0.25 < lo and hi < 0.25 else 'unresolved'


show1 = lambda s, ratio=True: '—' if s is None else f'{s[0]:+.2f} ({s[1]:+.2f} to {s[2]:+.2f}; p = {s[3]:.3f}; {s[4]} models)' + (f': {math.exp(s[0]):.2f}×' if ratio else '')
show2 = lambda s: '—' if s is None else f'{s[0]:+.2f} ({s[1]:+.2f} to {s[2]:+.2f}; {s[3]} models)'
NAMES = dict(N='neurons (k50)', D='directions (d50)', L='layers (L50)', one='one direction a layer (share)')

n = sum(m['scored'] for m in models)
say('# The optimizer family, the token budget and like recipes'); say()
say(f'Scored: {n} of {len(models)} models at 130m (`dn`, `gender`, `bracket`; template seeds 0 and 1). A model\'s value on a task is the geometric mean over the seeds, its index the geometric mean over the three tasks.'); say()
bad = [(m['name'], m['fail']) for m in models if m['fail']]
say(f'Gate (accuracy at least {GATE} clean and corrupted on both seeds): ' + ('every scored model passes on the three tasks.' if not bad else 'fail: ' + '; '.join(f'`{a}` on {", ".join(b)}' for a, b in bad) + '.'))
for k in ('N', 'D'):
    miss = [m['name'] for m in models if m['scored'] and not m['fail'] and k not in m]
    say(f'{NAMES[k]}: index for {sum(k in m for m in models)} models' + ('.' if not miss else '; not reached on some unit: ' + ', '.join(f'`{x}`' for x in miss) + '.'))
dq = sum(m['scored'] and 'D' not in m for m in models) > n / 4 if n else True
say()
for k, title in (('N', 'Neurons: the index'), ('D', 'Directions: the index'), ('one', 'What one direction a layer carries (mean over tasks)')):
    say(f'## {title}'); say(); head('optimizer', 'family', *[f'{t}B' for t in TOKS])
    for o in OPTS:
        g = {m['tok']: m for m in models if m['opt'] == o}
        say(f'| `{o}` | {FAM[o]} | ' + ' | '.join(('—' if k not in g[t] else f'{g[t][k]:.2f}' if k == 'one' else fmt(g[t][k])) if t in g else '' for t in TOKS) + ' |')
    for f in ('adam', 'matrix'):
        say(f'| **{f}, mean** | | ' + ' | '.join((lambda v: '—' if not v else f'{np.mean(v):.2f}' if k == 'one' else fmt(math.exp(np.mean(v))))([val(m, k) for m in models if m['fam'] == f and m['tok'] == t and k in m]) for t in TOKS) + ' |')
    say()
say('## By task'); say(); head('task', 'measure', 'family', *[f'{t}B' for t in TOKS])
for t in RULES:
    for k in ('N', 'D'):
        for f in ('adam', 'matrix'):
            say(f'| `{t}` | {NAMES[k]} | {f} | ' + ' | '.join((lambda v: fmt(math.exp(np.mean(v))) + f' ({len(v)})' if v else '—')([math.log(m[f'{k}/{t}']) for m in models if m['fam'] == f and m['tok'] == b and f'{k}/{t}' in m]) for b in TOKS) + ' |')
say(); say('Geometric means; in brackets the number of models with the count reached.'); say()

say('## Rule 1: the optimizer family'); say()
say('b of ln(index) = a_tokens + b [matrix]; interval by bootstrap over optimizers within family; p by permutation of the family labels over optimizers.'); say()
head('measure', 'b', 'verdict', 'without `soape`', 'verdict')
for k in ('N', 'D', 'L'):
    s, s2 = rule1(k), rule1(k, ('soape',)); judged = not (k == 'D' and dq)
    say(f'| {NAMES[k]} | {show1(s)} | {word1(s) if judged and k != "L" else "not judged" if k != "L" else ""} | {show1(s2)} | {word1(s2) if judged and k != "L" else ""} |')
s = rule1('one'); say(f'| {NAMES["one"]} | {show1(s, False)} | | {show1(rule1("one", ("soape",)), False)} | |'); say()
for t in RULES: say(f'- `{t}`: neurons {show1(rule1(f"N/{t}"))}; directions {show1(rule1(f"D/{t}"))}.')
say(); say(f'**Rule 1, neurons: {word1(rule1("N"))}. Directions: {"not judged (d50 missing in more than a quarter of the models)" if dq else word1(rule1("D"))}.**'); say()

say('## Rule 2: the token budget'); say()
say('c of ln(index) = a_optimizer + c ln(tokens); interval by bootstrap over optimizers.'); say()
head('measure', 'all optimizers', 'verdict', 'adam family', 'matrix family')
adam, mat = {o for o in OPTS if FAM[o] == 'adam'}, {o for o in OPTS if FAM[o] == 'matrix'}
for k in ('N', 'D', 'L', 'one'):
    s = rule2(k); say(f'| {NAMES[k]} | {show2(s)} | {word2(s) if k in ("N", "D") and not (k == "D" and dq) else ""} | {show2(rule2(k, adam))} | {show2(rule2(k, mat))} |')
say()
for t in RULES: say(f'- `{t}`: neurons {show2(rule2(f"N/{t}"))}; directions {show2(rule2(f"D/{t}"))}.')
say(); say(f'**Rule 2, neurons: {word2(rule2("N"))}. Directions: {"not judged" if dq else word2(rule2("D"))}.**'); say()

say('## Rule 3: like recipes'); say()
say('`' + '`, `'.join(LIKE) + '` at each budget: the largest over the smallest, and exp of the standard deviation of the logs.'); say()
head('measure', *[f'{t}B' for t in TOKS], 'pooled spread')
for k in ('N', 'D') + tuple(f'N/{t}' for t in RULES):
    cells, dev = [], []
    for t in TOKS:
        v = [math.log(m[k]) for m in models if m['opt'] in LIKE and m['tok'] == t and k in m]
        if len(v) >= 3: cells.append(f'{math.exp(max(v) - min(v)):.1f}× ({len(v)})'); dev += list(np.array(v) - np.mean(v))
        else: cells.append('—')
    sd = math.sqrt(np.sum(np.square(dev)) / max(1, len(dev) - sum(c != '—' for c in cells))) if dev else None
    say(f'| {NAMES.get(k, "neurons, `" + k[2:] + "`")} | ' + ' | '.join(cells) + f' | {"—" if sd is None else f"{math.exp(sd):.2f}×"} |')
say(); say('In brackets the number of the five with a value. Pooled spread: exp of the standard deviation of ln around each budget\'s mean.'); say()
allv = [m for m in models if 'N' in m]
if allv:
    v = np.log([m['N'] for m in allv]); say(f'Over all {len(allv)} models the neuron index runs from {fmt(math.exp(v.min()))} to {fmt(math.exp(v.max()))} ({math.exp(v.max() - v.min()):.0f}×).')
    vd = [math.log(m['D']) for m in models if 'D' in m]
    if vd: say(f'The direction index runs from {fmt(math.exp(min(vd)))} to {fmt(math.exp(max(vd)))} ({math.exp(max(vd) - min(vd)):.0f}×).')
    both = [m for m in models if 'N' in m and 'D' in m]
    if len(both) > 3: say(f'Correlation of ln N and ln D over {len(both)} models: {np.corrcoef(np.log([m["N"] for m in both]), np.log([m["D"] for m in both]))[0, 1]:+.2f}.')

say(); say('## Not in the rules (added after the scores were seen)'); say()
units = [(m, t, u) for m in models for t, u in m.get('us', [])]
full, isnan = (lambda u: min(u['dirs']['full'])), (lambda u: u['dirs']['d50'] != u['dirs']['d50'])
if units:
    say(f'**What d50 follows here.** `full` is the smaller of necessity and sufficiency with everything the MLPs write at the source patched: the most any set of directions can reach. d50 is not reached in {sum(isnan(u) for _, _, u in units)} of {len(units)} units ('
        + ', '.join(f'`{t}` {sum(isnan(u) for _, x, u in units if x == t)}' for t in RULES) + f'); in {sum(isnan(u) and full(u) < 0.5 for _, _, u in units)} of them `full` is itself below 0.5.'); say()
    head('`full`, mean over units', *[f'{t}B' for t in TOKS])
    for f in ('adam', 'matrix'): say(f'| {f} | ' + ' | '.join(f'{np.mean([full(u) for m, _, u in units if m["fam"] == f and m["tok"] == t]):.2f}' for t in TOKS) + ' |')
    for t in RULES: say(f'| `{t}` | ' + ' | '.join(f'{np.mean([full(u) for m, x, u in units if x == t and m["tok"] == b]):.2f}' for b in TOKS) + ' |')
    say(); head('`full` of the unit', 'units with a d50', 'd50, geometric mean', 'units without')
    got = [(full(u), math.log(u['dirs']['d50'])) for _, _, u in units if not isnan(u)]
    for lo, hi in ((0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)):
        v = [y for x, y in got if lo <= x < hi]
        say(f'| {lo:.1f} to {min(hi, 1):.1f} | {len(v)} | {fmt(math.exp(np.mean(v))) if v else "—"} | {sum(isnan(u) and lo <= full(u) < hi for _, _, u in units)} |')
    say(); say(f'Correlation of ln d50 with `full` over the {len(got)} units with a d50: {np.corrcoef(*zip(*got))[0, 1]:+.2f}.'); say()
ms = [m for m in models if 'N' in m]; opts = sorted({m['opt'] for m in ms})
if len(opts) > 4:
    diff = lambda g, M: within([m for m in g if m['opt'] in M], 'N') - within([m for m in g if m['opt'] not in M], 'N')
    pval = lambda g: float(np.mean([abs(diff(g, set(c))) >= abs(diff(g, mat)) - 1e-12 for c in itertools.combinations(opts, len(mat))]))
    short = [m for m in ms if m['tok'] < max(TOKS)]
    say(f'**Does the fall with the budget differ by family?** The slope of rule 2 for each optimizer: ' + ', '.join(f'`{o}` {within([m for m in ms if m["opt"] == o], "N"):+.2f}' for o in OPTS) + '.')
    say(f'Matrix minus adam: {diff(ms, mat):+.2f}, p = {pval(ms):.3f} by the permutation of rule 1 ({len(list(itertools.combinations(opts, len(mat))))} labelings, two-sided). Without the {max(TOKS)}B models: {diff(short, mat):+.2f}, p = {pval(short):.3f}.')
    say('The difference of the two families\' mean ln N at each budget (matrix minus adam): ' + ', '.join(f'{t}B {np.mean([val(m, "N") for m in ms if m["tok"] == t and m["opt"] in mat]) - np.mean([val(m, "N") for m in ms if m["tok"] == t and m["opt"] not in mat]):+.2f}' for t in TOKS) + '.')
    def held(M):
        """ln N = a_optimizer + c ln(tokens) + d [matrix] ln(tokens) + e full: (c, d, e)."""
        X, y = [], []
        for o in opts:
            g = [m for m in ms if m['opt'] == o]; cols = [np.log([m['tok'] for m in g]), np.array([np.mean([full(u) for _, u in m['us']]) for m in g]), np.array([val(m, 'N') for m in g])]
            lt, fu, n = [c - c.mean() for c in cols]; X += [[a, a * (o in M), b] for a, b in zip(lt, fu)]; y += list(n)
        return np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
    c, d, e = held(mat)
    say(f'With the model\'s mean `full` held fixed (ln N = a_optimizer + c ln tokens + d [matrix] ln tokens + e `full`): c = {c:+.2f}, d = {d:+.2f}, e = {e:+.2f}; p of d = {float(np.mean([abs(held(set(k))[1]) >= abs(d) - 1e-12 for k in itertools.combinations(opts, len(mat))])):.3f}.')
    al = [(np.mean([full(u) for _, u in m['us']]), val(m, 'N')) for m in ms]
    say(f'Correlation of ln N with the model\'s mean `full` over {len(al)} models: {np.corrcoef(*zip(*al))[0, 1]:+.2f}.')
os.makedirs(R, exist_ok=True)
open(os.path.join(R, 'optimizers.md'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
