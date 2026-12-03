# Numbers of the text that neither a table under experiments/ nor make_figures.py gives: the slope compared between
# sizes, the count by necessity or by sufficiency alone, agreement at matched loss, the public grid without the cap, and
# the optimizer slopes on the exact token budgets. All post hoc. From the stored scores; no model is run.
# Usage (repo root): python paper/make_numbers.py > paper/numbers.txt
import json, math, os
import numpy as np
import make_figures as mf

E, RULES, gmean, tq = mf.EXP, mf.RULES, mf.gmean, mf.tq
SHARED = (6e-4, 2.4e-3, 4.8e-3)                               # the learning rates that the three sizes share
SIZES = ('90M', '153M', '371M')
ci = lambda c, h, f='{:+.2f}': f'{f.format(c)} ({f.format(c - h)} to {f.format(c + h)})'


def side(curve, i):
    """The count to one half of necessity (i = 0) or of sufficiency (i = 1) alone."""
    return mf.k_at({k: (v[i],) for k, v in curve.items()}, 0.5)


def fit(rows):
    """Slope of ln y on ln x with its half-interval; rows of (x, y)."""
    X, y = np.array([[1, math.log(x)] for x, _ in rows]), np.log([v for _, v in rows])
    c = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ c; df = len(y) - 2
    return c[1], tq(df) * math.sqrt(res @ res / df * np.linalg.inv(X.T @ X)[1, 1])


def diff(rs, a, b, lrs, k):
    """Slope at size a minus slope at size b: one fit with a slope and an intercept for each size and one residual variance."""
    rows = [(r['size'] == a, math.log(r['lr']), math.log(r[k])) for r in rs if r['size'] in (a, b) and (lrs is None or r['lr'] in lrs)]
    X, y = np.array([[1, g, l, g * l] for g, l, _ in rows], float), np.array([v for *_, v in rows])
    c = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ c; df = len(y) - 4
    return ci(c[3], tq(df) * math.sqrt(res @ res / df * np.linalg.inv(X.T @ X)[3, 3])) + f' [{len(y)} runs]'


def sizes(rs):
    for r in rs:
        us = {t: [r['curves'][f'{t}/t{s}/src'] for s in range(4)] for t in RULES}
        for t in RULES: r[t] = gmean([u['k50'] for u in us[t]])
        r['two'] = gmean([r['dn'], r['bracket']])
        for i, k in ((0, 'nec'), (1, 'suf')): r[k] = gmean([gmean([side(u['curve'], i) for u in us[t]]) for t in RULES])
        r['binds'] = sum(v[0] <= v[1] for t in RULES for u in us[t] for v in [next(v for _, v in sorted((int(k), v) for k, v in u['curve'].items()) if min(v) >= 0.5)])
        r['height'] = min(max(min(p) for p in u['curve'].values()) for t in RULES for u in us[t])
    at = lambda z, lr, k='n': [r[k] for r in rs if r['size'] == z and r['lr'] == lr]
    print('== The slope by size ==')
    for k, name in (('n', 'three rules'), ('two', 'without gender')):
        print(f'{name}, slope over the shared learning rates:', ', '.join(f'{z} {ci(*fit([(r["lr"], r[k]) for r in rs if r["size"] == z and r["lr"] in SHARED]))}' for z in SIZES))
        for a, b in (('371M', '90M'), ('371M', '153M'), ('153M', '90M')): print(f'  {a} minus {b}: shared rates {diff(rs, a, b, SHARED, k)} | all rates of each {diff(rs, a, b, None, k)}')
    for z in SIZES:
        lrs = sorted({r['lr'] for r in rs if r['size'] == z})
        print(f'{z}: fall between neighboring learning rates', ', '.join(f'{a:g} to {b:g} {gmean(at(z, a)) / gmean(at(z, b)):.2f}x' for a, b in zip(lrs, lrs[1:])))
    print('== 371M over 90M ==')
    for k in ('n', 'two') + RULES:
        print(f'{dict(n="three rules", two="without gender").get(k, k)}:', ' | '.join(f'at {lr:g} {mf.ratio(at("371M", lr, k), at("90M", lr, k))}' for lr in (6e-4, 4.8e-3)))
    print('== Necessity and sufficiency alone (three rules) ==')
    print('units of the three rules in which necessity is the smaller of the two where the curve first reaches one half:', sum(r['binds'] for r in rs), 'of', 12 * len(rs))
    for z in SIZES:
        sub = [r for r in rs if r['size'] == z]
        for k, name in (('n', 'smaller of the two'), ('nec', 'necessity alone'), ('suf', 'sufficiency alone')): print(f'{z} {name}:', [f'{v:.3g}' for v in mf.by(sub, 'lr', k)[1]], ci(*fit([(r['lr'], r[k]) for r in sub])))
    print('lowest height of a rule curve over all runs and prompt sets:', f'{min(r["height"] for r in rs):.3f}')
    print('tokens per parameter (4,768 steps of 2^19 tokens):', ', '.join(f'{z} {4768 * 2 ** 19 / p / 1e6:.1f}' for z, p in (('90M', 90), ('153M', 153), ('371M', 371))))


def agreement():
    """Subject-verb agreement in the earlier grid: each weight decay at the learning rate with its best loss."""
    def run(s, tag):
        d = next(d for d in (f'{E}/{b}/results/s{s}_{tag}' for b in ('mechanism', 'edge')) if os.path.exists(f'{d}/sva_pp_t3.json'))
        k = [v['k50'] for f in ('sva_pp', 'sva_pp_t1', 'sva_pp_t2', 'sva_pp_t3') for key, v in json.load(open(f'{d}/{f}.json')).items() if key.rstrip('/').endswith('step4768')]
        return gmean(k), json.load(open(f'{d}/ckpt/step4768/train_state.json'))['val_loss']
    cells = {tag: [run(s, tag) for s in range(1, 6)] for tag in ('wd0.1_lr4.8e-3', 'wd0.1_lr2.4e-3', 'wd1.0_lr1.2e-3')}
    print('== Agreement at matched loss ==')
    for tag, c in cells.items(): print(f'{tag}: count', [round(k, 1) for k, _ in c], '| mean loss', f'{np.mean([l for _, l in c]):.4f}')
    for tag in ('wd0.1_lr4.8e-3', 'wd0.1_lr2.4e-3'): print(f'{tag} over wd1.0_lr1.2e-3:', mf.ratio([k for k, _ in cells[tag]], [k for k, _ in cells['wd1.0_lr1.2e-3']]))


def grid():
    """The public grid: the criterion's slope with and without the cap of the height at one."""
    free = lambda u: mf.k_at(u['curve'], max(min(p) for p in u['curve'].values()) / 2)
    rows = []
    for repo, kind, size, eta, lam, tokens in mf.lines('public/models.txt'):
        if kind != 'grid' or float(lam) not in (0, 0.1, 0.6, 1): continue
        d = mf.load(os.path.join(E, 'public/results', repo.replace('/', '__') + '.json'), repo)
        rows.append((float(lam), float(eta), mf.index(d, range(4), mf.k_cap), mf.index(d, range(4), free)))
    print('== The public grid, slope on the learning rate with an intercept for each weight decay ==')
    lams = sorted({r[0] for r in rows})
    for i, name in ((2, 'height counted as at most one'), (3, 'height as reached')):
        X, y = np.array([[r[0] == l for l in lams] + [math.log(r[1])] for r in rows], float), np.log([r[i] for r in rows])
        c = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ c; df = len(y) - X.shape[1]
        print(f'{name}:', ci(c[-1], tq(df) * math.sqrt(res @ res / df * np.linalg.inv(X.T @ X)[-1, -1])), f'[{len(y)} models]')


def budgets(boot=100000):
    """The optimizer models: the slope on tokens with the budgets as the model cards label them and as exact multiples."""
    ms = []
    for repo, name, fam, tok, *_ in mf.lines('optimizers/models.txt'):
        d = mf.load(os.path.join(E, 'optimizers/results', repo.replace('/', '__') + '.json'), repo)
        ms.append(dict(opt=name, fam=fam, n=mf.index(d, range(2), lambda u: u['k50']), label=int(tok), exact=int(repo.rsplit('_', 1)[1])))

    def within(groups, x):
        xs, ys = [], []
        for g in groups:
            a, b = np.log([m[x] for m in g]), np.log([m['n'] for m in g]); xs += list(a - a.mean()); ys += list(b - b.mean())
        return float(np.dot(xs, ys) / np.dot(xs, xs))
    print('== Optimizer models, slope of the count on tokens within optimizers (bootstrap over optimizers) ==')
    for name, keep in (('all', ('adam', 'matrix')), ('Adam family', ('adam',)), ('matrix family', ('matrix',))):
        by = {}
        for m in ms:
            if m['fam'] in keep and m['n']: by.setdefault(m['opt'], []).append(m)
        opts = sorted(by)
        for x in ('label', 'exact'):
            rng = np.random.default_rng(0); bs = [within([by[o] for o in rng.choice(opts, len(opts))], x) for _ in range(boot)]
            print(f'{name}, budgets as {"labeled (2, 5, 10, 21, 42)" if x == "label" else "multiples (1, 2, 4, 8, 16)"}: {within(list(by.values()), x):+.2f} ({np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f}) [{sum(len(g) for g in by.values())} models]')


if __name__ == '__main__':
    sizes(mf.ours()); agreement(); grid(); budgets()
