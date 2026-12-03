# The paper's figures (figures/*.pdf), from the stored scores under experiments/; no model is run.
# summary.pdf (Figure 1): our runs by learning rate and size, and the public grid by weight decay.
# curves.pdf: what the first k neurons control, by learning rate. recipes.pdf: training length and optimizer.
# Prints the plotted values and the text's numbers on the three-task index, to be read against experiments/*/results/*.md.
# Usage (repo root): python paper/make_figures.py
import json, math, os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
EXP, OUT = os.path.join(HERE, '..', 'experiments'), os.path.join(HERE, 'figures')
GATE, RULES = 0.85, ('dn', 'gender', 'bracket')
STORED = {'153M': 'tasks/results', '371M': 'size/results/tasks', '90M': 'small/results/tasks'}
WIDTH, SMALL = 15.5 / 2.54, 8.5                              # the text block in inches; the size of labels in the plot
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
RAMP = ('#9cc3f1', '#6ba3e6', '#2a78d6', '#1a559c', '#0d3361')  # one hue, light to dark: the five learning rates
DECAY = ('#a892ea', '#8163d8', '#5a38b8', '#33207a')         # a second hue, light to dark: the four weight decays of the grid
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.titlesize': 9,
    'axes.labelsize': 9, 'xtick.labelsize': SMALL, 'ytick.labelsize': SMALL, 'legend.fontsize': SMALL, 'axes.edgecolor': GRID,
    'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK, 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
    'xtick.minor.visible': False, 'ytick.minor.visible': False, 'lines.linewidth': 1.6, 'lines.markersize': 4.5,
})
gmean = lambda xs: math.exp(np.mean(np.log(xs)))
lines = lambda f: [l.split() for l in open(os.path.join(EXP, f)) if l.strip() and not l.startswith('#')]
load = lambda path, key: json.load(open(path)).get(key, {}) if os.path.exists(path) else {}
passes = lambda us: all(us) and min(min(u['acc'], u['acc_s']) for u in us) >= GATE


def k_at(curve, th):
    """Smallest k (log-interpolated) where min(necessity, sufficiency) reaches th; None if the curve never does."""
    prev = None
    for k, v in sorted((int(k), min(v)) for k, v in curve.items()):
        if v >= th:
            if prev is None: return float(k)
            k0, v0 = prev; t = (th - v0) / (v - v0 + 1e-9)
            return 2 ** (math.log2(k0) + t * (math.log2(k) - math.log2(k0)))
        prev = (k, v)
    return None


def index(d, seeds, f):
    """Geometric mean over the rule tasks of the geometric mean over template seeds of f(unit); None if a task fails the gate."""
    ks = []
    for t in RULES:
        us = [d.get(f'{t}/t{s}/src') for s in seeds]
        if not passes(us): return None
        v = [f(u) for u in us]
        if not all(x is not None and x == x and x > 0 for x in v): return None
        ks.append(gmean(v))
    return gmean(ks)


def top(u):
    """The height a curve reaches, counted as at most one."""
    return min(max(min(p) for p in u['curve'].values()), 1)


def k_cap(u):
    """The count to half of the height the curve reaches; k50 when it reaches one."""
    return k_at(u['curve'], top(u) / 2)


def ours():
    """The runs at weight decay 0.1: neurons (k50, four template seeds, stored scores) and directions (d50, two seeds)."""
    rs = []
    for name, _, size, lr in lines('measure/checkpoints.txt'):
        key = f'{name}/ckpt/step4768'
        a = load(os.path.join(EXP, STORED[size], name + '.json'), key); b = load(os.path.join(EXP, 'measure/results', name + '.json'), key)
        rs.append(dict(name=name, size=size, lr=float(lr), n=index(a, range(4), lambda u: u['k50']), d=index(b, range(2), lambda u: u['dirs']['d50']), curves=a, measure=b))
    return rs


def by(rs, key, k):
    """{x: geometric mean of r[k]} over the runs that have it, x in increasing order."""
    xs = sorted({r[key] for r in rs if r[k]})
    return xs, [gmean([r[k] for r in rs if r[key] == x and r[k]]) for x in xs]


def tq(df, q=0.975):
    """Student-t quantile, from the density integrated over the angle a, with t = sqrt(df) tan(a): no tail is cut off."""
    a = (np.arange(2000000) + 0.5) * (math.pi / 4000000); cdf = np.cumsum(np.cos(a) ** (df - 1))
    return float(math.sqrt(df) * math.tan(a[np.searchsorted(0.5 + 0.5 * cdf / cdf[-1], q)]))


def slope(rs, x, k):
    """Slope of ln r[k] on ln r[x] with its 95% interval (Student t), over the runs that have the measure."""
    rs = [r for r in rs if r[k]]; X, y = np.array([[1, math.log(r[x])] for r in rs]), np.log([r[k] for r in rs])
    c = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ c; df = len(y) - 2
    t = tq(df)
    h = t * math.sqrt(res @ res / df * np.linalg.inv(X.T @ X)[1, 1])
    return f'{c[1]:+.2f} ({c[1] - h:+.2f} to {c[1] + h:+.2f}; {len(rs)} runs)'


def ratio(a, b):
    """Geometric mean of a over that of b with its 95% interval (Welch, on logs)."""
    x, y = np.log(a), np.log(b); va, vb = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y); se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(x) - 1) + vb ** 2 / (len(y) - 1)); d = x.mean() - y.mean()
    t = tq(df)
    return f'{math.exp(d):.2f}x ({math.exp(d - t * se):.2f} to {math.exp(d + t * se):.2f}; {len(x)} and {len(y)} runs)'


def numbers(rs):
    """The numbers of the text that no table under experiments/ has in this form (the index of three tasks on four template seeds)."""
    sub = [r for r in rs if r['size'] == '153M']; lrs = sorted({r['lr'] for r in sub})
    for t in RULES + ('capital', 'verb'):
        for r in sub:
            us = [r['curves'].get(f'{t}/t{s}/src') for s in range(4)]
            r[t] = gmean([u['k50'] for u in us]) if passes(us) and all(u['k50'] == u['k50'] and u['k50'] > 0 for u in us) else None
        print(f'153M {t}:', [f'{v:.3g}' for v in by(sub, 'lr', t)[1]], slope(sub, 'lr', t))
    at = lambda lr: [r['n'] for r in sub if r['lr'] == lr]
    print('index at 2.4e-3 over 4.8e-3:', ratio(at(2.4e-3), at(4.8e-3)), '| at 4.8e-3 over 9.6e-3:', ratio(at(4.8e-3), at(9.6e-3)), '| at 6e-4 over 9.6e-3:', ratio(at(6e-4), at(9.6e-3)))
    print('runs at 4.8e-3:', sorted(round(v) for v in at(4.8e-3)), 'at 2.4e-3:', sorted(round(v) for v in at(2.4e-3)), 'at 9.6e-3:', sorted(round(v, 1) for v in at(9.6e-3)), 'at 6e-4:', sorted(round(v) for v in at(6e-4)))
    for lr in lrs: print(f'spread over seeds at {lr:g}: {max(at(lr)) / min(at(lr)):.2f}x')
    for lr in (6e-4, 4.8e-3): print(f'371M over 90M at {lr:g}:', ratio(*[[r['n'] for r in rs if r['size'] == z and r['lr'] == lr] for z in ('371M', '90M')]))
    for z in ('90M', '371M'): print(f'{z} index at 2.4e-3 over 4.8e-3:', ratio(*[[r['n'] for r in rs if r['size'] == z and r['lr'] == lr] for lr in (2.4e-3, 4.8e-3)]))
    mean = lambda k: [f"{np.mean([r[k] for r in sub if r['lr'] == lr and r[k] is not None]):.2f}" for lr in lrs]
    for t in ('verb', 'capital'):  # the two tasks whose curves level off below one: the count to half of the height reached
        for r in sub:
            us = [r['curves'].get(f'{t}/t{s}/src') for s in range(4)]
            r[t + '_cap'], r[t + '_top'] = (gmean([k_cap(u) for u in us]), np.mean([top(u) for u in us])) if passes(us) else (None, None)
            r[t + '_none'] = sum(not u['k50'] == u['k50'] for u in us)
        print(f'153M {t} to half of the height reached:', [f'{v:.3g}' for v in by(sub, 'lr', t + '_cap')[1]], slope(sub, 'lr', t + '_cap'), '| height reached', mean(t + '_top'),
              '| units without a k50', [sum(r[t + '_none'] for r in sub if r['lr'] == lr) for lr in lrs])
    for r in sub:  # the fact task in directions (two template seeds), and the share of a task that the first direction of every layer carries
        us = [r['measure'].get(f'capital/t{s}/src') for s in range(2)]
        r['f_ceiling'], r['f_dcap'], r['f_one'] = (np.mean([min(min(u['dirs']['full']), 1) for u in us]), gmean([k_cap(u['dirs']) for u in us]), np.mean([min(u['dirs']['one']) for u in us])) if passes(us) else (None,) * 3
        for t in RULES: r[t + '_one'] = np.mean([min(r['measure'][f'{t}/t{s}/src']['dirs']['one']) for s in range(2)])
    print('153M fact in directions: ceiling', mean('f_ceiling'), '| to half of the height reached', [f'{v:.3g}' for v in by(sub, 'lr', 'f_dcap')[1]], '| first direction of every layer', mean('f_one'))
    for t in RULES: print(f'153M {t}: first direction of every layer', mean(t + '_one'))


def label(ax, x, y, s, color, dx=4, dy=0, **kw):
    ax.annotate(s, (x, y), xytext=(dx, dy), textcoords='offset points', color=color, fontsize=SMALL, va='center', **kw)


def logx(ax, ticks, fmt='{:g}'):
    ax.set_xscale('log'); ax.set_xticks(ticks); ax.set_xticklabels([fmt.format(t) for t in ticks]); ax.minorticks_off()


def logy(ax, ticks):
    ax.set_yscale('log'); ax.set_yticks(ticks); ax.set_yticklabels([f'{t:g}' for t in ticks]); ax.minorticks_off()


def sci(x):
    m, e = f'{x:.1e}'.split('e'); m = m.rstrip('0').rstrip('.')
    return rf'${m}\times10^{{{int(e)}}}$' if m != '1' else rf'$10^{{{int(e)}}}$'


def summary(rs, grid):
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.35), gridspec_kw=dict(wspace=0.3, left=0.075, right=0.985, top=0.9, bottom=0.17))
    for size, c, name in (('90M', AQUA, '90M'), ('153M', BLUE, '153M'), ('371M', ORANGE, '371M')):
        sub = [r for r in rs if r['size'] == size]
        a.scatter([r['lr'] for r in sub], [r['n'] for r in sub], s=8, color=c, alpha=0.5, linewidths=0, zorder=2)
        x, y = by(sub, 'lr', 'n'); a.plot(x, y, '-o', color=c, zorder=3); print('neurons', size, [f'{v:.3g}' for v in y])
        label(a, x[0], y[0], name, c, dx=-5, ha='right')
        x, y = by(sub, 'lr', 'd'); a.plot(x, y, '--o', color=c, mfc='white', lw=1.1, ms=3.5, zorder=3); print('directions', size, [f'{v:.3g}' for v in y])
        print('  slopes on ln learning rate: neurons', slope(sub, 'lr', 'n'), '| directions', slope(sub, 'lr', 'd'))
    a.text(5.2e-4, 36, 'neurons', color=MUTED, fontsize=SMALL); a.text(5.2e-4, 8.3, 'directions', color=MUTED, fontsize=SMALL)
    logx(a, [6e-4, 1.2e-3, 2.4e-3, 4.8e-3, 9.6e-3]); a.set_xticklabels(['0.0006', '0.0012', '0.0024', '0.0048', '0.0096'])
    logy(a, [1, 3, 10, 30, 100, 300]); a.set_ylim(1.2, 420); a.set_xlim(3.3e-4, 1.25e-2)
    a.set_xlabel('peak learning rate'); a.set_title('Our models: neurons and directions a rule needs', loc='left', color=INK)
    for lam, c in zip((0, 0.1, 0.6, 1), DECAY):
        sub = [m for m in grid if m['lam'] == lam]; x, y = by(sub, 'eta', 'n'); b.plot(x, y, '-o', color=c, zorder=3)
        print('grid', lam, [f'{v:.3g}' for v in y]); label(b, x[-1], y[-1], rf'$\lambda={lam:g}$', c, dx=5, dy=-3 if lam == 0 else 0)  # clear of the gridline at 30
    logx(b, [2e-4, 4e-4, 8e-4, 1.6e-3, 3.2e-3]); b.set_xticklabels(['0.0002', '0.0004', '0.0008', '0.0016', '0.0032'])
    logy(b, [30, 100, 300, 1000]); b.set_xlim(1.7e-4, 6.2e-3)
    b.set_xlabel('peak learning rate'); b.set_title('Public OLMo-2 grid: neurons a rule needs', loc='left', color=INK)
    fig.savefig(os.path.join(OUT, 'summary.pdf'), metadata={'CreationDate': None}); plt.close(fig)


def curves(rs):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), sharey=True, gridspec_kw=dict(wspace=0.08, left=0.085, right=0.86, top=0.89, bottom=0.2))
    sub = [r for r in rs if r['size'] == '153M']; lrs = sorted({r['lr'] for r in sub}); ks = [2 ** i for i in range(0, 13)]
    names = dict(dn='Determiner', gender='Gender', bracket='Bracket')
    for ax, t in zip(axes, RULES):
        for lr, c in zip(lrs, RAMP):
            us = [r['curves'][f'{t}/t{s}/src'] for r in sub if r['lr'] == lr for s in range(4)]
            y = [np.mean([min(u['curve'][str(k)]) for u in us]) for k in ks]; ax.plot(ks, y, '-', color=c, lw=1.4, label=f'{lr:.4f}')
            print('curve', t, lr, ' '.join(f'{k}:{v:.2f}' for k, v in zip(ks, y) if k in (4, 16, 64, 256)))
        ax.axhline(0.5, color=INK, lw=0.7, ls=(0, (4, 3)), zorder=2.5)
        logx(ax, [1, 16, 256, 4096]); ax.set_ylim(0, 1.13); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xlabel('neurons intervened on'); ax.set_title(names[t], loc='left', color=INK)
    axes[0].set_ylabel('min(necessity, sufficiency)')
    leg = axes[-1].legend(title='peak\nlearning rate', loc='center left', bbox_to_anchor=(1.03, 0.5), frameon=False, handlelength=1.2, labelspacing=0.3, borderaxespad=0, title_fontsize=SMALL)
    leg._legend_box.align = 'left'; plt.setp(leg.get_texts(), color=MUTED); plt.setp(leg.get_title(), color=MUTED)
    fig.savefig(os.path.join(OUT, 'curves.pdf'), metadata={'CreationDate': None}); plt.close(fig)


def recipes(length, opt):
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.4), gridspec_kw=dict(wspace=0.28, left=0.075, right=0.985, top=0.9, bottom=0.19))
    for size, c in (('0.5B', BLUE), ('1B', ORANGE)):
        sub = [m for m in length if m['size'] == size and m['kind'] == 'length']; x, y = by(sub, 'tokens', 'n'); a.plot(x, y, '-o', color=c, zorder=3)
        print('length', size, [f'{v:.3g}' for v in y]); label(a, x[-1], y[-1], size, c, dx=5)
        for m in length:
            if m['size'] == size and m['kind'] == 'seed': a.plot([m['tokens']], [m['n']], 'o', color=c, mfc='white', zorder=4); print('second run', size, f"{m['n']:.3g}")
    logx(a, [10, 20, 40, 80, 160, 320]); logy(a, [30, 100, 300]); a.set_xlim(8, 520); a.set_ylim(30, 480)
    a.set_xlabel('training tokens (billions)'); a.set_title('EvoLM series: neurons a rule needs', loc='left', color=INK)
    for fam, c, name in (('adam', BLUE, 'Adam family'), ('matrix', ORANGE, 'matrix family')):
        sub = [m for m in opt if m['fam'] == fam]
        b.scatter([m['tok'] * (0.94 if fam == 'adam' else 1.06) for m in sub], [m['n'] for m in sub], s=11, color=c, alpha=0.45, linewidths=0, zorder=2)
        x, y = by(sub, 'tok', 'n'); b.plot(x, y, '-o', color=c, zorder=3); print('optimizers', fam, [f'{v:.3g}' for v in y]); label(b, x[-1], y[-1], name, c, dx=5)
    logx(b, [2, 5, 10, 21, 42]); logy(b, [30, 100, 300]); b.set_xlim(1.6, 190); b.set_ylim(20, 620)
    b.set_xlabel('training tokens (billions)'); b.set_title('Optimizer models: neurons a rule needs', loc='left', color=INK)
    fig.savefig(os.path.join(OUT, 'recipes.pdf'), metadata={'CreationDate': None}); plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    rs = ours()
    public = []
    for repo, kind, size, eta, lam, tokens in lines('public/models.txt'):
        d = load(os.path.join(EXP, 'public/results', repo.replace('/', '__') + '.json'), repo)
        public.append(dict(repo=repo, kind=kind, size=size, eta=float(eta), lam=float(lam), tokens=float(tokens), n=index(d, range(4), k_cap)))
    opt = []
    for repo, name, fam, tok, *_ in lines('optimizers/models.txt'):
        d = load(os.path.join(EXP, 'optimizers/results', repo.replace('/', '__') + '.json'), repo)
        opt.append(dict(repo=repo, opt=name, fam=fam, tok=int(tok), n=index(d, range(2), lambda u: u['k50'])))
    numbers(rs)
    summary(rs, [m for m in public if m['kind'] == 'grid'])
    curves(rs)
    recipes([m for m in public if m['kind'] in ('length', 'seed')], opt)
