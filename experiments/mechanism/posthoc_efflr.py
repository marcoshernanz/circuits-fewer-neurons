# Post hoc analysis of experiment 3 (not among the outcomes fixed before the runs): which training quantity does the
# size of the SVA circuit follow? The candidates are the peak learning rate eta, the decay dose (the integral of
# eta*lambda), the final validation loss, and the summed effective learning rate
#     C = sum over steps of eta_t / ||W_t||     (W: the MLP matrices together, or every weight matrix).
# AdamW moves each weight by about eta per step whatever the gradient's scale, so eta/||W|| is the relative change of
# the weights in one step, and C is how far they have turned over training.
#
# Runs: seeds 1-5 of the grid, the switches and the warmup-stable-decay arm; same-lambda re-runs are left out (they are
# near copies of their originals). A switch run takes its parent's checkpoints up to the branch step.
# k50 is SVA-PP: at the final checkpoint the geometric mean over template seeds 0-3, at earlier checkpoints template
# seed 0, and only where SVA accuracy is at least 0.9.
#
# Sections: 1 fits over runs at the final checkpoint; 2 the cells in order of C; 3 grid cells with nearly the same C
# and a different lambda; 4 switch and schedule runs against the plain run of the same seed; 5 every checkpoint.
# Usage (repo root): python experiments/mechanism/posthoc_efflr.py [RESULTS_DIR]
# Writes RESULTS_DIR/posthoc_efflr.md and figures/efflr.{pdf,png}.
import math, os
import numpy as np
from efflr_runs import HERE, R, FINAL, FIRST, MLP, gmean, tq, load, summed, runs, cells, const, fit, spearman

out = []
say = lambda s='': out.append(s)

PRED = (('ln eta', lambda r, s: math.log(r['lr'])), ('ln dose (integral of eta*lambda)', lambda r, s: math.log(r['dose'])),
        ('ln C, MLP matrices', lambda r, s: math.log(r['C'][s])), ('ln C, all matrices', lambda r, s: math.log(r['Ctot'][s])),
        ('validation loss', lambda r, s: r['st'][s]['val_loss']))

say('# Experiment 3, post hoc: what does circuit size follow?')
say()
say(f'{len(runs)} runs in {len(cells)} cells. None of this was fixed before the runs. The standard errors treat runs as independent, which '
    'runs of one cell are not, so they are a rough guide.')
say()
say('## 1. Fits over runs at the final checkpoint')
say()
say('ln k50 = a + b x, one predictor at a time. The last two columns add ln lambda as a second predictor, over the '
    f'{len(const)} runs that keep one lambda throughout.')
say()
say('| predictor x | R2 | Spearman | b | R2 with ln lambda | coefficient of ln lambda |')
say('|---|---|---|---|---|---|')
y = np.log([r['k'] for r in runs.values()]); yc = np.log([r['k'] for r in const]); lc = np.log([r['lam'] for r in const])
for label, f in PRED:
    x = np.array([f(r, FINAL) for r in runs.values()]); r2, b, se = fit(y, x)
    r2c, bc, sec = fit(yc, np.array([f(r, FINAL) for r in const]), lc)
    say(f'| {label} | {r2:.2f} | {spearman(x, y):+.2f} | {b[1]:.2f} ± {se[1]:.2f} | {r2c:.2f} | {bc[2]:+.2f} ± {sec[2]:.2f} |')
x1 = np.array([math.log(r['C'][FINAL]) for r in runs.values()]); x2 = np.array([r['loss'] for r in runs.values()])
r2, b, se = fit(y, x1, x2)
say()
say(f'- ln C (MLP) and loss together: R2 {r2:.2f}, coefficients {b[1]:.2f} ± {se[1]:.2f} and {b[2]:.2f} ± {se[2]:.2f}. '
    f'The two are correlated at {np.corrcoef(x1, x2)[0, 1]:.2f}.')
for label, sel in (('grid runs', lambda r: r['kind'] == 'grid'), ('switch and WSD runs', lambda r: r['kind'] != 'grid')):
    rs = [r for r in runs.values() if sel(r)]; yy = np.log([r['k'] for r in rs])
    a = fit(yy, np.array([math.log(r['C'][FINAL]) for r in rs]))[0]; b_ = fit(yy, np.array([r['loss'] for r in rs]))[0]
    say(f'- {label} only ({len(rs)}): R2 {a:.2f} for ln C (MLP), {b_:.2f} for loss.')
_, bfit, _ = fit(y, x1)

say()
say('## 2. Cells in order of C')
say()
say('Means over seeds (k50: geometric mean). "k50 / fit" divides by the one-predictor fit on ln C (MLP) from section 1.')
say()
say('| cell | n | C (MLP) | final loss | k50 | k50 / fit |')
say('|---|---|---|---|---|---|')
mean = {c: dict(C=np.mean([r['C'][FINAL] for r in rs]), loss=np.mean([r['loss'] for r in rs]), k=gmean([r['k'] for r in rs]), n=len(rs),
                kind=rs[0]['kind'], lam=rs[0]['lam'], lr=rs[0]['lr']) for c, rs in cells.items()}
for c, m in sorted(mean.items(), key=lambda t: t[1]['C']):
    say(f"| {c} | {m['n']} | {m['C']:.4f} | {m['loss']:.4f} | {m['k']:.1f} | {m['k'] / math.exp(bfit[0] + bfit[1] * math.log(m['C'])):.2f} |")


def welch(a, b):
    """Ratio of geometric means a / b with a 95% Welch interval on the logs."""
    a, b = np.log(a), np.log(b); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); d = a.mean() - b.mean(); h = tq(df) * se
    return math.exp(d), math.exp(d - h), math.exp(d + h)


say()
say('## 3. Grid cells with nearly the same C and a different lambda')
say()
say('Every pair of cosine-schedule cells whose C (MLP) differ by less than 10%. Ratio: k50 at the lower lambda over k50 at the higher.')
say()
say('| lower lambda | higher lambda | C | final loss | k50 | ratio (95% Welch interval) |')
say('|---|---|---|---|---|---|')
g = sorted((c for c in cells if mean[c]['kind'] == 'grid'), key=lambda c: mean[c]['C'])
for i, a in enumerate(g):
    for b in g[i + 1:]:
        lo, hi = sorted((a, b), key=lambda c: mean[c]['lam'])
        if mean[a]['lam'] == mean[b]['lam'] or abs(math.log(mean[a]['C'] / mean[b]['C'])) > math.log(1.1): continue
        if min(mean[a]['n'], mean[b]['n']) < 2: continue
        rt, l, h = welch([r['k'] for r in cells[lo]], [r['k'] for r in cells[hi]])
        say(f"| {lo} | {hi} | {mean[lo]['C']:.4f}, {mean[hi]['C']:.4f} | {mean[lo]['loss']:.4f}, {mean[hi]['loss']:.4f} | "
            f"{mean[lo]['k']:.1f}, {mean[hi]['k']:.1f} | {rt:.2f} ({l:.2f}-{h:.2f}) |")


def paired(rs, ref):
    """Per seed, run against its reference: geometric-mean k50 ratio with a paired t interval, mean loss difference, C ratio."""
    d = np.log([r['k'] / ref(r)['k'] for r in rs]); h = tq(len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return (math.exp(d.mean()), math.exp(d.mean() - h), math.exp(d.mean() + h), int((d > 0).sum()), len(d),
            np.mean([r['loss'] - ref(r)['loss'] for r in rs]), gmean([r['C'][FINAL] / ref(r)['C'][FINAL] for r in rs]))


say()
say('## 4. Switch and schedule runs against the plain eta = 6e-4 run of the same seed')
say()
say('Loss and C move in opposite directions in these comparisons, or only one of them moves. "Predicts" names the quantity whose '
    'change has the sign of the change in k50 (lower loss or higher C should both mean a smaller circuit).')
say()
say('| run | against | n | k50 ratio (95% paired interval) | seeds above 1 | loss difference | C ratio | predicts |')
say('|---|---|---|---|---|---|---|---|')
plain = lambda lam: (lambda r: runs[f"s{r['seed']}_wd{lam:.1f}"])
for cell, lam in (('lambda 1 -> 0.1 at 2000', 1.0), ('lambda 1 -> 0.1 at 1250', 1.0), ('lambda 0.1 -> 1 at 2000', 0.1), ('lambda 0.1, WSD', 1.0),
                  ('lambda 0.1, WSD', 0.1), ('lambda 1, WSD', 1.0)):
    rt, l, h, up, n, dl, cr = paired(cells[cell], plain(lam))
    by_loss, by_c = (dl > 0) == (rt > 1), (cr < 1) == (rt > 1)
    who = 'both' if by_loss and by_c else 'C' if by_c else 'loss' if by_loss else 'neither'
    say(f'| {cell} | lambda {lam:g} | {n} | {rt:.2f} ({l:.2f}-{h:.2f}) | {up} of {n} | {dl:+.4f} | {cr:.2f} | {who} |')

say()
say(f'## 5. Every checkpoint from step {FIRST} on')
say()
pts = [(r, s) for r in runs.values() for s in sorted(r['st']) if s >= FIRST and s in r['k0']]
cpts = [(r, s) for r, s in pts if r['kind'] != 'switch']
y = np.log([r['k0'][s] for r, s in pts]); yc = np.log([r['k0'][s] for r, s in cpts]); lc = np.log([r['lam'] for r, s in cpts])
say(f'{len(pts)} checkpoints of {len(runs)} runs, k50 on template seed 0. Checkpoints of one run are far from independent, so R2 is a description only.')
say()
say('| predictor x at the checkpoint | R2 | b | R2 with ln lambda | coefficient of ln lambda |')
say('|---|---|---|---|---|')
for label, f in PRED[2:] + (('ln step', lambda r, s: math.log(s)),):
    r2, b, _ = fit(y, np.array([f(r, s) for r, s in pts])); r2c, bc, _ = fit(yc, np.array([f(r, s) for r, s in cpts]), lc)
    say(f'| {label} | {r2:.2f} | {b[1]:.2f} | {r2c:.2f} | {bc[2]:+.2f} |')
say()
say('k50 on template seed 0 (geometric mean over seeds), and validation loss, at four steps:')
say()
SHOW = (1000, 2000, 3000, FINAL)
say('| cell | ' + ' | '.join(f'k50 at {s}' for s in SHOW) + ' | ' + ' | '.join(f'loss at {s}' for s in SHOW) + ' |')
say('|---|' + '---|' * (2 * len(SHOW)))
for c in g:
    rs = cells[c]
    kk = [f"{gmean([r['k0'][s] for r in rs]):.0f}" if all(s in r['k0'] for r in rs) else '—' for s in SHOW]
    ll = [f"{np.mean([r['st'][s]['val_loss'] for r in rs]):.3f}" for s in SHOW]
    say(f'| {c} | ' + ' | '.join(kk) + ' | ' + ' | '.join(ll) + ' |')

open(os.path.join(R, 'posthoc_efflr.md'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))

# ---- figure: circuit size against C and against loss, at the end (top) and through training (bottom)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

BLUE, ORANGE, GREY, INK = '#2a78d6', '#eb6834', '#8c8c8c', '#1a1a1a'       # as in analyze.py
color = lambda lam: {0.1: BLUE, 1.0: ORANGE}.get(lam, GREY)                # a switch run has the color of its second lambda
MARK = {'grid': 'o', 'switch': '^', 'wsd': 's'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 10, 'axes.titlelocation': 'left'})
fig, ax = plt.subplots(2, 2, figsize=(11, 8.4))
plain_num = FuncFormatter(lambda v, _: f'{v:g}')
for j, (key, xlabel) in enumerate((('C', 'Summed effective learning rate C = Σ η / ‖W_MLP‖'), ('loss', 'Validation loss'))):
    a = ax[0, j]
    for r in runs.values():
        a.scatter(r['C'][FINAL] if key == 'C' else r['loss'], r['k'], s=14, marker=MARK[r['kind']], color=color(r['lam']), alpha=0.35, linewidths=0)
    for c, m in mean.items():
        a.scatter(m[key], m['k'], s=62, marker=MARK[m['kind']], color=color(m['lam']), edgecolors='white', linewidths=1.2, zorder=3)
        if m['kind'] == 'grid' and m['lam'] in (0.5, 2.0):
            a.annotate(f"λ = {m['lam']:g}", (m[key], m['k']), xytext=(7, 4) if m['lam'] == 2 else (0, -14), textcoords='offset points',
                       ha='left' if m['lam'] == 2 else 'center', fontsize=8, color='#555555')
    a.set_title(f"Final SVA-PP k50 against {'C' if key == 'C' else 'validation loss'}")
    b = ax[1, j]
    for c, rs in cells.items():
        steps = [s for s in sorted(rs[0]['st']) if s >= 500 and all(s in r['k0'] and s in r['st'] for r in rs)]
        xs = [np.mean([r['C'][s] if key == 'C' else r['st'][s]['val_loss'] for r in rs]) for s in steps]
        b.plot(xs, [gmean([r['k0'][s] for r in rs]) for s in steps], color=color(rs[0]['lam']), lw=1.3, alpha=0.9,
               ls={'grid': '-', 'switch': '--', 'wsd': ':'}[rs[0]['kind']])
    b.set_title(f"k50 through training against {'C so far' if key == 'C' else 'validation loss'} (cell means)")
    for a_ in (a, b):
        a_.set_yscale('log'); a_.set_xlabel(xlabel); a_.set_ylabel('k50 (neurons)'); a_.grid(True, which='major', color='#e6e6e6', lw=0.6)
        a_.yaxis.set_major_formatter(plain_num); a_.yaxis.set_minor_formatter(NullFormatter()); a_.set_yticks([10, 20, 50, 100, 200])
        if key == 'C':
            a_.set_xscale('log'); a_.set_xticks([0.0025, 0.005, 0.01, 0.02, 0.04]); a_.xaxis.set_major_formatter(plain_num); a_.xaxis.set_minor_formatter(NullFormatter())
    if key == 'loss': b.set_xlim(3.14, 3.9)
    else: a.set_xlim(0.0055, 0.042)
handle = lambda **kw: Line2D([], [], **kw)
ax[0, 0].legend(handles=[handle(marker='o', ls='', color=BLUE, label='λ = 0.1'), handle(marker='o', ls='', color=ORANGE, label='λ = 1'),
                         handle(marker='o', ls='', color=GREY, label='λ = 0.5 or 2'), handle(marker='o', ls='', color=INK, label='cosine schedule'),
                         handle(marker='^', ls='', color=INK, label='λ switched (color: the second λ)'),
                         handle(marker='s', ls='', color=INK, label='warmup–stable–decay')], frameon=False, fontsize=8, loc='lower left')
ax[1, 0].legend(handles=[handle(color=INK, ls='-', label='cosine schedule'), handle(color=INK, ls='--', label='λ switched'),
                         handle(color=INK, ls=':', label='warmup–stable–decay')], frameon=False, fontsize=8, loc='lower left')
fig.tight_layout()
FIG = os.path.join(HERE, 'figures'); os.makedirs(FIG, exist_ok=True)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, f'efflr.{ext}'), dpi=150, metadata={'CreationDate': None} if ext == 'pdf' else None)
