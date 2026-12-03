# A third model size (90M parameters): the rules of experiments/small/README.md.
# Reads the runs of experiments/small/results/ (NAME = d576_sSEED_wd0.1_lrETA: logs and the instance's scores of SVA and
# greater-than; tasks/NAME.json: the nine tasks of experiments/tasks/, written by score_stored.py with SIZE=small), the
# 371M runs of experiments/size/results/ and the 153M runs at lambda = 0.1 (experiments/mechanism/efflr_runs.py with EDGE=1).
# Writes experiments/small/results/small.md and experiments/small/figures/small.{pdf,png}.
# Measures: experiments/size/measures.py. Rule index: geometric mean of k on dn, gender, bracket and greater-than. If a
# rule task fails the gate or has no k50 in one of the new runs, the index is taken over the other rule tasks, in every
# run of the three sizes, and the output says so.
# Usage (repo root): python experiments/small/analyze.py
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'size'))
from measures import FINAL, NEW, RULE, FACT, NAMES, KEYS, fmt, eta, gmean, tq, finished, reference      # noqa: E402

R = os.path.join(HERE, 'results')
SIZES = ('90M', '153M', '371M')
NONEMB = {'90M': 31861440, '153M': 75516672, '371M': 254846592}        # parameters outside the embeddings
NEURONS = {'90M': 13824, '153M': 24576, '371M': 55296}                  # MLP neurons
out = []
say = lambda s='': out.append(s)
head = lambda first, cols: (say('| ' + ' | '.join((first,) + tuple(cols)) + ' |'), say('|---|' + '---|' * len(cols)))

new, absent = finished(R, 'd576')
runs = {'90M': new, '153M': reference(), '371M': finished(os.path.join(HERE, '..', 'size', 'results'), 'd1152')[0]}
for z in SIZES:
    for r in runs[z]: r['size'] = z
rule = tuple(t for t in RULE if all(t in r for r in new)) if new else RULE
for r in sum(runs.values(), []):
    if rule and all(t in r for t in rule): r['idx'] = gmean([r[t] for t in rule])
    if all(t in r for t in ('dn', 'bracket', 'gt')): r['idx3'] = gmean([r[t] for t in ('dn', 'bracket', 'gt')])
SHARED = sorted({r['lr'] for r in runs['371M']})                        # the learning rates the three sizes have in common: those of the 371M runs
lrs = sorted({r['lr'] for r in new})
shared = {z: [r for r in runs[z] if r['lr'] in SHARED] for z in SIZES}
have = lambda rs, k: [r[k] for r in rs if k in r]
at = lambda rs, lr: sorted((r for r in rs if r['lr'] == lr), key=lambda r: r['seed'])
cell = lambda rs, lr, k: gmean(have(at(rs, lr), k)) if have(at(rs, lr), k) else None
show = lambda s: '—' if s is None else f'{s[0]:+.2f} ({s[1]:+.2f} to {s[2]:+.2f}; {s[3]} runs)'
num = lambda v: '—' if v is None else fmt(v)


def ols(X, y):
    X, y = np.asarray(X, float), np.asarray(y, float); c = np.linalg.lstsq(X, y, rcond=None)[0]
    df = len(y) - X.shape[1]; res = y - X @ c
    return c, np.sqrt(np.diag(res @ res / df * np.linalg.inv(X.T @ X))), df


def slope(rs, k):
    """Slope of ln k on ln eta, its 95% interval and the number of runs; None with fewer than four runs or one learning rate."""
    rs = [r for r in rs if k in r]
    if len(rs) < 4 or len({r['lr'] for r in rs}) < 2: return None
    c, s, df = ols([[1, np.log(r['lr'])] for r in rs], [np.log(r[k]) for r in rs]); h = tq(df) * s[1]
    return float(c[1]), float(c[1] - h), float(c[1] + h), len(rs)


def gap(a, b, k):
    """Slope of ln k on ln eta in runs a minus that in runs b, with its 95% interval, from one fit of both; None if either has no slope."""
    if not slope(a, k) or not slope(b, k): return None
    rs = [(r, 1) for r in a if k in r] + [(r, 0) for r in b if k in r]
    c, s, df = ols([[1, z, np.log(r['lr']), z * np.log(r['lr'])] for r, z in rs], [np.log(r[k]) for r, _ in rs]); h = tq(df) * s[3]
    return float(c[3]), float(c[3] - h), float(c[3] + h)


def trend(k):
    """How the slope of ln k on ln eta changes with model size, over the runs of the three sizes at the shared learning rates:
    ln k = a(size) + (b + c x) ln eta, with x = ln(parameters outside the embeddings / those of the 153M model).
    Returns c, its 95% interval and the number of runs; None unless every size has a slope."""
    if not all(slope(shared[z], k) for z in SIZES): return None
    rs = [r for z in SIZES for r in shared[z] if k in r]
    x = lambda r: np.log(NONEMB[r['size']] / NONEMB['153M'])
    c, s, df = ols([[r['size'] == z for z in SIZES] + [np.log(r['lr']), x(r) * np.log(r['lr'])] for r in rs], [np.log(r[k]) for r in rs]); h = tq(df) * s[-1]
    return float(c[-1]), float(c[-1] - h), float(c[-1] + h), len(rs)


gapshow = lambda g: '—' if g is None else f'{g[0]:+.2f} ({g[1]:+.2f} to {g[2]:+.2f})'


def step(k):
    """Slope at 153M minus slope at 90M over every learning rate the two sizes share, from one fit of both: (difference, low, high), the learning rates."""
    both = sorted({r['lr'] for r in new if k in r} & {r['lr'] for r in runs['153M'] if k in r})
    return gap([r for r in runs['153M'] if r['lr'] in both], [r for r in new if r['lr'] in both], k), both


def verdict(k):
    """Rules 2 and 3. (a) the interval of c is below zero and the three slopes are in the order of the sizes;
    (b) the step from 90M to 153M is resolved by itself: the interval of the 153M slope minus the 90M slope is below zero."""
    t, sl, (g, _) = trend(k), {z: slope(shared[z], k) for z in SIZES}, step(k)
    if not t or not g: return 'No verdict: a size has no slope.'
    ordered = sl['90M'][0] > sl['153M'][0] > sl['371M'][0]
    if g[2] < 0 and t[2] < 0: return '**Holds at each step** (rule b: the slope at 153M is steeper than at 90M, with the interval of the difference below zero; and the interval of c is below zero).'
    if g[1] > 0: return '**Against a trend:** the slope at 90M is steeper than at 153M, with the interval of the difference above zero.'
    if t[2] < 0 and ordered: return '**In the order of the sizes, the lower step not resolved** (rule a: the interval of c is below zero and the three slopes are in order; the difference between 90M and 153M has zero in its interval).'
    if t[2] < 0: return '**No trend shown:** the interval of c is below zero, which the 371M runs carry, but the slope at 90M is not flatter than at 153M.'
    return '**No trend shown:** the interval of c contains zero.'


say('# A third model size (90M parameters)')
say()
say(f"{len(new)} runs at 90M parameters and λ = 0.1. Reference: {len(runs['153M'])} runs at 153M and {len(runs['371M'])} at 371M, both at λ = 0.1. "
    f"The learning rates the three sizes share: {', '.join(eta(x) for x in SHARED)} ({', '.join(str(len(shared[z])) + ' runs at ' + z for z in SIZES)}). "
    f'Final checkpoint (step {FINAL}). Rule index: geometric mean of k on {", ".join(NAMES[t] for t in rule)}.')
if tuple(rule) != RULE: say(); say(f'**The rule index leaves out {", ".join(NAMES[t] for t in RULE if t not in rule)}**, which fails the gate or has no k50 in at least one new run; the other sizes use the same tasks.')
for a in absent: say(); say('Not in the analysis: ' + a + '.')
if new:
    say()
    say('## The runs')
    say()
    head('run', ('final loss',) + tuple(NAMES[k] for k in KEYS) + ('fact ceiling',))
    for r in sorted(new, key=lambda r: (r['lr'], r['seed'])):
        say(f"| `{r['name']}` | {r['loss']:.4f} | " + ' | '.join(fmt(r[k]) if k in r else '—' for k in KEYS) + (f" | {r['ftop']:.2f} |" if 'ftop' in r else ' | — |'))
    say()
    say('Lowest accuracy over the four template seeds (clean and corrupted prompts):')
    say()
    head('run', NEW)
    for r in sorted(new, key=lambda r: (r['lr'], r['seed'])):
        say(f"| `{r['name']}` | " + ' | '.join(f"{r['acc'][t]:.2f}" if t in r['acc'] else '—' for t in NEW) + ' |')
    for r in new:
        if r['bad']: say(); say(f"`{r['name']}`: " + '; '.join(r['bad']) + '.')
    say()
    say('## By learning rate, the three sizes')
    say()
    say('Means over the runs of a cell (geometric for the neuron counts); the number of runs in brackets.')
    say()
    for k, label, f in (('loss', 'final loss', lambda v: f'{v:.4f}'), ('idx', 'rule index', fmt), ('fidx_c', 'fact index (k_cap)', fmt), ('ftop', 'fact ceiling', lambda v: f'{v:.2f}')):
        agg = gmean if k in ('idx', 'fidx_c') else (lambda v: float(np.mean(v)))
        head(label, tuple(f'η = {eta(lr)}' for lr in sorted(set(lrs) | set(SHARED))))
        for z in SIZES:
            say(f'| {z} | ' + ' | '.join((f"{f(agg(have(at(runs[z], lr), k)))} ({len(have(at(runs[z], lr), k))})" if have(at(runs[z], lr), k) else '—') for lr in sorted(set(lrs) | set(SHARED))) + ' |')
        say()
    say('Rule index as a share of the MLP neurons (13,824, 24,576 and 55,296): '
        + '; '.join(f'η = {eta(lr)}: ' + ', '.join(f"{100 * cell(runs[z], lr, 'idx') / NEURONS[z]:.2f}%" if cell(runs[z], lr, 'idx') else '—' for z in SIZES) for lr in SHARED) + ' (90M, 153M, 371M).')

    # ---- rule 1
    say()
    say('## 1. Does the rule circuit shrink with the learning rate at 90M?')
    say()
    s1 = slope(shared['90M'], 'idx')
    say(f"Slope of ln(rule index) on ln η over the new runs at the shared learning rates: **{show(s1)}**.")
    say()
    if s1: say(f"**{'Holds' if s1[2] < 0 else 'Does not hold'}** (rule: the 95% interval is below zero)."); say()
    say(f"Over every learning rate of the new runs: {show(slope(new, 'idx'))}. At 153M over the same learning rates: {show(slope([r for r in runs['153M'] if r['lr'] in lrs], 'idx'))}.")
    say()
    order = sorted((r for r in new if 'idx' in r), key=lambda r: r['idx'], reverse=True)
    say('The new runs from the largest rule index to the smallest: ' + ', '.join(f"η = {eta(r['lr'])} (seed {r['seed']}, {fmt(r['idx'])})" for r in order)
        + ('. They are in the order of the learning rate.' if [r['lr'] for r in order] == sorted(r['lr'] for r in order) else '. They are not in the order of the learning rate.'))

    # ---- rules 2 and 3: the trend with size
    for n, k, title in ((2, 'idx', 'Does the slope of the rule circuit steepen with model size?'), (3, 'fidx_c', 'Do fact circuits follow the learning rate more in larger models?')):
        say()
        say(f'## {n}. {title}')
        say()
        sl = {z: slope(shared[z], k) for z in SIZES}
        say(f"Slope of ln({NAMES[k]}) on ln η at the shared learning rates: " + '; '.join(f'{z} {show(sl[z])}' for z in SIZES) + '.')
        say()
        t = trend(k)
        say(f"One fit of the three sizes, ln k = a(size) + (b + c·x)·ln η with x = ln(parameters outside the embeddings, relative to 153M): "
            f"**c = {show(t)}**" + (f'. Per doubling of the parameters the slope changes by {t[0] * np.log(2):+.2f}.' if t else '.'))
        say()
        g, both = step(k)
        say(f"The step from 90M to 153M by itself: slope at 153M minus slope at 90M over the learning rates the two share ({', '.join(eta(x) for x in both)}): **{gapshow(g)}**.")
        say()
        say(verdict(k))
        say()
        say(f"Differences between pairs at the shared learning rates, each from one fit of the two: 153M minus 90M {gapshow(gap(shared['153M'], shared['90M'], k))}; "
            f"371M minus 153M {gapshow(gap(shared['371M'], shared['153M'], k))}; 371M minus 90M {gapshow(gap(shared['371M'], shared['90M'], k))}.")
        if k == 'idx':
            say()
            say(f"Without gender (no rule): slopes " + '; '.join(f"{z} {show(slope(shared[z], 'idx3'))}" for z in SIZES) + f"; c = {show(trend('idx3'))}.")
        else:
            say()
            say('Fact ceiling by learning rate: ' + '; '.join(f'{z} ' + ', '.join(f"{np.mean(have(at(runs[z], lr), 'ftop')):.2f}" if have(at(runs[z], lr), 'ftop') else '—' for lr in SHARED) for z in SIZES)
                + f" (η = {', '.join(eta(x) for x in SHARED)}).")

    # ---- rule 4: is it the loss, at 90M
    full = [lr for lr in lrs if len(have(at(new, lr), 'idx')) >= 2]
    if len(full) >= 2:
        lo, hi = full[-2], full[-1]
        a, b = at(new, lo), at(new, hi)
        say()
        say('## 4. Is it the loss, at 90M? The two highest learning rates')
        say()
        seeds = sorted({r['seed'] for r in a} & {r['seed'] for r in b}); la, lb = {r['seed']: r for r in a}, {r['seed']: r for r in b}
        dl = [lb[s]['loss'] - la[s]['loss'] for s in seeds]
        ia, ib = have(a, 'idx'), have(b, 'idx'); below = max(ib) < min(ia); worse = bool(dl) and all(d > 0 for d in dl)
        say(f'**η = {eta(lo)} against η = {eta(hi)}.** Final loss at η = {eta(hi)} minus that at η = {eta(lo)}, by seed: ' + ', '.join(f'{d:+.4f} (seed {s})' for d, s in zip(dl, seeds)) + '.')
        say()
        say(f"Rule index: {', '.join(fmt(x) for x in ia)} at η = {eta(lo)} and {', '.join(fmt(x) for x in ib)} at η = {eta(hi)}; ratio of the geometric means {gmean(ia) / gmean(ib):.2f}×. "
            f"Every run at the higher learning rate is {'below' if below else 'not below'} every run at the lower one.")
        say()
        say(f"Condition (the loss is worse at the higher learning rate in every seed): {'met' if worse else 'not met'}. "
            + (f"**{'Holds' if below else 'Does not hold'}** (rule: every run at the higher learning rate has a smaller rule index than every run at the lower one)." if worse
               else 'The comparison is reported without a verdict.'))

    # ---- by task
    say()
    say('## 5. By task (no rule)')
    say()
    say('Slope of ln k on ln η at the shared learning rates, and how it changes with size (c of the fit of section 2).')
    say()
    head('measure', SIZES + ('c',))
    for k in KEYS[:1] + ('idx3',) + KEYS[1:] + tuple(t + '_c' for t in FACT):
        nm = NAMES.get(k, 'rule index without gender' if k == 'idx3' else k[:-2] + ' (k_cap)')
        say(f'| {nm} | ' + ' | '.join(show(slope(shared[z], k)) for z in SIZES) + f' | {show(trend(k))} |')
    say()
    say('Geometric mean by learning rate (90M, then 153M and 371M in brackets):')
    say()
    head('measure', tuple(f'η = {eta(lr)}' for lr in lrs))
    for k in KEYS:
        say(f'| {NAMES[k]} | ' + ' | '.join(f"{num(cell(new, lr, k))} ({num(cell(runs['153M'], lr, k))}, {num(cell(runs['371M'], lr, k))})" for lr in lrs) + ' |')

    # ---- added after the results: what the verdicts above depend on. No rule was set for any of this.
    THS = (0.3, 0.4, 0.5, 0.6)
    ref4 = [r for r in runs['153M'] if r['lr'] in lrs]
    say()
    say('## 6. Added after the results (no rule)')
    say()
    say('**The step from 90M to 153M under other choices.** Slope at 153M minus slope at 90M, over the four learning rates the two share and over the three all sizes share:')
    say()
    head('measure', ('90M, four η', '153M, four η', 'difference, four η', 'difference, three η'))
    for k, nm in (('idx', 'rule index'), ('idx3', 'rule index without gender')) + tuple((t, NAMES[t]) for t in RULE) + (('pp', 'SVA-PP'), ('rc', 'SVA-RC')) + tuple((f'r3@{th}', f'dn, gender, bracket at threshold {th}') for th in THS):
        say(f"| {nm} | {show(slope(new, k))} | {show(slope(ref4, k))} | {gapshow(step(k)[0])} | {gapshow(gap(shared['153M'], shared['90M'], k))} |")
    say()
    say('dn, gender and bracket at other thresholds, slopes at the shared learning rates (90M, 153M, 371M) and c: '
        + '; '.join(f"{th}: " + ', '.join(f"{slope(shared[z], f'r3@{th}')[0]:+.2f}" for z in SIZES) + f", c = {gapshow(trend(f'r3@{th}')[:3])}" for th in THS) + '.')
    say()
    if len(full) >= 2:
        say(f"**Rule 4 without gender.** Index of dn, bracket and greater-than: {', '.join(fmt(x) for x in have(a, 'idx3'))} at η = {eta(lo)} and {', '.join(fmt(x) for x in have(b, 'idx3'))} at η = {eta(hi)}; "
            f"ratio {gmean(have(a, 'idx3')) / gmean(have(b, 'idx3')):.2f}×. gender by itself: {', '.join(fmt(x) for x in have(a, 'gender'))} and {', '.join(fmt(x) for x in have(b, 'gender'))}.")
        say()
    say('**The count against the size of the model, at each learning rate.** Geometric means, and the exponent p of count ∝ (MLP neurons)^p from a fit over the runs of the sizes that have the learning rate:')
    say()
    every = sorted(set(lrs) | set(SHARED))

    def grow(k, lr):
        rs = [r for z in SIZES for r in at(runs[z], lr) if k in r]
        if len({r['size'] for r in rs}) < 2 or len(rs) < 4: return '—'
        c, s, df = ols([[1, np.log(NEURONS[r['size']])] for r in rs], [np.log(r[k]) for r in rs]); h = tq(df) * s[1]
        return f"{c[1]:+.2f} ({c[1] - h:+.2f} to {c[1] + h:+.2f})"
    for k, nm in (('idx', 'rule index'), ('idx3', 'rule index without gender'), ('pp', 'SVA-PP'), ('fidx_c', 'fact index (k_cap)')):
        head(nm, tuple(f'η = {eta(lr)}' for lr in every))
        for z in SIZES: say(f'| {z} | ' + ' | '.join(num(cell(runs[z], lr, k)) for lr in every) + ' |')
        say('| exponent p | ' + ' | '.join(grow(k, lr) for lr in every) + ' |')
        say()
    say('**The fact circuits at fixed thresholds.** Geometric mean over capital, language and city of the smallest k at which the curve reaches the threshold (runs with a value in brackets):')
    say()
    for th in THS[:3]:
        k = f'f3@{th}'
        head(f'threshold {th}', tuple(f'η = {eta(lr)}' for lr in every))
        for z in SIZES: say(f'| {z} | ' + ' | '.join(f"{num(cell(runs[z], lr, k))} ({len(have(at(runs[z], lr), k))})" if have(at(runs[z], lr), k) else '—' for lr in every) + ' |')
        say()
        say(f"Slopes at the shared learning rates: " + '; '.join(f'{z} {show(slope(shared[z], k))}' for z in SIZES) + f". c = {show(trend(k))}. 153M minus 90M over four learning rates: {gapshow(step(k)[0])}.")
        say()
    say('**The fact ceiling** (mean over the three fact tasks), by run: ' + '; '.join(f'{z} ' + ', '.join(f"η = {eta(lr)}: " + '/'.join(f"{r['ftop']:.2f}" for r in at(runs[z], lr) if 'ftop' in r) for lr in sorted({r['lr'] for r in runs[z]})) for z in SIZES) + '.')
    say()
    say('Slope of ln(fact ceiling) on ln η over every run of a size: ' + '; '.join(f'{z} {show(slope(runs[z], "ftop"))}' for z in SIZES) + '.')
    say()

    def spread(rs):
        res, cells = [], 0
        for lr in sorted({r['lr'] for r in rs}):
            v = np.log(have(at(rs, lr), 'idx'))
            if len(v) > 1: res += list(v - v.mean()); cells += 1
        return float(np.sqrt(np.sum(np.square(res)) / (len(res) - cells)))
    say('**Spread between seeds:** standard deviation of ln(rule index) within a cell: ' + ', '.join(f'{spread(runs[z]):.2f} at {z}' for z in SIZES) + '.')

text ='\n'.join(out) + '\n'
os.makedirs(R, exist_ok=True)
open(os.path.join(R, 'small.md'), 'w').write(text)
print(text)
if not new: sys.exit(0)

# ---- figure: the final loss and the circuit sizes against the peak learning rate, for the three model sizes at lambda = 0.1
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

STYLE = {'90M': ('#eb6834', '^'), '153M': ('#2a78d6', 'o'), '371M': ('#1f9d6b', 's')}       # 153M and 371M as in experiments/size; each size has its own marker
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 10, 'axes.titlelocation': 'left'})
fig, ax = plt.subplots(2, 4, figsize=(13, 6.6), sharex=True)
PAN = (('loss', 'final loss (nats)'), ('idx', 'rule index'), ('pp', 'SVA-PP'), ('fidx_c', 'fact index (k_cap)'),
       ('dn', 'dn'), ('gender', 'gender'), ('bracket', 'bracket'), ('gt', 'greater-than'))
plain = FuncFormatter(lambda v, _: f'{v:g}')
for a, (k, title) in zip(ax.flat, PAN):
    for i, z in enumerate(SIZES):
        rs, (col, mk) = runs[z], STYLE[z]
        xs = sorted({r['lr'] for r in rs if k in r})
        a.scatter([r['lr'] for r in rs if k in r], [r[k] for r in rs if k in r], s=14, color=col, alpha=0.45, linewidths=0, zorder=2 + 2 * i, marker=mk)
        agg = (lambda v: float(np.mean(v))) if k == 'loss' else gmean
        a.plot(xs, [agg(have(at(rs, x), k)) for x in xs], color=col, lw=1.4, marker=mk, ms=6, mec='white', mew=1, zorder=3 + 2 * i)
    a.set_title(title, pad=8); a.set_xscale('log'); a.grid(True, which='major', color='#e6e6e6', lw=0.6)
    a.set_xticks([6e-4, 1.2e-3, 2.4e-3, 4.8e-3, 9.6e-3]); a.set_xticklabels(['6e-4', '1.2e-3', '2.4e-3', '4.8e-3', '9.6e-3'], fontsize=7.5); a.xaxis.set_minor_formatter(NullFormatter())
    if k != 'loss':
        a.set_yscale('log'); a.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5))); a.yaxis.set_major_formatter(plain); a.yaxis.set_minor_formatter(NullFormatter())
for a in ax[1]: a.set_xlabel('peak learning rate η')
ax[0, 0].set_ylabel('nats'); ax[0, 1].set_ylabel('neurons'); ax[1, 0].set_ylabel('neurons')
ax[0, 0].legend(handles=[Line2D([], [], marker=STYLE[z][1], color=STYLE[z][0], label=f'{z} parameters') for z in reversed(SIZES)], frameon=False, fontsize=8, loc='upper right')
fig.suptitle('Final loss and circuit size against the peak learning rate at three model sizes, λ = 0.1. Small marks are runs, large marks cell means.\n'
             f'Rule index: {", ".join(NAMES[t] for t in rule)}. Fact index: capital, language, city.', x=0.01, ha='left', fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.97))
FIG = os.path.join(HERE, 'figures'); os.makedirs(FIG, exist_ok=True)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, f'small.{ext}'), dpi=150, metadata={'CreationDate': None} if ext == 'pdf' else None)
