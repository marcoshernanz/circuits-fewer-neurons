# A second model size: the rules of experiments/size/README.md.
# Reads the runs of experiments/size/results/ (NAME = d1152_sSEED_wd0.1_lrETA: logs and the instance's scores of SVA and
# greater-than; tasks/NAME.json: the nine tasks of experiments/tasks/, written by score_stored.py with SIZE=1) and, as the
# reference, the 153M runs at lambda = 0.1 (experiments/mechanism/efflr_runs.py with EDGE=1, experiments/tasks/results/).
# Writes experiments/size/results/size.md and experiments/size/figures/size.{pdf,png}.
# Measures as in experiments/edge/analyze.py: a run's k on a task is the geometric mean of k50 over template seeds 0-3, if
# accuracy is at least GATE on the clean and on the corrupted prompts on every template seed; greater-than is measured at
# half of its curve's maximum; verb and the fact tasks with k_cap (the smallest k where the curve reaches half of its
# ceiling, the ceiling counted as at most 1). Rule index: geometric mean of k on dn, gender, bracket and greater-than.
# If a rule task fails the gate or has no k50 in one of the new runs, the index is taken over the other rule tasks, in every
# run of both sizes, and the output says so.
# The reading and measuring of a run is in measures.py, shared with experiments/small/analyze.py.
# Usage (repo root): python experiments/size/analyze.py
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from measures import FINAL, GATE, NEW, RULE, FACT, NAMES, KEYS, THR, fmt, eta, gmean, fit, welch, tq, finished, reference      # noqa: E402

R = os.path.join(HERE, 'results')
SLOPE153 = -1.09                                         # ln(rule index) on ln(eta) over the 43 grid runs at 153M (experiments/edge/README.md)
out = []
say = lambda s='': out.append(s)
head = lambda first, cols: (say('| ' + ' | '.join((first,) + tuple(cols)) + ' |'), say('|---|' + '---|' * len(cols)))

big, absent = finished(R, 'd1152')
small = reference()                                      # the 153M runs at lambda = 0.1: every grid run, for the reference rows
rule = tuple(t for t in RULE if all(t in r for r in big)) if big else RULE
for r in big + small:
    if all(t in r for t in rule) and rule: r['idx'] = gmean([r[t] for t in rule])
lrs = sorted({r['lr'] for r in big})
pairs = {(r['seed'], r['lr']) for r in big}
same = [r for r in small if (r['seed'], r['lr']) in pairs]             # the 153M runs with the seeds and learning rates of the new ones
have = lambda rs, k: [r[k] for r in rs if k in r]
at = lambda rs, lr: sorted((r for r in rs if r['lr'] == lr), key=lambda r: r['seed'])


def slope(rs, k):
    """Slope of ln k on ln eta, its 95% interval and the number of runs; None with fewer than four runs or one learning rate."""
    rs = [r for r in rs if k in r]
    if len(rs) < 4 or len({r['lr'] for r in rs}) < 2: return None
    _, c, s = fit(np.log([r[k] for r in rs]), np.log([r['lr'] for r in rs])); h = tq(len(rs) - 2) * s[1]
    return float(c[1]), float(c[1] - h), float(c[1] + h), len(rs)


show = lambda s: '—' if s is None else f'{s[0]:+.2f} ({s[1]:+.2f} to {s[2]:+.2f}; {s[3]} runs)'

say('# A second model size (371M parameters)')
say()
say(f'{len(big)} runs at 371M parameters and λ = 0.1; reference: {len(small)} runs at 153M parameters and λ = 0.1, of which {len(same)} have the seeds and learning rates of the new runs. '
    f'Final checkpoint (step {FINAL}); measures as in `experiments/edge/`. Rule index: geometric mean of k on {", ".join(NAMES[t] for t in rule)}.')
if tuple(rule) != RULE: say(); say(f'**The rule index leaves out {", ".join(NAMES[t] for t in RULE if t not in rule)}**, which fails the gate or has no k50 in at least one new run; the 153M rows use the same tasks.')
for a in absent: say(); say('Not in the analysis: ' + a + '.')
if big:
    say()
    say('## The runs')
    say()
    head('run', ('final loss',) + tuple(NAMES[k] for k in KEYS) + ('fact ceiling',))
    for r in sorted(big, key=lambda r: (r['lr'], r['seed'])):
        say(f"| `{r['name']}` | {r['loss']:.4f} | " + ' | '.join(fmt(r[k]) if k in r else '—' for k in KEYS) + (f" | {r['ftop']:.2f} |" if 'ftop' in r else ' | — |'))
    say()
    say('Lowest accuracy over the four template seeds (clean and corrupted prompts):')
    say()
    head('run', NEW)
    for r in sorted(big, key=lambda r: (r['lr'], r['seed'])):
        say(f"| `{r['name']}` | " + ' | '.join(f"{r['acc'][t]:.2f}" if t in r['acc'] else '—' for t in NEW) + ' |')
    for r in big:
        if r['bad']: say(); say(f"`{r['name']}`: " + '; '.join(r['bad']) + '.')
    say()
    say('## By learning rate, both sizes')
    say()
    head('η', ('371M: runs', 'final loss', 'rule index (by run)', '153M, the same seeds: final loss', 'rule index (by run)', '153M, every seed: runs', 'final loss', 'rule index', 'rule index, 371M over 153M (the same seeds)'))
    for lr in lrs:
        b, s, sa = at(big, lr), at(same, lr), at(small, lr)
        cell = lambda rs: f"{np.mean([r['loss'] for r in rs]):.4f} | {fmt(gmean(have(rs, 'idx')))} ({', '.join(fmt(x) for x in have(rs, 'idx'))})" if have(rs, 'idx') else '— | —'
        say(f"| {eta(lr)} | {len(b)} | {cell(b)} | {cell(s)} | {len(sa)} | " + (f"{np.mean([r['loss'] for r in sa]):.4f} | {fmt(gmean(have(sa, 'idx')))}" if have(sa, 'idx') else '— | —')
            + (f" | {gmean(have(b, 'idx')) / gmean(have(s, 'idx')):.2f}× |" if have(b, 'idx') and have(s, 'idx') else ' | — |'))

    # ---- rule 1
    say()
    say('## 1. Does the rule circuit shrink with the learning rate at this size?')
    say()
    s1 = slope(big, 'idx')
    say(f'Slope of ln(rule index) on ln η over the new runs: **{show(s1)}**.')
    say()
    if s1:
        say(f"**{'Holds' if s1[2] < 0 else 'Does not hold'}** (rule: the 95% interval is below zero). "
            f"The slope at 153M over 43 runs, {SLOPE153}, is {'inside' if s1[1] <= SLOPE153 <= s1[2] else 'outside'} the interval.")
        say()
    say(f"The same fit at 153M: on the runs with the same seeds and learning rates {show(slope(same, 'idx'))}; on every run at λ = 0.1 {show(slope(small, 'idx'))}.")
    say()
    order = sorted((r for r in big if 'idx' in r), key=lambda r: r['idx'], reverse=True)
    say('The new runs from the largest rule index to the smallest: ' + ', '.join(f"η = {eta(r['lr'])} (seed {r['seed']}, {fmt(r['idx'])})" for r in order)
        + ('. They are in the order of the learning rate.' if [r['lr'] for r in order] == sorted(r['lr'] for r in order) else '. They are not in the order of the learning rate.'))

    # ---- rule 2 and the step below it
    def step(lo, hi, verdict):
        a, b = at(big, lo), at(big, hi)
        say(f'**η = {eta(lo)} against η = {eta(hi)}.**')
        say()
        seeds = sorted({r['seed'] for r in a} & {r['seed'] for r in b}); la, lb = {r['seed']: r for r in a}, {r['seed']: r for r in b}
        dl = [lb[s]['loss'] - la[s]['loss'] for s in seeds]
        say(f'Final loss at η = {eta(hi)} minus that at η = {eta(lo)}, by seed: ' + ', '.join(f'{d:+.4f} (seed {s})' for d, s in zip(dl, seeds)) + '.')
        ia, ib = have(a, 'idx'), have(b, 'idx')
        if not ia or not ib: say(); return
        below = max(ib) < min(ia)
        say(f"Rule index: {', '.join(fmt(x) for x in ia)} at η = {eta(lo)} and {', '.join(fmt(x) for x in ib)} at η = {eta(hi)}; ratio of the geometric means {gmean(ia) / gmean(ib):.2f}×"
            + (f' (Welch on logs: {welch(ia, ib)[1]:.2f}–{welch(ia, ib)[2]:.2f})' if min(len(ia), len(ib)) > 2 else '') + f". Every run at the higher learning rate is {'below' if below else 'not below'} every run at the lower one.")
        say()
        if verdict:
            worse = bool(dl) and all(d > 0 for d in dl)
            say(f"Condition (the loss is worse at the higher learning rate in every seed): {'met' if worse else 'not met'}. "
                + (f"**{'Holds' if below else 'Does not hold'}** (rule: every run at the higher learning rate has a smaller rule index than every run at the lower one)." if worse
                   else 'The comparison is reported without a verdict.'))
            say()

    if len(lrs) >= 2:
        say()
        say('## 2. Is it the loss? The two highest learning rates')
        say()
        step(lrs[-2], lrs[-1], True)
    if len(lrs) >= 3:
        say('## 3. The step below (no rule)')
        say()
        step(lrs[-3], lrs[-2], False)

    # ---- by task
    say('## 4. By task (no rule)')
    say()
    say('Slope of ln k on ln η, with its 95% interval.')
    say()
    head('measure', ('371M', '153M, the same seeds and learning rates', '153M, every run at λ = 0.1'))
    for k in KEYS: say(f'| {NAMES[k]} | {show(slope(big, k))} | {show(slope(same, k))} | {show(slope(small, k))} |')
    say()
    say('Geometric mean by learning rate, 371M (153M with the same seeds in brackets):')
    say()
    head('measure', tuple(f'η = {eta(lr)}' for lr in lrs))
    for k in KEYS:
        say(f'| {NAMES[k]} | ' + ' | '.join((fmt(gmean(have(at(big, lr), k))) if have(at(big, lr), k) else '—') + (f" ({fmt(gmean(have(at(same, lr), k)))})" if have(at(same, lr), k) else ' (—)') for lr in lrs) + ' |')
    say(f"| fact ceiling | " + ' | '.join((f"{np.mean(have(at(big, lr), 'ftop')):.2f}" if have(at(big, lr), 'ftop') else '—') + (f" ({np.mean(have(at(same, lr), 'ftop')):.2f})" if have(at(same, lr), 'ftop') else ' (—)') for lr in lrs) + ' |')

    # ---- added after the results: is the slope the same at the two sizes? (no rule)
    def ols(X, y):
        X, y = np.asarray(X, float), np.asarray(y, float); c = np.linalg.lstsq(X, y, rcond=None)[0]
        df = len(y) - X.shape[1]; res = y - X @ c
        return c, np.sqrt(np.diag(res @ res / df * np.linalg.inv(X.T @ X))), df

    def gap(a, b, k):
        """Slope of ln k on ln eta in runs a minus that in runs b, from one fit with a term for the size and one for size x ln eta."""
        rs = [(r, 1) for r in a if k in r] + [(r, 0) for r in b if k in r]
        c, s, df = ols([[1, z, np.log(r['lr']), z * np.log(r['lr'])] for r, z in rs], [np.log(r[k]) for r, _ in rs]); h = tq(df) * s[3]
        return f'{c[3]:+.2f} ({c[3] - h:+.2f} to {c[3] + h:+.2f})'

    grid3 = [r for r in small if r['lr'] in lrs]
    for r in big + small:
        if all(t in r for t in ('dn', 'bracket', 'gt')): r['idx3'] = gmean([r[t] for t in ('dn', 'bracket', 'gt')])
    K5 = [('idx', 'rule index'), ('idx3', 'rule index without gender')] + [(k, NAMES[k]) for k in KEYS if k != 'idx'] + [(t + '_c', f'{t} (k_cap)') for t in FACT]
    say()
    say('## 5. Added after the results: the two sizes compared (no rule)')
    say()
    say(f'The 153M column is every run at λ = 0.1 at the learning rates of the new runs ({len(grid3)} runs, five seeds). The difference is the slope at 371M minus that at 153M, with its 95% interval, '
        'from one fit of both sizes.')
    say()
    head('measure', ('371M', '153M at the same learning rates', 'difference', 'difference, the same seeds only'))
    for k, nm in K5:
        if slope(big, k) and slope(grid3, k): say(f'| {nm} | {show(slope(big, k))} | {show(slope(grid3, k))} | {gap(big, grid3, k)} | {gap(big, same, k) if slope(same, k) else "—"} |')
    say()
    say('Geometric mean by learning rate, and the factor per doubling of the learning rate between neighboring cells:')
    say()
    head('measure', tuple(f'371M, η = {eta(lr)}' for lr in lrs) + ('per doubling',) + tuple(f'153M, η = {eta(lr)}' for lr in lrs) + ('per doubling',))
    for k, nm in K5[:2] + [('fidx_c', NAMES['fidx_c'])]:
        row = []
        for rs in (big, grid3):
            c = [gmean(have(at(rs, lr), k)) for lr in lrs]
            row += [fmt(x) for x in c] + [', '.join(f'{(c[i] / c[i + 1]) ** (np.log(2) / np.log(lrs[i + 1] / lrs[i])):.2f}×' for i in range(len(c) - 1))]
        say(f'| {nm} | ' + ' | '.join(row) + ' |')
    say()
    say('Rule index as a share of the MLP neurons (55,296 at 371M, 24,576 at 153M): '
        + '; '.join(f"η = {eta(lr)}: {100 * gmean(have(at(big, lr), 'idx')) / 55296:.2f}% against {100 * gmean(have(at(grid3, lr), 'idx')) / 24576:.2f}%" for lr in lrs) + '.')
    say()
    say('Fact tasks, k_cap and ceiling by learning rate (371M, then 153M at every seed):')
    say()
    head('task', tuple(f'371M, η = {eta(lr)}' for lr in lrs) + tuple(f'153M, η = {eta(lr)}' for lr in lrs))
    for t in FACT:
        say(f'| {t} | ' + ' | '.join(f"{fmt(gmean(have(at(rs, lr), t + '_c')))} / {np.mean(have(at(rs, lr), t + '_top')):.2f}" for rs in (big, grid3) for lr in lrs) + ' |')
    say()
    say('Other thresholds. k50 is the smallest k where min(necessity, sufficiency) reaches 0.5. The same with 0.3, 0.4 and 0.6, for the three rule tasks scored with `task_k50.py` '
        '(dn, gender, bracket; geometric mean) and for the three fact tasks (a fixed threshold instead of half of the ceiling):')
    say()
    head('measure', ('371M', '153M at the same learning rates', 'difference'))
    for nm, label in (('r3', 'dn, gender, bracket'), ('f3', 'capital, language, city')):
        for th in THR:
            k = f'{nm}@{th}'
            if slope(big, k) and slope(grid3, k): say(f'| {label}, threshold {th} | {show(slope(big, k))} | {show(slope(grid3, k))} | {gap(big, grid3, k)} |')
    sd = lambda rs: np.sqrt(np.mean([np.var(np.log(have(at(rs, lr), 'idx')), ddof=1) for lr in lrs]))
    say()
    say(f'Spread of ln(rule index) between seeds of a cell: {sd(big):.2f} at 371M (two seeds), {sd(grid3):.2f} at 153M (five seeds).')

text = '\n'.join(out) + '\n'
os.makedirs(R, exist_ok=True)
open(os.path.join(R, 'size.md'), 'w').write(text)
print(text)
if not big: sys.exit(0)

# ---- figure: the final loss and the circuit sizes against the peak learning rate, for the two model sizes at lambda = 0.1
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

C153, C371 = '#2a78d6', '#1f9d6b'                        # 153M in the blue that lambda = 0.1 has in the other figures; 371M in green, with squares
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 10, 'axes.titlelocation': 'left'})
fig, ax = plt.subplots(2, 4, figsize=(13, 6.6), sharex=True)
PAN = (('loss', 'final loss (nats)'), ('idx', 'rule index'), ('pp', 'SVA-PP'), ('fidx_c', 'fact index (k_cap)'),
       ('dn', 'dn'), ('gender', 'gender'), ('bracket', 'bracket'), ('gt', 'greater-than'))
plain = FuncFormatter(lambda v, _: f'{v:g}')
for a, (k, title) in zip(ax.flat, PAN):
    for rs, col, z, mk in ((small, C153, 2, 'o'), (big, C371, 4, 's')):
        xs = sorted({r['lr'] for r in rs if k in r})
        a.scatter([r['lr'] for r in rs if k in r], [r[k] for r in rs if k in r], s=14, color=col, alpha=0.45, linewidths=0, zorder=z, marker=mk)
        agg = (lambda v: float(np.mean(v))) if k == 'loss' else gmean
        a.plot(xs, [agg(have(at(rs, x), k)) for x in xs], color=col, lw=1.4, marker=mk, ms=6, mec='white', mew=1, zorder=z + 1)
    a.set_title(title, pad=8); a.set_xscale('log'); a.grid(True, which='major', color='#e6e6e6', lw=0.6)
    a.set_xticks([6e-4, 1.2e-3, 2.4e-3, 4.8e-3, 9.6e-3]); a.set_xticklabels(['6e-4', '1.2e-3', '2.4e-3', '4.8e-3', '9.6e-3'], fontsize=7.5); a.xaxis.set_minor_formatter(NullFormatter())
    if k != 'loss':
        a.set_yscale('log'); a.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5))); a.yaxis.set_major_formatter(plain); a.yaxis.set_minor_formatter(NullFormatter())
for a in ax[1]: a.set_xlabel('peak learning rate η')
ax[0, 0].set_ylabel('nats'); ax[0, 1].set_ylabel('neurons'); ax[1, 0].set_ylabel('neurons')
handle = lambda **kw: Line2D([], [], **kw)
ax[0, 0].legend(handles=[handle(marker='s', color=C371, label='371M parameters'), handle(marker='o', color=C153, label='153M parameters')], frameon=False, fontsize=8, loc='upper right')
fig.suptitle('Final loss and circuit size against the peak learning rate at two model sizes, λ = 0.1. Small dots are runs, large dots cell means.\n'
             f'Rule index: {", ".join(NAMES[t] for t in rule)}. Fact index: capital, language, city.', x=0.01, ha='left', fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.97))
FIG = os.path.join(HERE, 'figures'); os.makedirs(FIG, exist_ok=True)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, f'size.{ext}'), dpi=150, metadata={'CreationDate': None} if ext == 'pdf' else None)
