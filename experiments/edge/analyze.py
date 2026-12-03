# Learning rates at and above the optimum: the four questions of experiments/edge/README.md.
# Reads the runs of experiment 3 and the five later ones (experiments/mechanism/efflr_runs.py with EDGE=1) and the task
# scores of experiments/tasks/results/RUN.json (score_stored.py). Writes experiments/edge/results/edge.md and
# experiments/edge/figures/edge.{pdf,png}.
# A run's k on a task: geometric mean of k50 over template seeds 0-3, if accuracy is at least GATE on the clean and on
# the corrupted prompts on every template seed. Rule index: geometric mean of k on dn, gender, bracket and greater-than.
# Fact index: geometric mean of k on capital, language and city.
# Added after the launch and before any result (see the README): the ceiling of each curve (its largest min(necessity,
# sufficiency)) and k_cap, the smallest k where the curve reaches half of its ceiling, the ceiling counted as at most 1.
# k_cap is k50 where the ceiling is 1 or more. The questions fixed in advance are answered with k50; section 6 repeats
# them with k_cap.
# Usage (repo root): python experiments/edge/analyze.py
import json, math, os, sys
import numpy as np

os.environ['EDGE'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.join(HERE, '..', 'mechanism'))
from efflr_runs import FINAL, gmean, runs, cells, fit, final, welch, tq, load, k_half, EDGE_R      # noqa: E402

TR, GATE, KMAX = os.path.join(HERE, '..', 'tasks', 'results'), 0.85, 16384        # KMAX: the largest k on the curves
NEW = ('dn', 'gender', 'bracket', 'verb', 'capital', 'language', 'city', 'capital4', 'continent')
RULE, FACT = ('dn', 'gender', 'bracket', 'gt'), ('capital', 'language', 'city')
NAMES = dict(idx='rule index', dn='dn', gender='gender', bracket='bracket', gt='greater-than', verb='verb', pp='SVA-PP', rc='SVA-RC',
             fidx='fact index', capital='capital', language='language', city='city', capital4='capital4', continent='continent')
ROWS = ('idx', 'dn', 'gender', 'bracket', 'gt', 'verb', 'pp', 'rc', 'fidx', 'capital', 'language', 'city', 'capital4', 'continent')
out = []
say = lambda s='': out.append(s)
head = lambda first, cols: (say('| ' + ' | '.join((first,) + tuple(cols)) + ' |'), say('|---|' + '---|' * len(cols)))


def k_at(curve, th):
    """Smallest k (log-interpolated) where min(nec, suf) reaches th; None if the curve never does (as in tasks/robust.py)."""
    prev = None
    for k, v in sorted((int(k), min(v)) for k, v in curve.items()):
        if v >= th:
            if prev is None: return float(k)
            k0, v0 = prev; t = (th - v0) / (v - v0 + 1e-9)
            return 2 ** (math.log2(k0) + t * (math.log2(k) - math.log2(k0)))
        prev = (k, v)
    return None


RS = list(runs.values())
for r in RS:
    r['new'] = r['dir'].startswith(EDGE_R)
    r['pp'], r['rc'], r['gt'] = r['k'], final(r, 'sva_rc', 'k50'), final(r, 'gt', 'k_half')
    p = os.path.join(TR, r['name'] + '.json')
    d = json.load(open(p)).get(f"{r['name']}/ckpt/step{FINAL}", {}) if os.path.exists(p) else {}
    r['acc'] = {}
    for t in NEW:
        v = [d.get(f'{t}/t{s}/src') for s in range(4)]
        if not all(v): continue
        r['acc'][t] = min(min(x['acc'], x['acc_s']) for x in v)
        if r['acc'][t] < GATE: continue
        top = [max(min(p) for p in x['curve'].values()) for x in v]
        r[t + '_top'] = float(np.mean(top)); kc = [k_at(x['curve'], min(tp, 1) / 2) for x, tp in zip(v, top)]
        if all(kc): r[t + '_c'] = gmean(kc)
        if all(x['k50'] == x['k50'] for x in v): r[t] = gmean([x['k50'] for x in v])
        else:                                                          # a curve that stays below 0.5 has no k50: more than the largest k tested
            r['nok50'] = r.get('nok50', ()) + (t,); r[t + '_lb'] = gmean([x['k50'] if x['k50'] == x['k50'] else KMAX for x in v])
    if all(t in r for t in RULE): r['idx'] = gmean([r[t] for t in RULE])
    if all(t in r for t in FACT): r['fidx'] = gmean([r[t] for t in FACT])
    elif all(t in r or t + '_lb' in r for t in FACT): r['fidx_lb'] = gmean([r.get(t, r.get(t + '_lb')) for t in FACT])
    r['gt_c'] = r['gt']                                                # greater-than is measured at half of its ceiling already
    if all(t + '_c' in r for t in RULE): r['idx_c'] = gmean([r[t + '_c'] for t in RULE])
    if all(t + '_c' in r for t in FACT): r['fidx_c'] = gmean([r[t + '_c'] for t in FACT])

SECOND = ('s2_wd0.1_lr9.6e-3', 's3_wd0.1_lr9.6e-3')          # the second launch: read in section 8 and the figure only, so sections 1-7 stay as recorded
LATE = [r for r in RS if r['name'] in SECOND]
RS = [r for r in RS if r['name'] not in SECOND]
for c in list(cells):
    cells[c] = [r for r in cells[c] if r['name'] not in SECOND]
    if not cells[c]: del cells[c]
cell = lambda lam, lr: cells.get(f'lambda {lam}, eta {lr}', [])
have = lambda c, k: [r[k] for r in c if k in r]
by_seed = lambda c, k: {r['seed']: r[k] for r in c if k in r}
fmt = lambda v: f'{v:,.0f}' if v >= 100 else f'{v:.0f}'
miss = lambda r, k: 'no k50' if k in r.get('nok50', ()) or (k == 'fidx' and 'fidx_lb' in r) else 'fails the gate' if k in r['acc'] else '—'


def ratio(a, b):
    """Geometric mean of a over that of b, 95% interval and t (Welch on logs); '—' if a cell has fewer than two runs."""
    if min(len(a), len(b)) < 2: return '—'
    m, lo, hi, t = welch(a, b)
    return f'{m:.2f}× ({lo:.2f}–{hi:.2f}), t = {t:.1f}'


def resolved(a, b):
    if min(len(a), len(b)) < 2: return 0
    _, lo, hi, _ = welch(a, b)
    return 1 if lo > 1 else -1 if hi < 1 else 0


def paired(ca, cb, k):
    """Ratio over the seeds both cells have: geometric mean of the per-seed ratios and its 95% interval."""
    a, b = by_seed(ca, k), by_seed(cb, k); s = sorted(set(a) & set(b))
    if len(s) < 2: return '—'
    d = np.log([a[i] / b[i] for i in s]); h = tq(len(s) - 1) * d.std(ddof=1) / math.sqrt(len(s))
    return f'{math.exp(d.mean()):.2f}× ({math.exp(d.mean() - h):.2f}–{math.exp(d.mean() + h):.2f}; {len(s)} seeds)'


def diff(a, b):
    """Difference of means a - b with its 95% interval (Welch)."""
    a, b = np.asarray(a), np.asarray(b)
    if min(len(a), len(b)) < 2: return float(a.mean() - b.mean()), float('nan'), float('nan')
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); d, se = a.mean() - b.mean(), math.sqrt(va + vb)
    h = tq((va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))) * se
    return float(d), float(d - h), float(d + h)


def table(ca, cb, na, nb, keys=ROWS):
    head('task', (f'{na} (runs)', f'{nb} (runs)', f'{na} over {nb}', 'the same seeds, paired'))
    for k in keys:
        a, b = have(ca, k), have(cb, k)
        if not a or not b: continue
        say(f'| {NAMES[k]} | {fmt(gmean(a))} ({len(a)}) | {fmt(gmean(b))} ({len(b)}) | {ratio(a, b)} | {paired(ca, cb, k)} |')


news = sorted((r for r in RS if r['new']), key=lambda r: (r['lam'], r['lr'], r['seed']))
missing = [n for n in ('s4_wd0.1_lr2.4e-3', 's5_wd0.1_lr2.4e-3', 's2_wd1.0_lr2.4e-3', 's3_wd1.0_lr2.4e-3', 's1_wd0.1_lr9.6e-3') if n not in runs]
A24, A48, A96, A12 = cell(0.1, '2.4e-3'), cell(0.1, '4.8e-3'), cell(0.1, '9.6e-3'), cell(0.1, '1.2e-3')
B12, B24 = cell(1, '1.2e-3'), cell(1, '2.4e-3')

say('# Learning rates at and above the optimum')
say()
say(f'{len(RS)} runs, of which {len(news)} are new (section 8 adds the runs of a second launch). Final checkpoint (step {FINAL}); k is the geometric mean of k50 over four template seeds, with a gate of {GATE} on accuracy. '
    'Rule index: geometric mean of k on dn, gender, bracket and greater-than. Fact index: geometric mean of k on capital, language and city. '
    'Ratios: Welch on ln k, 95% interval.')
if missing:
    say()
    for n in missing:
        dv = os.path.join(EDGE_R, n, 'DIVERGED')
        say(f'Not in the analysis: `{n}`' + (f' (diverged: {open(dv).read().strip()})' if os.path.exists(dv) else ' (not finished or not scored).'))
say()
say('## The new runs')
say()
head('run', ('final loss',) + tuple(NAMES[k] for k in ROWS))
for r in news:
    say(f"| `{r['name']}` | {r['loss']:.4f} | " + ' | '.join(fmt(r[k]) if k in r else miss(r, k) for k in ROWS) + ' |')
say()
say('Lowest accuracy over the four template seeds (clean and corrupted prompts):')
say()
head('run', NEW)
for r in news:
    say(f"| `{r['name']}` | " + ' | '.join(f"{r['acc'][t]:.2f}" if t in r['acc'] else '—' for t in NEW) + ' |')

# ---- question 1
say()
say('## 1. The same loss at the same weight decay: λ = 0.1, η = 2.4e-3 over η = 4.8e-3')
say()
la, lb = [r['loss'] for r in A24], [r['loss'] for r in A48]; d, lo, hi = diff(la, lb)
say(f'Final loss: {np.mean(la):.4f} ({len(la)} runs) and {np.mean(lb):.4f} ({len(lb)} runs); difference {d:+.4f} ({lo:+.4f} to {hi:+.4f}). '
    f'Condition (less than 0.005 apart): {"met" if abs(d) < 0.005 else "not met"}.')
say()
ia, ib = have(A24, 'idx'), have(A48, 'idx')
if len(ia) > 1 and len(ib) > 1:
    v = resolved(ia, ib)
    say(f'Rule index: {ratio(ia, ib)}. **{"The claim holds" if v == 1 else "The claim does not hold"}** (rule: the interval is above 1).')
    say()
    top = max(ib)
    for r in A24:
        if r['new'] and 'idx' in r: say(f"- `{r['name']}`: rule index {r['idx']:.0f}, {'above' if r['idx'] > top else 'not above'} the largest of the runs at η = 4.8e-3 ({top:.0f}).")
    say(f"- Per run: η = 2.4e-3 {', '.join(f'{x:.0f}' for _, x in sorted(by_seed(A24, 'idx').items()))}; η = 4.8e-3 {', '.join(f'{x:.0f}' for _, x in sorted(by_seed(A48, 'idx').items()))} (by seed).")
    say(f"- Of dn, gender, bracket and greater-than, resolved above 1: {sum(resolved(have(A24, k), have(A48, k)) == 1 for k in RULE)} of 4.")
say()
table(A24, A48, 'η = 2.4e-3', 'η = 4.8e-3')

# ---- question 2
say()
say('## 2. Above the optimum at λ = 1: η = 1.2e-3 over η = 2.4e-3')
say()
la, lb = [r['loss'] for r in B24], [r['loss'] for r in B12]; d, lo, hi = diff(la, lb)
say(f'Final loss: {np.mean(lb):.4f} at η = 1.2e-3 ({len(lb)} runs) and {np.mean(la):.4f} at η = 2.4e-3 ({len(la)} runs: {", ".join(f"{x:.4f}" for x in la)}); '
    f'difference {d:+.4f} ({lo:+.4f} to {hi:+.4f}). Condition (worse at η = 2.4e-3, interval away from zero): {"met" if lo > 0 else "not met"}.')
say()
ga, gb = have(B12, 'gt'), have(B24, 'gt')
if len(gb) > 1:
    say(f'Greater-than: {ratio(ga, gb)}. **Greater-than {"follows" if resolved(ga, gb) == 1 else "does not follow"} the learning rate above the optimum** (rule: the interval is above 1).')
    say()
table(B12, B24, 'η = 1.2e-3', 'η = 2.4e-3')
say()
head('run at η = 2.4e-3', ('final loss',) + tuple(NAMES[k] for k in ROWS))
for r in sorted(B24, key=lambda r: r['seed']):
    say(f"| seed {r['seed']} | {r['loss']:.4f} | " + ' | '.join(fmt(r[k]) if k in r else '—' for k in ROWS) + ' |')

# ---- question 3
say()
say('## 3. The fact circuits at λ = 1, η = 2.4e-3')
say()
LOW, HIGH = 942, 1413                                    # twice and three times 471, as fixed in the README before the runs
newf = [r.get('fidx', r.get('fidx_lb')) for r in B24 if r['new'] and ('fidx' in r or 'fidx_lb' in r)]
say(f'Fact index at λ = 1, η = 1.2e-3: {gmean(have(B12, "fidx")):.0f} (geometric mean of {len(have(B12, "fidx"))} runs). Thresholds fixed in advance: {HIGH:,} (three times) and {LOW} (twice). '
    f"Fact index at η = 2.4e-3 by seed: " + ', '.join(f"seed {r['seed']}: " + (f"{r['fidx']:,.0f}" if 'fidx' in r else f"at least {r['fidx_lb']:,.0f}") for r in sorted(B24, key=lambda r: r['seed']) if 'fidx' in r or 'fidx_lb' in r) + '.')
for r in B24:
    if 'fidx_lb' in r:
        say()
        say(f"`{r['name']}` has no k50 on {', '.join(t for t in r['nok50'] if t in FACT)}: on some template seeds the curve stays below 0.5 up to the largest k ({KMAX:,}). "
            f"Its fact index is given as a lower bound, with {KMAX:,} in place of each missing k50; on the tasks that have one: "
            + ', '.join(f'{t} {r[t]:,.0f}' for t in FACT if t in r) + '.')
if len(newf) == 2:
    verdict = 'of the cell' if min(newf) >= HIGH else 'of the run' if max(newf) < LOW else 'mixed'
    say()
    say(f'**Verdict: {verdict}.**')
say()
say('Slope of ln k on ln η over the grid runs, with ln λ (95% interval); a task follows the learning rate if the interval is below zero.')
say()
GRID = [r for r in RS if r['kind'] == 'grid']
sets = (('the 36 runs of experiment 3', [r for r in GRID if not r['new']]), ('with the new runs up to η = 4.8e-3', [r for r in GRID if r['lr'] < 9e-3]), ('with η = 9.6e-3 too', GRID))
head('task', tuple(n for n, _ in sets))
for k in ('capital', 'language', 'city', 'capital4', 'continent', 'fidx', 'idx', 'dn', 'gender', 'bracket', 'gt', 'verb', 'pp', 'rc'):
    row = []
    for _, g in sets:
        rs = [r for r in g if k in r]
        if len(rs) < 8: row.append('—'); continue
        _, c, se = fit(np.log([r[k] for r in rs]), np.log([r['lr'] for r in rs]), np.log([r['lam'] for r in rs])); h = tq(len(rs) - 3) * se[1]
        row.append(f'{c[1]:+.2f} ({c[1] - h:+.2f} to {c[1] + h:+.2f}; {len(rs)} runs)')
    say(f'| {NAMES[k]} | ' + ' | '.join(row) + ' |')

# ---- question 4
say()
say('## 4. Twice the highest learning rate at λ = 0.1: η = 9.6e-3')
say()
if not A96:
    dv = os.path.join(EDGE_R, 's1_wd0.1_lr9.6e-3', 'DIVERGED')
    say('The run diverged: ' + open(dv).read().strip() if os.path.exists(dv) else 'No finished run.')
else:
    r = A96[0]; ls = [x['loss'] for x in A48]
    where = lambda x, xs: 'below every one' if x < min(xs) else 'above every one' if x > max(xs) else 'within their range'
    say(f"Final loss {r['loss']:.4f}, against {min(ls):.4f}–{max(ls):.4f} for the {len(ls)} runs at η = 4.8e-3: {where(r['loss'], ls).replace('below', 'lower than').replace('above', 'worse than')}.")
    say()
    head('task', ('η = 9.6e-3', 'η = 4.8e-3: geometric mean (range)', 'where it stands', 'η = 2.4e-3: geometric mean'))
    for k in ROWS:
        xs = have(A48, k)
        if k not in r or not xs: say(f"| {NAMES[k]} | {miss(r, k)} | {fmt(gmean(xs)) if xs else '—'} | | |"); continue
        say(f"| {NAMES[k]} | {fmt(r[k])} | {fmt(gmean(xs))} ({fmt(min(xs))}–{fmt(max(xs))}) | {where(r[k], xs)} | {fmt(gmean(have(A24, k))) if have(A24, k) else '—'} |")

# ---- not fixed in advance
say()
say('## 5. Reported without a rule')
say()
say('Cells of the cosine grid with the new runs in: geometric mean of k (runs passing the gate).')
say()
GRIDC = sorted((c for c in cells if cells[c][0]['kind'] == 'grid'), key=lambda c: (cells[c][0]['lam'], cells[c][0]['lr']))
head('cell', ('runs', 'final loss') + tuple(NAMES[k] for k in ROWS))
for c in GRIDC:
    say(f'| {c} | {len(cells[c])} | {np.mean([r["loss"] for r in cells[c]]):.3f} | ' + ' | '.join(f'{fmt(gmean(have(cells[c], k)))}' + ('' if len(have(cells[c], k)) == len(cells[c]) else f' ({len(have(cells[c], k))})')
                                                                                       if have(cells[c], k) else '—' for k in ROWS) + ' |')
say()
say('The step below the pair of question 1, λ = 0.1, η = 1.2e-3 over η = 2.4e-3 (the loss differs: '
    f'{np.mean([r["loss"] for r in A12]):.3f} and {np.mean([r["loss"] for r in A24]):.3f}):')
say()
table(A12, A24, 'η = 1.2e-3', 'η = 2.4e-3')
say()
say('Through training, template seed 0: SVA-PP k50 (where accuracy is at least 0.9) and greater-than (k at half of the curve\'s maximum), geometric mean over the runs of a cell.')
say()
STEPS = (500, 1000, 1500, 2000, 3000, 4000, FINAL)
head('cell', ('task',) + tuple(f'step {s}' for s in STEPS))
for name, c in (('λ = 0.1, η = 2.4e-3', A24), ('λ = 0.1, η = 4.8e-3', A48), ('λ = 0.1, η = 9.6e-3', A96), ('λ = 1, η = 1.2e-3', B12), ('λ = 1, η = 2.4e-3', B24)):
    if not c: continue
    gts = [{s: k_half(v['curve']) for s, v in load(os.path.join(r['dir'], 'gt.json')).items() if v.get('curve')} for r in c]
    for task, series in (('SVA-PP', [r['k0'] for r in c]), ('greater-than', gts)):
        row = []
        for s in STEPS:
            v = [x[s] for x in series if s in x and x[s]]
            row.append(f'{fmt(gmean(v))}' + ('' if len(v) == len(c) else f' ({len(v)})') if v else '—')
        say(f'| {name} | {task} | ' + ' | '.join(row) + ' |')

# ---- the same with k_cap (added after the launch, before any result)
say()
say('## 6. With k_cap: half of the ceiling of each curve (added after the launch, before any result)')
say()
say('For the fact tasks and `verb` the neurons at the source position cannot always account for half of the answer (`experiments/tasks/results/robust.md`), '
    'and k50 then counts far more neurons than the circuit has. k_cap is the smallest k where the curve reaches half of its ceiling, the ceiling counted as at most 1; '
    'it is k50 where the ceiling is 1 or more. Greater-than is measured that way already.')
say()
CK = ('idx_c', 'dn_c', 'gender_c', 'bracket_c', 'verb_c', 'fidx_c', 'capital_c', 'language_c', 'city_c', 'capital4_c', 'continent_c')
for k in CK: NAMES[k] = NAMES[k[:-2]]
say('The new runs: ceiling of each task, and k_cap.')
say()
CT = ('dn', 'gender', 'bracket', 'verb', 'capital', 'language', 'city', 'capital4', 'continent')
head('run', tuple(f'{t} ceiling' for t in CT[3:]) + tuple(NAMES[k] + ' k_cap' for k in CK))
for r in news:
    say(f"| `{r['name']}` | " + ' | '.join(f"{r[t + '_top']:.2f}" if t + '_top' in r else '—' for t in CT[3:]) + ' | ' + ' | '.join(fmt(r[k]) if k in r else '—' for k in CK) + ' |')
say()
say('Mean ceiling of `capital`, `language` and `city` by run, in the cells of the questions: ' +
    '; '.join(f"{n}: " + ', '.join(f"{np.mean([r[t + '_top'] for t in FACT]):.2f}" for r in sorted(c, key=lambda r: r['seed']) if all(t + '_top' in r for t in FACT))
              for n, c in (('λ = 0.1, η = 2.4e-3', A24), ('λ = 0.1, η = 4.8e-3', A48), ('λ = 0.1, η = 9.6e-3', A96), ('λ = 1, η = 1.2e-3', B12), ('λ = 1, η = 2.4e-3', B24)) if c) + '.')
say()
say('Question 1, λ = 0.1, η = 2.4e-3 over η = 4.8e-3:')
say()
table(A24, A48, 'η = 2.4e-3', 'η = 4.8e-3', CK)
say()
say('Question 2, λ = 1, η = 1.2e-3 over η = 2.4e-3:')
say()
table(B12, B24, 'η = 1.2e-3', 'η = 2.4e-3', CK)
say()
say('Question 3, the fact index with k_cap at λ = 1: ' + f"η = 1.2e-3 {fmt(gmean(have(B12, 'fidx_c')))} (geometric mean); η = 2.4e-3 by seed: " +
    ', '.join(f'seed {s}: {x:,.0f}' for s, x in sorted(by_seed(B24, 'fidx_c').items())) + '.')
if A96:
    say()
    say('Question 4, η = 9.6e-3 against the runs at η = 4.8e-3:')
    say()
    r = A96[0]
    head('task', ('η = 9.6e-3', 'η = 4.8e-3: geometric mean (range)', 'where it stands'))
    for k in CK:
        xs = have(A48, k)
        if k in r and xs: say(f"| {NAMES[k]} | {fmt(r[k])} | {fmt(gmean(xs))} ({fmt(min(xs))}–{fmt(max(xs))}) | {where(r[k], xs)} |")
say()
say('Slope of ln k_cap on ln η over the grid runs, with ln λ (95% interval):')
say()
head('task', tuple(n for n, _ in sets))
for k in CK:
    row = []
    for _, g in sets:
        rs = [r for r in g if k in r]
        if len(rs) < 8: row.append('—'); continue
        _, c, se = fit(np.log([r[k] for r in rs]), np.log([r['lr'] for r in rs]), np.log([r['lam'] for r in rs])); h = tq(len(rs) - 3) * se[1]
        row.append(f'{c[1]:+.2f} ({c[1] - h:+.2f} to {c[1] + h:+.2f}; {len(rs)} runs)')
    say(f'| {NAMES[k]} | ' + ' | '.join(row) + ' |')

# ---- added after the results
say()
say('## 7. Added after the results')
say()
say('Not fixed in advance. k_cap for `verb` and the fact tasks; the fact ceiling is the mean ceiling of `capital`, `language` and `city`.')
say()
ftop = lambda r: float(np.mean([r[t + '_top'] for t in FACT])) if all(t + '_top' in r for t in FACT) else None
for r in RS:
    if ftop(r) is not None: r['ftop'] = ftop(r)
COL = ('idx', 'dn', 'gender', 'bracket', 'gt', 'pp', 'rc', 'verb_c', 'fidx_c')
CN = dict(NAMES, verb_c='verb (k_cap)', fidx_c='fact index (k_cap)')
for lam in (0.1, 1.0):
    cs = [c for c in GRIDC if cells[c][0]['lam'] == lam]
    say(f'The column λ = {lam:g}: geometric mean of the runs of each cell.')
    say()
    head('η', ('runs', 'final loss') + tuple(CN[k] for k in COL) + ('fact ceiling',))
    for c in cs:
        rs = cells[c]
        say(f"| {c.split('eta ')[1]} | {len(rs)} | {np.mean([r['loss'] for r in rs]):.3f} | " + ' | '.join(fmt(gmean(have(rs, k))) if have(rs, k) else '—' for k in COL)
            + f" | {np.mean(have(rs, 'ftop')):.2f} |")
    say()
if A96 and A12:
    r9 = A96[0]
    say(f"The same loss on the two sides of the optimum at λ = 0.1: η = 1.2e-3 ({len(A12)} runs, final loss {', '.join(f'{r['loss']:.3f}' for r in A12)}) and η = 9.6e-3 (one run, {r9['loss']:.3f}).")
    say()
    head('task', ('η = 1.2e-3: geometric mean (range)', 'η = 9.6e-3', 'η = 1.2e-3 over η = 9.6e-3', 'where the run at η = 9.6e-3 stands'))
    for k in COL:
        xs = have(A12, k)
        if k not in r9 or not xs: continue
        say(f"| {CN[k]} | {fmt(gmean(xs))} ({fmt(min(xs))}–{fmt(max(xs))}) | {fmt(r9[k])} | {gmean(xs) / r9[k]:.1f}× | {'below every one' if r9[k] < min(xs) else 'above every one' if r9[k] > max(xs) else 'within their range'} |")
    say()
say('Does the loss carry anything the learning rate does not? Least squares on the grid runs: ln k on the final loss alone; on ln η and ln λ; and on all three (95% intervals). '
    'First the 36 runs of experiment 3, then with the five new runs.')
say()
head('measure', ('runs', 'R², loss alone', 'R², ln η and ln λ', 'ln η', 'ln λ', 'R², all three', 'ln η (with the loss)', 'final loss, per 0.01 nats'))
for k in ('idx', 'gt', 'pp', 'rc', 'verb_c', 'fidx_c'):
    for g in ([r for r in GRID if not r['new']], GRID):
        rs = [r for r in g if k in r]; y = np.log([r[k] for r in rs]); le, ll, lo_ = np.log([r['lr'] for r in rs]), np.log([r['lam'] for r in rs]), np.array([r['loss'] for r in rs])
        r0, _, _ = fit(y, lo_); r1, c1, s1 = fit(y, le, ll); r2, c2, s2 = fit(y, le, ll, lo_); h1, h2 = tq(len(rs) - 3), tq(len(rs) - 4)
        ci = lambda c, s_, h, m=1: f'{m * c:+.2f} ({m * (c - h * s_):+.2f} to {m * (c + h * s_):+.2f})'
        say(f'| {CN[k]} | {len(rs)} | {r0:.2f} | {r1:.2f} | {ci(c1[1], s1[1], h1)} | {ci(c1[2], s1[2], h1)} | {r2:.2f} | {ci(c2[1], s2[1], h2)} | {ci(c2[3], s2[3], h2, 0.01)} |')

# ---- the second launch: two more seeds at eta = 9.6e-3 (rules in the README, "Second launch")
say()
say('## 8. Second launch: seeds 2 and 3 at λ = 0.1, η = 9.6e-3')
say()
for n in SECOND:
    if n not in [r['name'] for r in LATE]:
        dv = os.path.join(EDGE_R, n, 'DIVERGED')
        say(f'Not in the analysis: `{n}`' + (f' (diverged: {open(dv).read().strip()})' if os.path.exists(dv) else ' (not finished or not scored).'))
        say()
for r in LATE:
    if ftop(r) is not None: r['ftop'] = ftop(r)
A96b = sorted(A96 + LATE, key=lambda r: r['seed'])
if LATE:
    K8 = ('idx', 'dn', 'gender', 'bracket', 'gt', 'pp', 'rc', 'verb_c', 'fidx_c')
    head('run', ('final loss',) + tuple(CN[k] for k in K8) + ('fact ceiling',))
    for r in A96b:
        say(f"| `{r['name']}` | {r['loss']:.4f} | " + ' | '.join(fmt(r[k]) if k in r else '—' for k in K8) + f" | {r['ftop']:.2f} |" if 'ftop' in r else f"| `{r['name']}` | {r['loss']:.4f} | not scored |")
    say()
    say('Lowest accuracy over the four template seeds: ' + '; '.join(f"`{r['name']}` " + ', '.join(f"{t} {r['acc'][t]:.2f}" for t in NEW if t in r['acc']) for r in LATE) + '.')
    say()
    for title, ca, na, cond in (('The same loss on the two sides of the optimum: η = 1.2e-3 over η = 9.6e-3', A12, 'η = 1.2e-3', 'same'),
                                ('Above the optimum: η = 4.8e-3 over η = 9.6e-3', A48, 'η = 4.8e-3', 'worse')):
        say(f'**{title}.**')
        say()
        la, lb = [r['loss'] for r in ca], [r['loss'] for r in A96b]; d, lo, hi = diff(lb, la)
        say(f"Final loss: {np.mean(la):.4f} at {na} ({len(la)} runs) and {np.mean(lb):.4f} at η = 9.6e-3 ({len(lb)} runs: {', '.join(f'{x:.4f}' for x in lb)}); η = 9.6e-3 minus {na}: {d:+.4f} ({lo:+.4f} to {hi:+.4f}). "
            + (f"Condition (less than 0.005 apart): {'met' if abs(d) < 0.005 else 'not met'}." if cond == 'same' else f"Condition (worse at η = 9.6e-3, interval away from zero): {'met' if lo > 0 else 'not met'}."))
        say()
        a, b = have(ca, 'idx'), have(A96b, 'idx')
        if min(len(a), len(b)) > 1:
            v = resolved(a, b)
            say(f"Rule index: {ratio(a, b)}. **{'Holds' if v == 1 else 'Does not hold'}** (rule: the interval is above 1).")
            if cond == 'same':
                for r in LATE:
                    if 'idx' in r: say(f"- `{r['name']}`: rule index {r['idx']:.0f}, {'below' if r['idx'] < min(a) else 'not below'} the smallest of the runs at {na} ({min(a):.0f}).")
            say()
        head('task', (f'{na} (runs)', 'η = 9.6e-3 (runs)', f'{na} over η = 9.6e-3', 'the same seeds, paired'))
        for k in K8:
            a, b = have(ca, k), have(A96b, k)
            if a and b: say(f'| {CN[k]} | {fmt(gmean(a))} ({len(a)}) | {fmt(gmean(b))} ({len(b)}) | {ratio(a, b)} | {paired(ca, A96b, k)} |')
        say()
    say('SVA-PP by run at η = 9.6e-3: ' + ', '.join(f"{r['pp']:.1f}" for r in A96b) + f"; the smallest of the runs at η = 4.8e-3 is {min(have(A48, 'pp')):.1f}.")
    say()
    G2 = GRID + LATE
    say(f'The fits of section 7 with these runs in ({len(G2)} grid runs):')
    say()
    head('measure', ('runs', 'R², loss alone', 'R², ln η and ln λ', 'ln η', 'ln λ', 'ln η (with the loss)', 'final loss, per 0.01 nats'))
    for k in ('idx', 'gt', 'pp', 'rc', 'verb_c', 'fidx_c'):
        rs = [r for r in G2 if k in r]; y = np.log([r[k] for r in rs]); le, ll, lo_ = np.log([r['lr'] for r in rs]), np.log([r['lam'] for r in rs]), np.array([r['loss'] for r in rs])
        r0, _, _ = fit(y, lo_); r1, c1, s1 = fit(y, le, ll); r2, c2, s2 = fit(y, le, ll, lo_); h1, h2 = tq(len(rs) - 3), tq(len(rs) - 4)
        say(f'| {CN[k]} | {len(rs)} | {r0:.2f} | {r1:.2f} | {ci(c1[1], s1[1], h1)} | {ci(c1[2], s1[2], h1)} | {ci(c2[1], s2[1], h2)} | {ci(c2[3], s2[3], h2, 0.01)} |')
    say()
    say('**Added after the results: the loss on the two sides of the optimum.** Not fixed in advance. The cells at λ = 0.1, with the range over runs:')
    say()
    A6 = cell(0.1, '6e-4'); LOW = [(A6, '6e-4'), (A12, '1.2e-3'), (A24, '2.4e-3')]
    rng = lambda xs, f: f'{f(min(xs))}–{f(max(xs))}'
    head('η', ('runs', 'final loss, mean (range)', 'rule index, geometric mean (range)'))
    for c, n in LOW + [(A48, '4.8e-3'), (A96b, '9.6e-3')]:
        ls, xs = [r['loss'] for r in c], have(c, 'idx')
        say(f"| {n} | {len(c)} | {np.mean(ls):.4f} ({rng(ls, lambda v: f'{v:.4f}')}) | {fmt(gmean(xs))} ({rng(xs, fmt)}) |")
    say()
    la, lb = [r['loss'] for r in A24], [r['loss'] for r in A96b]; d, lo, hi = diff(lb, la)
    say(f"η = 2.4e-3 over η = 9.6e-3: the final loss at η = 9.6e-3 is worse by {d:+.4f} ({lo:+.4f} to {hi:+.4f}), and every run at η = 9.6e-3 has a worse loss than every run at η = 2.4e-3 "
        f"({min(lb):.4f} against {max(la):.4f}). Rule index: {ratio(have(A24, 'idx'), have(A96b, 'idx'))}; the same seeds, paired: {paired(A24, A96b, 'idx')}.")
    say()
    low = [r for c, _ in LOW for r in c if 'idx' in r]
    say(f"The largest rule index at η = 9.6e-3 is {max(have(A96b, 'idx')):.0f}; the smallest of the {len(low)} runs at λ = 0.1 and η of 2.4e-3 or less is {min(r['idx'] for r in low):.0f}. "
        f"Their losses run from {min(r['loss'] for r in low):.4f} to {max(r['loss'] for r in low):.4f}, which covers the three at η = 9.6e-3.")
    say()
    say('If the loss alone set the rule index, a run above the optimum would have the rule index of a run below it with the same loss. '
        'That value, from a straight line in ln(rule index) against the final loss between the means of the two neighboring cells below the optimum:')
    say()
    pts = sorted((float(np.mean([r['loss'] for r in c])), math.log(gmean(have(c, 'idx')))) for c, _ in LOW)
    head('run', ('final loss', 'rule index from the loss alone', 'rule index', 'ratio'))
    for r in A96b:
        j = max(1, min(len(pts) - 1, next((i for i, p in enumerate(pts) if p[0] > r['loss']), len(pts) - 1)))
        (x0, y0), (x1, y1) = pts[j - 1], pts[j]; e = math.exp(y0 + (y1 - y0) * (r['loss'] - x0) / (x1 - x0))
        say(f"| `{r['name']}` | {r['loss']:.4f} | {e:.0f} | {r['idx']:.0f} | {e / r['idx']:.1f}× |")
    say()
    vals = [{x['step']: x['val'] for x in map(json.loads, open(os.path.join(r['dir'], 'log.jsonl'))) if 'val' in x} for r in A96b]
    say('Validation loss through training of the runs at η = 9.6e-3 (' + ', '.join(f"seed {r['seed']}" for r in A96b) + '): '
        + '; '.join(f'step {s}: ' + ', '.join(f'{v[s]:.3f}' for v in vals) for s in (500, 1000, 2000, 3000, 4000, 4750)) + '.')
    for r in LATE: cells.setdefault(r['cell'], []).append(r)        # for the figure

text = '\n'.join(out) + '\n'
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
open(os.path.join(HERE, 'results', 'edge.md'), 'w').write(text)
print(text)

# ---- figure: the final loss and the circuit sizes against the peak learning rate, at lambda = 0.1 and lambda = 1
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

BLUE, ORANGE, INK = '#2a78d6', '#eb6834', '#1a1a1a'                      # as in experiments/mechanism
color = {0.1: BLUE, 1.0: ORANGE}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 10, 'axes.titlelocation': 'left'})
fig, ax = plt.subplots(2, 4, figsize=(13, 6.6), sharex=True)
PAN = (('loss', 'final loss (nats)'), ('idx', 'rule index'), ('pp', 'SVA-PP'), ('fidx_c', 'fact index (k_cap)'),
       ('dn', 'dn'), ('gender', 'gender'), ('bracket', 'bracket'), ('gt', 'greater-than'))
plain = FuncFormatter(lambda v, _: f'{v:g}')
for a, (k, title) in zip(ax.flat, PAN):
    for lam in (0.1, 1.0):
        cs = [c for c in GRIDC if cells[c][0]['lam'] == lam and have(cells[c], k)]
        for c in cs:
            for r in cells[c]:
                if k in r: a.scatter(r['lr'], r[k], s=46 if r['new'] else 12, facecolors='none' if r['new'] else color[lam], edgecolors=color[lam],
                                     alpha=1 if r['new'] else 0.35, linewidths=1.2 if r['new'] else 0, zorder=5 if r['new'] else 2)
        agg = (lambda v: float(np.mean(v))) if k == 'loss' else gmean
        a.plot([cells[c][0]['lr'] for c in cs], [agg(have(cells[c], k)) for c in cs], color=color[lam], lw=1.4, marker='o', ms=6, mec='white', mew=1, zorder=3)
    a.set_title(title, pad=8); a.set_xscale('log'); a.grid(True, which='major', color='#e6e6e6', lw=0.6)
    a.set_xticks([3e-4, 6e-4, 1.2e-3, 2.4e-3, 4.8e-3, 9.6e-3]); a.set_xticklabels(['3e-4', '6e-4', '1.2e-3', '2.4e-3', '4.8e-3', '9.6e-3'], fontsize=7.5); a.xaxis.set_minor_formatter(NullFormatter())
    if k != 'loss':
        a.set_yscale('log'); a.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5))); a.yaxis.set_major_formatter(plain); a.yaxis.set_minor_formatter(NullFormatter())
for a in ax[1]: a.set_xlabel('peak learning rate η')
ax[0, 0].set_ylabel('nats'); ax[0, 1].set_ylabel('neurons'); ax[1, 0].set_ylabel('neurons')
handle = lambda **kw: Line2D([], [], **kw)
ax[0, 0].legend(handles=[handle(marker='o', color=BLUE, label='λ = 0.1'), handle(marker='o', color=ORANGE, label='λ = 1'),
                         handle(marker='o', ls='', mfc='none', mec=INK, label='new run')], frameon=False, fontsize=8, loc='upper right')
fig.suptitle('Final loss and circuit size against the peak learning rate. Small dots are runs, rings the new runs, large dots cell means.\n'
             'Rule index: dn, gender, bracket, greater-than. Fact index: capital, language, city.', x=0.01, ha='left', fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.97))
FIG = os.path.join(HERE, 'figures'); os.makedirs(FIG, exist_ok=True)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, f'edge.{ext}'), dpi=150, metadata={'CreationDate': None} if ext == 'pdf' else None)
