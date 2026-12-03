# What the analyses of experiments/size/ and experiments/small/ share: how a run is read and measured.
# Measures as in experiments/edge/analyze.py: a run's k on a task is the geometric mean of k50 over template seeds 0-3, if
# accuracy is at least GATE on the clean and on the corrupted prompts on every template seed; greater-than is measured at
# half of its curve's maximum; verb and the fact tasks with k_cap (the smallest k where the curve reaches half of its
# ceiling, the ceiling counted as at most 1).
import glob, json, math, os, re, sys
import numpy as np

os.environ['EDGE'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.join(HERE, '..', 'mechanism'))
from efflr_runs import FINAL, gmean, runs as SMALL, fit, welch, tq, load, k_half      # noqa: E402

TR153, GATE = os.path.join(HERE, '..', 'tasks', 'results'), 0.85
NEW = ('dn', 'gender', 'bracket', 'verb', 'capital', 'language', 'city', 'capital4', 'continent')
RULE, FACT = ('dn', 'gender', 'bracket', 'gt'), ('capital', 'language', 'city')
NAMES = dict(idx='rule index', dn='dn', gender='gender', bracket='bracket', gt='greater-than', pp='SVA-PP', rc='SVA-RC',
             verb_c='verb (k_cap)', fidx_c='fact index (k_cap)')
KEYS = ('idx', 'dn', 'gender', 'bracket', 'gt', 'pp', 'rc', 'verb_c', 'fidx_c')
THR = (0.3, 0.4, 0.5, 0.6)
fmt = lambda v: f'{v:,.0f}' if v >= 100 else f'{v:.0f}' if v >= 10 else f'{v:.1f}'
eta = lambda v: f'{v:.1e}'.replace('.0e', 'e').replace('e-0', 'e-')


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


def measures(name, d, taskfile, seed, lr):
    """Everything the analysis uses about one finished run; None if the instance's scores of the final checkpoint are missing."""
    try: st = json.load(open(f'{d}/ckpt/step{FINAL}/train_state.json'))
    except FileNotFoundError: return None
    r = dict(name=name, dir=d, seed=seed, lr=lr, loss=st['val_loss'], acc={}, bad=())
    for key, f, how in (('pp', 'sva_pp', 'k50'), ('rc', 'sva_rc', 'k50'), ('gt', 'gt', 'k_half')):
        vs = [load(f'{d}/{f}{t}.json').get(FINAL) for t in ('', '_t1', '_t2', '_t3')]
        if not all(vs): return None
        ks = [k_half(v['curve']) if how == 'k_half' else v['k50'] for v in vs]
        if all(k and k == k for k in ks): r[key] = gmean(ks)
    td = json.load(open(taskfile)).get(f'{name}/ckpt/step{FINAL}', {}) if os.path.exists(taskfile) else {}
    for t in NEW:
        v = [td.get(f'{t}/t{s}/src') for s in range(4)]
        if not all(v): continue
        r['acc'][t] = min(min(x['acc'], x['acc_s']) for x in v)
        if r['acc'][t] < GATE: r['bad'] += (f'{t} fails the gate ({r["acc"][t]:.2f})',); continue
        top = [max(min(p) for p in x['curve'].values()) for x in v]
        r[t + '_top'] = float(np.mean(top)); kc = [k_at(x['curve'], min(tp, 1) / 2) for x, tp in zip(v, top)]
        if all(kc): r[t + '_c'] = gmean(kc)
        if all(x['k50'] == x['k50'] for x in v): r[t] = gmean([x['k50'] for x in v])
        else: r['bad'] += (f'{t} has no k50',)
        for th in THR:                                       # other thresholds, for section 5
            kt = [k_at(x['curve'], th) for x in v]
            if all(kt): r[f'{t}@{th}'] = gmean(kt)
    for th in THR:
        for nm, ts in (('r3', RULE[:3]), ('f3', FACT)):
            if all(f'{t}@{th}' in r for t in ts): r[f'{nm}@{th}'] = gmean([r[f'{t}@{th}'] for t in ts])
    if all(t + '_c' in r for t in FACT): r['fidx_c'] = gmean([r[t + '_c'] for t in FACT])
    if all(t + '_top' in r for t in FACT): r['ftop'] = float(np.mean([r[t + '_top'] for t in FACT]))
    return r


def finished(R, prefix):
    """The runs NAME = PREFIX_sSEED_wd0.1_lrETA in the results directory R: (measured runs, notes on those left out)."""
    runs, absent = [], []
    for d in sorted(glob.glob(f'{R}/{prefix}_s*')):
        name = os.path.basename(d); m = re.fullmatch(r'd(\d+)_s(\d+)_wd0\.1_lr([\d.]+e-\d+)', name)
        if not m: continue
        if os.path.exists(f'{d}/STOPPED'): absent.append(f'`{name}` was stopped (rule 5): {open(f"{d}/STOPPED").read().strip()}'); continue
        if os.path.exists(f'{d}/DIVERGED'): absent.append(f'`{name}` diverged: {open(f"{d}/DIVERGED").read().strip()}'); continue
        r = measures(name, d, os.path.join(R, 'tasks', name + '.json'), int(m[2]), float(m[3])) if os.path.exists(f'{d}/DONE') else None
        if r is None or not r['acc']: absent.append(f'`{name}` is not finished or not scored'); continue
        runs.append(r)
    return runs, absent


def reference():
    """The 153M runs at lambda = 0.1: every grid run."""
    out = []
    for n, s in sorted(SMALL.items()):
        if s['kind'] == 'grid' and s['lam'] == 0.1:
            r = measures(n, s['dir'], os.path.join(TR153, n + '.json'), s['seed'], s['lr'])
            if r: out.append(r)
    return out
