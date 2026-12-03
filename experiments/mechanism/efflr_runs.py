# The runs of experiment 3 as the post hoc analyses use them (posthoc_efflr.py, stress_efflr.py, lr_or_loss.py).
#
# Runs: seeds 1-5 of the grid, the switches and the warmup-stable-decay arm; same-lambda re-runs are left out (they are
# near copies of their originals). A switch run takes its parent's checkpoints up to the branch step.
# Each run: seed, kind (grid, switch or wsd), lam, lr, cell, name, dir, st {step: train_state}, k0 {step: SVA-PP k50 on
# template seed 0, where accuracy is at least 0.9}, k (final SVA-PP k50, geometric mean over template seeds 0-3), loss,
# dose, and the summed effective learning rate C (MLP matrices) and Ctot (every matrix), both {step: sum up to it}.
# RESULTS_DIR is the first command-line argument of the script that imports this (default: results/).
# With EDGE=1 in the environment the five later runs of experiments/edge/ are read too (grid runs; kept out by default so
# that the tables of experiment 3 and of experiments/tasks/ stay as recorded).
import glob, json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
SEEDS_R = os.path.join(HERE, '..', 'seeds', 'results')
EDGE_R = os.path.join(HERE, '..', 'edge', 'results')
FINAL, FIRST = 4768, 1000          # section 5 uses checkpoints from step FIRST on (both lambdas pass the accuracy gate by 800)
MLP = ('gate_proj', 'up_proj', 'down_proj')
gmean = lambda xs: math.exp(np.mean(np.log(xs)))


def tq(df, q=0.975):
    """Student-t quantile, from the density integrated over the angle a, with t = sqrt(df) tan(a): no tail is cut off."""
    a = (np.arange(2000000) + 0.5) * (math.pi / 4000000); cdf = np.cumsum(np.cos(a) ** (df - 1))
    return float(math.sqrt(df) * math.tan(a[np.searchsorted(0.5 + 0.5 * cdf / cdf[-1], q)]))


def load(path):
    try: return {int(re.search(r'step(\d+)$', k).group(1)): v for k, v in json.load(open(path)).items()}
    except FileNotFoundError: return {}


def parse(name):
    m = re.fullmatch(r's(\d+)_wd([\d.]+)(?:_lr([\d.]+e-\d+))?', name)
    if m: return dict(seed=int(m[1]), kind='grid', lam=float(m[2]), lr=float(m[3] or 6e-4), cell=f"lambda {float(m[2]):g}, eta {m[3] or '6e-4'}")
    m = re.fullmatch(r's(\d+)_wd([\d.]+)to([\d.]+)_at(\d+)', name)
    if m: return dict(seed=int(m[1]), kind='switch', lam0=float(m[2]), lam=float(m[3]), at=int(m[4]), lr=6e-4, parent=f's{m[1]}_wd{m[2]}',
                      cell=f'lambda {float(m[2]):g} -> {float(m[3]):g} at {m[4]}')
    m = re.fullmatch(r's(\d+)_wd([\d.]+)_wsd', name)
    if m: return dict(seed=int(m[1]), kind='wsd', lam=float(m[2]), lr=6e-4, cell=f'lambda {float(m[2]):g}, WSD')
    return None


def states(d):
    return {ts['step']: ts for ts in (json.load(open(f)) for f in glob.glob(f'{d}/ckpt/step*/train_state.json'))}


def gated(d):
    """{step: k50} for template seed 0, where SVA accuracy is at least 0.9."""
    return {s: v['k50'] for s, v in load(f'{d}/sva_pp.json').items() if v.get('acc', 0) >= 0.9 and v.get('k50') and v['k50'] == v['k50']}


def summed(st, norm):
    """{step: sum of eta_t / norm(W_t) up to that step}, by the trapezoid rule on the checkpoints (eta rises from 0)."""
    steps = sorted(st); f = lambda s: st[s]['lr'] / norm(st[s]); c = {steps[0]: 0.5 * steps[0] * f(steps[0])}
    for a, b in zip(steps, steps[1:]): c[b] = c[a] + (b - a) * 0.5 * (f(a) + f(b))
    return c


runs = {}
for d in sorted(glob.glob(f'{SEEDS_R}/s[1-5]_wd*') + glob.glob(f'{R}/s*') + (glob.glob(f'{EDGE_R}/s*') if os.environ.get('EDGE') == '1' else [])):
    name = os.path.basename(d); r = parse(name)
    if not r or r.get('lam0') == r['lam'] or not (d.startswith(SEEDS_R) or os.path.exists(f'{d}/DONE')): continue
    ks = [load(f'{d}/{f}.json').get(FINAL, {}).get('k50') for f in ('sva_pp', 'sva_pp_t1', 'sva_pp_t2', 'sva_pp_t3')]
    if not all(ks) or any(k != k for k in ks): continue
    st, k0 = states(d), gated(d)
    if r['kind'] == 'switch':
        p = f"{SEEDS_R}/{r['parent']}"
        st.update({s: v for s, v in states(p).items() if s <= r['at']}); k0.update({s: v for s, v in gated(p).items() if s <= r['at']})
    r.update(name=name, dir=d, st=st, k0=k0, k=gmean(ks), loss=st[FINAL]['val_loss'], dose=st[FINAL]['int_lr_wd'],
             C=summed(st, lambda ts: math.sqrt(sum(ts['norms'][m] ** 2 for m in MLP))),
             Ctot=summed(st, lambda ts: math.sqrt(sum(v ** 2 for v in ts['norms'].values()))))
    runs[name] = r
cells = {}
for r in runs.values(): cells.setdefault(r['cell'], []).append(r)
const = [r for r in runs.values() if r['kind'] != 'switch']          # runs with one lambda throughout


def fit(y, *xs):
    """Least squares of y on the columns xs: R2, coefficients and their standard errors (intercept dropped)."""
    A = np.c_[(np.ones(len(y)),) + xs]; b, *_ = np.linalg.lstsq(A, y, rcond=None); rss = ((y - A @ b) ** 2).sum()
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * rss / (len(y) - A.shape[1]))
    return 1 - rss / ((y - y.mean()) ** 2).sum(), b, se


def k_half(curve):
    """Smallest k (log-interpolated) where min(nec, suf) reaches half of its own maximum (as in analyze.py)."""
    c = sorted((int(k), min(v)) for k, v in curve.items()); top = max(v for _, v in c); prev = None
    for k, v in c:
        if v >= top / 2:
            if prev is None: return float(k)
            k0, v0 = prev; t = (top / 2 - v0) / (v - v0 + 1e-9)
            return 2 ** (math.log2(k0) + t * (math.log2(k) - math.log2(k0)))
        prev = (k, v)


def final(r, f, key):
    """Geometric mean over the four template seeds of a positive quantity at the final checkpoint."""
    vs = [load(f"{r['dir']}/{f}{t}.json")[FINAL] for t in ('', '_t1', '_t2', '_t3')]
    return gmean([k_half(v['curve']) if key == 'k_half' else v[key] for v in vs])


def welch(a, b):
    """Ratio of geometric means a / b, its 95% interval and t (Welch, on logs)."""
    a, b = np.log(a), np.log(b); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); d, se = a.mean() - b.mean(), math.sqrt(va + vb)
    h = tq((va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))) * se
    return math.exp(d), math.exp(d - h), math.exp(d + h), d / se


def spearman(x, y):
    rank = lambda v: np.argsort(np.argsort(v))
    return np.corrcoef(rank(x), rank(y))[0, 1]

