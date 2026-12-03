# Analyze experiment 3 by the outcomes fixed before the runs (README: "Outcomes" and "Amendments"):
#   1. tuned comparison (primary): each lambda at its loss-optimal eta, ratio of SVA-PP k50, Welch interval
#   2. switch asymmetry: r_A2 - r_A1 over seeds 1-5, paired t interval
#   3. lambda against eta*lambda: ln k50 = a + b ln eta + g ln lambda + seed effects, over the grid
#   4. annealing: the lambda = 0.1 / lambda = 1 ratio in the warmup-stable-decay arm at steps 3750 and 4768
#   plus the same-lambda re-runs (noise floor) and secondary outcomes.
# The eta = 6e-4 cells are the seed experiment's runs (seeds 1-5; seed 0 is left out, see the amendments).
# Usage: analyze.py [RESULTS_DIR]   (default experiments/mechanism/results: run directories as pulled from the bucket's
#        mechanism/runs/ without weights; the seed experiment's runs are read from experiments/seeds/results)
# Writes RESULTS_DIR/summary.md.
import glob, json, math, os, re, statistics as st, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
SEEDS_R = os.path.join(HERE, '..', 'seeds', 'results')
FINAL, STABLE_END, BRANCH = 4768, 3750, 2000
TSEEDS = (0, 1, 2, 3)
step_of = lambda spec: int(re.search(r'step(\d+)$', spec.rstrip('/')).group(1))
gmean = lambda xs: math.exp(st.mean(math.log(x) for x in xs))
out = []
say = lambda s='': out.append(s)
fmt = lambda x, p=2: '—' if x is None else f'{x:.{p}f}'


def tq(df, q=0.975):
    """Student-t quantile by bisection on the CDF (regularized incomplete beta via continued fraction)."""
    def betacf(a, b, x):
        qab, qap, qam, c, d = a + b, a + 1, a - 1, 1.0, 1 - (a + b) * x / (a + 1)
        d = 1 / (d if abs(d) > 1e-30 else 1e-30); h = d
        for m in range(1, 300):
            m2 = 2 * m; aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30); c = 1 + aa / c if abs(c) > 1e-30 else 1e30; h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30); c = 1 + aa / c if abs(c) > 1e-30 else 1e30
            de = d * c; h *= de
            if abs(de - 1) < 1e-12: break
        return h
    def ibeta(a, b, x):
        if x <= 0: return 0.0
        if x >= 1: return 1.0
        lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
        return math.exp(lb) * betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - math.exp(lb) * betacf(b, a, 1 - x) / b
    cdf = lambda t: 1 - 0.5 * ibeta(df / 2, 0.5, df / (df + t * t)) if t > 0 else 0.5 * ibeta(df / 2, 0.5, df / (df + t * t))
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < q else (lo, mid)
    return (lo + hi) / 2


def load(path):
    try: return {step_of(k): v for k, v in json.load(open(path)).items()}
    except FileNotFoundError: return {}


def parse(name):
    m = re.fullmatch(r's(\d+)_wd([\d.]+)', name)
    if m: return dict(seed=int(m[1]), kind='grid', lam=float(m[2]), lr=6e-4)
    m = re.fullmatch(r's(\d+)_wd([\d.]+)_lr([\d.]+e-\d+)', name)
    if m: return dict(seed=int(m[1]), kind='grid', lam=float(m[2]), lr=float(m[3]))
    m = re.fullmatch(r's(\d+)_wd([\d.]+)to([\d.]+)_at(\d+)', name)
    if m: return dict(seed=int(m[1]), kind='switch', lam0=float(m[2]), lam=float(m[3]), at=int(m[4]), lr=6e-4)
    m = re.fullmatch(r's(\d+)_wd([\d.]+)_wsd', name)
    if m: return dict(seed=int(m[1]), kind='wsd', lam=float(m[2]), lr=6e-4)
    return None


runs = {}
for base in (SEEDS_R, R):
    for d in sorted(glob.glob(os.path.join(base, 's*'))):
        name = os.path.basename(d); r = parse(name)
        if r is None or r['seed'] == 0: continue
        r.update(name=name, dir=d)
        for task in ('sva_pp', 'sva_rc', 'gt'):
            r[task] = [load(f'{d}/{task}.json')] + [load(f'{d}/{task}_t{t}.json') for t in (1, 2, 3)]
        r['conf'] = load(f'{d}/conf.json')
        r['state'] = {}
        for f in glob.glob(f'{d}/ckpt/step*/train_state.json'):
            ts = json.load(open(f)); r['state'][ts['step']] = ts
        r['done'] = os.path.exists(f'{d}/DONE'); r['diverged'] = os.path.exists(f'{d}/DIVERGED')
        runs[name] = r


def k50(r, step=FINAL, task='sva_pp', tseeds=TSEEDS):
    """Geometric mean of k50 over template seeds at one step; None if any is missing or undefined."""
    vals = [r[task][t].get(step, {}).get('k50') for t in tseeds]
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals): return None
    return gmean(vals)


def loss(r, step=FINAL):
    return r['state'].get(step, {}).get('val_loss')


def name_grid(s, lam, lr):
    return f's{s}_wd{lam:.1f}' if lr == 6e-4 else f's{s}_wd{lam:.1f}_lr{lr_name(lr)}'


def lr_name(lr):
    m, e = f'{lr:.1e}'.split('e')
    return f"{m.rstrip('0').rstrip('.')}e{int(e)}"


grid = {}   # (lam, lr) -> {seed: run}
for r in runs.values():
    if r['kind'] == 'grid' and r['done']: grid.setdefault((r['lam'], r['lr']), {})[r['seed']] = r
diverged = [r['name'] for r in runs.values() if r['diverged']]

say('# Experiment 3: results')
say()
say(f'Runs read: {len(runs)} ({sum(r["done"] for r in runs.values())} finished, diverged: {", ".join(diverged) or "none"}).')
say('All k50 values are SVA-PP at the final checkpoint, geometric mean over template seeds 0-3, unless stated.')
say()

# ---- grid table
say('## The eta x lambda grid')
say()
say('| lambda | eta | eta*lambda | seeds | final val loss (mean) | k50 (geometric mean over seeds) | SD of ln k50 |')
say('|---|---|---|---|---|---|---|')
for (lam, lr), cell in sorted(grid.items()):
    ls = [loss(r) for r in cell.values() if loss(r) is not None]
    ks = [k50(r) for r in cell.values() if k50(r) is not None]
    say(f'| {lam:g} | {lr_name(lr)} | {lam * lr:.1e} | {",".join(map(str, sorted(cell)))} | {fmt(st.mean(ls), 4) if ls else "—"} | '
        f'{fmt(gmean(ks), 1) if ks else "—"}{f" (n = {len(ks)})" if ks and len(ks) < len(cell) else ""} | '
        f'{fmt(st.stdev(math.log(k) for k in ks), 2) if len(ks) > 1 else "—"} |')
say()

# ---- 1. tuned comparison
say('## 1. Tuned comparison (primary)')
say()
tuned = {}
BRACKETS = {(0.1, 4.8e-3), (1.0, 2.4e-3)}     # amendment 1: one seed unless their seed-1 loss is the lowest at their lambda
for lam in (0.1, 1.0):
    cells = {lr: cell for (l, lr), cell in grid.items() if l == lam}
    seed1 = {lr: loss(cell[1]) for lr, cell in cells.items() if 1 in cell and loss(cell[1]) is not None}
    cands, pending = [], []
    for lr, cell in sorted(cells.items()):
        s13 = [loss(cell[s]) for s in (1, 2, 3) if s in cell and loss(cell[s]) is not None]
        if len(s13) == 3: cands.append((st.mean(s13), lr))
        elif (lam, lr) in BRACKETS and lr in seed1 and seed1[lr] > min(seed1.values()):
            say(f'- lambda {lam:g}, eta {lr_name(lr)}: bracket cell, seed-1 loss {seed1[lr]:.4f} not the lowest at this lambda, so not a candidate.')
        else:
            pending.append(lr)
            say(f'- lambda {lam:g}, eta {lr_name(lr)}: seeds 1-3 incomplete ({len(s13)} of 3; seed-1 loss {fmt(seed1.get(lr), 4)}).')
    if pending or not cands:
        say(f'- lambda {lam:g}: the tuned eta is not decided yet' + (f' (waiting for {", ".join(map(lr_name, pending))})' if pending else '') + '.')
        continue
    cands.sort()
    say(f'- lambda {lam:g}: candidates by mean final loss over seeds 1-3: ' + ', '.join(f'{lr_name(lr)} ({l:.4f})' for l, lr in cands))
    lrs = sorted(lr for (l, lr) in grid if l == lam)
    tuned[lam] = cands[0][1]
    if tuned[lam] == max(lrs): say(f'  The tuned eta {lr_name(tuned[lam])} is the highest tested: the edge of the range.')
if len(tuned) == 2:
    a, b = grid[(0.1, tuned[0.1])], grid[(1.0, tuned[1.0])]
    la = [math.log(k50(r)) for s, r in a.items() if s <= 5 and k50(r)]
    lb = [math.log(k50(r)) for s, r in b.items() if s <= 5 and k50(r)]
    if len(la) > 1 and len(lb) > 1:
        d = st.mean(la) - st.mean(lb); va, vb = st.variance(la) / len(la), st.variance(lb) / len(lb)
        se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (len(la) - 1) + vb ** 2 / (len(lb) - 1))
        t = tq(df); lo, hi = math.exp(d - t * se), math.exp(d + t * se)
        verdict = ('survives tuning' if math.exp(d) >= 1.5 and lo > 1 else
                   'does not survive tuning' if math.exp(d) < 1.25 else 'is inconclusive')
        if len(la) < 5 or len(lb) < 5: verdict += ' (interim: the rule needs seeds 1-5 in both cells)'
        say()
        say(f'**Ratio k50(lambda 0.1, eta {lr_name(tuned[0.1])}) / k50(lambda 1, eta {lr_name(tuned[1.0])}) = {math.exp(d):.2f}** '
            f'(95% Welch CI {lo:.2f}-{hi:.2f}, df {df:.1f}; n = {len(la)} and {len(lb)}). By the rule, the effect **{verdict}**.')
say()

# ---- 2. switches
say('## 2. Switches at step 2000')
say()
say('Per seed, r = ln k50(lambda 0.1 full run) - ln k50(branch). Ratios are exp(r).')
say()
say('| seed | k50 lambda 0.1 | k50 lambda 1 | A1: 1 -> 0.1 | A2: 0.1 -> 1 | ratio A1 | ratio A2 | r_A2 - r_A1 |')
say('|---|---|---|---|---|---|---|---|')
diffs, rA1s, rA2s = [], [], []
for s in range(1, 6):
    base, hi_ = runs.get(f's{s}_wd0.1'), runs.get(f's{s}_wd1.0')
    a1, a2 = runs.get(f's{s}_wd1.0to0.1_at2000'), runs.get(f's{s}_wd0.1to1.0_at2000')
    kb, kh = (k50(base) if base else None), (k50(hi_) if hi_ else None)
    k1 = k50(a1) if a1 and a1['done'] else None; k2 = k50(a2) if a2 and a2['done'] else None
    r1 = math.log(kb / k1) if kb and k1 else None; r2 = math.log(kb / k2) if kb and k2 else None
    if r1 is not None: rA1s.append(r1)
    if r2 is not None: rA2s.append(r2)
    if r1 is not None and r2 is not None: diffs.append(r2 - r1)
    say(f'| {s} | {fmt(kb, 1)} | {fmt(kh, 1)} | {fmt(k1, 1)} | {fmt(k2, 1)} | {fmt(math.exp(r1) if r1 is not None else None)} | '
        f'{fmt(math.exp(r2) if r2 is not None else None)} | {fmt(r2 - r1 if r1 is not None and r2 is not None else None)} |')
say()
for nm, v in (('A1 (1 -> 0.1)', rA1s), ('A2 (0.1 -> 1)', rA2s)):
    if len(v) > 1:
        se = st.stdev(v) / math.sqrt(len(v)); t = tq(len(v) - 1)
        say(f'- {nm}: geometric-mean ratio against lambda 0.1 {math.exp(st.mean(v)):.2f} ({math.exp(st.mean(v) - t * se):.2f}-{math.exp(st.mean(v) + t * se):.2f}), n = {len(v)}.')
if len(diffs) > 1:
    m, se = st.mean(diffs), st.stdev(diffs) / math.sqrt(len(diffs)); t = tq(len(diffs) - 1)
    say(f'- **Asymmetry r_A2 - r_A1 = {m:.2f}** (95% CI {m - t * se:.2f} to {m + t * se:.2f}, n = {len(diffs)}). '
        + ('Above 0 with a CI excluding 0: favors (a) or (b) over (c).' if m - t * se > 0 else
           'The CI includes 0.' if m + t * se > 0 else 'Below 0 with a CI excluding 0.'))
if rA1s and len(rA1s) >= 5:
    g = math.exp(st.mean(rA1s))
    say(f'- A3 rule: A1 keeps {g:.2f}x against lambda 0.1; A3 {"runs" if g >= 1.5 else "does not run"} (threshold 1.5x).')
rA3s = []
for s in range(1, 6):
    base, a3, a1 = runs.get(f's{s}_wd0.1'), runs.get(f's{s}_wd1.0to0.1_at1250'), runs.get(f's{s}_wd1.0to0.1_at2000')
    if base and a3 and a3['done'] and k50(base) and k50(a3):
        rA3s.append(math.log(k50(base) / k50(a3)))
        say(f'- A3 (1 -> 0.1 at step 1250), seed {s}: k50 {k50(a3):.1f}, ratio against lambda 0.1 {k50(base) / k50(a3):.2f}'
            + (f', against A1 {k50(a1) / k50(a3):.2f}' if a1 and a1['done'] and k50(a1) else ''))
if len(rA3s) > 1:
    se = st.stdev(rA3s) / math.sqrt(len(rA3s)); t = tq(len(rA3s) - 1)
    say(f'- A3: geometric-mean ratio against lambda 0.1 {math.exp(st.mean(rA3s)):.2f} '
        f'({math.exp(st.mean(rA3s) - t * se):.2f}-{math.exp(st.mean(rA3s) + t * se):.2f}), n = {len(rA3s)}.')
say()

# ---- re-runs
say('## Same-lambda re-runs from step 2000')
say()
say('d = ln k50(re-run) - ln k50(original run). Both continue from the same state, so var(d) = 2 var(re-run noise).')
say()
for lam in (0.1, 1.0):
    ds = []
    for s in range(1, 6):
        o, rr = runs.get(f's{s}_wd{lam:.1f}'), runs.get(f's{s}_wd{lam:.1f}to{lam:.1f}_at2000')
        if o and rr and rr['done'] and k50(o) and k50(rr):
            ds.append(math.log(k50(rr) / k50(o)))
            say(f'- lambda {lam:g}, seed {s}: original {k50(o):.1f}, re-run {k50(rr):.1f}, ratio {k50(rr) / k50(o):.2f}; '
                f'final loss {loss(o):.4f} vs {loss(rr):.4f}')
    seed_sd = [math.log(k50(runs[f's{s}_wd{lam:.1f}'])) for s in range(1, 6) if f's{s}_wd{lam:.1f}' in runs]
    if ds:
        noise = math.sqrt(st.mean(d * d for d in ds) / 2)
        say(f'- lambda {lam:g}: re-run noise SD of ln k50 {noise:.2f} (from {len(ds)} pairs), against a seed SD of '
            f'{st.stdev(seed_sd):.2f} over seeds 1-5.')
say()

# ---- 3. regression
say('## 3. lambda against eta*lambda')
say()
rows = [(math.log(lr), math.log(lam), s, math.log(k50(r)), math.log(k50(r, tseeds=(0,))))
        for (lam, lr), cell in grid.items() for s, r in cell.items() if k50(r) and k50(r, tseeds=(0,))]
if len(rows) > 8 and len({x[0] for x in rows}) > 1 and len({x[1] for x in rows}) > 1:
    seeds = sorted({x[2] for x in rows})
    for col, label in ((4, 'template seed 0 (fixed before the runs)'), (3, 'mean over template seeds 0-3')):
        X = np.array([[x[0], x[1]] + [1.0 * (x[2] == s) for s in seeds] for x in rows]); y = np.array([x[col] for x in rows])
        if np.linalg.matrix_rank(X) < X.shape[1]: say(f'- {label}: design not of full rank yet'); continue
        beta, *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ beta; dof = len(y) - X.shape[1]
        cov = np.linalg.inv(X.T @ X) * (res @ res) / dof; se = np.sqrt(np.diag(cov))
        dbg = beta[0] - beta[1]; sd = math.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
        say(f'- {label}: b (ln eta) = {beta[0]:.2f} +- {se[0]:.2f}, g (ln lambda) = {beta[1]:.2f} +- {se[1]:.2f}, '
            f'b - g = {dbg:.2f} +- {sd:.2f}; residual SD {math.sqrt(res @ res / dof):.2f}, {len(y)} runs, {dof} df.')
    say('- Signs: k50 falls as lambda rises, so the shrink shows as g < 0. b = g favors (b) or (c); b = 0 with g < 0 favors (a).')
say()

# ---- 4. annealing
say('## 4. Annealing (warmup-stable-decay arm)')
say()
for step in (STABLE_END, FINAL):
    rs = []
    for s in (1, 2, 3):
        a, b = runs.get(f's{s}_wd0.1_wsd'), runs.get(f's{s}_wd1.0_wsd')
        if a and b and k50(a, step) and k50(b, step): rs.append(math.log(k50(a, step) / k50(b, step)))
    cos = []
    for s in (1, 2, 3):
        a, b = runs.get(f's{s}_wd0.1'), runs.get(f's{s}_wd1.0')
        if a and b and k50(a, step, tseeds=(0,)) and k50(b, step, tseeds=(0,)):
            cos.append(math.log(k50(a, step, tseeds=(0,)) / k50(b, step, tseeds=(0,))))
    if rs:
        say(f'- step {step}: WSD ratio lambda 0.1 / lambda 1 = {math.exp(st.mean(rs)):.2f} (seeds: '
            + ', '.join(f'{math.exp(x):.2f}' for x in rs) + f'); cosine runs, template seed 0: '
            + (f'{math.exp(st.mean(cos)):.2f}' if cos else '—'))
say()

# ---- secondary
def k_half(curve):
    """Smallest k (log-interpolated) where min(nec, suf) reaches half of its own maximum over the curve, and that maximum.
    For greater-than, whose necessity can top out near 0.6 (as in experiments/seeds/analyze.py)."""
    c = sorted((int(k), min(v)) for k, v in curve.items()); top = max(v for _, v in c); prev = None
    for k, v in c:
        if v >= top / 2:
            if prev is None: return float(k), top
            k0, v0 = prev; t = (top / 2 - v0) / (v - v0 + 1e-9)
            return 2 ** (math.log2(k0) + t * (math.log2(k) - math.log2(k0))), top
        prev = (k, v)


groups = {f'lambda {lam:g}, eta {lr_name(lr)}': list(cell.values()) for (lam, lr), cell in sorted(grid.items())}
for r in sorted(runs.values(), key=lambda r: (r['kind'], r.get('at', 0), r['lam'], r['seed'])):
    if r['kind'] == 'grid' or r.get('lam0') == r['lam'] or not r['done'] or r['seed'] > 5: continue
    label = f"lambda {r['lam0']:g} -> {r['lam']:g} at {r['at']}" if r['kind'] == 'switch' else f"lambda {r['lam']:g}, WSD"
    groups.setdefault(label, []).append(r)
KINDS = (('embedding', ('embed_tokens',)), ('attention', ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
         ('MLP', ('gate_proj', 'up_proj', 'down_proj')), ('unembedding', ('lm_head',)))
say('## Secondary outcomes (final checkpoint)')
say()
say('Greater-than: k at half of its own ceiling, and the ceiling (the largest min(necessity, sufficiency) over k), both on template seeds 0-3.')
say()
say('| run group | n | SVA-RC k50 | greater-than k at half ceiling | greater-than ceiling | generic k50 | val loss |')
say('|---|---|---|---|---|---|---|')
for label, rs in groups.items():
    rc = [k50(r, task='sva_rc') for r in rs if k50(r, task='sva_rc')]
    gt = [[k_half(r['gt'][t][FINAL]['curve']) for t in TSEEDS] for r in rs if all(r['gt'][t].get(FINAL, {}).get('curve') for t in TSEEDS)]
    gen = [r['conf'].get(FINAL, {}).get('gen_neuron', {}).get('k50') for r in rs]
    gen = [g for g in gen if isinstance(g, (int, float)) and not math.isnan(g)]
    ls = [loss(r) for r in rs if loss(r)]
    say(f'| {label} | {len(rs)} | {fmt(gmean(rc), 1) if rc else "—"} | '
        f'{fmt(gmean([gmean([k for k, _ in g]) for g in gt]), 0) if gt else "—"} | {fmt(st.mean(c for g in gt for _, c in g), 2) if gt else "—"} | '
        f'{fmt(gmean(gen), 0) if gen else "—"} | {fmt(st.mean(ls), 4) if ls else "—"} |')
say()
say('Weight norms at the final checkpoint (Frobenius norm over all matrices of a kind, mean over seeds):')
say()
say('| run group | ' + ' | '.join(k for k, _ in KINDS) + ' | all |')
say('|---|' + '---|' * (len(KINDS) + 1))
for label, rs in groups.items():
    ns = [r['state'][FINAL]['norms'] for r in rs if FINAL in r['state']]
    if not ns: continue
    cols = [st.mean(math.sqrt(sum(n[m] ** 2 for m in ms)) for n in ns) for _, ms in KINDS]
    say(f'| {label} | ' + ' | '.join(f'{c:.1f}' for c in cols) + f' | {st.mean(math.sqrt(sum(v ** 2 for v in n.values())) for n in ns):.1f} |')
say()

# ---- secondary: other thresholds and a threshold-free concentration (README, "Secondary, reported regardless")
def k_at(curve, tau):
    """Smallest k (log-interpolated) where min(nec, suf) reaches tau; None if it never does (as in sweep_k50.py)."""
    c = sorted((int(k), min(v)) for k, v in curve.items()); prev = None
    for k, v in c:
        if v >= tau:
            if prev is None: return float(k)
            k0, v0 = prev; t = (tau - v0) / (v - v0 + 1e-9)
            return 2 ** (math.log2(k0) + t * (math.log2(k) - math.log2(k0)))
        prev = (k, v)


def k_tau(r, tau, step=FINAL):
    """k at threshold tau, geometric mean over template seeds 0-3; None if any is missing."""
    cs = [r['sva_pp'][t].get(step, {}).get('curve') for t in TSEEDS]
    ks = [k_at(c, tau) if c else None for c in cs]
    return gmean(ks) if all(ks) else None


def conc(r, step=FINAL):
    """Mean of min(nec, suf) over k = 16, 32, ..., 256, averaged over template seeds 0-3: higher is more concentrated."""
    cs = [r['sva_pp'][t].get(step, {}).get('curve') for t in TSEEDS]
    if not all(cs): return None
    return st.mean(st.mean(min(c[str(k)]) for k in (16, 32, 64, 128, 256)) for c in cs)


TAUS = (0.3, 0.4, 0.5, 0.6, 0.7)
say('## Thresholds other than 0.5, and a threshold-free concentration')
say()
say('k at each threshold of min(necessity, sufficiency), geometric mean over template seeds 0-3 and then over seeds. '
    'Concentration: mean of min(necessity, sufficiency) over k = 16-256, higher = fewer neurons carry the effect.')
say()
say('| lambda | eta | n | ' + ' | '.join(f'k at {t}' for t in TAUS) + ' | concentration |')
say('|---|---|---|' + '---|' * len(TAUS) + '---|')
for (lam, lr), cell in sorted(grid.items()):
    ks = {t: [k_tau(r, t) for r in cell.values()] for t in TAUS}
    cc = [conc(r) for r in cell.values() if conc(r) is not None]
    say(f'| {lam:g} | {lr_name(lr)} | {len(cell)} | ' + ' | '.join(fmt(gmean(v), 1) if v and all(v) else '—' for v in ks.values())
        + f' | {fmt(st.mean(cc), 3) if cc else "—"}{f" (n = {len(cc)})" if cc and len(cc) < len(cell) else ""} |')
say()
pairs = [('eta 6e-4 at both', (0.1, 6e-4), (1.0, 6e-4))]
if len(tuned) == 2: pairs.append(('tuned eta at each', (0.1, tuned[0.1]), (1.0, tuned[1.0])))
for label, ca, cb in pairs:
    a, b = grid.get(ca, {}), grid.get(cb, {})
    parts = []
    for t in TAUS:
        ka = [k_tau(r, t) for s, r in a.items() if s <= 5]; kb = [k_tau(r, t) for s, r in b.items() if s <= 5]
        if ka and kb and all(ka) and all(kb): parts.append(f'{t}: {gmean(ka) / gmean(kb):.2f}')
    ca_ = [conc(r) for s, r in a.items() if s <= 5 and conc(r) is not None]; cb_ = [conc(r) for s, r in b.items() if s <= 5 and conc(r) is not None]
    say(f'- {label}: ratio lambda 0.1 / lambda 1 by threshold, ' + ', '.join(parts)
        + (f'; concentration lambda 1 minus lambda 0.1 {st.mean(cb_) - st.mean(ca_):+.3f}' if ca_ and cb_ else '') + '.')
say()

os.makedirs(R, exist_ok=True)
open(os.path.join(R, 'summary.md'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))

# ---- figure (experiments/mechanism/figures/mechanism.{pdf,png}); each panel draws whatever runs exist so far
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

FIG = os.path.join(HERE, 'figures'); os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, GREY, INK = '#2a78d6', '#eb6834', '#8c8c8c', '#1a1a1a'
COLOR = {0.1: BLUE, 1.0: ORANGE}               # the two main lambdas, as in the seed experiment's figure
SIDE = {0.5: 's', 2.0: 'D'}                    # one-eta side cells: gray markers with direct labels
NUDGE = {0.5: (6, 7), 2.0: (6, -9)}            # label offsets: both side cells sit at the same eta*lambda as (6e-4, 1)


def series(r, key='k50'):
    """{tokens in B: value} at every checkpoint; k50 is template seed 0, and only where SVA-PP accuracy >= 0.9."""
    pts = {}
    for step, ts in r['state'].items():
        if key == 'val': y = ts.get('val_loss')
        else:
            v = r['sva_pp'][0].get(step, {}); y = v.get('k50') if v.get('acc', 0) >= 0.9 else None
        if y is not None and not (isinstance(y, float) and math.isnan(y)): pts[ts['tokens'] / 1e9] = y
    return pts


def with_parent(r, parent, key='k50'):
    """A branch's curve, starting from its parent's value at the branch point."""
    c = series(r, key); x0 = r.get('at', BRANCH) * 524288 / 1e9
    p = series(parent, key) if parent else {}
    near = [x for x in p if abs(x - x0) < 1e-3]
    if near: c[near[0]] = p[near[0]]
    return c


def mean_curve(curves):
    common = sorted(set.intersection(*[set(c) for c in curves])) if curves else []
    return common, [gmean([c[x] for c in curves]) for x in common]


def logy(ax):
    ax.set_yscale('log'); ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); ax.yaxis.set_minor_formatter(NullFormatter())


def logx(ax):
    ax.set_xscale('log'); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); ax.xaxis.set_minor_formatter(NullFormatter())


fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
(ax_loss, ax_k, ax_el), (ax_sw, ax_rr, ax_wsd) = axes

# (a, b) final loss and k50 against eta; (c) k50 against eta * lambda
for ax, val, title in ((ax_loss, loss, 'Final validation loss'), (ax_k, k50, 'Final SVA-PP k50 (neurons)')):
    for lam in sorted({l for l, _ in grid}):
        cells = sorted((lr, cell) for (l, lr), cell in grid.items() if l == lam)
        pts = [(lr, [val(r) for r in cell.values() if val(r)]) for lr, cell in cells]
        pts = [(lr, v) for lr, v in pts if v]
        if not pts: continue
        mean = st.mean if val is loss else gmean
        if lam in COLOR:
            for lr, v in pts: ax.plot([lr] * len(v), v, 'o', color=COLOR[lam], ms=4, alpha=0.4, mec='none')
            ax.plot([p[0] for p in pts], [mean(p[1]) for p in pts], '-o', color=COLOR[lam], lw=2, ms=5, label=f'λ = {lam:g}')
            if lam in tuned:   # ring around the tuned cell
                v = dict(pts).get(tuned[lam])
                if v: ax.plot([tuned[lam]], [mean(v)], 'o', ms=13, mfc='none', mec=COLOR[lam], mew=1.5)
        else:
            for lr, v in pts:
                ax.plot([lr] * len(v), v, SIDE.get(lam, 'o'), color=GREY, ms=4, alpha=0.5, mec='none')
                ax.plot([lr], [mean(v)], SIDE.get(lam, 'o'), color=GREY, ms=6)
                ax.annotate(f'λ = {lam:g}', (lr, mean(v)), xytext=NUDGE.get(lam, (6, 0)), textcoords='offset points', fontsize=8, color='#555', va='center')
    logx(ax); ax.set_xlabel('Peak learning rate η', fontsize=9); ax.set_title(title, fontsize=10, loc='left')
    if val is k50: logy(ax)
ax_loss.legend(frameon=False, fontsize=9, title='ring: tuned η', title_fontsize=8, alignment='left')

for (lam, lr), cell in sorted(grid.items()):
    ks = [k50(r) for r in cell.values() if k50(r)]
    if not ks: continue
    c, mk = COLOR.get(lam, GREY), ('o' if lam in COLOR else SIDE.get(lam, 'o'))
    ax_el.plot([lam * lr] * len(ks), ks, mk, color=c, ms=4, alpha=0.4, mec='none')
    ax_el.plot([lam * lr], [gmean(ks)], mk, color=c, ms=7, mec='white', mew=0.8)
    if lam not in COLOR: ax_el.annotate(f'λ = {lam:g}', (lam * lr, gmean(ks)), xytext=NUDGE.get(lam, (6, 0)), textcoords='offset points', fontsize=8, color='#555', va='center')
logx(ax_el); logy(ax_el); ax_el.set_xlabel('ηλ', fontsize=9)
ax_el.set_title('Final SVA-PP k50 against ηλ (cell means large)', fontsize=10, loc='left')

# (d) switches at step 2000: geometric mean over seeds of k50 (template seed 0) through training
for lam in (0.1, 1.0):
    cs = [series(runs[f's{s}_wd{lam:.1f}']) for s in range(1, 6) if f's{s}_wd{lam:.1f}' in runs]
    if cs:
        x, y = mean_curve(cs); ax_sw.plot(x, y, '-', color=COLOR[lam], lw=2, label=f'λ = {lam:g} throughout ({len(cs)} seeds)')
for a, b, at, ls_, lab in ((1.0, 0.1, 2000, '--', 'A1: 1 → 0.1 at 2,000'), (0.1, 1.0, 2000, '--', 'A2: 0.1 → 1 at 2,000'),
                          (1.0, 0.1, 1250, ':', 'A3: 1 → 0.1 at 1,250')):
    cs = [with_parent(runs[n], runs.get(f's{s}_wd{a:.1f}')) for s in range(1, 6)
          for n in [f's{s}_wd{a:.1f}to{b:.1f}_at{at}'] if n in runs and runs[n]['done']]
    if cs:
        x, y = mean_curve(cs); ax_sw.plot(x, y, ls_, color=COLOR[b], lw=2, label=f'{lab} ({len(cs)} seeds)')
        ax_sw.axvline(at * 524288 / 1e9, color=INK, lw=0.8, ls=':')
logy(ax_sw); ax_sw.legend(frameon=False, fontsize=8); ax_sw.set_xlabel('Training tokens (B)', fontsize=9)
ax_sw.set_title('SVA-PP k50 (template seed 0), switching λ', fontsize=10, loc='left')

# (e) same-lambda re-runs: re-run over original, per seed, after the branch point
for lam in (0.1, 1.0):
    for s in range(1, 6):
        o, rr = runs.get(f's{s}_wd{lam:.1f}'), runs.get(f's{s}_wd{lam:.1f}to{lam:.1f}_at2000')
        if not (o and rr and rr['done']): continue
        a, b = series(o), series(rr)
        xs = sorted(x for x in set(a) & set(b))
        if xs: ax_rr.plot(xs, [b[x] / a[x] for x in xs], '-', color=COLOR[lam], lw=1, alpha=0.7)
    ax_rr.plot([], [], '-', color=COLOR[lam], label=f'λ = {lam:g}, one line per seed')
ax_rr.axhline(1, color=INK, lw=0.8, ls=':'); logy(ax_rr); ax_rr.legend(frameon=False, fontsize=8)
ax_rr.set_xlabel('Training tokens (B)', fontsize=9)
ax_rr.set_title('Same-λ re-run from step 2,000: k50 re-run / original', fontsize=10, loc='left')

# (f) warmup-stable-decay against cosine, seeds 1-3
for lam in (0.1, 1.0):
    for kind, ls_, lab in (('', '-', 'cosine'), ('_wsd', '--', 'warmup-stable-decay')):
        cs = [series(runs[n]) for s in (1, 2, 3) for n in [f's{s}_wd{lam:.1f}{kind}'] if n in runs and runs[n]['done']]
        if cs:
            x, y = mean_curve(cs); ax_wsd.plot(x, y, ls_, color=COLOR[lam], lw=2, label=f'λ = {lam:g}, {lab} ({len(cs)} seeds)')
ax_wsd.axvline(STABLE_END * 524288 / 1e9, color=INK, lw=0.8, ls=':')
logy(ax_wsd); ax_wsd.legend(frameon=False, fontsize=8); ax_wsd.set_xlabel('Training tokens (B)', fontsize=9)
ax_wsd.set_title('SVA-PP k50 (template seed 0), cosine against WSD', fontsize=10, loc='left')

for ax in axes.flat:
    ax.grid(alpha=0.25, lw=0.5); ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, f'mechanism.{ext}'), dpi=150, metadata={'CreationDate': None} if ext == 'pdf' else None)
