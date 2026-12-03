# Analyze the seed experiment: the primary outcome and decision rule, secondary outcomes, and trajectories.
# Usage: analyze.py RESULTS_DIR   (RESULTS_DIR/s{seed}_wd{lambda}/ holds the score files, log.jsonl and
#                                  ckpt/step*/train_state.json, as pulled from the instance without the weights)
# Writes RESULTS_DIR/summary.md and experiments/seeds/figures/seeds.{pdf,png}.
import glob, itertools, json, math, os, re, statistics as st, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

R = sys.argv[1]
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures'); os.makedirs(FIG, exist_ok=True)
LAMS = ('0.1', '1.0')
COLORS = {'0.1': '#2a78d6', '1.0': '#eb6834'}
FINAL, LATE = 4768, (4250, 4500, 4768)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145}
step_of = lambda spec: int(re.search(r'step(\d+)$', spec.rstrip('/')).group(1))
gmean = lambda xs: math.exp(st.mean(math.log(x) for x in xs))
out = []
say = lambda s='': out.append(s)


def load(path):
    try: return {step_of(k): v for k, v in json.load(open(path)).items()}
    except FileNotFoundError: return {}


runs = {}
for d in sorted(glob.glob(os.path.join(R, 's*_wd*'))):
    m = re.search(r's(\d+)_wd([\d.]+)$', d)
    if not m: continue
    s, lam = int(m.group(1)), m.group(2)
    r = dict(dir=d, seed=s, lam=lam)
    for task in ('sva_pp', 'sva_rc', 'gt'):
        r[task] = [load(f'{d}/{task}.json')] + [load(f'{d}/{task}_t{t}.json') for t in (1, 2, 3)]
    r['heads'], r['conf'] = load(f'{d}/heads.json'), load(f'{d}/conf.json')
    r['state'] = {}
    for f in glob.glob(f'{d}/ckpt/step*/train_state.json'):
        ts = json.load(open(f)); r['state'][ts['step']] = ts
    r['done'] = os.path.exists(f'{d}/DONE') or os.path.exists(f'{d}/PILOT')
    runs[(s, lam)] = r


def k50(r, task, step, seeds=(0, 1, 2, 3)):
    """Geometric mean of k50 over template seeds at one step; None if any is missing or undefined."""
    vals = [r[task][t].get(step, {}).get('k50') for t in seeds]
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals): return None
    return gmean(vals)


def k_at(curve, tau):
    """Smallest k (log-interpolated) where min(nec, suf) reaches tau; None if it never does."""
    c = sorted((int(k), min(v)) for k, v in curve.items()); prev = None
    for k, v in c:
        if v >= tau:
            if prev is None: return float(k)
            k0, v0 = prev; t = (tau - v0) / (v - v0 + 1e-9)
            return 2 ** (math.log2(k0) + t * (math.log2(k) - math.log2(k0)))
        prev = (k, v)


def k_half(curve):
    """Smallest k (log-interpolated) where min(nec, suf) reaches half of its own maximum over the curve. Post hoc, for
    greater-than: at lambda = 1 its necessity tops out near 0.6, so the absolute 0.5 threshold sits near the ceiling."""
    c = sorted((int(k), min(v)) for k, v in curve.items()); top = max(v for _, v in c) / 2; prev = None
    for k, v in c:
        if v >= top:
            if prev is None: return float(k)
            k0, v0 = prev; t = (top - v0) / (v - v0 + 1e-9)
            return 2 ** (math.log2(k0) + t * (math.log2(k) - math.log2(k0)))
        prev = (k, v)


TAUS = (0.3, 0.4, 0.6, 0.7)
for r in runs.values():  # derived task: greater-than k at half its ceiling, and the ceiling itself
    r['gt_half'] = [{st_: dict(k50=k_half(v['curve'])) for st_, v in t.items()} for t in r['gt']]
    r['gt_ceil'] = [{st_: dict(k50=max(min(x) for x in v['curve'].values())) for st_, v in t.items()} for t in r['gt']]
    for tau in TAUS:  # SVA-PP k at other thresholds than 0.5 (post hoc): necessity curves are shallow
        r[f'sva_tau{tau}'] = [{st_: dict(k50=k_at(v['curve'], tau)) for st_, v in t.items()} for t in r['sva_pp']]


WINDOW = (3500, 3750, 4000, 4250, 4500, 4768)   # late window, template seed 0 only (seed 0 has only the final step)
for r in runs.values():  # exact_k50.py output: k50 with neurons ranked by exact single-neuron ablation, and by attribution
    ex = load(f"{r['dir']}/exact_pp.json")
    r['sva_exact'] = [{t: dict(k50=v['k50_exact']) for t, v in ex.items()}, {}, {}, {}]
    r['sva_exact_attr'] = [{t: dict(k50=v['k50_attr']) for t, v in ex.items()}, {}, {}, {}]


def nec_mean(r, step):
    """Mean of min(nec, suf) over k = 16, 32, ..., 256 for SVA-PP template seed 0: a threshold-free concentration."""
    c = r['sva_pp'][0].get(step, {}).get('curve')
    return st.mean(min(c[str(k)] if str(k) in c else c[k]) for k in (16, 32, 64, 128, 256)) if c else None


def paired(task, steps=(FINAL,), seeds_needed=None, tseeds=(0, 1, 2, 3)):
    """Per seed: ln k50(0.1) - ln k50(1), each the geometric mean over template seeds and the given steps."""
    rs = {}
    for s in sorted({k[0] for k in runs}):
        if seeds_needed is not None and s not in seeds_needed: continue
        a, b = runs.get((s, '0.1')), runs.get((s, '1.0'))
        if not a or not b: continue
        ka = [k50(a, task, t, tseeds) for t in steps]; kb = [k50(b, task, t, tseeds) for t in steps]
        if None in ka or None in kb: continue
        rs[s] = math.log(gmean(ka)) - math.log(gmean(kb))
    return rs


def summarize(rs):
    """Geometric-mean ratio, paired-t 95% interval, sign-flip permutation p (two-sided), positives."""
    v = list(rs.values()); n = len(v)
    if n < 2: return None
    m, sd = st.mean(v), st.stdev(v); se = sd / math.sqrt(n); t = T975.get(n - 1, 1.96)
    flips = [sum(x * sg for x, sg in zip(v, signs)) / n for signs in itertools.product((1, -1), repeat=n)]
    p = sum(abs(f) >= abs(m) - 1e-12 for f in flips) / len(flips)
    return dict(n=n, ratio=math.exp(m), lo=math.exp(m - t * se), hi=math.exp(m + t * se), sd=sd, p=p,
                pos=sum(x > 0 for x in v))


fmt = lambda x, p=2: '—' if x is None else f'{x:.{p}f}'

# ---- primary outcome
rs = paired('sva_pp')
S = summarize(rs)
say('## Primary outcome: SVA (prepositional phrase) k50 at the final checkpoint, λ = 0.1 over λ = 1')
say()
say('| seed | k50 λ = 0.1 | k50 λ = 1 | ratio |')
say('|---|---|---|---|')
for s, r in rs.items():
    say(f"| {s} | {k50(runs[(s, '0.1')], 'sva_pp', FINAL):.1f} | {k50(runs[(s, '1.0')], 'sva_pp', FINAL):.1f} | {math.exp(r):.2f}× |")
say()
if S:
    say(f"Geometric-mean ratio {S['ratio']:.2f}× (95% CI {S['lo']:.2f}–{S['hi']:.2f}), {S['pos']} of {S['n']} seeds above 1, "
        f"SD of the per-seed log ratio {S['sd']:.2f}, sign-flip permutation p = {S['p']:.3f}.")
    need = {6: 5, 10: 8}.get(S['n'], math.ceil(0.8 * S['n']))  # 5 of 6, or 8 of 10 after the extension
    real = S['ratio'] >= 1.5 and S['lo'] > 1 and S['pos'] >= need
    none = S['ratio'] < 1.25 or S['pos'] <= S['n'] / 2
    say()
    verdict = 'effect is real' if real else 'no effect' if none else 'inconclusive'
    if S['n'] < 6: say(f"Interim, {S['n']} pairs: the decision rule applies at 6 pairs (and 10 after the extension); "
                       f"applied now it would read '{verdict}'.")
    else: say(f"Decision rule ({S['n']} pairs): **{verdict}**.")
    loo = [summarize({k: v for k, v in rs.items() if k != s}) for s in rs] if S['n'] >= 4 else []
    if loo: say(f"Leaving out one pair at a time: ratio {min(x['ratio'] for x in loo):.2f}–{max(x['ratio'] for x in loo):.2f}×, "
                f"lowest lower CI bound {min(x['lo'] for x in loo):.2f}× (post hoc).")
say()

# ---- secondary outcomes
say('## Secondary outcomes')
say()
say('| outcome | pairs | ratio λ = 0.1 / λ = 1 | 95% CI | seeds above 1 | permutation p |')
say('|---|---|---|---|---|---|')
# seed 0 is the pilot: it produced the hypothesis and kept the file order of the windows, so it is also left out here
rows = [('SVA-PP, seeds 1+ only (replication)', {s: v for s, v in rs.items() if s > 0}),
        ('SVA-PP, mean of last 3 checkpoints', paired('sva_pp', LATE)),
        ('SVA-RC, final', paired('sva_rc')), ('SVA-RC, mean of last 3', paired('sva_rc', LATE)),
        ('Greater-than, final', paired('gt')), ('Greater-than, mean of last 3', paired('gt', LATE)),
        ('Greater-than, k at half its own ceiling, final (post hoc)', paired('gt_half')),
        ('Greater-than, k at half its own ceiling, mean of last 3 (post hoc)', paired('gt_half', LATE)),
        ('Greater-than ceiling, max of min(nec, suf), final (post hoc)', paired('gt_ceil')),
        ('SVA-PP, late window 3,500-4,768, template seed 0 (post hoc)', paired('sva_pp', WINDOW, tseeds=(0,))),
        ('SVA-PP, exact-ablation ranking, final (post hoc)', paired('sva_exact', tseeds=(0,))),
        ('SVA-PP, exact-ablation ranking, late window (post hoc)', paired('sva_exact', WINDOW, tseeds=(0,))),
        ('SVA-PP, attribution ranking on the same pairs, late window', paired('sva_exact_attr', WINDOW, tseeds=(0,)))]
# lambda = 1 reaches a lower validation loss; compare it at the checkpoint where its loss has just come down to the final
# loss of lambda = 0.1 (the last checkpoint not below it), so a better-trained model is not what makes it smaller
matched, matched_steps = {}, {}
for s in sorted({k[0] for k in runs}):
    a, b = runs.get((s, '0.1')), runs.get((s, '1.0'))
    if not a or not b or FINAL not in a['state'] or len(b['state']) < 10: continue
    target = a['state'][FINAL]['val_loss']
    ok = [t for t, ts in b['state'].items() if ts.get('val_loss') is not None and ts['val_loss'] >= target]
    ka, t = k50(a, 'sva_pp', FINAL, (0,)), max(ok) if ok else None
    kb = k50(b, 'sva_pp', t, (0,)) if t else None
    if ka and kb: matched[s] = math.log(ka) - math.log(kb); matched_steps[s] = t
rows.append(('SVA-PP, λ = 1 at the checkpoint matching λ = 0.1\'s final validation loss, template seed 0 (post hoc)', matched))
for tau in TAUS: rows.append((f'SVA-PP, k at min(nec, suf) ≥ {tau} instead of 0.5, final (post hoc)', paired(f'sva_tau{tau}')))
gen = {}
for s in sorted({k[0] for k in runs}):
    a, b = runs.get((s, '0.1')), runs.get((s, '1.0'))
    if a and b:
        ga = a['conf'].get(FINAL, {}).get('gen_neuron', {}).get('k50'); gb = b['conf'].get(FINAL, {}).get('gen_neuron', {}).get('k50')
        if ga and gb and not (math.isnan(ga) or math.isnan(gb)): gen[s] = math.log(ga) - math.log(gb)
rows.append(('Generic neuron baseline, final', gen))
rows.append(('SVA-PP relative to generic baseline', {s: rs[s] - gen[s] for s in rs if s in gen}))
for name, d in rows:
    x = summarize(d)
    if x: say(f"| {name} | {x['n']} | {x['ratio']:.2f}× | {x['lo']:.2f}–{x['hi']:.2f} | {x['pos']} | {x['p']:.3f} |")
    else: say(f'| {name} | {len(d)} | — | — | — | — |')
say()
if matched_steps: say('Loss-matched λ = 1 checkpoints: ' + ', '.join(f'seed {s}: step {t}' for s, t in matched_steps.items()) + '.')
say()

say('Threshold-free concentration (post hoc): mean of min(necessity, sufficiency) over k = 16, 32, 64, 128, 256 '
    '(SVA-PP, template seed 0), λ = 1 minus λ = 0.1; positive means λ = 1 concentrates the effect in fewer neurons.')
say()
for name, steps in (('final', (FINAL,)), ('late window', WINDOW)):
    d = {}
    for s in sorted({k[0] for k in runs}):
        a, b = runs.get((s, '0.1')), runs.get((s, '1.0'))
        if not a or not b: continue
        va, vb = [nec_mean(a, t) for t in steps], [nec_mean(b, t) for t in steps]
        if None not in va and None not in vb: d[s] = st.mean(vb) - st.mean(va)
    if len(d) >= 2:
        v = list(d.values()); m, se = st.mean(v), st.stdev(v) / math.sqrt(len(v)); t = T975.get(len(v) - 1, 1.96)
        say(f"- {name}: {len(v)} pairs, mean difference {m:+.3f} (95% CI {m - t * se:+.3f} to {m + t * se:+.3f}), "
            f"{sum(x > 0 for x in v)} positive; per seed " + ', '.join(f'{s}: {x:+.3f}' for s, x in d.items()))
say()

say('## Seed spread at fixed λ (SD of ln k50 across seeds, final checkpoint, template-averaged)')
say()
for task in ('sva_pp', 'sva_rc', 'gt'):
    for lam in LAMS:
        v = [k50(r, task, FINAL) for (s, l), r in runs.items() if l == lam]
        v = [x for x in v if x]
        if len(v) >= 2:
            say(f'- {task}, λ = {lam}: n = {len(v)}, geometric mean {gmean(v):.1f}, SD of ln {st.stdev([math.log(x) for x in v]):.2f}, '
                f'range {min(v):.1f}–{max(v):.1f}')
say()

say('## Per run, final checkpoint')
say()
say('| seed | λ | val loss | SVA-PP acc | SVA-RC acc | GT p diff | SVA-PP k50 | SVA-RC k50 | GT k50 | gen. neuron k50 | induction k50 | ‖W‖ |')
say('|---|---|---|---|---|---|---|---|---|---|---|---|')
for (s, lam), r in sorted(runs.items()):
    ts = r['state'].get(FINAL, {})
    pp, rc, g = r['sva_pp'][0].get(FINAL, {}), r['sva_rc'][0].get(FINAL, {}), r['gt'][0].get(FINAL, {})
    w = math.sqrt(sum(v ** 2 for v in ts['norms'].values())) if ts.get('norms') else None
    say(f"| {s} | {lam} | {fmt(ts.get('val_loss'), 3)} | {fmt(pp.get('acc'))} | {fmt(rc.get('acc'))} | "
        f"{fmt(g.get('metric_clean'))} | {fmt(k50(r, 'sva_pp', FINAL), 1)} | {fmt(k50(r, 'sva_rc', FINAL), 1)} | "
        f"{fmt(k50(r, 'gt', FINAL), 0)} | {fmt(r['conf'].get(FINAL, {}).get('gen_neuron', {}).get('k50'), 0)} | "
        f"{fmt(r['heads'].get(FINAL, {}).get('induction', {}).get('k50'), 1)} | {fmt(w, 0)} |")
say()


# ---- overlap of top neurons between paired runs (same initialization, so neuron indices correspond; across seeds
# they do not, and the only baseline is chance, 64 / (layers x d_ff))
def top(r, task, step, k):
    t = r[task][0].get(step, {}).get('top')
    return set(t[:k]) if t and len(t) >= k else None


say('## Top-64 SVA-PP neuron overlap between paired runs at the final checkpoint')
say()
pair_ov = {}
for s in sorted({k[0] for k in runs}):
    if (s, '0.1') in runs and (s, '1.0') in runs:
        a, b = top(runs[(s, '0.1')], 'sva_pp', FINAL, 64), top(runs[(s, '1.0')], 'sva_pp', FINAL, 64)
        if a is not None and b is not None: pair_ov[s] = len(a & b) / 64
if pair_ov:
    nf = next(r['sva_pp'][0][FINAL] for r in runs.values() if FINAL in r['sva_pp'][0])
    say(f"- same seed, λ = 0.1 vs 1: mean {st.mean(pair_ov.values()):.2f} over {len(pair_ov)} pairs "
        f"({', '.join(f'{v:.2f}' for v in pair_ov.values())}); chance is {64 / (nf['L'] * nf['FF']):.4f}")
say()

open(os.path.join(R, 'summary.md'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))

# ---- figure: trajectories for the trained seeds (seed 0 has only its final checkpoint here)
trained = {k: r for k, r in runs.items() if not os.path.exists(f"{r['dir']}/PILOT")}


def series(r, key):
    """(tokens in B, value) at every checkpoint of a run; circuit sizes only once the task is learned."""
    pts = []
    for step, ts in sorted(r['state'].items()):
        if key in ('sva_pp', 'sva_rc'):
            v = r[key][0].get(step, {}); y = v.get('k50') if v.get('acc', 0) >= 0.9 else None
        elif key == 'gt_half':
            y = r['gt_half'][0].get(step, {}).get('k50') if r['gt'][0].get(step, {}).get('metric_clean', 0) > 0.3 else None
        elif key == 'gen': y = r['conf'].get(step, {}).get('gen_neuron', {}).get('k50') if step >= 500 else None
        elif key == 'pr': y = r['sva_pp'][0].get(step, {}).get('pr') if r['sva_pp'][0].get(step, {}).get('acc', 0) >= 0.9 else None
        elif key == 'val': y = ts.get('val_loss')
        else: y = math.sqrt(sum(v ** 2 for v in ts['norms'].values()))
        if y is not None and not (isinstance(y, float) and math.isnan(y)): pts.append((ts['tokens'] / 1e9, y))
    return dict(pts)


def mean_line(ax, curves, color, mean=gmean, **kw):
    """Mean over seeds at the checkpoints every seed has."""
    common = sorted(set.intersection(*[set(c) for c in curves])) if curves else []
    if common: ax.plot(common, [mean([c[x] for c in curves]) for x in common], '-', color=color, lw=2.2, **kw)


panels = [('sva_pp', 'SVA k50, prepositional phrase (neurons)'), ('sva_rc', 'SVA k50, relative clause (neurons)'),
          ('gt_half', 'Greater-than, k at half its ceiling (neurons)'), ('gen', 'Generic neuron k50 (neurons)'),
          ('ratio', 'SVA-PP k50, λ = 0.1 over λ = 1, per seed'), ('pr', 'SVA attribution participation ratio'),
          ('dval', 'Validation loss, λ = 1 minus λ = 0.1'), ('wnorm', 'Weight norm')]
fig, axes = plt.subplots(2, 4, figsize=(16, 6.8))
seeds = sorted({s for s, _ in trained if (s, '0.1') in trained and (s, '1.0') in trained})
for ax, (key, title) in zip(axes.flat, panels):
    if key in ('ratio', 'dval'):  # paired panels: one gray line per seed, their mean in black
        curves, ends = {}, []
        for s in seeds:
            a, b = series(trained[(s, '0.1')], 'sva_pp' if key == 'ratio' else 'val'), series(trained[(s, '1.0')], 'sva_pp' if key == 'ratio' else 'val')
            c = {x: (a[x] / b[x] if key == 'ratio' else b[x] - a[x]) for x in sorted(set(a) & set(b))}
            if key == 'dval': c = {x: y for x, y in c.items() if x >= 0.25}
            if not c: continue
            curves[s] = c; x, y = zip(*sorted(c.items()))
            ax.plot(x, y, '-', color='#8c8c8c', lw=1)
            if key == 'ratio': ends.append((y[-1], s, x[-1]))  # the seeds differ here; in the loss difference the lines coincide
        mean_line(ax, list(curves.values()), '#1a1a1a', gmean if key == 'ratio' else st.mean,
                  label=('geometric mean' if key == 'ratio' else 'mean') + f' over {len(curves)} seeds')
        prev = -1e9  # end labels, spaced at least 0.07 decades apart
        for y, s, x in sorted(ends):
            ly = max(math.log10(y), prev + 0.07); prev = ly
            ax.annotate(f'seed {s}', (x, y), xytext=(x + 0.04, 10 ** ly), fontsize=7.5, color='#555', va='center')
        ax.axhline(1 if key == 'ratio' else 0, color='#1a1a1a', lw=0.8, ls=':')
        if curves: ax.legend(frameon=False, fontsize=8, loc='upper left' if key == 'ratio' else 'lower left')
    else:
        for lam in LAMS:
            curves = []
            for (s, l), r in sorted(trained.items()):
                if l != lam: continue
                c = series(r, key)
                if c:
                    x, y = zip(*sorted(c.items())); ax.plot(x, y, '-', color=COLORS[lam], lw=1, alpha=0.45); curves.append(c)
            mean_line(ax, curves, COLORS[lam], label=f'λ = {float(lam):g} ({len(curves)} seed{"s" * (len(curves) > 1)})')
    ax.set_title(title, fontsize=10, loc='left')
    if key in ('sva_pp', 'sva_rc', 'gt_half', 'gen', 'pr', 'ratio'):
        ax.set_yscale('log'); ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=0.25, lw=0.5); ax.spines[['top', 'right']].set_visible(False); ax.set_xlabel('Training tokens (B)', fontsize=9)
axes.flat[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, f'seeds.{ext}'), dpi=150, metadata={'CreationDate': None} if ext == 'pdf' else None)
