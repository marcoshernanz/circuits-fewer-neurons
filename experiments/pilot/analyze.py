# Tabulate and plot the pilot: SVA / generic / head k50, accuracy and loss over training for each weight decay.
# Usage: analyze.py RESULTS_DIR   (RESULTS_DIR/wd{lambda}/ holds sva.json, heads.json, conf.json, ckpt/step*/train_state.json)
# Writes RESULTS_DIR/table.md and experiments/pilot/figures/pilot.{pdf,png}.
import glob, json, math, os, re, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

R = sys.argv[1]
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures'); os.makedirs(FIG, exist_ok=True)
COLORS = {'0.1': '#2a78d6', '1.0': '#eb6834'}  # blue for lambda = 0.1, orange for lambda = 1
step_of = lambda spec: int(re.search(r'step(\d+)$', spec.rstrip('/')).group(1))


def load(p):
    return {step_of(k): v for k, v in json.load(open(p)).items()} if os.path.exists(p) else {}


runs, tseed = {}, {}
for d in sorted(glob.glob(os.path.join(R, 'wd*'))):
    wd = os.path.basename(d)[2:]
    sva, heads, conf = load(f'{d}/sva.json'), load(f'{d}/heads.json'), load(f'{d}/conf.json')
    rows = []
    for f in glob.glob(f'{d}/ckpt/step*/train_state.json'):
        ts = json.load(open(f)); s = ts['step']
        rows.append(dict(step=s, tokens=ts['tokens'], ilw=ts['int_lr_wd'], val=ts['val_loss'],
                         wnorm=math.sqrt(sum(v ** 2 for v in ts['norms'].values())),
                         acc=sva.get(s, {}).get('acc'), gap=sva.get(s, {}).get('gap'), sva=sva.get(s, {}).get('k50'),
                         gen=conf.get(s, {}).get('gen_neuron', {}).get('k50'), genh=conf.get(s, {}).get('gen_head', {}).get('k50'),
                         live=conf.get(s, {}).get('live_frac'), n50=conf.get(s, {}).get('n50_tok'),
                         ind=heads.get(s, {}).get('induction', {}).get('k50'), ioi=heads.get(s, {}).get('ioi', {}).get('k50'),
                         ioi_acc=heads.get(s, {}).get('ioi', {}).get('acc')))
    runs[wd] = sorted(rows, key=lambda r: r['step'])
    # template-resampling check: the same checkpoints rescored with other sentence templates (TSEED=1,2,...)
    reps = [sva] + [load(p) for p in sorted(glob.glob(f'{d}/sva_t*.json'))]
    tseed[wd] = {s: [rep[s]['k50'] for rep in reps] for s in reps[-1]} if len(reps) > 1 else {}

fmt = lambda v, p=2: '—' if v is None or (isinstance(v, float) and math.isnan(v)) else (f'{v:.{p}f}' if isinstance(v, float) else str(v))
with open(os.path.join(R, 'table.md'), 'w') as f:
    f.write('# Pilot: every scored checkpoint\n\nWritten by `analyze.py`. "gen." is the generic baseline, the same count for predicting the next token of ordinary text when an earlier token is replaced, and `n50_tok` is the number of neurons '
            'that carry half of the MLP output mass at a token (`pilots/public-sweeps/confound.py`).\n')
    if any(tseed.values()):
        f.write('\n### SVA k50 across template seeds\n\n| λ | step | k50 per template seed (0, 1, …) | mean | min–max |\n|---|---|---|---|---|\n')
        for wd, t in tseed.items():
            for s, v in sorted(t.items()):
                f.write(f"| {wd} | {s} | {', '.join(f'{x:.1f}' for x in v)} | {sum(v) / len(v):.1f} | {min(v):.1f}–{max(v):.1f} |\n")
    for wd, rows in runs.items():
        f.write(f'\n### λ = {wd}\n\n| step | tokens (M) | ∫ηλ | val loss | ‖W‖ | SVA acc | SVA gap | SVA k50 | gen. neuron k50 | gen. head k50 | induction k50 | IOI acc | IOI k50 | n50_tok |\n')
        f.write('|' + '---|' * 14 + '\n')
        for r in rows:
            f.write(f"| {r['step']} | {r['tokens'] / 1e6:.0f} | {fmt(r['ilw'], 3)} | {fmt(r['val'], 3)} | {fmt(r['wnorm'], 0)} | {fmt(r['acc'])} | "
                    f"{fmt(r['gap'])} | {fmt(r['sva'], 1)} | {fmt(r['gen'], 0)} | {fmt(r['genh'], 1)} | {fmt(r['ind'], 1)} | "
                    f"{fmt(r['ioi_acc'])} | {fmt(r['ioi'], 1)} | {fmt(r['n50'], 0)} |\n")
print(open(os.path.join(R, 'table.md')).read())

panels = [('val', 'Validation loss', False), ('acc', 'SVA accuracy', False), ('sva', 'SVA k50 (neurons), once accuracy ≥ 0.9', True),
          ('gen', 'Generic k50 (neurons)', False), ('ind', 'Induction k50 (heads)', True), ('wnorm', 'Weight norm', False)]
fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
for ax, (key, title, logy) in zip(axes.flat, panels):
    for wd, rows in runs.items():
        pts = [(r['tokens'] / 1e9, r[key]) for r in rows if r[key] is not None and not (isinstance(r[key], float) and math.isnan(r[key]))
               and (key != 'sva' or (r['acc'] or 0) >= 0.9)]  # SVA k50 means nothing before the task is learned
        if not pts: continue
        x, y = zip(*pts)
        ax.plot(x, y, '-o', color=COLORS.get(wd, 'gray'), lw=2, ms=4, label=f'λ = {float(wd):g}')
        if key == 'sva' and tseed.get(wd):  # min–max over template seeds where they were rescored
            tok = {r['step']: r['tokens'] / 1e9 for r in rows}
            ss = sorted(tseed[wd])
            ax.fill_between([tok[s] for s in ss], [min(tseed[wd][s]) for s in ss], [max(tseed[wd][s]) for s in ss],
                            color=COLORS.get(wd, 'gray'), alpha=0.2, lw=0)
    ax.set_xscale('log'); ax.set_xlim(0.01, 3); ax.set_title(title, fontsize=10, loc='left')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); ax.xaxis.set_minor_formatter(NullFormatter())
    if logy:
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f'{v:g}' if str(int(v))[0] in '25' else ''))
    ax.grid(alpha=0.25, lw=0.5); ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel('Training tokens (B)', fontsize=9)
axes.flat[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, f'pilot.{ext}'), dpi=150, metadata={'CreationDate': None} if ext == 'pdf' else None)
