# Tests for the experiment-3 additions to train/train.py, on CPU with a tiny model and synthetic data shards.
#
#   1. Defaults are unchanged: the new trainer reproduces the committed pre-experiment-3 trainer exactly. This test reads
#      commit e8e8e40 of the history in which the trainer was developed, and it is skipped in a copy without that commit.
#   2. A branch with the parent's own weight decay reproduces the parent exactly (model, AdamW moments, data, RNG).
#   3. A branch with a different weight decay uses it: after one step, branch minus same-decay branch equals
#      lr * (wd_parent - wd_branch) * parent weights, for every decayed matrix, and nothing else changes.
#   4. int_lr_wd continues from the parent with the new weight decay; branch.json records the switch.
#   5. A branch that is interrupted resumes from its own state with its own weight decay, and matches an
#      uninterrupted branch exactly.
#   6. A branch whose schedule does not continue the parent's (another --lr) or whose data order differs is refused.
#   7. The cosine and warmup-stable-decay learning rates follow their formulas at every step.
#   8. A non-finite loss stops the run with exit code 3 and a DIVERGED file.
#
# Usage (repo root): .venv/bin/python experiments/mechanism/test_train.py
import json, math, os, shutil, subprocess, sys, tempfile
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, 'train', 'train.py')
PY = sys.executable
TMP = tempfile.mkdtemp(prefix='wd_test_')
DATA = os.path.join(TMP, 'data')
STEPS = 200
TINY = ['--d', '64', '--layers', '2', '--heads', '2', '--kv_heads', '1', '--ff', '128', '--seq', '64',
        '--batch_tokens', '512', '--micro', '4', '--tokens', str(512 * STEPS), '--val_batches', '2',
        '--state_every', '20', '--val_every', '50', '--norm_every', '50', '--compile', '0', '--dev', 'cpu',
        '--ckpt_steps', '50,100,150,200', '--seed', '1', '--data_seed', '1', '--lr', '3e-3']
failures = []


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    if not cond: failures.append(msg)


def make_data():
    os.makedirs(DATA)
    rng = np.random.default_rng(0)
    for name, n in [('finewebedu_val_000000.bin', 20000), ('finewebedu_train_000001.bin', 70000),
                    ('finewebedu_train_000002.bin', 70000)]:
        hdr = np.zeros(256, dtype=np.int32); hdr[0], hdr[1], hdr[2] = 20240520, 1, n
        # a learnable sequence: mostly a repeating pattern over a small vocabulary, plus noise
        toks = (np.arange(n) * 7 % 97 + 100).astype(np.uint16)
        noise = rng.random(n) < 0.2
        toks[noise] = rng.integers(100, 400, noise.sum()).astype(np.uint16)
        with open(os.path.join(DATA, name), 'wb') as f: f.write(hdr.tobytes()); f.write(toks.tobytes())


def train(out, *extra, script=TRAIN, expect=0):
    r = subprocess.run([PY, script, '--out', out, '--data', DATA] + TINY + list(extra), capture_output=True, text=True)
    if r.returncode != expect:
        print(r.stdout[-3000:], r.stderr[-3000:])
    return r


def log(out):
    return {r['step']: r for r in map(json.loads, open(os.path.join(out, 'log.jsonl')))}


def state(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def same_tensors(a, b):
    return all(torch.equal(a[k], b[k]) for k in a) and a.keys() == b.keys()


def same_opt(a, b):
    sa, sb = a['state'], b['state']
    return sa.keys() == sb.keys() and all(torch.equal(sa[i][k], sb[i][k]) for i in sa for k in sa[i])


make_data()
P = lambda name: os.path.join(TMP, name)

# 1. defaults unchanged against the committed trainer
old, shown = P('old_train.py'), subprocess.run(['git', '-C', ROOT, 'show', 'e8e8e40:train/train.py'], capture_output=True, text=True)
if shown.returncode != 0:
    print('skipped: test 1 (commit e8e8e40 is not in this history)')
else:
    with open(old, 'w') as f:
        f.write(shown.stdout)
    r1 = train(P('old'), '--wd', '1.0', '--max_steps', '60', script=old)
    r2 = train(P('new'), '--wd', '1.0', '--max_steps', '60')
    check(r1.returncode == 0 and r2.returncode == 0, 'old and new trainers run')
    lo, ln = log(P('old')), log(P('new'))
    check(all(lo[s]['loss'] == ln[s]['loss'] and lo[s]['lr'] == ln[s]['lr'] and lo[s]['int_lr_wd'] == ln[s]['int_lr_wd']
              for s in lo), 'new trainer reproduces the old one step for step (loss, lr, int_lr_wd)')
    check(same_tensors(state(P('old/state.pt'))['model'], state(P('new/state.pt'))['model']), 'identical weights at step 60')

# the parent: a full run that keeps its state at step 100
r = train(P('parent'), '--wd', '1.0', '--branch_steps', '100')
check(r.returncode == 0 and os.path.exists(P('parent/state_step100.pt')), 'parent run completes and keeps state_step100.pt')
lp = log(P('parent'))

# 2. same-decay branch reproduces the parent
r = train(P('same'), '--wd', '1.0', '--branch_from', P('parent/state_step100.pt'))
check(r.returncode == 0 and 'branched from' in r.stdout and 'weight decay 1.0 -> 1.0' in r.stdout, 'same-decay branch starts')
ls = log(P('same'))
check(min(ls) == 110 and all(ls[s]['loss'] == lp[s]['loss'] for s in ls), 'same-decay branch losses equal the parent at steps 110-200')
check(same_tensors(state(P('same/state.pt'))['model'], state(P('parent/state.pt'))['model']), 'same-decay branch ends with the parent weights')
check(same_opt(state(P('same/state.pt'))['opt'], state(P('parent/state.pt'))['opt']), 'same-decay branch ends with the parent AdamW moments')
check(not os.path.exists(P('same/ckpt/step50')) and os.path.exists(P('same/ckpt/step150')), 'branch writes only checkpoints after the branch step')

# 3. one step with a different decay: the difference is exactly the decoupled decay term
r_a = train(P('one_same'), '--wd', '1.0', '--branch_from', P('parent/state_step100.pt'), '--max_steps', '101')
r_b = train(P('one_low'), '--wd', '0.1', '--branch_from', P('parent/state_step100.pt'), '--max_steps', '101')
check(r_a.returncode == 0 and r_b.returncode == 0, 'one-step branches run')
p0, pa, pb = state(P('parent/state_step100.pt')), state(P('one_same/state.pt')), state(P('one_low/state.pt'))
lr100 = log(P('one_same'))[101]['lr'] if 101 in log(P('one_same')) else None
# the lr of step index 100 is not logged at step 101 (logging is every 10 steps); recompute it from the schedule
warm = round(0.1 * STEPS); t = (100 - warm) / (STEPS - warm)
lr100 = 3e-3 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))
worst_decay, worst_other = 0.0, 0.0
for k, w0 in p0['model'].items():
    d = pb['model'][k] - pa['model'][k]
    if w0.dim() >= 2:   # decayed: expect lr * (1.0 - 0.1) * w0
        worst_decay = max(worst_decay, (d - lr100 * 0.9 * w0).abs().max().item() / (lr100 * 0.9 * w0.abs().max().item()))
    else:
        worst_other = max(worst_other, d.abs().max().item())
check(worst_decay < 1e-4, f'decayed weights differ by exactly lr*(1.0-0.1)*w (max relative error {worst_decay:.1e})')
check(worst_other == 0.0, 'norm gains (not decayed) are identical')
check(same_opt(pa['opt'], pb['opt']), 'AdamW moments identical after one step (same gradients)')

# 4. bookkeeping of the switch
r = train(P('low'), '--wd', '0.1', '--branch_from', P('parent/state_step100.pt'))
check(r.returncode == 0, 'low-decay branch runs to the end')
b = json.load(open(P('low/branch.json')))
check(b['step'] == 100 and b['parent_wd'] == 1.0 and b['wd'] == 0.1, 'branch.json records step 100 and decay 1.0 -> 0.1')
ll = log(P('low'))
exp = b['int_lr_wd'] + sum(
    (3e-3 * (s + 1) / warm if s < warm else 3e-3 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / (STEPS - warm))))) * 0.1
    for s in range(100, STEPS))
check(abs(ll[200]['int_lr_wd'] - exp) < 1e-12 and abs(b['int_lr_wd'] - lp[100]['int_lr_wd']) < 1e-12,
      'int_lr_wd continues from the parent with the new decay')
check(json.load(open(P('low/ckpt/step200/train_state.json')))['int_lr_wd'] == ll[200]['int_lr_wd'], 'checkpoint records int_lr_wd')
check(state(P('low/state.pt'))['opt']['param_groups'][0]['weight_decay'] == 0.1, 'saved state carries the new decay')
check(ll[110]['loss'] != lp[110]['loss'], 'low-decay branch departs from the parent')

# 5. interrupted branch resumes from its own state with its own decay and matches the uninterrupted one
r = train(P('low_int'), '--wd', '0.1', '--branch_from', P('parent/state_step100.pt'), '--max_steps', '140')
r = train(P('low_int'), '--wd', '0.1', '--branch_from', P('does_not_exist.pt'))
check(r.returncode == 0 and 'resumed at step 140 (weight decay 0.1 -> 0.1)' in r.stdout, 'interrupted branch resumes from its own state at step 140')
lr_ = log(P('low_int'))
check(all(lr_[s]['loss'] == ll[s]['loss'] for s in ll), 'resumed branch matches the uninterrupted branch at every logged step')
check(same_tensors(state(P('low_int/state.pt'))['model'], state(P('low/state.pt'))['model']), 'resumed branch ends with identical weights')
check(json.load(open(P('low_int/branch.json')))['parent_wd'] == 1.0, 'branch.json is kept from the original branch')

# 6. refusals
r = train(P('bad_lr'), '--wd', '0.1', '--branch_from', P('parent/state_step100.pt'), '--lr', '6e-3', expect=1)
check(r.returncode != 0 and 'schedule mismatch' in r.stderr, 'branch with another peak lr is refused')
r = train(P('bad_sched'), '--wd', '0.1', '--branch_from', P('parent/state_step100.pt'), '--schedule', 'wsd', '--decay_start', '50', expect=1)
check(r.returncode != 0 and 'schedule mismatch' in r.stderr, 'branch with another schedule is refused')
r = train(P('bad_data'), '--wd', '0.1', '--branch_from', P('parent/state_step100.pt'), '--data_seed', '2', expect=1)
check(r.returncode != 0 and 'different data order' in r.stderr, 'branch with another data order is refused')

# 7. schedules
cos = lambda s: 3e-3 * (s + 1) / warm if s < warm else 3e-3 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / (STEPS - warm))))
check(all(abs(lp[s]['lr'] - cos(s - 1)) < 1e-15 for s in lp), 'cosine lr follows its formula at every logged step')
r = train(P('wsd'), '--wd', '1.0', '--schedule', 'wsd', '--decay_start', '150', '--max_steps', '200')
lw = log(P('wsd'))
wsd = lambda s: 3e-3 * (s + 1) / warm if s < warm else (3e-3 if s < 150 else 3e-3 * (1 - 0.9 * (s - 150) / 50))
check(r.returncode == 0 and all(abs(lw[s]['lr'] - wsd(s - 1)) < 1e-15 for s in lw), 'wsd lr follows its formula at every logged step')
check(lw[150]['lr'] == 3e-3 and abs(lw[200]['lr'] - 3e-3 * (1 - 0.9 * 49 / 50)) < 1e-15, 'wsd: peak through step 150, then linear to 0.1x')
check(all(lw[s]['loss'] == lp[s]['loss'] for s in lw if s <= warm), 'wsd and cosine agree during warmup')
m = json.load(open(P('wsd/meta.json')))
check(m['decay_start'] == 150, 'meta.json records the decay start')
r = train(P('wsd_default'), '--wd', '1.0', '--schedule', 'wsd', '--max_steps', '1')
check(json.load(open(P('wsd_default/meta.json')))['decay_start'] == 160, 'wsd default decay start is 80% of the steps')

# 8. divergence
r = train(P('nan'), '--wd', '1.0', '--lr', '1e30', '--max_steps', '100', expect=3)
check(r.returncode == 3 and os.path.exists(P('nan/DIVERGED')), 'a non-finite loss stops the run with exit code 3 and DIVERGED')

shutil.rmtree(TMP)
print(f'\n{len(failures)} failure(s)' if failures else '\nall tests passed')
sys.exit(1 if failures else 0)
