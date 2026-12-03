# Score stored checkpoints of the 57 runs of experiment 3 on the new tasks (task_k50.py), one checkpoint at a time:
# download it from the bucket, score it, delete the weights. Runs on a Mac (MPS) or a GPU; about 45 s per task and
# template seed on an M4, so about 3.5 hours per template seed for 57 checkpoints and five tasks.
# Results: experiments/tasks/results/RUN.json, keyed by "RUN/ckpt/stepN" and then "task/tSEED/src". A restart skips what
# is already there.
# Usage (repo root): score_stored.py STEPS TSEEDS [RUN_REGEX]     e.g. score_stored.py 4768 0,1,2,3
# A run that has no checkpoint at a step is skipped for that step. Environment TASKS and POSNS as in task_k50.py.
# With CHECKS=1 the checkpoint also goes through checks.py before it is deleted (neuron sizes, and the loss on ordinary
# text with each circuit removed): the circuits are template seed 0 of every task scored here and of SVA-PP, SVA-RC and
# greater-than from the run's own score files. Results: results/checks/RUN.json; the neuron sizes go to
# checkpoints/sizes/RUN_stepN.npz (not in git; copied to the bucket under scores/tasks/sizes).
# With EDGE=1 the runs of experiments/edge/ are in the list too (bucket prefix edge/runs).
# With SIZE=1 the list is the runs of experiments/size/ only (bucket prefix size/runs), and the results go to
# experiments/size/results/tasks/ instead of results/. With SIZE=small the same for experiments/small/ (small/runs).
import glob, json, os, re, shutil, subprocess, sys

steps, tseeds, pattern = sys.argv[1].split(','), sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else '')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.join(HERE, '..', 'mechanism'))
from efflr_runs import runs, load, k_half, SEEDS_R, EDGE_R                                 # noqa: E402

BUCKET = os.environ.get('BUCKET', 'hf://buckets/marcoshernanz/wd-circuit-sparsity')  # public; holds the checkpoints of our runs
TMP, OUT = os.path.join(HERE, '..', '..', 'checkpoints', 'stored'), os.path.join(HERE, 'results')
SIZE_DIR = {'1': 'size', 'small': 'small'}.get(os.environ.get('SIZE', ''))                 # which experiment's runs, if not those of experiment 3
SIZE_R = os.path.join(HERE, '..', SIZE_DIR or 'size', 'results')
if SIZE_DIR:
    runs = {os.path.basename(d): dict(dir=d, kind='grid') for d in glob.glob(f'{SIZE_R}/d*_s*') if os.path.exists(f'{d}/DONE')}
    OUT = os.path.join(SIZE_R, 'tasks')
TASKS = os.environ.get('TASKS', 'dn,gender,bracket,capital,verb').split(',')
POSNS = os.environ.get('POSNS', 'src').split(',')                                          # src, last (task_k50.py)
CHECKS, SIZES = os.environ.get('CHECKS') == '1', os.path.join(HERE, '..', '..', 'checkpoints', 'sizes')
os.makedirs(os.path.join(OUT, 'checks'), exist_ok=True)
for step in steps:
    for name, r in sorted(runs.items()):
        if not re.search(pattern, name): continue
        spec, out = f'{name}/ckpt/step{step}', os.path.join(OUT, name + '.json')
        have = json.load(open(out)).get(spec, {}) if os.path.exists(out) else {}
        chk = os.path.join(OUT, 'checks', name + '.json')
        checked = not CHECKS or (os.path.exists(chk) and spec in json.load(open(chk)))
        if all(f'{t}/t{s}/{p}' in have for t in TASKS for s in tseeds.split(',') for p in POSNS) and checked: continue
        src = f"{BUCKET}/{'seeds' if r['dir'].startswith(SEEDS_R) else 'edge/runs' if r['dir'].startswith(EDGE_R) else f'{SIZE_DIR}/runs' if SIZE_DIR and r['dir'].startswith(SIZE_R) else 'mechanism/runs'}/{spec}"
        if r['kind'] == 'switch' and int(step) <= r['at']: src = f"{BUCKET}/seeds/{r['parent']}/ckpt/step{step}"   # before the branch: the parent's
        dst = os.path.join(TMP, spec)
        if subprocess.run(['hf', 'sync', src, dst], capture_output=True).returncode != 0 or not os.path.exists(os.path.join(dst, 'model.safetensors')):
            print(f'no checkpoint: {spec}', flush=True); shutil.rmtree(dst, ignore_errors=True); continue
        code = subprocess.run([sys.executable, os.path.join(HERE, 'task_k50.py'), out, spec], cwd=TMP,
                              env={**os.environ, 'TSEEDS': tseeds, 'TASKS': ','.join(TASKS)}, stderr=subprocess.DEVNULL).returncode
        if code != 0: print(f'scorer failed: {spec}', flush=True)
        if CHECKS and code == 0 and not checked:
            circ = {k.split('/')[0]: dict(k50=v['k50'], top=v['top']) for k, v in json.load(open(out))[spec].items() if k.endswith('/t0/src')}
            for f in ('sva_pp', 'sva_rc', 'gt'):
                v = load(os.path.join(r['dir'], f + '.json')).get(int(step))
                if v: circ[f] = dict(k50=k_half(v['curve']) if f == 'gt' else v['k50'], top=v['top'])   # greater-than: its own size measure
            cj = os.path.join(TMP, name, 'circuits.json'); json.dump(circ, open(cj, 'w'))
            code = subprocess.run([sys.executable, os.path.join(HERE, 'checks.py'), chk, spec, cj, os.path.join(SIZES, f'{name}_step{step}.npz')],
                                  cwd=TMP, stderr=subprocess.DEVNULL).returncode
            if code != 0: print(f'checks failed: {spec}', flush=True)
        shutil.rmtree(os.path.join(TMP, name), ignore_errors=True)
print('DONE', flush=True)
