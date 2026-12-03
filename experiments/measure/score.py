# Score the checkpoints of README.md with experiments/tasks/task_k50.py and its MEASURES, one at a time: download, score,
# delete the weights. Ours are the lines of checkpoints.txt (from the bucket); the public ones are the grid models of
# ../public/models.txt at weight decay 0 and 0.1 (from the Hub). Results: results/NAME.json ("/" written "__"), keyed
# as by task_k50.py: for ours "NAME/ckpt/step4768", for the public models the repo. A restart skips what is done.
# Our 153M runs get every measure on the rule tasks; capital, the other sizes and the public models get the directions.
# Usage (repo root): score.py [REGEX]
# Environment: SHARD=I/N (this worker takes every Nth checkpoint, starting at the Ith), TMP_DIR (where the weights go;
# one for each worker), LIST=1 (print the checkpoints selected and stop), TSEEDS (0,1).
import json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUCKET = os.environ.get('BUCKET', 'hf://buckets/marcoshernanz/wd-circuit-sparsity')  # public; holds the checkpoints of our runs
OUT, TMP = os.path.join(HERE, 'results'), os.environ.get('TMP_DIR', os.path.join(HERE, '..', '..', 'checkpoints', 'measure'))
TSEEDS, RULES, STEP = os.environ.get('TSEEDS', '0,1'), 'dn,gender,bracket', 4768
lines = lambda f: [l.split() for l in open(os.path.join(HERE, f)) if l.strip() and not l.startswith('#')]
todo = [(n, w, s) for n, w, s, _ in lines('checkpoints.txt')]
todo += [(r, 'hub', s) for r, kind, s, _, wd, _ in lines('../public/models.txt') if kind == 'grid' and float(wd) <= 0.1]
todo = [t for t in todo if re.search(sys.argv[1] if len(sys.argv) > 1 else '', t[0])]
if os.environ.get('SHARD'): i, n = map(int, os.environ['SHARD'].split('/')); todo = todo[i::n]
if os.environ.get('LIST'): print('\n'.join(t[0] for t in todo)); sys.exit()
os.makedirs(OUT, exist_ok=True)
for name, where, size in todo:
    out, spec = os.path.join(OUT, name.replace('/', '__') + '.json'), name if where == 'hub' else f'{name}/ckpt/step{STEP}'
    jobs = [(RULES, 'dirs,exact,mask' if size == '153M' else 'dirs')] + ([('capital', 'dirs')] if where != 'hub' else [])
    have = json.load(open(out)).get(spec, {}) if os.path.exists(out) else {}
    jobs = [(ts, ms) for ts, ms in jobs if not all(m in have.get(f'{t}/t{s}/src', {}) for t in ts.split(',') for s in TSEEDS.split(',') for m in ms.split(','))]
    if not jobs: continue
    shutil.rmtree(TMP, ignore_errors=True)
    if where == 'hub':
        from huggingface_hub import snapshot_download
        path = snapshot_download(name, cache_dir=TMP, allow_patterns=['*.json', '*.safetensors', 'tokenizer.model'])
    else:
        path = os.path.join(TMP, 'ckpt')
        if subprocess.run(['hf', 'sync', f'{BUCKET}/{where}/ckpt/step{STEP}', path], capture_output=True).returncode != 0 or not os.path.exists(f'{path}/model.safetensors'):
            print(f'no checkpoint: {name}', flush=True); continue
    for tasks, measures in jobs:
        env = dict(os.environ, TASKS=tasks, TSEEDS=TSEEDS, POSNS='src', MEASURES=measures, CHUNK='256' if where == 'hub' else '0')
        if subprocess.run([sys.executable, os.path.join(HERE, '..', 'tasks', 'task_k50.py'), out, f'{spec}={path}'], env=env).returncode != 0:
            print(f'scorer failed: {name} {tasks}', flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
print('DONE', flush=True)
