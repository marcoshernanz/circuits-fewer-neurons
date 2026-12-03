# Score the checkpoints of models.txt with experiments/tasks/task_k50.py, one at a time: download from the Hub, score,
# delete the weights. Results: results/REPO.json ("/" written "__"), keyed by the repo as task_k50.py does. A restart
# skips what is done. The settings are those of README.md ("The scoring").
# Usage (repo root): score.py [REGEX]
# Environment: SHARD=I/N (this worker takes every Nth checkpoint, starting at the Ith), TMP_DIR (where the weights go;
# one for each worker), LIST=1 (print the checkpoints selected and stop), TSEEDS (0,1), TASKS (dn,gender,bracket).
import json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, TMP = os.path.join(HERE, 'results'), os.environ.get('TMP_DIR', os.path.join(HERE, '..', '..', 'checkpoints', 'optimizers'))
TSEEDS, TASKS = os.environ.get('TSEEDS', '0,1'), os.environ.get('TASKS', 'dn,gender,bracket')
todo = [l.split()[0] for l in open(os.path.join(HERE, 'models.txt')) if l.strip() and not l.startswith('#')]
todo = [r for r in todo if re.search(sys.argv[1] if len(sys.argv) > 1 else '', r)]
if os.environ.get('SHARD'): i, n = map(int, os.environ['SHARD'].split('/')); todo = todo[i::n]
if os.environ.get('LIST'): print('\n'.join(todo)); sys.exit()
os.makedirs(OUT, exist_ok=True)
for repo in todo:
    out = os.path.join(OUT, repo.replace('/', '__') + '.json')
    have = json.load(open(out)).get(repo, {}) if os.path.exists(out) else {}
    if all('dirs' in have.get(f'{t}/t{s}/src', {}) for t in TASKS.split(',') for s in TSEEDS.split(',')): continue
    shutil.rmtree(TMP, ignore_errors=True)
    from huggingface_hub import snapshot_download
    try: path = snapshot_download(repo, cache_dir=TMP, allow_patterns=['*.json', '*.safetensors'])
    except Exception as e: print(f'no download: {repo} {str(e)[:200]}', flush=True); continue
    env = dict(os.environ, TASKS=TASKS, TSEEDS=TSEEDS, POSNS='src', MEASURES='dirs', CHUNK=os.environ.get('CHUNK', '256'))
    if subprocess.run([sys.executable, os.path.join(HERE, '..', 'tasks', 'task_k50.py'), out, f'{repo}={path}'], env=env).returncode != 0:
        print(f'scorer failed: {repo}', flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
print('DONE', flush=True)
