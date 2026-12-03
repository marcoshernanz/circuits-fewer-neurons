# Score every complete checkpoint of the seed experiment as it appears, while training continues on the same GPU.
#
# A checkpoint is complete once its train_state.json exists. For each run directory RUNS/s{seed}_wd{lambda}/ and each
# scoring task, the loop finds the checkpoints missing from the task's output file and scores only those, so a restart
# (for example after a spot interruption) picks up where it left off. Tasks run in priority order across all runs:
# the primary outcome first. A checkpoint that makes a scorer fail twice is skipped and logged to RUNS/ERRORS.
# The loop exits once RUNS/TRAINING_DONE exists and a full pass finds nothing left to score.
# Usage (repo root): score_loop.py RUNS
import json, os, subprocess, sys, time

RUNS = os.path.abspath(sys.argv[1])
PY = sys.executable
HFC = os.environ.get('HFC', '/tmp/hfc')
LATE = {4250, 4500, 4768}                    # last three checkpoints: also scored with template seeds 1-3
SVA = dict(NTR='1024', NEV='512', KSTEP='4', TOPN='1024')
sweep, gt, heads, conf = 'pilots/public-sweeps/sweep_k50.py', 'experiments/pilot/gt_k50.py', 'pilots/public-sweeps/heads_k50.py', 'pilots/public-sweeps/confound.py'

# (output file, command prefix, extra environment, which checkpoints)
TASKS = [('sva_pp.json', [PY, sweep], dict(SVA, TEMPLATE='pp', TSEED='0'), 'all')]
TASKS += [(f'sva_pp_t{t}.json', [PY, sweep], dict(SVA, TEMPLATE='pp', TSEED=str(t)), 'late') for t in (1, 2, 3)]
TASKS += [('sva_rc.json', [PY, sweep], dict(SVA, TEMPLATE='rc', TSEED='0'), 'all')]
TASKS += [(f'sva_rc_t{t}.json', [PY, sweep], dict(SVA, TEMPLATE='rc', TSEED=str(t)), 'late') for t in (1, 2, 3)]
TASKS += [('gt.json', [PY, gt], dict(TSEED='0', TOPN='512'), 'all')]
TASKS += [(f'gt_t{t}.json', [PY, gt], dict(TSEED=str(t), TOPN='512'), 'late') for t in (1, 2, 3)]
TASKS += [('heads.json', [PY, heads], {}, 'all'), ('conf.json', [PY, conf], {}, 'all')]
NEEDS_CACHE = {sweep, heads, conf}           # these take a cache directory before the checkpoints
failures = {}


def log(msg):
    with open(os.path.join(RUNS, 'ERRORS'), 'a') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')


def ready(run):
    d = os.path.join(run, 'ckpt')
    if not os.path.isdir(d): return []
    out = [os.path.join(d, c) for c in os.listdir(d) if os.path.exists(os.path.join(d, c, 'train_state.json'))]
    return sorted(out, key=lambda c: int(c.rsplit('step', 1)[1]))


def done(path):
    try: return set(json.load(open(path)))
    except (FileNotFoundError, json.JSONDecodeError): return set()


def run_scorer(cmd, env, out, specs):
    args = cmd + [out] + ([HFC] if cmd[1] in NEEDS_CACHE else []) + specs
    with open(os.path.join(RUNS, 'score.out'), 'a') as f:
        return subprocess.run(args, env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT).returncode


while True:
    runs = sorted(os.path.join(RUNS, r) for r in os.listdir(RUNS)
                  if r.startswith('s') and '_wd' in r and os.path.isdir(os.path.join(RUNS, r)))
    training_done = os.path.exists(os.path.join(RUNS, 'TRAINING_DONE'))
    worked = False
    for name, cmd, env, which in TASKS:
        for run in runs:
            out = os.path.join(run, name)
            have = done(out)
            todo = [c for c in ready(run) if c not in have and (which == 'all' or int(c.rsplit('step', 1)[1]) in LATE)
                    and failures.get((name, c), 0) < 2]
            if not todo: continue
            worked = True
            if run_scorer(cmd, env, out, todo) != 0:   # find the failing checkpoint(s) one by one
                for c in [c for c in todo if c not in done(out)]:
                    if run_scorer(cmd, env, out, [c]) != 0:
                        failures[(name, c)] = failures.get((name, c), 0) + 1
                        log(f'scorer {name} failed on {c} (attempt {failures[(name, c)]})')
    if training_done and not worked: break
    if not worked: time.sleep(300)
open(os.path.join(RUNS, 'SCORING_DONE'), 'w').close()
