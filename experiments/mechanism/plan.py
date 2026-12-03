# Write the job list of each experiment-3 instance (experiments/mechanism/jobs/g{1..8}.txt) for run.sh.
#
# Wave 1 gives every instance one seed-1 run of the eta x lambda grid, so the learning-rate landscape (and the stability
# of the highest rates) is known after one run length. The rest is spread so the instances finish at about the same
# time, and each instance runs its share in priority order: the switch branches (short), the same-lambda re-runs, the
# grid's seeds 2-3, then the warmup-stable-decay arm. Follow-up jobs decided from the results (seeds 4-5 of the tuned cells, more seeds of a
# winning bracket cell, the early switch) are appended later with fleet.sh.
# Usage (repo root): python experiments/mechanism/plan.py
# Running it again overwrites jobs/g{1..8}.txt and drops the jobs appended later. The stored files are the record of what ran.
import os

N = 8
FULL, BRANCH = 3.3, 3.3 * (4768 - 2000) / 4768          # hours per run with scoring alongside
HERE = os.path.dirname(os.path.abspath(__file__))


def lr_name(lr):
    m, e = f'{lr:.1e}'.split('e')
    return f"{m.rstrip('0').rstrip('.')}e{int(e)}"


def grid(s, lr, wd):
    return (f's{s}_wd{wd:.1f}_lr{lr_name(lr)} --seed {s} --data_seed {s} --wd {wd} --lr {lr_name(lr)}', FULL)


def switch(s, a, b, at=2000):
    return (f's{s}_wd{a:.1f}to{b:.1f}_at{at} --seed {s} --data_seed {s} --wd {b} '
            f'--parent seeds/s{s}_wd{a:.1f}/state_step{at}.pt', 3.3 * (4768 - at) / 4768)


def wsd(s, wd):
    return (f's{s}_wd{wd:.1f}_wsd --seed {s} --data_seed {s} --wd {wd} --schedule wsd --decay_start 3750 '
            f'--branch_steps 3750', FULL)


CELLS = [(1.2e-3, 0.1), (2.4e-3, 0.1), (3e-4, 1.0), (1.2e-3, 1.0), (1.2e-3, 0.5), (3e-4, 2.0)]   # B1-B6
BRACKETS = [(4.8e-3, 0.1), (2.4e-3, 1.0)]                                                     # above each lambda's range

wave1 = [grid(1, lr, wd) for lr, wd in CELLS + BRACKETS]
rest = [switch(s, 1.0, 0.1) for s in range(1, 6)] + [switch(s, 0.1, 1.0) for s in range(1, 6)]   # A1, A2
rest += [switch(s, 1.0, 1.0) for s in range(1, 6)] + [switch(s, 0.1, 0.1) for s in (1, 2)]       # same-lambda re-runs
rest += [grid(s, lr, wd) for s in (2, 3) for lr, wd in CELLS]                                    # B seeds 2-3
rest += [wsd(s, wd) for s in (1, 2, 3) for wd in (0.1, 1.0)]                                     # C

assert len(wave1) == N
jobs, load = [[j] for j in wave1], [h for _, h in wave1]
# longest first, each to the least-loaded instance (balances the finish times); then each instance runs its jobs in
# priority order
prio = {job[0]: k for k, job in enumerate(rest)}
for job in sorted(rest, key=lambda j: (-j[1], prio[j[0]])):
    i = min(range(N), key=lambda k: (load[k], k))
    jobs[i].append(job); load[i] += job[1]
jobs = [js[:1] + sorted(js[1:], key=lambda j: prio[j[0]]) for js in jobs]

os.makedirs(os.path.join(HERE, 'jobs'), exist_ok=True)
for i, js in enumerate(jobs):
    with open(os.path.join(HERE, 'jobs', f'g{i + 1}.txt'), 'w') as f:
        f.write(f'# g{i + 1}: {len(js)} jobs, about {load[i]:.1f} h (written by plan.py)\n')
        f.writelines(line + '\n' for line, _ in js)
    print(f'g{i + 1}: {len(js)} jobs, {load[i]:.1f} h')
total = sum(load)
print(f'{sum(map(len, jobs))} jobs, {total:.1f} GPU-hours, longest instance {max(load):.1f} h')
