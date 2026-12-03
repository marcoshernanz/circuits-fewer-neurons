# analyze.py on made-up results with known answers: the rule index falls with the learning rate with slope B, weight decay
# 1 sits D below weight decay 0.1, and the length series has slope C. Run from the repo root: python experiments/public/test_analyze.py
import json, math, os, random, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
B, D, C, NOISE = -0.6, -0.2, -0.15, 0.15
rng = random.Random(0)
curve = lambda k: {str(2 ** e): [max(0.0, min(1.0, 0.5 + 0.25 * (e - math.log2(k))))] * 2 for e in range(17)}   # crosses 0.5 at k, ceiling 1
with tempfile.TemporaryDirectory() as tmp:
    for line in open(os.path.join(HERE, 'models.txt')):
        if not line.strip() or line.startswith('#'): continue
        repo, kind, size, eta, lam, tokens = line.split(); eta, lam, tokens = float(eta), float(lam), float(tokens)
        base = 60 * (eta / 4e-4) ** B * math.exp(D * (lam == 1.0)) if kind in ('grid', 'row') else 80 * (tokens / 20) ** C * (1.3 if size == '1B' else 1)
        res = {'loss': dict(per_token=3.0, per_char=0.8, tokens=32768)}
        for t in ('dn', 'gender', 'bracket', 'verb', 'capital', 'language', 'city', 'pp'):
            for s in range(4):
                k = base * (5 if t in ('capital', 'language', 'city') else 1) * math.exp(rng.gauss(0, NOISE))
                acc = 0.5 if (repo.endswith('WD1-LR32') and t == 'dn') else 0.97                      # one model fails the gate on one task
                res[f'{t}/t{s}/src'] = dict(acc=acc, acc_s=0.95, k50=k, curve=curve(k))
        json.dump({repo: res}, open(os.path.join(tmp, repo.replace('/', '__') + '.json'), 'w'))
    txt = subprocess.run([sys.executable, os.path.join(HERE, 'analyze.py'), tmp], capture_output=True, text=True, check=True).stdout
print(txt)
for want in ('Rule 1: holds', 'Rule 2: weight decay matters little', 'Rule 3: length counts less than half as much', '19 of 20', 'WD1-LR32`: dn 0.50'):
    assert want in txt, want
print('ok')
