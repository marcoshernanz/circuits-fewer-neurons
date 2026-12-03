# How many measuring pairs of a prompt set are also among its ranking pairs. The scorers draw both from one stream with
# replacement, so a template with few distinct pairs gives the same pairs to both. This remakes the draws of
# task_k50.py (its word lists and draws() are read from the file), of pilots/public-sweeps/sweep_k50.py as our score
# loops call it (agreement, 1,024 and 512 pairs) and of experiments/pilot/gt_k50.py (400 and 192). Tokenizer only.
# Usage (repo root): python experiments/tasks/overlap.py [tokenizer, default gpt2] > experiments/tasks/results/overlap.txt
import os, random, sys
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'task_k50.py')).read()
ns = {}; exec(src[src.index('PEOPLE = '):src.index('ALL = [')], ns)
tok = AutoTokenizer.from_pretrained(sys.argv[1] if len(sys.argv) > 1 else 'gpt2')
bos = [tok.bos_token_id]


def enc(s):
    ids = tok.encode(s)
    return ids if ids[:1] == bos else bos + ids


one = lambda w, base=len(enc('The')): len(enc('The ' + w)) == base + 1
single = lambda a, b: len(enc(a)) == len(enc(b)) and sum(x != y for x, y in zip(enc(a), enc(b))) == 1
sva_nouns = [n for n in ns['SVA_NOUNS'] if single('The %s to the table' % n[0], 'The %s to the table' % n[1])]
shape = lambda eb, es: (len(eb), [p != q for p, q in zip(eb, es)].index(True))
report = lambda name, sets: print(f'{name:10s}', ' '.join(f'{sum(e in set(tr) for e in ev) / len(ev):5.1%} ({len(set(tr)):4d})' for tr, ev in sets))


def valid(c, x, good, bad):
    eb, es, gv, bv = enc(c), enc(x), enc(c + good), enc(c + bad)
    if len(eb) != len(es) or sum(p != q for p, q in zip(eb, es)) != 1: return None
    if len(gv) != len(eb) + 1 or len(bv) != len(eb) + 1 or gv[:-1] != eb or bv[:-1] != eb or gv[-1] == bv[-1]: return None
    return tuple(eb), tuple(es), gv[-1], bv[-1]


def task(name, seed, ntr=1024, nev=512):
    """task_k50.py: the most common shape among the first 256 valid draws, then ranking and measuring pairs from one stream."""
    probe, seen = ns['draws'](name, random.Random(seed), one, sva_nouns), []
    while len(seen) < 256:
        v = valid(*next(probe))
        if v: seen.append(shape(v[0], v[1]))
    keep, stream = max(set(seen), key=seen.count), ns['draws'](name, random.Random(seed), one, sva_nouns)

    def make(n):
        out = []
        while len(out) < n:
            v = valid(*next(stream))
            if v and shape(v[0], v[1]) == keep: out.append(v)
        return out
    return make(ntr), make(nev)


def agreement(seed, ntr=1024, nev=512):
    """sweep_k50.py, template pp."""
    rng = random.Random(seed)

    def make(n):
        out = []
        while len(out) < n:
            noun, d, p, v, num = rng.choice(sva_nouns), rng.choice(ns['SVA_DIST']), rng.choice(ns['SVA_PREP']), rng.choice(ns['SVA_VERBS']), rng.randint(0, 1)
            sb, ss = 'The %s %s the %s' % (noun[num], p, d), 'The %s %s the %s' % (noun[1 - num], p, d)
            eb, es, gv, bv = enc(sb), enc(ss), enc(sb + ' ' + v[num]), enc(sb + ' ' + v[1 - num])
            if len(eb) != len(es) or len(gv) != len(eb) + 1 or len(bv) != len(eb) + 1 or (out and len(eb) != len(out[0][0])): continue
            out.append((tuple(eb), tuple(es), gv[-1], bv[-1]))
        return out
    return make(ntr), make(nev)


def greater(seed, ntr=400, nev=192):
    """gt_k50.py."""
    rng, yy = random.Random(seed), [tok.encode('%02d' % i)[0] for i in range(100)]
    nouns = ['war', 'deal', 'trip', 'strike', 'project', 'journey', 'dispute', 'siege', 'reign', 'famine', 'drought', 'campaign', 'expedition',
             'occupation', 'contract', 'conflict', 'revolt', 'voyage', 'blockade', 'treaty']

    def make(n):
        out = []
        while len(out) < n:
            noun, cc, y = rng.choice(nouns), rng.choice(['11', '12', '13', '14', '15', '16', '17', '18', '19']), rng.randint(2, 98)
            c = bos + tok.encode('The %s lasted from the year %s%02d to the year %s' % (noun, cc, y, cc))
            x = bos + tok.encode('The %s lasted from the year %s01 to the year %s' % (noun, cc, cc))
            if tok.encode(' %s%02d' % (cc, y)) != tok.encode(' ' + cc) + [yy[y]] or c[-1] != tok.encode(' ' + cc)[0]: continue
            if tok.encode(' %s01' % cc) != tok.encode(' ' + cc) + [yy[1]]: continue
            if len(c) != len(x) or sum(a != b for a, b in zip(c, x)) != 1 or (out and len(c) != len(out[0][0])): continue
            out.append((tuple(c), tuple(x), y))
        return out
    return make(ntr), make(nev)


print('Share of the measuring pairs that are also ranking pairs, prompt sets 0 to 3 (distinct ranking pairs in parentheses)')
for name in ('dn', 'gender', 'bracket', 'verb', 'capital'): report(name, [task(name, s) for s in range(4)])
report('agreement', [agreement(s) for s in range(4)])
report('greater', [greater(s) for s in range(4)])
