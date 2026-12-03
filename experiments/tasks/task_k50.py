# Circuit size (k50) on tasks beyond SVA and greater-than, measured as in pilots/public-sweeps/sweep_k50.py.
#
# A task is a set of prompt pairs. The clean and the corrupted prompt differ in one token (the source), and each pair has
# a good and a bad next token; for the corrupted prompt the bad token is the right answer. The metric is
# log p(good) - log p(bad) at the last position.
#   dn       "The teacher saw these old" -> " books" / " book"            (source: this/these, that/those)
#   gender   "The king said that" -> " he" / " she"                       (source: the gendered noun)
#   bracket  "The results (see Table 3" -> ")" / "]"                      (source: the opening bracket)
#   capital  "The capital of France is" -> " Paris" / " Rome"             (source: the country; bad is the other one's capital)
#   capitalN the capital task on N of its countries, drawn by the template seed (capital4: four countries)
#   verb     "The man will never" -> " go" / " gone"                      (source: will/has)
#   language "The official language of France is" -> " French" / " Italian"   (source: the country; bad is the other one's)
#   city     "The city of Paris is in" -> " France" / " Italy"           (source: the city)
#   opposite "The opposite of hot is" -> " cold" / " small"               (source: the word; bad is the other one's opposite)
#   continent "The country of France is in" -> " Europe" / " Asia"        (source: the country; three answers for 30 countries)
#   past     "Today we go and yesterday we" -> " went" / " saw"           (source: the verb; irregular past forms)
#   plural   "There is one book here and there are two" -> " books" / " cars"   (source: the noun; regular plurals)
#   color    "The color of grass is" -> " green" / " white"               (source: the thing)
#   next     "The day after Monday is" -> " Tuesday" / " Friday"          (source: the day or month; bad is what follows the other)
#   ioi      "When Mary and John went to the store, John gave a book to" -> " Mary" / " John"   (source: the second "John")
#   pp       the SVA template of sweep_k50.py, to check this scorer against it (same draws for the same TSEED)
# Units: MLP neurons (down_proj inputs) at one position, the source (POSN src) or the last one (POSN last).
# Attribution: (act - mean) * grad of the clean metric. k50: smallest k (log-interpolated) with min(necessity,
# sufficiency) >= 0.5; necessity is the share of the clean metric lost when the top-k neurons are mean-ablated, sufficiency
# the share of the clean-minus-corrupted metric moved when they are patched in from the corrupted run.
# k grid: every power of two up to two thirds of the neurons (2^14 of 24,576 in the 153M model; 2^15 of 55,296 in the 371M
# one), then the points 2^(i/KSTEP) inside the octave where 0.5 is first crossed. This is
# the grid of sweep_k50.py with fewer forward passes; the two agree unless the curve dips back under 0.5 below that octave.
# Usage: task_k50.py out.json checkpoint ...     One model load per checkpoint; results under out[checkpoint]["task/tSEED/POSN"].
# A checkpoint is a directory, or NAME=DIRECTORY to store the results under NAME (experiments/public/score_public.py).
# Any tokenizer and any model with layers[i].mlp.down_proj works (ours, Llama and OLMo-2 from the Hub). Prompts must have
# one length and one source position: the most common one among the first 256 valid draws is kept, which is every draw
# with the GPT-2 tokenizer.
# Environment: TASKS (comma list; default dn,gender,bracket,capital,verb,next), TSEEDS (0), POSNS (src), NTR, NEV (pairs for
# ranking and for measuring; 1024, 512), KSTEP (4), TOPN (1024), DTYPE (float32 off CUDA), CHUNK (0: every forward pass
# takes all its pairs at once, as for our runs; N: at most N prompts a pass, for models whose batch does not fit in memory.
# The measures are the same sums either way, so the two agree up to rounding).
# MEASURES (comma list; experiments/measure/README.md) adds to each result:
#   exact  k50 with the first XN (2048) neurons of the ranking put in the order of their effect one at a time (the smaller of
#          necessity and sufficiency) on XP (64) of the ranking pairs; XC (32) neurons a pass. Not for CHUNK.
#   mask   k50 with the neurons ranked by the logit of a learned mask: MSTEPS (300) steps of Adam (MLR 0.1) on batches of
#          MBATCH (128) ranking pairs, from the logit MINIT (3); a draw of the mask each step; loss = ln(expected neurons) +
#          MRHO (10) * (shortfall of necessity and of sufficiency below MTAU (0.6)). Also n, the neurons with a logit above
#          0, and `at`, the two measures with those on the measuring pairs. Not for CHUNK.
#   dirs   units that do not depend on the neuron basis. A direction is a right singular vector of clean minus corrupted
#          of what a layer's MLP writes at the position (the output of down_proj) on the ranking pairs. d50: the smallest
#          number of (layer, direction) units, ranked by attribution in those coordinates, with both measures at 0.5.
#          L50: the same with whole layers, in the order of their effect alone. one: the two measures with the best
#          direction of every layer; full: with everything every layer writes.
import sys, json, math, os, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

out, specs = sys.argv[1], sys.argv[2:]
dev = 'cuda' if torch.cuda.is_available() else 'mps'
DT = torch.bfloat16 if dev == 'cuda' else getattr(torch, os.environ.get('DTYPE', 'float32'))
env = os.environ.get
NTR, NEV, KSTEP, TOPN = int(env('NTR', '1024')), int(env('NEV', '512')), int(env('KSTEP', '4')), int(env('TOPN', '1024'))
TSEEDS, POSNS = [int(t) for t in env('TSEEDS', '0').split(',')], env('POSNS', 'src').split(',')
CHUNK = int(env('CHUNK', '0'))
parts = lambda n: [slice(i, i + CHUNK) for i in range(0, n, CHUNK)]

PEOPLE = ['man', 'woman', 'boy', 'girl', 'teacher', 'doctor', 'farmer', 'driver']
DN_VERBS = ['saw', 'liked', 'bought', 'found', 'wanted', 'took', 'sold', 'moved']
DETS = [('this', 'these'), ('that', 'those')]
ADJS = ['old', 'new', 'small', 'large', 'big', 'red', 'black', 'white']
THINGS = ['book', 'car', 'house', 'table', 'door', 'window', 'tree', 'road', 'picture', 'letter', 'coat', 'chair', 'dog',
          'horse', 'boat', 'tool', 'bag', 'stone', 'coin', 'shirt']
GENDERED = [('king', 'queen'), ('man', 'woman'), ('boy', 'girl'), ('father', 'mother'), ('son', 'daughter'),
            ('brother', 'sister'), ('uncle', 'aunt'), ('husband', 'wife'), ('prince', 'princess'), ('actor', 'actress'),
            ('nephew', 'niece'), ('grandfather', 'grandmother'), ('gentleman', 'lady'), ('monk', 'nun')]
SAY = ['said', 'knew', 'thought', 'believed', 'hoped', 'felt', 'claimed', 'feared']
BR_NOUNS = ['results', 'data', 'method', 'values', 'model', 'process', 'figures', 'effect', 'pattern', 'structure']
BR_LEAD = ['see', 'in', 'from']
BR_REF = ['Figure', 'Table', 'Section', 'Chapter']
CAPITALS = [('France', 'Paris'), ('Italy', 'Rome'), ('Germany', 'Berlin'), ('Spain', 'Madrid'), ('Japan', 'Tokyo'),
            ('China', 'Beijing'), ('Russia', 'Moscow'), ('Egypt', 'Cairo'), ('England', 'London'), ('Greece', 'Athens'),
            ('Ireland', 'Dublin'), ('Austria', 'Vienna'), ('Poland', 'Warsaw'), ('Norway', 'Oslo'), ('Sweden', 'Stockholm'),
            ('Portugal', 'Lisbon'), ('Peru', 'Lima'), ('Cuba', 'Havana'), ('Iraq', 'Baghdad'), ('Iran', 'Tehran'),
            ('Syria', 'Damascus'), ('Kenya', 'Nairobi'), ('India', 'Delhi'), ('Canada', 'Ottawa'), ('Turkey', 'Ankara'),
            ('Belgium', 'Brussels'), ('Hungary', 'Budapest'), ('Thailand', 'Bangkok'), ('Vietnam', 'Hanoi'),
            ('Afghanistan', 'Kabul'), ('Lebanon', 'Beirut'), ('Scotland', 'Edinburgh')]
LANGS = [('France', 'French'), ('Italy', 'Italian'), ('Germany', 'German'), ('Spain', 'Spanish'), ('Japan', 'Japanese'),
         ('China', 'Chinese'), ('Russia', 'Russian'), ('Greece', 'Greek'), ('Poland', 'Polish'), ('Sweden', 'Swedish'),
         ('Portugal', 'Portuguese'), ('Turkey', 'Turkish'), ('Hungary', 'Hungarian'), ('Thailand', 'Thai'), ('Vietnam', 'Vietnamese'),
         ('Korea', 'Korean'), ('Norway', 'Norwegian'), ('Denmark', 'Danish'), ('Finland', 'Finnish'), ('Holland', 'Dutch'),
         ('Egypt', 'Arabic'), ('Iran', 'Persian'), ('Israel', 'Hebrew'), ('India', 'Hindi'), ('England', 'English'),
         ('Ireland', 'Irish'), ('Mexico', 'Spanish'), ('Brazil', 'Portuguese'), ('Austria', 'German'), ('Iraq', 'Arabic')]
MORE_CITIES = [('Milan', 'Italy'), ('Munich', 'Germany'), ('Barcelona', 'Spain'), ('Shanghai', 'China'), ('Mumbai', 'India'),
               ('Sydney', 'Australia'), ('Toronto', 'Canada'), ('Venice', 'Italy'), ('Hamburg', 'Germany'), ('Osaka', 'Japan'),
               ('Istanbul', 'Turkey'), ('Glasgow', 'Scotland'), ('Manchester', 'England'), ('Lyon', 'France'), ('Florence', 'Italy')]
OPPOSITES = [('hot', 'cold'), ('big', 'small'), ('up', 'down'), ('good', 'bad'), ('black', 'white'), ('rich', 'poor'),
             ('old', 'young'), ('fast', 'slow'), ('happy', 'sad'), ('light', 'dark'), ('high', 'low'), ('long', 'short'),
             ('open', 'closed'), ('early', 'late'), ('true', 'false'), ('strong', 'weak'), ('hard', 'soft'), ('wet', 'dry'),
             ('left', 'right'), ('day', 'night'), ('north', 'south'), ('east', 'west'), ('love', 'hate'), ('war', 'peace'),
             ('male', 'female'), ('inside', 'outside'), ('top', 'bottom'), ('full', 'empty'), ('first', 'last'), ('thick', 'thin'),
             ('wide', 'narrow'), ('life', 'death'), ('win', 'lose'), ('buy', 'sell'), ('push', 'pull'), ('above', 'below'),
             ('before', 'after'), ('positive', 'negative'), ('summer', 'winter'), ('easy', 'difficult')]
CONTINENTS = {'Europe': ['France', 'Italy', 'Germany', 'Spain', 'Poland', 'Greece', 'Sweden', 'Norway', 'Ireland', 'Austria',
                         'Portugal', 'Belgium', 'Hungary', 'Denmark', 'Finland'],
              'Asia': ['Japan', 'China', 'India', 'Thailand', 'Vietnam', 'Iran', 'Iraq', 'Syria', 'Korea', 'Pakistan', 'Nepal',
                       'Indonesia', 'Malaysia'],
              'Africa': ['Egypt', 'Kenya', 'Nigeria', 'Ghana', 'Ethiopia', 'Uganda', 'Sudan', 'Morocco', 'Zimbabwe', 'Tanzania',
                         'Somalia', 'Zambia']}
COLORS = [('grass', 'green'), ('snow', 'white'), ('blood', 'red'), ('coal', 'black'), ('milk', 'white'), ('gold', 'yellow'),
          ('chocolate', 'brown'), ('salt', 'white'), ('charcoal', 'black'), ('emeralds', 'green'), ('rubies', 'red'), ('lemons', 'yellow'),
          ('bananas', 'yellow'), ('tomatoes', 'red'), ('ivory', 'white'), ('ink', 'black'), ('butter', 'yellow'), ('leaves', 'green'),
          ('fire', 'red'), ('mud', 'brown'), ('wood', 'brown'), ('ice', 'white'), ('tar', 'black'), ('cherries', 'red')]
PASTS = [('go', 'went'), ('see', 'saw'), ('take', 'took'), ('give', 'gave'), ('eat', 'ate'), ('write', 'wrote'), ('know', 'knew'),
         ('speak', 'spoke'), ('break', 'broke'), ('choose', 'chose'), ('fall', 'fell'), ('drive', 'drove'), ('forget', 'forgot'),
         ('hide', 'hid'), ('steal', 'stole'), ('grow', 'grew'), ('draw', 'drew'), ('throw', 'threw'), ('come', 'came'), ('run', 'ran'),
         ('sing', 'sang'), ('swim', 'swam'), ('begin', 'began'), ('drink', 'drank'), ('win', 'won'), ('buy', 'bought'),
         ('think', 'thought'), ('bring', 'brought'), ('teach', 'taught'), ('catch', 'caught'), ('sell', 'sold'), ('tell', 'told'),
         ('find', 'found'), ('make', 'made'), ('say', 'said'), ('get', 'got'), ('sit', 'sat'), ('stand', 'stood'), ('lose', 'lost'),
         ('pay', 'paid'), ('meet', 'met'), ('leave', 'left'), ('keep', 'kept'), ('sleep', 'slept'), ('feel', 'felt'),
         ('build', 'built'), ('send', 'sent'), ('spend', 'spent')]
AUX = ('will', 'has')
ADVS = ['never', 'always', 'often', 'also', 'not', 'probably', 'certainly', 'still']
VFORMS = [('go', 'gone'), ('see', 'seen'), ('take', 'taken'), ('give', 'given'), ('eat', 'eaten'), ('write', 'written'),
          ('know', 'known'), ('speak', 'spoken'), ('break', 'broken'), ('choose', 'chosen'), ('fall', 'fallen'), ('drive', 'driven'),
          ('forget', 'forgotten'), ('hide', 'hidden'), ('steal', 'stolen'), ('grow', 'grown'), ('draw', 'drawn'), ('throw', 'thrown'),
          ('be', 'been'), ('do', 'done')]
SEQS = [('day', ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']),
        ('month', ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'])]
NEXT_FRAMES = ['The %s after %s is', 'The %s after %s was', 'The %s following %s is', 'The %s following %s was']
NAMES = ['Mary', 'John', 'Tom', 'James', 'Sarah', 'Paul', 'Mark', 'Anna', 'David', 'Peter', 'Laura', 'Susan', 'Robert',
         'Michael', 'Lisa', 'Emma', 'George', 'Henry', 'Alice', 'Jack']
PLACES = ['store', 'park', 'school', 'office', 'station', 'market', 'hospital', 'library']
GIFTS = ['book', 'drink', 'letter', 'gift', 'key', 'ticket', 'pen', 'map']
# the SVA lists of sweep_k50.py
SVA_NOUNS = [('key', 'keys'), ('dog', 'dogs'), ('author', 'authors'), ('pilot', 'pilots'), ('girl', 'girls'), ('boy', 'boys'),
             ('car', 'cars'), ('house', 'houses'), ('friend', 'friends'), ('student', 'students'), ('teacher', 'teachers'),
             ('doctor', 'doctors'), ('book', 'books'), ('player', 'players'), ('worker', 'workers'), ('child', 'children'),
             ('man', 'men'), ('woman', 'women'), ('officer', 'officers'), ('farmer', 'farmers')]
SVA_DIST = ['table', 'cabinet', 'city', 'park', 'window', 'door', 'road', 'school', 'river', 'office']
SVA_PREP = ['to', 'near', 'behind', 'of', 'by']
SVA_VERBS = [('is', 'are'), ('was', 'were'), ('has', 'have')]


def draws(task, rng, one, sva_nouns):
    """An endless stream of (clean, corrupted, good, bad) strings for a task. `one` keeps the words that are one token."""
    if task == 'dn':
        things = [t for t in THINGS if one(t) and one(t + 's')]; adjs, people = [a for a in ADJS if one(a)], [p for p in PEOPLE if one(p)]
        while True:
            d, num, n = rng.choice(DETS), rng.randint(0, 1), rng.choice(things)
            s = 'The %s %s %%s %s' % (rng.choice(people), rng.choice(DN_VERBS), rng.choice(adjs))
            yield s % d[num], s % d[1 - num], ' ' + n + 's' * num, ' ' + n + 's' * (1 - num)
    if task == 'gender':
        pairs = [p for p in GENDERED if one(p[0]) and one(p[1])]
        while True:
            p, g, v = rng.choice(pairs), rng.randint(0, 1), rng.choice(SAY)
            yield 'The %s %s that' % (p[g], v), 'The %s %s that' % (p[1 - g], v), (' he', ' she')[g], (' she', ' he')[g]
    if task == 'bracket':
        while True:
            s = 'The %s %%s%s %s %d' % (rng.choice(BR_NOUNS), rng.choice(BR_LEAD), rng.choice(BR_REF), rng.randint(1, 9)); b = rng.randint(0, 1)
            yield s % '(['[b], s % '(['[1 - b], ')]'[b], ')]'[1 - b]
    if task.startswith('capital'):
        caps = [c for c in CAPITALS if one(c[0]) and one(c[1])]
        if task != 'capital': caps = rng.sample(caps, int(task[7:]))            # capital4: four of the countries, drawn by the template seed
        while True:
            (a, ca), (b, cb) = rng.sample(caps, 2); s = 'The capital of %%s %s' % rng.choice(['is', 'was'])
            yield s % a, s % b, ' ' + ca, ' ' + cb
    if task == 'verb':
        forms = [f for f in VFORMS if one(f[0]) and one(f[1])]; people = [p for p in PEOPLE if one(p)]
        while True:
            f, a = rng.choice(forms), rng.randint(0, 1); s = 'The %s %%s %s' % (rng.choice(people), rng.choice(ADVS))
            yield s % AUX[a], s % AUX[1 - a], ' ' + f[a], ' ' + f[1 - a]
    if task == 'language':
        ls = [c for c in LANGS if one(c[0]) and one(c[1])]
        while True:
            (a, la), (b, lb) = rng.sample(ls, 2)
            if la == lb: continue
            s = 'The %s language of %%s %s' % (rng.choice(['official', 'main', 'national']), rng.choice(['is', 'was']))
            yield s % a, s % b, ' ' + la, ' ' + lb
    if task == 'city':
        cs = [c for c in [(k, c) for c, k in CAPITALS] + MORE_CITIES if one(c[0]) and one(c[1])]
        while True:
            (a, ca), (b, cb) = rng.sample(cs, 2)
            if ca == cb: continue
            s = 'The city of %%s %s in' % rng.choice(['is', 'was'])
            yield s % a, s % b, ' ' + ca, ' ' + cb
    if task == 'opposite':
        ws = [w for p in OPPOSITES if one(p[0]) and one(p[1]) for w in (p, p[::-1])]
        while True:
            (a, oa), (b, ob) = rng.sample(ws, 2)
            if a == ob: continue                                                # neither answer appears in the other prompt
            s = 'The opposite of %%s %s' % rng.choice(['is', 'was'])
            yield s % a, s % b, ' ' + oa, ' ' + ob
    if task == 'continent':
        cs = [(c, k) for k, v in CONTINENTS.items() for c in v if one(c)]
        while True:
            (a, ca), (b, cb) = rng.sample(cs, 2)
            if ca == cb: continue
            s = 'The %s of %%s %s in' % (rng.choice(['country', 'nation']), rng.choice(['is', 'was']))
            yield s % a, s % b, ' ' + ca, ' ' + cb
    if task == 'color':
        cs = [c for c in COLORS if one(c[0]) and one(c[1])]
        while True:
            (a, ca), (b, cb) = rng.sample(cs, 2)
            if ca == cb: continue
            s = 'The %s of %%s %s' % (rng.choice(['color', 'colour']), rng.choice(['is', 'was']))
            yield s % a, s % b, ' ' + ca, ' ' + cb
    if task == 'past':
        fs = [f for f in PASTS if one(f[0]) and one(f[1])]
        while True:
            (a, pa), (b, pb) = rng.sample(fs, 2); p = rng.choice(['we', 'they', 'you', 'I'])
            s = 'Today %s %%s and yesterday %s' % (p, p)
            yield s % a, s % b, ' ' + pa, ' ' + pb
    if task == 'plural':
        ns = [n for n in THINGS + ['teacher', 'doctor', 'farmer', 'driver', 'boy', 'girl'] if one(n) and one(n + 's')]
        while True:
            a, b = rng.sample(ns, 2); s = 'There is one %%s here and there are %s' % rng.choice(['two', 'three', 'four', 'many'])
            yield s % a, s % b, ' ' + a + 's', ' ' + b + 's'
    if task == 'next':
        while True:
            kind, seq = rng.choice(SEQS); i, j = rng.sample(range(len(seq)), 2); s = rng.choice(NEXT_FRAMES)
            nxt = lambda q: ' ' + seq[(q + 1) % len(seq)]
            if nxt(i) == ' ' + seq[j] or nxt(j) == ' ' + seq[i]: continue      # neither answer appears in the other prompt
            yield s % (kind, seq[i]), s % (kind, seq[j]), nxt(i), nxt(j)
    if task == 'ioi':
        names = [n for n in NAMES if one(n)]
        while True:
            a, b = rng.sample(names, 2); first = (a, b) if rng.randint(0, 1) else (b, a)   # a is the indirect object, b the subject
            s = 'When %s and %s went to the %s, %%s gave a %s to' % (first[0], first[1], rng.choice(PLACES), rng.choice(GIFTS))
            yield s % b, s % a, ' ' + a, ' ' + b
    if task == 'pp':   # draw order of sweep_k50.py
        while True:
            ns, d, p, v, num = rng.choice(sva_nouns), rng.choice(SVA_DIST), rng.choice(SVA_PREP), rng.choice(SVA_VERBS), rng.randint(0, 1)
            yield 'The %s %s the %s' % (ns[num], p, d), 'The %s %s the %s' % (ns[1 - num], p, d), ' ' + v[num], ' ' + v[1 - num]
    raise ValueError(task)


ALL = ['dn', 'gender', 'bracket', 'capital', 'verb', 'next']
TASKS = env('TASKS', ','.join(ALL)).split(',')
MEAS = [m for m in env('MEASURES', '').split(',') if m]
DIRS = 'dirs' in MEAS
XN, XP, XC = int(env('XN', '2048')), int(env('XP', '64')), int(env('XC', '32'))     # exact: candidates, pairs, candidates a pass
MSTEPS, MBATCH, MLR = int(env('MSTEPS', '300')), int(env('MBATCH', '128')), float(env('MLR', '0.1'))
MRHO, MTAU, MINIT = float(env('MRHO', '10')), float(env('MTAU', '0.6')), float(env('MINIT', '3'))
done = lambda res, key: key in res and all(m in res[key] for m in MEAS)


def cross(curve, th=0.5):
    """Smallest k (log-interpolated between the points of the curve) where min(necessity, sufficiency) reaches th."""
    prev = None
    for k in sorted(curve):
        v = min(curve[k])
        if v >= th:
            if prev is None: return float(k)
            k0, v0 = prev; t = (th - v0) / (v - v0 + 1e-9)
            return 2 ** (math.log2(k0) + t * (math.log2(k) - math.log2(k0)))
        prev = (k, v)
    return float('nan')


res_all = json.load(open(out)) if os.path.exists(out) else {}
for spec in specs:
    res = res_all.setdefault(spec.split('=', 1)[0], {})
    todo = [(t, s, p) for t in TASKS for s in TSEEDS for p in POSNS if not done(res, f'{t}/t{s}/{p}')]
    if not todo: continue
    path = spec.split('=', 1)[-1]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=DT).to(dev).eval().requires_grad_(False)
    downs = [l.mlp.down_proj for l in model.model.layers]
    L, FF, D = len(downs), model.config.intermediate_size, model.config.hidden_size
    NE = (2 * L * FF // 3).bit_length()                     # powers of two on the k grid: 2^0 ... 2^(NE-1)

    def enc(s):
        ids = tok.encode(s)
        return ids if tok.bos_token_id is None or ids[:1] == [tok.bos_token_id] else [tok.bos_token_id] + ids

    one = lambda w, base=len(enc('The')): len(enc('The ' + w)) == base + 1          # a word of one token after a space
    single = lambda a, b: len(enc(a)) == len(enc(b)) and sum(x != y for x, y in zip(enc(a), enc(b))) == 1
    sva_nouns = [n for n in SVA_NOUNS if single('The %s to the table' % n[0], 'The %s to the table' % n[1])]
    # What a pass does at position `pos`. mode: None (nothing), rec (record), grab (keep for gradients), mean or src (replace
    # with the mean or with the corrupted run's value: the neurons of `masks`, one neuron a prompt (`one`), every neuron
    # by a weight (`soft`), or the directions `proj` of what the MLP writes).
    state = {'mode': None, 'pos': None, 'sl': slice(None), 'masks': None, 'one': None, 'soft': None, 'proj': None, 'reco': None, 'outs': None}

    def mk(li):
        def pre(mod, args):                                 # the neurons: the input of down_proj
            h = args[0]; m = state['mode']; P = state['pos']
            if m == 'grab':
                h = h.detach().requires_grad_(True); state['acts'][li] = h; return (h,)
            if m == 'rec': state['rec'][li] = h[:, P].detach().float().clone(); return None
            if m not in ('mean', 'src'): return None
            if state['masks'] is not None and state['any'][li]:
                h = h.clone(); h[:, P] = torch.where(state['masks'][li], (state['mu'][li] if m == 'mean' else state['src'][li][state['sl']]).to(h.dtype), h[:, P])
                return (h,)
            if state['one'] is not None and li in state['one']:
                rows, neu, pair = state['one'][li]; h = h.clone()
                h[rows, P, neu] = (state['mu'][li][neu] if m == 'mean' else state['src'][li][pair, neu]).to(h.dtype); return (h,)
            if state['soft'] is not None:
                tgt = (state['mu'][li] if m == 'mean' else state['src'][li]).to(h.dtype); h = h.clone()
                h[:, P] = h[:, P] + state['soft'][li].to(h.dtype) * (tgt - h[:, P]); return (h,)
            return None

        def post(mod, args, o):                             # what the MLP writes: the output of down_proj
            m = state['mode']; P = state['pos']
            if m == 'grab' and state['outs'] is not None: state['outs'][li] = o
            if m == 'rec' and state['reco'] is not None: state['reco'][li] = o[:, P].detach().float().clone()
            if m in ('mean', 'src') and state['proj'] is not None and state['proj'][li] is not None:
                V = state['proj'][li]; d = (state['muo'][li] if m == 'mean' else state['srco'][li][state['sl']]) - o[:, P].float()
                o = o.clone(); o[:, P] = o[:, P] + ((d @ V) @ V.T).to(o.dtype); return o
            return None
        return pre, post

    hs = [h for i in range(L) for h in (downs[i].register_forward_pre_hook(mk(i)[0]), downs[i].register_forward_hook(mk(i)[1]))]

    def gap(x, g, b):
        lg = model.lm_head(model.model(x).last_hidden_state[:, -1]).float().log_softmax(-1)   # the logits at the last position
        return (lg.gather(1, g[:, None]) - lg.gather(1, b[:, None])).squeeze(1)

    def record(x):
        """The neurons, and with DIRS what the MLPs write, at the position for every prompt of x: ({layer: n x FF}, [n x D])."""
        state['mode'] = 'rec'; recs, recos = [], []
        for sl in parts(len(x)) if CHUNK else [slice(None)]:
            state['rec'] = {}; state['reco'] = {} if DIRS else None; model(x[sl]); recs.append(state['rec']); recos.append(state['reco'])
        state['reco'] = None
        return {l: torch.cat([r[l] for r in recs]) for l in range(L)}, [torch.cat([r[l] for r in recos]) for l in range(L)] if DIRS else None

    for task in TASKS:
        for tseed in TSEEDS:
            if all(done(res, f'{task}/t{tseed}/{p}') for p in POSNS): continue
            stream = draws(task, random.Random(tseed), one, sva_nouns)

            def valid(c, x, good, bad):
                """The token lists of a draw, or None: one token differs, and each answer is one token after the prompt."""
                eb, es, gv, bv = enc(c), enc(x), enc(c + good), enc(c + bad)
                if len(eb) != len(es) or sum(p != q for p, q in zip(eb, es)) != 1: return None
                if len(gv) != len(eb) + 1 or len(bv) != len(eb) + 1 or gv[:-1] != eb or bv[:-1] != eb or gv[-1] == bv[-1]: return None
                return eb, es, gv[-1], bv[-1]

            shape = lambda eb, es: (len(eb), [p != q for p, q in zip(eb, es)].index(True))
            probe, seen, tries = draws(task, random.Random(tseed), one, sva_nouns), [], 0   # a second stream: the first is not consumed
            while len(seen) < 256 and tries < 100000:
                v = valid(*next(probe)); tries += 1
                if v: seen.append(shape(v[0], v[1]))
            if len(seen) < 256: print(json.dumps({'spec': spec, 'task': task, 'tseed': tseed, 'skipped': 'too few valid prompts'}), flush=True); continue
            SHAPE = max(set(seen), key=seen.count)

            def make(n):
                B, S, G, Bd = [], [], [], []
                while len(B) < n:
                    v = valid(*next(stream))
                    if not v or shape(v[0], v[1]) != SHAPE: continue
                    B.append(v[0]); S.append(v[1]); G.append(v[2]); Bd.append(v[3])
                f = lambda z: torch.tensor(z, device=dev)
                return f(B), f(S), f(G), f(Bd)

            TR, EV = make(NTR), make(NEV)
            SRC = [i for i, (p, q) in enumerate(zip(TR[0][0].tolist(), TR[1][0].tolist())) if p != q][0]
            assert all((T[0] != T[1]).nonzero()[:, 1].eq(SRC).all() for T in (TR, EV))
            for posn in POSNS:
                key = f'{task}/t{tseed}/{posn}'
                if done(res, key): continue
                P = state['pos'] = SRC if posn == 'src' else TR[0].shape[1] - 1
                bx, sx, g, bd = TR; n = len(bx)
                if not CHUNK and not MEAS:
                    state['mode'] = 'rec'; state['rec'] = {}
                    with torch.no_grad(): model(torch.cat([bx, sx]))
                    mu = {l: state['rec'][l].mean(0) for l in range(L)}; state['mu'] = mu
                    state['mode'] = 'grab'; state['acts'] = {}
                    grads = torch.autograd.grad(gap(bx, g, bd).mean(), [state['acts'][l] for l in range(L)])
                    sc = torch.cat([((state['acts'][l][:, P].float() - mu[l]) * grads[l][:, P].float()).mean(0) for l in range(L)]).detach()
                    del grads
                else:                                           # the same means and the same scores up to a constant factor, a few prompts at a time
                    with torch.no_grad(): acts, outs = record(torch.cat([bx, sx]))
                    mu = {l: sum(acts[l][sl].sum(0) for sl in (parts(2 * n) if CHUNK else [slice(None)])) / (2 * n) for l in range(L)}
                    state['mu'] = mu; sc = torch.zeros(L * FF, device=dev); del acts
                    if DIRS:   # the directions of each layer: the right singular vectors of clean minus corrupted, as columns
                        state['muo'] = [o.mean(0) for o in outs]; V, sv1 = [], []
                        for o in outs:
                            _, s, vh = torch.linalg.svd(o[:n] - o[n:] if dev == 'cuda' else (o[:n] - o[n:]).cpu(), full_matrices=True)   # MPS has no SVD
                            V.append(vh.T.contiguous().to(dev)); sv1.append((s[0] ** 2 / (s ** 2).sum()).item())
                        dsc = torch.zeros(L, D, device=dev); del outs
                    for sl in parts(n) if CHUNK else [slice(None)]:
                        state['mode'] = 'grab'; state['acts'] = {}; state['outs'] = {} if DIRS else None
                        grads = torch.autograd.grad(gap(bx[sl], g[sl], bd[sl]).sum(), [state['acts'][l] for l in range(L)] + ([state['outs'][l] for l in range(L)] if DIRS else []))
                        sc += torch.cat([((state['acts'][l][:, P].float() - mu[l]) * grads[l][:, P].float()).sum(0) for l in range(L)]).detach()
                        for l in range(L) if DIRS else []:      # the same attribution, in the coordinates of the directions
                            dsc[l] += (((state['outs'][l][:, P].detach().float() - state['muo'][l]) @ V[l]) * (grads[L + l][:, P].float() @ V[l])).sum(0)
                        del grads; state['acts'] = state['outs'] = None
                rank = torch.argsort(sc, descending=True); rank_cpu = rank.cpu(); ranks = {}
                del sc; state['acts'] = state['rec'] = None
                if 'exact' in MEAS:                             # the first XN neurons, in the order of their effect one at a time on XP pairs
                    with torch.no_grad():
                        tx, tsx, tg, tb = (t[:XP] for t in TR); state['src'] = record(tsx)[0]
                        state['mode'] = None; G0, G1 = gap(tx, tg, tb).mean(), gap(tsx, tg, tb).mean(); eff = []
                        for c in rank_cpu[:XN].split(XC):
                            rows = torch.arange(len(c) * XP); lay, neu = (c // FF)[rows // XP], (c % FF)[rows // XP]   # row: its neuron; its pair is row % XP
                            state['one'] = {l: (rows[lay == l].to(dev), neu[lay == l].to(dev), (rows % XP)[lay == l].to(dev)) for l in lay.unique().tolist()}
                            x, gg, bb = tx.repeat(len(c), 1), tg.repeat(len(c)), tb.repeat(len(c))
                            state['mode'] = 'mean'; nec = (G0 - gap(x, gg, bb).view(len(c), XP).mean(1)) / G0
                            state['mode'] = 'src'; suf = (G0 - gap(x, gg, bb).view(len(c), XP).mean(1)) / (G0 - G1)
                            eff.append(torch.minimum(nec, suf).cpu())
                        state['one'] = None; ranks['exact'] = torch.cat([rank_cpu[:XN][torch.cat(eff).argsort(descending=True)], rank_cpu[XN:]])
                if 'mask' in MEAS:                              # a mask over every neuron, learned to keep both measures above MTAU with few neurons
                    gen = torch.Generator().manual_seed(tseed)
                    with torch.no_grad(): srcT = record(sx)[0]; state['mode'] = None; GbT, GsT = gap(bx, g, bd), gap(sx, g, bd)
                    theta = torch.full((L, FF), MINIT, device=dev, requires_grad=True); opt = torch.optim.Adam([theta], lr=MLR)
                    for step in range(MSTEPS):
                        idx = torch.randperm(n, generator=gen)[:MBATCH].to(dev); pr = theta.sigmoid()
                        hard = (torch.rand(L, FF, generator=gen).to(dev) < pr).float()              # a draw of the mask; gradients pass as through pr
                        state['soft'] = hard + pr - pr.detach(); state['src'] = {l: srcT[l][idx] for l in range(L)}
                        G0, G1 = GbT[idx].mean(), GsT[idx].mean()
                        state['mode'] = 'mean'; nec = (G0 - gap(bx[idx], g[idx], bd[idx]).mean()) / G0
                        state['mode'] = 'src'; suf = (G0 - gap(bx[idx], g[idx], bd[idx]).mean()) / (G0 - G1)
                        loss = pr.sum().log() + MRHO * ((MTAU - nec).clamp(min=0) + (MTAU - suf).clamp(min=0))
                        opt.zero_grad(); loss.backward(); opt.step()
                    state['soft'] = None; ranks['mask'] = theta.detach().flatten().argsort(descending=True).cpu(); nmask = int((theta > 0).sum()); del srcT, opt
                bx, sx, g, bd = EV; extra = {}
                with torch.no_grad():
                    def gaps(x):
                        """The metric of every prompt in x under the current mode, all at once or CHUNK at a time."""
                        if not CHUNK: return gap(x, g, bd)
                        vs = []
                        for sl in parts(len(x)): state['sl'] = sl; vs.append(gap(x[sl], g[sl], bd[sl]))
                        state['sl'] = slice(None); return torch.cat(vs)

                    state['mode'] = None; Gb = gaps(bx); Gs = gaps(sx)
                    acc, acc_s = (Gb > 0).float().mean().item(), (Gs < 0).float().mean().item()
                    state['src'], state['srco'] = record(sx)

                    def both():
                        state['mode'] = 'mean'; nec = ((Gb.mean() - gaps(bx).mean()) / Gb.mean()).item()
                        state['mode'] = 'src'; suf = ((Gb.mean() - gaps(bx).mean()) / (Gb.mean() - Gs.mean())).item()
                        return nec, suf

                    def curve_of(pick, ks):
                        """(necessity, sufficiency) with the first k units picked, for k in ks; with ks the powers of two, also for
                        the points 2^(i/KSTEP) inside the octave where 0.5 is first crossed."""
                        curve = {}
                        for k in ks: pick(k); curve[k] = both()
                        hit = next((e for e, k in enumerate(ks) if min(curve[k]) >= 0.5), None)
                        if hit and ks[hit] == 2 ** hit:
                            for i in range((hit - 1) * KSTEP + 1, hit * KSTEP):
                                k = int(round(2 ** (i / KSTEP)))
                                if k not in curve: pick(k); curve[k] = both()
                        return curve

                    def neurons(r):
                        def pick(k):
                            masks = torch.zeros(L, FF, dtype=torch.bool); masks[r[:k] // FF, r[:k] % FF] = True
                            state['any'], state['masks'] = masks.any(1).tolist(), masks.to(dev)      # built on the CPU: boolean indexing is slow on MPS
                        return pick

                    curve = curve_of(neurons(rank_cpu), [2 ** e for e in range(NE)])
                    for name, r in ranks.items():
                        c = curve_of(neurons(r), [2 ** e for e in range(NE)]); extra[name] = dict(k50=cross(c), curve=c)
                    if 'mask' in MEAS: neurons(ranks['mask'])(nmask); extra['mask'].update(n=nmask, at=both())
                    state['masks'] = None
                    if DIRS:
                        drank = dsc.flatten().argsort(descending=True).cpu()

                        def directions(k):                      # the first k directions, whatever their layers
                            lay, j = drank[:k] // D, drank[:k] % D
                            state['proj'] = [V[l][:, j[lay == l].to(dev)] if (lay == l).any() else None for l in range(L)]

                        def layers(k): state['proj'] = [V[l] if l in lrank[:k] else None for l in range(L)]   # everything the first k layers write

                        lrank, alone = list(range(L)), []       # layers in the order of their effect alone (attribution misranks whole layers)
                        for l in range(L): lrank = [l]; layers(1); alone.append(min(both()))
                        lrank = sorted(range(L), key=lambda l: -alone[l])
                        dc = curve_of(directions, [2 ** e for e in range((2 * L * D // 3).bit_length())]); lc = curve_of(layers, list(range(1, L + 1)))
                        state['proj'] = [V[l][:, dsc[l].argmax().item():][:, :1] for l in range(L)]; best = both()
                        extra['dirs'] = dict(d50=cross(dc), curve=dc, L50=cross(lc), lcurve=lc, one=best, full=lc[L], layers=lrank, alone=alone, sv1=sv1,
                                             top=[[int(u) // D, int(u) % D] for u in drank[:64]])
                        state['proj'] = None
                k50 = cross(curve)
                res[key] = dict(acc=acc, acc_s=acc_s, gap=Gb.mean().item(), gap_s=Gs.mean().item(), k50=k50, pos=P, n_tok=TR[0].shape[1],
                                L=L, FF=FF, curve=curve, top=rank[:TOPN].tolist(), **extra)
                show = {k: v for k, v in res[key].items() if k not in ('curve', 'top', 'dirs', 'exact', 'mask')}
                show.update({m: {k: v for k, v in extra[m].items() if k in ('k50', 'd50', 'L50', 'one', 'full', 'n', 'at')} for m in extra})
                print(json.dumps({'spec': spec, 'key': key, **show}), flush=True)
                json.dump(res_all, open(out, 'w'))
                state['src'] = state['srco'] = state['masks'] = None
                if dev == 'mps': torch.mps.empty_cache()                # or the cache grows until the machine swaps
    for h in hs: h.remove()
    del model
    (torch.cuda.empty_cache() if dev == 'cuda' else torch.mps.empty_cache())
