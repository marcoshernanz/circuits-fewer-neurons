# SVA k50 with neurons ranked by their exact single-neuron ablation effect instead of by attribution patching.
#
# sweep_k50.py ranks subject-position MLP neurons by (act - mean) * grad, a linear estimate of each neuron's effect.
# If that estimate is better at one weight decay than another, k50 would differ for a reason unrelated to circuit
# size. This script recomputes k50 on the same pairs (same TEMPLATE, TSEED, NTR, NEV) with both rankings:
#   attr   the attribution ranking, as in sweep_k50.py
#   exact  the top NCAND neurons by |attribution| re-ranked by the drop in the mean logit gap when each one alone is
#          mean-ablated at the subject position (on the first NRANK ranking pairs); then the other neurons in
#          attribution order, then the candidates whose ablation does not lower the gap
# Usage: exact_k50.py out.json ckpt_dir ...   (local checkpoint directories only)
# Environment: TEMPLATE, TSEED, NTR, NEV, KSTEP as in sweep_k50.py; NRANK (256); NCAND (4096); BATCH (16 neurons per pass)
import sys, json, math, os, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
out, specs = sys.argv[1], sys.argv[2:]
dev = 'cuda' if torch.cuda.is_available() else 'mps'
DT = torch.bfloat16 if dev == 'cuda' else torch.float16
NOUNS = [('key','keys'),('dog','dogs'),('author','authors'),('pilot','pilots'),('girl','girls'),('boy','boys'),('car','cars'),
         ('house','houses'),('friend','friends'),('student','students'),('teacher','teachers'),('doctor','doctors'),('book','books'),
         ('player','players'),('worker','workers'),('child','children'),('man','men'),('woman','women'),('officer','officers'),('farmer','farmers')]
DIST = ['table','cabinet','city','park','window','door','road','school','river','office']
PREP = ['to','near','behind','of','by']
VERBS = [('is','are'),('was','were'),('has','have')]
RCN = [('guard','guards'),('chef','chefs'),('lawyer','lawyers'),('singer','singers'),('driver','drivers'),('nurse','nurses'),
       ('judge','judges'),('manager','managers')]
RCV = ['saw','met','liked','hired','knew','helped','called','loved']
TEMPLATE = os.environ.get('TEMPLATE', 'pp'); assert TEMPLATE in ('pp', 'rc')
NTR, NEV, KSTEP = int(os.environ.get('NTR', '1024')), int(os.environ.get('NEV', '512')), int(os.environ.get('KSTEP', '4'))
NRANK, NCAND, BATCH = int(os.environ.get('NRANK', '256')), int(os.environ.get('NCAND', '4096')), int(os.environ.get('BATCH', '16'))
res_all = json.load(open(out)) if os.path.exists(out) else {}

for spec in specs:
    if spec in res_all: continue
    tok = AutoTokenizer.from_pretrained(spec)
    def enc(s):  # as in sweep_k50.py: GPT-2's <|endoftext|> is prepended as BOS
        ids = tok.encode(s)
        return ids if tok.bos_token_id is None or ids[:1] == [tok.bos_token_id] else [tok.bos_token_id] + ids
    def single(a, b):
        a, b = enc(a), enc(b)
        return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
    nouns = [n for n in NOUNS if single('The %s to the table' % n[0], 'The %s to the table' % n[1])]
    rng = random.Random(int(os.environ.get('TSEED', '0')))
    def make(n):  # identical to sweep_k50.py, so the same environment gives the same pairs
        B, S, G, Bd = [], [], [], []
        while len(B) < n:
            if TEMPLATE == 'pp':
                ns = rng.choice(nouns); d = rng.choice(DIST); p = rng.choice(PREP); v = rng.choice(VERBS); num = rng.randint(0, 1)
                sb = 'The %s %s the %s' % (ns[num], p, d); ss = 'The %s %s the %s' % (ns[1 - num], p, d)
            else:
                ns = rng.choice(nouns); rn = rng.choice(RCN)[rng.randint(0, 1)]; rv = rng.choice(RCV)
                v = rng.choice(VERBS); num = rng.randint(0, 1)
                sb = 'The %s that the %s %s' % (ns[num], rn, rv); ss = 'The %s that the %s %s' % (ns[1 - num], rn, rv)
            eb, es = enc(sb), enc(ss)
            gv, bv = enc(sb + ' ' + v[num]), enc(sb + ' ' + v[1 - num])
            if len(eb) != len(es) or len(gv) != len(eb) + 1 or len(bv) != len(eb) + 1: continue
            if B and len(eb) != len(B[0]): continue
            B.append(eb); S.append(es); G.append(gv[-1]); Bd.append(bv[-1])
        f = lambda z: torch.tensor(z, device=dev)
        return f(B), f(S), f(G), f(Bd)
    TR = make(NTR); EV = make(NEV)
    SUBJ = [i for i, (x, y) in enumerate(zip(TR[0][0].tolist(), TR[1][0].tolist())) if x != y][0]
    model = AutoModelForCausalLM.from_pretrained(spec, torch_dtype=DT).to(dev).eval()
    layers = model.model.layers; downs = [l.mlp.down_proj for l in layers]
    L = len(layers); FF = model.config.intermediate_size
    state = {'mode': None}
    def mk(li):
        def hook(mod, args):
            h = args[0]; m = state['mode']
            if m == 'grab':
                h = h.detach().requires_grad_(True); state['acts'][li] = h; return (h,)
            if m == 'rec': state['rec'][li] = h[:, SUBJ].detach().float().clone(); return None
            if m in ('mean', 'src'):
                msk = state['masks'][li]
                if msk.any():
                    h = h.clone(); h[:, SUBJ, msk] = (state['mu'][li][msk] if m == 'mean' else state['src'][li][:, msk]).to(h.dtype)
                    return (h,)
            if m == 'single' and li in state['single']:  # replica j ablates its own neuron only
                rows, feats = state['single'][li]
                h = h.clone(); h[rows, SUBJ, feats] = state['mu'][li][feats].to(h.dtype); return (h,)
            return None
        return hook
    hs = [downs[i].register_forward_pre_hook(mk(i)) for i in range(L)]
    def gap(x, g, b):  # logit-gap at the last position, computing the unembedding only there
        lg = model.lm_head(model.model(x).last_hidden_state[:, -1]).float().log_softmax(-1)
        return (lg.gather(1, g[:, None]) - lg.gather(1, b[:, None])).squeeze(1)

    # attribution ranking, exactly as in sweep_k50.py
    bx, sx, g, bd = TR
    state['mode'] = 'rec'; state['rec'] = {}
    with torch.no_grad(): model(torch.cat([bx, sx]))
    mu = {l: state['rec'][l].mean(0) for l in range(L)}; state['mu'] = mu
    state['mode'] = 'grab'; state['acts'] = {}
    gm = gap(bx, g, bd).mean()
    grads = torch.autograd.grad(gm, [state['acts'][l] for l in range(L)])
    sc = torch.cat([((state['acts'][l][:, SUBJ].float() - mu[l]) * grads[l][:, SUBJ].float()).mean(0) for l in range(L)]).detach()
    rank_attr = torch.argsort(sc, descending=True)

    # exact single-neuron ablation effects for the top NCAND neurons by |attribution|
    cand = torch.argsort(sc.abs(), descending=True)[:NCAND] if NCAND else torch.arange(L * FF, device=dev)
    xr, gr, br = bx[:NRANK], g[:NRANK], bd[:NRANK]; N = len(xr)
    eff = torch.empty(len(cand), device=dev)
    with torch.no_grad():
        state['mode'] = None; base = gap(xr, gr, br).mean()
        state['mode'] = 'single'
        for i in range(0, len(cand), BATCH):
            c = cand[i:i + BATCH]; B = len(c); state['single'] = {}
            for l in range(L):
                js = ((c // FF) == l).nonzero().flatten()
                if len(js):
                    rows = (js[:, None] * N + torch.arange(N, device=dev)[None]).flatten()
                    state['single'][l] = (rows, (c[js] % FF).repeat_interleave(N))
            gp = gap(xr.repeat(B, 1), gr.repeat(B), br.repeat(B)).view(B, N).mean(1)
            eff[i:i + B] = base - gp
    srt = torch.argsort(eff, descending=True); order, es = cand[srt], eff[srt]
    rest = rank_attr[~torch.isin(rank_attr, order)]
    rank_exact = torch.cat([order[es > 0], rest, order[es <= 0]])  # candidates that hurt the gap go last

    def k50_curve(rank):
        bx, sx, g, bd = EV
        with torch.no_grad():
            state['mode'] = None; Gb = gap(bx, g, bd); Gs = gap(sx, g, bd)
            state['mode'] = 'rec'; state['rec'] = {}; model(sx); state['src'] = state['rec']
            curve = {}; crossed = False
            for k in sorted({int(round(2 ** (i / KSTEP))) for i in range(0, 14 * KSTEP + 1)}):
                if crossed and k & (k - 1): continue
                masks = [torch.zeros(FF, dtype=torch.bool, device=dev) for _ in range(L)]
                r = rank[:k]
                for l in range(L): masks[l][r[(r // FF) == l] % FF] = True
                state['masks'] = masks
                state['mode'] = 'mean'; nec = ((Gb.mean() - gap(bx, g, bd).mean()) / Gb.mean()).item()
                state['mode'] = 'src'; suf = ((Gb.mean() - gap(bx, g, bd).mean()) / (Gb.mean() - Gs.mean())).item()
                curve[k] = (nec, suf); crossed = crossed or min(nec, suf) >= 0.5
        k50 = float('nan'); prev = None
        for k in sorted(curve):
            v = min(curve[k])
            if v >= 0.5:
                if prev is None: k50 = float(k)
                else:
                    k0, v0 = prev; t = (0.5 - v0) / (v - v0 + 1e-9); k50 = 2 ** (math.log2(k0) + t * (math.log2(k) - math.log2(k0)))
                break
            prev = (k, v)
        return k50, curve, Gb.mean().item()

    k_attr, c_attr, gb = k50_curve(rank_attr)
    k_exact, c_exact, _ = k50_curve(rank_exact)
    top = lambda r, k: set(r[:k].tolist())
    res_all[spec] = dict(k50_attr=k_attr, k50_exact=k_exact, gap=gb, curve_attr=c_attr, curve_exact=c_exact,
                         overlap64=len(top(rank_attr, 64) & top(rank_exact, 64)) / 64,
                         eff_top=eff.sort(descending=True).values[:256].tolist(), base=base.item(), ncand=len(cand), nrank=N)
    print(json.dumps({'spec': spec, 'k50_attr': k_attr, 'k50_exact': k_exact, 'overlap64': res_all[spec]['overlap64']}), flush=True)
    json.dump(res_all, open(out, 'w'))
    for h in hs: h.remove()
    del model
    (torch.cuda.empty_cache() if dev == 'cuda' else torch.mps.empty_cache())
