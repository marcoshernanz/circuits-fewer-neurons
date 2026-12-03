# SVA subject-position MLP-neuron k50 (min(nec,suff) >= 50%) for a list of HF checkpoints or local directories.
# Usage: sweep_k50.py out.json cache_dir repo[@revision]|dir ...   (hub checkpoints are downloaded, scored, deleted)
# Environment (defaults reproduce the public-sweep and pilot scoring):
#   TEMPLATE  pp: "The key(s) to the cabinet is/are" (prepositional-phrase distractor)
#             rc: "The author(s) that the guard(s) saw is/are" (object relative clause; its noun is an attractor)
#   TSEED     template sampling seed (0)
#   NTR, NEV  pairs used to rank the neurons (400) and to measure necessity and sufficiency (192)
#   KSTEP     k grid 2^(i/KSTEP) up to the first k with min(nec, suf) >= 0.5, powers of two after it (1)
#   TOPN      save the top-N neuron ranking (0)
import sys, json, math, os, shutil, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download
out, cache, specs = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3:]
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
NTR, NEV, KSTEP = int(os.environ.get('NTR', '400')), int(os.environ.get('NEV', '192')), int(os.environ.get('KSTEP', '1'))
res_all = json.load(open(out)) if os.path.exists(out) else {}
for spec in specs:
    if spec in res_all: continue
    repo, rev = (spec.split('@') + ['main'])[:2]
    KEEP = os.environ.get('KEEP') == '1'
    ck = cache if KEEP else os.path.join(cache, 'tmp')
    if not KEEP: shutil.rmtree(ck, ignore_errors=True)
    path = spec if os.path.isdir(spec) else snapshot_download(repo, revision=rev, cache_dir=ck, allow_patterns=['*.json', '*.safetensors', 'tokenizer.model'])
    if not any(f.endswith(('.safetensors', '.bin')) for f in os.listdir(path)):  # older repos ship only pytorch_model.bin
        path = snapshot_download(repo, revision=rev, cache_dir=ck, allow_patterns=['*.json', 'pytorch_model*.bin', 'tokenizer.model'])
    tok = AutoTokenizer.from_pretrained(path)
    def enc(s):
        ids = tok.encode(s)
        return ids if tok.bos_token_id is None or ids[:1] == [tok.bos_token_id] else [tok.bos_token_id] + ids
    def single(sent_sg, sent_pl):
        a, b = enc(sent_sg), enc(sent_pl)
        return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
    nouns = [n for n in NOUNS if single('The %s to the table' % n[0], 'The %s to the table' % n[1])]
    rng = random.Random(int(os.environ.get("TSEED", "0")))
    def make(n):
        B, S, G, Bd = [], [], [], []
        while len(B) < n:
            if TEMPLATE == 'pp':  # draw order kept from the original scorer, so TSEED reproduces earlier templates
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
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=DT).to(dev).eval()
    if hasattr(model, 'gpt_neox'): layers = model.gpt_neox.layers; downs = [l.mlp.dense_4h_to_h for l in layers]
    else: layers = model.model.layers; downs = [l.mlp.down_proj for l in layers]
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
            return None
        return hook
    hs = [downs[i].register_forward_pre_hook(mk(i)) for i in range(L)]
    def gap(x, g, b):
        lg = model(x).logits[:, -1].float().log_softmax(-1)
        return (lg.gather(1, g[:, None]) - lg.gather(1, b[:, None])).squeeze(1)
    bx, sx, g, bd = TR
    state['mode'] = 'rec'; state['rec'] = {}
    with torch.no_grad(): model(torch.cat([bx, sx]))
    mu = {l: state['rec'][l].mean(0) for l in range(L)}; state['mu'] = mu
    state['mode'] = 'grab'; state['acts'] = {}
    gm = gap(bx, g, bd).mean()
    grads = torch.autograd.grad(gm, [state['acts'][l] for l in range(L)])
    sc = torch.cat([((state['acts'][l][:, SUBJ].float() - mu[l]) * grads[l][:, SUBJ].float()).mean(0) for l in range(L)]).detach()
    rank = torch.argsort(sc, descending=True)
    bx, sx, g, bd = EV
    with torch.no_grad():
        state['mode'] = None; Gb = gap(bx, g, bd); Gs = gap(sx, g, bd)
        acc = (Gb > 0).float().mean().item()
        state['mode'] = 'rec'; state['rec'] = {}; model(sx); state['src'] = state['rec']
        curve = {}; crossed = False
        for k in sorted({int(round(2 ** (i / KSTEP))) for i in range(0, 14 * KSTEP + 1)}):
            if k > L * FF: break
            if crossed and k & (k - 1): continue
            masks = [torch.zeros(FF, dtype=torch.bool, device=dev) for _ in range(L)]
            r = rank[:k]
            for l in range(L):
                sel = r[(r // FF) == l] % FF; masks[l][sel] = True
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
    pos = sc.clamp(min=0); pr = (pos.sum() ** 2 / (pos ** 2).sum()).item()
    # concentration of the subject-position number signal: top-k share of positive attribution
    srt = pos.sort(descending=True).values; share = {k: (srt[:k].sum() / srt.sum()).item() for k in [8, 64, 512]}
    res_all[spec] = dict(acc=acc, gap=Gb.mean().item(), gap_s=Gs.mean().item(), k50=k50, pr=pr, share=share, n_nouns=len(nouns), L=L, FF=FF, curve=curve, top=rank[:int(os.environ.get('TOPN', '0'))].tolist())
    print(json.dumps({'spec': spec, **{k: v for k, v in res_all[spec].items() if k not in ('curve', 'top')}}), flush=True)
    json.dump(res_all, open(out, 'w'))
    for h in hs: h.remove()
    del model
    (torch.cuda.empty_cache() if dev == 'cuda' else torch.mps.empty_cache())
    if not KEEP: shutil.rmtree(ck, ignore_errors=True)
