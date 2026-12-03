# Head-level circuit size (k50) for IOI and induction, per HF checkpoint.
# k50 = smallest k of top-attributed attention heads with min(necessity, sufficiency) >= 50%, interpolated in log k.
#   necessity: mean-ablate the top-k heads (o_proj input slices, all positions) -> share of the effect lost
#   sufficiency: patch the top-k heads from the corrupted run into the clean run -> share of the effect moved
# Attribution: sum over positions and head dims of (act - mean) * grad of the clean metric, batch mean (as sweep_k50.py).
# IOI:  "When A and B went to the P, B gave a O to" -> A vs B logit diff; corrupted: second B -> A. Effect = Gb - Gs.
# Induction: [bos] X X (X = 16 random tokens) -> mean log p of the second copy (tokens 2..16); corrupted: first X -> Y.
# Usage: heads_k50.py out.json cache_dir repo ...   (each checkpoint is downloaded, scored, deleted)
import sys, json, math, os, shutil, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download

out, cache, specs = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3:]
dev = 'cuda' if torch.cuda.is_available() else 'mps'
DT = torch.bfloat16 if dev == 'cuda' else torch.float16
NAMES = ['Mary', 'John', 'Tom', 'James', 'Anna', 'Paul', 'Sarah', 'David', 'Mike', 'Emma', 'Kate', 'Mark', 'Lisa', 'Peter',
         'Laura', 'Alice', 'Bob', 'Jack', 'Sam', 'Ben', 'Dan', 'Linda', 'Susan', 'Robert', 'Steve', 'Tim', 'Chris', 'George']
PLACES = ['store', 'park', 'school', 'office', 'house', 'garden', 'station', 'restaurant', 'hospital', 'church', 'beach', 'market']
OBJS = ['drink', 'book', 'ring', 'gift', 'letter', 'ball', 'key', 'bag', 'flower', 'hat', 'pen', 'card']
N_TR, N_EV = int(os.environ.get('NTR', 256)), int(os.environ.get('NEV', 128))
R = 16
res_all = json.load(open(out)) if os.path.exists(out) else {}


def kgrid(n):
    ks, k = [], 1
    while k < n:
        ks.append(k); k = max(k + 1, int(round(k * 1.5)))
    return ks + [n]


for spec in specs:
    if spec in res_all: continue
    repo, rev = (spec.split('@') + ['main'])[:2]
    KEEP = os.environ.get('KEEP') == '1'
    ck = cache if KEEP else os.path.join(cache, 'tmp')
    if not KEEP: shutil.rmtree(ck, ignore_errors=True)
    path = spec if os.path.isdir(spec) else snapshot_download(repo, revision=rev, cache_dir=ck, allow_patterns=['*.json', '*.safetensors', 'tokenizer.model'])
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=DT).to(dev).eval()
    layers = model.model.layers; L = len(layers)
    H = model.config.num_attention_heads; dh = getattr(model.config, 'head_dim', None) or model.config.hidden_size // H
    rng = random.Random(int(os.environ.get('TSEED', '0')))
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    enc = lambda s: bos + tok.encode(s, add_special_tokens=False)
    t = lambda z: torch.tensor(z, device=dev)

    def ioi(n):
        one = lambda w: len(tok.encode(' ' + w, add_special_tokens=False)) == 1
        names = [w for w in NAMES if one(w)]; places = [w for w in PLACES if one(w)]; objs = [w for w in OBJS if one(w)]
        B, S, A, Bn = [], [], [], []
        while len(B) < n:
            a, b = rng.sample(names, 2); p = rng.choice(places); o = rng.choice(objs)
            if rng.random() < 0.5: first = (a, b)
            else: first = (b, a)
            cl = 'When %s and %s went to the %s, %s gave a %s to' % (first[0], first[1], p, b, o)
            co = 'When %s and %s went to the %s, %s gave a %s to' % (first[0], first[1], p, a, o)
            ec, eo = enc(cl), enc(co)
            if len(ec) != len(eo) or (B and len(ec) != len(B[0])): continue
            B.append(ec); S.append(eo); A.append(tok.encode(' ' + a, add_special_tokens=False)[0]); Bn.append(tok.encode(' ' + b, add_special_tokens=False)[0])
        return t(B), t(S), t(A), t(Bn), len(names)

    def induction(n):
        lo, hi = 1000, min(tok.vocab_size, 30000)
        B, S = [], []
        for _ in range(n):
            x = [rng.randrange(lo, hi) for _ in range(R)]; y = [rng.randrange(lo, hi) for _ in range(R)]
            B.append(bos + x + x); S.append(bos + y + x)
        return t(B), t(S)

    state = {'mode': None}

    def mk(li):
        def hook(mod, args):
            h = args[0]; m = state['mode']
            if m == 'grab':
                h = h.detach().requires_grad_(True); state['acts'][li] = h; return (h,)
            if m == 'rec': state['rec'][li] = h.detach().float().clone(); return None
            if m in ('mean', 'src'):
                msk = state['masks'][li]
                if msk.any():
                    hh = h.clone().view(h.shape[0], h.shape[1], H, dh)
                    srcv = state['mu'][li] if m == 'mean' else state['src'][li]
                    srcv = srcv.view(-1, h.shape[1], H, dh)
                    hh[:, :, msk] = srcv[:, :, msk].to(h.dtype).expand(h.shape[0], -1, -1, -1) if m == 'mean' else srcv[:, :, msk].to(h.dtype)
                    return (hh.view_as(h),)
            return None
        return hook

    hs = [layers[i].self_attn.o_proj.register_forward_pre_hook(mk(i)) for i in range(L)]
    res = {'L': L, 'H': H}
    for task in ('ioi', 'induction'):
        if task == 'ioi':
            *TR, nn_ = ioi(N_TR); *EV, _ = ioi(N_EV)
            def metric(x, d):
                lg = model(x).logits[:, -1].float().log_softmax(-1)
                return (lg.gather(1, d[2][:, None]) - lg.gather(1, d[3][:, None])).squeeze(1)
        else:
            TR = list(induction(N_TR)); EV = list(induction(N_EV)); nn_ = None
            def metric(x, d):
                lg = model(x).logits[:, -R:-1].float().log_softmax(-1)
                return lg.gather(2, x[:, -R + 1:, None]).squeeze(2).mean(1)
        bx, sx = TR[0], TR[1]
        state['mode'] = 'rec'; state['rec'] = {}
        with torch.no_grad(): model(torch.cat([bx, sx]))
        mu = {l: state['rec'][l].mean(0, keepdim=True) for l in range(L)}; state['mu'] = mu
        state['mode'] = 'grab'; state['acts'] = {}
        gm = metric(bx, TR).mean()
        grads = torch.autograd.grad(gm, [state['acts'][l] for l in range(L)])
        sc = torch.cat([((state['acts'][l].float() - mu[l]) * grads[l].float()).view(bx.shape[0], bx.shape[1], H, dh).sum((1, 3)).mean(0) for l in range(L)]).detach()
        state['acts'] = {}
        rank = torch.argsort(sc, descending=True)
        bx, sx = EV[0], EV[1]
        with torch.no_grad():
            state['mode'] = None; Gb = metric(bx, EV); Gs = metric(sx, EV)
            eff = (Gb.mean() - Gs.mean()).item()
            if task == 'ioi': acc = (Gb > 0).float().mean().item()
            else: acc = (model(bx).logits[:, -R:-1].argmax(-1) == bx[:, -R + 1:]).float().mean().item()
            state['mode'] = 'rec'; state['rec'] = {}; model(sx); state['src'] = state['rec']
            curve = {}
            for k in kgrid(L * H):
                masks = [torch.zeros(H, dtype=torch.bool, device=dev) for _ in range(L)]
                r = rank[:k]
                for l in range(L):
                    masks[l][r[(r // H) == l] % H] = True
                state['masks'] = masks
                state['mode'] = 'mean'; nec = ((Gb.mean() - metric(bx, EV).mean()) / (Gb.mean() - Gs.mean())).item()
                state['mode'] = 'src'; suf = ((Gb.mean() - metric(bx, EV).mean()) / (Gb.mean() - Gs.mean())).item()
                curve[k] = (nec, suf)
                if min(nec, suf) >= 0.9: break
            state['src'] = None
        k50 = float('nan'); prev = None
        for k in sorted(curve):
            v = min(curve[k])
            if v >= 0.5:
                if prev is None: k50 = float(k)
                else:
                    k0, v0 = prev; tt = (0.5 - v0) / (v - v0 + 1e-9); k50 = 2 ** (math.log2(k0) + tt * (math.log2(k) - math.log2(k0)))
                break
            prev = (k, v)
        pos = sc.clamp(min=0); pr = (pos.sum() ** 2 / (pos ** 2).sum()).item()
        srt = pos.sort(descending=True).values
        res[task] = dict(acc=acc, gb=Gb.mean().item(), gs=Gs.mean().item(), effect=eff, k50=k50, pr=pr,
                         share={k: (srt[:k].sum() / srt.sum()).item() for k in [1, 4, 16]}, n_names=nn_, curve=curve)
    res_all[spec] = res
    print(json.dumps({'spec': spec, **{tk: {k: v for k, v in res[tk].items() if k != 'curve'} for tk in ('ioi', 'induction')}}), flush=True)
    json.dump(res_all, open(out, 'w'))
    for h in hs: h.remove()
    del model
    if dev == 'mps': torch.mps.empty_cache()
    else: torch.cuda.empty_cache()
    if not KEEP: shutil.rmtree(ck, ignore_errors=True)
