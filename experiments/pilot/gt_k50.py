# Greater-than (Hanna et al. 2023) final-position MLP-neuron k50 for local or HF checkpoints, in the same style as
# pilots/public-sweeps/sweep_k50.py.
#
# Prompt: "The {noun} lasted from the year {CC}{YY} to the year {CC}"; the model should put probability on two-digit
# tokens greater than YY. Corrupted prompt: the same with YY = 01 (so almost every completion is "greater").
# Metric per prompt: p(> YY) - p(< YY), with probabilities renormalized over the 100 two-digit tokens 00..99.
# Units: MLP neurons (down_proj inputs) at the final position. Attribution: (act - mean) * grad of the clean metric.
# k50: smallest k (on a 2^(i/2) grid, log-interpolated) with min(necessity, sufficiency) >= 0.5, where necessity
# is the share of the clean-minus-corrupt effect lost under mean ablation and sufficiency the share moved by patching
# the units in from the corrupted run.
# Usage: gt_k50.py out.json checkpoint ...   (env TSEED resamples prompts, TOPN saves the top-N ranking)
import sys, json, math, os, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
out, specs = sys.argv[1], sys.argv[2:]
dev = 'cuda' if torch.cuda.is_available() else 'mps'
DT = torch.bfloat16 if dev == 'cuda' else torch.float16
NOUNS = ['war', 'deal', 'trip', 'strike', 'project', 'journey', 'dispute', 'siege', 'reign', 'famine', 'drought',
         'campaign', 'expedition', 'occupation', 'contract', 'conflict', 'revolt', 'voyage', 'blockade', 'treaty']
res_all = json.load(open(out)) if os.path.exists(out) else {}
for spec in specs:
    if spec in res_all: continue
    tok = AutoTokenizer.from_pretrained(spec)
    yy_ids = [tok.encode('%02d' % i)[0] for i in range(100)]
    assert all(len(tok.encode('%02d' % i)) == 1 for i in range(100))
    rng = random.Random(int(os.environ.get('TSEED', '0')))
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []

    def make(n):
        C, X, Y = [], [], []
        while len(C) < n:
            noun, cc, y = rng.choice(NOUNS), rng.choice(['11', '12', '13', '14', '15', '16', '17', '18', '19']), rng.randint(2, 98)
            c = bos + tok.encode('The %s lasted from the year %s%02d to the year %s' % (noun, cc, y, cc))
            x = bos + tok.encode('The %s lasted from the year %s01 to the year %s' % (noun, cc, cc))
            # the start year must split as [' CC', 'YY'] and the prompt must end on ' CC', so YY is one comparable token
            if tok.encode(' %s%02d' % (cc, y)) != tok.encode(' ' + cc) + [yy_ids[y]] or c[-1] != tok.encode(' ' + cc)[0]: continue
            if tok.encode(' %s01' % cc) != tok.encode(' ' + cc) + [yy_ids[1]]: continue
            if len(c) != len(x) or sum(a != b for a, b in zip(c, x)) != 1: continue
            if C and len(c) != len(C[0]): continue
            C.append(c); X.append(x); Y.append(y)
        f = lambda z: torch.tensor(z, device=dev)
        return f(C), f(X), f(Y)

    TR, EV = make(400), make(192)
    model = AutoModelForCausalLM.from_pretrained(spec, dtype=DT).to(dev).eval()
    if hasattr(model, 'gpt_neox'): downs = [l.mlp.dense_4h_to_h for l in model.gpt_neox.layers]
    else: downs = [l.mlp.down_proj for l in model.model.layers]
    L, FF = len(downs), model.config.intermediate_size
    YY = torch.tensor(yy_ids, device=dev); gt_mask = None
    state = {'mode': None}

    def mk(li):
        def hook(mod, args):
            h = args[0]; m = state['mode']
            if m == 'grab':
                h = h.detach().requires_grad_(True); state['acts'][li] = h; return (h,)
            if m == 'rec': state['rec'][li] = h[:, -1].detach().float().clone(); return None
            if m in ('mean', 'src'):
                msk = state['masks'][li]
                if msk.any():
                    h = h.clone(); h[:, -1, msk] = (state['mu'][li][msk] if m == 'mean' else state['src'][li][:, msk]).to(h.dtype)
                    return (h,)
            return None
        return hook

    hs = [downs[i].register_forward_pre_hook(mk(i)) for i in range(L)]

    def metric(x, y):  # p(> y) - p(< y), renormalized over the two-digit tokens
        p = model(x).logits[:, -1].float()[:, YY].softmax(-1)
        idx = torch.arange(100, device=dev)[None]
        return (p * (idx > y[:, None])).sum(1) - (p * (idx < y[:, None])).sum(1)

    cx, xx, y = TR
    state['mode'] = 'rec'; state['rec'] = {}
    with torch.no_grad(): model(torch.cat([cx, xx]))
    mu = {l: state['rec'][l].mean(0) for l in range(L)}; state['mu'] = mu
    state['mode'] = 'grab'; state['acts'] = {}
    grads = torch.autograd.grad(metric(cx, y).mean(), [state['acts'][l] for l in range(L)])
    sc = torch.cat([((state['acts'][l][:, -1].float() - mu[l]) * grads[l][:, -1].float()).mean(0) for l in range(L)]).detach()
    rank = torch.argsort(sc, descending=True)
    cx, xx, y = EV
    with torch.no_grad():
        state['mode'] = None; Mc = metric(cx, y).mean().item(); Mx = metric(xx, y).mean().item()
        state['mode'] = 'rec'; state['rec'] = {}; model(xx); state['src'] = state['rec']
        curve = {}
        for e in range(0, 30):
            k = int(round(2 ** (e / 2)))
            if k > L * FF: break
            if k in curve: continue
            masks = [torch.zeros(FF, dtype=torch.bool, device=dev) for _ in range(L)]
            r = rank[:k]
            for l in range(L): masks[l][r[(r // FF) == l] % FF] = True
            state['masks'] = masks
            state['mode'] = 'mean'; nec = (Mc - metric(cx, y).mean().item()) / (Mc - Mx)
            state['mode'] = 'src'; suf = (Mc - metric(cx, y).mean().item()) / (Mc - Mx)
            curve[k] = (nec, suf)
    k50, prev = float('nan'), None
    for k in sorted(curve):
        v = min(curve[k])
        if v >= 0.5:
            if prev is None: k50 = float(k)
            else:
                k0, v0 = prev; t = (0.5 - v0) / (v - v0 + 1e-9); k50 = 2 ** (math.log2(k0) + t * (math.log2(k) - math.log2(k0)))
            break
        prev = (k, v)
    pos = sc.clamp(min=0); pr = (pos.sum() ** 2 / (pos ** 2).sum()).item()
    res_all[spec] = dict(metric_clean=Mc, metric_corrupt=Mx, k50=k50, pr=pr, L=L, FF=FF, curve=curve,
                         top=rank[:int(os.environ.get('TOPN', '0'))].tolist())
    print(json.dumps({'spec': spec, **{k: v for k, v in res_all[spec].items() if k not in ('curve', 'top')}}), flush=True)
    json.dump(res_all, open(out, 'w'))
    for h in hs: h.remove()
    del model
