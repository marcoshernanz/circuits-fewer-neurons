# Confound check for "weight decay -> smaller circuits": does generic computation shrink as much as the task circuits?
# Per checkpoint, on wikitext-103 validation windows (T=24 tokens incl. bos):
#  1. live neurons: MLP neurons (down_proj inputs) with RMS activation >= 1% of their layer's mean neuron RMS; also
#     n50_tok = per-token number of neurons carrying 50% of the MLP output mass sum_i |a_i| * ||W_down[:, i]||, averaged.
#  2. generic contrast k50, same pipeline as the task scores: corrupt the token at position J=T-8 with a random token;
#     metric = log p(true last token) at the last position; effect = Gb - Gs; units = MLP neurons at position J
#     (as SVA) and attention heads at all positions (as IOI/induction); k50 = smallest top-attributed k with
#     min(necessity, sufficiency) >= 50%, interpolated in log k.
# Rule fixed in advance (written before any run, 2026-11-06): per sweep, shrink R = median over lambda <= 0.1 of a measure
# divided by its value at lambda = 1. Circuit-specific if geomean over the 7 sweeps of R_sva / R_generic_neuron >= 2 and
# the ratio is > 1 in >= 6/7 sweeps; generic (dies) if that geomean <= 1.25; in between = partly generic. Same for
# induction vs generic heads, and SVA vs live-neuron count.
# Usage: confound.py out.json cache_dir repo ...
import sys, json, math, os, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download
from datasets import load_dataset

out, cache, specs = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3:]
dev = 'cuda' if torch.cuda.is_available() else 'mps'; DT = torch.bfloat16 if dev == 'cuda' else torch.float16
T, J, N_TR, N_EV = 24, 16, 512, 256
res_all = json.load(open(out)) if os.path.exists(out) else {}
text = '\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='validation')['text'])


def kgrid(n, f):
    ks, k = [], 1
    while k < n:
        ks.append(k); k = max(k + 1, int(round(k * f)))
    return ks + [n]


def k50_of(curve):
    prev = None
    for k in sorted(curve):
        v = min(curve[k])
        if v >= 0.5:
            if prev is None: return float(k)
            k0, v0 = prev; t = (0.5 - v0) / (v - v0 + 1e-9)
            return 2 ** (math.log2(k0) + t * (math.log2(k) - math.log2(k0)))
        prev = (k, v)
    return float('nan')


for spec in specs:
    if spec in res_all: continue
    path = spec if os.path.isdir(spec) else snapshot_download(spec, cache_dir=cache, allow_patterns=['*.json', '*.safetensors', 'tokenizer.model'])
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=DT).to(dev).eval()
    layers = model.model.layers; L = len(layers); FF = model.config.intermediate_size
    H = model.config.num_attention_heads; dh = getattr(model.config, 'head_dim', None) or model.config.hidden_size // H
    ids = tok.encode(text[:3_000_000], add_special_tokens=False)
    rng = random.Random(0)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    starts = rng.sample(range(0, len(ids) - T), N_TR + N_EV)
    W = [bos + ids[s:s + T - len(bos)] for s in starts]
    Wc = []
    for w in W:
        c = list(w); r = rng.randrange(1000, min(tok.vocab_size, 30000))
        while r == c[J]: r = rng.randrange(1000, min(tok.vocab_size, 30000))
        c[J] = r; Wc.append(c)
    tt = lambda z: torch.tensor(z, device=dev)
    TR = (tt(W[:N_TR]), tt(Wc[:N_TR])); EV = (tt(W[N_TR:]), tt(Wc[N_TR:]))

    def metric(x):
        lg = model(x[:, :-1]).logits[:, -1].float().log_softmax(-1)
        return lg.gather(1, x[:, -1:]).squeeze(1)

    res = {'L': L, 'FF': FF, 'H': H}
    # ---- 1. live neurons and per-token concentration
    acc = {}
    def rec_hook(li):
        def hook(mod, args):
            a = args[0].float(); wn = mod.weight.float().norm(dim=0)
            acc.setdefault(li, []).append(((a ** 2).sum((0, 1)), a.shape[0] * a.shape[1], (a.abs() * wn).flatten(0, 1)))
        return hook
    hs = [layers[i].mlp.down_proj.register_forward_pre_hook(rec_hook(i)) for i in range(L)]
    with torch.no_grad(): model(EV[0])
    for h in hs: h.remove()
    live = 0; contrib = []
    for li in range(L):
        ss, n, c = acc[li][0]; rms = (ss / n).sqrt(); live += int((rms >= 0.01 * rms.mean()).sum()); contrib.append(c)
    c = torch.cat(contrib, 1); srt = c.sort(1, descending=True).values; cs = srt.cumsum(1) / srt.sum(1, keepdim=True)
    res['live'] = live; res['live_frac'] = live / (L * FF); res['n50_tok'] = float((cs < 0.5).sum(1).float().mean() + 1)
    del acc, contrib, c, srt, cs

    # ---- 2. generic contrast k50, neurons at J and heads at all positions
    for unit in ('neuron', 'head'):
        st = {'mode': None}
        if unit == 'neuron':
            mods = [layers[i].mlp.down_proj for i in range(L)]; per = FF
            def sel(h): return h[:, J]
            def put(h, msk, v): h = h.clone(); h[:, J, msk] = v[..., msk].to(h.dtype); return h
        else:
            mods = [layers[i].self_attn.o_proj for i in range(L)]; per = H
            def sel(h): return h.view(h.shape[0], h.shape[1], H, dh)
            def put(h, msk, v):
                hh = h.clone().view(h.shape[0], h.shape[1], H, dh)
                hh[:, :, msk] = v[:, :, msk].to(h.dtype).expand(h.shape[0], -1, -1, -1) if v.shape[0] == 1 else v[:, :, msk].to(h.dtype)
                return hh.view_as(h)
        def mk(li):
            def hook(mod, args):
                h = args[0]; m = st['mode']
                if m == 'grab': h = h.detach().requires_grad_(True); st['acts'][li] = h; return (h,)
                if m == 'rec': st['rec'][li] = sel(h).detach().float().clone(); return None
                if m in ('mean', 'src') and st['masks'][li].any():
                    return (put(h, st['masks'][li], st['mu'][li] if m == 'mean' else st['src'][li]),)
                return None
            return hook
        hs = [mods[i].register_forward_pre_hook(mk(i)) for i in range(L)]
        bx, sx = TR
        st['mode'] = 'rec'; st['rec'] = {}
        with torch.no_grad(): model(torch.cat([bx, sx])[:, :-1])
        mu = {l: st['rec'][l].mean(0, keepdim=True) for l in range(L)}
        if unit == 'neuron': mu = {l: v[0] for l, v in mu.items()}
        st['mu'] = mu
        st['mode'] = 'grab'; st['acts'] = {}
        gm = metric(bx).mean(); grads = torch.autograd.grad(gm, [st['acts'][l] for l in range(L)])
        if unit == 'neuron':
            sc = torch.cat([((sel(st['acts'][l]).float() - mu[l]) * sel(grads[l]).float()).mean(0) for l in range(L)])
        else:
            sc = torch.cat([((sel(st['acts'][l]).float() - mu[l]) * sel(grads[l]).float()).sum((1, 3)).mean(0) for l in range(L)])
        sc = sc.detach(); st['acts'] = {}; rank = torch.argsort(sc, descending=True)
        bx, sx = EV
        with torch.no_grad():
            st['mode'] = None; Gb = metric(bx).mean(); Gs = metric(sx).mean(); eff = (Gb - Gs).item()
            st['mode'] = 'rec'; st['rec'] = {}; model(sx[:, :-1]); st['src'] = st['rec']
            curve = {}
            for k in (kgrid(L * per, 2.0) if unit == 'neuron' else kgrid(L * per, 1.5)):
                masks = [torch.zeros(per, dtype=torch.bool, device=dev) for _ in range(L)]
                r = rank[:k]
                for l in range(L): masks[l][r[(r // per) == l] % per] = True
                st['masks'] = masks
                st['mode'] = 'mean'; nec = ((Gb - metric(bx).mean()) / (Gb - Gs)).item()
                st['mode'] = 'src'; suf = ((Gb - metric(bx).mean()) / (Gb - Gs)).item()
                curve[k] = (nec, suf)
                if min(nec, suf) >= 0.9: break
        for h in hs: h.remove()
        st.clear()
        res['gen_' + unit] = dict(k50=k50_of(curve), effect=eff, gb=Gb.item(), curve=curve)
    res_all[spec] = res
    print(json.dumps({'spec': spec, 'live_frac': res['live_frac'], 'n50_tok': res['n50_tok'],
                      **{u: {k: v for k, v in res['gen_' + u].items() if k != 'curve'} for u in ('neuron', 'head')}}), flush=True)
    json.dump(res_all, open(out, 'w'))
    del model; torch.cuda.empty_cache()
