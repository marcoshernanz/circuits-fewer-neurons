# Two checks on one checkpoint, on ordinary text (the validation shard of the training data):
#   1. How concentrated are the neurons' sizes? The size of an MLP neuron is what it writes to the residual stream: the
#      standard deviation of its activation over the text times the norm of its output weights (its down_proj column).
#      Reported: the participation ratio of the squared sizes, (sum s^2)^2 / sum s^4, over all neurons and per layer, the
#      share of sum s^2 held by the largest 1% of neurons, and the loss increase when the K largest neurons are removed.
#   2. What does removing a task's circuit do to the loss on ordinary text? The circuit is the first ceil(k50) neurons of
#      the task's ranking (template seed 0; at most the stored length of the ranking). Removing a neuron: its activation is
#      set to its mean over the text, at every position. Controls: random neurons, the same number in each layer (RAND
#      draws), and neurons of the same size (for each circuit neuron, the unused neuron of its layer nearest in size rank).
#      Also where the circuit's neurons stand in size: the median percentile within their layer (pct), the share of them
#      among the largest 1% of all neurons (in_top1) and of their own layer (in_top1l), and the median of their size over
#      the median size of their layer (rel).
# Usage: checks.py out.json checkpoint circuits.json [sizes.npz]
#   circuits.json: {name: {"k50": float, "top": [flat neuron index l * FF + n, ...]}}
#   out.json[checkpoint] = {loss, n_tok, pr, pr_rms, pr_layer, top1, big: {K: [d, d_rand]}, tasks: {name: {...}}};
#   every d is a loss increase in nats per token. sizes.npz keeps the mean, the root mean square and the output norm of
#   every neuron.
# Environment: VAL (the validation shard of kjj0/finewebedu10B-gpt2, as experiments/pilot/setup.sh downloads it), NSEQ (64 windows, spread evenly over the shard), SEQ (256 tokens), BATCH (16), RAND (3).
import sys, json, math, os
import numpy as np, torch
from transformers import AutoModelForCausalLM

out, spec, circ_path = sys.argv[1:4]
sizes_path = sys.argv[4] if len(sys.argv) > 4 else None
HERE = os.path.dirname(os.path.abspath(__file__))
env = os.environ.get
VAL = env('VAL', os.path.join(HERE, '..', '..', 'checkpoints', 'data', 'finewebedu_val_000000.bin'))
NSEQ, SEQ, BATCH, RAND = int(env('NSEQ', '64')), int(env('SEQ', '256')), int(env('BATCH', '16')), int(env('RAND', '3'))
BIG = (64, 256, 1024)
dev = 'cuda' if torch.cuda.is_available() else 'mps'
DT = torch.bfloat16 if dev == 'cuda' else torch.float32

res_all = json.load(open(out)) if os.path.exists(out) else {}
if spec in res_all: sys.exit(0)
circuits = json.load(open(circ_path))

hdr = np.fromfile(VAL, dtype=np.int32, count=256); assert hdr[0] == 20240520
shard = np.memmap(VAL, dtype=np.uint16, mode='r', offset=1024, shape=(int(hdr[2]),))
X = torch.tensor(np.stack([shard[i * (len(shard) // NSEQ):][:SEQ + 1].astype(np.int64) for i in range(NSEQ)]))

model = AutoModelForCausalLM.from_pretrained(spec, dtype=DT).to(dev).eval()
downs = [l.mlp.down_proj for l in model.model.layers]
L, FF = len(downs), model.config.intermediate_size
state = {'mode': None}


def mk(li):
    def hook(mod, args):
        h = args[0]; m = state['mode']
        if m == 'stat':
            f = h.detach().float().reshape(-1, FF); state['s1'][li] += f.sum(0).cpu().double(); state['s2'][li] += (f * f).sum(0).cpu().double()
        elif m == 'abl' and state['any'][li]:
            return (torch.where(state['masks'][li], state['mu'][li].to(h.dtype), h),)
        return None
    return hook


hs = [downs[i].register_forward_pre_hook(mk(i)) for i in range(L)]


def loss():
    tot = 0.0
    with torch.no_grad():
        for i in range(0, NSEQ, BATCH):
            x = X[i:i + BATCH].to(dev); lg = model(x[:, :-1]).logits.float()
            tot += torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction='sum').item()
    return tot / (NSEQ * SEQ)


def removed(flat):
    flat = np.asarray(flat, dtype=np.int64); masks = torch.zeros(L, FF, dtype=torch.bool); masks[flat // FF, flat % FF] = True
    state['any'], state['masks'], state['mode'] = masks.any(1).tolist(), masks.to(dev), 'abl'
    v = loss(); state['mode'] = None
    return v - base


state['s1'], state['s2'] = torch.zeros(L, FF, dtype=torch.float64), torch.zeros(L, FF, dtype=torch.float64)
state['mode'] = 'stat'; base = loss(); state['mode'] = None
n = NSEQ * SEQ
mean, rms = (state['s1'] / n).numpy(), (state['s2'] / n).sqrt().numpy()
sd = np.sqrt(np.maximum(rms ** 2 - mean ** 2, 0))
wn = np.stack([d.weight.detach().float().norm(dim=0).cpu().numpy() for d in downs])            # (L, FF): the norm of each column
size = sd * wn
state['mu'] = torch.tensor(mean, dtype=torch.float32, device=dev)
if sizes_path:
    os.makedirs(os.path.dirname(sizes_path), exist_ok=True)
    np.savez_compressed(sizes_path, mean=mean.astype(np.float32), rms=rms.astype(np.float32), wn=wn.astype(np.float32))

pr = lambda s: float((s ** 2).sum() ** 2 / (s ** 4).sum())
flat_size = size.reshape(-1); order = np.argsort(-flat_size); n1 = len(order) // 100
res = dict(loss=base, n_tok=n, pr=pr(flat_size), pr_rms=pr((rms * wn).reshape(-1)), pr_layer=[pr(size[l]) for l in range(L)],
           top1=float((flat_size[order[:n1]] ** 2).sum() / (flat_size ** 2).sum()), big={}, tasks={})
rng = np.random.RandomState(0)
for K in BIG: res['big'][K] = [removed(order[:K]), removed(rng.choice(L * FF, K, replace=False))]

rank_in_layer = np.argsort(np.argsort(size, axis=1), axis=1)                                   # 0 = the smallest of its layer
by_rank = np.argsort(size, axis=1)                                                             # the neuron at each size rank
largest = set(order[:n1].tolist())
for name, c in sorted(circuits.items()):
    if not c.get('k50') or c['k50'] != c['k50']: continue
    k = min(int(math.ceil(c['k50'])), len(c['top'])); top = np.asarray(c['top'][:k], dtype=np.int64)
    lay, neu = top // FF, top % FF
    rand = []
    for _ in range(RAND):
        pick = []
        for l in range(L):
            free = np.setdiff1d(np.arange(FF), neu[lay == l]); pick += (l * FF + rng.choice(free, int((lay == l).sum()), replace=False)).tolist()
        rand.append(removed(pick))
    match = []                                                                                 # the same sizes, other neurons
    for l in range(L):
        used = np.zeros(FF, dtype=bool); used[neu[lay == l]] = True
        for r in sorted(rank_in_layer[l, neu[lay == l]].tolist(), reverse=True):
            for d in range(1, FF):
                cand = [by_rank[l, q] for q in (r + d, r - d) if 0 <= q < FF and not used[by_rank[l, q]]]
                if cand: used[cand[0]] = True; match.append(l * FF + int(cand[0])); break
    res['tasks'][name] = dict(k50=c['k50'], n=k, capped=bool(c['k50'] > len(c['top'])), d=removed(top), d_rand=rand, d_size=removed(match),
                              pct=float(np.median(rank_in_layer[lay, neu] / (FF - 1))), in_top1=float(np.mean([t in largest for t in top.tolist()])),
                              in_top1l=float(np.mean(rank_in_layer[lay, neu] >= FF - FF // 100)), rel=float(np.median(size[lay, neu] / np.median(size, axis=1)[lay])),
                              layers=np.bincount(lay, minlength=L).tolist())
    print(json.dumps({'spec': spec, 'task': name, **{a: b for a, b in res['tasks'][name].items() if a != 'layers'}}), flush=True)
res_all = json.load(open(out)) if os.path.exists(out) else {}
res_all[spec] = res
json.dump(res_all, open(out, 'w'))
print(json.dumps({'spec': spec, **{a: b for a, b in res.items() if a != 'tasks'}}), flush=True)
