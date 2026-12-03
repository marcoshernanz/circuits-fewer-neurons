# Pretrain a Llama-style decoder on FineWeb-Edu (GPT-2 tokens) with AdamW and save Hugging Face checkpoints.
#
# Recipe follows the Llama-2 runs of Han et al. (arXiv 2602.11137, App. B): AdamW (beta 0.9/0.95), linear warmup over
# 10% of steps, cosine decay to 10% of the peak LR, grad-norm clip 1, bf16 autocast, untied embeddings. Weight decay is
# decoupled as in torch.optim.AdamW (theta <- theta - lr_t * wd * theta) and applies to every matrix (attention, MLP,
# embedding, unembedding), not to RMSNorm gains.
#
# Data: kjj0/finewebedu10B-gpt2 shards (256 x int32 header, then uint16 GPT-2 tokens; documents end with <|endoftext|>).
# Every run reads the same token stream in the same order, so runs that differ only in wd see identical batches.
#
# Checkpoints go to OUT/ckpt/step{N}/ as LlamaForCausalLM safetensors (bf16) plus the GPT-2 tokenizer, so the k50
# scorers in pilots/public-sweeps/ can load them by path. OUT/state.pt holds the full training state for resuming.
#
# Branching (experiment 3): --branch_from starts the run from another run's saved state (model, AdamW moments, data
# position, RNG, step) and continues with this run's --wd. AdamW's load_state_dict restores each parameter group's saved
# weight decay, so it is set again after loading; the run also checks that its schedule gives the learning rate the
# saved state last used. A run that already has its own state.pt resumes from that instead.
#
# Schedules: cosine (the default, as above), or warmup-stable-decay (--schedule wsd): the same warmup, then the peak LR
# until --decay_start, then a linear decay to min_lr_frac of the peak at the last step.
#
# A non-finite training loss stops the run with exit code 3 and a DIVERGED file in OUT.
import argparse, glob, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('--data', required=True)                    # directory with finewebedu_train_*.bin and finewebedu_val_*.bin
p.add_argument('--wd', type=float, required=True)
p.add_argument('--lr', type=float, default=6e-4)
p.add_argument('--min_lr_frac', type=float, default=0.1)
p.add_argument('--warmup_frac', type=float, default=0.1)
p.add_argument('--schedule', default='cosine', choices=['cosine', 'wsd'])
p.add_argument('--decay_start', type=int, default=0)       # wsd: first step of the linear cooldown (default: 80% of steps)
p.add_argument('--branch_from', default='')                # full training state of another run to start from (see above)
p.add_argument('--tokens', type=float, default=2.5e9)
p.add_argument('--batch_tokens', type=int, default=2 ** 19)
p.add_argument('--seq', type=int, default=1024)
p.add_argument('--micro', type=int, default=32)            # sequences per micro-batch
p.add_argument('--d', type=int, default=768)
p.add_argument('--layers', type=int, default=12)
p.add_argument('--heads', type=int, default=12)
p.add_argument('--kv_heads', type=int, default=4)
p.add_argument('--ff', type=int, default=2048)
p.add_argument('--seed', type=int, default=0)              # initialization seed
p.add_argument('--data_seed', type=int, default=0)         # 0: windows in file order (the pilot); s > 0: the same windows
                                                           # in a fixed random permutation drawn with seed s
p.add_argument('--ckpt_steps', default='')                 # comma list; default: about 20 log-spaced steps
p.add_argument('--branch_steps', default='')               # comma list of steps whose full training state is kept
                                                           # as state_step{N}.pt (they must be multiples of state_every)
p.add_argument('--norm_every', type=int, default=50)       # log weight norms by parameter kind every this many steps
p.add_argument('--state_every', type=int, default=250)
p.add_argument('--val_every', type=int, default=250)
p.add_argument('--val_batches', type=int, default=20)
p.add_argument('--compile', type=int, default=1)
p.add_argument('--max_steps', type=int, default=0)         # for smoke tests
p.add_argument('--dev', default='cuda')
a = p.parse_args()

os.makedirs(os.path.join(a.out, 'ckpt'), exist_ok=True)
dev = a.dev
torch.manual_seed(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

seqs_per_step = a.batch_tokens // a.seq
accum = seqs_per_step // a.micro
assert accum * a.micro == seqs_per_step
steps = a.max_steps or round(a.tokens / a.batch_tokens)
total_steps = round(a.tokens / a.batch_tokens)               # the schedule always spans the full run
warm = max(1, round(a.warmup_frac * total_steps))
decay_start = (a.decay_start or total_steps - round(0.2 * total_steps)) if a.schedule == 'wsd' else None
assert decay_start is None or warm <= decay_start < total_steps
if a.ckpt_steps:
    ckpt_steps = sorted({int(s) for s in a.ckpt_steps.split(',')})
else:
    ckpt_steps = sorted({int(round(x)) for x in np.geomspace(25, total_steps, 20)} | {total_steps})
branch_steps = sorted({int(s) for s in a.branch_steps.split(',')}) if a.branch_steps else []
assert all(s % a.state_every == 0 for s in branch_steps), 'branch steps must coincide with state saves'


def lr_at(s):  # s = number of completed steps
    if s < warm: return a.lr * (s + 1) / warm
    if a.schedule == 'wsd':
        if s < decay_start: return a.lr
        t = (s - decay_start) / (total_steps - decay_start)
        return a.lr * (1 - (1 - a.min_lr_frac) * min(t, 1.0))
    t = (s - warm) / max(1, total_steps - warm)
    return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


# ---- data
def load_shard(f):
    hdr = np.fromfile(f, dtype=np.int32, count=256)
    assert hdr[0] == 20240520, f'bad magic in {f}'
    return np.memmap(f, dtype=np.uint16, mode='r', offset=1024, shape=(int(hdr[2]),))

train_files = sorted(glob.glob(os.path.join(a.data, 'finewebedu_train_*.bin')))
val_files = sorted(glob.glob(os.path.join(a.data, 'finewebedu_val_*.bin')))
assert train_files and val_files


class Stream:  # contiguous windows of seq+1 tokens over the concatenated training shards
    def __init__(self, files):
        self.files, self.fi, self.pos, self.buf = files, 0, 0, load_shard(files[0])

    def next(self, n):
        out = np.empty((n, a.seq + 1), dtype=np.int64)
        for i in range(n):
            if self.pos + a.seq + 1 > len(self.buf):
                self.fi += 1; self.pos = 0
                assert self.fi < len(self.files), 'ran out of training tokens'
                self.buf = load_shard(self.files[self.fi])
            out[i] = self.buf[self.pos:self.pos + a.seq + 1]; self.pos += a.seq
        return torch.from_numpy(out)

    def state(self): return (self.fi, self.pos)

    def restore(self, s):
        self.fi, self.pos = s; self.buf = load_shard(self.files[self.fi])


class ShuffledStream:  # the same windows Stream would yield over the whole run, in a seeded random order
    def __init__(self, files, n_windows, seed):
        self.bufs, fi, pos = [], [], []
        for f in files:
            if len(fi) >= n_windows: break
            b = load_shard(f); k = (len(b) - a.seq - 1) // a.seq + 1   # windows Stream takes from this file
            k = min(k, n_windows - len(fi))
            self.bufs.append(b); fi += [len(self.bufs) - 1] * k; pos += list(range(0, k * a.seq, a.seq))
        assert len(fi) == n_windows, 'not enough training tokens'
        perm = np.random.default_rng(seed).permutation(n_windows)
        self.fi, self.pos, self.cur = np.array(fi, dtype=np.int32)[perm], np.array(pos, dtype=np.int64)[perm], 0

    def next(self, n):
        out = np.empty((n, a.seq + 1), dtype=np.int64)
        for i in range(n):
            j = self.cur + i; out[i] = self.bufs[self.fi[j]][self.pos[j]:self.pos[j] + a.seq + 1]
        self.cur += n
        return torch.from_numpy(out)

    def state(self): return self.cur

    def restore(self, s): self.cur = s


vbuf = load_shard(val_files[0])
val_x = torch.from_numpy(np.stack([vbuf[i * a.seq:(i + 1) * a.seq + 1] for i in range(a.val_batches * a.micro)]).astype(np.int64))

# ---- model
cfg = LlamaConfig(vocab_size=50304, hidden_size=a.d, intermediate_size=a.ff, num_hidden_layers=a.layers,
                  num_attention_heads=a.heads, num_key_value_heads=a.kv_heads, max_position_embeddings=a.seq,
                  rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=False, initializer_range=0.02,
                  bos_token_id=50256, eos_token_id=50256, attn_implementation='sdpa')
model = LlamaForCausalLM(cfg).to(dev)
n_params = sum(p.numel() for p in model.parameters())
n_embed = model.model.embed_tokens.weight.numel() + model.lm_head.weight.numel()
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{'params': decay, 'weight_decay': a.wd}, {'params': no_decay, 'weight_decay': 0.0}],
                        lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=(dev == 'cuda'))
fwd = torch.compile(model) if a.compile else model
tok = AutoTokenizer.from_pretrained('gpt2')

stream = Stream(train_files) if a.data_seed == 0 else ShuffledStream(train_files, total_steps * seqs_per_step, a.data_seed)
start, int_lr_wd, log = 0, 0.0, open(os.path.join(a.out, 'log.jsonl'), 'a')
state_path = os.path.join(a.out, 'state.pt')
src = state_path if os.path.exists(state_path) else a.branch_from
if src:
    st = torch.load(src, map_location=dev, weights_only=False)
    assert st.get('data_seed', 0) == a.data_seed, 'state was saved with a different data order'
    model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); stream.restore(st['stream'])
    start, int_lr_wd = st['step'], st['int_lr_wd']
    torch.set_rng_state(st['rng'].cpu())
    # load_state_dict restored the saved hyperparameters of each group; the decay group must use this run's wd
    saved_wd, saved_lr = opt.param_groups[0]['weight_decay'], opt.param_groups[0]['lr']
    assert opt.param_groups[1]['weight_decay'] == 0.0 and len(opt.param_groups[1]['params']) == len(no_decay)
    opt.param_groups[0]['weight_decay'] = a.wd
    assert math.isclose(saved_lr, lr_at(start - 1), rel_tol=1e-9, abs_tol=0.0), \
        f'schedule mismatch: the state last used lr {saved_lr} (step {start}), this run gives {lr_at(start - 1)}'
    if src == a.branch_from:
        json.dump(dict(parent=os.path.abspath(a.branch_from), step=start, parent_wd=saved_wd, wd=a.wd,
                       int_lr_wd=int_lr_wd), open(os.path.join(a.out, 'branch.json'), 'w'), indent=1)
        print(f'branched from {a.branch_from} at step {start}: weight decay {saved_wd} -> {a.wd}', flush=True)
    else:
        print(f'resumed at step {start} (weight decay {saved_wd} -> {a.wd})', flush=True)

meta = dict(args=vars(a), steps=total_steps, warmup=warm, decay_start=decay_start, accum=accum, ckpt_steps=ckpt_steps,
            n_params=n_params, n_nonembed=n_params - n_embed, start_step=start)
json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
print(json.dumps(meta), flush=True)
amp = torch.autocast(device_type='cuda' if dev == 'cuda' else 'cpu', dtype=torch.bfloat16, enabled=(dev == 'cuda'))


def loss_of(x):
    with amp:
        logits = fwd(input_ids=x[:, :-1]).logits
    return F.cross_entropy(logits.float().view(-1, logits.size(-1)), x[:, 1:].reshape(-1))


@torch.no_grad()
def val_loss():
    model.eval(); tot = 0.0
    for i in range(a.val_batches):
        tot += loss_of(val_x[i * a.micro:(i + 1) * a.micro].to(dev)).item()
    model.train(); return tot / a.val_batches


@torch.no_grad()
def norms():  # Frobenius norms by parameter kind, summed in quadrature over layers
    out = {}
    for n, p in model.named_parameters():
        if p.dim() < 2: continue
        k = n.split('.')[-2]
        out[k] = out.get(k, 0.0) + p.float().pow(2).sum().item()
    return {k: math.sqrt(v) for k, v in out.items()}


def save_ckpt(step):
    d = os.path.join(a.out, 'ckpt', f'step{step}')
    sd = {k: v.detach().to(torch.bfloat16) for k, v in model.state_dict().items()}
    model.save_pretrained(d, state_dict=sd, safe_serialization=True)
    tok.save_pretrained(d)
    with torch.no_grad():
        tensor_norms = {n: p.float().norm().item() for n, p in model.named_parameters()}
    # written last: its presence marks the checkpoint as complete
    tmp = os.path.join(d, 'train_state.json.tmp')
    json.dump(dict(step=step, tokens=step * a.batch_tokens, int_lr_wd=int_lr_wd, lr=lr_at(step - 1), val_loss=val_loss(),
                   norms=norms(), tensor_norms=tensor_norms), open(tmp, 'w'), indent=1)
    os.replace(tmp, os.path.join(d, 'train_state.json'))


def save_state(step):
    tmp = state_path + '.tmp'
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), stream=stream.state(), step=step,
                    int_lr_wd=int_lr_wd, rng=torch.get_rng_state(), data_seed=a.data_seed), tmp)
    os.replace(tmp, state_path)
    if step in branch_steps:  # hard link: costs no space until state.pt is next replaced
        b = os.path.join(a.out, f'state_step{step}.pt')
        if not os.path.exists(b): os.link(state_path, b)


model.train()
t0, tok_seen = time.time(), 0
for step in range(start, steps):
    lr = lr_at(step)
    for g in opt.param_groups: g['lr'] = lr
    tl = 0.0
    for _ in range(accum):
        x = stream.next(a.micro).to(dev, non_blocking=True)
        loss = loss_of(x) / accum
        loss.backward(); tl += loss.item()
    s = step + 1
    if not math.isfinite(tl):
        msg = f'non-finite training loss {tl} at step {s}'
        open(os.path.join(a.out, 'DIVERGED'), 'w').write(msg + '\n'); print(msg, flush=True); sys.exit(3)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    opt.step(); opt.zero_grad(set_to_none=True)
    int_lr_wd += lr * a.wd
    tok_seen += a.batch_tokens
    if s % 10 == 0 or s == 1:
        dt = time.time() - t0
        rec = dict(step=s, loss=tl, lr=lr, gnorm=gn, int_lr_wd=int_lr_wd, tok_s=tok_seen / dt)
        if s % a.val_every == 0: rec['val'] = val_loss()
        if s % a.norm_every == 0 or s == 1: rec['norms'] = norms()
        log.write(json.dumps(rec) + '\n'); log.flush()
        print(json.dumps(rec), flush=True)
    if s in ckpt_steps: save_ckpt(s)
    if s % a.state_every == 0 or s == steps: save_state(s)
print('done', flush=True)
