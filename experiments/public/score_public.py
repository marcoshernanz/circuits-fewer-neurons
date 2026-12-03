# Score public checkpoints from the Hub on the tasks of experiments/tasks/task_k50.py, one model at a time: download it,
# score it, measure its loss on ordinary text, delete the weights. Runs on a GPU or on a Mac (MPS).
# The models are the lines of models.txt (README.md says what they are). Results: results/REPO.json with "/" written
# "__", keyed by the repo name and then "task/tSEED/src" as everywhere else, plus "loss": the mean next-token loss on
# wikitext-103 validation text (nats per token and nats per character; per token compares models with one tokenizer).
# A restart skips what is done.
# Usage (repo root): score_public.py [REGEX]      e.g. score_public.py 'evolm-0.5B'
# Environment: TASKS (default dn,gender,bracket,verb,capital,language,city,pp), TSEEDS (0,1,2,3), KEEP=1 keeps the weights,
# CHUNK (prompts a forward pass in task_k50.py; default 128 off CUDA, where a whole batch does not fit, and 256 on it),
# OUT (the results directory), TMP_DIR (where the weights go; one for each worker), SHARD=I/N (this worker takes every
# Nth model of those the REGEX selects, starting at the Ith), LIST=1 (print the models selected and stop).
import json, os, re, shutil, subprocess, sys
import torch
from huggingface_hub import snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get('TMP_DIR', os.path.join(HERE, '..', '..', 'checkpoints', 'public'))
OUT = os.environ.get('OUT', os.path.join(HERE, 'results'))
TASKS = os.environ.get('TASKS', 'dn,gender,bracket,verb,capital,language,city,pp')
TSEEDS = os.environ.get('TSEEDS', '0,1,2,3')
CHUNK = os.environ.get('CHUNK', '256' if torch.cuda.is_available() else '128')
WINDOWS, LENGTH = 128, 256            # the text for the loss: 128 windows of 256 tokens, each after a BOS token
pattern = sys.argv[1] if len(sys.argv) > 1 else ''
repos = [l.split()[0] for l in open(os.path.join(HERE, 'models.txt')) if l.strip() and not l.startswith('#')]
repos = [r for r in repos if re.search(pattern, r)]
if os.environ.get('SHARD'): i, n = map(int, os.environ['SHARD'].split('/')); repos = repos[i::n]
if os.environ.get('LIST'): print('\n'.join(repos)); sys.exit()


def text_loss(path):
    """Mean next-token loss of the model at `path` on wikitext-103 validation text."""
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = 'cuda' if torch.cuda.is_available() else 'mps'
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32).to(dev).eval()
    text = '\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='validation')['text'])[:2_000_000]
    ids = tok.encode(text, add_special_tokens=False)[:WINDOWS * LENGTH]
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    x = torch.tensor([[bos] + ids[i:i + LENGTH] for i in range(0, len(ids), LENGTH)], device=dev)
    nats = 0.0
    with torch.no_grad():
        for i in range(0, len(x), 16):
            lg = model(x[i:i + 16]).logits[:, :-1].float().log_softmax(-1)
            nats -= lg.gather(2, x[i:i + 16, 1:, None]).sum().item()
    return dict(per_token=nats / len(ids), per_char=nats / len(tok.decode(ids)), tokens=len(ids))


os.makedirs(OUT, exist_ok=True)
for repo in repos:
    out = os.path.join(OUT, repo.replace('/', '__') + '.json')
    have = json.load(open(out)).get(repo, {}) if os.path.exists(out) else {}
    need = [f'{t}/t{s}/src' for t in TASKS.split(',') for s in TSEEDS.split(',') if f'{t}/t{s}/src' not in have]
    if not need and 'loss' in have: continue
    shutil.rmtree(TMP, ignore_errors=True)
    path = snapshot_download(repo, cache_dir=TMP, allow_patterns=['*.json', '*.safetensors', 'tokenizer.model'])
    if need:
        subprocess.run([sys.executable, os.path.join(HERE, '..', 'tasks', 'task_k50.py'), out, f'{repo}={path}'],
                       env=dict(os.environ, TASKS=TASKS, TSEEDS=TSEEDS, POSNS='src', CHUNK=CHUNK), check=True)
    res = json.load(open(out))
    if 'loss' not in res[repo]:
        res[repo]['loss'] = text_loss(path); json.dump(res, open(out, 'w'))
        print(json.dumps({'spec': repo, 'loss': res[repo]['loss']}), flush=True)
    if os.environ.get('KEEP') != '1': shutil.rmtree(TMP, ignore_errors=True)
