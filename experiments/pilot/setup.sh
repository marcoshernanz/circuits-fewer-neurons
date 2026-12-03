#!/bin/bash
# Prepare a fresh g7e instance (Deep Learning Base OSS Nvidia Driver AMI, Ubuntu 24.04): Python env and training data.
# Run from the repo root on the instance. NSHARDS training shards of 100M tokens each, plus the validation shard.
set -euo pipefail
NSHARDS=${NSHARDS:-26}
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
export PATH=$HOME/.local/bin:$PATH
[ -x ~/venv/bin/python ] || uv venv -q ~/venv --python 3.12
uv pip install -q -p ~/venv/bin/python -r requirements.txt
mkdir -p ~/data
HF_HUB_ENABLE_HF_TRANSFER=1 ~/venv/bin/python - "$NSHARDS" <<'PY'
import sys
from huggingface_hub import hf_hub_download
n = int(sys.argv[1])
files = ['finewebedu_val_000000.bin'] + [f'finewebedu_train_{i:06d}.bin' for i in range(1, n + 1)]
for f in files:
    hf_hub_download('kjj0/finewebedu10B-gpt2', f, repo_type='dataset', local_dir='/home/ubuntu/data')
print('data ready:', len(files), 'files')
PY
~/venv/bin/python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('gpt2'); from datasets import load_dataset; load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='validation')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
