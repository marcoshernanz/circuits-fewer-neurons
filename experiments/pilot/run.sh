#!/bin/bash
# Pilot: one 153M Llama-style model (75.5M outside the embeddings) per weight decay, lambda in {0.1, 1}, trained on 2.5B tokens
# of FineWeb-Edu with identical init seed and data order. The second run trains while the first is scored.
# Run from the repo root on the instance after setup.sh. Checkpoints and results are synced to the bucket (BUCKET below; set it to one you can write to).
set -uo pipefail
PY=~/venv/bin/python; R=~/runs; mkdir -p $R
BUCKET=${BUCKET:-hf://buckets/marcoshernanz/wd-circuit-sparsity/pilot}
COMMON="--data $HOME/data --lr 6e-4 --tokens 2.5e9 --batch_tokens 524288 --seq 1024 --micro 64 --d 768 --layers 12 --heads 12 --kv_heads 4 --ff 2048 --seed 0"

train() { $PY train/train.py --out $R/wd$1 --wd $1 $COMMON > $R/train_wd$1.out 2>&1; }
score() { bash experiments/pilot/score.sh $R/wd$1 > $R/score_wd$1.out 2>&1; }
sync() { ~/venv/bin/hf sync $R $BUCKET --exclude '*.tmp' > /dev/null 2>&1 || true; }
# back up everything (including resumable state) every 20 min, so a spot interruption costs at most that much
( while true; do sleep 1200; sync; done ) &
BACKUP=$!
trap 'kill $BACKUP 2>/dev/null' EXIT

train 0.1
sync
train 1.0 &
TP=$!
score 0.1
wait $TP
sync
score 1.0
sync
echo all done > $R/DONE
