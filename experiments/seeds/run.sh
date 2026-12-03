#!/bin/bash
# Seed experiment: lambda in {0.1, 1} x seeds 1-5, on top of the pilot as seed 0. Every run uses the pilot's recipe; a seed
# sets both the initialization and the order of the training windows (train.py --seed, --data_seed).
# Run from the repo root on the instance after experiments/pilot/setup.sh.
#
#   WORKERS  training processes sharing the GPU (1 or 2; with 2, one takes the lambda = 0.1 runs and one the lambda = 1)
#   MICRO    sequences per micro-batch (64 with one worker, 32 with two, to fit both in memory)
#   JOBS     space-separated seed:lambda list, in order
#
# A scoring loop scores checkpoints as they appear. Everything, including resumable state, is backed up to the public
# bucket every 20 minutes; a failed backup is recorded in ~/runs/SYNC_ERRORS, and a failed run in ~/runs/ERRORS.
# After a spot interruption: relaunch, run setup.sh, `hf sync $BUCKET ~/runs`, and start this script again; finished
# runs (DONE) are skipped, unfinished ones resume from state.pt, and scoring resumes where it stopped.
set -uo pipefail
PY=~/venv/bin/python; R=~/runs; mkdir -p $R
WORKERS=${WORKERS:-1}; MICRO=${MICRO:-64}
JOBS=${JOBS:-"1:0.1 1:1.0 2:0.1 2:1.0 3:0.1 3:1.0 4:0.1 4:1.0 5:0.1 5:1.0"}
BUCKET=${BUCKET:-hf://buckets/marcoshernanz/wd-circuit-sparsity/seeds}   # the bucket of the paper's runs; set BUCKET to one you can write to
# log-spaced through acquisition, then every 250 steps (about 5% of training) through the second half
CKPTS=50,100,200,300,400,500,600,800,1000,$(seq -s, 1250 250 4500),4768
COMMON="--data $HOME/data --lr 6e-4 --tokens 2.5e9 --batch_tokens 524288 --seq 1024 --micro $MICRO --d 768 --layers 12
        --heads 12 --kv_heads 4 --ff 2048 --ckpt_steps $CKPTS --branch_steps 1250,2000,2750"

train() {
    local s=$1 wd=$2 d=$R/s$1_wd$2
    [ -f $d/DONE ] && return
    if $PY train/train.py --out $d --wd $wd --seed $s --data_seed $s $COMMON >> $R/train_s${s}_wd${wd}.out 2>&1; then
        touch $d/DONE
    else
        echo "$(date -u '+%F %T') training s$s wd$wd exited with an error" >> $R/ERRORS
    fi
}
worker() {
    local i=0
    for j in $JOBS; do
        [ $((i % WORKERS)) -eq $1 ] && train ${j%:*} ${j#*:}
        i=$((i + 1))
    done
}
sync() {
    local out
    out=$(~/venv/bin/hf sync $R $BUCKET --exclude '*.tmp' 2>&1) || echo "$(date -u '+%F %T') $(echo "$out" | tail -3)" >> $R/SYNC_ERRORS
}

( while true; do sleep 1200; sync; done ) &
BACKUP=$!
$PY experiments/seeds/score_loop.py $R >> $R/score_loop.out 2>&1 &
SCORER=$!
trap 'kill $BACKUP $SCORER 2>/dev/null' EXIT

PIDS=""
for w in $(seq 0 $((WORKERS - 1))); do worker $w & PIDS="$PIDS $!"; done
wait $PIDS
touch $R/TRAINING_DONE
sync
wait $SCORER
sync
touch $R/ALL_DONE
sync
