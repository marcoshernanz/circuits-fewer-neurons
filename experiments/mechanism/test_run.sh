#!/bin/bash
# Local end-to-end test of experiments/mechanism/run.sh on a Mac, with tiny CPU jobs, the real scorers (on MPS), and a
# scratch prefix of a bucket that you can write to (BUCKET_ID=OWNER/NAME; the test writes to BUCKET_ID/mechanism-test and
# removes that prefix at the start and at the end). Two fake homes stand for two instances:
#   t1 trains a parent, a same-decay branch, a low-decay branch and a warmup-stable-decay run, scores them, verifies
#      the backup (one run has 400 extra files, to make the listing as long as a real run's) and finishes with ALL_DONE;
#   t2 is given a finished run (it must only pull it) and a run interrupted at step 120 on another instance (it must
#      pull it and resume from step 120).
# macOS has no flock: a no-op stand-in is put on PATH (the lock only matters on the instances). Shutdown is disabled.
# Usage (repo root): bash experiments/mechanism/test_run.sh
set -uo pipefail
REPO=$(pwd); T=$(mktemp -d /tmp/wd_runtest.XXXX); HF=$REPO/.venv/bin/hf
BUCKET_ID=${BUCKET_ID:?set BUCKET_ID to OWNER/NAME of a bucket you can write to}
ROOT=hf://buckets/$BUCKET_ID; PREFIX=mechanism-test; BUCKET=$ROOT/$PREFIX
mkdir -p $T/bin; printf '#!/bin/sh\nexit 0\n' > $T/bin/flock; chmod +x $T/bin/flock
TINY="--d 64 --layers 2 --heads 2 --kv_heads 1 --ff 128 --seq 64 --batch_tokens 512 --micro 4 --tokens 102400
      --val_batches 2 --state_every 20 --val_every 50 --norm_every 50 --compile 0 --dev cpu --ckpt_steps 100,200
      --lr 3e-3 --seed 1 --data_seed 1"
TINY=$(echo $TINY)
fails=0
check() { if eval "$1"; then echo "PASS $2"; else echo "FAIL $2"; fails=$((fails + 1)); fi; }

home() {   # a fake instance home: the repo's venv as ~/venv and synthetic data
    mkdir -p $1/data; ln -s $REPO/.venv $1/venv
    $REPO/.venv/bin/python - $1/data <<'PY'
import sys, numpy as np
rng = np.random.default_rng(0)
for name, n in [('finewebedu_val_000000.bin', 20000), ('finewebedu_train_000001.bin', 70000), ('finewebedu_train_000002.bin', 70000)]:
    hdr = np.zeros(256, dtype=np.int32); hdr[0], hdr[1], hdr[2] = 20240520, 1, n
    toks = (np.arange(n) * 7 % 97 + 100).astype(np.uint16); noise = rng.random(n) < 0.2
    toks[noise] = rng.integers(100, 400, noise.sum()).astype(np.uint16)
    open(f'{sys.argv[1]}/{name}', 'wb').write(hdr.tobytes() + toks.tobytes())
PY
}
export HF_TOKEN=${HF_TOKEN:-$(cat ~/.cache/huggingface/token)}   # the fake homes have no token of their own
run() { HOME=$1 HOST=$2 BUCKET=$BUCKET SHUTDOWN=0 PATH=$T/bin:$PATH bash experiments/mechanism/run.sh; }
loss() { $REPO/.venv/bin/python -c "import json,sys; L={r['step']:r['loss'] for r in map(json.loads, open(sys.argv[1]))}; print(L[int(sys.argv[2])])" $1 $2; }

$HF buckets remove $BUCKET_ID/$PREFIX -R -y >/dev/null 2>&1

# ---- instance t1
H1=$T/h1; home $H1
cat > $H1/jobs.txt <<EOF
# parent, then branches of its step-100 state
t_parent $TINY --wd 1.0 --branch_steps 100

t_same $TINY --wd 1.0 --parent $PREFIX/runs/t_parent/state_step100.pt
t_low $TINY --wd 0.1 --parent $PREFIX/runs/t_parent/state_step100.pt
t_wsd $TINY --wd 1.0 --schedule wsd --decay_start 150
EOF
# 400 extra files in one run, so that the listing run.sh checks at the end is long, as it is for a real run
mkdir -p $H1/runs/t_parent/pad; for i in $(seq 1 400); do echo $i > $H1/runs/t_parent/pad/f$i; done
run $H1 t1
check "[ -e $H1/host/ALL_DONE ]" "t1 finishes with ALL_DONE (with a long file listing)"
check "grep -q 'every run verified in the bucket' $H1/host/EVENTS" "t1 verified its backup"
check "[ ! -s $H1/host/SYNC_ERRORS ]" "t1 has no sync errors"
for r in t_parent t_same t_low t_wsd; do check "[ -e $H1/runs/$r/DONE ]" "$r is DONE"; done
check "grep -q 'branched from .*state_step100.pt at step 100: weight decay 1.0 -> 0.1' $H1/runs/t_low/train.out" "t_low branched with decay 1.0 -> 0.1"
check "[ \"$(loss $H1/runs/t_same/log.jsonl 200)\" = \"$(loss $H1/runs/t_parent/log.jsonl 200)\" ]" "t_same reproduces the parent's final loss through run.sh"
check "[ \"$(loss $H1/runs/t_low/log.jsonl 200)\" != \"$(loss $H1/runs/t_parent/log.jsonl 200)\" ]" "t_low departs from the parent"
check "grep -q '\"decay_start\": 150' $H1/runs/t_wsd/meta.json" "t_wsd uses the wsd schedule"
check "[ -s $H1/runs/t_parent/sva_pp.json ] && [ -s $H1/runs/t_low/conf.json ]" "checkpoints were scored"
check "[ -e $H1/host/SCORING_DONE ] && [ -e $H1/host/TRAINING_DONE ]" "status files written"
listing=$($HF buckets list $BUCKET_ID/$PREFIX -R 2>/dev/null)
for f in runs/t_low/DONE runs/t_low/branch.json runs/t_parent/state_step100.pt runs/t_wsd/ckpt/step200/model.safetensors hosts/t1/ALL_DONE hosts/t1/EVENTS; do
    check "echo \"$listing\" | grep -q '$PREFIX/$f'" "bucket has $f"
done
check "! echo \"$listing\" | grep -q '\\.tmp'" "no temporary files in the bucket"

# ---- an interrupted run on a lost instance: 120 of 200 steps, backed up
mkdir -p $H1/runs/t_moved
$REPO/.venv/bin/python train/train.py --out $H1/runs/t_moved --data $H1/data $TINY --wd 1.0 --max_steps 120 > /dev/null 2>&1
$HF sync $H1/runs/t_moved $BUCKET/runs/t_moved >/dev/null 2>&1

# ---- instance t2 takes over
H2=$T/h2; home $H2
cat > $H2/jobs.txt <<EOF
t_low $TINY --wd 0.1 --parent $PREFIX/runs/t_parent/state_step100.pt
t_moved $TINY --wd 1.0
EOF
run $H2 t2
check "grep -q 't_low had already finished elsewhere' $H2/host/EVENTS" "t2 only pulls the finished t_low"
check "[ ! -e $H2/parents ] || [ -z \"\$(ls -A $H2/parents)\" ]" "t2 did not download the parent for a finished branch"
check "grep -q 'resumed at step 120' $H2/runs/t_moved/train.out" "t2 resumes t_moved from step 120"
check "[ -e $H2/runs/t_moved/DONE ] && [ -e $H2/host/ALL_DONE ]" "t_moved finishes on t2"
# the moved run matches one trained without interruption
mkdir -p $T/ref; $REPO/.venv/bin/python train/train.py --out $T/ref --data $H1/data $TINY --wd 1.0 > /dev/null 2>&1
check "[ \"$(loss $H2/runs/t_moved/log.jsonl 200)\" = \"$(loss $T/ref/log.jsonl 200)\" ]" "the moved run matches an uninterrupted one"

$HF buckets remove $BUCKET_ID/$PREFIX -R -y >/dev/null 2>&1
echo; [ $fails = 0 ] && echo "all run.sh tests passed" || echo "$fails failure(s); files kept in $T"
[ $fails = 0 ] && rm -rf $T
exit $fails
