#!/bin/bash
# Experiment 3 on one instance: train the jobs listed in ~/jobs.txt one after another, score the checkpoints as they
# appear, back everything up to the bucket, and power the instance off once everything is verified in the bucket.
#
# ~/jobs.txt has one job per line: a run name, then train.py arguments that add to or override COMMON below (argparse
# keeps the last value). `--parent PATH` (a state file in the bucket, relative to its root, e.g.
# seeds/s1_wd1.0/state_step2000.pt) makes the run a branch of that state. Blank lines and lines starting with # are
# skipped. The file is read again before each job, so jobs can be appended while the instance runs.
#
# Each run lives in ~/runs/NAME and is backed up to $BUCKET/runs/NAME every 10 minutes and when it finishes; host logs
# (EVENTS, ERRORS, SYNC_ERRORS, score logs, status files) live in ~/host and go to $BUCKET/hosts/$HOST. Before a job
# starts, its directory is pulled from the bucket, so a job moved here from a lost instance resumes from its last saved
# state, or is only scored if it had finished training. A finished run gets DONE; a diverged one DIVERGED (train.py,
# not retried); a run that fails twice for another reason FAILED.
#
#   HOST      label of this instance (required), e.g. g3
#   BUCKET    where to back up (default: the mechanism/ prefix of the project bucket)
#   SHUTDOWN  1 (default): power off when done and verified; the instance is launched to terminate on shutdown
#
# Run from the repo root after experiments/pilot/setup.sh.
set -uo pipefail
shopt -s nullglob
PY=~/venv/bin/python; HF=~/venv/bin/hf; R=~/runs; L=~/host; P=~/pull; mkdir -p $R $L ~/parents $P
HOST=${HOST:?set HOST}; SHUTDOWN=${SHUTDOWN:-1}
ROOT=${ROOT:-hf://buckets/marcoshernanz/wd-circuit-sparsity}; BUCKET=${BUCKET:-$ROOT/mechanism}   # parent states are read from ROOT, which is public; set BUCKET to a prefix you can write to
CKPTS=50,100,200,300,400,500,600,800,1000,$(seq -s, 1250 250 4500),4768
COMMON=(--data $HOME/data --lr 6e-4 --tokens 2.5e9 --batch_tokens 524288 --seq 1024 --micro 64 --d 768 --layers 12
        --heads 12 --kv_heads 4 --ff 2048 --ckpt_steps $CKPTS)

stamp() { date -u '+%F %T'; }
note() { echo "$(stamp) $*" >> $L/EVENTS; }
error() { echo "$(stamp) $*" >> $L/ERRORS; note "ERROR $*"; }

sync_up() {   # back up every run and the host logs, one sync at a time; nonzero if any upload failed
    (
        flock 9
        local d n out rc=0
        for d in $R/*/; do
            n=$(basename $d)
            out=$($HF sync $d $BUCKET/runs/$n --exclude '*.tmp' 2>&1) || { echo "$(stamp) $n: $(echo "$out" | tail -2 | tr '\n' ' ')" >> $L/SYNC_ERRORS; rc=1; }
        done
        out=$($HF sync $L $BUCKET/hosts/$HOST 2>&1) || { echo "$(stamp) host: $(echo "$out" | tail -2 | tr '\n' ' ')" >> $L/SYNC_ERRORS; rc=1; }
        exit $rc
    ) 9>~/.sync.lock
}

pending() {   # files that still differ from the bucket, over all runs (999 if a check fails)
    # The first line of the listing is the summary. The listing is read to its end: cutting it with head -1 breaks
    # the pipe once a run has more than a few dozen files, and pipefail then counts the check as failed.
    local d n k tot=0
    for d in $R/*/; do
        n=$(basename $d)
        k=$($HF sync $d $BUCKET/runs/$n --exclude '*.tmp' --dry-run 2>/dev/null |
            $PY -c 'import sys, json; print(json.loads(sys.stdin.read().split("\n", 1)[0])["summary"]["uploads"])' 2>/dev/null) || k=999
        tot=$((tot + ${k:-999}))
    done
    echo $tot
}

pull() {   # bring a run's directory from the bucket, if it is there; moved in whole so the scorer never sees half of it
    local n=$1 i
    [ -e $R/$n ] && return 0
    rm -rf $P/$n
    for i in 1 2 3 4 5; do
        if ( flock 9; $HF sync $BUCKET/runs/$n $P/$n >> $L/pull.out 2>&1 ) 9>~/.sync.lock; then
            [ -d $P/$n ] && mv $P/$n $R/$n
            mkdir -p $R/$n; return 0
        fi
        sleep 60
    done
    return 1
}

next_job() {   # the first job whose run has not finished
    local name rest
    while read -r name rest; do
        [[ -z "$name" || "$name" == \#* ]] && continue
        [[ -e $R/$name/DONE || -e $R/$name/DIVERGED || -e $R/$name/FAILED ]] && continue
        echo "$name $rest"; return 0
    done < ~/jobs.txt
    return 1
}

run_job() {
    local name=$1; shift
    local args=() parent="" d=$R/$name rc
    while [ $# -gt 0 ]; do
        if [ "$1" = --parent ]; then parent=$2; shift 2; else args+=("$1"); shift; fi
    done
    if ! pull $name; then error "could not pull $name from the bucket; marked FAILED"; mkdir -p $d; touch $d/FAILED; return; fi
    if [[ -e $d/DONE || -e $d/DIVERGED || -e $d/FAILED ]]; then note "$name had already finished elsewhere: scoring only"; return; fi
    if [ -n "$parent" ] && [ ! -e $d/state.pt ]; then
        local pf=~/parents/$parent i
        mkdir -p $(dirname $pf)
        for i in 1 2 3 4 5; do
            [ -s $pf ] && break
            if $HF cp $ROOT/$parent $pf.part >> $L/pull.out 2>&1; then mv $pf.part $pf; else sleep 60; fi
        done
        [ -s $pf ] || { error "could not download $parent for $name; marked FAILED"; touch $d/FAILED; return; }
        args+=(--branch_from $pf)
    fi
    note "start $name ${args[*]}"
    $PY train/train.py --out $d "${COMMON[@]}" "${args[@]}" >> $d/train.out 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then touch $d/DONE; note "done $name"
    elif [ $rc -eq 3 ] && [ -e $d/DIVERGED ]; then error "$name diverged: $(cat $d/DIVERGED)"
    else
        echo x >> $d/FAILS
        if [ $(wc -l < $d/FAILS) -ge 2 ]; then touch $d/FAILED; error "$name failed twice (exit $rc); giving up"
        else error "$name exited with $rc; retrying"; fi
    fi
    sync_up
}

note "run.sh started on $HOST ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)), backing up to $BUCKET"
( while true; do sleep 600; sync_up; done ) &
BACKUP=$!
$PY experiments/mechanism/score_loop.py $R $L >> $L/score_loop.out 2>&1 &
SCORER=$!
trap 'kill $BACKUP $SCORER 2>/dev/null' EXIT

while job=$(next_job); do run_job $job; done
touch $L/TRAINING_DONE; note "training done"
wait $SCORER; note "scoring done"
kill $BACKUP 2>/dev/null

ok=0
for i in 1 2 3 4 5; do
    sync_up && [ "$(pending)" = 0 ] && { ok=1; break; }
    sleep 60
done
if [ $ok = 1 ]; then
    touch $L/ALL_DONE; note "all done; every run verified in the bucket"
    [ $SHUTDOWN = 1 ] && note "powering off"
    sync_up
    [ $SHUTDOWN = 1 ] && sudo shutdown -h now
else
    error "the final backup could not be verified; staying up"
    sync_up
fi
