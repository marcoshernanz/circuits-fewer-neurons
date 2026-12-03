#!/bin/bash
# On a GPU instance (repo in ~/repo, HF token in place): score the checkpoints of README.md with N workers, copy the
# scores to the bucket as they come, and shut the instance down. Started by ../public/launch.sh with
# NAME=wd-measure RUN=experiments/measure/run.sh. The instance shuts down MAXMIN minutes after the start whatever happens.
set -uo pipefail
cd ~/repo
R=${R:-experiments/measure}    # another folder with a score.py runs the same way (../optimizers/run.sh)
N=${N:-4}; MAXMIN=${MAXMIN:-140}; DEST=${DEST:-hf://buckets/marcoshernanz/wd-circuit-sparsity/scores/$(basename $R)}   # set DEST to a bucket you can write to
sudo shutdown -h +$MAXMIN
export PATH=$HOME/.local/bin:$HOME/venv/bin:$PATH HF_HUB_ENABLE_HF_TRANSFER=1
export OMP_NUM_THREADS=$((16 / N)) MKL_NUM_THREADS=$((16 / N))    # or N workers with 16 threads each stall on one another
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
[ -x ~/venv/bin/python ] || uv venv -q ~/venv --python 3.12
uv pip install -q -p ~/venv/bin/python -r requirements.txt || { echo "setup" >> ~/ERRORS; }
PY=~/venv/bin/python; HF=~/venv/bin/hf
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
date -u '+%F %T start' >> ~/EVENTS
copy() {   # scores and logs to the bucket; a failure is recorded, not hidden
    [ -d $R/results ] && { $HF sync $R/results $DEST/results >> ~/sync.log 2>&1 || date -u "+%F %T sync of results failed" >> ~/SYNC_ERRORS; }
    mkdir -p ~/logs; cp ~/*.log ~/EVENTS ~/ERRORS ~/SYNC_ERRORS ~/logs/ 2>/dev/null
    $HF sync ~/logs $DEST/logs >> ~/sync.log 2>&1 || date -u '+%F %T sync of logs failed' >> ~/SYNC_ERRORS
}
(while true; do sleep 300; copy; done) & LOOP=$!
PIDS=""
for i in $(seq 0 $((N - 1))); do
    (SHARD=$i/$N TMP_DIR=$HOME/tmp/w$i $PY $R/score.py > ~/worker$i.log 2>&1 || echo "worker $i" >> ~/ERRORS) & PIDS="$PIDS $!"
done
wait $PIDS
date -u '+%F %T workers done' >> ~/EVENTS
TMP_DIR=$HOME/tmp/last $PY $R/score.py > ~/last.log 2>&1 || echo "last pass" >> ~/ERRORS
kill $LOOP; date -u '+%F %T all done' >> ~/EVENTS
mkdir -p $R/results; touch $R/results/ALL_DONE; copy
sudo shutdown -h now
