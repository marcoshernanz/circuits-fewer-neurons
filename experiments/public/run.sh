#!/bin/bash
# On a GPU instance (repo in ~/repo, HF token in place): score the public learning-rate grid with N workers, copy the
# scores to the bucket as they come (DEST; set it to a bucket you can write to), and shut the instance down. Started by launch.sh.
#   1. evolm-0.5B-10BT again, into results_bf16: it was first scored in float32 on an Apple M4, and the GPU scores in bf16.
#   2. the 27 OLMo-2 models, N at a time; then one pass over what a failed worker left.
# The instance shuts down MAXMIN minutes after the start whatever happens (shutdown terminates it).
set -uo pipefail
cd ~/repo
N=${N:-3}; MAXMIN=${MAXMIN:-480}; DEST=${DEST:-hf://buckets/marcoshernanz/wd-circuit-sparsity/scores/public}
sudo shutdown -h +$MAXMIN
export PATH=$HOME/.local/bin:$PATH HF_HUB_ENABLE_HF_TRANSFER=1
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
[ -x ~/venv/bin/python ] || uv venv -q ~/venv --python 3.12
uv pip install -q -p ~/venv/bin/python -r requirements.txt || { echo "setup" >> ~/ERRORS; }
PY=~/venv/bin/python; HF=~/venv/bin/hf; R=experiments/public
$PY -c "from datasets import load_dataset; load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='validation')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
date -u '+%F %T start' >> ~/EVENTS
copy() {   # scores and logs to the bucket; a failure is recorded, not hidden
    for d in results results_bf16; do
        [ -d $R/$d ] && { $HF sync $R/$d $DEST/$d >> ~/sync.log 2>&1 || date -u "+%F %T sync of $d failed" >> ~/SYNC_ERRORS; }
    done
    mkdir -p ~/logs; cp ~/*.log ~/EVENTS ~/ERRORS ~/SYNC_ERRORS ~/logs/ 2>/dev/null
    $HF sync ~/logs $DEST/logs >> ~/sync.log 2>&1 || date -u '+%F %T sync of logs failed' >> ~/SYNC_ERRORS
}
OUT=$PWD/$R/results_bf16 TMP_DIR=$HOME/tmp/p $PY $R/score_public.py 'evolm-0.5B-10BT$' > ~/precision.log 2>&1 || echo "precision" >> ~/ERRORS
date -u '+%F %T precision done' >> ~/EVENTS; copy
(while true; do sleep 300; copy; done) & LOOP=$!
PIDS=""
for i in $(seq 0 $((N - 1))); do
    (SHARD=$i/$N TMP_DIR=$HOME/tmp/w$i $PY $R/score_public.py 'OLMo' > ~/worker$i.log 2>&1 || echo "worker $i" >> ~/ERRORS) & PIDS="$PIDS $!"
done
wait $PIDS
date -u '+%F %T workers done' >> ~/EVENTS
TMP_DIR=$HOME/tmp/last $PY $R/score_public.py 'OLMo' > ~/last.log 2>&1 || echo "last pass" >> ~/ERRORS
kill $LOOP; date -u '+%F %T all done' >> ~/EVENTS
touch $R/results/ALL_DONE; copy
sudo shutdown -h now
