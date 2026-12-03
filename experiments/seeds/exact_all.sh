#!/bin/bash
# Exact-ranking SVA k50 (exact_k50.py) over the late window, steps 3,500-4,768, for every finished run on the instance.
# Already-scored checkpoints are skipped, so it can be run again as more runs finish. Run from anywhere on the instance.
cd ~/repo
for d in ~/runs/s*_wd*; do
  [ -f $d/DONE ] || [ -f $d/PILOT ] || continue
  specs=""
  for s in 3500 3750 4000 4250 4500 4768; do [ -f $d/ckpt/step$s/train_state.json ] && specs="$specs $d/ckpt/step$s"; done
  ~/venv/bin/python experiments/seeds/exact_k50.py $d/exact_pp.json $specs >> ~/runs/exact.out 2>&1 || echo "$(date -u '+%F %T') exact_k50 failed on $d" >> ~/runs/ERRORS
done
echo finished $(date -u) >> ~/runs/exact.out
