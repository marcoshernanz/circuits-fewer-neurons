#!/bin/bash
# Score every saved checkpoint of a run with the SVA, IOI/induction and generic-baseline k50 pipelines.
# Usage: score.sh RUN_DIR   (results go to RUN_DIR/{sva,heads,conf}.json; already-scored checkpoints are skipped)
set -euo pipefail
RUN=$1; PY=~/venv/bin/python; S=pilots/public-sweeps
CK=$(ls -d $RUN/ckpt/step* | sort -V)
$PY $S/sweep_k50.py $RUN/sva.json /tmp/hfc $CK
$PY $S/heads_k50.py $RUN/heads.json /tmp/hfc $CK
$PY $S/confound.py $RUN/conf.json /tmp/hfc $CK
