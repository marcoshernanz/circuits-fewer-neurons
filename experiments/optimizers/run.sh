#!/bin/bash
# On a GPU instance: score.py of this folder with four workers, scores to the bucket (scores/optimizers), then shut down.
# The steps are those of ../measure/run.sh. Started by ../public/launch.sh with NAME=wd-optim RUN=experiments/optimizers/run.sh.
R=experiments/optimizers MAXMIN=${MAXMIN:-120} exec bash ~/repo/experiments/measure/run.sh
