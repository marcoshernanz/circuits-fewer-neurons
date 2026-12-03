#!/bin/bash
# How the scores of this folder were made on a GPU instance, with the folder copied to ~/w and a virtual environment in
# ~/w/tv: downloads each model of models.txt and scores it with sweep_k50.py and heads_k50.py.
cd ~/w; export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=~/w/hfhome KEEP=1
(grep -E '1B-20BT-weightdecay[0-9.]+-seed42$' models.txt; grep 0.5B models.txt; grep -v -E '1B-20BT-weightdecay[0-9.]+-seed42$|0.5B' models.txt) > order.txt
mkdir -p marks logs
( for m in $(cat order.txt); do tv/bin/python -c "from huggingface_hub import snapshot_download as s; s('$m', cache_dir='/home/ubuntu/w/hf', allow_patterns=['*.json','*.safetensors','tokenizer.model'])" && touch marks/$(echo $m|tr / _); done; echo prefetch done ) > logs/pre.log 2>&1 &
loop() { for m in $(cat order.txt); do while [ ! -e marks/$(echo $m|tr / _) ]; do sleep 5; done; tv/bin/python $1 $2 /home/ubuntu/w/hf $m; done; echo "$1 done"; }
loop sweep_k50.py logs/sva.json > logs/sva.out 2>&1 &
loop heads_k50.py logs/heads.json > logs/heads.out 2>&1 &
wait
