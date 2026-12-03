#!/bin/bash
# As run_wd.sh, for confound.py: the generic baseline of each model of models.txt.
cd ~/w; export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=~/w/hfhome
(grep -E '1B-20BT-weightdecay[0-9.]+-seed42$' models.txt; grep 0.5B models.txt; grep -v -E '1B-20BT-weightdecay[0-9.]+-seed42$|0.5B' models.txt) > order.txt
mkdir -p marks logs
( for m in $(cat order.txt); do tv/bin/python -c "from huggingface_hub import snapshot_download as s; s('$m', cache_dir='/home/ubuntu/w/hf', allow_patterns=['*.json','*.safetensors','tokenizer.model'])" && touch marks/$(echo $m|tr / _); done; echo prefetch done ) > logs/pre.log 2>&1 &
for m in $(cat order.txt); do while [ ! -e marks/$(echo $m|tr / _) ]; do sleep 5; done; tv/bin/python confound.py logs/conf.json /home/ubuntu/w/hf $m; done; echo "confound done"
