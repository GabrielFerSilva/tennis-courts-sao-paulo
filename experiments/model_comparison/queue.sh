#!/usr/bin/env bash
# Usage: nohup runs/models/queue.sh [parallel jobs] [gpu] &
# Trains every model / image size / seed on the same split (split seed 0), a few jobs at a time.
cd ~/tennis-courts-sao-paulo || exit 1
export CUDA_VISIBLE_DEVICES=${2:-1}

job() {  # job <name> <train.py args...>
    name=$1; shift
    if compgen -G "runs/models/$name/*/metrics.json" > /dev/null; then echo "$name already done"; return; fi
    echo "[$(date '+%d %T')] start $name"
    .venv/bin/python -u scripts/train.py --split-seed 0 --ignore-neg-above 0.99 --workers 8 \
        --out "runs/models/$name" "$@" > "runs/models/$name.log" 2>&1
    echo "[$(date '+%d %T')] end $name (exit $?)"
}
export -f job

list() {  # one line per job, most important first
    for cfg in resnet18:256 resnet18:512 convnext_tiny:512 mobilenet_v3_large:512 resnet50:512; do
        for s in 0 1 2; do echo "${cfg%:*}_${cfg#*:}_seed$s --model ${cfg%:*} --img-size ${cfg#*:} --seed $s"; done
    done
    echo "part11_resnet18_256_test-rj --model resnet18 --img-size 256 --seed 0 --test-city rj"
    for m in convnext_tiny mobilenet_v3_large resnet50; do
        for s in 0 1 2; do echo "${m}_256_seed$s --model $m --img-size 256 --seed $s"; done
    done
}
list | xargs -P "${1:-3}" -I{} bash -c 'job {}'
echo "[$(date '+%d %T')] queue finished"
