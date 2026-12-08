#!/usr/bin/env bash
# Usage: lane.sh <gpu> <ignore-neg-above>:<seed> ...
# Runs the given configurations one after another on one GPU, all on the split of seed 0.
cd ~/tennis-courts-sao-paulo || exit 1
gpu=$1; shift
for cfg in "$@"; do
    ign=${cfg%%:*}; seed=${cfg##*:}
    name="ign${ign}_seed${seed}"
    echo "[$(date +%T)] GPU $gpu: starting $name"
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -u scripts/train.py --img-size 256 --ignore-neg-above "$ign" \
        --seed "$seed" --split-seed 0 --workers 12 --out "runs/seeds/$name" > "runs/seeds/$name.log" 2>&1
    echo "[$(date +%T)] GPU $gpu: $name finished with exit code $?"
done
