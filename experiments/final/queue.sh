#!/usr/bin/env bash
# Usage: setsid nohup runs/final/queue.sh [parallel jobs] [gpu] >> runs/final/queue.log 2>&1 &
# Final model: São Paulo is never seen. Trains on Rio (+ SP-state cities), picks the checkpoint
# and threshold on São José do Rio Preto, tests on the whole city of São Paulo. The rj-only runs
# are the ablation: same model and validation, without the SP-state cities.
# ConvNeXt-Tiny at 512 px takes about 11.7 GB of GPU memory per run: a 32 GB V100 fits two, not three.
cd ~/tennis-courts-sao-paulo || exit 1
export CUDA_VISIBLE_DEVICES=${2:-1}

job() {  # job <name> <train.py args...>
    name=$1; shift
    if compgen -G "runs/final/$name/*/metrics.json" > /dev/null; then echo "$name already done"; return; fi
    echo "[$(date '+%d %T')] start $name"
    .venv/bin/python -u scripts/train.py --model convnext_tiny --img-size 512 --val-cities rio_preto \
        --test-city sp --ignore-neg-above 0.99 --workers 8 --out "runs/final/$name" "$@" \
        > "runs/final/$name.log" 2>&1
    rc=$?  # read before anything else runs: $(date) would reset it
    echo "[$(date '+%d %T')] end $name (exit $rc)"
}
export -f job

list() {
    for s in 0 1 2; do echo "rj_sp-state_seed$s --cities rj vinhedo valinhos --seed $s"; done
    for s in 0 1 2; do echo "rj_only_seed$s --cities rj --seed $s"; done
}
list | xargs -P "${1:-2}" -I{} bash -c 'job {}'
echo "[$(date '+%d %T')] queue finished"
