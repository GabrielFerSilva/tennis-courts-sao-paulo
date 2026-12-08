#!/usr/bin/env bash
# Hyperparameter search around the final model, and a first SatlasPretrain run, on one GPU.
#
# Every run uses the final model's setup: train on Rio, Vinhedo and Valinhos, validate on São José
# do Rio Preto, test on São Paulo (never trained on), seed 0. A variant is chosen only by its
# validation AP. The three seeds of the final model give 0.787-0.798, so a variant must beat
# about 0.80 clearly to mean something.
#
# Two lanes run side by side on GPU $GPU (two ConvNeXt jobs fit in 32 GB, three did not):
#   lane satlas: Swin-V2-B pretrained on aerial images (SatlasPretrain). Batch 8: at batch 16 it
#                takes 26 GB and does not fit next to a ConvNeXt job (10 GB)
#   lane hp:     ConvNeXt-Tiny with one change each
# A run succeeded if its folder has a metrics.json; the exit code is logged right after the run.
#
# Usage on the training machine, from the repository root:  nohup experiments/hp_search/queue.sh &
set -u
cd "$(dirname "$0")/../.." || exit 1
GPU=${GPU:-1}
OUT=runs/hp_search
mkdir -p "$OUT"
LOG=$OUT/queue.log
PY=.venv/bin/python
BASE=(--img-size 512 --cities rj vinhedo valinhos --val-cities rio_preto --test-city sp
      --ignore-neg-above 0.99 --seed 0 --workers 8)

run() {  # run name extra-args...
    local name=$1; shift
    echo "[$(date '+%d %H:%M:%S')] start $name: $*" >> "$LOG"
    CUDA_VISIBLE_DEVICES=$GPU TQDM_DISABLE=1 "$PY" scripts/train.py "${BASE[@]}" "$@" \
        --out "$OUT/$name" > "$OUT/$name.log" 2>&1
    local rc=$?
    echo "[$(date '+%d %H:%M:%S')] end $name (exit $rc, metrics.json: $(ls "$OUT/$name"/*/metrics.json >/dev/null 2>&1 && echo yes || echo no))" >> "$LOG"
}

lane_satlas() {
    run satlas_swinb_aerial --model satlas_swinb_aerial --batch-size 8
}

lane_hp() {
    run lr_5e-5        --model convnext_tiny --lr 5e-5
    run lr_2e-4        --model convnext_tiny --lr 2e-4
    run pos_frac_0.5   --model convnext_tiny --pos-frac 0.5
    run weight_decay_0.05 --model convnext_tiny --weight-decay 0.05
    run no_ignore      --model convnext_tiny --ignore-neg-above 1
}

echo "[$(date '+%d %H:%M:%S')] queue start on GPU $GPU" >> "$LOG"
lane_satlas &
sleep 120  # let the first job allocate its memory before the second starts
lane_hp &
wait
echo "[$(date '+%d %H:%M:%S')] queue finished" >> "$LOG"
