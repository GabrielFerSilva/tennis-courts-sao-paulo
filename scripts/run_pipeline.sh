#!/usr/bin/env bash
# End to end: from imagery to the estimated number of tennis courts.
#
#   scripts/run_pipeline.sh          demo, a few minutes on a laptop CPU, no GPU
#   scripts/run_pipeline.sh full     rebuild everything: download, train, plan (hours, needs a GPU)
#
# Everything is written to runs/pipeline/<time>/ (log included): the demo changes no tracked
# file and never touches the review in review/.
#
# Variables: PYTHON (interpreter), DEMO_POINT and DEMO_RADIUS (where the demo looks),
# ABLATION=1 (full: also train the Rio-only models), SEEDS (full: "0 1 2"),
# EXTRA_TRAIN_ARGS (full: for a smoke test of download and training, e.g.
# SEEDS=0 EXTRA_TRAIN_ARGS="--limit-tiles 200 --epochs 1"; the review plan is then skipped,
# as it needs the scores of every São Paulo tile).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

MODE=${1:-demo}
case "$MODE" in demo|full) ;; *) echo "usage: $0 [demo|full]" >&2; exit 2 ;; esac
if [ -z "${PYTHON:-}" ]; then
    for p in .env/bin/python .venv/bin/python; do [ -x "$p" ] && PYTHON=$p && break; done
    PYTHON=${PYTHON:-python3}
fi
export TQDM_DISABLE=1  # no progress bars in the log
RUN=runs/pipeline/$(date +%Y%m%d-%H%M%S)-$MODE
mkdir -p "$RUN"
exec > >(tee "$RUN/pipeline.log") 2>&1

FAILED=()
step() {  # step "title" command...
    local title=$1; shift
    echo; echo "=== [$(date +%T)] $title"
    echo "\$ $*"
    "$@"
    local rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "--- ok"
    else
        echo "--- FAILED (exit $rc)"
        FAILED+=("$title")
    fi
    return "$rc"
}
finish() {
    echo
    if [ ${#FAILED[@]} -eq 0 ]; then
        echo "all steps passed | outputs and log in $RUN"
        exit 0
    fi
    echo "failed steps: $(printf '%s; ' "${FAILED[@]}")| log in $RUN"
    exit 1
}

check_env() {
    "$PYTHON" - "$MODE" <<'EOF'
import importlib, platform, sys
names = ["torch", "torchvision", "numpy", "polars", "PIL", "tqdm"]
if sys.argv[1] == "demo":  # only the demo draws figures
    names.append("matplotlib")
print("python", sys.version.split()[0], "|", platform.platform())
for m in map(importlib.import_module, names):
    print(f"  {m.__name__} {m.__version__}")
print("  CUDA available:", importlib.import_module("torch").cuda.is_available())
EOF
}
step "environment" check_env || { echo "install first: pip install -r requirements.txt"; finish; }

demo() {
    local point=${DEMO_POINT:--23.5791,-46.6873} radius=${DEMO_RADIUS:-200}
    local final=(experiments/final/rj_sp-state_seed0 experiments/final/rj_sp-state_seed1
                 experiments/final/rj_sp-state_seed2)

    step "1/4 download imagery and score it with the final models, around $point" \
        "$PYTHON" scripts/predict.py --checkpoint "${final[0]}/best_fp16.pt" "${final[1]}/best_fp16.pt" \
        "${final[2]}/best_fp16.pt" --city sp --around "$point" --radius "$radius" --out "$RUN/predict"

    step "2/4 rebuild the review plan from the final models' scores of all 24,071 tiles" \
        "$PYTHON" scripts/review_courts.py plan --predictions "${final[0]}/predictions.csv" \
        "${final[1]}/predictions.csv" "${final[2]}/predictions.csv" --dir "$RUN/plan" \
        && step "    the rebuilt plan is the one that was reviewed" cmp "$RUN/plan/plan.csv" review/plan.csv

    mkdir -p "$RUN/review"
    cp review/plan.csv review/plan.json "$RUN/review/"
    [ -f review/annotations.jsonl ] && cp review/annotations.jsonl "$RUN/review/"
    step "3/4 estimate the number of courts from the review answers (on a copy of review/)" \
        "$PYTHON" scripts/review_courts.py estimate --dir "$RUN/review"

    step "4/4 redraw the figures" "$PYTHON" scripts/make_plots.py --out "$RUN/figures"
}

full() {
    local seeds=${SEEDS:-0 1 2} city s
    # The OSM courts (the labels) are in git and are not downloaded again: OSM changes every day
    for city in sp rj vinhedo valinhos rio_preto; do
        step "download $city (resumes where it stopped)" \
            "$PYTHON" scripts/download_ortofotos.py download --cidade "$city" || finish
    done
    local common=(--model convnext_tiny --img-size 512 --val-cities rio_preto --test-city sp
                  --ignore-neg-above 0.99 --workers 8)
    local predictions=()
    for s in $seeds; do
        step "train the final model, seed $s" "$PYTHON" scripts/train.py "${common[@]}" \
            --cities rj vinhedo valinhos --seed "$s" --out "$RUN/models/rj_sp-state_seed$s" \
            ${EXTRA_TRAIN_ARGS:-} || finish
        predictions+=("$(ls "$RUN/models/rj_sp-state_seed$s"/*/predictions.csv)")
        if [ "${ABLATION:-0}" = 1 ]; then
            step "train the Rio-only comparison, seed $s" "$PYTHON" scripts/train.py "${common[@]}" \
                --cities rj --seed "$s" --out "$RUN/models/rj_only_seed$s" ${EXTRA_TRAIN_ARGS:-}
        fi
    done
    if [ -n "${EXTRA_TRAIN_ARGS:-}" ]; then
        echo; echo "smoke test (EXTRA_TRAIN_ARGS): review plan skipped"; return
    fi
    step "review plan from the new models" \
        "$PYTHON" scripts/review_courts.py plan --predictions "${predictions[@]}" --dir "$RUN/plan"
    echo
    echo "next, the human step:  $PYTHON scripts/review_courts.py serve --dir $RUN/plan"
    echo "then:                  $PYTHON scripts/review_courts.py estimate --dir $RUN/plan"
}

"$MODE"
finish
