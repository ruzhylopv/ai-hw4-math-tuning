#!/bin/bash
# Inference on all 4 GPUs: each GPU runs a quarter of the problems with one full bfloat16 copy of
# the model, then the quarters are merged into one file per strategy. Runs from cluster/.
#
#   bash jobs/infer.sh <model> <strategies> <split> [adapter dir] [tag] [limit]
#   bash jobs/infer.sh gemma pot,pot_fewshot val
#   bash jobs/infer.sh gemma pot test "$HW4_RUNS/<job>/results/lora/option-a/best" lora-a
set -eo pipefail

MODEL=$1
STRATEGIES=$2
SPLIT=$3
ADAPTER=${4:-}
TAG=${5:-}
LIMIT=${6:-0}
GPUS=4
BATCH_SIZE=${BATCH_SIZE:-64}  # a GH200 has 96 GB; a bfloat16 4B model takes about 9 GB

case $MODEL in
    gemma) model_path=$GEMMA_DIR ;;
    gemma12) model_path=$GEMMA12_DIR ;;
    mamay12) model_path=$MAMAY12_DIR ;;
    mamay27) model_path=$MAMAY27_DIR ;;
    *) model_path="" ;;  # mamay: Hugging Face cache
esac

pids=()
for gpu in $(seq 0 $((GPUS - 1))); do
    args=(--model "$MODEL" --strategies "$STRATEGIES" --split "$SPLIT" --dtype bfloat16
          --batch-size "$BATCH_SIZE" --shard "$gpu/$GPUS" --limit "$LIMIT")
    [[ -n $model_path ]] && args+=(--model-path "$model_path")
    [[ -n $ADAPTER ]] && args+=(--adapter "$ADAPTER")
    [[ -n $TAG ]] && args+=(--tag "$TAG")
    CUDA_VISIBLE_DEVICES=$gpu python ../src/infer_hf.py "${args[@]}" > "$RUN_DIR/infer_gpu$gpu.log" 2>&1 &
    pids+=($!)
done

status=0
for gpu in "${!pids[@]}"; do
    if ! wait "${pids[$gpu]}"; then
        echo "GPU $gpu failed; last lines of its log:"
        tail -n 30 "$RUN_DIR/infer_gpu$gpu.log"
        status=1
    fi
done
grep -h '^\[' "$RUN_DIR"/infer_gpu*.log || true  # per-strategy accuracy lines
[[ $status -eq 0 ]] || exit 1

python ../src/merge_shards.py --raw-dir "$HW4_RESULTS/raw" --shards "$GPUS"
[[ $SPLIT == val ]] && python ../src/report_accuracy.py --raw-dir "$HW4_RESULTS/raw"
exit 0
