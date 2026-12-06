#!/bin/bash
# Teacher data on all 4 GPUs: Qwen3-4B (bfloat16, non-thinking) writes 4 verified Python solutions
# per training-pool problem, a quarter of the pool per GPU. Never sees validation or test problems.
# Submit with `make -C cluster teacher`; runs from cluster/. Copy the shard files to
# results/teacher/ on the laptop, then run src/build_sft_dataset.py there.
set -eo pipefail
GPUS=4

pids=()
for gpu in $(seq 0 $((GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=$gpu python ../src/teacher_generate.py --shard "$gpu/$GPUS" \
        --dtype bfloat16 --problems-per-batch 32 > "$RUN_DIR/teacher_gpu$gpu.log" 2>&1 &
    pids+=($!)
done

status=0
for gpu in "${!pids[@]}"; do
    if ! wait "${pids[$gpu]}"; then
        echo "GPU $gpu failed; last lines of its log:"
        tail -n 30 "$RUN_DIR/teacher_gpu$gpu.log"
        status=1
    fi
done
for gpu in $(seq 0 $((GPUS - 1))); do tail -n 2 "$RUN_DIR/teacher_gpu$gpu.log"; done
exit $status
