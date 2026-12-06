#!/bin/bash
# LoRA fine-tuning of Gemma-3-4B-it in bfloat16 on all 4 GPUs (option A: CE on verified teacher
# solutions), then the adapter on the 306 validation problems. Submit with `make -C cluster train`;
# runs from cluster/. Extra arguments go to train_lora.py; --skip-eval skips the validation run.
set -eo pipefail

OUTPUT_DIR=$HW4_RESULTS/lora/option-a
EVALUATE=1
TRAIN_ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --output-dir) OUTPUT_DIR=$2; shift 2 ;;
        --skip-eval) EVALUATE=0; shift ;;
        *) TRAIN_ARGS+=("$1"); shift ;;
    esac
done

python ../src/train_lora.py \
    --base-model "$GEMMA_DIR" \
    --train-file ../results/sft/train.jsonl \
    --holdout-file ../results/sft/holdout.jsonl \
    --output-dir "$OUTPUT_DIR" \
    --compute-dtype bfloat16 --devices 4 \
    "${TRAIN_ARGS[@]}"

if [[ $EVALUATE -eq 1 ]]; then
    bash jobs/infer.sh gemma pot val "$OUTPUT_DIR/best" lora-option-a
fi
