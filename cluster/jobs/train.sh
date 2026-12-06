#!/bin/bash
# LoRA fine-tuning of Gemma-3-4B-it in bfloat16 on all 4 GPUs (CE on verified teacher solutions),
# then the adapter on the 306 validation problems. Submit with `make -C cluster train`; runs from
# cluster/. Options: --name NAME (adapter folder and result tag, default option-a), --skip-eval;
# everything else goes to train_lora.py (e.g. --lora-rank 64 --epochs 3).
set -eo pipefail

NAME=option-a
OUTPUT_DIR=""
EVALUATE=1
TRAIN_ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --name) NAME=$2; shift 2 ;;
        --output-dir) OUTPUT_DIR=$2; shift 2 ;;
        --skip-eval) EVALUATE=0; shift ;;
        *) TRAIN_ARGS+=("$1"); shift ;;
    esac
done
OUTPUT_DIR=${OUTPUT_DIR:-$HW4_RESULTS/lora/$NAME}

python ../src/train_lora.py \
    --base-model "$GEMMA_DIR" \
    --train-file ../results/sft/train.jsonl \
    --holdout-file ../results/sft/holdout.jsonl \
    --output-dir "$OUTPUT_DIR" \
    --compute-dtype bfloat16 --devices 4 \
    "${TRAIN_ARGS[@]}"

if [[ $EVALUATE -eq 1 ]]; then
    bash jobs/infer.sh gemma pot val "$OUTPUT_DIR/best" "lora-$NAME"
fi
