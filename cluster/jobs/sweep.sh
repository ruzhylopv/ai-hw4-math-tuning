#!/bin/bash
# LoRA sweep: more epochs and a larger rank than option-a (rank 16, 2 epochs, val 0.990).
# Each config is trained, then scored on the 306 validation problems; compare the accuracy
# lines and each config's best holdout loss (results/lora/<name>/logs). Runs from cluster/.
set -eo pipefail

bash jobs/train.sh --name r16-e3 --lora-rank 16 --epochs 3
bash jobs/train.sh --name r64-e2 --lora-rank 64 --epochs 2
bash jobs/train.sh --name r64-e3 --lora-rank 64 --epochs 3

python ../src/report_accuracy.py --raw-dir "$HW4_RESULTS/raw"
grep -h "saved adapter" "$HW4_LOGS/sweep-$SLURM_JOB_ID.out" || true
