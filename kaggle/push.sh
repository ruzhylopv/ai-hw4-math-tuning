#!/usr/bin/env bash
# Upload the repo code as the private dataset ruzhylopv/hw4-math-src, then push
# and run the kernel on Kaggle (T4 x2). Usage: kaggle/push.sh [message]
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE=${KAGGLE:-.venv/bin/kaggle}
DS=kaggle/.dataset
rm -rf "$DS" && mkdir -p "$DS"
cp src/*.py data/val_ids.txt "$DS"/
# fine-tuning data, once built locally by src/build_sft_dataset.py
if [ -f results/sft/train.jsonl ]; then
  cp results/sft/train.jsonl "$DS"/sft_train.jsonl
  cp results/sft/holdout.jsonl "$DS"/sft_holdout.jsonl
fi
cat > "$DS/dataset-metadata.json" <<JSON
{"title": "hw4-math-src", "id": "ruzhylopv/hw4-math-src", "licenses": [{"name": "CC0-1.0"}]}
JSON
if $KAGGLE datasets status ruzhylopv/hw4-math-src >/dev/null 2>&1; then
  $KAGGLE datasets version -p "$DS" -m "${1:-update}" -q
else
  $KAGGLE datasets create -p "$DS" -q
fi
until [ "$($KAGGLE datasets status ruzhylopv/hw4-math-src 2>/dev/null)" = "ready" ]; do sleep 10; done
$KAGGLE kernels push -p kaggle --accelerator NvidiaTeslaT4
