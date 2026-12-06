#!/bin/bash
# Smoke test (about 10 minutes): GPUs, offline model loading, bfloat16 inference on 32 validation
# problems over 4 GPUs, and 5 LoRA training steps if the fine-tuning data is in the repo.
# Submit with `make -C cluster smoke`; runs from cluster/.
set -eo pipefail

nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, transformers, peft, lightning; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| lightning', lightning.__version__)"
test -f "$GEMMA_DIR/config.json" || { echo "Gemma not found at $GEMMA_DIR; run make -C cluster data"; exit 1; }

bash jobs/infer.sh gemma pot val "" smoke 32

if [[ -f ../results/sft/train.jsonl ]]; then
    bash jobs/train.sh --max-steps 5 --output-dir "$HW4_RESULTS/lora/smoke" --skip-eval
else
    echo "No results/sft/train.jsonl yet: skipping the training check."
fi
echo "All required checks passed."
