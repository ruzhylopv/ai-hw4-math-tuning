#!/bin/bash
# Prompting baseline in bfloat16 on the GH200s, so the fine-tuned model is compared on the same
# hardware and precision (the Kaggle numbers were float32 on T4s). Runs from cluster/.
set -eo pipefail

bash jobs/infer.sh gemma pot,pot_fewshot val
