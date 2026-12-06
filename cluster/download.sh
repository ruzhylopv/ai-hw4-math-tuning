#!/bin/bash
# Download the competition data and the model weights. Run on the login node (compute nodes have
# no internet):
#
#   make -C cluster data
#
# Needs your Kaggle token at ~/.kaggle/access_token (already there from HW3) and the Gemma license
# accepted on Kaggle. Safe to re-run.
set -eo pipefail

CLUSTER_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$CLUSTER_DIR/env.sh"
export HF_HUB_OFFLINE=0

python - <<'PY'
import os
import shutil
from pathlib import Path

import kagglehub
from huggingface_hub import snapshot_download

COMPETITION = "ukrainian-school-math-slm-hw4-ucu-ai-2026"
FILES = ["train.csv", "test.csv", "sample_submission.csv"]
# Gated on Hugging Face, open on Kaggle Models once the license is accepted.
GEMMA_KAGGLE = "google/gemma-3/transformers/gemma-3-4b-it"
# MamayLM: the second allowed model. Qwen3-4B: the teacher (training data only, never test problems).
HF_MODELS = ["INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0", "Qwen/Qwen3-4B"]
WEIGHT_PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"]

src = Path(kagglehub.competition_download(COMPETITION))
dst = Path(os.environ["HW4_DATA"])
dst.mkdir(parents=True, exist_ok=True)
for name in FILES:
    shutil.copy2(src / name, dst / name)
    print(f"data:  {dst / name}")

gemma = Path(kagglehub.model_download(GEMMA_KAGGLE))
link = Path(os.environ["GEMMA_DIR"])
link.parent.mkdir(parents=True, exist_ok=True)
link.unlink(missing_ok=True)
link.symlink_to(gemma)
print(f"model: {GEMMA_KAGGLE} -> {link} -> {gemma}")

for repo_id in HF_MODELS:
    path = snapshot_download(repo_id, allow_patterns=WEIGHT_PATTERNS)
    print(f"model: {repo_id} -> {path}")
PY
