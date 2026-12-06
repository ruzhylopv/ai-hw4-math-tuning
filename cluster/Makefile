# HW4 on JUPITER (4x GH200 per node). Run from the repo root as `make -C cluster <target>`.
.PHONY: env data smoke teacher baseline train sweep test submit watch jobs usage pull

ACCOUNT := e-dev-2026d09-075

# ---- JUPITER login node -------------------------------------------------

# One-time: create the Python env (venv on top of the PyTorch module).
env:
	bash setup_env.sh

# One-time: competition data + Gemma (Kaggle Models) + MamayLM and Qwen3-4B (Hugging Face).
data:
	bash download.sh

# Short GPU job: GPUs, offline model load, bfloat16 inference on 32 problems, 5 training steps.
smoke:
	JOB_TIME=00:20:00 JOB_NAME=smoke bash submit.sh "smoke test" bash jobs/smoke.sh

# Teacher data: Qwen3-4B writes verified Python solutions for the 1,220 training-pool problems.
teacher:
	JOB_TIME=00:45:00 JOB_NAME=teacher bash submit.sh "teacher: qwen3-4b on the training pool" bash jobs/teacher.sh

# Prompting baseline (Gemma, Python code, 0 and 3 examples) in bfloat16 on the 306 validation problems.
baseline:
	JOB_TIME=00:30:00 JOB_NAME=baseline bash submit.sh "baseline: gemma pot, pot_fewshot, bf16" bash jobs/baseline.sh

# LoRA fine-tuning (option A) + the adapter on the 306 validation problems.
train:
	JOB_TIME=$(or $(JOB_TIME),02:00:00) JOB_NAME=train bash submit.sh "train: LoRA option A + val" bash jobs/train.sh

# LoRA sweep: rank 16 x 3 epochs, rank 64 x 2 and x 3 epochs, each scored on validation (~45 min).
sweep:
	JOB_TIME=02:00:00 JOB_NAME=sweep bash submit.sh "sweep: LoRA rank and epochs" bash jobs/sweep.sh

# The fine-tuned model on test.csv: make -C cluster test TRAIN_JOB=<job id> [NAME=<config, default option-a>]
# The adapter path is built from the job id and checked before anything is submitted.
test:
	@test -n "$(TRAIN_JOB)" || { echo 'usage: make -C cluster test TRAIN_JOB=<train job id>'; exit 1; }
	@bash -c 'source env.sh && adapter=$$HW4_RUNS/$(TRAIN_JOB)/results/lora/$(or $(NAME),option-a)/best && \
		{ test -f $$adapter/adapter_config.json || { echo "no adapter at $$adapter"; exit 1; }; } && \
		JOB_TIME=00:45:00 JOB_NAME=test bash submit.sh "test: gemma pot + LoRA $(or $(NAME),option-a) from job $(TRAIN_JOB)" \
			bash jobs/infer.sh gemma pot test $$adapter lora-$(or $(NAME),option-a)'

# Any command as a GPU job (runs from cluster/), e.g.
#   make -C cluster submit PURPOSE="..." CMD="bash jobs/infer.sh mamay pot val" [JOB_TIME=02:00:00]
submit:
	@test -n "$(PURPOSE)" -a -n "$(CMD)" || \
		{ echo 'usage: make -C cluster submit PURPOSE="..." CMD="..." [JOB_TIME=hh:mm:ss]'; exit 1; }
	JOB_TIME=$(or $(JOB_TIME),01:00:00) bash submit.sh "$(PURPOSE)" $(CMD)

# Follow a job: waits while it is queued, then shows its log until it ends (Ctrl-C stops watching only).
watch:
	@test -n "$(JOB)" || { echo 'usage: make -C cluster watch JOB=<job_id>'; exit 1; }
	@bash watch.sh $(JOB)

# Your queued and running jobs.
jobs:
	squeue --me

# Usage log of all HW4 jobs so far.
usage:
	@bash -c 'source env.sh && column -t -s "$$(printf "\t")" "$$HW4_ROOT/usage_log.tsv"'

# ---- Laptop -------------------------------------------------------------

# Copy the small run outputs (results, logs, configs) to cluster/runs/; model weights stay on scratch.
# cluster/runs/ is git-ignored: it holds test predictions, which must not go into the public repo.
JUPITER ?= jupiter
pull:
	@remote=$$(ssh $(JUPITER) 'echo /e/scratch/$(ACCOUNT)/$$USER/ai-hw4/runs') && \
	rsync -av --exclude '*.safetensors' --exclude '*.bin' --exclude '*.pt' \
		"$(JUPITER):$$remote/" runs/
