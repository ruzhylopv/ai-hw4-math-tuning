# HW4 on JUPITER

Fine-tuning and fast inference on JUPITER's GH200 nodes (4 GPUs, 96 GB each, native bfloat16).
Ported from HW3's `cluster/` folder. Kaggle (`kaggle/`) stays the fallback.

All cluster files live under one folder on scratch, `$HW4_ROOT = /e/scratch/e-dev-2026d09-075/$USER/ai-hw4/`:

| Folder | Contents |
|---|---|
| `repo/` | this git repo |
| `venv/` | Python env on top of the `PyTorch/2.9.1` module |
| `cache/` | Hugging Face, pip and kagglehub caches |
| `data/` | `train.csv`, `test.csv`, `sample_submission.csv` |
| `models/gemma-3-4b-it` | link to Gemma 3 4B-it from Kaggle Models |
| `runs/<job_id>/` | outputs of each job (`results/raw/*.jsonl`, LoRA adapters, logs) |
| `logs/` | Slurm logs |
| `usage_log.tsv` | one row per job (date, purpose, runtime, node-hours) |

Scratch deletes files older than 90 days. The small results are copied back with `make -C cluster pull`.

## First-time setup

The Kaggle token is already on JUPITER from HW3 (`~/.kaggle/access_token`). Gemma's license must be
accepted on Kaggle (done). On the JUPITER login node:

```bash
mkdir -p /e/scratch/e-dev-2026d09-075/$USER/ai-hw4 && cd $_
git clone https://github.com/ruzhylopv/ai-hw4-math-tuning.git repo
cd repo
make -C cluster env     # Python env (a few minutes)
make -C cluster data    # data + Gemma, MamayLM, Qwen3-4B weights
make -C cluster smoke   # short GPU job; prints the job id
```

The smoke test passes if its log ends with `All required checks passed.`

## Everyday commands

| Where | Command | What it does |
|---|---|---|
| login node | `git pull` | get new code and data |
| login node | `make -C cluster teacher` | Qwen3-4B solutions for the training pool (fine-tuning data) |
| login node | `make -C cluster baseline` | prompting baseline in bfloat16 on the 306 validation problems |
| login node | `make -C cluster train` | LoRA fine-tuning (option A) + validation of the adapter |
| login node | `make -C cluster sweep` | LoRA rank / epochs sweep, each config scored on validation |
| login node | `make -C cluster test TRAIN_JOB=<id> [NAME=<config>]` | a fine-tuned model from that job on `test.csv` |
| login node | `make -C cluster submit PURPOSE="..." CMD="..."` | any command as a GPU job |
| login node | `make -C cluster watch JOB=<id>` | waits in the queue, then follows the log |
| login node | `make -C cluster jobs` / `usage` | your jobs / node-hours so far |
| laptop | `make -C cluster pull` | copy run outputs to `cluster/runs/` (git-ignored) |

A job is billed for the whole node (4 GPUs) whatever it uses, so every job uses all 4: inference runs
one quarter of the problems per GPU, training runs DDP over the 4 GPUs.

## Notes

- Compute nodes have no internet; all downloads happen in `make data` on the login node.
- Test predictions stay in `cluster/runs/` on the laptop, never in git (sharing predictions gives 0 points).
- The teacher (Qwen3-4B) only ever sees the training pool, never validation or test problems.
