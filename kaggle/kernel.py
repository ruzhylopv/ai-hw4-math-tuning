# Kaggle kernel for HW4: inference, prompting and teacher data (GPU T4 x2, internet on).
#
# Inputs: the competition data, the private dataset `hw4-math-src` (src/*.py and
# data/val_ids.txt from the GitHub repo) and Gemma 3 4B-it from Kaggle Models.
# MamayLM is downloaded from Hugging Face.
#
# Models run with Hugging Face transformers in float32, split over both T4s.
# float32 represents the bfloat16 weights exactly and avoids Gemma 3's float16
# overflow; the T4 has no bfloat16. (vLLM does not work here: its attention kernels
# need more shared memory than a T4 has for Gemma 3's head size of 256.)
#
# SESSION picks what this run does, kept well under Kaggle's 12-hour limit:
#   "teacher":   Qwen3-4B writes verified Python solutions for the training pool,
#                one half of the pool per GPU (results/teacher/*.jsonl).
#   "train":     LoRA fine-tuning of Gemma on the verified teacher solutions
#                (precision probe, training, validation of the adapter).
#   "inference": the JOBS below in order; SUBMISSION names the test job whose
#                predictions become submission.csv.

SESSION = "teacher"
TEACHER_ID = "Qwen/Qwen3-4B"
# float16 is 8x faster on a T4 but may overflow in Gemma 3; the probe tries it first
# and falls back to float32 if the loss goes non-finite.
COMPUTE_DTYPES_TO_TRY = ("float16", "float32")
PROBE_STEPS = 20
ADAPTER_NAME = "option-a"

import glob
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass


@dataclass
class Job:
    model: str
    strategies: list[str]
    split: str


JOBS = [
    Job("gemma", ["pot"], "test"),
    Job("gemma", ["cot_fewshot", "pot_fewshot"], "val"),
    Job("mamay", ["cot_fewshot", "pot_fewshot"], "val"),
]
SUBMISSION = ("gemma", "pot")

WORK_DIR = "/kaggle/working"
RAW_DIR = f"{WORK_DIR}/results/raw"
MAMAY_HF_ID = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
TEST_SIZE = 3561
BATCH_SIZE = 16
STARTED = time.time()


@dataclass
class KaggleInputs:
    data_dir: str
    val_ids_file: str
    source_dir: str
    gemma_dir: str


def log(message: str) -> None:
    print(f"[{(time.time() - STARTED) / 60:5.1f} min] {message}", flush=True)


def find_input_files(name: str) -> list[str]:
    return sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))


def locate_inputs() -> KaggleInputs:
    """Find the mounted inputs; fail loudly if Gemma is not attached."""
    gemma_configs = [path for path in find_input_files("config.json") if "gemma-3" in path.lower()]
    if not gemma_configs:
        raise SystemExit("Gemma 3 from Kaggle Models is not mounted; check the model license")
    return KaggleInputs(
        data_dir=os.path.dirname(find_input_files("train.csv")[0]),
        val_ids_file=find_input_files("val_ids.txt")[0],
        source_dir=os.path.dirname(find_input_files("infer_hf.py")[0]),
        gemma_dir=os.path.dirname(gemma_configs[0]),
    )


def print_environment() -> None:
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
    import torch
    import transformers

    log(f"torch {torch.__version__}, transformers {transformers.__version__}")


def copy_source(inputs: KaggleInputs) -> None:
    os.makedirs(f"{WORK_DIR}/src", exist_ok=True)
    for path in glob.glob(f"{inputs.source_dir}/*.py"):
        shutil.copy(path, f"{WORK_DIR}/src/")


def runner_environment(inputs: KaggleInputs) -> dict[str, str]:
    environment = dict(os.environ)
    environment["HW4_DATA"] = inputs.data_dir
    environment["HW4_VAL_IDS"] = inputs.val_ids_file
    environment["HW4_RESULTS"] = f"{WORK_DIR}/results"
    environment["CUDA_VISIBLE_DEVICES"] = "0,1"
    environment["TOKENIZERS_PARALLELISM"] = "false"
    return environment


def download_teacher() -> None:
    """Download once up front so the two GPU processes do not fetch it at the same time."""
    from huggingface_hub import snapshot_download

    snapshot_download(TEACHER_ID)
    log(f"downloaded {TEACHER_ID}")


def launch_teacher_shard(inputs: KaggleInputs, gpu: int) -> subprocess.Popen:
    environment = dict(runner_environment(inputs), CUDA_VISIBLE_DEVICES=str(gpu))
    command = [sys.executable, f"{WORK_DIR}/src/teacher_generate.py", "--shard", f"{gpu}/2"]
    log(f"start teacher shard {gpu}/2 on GPU {gpu}")
    return subprocess.Popen(command, env=environment)


def run_teacher_session(inputs: KaggleInputs) -> None:
    """Both halves of the pool in parallel, one per T4; fail if either half fails."""
    download_teacher()
    shards = [launch_teacher_shard(inputs, gpu) for gpu in (0, 1)]
    exit_codes = [shard.wait() for shard in shards]
    if any(exit_codes):
        raise SystemExit(f"teacher shards failed with exit codes {exit_codes}")
    log("teacher data done")


def install_training_libraries() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightning", "peft", "bitsandbytes"], check=True)
    log("installed lightning, peft, bitsandbytes")


def run_training(inputs: KaggleInputs, compute_dtype: str, output_dir: str, max_steps: int = -1) -> bool:
    """One train_lora.py run over both GPUs; True if it finished without error."""
    command = [
        sys.executable, f"{WORK_DIR}/src/train_lora.py",
        "--base-model", inputs.gemma_dir,
        "--train-file", find_input_files("sft_train.jsonl")[0],
        "--holdout-file", find_input_files("sft_holdout.jsonl")[0],
        "--output-dir", output_dir, "--compute-dtype", compute_dtype, "--devices", "2",
        # T4 settings: 4-bit base, small micro-batches, activation checkpointing
        "--load-in-4bit", "--gradient-checkpointing", "--micro-batch-size", "2", "--accumulate-batches", "4",
    ]
    if max_steps > 0:
        command += ["--max-steps", str(max_steps)]
    log(f"start training {compute_dtype} -> {output_dir}" + (f" (probe, {max_steps} steps)" if max_steps > 0 else ""))
    completed = subprocess.run(command, env=runner_environment(inputs))
    log(f"training exit code {completed.returncode}")
    return completed.returncode == 0


def choose_compute_dtype(inputs: KaggleInputs) -> str:
    for compute_dtype in COMPUTE_DTYPES_TO_TRY:
        if run_training(inputs, compute_dtype, f"{WORK_DIR}/results/lora/probe-{compute_dtype}", PROBE_STEPS):
            return compute_dtype
    raise SystemExit("training failed in every compute dtype; see the probe logs above")


def run_train_session(inputs: KaggleInputs) -> None:
    install_training_libraries()
    compute_dtype = choose_compute_dtype(inputs)
    log(f"USING compute dtype {compute_dtype}")
    adapter_dir = f"{WORK_DIR}/results/lora/{ADAPTER_NAME}"
    if not run_training(inputs, compute_dtype, adapter_dir):
        raise SystemExit("full training failed")
    run_model(inputs, "gemma", ["pot"], "val", tag=f"lora-{ADAPTER_NAME}", adapter=f"{adapter_dir}/best")
    records = load_records(f"{RAW_DIR}/gemma__pot__val__lora-{ADAPTER_NAME}.jsonl")
    log(f"validation gemma pot + LoRA {ADAPTER_NAME}: {accuracy_of(records):.4f} (prompting baseline 0.8987)")


def run_model(inputs: KaggleInputs, model: str, strategies: list[str], split: str,
              limit: int = 0, tag: str = "", adapter: str = "") -> None:
    """Run one model in float32 over both GPUs; its output streams into this log."""
    model_path = inputs.gemma_dir if model == "gemma" else MAMAY_HF_ID
    command = [
        sys.executable, f"{WORK_DIR}/src/infer_hf.py",
        "--model", model, "--model-path", model_path,
        "--strategies", ",".join(strategies), "--split", split,
        "--dtype", "float32", "--split-over-gpus", "--batch-size", str(BATCH_SIZE),
    ]
    if limit:
        command += ["--limit", str(limit)]
    if tag:
        command += ["--tag", tag]
    if adapter:
        command += ["--adapter", adapter]
    log(f"start {model} {split} {strategies}")
    completed = subprocess.run(command, env=runner_environment(inputs))
    if completed.returncode != 0:
        raise SystemExit(f"{model} {split} failed with exit code {completed.returncode}")
    log(f"done {model} {split}")


def load_records(path: str) -> list[dict]:
    with open(path) as file:
        return [json.loads(line) for line in file]


def accuracy_of(records: list[dict]) -> float:
    return sum(record["correct"] for record in records) / len(records)


def write_submission(inputs: KaggleInputs, model: str, strategy: str) -> None:
    import pandas as pd

    test_records = load_records(f"{RAW_DIR}/{model}__{strategy}__test.jsonl")
    predictions = {record["id"]: record["pred"] for record in test_records}
    submission = pd.read_csv(f"{inputs.data_dir}/sample_submission.csv", dtype=str)
    missing = int(submission["id"].map(predictions).isna().sum())
    submission["answer"] = submission["id"].map(predictions).fillna("0")
    assert len(submission) == TEST_SIZE and submission["id"].is_unique
    submission.to_csv(f"{WORK_DIR}/submission.csv", index=False)
    log(f"submission.csv written; missing predictions: {missing}")


def report_validation_accuracy(job: Job) -> None:
    for strategy in job.strategies:
        records = load_records(f"{RAW_DIR}/{job.model}__{strategy}__val.jsonl")
        log(f"validation {job.model} {strategy}: {accuracy_of(records):.4f}")


def run_job(inputs: KaggleInputs, job: Job) -> None:
    run_model(inputs, job.model, job.strategies, job.split)
    if job.split == "val":
        report_validation_accuracy(job)
    elif (job.model, *job.strategies) == SUBMISSION:
        write_submission(inputs, *SUBMISSION)


def main() -> None:
    print_environment()
    inputs = locate_inputs()
    log(f"inputs: {inputs}")
    copy_source(inputs)
    if SESSION == "teacher":
        run_teacher_session(inputs)
    elif SESSION == "train":
        run_train_session(inputs)
    elif SESSION == "inference":
        for job in JOBS:
            run_job(inputs, job)
    else:
        raise SystemExit(f"unknown SESSION {SESSION!r}")
    log("finished")


main()
