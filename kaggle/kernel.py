# Kaggle kernel for HW4, inference and prompting (GPU T4 x2, internet on).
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
# Each session runs the JOBS below in order, kept well under Kaggle's 12-hour limit.
# SUBMISSION names the test job whose predictions become submission.csv.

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


def run_model(inputs: KaggleInputs, model: str, strategies: list[str], split: str,
              limit: int = 0, tag: str = "") -> None:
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
    for job in JOBS:
        run_job(inputs, job)
    log("finished")


main()
