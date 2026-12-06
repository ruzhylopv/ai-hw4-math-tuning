"""LoRA fine-tuning of Gemma-3-4B-it on verified teacher solutions (option A: CE only).

Only the small LoRA adapters are trained. The loss is plain next-token
cross-entropy on the solution tokens; the prompt tokens are masked out.

Two hardware setups:
- Kaggle T4 (no bfloat16): base loaded in 4 bits (QLoRA), float16 or float32 compute.
- JUPITER GH200: base in bfloat16, the dtype Gemma 3 was trained in; no quantization.

    python src/train_lora.py --base-model <gemma dir> --compute-dtype bfloat16 --devices 4     # GH200
    python src/train_lora.py --base-model <gemma dir> --compute-dtype float16 --load-in-4bit   # T4
    python src/train_lora.py ... --max-steps 20      # short probe
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.plugins.environments import LightningEnvironment
from lightning.pytorch.strategies import DDPStrategy
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from common import RESULTS

IGNORE_INDEX = -100  # label value that cross-entropy skips
# Only the language model's projections: the checkpoint also holds a vision tower
# whose layers use the same names.
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
# LoRA weights stay float32 (PEFT upcasts them); mixed precision runs the maths in the compute dtype
LIGHTNING_PRECISION = {"float16": "16-mixed", "bfloat16": "bf16-mixed", "float32": "32-true"}


@dataclass
class TrainConfig:
    base_model: str
    train_file: str
    holdout_file: str
    output_dir: str
    compute_dtype: str
    load_in_4bit: bool
    micro_batch_size: int
    accumulate_batches: int
    gradient_checkpointing: bool
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    epochs: int = 2
    max_length: int = 1024
    max_steps: int = -1
    devices: int = 2
    seed: int = 42


# ----------------------------------------------------------------------------- data


def read_examples(path: str) -> list[dict]:
    with open(path) as file:
        return [json.loads(line) for line in file]


class SolutionDataset(Dataset):
    """Prompt + teacher solution as token ids; labels only on the solution tokens."""

    def __init__(self, examples: list[dict], tokenizer, max_length: int):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        example = self.examples[index]
        prompt_ids = self.prompt_token_ids(example["prompt"])
        response_ids = self.tokenizer(example["response"] + "<end_of_turn>\n", add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + response_ids)[: self.max_length]
        labels = ([IGNORE_INDEX] * len(prompt_ids) + response_ids)[: self.max_length]
        return {"input_ids": input_ids, "labels": labels}

    def prompt_token_ids(self, prompt: str) -> list[int]:
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]


class PadToLongest:
    """Right-pads a batch; padding never counts in the loss."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, items: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        longest = max(len(item["input_ids"]) for item in items)
        batch = {"input_ids": [], "labels": [], "attention_mask": []}
        for item in items:
            padding = longest - len(item["input_ids"])
            batch["input_ids"].append(item["input_ids"] + [self.pad_token_id] * padding)
            batch["labels"].append(item["labels"] + [IGNORE_INDEX] * padding)
            batch["attention_mask"].append([1] * len(item["input_ids"]) + [0] * padding)
        tensors = {key: torch.tensor(value) for key, value in batch.items()}
        tensors["token_type_ids"] = torch.zeros_like(tensors["input_ids"])  # Gemma 3: all text, no image
        return tensors


class MathSftDataModule(L.LightningDataModule):
    def __init__(self, config: TrainConfig):
        super().__init__()
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model)

    def setup(self, stage: str) -> None:
        self.train_set = SolutionDataset(read_examples(self.config.train_file), self.tokenizer, self.config.max_length)
        self.holdout_set = SolutionDataset(read_examples(self.config.holdout_file), self.tokenizer, self.config.max_length)

    def train_dataloader(self) -> DataLoader:
        return self.loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self.loader(self.holdout_set, shuffle=False)

    def loader(self, dataset: Dataset, shuffle: bool) -> DataLoader:
        collate = PadToLongest(self.tokenizer.pad_token_id)
        return DataLoader(dataset, batch_size=self.config.micro_batch_size, shuffle=shuffle, collate_fn=collate, num_workers=2)


# ---------------------------------------------------------------------------- model


def quantization_config(compute_dtype: str) -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=DTYPES[compute_dtype],
    )


def load_base_model(config: TrainConfig):
    """The frozen base on this process's GPU: 4-bit on a T4, plain bfloat16 on a GH200."""
    placement = {"device_map": {"": torch.cuda.current_device()}, "attn_implementation": "sdpa"}
    checkpointing = {"use_reentrant": False}
    if config.load_in_4bit:
        base = AutoModelForCausalLM.from_pretrained(
            config.base_model, quantization_config=quantization_config(config.compute_dtype), **placement
        )
        return prepare_model_for_kbit_training(
            base, use_gradient_checkpointing=config.gradient_checkpointing, gradient_checkpointing_kwargs=checkpointing
        )
    base = AutoModelForCausalLM.from_pretrained(config.base_model, dtype=DTYPES[config.compute_dtype], **placement)
    if config.gradient_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=checkpointing)
        base.enable_input_require_grads()  # checkpointing needs a grad path into the frozen embeddings
    return base


def load_lora_model(config: TrainConfig):
    """Frozen base plus trainable LoRA adapters on the language model's projections."""
    base = load_base_model(config)
    lora = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM",
    )
    return get_peft_model(base, lora)


class GemmaLoraModule(L.LightningModule):
    def __init__(self, config: TrainConfig):
        super().__init__()
        self.config = config
        self.model = None

    def configure_model(self) -> None:
        if self.model is None:
            self.model = load_lora_model(self.config)
            self.model.print_trainable_parameters()

    def training_step(self, batch: dict[str, torch.Tensor], batch_index: int) -> torch.Tensor:
        loss = self.model(**batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite training loss at step {self.global_step}: {loss.item()}")
        self.log("train_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_index: int) -> None:
        loss = self.model(**batch).loss
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=self.config.learning_rate, weight_decay=0.0)
        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = math.ceil(total_steps * self.config.warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


class SaveBestAdapter(Callback):
    """Saves only the LoRA adapter (megabytes), never the 4-bit base model."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.best_val_loss = float("inf")

    def on_validation_end(self, trainer: L.Trainer, module: GemmaLoraModule) -> None:
        val_loss = trainer.callback_metrics.get("val_loss")
        if trainer.sanity_checking or val_loss is None or not trainer.is_global_zero:
            return
        if val_loss.item() < self.best_val_loss:
            self.best_val_loss = val_loss.item()
            module.model.save_pretrained(self.output_dir / "best")
            print(f"saved adapter: val_loss {self.best_val_loss:.4f} at step {trainer.global_step}", flush=True)

    def on_train_end(self, trainer: L.Trainer, module: GemmaLoraModule) -> None:
        if trainer.is_global_zero:
            module.model.save_pretrained(self.output_dir / "last")


# ---------------------------------------------------------------------------- train


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--train-file", default=str(RESULTS / "sft" / "train.jsonl"))
    parser.add_argument("--holdout-file", default=str(RESULTS / "sft" / "holdout.jsonl"))
    parser.add_argument("--output-dir", default=str(RESULTS / "lora" / "option-a"))
    parser.add_argument("--compute-dtype", choices=list(DTYPES), default="bfloat16")
    parser.add_argument("--load-in-4bit", action="store_true", help="QLoRA, for GPUs without room for the bf16 base (T4)")
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--accumulate-batches", type=int, default=1)
    parser.add_argument("--gradient-checkpointing", action="store_true", help="trade speed for memory (needed on a T4)")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=0, help="default: 2 x rank, the usual scaling")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early; used by the precision probe")
    parser.add_argument("--devices", type=int, default=4)
    args = parser.parse_args()
    return TrainConfig(
        base_model=args.base_model,
        train_file=args.train_file,
        holdout_file=args.holdout_file,
        output_dir=args.output_dir,
        compute_dtype=args.compute_dtype,
        load_in_4bit=args.load_in_4bit,
        micro_batch_size=args.micro_batch_size,
        accumulate_batches=args.accumulate_batches,
        gradient_checkpointing=args.gradient_checkpointing,
        epochs=args.epochs,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha or 2 * args.lora_rank,
        max_steps=args.max_steps,
        devices=args.devices,
    )


def ddp_strategy() -> DDPStrategy:
    """Lightning starts one process per GPU itself. Under Slurm it would instead expect
    one Slurm task per GPU; the explicit environment keeps the same launch everywhere."""
    return DDPStrategy(find_unused_parameters=False, cluster_environment=LightningEnvironment())


def build_trainer(config: TrainConfig) -> L.Trainer:
    output_dir = Path(config.output_dir)
    probe = config.max_steps > 0
    return L.Trainer(
        accelerator="gpu",
        devices=config.devices,
        strategy=ddp_strategy() if config.devices > 1 else "auto",
        precision=LIGHTNING_PRECISION[config.compute_dtype],
        max_epochs=config.epochs,
        max_steps=config.max_steps,
        accumulate_grad_batches=config.accumulate_batches,
        gradient_clip_val=1.0,
        val_check_interval=40 if probe else 0.5,  # probe: validate once within its 20 steps
        limit_val_batches=4 if probe else 1.0,
        log_every_n_steps=5,
        enable_checkpointing=False,  # SaveBestAdapter stores the adapter instead
        logger=CSVLogger(output_dir, name="logs"),
        callbacks=[LearningRateMonitor(logging_interval="step"), SaveBestAdapter(output_dir)],
    )


def save_config(config: TrainConfig) -> None:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_config.json").write_text(json.dumps(asdict(config), indent=2))


def main() -> None:
    config = parse_args()
    L.seed_everything(config.seed)
    save_config(config)
    trainer = build_trainer(config)
    trainer.fit(GemmaLoraModule(config), datamodule=MathSftDataModule(config))


if __name__ == "__main__":
    main()
