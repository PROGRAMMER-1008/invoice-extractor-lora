from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .modeling import load_model, prompt_token_ids

ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class CompletionDataset:
    """A minimal torch Dataset with prompt tokens masked from the loss."""

    def __init__(self, rows: list[dict], tokenizer, sequence_length: int):
        import torch

        self.items: list[dict] = []
        self.lengths: list[int] = []
        for row in rows:
            prefix = prompt_token_ids(tokenizer, row["input_text"])
            completion = tokenizer.encode(row["target_json"], add_special_tokens=False)
            eos = tokenizer.eos_token_id
            if eos is not None and (not completion or completion[-1] != eos):
                completion.append(eos)
            input_ids = prefix + completion
            self.lengths.append(len(input_ids))
            if len(input_ids) > sequence_length:
                raise ValueError(
                    f"{row['example_id']} tokenized to {len(input_ids)} tokens, exceeding "
                    f"{sequence_length}. Increase sequence_length only if VRAM permits; "
                    "the project does not silently truncate invoice fields."
                )
            labels = [-100] * len(prefix) + completion
            if not completion:
                raise ValueError(f"No completion tokens found for {row['example_id']}")
            self.items.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        return self.items[index]


def _length_distribution(dataset: CompletionDataset) -> dict:
    ordered = sorted(dataset.lengths)

    def percentile(probability: float) -> int:
        return ordered[round((len(ordered) - 1) * probability)]

    return {
        "count": len(ordered),
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": max(ordered),
    }


@dataclass
class CompletionCollator:
    pad_token_id: int
    torch: object

    def __call__(self, batch: list[dict]) -> dict:
        torch = self.torch
        max_length = max(item["input_ids"].numel() for item in batch)
        input_ids, labels, attention = [], [], []
        for item in batch:
            pad = max_length - item["input_ids"].numel()
            input_ids.append(torch.cat((item["input_ids"], torch.full((pad,), self.pad_token_id,
                                                                         dtype=torch.long))))
            labels.append(torch.cat((item["labels"], torch.full((pad,), -100, dtype=torch.long))))
            attention.append(torch.cat((torch.ones(item["input_ids"].numel(), dtype=torch.long),
                                        torch.zeros(pad, dtype=torch.long))))
        return {
            "input_ids": torch.stack(input_ids),
            "labels": torch.stack(labels),
            "attention_mask": torch.stack(attention),
        }


def train(config_path: Path, data_dir: Path, output_root: Path,
          resume_from_checkpoint: str | None = None) -> Path:
    try:
        from unsloth import FastLanguageModel
        import torch
        from transformers import Trainer, TrainingArguments, set_seed
    except ImportError as exc:
        raise RuntimeError("Training dependencies are missing. Follow the local Windows setup in README.md.") from exc

    config = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    random.seed(seed)
    set_seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. The training workflow requires a CUDA GPU.")
    bf16 = bool(torch.cuda.is_bf16_supported())
    precision = "bf16" if bf16 else "fp16"
    train_file, validation_file = data_dir / "train.jsonl", data_dir / "validation.jsonl"
    if not train_file.exists() or not validation_file.exists():
        raise FileNotFoundError("Generate data first; train.jsonl and validation.jsonl are required.")

    model, tokenizer, _ = load_model(
        config["model_name"], config["model_revision"], int(config["sequence_length"]),
        for_training=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=int(config["lora_rank"]),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
        max_seq_length=int(config["sequence_length"]),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows, val_rows = read_jsonl(train_file), read_jsonl(validation_file)
    train_dataset = CompletionDataset(train_rows, tokenizer, int(config["sequence_length"]))
    val_dataset = CompletionDataset(val_rows, tokenizer, int(config["sequence_length"]))
    batch_size = int(config["batch_size"])
    gradient_accumulation_steps = int(config["gradient_accumulation_steps"])
    updates_per_epoch = math.ceil(len(train_dataset) / (batch_size * gradient_accumulation_steps))
    planned_optimizer_steps = math.ceil(updates_per_epoch * float(config["epochs"]))
    warmup_steps = round(float(config["warmup_ratio"]) * planned_optimizer_steps)
    first = train_dataset[0]
    supervised_ids = first["labels"][first["labels"] != -100].tolist()
    mask_preview = {
        "example_id": train_rows[0]["example_id"],
        "input_token_count": int(first["input_ids"].numel()),
        "masked_prompt_token_count": int((first["labels"] == -100).sum().item()),
        "supervised_token_count": len(supervised_ids),
        "decoded_supervised_text": tokenizer.decode(supervised_ids, skip_special_tokens=True),
        "expected_target_json": train_rows[0]["target_json"],
    }
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-seed{seed}"
    run_dir = output_root / run_id
    checkpoint_dir = run_dir / "checkpoints"
    adapter_dir = run_dir / "adapter"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    available, total = torch.cuda.mem_get_info()
    chat_template = getattr(tokenizer, "chat_template", None) or ""
    manifest = {
        "run_id": run_id,
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": config["model_name"],
        "requested_revision": config["model_revision"],
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "python_version": __import__("sys").version,
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in ("transformers", "trl", "peft", "unsloth", "unsloth-zoo", "accelerate")
        },
        "tokenizer_name_or_path": getattr(tokenizer, "name_or_path", None),
        "chat_template_sha256": hashlib.sha256(chat_template.encode("utf-8")).hexdigest(),
        "precision": precision,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_compute_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_memory_total_bytes": int(total),
        "gpu_memory_free_before_training_bytes": int(available),
        "config": config,
        "train_sha256": sha256(train_file),
        "validation_sha256": sha256(validation_file),
        "resume_from_checkpoint": resume_from_checkpoint,
        "train_count": len(train_dataset),
        "validation_count": len(val_dataset),
        "token_length_distribution": {
            "train": _length_distribution(train_dataset),
            "validation": _length_distribution(val_dataset),
        },
        "planned_optimizer_steps": planned_optimizer_steps,
        "warmup_steps": warmup_steps,
        "response_only_loss": True,
        "output_dir": str(run_dir),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "loss_mask_preview.json").write_text(
        json.dumps(mask_preview, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    arguments = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=float(config["epochs"]),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=float(config["learning_rate"]),
        warmup_steps=warmup_steps,
        logging_steps=int(config["logging_steps"]),
        save_steps=int(config["save_steps"]),
        eval_steps=int(config["eval_steps"]),
        eval_strategy="steps",
        save_strategy="steps",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=bf16,
        fp16=not bf16,
        gradient_checkpointing=False,
        dataloader_num_workers=0,
        optim="adamw_torch",
        report_to="none",
        prediction_loss_only=True,
        seed=seed,
        data_seed=seed,
        remove_unused_columns=False,
        logging_first_step=True,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=CompletionCollator(tokenizer.pad_token_id, torch),
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(adapter_dir)
    adapter_manifest = {
        "base_model_name": config["model_name"],
        "base_model_revision": getattr(model.config, "_commit_hash", None),
        "schema_version": "1.0",
        "run_id": run_id,
        "precision": precision,
        "seed": seed,
        "train_data_sha256": sha256(train_file),
        "adapter_model_sha256": sha256(adapter_dir / "adapter_model.safetensors"),
    }
    (adapter_dir / "adapter_manifest.json").write_text(
        json.dumps(adapter_manifest, indent=2), encoding="utf-8"
    )
    logs_path = run_dir / "training_log.json"
    logs_path.write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
    manifest.update({
        "status": "completed",
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "adapter_dir": str(adapter_dir),
        "training_log": str(logs_path),
    })
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3.5 with response-only LoRA loss")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "generated")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "runs")
    parser.add_argument("--resume-from-checkpoint")
    args = parser.parse_args()
    run_dir = train(args.config, args.data_dir, args.output_dir, args.resume_from_checkpoint)
    print(f"Training finished. Run artifacts: {run_dir}")


if __name__ == "__main__":
    main()

