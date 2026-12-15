from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from .metrics import paired_bootstrap_delta, score_one, summarize
from .modeling import LocalModelRunner
from .train import read_jsonl, sha256

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("test_iid", "test_ood")
SCENARIOS = ("zero_shot", "three_shot", "lora")


def _percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * probability)
    return ordered[index]


def _select_rows(rows: list[dict], limit: int | None, seed: int = 90210) -> list[dict]:
    """Select a reproducible layout-balanced subset when a quick run is requested."""
    if limit is None or limit >= len(rows):
        return rows
    if limit < 1:
        raise ValueError("--limit must be a positive number of examples per split")
    rng = random.Random(seed)
    by_layout: dict[str, list[dict]] = {}
    for row in rows:
        by_layout.setdefault(row["layout_id"], []).append(row)
    layout_ids = sorted(by_layout)
    for layout_id in layout_ids:
        rng.shuffle(by_layout[layout_id])
    selected: list[dict] = []
    while len(selected) < limit:
        added = False
        for layout_id in layout_ids:
            if by_layout[layout_id]:
                selected.append(by_layout[layout_id].pop())
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
    return selected


def _run_scenario(scenario: str, runner: LocalModelRunner, datasets: dict[str, list[dict]],
                  shots: list[dict] | None, cache: Path) -> tuple[dict, list[dict]]:
    summaries, saved = {}, []
    for split, rows in datasets.items():
        scores, latencies = [], []
        row_count = len(rows)
        for index, row in enumerate(rows, start=1):
            path = cache / f"{scenario}-{split}-{index}.json"
            if path.exists():
                scored = json.loads(path.read_text(encoding="utf8"))
                if scored["example_id"] != row["example_id"]:
                    raise ValueError("Cached prediction does not match selected invoice")
                latency_ms = scored["latency_ms"]
            else:
                started = time.perf_counter()
                raw = runner.generate(row["input_text"], examples=shots if scenario == "three_shot" else None)
                latency_ms = (time.perf_counter() - started) * 1000
                scored = score_one(row["target"], raw)
                scored["generation_tokens"] = runner.last_generation_tokens
                scored["generation_hit_token_limit"] = runner.last_generation_hit_token_limit
                scored.update({
                    "example_id": row["example_id"],
                    "split": split,
                    "scenario": scenario,
                    "layout_id": row["layout_id"],
                    "latency_ms": latency_ms,
                })
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(scored), encoding="utf8")
                temp.replace(path)
            scores.append(scored)
            latencies.append(latency_ms)
            saved.append({
                "example_id": row["example_id"],
                "split": split,
                "scenario": scenario,
                "layout_id": row["layout_id"],
                "expected": row["target"],
                **scored,
            })
            if index == 1 or index % 25 == 0 or index == row_count:
                print(f"{scenario} / {split}: {index}/{row_count} invoices", flush=True)
        summary = summarize(scores)
        generated_token_counts = [score["generation_tokens"] for score in scores]
        summary["generation"] = {
            "median_new_tokens": statistics.median(generated_token_counts) if generated_token_counts else None,
            "p95_new_tokens": _percentile(generated_token_counts, 0.95),
            "max_new_tokens_reached_rate": (
                sum(score["generation_hit_token_limit"] for score in scores) / len(scores)
                if scores else None
            ),
        }
        summary["latency_ms"] = {
            "median": statistics.median(latencies) if latencies else None,
            "p95": _percentile(latencies, 0.95),
        }
        summaries[split] = summary
        print(f"{scenario} / {split}: exact={summary.get('whole_invoice_exact_match', 0):.3f}, "
              f"json={summary.get('valid_json_rate', 0):.3f}, n={summary.get('count', 0)}")
    return summaries, saved


def run_benchmark(model_name: str, revision: str, data_dir: Path, output_root: Path,
                  adapter_path: Path, sequence_length: int = 4096,
                  max_new_tokens: int = 1024, limit: int | None = None,
                  resume: Path | None = None) -> Path:
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory does not exist: {adapter_path}")
    adapter_manifest_path = adapter_path / "adapter_manifest.json"
    if revision in {"auto", "main"} and adapter_manifest_path.is_file():
        adapter_manifest = json.loads(adapter_manifest_path.read_text(encoding="utf-8"))
        pinned_name = adapter_manifest.get("base_model_name")
        pinned_revision = adapter_manifest.get("base_model_revision")
        if pinned_name == model_name and pinned_revision:
            # Every scenario must use the exact checkpoint that produced the adapter.
            revision = pinned_revision
    datasets = {
        split: _select_rows(read_jsonl(data_dir / f"{split}.jsonl"), limit)
        for split in SPLITS
    }
    shots = read_jsonl(data_dir / "train.jsonl")[:3]
    if len(shots) != 3:
        raise ValueError("Three-shot baseline requires examples in train.jsonl")
    if any(not rows for rows in datasets.values()):
        raise ValueError("Both test_iid.jsonl and test_ood.jsonl must contain examples")

    snapshot = {
        "model": model_name, "revision": revision, "limit": limit,
        "context": sequence_length, "generation": max_new_tokens,
        "weights": sha256(adapter_path / "adapter_model.safetensors"),
        "adapter_config": sha256(adapter_path / "adapter_config.json"),
        "data": {k: sha256(data_dir / f"{k}.jsonl") for k in (*SPLITS, "train")},
        "code": {k: sha256(Path(__file__).with_name(k + ".py"))
                 for k in ("benchmark", "metrics", "schema", "modeling", "prompts")},
        "versions": {k: importlib.metadata.version(k)
                     for k in ("torch", "unsloth", "transformers", "peft")},
    }
    metadata = json.loads(adapter_manifest_path.read_text(encoding="utf8"))
    if (metadata["base_model_name"] != model_name or metadata["base_model_revision"] != revision
            or metadata["train_data_sha256"] != snapshot["data"]["train"]
            or metadata["adapter_model_sha256"] != snapshot["weights"]):
        raise ValueError("Model, training data or weights differ from the adapter manifest")
    run_dir = resume or output_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = run_dir.name
    cache = run_dir / "progress"
    settings = run_dir / "settings.json"
    if resume:
        if (run_dir / "summary.json").exists():
            raise ValueError("This run is already complete")
        if json.loads(settings.read_text(encoding="utf8")) != snapshot:
            raise ValueError("Resume requires the original data, model, code and settings")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        settings.write_text(json.dumps(snapshot, indent=2), encoding="utf8")
    cache.mkdir(exist_ok=True)
    results: dict[str, dict] = {}
    all_predictions: list[dict] = []
    runtime_info: dict | None = None

    # Load one model at a time to stay within the laptop GPU's VRAM budget.
    resolved_revision = revision
    for scenario in SCENARIOS:
        adapter = adapter_path if scenario == "lora" else None
        runner = LocalModelRunner(
            model_name, revision, sequence_length, adapter, max_new_tokens
        )
        if runtime_info is None:
            torch = runner.torch
            runtime_info = {
                "torch_version": torch.__version__,
                "cuda_runtime_version": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
                "gpu_compute_capability": list(torch.cuda.get_device_capability(0)),
                "gpu_memory_total_bytes": int(torch.cuda.get_device_properties(0).total_memory),
                "gpu_memory_free_bytes_at_load": int(torch.cuda.mem_get_info(0)[0]),
                "precision": str(next(runner.model.parameters()).dtype),
            }
        resolved_revision = runner.resolved_revision
        scenario_summary, predictions = _run_scenario(scenario, runner, datasets, shots, cache)
        results[scenario] = scenario_summary
        all_predictions.extend(predictions)
        del runner
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass

    paired: dict[str, dict] = {}
    indexed = {
        (row["scenario"], row["split"], row["example_id"]): row
        for row in all_predictions
    }
    for split in SPLITS:
        for baseline in ("zero_shot", "three_shot"):
            baseline_rows, tuned_rows = [], []
            for original in datasets[split]:
                key = original["example_id"]
                baseline_rows.append(indexed[(baseline, split, key)])
                tuned_rows.append(indexed[("lora", split, key)])
            paired[f"{split}_lora_vs_{baseline}"] = paired_bootstrap_delta(baseline_rows, tuned_rows)

    predictions_path = run_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in all_predictions:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {
        "run_id": run_id,
        "status": "completed",
        "evaluation_scope": "layout_balanced_pilot" if limit is not None else "full_split",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "requested_model_revision": revision,
        "resolved_model_revision": resolved_revision,
        "adapter_path": adapter_path.parent.name + "/adapter",
        "adapter_manifest_sha256": sha256(adapter_manifest_path) if adapter_manifest_path.is_file() else None,
        "adapter_config_sha256": sha256(adapter_path / "adapter_config.json"),
        "sequence_length": sequence_length,
        "max_new_tokens": max_new_tokens,
        "test_limit_per_split": limit,
        "test_counts": {split: len(rows) for split, rows in datasets.items()},
        "test_sampling": "stratified_by_layout_seed_90210" if limit is not None else "full_split",
        "test_data_sha256": {split: sha256(data_dir / f"{split}.jsonl") for split in SPLITS},
        "training_data_sha256": sha256(data_dir / "train.jsonl"),
        "scenarios": list(SCENARIOS),
        "runtime": runtime_info,
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in ("transformers", "peft", "unsloth")
        },
        "predictions_file": predictions_path.name,
    }
    (run_dir / "summary.json").write_text(json.dumps({
        "manifest": manifest,
        "metrics": results,
        "paired_bootstrap_delta": paired,
    }, indent=2), encoding="utf-8")
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark zero-shot, 3-shot, and LoRA extraction")
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--revision", default="auto",
                        help="Use the adapter's recorded base revision, or a specific Hub commit")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "generated")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "results")
    parser.add_argument("--sequence-length", type=int, default=4096,
                        help="Context available for prompts; defaults to fit the three-shot baseline")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int,
                        help="Optional layout-balanced cap per split for a quick, exploratory run")
    parser.add_argument("--resume", type=Path, help="Incomplete results directory")
    args = parser.parse_args()
    run_dir = run_benchmark(
        args.model, args.revision, args.data_dir, args.output_dir, args.adapter,
        args.sequence_length, args.max_new_tokens, args.limit, args.resume,
    )
    print(f"Benchmark artifacts: {run_dir}")


if __name__ == "__main__":
    main()

