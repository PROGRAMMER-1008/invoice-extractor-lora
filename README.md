# Invoice Extractor LoRA

Fine-tune a small open model to extract structured fields from synthetic Indian GST invoice text. This repository includes the deterministic data generator, train/evaluation runners, response-only LoRA setup, and a local FastAPI plus Gradio demo.

> **Status:** the Qwen3.5-2B LoRA training run and a balanced pilot evaluation are complete. The pilot covers 32 invoices per split, not the full 300; its gain over the three-shot baseline is inconclusive.

The analysis of the supplied proposal, corrections, zero-cost boundary, and milestone approach are documented in [PROJECT_PLAN.md](PROJECT_PLAN.md).

## Try it

**Offline replay** — Download or clone this repository and open [docs/demo.html](docs/demo.html) with its bundled `pilot.js` in the same folder. Pick any invoice and switch between the three recorded responses and the reference. Start with TEST_IID-000125 to see how a correctly copied date can fail the schema. No installation or GPU is needed.

**Live extraction** — From a trained checkout on Windows, run `python demo.py` in the activated project environment. It starts the API and UI, opens your browser and stops both services with Ctrl+C. A fresh clone needs the installation, data generation and training steps below first. Model weights stay local.

[Model card](docs/model_card.md) · [Error analysis](docs/error_analysis.md) · [Dataset fingerprints](data/pilot-manifest.json)

## Measured pilot results

The zero-shot prompt names schema v1 without listing its keys. Its score measures compliance with an underspecified format. Three-shot provides examples of the full structure and is the stronger comparison. Each schema failure receives zero credit for all fields. Normalization ignores casing, whitespace differences and line item or tax ordering.

The reproducible, layout-balanced pilot compares all three approaches on 32 Test IID and 32 Test OOD invoices. It is an exploratory subset of the frozen 300-case splits, not the full benchmark. See the [summary](artifacts/results/20261119T153923Z/summary.json), run manifest, and raw per-example predictions in `artifacts/results/20261119T153923Z/`.

| Approach | Test IID exact | Test OOD exact | Schema-valid rate (IID / OOD) | Arithmetic-consistent rate (IID / OOD) |
|---|---:|---:|---:|---:|
| Base, zero-shot | 0/32 (0%) | 0/32 (0%) | 0% / 0% | 0% / 0% |
| Base, three-shot | 30/32 (93.8%) | 29/32 (90.6%) | 93.8% / 90.6% | 93.8% / 90.6% |
| LoRA adapter | 32/32 (100%) | 32/32 (100%) | 100% / 100% | 100% / 100% |

All three approaches emitted syntactically valid JSON in this subset; zero-shot failed the required nested schema. Against three-shot, the paired bootstrap gain was **+6.25 percentage points** on IID (95% CI **0.0 to 15.6**) and **+9.38 points** on OOD (95% CI **0.0 to 21.9**). Both intervals include zero, so this pilot does **not** establish that LoRA improves over three-shot prompting. The adapter reached the output-token cap in 0% of cases. Its median latency was 25.6 seconds (IID) and 25.7 seconds (OOD) on the local GPU.

To run the full 300-per-split evaluation, omit `--limit` from the benchmark command below. The pilot’s sample seed and selected example IDs are recorded in its predictions and manifest.

## What it does

```mermaid
flowchart LR
  A[Seeded invoice records] --> B[16 text layouts]
  B --> C[Train, validation, IID and held-out layout data]
  C --> D[Base model zero-shot and 3-shot]
  C --> E[Qwen3.5-2B LoRA training]
  D --> F[JSON and field metrics]
  E --> F
  E --> G[Local FastAPI extractor]
  G --> H[Local Gradio demo]
  F --> I[Raw predictions and paired results]
```

The task is text extraction. It does not read invoice images or run OCR. All generated names and `SYNTH-GST-...` identifiers are fictional; they are not real GST registrations or private customer data.

The local machine detected for this project is a Windows laptop with an NVIDIA GeForce RTX 5060 Laptop GPU and 8 GiB VRAM. Qwen3.5-2B is the training target. Batch size 1 and a short sequence length are the starting settings. If 2B does not fit reliably, switch to Qwen3.5-0.8B and report the smaller model. Do not plan 4B LoRA on this 8 GiB GPU.

## Cost policy

The required workflow uses local compute and open-source software. It has no paid API, hosted model, cloud VM, hosted database, or deployment dependency. Local GPU use consumes electricity. See [COST_POLICY.md](COST_POLICY.md).

## Requirements

- Windows 10 or later, NVIDIA driver, and the RTX 5060 Laptop GPU (or another CUDA GPU with enough VRAM).
- `uv` for an isolated Python environment. Use Python 3.12; the global Python currently available on the development machine is not changed by this repository.
- PyTorch with CUDA, Unsloth, Transformers v5, and the training extras. Choose a CUDA wheel that matches the installed driver from the official [PyTorch install selector](https://pytorch.org/get-started/locally/). The machine inspected during implementation reported driver 592.15 and a CUDA 13.1 driver capability; use the current selector rather than copying an old wheel command.
- Several gigabytes of free disk for the base checkpoint, environment, and checkpoints.

Unsloth currently documents Windows/RTX 50 support. Qwen3.5-2B's listed LoRA estimate is about 5 GB VRAM, which is not a guarantee for every sequence length or Windows memory state. The Qwen3.5 guide requires Transformers v5 and advises against QLoRA for this family. See the [Qwen3.5 fine-tuning guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune) and [Windows install guide](https://unsloth.ai/docs/get-started/install/windows-installation).

## Install

From PowerShell in this repository:

```powershell
uv python install 3.12 --install-dir .tools\python --cache-dir .cache\uv
$python312 = (Get-ChildItem .tools\python -Filter python.exe -Recurse | Select-Object -First 1 -ExpandProperty FullName)
uv venv --python $python312
.\.venv\Scripts\Activate.ps1
```

Install the locked project, training stack, and local UI:

```powershell
uv sync --locked --cache-dir .cache\uv --extra ui --extra train
python -m invoice_extractor.preflight
```

The committed `uv.lock` pins the tested package set, including the CUDA 12.8 PyTorch build from PyTorch's official wheel index, for this RTX 50-series setup. If the official [PyTorch install selector](https://pytorch.org/get-started/locally/) recommends a new CUDA build later, update the three PyTorch pins and index in `pyproject.toml`, then regenerate the lock. Installation stays in `.venv`; model weights, compiler caches, and Gradio temporary files default to the ignored local `.cache/` directory. No access token is required for the public Qwen model.

## Generate the fixed benchmark data

```powershell
invoice-extractor generate
```

The default output is `data/generated/` and is ignored by Git. It contains:

- 2,000 train and 200 validation examples using the 12 training layouts.
- 300 Test IID examples using those familiar layouts with fresh invoice/entity seeds.
- 300 Test OOD examples using four layout families excluded from training and prompt examples.
- `manifest.json` with seeds, split/layout policy, counts, and SHA-256 hashes, plus `manifest.sha256` to verify the manifest file itself.

To create a separate deterministic dataset version, use a seed offset and a different output directory:

```powershell
invoice-extractor generate --seed-offset 1000 --output-dir data/generated-v2
```

Never change a split after inspecting its benchmark results. Use validation only to select settings. The synthetic data is intentionally scoped to text and INR/GST.

## Fine-tune LoRA

```powershell
python -m invoice_extractor.train
```

The default configuration is [`configs/default.json`](configs/default.json). The frozen train/validation set measures a 1,561-token maximum (p99 1,503), so the run uses a 1,600-token limit. It uses Qwen3.5-2B, rank-16 LoRA, batch size 1, gradient accumulation, and BF16 on this GPU. The training code builds causal-language-model labels with invoice/prompt tokens masked to `-100`; only JSON response tokens and the end token contribute to loss. It records the observed token-length distribution and raises an error if any example exceeds the configured length rather than silently truncating fields.

Each run writes a timestamped directory under `artifacts/runs/` containing:

- `run_manifest.json`: resolved base-model commit, package versions, hardware, precision, tokenizer-template hash, token-length distribution, seeds, data hashes, and config.
- `checkpoints/`: resumable Trainer checkpoints, ignored by Git.
- `adapter/`: saved LoRA weights and an `adapter_manifest.json`, ignored by Git.
- `training_log.json`: loss/evaluation history.

Resume from a checkpoint by passing its directory:

```powershell
python -m invoice_extractor.train --resume-from-checkpoint artifacts/runs/<run-id>/checkpoints/checkpoint-100
```

If training runs out of VRAM, close GPU-heavy apps first. Keep batch size at 1 and gradient checkpointing enabled. Do not set `sequence_length` below the measured maximum unless you regenerate and version the dataset or explicitly handle the affected examples. If 2B still fails, use the official 0.8B checkpoint and record that model change. Do not switch to 4-bit QLoRA just to force a run.

## Evaluate baselines and the adapter

```powershell
$env:HF_HUB_OFFLINE = "1"
python -m invoice_extractor.benchmark --adapter artifacts/runs/<run-id>/adapter
```

The runner compares zero-shot base, three-shot base (examples from train only), and base plus LoRA on the same Test IID and Test OOD invoices. It loads one model at a time to conserve VRAM. It honors the model commit stored with the adapter and saves raw outputs, per-example predictions, field metrics, latency, arithmetic checks, and paired-bootstrap confidence intervals under `artifacts/results/<run-id>/`. The 4,096-token context fits the measured three-shot prompts (maximum 2,993 tokens) plus the 1,024-token generation allowance. Training targets measured up to 906 tokens, so the larger cap avoids truncating long reference invoices; summaries also report when a generation reaches the cap. After the model is cached, set `$env:HF_HUB_OFFLINE = "1"` before running to prevent unnecessary model-hub checks when working without a network connection.

For a faster exploratory run, add `--limit 32`. This selects a reproducible layout-balanced subset per split and records the cap and seed in the manifest. Report it as a subset; omit `--limit` for the full frozen benchmark. Large raw predictions are ignored by Git; small summaries and manifests remain available as artifacts.

Each new benchmark saves individual responses under its local `progress/` directory. To resume an interruption, repeat the same command with `--resume artifacts/results/<interrupted-run-id>`. The runner checks the adapter, data, scoring code and package versions before reusing predictions. Completed runs are preserved.

### Metrics

- Raw JSON syntax rate and schema-valid rate are reported separately.
- Normalized field exact accuracy, macro accuracy, line-item precision/recall/F1, and whole-invoice exact match are reported per split.
- Arithmetic checks verify line item multiplication, subtotal, tax breakdown, and total. The API reports inconsistencies but never changes extracted values.
- Latency reports median and p95 on the local machine.
- Paired bootstrap intervals compare LoRA with zero-shot and 3-shot predictions on the same examples. If the interval crosses zero, call the improvement inconclusive.

Raw generations are scored before any API retry. The retry metric is a serving behavior, not the raw model's JSON score.

## Run the local API and demo

First set the adapter from a completed run:

```powershell
$env:INVOICE_ADAPTER_PATH = (Resolve-Path "artifacts/runs/<run-id>/adapter").Path
$env:INVOICE_MODEL_NAME = "Qwen/Qwen3.5-2B"
$env:HF_HUB_OFFLINE = "1"
uvicorn invoice_extractor.api:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window with the project environment active:

```powershell
python -m invoice_extractor.ui
```

Open the local Gradio URL shown in the terminal. The UI provides selectable synthetic examples, an editable invoice panel with a character counter, copyable JSON output, and status cards for schema validity, arithmetic consistency, and latency. It binds to loopback, keeps invoice text out of logs, and never sends invoice text to a hosted API. `/health` reports whether an adapter path is configured; `/extract` validates model output and allows at most one JSON/schema retry.

## Repository map

```text
configs/                         training defaults
schemas/invoice_v1.schema.json  versioned JSON Schema
src/invoice_extractor/
  generator.py                   seeded records, 16 layouts, data manifests
  schema.py                      strict Pydantic output schema and Decimal rules
  train.py                       local response-only LoRA training
  modeling.py                    model loading, prompting, local generation
  metrics.py                     raw JSON, field, arithmetic, and CI metrics
  benchmark.py                   zero-shot, 3-shot, adapter benchmark
  api.py                         local FastAPI endpoint
  ui.py                          local Gradio demo
data/generated/                  generated JSONL (ignored by Git)
artifacts/runs/                  checkpoints/adapters/manifests
artifacts/results/               evaluation summaries and predictions
```

## Known limits

- Every invoice is synthetic; this is not proof of accuracy on real invoices.
- The input is text, not a PDF/image. OCR-style image ingestion is out of scope.
- OOD means the synthetic renderer family is held out. It is not equivalent to generalizing to real vendors or software systems.
- GSTIN-like identifiers are fake marker values and are not valid legal identifiers.
- Small language models can omit line items, normalize dates incorrectly, or emit invalid JSON. Schema and arithmetic validation detect some errors, not all.
- The published local result is a 32-case-per-split exploratory subset. Run the full 300-case-per-split benchmark before making broad performance claims.

## License and base model

Project code is MIT licensed. The base model is [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), whose current model card lists Apache-2.0. Follow the base model license when redistributing weights or adapters. Synthetic benchmark examples are generated by this repository and contain no real invoice records.

