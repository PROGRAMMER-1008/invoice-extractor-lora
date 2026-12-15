# Invoice Extractor LoRA model card

## Model details

- **Base model:** [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), revision `15852e8c16360a2fea060d615a32b45270f8a8fc`.
- **Adapter run:** `20261119T091259Z-seed3407`; weights: `artifacts/runs/20261119T091259Z-seed3407/adapter/adapter_model.safetensors`.
- **Adapter SHA-256:** `60238bfc01bd23f2b01e94a826cafaddf3b9be66dc0d904a8b9231f9ae0f1dd2`.
- **Training setup:** BF16 on NVIDIA GeForce RTX 5060 Laptop GPU (8,546,484,224 bytes VRAM); LoRA rank 16, alpha 16, dropout 0; 2,000 train examples, 3 epochs, 750 optimizer steps.
- **Selected checkpoint:** step 750, validation loss `2.444080564600881e-06`; the training run took about 50 minutes 55 seconds.
- **Trainable parameters:** 10,911,744 of 2,224,153,408 (about 0.49%).
- **Data:** generator v0.1.0, schema v1.0; train seed 3407, validation seed 7319, Test IID seed 20261119, Test OOD seed 86173. Layouts 01–12 appear in training; layouts 13–16 are held out for OOD. The generated manifest SHA-256 is `0158627f58302b1d18c53b093f4ef1cc8e5471052ca4a8b01478e71e1cc079a6`.
- **Training data SHA-256:** `706997227ff9caffea31782a39bc440c8d2030bfd2ee92b801d99b5ca8692921`.
- **Runtime:** Python 3.12.13, PyTorch 2.11.0+cu128, CUDA runtime 12.8, Transformers 5.17.0, PEFT 0.21.3, Unsloth 2026.11.6, TRL 0.29.1.
- **Code revision:** local working tree; no Git commit was created.

## Intended use

Extract structured fields from synthetic, text-based Indian GST invoices for research and portfolio demonstration. The local API and UI demonstrate validation and local serving. This model is not accounting software and is not validated for filing, payment, tax preparation, or business decisions.

## Training data

The data generator creates fictional suppliers, buyers, invoice values, and `SYNTH-GST-...` marker IDs. It renders records into 16 layouts with controlled label, spacing, line-break, and OCR-like text noise. Training and validation use 12 layout families; the four OOD families are excluded from training and few-shot examples. No real invoice or personal data is used.

The primary training set has 2,000 examples and validation set has 200. The frozen test files each contain 300 examples. Training loss is masked on prompt tokens and applied to the JSON response plus end token.

## Evaluation

Run `20261119T153923Z` is an **exploratory, layout-balanced subset evaluation**, with 32 cases from each 300-case split, sampled using seed 90210. It covers all layout families but is too small to support a strong generalization claim. Full per-example outputs and details are in `artifacts/results/20261119T153923Z/summary.json`, `run_manifest.json`, and `predictions.jsonl`.

| Approach | Test IID exact match | Test OOD exact match | Schema valid (IID / OOD) | Arithmetic consistent (IID / OOD) |
|---|---:|---:|---:|---:|
| Base, zero-shot | 0/32 | 0/32 | 0% / 0% | 0% / 0% |
| Base, three-shot | 30/32 | 29/32 | 93.8% / 90.6% | 93.8% / 90.6% |
| Base plus LoRA | 32/32 | 32/32 | 100% / 100% | 100% / 100% |

All approaches emitted syntactically valid JSON in this subset, but all zero-shot outputs failed the strict schema. The paired bootstrap difference for LoRA versus three-shot was +6.25 percentage points on IID (95% CI 0.0 to 15.6) and +9.38 points on OOD (95% CI 0.0 to 21.9). Both intervals include zero: the pilot does not establish that LoRA is better than three-shot prompting. The observed LoRA improvement over zero-shot is large on these sampled examples, but it also needs confirmation on the full frozen test files.

The 1,024-token generation cap was not reached by any of the 192 generations. LoRA median latency was 25.6 seconds on IID and 25.7 seconds on OOD; p95 latency was 34.6 and 36.2 seconds, respectively, on the local RTX 5060 Laptop GPU. Three-shot prompting was faster here (median 18.3 and 18.0 seconds).

## Limitations

- Results above use 32 examples per split, not the full 300. Do not describe them as a full benchmark or claim a statistically supported gain over the three-shot baseline.
- All invoices are synthetic and text-based. This does not evaluate image/PDF OCR or real vendor documents.
- Held-out renderer families are a proxy for layout shift, not evidence of generalization to real invoice systems.
- Exact match is strict; an omitted optional date or a misplaced vendor key fails the schema and whole-invoice score.
- Arithmetic validation checks internal consistency, not whether the model copied the source facts correctly.
- Do not use the model output without review in financial, accounting, tax, or payment workflows.

## License

Project source code is MIT licensed. The Qwen3.5-2B model card lists Apache-2.0 for the base model; follow that license and its current terms when redistributing the base weights or adapter.
