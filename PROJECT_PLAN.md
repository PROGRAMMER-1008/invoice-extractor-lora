# Invoice Extractor LoRA Project Plan

Prepared 13 November 2026 and updated 19 November 2026

## Purpose and recommendation

Build a small, reproducible NLP project that fine-tunes an open language model to extract structured fields from noisy, text-based Indian GST invoices. The model receives invoice text and returns a versioned JSON object. The project must measure whether LoRA fine-tuning helps on both familiar and unseen layouts, then expose the result through a local API and demo.

Use synthetic data only, Qwen3.5-2B as the primary model, and BF16 or FP16 LoRA through a currently supported Unsloth workflow. Make the user's local RTX 5060 Laptop GPU the primary training and inference device. The machine reports 8 GiB of GPU memory and compute capability 12.0. Unsloth currently documents Windows and RTX 50-series support, so begin with a local Windows environment and use a supported CUDA/PyTorch/Unsloth combination. Do not require a paid API, cloud account with billing, paid GPU, hosted inference, or paid deployment.

The project can be designed without software, API, cloud, or hosting charges by using the existing local machine and free/open-source tooling. Local GPU use still consumes electricity, so literal zero marginal energy cost depends on the user's power situation. No third-party compute is needed for the required path. A fixed 18-day completion promise is not credible; treat the schedule below as milestones, and treat measured model gains as unknown until the frozen evaluation is run.

## Implementation result (19 November 2026)

The repository is implemented under `invoice-extractor-lora/`. It includes the versioned schema, deterministic 16-layout generator, frozen data manifest, response-only LoRA training, zero-shot/three-shot/LoRA benchmark, paired bootstrap, local FastAPI endpoint, and Gradio UI. Generated data, downloaded model files, checkpoints, and raw predictions remain local; no paid API, cloud, or hosting service was used.

The local RTX 5060 Laptop GPU completed Qwen3.5-2B BF16 LoRA training: 2,000 synthetic training examples, three epochs, 750 steps, selected checkpoint 750, final validation loss `2.444080564600881e-06`. The adapter SHA-256 is `60238bfc01bd23f2b01e94a826cafaddf3b9be66dc0d904a8b9231f9ae0f1dd2`.

To finish the evaluation sooner, the measured pilot uses 32 reproducibly sampled examples per test split, balanced across layout families. On this subset, LoRA was exact on 32/32 IID and 32/32 OOD; three-shot was exact on 30/32 IID and 29/32 OOD; zero-shot was exact on 0/32 in either split. The paired 95% bootstrap intervals for LoRA versus three-shot include zero on both splits, so the pilot does not establish a reliable improvement over three-shot. See `artifacts/results/20261119T153923Z/summary.json`, the README, and the model card for full metrics. Run the benchmark without `--limit` to evaluate all 300 examples in each test split before making a broad quality claim.

The task is **text extraction**, not image OCR. OCR-style spacing and character noise can be simulated in generated text, but the project must not claim to read scanned invoice images.

## Review of the supplied Claude brief

| Keep | Improve | Reason |
|---|---|---|
| Generate invoices from structured truth, then render text | Version the schema and generator, seed every split, hash each dataset, and freeze test records | Makes labels traceable and reruns comparable |
| Use synthetic invoices instead of private invoices | Keep synthetic data as the required scope; make public real-world data a later extension | Avoids privacy and licensing work in the core project and keeps claims honest |
| Compare an untuned model with the tuned model | Add a separate in-distribution test and held-out-layout test; report paired uncertainty | Separates basic extraction performance from layout generalization |
| Train only on answer tokens | Verify the chat template and response-token mask with an inspected batch | Incorrect masking can silently train on the invoice text or miss the answer |
| Analyze errors, track loss, save adapters | Save the full run manifest and raw predictions alongside metrics | A loss curve alone cannot reproduce or substantiate a result |
| Build a local API and Dockerfile | Make local inference the required demo; make cloud hosting optional | Avoids turning the portfolio project into a dependency on changing free hosting terms |
| Try a larger model, alternate rank, or learning curve | Make these stretch experiments after the first valid benchmark | Complete and measure the primary system before spending local GPU time on experiments |

### Important corrections to the technical assumptions

- **Primary model:** Qwen3.5-2B is a reasonable starting point. Its current model card lists an Apache-2.0 license and describes task-specific fine-tuning as an intended use. Record the exact model revision and license in the run manifest and model card.
- **Local GPU fit:** this machine reports an RTX 5060 Laptop GPU with 8 GiB VRAM. Unsloth's current guide estimates about 5 GB for Qwen3.5-2B BF16 LoRA and about 10 GB for 4B, so 2B is the realistic primary size. The 5 GB estimate is not a guarantee for every sequence length or runtime; Windows/display use, context length, and other GPU processes consume memory too. Start with batch size 1, gradient checkpointing, and a short sequence-length smoke test. Keep 0.8B as the no-cost fallback if 2B does not fit reliably. Do not plan 4B training on this GPU.
- **Fine-tuning format and platform:** the current Unsloth Qwen3.5 guide requires Transformers v5 and warns against 4-bit QLoRA for this model family. Current Unsloth install docs describe Windows and RTX 50-series support. Begin with ordinary LoRA on Windows; select BF16 only when PyTorch reports it supported, otherwise use a verified FP16 path. Do a one-batch smoke run before committing to a full training run.
- **Hosted GPU access:** remove claims such as “30 free Kaggle hours” or “a free T4 is available.” Colab explicitly says GPU types and usage limits vary, are not guaranteed, and are not published as fixed quotas. Hosted GPU notebooks are now an optional backup, not the primary path.
- **Hosted baselines:** a Groq model is not part of the required benchmark. Free model availability, rates, and limits change; current model documentation also includes metered models. If an external model is tried, make it opt-in, check the current plan and model price first, cap requests, and skip it if any billing setup is needed.
- **Hosted demo:** Hugging Face Spaces can sleep on free hardware, and hardware options/eligibility can change. A hosted Space is optional only after verifying that the selected hardware is explicitly free and no paid upgrade is enabled. The local demo is the completion requirement.
- **Unseen layouts:** eight layouts with only two held out provide weak evidence. Use multiple layout families and report performance separately on records whose layout was seen and on layouts excluded from training.

## Machine-specific compute plan

The available Windows machine reports an **NVIDIA GeForce RTX 5060 Laptop GPU**, **8,151 MiB total VRAM** (about 8 GiB), and compute capability **12.0**. This is a useful local training GPU. It removes the need to depend on Colab or Kaggle for the core result, while its VRAM still sets a real model-size limit.

- Keep Qwen3.5-2B as the main experiment. Current Unsloth documentation estimates about 5 GB for its BF16 LoRA setup, but treat that as a starting estimate, not a peak-memory guarantee.
- Do not schedule a Qwen3.5-4B BF16 LoRA run on this machine: the documented estimate is about 10 GB before Windows/display usage and other memory overhead.
- Use batch size 1 and gradient checkpointing first. Start with a 1,024-token sequence limit, measure the data's token lengths, then increase only if an entire training step fits without OOM. If 2B does not fit robustly, use 0.8B for a completed run and report the size change.
- The frozen implementation data measures 1,561 maximum prompt-plus-target tokens (p99 1,503), so the implemented config uses a 1,600-token cap and explicitly rejects longer rows instead of truncating.
- Generation context is sized separately from training: the measured 3-shot evaluation prompts reach 2,993 tokens, and expected JSON targets reach 906 tokens. The local benchmark and API therefore use a 4,096-token context and a 1,024-token output cap, and record when a generation reaches that cap.
- Use a separate local virtual environment; verify that PyTorch sees the GPU and reports its precision support before training. Do not install CUDA/PyTorch packages globally. Pin the working versions after a smoke run.
- Run the API and UI locally on the same GPU. A hosted demo is optional and not needed for the portfolio deliverable.
- Local runs avoid hosted compute charges, but use the laptop's electricity and produce heat. Use the 3-seed and learning-curve experiments only after the primary benchmark is saved.

## Project scope and output contract

### Input and output

Input is plain text from one synthetic Indian GST invoice. Output is exactly one JSON object matching `invoice_v1.schema.json`. The model extracts what is present; it does not calculate or invent values that are absent. Missing or unreadable values use `null` (and an empty `line_items` array only when no item can be read). The API may flag arithmetic inconsistencies, but must not silently rewrite extracted values to make totals balance.

Recommended v1 fields:

- `schema_version`
- `invoice_number`, `invoice_date`, and optional `due_date`
- `currency` (start with INR)
- `vendor` and `buyer` objects, each with `name` and `gstin`
- `line_items`, each with `description`, `quantity`, `unit_price`, `amount`, and `tax_rate`
- `subtotal`, `taxes` (named components such as CGST, SGST, or IGST), and `total`

Use ISO dates (`YYYY-MM-DD`), explicit `null`s, and decimal strings for quantities and money. Use Python `Decimal` and a documented two-decimal rounding rule in the generator and arithmetic validator. The generator creates the source values and all expected arithmetic; the model only extracts the printed values. Start with INR and GST. Other currencies, tax systems, images, OCR engines, and extra fields are extensions, not v1 requirements.

Synthetic GSTIN-like values and names must be clearly described as fabricated. Never include real invoices, real personal data, credentials, or user-submitted data in the generated benchmark. Do not log submitted invoice text in the API.

## Data design

Create 16 or more distinct layout templates grouped into recognizable layout families. Use a seeded master record generator, then render each record into text. Apply controlled noise only after rendering: spacing, line breaks, label aliases, punctuation, and a small set of OCR-like character substitutions. Keep the source truth untouched. Avoid noise that deletes the only evidence for a label except in a separate ambiguity/omission challenge set, where the expected answer is explicitly null.

Split by layout family before generating examples, and maintain deterministic split manifests:

| Split | Target | Layout policy | Purpose |
|---|---:|---|---|
| Train | 2,000 | 12 layout families | Fine-tune the model |
| Validation | 200 | Same 12 families, new invoice records | Select checkpoints and settings |
| Test IID | 300 | Same 12 families, fresh records and entity seed | Measure performance on familiar layouts |
| Test OOD | 300 | Four or more layout families never used for training, prompt examples, or tuning | Measure layout generalization |

Generate and freeze each split once. Keep invoice IDs unique across splits. Save the seed, schema version, template-family assignment, noise settings, entity seed, record counts, and SHA-256 hashes in a manifest. Do not inspect test results to tune a prompt or training setting. The 3-shot baseline may use training examples only. Publish the synthetic generator and clearly identify all data as synthetic.

For “grand” scope, add optional challenge slices only after the main splits work: missing fields, ambiguous date formats, line-item count extremes, unseen vendor names, and stronger OCR-like noise. Report those slices separately; do not mix them into the headline score without explanation.

## Evaluation protocol

Write the evaluator before training. It must load a frozen test manifest, run every model against the same invoice text, and save raw generated text, parsed predictions, per-example results, aggregate metrics, latency, configuration, and model revision. Never score only a repaired response.

Required baselines, all using the same base checkpoint and fixed decoding settings:

1. Base model, zero-shot.
2. Base model, three-shot with examples from the training split only.
3. Base model plus the LoRA adapter.

Required metrics, reported separately for Test IID and Test OOD:

- Raw valid-JSON rate and schema-valid rate.
- Normalized exact accuracy for each scalar field and macro field accuracy.
- Line-item precision/recall/F1 with a documented item-matching and normalization rule.
- Whole-invoice exact match after deterministic normalization.
- Arithmetic consistency rate for line amounts, subtotal, tax components, and total.
- Missing-field/abstention accuracy on the challenge slice.
- Median and 95th-percentile latency on a named machine/runtime, including model load policy and decoding settings.

Normalization may canonicalize dates, whitespace, and decimal formatting, but must not erase meaningful differences. Preserve raw outputs so readers can inspect errors. Report API JSON-repair/retry success as a separate serving metric; it is not the raw-model valid-JSON score.

Use a paired bootstrap confidence interval for the tuned-minus-baseline change in whole-invoice exact match, using the same test invoices for both systems. If the interval includes zero, describe the result as inconclusive; do not claim a measured improvement. Keep the headline result tied to the actual test slice and include the synthetic-data limitation. The local GPU makes a 3-seed comparison more practical; do it after the primary run if time, memory, and laptop thermals permit.

## Training plan

1. Pin the exact model revision and working Python/library versions in a run manifest. Start from the current official Unsloth Qwen3.5 2B workflow rather than copying an old generic notebook verbatim.
2. Use the local RTX 5060 Laptop GPU. Record free VRAM, driver/CUDA/PyTorch versions, compute capability, and BF16 support. Close other GPU-heavy apps during training. Select BF16 when supported; otherwise use the verified FP16 path. Keep hosted notebook instructions as fallback only.
3. Create a fresh local virtual environment using the currently supported Windows installation path. Verify PyTorch CUDA access and run Unsloth's supported model-load check before adding project code. Do not install packages globally or alter other repositories.
4. Run one forward/backward/update batch at batch size 1, short sequence length, and gradient checkpointing; save and reload the adapter, then generate one sample before launching the full run. If the GPU runs out of memory, reduce sequence length first and then try Qwen3.5-0.8B. Do not change to QLoRA simply to force a fit.
5. Format each sample with the model's supported chat template. Mask loss on prompt/invoice tokens and train on the response JSON plus the intended end token. Inspect decoded labels to verify that only response tokens contribute to loss.
6. Begin with rank 16, alpha 16, dropout 0, learning rate around `2e-4`, batch size 1, gradient accumulation, gradient checkpointing, and maximum sequence length selected from the measured token-length distribution. Start at 1,024 tokens and increase only after the full training batch fits; do not truncate away fields. Train for at most three epochs and select a checkpoint using validation metrics, not test metrics. Treat these values as starting settings to record and revise, not guaranteed best settings.
7. Save checkpoints and trainer state to local disk on a schedule that can resume after interruption. Never put weights in Git. Hub or Drive upload is optional and only for backup/release; the training run must not depend on it.
8. Save CSV/JSON training logs, the final adapter, tokenizer/chat-template details, package versions, precision, GPU, seeds, data hashes, and the selected checkpoint ID.

Do not make a 4B comparison or rank sweep a prerequisite. The current Unsloth guide estimates about 10 GB for 4B BF16 LoRA, above this GPU's 8 GiB capacity. A learning curve (250/500/1,000/2,000 examples) and rank 8 vs. 16 are useful local stretch experiments after the primary benchmark. If GPU memory or laptop thermals become limiting, finish the main run first and report the constraint rather than moving to paid compute.

## Local serving and demo

Build a small FastAPI service with `/health` and `/extract` that runs the local adapter on the RTX 5060 GPU when available. Validate request size and output shape with Pydantic. Use a bounded generation length and one retry only when raw generation cannot be parsed or fails the schema. Return the extraction and validation warnings; do not claim that syntactically valid output is correct. Keep raw invoice text out of application logs and make the service bind to localhost by default. Also document a CPU fallback for a small smoke demo, with no performance guarantee.

Provide a simple local UI (for example, a small Gradio app calling the local API) with a synthetic sample button, editable invoice text, JSON output, and validation warnings. This local GPU demo is the primary showcase. Keep Docker as an optional local packaging path. A cloud-hosted Space or remote API is not required for a finished project. If a free host is explored later, re-check its current price and hardware before launch, keep paid hardware disabled, and remove the demo if the $0 condition cannot be maintained.

GGUF/Ollama export is optional. Only include it after confirming that current conversion tooling supports the selected Qwen3.5 checkpoint and adapter. The primary inference path should be the tested Transformers/Unsloth path so model conversion is not a release blocker.

## Repository layout

```text
invoice-extractor-lora/
  README.md
  pyproject.toml
  .gitignore
  configs/
    train.yaml
    eval.yaml
  data_gen/
    schema.py
    records.py
    layouts/
    noise.py
    generate.py
  data/
    README.md
    manifests/
  train/
    train_lora.py
    notebook.ipynb
  eval/
    run_benchmark.py
    metrics.py
    normalize.py
    results/
  src/invoice_extractor/
    inference.py
    validation.py
    api.py
    ui.py
  serve/
    Dockerfile
  tests/
  docs/
    model_card.md
    data_card.md
    error_analysis.md
    experiments.md
  .github/workflows/ci.yml
```

Generated checkpoints, caches, and downloaded base weights must be ignored by Git. Keep the code, configs, small metric outputs, synthetic manifests, and documentation in the repository. CI should run only lightweight CPU checks and must not download weights or train a model. If free CI minutes or service settings are unclear, make the same checks runnable locally and keep CI optional.

## Milestones and completion gates

1. **Scaffold and budget guardrails:** new repository, license review, dependency lock, no credentials, no paid provider dependency, explicit model/data scope.
2. **Schema and generator:** deterministic records, arithmetic checks, layout families, noise controls, split manifests and hashes.
3. **Evaluator and baselines:** raw output capture, normalization, required metrics, zero-shot and 3-shot scores on both frozen test slices.
4. **Primary fine-tune:** one-batch smoke test, response-only masking verified, adapter saved/reloaded, validation-selected checkpoint, logs and run manifest saved.
5. **Error analysis:** inspect at least 30 representative errors, group them by failure type, make a documented data or prompt change, then compare v1 and v2 on the same frozen tests.
6. **Local product path:** API, UI, payload validation, bounded retry, local run instructions, optional Docker path.
7. **Reproducible release:** README, data/model cards, results JSON, known limits, setup instructions, hardware/runtime disclosure, and a resume line populated only from the saved result file.

The project is complete when another person can regenerate the synthetic data, reproduce the evaluation protocol, load the locally saved adapter, run the local GPU demo, and understand the model's measured limits. If the 2B run exceeds available VRAM, use the documented 0.8B fallback and report it accurately; do not label the fine-tune complete until an adapter and measured result exist.

## Zero-cost operating rules

- Never enter a card, activate a paid plan, select paid cloud hardware, or enable a paid API for this project.
- Use the existing local GPU and free/open-source software as the required path. If a provider asks for billing details or presents a paid selection, stop and continue locally or wait.
- Keep Groq/other hosted inference out of required code and CI. Never send invoice text to an external API.
- Do not create billable cloud VMs, persistent disks, storage buckets, managed databases, endpoints, or paid Space hardware.
- Check service pricing and account settings immediately before any optional upload or demo. Public code and local execution are the default release path.
- Keep a `COST_POLICY.md` or README section listing the services used, their free-only role, and the checks made before using them. The target is $0 in software/API/hosting fees; local GPU use still consumes electricity.

## README and portfolio evidence

Put one re-runnable measured result near the top of the README, with a link to the exact `results.json` and a clear label such as “synthetic, held-out-layout test.” Include the base model, tuned model, test count, hardware, precision, run ID, and confidence interval. Add:

- A concise architecture diagram and a few synthetic input/output examples.
- Data generation and split policy, with test leakage safeguards.
- Training command/notebook, evaluation command, and local demo command.
- Model and data licenses, versions, and reproducibility manifest.
- Known limits: synthetic text only, no image OCR, held-out layouts are a proxy rather than real invoices, and exact failure categories from error analysis.
- A model card with intended use, limitations, training data, base model, adapter details, evaluation, and reproducibility.

Only after running and saving the results, fill a resume line such as:

> Fine-tuned Qwen3.5-2B with LoRA on 2,000 synthetic Indian GST invoices; whole-invoice exact match changed from **[measured base result]** to **[measured tuned result]** on **[named test slice and count]**, with a **[measured]** 95% paired confidence interval; shipped a local FastAPI extraction demo.

If the change is inconclusive or negative, say that honestly and state what the error analysis found. Do not pre-write a performance claim.

## Ready-to-paste handoff for another AI coding agent

> Review the existing `invoice-extractor-lora` repository and its actual artifacts first. Do not recreate completed work. Finish any benchmark in progress, inspect failures, run the documented local API/UI path, and close remaining gaps in the code, results, and docs. The hard budget is $0 in software/API/hosting fees: do not use paid APIs, paid compute, billing-enabled cloud, paid hosting, or paid upgraded cloud hardware; do not ask me to add a payment method. The user has an RTX 5060 Laptop GPU with 8 GiB VRAM running Windows; use it as the primary training and inference device. Check GPU memory and CUDA/PyTorch compatibility, use the currently supported Unsloth Windows install path, and use the existing Qwen3.5-2B BF16/FP16 LoRA run unless evidence shows a concrete issue. The documented 2B LoRA estimate is about 5 GB; sequence length and Windows GPU use can raise actual memory, so reduce sequence length or use Qwen3.5-0.8B if needed. Do not plan 4B LoRA on this 8 GiB GPU and do not use QLoRA by default for Qwen3.5. The task is extraction from synthetic text invoices, not image OCR. Preserve the versioned JSON schema, deterministic synthetic generator, layout-family split with separate IID and held-out-layout tests, zero-shot/3-shot baselines, and paired evaluation. Mask training loss to response tokens and verify the mask. Preserve raw generations and score them before any serving retry. Save every run's model revision, versions, hardware, precision, seeds, data hashes, settings, predictions, and results. Never claim improvement unless the frozen paired test shows it. Do not put weights, secrets, or caches in Git. Keep model hosting and external APIs optional and out of the completion criteria. Before adding any dependency or provider, confirm that the required path is free and record the check; if it is unclear or paid, leave it out and continue locally. At each milestone, report files changed, commands run, results, and remaining work. Do not stop at a scaffold or make claims unsupported by the saved artifacts.

## Source links checked for this revision

- [Qwen3.5-2B model card](https://huggingface.co/Qwen/Qwen3.5-2B) — current model identity, intended fine-tuning use, and license.
- [Unsloth Qwen3.5 fine-tuning guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune) — current model sizes, LoRA memory estimates, Transformers requirement, T4 kernel note, and QLoRA warning.
- [Unsloth Windows installation guide](https://unsloth.ai/docs/get-started/install/windows-installation) and [requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements) — native Windows installation paths and RTX 50-series support.
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) — free GPU access, changing limits, and runtime variability.
- [Hugging Face Spaces overview](https://huggingface.co/docs/hub/spaces-overview) — current hardware options, cost notes, and free-space sleep behavior.
- [Groq supported models](https://console.groq.com/docs/models) and [rate limits](https://console.groq.com/docs/rate-limits) — optional provider/model pricing and changing usage limits.
