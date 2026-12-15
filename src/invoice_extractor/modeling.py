from __future__ import annotations

from pathlib import Path

from .prompts import messages_for_invoice


def resolve_revision(model_name: str, revision: str, adapter_path: Path | None = None) -> str:
    if adapter_path is not None and revision in {"auto", "main"}:
        manifest_path = adapter_path / "adapter_manifest.json"
        if manifest_path.is_file():
            import json
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("base_model_name") == model_name and manifest.get("base_model_revision"):
                return manifest["base_model_revision"]
    return "main" if revision == "auto" else revision


def _imports():
    try:
        from unsloth import FastLanguageModel
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Model support is optional. Create the documented Python 3.12 environment, "
            "install a CUDA-enabled PyTorch build, then install Unsloth and the training extras."
        ) from exc
    return torch, FastLanguageModel


def load_model(model_name: str, revision: str = "main", sequence_length: int = 4096,
               adapter_path: Path | None = None, for_training: bool = False):
    torch, fast_model = _imports()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. This project is configured for local GPU use.")
    actual_revision = resolve_revision(model_name, revision, adapter_path)
    model, processor = fast_model.from_pretrained(
        model_name=model_name,
        revision=actual_revision,
        max_seq_length=sequence_length,
        load_in_4bit=False,
        load_in_16bit=True,
        full_finetuning=False,
    )
    # Qwen3.5 is a vision-language checkpoint; this project trains on text only.
    # Unsloth may return its multimodal processor, so use the contained tokenizer
    # for text templates, token IDs, generation, and the text-only adapter bundle.
    tokenizer = getattr(processor, "tokenizer", processor)
    if adapter_path is not None:
        if not adapter_path.is_dir():
            raise FileNotFoundError(f"Adapter directory does not exist: {adapter_path}")
        try:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=for_training)
        except Exception as exc:
            raise RuntimeError(f"Could not attach LoRA adapter at {adapter_path}: {exc}") from exc
    if for_training:
        return model, tokenizer, torch
    fast_model.for_inference(model)
    model.eval()
    return model, tokenizer, torch


def _template(tokenizer, messages: list[dict], tokenize: bool):
    kwargs = {"tokenize": tokenize, "add_generation_prompt": True, "enable_thinking": False}
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except (TypeError, ValueError):
        kwargs.pop("enable_thinking")
        return tokenizer.apply_chat_template(messages, **kwargs)


def prompt_text(tokenizer, invoice_text: str, examples: list[dict] | None = None,
                retry_after: str | None = None) -> str:
    return _template(tokenizer, messages_for_invoice(invoice_text, examples, retry_after), tokenize=False)


def prompt_token_ids(tokenizer, invoice_text: str, examples: list[dict] | None = None) -> list[int]:
    ids = _template(tokenizer, messages_for_invoice(invoice_text, examples), tokenize=True)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


class LocalModelRunner:
    def __init__(self, model_name: str, revision: str = "main", sequence_length: int = 4096,
                 adapter_path: Path | None = None, max_new_tokens: int = 1024):
        self.model, self.tokenizer, self.torch = load_model(
            model_name, revision, sequence_length, adapter_path, for_training=False
        )
        self.max_new_tokens = max_new_tokens
        self.sequence_length = sequence_length
        self.last_generation_tokens = 0
        self.last_generation_hit_token_limit = False
        self.device = next(self.model.parameters()).device
        self.resolved_revision = getattr(self.model.config, "_commit_hash", None) or resolve_revision(
            model_name, revision, adapter_path
        )

    def generate(self, invoice_text: str, examples: list[dict] | None = None,
                 retry_after: str | None = None) -> str:
        prompt = prompt_text(self.tokenizer, invoice_text, examples, retry_after)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        if inputs["input_ids"].shape[1] + self.max_new_tokens > self.sequence_length:
            raise ValueError(
                f"Prompt has {inputs['input_ids'].shape[1]} tokens plus {self.max_new_tokens} reserved for output, exceeding "
                f"{self.sequence_length}; increase sequence length if GPU memory permits."
            )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0, inputs["input_ids"].shape[1]:]
        self.last_generation_tokens = int(generated.numel())
        self.last_generation_hit_token_limit = self.last_generation_tokens >= self.max_new_tokens
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

