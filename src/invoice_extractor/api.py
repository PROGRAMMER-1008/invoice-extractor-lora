from __future__ import annotations

import os
import threading
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .metrics import arithmetic_audit, parse_output
from .modeling import LocalModelRunner

app = FastAPI(
    title="Invoice Extractor LoRA",
    version="0.1.0",
    description="Local extraction of synthetic GST invoice text into validated JSON.",
)
_generation_lock = threading.Lock()


class ExtractRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    invoice_text: str = Field(min_length=1, max_length=16000)


class ExtractResponse(BaseModel):
    extraction: dict | None
    schema_valid: bool
    retry_used: bool
    generation_tokens: int
    generation_hit_token_limit: bool
    arithmetic_consistent: bool | None
    warnings: list[str]
    latency_ms: float


@lru_cache(maxsize=1)
def _get_engine() -> LocalModelRunner:
    adapter_value = os.environ.get("INVOICE_ADAPTER_PATH", "").strip()
    if not adapter_value:
        raise RuntimeError("Set INVOICE_ADAPTER_PATH to a saved adapter directory.")
    adapter = Path(adapter_value).expanduser().resolve()
    if not adapter.is_dir():
        raise RuntimeError(f"Adapter directory does not exist: {adapter}")
    model_name = os.environ.get("INVOICE_MODEL_NAME", "Qwen/Qwen3.5-2B")
    revision = os.environ.get("INVOICE_MODEL_REVISION", "auto")
    sequence_length = int(os.environ.get("INVOICE_SEQUENCE_LENGTH", "4096"))
    max_new_tokens = int(os.environ.get("INVOICE_MAX_NEW_TOKENS", "1024"))
    return LocalModelRunner(model_name, revision, sequence_length, adapter, max_new_tokens)


@app.get("/health")
def health() -> dict:
    adapter_path = os.environ.get("INVOICE_ADAPTER_PATH", "").strip()
    return {
        "status": "ok",
        "model_configured": bool(adapter_path and Path(adapter_path).expanduser().is_dir()),
        "execution": "local",
    }


@app.post("/extract", response_model=ExtractResponse)
def extract(request: ExtractRequest) -> ExtractResponse:
    try:
        with _generation_lock:
            engine = _get_engine()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Local model unavailable. Check adapter files and GPU access.") from exc

    started = time.perf_counter()
    retry_used = False
    try:
        with _generation_lock:
            raw = engine.generate(request.invoice_text)
            value, error = parse_output(raw)
            if error is not None:
                retry_used = True
                raw = engine.generate(request.invoice_text, retry_after=raw)
                value, error = parse_output(raw)
            tokens = engine.last_generation_tokens
            limited = engine.last_generation_hit_token_limit
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    warnings: list[str] = []
    if limited:
        warnings.append("Generation reached its token limit and may be incomplete.")
    if error is not None:
        warnings.append("The model output did not satisfy the JSON schema after one retry.")
        value = None
        consistent = None
    else:
        audit = arithmetic_audit(value)
        consistent = audit["consistent"]
        if not consistent:
            warnings.append("Extracted fields failed arithmetic consistency checks; values were not changed.")
    elapsed_ms = (time.perf_counter() - started) * 1000
    return ExtractResponse(
        extraction=value,
        schema_valid=value is not None,
        retry_used=retry_used,
        generation_tokens=tokens,
        generation_hit_token_limit=limited,
        arithmetic_consistent=consistent,
        warnings=warnings,
        latency_ms=round(elapsed_ms, 2),
    )

