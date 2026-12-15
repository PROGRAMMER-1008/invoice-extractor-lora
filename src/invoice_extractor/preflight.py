from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import sys


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect() -> dict:
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            package: _version(package)
            for package in ("torch", "unsloth", "transformers", "trl", "fastapi", "gradio")
        },
        "cuda_available": False,
        "gpu": None,
        "gpu_total_vram_bytes": None,
        "gpu_free_vram_bytes": None,
        "compute_capability": None,
        "bf16_supported": None,
        "cuda_runtime_version": None,
        "cache_locations": {
            key: os.environ.get(key)
            for key in ("HF_HOME", "HF_HUB_CACHE", "TORCH_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
        },
        "warnings": [],
    }
    if sys.version_info < (3, 12) or sys.version_info >= (3, 14):
        report["warnings"].append("Use the project Python 3.12 environment for the full training stack.")
    try:
        import torch
        report["packages"]["torch"] = torch.__version__
        report["cuda_runtime_version"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if report["cuda_available"]:
            report["gpu"] = torch.cuda.get_device_name(0)
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            report["gpu_free_vram_bytes"] = int(free_bytes)
            report["gpu_total_vram_bytes"] = int(total_bytes)
            report["compute_capability"] = list(torch.cuda.get_device_capability(0))
            report["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        else:
            report["warnings"].append("PyTorch is installed but cannot see a CUDA GPU.")
    except ImportError:
        report["warnings"].append("PyTorch is not installed in the active environment.")
    if report["packages"]["unsloth"] is None:
        report["warnings"].append("Unsloth is not installed in the active environment.")
    if report["packages"]["transformers"] is None:
        report["warnings"].append("Transformers is not installed in the active environment.")
    elif not report["packages"]["transformers"].split(".")[0].isdigit() or int(
        report["packages"]["transformers"].split(".")[0]
    ) < 5:
        report["warnings"].append("Qwen3.5 fine-tuning requires Transformers v5 or newer.")
    return report


def main() -> None:
    print(json.dumps(collect(), indent=2))


if __name__ == "__main__":
    main()

