"""Synthetic invoice extraction project."""

import os
from pathlib import Path

__version__ = "0.1.0"

# Keep model weights and compiler caches inside this repository by default. Each
# variable remains overridable for users who prefer a separate cache volume.
_project_root = Path(__file__).resolve().parents[2]
_cache_root = _project_root / ".cache"
os.environ.setdefault("HF_HOME", str(_cache_root / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(_cache_root / "huggingface" / "hub"))
os.environ.setdefault("TORCH_HOME", str(_cache_root / "torch"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_cache_root / "torchinductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(_cache_root / "triton"))
os.environ.setdefault("GRADIO_TEMP_DIR", str(_cache_root / "gradio"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

