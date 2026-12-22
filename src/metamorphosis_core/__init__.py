"""Public Python SDK for Metamorphosis (``morph``)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

_rt: Any
try:
    from . import _morph_runtime as _rt

    _NATIVE_AVAILABLE = True
except ImportError:
    from . import _native_fallback as _rt

    _NATIVE_AVAILABLE = False

__version__ = "0.1.0"

_PURE_PARAMS_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[bB]?\s*$")
_EMBEDDED_PARAMS_RE = re.compile(r"(?i)(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*b(?![a-z0-9])")


def native_backend_available() -> bool:
    """Return True when the compiled Rust ``_morph_runtime`` extension is loaded."""
    return _NATIVE_AVAILABLE


def get_runtime_module() -> Any:
    """Return the active runtime backend module (native Rust or pure-Python fallback)."""
    return _rt


def probe() -> dict[str, Any]:
    """Probe CPU, SIMD flags, RAM, OS/WSL2, and GPU capabilities."""
    return json.loads(_rt.probe_system_json())


def bench() -> dict[str, Any]:
    """Run real RAM copy and sequential disk read micro-benchmarks."""
    return json.loads(_rt.run_quick_bench_json())


def _parse_params_b(raw: str) -> float:
    pure_match = _PURE_PARAMS_RE.match(raw)
    if pure_match is not None:
        value = float(pure_match.group(1))
    else:
        embedded_match = _EMBEDDED_PARAMS_RE.search(raw)
        if embedded_match is None:
            raise ValueError(
                f"cannot infer parameter count from model string {raw!r}; "
                "pass a numeric total_params_b, a '<size>B' string, or a ModelMeta dict"
            )
        value = float(embedded_match.group(1))
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"total_params_b must be a finite non-negative number, got {value!r}")
    return value


def _normalize_model_meta(
    model: dict[str, Any] | str | float | int,
    *,
    layers: int,
    attention_layers: int | None,
    hidden_size: int,
    arch: str,
    active_params_b: float | None,
    fmt: str,
    estimated_bytes: int | None,
) -> dict[str, Any]:
    if isinstance(model, dict):
        return dict(model)

    if isinstance(model, bool):
        raise TypeError(
            "model must be a ModelMeta dict, numeric parameter count in billions, or string"
        )

    if isinstance(model, (int, float)):
        total_params_b = float(model)
        if not math.isfinite(total_params_b) or total_params_b < 0.0:
            raise ValueError(
                f"total_params_b must be a finite non-negative number, got {model!r}"
            )
        name = f"{total_params_b:g}B"
    elif isinstance(model, str):
        total_params_b = _parse_params_b(model)
        name = model.strip()
    else:
        raise TypeError(
            "model must be a ModelMeta dict, numeric parameter count in billions, or string"
        )

    return {
        "name": name,
        "total_params_b": total_params_b,
        "layer_count": layers,
        "attention_layer_count": attention_layers,
        "hidden_size": hidden_size,
        "arch": arch,
        "active_params_b": active_params_b,
        "format": fmt,
        "estimated_bytes": estimated_bytes,
    }


def plan(
    model: dict[str, Any] | str | float | int,
    *,
    layers: int = 48,
    attention_layers: int | None = None,
    hidden_size: int = 0,
    arch: str = "dense",
    active_params_b: float | None = None,
    fmt: str = "gguf",
    estimated_bytes: int | None = None,
    mode: str = "balanced",
    draft_model_mb: int = 0,
    hw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Solve a VRAM/RAM/NVMe tier allocation plan for the given model and hardware."""
    model_meta = _normalize_model_meta(
        model,
        layers=layers,
        attention_layers=attention_layers,
        hidden_size=hidden_size,
        arch=arch,
        active_params_b=active_params_b,
        fmt=fmt,
        estimated_bytes=estimated_bytes,
    )
    hw_profile = probe() if hw is None else hw
    raw = _rt.solve_tier_plan_json(
        json.dumps(model_meta),
        json.dumps(hw_profile),
        mode,
        draft_model_mb,
    )
    return json.loads(raw)


def pack_hybrid(
    model_or_repo: str,
    *,
    preset: str = "hybrid-awq-gguf",
    target_vram_gb: float = 8.0,
    output_dir: str | Path = ".",
    execute: bool = False,
    hw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build (or optionally execute) a hybrid quantization recipe."""
    from .hybrid_pack import pack_hybrid as _pack_hybrid

    return _pack_hybrid(
        model_or_repo,
        preset=preset,
        target_vram_gb=target_vram_gb,
        output_dir=output_dir,
        execute=execute,
        hw=hw,
    )


def build_kv_offload_config(
    tier_plan: dict[str, Any],
    *,
    hw: dict[str, Any] | None = None,
    engine: str = "lmcache",
    ssd_swap_dir: str | None = None,
) -> dict[str, Any]:
    """Generate a KV-cache offload configuration from a solved tier plan."""
    from .kv_offload import build_kv_offload_config as _build_kv_offload_config

    return _build_kv_offload_config(
        tier_plan,
        hw=hw,
        engine=engine,
        ssd_swap_dir=ssd_swap_dir,
    )


def get_adapter(name: str, **kwargs: Any) -> Any:
    """Instantiate a runtime backend adapter by name."""
    from .adapters import get_adapter as _get_adapter

    return _get_adapter(name, **kwargs)


def list_adapters() -> list[dict[str, Any]]:
    """List registered runtime backend adapters and their availability."""
    from .adapters import list_adapters as _list_adapters

    return _list_adapters()


def experimental_cuda_status(enabled: bool | None = None) -> dict[str, Any]:
    """Report opt-in experimental CUDA kernel availability and build status."""
    from .kernels.experimental import (
        experimental_cuda_status as _experimental_cuda_status,
    )

    return _experimental_cuda_status(enabled=enabled)


__all__ = [
    "__version__",
    "native_backend_available",
    "get_runtime_module",
    "probe",
    "bench",
    "plan",
    "pack_hybrid",
    "build_kv_offload_config",
    "get_adapter",
    "list_adapters",
    "experimental_cuda_status",
]
