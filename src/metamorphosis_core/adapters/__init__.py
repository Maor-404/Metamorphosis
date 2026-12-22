"""Adapter registry and factory helpers for Metamorphosis backends."""

from __future__ import annotations

from typing import Any

from .airllm_stream import AirLLMStreamAdapter
from .base import GenerationResult, RuntimeAdapter
from .exllamav3_adapter import ExLlamaV3Adapter
from .ktransformers_adapter import KTransformersAdapter
from .llamacpp_adapter import LlamaCppAdapter
from .sglang_adapter import SGLangAdapter
from .transformers_adapter import TransformersAdapter
from .vllm_adapter import VLLMAdapter

ADAPTER_CLASSES: dict[str, type[RuntimeAdapter]] = {
    "transformers": TransformersAdapter,
    "llamacpp": LlamaCppAdapter,
    "exllamav3": ExLlamaV3Adapter,
    "ktransformers": KTransformersAdapter,
    "vllm": VLLMAdapter,
    "sglang": SGLangAdapter,
    "airllm_stream": AirLLMStreamAdapter,
}


def get_adapter(name: str, **kwargs: Any) -> RuntimeAdapter:
    """Instantiate a registered runtime adapter by backend name."""
    normalized = name.strip().lower().replace("-", "_")
    adapter_cls = ADAPTER_CLASSES.get(normalized)
    if adapter_cls is None:
        supported = ", ".join(sorted(ADAPTER_CLASSES))
        raise ValueError(
            f"Unknown backend adapter '{name}'. Supported adapters: {supported}"
        )
    return adapter_cls(**kwargs)


def list_adapters() -> list[dict[str, Any]]:
    """Return availability metadata for all registered runtime adapters."""
    return [adapter_cls().availability_info() for adapter_cls in ADAPTER_CLASSES.values()]


__all__ = [
    "ADAPTER_CLASSES",
    "AirLLMStreamAdapter",
    "ExLlamaV3Adapter",
    "GenerationResult",
    "KTransformersAdapter",
    "LlamaCppAdapter",
    "RuntimeAdapter",
    "SGLangAdapter",
    "TransformersAdapter",
    "VLLMAdapter",
    "get_adapter",
    "list_adapters",
]
