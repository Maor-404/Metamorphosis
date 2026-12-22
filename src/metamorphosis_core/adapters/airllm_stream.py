"""AirLLM-style NVMe shard-streaming adapter backed natively by ShardRingBuffer."""

from __future__ import annotations

import importlib.util
import json
import os
import time
from typing import Any

from .base import GenerationResult, RuntimeAdapter


def _module_available(package_name: str) -> bool:
    """Return True if ``package_name`` can be resolved without importing it."""
    try:
        return importlib.util.find_spec(package_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


class AirLLMStreamAdapter(RuntimeAdapter):
    """Layer-wise NVMe shard streamer paired with Metamorphosis's ``ShardRingBuffer``."""

    name = "airllm_stream"
    display_name = "AirLLM NVMe Shard Streamer"
    required_packages = ()
    supports_formats = (
        "safetensors",
        "gguf",
        "mxfp4",
        "exl3",
        "hybrid-awq-gguf",
        "hf-transformers",
    )

    def is_available(self) -> bool:
        """Return True when ``airllm`` or ``torch`` is installed for tensor execution."""
        return _module_available("airllm") or _module_available("torch")

    def availability_info(self) -> dict[str, Any]:
        """Report native ring-buffer readiness alongside honest LLM execution availability."""
        present = [pkg for pkg in ("airllm", "torch") if _module_available(pkg)]
        available = self.is_available()
        missing = [] if available else ["airllm", "torch"]
        return {
            "name": self.name,
            "display_name": self.display_name,
            "available": available,
            "status": "available" if available else "backend_unavailable",
            "missing_packages": missing,
            "supports_formats": list(self.supports_formats),
            "ring_buffer_ready": True,
            "execution_packages_present": present,
        }

    def build_load_plan(
        self,
        model_id: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build an NVMe shard-streaming execution plan referencing ``ShardRingBuffer``."""
        from metamorphosis_core import native_backend_available

        window_size = int(kwargs.get("window_size", 2))
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")

        raw_paths = kwargs.get("shard_paths") or []
        shard_paths = [os.fspath(p) for p in raw_paths]

        nvme_stream_layers = int(tier_plan.get("nvme_stream_layers", 0))
        pinned_ram_layers = int(tier_plan.get("pinned_ram_layers", 0))
        vram_layers = int(tier_plan.get("vram_layers", 0))
        total_layers = int(tier_plan.get("total_layers", 0))

        warnings = [str(w) for w in tier_plan.get("warnings", [])]
        if nvme_stream_layers > 0:
            slow_note = (
                f"Streaming {nvme_stream_layers} cold layer(s) from NVMe via ShardRingBuffer "
                f"(window_size={window_size}); token latency will be bounded by disk read bandwidth."
            )
            if slow_note not in warnings:
                warnings.append(slow_note)

        return {
            "backend": self.name,
            "model": model_id,
            "window_size": window_size,
            "total_layers": total_layers,
            "vram_layers": vram_layers,
            "pinned_ram_layers": pinned_ram_layers,
            "nvme_stream_layers": nvme_stream_layers,
            "vram_weights_bytes": int(tier_plan.get("vram_weights_bytes", 0)),
            "pinned_ram_weights_bytes": int(tier_plan.get("pinned_ram_weights_bytes", 0)),
            "nvme_weights_bytes": int(tier_plan.get("nvme_weights_bytes", 0)),
            "recommended_quant": tier_plan.get("recommended_quant"),
            "compression": kwargs.get("compression"),
            "shard_paths": shard_paths,
            "ring_buffer": {
                "class": "ShardRingBuffer",
                "window_size": window_size,
                "prefetch_strategy": "async_lookahead_mmap",
                "native_backend_available": native_backend_available(),
                "shard_count": len(shard_paths),
            },
            "warnings": warnings,
        }

    @staticmethod
    def stream_shards(
        shard_paths: list[str],
        window_size: int = 2,
        access_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        """Exercise ``ShardRingBuffer`` over real shard files and return telemetry stats."""
        from metamorphosis_core import get_runtime_module

        paths = [os.fspath(p) for p in shard_paths]
        indices = list(range(len(paths))) if access_indices is None else [int(i) for i in access_indices]
        runtime = get_runtime_module()
        stats_raw = runtime.simulate_ring_buffer_json(paths, int(window_size), indices)
        return dict(json.loads(stats_raw))

    def generate(
        self,
        model_id: str,
        prompt: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> GenerationResult:
        """Stream shard telemetry when supplied and execute via AirLLM only if installed."""
        load_plan = self.build_load_plan(model_id, tier_plan, **kwargs)
        warnings = list(load_plan.get("warnings", []))

        shard_paths = load_plan["shard_paths"]
        if shard_paths:
            stats = self.stream_shards(
                shard_paths,
                window_size=load_plan["window_size"],
                access_indices=kwargs.get("access_indices"),
            )
            load_plan["ring_buffer_stats"] = stats

        if kwargs.get("dry_run"):
            return GenerationResult(
                model=model_id,
                backend=self.name,
                status="dry_run_plan",
                text="",
                elapsed_ms=0.0,
                measured_tokens_per_sec=None,
                load_plan=load_plan,
                warnings=warnings,
            )

        has_airllm = _module_available("airllm")
        has_torch = _module_available("torch")
        if not has_airllm:
            detail = (
                "Package 'torch' is installed, but 'airllm' is missing for layer-wise LLM "
                "generation. Install with: pip install airllm"
                if has_torch
                else "Full LLM shard generation requires 'airllm' and 'torch' "
                "(install with: pip install airllm torch)."
            )
            extra = [
                *warnings,
                f"{detail} Native ShardRingBuffer mmap telemetry remains ready via stream_shards().",
            ]
            return self.unavailable_result(model_id, load_plan, extra_warnings=extra)

        if not has_torch:
            extra = [
                *warnings,
                "Package 'airllm' requires 'torch' for tensor execution. Install with: pip install torch",
            ]
            return self.unavailable_result(model_id, load_plan, extra_warnings=extra)

        import airllm

        model_kwargs: dict[str, Any] = {}
        if load_plan.get("compression"):
            model_kwargs["compression"] = load_plan["compression"]
        model = airllm.AutoModel.from_pretrained(model_id, **model_kwargs)
        max_new_tokens = int(kwargs.get("max_tokens", 128))
        encoded = model.tokenizer(
            [prompt],
            return_tensors="pt",
            return_attention_mask=False,
            truncation=True,
        )
        input_ids = encoded["input_ids"]
        if hasattr(input_ids, "cuda") and _cuda_available():
            input_ids = input_ids.cuda()
        prompt_tokens = int(input_ids.shape[-1])

        start = time.perf_counter()
        generation_output = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            return_dict_in_generate=True,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        sequences = generation_output.sequences
        new_tokens = sequences[0][prompt_tokens:]
        completion_tokens = int(new_tokens.shape[-1])
        text = str(model.tokenizer.decode(new_tokens, skip_special_tokens=True))
        tps: float | None = None
        if completion_tokens > 0 and elapsed_ms > 0.0:
            tps = completion_tokens / (elapsed_ms / 1000.0)

        return GenerationResult(
            model=model_id,
            backend=self.name,
            status="ok",
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=elapsed_ms,
            measured_tokens_per_sec=tps,
            load_plan=load_plan,
            warnings=warnings,
        )


def _cuda_available() -> bool:
    """Safely check ``torch.cuda.is_available()`` inside the lazy AirLLM path."""
    import torch

    return bool(torch.cuda.is_available())
