"""llama.cpp (GGUF / MXFP4) runtime adapter."""

from __future__ import annotations

import time
from typing import Any

from .base import GenerationResult, RuntimeAdapter

_VALID_KV_TYPES = ("f16", "q8_0", "q4_0")
_GGML_KV_TYPE_ATTRS: dict[str, str] = {
    "f16": "GGML_TYPE_F16",
    "q8_0": "GGML_TYPE_Q8_0",
    "q4_0": "GGML_TYPE_Q4_0",
}


def _nonneg_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


class LlamaCppAdapter(RuntimeAdapter):
    """Adapter wrapping ``llama-cpp-python`` for GGUF and MXFP4 models."""

    name: str = "llamacpp"
    display_name: str = "llama.cpp (GGUF / MXFP4)"
    required_packages: tuple[str, ...] = ("llama_cpp",)
    supports_formats: tuple[str, ...] = ("gguf", "mxfp4", "hybrid-awq-gguf")

    def build_load_plan(
        self,
        model_id: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Translate a tier allocation plan into an offline llama.cpp configuration."""
        vram_layers = _nonneg_int(tier_plan.get("vram_layers"), 0)
        pinned_ram_layers = _nonneg_int(tier_plan.get("pinned_ram_layers"), 0)
        nvme_stream_layers = _nonneg_int(tier_plan.get("nvme_stream_layers"), 0)
        n_ctx = max(
            128,
            _nonneg_int(kwargs.get("n_ctx") or tier_plan.get("target_context_tokens"), 4096),
        )
        draft_reservation_bytes = _nonneg_int(tier_plan.get("draft_reservation_bytes"), 0)
        supports_native_fp4 = bool(tier_plan.get("supports_native_fp4", False))
        fmt = str(tier_plan.get("format", "gguf")).strip().lower()
        recommended_quant = str(tier_plan.get("recommended_quant", "IQ3_XXS+Q6_K")).strip()

        warnings: list[str] = [str(w) for w in tier_plan.get("warnings", [])]
        raw_kv = str(tier_plan.get("kv_cache_quant", "f16")).strip().lower()
        if raw_kv in _VALID_KV_TYPES:
            kv_cache_quant = raw_kv
        else:
            warnings.append(
                f"Unsupported KV cache quant '{raw_kv}' for llama.cpp; defaulting to 'f16'."
            )
            kv_cache_quant = "f16"

        flash_attn = vram_layers > 0
        use_mmap = True
        use_mlock = pinned_ram_layers > 0
        mxfp4_preferred = supports_native_fp4 or fmt == "mxfp4"

        raw_draft_path = kwargs.get("draft_model_path")
        draft_model_path: str | None = str(raw_draft_path) if raw_draft_path else None
        if draft_reservation_bytes > 0 and draft_model_path is None:
            warnings.append(
                "Draft model VRAM is reserved in tier plan, but no draft_model_path was provided."
            )

        if nvme_stream_layers > 0:
            warnings.append(
                f"Model has {nvme_stream_layers} NVMe-streamed layer(s); llama.cpp relies on "
                "OS mmap paging rather than explicit ring-buffer prefetching."
            )
        if fmt == "mxfp4" and not supports_native_fp4:
            warnings.append(
                "Host GPU lacks native FP4 tensor cores; MXFP4 weights will run via "
                "software dequantization fallback if supported by the installed llama.cpp build."
            )

        n_threads_raw = kwargs.get("n_threads")
        n_threads = _nonneg_int(n_threads_raw, 0) if n_threads_raw is not None else None
        if n_threads == 0:
            n_threads = None

        llama_kwargs: dict[str, Any] = {
            "model_path": model_id,
            "n_gpu_layers": vram_layers,
            "n_ctx": n_ctx,
            "flash_attn": flash_attn,
            "use_mmap": use_mmap,
            "use_mlock": use_mlock,
            "type_k": kv_cache_quant,
            "type_v": kv_cache_quant,
        }
        if n_threads is not None:
            llama_kwargs["n_threads"] = n_threads

        return {
            "model_id": model_id,
            "backend": self.name,
            "n_gpu_layers": vram_layers,
            "n_ctx": n_ctx,
            "flash_attn": flash_attn,
            "type_k": kv_cache_quant,
            "type_v": kv_cache_quant,
            "kv_cache_quant": kv_cache_quant,
            "use_mmap": use_mmap,
            "use_mlock": use_mlock,
            "mxfp4_preferred": mxfp4_preferred,
            "recommended_quant": recommended_quant,
            "draft_model_path": draft_model_path,
            "draft_reservation_bytes": draft_reservation_bytes,
            "n_threads": n_threads,
            "llama_kwargs": llama_kwargs,
            "warnings": warnings,
        }

    def generate(
        self,
        model_id: str,
        prompt: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> GenerationResult:
        """Generate text with llama-cpp-python, or return an honest fallback result."""
        load_plan = self.build_load_plan(model_id, tier_plan, **kwargs)
        if not self.is_available():
            return self.unavailable_result(
                model_id,
                load_plan,
                extra_warnings=load_plan["warnings"],
            )

        if kwargs.get("dry_run"):
            return GenerationResult(
                model=model_id,
                backend=self.name,
                status="dry_run_plan",
                text="",
                load_plan=load_plan,
                warnings=list(load_plan["warnings"]),
            )

        import llama_cpp

        warnings = list(load_plan["warnings"])
        init_kwargs = dict(load_plan["llama_kwargs"])

        for key in ("type_k", "type_v"):
            quant_name = str(init_kwargs.get(key, "f16"))
            attr_name = _GGML_KV_TYPE_ATTRS.get(quant_name)
            ggml_type = getattr(llama_cpp, attr_name, None) if attr_name else None
            if ggml_type is not None:
                init_kwargs[key] = ggml_type
            else:
                init_kwargs.pop(key, None)
                warnings.append(
                    f"Installed llama_cpp module does not expose '{attr_name}'; "
                    f"omitting '{key}' override."
                )

        if load_plan["draft_model_path"] is not None:
            warnings.append(
                "Speculative draft model path recorded in load plan; llama_cpp.Llama "
                "standard completion path does not attach it automatically."
            )

        llm = llama_cpp.Llama(**init_kwargs)
        max_tokens = max(
            1,
            _nonneg_int(kwargs.get("max_new_tokens", kwargs.get("max_tokens")), 128),
        )
        temperature = float(kwargs.get("temperature", 0.0))

        start = time.perf_counter()
        response = llm.create_completion(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        elapsed_sec = time.perf_counter() - start
        elapsed_ms = elapsed_sec * 1000.0

        choices = response.get("choices") or []
        text = str(choices[0].get("text", "")) if choices else ""
        usage = response.get("usage") or {}
        prompt_tokens = _nonneg_int(usage.get("prompt_tokens"), 0)
        completion_tokens = _nonneg_int(usage.get("completion_tokens"), 0)
        measured_tps = (
            completion_tokens / elapsed_sec
            if elapsed_sec > 0.0 and completion_tokens > 0
            else None
        )
        status = "ok" if load_plan["n_gpu_layers"] > 0 else "cpu_only"

        return GenerationResult(
            model=model_id,
            backend=self.name,
            status=status,
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=elapsed_ms,
            measured_tokens_per_sec=measured_tps,
            load_plan=load_plan,
            warnings=warnings,
        )
