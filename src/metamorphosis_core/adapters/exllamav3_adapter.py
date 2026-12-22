"""ExLlamaV3 (EXL3 / QTIP) runtime adapter for Metamorphosis."""

from __future__ import annotations

import time
from typing import Any

from .base import GenerationResult, RuntimeAdapter

_MIB_BYTES = 1024 * 1024
_MOE_ARCHES = frozenset({"moe", "hybrid-ssm-moe"})
_QUANT_STR_TO_BITS: dict[str, int] = {
    "f16": 16,
    "fp16": 16,
    "bf16": 16,
    "q8_0": 8,
    "q8": 8,
    "q6_0": 6,
    "q6": 6,
    "q5_0": 5,
    "q5": 5,
    "q4_0": 4,
    "q4": 4,
    "q3_0": 3,
    "q3": 3,
    "q2_0": 2,
    "q2": 2,
}


def _resolve_kv_cache(
    kv_cache_quant: str,
    explicit_bits: Any,
    warnings: list[str],
) -> tuple[int, str, str]:
    """Resolve KV cache bit-width, mode string, and EXL3 cache class name."""
    if explicit_bits is not None:
        if isinstance(explicit_bits, bool):
            raise ValueError("kv_cache_bits must be an integer in 2..=8 or 16, got bool")
        bits = int(explicit_bits)
        if bits == 16:
            return 16, "fp16", "CacheFP16"
        if 2 <= bits <= 8:
            return bits, f"q{bits}", f"CacheQ{bits}"
        raise ValueError(
            f"kv_cache_bits must be between 2 and 8 (or 16 for fp16), got {bits}"
        )

    normalized = kv_cache_quant.strip().lower()
    bits = _QUANT_STR_TO_BITS.get(normalized)
    if bits is None:
        warnings.append(
            f"Unrecognized kv_cache_quant '{kv_cache_quant}'; defaulting EXL3 KV cache to 8-bit (CacheQ8)."
        )
        return 8, "q8", "CacheQ8"
    if bits == 16:
        return 16, "fp16", "CacheFP16"
    return bits, f"q{bits}", f"CacheQ{bits}"


def _resolve_qtip_trellis_bits(
    format_name: str,
    recommended_quant: str,
    vram_budget_bytes: int,
    vram_weights_bytes: int,
    pinned_ram_layers: int,
    nvme_stream_layers: int,
    explicit_bits: Any,
) -> int:
    """Estimate QTIP trellis bits-per-weight (4 for EXL3/MXFP4, 3 when VRAM is tight)."""
    if explicit_bits is not None:
        if isinstance(explicit_bits, bool):
            raise ValueError("qtip_trellis_bits must be an integer in 2..=8, got bool")
        bits = int(explicit_bits)
        if not 2 <= bits <= 8:
            raise ValueError(f"qtip_trellis_bits must be between 2 and 8, got {bits}")
        return bits

    rec_upper = recommended_quant.upper()
    vram_tight = (
        vram_budget_bytes == 0
        or pinned_ram_layers > 0
        or nvme_stream_layers > 0
        or "IQ3" in rec_upper
        or (
            vram_budget_bytes > 0
            and vram_weights_bytes > int(vram_budget_bytes * 0.90)
        )
    )
    if vram_tight:
        return 3
    if rec_upper in {"EXL3", "MXFP4", "NVFP4"} or format_name in {"exl3", "mxfp4"}:
        return 4
    return 4 if vram_budget_bytes >= 8 * 1024 * _MIB_BYTES else 3


def _resolve_gpu_split_mb(vram_budget_bytes: int, explicit_split: Any) -> list[int]:
    """Compute per-GPU VRAM split allocation in MiB."""
    if explicit_split is not None:
        if isinstance(explicit_split, bool):
            raise ValueError("gpu_split_mb must be an int or sequence of ints, got bool")
        if isinstance(explicit_split, int):
            if explicit_split < 0:
                raise ValueError(f"gpu_split_mb cannot be negative, got {explicit_split}")
            return [explicit_split] if explicit_split > 0 else []
        split_values = [int(value) for value in explicit_split]
        if any(value < 0 for value in split_values):
            raise ValueError(f"gpu_split_mb entries cannot be negative: {split_values}")
        return split_values

    vram_budget_mb = max(0, vram_budget_bytes // _MIB_BYTES)
    return [vram_budget_mb] if vram_budget_mb > 0 else []


class ExLlamaV3Adapter(RuntimeAdapter):
    """Runtime adapter targeting ExLlamaV3 (EXL3 / QTIP trellis quantization)."""

    name = "exllamav3"
    display_name = "ExLlamaV3 (EXL3 / QTIP)"
    required_packages = ("exllamav3",)
    supports_formats = ("exl3", "safetensors")

    def build_load_plan(
        self,
        model_id: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build an offline EXL3/QTIP load plan from a solved ``TierPlan`` dict."""
        arch = str(tier_plan.get("arch", "dense")).strip().lower()
        format_name = str(tier_plan.get("format", "exl3")).strip().lower()
        total_layers = max(0, int(tier_plan.get("total_layers", 0) or 0))
        vram_layers = max(0, int(tier_plan.get("vram_layers", 0) or 0))
        pinned_ram_layers = max(0, int(tier_plan.get("pinned_ram_layers", 0) or 0))
        nvme_stream_layers = max(0, int(tier_plan.get("nvme_stream_layers", 0) or 0))
        vram_budget_bytes = max(0, int(tier_plan.get("vram_budget_bytes", 0) or 0))
        vram_weights_bytes = max(0, int(tier_plan.get("vram_weights_bytes", 0) or 0))
        ram_budget_bytes = max(0, int(tier_plan.get("ram_budget_bytes", 0) or 0))
        kv_cache_quant = str(tier_plan.get("kv_cache_quant", "q8_0")).strip().lower()
        recommended_quant = str(tier_plan.get("recommended_quant", "EXL3")).strip()
        target_context_tokens = max(
            1, int(tier_plan.get("target_context_tokens", 4096) or 4096)
        )
        supports_native_fp4 = bool(tier_plan.get("supports_native_fp4", False))
        warnings = [str(w) for w in tier_plan.get("warnings", [])]

        kv_cache_bits, cache_mode, cache_class = _resolve_kv_cache(
            kv_cache_quant=kv_cache_quant,
            explicit_bits=kwargs.get("kv_cache_bits"),
            warnings=warnings,
        )
        gpu_split_mb = _resolve_gpu_split_mb(
            vram_budget_bytes=vram_budget_bytes,
            explicit_split=kwargs.get("gpu_split_mb"),
        )
        vram_budget_mb = max(0, vram_budget_bytes // _MIB_BYTES)
        ram_budget_mb = max(0, ram_budget_bytes // _MIB_BYTES)

        is_moe = arch in _MOE_ARCHES
        moe_cpu_offload = bool(is_moe and pinned_ram_layers > 0)
        cpu_expert_layers = pinned_ram_layers if moe_cpu_offload else 0

        max_seq_len = max(1, int(kwargs.get("max_seq_len") or target_context_tokens))
        raw_max_new_tokens = kwargs.get("max_new_tokens")
        if raw_max_new_tokens is None:
            raw_max_new_tokens = kwargs.get("max_tokens")
        max_new_tokens = max(
            1, int(raw_max_new_tokens) if raw_max_new_tokens is not None else 256
        )
        qtip_trellis_bits = _resolve_qtip_trellis_bits(
            format_name=format_name,
            recommended_quant=recommended_quant,
            vram_budget_bytes=vram_budget_bytes,
            vram_weights_bytes=vram_weights_bytes,
            pinned_ram_layers=pinned_ram_layers,
            nvme_stream_layers=nvme_stream_layers,
            explicit_bits=kwargs.get("qtip_trellis_bits"),
        )

        if nvme_stream_layers > 0:
            warnings.append(
                f"ExLlamaV3 does not support NVMe shard streaming ({nvme_stream_layers} "
                "nvme_stream_layers requested); EXL3 targets single/multi-GPU VRAM with "
                "optional RAM offload. Consider 'airllm_stream' or 'llamacpp'."
            )
        if pinned_ram_layers > 0 and not is_moe:
            warnings.append(
                f"Dense model spills {pinned_ram_layers} layer(s) to host RAM; ExLlamaV3 "
                "CPU offload is primarily tuned for routed MoE experts. Consider 'llamacpp'."
            )
        if vram_budget_bytes == 0:
            warnings.append(
                "ExLlamaV3 requires CUDA GPU VRAM, but current tier plan reports 0 VRAM budget bytes."
            )
        if format_name not in self.supports_formats:
            warnings.append(
                f"Model format '{format_name}' is not native to ExLlamaV3 "
                f"(supported: {', '.join(self.supports_formats)})."
            )

        exl3_kwargs: dict[str, Any] = {
            "max_seq_len": max_seq_len,
            "cache_mode": cache_mode,
            "cache_class": cache_class,
            "kv_cache_bits": kv_cache_bits,
            "gpu_split_mb": list(gpu_split_mb),
            "qtip_trellis_bits": qtip_trellis_bits,
        }
        if moe_cpu_offload:
            exl3_kwargs["moe_cpu_offload"] = True
            exl3_kwargs["cpu_expert_layers"] = cpu_expert_layers

        return {
            "backend": self.name,
            "model_id": model_id,
            "arch": arch,
            "format": format_name,
            "total_layers": total_layers,
            "vram_layers": vram_layers,
            "pinned_ram_layers": pinned_ram_layers,
            "nvme_stream_layers": nvme_stream_layers,
            "kv_cache_quant": kv_cache_quant,
            "kv_cache_bits": kv_cache_bits,
            "cache_mode": cache_mode,
            "cache_class": cache_class,
            "gpu_split_mb": gpu_split_mb,
            "vram_budget_mb": vram_budget_mb,
            "ram_budget_mb": ram_budget_mb,
            "moe_cpu_offload": moe_cpu_offload,
            "cpu_expert_layers": cpu_expert_layers,
            "max_seq_len": max_seq_len,
            "max_new_tokens": max_new_tokens,
            "qtip_trellis_bits": qtip_trellis_bits,
            "recommended_quant": recommended_quant,
            "supports_native_fp4": supports_native_fp4,
            "exl3_kwargs": exl3_kwargs,
            "warnings": warnings,
        }

    def generate(
        self,
        model_id: str,
        prompt: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> GenerationResult:
        """Run ExLlamaV3 generation lazily, or return an honest unavailable/dry-run result."""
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
                prompt_tokens=0,
                completion_tokens=0,
                elapsed_ms=0.0,
                measured_tokens_per_sec=None,
                load_plan=load_plan,
                warnings=list(load_plan["warnings"]),
            )

        try:
            import exllamav3
            from exllamav3 import Cache, Config, Generator, Model, Tokenizer
        except ImportError as exc:
            return self.unavailable_result(
                model_id,
                load_plan,
                extra_warnings=[
                    f"Failed to import required ExLlamaV3 symbols: {exc}",
                    *load_plan["warnings"],
                ],
            )

        max_seq_len = int(load_plan["max_seq_len"])
        max_new_tokens = int(load_plan["max_new_tokens"])
        kv_cache_bits = int(load_plan["kv_cache_bits"])
        cache_class_name = str(load_plan["cache_class"])

        config = Config.from_directory(model_id)
        model = Model.from_config(config)

        cache_layer_cls = getattr(exllamav3, cache_class_name, None)
        cache_kwargs: dict[str, Any] = {"max_num_tokens": max_seq_len}
        if kv_cache_bits == 16:
            fp16_layer = cache_layer_cls or getattr(exllamav3, "CacheLayer_fp16", None)
            if fp16_layer is not None:
                cache_kwargs["layer_type"] = fp16_layer
        else:
            quant_layer = cache_layer_cls or getattr(exllamav3, "CacheLayer_quant", None)
            if quant_layer is None:
                raise RuntimeError(
                    f"Installed exllamav3 does not expose quantized cache class '{cache_class_name}' "
                    "or 'CacheLayer_quant'."
                )
            cache_kwargs["layer_type"] = quant_layer
            if hasattr(quant_layer, "k_bits") or cache_layer_cls is None:
                cache_kwargs["k_bits"] = kv_cache_bits
                cache_kwargs["v_bits"] = kv_cache_bits

        try:
            cache = Cache(model, **cache_kwargs)
        except TypeError:
            cache = Cache(model, max_num_tokens=max_seq_len)

        model.load(progressbar=False)
        tokenizer = Tokenizer.from_config(config)
        generator = Generator(model=model, cache=cache, tokenizer=tokenizer)

        prompt_ids = tokenizer.encode(prompt)
        prompt_tokens = int(prompt_ids.shape[-1]) if hasattr(prompt_ids, "shape") else len(prompt_ids)

        start = time.perf_counter()
        raw_output = generator.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            add_bos=bool(kwargs.get("add_bos", True)),
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        full_text = str(raw_output)
        completion_text = (
            full_text[len(prompt) :] if full_text.startswith(prompt) else full_text
        )
        completion_ids = tokenizer.encode(completion_text) if completion_text else []
        completion_tokens = (
            int(completion_ids.shape[-1])
            if hasattr(completion_ids, "shape")
            else len(completion_ids)
        )
        measured_tps = (
            (completion_tokens / (elapsed_ms / 1000.0))
            if elapsed_ms > 0.0 and completion_tokens > 0
            else None
        )

        return GenerationResult(
            model=model_id,
            backend=self.name,
            status="ok",
            text=completion_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=elapsed_ms,
            measured_tokens_per_sec=measured_tps,
            load_plan=load_plan,
            warnings=list(load_plan["warnings"]),
        )
