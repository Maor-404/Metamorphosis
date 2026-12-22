"""Hugging Face Transformers (v5+) runtime adapter."""

from __future__ import annotations

import time
from typing import Any

from .base import GenerationResult, RuntimeAdapter

_MIB = 1024 * 1024


def _nonneg_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _build_device_map(
    total_layers: int,
    vram_layers: int,
    pinned_ram_layers: int,
) -> dict[str, int | str]:
    gpu_count = min(vram_layers, total_layers)
    ram_count = min(pinned_ram_layers, max(0, total_layers - gpu_count))
    head_device: int | str = 0 if vram_layers > 0 else "cpu"

    device_map: dict[str, int | str] = {
        "model.embed_tokens": head_device,
    }
    for layer_idx in range(total_layers):
        if layer_idx < gpu_count:
            device_map[f"model.layers.{layer_idx}"] = 0
        elif layer_idx < gpu_count + ram_count:
            device_map[f"model.layers.{layer_idx}"] = "cpu"
        else:
            device_map[f"model.layers.{layer_idx}"] = "disk"
    device_map["model.norm"] = head_device
    device_map["lm_head"] = head_device
    return device_map


class TransformersAdapter(RuntimeAdapter):
    """Adapter for Hugging Face Transformers (v5+) CausalLM execution."""

    name: str = "transformers"
    display_name: str = "Hugging Face Transformers (v5+)"
    required_packages: tuple[str, ...] = ("transformers", "torch")
    supports_formats: tuple[str, ...] = ("hf-transformers", "safetensors", "mxfp4")

    def build_load_plan(
        self,
        model_id: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Translate a tier allocation plan into an offline Transformers load plan."""
        vram_layers = _nonneg_int(tier_plan.get("vram_layers"), 0)
        pinned_ram_layers = _nonneg_int(tier_plan.get("pinned_ram_layers"), 0)
        nvme_stream_layers = _nonneg_int(tier_plan.get("nvme_stream_layers"), 0)
        total_layers = _nonneg_int(tier_plan.get("total_layers"), 0)
        if total_layers == 0:
            total_layers = vram_layers + pinned_ram_layers + nvme_stream_layers

        vram_budget_bytes = _nonneg_int(tier_plan.get("vram_budget_bytes"), 0)
        ram_budget_bytes = _nonneg_int(tier_plan.get("ram_budget_bytes"), 0)
        vram_weights_bytes = _nonneg_int(tier_plan.get("vram_weights_bytes"), 0)
        supports_native_fp4 = bool(tier_plan.get("supports_native_fp4", False))
        recommended_quant = str(tier_plan.get("recommended_quant", "")).strip()
        fmt = str(tier_plan.get("format", "hf-transformers")).strip().lower()

        warnings: list[str] = [str(w) for w in tier_plan.get("warnings", [])]
        has_gpu_layers = vram_layers > 0
        spilling_to_cpu = pinned_ram_layers > 0 or nvme_stream_layers > 0

        device_map = _build_device_map(total_layers, vram_layers, pinned_ram_layers)

        max_memory: dict[int | str, str] = {}
        cpu_mib = max(1, ram_budget_bytes // _MIB) if ram_budget_bytes > 0 else 0
        if has_gpu_layers:
            gpu_source_bytes = vram_budget_bytes if vram_budget_bytes > 0 else vram_weights_bytes
            gpu_mib = max(1, gpu_source_bytes // _MIB) if gpu_source_bytes > 0 else 512
            max_memory[0] = f"{gpu_mib}MiB"
            max_memory["cpu"] = f"{cpu_mib if cpu_mib > 0 else 4096}MiB"
        elif cpu_mib > 0:
            max_memory["cpu"] = f"{cpu_mib}MiB"

        dtype_override = kwargs.get("dtype")
        if isinstance(dtype_override, str) and dtype_override.strip():
            dtype = dtype_override.strip()
        else:
            dtype = "bfloat16" if has_gpu_layers else "float32"

        offload_folder: str | None = None
        if nvme_stream_layers > 0:
            offload_folder = str(kwargs.get("offload_folder") or "./morph_offload")
            warnings.append(
                f"Disk offload enabled at '{offload_folder}' for {nvme_stream_layers} "
                "layer(s); expect high latency during token generation."
            )

        attn_override = kwargs.get("attn_implementation")
        if isinstance(attn_override, str) and attn_override.strip():
            attn_implementation = attn_override.strip()
        else:
            attn_implementation = "sdpa" if has_gpu_layers else "eager"

        explicit_quant = kwargs.get("quantize_4bit")
        if explicit_quant is not None:
            use_bnb_4bit = bool(explicit_quant)
        else:
            tight_vram = (
                spilling_to_cpu
                or recommended_quant.upper() in ("IQ3_XXS+Q6_K", "EXL3", "NF4")
                or fmt == "mxfp4"
            )
            use_bnb_4bit = has_gpu_layers and not supports_native_fp4 and tight_vram

        quantization_config: dict[str, Any] | None = None
        if use_bnb_4bit:
            if not has_gpu_layers:
                warnings.append(
                    "4-bit BitsAndBytes NF4 quantization requested without GPU layers; "
                    "standard bitsandbytes kernels require CUDA."
                )
            quantization_config = {
                "quant_method": "bitsandbytes",
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_compute_dtype": dtype,
                "llm_int8_enable_fp32_cpu_offload": spilling_to_cpu,
            }
            if fmt == "mxfp4" and not supports_native_fp4:
                warnings.append(
                    "Hardware lacks native FP4 support; plan recommends BitsAndBytes "
                    "4-bit NF4 fallback for Transformers loading."
                )

        transformers_kwargs: dict[str, Any] = {
            "device_map": device_map,
            "dtype": dtype,
            "low_cpu_mem_usage": True,
            "attn_implementation": attn_implementation,
            "trust_remote_code": bool(kwargs.get("trust_remote_code", False)),
        }
        if max_memory:
            transformers_kwargs["max_memory"] = dict(max_memory)
        if offload_folder is not None:
            transformers_kwargs["offload_folder"] = offload_folder
        if quantization_config is not None:
            transformers_kwargs["quantization_config"] = dict(quantization_config)

        return {
            "model_id": model_id,
            "backend": self.name,
            "total_layers": total_layers,
            "vram_layers": vram_layers,
            "pinned_ram_layers": pinned_ram_layers,
            "nvme_stream_layers": nvme_stream_layers,
            "device_map": device_map,
            "max_memory": max_memory,
            "dtype": dtype,
            "offload_folder": offload_folder,
            "attn_implementation": attn_implementation,
            "low_cpu_mem_usage": True,
            "quantization_config": quantization_config,
            "transformers_kwargs": transformers_kwargs,
            "warnings": warnings,
        }

    def generate(
        self,
        model_id: str,
        prompt: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> GenerationResult:
        """Generate text with Transformers, or return an honest fallback result."""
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

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        warnings = list(load_plan["warnings"])
        model_kwargs = dict(load_plan["transformers_kwargs"])
        using_gpu = bool(torch.cuda.is_available()) and load_plan["vram_layers"] > 0

        if not using_gpu:
            status = "cpu_only"
            model_kwargs["device_map"] = "cpu"
            model_kwargs.pop("max_memory", None)
            model_kwargs.pop("quantization_config", None)
            model_kwargs["dtype"] = torch.float32
            model_kwargs["attn_implementation"] = "eager"
            if load_plan["vram_layers"] > 0:
                warnings.append(
                    "CUDA is not available at runtime; falling back to cpu_only float32 execution."
                )
        else:
            status = "ok"
            dtype_name = str(model_kwargs.get("dtype", "bfloat16"))
            torch_dtype = getattr(torch, dtype_name, None)
            if torch_dtype is None:
                warnings.append(
                    f"Unknown dtype '{dtype_name}'; defaulting to torch.bfloat16."
                )
                torch_dtype = torch.bfloat16
            model_kwargs["dtype"] = torch_dtype

            raw_quant = model_kwargs.get("quantization_config")
            if isinstance(raw_quant, dict):
                from transformers import BitsAndBytesConfig

                compute_name = str(raw_quant.get("bnb_4bit_compute_dtype", "bfloat16"))
                compute_dtype = getattr(torch, compute_name, torch.bfloat16)
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=bool(raw_quant.get("load_in_4bit", True)),
                    bnb_4bit_quant_type=str(raw_quant.get("bnb_4bit_quant_type", "nf4")),
                    bnb_4bit_use_double_quant=bool(
                        raw_quant.get("bnb_4bit_use_double_quant", True)
                    ),
                    bnb_4bit_compute_dtype=compute_dtype,
                    llm_int8_enable_fp32_cpu_offload=bool(
                        raw_quant.get("llm_int8_enable_fp32_cpu_offload", False)
                    ),
                )

        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=bool(model_kwargs.get("trust_remote_code", False)),
        )
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        inputs = tokenizer(prompt, return_tensors="pt")
        target_device = next(model.parameters()).device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        raw_max_tokens = kwargs.get("max_new_tokens")
        if raw_max_tokens is None:
            raw_max_tokens = kwargs.get("max_tokens")
        max_new_tokens = max(1, _nonneg_int(raw_max_tokens, 128))
        temperature = float(kwargs.get("temperature", 0.0))
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        start = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(**inputs, **gen_kwargs)
        elapsed_sec = time.perf_counter() - start
        elapsed_ms = elapsed_sec * 1000.0

        generated_ids = output_ids[0][prompt_tokens:]
        completion_tokens = int(generated_ids.shape[-1])
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        measured_tps = (
            completion_tokens / elapsed_sec
            if elapsed_sec > 0.0 and completion_tokens > 0
            else None
        )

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
