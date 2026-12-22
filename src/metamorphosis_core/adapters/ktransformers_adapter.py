"""KTransformers hybrid CPU+GPU MoE runtime adapter for Metamorphosis."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

from .base import GenerationResult, RuntimeAdapter

_MOE_ARCHES = frozenset({"moe", "hybrid-ssm-moe"})
_GPU_MODULES: tuple[str, ...] = (
    "embed_tokens",
    "self_attn",
    "input_layernorm",
    "post_attention_layernorm",
    "lm_head",
    "router_gate",
)


def _probe_hardware_lazy() -> dict[str, Any]:
    """Probe system hardware lazily using the native runtime or pure-Python fallback."""
    try:
        from .. import _morph_runtime as rt
    except ImportError:
        from .. import _native_fallback as rt
    return dict(json.loads(rt.probe_system_json()))


def _select_cpu_isa_backend(avx2: bool, avx512: bool) -> str:
    """Pick the KExpertsCPU SIMD backend matching detected CPU ISA extensions."""
    if avx512:
        return "AMX_AVX512"
    if avx2:
        return "AVX2_VNNI"
    return "SCALAR_FALLBACK"


def _build_optimize_config_rules(
    *,
    is_moe: bool,
    cpu_infer_threads: int,
    cpu_isa_backend: str,
    gpu_available: bool,
) -> list[dict[str, Any]]:
    """Build KTransformers YAML-compatible module injection rules."""
    out_device = "cuda:0" if gpu_available else "cpu"
    rules: list[dict[str, Any]] = [
        {
            "match": {
                "name": r"^model\.layers\.\d+\.self_attn$",
            },
            "replace": {
                "class": "ktransformers.operators.attention.KDeepseekV2Attention",
                "kwargs": {
                    "backend": "Marlin/CUDA",
                    "device": "cuda:0",
                    "generate_device": "cuda:0",
                    "prefill_device": "cuda:0",
                },
            },
        },
        {
            "match": {
                "name": r"^model\.layers\.\d+\.(input_layernorm|post_attention_layernorm)$",
            },
            "replace": {
                "class": "default",
                "kwargs": {
                    "device": "cuda:0",
                    "generate_device": "cuda:0",
                    "prefill_device": "cuda:0",
                },
            },
        },
    ]

    if is_moe:
        rules.append(
            {
                "match": {
                    "name": r"^model\.layers\.\d+\.mlp\.experts$",
                },
                "replace": {
                    "class": "ktransformers.operators.experts.KExpertsCPU",
                    "kwargs": {
                        "backend": "KExpertsCPU",
                        "device": "cpu",
                        "generate_device": "cpu",
                        "prefill_device": "cpu",
                        "out_device": out_device,
                        "cpu_infer_threads": cpu_infer_threads,
                        "isa_backend": cpu_isa_backend,
                        "pin_memory": True,
                    },
                },
            }
        )

    return rules


class KTransformersAdapter(RuntimeAdapter):
    """Runtime adapter for KTransformers heterogeneous GPU attention + CPU MoE execution."""

    name = "ktransformers"
    display_name = "KTransformers (Hybrid MoE CPU+GPU)"
    required_packages = ("ktransformers", "torch")
    supports_formats = ("gguf", "hybrid-awq-gguf", "safetensors", "mxfp4")

    def build_load_plan(
        self,
        model_id: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build an offline heterogeneous MoE expert-deferral plan."""
        hw_arg = kwargs.get("hw")
        hw: dict[str, Any] = dict(hw_arg) if hw_arg is not None else _probe_hardware_lazy()

        avx2 = bool(hw.get("avx2", False))
        avx512 = bool(hw.get("avx512", False))
        physical_cores = max(1, int(hw.get("physical_cores") or os.cpu_count() or 1))
        logical_cores = max(
            physical_cores,
            int(hw.get("logical_cores") or os.cpu_count() or physical_cores),
        )
        gpu_available = bool(hw.get("gpu_available", False))

        cpu_isa_backend = _select_cpu_isa_backend(avx2=avx2, avx512=avx512)
        explicit_threads = kwargs.get("cpu_infer_threads")
        if explicit_threads is not None:
            if isinstance(explicit_threads, bool):
                raise ValueError("cpu_infer_threads must be a positive integer, got bool")
            cpu_infer_threads = max(1, int(explicit_threads))
        else:
            cpu_infer_threads = max(1, physical_cores)

        arch = str(tier_plan.get("arch", "dense")).strip().lower()
        format_name = str(tier_plan.get("format", "gguf")).strip().lower()
        vram_layers = max(0, int(tier_plan.get("vram_layers", 0) or 0))
        pinned_ram_layers = max(0, int(tier_plan.get("pinned_ram_layers", 0) or 0))
        nvme_stream_layers = max(0, int(tier_plan.get("nvme_stream_layers", 0) or 0))
        target_context_tokens = max(
            1, int(tier_plan.get("target_context_tokens", 4096) or 4096)
        )
        kv_cache_quant = str(tier_plan.get("kv_cache_quant", "q8_0")).strip().lower()
        recommended_quant = str(tier_plan.get("recommended_quant", "")).strip()
        warnings = [str(w) for w in tier_plan.get("warnings", [])]

        is_moe = arch in _MOE_ARCHES
        gpu_modules = list(_GPU_MODULES)
        cpu_deferred_modules = ["mlp.experts"] if is_moe else []
        cpu_expert_layers = pinned_ram_layers if is_moe else 0

        optimize_config_rules = _build_optimize_config_rules(
            is_moe=is_moe,
            cpu_infer_threads=cpu_infer_threads,
            cpu_isa_backend=cpu_isa_backend,
            gpu_available=gpu_available,
        )

        if cpu_isa_backend == "SCALAR_FALLBACK":
            warnings.append(
                "Neither AVX-512 nor AVX2 detected; KExpertsCPU will use SCALAR_FALLBACK "
                "which is substantially slower for CPU-deferred MoE experts."
            )
        if nvme_stream_layers > 0:
            warnings.append(
                f"KTransformers requires routed experts pinned in host RAM, but "
                f"{nvme_stream_layers} nvme_stream_layers were requested; NVMe streaming "
                "will be slow or unsupported. Consider 'airllm_stream'."
            )
        if not gpu_available:
            warnings.append(
                "No CUDA GPU detected; self_attn Marlin/CUDA rule targeting 'cuda:0' "
                "requires a CUDA-capable host at runtime."
            )
        if not is_moe:
            warnings.append(
                f"Model architecture '{arch}' is not MoE/hybrid-ssm-moe; no mlp.experts "
                "CPU deferral rules were emitted."
            )
        if format_name not in self.supports_formats:
            warnings.append(
                f"Model format '{format_name}' is not in KTransformers supported formats "
                f"({', '.join(self.supports_formats)})."
            )

        raw_max_new_tokens = kwargs.get("max_new_tokens")
        if raw_max_new_tokens is None:
            raw_max_new_tokens = kwargs.get("max_tokens")
        max_new_tokens = max(
            1, int(raw_max_new_tokens) if raw_max_new_tokens is not None else 256
        )
        context_length = max(1, int(kwargs.get("context_length") or target_context_tokens))

        return {
            "backend": self.name,
            "model_id": model_id,
            "arch": arch,
            "format": format_name,
            "cpu_isa_backend": cpu_isa_backend,
            "cpu_features": {
                "avx2": avx2,
                "avx512": avx512,
                "physical_cores": physical_cores,
                "logical_cores": logical_cores,
            },
            "gpu_available": gpu_available,
            "gpu_modules": gpu_modules,
            "vram_layers": vram_layers,
            "cpu_deferred_modules": cpu_deferred_modules,
            "cpu_expert_layers": cpu_expert_layers,
            "pinned_ram_layers": pinned_ram_layers,
            "nvme_stream_layers": nvme_stream_layers,
            "optimize_config_rules": optimize_config_rules,
            "cpu_infer_threads": cpu_infer_threads,
            "pin_memory": True,
            "max_new_tokens": max_new_tokens,
            "context_length": context_length,
            "kv_cache_quant": kv_cache_quant,
            "recommended_quant": recommended_quant,
            "warnings": warnings,
        }

    def generate(
        self,
        model_id: str,
        prompt: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> GenerationResult:
        """Run KTransformers generation lazily, or return an honest unavailable/dry-run result."""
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
            import torch
            from ktransformers.optimize.optimize import optimize_and_load_gguf
            from ktransformers.util.utils import prefill_and_generate
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            return self.unavailable_result(
                model_id,
                load_plan,
                extra_warnings=[
                    f"Failed to import required KTransformers/Transformers symbols: {exc}",
                    *load_plan["warnings"],
                ],
            )

        gguf_path = str(kwargs.get("gguf_path") or model_id)
        max_new_tokens = int(load_plan["max_new_tokens"])
        context_length = int(load_plan["context_length"])
        cpu_infer_threads = int(load_plan["cpu_infer_threads"])

        rule_path: Path | None = None
        try:
            # YAML 1.2 is a strict superset of JSON, avoiding a hard PyYAML dependency.
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix="morph_kt_rules_",
                suffix=".yaml",
                delete=False,
            ) as tmp:
                json.dump(load_plan["optimize_config_rules"], tmp, indent=2)
                rule_path = Path(tmp.name)

            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
            config = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
            with torch.device("meta"):
                model = AutoModelForCausalLM.from_config(config)

            optimize_and_load_gguf(
                model,
                rule_file=str(rule_path),
                gguf_path=gguf_path,
                config=config,
                cpu_infer=cpu_infer_threads,
            )
            model.eval()

            input_ids = tokenizer.encode(prompt, return_tensors="pt")
            prompt_tokens = int(input_ids.shape[-1])
            if input_ids.shape[-1] > context_length:
                input_ids = input_ids[:, -context_length:]
                prompt_tokens = int(input_ids.shape[-1])

            start = time.perf_counter()
            generated_ids = prefill_and_generate(
                model,
                tokenizer,
                input_ids,
                max_new_tokens=max_new_tokens,
                use_cuda_graph=bool(load_plan["gpu_available"]),
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
        finally:
            if rule_path is not None:
                rule_path.unlink(missing_ok=True)

        if hasattr(generated_ids, "shape"):
            total_tokens = int(generated_ids.shape[-1])
            new_tokens = generated_ids[0, prompt_tokens:] if total_tokens > prompt_tokens else generated_ids[0, :0]
            completion_tokens = int(new_tokens.shape[-1])
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        else:
            text = str(generated_ids)
            completion_tokens = len(tokenizer.encode(text)) if text else 0

        measured_tps = (
            (completion_tokens / (elapsed_ms / 1000.0))
            if elapsed_ms > 0.0 and completion_tokens > 0
            else None
        )

        return GenerationResult(
            model=model_id,
            backend=self.name,
            status="ok",
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=elapsed_ms,
            measured_tokens_per_sec=measured_tps,
            load_plan=load_plan,
            warnings=list(load_plan["warnings"]),
        )
