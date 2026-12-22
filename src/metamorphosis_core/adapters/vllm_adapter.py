"""vLLM runtime adapter with LMCache KV-offload planning and remote HTTP support."""

from __future__ import annotations

from collections.abc import AsyncIterator
import importlib.util
import json
import time
from typing import Any

from .base import GenerationResult, RuntimeAdapter

_MAX_GPU_MEMORY_UTILIZATION = 0.90


def _module_available(package_name: str) -> bool:
    """Return True if ``package_name`` can be resolved without importing it."""
    try:
        return importlib.util.find_spec(package_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _normalize_base_url(base_url: str | None) -> str | None:
    """Strip whitespace and trailing slashes from an optional remote server URL."""
    if base_url is None:
        return None
    cleaned = base_url.strip().rstrip("/")
    return cleaned or None


def _chat_completions_url(base_url: str) -> str:
    """Build the OpenAI-compatible chat completions endpoint URL."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        return f"{root}/chat/completions"
    return f"{root}/v1/chat/completions"


def _compute_gpu_utilization(
    tier_plan: dict[str, Any],
    hw: dict[str, Any] | None,
    override: float | None,
) -> float:
    """Compute a capped vLLM ``gpu_memory_utilization`` fraction (<= 0.90)."""
    if override is not None:
        return round(min(_MAX_GPU_MEMORY_UTILIZATION, max(0.0, float(override))), 2)
    vram_budget = int(tier_plan.get("vram_budget_bytes", 0))
    if vram_budget <= 0:
        return 0.0
    if hw and int(hw.get("vram_total_bytes", 0)) > 0:
        ratio = vram_budget / int(hw["vram_total_bytes"])
        return round(min(_MAX_GPU_MEMORY_UTILIZATION, max(0.10, ratio)), 2)
    return _MAX_GPU_MEMORY_UTILIZATION


def _build_messages(prompt: str, messages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Return explicit chat messages or wrap a plain prompt as a user turn."""
    if messages:
        return list(messages)
    return [{"role": "user", "content": prompt}]


class VLLMAdapter(RuntimeAdapter):
    """Adapter orchestrating vLLM local execution or remote OpenAI-compatible serving."""

    name = "vllm"
    display_name = "vLLM (+ LMCache Offload)"
    required_packages = ("vllm",)
    supports_formats = ("safetensors", "hf-transformers", "mxfp4")

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        """Initialize the vLLM adapter with an optional remote OpenAI-compatible URL."""
        self.base_url: str | None = _normalize_base_url(base_url)
        self.is_remote: bool = self.base_url is not None
        self.api_key: str | None = api_key
        self.timeout_seconds: float = float(timeout_seconds)

    def missing_packages(self) -> list[str]:
        """Return missing packages required for the active local or remote transport."""
        if self.is_remote:
            return [] if _module_available("httpx") else ["httpx"]
        return super().missing_packages()

    def is_available(self) -> bool:
        """Return True when remote HTTP transport or local ``vllm`` is available."""
        if self.is_remote:
            return _module_available("httpx")
        return super().is_available()

    def availability_info(self) -> dict[str, Any]:
        """Return structured backend availability including remote transport metadata."""
        info = super().availability_info()
        info["is_remote"] = self.is_remote
        info["remote_base_url"] = self.base_url
        return info

    def build_load_plan(
        self,
        model_id: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build an inspectable vLLM + LMCache launch plan from a Metamorphosis tier plan."""
        from metamorphosis_core.kv_offload import build_kv_offload_config

        hw: dict[str, Any] | None = kwargs.get("hw")
        ssd_swap_dir: str | None = kwargs.get("ssd_swap_dir")
        kv_offload = build_kv_offload_config(
            tier_plan,
            hw=hw,
            engine="lmcache",
            ssd_swap_dir=ssd_swap_dir,
        )

        max_model_len = int(
            kwargs.get("max_model_len") or tier_plan.get("target_context_tokens", 4096)
        )
        gpu_memory_utilization = _compute_gpu_utilization(
            tier_plan,
            hw,
            kwargs.get("gpu_memory_utilization"),
        )
        kv_cache_quant = str(tier_plan.get("kv_cache_quant", "f16")).lower()
        kv_cache_dtype = "fp8" if kv_cache_quant in ("q8_0", "q4_0") else "auto"

        pinned_ram_bytes = int(tier_plan.get("pinned_ram_weights_bytes", 0))
        cpu_offload_gb = round(max(0.0, pinned_ram_bytes / (1024**3)), 2)

        remote_base_url = _normalize_base_url(kwargs.get("base_url")) or self.base_url
        nvme_stream_layers = int(tier_plan.get("nvme_stream_layers", 0))

        warnings = [str(w) for w in tier_plan.get("warnings", [])]
        for w in kv_offload.get("warnings", []):
            if str(w) not in warnings:
                warnings.append(str(w))
        if nvme_stream_layers > 0:
            warnings.append(
                f"vLLM does not natively stream {nvme_stream_layers} NVMe cold layer(s); "
                "use airllm_stream for layer-wise disk streaming."
            )

        launch_args: list[str] = [
            "vllm",
            "serve",
            model_id,
            "--max-model-len",
            str(max_model_len),
            "--gpu-memory-utilization",
            f"{gpu_memory_utilization:.2f}",
            "--kv-cache-dtype",
            kv_cache_dtype,
        ]
        if cpu_offload_gb > 0.0:
            launch_args.extend(["--cpu-offload-gb", f"{cpu_offload_gb:.2f}"])
        if kv_offload.get("local_cpu"):
            kv_transfer_cfg = {
                "kv_connector": "LMCacheConnectorV1",
                "kv_role": "kv_both",
            }
            launch_args.extend(
                ["--kv-transfer-config", json.dumps(kv_transfer_cfg, separators=(",", ":"))]
            )

        return {
            "backend": self.name,
            "model": model_id,
            "remote_base_url": remote_base_url,
            "is_remote": remote_base_url is not None,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "kv_cache_dtype": kv_cache_dtype,
            "kv_cache_quant": kv_cache_quant,
            "cpu_offload_gb": cpu_offload_gb,
            "vram_layers": int(tier_plan.get("vram_layers", 0)),
            "pinned_ram_layers": int(tier_plan.get("pinned_ram_layers", 0)),
            "nvme_stream_layers": nvme_stream_layers,
            "recommended_quant": tier_plan.get("recommended_quant"),
            "kv_offload": kv_offload,
            "env_vars": dict(kv_offload.get("env_vars", {})),
            "launch_args": launch_args,
            "warnings": warnings,
        }

    def _headers(self) -> dict[str, str]:
        """Build HTTP headers for remote OpenAI-compatible requests."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _generate_remote(
        self,
        remote_url: str,
        model_id: str,
        prompt: str,
        load_plan: dict[str, Any],
        **kwargs: Any,
    ) -> GenerationResult:
        """Send a non-streaming request to a remote OpenAI-compatible vLLM server."""
        try:
            import httpx
        except ImportError:
            return self.unavailable_result(
                model_id,
                load_plan,
                extra_warnings=[
                    "Remote HTTP mode requires 'httpx'. Install with: pip install httpx"
                ],
            )

        endpoint = _chat_completions_url(remote_url)
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": _build_messages(prompt, kwargs.get("messages")),
            "max_tokens": int(kwargs.get("max_tokens", 256)),
            "temperature": float(kwargs.get("temperature", 0.7)),
            "stream": False,
        }
        timeout = float(kwargs.get("timeout_seconds", self.timeout_seconds))
        warnings = list(load_plan.get("warnings", []))

        start = time.perf_counter()
        try:
            response = httpx.post(
                endpoint,
                json=payload,
                headers=self._headers(),
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            warnings.append(f"Remote vLLM request to {endpoint} failed: {exc}")
            return GenerationResult(
                model=model_id,
                backend=self.name,
                status="backend_unavailable",
                text="",
                elapsed_ms=elapsed_ms,
                measured_tokens_per_sec=None,
                load_plan=dict(load_plan),
                warnings=warnings,
            )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        choices = data.get("choices") or []
        text = ""
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            text = str(message.get("content") or "")

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        tps: float | None = None
        if completion_tokens > 0 and elapsed_ms > 0.0:
            tps = completion_tokens / (elapsed_ms / 1000.0)

        return GenerationResult(
            model=str(data.get("model") or model_id),
            backend=self.name,
            status="ok",
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=elapsed_ms,
            measured_tokens_per_sec=tps,
            load_plan=dict(load_plan),
            warnings=warnings,
        )

    def generate(
        self,
        model_id: str,
        prompt: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> GenerationResult:
        """Run vLLM generation via remote HTTP, dry-run plan, or local ``vllm.LLM``."""
        load_plan = self.build_load_plan(model_id, tier_plan, **kwargs)
        warnings = list(load_plan.get("warnings", []))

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

        remote_url = _normalize_base_url(kwargs.get("base_url")) or self.base_url
        if remote_url is not None:
            return self._generate_remote(remote_url, model_id, prompt, load_plan, **kwargs)

        if not _module_available("vllm"):
            return self.unavailable_result(model_id, load_plan, extra_warnings=warnings)

        import vllm

        llm_kwargs: dict[str, Any] = {
            "model": model_id,
            "max_model_len": load_plan["max_model_len"],
            "gpu_memory_utilization": load_plan["gpu_memory_utilization"],
            "kv_cache_dtype": load_plan["kv_cache_dtype"],
        }
        if load_plan["cpu_offload_gb"] > 0.0:
            llm_kwargs["cpu_offload_gb"] = load_plan["cpu_offload_gb"]

        sampling = vllm.SamplingParams(
            max_tokens=int(kwargs.get("max_tokens", 256)),
            temperature=float(kwargs.get("temperature", 0.7)),
        )
        llm = vllm.LLM(**llm_kwargs)
        start = time.perf_counter()
        outputs = llm.generate([prompt], sampling)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        text = ""
        prompt_tokens = 0
        completion_tokens = 0
        if outputs:
            first = outputs[0]
            prompt_tokens = len(getattr(first, "prompt_token_ids", None) or [])
            if getattr(first, "outputs", None):
                gen = first.outputs[0]
                text = str(getattr(gen, "text", ""))
                completion_tokens = len(getattr(gen, "token_ids", None) or [])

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

    async def stream_generate(
        self,
        model_id: str,
        prompt: str,
        tier_plan: dict[str, Any],
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream SSE chunks from a remote vLLM server or wrap ``generate`` honestly."""
        remote_url = _normalize_base_url(kwargs.get("base_url")) or self.base_url
        if kwargs.get("dry_run") or remote_url is None:
            async for event in super().stream_generate(model_id, prompt, tier_plan, **kwargs):
                yield event
            return

        load_plan = self.build_load_plan(model_id, tier_plan, **kwargs)
        warnings = list(load_plan.get("warnings", []))
        try:
            import httpx
        except ImportError:
            warnings.append("Remote HTTP streaming requires 'httpx'. Install with: pip install httpx")
            yield {
                "delta": "",
                "status": "backend_unavailable",
                "measured_tokens_per_sec": None,
                "warnings": warnings,
                "done": True,
            }
            return

        endpoint = _chat_completions_url(remote_url)
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": _build_messages(prompt, kwargs.get("messages")),
            "max_tokens": int(kwargs.get("max_tokens", 256)),
            "temperature": float(kwargs.get("temperature", 0.7)),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        timeout = float(kwargs.get("timeout_seconds", self.timeout_seconds))
        completion_tokens = 0
        start = time.perf_counter()

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST",
                    endpoint,
                    json=payload,
                    headers=self._headers(),
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        chunk = json.loads(raw)
                        usage = chunk.get("usage")
                        if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                            completion_tokens = int(usage["completion_tokens"])
                        choices = chunk.get("choices") or []
                        delta_text = ""
                        if choices and isinstance(choices[0], dict):
                            delta = choices[0].get("delta") or {}
                            delta_text = str(delta.get("content") or "")
                        if delta_text:
                            yield {
                                "delta": delta_text,
                                "status": "ok",
                                "measured_tokens_per_sec": None,
                                "warnings": warnings,
                                "done": False,
                            }
        except Exception as exc:
            warnings.append(f"Remote vLLM stream to {endpoint} failed: {exc}")
            yield {
                "delta": "",
                "status": "backend_unavailable",
                "measured_tokens_per_sec": None,
                "warnings": warnings,
                "done": True,
            }
            return

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        tps: float | None = None
        if completion_tokens > 0 and elapsed_ms > 0.0:
            tps = completion_tokens / (elapsed_ms / 1000.0)
        yield {
            "delta": "",
            "status": "ok",
            "measured_tokens_per_sec": tps,
            "warnings": warnings,
            "done": True,
        }
