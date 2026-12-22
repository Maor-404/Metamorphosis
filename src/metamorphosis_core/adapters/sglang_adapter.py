"""SGLang runtime adapter with HiCache KV-offload planning and remote HTTP support."""

from __future__ import annotations

from collections.abc import AsyncIterator
import importlib.util
import json
import time
from typing import Any

from .base import GenerationResult, RuntimeAdapter

_MAX_MEM_FRACTION_STATIC = 0.90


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


def _compute_mem_fraction_static(
    tier_plan: dict[str, Any],
    hw: dict[str, Any] | None,
    override: float | None,
) -> float:
    """Compute a capped SGLang ``mem_fraction_static`` value (<= 0.90)."""
    if override is not None:
        return round(min(_MAX_MEM_FRACTION_STATIC, max(0.0, float(override))), 2)
    vram_budget = int(tier_plan.get("vram_budget_bytes", 0))
    if vram_budget <= 0:
        return 0.0
    if hw and int(hw.get("vram_total_bytes", 0)) > 0:
        ratio = vram_budget / int(hw["vram_total_bytes"])
        return round(min(_MAX_MEM_FRACTION_STATIC, max(0.10, ratio)), 2)
    return 0.85


def _extract_hicache_flags(kv_offload: dict[str, Any]) -> list[str]:
    """Extract or synthesize SGLang HiCache launch flags from ``kv_offload`` config."""
    cli_flags = kv_offload.get("cli_flags")
    if isinstance(cli_flags, list) and cli_flags:
        return [str(flag) for flag in cli_flags]

    flags: list[str] = []
    if kv_offload.get("enable_hierarchical_cache"):
        flags.append("--enable-hierarchical-cache")
    if kv_offload.get("hicache_ratio") is not None:
        flags.extend(["--hicache-ratio", str(kv_offload["hicache_ratio"])])
    if kv_offload.get("hicache_size_gb") is not None:
        flags.extend(["--hicache-size", str(kv_offload["hicache_size_gb"])])
    if kv_offload.get("hicache_write_policy"):
        flags.extend(["--hicache-write-policy", str(kv_offload["hicache_write_policy"])])
    if kv_offload.get("hicache_io_backend"):
        flags.extend(["--hicache-io-backend", str(kv_offload["hicache_io_backend"])])
    return flags


def _build_messages(prompt: str, messages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Return explicit chat messages or wrap a plain prompt as a user turn."""
    if messages:
        return list(messages)
    return [{"role": "user", "content": prompt}]


class SGLangAdapter(RuntimeAdapter):
    """Adapter orchestrating SGLang local execution or remote OpenAI-compatible serving."""

    name = "sglang"
    display_name = "SGLang (+ HiCache Offload)"
    required_packages = ("sglang",)
    supports_formats = ("safetensors", "hf-transformers", "mxfp4")

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        """Initialize the SGLang adapter with an optional remote OpenAI-compatible URL."""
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
        """Return True when remote HTTP transport or local ``sglang`` is available."""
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
        """Build an inspectable SGLang + HiCache launch plan from a Metamorphosis tier plan."""
        from metamorphosis_core.kv_offload import build_kv_offload_config

        hw: dict[str, Any] | None = kwargs.get("hw")
        ssd_swap_dir: str | None = kwargs.get("ssd_swap_dir")
        kv_offload = build_kv_offload_config(
            tier_plan,
            hw=hw,
            engine="sglang_hicache",
            ssd_swap_dir=ssd_swap_dir,
        )

        context_length = int(
            kwargs.get("context_length") or tier_plan.get("target_context_tokens", 4096)
        )
        mem_fraction_static = _compute_mem_fraction_static(
            tier_plan,
            hw,
            kwargs.get("mem_fraction_static"),
        )
        kv_cache_quant = str(tier_plan.get("kv_cache_quant", "f16")).lower()
        kv_cache_dtype = "fp8_e5m2" if kv_cache_quant in ("q8_0", "q4_0") else "auto"
        hicache_flags = _extract_hicache_flags(kv_offload)

        remote_base_url = _normalize_base_url(kwargs.get("base_url")) or self.base_url
        nvme_stream_layers = int(tier_plan.get("nvme_stream_layers", 0))

        warnings = [str(w) for w in tier_plan.get("warnings", [])]
        for w in kv_offload.get("warnings", []):
            if str(w) not in warnings:
                warnings.append(str(w))
        if nvme_stream_layers > 0:
            warnings.append(
                f"SGLang HiCache offloads KV cache, not {nvme_stream_layers} NVMe cold weight "
                "layer(s); use airllm_stream for layer-wise disk streaming."
            )

        launch_args: list[str] = [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            model_id,
            "--context-length",
            str(context_length),
            "--mem-fraction-static",
            f"{mem_fraction_static:.2f}",
            "--kv-cache-dtype",
            kv_cache_dtype,
            *hicache_flags,
        ]

        return {
            "backend": self.name,
            "model": model_id,
            "remote_base_url": remote_base_url,
            "is_remote": remote_base_url is not None,
            "context_length": context_length,
            "mem_fraction_static": mem_fraction_static,
            "kv_cache_dtype": kv_cache_dtype,
            "kv_cache_quant": kv_cache_quant,
            "vram_layers": int(tier_plan.get("vram_layers", 0)),
            "pinned_ram_layers": int(tier_plan.get("pinned_ram_layers", 0)),
            "nvme_stream_layers": nvme_stream_layers,
            "recommended_quant": tier_plan.get("recommended_quant"),
            "kv_offload": kv_offload,
            "hicache_flags": hicache_flags,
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
        """Send a non-streaming request to a remote OpenAI-compatible SGLang server."""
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
            warnings.append(f"Remote SGLang request to {endpoint} failed: {exc}")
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
        """Run SGLang generation via remote HTTP, dry-run plan, or local ``sglang.Engine``."""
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

        if not _module_available("sglang"):
            return self.unavailable_result(model_id, load_plan, extra_warnings=warnings)

        import sglang

        engine = sglang.Engine(
            model_path=model_id,
            context_length=load_plan["context_length"],
            mem_fraction_static=load_plan["mem_fraction_static"],
            kv_cache_dtype=load_plan["kv_cache_dtype"],
        )
        sampling_params = {
            "max_new_tokens": int(kwargs.get("max_tokens", 256)),
            "temperature": float(kwargs.get("temperature", 0.7)),
        }
        try:
            start = time.perf_counter()
            output = engine.generate(prompt, sampling_params)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
        finally:
            if hasattr(engine, "shutdown"):
                engine.shutdown()

        text = ""
        prompt_tokens = 0
        completion_tokens = 0
        if isinstance(output, dict):
            text = str(output.get("text") or "")
            meta = output.get("meta_info") or {}
            prompt_tokens = int(meta.get("prompt_tokens") or 0)
            completion_tokens = int(meta.get("completion_tokens") or 0)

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
        """Stream SSE chunks from a remote SGLang server or wrap ``generate`` honestly."""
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
            warnings.append(f"Remote SGLang stream to {endpoint} failed: {exc}")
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
