"""RAM-clamped hierarchical KV-cache offload configuration builders.

Generates structured configs for ``LMCache MP`` (paired with vLLM) and
``SGLang HiCache`` (with optional SSD L3 swap), strictly clamping host-RAM
cache caps against probed available memory minus pinned model weights.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any

GIB: int = 1024 ** 3
RAM_HEADROOM_FRACTION: float = 0.80
SUPPORTED_ENGINES: tuple[str, ...] = ("lmcache", "sglang_hicache")
_ENGINE_ALIASES: dict[str, str] = {
    "lmcache": "lmcache",
    "lmcache_mp": "lmcache",
    "sglang_hicache": "sglang_hicache",
    "hicache": "sglang_hicache",
}
_DEFAULT_MIN_DISK_SWAP_BYTES: int = 4 * GIB


def _probe_hardware() -> dict[str, Any]:
    """Probe host hardware lazily via ``metamorphosis_core`` or stdlib fallback."""
    try:
        from metamorphosis_core import probe

        result = probe()
        if isinstance(result, dict):
            return result
    except ImportError:
        pass
    from ._native_fallback import probe_system_json

    data = json.loads(probe_system_json())
    if not isinstance(data, dict):
        raise RuntimeError("hardware probe returned a non-object JSON payload")
    return data


def _nonneg_int(mapping: dict[str, Any], key: str, default: int = 0) -> int:
    """Extract a non-negative integer field from a mapping safely."""
    raw = mapping.get(key, default)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"field '{key}' must be a non-negative integer")
    return raw


def _normalize_engine(engine: str) -> str:
    """Normalize engine name and resolve accepted aliases."""
    if not isinstance(engine, str):
        raise ValueError("engine must be a string")
    key = engine.strip().lower().replace("-", "_")
    resolved = _ENGINE_ALIASES.get(key)
    if resolved is None:
        raise ValueError(
            f"unsupported KV offload engine {engine!r}: expected one of {SUPPORTED_ENGINES} (or 'hicache')"
        )
    return resolved


def _estimate_disk_swap_bytes(
    ssd_swap_dir: str,
    desired_kv_cpu_bytes: int,
) -> tuple[int, str | None]:
    """Compute a conservative SSD L3 swap cap from free filesystem space if inspectable."""
    target = Path(ssd_swap_dir).expanduser()
    target_cap = max(desired_kv_cpu_bytes * 4, _DEFAULT_MIN_DISK_SWAP_BYTES)
    warning: str | None = None

    probe_path: Path | None = None
    if target.exists():
        if not target.is_dir():
            return 0, f"ssd_swap_dir '{ssd_swap_dir}' exists but is not a directory."
        probe_path = target
    else:
        warning = (
            f"ssd_swap_dir '{ssd_swap_dir}' does not exist yet; "
            "create it before starting the inference server."
        )
        for parent in target.parents:
            if parent.exists():
                probe_path = parent
                break

    if probe_path is not None:
        try:
            free_bytes = shutil.disk_usage(probe_path).free
            disk_cap = min(target_cap, int(free_bytes * 0.50))
            return max(0, disk_cap), warning
        except OSError:
            return target_cap, warning
    return target_cap, warning


def _format_lmcache_yaml(
    *,
    chunk_size: int,
    local_cpu: bool,
    max_local_cpu_size_gb: float,
    local_disk_uri: str | None,
    max_local_disk_size_gb: float,
) -> str:
    """Render an LMCache YAML configuration preview string."""
    lines = [
        f"chunk_size: {chunk_size}",
        f"local_cpu: {'true' if local_cpu else 'false'}",
        f"max_local_cpu_size: {max_local_cpu_size_gb:.2f}",
    ]
    if local_disk_uri is not None:
        lines.append(f'local_disk: "{local_disk_uri}"')
        lines.append(f"max_local_disk_size: {max_local_disk_size_gb:.2f}")
    return "\n".join(lines) + "\n"


def _to_file_uri(raw_path: str) -> str:
    """Convert a local filesystem path into a ``file://`` URI without double-prefixing."""
    if raw_path.startswith("file://"):
        return raw_path
    return f"file://{raw_path}"


def build_kv_offload_config(
    tier_plan: dict[str, Any],
    *,
    hw: dict[str, Any] | None = None,
    engine: str = "lmcache",
    ssd_swap_dir: str | None = None,
) -> dict[str, Any]:
    """Build a host-RAM-safe KV-cache offload config for LMCache MP or SGLang HiCache.

    Host-RAM offload is strictly clamped to
    ``max(0, int(available_ram_bytes * 0.80) - pinned_ram_weights_bytes)``
    so the cache never exceeds safe physical memory headroom.

    Args:
        tier_plan: Tier allocation plan dictionary produced by the solver.
        hw: Optional pre-probed hardware profile dict; probed lazily if omitted.
        engine: Target offload engine (``lmcache``, ``sglang_hicache``, or alias ``hicache``).
        ssd_swap_dir: Optional local SSD directory for L3 KV-cache spillover.

    Returns:
        Structured configuration dict with RAM-safety bounds, warnings, and
        engine-specific env vars / YAML preview or CLI flags.
    """
    if not isinstance(tier_plan, dict):
        raise ValueError("tier_plan must be a dict matching the solver TierPlan schema")

    resolved_engine = _normalize_engine(engine)
    hw_profile = hw if hw is not None else _probe_hardware()
    if not isinstance(hw_profile, dict):
        raise ValueError("hw must be a dict matching the hardware probe schema")

    available_ram_bytes = _nonneg_int(hw_profile, "available_ram_bytes", 0)
    is_wsl2 = bool(hw_profile.get("is_wsl2", False))
    ram_headroom_bytes = int(available_ram_bytes * RAM_HEADROOM_FRACTION)
    ram_budget_bytes = _nonneg_int(tier_plan, "ram_budget_bytes", ram_headroom_bytes)
    pinned_ram_weights_bytes = _nonneg_int(tier_plan, "pinned_ram_weights_bytes", 0)
    kv_cache_bytes = _nonneg_int(tier_plan, "kv_cache_bytes", 0)
    kv_cache_quant = str(tier_plan.get("kv_cache_quant", "q8_0"))
    target_context_tokens = _nonneg_int(tier_plan, "target_context_tokens", 0)

    free_ram_after_weights = max(0, ram_headroom_bytes - pinned_ram_weights_bytes)
    desired_kv_cpu_bytes = max(kv_cache_bytes * 2, 0)
    max_local_cpu_size_bytes = min(desired_kv_cpu_bytes, free_ram_after_weights)
    clamped_to_ram = desired_kv_cpu_bytes > free_ram_after_weights
    max_local_cpu_size_gb = round(max_local_cpu_size_bytes / GIB, 2) if max_local_cpu_size_bytes > 0 else 0.0

    warnings: list[str] = []
    if free_ram_after_weights < kv_cache_bytes:
        warnings.append(
            f"Available host RAM after pinned weights ({free_ram_after_weights / GIB:.2f} GiB) "
            f"is smaller than a single KV cache ({kv_cache_bytes / GIB:.2f} GiB); "
            "KV offload cap clamped to avoid OOM."
            + (" Configure ssd_swap_dir for L3 SSD spillover." if not ssd_swap_dir else "")
        )
    elif clamped_to_ram:
        warnings.append(
            f"Requested 2x KV offload cap ({desired_kv_cpu_bytes / GIB:.2f} GiB) exceeds safe "
            f"host RAM headroom after pinned weights ({free_ram_after_weights / GIB:.2f} GiB); "
            f"clamped to {max_local_cpu_size_bytes / GIB:.2f} GiB."
        )

    cleaned_ssd_dir: str | None = None
    max_local_disk_size_bytes = 0
    max_local_disk_size_gb = 0.0
    if ssd_swap_dir is not None and ssd_swap_dir.strip():
        cleaned_ssd_dir = ssd_swap_dir.strip()
        disk_probe_path = (
            cleaned_ssd_dir[len("file://") :]
            if cleaned_ssd_dir.startswith("file://")
            else cleaned_ssd_dir
        )
        max_local_disk_size_bytes, disk_warning = _estimate_disk_swap_bytes(
            disk_probe_path,
            desired_kv_cpu_bytes,
        )
        max_local_disk_size_gb = (
            round(max_local_disk_size_bytes / GIB, 2) if max_local_disk_size_bytes > 0 else 0.0
        )
        if disk_warning is not None:
            warnings.append(disk_warning)

    common: dict[str, Any] = {
        "engine": resolved_engine,
        "available_ram_bytes": available_ram_bytes,
        "ram_headroom_bytes": ram_headroom_bytes,
        "ram_budget_bytes": ram_budget_bytes,
        "pinned_ram_weights_bytes": pinned_ram_weights_bytes,
        "free_ram_after_weights": free_ram_after_weights,
        "kv_cache_bytes": kv_cache_bytes,
        "desired_kv_cpu_bytes": desired_kv_cpu_bytes,
        "max_local_cpu_size_bytes": max_local_cpu_size_bytes,
        "max_local_cpu_size_gb": max_local_cpu_size_gb,
        "clamped_to_ram": clamped_to_ram,
        "kv_cache_quant": kv_cache_quant,
        "target_context_tokens": target_context_tokens,
        "ssd_swap_dir": cleaned_ssd_dir,
        "max_local_disk_size_bytes": max_local_disk_size_bytes,
        "max_local_disk_size_gb": max_local_disk_size_gb,
        "warnings": warnings,
    }

    if resolved_engine == "lmcache":
        chunk_size = 256
        local_cpu = max_local_cpu_size_bytes > 0
        local_disk_uri = _to_file_uri(cleaned_ssd_dir) if cleaned_ssd_dir is not None else None
        env_vars: dict[str, str] = {
            "LMCACHE_USE_EXPERIMENTAL": "True",
            "LMCACHE_CHUNK_SIZE": str(chunk_size),
            "LMCACHE_LOCAL_CPU": "True" if local_cpu else "False",
            "LMCACHE_MAX_LOCAL_CPU_SIZE": f"{max_local_cpu_size_gb:.2f}",
        }
        if local_disk_uri is not None:
            env_vars["LMCACHE_LOCAL_DISK"] = local_disk_uri
            env_vars["LMCACHE_MAX_LOCAL_DISK_SIZE"] = f"{max_local_disk_size_gb:.2f}"
        yaml_preview = _format_lmcache_yaml(
            chunk_size=chunk_size,
            local_cpu=local_cpu,
            max_local_cpu_size_gb=max_local_cpu_size_gb,
            local_disk_uri=local_disk_uri,
            max_local_disk_size_gb=max_local_disk_size_gb,
        )
        config: dict[str, Any] = {
            **common,
            "display_name": "LMCache MP",
            "chunk_size": chunk_size,
            "local_cpu": local_cpu,
            "local_disk": local_disk_uri,
            "env_vars": env_vars,
            "yaml_preview": yaml_preview,
        }
        return config

    # resolved_engine == "sglang_hicache"
    if kv_cache_bytes > 0:
        hicache_ratio = round(max_local_cpu_size_bytes / kv_cache_bytes, 2)
    else:
        hicache_ratio = 0.0 if max_local_cpu_size_bytes == 0 else 1.0
    hicache_write_policy = "write_through"
    use_direct_io = cleaned_ssd_dir is not None and not is_wsl2 and os.name != "nt"
    hicache_io_backend = "direct" if use_direct_io else "kernel"
    hicache_storage_backend = "file" if cleaned_ssd_dir is not None else None
    cli_flags: list[str] = [
        "--enable-hierarchical-cache",
        "--hicache-ratio",
        f"{hicache_ratio:.2f}",
        "--hicache-size",
        str(max_local_cpu_size_bytes // GIB),
        "--hicache-write-policy",
        hicache_write_policy,
        "--hicache-io-backend",
        hicache_io_backend,
    ]
    if cleaned_ssd_dir is not None:
        storage_path = (
            cleaned_ssd_dir[len("file://") :]
            if cleaned_ssd_dir.startswith("file://")
            else cleaned_ssd_dir
        )
        cli_flags.extend(
            [
                "--hicache-storage-backend",
                "file",
                "--hicache-storage-backend-extra-config",
                json.dumps({"file_path": storage_path}),
            ]
        )

    return {
        **common,
        "display_name": "SGLang HiCache",
        "enable_hierarchical_cache": True,
        "hicache_ratio": hicache_ratio,
        "hicache_size_gb": max_local_cpu_size_gb,
        "hicache_write_policy": hicache_write_policy,
        "hicache_io_backend": hicache_io_backend,
        "hicache_storage_backend": hicache_storage_backend,
        "hicache_storage_dir": cleaned_ssd_dir,
        "cli_flags": cli_flags,
    }


__all__ = [
    "RAM_HEADROOM_FRACTION",
    "SUPPORTED_ENGINES",
    "build_kv_offload_config",
]
