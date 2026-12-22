"""Pure-Python standard-library fallback for ``metamorphosis_core._morph_runtime``.

Mirrors the JSON schemas, error behavior, solver math, and ring-buffer prefetch
semantics of the Rust PyO3 crate ``crates/morph-runtime``.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import mmap
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import threading
import time

MIB = 1024 * 1024
GIB = 1024 * MIB
CUDA_OVERHEAD_BYTES = 512 * MIB
DRAFT_VRAM_HEADROOM_BYTES = 512 * MIB
SSM_STATE_BYTES_PER_LAYER = 4 * MIB
RAM_BUDGET_FRACTION = 0.82
MAX_VRAM_STATE_FRACTION = 0.45

RAM_BUFFER_MB = 64
DISK_SAMPLE_MB = 32
RAM_COPY_PASSES = 2
CHUNK_BYTES = 1024 * 1024
PAGE_BYTES = 4096

_NVIDIA_SMI_TIMEOUT_SEC = 5.0


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    fval = float(value)
    return fval == fval and fval not in (float("inf"), float("-inf"))


def _read_text_if_exists(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _parse_nonneg_int(raw: str) -> int | None:
    trimmed = raw.strip()
    if not trimmed or not trimmed.isdigit():
        return None
    try:
        return int(trimmed)
    except ValueError:
        return None


def _supports_native_fp4(cuda_major: int | None) -> bool:
    return cuda_major is not None and cuda_major >= 10


def _detect_wsl2_from_inputs(
    osrelease: str | None,
    proc_version: str | None,
    wsl_distro: str | None,
) -> bool:
    if wsl_distro is not None and wsl_distro.strip():
        return True
    for text in (osrelease, proc_version):
        if text is None:
            continue
        lower = text.lower()
        if "microsoft" in lower or "wsl" in lower:
            return True
    return False


def _detect_wsl2() -> bool:
    osrelease = _read_text_if_exists("/proc/sys/kernel/osrelease")
    proc_version = _read_text_if_exists("/proc/version")
    wsl_distro = os.environ.get("WSL_DISTRO_NAME")
    return _detect_wsl2_from_inputs(osrelease, proc_version, wsl_distro)


def _parse_cpuinfo(text: str) -> tuple[str | None, int | None, int | None, bool, bool]:
    cpu_brand: str | None = None
    avx2 = False
    avx512 = False
    processor_count = 0
    core_pairs: set[tuple[str, str]] = set()
    phys_cpu_cores: dict[str, int] = {}

    current_phys_id: str | None = None
    current_core_id: str | None = None
    current_cpu_cores: int | None = None

    def flush_block() -> None:
        nonlocal current_phys_id, current_core_id, current_cpu_cores
        if current_phys_id is not None and current_core_id is not None:
            core_pairs.add((current_phys_id, current_core_id))
        if current_phys_id is not None and current_cpu_cores is not None and current_cpu_cores > 0:
            phys_cpu_cores.setdefault(current_phys_id, current_cpu_cores)
        current_phys_id = None
        current_core_id = None
        current_cpu_cores = None

    for line in text.splitlines():
        if not line.strip():
            flush_block()
            continue
        if ":" not in line:
            continue
        key_raw, val_raw = line.split(":", 1)
        key = key_raw.strip().lower()
        val = val_raw.strip()

        if key == "processor":
            processor_count += 1
        elif key == "model name" and not cpu_brand and val:
            cpu_brand = val
        elif key == "hardware" and not cpu_brand and val:
            cpu_brand = val
        elif key == "flags":
            flags = set(val.split())
            if "avx2" in flags:
                avx2 = True
            if "avx512f" in flags:
                avx512 = True
        elif key == "physical id":
            current_phys_id = val
        elif key == "core id":
            current_core_id = val
        elif key == "cpu cores":
            parsed = _parse_nonneg_int(val)
            if parsed is not None:
                current_cpu_cores = parsed

    flush_block()

    logical_cores = processor_count if processor_count > 0 else None
    physical_cores: int | None = None
    if core_pairs:
        physical_cores = len(core_pairs)
    elif phys_cpu_cores:
        physical_cores = sum(phys_cpu_cores.values())

    return cpu_brand, physical_cores, logical_cores, avx2, avx512


def _parse_meminfo(text: str) -> tuple[int, int]:
    values_kb: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key_raw, val_raw = line.split(":", 1)
        parts = val_raw.strip().split()
        if not parts:
            continue
        parsed = _parse_nonneg_int(parts[0])
        if parsed is not None:
            values_kb[key_raw.strip()] = parsed

    total_bytes = values_kb.get("MemTotal", 0) * 1024
    if "MemAvailable" in values_kb:
        available_bytes = values_kb["MemAvailable"] * 1024
    elif "MemFree" in values_kb:
        available_kb = (
            values_kb.get("MemFree", 0)
            + values_kb.get("Buffers", 0)
            + values_kb.get("Cached", 0)
        )
        available_bytes = available_kb * 1024
    else:
        available_bytes = total_bytes

    return total_bytes, available_bytes


def _fallback_memory_bytes() -> tuple[int, int]:
    total = 0
    available = 0
    if hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            if page_size > 0 and phys_pages > 0:
                total = page_size * phys_pages
        except (ValueError, OSError):
            pass
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            avail_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            if page_size > 0 and avail_pages > 0:
                available = page_size * avail_pages
        except (ValueError, OSError):
            pass
    if available == 0 and total > 0:
        available = total
    return total, available


def _parse_compute_cap(raw: str) -> tuple[str | None, int | None, int | None]:
    trimmed = raw.strip()
    if not trimmed or trimmed.lower() == "n/a" or "[" in trimmed:
        return None, None, None
    parts = trimmed.split(".")
    major = _parse_nonneg_int(parts[0]) if parts else None
    minor = _parse_nonneg_int(parts[1]) if len(parts) > 1 else None
    if major is not None and minor is not None:
        return f"{major}.{minor}", major, minor
    if major is not None:
        return str(major), major, None
    return None, None, None


def _parse_mib_to_bytes(raw: str) -> int | None:
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    if not _is_finite_number(val) or val < 0.0:
        return None
    return int(val * MIB)


def _parse_nvidia_smi_line(line: str) -> dict[str, object] | None:
    fields = [part.strip() for part in line.split(",")]
    if len(fields) < 4:
        return None
    gpu_name = fields[0]
    if not gpu_name:
        return None
    vram_total_bytes = _parse_mib_to_bytes(fields[1])
    vram_free_bytes = _parse_mib_to_bytes(fields[2])
    if vram_total_bytes is None or vram_free_bytes is None:
        return None
    cuda_cc, cuda_major, cuda_minor = _parse_compute_cap(fields[3])
    return {
        "gpu_name": gpu_name,
        "vram_total_bytes": vram_total_bytes,
        "vram_free_bytes": vram_free_bytes,
        "cuda_compute_capability": cuda_cc,
        "cuda_major": cuda_major,
        "cuda_minor": cuda_minor,
        "probe_mode": "nvidia_smi",
    }


def _probe_nvidia_smi() -> dict[str, object] | None:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=_NVIDIA_SMI_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        parsed = _parse_nvidia_smi_line(line)
        if parsed is not None:
            return parsed
    return None


def probe_system_json() -> str:
    """Probe CPU, SIMD flags, RAM, OS/WSL2, and GPU (via ``nvidia-smi``) and return JSON."""
    cpu_brand: str | None = None
    physical_cores: int | None = None
    logical_cores: int | None = None
    avx2 = False
    avx512 = False

    cpuinfo = _read_text_if_exists("/proc/cpuinfo")
    if cpuinfo is not None:
        cpu_brand, physical_cores, logical_cores, avx2, avx512 = _parse_cpuinfo(cpuinfo)

    if logical_cores is None or logical_cores < 1:
        logical_cores = max(1, os.cpu_count() or 1)
    if physical_cores is None or physical_cores < 1:
        physical_cores = logical_cores
    physical_cores = max(1, physical_cores)

    if not cpu_brand:
        proc_brand = platform.processor().strip()
        if proc_brand:
            cpu_brand = proc_brand
        else:
            arch = platform.machine().strip() or "unknown"
            cpu_brand = f"{arch} CPU"

    meminfo = _read_text_if_exists("/proc/meminfo")
    if meminfo is not None:
        total_ram_bytes, available_ram_bytes = _parse_meminfo(meminfo)
        if total_ram_bytes == 0:
            total_ram_bytes, available_ram_bytes = _fallback_memory_bytes()
    else:
        total_ram_bytes, available_ram_bytes = _fallback_memory_bytes()

    os_name = platform.system().strip() or os.name
    is_wsl2 = _detect_wsl2()

    gpu = _probe_nvidia_smi()
    if gpu is not None:
        cuda_major = gpu["cuda_major"]
        cuda_major_int = cuda_major if isinstance(cuda_major, int) else None
        payload: dict[str, object] = {
            "cpu_brand": cpu_brand,
            "physical_cores": physical_cores,
            "logical_cores": logical_cores,
            "avx2": avx2,
            "avx512": avx512,
            "total_ram_bytes": total_ram_bytes,
            "available_ram_bytes": available_ram_bytes,
            "os_name": os_name,
            "is_wsl2": is_wsl2,
            "gpu_available": True,
            "gpu_name": gpu["gpu_name"],
            "vram_total_bytes": gpu["vram_total_bytes"],
            "vram_free_bytes": gpu["vram_free_bytes"],
            "cuda_compute_capability": gpu["cuda_compute_capability"],
            "cuda_major": cuda_major_int,
            "cuda_minor": gpu["cuda_minor"],
            "supports_native_fp4": _supports_native_fp4(cuda_major_int),
            "probe_mode": "nvidia_smi",
        }
    else:
        payload = {
            "cpu_brand": cpu_brand,
            "physical_cores": physical_cores,
            "logical_cores": logical_cores,
            "avx2": avx2,
            "avx512": avx512,
            "total_ram_bytes": total_ram_bytes,
            "available_ram_bytes": available_ram_bytes,
            "os_name": os_name,
            "is_wsl2": is_wsl2,
            "gpu_available": False,
            "gpu_name": None,
            "vram_total_bytes": 0,
            "vram_free_bytes": 0,
            "cuda_compute_capability": None,
            "cuda_major": None,
            "cuda_minor": None,
            "supports_native_fp4": False,
            "probe_mode": "cpu_only",
        }

    return json.dumps(payload)


def _measure_ram_copy_gbps(buffer_mb: int, passes: int) -> float:
    size = buffer_mb * CHUNK_BYTES
    src = bytearray(b"\x5a") * size
    dst = bytearray(size)

    for offset in range(0, size, PAGE_BYTES):
        src[offset] = (offset + 1) & 0xFF
        dst[offset] = 1

    start = time.perf_counter()
    for _ in range(passes):
        dst[:] = src
    elapsed = time.perf_counter() - start
    if elapsed <= 0.0:
        return 0.0
    return (size * passes) / 1e9 / elapsed


def _measure_disk_seq_read_mbps(sample_mb: int) -> float:
    chunk = bytearray(b"\xa5") * CHUNK_BYTES
    for idx, offset in enumerate(range(0, CHUNK_BYTES, PAGE_BYTES)):
        chunk[offset] = (idx * 31 + 7) & 0xFF

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="morph_bench_",
            suffix=".bin",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            for _ in range(sample_mb):
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())

        total_read = 0
        start = time.perf_counter()
        with open(tmp_path, "rb") as reader:
            while True:
                data = reader.read(CHUNK_BYTES)
                if not data:
                    break
                total_read += len(data)
        elapsed = time.perf_counter() - start
        if elapsed <= 0.0 or total_read == 0:
            return 0.0
        return total_read / 1e6 / elapsed
    except OSError:
        return 0.0
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def run_quick_bench_json() -> str:
    """Measure real RAM copy throughput and sequential disk read throughput."""
    total_start = time.perf_counter()
    ram_copy_gbps = _measure_ram_copy_gbps(RAM_BUFFER_MB, RAM_COPY_PASSES)
    disk_seq_read_mbps = _measure_disk_seq_read_mbps(DISK_SAMPLE_MB)
    elapsed_ms = (time.perf_counter() - total_start) * 1000.0

    return json.dumps(
        {
            "ram_copy_gbps": ram_copy_gbps,
            "ram_buffer_mb": RAM_BUFFER_MB,
            "disk_seq_read_mbps": disk_seq_read_mbps,
            "disk_sample_mb": DISK_SAMPLE_MB,
            "elapsed_ms": elapsed_ms,
        }
    )


def _parse_json_object(raw: str, label: str) -> dict[str, object]:
    if not isinstance(raw, str):
        raise ValueError(f"{label} must be a JSON string")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must decode to a JSON object")
    return parsed


def _require_nonneg_int(data: dict[str, object], key: str, default: int = 0) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"field '{key}' must be a non-negative integer")
    return value


def _optional_nonneg_int(data: dict[str, object], key: str) -> int | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"field '{key}' must be a non-negative integer or null")
    return value


def _require_float(data: dict[str, object], key: str, default: float = 0.0) -> float:
    value = data.get(key, default)
    if not _is_finite_number(value):
        raise ValueError(f"field '{key}' must be a finite number")
    return float(value)  # type: ignore[arg-type]


def _require_str(data: dict[str, object], key: str, default: str) -> str:
    value = data.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"field '{key}' must be a string")
    return value


def _parse_solve_mode(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("invalid solve mode: expected a string")
    normalized = raw.strip().lower().replace("_", "-")
    if normalized in ("max-speed", "balanced", "max-context"):
        return normalized
    raise ValueError(
        f"invalid solve mode '{normalized}': expected 'max-speed', 'balanced', or 'max-context'"
    )


def _effective_hidden_size(hidden_size: int, total_params_b: float) -> int:
    if hidden_size > 0:
        return hidden_size
    if total_params_b <= 8.0:
        return 4096
    if total_params_b <= 16.0:
        return 5120
    if total_params_b <= 35.0:
        return 6144
    if total_params_b <= 75.0:
        return 8192
    return 12288


def _effective_estimated_bytes(
    fmt: str,
    total_params_b: float,
    estimated_bytes: int | None,
) -> int:
    if estimated_bytes is not None and estimated_bytes > 0:
        return estimated_bytes
    if fmt == "mxfp4":
        bpp = 0.55
    elif fmt in ("exl3", "hybrid-awq-gguf"):
        bpp = 0.5625
    elif fmt == "gguf":
        bpp = 0.60
    elif fmt in ("safetensors", "hf-transformers"):
        bpp = 2.0
    else:
        bpp = 0.60
    return int(max(0.0, total_params_b) * 1e9 * bpp)


def solve_tier_plan_json(
    model_json: str,
    hw_json: str,
    mode: str,
    draft_model_mb: int = 0,
) -> str:
    """Compute a VRAM/RAM/NVMe tier allocation plan matching ``solver.rs``."""
    meta = _parse_json_object(model_json, "model_json")
    hw = _parse_json_object(hw_json, "hw_json")
    solve_mode = _parse_solve_mode(mode)

    if isinstance(draft_model_mb, bool) or not isinstance(draft_model_mb, int) or draft_model_mb < 0:
        raise ValueError("draft_model_mb must be a non-negative integer")

    model_name = _require_str(meta, "name", "custom-model")
    total_params_b = _require_float(meta, "total_params_b", 0.0)
    total_layers = _require_nonneg_int(meta, "layer_count", 0)
    attn_opt = _optional_nonneg_int(meta, "attention_layer_count")
    hidden_size_raw = _require_nonneg_int(meta, "hidden_size", 0)
    arch = _require_str(meta, "arch", "dense").strip().lower()
    fmt = _require_str(meta, "format", "gguf").strip().lower()
    est_bytes_opt = _optional_nonneg_int(meta, "estimated_bytes")

    vram_free_bytes = _require_nonneg_int(hw, "vram_free_bytes", 0)
    available_ram_bytes = _require_nonneg_int(hw, "available_ram_bytes", 0)
    gpu_available = bool(hw.get("gpu_available", False))
    supports_native_fp4 = bool(hw.get("supports_native_fp4", False))

    attention_layer_count = min(
        attn_opt if attn_opt is not None else total_layers,
        total_layers,
    )
    ssm_layer_count = max(0, total_layers - attention_layer_count)
    hidden_size = _effective_hidden_size(hidden_size_raw, total_params_b)
    estimated_bytes = _effective_estimated_bytes(fmt, total_params_b, est_bytes_opt)

    if solve_mode == "max-speed":
        kv_cache_quant = "f16"
        kv_bytes_per_elem = 2.0
        target_context_tokens = 4096
    elif solve_mode == "balanced":
        kv_cache_quant = "q8_0"
        kv_bytes_per_elem = 1.0625
        target_context_tokens = 8192 if vram_free_bytes == 0 else 16384
    else:
        kv_cache_quant = "q4_0"
        kv_bytes_per_elem = 0.5625
        target_context_tokens = 32768

    kv_dim = max(hidden_size // 4, 512)
    per_attn_layer_kv = int(
        2.0 * float(target_context_tokens) * float(kv_dim) * kv_bytes_per_elem
    )
    kv_cache_bytes = attention_layer_count * per_attn_layer_kv
    ssm_state_bytes = ssm_layer_count * SSM_STATE_BYTES_PER_LAYER

    overhead = CUDA_OVERHEAD_BYTES if vram_free_bytes > GIB else 0
    vram_budget_bytes = max(0, vram_free_bytes - overhead)
    ram_budget_bytes = int(float(available_ram_bytes) * RAM_BUDGET_FRACTION)

    warnings: list[str] = []
    draft_reservation_bytes = 0
    if draft_model_mb > 0:
        draft_bytes = draft_model_mb * MIB
        if vram_budget_bytes > draft_bytes + DRAFT_VRAM_HEADROOM_BYTES:
            draft_reservation_bytes = draft_bytes
        else:
            warnings.append(
                f"Speculative draft model ({draft_model_mb} MiB) exceeds VRAM headroom "
                f"(requires > {draft_model_mb + 512} MiB free budget); spilling draft model to RAM."
            )

    vram_after_draft = max(0, vram_budget_bytes - draft_reservation_bytes)
    total_state_bytes = kv_cache_bytes + ssm_state_bytes
    vram_state_cap = min(
        int(float(vram_budget_bytes) * MAX_VRAM_STATE_FRACTION),
        vram_after_draft,
    )
    state_in_vram = min(total_state_bytes, vram_state_cap)
    state_spill_to_ram = max(0, total_state_bytes - state_in_vram)
    if state_spill_to_ram > 0:
        warnings.append(
            f"KV/SSM state spilled to RAM ({state_in_vram / MIB:.1f} MiB in VRAM, "
            f"{state_spill_to_ram / MIB:.1f} MiB in RAM)."
        )

    usable_vram_for_weights = max(0, vram_after_draft - state_in_vram)
    usable_ram_for_weights = max(0, ram_budget_bytes - state_spill_to_ram)

    if total_layers == 0:
        vram_layers = 0
        pinned_ram_layers = 0
        nvme_stream_layers = 0
        vram_weights_bytes = 0
        pinned_ram_weights_bytes = 0
        nvme_weights_bytes = estimated_bytes
    elif estimated_bytes == 0:
        if vram_free_bytes > 0:
            vram_layers = total_layers
            pinned_ram_layers = 0
        else:
            vram_layers = 0
            pinned_ram_layers = total_layers
        nvme_stream_layers = 0
        vram_weights_bytes = 0
        pinned_ram_weights_bytes = 0
        nvme_weights_bytes = 0
    else:
        bytes_per_layer = (estimated_bytes + total_layers - 1) // total_layers
        vram_layers = min(usable_vram_for_weights // bytes_per_layer, total_layers)
        rem_layers_after_vram = total_layers - vram_layers
        pinned_ram_layers = min(
            usable_ram_for_weights // bytes_per_layer,
            rem_layers_after_vram,
        )
        nvme_stream_layers = rem_layers_after_vram - pinned_ram_layers

        vram_weights_bytes = min(vram_layers * bytes_per_layer, estimated_bytes)
        rem_w = max(0, estimated_bytes - vram_weights_bytes)
        pinned_ram_weights_bytes = min(pinned_ram_layers * bytes_per_layer, rem_w)
        nvme_weights_bytes = max(0, rem_w - pinned_ram_weights_bytes)

    if supports_native_fp4:
        if solve_mode == "max-speed" and nvme_stream_layers == 0:
            recommended_quant = "NVFP4"
        else:
            recommended_quant = "MXFP4"
    elif gpu_available and pinned_ram_layers == 0 and nvme_stream_layers == 0:
        recommended_quant = "EXL3"
    else:
        recommended_quant = "IQ3_XXS+Q6_K"

    if nvme_stream_layers > 0:
        recommended_backend = "airllm_stream"
    elif fmt in ("hf-transformers", "safetensors"):
        recommended_backend = "transformers"
    elif fmt == "exl3" and gpu_available and pinned_ram_layers == 0:
        recommended_backend = "exllamav3"
    elif arch in ("moe", "hybrid-ssm-moe") and gpu_available and pinned_ram_layers > 0:
        recommended_backend = "ktransformers"
    else:
        recommended_backend = "llamacpp"

    if vram_free_bytes == 0:
        warnings.append(
            "Running in cpu_only mode (0 bytes free VRAM); no GPU acceleration available."
        )
    if pinned_ram_layers > 0:
        warnings.append(
            f"PCIe/CPU split offload active: {pinned_ram_layers}/{total_layers} layers pinned in system RAM."
        )
    if nvme_stream_layers > 0:
        warnings.append(
            f"Slow NVMe shard streaming required: {nvme_stream_layers}/{total_layers} layers "
            "exceed VRAM+RAM budgets; expect slow token generation."
        )

    plan = {
        "model_name": model_name,
        "arch": arch,
        "format": fmt,
        "mode": solve_mode,
        "total_layers": total_layers,
        "attention_layer_count": attention_layer_count,
        "ssm_layer_count": ssm_layer_count,
        "vram_layers": vram_layers,
        "pinned_ram_layers": pinned_ram_layers,
        "nvme_stream_layers": nvme_stream_layers,
        "vram_weights_bytes": vram_weights_bytes,
        "pinned_ram_weights_bytes": pinned_ram_weights_bytes,
        "nvme_weights_bytes": nvme_weights_bytes,
        "kv_cache_bytes": kv_cache_bytes,
        "ssm_state_bytes": ssm_state_bytes,
        "draft_reservation_bytes": draft_reservation_bytes,
        "vram_budget_bytes": vram_budget_bytes,
        "ram_budget_bytes": ram_budget_bytes,
        "target_context_tokens": target_context_tokens,
        "kv_cache_quant": kv_cache_quant,
        "recommended_quant": recommended_quant,
        "recommended_backend": recommended_backend,
        "supports_native_fp4": supports_native_fp4,
        "warnings": warnings,
    }
    return json.dumps(plan)


@dataclass
class _MappedShard:
    index: int
    path: str
    len_bytes: int
    first_byte_sample: int | None
    file_obj: object
    mm: mmap.mmap | None

    def close(self) -> None:
        if self.mm is not None:
            try:
                self.mm.close()
            except (BufferError, ValueError, OSError):
                pass
            self.mm = None
        close_fn = getattr(self.file_obj, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except OSError:
                pass


def _open_mapped_shard(index: int, path: Path) -> _MappedShard:
    file_obj = path.open("rb")
    try:
        len_bytes = os.fstat(file_obj.fileno()).st_size
        if len_bytes > 0:
            mm = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
            first_byte_sample: int | None = int(mm[0])
        else:
            mm = None
            first_byte_sample = None
    except Exception:
        file_obj.close()
        raise
    return _MappedShard(
        index=index,
        path=str(path),
        len_bytes=len_bytes,
        first_byte_sample=first_byte_sample,
        file_obj=file_obj,
        mm=mm,
    )


class ShardRingBuffer:
    """Memory-mapped ring buffer with background thread lookahead prefetching."""

    def __init__(self, shard_paths: list[str], window_size: int = 2) -> None:
        if not shard_paths:
            raise ValueError("shard_paths must not be empty")
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise ValueError("window_size must be >= 1")

        resolved: list[Path] = []
        for raw_path in shard_paths:
            path = Path(raw_path)
            if not path.exists():
                raise FileNotFoundError(f"shard file not found: {path}")
            if not path.is_file():
                raise ValueError(f"shard path is not a regular file: {path}")
            resolved.append(path)

        self._paths: list[Path] = resolved
        self._window_size: int = window_size
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._mmaps: dict[int, _MappedShard] = {}
        self._pending: dict[int, tuple[int, Future[_MappedShard | None]]] = {}
        self._next_job_id = 1
        self._hits = 0
        self._misses = 0
        self._prefetched_bytes = 0
        self._closed = False

    def _prefetch_worker(self, index: int, job_id: int) -> _MappedShard | None:
        with self._lock:
            entry = self._pending.get(index)
            if self._closed or entry is None or entry[0] != job_id:
                return None

        try:
            shard = _open_mapped_shard(index, self._paths[index])
        except Exception:
            with self._lock:
                entry = self._pending.get(index)
                if entry is not None and entry[0] == job_id:
                    self._pending.pop(index, None)
            raise

        discard = False
        stale: _MappedShard | None = None
        with self._lock:
            entry = self._pending.get(index)
            if self._closed or entry is None or entry[0] != job_id:
                discard = True
            else:
                self._pending.pop(index, None)
                stale = self._mmaps.pop(index, None)
                self._mmaps[index] = shard
                self._prefetched_bytes += shard.len_bytes

        if stale is not None:
            stale.close()
        if discard:
            shard.close()
            return None
        return shard

    def _evict_and_prefetch_locked(
        self,
        active_index: int,
    ) -> tuple[list[_MappedShard], list[Future[_MappedShard | None]]]:
        shard_count = len(self._paths)
        keep_count = min(shard_count, self._window_size + 1)
        keep = {(active_index + offset) % shard_count for offset in range(keep_count)}

        to_close: list[_MappedShard] = []
        for idx in list(self._mmaps.keys()):
            if idx not in keep:
                to_close.append(self._mmaps.pop(idx))

        to_cancel: list[Future[_MappedShard | None]] = []
        for idx in list(self._pending.keys()):
            if idx not in keep:
                _, fut = self._pending.pop(idx)
                to_cancel.append(fut)

        lookahead_count = min(self._window_size, shard_count - 1)
        for offset in range(1, lookahead_count + 1):
            next_idx = (active_index + offset) % shard_count
            if next_idx in self._mmaps or next_idx in self._pending:
                continue
            job_id = self._next_job_id
            self._next_job_id += 1
            fut = self._executor.submit(self._prefetch_worker, next_idx, job_id)
            self._pending[next_idx] = (job_id, fut)

        return to_close, to_cancel

    def acquire_shard_meta_json(self, index: int) -> str:
        """Acquire metadata for ``index`` and schedule lookahead prefetching."""
        shard_count = len(self._paths)
        if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= shard_count:
            raise ValueError(f"shard index {index} out of range for {shard_count} shards")

        pending_future: Future[_MappedShard | None] | None = None
        shard: _MappedShard | None = None
        cache_hit = False
        to_close: list[_MappedShard] = []
        to_cancel: list[Future[_MappedShard | None]] = []

        with self._lock:
            if self._closed:
                raise ValueError("ShardRingBuffer is closed")
            existing = self._mmaps.get(index)
            if existing is not None:
                shard = existing
                cache_hit = True
                self._hits += 1
                to_close, to_cancel = self._evict_and_prefetch_locked(index)
            elif index in self._pending:
                _, pending_future = self._pending[index]

        if pending_future is not None:
            prefetched = pending_future.result()
            with self._lock:
                if self._closed:
                    raise ValueError("ShardRingBuffer is closed")
                existing = self._mmaps.get(index)
                if existing is not None:
                    shard = existing
                    cache_hit = True
                    self._hits += 1
                    to_close, to_cancel = self._evict_and_prefetch_locked(index)
                elif prefetched is not None:
                    shard = prefetched
                    self._mmaps[index] = prefetched
                    cache_hit = True
                    self._hits += 1
                    to_close, to_cancel = self._evict_and_prefetch_locked(index)

        if shard is None:
            opened = _open_mapped_shard(index, self._paths[index])
            stale: _MappedShard | None = None
            with self._lock:
                if self._closed:
                    stale = opened
                else:
                    existing = self._mmaps.get(index)
                    if existing is not None:
                        shard = existing
                        stale = opened
                        cache_hit = True
                        self._hits += 1
                    else:
                        shard = opened
                        self._mmaps[index] = opened
                        cache_hit = False
                        self._misses += 1
                    to_close, to_cancel = self._evict_and_prefetch_locked(index)
            if stale is not None:
                stale.close()
            if shard is None:
                raise ValueError("ShardRingBuffer is closed")

        for fut in to_cancel:
            fut.cancel()
        for old_shard in to_close:
            old_shard.close()

        return json.dumps(
            {
                "index": shard.index,
                "path": shard.path,
                "len_bytes": shard.len_bytes,
                "first_byte_sample": shard.first_byte_sample,
                "cache_hit": cache_hit,
            }
        )

    def stats_json(self) -> str:
        """Return ring-buffer cache and prefetch telemetry counters as JSON."""
        with self._lock:
            hits = self._hits
            misses = self._misses
            prefetched_bytes = self._prefetched_bytes
            shard_count = len(self._paths)
            window_size = self._window_size

        total = hits + misses
        hit_rate = (hits / total) if total > 0 else 0.0
        return json.dumps(
            {
                "shard_count": shard_count,
                "window_size": window_size,
                "hits": hits,
                "misses": misses,
                "prefetched_bytes": prefetched_bytes,
                "hit_rate": hit_rate,
            }
        )

    def close(self) -> None:
        """Release all memory maps and shut down the prefetch executor."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending_entries = list(self._pending.values())
            self._pending.clear()

        for _, fut in pending_entries:
            fut.cancel()
        self._executor.shutdown(wait=True, cancel_futures=True)

        with self._lock:
            shards = list(self._mmaps.values())
            self._mmaps.clear()

        for shard in shards:
            shard.close()

    def __enter__(self) -> ShardRingBuffer:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def simulate_ring_buffer_json(
    shard_paths: list[str],
    window_size: int,
    access_indices: list[int],
) -> str:
    """Drive ``ShardRingBuffer`` across ``access_indices`` and return final stats JSON."""
    ring = ShardRingBuffer(shard_paths, window_size)
    try:
        for index in access_indices:
            ring.acquire_shard_meta_json(index)
        return ring.stats_json()
    finally:
        ring.close()


__all__ = [
    "ShardRingBuffer",
    "probe_system_json",
    "run_quick_bench_json",
    "simulate_ring_buffer_json",
    "solve_tier_plan_json",
]
