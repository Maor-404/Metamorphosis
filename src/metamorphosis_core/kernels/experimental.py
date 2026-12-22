"""Opt-in detector and Python bridge for experimental CUDA kernels."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any
import warnings

ENV_VAR = "MORPH_EXPERIMENTAL_CUDA"
LIBRARY_NAME = "libmorph_experimental_cuda.so"
KERNEL_SOURCES: tuple[str, ...] = ("morph_kv_quant.cu", "morph_awq_gemv.cu")
_NVIDIA_SMI_TIMEOUT_SEC = 5.0

_LIB_CACHE: dict[tuple[str, int, int], ctypes.CDLL] = {}


def _is_enabled(enabled: bool | None) -> bool:
    if enabled is not None:
        return bool(enabled)
    return os.environ.get(ENV_VAR, "").strip() == "1"


def _check_cuda_available() -> bool:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=_NVIDIA_SMI_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _find_compiled_library() -> str | None:
    package_dir = Path(__file__).resolve().parent
    candidates: list[Path] = [
        package_dir / LIBRARY_NAME,
        Path.cwd() / "kernels" / "experimental_cuda" / "build" / LIBRARY_NAME,
    ]
    if len(package_dir.parents) >= 3:
        repo_root = package_dir.parents[2]
        candidates.append(repo_root / "kernels" / "experimental_cuda" / "build" / LIBRARY_NAME)

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return str(resolved)
    return None


def experimental_cuda_status(enabled: bool | None = None) -> dict[str, Any]:
    """Inspect environment opt-in, CUDA tooling, and compiled experimental kernel library."""
    active = _is_enabled(enabled)
    nvcc_path = shutil.which("nvcc")
    nvcc_available = nvcc_path is not None
    cuda_available = _check_cuda_available()
    compiled_library = _find_compiled_library()

    if not active:
        status = "disabled"
        message = (
            f"Experimental CUDA kernels are disabled (set {ENV_VAR}=1 or pass enabled=True to opt in)."
        )
    elif not cuda_available:
        status = "cuda_unavailable"
        nvcc_note = "nvcc found" if nvcc_available else "nvcc not found"
        message = (
            f"Experimental CUDA kernels enabled, but no CUDA GPU detected via nvidia-smi ({nvcc_note})."
        )
    elif compiled_library is None:
        status = "not_compiled"
        if nvcc_available:
            message = (
                f"CUDA detected, but {LIBRARY_NAME} is not built under "
                "kernels/experimental_cuda/build/ or the package directory."
            )
        else:
            message = (
                f"CUDA GPU detected, but {LIBRARY_NAME} is not built and nvcc was not found on PATH."
            )
    else:
        status = "ready"
        message = f"Experimental CUDA kernel library found at {compiled_library}."

    return {
        "enabled": active,
        "env_var": ENV_VAR,
        "nvcc_available": nvcc_available,
        "nvcc_path": nvcc_path,
        "cuda_available": cuda_available,
        "compiled_library": compiled_library,
        "status": status,
        "message": message,
        "kernels": list(KERNEL_SOURCES),
    }


def _optional_import_torch() -> Any | None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    return torch


def _optional_import_numpy() -> Any | None:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        return None
    return np


def _is_torch_tensor(obj: Any, torch_mod: Any | None) -> bool:
    return torch_mod is not None and isinstance(obj, torch_mod.Tensor)


def _is_numpy_array(obj: Any, np_mod: Any | None) -> bool:
    return np_mod is not None and isinstance(obj, np_mod.ndarray)


def _load_cuda_library(library_path: str) -> ctypes.CDLL:
    stat = os.stat(library_path)
    cache_key = (library_path, stat.st_mtime_ns, stat.st_size)
    cached = _LIB_CACHE.get(cache_key)
    if cached is not None:
        return cached
    lib = ctypes.CDLL(library_path)
    _LIB_CACHE[cache_key] = lib
    return lib


def _bind_kv_symbols(lib: ctypes.CDLL) -> tuple[Any, Any]:
    quant_fn = lib.morph_kv_quantize_q8_f16
    quant_fn.argtypes = [
        ctypes.c_void_p,  # const void* input_fp16
        ctypes.c_void_p,  # int8_t* output_q8
        ctypes.c_void_p,  # float* output_scales
        ctypes.c_int64,   # int64_t num_elements
        ctypes.c_int,     # int group_size
        ctypes.c_void_p,  # void* stream
    ]
    quant_fn.restype = ctypes.c_int

    dequant_fn = lib.morph_kv_dequantize_q8_f16
    dequant_fn.argtypes = [
        ctypes.c_void_p,  # const int8_t* input_q8
        ctypes.c_void_p,  # const float* input_scales
        ctypes.c_void_p,  # void* output_fp16
        ctypes.c_int64,   # int64_t num_elements
        ctypes.c_int,     # int group_size
        ctypes.c_void_p,  # void* stream
    ]
    dequant_fn.restype = ctypes.c_int
    return quant_fn, dequant_fn


def _bind_awq_symbol(lib: ctypes.CDLL) -> Any:
    gemv_fn = lib.morph_awq_gemv_f16
    gemv_fn.argtypes = [
        ctypes.c_void_p,  # const void* x_fp16
        ctypes.c_void_p,  # const uint32_t* w_packed_int4
        ctypes.c_void_p,  # const void* awq_scales_fp16
        ctypes.c_void_p,  # const uint32_t* awq_zeros_packed (nullable)
        ctypes.c_void_p,  # void* y_fp16
        ctypes.c_int,     # int out_features
        ctypes.c_int,     # int in_features
        ctypes.c_int,     # int group_size
        ctypes.c_void_p,  # void* stream
    ]
    gemv_fn.restype = ctypes.c_int
    return gemv_fn


def _validate_group_size(group_size: int) -> int:
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError(f"group_size must be a positive integer, got {group_size!r}")
    return group_size


def _to_f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _flatten_numeric_sequence(obj: Any) -> tuple[list[float], tuple[int, ...]]:
    if not isinstance(obj, (list, tuple)):
        raise TypeError(
            f"expected a list, tuple, numpy.ndarray, or torch.Tensor, got {type(obj).__name__}"
        )
    if len(obj) == 0:
        return [], (0,)
    first = obj[0]
    if isinstance(first, (list, tuple)):
        flat: list[float] = []
        sub_shape: tuple[int, ...] | None = None
        for item in obj:
            item_flat, item_shape = _flatten_numeric_sequence(item)
            if sub_shape is None:
                sub_shape = item_shape
            elif item_shape != sub_shape:
                raise ValueError("ragged nested sequences are not supported")
            flat.extend(item_flat)
        assert sub_shape is not None
        return flat, (len(obj),) + sub_shape

    values: list[float] = []
    for item in obj:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"expected numeric element, got {type(item).__name__}")
        values.append(float(item))
    return values, (len(obj),)


def _unflatten_sequence(flat: list[Any], shape: tuple[int, ...]) -> Any:
    if len(shape) == 1:
        return flat
    stride = math.prod(shape[1:])
    if stride == 0:
        return [[] for _ in range(shape[0])]
    return [
        _unflatten_sequence(flat[i * stride : (i + 1) * stride], shape[1:])
        for i in range(shape[0])
    ]


def _flatten_1d_float_sequence(obj: Any, name: str) -> list[float]:
    if not isinstance(obj, (list, tuple)):
        raise TypeError(f"{name} must be a 1D sequence, got {type(obj).__name__}")
    out: list[float] = []
    for item in obj:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{name} must be a 1D sequence of real numbers")
        out.append(float(item))
    return out


def _as_2d_sequence(obj: Any, name: str, *, require_int: bool) -> tuple[list[list[Any]], int, int]:
    if not isinstance(obj, (list, tuple)):
        raise TypeError(f"{name} must be a 2D sequence, got {type(obj).__name__}")
    rows = len(obj)
    cols: int | None = None
    parsed: list[list[Any]] = []
    for row in obj:
        if not isinstance(row, (list, tuple)):
            raise ValueError(f"{name} must be a 2D sequence")
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise ValueError(f"{name} rows must all have equal length")
        parsed_row: list[Any] = []
        for item in row:
            if isinstance(item, bool):
                raise ValueError(f"{name} must not contain boolean values")
            if require_int:
                if not isinstance(item, int):
                    raise ValueError(f"{name} must contain integer packed uint32 words")
                parsed_row.append(item & 0xFFFFFFFF)
            else:
                if not isinstance(item, (int, float)):
                    raise ValueError(f"{name} must contain real numeric values")
                parsed_row.append(float(item))
        parsed.append(parsed_row)
    return parsed, rows, 0 if cols is None else cols


def _kv_quantize_q8_reference_torch(
    x: Any,
    group_size: int,
    torch_mod: Any,
) -> tuple[Any, Any, Any, int, int]:
    num_elements = int(x.numel())
    num_groups = (num_elements + group_size - 1) // group_size
    out_dtype = x.dtype if x.is_floating_point() else torch_mod.float32
    if num_elements == 0:
        return (
            torch_mod.empty(x.shape, dtype=torch_mod.int8, device=x.device),
            torch_mod.empty((0,), dtype=torch_mod.float32, device=x.device),
            torch_mod.empty(x.shape, dtype=out_dtype, device=x.device),
            0,
            0,
        )

    flat = x.reshape(-1).to(torch_mod.float32)
    padded_len = num_groups * group_size
    if padded_len != num_elements:
        pad = torch_mod.zeros((padded_len - num_elements,), dtype=torch_mod.float32, device=x.device)
        flat = torch_mod.cat([flat, pad], dim=0)
    groups = flat.view(num_groups, group_size)
    max_abs = groups.abs().amax(dim=1)
    scales = torch_mod.where(max_abs > 0.0, max_abs / 127.0, torch_mod.zeros_like(max_abs))
    scales = scales.to(torch_mod.float32)
    safe_scales = torch_mod.where(scales > 0.0, scales, torch_mod.ones_like(scales))
    q_padded = torch_mod.where(
        (scales > 0.0).unsqueeze(1),
        torch_mod.clamp(torch_mod.rint(groups / safe_scales.unsqueeze(1)), -127.0, 127.0),
        torch_mod.zeros_like(groups),
    ).to(torch_mod.int8)
    deq_padded = (q_padded.to(torch_mod.float32) * scales.unsqueeze(1)).to(out_dtype)

    q8 = q_padded.reshape(-1)[:num_elements].reshape(x.shape)
    dequantized = deq_padded.reshape(-1)[:num_elements].reshape(x.shape)
    return q8, scales, dequantized, num_elements, num_groups


def _kv_quantize_q8_reference_numpy(
    x: Any,
    group_size: int,
    np_mod: Any,
) -> tuple[Any, Any, Any, int, int]:
    num_elements = int(x.size)
    num_groups = (num_elements + group_size - 1) // group_size
    out_dtype = x.dtype if np_mod.issubdtype(x.dtype, np_mod.floating) else np_mod.float32
    if num_elements == 0:
        return (
            np_mod.empty(x.shape, dtype=np_mod.int8),
            np_mod.empty((0,), dtype=np_mod.float32),
            np_mod.empty(x.shape, dtype=out_dtype),
            0,
            0,
        )

    flat = x.reshape(-1).astype(np_mod.float32, copy=False)
    padded_len = num_groups * group_size
    if padded_len != num_elements:
        flat = np_mod.pad(flat, (0, padded_len - num_elements), mode="constant", constant_values=0.0)
    groups = flat.reshape(num_groups, group_size)
    max_abs = np_mod.max(np_mod.abs(groups), axis=1)
    scales = np_mod.where(max_abs > 0.0, max_abs / 127.0, 0.0).astype(np_mod.float32)
    safe_scales = np_mod.where(scales > 0.0, scales, 1.0).astype(np_mod.float32)
    q_padded = np_mod.where(
        (scales > 0.0)[:, None],
        np_mod.clip(np_mod.rint(groups / safe_scales[:, None]), -127.0, 127.0),
        0.0,
    ).astype(np_mod.int8)
    deq_padded = (q_padded.astype(np_mod.float32) * scales[:, None]).astype(out_dtype)

    q8 = q_padded.reshape(-1)[:num_elements].reshape(x.shape)
    dequantized = deq_padded.reshape(-1)[:num_elements].reshape(x.shape)
    return q8, scales, dequantized, num_elements, num_groups


def _kv_quantize_q8_reference_python(
    x: Any,
    group_size: int,
) -> tuple[Any, list[float], Any, int, int]:
    flat, shape = _flatten_numeric_sequence(x)
    num_elements = len(flat)
    num_groups = (num_elements + group_size - 1) // group_size
    if num_elements == 0:
        return _unflatten_sequence([], shape), [], _unflatten_sequence([], shape), 0, 0

    q_flat: list[int] = [0] * num_elements
    deq_flat: list[float] = [0.0] * num_elements
    scales: list[float] = [0.0] * num_groups

    for g in range(num_groups):
        start = g * group_size
        end = min(start + group_size, num_elements)
        max_abs = max(abs(v) for v in flat[start:end])
        scale = _to_f32(max_abs / 127.0) if max_abs > 0.0 else 0.0
        scales[g] = scale
        if scale == 0.0:
            continue
        for idx in range(start, end):
            scaled = flat[idx] / scale
            rounded = round(scaled)
            q_val = int(max(-127, min(127, rounded)))
            q_flat[idx] = q_val
            deq_flat[idx] = float(q_val) * scale

    return _unflatten_sequence(q_flat, shape), scales, _unflatten_sequence(deq_flat, shape), num_elements, num_groups


def _kv_quantize_q8_reference(
    x: Any,
    group_size: int,
    torch_mod: Any | None,
    np_mod: Any | None,
) -> tuple[Any, Any, Any, int, int]:
    if _is_torch_tensor(x, torch_mod):
        return _kv_quantize_q8_reference_torch(x, group_size, torch_mod)
    if _is_numpy_array(x, np_mod):
        return _kv_quantize_q8_reference_numpy(x, group_size, np_mod)
    return _kv_quantize_q8_reference_python(x, group_size)


def _kv_quantize_q8_cuda(
    x: Any,
    group_size: int,
    library_path: str,
    torch_mod: Any,
) -> dict[str, Any]:
    lib = _load_cuda_library(library_path)
    quant_fn, dequant_fn = _bind_kv_symbols(lib)

    num_elements = int(x.numel())
    num_groups = (num_elements + group_size - 1) // group_size
    output_q8 = torch_mod.empty(x.shape, dtype=torch_mod.int8, device=x.device)
    output_scales = torch_mod.empty((num_groups,), dtype=torch_mod.float32, device=x.device)
    dequantized = torch_mod.empty(x.shape, dtype=torch_mod.float16, device=x.device)

    elapsed_ms: float | None = None
    effective_bandwidth_gbps: float | None = None

    if num_elements > 0:
        stream_obj = torch_mod.cuda.current_stream(device=x.device)
        stream_ptr = ctypes.c_void_p(stream_obj.cuda_stream)
        start_event = torch_mod.cuda.Event(enable_timing=True)
        end_event = torch_mod.cuda.Event(enable_timing=True)

        start_event.record(stream_obj)
        rc_q = int(
            quant_fn(
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(output_q8.data_ptr()),
                ctypes.c_void_p(output_scales.data_ptr()),
                num_elements,
                group_size,
                stream_ptr,
            )
        )
        if rc_q != 0:
            raise RuntimeError(f"morph_kv_quantize_q8_f16 failed with CUDA error code {rc_q}")
        rc_d = int(
            dequant_fn(
                ctypes.c_void_p(output_q8.data_ptr()),
                ctypes.c_void_p(output_scales.data_ptr()),
                ctypes.c_void_p(dequantized.data_ptr()),
                num_elements,
                group_size,
                stream_ptr,
            )
        )
        if rc_d != 0:
            raise RuntimeError(f"morph_kv_dequantize_q8_f16 failed with CUDA error code {rc_d}")
        end_event.record(stream_obj)
        end_event.synchronize()

        elapsed_ms = float(start_event.elapsed_time(end_event))
        total_bytes = 2 * (num_elements * 3 + num_groups * 4)
        if elapsed_ms > 0.0:
            effective_bandwidth_gbps = total_bytes / (elapsed_ms * 1e6)

    return {
        "status": "ok",
        "backend": "experimental_cuda",
        "used_cuda_kernel": True,
        "q8": output_q8,
        "scales": output_scales,
        "dequantized": dequantized,
        "group_size": group_size,
        "num_elements": num_elements,
        "num_groups": num_groups,
        "elapsed_ms": elapsed_ms,
        "effective_bandwidth_gbps": effective_bandwidth_gbps,
        "warnings": [],
        "message": f"Executed morph_kv_quantize_q8_f16 and morph_kv_dequantize_q8_f16 from {library_path}.",
    }


def kv_quantize_q8(
    x: Any,
    group_size: int = 32,
    *,
    enabled: bool | None = None,
) -> dict[str, Any]:
    """Quantize and dequantize values using symmetric per-group INT8/Q8_0 scaling.

    Strictly gated behind ``MORPH_EXPERIMENTAL_CUDA=1`` (or ``enabled=True``).
    When disabled or when CUDA/compiled kernels/contiguous CUDA FP16 inputs are
    unavailable, emits a ``RuntimeWarning`` and executes the exact reference math
    labeled ``backend="fallback_reference"`` with ``elapsed_ms=None``.
    """
    gsize = _validate_group_size(group_size)
    info = experimental_cuda_status(enabled=enabled)
    torch_mod = _optional_import_torch()
    np_mod = _optional_import_numpy()

    if info["status"] == "ready" and info["compiled_library"] is not None:
        lib_path = str(info["compiled_library"])
        if torch_mod is None or not torch_mod.cuda.is_available():
            fallback_status = "cuda_unavailable"
            msg = (
                "Experimental CUDA library is present, but PyTorch CUDA runtime is unavailable; "
                "falling back to reference Q8_0 implementation."
            )
        elif not (
            _is_torch_tensor(x, torch_mod)
            and x.is_cuda
            and x.dtype == torch_mod.float16
            and x.is_contiguous()
        ):
            fallback_status = "unsupported_input"
            msg = (
                "morph_kv_quantize_q8_f16 requires a contiguous CUDA torch.float16 tensor; "
                "falling back to reference Q8_0 implementation."
            )
        else:
            try:
                return _kv_quantize_q8_cuda(x, gsize, lib_path, torch_mod)
            except (OSError, AttributeError) as exc:
                fallback_status = "not_compiled"
                msg = (
                    f"Failed to load experimental CUDA symbols from {lib_path} ({exc}); "
                    "falling back to reference Q8_0 implementation."
                )
    else:
        fallback_status = str(info["status"])
        msg = f"{info['message']} Falling back to reference Q8_0 implementation."

    warnings.warn(msg, RuntimeWarning, stacklevel=2)
    q8, scales, dequantized, num_elements, num_groups = _kv_quantize_q8_reference(
        x, gsize, torch_mod, np_mod
    )
    return {
        "status": fallback_status,
        "backend": "fallback_reference",
        "used_cuda_kernel": False,
        "q8": q8,
        "scales": scales,
        "dequantized": dequantized,
        "group_size": gsize,
        "num_elements": num_elements,
        "num_groups": num_groups,
        "elapsed_ms": None,
        "effective_bandwidth_gbps": None,
        "warnings": [msg],
        "message": msg,
    }


def _validate_awq_shapes(
    in_features: int,
    w_shape: tuple[int, int],
    s_shape: tuple[int, int],
    z_shape: tuple[int, int] | None,
    group_size: int,
) -> tuple[int, int]:
    if in_features <= 0:
        raise ValueError(f"in_features must be positive, got {in_features}")
    if in_features % 8 != 0:
        raise ValueError(f"in_features must be divisible by 8 for packed INT4 weights, got {in_features}")
    out_features, packed_cols = w_shape
    if out_features <= 0:
        raise ValueError(f"out_features must be positive, got {out_features}")
    expected_packed_cols = in_features // 8
    if packed_cols != expected_packed_cols:
        raise ValueError(
            f"w_packed_int4 shape mismatch: expected ({out_features}, {expected_packed_cols}), got {w_shape}"
        )
    num_groups = (in_features + group_size - 1) // group_size
    if s_shape != (out_features, num_groups):
        raise ValueError(
            f"awq_scales shape mismatch: expected ({out_features}, {num_groups}), got {s_shape}"
        )
    if z_shape is not None:
        expected_zero_cols = (num_groups + 7) // 8
        if z_shape != (out_features, expected_zero_cols):
            raise ValueError(
                "awq_zeros_packed shape mismatch: "
                f"expected ({out_features}, {expected_zero_cols}), got {z_shape}"
            )
    return out_features, num_groups


def _to_uint32_np(arr: Any, np_mod: Any, name: str) -> Any:
    a = np_mod.asarray(arr)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {a.shape}")
    if a.dtype == np_mod.uint32:
        return a
    if a.dtype == np_mod.int32:
        return a.view(np_mod.uint32)
    if not np_mod.issubdtype(a.dtype, np_mod.integer):
        raise ValueError(f"{name} must contain integer packed uint32 words, got dtype {a.dtype}")
    return (a.astype(np_mod.int64) & 0xFFFFFFFF).astype(np_mod.uint32)


def _awq_gemv_reference_torch(
    x: Any,
    w_packed_int4: Any,
    awq_scales: Any,
    awq_zeros_packed: Any | None,
    group_size: int,
    torch_mod: Any,
) -> tuple[Any, int, int, int]:
    x_t = torch_mod.as_tensor(x)
    if x_t.ndim != 1:
        raise ValueError(f"x must be a 1D vector, got shape {tuple(x_t.shape)}")
    in_features = int(x_t.shape[0])
    out_dtype = x_t.dtype if x_t.is_floating_point() else torch_mod.float32

    w_t = torch_mod.as_tensor(w_packed_int4, device=x_t.device)
    if w_t.ndim != 2:
        raise ValueError(f"w_packed_int4 must be a 2D tensor, got shape {tuple(w_t.shape)}")
    if w_t.dtype == torch_mod.bool or w_t.is_floating_point() or w_t.is_complex():
        raise ValueError(f"w_packed_int4 must contain integer packed uint32 words, got dtype {w_t.dtype}")

    s_t = torch_mod.as_tensor(awq_scales, device=x_t.device)
    if s_t.ndim != 2:
        raise ValueError(f"awq_scales must be a 2D tensor, got shape {tuple(s_t.shape)}")

    z_t = None
    z_shape: tuple[int, int] | None = None
    if awq_zeros_packed is not None:
        z_t = torch_mod.as_tensor(awq_zeros_packed, device=x_t.device)
        if z_t.ndim != 2:
            raise ValueError(f"awq_zeros_packed must be a 2D tensor, got shape {tuple(z_t.shape)}")
        if z_t.dtype == torch_mod.bool or z_t.is_floating_point() or z_t.is_complex():
            raise ValueError(
                f"awq_zeros_packed must contain integer packed uint32 words, got dtype {z_t.dtype}"
            )
        z_shape = (int(z_t.shape[0]), int(z_t.shape[1]))

    out_features, num_groups = _validate_awq_shapes(
        in_features,
        (int(w_t.shape[0]), int(w_t.shape[1])),
        (int(s_t.shape[0]), int(s_t.shape[1])),
        z_shape,
        group_size,
    )

    k_idx = torch_mod.arange(in_features, device=x_t.device, dtype=torch_mod.int64)
    group_idx = k_idx // group_size
    w_words = w_t.to(torch_mod.int64) & 0xFFFFFFFF
    w_shifts = (k_idx % 8) * 4
    q_vals = ((w_words[:, k_idx // 8] >> w_shifts) & 0xF).to(torch_mod.float32)

    if z_t is None:
        z_vals = 8.0
    else:
        z_words = z_t.to(torch_mod.int64) & 0xFFFFFFFF
        z_shifts = (group_idx % 8) * 4
        z_vals = ((z_words[:, group_idx // 8] >> z_shifts) & 0xF).to(torch_mod.float32)

    scales_expanded = s_t.to(torch_mod.float32)[:, group_idx]
    weights = (q_vals - z_vals) * scales_expanded
    y_fp32 = torch_mod.matmul(weights, x_t.to(torch_mod.float32))
    return y_fp32.to(out_dtype), out_features, in_features, num_groups


def _awq_gemv_reference_numpy(
    x: Any,
    w_packed_int4: Any,
    awq_scales: Any,
    awq_zeros_packed: Any | None,
    group_size: int,
    np_mod: Any,
) -> tuple[Any, int, int, int]:
    x_arr = np_mod.asarray(x)
    if x_arr.ndim != 1:
        raise ValueError(f"x must be a 1D vector, got shape {x_arr.shape}")
    in_features = int(x_arr.shape[0])
    out_dtype = x_arr.dtype if np_mod.issubdtype(x_arr.dtype, np_mod.floating) else np_mod.float32

    w_u32 = _to_uint32_np(w_packed_int4, np_mod, "w_packed_int4")
    s_arr = np_mod.asarray(awq_scales)
    if s_arr.ndim != 2:
        raise ValueError(f"awq_scales must be a 2D array, got shape {s_arr.shape}")

    z_u32 = None
    z_shape: tuple[int, int] | None = None
    if awq_zeros_packed is not None:
        z_u32 = _to_uint32_np(awq_zeros_packed, np_mod, "awq_zeros_packed")
        z_shape = (int(z_u32.shape[0]), int(z_u32.shape[1]))

    out_features, num_groups = _validate_awq_shapes(
        in_features,
        (int(w_u32.shape[0]), int(w_u32.shape[1])),
        (int(s_arr.shape[0]), int(s_arr.shape[1])),
        z_shape,
        group_size,
    )

    k_idx = np_mod.arange(in_features, dtype=np_mod.int64)
    group_idx = k_idx // group_size
    w_shifts = ((k_idx % 8) * 4).astype(np_mod.uint32)
    q_vals = ((w_u32[:, k_idx // 8] >> w_shifts) & np_mod.uint32(0xF)).astype(np_mod.float32)

    if z_u32 is None:
        z_vals = np_mod.float32(8.0)
    else:
        z_shifts = ((group_idx % 8) * 4).astype(np_mod.uint32)
        z_vals = ((z_u32[:, group_idx // 8] >> z_shifts) & np_mod.uint32(0xF)).astype(np_mod.float32)

    scales_expanded = s_arr.astype(np_mod.float32, copy=False)[:, group_idx]
    weights = (q_vals - z_vals) * scales_expanded
    y_fp32 = np_mod.matmul(weights, x_arr.astype(np_mod.float32, copy=False))
    return y_fp32.astype(out_dtype), out_features, in_features, num_groups


def _awq_gemv_reference_python(
    x: Any,
    w_packed_int4: Any,
    awq_scales: Any,
    awq_zeros_packed: Any | None,
    group_size: int,
) -> tuple[list[float], int, int, int]:
    x_list = _flatten_1d_float_sequence(x, "x")
    w_rows, w_r, w_c = _as_2d_sequence(w_packed_int4, "w_packed_int4", require_int=True)
    s_rows, s_r, s_c = _as_2d_sequence(awq_scales, "awq_scales", require_int=False)

    z_rows: list[list[int]] | None = None
    z_shape: tuple[int, int] | None = None
    if awq_zeros_packed is not None:
        z_rows, z_r, z_c = _as_2d_sequence(awq_zeros_packed, "awq_zeros_packed", require_int=True)
        z_shape = (z_r, z_c)

    in_features = len(x_list)
    out_features, num_groups = _validate_awq_shapes(
        in_features,
        (w_r, w_c),
        (s_r, s_c),
        z_shape,
        group_size,
    )

    y: list[float] = [0.0] * out_features
    for row in range(out_features):
        acc = 0.0
        w_row = w_rows[row]
        s_row = s_rows[row]
        z_row = z_rows[row] if z_rows is not None else None
        for word_idx, word in enumerate(w_row):
            base_k = word_idx * 8
            for lane in range(8):
                k = base_k + lane
                g = k // group_size
                q = (word >> (lane * 4)) & 0xF
                if z_row is None:
                    z = 8.0
                else:
                    z = float((z_row[g // 8] >> ((g % 8) * 4)) & 0xF)
                acc += (float(q) - z) * s_row[g] * x_list[k]
        y[row] = acc
    return y, out_features, in_features, num_groups


def _awq_gemv_reference(
    x: Any,
    w_packed_int4: Any,
    awq_scales: Any,
    awq_zeros_packed: Any | None,
    group_size: int,
    torch_mod: Any | None,
    np_mod: Any | None,
) -> tuple[Any, int, int, int]:
    if _is_torch_tensor(x, torch_mod):
        return _awq_gemv_reference_torch(
            x, w_packed_int4, awq_scales, awq_zeros_packed, group_size, torch_mod
        )
    if _is_numpy_array(x, np_mod):
        return _awq_gemv_reference_numpy(
            x, w_packed_int4, awq_scales, awq_zeros_packed, group_size, np_mod
        )
    return _awq_gemv_reference_python(x, w_packed_int4, awq_scales, awq_zeros_packed, group_size)


def _is_valid_packed_cuda_tensor(t: Any, torch_mod: Any, device: Any) -> bool:
    packed_dtypes = [torch_mod.int32]
    uint32_dtype = getattr(torch_mod, "uint32", None)
    if uint32_dtype is not None:
        packed_dtypes.append(uint32_dtype)
    return (
        _is_torch_tensor(t, torch_mod)
        and t.is_cuda
        and t.device == device
        and t.ndim == 2
        and t.dtype in tuple(packed_dtypes)
        and t.is_contiguous()
    )


def _awq_gemv_cuda(
    x: Any,
    w_packed_int4: Any,
    awq_scales: Any,
    awq_zeros_packed: Any | None,
    group_size: int,
    library_path: str,
    torch_mod: Any,
) -> dict[str, Any]:
    in_features = int(x.shape[0])
    z_shape = (
        (int(awq_zeros_packed.shape[0]), int(awq_zeros_packed.shape[1]))
        if awq_zeros_packed is not None
        else None
    )
    out_features, num_groups = _validate_awq_shapes(
        in_features,
        (int(w_packed_int4.shape[0]), int(w_packed_int4.shape[1])),
        (int(awq_scales.shape[0]), int(awq_scales.shape[1])),
        z_shape,
        group_size,
    )

    lib = _load_cuda_library(library_path)
    gemv_fn = _bind_awq_symbol(lib)

    y = torch_mod.empty((out_features,), dtype=torch_mod.float16, device=x.device)
    z_ptr = (
        ctypes.c_void_p(awq_zeros_packed.data_ptr())
        if awq_zeros_packed is not None
        else ctypes.c_void_p(0)
    )
    stream_obj = torch_mod.cuda.current_stream(device=x.device)
    stream_ptr = ctypes.c_void_p(stream_obj.cuda_stream)
    start_event = torch_mod.cuda.Event(enable_timing=True)
    end_event = torch_mod.cuda.Event(enable_timing=True)

    start_event.record(stream_obj)
    rc = int(
        gemv_fn(
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(w_packed_int4.data_ptr()),
            ctypes.c_void_p(awq_scales.data_ptr()),
            z_ptr,
            ctypes.c_void_p(y.data_ptr()),
            out_features,
            in_features,
            group_size,
            stream_ptr,
        )
    )
    if rc != 0:
        raise RuntimeError(f"morph_awq_gemv_f16 failed with CUDA error code {rc}")
    end_event.record(stream_obj)
    end_event.synchronize()

    elapsed_ms = float(start_event.elapsed_time(end_event))
    bytes_x = in_features * 2
    bytes_w = out_features * (in_features // 8) * 4
    bytes_scales = out_features * num_groups * 2
    bytes_zeros = (out_features * ((num_groups + 7) // 8) * 4) if awq_zeros_packed is not None else 0
    bytes_y = out_features * 2
    total_bytes = bytes_x + bytes_w + bytes_scales + bytes_zeros + bytes_y
    effective_bandwidth_gbps = (total_bytes / (elapsed_ms * 1e6)) if elapsed_ms > 0.0 else None

    return {
        "status": "ok",
        "backend": "experimental_cuda",
        "used_cuda_kernel": True,
        "y": y,
        "out_features": out_features,
        "in_features": in_features,
        "group_size": group_size,
        "num_groups": num_groups,
        "used_default_zero_point": awq_zeros_packed is None,
        "elapsed_ms": elapsed_ms,
        "effective_bandwidth_gbps": effective_bandwidth_gbps,
        "warnings": [],
        "message": f"Executed morph_awq_gemv_f16 from {library_path}.",
    }


def awq_gemv_int4(
    x: Any,
    w_packed_int4: Any,
    awq_scales: Any,
    *,
    awq_zeros_packed: Any = None,
    group_size: int = 128,
    enabled: bool | None = None,
) -> dict[str, Any]:
    """Compute batch-1 INT4 packed weight GEMV with per-group AWQ scales and zero-points.

    Strictly gated behind ``MORPH_EXPERIMENTAL_CUDA=1`` (or ``enabled=True``).
    When disabled or when CUDA/compiled kernels/contiguous CUDA tensors are
    unavailable, emits a ``RuntimeWarning`` and executes the exact reference math
    labeled ``backend="fallback_reference"`` with ``elapsed_ms=None``.
    """
    gsize = _validate_group_size(group_size)
    info = experimental_cuda_status(enabled=enabled)
    torch_mod = _optional_import_torch()
    np_mod = _optional_import_numpy()

    if info["status"] == "ready" and info["compiled_library"] is not None:
        lib_path = str(info["compiled_library"])
        if torch_mod is None or not torch_mod.cuda.is_available():
            fallback_status = "cuda_unavailable"
            msg = (
                "Experimental CUDA library is present, but PyTorch CUDA runtime is unavailable; "
                "falling back to reference AWQ INT4 GEMV implementation."
            )
        else:
            x_ok = (
                _is_torch_tensor(x, torch_mod)
                and x.is_cuda
                and x.ndim == 1
                and x.dtype == torch_mod.float16
                and x.is_contiguous()
            )
            w_ok = x_ok and _is_valid_packed_cuda_tensor(w_packed_int4, torch_mod, x.device)
            s_ok = (
                x_ok
                and _is_torch_tensor(awq_scales, torch_mod)
                and awq_scales.is_cuda
                and awq_scales.device == x.device
                and awq_scales.ndim == 2
                and awq_scales.dtype == torch_mod.float16
                and awq_scales.is_contiguous()
            )
            z_ok = x_ok and (
                awq_zeros_packed is None
                or _is_valid_packed_cuda_tensor(awq_zeros_packed, torch_mod, x.device)
            )
            if not (x_ok and w_ok and s_ok and z_ok):
                fallback_status = "unsupported_input"
                msg = (
                    "morph_awq_gemv_f16 requires contiguous CUDA tensors on the same device "
                    "(fp16 x, uint32/int32 w_packed_int4, fp16 awq_scales, optional uint32/int32 "
                    "awq_zeros_packed); falling back to reference AWQ INT4 GEMV implementation."
                )
            else:
                try:
                    return _awq_gemv_cuda(
                        x,
                        w_packed_int4,
                        awq_scales,
                        awq_zeros_packed,
                        gsize,
                        lib_path,
                        torch_mod,
                    )
                except (OSError, AttributeError) as exc:
                    fallback_status = "not_compiled"
                    msg = (
                        f"Failed to load experimental CUDA symbols from {lib_path} ({exc}); "
                        "falling back to reference AWQ INT4 GEMV implementation."
                    )
    else:
        fallback_status = str(info["status"])
        msg = f"{info['message']} Falling back to reference AWQ INT4 GEMV implementation."

    warnings.warn(msg, RuntimeWarning, stacklevel=2)
    y, out_features, in_features, num_groups = _awq_gemv_reference(
        x, w_packed_int4, awq_scales, awq_zeros_packed, gsize, torch_mod, np_mod
    )
    return {
        "status": fallback_status,
        "backend": "fallback_reference",
        "used_cuda_kernel": False,
        "y": y,
        "out_features": out_features,
        "in_features": in_features,
        "group_size": gsize,
        "num_groups": num_groups,
        "used_default_zero_point": awq_zeros_packed is None,
        "elapsed_ms": None,
        "effective_bandwidth_gbps": None,
        "warnings": [msg],
        "message": msg,
    }
