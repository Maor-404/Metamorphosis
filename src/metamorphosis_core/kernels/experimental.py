"""Opt-in detector for experimental CUDA kernels."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

ENV_VAR = "MORPH_EXPERIMENTAL_CUDA"
LIBRARY_NAME = "libmorph_experimental_cuda.so"
KERNEL_SOURCES: tuple[str, ...] = ("morph_kv_quant.cu", "morph_awq_gemv.cu")
_NVIDIA_SMI_TIMEOUT_SEC = 5.0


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
