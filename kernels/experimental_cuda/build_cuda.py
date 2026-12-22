#!/usr/bin/env python3
"""Standalone build script for experimental Metamorphosis CUDA kernels.

Compiles morph_kv_quant.cu and morph_awq_gemv.cu into
kernels/experimental_cuda/build/libmorph_experimental_cuda.so when nvcc is
available. Exits with status 0 and a structured ``cuda_unavailable`` JSON
report on CPU-only hosts without nvcc.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

SUPPORTED_ARCHS: tuple[str, ...] = ("sm_80", "sm_86", "sm_89", "sm_120")
KERNEL_SOURCES: tuple[str, ...] = ("morph_kv_quant.cu", "morph_awq_gemv.cu")
LIBRARY_NAME = "libmorph_experimental_cuda.so"

_MIN_CUDA_FOR_ARCH: dict[str, tuple[int, int]] = {
    "sm_80": (11, 0),
    "sm_86": (11, 1),
    "sm_89": (11, 8),
    "sm_120": (12, 8),
}
_PROBE_TIMEOUT_SEC = 5.0
_COMPILE_TIMEOUT_SEC = 300.0
_NVCC_RELEASE_RE = re.compile(r"release\s+(\d+)\.(\d+)")
_COMPUTE_CAP_RE = re.compile(r"^(\d+)\.(\d+)$")


def _arch_to_tuple(arch: str) -> tuple[int, int]:
    """Convert an ``sm_<major><minor>`` identifier to ``(major, minor)``."""
    code = arch.removeprefix("sm_")
    if len(code) < 2 or not code.isdigit():
        return (0, 0)
    return (int(code[:-1]), int(code[-1]))


def _arch_code(arch: str) -> str:
    """Strip the ``sm_`` prefix from an architecture string."""
    return arch.removeprefix("sm_")


def _detect_nvcc_version(nvcc_path: str) -> tuple[int, int] | None:
    """Parse ``(major, minor)`` CUDA toolkit version from ``nvcc --version``."""
    try:
        proc = subprocess.run(
            [nvcc_path, "--version"],
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    match = _NVCC_RELEASE_RE.search(proc.stdout)
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)))


def _detect_gpu_archs() -> tuple[bool, list[str]]:
    """Query GPU compute capabilities via ``nvidia-smi``.

    Returns ``(cuda_available, unique_sm_archs)``.
    """
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False, []
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False, []

    if proc.returncode != 0:
        return False, []

    archs: list[str] = []
    seen: set[str] = set()
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _COMPUTE_CAP_RE.match(line)
        if match is None:
            continue
        arch = f"sm_{match.group(1)}{match.group(2)}"
        if arch not in seen:
            seen.add(arch)
            archs.append(arch)

    return bool(archs), archs


def _compatible_supported_archs(nvcc_version: tuple[int, int] | None) -> list[str]:
    """Return ``SUPPORTED_ARCHS`` entries supported by the detected ``nvcc``."""
    if nvcc_version is None:
        return list(SUPPORTED_ARCHS)
    return [
        arch
        for arch in SUPPORTED_ARCHS
        if nvcc_version >= _MIN_CUDA_FOR_ARCH.get(arch, (0, 0))
    ]


def select_gencode_flags(
    detected_archs: list[str],
    nvcc_version: tuple[int, int] | None = None,
) -> tuple[list[str], bool]:
    """Select ``-gencode`` flags and whether PTX fallback was required.

    Uses exact SASS + embedded PTX for supported architectures, and falls back
    to forward-compatible PTX (``compute_<base>,code=compute_<base>``) when the
    detected architecture is outside ``SUPPORTED_ARCHS`` or newer than the
    installed ``nvcc``, or when no GPU is visible at compile time.
    """
    usable_supported = _compatible_supported_archs(nvcc_version)
    if not usable_supported:
        return [], False

    flags: list[str] = []
    if not detected_archs:
        for arch in usable_supported:
            code = _arch_code(arch)
            flags.extend(["-gencode", f"arch=compute_{code},code=sm_{code}"])
        highest = max(usable_supported, key=_arch_to_tuple)
        highest_code = _arch_code(highest)
        flags.extend(["-gencode", f"arch=compute_{highest_code},code=compute_{highest_code}"])
        return flags, True

    matched_supported = [arch for arch in detected_archs if arch in usable_supported]
    if len(matched_supported) == len(detected_archs):
        for arch in matched_supported:
            code = _arch_code(arch)
            flags.extend(["-gencode", f"arch=compute_{code},code=sm_{code}"])
        highest = max(matched_supported, key=_arch_to_tuple)
        highest_code = _arch_code(highest)
        flags.extend(["-gencode", f"arch=compute_{highest_code},code=compute_{highest_code}"])
        return flags, False

    emitted_sass: set[str] = set()
    emitted_ptx: set[str] = set()
    for arch in matched_supported:
        code = _arch_code(arch)
        if code not in emitted_sass:
            emitted_sass.add(code)
            flags.extend(["-gencode", f"arch=compute_{code},code=sm_{code}"])

    ptx_fallback = False
    for arch in detected_archs:
        if arch in usable_supported:
            continue
        ptx_fallback = True
        target_tuple = _arch_to_tuple(arch)
        lower_or_equal = [
            cand for cand in usable_supported if _arch_to_tuple(cand) <= target_tuple
        ]
        if lower_or_equal:
            base = max(lower_or_equal, key=_arch_to_tuple)
        elif target_tuple < _arch_to_tuple(usable_supported[0]):
            base = arch
        else:
            base = usable_supported[0]
        base_code = _arch_code(base)
        if base_code not in emitted_ptx:
            emitted_ptx.add(base_code)
            flags.extend(["-gencode", f"arch=compute_{base_code},code=compute_{base_code}"])

    if matched_supported:
        highest = max(matched_supported, key=_arch_to_tuple)
        highest_code = _arch_code(highest)
        if highest_code not in emitted_ptx:
            emitted_ptx.add(highest_code)
            flags.extend(["-gencode", f"arch=compute_{highest_code},code=compute_{highest_code}"])

    return flags, ptx_fallback


def _base_result(
    *,
    status: str,
    nvcc_path: str | None,
    cuda_available: bool,
    detected_arch: str | None,
    selected_gencode: list[str],
    compiled_library: str | None,
    ptx_fallback: bool,
    message: str,
) -> dict[str, Any]:
    """Construct the JSON status payload returned by ``build_experimental_cuda``."""
    return {
        "status": status,
        "nvcc_available": nvcc_path is not None,
        "nvcc_path": nvcc_path,
        "cuda_available": cuda_available,
        "detected_arch": detected_arch,
        "selected_gencode": selected_gencode,
        "compiled_library": compiled_library,
        "ptx_fallback": ptx_fallback,
        "message": message,
    }


def build_experimental_cuda(kernel_dir: Path | None = None) -> tuple[dict[str, Any], int]:
    """Build experimental CUDA kernels if ``nvcc`` is available.

    Returns ``(result_dict, exit_code)``.
    """
    base_dir = Path(__file__).resolve().parent if kernel_dir is None else kernel_dir.resolve()
    nvcc_path = shutil.which("nvcc")
    cuda_available, detected_archs = _detect_gpu_archs()
    detected_arch = detected_archs[0] if detected_archs else None

    if nvcc_path is None:
        return (
            _base_result(
                status="cuda_unavailable",
                nvcc_path=None,
                cuda_available=cuda_available,
                detected_arch=detected_arch,
                selected_gencode=[],
                compiled_library=None,
                ptx_fallback=False,
                message=(
                    "nvcc not found on PATH; skipping experimental CUDA kernel build "
                    "(CPU-only / fallback mode)."
                ),
            ),
            0,
        )

    source_paths = [base_dir / name for name in KERNEL_SOURCES]
    missing_sources = [str(path) for path in source_paths if not path.is_file()]
    if missing_sources:
        return (
            _base_result(
                status="build_failed",
                nvcc_path=nvcc_path,
                cuda_available=cuda_available,
                detected_arch=detected_arch,
                selected_gencode=[],
                compiled_library=None,
                ptx_fallback=False,
                message=f"Missing CUDA kernel source file(s): {', '.join(missing_sources)}",
            ),
            1,
        )

    nvcc_version = _detect_nvcc_version(nvcc_path)
    gencode_flags, ptx_fallback = select_gencode_flags(detected_archs, nvcc_version)
    if not gencode_flags:
        return (
            _base_result(
                status="build_failed",
                nvcc_path=nvcc_path,
                cuda_available=cuda_available,
                detected_arch=detected_arch,
                selected_gencode=[],
                compiled_library=None,
                ptx_fallback=False,
                message=(
                    f"Installed nvcc ({nvcc_version}) does not support any target in "
                    f"{', '.join(SUPPORTED_ARCHS)}."
                ),
            ),
            1,
        )

    build_dir = base_dir / "build"
    output_lib = build_dir / LIBRARY_NAME
    try:
        build_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return (
            _base_result(
                status="build_failed",
                nvcc_path=nvcc_path,
                cuda_available=cuda_available,
                detected_arch=detected_arch,
                selected_gencode=gencode_flags,
                compiled_library=None,
                ptx_fallback=ptx_fallback,
                message=f"Failed to create build directory {build_dir}: {exc}",
            ),
            1,
        )

    cmd = [
        nvcc_path,
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-O3",
        "--use_fast_math",
        *gencode_flags,
        "-o",
        str(output_lib),
        *[str(path) for path in source_paths],
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=_COMPILE_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (
            _base_result(
                status="build_failed",
                nvcc_path=nvcc_path,
                cuda_available=cuda_available,
                detected_arch=detected_arch,
                selected_gencode=gencode_flags,
                compiled_library=None,
                ptx_fallback=ptx_fallback,
                message=f"Failed to invoke nvcc: {exc}",
            ),
            1,
        )

    if proc.returncode != 0 or not output_lib.is_file():
        stderr = (proc.stderr or proc.stdout or "").strip()
        detail = stderr if stderr else f"nvcc exited with code {proc.returncode}"
        return (
            _base_result(
                status="build_failed",
                nvcc_path=nvcc_path,
                cuda_available=cuda_available,
                detected_arch=detected_arch,
                selected_gencode=gencode_flags,
                compiled_library=None,
                ptx_fallback=ptx_fallback,
                message=f"Experimental CUDA kernel build failed: {detail}",
            ),
            proc.returncode if proc.returncode != 0 else 1,
        )

    return (
        _base_result(
            status="ok",
            nvcc_path=nvcc_path,
            cuda_available=cuda_available,
            detected_arch=detected_arch,
            selected_gencode=gencode_flags,
            compiled_library=str(output_lib),
            ptx_fallback=ptx_fallback,
            message=f"Built experimental CUDA kernels at {output_lib}.",
        ),
        0,
    )


def main() -> int:
    """CLI entrypoint printing build status as JSON."""
    result, exit_code = build_experimental_cuda()
    print(json.dumps(result, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
