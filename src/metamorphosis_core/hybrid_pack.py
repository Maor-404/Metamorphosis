"""Hybrid quantization metadata packer and reproducible command generator.

Generates honest, inspectable calibration sidecars (``awq_scales.meta.json``)
and reproducible CLI quantization recipes for ``hybrid-awq-gguf``, ``exl3``,
and ``mxfp4`` presets without faking quantization or model conversion results.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any

SUPPORTED_PRESETS: tuple[str, ...] = ("hybrid-awq-gguf", "exl3", "mxfp4")
SCHEMA_VERSION: str = "1.0"
SIDECAR_FILENAME: str = "awq_scales.meta.json"
PROTECTED_LAYERS: tuple[str, ...] = (
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_o",
    "lm_head",
    "embed_tokens",
)
_GGUF_PROTECT_PATTERNS: tuple[str, ...] = (
    r"token_embd\.weight=Q6_K",
    r"output\.weight=Q6_K",
    r"attn_(q|k|v|output)\.weight=Q6_K",
)
_SUBPROCESS_TIMEOUT_SEC: float = 3600.0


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


def _safe_model_slug(model_or_repo: str) -> str:
    """Convert a Hugging Face repo ID or file path into a safe filename slug."""
    cleaned = model_or_repo.strip().rstrip("/\\")
    if "/" in cleaned or "\\" in cleaned:
        parts = [part for part in re.split(r"[/\\]+", cleaned) if part]
        if len(parts) >= 2 and not Path(cleaned).exists():
            cleaned = f"{parts[-2]}-{parts[-1]}"
        elif parts:
            cleaned = parts[-1]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", cleaned).strip(".-_")
    return slug or "model"


def _derive_exl3_bpw(target_vram_gb: float) -> float:
    """Choose a standard EXL3 bits-per-weight target from available VRAM."""
    if target_vram_gb <= 6.0:
        return 2.5
    if target_vram_gb <= 8.0:
        return 3.0
    if target_vram_gb <= 12.0:
        return 3.5
    if target_vram_gb <= 16.0:
        return 4.0
    if target_vram_gb <= 24.0:
        return 4.5
    return 5.0


def _build_base_calibration_recipe() -> dict[str, Any]:
    """Return the shared AWQ-style activation-scale grouping configuration."""
    return {
        "group_size": 128,
        "zero_point": False,
        "salient_channel_pct": 1.0,
        "protect_layers": list(PROTECTED_LAYERS),
        "scale_dtype": "fp16",
        "clip_ratio": 0.99,
        "calibration_samples": 128,
        "calibration_seq_len": 2048,
    }


def _build_preset_plan(
    model_or_repo: str,
    preset: str,
    target_vram_gb: float,
    out_dir: Path,
    supports_native_fp4: bool,
) -> dict[str, Any]:
    """Construct quant labels, calibration metadata, CLI command, and warnings."""
    slug = _safe_model_slug(model_or_repo)
    calibration_recipe = _build_base_calibration_recipe()
    warnings: list[str] = []
    extra_meta: dict[str, Any] = {}

    if preset == "hybrid-awq-gguf":
        attention_weight_quant = "Q6_K"
        routed_expert_quant = "IQ3_XXS"
        kv_cache_quant = "q8_0" if target_vram_gb >= 12.0 else "q4_0"
        input_gguf = str(out_dir / f"{slug}-f16.gguf")
        output_gguf = str(out_dir / f"{slug}-hybrid-iq3xxs-q6k.gguf")
        calibration_recipe["method"] = "awq-salient-protect-gguf"
        calibration_recipe["base_quant"] = routed_expert_quant
        calibration_recipe["protected_quant"] = attention_weight_quant
        cmd: list[str] = ["llama-quantize", "--allow-requantize"]
        for pattern in _GGUF_PROTECT_PATTERNS:
            cmd.extend(["--tensor-type", pattern])
        cmd.extend([input_gguf, output_gguf, routed_expert_quant])
        required_binary = "llama-quantize"
        binary_path = shutil.which(required_binary)
        binary_found = binary_path is not None
        extra_meta["expected_input_path"] = input_gguf
        extra_meta["expected_output_path"] = output_gguf

    elif preset == "exl3":
        bpw = _derive_exl3_bpw(target_vram_gb)
        attention_weight_quant = "EXL3-6bpw"
        routed_expert_quant = f"EXL3-{bpw:.1f}bpw"
        kv_cache_quant = "q8_0" if target_vram_gb >= 12.0 else "q4_0"
        output_model_dir = str(out_dir / f"{slug}-exl3-{bpw:.1f}bpw")
        work_dir = str(out_dir / f"{slug}-exl3-work")
        calibration_recipe["method"] = "qtip-trellis-ldlq"
        calibration_recipe["bits_per_weight"] = bpw
        calibration_recipe["head_bits"] = 6
        exl3_cli = shutil.which("exl3-convert")
        if exl3_cli is not None:
            required_binary = "exl3-convert"
            binary_path = exl3_cli
            binary_found = True
            cmd = [
                "exl3-convert",
                "-i",
                model_or_repo,
                "-o",
                output_model_dir,
                "-w",
                work_dir,
                "--bpw",
                f"{bpw:.1f}",
                "-hb",
                "6",
            ]
        elif importlib.util.find_spec("exllamav3") is not None:
            required_binary = Path(sys.executable).name or "python3"
            binary_path = sys.executable
            binary_found = True
            cmd = [
                sys.executable,
                "-m",
                "exllamav3.convert",
                "-i",
                model_or_repo,
                "-o",
                output_model_dir,
                "-w",
                work_dir,
                "--bpw",
                f"{bpw:.1f}",
                "-hb",
                "6",
            ]
        else:
            required_binary = "exl3-convert"
            binary_path = None
            binary_found = False
            cmd = [
                "exl3-convert",
                "-i",
                model_or_repo,
                "-o",
                output_model_dir,
                "-w",
                work_dir,
                "--bpw",
                f"{bpw:.1f}",
                "-hb",
                "6",
            ]
        extra_meta["expected_output_path"] = output_model_dir
        extra_meta["bits_per_weight"] = bpw

    else:  # preset == "mxfp4"
        attention_weight_quant = "BF16" if supports_native_fp4 else "Q6_K"
        routed_expert_quant = "MXFP4"
        kv_cache_quant = "fp8" if supports_native_fp4 else ("q8_0" if target_vram_gb >= 12.0 else "q4_0")
        input_gguf = str(out_dir / f"{slug}-f16.gguf")
        output_gguf = str(out_dir / f"{slug}-mxfp4.gguf")
        modelopt_output = str(out_dir / f"{slug}-mxfp4-modelopt")
        calibration_recipe["method"] = "mxfp4-e2m1-ue8m0-block32"
        calibration_recipe["block_size"] = 32
        calibration_recipe["native_fp4_accelerated"] = supports_native_fp4
        cmd = ["llama-quantize", "--allow-requantize"]
        for pattern in _GGUF_PROTECT_PATTERNS:
            cmd.extend(["--tensor-type", pattern])
        cmd.extend([input_gguf, output_gguf, "MXFP4"])
        required_binary = "llama-quantize"
        binary_path = shutil.which(required_binary)
        binary_found = binary_path is not None
        alt_modelopt_cmd = [
            "modelopt",
            "quantize",
            "--model",
            model_or_repo,
            "--qformat",
            "mxfp4",
            "--output-dir",
            modelopt_output,
        ]
        extra_meta["expected_input_path"] = input_gguf
        extra_meta["expected_output_path"] = output_gguf
        extra_meta["alternative_modelopt_command"] = alt_modelopt_cmd
        extra_meta["alternative_modelopt_command_shell"] = shlex.join(alt_modelopt_cmd)
        if not supports_native_fp4:
            warnings.append(
                "Host GPU does not report native FP4 support (CUDA compute capability >= 10.0 / Blackwell required). "
                "MXFP4 weights will require software dequantization or fallback; consider 'hybrid-awq-gguf' or 'exl3' on pre-Blackwell GPUs."
            )

    return {
        "attention_weight_quant": attention_weight_quant,
        "routed_expert_quant": routed_expert_quant,
        "kv_cache_quant": kv_cache_quant,
        "calibration_recipe": calibration_recipe,
        "recommended_command": cmd,
        "recommended_command_shell": shlex.join(cmd),
        "required_binary": required_binary,
        "binary_found": binary_found,
        "binary_path": binary_path,
        "warnings": warnings,
        "extra_meta": extra_meta,
    }


def pack_hybrid(
    model_or_repo: str,
    *,
    preset: str = "hybrid-awq-gguf",
    target_vram_gb: float = 8.0,
    output_dir: str | Path = ".",
    execute: bool = False,
    hw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write an activation-scale sidecar and optional quantization command recipe.

    Args:
        model_or_repo: Local model path or Hugging Face repository identifier.
        preset: Quantization recipe preset (``hybrid-awq-gguf``, ``exl3``, or ``mxfp4``).
        target_vram_gb: Target GPU VRAM budget in GiB (must be finite and > 0).
        output_dir: Destination directory for ``awq_scales.meta.json`` and artifacts.
        execute: If True, execute the recipe command only when ``required_binary`` is installed.
        hw: Optional pre-probed hardware profile dict; probed lazily if omitted.

    Returns:
        Dictionary matching the written ``awq_scales.meta.json`` sidecar metadata,
        plus honest execution outcome fields.
    """
    if not isinstance(model_or_repo, str) or not model_or_repo.strip():
        raise ValueError("model_or_repo must be a non-empty string")
    if not isinstance(preset, str) or preset not in SUPPORTED_PRESETS:
        raise ValueError(
            f"unsupported preset {preset!r}: expected one of {SUPPORTED_PRESETS}"
        )
    if (
        isinstance(target_vram_gb, bool)
        or not isinstance(target_vram_gb, (int, float))
        or not math.isfinite(float(target_vram_gb))
        or float(target_vram_gb) <= 0.0
    ):
        raise ValueError("target_vram_gb must be a finite number > 0")

    vram_gb = float(target_vram_gb)
    hw_profile = hw if hw is not None else _probe_hardware()
    if not isinstance(hw_profile, dict):
        raise ValueError("hw must be a dict matching the hardware probe schema")
    supports_native_fp4 = bool(hw_profile.get("supports_native_fp4", False))

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = out_dir / SIDECAR_FILENAME

    plan = _build_preset_plan(
        model_or_repo=model_or_repo.strip(),
        preset=preset,
        target_vram_gb=vram_gb,
        out_dir=out_dir,
        supports_native_fp4=supports_native_fp4,
    )
    warnings: list[str] = list(plan["warnings"])
    cmd: list[str] = plan["recommended_command"]
    binary_found: bool = plan["binary_found"]
    binary_path: str | None = plan["binary_path"]
    required_binary: str = plan["required_binary"]

    returncode: int | None = None
    stdout = ""
    stderr = ""

    if not execute:
        status = "recipe_written"
    elif not binary_found or binary_path is None:
        status = "binary_unavailable"
        warnings.append(
            f"Required binary '{required_binary}' was not found on PATH; "
            "sidecar recipe written without executing quantization."
        )
    else:
        exec_argv = [binary_path, *cmd[1:]]
        try:
            proc = subprocess.run(
                exec_argv,
                shell=False,
                capture_output=True,
                text=True,
                timeout=_SUBPROCESS_TIMEOUT_SEC,
                check=False,
            )
            returncode = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
            status = "executed" if proc.returncode == 0 else "execution_failed"
            if proc.returncode != 0:
                warnings.append(
                    f"Command '{required_binary}' exited with non-zero status {proc.returncode}."
                )
        except (OSError, subprocess.SubprocessError) as exc:
            returncode = -1
            stderr = str(exc)
            status = "execution_failed"
            warnings.append(f"Failed to execute '{required_binary}': {exc}")

    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_or_repo": model_or_repo.strip(),
        "preset": preset,
        "target_vram_gb": vram_gb,
        "supports_native_fp4": supports_native_fp4,
        "attention_weight_quant": plan["attention_weight_quant"],
        "routed_expert_quant": plan["routed_expert_quant"],
        "kv_cache_quant": plan["kv_cache_quant"],
        "calibration_recipe": plan["calibration_recipe"],
        "recommended_command": cmd,
        "recommended_command_shell": plan["recommended_command_shell"],
        "required_binary": required_binary,
        "binary_found": binary_found,
        "binary_path": binary_path,
        "status": status,
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "output_dir": str(out_dir),
        "sidecar_path": str(sidecar_path),
        "warnings": warnings,
    }
    metadata.update(plan["extra_meta"])

    sidecar_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return metadata


__all__ = [
    "PROTECTED_LAYERS",
    "SCHEMA_VERSION",
    "SIDECAR_FILENAME",
    "SUPPORTED_PRESETS",
    "pack_hybrid",
]
