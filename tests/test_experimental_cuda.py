"""Tests for experimental CUDA kernel gating, reference math, build script, and GPU parity."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest
from typer.testing import CliRunner

from metamorphosis_core.cli import app as cli_app
from metamorphosis_core.kernels import (
    awq_gemv_int4,
    experimental_cuda_status,
    kv_quantize_q8,
)


def _optional_numpy() -> Any | None:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        return None
    return np


def _has_cuda_and_torch() -> bool:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _pack_nibbles(values: list[int]) -> list[int]:
    """Pack unsigned 4-bit integers (0..15) into row-major uint32 words."""
    num_words = (len(values) + 7) // 8
    words = [0] * num_words
    for idx, val in enumerate(values):
        assert 0 <= val <= 15
        words[idx // 8] |= val << ((idx % 8) * 4)
    return words


def test_experimental_cuda_status_gating_and_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MORPH_EXPERIMENTAL_CUDA", raising=False)
    expected_keys = {
        "enabled",
        "env_var",
        "nvcc_available",
        "nvcc_path",
        "cuda_available",
        "compiled_library",
        "status",
        "message",
        "kernels",
    }

    disabled = experimental_cuda_status()
    assert expected_keys.issubset(disabled.keys())
    assert disabled["enabled"] is False
    assert disabled["env_var"] == "MORPH_EXPERIMENTAL_CUDA"
    assert disabled["status"] == "disabled"
    assert disabled["kernels"] == ["morph_kv_quant.cu", "morph_awq_gemv.cu"]

    enabled_kw = experimental_cuda_status(enabled=True)
    assert enabled_kw["enabled"] is True
    assert enabled_kw["status"] in {"cuda_unavailable", "not_compiled", "ready"}
    if not enabled_kw["cuda_available"]:
        assert enabled_kw["status"] == "cuda_unavailable"

    monkeypatch.setenv("MORPH_EXPERIMENTAL_CUDA", "1")
    enabled_env = experimental_cuda_status()
    assert enabled_env["enabled"] is True
    assert enabled_env["status"] == enabled_kw["status"]

    forced_off = experimental_cuda_status(enabled=False)
    assert forced_off["enabled"] is False
    assert forced_off["status"] == "disabled"


def test_kv_quantize_q8_gating_and_numerical_accuracy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MORPH_EXPERIMENTAL_CUDA", raising=False)

    # 3 groups with group_size=32: normal group, all-zero group, and 10-element tail group.
    group0 = [float((i - 16) * 0.25) for i in range(32)]
    group1 = [0.0] * 32
    group2 = [float((-1) ** i * (i + 1) * 0.1) for i in range(10)]
    values = group0 + group1 + group2

    with pytest.warns(RuntimeWarning, match="disabled"):
        res_disabled = kv_quantize_q8(values, group_size=32)

    assert res_disabled["status"] == "disabled"
    assert res_disabled["backend"] == "fallback_reference"
    assert res_disabled["used_cuda_kernel"] is False
    assert res_disabled["elapsed_ms"] is None
    assert res_disabled["effective_bandwidth_gbps"] is None
    assert len(res_disabled["warnings"]) == 1
    assert res_disabled["num_elements"] == len(values)
    assert res_disabled["num_groups"] == 3
    assert res_disabled["group_size"] == 32
    assert len(res_disabled["q8"]) == len(values)
    assert len(res_disabled["scales"]) == 3
    assert len(res_disabled["dequantized"]) == len(values)

    # Zero group produces scale 0.0 and all-zero quantized/dequantized values.
    assert res_disabled["scales"][1] == 0.0
    assert all(q == 0 for q in res_disabled["q8"][32:64])
    assert all(v == 0.0 for v in res_disabled["dequantized"][32:64])

    # Manual accuracy verification per group.
    for g_idx, grp in enumerate((group0, group1, group2)):
        start = g_idx * 32
        end = start + len(grp)
        max_abs = max(abs(v) for v in grp)
        expected_scale = max_abs / 127.0 if max_abs > 0.0 else 0.0
        assert math.isclose(res_disabled["scales"][g_idx], expected_scale, rel_tol=1e-6, abs_tol=1e-7)
        for offset, orig in enumerate(grp):
            q = res_disabled["q8"][start + offset]
            assert -127 <= q <= 127
            deq = res_disabled["dequantized"][start + offset]
            assert math.isclose(deq, float(q) * res_disabled["scales"][g_idx], rel_tol=1e-6, abs_tol=1e-7)
            assert abs(deq - orig) <= expected_scale + 1e-6
        assert end == start + len(grp)

    # Opted-in on CPU-only host warns and reports cuda_unavailable honestly (no fake timings).
    monkeypatch.setenv("MORPH_EXPERIMENTAL_CUDA", "1")
    with pytest.warns(RuntimeWarning):
        res_enabled = kv_quantize_q8(values, group_size=32)

    if not experimental_cuda_status(enabled=True)["cuda_available"]:
        assert res_enabled["status"] == "cuda_unavailable"
    assert res_enabled["backend"] == "fallback_reference"
    assert res_enabled["used_cuda_kernel"] is False
    assert res_enabled["elapsed_ms"] is None
    assert res_enabled["effective_bandwidth_gbps"] is None
    assert res_enabled["q8"] == res_disabled["q8"]
    assert res_enabled["scales"] == res_disabled["scales"]
    assert res_enabled["dequantized"] == res_disabled["dequantized"]

    np_mod = _optional_numpy()
    if np_mod is not None:
        with pytest.warns(RuntimeWarning):
            res_np = kv_quantize_q8(np_mod.asarray(values, dtype=np_mod.float32), group_size=32)
        if not experimental_cuda_status(enabled=True)["cuda_available"]:
            assert res_np["status"] == "cuda_unavailable"
        assert res_np["backend"] == "fallback_reference"
        assert res_np["used_cuda_kernel"] is False
        assert isinstance(res_np["q8"], np_mod.ndarray)
        assert res_np["q8"].dtype == np_mod.int8
        assert res_np["scales"].dtype == np_mod.float32
        assert np_mod.allclose(
            res_np["scales"], np_mod.asarray(res_disabled["scales"], dtype=np_mod.float32), atol=1e-6
        )
        assert np_mod.array_equal(res_np["q8"], np_mod.asarray(res_disabled["q8"], dtype=np_mod.int8))
        assert np_mod.allclose(
            res_np["dequantized"],
            np_mod.asarray(res_disabled["dequantized"], dtype=np_mod.float32),
            atol=1e-6,
        )

    with pytest.warns(RuntimeWarning):
        empty_res = kv_quantize_q8([], group_size=32, enabled=False)
    assert empty_res["num_elements"] == 0
    assert empty_res["num_groups"] == 0
    assert empty_res["q8"] == []
    assert empty_res["scales"] == []

    with pytest.raises(ValueError):
        kv_quantize_q8(values, group_size=0)


def test_awq_gemv_int4_gating_and_numerical_accuracy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MORPH_EXPERIMENTAL_CUDA", raising=False)

    # in_features=16 (2 packed uint32 words per row), group_size=8 (2 groups per row), out_features=3.
    in_features = 16
    group_size = 8
    raw_weights = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        [8, 8, 8, 8, 8, 8, 8, 8, 9, 7, 10, 6, 11, 5, 12, 4],
    ]
    w_packed = [_pack_nibbles(row) for row in raw_weights]
    scales = [
        [0.5, 0.25],
        [0.125, 1.0],
        [2.0, 0.75],
    ]
    x = [float((i - 7) * 0.5) for i in range(in_features)]

    def manual_gemv(zeros_rows: list[list[int]] | None) -> list[float]:
        out: list[float] = []
        for r, w_row in enumerate(raw_weights):
            acc = 0.0
            for k, q in enumerate(w_row):
                g = k // group_size
                z = 8 if zeros_rows is None else zeros_rows[r][g]
                acc += (float(q) - float(z)) * scales[r][g] * x[k]
            out.append(acc)
        return out

    # Default symmetric zero-point (8) in pure Python mode.
    with pytest.warns(RuntimeWarning, match="disabled"):
        res_sym = awq_gemv_int4(x, w_packed, scales, group_size=group_size)
    assert res_sym["status"] == "disabled"
    assert res_sym["backend"] == "fallback_reference"
    assert res_sym["used_cuda_kernel"] is False
    assert res_sym["used_default_zero_point"] is True
    assert res_sym["elapsed_ms"] is None
    assert res_sym["effective_bandwidth_gbps"] is None
    assert res_sym["out_features"] == 3
    assert res_sym["in_features"] == in_features
    assert res_sym["num_groups"] == 2
    expected_sym = manual_gemv(None)
    for got, exp in zip(res_sym["y"], expected_sym, strict=True):
        assert math.isclose(got, exp, rel_tol=1e-6, abs_tol=1e-6)

    # Explicit packed zero-points verified in pure Python (plus NumPy uint32 when installed).
    raw_zeros = [[3, 12], [0, 15], [7, 9]]
    zeros_packed = [_pack_nibbles(row) for row in raw_zeros]
    expected_asym = manual_gemv(raw_zeros)
    monkeypatch.setenv("MORPH_EXPERIMENTAL_CUDA", "1")
    with pytest.warns(RuntimeWarning):
        res_asym = awq_gemv_int4(
            x,
            w_packed,
            scales,
            awq_zeros_packed=zeros_packed,
            group_size=group_size,
        )
    if not experimental_cuda_status(enabled=True)["cuda_available"]:
        assert res_asym["status"] == "cuda_unavailable"
    assert res_asym["backend"] == "fallback_reference"
    assert res_asym["used_cuda_kernel"] is False
    assert res_asym["used_default_zero_point"] is False
    assert res_asym["elapsed_ms"] is None
    assert res_asym["effective_bandwidth_gbps"] is None
    for got, exp in zip(res_asym["y"], expected_asym, strict=True):
        assert math.isclose(got, exp, rel_tol=1e-6, abs_tol=1e-6)

    np_mod = _optional_numpy()
    if np_mod is not None:
        with pytest.warns(RuntimeWarning):
            res_asym_np = awq_gemv_int4(
                np_mod.asarray(x, dtype=np_mod.float32),
                np_mod.asarray(w_packed, dtype=np_mod.uint32),
                np_mod.asarray(scales, dtype=np_mod.float32),
                awq_zeros_packed=np_mod.asarray(zeros_packed, dtype=np_mod.uint32),
                group_size=group_size,
            )
        if not experimental_cuda_status(enabled=True)["cuda_available"]:
            assert res_asym_np["status"] == "cuda_unavailable"
        assert res_asym_np["backend"] == "fallback_reference"
        assert res_asym_np["used_cuda_kernel"] is False
        assert res_asym_np["used_default_zero_point"] is False
        assert isinstance(res_asym_np["y"], np_mod.ndarray)
        assert np_mod.allclose(
            res_asym_np["y"], np_mod.asarray(expected_asym, dtype=np_mod.float32), atol=1e-5, rtol=1e-5
        )

    # Validation checks.
    with pytest.raises(ValueError, match="divisible by 8"):
        awq_gemv_int4([1.0] * 10, [[0]], [[1.0]], group_size=8)
    with pytest.raises(ValueError, match="shape mismatch"):
        awq_gemv_int4(x, w_packed, [[1.0]], group_size=group_size)
    with pytest.raises(ValueError, match="group_size"):
        awq_gemv_int4(x, w_packed, scales, group_size=0)


def test_build_cuda_script_reports_clean_json() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "kernels" / "experimental_cuda" / "build_cuda.py"
    assert script.is_file(), f"missing build script: {script}"

    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    payload = json.loads(proc.stdout)
    assert isinstance(payload, dict)
    if shutil.which("nvcc") is None:
        assert payload["status"] == "cuda_unavailable"
        assert payload["nvcc_available"] is False
        assert payload["compiled_library"] is None
    else:
        assert payload["status"] in {"cuda_unavailable", "ready", "ok", "built"}


def test_cli_run_experimental_cuda_restores_env(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()

    # Case 1: env var unset beforehand.
    monkeypatch.delenv("MORPH_EXPERIMENTAL_CUDA", raising=False)
    res_unset = runner.invoke(
        cli_app,
        [
            "run",
            "org/sample-30b-moe",
            "--backend",
            "llamacpp",
            "--experimental-cuda",
            "--dry-run",
            "--json",
        ],
    )
    assert res_unset.exit_code == 0, res_unset.output
    assert "MORPH_EXPERIMENTAL_CUDA" not in os.environ
    data_unset = json.loads(res_unset.output)
    assert data_unset["experimental_cuda"]["enabled"] is True
    assert data_unset["experimental_cuda"]["status"] in {
        "cuda_unavailable",
        "not_compiled",
        "ready",
    }

    # Case 2: env var explicitly "0" beforehand.
    monkeypatch.setenv("MORPH_EXPERIMENTAL_CUDA", "0")
    res_zero = runner.invoke(
        cli_app,
        [
            "run",
            "org/sample-30b-moe",
            "--backend",
            "llamacpp",
            "--experimental-cuda",
            "--dry-run",
            "--json",
        ],
    )
    assert res_zero.exit_code == 0, res_zero.output
    assert os.environ.get("MORPH_EXPERIMENTAL_CUDA") == "0"
    data_zero = json.loads(res_zero.output)
    assert data_zero["experimental_cuda"]["enabled"] is True


@pytest.mark.skipif(not _has_cuda_and_torch(), reason="CUDA + torch not available")
def test_gpu_kv_quantize_q8_parity_and_timing() -> None:
    import torch  # type: ignore[import-not-found]

    status = experimental_cuda_status(enabled=True)
    if status["status"] != "ready":
        pytest.skip(status["message"])

    torch.manual_seed(0)
    group_size = 32
    x = torch.randn((1024, 128), device="cuda", dtype=torch.float16).contiguous()

    # Pure PyTorch FP32 reference.
    flat = x.reshape(-1).float()
    num_groups = (flat.numel() + group_size - 1) // group_size
    groups = flat.view(num_groups, group_size)
    max_abs = groups.abs().amax(dim=1)
    ref_scales = torch.where(max_abs > 0.0, max_abs / 127.0, torch.zeros_like(max_abs))
    safe_scales = torch.where(ref_scales > 0.0, ref_scales, torch.ones_like(ref_scales))
    ref_q8 = torch.where(
        (ref_scales > 0.0).unsqueeze(1),
        torch.clamp(torch.rint(groups / safe_scales.unsqueeze(1)), -127.0, 127.0),
        torch.zeros_like(groups),
    ).to(torch.int8)
    ref_dequant = (ref_q8.float() * ref_scales.unsqueeze(1)).to(torch.float16).reshape(x.shape)

    # Warm up and execute CUDA kernel path.
    _ = kv_quantize_q8(x, group_size=group_size, enabled=True)
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    start_evt.record()
    res: dict[str, Any] = kv_quantize_q8(x, group_size=group_size, enabled=True)
    end_evt.record()
    end_evt.synchronize()

    assert res["status"] == "ok"
    assert res["backend"] == "experimental_cuda"
    assert res["used_cuda_kernel"] is True
    assert torch.allclose(res["scales"], ref_scales, atol=1e-2, rtol=1e-2)
    assert torch.allclose(res["dequantized"], ref_dequant, atol=1e-2, rtol=1e-2)
    assert (res["q8"].to(torch.int16) - ref_q8.reshape(x.shape).to(torch.int16)).abs().max().item() <= 1

    elapsed_ms = float(res["elapsed_ms"]) if res["elapsed_ms"] is not None else float(start_evt.elapsed_time(end_evt))
    total_bytes = 2 * (x.numel() * 3 + num_groups * 4)
    bw_gbps = total_bytes / (elapsed_ms * 1e6) if elapsed_ms > 0.0 else 0.0
    print(f"kv_quantize_q8 CUDA: {elapsed_ms:.4f} ms, {bw_gbps:.2f} GB/s")


@pytest.mark.skipif(not _has_cuda_and_torch(), reason="CUDA + torch not available")
def test_gpu_awq_gemv_int4_parity_and_timing() -> None:
    import torch  # type: ignore[import-not-found]

    status = experimental_cuda_status(enabled=True)
    if status["status"] != "ready":
        pytest.skip(status["message"])

    torch.manual_seed(0)
    out_features = 256
    in_features = 1024
    group_size = 128
    num_groups = (in_features + group_size - 1) // group_size
    zero_words = (num_groups + 7) // 8

    x = torch.randn((in_features,), device="cuda", dtype=torch.float16).contiguous()
    w_i32 = torch.randint(-2**31, 2**31 - 1, (out_features, in_features // 8), device="cuda", dtype=torch.int32)
    w_packed = w_i32.view(torch.uint32).contiguous() if hasattr(torch, "uint32") else w_i32.contiguous()
    awq_scales = (torch.rand((out_features, num_groups), device="cuda", dtype=torch.float16) * 0.1 + 0.01).contiguous()
    z_i32 = torch.randint(-2**31, 2**31 - 1, (out_features, zero_words), device="cuda", dtype=torch.int32)
    awq_zeros = z_i32.view(torch.uint32).contiguous() if hasattr(torch, "uint32") else z_i32.contiguous()

    # Pure PyTorch FP32 reference.
    k_idx = torch.arange(in_features, device="cuda", dtype=torch.int64)
    g_idx = k_idx // group_size
    q_vals = (((w_i32.to(torch.int64) & 0xFFFFFFFF)[:, k_idx // 8] >> ((k_idx % 8) * 4)) & 0xF).float()
    z_vals = (((z_i32.to(torch.int64) & 0xFFFFFFFF)[:, g_idx // 8] >> ((g_idx % 8) * 4)) & 0xF).float()
    ref_w = (q_vals - z_vals) * awq_scales.float()[:, g_idx]
    ref_y = torch.matmul(ref_w, x.float()).to(torch.float16)

    # Warm up and execute CUDA kernel path.
    _ = awq_gemv_int4(x, w_packed, awq_scales, awq_zeros_packed=awq_zeros, group_size=group_size, enabled=True)
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    start_evt.record()
    res: dict[str, Any] = awq_gemv_int4(
        x,
        w_packed,
        awq_scales,
        awq_zeros_packed=awq_zeros,
        group_size=group_size,
        enabled=True,
    )
    end_evt.record()
    end_evt.synchronize()

    assert res["status"] == "ok"
    assert res["backend"] == "experimental_cuda"
    assert res["used_cuda_kernel"] is True
    assert torch.allclose(res["y"], ref_y, atol=1e-2, rtol=1e-2)

    elapsed_ms = float(res["elapsed_ms"]) if res["elapsed_ms"] is not None else float(start_evt.elapsed_time(end_evt))
    total_bytes = (
        in_features * 2
        + out_features * (in_features // 8) * 4
        + out_features * num_groups * 2
        + out_features * zero_words * 4
        + out_features * 2
    )
    bw_gbps = total_bytes / (elapsed_ms * 1e6) if elapsed_ms > 0.0 else 0.0
    print(f"awq_gemv_int4 CUDA: {elapsed_ms:.4f} ms, {bw_gbps:.2f} GB/s")
