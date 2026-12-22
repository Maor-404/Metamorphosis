"""Tests for hardware probing, micro-benchmarks, tier solving, and shard ring buffer."""

from __future__ import annotations

from collections.abc import Callable
import json
import math
from pathlib import Path
import time
from typing import Any

import pytest

import metamorphosis_core
from metamorphosis_core import _native_fallback

MIB = 1024 * 1024
GIB = 1024 * MIB

HARDWARE_KEYS = {
    "cpu_brand",
    "physical_cores",
    "logical_cores",
    "avx2",
    "avx512",
    "total_ram_bytes",
    "available_ram_bytes",
    "os_name",
    "is_wsl2",
    "gpu_available",
    "gpu_name",
    "vram_total_bytes",
    "vram_free_bytes",
    "cuda_compute_capability",
    "cuda_major",
    "cuda_minor",
    "supports_native_fp4",
    "probe_mode",
}

BENCH_KEYS = {
    "ram_copy_gbps",
    "ram_buffer_mb",
    "disk_seq_read_mbps",
    "disk_sample_mb",
    "elapsed_ms",
}

TIER_PLAN_KEYS = {
    "model_name",
    "arch",
    "format",
    "mode",
    "total_layers",
    "attention_layer_count",
    "ssm_layer_count",
    "vram_layers",
    "pinned_ram_layers",
    "nvme_stream_layers",
    "vram_weights_bytes",
    "pinned_ram_weights_bytes",
    "nvme_weights_bytes",
    "kv_cache_bytes",
    "ssm_state_bytes",
    "draft_reservation_bytes",
    "vram_budget_bytes",
    "ram_budget_bytes",
    "target_context_tokens",
    "kv_cache_quant",
    "recommended_quant",
    "recommended_backend",
    "supports_native_fp4",
    "warnings",
}

SHARD_META_KEYS = {
    "index",
    "path",
    "len_bytes",
    "first_byte_sample",
    "cache_hit",
}

RING_STATS_KEYS = {
    "shard_count",
    "window_size",
    "hits",
    "misses",
    "prefetched_bytes",
    "hit_rate",
}

SolverFn = Callable[..., dict[str, Any]]


def _make_hw(
    *,
    vram_gib: float,
    ram_gib: float,
    gpu_available: bool = True,
    gpu_name: str | None = "RTX Test GPU",
    cuda_major: int | None = 8,
    cuda_minor: int | None = 9,
    supports_native_fp4: bool = False,
    probe_mode: str = "nvml",
) -> dict[str, Any]:
    vram_bytes = int(vram_gib * GIB)
    ram_bytes = int(ram_gib * GIB)
    cuda_cc = (
        f"{cuda_major}.{cuda_minor}"
        if cuda_major is not None and cuda_minor is not None
        else None
    )
    return {
        "cpu_brand": "Test CPU",
        "physical_cores": 8,
        "logical_cores": 16,
        "avx2": True,
        "avx512": False,
        "total_ram_bytes": ram_bytes,
        "available_ram_bytes": ram_bytes,
        "os_name": "Linux",
        "is_wsl2": False,
        "gpu_available": gpu_available,
        "gpu_name": gpu_name if gpu_available else None,
        "vram_total_bytes": vram_bytes,
        "vram_free_bytes": vram_bytes,
        "cuda_compute_capability": cuda_cc if gpu_available else None,
        "cuda_major": cuda_major if gpu_available else None,
        "cuda_minor": cuda_minor if gpu_available else None,
        "supports_native_fp4": supports_native_fp4,
        "probe_mode": probe_mode,
    }


def _solve_via_fallback(
    model_meta: dict[str, Any],
    hw: dict[str, Any],
    mode: str = "balanced",
    draft_model_mb: int = 0,
) -> dict[str, Any]:
    raw = _native_fallback.solve_tier_plan_json(
        json.dumps(model_meta),
        json.dumps(hw),
        mode,
        draft_model_mb,
    )
    return json.loads(raw)


def _solve_via_active_plan(
    model_meta: dict[str, Any],
    hw: dict[str, Any],
    mode: str = "balanced",
    draft_model_mb: int = 0,
) -> dict[str, Any]:
    return metamorphosis_core.plan(
        model_meta,
        mode=mode,
        draft_model_mb=draft_model_mb,
        hw=hw,
    )


def _assert_layer_and_weight_sums(plan: dict[str, Any], expected_layers: int) -> None:
    assert set(plan.keys()) == TIER_PLAN_KEYS
    assert plan["total_layers"] == expected_layers
    assert (
        plan["vram_layers"] + plan["pinned_ram_layers"] + plan["nvme_stream_layers"]
        == plan["total_layers"]
    )
    assert plan["attention_layer_count"] + plan["ssm_layer_count"] == plan["total_layers"]
    assert plan["vram_weights_bytes"] >= 0
    assert plan["pinned_ram_weights_bytes"] >= 0
    assert plan["nvme_weights_bytes"] >= 0


def _create_shards(tmp_path: Path, specs: list[tuple[int, int]]) -> list[str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for idx, (size, fill_byte) in enumerate(specs):
        path = tmp_path / f"shard_{idx:02d}.bin"
        path.write_bytes(bytes([fill_byte]) * size)
        paths.append(str(path))
    return paths


@pytest.mark.parametrize(
    "solver_fn",
    [_solve_via_fallback, _solve_via_active_plan],
    ids=["fallback", "active"],
)
def test_blackwell_8gb_30b_moe_recommends_fp4(solver_fn: SolverFn) -> None:
    hw = _make_hw(
        vram_gib=8,
        ram_gib=16,
        gpu_name="GeForce RTX 5060",
        cuda_major=12,
        cuda_minor=0,
        supports_native_fp4=True,
    )
    model = {
        "name": "test-30b-moe",
        "total_params_b": 30.0,
        "layer_count": 48,
        "arch": "moe",
        "active_params_b": 3.0,
        "format": "mxfp4",
    }

    balanced = solver_fn(model, hw, "balanced")
    _assert_layer_and_weight_sums(balanced, 48)
    assert balanced["supports_native_fp4"] is True
    assert balanced["recommended_quant"] == "MXFP4"
    assert balanced["nvme_stream_layers"] == 0
    assert balanced["vram_layers"] > 0
    assert balanced["pinned_ram_layers"] > 0
    assert balanced["recommended_backend"] == "ktransformers"

    fast = solver_fn(model, hw, "max-speed")
    _assert_layer_and_weight_sums(fast, 48)
    assert fast["recommended_quant"] == "NVFP4"
    assert fast["nvme_stream_layers"] == 0


@pytest.mark.parametrize(
    "solver_fn",
    [_solve_via_fallback, _solve_via_active_plan],
    ids=["fallback", "active"],
)
def test_hybrid_ssm_moe_uses_strictly_less_kv_cache(solver_fn: SolverFn) -> None:
    hw = _make_hw(vram_gib=8, ram_gib=16)
    hybrid_model = {
        "name": "test-30b-hybrid-ssm-moe",
        "total_params_b": 30.0,
        "layer_count": 52,
        "attention_layer_count": 6,
        "arch": "hybrid-ssm-moe",
        "active_params_b": 3.0,
        "format": "gguf",
    }
    full_attn_model = {
        "name": "test-30b-full-attn",
        "total_params_b": 30.0,
        "layer_count": 52,
        "attention_layer_count": 52,
        "arch": "moe",
        "active_params_b": 3.0,
        "format": "gguf",
    }

    hybrid_plan = solver_fn(hybrid_model, hw, "balanced")
    full_plan = solver_fn(full_attn_model, hw, "balanced")

    _assert_layer_and_weight_sums(hybrid_plan, 52)
    _assert_layer_and_weight_sums(full_plan, 52)
    assert hybrid_plan["attention_layer_count"] == 6
    assert hybrid_plan["ssm_layer_count"] == 46
    assert hybrid_plan["ssm_state_bytes"] == 46 * 4 * MIB
    assert hybrid_plan["ssm_state_bytes"] > 0
    assert full_plan["ssm_state_bytes"] == 0
    assert hybrid_plan["kv_cache_bytes"] < full_plan["kv_cache_bytes"]


@pytest.mark.parametrize(
    "solver_fn",
    [_solve_via_fallback, _solve_via_active_plan],
    ids=["fallback", "active"],
)
def test_70b_dense_on_8gb_16gb_spills_to_nvme_stream(solver_fn: SolverFn) -> None:
    hw = _make_hw(vram_gib=8, ram_gib=16)
    model = {
        "name": "test-70b-dense",
        "total_params_b": 70.0,
        "layer_count": 80,
        "arch": "dense",
        "format": "gguf",
    }

    tier_plan = solver_fn(model, hw, "balanced")
    _assert_layer_and_weight_sums(tier_plan, 80)
    assert tier_plan["nvme_stream_layers"] > 0
    assert tier_plan["nvme_weights_bytes"] > 0
    assert tier_plan["recommended_backend"] == "airllm_stream"
    assert any(
        "slow" in warning.lower() and "nvme" in warning.lower()
        for warning in tier_plan["warnings"]
    )


@pytest.mark.parametrize(
    "solver_fn",
    [_solve_via_fallback, _solve_via_active_plan],
    ids=["fallback", "active"],
)
def test_cpu_only_fallback_zero_vram_layers_and_warning(solver_fn: SolverFn) -> None:
    hw = _make_hw(
        vram_gib=0,
        ram_gib=16,
        gpu_available=False,
        supports_native_fp4=False,
        probe_mode="cpu_only",
    )
    model = {
        "name": "test-7b-cpu",
        "total_params_b": 7.0,
        "layer_count": 32,
        "arch": "dense",
        "format": "gguf",
    }

    tier_plan = solver_fn(model, hw, "balanced")
    _assert_layer_and_weight_sums(tier_plan, 32)
    assert tier_plan["vram_layers"] == 0
    assert tier_plan["vram_weights_bytes"] == 0
    assert tier_plan["vram_budget_bytes"] == 0
    assert tier_plan["target_context_tokens"] == 8192
    assert any("cpu_only" in warning.lower() for warning in tier_plan["warnings"])


@pytest.mark.parametrize(
    "solver_fn",
    [_solve_via_fallback, _solve_via_active_plan],
    ids=["fallback", "active"],
)
def test_mode_kv_cache_quantization(solver_fn: SolverFn) -> None:
    hw = _make_hw(vram_gib=12, ram_gib=32)
    model = {
        "name": "test-14b",
        "total_params_b": 14.0,
        "layer_count": 40,
        "arch": "dense",
        "format": "gguf",
    }

    speed_plan = solver_fn(model, hw, "max-speed")
    balanced_plan = solver_fn(model, hw, "balanced")
    context_plan = solver_fn(model, hw, "max-context")

    assert speed_plan["kv_cache_quant"] == "f16"
    assert speed_plan["target_context_tokens"] == 4096
    assert balanced_plan["kv_cache_quant"] == "q8_0"
    assert balanced_plan["target_context_tokens"] == 16384
    assert context_plan["kv_cache_quant"] == "q4_0"
    assert context_plan["target_context_tokens"] == 32768

    underscore_plan = solver_fn(model, hw, "max_speed")
    assert underscore_plan["mode"] == "max-speed"
    assert underscore_plan["kv_cache_quant"] == "f16"


@pytest.mark.parametrize(
    "solver_fn",
    [_solve_via_fallback, _solve_via_active_plan],
    ids=["fallback", "active"],
)
def test_speculative_draft_reservation_and_spill(solver_fn: SolverFn) -> None:
    model = {
        "name": "test-8b",
        "total_params_b": 8.0,
        "layer_count": 32,
        "arch": "dense",
        "format": "gguf",
    }

    ample_hw = _make_hw(vram_gib=8, ram_gib=16)
    reserved = solver_fn(model, ample_hw, "balanced", draft_model_mb=512)
    _assert_layer_and_weight_sums(reserved, 32)
    assert reserved["draft_reservation_bytes"] == 512 * MIB
    assert not any("draft" in w.lower() for w in reserved["warnings"])

    tight_hw = _make_hw(vram_gib=1, ram_gib=16)
    spilled = solver_fn(model, tight_hw, "balanced", draft_model_mb=768)
    _assert_layer_and_weight_sums(spilled, 32)
    assert spilled["draft_reservation_bytes"] == 0
    assert any(
        "draft" in w.lower() and "ram" in w.lower() for w in spilled["warnings"]
    )


def test_plan_matches_fallback_and_numeric_shorthand() -> None:
    hw = _make_hw(vram_gib=8, ram_gib=16, cuda_major=12, cuda_minor=0, supports_native_fp4=True)
    meta = {
        "name": "30B",
        "total_params_b": 30.0,
        "layer_count": 52,
        "attention_layer_count": 6,
        "hidden_size": 0,
        "arch": "hybrid-ssm-moe",
        "active_params_b": 3.0,
        "format": "mxfp4",
        "estimated_bytes": None,
    }
    via_fallback = _solve_via_fallback(meta, hw, "balanced", draft_model_mb=256)
    via_active = metamorphosis_core.plan(
        30.0,
        layers=52,
        attention_layers=6,
        arch="hybrid-ssm-moe",
        active_params_b=3.0,
        fmt="mxfp4",
        mode="balanced",
        draft_model_mb=256,
        hw=hw,
    )
    assert via_active == via_fallback


def test_probe_schema_for_active_and_fallback() -> None:
    for payload in (
        metamorphosis_core.probe(),
        json.loads(_native_fallback.probe_system_json()),
    ):
        assert set(payload.keys()) == HARDWARE_KEYS
        assert isinstance(payload["cpu_brand"], str) and payload["cpu_brand"].strip()
        assert isinstance(payload["physical_cores"], int) and payload["physical_cores"] >= 1
        assert (
            isinstance(payload["logical_cores"], int)
            and payload["logical_cores"] >= payload["physical_cores"]
        )
        assert isinstance(payload["avx2"], bool)
        assert isinstance(payload["avx512"], bool)
        assert isinstance(payload["total_ram_bytes"], int) and payload["total_ram_bytes"] > 0
        assert (
            isinstance(payload["available_ram_bytes"], int)
            and 0 <= payload["available_ram_bytes"] <= payload["total_ram_bytes"]
        )
        assert isinstance(payload["os_name"], str) and payload["os_name"].strip()
        assert isinstance(payload["is_wsl2"], bool)
        assert isinstance(payload["gpu_available"], bool)
        assert isinstance(payload["supports_native_fp4"], bool)
        assert payload["probe_mode"] in {"nvml", "nvidia_smi", "cpu_only"}


def test_bench_real_positive_metrics_under_two_seconds() -> None:
    for label, fn in (
        ("active", metamorphosis_core.bench),
        ("fallback", lambda: json.loads(_native_fallback.run_quick_bench_json())),
    ):
        t0 = time.perf_counter()
        result = fn()
        wall_s = time.perf_counter() - t0

        assert set(result.keys()) == BENCH_KEYS, label
        assert result["ram_buffer_mb"] == 64
        assert result["disk_sample_mb"] == 32
        assert math.isfinite(result["ram_copy_gbps"]) and result["ram_copy_gbps"] > 0.0
        assert (
            math.isfinite(result["disk_seq_read_mbps"])
            and result["disk_seq_read_mbps"] > 0.0
        )
        assert math.isfinite(result["elapsed_ms"]) and 0.0 < result["elapsed_ms"] < 2000.0
        assert wall_s < 2.0


def test_invalid_mode_and_json_raise_value_error() -> None:
    hw = _make_hw(vram_gib=0, ram_gib=8, gpu_available=False, probe_mode="cpu_only")
    valid_model_json = json.dumps(
        {"name": "m", "total_params_b": 7.0, "layer_count": 32, "arch": "dense", "format": "gguf"}
    )
    valid_hw_json = json.dumps(hw)

    for runtime_mod in (_native_fallback, metamorphosis_core.get_runtime_module()):
        with pytest.raises(ValueError):
            runtime_mod.solve_tier_plan_json(valid_model_json, valid_hw_json, "invalid-mode", 0)
        with pytest.raises(ValueError):
            runtime_mod.solve_tier_plan_json("{not-json", valid_hw_json, "balanced", 0)
        with pytest.raises(ValueError):
            runtime_mod.solve_tier_plan_json("[]", valid_hw_json, "balanced", 0)
        with pytest.raises(ValueError):
            runtime_mod.solve_tier_plan_json(valid_model_json, "{not-json", "balanced", 0)

    with pytest.raises(ValueError):
        metamorphosis_core.plan(7.0, layers=32, mode="turbo-invalid", hw=hw)


@pytest.mark.parametrize("use_active", [False, True], ids=["fallback", "active"])
def test_shard_ring_buffer_prefetch_wraparound_and_errors(
    tmp_path: Path,
    use_active: bool,
) -> None:
    runtime_mod = (
        metamorphosis_core.get_runtime_module() if use_active else _native_fallback
    )
    shard_paths = _create_shards(
        tmp_path,
        [(4096, 0x11), (8192, 0x22), (4096, 0x33), (12288, 0x44)],
    )

    ring = runtime_mod.ShardRingBuffer(shard_paths, window_size=2)
    try:
        m0 = json.loads(ring.acquire_shard_meta_json(0))
        assert set(m0.keys()) == SHARD_META_KEYS
        assert m0["index"] == 0
        assert m0["len_bytes"] == 4096
        assert m0["first_byte_sample"] == 0x11
        assert m0["cache_hit"] is False

        expected = [(1, 8192, 0x22), (2, 4096, 0x33), (3, 12288, 0x44)]
        for idx, length, sample in expected:
            meta = json.loads(ring.acquire_shard_meta_json(idx))
            assert set(meta.keys()) == SHARD_META_KEYS
            assert meta["index"] == idx
            assert meta["len_bytes"] == length
            assert meta["first_byte_sample"] == sample
            assert meta["cache_hit"] is True

        stats = json.loads(ring.stats_json())
        assert set(stats.keys()) == RING_STATS_KEYS
        assert stats["shard_count"] == 4
        assert stats["window_size"] == 2
        assert stats["misses"] == 1
        assert stats["hits"] == 3
        assert stats["prefetched_bytes"] > 0
        assert math.isclose(stats["hit_rate"], 0.75, rel_tol=1e-9)

        with pytest.raises(ValueError):
            ring.acquire_shard_meta_json(99)
    finally:
        if hasattr(ring, "close"):
            ring.close()

    wrap_paths = _create_shards(tmp_path / "wrap", [(4096, 0xA1), (4096, 0xB2), (4096, 0xC3)])
    wrap_stats = json.loads(
        runtime_mod.simulate_ring_buffer_json(wrap_paths, 1, [0, 1, 2, 0, 1, 2])
    )
    assert set(wrap_stats.keys()) == RING_STATS_KEYS
    assert wrap_stats["misses"] == 1
    assert wrap_stats["hits"] == 5
    assert math.isclose(wrap_stats["hit_rate"], 5.0 / 6.0, rel_tol=1e-9)

    zero_byte_dir = tmp_path / "empty"
    zero_byte_dir.mkdir()
    zero_paths = _create_shards(zero_byte_dir, [(0, 0x00), (4096, 0x55)])
    zero_ring = runtime_mod.ShardRingBuffer(zero_paths, window_size=1)
    try:
        z0 = json.loads(zero_ring.acquire_shard_meta_json(0))
        assert z0["len_bytes"] == 0
        assert z0["first_byte_sample"] is None
    finally:
        if hasattr(zero_ring, "close"):
            zero_ring.close()

    missing_path = tmp_path / "does_not_exist.bin"
    with pytest.raises(FileNotFoundError):
        runtime_mod.ShardRingBuffer([str(missing_path)], window_size=1)

    with pytest.raises(ValueError):
        runtime_mod.ShardRingBuffer([], window_size=1)

    with pytest.raises(ValueError):
        runtime_mod.ShardRingBuffer(shard_paths, window_size=0)
