"""Tests for public SDK exports, all 7 runtime adapters, packer, KV offload, and CLI."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import metamorphosis_core
from metamorphosis_core.adapters import AirLLMStreamAdapter
from metamorphosis_core.cli import app as cli_app
from metamorphosis_core.hybrid_pack import SIDECAR_FILENAME, SUPPORTED_PRESETS

MIB = 1024 * 1024
GIB = 1024 * MIB

ALL_ADAPTER_NAMES = (
    "transformers",
    "llamacpp",
    "exllamav3",
    "ktransformers",
    "vllm",
    "sglang",
    "airllm_stream",
)


def _sample_hw(
    *,
    vram_gib: int = 8,
    ram_gib: int = 16,
    avx2: bool = True,
    avx512: bool = False,
    supports_native_fp4: bool = False,
) -> dict[str, Any]:
    return {
        "cpu_brand": "Test CPU",
        "physical_cores": 8,
        "logical_cores": 16,
        "avx2": avx2,
        "avx512": avx512,
        "total_ram_bytes": ram_gib * GIB,
        "available_ram_bytes": ram_gib * GIB,
        "os_name": "Linux",
        "is_wsl2": False,
        "gpu_available": vram_gib > 0,
        "gpu_name": "RTX Test GPU" if vram_gib > 0 else None,
        "vram_total_bytes": vram_gib * GIB,
        "vram_free_bytes": vram_gib * GIB,
        "cuda_compute_capability": "12.0" if supports_native_fp4 else ("8.9" if vram_gib > 0 else None),
        "cuda_major": 12 if supports_native_fp4 else (8 if vram_gib > 0 else None),
        "cuda_minor": 0 if supports_native_fp4 else (9 if vram_gib > 0 else None),
        "supports_native_fp4": supports_native_fp4,
        "probe_mode": "nvml" if vram_gib > 0 else "cpu_only",
    }


def _mixed_tier_plan(hw: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_name": "test-hybrid-30b-moe",
        "arch": "hybrid-ssm-moe",
        "format": "gguf",
        "mode": "balanced",
        "total_layers": 12,
        "attention_layer_count": 3,
        "ssm_layer_count": 9,
        "vram_layers": 4,
        "pinned_ram_layers": 5,
        "nvme_stream_layers": 3,
        "vram_weights_bytes": 4 * GIB,
        "pinned_ram_weights_bytes": 6 * GIB,
        "nvme_weights_bytes": 3 * GIB,
        "kv_cache_bytes": 2 * GIB,
        "ssm_state_bytes": 9 * 4 * MIB,
        "draft_reservation_bytes": 0,
        "vram_budget_bytes": max(0, hw["vram_free_bytes"] - 512 * MIB),
        "ram_budget_bytes": int(hw["available_ram_bytes"] * 0.82),
        "target_context_tokens": 16384,
        "kv_cache_quant": "q8_0",
        "recommended_quant": "IQ3_XXS+Q6_K",
        "recommended_backend": "airllm_stream",
        "supports_native_fp4": bool(hw["supports_native_fp4"]),
        "warnings": [],
    }


def test_public_sdk_exports_and_experimental_cuda_status() -> None:
    expected = (
        "probe",
        "bench",
        "plan",
        "pack_hybrid",
        "build_kv_offload_config",
        "get_adapter",
        "list_adapters",
        "experimental_cuda_status",
        "native_backend_available",
    )
    for name in expected:
        assert name in metamorphosis_core.__all__, f"{name} missing from __all__"
        assert callable(getattr(metamorphosis_core, name))

    assert isinstance(metamorphosis_core.native_backend_available(), bool)

    cuda_info = metamorphosis_core.experimental_cuda_status(enabled=False)
    assert cuda_info["enabled"] is False
    assert cuda_info["status"] == "disabled"
    assert isinstance(cuda_info["kernels"], list)
    assert len(cuda_info["kernels"]) >= 1


def test_list_adapters_and_unknown_adapter_error() -> None:
    items = metamorphosis_core.list_adapters()
    names = {item["name"] for item in items}
    assert names == set(ALL_ADAPTER_NAMES)
    for item in items:
        for key in (
            "name",
            "display_name",
            "available",
            "status",
            "missing_packages",
            "supports_formats",
        ):
            assert key in item
        assert isinstance(item["available"], bool)
        assert isinstance(item["missing_packages"], list)
        assert isinstance(item["supports_formats"], list)

    with pytest.raises(ValueError):
        metamorphosis_core.get_adapter("does-not-exist")


@pytest.mark.parametrize("backend_name", ALL_ADAPTER_NAMES)
def test_all_seven_adapters_build_load_plan_and_honest_generate(backend_name: str) -> None:
    hw = _sample_hw(vram_gib=8, ram_gib=16, avx2=True, avx512=False)
    tier_plan = _mixed_tier_plan(hw)
    adapter = metamorphosis_core.get_adapter(backend_name)

    load_plan = adapter.build_load_plan("org/test-30b-moe", tier_plan, hw=hw)
    assert isinstance(load_plan, dict)

    if backend_name == "transformers":
        assert "device_map" in load_plan
        assert "max_memory" in load_plan
        device_map = load_plan["device_map"]
        assert device_map["model.layers.0"] == 0
        assert device_map["model.layers.4"] == "cpu"
        assert device_map["model.layers.9"] == "disk"
    elif backend_name == "llamacpp":
        assert load_plan["n_gpu_layers"] == tier_plan["vram_layers"]
        assert load_plan["type_k"] == "q8_0"
        assert load_plan["type_v"] == "q8_0"
    elif backend_name == "exllamav3":
        assert load_plan["kv_cache_bits"] == 8
        assert load_plan["moe_cpu_offload"] is True
        custom_bits = adapter.build_load_plan(
            "org/test-30b-moe", tier_plan, hw=hw, kv_cache_bits=4
        )
        assert custom_bits["kv_cache_bits"] == 4
    elif backend_name == "ktransformers":
        assert load_plan["cpu_isa_backend"] == "AVX2_VNNI"
        assert isinstance(load_plan["optimize_config_rules"], list)
        assert len(load_plan["optimize_config_rules"]) >= 2
        avx512_plan = adapter.build_load_plan(
            "org/test-30b-moe", tier_plan, hw=_sample_hw(avx2=True, avx512=True)
        )
        assert avx512_plan["cpu_isa_backend"] == "AMX_AVX512"
        scalar_plan = adapter.build_load_plan(
            "org/test-30b-moe", tier_plan, hw=_sample_hw(avx2=False, avx512=False)
        )
        assert scalar_plan["cpu_isa_backend"] == "SCALAR_FALLBACK"
    elif backend_name == "vllm":
        assert "kv_offload" in load_plan
        assert load_plan["kv_offload"]["engine"] == "lmcache"
    elif backend_name == "sglang":
        assert "kv_offload" in load_plan
        assert load_plan["kv_offload"]["engine"] == "sglang_hicache"
    elif backend_name == "airllm_stream":
        assert "ring_buffer" in load_plan
        assert load_plan["ring_buffer"]["class"] == "ShardRingBuffer"
        assert load_plan["ring_buffer"]["window_size"] == 2

    dry = adapter.generate(
        "org/test-30b-moe",
        "Check dry run",
        tier_plan,
        hw=hw,
        dry_run=True,
    )
    assert dry.status in {"backend_unavailable", "dry_run_plan"}
    assert dry.measured_tokens_per_sec is None
    assert dry.backend == backend_name

    if not adapter.is_available():
        unavail = adapter.generate(
            "org/test-30b-moe",
            "Check unavailable",
            tier_plan,
            hw=hw,
        )
        assert unavail.status == "backend_unavailable"
        assert unavail.measured_tokens_per_sec is None
        assert len(unavail.warnings) >= 1


def test_airllm_stream_shards_exercises_real_ring_buffer(tmp_path: Path) -> None:
    shard_paths: list[str] = []
    for idx in range(4):
        p = tmp_path / f"layer_{idx:02d}.bin"
        p.write_bytes(bytes([0x30 + idx]) * 4096)
        shard_paths.append(str(p))

    adapter = AirLLMStreamAdapter()
    stats = adapter.stream_shards(shard_paths, window_size=2, access_indices=[0, 1, 2, 3])
    assert stats["shard_count"] == 4
    assert stats["window_size"] == 2
    assert stats["misses"] == 1
    assert stats["hits"] == 3
    assert stats["prefetched_bytes"] > 0
    assert math.isclose(stats["hit_rate"], 0.75, rel_tol=1e-9)

    hw = _sample_hw(vram_gib=0, ram_gib=16)
    tier_plan = _mixed_tier_plan(hw)
    result = adapter.generate(
        "org/test-70b",
        "Stream shards",
        tier_plan,
        shard_paths=shard_paths,
        window_size=2,
        dry_run=True,
    )
    assert result.status == "dry_run_plan"
    assert result.measured_tokens_per_sec is None
    assert result.load_plan["ring_buffer_stats"]["hits"] == 3


@pytest.mark.parametrize("preset", SUPPORTED_PRESETS)
def test_pack_hybrid_writes_sidecar_and_never_fakes_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    preset: str,
) -> None:
    monkeypatch.setattr("shutil.which", lambda _name: None)
    out_dir = tmp_path / preset
    hw = _sample_hw(vram_gib=8, ram_gib=16, supports_native_fp4=False)

    recipe = metamorphosis_core.pack_hybrid(
        "org/sample-30b-moe",
        preset=preset,
        target_vram_gb=8.0,
        output_dir=out_dir,
        execute=False,
        hw=hw,
    )
    sidecar = out_dir / SIDECAR_FILENAME
    assert sidecar.is_file()
    disk_data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert disk_data == recipe
    assert recipe["preset"] == preset
    assert recipe["status"] == "recipe_written"
    assert isinstance(recipe["recommended_command"], list)
    assert len(recipe["recommended_command"]) >= 2
    assert recipe["calibration_recipe"]["group_size"] == 128

    if preset != "exl3":
        executed = metamorphosis_core.pack_hybrid(
            "org/sample-30b-moe",
            preset=preset,
            target_vram_gb=8.0,
            output_dir=out_dir,
            execute=True,
            hw=hw,
        )
        assert executed["binary_found"] is False
        assert executed["status"] == "binary_unavailable"
        assert executed["returncode"] is None
    else:
        executed = metamorphosis_core.pack_hybrid(
            "org/sample-30b-moe",
            preset=preset,
            target_vram_gb=8.0,
            output_dir=out_dir,
            execute=True,
            hw=hw,
        )
        if not executed["binary_found"]:
            assert executed["status"] == "binary_unavailable"
            assert executed["returncode"] is None


def test_pack_hybrid_validation_errors(tmp_path: Path) -> None:
    hw = _sample_hw()
    with pytest.raises(ValueError):
        metamorphosis_core.pack_hybrid(
            "org/model", preset="invalid-preset", output_dir=tmp_path, hw=hw
        )
    with pytest.raises(ValueError):
        metamorphosis_core.pack_hybrid(
            "org/model", preset="hybrid-awq-gguf", target_vram_gb=0.0, output_dir=tmp_path, hw=hw
        )


def test_build_kv_offload_config_clamps_to_available_ram(tmp_path: Path) -> None:
    hw = _sample_hw(vram_gib=8, ram_gib=16)
    heavy_plan = {
        "ram_budget_bytes": int(16 * GIB * 0.82),
        "pinned_ram_weights_bytes": 10 * GIB,
        "kv_cache_bytes": 4 * GIB,
        "kv_cache_quant": "q8_0",
        "target_context_tokens": 16384,
    }
    expected_safe_ram = max(0, int(16 * GIB * 0.80) - 10 * GIB)

    lmcache_cfg = metamorphosis_core.build_kv_offload_config(
        heavy_plan,
        hw=hw,
        engine="lmcache",
        ssd_swap_dir=str(tmp_path),
    )
    assert lmcache_cfg["engine"] == "lmcache"
    assert lmcache_cfg["clamped_to_ram"] is True
    assert lmcache_cfg["max_local_cpu_size_bytes"] <= expected_safe_ram
    assert lmcache_cfg["max_local_cpu_size_bytes"] == expected_safe_ram
    assert "LMCACHE_MAX_LOCAL_CPU_SIZE" in lmcache_cfg["env_vars"]
    assert "local_disk:" in lmcache_cfg["yaml_preview"]
    assert len(lmcache_cfg["warnings"]) >= 1

    hicache_cfg = metamorphosis_core.build_kv_offload_config(
        heavy_plan,
        hw=hw,
        engine="hicache",
        ssd_swap_dir=str(tmp_path),
    )
    assert hicache_cfg["engine"] == "sglang_hicache"
    assert hicache_cfg["clamped_to_ram"] is True
    assert hicache_cfg["max_local_cpu_size_bytes"] <= expected_safe_ram
    assert "--enable-hierarchical-cache" in hicache_cfg["cli_flags"]
    assert len(hicache_cfg["warnings"]) >= 1

    with pytest.raises(ValueError):
        metamorphosis_core.build_kv_offload_config(heavy_plan, hw=hw, engine="unknown")


def test_cli_smoke_commands(tmp_path: Path) -> None:
    runner = CliRunner()

    probe_res = runner.invoke(cli_app, ["probe", "--json"])
    assert probe_res.exit_code == 0, probe_res.output
    probe_data = json.loads(probe_res.output)
    assert "cpu_brand" in probe_data and "probe_mode" in probe_data

    bench_res = runner.invoke(cli_app, ["bench", "--json"])
    assert bench_res.exit_code == 0, bench_res.output
    bench_data = json.loads(bench_res.output)
    assert bench_data["ram_copy_gbps"] > 0.0
    assert bench_data["disk_seq_read_mbps"] > 0.0

    plan_res = runner.invoke(
        cli_app,
        [
            "plan",
            "30",
            "--layers",
            "52",
            "--attn-layers",
            "6",
            "--arch",
            "hybrid-ssm-moe",
            "--active-params",
            "3",
            "--mode",
            "balanced",
            "--json",
        ],
    )
    assert plan_res.exit_code == 0, plan_res.output
    plan_data = json.loads(plan_res.output)
    assert plan_data["attention_layer_count"] == 6
    assert plan_data["ssm_layer_count"] == 46
    assert plan_data["ssm_state_bytes"] > 0

    pack_dir = tmp_path / "pack_out"
    pack_res = runner.invoke(
        cli_app,
        [
            "pack",
            "org/sample-30b-moe",
            "--preset",
            "hybrid-awq-gguf",
            "--target-vram",
            "8",
            "--output-dir",
            str(pack_dir),
            "--json",
        ],
    )
    assert pack_res.exit_code == 0, pack_res.output
    pack_data = json.loads(pack_res.output)
    assert pack_data["status"] == "recipe_written"
    assert (pack_dir / SIDECAR_FILENAME).is_file()

    prev_env = os.environ.get("MORPH_EXPERIMENTAL_CUDA")
    run_res = runner.invoke(
        cli_app,
        [
            "run",
            "org/sample-30b-moe",
            "--backend",
            "llamacpp",
            "--mode",
            "balanced",
            "--experimental-cuda",
            "--dry-run",
            "--json",
        ],
    )
    assert os.environ.get("MORPH_EXPERIMENTAL_CUDA") == prev_env
    assert run_res.exit_code == 0, run_res.output
    run_data = json.loads(run_res.output)
    assert run_data["backend"] == "llamacpp"
    assert run_data["status"] in {"backend_unavailable", "dry_run_plan"}
    assert run_data["measured_tokens_per_sec"] is None
    assert run_data["experimental_cuda"]["enabled"] is True
