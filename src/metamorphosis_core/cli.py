"""Typer CLI for Metamorphosis (``morph``)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
import json
import math
import os
from pathlib import Path
import re
from typing import Annotated, Any
import webbrowser

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

import metamorphosis_core

MIB: float = 1024.0 * 1024.0
GIB: float = 1024.0 * MIB

VALID_ARCHS: tuple[str, ...] = ("dense", "moe", "hybrid-ssm-moe")
VALID_FORMATS: tuple[str, ...] = (
    "gguf",
    "exl3",
    "mxfp4",
    "safetensors",
    "hybrid-awq-gguf",
    "hf-transformers",
)
VALID_MODES: tuple[str, ...] = ("max-speed", "balanced", "max-context")
VALID_PRESETS: tuple[str, ...] = ("hybrid-awq-gguf", "exl3", "mxfp4")
VALID_BACKENDS: tuple[str, ...] = (
    "auto",
    "transformers",
    "llamacpp",
    "exllamav3",
    "ktransformers",
    "vllm",
    "sglang",
    "airllm_stream",
)

_EMBEDDED_PARAMS_RE = re.compile(r"(?i)(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*b(?![a-z0-9])")

app = typer.Typer(
    name="morph",
    no_args_is_help=True,
    help="Metamorphosis — Unified AI runtime orchestrator for consumer GPUs.",
)
console = Console()


def _fmt_bytes(num_bytes: int | float) -> str:
    """Format a byte count using binary IEC units."""
    value = float(max(0.0, num_bytes))
    if value >= GIB:
        return f"{value / GIB:.2f} GiB"
    if value >= MIB:
        return f"{value / MIB:.1f} MiB"
    if value >= 1024.0:
        return f"{value / 1024.0:.1f} KiB"
    return f"{int(value)} B"


def _print_json(payload: Any) -> None:
    """Emit raw, unformatted JSON without Rich wrapping or ANSI sequences."""
    typer.echo(json.dumps(payload, indent=2))


def _normalize_choice(
    value: str,
    allowed: tuple[str, ...],
    option_name: str,
    *,
    underscores_to_hyphens: bool = False,
) -> str:
    """Validate and normalize a CLI enum option value."""
    normalized = value.strip().lower()
    if underscores_to_hyphens:
        normalized = normalized.replace("_", "-")
    if normalized not in allowed:
        choices = ", ".join(allowed)
        raise typer.BadParameter(
            f"invalid {option_name} {value!r}; expected one of: {choices}"
        )
    return normalized


def _validate_positive_finite(value: float, option_name: str) -> float:
    """Ensure a float CLI parameter is finite and strictly positive."""
    if not math.isfinite(value) or value <= 0.0:
        raise typer.BadParameter(f"{option_name} must be a finite number > 0")
    return value


def _validate_nonneg_finite(value: float, option_name: str) -> float:
    """Ensure a float CLI parameter is finite and non-negative."""
    if not math.isfinite(value) or value < 0.0:
        raise typer.BadParameter(f"{option_name} must be a finite number >= 0")
    return value


def _infer_params_b(model_or_repo: str, explicit_params_b: float | None) -> tuple[float, str | None]:
    """Resolve parameter count in billions, returning an optional assumption warning."""
    if explicit_params_b is not None:
        return _validate_nonneg_finite(explicit_params_b, "--params-b"), None
    match = _EMBEDDED_PARAMS_RE.search(model_or_repo)
    if match is not None:
        inferred = float(match.group(1))
        if math.isfinite(inferred) and inferred >= 0.0:
            return inferred, None
    default_params_b = 30.0
    warning = (
        f"Could not infer parameter count from {model_or_repo!r}; "
        f"planning with default --params-b {default_params_b:g}. "
        "Pass --params-b explicitly for accurate tier sizing."
    )
    return default_params_b, warning


@contextmanager
def _experimental_cuda_env(enabled: bool) -> Iterator[None]:
    """Temporarily set ``MORPH_EXPERIMENTAL_CUDA=1`` for a single CLI invocation."""
    if not enabled:
        yield
        return
    previous = os.environ.get("MORPH_EXPERIMENTAL_CUDA")
    os.environ["MORPH_EXPERIMENTAL_CUDA"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("MORPH_EXPERIMENTAL_CUDA", None)
        else:
            os.environ["MORPH_EXPERIMENTAL_CUDA"] = previous


def _render_warnings_panel(warnings: list[str]) -> None:
    """Render a Rich panel listing warnings when any are present."""
    if not warnings:
        return
    body = "\n".join(f"• {msg}" for msg in warnings)
    console.print(Panel(body, title="Warnings", border_style="yellow"))


def _result_to_dict(result: Any) -> dict[str, Any]:
    """Convert an adapter ``GenerationResult`` into a JSON-serializable dictionary."""
    if hasattr(result, "to_dict") and callable(result.to_dict):
        return dict(result.to_dict())
    if hasattr(result, "model_dump") and callable(result.model_dump):
        return dict(result.model_dump())
    if is_dataclass(result) and not isinstance(result, type):
        return asdict(result)
    return {
        "model": getattr(result, "model", ""),
        "backend": getattr(result, "backend", ""),
        "status": getattr(result, "status", "unknown"),
        "text": getattr(result, "text", ""),
        "prompt_tokens": getattr(result, "prompt_tokens", 0),
        "completion_tokens": getattr(result, "completion_tokens", 0),
        "elapsed_ms": getattr(result, "elapsed_ms", 0.0),
        "measured_tokens_per_sec": getattr(result, "measured_tokens_per_sec", None),
        "load_plan": dict(getattr(result, "load_plan", {}) or {}),
        "warnings": list(getattr(result, "warnings", []) or []),
    }


def _summarize_load_plan(load_plan: dict[str, Any]) -> str:
    """Render a concise key=value summary string for a backend load plan."""
    if not load_plan:
        return "(empty)"
    parts: list[str] = []
    for key, value in load_plan.items():
        if key in ("warnings", "ring_buffer_stats"):
            continue
        if isinstance(value, (dict, list)):
            rendered = json.dumps(value)
            if len(rendered) > 120:
                rendered = rendered[:117] + "..."
        else:
            rendered = str(value)
        parts.append(f"{key}={rendered}")
    return "\n".join(parts) if parts else "(empty)"


@app.command("probe")
def probe_cmd(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print raw JSON hardware probe output."),
    ] = False,
) -> None:
    """Probe CPU, SIMD flags, RAM, OS/WSL2, and GPU capabilities."""
    hw = metamorphosis_core.probe()
    if json_output:
        _print_json(hw)
        return

    native = metamorphosis_core.native_backend_available()
    runtime_label = (
        "native Rust (_morph_runtime)"
        if native
        else "pure-Python fallback (_native_fallback)"
    )
    gpu_name = hw.get("gpu_name") or "none detected"
    cuda_cc = hw.get("cuda_compute_capability") or "n/a"
    simd = (
        f"AVX2: {'yes' if hw.get('avx2') else 'no'} | "
        f"AVX-512: {'yes' if hw.get('avx512') else 'no'}"
    )
    os_wsl = (
        f"{hw.get('os_name', 'unknown')} "
        f"(WSL2: {'yes' if hw.get('is_wsl2') else 'no'})"
    )

    table = Table(title="Metamorphosis Hardware Probe", show_header=True)
    table.add_column("Field", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("Runtime Engine", runtime_label)
    table.add_row("Probe Mode", str(hw.get("probe_mode", "unknown")))
    table.add_row("CPU", str(hw.get("cpu_brand", "unknown")))
    table.add_row(
        "Cores",
        f"{hw.get('physical_cores', 0)} physical / {hw.get('logical_cores', 0)} logical",
    )
    table.add_row("SIMD", simd)
    table.add_row(
        "RAM Total / Avail",
        f"{_fmt_bytes(hw.get('total_ram_bytes', 0))} / "
        f"{_fmt_bytes(hw.get('available_ram_bytes', 0))}",
    )
    table.add_row("OS / WSL2", os_wsl)
    table.add_row("GPU", str(gpu_name))
    table.add_row(
        "VRAM Total / Free",
        f"{_fmt_bytes(hw.get('vram_total_bytes', 0))} / "
        f"{_fmt_bytes(hw.get('vram_free_bytes', 0))}",
    )
    table.add_row("CUDA CC", str(cuda_cc))
    table.add_row("Native FP4", "yes" if hw.get("supports_native_fp4") else "no")
    console.print(table)


@app.command("bench")
def bench_cmd(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print raw JSON benchmark output."),
    ] = False,
) -> None:
    """Measure RAM copy and sequential disk read throughput."""
    data = metamorphosis_core.bench()
    if json_output:
        _print_json(data)
        return

    table = Table(title="Metamorphosis Quick Benchmark", show_header=True)
    table.add_column("Metric", style="bold cyan", no_wrap=True)
    table.add_column("Value", justify="right")
    table.add_row("RAM Copy Throughput", f"{float(data.get('ram_copy_gbps', 0.0)):.2f} GB/s")
    table.add_row("RAM Buffer", f"{int(data.get('ram_buffer_mb', 0))} MB")
    table.add_row(
        "Disk Seq Read", f"{float(data.get('disk_seq_read_mbps', 0.0)):.2f} MB/s"
    )
    table.add_row("Disk Sample", f"{int(data.get('disk_sample_mb', 0))} MB")
    table.add_row("Elapsed", f"{float(data.get('elapsed_ms', 0.0)):.1f} ms")
    console.print(table)


@app.command("plan")
def plan_cmd(
    params_b: Annotated[
        float,
        typer.Argument(help="Total model parameters in billions (e.g. 30)."),
    ],
    layers: Annotated[
        int,
        typer.Option("--layers", min=1, help="Total transformer/SSM layer count."),
    ],
    attn_layers: Annotated[
        int | None,
        typer.Option(
            "--attn-layers",
            min=0,
            help="Attention layer count for hybrid SSM/MoE models (defaults to --layers).",
        ),
    ] = None,
    hidden_size: Annotated[
        int,
        typer.Option("--hidden-size", min=0, help="Hidden dimension (0 = infer from size)."),
    ] = 0,
    arch: Annotated[
        str,
        typer.Option("--arch", help="Architecture: dense, moe, or hybrid-ssm-moe."),
    ] = "dense",
    active_params: Annotated[
        float | None,
        typer.Option("--active-params", min=0.0, help="Active parameters in billions (MoE)."),
    ] = None,
    fmt: Annotated[
        str,
        typer.Option(
            "--format",
            help="Model format: gguf, exl3, mxfp4, safetensors, hybrid-awq-gguf, or hf-transformers.",
        ),
    ] = "gguf",
    mode: Annotated[
        str,
        typer.Option("--mode", help="Solver mode: max-speed, balanced, or max-context."),
    ] = "balanced",
    draft_mb: Annotated[
        int,
        typer.Option("--draft-mb", min=0, help="Speculative draft model reservation in MiB."),
    ] = 0,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Optional display name for the model."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print raw JSON tier plan output."),
    ] = False,
) -> None:
    """Solve VRAM/RAM/NVMe tier allocation for a model on this host."""
    validated_params = _validate_nonneg_finite(params_b, "params_b")
    validated_arch = _normalize_choice(arch, VALID_ARCHS, "--arch")
    validated_fmt = _normalize_choice(fmt, VALID_FORMATS, "--format")
    validated_mode = _normalize_choice(
        mode,
        VALID_MODES,
        "--mode",
        underscores_to_hyphens=True,
    )
    if active_params is not None:
        _validate_nonneg_finite(active_params, "--active-params")

    model_meta: dict[str, Any] = {
        "name": name.strip() if name and name.strip() else f"{validated_params:g}B",
        "total_params_b": validated_params,
        "layer_count": layers,
        "attention_layer_count": attn_layers,
        "hidden_size": hidden_size,
        "arch": validated_arch,
        "active_params_b": active_params,
        "format": validated_fmt,
    }
    tier_plan = metamorphosis_core.plan(
        model_meta,
        mode=validated_mode,
        draft_model_mb=draft_mb,
    )
    if json_output:
        _print_json(tier_plan)
        return

    total_layers = int(tier_plan.get("total_layers", 0))
    table = Table(
        title=f"Tier Allocation Plan — {tier_plan.get('model_name', 'custom-model')}",
        show_header=True,
    )
    table.add_column("Tier / Parameter", style="bold cyan", no_wrap=True)
    table.add_column("Allocation / Value")
    table.add_row(
        "Model / Arch / Format",
        f"{tier_plan.get('model_name')} | {tier_plan.get('arch')} | {tier_plan.get('format')}",
    )
    table.add_row("Mode", str(tier_plan.get("mode", validated_mode)))
    table.add_row(
        "VRAM Hot",
        f"{tier_plan.get('vram_layers', 0)}/{total_layers} layers "
        f"({_fmt_bytes(tier_plan.get('vram_weights_bytes', 0))})",
    )
    table.add_row(
        "Pinned RAM Warm",
        f"{tier_plan.get('pinned_ram_layers', 0)}/{total_layers} layers "
        f"({_fmt_bytes(tier_plan.get('pinned_ram_weights_bytes', 0))})",
    )
    table.add_row(
        "NVMe Stream Cold",
        f"{tier_plan.get('nvme_stream_layers', 0)}/{total_layers} layers "
        f"({_fmt_bytes(tier_plan.get('nvme_weights_bytes', 0))})",
    )
    table.add_row(
        "VRAM / RAM Budgets",
        f"{_fmt_bytes(tier_plan.get('vram_budget_bytes', 0))} / "
        f"{_fmt_bytes(tier_plan.get('ram_budget_bytes', 0))}",
    )
    table.add_row(
        "KV Cache",
        f"{_fmt_bytes(tier_plan.get('kv_cache_bytes', 0))} "
        f"({tier_plan.get('attention_layer_count', 0)}/{total_layers} attn layers)",
    )
    table.add_row(
        "SSM State",
        f"{_fmt_bytes(tier_plan.get('ssm_state_bytes', 0))} "
        f"({tier_plan.get('ssm_layer_count', 0)} ssm layers)",
    )
    table.add_row(
        "Draft Reservation",
        _fmt_bytes(tier_plan.get("draft_reservation_bytes", 0)),
    )
    table.add_row(
        "Target Context",
        f"{int(tier_plan.get('target_context_tokens', 0)):,} tokens",
    )
    table.add_row("KV Quant", str(tier_plan.get("kv_cache_quant", "unknown")))
    table.add_row("Recommended Quant", str(tier_plan.get("recommended_quant", "unknown")))
    table.add_row("Recommended Backend", str(tier_plan.get("recommended_backend", "unknown")))
    table.add_row(
        "Native FP4",
        "yes" if tier_plan.get("supports_native_fp4") else "no",
    )
    console.print(table)
    _render_warnings_panel(list(tier_plan.get("warnings", [])))


@app.command("pack")
def pack_cmd(
    model_or_repo: Annotated[
        str,
        typer.Argument(help="Local model path or Hugging Face repository ID."),
    ],
    preset: Annotated[
        str,
        typer.Option("--preset", help="Quantization preset: hybrid-awq-gguf, exl3, or mxfp4."),
    ] = "hybrid-awq-gguf",
    target_vram: Annotated[
        float,
        typer.Option("--target-vram", help="Target GPU VRAM budget in GiB."),
    ] = 8.0,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory for awq_scales.meta.json and artifacts."),
    ] = Path("."),
    execute: Annotated[
        bool,
        typer.Option(
            "--execute",
            help="Execute the quantization command if the required binary is installed.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print raw JSON pack recipe output."),
    ] = False,
) -> None:
    """Write an AWQ activation-scale sidecar and reproducible quantization recipe."""
    validated_preset = _normalize_choice(preset, VALID_PRESETS, "--preset")
    validated_vram = _validate_positive_finite(target_vram, "--target-vram")

    result = metamorphosis_core.pack_hybrid(
        model_or_repo,
        preset=validated_preset,
        target_vram_gb=validated_vram,
        output_dir=output_dir,
        execute=execute,
    )
    if json_output:
        _print_json(result)
        return

    status = str(result.get("status", "unknown"))
    sidecar_path = str(result.get("sidecar_path", ""))
    cmd_shell = str(result.get("recommended_command_shell", ""))
    required_binary = str(result.get("required_binary", ""))
    binary_found = bool(result.get("binary_found", False))

    table = Table(title="Metamorphosis Hybrid Pack Recipe", show_header=True)
    table.add_column("Field", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("Model / Repo", str(result.get("model_or_repo", model_or_repo)))
    table.add_row("Preset", str(result.get("preset", validated_preset)))
    table.add_row("Target VRAM", f"{float(result.get('target_vram_gb', validated_vram)):.2f} GiB")
    table.add_row("Status", status)
    table.add_row("Sidecar Path", sidecar_path)
    table.add_row("Attention Quant", str(result.get("attention_weight_quant", "unknown")))
    table.add_row("Routed Expert Quant", str(result.get("routed_expert_quant", "unknown")))
    table.add_row("KV Cache Quant", str(result.get("kv_cache_quant", "unknown")))
    table.add_row("Native FP4", "yes" if result.get("supports_native_fp4") else "no")
    table.add_row(
        "Required Binary",
        f"{required_binary} ({'found' if binary_found else 'not found'})",
    )
    console.print(table)

    if cmd_shell:
        console.print(Panel(cmd_shell, title="Reproducible Command", border_style="cyan"))

    if status == "binary_unavailable":
        console.print(
            Panel(
                f"Quantization was NOT executed because required binary "
                f"'{required_binary}' was not found on PATH. "
                f"The sidecar recipe was written honestly to {sidecar_path}.",
                title="Binary Unavailable",
                border_style="yellow",
            )
        )
    elif status == "execution_failed":
        stderr_tail = str(result.get("stderr", "")).strip()
        detail = f"\n{stderr_tail}" if stderr_tail else ""
        console.print(
            Panel(
                f"Command '{required_binary}' failed with return code "
                f"{result.get('returncode')}.{detail}",
                title="Execution Failed",
                border_style="red",
            )
        )
    elif status == "executed":
        console.print(
            Panel(
                f"Command '{required_binary}' completed with return code 0.",
                title="Executed",
                border_style="green",
            )
        )

    _render_warnings_panel(list(result.get("warnings", [])))


@app.command("run")
def run_cmd(
    model_or_repo: Annotated[
        str,
        typer.Argument(help="Local model path or Hugging Face repository ID."),
    ],
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            help=(
                "Execution backend: auto, transformers, llamacpp, exllamav3, "
                "ktransformers, vllm, sglang, or airllm_stream."
            ),
        ),
    ] = "auto",
    mode: Annotated[
        str,
        typer.Option("--mode", help="Solver mode: max-speed, balanced, or max-context."),
    ] = "balanced",
    params_b: Annotated[
        float | None,
        typer.Option("--params-b", min=0.0, help="Total model parameters in billions."),
    ] = None,
    layers: Annotated[
        int,
        typer.Option("--layers", min=1, help="Total layer count for tier planning."),
    ] = 48,
    attn_layers: Annotated[
        int | None,
        typer.Option("--attn-layers", min=0, help="Attention layer count (hybrid SSM/MoE)."),
    ] = None,
    arch: Annotated[
        str,
        typer.Option("--arch", help="Architecture: dense, moe, or hybrid-ssm-moe."),
    ] = "dense",
    experimental_cuda: Annotated[
        bool,
        typer.Option(
            "--experimental-cuda",
            help="Opt into experimental CUDA kernel detection for this invocation.",
        ),
    ] = False,
    prompt: Annotated[
        str,
        typer.Option("--prompt", help="Prompt text passed to the selected runtime adapter."),
    ] = "Summarize Metamorphosis tier allocation in one sentence.",
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Plan and inspect adapter load options without running."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print raw JSON run result output."),
    ] = False,
) -> None:
    """Solve tier allocation, build an adapter load plan, and run (or dry-run) inference."""
    validated_backend = _normalize_choice(backend, VALID_BACKENDS, "--backend")
    validated_mode = _normalize_choice(
        mode,
        VALID_MODES,
        "--mode",
        underscores_to_hyphens=True,
    )
    validated_arch = _normalize_choice(arch, VALID_ARCHS, "--arch")
    resolved_params_b, params_warning = _infer_params_b(model_or_repo, params_b)

    with _experimental_cuda_env(experimental_cuda):
        exp_status = metamorphosis_core.experimental_cuda_status(
            enabled=True if experimental_cuda else None
        )
        hw = metamorphosis_core.probe()
        model_meta: dict[str, Any] = {
            "name": model_or_repo,
            "total_params_b": resolved_params_b,
            "layer_count": layers,
            "attention_layer_count": attn_layers,
            "arch": validated_arch,
        }
        tier_plan = metamorphosis_core.plan(model_meta, mode=validated_mode, hw=hw)
        selected_backend = (
            str(tier_plan.get("recommended_backend", "llamacpp"))
            if validated_backend == "auto"
            else validated_backend
        )
        adapter = metamorphosis_core.get_adapter(selected_backend)
        load_plan = adapter.build_load_plan(model_or_repo, tier_plan)
        gen_result = adapter.generate(
            model_or_repo,
            prompt,
            tier_plan,
            dry_run=dry_run,
        )

    result_dict = _result_to_dict(gen_result)
    effective_load_plan = result_dict.get("load_plan") or load_plan
    warnings: list[str] = []
    if params_warning is not None:
        warnings.append(params_warning)
    for source_list in (tier_plan.get("warnings", []), result_dict.get("warnings", [])):
        for msg in source_list:
            if msg not in warnings:
                warnings.append(str(msg))

    payload: dict[str, Any] = {
        "model": model_or_repo,
        "backend": str(result_dict.get("backend", selected_backend)),
        "requested_backend": validated_backend,
        "status": str(result_dict.get("status", "unknown")),
        "experimental_cuda": exp_status,
        "hardware": hw,
        "tier_plan": tier_plan,
        "load_plan": effective_load_plan,
        "text": str(result_dict.get("text", "")),
        "prompt_tokens": int(result_dict.get("prompt_tokens", 0)),
        "completion_tokens": int(result_dict.get("completion_tokens", 0)),
        "elapsed_ms": float(result_dict.get("elapsed_ms", 0.0)),
        "measured_tokens_per_sec": result_dict.get("measured_tokens_per_sec"),
        "warnings": warnings,
    }

    if json_output:
        _print_json(payload)
        return

    measured_tps = payload["measured_tokens_per_sec"]
    tps_display = (
        f"{float(measured_tps):.2f} tok/s"
        if isinstance(measured_tps, (int, float))
        else "n/a (not measured)"
    )

    table = Table(title=f"Metamorphosis Run — {model_or_repo}", show_header=True)
    table.add_column("Field", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("Status", payload["status"])
    table.add_row("Backend", payload["backend"])
    table.add_row(
        "Experimental CUDA",
        f"{exp_status.get('status', 'disabled')} — {exp_status.get('message', '')}",
    )
    table.add_row(
        "Tier Split (V/R/N)",
        f"{tier_plan.get('vram_layers', 0)} / "
        f"{tier_plan.get('pinned_ram_layers', 0)} / "
        f"{tier_plan.get('nvme_stream_layers', 0)} layers",
    )
    table.add_row("KV Quant", str(tier_plan.get("kv_cache_quant", "unknown")))
    table.add_row("Measured tok/s", tps_display)
    table.add_row("Elapsed", f"{payload['elapsed_ms']:.1f} ms")
    console.print(table)

    console.print(
        Panel(_summarize_load_plan(effective_load_plan), title="Load Plan", border_style="cyan")
    )

    if payload["text"]:
        console.print(Panel(payload["text"], title="Output", border_style="green"))
    elif payload["status"] in ("backend_unavailable", "dry_run_plan"):
        notice = (
            f"Run ended cleanly with status '{payload['status']}'. "
            "No model tokens were generated and no throughput figure was fabricated."
        )
        console.print(Panel(notice, title="Notice", border_style="yellow"))

    _render_warnings_panel(warnings)


@app.command("serve")
def serve_cmd(
    model_or_repo: Annotated[
        str,
        typer.Argument(help="Model identifier or local path advertised by the router."),
    ] = "morph-probe-model",
    mode: Annotated[
        str,
        typer.Option("--mode", help="Solver mode: max-speed, balanced, or max-context."),
    ] = "balanced",
    backend: Annotated[
        str,
        typer.Option("--backend", help="Backend adapter name or 'auto'."),
    ] = "auto",
    experimental_cuda: Annotated[
        bool,
        typer.Option(
            "--experimental-cuda",
            help="Opt into experimental CUDA kernel status inside the router.",
        ),
    ] = False,
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host address."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Bind TCP port."),
    ] = 8000,
) -> None:
    """Start the FastAPI OpenAI-compatible router, telemetry WebSocket, and HUD."""
    import uvicorn

    from metamorphosis_core.router import create_app

    validated_mode = _normalize_choice(
        mode,
        VALID_MODES,
        "--mode",
        underscores_to_hyphens=True,
    )
    validated_backend = _normalize_choice(backend, VALID_BACKENDS, "--backend")

    with _experimental_cuda_env(experimental_cuda):
        fastapi_app = create_app(
            model_id=model_or_repo,
            mode=validated_mode,
            backend=validated_backend,
            experimental_cuda=experimental_cuda,
        )
        base_url = f"http://{host}:{port}"
        console.print(
            Panel(
                f"Router URL: {base_url}\n"
                f"OpenAI Models: {base_url}/v1/models\n"
                f"Telemetry WS: ws://{host}:{port}/ws/telemetry\n"
                f"Playbook: {base_url}/book\n"
                f"Mode: {validated_mode} | Backend: {validated_backend}",
                title="Metamorphosis Server",
                border_style="cyan",
            )
        )
        uvicorn.run(fastapi_app, host=host, port=port)


@app.command("book")
def book_cmd(
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host address."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Bind TCP port."),
    ] = 8000,
    no_browser: Annotated[
        bool,
        typer.Option("--no-browser", help="Do not open the playbook URL in a browser."),
    ] = False,
) -> None:
    """Serve the interactive Metamorphosis playbook at ``/book``."""
    import uvicorn

    from metamorphosis_core.router import create_app

    fastapi_app = create_app()
    url = f"http://{host}:{port}/book"
    console.print(
        Panel(
            f"Serving Metamorphosis playbook at {url}",
            title="Metamorphosis Book",
            border_style="cyan",
        )
    )
    if not no_browser:
        webbrowser.open(url)
    uvicorn.run(fastapi_app, host=host, port=port)


if __name__ == "__main__":
    app()
