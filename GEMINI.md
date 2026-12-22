# GEMINI.md — Metamorphosis (`morph`)

## Project Mission
**Metamorphosis** (CLI: `morph`, Python package: `metamorphosis_core`, Rust crate: `morph-runtime`) is a lightweight, unified AI runtime orchestrator that coordinates modern inference backends into one execution barrier. It enables consumer GPUs (e.g., 8GB VRAM + 16GB–32GB RAM) on Windows 11/WSL2 and Linux to run 30B+ (and slower streamed 70B+) open-weight models without reinventing CUDA kernels from scratch.

## Hard Invariants (Never Violate)
1. **No Slop / No Stubs:** Never emit placeholder `TODO` bodies, fake benchmark numbers, or mocked "success" logs claiming a model loaded when it did not. If a dependency or GPU is missing, fail clearly or fall back cleanly to an explicitly labeled CPU/probe mode.
2. **No Bloated Web Frameworks:** Do NOT add Gradio, Streamlit, Chainlit, or heavy frontend build pipelines. The web HUD is static vanilla HTML/CSS/JS served by FastAPI over WebSockets.
3. **UI Aesthetic:** All web UI elements must use a minimalist **`#1F1F1F` ("Retro Black")** dark mode palette with clean, high-contrast typography and compact Material-inspired cards.
4. **Orchestrate, Don't Reinvent:** Wrap existing runtimes (`llama.cpp`, `vLLM`, `SGLang`, AirLLM-style shard streaming) behind clean adapters. Do NOT attempt to write custom CUDA/PTX kernels from scratch unless explicitly requested in a later phase.
5. **Headless & No-GPU Safe:** Every test suite and `morph probe` must pass in a CPU-only CI environment where NVML / CUDA / `llama-cpp-python` are unavailable.

## Language & Boundary Rules
- **Rust (`crates/morph-runtime`):**
  - Owns hardware probing (`nvml-wrapper` with safe CPU fallback), VRAM/RAM/NVMe tier solving, and the async `tokio` + `memmap2` ring-buffer shard prefetcher.
  - Exposes minimal, typed Python bindings via `PyO3` / `maturin`.
  - No heavy ML logic or HTTP servers inside Rust.
- **Python (`src/metamorphosis_core`):**
  - Owns the Typer CLI (`morph`), OpenAI-compatible FastAPI router (`localhost:8000/v1`), runtime adapters (`adapters/`), and hybrid AWQ+GGUF metadata packer (`hybrid_pack.py`).
  - Type hints required on all public functions. Keep dependencies minimal and optional-imported per backend (`vllm`, `llama_cpp`, `torch`).

## Repository Layout
```text
Cargo.toml
pyproject.toml
GEMINI.md
crates/
  morph-runtime/
    src/
      lib.rs          # PyO3 exports
      probe.rs        # VRAM/RAM/CPU/WSL2 hardware probe
      solver.rs       # Tier allocation solver (max-speed, balanced, max-context)
      ring_buffer.rs  # Async tokio + memmap2 shard prefetcher
src/
  metamorphosis_core/
    __init__.py
    cli.py            # morph probe | pack | run | serve
    router.py         # FastAPI OpenAI-compatible server + /ws/telemetry
    hybrid_pack.py    # AWQ activation-scale sidecar + GGUF recipe generator
    adapters/
      base.py
      llamacpp_adapter.py
      vllm_adapter.py
      airllm_stream.py
    ui/
      index.html
      style.css
      app.js
tests/
  test_solver.py
  test_router.py
.github/workflows/ci.yml
