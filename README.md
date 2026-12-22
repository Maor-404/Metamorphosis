# Metamorphosis (`morph`)

**Metamorphosis** (`morph`) is a lightweight, unified AI runtime orchestrator that coordinates modern open-weight inference engines behind a single execution barrier. It enables consumer GPUs (for example, 8GB–16GB VRAM paired with 16GB–32GB system RAM) on Windows 11/WSL2 and Linux to run 30B+ models—and slower streamed 70B+ models—without locking you into one runtime or inventing fake benchmark numbers.

Rather than reinventing every backend from scratch, `morph` probes your real hardware, runs real RAM/disk micro-benchmarks, solves a VRAM/RAM/NVMe tier allocation plan, and orchestrates:

- **Hugging Face `transformers` (v5.x)** — unified ecosystem loading with explicit `device_map` / `max_memory` planning
- **`llama.cpp`** — cross-hardware GGUF and hybrid AWQ+GGUF inference with smooth CPU/RAM offloading
- **`ExLlamaV3`** — high-efficiency EXL3 / QTIP quantization for single-GPU quality
- **`KTransformers`** — heterogeneous MoE expert deferral across GPU and host CPU/RAM
- **`vLLM` & `SGLang`** — optional high-throughput serving paired with RAM-clamped **`LMCache MP`** / **`SGLang HiCache`** KV-cache offloading (with optional SSD L3 spillover)
- **AirLLM-style NVMe shard streaming** — cold-layer streaming backed by the Rust `tokio` + `memmap2` ring-buffer prefetcher
- **Opt-in experimental CUDA track (`--experimental-cuda`)** — early-stage batch-1 fused AWQ INT4 GEMV (`morph_awq_gemv.cu`) and symmetric per-group Q8 KV-cache quantization (`morph_kv_quant.cu`) kernels under `kernels/experimental_cuda/`

Every test suite, CLI probe, and dry-run plan works cleanly on headless CPU-only hosts where NVML, CUDA, `nvcc`, or optional ML libraries are unavailable.

---

## Architecture

```mermaid
flowchart TD
    subgraph Surface["CLI, SDK & Web Surface (FastAPI)"]
        CLI["morph CLI (Typer + Rich)<br/>probe | bench | plan | pack | run | serve | book"]
        SDK["Python SDK<br/>metamorphosis_core"]
        API["OpenAI-Compatible Router<br/>/v1/models · /v1/chat/completions · /api/status · /api/plan"]
        HUD["/ — Retro Black Telemetry HUD (#1F1F1F)<br/>+ /ws/telemetry (WebSocket)"]
        BOOK["/book — Offline Interactive Book<br/>AI & Generative LLMs for Idiots"]
    end

    subgraph Adapters["Python Runtime Adapters (lazy optional imports)"]
        A1["transformers · llamacpp · exllamav3"]
        A2["ktransformers · vllm · sglang · airllm_stream"]
        AUX["hybrid_pack.py (AWQ+GGUF / EXL3 / MXFP4)<br/>kv_offload.py (LMCache MP / SGLang HiCache)"]
    end

    subgraph Core["Systems & Opt-In Kernel Layer"]
        RUST["Rust crate: morph-runtime (PyO3 _morph_runtime)<br/>probe · bench · solver · ring_buffer (tokio + memmap2)"]
        FALLBACK["Pure-Python fallback<br/>_native_fallback.py"]
        CUDA["Opt-in: kernels/experimental_cuda/<br/>morph_kv_quant.cu · morph_awq_gemv.cu<br/>(gated by --experimental-cuda / MORPH_EXPERIMENTAL_CUDA=1)"]
    end

    CLI --> SDK
    API --> SDK
    HUD --> API
    BOOK --> API
    SDK --> A1
    SDK --> A2
    SDK --> AUX
    SDK --> RUST
    RUST -. "if extension unavailable" .-> FALLBACK
    SDK -. "opt-in only" .-> CUDA
```

### Core Boundaries

- **Rust (`crates/morph-runtime`):** Hardware probing (`probe.rs`), real RAM copy and sequential disk read micro-benchmarks (`bench.rs`), VRAM/RAM/NVMe tier allocation solving (`solver.rs`), and the async `tokio` + `memmap2` shard ring-buffer prefetcher (`ring_buffer.rs`), exposed to Python via PyO3 (`_morph_runtime`) with a pure-Python fallback (`_native_fallback.py`).
- **Python (`src/metamorphosis_core`):** Typer CLI (`cli.py`), public SDK (`__init__.py`), FastAPI OpenAI-compatible router and WebSocket telemetry server (`router.py`), hybrid quantization recipe generator (`hybrid_pack.py`), RAM-clamped KV offload config builder (`kv_offload.py`), lazy-loaded backend adapters (`adapters/`), and static offline web assets (`ui/`, `book/`).
- **Opt-in CUDA (`kernels/experimental_cuda/`):** Strictly disabled by default. Enable explicitly via `--experimental-cuda`, `MORPH_EXPERIMENTAL_CUDA=1`, or `enabled=True`. When CUDA, `nvcc`, or the compiled shared library is absent, calls emit a `RuntimeWarning` and fall back honestly to exact reference math with `elapsed_ms=None`.

---

## Install from PyPI

```bash
pip install metamorphosis-core            # core (CLI + SDK + native Rust probe/solver)
pip install "metamorphosis-core[llamacpp]" # add a backend extra: hf, llamacpp, exl3, ktransformers, vllm, sglang, lmcache
```

```python
import metamorphosis_core as morph
print(morph.probe())
```

Prebuilt abi3 wheels (Python 3.11+) are published for Linux x86_64/aarch64, macOS and Windows; other platforms build from the sdist (requires Rust).

## Quickstart

Requires **Python 3.11+**. Installing the Rust toolchain and `maturin` compiles the native `_morph_runtime` extension; without it, the package still runs via `_native_fallback.py`.

### 1. Install Core (Lightweight, No GPU/PyTorch Required)

Using [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

Using `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. Install Optional Backend Extras

Install only the runtimes you actually plan to use (all backend packages are imported lazily):

| Extra | Included Packages | `uv` Command | `pip` Command |
| --- | --- | --- | --- |
| `hf` | `transformers>=5.0`, `accelerate>=1.0`, `torch>=2.4`, `bitsandbytes>=0.44`, `safetensors>=0.4` | `uv pip install -e ".[hf]"` | `pip install -e ".[hf]"` |
| `llamacpp` | `llama-cpp-python>=0.3` | `uv pip install -e ".[llamacpp]"` | `pip install -e ".[llamacpp]"` |
| `exl3` | `exllamav3` | `uv pip install -e ".[exl3]"` | `pip install -e ".[exl3]"` |
| `ktransformers` | `ktransformers` | `uv pip install -e ".[ktransformers]"` | `pip install -e ".[ktransformers]"` |
| `vllm` | `vllm>=0.6` | `uv pip install -e ".[vllm]"` | `pip install -e ".[vllm]"` |
| `sglang` | `sglang>=0.4` | `uv pip install -e ".[sglang]"` | `pip install -e ".[sglang]"` |
| `lmcache` | `lmcache` | `uv pip install -e ".[lmcache]"` | `pip install -e ".[lmcache]"` |
| `notebook` | `jupyter>=1.0`, `nbformat>=5.10` | `uv pip install -e ".[notebook]"` | `pip install -e ".[notebook]"` |
| `dev` | `pytest>=8.0`, `pytest-asyncio>=0.24`, `ruff>=0.6`, `mypy>=1.12` | `uv pip install -e ".[dev]"` | `pip install -e ".[dev]"` |

Combine extras as needed, for example:

```bash
uv pip install -e ".[hf,llamacpp,notebook,dev]"
```

### 3. Build the Native Rust Runtime (`maturin develop`)

If you edit `crates/morph-runtime` or want to rebuild `_morph_runtime` directly inside your active virtualenv:

```bash
maturin develop
cargo test --workspace
```

### 4. Optionally Compile Experimental CUDA Kernels

On CUDA-capable machines with `nvcc` installed, build `kernels/experimental_cuda/build/libmorph_experimental_cuda.so`:

```bash
python3 kernels/experimental_cuda/build_cuda.py
```

On CPU-only hosts without `nvcc`, the script exits cleanly with status `0` and prints a structured JSON report with `"status": "cuda_unavailable"`.

---

## CLI Reference

Both `morph` and `metamorphosis` invoke the same Typer CLI entrypoint.

| Command | Purpose | Key Options |
| --- | --- | --- |
| `morph probe` | Probe CPU, SIMD flags (AVX2/AVX-512), RAM, OS/WSL2, GPU/VRAM, CUDA CC, and native FP4 support. | `--json` |
| `morph bench` | Run real RAM copy (`GB/s`) and sequential disk read (`MB/s`) micro-benchmarks. | `--json` |
| `morph plan PARAMS_B` | Solve VRAM Hot / Pinned RAM Warm / NVMe Cold tier allocation for a model on this host. | `--layers` (required), `--attn-layers`, `--hidden-size`, `--arch [dense\|moe\|hybrid-ssm-moe]`, `--active-params`, `--format [gguf\|exl3\|mxfp4\|safetensors\|hybrid-awq-gguf\|hf-transformers]`, `--mode [max-speed\|balanced\|max-context]`, `--draft-mb`, `--name`, `--json` |
| `morph pack MODEL_OR_REPO` | Write `awq_scales.meta.json` and a reproducible quantization recipe (runs the external tool only with `--execute` if found on `PATH`). | `--preset [hybrid-awq-gguf\|exl3\|mxfp4]`, `--target-vram` (default `8.0` GiB), `--output-dir`, `--execute`, `--json` |
| `morph run MODEL_OR_REPO` | Solve tier allocation, build an adapter load plan, and run (or `--dry-run`) inference honestly reporting availability and measured `tok/s`. | `--backend [auto\|transformers\|llamacpp\|exllamav3\|ktransformers\|vllm\|sglang\|airllm_stream]`, `--mode`, `--params-b`, `--layers` (default `48`), `--attn-layers`, `--arch`, `--experimental-cuda`, `--prompt`, `--dry-run`, `--json` |
| `morph serve [MODEL_OR_REPO]` | Start the FastAPI OpenAI-compatible router (`/v1`), Retro Black HUD (`/`), interactive book (`/book`), and `/ws/telemetry`. | `--mode`, `--backend`, `--experimental-cuda`, `--host` (default `127.0.0.1`), `--port` (default `8000`) |
| `morph book` | Serve the offline interactive playbook (**"AI & Generative LLMs for Idiots"**) at `/book`. | `--host` (default `127.0.0.1`), `--port` (default `8000`), `--no-browser` |

### Common CLI Examples

```bash
# Inspect hardware and measure real RAM/disk bandwidth
morph probe
morph bench

# Compare a 30B Hybrid Mamba-Transformer MoE (6 attention layers out of 52)
morph plan 30 --layers 52 --attn-layers 6 --arch hybrid-ssm-moe --active-params 3.0 --format gguf --mode balanced

# Inspect a 70B Dense plan (shows honest NVMe spill warnings on consumer VRAM)
morph plan 70 --layers 80 --arch dense --format gguf --mode balanced

# Write an AWQ+GGUF hybrid quantization sidecar recipe
morph pack ./models/my-30b-model --preset hybrid-awq-gguf --target-vram 8.0 --output-dir ./recipes

# Dry-run adapter load planning with opt-in experimental CUDA inspection
morph run my-30b-moe --backend auto --arch moe --params-b 30 --experimental-cuda --dry-run

# Launch the OpenAI-compatible server + Retro Black HUD + /book
morph serve my-30b-moe --mode balanced --backend auto --host 127.0.0.1 --port 8000

# Open the offline interactive book directly
morph book --no-browser
```

---

## Python SDK Example

```python
import tempfile
import metamorphosis_core as morph

# 1. Hardware probe & real micro-benchmarks
hw = morph.probe()
perf = morph.bench()
print(hw["probe_mode"], f"RAM: {perf['ram_copy_gbps']:.2f} GB/s", f"Disk: {perf['disk_seq_read_mbps']:.2f} MB/s")

# 2. Tier allocation solver (note: attention_layers slashes KV-cache VRAM on hybrid SSM models)
tier_plan = morph.plan(
    "my-30b-hybrid",
    layers=52,
    attention_layers=6,
    arch="hybrid-ssm-moe",
    active_params_b=3.0,
    fmt="gguf",
    mode="balanced",
    hw=hw,
)
print(
    f"VRAM: {tier_plan['vram_layers']} | "
    f"RAM: {tier_plan['pinned_ram_layers']} | "
    f"NVMe: {tier_plan['nvme_stream_layers']}"
)

# 3. Inspect adapters and build a dry-run load plan without downloading weights
print("Adapters:", [item["name"] for item in morph.list_adapters()])
adapter = morph.get_adapter("llamacpp")
load_plan = adapter.build_load_plan("my-30b-hybrid", tier_plan)

# 4. Write a reproducible hybrid quantization sidecar recipe
with tempfile.TemporaryDirectory() as tmpdir:
    recipe = morph.pack_hybrid(
        "my-30b-hybrid",
        preset="hybrid-awq-gguf",
        target_vram_gb=8.0,
        output_dir=tmpdir,
        execute=False,
        hw=hw,
    )
    print("Sidecar:", recipe["sidecar_path"], "Status:", recipe["status"])

# 5. Generate a RAM-clamped KV-cache offload config (LMCache MP or SGLang HiCache)
kv_cfg = morph.build_kv_offload_config(tier_plan, hw=hw, engine="lmcache")
print("Max CPU KV GiB:", kv_cfg["max_local_cpu_size_gb"])

# 6. Check opt-in experimental CUDA status (disabled unless enabled=True or MORPH_EXPERIMENTAL_CUDA=1)
print("Experimental CUDA:", morph.experimental_cuda_status()["status"])
```

---

## Honest Consumer-GPU Expectations

Metamorphosis never publishes synthetic or fabricated `tok/s` benchmarks. Real speed depends on your exact GPU memory bandwidth, PCIe link, system RAM speed, NVMe throughput, quantization format, and context length—which is why `morph bench` measures your host and `morph run` reports `measured_tokens_per_sec` only when a backend genuinely generates tokens.

| Model Class | Typical Memory Behavior on 8GB–16GB VRAM + 16GB–32GB RAM | Practical Expectation |
| --- | --- | --- |
| **30B MoE (~3B active)** | Hot layers and attention stay in VRAM while cold routed experts spill to pinned RAM (e.g., via `llama.cpp` or `KTransformers`). | Most interactive 30B experience on consumer hardware because only ~3B parameters execute per token. |
| **30B Hybrid Mamba-Transformer** | Most layers use constant-memory O(1) recurrent SSM state instead of growing KV caches. Passing `--attn-layers` prevents the solver from over-allocating KV-cache VRAM. | Noticeably longer contexts and more GPU-resident layers compared to a full-attention 30B model. |
| **70B Dense (NVMe streamed)** | Weights exceed VRAM and often system RAM, triggering cold NVMe shard streaming (`nvme_stream_layers > 0`) via the ring-buffer prefetcher or AirLLM-style streaming. | Functional, but much slower than VRAM-resident models because disk/PCIe I/O dominates every token. Best for batch jobs, testing, and deep verification passes. |

> **Windows 11 + WSL2 Tip:** Keep your model weights, shards, and KV-cache swap directories inside the **WSL2 Linux filesystem** (for example `/home/<you>/models/...`) instead of `/mnt/c/...`. Crossing the Windows-to-Linux 9P filesystem bridge severely degrades `mmap` and sequential shard streaming throughput.

---

## Retro Black HUD, Interactive Book & Quickstart Notebook

- **Retro Black Telemetry HUD (`/`):** Running `morph serve` serves a zero-framework, zero-CDN static dashboard styled in `#1F1F1F` Retro Black with live `/ws/telemetry` updates, VRAM/RAM/NVMe tier bars, warning banners when NVMe streaming is active, on-demand `morph bench` triggering, interactive `/api/plan` preview/apply controls, experimental CUDA status, and the adapter availability matrix.
- **Interactive Digital Book (`/book` or `morph book`):** Ships completely offline inside `src/metamorphosis_core/book/` with **zero external CDNs, accounts, or tracking**—**"AI & Generative LLMs for Idiots"**. Includes 6 hands-on interactive chapters (Next-Token Temperature Lab, Dense vs MoE vs Hybrid SSM Explorer, VRAM/RAM/NVMe Tier Calculator, Quantization Pizza-Slice Visualizer, KV-Cache & SSM Savings Estimator, and Engine Picker with copyable commands) plus a 6-question Self-Check Quiz.
- **Quickstart Notebook:** Open [`notebooks/01_metamorphosis_quickstart.ipynb`](notebooks/01_metamorphosis_quickstart.ipynb) locally (with `.[notebook]`) or in Google Colab to walk through `probe()`, `bench()`, comparing 30B MoE / 30B Hybrid SSM / 70B Dense plans, inspecting `transformers` and `exllamav3` load plans, `pack_hybrid()`, `build_kv_offload_config()`, and `experimental_cuda_status()`.

---

## Router Endpoints

When running `morph serve`, the FastAPI app exposes:

- `GET /` — Retro Black Telemetry HUD
- `GET /book` — Offline interactive book ("AI & Generative LLMs for Idiots")
- `GET /v1/models` — OpenAI-compatible model listing
- `POST /v1/chat/completions` — OpenAI-compatible chat completions (supports SSE streaming with `"stream": true`)
- `GET /api/status` (`?run_bench=true`) — Live hardware, benchmark, tier plan, adapter matrix, experimental CUDA status, and UI/book availability
- `POST /api/plan` — Preview (`"apply": false`) or apply (`"apply": true`) a tier allocation plan
- `WS /ws/telemetry` — Live JSON telemetry stream pushed every second

---

## FAQ

### 1. Why do you call it Metamorphosis?
Because it reshapes and combines multiple separate inference libraries (`llama.cpp`, Hugging Face `transformers`, `ExLlamaV3`, `KTransformers`, `vLLM`, `SGLang`, and AirLLM-style shard streaming) into one unified, innovative execution framework. Oh, and also because of **Jevil from *Deltarune*** ("METAMORPHOSIS!").

### 2. Can this really run a 70B model on an 8GB GPU?
Yes, by spilling cold layers into pinned RAM and NVMe streaming—though it will be slow compared to a datacenter card. It is best suited for batch jobs, testing, or deep verification passes, while 30B MoE models (like ~3B active) stay much more interactive.

### 3. Do I need to install PyTorch, vLLM, llama.cpp, and ExLlamaV3 all at once?
No. Core Metamorphosis installs only lightweight dependencies and uses lazy optional imports, so you install only the backend extras you actually want (`uv pip install -e ".[hf]"`, `".[llamacpp]"`, `".[exl3]"`, etc.).

### 4. Why use Rust for the core instead of keeping everything in Python?
Hardware probing, real memory/disk micro-benchmarking, tier solving, and async `mmap` shard prefetching don't want Python's GIL or garbage-collection pauses in the hot path. Rust handles the systems barrier cleanly while Python orchestrates the CLI, API router, and ML adapters.

### 5. Why are there experimental CUDA kernels if Metamorphosis already wraps existing engines?
Stable inference uses proven engines so you get immediate reliability. The opt-in `kernels/experimental_cuda/` track (`--experimental-cuda`) is an early playground for batch-1 fused AWQ GEMV and Q8 KV-cache kernels where saving raw VRAM round-trips matters most on consumer cards.

### 6. Should I run this on native Linux or Windows 11 + WSL2?
Both work. Native Linux gives the cleanest `mmap` and NVMe throughput with zero virtualization layer, while Windows 11 + WSL2 (with CUDA passthrough) runs smoothly as long as your model files live inside the Linux filesystem (`/home/...`) rather than across the slow `/mnt/c` bridge.

### 7. GGUF vs EXL3 vs MXFP4 — which format should I pick?
Use **MXFP4/NVFP4** if you have a Blackwell-class GPU (RTX 50-series+) for hardware-accelerated 4-bit speed; use **EXL3** when squeezing maximum quality into a single consumer GPU; use **GGUF / Hybrid AWQ+GGUF** for maximum cross-hardware compatibility and smooth CPU/RAM offloading.

### 8. Why does the solver ask about Mamba/SSM attention layers?
Hybrid Mamba-Transformer models replace most standard attention layers with constant-memory O(1) recurrent states. Telling `morph plan` how many attention layers a model actually has prevents it from over-allocating KV-cache VRAM and unlocks longer contexts or extra GPU layers.

### 9. Is the interactive book actually free?
Yes. It ships offline right inside the repo at `/book` (or run `morph book`) with no accounts, paywalls, or external tracking.

### 10. Does this let me run a 405B model at 120 tokens/sec on a 2012 toaster?
...I give up. Go read Chapter 3 of `morph book`.

---

## License

MIT
