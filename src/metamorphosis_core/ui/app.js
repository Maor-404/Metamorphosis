"use strict";

(() => {
  const BACKEND_LABELS = {
    transformers: "transformers",
    llamacpp: "llama.cpp",
    exllamav3: "ExLlamaV3",
    ktransformers: "KTransformers",
    vllm: "vLLM",
    sglang: "SGLang",
    airllm_stream: "AirLLM Stream",
  };

  const MODEL_PRESETS = {
    "8b-dense": {
      name: "llama-3-8b-dense",
      total_params_b: 8,
      layer_count: 32,
      attention_layer_count: "",
      arch: "dense",
      active_params_b: "",
      format: "gguf",
      mode: "balanced",
      draft_model_mb: 0,
    },
    "30b-moe": {
      name: "qwen3-30b-a3b",
      total_params_b: 30,
      layer_count: 48,
      attention_layer_count: "",
      arch: "moe",
      active_params_b: 3,
      format: "mxfp4",
      mode: "balanced",
      draft_model_mb: 0,
    },
    "30b-hybrid": {
      name: "hybrid-30b-ssm-moe",
      total_params_b: 30,
      layer_count: 52,
      attention_layer_count: 6,
      arch: "hybrid-ssm-moe",
      active_params_b: 3,
      format: "gguf",
      mode: "balanced",
      draft_model_mb: 0,
    },
    "70b-dense": {
      name: "llama-70b-dense",
      total_params_b: 70,
      layer_count: 80,
      attention_layer_count: "",
      arch: "dense",
      active_params_b: "",
      format: "gguf",
      mode: "balanced",
      draft_model_mb: 0,
    },
  };

  const POLL_INTERVAL_MS = 5000;
  const WS_BASE_DELAY_MS = 1000;
  const WS_MAX_DELAY_MS = 30000;

  const state = {
    status: null,
    adaptersByName: new Map(),
    ws: null,
    wsReconnectTimer: null,
    wsRetryDelay: WS_BASE_DELAY_MS,
    pollTimer: null,
    autoPreviewTimer: null,
    formSyncedOnce: false,
  };

  function byId(id) {
    return document.getElementById(id);
  }

  function formatBytes(rawBytes) {
    if (typeof rawBytes !== "number" || !Number.isFinite(rawBytes) || rawBytes < 0) {
      return "0 B";
    }
    if (rawBytes === 0) {
      return "0 B";
    }
    const units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let value = rawBytes;
    let unitIndex = 0;
    while (value >= 1024 && unitIndex < units.length - 1) {
      value /= 1024;
      unitIndex += 1;
    }
    const decimals = unitIndex === 0 ? 0 : value >= 100 ? 1 : value >= 10 ? 1 : 2;
    return `${value.toFixed(decimals)} ${units[unitIndex]}`;
  }

  function formatNumber(value, decimals) {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      return "—";
    }
    return value.toFixed(decimals);
  }

  function formatContext(tokens) {
    if (typeof tokens !== "number" || !Number.isFinite(tokens) || tokens <= 0) {
      return "—";
    }
    if (tokens >= 1024 && tokens % 1024 === 0) {
      return `${tokens / 1024}K tokens`;
    }
    return `${tokens.toLocaleString()} tokens`;
  }

  function formatBackendLabel(name) {
    if (!name) {
      return "Unknown";
    }
    const normalized = String(name).trim().toLowerCase().replace(/-/g, "_");
    return BACKEND_LABELS[normalized] || normalized;
  }

  function clampPercent(pct) {
    if (!Number.isFinite(pct)) {
      return 0;
    }
    return Math.max(0, Math.min(100, pct));
  }

  function computeTierPercentages(plan) {
    const totalLayers = Number(plan.total_layers) || 0;
    const vramLayers = Number(plan.vram_layers) || 0;
    const ramLayers = Number(plan.pinned_ram_layers) || 0;
    const nvmeLayers = Number(plan.nvme_stream_layers) || 0;

    if (totalLayers > 0) {
      return {
        vram: clampPercent((vramLayers / totalLayers) * 100),
        ram: clampPercent((ramLayers / totalLayers) * 100),
        nvme: clampPercent((nvmeLayers / totalLayers) * 100),
      };
    }

    const vramBytes = Number(plan.vram_weights_bytes) || 0;
    const ramBytes = Number(plan.pinned_ram_weights_bytes) || 0;
    const nvmeBytes = Number(plan.nvme_weights_bytes) || 0;
    const totalBytes = vramBytes + ramBytes + nvmeBytes;
    if (totalBytes > 0) {
      return {
        vram: clampPercent((vramBytes / totalBytes) * 100),
        ram: clampPercent((ramBytes / totalBytes) * 100),
        nvme: clampPercent((nvmeBytes / totalBytes) * 100),
      };
    }

    return { vram: 0, ram: 0, nvme: 0 };
  }

  function setText(id, text) {
    const el = byId(id);
    if (el) {
      el.textContent = text;
    }
  }

  function setConnectionState(kind, label) {
    const pill = byId("ws-indicator");
    const textEl = byId("ws-label");
    if (!pill || !textEl) {
      return;
    }
    pill.classList.remove("ws-live", "ws-reconnecting", "ws-polling");
    if (kind === "live") {
      pill.classList.add("ws-live");
    } else if (kind === "polling") {
      pill.classList.add("ws-polling");
    } else {
      pill.classList.add("ws-reconnecting");
    }
    textEl.textContent = label;
  }

  function makeElement(tag, className, textContent) {
    const el = document.createElement(tag);
    if (className) {
      el.className = className;
    }
    if (textContent !== undefined) {
      el.textContent = textContent;
    }
    return el;
  }

  function renderWarningBanner(tierPlan, topWarnings) {
    const banner = byId("warning-banner");
    const titleEl = byId("warning-title");
    const listEl = byId("warning-list");
    if (!banner || !titleEl || !listEl) {
      return;
    }

    const nvmeLayers = Number(tierPlan.nvme_stream_layers) || 0;
    const totalLayers = Number(tierPlan.total_layers) || 0;
    const combined = [];
    const seen = new Set();

    const sourceWarnings = Array.isArray(tierPlan.warnings) && tierPlan.warnings.length > 0
      ? tierPlan.warnings
      : Array.isArray(topWarnings)
        ? topWarnings
        : [];

    for (const item of sourceWarnings) {
      const text = String(item || "").trim();
      if (text && !seen.has(text)) {
        seen.add(text);
        combined.push(text);
      }
    }

    if (nvmeLayers > 0 && combined.length === 0) {
      combined.push(
        `Slow NVMe shard streaming required: ${nvmeLayers}/${totalLayers} layers spill past VRAM and system RAM.`
      );
    }

    if (nvmeLayers === 0 && combined.length === 0) {
      banner.hidden = true;
      banner.classList.remove("severity-nvme");
      listEl.replaceChildren();
      return;
    }

    banner.hidden = false;
    if (nvmeLayers > 0) {
      banner.classList.add("severity-nvme");
      titleEl.textContent = `Slow NVMe Shard Streaming Active (${nvmeLayers}/${totalLayers} layers)`;
    } else {
      banner.classList.remove("severity-nvme");
      titleEl.textContent = `Runtime Plan Warnings (${combined.length})`;
    }

    const items = combined.map((msg) => makeElement("li", "", msg));
    listEl.replaceChildren(...items);
  }

  function renderStatusBadges(payload, hw, tierPlan) {
    const activeBackendRaw = payload.active_backend || tierPlan.recommended_backend || "";
    const activeBackendLabel = formatBackendLabel(activeBackendRaw);
    const adapterInfo = state.adaptersByName.get(
      String(activeBackendRaw).trim().toLowerCase().replace(/-/g, "_")
    );
    const isCpuOnly = hw.probe_mode === "cpu_only" || !hw.gpu_available;
    const isAdapterUnavailable = adapterInfo ? !adapterInfo.available : false;

    const runtimeEl = byId("badge-runtime");
    const runtimeSubEl = byId("badge-runtime-sub");
    if (runtimeEl && runtimeSubEl) {
      runtimeEl.classList.remove("accent-green", "accent-amber", "accent-blue");
      if (isCpuOnly || isAdapterUnavailable) {
        runtimeEl.textContent = "Probe Mode";
        runtimeEl.classList.add("accent-amber");
        const reason = isCpuOnly ? "cpu_only" : "backend unavailable";
        runtimeSubEl.textContent = `target: ${activeBackendLabel} (${reason})`;
      } else {
        runtimeEl.textContent = activeBackendLabel;
        runtimeEl.classList.add("accent-green");
        runtimeSubEl.textContent = adapterInfo ? "adapter ready" : `backend: ${activeBackendRaw}`;
      }
    }

    const fp4Supported = Boolean(
      typeof payload.supports_native_fp4 === "boolean"
        ? payload.supports_native_fp4
        : tierPlan.supports_native_fp4 ?? hw.supports_native_fp4
    );
    const fp4El = byId("badge-fp4");
    const fp4SubEl = byId("badge-fp4-sub");
    if (fp4El && fp4SubEl) {
      fp4El.classList.remove("accent-green", "accent-amber", "accent-blue");
      if (fp4Supported) {
        fp4El.textContent = "Blackwell FP4";
        fp4El.classList.add("accent-green");
      } else {
        fp4El.textContent = "Standard Precision";
      }
      const quant = tierPlan.recommended_quant || "—";
      const cc = hw.cuda_compute_capability ? `CC ${hw.cuda_compute_capability}` : "no CUDA CC";
      fp4SubEl.textContent = `quant: ${quant} · ${cc}`;
    }

    const cuda = payload.experimental_cuda || {};
    const cudaStatus = String(cuda.status || "disabled");
    const cudaPill = byId("badge-cuda-pill");
    const cudaSub = byId("badge-cuda-sub");
    if (cudaPill && cudaSub) {
      cudaPill.className = "status-pill mono";
      if (cudaStatus === "ready") {
        cudaPill.classList.add("status-ok");
      } else if (cudaStatus === "not_compiled" || cudaStatus === "cuda_unavailable") {
        cudaPill.classList.add("status-warn");
      } else {
        cudaPill.classList.add("status-neutral");
      }
      cudaPill.textContent = cudaStatus;
      cudaPill.title = String(cuda.message || "");
      cudaSub.textContent = cuda.message
        ? String(cuda.message)
        : `env: ${cuda.env_var || "MORPH_EXPERIMENTAL_CUDA"}`;
    }

    const kvQuant = payload.kv_cache_quant || tierPlan.kv_cache_quant || "—";
    setText("badge-kv", String(kvQuant));
    setText("badge-kv-sub", `context: ${formatContext(Number(tierPlan.target_context_tokens))}`);
  }

  function renderTierAllocation(tierPlan) {
    const modelName = tierPlan.model_name || "—";
    const arch = tierPlan.arch || "—";
    const fmt = tierPlan.format || "—";
    const mode = tierPlan.mode || "—";
    const totalLayers = Number(tierPlan.total_layers) || 0;
    const attnLayers = Number(tierPlan.attention_layer_count) || 0;
    const ssmLayers = Number(tierPlan.ssm_layer_count) || 0;

    const vramLayers = Number(tierPlan.vram_layers) || 0;
    const ramLayers = Number(tierPlan.pinned_ram_layers) || 0;
    const nvmeLayers = Number(tierPlan.nvme_stream_layers) || 0;

    setText(
      "tier-subtitle",
      `${modelName} · ${totalLayers} total layers · target ${formatContext(Number(tierPlan.target_context_tokens))}`
    );
    setText("tier-arch-tag", String(arch));
    setText("tier-format-tag", String(fmt));
    setText("tier-mode-tag", String(mode));
    setText("legend-layer-split", `${attnLayers} attn · ${ssmLayers} ssm`);

    const pct = computeTierPercentages(tierPlan);
    const stackVram = byId("stack-vram");
    const stackRam = byId("stack-ram");
    const stackNvme = byId("stack-nvme");
    if (stackVram) stackVram.style.width = `${pct.vram.toFixed(2)}%`;
    if (stackRam) stackRam.style.width = `${pct.ram.toFixed(2)}%`;
    if (stackNvme) stackNvme.style.width = `${pct.nvme.toFixed(2)}%`;

    setText("legend-vram", `${pct.vram.toFixed(1)}%`);
    setText("legend-ram", `${pct.ram.toFixed(1)}%`);
    setText("legend-nvme", `${pct.nvme.toFixed(1)}%`);

    setText("tier-vram-layers", `${vramLayers}/${totalLayers} layers`);
    setText("tier-ram-layers", `${ramLayers}/${totalLayers} layers`);
    setText("tier-nvme-layers", `${nvmeLayers}/${totalLayers} layers`);

    const barVram = byId("bar-vram");
    const barRam = byId("bar-ram");
    const barNvme = byId("bar-nvme");
    if (barVram) barVram.style.width = `${pct.vram.toFixed(2)}%`;
    if (barRam) barRam.style.width = `${pct.ram.toFixed(2)}%`;
    if (barNvme) barNvme.style.width = `${pct.nvme.toFixed(2)}%`;

    setText("tier-vram-bytes", `${formatBytes(Number(tierPlan.vram_weights_bytes))} weights`);
    setText("tier-vram-budget", `budget: ${formatBytes(Number(tierPlan.vram_budget_bytes))}`);

    setText("tier-ram-bytes", `${formatBytes(Number(tierPlan.pinned_ram_weights_bytes))} weights`);
    setText("tier-ram-budget", `budget: ${formatBytes(Number(tierPlan.ram_budget_bytes))}`);

    setText("tier-nvme-bytes", `${formatBytes(Number(tierPlan.nvme_weights_bytes))} weights`);
    setText(
      "tier-nvme-note",
      nvmeLayers > 0 ? "slow disk-bound streaming" : "no shard spill"
    );

    setText("mem-kv", formatBytes(Number(tierPlan.kv_cache_bytes)));
    setText("mem-ssm", formatBytes(Number(tierPlan.ssm_state_bytes)));
    setText("mem-draft", formatBytes(Number(tierPlan.draft_reservation_bytes)));
    setText("mem-quant", String(tierPlan.recommended_quant || "—"));
    setText("mem-backend", formatBackendLabel(tierPlan.recommended_backend));
  }

  function renderMetrics(payload) {
    const hitRateRaw = payload.prefetch_hit_rate;
    const hitHero = byId("metric-hit-rate");
    const hitBar = byId("bar-hit-rate");
    const hitDetail = byId("metric-hit-detail");
    const rb = payload.ring_buffer_stats;

    if (hitHero && hitBar && hitDetail) {
      if (typeof hitRateRaw === "number" && Number.isFinite(hitRateRaw)) {
        const pct = clampPercent(hitRateRaw * 100);
        hitHero.textContent = `${pct.toFixed(1)}%`;
        hitHero.classList.remove("is-na");
        hitBar.style.width = `${pct.toFixed(1)}%`;
        if (rb && typeof rb === "object") {
          hitDetail.textContent =
            `hits: ${rb.hits ?? 0} · misses: ${rb.misses ?? 0} · ` +
            `prefetched: ${formatBytes(Number(rb.prefetched_bytes) || 0)} · ` +
            `window: ${rb.window_size ?? 0} · shards: ${rb.shard_count ?? 0}`;
        } else {
          hitDetail.textContent = "Measured from active ShardRingBuffer stream.";
        }
      } else {
        hitHero.textContent = "N/A — no shard stream yet";
        hitHero.classList.add("is-na");
        hitBar.style.width = "0%";
        hitDetail.textContent = "No NVMe ring-buffer stream recorded yet.";
      }
    }

    const tpsRaw = payload.measured_tokens_per_sec;
    const tpsHero = byId("metric-tps");
    const tpsDetail = byId("metric-tps-detail");
    if (tpsHero && tpsDetail) {
      if (typeof tpsRaw === "number" && Number.isFinite(tpsRaw)) {
        tpsHero.textContent = `${tpsRaw.toFixed(2)} tok/s`;
        tpsHero.classList.remove("is-na");
        tpsDetail.textContent = "Last real measured completion throughput.";
      } else {
        tpsHero.textContent = "N/A — Probe Mode";
        tpsHero.classList.add("is-na");
        tpsDetail.textContent =
          "Displays only real measured generation throughput; never estimated or fabricated.";
      }
    }
  }

  function renderHardware(hw) {
    setText("hw-probe-mode", String(hw.probe_mode || "—"));
    setText("hw-cpu", String(hw.cpu_brand || "—"));
    setText(
      "hw-cores",
      `${hw.physical_cores ?? "—"} physical / ${hw.logical_cores ?? "—"} logical`
    );

    const simdEl = byId("hw-simd");
    if (simdEl) {
      const avx2 = makeElement(
        "span",
        hw.avx2 ? "chip chip-on" : "chip",
        hw.avx2 ? "AVX2: on" : "AVX2: off"
      );
      const avx512 = makeElement(
        "span",
        hw.avx512 ? "chip chip-on" : "chip",
        hw.avx512 ? "AVX-512: on" : "AVX-512: off"
      );
      simdEl.replaceChildren(avx2, avx512);
    }

    setText(
      "hw-ram",
      `${formatBytes(Number(hw.available_ram_bytes))} / ${formatBytes(Number(hw.total_ram_bytes))}`
    );

    const osEl = byId("hw-os");
    if (osEl) {
      const osLabel = String(hw.os_name || "—");
      if (hw.is_wsl2) {
        osEl.replaceChildren(
          document.createTextNode(`${osLabel} `),
          makeElement("span", "chip chip-warn", "WSL2")
        );
      } else {
        osEl.textContent = osLabel;
      }
    }

    setText("hw-gpu", hw.gpu_available && hw.gpu_name ? String(hw.gpu_name) : "None detected");
    setText(
      "hw-vram",
      hw.gpu_available
        ? `${formatBytes(Number(hw.vram_free_bytes))} / ${formatBytes(Number(hw.vram_total_bytes))}`
        : "0 B / 0 B"
    );
    setText(
      "hw-cuda-cc",
      hw.cuda_compute_capability ? String(hw.cuda_compute_capability) : "N/A"
    );
  }

  function renderBench(bench) {
    if (!bench || typeof bench !== "object") {
      setText("bench-ram", "Not run");
      setText("bench-ram-sub", "awaiting run");
      setText("bench-disk", "Not run");
      setText("bench-disk-sub", "awaiting run");
      setText("bench-elapsed", "—");
      setText("bench-elapsed-sub", "total runtime");
      return;
    }

    setText("bench-ram", `${formatNumber(Number(bench.ram_copy_gbps), 2)} GB/s`);
    setText("bench-ram-sub", `${bench.ram_buffer_mb ?? "—"} MiB buffer`);
    setText("bench-disk", `${formatNumber(Number(bench.disk_seq_read_mbps), 1)} MB/s`);
    setText("bench-disk-sub", `${bench.disk_sample_mb ?? "—"} MiB sample`);
    setText("bench-elapsed", `${formatNumber(Number(bench.elapsed_ms), 1)} ms`);
    setText("bench-elapsed-sub", "measured locally");
  }

  function renderAdapters(adapters) {
    const tbody = byId("adapters-tbody");
    const summary = byId("adapters-summary");
    if (!tbody || !summary) {
      return;
    }

    state.adaptersByName.clear();
    if (!Array.isArray(adapters) || adapters.length === 0) {
      summary.textContent = "0 adapters";
      const td = makeElement("td", "empty-cell", "No adapter metadata returned.");
      td.colSpan = 4;
      const tr = makeElement("tr");
      tr.appendChild(td);
      tbody.replaceChildren(tr);
      return;
    }

    let availableCount = 0;
    const rows = adapters.map((adapter) => {
      const name = String(adapter.name || "");
      const display = String(adapter.display_name || formatBackendLabel(name));
      const available = Boolean(adapter.available);
      const statusText = String(adapter.status || (available ? "available" : "backend_unavailable"));
      const formats = Array.isArray(adapter.supports_formats) ? adapter.supports_formats : [];
      const missing = Array.isArray(adapter.missing_packages) ? adapter.missing_packages : [];

      if (available) {
        availableCount += 1;
      }
      state.adaptersByName.set(name.toLowerCase().replace(/-/g, "_"), adapter);

      const tr = document.createElement("tr");

      // Backend cell
      const tdName = document.createElement("td");
      const nameWrap = makeElement("div", "adapter-name-wrap");
      nameWrap.appendChild(makeElement("span", "adapter-display", display));
      const idLine = adapter.ring_buffer_ready
        ? `${name} · ring buffer ready`
        : name;
      nameWrap.appendChild(makeElement("span", "adapter-id mono", idLine));
      tdName.appendChild(nameWrap);
      tr.appendChild(tdName);

      // Status cell
      const tdStatus = document.createElement("td");
      const pillClass = available ? "status-pill status-ok mono" : "status-pill status-bad mono";
      tdStatus.appendChild(makeElement("span", pillClass, statusText));
      tr.appendChild(tdStatus);

      // Supported formats cell
      const tdFormats = document.createElement("td");
      const fmtList = makeElement("div", "chip-list");
      if (formats.length > 0) {
        for (const fmt of formats) {
          fmtList.appendChild(makeElement("span", "chip", String(fmt)));
        }
      } else {
        fmtList.appendChild(makeElement("span", "muted", "—"));
      }
      tdFormats.appendChild(fmtList);
      tr.appendChild(tdFormats);

      // Missing packages cell
      const tdMissing = document.createElement("td");
      const missList = makeElement("div", "chip-list");
      if (missing.length > 0) {
        for (const pkg of missing) {
          missList.appendChild(makeElement("span", "chip chip-warn", String(pkg)));
        }
      } else {
        missList.appendChild(makeElement("span", "chip chip-on", "None"));
      }
      tdMissing.appendChild(missList);
      tr.appendChild(tdMissing);

      return tr;
    });

    summary.textContent = `${availableCount}/${adapters.length} available`;
    tbody.replaceChildren(...rows);
  }

  function syncFormFromLivePlan(tierPlan) {
    if (state.formSyncedOnce || !tierPlan || typeof tierPlan !== "object") {
      return;
    }
    state.formSyncedOnce = true;

    const nameInput = byId("plan-name");
    const layerInput = byId("plan-layer-count");
    const attnInput = byId("plan-attn-layers");
    const archSelect = byId("plan-arch");
    const fmtSelect = byId("plan-format");
    const modeSelect = byId("plan-mode");

    if (nameInput && tierPlan.model_name) {
      nameInput.value = String(tierPlan.model_name);
    }
    if (layerInput && Number.isFinite(Number(tierPlan.total_layers)) && Number(tierPlan.total_layers) > 0) {
      layerInput.value = String(tierPlan.total_layers);
    }
    if (attnInput) {
      const total = Number(tierPlan.total_layers) || 0;
      const attn = Number(tierPlan.attention_layer_count) || 0;
      attnInput.value = total > 0 && attn > 0 && attn < total ? String(attn) : "";
    }
    if (archSelect && tierPlan.arch && archSelect.querySelector(`option[value="${tierPlan.arch}"]`)) {
      archSelect.value = tierPlan.arch;
    }
    if (fmtSelect && tierPlan.format && fmtSelect.querySelector(`option[value="${tierPlan.format}"]`)) {
      fmtSelect.value = tierPlan.format;
    }
    if (modeSelect && tierPlan.mode && modeSelect.querySelector(`option[value="${tierPlan.mode}"]`)) {
      modeSelect.value = tierPlan.mode;
    }
  }

  function updateFooterTimestamp(tsSeconds) {
    const dt = typeof tsSeconds === "number" && Number.isFinite(tsSeconds)
      ? new Date(tsSeconds * 1000)
      : new Date();
    setText("footer-updated", `Last update: ${dt.toLocaleTimeString()}`);
  }

  function renderTelemetry(payload, isFullStatus) {
    if (!payload || typeof payload !== "object") {
      return;
    }

    const hw = payload.hardware && typeof payload.hardware === "object" ? payload.hardware : {};
    const tierPlan = payload.tier_plan && typeof payload.tier_plan === "object" ? payload.tier_plan : {};

    setText("header-model-id", String(payload.model_id || tierPlan.model_name || "—"));
    setText("header-mode", String(payload.mode || tierPlan.mode || "—"));

    if (typeof payload.native_backend_available === "boolean") {
      setText(
        "header-core",
        payload.native_backend_available ? "Rust native core" : "Python fallback"
      );
    }

    if (isFullStatus) {
      renderAdapters(payload.adapters);
      renderBench(payload.bench);
      const bookLink = byId("book-link");
      if (bookLink && payload.book_available === false) {
        bookLink.title = "Book static assets are not present on disk right now.";
      } else if (bookLink) {
        bookLink.removeAttribute("title");
      }
      syncFormFromLivePlan(tierPlan);
    }

    renderWarningBanner(tierPlan, payload.warnings);
    renderStatusBadges(payload, hw, tierPlan);
    renderTierAllocation(tierPlan);
    renderMetrics(payload);
    renderHardware(hw);
    updateFooterTimestamp(payload.timestamp);

    state.status = Object.assign({}, state.status || {}, payload);
  }

  async function fetchStatus(runBench) {
    const query = runBench ? "/api/status?run_bench=true" : "/api/status";
    const response = await fetch(query, {
      method: "GET",
      headers: { Accept: "application/json" },
      cache: "no-store",
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status} from ${query}`);
    }
    const data = await response.json();
    renderTelemetry(data, true);
    return data;
  }

  function stopPolling() {
    if (state.pollTimer !== null) {
      window.clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function startPolling() {
    if (state.pollTimer !== null) {
      return;
    }
    setConnectionState("polling", "POLLING");
    state.pollTimer = window.setInterval(() => {
      fetchStatus(false).catch(() => {
        setConnectionState("reconnecting", "RECONNECTING");
      });
    }, POLL_INTERVAL_MS);
  }

  function scheduleWsReconnect() {
    if (state.wsReconnectTimer !== null) {
      return;
    }
    const delay = state.wsRetryDelay;
    state.wsRetryDelay = Math.min(WS_MAX_DELAY_MS, state.wsRetryDelay * 2);
    startPolling();

    state.wsReconnectTimer = window.setTimeout(() => {
      state.wsReconnectTimer = null;
      connectWebSocket();
    }, delay);
  }

  function connectWebSocket() {
    if (!("WebSocket" in window)) {
      startPolling();
      return;
    }
    if (state.ws && (state.ws.readyState === WebSocket.OPEN || state.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/telemetry`;

    let socket;
    try {
      socket = new WebSocket(wsUrl);
    } catch (_err) {
      scheduleWsReconnect();
      return;
    }

    state.ws = socket;

    socket.addEventListener("open", () => {
      state.wsRetryDelay = WS_BASE_DELAY_MS;
      stopPolling();
      setConnectionState("live", "LIVE");
    });

    socket.addEventListener("message", (event) => {
      try {
        const snapshot = JSON.parse(event.data);
        renderTelemetry(snapshot, false);
      } catch (_err) {
        // Ignore malformed frame and keep socket open.
      }
    });

    socket.addEventListener("close", () => {
      state.ws = null;
      setConnectionState("reconnecting", "RECONNECTING");
      scheduleWsReconnect();
    });

    socket.addEventListener("error", () => {
      if (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING) {
        socket.close();
      }
    });
  }

  function readOptionalNonNegNumber(id, isInt) {
    const el = byId(id);
    if (!el) {
      return null;
    }
    const raw = el.value.trim();
    if (raw === "") {
      return null;
    }
    const parsed = isInt ? Number.parseInt(raw, 10) : Number.parseFloat(raw);
    if (!Number.isFinite(parsed) || parsed < 0) {
      throw new Error(`Field '${id}' must be a non-negative number.`);
    }
    return parsed;
  }

  function buildPlanPayload(apply) {
    const nameEl = byId("plan-name");
    const totalParams = readOptionalNonNegNumber("plan-total-params", false);
    if (totalParams === null) {
      throw new Error("Total Params (B) is required.");
    }
    const layerCount = readOptionalNonNegNumber("plan-layer-count", true);
    const attentionLayers = readOptionalNonNegNumber("plan-attn-layers", true);
    const activeParams = readOptionalNonNegNumber("plan-active-params", false);
    const draftMb = readOptionalNonNegNumber("plan-draft-mb", true);

    const payload = {
      name: nameEl && nameEl.value.trim() ? nameEl.value.trim() : "custom-model",
      total_params_b: totalParams,
      layer_count: layerCount === null ? 48 : layerCount,
      arch: byId("plan-arch").value,
      format: byId("plan-format").value,
      mode: byId("plan-mode").value,
      draft_model_mb: draftMb === null ? 0 : draftMb,
      apply: Boolean(apply),
    };

    if (attentionLayers !== null) {
      payload.attention_layer_count = attentionLayers;
    }
    if (activeParams !== null) {
      payload.active_params_b = activeParams;
    }
    return payload;
  }

  function renderPlanResult(plan, applied) {
    const container = byId("plan-result");
    const badge = byId("plan-result-badge");
    const nameEl = byId("plan-result-name");
    const metaEl = byId("plan-result-meta");
    const metricsEl = byId("plan-result-metrics");
    const warnEl = byId("plan-result-warnings");

    if (!container || !badge || !nameEl || !metaEl || !metricsEl || !warnEl) {
      return;
    }

    container.hidden = false;
    badge.className = applied ? "status-pill status-ok mono" : "status-pill status-info mono";
    badge.textContent = applied ? "APPLIED TO RUNTIME" : "PREVIEW ONLY";

    nameEl.textContent = String(plan.model_name || "custom-model");
    metaEl.textContent = `${plan.arch || "—"} · ${plan.format || "—"} · ${plan.mode || "—"} · ${new Date().toLocaleTimeString()}`;

    const pct = computeTierPercentages(plan);
    const pVram = byId("preview-stack-vram");
    const pRam = byId("preview-stack-ram");
    const pNvme = byId("preview-stack-nvme");
    if (pVram) pVram.style.width = `${pct.vram.toFixed(2)}%`;
    if (pRam) pRam.style.width = `${pct.ram.toFixed(2)}%`;
    if (pNvme) pNvme.style.width = `${pct.nvme.toFixed(2)}%`;

    const totalLayers = Number(plan.total_layers) || 0;
    const entries = [
      ["VRAM Hot", `${plan.vram_layers ?? 0}/${totalLayers} (${formatBytes(Number(plan.vram_weights_bytes))})`],
      ["Pinned RAM", `${plan.pinned_ram_layers ?? 0}/${totalLayers} (${formatBytes(Number(plan.pinned_ram_weights_bytes))})`],
      ["NVMe Stream", `${plan.nvme_stream_layers ?? 0}/${totalLayers} (${formatBytes(Number(plan.nvme_weights_bytes))})`],
      ["KV Cache", `${formatBytes(Number(plan.kv_cache_bytes))} (${plan.kv_cache_quant || "—"})`],
      ["SSM State", formatBytes(Number(plan.ssm_state_bytes))],
      ["Draft Reserve", formatBytes(Number(plan.draft_reservation_bytes))],
      ["Target Context", formatContext(Number(plan.target_context_tokens))],
      ["Recommended Quant", String(plan.recommended_quant || "—")],
      ["Recommended Backend", formatBackendLabel(plan.recommended_backend)],
      ["Attn / SSM Split", `${plan.attention_layer_count ?? 0} / ${plan.ssm_layer_count ?? 0}`],
    ];

    const cells = entries.map(([label, value]) => {
      const cell = makeElement("div", "preview-cell");
      cell.appendChild(makeElement("span", "stat-label", label));
      cell.appendChild(makeElement("span", "stat-val mono", value));
      return cell;
    });
    metricsEl.replaceChildren(...cells);

    const warnings = Array.isArray(plan.warnings) ? plan.warnings : [];
    if (warnings.length > 0) {
      warnEl.hidden = false;
      warnEl.replaceChildren(...warnings.map((w) => makeElement("li", "", String(w))));
    } else {
      warnEl.hidden = true;
      warnEl.replaceChildren();
    }
  }

  async function submitPlan(apply) {
    const errorEl = byId("plan-error");
    const previewBtn = byId("preview-plan-btn");
    const applyBtn = byId("apply-plan-btn");

    if (errorEl) {
      errorEl.hidden = true;
      errorEl.textContent = "";
    }

    let payload;
    try {
      payload = buildPlanPayload(apply);
    } catch (err) {
      if (errorEl) {
        errorEl.hidden = false;
        errorEl.textContent = err.message;
      }
      return;
    }

    if (previewBtn) previewBtn.disabled = true;
    if (applyBtn) applyBtn.disabled = true;

    try {
      const response = await fetch("/api/plan", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
          const errJson = await response.json();
          if (errJson && errJson.detail) {
            detail = typeof errJson.detail === "string"
              ? errJson.detail
              : JSON.stringify(errJson.detail);
          }
        } catch (_parseErr) {
          // Keep HTTP status fallback message.
        }
        throw new Error(detail);
      }
      const computed = await response.json();
      renderPlanResult(computed, apply);
      if (apply) {
        await fetchStatus(false);
      }
    } catch (err) {
      if (errorEl) {
        errorEl.hidden = false;
        errorEl.textContent = `Plan request failed: ${err.message}`;
      }
    } finally {
      if (previewBtn) previewBtn.disabled = false;
      if (applyBtn) applyBtn.disabled = false;
    }
  }

  function applyPreset(presetKey) {
    const preset = MODEL_PRESETS[presetKey];
    if (!preset) {
      return;
    }
    byId("plan-name").value = preset.name;
    byId("plan-total-params").value = String(preset.total_params_b);
    byId("plan-layer-count").value = String(preset.layer_count);
    byId("plan-attn-layers").value = String(preset.attention_layer_count);
    byId("plan-arch").value = preset.arch;
    byId("plan-active-params").value = String(preset.active_params_b);
    byId("plan-format").value = preset.format;
    byId("plan-mode").value = preset.mode;
    byId("plan-draft-mb").value = String(preset.draft_model_mb);
    submitPlan(false);
  }

  async function runBenchmark() {
    const btn = byId("run-bench-btn");
    const errEl = byId("bench-error");
    if (errEl) {
      errEl.hidden = true;
      errEl.textContent = "";
    }
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Running…";
    }
    try {
      await fetchStatus(true);
    } catch (err) {
      if (errEl) {
        errEl.hidden = false;
        errEl.textContent = `Benchmark failed: ${err.message}`;
      }
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Run Benchmark";
      }
    }
  }

  function bindEvents() {
    const benchBtn = byId("run-bench-btn");
    if (benchBtn) {
      benchBtn.addEventListener("click", runBenchmark);
    }

    const planForm = byId("plan-form");
    if (planForm) {
      planForm.addEventListener("submit", (event) => {
        event.preventDefault();
        submitPlan(false);
      });

      const autoCheckbox = byId("plan-auto-preview");
      planForm.addEventListener("input", (event) => {
        if (!autoCheckbox || !autoCheckbox.checked || event.target === autoCheckbox) {
          return;
        }
        if (state.autoPreviewTimer !== null) {
          window.clearTimeout(state.autoPreviewTimer);
        }
        state.autoPreviewTimer = window.setTimeout(() => {
          state.autoPreviewTimer = null;
          submitPlan(false);
        }, 280);
      });
    }

    const applyBtn = byId("apply-plan-btn");
    if (applyBtn) {
      applyBtn.addEventListener("click", () => {
        submitPlan(true);
      });
    }

    const presetButtons = document.querySelectorAll("[data-preset]");
    for (const btn of presetButtons) {
      btn.addEventListener("click", () => {
        applyPreset(btn.getAttribute("data-preset"));
      });
    }
  }

  async function init() {
    bindEvents();
    try {
      await fetchStatus(false);
    } catch (_err) {
      setConnectionState("reconnecting", "RECONNECTING");
      startPolling();
    }
    connectWebSocket();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
