/* Metamorphosis Offline Interactive Book — Vanilla JS (Zero External Deps) */

(function () {
  "use strict";

  const GIB = 1024 * 1024 * 1024;
  const MIB = 1024 * 1024;
  const STORAGE_KEY = "morph_book_completed_v1";
  const SECTION_IDS = ["ch1", "ch2", "ch3", "ch4", "ch5", "ch6", "quiz"];

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function fmtBytesIEC(bytes) {
    const v = Math.max(0, Number(bytes) || 0);
    if (v >= GIB) return (v / GIB).toFixed(2) + " GiB";
    if (v >= MIB) return (v / MIB).toFixed(1) + " MiB";
    if (v >= 1024) return (v / 1024).toFixed(1) + " KiB";
    return Math.round(v) + " B";
  }

  function fmtGiBShort(bytes) {
    const v = Math.max(0, Number(bytes) || 0);
    if (v >= GIB) return (v / GIB).toFixed(1) + " GiB";
    return (v / MIB).toFixed(0) + " MiB";
  }

  function setPressed(container, attrName, activeValue) {
    const buttons = container.querySelectorAll("button[" + attrName + "]");
    buttons.forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.getAttribute(attrName) === activeValue ? "true" : "false");
    });
  }

  function setBanner(node, tone, leadText, bodyText) {
    clearNode(node);
    node.className = "status-banner" + (tone ? " " + tone : "");
    if (leadText) {
      node.appendChild(el("strong", "", leadText + " "));
    }
    node.appendChild(document.createTextNode(bodyText));
  }

  /* ======================================================================
   * Navigation, Progress Bar & Chapter Completion
   * ==================================================================== */

  function loadCompletedSet() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return new Set();
      const arr = JSON.parse(raw);
      if (!Array.isArray(arr)) return new Set();
      return new Set(arr.filter(function (id) { return SECTION_IDS.indexOf(id) >= 0; }));
    } catch (_err) {
      return new Set();
    }
  }

  function saveCompletedSet(set) {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(Array.from(set)));
    } catch (_err) {
      /* Safe in private or file contexts where storage is unavailable. */
    }
  }

  const completed = loadCompletedSet();
  const seenByScroll = new Set();

  function refreshCompletionUI() {
    const total = SECTION_IDS.length;
    const count = completed.size;
    const pct = Math.round((count / total) * 100);
    const label = document.getElementById("sidebar-progress-label");
    const fill = document.getElementById("sidebar-progress-fill");
    if (label) label.textContent = count + " / " + total + " done";
    if (fill) fill.style.width = pct + "%";

    SECTION_IDS.forEach(function (id) {
      const isDone = completed.has(id);
      const navLink = document.querySelector('.nav-link[data-nav="' + id + '"]');
      const dot = document.querySelector('.nav-dot[data-dot="' + id + '"]');
      if (navLink) navLink.classList.toggle("completed", isDone);
      if (dot) {
        if (isDone) {
          dot.textContent = "✓";
        } else {
          dot.textContent = id === "quiz" ? "Q" : id.replace("ch", "");
        }
      }
      const toggleBtn = document.querySelector('[data-complete-toggle="' + id + '"]');
      if (toggleBtn) {
        toggleBtn.setAttribute("aria-pressed", isDone ? "true" : "false");
        toggleBtn.textContent = isDone ? "✓ Read" : "Mark read";
      }
    });
  }

  function markSectionDone(id) {
    if (!completed.has(id)) {
      completed.add(id);
      saveCompletedSet(completed);
      refreshCompletionUI();
    }
  }

  function initNavigation() {
    const sidebar = document.getElementById("sidebar");
    const menuBtn = document.getElementById("menu-toggle");
    const backdrop = document.getElementById("sidebar-backdrop");
    const progressFill = document.getElementById("progress-fill");

    function setMenuOpen(open) {
      if (!sidebar || !menuBtn || !backdrop) return;
      sidebar.classList.toggle("open", open);
      menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
      backdrop.hidden = !open;
      backdrop.classList.toggle("open", open);
    }

    if (menuBtn) {
      menuBtn.addEventListener("click", function () {
        setMenuOpen(!sidebar.classList.contains("open"));
      });
    }
    if (backdrop) {
      backdrop.addEventListener("click", function () {
        setMenuOpen(false);
      });
    }

    document.querySelectorAll(".nav-link").forEach(function (link) {
      link.addEventListener("click", function () {
        setMenuOpen(false);
      });
    });

    document.querySelectorAll("[data-complete-toggle]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const id = btn.getAttribute("data-complete-toggle");
        if (completed.has(id)) {
          completed.delete(id);
        } else {
          completed.add(id);
        }
        saveCompletedSet(completed);
        refreshCompletionUI();
      });
    });

    function updateScrollProgress() {
      const doc = document.documentElement;
      const scrollTop = window.scrollY || doc.scrollTop || 0;
      const scrollable = Math.max(1, doc.scrollHeight - window.innerHeight);
      const pct = Math.min(100, Math.max(0, (scrollTop / scrollable) * 100));
      if (progressFill) progressFill.style.width = pct.toFixed(1) + "%";

      let activeId = SECTION_IDS[0];
      const probeY = scrollTop + Math.min(220, window.innerHeight * 0.3);
      SECTION_IDS.forEach(function (id) {
        const section = document.getElementById(id);
        if (section && section.offsetTop <= probeY) {
          activeId = id;
        }
        if (section && id !== "quiz") {
          const sectionBottom = section.offsetTop + section.offsetHeight;
          if (scrollTop + window.innerHeight * 0.85 >= sectionBottom && section.offsetTop < scrollTop + window.innerHeight) {
            if (!seenByScroll.has(id)) {
              seenByScroll.add(id);
              markSectionDone(id);
            }
          }
        }
      });

      document.querySelectorAll(".nav-link").forEach(function (link) {
        link.classList.toggle("active", link.getAttribute("data-nav") === activeId);
      });
    }

    window.addEventListener("scroll", updateScrollProgress, { passive: true });
    window.addEventListener("resize", updateScrollProgress, { passive: true });
    refreshCompletionUI();
    updateScrollProgress();
  }

  /* ======================================================================
   * Chapter 1: Next-Token Probability & Temperature Lab (Real Softmax)
   * ==================================================================== */

  const CH1_PROMPTS = [
    {
      id: "cat",
      label: "The cat sat on the ___",
      tokens: ["The", " cat", " sat", " on", " the"],
      candidates: [
        { token: "mat", logit: 5.4 },
        { token: "keyboard", logit: 4.6 },
        { token: "roof", logit: 3.2 },
        { token: "gpu", logit: 2.5 },
        { token: "toaster", logit: 1.1 },
        { token: "moon", logit: 0.3 }
      ]
    },
    {
      id: "gpu",
      label: "My GPU ran out of ___",
      tokens: ["My", " GPU", " ran", " out", " of"],
      candidates: [
        { token: "vram", logit: 5.6 },
        { token: "memory", logit: 4.8 },
        { token: "patience", logit: 3.5 },
        { token: "luck", logit: 2.6 },
        { token: "coffee", logit: 1.7 },
        { token: "cheese", logit: 0.2 }
      ]
    },
    {
      id: "learn",
      label: "Best way to learn LLMs: ___",
      tokens: ["Best", " way", " to", " learn", " LL", "Ms", ":"],
      candidates: [
        { token: "build", logit: 5.0 },
        { token: "experiment", logit: 4.4 },
        { token: "break", logit: 3.6 },
        { token: "read", logit: 3.3 },
        { token: "guess", logit: 2.0 },
        { token: "scream", logit: 0.8 }
      ]
    }
  ];

  function computeSoftmax(candidates, temp) {
    const t = Math.max(0.1, Number(temp) || 0.8);
    let maxScaled = -Infinity;
    const scaled = candidates.map(function (c) {
      const s = c.logit / t;
      if (s > maxScaled) maxScaled = s;
      return s;
    });
    const exps = scaled.map(function (s) { return Math.exp(s - maxScaled); });
    const sum = exps.reduce(function (acc, x) { return acc + x; }, 0);
    return candidates.map(function (c, idx) {
      return {
        token: c.token,
        logit: c.logit,
        prob: exps[idx] / sum
      };
    });
  }

  function tempMood(temp) {
    if (temp <= 0.3) return "Paranoid Accountant (nearly greedy)";
    if (temp <= 0.7) return "Calm & Focused";
    if (temp <= 1.1) return "Balanced Everyday Chat";
    if (temp <= 1.5) return "Creative Gremlin";
    return "Caffeinated Raccoon (wild odds)";
  }

  function initChapter1() {
    const promptRow = document.getElementById("ch1-prompts");
    const tokenStrip = document.getElementById("ch1-tokens");
    const tempInput = document.getElementById("ch1-temp");
    const tempVal = document.getElementById("ch1-temp-val");
    const moodEl = document.getElementById("ch1-mood");
    const entropyEl = document.getElementById("ch1-entropy");
    const picksEl = document.getElementById("ch1-picks");
    const effEl = document.getElementById("ch1-eff");
    const barsEl = document.getElementById("ch1-bars");
    const rollBtn = document.getElementById("ch1-roll");
    const clearBtn = document.getElementById("ch1-clear-rolls");
    const rollResult = document.getElementById("ch1-roll-result");
    const rollHistory = document.getElementById("ch1-roll-history");

    let activePromptId = CH1_PROMPTS[0].id;
    let currentDist = [];
    let rollLog = [];

    CH1_PROMPTS.forEach(function (p) {
      const btn = el("button", "pill", p.label);
      btn.type = "button";
      btn.setAttribute("data-prompt", p.id);
      btn.setAttribute("aria-pressed", p.id === activePromptId ? "true" : "false");
      btn.addEventListener("click", function () {
        activePromptId = p.id;
        rollLog = [];
        renderRollHistory();
        rollResult.textContent = "Prompt changed — roll to sample using new odds.";
        setPressed(promptRow, "data-prompt", activePromptId);
        render();
      });
      promptRow.appendChild(btn);
    });

    function renderRollHistory() {
      clearNode(rollHistory);
      rollLog.forEach(function (tok) {
        rollHistory.appendChild(el("span", "roll-chip", tok));
      });
    }

    function render() {
      const prompt = CH1_PROMPTS.find(function (p) { return p.id === activePromptId; }) || CH1_PROMPTS[0];
      const temp = parseFloat(tempInput.value);
      tempVal.textContent = temp.toFixed(2);
      moodEl.textContent = tempMood(temp);

      clearNode(tokenStrip);
      prompt.tokens.forEach(function (tok) {
        tokenStrip.appendChild(el("span", "tok", tok));
      });
      tokenStrip.appendChild(el("span", "tok tok-blank", "___"));

      currentDist = computeSoftmax(prompt.candidates, temp);

      let entropy = 0;
      let top = currentDist[0];
      currentDist.forEach(function (item) {
        if (item.prob > 0) entropy -= item.prob * Math.log2(item.prob);
        if (item.prob > top.prob) top = item;
      });
      const effectiveChoices = Math.pow(2, entropy);

      entropyEl.textContent = entropy.toFixed(2) + " bits";
      picksEl.textContent = 'Greedy pick: "' + top.token + '" (' + (top.prob * 100).toFixed(1) + "%)";
      effEl.textContent = "Effective choices: ~" + effectiveChoices.toFixed(1) + " tokens";

      clearNode(barsEl);
      currentDist.forEach(function (item, idx) {
        const row = el("div", "bar-row");
        const name = el("span", "bar-name", '"' + item.token + '"');
        const track = el("div", "bar-track");
        const fill = el("div", "bar-fill" + (idx === 0 ? " bar-fill-green" : item.prob < 0.05 ? " bar-fill-violet" : ""));
        fill.style.width = (item.prob * 100).toFixed(2) + "%";
        track.appendChild(fill);
        const stat = el("span", "bar-stat", (item.prob * 100).toFixed(1) + "% · z=" + item.logit.toFixed(1));
        row.appendChild(name);
        row.appendChild(track);
        row.appendChild(stat);
        barsEl.appendChild(row);
      });
    }

    tempInput.addEventListener("input", render);

    rollBtn.addEventListener("click", function () {
      const r = Math.random();
      let acc = 0;
      let picked = currentDist[currentDist.length - 1];
      for (let i = 0; i < currentDist.length; i += 1) {
        acc += currentDist[i].prob;
        if (r <= acc) {
          picked = currentDist[i];
          break;
        }
      }
      rollResult.textContent =
        'Sampled "' + picked.token + '" (had ' + (picked.prob * 100).toFixed(1) + "% odds at T=" + parseFloat(tempInput.value).toFixed(2) + ")";
      rollLog.unshift(picked.token);
      if (rollLog.length > 16) rollLog.pop();
      renderRollHistory();
    });

    clearBtn.addEventListener("click", function () {
      rollLog = [];
      renderRollHistory();
      rollResult.textContent = "History cleared. Ready to roll again.";
    });

    render();
  }

  /* ======================================================================
   * Chapter 2: Dense vs MoE vs Hybrid SSM Explorer
   * ==================================================================== */

  const CH2_PRESETS = [
    { id: "dense8", label: "Dense 8B", total: 8, active: 8, layers: 32, attn: 32 },
    { id: "dense32", label: "Dense 32B", total: 32, active: 32, layers: 64, attn: 64 },
    { id: "moe30", label: "MoE 30B-A3B", total: 30, active: 3, layers: 48, attn: 48 },
    { id: "hybrid30", label: "Hybrid SSM-MoE 30B-A3B", total: 30, active: 3, layers: 52, attn: 6 },
    { id: "dense70", label: "Dense 70B", total: 70, active: 70, layers: 80, attn: 80 },
    { id: "moe120", label: "Giant MoE 120B-A12B", total: 120, active: 12, layers: 80, attn: 80 }
  ];

  function initChapter2() {
    const presetRow = document.getElementById("ch2-presets");
    const totalInput = document.getElementById("ch2-total");
    const activeInput = document.getElementById("ch2-active");
    const layersInput = document.getElementById("ch2-layers");
    const attnInput = document.getElementById("ch2-attn");
    const precRow = document.getElementById("ch2-prec");

    const totalVal = document.getElementById("ch2-total-val");
    const activeVal = document.getElementById("ch2-active-val");
    const layersVal = document.getElementById("ch2-layers-val");
    const attnVal = document.getElementById("ch2-attn-val");

    const memEl = document.getElementById("ch2-mem");
    const activePctEl = document.getElementById("ch2-active-pct");
    const computeMultEl = document.getElementById("ch2-compute-mult");
    const attnPctEl = document.getElementById("ch2-attn-pct");
    const ssmMixEl = document.getElementById("ch2-ssm-mix");
    const flavorEl = document.getElementById("ch2-flavor");
    const barCaption = document.getElementById("ch2-bar-caption");
    const segActive = document.getElementById("ch2-seg-active");
    const segSleep = document.getElementById("ch2-seg-sleep");
    const layerCaption = document.getElementById("ch2-layer-caption");
    const layerGrid = document.getElementById("ch2-layer-grid");
    const verdictEl = document.getElementById("ch2-verdict");

    let activePreset = "hybrid30";
    let bpp = 0.60;

    CH2_PRESETS.forEach(function (preset) {
      const btn = el("button", "pill", preset.label);
      btn.type = "button";
      btn.setAttribute("data-preset", preset.id);
      btn.setAttribute("aria-pressed", preset.id === activePreset ? "true" : "false");
      btn.addEventListener("click", function () {
        activePreset = preset.id;
        totalInput.value = String(preset.total);
        activeInput.max = String(preset.total);
        activeInput.value = String(preset.active);
        layersInput.value = String(preset.layers);
        attnInput.max = String(preset.layers);
        attnInput.value = String(preset.attn);
        setPressed(presetRow, "data-preset", activePreset);
        render();
      });
      presetRow.appendChild(btn);
    });

    precRow.querySelectorAll("button[data-prec]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        bpp = parseFloat(btn.getAttribute("data-prec"));
        setPressed(precRow, "data-prec", btn.getAttribute("data-prec"));
        render();
      });
    });

    function clearPresetHighlight() {
      activePreset = "";
      setPressed(presetRow, "data-preset", "__none__");
    }

    function isAttentionLayer(index, total, attn) {
      if (attn <= 0) return false;
      if (attn >= total) return true;
      const step = total / attn;
      for (let k = 0; k < attn; k += 1) {
        const pos = Math.min(total - 1, Math.round((k + 0.5) * step - 0.5));
        if (pos === index) return true;
      }
      return false;
    }

    function render() {
      const totalB = parseFloat(totalInput.value);
      activeInput.max = String(totalB);
      let activeB = parseFloat(activeInput.value);
      if (activeB > totalB) {
        activeB = totalB;
        activeInput.value = String(activeB);
      }

      const layers = parseInt(layersInput.value, 10);
      attnInput.max = String(layers);
      let attn = parseInt(attnInput.value, 10);
      if (attn > layers) {
        attn = layers;
        attnInput.value = String(attn);
      }
      const ssm = layers - attn;

      totalVal.textContent = totalB.toFixed(0) + " B";
      activeVal.textContent = activeB % 1 === 0 ? activeB.toFixed(0) + " B" : activeB.toFixed(1) + " B";
      layersVal.textContent = layers + " layers";
      attnVal.textContent = attn + " attn";

      const weightBytes = totalB * 1e9 * bpp;
      const activeRatio = activeB / totalB;
      const computeSavings = totalB / Math.max(0.5, activeB);
      const attnPct = (attn / layers) * 100;

      const isMoE = activeRatio < 0.85;
      const isHybrid = ssm > 0;
      const flavor = isHybrid && isMoE ? "Hybrid SSM-MoE" : isHybrid ? "Hybrid SSM" : isMoE ? "MoE" : "Dense";

      memEl.textContent = fmtBytesIEC(weightBytes);
      activePctEl.textContent = (activeRatio * 100).toFixed(0) + "%";
      computeMultEl.textContent = computeSavings > 1.05 ? computeSavings.toFixed(1) + "× less active FLOPs" : "Same as dense";
      attnPctEl.textContent = attnPct.toFixed(0) + "%";
      ssmMixEl.textContent = ssm + " SSM / " + attn + " attn";
      flavorEl.textContent = flavor;

      barCaption.textContent = activeB.toFixed(1) + " B awake · " + (totalB - activeB).toFixed(1) + " B sleeping";
      segActive.style.width = (activeRatio * 100).toFixed(2) + "%";
      segSleep.style.width = ((1 - activeRatio) * 100).toFixed(2) + "%";

      layerCaption.textContent = attn + " full-attention · " + ssm + " Mamba/SSM";
      clearNode(layerGrid);
      for (let i = 0; i < layers; i += 1) {
        const isAttn = isAttentionLayer(i, layers, attn);
        const cell = el("span", isAttn ? "layer-cell" : "layer-cell layer-cell-ssm");
        cell.title = "Layer " + (i + 1) + ": " + (isAttn ? "Full Attention" : "Mamba / SSM Recurrent");
        layerGrid.appendChild(cell);
      }

      if (flavor === "Hybrid SSM-MoE") {
        setBanner(
          verdictEl,
          "status-good",
          "Double win:",
          "Only " + activeB.toFixed(1) + " B parameters fire per token (fast compute!), AND " + ssm + " of " + layers +
            " layers use constant-size SSM state instead of growing KV-cache. You still must store all " +
            fmtBytesIEC(weightBytes) + " of weights across VRAM/RAM."
        );
      } else if (flavor === "MoE") {
        setBanner(
          verdictEl,
          "",
          "Sparse compute, full storage:",
          "Each token only activates " + activeB.toFixed(1) + " B of " + totalB.toFixed(0) + " B weights (" +
            computeSavings.toFixed(1) + "× cheaper per-token math than dense), though all " +
            fmtBytesIEC(weightBytes) + " must still sit in VRAM or RAM because the router can call any expert next."
        );
      } else if (flavor === "Hybrid SSM") {
        setBanner(
          verdictEl,
          "",
          "Tiny memory growth at long context:",
          "All " + totalB.toFixed(0) + " B params fire each token, but " + ssm + " SSM layers keep context memory flat!"
        );
      } else {
        setBanner(
          verdictEl,
          "status-warn",
          "Classic Dense model:",
          "Every token marches through all " + totalB.toFixed(0) + " B weights and all " + attn +
            " attention layers store KV sticky notes. Simple and rock-solid, heaviest to run."
        );
      }
    }

    [totalInput, activeInput, layersInput, attnInput].forEach(function (inp) {
      inp.addEventListener("input", function () {
        clearPresetHighlight();
        render();
      });
    });

    render();
  }

  /* ======================================================================
   * Chapter 3: VRAM <-> RAM <-> NVMe Tier Calculator (mirrors solver.rs)
   * ==================================================================== */

  function inferHiddenSize(paramsB) {
    if (paramsB <= 8) return 4096;
    if (paramsB <= 16) return 5120;
    if (paramsB <= 35) return 6144;
    if (paramsB <= 75) return 8192;
    return 12288;
  }

  function inferLayerCount(paramsB) {
    if (paramsB <= 4) return 28;
    if (paramsB <= 9) return 32;
    if (paramsB <= 16) return 40;
    if (paramsB <= 36) return 52;
    if (paramsB <= 75) return 80;
    return 96;
  }

  function initChapter3() {
    const sizeInput = document.getElementById("ch3-size");
    const quantSelect = document.getElementById("ch3-quant");
    const vramInput = document.getElementById("ch3-vram");
    const ramInput = document.getElementById("ch3-ram");
    const archRow = document.getElementById("ch3-arch");

    const sizeVal = document.getElementById("ch3-size-val");
    const quantVal = document.getElementById("ch3-quant-val");
    const vramVal = document.getElementById("ch3-vram-val");
    const ramVal = document.getElementById("ch3-ram-val");

    const layerSplitEl = document.getElementById("ch3-layer-split");
    const segVram = document.getElementById("ch3-seg-vram");
    const segRam = document.getElementById("ch3-seg-ram");
    const segNvme = document.getElementById("ch3-seg-nvme");

    const weightsGbEl = document.getElementById("ch3-weights-gb");
    const layersSubEl = document.getElementById("ch3-layers-sub");
    const stateGbEl = document.getElementById("ch3-state-gb");
    const budgetsEl = document.getElementById("ch3-budgets");
    const backendEl = document.getElementById("ch3-backend");
    const verdictEl = document.getElementById("ch3-verdict");

    let archMode = "dense";

    archRow.querySelectorAll("button[data-arch]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        archMode = btn.getAttribute("data-arch");
        setPressed(archRow, "data-arch", archMode);
        render();
      });
    });

    function render() {
      const paramsB = parseFloat(sizeInput.value);
      const bpp = parseFloat(quantSelect.value);
      const vramGB = parseFloat(vramInput.value);
      const ramGB = parseFloat(ramInput.value);

      sizeVal.textContent = paramsB.toFixed(0) + " B";
      quantVal.textContent = bpp.toFixed(2) + " B/p";
      vramVal.textContent = vramGB === 0 ? "0 GB (CPU-only)" : vramGB.toFixed(0) + " GB";
      ramVal.textContent = ramGB.toFixed(0) + " GB";

      const totalLayers = inferLayerCount(paramsB);
      const attnLayers = archMode === "hybrid" ? Math.max(2, Math.round(totalLayers * 0.12)) : totalLayers;
      const ssmLayers = totalLayers - attnLayers;
      const hidden = inferHiddenSize(paramsB);
      const estimatedBytes = paramsB * 1e9 * bpp;

      /* Mirrors crates/morph-runtime/src/solver.rs (balanced mode, 16K ctx, q8_0 KV) */
      const targetCtx = vramGB === 0 ? 8192 : 16384;
      const kvBytesPerElem = 1.0625;
      const kvDim = Math.max(Math.floor(hidden / 4), 512);
      const kvCacheBytes = attnLayers * (2 * targetCtx * kvDim * kvBytesPerElem);
      const ssmStateBytes = ssmLayers * 4 * MIB;
      const totalStateBytes = kvCacheBytes + ssmStateBytes;

      const vramFreeBytes = vramGB * GIB;
      const overhead = vramFreeBytes > GIB ? 512 * MIB : 0;
      const vramBudgetBytes = Math.max(0, vramFreeBytes - overhead);
      const ramBudgetBytes = ramGB * GIB * 0.82;

      const vramStateCap = Math.min(vramBudgetBytes * 0.45, vramBudgetBytes);
      const stateInVram = Math.min(totalStateBytes, vramStateCap);
      const stateSpillToRam = Math.max(0, totalStateBytes - stateInVram);

      const usableVram = Math.max(0, vramBudgetBytes - stateInVram);
      const usableRam = Math.max(0, ramBudgetBytes - stateSpillToRam);

      const bytesPerLayer = Math.ceil(estimatedBytes / totalLayers);
      const vramLayers = Math.min(totalLayers, Math.floor(usableVram / bytesPerLayer));
      const remAfterVram = totalLayers - vramLayers;
      const ramLayers = Math.min(remAfterVram, Math.floor(usableRam / bytesPerLayer));
      const nvmeLayers = remAfterVram - ramLayers;

      const vramPct = (vramLayers / totalLayers) * 100;
      const ramPct = (ramLayers / totalLayers) * 100;
      const nvmePct = (nvmeLayers / totalLayers) * 100;

      segVram.style.width = vramPct.toFixed(2) + "%";
      segRam.style.width = ramPct.toFixed(2) + "%";
      segNvme.style.width = nvmePct.toFixed(2) + "%";
      layerSplitEl.textContent = vramLayers + " VRAM / " + ramLayers + " RAM / " + nvmeLayers + " NVMe";

      weightsGbEl.textContent = fmtBytesIEC(estimatedBytes);
      layersSubEl.textContent = totalLayers + " layers (" + attnLayers + " attn)";
      stateGbEl.textContent = fmtBytesIEC(totalStateBytes);
      budgetsEl.textContent = fmtGiBShort(vramBudgetBytes) + " / " + fmtGiBShort(ramBudgetBytes);

      let backend = "llamacpp";
      if (nvmeLayers > 0) {
        backend = "airllm_stream";
      } else if (archMode === "hybrid" && vramGB > 0 && ramLayers > 0) {
        backend = "ktransformers";
      } else if (vramGB > 0 && ramLayers === 0 && nvmeLayers === 0) {
        backend = "exllamav3 / llamacpp";
      }
      backendEl.textContent = backend;

      if (nvmeLayers > 0) {
        const spillBytes = nvmeLayers * bytesPerLayer;
        setBanner(
          verdictEl,
          "status-bad",
          "NVMe spill warning (" + nvmeLayers + " layers / " + fmtBytesIEC(spillBytes) + "):",
          "Model exceeds both your desk (VRAM) and safe closet (RAM). Metamorphosis switches to airllm_stream ring-buffer prefetching from SSD. Expect very slow, patient generation — fun for experiments, not snappy live chat."
        );
      } else if (vramGB === 0) {
        setBanner(
          verdictEl,
          "status-warn",
          "CPU-only mode:",
          "All " + ramLayers + " layers sit in system RAM. It works without a GPU, at RAM-bandwidth speeds (expect steady coffee-sipping pace on 30B+)."
        );
      } else if (ramLayers > 0) {
        const note = stateSpillToRam > 0 ? " Note: " + fmtBytesIEC(stateSpillToRam) + " of KV/SSM state also spilled to RAM." : "";
        setBanner(
          verdictEl,
          "status-warn",
          "PCIe / RAM split active (" + ramLayers + " layers in RAM):",
          "Hot layers stay on your GPU desk while overflow sits in the RAM closet. Way better than OOM crashing! Speed depends heavily on your RAM channels and whether the model is MoE or dense." + note
        );
      } else {
        setBanner(
          verdictEl,
          "status-good",
          "Full VRAM fit — smooth sailing:",
          "All " + totalLayers + " layers plus KV/SSM state fit comfortably inside your GPU VRAM budget with 512 MiB CUDA headroom reserved. No PCIe shuttle or SSD streaming needed!"
        );
      }
    }

    [sizeInput, quantSelect, vramInput, ramInput].forEach(function (inp) {
      inp.addEventListener("input", render);
      inp.addEventListener("change", render);
    });

    render();
  }

  /* ======================================================================
   * Chapter 4: Quantization Pizza Visualizer
   * ==================================================================== */

  const CH4_FORMATS = [
    {
      id: "fp16",
      name: "FP16",
      bpw: 16.0,
      coreBits: 16,
      metaBits: 0,
      salientBits: 0,
      shortDesc: "Untouched gourmet baseline",
      notes: "Zero rounding loss, maximum memory bill. Best for training, reference evals, or rigs swimming in VRAM. Nobody fits 70B FP16 on a gaming card."
    },
    {
      id: "q8_0",
      name: "Q8_0",
      bpw: 8.5,
      coreBits: 8,
      metaBits: 1,
      salientBits: 0,
      shortDesc: "8-slice classic — nearly lossless",
      notes: "Halves memory vs FP16 while staying visually indistinguishable from FP16 on most tasks. Extra ~0.5 bpw holds block scaling factors. Runs everywhere (CPU & GPU)."
    },
    {
      id: "mxfp4",
      name: "MXFP4 / NVFP4",
      bpw: 4.4,
      coreBits: 4,
      metaBits: 1,
      salientBits: 0,
      shortDesc: "Hardware-native microscaled FP4",
      notes: "Tiny shared-exponent scales give FP4 way better dynamic range than naive 4-bit integers. Blazing native speed on Blackwell (sm_120); older GPUs unpack it in software."
    },
    {
      id: "exl3",
      name: "EXL3",
      bpw: 4.0,
      coreBits: 4,
      metaBits: 0,
      salientBits: 0,
      shortDesc: "GPU-first trellis quant (ExLlamaV3)",
      notes: "Smart trellis coding squeezes strong quality into ~4.0 bpw. Shines when the whole model fits inside GPU VRAM via ExLlamaV3 — not aimed at CPU-only splits."
    },
    {
      id: "awq_gguf",
      name: "AWQ+GGUF Hybrid",
      bpw: 4.5,
      coreBits: 3,
      metaBits: 1,
      salientBits: 1,
      shortDesc: "Protects salient topping channels",
      notes: "Uses an activation-scale sidecar (morph pack) to keep VIP attention & salient channels sharper while compressing less-sensitive weights harder — big quality win for consumer splits."
    },
    {
      id: "iq3_xxs",
      name: "IQ3_XXS",
      bpw: 3.1,
      coreBits: 3,
      metaBits: 1,
      salientBits: 0,
      shortDesc: "Party-cut extreme squeeze",
      notes: "Importance-matrix 3-bit packing fits monster models into cramped VRAM/RAM budgets. Expect noticeably more typos or logic wobble on tricky math/code compared to 4–8 bit."
    }
  ];

  function initChapter4() {
    const sizeRow = document.getElementById("ch4-sizes");
    const formatGrid = document.getElementById("ch4-formats");
    const footprintEl = document.getElementById("ch4-footprint");
    const savedEl = document.getElementById("ch4-saved");
    const bpwEl = document.getElementById("ch4-bpw");
    const ratioEl = document.getElementById("ch4-ratio");
    const fitEl = document.getElementById("ch4-fit");
    const gridTitle = document.getElementById("ch4-grid-title");
    const gridNote = document.getElementById("ch4-grid-note");
    const bitGrid = document.getElementById("ch4-bit-grid");
    const compareBars = document.getElementById("ch4-compare-bars");
    const notesEl = document.getElementById("ch4-notes");

    let modelB = 30;
    let activeFmtId = "awq_gguf";

    sizeRow.querySelectorAll("button[data-size]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        modelB = parseFloat(btn.getAttribute("data-size"));
        setPressed(sizeRow, "data-size", btn.getAttribute("data-size"));
        render();
      });
    });

    CH4_FORMATS.forEach(function (fmt) {
      const card = el("button", "format-card");
      card.type = "button";
      card.setAttribute("data-fmt", fmt.id);
      card.setAttribute("aria-pressed", fmt.id === activeFmtId ? "true" : "false");

      const top = el("div", "format-card-top");
      top.appendChild(el("span", "format-name", fmt.name));
      top.appendChild(el("span", "format-bpw", fmt.bpw.toFixed(1) + " bpw"));
      card.appendChild(top);
      card.appendChild(el("div", "format-desc", fmt.shortDesc));

      card.addEventListener("click", function () {
        activeFmtId = fmt.id;
        setPressed(formatGrid, "data-fmt", activeFmtId);
        render();
      });
      formatGrid.appendChild(card);
    });

    function render() {
      const fmt = CH4_FORMATS.find(function (f) { return f.id === activeFmtId; }) || CH4_FORMATS[0];
      const fp16Bytes = modelB * 1e9 * (16.0 / 8.0);
      const bytes = modelB * 1e9 * (fmt.bpw / 8.0);
      const savedBytes = Math.max(0, fp16Bytes - bytes);
      const ratio = fp16Bytes / bytes;
      const bytesGiB = bytes / GIB;

      footprintEl.textContent = fmtBytesIEC(bytes);
      savedEl.textContent = savedBytes > 0 ? "Saves " + fmtBytesIEC(savedBytes) + " vs FP16" : "Baseline (no compression)";
      bpwEl.textContent = fmt.bpw.toFixed(1) + " bpw";
      ratioEl.textContent = ratio.toFixed(2) + "×";

      if (bytesGiB <= 7.0) {
        fitEl.textContent = "Yes!";
        fitEl.style.color = "var(--green)";
      } else if (bytesGiB <= 16.0) {
        fitEl.textContent = "Split RAM";
        fitEl.style.color = "var(--amber)";
      } else {
        fitEl.textContent = "Heavy Split";
        fitEl.style.color = "var(--coral)";
      }

      gridTitle.textContent = fmt.name + " — Slices Used out of 16 Bits";
      gridNote.textContent = fmt.bpw.toFixed(1) + " / 16 bits active (" + ((fmt.bpw / 16) * 100).toFixed(0) + "% of FP16)";

      clearNode(bitGrid);
      for (let i = 0; i < 16; i += 1) {
        let cls = "bit-cell";
        let txt = String(i + 1);
        if (i < fmt.coreBits) {
          cls += " on";
          txt = "W";
        } else if (i < fmt.coreBits + fmt.salientBits) {
          cls += " salient";
          txt = "★";
        } else if (i < fmt.coreBits + fmt.salientBits + fmt.metaBits) {
          cls += " meta";
          txt = "S";
        }
        bitGrid.appendChild(el("span", cls, txt));
      }

      clearNode(compareBars);
      CH4_FORMATS.forEach(function (item) {
        const itemBytes = modelB * 1e9 * (item.bpw / 8.0);
        const pct = (itemBytes / fp16Bytes) * 100;
        const row = el("div", "bar-row bar-row-wide");
        row.appendChild(el("span", "bar-name", item.name));
        const track = el("div", "bar-track");
        const fill = el("div", "bar-fill" + (item.id === fmt.id ? " bar-fill-green" : " bar-fill-muted"));
        fill.style.width = pct.toFixed(2) + "%";
        track.appendChild(fill);
        row.appendChild(track);
        row.appendChild(el("span", "bar-stat", fmtBytesIEC(itemBytes)));
        compareBars.appendChild(row);
      });

      setBanner(
        notesEl,
        fmt.id === "iq3_xxs" ? "status-warn" : fmt.id === "fp16" ? "" : "status-good",
        fmt.name + " reality check:",
        fmt.notes
      );
    }

    render();
  }

  /* ======================================================================
   * Chapter 5: KV-Cache & Context Window Estimator (exact solver.rs math)
   * ==================================================================== */

  const KV_BYTES_MAP = {
    f16: 2.0,
    q8_0: 1.0625,
    q4_0: 0.5625
  };

  function calcKvStats(ctxTokens, kvq, hiddenSize, attnLayers, ssmLayers) {
    const kvBytesPerElem = KV_BYTES_MAP[kvq] || 1.0625;
    const kvDim = Math.max(Math.floor(hiddenSize / 4), 512);
    const perAttnLayer = 2 * ctxTokens * kvDim * kvBytesPerElem;
    const kvBytes = attnLayers * perAttnLayer;
    const ssmBytes = ssmLayers * 4 * MIB;
    return { kvBytes: kvBytes, ssmBytes: ssmBytes, totalBytes: kvBytes + ssmBytes, kvDim: kvDim };
  }

  function drawKvCanvas(canvas, ctxTokens, kvq, hiddenSize) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const logicalW = 640;
    const logicalH = 190;
    if (canvas.width !== logicalW * dpr || canvas.height !== logicalH * dpr) {
      canvas.width = logicalW * dpr;
      canvas.height = logicalH * dpr;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, logicalW, logicalH);

    const padL = 62;
    const padR = 20;
    const padT = 18;
    const padB = 34;
    const plotW = logicalW - padL - padR;
    const plotH = logicalH - padT - padB;

    const maxCtx = 128 * 1024;
    const maxFull = calcKvStats(maxCtx, kvq, hiddenSize, 52, 0).totalBytes;
    const yMax = Math.max(GIB, maxFull * 1.12);

    function xAt(tokens) {
      return padL + (tokens / maxCtx) * plotW;
    }
    function yAt(bytes) {
      return padT + plotH - (bytes / yMax) * plotH;
    }

    /* Grid lines */
    ctx.strokeStyle = "#2f2f2f";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#909090";
    ctx.font = '11px ui-monospace, "Cascadia Code", monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i += 1) {
      const val = (yMax / 4) * i;
      const y = yAt(val);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(logicalW - padR, y);
      ctx.stroke();
      ctx.fillText(fmtGiBShort(val), padL - 8, y);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    [4, 32, 64, 96, 128].forEach(function (k) {
      const x = xAt(k * 1024);
      ctx.fillText(k + "K", x, padT + plotH + 9);
    });

    /* Full Transformer line (52 attn) */
    ctx.strokeStyle = "#f0b85a";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let k = 4; k <= 128; k += 4) {
      const t = k * 1024;
      const bytes = calcKvStats(t, kvq, hiddenSize, 52, 0).totalBytes;
      if (k === 4) ctx.moveTo(xAt(t), yAt(bytes));
      else ctx.lineTo(xAt(t), yAt(bytes));
    }
    ctx.stroke();

    /* Hybrid SSM line (6 attn + 46 SSM) */
    ctx.strokeStyle = "#b39ddb";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let k = 4; k <= 128; k += 4) {
      const t = k * 1024;
      const bytes = calcKvStats(t, kvq, hiddenSize, 6, 46).totalBytes;
      if (k === 4) ctx.moveTo(xAt(t), yAt(bytes));
      else ctx.lineTo(xAt(t), yAt(bytes));
    }
    ctx.stroke();

    /* Selected context vertical marker */
    const markerX = xAt(ctxTokens);
    ctx.strokeStyle = "rgba(88, 196, 220, 0.55)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(markerX, padT);
    ctx.lineTo(markerX, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    const curFull = calcKvStats(ctxTokens, kvq, hiddenSize, 52, 0).totalBytes;
    const curHybrid = calcKvStats(ctxTokens, kvq, hiddenSize, 6, 46).totalBytes;

    ctx.fillStyle = "#f0b85a";
    ctx.beginPath();
    ctx.arc(markerX, yAt(curFull), 4.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#b39ddb";
    ctx.beginPath();
    ctx.arc(markerX, yAt(curHybrid), 4.5, 0, Math.PI * 2);
    ctx.fill();

    /* Legend */
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#f0b85a";
    ctx.fillRect(padL + 10, padT + 4, 10, 3);
    ctx.fillStyle = "#c2c2c2";
    ctx.fillText("Full Transformer (52 attn)", padL + 25, padT + 6);

    ctx.fillStyle = "#b39ddb";
    ctx.fillRect(padL + 220, padT + 4, 10, 3);
    ctx.fillStyle = "#c2c2c2";
    ctx.fillText("Hybrid SSM (6 attn + 46 SSM)", padL + 235, padT + 6);
  }

  function initChapter5() {
    const ctxInput = document.getElementById("ch5-ctx");
    const ctxVal = document.getElementById("ch5-ctx-val");
    const kvqRow = document.getElementById("ch5-kvq");
    const kvqVal = document.getElementById("ch5-kvq-val");
    const modelRow = document.getElementById("ch5-model");

    const fullEl = document.getElementById("ch5-full");
    const hybridEl = document.getElementById("ch5-hybrid");
    const ssmFlatEl = document.getElementById("ch5-ssm-flat");
    const savedPctEl = document.getElementById("ch5-saved-pct");
    const savedAbsEl = document.getElementById("ch5-saved-abs");
    const barFull = document.getElementById("ch5-bar-full");
    const barHybrid = document.getElementById("ch5-bar-hybrid");
    const statFull = document.getElementById("ch5-stat-full");
    const statHybrid = document.getElementById("ch5-stat-hybrid");
    const formulaNote = document.getElementById("ch5-formula-note");

    const canvas = document.getElementById("ch5-canvas");

    let kvq = "q8_0";
    let hiddenSize = 6144;

    kvqRow.querySelectorAll("button[data-kvq]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        kvq = btn.getAttribute("data-kvq");
        setPressed(kvqRow, "data-kvq", kvq);
        render();
      });
    });

    modelRow.querySelectorAll("button[data-hidden]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        hiddenSize = parseInt(btn.getAttribute("data-hidden"), 10);
        setPressed(modelRow, "data-hidden", btn.getAttribute("data-hidden"));
        render();
      });
    });

    function render() {
      const ctxK = parseInt(ctxInput.value, 10);
      const ctxTokens = ctxK * 1024;
      ctxVal.textContent = ctxTokens.toLocaleString("en-US") + " tokens (" + ctxK + "K)";
      kvqVal.textContent = kvq;

      const full = calcKvStats(ctxTokens, kvq, hiddenSize, 52, 0);
      const hybrid = calcKvStats(ctxTokens, kvq, hiddenSize, 6, 46);
      const saved = Math.max(0, full.totalBytes - hybrid.totalBytes);
      const savedPct = full.totalBytes > 0 ? (saved / full.totalBytes) * 100 : 0;

      fullEl.textContent = fmtBytesIEC(full.totalBytes);
      hybridEl.textContent = fmtBytesIEC(hybrid.totalBytes);
      ssmFlatEl.textContent = fmtBytesIEC(hybrid.ssmBytes) + " flat SSM state + " + fmtBytesIEC(hybrid.kvBytes) + " KV";
      savedPctEl.textContent = savedPct.toFixed(1) + "% smaller";
      savedAbsEl.textContent = "Saves " + fmtBytesIEC(saved);

      barFull.style.width = "100%";
      barHybrid.style.width = ((hybrid.totalBytes / Math.max(1, full.totalBytes)) * 100).toFixed(2) + "%";
      statFull.textContent = fmtGiBShort(full.totalBytes);
      statHybrid.textContent = fmtGiBShort(hybrid.totalBytes);
      formulaNote.textContent = "kv_dim=" + full.kvDim + " · 2 × ctx × kv_dim × " + KV_BYTES_MAP[kvq] + " B";

      drawKvCanvas(canvas, ctxTokens, kvq, hiddenSize);
    }

    ctxInput.addEventListener("input", render);
    render();
  }

  /* ======================================================================
   * Chapter 6: Interactive Engine Picker & Copyable Snippets
   * ==================================================================== */

  const CH6_HARDWARE = [
    { id: "rtx8", label: "8GB RTX / Consumer GPU" },
    { id: "blackwell", label: "Blackwell RTX 50-series" },
    { id: "moe_rig", label: "GPU + Big RAM MoE Rig" },
    { id: "cpu", label: "CPU-only Laptop" },
    { id: "multi_gpu", label: "Multi-GPU Server" }
  ];

  const CH6_GOALS = [
    { id: "speed", label: "Max Speed" },
    { id: "quality", label: "Max Quality" },
    { id: "context", label: "Max Context" },
    { id: "exp70", label: "70B Experiment" }
  ];

  function recommendEngine(hwId, goalId) {
    if (goalId === "exp70" && (hwId === "rtx8" || hwId === "cpu")) {
      return {
        backend: "airllm_stream",
        format: "gguf",
        quant: "IQ3_XXS / Q4",
        mode: "balanced",
        preset: "hybrid-awq-gguf",
        model: "local-models/llama-70b.gguf",
        paramsB: 70,
        layers: 80,
        attnLayers: 80,
        arch: "dense",
        tone: "status-warn",
        reason: "70B overflows consumer VRAM+RAM on this rig, so Metamorphosis picks airllm_stream with the Rust tokio + memmap2 shard ring buffer. Expect slow NVMe-paced tokens — honest, survivable, zero OOM crash."
      };
    }
    if (hwId === "cpu") {
      return {
        backend: "llamacpp",
        format: "gguf",
        quant: goalId === "quality" ? "Q8_0" : "IQ3_XXS+Q6_K",
        mode: goalId === "context" ? "max-context" : goalId === "speed" ? "max-speed" : "balanced",
        preset: "hybrid-awq-gguf",
        model: goalId === "quality" ? "local-models/model-14b-q8.gguf" : "local-models/model-8b-q4.gguf",
        paramsB: goalId === "quality" ? 14 : 8,
        layers: goalId === "quality" ? 40 : 32,
        attnLayers: goalId === "quality" ? 40 : 32,
        arch: "dense",
        tone: "",
        reason: "No GPU detected: llama.cpp is the undisputed CPU workhorse using AVX2/AVX-512 SIMD kernels. Keep model sizes modest for comfortable chat speed and use q4_0 KV in max-context mode."
      };
    }
    if (hwId === "blackwell") {
      if (goalId === "exp70") {
        return {
          backend: "llamacpp",
          format: "mxfp4",
          quant: "MXFP4",
          mode: "balanced",
          preset: "mxfp4",
          model: "local-models/model-70b-mxfp4",
          paramsB: 70,
          layers: 80,
          attnLayers: 80,
          arch: "dense",
          tone: "status-good",
          reason: "Blackwell unlocks native FP4 tensor cores! Pairing MXFP4 with hybrid VRAM/RAM offload keeps big experiments fast when weights stay in RAM and blazing when they fit in VRAM."
        };
      }
      return {
        backend: goalId === "context" ? "vllm" : "llamacpp",
        format: "mxfp4",
        quant: goalId === "speed" ? "NVFP4" : "MXFP4",
        mode: goalId === "context" ? "max-context" : goalId === "speed" ? "max-speed" : "balanced",
        preset: "mxfp4",
        model: "local-models/hybrid-30b-a3b-mxfp4",
        paramsB: 30,
        layers: 52,
        attnLayers: 6,
        arch: "hybrid-ssm-moe",
        tone: "status-good",
        reason: "Native FP4 hardware! NVFP4/MXFP4 cuts memory ~3.6× versus FP16 while using Blackwell tensor cores directly. Add LMCache/HiCache offload via vLLM when chasing huge contexts."
      };
    }
    if (hwId === "moe_rig") {
      return {
        backend: "ktransformers",
        format: "hybrid-awq-gguf",
        quant: goalId === "quality" ? "Q6_K attn / Q4 exp" : "IQ3_XXS+Q6_K",
        mode: goalId === "context" ? "max-context" : goalId === "speed" ? "max-speed" : "balanced",
        preset: "hybrid-awq-gguf",
        model: goalId === "exp70" ? "local-models/moe-70b-a8b.gguf" : "local-models/hybrid-30b-a3b.gguf",
        paramsB: goalId === "exp70" ? 70 : 30,
        layers: goalId === "exp70" ? 64 : 52,
        attnLayers: 6,
        arch: "hybrid-ssm-moe",
        tone: "status-good",
        reason: "MoE dream setup! KTransformers pins hot attention/shared layers on your GPU while executing sleeping routed experts out of big, fast system RAM — avoiding NVMe streaming completely."
      };
    }
    if (hwId === "multi_gpu") {
      const useSglang = goalId === "context";
      return {
        backend: useSglang ? "sglang" : "vllm",
        format: goalId === "quality" ? "safetensors" : "mxfp4",
        quant: goalId === "quality" ? "FP16 / BF16" : "MXFP4 / FP8",
        mode: goalId === "context" ? "max-context" : "max-speed",
        preset: "mxfp4",
        model: goalId === "exp70" ? "local-models/model-70b" : "local-models/model-32b",
        paramsB: goalId === "exp70" ? 70 : 32,
        layers: goalId === "exp70" ? 80 : 64,
        attnLayers: goalId === "exp70" ? 80 : 64,
        arch: "dense",
        tone: "status-good",
        reason: useSglang
          ? "SGLang with HiCache shines for massive shared prefixes and long multi-turn contexts across multiple GPUs (with RAM/SSD L3 KV spill caps built in)."
          : "vLLM dominates multi-user continuous batching and throughput across multiple GPUs, with LMCache MP ready if your KV-cache outgrows VRAM."
      };
    }
    /* Default: 8GB RTX / Consumer GPU */
    if (goalId === "speed") {
      return {
        backend: "exllamav3",
        format: "exl3",
        quant: "EXL3 (~4.0 bpw)",
        mode: "max-speed",
        preset: "exl3",
        model: "local-models/model-8b-exl3",
        paramsB: 8,
        layers: 32,
        attnLayers: 32,
        arch: "dense",
        tone: "status-good",
        reason: "When a quantized model fits completely inside 8 GB VRAM, ExLlamaV3 delivers slick single-user GPU throughput with zero PCIe split overhead."
      };
    }
    if (goalId === "context") {
      return {
        backend: "ktransformers",
        format: "hybrid-awq-gguf",
        quant: "IQ3_XXS+Q6_K",
        mode: "max-context",
        preset: "hybrid-awq-gguf",
        model: "local-models/hybrid-30b-a3b.gguf",
        paramsB: 30,
        layers: 52,
        attnLayers: 6,
        arch: "hybrid-ssm-moe",
        tone: "status-good",
        reason: "Hybrid SSM-MoE keeps only 6 layers of q4_0 KV-cache growing, freeing your precious 8 GB desk for hot layers while stretching context windows way further."
      };
    }
    return {
      backend: "llamacpp",
      format: "hybrid-awq-gguf",
      quant: goalId === "quality" ? "Q6_K attn / Q4 exp" : "IQ3_XXS+Q6_K",
      mode: "balanced",
      preset: "hybrid-awq-gguf",
      model: "local-models/hybrid-30b-a3b.gguf",
      paramsB: 30,
      layers: 52,
      attnLayers: 6,
      arch: "hybrid-ssm-moe",
      tone: "status-good",
      reason: "Best consumer sweet spot: pack a hybrid AWQ+GGUF recipe protecting salient attention channels, then let llama.cpp split layers cleanly between your 8 GB GPU and system RAM."
    };
  }

  function copyTextSafe(text, btn) {
    function done(ok) {
      const orig = btn.getAttribute("data-orig-label") || btn.textContent;
      if (!btn.getAttribute("data-orig-label")) {
        btn.setAttribute("data-orig-label", orig);
      }
      btn.textContent = ok ? "Copied!" : "Select & copy";
      window.setTimeout(function () {
        btn.textContent = orig;
      }, 1500);
    }

    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      navigator.clipboard.writeText(text).then(function () {
        done(true);
      }).catch(function () {
        fallbackCopy(text, done);
      });
    } else {
      fallbackCopy(text, done);
    }
  }

  function fallbackCopy(text, done) {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "readonly");
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      done(Boolean(ok));
    } catch (_err) {
      done(false);
    }
  }

  function initChapter6() {
    const hwRow = document.getElementById("ch6-hw");
    const goalRow = document.getElementById("ch6-goal");
    const expCheckbox = document.getElementById("ch6-exp-cuda");

    const recBackend = document.getElementById("ch6-rec-backend");
    const recMode = document.getElementById("ch6-rec-mode");
    const recFormat = document.getElementById("ch6-rec-format");
    const recQuant = document.getElementById("ch6-rec-quant");
    const recPreset = document.getElementById("ch6-rec-preset");
    const recReason = document.getElementById("ch6-rec-reason");
    const cliCode = document.getElementById("ch6-cli-code");
    const pyCode = document.getElementById("ch6-py-code");

    let hwId = "rtx8";
    let goalId = "quality";

    CH6_HARDWARE.forEach(function (item) {
      const btn = el("button", "pill", item.label);
      btn.type = "button";
      btn.setAttribute("data-hw", item.id);
      btn.setAttribute("aria-pressed", item.id === hwId ? "true" : "false");
      btn.addEventListener("click", function () {
        hwId = item.id;
        setPressed(hwRow, "data-hw", hwId);
        render();
      });
      hwRow.appendChild(btn);
    });

    CH6_GOALS.forEach(function (item) {
      const btn = el("button", "pill", item.label);
      btn.type = "button";
      btn.setAttribute("data-goal", item.id);
      btn.setAttribute("aria-pressed", item.id === goalId ? "true" : "false");
      btn.addEventListener("click", function () {
        goalId = item.id;
        setPressed(goalRow, "data-goal", goalId);
        render();
      });
      goalRow.appendChild(btn);
    });

    document.querySelectorAll("[data-copy-target]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const target = document.getElementById(btn.getAttribute("data-copy-target"));
        if (target) copyTextSafe(target.textContent, btn);
      });
    });

    function render() {
      const rec = recommendEngine(hwId, goalId);
      const exp = expCheckbox.checked;
      const expFlag = exp ? " --experimental-cuda" : "";

      recBackend.textContent = rec.backend;
      recMode.textContent = "mode: " + rec.mode;
      recFormat.textContent = rec.format;
      recQuant.textContent = rec.quant;
      recPreset.textContent = rec.preset;

      const expNote = exp
        ? " Opt-in --experimental-cuda included: Metamorphosis probes optional CUDA kernel builds and falls back honestly if unavailable."
        : "";
      setBanner(recReason, rec.tone, "Why this combo:", rec.reason + expNote);

      const cliLines = [
        "# 1. Probe hardware honestly (safe without GPU)",
        "morph probe",
        "",
        "# 2. Solve VRAM / RAM / NVMe layer plan",
        "morph plan " + rec.paramsB + " --layers " + rec.layers + " --attn-layers " + rec.attnLayers +
          " --arch " + rec.arch + " --format " + rec.format + " --mode " + rec.mode,
        "",
        "# 3. Write hybrid quantization sidecar & recipe",
        "morph pack " + rec.model + " --preset " + rec.preset + " --target-vram " + (hwId === "rtx8" ? "8" : hwId === "cpu" ? "1" : "16"),
        "",
        "# 4. Inspect load plan or start the local router / book",
        "morph run " + rec.model + " --backend " + rec.backend + " --mode " + rec.mode +
          " --arch " + rec.arch + " --layers " + rec.layers + " --attn-layers " + rec.attnLayers + expFlag + " --dry-run",
        "morph serve " + rec.model + " --backend " + rec.backend + " --mode " + rec.mode + expFlag,
        "morph book"
      ];
      cliCode.textContent = cliLines.join("\n");

      const pyLines = [
        "import metamorphosis_core as morph",
        "",
        "hw = morph.probe()",
        "tier_plan = morph.plan(",
        "    " + rec.paramsB + ",",
        "    layers=" + rec.layers + ",",
        "    attention_layers=" + rec.attnLayers + ",",
        '    arch="' + rec.arch + '",',
        '    fmt="' + rec.format + '",',
        '    mode="' + rec.mode + '",',
        "    hw=hw,",
        ")",
        'recipe = morph.pack_hybrid("' + rec.model + '", preset="' + rec.preset + '")',
        'adapter = morph.get_adapter("' + rec.backend + '")',
        'load_plan = adapter.build_load_plan("' + rec.model + '", tier_plan)'
      ];
      if (rec.backend === "vllm" || rec.backend === "sglang") {
        const kvEngine = rec.backend === "sglang" ? "sglang_hicache" : "lmcache";
        pyLines.push('kv_cfg = morph.build_kv_offload_config(tier_plan, hw=hw, engine="' + kvEngine + '")');
      }
      if (exp) {
        pyLines.push("cuda_info = morph.experimental_cuda_status(enabled=True)");
        pyLines.push('print("experimental_cuda:", cuda_info["status"])');
      }
      pyLines.push('print("backend:", tier_plan["recommended_backend"], "quant:", tier_plan["recommended_quant"])');
      pyCode.textContent = pyLines.join("\n");
    }

    expCheckbox.addEventListener("change", render);
    render();
  }

  /* ======================================================================
   * End-of-Book Self-Check Quiz
   * ==================================================================== */

  const QUIZ_QUESTIONS = [
    {
      chapter: "Chapter 1 · Softmax & Temperature",
      question: "What happens when you crank Temperature from 0.1 up to 1.8?",
      options: [
        "The model downloads twice as many parameters from disk.",
        "Probability mass flattens out so lower-ranked, quirkier tokens get a real chance to be sampled.",
        "Attention turns off and the model only outputs punctuation.",
        "VRAM usage doubles immediately."
      ],
      answer: 1,
      explain: "Temperature divides the logits before softmax. Higher T squashes gaps between winners and underdogs — same brain, spicier dice roll!"
    },
    {
      chapter: "Chapter 2 · MoE Parameters",
      question: "A 30B-A3B MoE model only activates 3B params per token. How much weight memory does it still need to store?",
      options: [
        "Only 3B worth, because sleeping experts evaporate automatically.",
        "Zero memory after the first token.",
        "All 30B worth across VRAM/RAM, because the router can pick different experts on the next token.",
        "Exactly 60B worth, one copy per token."
      ],
      answer: 2,
      explain: "MoE slashes active compute per token, not total stored weights — every sleeping specialist still needs a desk or closet shelf."
    },
    {
      chapter: "Chapter 3 · Memory Tiers",
      question: "In the desk / closet / warehouse analogy, what happens when a model spills past both VRAM and RAM into NVMe streaming?",
      options: [
        "It runs at 120 tok/s on any 2012 toaster.",
        "Metamorphosis fakes fast benchmark numbers to cheer you up.",
        "It can still run via ring-buffer shard streaming, but expect slow, patient token generation.",
        "Your SSD turns into HBM3e overnight."
      ],
      answer: 2,
      explain: "NVMe streaming lets tiny rigs experiment with huge models without OOM crashing — physics just charges a hefty latency tax."
    },
    {
      chapter: "Chapter 4 · Quantization Pizza",
      question: "Why does AWQ+GGUF Hybrid usually taste better than naive uniform rounding at ~4.5 bpw?",
      options: [
        "It protects salient 'topping' channels (guided by activation scales) instead of flattening everything blindly.",
        "It adds extra pineapple to every matrix multiply.",
        "It secretly stores FP16 weights inside the CPU cache.",
        "It skips reading the prompt entirely."
      ],
      answer: 0,
      explain: "Keeping high-impact attention and salient channels sharper preserves quality far better than crushing every single weight equally."
    },
    {
      chapter: "Chapter 5 · KV-Cache & Hybrid SSM",
      question: "Why does a Hybrid Mamba-SSM model (6 attn + 46 SSM layers) crush a 52-layer Transformer on memory at 128K context?",
      options: [
        "Because 46 SSM layers keep a tiny constant-size recurrent state instead of a growing pile of KV sticky notes.",
        "Because Mamba forgets your entire prompt every 5 tokens.",
        "Because attention layers ignore quantization.",
        "Because SSM models run exclusively in browser cookies."
      ],
      answer: 0,
      explain: "Only the 6 attention layers grow linearly with context length; the 46 SSM layers hold a flat recurrent state (~4 MiB/layer in the solver estimate)."
    },
    {
      chapter: "Chapter 6 · Engines & Experimental CUDA",
      question: "What happens with Metamorphosis's --experimental-cuda flag?",
      options: [
        "It is forced ON by default and crashes any CPU-only laptop.",
        "It replaces llama.cpp, vLLM, and Python completely.",
        "It is strictly opt-in; by default morph orchestrates existing engines and reports CUDA kernel status honestly.",
        "It upgrades an RTX 3060 into a Blackwell chip via firmware."
      ],
      answer: 2,
      explain: "Orchestrate, don't reinvent! Standard runs wrap battle-tested runtimes safely, and --experimental-cuda is opt-in with honest status reporting."
    }
  ];

  function initQuiz() {
    const list = document.getElementById("quiz-list");
    const scoreEl = document.getElementById("quiz-score");
    const badgeEl = document.getElementById("quiz-badge");
    const verdictEl = document.getElementById("quiz-verdict");
    const resetBtn = document.getElementById("quiz-reset");

    const answers = new Map();

    function verdictFor(correct, answered) {
      if (answered < QUIZ_QUESTIONS.length) {
        return "Keep going — " + (QUIZ_QUESTIONS.length - answered) + " question(s) left.";
      }
      if (correct === 6) return "6/6 Certified GPU Whisperer! Your desk, closet, and warehouse are proud of you.";
      if (correct === 5) return "5/6 Strong flex! You basically owe nobody an OOM apology anymore.";
      if (correct >= 3) return correct + "/6 Solid grip! Replay one or two interactive labs above and you'll ace it.";
      return correct + "/6 Zero shame — poke the sliders above and take another lap!";
    }

    function updateSummary() {
      let correct = 0;
      answers.forEach(function (pickedIdx, qIdx) {
        if (pickedIdx === QUIZ_QUESTIONS[qIdx].answer) correct += 1;
      });
      const answered = answers.size;
      scoreEl.textContent = answered + " / " + QUIZ_QUESTIONS.length + " answered · " + correct + " correct";
      badgeEl.textContent = correct + " / " + QUIZ_QUESTIONS.length;
      verdictEl.textContent = verdictFor(correct, answered);
      if (answered === QUIZ_QUESTIONS.length) {
        markSectionDone("quiz");
      }
    }

    function renderQuiz() {
      clearNode(list);
      QUIZ_QUESTIONS.forEach(function (q, qIdx) {
        const card = el("section", "quiz-card");
        card.appendChild(el("div", "quiz-q-meta", "Question " + (qIdx + 1) + " · " + q.chapter));
        card.appendChild(el("h3", "quiz-q-text", q.question));

        const optsWrap = el("div", "quiz-options");
        const picked = answers.has(qIdx) ? answers.get(qIdx) : null;

        q.options.forEach(function (optText, optIdx) {
          const btn = el("button", "quiz-opt", String.fromCharCode(65 + optIdx) + ". " + optText);
          btn.type = "button";
          if (picked !== null) {
            btn.disabled = true;
            if (optIdx === q.answer) btn.classList.add("is-correct");
            else if (optIdx === picked) btn.classList.add("is-wrong");
          }
          btn.addEventListener("click", function () {
            answers.set(qIdx, optIdx);
            renderQuiz();
            updateSummary();
          });
          optsWrap.appendChild(btn);
        });
        card.appendChild(optsWrap);

        if (picked !== null) {
          const right = picked === q.answer;
          const fb = el(
            "div",
            "quiz-feedback " + (right ? "good" : "bad"),
            (right ? "Spot on! " : "Not quite — ") + q.explain
          );
          card.appendChild(fb);
        }

        list.appendChild(card);
      });
    }

    resetBtn.addEventListener("click", function () {
      answers.clear();
      renderQuiz();
      updateSummary();
    });

    renderQuiz();
    updateSummary();
  }

  /* ======================================================================
   * Boot
   * ==================================================================== */

  document.addEventListener("DOMContentLoaded", function () {
    initNavigation();
    initChapter1();
    initChapter2();
    initChapter3();
    initChapter4();
    initChapter5();
    initChapter6();
    initQuiz();
  });
}());
