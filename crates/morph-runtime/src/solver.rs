use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::probe::HardwareProfile;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const CUDA_OVERHEAD_BYTES: u64 = 512 * MIB;
const DRAFT_VRAM_HEADROOM_BYTES: u64 = 512 * MIB;
const SSM_STATE_BYTES_PER_LAYER: u64 = 4 * MIB;
const RAM_BUDGET_FRACTION: f64 = 0.82;
const MAX_VRAM_STATE_FRACTION: f64 = 0.45;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct ModelMeta {
    pub name: String,
    pub total_params_b: f64,
    pub layer_count: u32,
    pub attention_layer_count: Option<u32>,
    pub hidden_size: u32,
    pub arch: String,
    pub active_params_b: Option<f64>,
    pub format: String,
    pub estimated_bytes: Option<u64>,
}

impl Default for ModelMeta {
    fn default() -> Self {
        Self {
            name: "custom-model".to_string(),
            total_params_b: 0.0,
            layer_count: 0,
            attention_layer_count: None,
            hidden_size: 0,
            arch: "dense".to_string(),
            active_params_b: None,
            format: "gguf".to_string(),
            estimated_bytes: None,
        }
    }
}

impl ModelMeta {
    pub fn effective_hidden_size(&self) -> u32 {
        if self.hidden_size > 0 {
            return self.hidden_size;
        }
        let p = self.total_params_b;
        if p <= 8.0 {
            4096
        } else if p <= 16.0 {
            5120
        } else if p <= 35.0 {
            6144
        } else if p <= 75.0 {
            8192
        } else {
            12288
        }
    }

    pub fn effective_attention_layer_count(&self) -> u32 {
        self.attention_layer_count
            .unwrap_or(self.layer_count)
            .min(self.layer_count)
    }

    pub fn effective_active_params_b(&self) -> f64 {
        if let Some(active) = self.active_params_b {
            return active;
        }
        match self.arch.trim().to_ascii_lowercase().as_str() {
            "moe" | "hybrid-ssm-moe" => (self.total_params_b * 0.15).max(1.0),
            _ => self.total_params_b,
        }
    }

    pub fn effective_estimated_bytes(&self) -> u64 {
        if let Some(bytes) = self.estimated_bytes {
            if bytes > 0 {
                return bytes;
            }
        }
        let bpp = match self.format.trim().to_ascii_lowercase().as_str() {
            "mxfp4" => 0.55,
            "exl3" | "hybrid-awq-gguf" => 0.5625,
            "gguf" => 0.60,
            "safetensors" | "hf-transformers" => 2.0,
            _ => 0.60,
        };
        (self.total_params_b.max(0.0) * 1e9 * bpp) as u64
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum SolveMode {
    MaxSpeed,
    Balanced,
    MaxContext,
}

impl SolveMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::MaxSpeed => "max-speed",
            Self::Balanced => "balanced",
            Self::MaxContext => "max-context",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        let normalized = raw.trim().to_ascii_lowercase().replace('_', "-");
        match normalized.as_str() {
            "max-speed" => Ok(Self::MaxSpeed),
            "balanced" => Ok(Self::Balanced),
            "max-context" => Ok(Self::MaxContext),
            other => Err(format!(
                "invalid solve mode '{other}': expected 'max-speed', 'balanced', or 'max-context'"
            )),
        }
    }
}

impl FromStr for SolveMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct TierPlan {
    pub model_name: String,
    pub arch: String,
    pub format: String,
    pub mode: String,
    pub total_layers: u32,
    pub attention_layer_count: u32,
    pub ssm_layer_count: u32,
    pub vram_layers: u32,
    pub pinned_ram_layers: u32,
    pub nvme_stream_layers: u32,
    pub vram_weights_bytes: u64,
    pub pinned_ram_weights_bytes: u64,
    pub nvme_weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub ssm_state_bytes: u64,
    pub draft_reservation_bytes: u64,
    pub vram_budget_bytes: u64,
    pub ram_budget_bytes: u64,
    pub target_context_tokens: u32,
    pub kv_cache_quant: String,
    pub recommended_quant: String,
    pub recommended_backend: String,
    pub supports_native_fp4: bool,
    pub warnings: Vec<String>,
}

pub fn solve_plan(
    hw: &HardwareProfile,
    meta: &ModelMeta,
    mode: SolveMode,
    draft_model_mb: u64,
) -> TierPlan {
    let arch = meta.arch.trim().to_ascii_lowercase();
    let format = meta.format.trim().to_ascii_lowercase();
    let total_layers = meta.layer_count;
    let attention_layer_count = meta.effective_attention_layer_count();
    let ssm_layer_count = total_layers.saturating_sub(attention_layer_count);
    let hidden_size = meta.effective_hidden_size();
    let estimated_bytes = meta.effective_estimated_bytes();
    let _active_params_b = meta.effective_active_params_b();

    let (kv_cache_quant, kv_bytes_per_elem, target_context_tokens) = match mode {
        SolveMode::MaxSpeed => ("f16", 2.0_f64, 4096_u32),
        SolveMode::Balanced => (
            "q8_0",
            1.0625_f64,
            if hw.vram_free_bytes == 0 {
                8192_u32
            } else {
                16384_u32
            },
        ),
        SolveMode::MaxContext => ("q4_0", 0.5625_f64, 32768_u32),
    };

    let kv_dim = (hidden_size / 4).max(512);
    let per_attn_layer_kv =
        (2.0 * target_context_tokens as f64 * kv_dim as f64 * kv_bytes_per_elem) as u64;
    let kv_cache_bytes = (attention_layer_count as u64).saturating_mul(per_attn_layer_kv);
    let ssm_state_bytes = (ssm_layer_count as u64).saturating_mul(SSM_STATE_BYTES_PER_LAYER);

    let overhead = if hw.vram_free_bytes > GIB {
        CUDA_OVERHEAD_BYTES
    } else {
        0
    };
    let vram_budget_bytes = hw.vram_free_bytes.saturating_sub(overhead);
    let ram_budget_bytes = (hw.available_ram_bytes as f64 * RAM_BUDGET_FRACTION) as u64;

    let mut warnings = Vec::new();
    let mut draft_reservation_bytes = 0_u64;
    if draft_model_mb > 0 {
        let draft_bytes = draft_model_mb.saturating_mul(MIB);
        if vram_budget_bytes > draft_bytes.saturating_add(DRAFT_VRAM_HEADROOM_BYTES) {
            draft_reservation_bytes = draft_bytes;
        } else {
            warnings.push(format!(
                "Speculative draft model ({draft_model_mb} MiB) exceeds VRAM headroom (requires > {} MiB free budget); spilling draft model to RAM.",
                draft_model_mb.saturating_add(512)
            ));
        }
    }

    let vram_after_draft = vram_budget_bytes.saturating_sub(draft_reservation_bytes);
    let total_state_bytes = kv_cache_bytes.saturating_add(ssm_state_bytes);
    let vram_state_cap =
        ((vram_budget_bytes as f64 * MAX_VRAM_STATE_FRACTION) as u64).min(vram_after_draft);
    let state_in_vram = total_state_bytes.min(vram_state_cap);
    let state_spill_to_ram = total_state_bytes.saturating_sub(state_in_vram);
    if state_spill_to_ram > 0 {
        warnings.push(format!(
            "KV/SSM state spilled to RAM ({:.1} MiB in VRAM, {:.1} MiB in RAM).",
            state_in_vram as f64 / MIB as f64,
            state_spill_to_ram as f64 / MIB as f64
        ));
    }

    let usable_vram_for_weights = vram_after_draft.saturating_sub(state_in_vram);
    let usable_ram_for_weights = ram_budget_bytes.saturating_sub(state_spill_to_ram);

    let (
        vram_layers,
        pinned_ram_layers,
        nvme_stream_layers,
        vram_weights_bytes,
        pinned_ram_weights_bytes,
        nvme_weights_bytes,
    ) = if total_layers == 0 {
        (0, 0, 0, 0, 0, estimated_bytes)
    } else if estimated_bytes == 0 {
        if hw.vram_free_bytes > 0 {
            (total_layers, 0, 0, 0, 0, 0)
        } else {
            (0, total_layers, 0, 0, 0, 0)
        }
    } else {
        let bytes_per_layer = estimated_bytes.div_ceil(total_layers as u64);
        let vram = (usable_vram_for_weights / bytes_per_layer).min(total_layers as u64) as u32;
        let rem_layers_after_vram = total_layers - vram;
        let ram =
            (usable_ram_for_weights / bytes_per_layer).min(rem_layers_after_vram as u64) as u32;
        let nvme = rem_layers_after_vram - ram;

        let vram_w = (vram as u64).saturating_mul(bytes_per_layer).min(estimated_bytes);
        let rem_w = estimated_bytes.saturating_sub(vram_w);
        let ram_w = (ram as u64).saturating_mul(bytes_per_layer).min(rem_w);
        let nvme_w = rem_w.saturating_sub(ram_w);
        (vram, ram, nvme, vram_w, ram_w, nvme_w)
    };

    let recommended_quant = if hw.supports_native_fp4 {
        if mode == SolveMode::MaxSpeed && nvme_stream_layers == 0 {
            "NVFP4"
        } else {
            "MXFP4"
        }
    } else if hw.gpu_available && pinned_ram_layers == 0 && nvme_stream_layers == 0 {
        "EXL3"
    } else {
        "IQ3_XXS+Q6_K"
    };

    let recommended_backend = if nvme_stream_layers > 0 {
        "airllm_stream"
    } else if format == "hf-transformers" || format == "safetensors" {
        "transformers"
    } else if format == "exl3" && hw.gpu_available && pinned_ram_layers == 0 {
        "exllamav3"
    } else if (arch == "moe" || arch == "hybrid-ssm-moe")
        && hw.gpu_available
        && pinned_ram_layers > 0
    {
        "ktransformers"
    } else {
        "llamacpp"
    };

    if hw.vram_free_bytes == 0 {
        warnings.push(
            "Running in cpu_only mode (0 bytes free VRAM); no GPU acceleration available."
                .to_string(),
        );
    }
    if pinned_ram_layers > 0 {
        warnings.push(format!(
            "PCIe/CPU split offload active: {pinned_ram_layers}/{total_layers} layers pinned in system RAM."
        ));
    }
    if nvme_stream_layers > 0 {
        warnings.push(format!(
            "Slow NVMe shard streaming required: {nvme_stream_layers}/{total_layers} layers exceed VRAM+RAM budgets; expect slow token generation."
        ));
    }

    TierPlan {
        model_name: meta.name.clone(),
        arch,
        format,
        mode: mode.as_str().to_string(),
        total_layers,
        attention_layer_count,
        ssm_layer_count,
        vram_layers,
        pinned_ram_layers,
        nvme_stream_layers,
        vram_weights_bytes,
        pinned_ram_weights_bytes,
        nvme_weights_bytes,
        kv_cache_bytes,
        ssm_state_bytes,
        draft_reservation_bytes,
        vram_budget_bytes,
        ram_budget_bytes,
        target_context_tokens,
        kv_cache_quant: kv_cache_quant.to_string(),
        recommended_quant: recommended_quant.to_string(),
        recommended_backend: recommended_backend.to_string(),
        supports_native_fp4: hw.supports_native_fp4,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_hw(vram_gb: u64, ram_gb: u64, supports_fp4: bool) -> HardwareProfile {
        let gpu_available = vram_gb > 0;
        HardwareProfile {
            cpu_brand: "Test CPU".to_string(),
            physical_cores: 8,
            logical_cores: 16,
            avx2: true,
            avx512: false,
            total_ram_bytes: ram_gb * GIB,
            available_ram_bytes: ram_gb * GIB,
            os_name: "Linux".to_string(),
            is_wsl2: false,
            gpu_available,
            gpu_name: if gpu_available {
                Some(if supports_fp4 {
                    "RTX 5060".to_string()
                } else {
                    "RTX 4060".to_string()
                })
            } else {
                None
            },
            vram_total_bytes: vram_gb * GIB,
            vram_free_bytes: vram_gb * GIB,
            cuda_compute_capability: if gpu_available {
                Some(if supports_fp4 { "12.0" } else { "8.9" }.to_string())
            } else {
                None
            },
            cuda_major: if gpu_available {
                Some(if supports_fp4 { 12 } else { 8 })
            } else {
                None
            },
            cuda_minor: if gpu_available {
                Some(if supports_fp4 { 0 } else { 9 })
            } else {
                None
            },
            supports_native_fp4: supports_fp4,
            probe_mode: if gpu_available {
                "nvml".to_string()
            } else {
                "cpu_only".to_string()
            },
        }
    }

    #[test]
    fn test_blackwell_8gb_16gb_30b_moe() {
        let hw = mock_hw(8, 16, true);
        let meta = ModelMeta {
            name: "qwen3-30b-a3b".to_string(),
            total_params_b: 30.0,
            layer_count: 48,
            attention_layer_count: None,
            hidden_size: 0,
            arch: "moe".to_string(),
            active_params_b: Some(3.0),
            format: "mxfp4".to_string(),
            estimated_bytes: None,
        };
        let plan = solve_plan(&hw, &meta, SolveMode::Balanced, 0);
        assert!(plan.supports_native_fp4);
        assert_eq!(plan.recommended_quant, "MXFP4");
        assert_eq!(plan.recommended_backend, "ktransformers");
        assert_eq!(
            plan.vram_layers + plan.pinned_ram_layers + plan.nvme_stream_layers,
            48
        );
        assert!(plan.vram_layers > 0);
        assert!(plan.pinned_ram_layers > 0);
        assert_eq!(plan.nvme_stream_layers, 0);
        assert_eq!(
            plan.vram_weights_bytes + plan.pinned_ram_weights_bytes + plan.nvme_weights_bytes,
            meta.effective_estimated_bytes()
        );
        assert!(plan.warnings.iter().any(|w| w.contains("split offload")));
        assert_eq!(meta.effective_active_params_b(), 3.0);
    }

    #[test]
    fn test_hybrid_ssm_moe_strictly_lower_kv_cache_than_full_attention() {
        let hw = mock_hw(8, 16, false);
        let hybrid = ModelMeta {
            name: "hybrid-30b-ssm-moe".to_string(),
            total_params_b: 30.0,
            layer_count: 52,
            attention_layer_count: Some(6),
            hidden_size: 6144,
            arch: "hybrid-ssm-moe".to_string(),
            active_params_b: Some(3.0),
            format: "gguf".to_string(),
            estimated_bytes: None,
        };
        let full_attn = ModelMeta {
            attention_layer_count: Some(52),
            ..hybrid.clone()
        };

        let hybrid_plan = solve_plan(&hw, &hybrid, SolveMode::Balanced, 0);
        let full_plan = solve_plan(&hw, &full_attn, SolveMode::Balanced, 0);

        assert_eq!(hybrid_plan.attention_layer_count, 6);
        assert_eq!(hybrid_plan.ssm_layer_count, 46);
        assert_eq!(hybrid_plan.ssm_state_bytes, 46 * 4 * MIB);
        assert_eq!(full_plan.attention_layer_count, 52);
        assert_eq!(full_plan.ssm_layer_count, 0);
        assert_eq!(full_plan.ssm_state_bytes, 0);
        assert!(
            hybrid_plan.kv_cache_bytes < full_plan.kv_cache_bytes,
            "hybrid KV ({}) must be strictly smaller than full-attn KV ({})",
            hybrid_plan.kv_cache_bytes,
            full_plan.kv_cache_bytes
        );
        assert!(hybrid_plan.vram_layers >= full_plan.vram_layers);
    }

    #[test]
    fn test_8gb_16gb_70b_dense_spills_to_nvme_stream() {
        let hw = mock_hw(8, 16, false);
        let meta = ModelMeta {
            name: "llama-70b-dense".to_string(),
            total_params_b: 70.0,
            layer_count: 80,
            attention_layer_count: None,
            hidden_size: 8192,
            arch: "dense".to_string(),
            active_params_b: None,
            format: "gguf".to_string(),
            estimated_bytes: None,
        };
        let plan = solve_plan(&hw, &meta, SolveMode::Balanced, 0);
        assert!(
            plan.nvme_stream_layers > 0,
            "70B dense on 8GB+16GB must spill to NVMe"
        );
        assert_eq!(plan.recommended_backend, "airllm_stream");
        assert!(plan.nvme_weights_bytes > 0);
        assert!(
            plan.warnings
                .iter()
                .any(|w| w.to_ascii_lowercase().contains("slow") && w.contains("NVMe")),
            "expected slow NVMe warning, got {:?}",
            plan.warnings
        );
        assert_eq!(
            plan.vram_layers + plan.pinned_ram_layers + plan.nvme_stream_layers,
            80
        );
    }

    #[test]
    fn test_cpu_only_ci_fallback() {
        let hw = mock_hw(0, 16, false);
        let meta = ModelMeta {
            name: "tiny-7b".to_string(),
            total_params_b: 7.0,
            layer_count: 32,
            ..ModelMeta::default()
        };
        let plan = solve_plan(&hw, &meta, SolveMode::Balanced, 0);
        assert_eq!(plan.vram_layers, 0);
        assert_eq!(plan.vram_budget_bytes, 0);
        assert_eq!(plan.target_context_tokens, 8192);
        assert_eq!(plan.recommended_backend, "llamacpp");
        assert_eq!(plan.recommended_quant, "IQ3_XXS+Q6_K");
        assert!(plan.warnings.iter().any(|w| w.contains("cpu_only")));
    }

    #[test]
    fn test_max_speed_vs_max_context_and_draft_reservation() {
        let hw = mock_hw(8, 16, true);
        let small = ModelMeta {
            name: "small-4b".to_string(),
            total_params_b: 4.0,
            layer_count: 28,
            format: "mxfp4".to_string(),
            ..ModelMeta::default()
        };
        let speed_plan = solve_plan(&hw, &small, SolveMode::MaxSpeed, 512);
        let ctx_plan = solve_plan(&hw, &small, SolveMode::MaxContext, 512);

        assert_eq!(speed_plan.kv_cache_quant, "f16");
        assert_eq!(speed_plan.target_context_tokens, 4096);
        assert_eq!(speed_plan.recommended_quant, "NVFP4");
        assert_eq!(speed_plan.draft_reservation_bytes, 512 * MIB);

        assert_eq!(ctx_plan.kv_cache_quant, "q4_0");
        assert_eq!(ctx_plan.target_context_tokens, 32768);
        assert_eq!(ctx_plan.recommended_quant, "MXFP4");
        assert_eq!(ctx_plan.draft_reservation_bytes, 512 * MIB);
        assert!(ctx_plan.kv_cache_bytes > speed_plan.kv_cache_bytes);

        // Oversized draft model spills cleanly to RAM with warning.
        let overflow_plan = solve_plan(&hw, &small, SolveMode::MaxSpeed, 8000);
        assert_eq!(overflow_plan.draft_reservation_bytes, 0);
        assert!(overflow_plan.warnings.iter().any(|w| w.contains("draft")));

        // Verify SolveMode accepts both kebab-case and snake_case case-insensitively.
        assert_eq!(SolveMode::parse("MAX-SPEED"), Ok(SolveMode::MaxSpeed));
        assert_eq!(SolveMode::parse("max_context"), Ok(SolveMode::MaxContext));
        assert!(SolveMode::parse("invalid").is_err());

        // Verify all required TierPlan JSON fields.
        let json = serde_json::to_value(&speed_plan).expect("TierPlan must serialize");
        for key in [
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
        ] {
            assert!(json.get(key).is_some(), "missing JSON field {key}");
        }
    }
}
