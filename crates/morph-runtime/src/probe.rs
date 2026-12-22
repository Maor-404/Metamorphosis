use std::process::Command;

use nvml_wrapper::Nvml;
use serde::{Deserialize, Serialize};
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};

const MIB_BYTES: f64 = 1024.0 * 1024.0;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct HardwareProfile {
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub avx2: bool,
    pub avx512: bool,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub os_name: String,
    pub is_wsl2: bool,
    pub gpu_available: bool,
    pub gpu_name: Option<String>,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    pub cuda_compute_capability: Option<String>,
    pub cuda_major: Option<u32>,
    pub cuda_minor: Option<u32>,
    pub supports_native_fp4: bool,
    pub probe_mode: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GpuProbeResult {
    gpu_name: String,
    vram_total_bytes: u64,
    vram_free_bytes: u64,
    cuda_compute_capability: Option<String>,
    cuda_major: Option<u32>,
    cuda_minor: Option<u32>,
    probe_mode: &'static str,
}

pub fn supports_native_fp4(cuda_major: Option<u32>) -> bool {
    matches!(cuda_major, Some(major) if major >= 10)
}

fn detect_x86_simd() -> (bool, bool) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        (
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("avx512f"),
        )
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        (false, false)
    }
}

fn detect_wsl2_from_inputs(
    osrelease: Option<&str>,
    proc_version: Option<&str>,
    wsl_distro: Option<&str>,
) -> bool {
    if wsl_distro.is_some_and(|v| !v.trim().is_empty()) {
        return true;
    }
    [osrelease, proc_version].into_iter().flatten().any(|text| {
        let lower = text.to_ascii_lowercase();
        lower.contains("microsoft") || lower.contains("wsl")
    })
}

fn detect_wsl2() -> bool {
    let osrelease = std::fs::read_to_string("/proc/sys/kernel/osrelease").ok();
    let proc_version = std::fs::read_to_string("/proc/version").ok();
    let wsl_distro = std::env::var("WSL_DISTRO_NAME").ok();
    detect_wsl2_from_inputs(
        osrelease.as_deref(),
        proc_version.as_deref(),
        wsl_distro.as_deref(),
    )
}

fn parse_compute_cap(raw: &str) -> (Option<String>, Option<u32>, Option<u32>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("n/a") || trimmed.contains('[') {
        return (None, None, None);
    }
    let mut parts = trimmed.split('.');
    let major = parts.next().and_then(|s| s.trim().parse::<u32>().ok());
    let minor = parts.next().and_then(|s| s.trim().parse::<u32>().ok());
    match (major, minor) {
        (Some(maj), Some(min)) => (Some(format!("{maj}.{min}")), Some(maj), Some(min)),
        (Some(maj), None) => (Some(maj.to_string()), Some(maj), None),
        _ => (None, None, None),
    }
}

fn parse_mib_to_bytes(raw: &str) -> Option<u64> {
    let val = raw.trim().parse::<f64>().ok()?;
    if !val.is_finite() || val < 0.0 {
        return None;
    }
    Some((val * MIB_BYTES) as u64)
}

fn parse_nvidia_smi_line(line: &str) -> Option<GpuProbeResult> {
    let fields: Vec<&str> = line.split(',').map(str::trim).collect();
    if fields.len() < 4 {
        return None;
    }
    let gpu_name = fields[0];
    if gpu_name.is_empty() {
        return None;
    }
    let vram_total_bytes = parse_mib_to_bytes(fields[1])?;
    let vram_free_bytes = parse_mib_to_bytes(fields[2])?;
    let (cuda_compute_capability, cuda_major, cuda_minor) = parse_compute_cap(fields[3]);

    Some(GpuProbeResult {
        gpu_name: gpu_name.to_string(),
        vram_total_bytes,
        vram_free_bytes,
        cuda_compute_capability,
        cuda_major,
        cuda_minor,
        probe_mode: "nvidia_smi",
    })
}

fn probe_nvml() -> Option<GpuProbeResult> {
    let nvml = Nvml::init().ok()?;
    let device = nvml.device_by_index(0).ok()?;
    let gpu_name = device.name().ok()?;
    if gpu_name.trim().is_empty() {
        return None;
    }
    let mem = device.memory_info().ok()?;
    let (cuda_compute_capability, cuda_major, cuda_minor) =
        match device.cuda_compute_capability() {
            Ok(cc) => {
                let maj = u32::try_from(cc.major).ok();
                let min = u32::try_from(cc.minor).ok();
                let label = match (maj, min) {
                    (Some(a), Some(b)) => Some(format!("{a}.{b}")),
                    (Some(a), None) => Some(a.to_string()),
                    _ => None,
                };
                (label, maj, min)
            }
            Err(_) => (None, None, None),
        };

    Some(GpuProbeResult {
        gpu_name,
        vram_total_bytes: mem.total,
        vram_free_bytes: mem.free,
        cuda_compute_capability,
        cuda_major,
        cuda_minor,
        probe_mode: "nvml",
    })
}

fn probe_nvidia_smi() -> Option<GpuProbeResult> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout.lines().find_map(parse_nvidia_smi_line)
}

pub fn probe_system() -> HardwareProfile {
    let mut sys = System::new_with_specifics(
        RefreshKind::nothing()
            .with_cpu(CpuRefreshKind::everything())
            .with_memory(MemoryRefreshKind::everything()),
    );
    sys.refresh_cpu_all();
    sys.refresh_memory();

    let logical_cores = sys.cpus().len().max(1);
    let physical_cores = sys.physical_core_count().unwrap_or(logical_cores).max(1);
    let cpu_brand = sys
        .cpus()
        .first()
        .map(|cpu| cpu.brand().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("{} CPU", std::env::consts::ARCH));

    let (avx2, avx512) = detect_x86_simd();
    let total_ram_bytes = sys.total_memory();
    let available_ram_bytes = sys.available_memory();
    let os_name = System::name()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| std::env::consts::OS.to_string());
    let is_wsl2 = detect_wsl2();

    let gpu = probe_nvml().or_else(probe_nvidia_smi);
    match gpu {
        Some(info) => {
            let fp4 = supports_native_fp4(info.cuda_major);
            HardwareProfile {
                cpu_brand,
                physical_cores,
                logical_cores,
                avx2,
                avx512,
                total_ram_bytes,
                available_ram_bytes,
                os_name,
                is_wsl2,
                gpu_available: true,
                gpu_name: Some(info.gpu_name),
                vram_total_bytes: info.vram_total_bytes,
                vram_free_bytes: info.vram_free_bytes,
                cuda_compute_capability: info.cuda_compute_capability,
                cuda_major: info.cuda_major,
                cuda_minor: info.cuda_minor,
                supports_native_fp4: fp4,
                probe_mode: info.probe_mode.to_string(),
            }
        }
        None => HardwareProfile {
            cpu_brand,
            physical_cores,
            logical_cores,
            avx2,
            avx512,
            total_ram_bytes,
            available_ram_bytes,
            os_name,
            is_wsl2,
            gpu_available: false,
            gpu_name: None,
            vram_total_bytes: 0,
            vram_free_bytes: 0,
            cuda_compute_capability: None,
            cuda_major: None,
            cuda_minor: None,
            supports_native_fp4: false,
            probe_mode: "cpu_only".to_string(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_probe_system_basic_invariants() {
        let profile = probe_system();
        assert!(!profile.cpu_brand.is_empty(), "cpu_brand must be non-empty");
        assert!(profile.physical_cores >= 1);
        assert!(profile.logical_cores >= profile.physical_cores || profile.logical_cores >= 1);
        assert!(profile.total_ram_bytes > 0, "total_ram_bytes must be > 0");
        assert!(
            matches!(profile.probe_mode.as_str(), "nvml" | "nvidia_smi" | "cpu_only"),
            "unexpected probe_mode: {}",
            profile.probe_mode
        );
        if profile.probe_mode == "cpu_only" {
            assert!(!profile.gpu_available);
            assert!(profile.gpu_name.is_none());
            assert_eq!(profile.vram_total_bytes, 0);
            assert_eq!(profile.vram_free_bytes, 0);
            assert!(!profile.supports_native_fp4);
        }
        // Verify JSON serialization contains exact required field names.
        let json = serde_json::to_value(&profile).expect("HardwareProfile must serialize");
        for key in [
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
        ] {
            assert!(json.get(key).is_some(), "missing JSON field {key}");
        }
    }

    #[test]
    fn test_supports_native_fp4_thresholds() {
        assert!(!supports_native_fp4(None));
        assert!(!supports_native_fp4(Some(7)));
        assert!(!supports_native_fp4(Some(8)));
        assert!(!supports_native_fp4(Some(9)));
        assert!(supports_native_fp4(Some(10)));
        assert!(supports_native_fp4(Some(12)));
    }

    #[test]
    fn test_detect_wsl2_variants() {
        assert!(detect_wsl2_from_inputs(
            Some("6.6.87.2-microsoft-standard-WSL2"),
            None,
            None
        ));
        assert!(detect_wsl2_from_inputs(None, Some("Linux version 5.15 WSL"), None));
        assert!(detect_wsl2_from_inputs(None, None, Some("Ubuntu")));
        assert!(!detect_wsl2_from_inputs(
            Some("6.8.0-45-generic"),
            Some("Linux version 6.8.0-45-generic"),
            Some("")
        ));
    }

    #[test]
    fn test_parse_nvidia_smi_line() {
        let parsed = parse_nvidia_smi_line("NVIDIA GeForce RTX 5060, 8151, 7900, 12.0")
            .expect("valid nvidia-smi line should parse");
        assert_eq!(parsed.gpu_name, "NVIDIA GeForce RTX 5060");
        assert_eq!(parsed.vram_total_bytes, 8151 * 1024 * 1024);
        assert_eq!(parsed.vram_free_bytes, 7900 * 1024 * 1024);
        assert_eq!(parsed.cuda_compute_capability.as_deref(), Some("12.0"));
        assert_eq!(parsed.cuda_major, Some(12));
        assert_eq!(parsed.cuda_minor, Some(0));
        assert!(supports_native_fp4(parsed.cuda_major));
        assert_eq!(parsed.probe_mode, "nvidia_smi");

        let na = parse_nvidia_smi_line("NVIDIA RTX 4060, 8188, 7000, [N/A]")
            .expect("N/A compute cap should still parse GPU memory");
        assert_eq!(na.cuda_compute_capability, None);
        assert_eq!(na.cuda_major, None);
        assert!(!supports_native_fp4(na.cuda_major));
    }
}
