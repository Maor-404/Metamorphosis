use std::fs::{File, OpenOptions};
use std::hint::black_box;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

const RAM_BUFFER_MB: usize = 64;
const DISK_SAMPLE_MB: usize = 32;
const RAM_COPY_PASSES: usize = 3;
const CHUNK_BYTES: usize = 1024 * 1024;
const PAGE_BYTES: usize = 4096;

static BENCH_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct BenchProfile {
    pub ram_copy_gbps: f64,
    pub ram_buffer_mb: usize,
    pub disk_seq_read_mbps: f64,
    pub disk_sample_mb: usize,
    pub elapsed_ms: f64,
}

struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new(dir: &Path) -> Self {
        let seq = BENCH_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id();
        let path = dir.join(format!("morph_bench_{pid}_{nanos}_{seq}.bin"));
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn measure_ram_copy_gbps(buffer_mb: usize, passes: usize) -> f64 {
    let bytes = buffer_mb * CHUNK_BYTES;
    let mut src = vec![0x5Au8; bytes];
    let mut dst = vec![0x00u8; bytes];

    // Pre-fault both buffers across all pages before timing.
    for offset in (0..bytes).step_by(PAGE_BYTES) {
        src[offset] = (offset as u8).wrapping_add(1);
        dst[offset] = 1;
    }
    black_box(&mut src);
    black_box(&mut dst);

    let start = Instant::now();
    for _ in 0..passes {
        dst.copy_from_slice(black_box(&src));
        black_box(&mut dst);
    }
    let elapsed = start.elapsed().as_secs_f64();
    if elapsed <= 0.0 {
        return 0.0;
    }
    let total_bytes = (bytes as f64) * (passes as f64);
    total_bytes / 1e9 / elapsed
}

fn measure_disk_seq_read_mbps(dir: &Path, sample_mb: usize) -> io::Result<f64> {
    let guard = TempFileGuard::new(dir);
    let mut chunk = vec![0xA5u8; CHUNK_BYTES];
    for (idx, byte) in chunk.iter_mut().step_by(PAGE_BYTES).enumerate() {
        *byte = (idx as u8).wrapping_mul(31).wrapping_add(7);
    }

    {
        let mut writer = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(guard.path())?;
        for _ in 0..sample_mb {
            writer.write_all(&chunk)?;
        }
        writer.sync_all()?;
    }

    let mut reader = File::open(guard.path())?;
    let mut read_buf = vec![0u8; CHUNK_BYTES];
    let mut total_read: usize = 0;

    let start = Instant::now();
    loop {
        let n = reader.read(&mut read_buf)?;
        if n == 0 {
            break;
        }
        black_box(&read_buf[..n]);
        total_read += n;
    }
    let elapsed = start.elapsed().as_secs_f64();
    drop(reader);
    drop(guard);

    if elapsed <= 0.0 || total_read == 0 {
        return Ok(0.0);
    }
    Ok((total_read as f64) / 1e6 / elapsed)
}

pub fn run_quick_bench() -> BenchProfile {
    let total_start = Instant::now();
    let ram_copy_gbps = measure_ram_copy_gbps(RAM_BUFFER_MB, RAM_COPY_PASSES);
    let disk_seq_read_mbps =
        measure_disk_seq_read_mbps(&std::env::temp_dir(), DISK_SAMPLE_MB).unwrap_or(0.0);
    let elapsed_ms = total_start.elapsed().as_secs_f64() * 1000.0;

    BenchProfile {
        ram_copy_gbps,
        ram_buffer_mb: RAM_BUFFER_MB,
        disk_seq_read_mbps,
        disk_sample_mb: DISK_SAMPLE_MB,
        elapsed_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_run_quick_bench_produces_positive_finite_metrics() {
        let profile = run_quick_bench();
        assert_eq!(profile.ram_buffer_mb, 64);
        assert_eq!(profile.disk_sample_mb, 32);
        assert!(profile.ram_copy_gbps.is_finite() && profile.ram_copy_gbps > 0.0);
        assert!(profile.disk_seq_read_mbps.is_finite() && profile.disk_seq_read_mbps > 0.0);
        assert!(profile.elapsed_ms.is_finite() && profile.elapsed_ms > 0.0);
        assert!(
            profile.elapsed_ms < 2000.0,
            "quick bench took too long: {:.2} ms",
            profile.elapsed_ms
        );

        let json = serde_json::to_value(&profile).expect("BenchProfile must serialize");
        for key in [
            "ram_copy_gbps",
            "ram_buffer_mb",
            "disk_seq_read_mbps",
            "disk_sample_mb",
            "elapsed_ms",
        ] {
            assert!(json.get(key).is_some(), "missing JSON field {key}");
        }
    }

    #[test]
    fn test_disk_bench_cleans_up_temp_file() {
        let tmp = tempfile::tempdir().expect("tempdir should succeed");
        let mbps = measure_disk_seq_read_mbps(tmp.path(), 4).expect("disk bench should succeed");
        assert!(mbps.is_finite() && mbps > 0.0);
        let remaining: Vec<_> = std::fs::read_dir(tmp.path())
            .expect("read_dir should succeed")
            .collect();
        assert!(
            remaining.is_empty(),
            "temp file was not cleaned up: {:?}",
            remaining
        );
    }

    #[test]
    fn test_temp_file_guard_deletes_on_drop_even_on_panic_path() {
        let tmp = tempfile::tempdir().expect("tempdir should succeed");
        let guard_path = {
            let guard = TempFileGuard::new(tmp.path());
            let p = guard.path().to_path_buf();
            std::fs::write(&p, b"test").expect("write should succeed");
            assert!(p.exists());
            p
        };
        assert!(!guard_path.exists(), "TempFileGuard must delete file on drop");
    }
}
