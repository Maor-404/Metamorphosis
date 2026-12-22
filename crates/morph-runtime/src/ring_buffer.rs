use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::hint::black_box;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};
use serde::{Deserialize, Serialize};
use tokio::runtime::{Builder, Runtime};
use tokio::task::JoinHandle;

const PAGE_BYTES: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RingBufferError {
    InvalidInput(String),
    NotFound(String),
    Io(String),
}

impl fmt::Display for RingBufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) | Self::NotFound(msg) | Self::Io(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for RingBufferError {}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct RingBufferStats {
    pub shard_count: usize,
    pub window_size: usize,
    pub hits: u64,
    pub misses: u64,
    pub prefetched_bytes: u64,
    pub hit_rate: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ShardMeta {
    pub index: usize,
    pub path: String,
    pub len_bytes: u64,
    pub first_byte_sample: Option<u8>,
    pub cache_hit: bool,
}

struct MappedShard {
    len_bytes: u64,
    mmap: Option<Mmap>,
}

impl MappedShard {
    fn first_byte_sample(&self) -> Option<u8> {
        self.mmap
            .as_ref()
            .and_then(|map| map.first().copied())
            .map(black_box)
    }
}

fn validate_shard_path(path: &Path) -> Result<(), RingBufferError> {
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_file() => Ok(()),
        Ok(_) => Err(RingBufferError::InvalidInput(format!(
            "shard path is not a regular file: {}",
            path.display()
        ))),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Err(RingBufferError::NotFound(
            format!("shard file not found: {}", path.display()),
        )),
        Err(err) => Err(RingBufferError::Io(format!(
            "failed to stat shard {}: {err}",
            path.display()
        ))),
    }
}

fn map_shard_file(path: &Path, warm_pages: bool) -> Result<MappedShard, RingBufferError> {
    let file = File::open(path).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            RingBufferError::NotFound(format!("shard file not found: {}", path.display()))
        } else {
            RingBufferError::Io(format!("failed to open shard {}: {err}", path.display()))
        }
    })?;

    let meta = file.metadata().map_err(|err| {
        RingBufferError::Io(format!(
            "failed to read metadata for shard {}: {err}",
            path.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(RingBufferError::InvalidInput(format!(
            "shard path is not a regular file: {}",
            path.display()
        )));
    }

    let len_bytes = meta.len();
    if len_bytes == 0 {
        return Ok(MappedShard {
            len_bytes: 0,
            mmap: None,
        });
    }

    // Safety: The file is opened read-only and we only expose immutable byte slices/samples.
    let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|err| {
        RingBufferError::Io(format!("failed to mmap shard {}: {err}", path.display()))
    })?;

    if warm_pages {
        for offset in (0..mmap.len()).step_by(PAGE_BYTES) {
            black_box(mmap[offset]);
        }
    }

    Ok(MappedShard {
        len_bytes,
        mmap: Some(mmap),
    })
}

pub struct ShardRingBuffer {
    shard_paths: Vec<PathBuf>,
    window_size: usize,
    runtime: Runtime,
    ready_slots: HashMap<usize, MappedShard>,
    inflight: HashMap<usize, JoinHandle<Result<MappedShard, RingBufferError>>>,
    hits: u64,
    misses: u64,
    prefetched_bytes: Arc<AtomicU64>,
}

impl ShardRingBuffer {
    pub fn new(shard_paths: Vec<PathBuf>, window_size: usize) -> Result<Self, RingBufferError> {
        if shard_paths.is_empty() {
            return Err(RingBufferError::InvalidInput(
                "shard_paths must be non-empty".to_string(),
            ));
        }
        if window_size == 0 {
            return Err(RingBufferError::InvalidInput(
                "window_size must be >= 1".to_string(),
            ));
        }
        for path in &shard_paths {
            validate_shard_path(path)?;
        }

        let runtime = Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("morph-prefetch")
            .enable_all()
            .build()
            .map_err(|err| {
                RingBufferError::Io(format!("failed to start tokio prefetch runtime: {err}"))
            })?;

        Ok(Self {
            shard_paths,
            window_size,
            runtime,
            ready_slots: HashMap::new(),
            inflight: HashMap::new(),
            hits: 0,
            misses: 0,
            prefetched_bytes: Arc::new(AtomicU64::new(0)),
        })
    }

    fn desired_lookahead(&self, current_index: usize) -> Vec<usize> {
        let count = self.shard_paths.len();
        let lookahead = self.window_size.min(count);
        let mut indices = Vec::with_capacity(lookahead);
        for offset in 1..=lookahead {
            indices.push((current_index + offset) % count);
        }
        indices
    }

    fn harvest_completed_prefetches(&mut self) {
        let finished: Vec<usize> = self
            .inflight
            .iter()
            .filter_map(|(idx, handle)| handle.is_finished().then_some(*idx))
            .collect();

        for idx in finished {
            if let Some(handle) = self.inflight.remove(&idx) {
                if let Ok(Ok(shard)) = self.runtime.block_on(handle) {
                    self.ready_slots.insert(idx, shard);
                }
            }
        }
    }

    fn schedule_lookahead(&mut self, current_index: usize, active_shard: MappedShard) {
        let desired_vec = self.desired_lookahead(current_index);
        let desired_set: HashSet<usize> = desired_vec.iter().copied().collect();

        if desired_set.contains(&current_index) {
            self.ready_slots.insert(current_index, active_shard);
        }

        self.ready_slots.retain(|idx, _| desired_set.contains(idx));

        let stale_inflight: Vec<usize> = self
            .inflight
            .keys()
            .copied()
            .filter(|idx| !desired_set.contains(idx))
            .collect();
        for idx in stale_inflight {
            if let Some(handle) = self.inflight.remove(&idx) {
                handle.abort();
            }
        }

        for target in desired_vec {
            if self.ready_slots.contains_key(&target) || self.inflight.contains_key(&target) {
                continue;
            }
            let path = self.shard_paths[target].clone();
            let counter = Arc::clone(&self.prefetched_bytes);
            let handle = self.runtime.spawn(async move {
                let result = tokio::task::spawn_blocking(move || {
                    let mapped = map_shard_file(&path, true)?;
                    counter.fetch_add(mapped.len_bytes, Ordering::Relaxed);
                    Ok(mapped)
                })
                .await;

                match result {
                    Ok(inner) => inner,
                    Err(join_err) => Err(RingBufferError::Io(format!(
                        "prefetch worker failed: {join_err}"
                    ))),
                }
            });
            self.inflight.insert(target, handle);
        }
    }

    pub fn acquire_shard_meta(&mut self, index: usize) -> Result<ShardMeta, RingBufferError> {
        if index >= self.shard_paths.len() {
            return Err(RingBufferError::InvalidInput(format!(
                "shard index {index} out of range for {} shards",
                self.shard_paths.len()
            )));
        }

        self.harvest_completed_prefetches();

        let (shard, cache_hit) = if let Some(ready) = self.ready_slots.remove(&index) {
            self.hits += 1;
            (ready, true)
        } else if let Some(handle) = self.inflight.remove(&index) {
            let loaded = self
                .runtime
                .block_on(handle)
                .map_err(|err| RingBufferError::Io(format!("prefetch task failed: {err}")))??;
            self.hits += 1;
            (loaded, true)
        } else {
            let loaded = map_shard_file(&self.shard_paths[index], false)?;
            self.misses += 1;
            (loaded, false)
        };

        let meta = ShardMeta {
            index,
            path: self.shard_paths[index].display().to_string(),
            len_bytes: shard.len_bytes,
            first_byte_sample: shard.first_byte_sample(),
            cache_hit,
        };

        self.schedule_lookahead(index, shard);
        Ok(meta)
    }

    pub fn stats(&self) -> RingBufferStats {
        let total = self.hits + self.misses;
        let hit_rate = if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        };
        RingBufferStats {
            shard_count: self.shard_paths.len(),
            window_size: self.window_size,
            hits: self.hits,
            misses: self.misses,
            prefetched_bytes: self.prefetched_bytes.load(Ordering::Relaxed),
            hit_rate,
        }
    }
}

impl Drop for ShardRingBuffer {
    fn drop(&mut self) {
        for (_, handle) in self.inflight.drain() {
            handle.abort();
        }
        self.ready_slots.clear();
    }
}

pub fn simulate_ring_buffer(
    shard_paths: Vec<PathBuf>,
    window_size: usize,
    access_indices: &[usize],
) -> Result<RingBufferStats, RingBufferError> {
    let mut ring = ShardRingBuffer::new(shard_paths, window_size)?;
    for &idx in access_indices {
        let _ = ring.acquire_shard_meta(idx)?;
    }
    Ok(ring.stats())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_shards(dir: &Path, sizes: &[usize]) -> Vec<PathBuf> {
        sizes
            .iter()
            .enumerate()
            .map(|(idx, &size)| {
                let path = dir.join(format!("shard_{idx:02}.bin"));
                let content = vec![(idx as u8).wrapping_add(11); size];
                std::fs::write(&path, &content).expect("write shard should succeed");
                path
            })
            .collect()
    }

    #[test]
    fn test_sequential_prefetch_hits_and_telemetry_consistency() {
        let tmp = tempfile::tempdir().expect("tempdir should succeed");
        let shards = create_shards(tmp.path(), &[8192, 16384, 4096, 12288]);
        let mut ring = ShardRingBuffer::new(shards.clone(), 2).expect("ring init should succeed");

        let m0 = ring.acquire_shard_meta(0).expect("shard 0");
        assert!(!m0.cache_hit);
        assert_eq!(m0.len_bytes, 8192);
        assert_eq!(m0.first_byte_sample, Some(11));

        let m1 = ring.acquire_shard_meta(1).expect("shard 1");
        assert!(m1.cache_hit);
        assert_eq!(m1.len_bytes, 16384);
        assert_eq!(m1.first_byte_sample, Some(12));

        let m2 = ring.acquire_shard_meta(2).expect("shard 2");
        assert!(m2.cache_hit);
        assert_eq!(m2.len_bytes, 4096);
        assert_eq!(m2.first_byte_sample, Some(13));

        let m3 = ring.acquire_shard_meta(3).expect("shard 3");
        assert!(m3.cache_hit);
        assert_eq!(m3.len_bytes, 12288);
        assert_eq!(m3.first_byte_sample, Some(14));

        let stats = ring.stats();
        assert_eq!(stats.shard_count, 4);
        assert_eq!(stats.window_size, 2);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 3);
        assert!(stats.prefetched_bytes > 0);
        assert!((stats.hit_rate - 0.75).abs() < 1e-9);
        assert!(stats.hit_rate.is_finite());

        let meta_json = serde_json::to_value(&m1).expect("ShardMeta serializes");
        for key in ["index", "path", "len_bytes", "first_byte_sample", "cache_hit"] {
            assert!(meta_json.get(key).is_some(), "missing ShardMeta key {key}");
        }
        let stats_json = serde_json::to_value(&stats).expect("RingBufferStats serializes");
        for key in [
            "shard_count",
            "window_size",
            "hits",
            "misses",
            "prefetched_bytes",
            "hit_rate",
        ] {
            assert!(
                stats_json.get(key).is_some(),
                "missing RingBufferStats key {key}"
            );
        }
    }

    #[test]
    fn test_wraparound_access_uses_prefetched_shards() {
        let tmp = tempfile::tempdir().expect("tempdir should succeed");
        let shards = create_shards(tmp.path(), &[4096, 4096, 4096]);
        let stats = simulate_ring_buffer(shards, 1, &[0, 1, 2, 0, 1, 2])
            .expect("wraparound simulation should succeed");
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 5);
        assert!(stats.prefetched_bytes >= 5 * 4096);
        assert!((stats.hit_rate - (5.0 / 6.0)).abs() < 1e-9);
    }

    #[test]
    fn test_zero_byte_shard_and_empty_access_sequence() {
        let tmp = tempfile::tempdir().expect("tempdir should succeed");
        let shards = create_shards(tmp.path(), &[0, 4096]);
        let stats_empty =
            simulate_ring_buffer(shards.clone(), 2, &[]).expect("empty access should succeed");
        assert_eq!(stats_empty.hits, 0);
        assert_eq!(stats_empty.misses, 0);
        assert_eq!(stats_empty.hit_rate, 0.0);

        let mut ring = ShardRingBuffer::new(shards, 1).expect("ring init");
        let m0 = ring.acquire_shard_meta(0).expect("0-byte shard");
        assert_eq!(m0.len_bytes, 0);
        assert_eq!(m0.first_byte_sample, None);
    }

    #[test]
    fn test_error_on_missing_shard_empty_paths_zero_window_and_oob() {
        let tmp = tempfile::tempdir().expect("tempdir should succeed");
        let missing = tmp.path().join("does_not_exist.bin");

        assert!(matches!(
            ShardRingBuffer::new(vec![], 2),
            Err(RingBufferError::InvalidInput(_))
        ));

        let shards = create_shards(tmp.path(), &[1024]);
        assert!(matches!(
            ShardRingBuffer::new(shards.clone(), 0),
            Err(RingBufferError::InvalidInput(_))
        ));

        assert!(matches!(
            ShardRingBuffer::new(vec![missing], 1),
            Err(RingBufferError::NotFound(_))
        ));

        let mut ring = ShardRingBuffer::new(shards, 1).expect("valid ring");
        assert!(matches!(
            ring.acquire_shard_meta(1),
            Err(RingBufferError::InvalidInput(_))
        ));
    }

    #[test]
    fn test_missing_shard_deleted_after_init_errors_explicitly() {
        let tmp = tempfile::tempdir().expect("tempdir should succeed");
        let shards = create_shards(tmp.path(), &[2048, 2048]);
        let mut ring = ShardRingBuffer::new(shards.clone(), 1).expect("ring init");
        // Delete shard 1 before accessing shard 0 so prefetch fails explicitly.
        std::fs::remove_file(&shards[1]).expect("remove shard 1");
        let _ = ring.acquire_shard_meta(0).expect("shard 0 still exists");
        assert!(matches!(
            ring.acquire_shard_meta(1),
            Err(RingBufferError::NotFound(_))
        ));
    }
}
