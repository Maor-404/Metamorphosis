use std::path::PathBuf;

use pyo3::exceptions::{PyFileNotFoundError, PyIOError, PyValueError};
use pyo3::prelude::*;

pub mod bench;
pub mod probe;
pub mod ring_buffer;
pub mod solver;

use crate::probe::HardwareProfile;
use crate::ring_buffer::{simulate_ring_buffer, RingBufferError, ShardRingBuffer};
use crate::solver::{solve_plan, ModelMeta, SolveMode};

fn map_ring_buffer_err(err: RingBufferError) -> PyErr {
    match err {
        RingBufferError::NotFound(msg) => PyFileNotFoundError::new_err(msg),
        RingBufferError::InvalidInput(msg) => PyValueError::new_err(msg),
        RingBufferError::Io(msg) => PyIOError::new_err(msg),
    }
}

fn to_json_py<T: serde::Serialize>(value: &T) -> PyResult<String> {
    serde_json::to_string(value)
        .map_err(|err| PyValueError::new_err(format!("JSON serialization failed: {err}")))
}

#[pyfunction]
fn probe_system_json() -> PyResult<String> {
    let profile = probe::probe_system();
    to_json_py(&profile)
}

#[pyfunction]
fn run_quick_bench_json() -> PyResult<String> {
    let bench_profile = bench::run_quick_bench();
    to_json_py(&bench_profile)
}

#[pyfunction]
#[pyo3(signature = (model_json, hw_json, mode, draft_model_mb = 0))]
fn solve_tier_plan_json(
    model_json: &str,
    hw_json: &str,
    mode: &str,
    draft_model_mb: u64,
) -> PyResult<String> {
    let model: ModelMeta = serde_json::from_str(model_json)
        .map_err(|err| PyValueError::new_err(format!("invalid model_json: {err}")))?;
    let hw: HardwareProfile = serde_json::from_str(hw_json)
        .map_err(|err| PyValueError::new_err(format!("invalid hw_json: {err}")))?;
    let solve_mode = SolveMode::parse(mode).map_err(PyValueError::new_err)?;
    let plan = solve_plan(&hw, &model, solve_mode, draft_model_mb);
    to_json_py(&plan)
}

#[pyfunction]
fn simulate_ring_buffer_json(
    shard_paths: Vec<String>,
    window_size: usize,
    access_indices: Vec<usize>,
) -> PyResult<String> {
    let paths: Vec<PathBuf> = shard_paths.into_iter().map(PathBuf::from).collect();
    let stats = simulate_ring_buffer(paths, window_size, &access_indices)
        .map_err(map_ring_buffer_err)?;
    to_json_py(&stats)
}

#[pyclass(name = "ShardRingBuffer")]
pub struct PyShardRingBuffer {
    inner: ShardRingBuffer,
}

#[pymethods]
impl PyShardRingBuffer {
    #[new]
    #[pyo3(signature = (shard_paths, window_size = 2))]
    fn new(shard_paths: Vec<String>, window_size: usize) -> PyResult<Self> {
        let paths: Vec<PathBuf> = shard_paths.into_iter().map(PathBuf::from).collect();
        let inner = ShardRingBuffer::new(paths, window_size).map_err(map_ring_buffer_err)?;
        Ok(Self { inner })
    }

    fn acquire_shard_meta_json(&mut self, index: usize) -> PyResult<String> {
        let meta = self
            .inner
            .acquire_shard_meta(index)
            .map_err(map_ring_buffer_err)?;
        to_json_py(&meta)
    }

    fn stats_json(&self) -> PyResult<String> {
        to_json_py(&self.inner.stats())
    }
}

#[pymodule]
fn _morph_runtime(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(probe_system_json, m)?)?;
    m.add_function(wrap_pyfunction!(run_quick_bench_json, m)?)?;
    m.add_function(wrap_pyfunction!(solve_tier_plan_json, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_ring_buffer_json, m)?)?;
    m.add_class::<PyShardRingBuffer>()?;
    Ok(())
}
