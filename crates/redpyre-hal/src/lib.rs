//! Narrow hardware-abstraction layer for RedPyre.
//!
//! The trait surface is intentionally small (~15–20 ops) so a Vulkan/RADV
//! backend can ship first and a HIP/`rocWMMA` backend can land later without
//! touching the scheduler, KV cache, or model graphs.

pub mod cpu;
pub mod error;
pub mod fault;
pub mod ops;

pub use cpu::CpuBackend;
pub use error::{HalError, Result};
pub use fault::{apply_fault, FaultBackend, FaultKind};
pub use ops::{
    AttentionGqa, BackendInfo, Buffer, ComputeBackend, Device, KvLayout, MatvecKind, RopeKind,
    RopeParams, Tensor, TensorDesc, WeightHandle, MAX_ATTN_CTX,
};

use std::sync::Arc;

/// Create the CPU reference backend. Always available, including on headless CI.
pub fn cpu_backend() -> Arc<dyn ComputeBackend> {
    Arc::new(CpuBackend::new())
}
