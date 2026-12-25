//! Vulkan / Mesa RADV backend for RedPyre.

pub mod backend;
pub mod caps;
pub mod loader;
pub mod probe;

pub use backend::{coop_env_allows, coopmat_disabled, VulkanBackend};
pub use caps::{
    cooperative_matrix_config_supported, cooperative_pipeline_wave32, select_kernel_paths,
    simulated_minimal_vulkan_1_2, simulated_moltenvk_apple_silicon, simulated_radv_gfx1151,
    simulated_wave64_without_size_control, simulated_windows_amd, simulated_windows_nvidia,
    DeviceCaps, PathSelection,
};
pub use probe::{probe_report, ProbeReport};

use std::sync::Arc;

use redpyre_hal::{ComputeBackend, HalError, Result};

/// Try to create the primary Vulkan backend.
pub fn vulkan_backend() -> Result<Arc<dyn ComputeBackend>> {
    Ok(Arc::new(VulkanBackend::new()?))
}

pub fn vulkan_available() -> bool {
    VulkanBackend::new().is_ok()
}

pub fn unavailable_reason() -> String {
    match VulkanBackend::new() {
        Ok(_) => "available".into(),
        Err(e) => e.to_string(),
    }
}

pub fn require_vulkan() -> Result<VulkanBackend> {
    VulkanBackend::new().map_err(|e| HalError::Unavailable {
        backend: "vk".into(),
        reason: e.to_string(),
    })
}
