//! Deterministic kernel/path selection from simulated or probed device caps.
//!
//! Live pipeline creation still uses the same predicates as the Strix Halo
//! path; this module makes those predicates testable without a GPU.

/// Subgroup size required by Wave32 / cooperative-matrix shaders.
pub const WAVE32: u32 = 32;

/// Cooperative-matrix tile used by the F16→FP32 16×16×16 kernels.
pub const COOPMAT_M: u32 = 16;
pub const COOPMAT_N: u32 = 16;
pub const COOPMAT_K: u32 = 16;

/// Mockable snapshot of the Vulkan features that drive kernel selection.
#[derive(Debug, Clone)]
pub struct DeviceCaps {
    pub name: String,
    pub api_major: u32,
    pub api_minor: u32,
    pub default_subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub subgroup_size_control: bool,
    pub compute_required_subgroup_size: bool,
    pub cooperative_matrix: bool,
    pub coop_16x16x16_f16_f32: bool,
    pub portability_subset: bool,
    pub shader_float16: bool,
    pub max_shared_memory: u32,
    pub max_workgroup_invocations: u32,
    pub max_workgroup_x: u32,
    pub max_compute_workgroup_subgroups: u32,
}

/// Selected Vulkan kernel paths for a device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathSelection {
    pub wave32_available: bool,
    pub require_wave32_pipelines: bool,
    pub decode_wave32: bool,
    pub coopmat_enabled: bool,
    pub coopmat_fallback: bool,
    pub coop_shared_ok: bool,
    pub partial_wave_risk: bool,
    pub notes: Vec<String>,
}

/// True when a cooperative-matrix pipeline can run at subgroup size 32.
/// `default_size` is the device default. A wider default is accepted only when
/// subgroup-size control can require 32 for compute.
pub fn cooperative_pipeline_wave32(
    default_size: u32,
    min_size: u32,
    max_size: u32,
    compute_required_size: bool,
) -> bool {
    default_size == WAVE32
        || (compute_required_size && min_size > 0 && min_size <= WAVE32 && max_size >= WAVE32)
}

/// True when the device reports the cooperative-matrix shape used by `gemm_f32.comp`.
#[allow(clippy::too_many_arguments)]
pub fn cooperative_matrix_config_supported(
    m: u32,
    n: u32,
    k: u32,
    a_type: &str,
    b_type: &str,
    c_type: &str,
    result_type: &str,
    scope: &str,
    subgroup_size: u32,
) -> bool {
    m == COOPMAT_M
        && n == COOPMAT_N
        && k == COOPMAT_K
        && a_type.contains("FLOAT16")
        && b_type.contains("FLOAT16")
        && c_type.contains("FLOAT32")
        && result_type.contains("FLOAT32")
        && scope.to_ascii_lowercase().contains("subgroup")
        && subgroup_size == WAVE32
}

/// True when compute pipelines may request subgroup size 32.
pub fn wave32_control_available(caps: &DeviceCaps) -> bool {
    caps.subgroup_size_control
        && caps.compute_required_subgroup_size
        && caps.min_subgroup_size > 0
        && caps.min_subgroup_size <= WAVE32
        && caps.max_subgroup_size >= WAVE32
}

/// True when Wave32 kernels can run: default 32, or size control can require 32.
pub fn wave32_available(caps: &DeviceCaps) -> bool {
    cooperative_pipeline_wave32(
        caps.default_subgroup_size,
        caps.min_subgroup_size,
        caps.max_subgroup_size,
        wave32_control_available(caps),
    )
}

/// Shared-memory / workgroup limits used by the cooperative GEMM variants.
pub fn coop_shared_limits_ok(caps: &DeviceCaps) -> bool {
    caps.max_shared_memory >= 24576
        && caps.max_workgroup_invocations >= 128
        && caps.max_workgroup_x >= 128
        && caps.max_compute_workgroup_subgroups >= 4
}

/// Select kernel paths from a capability snapshot.
///
/// `coopmat_disabled` mirrors `REDPYRE_NO_COOPMAT=1`.
pub fn select_kernel_paths(caps: &DeviceCaps, coopmat_disabled: bool) -> PathSelection {
    let wave32_ok = wave32_available(caps);
    let require_wave32 = caps.default_subgroup_size != WAVE32 && wave32_control_available(caps);
    let coop_shape = caps.cooperative_matrix && caps.coop_16x16x16_f16_f32 && caps.shader_float16;
    let coopmat_enabled = coop_shape && wave32_ok && !coopmat_disabled;
    let decode_wave32 = wave32_control_available(caps) && caps.default_subgroup_size != WAVE32;
    let partial_wave_risk = caps.default_subgroup_size > WAVE32 && !wave32_ok;
    let mut notes = Vec::new();
    if caps.portability_subset {
        notes.push("VK_KHR_portability_subset present (MoltenVK / portability ICD)".into());
    }
    if !wave32_ok {
        notes.push(format!(
            "subgroup size 32 unavailable (default {}, range {}..{})",
            caps.default_subgroup_size, caps.min_subgroup_size, caps.max_subgroup_size
        ));
    } else if require_wave32 {
        notes.push("requesting subgroup size 32 via VK_EXT_subgroup_size_control".into());
    }
    if coopmat_disabled {
        notes.push("REDPYRE_NO_COOPMAT=1; using tiled non-coopmat fallback".into());
    } else if !coop_shape {
        notes.push(
            "VK_KHR_cooperative_matrix 16x16x16 FP16→FP32 unavailable; tiled fallback".into(),
        );
    } else if !wave32_ok {
        notes.push("cooperative matrix present but Wave32 unavailable; tiled fallback".into());
    }
    if partial_wave_risk {
        notes.push(format!(
            "default subgroup {} exceeds Wave32 workgroups and size control cannot require 32",
            caps.default_subgroup_size
        ));
    }
    PathSelection {
        wave32_available: wave32_ok,
        require_wave32_pipelines: require_wave32,
        decode_wave32,
        coopmat_enabled,
        coopmat_fallback: !coopmat_enabled,
        coop_shared_ok: coop_shared_limits_ok(caps),
        partial_wave_risk,
        notes,
    }
}

/// Simulated Mesa RADV on AMD Strix Halo (`gfx1151`): default subgroup 64, range 32..64.
pub fn simulated_radv_gfx1151() -> DeviceCaps {
    DeviceCaps {
        name: "AMD Radeon 8060S Graphics (RADV GFX1151)".into(),
        api_major: 1,
        api_minor: 3,
        default_subgroup_size: 64,
        min_subgroup_size: 32,
        max_subgroup_size: 64,
        subgroup_size_control: true,
        compute_required_subgroup_size: true,
        cooperative_matrix: true,
        coop_16x16x16_f16_f32: true,
        portability_subset: false,
        shader_float16: true,
        max_shared_memory: 65536,
        max_workgroup_invocations: 1024,
        max_workgroup_x: 1024,
        max_compute_workgroup_subgroups: 16,
    }
}

/// Simulated MoltenVK on Apple Silicon: typically subgroup 32, no cooperative matrix.
pub fn simulated_moltenvk_apple_silicon() -> DeviceCaps {
    DeviceCaps {
        name: "Apple M-series (MoltenVK)".into(),
        api_major: 1,
        api_minor: 2,
        default_subgroup_size: 32,
        min_subgroup_size: 32,
        max_subgroup_size: 32,
        subgroup_size_control: false,
        compute_required_subgroup_size: false,
        cooperative_matrix: false,
        coop_16x16x16_f16_f32: false,
        portability_subset: true,
        shader_float16: true,
        max_shared_memory: 32768,
        max_workgroup_invocations: 1024,
        max_workgroup_x: 1024,
        max_compute_workgroup_subgroups: 0,
    }
}

/// Simulated Windows AMD discrete GPU with Wave32 and cooperative matrix.
pub fn simulated_windows_amd() -> DeviceCaps {
    DeviceCaps {
        name: "AMD Radeon (Windows Adrenalin)".into(),
        api_major: 1,
        api_minor: 3,
        default_subgroup_size: 32,
        min_subgroup_size: 32,
        max_subgroup_size: 64,
        subgroup_size_control: true,
        compute_required_subgroup_size: true,
        cooperative_matrix: true,
        coop_16x16x16_f16_f32: true,
        portability_subset: false,
        shader_float16: true,
        max_shared_memory: 65536,
        max_workgroup_invocations: 1024,
        max_workgroup_x: 1024,
        max_compute_workgroup_subgroups: 16,
    }
}

/// Simulated Windows NVIDIA GPU: subgroup 32, cooperative matrix often present.
pub fn simulated_windows_nvidia() -> DeviceCaps {
    DeviceCaps {
        name: "NVIDIA GeForce (Windows)".into(),
        api_major: 1,
        api_minor: 3,
        default_subgroup_size: 32,
        min_subgroup_size: 32,
        max_subgroup_size: 32,
        subgroup_size_control: true,
        compute_required_subgroup_size: true,
        cooperative_matrix: true,
        coop_16x16x16_f16_f32: true,
        portability_subset: false,
        shader_float16: true,
        max_shared_memory: 49152,
        max_workgroup_invocations: 1024,
        max_workgroup_x: 1024,
        max_compute_workgroup_subgroups: 32,
    }
}

/// Simulated minimal Vulkan 1.2 device: no size control, no cooperative matrix.
pub fn simulated_minimal_vulkan_1_2() -> DeviceCaps {
    DeviceCaps {
        name: "Minimal Vulkan 1.2".into(),
        api_major: 1,
        api_minor: 2,
        default_subgroup_size: 8,
        min_subgroup_size: 8,
        max_subgroup_size: 8,
        subgroup_size_control: false,
        compute_required_subgroup_size: false,
        cooperative_matrix: false,
        coop_16x16x16_f16_f32: false,
        portability_subset: false,
        shader_float16: false,
        max_shared_memory: 16384,
        max_workgroup_invocations: 128,
        max_workgroup_x: 128,
        max_compute_workgroup_subgroups: 0,
    }
}

/// Wave64 device with no subgroup-size control: Wave32 cannot be requested.
pub fn simulated_wave64_without_size_control() -> DeviceCaps {
    DeviceCaps {
        name: "Wave64 without size control".into(),
        api_major: 1,
        api_minor: 2,
        default_subgroup_size: 64,
        min_subgroup_size: 64,
        max_subgroup_size: 64,
        subgroup_size_control: false,
        compute_required_subgroup_size: false,
        cooperative_matrix: true,
        coop_16x16x16_f16_f32: true,
        portability_subset: false,
        shader_float16: true,
        max_shared_memory: 65536,
        max_workgroup_invocations: 1024,
        max_workgroup_x: 1024,
        max_compute_workgroup_subgroups: 16,
    }
}
