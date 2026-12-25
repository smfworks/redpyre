use redpyre_vk::{
    select_kernel_paths, simulated_minimal_vulkan_1_2, simulated_moltenvk_apple_silicon,
    simulated_radv_gfx1151, simulated_wave64_without_size_control, simulated_windows_amd,
    simulated_windows_nvidia,
};

#[test]
fn radv_gfx1151_selects_wave32_and_coopmat() {
    let caps = simulated_radv_gfx1151();
    let sel = select_kernel_paths(&caps, false);
    assert!(sel.wave32_available);
    assert!(sel.require_wave32_pipelines);
    assert!(sel.decode_wave32);
    assert!(sel.coopmat_enabled);
    assert!(!sel.coopmat_fallback);
    assert!(sel.coop_shared_ok);
    assert!(!sel.partial_wave_risk);

    let forced = select_kernel_paths(&caps, true);
    assert!(!forced.coopmat_enabled);
    assert!(forced.coopmat_fallback);
    assert!(forced.decode_wave32);
}

#[test]
fn moltenvk_apple_silicon_falls_back_without_coopmat() {
    let caps = simulated_moltenvk_apple_silicon();
    let sel = select_kernel_paths(&caps, false);
    assert!(sel.wave32_available);
    assert!(!sel.require_wave32_pipelines);
    assert!(!sel.decode_wave32);
    assert!(!sel.coopmat_enabled);
    assert!(sel.coopmat_fallback);
    assert!(!sel.partial_wave_risk);
    assert!(caps.portability_subset);
}

#[test]
fn windows_amd_and_nvidia_enable_coopmat_at_wave32() {
    for caps in [simulated_windows_amd(), simulated_windows_nvidia()] {
        let sel = select_kernel_paths(&caps, false);
        assert!(sel.wave32_available, "{}", caps.name);
        assert!(!sel.require_wave32_pipelines, "{}", caps.name);
        assert!(sel.coopmat_enabled, "{}", caps.name);
        assert!(!sel.partial_wave_risk, "{}", caps.name);
        let disabled = select_kernel_paths(&caps, true);
        assert!(!disabled.coopmat_enabled, "{}", caps.name);
        assert!(disabled.coopmat_fallback, "{}", caps.name);
    }
}

#[test]
fn minimal_vulkan_1_2_uses_tiled_fallback() {
    let caps = simulated_minimal_vulkan_1_2();
    let sel = select_kernel_paths(&caps, false);
    assert!(!sel.coopmat_enabled);
    assert!(sel.coopmat_fallback);
    assert!(!sel.decode_wave32);
    assert!(!sel.partial_wave_risk);
}

#[test]
fn wave64_without_size_control_is_partial_wave_risk() {
    let caps = simulated_wave64_without_size_control();
    let sel = select_kernel_paths(&caps, false);
    assert!(!sel.wave32_available);
    assert!(!sel.coopmat_enabled);
    assert!(sel.coopmat_fallback);
    assert!(sel.partial_wave_risk);
}

#[test]
fn loader_candidates_match_this_os() {
    let names = redpyre_vk::loader::loader_candidates();
    assert!(!names.is_empty());
    #[cfg(target_os = "linux")]
    assert!(names.contains(&"libvulkan.so.1"));
    #[cfg(target_os = "macos")]
    assert!(names.contains(&"libvulkan.1.dylib"));
    #[cfg(target_os = "windows")]
    assert!(names.contains(&"vulkan-1.dll"));
}

#[test]
fn probe_does_not_require_linux_sysfs() {
    let report = redpyre_vk::probe_report();
    let _ = report.vulkan_available;
    let _ = report.host_ram_gib;
    assert!(
        report
            .uma_notes
            .iter()
            .any(|n| n.contains("210 GB/s") || n.contains("CPU") || !n.is_empty()),
        "probe notes should be populated"
    );
}
