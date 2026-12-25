//! Device enumeration and capability probing.

use std::ffi::CStr;

use ash::{vk, Entry, Instance};

use crate::loader::{create_instance, load_entry};

#[derive(Debug, Clone)]
pub struct HeapInfo {
    pub index: u32,
    pub size_bytes: u64,
    pub device_local: bool,
}

#[derive(Debug, Clone)]
pub struct MemoryTypeInfo {
    pub index: u32,
    pub heap: u32,
    pub device_local: bool,
    pub host_visible: bool,
    pub host_coherent: bool,
}

#[derive(Debug, Clone)]
pub struct CoopMatShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_type: String,
    pub b_type: String,
    pub c_type: String,
    pub result_type: String,
    pub scope: String,
}

#[derive(Debug, Clone)]
pub struct DeviceProbe {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: String,
    pub api_version: String,
    pub driver_version: u32,
    pub subgroup_size: u32,
    pub min_subgroup_size: Option<u32>,
    pub max_subgroup_size: Option<u32>,
    pub max_compute_workgroup_subgroups: Option<u32>,
    pub required_subgroup_size_stages: Option<String>,
    pub subgroup_size_control: bool,
    pub subgroup_ops: String,
    pub shader_float16: bool,
    pub shader_int8: bool,
    pub cooperative_matrix: bool,
    pub external_memory_host: bool,
    pub heaps: Vec<HeapInfo>,
    pub memory_types: Vec<MemoryTypeInfo>,
    pub device_local_host_visible: bool,
    pub coop_shapes: Vec<CoopMatShape>,
    pub extensions: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ProbeReport {
    pub vulkan_available: bool,
    pub loader_error: Option<String>,
    pub devices: Vec<DeviceProbe>,
    pub host_ram_gib: Option<f64>,
    pub uma_notes: Vec<String>,
}

pub fn probe_report() -> ProbeReport {
    let host_ram_gib = read_host_ram_gib();
    let mut uma_notes = read_uma_notes();
    if let Some(g) = host_ram_gib {
        uma_notes.push(format!("OS-visible RAM: {g:.1} GiB"));
    }
    uma_notes.push("Strix Halo measured GPU ceiling used by bench: 210 GB/s".into());

    match load_entry() {
        Err(e) => ProbeReport {
            vulkan_available: false,
            loader_error: Some(e),
            devices: vec![],
            host_ram_gib,
            uma_notes,
        },
        Ok(entry) => match create_instance(&entry, c"redpyre-probe") {
            Err(e) => ProbeReport {
                vulkan_available: false,
                loader_error: Some(e),
                devices: vec![],
                host_ram_gib,
                uma_notes,
            },
            Ok(instance) => {
                let devices = unsafe { enumerate_devices(&entry, &instance) };
                unsafe { instance.destroy_instance(None) };
                ProbeReport {
                    vulkan_available: true,
                    loader_error: None,
                    devices,
                    host_ram_gib,
                    uma_notes,
                }
            }
        },
    }
}

unsafe fn enumerate_devices(entry: &Entry, instance: &Instance) -> Vec<DeviceProbe> {
    let phys = instance.enumerate_physical_devices().unwrap_or_default();
    phys.into_iter()
        .map(|pd| probe_one(entry, instance, pd))
        .collect()
}

unsafe fn probe_one(entry: &Entry, instance: &Instance, pd: vk::PhysicalDevice) -> DeviceProbe {
    let props = instance.get_physical_device_properties(pd);
    let name = CStr::from_ptr(props.device_name.as_ptr())
        .to_string_lossy()
        .into_owned();
    let api = format!(
        "{}.{}.{}",
        vk::api_version_major(props.api_version),
        vk::api_version_minor(props.api_version),
        vk::api_version_patch(props.api_version)
    );

    let ext_props = instance
        .enumerate_device_extension_properties(pd)
        .unwrap_or_default();
    let extensions: Vec<String> = ext_props
        .iter()
        .map(|e| {
            CStr::from_ptr(e.extension_name.as_ptr())
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    let has = |n: &str| extensions.iter().any(|e| e == n);

    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let size_control =
        has("VK_EXT_subgroup_size_control") || props.api_version >= vk::API_VERSION_1_3;
    let mut size_ctrl = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
    if size_control {
        props2 = props2.push_next(&mut size_ctrl);
    }
    instance.get_physical_device_properties2(pd, &mut props2);
    let (min_subgroup_size, max_subgroup_size, max_compute_workgroup_subgroups, required_stages) =
        if size_control && size_ctrl.min_subgroup_size > 0 && size_ctrl.max_subgroup_size > 0 {
            (
                Some(size_ctrl.min_subgroup_size),
                Some(size_ctrl.max_subgroup_size),
                Some(size_ctrl.max_compute_workgroup_subgroups),
                Some(format!("{:?}", size_ctrl.required_subgroup_size_stages)),
            )
        } else {
            (None, None, None, None)
        };

    let mut f16i8 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f16i8);
    instance.get_physical_device_features2(pd, &mut feats2);

    let mem = instance.get_physical_device_memory_properties(pd);
    let mut heaps = Vec::new();
    for i in 0..mem.memory_heap_count {
        let h = mem.memory_heaps[i as usize];
        heaps.push(HeapInfo {
            index: i,
            size_bytes: h.size,
            device_local: h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
        });
    }
    let mut memory_types = Vec::new();
    let mut dl_hv = false;
    for i in 0..mem.memory_type_count {
        let t = mem.memory_types[i as usize];
        let device_local = t
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let host_visible = t
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let host_coherent = t
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        if device_local && host_visible {
            dl_hv = true;
        }
        memory_types.push(MemoryTypeInfo {
            index: i,
            heap: t.heap_index,
            device_local,
            host_visible,
            host_coherent,
        });
    }

    let coop = has("VK_KHR_cooperative_matrix");
    let coop_shapes = if coop {
        query_coop_shapes(entry, instance, pd)
    } else {
        vec![]
    };

    DeviceProbe {
        name,
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        device_type: format!("{:?}", props.device_type),
        api_version: api,
        driver_version: props.driver_version,
        subgroup_size: subgroup.subgroup_size,
        min_subgroup_size,
        max_subgroup_size,
        max_compute_workgroup_subgroups,
        required_subgroup_size_stages: required_stages,
        subgroup_size_control: size_control
            && min_subgroup_size.is_some()
            && max_subgroup_size.is_some(),
        subgroup_ops: format!("{:?}", subgroup.supported_operations),
        shader_float16: f16i8.shader_float16 == vk::TRUE,
        shader_int8: f16i8.shader_int8 == vk::TRUE,
        cooperative_matrix: coop,
        external_memory_host: has("VK_EXT_external_memory_host"),
        heaps,
        memory_types,
        device_local_host_visible: dl_hv,
        coop_shapes,
        extensions,
    }
}

unsafe fn query_coop_shapes(
    entry: &Entry,
    instance: &Instance,
    pd: vk::PhysicalDevice,
) -> Vec<CoopMatShape> {
    let fp = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    match fp.get_physical_device_cooperative_matrix_properties(pd) {
        Ok(props) => props
            .into_iter()
            .map(|p| CoopMatShape {
                m: p.m_size,
                n: p.n_size,
                k: p.k_size,
                a_type: format!("{:?}", p.a_type),
                b_type: format!("{:?}", p.b_type),
                c_type: format!("{:?}", p.c_type),
                result_type: format!("{:?}", p.result_type),
                scope: format!("{:?}", p.scope),
            })
            .collect(),
        Err(_) => Vec::new(),
    }
}

fn read_host_ram_gib() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        read_linux_meminfo_gib()
    }
    #[cfg(target_os = "macos")]
    {
        read_macos_memsize_gib()
    }
    #[cfg(target_os = "windows")]
    {
        read_windows_mem_gib()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        None
    }
}

fn read_uma_notes() -> Vec<String> {
    #[cfg(target_os = "linux")]
    {
        read_linux_uma_notes()
    }
    #[cfg(target_os = "macos")]
    {
        vec![
            "macOS: Linux DRM sysfs VRAM/GTT probes are not used".into(),
            "Apple Silicon uses unified memory; UMA/GTT notes apply to Strix Halo on Linux".into(),
        ]
    }
    #[cfg(target_os = "windows")]
    {
        vec![
            "Windows: Linux DRM sysfs VRAM/GTT probes are not used".into(),
            "Query adapter memory with the vendor driver tools; RedPyre reports Vulkan heaps above"
                .into(),
        ]
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        vec!["host UMA/GTT probes are implemented for Linux, macOS, and Windows".into()]
    }
}

#[cfg(target_os = "linux")]
fn read_linux_meminfo_gib() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024.0 / 1024.0);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn read_linux_uma_notes() -> Vec<String> {
    let mut notes = Vec::new();
    if let Ok(s) = std::fs::read_to_string("/proc/cmdline") {
        if let Some(idx) = s.find("ttm.pages_limit=") {
            let rest = &s[idx + "ttm.pages_limit=".len()..];
            let val: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            notes.push(format!("kernel ttm.pages_limit={val}"));
        }
    }
    for card in ["card0", "card1"] {
        let vram = format!("/sys/class/drm/{card}/device/mem_info_vram_total");
        let gtt = format!("/sys/class/drm/{card}/device/mem_info_gtt_total");
        if let Ok(v) = std::fs::read_to_string(&vram) {
            notes.push(format!("{card} VRAM total: {} bytes", v.trim()));
        }
        if let Ok(v) = std::fs::read_to_string(&gtt) {
            notes.push(format!("{card} GTT total: {} bytes", v.trim()));
        }
    }
    notes
}

#[cfg(target_os = "macos")]
fn read_macos_memsize_gib() -> Option<f64> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let bytes: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some(bytes / 1024.0 / 1024.0 / 1024.0)
}

#[cfg(target_os = "windows")]
fn read_windows_mem_gib() -> Option<f64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 || status.ull_total_phys == 0 {
        return None;
    }
    Some(status.ull_total_phys as f64 / 1024.0 / 1024.0 / 1024.0)
}
