//! Cross-platform Vulkan loader discovery and instance creation.

use std::ffi::CStr;

use ash::{vk, Entry, Instance};

/// Candidate Vulkan loader library names for the current OS.
pub fn loader_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["vulkan-1.dll"]
    }
    #[cfg(target_os = "macos")]
    {
        &["libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib"]
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        &["libvulkan.so.1", "libvulkan.so"]
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        &["libvulkan.so.1"]
    }
}

/// Actionable hint when no Vulkan ICD/loader is installed.
pub fn missing_loader_hint() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "install a GPU driver that provides vulkan-1.dll (AMD Adrenalin, NVIDIA, or Intel Arc), or the LunarG Vulkan SDK"
    }
    #[cfg(target_os = "macos")]
    {
        "install MoltenVK or the LunarG Vulkan SDK so libvulkan.1.dylib / libvulkan.dylib is on the loader path"
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "install the Vulkan loader (libvulkan.so.1) and a driver ICD such as Mesa RADV (mesa-vulkan-drivers) or the vendor ICD"
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        "install a Vulkan loader and ICD for this operating system"
    }
}

/// Load the platform Vulkan loader, trying each well-known library name.
pub fn load_entry() -> Result<Entry, String> {
    let mut errors = Vec::new();
    for name in loader_candidates() {
        match unsafe { Entry::load_from(name) } {
            Ok(entry) => return Ok(entry),
            Err(e) => errors.push(format!("{name}: {e}")),
        }
    }
    Err(format!(
        "failed to load Vulkan loader ({}) — {}",
        errors.join("; "),
        missing_loader_hint()
    ))
}

fn instance_extension_names(entry: &Entry) -> Vec<String> {
    unsafe { entry.enumerate_instance_extension_properties(None) }
        .unwrap_or_default()
        .into_iter()
        .map(|e| {
            unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

/// Create a Vulkan 1.2 instance, enabling `VK_KHR_portability_enumeration`
/// when the loader advertises it (required to see MoltenVK devices).
pub fn create_instance(entry: &Entry, app_name: &CStr) -> Result<Instance, String> {
    let app = vk::ApplicationInfo::default()
        .application_name(app_name)
        .application_version(1)
        .engine_name(app_name)
        .engine_version(1)
        .api_version(vk::API_VERSION_1_2);

    let available = instance_extension_names(entry);
    let portability = available
        .iter()
        .any(|e| e == "VK_KHR_portability_enumeration");
    let portability_name = vk::KHR_PORTABILITY_ENUMERATION_NAME;
    let ext_ptrs = [portability_name.as_ptr()];

    let mut info = vk::InstanceCreateInfo::default().application_info(&app);
    if portability {
        info = info
            .enabled_extension_names(&ext_ptrs)
            .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
    }
    unsafe { entry.create_instance(&info, None) }.map_err(|e| format!("vkCreateInstance: {e}"))
}
