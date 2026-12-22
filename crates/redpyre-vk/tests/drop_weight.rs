use redpyre_hal::ops::ComputeBackend;
use redpyre_vk::VulkanBackend;

fn vulkan_required() -> bool {
    std::env::var("REDPYRE_REQUIRE_VULKAN").ok().as_deref() == Some("1")
}

fn vk() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(be) => Some(be),
        Err(err) => {
            if vulkan_required() {
                panic!("REDPYRE_REQUIRE_VULKAN=1 but Vulkan is unavailable: {err}");
            }
            None
        }
    }
}

#[test]
fn drop_without_upload() {
    let Some(_be) = vk() else {
        return;
    };
}

#[test]
fn upload_without_release() {
    let Some(be) = vk() else {
        return;
    };
    let _h = be.upload_weight(&[0u8; 16]).unwrap();
}

#[test]
fn upload_then_release() {
    let Some(be) = vk() else {
        return;
    };
    let h = be.upload_weight(&[0u8; 16]).unwrap();
    be.release_weight(h).unwrap();
}
