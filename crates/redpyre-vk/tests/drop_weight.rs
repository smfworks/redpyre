use redpyre_hal::ops::ComputeBackend;
use redpyre_vk::VulkanBackend;

#[test]
fn drop_without_upload() {
    let Ok(_be) = VulkanBackend::new() else {
        return;
    };
}

#[test]
fn upload_without_release() {
    let Ok(be) = VulkanBackend::new() else { return };
    let _h = be.upload_weight(&[0u8; 16]).unwrap();
}

#[test]
fn upload_then_release() {
    let Ok(be) = VulkanBackend::new() else { return };
    let h = be.upload_weight(&[0u8; 16]).unwrap();
    be.release_weight(h).unwrap();
}
