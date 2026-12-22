use redpyre_formats::quant::{pack_q5_k_block, pack_q6_k_block};
use redpyre_formats::{dequant_q5_k, dequant_q6_k};
use redpyre_hal::cpu::CpuBackend;
use redpyre_hal::ops::{ComputeBackend, MatvecKind};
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

fn q5_block(dmin: f32) -> Vec<u8> {
    let mut scales = [0u8; 12];
    scales[0] = 7;
    scales[1] = 11;
    scales[4] = 3;
    scales[5] = 5;
    scales[2] = 9;
    scales[3] = 13;
    scales[6] = 2;
    scales[7] = 4;
    scales[8] = 0x21;
    scales[9] = 0x43;
    scales[10] = 0x65;
    scales[11] = 0x87;
    let mut qh = [0u8; 32];
    let mut qs = [0u8; 128];
    for l in 0..32 {
        qh[l] = 0b1010_0101;
        qs[l] = 0xA3;
        qs[32 + l] = 0x5C;
        qs[64 + l] = 0x1F;
        qs[96 + l] = 0xE0;
    }
    pack_q5_k_block(0.5, dmin, &scales, &qh, &qs)
}

fn q6_block() -> Vec<u8> {
    let mut ql = [0u8; 128];
    let mut qh = [0u8; 64];
    ql.fill(0xA5);
    qh.fill(0x1B);
    let scales: [i8; 16] = [3, -2, 5, -7, 1, -4, 8, -1, 2, -3, 6, -8, 4, -5, 7, -6];
    pack_q6_k_block(&ql, &qh, &scales, 0.125)
}

fn cpu_matvec(kind: MatvecKind, weights: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let cpu = CpuBackend::new();
    let w = cpu.upload_weight(weights).unwrap();
    let xb = cpu.alloc_f32(cols).unwrap();
    xb.write_f32(x).unwrap();
    let yb = cpu.alloc_f32(rows).unwrap();
    cpu.matvec(kind, w, xb.as_ref(), yb.as_ref(), rows, cols)
        .unwrap();
    yb.as_f32_slice().unwrap()
}

fn vk_matvec(
    vk: &VulkanBackend,
    kind: MatvecKind,
    weights: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let w = vk.upload_weight(weights).unwrap();
    let xb = vk.alloc_f32(cols).unwrap();
    xb.write_f32(x).unwrap();
    let yb = vk.alloc_f32(rows).unwrap();
    vk.matvec(kind, w, xb.as_ref(), yb.as_ref(), rows, cols)
        .unwrap();
    let out = yb.as_f32_slice().unwrap();
    vk.release_weight(w).unwrap();
    out
}

#[test]
fn q5_k_cpu_vulkan_matvec_parity_nonzero_dmin() {
    let Some(vk) = vk() else {
        return;
    };
    let rows = 2usize;
    let cols = 256usize;
    let mut weights = q5_block(0.25);
    weights.extend_from_slice(&q5_block(0.5));
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) - 128.0) * 0.01).collect();
    let cpu = cpu_matvec(MatvecKind::Q5K, &weights, &x, rows, cols);
    let gpu = vk_matvec(&vk, MatvecKind::Q5K, &weights, &x, rows, cols);
    for i in 0..rows {
        assert!(
            (cpu[i] - gpu[i]).abs() < 1e-3,
            "Q5_K row {i}: cpu {} vk {}",
            cpu[i],
            gpu[i]
        );
    }
    let deq = dequant_q5_k(&weights[..176], 256).unwrap();
    assert!(deq.iter().any(|v| v.abs() > 1e-4));
}

#[test]
fn q6_k_cpu_vulkan_matvec_parity_negative_scales() {
    let Some(vk) = vk() else {
        return;
    };
    let rows = 2usize;
    let cols = 256usize;
    let mut weights = q6_block();
    weights.extend_from_slice(&q6_block());
    let x: Vec<f32> = (0..cols).map(|i| ((i % 9) as f32 - 4.0) * 0.05).collect();
    let cpu = cpu_matvec(MatvecKind::Q6K, &weights, &x, rows, cols);
    let gpu = vk_matvec(&vk, MatvecKind::Q6K, &weights, &x, rows, cols);
    for i in 0..rows {
        assert!(
            (cpu[i] - gpu[i]).abs() < 1e-3,
            "Q6_K row {i}: cpu {} vk {}",
            cpu[i],
            gpu[i]
        );
    }
    let deq = dequant_q6_k(&weights[..210], 256).unwrap();
    assert!(deq.iter().any(|v| *v < 0.0));
    assert!(deq.iter().any(|v| *v > 0.0));
}
