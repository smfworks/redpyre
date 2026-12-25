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

#[test]
fn mxfp4_and_packed_expert_offset_matvec_parity() {
    let Some(vk) = vk() else {
        return;
    };
    let rows = 4usize;
    let cols = 128usize;
    let mut vals = Vec::new();
    for i in 0..(rows * cols * 2) {
        vals.push(((i % 13) as f32 - 6.0) * 0.07);
    }
    let packed = redpyre_formats::quantize_mxfp4(&vals).unwrap();
    let stride = packed.len() / 2;
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) - 16.0) * 0.03).collect();

    let cpu = redpyre_hal::cpu::CpuBackend::new();
    let cw = cpu.upload_weight(&packed).unwrap();
    let xb = cpu.alloc_f32(cols).unwrap();
    xb.write_f32(&x).unwrap();
    let yb = cpu.alloc_f32(rows).unwrap();
    cpu.matvec_at(
        MatvecKind::Mxfp4,
        cw,
        stride,
        xb.as_ref(),
        yb.as_ref(),
        rows,
        cols,
    )
    .unwrap();
    let cpu_y = yb.as_f32_slice().unwrap();

    let vw = vk.upload_weight(&packed).unwrap();
    let vxb = vk.alloc_f32(cols).unwrap();
    vxb.write_f32(&x).unwrap();
    let vyb = vk.alloc_f32(rows).unwrap();
    vk.matvec_at(
        MatvecKind::Mxfp4,
        vw,
        stride,
        vxb.as_ref(),
        vyb.as_ref(),
        rows,
        cols,
    )
    .unwrap();
    let vk_y = vyb.as_f32_slice().unwrap();
    vk.release_weight(vw).unwrap();
    for i in 0..rows {
        assert!(
            (cpu_y[i] - vk_y[i]).abs() < 1e-3,
            "MXFP4 expert row {i}: cpu {} vk {}",
            cpu_y[i],
            vk_y[i]
        );
        assert!(cpu_y[i].abs() > 1e-6, "MXFP4 expert row {i} stayed zero");
    }
}

#[test]
fn gemm_q8_and_mxfp4_match_repeated_matvec() {
    let Some(vk) = vk() else {
        return;
    };
    let rows = 8usize;
    let cols = 32usize;
    let n_tokens = 5usize;
    let mut vals = Vec::new();
    for i in 0..(rows * cols) {
        vals.push(((i % 13) as f32 - 6.0) * 0.05);
    }
    let x: Vec<f32> = (0..n_tokens * cols)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.04)
        .collect();
    for (kind, packed) in [
        (
            MatvecKind::Q8_0,
            redpyre_formats::quant::quantize_q8_0(&vals).unwrap(),
        ),
        (
            MatvecKind::Mxfp4,
            redpyre_formats::quantize_mxfp4(&vals).unwrap(),
        ),
    ] {
        let cpu = redpyre_hal::cpu::CpuBackend::new();
        let cw = cpu.upload_weight(&packed).unwrap();
        let cx = cpu.alloc_f32(x.len()).unwrap();
        cx.write_f32(&x).unwrap();
        let cy = cpu.alloc_f32(n_tokens * rows).unwrap();
        cpu.gemm(kind, cw, cx.as_ref(), cy.as_ref(), n_tokens, rows, cols)
            .unwrap();
        let vw = vk.upload_weight(&packed).unwrap();
        let vx = vk.alloc_f32(x.len()).unwrap();
        vx.write_f32(&x).unwrap();
        let vy = vk.alloc_f32(n_tokens * rows).unwrap();
        vk.gemm(kind, vw, vx.as_ref(), vy.as_ref(), n_tokens, rows, cols)
            .unwrap();
        let a = cy.as_f32_slice().unwrap();
        let b = vy.as_f32_slice().unwrap();
        let mut max = 0.0f32;
        for i in 0..a.len() {
            max = max.max((a[i] - b[i]).abs());
        }
        assert!(max < 2e-3, "{kind:?} gemm max abs diff {max}");
        assert!(a.iter().any(|v| v.abs() > 1e-4));
        vk.release_weight(vw).unwrap();
    }
}

#[test]
fn gemm_matches_repeated_matvec() {
    let Some(vk) = vk() else {
        return;
    };
    let rows = 16usize;
    let cols = 16usize;
    let n_tokens = 8usize;
    let mut w = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            w[r * cols + c] = ((r * 3 + c) as f32 - 20.0) * 0.02;
        }
    }
    let wbytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut x = vec![0.0f32; n_tokens * cols];
    for t in 0..n_tokens {
        for c in 0..cols {
            x[t * cols + c] = ((t + c) as f32 - 8.0) * 0.05;
        }
    }
    let cpu = redpyre_hal::cpu::CpuBackend::new();
    let cw = cpu.upload_weight(&wbytes).unwrap();
    let cx = cpu.alloc_f32(n_tokens * cols).unwrap();
    cx.write_f32(&x).unwrap();
    let cy = cpu.alloc_f32(n_tokens * rows).unwrap();
    cpu.gemm(
        MatvecKind::F32,
        cw,
        cx.as_ref(),
        cy.as_ref(),
        n_tokens,
        rows,
        cols,
    )
    .unwrap();
    let cpu_y = cy.as_f32_slice().unwrap();

    let vw = vk.upload_weight(&wbytes).unwrap();
    let vx = vk.alloc_f32(n_tokens * cols).unwrap();
    vx.write_f32(&x).unwrap();
    let vy = vk.alloc_f32(n_tokens * rows).unwrap();
    vk.gemm(
        MatvecKind::F32,
        vw,
        vx.as_ref(),
        vy.as_ref(),
        n_tokens,
        rows,
        cols,
    )
    .unwrap();
    let vk_y = vy.as_f32_slice().unwrap();
    vk.release_weight(vw).unwrap();
    let mut max = 0.0f32;
    let mut scale = 0.0f32;
    for i in 0..cpu_y.len() {
        max = max.max((cpu_y[i] - vk_y[i]).abs());
        scale = scale.max(cpu_y[i].abs());
    }
    let tol = if vk.f32_gemm_coop_enabled() {
        (scale * 2e-3).max(1e-4)
    } else {
        1e-4
    };
    assert!(max < tol, "gemm max abs diff {max} scale {scale}");
    assert!(cpu_y.iter().any(|v| v.abs() > 1e-4));
}

#[test]
fn small_batch_mxfp4_and_q8_match_looped_matvec() {
    let Some(vk) = vk() else {
        return;
    };
    let rows = 4usize;
    let cols = 32usize;
    let n_tokens = 4usize;
    let mx = redpyre_formats::quantize_mxfp4(&vec![0.25f32; rows * cols]).unwrap();
    let q8 = {
        // One Q8_0 block per row: f16 scale 1.0 then 32 int8 values of 2.
        let mut out = Vec::new();
        for _ in 0..rows {
            out.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
            out.extend(std::iter::repeat_n(2u8, 32));
        }
        out
    };
    for (kind, weights) in [(MatvecKind::Mxfp4, mx), (MatvecKind::Q8_0, q8)] {
        let x: Vec<f32> = (0..n_tokens * cols)
            .map(|i| ((i % 7) as f32) * 0.1 - 0.3)
            .collect();
        let w = vk.upload_weight(&weights).unwrap();
        let xb = vk.alloc_f32(n_tokens * cols).unwrap();
        xb.write_f32(&x).unwrap();
        let yb = vk.alloc_f32(n_tokens * rows).unwrap();
        vk.gemm(kind, w, xb.as_ref(), yb.as_ref(), n_tokens, rows, cols)
            .unwrap();
        let gpu = yb.as_f32_slice().unwrap();
        for t in 0..n_tokens {
            let cpu = cpu_matvec(kind, &weights, &x[t * cols..(t + 1) * cols], rows, cols);
            for r in 0..rows {
                let g = gpu[t * rows + r];
                assert!(
                    (cpu[r] - g).abs() < 2e-3,
                    "{kind:?} t{t} r{r}: cpu {} vk {}",
                    cpu[r],
                    g
                );
            }
        }
        vk.release_weight(w).unwrap();
    }
}

#[test]
fn grouped_batch_mxfp4_and_q8_match_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let rows = 4usize;
    let cols = 32usize;
    let experts = 3usize;
    let mut vals = Vec::new();
    for i in 0..(experts * rows * cols) {
        vals.push(((i % 13) as f32 - 6.0) * 0.05);
    }
    // n = 8 is one full 8-token Y-tile. n = 13 and n = 73 span several
    // Y-tiles with a partial last tile, and n = 73 also covers 65..=128.
    for n in [8usize, 13, 73] {
        let x: Vec<f32> = (0..n * cols)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.07)
            .collect();
        // Mix contiguous expert runs with switches, including across tile edges.
        let expert: Vec<f32> = (0..n)
            .map(|t| [0.0f32, 0.0, 2.0, 2.0, 1.0, 1.0, 0.0, 2.0][t % 8])
            .collect();
        for (kind, weights) in [
            (
                MatvecKind::Q8_0,
                redpyre_formats::quant::quantize_q8_0(&vals).unwrap(),
            ),
            (
                MatvecKind::Mxfp4,
                redpyre_formats::quantize_mxfp4(&vals).unwrap(),
            ),
        ] {
            let stride = weights.len() / experts;
            let run = |be: &dyn ComputeBackend| {
                let wh = be.upload_weight(&weights).unwrap();
                let xb = be.alloc_f32(x.len()).unwrap();
                let yb = be.alloc_f32(n * rows).unwrap();
                let eb = be.alloc_f32(n).unwrap();
                xb.write_f32(&x).unwrap();
                eb.write_f32(&expert).unwrap();
                be.gemm_grouped(
                    kind,
                    wh,
                    eb.as_ref(),
                    stride,
                    xb.as_ref(),
                    yb.as_ref(),
                    n,
                    rows,
                    cols,
                )
                .unwrap();
                let out = yb.as_f32_slice().unwrap();
                be.release_weight(wh).unwrap();
                out
            };
            let cpu_y = run(&cpu);
            let vk_y = run(&vk);
            assert_eq!(cpu_y.len(), n * rows);
            assert!(cpu_y.iter().any(|v| v.abs() > 1e-4));
            for i in 0..cpu_y.len() {
                assert!(
                    (cpu_y[i] - vk_y[i]).abs() < 2e-3,
                    "{kind:?} grouped batch n={n} {i}: cpu {} vk {}",
                    cpu_y[i],
                    vk_y[i]
                );
            }
        }
    }
}
