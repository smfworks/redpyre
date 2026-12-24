use redpyre_hal::cpu::CpuBackend;
use redpyre_hal::ops::{AttentionGqa, ComputeBackend, MatvecKind, RopeKind, RopeParams};
use redpyre_vk::{coop_env_allows, cooperative_matrix_config_supported, VulkanBackend};

fn assert_vk_matches_cpu(cpu: &[f32], vk: &[f32]) {
    assert_eq!(cpu.len(), vk.len());
    let mut max = 0.0f32;
    for (a, b) in cpu.iter().zip(vk.iter()) {
        max = max.max((a - b).abs());
    }
    assert!(max < 1e-4, "vk vs cpu max abs diff {max}");
    assert!(cpu.iter().any(|v| v.abs() > 1e-6), "cpu output stayed zero");
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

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
fn two_equal_length_rmsnorms_keep_distinct_weights() {
    let Some(be) = vk() else {
        return;
    };
    let x = be.alloc_f32(4).unwrap();
    x.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let y1 = be.alloc_f32(4).unwrap();
    let y2 = be.alloc_f32(4).unwrap();
    let w1 = be
        .upload_weight(
            &[1.0f32, 1.0, 1.0, 1.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let w2 = be
        .upload_weight(
            &[2.0f32, 2.0, 2.0, 2.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    be.rmsnorm(x.as_ref(), w1, y1.as_ref(), 1, 4, 1e-6).unwrap();
    be.rmsnorm(x.as_ref(), w2, y2.as_ref(), 1, 4, 1e-6).unwrap();
    let a = y1.as_f32_slice().unwrap();
    let b = y2.as_f32_slice().unwrap();
    for i in 0..4 {
        assert!((b[i] - 2.0 * a[i]).abs() < 1e-4, "{} vs {}", a[i], b[i]);
    }
    be.release_weight(w1).unwrap();
    be.release_weight(w2).unwrap();
}

#[test]
fn chained_dispatches_without_host_read() {
    let Some(be) = vk() else {
        return;
    };
    let x = be.alloc_f32(4).unwrap();
    x.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let y = be.alloc_f32(4).unwrap();
    let z = be.alloc_f32(4).unwrap();
    let w = be
        .upload_weight(
            &[1.0f32, 1.0, 1.0, 1.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    be.rmsnorm(x.as_ref(), w, y.as_ref(), 1, 4, 1e-6).unwrap();
    be.rmsnorm(y.as_ref(), w, z.as_ref(), 1, 4, 1e-6).unwrap();
    let out = z.as_f32_slice().unwrap();
    let cpu = CpuBackend::new();
    let cw = cpu
        .upload_weight(&f32_bytes(&[1.0, 1.0, 1.0, 1.0]))
        .unwrap();
    let cx = cpu.alloc_f32(4).unwrap();
    cx.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let cy = cpu.alloc_f32(4).unwrap();
    let cz = cpu.alloc_f32(4).unwrap();
    cpu.rmsnorm(cx.as_ref(), cw, cy.as_ref(), 1, 4, 1e-6)
        .unwrap();
    cpu.rmsnorm(cy.as_ref(), cw, cz.as_ref(), 1, 4, 1e-6)
        .unwrap();
    assert_vk_matches_cpu(&cz.as_f32_slice().unwrap(), &out);
    be.release_weight(w).unwrap();
}

#[test]
fn rmsnorm_then_matvec_without_host_read() {
    let Some(be) = vk() else {
        return;
    };
    let x = be.alloc_f32(4).unwrap();
    x.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let y = be.alloc_f32(4).unwrap();
    let z = be.alloc_f32(2).unwrap();
    let nw = be
        .upload_weight(
            &[1.0f32, 1.0, 1.0, 1.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let mw = be
        .upload_weight(
            &[0.5f32, 0.0, 0.0, 0.5, 0.25, 0.25, 0.25, 0.25]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    be.rmsnorm(x.as_ref(), nw, y.as_ref(), 1, 4, 1e-6).unwrap();
    be.matvec(
        redpyre_hal::ops::MatvecKind::F32,
        mw,
        y.as_ref(),
        z.as_ref(),
        2,
        4,
    )
    .unwrap();
    let out = z.as_f32_slice().unwrap();
    let cpu = CpuBackend::new();
    let cn = cpu
        .upload_weight(&f32_bytes(&[1.0, 1.0, 1.0, 1.0]))
        .unwrap();
    let cm = cpu
        .upload_weight(&f32_bytes(&[0.5, 0.0, 0.0, 0.5, 0.25, 0.25, 0.25, 0.25]))
        .unwrap();
    let cx = cpu.alloc_f32(4).unwrap();
    cx.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let cy = cpu.alloc_f32(4).unwrap();
    let cz = cpu.alloc_f32(2).unwrap();
    cpu.rmsnorm(cx.as_ref(), cn, cy.as_ref(), 1, 4, 1e-6)
        .unwrap();
    cpu.matvec(MatvecKind::F32, cm, cy.as_ref(), cz.as_ref(), 2, 4)
        .unwrap();
    assert_vk_matches_cpu(&cz.as_f32_slice().unwrap(), &out);
    be.release_weight(nw).unwrap();
    be.release_weight(mw).unwrap();
}

#[test]
fn command_buffer_reuse_across_flushes() {
    let Some(be) = vk() else {
        return;
    };
    let x = be.alloc_f32(4).unwrap();
    x.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let y = be.alloc_f32(4).unwrap();
    let z = be.alloc_f32(4).unwrap();
    let w = be
        .upload_weight(
            &[1.0f32, 1.0, 1.0, 1.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    for _ in 0..8 {
        be.rmsnorm(x.as_ref(), w, y.as_ref(), 1, 4, 1e-6).unwrap();
        be.rmsnorm(y.as_ref(), w, z.as_ref(), 1, 4, 1e-6).unwrap();
        let out = z.as_f32_slice().unwrap();
        let cpu = CpuBackend::new();
        let cw = cpu
            .upload_weight(&f32_bytes(&[1.0, 1.0, 1.0, 1.0]))
            .unwrap();
        let cx = cpu.alloc_f32(4).unwrap();
        cx.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let cy = cpu.alloc_f32(4).unwrap();
        let cz = cpu.alloc_f32(4).unwrap();
        cpu.rmsnorm(cx.as_ref(), cw, cy.as_ref(), 1, 4, 1e-6)
            .unwrap();
        cpu.rmsnorm(cy.as_ref(), cw, cz.as_ref(), 1, 4, 1e-6)
            .unwrap();
        assert_vk_matches_cpu(&cz.as_f32_slice().unwrap(), &out);
    }
    be.release_weight(w).unwrap();
}

#[test]
fn ffn_chain_without_host_read() {
    let Some(be) = vk() else {
        return;
    };
    let x = be.alloc_f32(16).unwrap();
    x.write_f32(&[0.1f32; 16]).unwrap();
    let xn = be.alloc_f32(16).unwrap();
    let gate = be.alloc_f32(32).unwrap();
    let up = be.alloc_f32(32).unwrap();
    let hid = be.alloc_f32(32).unwrap();
    let out = be.alloc_f32(16).unwrap();
    let nw = be
        .upload_weight(
            &[1.0f32; 16]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let mut gw = Vec::new();
    for i in 0..(16 * 32) {
        gw.extend_from_slice(&(0.01f32 * ((i % 7) as f32)).to_le_bytes());
    }
    let gate_w = be.upload_weight(&gw).unwrap();
    let up_w = be.upload_weight(&gw).unwrap();
    let mut dw = Vec::new();
    for i in 0..(32 * 16) {
        dw.extend_from_slice(&(0.01f32 * ((i % 5) as f32)).to_le_bytes());
    }
    let down_w = be.upload_weight(&dw).unwrap();
    be.rmsnorm(x.as_ref(), nw, xn.as_ref(), 1, 16, 1e-5)
        .unwrap();
    be.matvec(
        redpyre_hal::ops::MatvecKind::F32,
        gate_w,
        xn.as_ref(),
        gate.as_ref(),
        32,
        16,
    )
    .unwrap();
    be.matvec(
        redpyre_hal::ops::MatvecKind::F32,
        up_w,
        xn.as_ref(),
        up.as_ref(),
        32,
        16,
    )
    .unwrap();
    be.swiglu(gate.as_ref(), up.as_ref(), hid.as_ref(), 32)
        .unwrap();
    be.matvec(
        redpyre_hal::ops::MatvecKind::F32,
        down_w,
        hid.as_ref(),
        out.as_ref(),
        16,
        32,
    )
    .unwrap();
    for _ in 0..6 {
        be.rmsnorm(x.as_ref(), nw, xn.as_ref(), 1, 16, 1e-5)
            .unwrap();
        be.matvec(
            redpyre_hal::ops::MatvecKind::F32,
            gate_w,
            xn.as_ref(),
            gate.as_ref(),
            32,
            16,
        )
        .unwrap();
        be.matvec(
            redpyre_hal::ops::MatvecKind::F32,
            up_w,
            xn.as_ref(),
            up.as_ref(),
            32,
            16,
        )
        .unwrap();
        be.swiglu(gate.as_ref(), up.as_ref(), hid.as_ref(), 32)
            .unwrap();
        be.matvec(
            redpyre_hal::ops::MatvecKind::F32,
            down_w,
            hid.as_ref(),
            out.as_ref(),
            16,
            32,
        )
        .unwrap();
    }
    let got = out.as_f32_slice().unwrap();
    let cpu = CpuBackend::new();
    let cn = cpu.upload_weight(&f32_bytes(&[1.0f32; 16])).unwrap();
    let cgw = cpu.upload_weight(&gw).unwrap();
    let cdw = cpu.upload_weight(&dw).unwrap();
    let cx = cpu.alloc_f32(16).unwrap();
    cx.write_f32(&[0.1f32; 16]).unwrap();
    let cxn = cpu.alloc_f32(16).unwrap();
    let cgate = cpu.alloc_f32(32).unwrap();
    let cup = cpu.alloc_f32(32).unwrap();
    let chid = cpu.alloc_f32(32).unwrap();
    let cout = cpu.alloc_f32(16).unwrap();
    cpu.rmsnorm(cx.as_ref(), cn, cxn.as_ref(), 1, 16, 1e-5)
        .unwrap();
    cpu.matvec(MatvecKind::F32, cgw, cxn.as_ref(), cgate.as_ref(), 32, 16)
        .unwrap();
    cpu.matvec(MatvecKind::F32, cgw, cxn.as_ref(), cup.as_ref(), 32, 16)
        .unwrap();
    cpu.swiglu(cgate.as_ref(), cup.as_ref(), chid.as_ref(), 32)
        .unwrap();
    cpu.matvec(MatvecKind::F32, cdw, chid.as_ref(), cout.as_ref(), 16, 32)
        .unwrap();
    assert_vk_matches_cpu(&cout.as_f32_slice().unwrap(), &got);
    be.release_weight(nw).unwrap();
    be.release_weight(gate_w).unwrap();
    be.release_weight(up_w).unwrap();
    be.release_weight(down_w).unwrap();
}

#[test]
fn matvec_then_swiglu_without_host_read() {
    let Some(be) = vk() else {
        return;
    };
    let x = be.alloc_f32(4).unwrap();
    x.write_f32(&[0.1, 0.2, 0.3, 0.4]).unwrap();
    let gate = be.alloc_f32(8).unwrap();
    let up = be.alloc_f32(8).unwrap();
    let hid = be.alloc_f32(8).unwrap();
    let mut wbytes = Vec::new();
    for i in 0..32 {
        wbytes.extend_from_slice(&(0.01f32 * (i as f32 + 1.0)).to_le_bytes());
    }
    let w = be.upload_weight(&wbytes).unwrap();
    be.matvec(
        redpyre_hal::ops::MatvecKind::F32,
        w,
        x.as_ref(),
        gate.as_ref(),
        8,
        4,
    )
    .unwrap();
    be.matvec(
        redpyre_hal::ops::MatvecKind::F32,
        w,
        x.as_ref(),
        up.as_ref(),
        8,
        4,
    )
    .unwrap();
    be.swiglu(gate.as_ref(), up.as_ref(), hid.as_ref(), 8)
        .unwrap();
    let got = hid.as_f32_slice().unwrap();
    let cpu = CpuBackend::new();
    let cw = cpu.upload_weight(&wbytes).unwrap();
    let cx = cpu.alloc_f32(4).unwrap();
    cx.write_f32(&[0.1, 0.2, 0.3, 0.4]).unwrap();
    let cg = cpu.alloc_f32(8).unwrap();
    let cu = cpu.alloc_f32(8).unwrap();
    let ch = cpu.alloc_f32(8).unwrap();
    cpu.matvec(MatvecKind::F32, cw, cx.as_ref(), cg.as_ref(), 8, 4)
        .unwrap();
    cpu.matvec(MatvecKind::F32, cw, cx.as_ref(), cu.as_ref(), 8, 4)
        .unwrap();
    cpu.swiglu(cg.as_ref(), cu.as_ref(), ch.as_ref(), 8)
        .unwrap();
    assert_vk_matches_cpu(&ch.as_f32_slice().unwrap(), &got);
    be.release_weight(w).unwrap();
}

#[test]
fn attention_then_matvec_without_host_read() {
    let Some(be) = vk() else {
        return;
    };
    let q = be.alloc_f32(4).unwrap();
    let k = be.alloc_f32(4).unwrap();
    let v = be.alloc_f32(4).unwrap();
    let attn = be.alloc_f32(4).unwrap();
    let out = be.alloc_f32(4).unwrap();
    q.write_f32(&[0.1, 0.2, 0.3, 0.4]).unwrap();
    k.write_f32(&[0.2, 0.1, 0.0, 0.3]).unwrap();
    v.write_f32(&[0.4, 0.3, 0.2, 0.1]).unwrap();
    let w = be
        .upload_weight(
            &[
                1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        )
        .unwrap();
    be.attention_gqa(
        q.as_ref(),
        k.as_ref(),
        v.as_ref(),
        attn.as_ref(),
        redpyre_hal::ops::AttentionGqa {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 4,
            seq_len: 1,
            n_tokens: 1,
            pos0: 0,
        },
    )
    .unwrap();
    be.matvec(
        redpyre_hal::ops::MatvecKind::F32,
        w,
        attn.as_ref(),
        out.as_ref(),
        4,
        4,
    )
    .unwrap();
    let got = out.as_f32_slice().unwrap();
    let cpu = CpuBackend::new();
    let ident = [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let cw = cpu.upload_weight(&f32_bytes(&ident)).unwrap();
    let cq = cpu.alloc_f32(4).unwrap();
    let ck = cpu.alloc_f32(4).unwrap();
    let cv = cpu.alloc_f32(4).unwrap();
    let ca = cpu.alloc_f32(4).unwrap();
    let co = cpu.alloc_f32(4).unwrap();
    cq.write_f32(&[0.1, 0.2, 0.3, 0.4]).unwrap();
    ck.write_f32(&[0.2, 0.1, 0.0, 0.3]).unwrap();
    cv.write_f32(&[0.4, 0.3, 0.2, 0.1]).unwrap();
    cpu.attention_gqa(
        cq.as_ref(),
        ck.as_ref(),
        cv.as_ref(),
        ca.as_ref(),
        AttentionGqa {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 4,
            seq_len: 1,
            n_tokens: 1,
            pos0: 0,
        },
    )
    .unwrap();
    cpu.matvec(MatvecKind::F32, cw, ca.as_ref(), co.as_ref(), 4, 4)
        .unwrap();
    assert_vk_matches_cpu(&co.as_f32_slice().unwrap(), &got);
    be.release_weight(w).unwrap();
}

#[test]
fn allocations_return_to_baseline_after_scratch_drop() {
    let Some(be) = vk() else {
        return;
    };
    let baseline = be.live_allocations();
    {
        let _a = be.alloc_f32(16).unwrap();
        let _b = be.alloc_f32(16).unwrap();
        assert!(be.live_allocations() >= baseline + 2);
    }
    assert_eq!(be.live_allocations(), baseline);
}

#[test]
fn attention_accepts_context_past_2048() {
    let Some(be) = vk() else {
        return;
    };
    let q = be.alloc_f32(4).unwrap();
    let k = be.alloc_f32(4).unwrap();
    q.write_f32(&[1.0, 0.0, 0.0, 1.0]).unwrap();
    k.write_f32(&[1.0, 0.0, 0.0, 1.0]).unwrap();
    let err = be.rope(
        q.as_ref(),
        k.as_ref(),
        RopeParams {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 4,
            pos: 0,
            theta: 10000.0,
            n_tokens: 1,
            kind: RopeKind::Neox,
        },
    );
    assert!(err.is_ok());
    let seq = 2050usize;
    let cache = be.alloc_f32(seq * 4).unwrap();
    let mut kv = vec![0.0f32; seq * 4];
    kv[0] = 1.0;
    cache.write_f32(&kv).unwrap();
    let out = be.alloc_f32(4).unwrap();
    be.attention_gqa(
        q.as_ref(),
        cache.as_ref(),
        cache.as_ref(),
        out.as_ref(),
        redpyre_hal::ops::AttentionGqa {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 4,
            seq_len: seq,
            n_tokens: 1,
            pos0: seq - 1,
        },
    )
    .unwrap();
    let got = out.as_f32_slice().unwrap();
    let cpu = CpuBackend::new();
    let cq = cpu.alloc_f32(4).unwrap();
    let cc = cpu.alloc_f32(seq * 4).unwrap();
    let co = cpu.alloc_f32(4).unwrap();
    cq.write_f32(&[1.0, 0.0, 0.0, 1.0]).unwrap();
    cc.write_f32(&kv).unwrap();
    cpu.attention_gqa(
        cq.as_ref(),
        cc.as_ref(),
        cc.as_ref(),
        co.as_ref(),
        AttentionGqa {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 4,
            seq_len: seq,
            n_tokens: 1,
            pos0: seq - 1,
        },
    )
    .unwrap();
    assert_vk_matches_cpu(&co.as_f32_slice().unwrap(), &got);
}

#[test]
fn attention_head_dim_64_matches_cpu() {
    let Some(be) = vk() else {
        return;
    };
    let heads = 2usize;
    let dim = 64usize;
    let seq = 4usize;
    let n = heads * dim;
    let mut qv = vec![0.0f32; n];
    let mut kv = vec![0.0f32; seq * dim];
    let mut vv = vec![0.0f32; seq * dim];
    for (i, slot) in qv.iter_mut().enumerate() {
        *slot = ((i % 11) as f32 - 5.0) * 0.03;
    }
    for (i, (k, v)) in kv.iter_mut().zip(vv.iter_mut()).enumerate() {
        *k = ((i % 7) as f32 - 3.0) * 0.04;
        *v = ((i % 5) as f32 - 2.0) * 0.05;
    }
    let params = AttentionGqa {
        n_heads: heads,
        n_kv_heads: 1,
        head_dim: dim,
        seq_len: seq,
        n_tokens: 1,
        pos0: seq - 1,
    };
    let vq = be.alloc_f32(n).unwrap();
    let vk = be.alloc_f32(seq * dim).unwrap();
    let vvbuf = be.alloc_f32(seq * dim).unwrap();
    let vo = be.alloc_f32(n).unwrap();
    vq.write_f32(&qv).unwrap();
    vk.write_f32(&kv).unwrap();
    vvbuf.write_f32(&vv).unwrap();
    be.attention_gqa(
        vq.as_ref(),
        vk.as_ref(),
        vvbuf.as_ref(),
        vo.as_ref(),
        params,
    )
    .unwrap();

    let cpu = CpuBackend::new();
    let cq = cpu.alloc_f32(n).unwrap();
    let ck = cpu.alloc_f32(seq * dim).unwrap();
    let cv = cpu.alloc_f32(seq * dim).unwrap();
    let co = cpu.alloc_f32(n).unwrap();
    cq.write_f32(&qv).unwrap();
    ck.write_f32(&kv).unwrap();
    cv.write_f32(&vv).unwrap();
    cpu.attention_gqa(cq.as_ref(), ck.as_ref(), cv.as_ref(), co.as_ref(), params)
        .unwrap();
    assert_vk_matches_cpu(&co.as_f32_slice().unwrap(), &vo.as_f32_slice().unwrap());
}

#[test]
fn attention_rejects_head_dim_above_accumulator() {
    let Some(be) = vk() else {
        return;
    };
    let q = be.alloc_f32(544).unwrap();
    let err = be.attention_gqa(
        q.as_ref(),
        q.as_ref(),
        q.as_ref(),
        q.as_ref(),
        AttentionGqa {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 544,
            seq_len: 1,
            n_tokens: 1,
            pos0: 0,
        },
    );
    assert!(err.is_err());
}

#[test]
fn drop_backend_with_unflushed_batch() {
    let Some(be) = vk() else {
        return;
    };
    let x = be.alloc_f32(4).unwrap();
    x.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let y = be.alloc_f32(4).unwrap();
    let w = be.upload_weight(&f32_bytes(&[1.0, 1.0, 1.0, 1.0])).unwrap();
    be.rmsnorm(x.as_ref(), w, y.as_ref(), 1, 4, 1e-6).unwrap();
    be.release_weight(w).unwrap();
    drop(be);

    let Some(be) = vk() else {
        return;
    };
    let x = be.alloc_f32(4).unwrap();
    x.write_f32(&[1.0, 0.5, 0.25, 0.125]).unwrap();
    let y = be.alloc_f32(4).unwrap();
    let w = be.upload_weight(&f32_bytes(&[1.0, 1.0, 1.0, 1.0])).unwrap();
    be.rmsnorm(x.as_ref(), w, y.as_ref(), 1, 4, 1e-6).unwrap();
    drop(be);
    let got = y.as_f32_slice().unwrap();
    let cpu = CpuBackend::new();
    let cw = cpu
        .upload_weight(&f32_bytes(&[1.0, 1.0, 1.0, 1.0]))
        .unwrap();
    let cx = cpu.alloc_f32(4).unwrap();
    let cy = cpu.alloc_f32(4).unwrap();
    cx.write_f32(&[1.0, 0.5, 0.25, 0.125]).unwrap();
    cpu.rmsnorm(cx.as_ref(), cw, cy.as_ref(), 1, 4, 1e-6)
        .unwrap();
    assert_vk_matches_cpu(&cy.as_f32_slice().unwrap(), &got);
    assert_eq!(got.len(), 4);
}

#[test]
fn cooperative_matrix_gate_requires_16x16x16_f16_subgroup32() {
    assert!(cooperative_matrix_config_supported(
        16, 16, 16, "FLOAT16", "FLOAT16", "FLOAT32", "FLOAT32", "SUBGROUP", 32
    ));
    assert!(!cooperative_matrix_config_supported(
        16, 16, 16, "FLOAT16", "FLOAT16", "FLOAT32", "FLOAT32", "SUBGROUP", 8
    ));
    assert!(!cooperative_matrix_config_supported(
        8, 8, 8, "FLOAT16", "FLOAT16", "FLOAT32", "FLOAT32", "SUBGROUP", 32
    ));
    // gfx1151 reports a default subgroup of 64 and a controllable range of 32..64.
    assert!(redpyre_vk::cooperative_pipeline_wave32(64, 32, 64, true));
    assert!(!redpyre_vk::cooperative_pipeline_wave32(64, 64, 64, true));
    assert!(!redpyre_vk::cooperative_pipeline_wave32(64, 32, 64, false));
    assert!(redpyre_vk::cooperative_pipeline_wave32(32, 32, 64, false));
    let Some(vk) = vk() else {
        return;
    };
    let wave = vk.info().wave_size;
    // lavapipe defaults to subgroup size 8 and has no matrix hardware. The
    // helper still records whether this device could host a wave32 pipeline.
    let can_wave32 = redpyre_vk::cooperative_pipeline_wave32(wave, wave, wave, false);
    assert_eq!(can_wave32, wave == 32);
}

#[test]
fn nemochonk_device_ops_match_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let check = |name: &str, a: &[f32], b: &[f32]| {
        let mut max = 0.0f32;
        for (x, y) in a.iter().zip(b.iter()) {
            max = max.max((x - y).abs());
        }
        assert!(
            max < 1e-4,
            "{name} max diff {max} cpu {:?} vk {:?}",
            &a[..a.len().min(4)],
            &b[..b.len().min(4)]
        );
    };

    let xdata: Vec<f32> = (0..8).map(|i| (i as f32 - 3.0) * 0.2).collect();
    let wdata = vec![1.0f32; 8];
    let cx = cpu.alloc_f32(8).unwrap();
    let cw = cpu.alloc_f32(8).unwrap();
    let cy = cpu.alloc_f32(8).unwrap();
    cx.write_f32(&xdata).unwrap();
    cw.write_f32(&wdata).unwrap();
    cpu.rmsnorm_buf(cx.as_ref(), cw.as_ref(), cy.as_ref(), 8, 1e-6)
        .unwrap();
    let vx = vk.alloc_f32(8).unwrap();
    let vw = vk.alloc_f32(8).unwrap();
    let vy = vk.alloc_f32(8).unwrap();
    vx.write_f32(&xdata).unwrap();
    vw.write_f32(&wdata).unwrap();
    vk.rmsnorm_buf(vx.as_ref(), vw.as_ref(), vy.as_ref(), 8, 1e-6)
        .unwrap();
    check(
        "rmsnorm_buf",
        &cy.as_f32_slice().unwrap(),
        &vy.as_f32_slice().unwrap(),
    );

    let streams: Vec<f32> = (0..12).map(|i| i as f32 * 0.1).collect();
    let hw = vec![0.2f32, 0.3, 0.5];
    let cs = cpu.alloc_f32(12).unwrap();
    let chw = cpu.alloc_f32(3).unwrap();
    let co = cpu.alloc_f32(4).unwrap();
    cs.write_f32(&streams).unwrap();
    chw.write_f32(&hw).unwrap();
    cpu.hc_read(cs.as_ref(), chw.as_ref(), co.as_ref(), 4, 3)
        .unwrap();
    let vs = vk.alloc_f32(12).unwrap();
    let vhw = vk.alloc_f32(3).unwrap();
    let vo = vk.alloc_f32(4).unwrap();
    vs.write_f32(&streams).unwrap();
    vhw.write_f32(&hw).unwrap();
    vk.hc_read(vs.as_ref(), vhw.as_ref(), vo.as_ref(), 4, 3)
        .unwrap();
    check(
        "hc_read",
        &co.as_f32_slice().unwrap(),
        &vo.as_f32_slice().unwrap(),
    );

    let mix = vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let wr = vec![0.5f32, 0.4, 0.3];
    let upd = vec![0.1f32, -0.2, 0.3, 0.4];
    let cm = cpu.alloc_f32(9).unwrap();
    let cwr = cpu.alloc_f32(3).unwrap();
    let cu = cpu.alloc_f32(4).unwrap();
    let cp = cpu.alloc_f32(12).unwrap();
    cm.write_f32(&mix).unwrap();
    cwr.write_f32(&wr).unwrap();
    cu.write_f32(&upd).unwrap();
    cpu.hc_write(
        cs.as_ref(),
        cm.as_ref(),
        cwr.as_ref(),
        cu.as_ref(),
        cp.as_ref(),
        4,
        3,
    )
    .unwrap();
    let vm = vk.alloc_f32(9).unwrap();
    let vwr = vk.alloc_f32(3).unwrap();
    let vu = vk.alloc_f32(4).unwrap();
    let vp = vk.alloc_f32(12).unwrap();
    vm.write_f32(&mix).unwrap();
    vwr.write_f32(&wr).unwrap();
    vu.write_f32(&upd).unwrap();
    vk.hc_write(
        vs.as_ref(),
        vm.as_ref(),
        vwr.as_ref(),
        vu.as_ref(),
        vp.as_ref(),
        4,
        3,
    )
    .unwrap();
    check(
        "hc_write",
        &cs.as_f32_slice().unwrap(),
        &vs.as_f32_slice().unwrap(),
    );

    let channels = 4usize;
    let k = 4usize;
    let conv_w: Vec<f32> = (0..channels * k).map(|i| 0.05 * (i as f32 + 1.0)).collect();
    let xin = vec![0.2f32, -0.1, 0.3, 0.4];
    let cst = cpu.alloc_f32((k - 1) * channels).unwrap();
    cst.write_f32(&vec![0.0; (k - 1) * channels]).unwrap();
    let cxin = cpu.alloc_f32(channels).unwrap();
    let ccw = cpu.alloc_f32(channels * k).unwrap();
    let cyo = cpu.alloc_f32(channels).unwrap();
    cxin.write_f32(&xin).unwrap();
    ccw.write_f32(&conv_w).unwrap();
    cpu.causal_conv_silu(
        cst.as_ref(),
        cxin.as_ref(),
        ccw.as_ref(),
        cyo.as_ref(),
        channels,
        k,
    )
    .unwrap();
    let vst = vk.alloc_f32((k - 1) * channels).unwrap();
    vst.write_f32(&vec![0.0; (k - 1) * channels]).unwrap();
    let vxin = vk.alloc_f32(channels).unwrap();
    let vcw = vk.alloc_f32(channels * k).unwrap();
    let vyo = vk.alloc_f32(channels).unwrap();
    vxin.write_f32(&xin).unwrap();
    vcw.write_f32(&conv_w).unwrap();
    vk.causal_conv_silu(
        vst.as_ref(),
        vxin.as_ref(),
        vcw.as_ref(),
        vyo.as_ref(),
        channels,
        k,
    )
    .unwrap();
    check(
        "causal_conv",
        &cyo.as_f32_slice().unwrap(),
        &vyo.as_f32_slice().unwrap(),
    );
    check(
        "causal_state",
        &cst.as_f32_slice().unwrap(),
        &vst.as_f32_slice().unwrap(),
    );

    let heads = 1usize;
    let dim = 128usize;
    let vdim = 4usize;
    let steps = 3usize;
    let qv: Vec<f32> = (0..heads * dim)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.01)
        .collect();
    let kv: Vec<f32> = (0..steps * heads * dim)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.01)
        .collect();
    let vv: Vec<f32> = (0..steps * heads * vdim)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.02)
        .collect();
    let decay = vec![-0.2f32];
    let beta = vec![0.3f32, 0.4, 0.5];
    let run_gdp = |be: &dyn redpyre_hal::ops::ComputeBackend| {
        let st = be.alloc_f32(heads * dim * dim).unwrap();
        st.write_f32(&vec![0.0; heads * dim * dim]).unwrap();
        let q = be.alloc_f32(qv.len()).unwrap();
        let k = be.alloc_f32(kv.len()).unwrap();
        let v = be.alloc_f32(vv.len()).unwrap();
        let dcy = be.alloc_f32(1).unwrap();
        let bt = be.alloc_f32(3).unwrap();
        let out = be.alloc_f32(heads * dim).unwrap();
        q.write_f32(&qv).unwrap();
        k.write_f32(&kv).unwrap();
        v.write_f32(&vv).unwrap();
        dcy.write_f32(&decay).unwrap();
        bt.write_f32(&beta).unwrap();
        be.gdp_recurrent(
            st.as_ref(),
            q.as_ref(),
            k.as_ref(),
            v.as_ref(),
            dcy.as_ref(),
            bt.as_ref(),
            out.as_ref(),
            heads,
            dim,
            vdim,
            steps,
        )
        .unwrap();
        out.as_f32_slice().unwrap()
    };
    check("gdp", &run_gdp(&cpu), &run_gdp(&vk));

    let logits = vec![0.2f32, -0.4, 0.8, 0.1];
    let bias = vec![0.0f32, 0.1, -0.05, 0.02];
    let cl = cpu.alloc_f32(4).unwrap();
    let cb = cpu.alloc_f32(4).unwrap();
    let cid = cpu.alloc_f32(2).unwrap();
    let cew = cpu.alloc_f32(2).unwrap();
    cl.write_f32(&logits).unwrap();
    cb.write_f32(&bias).unwrap();
    cpu.moe_route(
        cl.as_ref(),
        cb.as_ref(),
        cid.as_ref(),
        cew.as_ref(),
        4,
        2,
        false,
        true,
        1.0,
    )
    .unwrap();
    let vl = vk.alloc_f32(4).unwrap();
    let vb = vk.alloc_f32(4).unwrap();
    let vid = vk.alloc_f32(2).unwrap();
    let vew = vk.alloc_f32(2).unwrap();
    vl.write_f32(&logits).unwrap();
    vb.write_f32(&bias).unwrap();
    vk.moe_route(
        vl.as_ref(),
        vb.as_ref(),
        vid.as_ref(),
        vew.as_ref(),
        4,
        2,
        false,
        true,
        1.0,
    )
    .unwrap();
    check(
        "moe_ids",
        &cid.as_f32_slice().unwrap(),
        &vid.as_f32_slice().unwrap(),
    );
    check(
        "moe_w",
        &cew.as_f32_slice().unwrap(),
        &vew.as_f32_slice().unwrap(),
    );

    let packed: Vec<f32> = (0..8).map(|i| (i as f32 - 3.0) * 0.15).collect();
    let gate: Vec<f32> = (0..8).map(|i| (i as f32 - 2.0) * 0.2).collect();
    let nw = vec![1.0f32; 8];
    let cpck = cpu.alloc_f32(8).unwrap();
    let cg = cpu.alloc_f32(8).unwrap();
    let cnw = cpu.alloc_f32(8).unwrap();
    let cgo = cpu.alloc_f32(8).unwrap();
    cpck.write_f32(&packed).unwrap();
    cg.write_f32(&gate).unwrap();
    cnw.write_f32(&nw).unwrap();
    cpu.gated_rmsnorm(
        cpck.as_ref(),
        cg.as_ref(),
        cnw.as_ref(),
        cgo.as_ref(),
        2,
        4,
        1e-6,
    )
    .unwrap();
    let vpck = vk.alloc_f32(8).unwrap();
    let vg = vk.alloc_f32(8).unwrap();
    let vnw = vk.alloc_f32(8).unwrap();
    let vgo = vk.alloc_f32(8).unwrap();
    vpck.write_f32(&packed).unwrap();
    vg.write_f32(&gate).unwrap();
    vnw.write_f32(&nw).unwrap();
    vk.gated_rmsnorm(
        vpck.as_ref(),
        vg.as_ref(),
        vnw.as_ref(),
        vgo.as_ref(),
        2,
        4,
        1e-6,
    )
    .unwrap();
    check(
        "gated_rmsnorm",
        &cgo.as_f32_slice().unwrap(),
        &vgo.as_f32_slice().unwrap(),
    );

    let heads = 2usize;
    let dim = 32usize;
    let seq = 3usize;
    let q: Vec<f32> = (0..heads * dim)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.05)
        .collect();
    let kk: Vec<f32> = (0..seq * dim)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.04)
        .collect();
    let vv: Vec<f32> = (0..seq * dim)
        .map(|i| ((i % 4) as f32 - 1.5) * 0.06)
        .collect();
    let idx = vec![0.0f32, 2.0, 1.0];
    let cq = cpu.alloc_f32(q.len()).unwrap();
    let ck = cpu.alloc_f32(kk.len()).unwrap();
    let cv = cpu.alloc_f32(vv.len()).unwrap();
    let ci = cpu.alloc_f32(3).unwrap();
    let co = cpu.alloc_f32(heads * dim).unwrap();
    cq.write_f32(&q).unwrap();
    ck.write_f32(&kk).unwrap();
    cv.write_f32(&vv).unwrap();
    ci.write_f32(&idx).unwrap();
    cpu.sparse_mqa(
        cq.as_ref(),
        ck.as_ref(),
        cv.as_ref(),
        ci.as_ref(),
        co.as_ref(),
        heads,
        dim,
        3,
    )
    .unwrap();
    let vq = vk.alloc_f32(q.len()).unwrap();
    let vkbuf = vk.alloc_f32(kk.len()).unwrap();
    let vvbuf = vk.alloc_f32(vv.len()).unwrap();
    let vi = vk.alloc_f32(3).unwrap();
    let vo2 = vk.alloc_f32(heads * dim).unwrap();
    vq.write_f32(&q).unwrap();
    vkbuf.write_f32(&kk).unwrap();
    vvbuf.write_f32(&vv).unwrap();
    vi.write_f32(&idx).unwrap();
    vk.sparse_mqa(
        vq.as_ref(),
        vkbuf.as_ref(),
        vvbuf.as_ref(),
        vi.as_ref(),
        vo2.as_ref(),
        heads,
        dim,
        3,
    )
    .unwrap();
    check(
        "sparse_mqa",
        &co.as_f32_slice().unwrap(),
        &vo2.as_f32_slice().unwrap(),
    );

    let mut alpha = vec![0.2f32, -0.3];
    let dt = vec![0.1f32, 0.05];
    let aa = vec![-0.5f32, -0.4];
    let ca = cpu.alloc_f32(2).unwrap();
    let cdt = cpu.alloc_f32(2).unwrap();
    let caa = cpu.alloc_f32(2).unwrap();
    ca.write_f32(&alpha).unwrap();
    cdt.write_f32(&dt).unwrap();
    caa.write_f32(&aa).unwrap();
    cpu.softplus_decay(ca.as_ref(), cdt.as_ref(), caa.as_ref(), 2, 0.0)
        .unwrap();
    let va = vk.alloc_f32(2).unwrap();
    let vdt = vk.alloc_f32(2).unwrap();
    let vaa = vk.alloc_f32(2).unwrap();
    va.write_f32(&alpha).unwrap();
    vdt.write_f32(&dt).unwrap();
    vaa.write_f32(&aa).unwrap();
    vk.softplus_decay(va.as_ref(), vdt.as_ref(), vaa.as_ref(), 2, 0.0)
        .unwrap();
    check(
        "softplus",
        &ca.as_f32_slice().unwrap(),
        &va.as_f32_slice().unwrap(),
    );
    let _ = &mut alpha;
}

#[test]
fn nemochonk_new_ops_match_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();

    let dim = 32usize;
    let vocab = 4usize;
    let mut table = Vec::new();
    for t in 0..vocab {
        for d in 0..dim {
            table.push(((t * 3 + d) as f32 - 8.0) * 0.05);
        }
    }
    let packed = redpyre_formats::quant::quantize_q8_0(&table).unwrap();
    let ct = cpu.upload_weight(&packed).unwrap();
    let vt = vk.upload_weight(&packed).unwrap();
    let cout = cpu.alloc_f32(dim).unwrap();
    let vout = vk.alloc_f32(dim).unwrap();
    cpu.embed(MatvecKind::Q8_0, ct, 2, cout.as_ref(), dim, vocab)
        .unwrap();
    vk.embed(MatvecKind::Q8_0, vt, 2, vout.as_ref(), dim, vocab)
        .unwrap();
    assert_vk_matches_cpu(&cout.as_f32_slice().unwrap(), &vout.as_f32_slice().unwrap());

    let ids = [0.0f32, 3.0, 1.0];
    let cids = cpu.alloc_f32(3).unwrap();
    let vids = vk.alloc_f32(3).unwrap();
    cids.write_f32(&ids).unwrap();
    vids.write_f32(&ids).unwrap();
    let crows = cpu.alloc_f32(3 * dim).unwrap();
    let vrows = vk.alloc_f32(3 * dim).unwrap();
    cpu.embed_rows(
        MatvecKind::Q8_0,
        ct,
        cids.as_ref(),
        crows.as_ref(),
        3,
        dim,
        vocab,
    )
    .unwrap();
    vk.embed_rows(
        MatvecKind::Q8_0,
        vt,
        vids.as_ref(),
        vrows.as_ref(),
        3,
        dim,
        vocab,
    )
    .unwrap();
    assert_vk_matches_cpu(
        &crows.as_f32_slice().unwrap(),
        &vrows.as_f32_slice().unwrap(),
    );

    let rows = 4usize;
    let cols = 32usize;
    let experts = 3usize;
    let mut vals = Vec::new();
    for i in 0..(experts * rows * cols) {
        vals.push(((i % 11) as f32 - 5.0) * 0.04);
    }
    let packed_w = redpyre_formats::quantize_mxfp4(&vals).unwrap();
    let stride = packed_w.len() / experts;
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) - 10.0) * 0.03).collect();
    let idv = [2.0f32];
    let cw = cpu.upload_weight(&packed_w).unwrap();
    let vw = vk.upload_weight(&packed_w).unwrap();
    let cx = cpu.alloc_f32(cols).unwrap();
    let vx = vk.alloc_f32(cols).unwrap();
    cx.write_f32(&x).unwrap();
    vx.write_f32(&x).unwrap();
    let cid = cpu.alloc_f32(1).unwrap();
    let vid = vk.alloc_f32(1).unwrap();
    cid.write_f32(&idv).unwrap();
    vid.write_f32(&idv).unwrap();
    let cy = cpu.alloc_f32(rows).unwrap();
    let vy = vk.alloc_f32(rows).unwrap();
    cpu.matvec_id(
        MatvecKind::Mxfp4,
        cw,
        cid.as_ref(),
        0,
        stride,
        cx.as_ref(),
        cy.as_ref(),
        rows,
        cols,
    )
    .unwrap();
    vk.matvec_id(
        MatvecKind::Mxfp4,
        vw,
        vid.as_ref(),
        0,
        stride,
        vx.as_ref(),
        vy.as_ref(),
        rows,
        cols,
    )
    .unwrap();
    assert_vk_matches_cpu(&cy.as_f32_slice().unwrap(), &vy.as_f32_slice().unwrap());

    let src: Vec<f32> = (0..12).map(|i| i as f32 * 0.25).collect();
    let cs = cpu.alloc_f32(12).unwrap();
    let vs = vk.alloc_f32(12).unwrap();
    cs.write_f32(&src).unwrap();
    vs.write_f32(&src).unwrap();
    let cd = cpu.alloc_f32(8).unwrap();
    let vd = vk.alloc_f32(8).unwrap();
    cd.write_f32(&[0.0; 8]).unwrap();
    vd.write_f32(&[0.0; 8]).unwrap();
    cpu.pack_heads(cs.as_ref(), cd.as_ref(), 2, 6, 4).unwrap();
    vk.pack_heads(vs.as_ref(), vd.as_ref(), 2, 6, 4).unwrap();
    assert_vk_matches_cpu(&cd.as_f32_slice().unwrap(), &vd.as_f32_slice().unwrap());

    let a = vec![1.0f32, 2.0, 3.0, 4.0];
    let b = vec![0.5f32, -1.0, 2.0, 0.25];
    let w = vec![0.2f32, 0.7];
    let ca = cpu.alloc_f32(4).unwrap();
    let cb = cpu.alloc_f32(4).unwrap();
    let cwgt = cpu.alloc_f32(2).unwrap();
    let co = cpu.alloc_f32(4).unwrap();
    ca.write_f32(&a).unwrap();
    cb.write_f32(&b).unwrap();
    cwgt.write_f32(&w).unwrap();
    cpu.add_scaled_slot(ca.as_ref(), cb.as_ref(), cwgt.as_ref(), 1, co.as_ref(), 4)
        .unwrap();
    let va = vk.alloc_f32(4).unwrap();
    let vb = vk.alloc_f32(4).unwrap();
    let vwgt = vk.alloc_f32(2).unwrap();
    let vo = vk.alloc_f32(4).unwrap();
    va.write_f32(&a).unwrap();
    vb.write_f32(&b).unwrap();
    vwgt.write_f32(&w).unwrap();
    vk.add_scaled_slot(va.as_ref(), vb.as_ref(), vwgt.as_ref(), 1, vo.as_ref(), 4)
        .unwrap();
    assert_vk_matches_cpu(&co.as_f32_slice().unwrap(), &vo.as_f32_slice().unwrap());

    let cz = cpu.alloc_f32(4).unwrap();
    let vz = vk.alloc_f32(4).unwrap();
    cz.write_f32(&[9.0, 8.0, 7.0, 6.0]).unwrap();
    vz.write_f32(&[9.0, 8.0, 7.0, 6.0]).unwrap();
    cpu.fill_zero(cz.as_ref(), 4).unwrap();
    vk.fill_zero(vz.as_ref(), 4).unwrap();
    assert_eq!(cz.as_f32_slice().unwrap(), vec![0.0; 4]);
    assert_eq!(vz.as_f32_slice().unwrap(), vec![0.0; 4]);

    cpu.release_weight(ct).unwrap();
    vk.release_weight(vt).unwrap();
    cpu.release_weight(cw).unwrap();
    vk.release_weight(vw).unwrap();
}

#[test]
fn embed_rows_rejects_out_of_range_token() {
    let Some(vk) = vk() else {
        return;
    };
    let dim = 32usize;
    let vocab = 2usize;
    let table: Vec<f32> = (0..vocab * dim).map(|i| i as f32 * 0.01).collect();
    let packed = redpyre_formats::quant::quantize_q8_0(&table).unwrap();
    let w = vk.upload_weight(&packed).unwrap();
    let ids = vk.alloc_f32(1).unwrap();
    ids.write_f32(&[9.0]).unwrap();
    let out = vk.alloc_f32(dim).unwrap();
    vk.embed_rows(
        MatvecKind::Q8_0,
        w,
        ids.as_ref(),
        out.as_ref(),
        1,
        dim,
        vocab,
    )
    .unwrap();
    let got = out.as_f32_slice().unwrap();
    assert!(
        got.iter().all(|v| *v == 0.0),
        "out-of-range embed_rows must not read past the table, got {got:?}"
    );
    vk.release_weight(w).unwrap();
}

#[test]
fn recycled_descriptor_sets_survive_buffer_drop() {
    let Some(be) = vk() else {
        return;
    };
    let wdata = vec![1.0f32; 8];
    let w = be.upload_weight(&f32_bytes(&wdata)).unwrap();
    {
        let x = be.alloc_f32(4).unwrap();
        x.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = be.alloc_f32(4).unwrap();
        be.rmsnorm(x.as_ref(), w, y.as_ref(), 1, 4, 1e-6).unwrap();
        let _ = y.as_f32_slice().unwrap();
    }
    let x = be.alloc_f32(4).unwrap();
    x.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let y = be.alloc_f32(4).unwrap();
    be.rmsnorm(x.as_ref(), w, y.as_ref(), 1, 4, 1e-6).unwrap();
    let got = y.as_f32_slice().unwrap();
    assert!(got.iter().any(|v| v.abs() > 1e-6));
    be.release_weight(w).unwrap();
}

#[test]
fn buffer_can_outlive_backend_without_use_after_free() {
    let Some(be) = vk() else {
        return;
    };
    let buf = be.alloc_f32(4).unwrap();
    buf.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    drop(be);
    let got = buf.as_f32_slice().unwrap();
    assert_eq!(got, vec![1.0, 2.0, 3.0, 4.0]);
    drop(buf);
}

#[test]
fn dropping_a_buffer_counts_the_recorded_flush() {
    let Some(vk) = vk() else {
        return;
    };
    let x = vk.alloc_f32(4).unwrap();
    let y = vk.alloc_f32(4).unwrap();
    x.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    vk.reset_host_sync_count();
    vk.copy(x.as_ref(), y.as_ref(), 4).unwrap();
    assert_eq!(vk.host_sync_count(), 0);
    drop(y);
    assert!(
        vk.host_sync_count() >= 1,
        "dropping a buffer during a recorded batch must count the flush"
    );
}

#[test]
fn long_dispatch_chain_does_not_exhaust_descriptor_pool() {
    let Some(vk) = vk() else {
        return;
    };
    let x = vk.alloc_f32(4).unwrap();
    let y = vk.alloc_f32(4).unwrap();
    x.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    // More dispatches than the old 32768-set pool, with no host read until the end.
    for _ in 0..40000 {
        vk.copy(x.as_ref(), y.as_ref(), 4).unwrap();
    }
    let got = y.as_f32_slice().unwrap();
    assert_eq!(got, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn scatter_add_rows_accumulates_duplicate_destinations() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let src_v = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let idx_v = vec![0.0f32, 0.0, 1.0];
    let scale_v = vec![1.0f32, 0.5, 2.0];
    let count_v = vec![3.0f32];
    let run = |be: &dyn ComputeBackend| {
        let dst = be.alloc_f32(4).unwrap();
        let src = be.alloc_f32(6).unwrap();
        let idx = be.alloc_f32(3).unwrap();
        let scale = be.alloc_f32(3).unwrap();
        let count = be.alloc_f32(1).unwrap();
        dst.write_f32(&[0.0, 0.0, 0.0, 0.0]).unwrap();
        src.write_f32(&src_v).unwrap();
        idx.write_f32(&idx_v).unwrap();
        scale.write_f32(&scale_v).unwrap();
        count.write_f32(&count_v).unwrap();
        be.scatter_add_rows(
            dst.as_ref(),
            src.as_ref(),
            idx.as_ref(),
            scale.as_ref(),
            count.as_ref(),
            3,
            2,
        )
        .unwrap();
        dst.as_f32_slice().unwrap()
    };
    let cpu_out = run(&cpu);
    let vk_out = run(&vk);
    assert_vk_matches_cpu(&cpu_out, &vk_out);
    // row 0 gets src0 + 0.5*src1 = [1,2] + [1.5, 2] = [2.5, 4]
    assert!((vk_out[0] - 2.5).abs() < 1e-5);
    assert!((vk_out[1] - 4.0).abs() < 1e-5);
}

#[test]
fn moe_route_parallel_matches_cpu_with_ties() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let n = 64usize;
    let used = 4usize;
    let mut logits = vec![0.0f32; n];
    for (i, v) in logits.iter_mut().enumerate() {
        *v = ((i * 17) % 11) as f32 * 0.1;
    }
    logits[3] = 2.0;
    logits[9] = 2.0;
    let bias = vec![0.0f32; n];
    let run = |be: &dyn ComputeBackend| {
        let lg = be.alloc_f32(n).unwrap();
        let b = be.alloc_f32(n).unwrap();
        let ids = be.alloc_f32(used).unwrap();
        let w = be.alloc_f32(used).unwrap();
        lg.write_f32(&logits).unwrap();
        b.write_f32(&bias).unwrap();
        be.moe_route(
            lg.as_ref(),
            b.as_ref(),
            ids.as_ref(),
            w.as_ref(),
            n,
            used,
            false,
            true,
            1.5,
        )
        .unwrap();
        (ids.as_f32_slice().unwrap(), w.as_f32_slice().unwrap())
    };
    let (cid, cw) = run(&cpu);
    let (vid, vw) = run(&vk);
    assert_eq!(cid, vid);
    assert_vk_matches_cpu(&cw, &vw);
    assert_eq!(vid[0], 3.0, "tie must keep the lower expert index");
}

#[test]
fn packed_moe_and_mqa_prefill_match_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let ids_v = [0.0, 1.0, 1.0, 0.0, 2.0, 1.0];
    let w_v = [0.5, 0.25, 0.75, 0.4, 0.6, 0.1];
    let run_pack = |be: &dyn ComputeBackend| {
        let ids = be.alloc_f32(6).unwrap();
        let w = be.alloc_f32(6).unwrap();
        let tok = be.alloc_f32(6).unwrap();
        let scale = be.alloc_f32(6).unwrap();
        let expert = be.alloc_f32(6).unwrap();
        let slot = be.alloc_f32(6).unwrap();
        ids.write_f32(&ids_v).unwrap();
        w.write_f32(&w_v).unwrap();
        be.moe_pack_all(
            ids.as_ref(),
            w.as_ref(),
            tok.as_ref(),
            scale.as_ref(),
            expert.as_ref(),
            slot.as_ref(),
            3,
            2,
            3,
        )
        .unwrap();
        (
            tok.as_f32_slice().unwrap(),
            expert.as_f32_slice().unwrap(),
            slot.as_f32_slice().unwrap(),
            scale.as_f32_slice().unwrap(),
        )
    };
    let (ct, ce, cs, cw) = run_pack(&cpu);
    let (vt, ve, vs, vw) = run_pack(&vk);
    assert_eq!(ct, vt);
    assert_eq!(ce, ve);
    assert_eq!(cs, vs);
    assert_vk_matches_cpu(&cw, &vw);

    let weights = [
        1.0f32, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 3.0,
    ];
    let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let expert = [0.0f32, 1.0, 2.0];
    let run_gemm = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&f32_bytes(&weights)).unwrap();
        let xb = be.alloc_f32(6).unwrap();
        let yb = be.alloc_f32(6).unwrap();
        let eb = be.alloc_f32(3).unwrap();
        xb.write_f32(&x).unwrap();
        eb.write_f32(&expert).unwrap();
        be.gemm_grouped(
            MatvecKind::F32,
            wh,
            eb.as_ref(),
            16,
            xb.as_ref(),
            yb.as_ref(),
            3,
            2,
            2,
        )
        .unwrap();
        yb.as_f32_slice().unwrap()
    };
    assert_vk_matches_cpu(&run_gemm(&cpu), &run_gemm(&vk));

    let down = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let slot = [1.0f32, 0.0, 2.0, 1.0];
    let scale = [0.5f32, 0.25, 0.75, 0.1];
    let run_combine = |be: &dyn ComputeBackend| {
        let db = be.alloc_f32(6).unwrap();
        let sb = be.alloc_f32(4).unwrap();
        let wb = be.alloc_f32(4).unwrap();
        let ob = be.alloc_f32(4).unwrap();
        db.write_f32(&down).unwrap();
        sb.write_f32(&slot).unwrap();
        wb.write_f32(&scale).unwrap();
        be.moe_combine(db.as_ref(), sb.as_ref(), wb.as_ref(), ob.as_ref(), 2, 2, 2)
            .unwrap();
        ob.as_f32_slice().unwrap()
    };
    assert_vk_matches_cpu(&run_combine(&cpu), &run_combine(&vk));

    let n = 6usize;
    let heads = 2usize;
    let dim = 4usize;
    let idx_heads = 2usize;
    let idx_dim = 4usize;
    let top_k = 2usize;
    let q: Vec<f32> = (0..n * heads * dim).map(|i| (i as f32) * 0.01).collect();
    let k: Vec<f32> = (0..n * dim).map(|i| (i as f32) * 0.02).collect();
    let v: Vec<f32> = (0..n * dim).map(|i| (i as f32) * 0.03).collect();
    let iq: Vec<f32> = (0..n * idx_heads * idx_dim)
        .map(|i| (i as f32) * 0.015)
        .collect();
    let ik = k.clone();
    let iw: Vec<f32> = (0..n * idx_heads)
        .map(|i| 0.2 + (i as f32) * 0.01)
        .collect();
    let scale = 1.0 / ((idx_dim * idx_heads) as f32).sqrt();
    let cpu_out = {
        let mut out = vec![0.0f32; n * heads * dim];
        for tok in 0..n {
            let n_kv = tok + 1;
            let mut indices = vec![0.0f32; top_k];
            let ksel = if n_kv <= top_k {
                for (s, slot) in indices.iter_mut().enumerate().take(n_kv) {
                    *slot = s as f32;
                }
                n_kv
            } else {
                let iqb = cpu.alloc_f32(idx_heads * idx_dim).unwrap();
                let ikb = cpu.alloc_f32(n * idx_dim).unwrap();
                let wb = cpu.alloc_f32(idx_heads).unwrap();
                let sb = cpu.alloc_f32(n_kv).unwrap();
                iqb.write_f32(&iq[tok * idx_heads * idx_dim..(tok + 1) * idx_heads * idx_dim])
                    .unwrap();
                ikb.write_f32(&ik).unwrap();
                wb.write_f32(&iw[tok * idx_heads..(tok + 1) * idx_heads])
                    .unwrap();
                cpu.indexer_scores(
                    iqb.as_ref(),
                    ikb.as_ref(),
                    wb.as_ref(),
                    sb.as_ref(),
                    idx_heads,
                    idx_dim,
                    n_kv,
                    scale,
                )
                .unwrap();
                let ib = cpu.alloc_f32(top_k).unwrap();
                cpu.topk_indices(sb.as_ref(), ib.as_ref(), n_kv, top_k)
                    .unwrap();
                indices = ib.as_f32_slice().unwrap();
                top_k
            };
            let qb = cpu.alloc_f32(heads * dim).unwrap();
            let kb = cpu.alloc_f32(n * dim).unwrap();
            let vb = cpu.alloc_f32(n * dim).unwrap();
            let ib = cpu.alloc_f32(top_k).unwrap();
            let ob = cpu.alloc_f32(heads * dim).unwrap();
            qb.write_f32(&q[tok * heads * dim..(tok + 1) * heads * dim])
                .unwrap();
            kb.write_f32(&k).unwrap();
            vb.write_f32(&v).unwrap();
            ib.write_f32(&indices).unwrap();
            cpu.sparse_mqa(
                qb.as_ref(),
                kb.as_ref(),
                vb.as_ref(),
                ib.as_ref(),
                ob.as_ref(),
                heads,
                dim,
                ksel,
            )
            .unwrap();
            out[tok * heads * dim..(tok + 1) * heads * dim]
                .copy_from_slice(&ob.as_f32_slice().unwrap());
        }
        out
    };
    let qb = vk.alloc_f32(q.len()).unwrap();
    let kb = vk.alloc_f32(k.len()).unwrap();
    let vb = vk.alloc_f32(v.len()).unwrap();
    let iqb = vk.alloc_f32(iq.len()).unwrap();
    let ikb = vk.alloc_f32(ik.len()).unwrap();
    let wb = vk.alloc_f32(iw.len()).unwrap();
    let ob = vk.alloc_f32(n * heads * dim).unwrap();
    qb.write_f32(&q).unwrap();
    kb.write_f32(&k).unwrap();
    vb.write_f32(&v).unwrap();
    iqb.write_f32(&iq).unwrap();
    ikb.write_f32(&ik).unwrap();
    wb.write_f32(&iw).unwrap();
    assert!(vk
        .mqa_prefill(
            qb.as_ref(),
            kb.as_ref(),
            vb.as_ref(),
            iqb.as_ref(),
            ikb.as_ref(),
            wb.as_ref(),
            ob.as_ref(),
            n,
            0,
            heads,
            dim,
            idx_heads,
            idx_dim,
            top_k,
            scale
        )
        .unwrap());
    assert_vk_matches_cpu(&cpu_out, &ob.as_f32_slice().unwrap());
}

#[test]
fn topk_sort_matches_cpu_with_ties() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let seq = 2100usize;
    let k = 2048usize;
    let mut scores = vec![0.0f32; seq];
    for (i, s) in scores.iter_mut().enumerate() {
        *s = ((i * 17) % 11) as f32;
    }
    let run = |be: &dyn ComputeBackend| {
        let sb = be.alloc_f32(seq).unwrap();
        let ib = be.alloc_f32(k).unwrap();
        sb.write_f32(&scores).unwrap();
        be.topk_indices(sb.as_ref(), ib.as_ref(), seq, k).unwrap();
        ib.as_f32_slice().unwrap()
    };
    assert_eq!(run(&cpu), run(&vk));
    if !vk.topk_sort_enabled() {
        panic!("topk sort pipeline was not created, so this test did not exercise the sort path");
    }
}

#[test]
fn grouped_q8_and_mxfp4_gemm_match_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let rows = 4usize;
    let cols = 32usize;
    let experts = 3usize;
    let n = 5usize;
    let mut vals = Vec::new();
    for i in 0..(experts * rows * cols) {
        vals.push(((i % 13) as f32 - 6.0) * 0.05);
    }
    let x: Vec<f32> = (0..n * cols)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.07)
        .collect();
    let expert = [0.0f32, 2.0, 2.0, 1.0, 0.0];

    let q8 = redpyre_formats::quant::quantize_q8_0(&vals).unwrap();
    let q8_stride = q8.len() / experts;
    let run_q8 = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&q8).unwrap();
        let xb = be.alloc_f32(x.len()).unwrap();
        let yb = be.alloc_f32(n * rows).unwrap();
        let eb = be.alloc_f32(n).unwrap();
        xb.write_f32(&x).unwrap();
        eb.write_f32(&expert).unwrap();
        be.gemm_grouped(
            MatvecKind::Q8_0,
            wh,
            eb.as_ref(),
            q8_stride,
            xb.as_ref(),
            yb.as_ref(),
            n,
            rows,
            cols,
        )
        .unwrap();
        yb.as_f32_slice().unwrap()
    };
    assert_vk_matches_cpu(&run_q8(&cpu), &run_q8(&vk));

    let mx = redpyre_formats::quantize_mxfp4(&vals).unwrap();
    let mx_stride = mx.len() / experts;
    let run_mx = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&mx).unwrap();
        let xb = be.alloc_f32(x.len()).unwrap();
        let yb = be.alloc_f32(n * rows).unwrap();
        let eb = be.alloc_f32(n).unwrap();
        xb.write_f32(&x).unwrap();
        eb.write_f32(&expert).unwrap();
        be.gemm_grouped(
            MatvecKind::Mxfp4,
            wh,
            eb.as_ref(),
            mx_stride,
            xb.as_ref(),
            yb.as_ref(),
            n,
            rows,
            cols,
        )
        .unwrap();
        yb.as_f32_slice().unwrap()
    };
    assert_vk_matches_cpu(&run_mx(&cpu), &run_mx(&vk));
}

#[test]
fn bf16_gemm_and_matvec_match_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let rows = 8usize;
    let cols = 32usize;
    let n = 3usize;
    let mut packed = Vec::new();
    let mut f32s = Vec::new();
    for i in 0..(rows * cols) {
        let v = ((i % 11) as f32 - 5.0) * 0.125;
        f32s.push(v);
        let bits = v.to_bits();
        let bf = (bits >> 16) as u16;
        packed.extend_from_slice(&bf.to_le_bytes());
    }
    let x: Vec<f32> = (0..n * cols)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.2)
        .collect();
    let run = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&packed).unwrap();
        let xb = be.alloc_f32(cols).unwrap();
        let yb = be.alloc_f32(rows).unwrap();
        xb.write_f32(&x[..cols]).unwrap();
        be.matvec(MatvecKind::Bf16, wh, xb.as_ref(), yb.as_ref(), rows, cols)
            .unwrap();
        let mv = yb.as_f32_slice().unwrap();
        let xg = be.alloc_f32(x.len()).unwrap();
        let yg = be.alloc_f32(n * rows).unwrap();
        xg.write_f32(&x).unwrap();
        be.gemm(
            MatvecKind::Bf16,
            wh,
            xg.as_ref(),
            yg.as_ref(),
            n,
            rows,
            cols,
        )
        .unwrap();
        (mv, yg.as_f32_slice().unwrap())
    };
    let (cm, cg) = run(&cpu);
    let (vm, vg) = run(&vk);
    assert_vk_matches_cpu(&cm, &vm);
    assert_vk_matches_cpu(&cg, &vg);
    let _ = f32s;
}

fn mqa_once(vk: &VulkanBackend, n: usize) -> Vec<f32> {
    let heads = 2usize;
    let dim = 4usize;
    let idx_heads = 2usize;
    let idx_dim = 4usize;
    let top_k = 2usize;
    let q: Vec<f32> = (0..n * heads * dim).map(|i| (i as f32) * 0.01).collect();
    let k: Vec<f32> = (0..n * dim).map(|i| (i as f32) * 0.02).collect();
    let v: Vec<f32> = (0..n * dim).map(|i| (i as f32) * 0.03).collect();
    let iq: Vec<f32> = (0..n * idx_heads * idx_dim)
        .map(|i| (i as f32) * 0.015)
        .collect();
    let ik = k.clone();
    let iw: Vec<f32> = (0..n * idx_heads)
        .map(|i| 0.2 + (i as f32) * 0.01)
        .collect();
    let scale = 1.0 / ((idx_dim * idx_heads) as f32).sqrt();
    let qb = vk.alloc_f32(q.len()).unwrap();
    let kb = vk.alloc_f32(k.len()).unwrap();
    let vb = vk.alloc_f32(v.len()).unwrap();
    let iqb = vk.alloc_f32(iq.len()).unwrap();
    let ikb = vk.alloc_f32(ik.len()).unwrap();
    let wb = vk.alloc_f32(iw.len()).unwrap();
    let ob = vk.alloc_f32(n * heads * dim).unwrap();
    qb.write_f32(&q).unwrap();
    kb.write_f32(&k).unwrap();
    vb.write_f32(&v).unwrap();
    iqb.write_f32(&iq).unwrap();
    ikb.write_f32(&ik).unwrap();
    wb.write_f32(&iw).unwrap();
    assert!(vk
        .mqa_prefill(
            qb.as_ref(),
            kb.as_ref(),
            vb.as_ref(),
            iqb.as_ref(),
            ikb.as_ref(),
            wb.as_ref(),
            ob.as_ref(),
            n,
            0,
            heads,
            dim,
            idx_heads,
            idx_dim,
            top_k,
            scale
        )
        .unwrap());
    ob.as_f32_slice().unwrap()
}

#[test]
fn growing_mqa_scratch_twice_does_not_deadlock() {
    let Some(vk) = vk() else {
        return;
    };
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        // Each longer prefill replaces mqa_scores and mqa_indices. Dropping those
        // retired buffers must not re-enter the record mutex held by flush.
        let first = mqa_once(&vk, 2);
        let second = mqa_once(&vk, 8);
        let third = mqa_once(&vk, 16);
        let _ = tx.send((first, second, third));
    });
    let (first, second, third) = rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("growing MQA scratch twice deadlocked before the readback");
    assert!(first.iter().any(|v| v.abs() > 1e-6));
    assert!(second.iter().any(|v| v.abs() > 1e-6));
    assert!(third.iter().any(|v| v.abs() > 1e-6));
}

#[test]
fn sparse_mqa_top_k_2048_matches_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let heads = 2usize;
    let dim = 8usize;
    let k = 2048usize;
    let q: Vec<f32> = (0..heads * dim)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
        .collect();
    let kc: Vec<f32> = (0..k * dim)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.03)
        .collect();
    let vc: Vec<f32> = (0..k * dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
        .collect();
    let idx: Vec<f32> = (0..k).map(|i| i as f32).collect();
    let run = |be: &dyn ComputeBackend| {
        let qb = be.alloc_f32(q.len()).unwrap();
        let kb = be.alloc_f32(kc.len()).unwrap();
        let vb = be.alloc_f32(vc.len()).unwrap();
        let ib = be.alloc_f32(idx.len()).unwrap();
        let ob = be.alloc_f32(heads * dim).unwrap();
        qb.write_f32(&q).unwrap();
        kb.write_f32(&kc).unwrap();
        vb.write_f32(&vc).unwrap();
        ib.write_f32(&idx).unwrap();
        be.sparse_mqa(
            qb.as_ref(),
            kb.as_ref(),
            vb.as_ref(),
            ib.as_ref(),
            ob.as_ref(),
            heads,
            dim,
            k,
        )
        .unwrap();
        ob.as_f32_slice().unwrap()
    };
    assert_vk_matches_cpu(&run(&cpu), &run(&vk));
}

#[test]
fn grouped_mxfp4_chunk_and_expert_limits_match_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let wave = vk.info().wave_size;
    assert!(
        wave == 8 || wave == 16 || wave == 32 || wave == 64,
        "unexpected subgroup size {wave}"
    );
    // lavapipe CI reports subgroup size 8, so a 32-wide workgroup has four
    // subgroups and the gl_NumSubgroups==1 fast path does not run here.
    // Wave32 devices, including Strix Halo, take that fast path. Both paths
    // are checked against the CPU below; this assertion records which one ran.
    let path = if wave == 32 {
        "single-subgroup"
    } else {
        "multi-subgroup"
    };
    assert!(!path.is_empty());

    let cpu = CpuBackend::new();
    let rows = 5usize;
    let cols = 32usize;
    let experts = 512usize;
    let n = 1030usize;
    let mut vals = vec![0.0f32; experts * rows * cols];
    for (i, v) in vals.iter_mut().enumerate() {
        *v = ((i % 13) as f32 - 6.0) * 0.04;
    }
    let packed = redpyre_formats::quantize_mxfp4(&vals).unwrap();
    let stride = packed.len() / experts;
    let x: Vec<f32> = (0..n * cols)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.05)
        .collect();
    let expert: Vec<f32> = (0..n).map(|i| (i % experts) as f32).collect();
    let run = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&packed).unwrap();
        let xb = be.alloc_f32(x.len()).unwrap();
        let yb = be.alloc_f32(n * rows).unwrap();
        let eb = be.alloc_f32(n).unwrap();
        xb.write_f32(&x).unwrap();
        eb.write_f32(&expert).unwrap();
        be.gemm_grouped(
            MatvecKind::Mxfp4,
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
        yb.as_f32_slice().unwrap()
    };
    let cpu_y = run(&cpu);
    let vk_y = run(&vk);
    assert_vk_matches_cpu(&cpu_y, &vk_y);
    assert!(!vk.bf16_gemm_coop_enabled());
}

#[test]
fn grouped_mxfp4_single_expert_tiles_match_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let rows = 32usize;
    let cols = 64usize;
    let experts = 2usize;
    let n = 32usize;
    let mut vals = vec![0.0f32; experts * rows * cols];
    for (i, v) in vals.iter_mut().enumerate() {
        *v = ((i % 11) as f32 - 5.0) * 0.03;
    }
    let packed = redpyre_formats::quantize_mxfp4(&vals).unwrap();
    let stride = packed.len() / experts;
    let x: Vec<f32> = (0..n * cols)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.04)
        .collect();
    // Two contiguous expert runs. Direct gemm_grouped calls are not packed, so
    // this stays on the scalar grouped kernel.
    let expert: Vec<f32> = (0..n).map(|i| if i < 16 { 0.0 } else { 1.0 }).collect();
    let run = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&packed).unwrap();
        let xb = be.alloc_f32(x.len()).unwrap();
        let yb = be.alloc_f32(n * rows).unwrap();
        let eb = be.alloc_f32(n).unwrap();
        xb.write_f32(&x).unwrap();
        eb.write_f32(&expert).unwrap();
        be.gemm_grouped(
            MatvecKind::Mxfp4,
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
        yb.as_f32_slice().unwrap()
    };
    assert_vk_matches_cpu(&run(&cpu), &run(&vk));
}

#[test]
fn packed_mxfp4_grouped_gemm_matches_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    // Five rows and two MXFP4 blocks make the expert stride 170 bytes, so expert
    // 1 starts mid-word and the scalar kernel has to load an unaligned block.
    let rows = 19usize;
    let cols = 64usize;
    let experts = 4usize;
    let n = 67usize;
    let used = 8usize;
    let packed_n = n * used;
    let mut vals = vec![0.0f32; experts * rows * cols];
    for (i, v) in vals.iter_mut().enumerate() {
        *v = ((i % 9) as f32 - 4.0) * 0.05;
    }
    let packed = redpyre_formats::quantize_mxfp4(&vals).unwrap();
    let stride = packed.len() / experts;
    assert!(
        !stride.is_multiple_of(4),
        "expert stride {stride} stayed word-aligned"
    );
    let ids: Vec<f32> = (0..packed_n).map(|i| (i % experts) as f32).collect();
    let route_w: Vec<f32> = (0..packed_n).map(|i| 0.1 + (i % 5) as f32 * 0.01).collect();
    let x: Vec<f32> = (0..packed_n * cols)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.03)
        .collect();
    let run = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&packed).unwrap();
        let idb = be.alloc_f32(packed_n).unwrap();
        let wb = be.alloc_f32(packed_n).unwrap();
        let tok = be.alloc_f32(packed_n).unwrap();
        let scale = be.alloc_f32(packed_n).unwrap();
        let expert = be.alloc_f32(packed_n).unwrap();
        let slot = be.alloc_f32(packed_n).unwrap();
        let xb = be.alloc_f32(x.len()).unwrap();
        let yb = be.alloc_f32(packed_n * rows).unwrap();
        idb.write_f32(&ids).unwrap();
        wb.write_f32(&route_w).unwrap();
        xb.write_f32(&x).unwrap();
        be.moe_pack_all(
            idb.as_ref(),
            wb.as_ref(),
            tok.as_ref(),
            scale.as_ref(),
            expert.as_ref(),
            slot.as_ref(),
            n,
            used,
            experts,
        )
        .unwrap();
        be.gemm_grouped(
            MatvecKind::Mxfp4,
            wh,
            expert.as_ref(),
            stride,
            xb.as_ref(),
            yb.as_ref(),
            packed_n,
            rows,
            cols,
        )
        .unwrap();
        yb.as_f32_slice().unwrap()
    };
    let cpu_y = run(&cpu);
    let vk_y = run(&vk);
    if vk.mxfp4_grouped_coop_enabled() {
        let mut max = 0.0f32;
        let mut scale = 0.0f32;
        for (a, b) in cpu_y.iter().zip(vk_y.iter()) {
            max = max.max((a - b).abs());
            scale = scale.max(a.abs());
        }
        let tol = (scale * 2e-3).max(1e-4);
        assert!(
            max < tol,
            "expert coop MXFP4 max abs diff {max} scale {scale}"
        );
    } else {
        assert_vk_matches_cpu(&cpu_y, &vk_y);
    }
}

#[test]
fn q8_gemm_tail_tokens_match_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let rows = 19usize;
    let cols = 32usize;
    let n = 23usize;
    let mut vals = vec![0.0f32; rows * cols];
    for (i, v) in vals.iter_mut().enumerate() {
        *v = ((i % 11) as f32 - 5.0) * 0.04;
    }
    let packed = redpyre_formats::quant::quantize_q8_0(&vals).unwrap();
    let x: Vec<f32> = (0..n * cols)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.03)
        .collect();
    let run = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&packed).unwrap();
        let xb = be.alloc_f32(x.len()).unwrap();
        let yb = be.alloc_f32(n * rows).unwrap();
        xb.write_f32(&x).unwrap();
        be.gemm(
            MatvecKind::Q8_0,
            wh,
            xb.as_ref(),
            yb.as_ref(),
            n,
            rows,
            cols,
        )
        .unwrap();
        yb.as_f32_slice().unwrap()
    };
    let cpu_y = run(&cpu);
    let vk_y = run(&vk);
    if vk.q8_gemm_coop_enabled() {
        let mut max = 0.0f32;
        let mut scale = 0.0f32;
        for (a, b) in cpu_y.iter().zip(vk_y.iter()) {
            max = max.max((a - b).abs());
            scale = scale.max(a.abs());
        }
        let tol = (scale * 2e-3).max(1e-4);
        assert!(max < tol, "q8 coop tail max abs diff {max} scale {scale}");
    } else {
        assert_vk_matches_cpu(&cpu_y, &vk_y);
    }
}

#[test]
fn q8_gemm_sixteen_tokens_match_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let rows = 19usize;
    let cols = 64usize;
    let n = 67usize;
    let mut vals = vec![0.0f32; rows * cols];
    for (i, v) in vals.iter_mut().enumerate() {
        *v = ((i % 11) as f32 - 5.0) * 0.04;
    }
    let packed = redpyre_formats::quant::quantize_q8_0(&vals).unwrap();
    let x: Vec<f32> = (0..n * cols)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.03)
        .collect();
    let run = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&packed).unwrap();
        let xb = be.alloc_f32(x.len()).unwrap();
        let yb = be.alloc_f32(n * rows).unwrap();
        xb.write_f32(&x).unwrap();
        be.gemm(
            MatvecKind::Q8_0,
            wh,
            xb.as_ref(),
            yb.as_ref(),
            n,
            rows,
            cols,
        )
        .unwrap();
        yb.as_f32_slice().unwrap()
    };
    let cpu_y = run(&cpu);
    let vk_y = run(&vk);
    if vk.q8_gemm_coop_enabled() {
        let mut max = 0.0f32;
        let mut scale = 0.0f32;
        for (a, b) in cpu_y.iter().zip(vk_y.iter()) {
            max = max.max((a - b).abs());
            scale = scale.max(a.abs());
        }
        let tol = (scale * 2e-3).max(1e-4);
        assert!(max < tol, "q8 coop max abs diff {max} scale {scale}");
    } else {
        assert_vk_matches_cpu(&cpu_y, &vk_y);
    }
}

#[test]
fn decode_wave32_flag_matches_device() {
    let Some(vk) = vk() else {
        return;
    };
    let wave = vk.info().wave_size;
    if wave == 32 {
        assert!(!vk.decode_wave32_enabled());
    } else if vk.decode_wave32_enabled() {
        assert_ne!(wave, 32);
    }
}

#[test]
fn f32_gemm_cooperative_tiles_match_cpu_when_available() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let rows = 32usize;
    let cols = 32usize;
    let n = 16usize;
    let weights: Vec<f32> = (0..rows * cols)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.03)
        .collect();
    let bytes: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x: Vec<f32> = (0..n * cols)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.04)
        .collect();
    let run = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&bytes).unwrap();
        let xb = be.alloc_f32(x.len()).unwrap();
        let yb = be.alloc_f32(n * rows).unwrap();
        xb.write_f32(&x).unwrap();
        be.gemm(MatvecKind::F32, wh, xb.as_ref(), yb.as_ref(), n, rows, cols)
            .unwrap();
        yb.as_f32_slice().unwrap()
    };
    let cpu_y = run(&cpu);
    let vk_y = run(&vk);
    let mut max = 0.0f32;
    let mut scale = 0.0f32;
    for (a, b) in cpu_y.iter().zip(vk_y.iter()) {
        max = max.max((a - b).abs());
        scale = scale.max(a.abs());
    }
    // The cooperative kernel rounds operands to FP16. Scale the bound to the
    // output magnitude. The fallback stays in F32 and keeps the 1e-4 bound.
    let tol = if vk.f32_gemm_coop_enabled() {
        (scale * 2e-3).max(1e-4)
    } else {
        1e-4
    };
    assert!(
        max < tol,
        "f32 gemm max abs diff {max} scale {scale} coop={}",
        vk.f32_gemm_coop_enabled()
    );
    assert!(cpu_y.iter().any(|v| v.abs() > 1e-4));
    if vk.f32_gemm_coop_enabled() {
        eprintln!("f32 GEMM cooperative-matrix tiles ran");
    } else {
        eprintln!("f32 GEMM cooperative-matrix tiles were not available on this device");
    }
}

#[test]
fn gdp_prefill_24_heads_matches_cpu_reference() {
    let Some(vk) = vk() else {
        return;
    };
    let n = 3usize;
    let heads = 24usize;
    let dim = 128usize;
    let vdim = 128usize;
    let ranks = 3usize;
    let conv_k = 1usize;
    let qn = heads * dim;
    let kn = ranks * heads * dim;
    let vn = ranks * heads * vdim;
    let channels = qn + kn + vn;
    let q: Vec<f32> = (0..n * qn)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.02)
        .collect();
    let k: Vec<f32> = (0..n * kn)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.015)
        .collect();
    let v: Vec<f32> = (0..n * vn)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.01)
        .collect();
    let alpha = vec![-0.2f32; n * heads];
    let beta = vec![0.4f32; n * ranks * heads];
    let gate = vec![0.1f32; n * heads * vdim];
    let conv_w = vec![1.0f32; channels * conv_k];
    let dt = vec![0.0f32; heads];
    let a = vec![-0.5f32; heads];
    let norm = vec![1.0f32; heads * vdim];

    let mut q_ref = q.clone();
    let mut k_ref = k.clone();
    let mut v_ref = v.clone();
    let mut alpha_ref = alpha.clone();
    let mut conv_y = vec![0.0f32; n * channels];
    for tok in 0..n {
        for c in 0..channels {
            let x = if c < qn {
                q[tok * qn + c]
            } else if c < qn + kn {
                k[tok * kn + (c - qn)]
            } else {
                v[tok * vn + (c - qn - kn)]
            };
            conv_y[tok * channels + c] = x / (1.0 + (-x).exp());
        }
    }
    for tok in 0..n {
        for h in 0..heads {
            let mut ss = 0.0f32;
            for i in 0..dim {
                let val = conv_y[tok * channels + h * dim + i];
                q_ref[tok * qn + h * dim + i] = val;
                ss += val * val;
            }
            let inv = 1.0 / (ss + 1e-6).sqrt();
            for i in 0..dim {
                q_ref[tok * qn + h * dim + i] *= inv;
            }
        }
        for kh in 0..ranks * heads {
            let mut ss = 0.0f32;
            for i in 0..dim {
                let val = conv_y[tok * channels + qn + kh * dim + i];
                k_ref[tok * kn + kh * dim + i] = val;
                ss += val * val;
            }
            let inv = 1.0 / (ss + 1e-6).sqrt();
            for i in 0..dim {
                k_ref[tok * kn + kh * dim + i] *= inv;
            }
        }
        for vh in 0..ranks * heads {
            for i in 0..vdim {
                v_ref[tok * vn + vh * vdim + i] = conv_y[tok * channels + qn + kn + vh * vdim + i];
            }
        }
        for h in 0..heads {
            let x = alpha_ref[tok * heads + h] + dt[h];
            let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            let g = (sp * a[h]).clamp(-20.0, 0.0);
            alpha_ref[tok * heads + h] = g;
        }
    }
    let mut state = vec![0.0f32; heads * dim * dim];
    let mut scan = vec![0.0f32; n * qn];
    for tok in 0..n {
        for h in 0..heads {
            let dec = alpha_ref[tok * heads + h].exp();
            let s_off = h * dim * dim;
            for j in 0..dim {
                for i in 0..dim {
                    state[s_off + j * dim + i] *= dec;
                }
            }
            for step in 0..ranks {
                for j in 0..dim {
                    let mut sum = 0.0f32;
                    for i in 0..dim {
                        sum += state[s_off + j * dim + i]
                            * k_ref[tok * kn + (step * heads + h) * dim + i];
                    }
                    let vj = v_ref[tok * vn + (step * heads + h) * vdim + j];
                    let delta = (vj - sum) * beta[tok * ranks * heads + step * heads + h];
                    for i in 0..dim {
                        state[s_off + j * dim + i] +=
                            delta * k_ref[tok * kn + (step * heads + h) * dim + i];
                    }
                }
            }
            for j in 0..dim {
                let mut acc = 0.0f32;
                for i in 0..dim {
                    acc += state[s_off + j * dim + i] * q_ref[tok * qn + h * dim + i];
                }
                scan[tok * qn + h * dim + j] = acc / (dim as f32).sqrt();
            }
        }
    }
    let mut expect = vec![0.0f32; n * heads * vdim];
    for tok in 0..n {
        for h in 0..heads {
            let mut ss = 0.0f32;
            let mut gated = vec![0.0f32; vdim];
            for i in 0..vdim {
                let g = gate[(tok * heads + h) * vdim + i];
                let x = scan[tok * qn + h * dim + i];
                gated[i] = x * (g / (1.0 + (-g).exp()));
                ss += gated[i] * gated[i];
            }
            let inv = 1.0 / (ss / vdim as f32 + 1e-5).sqrt();
            for i in 0..vdim {
                expect[(tok * heads + h) * vdim + i] = gated[i] * inv * norm[h * vdim + i];
            }
        }
    }

    let conv = vk.alloc_f32((conv_k - 1).max(1) * channels).unwrap();
    let ssm = vk.alloc_f32(state.len()).unwrap();
    let qb = vk.alloc_f32(q.len()).unwrap();
    let kb = vk.alloc_f32(k.len()).unwrap();
    let vb = vk.alloc_f32(v.len()).unwrap();
    let ab = vk.alloc_f32(alpha.len()).unwrap();
    let bb = vk.alloc_f32(beta.len()).unwrap();
    let gb = vk.alloc_f32(gate.len()).unwrap();
    let wb = vk.alloc_f32(conv_w.len()).unwrap();
    let dtb = vk.alloc_f32(dt.len()).unwrap();
    let arb = vk.alloc_f32(a.len()).unwrap();
    let nb = vk.alloc_f32(norm.len()).unwrap();
    let tmp = vk.alloc_f32(n * channels).unwrap();
    let out = vk.alloc_f32(expect.len()).unwrap();
    conv.write_f32(&vec![0.0; (conv_k - 1).max(1) * channels])
        .unwrap();
    ssm.write_f32(&vec![0.0; state.len()]).unwrap();
    qb.write_f32(&q).unwrap();
    kb.write_f32(&k).unwrap();
    vb.write_f32(&v).unwrap();
    ab.write_f32(&alpha).unwrap();
    bb.write_f32(&beta).unwrap();
    gb.write_f32(&gate).unwrap();
    wb.write_f32(&conv_w).unwrap();
    dtb.write_f32(&dt).unwrap();
    arb.write_f32(&a).unwrap();
    nb.write_f32(&norm).unwrap();
    assert!(vk
        .gdp_prefill(
            conv.as_ref(),
            ssm.as_ref(),
            qb.as_ref(),
            kb.as_ref(),
            vb.as_ref(),
            ab.as_ref(),
            bb.as_ref(),
            gb.as_ref(),
            wb.as_ref(),
            dtb.as_ref(),
            arb.as_ref(),
            nb.as_ref(),
            tmp.as_ref(),
            out.as_ref(),
            n,
            heads,
            dim,
            vdim,
            ranks,
            conv_k,
            -20.0,
            1e-6,
            1e-5,
        )
        .unwrap());
    assert_vk_matches_cpu(&expect, &out.as_f32_slice().unwrap());
}

#[test]
fn gdp_decode_front_matches_unfused_reference() {
    let Some(vk) = vk() else {
        return;
    };
    let heads = 4usize;
    let dim = 128usize;
    let vdim = 128usize;
    let ranks = 3usize;
    let conv_k = 4usize;
    let qn = heads * dim;
    let kn = ranks * heads * dim;
    let vn = ranks * heads * vdim;
    let channels = qn + kn + vn;
    let q: Vec<f32> = (0..qn).map(|i| ((i % 17) as f32 - 8.0) * 0.02).collect();
    let k: Vec<f32> = (0..kn).map(|i| ((i % 19) as f32 - 9.0) * 0.015).collect();
    let v: Vec<f32> = (0..vn).map(|i| ((i % 23) as f32 - 11.0) * 0.01).collect();
    let alpha = vec![-0.2f32; heads];
    let beta = vec![0.4f32; ranks * heads];
    let gate = vec![0.1f32; heads * vdim];
    let conv_w: Vec<f32> = (0..channels * conv_k)
        .map(|i| 0.05 + (i % 5) as f32 * 0.01)
        .collect();
    let dt = vec![0.1f32; heads];
    let a = vec![-0.5f32; heads];
    let norm = vec![1.0f32; heads * vdim];
    let hist = conv_k - 1;
    let conv_state = vec![0.0f32; hist * channels];
    let mut conv_y = vec![0.0f32; channels];
    for c in 0..channels {
        let x = if c < qn {
            q[c]
        } else if c < qn + kn {
            k[c - qn]
        } else {
            v[c - qn - kn]
        };
        let mut sum = 0.0f32;
        for t in 0..hist {
            sum += conv_state[t * channels + c] * conv_w[c * conv_k + t];
        }
        sum += x * conv_w[c * conv_k + hist];
        conv_y[c] = sum / (1.0 + (-sum).exp());
    }
    let mut q_ref = q.clone();
    let mut k_ref = k.clone();
    let mut v_ref = v.clone();
    for h in 0..heads {
        let mut ss = 0.0f32;
        for i in 0..dim {
            q_ref[h * dim + i] = conv_y[h * dim + i];
            ss += q_ref[h * dim + i] * q_ref[h * dim + i];
        }
        let inv = 1.0 / (ss + 1e-6).sqrt();
        for i in 0..dim {
            q_ref[h * dim + i] *= inv;
        }
    }
    for kh in 0..ranks * heads {
        let mut ss = 0.0f32;
        for i in 0..dim {
            k_ref[kh * dim + i] = conv_y[qn + kh * dim + i];
            ss += k_ref[kh * dim + i] * k_ref[kh * dim + i];
        }
        let inv = 1.0 / (ss + 1e-6).sqrt();
        for i in 0..dim {
            k_ref[kh * dim + i] *= inv;
        }
    }
    for vh in 0..ranks * heads {
        for i in 0..vdim {
            v_ref[vh * vdim + i] = conv_y[qn + kn + vh * vdim + i];
        }
    }
    let mut alpha_ref = alpha.clone();
    for h in 0..heads {
        let x = alpha_ref[h] + dt[h];
        let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
        alpha_ref[h] = (sp * a[h]).clamp(-20.0, 0.0);
    }
    let mut state = vec![0.0f32; heads * dim * dim];
    let mut scan = vec![0.0f32; qn];
    for h in 0..heads {
        let dec = alpha_ref[h].exp();
        let s_off = h * dim * dim;
        for j in 0..dim {
            for i in 0..dim {
                state[s_off + j * dim + i] *= dec;
            }
        }
        for step in 0..ranks {
            for j in 0..dim {
                let mut sum = 0.0f32;
                for i in 0..dim {
                    sum += state[s_off + j * dim + i] * k_ref[(step * heads + h) * dim + i];
                }
                let delta = (v_ref[(step * heads + h) * vdim + j] - sum) * beta[step * heads + h];
                for i in 0..dim {
                    state[s_off + j * dim + i] += delta * k_ref[(step * heads + h) * dim + i];
                }
            }
        }
        for j in 0..dim {
            let mut acc = 0.0f32;
            for i in 0..dim {
                acc += state[s_off + j * dim + i] * q_ref[h * dim + i];
            }
            scan[h * dim + j] = acc / (dim as f32).sqrt();
        }
    }
    let mut expect = vec![0.0f32; heads * vdim];
    for h in 0..heads {
        let mut ss = 0.0f32;
        let mut gated = vec![0.0f32; vdim];
        for i in 0..vdim {
            let g = gate[h * vdim + i];
            gated[i] = scan[h * dim + i] * (g / (1.0 + (-g).exp()));
            ss += gated[i] * gated[i];
        }
        let inv = 1.0 / (ss / vdim as f32 + 1e-5).sqrt();
        for i in 0..vdim {
            expect[h * vdim + i] = gated[i] * inv * norm[h * vdim + i];
        }
    }

    let conv = vk.alloc_f32(hist * channels).unwrap();
    let ssm = vk.alloc_f32(state.len()).unwrap();
    let qb = vk.alloc_f32(q.len()).unwrap();
    let kb = vk.alloc_f32(k.len()).unwrap();
    let vb = vk.alloc_f32(v.len()).unwrap();
    let ab = vk.alloc_f32(alpha.len()).unwrap();
    let bb = vk.alloc_f32(beta.len()).unwrap();
    let gb = vk.alloc_f32(gate.len()).unwrap();
    let wb = vk.alloc_f32(conv_w.len()).unwrap();
    let dtb = vk.alloc_f32(dt.len()).unwrap();
    let arb = vk.alloc_f32(a.len()).unwrap();
    let nb = vk.alloc_f32(norm.len()).unwrap();
    let tmp = vk.alloc_f32(channels).unwrap();
    let out = vk.alloc_f32(expect.len()).unwrap();
    conv.write_f32(&conv_state).unwrap();
    ssm.write_f32(&vec![0.0; state.len()]).unwrap();
    qb.write_f32(&q).unwrap();
    kb.write_f32(&k).unwrap();
    vb.write_f32(&v).unwrap();
    ab.write_f32(&alpha).unwrap();
    bb.write_f32(&beta).unwrap();
    gb.write_f32(&gate).unwrap();
    wb.write_f32(&conv_w).unwrap();
    dtb.write_f32(&dt).unwrap();
    arb.write_f32(&a).unwrap();
    nb.write_f32(&norm).unwrap();
    assert!(vk
        .gdp_prefill(
            conv.as_ref(),
            ssm.as_ref(),
            qb.as_ref(),
            kb.as_ref(),
            vb.as_ref(),
            ab.as_ref(),
            bb.as_ref(),
            gb.as_ref(),
            wb.as_ref(),
            dtb.as_ref(),
            arb.as_ref(),
            nb.as_ref(),
            tmp.as_ref(),
            out.as_ref(),
            1,
            heads,
            dim,
            vdim,
            ranks,
            conv_k,
            -20.0,
            1e-6,
            1e-5,
        )
        .unwrap());
    assert_vk_matches_cpu(&expect, &out.as_f32_slice().unwrap());
}

#[test]
fn barrier_elision_preserves_raw_war_and_waw_matvecs() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let rows = 32usize;
    let cols = 32usize;
    let mut vals = vec![0.0f32; rows * cols];
    for (i, v) in vals.iter_mut().enumerate() {
        *v = ((i % 7) as f32 - 3.0) * 0.05;
    }
    let packed = redpyre_formats::quant::quantize_q8_0(&vals).unwrap();
    let x: Vec<f32> = (0..cols).map(|i| ((i % 5) as f32 - 2.0) * 0.04).collect();
    let run = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&packed).unwrap();
        let xb = be.alloc_f32(cols).unwrap();
        let y0 = be.alloc_f32(rows).unwrap();
        let y1 = be.alloc_f32(rows).unwrap();
        let y2 = be.alloc_f32(rows).unwrap();
        xb.write_f32(&x).unwrap();
        // Two independent writes of the same input, then a read of the first
        // output, then a second write of that same output buffer.
        be.matvec(MatvecKind::Q8_0, wh, xb.as_ref(), y0.as_ref(), rows, cols)
            .unwrap();
        be.matvec(MatvecKind::Q8_0, wh, xb.as_ref(), y1.as_ref(), rows, cols)
            .unwrap();
        // RAW: the next matvec reads the buffer the previous matvec wrote.
        be.matvec(MatvecKind::Q8_0, wh, y0.as_ref(), y2.as_ref(), rows, cols)
            .unwrap();
        let raw = y2.as_f32_slice().unwrap();
        be.rmsnorm_buf(y0.as_ref(), y1.as_ref(), y2.as_ref(), rows, 1e-5)
            .unwrap();
        be.matvec(MatvecKind::Q8_0, wh, xb.as_ref(), y0.as_ref(), rows, cols)
            .unwrap();
        (
            y0.as_f32_slice().unwrap(),
            y1.as_f32_slice().unwrap(),
            y2.as_f32_slice().unwrap(),
            raw,
        )
    };
    let cpu_y = run(&cpu);
    let vk_y = run(&vk);
    assert_vk_matches_cpu(&cpu_y.0, &vk_y.0);
    assert_vk_matches_cpu(&cpu_y.1, &vk_y.1);
    assert_vk_matches_cpu(&cpu_y.2, &vk_y.2);
    assert_vk_matches_cpu(&cpu_y.3, &vk_y.3);
}

#[test]
fn coop_env_overrides_disable_cooperative_paths() {
    if redpyre_vk::coopmat_disabled() {
        assert!(!coop_env_allows(None));
        assert!(!coop_env_allows(Some("1")));
    } else {
        assert!(coop_env_allows(None));
        assert!(coop_env_allows(Some("1")));
    }
    assert!(!coop_env_allows(Some("0")));
}

#[test]
fn packed_mxfp4_coop_tail_matches_cpu_when_long_enough() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let rows = 19usize;
    let cols = 64usize;
    let experts = 4usize;
    let n = 256usize;
    let used = 8usize;
    let packed_n = n * used;
    let mut vals = vec![0.0f32; experts * rows * cols];
    for (i, v) in vals.iter_mut().enumerate() {
        *v = ((i % 9) as f32 - 4.0) * 0.05;
    }
    let packed = redpyre_formats::quantize_mxfp4(&vals).unwrap();
    let stride = packed.len() / experts;
    let ids: Vec<f32> = (0..packed_n).map(|i| (i % experts) as f32).collect();
    let route_w: Vec<f32> = (0..packed_n).map(|i| 0.1 + (i % 5) as f32 * 0.01).collect();
    let x: Vec<f32> = (0..packed_n * cols)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.03)
        .collect();
    let run = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&packed).unwrap();
        let idb = be.alloc_f32(packed_n).unwrap();
        let wb = be.alloc_f32(packed_n).unwrap();
        let tok = be.alloc_f32(packed_n).unwrap();
        let scale = be.alloc_f32(packed_n).unwrap();
        let expert = be.alloc_f32(packed_n).unwrap();
        let slot = be.alloc_f32(packed_n).unwrap();
        let xb = be.alloc_f32(x.len()).unwrap();
        let yb = be.alloc_f32(packed_n * rows).unwrap();
        idb.write_f32(&ids).unwrap();
        wb.write_f32(&route_w).unwrap();
        xb.write_f32(&x).unwrap();
        be.moe_pack_all(
            idb.as_ref(),
            wb.as_ref(),
            tok.as_ref(),
            scale.as_ref(),
            expert.as_ref(),
            slot.as_ref(),
            n,
            used,
            experts,
        )
        .unwrap();
        be.gemm_grouped(
            MatvecKind::Mxfp4,
            wh,
            expert.as_ref(),
            stride,
            xb.as_ref(),
            yb.as_ref(),
            packed_n,
            rows,
            cols,
        )
        .unwrap();
        yb.as_f32_slice().unwrap()
    };
    let cpu_y = run(&cpu);
    let vk_y = run(&vk);
    if vk.mxfp4_grouped_coop_enabled() {
        let mut max = 0.0f32;
        let mut scale = 0.0f32;
        for (a, b) in cpu_y.iter().zip(vk_y.iter()) {
            max = max.max((a - b).abs());
            scale = scale.max(a.abs());
        }
        let tol = (scale * 2e-3).max(1e-4);
        assert!(
            max < tol,
            "expert coop MXFP4 max abs diff {max} scale {scale}"
        );
    } else {
        assert_vk_matches_cpu(&cpu_y, &vk_y);
    }
}

fn assert_close(cpu: &[f32], vk: &[f32], loose: bool, label: &str) {
    assert_eq!(cpu.len(), vk.len(), "{label} length");
    let mut max = 0.0f32;
    let mut scale = 0.0f32;
    for (a, b) in cpu.iter().zip(vk.iter()) {
        assert!(a.is_finite() && b.is_finite(), "{label} produced NaN/Inf");
        max = max.max((a - b).abs());
        scale = scale.max(a.abs());
    }
    let tol = if loose {
        (scale * 2e-3).max(1e-4)
    } else {
        1e-4
    };
    assert!(
        max < tol,
        "{label} max abs diff {max} scale {scale} tol {tol}"
    );
    assert!(cpu.iter().any(|v| v.abs() > 1e-6), "{label} stayed zero");
}

#[test]
fn tiled_prefill_gemm_edge_shapes_match_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let shapes = [
        (1usize, 17usize, 32usize),
        (2, 17, 32),
        (7, 19, 32),
        (8, 19, 64),
        (15, 16, 32),
        (16, 16, 32),
        (17, 33, 64),
        (31, 20, 32),
        (32, 32, 64),
        (33, 24, 32),
        (64, 40, 64),
    ];
    for (n, rows, cols) in shapes {
        let mut vals = vec![0.0f32; rows * cols];
        for (i, v) in vals.iter_mut().enumerate() {
            *v = ((i % 13) as f32 - 6.0) * 0.03;
        }
        let x: Vec<f32> = (0..n * cols)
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
            let run = |be: &dyn ComputeBackend| {
                let wh = be.upload_weight(&packed).unwrap();
                let xb = be.alloc_f32(x.len()).unwrap();
                let yb = be.alloc_f32(n * rows).unwrap();
                xb.write_f32(&x).unwrap();
                be.gemm(kind, wh, xb.as_ref(), yb.as_ref(), n, rows, cols)
                    .unwrap();
                yb.as_f32_slice().unwrap()
            };
            let loose = n >= 64
                && ((kind == MatvecKind::Q8_0 && vk.q8_gemm_coop_enabled())
                    || (kind == MatvecKind::Mxfp4 && vk.mxfp4_gemm_coop_enabled()));
            assert_close(
                &run(&cpu),
                &run(&vk),
                loose,
                &format!("{kind:?} gemm n={n} rows={rows} cols={cols}"),
            );
        }
        let f16: Vec<u8> = vals
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let run_f16 = |be: &dyn ComputeBackend| {
            let wh = be.upload_weight(&f16).unwrap();
            let xb = be.alloc_f32(x.len()).unwrap();
            let yb = be.alloc_f32(n * rows).unwrap();
            xb.write_f32(&x).unwrap();
            be.gemm(MatvecKind::F16, wh, xb.as_ref(), yb.as_ref(), n, rows, cols)
                .unwrap();
            yb.as_f32_slice().unwrap()
        };
        assert_close(
            &run_f16(&cpu),
            &run_f16(&vk),
            vk.f16_gemm_coop_enabled() && n >= 64,
            &format!("F16 gemm n={n} rows={rows} cols={cols}"),
        );
    }
}

#[test]
fn packed_q8_grouped_gemm_matches_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    let rows = 19usize;
    let cols = 64usize;
    let experts = 4usize;
    let n = 67usize;
    let used = 2usize;
    let packed_n = n * used;
    let mut vals = vec![0.0f32; experts * rows * cols];
    for (i, v) in vals.iter_mut().enumerate() {
        *v = ((i % 9) as f32 - 4.0) * 0.05;
    }
    let packed = redpyre_formats::quant::quantize_q8_0(&vals).unwrap();
    let stride = packed.len() / experts;
    let ids: Vec<f32> = (0..packed_n).map(|i| (i % experts) as f32).collect();
    let route_w: Vec<f32> = (0..packed_n).map(|i| 0.1 + (i % 5) as f32 * 0.01).collect();
    let x: Vec<f32> = (0..packed_n * cols)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.03)
        .collect();
    let run = |be: &dyn ComputeBackend| {
        let wh = be.upload_weight(&packed).unwrap();
        let idb = be.alloc_f32(packed_n).unwrap();
        let wb = be.alloc_f32(packed_n).unwrap();
        let tok = be.alloc_f32(packed_n).unwrap();
        let scale = be.alloc_f32(packed_n).unwrap();
        let expert = be.alloc_f32(packed_n).unwrap();
        let slot = be.alloc_f32(packed_n).unwrap();
        let xb = be.alloc_f32(x.len()).unwrap();
        let yb = be.alloc_f32(packed_n * rows).unwrap();
        idb.write_f32(&ids).unwrap();
        wb.write_f32(&route_w).unwrap();
        xb.write_f32(&x).unwrap();
        be.moe_pack_all(
            idb.as_ref(),
            wb.as_ref(),
            tok.as_ref(),
            scale.as_ref(),
            expert.as_ref(),
            slot.as_ref(),
            n,
            used,
            experts,
        )
        .unwrap();
        be.gemm_grouped(
            MatvecKind::Q8_0,
            wh,
            expert.as_ref(),
            stride,
            xb.as_ref(),
            yb.as_ref(),
            packed_n,
            rows,
            cols,
        )
        .unwrap();
        yb.as_f32_slice().unwrap()
    };
    assert_close(
        &run(&cpu),
        &run(&vk),
        vk.q8_grouped_coop_enabled(),
        "packed Q8 grouped GEMM",
    );
}

#[test]
fn f16_gemm_non_multiple_of_16_cols_match_cpu() {
    let Some(vk) = vk() else {
        return;
    };
    let cpu = CpuBackend::new();
    for cols in [17usize, 33] {
        for n in [9usize, 64] {
            let rows = 19usize;
            let mut vals = vec![0.0f32; rows * cols];
            for (i, v) in vals.iter_mut().enumerate() {
                *v = ((i % 11) as f32 - 5.0) * 0.03;
            }
            let f16: Vec<u8> = vals
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect();
            let x: Vec<f32> = (0..n * cols)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.04)
                .collect();
            let run = |be: &dyn ComputeBackend| {
                let wh = be.upload_weight(&f16).unwrap();
                let xb = be.alloc_f32(x.len()).unwrap();
                let yb = be.alloc_f32(n * rows).unwrap();
                xb.write_f32(&x).unwrap();
                be.gemm(MatvecKind::F16, wh, xb.as_ref(), yb.as_ref(), n, rows, cols)
                    .unwrap();
                yb.as_f32_slice().unwrap()
            };
            assert_close(
                &run(&cpu),
                &run(&vk),
                n >= 64 && vk.f16_gemm_coop_enabled(),
                &format!("F16 gemm cols={cols} n={n}"),
            );
        }
    }
}

#[test]
fn no_coopmat_env_disables_cooperative_paths() {
    let disabled = redpyre_vk::coopmat_disabled();
    let env_off = std::env::var("REDPYRE_NO_COOPMAT").ok().as_deref() == Some("1");
    assert_eq!(disabled, env_off);
    if disabled {
        assert!(!redpyre_vk::coop_env_allows(None));
        let Some(vk) = vk() else {
            return;
        };
        assert!(!vk.q8_gemm_coop_enabled());
        assert!(!vk.mxfp4_gemm_coop_enabled());
        assert!(!vk.f16_gemm_coop_enabled());
        assert!(!vk.mxfp4_grouped_coop_enabled());
        assert!(!vk.q8_grouped_coop_enabled());
    }
}
