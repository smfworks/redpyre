use redpyre_hal::ops::{ComputeBackend, RopeKind, RopeParams};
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
    assert!(out.iter().all(|v| v.is_finite()));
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
    assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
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
        assert!(out.iter().all(|v| v.is_finite()));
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
    be.rmsnorm(x.as_ref(), nw, xn.as_ref(), 1, 16, 1e-5).unwrap();
    be.matvec(redpyre_hal::ops::MatvecKind::F32, gate_w, xn.as_ref(), gate.as_ref(), 32, 16)
        .unwrap();
    be.matvec(redpyre_hal::ops::MatvecKind::F32, up_w, xn.as_ref(), up.as_ref(), 32, 16)
        .unwrap();
    be.swiglu(gate.as_ref(), up.as_ref(), hid.as_ref(), 32).unwrap();
    be.matvec(redpyre_hal::ops::MatvecKind::F32, down_w, hid.as_ref(), out.as_ref(), 16, 32)
        .unwrap();
    let got = out.as_f32_slice().unwrap();
    assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
    for _ in 0..6 {
        be.rmsnorm(x.as_ref(), nw, xn.as_ref(), 1, 16, 1e-5).unwrap();
        be.matvec(redpyre_hal::ops::MatvecKind::F32, gate_w, xn.as_ref(), gate.as_ref(), 32, 16)
            .unwrap();
        be.matvec(redpyre_hal::ops::MatvecKind::F32, up_w, xn.as_ref(), up.as_ref(), 32, 16)
            .unwrap();
        be.swiglu(gate.as_ref(), up.as_ref(), hid.as_ref(), 32).unwrap();
        be.matvec(redpyre_hal::ops::MatvecKind::F32, down_w, hid.as_ref(), out.as_ref(), 16, 32)
            .unwrap();
        let got = out.as_f32_slice().unwrap();
        assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
    }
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
    be.matvec(redpyre_hal::ops::MatvecKind::F32, w, x.as_ref(), gate.as_ref(), 8, 4)
        .unwrap();
    be.matvec(redpyre_hal::ops::MatvecKind::F32, w, x.as_ref(), up.as_ref(), 8, 4)
        .unwrap();
    be.swiglu(gate.as_ref(), up.as_ref(), hid.as_ref(), 8).unwrap();
    let got = hid.as_f32_slice().unwrap();
    assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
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
    assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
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
    assert!(got.iter().all(|v| v.is_finite()));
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
