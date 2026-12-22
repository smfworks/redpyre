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
fn attention_rejects_context_past_limit() {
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
    let limit = be.max_attention_context();
    let cache = be.alloc_f32((limit + 1) * 4).unwrap();
    let out = be.alloc_f32(4).unwrap();
    let err = be.attention_gqa(
        q.as_ref(),
        cache.as_ref(),
        cache.as_ref(),
        out.as_ref(),
        redpyre_hal::ops::AttentionGqa {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 4,
            seq_len: limit + 1,
            n_tokens: 1,
            pos0: limit,
        },
    );
    assert!(err.is_err());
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
