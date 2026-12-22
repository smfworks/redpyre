use redpyre_hal::cpu::CpuBackend;
use redpyre_hal::ops::{AttentionGqa, ComputeBackend, MatvecKind, RopeKind, RopeParams};

fn upload_f32(be: &CpuBackend, vals: &[f32]) -> redpyre_hal::ops::WeightHandle {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    be.upload_weight(&bytes).unwrap()
}

#[test]
fn rmsnorm_unit_weight() {
    let be = CpuBackend::new();
    let x = be.alloc_f32(4).unwrap();
    x.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let y = be.alloc_f32(4).unwrap();
    let w = upload_f32(&be, &[1.0, 1.0, 1.0, 1.0]);
    be.rmsnorm(x.as_ref(), w, y.as_ref(), 1, 4, 1e-6).unwrap();
    let out = y.as_f32_slice().unwrap();
    let rms = ((1.0 + 4.0 + 9.0 + 16.0) / 4.0f32 + 1e-6).sqrt();
    for (i, &v) in out.iter().enumerate() {
        let expect = [1.0, 2.0, 3.0, 4.0][i] / rms;
        assert!((v - expect).abs() < 1e-5);
    }
}

#[test]
fn matvec_f32_identity() {
    let be = CpuBackend::new();
    let wbytes: Vec<u8> = [1.0f32, 0.0, 0.0, 1.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let w = be.upload_weight(&wbytes).unwrap();
    let x = be.alloc_f32(2).unwrap();
    x.write_f32(&[3.0, 4.0]).unwrap();
    let y = be.alloc_f32(2).unwrap();
    be.matvec(MatvecKind::F32, w, x.as_ref(), y.as_ref(), 2, 2)
        .unwrap();
    assert_eq!(y.as_f32_slice().unwrap(), vec![3.0, 4.0]);
}

#[test]
fn swiglu_and_softmax() {
    let be = CpuBackend::new();
    let g = be.alloc_f32(2).unwrap();
    let u = be.alloc_f32(2).unwrap();
    let o = be.alloc_f32(2).unwrap();
    g.write_f32(&[0.0, 1.0]).unwrap();
    u.write_f32(&[2.0, 3.0]).unwrap();
    be.swiglu(g.as_ref(), u.as_ref(), o.as_ref(), 2).unwrap();
    let out = o.as_f32_slice().unwrap();
    assert!((out[0] - 0.0).abs() < 1e-6);
    let silu1 = 1.0 / (1.0 + (-1.0f32).exp());
    assert!((out[1] - silu1 * 3.0).abs() < 1e-5);

    let s = be.alloc_f32(3).unwrap();
    s.write_f32(&[1.0, 2.0, 3.0]).unwrap();
    be.softmax(s.as_ref(), 1, 3).unwrap();
    let p = s.as_f32_slice().unwrap();
    let sum: f32 = p.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);
}

#[test]
fn rope_and_attention_decode() {
    let be = CpuBackend::new();
    let q = be.alloc_f32(4).unwrap();
    let k = be.alloc_f32(4).unwrap();
    q.write_f32(&[1.0, 0.0, 0.0, 1.0]).unwrap();
    k.write_f32(&[1.0, 0.0, 0.0, 1.0]).unwrap();
    be.rope(
        q.as_ref(),
        k.as_ref(),
        RopeParams {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 4,
            pos: 0,
            theta: 10000.0,
            n_tokens: 1,
            kind: RopeKind::Interleaved,
        },
    )
    .unwrap();

    let k_cache = be.alloc_f32(8).unwrap();
    let v_cache = be.alloc_f32(8).unwrap();
    let v = be.alloc_f32(4).unwrap();
    v.write_f32(&[0.5, 0.5, 0.5, 0.5]).unwrap();
    be.write_kv(
        k.as_ref(),
        v.as_ref(),
        k_cache.as_ref(),
        v_cache.as_ref(),
        redpyre_hal::ops::KvLayout {
            n_kv_heads: 1,
            head_dim: 4,
            pos: 0,
            n_tokens: 1,
            max_seq: 2,
        },
    )
    .unwrap();
    let out = be.alloc_f32(4).unwrap();
    be.attention_gqa(
        q.as_ref(),
        k_cache.as_ref(),
        v_cache.as_ref(),
        out.as_ref(),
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
    let o = out.as_f32_slice().unwrap();
    for v in o {
        assert!((v - 0.5).abs() < 1e-5);
    }
}

#[test]
fn neox_rope_differs_from_interleaved() {
    let be = CpuBackend::new();
    let q1 = be.alloc_f32(4).unwrap();
    let k1 = be.alloc_f32(4).unwrap();
    let q2 = be.alloc_f32(4).unwrap();
    let k2 = be.alloc_f32(4).unwrap();
    let init = [1.0, 0.0, 0.0, 1.0];
    q1.write_f32(&init).unwrap();
    k1.write_f32(&init).unwrap();
    q2.write_f32(&init).unwrap();
    k2.write_f32(&init).unwrap();
    let base = RopeParams {
        n_heads: 1,
        n_kv_heads: 1,
        head_dim: 4,
        pos: 1,
        theta: 10000.0,
        n_tokens: 1,
        kind: RopeKind::Interleaved,
    };
    be.rope(q1.as_ref(), k1.as_ref(), base).unwrap();
    be.rope(
        q2.as_ref(),
        k2.as_ref(),
        RopeParams {
            kind: RopeKind::Neox,
            ..base
        },
    )
    .unwrap();
    let interleaved = q1.as_f32_slice().unwrap();
    let neox = q2.as_f32_slice().unwrap();
    assert_ne!(interleaved, neox);

    // NeoX pairs (x[i], x[i + head_dim/2]). For head_dim=4, pos=1, theta=10000,
    // x=[1, 0, 0, 1]:
    //   i=0: angle=1, pair (1, 0) -> (cos(1), sin(1))
    //   i=1: angle=0.01, pair (0, 1) -> (-sin(0.01), cos(0.01))
    let (s0, c0) = 1.0f32.sin_cos();
    let (s1, c1) = 0.01f32.sin_cos();
    let expected = [c0, -s1, s0, c1];
    for i in 0..4 {
        assert!(
            (neox[i] - expected[i]).abs() < 1e-5,
            "neox[{i}]={} expected {}",
            neox[i],
            expected[i]
        );
    }
}
