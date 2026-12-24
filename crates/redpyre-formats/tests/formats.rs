use std::collections::BTreeMap;
use std::io::Write;

use redpyre_formats::dequant_mxfp4;
use redpyre_formats::quant::{
    pack_q5_k_block, pack_q6_k_block, quantize_mxfp4, quantize_q4_k, quantize_q5_k, quantize_q6_k,
    quantize_q8_0,
};
use redpyre_formats::writer::{write_safetensors, GgufWriter};
use redpyre_formats::{
    dequant_q4_k, dequant_q5_k, dequant_q6_k, dequant_q8_0, GgmlType, GgufFile, GgufValue,
    SafetensorsArchive, SafetensorsFile, Q4K_BLOCK_BYTES, Q5K_BLOCK_BYTES, Q6K_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES,
};

fn write_temp(bytes: &[u8], suffix: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("redpyre-fmt-{}-{suffix}", std::process::id()));
    let mut f = std::fs::File::create(&path).unwrap();
    f.write_all(bytes).unwrap();
    path
}

#[test]
fn gguf_v3_parses_header_metadata_and_tensors() {
    let mut w = GgufWriter::new();
    w.add_meta("general.architecture", GgufValue::String("llama".into()));
    w.add_meta("general.alignment", GgufValue::U32(32));
    w.add_meta("llama.block_count", GgufValue::U32(2));
    w.add_meta(
        "tokenizer.ggml.tokens",
        GgufValue::Array(vec![
            GgufValue::String("<s>".into()),
            GgufValue::String("hello".into()),
        ]),
    );
    let weights: Vec<f32> = (0..8).map(|i| i as f32 * 0.5).collect();
    let mut data = Vec::new();
    for v in &weights {
        data.extend_from_slice(&v.to_le_bytes());
    }
    w.add_tensor("token_embd.weight", vec![4, 2], GgmlType::F32, data);

    let bytes = w.to_bytes().unwrap();
    let gguf = GgufFile::from_bytes(&bytes).unwrap();
    assert_eq!(gguf.version, 3);
    assert_eq!(gguf.architecture(), "llama");
    assert_eq!(gguf.metadata_u64("llama.block_count"), Some(2));
    let tokens = gguf
        .metadata
        .get("tokenizer.ggml.tokens")
        .unwrap()
        .as_string_array()
        .unwrap();
    assert_eq!(tokens, vec!["<s>", "hello"]);
    let t = gguf.tensor("token_embd.weight").unwrap();
    assert_eq!(t.dims, vec![4, 2]);
    assert_eq!(t.dtype, GgmlType::F32);
    let deq = gguf.dequantize("token_embd.weight").unwrap();
    assert_eq!(deq, weights);
}

#[test]
fn q8_0_dequant_matches_known_block() {
    // scale = 0.5, qs = [0, 1, 2, ..., 31] interpreted as i8
    let mut block = Vec::new();
    block.extend_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
    for i in 0..32u8 {
        block.push(i);
    }
    assert_eq!(block.len(), Q8_0_BLOCK_BYTES);
    let out = dequant_q8_0(&block, 32).unwrap();
    for (i, &v) in out.iter().enumerate() {
        assert!((v - 0.5 * i as f32).abs() < 1e-6);
    }
}

#[test]
fn q8_0_roundtrip_quantize() {
    let values: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
    let packed = quantize_q8_0(&values).unwrap();
    let out = dequant_q8_0(&packed, 64).unwrap();
    for (a, b) in values.iter().zip(out.iter()) {
        assert!((a - b).abs() < 0.05, "{a} vs {b}");
    }
}

#[test]
fn q4_k_dequant_zero_block_is_zero() {
    let block = vec![0u8; Q4K_BLOCK_BYTES];
    let out = dequant_q4_k(&block, 256).unwrap();
    assert!(out.iter().all(|v| *v == 0.0));
}

#[test]
fn q4_k_roundtrip_quantize() {
    let values: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.02).collect();
    let packed = quantize_q4_k(&values).unwrap();
    assert_eq!(packed.len(), Q4K_BLOCK_BYTES);
    let out = dequant_q4_k(&packed, 256).unwrap();
    let mut max_err = 0.0f32;
    for (a, b) in values.iter().zip(out.iter()) {
        max_err = max_err.max((a - b).abs());
    }
    assert!(max_err < 0.15, "Q4_K max abs err {max_err}");
}

#[test]
fn gguf_q8_and_q4k_tensors_dequant() {
    let q8_vals: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
    let q4_vals: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 - 1.0).collect();
    let mut w = GgufWriter::new();
    w.add_meta("general.architecture", GgufValue::String("llama".into()));
    w.add_tensor(
        "q8.weight",
        vec![32, 1],
        GgmlType::Q8_0,
        quantize_q8_0(&q8_vals).unwrap(),
    );
    w.add_tensor(
        "q4.weight",
        vec![256, 1],
        GgmlType::Q4K,
        quantize_q4_k(&q4_vals).unwrap(),
    );
    let gguf = GgufFile::from_bytes(&w.to_bytes().unwrap()).unwrap();
    let d8 = gguf.dequantize("q8.weight").unwrap();
    let d4 = gguf.dequantize("q4.weight").unwrap();
    assert_eq!(d8.len(), 32);
    assert_eq!(d4.len(), 256);
    for (a, b) in q8_vals.iter().zip(d8.iter()) {
        assert!((a - b).abs() < 0.05);
    }
}

#[test]
fn safetensors_zero_copy_f32_f16_bf16() {
    let f32_vals = [1.0f32, -2.0, 3.5, 0.25];
    let mut f32_bytes = Vec::new();
    for v in f32_vals {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let f16_vals = [0.5f32, 1.5];
    let mut f16_bytes = Vec::new();
    for v in f16_vals {
        f16_bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
    }
    let bf16_vals = [2.0f32, -4.0];
    let mut bf16_bytes = Vec::new();
    for v in bf16_vals {
        bf16_bytes.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
    }

    let mut map = BTreeMap::new();
    map.insert(
        "a.f32".into(),
        ("F32".into(), vec![2, 2], f32_bytes.clone()),
    );
    map.insert("b.f16".into(), ("F16".into(), vec![2], f16_bytes));
    map.insert("c.bf16".into(), ("BF16".into(), vec![2], bf16_bytes));
    let bytes = write_safetensors(&map);
    let path = write_temp(&bytes, "model.safetensors");
    let st = SafetensorsFile::open(&path).unwrap();
    let view = st.tensor_bytes("a.f32").unwrap();
    assert_eq!(view, f32_bytes.as_slice());
    let deq = st.dequantize("a.f32").unwrap();
    assert_eq!(deq, f32_vals);
    let f16 = st.dequantize("b.f16").unwrap();
    assert!((f16[0] - 0.5).abs() < 1e-3);
    let bf = st.dequantize("c.bf16").unwrap();
    assert!((bf[1] + 4.0).abs() < 1e-2);
    let _ = std::fs::remove_file(path);
}

fn qk_scale_min_ref(scales: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

#[test]
fn q5_k_dequant_matches_reference_math() {
    let d = 0.5f32;
    let dmin = 0.25f32;
    let mut scales = [0u8; 12];
    // j=0..3: sc in low 6 bits of scales[j], min in scales[j+4]
    scales[0] = 7;
    scales[1] = 11;
    scales[4] = 3;
    scales[5] = 5;
    scales[2] = 9;
    scales[3] = 13;
    scales[6] = 2;
    scales[7] = 4;
    // j=4..7 packed into high bits / scales[8..]
    scales[8] = 0x21; // sc=1, min=2 for j=4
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
    let block = pack_q5_k_block(d, dmin, &scales, &qh, &qs);
    assert_eq!(block.len(), Q5K_BLOCK_BYTES);
    let out = dequant_q5_k(&block, 256).unwrap();

    let d = half::f16::from_f32(d).to_f32();
    let dmin = half::f16::from_f32(dmin).to_f32();
    let mut u1 = 1u8;
    let mut u2 = 2u8;
    let mut is = 0usize;
    let mut qoff = 0usize;
    for group in 0..4 {
        let (sc1, m1) = qk_scale_min_ref(&scales, is);
        let (sc2, m2) = qk_scale_min_ref(&scales, is + 1);
        for l in 0..32 {
            let hi1 = if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
            let hi2 = if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
            let e1 =
                d * f32::from(sc1) * (f32::from(qs[qoff + l] & 0x0F) + hi1) - dmin * f32::from(m1);
            let e2 =
                d * f32::from(sc2) * (f32::from(qs[qoff + l] >> 4) + hi2) - dmin * f32::from(m2);
            let i1 = group * 64 + l;
            let i2 = group * 64 + 32 + l;
            assert!((out[i1] - e1).abs() < 1e-5, "q5 {i1}: {} vs {e1}", out[i1]);
            assert!((out[i2] - e2).abs() < 1e-5, "q5 {i2}: {} vs {e2}", out[i2]);
        }
        qoff += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

#[test]
fn q6_k_dequant_matches_reference_math_with_negative_scales() {
    let mut ql = [0u8; 128];
    let mut qh = [0u8; 64];
    ql.fill(0xA5);
    qh.fill(0x1B);
    let scales: [i8; 16] = [3, -2, 5, -7, 1, -4, 8, -1, 2, -3, 6, -8, 4, -5, 7, -6];
    let d = 0.125f32;
    let block = pack_q6_k_block(&ql, &qh, &scales, d);
    assert_eq!(block.len(), Q6K_BLOCK_BYTES);
    let out = dequant_q6_k(&block, 256).unwrap();
    let d = half::f16::from_f32(d).to_f32();
    for half in 0..2 {
        for l in 0..32 {
            let is = l / 16;
            let qh_l = qh[half * 32 + l];
            let ql0 = ql[half * 64 + l];
            let ql1 = ql[half * 64 + l + 32];
            let q1 = i32::from((ql0 & 0x0F) | ((qh_l & 3) << 4)) - 32;
            let q2 = i32::from((ql1 & 0x0F) | (((qh_l >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((ql0 >> 4) | (((qh_l >> 4) & 3) << 4)) - 32;
            let q4 = i32::from((ql1 >> 4) | (((qh_l >> 6) & 3) << 4)) - 32;
            let sc = &scales[half * 8..];
            let y0 = half * 128;
            let e = [
                d * f32::from(sc[is]) * q1 as f32,
                d * f32::from(sc[is + 2]) * q2 as f32,
                d * f32::from(sc[is + 4]) * q3 as f32,
                d * f32::from(sc[is + 6]) * q4 as f32,
            ];
            let idx = [y0 + l, y0 + l + 32, y0 + l + 64, y0 + l + 96];
            for k in 0..4 {
                assert!(
                    (out[idx[k]] - e[k]).abs() < 1e-5,
                    "q6 {}: {} vs {}",
                    idx[k],
                    out[idx[k]],
                    e[k]
                );
            }
        }
    }
}

#[test]
fn q5_k_and_q6_k_roundtrip_quantize() {
    let q5_vals: Vec<f32> = (0..256).map(|i| ((i as f32) - 80.0) * 0.03).collect();
    let packed5 = quantize_q5_k(&q5_vals).unwrap();
    assert_eq!(packed5.len(), Q5K_BLOCK_BYTES);
    let out5 = dequant_q5_k(&packed5, 256).unwrap();
    let max5 = q5_vals
        .iter()
        .zip(out5.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max5 < 0.2, "Q5_K max abs err {max5}");

    let q6_vals: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.02).collect();
    let packed6 = quantize_q6_k(&q6_vals).unwrap();
    assert_eq!(packed6.len(), Q6K_BLOCK_BYTES);
    let out6 = dequant_q6_k(&packed6, 256).unwrap();
    let max6 = q6_vals
        .iter()
        .zip(out6.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max6 < 0.15, "Q6_K max abs err {max6}");
}

#[test]
fn sharded_safetensors_rejects_path_traversal() {
    let dir = std::env::temp_dir().join(format!("redpyre-shard-trav-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"w":"../escape.safetensors"}}"#,
    )
    .unwrap();
    let err = match SafetensorsArchive::open_dir(&dir) {
        Err(e) => e,
        Ok(_) => panic!("expected path-traversal rejection"),
    };
    let msg = err.to_string();
    assert!(
        msg.contains("path traversal") || msg.contains("rejected"),
        "{msg}"
    );
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"w":"/tmp/abs.safetensors"}}"#,
    )
    .unwrap();
    let err = match SafetensorsArchive::open_dir(&dir) {
        Err(e) => e,
        Ok(_) => panic!("expected absolute-path rejection"),
    };
    let msg = err.to_string();
    assert!(msg.contains("absolute"), "{msg}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mxfp4_roundtrip_matches_codebook() {
    let mut vals = vec![0.0f32; 32];
    for (i, v) in vals.iter_mut().enumerate() {
        *v = (i as f32 - 16.0) * 0.25;
    }
    let packed = quantize_mxfp4(&vals).unwrap();
    assert_eq!(packed.len(), 17);
    let back = dequant_mxfp4(&packed, 32).unwrap();
    assert_eq!(back.len(), 32);
    // Zero stays near zero; signs of large values survive.
    assert!(back[16].abs() < 0.2);
    assert!(back[0] < 0.0);
    assert!(back[31] > 0.0);
}

#[test]
fn mxfp4_e8m0_and_codebook_are_exact() {
    use redpyre_formats::quant::{e8m0_to_fp32_half, KVALUES_MXFP4};
    assert_eq!(e8m0_to_fp32_half(0), f32::from_bits(0x0020_0000));
    assert_eq!(e8m0_to_fp32_half(1), f32::from_bits(0x0040_0000));
    assert_eq!(e8m0_to_fp32_half(2), f32::from_bits(1 << 23));
    assert_eq!(e8m0_to_fp32_half(127), f32::from_bits(126 << 23));
    assert_eq!(
        KVALUES_MXFP4,
        [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
    );
    // One block: scale e=127 (0.5) and nibble 7 -> 12 * 0.5 = 6.
    let mut block = vec![0u8; 17];
    block[0] = 127;
    block[1] = 0x07;
    let back = dequant_mxfp4(&block, 32).unwrap();
    assert_eq!(back[0], 6.0);
    assert_eq!(back[16], 0.0);
}
