use std::collections::BTreeMap;
use std::io::Write;

use redpyre_formats::quant::{quantize_q4_k, quantize_q8_0};
use redpyre_formats::writer::{write_safetensors, GgufWriter};
use redpyre_formats::{
    dequant_q4_k, dequant_q8_0, GgmlType, GgufFile, GgufValue, SafetensorsFile, Q4K_BLOCK_BYTES,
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
