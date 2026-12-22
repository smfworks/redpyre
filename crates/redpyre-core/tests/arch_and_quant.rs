use redpyre_core::fixture::{write_tiny_gguf, TinySpec};
use redpyre_core::model::{LoadedModel, Runtime};
use redpyre_formats::quant::{quantize_q4_k, quantize_q8_0};
use redpyre_formats::writer::GgufWriter;
use redpyre_formats::{GgmlType, GgufFile, GgufValue};
use redpyre_hal::cpu_backend;
use redpyre_hal::ops::RopeKind;

fn temp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("redpyre-arch-{}-{name}", std::process::id()))
}

#[test]
fn llama_and_qwen_select_different_rope() {
    let dense = temp("llama.gguf");
    write_tiny_gguf(&dense, &TinySpec::dense()).unwrap();
    let moe = temp("qwen.gguf");
    write_tiny_gguf(&moe, &TinySpec::moe()).unwrap();
    let a = LoadedModel::load(&dense).unwrap();
    let b = LoadedModel::load(&moe).unwrap();
    assert_eq!(a.config.rope_kind, RopeKind::Interleaved);
    assert_eq!(b.config.rope_kind, RopeKind::Neox);
    let _ = std::fs::remove_file(dense);
    let _ = std::fs::remove_file(moe);
}

fn with_qkv_bias(src: &std::path::Path, dst: &std::path::Path, spec: &TinySpec) {
    let g = GgufFile::open(src).unwrap();
    let mut w = GgufWriter::new();
    for (k, v) in &g.metadata {
        w.add_meta(k.clone(), v.clone());
    }
    for t in &g.tensors {
        w.add_tensor(
            t.name.clone(),
            t.dims.clone(),
            t.dtype,
            g.tensor_data(t).unwrap().to_vec(),
        );
    }
    let hd = spec.n_embd / spec.n_head;
    let q_n = spec.n_head * hd;
    let kv_n = spec.n_head_kv * hd;
    for i in 0..spec.n_layer {
        w.add_tensor(
            format!("blk.{i}.attn_q.bias"),
            vec![q_n as u64],
            GgmlType::F32,
            bias_bytes(q_n, 0.35),
        );
        w.add_tensor(
            format!("blk.{i}.attn_k.bias"),
            vec![kv_n as u64],
            GgmlType::F32,
            bias_bytes(kv_n, -0.2),
        );
        w.add_tensor(
            format!("blk.{i}.attn_v.bias"),
            vec![kv_n as u64],
            GgmlType::F32,
            bias_bytes(kv_n, 0.15),
        );
    }
    std::fs::write(dst, w.to_bytes().unwrap()).unwrap();
}

fn bias_bytes(n: usize, value: f32) -> Vec<u8> {
    let mut data = Vec::with_capacity(n * 4);
    for _ in 0..n {
        data.extend_from_slice(&value.to_le_bytes());
    }
    data
}

#[test]
fn qwen_qkv_bias_changes_logits() {
    let spec = TinySpec::moe();
    let base_path = temp("bias-base.gguf");
    let biased_path = temp("bias-on.gguf");
    write_tiny_gguf(&base_path, &spec).unwrap();
    with_qkv_bias(&base_path, &biased_path, &spec);

    let be = cpu_backend();
    let mut without_rt =
        Runtime::new(be.clone(), LoadedModel::load(&base_path).unwrap(), 32).unwrap();
    let without = without_rt.forward_token(5).unwrap();
    drop(without_rt);

    let biased = LoadedModel::load(&biased_path).unwrap();
    assert!(biased.layers[0].bq.is_some());
    assert!(biased.layers[0].bk.is_some());
    assert!(biased.layers[0].bv.is_some());
    let mut with_rt = Runtime::new(be, biased, 32).unwrap();
    let with = with_rt.forward_token(5).unwrap();

    assert_eq!(without.len(), with.len());
    let max_diff = without
        .iter()
        .zip(with.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-4,
        "non-zero Q/K/V bias should change logits, max diff {max_diff}"
    );
    let _ = std::fs::remove_file(base_path);
    let _ = std::fs::remove_file(biased_path);
}

fn rewrite_f32_as(path: &std::path::Path, dtype: GgmlType) {
    let g = GgufFile::open(path).unwrap();
    let mut w = GgufWriter::new();
    for (k, v) in &g.metadata {
        w.add_meta(k.clone(), v.clone());
    }
    for t in &g.tensors {
        let data = g.tensor_data(t).unwrap();
        if t.dtype == GgmlType::F32
            && t.n_elements() % dtype.block_size() == 0
            && dtype != GgmlType::F32
        {
            let vals = redpyre_formats::dequant_f32(data, t.n_elements()).unwrap();
            let packed = match dtype {
                GgmlType::Q8_0 => quantize_q8_0(&vals).unwrap(),
                GgmlType::Q4K => quantize_q4_k(&vals).unwrap(),
                GgmlType::F16 => vals
                    .iter()
                    .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                    .collect(),
                _ => data.to_vec(),
            };
            let use_dtype = if dtype == GgmlType::Q4K && t.n_elements() % 256 != 0 {
                w.add_tensor(t.name.clone(), t.dims.clone(), GgmlType::F32, data.to_vec());
                continue;
            } else {
                dtype
            };
            w.add_tensor(t.name.clone(), t.dims.clone(), use_dtype, packed);
        } else {
            w.add_tensor(t.name.clone(), t.dims.clone(), t.dtype, data.to_vec());
        }
    }
    std::fs::write(path, w.to_bytes().unwrap()).unwrap();
}

#[test]
fn quantized_forwards_are_finite() {
    for (name, dtype) in [
        ("f16", GgmlType::F16),
        ("q8", GgmlType::Q8_0),
        ("q4k", GgmlType::Q4K),
    ] {
        let path = temp(&format!("{name}.gguf"));
        write_tiny_gguf(&path, &TinySpec::dense()).unwrap();
        rewrite_f32_as(&path, dtype);
        let model = LoadedModel::load(&path).unwrap();
        let mut rt = Runtime::new(cpu_backend(), model, 32).unwrap();
        let mut logits = Vec::new();
        for tok in [3u32, 4, 5, 6] {
            logits = rt.forward_token(tok).unwrap();
        }
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "{name} produced non-finite logits"
        );
        let _ = std::fs::remove_file(path);
    }
}

#[test]
fn packed_moe_layout_loads() {
    let path = temp("packed.gguf");
    let spec = TinySpec::moe();
    write_tiny_gguf(&path, &spec).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let mut w = GgufWriter::new();
    for (k, v) in &g.metadata {
        w.add_meta(k.clone(), v.clone());
    }
    // Pack per-expert F32 tensors into ffn_*_exps.
    for i in 0..spec.n_layer {
        for kind in ["gate", "up", "down"] {
            let mut packed = Vec::new();
            let mut dims = None;
            for e in 0..spec.n_expert {
                let name = format!("blk.{i}.ffn_{kind}.{e}.weight");
                let t = g.tensor(&name).unwrap();
                packed.extend_from_slice(g.tensor_data(t).unwrap());
                dims = Some(t.dims.clone());
            }
            let mut d = dims.unwrap();
            d.push(spec.n_expert as u64);
            w.add_tensor(
                format!("blk.{i}.ffn_{kind}_exps.weight"),
                d,
                GgmlType::F32,
                packed,
            );
        }
    }
    for t in &g.tensors {
        if t.name.contains(".ffn_gate.")
            || t.name.contains(".ffn_up.")
            || t.name.contains(".ffn_down.")
        {
            continue;
        }
        w.add_tensor(
            t.name.clone(),
            t.dims.clone(),
            t.dtype,
            g.tensor_data(t).unwrap().to_vec(),
        );
    }
    std::fs::write(&path, w.to_bytes().unwrap()).unwrap();
    let model = LoadedModel::load(&path).unwrap();
    assert_eq!(model.layers[0].experts_gate.len(), spec.n_expert);
    let mut rt = Runtime::new(cpu_backend(), model, 16).unwrap();
    let logits = rt.forward_token(4).unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
    let _ = std::fs::remove_file(path);
}

#[allow(dead_code)]
fn _keep_gguf_value() {
    let _ = GgufValue::U32(0);
}
