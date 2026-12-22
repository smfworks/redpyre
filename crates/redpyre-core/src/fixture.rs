//! Deterministic tiny Dense / MoE GGUF fixtures for CI.

use std::path::Path;

use redpyre_formats::writer::GgufWriter;
use redpyre_formats::{GgmlType, GgufValue};

pub struct TinySpec {
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
}

impl TinySpec {
    pub fn dense() -> Self {
        Self {
            n_vocab: 128,
            n_embd: 16,
            n_layer: 2,
            n_head: 4,
            n_head_kv: 2,
            n_ff: 32,
            n_expert: 0,
            n_expert_used: 1,
        }
    }

    pub fn moe() -> Self {
        Self {
            n_vocab: 128,
            n_embd: 16,
            n_layer: 2,
            n_head: 4,
            n_head_kv: 2,
            n_ff: 32,
            n_expert: 4,
            n_expert_used: 2,
        }
    }
}

pub fn write_tiny_gguf(path: &Path, spec: &TinySpec) -> std::io::Result<()> {
    let bytes = tiny_gguf_bytes(spec);
    std::fs::write(path, bytes)
}

/// Tiny Qwen3 GGUF with per-head Q/K RMSNorm weights of length `head_dim`.
pub fn write_tiny_qwen3_gguf(path: &Path, spec: &TinySpec) -> std::io::Result<()> {
    std::fs::write(path, tiny_qwen3_gguf_bytes(spec))
}

pub fn tiny_qwen3_gguf_bytes(spec: &TinySpec) -> Vec<u8> {
    let mut w = GgufWriter::new();
    let arch = if spec.n_expert > 0 {
        "qwen3moe"
    } else {
        "qwen3"
    };
    w.add_meta("general.architecture", GgufValue::String(arch.into()));
    w.add_meta("general.alignment", GgufValue::U32(32));
    w.add_meta(
        format!("{arch}.embedding_length"),
        GgufValue::U32(spec.n_embd as u32),
    );
    w.add_meta(
        format!("{arch}.block_count"),
        GgufValue::U32(spec.n_layer as u32),
    );
    w.add_meta(
        format!("{arch}.attention.head_count"),
        GgufValue::U32(spec.n_head as u32),
    );
    w.add_meta(
        format!("{arch}.attention.head_count_kv"),
        GgufValue::U32(spec.n_head_kv as u32),
    );
    w.add_meta(
        format!("{arch}.feed_forward_length"),
        GgufValue::U32(spec.n_ff as u32),
    );
    w.add_meta(format!("{arch}.context_length"), GgufValue::U32(128));
    w.add_meta(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        GgufValue::F32(1e-5),
    );
    w.add_meta(format!("{arch}.rope.freq_base"), GgufValue::F32(10000.0));
    w.add_meta(
        format!("{arch}.attention.key_length"),
        GgufValue::U32((spec.n_embd / spec.n_head) as u32),
    );
    if spec.n_expert > 0 {
        w.add_meta(
            format!("{arch}.expert_count"),
            GgufValue::U32(spec.n_expert as u32),
        );
        w.add_meta(
            format!("{arch}.expert_used_count"),
            GgufValue::U32(spec.n_expert_used as u32),
        );
    }
    let mut tokens: Vec<GgufValue> = (0..spec.n_vocab)
        .map(|i| GgufValue::String(format!("<{i}>")))
        .collect();
    tokens[0] = GgufValue::String("<unk>".into());
    tokens[1] = GgufValue::String("<s>".into());
    tokens[2] = GgufValue::String("</s>".into());
    for (i, slot) in tokens.iter_mut().enumerate().skip(3) {
        let ch = char::from_u32(i as u32).unwrap_or('?');
        if !ch.is_control() {
            *slot = GgufValue::String(ch.to_string());
        }
    }
    w.add_meta(
        "tokenizer.ggml.model",
        GgufValue::String("redpyre-fixture".into()),
    );
    w.add_meta("tokenizer.ggml.tokens", GgufValue::Array(tokens));
    w.add_meta("tokenizer.ggml.bos_token_id", GgufValue::U32(1));
    w.add_meta("tokenizer.ggml.eos_token_id", GgufValue::U32(2));
    w.add_meta("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));

    let mut rng = Lcg(0xC0FFEE);
    add_f32(
        &mut w,
        "token_embd.weight",
        &[spec.n_embd as u64, spec.n_vocab as u64],
        &mut rng,
        0.02,
    );
    add_norm(&mut w, "output_norm.weight", spec.n_embd);
    add_f32(
        &mut w,
        "output.weight",
        &[spec.n_embd as u64, spec.n_vocab as u64],
        &mut rng,
        0.02,
    );

    let hd = spec.n_embd / spec.n_head;
    for i in 0..spec.n_layer {
        add_norm(&mut w, &format!("blk.{i}.attn_norm.weight"), spec.n_embd);
        add_f32(
            &mut w,
            &format!("blk.{i}.attn_q.weight"),
            &[spec.n_embd as u64, (spec.n_head * hd) as u64],
            &mut rng,
            0.02,
        );
        add_f32(
            &mut w,
            &format!("blk.{i}.attn_k.weight"),
            &[spec.n_embd as u64, (spec.n_head_kv * hd) as u64],
            &mut rng,
            0.02,
        );
        add_f32(
            &mut w,
            &format!("blk.{i}.attn_v.weight"),
            &[spec.n_embd as u64, (spec.n_head_kv * hd) as u64],
            &mut rng,
            0.02,
        );
        add_f32(
            &mut w,
            &format!("blk.{i}.attn_output.weight"),
            &[(spec.n_head * hd) as u64, spec.n_embd as u64],
            &mut rng,
            0.02,
        );
        add_norm(&mut w, &format!("blk.{i}.attn_q_norm.weight"), hd);
        add_norm(&mut w, &format!("blk.{i}.attn_k_norm.weight"), hd);
        add_norm(&mut w, &format!("blk.{i}.ffn_norm.weight"), spec.n_embd);
        if spec.n_expert == 0 {
            add_f32(
                &mut w,
                &format!("blk.{i}.ffn_gate.weight"),
                &[spec.n_embd as u64, spec.n_ff as u64],
                &mut rng,
                0.02,
            );
            add_f32(
                &mut w,
                &format!("blk.{i}.ffn_up.weight"),
                &[spec.n_embd as u64, spec.n_ff as u64],
                &mut rng,
                0.02,
            );
            add_f32(
                &mut w,
                &format!("blk.{i}.ffn_down.weight"),
                &[spec.n_ff as u64, spec.n_embd as u64],
                &mut rng,
                0.02,
            );
        } else {
            add_f32(
                &mut w,
                &format!("blk.{i}.ffn_gate_inp.weight"),
                &[spec.n_embd as u64, spec.n_expert as u64],
                &mut rng,
                0.02,
            );
            for e in 0..spec.n_expert {
                add_f32(
                    &mut w,
                    &format!("blk.{i}.ffn_gate.{e}.weight"),
                    &[spec.n_embd as u64, spec.n_ff as u64],
                    &mut rng,
                    0.02,
                );
                add_f32(
                    &mut w,
                    &format!("blk.{i}.ffn_up.{e}.weight"),
                    &[spec.n_embd as u64, spec.n_ff as u64],
                    &mut rng,
                    0.02,
                );
                add_f32(
                    &mut w,
                    &format!("blk.{i}.ffn_down.{e}.weight"),
                    &[spec.n_ff as u64, spec.n_embd as u64],
                    &mut rng,
                    0.02,
                );
            }
        }
    }
    w.to_bytes().expect("qwen3 gguf fixture")
}

pub fn tiny_gguf_bytes(spec: &TinySpec) -> Vec<u8> {
    let mut w = GgufWriter::new();
    let arch = if spec.n_expert > 0 {
        "qwen2moe"
    } else {
        "llama"
    };
    w.add_meta("general.architecture", GgufValue::String(arch.into()));
    w.add_meta("general.alignment", GgufValue::U32(32));
    w.add_meta(
        format!("{arch}.embedding_length"),
        GgufValue::U32(spec.n_embd as u32),
    );
    w.add_meta(
        format!("{arch}.block_count"),
        GgufValue::U32(spec.n_layer as u32),
    );
    w.add_meta(
        format!("{arch}.attention.head_count"),
        GgufValue::U32(spec.n_head as u32),
    );
    w.add_meta(
        format!("{arch}.attention.head_count_kv"),
        GgufValue::U32(spec.n_head_kv as u32),
    );
    w.add_meta(
        format!("{arch}.feed_forward_length"),
        GgufValue::U32(spec.n_ff as u32),
    );
    w.add_meta(format!("{arch}.context_length"), GgufValue::U32(128));
    w.add_meta(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        GgufValue::F32(1e-5),
    );
    w.add_meta(format!("{arch}.rope.freq_base"), GgufValue::F32(10000.0));
    if spec.n_expert > 0 {
        w.add_meta(
            format!("{arch}.expert_count"),
            GgufValue::U32(spec.n_expert as u32),
        );
        w.add_meta(
            format!("{arch}.expert_used_count"),
            GgufValue::U32(spec.n_expert_used as u32),
        );
    }
    let mut tokens: Vec<GgufValue> = (0..spec.n_vocab)
        .map(|i| GgufValue::String(format!("<{i}>")))
        .collect();
    tokens[0] = GgufValue::String("<unk>".into());
    tokens[1] = GgufValue::String("<s>".into());
    tokens[2] = GgufValue::String("</s>".into());
    for (i, slot) in tokens.iter_mut().enumerate().skip(3) {
        let ch = char::from_u32(i as u32).unwrap_or('?');
        if !ch.is_control() {
            *slot = GgufValue::String(ch.to_string());
        }
    }
    w.add_meta(
        "tokenizer.ggml.model",
        GgufValue::String("redpyre-fixture".into()),
    );
    w.add_meta("tokenizer.ggml.tokens", GgufValue::Array(tokens));
    w.add_meta("tokenizer.ggml.bos_token_id", GgufValue::U32(1));
    w.add_meta("tokenizer.ggml.eos_token_id", GgufValue::U32(2));
    w.add_meta("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));

    let mut rng = Lcg(0xC0FFEE);
    add_f32(
        &mut w,
        "token_embd.weight",
        &[spec.n_embd as u64, spec.n_vocab as u64],
        &mut rng,
        0.02,
    );
    add_f32(
        &mut w,
        "output_norm.weight",
        &[spec.n_embd as u64],
        &mut rng,
        0.0,
    );
    // RMSNorm weights near 1.
    if let Some(t) = w.tensors.last_mut() {
        fill_ones(&mut t.data);
    }
    add_f32(
        &mut w,
        "output.weight",
        &[spec.n_embd as u64, spec.n_vocab as u64],
        &mut rng,
        0.02,
    );

    let hd = spec.n_embd / spec.n_head;
    for i in 0..spec.n_layer {
        add_norm(&mut w, &format!("blk.{i}.attn_norm.weight"), spec.n_embd);
        add_f32(
            &mut w,
            &format!("blk.{i}.attn_q.weight"),
            &[spec.n_embd as u64, (spec.n_head * hd) as u64],
            &mut rng,
            0.02,
        );
        add_f32(
            &mut w,
            &format!("blk.{i}.attn_k.weight"),
            &[spec.n_embd as u64, (spec.n_head_kv * hd) as u64],
            &mut rng,
            0.02,
        );
        add_f32(
            &mut w,
            &format!("blk.{i}.attn_v.weight"),
            &[spec.n_embd as u64, (spec.n_head_kv * hd) as u64],
            &mut rng,
            0.02,
        );
        add_f32(
            &mut w,
            &format!("blk.{i}.attn_output.weight"),
            &[(spec.n_head * hd) as u64, spec.n_embd as u64],
            &mut rng,
            0.02,
        );
        add_norm(&mut w, &format!("blk.{i}.ffn_norm.weight"), spec.n_embd);
        if spec.n_expert == 0 {
            add_f32(
                &mut w,
                &format!("blk.{i}.ffn_gate.weight"),
                &[spec.n_embd as u64, spec.n_ff as u64],
                &mut rng,
                0.02,
            );
            add_f32(
                &mut w,
                &format!("blk.{i}.ffn_up.weight"),
                &[spec.n_embd as u64, spec.n_ff as u64],
                &mut rng,
                0.02,
            );
            add_f32(
                &mut w,
                &format!("blk.{i}.ffn_down.weight"),
                &[spec.n_ff as u64, spec.n_embd as u64],
                &mut rng,
                0.02,
            );
        } else {
            add_f32(
                &mut w,
                &format!("blk.{i}.ffn_gate_inp.weight"),
                &[spec.n_embd as u64, spec.n_expert as u64],
                &mut rng,
                0.02,
            );
            for e in 0..spec.n_expert {
                add_f32(
                    &mut w,
                    &format!("blk.{i}.ffn_gate.{e}.weight"),
                    &[spec.n_embd as u64, spec.n_ff as u64],
                    &mut rng,
                    0.02,
                );
                add_f32(
                    &mut w,
                    &format!("blk.{i}.ffn_up.{e}.weight"),
                    &[spec.n_embd as u64, spec.n_ff as u64],
                    &mut rng,
                    0.02,
                );
                add_f32(
                    &mut w,
                    &format!("blk.{i}.ffn_down.{e}.weight"),
                    &[spec.n_ff as u64, spec.n_embd as u64],
                    &mut rng,
                    0.02,
                );
            }
        }
    }
    w.to_bytes().expect("gguf fixture")
}

fn add_norm(w: &mut GgufWriter, name: &str, n: usize) {
    let mut data = Vec::new();
    for _ in 0..n {
        data.extend_from_slice(&1.0f32.to_le_bytes());
    }
    w.add_tensor(name, vec![n as u64], GgmlType::F32, data);
}

fn add_f32(w: &mut GgufWriter, name: &str, dims: &[u64], rng: &mut Lcg, scale: f32) {
    let n: usize = dims.iter().product::<u64>() as usize;
    let mut data = Vec::with_capacity(n * 4);
    for _ in 0..n {
        let v = rng.f32() * scale;
        data.extend_from_slice(&v.to_le_bytes());
    }
    w.add_tensor(name, dims.to_vec(), GgmlType::F32, data);
}

fn fill_ones(data: &mut [u8]) {
    for chunk in data.as_chunks_mut::<4>().0 {
        chunk.copy_from_slice(&1.0f32.to_le_bytes());
    }
}

struct Lcg(u64);
impl Lcg {
    fn f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((self.0 >> 33) as u32) as f32 / (u32::MAX as f32);
        u * 2.0 - 1.0
    }
}
