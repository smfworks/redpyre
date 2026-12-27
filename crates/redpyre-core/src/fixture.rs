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

/// Tiny NemoChonk GGUF covering GDP, sparse MQA, latent MoE, dense ReLU², and
/// 3-stream hyper-connections. Dimensions satisfy llama.cpp's nemochonk checks
/// (`ssm.state_size = 128`, inner = 64 × groups, conv = 4, hc = 3).
pub fn write_tiny_nemochonk_gguf(path: &Path) -> std::io::Result<()> {
    std::fs::write(path, tiny_nemochonk_gguf_bytes())
}

pub fn tiny_nemochonk_gguf_bytes() -> Vec<u8> {
    tiny_nemochonk_gguf_bytes_decay(0.0)
}

/// Same tiny graph, with expert matrices stored as BF16 so bind expands them to F32.
pub fn tiny_nemochonk_gguf_bytes_bf16_experts() -> Vec<u8> {
    tiny_nemochonk_gguf_bytes_ex(0.0, ExpertStore::Bf16)
}

/// Same values as the BF16 expert fixture, stored as F32. Used as the stride reference.
pub fn tiny_nemochonk_gguf_bytes_f32_experts() -> Vec<u8> {
    tiny_nemochonk_gguf_bytes_ex(0.0, ExpertStore::F32)
}

pub fn tiny_nemochonk_gguf_bytes_decay(decay_min: f32) -> Vec<u8> {
    tiny_nemochonk_gguf_bytes_ex(decay_min, ExpertStore::Mxfp4)
}

/// Tiny fixture whose sparse indexer keeps more than 256 keys.
pub fn tiny_nemochonk_gguf_bytes_top_k(top_k: u32) -> Vec<u8> {
    tiny_nemochonk_gguf_bytes_ex_top(0.0, ExpertStore::Mxfp4, top_k)
}

#[derive(Clone, Copy)]
enum ExpertStore {
    Mxfp4,
    Bf16,
    F32,
}

fn tiny_nemochonk_gguf_bytes_ex(decay_min: f32, experts: ExpertStore) -> Vec<u8> {
    tiny_nemochonk_gguf_bytes_ex_top(decay_min, experts, 4)
}

/// Tiny NemoChonk GGUF whose vocab includes every GPT-2 byte piece for HTTP chat tests.
pub fn write_tiny_nemochonk_http_gguf(path: &Path) -> std::io::Result<()> {
    std::fs::write(
        path,
        tiny_nemochonk_gguf_bytes_ex_vocab(0.0, ExpertStore::Mxfp4, 4, 259),
    )
}

fn tiny_nemochonk_gguf_bytes_ex_top(decay_min: f32, experts: ExpertStore, idx_top: u32) -> Vec<u8> {
    tiny_nemochonk_gguf_bytes_ex_vocab(decay_min, experts, idx_top, 128)
}

fn tiny_nemochonk_gguf_bytes_ex_vocab(
    decay_min: f32,
    experts: ExpertStore,
    idx_top: u32,
    n_vocab: usize,
) -> Vec<u8> {
    let n_embd = 128usize;
    let n_layer = 4usize;
    let n_head = 2usize;
    let attn_dim = 32usize;
    let ssm_heads = 2usize;
    let ssm_state = 128usize;
    let ssm_inner = 128usize;
    let conv_k = 4usize;
    let hc = 3usize;
    let n_expert = 4usize;
    let n_used = 2usize;
    let latent = 32usize;
    let exp_ff = 32usize;
    let dense_ff = 64usize;
    let idx_heads = 2usize;
    let idx_dim = 16usize;
    let idx_top = idx_top as usize;
    // layer kinds: 0 GDP+dense, 1 MQA+MoE, 2 GDP+MoE, 3 MQA+dense
    let kv = [0u32, 1, 0, 1];
    let n_ff = [dense_ff as u32, 0, 0, dense_ff as u32];
    let n_ff_exp = [0u32, exp_ff as u32, exp_ff as u32, 0];

    let mut w = GgufWriter::new();
    w.add_meta(
        "general.architecture",
        GgufValue::String("nemochonk".into()),
    );
    w.add_meta("general.alignment", GgufValue::U32(32));
    w.add_meta("nemochonk.embedding_length", GgufValue::U32(n_embd as u32));
    w.add_meta("nemochonk.block_count", GgufValue::U32(n_layer as u32));
    w.add_meta("nemochonk.context_length", GgufValue::U32(2048));
    w.add_meta(
        "nemochonk.attention.head_count",
        GgufValue::U32(n_head as u32),
    );
    w.add_meta(
        "nemochonk.attention.head_count_kv",
        GgufValue::Array(kv.iter().map(|v| GgufValue::U32(*v)).collect()),
    );
    w.add_meta(
        "nemochonk.feed_forward_length",
        GgufValue::Array(n_ff.iter().map(|v| GgufValue::U32(*v)).collect()),
    );
    w.add_meta(
        "nemochonk.expert_feed_forward_length",
        GgufValue::Array(n_ff_exp.iter().map(|v| GgufValue::U32(*v)).collect()),
    );
    w.add_meta(
        "nemochonk.attention.key_length",
        GgufValue::U32(attn_dim as u32),
    );
    w.add_meta(
        "nemochonk.attention.value_length",
        GgufValue::U32(attn_dim as u32),
    );
    w.add_meta(
        "nemochonk.attention.layer_norm_rms_epsilon",
        GgufValue::F32(1e-5),
    );
    w.add_meta(
        "nemochonk.attention.layer_norm_epsilon",
        GgufValue::F32(1e-6),
    );
    w.add_meta("nemochonk.expert_count", GgufValue::U32(n_expert as u32));
    w.add_meta("nemochonk.expert_used_count", GgufValue::U32(n_used as u32));
    w.add_meta("nemochonk.expert_shared_count", GgufValue::U32(1));
    w.add_meta("nemochonk.expert_weights_scale", GgufValue::F32(3.16));
    w.add_meta("nemochonk.expert_weights_norm", GgufValue::Bool(true));
    w.add_meta("nemochonk.expert_gating_func", GgufValue::U32(2));
    w.add_meta("nemochonk.moe_latent_size", GgufValue::U32(latent as u32));
    w.add_meta(
        "nemochonk.attention.indexer.head_count",
        GgufValue::U32(idx_heads as u32),
    );
    w.add_meta(
        "nemochonk.attention.indexer.key_length",
        GgufValue::U32(idx_dim as u32),
    );
    w.add_meta(
        "nemochonk.attention.indexer.top_k",
        GgufValue::U32(idx_top as u32),
    );
    w.add_meta("nemochonk.ssm.conv_kernel", GgufValue::U32(conv_k as u32));
    w.add_meta(
        "nemochonk.ssm.group_count",
        GgufValue::U32(ssm_heads as u32),
    );
    w.add_meta("nemochonk.ssm.state_size", GgufValue::U32(ssm_state as u32));
    w.add_meta(
        "nemochonk.ssm.time_step_rank",
        GgufValue::U32(ssm_heads as u32),
    );
    w.add_meta("nemochonk.ssm.inner_size", GgufValue::U32(ssm_inner as u32));
    w.add_meta("nemochonk.ssm.decay_min", GgufValue::F32(decay_min));
    w.add_meta(
        "nemochonk.router_bias_space",
        GgufValue::String("score".into()),
    );
    w.add_meta(
        "nemochonk.hyper_connection.count",
        GgufValue::U32(hc as u32),
    );
    w.add_meta("nemochonk.vocab_size", GgufValue::U32(n_vocab as u32));

    let (byte_encoder, _) = crate::tokenizer::gpt2_bytes_for_fixture();
    let mut tokens: Vec<GgufValue> = (0..n_vocab)
        .map(|i| GgufValue::String(format!("<{i}>")))
        .collect();
    tokens[0] = GgufValue::String("<unk>".into());
    tokens[1] = GgufValue::String("<s>".into());
    tokens[2] = GgufValue::String("</s>".into());
    // GPT-2 byte pieces so Tekken encoding can round-trip ASCII fixture prompts.
    for (b, ch) in byte_encoder.iter().enumerate() {
        let id = 3 + b;
        if id < n_vocab {
            tokens[id] = GgufValue::String(ch.to_string());
        }
    }
    w.add_meta("tokenizer.ggml.model", GgufValue::String("gpt2".into()));
    w.add_meta(
        "tokenizer.ggml.pre",
        GgufValue::String("tekken-num3".into()),
    );
    w.add_meta("tokenizer.ggml.tokens", GgufValue::Array(tokens));
    // llama.cpp refuses GPT-2/Tekken vocabs that omit the merges key.
    w.add_meta("tokenizer.ggml.merges", GgufValue::Array(Vec::new()));
    let mut token_types = vec![GgufValue::I32(1); n_vocab];
    token_types[0] = GgufValue::I32(3);
    token_types[1] = GgufValue::I32(3);
    token_types[2] = GgufValue::I32(3);
    w.add_meta("tokenizer.ggml.token_type", GgufValue::Array(token_types));
    w.add_meta("tokenizer.ggml.bos_token_id", GgufValue::U32(1));
    w.add_meta("tokenizer.ggml.eos_token_id", GgufValue::U32(2));
    w.add_meta("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));
    w.add_meta(
        "tokenizer.chat_template",
        GgufValue::String("{{ bos_token }}[INST]{{ messages[0].content }}[/INST]".into()),
    );

    let mut rng = Lcg(0xC0FFEE);
    add_q8(
        &mut w,
        "token_embd.weight",
        &[n_embd as u64, n_vocab as u64],
        &mut rng,
        0.05,
    );
    add_norm(&mut w, "output_norm.weight", n_embd);
    add_q8(
        &mut w,
        "output.weight",
        &[n_embd as u64, n_vocab as u64],
        &mut rng,
        0.05,
    );
    add_f32_vals(
        &mut w,
        "hc_head_read.weight",
        &[hc as u64],
        &[0.4, 0.3, 0.3],
    );

    let conv_ch = ssm_heads * (ssm_state + 3 * (ssm_state + ssm_inner / ssm_heads));
    for i in 0..n_layer {
        add_norm(&mut w, &format!("blk.{i}.attn_norm.weight"), n_embd);
        add_f32_vals(
            &mut w,
            &format!("blk.{i}.hc_attn_read.weight"),
            &[hc as u64],
            &[0.5, 0.3, 0.2],
        );
        add_f32_vals(
            &mut w,
            &format!("blk.{i}.hc_attn_write.weight"),
            &[hc as u64],
            &[0.6, 0.5, 0.4],
        );
        add_mix(&mut w, &format!("blk.{i}.hc_attn_mix.weight"), hc);
        let dense = n_ff[i] > 0;
        let moe = n_ff_exp[i] > 0;
        if dense || moe {
            add_norm(&mut w, &format!("blk.{i}.ffn_norm.weight"), n_embd);
            add_f32_vals(
                &mut w,
                &format!("blk.{i}.hc_ffn_read.weight"),
                &[hc as u64],
                &[0.45, 0.35, 0.2],
            );
            add_f32_vals(
                &mut w,
                &format!("blk.{i}.hc_ffn_write.weight"),
                &[hc as u64],
                &[0.55, 0.45, 0.35],
            );
            add_mix(&mut w, &format!("blk.{i}.hc_ffn_mix.weight"), hc);
        }
        if kv[i] == 0 {
            let d = ssm_state * ssm_heads;
            let v = ssm_inner;
            add_q8(
                &mut w,
                &format!("blk.{i}.attn_q.weight"),
                &[n_embd as u64, d as u64],
                &mut rng,
                0.04,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.attn_k.weight"),
                &[n_embd as u64, (d * 3) as u64],
                &mut rng,
                0.04,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.attn_v.weight"),
                &[n_embd as u64, (v * 3) as u64],
                &mut rng,
                0.04,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.attn_output.weight"),
                &[v as u64, n_embd as u64],
                &mut rng,
                0.04,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.attn_gate.weight"),
                &[n_embd as u64, v as u64],
                &mut rng,
                0.04,
            );
            add_f32(
                &mut w,
                &format!("blk.{i}.ssm_conv1d.weight"),
                &[conv_k as u64, conv_ch as u64],
                &mut rng,
                0.1,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.ssm_alpha.weight"),
                &[n_embd as u64, ssm_heads as u64],
                &mut rng,
                0.04,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.ssm_beta.weight"),
                &[n_embd as u64, (ssm_heads * 3) as u64],
                &mut rng,
                0.04,
            );
            add_f32_vals(
                &mut w,
                &format!("blk.{i}.ssm_a.weight"),
                &[ssm_heads as u64],
                &[-0.5, -0.4],
            );
            add_f32_vals(
                &mut w,
                &format!("blk.{i}.ssm_dt.bias"),
                &[ssm_heads as u64],
                &[0.1, 0.05],
            );
            add_norm(&mut w, &format!("blk.{i}.ssm_norm.weight"), ssm_inner);
        } else {
            add_q8(
                &mut w,
                &format!("blk.{i}.attn_q.weight"),
                &[n_embd as u64, (n_head * attn_dim) as u64],
                &mut rng,
                0.04,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.attn_k.weight"),
                &[n_embd as u64, attn_dim as u64],
                &mut rng,
                0.04,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.attn_v.weight"),
                &[n_embd as u64, attn_dim as u64],
                &mut rng,
                0.04,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.attn_output.weight"),
                &[(n_head * attn_dim) as u64, n_embd as u64],
                &mut rng,
                0.04,
            );
            add_norm(&mut w, &format!("blk.{i}.indexer.q_norm.weight"), n_embd);
            add_zeros(&mut w, &format!("blk.{i}.indexer.q_norm.bias"), n_embd);
            add_norm(&mut w, &format!("blk.{i}.indexer.k_norm.weight"), idx_dim);
            add_zeros(&mut w, &format!("blk.{i}.indexer.k_norm.bias"), idx_dim);
            add_q8(
                &mut w,
                &format!("blk.{i}.indexer.attn_q_b.weight"),
                &[n_embd as u64, (idx_heads * idx_dim) as u64],
                &mut rng,
                0.04,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.indexer.attn_k.weight"),
                &[n_embd as u64, idx_dim as u64],
                &mut rng,
                0.04,
            );
            add_bf16(
                &mut w,
                &format!("blk.{i}.indexer.proj.weight"),
                &[n_embd as u64, idx_heads as u64],
                &mut rng,
                0.04,
            );
        }
        if dense {
            add_q8(
                &mut w,
                &format!("blk.{i}.ffn_up.weight"),
                &[n_embd as u64, n_ff[i] as u64],
                &mut rng,
                0.04,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.ffn_down.weight"),
                &[n_ff[i] as u64, n_embd as u64],
                &mut rng,
                0.04,
            );
        }
        if moe {
            add_f32_vals(
                &mut w,
                &format!("blk.{i}.hc_moe_read.weight"),
                &[hc as u64],
                &[0.4, 0.4, 0.2],
            );
            add_norm(&mut w, &format!("blk.{i}.ffn_pre_exp_norm.weight"), n_embd);
            add_f32(
                &mut w,
                &format!("blk.{i}.ffn_gate_inp.weight"),
                &[n_embd as u64, n_expert as u64],
                &mut rng,
                0.05,
            );
            add_f32(
                &mut w,
                &format!("blk.{i}.exp_probs_b.bias"),
                &[n_expert as u64],
                &mut rng,
                0.01,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.ffn_latent_down.weight"),
                &[n_embd as u64, latent as u64],
                &mut rng,
                0.04,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.ffn_latent_up.weight"),
                &[latent as u64, n_embd as u64],
                &mut rng,
                0.04,
            );
            add_norm(&mut w, &format!("blk.{i}.ffn_routed_norm.weight"), latent);
            add_experts(
                &mut w,
                &format!("blk.{i}.ffn_up_exps.weight"),
                &[latent as u64, exp_ff as u64, n_expert as u64],
                &mut rng,
                0.05,
                experts,
            );
            add_experts(
                &mut w,
                &format!("blk.{i}.ffn_down_exps.weight"),
                &[exp_ff as u64, latent as u64, n_expert as u64],
                &mut rng,
                0.05,
                experts,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.ffn_up_shexp.weight"),
                &[n_embd as u64, exp_ff as u64],
                &mut rng,
                0.04,
            );
            add_q8(
                &mut w,
                &format!("blk.{i}.ffn_down_shexp.weight"),
                &[exp_ff as u64, n_embd as u64],
                &mut rng,
                0.04,
            );
        }
    }
    w.to_bytes().expect("nemochonk fixture")
}

fn add_norm(w: &mut GgufWriter, name: &str, n: usize) {
    let mut data = Vec::new();
    for _ in 0..n {
        data.extend_from_slice(&1.0f32.to_le_bytes());
    }
    w.add_tensor(name, vec![n as u64], GgmlType::F32, data);
}

fn add_f32_vals(w: &mut GgufWriter, name: &str, dims: &[u64], vals: &[f32]) {
    let mut data = Vec::new();
    for v in vals {
        data.extend_from_slice(&v.to_le_bytes());
    }
    w.add_tensor(name, dims.to_vec(), GgmlType::F32, data);
}

fn add_zeros(w: &mut GgufWriter, name: &str, n: usize) {
    w.add_tensor(name, vec![n as u64], GgmlType::F32, vec![0u8; n * 4]);
}

fn add_mix(w: &mut GgufWriter, name: &str, hc: usize) {
    // Near-identity retention so streams stay distinct.
    let mut vals = vec![0.0f32; hc * hc];
    for i in 0..hc {
        vals[i * hc + i] = 0.9;
        if i + 1 < hc {
            vals[i * hc + i + 1] = 0.05;
        }
    }
    let mut data = Vec::new();
    for v in vals {
        data.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
    }
    w.add_tensor(name, vec![hc as u64, hc as u64], GgmlType::Bf16, data);
}

fn add_q8(w: &mut GgufWriter, name: &str, dims: &[u64], rng: &mut Lcg, scale: f32) {
    let n: usize = dims.iter().product::<u64>() as usize;
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        vals.push(rng.f32() * scale);
    }
    let data = redpyre_formats::quant::quantize_q8_0(&vals).expect("q8 fixture");
    w.add_tensor(name, dims.to_vec(), GgmlType::Q8_0, data);
}

fn add_experts(
    w: &mut GgufWriter,
    name: &str,
    dims: &[u64],
    rng: &mut Lcg,
    scale: f32,
    store: ExpertStore,
) {
    match store {
        ExpertStore::Mxfp4 => add_mxfp4(w, name, dims, rng, scale),
        ExpertStore::Bf16 => add_bf16(w, name, dims, rng, scale),
        ExpertStore::F32 => {
            // Match the BF16 fixture: round each value through BF16, then store F32.
            let n: usize = dims.iter().product::<u64>() as usize;
            let mut data = Vec::with_capacity(n * 4);
            for _ in 0..n {
                let v = half::bf16::from_f32(rng.f32() * scale).to_f32();
                data.extend_from_slice(&v.to_le_bytes());
            }
            w.add_tensor(name, dims.to_vec(), GgmlType::F32, data);
        }
    }
}

fn add_mxfp4(w: &mut GgufWriter, name: &str, dims: &[u64], rng: &mut Lcg, scale: f32) {
    let n: usize = dims.iter().product::<u64>() as usize;
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        vals.push(rng.f32() * scale);
    }
    let data = redpyre_formats::quantize_mxfp4(&vals).expect("mxfp4 fixture");
    w.add_tensor(name, dims.to_vec(), GgmlType::Mxfp4, data);
}

fn add_bf16(w: &mut GgufWriter, name: &str, dims: &[u64], rng: &mut Lcg, scale: f32) {
    let n: usize = dims.iter().product::<u64>() as usize;
    let mut data = Vec::new();
    for _ in 0..n {
        data.extend_from_slice(&half::bf16::from_f32(rng.f32() * scale).to_le_bytes());
    }
    w.add_tensor(name, dims.to_vec(), GgmlType::Bf16, data);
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

/// Standalone tiny MTP GGUF matching [`tiny_nemochonk_gguf_bytes`] embed/head.
pub fn write_tiny_nemochonk_mtp_gguf(path: &Path) -> std::io::Result<()> {
    std::fs::write(path, tiny_nemochonk_mtp_gguf_bytes())
}

pub fn tiny_nemochonk_mtp_gguf_bytes() -> Vec<u8> {
    let n_vocab = 128usize;
    let n_embd = 128usize;
    let n_layer = 5usize;
    let il = 4usize;
    let n_head = 2usize;
    let attn_dim = 32usize;
    let ssm_heads = 2usize;
    let ssm_state = 128usize;
    let ssm_inner = 128usize;
    let n_expert = 4usize;
    let n_used = 2usize;
    let latent = 32usize;
    let exp_ff = 32usize;
    let dense_ff = 64usize;
    let idx_heads = 2usize;
    let idx_dim = 16usize;
    let idx_top = 4usize;
    let kv = [0u32, 1, 0, 1, 1];
    let n_ff = [dense_ff as u32, 0, 0, dense_ff as u32, 0];
    let n_ff_exp = [0u32, exp_ff as u32, exp_ff as u32, 0, exp_ff as u32];

    let mut w = GgufWriter::new();
    w.add_meta(
        "general.architecture",
        GgufValue::String("nemochonk".into()),
    );
    w.add_meta("general.alignment", GgufValue::U32(32));
    w.add_meta("nemochonk.embedding_length", GgufValue::U32(n_embd as u32));
    w.add_meta("nemochonk.block_count", GgufValue::U32(n_layer as u32));
    w.add_meta("nemochonk.nextn_predict_layers", GgufValue::U32(1));
    w.add_meta("nemochonk.context_length", GgufValue::U32(256));
    w.add_meta(
        "nemochonk.attention.head_count",
        GgufValue::U32(n_head as u32),
    );
    w.add_meta(
        "nemochonk.attention.head_count_kv",
        GgufValue::Array(kv.iter().map(|v| GgufValue::U32(*v)).collect()),
    );
    w.add_meta(
        "nemochonk.feed_forward_length",
        GgufValue::Array(n_ff.iter().map(|v| GgufValue::U32(*v)).collect()),
    );
    w.add_meta(
        "nemochonk.expert_feed_forward_length",
        GgufValue::Array(n_ff_exp.iter().map(|v| GgufValue::U32(*v)).collect()),
    );
    w.add_meta(
        "nemochonk.attention.key_length",
        GgufValue::U32(attn_dim as u32),
    );
    w.add_meta(
        "nemochonk.attention.value_length",
        GgufValue::U32(attn_dim as u32),
    );
    w.add_meta(
        "nemochonk.attention.layer_norm_rms_epsilon",
        GgufValue::F32(1e-5),
    );
    w.add_meta(
        "nemochonk.attention.layer_norm_epsilon",
        GgufValue::F32(1e-6),
    );
    w.add_meta("nemochonk.expert_count", GgufValue::U32(n_expert as u32));
    w.add_meta("nemochonk.expert_used_count", GgufValue::U32(n_used as u32));
    w.add_meta("nemochonk.expert_shared_count", GgufValue::U32(1));
    w.add_meta("nemochonk.expert_weights_scale", GgufValue::F32(3.16));
    w.add_meta("nemochonk.expert_weights_norm", GgufValue::Bool(true));
    w.add_meta("nemochonk.expert_gating_func", GgufValue::U32(2));
    w.add_meta("nemochonk.moe_latent_size", GgufValue::U32(latent as u32));
    w.add_meta(
        "nemochonk.attention.indexer.head_count",
        GgufValue::U32(idx_heads as u32),
    );
    w.add_meta(
        "nemochonk.attention.indexer.key_length",
        GgufValue::U32(idx_dim as u32),
    );
    w.add_meta(
        "nemochonk.attention.indexer.top_k",
        GgufValue::U32(idx_top as u32),
    );
    w.add_meta("nemochonk.ssm.conv_kernel", GgufValue::U32(4));
    w.add_meta(
        "nemochonk.ssm.group_count",
        GgufValue::U32(ssm_heads as u32),
    );
    w.add_meta("nemochonk.ssm.state_size", GgufValue::U32(ssm_state as u32));
    w.add_meta(
        "nemochonk.ssm.time_step_rank",
        GgufValue::U32(ssm_heads as u32),
    );
    w.add_meta("nemochonk.ssm.inner_size", GgufValue::U32(ssm_inner as u32));
    w.add_meta("nemochonk.ssm.decay_min", GgufValue::F32(0.0));
    w.add_meta(
        "nemochonk.router_bias_space",
        GgufValue::String("score".into()),
    );
    w.add_meta("nemochonk.hyper_connection.count", GgufValue::U32(3));
    w.add_meta("nemochonk.vocab_size", GgufValue::U32(n_vocab as u32));

    let mut rng = Lcg(0xC0FFEE);
    add_q8(
        &mut w,
        "token_embd.weight",
        &[n_embd as u64, n_vocab as u64],
        &mut rng,
        0.05,
    );
    add_q8(
        &mut w,
        "output.weight",
        &[n_embd as u64, n_vocab as u64],
        &mut rng,
        0.05,
    );
    add_norm(&mut w, &format!("blk.{il}.nextn.enorm.weight"), n_embd);
    add_norm(&mut w, &format!("blk.{il}.nextn.hnorm.weight"), n_embd);
    add_q8(
        &mut w,
        &format!("blk.{il}.nextn.eh_proj.weight"),
        &[(n_embd * 2) as u64, n_embd as u64],
        &mut rng,
        0.04,
    );
    add_norm(
        &mut w,
        &format!("blk.{il}.nextn.shared_head_norm.weight"),
        n_embd,
    );
    add_norm(&mut w, &format!("blk.{il}.attn_norm.weight"), n_embd);
    add_norm(&mut w, &format!("blk.{il}.ffn_norm.weight"), n_embd);
    add_q8(
        &mut w,
        &format!("blk.{il}.attn_q.weight"),
        &[n_embd as u64, (n_head * attn_dim) as u64],
        &mut rng,
        0.04,
    );
    add_q8(
        &mut w,
        &format!("blk.{il}.attn_k.weight"),
        &[n_embd as u64, attn_dim as u64],
        &mut rng,
        0.04,
    );
    add_q8(
        &mut w,
        &format!("blk.{il}.attn_v.weight"),
        &[n_embd as u64, attn_dim as u64],
        &mut rng,
        0.04,
    );
    add_q8(
        &mut w,
        &format!("blk.{il}.attn_output.weight"),
        &[(n_head * attn_dim) as u64, n_embd as u64],
        &mut rng,
        0.04,
    );
    add_norm(&mut w, &format!("blk.{il}.indexer.q_norm.weight"), n_embd);
    add_zeros(&mut w, &format!("blk.{il}.indexer.q_norm.bias"), n_embd);
    add_norm(&mut w, &format!("blk.{il}.indexer.k_norm.weight"), idx_dim);
    add_zeros(&mut w, &format!("blk.{il}.indexer.k_norm.bias"), idx_dim);
    add_q8(
        &mut w,
        &format!("blk.{il}.indexer.attn_q_b.weight"),
        &[n_embd as u64, (idx_heads * idx_dim) as u64],
        &mut rng,
        0.04,
    );
    add_q8(
        &mut w,
        &format!("blk.{il}.indexer.attn_k.weight"),
        &[n_embd as u64, idx_dim as u64],
        &mut rng,
        0.04,
    );
    add_bf16(
        &mut w,
        &format!("blk.{il}.indexer.proj.weight"),
        &[n_embd as u64, idx_heads as u64],
        &mut rng,
        0.04,
    );
    add_norm(&mut w, &format!("blk.{il}.ffn_pre_exp_norm.weight"), n_embd);
    add_f32(
        &mut w,
        &format!("blk.{il}.ffn_gate_inp.weight"),
        &[n_embd as u64, n_expert as u64],
        &mut rng,
        0.05,
    );
    add_f32(
        &mut w,
        &format!("blk.{il}.exp_probs_b.bias"),
        &[n_expert as u64],
        &mut rng,
        0.01,
    );
    add_q8(
        &mut w,
        &format!("blk.{il}.ffn_latent_down.weight"),
        &[n_embd as u64, latent as u64],
        &mut rng,
        0.04,
    );
    add_q8(
        &mut w,
        &format!("blk.{il}.ffn_latent_up.weight"),
        &[latent as u64, n_embd as u64],
        &mut rng,
        0.04,
    );
    add_norm(&mut w, &format!("blk.{il}.ffn_routed_norm.weight"), latent);
    add_experts(
        &mut w,
        &format!("blk.{il}.ffn_up_exps.weight"),
        &[latent as u64, exp_ff as u64, n_expert as u64],
        &mut rng,
        0.05,
        ExpertStore::Mxfp4,
    );
    add_experts(
        &mut w,
        &format!("blk.{il}.ffn_down_exps.weight"),
        &[exp_ff as u64, latent as u64, n_expert as u64],
        &mut rng,
        0.05,
        ExpertStore::Mxfp4,
    );
    add_q8(
        &mut w,
        &format!("blk.{il}.ffn_up_shexp.weight"),
        &[n_embd as u64, exp_ff as u64],
        &mut rng,
        0.04,
    );
    add_q8(
        &mut w,
        &format!("blk.{il}.ffn_down_shexp.weight"),
        &[exp_ff as u64, n_embd as u64],
        &mut rng,
        0.04,
    );
    w.to_bytes().expect("mtp fixture")
}

struct Lcg(u64);
impl Lcg {
    fn f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((self.0 >> 33) as u32) as f32 / (u32::MAX as f32);
        u * 2.0 - 1.0
    }
}
