use redpyre_formats::{GgufFile, SafetensorsFile};
use redpyre_hal::ops::RopeKind;
use serde::Deserialize;

use crate::error_map::error_map;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchKind {
    Dense,
    Moe,
    NemoChonk,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub architecture: String,
    pub kind: ArchKind,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_ff: usize,
    pub n_ctx: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_shared: usize,
    pub head_dim: usize,
    pub rope_kind: RopeKind,
    pub qk_norm: bool,
}

pub fn arch_uses_qk_norm(architecture: &str) -> bool {
    let a = architecture.to_ascii_lowercase();
    a == "qwen3" || a == "qwen3moe" || a == "qwen3_moe"
}

pub fn is_nemochonk(architecture: &str) -> bool {
    architecture.eq_ignore_ascii_case("nemochonk")
}

pub fn rope_kind_for_arch(architecture: &str) -> RopeKind {
    let a = architecture.to_ascii_lowercase();
    if a.starts_with("qwen2") || a.starts_with("qwen3") || a.contains("qwen2") {
        RopeKind::Neox
    } else {
        RopeKind::Interleaved
    }
}

impl ModelConfig {
    pub fn validate(&self) -> redpyre_hal::Result<()> {
        if self.n_head == 0 || self.n_embd == 0 || self.n_layer == 0 {
            return Err(error_map("model config has a zero dimension"));
        }
        if self.n_head_kv == 0 || !self.n_head.is_multiple_of(self.n_head_kv) {
            return Err(error_map(format!(
                "n_head {} is not divisible by n_head_kv {}",
                self.n_head, self.n_head_kv
            )));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err(error_map(format!(
                "head_dim {} must be a positive even number",
                self.head_dim
            )));
        }
        if self.kind == ArchKind::Moe && self.n_expert == 0 {
            return Err(error_map("MoE model has expert_count 0"));
        }
        if self.n_expert > 0 && self.n_expert_used > self.n_expert {
            return Err(error_map("expert_used_count exceeds expert_count"));
        }
        Ok(())
    }
}

impl ModelConfig {
    pub fn from_gguf(g: &GgufFile) -> redpyre_hal::Result<Self> {
        Self::from_gguf_inner(g)?.checked()
    }

    fn checked(self) -> redpyre_hal::Result<Self> {
        self.validate()?;
        Ok(self)
    }

    fn from_gguf_inner(g: &GgufFile) -> redpyre_hal::Result<Self> {
        let architecture = g.architecture().to_string();
        let key = |suffix: &str| format!("{architecture}.{suffix}");
        let n_embd = g
            .metadata_u64(&key("embedding_length"))
            .or_else(|| g.metadata_u64("llama.embedding_length"))
            .ok_or_else(|| error_map("missing embedding_length"))? as usize;
        let n_layer = g
            .metadata_u64(&key("block_count"))
            .or_else(|| g.metadata_u64("llama.block_count"))
            .ok_or_else(|| error_map("missing block_count"))? as usize;
        let n_head = g
            .metadata_u64(&key("attention.head_count"))
            .or_else(|| g.metadata_u64("llama.attention.head_count"))
            .ok_or_else(|| error_map("missing head_count"))? as usize;
        let n_head_kv = g
            .metadata_u64(&key("attention.head_count_kv"))
            .or_else(|| g.metadata_u64("llama.attention.head_count_kv"))
            .unwrap_or(n_head as u64) as usize;
        let n_ff = g
            .metadata_u64(&key("feed_forward_length"))
            .or_else(|| g.metadata_u64("llama.feed_forward_length"))
            .unwrap_or((n_embd * 4) as u64) as usize;
        let n_ctx = g.metadata_u64(&key("context_length")).unwrap_or(2048) as usize;
        let rms_eps = g
            .metadata_f32(&key("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let rope_theta = g.metadata_f32(&key("rope.freq_base")).unwrap_or(10000.0);
        let n_expert = g.metadata_u64(&key("expert_count")).unwrap_or(0) as usize;
        let n_expert_used = g.metadata_u64(&key("expert_used_count")).unwrap_or(0) as usize;
        let n_ff_shared = g
            .metadata_u64(&key("expert_shared_feed_forward_length"))
            .or_else(|| g.metadata_u64(&key("expert_feed_forward_length")))
            .unwrap_or(0) as usize;
        let head_dim = g
            .metadata_u64(&key("attention.key_length"))
            .or_else(|| g.metadata_u64(&key("rope.dimension_count")))
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_head.max(1));
        let n_vocab = g
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .or_else(|| {
                g.tensor("token_embd.weight")
                    .map(|t| t.nrows().max(t.ncols()))
            })
            .unwrap_or(0);
        let kind = if n_expert > 0
            || architecture.contains("moe")
            || architecture == "mixtral"
            || architecture == "qwen2moe"
            || architecture == "qwen3moe"
        {
            ArchKind::Moe
        } else {
            ArchKind::Dense
        };
        let qk_norm = arch_uses_qk_norm(&architecture);
        Ok(Self {
            rope_kind: rope_kind_for_arch(&architecture),
            architecture,
            kind,
            n_vocab,
            n_embd,
            n_layer,
            n_head,
            n_head_kv: n_head_kv.max(1),
            n_ff,
            n_ctx,
            rms_eps,
            rope_theta,
            n_expert,
            n_expert_used: n_expert_used.max(1),
            n_ff_shared,
            head_dim,
            qk_norm,
        })
    }

    pub fn from_hf_json(json: &str, n_vocab_fallback: usize) -> redpyre_hal::Result<Self> {
        Self::from_hf_json_inner(json, n_vocab_fallback)?.checked()
    }

    fn from_hf_json_inner(json: &str, n_vocab_fallback: usize) -> redpyre_hal::Result<Self> {
        let v: HfConfig =
            serde_json::from_str(json).map_err(|e| error_map(format!("config.json: {e}")))?;
        let n_head = v.num_attention_heads.unwrap_or(1);
        let n_embd = v.hidden_size.unwrap_or(1);
        let n_expert = v.num_experts.or(v.num_local_experts).unwrap_or(0);
        let architecture = v
            .model_type
            .clone()
            .or_else(|| v.architectures.as_ref().and_then(|a| a.first().cloned()))
            .unwrap_or_else(|| "llama".into());
        let arch_l = architecture.to_ascii_lowercase();
        let kind = if n_expert > 0 || arch_l.contains("moe") {
            ArchKind::Moe
        } else {
            ArchKind::Dense
        };
        let qk_norm = arch_uses_qk_norm(&architecture);
        Ok(Self {
            rope_kind: rope_kind_for_arch(&architecture),
            architecture,
            kind,
            n_vocab: v.vocab_size.unwrap_or(n_vocab_fallback),
            n_embd,
            n_layer: v.num_hidden_layers.unwrap_or(1),
            n_head,
            n_head_kv: v.num_key_value_heads.unwrap_or(n_head),
            n_ff: v.intermediate_size.unwrap_or(n_embd * 4),
            n_ctx: v.max_position_embeddings.unwrap_or(2048),
            rms_eps: v.rms_norm_eps.unwrap_or(1e-5),
            rope_theta: v.rope_theta.unwrap_or(10000.0),
            n_expert,
            n_expert_used: v.num_experts_per_tok.unwrap_or(1),
            n_ff_shared: v.shared_expert_intermediate_size.unwrap_or(0),
            head_dim: v.head_dim.unwrap_or(n_embd / n_head.max(1)),
            qk_norm,
        })
    }

    pub fn infer_from_safetensors(_st: &SafetensorsFile) -> redpyre_hal::Result<Self> {
        Err(error_map(
            "safetensors load requires config.json with head counts; refusing n_head=1 fallback",
        ))
    }
}

#[derive(Debug, Deserialize)]
struct HfConfig {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    hidden_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    num_key_value_heads: Option<usize>,
    intermediate_size: Option<usize>,
    vocab_size: Option<usize>,
    max_position_embeddings: Option<usize>,
    rms_norm_eps: Option<f32>,
    rope_theta: Option<f32>,
    num_experts: Option<usize>,
    num_local_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    shared_expert_intermediate_size: Option<usize>,
    head_dim: Option<usize>,
}
