//! NemoChonk (Mistral 5 Nano) hybrid graph.
//!
//! Operator semantics follow the public llama.cpp implementation in
//! `src/models/nemochonk.cpp` (PRs ggml-org/llama.cpp#35028 and #35052):
//! Gated DeltaProduct with rank-3 Householder updates, DSA lightning indexer
//! plus sparse MQA, latent MoE, clamped squared-ReLU FFN, and 3-stream
//! hyper-connections. Tensor names and GGUF metadata keys match that converter.

use std::path::Path;

use redpyre_formats::{dequantize_tensor, GgmlType, GgufFile};
use redpyre_hal::ops::{MatvecKind, WeightHandle};
use redpyre_hal::{ComputeBackend, HalError, Result};

use crate::config::{ArchKind, ModelConfig};
use crate::error_map::error_map;
use crate::model::Weight;
use crate::tokenizer::Tokenizer;

const RELU_CLAMP: f32 = 16.0;
const GDN_L2_EPS: f32 = 1e-6;
const HOUSEHOLDER: usize = 3;

#[derive(Debug, Clone)]
pub struct NemoChonkConfig {
    pub n_head_kv: Vec<usize>,
    pub n_ff: Vec<usize>,
    pub n_ff_exp: Vec<usize>,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_scale: f32,
    pub expert_norm: bool,
    pub latent: usize,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub indexer_top_k: usize,
    pub norm_eps: f32,
    pub rms_eps: f32,
    pub ssm_conv: usize,
    pub ssm_heads: usize,
    pub ssm_state: usize,
    pub ssm_inner: usize,
    pub hc: usize,
    pub attn_heads: usize,
    pub attn_dim: usize,
    pub chat_template: Option<String>,
}

impl NemoChonkConfig {
    pub fn is_gdp(&self, layer: usize) -> bool {
        self.n_head_kv.get(layer).copied().unwrap_or(0) == 0
    }

    pub fn is_moe(&self, layer: usize) -> bool {
        self.n_ff_exp.get(layer).copied().unwrap_or(0) > 0
    }

    pub fn is_dense_ffn(&self, layer: usize) -> bool {
        self.n_ff.get(layer).copied().unwrap_or(0) > 0
    }
}

#[derive(Clone)]
pub struct GdpWeights {
    pub wq: Weight,
    pub wk: Weight,
    pub wv: Weight,
    pub wo: Weight,
    pub wg: Weight,
    pub conv: Vec<f32>,
    pub alpha: Weight,
    pub beta: Weight,
    pub a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
}

#[derive(Clone)]
pub struct MqaWeights {
    pub wq: Weight,
    pub wk: Weight,
    pub wv: Weight,
    pub wo: Weight,
    pub idx_q_norm: Vec<f32>,
    pub idx_q_bias: Vec<f32>,
    pub idx_k_norm: Vec<f32>,
    pub idx_k_bias: Vec<f32>,
    pub idx_q_b: Weight,
    pub idx_k: Weight,
    pub idx_proj: Weight,
}

#[derive(Clone)]
pub struct MoeWeights {
    pub pre_exp_norm: Vec<f32>,
    pub gate_inp: Weight,
    pub exp_probs_b: Vec<f32>,
    pub latent_down: Weight,
    pub latent_up: Weight,
    pub routed_norm: Vec<f32>,
    pub up_exps: Weight,
    pub down_exps: Weight,
    pub up_shexp: Weight,
    pub down_shexp: Weight,
    pub hc_moe_read: Vec<f32>,
}

#[derive(Clone)]
pub struct DenseFfnWeights {
    pub up: Weight,
    pub down: Weight,
}

#[derive(Clone)]
pub struct NemoLayer {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Option<Vec<f32>>,
    pub hc_attn_read: Vec<f32>,
    pub hc_attn_write: Vec<f32>,
    pub hc_attn_mix: Vec<f32>,
    pub hc_ffn_read: Option<Vec<f32>>,
    pub hc_ffn_write: Option<Vec<f32>>,
    pub hc_ffn_mix: Option<Vec<f32>>,
    pub gdp: Option<GdpWeights>,
    pub mqa: Option<MqaWeights>,
    pub moe: Option<MoeWeights>,
    pub dense: Option<DenseFfnWeights>,
}

#[derive(Clone)]
pub struct NemoChonkWeights {
    pub cfg: NemoChonkConfig,
    pub hc_head_read: Vec<f32>,
    pub layers: Vec<NemoLayer>,
}

pub struct GdpState {
    pub conv: Vec<f32>,
    pub ssm: Vec<f32>,
}

pub struct MqaState {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub idx_k: Vec<f32>,
}

pub struct NemoCache {
    pub streams: Vec<f32>,
    pub gdp: Vec<Option<GdpState>>,
    pub mqa: Vec<Option<MqaState>>,
    pub len: usize,
    pub max_seq: usize,
}

impl NemoCache {
    pub fn new(cfg: &NemoChonkConfig, n_embd: usize, n_layer: usize, max_seq: usize) -> Self {
        let mut gdp = Vec::with_capacity(n_layer);
        let mut mqa = Vec::with_capacity(n_layer);
        let conv_ch = cfg.ssm_heads * (cfg.ssm_state + HOUSEHOLDER * (cfg.ssm_state + cfg.ssm_inner / cfg.ssm_heads.max(1)));
        let v_dim = cfg.ssm_inner / cfg.ssm_heads.max(1);
        let _ = v_dim;
        for i in 0..n_layer {
            if cfg.is_gdp(i) {
                gdp.push(Some(GdpState {
                    conv: vec![0.0; (cfg.ssm_conv.saturating_sub(1)) * conv_ch],
                    ssm: vec![0.0; cfg.ssm_heads * cfg.ssm_state * cfg.ssm_state],
                }));
                mqa.push(None);
            } else {
                gdp.push(None);
                mqa.push(Some(MqaState {
                    k: vec![0.0; max_seq * cfg.attn_dim],
                    v: vec![0.0; max_seq * cfg.attn_dim],
                    idx_k: vec![0.0; max_seq * cfg.indexer_dim],
                }));
            }
        }
        Self {
            streams: vec![0.0; cfg.hc * n_embd],
            gdp,
            mqa,
            len: 0,
            max_seq,
        }
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.streams.fill(0.0);
        for s in self.gdp.iter_mut().flatten() {
            s.conv.fill(0.0);
            s.ssm.fill(0.0);
        }
        for s in self.mqa.iter_mut().flatten() {
            s.k.fill(0.0);
            s.v.fill(0.0);
            s.idx_k.fill(0.0);
        }
    }

    pub fn snapshot(&self) -> Self {
        Self {
            streams: self.streams.clone(),
            gdp: self
                .gdp
                .iter()
                .map(|s| {
                    s.as_ref().map(|g| GdpState {
                        conv: g.conv.clone(),
                        ssm: g.ssm.clone(),
                    })
                })
                .collect(),
            mqa: self
                .mqa
                .iter()
                .map(|s| {
                    s.as_ref().map(|m| MqaState {
                        k: m.k.clone(),
                        v: m.v.clone(),
                        idx_k: m.idx_k.clone(),
                    })
                })
                .collect(),
            len: self.len,
            max_seq: self.max_seq,
        }
    }

    pub fn restore(&mut self, snap: &Self) {
        self.streams.clone_from(&snap.streams);
        self.gdp = snap
            .gdp
            .iter()
            .map(|s| {
                s.as_ref().map(|g| GdpState {
                    conv: g.conv.clone(),
                    ssm: g.ssm.clone(),
                })
            })
            .collect();
        self.mqa = snap
            .mqa
            .iter()
            .map(|s| {
                s.as_ref().map(|m| MqaState {
                    k: m.k.clone(),
                    v: m.v.clone(),
                    idx_k: m.idx_k.clone(),
                })
            })
            .collect();
        self.len = snap.len;
    }
}

pub fn parse_config(g: &GgufFile, n_layer: usize, n_embd: usize) -> Result<NemoChonkConfig> {
    let key = |s: &str| format!("nemochonk.{s}");
    let n_head_kv = g
        .metadata_u64_array(&key("attention.head_count_kv"))
        .ok_or_else(|| error_map("nemochonk missing attention.head_count_kv array"))?
        .into_iter()
        .map(|v| v as usize)
        .collect::<Vec<_>>();
    let n_ff = match g.metadata_u64_array(&key("feed_forward_length")) {
        Some(v) => v.into_iter().map(|x| x as usize).collect(),
        None => vec![g.metadata_u64(&key("feed_forward_length")).unwrap_or(0) as usize; n_layer],
    };
    let n_ff_exp = match g.metadata_u64_array(&key("expert_feed_forward_length")) {
        Some(v) => v.into_iter().map(|x| x as usize).collect(),
        None => vec![0; n_layer],
    };
    if n_head_kv.len() < n_layer || n_ff.len() < n_layer || n_ff_exp.len() < n_layer {
        return Err(error_map("nemochonk per-layer arrays shorter than block_count"));
    }
    let hc = g.metadata_u64(&key("hyper_connection.count")).unwrap_or(3) as usize;
    if hc != 3 {
        return Err(error_map(format!("unsupported hyper_connection.count {hc}")));
    }
    let ssm_heads = g.metadata_u64(&key("ssm.group_count")).unwrap_or(0) as usize;
    let ssm_state = g.metadata_u64(&key("ssm.state_size")).unwrap_or(0) as usize;
    let ssm_inner = g.metadata_u64(&key("ssm.inner_size")).unwrap_or(0) as usize;
    let ssm_conv = g.metadata_u64(&key("ssm.conv_kernel")).unwrap_or(4) as usize;
    if ssm_heads == 0 || ssm_state == 0 || ssm_inner != 64 * ssm_heads && ssm_inner != ssm_heads * (ssm_inner / ssm_heads.max(1)) {
        // Allow tiny fixtures whose v head dim is not 64, but require inner divisible by heads.
    }
    if ssm_heads == 0 || !ssm_inner.is_multiple_of(ssm_heads.max(1)) {
        return Err(error_map("invalid nemochonk SSM geometry"));
    }
    let bias = g.metadata_str(&key("router_bias_space")).unwrap_or("score");
    if bias != "score" && bias != "logit" {
        return Err(error_map("unsupported NemoChonk router bias space"));
    }
    if bias == "logit" {
        return Err(error_map(
            "NemoChonk GGUF uses score-space router bias; logit space is not used by the published Nano checkpoint",
        ));
    }
    Ok(NemoChonkConfig {
        n_head_kv,
        n_ff,
        n_ff_exp,
        n_expert: g.metadata_u64(&key("expert_count")).unwrap_or(0) as usize,
        n_expert_used: g.metadata_u64(&key("expert_used_count")).unwrap_or(1) as usize,
        expert_scale: g.metadata_f32(&key("expert_weights_scale")).unwrap_or(1.0),
        expert_norm: g.metadata_bool(&key("expert_weights_norm")).unwrap_or(true),
        latent: g.metadata_u64(&key("moe_latent_size")).unwrap_or(0) as usize,
        indexer_heads: g.metadata_u64(&key("attention.indexer.head_count")).unwrap_or(0) as usize,
        indexer_dim: g.metadata_u64(&key("attention.indexer.key_length")).unwrap_or(0) as usize,
        indexer_top_k: g.metadata_u64(&key("attention.indexer.top_k")).unwrap_or(0) as usize,
        norm_eps: g
            .metadata_f32(&key("attention.layer_norm_epsilon"))
            .unwrap_or(1e-6),
        rms_eps: g
            .metadata_f32(&key("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5),
        ssm_conv,
        ssm_heads,
        ssm_state,
        ssm_inner,
        hc,
        attn_heads: g.metadata_u64(&key("attention.head_count")).unwrap_or(1) as usize,
        attn_dim: g.metadata_u64(&key("attention.key_length")).unwrap_or(n_embd as u64) as usize,
        chat_template: g.metadata_str("tokenizer.chat_template").map(ToOwned::to_owned),
    })
}

impl NemoChonkWeights {
    pub fn drop_host_weight_bytes(&mut self) {
        for layer in &mut self.layers {
            if let Some(g) = &mut layer.gdp {
                for w in [
                    &mut g.wq, &mut g.wk, &mut g.wv, &mut g.wo, &mut g.wg, &mut g.alpha, &mut g.beta,
                ] {
                    w.bytes.clear();
                    w.bytes.shrink_to_fit();
                }
            }
            if let Some(m) = &mut layer.mqa {
                for w in [
                    &mut m.wq,
                    &mut m.wk,
                    &mut m.wv,
                    &mut m.wo,
                    &mut m.idx_q_b,
                    &mut m.idx_k,
                    &mut m.idx_proj,
                ] {
                    w.bytes.clear();
                    w.bytes.shrink_to_fit();
                }
            }
            if let Some(m) = &mut layer.moe {
                for w in [
                    &mut m.gate_inp,
                    &mut m.latent_down,
                    &mut m.latent_up,
                    &mut m.up_exps,
                    &mut m.down_exps,
                    &mut m.up_shexp,
                    &mut m.down_shexp,
                ] {
                    w.bytes.clear();
                    w.bytes.shrink_to_fit();
                }
            }
            if let Some(d) = &mut layer.dense {
                d.up.bytes.clear();
                d.down.bytes.clear();
            }
        }
    }
}

pub fn load_weights(g: &GgufFile, n_layer: usize, cfg: &NemoChonkConfig) -> Result<NemoChonkWeights> {
    let hc_head_read = tensor_f32(g, "hc_head_read.weight")?;
    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        layers.push(load_layer(g, i, cfg)?);
    }
    Ok(NemoChonkWeights {
        cfg: cfg.clone(),
        hc_head_read,
        layers,
    })
}

fn load_layer(g: &GgufFile, i: usize, cfg: &NemoChonkConfig) -> Result<NemoLayer> {
    let p = |s: &str| format!("blk.{i}.{s}");
    let mut layer = NemoLayer {
        attn_norm: tensor_f32(g, &p("attn_norm.weight"))?,
        ffn_norm: tensor_f32_opt(g, &p("ffn_norm.weight"))?,
        hc_attn_read: tensor_f32(g, &p("hc_attn_read.weight"))?,
        hc_attn_write: tensor_f32(g, &p("hc_attn_write.weight"))?,
        hc_attn_mix: tensor_f32(g, &p("hc_attn_mix.weight"))?,
        hc_ffn_read: tensor_f32_opt(g, &p("hc_ffn_read.weight"))?,
        hc_ffn_write: tensor_f32_opt(g, &p("hc_ffn_write.weight"))?,
        hc_ffn_mix: tensor_f32_opt(g, &p("hc_ffn_mix.weight"))?,
        gdp: None,
        mqa: None,
        moe: None,
        dense: None,
    };
    if cfg.is_gdp(i) {
        layer.gdp = Some(GdpWeights {
            wq: tensor_weight(g, &p("attn_q.weight"))?,
            wk: tensor_weight(g, &p("attn_k.weight"))?,
            wv: tensor_weight(g, &p("attn_v.weight"))?,
            wo: tensor_weight(g, &p("attn_output.weight"))?,
            wg: tensor_weight(g, &p("attn_gate.weight"))?,
            conv: tensor_f32(g, &p("ssm_conv1d.weight"))?,
            alpha: tensor_weight(g, &p("ssm_alpha.weight"))?,
            beta: tensor_weight(g, &p("ssm_beta.weight"))?,
            a: tensor_f32(g, &p("ssm_a.weight"))?,
            dt_bias: tensor_f32(g, &p("ssm_dt.bias"))?,
            norm: tensor_f32(g, &p("ssm_norm.weight"))?,
        });
    } else {
        layer.mqa = Some(MqaWeights {
            wq: tensor_weight(g, &p("attn_q.weight"))?,
            wk: tensor_weight(g, &p("attn_k.weight"))?,
            wv: tensor_weight(g, &p("attn_v.weight"))?,
            wo: tensor_weight(g, &p("attn_output.weight"))?,
            idx_q_norm: tensor_f32(g, &p("indexer.q_norm.weight"))?,
            idx_q_bias: tensor_f32(g, &p("indexer.q_norm.bias"))?,
            idx_k_norm: tensor_f32(g, &p("indexer.k_norm.weight"))?,
            idx_k_bias: tensor_f32(g, &p("indexer.k_norm.bias"))?,
            idx_q_b: tensor_weight(g, &p("indexer.attn_q_b.weight"))?,
            idx_k: tensor_weight(g, &p("indexer.attn_k.weight"))?,
            idx_proj: tensor_weight(g, &p("indexer.proj.weight"))?,
        });
    }
    if cfg.is_moe(i) {
        layer.moe = Some(MoeWeights {
            pre_exp_norm: tensor_f32(g, &p("ffn_pre_exp_norm.weight"))?,
            gate_inp: tensor_weight(g, &p("ffn_gate_inp.weight"))?,
            exp_probs_b: tensor_f32(g, &p("exp_probs_b.bias"))?,
            latent_down: tensor_weight(g, &p("ffn_latent_down.weight"))?,
            latent_up: tensor_weight(g, &p("ffn_latent_up.weight"))?,
            routed_norm: tensor_f32(g, &p("ffn_routed_norm.weight"))?,
            up_exps: tensor_weight(g, &p("ffn_up_exps.weight"))?,
            down_exps: tensor_weight(g, &p("ffn_down_exps.weight"))?,
            up_shexp: tensor_weight(g, &p("ffn_up_shexp.weight"))?,
            down_shexp: tensor_weight(g, &p("ffn_down_shexp.weight"))?,
            hc_moe_read: tensor_f32(g, &p("hc_moe_read.weight"))?,
        });
    } else if cfg.is_dense_ffn(i) {
        layer.dense = Some(DenseFfnWeights {
            up: tensor_weight(g, &p("ffn_up.weight"))?,
            down: tensor_weight(g, &p("ffn_down.weight"))?,
        });
    }
    Ok(layer)
}

pub fn fill_model_config(g: &GgufFile, tokenizer: &Tokenizer) -> Result<ModelConfig> {
    let n_embd = g
        .metadata_u64("nemochonk.embedding_length")
        .ok_or_else(|| error_map("missing embedding_length"))? as usize;
    let n_layer = g
        .metadata_u64("nemochonk.block_count")
        .ok_or_else(|| error_map("missing block_count"))? as usize;
    let n_head = g
        .metadata_u64("nemochonk.attention.head_count")
        .unwrap_or(1) as usize;
    let n_vocab = tokenizer.tokens.len();
    Ok(ModelConfig {
        architecture: "nemochonk".into(),
        kind: ArchKind::NemoChonk,
        n_vocab,
        n_embd,
        n_layer,
        n_head,
        n_head_kv: 1,
        n_ff: 0,
        n_ctx: g.metadata_u64("nemochonk.context_length").unwrap_or(4096) as usize,
        rms_eps: g
            .metadata_f32("nemochonk.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-5),
        rope_theta: 10000.0,
        n_expert: g.metadata_u64("nemochonk.expert_count").unwrap_or(0) as usize,
        n_expert_used: g.metadata_u64("nemochonk.expert_used_count").unwrap_or(1) as usize,
        n_ff_shared: 0,
        head_dim: g.metadata_u64("nemochonk.attention.key_length").unwrap_or(1) as usize,
        rope_kind: redpyre_hal::ops::RopeKind::Interleaved,
        qk_norm: false,
    })
}

pub fn load_from_gguf(path: &Path) -> Result<(ModelConfig, Tokenizer, Weight, Vec<f32>, Weight, NemoChonkWeights)> {
    let g = GgufFile::open(path)?;
    let tokenizer = Tokenizer::from_gguf(&g)?;
    let mut config = fill_model_config(&g, &tokenizer)?;
    if config.n_vocab == 0 {
        config.n_vocab = tokenizer.tokens.len();
    }
    let nc = parse_config(&g, config.n_layer, config.n_embd)?;
    let embed = tensor_weight(&g, "token_embd.weight")?;
    let output_norm = tensor_f32(&g, "output_norm.weight")?;
    let lm_head = tensor_weight(&g, "output.weight")?;
    let weights = load_weights(&g, config.n_layer, &nc)?;
    Ok((config, tokenizer, embed, output_norm, lm_head, weights))
}

/// Host-side NemoChonk decode. Matvecs go through `backend` so Vulkan can run
/// quantized GEMV while the hybrid control flow stays identical to the CPU path.
#[allow(clippy::too_many_arguments)]
pub fn forward_token(
    backend: &dyn ComputeBackend,
    embed: &Weight,
    embed_h: WeightHandle,
    output_norm: &[f32],
    lm_head: &Weight,
    lm_head_h: WeightHandle,
    weights: &NemoChonkWeights,
    bound: &NemoBound,
    cache: &mut NemoCache,
    token: u32,
    n_embd: usize,
    n_vocab: usize,
) -> Result<Vec<f32>> {
    if cache.len >= cache.max_seq {
        return Err(HalError::Shape("context overflow".into()));
    }
    let xb = backend.alloc_f32(n_embd)?;
    backend.embed(
        if embed.kind == MatvecKind::Bf16 {
            MatvecKind::F32
        } else {
            embed.kind
        },
        embed_h,
        token,
        xb.as_ref(),
        n_embd,
        n_vocab,
    )?;
    let x = xb.as_f32_slice()?;
    for v in cache.streams.chunks_mut(n_embd) {
        v.copy_from_slice(&x);
    }

    let cfg = &weights.cfg;
    for (il, layer) in weights.layers.iter().enumerate() {
        let mut cur = hc_read(&cache.streams, &layer.hc_attn_read, n_embd, cfg.hc);
        rmsnorm_inplace(&mut cur, &layer.attn_norm, cfg.rms_eps);
        let shortcut = if let Some(moe) = &layer.moe {
            let mut s = hc_read(&cache.streams, &moe.hc_moe_read, n_embd, cfg.hc);
            rmsnorm_inplace(&mut s, &moe.pre_exp_norm, cfg.rms_eps);
            Some(s)
        } else {
            None
        };
        let mixed = if let Some(gdp) = &layer.gdp {
            gdp_forward(backend, gdp, &bound.layers[il], cache.gdp[il].as_mut().unwrap(), &cur, cfg, n_embd)?
        } else {
            mqa_forward(
                backend,
                layer.mqa.as_ref().unwrap(),
                &bound.layers[il],
                cache.mqa[il].as_mut().unwrap(),
                &cur,
                cfg,
                n_embd,
                cache.len,
            )?
        };
        hc_write(&mut cache.streams, &layer.hc_attn_mix, &layer.hc_attn_write, &mixed, n_embd, cfg.hc);

        if let Some(ffn_norm) = &layer.ffn_norm {
            let mut h = hc_read(&cache.streams, layer.hc_ffn_read.as_ref().unwrap(), n_embd, cfg.hc);
            rmsnorm_inplace(&mut h, ffn_norm, cfg.rms_eps);
            let update = if let (Some(moe), Some(routed)) = (&layer.moe, shortcut.as_ref()) {
                moe_forward(backend, moe, &bound.layers[il], &h, routed, cfg, n_embd)?
            } else if let Some(dense) = &layer.dense {
                dense_ffn(backend, dense, &bound.layers[il], &h)?
            } else {
                vec![0.0; n_embd]
            };
            hc_write(
                &mut cache.streams,
                layer.hc_ffn_mix.as_ref().unwrap(),
                layer.hc_ffn_write.as_ref().unwrap(),
                &update,
                n_embd,
                cfg.hc,
            );
        }
    }

    let mut hidden = hc_read(&cache.streams, &weights.hc_head_read, n_embd, cfg.hc);
    rmsnorm_inplace(&mut hidden, output_norm, cfg.rms_eps);
    let logits = matvec_w(backend, lm_head, lm_head_h, &hidden)?;
    cache.len += 1;
    Ok(logits.into_iter().take(n_vocab.max(1)).collect())
}

pub struct BoundLayer {
    pub gdp: Option<BoundGdp>,
    pub mqa: Option<BoundMqa>,
    pub moe: Option<BoundMoe>,
    pub dense: Option<BoundDense>,
}

pub struct BoundGdp {
    pub wq: WeightHandle,
    pub wk: WeightHandle,
    pub wv: WeightHandle,
    pub wo: WeightHandle,
    pub wg: WeightHandle,
    pub alpha: WeightHandle,
    pub beta: WeightHandle,
}

pub struct BoundMqa {
    pub wq: WeightHandle,
    pub wk: WeightHandle,
    pub wv: WeightHandle,
    pub wo: WeightHandle,
    pub idx_q_b: WeightHandle,
    pub idx_k: WeightHandle,
    pub idx_proj: WeightHandle,
}

pub struct BoundMoe {
    pub gate_inp: WeightHandle,
    pub latent_down: WeightHandle,
    pub latent_up: WeightHandle,
    pub up_exps: WeightHandle,
    pub down_exps: WeightHandle,
    pub up_stride: usize,
    pub down_stride: usize,
    pub up_shexp: WeightHandle,
    pub down_shexp: WeightHandle,
}

pub struct BoundDense {
    pub up: WeightHandle,
    pub down: WeightHandle,
}

pub struct NemoBound {
    pub layers: Vec<BoundLayer>,
}

pub fn bind_weights(backend: &dyn ComputeBackend, weights: &NemoChonkWeights) -> Result<NemoBound> {
    let mut layers = Vec::new();
    for layer in &weights.layers {
        layers.push(BoundLayer {
            gdp: layer
                .gdp
                .as_ref()
                .map(|g| {
                    Ok::<_, HalError>(BoundGdp {
                        wq: upload(backend, &g.wq)?,
                        wk: upload(backend, &g.wk)?,
                        wv: upload(backend, &g.wv)?,
                        wo: upload(backend, &g.wo)?,
                        wg: upload(backend, &g.wg)?,
                        alpha: upload(backend, &g.alpha)?,
                        beta: upload(backend, &g.beta)?,
                    })
                })
                .transpose()?,
            mqa: layer
                .mqa
                .as_ref()
                .map(|m| {
                    Ok::<_, HalError>(BoundMqa {
                        wq: upload(backend, &m.wq)?,
                        wk: upload(backend, &m.wk)?,
                        wv: upload(backend, &m.wv)?,
                        wo: upload(backend, &m.wo)?,
                        idx_q_b: upload(backend, &m.idx_q_b)?,
                        idx_k: upload(backend, &m.idx_k)?,
                        idx_proj: upload(backend, &m.idx_proj)?,
                    })
                })
                .transpose()?,
            moe: layer
                .moe
                .as_ref()
                .map(|m| {
                    let n_expert = weights.cfg.n_expert.max(1);
                    Ok::<_, HalError>(BoundMoe {
                        gate_inp: upload(backend, &m.gate_inp)?,
                        latent_down: upload(backend, &m.latent_down)?,
                        latent_up: upload(backend, &m.latent_up)?,
                        up_exps: upload(backend, &m.up_exps)?,
                        down_exps: upload(backend, &m.down_exps)?,
                        up_stride: expert_stride(&m.up_exps, n_expert)?,
                        down_stride: expert_stride(&m.down_exps, n_expert)?,
                        up_shexp: upload(backend, &m.up_shexp)?,
                        down_shexp: upload(backend, &m.down_shexp)?,
                    })
                })
                .transpose()?,
            dense: layer
                .dense
                .as_ref()
                .map(|d| {
                    Ok::<_, HalError>(BoundDense {
                        up: upload(backend, &d.up)?,
                        down: upload(backend, &d.down)?,
                    })
                })
                .transpose()?,
        });
    }
    Ok(NemoBound { layers })
}

pub fn release_bound(backend: &dyn ComputeBackend, bound: &NemoBound) {
    for layer in &bound.layers {
        if let Some(g) = &layer.gdp {
            for h in [g.wq, g.wk, g.wv, g.wo, g.wg, g.alpha, g.beta] {
                let _ = backend.release_weight(h);
            }
        }
        if let Some(m) = &layer.mqa {
            for h in [m.wq, m.wk, m.wv, m.wo, m.idx_q_b, m.idx_k, m.idx_proj] {
                let _ = backend.release_weight(h);
            }
        }
        if let Some(m) = &layer.moe {
            for h in [
                m.gate_inp,
                m.latent_down,
                m.latent_up,
                m.up_exps,
                m.down_exps,
                m.up_shexp,
                m.down_shexp,
            ] {
                let _ = backend.release_weight(h);
            }
        }
        if let Some(d) = &layer.dense {
            let _ = backend.release_weight(d.up);
            let _ = backend.release_weight(d.down);
        }
    }
}

fn expert_stride(w: &Weight, n_expert: usize) -> Result<usize> {
    let n_expert = n_expert.max(1);
    if !w.bytes.len().is_multiple_of(n_expert) {
        return Err(HalError::Shape(format!(
            "expert tensor bytes {} not divisible by {n_expert}",
            w.bytes.len()
        )));
    }
    Ok(w.bytes.len() / n_expert)
}

fn upload(backend: &dyn ComputeBackend, w: &Weight) -> Result<WeightHandle> {
    if w.kind == MatvecKind::Bf16 {
        let f = dequantize_tensor(GgmlType::Bf16, &w.bytes, w.rows * w.cols)
            .map_err(|e| error_map(e.to_string()))?;
        let bytes: Vec<u8> = f.iter().flat_map(|x| x.to_le_bytes()).collect();
        backend.upload_weight(&bytes)
    } else {
        backend.upload_weight(&w.bytes)
    }
}

fn gdp_forward(
    backend: &dyn ComputeBackend,
    w: &GdpWeights,
    bound: &BoundLayer,
    state: &mut GdpState,
    x: &[f32],
    cfg: &NemoChonkConfig,
    n_embd: usize,
) -> Result<Vec<f32>> {
    let b = bound.gdp.as_ref().unwrap();
    let h = cfg.ssm_heads;
    let d = cfg.ssm_state;
    let v = cfg.ssm_inner / h;
    let r = HOUSEHOLDER;
    let q = matvec_w(backend, &w.wq, b.wq, x)?;
    let k = matvec_w(backend, &w.wk, b.wk, x)?;
    let vv = matvec_w(backend, &w.wv, b.wv, x)?;
    let mut qkv = Vec::with_capacity(q.len() + k.len() + vv.len());
    qkv.extend_from_slice(&q);
    qkv.extend_from_slice(&k);
    qkv.extend_from_slice(&vv);
    let channels = qkv.len();
    let mixed = causal_conv_silu(&mut state.conv, &qkv, &w.conv, cfg.ssm_conv, channels);

    // Layout after conv: q [h, d], k [r, h, d] wait — llama.cpp views:
    // q: part(0, d, 1) -> [d, h]
    // k: part(h*d, d, r) -> [d, h, r]
    // v: part(h*d*(1+r), v, r) -> [v, h, r]
    let mut qh = mixed[0..h * d].to_vec();
    let mut kh = mixed[h * d..h * d + r * h * d].to_vec();
    let vh = mixed[h * d + r * h * d..].to_vec();
    gdn_l2_norm_heads(&mut qh, h, d);
    for step in 0..r {
        let off = step * h * d;
        gdn_l2_norm_heads(&mut kh[off..off + h * d], h, d);
    }

    let mut beta = matvec_w(backend, &w.beta, b.beta, x)?;
    for bta in &mut beta {
        *bta = sigmoid(*bta);
    }
    let mut alpha = matvec_w(backend, &w.alpha, b.alpha, x)?;
    for (i, a) in alpha.iter_mut().enumerate() {
        *a = softplus(*a + w.dt_bias[i]) * w.a[i];
    }

    let mut out_heads = vec![0.0f32; h * d];
    for head in 0..h {
        let s_off = head * d * d;
        // decay on first update
        let decay = alpha[head].exp();
        for s in &mut state.ssm[s_off..s_off + d * d] {
            *s *= decay;
        }
        for step in 0..r {
            let k_off = step * h * d + head * d;
            let v_off = step * h * v + head * v;
            let beta_h = beta[step * h + head];
            // pad v to d with zeros (llama.cpp square state)
            let mut vpad = vec![0.0f32; d];
            vpad[..v].copy_from_slice(&vh[v_off..v_off + v]);
            gated_delta_update(&mut state.ssm[s_off..s_off + d * d], &kh[k_off..k_off + d], &vpad, beta_h, d);
        }
        // read on last update; q lives on the last of r padded steps
        let q_off = head * d;
        let scale = 1.0 / (d as f32).sqrt();
        for j in 0..d {
            let mut sum = 0.0f32;
            for i in 0..d {
                // state stored as llama.cpp: s[j*d + i] = S[i][j]
                sum += state.ssm[s_off + j * d + i] * qh[q_off + i];
            }
            out_heads[head * d + j] = sum * scale;
        }
    }
    let mut gated = vec![0.0f32; h * v];
    let gate = matvec_w(backend, &w.wg, b.wg, x)?;
    for head in 0..h {
        for j in 0..v {
            gated[head * v + j] = out_heads[head * d + j] * silu(gate[head * v + j]);
        }
        rmsnorm_inplace(&mut gated[head * v..head * v + v], &vec![1.0; v], cfg.rms_eps);
    }
    // Converted GGUF stores ssm_norm as [inner] = [heads * v], matching llama.cpp.
    if w.norm.len() != h * v {
        return Err(HalError::Shape(format!(
            "ssm_norm length {} != inner {}",
            w.norm.len(),
            h * v
        )));
    }
    for i in 0..h * v {
        gated[i] *= w.norm[i];
    }
    let _ = n_embd;
    matvec_w(backend, &w.wo, b.wo, &gated)
}

#[allow(clippy::too_many_arguments)]
fn mqa_forward(
    backend: &dyn ComputeBackend,
    w: &MqaWeights,
    bound: &BoundLayer,
    state: &mut MqaState,
    x: &[f32],
    cfg: &NemoChonkConfig,
    n_embd: usize,
    pos: usize,
) -> Result<Vec<f32>> {
    let b = bound.mqa.as_ref().unwrap();
    let q = matvec_w(backend, &w.wq, b.wq, x)?;
    let k = matvec_w(backend, &w.wk, b.wk, x)?;
    let v = matvec_w(backend, &w.wv, b.wv, x)?;
    let hd = cfg.attn_dim;
    state.k[pos * hd..(pos + 1) * hd].copy_from_slice(&k[..hd]);
    state.v[pos * hd..(pos + 1) * hd].copy_from_slice(&v[..hd]);

    let mut ik = matvec_w(backend, &w.idx_k, b.idx_k, x)?;
    layernorm_inplace(&mut ik, &w.idx_k_norm, &w.idx_k_bias, cfg.norm_eps);
    state.idx_k[pos * cfg.indexer_dim..(pos + 1) * cfg.indexer_dim]
        .copy_from_slice(&ik[..cfg.indexer_dim]);

    let n_kv = pos + 1;
    let selected: Vec<usize> = if n_kv <= cfg.indexer_top_k {
        (0..n_kv).collect()
    } else {
        let mut xn = x.to_vec();
        layernorm_inplace(&mut xn, &w.idx_q_norm, &w.idx_q_bias, cfg.norm_eps);
        let mut iq = matvec_w(backend, &w.idx_q_b, b.idx_q_b, &xn)?;
        let mut weights = matvec_w(backend, &w.idx_proj, b.idx_proj, x)?;
        let scale = 1.0 / ((cfg.indexer_dim * cfg.indexer_heads) as f32).sqrt();
        for ww in &mut weights {
            *ww *= scale;
        }
        let mut scores = vec![0.0f32; n_kv];
        for t in 0..n_kv {
            let krow = &state.idx_k[t * cfg.indexer_dim..(t + 1) * cfg.indexer_dim];
            let mut score = 0.0f32;
            for h in 0..cfg.indexer_heads {
                let qrow = &iq[h * cfg.indexer_dim..(h + 1) * cfg.indexer_dim];
                let mut dot = 0.0f32;
                for d in 0..cfg.indexer_dim {
                    dot += qrow[d] * krow[d];
                }
                score += dot.max(0.0) * weights[h];
            }
            scores[t] = score;
        }
        let _ = &mut iq;
        top_k_indices(&scores, cfg.indexer_top_k)
    };

    let mut attn = vec![0.0f32; cfg.attn_heads * hd];
    let scale = 1.0 / (hd as f32).sqrt();
    for h in 0..cfg.attn_heads {
        let qh = &q[h * hd..(h + 1) * hd];
        let mut sc = Vec::with_capacity(selected.len());
        for &t in &selected {
            let kh = &state.k[t * hd..(t + 1) * hd];
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += qh[d] * kh[d];
            }
            sc.push(dot * scale);
        }
        softmax_inplace(&mut sc);
        for (si, &t) in selected.iter().enumerate() {
            let vh = &state.v[t * hd..(t + 1) * hd];
            for d in 0..hd {
                attn[h * hd + d] += sc[si] * vh[d];
            }
        }
    }
    let _ = n_embd;
    matvec_w(backend, &w.wo, b.wo, &attn)
}

fn moe_forward(
    backend: &dyn ComputeBackend,
    w: &MoeWeights,
    bound: &BoundLayer,
    x: &[f32],
    routed: &[f32],
    cfg: &NemoChonkConfig,
    n_embd: usize,
) -> Result<Vec<f32>> {
    let b = bound.moe.as_ref().unwrap();
    let logits = matvec_w(backend, &w.gate_inp, b.gate_inp, routed)?;
    let mut latent = matvec_w(backend, &w.latent_down, b.latent_down, routed)?;
    let mut probs: Vec<f32> = logits.iter().map(|v| sigmoid(*v)).collect();
    let mut selection = probs.clone();
    for (s, bias) in selection.iter_mut().zip(w.exp_probs_b.iter()) {
        *s += *bias;
    }
    let chosen = top_k_indices(&selection, cfg.n_expert_used);
    let mut expert_w: Vec<f32> = chosen.iter().map(|&i| probs[i]).collect();
    if cfg.expert_norm {
        let sum: f32 = expert_w.iter().sum::<f32>().max(6.103_515_6e-5);
        for ww in &mut expert_w {
            *ww /= sum;
        }
    }
    if cfg.expert_scale != 0.0 && cfg.expert_scale != 1.0 {
        for ww in &mut expert_w {
            *ww *= cfg.expert_scale;
        }
    }
    let _ = &mut probs;
    let n_expert = cfg.n_expert.max(1);
    let up_cols = w.up_exps.cols;
    let up_rows = w.up_exps.rows / n_expert;
    let down_cols = w.down_exps.cols;
    let down_rows = w.down_exps.rows / n_expert;
    let mut acc = vec![0.0f32; cfg.latent];
    for (slot, &e) in chosen.iter().enumerate() {
        let up_w = Weight {
            kind: w.up_exps.kind,
            bytes: Vec::new(),
            rows: up_rows,
            cols: up_cols,
        };
        let up = matvec_at(backend, &up_w, b.up_exps, e * b.up_stride, &latent)?;
        let mut hid = up;
        relu_sqr_clamp(&mut hid, RELU_CLAMP);
        let down_w = Weight {
            kind: w.down_exps.kind,
            bytes: Vec::new(),
            rows: down_rows,
            cols: down_cols,
        };
        let down = matvec_at(backend, &down_w, b.down_exps, e * b.down_stride, &hid)?;
        for i in 0..cfg.latent {
            acc[i] += expert_w[slot] * down[i];
        }
    }
    rmsnorm_inplace(&mut acc, &w.routed_norm, cfg.rms_eps);
    latent = acc;
    let mut shared = matvec_w(backend, &w.up_shexp, b.up_shexp, x)?;
    relu_sqr_clamp(&mut shared, RELU_CLAMP);
    let shared = matvec_w(backend, &w.down_shexp, b.down_shexp, &shared)?;
    let up = matvec_w(backend, &w.latent_up, b.latent_up, &latent)?;
    let mut out = shared;
    for i in 0..n_embd {
        out[i] += up[i];
    }
    Ok(out)
}

fn dense_ffn(
    backend: &dyn ComputeBackend,
    w: &DenseFfnWeights,
    bound: &BoundLayer,
    x: &[f32],
) -> Result<Vec<f32>> {
    let b = bound.dense.as_ref().unwrap();
    let mut up = matvec_w(backend, &w.up, b.up, x)?;
    relu_sqr_clamp(&mut up, RELU_CLAMP);
    matvec_w(backend, &w.down, b.down, &up)
}

fn matvec_w(backend: &dyn ComputeBackend, w: &Weight, handle: WeightHandle, x: &[f32]) -> Result<Vec<f32>> {
    matvec_at(backend, w, handle, 0, x)
}

fn matvec_at(
    backend: &dyn ComputeBackend,
    w: &Weight,
    handle: WeightHandle,
    byte_offset: usize,
    x: &[f32],
) -> Result<Vec<f32>> {
    let kind = if w.kind == MatvecKind::Bf16 {
        MatvecKind::F32
    } else {
        w.kind
    };
    let xb = backend.alloc_f32(w.cols)?;
    let mut xv = vec![0.0f32; w.cols];
    xv[..x.len().min(w.cols)].copy_from_slice(&x[..x.len().min(w.cols)]);
    xb.write_f32(&xv)?;
    let yb = backend.alloc_f32(w.rows)?;
    backend.matvec_at(kind, handle, byte_offset, xb.as_ref(), yb.as_ref(), w.rows, w.cols)?;
    yb.as_f32_slice()
}

fn kind_dtype(kind: MatvecKind) -> GgmlType {
    match kind {
        MatvecKind::F32 => GgmlType::F32,
        MatvecKind::F16 => GgmlType::F16,
        MatvecKind::Bf16 => GgmlType::Bf16,
        MatvecKind::Q8_0 => GgmlType::Q8_0,
        MatvecKind::Q4K => GgmlType::Q4K,
        MatvecKind::Q5K => GgmlType::Q5K,
        MatvecKind::Q6K => GgmlType::Q6K,
        MatvecKind::Mxfp4 => GgmlType::Mxfp4,
    }
}

fn hc_read(streams: &[f32], weights: &[f32], n_embd: usize, hc: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_embd];
    for s in 0..hc {
        let w = weights[s];
        for i in 0..n_embd {
            out[i] += w * streams[s * n_embd + i];
        }
    }
    out
}

fn hc_write(streams: &mut [f32], mix: &[f32], write: &[f32], update: &[f32], n_embd: usize, hc: usize) {
    // mix is [hc, hc] column-major? GGUF dims [3,3] = ne0=3, ne1=3. llama.cpp
    // build_lora_mm(mix, streams) with streams shaped [hc, n_embd*n_tokens] after reshape.
    // streams layout from ggml_repeat_4d of reshape_2d(x, 1, n_embd): ne = [hc, n_embd].
    // Memory: for each embd i, hc stream values contiguous? reshape_2d(x, 1, n_embd) is [1, n_embd],
    // repeat_4d to [hc, n_embd] so ne0=hc, ne1=n_embd. Memory: stream index fastest.
    // Our cache.streams is [hc][n_embd] with embd fastest — opposite!
    // llama.cpp read: build_lora_mm(weights, streams) with weights [hc] (ne0=hc) so
    // y[j] = sum_i W[i] * X[i, j] with X ne0=hc. So for each embd j, streams of hc.
    // I'll keep cache as [n_embd][hc] internally... currently I used [hc][n_embd].
    // hc_read above assumes [s * n_embd + i], i.e. [hc][n_embd]. Mix matmul:
    // new[dst, i] = sum_src mix[dst, src] * old[src, i] + write[dst] * update[i]
    let mut next = vec![0.0f32; hc * n_embd];
    for dst in 0..hc {
        for i in 0..n_embd {
            let mut acc = write[dst] * update[i];
            for src in 0..hc {
                // ggml mul_mat: mix ne0 is the contraction (src), ne1 is dst.
                acc += mix[dst * hc + src] * streams[src * n_embd + i];
            }
            next[dst * n_embd + i] = acc;
        }
    }
    streams.copy_from_slice(&next);
}

fn causal_conv_silu(state: &mut [f32], x: &[f32], w: &[f32], k: usize, channels: usize) -> Vec<f32> {
    // conv weight ggml [k, channels], memory: for each channel, k taps.
    let hist = k - 1;
    let mut out = vec![0.0f32; channels];
    for c in 0..channels {
        let mut sum = 0.0f32;
        for t in 0..hist {
            sum += state[t * channels + c] * w[c * k + t];
        }
        sum += x[c] * w[c * k + hist];
        out[c] = silu(sum);
    }
    if hist > 0 {
        for t in 0..hist - 1 {
            for c in 0..channels {
                state[t * channels + c] = state[(t + 1) * channels + c];
            }
        }
        for c in 0..channels {
            state[(hist - 1) * channels + c] = x[c];
        }
    }
    out
}

fn gated_delta_update(state: &mut [f32], k: &[f32], v: &[f32], beta: f32, d: usize) {
    let mut delta = vec![0.0f32; d];
    for j in 0..d {
        let mut sum = 0.0f32;
        for i in 0..d {
            sum += state[j * d + i] * k[i];
        }
        delta[j] = (v[j] - sum) * beta;
    }
    for j in 0..d {
        for i in 0..d {
            state[j * d + i] += delta[j] * k[i];
        }
    }
}

fn gdn_l2_norm_heads(x: &mut [f32], heads: usize, dim: usize) {
    // llama.cpp: scale(rms_norm(x, eps/n), 1/sqrt(n)) == L2 normalize with eps.
    for h in 0..heads {
        let row = &mut x[h * dim..(h + 1) * dim];
        let mut ss = 0.0f32;
        for &v in row.iter() {
            ss += v * v;
        }
        let inv = 1.0 / (ss + GDN_L2_EPS).sqrt();
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len() as f32;
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n + eps).sqrt();
    for (v, ww) in x.iter_mut().zip(w.iter()) {
        *v = *v * inv * *ww;
    }
}

fn layernorm_inplace(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let mut var = 0.0f32;
    for &v in x.iter() {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0 / (var / n + eps).sqrt();
    for i in 0..x.len() {
        x[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

fn relu_sqr_clamp(x: &mut [f32], limit: f32) {
    for v in x.iter_mut() {
        let t = if limit > 0.0 {
            (*v / limit).tanh() * limit
        } else {
            *v
        };
        let r = t.max(0.0);
        *v = r * r;
    }
}

fn softmax_inplace(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn top_k_indices(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(k.min(scores.len()));
    idx
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn tensor_weight(g: &GgufFile, name: &str) -> Result<Weight> {
    let t = g
        .tensor(name)
        .ok_or_else(|| error_map(format!("missing tensor '{name}'")))?;
    if !t.dtype.is_phase1() {
        return Err(error_map(format!(
            "tensor {name} dtype {} is not supported",
            t.dtype.name()
        )));
    }
    Ok(Weight {
        kind: t.dtype.into(),
        bytes: g.tensor_data(t).map_err(|e| error_map(e.to_string()))?.to_vec(),
        rows: t.nrows(),
        cols: t.ncols(),
    })
}

fn tensor_f32(g: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let w = tensor_weight(g, name)?;
    dequantize_tensor(kind_dtype(w.kind), &w.bytes, w.rows * w.cols).map_err(|e| error_map(e.to_string()))
}

fn tensor_f32_opt(g: &GgufFile, name: &str) -> Result<Option<Vec<f32>>> {
    if g.tensor(name).is_some() {
        Ok(Some(tensor_f32(g, name)?))
    } else {
        Ok(None)
    }
}

/// Apply the stored NemoChonk chat template for a single user turn.
pub fn apply_chat_template(prompt: &str, reasoning_effort: &str) -> String {
    let effort = match reasoning_effort {
        "low" | "high" | "max" => reasoning_effort,
        _ => "high",
    };
    // Matches the GGUF Jinja template: `tojson` emits a space after ':'.
    format!(
        "[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS][INST]{prompt}[/INST]"
    )
}
