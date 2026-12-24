//! NemoChonk NextN / MTP draft head.
//!
//! Graph matches llama.cpp `src/models/nemochonk.cpp` `build_mtp`:
//! `eh_proj(concat(rms(emb(tok), enorm), rms(h, hnorm)))` → sparse MQA + latent
//! MoE → `rms(..., shared_head_norm)` → shared `output.weight`.
//! The trunk hidden `h` is the post-`output_norm` vector (`t_h_nextn`).

use std::path::Path;
use std::sync::Arc;

use redpyre_formats::{dequantize_tensor, GgufFile};
use redpyre_hal::ops::{MatvecKind, WeightHandle};
use redpyre_hal::{ComputeBackend, HalError, Result};

use crate::error_map::error_map;
use crate::model::{BoundWeight, LoadedModel, Weight};
use crate::nemochonk::NemoChonkConfig;

const RELU_CLAMP: f32 = 16.0;

pub struct MtpWeights {
    pub layer: usize,
    pub cfg: NemoChonkConfig,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub eh_proj: Weight,
    pub shared_head_norm: Vec<f32>,
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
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
    pub pre_exp_norm: Option<Vec<f32>>,
    pub gate_inp: Weight,
    pub exp_probs_b: Vec<f32>,
    pub latent_down: Weight,
    pub latent_up: Weight,
    pub routed_norm: Vec<f32>,
    pub up_exps: Weight,
    pub down_exps: Weight,
    pub up_shexp: Weight,
    pub down_shexp: Weight,
    pub embed: Weight,
    pub lm_head: Weight,
}

pub struct MtpRuntime {
    weights: MtpWeights,
    bound: MtpBound,
    cache: MtpCache,
    snap: Option<MtpCacheHost>,
    last_hidden: Vec<f32>,
    shared_embed: bool,
    shared_head: bool,
    batch: Option<MtpBatch>,
}

struct MtpBatch {
    cap: usize,
    ids: Box<dyn redpyre_hal::Buffer>,
    e: Box<dyn redpyre_hal::Buffer>,
    h: Box<dyn redpyre_hal::Buffer>,
    cat: Box<dyn redpyre_hal::Buffer>,
    x: Box<dyn redpyre_hal::Buffer>,
    cur: Box<dyn redpyre_hal::Buffer>,
    residual: Box<dyn redpyre_hal::Buffer>,
    routed: Box<dyn redpyre_hal::Buffer>,
    q: Box<dyn redpyre_hal::Buffer>,
    k: Box<dyn redpyre_hal::Buffer>,
    v: Box<dyn redpyre_hal::Buffer>,
    idx: Box<dyn redpyre_hal::Buffer>,
    idx_norm: Box<dyn redpyre_hal::Buffer>,
    iq: Box<dyn redpyre_hal::Buffer>,
    idx_w: Box<dyn redpyre_hal::Buffer>,
    attn: Box<dyn redpyre_hal::Buffer>,
    mixed: Box<dyn redpyre_hal::Buffer>,
    route_logits: Box<dyn redpyre_hal::Buffer>,
    latent: Box<dyn redpyre_hal::Buffer>,
    moe_ids: Box<dyn redpyre_hal::Buffer>,
    moe_w: Box<dyn redpyre_hal::Buffer>,
    tok: Box<dyn redpyre_hal::Buffer>,
    scale: Box<dyn redpyre_hal::Buffer>,
    expert_id: Box<dyn redpyre_hal::Buffer>,
    slot_row: Box<dyn redpyre_hal::Buffer>,
    gathered: Box<dyn redpyre_hal::Buffer>,
    expert_up: Box<dyn redpyre_hal::Buffer>,
    expert_down: Box<dyn redpyre_hal::Buffer>,
    shared_up: Box<dyn redpyre_hal::Buffer>,
    shared: Box<dyn redpyre_hal::Buffer>,
    up: Box<dyn redpyre_hal::Buffer>,
    update: Box<dyn redpyre_hal::Buffer>,
    hidden: Box<dyn redpyre_hal::Buffer>,
}

struct MtpBound {
    enorm: Box<dyn redpyre_hal::Buffer>,
    hnorm: Box<dyn redpyre_hal::Buffer>,
    eh_proj: BoundWeight,
    shared_head_norm: Box<dyn redpyre_hal::Buffer>,
    attn_norm: Box<dyn redpyre_hal::Buffer>,
    ffn_norm: Box<dyn redpyre_hal::Buffer>,
    wq: BoundWeight,
    wk: BoundWeight,
    wv: BoundWeight,
    wo: BoundWeight,
    idx_q_norm: Box<dyn redpyre_hal::Buffer>,
    idx_q_bias: Box<dyn redpyre_hal::Buffer>,
    idx_k_norm: Box<dyn redpyre_hal::Buffer>,
    idx_k_bias: Box<dyn redpyre_hal::Buffer>,
    idx_q_b: BoundWeight,
    idx_k: BoundWeight,
    idx_proj: BoundWeight,
    pre_exp_norm: Option<Box<dyn redpyre_hal::Buffer>>,
    gate_inp: BoundWeight,
    exp_probs_b: Box<dyn redpyre_hal::Buffer>,
    latent_down: BoundWeight,
    latent_up: BoundWeight,
    routed_norm: Box<dyn redpyre_hal::Buffer>,
    up_exps: BoundWeight,
    down_exps: BoundWeight,
    up_shexp: BoundWeight,
    down_shexp: BoundWeight,
    up_stride: usize,
    down_stride: usize,
    embed: Option<BoundWeight>,
    lm_head: Option<BoundWeight>,
}

struct MtpCache {
    k: Box<dyn redpyre_hal::Buffer>,
    v: Box<dyn redpyre_hal::Buffer>,
    idx_k: Box<dyn redpyre_hal::Buffer>,
    len: usize,
    max_seq: usize,
    scratch: MtpScratch,
}

struct MtpScratch {
    e: Box<dyn redpyre_hal::Buffer>,
    h: Box<dyn redpyre_hal::Buffer>,
    cat: Box<dyn redpyre_hal::Buffer>,
    x: Box<dyn redpyre_hal::Buffer>,
    cur: Box<dyn redpyre_hal::Buffer>,
    residual: Box<dyn redpyre_hal::Buffer>,
    routed: Box<dyn redpyre_hal::Buffer>,
    q: Box<dyn redpyre_hal::Buffer>,
    k: Box<dyn redpyre_hal::Buffer>,
    v: Box<dyn redpyre_hal::Buffer>,
    idx_row: Box<dyn redpyre_hal::Buffer>,
    iq: Box<dyn redpyre_hal::Buffer>,
    idx_w: Box<dyn redpyre_hal::Buffer>,
    scores: Box<dyn redpyre_hal::Buffer>,
    indices: Box<dyn redpyre_hal::Buffer>,
    attn: Box<dyn redpyre_hal::Buffer>,
    mixed: Box<dyn redpyre_hal::Buffer>,
    route_logits: Box<dyn redpyre_hal::Buffer>,
    latent: Box<dyn redpyre_hal::Buffer>,
    ids: Box<dyn redpyre_hal::Buffer>,
    expert_w: Box<dyn redpyre_hal::Buffer>,
    expert_up: Box<dyn redpyre_hal::Buffer>,
    expert_down: Box<dyn redpyre_hal::Buffer>,
    acc: Box<dyn redpyre_hal::Buffer>,
    shared: Box<dyn redpyre_hal::Buffer>,
    up: Box<dyn redpyre_hal::Buffer>,
    update: Box<dyn redpyre_hal::Buffer>,
    hidden: Box<dyn redpyre_hal::Buffer>,
    logits: Box<dyn redpyre_hal::Buffer>,
}

#[derive(Clone)]
struct MtpCacheHost {
    len: usize,
    last_hidden: Vec<f32>,
}

impl MtpWeights {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let g = GgufFile::open(path.as_ref()).map_err(|e| error_map(e.to_string()))?;
        if !g.architecture().eq_ignore_ascii_case("nemochonk") {
            return Err(error_map("MTP GGUF architecture must be nemochonk"));
        }
        let nextn = g
            .metadata_u64("nemochonk.nextn_predict_layers")
            .or_else(|| g.metadata_u64("nextn_predict_layers"))
            .unwrap_or(0);
        if nextn == 0 {
            return Err(error_map("MTP GGUF is missing nextn_predict_layers"));
        }
        let n_layer =
            g.metadata_u64("nemochonk.block_count")
                .ok_or_else(|| error_map("MTP GGUF missing block_count"))? as usize;
        if n_layer == 0 {
            return Err(error_map("MTP GGUF block_count is 0"));
        }
        let n_embd = g
            .metadata_u64("nemochonk.embedding_length")
            .ok_or_else(|| error_map("MTP GGUF missing embedding_length"))?
            as usize;
        let cfg = crate::nemochonk::parse_config(&g, n_layer, n_embd)?;
        let il = n_layer - 1;
        if cfg.is_gdp(il) || !cfg.is_moe(il) {
            return Err(error_map(
                "NemoChonk MTP layer must be sparse MQA + latent MoE",
            ));
        }
        let p = |s: &str| format!("blk.{il}.{s}");
        let embed = tensor_weight(&g, "token_embd.weight")?;
        let lm_head = tensor_weight(&g, "output.weight")?;
        let n_vocab = embed.rows.max(lm_head.rows);
        Ok(Self {
            layer: il,
            cfg,
            n_embd,
            n_vocab,
            enorm: tensor_f32(&g, &p("nextn.enorm.weight"))?,
            hnorm: tensor_f32(&g, &p("nextn.hnorm.weight"))?,
            eh_proj: tensor_weight(&g, &p("nextn.eh_proj.weight"))?,
            shared_head_norm: tensor_f32(&g, &p("nextn.shared_head_norm.weight"))?,
            attn_norm: tensor_f32(&g, &p("attn_norm.weight"))?,
            ffn_norm: tensor_f32(&g, &p("ffn_norm.weight"))?,
            wq: tensor_weight(&g, &p("attn_q.weight"))?,
            wk: tensor_weight(&g, &p("attn_k.weight"))?,
            wv: tensor_weight(&g, &p("attn_v.weight"))?,
            wo: tensor_weight(&g, &p("attn_output.weight"))?,
            idx_q_norm: tensor_f32(&g, &p("indexer.q_norm.weight"))?,
            idx_q_bias: tensor_f32(&g, &p("indexer.q_norm.bias"))?,
            idx_k_norm: tensor_f32(&g, &p("indexer.k_norm.weight"))?,
            idx_k_bias: tensor_f32(&g, &p("indexer.k_norm.bias"))?,
            idx_q_b: tensor_weight(&g, &p("indexer.attn_q_b.weight"))?,
            idx_k: tensor_weight(&g, &p("indexer.attn_k.weight"))?,
            idx_proj: tensor_weight(&g, &p("indexer.proj.weight"))?,
            pre_exp_norm: tensor_f32_opt(&g, &p("ffn_pre_exp_norm.weight"))?,
            gate_inp: tensor_weight(&g, &p("ffn_gate_inp.weight"))?,
            exp_probs_b: tensor_f32(&g, &p("exp_probs_b.bias"))?,
            latent_down: tensor_weight(&g, &p("ffn_latent_down.weight"))?,
            latent_up: tensor_weight(&g, &p("ffn_latent_up.weight"))?,
            routed_norm: tensor_f32(&g, &p("ffn_routed_norm.weight"))?,
            up_exps: tensor_weight(&g, &p("ffn_up_exps.weight"))?,
            down_exps: tensor_weight(&g, &p("ffn_down_exps.weight"))?,
            up_shexp: tensor_weight(&g, &p("ffn_up_shexp.weight"))?,
            down_shexp: tensor_weight(&g, &p("ffn_down_shexp.weight"))?,
            embed,
            lm_head,
        })
    }
}

impl MtpRuntime {
    pub fn bind(
        backend: &Arc<dyn ComputeBackend>,
        weights: MtpWeights,
        base: &LoadedModel,
        max_seq: usize,
        embed_h: WeightHandle,
        lm_head_h: WeightHandle,
    ) -> Result<Self> {
        let _ = (embed_h, lm_head_h);
        if weights.n_embd != base.config.n_embd {
            return Err(error_map(format!(
                "MTP embedding_length {} does not match base {}",
                weights.n_embd, base.config.n_embd
            )));
        }
        let shared_embed = weights.embed.rows == base.embed.rows
            && weights.embed.cols == base.embed.cols
            && weights.embed.kind == base.embed.kind;
        let shared_head = weights.lm_head.rows == base.lm_head.rows
            && weights.lm_head.cols == base.lm_head.cols
            && weights.lm_head.kind == base.lm_head.kind;
        let n_expert = weights.cfg.n_expert.max(1);
        let bound = MtpBound {
            enorm: upload_f32(backend, &weights.enorm)?,
            hnorm: upload_f32(backend, &weights.hnorm)?,
            eh_proj: BoundWeight::bind(backend, &weights.eh_proj.bytes)?,
            shared_head_norm: upload_f32(backend, &weights.shared_head_norm)?,
            attn_norm: upload_f32(backend, &weights.attn_norm)?,
            ffn_norm: upload_f32(backend, &weights.ffn_norm)?,
            wq: BoundWeight::bind(backend, &weights.wq.bytes)?,
            wk: BoundWeight::bind(backend, &weights.wk.bytes)?,
            wv: BoundWeight::bind(backend, &weights.wv.bytes)?,
            wo: BoundWeight::bind(backend, &weights.wo.bytes)?,
            idx_q_norm: upload_f32(backend, &weights.idx_q_norm)?,
            idx_q_bias: upload_f32(backend, &weights.idx_q_bias)?,
            idx_k_norm: upload_f32(backend, &weights.idx_k_norm)?,
            idx_k_bias: upload_f32(backend, &weights.idx_k_bias)?,
            idx_q_b: BoundWeight::bind(backend, &weights.idx_q_b.bytes)?,
            idx_k: BoundWeight::bind(backend, &weights.idx_k.bytes)?,
            idx_proj: BoundWeight::bind(backend, &weights.idx_proj.bytes)?,
            pre_exp_norm: weights
                .pre_exp_norm
                .as_ref()
                .map(|v| upload_f32(backend, v))
                .transpose()?,
            gate_inp: BoundWeight::bind(backend, &weights.gate_inp.bytes)?,
            exp_probs_b: upload_f32(backend, &weights.exp_probs_b)?,
            latent_down: BoundWeight::bind(backend, &weights.latent_down.bytes)?,
            latent_up: BoundWeight::bind(backend, &weights.latent_up.bytes)?,
            routed_norm: upload_f32(backend, &weights.routed_norm)?,
            up_exps: BoundWeight::bind(backend, &weights.up_exps.bytes)?,
            down_exps: BoundWeight::bind(backend, &weights.down_exps.bytes)?,
            up_shexp: BoundWeight::bind(backend, &weights.up_shexp.bytes)?,
            down_shexp: BoundWeight::bind(backend, &weights.down_shexp.bytes)?,
            up_stride: expert_stride(&weights.up_exps, n_expert)?,
            down_stride: expert_stride(&weights.down_exps, n_expert)?,
            embed: if shared_embed {
                None
            } else {
                Some(BoundWeight::bind(backend, &weights.embed.bytes)?)
            },
            lm_head: if shared_head {
                None
            } else {
                Some(BoundWeight::bind(backend, &weights.lm_head.bytes)?)
            },
        };
        let cfg = &weights.cfg;
        let n_embd = weights.n_embd;
        let n_vocab = weights.n_vocab.max(base.config.n_vocab);
        let expert_up = weights.up_exps.rows / n_expert;
        let cache = MtpCache {
            k: zero_buf(backend.as_ref(), max_seq * cfg.attn_dim)?,
            v: zero_buf(backend.as_ref(), max_seq * cfg.attn_dim)?,
            idx_k: zero_buf(backend.as_ref(), max_seq * cfg.indexer_dim)?,
            len: 0,
            max_seq,
            scratch: MtpScratch {
                e: backend.alloc_f32(n_embd)?,
                h: backend.alloc_f32(n_embd)?,
                cat: backend.alloc_f32(n_embd * 2)?,
                x: backend.alloc_f32(n_embd)?,
                cur: backend.alloc_f32(n_embd)?,
                residual: backend.alloc_f32(n_embd)?,
                routed: backend.alloc_f32(n_embd)?,
                q: backend.alloc_f32((cfg.attn_heads * cfg.attn_dim).max(1))?,
                k: backend.alloc_f32(cfg.attn_dim.max(1))?,
                v: backend.alloc_f32(cfg.attn_dim.max(1))?,
                idx_row: backend.alloc_f32(cfg.indexer_dim.max(1))?,
                iq: backend.alloc_f32((cfg.indexer_heads * cfg.indexer_dim).max(1))?,
                idx_w: backend.alloc_f32(cfg.indexer_heads.max(1))?,
                scores: backend.alloc_f32(max_seq.max(1))?,
                indices: backend.alloc_f32(cfg.indexer_top_k.max(1))?,
                attn: backend.alloc_f32((cfg.attn_heads * cfg.attn_dim).max(1))?,
                mixed: backend.alloc_f32(n_embd)?,
                route_logits: backend.alloc_f32(cfg.n_expert.max(1))?,
                latent: backend.alloc_f32(cfg.latent.max(1))?,
                ids: backend.alloc_f32(cfg.n_expert_used.max(1))?,
                expert_w: backend.alloc_f32(cfg.n_expert_used.max(1))?,
                expert_up: backend.alloc_f32(expert_up.max(1) * cfg.n_expert_used.max(1))?,
                expert_down: backend.alloc_f32(cfg.latent.max(1) * cfg.n_expert_used.max(1))?,
                acc: backend.alloc_f32(cfg.latent.max(1))?,
                shared: backend.alloc_f32(weights.up_shexp.rows.max(1))?,
                up: backend.alloc_f32(n_embd)?,
                update: backend.alloc_f32(n_embd)?,
                hidden: backend.alloc_f32(n_embd)?,
                logits: backend.alloc_f32(n_vocab.max(1))?,
            },
        };
        let mut weights = weights;
        weights.embed.bytes.clear();
        weights.embed.bytes.shrink_to_fit();
        weights.lm_head.bytes.clear();
        weights.lm_head.bytes.shrink_to_fit();
        Ok(Self {
            weights,
            bound,
            cache,
            snap: None,
            last_hidden: Vec::new(),
            shared_embed,
            shared_head,
            batch: None,
        })
    }

    pub fn shared_embed(&self) -> bool {
        self.shared_embed
    }

    pub fn shared_head(&self) -> bool {
        self.shared_head
    }

    pub fn cache_len(&self) -> usize {
        self.cache.len
    }

    pub fn last_hidden(&self) -> &[f32] {
        &self.last_hidden
    }

    pub fn reset(&mut self) -> Result<()> {
        self.cache.len = 0;
        self.last_hidden.clear();
        self.snap = None;
        Ok(())
    }

    pub fn snapshot(&mut self) -> Result<()> {
        self.snap = Some(MtpCacheHost {
            len: self.cache.len,
            last_hidden: self.last_hidden.clone(),
        });
        Ok(())
    }

    pub fn restore(&mut self) -> Result<()> {
        let snap = self
            .snap
            .as_ref()
            .ok_or_else(|| error_map("no MTP cache snapshot to restore"))?;
        self.cache.len = snap.len;
        self.last_hidden = snap.last_hidden.clone();
        Ok(())
    }

    pub fn truncate(&mut self, len: usize) {
        self.cache.len = len.min(self.cache.len);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        backend: &dyn ComputeBackend,
        base: &LoadedModel,
        embed_h: WeightHandle,
        lm_head_h: WeightHandle,
        hidden: &[f32],
        token: u32,
        read_logits: bool,
    ) -> Result<Vec<f32>> {
        if self.cache.len >= self.cache.max_seq {
            return Err(HalError::Shape("MTP context overflow".into()));
        }
        if hidden.len() < self.weights.n_embd {
            return Err(error_map("MTP hidden state is shorter than n_embd"));
        }
        self.cache
            .scratch
            .h
            .write_f32(&hidden[..self.weights.n_embd])?;
        self.forward_loaded(backend, base, embed_h, lm_head_h, token, read_logits)
    }

    /// MTP step that copies NextN `h` from a device buffer instead of the host.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_hidden_buf(
        &mut self,
        backend: &dyn ComputeBackend,
        base: &LoadedModel,
        embed_h: WeightHandle,
        lm_head_h: WeightHandle,
        hidden: &dyn redpyre_hal::Buffer,
        hidden_off: usize,
        token: u32,
        read_logits: bool,
    ) -> Result<Vec<f32>> {
        backend.copy_slice(
            hidden,
            hidden_off,
            self.cache.scratch.h.as_ref(),
            0,
            self.weights.n_embd,
        )?;
        self.forward_loaded(backend, base, embed_h, lm_head_h, token, read_logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_loaded(
        &mut self,
        backend: &dyn ComputeBackend,
        base: &LoadedModel,
        embed_h: WeightHandle,
        lm_head_h: WeightHandle,
        token: u32,
        read_logits: bool,
    ) -> Result<Vec<f32>> {
        if self.cache.len >= self.cache.max_seq {
            return Err(HalError::Shape("MTP context overflow".into()));
        }
        let n_embd = self.weights.n_embd;
        let n_vocab = self.weights.n_vocab.max(base.config.n_vocab);
        let embed_kind = if self.shared_embed {
            base.embed.kind
        } else {
            self.weights.embed.kind
        };
        let embed_handle = if self.shared_embed {
            embed_h
        } else {
            self.bound.embed.as_ref().unwrap().h()
        };
        backend.embed(
            embed_kind,
            embed_handle,
            token,
            self.cache.scratch.e.as_ref(),
            n_embd,
            n_vocab,
        )?;
        backend.rmsnorm_buf(
            self.cache.scratch.e.as_ref(),
            self.bound.enorm.as_ref(),
            self.cache.scratch.e.as_ref(),
            n_embd,
            self.weights.cfg.rms_eps,
        )?;
        backend.rmsnorm_buf(
            self.cache.scratch.h.as_ref(),
            self.bound.hnorm.as_ref(),
            self.cache.scratch.h.as_ref(),
            n_embd,
            self.weights.cfg.rms_eps,
        )?;
        backend.copy_slice(
            self.cache.scratch.e.as_ref(),
            0,
            self.cache.scratch.cat.as_ref(),
            0,
            n_embd,
        )?;
        backend.copy_slice(
            self.cache.scratch.h.as_ref(),
            0,
            self.cache.scratch.cat.as_ref(),
            n_embd,
            n_embd,
        )?;
        backend.matvec_at(
            self.weights.eh_proj.kind,
            self.bound.eh_proj.h(),
            0,
            self.cache.scratch.cat.as_ref(),
            self.cache.scratch.x.as_ref(),
            self.weights.eh_proj.rows,
            self.weights.eh_proj.cols,
        )?;
        backend.copy(
            self.cache.scratch.x.as_ref(),
            self.cache.scratch.residual.as_ref(),
            n_embd,
        )?;
        backend.rmsnorm_buf(
            self.cache.scratch.x.as_ref(),
            self.bound.attn_norm.as_ref(),
            self.cache.scratch.cur.as_ref(),
            n_embd,
            self.weights.cfg.rms_eps,
        )?;
        self.mqa(backend)?;
        backend.add(
            self.cache.scratch.residual.as_ref(),
            self.cache.scratch.mixed.as_ref(),
            self.cache.scratch.residual.as_ref(),
            n_embd,
        )?;
        backend.rmsnorm_buf(
            self.cache.scratch.residual.as_ref(),
            self.bound.ffn_norm.as_ref(),
            self.cache.scratch.cur.as_ref(),
            n_embd,
            self.weights.cfg.rms_eps,
        )?;
        if let Some(pre) = &self.bound.pre_exp_norm {
            backend.rmsnorm_buf(
                self.cache.scratch.x.as_ref(),
                pre.as_ref(),
                self.cache.scratch.routed.as_ref(),
                n_embd,
                self.weights.cfg.rms_eps,
            )?;
        } else {
            backend.copy(
                self.cache.scratch.cur.as_ref(),
                self.cache.scratch.routed.as_ref(),
                n_embd,
            )?;
        }
        self.moe(backend)?;
        backend.add(
            self.cache.scratch.residual.as_ref(),
            self.cache.scratch.update.as_ref(),
            self.cache.scratch.residual.as_ref(),
            n_embd,
        )?;
        backend.rmsnorm_buf(
            self.cache.scratch.residual.as_ref(),
            self.bound.shared_head_norm.as_ref(),
            self.cache.scratch.hidden.as_ref(),
            n_embd,
            self.weights.cfg.rms_eps,
        )?;
        self.cache.len += 1;
        if !read_logits {
            return Ok(Vec::new());
        }
        self.last_hidden = self
            .cache
            .scratch
            .hidden
            .as_f32_slice()?
            .into_iter()
            .take(n_embd)
            .collect();
        let head_kind = if self.shared_head {
            base.lm_head.kind
        } else {
            self.weights.lm_head.kind
        };
        let head_handle = if self.shared_head {
            lm_head_h
        } else {
            self.bound.lm_head.as_ref().unwrap().h()
        };
        let rows = if self.shared_head {
            base.lm_head.rows
        } else {
            self.weights.lm_head.rows
        };
        let cols = if self.shared_head {
            base.lm_head.cols
        } else {
            self.weights.lm_head.cols
        };
        backend.matvec_at(
            head_kind,
            head_handle,
            0,
            self.cache.scratch.hidden.as_ref(),
            self.cache.scratch.logits.as_ref(),
            rows,
            cols,
        )?;
        let logits = self.cache.scratch.logits.as_f32_slice()?;
        Ok(logits.into_iter().take(n_vocab.max(1)).collect())
    }

    fn mqa(&mut self, backend: &dyn ComputeBackend) -> Result<()> {
        let cfg = &self.weights.cfg;
        let hd = cfg.attn_dim;
        let pos = self.cache.len;
        mv(
            backend,
            self.weights.wq.kind,
            self.bound.wq.h(),
            self.cache.scratch.cur.as_ref(),
            self.cache.scratch.q.as_ref(),
            self.weights.wq.rows,
            self.weights.wq.cols,
        )?;
        mv(
            backend,
            self.weights.wk.kind,
            self.bound.wk.h(),
            self.cache.scratch.cur.as_ref(),
            self.cache.scratch.k.as_ref(),
            self.weights.wk.rows,
            self.weights.wk.cols,
        )?;
        mv(
            backend,
            self.weights.wv.kind,
            self.bound.wv.h(),
            self.cache.scratch.cur.as_ref(),
            self.cache.scratch.v.as_ref(),
            self.weights.wv.rows,
            self.weights.wv.cols,
        )?;
        backend.write_row(
            self.cache.scratch.k.as_ref(),
            self.cache.k.as_ref(),
            pos,
            hd,
        )?;
        backend.write_row(
            self.cache.scratch.v.as_ref(),
            self.cache.v.as_ref(),
            pos,
            hd,
        )?;
        mv(
            backend,
            self.weights.idx_k.kind,
            self.bound.idx_k.h(),
            self.cache.scratch.cur.as_ref(),
            self.cache.scratch.idx_row.as_ref(),
            self.weights.idx_k.rows,
            self.weights.idx_k.cols,
        )?;
        backend.layernorm(
            self.cache.scratch.idx_row.as_ref(),
            self.bound.idx_k_norm.as_ref(),
            self.bound.idx_k_bias.as_ref(),
            self.cache.scratch.idx_row.as_ref(),
            cfg.indexer_dim,
            cfg.norm_eps,
        )?;
        backend.write_row(
            self.cache.scratch.idx_row.as_ref(),
            self.cache.idx_k.as_ref(),
            pos,
            cfg.indexer_dim,
        )?;
        let n_kv = pos + 1;
        let ksel = if n_kv <= cfg.indexer_top_k {
            backend.fill_iota(self.cache.scratch.indices.as_ref(), n_kv)?;
            n_kv
        } else {
            backend.layernorm(
                self.cache.scratch.cur.as_ref(),
                self.bound.idx_q_norm.as_ref(),
                self.bound.idx_q_bias.as_ref(),
                self.cache.scratch.hidden.as_ref(),
                self.weights.n_embd,
                cfg.norm_eps,
            )?;
            mv(
                backend,
                self.weights.idx_q_b.kind,
                self.bound.idx_q_b.h(),
                self.cache.scratch.hidden.as_ref(),
                self.cache.scratch.iq.as_ref(),
                self.weights.idx_q_b.rows,
                self.weights.idx_q_b.cols,
            )?;
            mv(
                backend,
                self.weights.idx_proj.kind,
                self.bound.idx_proj.h(),
                self.cache.scratch.cur.as_ref(),
                self.cache.scratch.idx_w.as_ref(),
                self.weights.idx_proj.rows,
                self.weights.idx_proj.cols,
            )?;
            let scale = 1.0 / ((cfg.indexer_dim * cfg.indexer_heads) as f32).sqrt();
            backend.indexer_scores(
                self.cache.scratch.iq.as_ref(),
                self.cache.idx_k.as_ref(),
                self.cache.scratch.idx_w.as_ref(),
                self.cache.scratch.scores.as_ref(),
                cfg.indexer_heads,
                cfg.indexer_dim,
                n_kv,
                scale,
            )?;
            backend.topk_indices(
                self.cache.scratch.scores.as_ref(),
                self.cache.scratch.indices.as_ref(),
                n_kv,
                cfg.indexer_top_k,
            )?;
            cfg.indexer_top_k
        };
        backend.sparse_mqa(
            self.cache.scratch.q.as_ref(),
            self.cache.k.as_ref(),
            self.cache.v.as_ref(),
            self.cache.scratch.indices.as_ref(),
            self.cache.scratch.attn.as_ref(),
            cfg.attn_heads,
            hd,
            ksel,
        )?;
        mv(
            backend,
            self.weights.wo.kind,
            self.bound.wo.h(),
            self.cache.scratch.attn.as_ref(),
            self.cache.scratch.mixed.as_ref(),
            self.weights.wo.rows,
            self.weights.wo.cols,
        )?;
        Ok(())
    }

    fn moe(&mut self, backend: &dyn ComputeBackend) -> Result<()> {
        let cfg = &self.weights.cfg;
        mv(
            backend,
            self.weights.gate_inp.kind,
            self.bound.gate_inp.h(),
            self.cache.scratch.routed.as_ref(),
            self.cache.scratch.route_logits.as_ref(),
            self.weights.gate_inp.rows,
            self.weights.gate_inp.cols,
        )?;
        mv(
            backend,
            self.weights.latent_down.kind,
            self.bound.latent_down.h(),
            self.cache.scratch.routed.as_ref(),
            self.cache.scratch.latent.as_ref(),
            self.weights.latent_down.rows,
            self.weights.latent_down.cols,
        )?;
        backend.moe_route(
            self.cache.scratch.route_logits.as_ref(),
            self.bound.exp_probs_b.as_ref(),
            self.cache.scratch.ids.as_ref(),
            self.cache.scratch.expert_w.as_ref(),
            cfg.n_expert,
            cfg.n_expert_used,
            cfg.router_bias_on_logits,
            cfg.expert_norm,
            cfg.expert_scale,
        )?;
        let n_expert = cfg.n_expert.max(1);
        let up_rows = self.weights.up_exps.rows / n_expert;
        let up_cols = self.weights.up_exps.cols;
        let down_rows = self.weights.down_exps.rows / n_expert;
        let down_cols = self.weights.down_exps.cols;
        backend.fill_zero(self.cache.scratch.acc.as_ref(), cfg.latent)?;
        let used = cfg.n_expert_used.max(1);
        backend.matvec_id_n(
            self.weights.up_exps.kind,
            self.bound.up_exps.h(),
            self.cache.scratch.ids.as_ref(),
            used,
            self.bound.up_stride,
            self.cache.scratch.latent.as_ref(),
            self.cache.scratch.expert_up.as_ref(),
            up_rows,
            up_cols,
            0,
            up_rows,
        )?;
        backend.relu_sqr_clamp(
            self.cache.scratch.expert_up.as_ref(),
            used * up_rows,
            RELU_CLAMP,
        )?;
        backend.matvec_id_n(
            self.weights.down_exps.kind,
            self.bound.down_exps.h(),
            self.cache.scratch.ids.as_ref(),
            used,
            self.bound.down_stride,
            self.cache.scratch.expert_up.as_ref(),
            self.cache.scratch.expert_down.as_ref(),
            down_rows,
            down_cols,
            up_rows,
            down_rows,
        )?;
        backend.add_scaled_slots(
            self.cache.scratch.expert_down.as_ref(),
            self.cache.scratch.expert_w.as_ref(),
            self.cache.scratch.acc.as_ref(),
            cfg.latent,
            used,
        )?;
        backend.rmsnorm_buf(
            self.cache.scratch.acc.as_ref(),
            self.bound.routed_norm.as_ref(),
            self.cache.scratch.latent.as_ref(),
            cfg.latent,
            cfg.rms_eps,
        )?;
        mv(
            backend,
            self.weights.up_shexp.kind,
            self.bound.up_shexp.h(),
            self.cache.scratch.cur.as_ref(),
            self.cache.scratch.shared.as_ref(),
            self.weights.up_shexp.rows,
            self.weights.up_shexp.cols,
        )?;
        backend.relu_sqr_clamp(
            self.cache.scratch.shared.as_ref(),
            self.weights.up_shexp.rows,
            RELU_CLAMP,
        )?;
        mv(
            backend,
            self.weights.down_shexp.kind,
            self.bound.down_shexp.h(),
            self.cache.scratch.shared.as_ref(),
            self.cache.scratch.update.as_ref(),
            self.weights.down_shexp.rows,
            self.weights.down_shexp.cols,
        )?;
        mv(
            backend,
            self.weights.latent_up.kind,
            self.bound.latent_up.h(),
            self.cache.scratch.latent.as_ref(),
            self.cache.scratch.up.as_ref(),
            self.weights.latent_up.rows,
            self.weights.latent_up.cols,
        )?;
        backend.add_scaled(
            self.cache.scratch.update.as_ref(),
            self.cache.scratch.up.as_ref(),
            self.cache.scratch.update.as_ref(),
            self.weights.n_embd,
            1.0,
        )?;
        Ok(())
    }

    /// Sequential prompt prime used by tests as the lossless reference.
    #[allow(clippy::too_many_arguments)]
    pub fn prime_hidden_tokens_sequential(
        &mut self,
        backend: &dyn ComputeBackend,
        base: &LoadedModel,
        embed_h: WeightHandle,
        lm_head_h: WeightHandle,
        hidden: &dyn redpyre_hal::Buffer,
        tokens: &[u32],
    ) -> Result<()> {
        let n_embd = self.weights.n_embd;
        for i in 0..tokens.len().saturating_sub(1) {
            self.forward_hidden_buf(
                backend,
                base,
                embed_h,
                lm_head_h,
                hidden,
                i * n_embd,
                tokens[i + 1],
                false,
            )?;
        }
        Ok(())
    }

    /// Batched NextN prime over prompt hidden rows `0..tokens.len()-1` and
    /// next-token ids `tokens[1..]`. Decode stays on the single-token path.
    pub fn prime_hidden_tokens(
        &mut self,
        backend: &dyn ComputeBackend,
        base: &LoadedModel,
        embed_h: WeightHandle,
        hidden: &dyn redpyre_hal::Buffer,
        tokens: &[u32],
    ) -> Result<()> {
        let n = tokens.len().saturating_sub(1);
        if n == 0 {
            return Ok(());
        }
        if self.cache.len + n > self.cache.max_seq {
            return Err(HalError::Shape("MTP context overflow".into()));
        }
        if tokens
            .iter()
            .any(|&t| t as usize >= self.weights.n_vocab.max(base.config.n_vocab).max(1))
        {
            return Err(error_map("MTP prime token id is outside the vocabulary"));
        }
        const CHUNK: usize = 512;
        self.ensure_batch(backend, n.min(CHUNK))?;
        let mut off = 0usize;
        while off < n {
            let cn = (n - off).min(CHUNK);
            self.prime_hidden_chunk(
                backend,
                base,
                embed_h,
                hidden,
                off,
                &tokens[off..off + cn + 1],
            )?;
            off += cn;
        }
        Ok(())
    }

    fn prime_hidden_chunk(
        &mut self,
        backend: &dyn ComputeBackend,
        base: &LoadedModel,
        embed_h: WeightHandle,
        hidden: &dyn redpyre_hal::Buffer,
        hidden_row: usize,
        tokens: &[u32],
    ) -> Result<()> {
        let n = tokens.len().saturating_sub(1);
        let n_embd = self.weights.n_embd;
        let n_vocab = self.weights.n_vocab.max(base.config.n_vocab);
        {
            let batch = self.batch.as_ref().unwrap();
            let mut id_f = vec![0.0f32; batch.ids.len_bytes() / 4];
            for (dst, &tok) in id_f.iter_mut().zip(tokens.iter().skip(1)) {
                *dst = tok as f32;
            }
            batch.ids.write_f32(&id_f)?;
            backend.copy_slice(hidden, hidden_row * n_embd, batch.h.as_ref(), 0, n * n_embd)?;
        }
        let embed_kind = if self.shared_embed {
            base.embed.kind
        } else {
            self.weights.embed.kind
        };
        let embed_handle = if self.shared_embed {
            embed_h
        } else {
            self.bound.embed.as_ref().unwrap().h()
        };
        {
            let batch = self.batch.as_ref().unwrap();
            backend.embed_rows(
                embed_kind,
                embed_handle,
                batch.ids.as_ref(),
                batch.e.as_ref(),
                n,
                n_embd,
                n_vocab,
            )?;
            backend.rmsnorm_rows(
                batch.e.as_ref(),
                self.bound.enorm.as_ref(),
                batch.e.as_ref(),
                n,
                n_embd,
                self.weights.cfg.rms_eps,
            )?;
            backend.rmsnorm_rows(
                batch.h.as_ref(),
                self.bound.hnorm.as_ref(),
                batch.h.as_ref(),
                n,
                n_embd,
                self.weights.cfg.rms_eps,
            )?;
            backend.concat_eh_rows(
                batch.e.as_ref(),
                batch.h.as_ref(),
                batch.cat.as_ref(),
                n,
                n_embd,
            )?;
            backend.gemm(
                self.weights.eh_proj.kind,
                self.bound.eh_proj.h(),
                batch.cat.as_ref(),
                batch.x.as_ref(),
                n,
                self.weights.eh_proj.rows,
                self.weights.eh_proj.cols,
            )?;
            backend.copy(batch.x.as_ref(), batch.residual.as_ref(), n * n_embd)?;
            backend.rmsnorm_rows(
                batch.x.as_ref(),
                self.bound.attn_norm.as_ref(),
                batch.cur.as_ref(),
                n,
                n_embd,
                self.weights.cfg.rms_eps,
            )?;
        }
        self.mqa_batch(backend, n, n_embd)?;
        {
            let batch = self.batch.as_ref().unwrap();
            backend.add(
                batch.residual.as_ref(),
                batch.mixed.as_ref(),
                batch.residual.as_ref(),
                n * n_embd,
            )?;
            backend.rmsnorm_rows(
                batch.residual.as_ref(),
                self.bound.ffn_norm.as_ref(),
                batch.cur.as_ref(),
                n,
                n_embd,
                self.weights.cfg.rms_eps,
            )?;
            if let Some(pre) = &self.bound.pre_exp_norm {
                backend.rmsnorm_rows(
                    batch.x.as_ref(),
                    pre.as_ref(),
                    batch.routed.as_ref(),
                    n,
                    n_embd,
                    self.weights.cfg.rms_eps,
                )?;
            } else {
                backend.copy(batch.cur.as_ref(), batch.routed.as_ref(), n * n_embd)?;
            }
        }
        self.moe_batch(backend, n, n_embd)?;
        {
            let batch = self.batch.as_ref().unwrap();
            backend.add(
                batch.residual.as_ref(),
                batch.update.as_ref(),
                batch.residual.as_ref(),
                n * n_embd,
            )?;
            backend.rmsnorm_rows(
                batch.residual.as_ref(),
                self.bound.shared_head_norm.as_ref(),
                batch.hidden.as_ref(),
                n,
                n_embd,
                self.weights.cfg.rms_eps,
            )?;
            backend.copy_slice(
                batch.hidden.as_ref(),
                (n - 1) * n_embd,
                self.cache.scratch.hidden.as_ref(),
                0,
                n_embd,
            )?;
        }
        self.cache.len += n;
        Ok(())
    }

    fn ensure_batch(&mut self, backend: &dyn ComputeBackend, n: usize) -> Result<()> {
        if self.batch.as_ref().is_some_and(|b| b.cap >= n) {
            return Ok(());
        }
        let cfg = &self.weights.cfg;
        let n_embd = self.weights.n_embd;
        let n_expert = cfg.n_expert.max(1);
        let used = cfg.n_expert_used.max(1);
        let up_rows = self.weights.up_exps.rows / n_expert;
        let qn = cfg.attn_heads * cfg.attn_dim;
        self.batch = Some(MtpBatch {
            cap: n,
            ids: backend.alloc_f32(n)?,
            e: backend.alloc_f32(n * n_embd)?,
            h: backend.alloc_f32(n * n_embd)?,
            cat: backend.alloc_f32(n * n_embd * 2)?,
            x: backend.alloc_f32(n * n_embd)?,
            cur: backend.alloc_f32(n * n_embd)?,
            residual: backend.alloc_f32(n * n_embd)?,
            routed: backend.alloc_f32(n * n_embd)?,
            q: backend.alloc_f32(n * qn.max(1))?,
            k: backend.alloc_f32(n * cfg.attn_dim.max(1))?,
            v: backend.alloc_f32(n * cfg.attn_dim.max(1))?,
            idx: backend.alloc_f32(n * cfg.indexer_dim.max(1))?,
            idx_norm: backend.alloc_f32(n * cfg.indexer_dim.max(1))?,
            iq: backend.alloc_f32(n * cfg.indexer_heads.max(1) * cfg.indexer_dim.max(1))?,
            idx_w: backend.alloc_f32(n * cfg.indexer_heads.max(1))?,
            attn: backend.alloc_f32(n * qn.max(1))?,
            mixed: backend.alloc_f32(n * n_embd)?,
            route_logits: backend.alloc_f32(n * n_expert)?,
            latent: backend.alloc_f32(n * cfg.latent.max(1))?,
            moe_ids: backend.alloc_f32(n * used)?,
            moe_w: backend.alloc_f32(n * used)?,
            tok: backend.alloc_f32(n * used)?,
            scale: backend.alloc_f32(n * used)?,
            expert_id: backend.alloc_f32(n * used)?,
            slot_row: backend.alloc_f32(n * used)?,
            gathered: backend.alloc_f32(n * used * cfg.latent.max(1))?,
            expert_up: backend.alloc_f32(n * used * up_rows.max(1))?,
            expert_down: backend.alloc_f32(n * used * cfg.latent.max(1))?,
            shared_up: backend.alloc_f32(n * self.weights.up_shexp.rows.max(1))?,
            shared: backend.alloc_f32(n * n_embd)?,
            up: backend.alloc_f32(n * n_embd)?,
            update: backend.alloc_f32(n * n_embd)?,
            hidden: backend.alloc_f32(n * n_embd)?,
        });
        Ok(())
    }

    fn mqa_batch(&mut self, backend: &dyn ComputeBackend, n: usize, n_embd: usize) -> Result<()> {
        let cfg = self.weights.cfg.clone();
        let hd = cfg.attn_dim;
        let start = self.cache.len;
        {
            let batch = self.batch.as_ref().unwrap();
            backend.gemm(
                self.weights.wq.kind,
                self.bound.wq.h(),
                batch.cur.as_ref(),
                batch.q.as_ref(),
                n,
                self.weights.wq.rows,
                self.weights.wq.cols,
            )?;
            backend.gemm(
                self.weights.wk.kind,
                self.bound.wk.h(),
                batch.cur.as_ref(),
                batch.k.as_ref(),
                n,
                self.weights.wk.rows,
                self.weights.wk.cols,
            )?;
            backend.gemm(
                self.weights.wv.kind,
                self.bound.wv.h(),
                batch.cur.as_ref(),
                batch.v.as_ref(),
                n,
                self.weights.wv.rows,
                self.weights.wv.cols,
            )?;
            backend.gemm(
                self.weights.idx_k.kind,
                self.bound.idx_k.h(),
                batch.cur.as_ref(),
                batch.idx.as_ref(),
                n,
                self.weights.idx_k.rows,
                self.weights.idx_k.cols,
            )?;
            backend.layernorm_rows(
                batch.idx.as_ref(),
                self.bound.idx_k_norm.as_ref(),
                self.bound.idx_k_bias.as_ref(),
                batch.idx_norm.as_ref(),
                n,
                cfg.indexer_dim,
                cfg.norm_eps,
            )?;
            backend.write_rows(batch.k.as_ref(), self.cache.k.as_ref(), n, start, hd)?;
            backend.write_rows(batch.v.as_ref(), self.cache.v.as_ref(), n, start, hd)?;
            backend.write_rows(
                batch.idx_norm.as_ref(),
                self.cache.idx_k.as_ref(),
                n,
                start,
                cfg.indexer_dim,
            )?;
            backend.layernorm_rows(
                batch.cur.as_ref(),
                self.bound.idx_q_norm.as_ref(),
                self.bound.idx_q_bias.as_ref(),
                batch.hidden.as_ref(),
                n,
                n_embd,
                cfg.norm_eps,
            )?;
            backend.gemm(
                self.weights.idx_q_b.kind,
                self.bound.idx_q_b.h(),
                batch.hidden.as_ref(),
                batch.iq.as_ref(),
                n,
                self.weights.idx_q_b.rows,
                self.weights.idx_q_b.cols,
            )?;
            backend.gemm(
                self.weights.idx_proj.kind,
                self.bound.idx_proj.h(),
                batch.cur.as_ref(),
                batch.idx_w.as_ref(),
                n,
                self.weights.idx_proj.rows,
                self.weights.idx_proj.cols,
            )?;
            let scale = 1.0 / ((cfg.indexer_dim * cfg.indexer_heads) as f32).sqrt();
            if backend.mqa_prefill(
                batch.q.as_ref(),
                self.cache.k.as_ref(),
                self.cache.v.as_ref(),
                batch.iq.as_ref(),
                self.cache.idx_k.as_ref(),
                batch.idx_w.as_ref(),
                batch.attn.as_ref(),
                n,
                start,
                cfg.attn_heads,
                hd,
                cfg.indexer_heads,
                cfg.indexer_dim,
                cfg.indexer_top_k,
                scale,
            )? {
                backend.gemm(
                    self.weights.wo.kind,
                    self.bound.wo.h(),
                    batch.attn.as_ref(),
                    batch.mixed.as_ref(),
                    n,
                    self.weights.wo.rows,
                    self.weights.wo.cols,
                )?;
                return Ok(());
            }
        }
        let fallback = (|| -> Result<()> {
            for t in 0..n {
                let pos = start + t;
                backend.copy_slice(
                    self.batch.as_ref().unwrap().cur.as_ref(),
                    t * n_embd,
                    self.cache.scratch.cur.as_ref(),
                    0,
                    n_embd,
                )?;
                self.cache.len = pos;
                self.mqa(backend)?;
                backend.copy_slice(
                    self.cache.scratch.mixed.as_ref(),
                    0,
                    self.batch.as_ref().unwrap().mixed.as_ref(),
                    t * n_embd,
                    n_embd,
                )?;
            }
            Ok(())
        })();
        self.cache.len = start;
        fallback
    }

    fn moe_batch(&mut self, backend: &dyn ComputeBackend, n: usize, n_embd: usize) -> Result<()> {
        let cfg = self.weights.cfg.clone();
        let n_expert = cfg.n_expert.max(1);
        let used = cfg.n_expert_used.max(1);
        let up_rows = self.weights.up_exps.rows / n_expert;
        let up_cols = self.weights.up_exps.cols;
        let down_rows = self.weights.down_exps.rows / n_expert;
        let down_cols = self.weights.down_exps.cols;
        let packed = n * used;
        {
            let batch = self.batch.as_ref().unwrap();
            backend.gemm(
                self.weights.gate_inp.kind,
                self.bound.gate_inp.h(),
                batch.routed.as_ref(),
                batch.route_logits.as_ref(),
                n,
                self.weights.gate_inp.rows,
                self.weights.gate_inp.cols,
            )?;
            backend.gemm(
                self.weights.latent_down.kind,
                self.bound.latent_down.h(),
                batch.routed.as_ref(),
                batch.latent.as_ref(),
                n,
                self.weights.latent_down.rows,
                self.weights.latent_down.cols,
            )?;
            backend.moe_route_rows(
                batch.route_logits.as_ref(),
                self.bound.exp_probs_b.as_ref(),
                batch.moe_ids.as_ref(),
                batch.moe_w.as_ref(),
                n,
                cfg.n_expert,
                cfg.n_expert_used,
                cfg.router_bias_on_logits,
                cfg.expert_norm,
                cfg.expert_scale,
            )?;
            // `moe_route_rows` selects distinct experts per token, so the grouped
            // coop z-grid can be bounded by the prompt length.
            backend.moe_pack_all_distinct(
                batch.moe_ids.as_ref(),
                batch.moe_w.as_ref(),
                batch.tok.as_ref(),
                batch.scale.as_ref(),
                batch.expert_id.as_ref(),
                batch.slot_row.as_ref(),
                n,
                used,
                n_expert,
            )?;
            backend.gather_exact(
                batch.latent.as_ref(),
                batch.tok.as_ref(),
                batch.gathered.as_ref(),
                packed,
                cfg.latent,
            )?;
            backend.gemm_grouped(
                self.weights.up_exps.kind,
                self.bound.up_exps.h(),
                batch.expert_id.as_ref(),
                self.bound.up_stride,
                batch.gathered.as_ref(),
                batch.expert_up.as_ref(),
                packed,
                up_rows,
                up_cols,
            )?;
            backend.relu_sqr_clamp(batch.expert_up.as_ref(), packed * up_rows, RELU_CLAMP)?;
            backend.gemm_grouped(
                self.weights.down_exps.kind,
                self.bound.down_exps.h(),
                batch.expert_id.as_ref(),
                self.bound.down_stride,
                batch.expert_up.as_ref(),
                batch.expert_down.as_ref(),
                packed,
                down_rows,
                down_cols,
            )?;
            backend.moe_combine(
                batch.expert_down.as_ref(),
                batch.slot_row.as_ref(),
                batch.scale.as_ref(),
                batch.latent.as_ref(),
                n,
                used,
                cfg.latent,
            )?;
            backend.rmsnorm_rows(
                batch.latent.as_ref(),
                self.bound.routed_norm.as_ref(),
                batch.latent.as_ref(),
                n,
                cfg.latent,
                cfg.rms_eps,
            )?;
            backend.gemm(
                self.weights.up_shexp.kind,
                self.bound.up_shexp.h(),
                batch.cur.as_ref(),
                batch.shared_up.as_ref(),
                n,
                self.weights.up_shexp.rows,
                self.weights.up_shexp.cols,
            )?;
            backend.relu_sqr_clamp(
                batch.shared_up.as_ref(),
                n * self.weights.up_shexp.rows,
                RELU_CLAMP,
            )?;
            backend.gemm(
                self.weights.down_shexp.kind,
                self.bound.down_shexp.h(),
                batch.shared_up.as_ref(),
                batch.shared.as_ref(),
                n,
                self.weights.down_shexp.rows,
                self.weights.down_shexp.cols,
            )?;
            backend.gemm(
                self.weights.latent_up.kind,
                self.bound.latent_up.h(),
                batch.latent.as_ref(),
                batch.up.as_ref(),
                n,
                self.weights.latent_up.rows,
                self.weights.latent_up.cols,
            )?;
            backend.add_scaled(
                batch.shared.as_ref(),
                batch.up.as_ref(),
                batch.update.as_ref(),
                n * n_embd,
                1.0,
            )?;
        }
        Ok(())
    }
}

fn mv(
    backend: &dyn ComputeBackend,
    kind: MatvecKind,
    handle: WeightHandle,
    x: &dyn redpyre_hal::Buffer,
    y: &dyn redpyre_hal::Buffer,
    rows: usize,
    cols: usize,
) -> Result<()> {
    backend.matvec_at(kind, handle, 0, x, y, rows, cols)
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
        bytes: g
            .tensor_data(t)
            .map_err(|e| error_map(e.to_string()))?
            .to_vec(),
        rows: t.nrows(),
        cols: t.ncols(),
    })
}

fn tensor_f32(g: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let w = tensor_weight(g, name)?;
    let dtype = match w.kind {
        MatvecKind::F32 => redpyre_formats::GgmlType::F32,
        MatvecKind::F16 => redpyre_formats::GgmlType::F16,
        MatvecKind::Bf16 => redpyre_formats::GgmlType::Bf16,
        MatvecKind::Q8_0 => redpyre_formats::GgmlType::Q8_0,
        MatvecKind::Q4K => redpyre_formats::GgmlType::Q4K,
        MatvecKind::Q5K => redpyre_formats::GgmlType::Q5K,
        MatvecKind::Q6K => redpyre_formats::GgmlType::Q6K,
        MatvecKind::Mxfp4 => redpyre_formats::GgmlType::Mxfp4,
    };
    dequantize_tensor(dtype, &w.bytes, w.rows * w.cols).map_err(|e| error_map(e.to_string()))
}

fn tensor_f32_opt(g: &GgufFile, name: &str) -> Result<Option<Vec<f32>>> {
    if g.tensor(name).is_some() {
        Ok(Some(tensor_f32(g, name)?))
    } else {
        Ok(None)
    }
}

fn upload_f32(
    backend: &Arc<dyn ComputeBackend>,
    data: &[f32],
) -> Result<Box<dyn redpyre_hal::Buffer>> {
    let buf = backend.alloc_f32(data.len().max(1))?;
    if data.is_empty() {
        buf.write_f32(&[0.0])?;
    } else {
        buf.write_f32(data)?;
    }
    Ok(buf)
}

fn zero_buf(backend: &dyn ComputeBackend, n: usize) -> Result<Box<dyn redpyre_hal::Buffer>> {
    let buf = backend.alloc_f32(n.max(1))?;
    buf.write_f32(&vec![0.0f32; n.max(1)])?;
    Ok(buf)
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
