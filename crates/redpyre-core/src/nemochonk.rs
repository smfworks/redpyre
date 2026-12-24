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
    pub ssm_decay_min: f32,
    pub router_bias_on_logits: bool,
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
    dev: Option<NemoDevCache>,
}

struct DevGdp {
    conv: Box<dyn redpyre_hal::Buffer>,
    ssm: Box<dyn redpyre_hal::Buffer>,
}

struct DevMqa {
    k: Box<dyn redpyre_hal::Buffer>,
    v: Box<dyn redpyre_hal::Buffer>,
    idx_k: Box<dyn redpyre_hal::Buffer>,
}

struct NemoDevCache {
    streams: Box<dyn redpyre_hal::Buffer>,
    prev: Box<dyn redpyre_hal::Buffer>,
    gdp: Vec<Option<DevGdp>>,
    mqa: Vec<Option<DevMqa>>,
    scratch: NemoScratch,
    batch: Option<NemoBatch>,
    ckpt: Option<GdpCkptDev>,
    record_ckpt: bool,
    verify_start: usize,
    trace_logits: Option<Box<dyn redpyre_hal::Buffer>>,
    trace_logits_cap: usize,
}

struct GdpCkptDev {
    slots: usize,
    conv_n: usize,
    ssm_n: usize,
    conv: Vec<Option<Box<dyn redpyre_hal::Buffer>>>,
    ssm: Vec<Option<Box<dyn redpyre_hal::Buffer>>>,
}

struct NemoBatch {
    cap: usize,
    last_batch_len: usize,
    ids: Box<dyn redpyre_hal::Buffer>,
    rows: Box<dyn redpyre_hal::Buffer>,
    streams: Box<dyn redpyre_hal::Buffer>,
    prev: Box<dyn redpyre_hal::Buffer>,
    cur: Box<dyn redpyre_hal::Buffer>,
    shortcut: Box<dyn redpyre_hal::Buffer>,
    mixed: Box<dyn redpyre_hal::Buffer>,
    update: Box<dyn redpyre_hal::Buffer>,
    q: Box<dyn redpyre_hal::Buffer>,
    k: Box<dyn redpyre_hal::Buffer>,
    v: Box<dyn redpyre_hal::Buffer>,
    alpha: Box<dyn redpyre_hal::Buffer>,
    beta: Box<dyn redpyre_hal::Buffer>,
    gate: Box<dyn redpyre_hal::Buffer>,
    gated: Box<dyn redpyre_hal::Buffer>,
    mqa_q: Box<dyn redpyre_hal::Buffer>,
    mqa_k: Box<dyn redpyre_hal::Buffer>,
    mqa_v: Box<dyn redpyre_hal::Buffer>,
    idx: Box<dyn redpyre_hal::Buffer>,
    attn: Box<dyn redpyre_hal::Buffer>,
    route_logits: Box<dyn redpyre_hal::Buffer>,
    latent: Box<dyn redpyre_hal::Buffer>,
    routed: Box<dyn redpyre_hal::Buffer>,
    moe_ids: Box<dyn redpyre_hal::Buffer>,
    moe_w: Box<dyn redpyre_hal::Buffer>,
    shared_up: Box<dyn redpyre_hal::Buffer>,
    shared: Box<dyn redpyre_hal::Buffer>,
    up: Box<dyn redpyre_hal::Buffer>,
    dense_up: Box<dyn redpyre_hal::Buffer>,
    tok: Box<dyn redpyre_hal::Buffer>,
    scale: Box<dyn redpyre_hal::Buffer>,
    gathered: Box<dyn redpyre_hal::Buffer>,
    expert_up: Box<dyn redpyre_hal::Buffer>,
    expert_down: Box<dyn redpyre_hal::Buffer>,
    expert_id: Box<dyn redpyre_hal::Buffer>,
    slot_row: Box<dyn redpyre_hal::Buffer>,
    conv_tmp: Box<dyn redpyre_hal::Buffer>,
    hidden: Box<dyn redpyre_hal::Buffer>,
    iq: Box<dyn redpyre_hal::Buffer>,
    idx_w: Box<dyn redpyre_hal::Buffer>,
    idx_norm: Box<dyn redpyre_hal::Buffer>,
}

struct NemoScratch {
    x: Box<dyn redpyre_hal::Buffer>,
    cur: Box<dyn redpyre_hal::Buffer>,
    shortcut: Box<dyn redpyre_hal::Buffer>,
    mixed: Box<dyn redpyre_hal::Buffer>,
    update: Box<dyn redpyre_hal::Buffer>,
    hidden: Box<dyn redpyre_hal::Buffer>,
    logits: Box<dyn redpyre_hal::Buffer>,
    qkv: Box<dyn redpyre_hal::Buffer>,
    conv_out: Box<dyn redpyre_hal::Buffer>,
    q: Box<dyn redpyre_hal::Buffer>,
    k: Box<dyn redpyre_hal::Buffer>,
    v: Box<dyn redpyre_hal::Buffer>,
    mqa_q: Box<dyn redpyre_hal::Buffer>,
    mqa_k: Box<dyn redpyre_hal::Buffer>,
    mqa_v: Box<dyn redpyre_hal::Buffer>,
    idx_row: Box<dyn redpyre_hal::Buffer>,
    alpha: Box<dyn redpyre_hal::Buffer>,
    beta: Box<dyn redpyre_hal::Buffer>,
    gdp_out: Box<dyn redpyre_hal::Buffer>,
    gate: Box<dyn redpyre_hal::Buffer>,
    packed: Box<dyn redpyre_hal::Buffer>,
    gated: Box<dyn redpyre_hal::Buffer>,
    iq: Box<dyn redpyre_hal::Buffer>,
    idx_w: Box<dyn redpyre_hal::Buffer>,
    scores: Box<dyn redpyre_hal::Buffer>,
    indices: Box<dyn redpyre_hal::Buffer>,
    attn: Box<dyn redpyre_hal::Buffer>,
    route_logits: Box<dyn redpyre_hal::Buffer>,
    latent: Box<dyn redpyre_hal::Buffer>,
    ids: Box<dyn redpyre_hal::Buffer>,
    expert_w: Box<dyn redpyre_hal::Buffer>,
    expert_up: Box<dyn redpyre_hal::Buffer>,
    expert_down: Box<dyn redpyre_hal::Buffer>,
    acc: Box<dyn redpyre_hal::Buffer>,
    shared: Box<dyn redpyre_hal::Buffer>,
    up: Box<dyn redpyre_hal::Buffer>,
    dense_up: Box<dyn redpyre_hal::Buffer>,
}

impl NemoCache {
    pub fn new(cfg: &NemoChonkConfig, n_embd: usize, n_layer: usize, max_seq: usize) -> Self {
        let mut gdp = Vec::with_capacity(n_layer);
        let mut mqa = Vec::with_capacity(n_layer);
        let conv_ch = cfg.ssm_heads
            * (cfg.ssm_state
                + HOUSEHOLDER * (cfg.ssm_state + cfg.ssm_inner / cfg.ssm_heads.max(1)));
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
            dev: None,
        }
    }

    pub fn pull_device(&mut self) -> Result<()> {
        self.pull_recurrent()?;
        let Some(dev) = &self.dev else {
            return Ok(());
        };
        for (host, gpu) in self.mqa.iter_mut().zip(dev.mqa.iter()) {
            if let (Some(h), Some(g)) = (host, gpu) {
                h.k = g.k.as_f32_slice()?;
                h.v = g.v.as_f32_slice()?;
                h.idx_k = g.idx_k.as_f32_slice()?;
            }
        }
        Ok(())
    }

    /// Copy only the mutable recurrent GDP / stream state from the device.
    pub fn pull_recurrent(&mut self) -> Result<()> {
        let Some(dev) = &self.dev else {
            return Ok(());
        };
        self.streams = dev.streams.as_f32_slice()?;
        for (host, gpu) in self.gdp.iter_mut().zip(dev.gdp.iter()) {
            if let (Some(h), Some(g)) = (host, gpu) {
                h.conv = g.conv.as_f32_slice()?;
                h.ssm = g.ssm.as_f32_slice()?;
            }
        }
        Ok(())
    }

    pub fn push_device(&mut self) -> Result<()> {
        self.push_recurrent()?;
        let Some(dev) = &self.dev else {
            return Ok(());
        };
        for (host, gpu) in self.mqa.iter().zip(dev.mqa.iter()) {
            if let (Some(h), Some(g)) = (host, gpu) {
                g.k.write_f32(&h.k)?;
                g.v.write_f32(&h.v)?;
                g.idx_k.write_f32(&h.idx_k)?;
            }
        }
        Ok(())
    }

    pub fn push_recurrent(&mut self) -> Result<()> {
        let Some(dev) = &self.dev else {
            return Ok(());
        };
        dev.streams.write_f32(&self.streams)?;
        for (host, gpu) in self.gdp.iter().zip(dev.gdp.iter()) {
            if let (Some(h), Some(g)) = (host, gpu) {
                g.conv.write_f32(&h.conv)?;
                g.ssm.write_f32(&h.ssm)?;
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_device_for_ckpt(
        &mut self,
        backend: &dyn ComputeBackend,
        weights: &NemoChonkWeights,
        n_embd: usize,
        n_vocab: usize,
    ) -> Result<()> {
        self.ensure_device(backend, weights, n_embd, n_vocab)
    }

    fn ensure_device(
        &mut self,
        backend: &dyn ComputeBackend,
        weights: &NemoChonkWeights,
        n_embd: usize,
        n_vocab: usize,
    ) -> Result<()> {
        if self.dev.is_some() {
            return Ok(());
        }
        let cfg = &weights.cfg;
        let h = cfg.ssm_heads.max(1);
        let d = cfg.ssm_state.max(1);
        let v = cfg.ssm_inner / h;
        let r = HOUSEHOLDER;
        let qkv = h * d + r * h * d + r * h * v;
        let conv_hist = cfg.ssm_conv.saturating_sub(1) * qkv;
        let mut gdp = Vec::new();
        let mut mqa = Vec::new();
        for i in 0..weights.layers.len() {
            if cfg.is_gdp(i) {
                gdp.push(Some(DevGdp {
                    conv: zero_buf(backend, conv_hist.max(1))?,
                    ssm: zero_buf(backend, h * d * d)?,
                }));
                mqa.push(None);
            } else {
                gdp.push(None);
                mqa.push(Some(DevMqa {
                    k: zero_buf(backend, self.max_seq * cfg.attn_dim)?,
                    v: zero_buf(backend, self.max_seq * cfg.attn_dim)?,
                    idx_k: zero_buf(backend, self.max_seq * cfg.indexer_dim)?,
                }));
            }
        }
        let expert_up = weights
            .layers
            .iter()
            .filter_map(|l| l.moe.as_ref().map(|m| m.up_exps.rows / cfg.n_expert.max(1)))
            .max()
            .unwrap_or(1)
            .max(1);
        let shared_up = weights
            .layers
            .iter()
            .filter_map(|l| l.moe.as_ref().map(|m| m.up_shexp.rows))
            .max()
            .unwrap_or(1)
            .max(1);
        let dense_up = weights
            .layers
            .iter()
            .filter_map(|l| l.dense.as_ref().map(|d| d.up.rows))
            .max()
            .unwrap_or(1)
            .max(1);
        let scratch = NemoScratch {
            x: backend.alloc_f32(n_embd)?,
            cur: backend.alloc_f32(n_embd)?,
            shortcut: backend.alloc_f32(n_embd)?,
            mixed: backend.alloc_f32(n_embd)?,
            update: backend.alloc_f32(n_embd)?,
            hidden: backend.alloc_f32(n_embd)?,
            logits: backend.alloc_f32(n_vocab.max(1))?,
            qkv: backend.alloc_f32(qkv.max(1))?,
            conv_out: backend.alloc_f32(qkv.max(1))?,
            q: backend.alloc_f32((h * d).max(1))?,
            k: backend.alloc_f32((r * h * d).max(1))?,
            v: backend.alloc_f32((r * h * v).max(1))?,
            mqa_q: backend.alloc_f32((cfg.attn_heads * cfg.attn_dim).max(1))?,
            mqa_k: backend.alloc_f32(cfg.attn_dim.max(1))?,
            mqa_v: backend.alloc_f32(cfg.attn_dim.max(1))?,
            idx_row: backend.alloc_f32(cfg.indexer_dim.max(1))?,
            alpha: backend.alloc_f32(h)?,
            beta: backend.alloc_f32((r * h).max(1))?,
            gdp_out: backend.alloc_f32((h * d).max(1))?,
            gate: backend.alloc_f32((h * v).max(1))?,
            packed: backend.alloc_f32((h * d).max(h * v).max(1))?,
            gated: backend.alloc_f32((h * v).max(1))?,
            iq: backend.alloc_f32((cfg.indexer_heads * cfg.indexer_dim).max(1))?,
            idx_w: backend.alloc_f32(cfg.indexer_heads.max(1))?,
            scores: backend.alloc_f32(self.max_seq.max(1))?,
            indices: backend.alloc_f32(cfg.indexer_top_k.max(1))?,
            attn: backend.alloc_f32((cfg.attn_heads * cfg.attn_dim).max(1))?,
            route_logits: backend.alloc_f32(cfg.n_expert.max(1))?,
            latent: backend.alloc_f32(cfg.latent.max(1))?,
            ids: backend.alloc_f32(cfg.n_expert_used.max(1))?,
            expert_w: backend.alloc_f32(cfg.n_expert_used.max(1))?,
            expert_up: backend.alloc_f32(expert_up * cfg.n_expert_used.max(1))?,
            expert_down: backend.alloc_f32(cfg.latent.max(1) * cfg.n_expert_used.max(1))?,
            acc: backend.alloc_f32(cfg.latent.max(1))?,
            shared: backend.alloc_f32(shared_up)?,
            up: backend.alloc_f32(n_embd)?,
            dense_up: backend.alloc_f32(dense_up)?,
        };
        self.dev = Some(NemoDevCache {
            streams: zero_buf(backend, cfg.hc * n_embd)?,
            prev: backend.alloc_f32(cfg.hc * n_embd)?,
            gdp,
            mqa,
            scratch,
            batch: None,
            ckpt: None,
            record_ckpt: false,
            verify_start: 0,
            trace_logits: None,
            trace_logits_cap: 0,
        });
        Ok(())
    }

    fn ensure_ckpt(&mut self, backend: &dyn ComputeBackend, slots: usize) -> Result<()> {
        let slots = slots.max(1);
        if self
            .dev
            .as_ref()
            .and_then(|d| d.ckpt.as_ref())
            .is_some_and(|c| c.slots >= slots)
        {
            return Ok(());
        }
        let Some(dev) = self.dev.as_ref() else {
            return Ok(());
        };
        let conv_n = dev
            .gdp
            .iter()
            .flatten()
            .next()
            .map(|g| g.conv.len_bytes() / 4)
            .unwrap_or(1)
            .max(1);
        let ssm_n = dev
            .gdp
            .iter()
            .flatten()
            .next()
            .map(|g| g.ssm.len_bytes() / 4)
            .unwrap_or(1)
            .max(1);
        let mut conv = Vec::with_capacity(dev.gdp.len());
        let mut ssm = Vec::with_capacity(dev.gdp.len());
        for layer in &dev.gdp {
            if layer.is_some() {
                conv.push(Some(backend.alloc_f32(slots * conv_n)?));
                ssm.push(Some(backend.alloc_f32(slots * ssm_n)?));
            } else {
                conv.push(None);
                ssm.push(None);
            }
        }
        self.dev.as_mut().unwrap().ckpt = Some(GdpCkptDev {
            slots,
            conv_n,
            ssm_n,
            conv,
            ssm,
        });
        Ok(())
    }

    /// Allocate GPU checkpoint slots and record recurrent state after every
    /// verification token. Sparse MQA KV stays append-only.
    pub fn begin_verify_checkpoints(
        &mut self,
        backend: &dyn ComputeBackend,
        slots: usize,
    ) -> Result<()> {
        self.ensure_ckpt(backend, slots)?;
        if let Some(dev) = self.dev.as_mut() {
            let slots_ok = dev.ckpt.as_ref().is_some_and(|c| c.slots >= slots);
            if !slots_ok {
                return Err(error_map("verify checkpoint slots were not allocated"));
            }
            dev.record_ckpt = true;
            dev.verify_start = self.len;
        }
        Ok(())
    }

    pub fn clear_verify_checkpoints(&mut self) {
        if let Some(dev) = self.dev.as_mut() {
            dev.record_ckpt = false;
        }
    }

    /// Restore recurrent GDP / stream state after accepting `slot` draft tokens
    /// (`slot` is the 0-based index of the last committed verification token).
    pub fn restore_verify_checkpoint(
        &mut self,
        backend: &dyn ComputeBackend,
        slot: usize,
        n_embd: usize,
        hc: usize,
    ) -> Result<()> {
        let Some(dev) = self.dev.as_ref() else {
            return Ok(());
        };
        let ckpt = dev
            .ckpt
            .as_ref()
            .ok_or_else(|| error_map("verify checkpoints were not recorded"))?;
        if slot >= ckpt.slots {
            return Err(error_map("verify checkpoint slot is out of range"));
        }
        for (il, layer) in dev.gdp.iter().enumerate() {
            if let (Some(st), Some(conv), Some(ssm)) = (layer, &ckpt.conv[il], &ckpt.ssm[il]) {
                backend.copy_slice(
                    conv.as_ref(),
                    slot * ckpt.conv_n,
                    st.conv.as_ref(),
                    0,
                    ckpt.conv_n,
                )?;
                backend.copy_slice(
                    ssm.as_ref(),
                    slot * ckpt.ssm_n,
                    st.ssm.as_ref(),
                    0,
                    ckpt.ssm_n,
                )?;
            }
        }
        let batch = dev
            .batch
            .as_ref()
            .ok_or_else(|| error_map("verify batch streams missing"))?;
        backend.copy_slice(
            batch.streams.as_ref(),
            slot * hc * n_embd,
            dev.streams.as_ref(),
            0,
            hc * n_embd,
        )?;
        let start = dev.verify_start;
        if let Some(dev) = self.dev.as_mut() {
            dev.record_ckpt = false;
        }
        self.len = start + slot + 1;
        Ok(())
    }

    fn ensure_trace_logits(
        &mut self,
        backend: &dyn ComputeBackend,
        n: usize,
        n_vocab: usize,
    ) -> Result<()> {
        let need = n.saturating_mul(n_vocab.max(1)).max(1);
        if self
            .dev
            .as_ref()
            .is_some_and(|d| d.trace_logits_cap >= need && d.trace_logits.is_some())
        {
            return Ok(());
        }
        let buf = backend.alloc_f32(need)?;
        if let Some(dev) = self.dev.as_mut() {
            dev.trace_logits = Some(buf);
            dev.trace_logits_cap = need;
        }
        Ok(())
    }

    fn ensure_batch(
        &mut self,
        backend: &dyn ComputeBackend,
        weights: &NemoChonkWeights,
        n_embd: usize,
        n: usize,
    ) -> Result<()> {
        if self
            .dev
            .as_ref()
            .and_then(|d| d.batch.as_ref())
            .is_some_and(|b| b.cap >= n)
        {
            return Ok(());
        }
        let cfg = &weights.cfg;
        let h = cfg.ssm_heads.max(1);
        let d = cfg.ssm_state.max(1);
        let v = cfg.ssm_inner / h;
        let r = HOUSEHOLDER;
        let up_rows = weights
            .layers
            .iter()
            .filter_map(|l| l.moe.as_ref().map(|m| m.up_exps.rows / cfg.n_expert.max(1)))
            .max()
            .unwrap_or(1)
            .max(1);
        let shared_up = weights
            .layers
            .iter()
            .filter_map(|l| l.moe.as_ref().map(|m| m.up_shexp.rows))
            .max()
            .unwrap_or(1)
            .max(1);
        let dense_up = weights
            .layers
            .iter()
            .filter_map(|l| l.dense.as_ref().map(|x| x.up.rows))
            .max()
            .unwrap_or(1)
            .max(1);
        let qn = cfg.attn_heads * cfg.attn_dim;
        let batch = NemoBatch {
            cap: n,
            last_batch_len: 0,
            ids: backend.alloc_f32(n)?,
            rows: backend.alloc_f32(n * n_embd)?,
            streams: backend.alloc_f32(n * cfg.hc * n_embd)?,
            prev: backend.alloc_f32(n * cfg.hc * n_embd)?,
            cur: backend.alloc_f32(n * n_embd)?,
            shortcut: backend.alloc_f32(n * n_embd)?,
            mixed: backend.alloc_f32(n * n_embd)?,
            update: backend.alloc_f32(n * n_embd)?,
            q: backend.alloc_f32(n * h * d)?,
            k: backend.alloc_f32(n * r * h * d)?,
            v: backend.alloc_f32(n * r * h * v)?,
            alpha: backend.alloc_f32(n * h)?,
            beta: backend.alloc_f32(n * r * h)?,
            gate: backend.alloc_f32(n * h * v)?,
            gated: backend.alloc_f32(n * h * v)?,
            mqa_q: backend.alloc_f32(n * qn.max(1))?,
            mqa_k: backend.alloc_f32(n * cfg.attn_dim.max(1))?,
            mqa_v: backend.alloc_f32(n * cfg.attn_dim.max(1))?,
            idx: backend.alloc_f32(n * cfg.indexer_dim.max(1))?,
            attn: backend.alloc_f32(n * qn.max(1))?,
            route_logits: backend.alloc_f32(n * cfg.n_expert.max(1))?,
            latent: backend.alloc_f32(n * cfg.latent.max(1))?,
            routed: backend.alloc_f32(n * cfg.latent.max(1))?,
            moe_ids: backend.alloc_f32(n * cfg.n_expert_used.max(1))?,
            moe_w: backend.alloc_f32(n * cfg.n_expert_used.max(1))?,
            shared_up: backend.alloc_f32(n * shared_up)?,
            shared: backend.alloc_f32(n * n_embd)?,
            up: backend.alloc_f32(n * n_embd)?,
            dense_up: backend.alloc_f32(n * dense_up)?,
            tok: backend.alloc_f32(n * cfg.n_expert_used.max(1))?,
            scale: backend.alloc_f32(n * cfg.n_expert_used.max(1))?,
            gathered: backend.alloc_f32(n * cfg.n_expert_used.max(1) * cfg.latent.max(1))?,
            expert_up: backend.alloc_f32(n * cfg.n_expert_used.max(1) * up_rows)?,
            expert_down: backend.alloc_f32(n * cfg.n_expert_used.max(1) * cfg.latent.max(1))?,
            expert_id: backend.alloc_f32(n * cfg.n_expert_used.max(1))?,
            slot_row: backend.alloc_f32(n * cfg.n_expert_used.max(1))?,
            conv_tmp: backend.alloc_f32(n * (h * d + r * h * d + r * h * v).max(1))?,
            hidden: backend.alloc_f32(n * n_embd)?,
            iq: backend.alloc_f32(n * cfg.indexer_heads.max(1) * cfg.indexer_dim.max(1))?,
            idx_w: backend.alloc_f32(n * cfg.indexer_heads.max(1))?,
            idx_norm: backend.alloc_f32(n * cfg.indexer_dim.max(1))?,
        };
        self.dev.as_mut().unwrap().batch = Some(batch);
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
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
        if let Some(dev) = self.dev.as_mut() {
            dev.record_ckpt = false;
        }
        self.push_device()
    }

    /// Snapshot only recurrent GDP / stream state. Sparse MQA KV is append-only
    /// and is rewound by restoring `len`.
    pub fn snapshot_recurrent(&self) -> NemoRecurrentSnap {
        NemoRecurrentSnap {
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
            len: self.len,
        }
    }

    pub fn restore_recurrent(&mut self, snap: &NemoRecurrentSnap) {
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
        self.len = snap.len;
    }
}

pub struct NemoRecurrentSnap {
    pub streams: Vec<f32>,
    pub gdp: Vec<Option<GdpState>>,
    pub len: usize,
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
        return Err(error_map(
            "nemochonk per-layer arrays shorter than block_count",
        ));
    }
    let hc = g.metadata_u64(&key("hyper_connection.count")).unwrap_or(3) as usize;
    if hc != 3 {
        return Err(error_map(format!(
            "unsupported hyper_connection.count {hc}"
        )));
    }
    let ssm_heads = g.metadata_u64(&key("ssm.group_count")).unwrap_or(0) as usize;
    let ssm_state = g.metadata_u64(&key("ssm.state_size")).unwrap_or(0) as usize;
    let ssm_inner = g.metadata_u64(&key("ssm.inner_size")).unwrap_or(0) as usize;
    let ssm_conv = g.metadata_u64(&key("ssm.conv_kernel")).unwrap_or(4) as usize;
    if ssm_state != 128 {
        return Err(error_map(format!(
            "nemochonk ssm.state_size must be 128, got {ssm_state}"
        )));
    }
    if ssm_heads == 0 || !ssm_inner.is_multiple_of(ssm_heads.max(1)) {
        return Err(error_map("invalid nemochonk SSM geometry"));
    }
    let n_expert = g.metadata_u64(&key("expert_count")).unwrap_or(0) as usize;
    if n_expert > 512 {
        return Err(error_map(format!(
            "nemochonk expert_count {n_expert} exceeds the 512-expert router limit"
        )));
    }
    let bias = g.metadata_str(&key("router_bias_space")).unwrap_or("score");
    if bias != "score" && bias != "logit" {
        return Err(error_map("unsupported NemoChonk router bias space"));
    }
    Ok(NemoChonkConfig {
        n_head_kv,
        n_ff,
        n_ff_exp,
        n_expert,
        n_expert_used: g.metadata_u64(&key("expert_used_count")).unwrap_or(1) as usize,
        expert_scale: g.metadata_f32(&key("expert_weights_scale")).unwrap_or(1.0),
        expert_norm: g.metadata_bool(&key("expert_weights_norm")).unwrap_or(true),
        latent: g.metadata_u64(&key("moe_latent_size")).unwrap_or(0) as usize,
        indexer_heads: g
            .metadata_u64(&key("attention.indexer.head_count"))
            .unwrap_or(0) as usize,
        indexer_dim: g
            .metadata_u64(&key("attention.indexer.key_length"))
            .unwrap_or(0) as usize,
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
        ssm_decay_min: g.metadata_f32(&key("ssm.decay_min")).unwrap_or(0.0),
        router_bias_on_logits: bias == "logit",
        hc,
        attn_heads: g.metadata_u64(&key("attention.head_count")).unwrap_or(1) as usize,
        attn_dim: g
            .metadata_u64(&key("attention.key_length"))
            .unwrap_or(n_embd as u64) as usize,
        chat_template: g
            .metadata_str("tokenizer.chat_template")
            .map(ToOwned::to_owned),
    })
}

impl NemoChonkWeights {
    pub fn drop_host_weight_bytes(&mut self) {
        for layer in &mut self.layers {
            if let Some(g) = &mut layer.gdp {
                for w in [
                    &mut g.wq,
                    &mut g.wk,
                    &mut g.wv,
                    &mut g.wo,
                    &mut g.wg,
                    &mut g.alpha,
                    &mut g.beta,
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

pub fn load_weights(
    g: &GgufFile,
    n_layer: usize,
    cfg: &NemoChonkConfig,
) -> Result<NemoChonkWeights> {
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
        head_dim: g
            .metadata_u64("nemochonk.attention.key_length")
            .unwrap_or(1) as usize,
        rope_kind: redpyre_hal::ops::RopeKind::Interleaved,
        qk_norm: false,
    })
}

pub fn load_from_gguf(
    path: &Path,
) -> Result<(
    ModelConfig,
    Tokenizer,
    Weight,
    Vec<f32>,
    Weight,
    NemoChonkWeights,
)> {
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

/// Device-resident NemoChonk decode. Activations stay in backend buffers for the
/// whole token. Expert ids stay on the device; the host reads only the final
/// logits. Recurrent GDP / MQA state stays on the device between tokens.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_token_ex(
    backend: &dyn ComputeBackend,
    embed: &Weight,
    embed_h: WeightHandle,
    _output_norm: &[f32],
    lm_head: &Weight,
    lm_head_h: WeightHandle,
    weights: &NemoChonkWeights,
    bound: &NemoBound,
    cache: &mut NemoCache,
    token: u32,
    n_embd: usize,
    n_vocab: usize,
    read_logits: bool,
) -> Result<Vec<f32>> {
    if cache.len >= cache.max_seq {
        return Err(HalError::Shape("context overflow".into()));
    }
    cache.ensure_device(backend, weights, n_embd, n_vocab.max(lm_head.rows))?;
    let cfg = &weights.cfg;
    let pos = cache.len;
    {
        let dev = cache.dev.as_ref().unwrap();
        backend.embed(
            embed.kind,
            embed_h,
            token,
            dev.scratch.x.as_ref(),
            n_embd,
            n_vocab,
        )?;
        backend.fill_streams(dev.streams.as_ref(), dev.scratch.x.as_ref(), n_embd, cfg.hc)?;
    }

    run_layers(
        backend,
        lm_head,
        lm_head_h,
        weights,
        bound,
        cache,
        n_embd,
        n_vocab,
        read_logits,
        pos,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_layers(
    backend: &dyn ComputeBackend,
    lm_head: &Weight,
    lm_head_h: WeightHandle,
    weights: &NemoChonkWeights,
    bound: &NemoBound,
    cache: &mut NemoCache,
    n_embd: usize,
    n_vocab: usize,
    read_logits: bool,
    pos: usize,
) -> Result<Vec<f32>> {
    let cfg = &weights.cfg;
    for (il, layer) in weights.layers.iter().enumerate() {
        let b = &bound.layers[il];
        let stage_t0 = std::time::Instant::now();
        {
            let dev = cache.dev.as_ref().unwrap();
            backend.hc_read(
                dev.streams.as_ref(),
                b.hc_attn_read.as_ref(),
                dev.scratch.cur.as_ref(),
                n_embd,
                cfg.hc,
            )?;
            backend.rmsnorm_buf(
                dev.scratch.cur.as_ref(),
                b.attn_norm.as_ref(),
                dev.scratch.cur.as_ref(),
                n_embd,
                cfg.rms_eps,
            )?;
            if let (Some(moe), Some(side)) = (&layer.moe, &b.moe_side) {
                let _ = moe;
                backend.hc_read(
                    dev.streams.as_ref(),
                    side.hc_moe_read.as_ref(),
                    dev.scratch.shortcut.as_ref(),
                    n_embd,
                    cfg.hc,
                )?;
                backend.rmsnorm_buf(
                    dev.scratch.shortcut.as_ref(),
                    side.pre_exp_norm.as_ref(),
                    dev.scratch.shortcut.as_ref(),
                    n_embd,
                    cfg.rms_eps,
                )?;
            }
        }
        if layer.gdp.is_some() {
            gdp_device(backend, layer, b, cache, cfg, n_embd, il)?;
        } else {
            mqa_device(backend, layer, b, cache, cfg, n_embd, il, pos)?;
        }
        if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
            backend.sync()?;
            eprintln!(
                "redpyre decode layer={il} attn_ms={:.3}",
                stage_t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        {
            let dev = cache.dev.as_ref().unwrap();
            backend.hc_write(
                dev.streams.as_ref(),
                b.hc_attn_mix.as_ref(),
                b.hc_attn_write.as_ref(),
                dev.scratch.mixed.as_ref(),
                dev.prev.as_ref(),
                n_embd,
                cfg.hc,
            )?;
        }
        if layer.ffn_norm.is_some() {
            {
                let dev = cache.dev.as_ref().unwrap();
                backend.hc_read(
                    dev.streams.as_ref(),
                    b.hc_ffn_read.as_ref().unwrap().as_ref(),
                    dev.scratch.cur.as_ref(),
                    n_embd,
                    cfg.hc,
                )?;
                backend.rmsnorm_buf(
                    dev.scratch.cur.as_ref(),
                    b.ffn_norm.as_ref().unwrap().as_ref(),
                    dev.scratch.cur.as_ref(),
                    n_embd,
                    cfg.rms_eps,
                )?;
            }
            let ffn_t0 = std::time::Instant::now();
            if layer.moe.is_some() {
                moe_device(backend, layer, b, cache, cfg, n_embd)?;
            } else if let Some(dense) = &layer.dense {
                dense_device(backend, dense, b, cache)?;
            }
            if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
                backend.sync()?;
                eprintln!(
                    "redpyre decode layer={il} ffn_ms={:.3}",
                    ffn_t0.elapsed().as_secs_f64() * 1000.0
                );
            }
            let dev = cache.dev.as_ref().unwrap();
            backend.hc_write(
                dev.streams.as_ref(),
                b.hc_ffn_mix.as_ref().unwrap().as_ref(),
                b.hc_ffn_write.as_ref().unwrap().as_ref(),
                dev.scratch.update.as_ref(),
                dev.prev.as_ref(),
                n_embd,
                cfg.hc,
            )?;
        }
    }

    cache.len += 1;
    if !read_logits {
        return Ok(Vec::new());
    }
    let dev = cache.dev.as_ref().unwrap();
    backend.hc_read(
        dev.streams.as_ref(),
        bound.hc_head_read.as_ref(),
        dev.scratch.hidden.as_ref(),
        n_embd,
        cfg.hc,
    )?;
    backend.rmsnorm_buf(
        dev.scratch.hidden.as_ref(),
        bound.output_norm.as_ref(),
        dev.scratch.hidden.as_ref(),
        n_embd,
        cfg.rms_eps,
    )?;
    mv_buf(
        backend,
        lm_head,
        lm_head_h,
        dev.scratch.hidden.as_ref(),
        dev.scratch.logits.as_ref(),
    )?;
    let logits = dev.scratch.logits.as_f32_slice()?;
    Ok(logits.into_iter().take(n_vocab.max(1)).collect())
}

/// NextN hidden for batch row `i` after a prefill / verification pass.
pub(crate) fn batch_hidden(
    backend: &dyn ComputeBackend,
    cache: &NemoCache,
    bound: &NemoBound,
    i: usize,
    n_embd: usize,
    hc: usize,
    rms_eps: f32,
) -> Result<Vec<f32>> {
    let dev = cache
        .dev
        .as_ref()
        .ok_or_else(|| error_map("nemochonk device cache missing"))?;
    let batch = dev
        .batch
        .as_ref()
        .ok_or_else(|| error_map("nemochonk batch cache missing"))?;
    if i >= batch.last_batch_len {
        return Err(error_map("batch hidden index is outside the last batch"));
    }
    backend.copy_slice(
        batch.streams.as_ref(),
        i * hc * n_embd,
        dev.streams.as_ref(),
        0,
        hc * n_embd,
    )?;
    backend.hc_read(
        dev.streams.as_ref(),
        bound.hc_head_read.as_ref(),
        dev.scratch.hidden.as_ref(),
        n_embd,
        hc,
    )?;
    backend.rmsnorm_buf(
        dev.scratch.hidden.as_ref(),
        bound.output_norm.as_ref(),
        dev.scratch.hidden.as_ref(),
        n_embd,
        rms_eps,
    )?;
    last_hidden(cache, n_embd)
}

/// Write every last-batch NextN hidden into `batch.hidden` without a host readback.
pub(crate) fn materialize_batch_hiddens(
    backend: &dyn ComputeBackend,
    cache: &NemoCache,
    bound: &NemoBound,
    n_embd: usize,
    hc: usize,
    rms_eps: f32,
) -> Result<usize> {
    let dev = cache
        .dev
        .as_ref()
        .ok_or_else(|| error_map("nemochonk device cache missing"))?;
    let batch = dev
        .batch
        .as_ref()
        .ok_or_else(|| error_map("nemochonk batch cache missing"))?;
    let n = batch.last_batch_len;
    for i in 0..n {
        backend.copy_slice(
            batch.streams.as_ref(),
            i * hc * n_embd,
            dev.streams.as_ref(),
            0,
            hc * n_embd,
        )?;
        backend.hc_read(
            dev.streams.as_ref(),
            bound.hc_head_read.as_ref(),
            dev.scratch.hidden.as_ref(),
            n_embd,
            hc,
        )?;
        backend.rmsnorm_buf(
            dev.scratch.hidden.as_ref(),
            bound.output_norm.as_ref(),
            dev.scratch.hidden.as_ref(),
            n_embd,
            rms_eps,
        )?;
        backend.copy_slice(
            dev.scratch.hidden.as_ref(),
            0,
            batch.hidden.as_ref(),
            i * n_embd,
            n_embd,
        )?;
    }
    Ok(n)
}

/// Restore live streams / hidden to the last batch row without a host readback.
pub(crate) fn restore_last_batch_hidden(
    backend: &dyn ComputeBackend,
    cache: &NemoCache,
    n_embd: usize,
    hc: usize,
) -> Result<()> {
    let dev = cache
        .dev
        .as_ref()
        .ok_or_else(|| error_map("nemochonk device cache missing"))?;
    let batch = dev
        .batch
        .as_ref()
        .ok_or_else(|| error_map("nemochonk batch cache missing"))?;
    if batch.last_batch_len == 0 {
        return Err(error_map("no batched hidden rows to restore"));
    }
    let last = batch.last_batch_len - 1;
    backend.copy_slice(
        batch.streams.as_ref(),
        last * hc * n_embd,
        dev.streams.as_ref(),
        0,
        hc * n_embd,
    )?;
    backend.copy_slice(
        batch.hidden.as_ref(),
        last * n_embd,
        dev.scratch.hidden.as_ref(),
        0,
        n_embd,
    )?;
    Ok(())
}

pub(crate) fn batch_hidden_buffer(cache: &NemoCache) -> Result<&dyn redpyre_hal::Buffer> {
    let dev = cache
        .dev
        .as_ref()
        .ok_or_else(|| error_map("nemochonk device cache missing"))?;
    let batch = dev
        .batch
        .as_ref()
        .ok_or_else(|| error_map("nemochonk batch cache missing"))?;
    Ok(batch.hidden.as_ref())
}

/// Post-`output_norm` hidden used as NextN `h` (llama.cpp `t_h_nextn`).
pub(crate) fn last_hidden(cache: &NemoCache, n_embd: usize) -> Result<Vec<f32>> {
    let Some(dev) = cache.dev.as_ref() else {
        return Ok(Vec::new());
    };
    let hidden = dev.scratch.hidden.as_f32_slice()?;
    Ok(hidden.into_iter().take(n_embd.max(1)).collect())
}

/// Embed the whole prompt, batch the linear projections, and keep GDP / MQA
/// state recurrent. Logits are read only after the last prompt token.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill(
    backend: &dyn ComputeBackend,
    embed: &Weight,
    embed_h: WeightHandle,
    lm_head: &Weight,
    lm_head_h: WeightHandle,
    weights: &NemoChonkWeights,
    bound: &NemoBound,
    cache: &mut NemoCache,
    tokens: &[u32],
    n_embd: usize,
    n_vocab: usize,
) -> Result<Vec<f32>> {
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    if tokens.iter().any(|&t| t as usize >= n_vocab.max(1)) {
        return Err(HalError::Shape(
            "prefill token id is outside the vocabulary".into(),
        ));
    }
    if cache.len + tokens.len() > cache.max_seq {
        return Err(HalError::Shape("context overflow".into()));
    }
    cache.ensure_device(backend, weights, n_embd, n_vocab.max(lm_head.rows))?;
    let n = tokens.len();
    cache.ensure_batch(backend, weights, n_embd, n)?;
    let ids = cache
        .dev
        .as_ref()
        .unwrap()
        .batch
        .as_ref()
        .unwrap()
        .ids
        .as_ref();
    let mut id_f = vec![0.0f32; ids.len_bytes() / 4];
    for (dst, &tok) in id_f.iter_mut().zip(tokens.iter()) {
        *dst = tok as f32;
    }
    ids.write_f32(&id_f)?;
    {
        let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
        backend.embed_rows(
            embed.kind,
            embed_h,
            batch.ids.as_ref(),
            batch.rows.as_ref(),
            n,
            n_embd,
            n_vocab,
        )?;
        backend.fill_streams_rows(
            batch.streams.as_ref(),
            batch.rows.as_ref(),
            n_embd,
            weights.cfg.hc,
            n,
        )?;
    }
    let hc = weights.cfg.hc;
    let start = cache.len;
    let recorded = cache.dev.as_ref().is_some_and(|d| d.record_ckpt);
    let ran = run_layers_batch(backend, weights, bound, cache, n, n_embd, start, recorded);
    cache.clear_verify_checkpoints();
    ran?;
    cache.len = start + n;
    if let Some(batch) = cache.dev.as_mut().and_then(|d| d.batch.as_mut()) {
        batch.last_batch_len = n;
    }
    let dev = cache.dev.as_ref().unwrap();
    let streams = dev.batch.as_ref().unwrap().streams.as_ref();
    backend.copy_slice(
        streams,
        (n - 1) * hc * n_embd,
        dev.streams.as_ref(),
        0,
        hc * n_embd,
    )?;
    backend.hc_read(
        dev.streams.as_ref(),
        bound.hc_head_read.as_ref(),
        dev.scratch.hidden.as_ref(),
        n_embd,
        hc,
    )?;
    backend.rmsnorm_buf(
        dev.scratch.hidden.as_ref(),
        bound.output_norm.as_ref(),
        dev.scratch.hidden.as_ref(),
        n_embd,
        weights.cfg.rms_eps,
    )?;
    mv_buf(
        backend,
        lm_head,
        lm_head_h,
        dev.scratch.hidden.as_ref(),
        dev.scratch.logits.as_ref(),
    )?;
    let logits = dev.scratch.logits.as_f32_slice()?;
    Ok(logits.into_iter().take(n_vocab.max(1)).collect())
}

/// One batched target forward that returns logits and NextN hidden for every token.
/// When `all_logits` is false, only the last token downloads a vocab-sized logit vector.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_tokens_trace(
    backend: &dyn ComputeBackend,
    embed: &Weight,
    embed_h: WeightHandle,
    lm_head: &Weight,
    lm_head_h: WeightHandle,
    weights: &NemoChonkWeights,
    bound: &NemoBound,
    cache: &mut NemoCache,
    tokens: &[u32],
    n_embd: usize,
    n_vocab: usize,
    all_logits: bool,
) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    if tokens.iter().any(|&t| t as usize >= n_vocab.max(1)) {
        return Err(HalError::Shape(
            "prefill token id is outside the vocabulary".into(),
        ));
    }
    if cache.len + tokens.len() > cache.max_seq {
        return Err(HalError::Shape("context overflow".into()));
    }
    cache.ensure_device(backend, weights, n_embd, n_vocab.max(lm_head.rows))?;
    let n = tokens.len();
    cache.ensure_batch(backend, weights, n_embd, n)?;
    let ids = cache
        .dev
        .as_ref()
        .unwrap()
        .batch
        .as_ref()
        .unwrap()
        .ids
        .as_ref();
    let mut id_f = vec![0.0f32; ids.len_bytes() / 4];
    for (dst, &tok) in id_f.iter_mut().zip(tokens.iter()) {
        *dst = tok as f32;
    }
    ids.write_f32(&id_f)?;
    {
        let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
        backend.embed_rows(
            embed.kind,
            embed_h,
            batch.ids.as_ref(),
            batch.rows.as_ref(),
            n,
            n_embd,
            n_vocab,
        )?;
        backend.fill_streams_rows(
            batch.streams.as_ref(),
            batch.rows.as_ref(),
            n_embd,
            weights.cfg.hc,
            n,
        )?;
    }
    let hc = weights.cfg.hc;
    let start = cache.len;
    let recorded = cache.dev.as_ref().is_some_and(|d| d.record_ckpt);
    let ran = run_layers_batch(backend, weights, bound, cache, n, n_embd, start, recorded);
    cache.clear_verify_checkpoints();
    ran?;
    cache.len = start + n;
    if let Some(batch) = cache.dev.as_mut().and_then(|d| d.batch.as_mut()) {
        batch.last_batch_len = n;
    }
    cache.ensure_trace_logits(backend, n, n_vocab.max(lm_head.rows))?;
    {
        let dev = cache.dev.as_ref().unwrap();
        let streams = dev.batch.as_ref().unwrap().streams.as_ref();
        for i in 0..n {
            backend.copy_slice(
                streams,
                i * hc * n_embd,
                dev.streams.as_ref(),
                0,
                hc * n_embd,
            )?;
            backend.hc_read(
                dev.streams.as_ref(),
                bound.hc_head_read.as_ref(),
                dev.scratch.hidden.as_ref(),
                n_embd,
                hc,
            )?;
            backend.rmsnorm_buf(
                dev.scratch.hidden.as_ref(),
                bound.output_norm.as_ref(),
                dev.scratch.hidden.as_ref(),
                n_embd,
                weights.cfg.rms_eps,
            )?;
            backend.copy_slice(
                dev.scratch.hidden.as_ref(),
                0,
                dev.batch.as_ref().unwrap().hidden.as_ref(),
                i * n_embd,
                n_embd,
            )?;
        }
        if all_logits {
            backend.gemm(
                lm_head.kind,
                lm_head_h,
                dev.batch.as_ref().unwrap().hidden.as_ref(),
                dev.trace_logits.as_ref().unwrap().as_ref(),
                n,
                lm_head.rows,
                lm_head.cols,
            )?;
        } else {
            backend.copy_slice(
                dev.batch.as_ref().unwrap().hidden.as_ref(),
                (n - 1) * n_embd,
                dev.scratch.hidden.as_ref(),
                0,
                n_embd,
            )?;
            mv_buf(
                backend,
                lm_head,
                lm_head_h,
                dev.scratch.hidden.as_ref(),
                dev.scratch.logits.as_ref(),
            )?;
        }
        backend.copy_slice(
            streams,
            (n - 1) * hc * n_embd,
            dev.streams.as_ref(),
            0,
            hc * n_embd,
        )?;
        backend.copy_slice(
            dev.batch.as_ref().unwrap().hidden.as_ref(),
            (n - 1) * n_embd,
            dev.scratch.hidden.as_ref(),
            0,
            n_embd,
        )?;
    }
    let hidden_all = cache
        .dev
        .as_ref()
        .unwrap()
        .batch
        .as_ref()
        .unwrap()
        .hidden
        .as_f32_slice()?;
    let logits_all = if all_logits {
        cache
            .dev
            .as_ref()
            .unwrap()
            .trace_logits
            .as_ref()
            .unwrap()
            .as_f32_slice()?
    } else {
        cache.dev.as_ref().unwrap().scratch.logits.as_f32_slice()?
    };
    let vocab = n_vocab.max(1);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let hidden = hidden_all[i * n_embd..(i + 1) * n_embd].to_vec();
        let logits = if all_logits {
            logits_all[i * vocab..(i + 1) * vocab].to_vec()
        } else if i + 1 == n {
            logits_all.iter().copied().take(vocab).collect()
        } else {
            Vec::new()
        };
        out.push((logits, hidden));
    }
    Ok(out)
}

fn gemm_w(
    backend: &dyn ComputeBackend,
    w: &Weight,
    handle: WeightHandle,
    x: &dyn redpyre_hal::Buffer,
    y: &dyn redpyre_hal::Buffer,
    n_tokens: usize,
) -> Result<()> {
    backend.gemm(kind_of(w), handle, x, y, n_tokens, w.rows, w.cols)
}

#[allow(clippy::too_many_arguments)]
fn run_layers_batch(
    backend: &dyn ComputeBackend,
    weights: &NemoChonkWeights,
    bound: &NemoBound,
    cache: &mut NemoCache,
    n: usize,
    n_embd: usize,
    start: usize,
    record_ckpt: bool,
) -> Result<()> {
    let cfg = &weights.cfg;
    let hc = cfg.hc;
    for (il, layer) in weights.layers.iter().enumerate() {
        let b = &bound.layers[il];
        {
            let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
            backend.hc_read_rows(
                batch.streams.as_ref(),
                b.hc_attn_read.as_ref(),
                batch.cur.as_ref(),
                n_embd,
                hc,
                n,
            )?;
            if let Some(side) = &b.moe_side {
                backend.hc_read_rows(
                    batch.streams.as_ref(),
                    side.hc_moe_read.as_ref(),
                    batch.shortcut.as_ref(),
                    n_embd,
                    hc,
                    n,
                )?;
            }
        }
        {
            let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
            backend.rmsnorm_rows(
                batch.cur.as_ref(),
                b.attn_norm.as_ref(),
                batch.cur.as_ref(),
                n,
                n_embd,
                cfg.rms_eps,
            )?;
            if let Some(side) = &b.moe_side {
                backend.rmsnorm_rows(
                    batch.shortcut.as_ref(),
                    side.pre_exp_norm.as_ref(),
                    batch.shortcut.as_ref(),
                    n,
                    n_embd,
                    cfg.rms_eps,
                )?;
            }
        }
        let stage_t0 = std::time::Instant::now();
        if layer.gdp.is_some() {
            gdp_batch(backend, layer, b, cache, cfg, n, il, record_ckpt)?;
        } else {
            mqa_batch(backend, layer, b, cache, cfg, n, n_embd, il, start)?;
        }
        if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
            backend.sync()?;
            eprintln!(
                "redpyre stage layer={il} attn_ms={:.3}",
                stage_t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        {
            let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
            backend.hc_write_rows(
                batch.streams.as_ref(),
                b.hc_attn_mix.as_ref(),
                b.hc_attn_write.as_ref(),
                batch.mixed.as_ref(),
                batch.prev.as_ref(),
                n_embd,
                hc,
                n,
            )?;
        }
        if layer.ffn_norm.is_some() {
            {
                let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
                backend.hc_read_rows(
                    batch.streams.as_ref(),
                    b.hc_ffn_read.as_ref().unwrap().as_ref(),
                    batch.cur.as_ref(),
                    n_embd,
                    hc,
                    n,
                )?;
                backend.rmsnorm_rows(
                    batch.cur.as_ref(),
                    b.ffn_norm.as_ref().unwrap().as_ref(),
                    batch.cur.as_ref(),
                    n,
                    n_embd,
                    cfg.rms_eps,
                )?;
            }
            let ffn_t0 = std::time::Instant::now();
            if layer.moe.is_some() {
                moe_batch(backend, layer, b, cache, cfg, n, n_embd)?;
            } else if let Some(dense) = &layer.dense {
                dense_batch(backend, dense, b, cache, n)?;
            }
            if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
                backend.sync()?;
                eprintln!(
                    "redpyre stage layer={il} ffn_ms={:.3}",
                    ffn_t0.elapsed().as_secs_f64() * 1000.0
                );
            }
            let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
            backend.hc_write_rows(
                batch.streams.as_ref(),
                b.hc_ffn_mix.as_ref().unwrap().as_ref(),
                b.hc_ffn_write.as_ref().unwrap().as_ref(),
                batch.update.as_ref(),
                batch.prev.as_ref(),
                n_embd,
                hc,
                n,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gdp_batch(
    backend: &dyn ComputeBackend,
    layer: &NemoLayer,
    bound: &BoundLayer,
    cache: &mut NemoCache,
    cfg: &NemoChonkConfig,
    n: usize,
    il: usize,
    record_ckpt: bool,
) -> Result<()> {
    let w = layer.gdp.as_ref().unwrap();
    let b = bound.gdp.as_ref().unwrap();
    let h = cfg.ssm_heads;
    let d = cfg.ssm_state;
    let v = cfg.ssm_inner / h.max(1);
    let r = HOUSEHOLDER;
    let qn = h * d;
    let kn = r * h * d;
    let vn = r * h * v;
    let proj_t0 = std::time::Instant::now();
    {
        let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
        gemm_w(
            backend,
            &w.wq,
            b.wq.h(),
            batch.cur.as_ref(),
            batch.q.as_ref(),
            n,
        )?;
        gemm_w(
            backend,
            &w.wk,
            b.wk.h(),
            batch.cur.as_ref(),
            batch.k.as_ref(),
            n,
        )?;
        gemm_w(
            backend,
            &w.wv,
            b.wv.h(),
            batch.cur.as_ref(),
            batch.v.as_ref(),
            n,
        )?;
        gemm_w(
            backend,
            &w.alpha,
            b.alpha.h(),
            batch.cur.as_ref(),
            batch.alpha.as_ref(),
            n,
        )?;
        gemm_w(
            backend,
            &w.beta,
            b.beta.h(),
            batch.cur.as_ref(),
            batch.beta.as_ref(),
            n,
        )?;
        gemm_w(
            backend,
            &w.wg,
            b.wg.h(),
            batch.cur.as_ref(),
            batch.gate.as_ref(),
            n,
        )?;
        backend.sigmoid_inplace(batch.beta.as_ref(), n * r * h)?;
    }
    if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
        backend.sync()?;
        eprintln!(
            "redpyre gdp proj_ms={:.3}",
            proj_t0.elapsed().as_secs_f64() * 1000.0
        );
    }
    {
        let dev = cache.dev.as_ref().unwrap();
        let batch = dev.batch.as_ref().unwrap();
        let st = dev.gdp[il].as_ref().unwrap();
        let side = bound.gdp_side.as_ref().unwrap();
        let record = record_ckpt;
        let (conv_ckpt, ssm_ckpt, conv_n, ssm_n) = if record {
            let ckpt = cache.dev.as_ref().unwrap().ckpt.as_ref().unwrap();
            if n > ckpt.slots {
                return Err(error_map("verify batch longer than checkpoint slots"));
            }
            (
                ckpt.conv[il].as_ref().map(|b| b.as_ref()),
                ckpt.ssm[il].as_ref().map(|b| b.as_ref()),
                ckpt.conv_n,
                ckpt.ssm_n,
            )
        } else {
            (None, None, 0, 0)
        };
        let ran = if record {
            backend.gdp_prefill_record(
                st.conv.as_ref(),
                st.ssm.as_ref(),
                batch.q.as_ref(),
                batch.k.as_ref(),
                batch.v.as_ref(),
                batch.alpha.as_ref(),
                batch.beta.as_ref(),
                batch.gate.as_ref(),
                side.conv.as_ref(),
                side.dt_bias.as_ref(),
                side.a.as_ref(),
                side.norm.as_ref(),
                batch.conv_tmp.as_ref(),
                batch.gated.as_ref(),
                n,
                h,
                d,
                v,
                r,
                cfg.ssm_conv,
                cfg.ssm_decay_min,
                GDN_L2_EPS,
                cfg.rms_eps,
                conv_ckpt,
                ssm_ckpt,
                conv_n,
                ssm_n,
            )?
        } else {
            backend.gdp_prefill(
                st.conv.as_ref(),
                st.ssm.as_ref(),
                batch.q.as_ref(),
                batch.k.as_ref(),
                batch.v.as_ref(),
                batch.alpha.as_ref(),
                batch.beta.as_ref(),
                batch.gate.as_ref(),
                side.conv.as_ref(),
                side.dt_bias.as_ref(),
                side.a.as_ref(),
                side.norm.as_ref(),
                batch.conv_tmp.as_ref(),
                batch.gated.as_ref(),
                n,
                h,
                d,
                v,
                r,
                cfg.ssm_conv,
                cfg.ssm_decay_min,
                GDN_L2_EPS,
                cfg.rms_eps,
            )?
        };
        if ran {
            let wo_t0 = std::time::Instant::now();
            let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
            gemm_w(
                backend,
                &w.wo,
                b.wo.h(),
                batch.gated.as_ref(),
                batch.mixed.as_ref(),
                n,
            )?;
            if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
                backend.sync()?;
                eprintln!(
                    "redpyre gdp wo_ms={:.3}",
                    wo_t0.elapsed().as_secs_f64() * 1000.0
                );
            }
            return Ok(());
        }
    }
    for t in 0..n {
        let dev = cache.dev.as_ref().unwrap();
        let batch = dev.batch.as_ref().unwrap();
        let st = dev.gdp[il].as_ref().unwrap();
        let side = bound.gdp_side.as_ref().unwrap();
        backend.copy_slice(batch.q.as_ref(), t * qn, dev.scratch.q.as_ref(), 0, qn)?;
        backend.copy_slice(batch.k.as_ref(), t * kn, dev.scratch.k.as_ref(), 0, kn)?;
        backend.copy_slice(batch.v.as_ref(), t * vn, dev.scratch.v.as_ref(), 0, vn)?;
        backend.copy_slice(dev.scratch.q.as_ref(), 0, dev.scratch.qkv.as_ref(), 0, qn)?;
        backend.copy_slice(dev.scratch.k.as_ref(), 0, dev.scratch.qkv.as_ref(), qn, kn)?;
        backend.copy_slice(
            dev.scratch.v.as_ref(),
            0,
            dev.scratch.qkv.as_ref(),
            qn + kn,
            vn,
        )?;
        backend.causal_conv_silu(
            st.conv.as_ref(),
            dev.scratch.qkv.as_ref(),
            side.conv.as_ref(),
            dev.scratch.conv_out.as_ref(),
            qn + kn + vn,
            cfg.ssm_conv,
        )?;
        backend.copy_slice(
            dev.scratch.conv_out.as_ref(),
            0,
            dev.scratch.q.as_ref(),
            0,
            qn,
        )?;
        backend.copy_slice(
            dev.scratch.conv_out.as_ref(),
            qn,
            dev.scratch.k.as_ref(),
            0,
            kn,
        )?;
        backend.copy_slice(
            dev.scratch.conv_out.as_ref(),
            qn + kn,
            dev.scratch.v.as_ref(),
            0,
            vn,
        )?;
        backend.l2norm_heads(dev.scratch.q.as_ref(), h, d, GDN_L2_EPS)?;
        backend.l2norm_heads(dev.scratch.k.as_ref(), r * h, d, GDN_L2_EPS)?;
        backend.copy_slice(
            batch.beta.as_ref(),
            t * r * h,
            dev.scratch.beta.as_ref(),
            0,
            r * h,
        )?;
        backend.copy_slice(
            batch.alpha.as_ref(),
            t * h,
            dev.scratch.alpha.as_ref(),
            0,
            h,
        )?;
        backend.softplus_decay(
            dev.scratch.alpha.as_ref(),
            side.dt_bias.as_ref(),
            side.a.as_ref(),
            h,
            cfg.ssm_decay_min,
        )?;
        backend.gdp_recurrent(
            st.ssm.as_ref(),
            dev.scratch.q.as_ref(),
            dev.scratch.k.as_ref(),
            dev.scratch.v.as_ref(),
            dev.scratch.alpha.as_ref(),
            dev.scratch.beta.as_ref(),
            dev.scratch.gdp_out.as_ref(),
            h,
            d,
            v,
            r,
        )?;
        backend.copy_slice(
            batch.gate.as_ref(),
            t * h * v,
            dev.scratch.gate.as_ref(),
            0,
            h * v,
        )?;
        backend.pack_heads(
            dev.scratch.gdp_out.as_ref(),
            dev.scratch.packed.as_ref(),
            h,
            d,
            v,
        )?;
        backend.gated_rmsnorm(
            dev.scratch.packed.as_ref(),
            dev.scratch.gate.as_ref(),
            side.norm.as_ref(),
            dev.scratch.gated.as_ref(),
            h,
            v,
            cfg.rms_eps,
        )?;
        backend.copy_slice(
            dev.scratch.gated.as_ref(),
            0,
            batch.gated.as_ref(),
            t * h * v,
            h * v,
        )?;
        if record_ckpt {
            let ckpt = cache.dev.as_ref().unwrap().ckpt.as_ref().unwrap();
            if t >= ckpt.slots {
                return Err(error_map("verify token exceeds checkpoint slots"));
            }
            if let (Some(conv), Some(ssm)) = (&ckpt.conv[il], &ckpt.ssm[il]) {
                backend.copy_slice(
                    st.conv.as_ref(),
                    0,
                    conv.as_ref(),
                    t * ckpt.conv_n,
                    ckpt.conv_n,
                )?;
                backend.copy_slice(st.ssm.as_ref(), 0, ssm.as_ref(), t * ckpt.ssm_n, ckpt.ssm_n)?;
            }
        }
    }
    let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
    gemm_w(
        backend,
        &w.wo,
        b.wo.h(),
        batch.gated.as_ref(),
        batch.mixed.as_ref(),
        n,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mqa_batch(
    backend: &dyn ComputeBackend,
    layer: &NemoLayer,
    bound: &BoundLayer,
    cache: &mut NemoCache,
    cfg: &NemoChonkConfig,
    n: usize,
    n_embd: usize,
    il: usize,
    start: usize,
) -> Result<()> {
    let w = layer.mqa.as_ref().unwrap();
    let b = bound.mqa.as_ref().unwrap();
    let side = bound.mqa_side.as_ref().unwrap();
    let hd = cfg.attn_dim;
    let qn = cfg.attn_heads * hd;
    let qkv_t0 = std::time::Instant::now();
    {
        let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
        gemm_w(
            backend,
            &w.wq,
            b.wq.h(),
            batch.cur.as_ref(),
            batch.mqa_q.as_ref(),
            n,
        )?;
        gemm_w(
            backend,
            &w.wk,
            b.wk.h(),
            batch.cur.as_ref(),
            batch.mqa_k.as_ref(),
            n,
        )?;
        gemm_w(
            backend,
            &w.wv,
            b.wv.h(),
            batch.cur.as_ref(),
            batch.mqa_v.as_ref(),
            n,
        )?;
        gemm_w(
            backend,
            &w.idx_k,
            b.idx_k.h(),
            batch.cur.as_ref(),
            batch.idx.as_ref(),
            n,
        )?;
    }
    {
        let dev = cache.dev.as_ref().unwrap();
        let batch = dev.batch.as_ref().unwrap();
        let st = dev.mqa[il].as_ref().unwrap();
        backend.layernorm_rows(
            batch.idx.as_ref(),
            side.idx_k_norm.as_ref(),
            side.idx_k_bias.as_ref(),
            batch.idx_norm.as_ref(),
            n,
            cfg.indexer_dim,
            cfg.norm_eps,
        )?;
        backend.write_rows(batch.mqa_k.as_ref(), st.k.as_ref(), n, start, hd)?;
        backend.write_rows(batch.mqa_v.as_ref(), st.v.as_ref(), n, start, hd)?;
        backend.write_rows(
            batch.idx_norm.as_ref(),
            st.idx_k.as_ref(),
            n,
            start,
            cfg.indexer_dim,
        )?;
        backend.layernorm_rows(
            batch.cur.as_ref(),
            side.idx_q_norm.as_ref(),
            side.idx_q_bias.as_ref(),
            batch.hidden.as_ref(),
            n,
            n_embd,
            cfg.norm_eps,
        )?;
        gemm_w(
            backend,
            &w.idx_q_b,
            b.idx_q_b.h(),
            batch.hidden.as_ref(),
            batch.iq.as_ref(),
            n,
        )?;
        gemm_w(
            backend,
            &w.idx_proj,
            b.idx_proj.h(),
            batch.cur.as_ref(),
            batch.idx_w.as_ref(),
            n,
        )?;
        let scale = 1.0 / ((cfg.indexer_dim * cfg.indexer_heads) as f32).sqrt();
        if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
            backend.sync()?;
            eprintln!(
                "redpyre mqa qkv_ms={:.3}",
                qkv_t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        let score_t0 = std::time::Instant::now();
        if backend.mqa_prefill(
            batch.mqa_q.as_ref(),
            st.k.as_ref(),
            st.v.as_ref(),
            batch.iq.as_ref(),
            st.idx_k.as_ref(),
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
            if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
                backend.sync()?;
                eprintln!(
                    "redpyre mqa score_ms={:.3}",
                    score_t0.elapsed().as_secs_f64() * 1000.0
                );
            }
            gemm_w(
                backend,
                &w.wo,
                b.wo.h(),
                batch.attn.as_ref(),
                batch.mixed.as_ref(),
                n,
            )?;
            return Ok(());
        }
    }
    for t in 0..n {
        let pos = start + t;
        let dev = cache.dev.as_ref().unwrap();
        let batch = dev.batch.as_ref().unwrap();
        let st = dev.mqa[il].as_ref().unwrap();
        backend.copy_slice(
            batch.mqa_k.as_ref(),
            t * hd,
            dev.scratch.mqa_k.as_ref(),
            0,
            hd,
        )?;
        backend.copy_slice(
            batch.mqa_v.as_ref(),
            t * hd,
            dev.scratch.mqa_v.as_ref(),
            0,
            hd,
        )?;
        backend.write_row(dev.scratch.mqa_k.as_ref(), st.k.as_ref(), pos, hd)?;
        backend.write_row(dev.scratch.mqa_v.as_ref(), st.v.as_ref(), pos, hd)?;
        backend.copy_slice(
            batch.idx.as_ref(),
            t * cfg.indexer_dim,
            dev.scratch.idx_row.as_ref(),
            0,
            cfg.indexer_dim,
        )?;
        backend.layernorm(
            dev.scratch.idx_row.as_ref(),
            side.idx_k_norm.as_ref(),
            side.idx_k_bias.as_ref(),
            dev.scratch.idx_row.as_ref(),
            cfg.indexer_dim,
            cfg.norm_eps,
        )?;
        backend.write_row(
            dev.scratch.idx_row.as_ref(),
            st.idx_k.as_ref(),
            pos,
            cfg.indexer_dim,
        )?;
        backend.copy_slice(
            batch.mqa_q.as_ref(),
            t * qn,
            dev.scratch.mqa_q.as_ref(),
            0,
            qn,
        )?;
        backend.copy_slice(
            batch.cur.as_ref(),
            t * n_embd,
            dev.scratch.cur.as_ref(),
            0,
            n_embd,
        )?;
        let n_kv = pos + 1;
        let ksel = if n_kv <= cfg.indexer_top_k {
            backend.fill_iota(dev.scratch.indices.as_ref(), n_kv)?;
            n_kv
        } else {
            backend.layernorm(
                dev.scratch.cur.as_ref(),
                side.idx_q_norm.as_ref(),
                side.idx_q_bias.as_ref(),
                dev.scratch.hidden.as_ref(),
                n_embd,
                cfg.norm_eps,
            )?;
            mv_buf(
                backend,
                &w.idx_q_b,
                b.idx_q_b.h(),
                dev.scratch.hidden.as_ref(),
                dev.scratch.iq.as_ref(),
            )?;
            mv_buf(
                backend,
                &w.idx_proj,
                b.idx_proj.h(),
                dev.scratch.cur.as_ref(),
                dev.scratch.idx_w.as_ref(),
            )?;
            let scale = 1.0 / ((cfg.indexer_dim * cfg.indexer_heads) as f32).sqrt();
            backend.indexer_scores(
                dev.scratch.iq.as_ref(),
                st.idx_k.as_ref(),
                dev.scratch.idx_w.as_ref(),
                dev.scratch.scores.as_ref(),
                cfg.indexer_heads,
                cfg.indexer_dim,
                n_kv,
                scale,
            )?;
            backend.topk_indices(
                dev.scratch.scores.as_ref(),
                dev.scratch.indices.as_ref(),
                n_kv,
                cfg.indexer_top_k,
            )?;
            cfg.indexer_top_k
        };
        backend.sparse_mqa(
            dev.scratch.mqa_q.as_ref(),
            st.k.as_ref(),
            st.v.as_ref(),
            dev.scratch.indices.as_ref(),
            dev.scratch.attn.as_ref(),
            cfg.attn_heads,
            hd,
            ksel,
        )?;
        backend.copy_slice(
            dev.scratch.attn.as_ref(),
            0,
            batch.attn.as_ref(),
            t * qn,
            qn,
        )?;
    }
    let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
    gemm_w(
        backend,
        &w.wo,
        b.wo.h(),
        batch.attn.as_ref(),
        batch.mixed.as_ref(),
        n,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn moe_batch(
    backend: &dyn ComputeBackend,
    layer: &NemoLayer,
    bound: &BoundLayer,
    cache: &mut NemoCache,
    cfg: &NemoChonkConfig,
    n: usize,
    n_embd: usize,
) -> Result<()> {
    let w = layer.moe.as_ref().unwrap();
    let b = bound.moe.as_ref().unwrap();
    let side = bound.moe_side.as_ref().unwrap();
    let n_expert = cfg.n_expert.max(1);
    let used = cfg.n_expert_used.max(1);
    let up_rows = w.up_exps.rows / n_expert;
    let up_cols = w.up_exps.cols;
    let down_rows = w.down_exps.rows / n_expert;
    let down_cols = w.down_exps.cols;
    {
        let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
        gemm_w(
            backend,
            &w.gate_inp,
            b.gate_inp.h(),
            batch.shortcut.as_ref(),
            batch.route_logits.as_ref(),
            n,
        )?;
        gemm_w(
            backend,
            &w.latent_down,
            b.latent_down.h(),
            batch.shortcut.as_ref(),
            batch.latent.as_ref(),
            n,
        )?;
        backend.moe_route_rows(
            batch.route_logits.as_ref(),
            side.exp_probs_b.as_ref(),
            batch.moe_ids.as_ref(),
            batch.moe_w.as_ref(),
            n,
            cfg.n_expert,
            cfg.n_expert_used,
            cfg.router_bias_on_logits,
            cfg.expert_norm,
            cfg.expert_scale,
        )?;
        let packed = n * used;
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
        let routed_t0 = std::time::Instant::now();
        backend.gemm_grouped(
            kind_of(&w.up_exps),
            b.up_exps.h(),
            batch.expert_id.as_ref(),
            b.up_stride,
            batch.gathered.as_ref(),
            batch.expert_up.as_ref(),
            packed,
            up_rows,
            up_cols,
        )?;
        backend.relu_sqr_clamp(batch.expert_up.as_ref(), packed * up_rows, RELU_CLAMP)?;
        backend.gemm_grouped(
            kind_of(&w.down_exps),
            b.down_exps.h(),
            batch.expert_id.as_ref(),
            b.down_stride,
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
            batch.routed.as_ref(),
            n,
            used,
            cfg.latent,
        )?;
        backend.rmsnorm_rows(
            batch.routed.as_ref(),
            side.routed_norm.as_ref(),
            batch.routed.as_ref(),
            n,
            cfg.latent,
            cfg.rms_eps,
        )?;
        if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
            backend.sync()?;
            eprintln!(
                "redpyre ffn routed_ms={:.3}",
                routed_t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        let shared_t0 = std::time::Instant::now();
        gemm_w(
            backend,
            &w.up_shexp,
            b.up_shexp.h(),
            batch.cur.as_ref(),
            batch.shared_up.as_ref(),
            n,
        )?;
        backend.relu_sqr_clamp(batch.shared_up.as_ref(), n * w.up_shexp.rows, RELU_CLAMP)?;
        gemm_w(
            backend,
            &w.down_shexp,
            b.down_shexp.h(),
            batch.shared_up.as_ref(),
            batch.shared.as_ref(),
            n,
        )?;
        if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
            backend.sync()?;
            eprintln!(
                "redpyre ffn shared_ms={:.3}",
                shared_t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        let latent_t0 = std::time::Instant::now();
        gemm_w(
            backend,
            &w.latent_up,
            b.latent_up.h(),
            batch.routed.as_ref(),
            batch.up.as_ref(),
            n,
        )?;
        backend.add_scaled(
            batch.shared.as_ref(),
            batch.up.as_ref(),
            batch.update.as_ref(),
            n * n_embd,
            1.0,
        )?;
        if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
            backend.sync()?;
            eprintln!(
                "redpyre ffn latent_up_ms={:.3}",
                latent_t0.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
    Ok(())
}

fn dense_batch(
    backend: &dyn ComputeBackend,
    w: &DenseFfnWeights,
    bound: &BoundLayer,
    cache: &NemoCache,
    n: usize,
) -> Result<()> {
    let b = bound.dense.as_ref().unwrap();
    let batch = cache.dev.as_ref().unwrap().batch.as_ref().unwrap();
    gemm_w(
        backend,
        &w.up,
        b.up.h(),
        batch.cur.as_ref(),
        batch.dense_up.as_ref(),
        n,
    )?;
    backend.relu_sqr_clamp(batch.dense_up.as_ref(), n * w.up.rows, RELU_CLAMP)?;
    gemm_w(
        backend,
        &w.down,
        b.down.h(),
        batch.dense_up.as_ref(),
        batch.update.as_ref(),
        n,
    )?;
    Ok(())
}

fn kind_of(w: &Weight) -> MatvecKind {
    w.kind
}

fn mv_buf(
    backend: &dyn ComputeBackend,
    w: &Weight,
    handle: WeightHandle,
    x: &dyn redpyre_hal::Buffer,
    y: &dyn redpyre_hal::Buffer,
) -> Result<()> {
    backend.matvec_at(kind_of(w), handle, 0, x, y, w.rows, w.cols)
}

fn gdp_device(
    backend: &dyn ComputeBackend,
    layer: &NemoLayer,
    bound: &BoundLayer,
    cache: &mut NemoCache,
    cfg: &NemoChonkConfig,
    _n_embd: usize,
    il: usize,
) -> Result<()> {
    let w = layer.gdp.as_ref().unwrap();
    let b = bound.gdp.as_ref().unwrap();
    let side = bound.gdp_side.as_ref().unwrap();
    let h = cfg.ssm_heads;
    let d = cfg.ssm_state;
    let v = cfg.ssm_inner / h.max(1);
    let r = HOUSEHOLDER;
    let dev = cache.dev.as_ref().unwrap();
    let st = cache.dev.as_ref().unwrap().gdp[il].as_ref().unwrap();
    let proj_t0 = std::time::Instant::now();
    mv_buf(
        backend,
        &w.wq,
        b.wq.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.q.as_ref(),
    )?;
    mv_buf(
        backend,
        &w.wk,
        b.wk.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.k.as_ref(),
    )?;
    mv_buf(
        backend,
        &w.wv,
        b.wv.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.v.as_ref(),
    )?;
    let qn = h * d;
    let kn = r * h * d;
    let vn = r * h * v;
    mv_buf(
        backend,
        &w.beta,
        b.beta.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.beta.as_ref(),
    )?;
    backend.sigmoid_inplace(dev.scratch.beta.as_ref(), r * h)?;
    mv_buf(
        backend,
        &w.alpha,
        b.alpha.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.alpha.as_ref(),
    )?;
    mv_buf(
        backend,
        &w.wg,
        b.wg.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.gate.as_ref(),
    )?;
    if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
        backend.sync()?;
        eprintln!(
            "redpyre decode gdp proj_ms={:.3}",
            proj_t0.elapsed().as_secs_f64() * 1000.0
        );
    }
    if backend.gdp_prefill(
        st.conv.as_ref(),
        st.ssm.as_ref(),
        dev.scratch.q.as_ref(),
        dev.scratch.k.as_ref(),
        dev.scratch.v.as_ref(),
        dev.scratch.alpha.as_ref(),
        dev.scratch.beta.as_ref(),
        dev.scratch.gate.as_ref(),
        side.conv.as_ref(),
        side.dt_bias.as_ref(),
        side.a.as_ref(),
        side.norm.as_ref(),
        dev.scratch.conv_out.as_ref(),
        dev.scratch.gated.as_ref(),
        1,
        h,
        d,
        v,
        r,
        cfg.ssm_conv,
        cfg.ssm_decay_min,
        GDN_L2_EPS,
        cfg.rms_eps,
    )? {
        let wo_t0 = std::time::Instant::now();
        mv_buf(
            backend,
            &w.wo,
            b.wo.h(),
            dev.scratch.gated.as_ref(),
            dev.scratch.mixed.as_ref(),
        )?;
        if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
            backend.sync()?;
            eprintln!(
                "redpyre decode gdp wo_ms={:.3}",
                wo_t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        return Ok(());
    }
    backend.copy_slice(dev.scratch.q.as_ref(), 0, dev.scratch.qkv.as_ref(), 0, qn)?;
    backend.copy_slice(dev.scratch.k.as_ref(), 0, dev.scratch.qkv.as_ref(), qn, kn)?;
    backend.copy_slice(
        dev.scratch.v.as_ref(),
        0,
        dev.scratch.qkv.as_ref(),
        qn + kn,
        vn,
    )?;
    backend.causal_conv_silu(
        st.conv.as_ref(),
        dev.scratch.qkv.as_ref(),
        side.conv.as_ref(),
        dev.scratch.conv_out.as_ref(),
        qn + kn + vn,
        cfg.ssm_conv,
    )?;
    backend.copy_slice(
        dev.scratch.conv_out.as_ref(),
        0,
        dev.scratch.q.as_ref(),
        0,
        qn,
    )?;
    backend.copy_slice(
        dev.scratch.conv_out.as_ref(),
        qn,
        dev.scratch.k.as_ref(),
        0,
        kn,
    )?;
    backend.copy_slice(
        dev.scratch.conv_out.as_ref(),
        qn + kn,
        dev.scratch.v.as_ref(),
        0,
        vn,
    )?;
    backend.l2norm_heads(dev.scratch.q.as_ref(), h, d, GDN_L2_EPS)?;
    backend.l2norm_heads(dev.scratch.k.as_ref(), r * h, d, GDN_L2_EPS)?;
    mv_buf(
        backend,
        &w.beta,
        b.beta.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.beta.as_ref(),
    )?;
    backend.sigmoid_inplace(dev.scratch.beta.as_ref(), r * h)?;
    mv_buf(
        backend,
        &w.alpha,
        b.alpha.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.alpha.as_ref(),
    )?;
    backend.softplus_decay(
        dev.scratch.alpha.as_ref(),
        side.dt_bias.as_ref(),
        side.a.as_ref(),
        h,
        cfg.ssm_decay_min,
    )?;
    backend.gdp_recurrent(
        st.ssm.as_ref(),
        dev.scratch.q.as_ref(),
        dev.scratch.k.as_ref(),
        dev.scratch.v.as_ref(),
        dev.scratch.alpha.as_ref(),
        dev.scratch.beta.as_ref(),
        dev.scratch.gdp_out.as_ref(),
        h,
        d,
        v,
        r,
    )?;
    mv_buf(
        backend,
        &w.wg,
        b.wg.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.gate.as_ref(),
    )?;
    backend.pack_heads(
        dev.scratch.gdp_out.as_ref(),
        dev.scratch.packed.as_ref(),
        h,
        d,
        v,
    )?;
    backend.gated_rmsnorm(
        dev.scratch.packed.as_ref(),
        dev.scratch.gate.as_ref(),
        side.norm.as_ref(),
        dev.scratch.gated.as_ref(),
        h,
        v,
        cfg.rms_eps,
    )?;
    mv_buf(
        backend,
        &w.wo,
        b.wo.h(),
        dev.scratch.gated.as_ref(),
        dev.scratch.mixed.as_ref(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mqa_device(
    backend: &dyn ComputeBackend,
    layer: &NemoLayer,
    bound: &BoundLayer,
    cache: &mut NemoCache,
    cfg: &NemoChonkConfig,
    n_embd: usize,
    il: usize,
    pos: usize,
) -> Result<()> {
    let w = layer.mqa.as_ref().unwrap();
    let b = bound.mqa.as_ref().unwrap();
    let side = bound.mqa_side.as_ref().unwrap();
    let hd = cfg.attn_dim;
    let dev = cache.dev.as_ref().unwrap();
    let st = dev.mqa[il].as_ref().unwrap();
    mv_buf(
        backend,
        &w.wq,
        b.wq.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.mqa_q.as_ref(),
    )?;
    mv_buf(
        backend,
        &w.wk,
        b.wk.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.mqa_k.as_ref(),
    )?;
    mv_buf(
        backend,
        &w.wv,
        b.wv.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.mqa_v.as_ref(),
    )?;
    backend.write_row(dev.scratch.mqa_k.as_ref(), st.k.as_ref(), pos, hd)?;
    backend.write_row(dev.scratch.mqa_v.as_ref(), st.v.as_ref(), pos, hd)?;
    mv_buf(
        backend,
        &w.idx_k,
        b.idx_k.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.idx_row.as_ref(),
    )?;
    backend.layernorm(
        dev.scratch.idx_row.as_ref(),
        side.idx_k_norm.as_ref(),
        side.idx_k_bias.as_ref(),
        dev.scratch.idx_row.as_ref(),
        cfg.indexer_dim,
        cfg.norm_eps,
    )?;
    backend.write_row(
        dev.scratch.idx_row.as_ref(),
        st.idx_k.as_ref(),
        pos,
        cfg.indexer_dim,
    )?;
    let n_kv = pos + 1;
    let ksel = if n_kv <= cfg.indexer_top_k {
        backend.fill_iota(dev.scratch.indices.as_ref(), n_kv)?;
        n_kv
    } else {
        backend.layernorm(
            dev.scratch.cur.as_ref(),
            side.idx_q_norm.as_ref(),
            side.idx_q_bias.as_ref(),
            dev.scratch.hidden.as_ref(),
            n_embd,
            cfg.norm_eps,
        )?;
        mv_buf(
            backend,
            &w.idx_q_b,
            b.idx_q_b.h(),
            dev.scratch.hidden.as_ref(),
            dev.scratch.iq.as_ref(),
        )?;
        mv_buf(
            backend,
            &w.idx_proj,
            b.idx_proj.h(),
            dev.scratch.cur.as_ref(),
            dev.scratch.idx_w.as_ref(),
        )?;
        let scale = 1.0 / ((cfg.indexer_dim * cfg.indexer_heads) as f32).sqrt();
        backend.indexer_scores(
            dev.scratch.iq.as_ref(),
            st.idx_k.as_ref(),
            dev.scratch.idx_w.as_ref(),
            dev.scratch.scores.as_ref(),
            cfg.indexer_heads,
            cfg.indexer_dim,
            n_kv,
            scale,
        )?;
        backend.topk_indices(
            dev.scratch.scores.as_ref(),
            dev.scratch.indices.as_ref(),
            n_kv,
            cfg.indexer_top_k,
        )?;
        cfg.indexer_top_k
    };
    backend.sparse_mqa(
        dev.scratch.mqa_q.as_ref(),
        st.k.as_ref(),
        st.v.as_ref(),
        dev.scratch.indices.as_ref(),
        dev.scratch.attn.as_ref(),
        cfg.attn_heads,
        hd,
        ksel,
    )?;
    mv_buf(
        backend,
        &w.wo,
        b.wo.h(),
        dev.scratch.attn.as_ref(),
        dev.scratch.mixed.as_ref(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn moe_device(
    backend: &dyn ComputeBackend,
    layer: &NemoLayer,
    bound: &BoundLayer,
    cache: &mut NemoCache,
    cfg: &NemoChonkConfig,
    n_embd: usize,
) -> Result<()> {
    let w = layer.moe.as_ref().unwrap();
    let b = bound.moe.as_ref().unwrap();
    let side = bound.moe_side.as_ref().unwrap();
    let dev = cache.dev.as_ref().unwrap();
    mv_buf(
        backend,
        &w.gate_inp,
        b.gate_inp.h(),
        dev.scratch.shortcut.as_ref(),
        dev.scratch.route_logits.as_ref(),
    )?;
    mv_buf(
        backend,
        &w.latent_down,
        b.latent_down.h(),
        dev.scratch.shortcut.as_ref(),
        dev.scratch.latent.as_ref(),
    )?;
    backend.moe_route(
        dev.scratch.route_logits.as_ref(),
        side.exp_probs_b.as_ref(),
        dev.scratch.ids.as_ref(),
        dev.scratch.expert_w.as_ref(),
        cfg.n_expert,
        cfg.n_expert_used,
        cfg.router_bias_on_logits,
        cfg.expert_norm,
        cfg.expert_scale,
    )?;
    let n_expert = cfg.n_expert.max(1);
    let up_rows = w.up_exps.rows / n_expert;
    let up_cols = w.up_exps.cols;
    let down_rows = w.down_exps.rows / n_expert;
    let down_cols = w.down_exps.cols;
    backend.fill_zero(dev.scratch.acc.as_ref(), cfg.latent)?;
    let used = cfg.n_expert_used.max(1);
    let expert_t0 = std::time::Instant::now();
    backend.matvec_id_n(
        kind_of(&w.up_exps),
        b.up_exps.h(),
        dev.scratch.ids.as_ref(),
        used,
        b.up_stride,
        dev.scratch.latent.as_ref(),
        dev.scratch.expert_up.as_ref(),
        up_rows,
        up_cols,
        0,
        up_rows,
    )?;
    backend.relu_sqr_clamp(dev.scratch.expert_up.as_ref(), used * up_rows, RELU_CLAMP)?;
    backend.matvec_id_n(
        kind_of(&w.down_exps),
        b.down_exps.h(),
        dev.scratch.ids.as_ref(),
        used,
        b.down_stride,
        dev.scratch.expert_up.as_ref(),
        dev.scratch.expert_down.as_ref(),
        down_rows,
        down_cols,
        up_rows,
        down_rows,
    )?;
    backend.add_scaled_slots(
        dev.scratch.expert_down.as_ref(),
        dev.scratch.expert_w.as_ref(),
        dev.scratch.acc.as_ref(),
        cfg.latent,
        used,
    )?;
    if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
        backend.sync()?;
        eprintln!(
            "redpyre decode moe expert_ms={:.3}",
            expert_t0.elapsed().as_secs_f64() * 1000.0
        );
    }
    backend.rmsnorm_buf(
        dev.scratch.acc.as_ref(),
        side.routed_norm.as_ref(),
        dev.scratch.latent.as_ref(),
        cfg.latent,
        cfg.rms_eps,
    )?;
    mv_buf(
        backend,
        &w.up_shexp,
        b.up_shexp.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.shared.as_ref(),
    )?;
    backend.relu_sqr_clamp(dev.scratch.shared.as_ref(), w.up_shexp.rows, RELU_CLAMP)?;
    mv_buf(
        backend,
        &w.down_shexp,
        b.down_shexp.h(),
        dev.scratch.shared.as_ref(),
        dev.scratch.update.as_ref(),
    )?;
    mv_buf(
        backend,
        &w.latent_up,
        b.latent_up.h(),
        dev.scratch.latent.as_ref(),
        dev.scratch.up.as_ref(),
    )?;
    backend.add_scaled(
        dev.scratch.update.as_ref(),
        dev.scratch.up.as_ref(),
        dev.scratch.update.as_ref(),
        n_embd,
        1.0,
    )?;
    Ok(())
}

fn dense_device(
    backend: &dyn ComputeBackend,
    w: &DenseFfnWeights,
    bound: &BoundLayer,
    cache: &mut NemoCache,
) -> Result<()> {
    let b = bound.dense.as_ref().unwrap();
    let dev = cache.dev.as_ref().unwrap();
    mv_buf(
        backend,
        &w.up,
        b.up.h(),
        dev.scratch.cur.as_ref(),
        dev.scratch.dense_up.as_ref(),
    )?;
    backend.relu_sqr_clamp(dev.scratch.dense_up.as_ref(), w.up.rows, RELU_CLAMP)?;
    mv_buf(
        backend,
        &w.down,
        b.down.h(),
        dev.scratch.dense_up.as_ref(),
        dev.scratch.update.as_ref(),
    )?;
    Ok(())
}

pub(crate) struct BoundLayer {
    pub gdp: Option<BoundGdp>,
    pub mqa: Option<BoundMqa>,
    pub moe: Option<BoundMoe>,
    pub dense: Option<BoundDense>,
    pub attn_norm: Box<dyn redpyre_hal::Buffer>,
    pub ffn_norm: Option<Box<dyn redpyre_hal::Buffer>>,
    pub hc_attn_read: Box<dyn redpyre_hal::Buffer>,
    pub hc_attn_write: Box<dyn redpyre_hal::Buffer>,
    pub hc_attn_mix: Box<dyn redpyre_hal::Buffer>,
    pub hc_ffn_read: Option<Box<dyn redpyre_hal::Buffer>>,
    pub hc_ffn_write: Option<Box<dyn redpyre_hal::Buffer>>,
    pub hc_ffn_mix: Option<Box<dyn redpyre_hal::Buffer>>,
    pub gdp_side: Option<BoundGdpSide>,
    pub mqa_side: Option<BoundMqaSide>,
    pub moe_side: Option<BoundMoeSide>,
}

pub struct BoundGdpSide {
    pub conv: Box<dyn redpyre_hal::Buffer>,
    pub a: Box<dyn redpyre_hal::Buffer>,
    pub dt_bias: Box<dyn redpyre_hal::Buffer>,
    pub norm: Box<dyn redpyre_hal::Buffer>,
}

pub struct BoundMqaSide {
    pub idx_q_norm: Box<dyn redpyre_hal::Buffer>,
    pub idx_q_bias: Box<dyn redpyre_hal::Buffer>,
    pub idx_k_norm: Box<dyn redpyre_hal::Buffer>,
    pub idx_k_bias: Box<dyn redpyre_hal::Buffer>,
}

pub struct BoundMoeSide {
    pub pre_exp_norm: Box<dyn redpyre_hal::Buffer>,
    pub exp_probs_b: Box<dyn redpyre_hal::Buffer>,
    pub routed_norm: Box<dyn redpyre_hal::Buffer>,
    pub hc_moe_read: Box<dyn redpyre_hal::Buffer>,
}

pub(crate) struct BoundGdp {
    pub wq: crate::model::BoundWeight,
    pub wk: crate::model::BoundWeight,
    pub wv: crate::model::BoundWeight,
    pub wo: crate::model::BoundWeight,
    pub wg: crate::model::BoundWeight,
    pub alpha: crate::model::BoundWeight,
    pub beta: crate::model::BoundWeight,
}

pub(crate) struct BoundMqa {
    pub wq: crate::model::BoundWeight,
    pub wk: crate::model::BoundWeight,
    pub wv: crate::model::BoundWeight,
    pub wo: crate::model::BoundWeight,
    pub idx_q_b: crate::model::BoundWeight,
    pub idx_k: crate::model::BoundWeight,
    pub idx_proj: crate::model::BoundWeight,
}

pub(crate) struct BoundMoe {
    pub gate_inp: crate::model::BoundWeight,
    pub latent_down: crate::model::BoundWeight,
    pub latent_up: crate::model::BoundWeight,
    pub up_exps: crate::model::BoundWeight,
    pub down_exps: crate::model::BoundWeight,
    pub up_stride: usize,
    pub down_stride: usize,
    pub up_shexp: crate::model::BoundWeight,
    pub down_shexp: crate::model::BoundWeight,
}

pub(crate) struct BoundDense {
    pub up: crate::model::BoundWeight,
    pub down: crate::model::BoundWeight,
}

pub(crate) struct NemoBound {
    pub layers: Vec<BoundLayer>,
    pub hc_head_read: Box<dyn redpyre_hal::Buffer>,
    pub output_norm: Box<dyn redpyre_hal::Buffer>,
}

pub(crate) fn bind_weights(
    backend: &std::sync::Arc<dyn ComputeBackend>,
    weights: &NemoChonkWeights,
    output_norm: &[f32],
) -> Result<NemoBound> {
    let mut layers = Vec::new();
    for layer in &weights.layers {
        layers.push(BoundLayer {
            gdp: layer
                .gdp
                .as_ref()
                .map(|g| {
                    Ok::<_, HalError>(BoundGdp {
                        wq: bind_one(backend, &g.wq)?,
                        wk: bind_one(backend, &g.wk)?,
                        wv: bind_one(backend, &g.wv)?,
                        wo: bind_one(backend, &g.wo)?,
                        wg: bind_one(backend, &g.wg)?,
                        alpha: bind_one(backend, &g.alpha)?,
                        beta: bind_one(backend, &g.beta)?,
                    })
                })
                .transpose()?,
            mqa: layer
                .mqa
                .as_ref()
                .map(|m| {
                    Ok::<_, HalError>(BoundMqa {
                        wq: bind_one(backend, &m.wq)?,
                        wk: bind_one(backend, &m.wk)?,
                        wv: bind_one(backend, &m.wv)?,
                        wo: bind_one(backend, &m.wo)?,
                        idx_q_b: bind_one(backend, &m.idx_q_b)?,
                        idx_k: bind_one(backend, &m.idx_k)?,
                        idx_proj: bind_one(backend, &m.idx_proj)?,
                    })
                })
                .transpose()?,
            moe: layer
                .moe
                .as_ref()
                .map(|m| {
                    let n_expert = weights.cfg.n_expert.max(1);
                    Ok::<_, HalError>(BoundMoe {
                        gate_inp: bind_one(backend, &m.gate_inp)?,
                        latent_down: bind_one(backend, &m.latent_down)?,
                        latent_up: bind_one(backend, &m.latent_up)?,
                        up_exps: bind_one(backend, &m.up_exps)?,
                        down_exps: bind_one(backend, &m.down_exps)?,
                        up_stride: expert_stride(&m.up_exps, n_expert)?,
                        down_stride: expert_stride(&m.down_exps, n_expert)?,
                        up_shexp: bind_one(backend, &m.up_shexp)?,
                        down_shexp: bind_one(backend, &m.down_shexp)?,
                    })
                })
                .transpose()?,
            dense: layer
                .dense
                .as_ref()
                .map(|d| {
                    Ok::<_, HalError>(BoundDense {
                        up: bind_one(backend, &d.up)?,
                        down: bind_one(backend, &d.down)?,
                    })
                })
                .transpose()?,
            attn_norm: upload_f32(backend, &layer.attn_norm)?,
            ffn_norm: layer
                .ffn_norm
                .as_ref()
                .map(|v| upload_f32(backend, v))
                .transpose()?,
            hc_attn_read: upload_f32(backend, &layer.hc_attn_read)?,
            hc_attn_write: upload_f32(backend, &layer.hc_attn_write)?,
            hc_attn_mix: upload_f32(backend, &layer.hc_attn_mix)?,
            hc_ffn_read: layer
                .hc_ffn_read
                .as_ref()
                .map(|v| upload_f32(backend, v))
                .transpose()?,
            hc_ffn_write: layer
                .hc_ffn_write
                .as_ref()
                .map(|v| upload_f32(backend, v))
                .transpose()?,
            hc_ffn_mix: layer
                .hc_ffn_mix
                .as_ref()
                .map(|v| upload_f32(backend, v))
                .transpose()?,
            gdp_side: layer
                .gdp
                .as_ref()
                .map(|g| {
                    Ok::<_, HalError>(BoundGdpSide {
                        conv: upload_f32(backend, &g.conv)?,
                        a: upload_f32(backend, &g.a)?,
                        dt_bias: upload_f32(backend, &g.dt_bias)?,
                        norm: upload_f32(backend, &g.norm)?,
                    })
                })
                .transpose()?,
            mqa_side: layer
                .mqa
                .as_ref()
                .map(|m| {
                    Ok::<_, HalError>(BoundMqaSide {
                        idx_q_norm: upload_f32(backend, &m.idx_q_norm)?,
                        idx_q_bias: upload_f32(backend, &m.idx_q_bias)?,
                        idx_k_norm: upload_f32(backend, &m.idx_k_norm)?,
                        idx_k_bias: upload_f32(backend, &m.idx_k_bias)?,
                    })
                })
                .transpose()?,
            moe_side: layer
                .moe
                .as_ref()
                .map(|m| {
                    Ok::<_, HalError>(BoundMoeSide {
                        pre_exp_norm: upload_f32(backend, &m.pre_exp_norm)?,
                        exp_probs_b: upload_f32(backend, &m.exp_probs_b)?,
                        routed_norm: upload_f32(backend, &m.routed_norm)?,
                        hc_moe_read: upload_f32(backend, &m.hc_moe_read)?,
                    })
                })
                .transpose()?,
        });
    }
    Ok(NemoBound {
        layers,
        hc_head_read: upload_f32(backend, &weights.hc_head_read)?,
        output_norm: upload_f32(backend, output_norm)?,
    })
}

fn expert_stride(w: &Weight, n_expert: usize) -> Result<usize> {
    let n_expert = n_expert.max(1);
    let bytes = w.bytes.len();
    if !bytes.is_multiple_of(n_expert) {
        return Err(HalError::Shape(format!(
            "expert tensor bytes {bytes} not divisible by {n_expert}"
        )));
    }
    Ok(bytes / n_expert)
}

fn bind_one(
    backend: &std::sync::Arc<dyn ComputeBackend>,
    w: &Weight,
) -> Result<crate::model::BoundWeight> {
    crate::model::BoundWeight::bind(backend, &w.bytes)
}

fn upload_f32(
    backend: &std::sync::Arc<dyn ComputeBackend>,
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
    dequantize_tensor(kind_dtype(w.kind), &w.bytes, w.rows * w.cols)
        .map_err(|e| error_map(e.to_string()))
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
