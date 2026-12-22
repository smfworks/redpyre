use std::path::{Path, PathBuf};
use std::sync::Arc;

use redpyre_formats::{GgmlType, GgufFile, SafetensorsFile};
use redpyre_hal::ops::{AttentionGqa, MatvecKind, RopeParams};
use redpyre_hal::{ComputeBackend, HalError, Result};

use crate::config::{ArchKind, ModelConfig};
use crate::error_map::error_map;
use crate::kv::KvCache;
use crate::tokenizer::Tokenizer;

#[derive(Clone)]
pub struct Weight {
    pub kind: MatvecKind,
    pub bytes: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
}

impl Weight {
    fn f32_vec(&self) -> Result<Vec<f32>> {
        let dtype = match self.kind {
            MatvecKind::F32 => GgmlType::F32,
            MatvecKind::F16 => GgmlType::F16,
            MatvecKind::Bf16 => GgmlType::Bf16,
            MatvecKind::Q8_0 => GgmlType::Q8_0,
            MatvecKind::Q4K => GgmlType::Q4K,
        };
        Ok(redpyre_formats::dequantize_tensor(
            dtype,
            &self.bytes,
            self.rows * self.cols,
        )?)
    }
}

pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: Weight,
    pub wk: Weight,
    pub wv: Weight,
    pub wo: Weight,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: Option<Weight>,
    pub ffn_up: Option<Weight>,
    pub ffn_down: Option<Weight>,
    pub router: Option<Weight>,
    pub experts_gate: Vec<Weight>,
    pub experts_up: Vec<Weight>,
    pub experts_down: Vec<Weight>,
    pub shared_gate: Option<Weight>,
    pub shared_up: Option<Weight>,
    pub shared_down: Option<Weight>,
}

pub enum ModelSource {
    Gguf(GgufFile),
    Safetensors(SafetensorsFile),
}

pub struct LoadedModel {
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    pub embed: Weight,
    pub output_norm: Vec<f32>,
    pub lm_head: Weight,
    pub layers: Vec<LayerWeights>,
    pub path: PathBuf,
}

impl LoadedModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            return Self::load_dir(path);
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "gguf" {
            Self::load_gguf(path)
        } else if ext == "safetensors" {
            Self::load_safetensors(path)
        } else {
            // Probe magic.
            let mut magic = [0u8; 4];
            if let Ok(mut f) = std::fs::File::open(path) {
                use std::io::Read;
                let _ = f.read(&mut magic);
            }
            if &magic == b"GGUF" {
                Self::load_gguf(path)
            } else {
                Self::load_safetensors(path)
            }
        }
    }

    fn load_dir(dir: &Path) -> Result<Self> {
        let gguf = std::fs::read_dir(dir)
            .map_err(|e| error_map(e.to_string()))?
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("gguf"));
        if let Some(p) = gguf {
            return Self::load_gguf(&p);
        }
        let st = dir.join("model.safetensors");
        if st.exists() {
            return Self::load_safetensors(&st);
        }
        Err(error_map(format!(
            "no .gguf or model.safetensors in {}",
            dir.display()
        )))
    }

    pub fn load_gguf(path: &Path) -> Result<Self> {
        let g = GgufFile::open(path)?;
        let mut config = ModelConfig::from_gguf(&g)?;
        let tokenizer = Tokenizer::from_gguf(&g);
        if config.n_vocab == 0 {
            config.n_vocab = tokenizer.tokens.len();
        }
        let embed = gguf_weight(&g, &["token_embd.weight"])?;
        // token_embd is [n_embd, n_vocab] in ggml (ne0 = n_embd)
        let output_norm = gguf_f32(&g, &["output_norm.weight"])?;
        let lm_head = gguf_weight(&g, &["output.weight", "token_embd.weight"])?;
        let mut layers = Vec::new();
        for i in 0..config.n_layer {
            layers.push(load_gguf_layer(&g, i, &config)?);
        }
        Ok(Self {
            config,
            tokenizer,
            embed,
            output_norm,
            lm_head,
            layers,
            path: path.to_path_buf(),
        })
    }

    pub fn load_safetensors(path: &Path) -> Result<Self> {
        let st = SafetensorsFile::open(path)?;
        let dir = path.parent().unwrap_or(Path::new("."));
        let cfg_path = dir.join("config.json");
        let mut config = if cfg_path.exists() {
            let json = std::fs::read_to_string(&cfg_path).map_err(|e| error_map(e.to_string()))?;
            ModelConfig::from_hf_json(&json, 0)?
        } else {
            ModelConfig::infer_from_safetensors(&st)?
        };
        let tokenizer = Tokenizer::from_tokenizer_json(&dir.join("tokenizer.json"))
            .unwrap_or_else(|| Tokenizer::byte_fallback(config.n_vocab.max(32)));
        if config.n_vocab == 0 {
            config.n_vocab = tokenizer.tokens.len();
        }
        let embed = st_weight(
            &st,
            &[
                "model.embed_tokens.weight",
                "tok_embeddings.weight",
                "embed.weight",
            ],
        )?;
        let output_norm = st_f32(
            &st,
            &["model.norm.weight", "norm.weight", "output_norm.weight"],
        )?;
        let lm_head = st_weight(
            &st,
            &[
                "lm_head.weight",
                "output.weight",
                "model.embed_tokens.weight",
            ],
        )
        .unwrap_or_else(|_| embed.clone());
        let mut layers = Vec::new();
        for i in 0..config.n_layer {
            layers.push(load_st_layer(&st, i, &config)?);
        }
        Ok(Self {
            config,
            tokenizer,
            embed,
            output_norm,
            lm_head,
            layers,
            path: path.to_path_buf(),
        })
    }

    pub fn weight_bytes(&self) -> u64 {
        let mut n = self.embed.bytes.len() + self.lm_head.bytes.len();
        for l in &self.layers {
            n += l.wq.bytes.len() + l.wk.bytes.len() + l.wv.bytes.len() + l.wo.bytes.len();
            if let Some(w) = &l.ffn_gate {
                n += w.bytes.len();
            }
            if let Some(w) = &l.ffn_up {
                n += w.bytes.len();
            }
            if let Some(w) = &l.ffn_down {
                n += w.bytes.len();
            }
            for w in l
                .experts_gate
                .iter()
                .chain(l.experts_up.iter())
                .chain(l.experts_down.iter())
            {
                n += w.bytes.len();
            }
        }
        n as u64
    }

    /// Active bytes touched per decode token (dense: all weights; MoE: attn + top-k experts).
    pub fn active_bytes_per_token(&self) -> u64 {
        match self.config.kind {
            ArchKind::Dense => self.weight_bytes(),
            ArchKind::Moe => {
                let mut n = self.embed.bytes.len() as u64 / self.config.n_vocab.max(1) as u64;
                n += self.lm_head.bytes.len() as u64;
                for l in &self.layers {
                    n += (l.wq.bytes.len() + l.wk.bytes.len() + l.wv.bytes.len() + l.wo.bytes.len())
                        as u64;
                    if let Some(r) = &l.router {
                        n += r.bytes.len() as u64;
                    }
                    let k = self.config.n_expert_used.min(l.experts_gate.len().max(1));
                    for i in 0..k {
                        if let Some(w) = l.experts_gate.get(i) {
                            n += w.bytes.len() as u64;
                        }
                        if let Some(w) = l.experts_up.get(i) {
                            n += w.bytes.len() as u64;
                        }
                        if let Some(w) = l.experts_down.get(i) {
                            n += w.bytes.len() as u64;
                        }
                    }
                }
                n
            }
        }
    }
}

pub struct Runtime {
    pub backend: Arc<dyn ComputeBackend>,
    pub model: LoadedModel,
    pub kv: KvCache,
}

impl Runtime {
    pub fn new(
        backend: Arc<dyn ComputeBackend>,
        model: LoadedModel,
        max_seq: usize,
    ) -> Result<Self> {
        let kv = KvCache::new(
            backend.as_ref(),
            model.config.n_layer,
            model.config.n_head_kv,
            model.config.head_dim,
            max_seq,
        )?;
        Ok(Self { backend, model, kv })
    }

    pub fn reset(&mut self) {
        self.kv.reset();
    }

    /// Forward one token at position `self.kv.len`, returning logits.
    pub fn forward_token(&mut self, token: u32) -> Result<Vec<f32>> {
        let cfg = self.model.config.clone();
        let pos = self.kv.len;
        if pos >= self.kv.max_seq {
            return Err(HalError::Shape("context overflow".into()));
        }
        let be = self.backend.as_ref();
        let dim = cfg.n_embd;
        let x = be.alloc_f32(dim)?;
        be.embed(
            self.model.embed.kind,
            &self.model.embed.bytes,
            token,
            x.as_ref(),
            embed_dim(&self.model.embed, cfg.n_vocab, dim),
            embed_vocab(&self.model.embed, cfg.n_vocab, dim),
        )?;

        let xb = be.alloc_f32(dim)?;
        let q = be.alloc_f32(cfg.n_head * cfg.head_dim)?;
        let k = be.alloc_f32(cfg.n_head_kv * cfg.head_dim)?;
        let v = be.alloc_f32(cfg.n_head_kv * cfg.head_dim)?;
        let attn = be.alloc_f32(cfg.n_head * cfg.head_dim)?;
        let proj = be.alloc_f32(dim)?;

        for (li, layer) in self.model.layers.iter().enumerate() {
            be.rmsnorm(
                x.as_ref(),
                &layer.attn_norm,
                xb.as_ref(),
                1,
                dim,
                cfg.rms_eps,
            )?;
            matvec_buf(be, &layer.wq, xb.as_ref(), q.as_ref())?;
            matvec_buf(be, &layer.wk, xb.as_ref(), k.as_ref())?;
            matvec_buf(be, &layer.wv, xb.as_ref(), v.as_ref())?;
            be.rope(
                q.as_ref(),
                k.as_ref(),
                RopeParams {
                    n_heads: cfg.n_head,
                    n_kv_heads: cfg.n_head_kv,
                    head_dim: cfg.head_dim,
                    pos,
                    theta: cfg.rope_theta,
                    n_tokens: 1,
                },
            )?;
            be.write_kv(
                k.as_ref(),
                v.as_ref(),
                self.kv.k[li].as_ref(),
                self.kv.v[li].as_ref(),
                redpyre_hal::ops::KvLayout {
                    n_kv_heads: cfg.n_head_kv,
                    head_dim: cfg.head_dim,
                    pos,
                    n_tokens: 1,
                    max_seq: self.kv.max_seq,
                },
            )?;
            be.attention_gqa(
                q.as_ref(),
                self.kv.k[li].as_ref(),
                self.kv.v[li].as_ref(),
                attn.as_ref(),
                AttentionGqa {
                    n_heads: cfg.n_head,
                    n_kv_heads: cfg.n_head_kv,
                    head_dim: cfg.head_dim,
                    seq_len: pos + 1,
                    n_tokens: 1,
                    pos0: pos,
                },
            )?;
            matvec_buf(be, &layer.wo, attn.as_ref(), proj.as_ref())?;
            be.add(x.as_ref(), proj.as_ref(), x.as_ref(), dim)?;

            be.rmsnorm(
                x.as_ref(),
                &layer.ffn_norm,
                xb.as_ref(),
                1,
                dim,
                cfg.rms_eps,
            )?;
            match cfg.kind {
                ArchKind::Dense => {
                    dense_ffn(be, layer, xb.as_ref(), proj.as_ref(), dim, cfg.n_ff)?;
                }
                ArchKind::Moe => {
                    moe_ffn(be, layer, xb.as_ref(), proj.as_ref(), &cfg)?;
                }
            }
            be.add(x.as_ref(), proj.as_ref(), x.as_ref(), dim)?;
        }

        be.rmsnorm(
            x.as_ref(),
            &self.model.output_norm,
            xb.as_ref(),
            1,
            dim,
            cfg.rms_eps,
        )?;
        let logits_n = self.model.lm_head.rows.max(cfg.n_vocab);
        let logits = be.alloc_f32(logits_n)?;
        matvec_buf(be, &self.model.lm_head, xb.as_ref(), logits.as_ref())?;
        self.kv.len += 1;
        let mut out = logits.as_f32_slice()?;
        out.truncate(cfg.n_vocab.max(1).min(out.len()));
        Ok(out)
    }
}

fn embed_dim(w: &Weight, _n_vocab: usize, n_embd: usize) -> usize {
    if w.cols == n_embd {
        w.cols
    } else if w.rows == n_embd {
        w.rows
    } else {
        n_embd
    }
}

fn embed_vocab(w: &Weight, n_vocab: usize, n_embd: usize) -> usize {
    if w.rows == n_vocab || w.cols == n_embd {
        w.rows
    } else {
        n_vocab
    }
}

fn matvec_buf(
    be: &dyn ComputeBackend,
    w: &Weight,
    x: &dyn redpyre_hal::Buffer,
    y: &dyn redpyre_hal::Buffer,
) -> Result<()> {
    be.matvec(w.kind, &w.bytes, x, y, w.rows, w.cols)
}

fn dense_ffn(
    be: &dyn ComputeBackend,
    layer: &LayerWeights,
    x: &dyn redpyre_hal::Buffer,
    out: &dyn redpyre_hal::Buffer,
    dim: usize,
    n_ff: usize,
) -> Result<()> {
    let gate_w = layer
        .ffn_gate
        .as_ref()
        .ok_or_else(|| error_map("missing ffn_gate"))?;
    let up_w = layer
        .ffn_up
        .as_ref()
        .ok_or_else(|| error_map("missing ffn_up"))?;
    let down_w = layer
        .ffn_down
        .as_ref()
        .ok_or_else(|| error_map("missing ffn_down"))?;
    let gate = be.alloc_f32(n_ff)?;
    let up = be.alloc_f32(n_ff)?;
    let hid = be.alloc_f32(n_ff)?;
    matvec_buf(be, gate_w, x, gate.as_ref())?;
    matvec_buf(be, up_w, x, up.as_ref())?;
    be.swiglu(gate.as_ref(), up.as_ref(), hid.as_ref(), n_ff)?;
    let _ = dim;
    matvec_buf(be, down_w, hid.as_ref(), out)
}

fn moe_ffn(
    be: &dyn ComputeBackend,
    layer: &LayerWeights,
    x: &dyn redpyre_hal::Buffer,
    out: &dyn redpyre_hal::Buffer,
    cfg: &ModelConfig,
) -> Result<()> {
    let router = layer
        .router
        .as_ref()
        .ok_or_else(|| error_map("missing MoE router"))?;
    let n_expert = cfg.n_expert.max(layer.experts_gate.len());
    let logits_b = be.alloc_f32(n_expert)?;
    matvec_buf(be, router, x, logits_b.as_ref())?;
    let mut logits = logits_b.as_f32_slice()?;
    logits.truncate(n_expert);
    let mut order: Vec<usize> = (0..n_expert).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let k = cfg.n_expert_used.min(n_expert).max(1);
    let chosen = &order[..k];
    // softmax over selected logits
    let max = chosen
        .iter()
        .map(|&i| logits[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut weights: Vec<f32> = chosen.iter().map(|&i| (logits[i] - max).exp()).collect();
    let sum: f32 = weights.iter().sum();
    for w in &mut weights {
        *w /= sum.max(1e-12);
    }

    let acc = be.alloc_f32(cfg.n_embd)?;
    acc.write_f32(&vec![0.0; cfg.n_embd])?;
    let tmp = be.alloc_f32(cfg.n_embd)?;
    for (slot, &e) in chosen.iter().enumerate() {
        expert_ffn(
            be,
            &layer.experts_gate[e],
            &layer.experts_up[e],
            &layer.experts_down[e],
            x,
            tmp.as_ref(),
            cfg.n_ff,
        )?;
        be.axpy(acc.as_ref(), tmp.as_ref(), weights[slot], cfg.n_embd)?;
    }
    if let (Some(g), Some(u), Some(d)) = (&layer.shared_gate, &layer.shared_up, &layer.shared_down)
    {
        expert_ffn(be, g, u, d, x, tmp.as_ref(), cfg.n_ff_shared.max(cfg.n_ff))?;
        be.axpy(acc.as_ref(), tmp.as_ref(), 1.0, cfg.n_embd)?;
    }
    be.copy(acc.as_ref(), out, cfg.n_embd)
}

fn expert_ffn(
    be: &dyn ComputeBackend,
    gate_w: &Weight,
    up_w: &Weight,
    down_w: &Weight,
    x: &dyn redpyre_hal::Buffer,
    out: &dyn redpyre_hal::Buffer,
    n_ff: usize,
) -> Result<()> {
    let gate = be.alloc_f32(n_ff)?;
    let up = be.alloc_f32(n_ff)?;
    let hid = be.alloc_f32(n_ff)?;
    matvec_buf(be, gate_w, x, gate.as_ref())?;
    matvec_buf(be, up_w, x, up.as_ref())?;
    be.swiglu(gate.as_ref(), up.as_ref(), hid.as_ref(), n_ff)?;
    matvec_buf(be, down_w, hid.as_ref(), out)
}

fn gguf_weight(g: &GgufFile, names: &[&str]) -> Result<Weight> {
    for n in names {
        if let Some(t) = g.tensor(n) {
            if !t.dtype.is_phase1() {
                return Err(error_map(format!(
                    "tensor {n} dtype {} not in Phase 1 set",
                    t.dtype.name()
                )));
            }
            return Ok(Weight {
                kind: t.dtype.into(),
                bytes: g.tensor_data(t)?.to_vec(),
                rows: t.nrows(),
                cols: t.ncols(),
            });
        }
    }
    Err(error_map(format!("missing tensor {:?}", names)))
}

fn gguf_f32(g: &GgufFile, names: &[&str]) -> Result<Vec<f32>> {
    let w = gguf_weight(g, names)?;
    w.f32_vec()
}

fn load_gguf_layer(g: &GgufFile, i: usize, cfg: &ModelConfig) -> Result<LayerWeights> {
    let p = |s: &str| format!("blk.{i}.{s}");
    let attn_norm = gguf_f32(g, &[&p("attn_norm.weight")])?;
    let wq = gguf_weight(g, &[&p("attn_q.weight")])?;
    let wk = gguf_weight(g, &[&p("attn_k.weight")])?;
    let wv = gguf_weight(g, &[&p("attn_v.weight")])?;
    let wo = gguf_weight(g, &[&p("attn_output.weight")])?;
    let ffn_norm = gguf_f32(g, &[&p("ffn_norm.weight")])?;
    match cfg.kind {
        ArchKind::Dense => Ok(LayerWeights {
            attn_norm,
            wq,
            wk,
            wv,
            wo,
            ffn_norm,
            ffn_gate: Some(gguf_weight(g, &[&p("ffn_gate.weight")])?),
            ffn_up: Some(gguf_weight(g, &[&p("ffn_up.weight")])?),
            ffn_down: Some(gguf_weight(g, &[&p("ffn_down.weight")])?),
            router: None,
            experts_gate: vec![],
            experts_up: vec![],
            experts_down: vec![],
            shared_gate: None,
            shared_up: None,
            shared_down: None,
        }),
        ArchKind::Moe => {
            let router = gguf_weight(g, &[&p("ffn_gate_inp.weight"), &p("ffn_gate.weight")])?;
            let mut experts_gate = Vec::new();
            let mut experts_up = Vec::new();
            let mut experts_down = Vec::new();
            if g.tensor(&p("ffn_gate_exps.weight")).is_some() {
                split_experts(
                    &gguf_weight(g, &[&p("ffn_gate_exps.weight")])?,
                    cfg.n_expert,
                    &mut experts_gate,
                )?;
                split_experts(
                    &gguf_weight(g, &[&p("ffn_up_exps.weight")])?,
                    cfg.n_expert,
                    &mut experts_up,
                )?;
                split_experts(
                    &gguf_weight(g, &[&p("ffn_down_exps.weight")])?,
                    cfg.n_expert,
                    &mut experts_down,
                )?;
            } else {
                for e in 0..cfg.n_expert {
                    experts_gate.push(gguf_weight(g, &[&format!("blk.{i}.ffn_gate.{e}.weight")])?);
                    experts_up.push(gguf_weight(g, &[&format!("blk.{i}.ffn_up.{e}.weight")])?);
                    experts_down.push(gguf_weight(g, &[&format!("blk.{i}.ffn_down.{e}.weight")])?);
                }
            }
            Ok(LayerWeights {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                ffn_norm,
                ffn_gate: None,
                ffn_up: None,
                ffn_down: None,
                router: Some(router),
                experts_gate,
                experts_up,
                experts_down,
                shared_gate: g
                    .tensor(&p("ffn_gate_shexp.weight"))
                    .map(|_| gguf_weight(g, &[&p("ffn_gate_shexp.weight")]))
                    .transpose()?,
                shared_up: g
                    .tensor(&p("ffn_up_shexp.weight"))
                    .map(|_| gguf_weight(g, &[&p("ffn_up_shexp.weight")]))
                    .transpose()?,
                shared_down: g
                    .tensor(&p("ffn_down_shexp.weight"))
                    .map(|_| gguf_weight(g, &[&p("ffn_down_shexp.weight")]))
                    .transpose()?,
            })
        }
    }
}

fn split_experts(packed: &Weight, n_expert: usize, out: &mut Vec<Weight>) -> Result<()> {
    if n_expert == 0 {
        return Err(error_map("n_expert is 0"));
    }
    let bytes_per = packed.bytes.len() / n_expert;
    // Packed expert tensors are typically [cols, rows, n_expert] so rows_total = rows * n_expert
    let rows = packed.rows / n_expert.max(1);
    for e in 0..n_expert {
        out.push(Weight {
            kind: packed.kind,
            bytes: packed.bytes[e * bytes_per..(e + 1) * bytes_per].to_vec(),
            rows: rows.max(1),
            cols: packed.cols,
        });
    }
    Ok(())
}

fn st_weight(st: &SafetensorsFile, names: &[&str]) -> Result<Weight> {
    for n in names {
        if let Some(t) = st.tensor(n) {
            let kind = match t.dtype {
                redpyre_formats::SafeDtype::F32 => MatvecKind::F32,
                redpyre_formats::SafeDtype::F16 => MatvecKind::F16,
                redpyre_formats::SafeDtype::Bf16 => MatvecKind::Bf16,
                other => {
                    return Err(error_map(format!(
                        "safetensors dtype {} unsupported",
                        other.name()
                    )))
                }
            };
            // HF stores [out, in] row-major; treat as rows=out, cols=in
            let (rows, cols) = if t.shape.len() == 2 {
                (t.shape[0], t.shape[1])
            } else if t.shape.len() == 1 {
                (1, t.shape[0])
            } else {
                (t.n_elements(), 1)
            };
            return Ok(Weight {
                kind,
                bytes: st.tensor_bytes(n)?.to_vec(),
                rows,
                cols,
            });
        }
    }
    Err(error_map(format!("missing safetensors tensor {:?}", names)))
}

fn st_f32(st: &SafetensorsFile, names: &[&str]) -> Result<Vec<f32>> {
    st_weight(st, names)?.f32_vec()
}

fn load_st_layer(st: &SafetensorsFile, i: usize, cfg: &ModelConfig) -> Result<LayerWeights> {
    let p = |s: &str| format!("model.layers.{i}.{s}");
    let attn_norm = st_f32(
        st,
        &[
            &p("input_layernorm.weight"),
            &format!("layers.{i}.attention_norm.weight"),
        ],
    )?;
    let wq = st_weight(st, &[&p("self_attn.q_proj.weight")])?;
    let wk = st_weight(st, &[&p("self_attn.k_proj.weight")])?;
    let wv = st_weight(st, &[&p("self_attn.v_proj.weight")])?;
    let wo = st_weight(st, &[&p("self_attn.o_proj.weight")])?;
    let ffn_norm = st_f32(st, &[&p("post_attention_layernorm.weight")])?;
    match cfg.kind {
        ArchKind::Dense => Ok(LayerWeights {
            attn_norm,
            wq,
            wk,
            wv,
            wo,
            ffn_norm,
            ffn_gate: Some(st_weight(st, &[&p("mlp.gate_proj.weight")])?),
            ffn_up: Some(st_weight(st, &[&p("mlp.up_proj.weight")])?),
            ffn_down: Some(st_weight(st, &[&p("mlp.down_proj.weight")])?),
            router: None,
            experts_gate: vec![],
            experts_up: vec![],
            experts_down: vec![],
            shared_gate: None,
            shared_up: None,
            shared_down: None,
        }),
        ArchKind::Moe => {
            let router = st_weight(
                st,
                &[&p("mlp.gate.weight"), &p("block_sparse_moe.gate.weight")],
            )?;
            let mut experts_gate = Vec::new();
            let mut experts_up = Vec::new();
            let mut experts_down = Vec::new();
            for e in 0..cfg.n_expert {
                experts_gate.push(st_weight(
                    st,
                    &[
                        &p(&format!("mlp.experts.{e}.gate_proj.weight")),
                        &p(&format!("block_sparse_moe.experts.{e}.w1.weight")),
                    ],
                )?);
                experts_up.push(st_weight(
                    st,
                    &[
                        &p(&format!("mlp.experts.{e}.up_proj.weight")),
                        &p(&format!("block_sparse_moe.experts.{e}.w3.weight")),
                    ],
                )?);
                experts_down.push(st_weight(
                    st,
                    &[
                        &p(&format!("mlp.experts.{e}.down_proj.weight")),
                        &p(&format!("block_sparse_moe.experts.{e}.w2.weight")),
                    ],
                )?);
            }
            Ok(LayerWeights {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                ffn_norm,
                ffn_gate: None,
                ffn_up: None,
                ffn_down: None,
                router: Some(router),
                experts_gate,
                experts_up,
                experts_down,
                shared_gate: None,
                shared_up: None,
                shared_down: None,
            })
        }
    }
}
