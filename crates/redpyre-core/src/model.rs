use std::path::{Path, PathBuf};
use std::sync::Arc;

use redpyre_formats::{GgmlType, GgufFile, SafetensorsArchive, SafetensorsFile};
use redpyre_hal::ops::{AttentionGqa, MatvecKind, RopeParams, WeightHandle, MAX_ATTN_CTX};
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
            MatvecKind::Q5K => GgmlType::Q5K,
            MatvecKind::Q6K => GgmlType::Q6K,
            MatvecKind::Mxfp4 => GgmlType::Mxfp4,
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
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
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
    pub shared_gate_inp: Option<Weight>,
}

pub enum ModelSource {
    Gguf(GgufFile),
    Safetensors(SafetensorsFile),
    ShardedSafetensors(SafetensorsArchive),
}

pub struct LoadedModel {
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    pub embed: Weight,
    pub output_norm: Vec<f32>,
    pub lm_head: Weight,
    pub layers: Vec<LayerWeights>,
    pub path: PathBuf,
    pub nemochonk: Option<crate::nemochonk::NemoChonkWeights>,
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
        let index = dir.join("model.safetensors.index.json");
        if index.exists() {
            return Self::load_safetensors_archive(dir, SafetensorsArchive::open_dir(dir)?);
        }
        Err(error_map(format!(
            "no .gguf, model.safetensors, or model.safetensors.index.json in {}",
            dir.display()
        )))
    }

    pub fn load_gguf(path: &Path) -> Result<Self> {
        let g = GgufFile::open(path)?;
        if crate::config::is_nemochonk(g.architecture()) {
            return Self::load_nemochonk_gguf(path);
        }
        let mut config = ModelConfig::from_gguf(&g)?;
        let tokenizer = Tokenizer::from_gguf(&g)?;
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
        validate_loaded(&config, &embed, &lm_head, &layers)?;
        Ok(Self {
            config,
            tokenizer,
            embed,
            output_norm,
            lm_head,
            layers,
            path: path.to_path_buf(),
            nemochonk: None,
        })
    }

    fn load_nemochonk_gguf(path: &Path) -> Result<Self> {
        let (config, tokenizer, embed, output_norm, lm_head, weights) =
            crate::nemochonk::load_from_gguf(path)?;
        Ok(Self {
            config,
            tokenizer,
            embed,
            output_norm,
            lm_head,
            layers: Vec::new(),
            path: path.to_path_buf(),
            nemochonk: Some(weights),
        })
    }

    pub fn load_safetensors(path: &Path) -> Result<Self> {
        let dir = path.parent().unwrap_or(Path::new("."));
        let archive = SafetensorsArchive::open_file(path)?;
        Self::load_safetensors_archive(dir, archive).map(|mut m| {
            m.path = path.to_path_buf();
            m
        })
    }

    fn load_safetensors_archive(dir: &Path, st: SafetensorsArchive) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let cfg_json = if cfg_path.exists() {
            Some(std::fs::read_to_string(&cfg_path).map_err(|e| error_map(e.to_string()))?)
        } else {
            None
        };
        let mut config = if let Some(json) = cfg_json.as_deref() {
            ModelConfig::from_hf_json(json, 0)?
        } else {
            return Err(error_map(
                "safetensors load requires config.json with head counts; refusing n_head=1 fallback",
            ));
        };
        let mut tokenizer = Tokenizer::from_tokenizer_json(&dir.join("tokenizer.json"))?;
        if let Some(json) = cfg_json.as_deref() {
            tokenizer.ingest_hf_stop_ids(json);
        }
        let gen_path = dir.join("generation_config.json");
        if gen_path.exists() {
            let json = std::fs::read_to_string(&gen_path).map_err(|e| error_map(e.to_string()))?;
            tokenizer.ingest_hf_stop_ids(&json);
        }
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
        validate_loaded(&config, &embed, &lm_head, &layers)?;
        Ok(Self {
            config,
            tokenizer,
            embed,
            output_norm,
            lm_head,
            layers,
            path: dir.to_path_buf(),
            nemochonk: None,
        })
    }

    /// Release host copies of quantized weights after they have been uploaded.
    pub fn drop_host_weight_bytes(&mut self) {
        self.embed.bytes.clear();
        self.embed.bytes.shrink_to_fit();
        self.lm_head.bytes.clear();
        self.lm_head.bytes.shrink_to_fit();
        for layer in &mut self.layers {
            layer.wq.bytes.clear();
            layer.wk.bytes.clear();
            layer.wv.bytes.clear();
            layer.wo.bytes.clear();
            if let Some(w) = &mut layer.ffn_gate {
                w.bytes.clear();
            }
            if let Some(w) = &mut layer.ffn_up {
                w.bytes.clear();
            }
            if let Some(w) = &mut layer.ffn_down {
                w.bytes.clear();
            }
            if let Some(w) = &mut layer.router {
                w.bytes.clear();
            }
            for w in layer
                .experts_gate
                .iter_mut()
                .chain(layer.experts_up.iter_mut())
                .chain(layer.experts_down.iter_mut())
            {
                w.bytes.clear();
            }
            if let Some(w) = &mut layer.shared_gate {
                w.bytes.clear();
            }
            if let Some(w) = &mut layer.shared_up {
                w.bytes.clear();
            }
            if let Some(w) = &mut layer.shared_down {
                w.bytes.clear();
            }
            if let Some(w) = &mut layer.shared_gate_inp {
                w.bytes.clear();
            }
        }
        if let Some(nc) = &mut self.nemochonk {
            nc.drop_host_weight_bytes();
        }
    }

    fn nemochonk_active_bytes(&self) -> u64 {
        let Some(nc) = &self.nemochonk else {
            return self.weight_bytes();
        };
        let mut n = weight_nbytes(&self.embed) / self.config.n_vocab.max(1) as u64;
        n += weight_nbytes(&self.lm_head);
        n += (nc.hc_head_read.len() * 4) as u64;
        for l in &nc.layers {
            n += (l.attn_norm.len() * 4) as u64;
            if let Some(g) = &l.gdp {
                n += weight_nbytes(&g.wq)
                    + weight_nbytes(&g.wk)
                    + weight_nbytes(&g.wv)
                    + weight_nbytes(&g.wo)
                    + weight_nbytes(&g.wg)
                    + (g.conv.len() * 4) as u64
                    + weight_nbytes(&g.alpha)
                    + weight_nbytes(&g.beta);
            }
            if let Some(m) = &l.mqa {
                n += weight_nbytes(&m.wq)
                    + weight_nbytes(&m.wk)
                    + weight_nbytes(&m.wv)
                    + weight_nbytes(&m.wo)
                    + weight_nbytes(&m.idx_q_b)
                    + weight_nbytes(&m.idx_k)
                    + weight_nbytes(&m.idx_proj);
            }
            if let Some(d) = &l.dense {
                n += weight_nbytes(&d.up) + weight_nbytes(&d.down);
            }
            if let Some(m) = &l.moe {
                n += weight_nbytes(&m.gate_inp)
                    + weight_nbytes(&m.latent_down)
                    + weight_nbytes(&m.latent_up)
                    + weight_nbytes(&m.up_shexp)
                    + weight_nbytes(&m.down_shexp);
                let k = nc.cfg.n_expert_used.max(1) as u64;
                let experts = nc.cfg.n_expert.max(1) as u64;
                n += weight_nbytes(&m.up_exps) / experts * k;
                n += weight_nbytes(&m.down_exps) / experts * k;
            }
        }
        n
    }

    pub fn weight_bytes(&self) -> u64 {
        let mut n = self.embed.bytes.len() + self.lm_head.bytes.len();
        if let Some(nc) = &self.nemochonk {
            n += nc.hc_head_read.len() * 4;
            for l in &nc.layers {
                n += l.attn_norm.len() * 4;
                if let Some(g) = &l.gdp {
                    n += g.wq.bytes.len()
                        + g.wk.bytes.len()
                        + g.wv.bytes.len()
                        + g.wo.bytes.len()
                        + g.wg.bytes.len()
                        + g.conv.len() * 4
                        + g.alpha.bytes.len()
                        + g.beta.bytes.len();
                }
                if let Some(m) = &l.mqa {
                    n += m.wq.bytes.len()
                        + m.wk.bytes.len()
                        + m.wv.bytes.len()
                        + m.wo.bytes.len()
                        + m.idx_q_b.bytes.len()
                        + m.idx_k.bytes.len()
                        + m.idx_proj.bytes.len();
                }
                if let Some(m) = &l.moe {
                    n += m.gate_inp.bytes.len()
                        + m.latent_down.bytes.len()
                        + m.latent_up.bytes.len()
                        + m.up_exps.bytes.len()
                        + m.down_exps.bytes.len()
                        + m.up_shexp.bytes.len()
                        + m.down_shexp.bytes.len();
                }
                if let Some(d) = &l.dense {
                    n += d.up.bytes.len() + d.down.bytes.len();
                }
            }
        }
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
            ArchKind::NemoChonk => self.nemochonk_active_bytes(),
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

/// Backend weight that is released when the owning runtime drops.
pub(crate) struct BoundWeight {
    backend: Arc<dyn ComputeBackend>,
    handle: WeightHandle,
}

impl BoundWeight {
    pub(crate) fn bind(backend: &Arc<dyn ComputeBackend>, bytes: &[u8]) -> Result<Self> {
        Ok(Self {
            backend: backend.clone(),
            handle: backend.upload_weight(bytes)?,
        })
    }

    pub(crate) fn h(&self) -> WeightHandle {
        self.handle
    }
}

impl Drop for BoundWeight {
    fn drop(&mut self) {
        let _ = self.backend.release_weight(self.handle);
    }
}

struct BoundLayer {
    attn_norm: BoundWeight,
    wq: BoundWeight,
    wk: BoundWeight,
    wv: BoundWeight,
    wo: BoundWeight,
    q_norm: Option<BoundWeight>,
    k_norm: Option<BoundWeight>,
    ffn_norm: BoundWeight,
    ffn_gate: Option<BoundWeight>,
    ffn_up: Option<BoundWeight>,
    ffn_down: Option<BoundWeight>,
    router: Option<BoundWeight>,
    experts_gate: Vec<BoundWeight>,
    experts_up: Vec<BoundWeight>,
    experts_down: Vec<BoundWeight>,
    shared_gate: Option<BoundWeight>,
    shared_up: Option<BoundWeight>,
    shared_down: Option<BoundWeight>,
    shared_gate_inp: Option<BoundWeight>,
}

struct BoundModel {
    embed: BoundWeight,
    output_norm: BoundWeight,
    lm_head: BoundWeight,
    layers: Vec<BoundLayer>,
}

pub struct Runtime {
    pub model: LoadedModel,
    pub kv: KvCache,
    bound: BoundModel,
    pub backend: Arc<dyn ComputeBackend>,
    nemo_cache: Option<crate::nemochonk::NemoCache>,
    nemo_bound: Option<crate::nemochonk::NemoBound>,
    nemo_snap: Option<(crate::nemochonk::NemoRecurrentSnap, Vec<f32>)>,
    last_hidden: Vec<f32>,
}

impl Runtime {
    pub fn new(
        backend: Arc<dyn ComputeBackend>,
        model: LoadedModel,
        max_seq: usize,
    ) -> Result<Self> {
        if max_seq > MAX_ATTN_CTX {
            return Err(HalError::Shape(format!(
                "max_seq {max_seq} exceeds Phase 1 attention limit {MAX_ATTN_CTX}"
            )));
        }
        let bound = bind_model(&backend, &model)?;
        let mut model = model;
        let kv_layers = if model.config.kind == ArchKind::NemoChonk {
            0
        } else {
            model.config.n_layer
        };
        let kv = KvCache::new(
            backend.as_ref(),
            kv_layers,
            model.config.n_head_kv.max(1),
            model.config.head_dim.max(1),
            max_seq,
        )?;
        let (nemo_cache, nemo_bound) = if let Some(w) = &model.nemochonk {
            (
                Some(crate::nemochonk::NemoCache::new(
                    &w.cfg,
                    model.config.n_embd,
                    model.config.n_layer,
                    max_seq,
                )),
                Some(crate::nemochonk::bind_weights(
                    &backend,
                    w,
                    &model.output_norm,
                )?),
            )
        } else {
            (None, None)
        };
        model.drop_host_weight_bytes();
        Ok(Self {
            model,
            kv,
            bound,
            backend,
            nemo_cache,
            nemo_bound,
            nemo_snap: None,
            last_hidden: Vec::new(),
        })
    }

    pub fn last_hidden(&self) -> &[f32] {
        &self.last_hidden
    }

    /// NextN hidden for prompt / verification row `i` from the last batched pass.
    pub fn batch_hidden(&mut self, i: usize) -> Result<Vec<f32>> {
        let weights = self
            .model
            .nemochonk
            .as_ref()
            .ok_or_else(|| error_map("nemochonk weights missing"))?;
        let bound = self
            .nemo_bound
            .as_ref()
            .ok_or_else(|| error_map("nemochonk weights not bound"))?;
        let cache = self
            .nemo_cache
            .as_ref()
            .ok_or_else(|| error_map("nemochonk cache missing"))?;
        let hidden = crate::nemochonk::batch_hidden(
            self.backend.as_ref(),
            cache,
            bound,
            i,
            self.model.config.n_embd,
            weights.cfg.hc,
            weights.cfg.rms_eps,
        )?;
        crate::nemochonk::restore_last_batch_hidden(
            self.backend.as_ref(),
            cache,
            self.model.config.n_embd,
            weights.cfg.hc,
        )?;
        Ok(hidden)
    }

    /// Materialize every last-batch NextN hidden on device and restore the tail row.
    pub fn materialize_batch_hiddens(&mut self) -> Result<usize> {
        let weights = self
            .model
            .nemochonk
            .as_ref()
            .ok_or_else(|| error_map("nemochonk weights missing"))?;
        let bound = self
            .nemo_bound
            .as_ref()
            .ok_or_else(|| error_map("nemochonk weights not bound"))?;
        let cache = self
            .nemo_cache
            .as_ref()
            .ok_or_else(|| error_map("nemochonk cache missing"))?;
        let n = crate::nemochonk::materialize_batch_hiddens(
            self.backend.as_ref(),
            cache,
            bound,
            self.model.config.n_embd,
            weights.cfg.hc,
            weights.cfg.rms_eps,
        )?;
        crate::nemochonk::restore_last_batch_hidden(
            self.backend.as_ref(),
            cache,
            self.model.config.n_embd,
            weights.cfg.hc,
        )?;
        Ok(n)
    }

    pub fn batch_hidden_buffer(&self) -> Result<&dyn redpyre_hal::Buffer> {
        let cache = self
            .nemo_cache
            .as_ref()
            .ok_or_else(|| error_map("nemochonk cache missing"))?;
        crate::nemochonk::batch_hidden_buffer(cache)
    }

    pub fn seq_len(&self) -> usize {
        self.kv.len
    }

    pub fn embed_handle(&self) -> redpyre_hal::ops::WeightHandle {
        self.bound.embed.h()
    }

    pub fn lm_head_handle(&self) -> redpyre_hal::ops::WeightHandle {
        self.bound.lm_head.h()
    }

    fn capture_hidden(&mut self) -> Result<()> {
        if let Some(cache) = &self.nemo_cache {
            self.last_hidden = crate::nemochonk::last_hidden(cache, self.model.config.n_embd)?;
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.kv.reset();
        if let Some(c) = &mut self.nemo_cache {
            c.reset()?;
        }
        self.nemo_snap = None;
        self.last_hidden.clear();
        Ok(())
    }

    /// Snapshot recurrent GDP / stream state for MTP rollback. Sparse MQA KV is
    /// append-only and is rewound by restoring the cached length.
    pub fn snapshot_state(&mut self) -> Result<()> {
        if let Some(c) = &mut self.nemo_cache {
            c.pull_recurrent()?;
            self.nemo_snap = Some((c.snapshot_recurrent(), self.last_hidden.clone()));
        }
        Ok(())
    }

    /// Record GPU recurrent checkpoints for the upcoming `1+K` verification batch.
    pub fn begin_verify_checkpoints(&mut self, slots: usize) -> Result<()> {
        if let Some(c) = &mut self.nemo_cache {
            let weights = self
                .model
                .nemochonk
                .as_ref()
                .ok_or_else(|| error_map("nemochonk weights missing"))?;
            c.ensure_device_for_ckpt(
                self.backend.as_ref(),
                weights,
                self.model.config.n_embd,
                self.model.config.n_vocab,
            )?;
            c.begin_verify_checkpoints(self.backend.as_ref(), slots)?;
        }
        Ok(())
    }

    /// Commit the verification prefix of length `1 + accepted` without trunk replay.
    pub fn commit_verify_prefix(&mut self, accepted: usize, hidden: Vec<f32>) -> Result<()> {
        if let Some(c) = &mut self.nemo_cache {
            let hc = self
                .model
                .nemochonk
                .as_ref()
                .map(|w| w.cfg.hc)
                .unwrap_or(3);
            c.restore_verify_checkpoint(
                self.backend.as_ref(),
                accepted,
                self.model.config.n_embd,
                hc,
            )?;
            self.kv.len = c.len;
        }
        self.last_hidden = hidden;
        Ok(())
    }

    /// Restore the last [`snapshot_state`] (speculative decode reject path).
    pub fn rollback_state(&mut self) -> Result<()> {
        let (snap, hidden) = self
            .nemo_snap
            .as_ref()
            .ok_or_else(|| error_map("no NemoChonk state snapshot to restore"))?;
        if let Some(c) = &mut self.nemo_cache {
            c.restore_recurrent(snap);
            c.push_recurrent()?;
            self.kv.len = c.len;
        }
        self.last_hidden = hidden.clone();
        Ok(())
    }

    /// Forward one token at position `self.kv.len`, returning logits.
    pub fn forward_token(&mut self, token: u32) -> Result<Vec<f32>> {
        self.forward_token_ex(token, true)
    }

    /// Prefill a prompt as one device sequence. GDP state stays recurrent, so
    /// tokens are still ordered, but logits are read only after the last token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if self.model.config.kind == ArchKind::NemoChonk {
            let weights = self
                .model
                .nemochonk
                .as_ref()
                .ok_or_else(|| error_map("nemochonk weights missing"))?;
            let bound = self
                .nemo_bound
                .as_ref()
                .ok_or_else(|| error_map("nemochonk weights not bound"))?;
            let cache = self
                .nemo_cache
                .as_mut()
                .ok_or_else(|| error_map("nemochonk cache missing"))?;
            let logits = crate::nemochonk::prefill(
                self.backend.as_ref(),
                &self.model.embed,
                self.bound.embed.h(),
                &self.model.lm_head,
                self.bound.lm_head.h(),
                weights,
                bound,
                cache,
                tokens,
                self.model.config.n_embd,
                self.model.config.n_vocab,
            )?;
            self.kv.len = cache.len;
            self.capture_hidden()?;
            return Ok(logits);
        }
        let mut logits = Vec::new();
        for &tok in tokens {
            logits = self.forward_token(tok)?;
        }
        Ok(logits)
    }

    /// Batched NemoChonk forward returning per-token logits and NextN hidden.
    pub fn forward_tokens_trace(&mut self, tokens: &[u32]) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        self.forward_tokens_trace_ex(tokens, true)
    }

    /// Batched forward that keeps every NextN hidden but downloads logits only
    /// for the last token.
    pub fn forward_tokens_hiddens(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let trace = self.forward_tokens_trace_ex(tokens, false)?;
        let last = trace.last().map(|t| t.0.clone()).unwrap_or_default();
        let hiddens = trace.into_iter().map(|t| t.1).collect();
        Ok((last, hiddens))
    }

    fn forward_tokens_trace_ex(
        &mut self,
        tokens: &[u32],
        all_logits: bool,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        if self.model.config.kind == ArchKind::NemoChonk {
            let weights = self
                .model
                .nemochonk
                .as_ref()
                .ok_or_else(|| error_map("nemochonk weights missing"))?;
            let bound = self
                .nemo_bound
                .as_ref()
                .ok_or_else(|| error_map("nemochonk weights not bound"))?;
            let cache = self
                .nemo_cache
                .as_mut()
                .ok_or_else(|| error_map("nemochonk cache missing"))?;
            let trace = crate::nemochonk::forward_tokens_trace(
                self.backend.as_ref(),
                &self.model.embed,
                self.bound.embed.h(),
                &self.model.lm_head,
                self.bound.lm_head.h(),
                weights,
                bound,
                cache,
                tokens,
                self.model.config.n_embd,
                self.model.config.n_vocab,
                all_logits,
            )?;
            self.kv.len = cache.len;
            if let Some((_, h)) = trace.last() {
                self.last_hidden = h.clone();
            }
            return Ok(trace);
        }
        let mut out = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let logits = self.forward_token(tok)?;
            out.push((logits, self.last_hidden.clone()));
        }
        Ok(out)
    }

    pub fn forward_token_ex(&mut self, token: u32, read_logits: bool) -> Result<Vec<f32>> {
        if self.model.config.kind == ArchKind::NemoChonk {
            let weights = self
                .model
                .nemochonk
                .as_ref()
                .ok_or_else(|| error_map("nemochonk weights missing"))?;
            let bound = self
                .nemo_bound
                .as_ref()
                .ok_or_else(|| error_map("nemochonk weights not bound"))?;
            let cache = self
                .nemo_cache
                .as_mut()
                .ok_or_else(|| error_map("nemochonk cache missing"))?;
            let logits = crate::nemochonk::forward_token_ex(
                self.backend.as_ref(),
                &self.model.embed,
                self.bound.embed.h(),
                &self.model.output_norm,
                &self.model.lm_head,
                self.bound.lm_head.h(),
                weights,
                bound,
                cache,
                token,
                self.model.config.n_embd,
                self.model.config.n_vocab,
                read_logits,
            )?;
            self.kv.len = cache.len;
            if read_logits {
                self.capture_hidden()?;
            }
            return Ok(logits);
        }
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
            self.bound.embed.h(),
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
            let bw = &self.bound.layers[li];
            be.rmsnorm(
                x.as_ref(),
                bw.attn_norm.h(),
                xb.as_ref(),
                1,
                dim,
                cfg.rms_eps,
            )?;
            matvec_buf(be, &layer.wq, bw.wq.h(), xb.as_ref(), q.as_ref())?;
            matvec_buf(be, &layer.wk, bw.wk.h(), xb.as_ref(), k.as_ref())?;
            matvec_buf(be, &layer.wv, bw.wv.h(), xb.as_ref(), v.as_ref())?;
            add_bias(q.as_ref(), layer.bq.as_deref())?;
            add_bias(k.as_ref(), layer.bk.as_deref())?;
            add_bias(v.as_ref(), layer.bv.as_deref())?;
            if cfg.qk_norm {
                let qn = bw
                    .q_norm
                    .as_ref()
                    .ok_or_else(|| error_map("missing Qwen3 q_norm handle"))?;
                let kn = bw
                    .k_norm
                    .as_ref()
                    .ok_or_else(|| error_map("missing Qwen3 k_norm handle"))?;
                be.rmsnorm(
                    q.as_ref(),
                    qn.h(),
                    q.as_ref(),
                    cfg.n_head,
                    cfg.head_dim,
                    cfg.rms_eps,
                )?;
                be.rmsnorm(
                    k.as_ref(),
                    kn.h(),
                    k.as_ref(),
                    cfg.n_head_kv,
                    cfg.head_dim,
                    cfg.rms_eps,
                )?;
            }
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
                    kind: cfg.rope_kind,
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
            matvec_buf(be, &layer.wo, bw.wo.h(), attn.as_ref(), proj.as_ref())?;
            be.add(x.as_ref(), proj.as_ref(), x.as_ref(), dim)?;

            be.rmsnorm(
                x.as_ref(),
                bw.ffn_norm.h(),
                xb.as_ref(),
                1,
                dim,
                cfg.rms_eps,
            )?;
            match cfg.kind {
                ArchKind::Dense => {
                    dense_ffn(be, layer, bw, xb.as_ref(), proj.as_ref(), dim, cfg.n_ff)?;
                }
                ArchKind::Moe => {
                    moe_ffn(be, layer, bw, xb.as_ref(), proj.as_ref(), &cfg)?;
                }
                ArchKind::NemoChonk => {
                    return Err(error_map("NemoChonk uses the hybrid forward path"));
                }
            }
            be.add(x.as_ref(), proj.as_ref(), x.as_ref(), dim)?;
        }

        be.rmsnorm(
            x.as_ref(),
            self.bound.output_norm.h(),
            xb.as_ref(),
            1,
            dim,
            cfg.rms_eps,
        )?;
        let logits_n = self.model.lm_head.rows.max(cfg.n_vocab);
        let logits = be.alloc_f32(logits_n)?;
        matvec_buf(
            be,
            &self.model.lm_head,
            self.bound.lm_head.h(),
            xb.as_ref(),
            logits.as_ref(),
        )?;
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
    handle: WeightHandle,
    x: &dyn redpyre_hal::Buffer,
    y: &dyn redpyre_hal::Buffer,
) -> Result<()> {
    be.matvec(w.kind, handle, x, y, w.rows, w.cols)
}

fn add_bias(buf: &dyn redpyre_hal::Buffer, bias: Option<&[f32]>) -> Result<()> {
    let Some(bias) = bias else {
        return Ok(());
    };
    let mut v = buf.as_f32_slice()?;
    if v.len() < bias.len() {
        return Err(HalError::Shape("bias length exceeds activation".into()));
    }
    for (x, b) in v.iter_mut().zip(bias.iter()) {
        *x += *b;
    }
    buf.write_f32(&v)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bind_weight(be: &Arc<dyn ComputeBackend>, w: &Weight) -> Result<BoundWeight> {
    BoundWeight::bind(be, &w.bytes)
}

fn weight_nbytes(w: &Weight) -> u64 {
    if !w.bytes.is_empty() {
        return w.bytes.len() as u64;
    }
    let dtype = match w.kind {
        MatvecKind::F32 => GgmlType::F32,
        MatvecKind::F16 => GgmlType::F16,
        MatvecKind::Bf16 => GgmlType::Bf16,
        MatvecKind::Q8_0 => GgmlType::Q8_0,
        MatvecKind::Q4K => GgmlType::Q4K,
        MatvecKind::Q5K => GgmlType::Q5K,
        MatvecKind::Q6K => GgmlType::Q6K,
        MatvecKind::Mxfp4 => GgmlType::Mxfp4,
    };
    dtype.nbytes(w.rows * w.cols).unwrap_or(0) as u64
}

fn bind_model(be: &Arc<dyn ComputeBackend>, model: &LoadedModel) -> Result<BoundModel> {
    let mut layers = Vec::with_capacity(model.layers.len());
    for layer in &model.layers {
        layers.push(BoundLayer {
            attn_norm: BoundWeight::bind(be, &f32_bytes(&layer.attn_norm))?,
            wq: bind_weight(be, &layer.wq)?,
            wk: bind_weight(be, &layer.wk)?,
            wv: bind_weight(be, &layer.wv)?,
            wo: bind_weight(be, &layer.wo)?,
            q_norm: layer
                .q_norm
                .as_ref()
                .map(|w| BoundWeight::bind(be, &f32_bytes(w)))
                .transpose()?,
            k_norm: layer
                .k_norm
                .as_ref()
                .map(|w| BoundWeight::bind(be, &f32_bytes(w)))
                .transpose()?,
            ffn_norm: BoundWeight::bind(be, &f32_bytes(&layer.ffn_norm))?,
            ffn_gate: layer
                .ffn_gate
                .as_ref()
                .map(|w| bind_weight(be, w))
                .transpose()?,
            ffn_up: layer
                .ffn_up
                .as_ref()
                .map(|w| bind_weight(be, w))
                .transpose()?,
            ffn_down: layer
                .ffn_down
                .as_ref()
                .map(|w| bind_weight(be, w))
                .transpose()?,
            router: layer
                .router
                .as_ref()
                .map(|w| bind_weight(be, w))
                .transpose()?,
            experts_gate: layer
                .experts_gate
                .iter()
                .map(|w| bind_weight(be, w))
                .collect::<Result<Vec<_>>>()?,
            experts_up: layer
                .experts_up
                .iter()
                .map(|w| bind_weight(be, w))
                .collect::<Result<Vec<_>>>()?,
            experts_down: layer
                .experts_down
                .iter()
                .map(|w| bind_weight(be, w))
                .collect::<Result<Vec<_>>>()?,
            shared_gate: layer
                .shared_gate
                .as_ref()
                .map(|w| bind_weight(be, w))
                .transpose()?,
            shared_up: layer
                .shared_up
                .as_ref()
                .map(|w| bind_weight(be, w))
                .transpose()?,
            shared_down: layer
                .shared_down
                .as_ref()
                .map(|w| bind_weight(be, w))
                .transpose()?,
            shared_gate_inp: layer
                .shared_gate_inp
                .as_ref()
                .map(|w| bind_weight(be, w))
                .transpose()?,
        });
    }
    Ok(BoundModel {
        embed: bind_weight(be, &model.embed)?,
        output_norm: BoundWeight::bind(be, &f32_bytes(&model.output_norm))?,
        lm_head: bind_weight(be, &model.lm_head)?,
        layers,
    })
}

fn dense_ffn(
    be: &dyn ComputeBackend,
    layer: &LayerWeights,
    bw: &BoundLayer,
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
    let gate_h = bw
        .ffn_gate
        .as_ref()
        .ok_or_else(|| error_map("missing ffn_gate handle"))?
        .h();
    let up_h = bw
        .ffn_up
        .as_ref()
        .ok_or_else(|| error_map("missing ffn_up handle"))?
        .h();
    let down_h = bw
        .ffn_down
        .as_ref()
        .ok_or_else(|| error_map("missing ffn_down handle"))?
        .h();
    let gate = be.alloc_f32(n_ff)?;
    let up = be.alloc_f32(n_ff)?;
    let hid = be.alloc_f32(n_ff)?;
    matvec_buf(be, gate_w, gate_h, x, gate.as_ref())?;
    matvec_buf(be, up_w, up_h, x, up.as_ref())?;
    be.swiglu(gate.as_ref(), up.as_ref(), hid.as_ref(), n_ff)?;
    let _ = dim;
    matvec_buf(be, down_w, down_h, hid.as_ref(), out)
}

fn moe_ffn(
    be: &dyn ComputeBackend,
    layer: &LayerWeights,
    bw: &BoundLayer,
    x: &dyn redpyre_hal::Buffer,
    out: &dyn redpyre_hal::Buffer,
    cfg: &ModelConfig,
) -> Result<()> {
    let router = layer
        .router
        .as_ref()
        .ok_or_else(|| error_map("missing MoE router"))?;
    let router_h = bw
        .router
        .as_ref()
        .ok_or_else(|| error_map("missing MoE router handle"))?
        .h();
    let n_expert = cfg.n_expert.max(layer.experts_gate.len());
    let logits_b = be.alloc_f32(n_expert)?;
    matvec_buf(be, router, router_h, x, logits_b.as_ref())?;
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
            ExpertRef {
                gate_w: &layer.experts_gate[e],
                gate_h: bw.experts_gate[e].h(),
                up_w: &layer.experts_up[e],
                up_h: bw.experts_up[e].h(),
                down_w: &layer.experts_down[e],
                down_h: bw.experts_down[e].h(),
            },
            x,
            tmp.as_ref(),
            cfg.n_ff,
        )?;
        be.axpy(acc.as_ref(), tmp.as_ref(), weights[slot], cfg.n_embd)?;
    }
    if let (Some(g), Some(u), Some(d), Some(gh), Some(uh), Some(dh)) = (
        &layer.shared_gate,
        &layer.shared_up,
        &layer.shared_down,
        bw.shared_gate.as_ref().map(BoundWeight::h),
        bw.shared_up.as_ref().map(BoundWeight::h),
        bw.shared_down.as_ref().map(BoundWeight::h),
    ) {
        expert_ffn(
            be,
            ExpertRef {
                gate_w: g,
                gate_h: gh,
                up_w: u,
                up_h: uh,
                down_w: d,
                down_h: dh,
            },
            x,
            tmp.as_ref(),
            cfg.n_ff_shared.max(cfg.n_ff),
        )?;
        let mut gate = 1.0f32;
        if let (Some(gw), Some(ghnd)) = (&layer.shared_gate_inp, bw.shared_gate_inp.as_ref()) {
            let gb = be.alloc_f32(gw.rows.max(1))?;
            matvec_buf(be, gw, ghnd.h(), x, gb.as_ref())?;
            let logit = gb.as_f32_slice()?[0];
            gate = 1.0 / (1.0 + (-logit).exp());
        }
        be.axpy(acc.as_ref(), tmp.as_ref(), gate, cfg.n_embd)?;
    }
    be.copy(acc.as_ref(), out, cfg.n_embd)
}

struct ExpertRef<'a> {
    gate_w: &'a Weight,
    gate_h: WeightHandle,
    up_w: &'a Weight,
    up_h: WeightHandle,
    down_w: &'a Weight,
    down_h: WeightHandle,
}

fn expert_ffn(
    be: &dyn ComputeBackend,
    expert: ExpertRef<'_>,
    x: &dyn redpyre_hal::Buffer,
    out: &dyn redpyre_hal::Buffer,
    n_ff: usize,
) -> Result<()> {
    let ExpertRef {
        gate_w,
        gate_h,
        up_w,
        up_h,
        down_w,
        down_h,
    } = expert;
    let gate = be.alloc_f32(n_ff)?;
    let up = be.alloc_f32(n_ff)?;
    let hid = be.alloc_f32(n_ff)?;
    matvec_buf(be, gate_w, gate_h, x, gate.as_ref())?;
    matvec_buf(be, up_w, up_h, x, up.as_ref())?;
    be.swiglu(gate.as_ref(), up.as_ref(), hid.as_ref(), n_ff)?;
    matvec_buf(be, down_w, down_h, hid.as_ref(), out)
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

fn gguf_f32_opt(g: &GgufFile, name: &str) -> Result<Option<Vec<f32>>> {
    if g.tensor(name).is_some() {
        Ok(Some(gguf_f32(g, &[name])?))
    } else {
        Ok(None)
    }
}

fn validate_loaded(
    cfg: &ModelConfig,
    embed: &Weight,
    lm_head: &Weight,
    layers: &[LayerWeights],
) -> Result<()> {
    cfg.validate()?;
    let q_out = cfg.n_head * cfg.head_dim;
    let kv_out = cfg.n_head_kv * cfg.head_dim;
    if embed.cols != cfg.n_embd && embed.rows != cfg.n_embd {
        return Err(error_map("embedding shape does not match n_embd"));
    }
    if lm_head.cols != cfg.n_embd && lm_head.rows != cfg.n_vocab {
        return Err(error_map("lm_head shape does not match config"));
    }
    for (i, layer) in layers.iter().enumerate() {
        if layer.wq.rows != q_out || layer.wq.cols != cfg.n_embd {
            return Err(error_map(format!(
                "layer {i} attn_q shape {}x{} != {q_out}x{}",
                layer.wq.rows, layer.wq.cols, cfg.n_embd
            )));
        }
        if layer.wk.rows != kv_out || layer.wv.rows != kv_out {
            return Err(error_map(format!(
                "layer {i} K/V rows must equal n_head_kv * head_dim ({kv_out})"
            )));
        }
        if cfg.qk_norm {
            match (&layer.q_norm, &layer.k_norm) {
                (Some(qn), Some(kn)) => {
                    if qn.len() != cfg.head_dim || kn.len() != cfg.head_dim {
                        return Err(error_map(format!(
                            "layer {i} Q/K RMSNorm length q={} k={} != head_dim {}",
                            qn.len(),
                            kn.len(),
                            cfg.head_dim
                        )));
                    }
                }
                _ => {
                    return Err(error_map(format!(
                        "Qwen3 layer {i} is missing attn_q_norm.weight / attn_k_norm.weight"
                    )));
                }
            }
        }
        if cfg.kind == ArchKind::Moe
            && (layer.experts_gate.len() != cfg.n_expert
                || layer.experts_up.len() != cfg.n_expert
                || layer.experts_down.len() != cfg.n_expert)
        {
            return Err(error_map(format!("layer {i} expert count mismatch")));
        }
    }
    Ok(())
}

fn load_gguf_layer(g: &GgufFile, i: usize, cfg: &ModelConfig) -> Result<LayerWeights> {
    let p = |s: &str| format!("blk.{i}.{s}");
    let attn_norm = gguf_f32(g, &[&p("attn_norm.weight")])?;
    let wq = gguf_weight(g, &[&p("attn_q.weight")])?;
    let wk = gguf_weight(g, &[&p("attn_k.weight")])?;
    let wv = gguf_weight(g, &[&p("attn_v.weight")])?;
    let wo = gguf_weight(g, &[&p("attn_output.weight")])?;
    let bq = gguf_f32_opt(g, &p("attn_q.bias"))?;
    let bk = gguf_f32_opt(g, &p("attn_k.bias"))?;
    let bv = gguf_f32_opt(g, &p("attn_v.bias"))?;
    let q_norm = load_qk_norm_gguf(g, i, cfg, true)?;
    let k_norm = load_qk_norm_gguf(g, i, cfg, false)?;
    let ffn_norm = gguf_f32(g, &[&p("ffn_norm.weight")])?;
    match cfg.kind {
        ArchKind::NemoChonk => Err(error_map(
            "NemoChonk layers are loaded by the hybrid loader",
        )),
        ArchKind::Dense => Ok(LayerWeights {
            attn_norm,
            wq,
            wk,
            wv,
            wo,
            bq,
            bk,
            bv,
            q_norm,
            k_norm,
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
            shared_gate_inp: None,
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
                bq,
                bk,
                bv,
                q_norm,
                k_norm,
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
                shared_gate_inp: g
                    .tensor(&p("ffn_gate_inp_shexp.weight"))
                    .map(|_| gguf_weight(g, &[&p("ffn_gate_inp_shexp.weight")]))
                    .transpose()?,
            })
        }
    }
}

fn split_experts(packed: &Weight, n_expert: usize, out: &mut Vec<Weight>) -> Result<()> {
    if n_expert == 0 {
        return Err(error_map("n_expert is 0"));
    }
    if !packed.bytes.len().is_multiple_of(n_expert) || !packed.rows.is_multiple_of(n_expert) {
        return Err(error_map(format!(
            "packed expert tensor rows {} / bytes {} not divisible by n_expert {n_expert}",
            packed.rows,
            packed.bytes.len()
        )));
    }
    let bytes_per = packed.bytes.len() / n_expert;
    // Packed expert tensors are typically [cols, rows, n_expert] so rows_total = rows * n_expert
    let rows = packed.rows / n_expert;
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

fn load_qk_norm_gguf(
    g: &GgufFile,
    i: usize,
    cfg: &ModelConfig,
    q: bool,
) -> Result<Option<Vec<f32>>> {
    let name = if q {
        format!("blk.{i}.attn_q_norm.weight")
    } else {
        format!("blk.{i}.attn_k_norm.weight")
    };
    if !cfg.qk_norm {
        return gguf_f32_opt(g, &name);
    }
    let w = gguf_f32(g, &[&name]).map_err(|_| {
        error_map(format!(
            "Qwen3 model is missing {name} (expected length {})",
            cfg.head_dim
        ))
    })?;
    if w.len() != cfg.head_dim {
        return Err(error_map(format!(
            "{name} length {} != head_dim {}",
            w.len(),
            cfg.head_dim
        )));
    }
    Ok(Some(w))
}

fn st_weight(st: &SafetensorsArchive, names: &[&str]) -> Result<Weight> {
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

fn st_f32(st: &SafetensorsArchive, names: &[&str]) -> Result<Vec<f32>> {
    st_weight(st, names)?.f32_vec()
}

fn st_f32_opt(st: &SafetensorsArchive, name: &str) -> Result<Option<Vec<f32>>> {
    if st.tensor(name).is_some() {
        Ok(Some(st_f32(st, &[name])?))
    } else {
        Ok(None)
    }
}

fn load_qk_norm_st(
    st: &SafetensorsArchive,
    i: usize,
    cfg: &ModelConfig,
    q: bool,
) -> Result<Option<Vec<f32>>> {
    let name = if q {
        format!("model.layers.{i}.self_attn.q_norm.weight")
    } else {
        format!("model.layers.{i}.self_attn.k_norm.weight")
    };
    if !cfg.qk_norm {
        return st_f32_opt(st, &name);
    }
    let w = st_f32(st, &[&name]).map_err(|_| {
        error_map(format!(
            "Qwen3 model is missing {name} (expected length {})",
            cfg.head_dim
        ))
    })?;
    if w.len() != cfg.head_dim {
        return Err(error_map(format!(
            "{name} length {} != head_dim {}",
            w.len(),
            cfg.head_dim
        )));
    }
    Ok(Some(w))
}

fn load_st_layer(st: &SafetensorsArchive, i: usize, cfg: &ModelConfig) -> Result<LayerWeights> {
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
    let bq = st_f32_opt(st, &p("self_attn.q_proj.bias"))?;
    let bk = st_f32_opt(st, &p("self_attn.k_proj.bias"))?;
    let bv = st_f32_opt(st, &p("self_attn.v_proj.bias"))?;
    let q_norm = load_qk_norm_st(st, i, cfg, true)?;
    let k_norm = load_qk_norm_st(st, i, cfg, false)?;
    let ffn_norm = st_f32(st, &[&p("post_attention_layernorm.weight")])?;
    match cfg.kind {
        ArchKind::NemoChonk => Err(error_map(
            "NemoChonk Safetensors loading is not implemented",
        )),
        ArchKind::Dense => Ok(LayerWeights {
            attn_norm,
            wq,
            wk,
            wv,
            wo,
            bq,
            bk,
            bv,
            q_norm,
            k_norm,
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
            shared_gate_inp: None,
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
                bq,
                bk,
                bv,
                q_norm,
                k_norm,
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
                shared_gate_inp: None,
            })
        }
    }
}
