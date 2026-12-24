use crate::error::Result;
use redpyre_formats::GgmlType;

/// Logical device (CPU socket or Vulkan physical device).
pub trait Device: Send + Sync {
    fn name(&self) -> &str;
    fn backend_name(&self) -> &str;
}

/// Opaque device buffer holding f32 activations unless noted.
pub trait Buffer: Send + Sync {
    fn len_bytes(&self) -> usize;
    fn as_f32_slice(&self) -> Result<Vec<f32>>;
    fn write_f32(&self, data: &[f32]) -> Result<()>;
    /// Backend-private identity used to recover device handles.
    fn cookie(&self) -> usize;
}

/// Lightweight tensor descriptor used by the runtime.
#[derive(Debug, Clone)]
pub struct TensorDesc {
    pub shape: Vec<usize>,
    pub dtype: GgmlType,
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub desc: TensorDesc,
}

#[derive(Debug, Clone)]
pub struct BackendInfo {
    pub backend: String,
    pub device_name: String,
    pub vendor: String,
    pub driver: String,
    pub wave_size: u32,
    pub unified_memory: bool,
    pub device_local_host_visible: bool,
    pub cooperative_matrix: bool,
    pub notes: Vec<String>,
}

/// Soft upper bound used only as a default when a backend does not advertise a
/// tighter device limit. Attention itself is no longer capped at 2048 tokens;
/// kernels use online softmax / tiled scans so context can grow with memory.
pub const MAX_ATTN_CTX: usize = 1_048_576;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeKind {
    /// Adjacent pairs `(x0, x1), (x2, x3), ...` — llama.cpp NORM / Llama.
    Interleaved,
    /// Half-head pairs `i` with `i + head_dim/2` — GPT-NeoX / Qwen2.
    Neox,
}

#[derive(Debug, Clone, Copy)]
pub struct RopeParams {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub pos: usize,
    pub theta: f32,
    pub n_tokens: usize,
    pub kind: RopeKind,
}

/// Backend-owned weight identity assigned at upload. Never a host pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightHandle(pub u64);

#[derive(Debug, Clone, Copy)]
pub struct AttentionGqa {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    pub n_tokens: usize,
    pub pos0: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct KvLayout {
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub pos: usize,
    pub n_tokens: usize,
    pub max_seq: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatvecKind {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Mxfp4,
}

impl From<GgmlType> for MatvecKind {
    fn from(t: GgmlType) -> Self {
        match t {
            GgmlType::F32 => Self::F32,
            GgmlType::F16 => Self::F16,
            GgmlType::Bf16 => Self::Bf16,
            GgmlType::Q8_0 => Self::Q8_0,
            GgmlType::Q4K => Self::Q4K,
            GgmlType::Q5K => Self::Q5K,
            GgmlType::Q6K => Self::Q6K,
            GgmlType::Mxfp4 => Self::Mxfp4,
            GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_1
            | GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q8K => Self::F32,
        }
    }
}

fn write_prefix(buf: &dyn Buffer, data: &[f32]) -> Result<()> {
    let mut full = buf.as_f32_slice()?;
    if data.len() > full.len() {
        return Err(crate::error::HalError::Shape(format!(
            "prefix write {} exceeds buffer {}",
            data.len(),
            full.len()
        )));
    }
    full[..data.len()].copy_from_slice(data);
    buf.write_f32(&full)
}

/// ~18-op compute backend. Phase 4 HIP implements the same trait.
pub trait ComputeBackend: Send + Sync {
    fn info(&self) -> BackendInfo;

    fn alloc_f32(&self, n: usize) -> Result<Box<dyn Buffer>>;

    /// Copy weight bytes into backend-owned storage and return a stable handle.
    fn upload_weight(&self, bytes: &[u8]) -> Result<WeightHandle>;

    fn release_weight(&self, handle: WeightHandle) -> Result<()>;

    fn weight_bytes(&self, handle: WeightHandle) -> Result<Vec<u8>>;

    fn live_allocations(&self) -> usize {
        0
    }

    fn max_attention_context(&self) -> usize {
        MAX_ATTN_CTX
    }

    fn rmsnorm(
        &self,
        x: &dyn Buffer,
        weight: WeightHandle,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()>;

    fn rope(&self, q: &dyn Buffer, k: &dyn Buffer, params: RopeParams) -> Result<()>;

    fn swiglu(&self, gate: &dyn Buffer, up: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()>;

    fn softmax(&self, x: &dyn Buffer, rows: usize, cols: usize) -> Result<()>;

    fn attention_gqa(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        out: &dyn Buffer,
        params: AttentionGqa,
    ) -> Result<()>;

    fn matvec(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<()>;

    /// Matrix-vector product against a packed expert (or other) slice.
    /// `byte_offset` is the start of the `rows × cols` matrix inside `weights`.
    #[allow(clippy::too_many_arguments)]
    fn matvec_at(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        byte_offset: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        if byte_offset != 0 {
            return Err(crate::error::HalError::Message(
                "matvec_at is not implemented for this backend".into(),
            ));
        }
        self.matvec(kind, weights, x, y, rows, cols)
    }

    /// `C[n_tokens, rows] = X[n_tokens, cols] × W[rows, cols]^T`.
    /// Backends may use cooperative-matrix GEMM; the default loops matvec.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        x: &dyn Buffer,
        y: &dyn Buffer,
        n_tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        self.gemm_at(kind, weights, 0, x, y, n_tokens, rows, cols)
    }

    /// Batched matmul against a packed slice. Default loops `matvec_at`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_at(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        byte_offset: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        n_tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        if n_tokens == 1 {
            return self.matvec_at(kind, weights, byte_offset, x, y, rows, cols);
        }
        let xv = x.as_f32_slice()?;
        let mut out = vec![0.0f32; n_tokens * rows];
        for t in 0..n_tokens {
            let xt = &xv[t * cols..(t + 1) * cols];
            let xb = self.alloc_f32(cols)?;
            xb.write_f32(xt)?;
            let yb = self.alloc_f32(rows)?;
            self.matvec_at(
                kind,
                weights,
                byte_offset,
                xb.as_ref(),
                yb.as_ref(),
                rows,
                cols,
            )?;
            let yt = yb.as_f32_slice()?;
            out[t * rows..(t + 1) * rows].copy_from_slice(&yt);
        }
        write_prefix(y, &out)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_dispatch(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        byte_offset: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        count: Option<&dyn Buffer>,
        n_tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let _ = count;
        self.gemm_at(kind, weights, byte_offset, x, y, n_tokens, rows, cols)
    }

    /// Like `gemm_at`, but the shader reads the live token count from `count[0]`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_at_count(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        byte_offset: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        count: &dyn Buffer,
        n_tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let _ = count;
        self.gemm_at(kind, weights, byte_offset, x, y, n_tokens, rows, cols)
    }

    fn add(&self, a: &dyn Buffer, b: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()>;

    fn mul(&self, a: &dyn Buffer, b: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()>;

    fn copy(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize) -> Result<()>;

    fn embed(
        &self,
        kind: MatvecKind,
        table: WeightHandle,
        token: u32,
        out: &dyn Buffer,
        dim: usize,
        vocab: usize,
    ) -> Result<()>;

    fn silu(&self, x: &dyn Buffer, n: usize) -> Result<()>;

    fn scale(&self, x: &dyn Buffer, s: f32, n: usize) -> Result<()>;

    fn write_kv(
        &self,
        k_src: &dyn Buffer,
        v_src: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        layout: KvLayout,
    ) -> Result<()>;

    fn axpy(&self, y: &dyn Buffer, x: &dyn Buffer, alpha: f32, n: usize) -> Result<()>;

    fn sync(&self) -> Result<()>;

    /// RMSNorm with the weight stored in a device buffer rather than a weight handle.
    fn rmsnorm_buf(
        &self,
        x: &dyn Buffer,
        weight: &dyn Buffer,
        y: &dyn Buffer,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let _ = (x, weight, y, cols, eps);
        Err(crate::error::HalError::Message(
            "rmsnorm_buf is not implemented for this backend".into(),
        ))
    }

    fn layernorm(
        &self,
        x: &dyn Buffer,
        weight: &dyn Buffer,
        bias: &dyn Buffer,
        y: &dyn Buffer,
        n: usize,
        eps: f32,
    ) -> Result<()> {
        let _ = (x, weight, bias, y, n, eps);
        Err(crate::error::HalError::Message(
            "layernorm is not implemented for this backend".into(),
        ))
    }

    fn l2norm_heads(&self, x: &dyn Buffer, heads: usize, dim: usize, eps: f32) -> Result<()> {
        let _ = (x, heads, dim, eps);
        Err(crate::error::HalError::Message(
            "l2norm_heads is not implemented for this backend".into(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn causal_conv_silu(
        &self,
        state: &dyn Buffer,
        x: &dyn Buffer,
        weight: &dyn Buffer,
        y: &dyn Buffer,
        channels: usize,
        k: usize,
    ) -> Result<()> {
        let _ = (state, x, weight, y, channels, k);
        Err(crate::error::HalError::Message(
            "causal_conv_silu is not implemented for this backend".into(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn gdp_recurrent(
        &self,
        state: &dyn Buffer,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        decay: &dyn Buffer,
        beta: &dyn Buffer,
        out: &dyn Buffer,
        heads: usize,
        dim: usize,
        vdim: usize,
        steps: usize,
    ) -> Result<()> {
        let _ = (state, q, k, v, decay, beta, out, heads, dim, vdim, steps);
        Err(crate::error::HalError::Message(
            "gdp_recurrent is not implemented for this backend".into(),
        ))
    }

    fn hc_read(
        &self,
        streams: &dyn Buffer,
        weights: &dyn Buffer,
        out: &dyn Buffer,
        n_embd: usize,
        hc: usize,
    ) -> Result<()> {
        let _ = (streams, weights, out, n_embd, hc);
        Err(crate::error::HalError::Message(
            "hc_read is not implemented for this backend".into(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_write(
        &self,
        streams: &dyn Buffer,
        mix: &dyn Buffer,
        write: &dyn Buffer,
        update: &dyn Buffer,
        prev: &dyn Buffer,
        n_embd: usize,
        hc: usize,
    ) -> Result<()> {
        let _ = (streams, mix, write, update, prev, n_embd, hc);
        Err(crate::error::HalError::Message(
            "hc_write is not implemented for this backend".into(),
        ))
    }

    fn relu_sqr_clamp(&self, x: &dyn Buffer, n: usize, scale: f32) -> Result<()> {
        let _ = (x, n, scale);
        Err(crate::error::HalError::Message(
            "relu_sqr_clamp is not implemented for this backend".into(),
        ))
    }

    fn sigmoid_inplace(&self, x: &dyn Buffer, n: usize) -> Result<()> {
        let _ = (x, n);
        Err(crate::error::HalError::Message(
            "sigmoid_inplace is not implemented for this backend".into(),
        ))
    }

    fn softplus_decay(
        &self,
        alpha: &dyn Buffer,
        dt_bias: &dyn Buffer,
        a: &dyn Buffer,
        n: usize,
        decay_min: f32,
    ) -> Result<()> {
        let _ = (alpha, dt_bias, a, n, decay_min);
        Err(crate::error::HalError::Message(
            "softplus_decay is not implemented for this backend".into(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn gated_rmsnorm(
        &self,
        x: &dyn Buffer,
        gate: &dyn Buffer,
        weight: &dyn Buffer,
        out: &dyn Buffer,
        heads: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let _ = (x, gate, weight, out, heads, dim, eps);
        Err(crate::error::HalError::Message(
            "gated_rmsnorm is not implemented for this backend".into(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn indexer_scores(
        &self,
        iq: &dyn Buffer,
        ik_cache: &dyn Buffer,
        weights: &dyn Buffer,
        scores: &dyn Buffer,
        heads: usize,
        dim: usize,
        seq: usize,
        scale: f32,
    ) -> Result<()> {
        let _ = (iq, ik_cache, weights, scores, heads, dim, seq, scale);
        Err(crate::error::HalError::Message(
            "indexer_scores is not implemented for this backend".into(),
        ))
    }

    fn topk_indices(
        &self,
        scores: &dyn Buffer,
        indices: &dyn Buffer,
        seq: usize,
        k: usize,
    ) -> Result<()> {
        let _ = (scores, indices, seq, k);
        Err(crate::error::HalError::Message(
            "topk_indices is not implemented for this backend".into(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_mqa(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        indices: &dyn Buffer,
        out: &dyn Buffer,
        heads: usize,
        dim: usize,
        k: usize,
    ) -> Result<()> {
        let _ = (q, k_cache, v_cache, indices, out, heads, dim, k);
        Err(crate::error::HalError::Message(
            "sparse_mqa is not implemented for this backend".into(),
        ))
    }

    fn write_row(&self, src: &dyn Buffer, cache: &dyn Buffer, row: usize, n: usize) -> Result<()> {
        let _ = (src, cache, row, n);
        Err(crate::error::HalError::Message(
            "write_row is not implemented for this backend".into(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route(
        &self,
        logits: &dyn Buffer,
        bias: &dyn Buffer,
        ids: &dyn Buffer,
        weights: &dyn Buffer,
        n_expert: usize,
        n_used: usize,
        bias_on_logits: bool,
        normalize: bool,
        scale: f32,
    ) -> Result<()> {
        let _ = (
            logits,
            bias,
            ids,
            weights,
            n_expert,
            n_used,
            bias_on_logits,
            normalize,
            scale,
        );
        Err(crate::error::HalError::Message(
            "moe_route is not implemented for this backend".into(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_id(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        ids: &dyn Buffer,
        slot: usize,
        stride: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let _ = (kind, weights, ids, slot, stride, x, y, rows, cols);
        Err(crate::error::HalError::Message(
            "matvec_id is not implemented for this backend".into(),
        ))
    }

    fn add_scaled_slot(
        &self,
        a: &dyn Buffer,
        b: &dyn Buffer,
        weights: &dyn Buffer,
        slot: usize,
        out: &dyn Buffer,
        n: usize,
    ) -> Result<()> {
        let _ = (a, b, weights, slot, out, n);
        Err(crate::error::HalError::Message(
            "add_scaled_slot is not implemented for this backend".into(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn embed_rows(
        &self,
        kind: MatvecKind,
        table: WeightHandle,
        tokens: &dyn Buffer,
        out: &dyn Buffer,
        n_tokens: usize,
        dim: usize,
        vocab: usize,
    ) -> Result<()> {
        let ids = tokens.as_f32_slice()?;
        for (t, id) in ids.iter().copied().enumerate().take(n_tokens) {
            let row = self.alloc_f32(dim)?;
            self.embed(kind, table, id as u32, row.as_ref(), dim, vocab)?;
            self.copy_slice(row.as_ref(), 0, out, t * dim, dim)?;
        }
        Ok(())
    }

    fn pack_heads(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        heads: usize,
        src_dim: usize,
        dst_dim: usize,
    ) -> Result<()> {
        let _ = (src, dst, heads, src_dim, dst_dim);
        Err(crate::error::HalError::Message(
            "pack_heads is not implemented for this backend".into(),
        ))
    }

    fn fill_zero(&self, x: &dyn Buffer, n: usize) -> Result<()> {
        let _ = (x, n);
        Err(crate::error::HalError::Message(
            "fill_zero is not implemented for this backend".into(),
        ))
    }

    fn fill_iota(&self, indices: &dyn Buffer, n: usize) -> Result<()> {
        let _ = (indices, n);
        Err(crate::error::HalError::Message(
            "fill_iota is not implemented for this backend".into(),
        ))
    }

    fn fill_streams(
        &self,
        streams: &dyn Buffer,
        x: &dyn Buffer,
        n_embd: usize,
        hc: usize,
    ) -> Result<()> {
        let _ = (streams, x, n_embd, hc);
        Err(crate::error::HalError::Message(
            "fill_streams is not implemented for this backend".into(),
        ))
    }

    fn add_scaled(
        &self,
        a: &dyn Buffer,
        b: &dyn Buffer,
        out: &dyn Buffer,
        n: usize,
        scale_b: f32,
    ) -> Result<()> {
        let _ = (a, b, out, n, scale_b);
        Err(crate::error::HalError::Message(
            "add_scaled is not implemented for this backend".into(),
        ))
    }

    fn copy_slice(
        &self,
        src: &dyn Buffer,
        src_off: usize,
        dst: &dyn Buffer,
        dst_off: usize,
        n: usize,
    ) -> Result<()> {
        let _ = (src, src_off, dst, dst_off, n);
        Err(crate::error::HalError::Message(
            "copy_slice is not implemented for this backend".into(),
        ))
    }

    /// `cat[t] = concat(e[t], h[t])` for MTP / NextN projection input.
    fn concat_eh_rows(
        &self,
        e: &dyn Buffer,
        h: &dyn Buffer,
        cat: &dyn Buffer,
        n_tokens: usize,
        n_embd: usize,
    ) -> Result<()> {
        for t in 0..n_tokens {
            self.copy_slice(e, t * n_embd, cat, t * n_embd * 2, n_embd)?;
            self.copy_slice(h, t * n_embd, cat, t * n_embd * 2 + n_embd, n_embd)?;
        }
        Ok(())
    }

    fn rmsnorm_rows(
        &self,
        x: &dyn Buffer,
        weight: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        for r in 0..rows {
            let xr = self.alloc_f32(cols)?;
            self.copy_slice(x, r * cols, xr.as_ref(), 0, cols)?;
            let yr = self.alloc_f32(cols)?;
            self.rmsnorm_buf(xr.as_ref(), weight, yr.as_ref(), cols, eps)?;
            self.copy_slice(yr.as_ref(), 0, y, r * cols, cols)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_id_n(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        ids: &dyn Buffer,
        n_slots: usize,
        stride: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<()> {
        for slot in 0..n_slots {
            let xs = self.alloc_f32(cols)?;
            self.copy_slice(x, slot * x_stride, xs.as_ref(), 0, cols)?;
            let ys = self.alloc_f32(rows)?;
            self.matvec_id(
                kind,
                weights,
                ids,
                slot,
                stride,
                xs.as_ref(),
                ys.as_ref(),
                rows,
                cols,
            )?;
            self.copy_slice(ys.as_ref(), 0, y, slot * y_stride, rows)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_rows(
        &self,
        src: &dyn Buffer,
        idx: &dyn Buffer,
        dst: &dyn Buffer,
        count: &dyn Buffer,
        n: usize,
        dim: usize,
    ) -> Result<()> {
        let live = count.as_f32_slice()?[0] as usize;
        let n = n.min(live);
        let s = src.as_f32_slice()?;
        let ids = idx.as_f32_slice()?;
        let mut out = dst.as_f32_slice()?;
        for i in 0..n {
            let row = ids[i] as usize;
            out[i * dim..(i + 1) * dim].copy_from_slice(&s[row * dim..(row + 1) * dim]);
        }
        dst.write_f32(&out)
    }

    #[allow(clippy::too_many_arguments)]
    fn scatter_add_rows(
        &self,
        dst: &dyn Buffer,
        src: &dyn Buffer,
        idx: &dyn Buffer,
        scale: &dyn Buffer,
        count: &dyn Buffer,
        n: usize,
        dim: usize,
    ) -> Result<()> {
        let live = count.as_f32_slice()?[0] as usize;
        let n = n.min(live);
        let mut d = dst.as_f32_slice()?;
        let s = src.as_f32_slice()?;
        let ids = idx.as_f32_slice()?;
        let w = scale.as_f32_slice()?;
        for i in 0..n {
            let row = ids[i] as usize;
            for c in 0..dim {
                d[row * dim + c] += w[i] * s[i * dim + c];
            }
        }
        dst.write_f32(&d)
    }

    fn hc_read_rows(
        &self,
        streams: &dyn Buffer,
        weights: &dyn Buffer,
        out: &dyn Buffer,
        n_embd: usize,
        hc: usize,
        n_tokens: usize,
    ) -> Result<()> {
        for t in 0..n_tokens {
            let s = self.alloc_f32(hc * n_embd)?;
            self.copy_slice(streams, t * hc * n_embd, s.as_ref(), 0, hc * n_embd)?;
            let o = self.alloc_f32(n_embd)?;
            self.hc_read(s.as_ref(), weights, o.as_ref(), n_embd, hc)?;
            self.copy_slice(o.as_ref(), 0, out, t * n_embd, n_embd)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_write_rows(
        &self,
        streams: &dyn Buffer,
        mix: &dyn Buffer,
        write: &dyn Buffer,
        update: &dyn Buffer,
        prev: &dyn Buffer,
        n_embd: usize,
        hc: usize,
        n_tokens: usize,
    ) -> Result<()> {
        for t in 0..n_tokens {
            let s = self.alloc_f32(hc * n_embd)?;
            self.copy_slice(streams, t * hc * n_embd, s.as_ref(), 0, hc * n_embd)?;
            let u = self.alloc_f32(n_embd)?;
            self.copy_slice(update, t * n_embd, u.as_ref(), 0, n_embd)?;
            let p = self.alloc_f32(hc * n_embd)?;
            self.hc_write(s.as_ref(), mix, write, u.as_ref(), p.as_ref(), n_embd, hc)?;
            self.copy_slice(s.as_ref(), 0, streams, t * hc * n_embd, hc * n_embd)?;
            let _ = prev;
        }
        Ok(())
    }

    fn fill_streams_rows(
        &self,
        streams: &dyn Buffer,
        x: &dyn Buffer,
        n_embd: usize,
        hc: usize,
        n_tokens: usize,
    ) -> Result<()> {
        for t in 0..n_tokens {
            let row = self.alloc_f32(n_embd)?;
            self.copy_slice(x, t * n_embd, row.as_ref(), 0, n_embd)?;
            let s = self.alloc_f32(hc * n_embd)?;
            self.fill_streams(s.as_ref(), row.as_ref(), n_embd, hc)?;
            self.copy_slice(s.as_ref(), 0, streams, t * hc * n_embd, hc * n_embd)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route_rows(
        &self,
        logits: &dyn Buffer,
        bias: &dyn Buffer,
        ids: &dyn Buffer,
        weights: &dyn Buffer,
        n_tokens: usize,
        n_expert: usize,
        n_used: usize,
        bias_on_logits: bool,
        normalize: bool,
        scale: f32,
    ) -> Result<()> {
        for t in 0..n_tokens {
            let lg = self.alloc_f32(n_expert)?;
            self.copy_slice(logits, t * n_expert, lg.as_ref(), 0, n_expert)?;
            let id = self.alloc_f32(n_used)?;
            let wt = self.alloc_f32(n_used)?;
            self.moe_route(
                lg.as_ref(),
                bias,
                id.as_ref(),
                wt.as_ref(),
                n_expert,
                n_used,
                bias_on_logits,
                normalize,
                scale,
            )?;
            self.copy_slice(id.as_ref(), 0, ids, t * n_used, n_used)?;
            self.copy_slice(wt.as_ref(), 0, weights, t * n_used, n_used)?;
        }
        Ok(())
    }

    fn add_scaled_slots(
        &self,
        down: &dyn Buffer,
        weights: &dyn Buffer,
        out: &dyn Buffer,
        n: usize,
        n_slots: usize,
    ) -> Result<()> {
        let d = down.as_f32_slice()?;
        let w = weights.as_f32_slice()?;
        let mut o = vec![0.0f32; n];
        for s in 0..n_slots {
            for i in 0..n {
                o[i] += w[s] * d[s * n + i];
            }
        }
        out.write_f32(&o)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_pack(
        &self,
        ids: &dyn Buffer,
        weights: &dyn Buffer,
        tok: &dyn Buffer,
        scale: &dyn Buffer,
        count: &dyn Buffer,
        n_tokens: usize,
        n_used: usize,
        expert: usize,
    ) -> Result<()> {
        let idv = ids.as_f32_slice()?;
        let wv = weights.as_f32_slice()?;
        let mut tv = vec![0.0f32; n_tokens.max(1)];
        let mut sv = vec![0.0f32; n_tokens.max(1)];
        let mut n = 0usize;
        for t in 0..n_tokens {
            for s in 0..n_used {
                let at = t * n_used + s;
                if idv[at] as usize == expert {
                    tv[n] = t as f32;
                    sv[n] = wv[at];
                    n += 1;
                    break;
                }
            }
        }
        tok.write_f32(&tv)?;
        scale.write_f32(&sv)?;
        count.write_f32(&[n as f32])
    }

    /// Pack routed expert rows. Expert ids may repeat within a token, so an
    /// expert run can be longer than `n_tokens`.
    #[allow(clippy::too_many_arguments)]
    fn moe_pack_all(
        &self,
        ids: &dyn Buffer,
        weights: &dyn Buffer,
        tok: &dyn Buffer,
        scale: &dyn Buffer,
        expert: &dyn Buffer,
        slot_row: &dyn Buffer,
        n_tokens: usize,
        n_used: usize,
        n_expert: usize,
    ) -> Result<()> {
        let idv = ids.as_f32_slice()?;
        let wv = weights.as_f32_slice()?;
        let packed = n_tokens * n_used;
        let mut tv = vec![0.0f32; packed.max(1)];
        let mut sv = vec![0.0f32; packed.max(1)];
        let mut ev = vec![0.0f32; packed.max(1)];
        let mut rv = vec![0.0f32; packed.max(1)];
        let mut counts = vec![0usize; n_expert.max(1)];
        for t in 0..n_tokens {
            for s in 0..n_used {
                counts[idv[t * n_used + s] as usize] += 1;
            }
        }
        let mut offsets = vec![0usize; n_expert.max(1)];
        let mut run = 0usize;
        for e in 0..n_expert {
            offsets[e] = run;
            run += counts[e];
        }
        let mut cursor = offsets.clone();
        for t in 0..n_tokens {
            for s in 0..n_used {
                let at = t * n_used + s;
                let e = idv[at] as usize;
                let row = cursor[e];
                cursor[e] += 1;
                tv[row] = t as f32;
                sv[row] = wv[at];
                ev[row] = e as f32;
                rv[at] = row as f32;
            }
        }
        write_prefix(tok, &tv)?;
        write_prefix(scale, &sv)?;
        write_prefix(expert, &ev)?;
        write_prefix(slot_row, &rv)
    }

    /// Pack rows after a router that selected distinct experts for each token.
    ///
    /// Call this only when every token's `n_used` ids are unique, as
    /// `moe_route` / `moe_route_rows` guarantee. Vulkan then bounds the grouped
    /// cooperative z-grid by `n_tokens`. Duplicate ids must use `moe_pack_all`.
    #[allow(clippy::too_many_arguments)]
    fn moe_pack_all_distinct(
        &self,
        ids: &dyn Buffer,
        weights: &dyn Buffer,
        tok: &dyn Buffer,
        scale: &dyn Buffer,
        expert: &dyn Buffer,
        slot_row: &dyn Buffer,
        n_tokens: usize,
        n_used: usize,
        n_expert: usize,
    ) -> Result<()> {
        self.moe_pack_all(
            ids, weights, tok, scale, expert, slot_row, n_tokens, n_used, n_expert,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_grouped(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        expert: &dyn Buffer,
        stride: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        n_tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let ev = expert.as_f32_slice()?;
        let xv = x.as_f32_slice()?;
        let mut out = vec![0.0f32; n_tokens * rows];
        for t in 0..n_tokens {
            let xb = self.alloc_f32(cols)?;
            xb.write_f32(&xv[t * cols..(t + 1) * cols])?;
            let yb = self.alloc_f32(rows)?;
            self.matvec_at(
                kind,
                weights,
                ev[t] as usize * stride,
                xb.as_ref(),
                yb.as_ref(),
                rows,
                cols,
            )?;
            let yt = yb.as_f32_slice()?;
            out[t * rows..(t + 1) * rows].copy_from_slice(&yt);
        }
        write_prefix(y, &out)
    }

    fn gather_exact(
        &self,
        src: &dyn Buffer,
        idx: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        dim: usize,
    ) -> Result<()> {
        let s = src.as_f32_slice()?;
        let ids = idx.as_f32_slice()?;
        let mut out = dst.as_f32_slice()?;
        for i in 0..n {
            let row = ids[i] as usize;
            out[i * dim..(i + 1) * dim].copy_from_slice(&s[row * dim..(row + 1) * dim]);
        }
        write_prefix(dst, &out)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_combine(
        &self,
        down: &dyn Buffer,
        slot_row: &dyn Buffer,
        scale: &dyn Buffer,
        routed: &dyn Buffer,
        n_tokens: usize,
        n_used: usize,
        dim: usize,
    ) -> Result<()> {
        let dv = down.as_f32_slice()?;
        let rv = slot_row.as_f32_slice()?;
        let sv = scale.as_f32_slice()?;
        let mut out = vec![0.0f32; n_tokens * dim];
        for t in 0..n_tokens {
            for s in 0..n_used {
                let row = rv[t * n_used + s] as usize;
                for d in 0..dim {
                    out[t * dim + d] += sv[row] * dv[row * dim + d];
                }
            }
        }
        write_prefix(routed, &out)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdp_prefill(
        &self,
        conv: &dyn Buffer,
        ssm: &dyn Buffer,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        alpha: &dyn Buffer,
        beta: &dyn Buffer,
        gate: &dyn Buffer,
        conv_w: &dyn Buffer,
        dt: &dyn Buffer,
        a: &dyn Buffer,
        norm: &dyn Buffer,
        conv_tmp: &dyn Buffer,
        gated: &dyn Buffer,
        n_tokens: usize,
        heads: usize,
        dim: usize,
        vdim: usize,
        ranks: usize,
        conv_k: usize,
        decay_min: f32,
        eps: f32,
        rms_eps: f32,
    ) -> Result<bool> {
        let _ = (
            conv, ssm, q, k, v, alpha, beta, gate, conv_w, dt, a, norm, conv_tmp, gated, n_tokens,
            heads, dim, vdim, ranks, conv_k, decay_min, eps, rms_eps,
        );
        Ok(false)
    }

    /// Like [`gdp_prefill`], and when checkpoint buffers are provided records the
    /// recurrent conv / SSM state after every token into those buffers.
    #[allow(clippy::too_many_arguments)]
    fn gdp_prefill_record(
        &self,
        conv: &dyn Buffer,
        ssm: &dyn Buffer,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        alpha: &dyn Buffer,
        beta: &dyn Buffer,
        gate: &dyn Buffer,
        conv_w: &dyn Buffer,
        dt: &dyn Buffer,
        a: &dyn Buffer,
        norm: &dyn Buffer,
        conv_tmp: &dyn Buffer,
        gated: &dyn Buffer,
        n_tokens: usize,
        heads: usize,
        dim: usize,
        vdim: usize,
        ranks: usize,
        conv_k: usize,
        decay_min: f32,
        eps: f32,
        rms_eps: f32,
        conv_ckpt: Option<&dyn Buffer>,
        ssm_ckpt: Option<&dyn Buffer>,
        conv_n: usize,
        ssm_n: usize,
    ) -> Result<bool> {
        let _ = (conv_ckpt, ssm_ckpt, conv_n, ssm_n);
        self.gdp_prefill(
            conv, ssm, q, k, v, alpha, beta, gate, conv_w, dt, a, norm, conv_tmp, gated, n_tokens,
            heads, dim, vdim, ranks, conv_k, decay_min, eps, rms_eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn mqa_prefill(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        iq: &dyn Buffer,
        ik: &dyn Buffer,
        iw: &dyn Buffer,
        out: &dyn Buffer,
        n_tokens: usize,
        start: usize,
        heads: usize,
        dim: usize,
        idx_heads: usize,
        idx_dim: usize,
        top_k: usize,
        scale: f32,
    ) -> Result<bool> {
        let _ = (
            q, k_cache, v_cache, iq, ik, iw, out, n_tokens, start, heads, dim, idx_heads, idx_dim,
            top_k, scale,
        );
        Ok(false)
    }

    fn write_rows(
        &self,
        src: &dyn Buffer,
        cache: &dyn Buffer,
        n_tokens: usize,
        start: usize,
        dim: usize,
    ) -> Result<()> {
        for t in 0..n_tokens {
            let row = self.alloc_f32(dim)?;
            self.copy_slice(src, t * dim, row.as_ref(), 0, dim)?;
            self.write_row(row.as_ref(), cache, start + t, dim)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn layernorm_rows(
        &self,
        x: &dyn Buffer,
        weight: &dyn Buffer,
        bias: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<()> {
        for r in 0..rows {
            let xr = self.alloc_f32(n)?;
            self.copy_slice(x, r * n, xr.as_ref(), 0, n)?;
            let yr = self.alloc_f32(n)?;
            self.layernorm(xr.as_ref(), weight, bias, yr.as_ref(), n, eps)?;
            self.copy_slice(yr.as_ref(), 0, y, r * n, n)?;
        }
        Ok(())
    }
}
