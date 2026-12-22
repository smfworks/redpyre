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
        if n_tokens == 1 {
            return self.matvec(kind, weights, x, y, rows, cols);
        }
        let xv = x.as_f32_slice()?;
        let mut out = vec![0.0f32; n_tokens * rows];
        for t in 0..n_tokens {
            let xt = &xv[t * cols..(t + 1) * cols];
            let xb = self.alloc_f32(cols)?;
            xb.write_f32(xt)?;
            let yb = self.alloc_f32(rows)?;
            self.matvec(kind, weights, xb.as_ref(), yb.as_ref(), rows, cols)?;
            let yt = yb.as_f32_slice()?;
            out[t * rows..(t + 1) * rows].copy_from_slice(&yt);
        }
        y.write_f32(&out)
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
}
