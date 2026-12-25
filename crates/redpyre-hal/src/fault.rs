//! Fault-injected backend wrapper used by negative verification tests.

use std::sync::Arc;

use crate::error::Result;
use crate::ops::{
    AttentionGqa, BackendInfo, Buffer, ComputeBackend, MatvecKind, RopeParams, WeightHandle,
};

/// Deliberate corruption applied when a buffer is read back to the host.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FaultKind {
    /// Multiply every value by `scale`.
    Scale(f32),
    /// Replace every value with its negation.
    SignFlip,
    /// Write NaN into the first element.
    Nan,
    /// Write +Inf into the first element.
    Inf,
    /// Rotate values one slot to the right (off-by-one token / logit shift).
    RotateRight,
}

/// Apply `kind` in place. Empty slices are left unchanged.
pub fn apply_fault(values: &mut [f32], kind: FaultKind) {
    if values.is_empty() {
        return;
    }
    match kind {
        FaultKind::Scale(scale) => {
            for v in values.iter_mut() {
                *v *= scale;
            }
        }
        FaultKind::SignFlip => {
            for v in values.iter_mut() {
                *v = -*v;
            }
        }
        FaultKind::Nan => values[0] = f32::NAN,
        FaultKind::Inf => values[0] = f32::INFINITY,
        FaultKind::RotateRight => values.rotate_right(1),
    }
}

struct FaultBuffer {
    inner: Box<dyn Buffer>,
    kind: FaultKind,
}

impl Buffer for FaultBuffer {
    fn len_bytes(&self) -> usize {
        self.inner.len_bytes()
    }

    fn as_f32_slice(&self) -> Result<Vec<f32>> {
        let mut data = self.inner.as_f32_slice()?;
        apply_fault(&mut data, self.kind);
        Ok(data)
    }

    fn write_f32(&self, data: &[f32]) -> Result<()> {
        self.inner.write_f32(data)
    }

    fn cookie(&self) -> usize {
        self.inner.cookie()
    }
}

/// Wraps another backend and corrupts every host-visible buffer read.
pub struct FaultBackend {
    inner: Arc<dyn ComputeBackend>,
    kind: FaultKind,
}

impl FaultBackend {
    pub fn new(inner: Arc<dyn ComputeBackend>, kind: FaultKind) -> Self {
        Self { inner, kind }
    }

    fn wrap(&self, buf: Box<dyn Buffer>) -> Box<dyn Buffer> {
        Box::new(FaultBuffer {
            inner: buf,
            kind: self.kind,
        })
    }
}

impl ComputeBackend for FaultBackend {
    fn info(&self) -> BackendInfo {
        let mut info = self.inner.info();
        info.backend = format!("fault-{:?}", self.kind);
        info
    }

    fn alloc_f32(&self, n: usize) -> Result<Box<dyn Buffer>> {
        Ok(self.wrap(self.inner.alloc_f32(n)?))
    }

    fn upload_weight(&self, bytes: &[u8]) -> Result<WeightHandle> {
        self.inner.upload_weight(bytes)
    }

    fn release_weight(&self, handle: WeightHandle) -> Result<()> {
        self.inner.release_weight(handle)
    }

    fn weight_bytes(&self, handle: WeightHandle) -> Result<Vec<u8>> {
        self.inner.weight_bytes(handle)
    }

    fn live_allocations(&self) -> usize {
        self.inner.live_allocations()
    }

    fn rmsnorm(
        &self,
        x: &dyn Buffer,
        weight: WeightHandle,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        self.inner.rmsnorm(x, weight, y, rows, cols, eps)
    }

    fn rope(&self, q: &dyn Buffer, k: &dyn Buffer, params: RopeParams) -> Result<()> {
        self.inner.rope(q, k, params)
    }

    fn swiglu(&self, gate: &dyn Buffer, up: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()> {
        self.inner.swiglu(gate, up, out, n)
    }

    fn softmax(&self, x: &dyn Buffer, rows: usize, cols: usize) -> Result<()> {
        self.inner.softmax(x, rows, cols)
    }

    fn attention_gqa(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        out: &dyn Buffer,
        params: AttentionGqa,
    ) -> Result<()> {
        self.inner.attention_gqa(q, k_cache, v_cache, out, params)
    }

    fn matvec(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        self.inner.matvec(kind, weights, x, y, rows, cols)
    }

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
        self.inner
            .matvec_at(kind, weights, byte_offset, x, y, rows, cols)
    }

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
        self.inner.gemm(kind, weights, x, y, n_tokens, rows, cols)
    }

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
        self.inner
            .gemm_at(kind, weights, byte_offset, x, y, n_tokens, rows, cols)
    }

    fn add(&self, a: &dyn Buffer, b: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()> {
        self.inner.add(a, b, out, n)
    }

    fn mul(&self, a: &dyn Buffer, b: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()> {
        self.inner.mul(a, b, out, n)
    }

    fn copy(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize) -> Result<()> {
        self.inner.copy(src, dst, n)
    }

    fn embed(
        &self,
        kind: MatvecKind,
        table: WeightHandle,
        token: u32,
        out: &dyn Buffer,
        dim: usize,
        vocab: usize,
    ) -> Result<()> {
        self.inner.embed(kind, table, token, out, dim, vocab)
    }

    fn silu(&self, x: &dyn Buffer, n: usize) -> Result<()> {
        self.inner.silu(x, n)
    }

    fn scale(&self, x: &dyn Buffer, s: f32, n: usize) -> Result<()> {
        self.inner.scale(x, s, n)
    }

    fn write_kv(
        &self,
        k_src: &dyn Buffer,
        v_src: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        layout: crate::ops::KvLayout,
    ) -> Result<()> {
        self.inner.write_kv(k_src, v_src, k_cache, v_cache, layout)
    }

    fn axpy(&self, y: &dyn Buffer, x: &dyn Buffer, alpha: f32, n: usize) -> Result<()> {
        self.inner.axpy(y, x, alpha, n)
    }

    fn sync(&self) -> Result<()> {
        self.inner.sync()
    }
}
