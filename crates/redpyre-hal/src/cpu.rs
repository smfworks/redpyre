//! CPU reference backend. Every op is implemented in f32 so CI can verify
//! model forwards without a Vulkan device.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use redpyre_formats::dequantize_tensor;
use redpyre_formats::GgmlType;

use crate::error::{HalError, Result};
use crate::ops::{
    AttentionGqa, BackendInfo, Buffer, ComputeBackend, MatvecKind, RopeKind, RopeParams,
    WeightHandle, MAX_ATTN_CTX,
};

pub struct CpuBuffer {
    data: Mutex<Vec<f32>>,
}

impl CpuBuffer {
    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Vec<f32>>> {
        self.data
            .lock()
            .map_err(|_| HalError::Message("cpu buffer mutex poisoned".into()))
    }
}

impl Buffer for CpuBuffer {
    fn len_bytes(&self) -> usize {
        self.data.lock().map(|d| d.len() * 4).unwrap_or(0)
    }

    fn as_f32_slice(&self) -> Result<Vec<f32>> {
        Ok(self.lock()?.clone())
    }

    fn write_f32(&self, data: &[f32]) -> Result<()> {
        let mut g = self.lock()?;
        if g.len() != data.len() {
            return Err(HalError::Shape(format!(
                "write_f32 length {} != buffer {}",
                data.len(),
                g.len()
            )));
        }
        g.copy_from_slice(data);
        Ok(())
    }

    fn cookie(&self) -> usize {
        self as *const Self as usize
    }
}

pub struct CpuBackend {
    weights: Mutex<HashMap<u64, Vec<u8>>>,
    next: AtomicU64,
    live: AtomicUsize,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuBackend {
    pub fn new() -> Self {
        Self {
            weights: Mutex::new(HashMap::new()),
            next: AtomicU64::new(1),
            live: AtomicUsize::new(0),
        }
    }

    fn weight(&self, handle: WeightHandle) -> Result<Vec<u8>> {
        self.weights
            .lock()
            .map_err(|_| HalError::Message("cpu weight mutex poisoned".into()))?
            .get(&handle.0)
            .cloned()
            .ok_or_else(|| HalError::Message(format!("unknown weight handle {}", handle.0)))
    }
}

fn kind_to_dtype(kind: MatvecKind) -> GgmlType {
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

fn read(buf: &dyn Buffer) -> Result<Vec<f32>> {
    buf.as_f32_slice()
}

fn write(buf: &dyn Buffer, data: &[f32]) -> Result<()> {
    buf.write_f32(data)
}

impl ComputeBackend for CpuBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            backend: "cpu".into(),
            device_name: "CPU reference".into(),
            vendor: "host".into(),
            driver: "redpyre-cpu".into(),
            wave_size: 1,
            unified_memory: true,
            device_local_host_visible: true,
            cooperative_matrix: false,
            notes: vec!["Reference f32 backend for correctness and headless CI".into()],
        }
    }

    fn alloc_f32(&self, n: usize) -> Result<Box<dyn Buffer>> {
        Ok(Box::new(CpuBuffer {
            data: Mutex::new(vec![0.0; n]),
        }))
    }

    fn upload_weight(&self, bytes: &[u8]) -> Result<WeightHandle> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        self.weights
            .lock()
            .map_err(|_| HalError::Message("cpu weight mutex poisoned".into()))?
            .insert(id, bytes.to_vec());
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(WeightHandle(id))
    }

    fn release_weight(&self, handle: WeightHandle) -> Result<()> {
        let removed = self
            .weights
            .lock()
            .map_err(|_| HalError::Message("cpu weight mutex poisoned".into()))?
            .remove(&handle.0)
            .is_some();
        if removed {
            self.live.fetch_sub(1, Ordering::SeqCst);
        }
        Ok(())
    }

    fn live_allocations(&self) -> usize {
        self.live.load(Ordering::SeqCst)
    }

    fn weight_bytes(&self, handle: WeightHandle) -> Result<Vec<u8>> {
        self.weight(handle)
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
        let xv = read(x)?;
        let wbytes = self.weight(weight)?;
        let weight = dequantize_tensor(GgmlType::F32, &wbytes, cols)?;
        if xv.len() != rows * cols || weight.len() != cols {
            return Err(HalError::Shape("rmsnorm shape".into()));
        }
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row = &xv[r * cols..(r + 1) * cols];
            let mut ss = 0.0f32;
            for &v in row {
                ss += v * v;
            }
            let inv = 1.0 / (ss / cols as f32 + eps).sqrt();
            for c in 0..cols {
                out[r * cols + c] = row[c] * inv * weight[c];
            }
        }
        write(y, &out)
    }

    fn rope(&self, q: &dyn Buffer, k: &dyn Buffer, p: RopeParams) -> Result<()> {
        let mut qv = read(q)?;
        let mut kv = read(k)?;
        apply_rope(
            &mut qv, p.n_heads, p.head_dim, p.n_tokens, p.pos, p.theta, p.kind,
        )?;
        apply_rope(
            &mut kv,
            p.n_kv_heads,
            p.head_dim,
            p.n_tokens,
            p.pos,
            p.theta,
            p.kind,
        )?;
        write(q, &qv)?;
        write(k, &kv)
    }

    fn swiglu(&self, gate: &dyn Buffer, up: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()> {
        let g = read(gate)?;
        let u = read(up)?;
        if g.len() < n || u.len() < n {
            return Err(HalError::Shape("swiglu length".into()));
        }
        let mut o = vec![0.0f32; n];
        for i in 0..n {
            let x = g[i];
            let silu = x / (1.0 + (-x).exp());
            o[i] = silu * u[i];
        }
        write(out, &o)
    }

    fn softmax(&self, x: &dyn Buffer, rows: usize, cols: usize) -> Result<()> {
        let mut v = read(x)?;
        softmax_inplace(&mut v, rows, cols)?;
        write(x, &v)
    }

    fn attention_gqa(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        out: &dyn Buffer,
        p: AttentionGqa,
    ) -> Result<()> {
        if p.pos0 + p.n_tokens > MAX_ATTN_CTX {
            return Err(HalError::Shape(format!(
                "attention context {} exceeds limit {MAX_ATTN_CTX}",
                p.pos0 + p.n_tokens
            )));
        }
        let qv = read(q)?;
        let kk = read(k_cache)?;
        let vv = read(v_cache)?;
        let n_rep = p.n_heads / p.n_kv_heads.max(1);
        let mut o = vec![0.0f32; p.n_tokens * p.n_heads * p.head_dim];
        let scale = 1.0 / (p.head_dim as f32).sqrt();
        // Cache layout: [max_seq, n_kv_heads, head_dim] flattened; seq_len is live length after write.
        let kv_stride = p.n_kv_heads * p.head_dim;
        for t in 0..p.n_tokens {
            let qpos = p.pos0 + t;
            let attend = qpos + 1;
            for h in 0..p.n_heads {
                let kv_h = h / n_rep;
                let qoff = (t * p.n_heads + h) * p.head_dim;
                let mut scores = vec![0.0f32; attend];
                for (s, score) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0f32;
                    let koff = s * kv_stride + kv_h * p.head_dim;
                    for d in 0..p.head_dim {
                        dot += qv[qoff + d] * kk[koff + d];
                    }
                    *score = dot * scale;
                }
                softmax_inplace(&mut scores, 1, attend)?;
                let ooff = (t * p.n_heads + h) * p.head_dim;
                for d in 0..p.head_dim {
                    let mut acc = 0.0f32;
                    for (s, &score) in scores.iter().enumerate() {
                        let voff = s * kv_stride + kv_h * p.head_dim;
                        acc += score * vv[voff + d];
                    }
                    o[ooff + d] = acc;
                }
            }
        }
        write(out, &o)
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
        self.matvec_at(kind, weights, 0, x, y, rows, cols)
    }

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
        let xv = read(x)?;
        if xv.len() < cols {
            return Err(HalError::Shape("matvec x too small".into()));
        }
        let wbytes = self.weight(weights)?;
        let dtype = kind_to_dtype(kind);
        let nbytes = dtype
            .nbytes(rows * cols)
            .map_err(|e| HalError::Message(e.to_string()))?;
        let end = byte_offset
            .checked_add(nbytes)
            .ok_or_else(|| HalError::Shape("matvec weight offset overflow".into()))?;
        if end > wbytes.len() {
            return Err(HalError::Shape(format!(
                "matvec slice {byte_offset}..{end} exceeds weight bytes {}",
                wbytes.len()
            )));
        }
        let w = dequantize_tensor(dtype, &wbytes[byte_offset..end], rows * cols)?;
        let mut out = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f32;
            let row = &w[r * cols..(r + 1) * cols];
            for c in 0..cols {
                acc += row[c] * xv[c];
            }
            out[r] = acc;
        }
        write(y, &out)
    }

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
        let xv = read(x)?;
        if xv.len() < n_tokens * cols {
            return Err(HalError::Shape("gemm x too small".into()));
        }
        let mut out = vec![0.0f32; n_tokens * rows];
        for t in 0..n_tokens {
            let xb = self.alloc_f32(cols)?;
            xb.write_f32(&xv[t * cols..(t + 1) * cols])?;
            let yb = self.alloc_f32(rows)?;
            self.matvec(kind, weights, xb.as_ref(), yb.as_ref(), rows, cols)?;
            let yt = read(yb.as_ref())?;
            out[t * rows..(t + 1) * rows].copy_from_slice(&yt);
        }
        write(y, &out)
    }

    fn add(&self, a: &dyn Buffer, b: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()> {
        let av = read(a)?;
        let bv = read(b)?;
        let mut o = vec![0.0f32; n];
        for i in 0..n {
            o[i] = av[i] + bv[i];
        }
        write(out, &o)
    }

    fn mul(&self, a: &dyn Buffer, b: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()> {
        let av = read(a)?;
        let bv = read(b)?;
        let mut o = vec![0.0f32; n];
        for i in 0..n {
            o[i] = av[i] * bv[i];
        }
        write(out, &o)
    }

    fn copy(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize) -> Result<()> {
        let s = read(src)?;
        write(dst, &s[..n])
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
        if token as usize >= vocab {
            return Err(HalError::Shape(format!("token {token} >= vocab {vocab}")));
        }
        let table = self.weight(table)?;
        let w = dequantize_tensor(kind_to_dtype(kind), &table, vocab * dim)?;
        let start = token as usize * dim;
        write(out, &w[start..start + dim])
    }

    fn silu(&self, x: &dyn Buffer, n: usize) -> Result<()> {
        let mut v = read(x)?;
        for slot in v.iter_mut().take(n) {
            let z = *slot;
            *slot = z / (1.0 + (-z).exp());
        }
        write(x, &v)
    }

    fn scale(&self, x: &dyn Buffer, s: f32, n: usize) -> Result<()> {
        let mut v = read(x)?;
        for slot in v.iter_mut().take(n) {
            *slot *= s;
        }
        write(x, &v)
    }

    fn write_kv(
        &self,
        k_src: &dyn Buffer,
        v_src: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        layout: crate::ops::KvLayout,
    ) -> Result<()> {
        let crate::ops::KvLayout {
            n_kv_heads,
            head_dim,
            pos,
            n_tokens,
            max_seq,
        } = layout;
        if pos + n_tokens > max_seq {
            return Err(HalError::Shape("KV cache overflow".into()));
        }
        let ks = read(k_src)?;
        let vs = read(v_src)?;
        let mut kc = read(k_cache)?;
        let mut vc = read(v_cache)?;
        let stride = n_kv_heads * head_dim;
        for t in 0..n_tokens {
            let dst = (pos + t) * stride;
            let src = t * stride;
            kc[dst..dst + stride].copy_from_slice(&ks[src..src + stride]);
            vc[dst..dst + stride].copy_from_slice(&vs[src..src + stride]);
        }
        write(k_cache, &kc)?;
        write(v_cache, &vc)
    }

    fn axpy(&self, y: &dyn Buffer, x: &dyn Buffer, alpha: f32, n: usize) -> Result<()> {
        let mut yv = read(y)?;
        let xv = read(x)?;
        for i in 0..n {
            yv[i] += alpha * xv[i];
        }
        write(y, &yv)
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

fn softmax_inplace(v: &mut [f32], rows: usize, cols: usize) -> Result<()> {
    if v.len() < rows * cols {
        return Err(HalError::Shape("softmax shape".into()));
    }
    for r in 0..rows {
        let row = &mut v[r * cols..(r + 1) * cols];
        let mut m = f32::NEG_INFINITY;
        for &x in row.iter() {
            m = m.max(x);
        }
        let mut sum = 0.0f32;
        for x in row.iter_mut() {
            *x = (*x - m).exp();
            sum += *x;
        }
        let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
        for x in row.iter_mut() {
            *x *= inv;
        }
    }
    Ok(())
}

fn apply_rope(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    n_tokens: usize,
    pos0: usize,
    theta: f32,
    kind: RopeKind,
) -> Result<()> {
    if !head_dim.is_multiple_of(2) {
        return Err(HalError::Shape("head_dim must be even for RoPE".into()));
    }
    let expected = n_tokens * n_heads * head_dim;
    if x.len() < expected {
        return Err(HalError::Shape("rope buffer too small".into()));
    }
    let half = head_dim / 2;
    for t in 0..n_tokens {
        let pos = (pos0 + t) as f32;
        for h in 0..n_heads {
            let off = (t * n_heads + h) * head_dim;
            for i in 0..half {
                let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
                let angle = pos * freq;
                let (s, c) = angle.sin_cos();
                let (i0, i1) = match kind {
                    RopeKind::Interleaved => (off + 2 * i, off + 2 * i + 1),
                    RopeKind::Neox => (off + i, off + i + half),
                };
                let x0 = x[i0];
                let x1 = x[i1];
                x[i0] = x0 * c - x1 * s;
                x[i1] = x0 * s + x1 * c;
            }
        }
    }
    Ok(())
}
