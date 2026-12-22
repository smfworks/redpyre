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
    let mut full = buf.as_f32_slice()?;
    if data.len() > full.len() {
        return Err(HalError::Shape(format!(
            "write_f32 length {} != buffer {}",
            data.len(),
            full.len()
        )));
    }
    if data.len() == full.len() {
        return buf.write_f32(data);
    }
    full[..data.len()].copy_from_slice(data);
    buf.write_f32(&full)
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
        self.gemm_at(kind, weights, 0, x, y, n_tokens, rows, cols)
    }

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
        let xv = read(x)?;
        if xv.len() < n_tokens * cols {
            return Err(HalError::Shape("gemm x too small".into()));
        }
        let mut out = vec![0.0f32; n_tokens * rows];
        for t in 0..n_tokens {
            let xb = self.alloc_f32(cols)?;
            xb.write_f32(&xv[t * cols..(t + 1) * cols])?;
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
            let yt = read(yb.as_ref())?;
            out[t * rows..(t + 1) * rows].copy_from_slice(&yt);
        }
        let mut full = read(y)?;
        if out.len() > full.len() {
            return Err(HalError::Shape("gemm y too small".into()));
        }
        full[..out.len()].copy_from_slice(&out);
        write(y, &full)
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
        let dtype = kind_to_dtype(kind);
        let elem0 = token as usize * dim;
        let bs = dtype.block_size();
        let block0 = elem0 / bs * bs;
        let block1 = (elem0 + dim).div_ceil(bs) * bs;
        let byte0 = dtype
            .nbytes(block0)
            .map_err(|e| HalError::Message(e.to_string()))?;
        let byte1 = dtype
            .nbytes(block1)
            .map_err(|e| HalError::Message(e.to_string()))?;
        if byte1 > table.len() {
            return Err(HalError::Shape("embed row exceeds table".into()));
        }
        let decoded = dequantize_tensor(dtype, &table[byte0..byte1], block1 - block0)
            .map_err(|e| HalError::Message(e.to_string()))?;
        let local = elem0 - block0;
        write(out, &decoded[local..local + dim])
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

    fn rmsnorm_buf(
        &self,
        x: &dyn Buffer,
        weight: &dyn Buffer,
        y: &dyn Buffer,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let xv = read(x)?;
        let wv = read(weight)?;
        let mut out = vec![0.0f32; cols];
        let mut ss = 0.0f32;
        for &x in xv.iter().take(cols) {
            ss += x * x;
        }
        let inv = 1.0 / (ss / cols as f32 + eps).sqrt();
        for (dst, (&x, &w)) in out.iter_mut().zip(xv.iter().zip(wv.iter())) {
            *dst = x * inv * w;
        }
        write(y, &out)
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
        let xv = read(x)?;
        let wv = read(weight)?;
        let bv = read(bias)?;
        let mean = xv.iter().take(n).sum::<f32>() / n as f32;
        let mut var = 0.0f32;
        for v in xv.iter().take(n) {
            let d = *v - mean;
            var += d * d;
        }
        let inv = 1.0 / (var / n as f32 + eps).sqrt();
        let mut out = vec![0.0f32; n];
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = (xv[i] - mean) * inv * wv[i] + bv[i];
        }
        write(y, &out)
    }

    fn l2norm_heads(&self, x: &dyn Buffer, heads: usize, dim: usize, eps: f32) -> Result<()> {
        let mut v = read(x)?;
        for h in 0..heads {
            let off = h * dim;
            let mut ss = 0.0f32;
            for i in 0..dim {
                ss += v[off + i] * v[off + i];
            }
            let inv = 1.0 / (ss + eps).sqrt();
            for i in 0..dim {
                v[off + i] *= inv;
            }
        }
        write(x, &v)
    }

    fn causal_conv_silu(
        &self,
        state: &dyn Buffer,
        x: &dyn Buffer,
        weight: &dyn Buffer,
        y: &dyn Buffer,
        channels: usize,
        k: usize,
    ) -> Result<()> {
        let mut st = read(state)?;
        let xv = read(x)?;
        let wv = read(weight)?;
        let hist = k - 1;
        let mut out = vec![0.0f32; channels];
        for c in 0..channels {
            let mut sum = 0.0f32;
            for t in 0..hist {
                sum += st[t * channels + c] * wv[c * k + t];
            }
            sum += xv[c] * wv[c * k + hist];
            out[c] = sum / (1.0 + (-sum).exp());
        }
        if hist > 0 {
            for t in 0..hist.saturating_sub(1) {
                for c in 0..channels {
                    st[t * channels + c] = st[(t + 1) * channels + c];
                }
            }
            for c in 0..channels {
                st[(hist - 1) * channels + c] = xv[c];
            }
        }
        write(state, &st)?;
        write(y, &out)
    }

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
        let mut st = read(state)?;
        let qv = read(q)?;
        let kv = read(k)?;
        let vv = read(v)?;
        let dv = read(decay)?;
        let bv = read(beta)?;
        let mut o = vec![0.0f32; heads * dim];
        for head in 0..heads {
            let s_off = head * dim * dim;
            let decay = dv[head].exp();
            for s in &mut st[s_off..s_off + dim * dim] {
                *s *= decay;
            }
            for step in 0..steps {
                let k_off = step * heads * dim + head * dim;
                let v_off = step * heads * vdim + head * vdim;
                let b = bv[step * heads + head];
                let mut delta = vec![0.0f32; dim];
                for j in 0..dim {
                    let mut sum = 0.0f32;
                    for i in 0..dim {
                        sum += st[s_off + j * dim + i] * kv[k_off + i];
                    }
                    let vj = if j < vdim { vv[v_off + j] } else { 0.0 };
                    delta[j] = (vj - sum) * b;
                }
                for j in 0..dim {
                    for i in 0..dim {
                        st[s_off + j * dim + i] += delta[j] * kv[k_off + i];
                    }
                }
            }
            let q_off = head * dim;
            let scale = 1.0 / (dim as f32).sqrt();
            for j in 0..dim {
                let mut acc = 0.0f32;
                for i in 0..dim {
                    acc += st[s_off + j * dim + i] * qv[q_off + i];
                }
                o[head * dim + j] = acc * scale;
            }
        }
        write(state, &st)?;
        write(out, &o)
    }

    fn hc_read(
        &self,
        streams: &dyn Buffer,
        weights: &dyn Buffer,
        out: &dyn Buffer,
        n_embd: usize,
        hc: usize,
    ) -> Result<()> {
        let s = read(streams)?;
        let w = read(weights)?;
        let mut o = vec![0.0f32; n_embd];
        for i in 0..n_embd {
            let mut acc = 0.0f32;
            for h in 0..hc {
                acc += s[h * n_embd + i] * w[h];
            }
            o[i] = acc;
        }
        write(out, &o)
    }

    fn hc_write(
        &self,
        streams: &dyn Buffer,
        mix: &dyn Buffer,
        write_w: &dyn Buffer,
        update: &dyn Buffer,
        prev: &dyn Buffer,
        n_embd: usize,
        hc: usize,
    ) -> Result<()> {
        let mut s = read(streams)?;
        let m = read(mix)?;
        let w = read(write_w)?;
        let u = read(update)?;
        let _ = prev;
        let prev = s.clone();
        for dst in 0..hc {
            for i in 0..n_embd {
                let mut mixed = 0.0f32;
                for src in 0..hc {
                    mixed += prev[src * n_embd + i] * m[dst * hc + src];
                }
                s[dst * n_embd + i] = mixed + w[dst] * u[i];
            }
        }
        write(streams, &s)
    }

    fn relu_sqr_clamp(&self, x: &dyn Buffer, n: usize, scale: f32) -> Result<()> {
        let mut v = read(x)?;
        for slot in v.iter_mut().take(n) {
            let z = (*slot / scale).tanh() * scale;
            let r = z.max(0.0);
            *slot = r * r;
        }
        write(x, &v)
    }

    fn sigmoid_inplace(&self, x: &dyn Buffer, n: usize) -> Result<()> {
        let mut v = read(x)?;
        for slot in v.iter_mut().take(n) {
            *slot = 1.0 / (1.0 + (-*slot).exp());
        }
        write(x, &v)
    }

    fn softplus_decay(
        &self,
        alpha: &dyn Buffer,
        dt_bias: &dyn Buffer,
        a: &dyn Buffer,
        n: usize,
        decay_min: f32,
    ) -> Result<()> {
        let mut v = read(alpha)?;
        let dt = read(dt_bias)?;
        let av = read(a)?;
        for (i, slot) in v.iter_mut().enumerate().take(n) {
            let h = i % dt.len().max(1);
            let x = *slot + dt[h];
            let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            let mut g = sp * av[h];
            if decay_min < 0.0 {
                g = g.clamp(decay_min, 0.0);
            }
            *slot = g;
        }
        write(alpha, &v)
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
        let xv = read(x)?;
        let gv = read(gate)?;
        let wv = read(weight)?;
        let mut o = vec![0.0f32; heads * dim];
        for h in 0..heads {
            let off = h * dim;
            let mut ss = 0.0f32;
            for i in 0..dim {
                let g = gv[off + i];
                let gated = xv[off + i] * (g / (1.0 + (-g).exp()));
                o[off + i] = gated;
                ss += gated * gated;
            }
            let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
            for i in 0..dim {
                o[off + i] = o[off + i] * inv * wv[off + i];
            }
        }
        write(out, &o)
    }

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
        let q = read(iq)?;
        let k = read(ik_cache)?;
        let w = read(weights)?;
        let mut s = read(scores)?;
        if s.len() < seq {
            return Err(HalError::Shape("indexer scores buffer too small".into()));
        }
        for t in 0..seq {
            let mut acc = 0.0f32;
            for h in 0..heads {
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += q[h * dim + d] * k[t * dim + d];
                }
                acc += (w[h] * scale) * dot.max(0.0);
            }
            s[t] = acc;
        }
        write(scores, &s)
    }

    fn fill_iota(&self, indices: &dyn Buffer, n: usize) -> Result<()> {
        let mut out = vec![0.0f32; indices.as_f32_slice()?.len().max(n)];
        for (i, dst) in out.iter_mut().enumerate().take(n) {
            *dst = i as f32;
        }
        write(indices, &out)
    }

    fn topk_indices(
        &self,
        scores: &dyn Buffer,
        indices: &dyn Buffer,
        seq: usize,
        k: usize,
    ) -> Result<()> {
        let s = read(scores)?;
        let mut order: Vec<usize> = (0..seq).collect();
        order.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap_or(std::cmp::Ordering::Equal));
        let mut out = vec![0.0f32; k];
        for i in 0..k.min(seq) {
            out[i] = order[i] as f32;
        }
        write(indices, &out)
    }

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
        let qv = read(q)?;
        let kk = read(k_cache)?;
        let vv = read(v_cache)?;
        let idx = read(indices)?;
        let mut o = vec![0.0f32; heads * dim];
        let scale = 1.0 / (dim as f32).sqrt();
        for h in 0..heads {
            let mut scores = vec![0.0f32; k];
            for i in 0..k {
                let t = idx[i] as usize;
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += qv[h * dim + d] * kk[t * dim + d];
                }
                scores[i] = dot * scale;
            }
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - m).exp();
                sum += *s;
            }
            for d in 0..dim {
                let mut acc = 0.0f32;
                for i in 0..k {
                    let t = idx[i] as usize;
                    acc += (scores[i] / sum) * vv[t * dim + d];
                }
                o[h * dim + d] = acc;
            }
        }
        write(out, &o)
    }

    fn write_row(&self, src: &dyn Buffer, cache: &dyn Buffer, row: usize, n: usize) -> Result<()> {
        let s = read(src)?;
        let mut c = read(cache)?;
        c[row * n..row * n + n].copy_from_slice(&s[..n]);
        write(cache, &c)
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
        let lg = read(logits)?;
        let b = read(bias)?;
        let mut probs = vec![0.0f32; n_expert];
        for i in 0..n_expert {
            probs[i] = 1.0 / (1.0 + (-lg[i]).exp());
        }
        let mut sel = if bias_on_logits {
            lg.clone()
        } else {
            probs.clone()
        };
        for i in 0..n_expert {
            sel[i] += b[i];
        }
        let mut order: Vec<usize> = (0..n_expert).collect();
        order.sort_by(|&a, &c| {
            sel[c]
                .partial_cmp(&sel[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut idv = vec![0.0f32; n_used];
        let mut wv = vec![0.0f32; n_used];
        let mut sum = 0.0f32;
        for i in 0..n_used {
            idv[i] = order[i] as f32;
            wv[i] = probs[order[i]];
            sum += wv[i];
        }
        if normalize {
            let sum = sum.max(6.103_515_6e-5);
            for w in &mut wv {
                *w /= sum;
            }
        }
        if scale != 0.0 && scale != 1.0 {
            for w in &mut wv {
                *w *= scale;
            }
        }
        write(ids, &idv)?;
        write(weights, &wv)
    }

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
        let idv = read(ids)?;
        let expert = idv[slot] as usize;
        self.matvec_at(kind, weights, expert * stride, x, y, rows, cols)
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
        let wv = read(weights)?;
        self.add_scaled(a, b, out, n, wv[slot])
    }

    fn pack_heads(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        heads: usize,
        src_dim: usize,
        dst_dim: usize,
    ) -> Result<()> {
        let s = read(src)?;
        let mut d = read(dst)?;
        if d.len() < heads * dst_dim {
            return Err(HalError::Shape("pack_heads destination too small".into()));
        }
        for h in 0..heads {
            d[h * dst_dim..(h + 1) * dst_dim]
                .copy_from_slice(&s[h * src_dim..h * src_dim + dst_dim]);
        }
        write(dst, &d)
    }

    fn fill_zero(&self, x: &dyn Buffer, n: usize) -> Result<()> {
        let mut v = read(x)?;
        for slot in v.iter_mut().take(n) {
            *slot = 0.0;
        }
        write(x, &v)
    }

    fn fill_streams(
        &self,
        streams: &dyn Buffer,
        x: &dyn Buffer,
        n_embd: usize,
        hc: usize,
    ) -> Result<()> {
        let xv = read(x)?;
        let mut s = vec![0.0f32; n_embd * hc];
        for h in 0..hc {
            s[h * n_embd..(h + 1) * n_embd].copy_from_slice(&xv[..n_embd]);
        }
        write(streams, &s)
    }

    fn add_scaled(
        &self,
        a: &dyn Buffer,
        b: &dyn Buffer,
        out: &dyn Buffer,
        n: usize,
        scale_b: f32,
    ) -> Result<()> {
        let av = read(a)?;
        let bv = read(b)?;
        let mut o = vec![0.0f32; n];
        for i in 0..n {
            o[i] = av[i] + scale_b * bv[i];
        }
        write(out, &o)
    }

    fn copy_slice(
        &self,
        src: &dyn Buffer,
        src_off: usize,
        dst: &dyn Buffer,
        dst_off: usize,
        n: usize,
    ) -> Result<()> {
        let s = read(src)?;
        let mut d = read(dst)?;
        d[dst_off..dst_off + n].copy_from_slice(&s[src_off..src_off + n]);
        write(dst, &d)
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
        let xv = read(x)?;
        let wv = read(weight)?;
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let base = r * cols;
            let mut ss = 0.0f32;
            for c in 0..cols {
                ss += xv[base + c] * xv[base + c];
            }
            let inv = 1.0 / (ss / cols as f32 + eps).sqrt();
            for c in 0..cols {
                out[base + c] = xv[base + c] * inv * wv[c];
            }
        }
        write(y, &out)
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
