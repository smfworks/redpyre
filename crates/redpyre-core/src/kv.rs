use redpyre_hal::{Buffer, ComputeBackend, Result};

/// Phase 1 contiguous KV cache: `[layer][k|v][max_seq, n_kv_heads, head_dim]`.
pub struct KvCache {
    pub max_seq: usize,
    pub n_layer: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub k: Vec<Box<dyn Buffer>>,
    pub v: Vec<Box<dyn Buffer>>,
    pub len: usize,
}

impl KvCache {
    pub fn new(
        backend: &dyn ComputeBackend,
        n_layer: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> Result<Self> {
        let n = max_seq * n_kv_heads * head_dim;
        let mut k = Vec::with_capacity(n_layer);
        let mut v = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            k.push(backend.alloc_f32(n)?);
            v.push(backend.alloc_f32(n)?);
        }
        Ok(Self {
            max_seq,
            n_layer,
            n_kv_heads,
            head_dim,
            k,
            v,
            len: 0,
        })
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }
}
