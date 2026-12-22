use std::sync::Arc;

use redpyre_hal::{cpu_backend, ComputeBackend, Result};

use crate::model::{LoadedModel, Runtime};
use crate::sample::{argmax, softmax};

#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub max_abs_diff: f32,
    pub cosine: f32,
    pub kl_div: f32,
    pub greedy_match: bool,
    pub cpu_token: u32,
    pub other_token: u32,
    pub n_logits: usize,
}

pub fn verify_model(
    model_path: &str,
    other: Arc<dyn ComputeBackend>,
    prompt: &str,
) -> Result<VerifyReport> {
    let model_a = LoadedModel::load(model_path)?;
    let model_b = LoadedModel::load(model_path)?;
    let tokens = model_a.tokenizer.encode(prompt)?;
    let tokens = if tokens.is_empty() {
        vec![model_a.tokenizer.bos.unwrap_or(0)]
    } else {
        tokens
    };
    let max_seq = tokens.len().saturating_add(8).max(32);
    let cpu = cpu_backend();
    let mut rt_cpu = Runtime::new(cpu, model_a, max_seq)?;
    let mut rt_oth = Runtime::new(other, model_b, max_seq)?;
    let mut logits_cpu = Vec::new();
    let mut logits_oth = Vec::new();
    for &t in &tokens {
        logits_cpu = rt_cpu.forward_token(t)?;
        logits_oth = rt_oth.forward_token(t)?;
    }
    Ok(compare_logits(&logits_cpu, &logits_oth))
}

pub fn compare_logits(a: &[f32], b: &[f32]) -> VerifyReport {
    let n = a.len().min(b.len());
    let mut max_abs = 0.0f32;
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..n {
        max_abs = max_abs.max((a[i] - b[i]).abs());
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let cosine = if na == 0.0 || nb == 0.0 {
        1.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    };
    let pa = softmax(&a[..n]);
    let pb = softmax(&b[..n]);
    let mut kl = 0.0f32;
    for i in 0..n {
        if pa[i] > 0.0 {
            kl += pa[i] * (pa[i] / pb[i].max(1e-12)).ln();
        }
    }
    let cpu_token = argmax(&a[..n]);
    let other_token = argmax(&b[..n]);
    VerifyReport {
        max_abs_diff: max_abs,
        cosine,
        kl_div: kl,
        greedy_match: cpu_token == other_token,
        cpu_token,
        other_token,
        n_logits: n,
    }
}
