use std::sync::Arc;

use redpyre_hal::{cpu_backend, ComputeBackend, HalError, Result};

use crate::model::{LoadedModel, Runtime};
use crate::sample::{argmax, softmax};

/// Default cosine floor used by `redpyre verify` for non-CPU backends.
pub const VERIFY_MIN_COSINE: f32 = 0.99;

#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub max_abs_diff: f32,
    pub cosine: f32,
    pub kl_div: f32,
    pub greedy_match: bool,
    pub cpu_token: u32,
    pub other_token: u32,
    pub n_logits: usize,
    pub finite: bool,
    pub length_match: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct VerifyThresholds {
    pub max_abs: f32,
    pub min_cosine: f32,
    pub require_greedy: bool,
}

impl VerifyThresholds {
    /// Strict CPU self-check: identical forwards must match closely.
    pub fn cpu_self() -> Self {
        Self {
            max_abs: 1e-5,
            min_cosine: 0.999,
            require_greedy: true,
        }
    }

    /// Cross-backend gate used by the CLI (`cosine >= 0.99` and greedy match).
    pub fn cross_backend() -> Self {
        Self {
            max_abs: f32::INFINITY,
            min_cosine: VERIFY_MIN_COSINE,
            require_greedy: true,
        }
    }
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

fn all_finite(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

pub fn compare_logits(a: &[f32], b: &[f32]) -> VerifyReport {
    let length_match = a.len() == b.len();
    let finite = all_finite(a) && all_finite(b);
    let n = a.len().min(b.len());
    if !finite || n == 0 {
        return VerifyReport {
            max_abs_diff: f32::INFINITY,
            cosine: 0.0,
            kl_div: f32::INFINITY,
            greedy_match: false,
            cpu_token: 0,
            other_token: 0,
            n_logits: n,
            finite,
            length_match,
        };
    }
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
    let cosine = if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        0.0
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
        max_abs_diff: if length_match { max_abs } else { f32::INFINITY },
        cosine: if length_match { cosine } else { 0.0 },
        kl_div: kl,
        greedy_match: length_match && cpu_token == other_token,
        cpu_token,
        other_token,
        n_logits: n,
        finite,
        length_match,
    }
}

/// Reject a verification report that fails closed on NaN/Inf, length mismatch,
/// greedy drift, cosine, or max-abs thresholds.
pub fn verify_gate(report: &VerifyReport, thresholds: VerifyThresholds) -> Result<()> {
    if !report.length_match {
        return Err(HalError::Message(
            "verification gate: logit length mismatch".into(),
        ));
    }
    if !report.finite {
        return Err(HalError::Message(
            "verification gate: non-finite logits (NaN/Inf)".into(),
        ));
    }
    if thresholds.require_greedy && !report.greedy_match {
        return Err(HalError::Message(format!(
            "verification gate: greedy token mismatch cpu={} other={}",
            report.cpu_token, report.other_token
        )));
    }
    if !report.cosine.is_finite() || report.cosine < thresholds.min_cosine {
        return Err(HalError::Message(format!(
            "verification gate: cosine {} < {}",
            report.cosine, thresholds.min_cosine
        )));
    }
    if !report.max_abs_diff.is_finite() || report.max_abs_diff > thresholds.max_abs {
        return Err(HalError::Message(format!(
            "verification gate: max abs diff {} > {}",
            report.max_abs_diff, thresholds.max_abs
        )));
    }
    if !report.kl_div.is_finite() {
        return Err(HalError::Message(
            "verification gate: non-finite KL divergence".into(),
        ));
    }
    Ok(())
}
