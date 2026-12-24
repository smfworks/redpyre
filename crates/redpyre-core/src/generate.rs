use std::sync::Arc;
use std::time::Instant;

use redpyre_hal::{ComputeBackend, Result};

use crate::model::{LoadedModel, Runtime};
use crate::mtp::{MtpRuntime, MtpWeights};
use crate::sample::SampleParams;
use crate::speculative::{MtpStats, SpeculativeEngine};

#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_tokens: usize,
    pub sample: SampleParams,
}

#[derive(Debug, Clone)]
pub struct GenerateResult {
    pub text: String,
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub mtp: Option<MtpStats>,
}

impl GenerateResult {
    pub fn input_ids(&self) -> &[u32] {
        &self.tokens[..self.prompt_tokens.min(self.tokens.len())]
    }

    pub fn output_ids(&self) -> &[u32] {
        &self.tokens[self.prompt_tokens.min(self.tokens.len())..]
    }
}

pub fn generate(
    backend: Arc<dyn ComputeBackend>,
    model: LoadedModel,
    req: &GenerateRequest,
) -> Result<GenerateResult> {
    generate_mtp(backend, model, req, None, 0)
}

pub fn generate_mtp(
    backend: Arc<dyn ComputeBackend>,
    model: LoadedModel,
    req: &GenerateRequest,
    mtp_path: Option<&std::path::Path>,
    draft_tokens: usize,
) -> Result<GenerateResult> {
    let mut tokens = model.tokenizer.encode(&req.prompt)?;
    if tokens.is_empty() {
        tokens.push(model.tokenizer.bos.unwrap_or(0));
    }
    let max_seq = tokens
        .len()
        .saturating_add(req.max_tokens)
        .max(1)
        .min(model.config.n_ctx)
        .min(redpyre_hal::MAX_ATTN_CTX);
    if tokens.len() + req.max_tokens > max_seq {
        return Err(redpyre_hal::HalError::Shape(format!(
            "prompt + max_tokens exceeds context limit {max_seq}"
        )));
    }
    let rt = Runtime::new(backend.clone(), model, max_seq)?;
    let mtp = if let Some(path) = mtp_path {
        let weights = MtpWeights::load(path)?;
        Some(MtpRuntime::bind(
            &backend,
            weights,
            &rt.model,
            max_seq,
            rt.embed_handle(),
            rt.lm_head_handle(),
        )?)
    } else {
        None
    };
    let mut engine = SpeculativeEngine::new(rt, mtp, draft_tokens.max(1));
    let prompt_tokens = tokens.len();
    let t0 = Instant::now();
    let logits = engine.prefill(&tokens)?;
    let prefill_s = t0.elapsed().as_secs_f64().max(1e-9);
    let t1 = Instant::now();
    let generated_ids =
        engine.decode(logits, req.max_tokens, req.sample.clone(), |_, _| Ok(true))?;
    tokens.extend_from_slice(&generated_ids);
    let decode_s = t1.elapsed().as_secs_f64().max(1e-9);
    let generated = generated_ids.len();
    let text = engine
        .runtime
        .model
        .tokenizer
        .decode_generation(&generated_ids);
    let mtp_stats = engine.mtp.as_ref().map(|_| engine.stats.clone());
    Ok(GenerateResult {
        text,
        tokens,
        prompt_tokens,
        prefill_tok_s: prompt_tokens as f64 / prefill_s,
        decode_tok_s: generated as f64 / decode_s,
        prefill_s,
        decode_s,
        mtp: mtp_stats,
    })
}
