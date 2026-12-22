use std::sync::Arc;
use std::time::Instant;

use redpyre_hal::{ComputeBackend, Result};

use crate::model::{LoadedModel, Runtime};
use crate::sample::{SampleParams, Sampler};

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
    let mut rt = Runtime::new(backend, model, max_seq)?;
    let prompt_tokens = tokens.len();
    let t0 = Instant::now();
    let mut logits = Vec::new();
    for (i, &tok) in tokens.iter().enumerate() {
        // Prefill keeps every prompt token on the device and reads logits only
        // after the last prompt token. GDP state stays recurrent on the GPU.
        let last = i + 1 == tokens.len();
        logits = rt.forward_token_ex(tok, last)?;
    }
    let prefill_s = t0.elapsed().as_secs_f64().max(1e-9);
    let mut sampler = Sampler::new(req.sample.clone());
    let t1 = Instant::now();
    let mut generated = 0usize;
    for _ in 0..req.max_tokens {
        let next = sampler.sample(&logits);
        tokens.push(next);
        generated += 1;
        if rt.model.tokenizer.is_stop(next) {
            break;
        }
        logits = rt.forward_token(next)?;
    }
    let decode_s = t1.elapsed().as_secs_f64().max(1e-9);
    let generated_ids = &tokens[prompt_tokens.min(tokens.len())..];
    let text = rt.model.tokenizer.decode_generation(generated_ids);
    Ok(GenerateResult {
        text,
        tokens,
        prompt_tokens,
        prefill_tok_s: prompt_tokens as f64 / prefill_s,
        decode_tok_s: generated as f64 / decode_s,
        prefill_s,
        decode_s,
    })
}
