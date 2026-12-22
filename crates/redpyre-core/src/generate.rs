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

pub fn generate(
    backend: Arc<dyn ComputeBackend>,
    model: LoadedModel,
    req: &GenerateRequest,
) -> Result<GenerateResult> {
    let max_seq = (req.max_tokens + 64).max(model.config.n_ctx.min(4096));
    let mut rt = Runtime::new(backend, model, max_seq)?;
    let mut tokens = rt.model.tokenizer.encode(&req.prompt);
    if tokens.is_empty() {
        tokens.push(rt.model.tokenizer.bos.unwrap_or(0));
    }
    let prompt_tokens = tokens.len();
    let t0 = Instant::now();
    let mut logits = Vec::new();
    for &tok in &tokens {
        logits = rt.forward_token(tok)?;
    }
    let prefill_s = t0.elapsed().as_secs_f64().max(1e-9);
    let mut sampler = Sampler::new(req.sample.clone());
    let t1 = Instant::now();
    let mut generated = 0usize;
    for _ in 0..req.max_tokens {
        let next = sampler.sample(&logits);
        tokens.push(next);
        generated += 1;
        if Some(next) == rt.model.tokenizer.eos {
            break;
        }
        logits = rt.forward_token(next)?;
    }
    let decode_s = t1.elapsed().as_secs_f64().max(1e-9);
    let text = rt.model.tokenizer.decode(&tokens);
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
