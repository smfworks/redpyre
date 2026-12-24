//! Lossless MTP speculative decoding with GDP / KV rollback.

use redpyre_hal::Result;

use crate::error_map::error_map;
use crate::model::Runtime;
use crate::mtp::MtpRuntime;
use crate::sample::{residual_distribution, sample_from_probs, SampleParams, Sampler};

#[derive(Debug, Clone, Default)]
pub struct MtpStats {
    pub drafted: u64,
    pub accepted: u64,
    pub steps: u64,
}

impl MtpStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }

    pub fn avg_tokens_per_step(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            (self.accepted + self.steps) as f64 / self.steps as f64
        }
    }
}

pub struct SpeculativeEngine {
    pub runtime: Runtime,
    pub mtp: Option<MtpRuntime>,
    pub draft_tokens: usize,
    pub stats: MtpStats,
}

impl SpeculativeEngine {
    pub fn new(runtime: Runtime, mtp: Option<MtpRuntime>, draft_tokens: usize) -> Self {
        Self {
            runtime,
            mtp,
            draft_tokens: draft_tokens.max(1),
            stats: MtpStats::default(),
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        self.runtime.reset();
        if let Some(m) = &mut self.mtp {
            m.reset()?;
        }
        self.stats = MtpStats::default();
        Ok(())
    }

    /// Prefill the prompt on the trunk and warm the MTP KV with prompt hiddens.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(error_map("empty prompt"));
        }
        let trace = self.runtime.forward_tokens_trace(tokens)?;
        if let Some(mtp) = &mut self.mtp {
            mtp.reset()?;
            for i in 0..tokens.len().saturating_sub(1) {
                let hidden = &trace[i].1;
                let _ = mtp.forward(
                    self.runtime.backend.as_ref(),
                    &self.runtime.model,
                    self.runtime.embed_handle(),
                    self.runtime.lm_head_handle(),
                    hidden,
                    tokens[i + 1],
                    false,
                )?;
            }
        }
        Ok(trace.last().map(|t| t.0.clone()).unwrap_or_default())
    }

    /// Decode up to `max_tokens` with optional MTP speculation.
    pub fn decode<F>(
        &mut self,
        logits: Vec<f32>,
        max_tokens: usize,
        sample: SampleParams,
        mut on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32, &str) -> Result<bool>,
    {
        let mut sampler = Sampler::new(sample.clone());
        let mut generated = Vec::new();
        let mut logits = logits;
        if self.mtp.is_none() || self.draft_tokens == 0 {
            for _ in 0..max_tokens {
                let next = sampler.sample(&logits);
                generated.push(next);
                let stop = self.runtime.model.tokenizer.is_stop(next);
                let piece = self.runtime.model.tokenizer.decode_generation(&[next]);
                if !on_token(next, &piece)? || stop {
                    break;
                }
                if generated.len() >= max_tokens {
                    break;
                }
                logits = self.runtime.forward_token(next)?;
            }
            return Ok(generated);
        }

        let mut pending = sampler.sample(&logits);
        while generated.len() < max_tokens {
            generated.push(pending);
            let stop = self.runtime.model.tokenizer.is_stop(pending);
            let piece = self.runtime.model.tokenizer.decode_generation(&[pending]);
            if !on_token(pending, &piece)? || stop || generated.len() >= max_tokens {
                break;
            }

            let k = self
                .draft_tokens
                .min(max_tokens.saturating_sub(generated.len()));
            if k == 0 {
                break;
            }
            let hidden = self.runtime.last_hidden().to_vec();
            let drafts = self.draft(pending, &hidden, k, &sample, &mut sampler)?;
            self.stats.drafted += drafts.tokens.len() as u64;
            self.stats.steps += 1;

            let mut verify = Vec::with_capacity(1 + drafts.tokens.len());
            verify.push(pending);
            verify.extend_from_slice(&drafts.tokens);
            self.runtime.snapshot_state();
            let trace = self.runtime.forward_tokens_trace(&verify)?;
            let accepted = verify_drafts(&trace, &drafts, &sample, &mut sampler)?;
            self.stats.accepted += accepted.n_accepted as u64;

            // Restore and replay the accepted prefix so GDP / KV match serial decode.
            self.runtime.rollback_state()?;
            let commit = 1 + accepted.n_accepted;
            let replay = self.runtime.forward_tokens_trace(&verify[..commit])?;
            if let Some(m) = &mut self.mtp {
                m.restore()?;
                for i in 0..commit.saturating_sub(1) {
                    let _ = m.forward(
                        self.runtime.backend.as_ref(),
                        &self.runtime.model,
                        self.runtime.embed_handle(),
                        self.runtime.lm_head_handle(),
                        &replay[i].1,
                        verify[i + 1],
                        false,
                    )?;
                }
            }

            for tok in drafts.tokens.iter().take(accepted.n_accepted) {
                if generated.len() >= max_tokens {
                    break;
                }
                generated.push(*tok);
                let stop = self.runtime.model.tokenizer.is_stop(*tok);
                let piece = self.runtime.model.tokenizer.decode_generation(&[*tok]);
                if !on_token(*tok, &piece)? || stop {
                    return Ok(generated);
                }
            }
            pending = accepted.next_token;
            logits = replay.last().map(|t| t.0.clone()).unwrap_or_default();
            let _ = logits;
        }
        Ok(generated)
    }

    fn draft(
        &mut self,
        first: u32,
        hidden: &[f32],
        k: usize,
        sample: &SampleParams,
        sampler: &mut Sampler,
    ) -> Result<Draft> {
        let mtp = self
            .mtp
            .as_mut()
            .ok_or_else(|| error_map("MTP runtime missing"))?;
        mtp.snapshot()?;
        let mut tokens = Vec::with_capacity(k);
        let mut dists = Vec::with_capacity(k);
        let mut h = hidden.to_vec();
        let mut tok = first;
        for _ in 0..k {
            let logits = mtp.forward(
                self.runtime.backend.as_ref(),
                &self.runtime.model,
                self.runtime.embed_handle(),
                self.runtime.lm_head_handle(),
                &h,
                tok,
                true,
            )?;
            let dist = sampler.distribution(&logits);
            let next = if sample.temperature <= 0.0 {
                crate::sample::argmax(&logits)
            } else {
                sample_from_probs(&dist, sampler)
            };
            tokens.push(next);
            dists.push(dist);
            h = mtp.last_hidden().to_vec();
            tok = next;
        }
        Ok(Draft { tokens, dists })
    }
}

struct Draft {
    tokens: Vec<u32>,
    dists: Vec<Vec<f32>>,
}

struct Accept {
    n_accepted: usize,
    next_token: u32,
}

fn verify_drafts(
    trace: &[(Vec<f32>, Vec<f32>)],
    drafts: &Draft,
    sample: &SampleParams,
    sampler: &mut Sampler,
) -> Result<Accept> {
    let k = drafts.tokens.len();
    if trace.len() < k {
        return Err(error_map("verification trace shorter than draft"));
    }
    let mut accepted = 0usize;
    for i in 0..k {
        let target_logits = &trace[i].0;
        let draft_tok = drafts.tokens[i];
        if sample.temperature <= 0.0 {
            if crate::sample::argmax(target_logits) == draft_tok {
                accepted += 1;
                continue;
            }
            return Ok(Accept {
                n_accepted: accepted,
                next_token: crate::sample::argmax(target_logits),
            });
        }
        let p = sampler.distribution(target_logits);
        let q = &drafts.dists[i];
        let qi = q.get(draft_tok as usize).copied().unwrap_or(0.0).max(1e-12);
        let pi = p.get(draft_tok as usize).copied().unwrap_or(0.0);
        let u = sampler.rng_f32();
        if u < (pi / qi).min(1.0) {
            accepted += 1;
            continue;
        }
        let residual = residual_distribution(&p, q);
        return Ok(Accept {
            n_accepted: accepted,
            next_token: sample_from_probs(&residual, sampler),
        });
    }
    let bonus_logits = trace
        .get(k)
        .map(|t| t.0.as_slice())
        .unwrap_or(trace.last().unwrap().0.as_slice());
    let next = sampler.sample(bonus_logits);
    Ok(Accept {
        n_accepted: accepted,
        next_token: next,
    })
}
