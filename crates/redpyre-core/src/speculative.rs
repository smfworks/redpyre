//! Lossless MTP speculative decoding with GDP / KV rollback.

use redpyre_hal::{HalError, Result};

use crate::config::ArchKind;
use crate::error_map::error_map;
use crate::model::Runtime;
use crate::mtp::MtpRuntime;
use crate::sample::{residual_distribution, sample_from_probs, SampleParams, Sampler};

// The Vulkan submission budget counts dispatches, not work within a dispatch.
// Keep short prompts in one pass. For long prompts, cap both the number of
// rows and rows * max_kv scanned by the sparse attention indexer / top-k.
const SINGLE_BATCH_TOKENS: usize = 3072;
const MAX_PREFILL_ROWS: usize = 512;
const MAX_SCORE_CELLS: usize = 2 * 1024 * 1024;

fn long_prefill_rows(start: usize, limit: usize) -> usize {
    (MAX_SCORE_CELLS / (start + limit)).clamp(1, limit)
}

#[derive(Debug, Clone, Default)]
pub struct MtpStats {
    pub drafted: u64,
    pub accepted: u64,
    pub steps: u64,
    pub zero_accepts: u64,
    pub partial_accepts: u64,
    pub full_accepts: u64,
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
        self.runtime.reset()?;
        if let Some(m) = &mut self.mtp {
            m.reset()?;
        }
        self.stats = MtpStats::default();
        Ok(())
    }

    pub fn mtp_cache_len(&self) -> Option<usize> {
        self.mtp.as_ref().map(|m| m.cache_len())
    }

    /// Prefill the prompt on the trunk and warm the MTP KV with prompt hiddens.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(error_map("empty prompt"));
        }
        let split = tokens.len() > SINGLE_BATCH_TOKENS
            && self.runtime.model.config.kind == ArchKind::NemoChonk
            && self.runtime.backend.info().backend == "vk";
        self.prefill_batches(tokens, split.then_some(MAX_PREFILL_ROWS))
    }

    fn prefill_batches(&mut self, tokens: &[u32], row_limit: Option<usize>) -> Result<Vec<f32>> {
        if row_limit.is_some() {
            // Reject a bad tail before advancing either cache.
            if tokens.len() > self.runtime.kv.max_seq.saturating_sub(self.runtime.kv.len) {
                return Err(HalError::Shape("context overflow".into()));
            }
            let vocab = self.runtime.model.config.n_vocab.max(1);
            if tokens.iter().any(|&t| t as usize >= vocab) {
                return Err(HalError::Shape(
                    "prefill token id is outside the vocabulary".into(),
                ));
            }
        }
        let mut offset = 0;
        loop {
            let end = if let Some(limit) = row_limit {
                (offset + long_prefill_rows(self.runtime.kv.len, limit)).min(tokens.len())
            } else {
                tokens.len()
            };
            // The logits readback also flushes and waits for this batch on Vulkan.
            let logits = self.runtime.prefill(&tokens[offset..end])?;
            if let Some(mtp) = &mut self.mtp {
                if offset == 0 {
                    mtp.reset()?;
                }
                let n = self.runtime.materialize_batch_hiddens()?;
                // Pair h[i] with token[i+1] before the next trunk batch reuses
                // the hidden buffer. Only the IDs for priming overlap.
                let prime = &tokens[offset..(end + 1).min(tokens.len())];
                if n < end - offset {
                    return Err(error_map("MTP prime index exceeds prompt batch"));
                }
                mtp.prime_hidden_tokens(
                    self.runtime.backend.as_ref(),
                    &self.runtime.model,
                    self.runtime.embed_handle(),
                    self.runtime.batch_hidden_buffer()?,
                    prime,
                )?;
            }
            if end == tokens.len() {
                return Ok(logits);
            }
            offset = end;
        }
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
        self.decode_with_controls(logits, max_tokens, sample, |id, text, _, _| {
            on_token(id, text)
        })
    }

    pub(crate) fn decode_with_controls<F>(
        &mut self,
        logits: Vec<f32>,
        max_tokens: usize,
        sample: SampleParams,
        mut emit: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32, &str, Option<&str>, bool) -> Result<bool>,
    {
        let mut decoder = crate::tokenizer::GenerationDecoder::default();
        let mut on_token = |tok: &crate::Tokenizer, id, count| {
            let (text, valid) = decoder.push(tok, id, count == max_tokens || tok.is_stop(id));
            emit(id, &text, tok.control_piece(id), valid)
        };
        let mut sampler = Sampler::new(sample.clone());
        let mut generated = Vec::new();
        let mut logits = logits;
        if self.mtp.is_none() || self.draft_tokens == 0 {
            for _ in 0..max_tokens {
                let next = sampler.sample(&logits);
                generated.push(next);
                let stop = self.runtime.model.tokenizer.is_stop(next);
                if !on_token(&self.runtime.model.tokenizer, next, generated.len())? || stop {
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
            if !on_token(&self.runtime.model.tokenizer, pending, generated.len())?
                || stop
                || generated.len() >= max_tokens
            {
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
            self.runtime.begin_verify_checkpoints(verify.len())?;
            let trace = self.runtime.forward_tokens_trace(&verify)?;
            let accepted = verify_drafts(&trace, &drafts, &sample, &mut sampler)?;
            self.stats.accepted += accepted.n_accepted as u64;
            if accepted.n_accepted == 0 {
                self.stats.zero_accepts += 1;
            } else if accepted.n_accepted == drafts.tokens.len() {
                self.stats.full_accepts += 1;
            } else {
                self.stats.partial_accepts += 1;
            }

            // Restore the recurrent checkpoint for the accepted prefix. Full,
            // partial, and zero acceptance all skip the second trunk pass.
            let hiddens: Vec<Vec<f32>> = trace.iter().map(|t| t.1.clone()).collect();
            self.runtime
                .commit_verify_prefix(accepted.n_accepted, hiddens[accepted.n_accepted].clone())?;
            self.sync_mtp(&hidden, pending, &verify, &hiddens, accepted.n_accepted)?;

            for tok in drafts.tokens.iter().take(accepted.n_accepted) {
                if generated.len() >= max_tokens {
                    break;
                }
                generated.push(*tok);
                let stop = self.runtime.model.tokenizer.is_stop(*tok);
                if !on_token(&self.runtime.model.tokenizer, *tok, generated.len())? || stop {
                    return Ok(generated);
                }
            }
            pending = accepted.next_token;
        }
        Ok(generated)
    }

    /// Run one verification step with caller-supplied draft tokens. Used by tests
    /// to force zero, partial, and full acceptance.
    pub fn verify_forced_drafts(
        &mut self,
        pending: u32,
        draft_tokens: Vec<u32>,
        sample: SampleParams,
    ) -> Result<usize> {
        let mut sampler = Sampler::new(sample.clone());
        if let Some(mtp) = &mut self.mtp {
            mtp.snapshot()?;
        }
        let hidden = self.runtime.last_hidden().to_vec();
        let mut dists = Vec::with_capacity(draft_tokens.len());
        for _ in &draft_tokens {
            dists.push(Vec::new());
        }
        let drafts = Draft {
            tokens: draft_tokens,
            dists,
        };
        self.stats.drafted += drafts.tokens.len() as u64;
        self.stats.steps += 1;
        let mut verify = Vec::with_capacity(1 + drafts.tokens.len());
        verify.push(pending);
        verify.extend_from_slice(&drafts.tokens);
        self.runtime.begin_verify_checkpoints(verify.len())?;
        let trace = self.runtime.forward_tokens_trace(&verify)?;
        let accepted = verify_drafts(&trace, &drafts, &sample, &mut sampler)?;
        self.stats.accepted += accepted.n_accepted as u64;
        if accepted.n_accepted == 0 {
            self.stats.zero_accepts += 1;
        } else if accepted.n_accepted == drafts.tokens.len() {
            self.stats.full_accepts += 1;
        } else {
            self.stats.partial_accepts += 1;
        }
        let hiddens: Vec<Vec<f32>> = trace.iter().map(|t| t.1.clone()).collect();
        self.runtime
            .commit_verify_prefix(accepted.n_accepted, hiddens[accepted.n_accepted].clone())?;
        self.sync_mtp(&hidden, pending, &verify, &hiddens, accepted.n_accepted)?;
        Ok(accepted.n_accepted)
    }

    fn sync_mtp(
        &mut self,
        hidden_before: &[f32],
        pending: u32,
        verify: &[u32],
        hiddens: &[Vec<f32>],
        accepted: usize,
    ) -> Result<()> {
        let Some(mtp) = &mut self.mtp else {
            return Ok(());
        };
        mtp.restore()?;
        mtp.forward(
            self.runtime.backend.as_ref(),
            &self.runtime.model,
            self.runtime.embed_handle(),
            self.runtime.lm_head_handle(),
            hidden_before,
            pending,
            false,
        )?;
        for i in 0..accepted {
            mtp.forward(
                self.runtime.backend.as_ref(),
                &self.runtime.model,
                self.runtime.embed_handle(),
                self.runtime.lm_head_handle(),
                &hiddens[i],
                verify[i + 1],
                false,
            )?;
        }
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{write_tiny_nemochonk_gguf, write_tiny_nemochonk_mtp_gguf};
    use crate::mtp::MtpWeights;
    use crate::LoadedModel;
    use redpyre_hal::cpu_backend;

    #[test]
    fn long_prefill_bounds_attention_work() {
        for len in [SINGLE_BATCH_TOKENS + 1, 10_306, 65_535] {
            let mut start = 0;
            while start < len {
                let rows = long_prefill_rows(start, MAX_PREFILL_ROWS).min(len - start);
                assert!((1..=512).contains(&rows));
                start += rows;
                assert!(rows * start <= MAX_SCORE_CELLS);
            }
        }
    }

    #[test]
    fn split_prefill_preserves_trunk_and_draft_state() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base.gguf");
        let draft = dir.path().join("draft.gguf");
        write_tiny_nemochonk_gguf(&base).unwrap();
        write_tiny_nemochonk_mtp_gguf(&draft).unwrap();
        let backend = cpu_backend();
        let rt = Runtime::new(backend.clone(), LoadedModel::load(&base).unwrap(), 64).unwrap();
        let mtp = MtpRuntime::bind(
            &backend,
            MtpWeights::load(&draft).unwrap(),
            &rt.model,
            64,
            rt.embed_handle(),
            rt.lm_head_handle(),
        )
        .unwrap();
        let mut engine = SpeculativeEngine::new(rt, Some(mtp), 3);
        let tokens: Vec<_> = (3..20).collect();
        let draft_logits = |engine: &mut SpeculativeEngine| {
            let rt = &engine.runtime;
            engine
                .mtp
                .as_mut()
                .unwrap()
                .forward(
                    backend.as_ref(),
                    &rt.model,
                    rt.embed_handle(),
                    rt.lm_head_handle(),
                    rt.last_hidden(),
                    42,
                    true,
                )
                .unwrap()
        };
        let expected = engine.prefill(&tokens).unwrap();
        let hidden = engine.runtime.last_hidden().to_vec();
        let draft_expected = draft_logits(&mut engine);
        engine.reset().unwrap();
        let mut invalid = tokens.clone();
        *invalid.last_mut().unwrap() = u32::MAX;
        assert!(engine.prefill_batches(&invalid, Some(8)).is_err());
        assert!(engine.prefill_batches(&[1; 65], Some(8)).is_err());
        assert_eq!(engine.runtime.kv.len, 0);
        assert_eq!(engine.mtp_cache_len(), Some(0));

        // Cover a single-token tail, a partial batch, and exact boundaries.
        for limit in [8, 6, 1] {
            engine.reset().unwrap();
            let actual = engine.prefill_batches(&tokens, Some(limit)).unwrap();
            assert_eq!(engine.runtime.kv.len, tokens.len());
            assert_eq!(engine.mtp_cache_len(), Some(tokens.len() - 1));
            assert_eq!(actual, expected);
            assert_eq!(engine.runtime.last_hidden(), hidden);
            assert_eq!(draft_logits(&mut engine), draft_expected);
        }

        engine.mtp = None;
        engine.reset().unwrap();
        assert_eq!(engine.prefill_batches(&tokens, Some(8)).unwrap(), expected);
    }
}
