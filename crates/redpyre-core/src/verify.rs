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

/// N-gram length of the repetition-loop gate.
pub const LOOP_NGRAM: usize = 12;
/// A loop is reported once any single n-gram occurs this many times.
pub const LOOP_MIN_REPEATS: usize = 3;
/// Default number of greedy tokens `redpyre verify` generates for the loop gate.
pub const LOOP_GATE_MAX_TOKENS: usize = 96;

/// An n-gram that occurred at least `min_repeats` times.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramLoop {
    /// Start offsets of the occurrences counted, ascending. The last entry is
    /// the occurrence that reached the threshold.
    pub positions: Vec<usize>,
}

impl NgramLoop {
    pub fn count(&self) -> usize {
        self.positions.len()
    }

    /// Start offset of the first occurrence.
    pub fn first(&self) -> usize {
        self.positions.first().copied().unwrap_or(0)
    }
}

/// Return the first `n`-gram that occurs at least `min_repeats` times.
///
/// Every window is counted (stride 1), so overlapping repeats count too, and
/// the scan stops at the occurrence that reaches `min_repeats`. Sequences
/// shorter than `n` items can never loop. `n == 0` or `min_repeats == 0`
/// disables detection and returns `None`.
pub fn find_ngram_loop<T: std::hash::Hash + Eq>(
    tokens: &[T],
    n: usize,
    min_repeats: usize,
) -> Option<NgramLoop> {
    if n == 0 || min_repeats == 0 || tokens.len() < n {
        return None;
    }
    let mut seen: std::collections::HashMap<&[T], Vec<usize>> = std::collections::HashMap::new();
    for start in 0..=tokens.len() - n {
        let positions = seen.entry(&tokens[start..start + n]).or_default();
        positions.push(start);
        if positions.len() >= min_repeats {
            return Some(NgramLoop {
                positions: positions.clone(),
            });
        }
    }
    None
}

/// 12-gram loop gate over generated token ids (`n = 12`, `min_repeats = 3`).
pub fn find_token_loop(tokens: &[u32]) -> Option<NgramLoop> {
    find_ngram_loop(tokens, LOOP_NGRAM, LOOP_MIN_REPEATS)
}

/// 12-gram loop gate over whitespace-separated text tokens.
pub fn find_text_loop(text: &str) -> Option<NgramLoop> {
    let words: Vec<&str> = text.split_whitespace().collect();
    find_ngram_loop(&words, LOOP_NGRAM, LOOP_MIN_REPEATS)
}

/// Greedy-decode up to `max_tokens` tokens on `backend` and return the
/// generated token ids (prompt ids excluded). Used by the `verify` loop gate.
pub fn greedy_generated_ids(
    model_path: &str,
    backend: Arc<dyn ComputeBackend>,
    prompt: &str,
    max_tokens: usize,
) -> Result<Vec<u32>> {
    let model = LoadedModel::load(model_path)?;
    let result = crate::generate::generate(
        backend,
        model,
        &crate::generate::GenerateRequest {
            prompt: prompt.to_string(),
            max_tokens,
            sample: crate::sample::SampleParams::greedy(),
        },
    )?;
    Ok(result.output_ids().to_vec())
}

#[cfg(test)]
mod loop_gate_tests {
    use super::*;

    #[test]
    fn fewer_than_fourteen_identical_tokens_never_loop() {
        // Three 12-token windows need at least 14 tokens.
        for len in 0..14 {
            assert!(find_token_loop(&[7; 14][..len]).is_none(), "len {len}");
        }
    }

    #[test]
    fn fourteen_identical_tokens_overlap_and_fail() {
        let hit = find_token_loop(&[7; 14]).expect("overlapping repeat");
        assert_eq!(hit.count(), 3);
        assert_eq!(hit.positions, vec![0, 1, 2]);
    }

    #[test]
    fn exact_twelve_gram_repeated_three_times_fails() {
        let gram: Vec<u32> = (0..12).collect();
        let mut twice = gram.clone();
        twice.extend(&gram);
        assert!(find_token_loop(&twice).is_none(), "two repeats pass");
        let mut thrice = twice.clone();
        thrice.extend(&gram);
        let hit = find_token_loop(&thrice).expect("three repeats fail");
        assert_eq!(hit.positions, vec![0, 12, 24]);
        assert_eq!(&thrice[hit.first()..hit.first() + LOOP_NGRAM], &gram[..]);
    }

    #[test]
    fn eleven_token_period_needs_three_full_periods_plus_window() {
        // With period 11, a 12-gram recurs every 11 tokens: offsets 0, 11, 22.
        // The third occurrence ends at token 34.
        let seq: Vec<u32> = (0..64).map(|i| i % 11).collect();
        assert!(find_token_loop(&seq[..33]).is_none(), "33 tokens");
        let hit = find_token_loop(&seq[..34]).expect("34 tokens");
        assert_eq!(hit.positions, vec![0, 11, 22]);
    }

    #[test]
    fn normal_non_looping_sequence_passes() {
        let seq: Vec<u32> = (0..512).collect();
        assert!(find_token_loop(&seq).is_none());
    }

    #[test]
    fn separated_repeats_count() {
        let gram: Vec<u32> = (100..112).collect();
        let mut seq = gram.clone();
        seq.extend([1, 2, 3]);
        seq.extend(&gram);
        seq.extend([4, 5]);
        assert!(find_token_loop(&seq).is_none());
        seq.extend(&gram);
        let hit = find_token_loop(&seq).expect("third separated repeat");
        assert_eq!(hit.positions, vec![0, 15, 29]);
    }

    #[test]
    fn whitespace_text_gate_matches_token_semantics() {
        let sentence = "the quick brown fox jumps over the lazy dog again and again ";
        assert!(find_text_loop(&sentence.repeat(2)).is_none());
        let hit = find_text_loop(&sentence.repeat(3)).expect("text loop");
        assert_eq!(hit.positions, vec![0, 12, 24]);
        // Runs of spaces, tabs, and newlines are single separators.
        let spaced = sentence.repeat(3).replace(' ', " \n\t ");
        assert_eq!(find_text_loop(&spaced), Some(hit));
        assert!(find_text_loop("a a a a a a a a a a a").is_none());
    }

    #[test]
    fn zero_parameters_disable_detection() {
        assert!(find_ngram_loop(&[1u32, 1, 1], 0, 3).is_none());
        assert!(find_ngram_loop(&[1u32, 1, 1], 1, 0).is_none());
    }
}
