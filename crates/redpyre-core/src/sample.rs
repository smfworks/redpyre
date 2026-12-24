use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[derive(Debug, Clone)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 1,
        }
    }
}

impl SampleParams {
    pub fn greedy() -> Self {
        Self::default()
    }
}

pub struct Sampler {
    params: SampleParams,
    rng: ChaCha8Rng,
}

impl Sampler {
    pub fn new(params: SampleParams) -> Self {
        let rng = ChaCha8Rng::seed_from_u64(params.seed);
        Self { params, rng }
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        if self.params.temperature <= 0.0 {
            return argmax(logits);
        }
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if self.params.top_k > 0 && self.params.top_k < idx.len() {
            idx.truncate(self.params.top_k);
        }
        let temp = self.params.temperature.max(1e-5);
        let max = logits[idx[0]];
        let mut probs: Vec<f32> = idx
            .iter()
            .map(|&i| ((logits[i] - max) / temp).exp())
            .collect();
        let sum: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum.max(1e-12);
        }
        if self.params.top_p < 1.0 {
            let mut cum = 0.0;
            let mut cut = probs.len();
            for (i, p) in probs.iter().enumerate() {
                cum += *p;
                if cum >= self.params.top_p {
                    cut = i + 1;
                    break;
                }
            }
            idx.truncate(cut);
            probs.truncate(cut);
            let s: f32 = probs.iter().sum();
            for p in &mut probs {
                *p /= s.max(1e-12);
            }
        }
        if self.params.min_p > 0.0 && !probs.is_empty() {
            let thresh = self.params.min_p * probs[0];
            let mut cut = probs.len();
            for (i, p) in probs.iter().enumerate() {
                if *p < thresh {
                    cut = i.max(1);
                    break;
                }
            }
            idx.truncate(cut);
            probs.truncate(cut);
            let s: f32 = probs.iter().sum();
            for p in &mut probs {
                *p /= s.max(1e-12);
            }
        }
        let r: f32 = self.rng.gen();
        sample_indexed(&idx, &probs, r)
    }

    pub fn rng_f32(&mut self) -> f32 {
        self.rng.gen()
    }

    /// Dense sampling distribution after temperature / top-k / top-p / min-p.
    pub fn distribution(&self, logits: &[f32]) -> Vec<f32> {
        sampling_distribution(logits, &self.params)
    }
}

/// Convert logits into the same truncated distribution used by [`Sampler::sample`].
pub fn sampling_distribution(logits: &[f32], params: &SampleParams) -> Vec<f32> {
    let n = logits.len();
    let mut out = vec![0.0f32; n];
    if n == 0 {
        return out;
    }
    if params.temperature <= 0.0 {
        out[argmax(logits) as usize] = 1.0;
        return out;
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if params.top_k > 0 && params.top_k < idx.len() {
        idx.truncate(params.top_k);
    }
    let temp = params.temperature.max(1e-5);
    let max = logits[idx[0]];
    let mut probs: Vec<f32> = idx
        .iter()
        .map(|&i| ((logits[i] - max) / temp).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum.max(1e-12);
    }
    if params.top_p < 1.0 {
        let mut cum = 0.0;
        let mut cut = probs.len();
        for (i, p) in probs.iter().enumerate() {
            cum += *p;
            if cum >= params.top_p {
                cut = i + 1;
                break;
            }
        }
        idx.truncate(cut);
        probs.truncate(cut);
        let s: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= s.max(1e-12);
        }
    }
    if params.min_p > 0.0 && !probs.is_empty() {
        let thresh = params.min_p * probs[0];
        let mut cut = probs.len();
        for (i, p) in probs.iter().enumerate() {
            if *p < thresh {
                cut = i.max(1);
                break;
            }
        }
        idx.truncate(cut);
        probs.truncate(cut);
        let s: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= s.max(1e-12);
        }
    }
    for (i, p) in idx.iter().zip(probs.iter()) {
        out[*i] = *p;
    }
    out
}

pub fn sample_from_probs(probs: &[f32], rng: &mut Sampler) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let idx: Vec<usize> = (0..probs.len()).collect();
    sample_indexed(&idx, probs, rng.rng_f32())
}

fn sample_indexed(idx: &[usize], probs: &[f32], r: f32) -> u32 {
    let mut acc = 0.0;
    let mut last_pos = None;
    for (i, p) in probs.iter().enumerate() {
        if *p > 0.0 {
            last_pos = Some(i);
            acc += *p;
            if r < acc {
                return idx[i] as u32;
            }
        }
    }
    idx[last_pos.unwrap_or(0)] as u32
}

/// Leviathan et al. residual distribution `norm(max(p - q, 0))`.
pub fn residual_distribution(p: &[f32], q: &[f32]) -> Vec<f32> {
    let n = p.len().min(q.len());
    let mut r = vec![0.0f32; p.len()];
    let mut sum = 0.0f32;
    for i in 0..n {
        let v = (p[i] - q[i]).max(0.0);
        r[i] = v;
        sum += v;
    }
    if sum <= 1e-12 {
        return p.to_vec();
    }
    for v in &mut r {
        *v /= sum;
    }
    r
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = p.iter().sum();
    for x in &mut p {
        *x /= s.max(1e-12);
    }
    p
}
