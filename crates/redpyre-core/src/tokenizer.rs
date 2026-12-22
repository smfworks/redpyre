use std::collections::HashMap;
use std::path::Path;

use redpyre_formats::GgufFile;

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    merges: HashMap<(String, String), usize>,
    vocab: HashMap<String, u32>,
}

impl Tokenizer {
    pub fn from_tokens(tokens: Vec<String>) -> Self {
        let mut vocab = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            vocab.insert(t.clone(), i as u32);
        }
        Self {
            tokens,
            bos: Some(1),
            eos: Some(2),
            merges: HashMap::new(),
            vocab,
        }
    }

    pub fn byte_fallback(n_vocab: usize) -> Self {
        let mut tokens = Vec::with_capacity(n_vocab);
        for i in 0..n_vocab {
            tokens.push(format!("<{i}>"));
        }
        if n_vocab > 0 {
            tokens[0] = "<unk>".into();
        }
        if n_vocab > 1 {
            tokens[1] = "<s>".into();
        }
        if n_vocab > 2 {
            tokens[2] = "</s>".into();
        }
        Self::from_tokens(tokens)
    }

    pub fn from_gguf(g: &GgufFile) -> Self {
        if let Some(arr) = g
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_string_array())
        {
            let mut tok = Self::from_tokens(arr);
            tok.bos = g
                .metadata_u64("tokenizer.ggml.bos_token_id")
                .map(|v| v as u32)
                .or(tok.bos);
            tok.eos = g
                .metadata_u64("tokenizer.ggml.eos_token_id")
                .map(|v| v as u32)
                .or(tok.eos);
            if let Some(merges) = g
                .metadata
                .get("tokenizer.ggml.merges")
                .and_then(|v| v.as_string_array())
            {
                for (i, m) in merges.iter().enumerate() {
                    let mut sp = m.splitn(2, ' ');
                    if let (Some(a), Some(b)) = (sp.next(), sp.next()) {
                        tok.merges.insert((a.to_string(), b.to_string()), i);
                    }
                }
            }
            tok
        } else {
            Self::byte_fallback(32000)
        }
    }

    pub fn from_tokenizer_json(path: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(path).ok()?;
        let v: serde_json::Value = serde_json::from_str(&text).ok()?;
        let model = v.get("model")?;
        let vocab_obj = model.get("vocab")?.as_object()?;
        let mut pairs: Vec<(String, u32)> = vocab_obj
            .iter()
            .filter_map(|(k, val)| Some((k.clone(), val.as_u64()? as u32)))
            .collect();
        pairs.sort_by_key(|(_, id)| *id);
        let n = pairs.last().map(|(_, id)| *id as usize + 1).unwrap_or(0);
        let mut tokens = vec![String::new(); n];
        for (s, id) in pairs {
            if (id as usize) < tokens.len() {
                tokens[id as usize] = s;
            }
        }
        let mut tok = Self::from_tokens(tokens);
        if let Some(merges) = model.get("merges").and_then(|m| m.as_array()) {
            for (i, m) in merges.iter().enumerate() {
                if let Some(s) = m.as_str() {
                    let mut sp = s.splitn(2, ' ');
                    if let (Some(a), Some(b)) = (sp.next(), sp.next()) {
                        tok.merges.insert((a.to_string(), b.to_string()), i);
                    }
                }
            }
        }
        Some(tok)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if self.tokens.is_empty() {
            return vec![];
        }
        // Prefer exact vocab hits, then BPE, then byte-mod fallback.
        if let Some(&id) = self.vocab.get(text) {
            return vec![id];
        }
        if !self.merges.is_empty() {
            return self.encode_bpe(text);
        }
        let mut out = Vec::new();
        if let Some(bos) = self.bos {
            if (bos as usize) < self.tokens.len() {
                out.push(bos);
            }
        }
        for ch in text.chars() {
            let s = ch.to_string();
            if let Some(&id) = self.vocab.get(&s) {
                out.push(id);
            } else {
                let id = (ch as u32) % (self.tokens.len() as u32).max(1);
                out.push(id);
            }
        }
        out
    }

    fn encode_bpe(&self, text: &str) -> Vec<u32> {
        let mut pieces: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..pieces.len().saturating_sub(1) {
                if let Some(&rank) = self.merges.get(&(pieces[i].clone(), pieces[i + 1].clone())) {
                    if best.map(|(_, r)| rank < r).unwrap_or(true) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((i, _)) = best else { break };
            let merged = format!("{}{}", pieces[i], pieces[i + 1]);
            pieces[i] = merged;
            pieces.remove(i + 1);
        }
        pieces
            .iter()
            .map(|p| self.vocab.get(p).copied().unwrap_or(0))
            .collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            if Some(id) == self.bos {
                continue;
            }
            if let Some(tok) = self.tokens.get(id as usize) {
                let piece = tok.replace('▁', " ");
                s.push_str(&piece);
            }
        }
        s
    }
}
