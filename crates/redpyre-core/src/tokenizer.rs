use std::collections::HashMap;
use std::path::Path;

use redpyre_formats::GgufFile;

use crate::error_map::error_map;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    /// GPT-2 / Qwen byte-level BPE (`tokenizer.ggml.model = gpt2`).
    ByteBpe,
    /// SentencePiece BPE or unigram (`llama`).
    SentencePiece,
    /// Fixture / explicit vocab with character pieces and no merges.
    Vocab,
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
    kind: TokenizerKind,
    merges: HashMap<(String, String), usize>,
    vocab: HashMap<String, u32>,
    scores: Vec<f32>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn from_tokens(tokens: Vec<String>) -> Self {
        let mut vocab = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            vocab.insert(t.clone(), i as u32);
        }
        let (byte_encoder, byte_decoder) = gpt2_bytes();
        Self {
            tokens,
            bos: Some(1),
            eos: Some(2),
            add_bos: true,
            kind: TokenizerKind::Vocab,
            merges: HashMap::new(),
            vocab,
            scores: Vec::new(),
            byte_encoder,
            byte_decoder,
        }
    }

    pub fn from_gguf(g: &GgufFile) -> redpyre_hal::Result<Self> {
        let arr = g
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_string_array())
            .ok_or_else(|| error_map("GGUF is missing tokenizer.ggml.tokens"))?;
        if arr.is_empty() {
            return Err(error_map("GGUF tokenizer vocab is empty"));
        }
        let mut tok = Self::from_tokens(arr);
        tok.bos = g
            .metadata_u64("tokenizer.ggml.bos_token_id")
            .map(|v| v as u32)
            .or(tok.bos);
        tok.eos = g
            .metadata_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32)
            .or(tok.eos);
        tok.add_bos = g
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_u64())
            .map(|v| v != 0)
            .unwrap_or(true);
        if let Some(scores) = g
            .metadata
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_f32_array())
        {
            tok.scores = scores;
        }
        if let Some(merges) = g
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_string_array())
        {
            for (i, m) in merges.iter().enumerate() {
                if let Some((a, b)) = split_merge(m) {
                    tok.merges.insert((a, b), i);
                }
            }
        }
        let model = g.metadata_str("tokenizer.ggml.model").unwrap_or("");
        tok.kind = if model == "gpt2" || (!tok.merges.is_empty() && model != "llama") {
            TokenizerKind::ByteBpe
        } else if model == "llama" || !tok.scores.is_empty() {
            TokenizerKind::SentencePiece
        } else if !tok.merges.is_empty() {
            TokenizerKind::ByteBpe
        } else {
            TokenizerKind::Vocab
        };
        Ok(tok)
    }

    pub fn from_tokenizer_json(path: &Path) -> redpyre_hal::Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| error_map(format!("read tokenizer.json: {e}")))?;
        let v: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| error_map(format!("parse tokenizer.json: {e}")))?;
        let model = v
            .get("model")
            .ok_or_else(|| error_map("tokenizer.json missing model"))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|x| x.as_object())
            .ok_or_else(|| error_map("tokenizer.json missing model.vocab"))?;
        let mut pairs: Vec<(String, u32)> = vocab_obj
            .iter()
            .filter_map(|(k, val)| Some((k.clone(), val.as_u64()? as u32)))
            .collect();
        if let Some(added) = v.get("added_tokens").and_then(|x| x.as_array()) {
            for item in added {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(|c| c.as_str()),
                    item.get("id").and_then(|i| i.as_u64()),
                ) {
                    pairs.push((content.to_string(), id as u32));
                }
            }
        }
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
                let pair = if let Some(s) = m.as_str() {
                    split_merge(s)
                } else if let Some(arr) = m.as_array() {
                    match (
                        arr.first().and_then(|x| x.as_str()),
                        arr.get(1).and_then(|x| x.as_str()),
                    ) {
                        (Some(a), Some(b)) => Some((a.to_string(), b.to_string())),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((a, b)) = pair {
                    tok.merges.insert((a, b), i);
                }
            }
        }
        tok.kind = if tok.merges.is_empty() {
            TokenizerKind::Vocab
        } else {
            TokenizerKind::ByteBpe
        };
        tok.add_bos = false;
        Ok(tok)
    }

    pub fn encode(&self, text: &str) -> redpyre_hal::Result<Vec<u32>> {
        if self.tokens.is_empty() {
            return Err(error_map("tokenizer vocab is empty"));
        }
        let mut out = Vec::new();
        if self.add_bos {
            if let Some(bos) = self.bos {
                if (bos as usize) < self.tokens.len() {
                    out.push(bos);
                }
            }
        }
        match self.kind {
            TokenizerKind::ByteBpe => out.extend(self.encode_byte_bpe(text)?),
            TokenizerKind::SentencePiece => out.extend(self.encode_spm(text)?),
            TokenizerKind::Vocab => out.extend(self.encode_vocab(text)?),
        }
        Ok(out)
    }

    fn encode_vocab(&self, text: &str) -> redpyre_hal::Result<Vec<u32>> {
        if let Some(&id) = self.vocab.get(text) {
            return Ok(vec![id]);
        }
        let mut out = Vec::new();
        for ch in text.chars() {
            let s = ch.to_string();
            let id = self.vocab.get(&s).copied().ok_or_else(|| {
                error_map(format!("character {ch:?} is not in the tokenizer vocab"))
            })?;
            out.push(id);
        }
        Ok(out)
    }

    fn encode_byte_bpe(&self, text: &str) -> redpyre_hal::Result<Vec<u32>> {
        let mut pieces: Vec<String> = text
            .as_bytes()
            .iter()
            .map(|&b| self.byte_encoder[b as usize].to_string())
            .collect();
        self.bpe_merge(&mut pieces);
        pieces
            .iter()
            .map(|p| {
                self.vocab
                    .get(p)
                    .copied()
                    .ok_or_else(|| error_map(format!("BPE piece {p:?} is not in the vocab")))
            })
            .collect()
    }

    fn encode_spm(&self, text: &str) -> redpyre_hal::Result<Vec<u32>> {
        let mut normalized = String::from("▁");
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push('▁');
            } else {
                normalized.push(ch);
            }
        }
        if !self.merges.is_empty() {
            let mut pieces: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();
            self.bpe_merge(&mut pieces);
            return pieces.iter().map(|p| self.spm_id(p)).collect();
        }
        // Unigram / greedy longest match, with byte fallback.
        let chars: Vec<char> = normalized.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let mut matched = None;
            for j in (i + 1..=chars.len()).rev() {
                let piece: String = chars[i..j].iter().collect();
                if let Some(&id) = self.vocab.get(&piece) {
                    matched = Some((id, j));
                    break;
                }
            }
            if let Some((id, j)) = matched {
                out.push(id);
                i = j;
            } else {
                let mut buf = [0u8; 4];
                let s = chars[i].encode_utf8(&mut buf);
                for &b in s.as_bytes() {
                    let token = format!("<0x{b:02X}>");
                    let id =
                        self.vocab.get(&token).copied().ok_or_else(|| {
                            error_map(format!("SPM byte fallback missing {token}"))
                        })?;
                    out.push(id);
                }
                i += 1;
            }
        }
        Ok(out)
    }

    fn spm_id(&self, piece: &str) -> redpyre_hal::Result<u32> {
        if let Some(&id) = self.vocab.get(piece) {
            return Ok(id);
        }
        Err(error_map(format!(
            "SPM piece {piece:?} is not in the vocab"
        )))
    }

    fn bpe_merge(&self, pieces: &mut Vec<String>) {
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
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        match self.kind {
            TokenizerKind::ByteBpe => self.decode_byte_bpe(ids),
            TokenizerKind::SentencePiece => self.decode_spm(ids),
            TokenizerKind::Vocab => self.decode_vocab(ids),
        }
    }

    fn decode_vocab(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            if Some(id) == self.bos || Some(id) == self.eos {
                continue;
            }
            if let Some(tok) = self.tokens.get(id as usize) {
                s.push_str(tok);
            }
        }
        s
    }

    fn decode_byte_bpe(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if Some(id) == self.bos || Some(id) == self.eos {
                continue;
            }
            if let Some(tok) = self.tokens.get(id as usize) {
                for ch in tok.chars() {
                    if let Some(&b) = self.byte_decoder.get(&ch) {
                        bytes.push(b);
                    } else {
                        bytes.extend(ch.to_string().into_bytes());
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn decode_spm(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if Some(id) == self.bos || Some(id) == self.eos {
                continue;
            }
            let Some(tok) = self.tokens.get(id as usize) else {
                continue;
            };
            if let Some(b) = parse_byte_token(tok) {
                bytes.push(b);
            } else {
                bytes.extend(tok.replace('▁', " ").into_bytes());
            }
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        text.strip_prefix(' ').unwrap_or(&text).to_string()
    }
}

fn split_merge(m: &str) -> Option<(String, String)> {
    let (a, b) = m.split_once(' ')?;
    Some((a.to_string(), b.to_string()))
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    let inner = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(inner, 16).ok()
}

fn gpt2_bytes() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut encoder = ['\0'; 256];
    let mut decoder = HashMap::new();
    for (b, c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(*c).unwrap_or('\u{FFFD}');
        encoder[*b as usize] = ch;
        decoder.insert(ch, *b as u8);
    }
    (encoder, decoder)
}
