use std::collections::HashMap;
use std::path::Path;

use redpyre_formats::GgufFile;

use crate::error_map::error_map;

/// GGML token types stored in `tokenizer.ggml.token_type`.
const TOKEN_TYPE_CONTROL: i64 = 3;
const TOKEN_TYPE_USER_DEFINED: i64 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    /// GPT-2 / Qwen byte-level BPE (`tokenizer.ggml.model = gpt2`).
    ByteBpe,
    /// SentencePiece BPE or unigram (`llama`).
    SentencePiece,
    /// Fixture / explicit vocab with character pieces and no merges.
    Vocab,
    /// Mistral Tekken byte-level BPE (`tokenizer.ggml.pre = tekken` / `tekken-num3`).
    Tekken { num3: bool },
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
    /// Special / added tokens matched atomically before BPE/SPM.
    specials: Vec<(String, u32)>,
    special_ids: Vec<bool>,
    // Explicit metadata only. Vocabulary spelling heuristics are insufficient for chat.
    control_ids: Vec<bool>,
    stop_ids: Vec<u32>,
}

impl Tokenizer {
    pub fn from_tokens(tokens: Vec<String>) -> Self {
        let mut vocab = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            vocab.insert(t.clone(), i as u32);
        }
        let (byte_encoder, byte_decoder) = gpt2_bytes();
        let mut tok = Self {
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
            specials: Vec::new(),
            special_ids: Vec::new(),
            control_ids: Vec::new(),
            stop_ids: Vec::new(),
        };
        tok.rebuild_specials_from_vocab();
        tok.collect_stop_ids();
        tok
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
        if let Some(types) = g
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i64_array())
        {
            tok.apply_token_types(&types);
        } else {
            tok.rebuild_specials_from_vocab();
        }
        let model = g.metadata_str("tokenizer.ggml.model").unwrap_or("");
        let pre = g.metadata_str("tokenizer.ggml.pre").unwrap_or("");
        tok.kind = if pre == "tekken-num3" || pre == "tekken" || pre == "pixtral" {
            TokenizerKind::Tekken {
                num3: pre == "tekken-num3",
            }
        } else if model == "gpt2" || (!tok.merges.is_empty() && model != "llama") {
            TokenizerKind::ByteBpe
        } else if model == "llama" || !tok.scores.is_empty() {
            TokenizerKind::SentencePiece
        } else if !tok.merges.is_empty() {
            TokenizerKind::ByteBpe
        } else {
            TokenizerKind::Vocab
        };
        tok.collect_stop_ids();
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
        let mut added_specials: Vec<(String, u32, bool)> = Vec::new();
        if let Some(added) = v.get("added_tokens").and_then(|x| x.as_array()) {
            for item in added {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(|c| c.as_str()),
                    item.get("id").and_then(|i| i.as_u64()),
                ) {
                    pairs.push((content.to_string(), id as u32));
                    let special = item
                        .get("special")
                        .and_then(|s| s.as_bool())
                        .unwrap_or(true);
                    added_specials.push((content.to_string(), id as u32, special));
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
        tok.bos = None;
        tok.eos = None;
        tok.control_ids.resize(tok.tokens.len(), false);
        for (content, id, special) in added_specials {
            tok.control_ids[id as usize] = special;
            if special || is_special_piece(&content) {
                tok.mark_special(id, &content);
            }
        }
        tok.rebuild_specials_from_vocab();
        tok.eos = tok
            .lookup_token("<|im_end|>")
            .or_else(|| tok.lookup_token("<|endoftext|>"))
            .or_else(|| tok.lookup_token("<|eot_id|>"))
            .or_else(|| tok.lookup_token("</s>"));
        tok.collect_stop_ids();
        Ok(tok)
    }

    /// Merge EOS / stop IDs from Hugging Face `config.json` / `generation_config.json`.
    pub fn ingest_hf_stop_ids(&mut self, json: &str) {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else {
            return;
        };
        if let Some(eos) = v.get("eos_token_id") {
            for id in json_token_ids(eos) {
                self.add_stop_id(id);
            }
        }
        if let Some(eos) = v.get("eos_token_ids") {
            for id in json_token_ids(eos) {
                self.add_stop_id(id);
            }
        }
        self.collect_stop_ids();
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stop_ids.contains(&id)
    }

    pub fn stop_ids(&self) -> &[u32] {
        &self.stop_ids
    }

    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.vocab.get(piece).copied()
    }

    /// Encode text without treating control pieces as atomic special tokens.
    pub fn encode_raw(&self, text: &str) -> redpyre_hal::Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        match self.kind {
            TokenizerKind::ByteBpe => self.encode_byte_bpe(text),
            TokenizerKind::SentencePiece => self.encode_spm(text),
            TokenizerKind::Vocab => self.encode_vocab(text),
            TokenizerKind::Tekken { num3 } => self.encode_tekken(text, num3),
        }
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
        for piece in self.split_specials(text) {
            match piece {
                TextPiece::Special(id) => out.push(id),
                TextPiece::Raw(span) => {
                    if span.is_empty() {
                        continue;
                    }
                    match self.kind {
                        TokenizerKind::ByteBpe => out.extend(self.encode_byte_bpe(span)?),
                        TokenizerKind::SentencePiece => out.extend(self.encode_spm(span)?),
                        TokenizerKind::Vocab => out.extend(self.encode_vocab(span)?),
                        TokenizerKind::Tekken { num3 } => {
                            out.extend(self.encode_tekken(span, num3)?)
                        }
                    }
                }
            }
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

    fn encode_tekken(&self, text: &str, num3: bool) -> redpyre_hal::Result<Vec<u32>> {
        let mut out = Vec::new();
        for piece in tekken_pretokenize(text, num3) {
            let encoded: String = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_encoder[b as usize])
                .collect();
            // llama.cpp ignore_merges: emit a vocab hit for the whole pretoken.
            if let Some(&id) = self.vocab.get(&encoded) {
                out.push(id);
                continue;
            }
            out.extend(self.encode_byte_bpe(&piece)?);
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
        self.decode_with_specials(ids, false)
    }

    /// Decode generated tokens, keeping control pieces such as `[THINK]` but
    /// omitting BOS/EOS stop ids.
    pub fn decode_generation(&self, ids: &[u32]) -> String {
        let kept: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&id| Some(id) != self.bos && !self.is_stop(id))
            .collect();
        self.decode_with_specials(&kept, true)
    }

    pub fn decode_with_specials(&self, ids: &[u32], keep_specials: bool) -> String {
        match self.kind {
            TokenizerKind::ByteBpe | TokenizerKind::Tekken { .. } => {
                self.decode_bytes(ids, keep_specials)
            }
            TokenizerKind::SentencePiece => self.decode_spm(ids, keep_specials),
            TokenizerKind::Vocab => self.decode_vocab(ids, keep_specials),
        }
    }

    fn skip_id(&self, id: u32, keep_specials: bool) -> bool {
        if Some(id) == self.bos {
            return true;
        }
        if self.is_stop(id) {
            return !keep_specials;
        }
        if !keep_specials && self.special_ids.get(id as usize).copied().unwrap_or(false) {
            return true;
        }
        false
    }

    fn decode_vocab(&self, ids: &[u32], keep_specials: bool) -> String {
        let mut s = String::new();
        for &id in ids {
            if self.skip_id(id, keep_specials) {
                continue;
            }
            if let Some(tok) = self.tokens.get(id as usize) {
                s.push_str(tok);
            }
        }
        s
    }

    fn append_bytes(&self, id: u32, bytes: &mut Vec<u8>) {
        let Some(tok) = self.tokens.get(id as usize) else {
            return;
        };
        match self.kind {
            TokenizerKind::SentencePiece => {
                if let Some(b) = parse_byte_token(tok) {
                    bytes.push(b);
                } else {
                    bytes.extend(tok.replace('▁', " ").as_bytes());
                }
            }
            TokenizerKind::Vocab => bytes.extend(tok.as_bytes()),
            _ if self.special_ids[id as usize] => bytes.extend(tok.as_bytes()),
            _ => {
                for ch in tok.chars() {
                    if let Some(&b) = self.byte_decoder.get(&ch) {
                        bytes.push(b);
                    } else {
                        bytes.extend(ch.encode_utf8(&mut [0; 4]).as_bytes());
                    }
                }
            }
        }
    }

    fn decode_bytes(&self, ids: &[u32], keep_specials: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if !self.skip_id(id, keep_specials) {
                self.append_bytes(id, &mut bytes);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn decode_spm(&self, ids: &[u32], keep_specials: bool) -> String {
        let text = self.decode_bytes(ids, keep_specials);
        text.strip_prefix(' ').unwrap_or(&text).to_string()
    }

    fn apply_token_types(&mut self, types: &[i64]) {
        self.special_ids = vec![false; self.tokens.len()];
        for (i, ty) in types.iter().enumerate() {
            if i >= self.tokens.len() {
                break;
            }
            if *ty == TOKEN_TYPE_CONTROL || *ty == TOKEN_TYPE_USER_DEFINED {
                self.special_ids[i] = true;
            }
        }
        self.control_ids.clone_from(&self.special_ids);
        self.rebuild_specials_from_vocab();
    }

    pub(crate) fn control_piece(&self, id: u32) -> Option<&str> {
        if self.control_ids.get(id as usize).copied()? {
            self.tokens.get(id as usize).map(String::as_str)
        } else {
            None
        }
    }

    fn rebuild_specials_from_vocab(&mut self) {
        if self.special_ids.len() != self.tokens.len() {
            self.special_ids = vec![false; self.tokens.len()];
        }
        for (i, tok) in self.tokens.iter().enumerate() {
            if is_special_piece(tok) {
                self.special_ids[i] = true;
            }
        }
        let mut specials: Vec<(String, u32)> = self
            .tokens
            .iter()
            .enumerate()
            .filter(|(i, tok)| {
                !tok.is_empty()
                    && (self.special_ids.get(*i).copied().unwrap_or(false) || is_special_piece(tok))
            })
            .map(|(i, tok)| (tok.clone(), i as u32))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        specials.dedup_by(|a, b| a.0 == b.0);
        self.specials = specials;
    }

    fn mark_special(&mut self, id: u32, content: &str) {
        if self.special_ids.len() != self.tokens.len() {
            self.special_ids = vec![false; self.tokens.len()];
        }
        if let Some(slot) = self.special_ids.get_mut(id as usize) {
            *slot = true;
        }
        if (id as usize) < self.tokens.len() && self.tokens[id as usize].is_empty() {
            self.tokens[id as usize] = content.to_string();
            self.vocab.insert(content.to_string(), id);
        }
    }

    fn collect_stop_ids(&mut self) {
        let mut ids = self.stop_ids.clone();
        if let Some(eos) = self.eos {
            ids.push(eos);
        }
        for name in [
            "<|im_end|>",
            "<|eot_id|>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "</s>",
            "<|eom_id|>",
        ] {
            if let Some(id) = self.lookup_token(name) {
                ids.push(id);
            }
        }
        ids.retain(|&id| (id as usize) < self.tokens.len());
        ids.sort_unstable();
        ids.dedup();
        self.stop_ids = ids;
        if self.eos.is_none() {
            self.eos = self.stop_ids.first().copied();
        }
    }

    fn add_stop_id(&mut self, id: u32) {
        if (id as usize) < self.tokens.len() && !self.stop_ids.contains(&id) {
            self.stop_ids.push(id);
        }
        if self.eos.is_none() {
            self.eos = Some(id);
        }
    }

    fn lookup_token(&self, name: &str) -> Option<u32> {
        self.vocab.get(name).copied()
    }

    fn split_specials<'a>(&self, text: &'a str) -> Vec<TextPiece<'a>> {
        if self.specials.is_empty() || text.is_empty() {
            return vec![TextPiece::Raw(text)];
        }
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        let mut raw_start = 0usize;
        while i < bytes.len() {
            let mut matched: Option<(usize, u32)> = None;
            for (piece, id) in &self.specials {
                let p = piece.as_bytes();
                if i + p.len() <= bytes.len() && &bytes[i..i + p.len()] == p {
                    matched = Some((p.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                if raw_start < i {
                    out.push(TextPiece::Raw(&text[raw_start..i]));
                }
                out.push(TextPiece::Special(id));
                i += len;
                raw_start = i;
            } else {
                // Advance by a full UTF-8 character so Raw slices stay valid.
                let ch_len = text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                i += ch_len;
            }
        }
        if raw_start < text.len() {
            out.push(TextPiece::Raw(&text[raw_start..]));
        }
        out
    }
}

enum TextPiece<'a> {
    Special(u32),
    Raw(&'a str),
}

/// Hold an incomplete UTF-8 suffix across accepted tokens. Invalid byte
/// sequences retain the usual lossy rendering, but cannot authorize a call.
#[derive(Default)]
pub(crate) struct GenerationDecoder {
    pending: Vec<u8>,
    started: bool,
}

impl GenerationDecoder {
    pub(crate) fn push(&mut self, tok: &Tokenizer, id: u32, last: bool) -> (String, bool) {
        if Some(id) != tok.bos && !tok.is_stop(id) {
            tok.append_bytes(id, &mut self.pending);
        }
        let mut end = self.pending.len();
        let mut valid = true;
        let mut offset = 0;
        while let Err(err) = std::str::from_utf8(&self.pending[offset..]) {
            offset += err.valid_up_to();
            if let Some(n) = err.error_len() {
                valid = false;
                offset += n;
            } else {
                if last {
                    valid = false;
                } else {
                    end = offset;
                }
                break;
            }
        }
        let mut text = String::from_utf8_lossy(&self.pending[..end]).into_owned();
        self.pending.drain(..end);
        if !self.started && !text.is_empty() {
            self.started = true;
            if tok.kind == TokenizerKind::SentencePiece && text.starts_with(' ') {
                text.remove(0);
            }
        }
        (text, valid)
    }
}

fn is_special_piece(tok: &str) -> bool {
    if tok.is_empty() {
        return false;
    }
    if tok.starts_with("<|") && tok.ends_with("|>") {
        return true;
    }
    if tok.starts_with('[') && tok.ends_with(']') && tok.len() > 2 {
        return true;
    }
    matches!(
        tok,
        "<s>" | "</s>" | "<unk>" | "<pad>" | "<mask>" | "<|endoftext|>"
    )
}

fn json_token_ids(v: &serde_json::Value) -> Vec<u32> {
    if let Some(n) = v.as_u64() {
        return vec![n as u32];
    }
    if let Some(arr) = v.as_array() {
        return arr
            .iter()
            .filter_map(|x| x.as_u64().map(|n| n as u32))
            .collect();
    }
    Vec::new()
}

fn split_merge(m: &str) -> Option<(String, String)> {
    let (a, b) = m.split_once(' ')?;
    Some((a.to_string(), b.to_string()))
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    let inner = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(inner, 16).ok()
}

/// Tekken / tekken-num3 pretokenizer matching llama.cpp `llama-vocab.cpp`.
fn tekken_pretokenize(text: &str, num3: bool) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if let Some(n) = match_tekken_words(&chars, i) {
            out.push(chars[i..i + n].iter().collect());
            i += n;
            continue;
        }
        if chars[i].is_numeric() {
            let n = match_tekken_number(&chars, i, num3);
            out.push(chars[i..i + n].iter().collect());
            i += n;
            continue;
        }
        if let Some(n) = match_tekken_punct(&chars, i) {
            out.push(chars[i..i + n].iter().collect());
            i += n;
            continue;
        }
        if chars[i].is_whitespace() {
            let n = match_tekken_spaces(&chars, i);
            out.push(chars[i..i + n].iter().collect());
            i += n;
            continue;
        }
        out.push(chars[i].to_string());
        i += 1;
    }
    out
}

fn is_upper_class(c: char) -> bool {
    c.is_uppercase() || (!c.is_lowercase() && c.is_alphabetic()) || is_mark(c)
}

fn is_lower_class(c: char) -> bool {
    c.is_lowercase() || (!c.is_uppercase() && c.is_alphabetic() && !c.is_numeric()) || is_mark(c)
}

fn is_mark(c: char) -> bool {
    matches!(c, '\u{0300}'..='\u{036F}' | '\u{1AB0}'..='\u{1AFF}' | '\u{1DC0}'..='\u{1DFF}' | '\u{20D0}'..='\u{20FF}' | '\u{FE20}'..='\u{FE2F}')
}

fn is_letter_or_number(c: char) -> bool {
    c.is_alphabetic() || c.is_numeric() || is_mark(c)
}

fn match_tekken_words(chars: &[char], i: usize) -> Option<usize> {
    let start = i;
    let mut j = i;
    if j < chars.len() && chars[j] != '\r' && chars[j] != '\n' && !is_letter_or_number(chars[j]) {
        j += 1;
    }
    let after_prefix = j;
    while j < chars.len() && is_upper_class(chars[j]) {
        j += 1;
    }
    let mut l = 0usize;
    while j < chars.len() && is_lower_class(chars[j]) {
        j += 1;
        l += 1;
    }
    if l > 0 {
        return Some(j - start);
    }
    // second alternative: prefix + upper+ + lower*
    j = after_prefix;
    let mut u = 0usize;
    while j < chars.len() && is_upper_class(chars[j]) {
        j += 1;
        u += 1;
    }
    while j < chars.len() && is_lower_class(chars[j]) {
        j += 1;
    }
    if u > 0 {
        Some(j - start)
    } else {
        None
    }
}

fn match_tekken_number(chars: &[char], i: usize, num3: bool) -> usize {
    let mut n = 0usize;
    while i + n < chars.len() && chars[i + n].is_numeric() {
        n += 1;
    }
    if !num3 {
        return 1;
    }
    // right-aligned groups of 3: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
    let rem = n % 3;
    if rem == 0 {
        3.min(n)
    } else {
        rem
    }
}

fn match_tekken_punct(chars: &[char], i: usize) -> Option<usize> {
    let mut j = i;
    if j < chars.len() && chars[j] == ' ' {
        j += 1;
    }
    let start_body = j;
    while j < chars.len() && !chars[j].is_whitespace() && !is_letter_or_number(chars[j]) {
        j += 1;
    }
    if j == start_body {
        return None;
    }
    while j < chars.len() && (chars[j] == '\r' || chars[j] == '\n' || chars[j] == '/') {
        j += 1;
    }
    Some(j - i)
}

fn match_tekken_spaces(chars: &[char], i: usize) -> usize {
    // \s*[\r\n]+ | \s+(?!\S) | \s+
    let mut j = i;
    while j < chars.len() && chars[j].is_whitespace() && chars[j] != '\r' && chars[j] != '\n' {
        j += 1;
    }
    if j < chars.len() && (chars[j] == '\r' || chars[j] == '\n') {
        while j < chars.len() && (chars[j] == '\r' || chars[j] == '\n') {
            j += 1;
        }
        return j - i;
    }
    let mut k = i;
    while k < chars.len() && chars[k].is_whitespace() {
        k += 1;
    }
    if k < chars.len() && k > i + 1 {
        // \s+(?!\S) keeps the last space with the following token
        return k - i - 1;
    }
    (k - i).max(1)
}

pub fn gpt2_bytes_for_fixture() -> ([char; 256], HashMap<char, u8>) {
    gpt2_bytes()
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
