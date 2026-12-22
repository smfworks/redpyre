use redpyre_core::tokenizer::{Tokenizer, TokenizerKind};
use redpyre_formats::writer::GgufWriter;
use redpyre_formats::{GgufFile, GgufValue};

#[test]
fn vocab_round_trip_fixture_chars() {
    let tok = Tokenizer::from_tokens(vec![
        "<unk>".into(),
        "<s>".into(),
        "</s>".into(),
        "a".into(),
        "b".into(),
    ]);
    let ids = tok.encode("ab").unwrap();
    assert_eq!(ids[0], 1); // BOS
    assert_eq!(tok.decode(&ids), "ab");
}

#[test]
fn byte_bpe_round_trip_known_ids() {
    // Minimal GPT-2-style vocab: bytes mapped through the GPT-2 alphabet plus one merge.
    let mut w = GgufWriter::new();
    w.add_meta("tokenizer.ggml.model", GgufValue::String("gpt2".into()));
    w.add_meta(
        "tokenizer.ggml.tokens",
        GgufValue::Array(vec![
            GgufValue::String("<unk>".into()),
            GgufValue::String("<s>".into()),
            GgufValue::String("</s>".into()),
            GgufValue::String("h".into()),
            GgufValue::String("i".into()),
            GgufValue::String("hi".into()),
        ]),
    );
    w.add_meta(
        "tokenizer.ggml.merges",
        GgufValue::Array(vec![GgufValue::String("h i".into())]),
    );
    w.add_meta("tokenizer.ggml.bos_token_id", GgufValue::U32(1));
    w.add_meta("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));
    let g = GgufFile::from_bytes(&w.to_bytes().unwrap()).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("hi").unwrap();
    assert_eq!(ids, vec![1, 5]);
    assert_eq!(tok.decode(&ids), "hi");
    let _ = TokenizerKind::ByteBpe;
}

#[test]
fn sentencepiece_round_trip_and_byte_fallback() {
    let mut w = GgufWriter::new();
    w.add_meta("tokenizer.ggml.model", GgufValue::String("llama".into()));
    let mut tokens = vec![
        GgufValue::String("<unk>".into()),
        GgufValue::String("<s>".into()),
        GgufValue::String("</s>".into()),
        GgufValue::String("▁hello".into()),
    ];
    for b in 0..256u32 {
        tokens.push(GgufValue::String(format!("<0x{b:02X}>")));
    }
    w.add_meta("tokenizer.ggml.tokens", GgufValue::Array(tokens));
    w.add_meta("tokenizer.ggml.bos_token_id", GgufValue::U32(1));
    let g = GgufFile::from_bytes(&w.to_bytes().unwrap()).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("hello").unwrap();
    assert_eq!(tok.decode(&ids), "hello");
}

fn gpt2_byte_token(b: u8) -> String {
    let mut bs: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs = bs.clone();
    let mut n = 0u32;
    for x in 0..256u32 {
        if !bs.contains(&x) {
            bs.push(x);
            cs.push(256 + n);
            n += 1;
        }
    }
    let idx = bs.iter().position(|&v| v == u32::from(b)).unwrap();
    char::from_u32(cs[idx]).unwrap().to_string()
}

#[test]
fn chat_special_tokens_encode_as_single_ids() {
    let mut tokens = vec![
        GgufValue::String("<unk>".into()),
        GgufValue::String("<s>".into()),
        GgufValue::String("</s>".into()),
        GgufValue::String("<|im_start|>".into()),
        GgufValue::String("<|im_end|>".into()),
        GgufValue::String("<|endoftext|>".into()),
    ];
    let mut types = vec![
        GgufValue::I32(3),
        GgufValue::I32(3),
        GgufValue::I32(3),
        GgufValue::I32(3),
        GgufValue::I32(3),
        GgufValue::I32(3),
    ];
    for b in 0..256u32 {
        tokens.push(GgufValue::String(gpt2_byte_token(b as u8)));
        types.push(GgufValue::I32(1));
    }
    let mut w = GgufWriter::new();
    w.add_meta("tokenizer.ggml.model", GgufValue::String("gpt2".into()));
    w.add_meta("tokenizer.ggml.tokens", GgufValue::Array(tokens));
    w.add_meta("tokenizer.ggml.token_type", GgufValue::Array(types));
    w.add_meta("tokenizer.ggml.bos_token_id", GgufValue::U32(1));
    w.add_meta("tokenizer.ggml.eos_token_id", GgufValue::U32(4));
    w.add_meta("tokenizer.ggml.add_bos_token", GgufValue::Bool(false));
    let g = GgufFile::from_bytes(&w.to_bytes().unwrap()).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("<|im_start|>user\nHi<|im_end|>\n").unwrap();
    assert_eq!(ids[0], 3, "im_start must be a single token, got {ids:?}");
    assert!(
        ids.contains(&4),
        "im_end must appear as its vocab id, got {ids:?}"
    );
    assert_eq!(ids.iter().filter(|&&id| id == 3).count(), 1);
    assert_eq!(ids.iter().filter(|&&id| id == 4).count(), 1);
    assert!(tok.is_stop(4));
    assert!(tok.is_stop(2) || tok.stop_ids().contains(&4));
}

#[test]
fn tokenizer_json_added_tokens_are_atomic() {
    let dir = std::env::temp_dir().join(format!("redpyre-tokjson-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".into(), serde_json::json!(0));
    for b in 0..256u32 {
        vocab.insert(gpt2_byte_token(b as u8), serde_json::json!(b + 1));
    }
    let doc = serde_json::json!({
        "added_tokens": [
            {"id": 300, "content": "<|im_start|>", "special": true},
            {"id": 301, "content": "<|im_end|>", "special": true}
        ],
            "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": ["t t"]
        }
    });
    let path = dir.join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
    let tok = Tokenizer::from_tokenizer_json(&path).unwrap();
    let ids = tok.encode("<|im_start|>user\nHi<|im_end|>\n").unwrap();
    assert_eq!(ids[0], 300);
    assert!(ids.contains(&301), "{ids:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn missing_tokenizer_fails_loudly() {
    let mut w = GgufWriter::new();
    w.add_meta("general.architecture", GgufValue::String("llama".into()));
    let g = GgufFile::from_bytes(&w.to_bytes().unwrap()).unwrap();
    assert!(Tokenizer::from_gguf(&g).is_err());
}
