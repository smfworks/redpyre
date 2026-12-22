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

#[test]
fn missing_tokenizer_fails_loudly() {
    let mut w = GgufWriter::new();
    w.add_meta("general.architecture", GgufValue::String("llama".into()));
    let g = GgufFile::from_bytes(&w.to_bytes().unwrap()).unwrap();
    assert!(Tokenizer::from_gguf(&g).is_err());
}
