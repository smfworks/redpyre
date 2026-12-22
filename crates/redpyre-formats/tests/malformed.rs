use redpyre_formats::{GgufFile, SafetensorsFile};

#[test]
fn gguf_rejects_truncated_and_bad_magic() {
    assert!(GgufFile::from_bytes(b"GG").is_err());
    assert!(GgufFile::from_bytes(b"XXXX............").is_err());
}

#[test]
fn gguf_rejects_huge_tensor_count() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&u64::MAX.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    assert!(GgufFile::from_bytes(&bytes).is_err());
}

#[test]
fn gguf_rejects_overflow_dims() {
    let mut w = redpyre_formats::writer::GgufWriter::new();
    w.add_meta(
        "general.architecture",
        redpyre_formats::GgufValue::String("llama".into()),
    );
    w.add_tensor(
        "bad.weight",
        vec![u64::MAX, 4],
        redpyre_formats::GgmlType::F32,
        vec![0; 16],
    );
    let bytes = w.to_bytes().unwrap();
    assert!(GgufFile::from_bytes(&bytes).is_err());
}

#[test]
fn safetensors_rejects_truncated_header() {
    let path = std::env::temp_dir().join(format!("redpyre-bad-{}.safetensors", std::process::id()));
    std::fs::write(&path, [1u8, 2, 3]).unwrap();
    assert!(SafetensorsFile::open(&path).is_err());
    let _ = std::fs::remove_file(path);
}
