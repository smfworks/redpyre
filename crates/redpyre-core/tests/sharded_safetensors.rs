use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use redpyre_core::model::{LoadedModel, Runtime};
use redpyre_formats::writer::write_safetensors;
use redpyre_hal::cpu_backend;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("redpyre-shard-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn ramp(n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|i| ((i % 7) as f32 - 3.0) * scale).collect()
}

fn ones(n: usize) -> Vec<f32> {
    vec![1.0; n]
}

fn write_tiny_hf_tokenizer(dir: &Path) {
    let mut vocab = serde_json::Map::new();
    for i in 0..8 {
        vocab.insert(format!("t{i}"), serde_json::json!(i));
    }
    let doc = serde_json::json!({
        "added_tokens": [],
        "model": { "type": "BPE", "vocab": vocab, "merges": [] }
    });
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&doc).unwrap(),
    )
    .unwrap();
}

fn tensor(
    map: &mut BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
    name: &str,
    shape: Vec<usize>,
    vals: Vec<f32>,
) {
    map.insert(name.into(), ("F32".into(), shape, f32_bytes(&vals)));
}

fn write_sharded_tiny_llama(dir: &Path) {
    let n_embd = 8usize;
    let n_head = 2usize;
    let n_ff = 16usize;
    let vocab = 8usize;
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&serde_json::json!({
            "model_type": "llama",
            "hidden_size": n_embd,
            "num_hidden_layers": 1,
            "num_attention_heads": n_head,
            "num_key_value_heads": n_head,
            "intermediate_size": n_ff,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "eos_token_id": [2, 3]
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        serde_json::to_vec(&serde_json::json!({ "eos_token_id": 2 })).unwrap(),
    )
    .unwrap();
    write_tiny_hf_tokenizer(dir);

    let mut shard1 = BTreeMap::new();
    tensor(
        &mut shard1,
        "model.embed_tokens.weight",
        vec![vocab, n_embd],
        ramp(vocab * n_embd, 0.05),
    );
    tensor(
        &mut shard1,
        "model.layers.0.input_layernorm.weight",
        vec![n_embd],
        ones(n_embd),
    );
    tensor(
        &mut shard1,
        "model.layers.0.self_attn.q_proj.weight",
        vec![n_embd, n_embd],
        ramp(n_embd * n_embd, 0.04),
    );
    tensor(
        &mut shard1,
        "model.layers.0.self_attn.k_proj.weight",
        vec![n_embd, n_embd],
        ramp(n_embd * n_embd, 0.03),
    );
    tensor(
        &mut shard1,
        "model.layers.0.self_attn.v_proj.weight",
        vec![n_embd, n_embd],
        ramp(n_embd * n_embd, 0.02),
    );
    tensor(
        &mut shard1,
        "model.layers.0.self_attn.o_proj.weight",
        vec![n_embd, n_embd],
        ramp(n_embd * n_embd, 0.02),
    );

    let mut shard2 = BTreeMap::new();
    tensor(
        &mut shard2,
        "model.layers.0.post_attention_layernorm.weight",
        vec![n_embd],
        ones(n_embd),
    );
    tensor(
        &mut shard2,
        "model.layers.0.mlp.gate_proj.weight",
        vec![n_ff, n_embd],
        ramp(n_ff * n_embd, 0.03),
    );
    tensor(
        &mut shard2,
        "model.layers.0.mlp.up_proj.weight",
        vec![n_ff, n_embd],
        ramp(n_ff * n_embd, 0.03),
    );
    tensor(
        &mut shard2,
        "model.layers.0.mlp.down_proj.weight",
        vec![n_embd, n_ff],
        ramp(n_embd * n_ff, 0.03),
    );
    tensor(&mut shard2, "model.norm.weight", vec![n_embd], ones(n_embd));
    tensor(
        &mut shard2,
        "lm_head.weight",
        vec![vocab, n_embd],
        ramp(vocab * n_embd, 0.05),
    );

    std::fs::write(
        dir.join("model-00001-of-00002.safetensors"),
        write_safetensors(&shard1),
    )
    .unwrap();
    std::fs::write(
        dir.join("model-00002-of-00002.safetensors"),
        write_safetensors(&shard2),
    )
    .unwrap();

    let mut weight_map = serde_json::Map::new();
    for name in shard1.keys() {
        weight_map.insert(
            name.clone(),
            serde_json::json!("model-00001-of-00002.safetensors"),
        );
    }
    for name in shard2.keys() {
        weight_map.insert(
            name.clone(),
            serde_json::json!("model-00002-of-00002.safetensors"),
        );
    }
    let index = serde_json::json!({
        "metadata": { "total_size": 0 },
        "weight_map": weight_map
    });
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();
}

fn vulkan_or_skip() -> Option<std::sync::Arc<dyn redpyre_hal::ComputeBackend>> {
    match redpyre_core::backend_from_name("vk") {
        Ok(vk) => Some(vk),
        Err(err) => {
            if std::env::var("REDPYRE_REQUIRE_VULKAN").ok().as_deref() == Some("1") {
                panic!("REDPYRE_REQUIRE_VULKAN=1 but Vulkan is unavailable: {err}");
            }
            None
        }
    }
}

#[test]
fn sharded_safetensors_loads_and_forwards_cpu_and_vulkan() {
    let dir = temp_dir("ok");
    write_sharded_tiny_llama(&dir);
    let model = LoadedModel::load(&dir).unwrap();
    assert_eq!(model.config.n_layer, 1);
    assert!(model.tokenizer.is_stop(2));
    assert!(model.tokenizer.is_stop(3));
    let mut rt = Runtime::new(cpu_backend(), LoadedModel::load(&dir).unwrap(), 16).unwrap();
    let logits = rt.forward_token(1).unwrap();
    assert_eq!(logits.len(), 8);
    assert!(logits.iter().all(|v| v.is_finite()));
    drop(rt);

    if let Some(vk) = vulkan_or_skip() {
        let mut rt = Runtime::new(vk, LoadedModel::load(&dir).unwrap(), 16).unwrap();
        let vk_logits = rt.forward_token(1).unwrap();
        assert!(vk_logits.iter().all(|v| v.is_finite()));
        let max = logits
            .iter()
            .zip(vk_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max < 1e-3, "cpu vs vk max abs diff {max}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sharded_safetensors_rejects_parent_dir_in_weight_map() {
    let dir = temp_dir("trav");
    write_sharded_tiny_llama(&dir);
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"../model-00001-of-00002.safetensors"}}"#,
    )
    .unwrap();
    let err = match LoadedModel::load(&dir) {
        Err(e) => e,
        Ok(_) => panic!("expected path-traversal rejection"),
    };
    let msg = err.to_string();
    assert!(
        msg.contains("path traversal") || msg.contains("rejected"),
        "{msg}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
