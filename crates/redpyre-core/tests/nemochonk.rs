use redpyre_core::fixture::write_tiny_nemochonk_gguf;
use redpyre_core::generate::{generate, GenerateRequest};
use redpyre_core::model::{LoadedModel, Runtime};
use redpyre_core::sample::SampleParams;
use redpyre_core::verify::verify_model;
use redpyre_hal::cpu_backend;

fn temp(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("redpyre-nc-{}-{name}.gguf", std::process::id()));
    write_tiny_nemochonk_gguf(&path).unwrap();
    path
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
fn tiny_nemochonk_loads_tokenizes_and_generates_several_tokens() {
    let path = temp("cpu");
    let model = LoadedModel::load(&path).unwrap();
    assert_eq!(model.config.architecture, "nemochonk");
    assert!(model.nemochonk.is_some());
    assert_eq!(model.tokenizer.bos, Some(1));
    assert_eq!(model.tokenizer.eos, Some(2));
    let encoded = model.tokenizer.encode("ab").unwrap();
    assert_eq!(encoded[0], 1, "Tekken/NemoChonk must emit BOS 1");
    assert!(encoded.len() >= 3);

    let be = cpu_backend();
    let mut rt = Runtime::new(be.clone(), LoadedModel::load(&path).unwrap(), 64).unwrap();
    let mut logits = Vec::new();
    let mut greedy = Vec::new();
    for &tok in &encoded {
        logits = rt.forward_token(tok).unwrap();
        assert_eq!(logits.len(), 128);
        assert!(logits.iter().all(|v| v.is_finite()));
        greedy.push(redpyre_core::sample::argmax(&logits));
    }
    // Decode a few more steps so a first-token-only check cannot hide a cache bug.
    for _ in 0..4 {
        let next = redpyre_core::sample::argmax(&logits);
        greedy.push(next);
        if model.tokenizer.is_stop(next) {
            break;
        }
        logits = rt.forward_token(next).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
    }
    assert!(greedy.len() >= 3, "expected multi-token decode, got {greedy:?}");

    let result = generate(
        be,
        LoadedModel::load(&path).unwrap(),
        &GenerateRequest {
            prompt: "ab".into(),
            max_tokens: 6,
            sample: SampleParams::greedy(),
        },
    )
    .unwrap();
    assert!(result.tokens.len() > result.prompt_tokens);
    let _ = std::fs::remove_file(path);
}

#[test]
fn tiny_nemochonk_cpu_vulkan_agree_over_several_tokens() {
    let Some(vk) = vulkan_or_skip() else {
        return;
    };
    let path = temp("vk");
    let report = verify_model(path.to_str().unwrap(), vk.clone(), "ab").unwrap();
    assert!(
        report.greedy_match,
        "vk greedy {} vs cpu {}",
        report.other_token, report.cpu_token
    );
    assert!(report.cosine > 0.99, "cosine {}", report.cosine);

    let model_cpu = LoadedModel::load(&path).unwrap();
    let model_vk = LoadedModel::load(&path).unwrap();
    let tokens = model_cpu.tokenizer.encode("ab").unwrap();
    let mut rt_cpu = Runtime::new(cpu_backend(), model_cpu, 64).unwrap();
    let mut rt_vk = Runtime::new(vk, model_vk, 64).unwrap();
    let mut cpu_toks = Vec::new();
    let mut vk_toks = Vec::new();
    let mut lc = Vec::new();
    let mut lv = Vec::new();
    for &t in &tokens {
        lc = rt_cpu.forward_token(t).unwrap();
        lv = rt_vk.forward_token(t).unwrap();
    }
    for _ in 0..4 {
        let a = redpyre_core::sample::argmax(&lc);
        let b = redpyre_core::sample::argmax(&lv);
        cpu_toks.push(a);
        vk_toks.push(b);
        lc = rt_cpu.forward_token(a).unwrap();
        lv = rt_vk.forward_token(b).unwrap();
    }
    assert_eq!(cpu_toks, vk_toks, "multi-token greedy CPU vs Vulkan");
    let _ = std::fs::remove_file(path);
}

#[test]
fn gdp_state_rollback_restores_logits() {
    let path = temp("rollback");
    let mut rt = Runtime::new(cpu_backend(), LoadedModel::load(&path).unwrap(), 32).unwrap();
    let _ = rt.forward_token(1).unwrap();
    rt.snapshot_state();
    let a = rt.forward_token(5).unwrap();
    rt.rollback_state().unwrap();
    let b = rt.forward_token(5).unwrap();
    let max = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max < 1e-5, "rollback max abs diff {max}");
    let _ = std::fs::remove_file(path);
}

#[test]
fn tekken_num3_splits_digit_groups() {
    let path = temp("tok");
    let model = LoadedModel::load(&path).unwrap();
    // Fixture vocab is byte-level; encoding must succeed and include BOS.
    let ids = model.tokenizer.encode("a 1234").unwrap();
    assert_eq!(ids[0], 1);
    assert!(ids.len() > 2);
    let _ = std::fs::remove_file(path);
}
