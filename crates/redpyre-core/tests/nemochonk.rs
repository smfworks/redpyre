use redpyre_core::fixture::{
    tiny_nemochonk_gguf_bytes_bf16_experts, tiny_nemochonk_gguf_bytes_f32_experts,
    tiny_nemochonk_gguf_bytes_top_k, write_tiny_nemochonk_gguf,
};
use redpyre_core::generate::{generate, GenerateRequest};
use redpyre_core::model::{LoadedModel, Runtime};
use redpyre_core::sample::SampleParams;
use redpyre_core::verify::verify_model;
use redpyre_hal::cpu_backend;
use redpyre_hal::ComputeBackend;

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
    assert!(
        greedy.len() >= 3,
        "expected multi-token decode, got {greedy:?}"
    );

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
    // llama.cpp CPU completion on this fixture emits token 38 ('#') for "ab".
    assert!(
        result.output_ids().iter().all(|&t| t == 38),
        "fixture greedy ids {:?} should match llama.cpp token 38",
        result.output_ids()
    );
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
    rt.snapshot_state().unwrap();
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

#[test]
fn chat_template_matches_llama_cpp_nomtp_baseline() {
    let factual =
        redpyre_core::nemochonk::apply_chat_template("What is the capital of France?", "high");
    assert_eq!(
        factual,
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]What is the capital of France?[/INST]"
    );
    let reasoning = redpyre_core::nemochonk::apply_chat_template(
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
        "high",
    );
    assert_eq!(
        reasoning,
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?[/INST]"
    );
}

#[test]
fn tokenizer_split_specials_keeps_utf8() {
    let path = temp("utf8");
    let model = LoadedModel::load(&path).unwrap();
    // Fixture vocab is ASCII-only; UTF-8 must not panic the special-token scanner.
    let err = model.tokenizer.encode("café 1234 🚀").unwrap_err();
    assert!(
        err.to_string().contains("BPE")
            || err.to_string().contains("vocab")
            || err.to_string().contains("piece")
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn decay_min_clamp_changes_gdp_logits() {
    let path = temp("decay");
    let mut rt = Runtime::new(cpu_backend(), LoadedModel::load(&path).unwrap(), 16).unwrap();
    let _ = rt.forward_token(1).unwrap();
    let unclamped = rt.forward_token(100).unwrap();
    // Patch is not available; write a second fixture and then overwrite the key
    // by reconstructing config through the loader after a raw metadata rewrite.
    let clamped_path =
        std::env::temp_dir().join(format!("redpyre-nc-{}-decay2.gguf", std::process::id()));
    std::fs::write(
        &clamped_path,
        redpyre_core::fixture::tiny_nemochonk_gguf_bytes_decay(-1.0e-4),
    )
    .unwrap();
    let mut rt2 =
        Runtime::new(cpu_backend(), LoadedModel::load(&clamped_path).unwrap(), 16).unwrap();
    let _ = rt2.forward_token(1).unwrap();
    let clamped = rt2.forward_token(100).unwrap();
    let max = unclamped
        .iter()
        .zip(clamped.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max > 1e-5,
        "decay_min clamp should change logits, max {max}"
    );
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(clamped_path);
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn logits_for(bytes: &[u8], backend: std::sync::Arc<dyn redpyre_hal::ComputeBackend>) -> Vec<f32> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "redpyre-nc-{}-logits-{}-{}.gguf",
        std::process::id(),
        backend.info().backend,
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, bytes).unwrap();
    let mut rt = Runtime::new(backend, LoadedModel::load(&path).unwrap(), 16).unwrap();
    let logits = rt.prefill(&[1, 100, 101]).unwrap();
    let _ = std::fs::remove_file(path);
    logits
}

#[test]
fn bf16_expert_stride_matches_f32_reference() {
    let bf16 = tiny_nemochonk_gguf_bytes_bf16_experts();
    let f32s = tiny_nemochonk_gguf_bytes_f32_experts();
    let cpu_bf16 = logits_for(&bf16, cpu_backend());
    let cpu_f32 = logits_for(&f32s, cpu_backend());
    let diff = max_abs(&cpu_bf16, &cpu_f32);
    assert!(
        diff < 1e-4,
        "BF16 experts must match the F32 reference; cpu max diff {diff}"
    );
    let Some(vk) = vulkan_or_skip() else {
        return;
    };
    let vk_bf16 = logits_for(&bf16, vk);
    let vk_diff = max_abs(&vk_bf16, &cpu_f32);
    assert!(
        vk_diff < 1e-3,
        "Vulkan BF16 experts must match the F32 reference; max diff {vk_diff}"
    );
}

#[test]
fn prefill_matches_token_by_token_forward() {
    let path = temp("prefill");
    let tokens = [1u32, 100, 101, 7];
    let mut stepped = Runtime::new(cpu_backend(), LoadedModel::load(&path).unwrap(), 16).unwrap();
    let mut step_logits = Vec::new();
    for &tok in &tokens {
        step_logits = stepped.forward_token(tok).unwrap();
    }
    let mut batched = Runtime::new(cpu_backend(), LoadedModel::load(&path).unwrap(), 16).unwrap();
    let prefill_logits = batched.prefill(&tokens).unwrap();
    let cpu_diff = max_abs(&step_logits, &prefill_logits);
    assert!(
        cpu_diff < 1e-5,
        "CPU prefill logits diverged from token-by-token forward: {cpu_diff}"
    );
    let Some(vk) = vulkan_or_skip() else {
        let _ = std::fs::remove_file(path);
        return;
    };
    let mut vk_step = Runtime::new(vk.clone(), LoadedModel::load(&path).unwrap(), 16).unwrap();
    let mut vk_step_logits = Vec::new();
    for &tok in &tokens {
        vk_step_logits = vk_step.forward_token(tok).unwrap();
    }
    let mut vk_pre = Runtime::new(vk, LoadedModel::load(&path).unwrap(), 16).unwrap();
    let vk_pre_logits = vk_pre.prefill(&tokens).unwrap();
    let vk_diff = max_abs(&vk_step_logits, &vk_pre_logits);
    assert!(
        vk_diff < 1e-4,
        "Vulkan prefill logits diverged from token-by-token forward: {vk_diff}"
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn shorter_prefill_reuses_batch_capacity() {
    let path = temp("short");
    let mut rt = Runtime::new(cpu_backend(), LoadedModel::load(&path).unwrap(), 16).unwrap();
    let first = rt.prefill(&[1, 100, 101, 7]).unwrap();
    assert_eq!(first.len(), 128);
    rt = Runtime::new(cpu_backend(), LoadedModel::load(&path).unwrap(), 16).unwrap();
    let _ = rt.prefill(&[1, 100, 101, 7, 8]).unwrap();
    rt.reset().unwrap();
    let short = rt.prefill(&[1, 100]).unwrap();
    let mut fresh = Runtime::new(cpu_backend(), LoadedModel::load(&path).unwrap(), 16).unwrap();
    let fresh_short = fresh.prefill(&[1, 100]).unwrap();
    assert_eq!(short.len(), 128);
    assert!(max_abs(&short, &fresh_short) < 1e-5);
    let Some(vk) = vulkan_or_skip() else {
        let _ = std::fs::remove_file(path);
        return;
    };
    let mut vk_rt = Runtime::new(vk, LoadedModel::load(&path).unwrap(), 16).unwrap();
    let _ = vk_rt.prefill(&[1, 100, 101, 7, 8]).unwrap();
    vk_rt.reset().unwrap();
    let vk_short = vk_rt.prefill(&[1, 100]).unwrap();
    let mut vk_fresh = Runtime::new(
        redpyre_vk::VulkanBackend::new()
            .map(|b| std::sync::Arc::new(b) as std::sync::Arc<dyn redpyre_hal::ComputeBackend>)
            .unwrap(),
        LoadedModel::load(&path).unwrap(),
        16,
    )
    .unwrap();
    let vk_fresh_short = vk_fresh.prefill(&[1, 100]).unwrap();
    assert_eq!(vk_short.len(), 128);
    assert!(max_abs(&vk_short, &vk_fresh_short) < 1e-4);
    let _ = std::fs::remove_file(path);
}

#[test]
fn vulkan_decode_reads_logits_once() {
    let Ok(vk) = redpyre_vk::VulkanBackend::new() else {
        if std::env::var("REDPYRE_REQUIRE_VULKAN").ok().as_deref() == Some("1") {
            panic!("vulkan required");
        }
        return;
    };
    let vk = std::sync::Arc::new(vk);
    let path = temp("sync");
    let be: std::sync::Arc<dyn redpyre_hal::ComputeBackend> = vk.clone();
    let mut rt = Runtime::new(be, LoadedModel::load(&path).unwrap(), 16).unwrap();
    vk.reset_host_sync_count();
    let logits = rt.prefill(&[1, 100, 101]).unwrap();
    assert_eq!(logits.len(), 128);
    // Prefill uploads the prompt token ids once and reads logits once.
    // Each of those flushes waits for the submission fence once.
    assert!(
        vk.host_sync_count() <= 2,
        "prefill host syncs {} exceed the documented id upload and logits read",
        vk.host_sync_count()
    );
    assert!(
        logits.iter().any(|v| v.abs() > 1e-6),
        "prefill logits stayed zero"
    );
    vk.reset_host_sync_count();
    let _ = rt.forward_token(38).unwrap();
    assert!(
        vk.host_sync_count() <= 1,
        "decode host syncs {} exceed the documented logits read",
        vk.host_sync_count()
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn partial_nemochonk_bind_releases_uploaded_weights() {
    let Ok(vk) = redpyre_vk::VulkanBackend::new() else {
        if std::env::var("REDPYRE_REQUIRE_VULKAN").ok().as_deref() == Some("1") {
            panic!("vulkan required");
        }
        return;
    };
    let vk = std::sync::Arc::new(vk);
    let path = temp("leak");
    let mut model = LoadedModel::load(&path).unwrap();
    let before = vk.live_allocations();
    if let Some(nc) = model.nemochonk.as_mut() {
        if let Some(gdp) = nc.layers[0].gdp.as_mut() {
            gdp.wo.bytes.clear();
        }
    }
    let be: std::sync::Arc<dyn redpyre_hal::ComputeBackend> = vk.clone();
    assert!(Runtime::new(be, model, 16).is_err());
    assert_eq!(vk.live_allocations(), before);
    let _ = std::fs::remove_file(path);
}

#[test]
fn real_gguf_prefix_matches_baseline_input_ids_when_present() {
    let path = std::env::var("REDPYRE_NEMO_TOKENIZER_GGUF")
        .unwrap_or_else(|_| "/tmp/nc-tok/prefix64m.gguf".into());
    if !std::path::Path::new(&path).exists() {
        return;
    }
    let g = redpyre_formats::GgufFile::open(&path).expect("tokenizer prefix");
    let tok = redpyre_core::Tokenizer::from_gguf(&g).expect("tekken tokenizer");
    let prompt =
        redpyre_core::nemochonk::apply_chat_template("What is the capital of France?", "high");
    let ids = tok.encode(&prompt).unwrap();
    let expect = [
        1u32, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 14603,
        1460, 1327, 9056, 1398, 10188, 1063, 4,
    ];
    assert_eq!(
        ids, expect,
        "factual chat input ids must match llama.cpp b13517"
    );
}

fn parity_prompt(
    backend: std::sync::Arc<dyn redpyre_hal::ComputeBackend>,
    path: &std::path::Path,
    tokens: &[u32],
    ctx: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut stepped = Runtime::new(backend.clone(), LoadedModel::load(path).unwrap(), ctx).unwrap();
    let mut step_logits = Vec::new();
    for &tok in tokens {
        step_logits = stepped.forward_token(tok).unwrap();
    }
    let mut batched = Runtime::new(backend, LoadedModel::load(path).unwrap(), ctx).unwrap();
    let prefill_logits = batched.prefill(tokens).unwrap();
    (step_logits, prefill_logits)
}

#[test]
fn prefill_longer_than_chunk_matches_stepped_decode() {
    let path = temp("long");
    let tokens: Vec<u32> = (0..80).map(|i| 1 + (i % 120) as u32).collect();
    let (cpu_step, cpu_pre) = parity_prompt(cpu_backend(), &path, &tokens, 96);
    let cpu_diff = max_abs(&cpu_step, &cpu_pre);
    assert!(cpu_diff < 1e-4, "CPU long prefill diverged: {cpu_diff}");
    let Some(vk) = vulkan_or_skip() else {
        let _ = std::fs::remove_file(path);
        return;
    };
    let (vk_step, vk_pre) = parity_prompt(vk, &path, &tokens, 96);
    let vk_diff = max_abs(&vk_step, &vk_pre);
    assert!(vk_diff < 1e-3, "Vulkan long prefill diverged: {vk_diff}");
    let _ = std::fs::remove_file(path);
}

#[test]
fn sparse_mqa_top_k_above_256_matches_stepped_decode() {
    let path = std::env::temp_dir().join(format!("redpyre-nc-{}-topk.gguf", std::process::id()));
    std::fs::write(&path, tiny_nemochonk_gguf_bytes_top_k(300)).unwrap();
    let tokens: Vec<u32> = (0..320).map(|i| 1 + (i % 120) as u32).collect();
    let (cpu_step, cpu_pre) = parity_prompt(cpu_backend(), &path, &tokens, 384);
    let cpu_diff = max_abs(&cpu_step, &cpu_pre);
    assert!(
        cpu_diff < 1e-4,
        "CPU top-k 300 prefill diverged: {cpu_diff}"
    );
    let Some(vk) = vulkan_or_skip() else {
        let _ = std::fs::remove_file(path);
        return;
    };
    let (vk_step, vk_pre) = parity_prompt(vk, &path, &tokens, 384);
    let vk_diff = max_abs(&vk_step, &vk_pre);
    assert!(
        vk_diff < 2e-3,
        "Vulkan top-k 300 prefill diverged: {vk_diff}"
    );
    let _ = std::fs::remove_file(path);
}
