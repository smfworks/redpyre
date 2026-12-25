use redpyre_core::fixture::{write_tiny_gguf, TinySpec};
use redpyre_core::generate::{generate, GenerateRequest};
use redpyre_core::model::{LoadedModel, Runtime};
use redpyre_core::sample::SampleParams;
use redpyre_core::verify::{compare_logits, verify_model};
use redpyre_hal::cpu_backend;

fn temp_model(name: &str, spec: &TinySpec) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("redpyre-{}-{name}.gguf", std::process::id()));
    write_tiny_gguf(&path, spec).unwrap();
    path
}

#[test]
fn tiny_dense_forward_greedy_and_kld() {
    let path = temp_model("dense", &TinySpec::dense());
    let model = LoadedModel::load(&path).unwrap();
    assert_eq!(model.config.n_layer, 2);
    let be = cpu_backend();
    let mut rt = Runtime::new(be.clone(), LoadedModel::load(&path).unwrap(), 64).unwrap();
    let logits = rt.forward_token(3).unwrap();
    assert_eq!(logits.len(), 128);
    assert!(logits.iter().all(|v| v.is_finite()));

    let result = generate(
        be.clone(),
        LoadedModel::load(&path).unwrap(),
        &GenerateRequest {
            prompt: "ab".into(),
            max_tokens: 4,
            sample: SampleParams::greedy(),
        },
    )
    .unwrap();
    assert!(result.tokens.len() >= 2);

    let report = verify_model(path.to_str().unwrap(), be, "ab").unwrap();
    assert!(report.greedy_match);
    assert!(report.max_abs_diff < 1e-6);
    assert!(report.kl_div.abs() < 1e-6);
    assert!(report.cosine > 0.999);
    let _ = std::fs::remove_file(path);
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
fn vulkan_verify_tiny_dense_when_available() {
    let Some(vk) = vulkan_or_skip() else {
        return;
    };
    let path = temp_model("dense-vk", &TinySpec::dense());
    let report = verify_model(path.to_str().unwrap(), vk, "ab").unwrap();
    assert!(
        report.greedy_match,
        "vk greedy {} vs cpu {}",
        report.other_token, report.cpu_token
    );
    assert!(report.cosine > 0.99, "cosine {}", report.cosine);
    let _ = std::fs::remove_file(path);
}

#[test]
fn tiny_moe_forward_and_self_verify() {
    let path = temp_model("moe", &TinySpec::moe());
    let model = LoadedModel::load(&path).unwrap();
    assert_eq!(model.config.n_expert, 4);
    let be = cpu_backend();
    let mut rt = Runtime::new(be.clone(), model, 64).unwrap();
    let a = rt.forward_token(5).unwrap();
    let b = {
        let mut rt2 = Runtime::new(be.clone(), LoadedModel::load(&path).unwrap(), 64).unwrap();
        rt2.forward_token(5).unwrap()
    };
    let report = compare_logits(&a, &b);
    assert!(report.greedy_match);
    assert!(report.max_abs_diff < 1e-6);

    let gen = generate(
        be,
        LoadedModel::load(&path).unwrap(),
        &GenerateRequest {
            prompt: "moe".into(),
            max_tokens: 3,
            sample: SampleParams::greedy(),
        },
    )
    .unwrap();
    assert!(!gen.tokens.is_empty());
    let _ = std::fs::remove_file(path);
}

fn assert_runtime_drop_releases_weights(
    be: std::sync::Arc<dyn redpyre_hal::ComputeBackend>,
    name: &str,
) {
    let path = temp_model(name, &TinySpec::dense());
    let baseline = be.live_allocations();
    {
        let model = LoadedModel::load(&path).unwrap();
        let mut rt = Runtime::new(be.clone(), model, 32).unwrap();
        let _ = rt.forward_token(3).unwrap();
        assert!(
            be.live_allocations() > baseline,
            "runtime should hold uploaded weights"
        );
    }
    assert_eq!(
        be.live_allocations(),
        baseline,
        "dropping Runtime must release bound weights"
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn cpu_runtime_drop_returns_allocations_to_baseline() {
    assert_runtime_drop_releases_weights(cpu_backend(), "cpu-drop");
}

#[test]
fn vulkan_runtime_drop_returns_allocations_to_baseline() {
    let Some(vk) = vulkan_or_skip() else {
        return;
    };
    assert_runtime_drop_releases_weights(vk, "vk-drop");
}

fn force_eos_argmax(path: &std::path::Path, eos: usize, sign: f32) {
    let g = redpyre_formats::GgufFile::open(path).unwrap();
    let mut w = redpyre_formats::writer::GgufWriter::new();
    for (k, v) in &g.metadata {
        w.add_meta(k.clone(), v.clone());
    }
    for t in &g.tensors {
        if t.name == "output.weight" {
            let n = t.n_elements();
            let vocab = t.nrows();
            let dim = t.ncols();
            let mut data = vec![0u8; n * 4];
            for row in 0..vocab {
                let value = if row == eos {
                    100.0 * sign
                } else {
                    -100.0 * sign
                };
                for col in 0..dim {
                    let off = (row * dim + col) * 4;
                    data[off..off + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
            w.add_tensor(t.name.clone(), t.dims.clone(), t.dtype, data);
        } else {
            w.add_tensor(
                t.name.clone(),
                t.dims.clone(),
                t.dtype,
                g.tensor_data(t).unwrap().to_vec(),
            );
        }
    }
    let bytes = w.to_bytes().unwrap();
    drop(g);
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn generate_halts_immediately_on_eos() {
    let path = temp_model("eos", &TinySpec::dense());
    force_eos_argmax(&path, 2, 1.0);
    let model = LoadedModel::load(&path).unwrap();
    let prompt_ids = model.tokenizer.encode("ab").unwrap();
    let mut rt = Runtime::new(cpu_backend(), LoadedModel::load(&path).unwrap(), 32).unwrap();
    let mut logits = Vec::new();
    for &tok in &prompt_ids {
        logits = rt.forward_token(tok).unwrap();
    }
    if redpyre_core::sample::argmax(&logits) != 2 {
        drop(rt);
        drop(model);
        force_eos_argmax(&path, 2, -1.0);
    }
    let loaded = LoadedModel::load(&path).unwrap();
    assert!(loaded.tokenizer.is_stop(2));
    let result = generate(
        cpu_backend(),
        loaded,
        &GenerateRequest {
            prompt: "ab".into(),
            max_tokens: 8,
            sample: SampleParams::greedy(),
        },
    )
    .unwrap();
    let generated = &result.tokens[result.prompt_tokens..];
    assert_eq!(
        generated,
        &[2],
        "generate must halt on the first EOS token, got {generated:?}"
    );
    assert!(
        !result.text.contains("</s>"),
        "decoded text leaked EOS: {:?}",
        result.text
    );
    let _ = std::fs::remove_file(path);
}
