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
