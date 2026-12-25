use std::sync::Arc;

use redpyre_core::fixture::{write_tiny_gguf, TinySpec};
use redpyre_core::model::{LoadedModel, Runtime};
use redpyre_core::verify::{compare_logits, verify_gate, verify_model, VerifyThresholds};
use redpyre_hal::{cpu_backend, FaultBackend, FaultKind};

fn temp_model(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("redpyre-neg-{}-{name}.gguf", std::process::id()));
    write_tiny_gguf(&path, &TinySpec::dense()).unwrap();
    path
}

fn cpu_logits(path: &std::path::Path) -> Vec<f32> {
    let model = LoadedModel::load(path).unwrap();
    let mut rt = Runtime::new(cpu_backend(), model, 32).unwrap();
    rt.forward_token(3).unwrap()
}

#[test]
fn healthy_cpu_self_verify_passes_the_gate() {
    let path = temp_model("ok");
    let report = verify_model(path.to_str().unwrap(), cpu_backend(), "ab").unwrap();
    verify_gate(&report, VerifyThresholds::cpu_self()).unwrap();
    let _ = std::fs::remove_file(path);
}

#[test]
fn wrong_scale_is_rejected() {
    let path = temp_model("scale");
    let logits = cpu_logits(&path);
    let scaled: Vec<f32> = logits.iter().map(|v| v * 2.0).collect();
    let report = compare_logits(&logits, &scaled);
    assert!(verify_gate(&report, VerifyThresholds::cpu_self()).is_err());
    let _ = std::fs::remove_file(path);
}

#[test]
fn nan_and_inf_injection_are_rejected() {
    let path = temp_model("nan");
    let logits = cpu_logits(&path);
    let mut nan = logits.clone();
    nan[0] = f32::NAN;
    let nan_report = compare_logits(&logits, &nan);
    assert!(!nan_report.finite);
    assert!(verify_gate(&nan_report, VerifyThresholds::cross_backend()).is_err());

    let mut inf = logits.clone();
    inf[1] = f32::INFINITY;
    let inf_report = compare_logits(&logits, &inf);
    assert!(!inf_report.finite);
    assert!(verify_gate(&inf_report, VerifyThresholds::cpu_self()).is_err());
    let _ = std::fs::remove_file(path);
}

#[test]
fn off_by_one_token_shift_is_rejected() {
    let path = temp_model("shift");
    let logits = cpu_logits(&path);
    let mut shifted = logits.clone();
    shifted.rotate_right(1);
    let report = compare_logits(&logits, &shifted);
    assert!(
        verify_gate(&report, VerifyThresholds::cpu_self()).is_err(),
        "rotated logits must not pass: {report:?}"
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn sign_flip_is_rejected() {
    let path = temp_model("sign");
    let logits = cpu_logits(&path);
    let flipped: Vec<f32> = logits.iter().map(|v| -v).collect();
    let report = compare_logits(&logits, &flipped);
    assert!(verify_gate(&report, VerifyThresholds::cross_backend()).is_err());
    let _ = std::fs::remove_file(path);
}

#[test]
fn all_zero_candidate_against_nonzero_argmax0_is_rejected() {
    // Reference peaks at token 0; a broken backend that returns all zeros still
    // argmaxes to 0, so the gate must fail closed on cosine rather than treat
    // a zero-norm candidate as a perfect match.
    let reference = vec![4.0, 1.0, 0.5, -0.25];
    let zeros = vec![0.0, 0.0, 0.0, 0.0];
    assert_eq!(redpyre_core::sample::argmax(&reference), 0);
    assert_eq!(redpyre_core::sample::argmax(&zeros), 0);
    let report = compare_logits(&reference, &zeros);
    assert!(report.greedy_match);
    assert_eq!(report.cosine, 0.0);
    assert!(
        verify_gate(&report, VerifyThresholds::cross_backend()).is_err(),
        "all-zero candidate must not pass cross-backend verify: {report:?}"
    );
}

#[test]
fn length_mismatch_is_rejected() {
    let a = vec![1.0, 0.5, 0.25, 2.0];
    let b = vec![1.0, 0.5, 0.25];
    let report = compare_logits(&a, &b);
    assert!(!report.length_match);
    assert!(verify_gate(&report, VerifyThresholds::cpu_self()).is_err());
}

#[test]
fn fault_injected_backends_fail_verify_model() {
    let path = temp_model("fault");
    let faults = [
        FaultKind::Scale(2.0),
        FaultKind::SignFlip,
        FaultKind::Nan,
        FaultKind::Inf,
        FaultKind::RotateRight,
    ];
    for kind in faults {
        let faulted: Arc<dyn redpyre_hal::ComputeBackend> =
            Arc::new(FaultBackend::new(cpu_backend(), kind));
        let result = verify_model(path.to_str().unwrap(), faulted, "ab");
        match result {
            Err(_) => {}
            Ok(report) => {
                assert!(
                    verify_gate(&report, VerifyThresholds::cpu_self()).is_err(),
                    "fault {kind:?} produced a false-green report: {report:?}"
                );
            }
        }
    }
    let _ = std::fs::remove_file(path);
}
