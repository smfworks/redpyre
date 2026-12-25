use redpyre_hal::ops::ComputeBackend;
use redpyre_hal::{apply_fault, cpu_backend, CpuBackend, FaultBackend, FaultKind};

#[test]
fn apply_fault_mutates_values() {
    let mut v = vec![1.0, -2.0, 3.0];
    apply_fault(&mut v, FaultKind::SignFlip);
    assert_eq!(v, vec![-1.0, 2.0, -3.0]);

    let mut n = vec![1.0, 2.0];
    apply_fault(&mut n, FaultKind::Nan);
    assert!(n[0].is_nan());

    let mut r = vec![1.0, 2.0, 3.0];
    apply_fault(&mut r, FaultKind::RotateRight);
    assert_eq!(r, vec![3.0, 1.0, 2.0]);
}

#[test]
fn fault_backend_scale_changes_rmsnorm_readback() {
    let cpu = CpuBackend::new();
    let x = cpu.alloc_f32(4).unwrap();
    x.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let w = cpu
        .upload_weight(
            &[1.0f32, 1.0, 1.0, 1.0]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let y_cpu = cpu.alloc_f32(4).unwrap();
    cpu.rmsnorm(x.as_ref(), w, y_cpu.as_ref(), 1, 4, 1e-6)
        .unwrap();
    let healthy = y_cpu.as_f32_slice().unwrap();

    let fault = FaultBackend::new(cpu_backend(), FaultKind::Scale(2.0));
    let xf = fault.alloc_f32(4).unwrap();
    xf.write_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let wf = fault
        .upload_weight(
            &[1.0f32, 1.0, 1.0, 1.0]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let yf = fault.alloc_f32(4).unwrap();
    fault
        .rmsnorm(xf.as_ref(), wf, yf.as_ref(), 1, 4, 1e-6)
        .unwrap();
    let broken = yf.as_f32_slice().unwrap();
    let mut max = 0.0f32;
    for (a, b) in healthy.iter().zip(broken.iter()) {
        max = max.max((a - b).abs());
    }
    assert!(max > 1e-3, "scaled fault backend must diverge, max {max}");
}
