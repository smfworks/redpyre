use redpyre_formats::quant::{dequant_q8_0, quantize_q8_0};
use redpyre_formats::{dequantize_tensor, GgmlType, Q8_0_BLOCK_BYTES};

#[test]
fn wrong_q8_scale_decode_is_detected() {
    let values: Vec<f32> = (0..32).map(|i| (i as f32) * 0.25 - 2.0).collect();
    let packed = quantize_q8_0(&values).unwrap();
    let good = dequant_q8_0(&packed, 32).unwrap();

    let mut bad = packed.clone();
    // Replace the f16 scale with a wildly different value.
    bad[0] = 0x00;
    bad[1] = 0x7c; // +Inf in f16
    let decoded = dequant_q8_0(&bad, 32).unwrap();
    assert!(
        decoded.iter().any(|v| !v.is_finite()) || max_abs(&good, &decoded) > 1.0,
        "corrupted Q8_0 scale must not silently match the reference decode"
    );
}

#[test]
fn truncated_q8_block_is_rejected() {
    let values: Vec<f32> = (0..32).map(|i| i as f32).collect();
    let packed = quantize_q8_0(&values).unwrap();
    assert!(packed.len() >= Q8_0_BLOCK_BYTES);
    let truncated = &packed[..Q8_0_BLOCK_BYTES - 1];
    assert!(dequant_q8_0(truncated, 32).is_err());
    assert!(dequantize_tensor(GgmlType::Q8_0, truncated, 32).is_err());
}

#[test]
fn wrong_q8_block_size_is_rejected() {
    let packed = vec![0u8; Q8_0_BLOCK_BYTES];
    assert!(dequant_q8_0(&packed, 31).is_err());
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}
