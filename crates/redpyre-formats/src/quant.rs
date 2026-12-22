//! Reference dequantizers for exactness testing and the CPU backend.

use half::{bf16, f16};

use crate::dtype::GgmlType;
use crate::error::{FormatError, Result};

pub const Q8_0_BLOCK_SIZE: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q4K_BLOCK_SIZE: usize = 256;
pub const Q4K_BLOCK_BYTES: usize = 144;
const K_SCALE_SIZE: usize = 12;

#[inline]
fn f16_at(bytes: &[u8], off: usize) -> f32 {
    f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
}

/// Dequantize a Q8_0 tensor (blocks of 32 × i8 plus f16 scale).
pub fn dequant_q8_0(data: &[u8], n_elements: usize) -> Result<Vec<f32>> {
    if !n_elements.is_multiple_of(Q8_0_BLOCK_SIZE) {
        return Err(FormatError::Gguf(format!(
            "Q8_0 length {n_elements} is not a multiple of {Q8_0_BLOCK_SIZE}"
        )));
    }
    let n_blocks = n_elements / Q8_0_BLOCK_SIZE;
    if data.len() < n_blocks * Q8_0_BLOCK_BYTES {
        return Err(FormatError::Gguf("Q8_0 buffer truncated".into()));
    }
    let mut out = vec![0.0f32; n_elements];
    for b in 0..n_blocks {
        let base = b * Q8_0_BLOCK_BYTES;
        let d = f16_at(data, base);
        for i in 0..Q8_0_BLOCK_SIZE {
            let q = data[base + 2 + i] as i8;
            out[b * Q8_0_BLOCK_SIZE + i] = d * f32::from(q);
        }
    }
    Ok(out)
}

/// Unpack 6-bit scale/min for sub-block `j` of a Q4_K super-block.
#[inline]
pub fn q4_k_scale_min(scales: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

/// Dequantize a Q4_K tensor (256-element super-blocks, 144 bytes each).
pub fn dequant_q4_k(data: &[u8], n_elements: usize) -> Result<Vec<f32>> {
    if !n_elements.is_multiple_of(Q4K_BLOCK_SIZE) {
        return Err(FormatError::Gguf(format!(
            "Q4_K length {n_elements} is not a multiple of {Q4K_BLOCK_SIZE}"
        )));
    }
    let n_blocks = n_elements / Q4K_BLOCK_SIZE;
    if data.len() < n_blocks * Q4K_BLOCK_BYTES {
        return Err(FormatError::Gguf("Q4_K buffer truncated".into()));
    }
    let mut out = vec![0.0f32; n_elements];
    for b in 0..n_blocks {
        let base = b * Q4K_BLOCK_BYTES;
        let d = f16_at(data, base);
        let dmin = f16_at(data, base + 2);
        let scales = &data[base + 4..base + 4 + K_SCALE_SIZE];
        let qs = &data[base + 4 + K_SCALE_SIZE..base + Q4K_BLOCK_BYTES];
        let y = &mut out[b * Q4K_BLOCK_SIZE..(b + 1) * Q4K_BLOCK_SIZE];
        let mut is = 0usize;
        let mut qoff = 0usize;
        let mut yoff = 0usize;
        for _ in 0..4 {
            let (sc1, m1) = q4_k_scale_min(scales, is);
            let (sc2, m2) = q4_k_scale_min(scales, is + 1);
            let d1 = d * f32::from(sc1);
            let m1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let m2 = dmin * f32::from(m2);
            for l in 0..32 {
                y[yoff + l] = d1 * f32::from(qs[qoff + l] & 0x0F) - m1;
            }
            for l in 0..32 {
                y[yoff + 32 + l] = d2 * f32::from(qs[qoff + l] >> 4) - m2;
            }
            qoff += 32;
            is += 2;
            yoff += 64;
        }
    }
    Ok(out)
}

pub fn dequant_f32(data: &[u8], n_elements: usize) -> Result<Vec<f32>> {
    if data.len() < n_elements * 4 {
        return Err(FormatError::Gguf("F32 buffer truncated".into()));
    }
    let mut out = vec![0.0f32; n_elements];
    for (i, slot) in out.iter_mut().enumerate() {
        let o = i * 4;
        *slot = f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
    }
    Ok(out)
}

pub fn dequant_f16(data: &[u8], n_elements: usize) -> Result<Vec<f32>> {
    if data.len() < n_elements * 2 {
        return Err(FormatError::Gguf("F16 buffer truncated".into()));
    }
    let mut out = vec![0.0f32; n_elements];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = f16_at(data, i * 2);
    }
    Ok(out)
}

pub fn dequant_bf16(data: &[u8], n_elements: usize) -> Result<Vec<f32>> {
    if data.len() < n_elements * 2 {
        return Err(FormatError::Gguf("BF16 buffer truncated".into()));
    }
    let mut out = vec![0.0f32; n_elements];
    for (i, slot) in out.iter_mut().enumerate() {
        let o = i * 2;
        *slot = bf16::from_le_bytes([data[o], data[o + 1]]).to_f32();
    }
    Ok(out)
}

pub fn dequantize_tensor(dtype: GgmlType, data: &[u8], n_elements: usize) -> Result<Vec<f32>> {
    match dtype {
        GgmlType::F32 => dequant_f32(data, n_elements),
        GgmlType::F16 => dequant_f16(data, n_elements),
        GgmlType::Bf16 => dequant_bf16(data, n_elements),
        GgmlType::Q8_0 => dequant_q8_0(data, n_elements),
        GgmlType::Q4K => dequant_q4_k(data, n_elements),
        other => Err(FormatError::UnsupportedDtype(other.name().into())),
    }
}

/// Pack f32 values into Q8_0 blocks (used by tests and synthetic fixtures).
pub fn quantize_q8_0(values: &[f32]) -> Result<Vec<u8>> {
    if !values.len().is_multiple_of(Q8_0_BLOCK_SIZE) {
        return Err(FormatError::Gguf(
            "Q8_0 quantize length must be a multiple of 32".into(),
        ));
    }
    let mut out = Vec::with_capacity(values.len() / Q8_0_BLOCK_SIZE * Q8_0_BLOCK_BYTES);
    for chunk in values.as_chunks::<Q8_0_BLOCK_SIZE>().0 {
        let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        for &v in chunk {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    Ok(out)
}

/// Simple Q4_K packer for synthetic fixtures (not bit-identical to ggml, but
/// round-trips through [`dequant_q4_k`]).
pub fn quantize_q4_k(values: &[f32]) -> Result<Vec<u8>> {
    if !values.len().is_multiple_of(Q4K_BLOCK_SIZE) {
        return Err(FormatError::Gguf(
            "Q4_K quantize length must be a multiple of 256".into(),
        ));
    }
    let mut out = Vec::with_capacity(values.len() / Q4K_BLOCK_SIZE * Q4K_BLOCK_BYTES);
    for chunk in values.as_chunks::<Q4K_BLOCK_SIZE>().0 {
        let mut scales = [0u8; K_SCALE_SIZE];
        let mut qs = [0u8; 128];
        let mut sub_scale = [0.0f32; 8];
        let mut sub_min = [0.0f32; 8];
        for sb in 0..8 {
            let sl = &chunk[sb * 32..(sb + 1) * 32];
            let mut mn = sl[0];
            let mut mx = sl[0];
            for &v in sl {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            sub_min[sb] = mn.min(0.0);
            let range = (mx - sub_min[sb]).max(1e-8);
            sub_scale[sb] = range / 15.0;
        }
        let d = sub_scale.iter().copied().fold(0.0f32, f32::max).max(1e-8) / 63.0;
        let dmin = sub_min
            .iter()
            .copied()
            .fold(0.0f32, |a, v| a.max((-v).max(0.0)))
            .max(1e-8)
            / 63.0;
        let mut sc = [0u8; 8];
        let mut mn = [0u8; 8];
        for i in 0..8 {
            sc[i] = (sub_scale[i] / d).round().clamp(0.0, 63.0) as u8;
            mn[i] = ((-sub_min[i]) / dmin).round().clamp(0.0, 63.0) as u8;
        }
        pack_q4_k_scales(&sc, &mn, &mut scales);

        for sb in 0..8 {
            let sl = &chunk[sb * 32..(sb + 1) * 32];
            let scale = d * f32::from(sc[sb]).max(1e-8);
            let minv = dmin * f32::from(mn[sb]);
            for (l, &sample) in sl.iter().enumerate() {
                let q = ((sample + minv) / scale).round().clamp(0.0, 15.0) as u8;
                let pair = sb / 2;
                let idx = (pair * 32) + l;
                if sb % 2 == 0 {
                    qs[idx] = (qs[idx] & 0xF0) | (q & 0x0F);
                } else {
                    qs[idx] = (qs[idx] & 0x0F) | ((q & 0x0F) << 4);
                }
            }
        }

        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(dmin).to_le_bytes());
        out.extend_from_slice(&scales);
        out.extend_from_slice(&qs);
    }
    Ok(out)
}

fn pack_q4_k_scales(sc: &[u8; 8], mn: &[u8; 8], scales: &mut [u8; K_SCALE_SIZE]) {
    scales.fill(0);
    for j in 0..4 {
        scales[j] = sc[j] & 63;
        scales[j + 4] = mn[j] & 63;
    }
    for j in 4..8 {
        scales[j + 4] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4);
        scales[j - 4] |= (sc[j] >> 4) << 6;
        scales[j] |= (mn[j] >> 4) << 6;
    }
}

/// Reconstruct one Q8_0 value (shader/CPU fused path helper).
pub fn q8_0_value(block: &[u8], i: usize) -> f32 {
    let d = f16_at(block, 0);
    d * f32::from(block[2 + i] as i8)
}
