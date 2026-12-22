//! Reference dequantizers for exactness testing and the CPU backend.

use half::{bf16, f16};

use crate::dtype::GgmlType;
use crate::error::{FormatError, Result};

pub const Q8_0_BLOCK_SIZE: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const MXFP4_BLOCK_SIZE: usize = 32;
pub const MXFP4_BLOCK_BYTES: usize = 17;

/// ggml `kvalues_fp4` / MXFP4 codebook (E2M1 values doubled).
pub const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
pub const Q4K_BLOCK_SIZE: usize = 256;
pub const Q4K_BLOCK_BYTES: usize = 144;
pub const Q5K_BLOCK_SIZE: usize = 256;
pub const Q5K_BLOCK_BYTES: usize = 176;
pub const Q6K_BLOCK_SIZE: usize = 256;
pub const Q6K_BLOCK_BYTES: usize = 210;
const K_SCALE_SIZE: usize = 12;
const Q5K_QH_BYTES: usize = 32;
const Q5K_QS_BYTES: usize = 128;
const Q6K_QL_BYTES: usize = 128;
const Q6K_QH_BYTES: usize = 64;
const Q6K_SCALE_BYTES: usize = 16;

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

/// Same 6-bit scale/min unpack used by Q4_K and Q5_K (`get_scale_min_k4`).
#[inline]
pub fn qk_scale_min(scales: &[u8], j: usize) -> (u8, u8) {
    q4_k_scale_min(scales, j)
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

/// Dequantize a Q5_K tensor (256-element super-blocks, 176 bytes each).
///
/// Layout matches GGML `block_q5_K`: `d` f16, `dmin` f16, `scales[12]`,
/// `qh[32]`, `qs[128]`.
pub fn dequant_q5_k(data: &[u8], n_elements: usize) -> Result<Vec<f32>> {
    if !n_elements.is_multiple_of(Q5K_BLOCK_SIZE) {
        return Err(FormatError::Gguf(format!(
            "Q5_K length {n_elements} is not a multiple of {Q5K_BLOCK_SIZE}"
        )));
    }
    let n_blocks = n_elements / Q5K_BLOCK_SIZE;
    if data.len() < n_blocks * Q5K_BLOCK_BYTES {
        return Err(FormatError::Gguf("Q5_K buffer truncated".into()));
    }
    let mut out = vec![0.0f32; n_elements];
    for b in 0..n_blocks {
        let base = b * Q5K_BLOCK_BYTES;
        let d = f16_at(data, base);
        let dmin = f16_at(data, base + 2);
        let scales = &data[base + 4..base + 4 + K_SCALE_SIZE];
        let qh = &data[base + 4 + K_SCALE_SIZE..base + 4 + K_SCALE_SIZE + Q5K_QH_BYTES];
        let qs = &data[base + 4 + K_SCALE_SIZE + Q5K_QH_BYTES
            ..base + 4 + K_SCALE_SIZE + Q5K_QH_BYTES + Q5K_QS_BYTES];
        let y = &mut out[b * Q5K_BLOCK_SIZE..(b + 1) * Q5K_BLOCK_SIZE];
        let mut is = 0usize;
        let mut qoff = 0usize;
        let mut yoff = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for _ in 0..4 {
            let (sc1, m1) = qk_scale_min(scales, is);
            let (sc2, m2) = qk_scale_min(scales, is + 1);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);
            for l in 0..32 {
                let hi = if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                y[yoff + l] = d1 * (f32::from(qs[qoff + l] & 0x0F) + hi) - min1;
            }
            for l in 0..32 {
                let hi = if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                y[yoff + 32 + l] = d2 * (f32::from(qs[qoff + l] >> 4) + hi) - min2;
            }
            qoff += 32;
            is += 2;
            yoff += 64;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(out)
}

/// Dequantize a Q6_K tensor (256-element super-blocks, 210 bytes each).
///
/// Layout matches GGML `block_q6_K`: `ql[128]`, `qh[64]`, `scales[16]` i8, `d` f16.
pub fn dequant_q6_k(data: &[u8], n_elements: usize) -> Result<Vec<f32>> {
    if !n_elements.is_multiple_of(Q6K_BLOCK_SIZE) {
        return Err(FormatError::Gguf(format!(
            "Q6_K length {n_elements} is not a multiple of {Q6K_BLOCK_SIZE}"
        )));
    }
    let n_blocks = n_elements / Q6K_BLOCK_SIZE;
    if data.len() < n_blocks * Q6K_BLOCK_BYTES {
        return Err(FormatError::Gguf("Q6_K buffer truncated".into()));
    }
    let mut out = vec![0.0f32; n_elements];
    for b in 0..n_blocks {
        let base = b * Q6K_BLOCK_BYTES;
        let ql = &data[base..base + Q6K_QL_BYTES];
        let qh = &data[base + Q6K_QL_BYTES..base + Q6K_QL_BYTES + Q6K_QH_BYTES];
        let scales = &data[base + Q6K_QL_BYTES + Q6K_QH_BYTES
            ..base + Q6K_QL_BYTES + Q6K_QH_BYTES + Q6K_SCALE_BYTES];
        let d = f16_at(data, base + Q6K_BLOCK_BYTES - 2);
        let y = &mut out[b * Q6K_BLOCK_SIZE..(b + 1) * Q6K_BLOCK_SIZE];
        for half in 0..2 {
            let ql = &ql[half * 64..];
            let qh = &qh[half * 32..];
            let sc = &scales[half * 8..];
            let y = &mut y[half * 128..];
            for l in 0..32 {
                let is = l / 16;
                let q1 = i32::from((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) - 32;
                let q2 = i32::from((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = d * f32::from(sc[is] as i8) * q1 as f32;
                y[l + 32] = d * f32::from(sc[is + 2] as i8) * q2 as f32;
                y[l + 64] = d * f32::from(sc[is + 4] as i8) * q3 as f32;
                y[l + 96] = d * f32::from(sc[is + 6] as i8) * q4 as f32;
            }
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
        GgmlType::Q5K => dequant_q5_k(data, n_elements),
        GgmlType::Q6K => dequant_q6_k(data, n_elements),
        GgmlType::Mxfp4 => dequant_mxfp4(data, n_elements),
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

/// Pack an explicit Q5_K super-block from GGML fields (tests / fixtures).
pub fn pack_q5_k_block(
    d: f32,
    dmin: f32,
    scales: &[u8; K_SCALE_SIZE],
    qh: &[u8; Q5K_QH_BYTES],
    qs: &[u8; Q5K_QS_BYTES],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(Q5K_BLOCK_BYTES);
    out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    out.extend_from_slice(&f16::from_f32(dmin).to_le_bytes());
    out.extend_from_slice(scales);
    out.extend_from_slice(qh);
    out.extend_from_slice(qs);
    out
}

/// Pack an explicit Q6_K super-block from GGML fields (tests / fixtures).
pub fn pack_q6_k_block(
    ql: &[u8; Q6K_QL_BYTES],
    qh: &[u8; Q6K_QH_BYTES],
    scales: &[i8; Q6K_SCALE_BYTES],
    d: f32,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(Q6K_BLOCK_BYTES);
    out.extend_from_slice(ql);
    out.extend_from_slice(qh);
    for s in scales {
        out.push(*s as u8);
    }
    out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    out
}

/// Simple Q5_K packer for synthetic fixtures (round-trips through [`dequant_q5_k`]).
pub fn quantize_q5_k(values: &[f32]) -> Result<Vec<u8>> {
    if !values.len().is_multiple_of(Q5K_BLOCK_SIZE) {
        return Err(FormatError::Gguf(
            "Q5_K quantize length must be a multiple of 256".into(),
        ));
    }
    let mut out = Vec::with_capacity(values.len() / Q5K_BLOCK_SIZE * Q5K_BLOCK_BYTES);
    for chunk in values.as_chunks::<Q5K_BLOCK_SIZE>().0 {
        let mut scales = [0u8; K_SCALE_SIZE];
        let mut qh = [0u8; Q5K_QH_BYTES];
        let mut qs = [0u8; Q5K_QS_BYTES];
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
            sub_scale[sb] = range / 31.0;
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
            let pair = sb / 2;
            let high = sb % 2 == 1;
            for (l, &sample) in sl.iter().enumerate() {
                let q = ((sample + minv) / scale).round().clamp(0.0, 31.0) as u8;
                let idx = pair * 32 + l;
                if high {
                    qs[idx] = (qs[idx] & 0x0F) | ((q & 0x0F) << 4);
                } else {
                    qs[idx] = (qs[idx] & 0xF0) | (q & 0x0F);
                }
                if q & 0x10 != 0 {
                    qh[l] |= 1 << sb;
                }
            }
        }

        out.extend_from_slice(&pack_q5_k_block(d, dmin, &scales, &qh, &qs));
    }
    Ok(out)
}

/// Simple Q6_K packer for synthetic fixtures (round-trips through [`dequant_q6_k`]).
pub fn quantize_q6_k(values: &[f32]) -> Result<Vec<u8>> {
    if !values.len().is_multiple_of(Q6K_BLOCK_SIZE) {
        return Err(FormatError::Gguf(
            "Q6_K quantize length must be a multiple of 256".into(),
        ));
    }
    let mut out = Vec::with_capacity(values.len() / Q6K_BLOCK_SIZE * Q6K_BLOCK_BYTES);
    for chunk in values.as_chunks::<Q6K_BLOCK_SIZE>().0 {
        let mut ql = [0u8; Q6K_QL_BYTES];
        let mut qh = [0u8; Q6K_QH_BYTES];
        let mut scales = [0i8; Q6K_SCALE_BYTES];
        let mut sub_scale = [0.0f32; 16];
        for sb in 0..16 {
            let sl = &chunk[sb * 16..(sb + 1) * 16];
            let amax = sl.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            sub_scale[sb] = (amax / 32.0).max(1e-8);
        }
        let d = sub_scale.iter().copied().fold(0.0f32, f32::max).max(1e-8) / 127.0;
        for i in 0..16 {
            scales[i] = (sub_scale[i] / d).round().clamp(-128.0, 127.0) as i8;
        }
        for (i, &sample) in chunk.iter().enumerate() {
            let sb = i / 16;
            let scale = d * f32::from(scales[sb].max(1));
            let q = (sample / scale).round().clamp(-32.0, 31.0) as i32 + 32;
            let q = q.clamp(0, 63) as u8;
            let half = i / 128;
            let within = i % 128;
            let group = within / 32;
            let l = within % 32;
            let ql_index = half * 64 + (group % 2) * 32 + l;
            if group < 2 {
                ql[ql_index] = (ql[ql_index] & 0xF0) | (q & 0x0F);
            } else {
                ql[ql_index] = (ql[ql_index] & 0x0F) | ((q & 0x0F) << 4);
            }
            let qh_index = half * 32 + l;
            qh[qh_index] |= (q >> 4) << (group * 2);
        }
        out.extend_from_slice(&pack_q6_k_block(&ql, &qh, &scales, d));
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

/// ggml `GGML_E8M0_TO_FP32_HALF`: 0.5 * 2^(e-127), with denorms for e < 2.
pub fn e8m0_to_fp32_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x0020_0000u32 << x
    } else {
        u32::from(x - 1) << 23
    };
    f32::from_bits(bits)
}

/// Dequantize an MXFP4 tensor (32-element blocks: E8M0 scale + 16 packed nibbles).
pub fn dequant_mxfp4(data: &[u8], n_elements: usize) -> Result<Vec<f32>> {
    if !n_elements.is_multiple_of(MXFP4_BLOCK_SIZE) {
        return Err(FormatError::Gguf(format!(
            "MXFP4 length {n_elements} is not a multiple of {MXFP4_BLOCK_SIZE}"
        )));
    }
    let n_blocks = n_elements / MXFP4_BLOCK_SIZE;
    if data.len() < n_blocks * MXFP4_BLOCK_BYTES {
        return Err(FormatError::Gguf("MXFP4 buffer truncated".into()));
    }
    let mut out = vec![0.0f32; n_elements];
    for b in 0..n_blocks {
        let base = b * MXFP4_BLOCK_BYTES;
        let d = e8m0_to_fp32_half(data[base]);
        for j in 0..MXFP4_BLOCK_SIZE / 2 {
            let packed = data[base + 1 + j];
            let x0 = KVALUES_MXFP4[(packed & 0x0F) as usize];
            let x1 = KVALUES_MXFP4[(packed >> 4) as usize];
            out[b * MXFP4_BLOCK_SIZE + j] = f32::from(x0) * d;
            out[b * MXFP4_BLOCK_SIZE + j + MXFP4_BLOCK_SIZE / 2] = f32::from(x1) * d;
        }
    }
    Ok(out)
}

/// Pack f32 values into MXFP4 blocks for synthetic fixtures.
pub fn quantize_mxfp4(values: &[f32]) -> Result<Vec<u8>> {
    if !values.len().is_multiple_of(MXFP4_BLOCK_SIZE) {
        return Err(FormatError::Gguf(
            "MXFP4 quantize length must be a multiple of 32".into(),
        ));
    }
    let mut out = Vec::with_capacity(values.len() / MXFP4_BLOCK_SIZE * MXFP4_BLOCK_BYTES);
    for chunk in values.as_chunks::<MXFP4_BLOCK_SIZE>().0 {
        let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        // Shared exponent so that 12 * (0.5 * 2^(e-127)) covers amax. kvalues are 2*E2M1.
        let e = if amax == 0.0 {
            0u8
        } else {
            let scale = amax / 12.0;
            let bits = scale.to_bits();
            let exp = ((bits >> 23) & 0xFF) as i32;
            // e8m0_to_fp32_half ~= 2^(e-128) for e>=2, so e ~= exp+128? 
            // half scale is 2^(e-128) for e>=2. We want 12 * half ~= amax => half ~= amax/12.
            let target = scale.max(f32::MIN_POSITIVE);
            let tbits = target.to_bits();
            let texp = ((tbits >> 23) & 0xFF) as i32; // target ~= 2^(texp-127)
            let _ = exp;
            (texp + 1).clamp(0, 254) as u8
        };
        let d = e8m0_to_fp32_half(e).max(f32::MIN_POSITIVE);
        let mut qs = [0u8; 16];
        for j in 0..16 {
            let q0 = best_mxfp4(chunk[j], d);
            let q1 = best_mxfp4(chunk[j + 16], d);
            qs[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
        out.push(e);
        out.extend_from_slice(&qs);
    }
    Ok(out)
}

fn best_mxfp4(x: f32, d: f32) -> u8 {
    let mut best = 0u8;
    let mut best_err = (f32::from(KVALUES_MXFP4[0]) * d - x).abs();
    for (i, kv) in KVALUES_MXFP4.iter().enumerate().skip(1) {
        let err = (f32::from(*kv) * d - x).abs();
        if err < best_err {
            best = i as u8;
            best_err = err;
        }
    }
    best
}
