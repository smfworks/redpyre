//! Minimal GGUF v3 and Safetensors writers used by tests and fixtures.

use std::collections::BTreeMap;
use std::io::Write;

use byteorder::{LittleEndian, WriteBytesExt};

use crate::dtype::GgmlType;
use crate::error::Result;
use crate::gguf::GgufValue;

const GGUF_MAGIC: u32 = 0x4655_4747;
const ALIGN: u64 = 32;

pub struct GgufWriter {
    pub metadata: Vec<(String, GgufValue)>,
    pub tensors: Vec<GgufWriteTensor>,
}

pub struct GgufWriteTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    pub data: Vec<u8>,
}

impl GgufWriter {
    pub fn new() -> Self {
        Self {
            metadata: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn add_meta(&mut self, key: impl Into<String>, value: GgufValue) {
        self.metadata.push((key.into(), value));
    }

    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        dtype: GgmlType,
        data: Vec<u8>,
    ) {
        self.tensors.push(GgufWriteTensor {
            name: name.into(),
            dims,
            dtype,
            data,
        });
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        buf.write_u32::<LittleEndian>(GGUF_MAGIC)?;
        buf.write_u32::<LittleEndian>(3)?;
        buf.write_u64::<LittleEndian>(self.tensors.len() as u64)?;
        buf.write_u64::<LittleEndian>(self.metadata.len() as u64)?;
        for (k, v) in &self.metadata {
            write_string(&mut buf, k)?;
            write_value(&mut buf, v)?;
        }

        // First pass: compute aligned offsets.
        let mut offset = 0u64;
        let mut offsets = Vec::new();
        for t in &self.tensors {
            offset = align(offset);
            offsets.push(offset);
            offset += t.data.len() as u64;
        }

        for (t, off) in self.tensors.iter().zip(offsets.iter()) {
            write_string(&mut buf, &t.name)?;
            buf.write_u32::<LittleEndian>(t.dims.len() as u32)?;
            for d in &t.dims {
                buf.write_u64::<LittleEndian>(*d)?;
            }
            buf.write_u32::<LittleEndian>(t.dtype as u32)?;
            buf.write_u64::<LittleEndian>(*off)?;
        }

        let data_start = align(buf.len() as u64) as usize;
        buf.resize(data_start, 0);
        for (t, off) in self.tensors.iter().zip(offsets.iter()) {
            let abs = data_start + *off as usize;
            if buf.len() < abs {
                buf.resize(abs, 0);
            }
            buf.extend_from_slice(&t.data);
        }
        Ok(buf)
    }
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

fn align(offset: u64) -> u64 {
    offset.div_ceil(ALIGN) * ALIGN
}

fn write_string(buf: &mut Vec<u8>, s: &str) -> Result<()> {
    buf.write_u64::<LittleEndian>(s.len() as u64)?;
    buf.write_all(s.as_bytes())?;
    Ok(())
}

fn write_value(buf: &mut Vec<u8>, v: &GgufValue) -> Result<()> {
    match v {
        GgufValue::U8(x) => {
            buf.write_u32::<LittleEndian>(0)?;
            buf.write_u8(*x)?;
        }
        GgufValue::I8(x) => {
            buf.write_u32::<LittleEndian>(1)?;
            buf.write_i8(*x)?;
        }
        GgufValue::U16(x) => {
            buf.write_u32::<LittleEndian>(2)?;
            buf.write_u16::<LittleEndian>(*x)?;
        }
        GgufValue::I16(x) => {
            buf.write_u32::<LittleEndian>(3)?;
            buf.write_i16::<LittleEndian>(*x)?;
        }
        GgufValue::U32(x) => {
            buf.write_u32::<LittleEndian>(4)?;
            buf.write_u32::<LittleEndian>(*x)?;
        }
        GgufValue::I32(x) => {
            buf.write_u32::<LittleEndian>(5)?;
            buf.write_i32::<LittleEndian>(*x)?;
        }
        GgufValue::F32(x) => {
            buf.write_u32::<LittleEndian>(6)?;
            buf.write_f32::<LittleEndian>(*x)?;
        }
        GgufValue::Bool(x) => {
            buf.write_u32::<LittleEndian>(7)?;
            buf.write_u8(u8::from(*x))?;
        }
        GgufValue::String(s) => {
            buf.write_u32::<LittleEndian>(8)?;
            write_string(buf, s)?;
        }
        GgufValue::Array(items) => {
            buf.write_u32::<LittleEndian>(9)?;
            let elem_ty = items.first().map(value_type).unwrap_or(8);
            buf.write_u32::<LittleEndian>(elem_ty)?;
            buf.write_u64::<LittleEndian>(items.len() as u64)?;
            for item in items {
                write_value_payload(buf, item)?;
            }
        }
        GgufValue::U64(x) => {
            buf.write_u32::<LittleEndian>(10)?;
            buf.write_u64::<LittleEndian>(*x)?;
        }
        GgufValue::I64(x) => {
            buf.write_u32::<LittleEndian>(11)?;
            buf.write_i64::<LittleEndian>(*x)?;
        }
        GgufValue::F64(x) => {
            buf.write_u32::<LittleEndian>(12)?;
            buf.write_f64::<LittleEndian>(*x)?;
        }
    }
    Ok(())
}

fn value_type(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::String(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn write_value_payload(buf: &mut Vec<u8>, v: &GgufValue) -> Result<()> {
    match v {
        GgufValue::U8(x) => buf.write_u8(*x)?,
        GgufValue::I8(x) => buf.write_i8(*x)?,
        GgufValue::U16(x) => buf.write_u16::<LittleEndian>(*x)?,
        GgufValue::I16(x) => buf.write_i16::<LittleEndian>(*x)?,
        GgufValue::U32(x) => buf.write_u32::<LittleEndian>(*x)?,
        GgufValue::I32(x) => buf.write_i32::<LittleEndian>(*x)?,
        GgufValue::F32(x) => buf.write_f32::<LittleEndian>(*x)?,
        GgufValue::Bool(x) => buf.write_u8(u8::from(*x))?,
        GgufValue::String(s) => write_string(buf, s)?,
        GgufValue::Array(_) => {
            return Err(crate::error::FormatError::Gguf(
                "nested arrays are not written by the fixture writer".into(),
            ))
        }
        GgufValue::U64(x) => buf.write_u64::<LittleEndian>(*x)?,
        GgufValue::I64(x) => buf.write_i64::<LittleEndian>(*x)?,
        GgufValue::F64(x) => buf.write_f64::<LittleEndian>(*x)?,
    }
    Ok(())
}

/// Write a Safetensors file from named F32/F16/BF16 tensors.
pub fn write_safetensors(tensors: &BTreeMap<String, (String, Vec<usize>, Vec<u8>)>) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, (dtype, shape, data)) in tensors {
        let start = payload.len();
        payload.extend_from_slice(data);
        let end = payload.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header).expect("header json");
    let mut out = Vec::new();
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out
}
