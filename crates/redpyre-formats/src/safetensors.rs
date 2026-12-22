//! Zero-copy Safetensors loader.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde::Deserialize;

use crate::error::{FormatError, Result};
use crate::quant::{dequant_bf16, dequant_f16, dequant_f32};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafeDtype {
    F32,
    F16,
    Bf16,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

impl SafeDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "F32" | "F32_LE" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::Bf16),
            "F64" => Ok(Self::F64),
            "I64" => Ok(Self::I64),
            "I32" => Ok(Self::I32),
            "I16" => Ok(Self::I16),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            "BOOL" => Ok(Self::Bool),
            other => Err(FormatError::UnsupportedDtype(other.into())),
        }
    }

    pub fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::Bf16 | Self::I16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::F64 => "F64",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::Bool => "BOOL",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SafeTensor {
    pub name: String,
    pub dtype: SafeDtype,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

impl SafeTensor {
    pub fn n_elements(&self) -> usize {
        checked_shape_product(&self.shape).unwrap_or(0)
    }

    pub fn nbytes(&self) -> usize {
        self.end - self.start
    }
}

#[derive(Debug, Deserialize)]
struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

pub struct SafetensorsFile {
    mmap: Mmap,
    pub header_len: u64,
    pub data_offset: usize,
    pub tensors: Vec<SafeTensor>,
    index: HashMap<String, usize>,
    pub metadata: HashMap<String, String>,
}

impl SafetensorsFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_mmap(mmap)
    }

    pub fn from_mmap(mmap: Mmap) -> Result<Self> {
        if mmap.len() < 8 {
            return Err(FormatError::Safetensors(
                "file shorter than 8-byte header".into(),
            ));
        }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap());
        let header_end = 8usize
            .checked_add(header_len as usize)
            .ok_or_else(|| FormatError::Safetensors("header length overflow".into()))?;
        if header_end > mmap.len() {
            return Err(FormatError::Safetensors("truncated JSON header".into()));
        }
        let header_json = std::str::from_utf8(&mmap[8..header_end])?;
        let raw: HashMap<String, serde_json::Value> = serde_json::from_str(header_json)?;

        let mut metadata = HashMap::new();
        let mut tensors = Vec::new();
        for (name, value) in raw {
            if name == "__metadata__" {
                if let Some(obj) = value.as_object() {
                    for (k, v) in obj {
                        if let Some(s) = v.as_str() {
                            metadata.insert(k.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let meta: TensorMeta = serde_json::from_value(value)?;
            let dtype = SafeDtype::parse(&meta.dtype)?;
            let n = checked_shape_product(&meta.shape)?;
            let expected = n
                .checked_mul(dtype.size())
                .ok_or_else(|| FormatError::Safetensors("tensor byte size overflow".into()))?;
            let start = meta.data_offsets[0];
            let end = meta.data_offsets[1];
            if end < start || end - start != expected {
                return Err(FormatError::TensorShape {
                    name: name.clone(),
                    detail: format!(
                        "offsets [{start}, {end}) imply {} bytes, expected {expected}",
                        end.saturating_sub(start)
                    ),
                });
            }
            tensors.push(SafeTensor {
                name,
                dtype,
                shape: meta.shape,
                start,
                end,
            });
        }
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        let mut index = HashMap::new();
        for (i, t) in tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }
        Ok(Self {
            mmap,
            header_len,
            data_offset: header_end,
            tensors,
            index,
            metadata,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&SafeTensor> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// Zero-copy view of the tensor payload.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self
            .tensor(name)
            .ok_or_else(|| FormatError::Safetensors(format!("missing tensor '{name}'")))?;
        let start = self
            .data_offset
            .checked_add(t.start)
            .ok_or_else(|| FormatError::Safetensors("tensor start overflow".into()))?;
        let end = self
            .data_offset
            .checked_add(t.end)
            .ok_or_else(|| FormatError::Safetensors("tensor end overflow".into()))?;
        if end > self.mmap.len() {
            return Err(FormatError::Safetensors(format!(
                "tensor '{name}' extends past EOF"
            )));
        }
        Ok(&self.mmap[start..end])
    }

    pub fn dequantize(&self, name: &str) -> Result<Vec<f32>> {
        let t = self
            .tensor(name)
            .ok_or_else(|| FormatError::Safetensors(format!("missing tensor '{name}'")))?;
        let bytes = self.tensor_bytes(name)?;
        let n = t.n_elements();
        match t.dtype {
            SafeDtype::F32 => dequant_f32(bytes, n),
            SafeDtype::F16 => dequant_f16(bytes, n),
            SafeDtype::Bf16 => dequant_bf16(bytes, n),
            other => Err(FormatError::UnsupportedDtype(other.name().into())),
        }
    }
}

fn checked_shape_product(shape: &[usize]) -> Result<usize> {
    let mut n = 1usize;
    for &d in shape {
        n = n
            .checked_mul(d)
            .ok_or_else(|| FormatError::Safetensors("shape product overflow".into()))?;
    }
    Ok(n)
}
