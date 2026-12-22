//! Zero-copy Safetensors loader, including sharded Hugging Face directories.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Component, Path, PathBuf};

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

const MAX_SHARDS: usize = 4096;
const MAX_WEIGHT_MAP: usize = 1_000_000;

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Single-file or sharded Safetensors archive with a uniform tensor lookup API.
pub struct SafetensorsArchive {
    shards: Vec<SafetensorsFile>,
    /// Tensor name -> (shard index, tensor name inside that shard).
    index: HashMap<String, (usize, String)>,
}

impl SafetensorsArchive {
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self> {
        let file = SafetensorsFile::open(path)?;
        Ok(Self::from_single(file))
    }

    pub fn from_single(file: SafetensorsFile) -> Self {
        let mut index = HashMap::new();
        for t in &file.tensors {
            index.insert(t.name.clone(), (0, t.name.clone()));
        }
        Self {
            shards: vec![file],
            index,
        }
    }

    /// Open a Hugging Face model directory: `model.safetensors` or
    /// `model.safetensors.index.json` plus shard files.
    pub fn open_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let single = dir.join("model.safetensors");
        if single.is_file() {
            return Self::open_file(single);
        }
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            return Self::open_sharded(dir, &index_path);
        }
        Err(FormatError::Safetensors(format!(
            "no model.safetensors or model.safetensors.index.json in {}",
            dir.display()
        )))
    }

    pub fn open_sharded(dir: &Path, index_path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(index_path)?;
        let parsed: SafetensorsIndex = serde_json::from_str(&text)?;
        if parsed.weight_map.is_empty() {
            return Err(FormatError::Safetensors(
                "safetensors index weight_map is empty".into(),
            ));
        }
        if parsed.weight_map.len() > MAX_WEIGHT_MAP {
            return Err(FormatError::Safetensors(format!(
                "safetensors index weight_map length {} exceeds limit",
                parsed.weight_map.len()
            )));
        }

        let mut shard_order: Vec<String> = Vec::new();
        let mut shard_ids: HashMap<String, usize> = HashMap::new();
        for shard_name in parsed.weight_map.values() {
            validate_shard_name(shard_name)?;
            if !shard_ids.contains_key(shard_name) {
                if shard_order.len() >= MAX_SHARDS {
                    return Err(FormatError::Safetensors(format!(
                        "safetensors shard count exceeds {MAX_SHARDS}"
                    )));
                }
                shard_ids.insert(shard_name.clone(), shard_order.len());
                shard_order.push(shard_name.clone());
            }
        }

        let mut shards = Vec::with_capacity(shard_order.len());
        for name in &shard_order {
            let path = resolve_shard_path(dir, name)?;
            shards.push(SafetensorsFile::open(&path)?);
        }

        let mut index = HashMap::new();
        for (tensor, shard_name) in parsed.weight_map {
            let shard_idx = *shard_ids.get(&shard_name).ok_or_else(|| {
                FormatError::Safetensors(format!("missing shard mapping for '{tensor}'"))
            })?;
            if shards[shard_idx].tensor(&tensor).is_none() {
                return Err(FormatError::Safetensors(format!(
                    "tensor '{tensor}' listed in index is missing from shard '{shard_name}'"
                )));
            }
            index.insert(tensor.clone(), (shard_idx, tensor));
        }

        Ok(Self { shards, index })
    }

    pub fn tensor(&self, name: &str) -> Option<&SafeTensor> {
        let (shard, key) = self.index.get(name)?;
        self.shards.get(*shard)?.tensor(key)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let (shard, key) = self
            .index
            .get(name)
            .ok_or_else(|| FormatError::Safetensors(format!("missing tensor '{name}'")))?;
        self.shards
            .get(*shard)
            .ok_or_else(|| FormatError::Safetensors("shard index out of range".into()))?
            .tensor_bytes(key)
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

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }
}

fn validate_shard_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(FormatError::Safetensors(
            "empty shard filename in weight_map".into(),
        ));
    }
    if name.contains('\0') {
        return Err(FormatError::Safetensors(
            "shard filename contains NUL".into(),
        ));
    }
    let path = Path::new(name);
    if path.is_absolute() {
        return Err(FormatError::Safetensors(format!(
            "absolute shard path rejected: {name}"
        )));
    }
    for component in path.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir => {
                return Err(FormatError::Safetensors(format!(
                    "path traversal rejected in shard name '{name}'"
                )));
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(FormatError::Safetensors(format!(
                    "absolute shard path rejected: {name}"
                )));
            }
        }
    }
    Ok(())
}

fn resolve_shard_path(dir: &Path, name: &str) -> Result<PathBuf> {
    validate_shard_name(name)?;
    let joined = dir.join(name);
    if let (Ok(dir_canon), Ok(file_canon)) = (dir.canonicalize(), joined.canonicalize()) {
        if !file_canon.starts_with(&dir_canon) {
            return Err(FormatError::Safetensors(format!(
                "shard '{name}' resolves outside model directory"
            )));
        }
        return Ok(file_canon);
    }
    Ok(joined)
}
