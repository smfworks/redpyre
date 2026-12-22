//! GGUF v3 zero-copy loader.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use byteorder::{LittleEndian, ReadBytesExt};
use memmap2::Mmap;

use crate::dtype::GgmlType;
use crate::error::{FormatError, Result};
use crate::quant::dequantize_tensor;

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" LE
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_TENSORS: u64 = 1_000_000;
const MAX_KV: u64 = 1_000_000;
const MAX_ARRAY: u64 = 16_000_000;
const MAX_STRING: u64 = 64 * 1024 * 1024;
const MAX_NESTING: u32 = 4;
const MAX_DIMS: u32 = 8;

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(u64::from(*v)),
            Self::U16(v) => Some(u64::from(*v)),
            Self::U32(v) => Some(u64::from(*v)),
            Self::U64(v) => Some(*v),
            Self::I8(v) if *v >= 0 => Some(*v as u64),
            Self::I16(v) if *v >= 0 => Some(*v as u64),
            Self::I32(v) if *v >= 0 => Some(*v as u64),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            Self::Bool(v) => Some(u64::from(*v)),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::U8(v) => Some(i64::from(*v)),
            Self::I8(v) => Some(i64::from(*v)),
            Self::U16(v) => Some(i64::from(*v)),
            Self::I16(v) => Some(i64::from(*v)),
            Self::U32(v) => Some(i64::from(*v)),
            Self::I32(v) => Some(i64::from(*v)),
            Self::U64(v) => i64::try_from(*v).ok(),
            Self::I64(v) => Some(*v),
            Self::Bool(v) => Some(i64::from(*v)),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            Self::U32(v) => Some(*v as f32),
            Self::I32(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_string_array(&self) -> Option<Vec<String>> {
        self.as_array().map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                .collect()
        })
    }

    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        self.as_array()
            .map(|arr| arr.iter().filter_map(GgufValue::as_f32).collect())
    }

    pub fn as_i64_array(&self) -> Option<Vec<i64>> {
        self.as_array()
            .map(|arr| arr.iter().filter_map(GgufValue::as_i64).collect())
    }

    pub fn as_u64_array(&self) -> Option<Vec<u64>> {
        self.as_array()
            .map(|arr| arr.iter().filter_map(GgufValue::as_u64).collect())
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    /// Offset of tensor bytes relative to the start of the file.
    pub offset: u64,
    pub nbytes: usize,
}

impl GgufTensor {
    pub fn n_elements(&self) -> usize {
        checked_dim_product(&self.dims).unwrap_or(0)
    }

    /// Innermost (contiguous) dimension — `ne[0]` in ggml.
    pub fn ncols(&self) -> usize {
        self.dims.first().copied().unwrap_or(1) as usize
    }

    /// Product of remaining dimensions — rows for a 2-D weight.
    pub fn nrows(&self) -> usize {
        if self.dims.len() <= 1 {
            1
        } else {
            checked_dim_product(&self.dims[1..]).unwrap_or(0)
        }
    }
}

enum Storage {
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl Storage {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mapped(m) => m,
            Self::Owned(v) => v,
        }
    }
}

pub struct GgufFile {
    storage: Storage,
    pub version: u32,
    pub alignment: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensor>,
    tensor_index: HashMap<String, usize>,
    data_offset: u64,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        let mmap = unsafe { Mmap::map(&file)? };
        Self::parse(Storage::Mapped(mmap))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::parse(Storage::Owned(bytes.to_vec()))
    }

    fn parse(storage: Storage) -> Result<Self> {
        let bytes = storage.as_slice();
        let mut cursor = std::io::Cursor::new(bytes);
        let magic = cursor.read_u32::<LittleEndian>()?;
        if magic != GGUF_MAGIC {
            return Err(FormatError::Gguf(format!(
                "bad magic 0x{magic:08x}, expected GGUF"
            )));
        }
        let version = cursor.read_u32::<LittleEndian>()?;
        if version != 3 && version != 2 {
            return Err(FormatError::Gguf(format!(
                "unsupported GGUF version {version} (need 2 or 3)"
            )));
        }
        let tensor_count = cursor.read_u64::<LittleEndian>()?;
        let kv_count = cursor.read_u64::<LittleEndian>()?;
        if tensor_count > MAX_TENSORS || kv_count > MAX_KV {
            return Err(FormatError::Gguf(format!(
                "unreasonable counts tensors={tensor_count} kv={kv_count}"
            )));
        }
        let remaining = bytes.len().saturating_sub(cursor.position() as usize) as u64;
        if kv_count > remaining || tensor_count > remaining {
            return Err(FormatError::Gguf(
                "tensor/kv count exceeds remaining file bytes".into(),
            ));
        }

        let mut metadata = HashMap::new();
        for _ in 0..kv_count {
            let key = read_string(&mut cursor)?;
            let value = read_value(&mut cursor, 0)?;
            metadata.insert(key, value);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .unwrap_or(DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(FormatError::Gguf(format!(
                "general.alignment {alignment} must be a power of two"
            )));
        }

        let mut tensors = Vec::new();
        for _ in 0..tensor_count {
            let name = read_string(&mut cursor)?;
            let n_dims = cursor.read_u32::<LittleEndian>()?;
            if n_dims == 0 || n_dims > MAX_DIMS {
                return Err(FormatError::Gguf(format!(
                    "tensor '{name}' has invalid n_dims {n_dims}"
                )));
            }
            let mut dims = Vec::new();
            for _ in 0..n_dims {
                dims.push(cursor.read_u64::<LittleEndian>()?);
            }
            let dtype = GgmlType::from_u32(cursor.read_u32::<LittleEndian>()?)?;
            let rel_off = cursor.read_u64::<LittleEndian>()?;
            let n_elements = checked_dim_product(&dims)?;
            let nbytes = dtype.nbytes(n_elements)?;
            tensors.push(GgufTensor {
                name,
                dims,
                dtype,
                offset: rel_off,
                nbytes,
            });
        }

        let pos = cursor.position();
        let data_offset = align_offset(pos, alignment)?;
        for t in &mut tensors {
            t.offset = t
                .offset
                .checked_add(data_offset)
                .ok_or_else(|| FormatError::Gguf("tensor offset overflow".into()))?;
        }

        let mut tensor_index = HashMap::new();
        for (i, t) in tensors.iter().enumerate() {
            tensor_index.insert(t.name.clone(), i);
        }

        Ok(Self {
            storage,
            version,
            alignment,
            metadata,
            tensors,
            tensor_index,
            data_offset,
        })
    }

    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    pub fn metadata_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufValue::as_u64)
    }

    pub fn metadata_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufValue::as_f32)
    }

    pub fn metadata_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        self.metadata.get(key).and_then(GgufValue::as_u64_array)
    }

    pub fn metadata_bool(&self, key: &str) -> Option<bool> {
        match self.metadata.get(key) {
            Some(GgufValue::Bool(v)) => Some(*v),
            Some(v) => v.as_u64().map(|n| n != 0),
            None => None,
        }
    }

    pub fn architecture(&self) -> &str {
        self.metadata_str("general.architecture").unwrap_or("llama")
    }

    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self
            .tensor(name)
            .ok_or_else(|| FormatError::Gguf(format!("missing tensor '{name}'")))?;
        self.tensor_data(t)
    }

    pub fn tensor_data(&self, t: &GgufTensor) -> Result<&[u8]> {
        let bytes = self.storage.as_slice();
        let start = t.offset as usize;
        let end = start
            .checked_add(t.nbytes)
            .ok_or_else(|| FormatError::Gguf("tensor offset overflow".into()))?;
        if end > bytes.len() {
            return Err(FormatError::Gguf(format!(
                "tensor '{}' extends past EOF ({} > {})",
                t.name,
                end,
                bytes.len()
            )));
        }
        Ok(&bytes[start..end])
    }

    pub fn dequantize(&self, name: &str) -> Result<Vec<f32>> {
        let t = self
            .tensor(name)
            .ok_or_else(|| FormatError::Gguf(format!("missing tensor '{name}'")))?;
        dequantize_tensor(t.dtype, self.tensor_data(t)?, t.n_elements())
    }

    pub fn bytes(&self) -> &[u8] {
        self.storage.as_slice()
    }

    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }
}

fn checked_dim_product(dims: &[u64]) -> Result<usize> {
    let mut n = 1u64;
    for &d in dims {
        n = n
            .checked_mul(d)
            .ok_or_else(|| FormatError::Gguf("dimension product overflow".into()))?;
    }
    usize::try_from(n).map_err(|_| FormatError::Gguf("dimension product exceeds usize".into()))
}

fn align_offset(offset: u64, alignment: u64) -> Result<u64> {
    let rem = offset % alignment;
    if rem == 0 {
        return Ok(offset);
    }
    offset
        .checked_add(alignment - rem)
        .ok_or_else(|| FormatError::Gguf("alignment overflow".into()))
}

fn read_string(cursor: &mut std::io::Cursor<&[u8]>) -> Result<String> {
    let len = cursor.read_u64::<LittleEndian>()?;
    if len > MAX_STRING {
        return Err(FormatError::Gguf(format!(
            "string length {len} exceeds limit"
        )));
    }
    let len = len as usize;
    let pos = cursor.position() as usize;
    let bytes = cursor.get_ref();
    let end = pos
        .checked_add(len)
        .ok_or_else(|| FormatError::Gguf("string offset overflow".into()))?;
    if end > bytes.len() {
        return Err(FormatError::Gguf("truncated string".into()));
    }
    let s = std::str::from_utf8(&bytes[pos..end])?.to_owned();
    cursor.set_position(end as u64);
    Ok(s)
}

fn read_value(cursor: &mut std::io::Cursor<&[u8]>, depth: u32) -> Result<GgufValue> {
    let ty = cursor.read_u32::<LittleEndian>()?;
    read_value_of_type(cursor, ty, depth)
}

fn read_value_of_type(
    cursor: &mut std::io::Cursor<&[u8]>,
    ty: u32,
    depth: u32,
) -> Result<GgufValue> {
    Ok(match ty {
        0 => GgufValue::U8(cursor.read_u8()?),
        1 => GgufValue::I8(cursor.read_i8()?),
        2 => GgufValue::U16(cursor.read_u16::<LittleEndian>()?),
        3 => GgufValue::I16(cursor.read_i16::<LittleEndian>()?),
        4 => GgufValue::U32(cursor.read_u32::<LittleEndian>()?),
        5 => GgufValue::I32(cursor.read_i32::<LittleEndian>()?),
        6 => GgufValue::F32(cursor.read_f32::<LittleEndian>()?),
        7 => GgufValue::Bool(cursor.read_u8()? != 0),
        8 => GgufValue::String(read_string(cursor)?),
        9 => {
            if depth >= MAX_NESTING {
                return Err(FormatError::Gguf("metadata array nesting too deep".into()));
            }
            let elem_ty = cursor.read_u32::<LittleEndian>()?;
            let len = cursor.read_u64::<LittleEndian>()?;
            if len > MAX_ARRAY {
                return Err(FormatError::Gguf(format!(
                    "array length {len} exceeds limit"
                )));
            }
            let remaining = cursor
                .get_ref()
                .len()
                .saturating_sub(cursor.position() as usize) as u64;
            if len > remaining {
                return Err(FormatError::Gguf(
                    "array length exceeds remaining file bytes".into(),
                ));
            }
            let mut items = Vec::new();
            for _ in 0..len {
                items.push(read_value_of_type(cursor, elem_ty, depth + 1)?);
            }
            GgufValue::Array(items)
        }
        10 => GgufValue::U64(cursor.read_u64::<LittleEndian>()?),
        11 => GgufValue::I64(cursor.read_i64::<LittleEndian>()?),
        12 => GgufValue::F64(cursor.read_f64::<LittleEndian>()?),
        other => {
            return Err(FormatError::Gguf(format!(
                "unknown metadata value type {other}"
            )))
        }
    })
}
