//! Zero-copy GGUF v3 and Safetensors loaders with reference dequantizers.

pub mod dtype;
pub mod error;
pub mod gguf;
pub mod quant;
pub mod safetensors;
pub mod writer;

pub use dtype::GgmlType;
pub use error::{FormatError, Result};
pub use gguf::{GgufFile, GgufTensor, GgufValue};
pub use quant::{
    dequant_bf16, dequant_f16, dequant_f32, dequant_mxfp4, dequant_q4_k, dequant_q5_k,
    dequant_q6_k, dequant_q8_0, dequantize_tensor, pack_q5_k_block, pack_q6_k_block,
    quantize_mxfp4, MXFP4_BLOCK_BYTES, MXFP4_BLOCK_SIZE, Q4K_BLOCK_BYTES, Q4K_BLOCK_SIZE,
    Q5K_BLOCK_BYTES, Q5K_BLOCK_SIZE, Q6K_BLOCK_BYTES, Q6K_BLOCK_SIZE, Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_SIZE,
};
pub use safetensors::{SafeDtype, SafeTensor, SafetensorsArchive, SafetensorsFile};
