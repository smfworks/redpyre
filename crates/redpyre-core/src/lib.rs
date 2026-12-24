//! Dense Llama/Qwen-style and MoE transformer runtime.

pub mod config;
mod error_map;
pub mod fixture;
pub mod generate;
pub mod kv;
pub mod model;
pub mod nemochonk;
pub mod sample;
pub mod tokenizer;
pub mod verify;

pub use config::{ArchKind, ModelConfig};
pub use generate::{generate, GenerateRequest, GenerateResult};
pub use model::{LoadedModel, ModelSource};
pub use sample::SampleParams;
pub use tokenizer::Tokenizer;
pub use verify::{verify_model, VerifyReport};

use std::sync::Arc;

use redpyre_hal::{cpu_backend, ComputeBackend, HalError, Result};

pub fn backend_from_name(name: &str) -> Result<Arc<dyn ComputeBackend>> {
    match name {
        "cpu" => Ok(cpu_backend()),
        "vk" | "vulkan" => redpyre_vk::vulkan_backend(),
        other => Err(HalError::Message(format!(
            "unknown backend '{other}' (use cpu or vk)"
        ))),
    }
}
