use thiserror::Error;

pub type Result<T> = std::result::Result<T, FormatError>;

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid GGUF: {0}")]
    Gguf(String),
    #[error("invalid Safetensors: {0}")]
    Safetensors(String),
    #[error("unsupported dtype {0}")]
    UnsupportedDtype(String),
    #[error("tensor '{name}' shape/size mismatch: {detail}")]
    TensorShape { name: String, detail: String },
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("UTF-8 error: {0}")]
    Utf8(#[from] std::str::Utf8Error),
}
