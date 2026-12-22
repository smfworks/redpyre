use thiserror::Error;

pub type Result<T> = std::result::Result<T, HalError>;

#[derive(Debug, Error)]
pub enum HalError {
    #[error("{0}")]
    Message(String),
    #[error("shape error: {0}")]
    Shape(String),
    #[error("backend '{backend}' is unavailable: {reason}")]
    Unavailable { backend: String, reason: String },
    #[error("format error: {0}")]
    Format(#[from] redpyre_formats::FormatError),
}
