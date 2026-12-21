pub mod ncbin;
pub mod quant;
pub mod safetensors;
pub mod tp_shard;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum WeightsError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("missing tensor '{0}'")]
    MissingTensor(String),
    #[error("invalid tensor '{name}': {reason}")]
    InvalidTensor { name: String, reason: String },
    #[error("corrupt .ncbin image: {0}")]
    CorruptImage(String),
}
