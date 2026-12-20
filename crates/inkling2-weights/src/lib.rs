pub mod checkpoint;
pub mod flat_image;
pub mod quant;

pub use checkpoint::{
    ATTN_QUERY_TRIPLE_INDICES, ControllerKind, ControllerPart, DFlash2Part, DSparkPart,
    GLOBAL_SCONV_LAYERS, InklingCheckpoint, NUM_ATTN_QUERIES, NUM_MLP_QUERIES, TensorSlot,
    VisionPart, attn_query_is_triple,
};
pub use flat_image::{
    DATA_ALIGN, DEFAULT_READERS, DIRECT_BLOCK_SIZE, FusedNvfp4, I2BinDType, I2BinHeader,
    I2BinOpenOptions, I2BinReader, I2BinSectionMeta, I2BinTensorMeta, MAGIC, PackEntry,
    PackOptions, SectionKind, TENSOR_ALIGN, fnv1a64_update, fuse_bf16_components,
    fuse_nvfp4_components, pack_from_checkpoint, pack_to_i2bin, payload_checksum,
};
pub use quant::{
    E2M1_MAGNITUDES, FP4_E2M1_MAX, FP8_E4M3_MAX, MXFP8_GROUP_SIZE, NVFP4_GROUP_SIZE,
    NVFP4_OUTER_SCALE_DIVISOR, Nvfp4Quantized, bf16_bytes_to_f32, dequantize_mxfp8,
    dequantize_mxfp8_experts, dequantize_nvfp4, dequantize_nvfp4_experts,
    dequantize_nvfp4_to_bf16, dequantize_nvfp4_with_row_scales, e2m1_nibble_to_f32,
    expert_global_scales, f32_slice_to_bf16_bytes, f32_to_e2m1_nibble, f32_to_fp8_e4m3,
    f32_to_fp8_e4m3fn, f32_to_ue8m0, fp8_e4m3_to_f32, fp8_e4m3fn_to_f32,
    mxfp8_scale_to_f32, quantize_bf16_to_mxfp8, quantize_bf16_to_nvfp4,
    quantize_bf16_to_nvfp4_with_global, quantize_f32_to_mxfp8, quantize_f32_to_nvfp4,
    quantize_f32_to_nvfp4_with_global, swizzle_nvfp4_scales_128x4, ue8m0_to_f32,
    unswizzle_nvfp4_scales_128x4,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum WeightsError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Message(String),
    #[error("tensor not found: {0}")]
    TensorNotFound(String),
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("invalid quantization layout: {0}")]
    InvalidQuantLayout(String),
    #[error("invalid flat image: {0}")]
    InvalidFlatImage(String),
    #[error("unsupported tensor dtype: {0}")]
    UnsupportedDType(String),
    #[error(transparent)]
    Qwen(#[from] qwen4_weights::WeightsError),
}

pub type Inkling2WeightsError = WeightsError;

pub type Result<T> = std::result::Result<T, WeightsError>;

impl From<inkling2_core::ConfigError> for WeightsError {
    fn from(err: inkling2_core::ConfigError) -> Self {
        Self::Message(format!("inkling2 config: {err}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_and_reexports_agree_with_core() {
        assert_eq!(MAGIC, *b"I2BIN001");
        assert_eq!(DATA_ALIGN, 2 * 1024 * 1024);
        assert_eq!(NVFP4_OUTER_SCALE_DIVISOR, 2688.0);
        assert_eq!(
            NVFP4_OUTER_SCALE_DIVISOR,
            inkling2_core::config::NVFP4_AMAX_OUTER_SCALE_DIVISOR
        );
        assert_eq!(DEFAULT_READERS, 8);
        let slot = TensorSlot::LmHeadNvfp4;
        assert_eq!(slot.logical_shape(inkling2_core::QuantMode::SparkFullNvfp4), vec![200_058, 2304]);
        assert_eq!(TensorSlot::llm_slots(inkling2_core::QuantMode::Strict).len(), 694);
    }

    #[test]
    fn error_conversions_preserve_messages() {
        let qwen_err = qwen4_weights::WeightsError::TensorNotFound("x.weight".to_string());
        let wrapped: WeightsError = qwen_err.into();
        assert!(wrapped.to_string().contains("x.weight"));
        let cfg_err: WeightsError = inkling2_core::ConfigError::Validation("bad".to_string()).into();
        assert!(cfg_err.to_string().contains("bad"));
        let alias: Inkling2WeightsError = WeightsError::Message("m".to_string());
        assert_eq!(alias.to_string(), "m");
    }
}
