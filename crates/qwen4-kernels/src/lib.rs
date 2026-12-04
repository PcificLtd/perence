//! Native Rust + CUDA kernels for Qwen4-35B-A3B on GB10 (`sm_121`) and exact CPU reference kernels.

pub mod backend;
pub mod fused_ops;
pub mod ptx_kernels;

use thiserror::Error;

pub use backend::{
    CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, ComputeBackend, CpuBackend,
    DeviceProperties, L2CachePolicy, L2PersistenceWindow, PdlLaunchAttrs, clamp_l2_window_bytes,
};
#[cfg(feature = "cuda")]
pub use backend::{
    CapturedGraph, CuTileKernelSpec, CudaBackend, CudaFunction, CudaLaunchAttribute, DeviceBuffer,
    ManagedBuffer, PtxModule,
};
pub use fused_ops::{
    LinearAttnBf16Io, LinearAttnIo, LinearAttnParams, Nvfp4Matrix, Nvfp4WeightView,
    PLE_CLAMP_EPS, PartialRopeKvIo, PartialRopeKvParams, PleGateParams, QsaSparseAttnIo,
    QsaSparseAttnParams, RmsNormHcMixParams, decode_fp8_e4m3, decode_nvfp4_e2m1,
    encode_fp8_e4m3, encode_nvfp4_e2m1, fused_linear_attn_step,
    fused_linear_attn_step_bf16_state, fused_partial_rope_kv_scatter, fused_ple_gate_value,
    fused_rmsnorm_hc_mix, fused_swiglu_nvfp4_gemv, qsa_flash_attention_selected,
    qsa_select_top_k_blocks, qsa_sparse_attention,
};
pub use ptx_kernels::{
    PTX_FUSED_LINEAR_ATTN_STEP, PTX_FUSED_PARTIAL_ROPE_KV_SCATTER, PTX_FUSED_PLE_GATE_VALUE,
    PTX_FUSED_RMSNORM_HC_MIX, PTX_FUSED_SWIGLU_NVFP4_GEMV, PTX_QSA_SPARSE_ATTENTION, PdlConfig,
    PtxKernelSpec, TileShape, all_kernel_specs, pdl_enabled_ptx, recommended_swizzle_group_m,
    swizzle_cta_id, unswizzle_cta_id,
};

#[derive(Debug, Error)]
pub enum KernelError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("shape mismatch for {name}: expected {expected}, got {actual}")]
    ShapeMismatch {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("index out of bounds for {name}: index {index}, limit {limit}")]
    OutOfBounds {
        name: &'static str,
        index: usize,
        limit: usize,
    },
    #[error("CUDA driver unavailable: {0}")]
    CudaUnavailable(String),
    #[error("CUDA driver call `{call}` failed with status code {code}")]
    CudaDriver { call: &'static str, code: i32 },
    #[error("cuBLASLt call `{call}` failed with status code {code}")]
    CublasLt { call: &'static str, code: i32 },
}

pub type Result<T> = std::result::Result<T, KernelError>;
