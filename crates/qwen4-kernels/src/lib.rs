// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Native Rust + CUDA kernels for Qwen4-35B-A3B on GB10 (`sm_121`) and exact CPU reference kernels.

pub mod backend;
pub mod fused_ops;
pub mod ptx_kernels;

use thiserror::Error;

pub use backend::{
    CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, ComputeBackend, CpuBackend,
    DeviceProperties, KernelCoverageEntry, KernelCoverageTable, L2CachePolicy,
    L2PersistenceWindow, PdlLaunchAttrs, RuntimeHealthSnapshot, VMM_DEFAULT_GRANULARITY_BYTES,
    VmmAllocationPlan, clamp_l2_window_bytes, global_kernel_coverage, nvcc_cubin_args,
};
#[cfg(feature = "cuda")]
pub use backend::{
    CapturedGraph, CuTileKernelSpec, CudaBackend, CudaEvent, CudaFunction, CudaLaunchAttribute,
    CudaStream, DeviceBuffer, ManagedBuffer, PinnedHostBuffer, PinnedMappedBuffer, PtxModule,
    VmmDeviceBuffer,
};
pub use fused_ops::{
    FP8_E4M3_MAX, Fp8KvAttnIo, Fp8KvAttnParams, GdnInProj4WayConvIo, GdnInProj4WayOut,
    GdnInProj4WayWeights, GdnSm120PrefillIo, GdnSm120VerifyCkptIo, GdnSm120VerifyPingPongIo,
    HcInjectNormDownIn, HcInjectNormDownOut, HcInjectRmsNormFp16In, HcInjectRmsNormFp16Out,
    LinearAttnBf16Io, LinearAttnIo, LinearAttnParams, MoeGroupExpertsOut, MoeNvfp4DirectIo,
    MoeNvfp4DirectWeights, MtpAdvanceCtrlIo, MtpEmbedNormFp16Io, Nvfp4Matrix, Nvfp4WeightView,
    PLE_CLAMP_EPS, PartialRopeKvIo, PartialRopeKvParams, PleGateParams, QkvProj3WayOut,
    QkvProj3WayWeights, QsaSparseAttnIo, QsaSparseAttnParams, QuantizedNvfp4Activations,
    RmsNormHcMixParams, RouterSharedGateUpOut, RouterSharedGateUpWeights, StochasticVerifyParams,
    Top8SharedDownOut, TopKFilterOut, TopKFilterParams, Vit2dRopeAttnParams,
    cublaslt_nvfp4_scale_swizzle_offset, decode_fp8_e4m3, decode_nvfp4_e2m1,
    dequant_fp8_engram_to_f32, dequantize_kv_head_from_fp8, encode_fp8_e4m3, encode_nvfp4_e2m1,
    fp8_kv_causal_attention, fp8_kv_decode_splitk_attention, fp8_kv_decode_splitk_fp16_attention,
    fused_gdn_in_proj_4way_conv_ref, fused_gdn_in_proj_4way_ref,
    fused_hc_inject_and_norm_down_bf16_sm120_ref, fused_hc_inject_and_norm_down_fp8_sm120_ref,
    fused_hc_inject_combine_bf16_b1_ref, fused_hc_inject_combine_bf16_batched_ref,
    fused_hc_inject_combine_fp8_batched_ref, fused_hc_inject_rmsnorm_fp16_bf16_sm120_ref,
    fused_hc_inject_rmsnorm_fp16_fp8_sm120_ref, fused_hc_norm_down_nvfp4_b1_ref,
    fused_hc_norm_down_nvfp4_batched_ref, fused_hc_up_mix_nvfp4_batched_fp16_ref,
    fused_hc_up_mix_nvfp4_batched_ref, fused_hc_up_mix_nvfp4_v7_ref,
    fused_linear_attn_prefill_sm120_d128_ref, fused_linear_attn_step,
    fused_linear_attn_step_bf16_state, fused_linear_attn_verify_ckpt_sm120_d128_ref,
    fused_linear_attn_verify_pingpong_sm120_d128_ref, fused_mtp_embed_and_norm_fp16_ref,
    fused_mtp_fc_add_hc_ref, fused_partial_rope_kv_scatter, fused_ple_gate_value,
    fused_qkv_proj_3way_ref, fused_rmsnorm_hc_mix, fused_router_and_shared_gate_up_sm120_ref,
    fused_shared_down_gated_nvfp4_b1_ref, fused_shared_down_gated_nvfp4_batched_ref,
    fused_shared_gate_up_swiglu_nvfp4_fp16x_ref, fused_swiglu_nvfp4_gemv,
    fused_top8_and_shared_down_sm120_ref, gdn_replay_all30_sm120_ref,
    gdn_rmsnorm_silu_gate_d128_ref, gdn_rmsnorm_silu_gate_fp16_d128_ref, gemv_nvfp4_fp16x_b4_ref,
    gemv_nvfp4_fp16x_b8_ref, gemv_nvfp4_lmhead_shortlist_argmax_b1_ref,
    gemv_nvfp4_lmhead_shortlist_topk_b1_ref, gemv_nvfp4_lmhead_topk_batched_ref,
    gpu_argmax_batch_vocab_ref, gpu_mtp_greedy_verify_ref, gpu_mtp_stochastic_verify_ref,
    gpu_topk_softmax_filter_reduce_ref, moe_group_experts_ref, moe_nvfp4_direct_batched_ref,
    moe_router_top8_256_fast_ref, mtp_advance_ctrl_ref, nvfp4_gemv, nvfp4_gemv_splitk,
    philox_u01_ref, qsa_flash_attention_selected, qsa_select_top_k_blocks, qsa_sparse_attention,
    quantize_f32_to_nvfp4_block16_swizzled, quantize_f32_to_nvfp4_block16_swizzled_padded,
    quantize_kv_head_to_fp8, splice_ple_conv_state_after_reject_inplace_ref,
    splice_ple_conv_state_after_reject_ref, vit_2d_rope_attn_bf16_tiled, vit_2d_rope_attn_f32_ref,
};
pub use ptx_kernels::{
    PTX_FUSED_PARTIAL_ROPE_KV_SCATTER, PTX_FUSED_PLE_GATE_VALUE, PTX_FUSED_RMSNORM_HC_MIX,
    PdlConfig, PtxKernelSpec, TileShape, all_kernel_specs, pdl_enabled_ptx,
    recommended_swizzle_group_m, swizzle_cta_id, unswizzle_cta_id,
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
    #[error("unsupported CUDA backend operation: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, KernelError>;
