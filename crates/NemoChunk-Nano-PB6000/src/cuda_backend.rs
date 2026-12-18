use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaKernelSpec {
    pub symbol: &'static str,
    pub arch: &'static str,
    pub smem_bytes: usize,
    pub max_regs_per_thread: u32,
    pub min_grid_blocks: u32,
    pub uses_pdl: bool,
    pub cold_evict_first: bool,
    pub uses_uint4_e2m1_hw_cvt: bool,
    pub fused_wide_residual_epilogue: bool,
}

#[inline]
pub const fn align_batch_for_fp4_tensor_core(m: usize) -> usize {
    if m == 0 {
        0
    } else {
        m.div_ceil(16) * 16
    }
}

#[inline]
pub const fn wave_matched_pro6000_grid(requested_blocks: u32) -> u32 {
    const SM: u32 = crate::PRO6000_SM_COUNT as u32;
    let waves = requested_blocks / SM;
    if waves == 0 { SM } else { waves * SM }
}

pub fn pro6000_sm120a_kernel_specs() -> Vec<CudaKernelSpec> {
    vec![
        CudaKernelSpec {
            symbol: "nemochonk_gemv_nvfp4_fulltile_sm120a",
            arch: "sm_120a",
            smem_bytes: 6_912,
            max_regs_per_thread: 80,
            min_grid_blocks: 1_128,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: true,
            fused_wide_residual_epilogue: true,
        },
        CudaKernelSpec {
            symbol: "nemochonk_gdp_householder3_decode_sm120a",
            arch: "sm_120a",
            smem_bytes: 2_096,
            max_regs_per_thread: 48,
            min_grid_blocks: 192,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: true,
        },
        CudaKernelSpec {
            symbol: "nemochonk_gdp_wy_chunk64_prefill_sm120a",
            arch: "sm_120a",
            smem_bytes: 64 * 1024,
            max_regs_per_thread: 64,
            min_grid_blocks: 192,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_gdp_rollback_all32_sm120a",
            arch: "sm_120a",
            smem_bytes: 0,
            max_regs_per_thread: 32,
            min_grid_blocks: 768,
            uses_pdl: false,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_dsa_mqa_16head_fused_fp8kv_sm120a",
            arch: "sm_120a",
            smem_bytes: 2 * 1024,
            max_regs_per_thread: 64,
            min_grid_blocks: 192,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_dsa_fp8_indexer_topk_sm120a",
            arch: "sm_120a",
            smem_bytes: 32 * 1024,
            max_regs_per_thread: 64,
            min_grid_blocks: 192,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_dsa_coarse_superblock_sm120a",
            arch: "sm_120a",
            smem_bytes: 32 * 1024,
            max_regs_per_thread: 64,
            min_grid_blocks: 256,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_moe_parallel_group_pairs_sm120a",
            arch: "sm_120a",
            smem_bytes: 8 * 1024,
            max_regs_per_thread: 32,
            min_grid_blocks: 1,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_wide_residual_mix_sm120a",
            arch: "sm_120a",
            smem_bytes: 16 * 1024,
            max_regs_per_thread: 48,
            min_grid_blocks: 192,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: true,
        },
        CudaKernelSpec {
            symbol: "nemochonk_argmax_multicta_sm120a",
            arch: "sm_120a",
            smem_bytes: 64,
            max_regs_per_thread: 32,
            min_grid_blocks: 192,
            uses_pdl: false,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_gpu_sample_topp_minp_sm120a",
            arch: "sm_120a",
            smem_bytes: 64,
            max_regs_per_thread: 48,
            min_grid_blocks: 192,
            uses_pdl: false,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_lmhead_draft_shortlist_sm120a",
            arch: "sm_120a",
            smem_bytes: 16 * 1024,
            max_regs_per_thread: 64,
            min_grid_blocks: 256,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: true,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_moe_router_fp8_topk10_sm120a",
            arch: "sm_120a",
            smem_bytes: 6_912,
            max_regs_per_thread: 64,
            min_grid_blocks: 188,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_gemv_nvfp4_tma_warp_spec_sm120a",
            arch: "sm_120a",
            smem_bytes: 39_424,
            max_regs_per_thread: 64,
            min_grid_blocks: 188,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: true,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_shortcut_moe_preload_l2_sm120a",
            arch: "sm_120a",
            smem_bytes: 0,
            max_regs_per_thread: 32,
            min_grid_blocks: 188,
            uses_pdl: false,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_mxf4nvf4_gemm_prefill_sm120a",
            arch: "sm_120a",
            smem_bytes: 96 * 1024,
            max_regs_per_thread: 128,
            min_grid_blocks: 256,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: true,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_embed_wide_init_sm120a",
            arch: "sm_120a",
            smem_bytes: 0,
            max_regs_per_thread: 32,
            min_grid_blocks: 188,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: true,
        },
        CudaKernelSpec {
            symbol: "nemochonk_wide_res_read_rmsnorm_sm120a",
            arch: "sm_120a",
            smem_bytes: 64,
            max_regs_per_thread: 32,
            min_grid_blocks: 188,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: true,
        },
        CudaKernelSpec {
            symbol: "nemochonk_wide_res_write_sm120a",
            arch: "sm_120a",
            smem_bytes: 0,
            max_regs_per_thread: 32,
            min_grid_blocks: 188,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: true,
        },
        CudaKernelSpec {
            symbol: "nemochonk_wide_res_readout_rmsnorm_sm120a",
            arch: "sm_120a",
            smem_bytes: 256,
            max_regs_per_thread: 40,
            min_grid_blocks: 188,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: true,
        },
        CudaKernelSpec {
            symbol: "nemochonk_quantize_bf16_to_nvfp4_swizzled_sm120a",
            arch: "sm_120a",
            smem_bytes: 0,
            max_regs_per_thread: 48,
            min_grid_blocks: 188,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_gemv_bf16_sm120a",
            arch: "sm_120a",
            smem_bytes: 6_912,
            max_regs_per_thread: 48,
            min_grid_blocks: 188,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_gdp_conv1d_silu_sm120a",
            arch: "sm_120a",
            smem_bytes: 0,
            max_regs_per_thread: 40,
            min_grid_blocks: 188,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_gdp_o_norm_gated_sm120a",
            arch: "sm_120a",
            smem_bytes: 32,
            max_regs_per_thread: 32,
            min_grid_blocks: 192,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_dsa_kv_write_superblock_fp8_sm120a",
            arch: "sm_120a",
            smem_bytes: 128,
            max_regs_per_thread: 40,
            min_grid_blocks: 188,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_dsa_splitk_merge_sm120a",
            arch: "sm_120a",
            smem_bytes: 0,
            max_regs_per_thread: 32,
            min_grid_blocks: 192,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_lmhead_fp8_block32_precompute_bounds_sm120a",
            arch: "sm_120a",
            smem_bytes: 0,
            max_regs_per_thread: 48,
            min_grid_blocks: 1_504,
            uses_pdl: false,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_lmhead_fp8_block32_cauchy_exact_sm120a",
            arch: "sm_120a",
            smem_bytes: 7_168,
            max_regs_per_thread: 64,
            min_grid_blocks: 940,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_moe_w2_parallel10_zeroskip_sm120a",
            arch: "sm_120a",
            smem_bytes: 9_232,
            max_regs_per_thread: 64,
            min_grid_blocks: 1_920,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: true,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_moe_w2_reduce10_sm120a",
            arch: "sm_120a",
            smem_bytes: 0,
            max_regs_per_thread: 24,
            min_grid_blocks: 188,
            uses_pdl: true,
            cold_evict_first: false,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_lmhead_fp8_subspace_minp_cauchy_exact_sm120a",
            arch: "sm_120a",
            smem_bytes: 7_168,
            max_regs_per_thread: 64,
            min_grid_blocks: 940,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: false,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_lmhead_nvfp4_draft_prescreen_fp8_exact_sm120a",
            arch: "sm_120a",
            smem_bytes: 6_912,
            max_regs_per_thread: 72,
            min_grid_blocks: 1_128,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: true,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_wide_res_read_rmsnorm_gemv_nvfp4_sm120a",
            arch: "sm_120a",
            smem_bytes: 7_040,
            max_regs_per_thread: 64,
            min_grid_blocks: 752,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: true,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_moe_prologue_mega_gemv_sm120a",
            arch: "sm_120a",
            smem_bytes: 6_912,
            max_regs_per_thread: 64,
            min_grid_blocks: 1_344,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: true,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_moe_w1_w2_persistent_188cta_sm120a",
            arch: "sm_120a",
            smem_bytes: 1_728,
            max_regs_per_thread: 64,
            min_grid_blocks: 752,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: true,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_moe_epilogue_reduce10_latent_up_wide_write_sm120a",
            arch: "sm_120a",
            smem_bytes: 10_944,
            max_regs_per_thread: 64,
            min_grid_blocks: 768,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: true,
            fused_wide_residual_epilogue: true,
        },
        CudaKernelSpec {
            symbol: "nemochonk_moe_grouped_w1_fp4_tc_splitk_sm120a",
            arch: "sm_120a",
            smem_bytes: 7_424,
            max_regs_per_thread: 64,
            min_grid_blocks: 1_280,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: true,
            fused_wide_residual_epilogue: false,
        },
        CudaKernelSpec {
            symbol: "nemochonk_moe_grouped_w2_fp4_tc_splitk_sm120a",
            arch: "sm_120a",
            smem_bytes: 5_632,
            max_regs_per_thread: 64,
            min_grid_blocks: 752,
            uses_pdl: true,
            cold_evict_first: true,
            uses_uint4_e2m1_hw_cvt: true,
            fused_wide_residual_epilogue: false,
        },
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeFp4SplitKPlan {
    pub active_tiles: usize,
    pub split_k: usize,
    pub total_ctas: usize,
    pub sm_fill_pct: usize,
}

#[inline]
pub const fn plan_moe_fp4_splitk_dispatch(active_tiles: usize, sm_count: usize) -> MoeFp4SplitKPlan {
    if active_tiles == 0 || sm_count == 0 {
        return MoeFp4SplitKPlan {
            active_tiles: 0,
            split_k: 1,
            total_ctas: 0,
            sm_fill_pct: 0,
        };
    }
    let split_k = if active_tiles * 3 <= sm_count {
        3
    } else if active_tiles * 2 <= sm_count + 16 {
        2
    } else {
        1
    };
    let total_ctas = active_tiles * split_k;
    let fill = (total_ctas * 100) / sm_count;
    let sm_fill_pct = if fill > 100 { 100 } else { fill };
    MoeFp4SplitKPlan {
        active_tiles,
        split_k,
        total_ctas,
        sm_fill_pct,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedGraphNodeInventory {
    pub embed_and_final_nodes: usize,
    pub gdp_block_nodes: usize,
    pub dsa_block_nodes: usize,
    pub dense_ffn_nodes: usize,
    pub moe_block_nodes: usize,
    pub lm_head_and_sample_nodes: usize,
}

impl FusedGraphNodeInventory {

    pub const fn pro6000_v2_unfused() -> Self {
        Self {
            embed_and_final_nodes: 2,
            gdp_block_nodes: 96,
            dsa_block_nodes: 24,
            dense_ffn_nodes: 8,
            moe_block_nodes: 138,
            lm_head_and_sample_nodes: 2,
        }
    }

    pub const fn pro6000_v3_fused() -> Self {
        Self {
            embed_and_final_nodes: 2,
            gdp_block_nodes: 32,
            dsa_block_nodes: 16,
            dense_ffn_nodes: 8,
            moe_block_nodes: 56,
            lm_head_and_sample_nodes: 2,
        }
    }

    pub const fn total_nodes(self) -> usize {
        self.embed_and_final_nodes
            + self.gdp_block_nodes
            + self.dsa_block_nodes
            + self.dense_ffn_nodes
            + self.moe_block_nodes
            + self.lm_head_and_sample_nodes
    }
}

pub const CUBLASLT_FP4_MIN_BATCH_SM120A: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DenseLinearDispatch {
    FullTileNvfp4Gemv,
    CublasLtFp4TensorCore { m_padded: usize },
}

#[inline]
pub const fn select_dense_linear_dispatch_sm120a(
    m: usize,
    k: usize,
    n: usize,
) -> DenseLinearDispatch {
    if m >= CUBLASLT_FP4_MIN_BATCH_SM120A && k.is_multiple_of(32) && n.is_multiple_of(16) {
        DenseLinearDispatch::CublasLtFp4TensorCore {
            m_padded: align_batch_for_fp4_tensor_core(m),
        }
    } else {
        DenseLinearDispatch::FullTileNvfp4Gemv
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Pro6000KernelManifestEntry {
    pub symbol: &'static str,
    pub dynamic_smem_bytes: usize,
    pub min_grid_blocks: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Pro6000KernelManifest {
    pub kernels: Vec<Pro6000KernelManifestEntry>,
}

impl Pro6000KernelManifest {
    pub fn default_pro6000() -> Self {
        let kernels = pro6000_sm120a_kernel_specs()
            .into_iter()
            .map(|s| Pro6000KernelManifestEntry {
                symbol: s.symbol,
                dynamic_smem_bytes: s.smem_bytes,
                min_grid_blocks: s.min_grid_blocks,
            })
            .collect();
        Self { kernels }
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    pub fn nemochonk_pro6000_sm120a_runtime_version() -> i32;
}

pub const fn cuda_enabled() -> bool {
    cfg!(feature = "cuda")
}
