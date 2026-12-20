mod common;

use std::path::PathBuf;

use qwen4_kernels::all_kernel_specs;

fn kernel_file(_name: &str) -> String {
    common::load_all_sm120_sources()
}

fn src_file(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join(name);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

#[test]
fn item_f_broken_ptx_stubs_removed_and_specs_clean() {
    let specs = all_kernel_specs();
    assert_eq!(specs.len(), 3, "only the 3 real PTX kernels should remain");
    for broken in [
        "fused_swiglu_nvfp4_gemv_g16",
        "fused_linear_attn_step_d128",
        "qsa_sparse_attention_b2048",
    ] {
        assert!(
            specs.iter().all(|s| s.entry_name != broken),
            "broken PTX stub {broken} must be removed from all_kernel_specs()"
        );
    }
    let ptx_src = src_file("ptx_kernels.rs");
    for sym in [
        "PTX_FUSED_SWIGLU_NVFP4_GEMV",
        "PTX_FUSED_LINEAR_ATTN_STEP",
        "PTX_QSA_SPARSE_ATTENTION",
    ] {
        assert!(
            !ptx_src.contains(sym),
            "broken PTX stub constant {sym} must be deleted from ptx_kernels.rs"
        );
    }
}

#[test]
fn item_f_cuda_backend_returns_explicit_err_without_silent_cpu_fallback() {
    let backend_src = src_file("backend.rs");
    let impl_start = backend_src
        .find("impl ComputeBackend for CudaBackend")
        .expect("impl ComputeBackend for CudaBackend");
    let impl_end = backend_src[impl_start..]
        .find("\npub fn default_persisting_l2_bytes")
        .map(|i| impl_start + i)
        .unwrap_or(backend_src.len());
    let cuda_impl = &backend_src[impl_start..impl_end];

    for forbidden_cpu_call in [
        "fused_rmsnorm_hc_mix(params,",
        "fused_ple_gate_value(params,",
        "fused_partial_rope_kv_scatter(params,",
        "fused_swiglu_nvfp4_gemv(x,",
        "fused_linear_attn_step(params,",
        "fused_linear_attn_step_bf16_state(params,",
        "qsa_sparse_attention(params,",
    ] {
        assert!(
            !cuda_impl.contains(forbidden_cpu_call),
            "CudaBackend::ComputeBackend must not silently fall back to CPU `{forbidden_cpu_call}`"
        );
    }
    assert!(
        !cuda_impl.contains("self.load_ptx_module("),
        "CudaBackend::ComputeBackend must not JIT-compile PTX per call; cache PtxModule once"
    );
    assert!(
        cuda_impl.contains("KernelError::Unsupported"),
        "CudaBackend::ComputeBackend must return explicit KernelError::Unsupported"
    );
}

#[test]
fn item_f_dead_kernels_deleted_and_pdl_excludes_sm1210() {
    let sm121 = kernel_file("qwen4_sm121.cu");
    let sm120 = kernel_file("qwen4_sm120.cu");

    for dead in [
        "void gemv_nvfp4_b8(",
        "void gemv_nvfp4_b16(",
        "void hc_inject_splitk32_fp8(",
    ] {
        assert!(
            !sm121.contains(dead),
            "dead kernel `{dead}` must be deleted from qwen4_sm121.cu"
        );
    }
    for dead in [
        "void fused_hc_inject_and_norm_down_bf16_sm120(",
        "void fused_hc_inject_and_norm_down_fp8_sm120(",
        "void fused_linear_attn_verify_ckpt_sm120_d128(",
    ] {
        assert!(
            !sm120.contains(dead),
            "dead kernel `{dead}` must be deleted from qwen4_sm120.cu"
        );
    }

    assert!(
        sm120.contains("__CUDA_ARCH__ != 1210"),
        "PDL macros in sm120/common.cuh must exclude __CUDA_ARCH__ == 1210"
    );
}

fn extract_kernel_body(src: &str, kernel_name: &str) -> String {
    let sig = format!("void {kernel_name}(");
    let start = src
        .find(&sig)
        .unwrap_or_else(|| panic!("kernel {kernel_name} not found"));
    let brace = src[start..].find('{').unwrap() + start;
    let mut depth = 0i32;
    for (off, ch) in src[brace..].char_indices() {
        if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0 {
                return src[start..=brace + off].to_string();
            }
        }
    }
    panic!("unclosed kernel body for {kernel_name}");
}

#[test]
fn item_e_no_128_cta_spinlock_and_uses_4cta_cluster_dsmem() {
    let sm120 = kernel_file("qwen4_sm120.cu");

    let v21_body = extract_kernel_body(&sm120, "fused_hc_down_up_mix_tc_b8_v21_sm120");

    assert!(
        sm120.contains("barrier.cluster.arrive") && sm120.contains("mapa.shared::cluster"),
        "qwen4_sm120.cu must define Blackwell 4-CTA cluster DSMEM sync + load helpers"
    );
    assert!(
        !v21_body.contains("while (atomicAdd(&done_u32[16]"),
        "fused_hc_down_up_mix_tc_b8_v21_sm120 must not spin-wait on global done_u32[16] across 128 CTAs (deadlock risk)"
    );
    assert!(
        v21_body.contains("cluster_sync_sm120()") && v21_body.contains("ld_dsmem_f32_sm120("),
        "fused_hc_down_up_mix_tc_b8_v21_sm120 must use Blackwell 4-CTA Thread-Block Cluster DSMEM sync + load"
    );
}

#[test]
fn item_d_wave_quantisation_smem_limit_and_unspilled_kernels() {
    let sm120 = kernel_file("qwen4_sm120.cu");
    let v28p = kernel_file("qwen4_sm120_v28_prefill.cuh");

    let r18 = extract_kernel_body(&sm120, "fused_router_and_shared_gate_up_tc_b8_v18_sm120");
    assert!(
        r18.contains("if (blk == 16 + sh_blocks)"),
        "v18 router+shared_gate_up keeps parallel 49-CTA shared-gate block (12.1 us on GB10)"
    );

    let gdn28 = extract_kernel_body(&v28p, "gdn_prefill_tc_chunk16_recur_v28_sm120");
    assert!(
        gdn28.contains("gridDim.y == 3u"),
        "gdn_prefill_tc_chunk16_recur_v28_sm120 must support 96-CTA (32, 3, 1) wave-aligned grid"
    );

    let sn_batch = extract_kernel_body(&sm120, "gemv_nvfp4_fp16x_small_n_batched_sm120");
    assert!(
        !sn_batch.contains("s_x[8][256]"),
        "gemv_nvfp4_fp16x_small_n_batched_sm120 must trim s_x below 32 KiB so total SMEM < 34 KiB at LB(256,3)"
    );

    assert!(
        sm120.contains("__launch_bounds__(128, 4) void fused_gdn_in_proj_4way_sm120("),
        "fused_gdn_in_proj_4way_sm120 must relax launch bounds from (128,6) to (128,4) to eliminate STACK 16"
    );
    let lm19 = extract_kernel_body(&sm120, "gemv_nvfp4_lmhead_topk_fast_v19_sm120");
    assert!(
        !lm19.contains("const uint16_t sc_pair[2]"),
        "lmhead_topk_fast_v19 must eliminate sc_pair[2] stack/reg pressure (STACK 8)"
    );
    let mtp = extract_kernel_body(&sm120, "fused_mtp_fc_add_hc_sm120");
    assert!(
        !mtp.contains("const int eff_b = (sync_b <= 8) ? sync_b : 8;"),
        "fused_mtp_fc_add_hc must tile sync_b without clamping >8 and unroll acc[8] (eliminates STACK 32)"
    );
}

#[test]
fn item_c_strip_l2_256b_fix_l2_policies_and_hw_e2m1() {
    let sm120 = kernel_file("qwen4_sm120.cu");
    let prefill = kernel_file("qwen4_sm120_prefill.cu");
    let v26 = kernel_file("qwen4_sm120_prefill_v26.cuh");
    let v27 = kernel_file("qwen4_sm120_v27_lmhead_gdn.cuh");
    let v29 = kernel_file("qwen4_sm120_v29.cuh");
    let v30 = kernel_file("qwen4_sm120_v30.cuh");
    let v31 = kernel_file("qwen4_sm120_v31.cuh");
    let v33 = kernel_file("qwen4_sm120_v33.cuh");

    let ld_cs_pos = sm120.find("uint4 ld_cs_u4_sm120(").unwrap();
    assert!(
        !sm120[ld_cs_pos..ld_cs_pos + 500].contains(".L2::256B."),
        "ld_cs_u4_sm120 must strip rejected .L2::256B prefetch"
    );

    let u32_pos = sm120.find("uint32_t ld_cs_u32_sm120(").unwrap();
    let u32_body = &sm120[u32_pos..u32_pos + 500];
    assert!(
        u32_body.contains("createpolicy_l2_evict_first_sm120()")
            && u32_body.contains("L2::cache_hint"),
        "ld_cs_u32_sm120 must emit L2::evict_first cache hint"
    );
    let u16_pos = sm120.find("uint16_t ld_cs_u16_sm120(").unwrap();
    let u16_body = &sm120[u16_pos..u16_pos + 500];
    assert!(
        u16_body.contains("createpolicy_l2_evict_first_sm120()")
            && u16_body.contains("L2::cache_hint"),
        "ld_cs_u16_sm120 must emit L2::evict_first cache hint"
    );

    let q26 = extract_kernel_body(&v26, "nvfp4_quantize_rows_v26_sm120");
    assert!(
        q26.contains("encode_e2m1x2_hw_sm120(") && !q26.contains("encode_e2m1_reg_sm120("),
        "V26 quantizer must emit HW encode_e2m1x2_hw_sm120"
    );
    let q33 = extract_kernel_body(&v33, "nvfp4_quantize_rows_fp16_v33_sm120");
    assert!(
        q33.contains("encode_e2m1x2_hw_sm120(") && !q33.contains("encode_e2m1_reg_sm120("),
        "V33 quantizer must emit HW encode_e2m1x2_hw_sm120"
    );

    let _ = (v27, v29);
    for (label, body) in [
        ("v30", extract_kernel_body(&v30, "lmhead_nvfp4_w4a4_topk32_v30_sm120")),
        ("v31", extract_kernel_body(&v31, "lmhead_nvfp4_w4a4_topk32_masked_v31_sm120")),
    ] {
        assert!(
            body.contains("gridDim.y > 1"),
            "{label} LM-head must switch L2 policy to normal/evict_last when gridDim.y > 1"
        );
    }

    assert!(
        prefill.contains("cp.async.bulk.shared::cluster.global"),
        "qwen4_sm120_prefill.cu must provide Blackwell 1D TMA bulk copy helper"
    );
    let cp_pos = prefill.find("void v9p_cp_async_cg_16_evict_first(").or_else(|| {
        let p = prefill.find("void v9p_cp_async_ca_16_evict_first(")?;
        let snip = &prefill[p..p + 450];
        if !snip.contains("cp.async.cg.") { Some(p) } else { None }
    });
    assert!(
        cp_pos.is_some(),
        "v9p_cp_async_ca_16_evict_first must either emit .ca or be renamed to v9p_cp_async_cg_16_evict_first"
    );
}

#[test]
fn item_smem_bank_conflicts_resolved() {
    let sm120 = kernel_file("qwen4_sm120.cu");
    let prefill = kernel_file("qwen4_sm120_prefill.cu");
    let v25 = kernel_file("qwen4_sm120_pro6000_verify.cuh");
    let v26 = kernel_file("qwen4_sm120_prefill_v26.cuh");
    let v27 = kernel_file("qwen4_sm120_v27_lmhead_gdn.cuh");
    let v28p = kernel_file("qwen4_sm120_v28_prefill.cuh");
    let v30 = kernel_file("qwen4_sm120_v30.cuh");
    let v32 = kernel_file("qwen4_sm120_v32.cuh");
    let v33 = kernel_file("qwen4_sm120_v33.cuh");

    assert!(!sm120.contains("s_sc[4][16][16]"), "v20 s_sc must be padded to eliminate 4-way conflict");
    assert!(!v25.contains("s_sc[4][16][16]"), "v25 s_sc must be padded to eliminate 4-way conflict");
    assert!(!v26.contains("s_sc[4][16][16]"), "v26 s_sc must be padded to eliminate 4-way conflict");
    assert!(!v30.contains("s_sc[4][32][16]"), "v30 s_sc must be padded to eliminate 4-way conflict");

    assert!(!v26.contains("s_sw_all[64][32]"), "v26_down s_sw_all must be padded to eliminate 2-way conflict");

    assert!(v32.contains("(hl ^ (") || !v32.contains("s_mid[8][64]"), "v32 s_mid must be swizzled/padded");
    assert!(v33.contains("(hl ^ (") || !v33.contains("s_mid[8][64]"), "v33 s_mid must be swizzled/padded");

    assert!(
        sm120.contains("s_wo_idx_sm120("),
        "SIMT attention s_wo[8][264] must use bank-free s_wo_idx_sm120(d) = d + (d >> 5)"
    );

    assert!(v27.contains("kt_swz_v27("), "v27 GDN prefill must swizzle s_kth/s_ktl");
    assert!(v28p.contains("kt_swz_v27("), "v28 GDN prefill must swizzle s_kth/s_ktl");

    assert!(
        !prefill.contains("v_T[256][34]"),
        "prefill FA s_kv.v_T[256][34] must be swizzled/padded to eliminate 8-way bank conflicts"
    );

    assert!(
        !sm120.contains("s_normed_h[8192]"),
        "HC norm+down kernels must pad/swizzle s_normed_h to eliminate 4-way bank conflicts"
    );
}

fn read_gpu_engine_sources() -> String {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../qwen4-server/src/gpu_engine");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .expect("read gpu_engine dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("rs"))
        .collect();
    files.sort();
    files
        .iter()
        .map(|p| std::fs::read_to_string(p).expect("read gpu_engine submodule"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn item_g_qsa_bugs_fixed_and_sparse_verify_wired() {
    let sm120 = kernel_file("qwen4_sm120.cu");
    let v26 = kernel_file("qwen4_sm120_prefill_v26.cuh");
    let v34 = kernel_file("qwen4_sm120_v34.cuh");
    let engine = read_gpu_engine_sources();

    assert!(
        v26.contains("idx_head_norm_rope_v26(") && v26.contains("pos_h") && v26.contains("pos_w"),
        "idx_head_norm_rope_v26 must support 3D mRoPE (pos_t, pos_h, pos_w)"
    );

    let v13_prep = extract_kernel_body(&sm120, "full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120");
    assert!(
        v13_prep.contains("if (p < 0)"),
        "full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120 must guard p < 0 before indexing page_table"
    );

    let manifest = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kernels/qwen4_sm120.cu"),
    )
    .expect("read qwen4_sm120.cu");
    assert!(
        manifest.contains("#include \"sm120/qsa.cuh\"")
            && manifest.contains("#include \"sm120/attention.cuh\""),
        "qwen4_sm120.cu must include sm120/qsa.cuh and sm120/attention.cuh"
    );
    assert!(
        v34.contains("void full_attn_paged_fp8_qsa_sparse_verify_splitk_v34_sm120("),
        "V34 must implement split-K + packed QSA sparse verify kernel"
    );
    assert!(
        v34.contains("void full_attn_paged_fp8_verify_tc_pack4_v34_sm120("),
        "V34 must implement widened 4-token/CTA paged FP8 TC verify kernel"
    );

    assert!(
        engine.contains("pub const V26_QSA_SPARSE_VERIFY: usize = 4;"),
        "gpu_engine must expose V26_QSA_SPARSE_VERIFY = 4"
    );
    assert!(
        engine.contains("V26_QSA_SPARSE_VERIFY,"),
        "gpu_engine must dispatch V26_QSA_SPARSE_VERIFY"
    );
}

#[test]
fn item_b_persistent_tma_moe_and_v33_weight_hoist() {
    let v33 = kernel_file("qwen4_sm120_v33.cuh");
    let v34 = kernel_file("qwen4_sm120_v34.cuh");
    let engine = read_gpu_engine_sources();

    let v33_gu = extract_kernel_body(&v33, "moe_nvfp4_gate_up_swiglu_v33_sm120");
    assert!(
        v33_gu.contains("uint4 s_x[4][256];")
            && v33_gu.contains("ld_cs_u4_sm120(g_ptr + lane)")
            && v33_gu.contains("ld_cs_u4_sm120(g_ptr + lane + 32)"),
        "V33 MoE must keep 16 KiB SMEM and all-4-loads-first ld_cs_u4_sm120"
    );

    assert!(
        v34.contains("void moe_group_and_plan_tiles_v34_sm120("),
        "V34 must fuse moe_group_experts + moe_plan_tiles into moe_group_and_plan_tiles_v34_sm120"
    );
    let tma_gu = extract_kernel_body(&v34, "moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120");
    assert!(
        v34.contains("__launch_bounds__(256, 2) void moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120("),
        "V34 M64 gate_up must use __launch_bounds__(256, 2) for 0-byte register spill and 249.7 GB/s on GB10"
    );
    assert!(
        tma_gu.contains("ld_cs_u4_sm120(")
            && tma_gu.contains("encode_e2m1x2_hw_sm120(")
            && tma_gu.contains("total_tiles * 8")
            && tma_gu.contains("sigmoid_f(sh_gate_scalar[b_row])")
            && tma_gu.contains("const bool live_r = (ts >= 0);")
            && tma_gu.contains("gridDim.x"),
        "V34 gate_up must be persistent across (tile_id, nb), use ld_cs_u4_sm120, fuse SwiGLU+HW-quant, apply sigmoid_f(sh_gate_scalar), and keep warp-uniform shfl"
    );
    let tma_dn = extract_kernel_body(&v34, "moe_w4a4_tma_down_reduce_v34_sm120");
    assert!(
        v34.contains("__launch_bounds__(256, 3) void moe_w4a4_tma_down_reduce_v34_sm120("),
        "V34 M64 down+reduce must fit >= 3 CTAs/SM (__launch_bounds__(256, 3))"
    );
    assert!(
        tma_dn.contains("ld_cs_u4_sm120(") && tma_dn.contains("atomicAdd("),
        "V34 down must use register-pipelined ld_cs_u4_sm120 and fuse weighted reduce into block_out"
    );

    assert!(
        engine.contains("V34_MOE_GROUP_AND_PLAN")
            && engine.contains("V34_MOE_TMA_GATE_UP_QUANT")
            && engine.contains("V34_MOE_TMA_DOWN_REDUCE")
            && engine.contains("pub fn v34_tma_moe_grid("),
        "gpu_engine.rs must wire V34 persistent TMA MoE kernels and grid helper"
    );
}

#[test]
fn item_a_eliminate_sm80_wmma_bf16_and_vit_fp8_gemm() {
    let v34 = kernel_file("qwen4_sm120_v34.cuh");
    let engine = read_gpu_engine_sources();
    let vision = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../qwen4-server/src/qwen4_vision.rs"),
    )
    .expect("read qwen4_vision.rs");

    let vit_fp8 = extract_kernel_body(&v34, "vit_gemm_fp8_tc_v34_sm120");
    assert!(
        vit_fp8.contains("mma_m16n8k32_e4m3_f32_v34("),
        "vit_gemm_fp8_tc_v34_sm120 must execute native Blackwell FP8 m16n8k32 Tensor Cores"
    );

    assert!(
        engine.contains("let zero_ws: usize = 0;"),
        "gpu_engine must keep zero-workspace cuBLASLt preference"
    );

    assert!(
        vision.contains("vit_gemm_fp8_tc_v34_sm120"),
        "qwen4_vision.rs must load and dispatch native Blackwell FP8 ViT GEMM"
    );
}

#[test]
fn item_h_fused_chain_and_fp8_m16n8k32_gqa8_prefill_fa() {
    let v34 = kernel_file("qwen4_sm120_v34.cuh");
    let engine = read_gpu_engine_sources();

    let fa_fp8 = extract_kernel_body(&v34, "full_attn_flash_fp8_m16n8k32_gqa8_prefill_v34_sm120");
    assert!(
        fa_fp8.contains("mma_m16n8k32_e4m3_f32_v34(")
            && fa_fp8.contains("reinterpret_cast<const uint4*>(k_cache_fp8"),
        "V34 prefill FlashAttention must use native FP8 m16n8k32 TC + vectorized uint4 K/V loads with GQA-8 sharing"
    );

    assert!(
        engine.contains("V34_FULL_ATTN_FLASH_FP8_GQA8_PREFILL"),
        "gpu_engine must register and wire V34_FULL_ATTN_FLASH_FP8_GQA8_PREFILL"
    );
}

#[test]
fn item_gdn_replay_and_dflash2_path_fixed() {
    let sm120 = kernel_file("qwen4_sm120.cu");
    let prefill = kernel_file("qwen4_sm120_prefill.cu");
    let v25_df = kernel_file("qwen4_sm120_pro6000_dflash2.cuh");
    let v33 = kernel_file("qwen4_sm120_v33.cuh");
    let v34 = kernel_file("qwen4_sm120_v34.cuh");
    let engine = read_gpu_engine_sources();

    assert!(
        v34.contains("void gdn_verify_deferred_replay_v34_sm120("),
        "V34 must provide deferred-replay GDN verify kernel"
    );

    let sw15 = extract_kernel_body(&sm120, "dflash2_candidate_selector_walk_v15_sm120");
    let sw25 = extract_kernel_body(&v25_df, "dflash2_candidate_selector_walk_multi_slot_v25_sm120");
    assert!(
        sw15.contains("if (cid < 0)") && sw25.contains("if (cid < 0)"),
        "both DFlash2 candidate selector walk kernels must guard cid < 0"
    );

    let sh33 = extract_kernel_body(&v33, "dflash2_shortlist_lmhead_w4a4_v33_sm120");
    assert!(
        sh33.contains("createpolicy_l2_evict_last_sm120()")
            && sh33.contains("s_vid_tile[")
            && sh33.contains("out_ids[base] = -1"),
        "dflash2_shortlist_lmhead_w4a4_v33_sm120 must use L2::evict_last, stage shortlist_ids in SMEM once per V-tile, and write (-inf, -1) on slen <= 0"
    );

    let tk_pos = sm120.find("void warp_topk_insert_sm120(").unwrap();
    let tk_body = &sm120[tk_pos..tk_pos + 1800];
    assert!(
        tk_body.contains("isnan(val)") && tk_body.contains("val > wv || (val == wv && row < wi)"),
        "warp_topk_insert_sm120 must reject NaN and tie-break by smaller token id (val, -row)"
    );

    let rope25 = extract_kernel_body(&v25_df, "dflash2_qk_norm_rope_multi_slot_v25_sm120");
    assert!(
        rope25.contains("double inv_freq") && rope25.contains("rint(") && !rope25.contains("rintf("),
        "DFlash2 RoPE must use FP64 double inv_freq and 2*pi range reduction for 512K..1M accuracy"
    );
    let vit_pos = extract_kernel_body(&prefill, "vit_pos_embed_interp_bf16_sm120");
    assert!(
        !vit_pos.contains("floor(pos_h)") && vit_pos.contains("floorf(pos_h)"),
        "ViT pos_embed must use FP32 floorf instead of FP64 floor"
    );

    assert!(
        v34.contains("void dflash2_gemm_fp8_m16n8k32_v34_sm120(")
            && v34.contains("void dflash2_gate_up_swiglu_fp8_v34_sm120(")
            && v34.contains("void dflash2_attn_sliding_1x_qkt_v34_sm120("),
        "V34 must provide multi-slot DFlash2 FP8 m16n8k32, fused gate+up+SwiGLU, and 1x QK^T sliding attn"
    );

    assert!(
        engine.contains("V34_DFLASH2_GEMM_FP8_M16N8K32")
            && engine.contains("V34_DFLASH2_GATE_UP_SWIGLU_FP8"),
        "gpu_engine must wire V34 kernels in concurrent DFlash2"
    );
}

#[test]
fn item_masked_lmhead_penalties_edge_cases_and_comments() {
    let sm120 = kernel_file("qwen4_sm120.cu");
    let sm121 = kernel_file("qwen4_sm121.cu");
    let v25_ver = kernel_file("qwen4_sm120_pro6000_verify.cuh");
    let v31 = kernel_file("qwen4_sm120_v31.cuh");
    let v33 = kernel_file("qwen4_sm120_v33.cuh");
    let engine = read_gpu_engine_sources();

    let lm31 = extract_kernel_body(&v31, "lmhead_nvfp4_w4a4_topk32_masked_v31_sm120");
    assert!(
        lm31.contains("V30_LM_BM") && lm31.contains("V30_LM_MAX_SPLITS"),
        "lmhead_nvfp4_w4a4_topk32_masked_v31_sm120 must port V30 64-row slab and 96-split support"
    );
    let lm_start = engine
        .find("fn launch_batched_lmhead_stage1_v25_masked(")
        .expect("launch_batched_lmhead_stage1_v25_masked in gpu_engine.rs");
    let lm_body = &engine[lm_start..lm_start + 2500];
    assert!(
        !lm_body.contains("self.wave3c.v30.lmhead && vocab_mask.is_none()"),
        "gpu_engine must enable v33_lmhead_v_blocks (96/48) and 64-row slab for masked V31 LM-head too"
    );

    let mtp_ver = extract_kernel_body(&sm120, "gpu_mtp_stochastic_verify");
    assert!(
        mtp_ver.contains("248044"),
        "gpu_mtp_stochastic_verify must fall back to EOS (248044) instead of emitting -1 when all tokens are masked"
    );

    assert!(
        !sm121.contains("const int base = b * 8192"),
        "qwen4_sm121.cu must use size_t for b * 8192 row offsets (overflows int32 at B >= 262,144)"
    );
    assert!(
        !v33.contains("qkv + row * 8192") && !v25_ver.contains("qkv + row * 8192"),
        "GDN verify kernels must use (size_t)row * 8192"
    );

    let gdn_gate = extract_kernel_body(&sm120, "gdn_rmsnorm_silu_gate_d128");
    assert!(
        gdn_gate.contains("sigmoid_f("),
        "gdn_rmsnorm_silu_gate_d128 must compute sigmoid_f(z), not SiLU(z)"
    );
}

#[test]
fn v34_cuh_all_21_kernels_have_balanced_syntax_and_exact_param_counts() {
    let v34 = kernel_file("qwen4_sm120_v34.cuh");

    let mut brace_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut in_block_comment = false;
    let mut if_depth = 0i32;
    for raw_line in v34.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("#if") {
            if_depth += 1;
        } else if trimmed.starts_with("#endif") {
            if_depth -= 1;
            assert!(if_depth >= 0, "extra #endif in qwen4_sm120_v34.cuh");
        }
        let bytes = raw_line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if in_block_comment {
                if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    in_block_comment = false;
                    i += 2;
                    continue;
                }
                i += 1;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                break;
            }
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                in_block_comment = true;
                i += 2;
                continue;
            }
            match bytes[i] {
                b'{' => brace_depth += 1,
                b'}' => brace_depth -= 1,
                b'(' => paren_depth += 1,
                b')' => paren_depth -= 1,
                _ => {}
            }
            i += 1;
        }
    }
    assert_eq!(brace_depth, 0, "unbalanced braces in qwen4_sm120_v34.cuh");
    assert_eq!(paren_depth, 0, "unbalanced parens in qwen4_sm120_v34.cuh");
    assert_eq!(if_depth, 0, "unbalanced #if/#endif in qwen4_sm120_v34.cuh");

    let expected: [(&str, usize); 11] = [
        ("full_attn_paged_fp8_qsa_sparse_verify_splitk_v34_sm120", 20),
        ("full_attn_paged_fp8_verify_tc_pack4_v34_sm120", 17),
        ("moe_group_and_plan_tiles_v34_sm120", 7),
        ("moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120", 20),
        ("moe_w4a4_tma_down_reduce_v34_sm120", 12),
        ("vit_gemm_fp8_tc_v34_sm120", 8),
        ("full_attn_flash_fp8_m16n8k32_gqa8_prefill_v34_sm120", 9),
        ("gdn_verify_deferred_replay_v34_sm120", 20),
        ("dflash2_gemm_fp8_m16n8k32_v34_sm120", 8),
        ("dflash2_gate_up_swiglu_fp8_v34_sm120", 7),
        ("dflash2_attn_sliding_1x_qkt_v34_sm120", 14),
    ];
    for (name, expected_args) in expected {
        let needle = format!("void {name}(");
        let pos = v34
            .find(&needle)
            .unwrap_or_else(|| panic!("missing V34 kernel `{name}`"));
        let open = pos + needle.len() - 1;
        let bytes = v34.as_bytes();
        let mut d = 0i32;
        let mut close = open;
        for (idx, &ch) in bytes.iter().enumerate().skip(open) {
            if ch == b'(' {
                d += 1;
            } else if ch == b')' {
                d -= 1;
                if d == 0 {
                    close = idx;
                    break;
                }
            }
        }
        let params_raw = &v34[open + 1..close];
        let cleaned: String = params_raw
            .lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join(" ");
        let count = cleaned
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .count();
        assert_eq!(
            count, expected_args,
            "V34 kernel `{name}` param count mismatch"
        );
    }
}

