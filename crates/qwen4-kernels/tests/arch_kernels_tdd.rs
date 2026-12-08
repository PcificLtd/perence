//! TDD test suite for the Blackwell GB10 (`sm_121a`) / `sm_120a` kernel architecture fixes
//! (Items A-H plus GDN replay, SMEM bank conflicts, DFlash2, masked LM-head, GPU penalties,
//! edge-case safety, and naming/comment consistency).

use std::path::PathBuf;

use qwen4_kernels::all_kernel_specs;

fn kernel_file(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("kernels")
        .join(name);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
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
        .find("\n/// Persisting-L2 ceiling")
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

    // PDL macro must exclude __CUDA_ARCH__ == 1210 (GB10 sm_121a).
    let pdl_region = &sm120[..sm120.find("mid_swz_v13_sm120").unwrap_or(1500)];
    assert!(
        pdl_region.contains("__CUDA_ARCH__ != 1210"),
        "PDL macros in qwen4_sm120.cu must exclude __CUDA_ARCH__ == 1210"
    );
    assert!(
        pdl_region.contains("-gencode arch=compute_121a,code=sm_121a")
            || sm120[..600].contains("-gencode arch=compute_121a,code=sm_121a"),
        "qwen4_sm120.cu compile comment must document -gencode arch=compute_121a,code=sm_121a"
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
    let v30 = kernel_file("qwen4_sm120_v30.cuh");

    let v21_body = extract_kernel_body(&sm120, "fused_hc_down_up_mix_tc_b8_v21_sm120");
    let v30_body = extract_kernel_body(&v30, "fused_hc_down_up_mix_b16_v30_sm120");

    assert!(
        sm120.contains("barrier.cluster.arrive") && sm120.contains("mapa.shared::cluster"),
        "qwen4_sm120.cu must define Blackwell 4-CTA cluster DSMEM sync + load helpers"
    );
    for (name, body) in [
        ("fused_hc_down_up_mix_tc_b8_v21_sm120", &v21_body),
        ("fused_hc_down_up_mix_b16_v30_sm120", &v30_body),
    ] {
        assert!(
            !body.contains("while (atomicAdd(&done_u32[16]"),
            "{name} must not spin-wait on global done_u32[16] across 128 CTAs (deadlock risk)"
        );
        assert!(
            body.contains("cluster_sync_sm120()") && body.contains("ld_dsmem_f32_sm120("),
            "{name} must use Blackwell 4-CTA Thread-Block Cluster DSMEM sync + load"
        );
    }
}

#[test]
fn item_d_wave_quantisation_smem_limit_and_unspilled_kernels() {
    let sm120 = kernel_file("qwen4_sm120.cu");
    let v28p = kernel_file("qwen4_sm120_v28_prefill.cuh");
    let v30 = kernel_file("qwen4_sm120_v30.cuh");

    // 1. Router + shared gate/up keeps parallel 49th CTA (GB10 A/B proved 49 <= 192 slots is
    //    already 1.00 wave at 12.1 us vs 14.6 us when serialized onto CTA 0).
    let r18 = extract_kernel_body(&sm120, "fused_router_and_shared_gate_up_tc_b8_v18_sm120");
    assert!(
        r18.contains("if (blk == 16 + sh_blocks)"),
        "v18 router+shared_gate_up keeps parallel 49-CTA shared-gate block (12.1 us on GB10)"
    );
    let r30 = extract_kernel_body(&v30, "fused_router_and_shared_gate_up_b16_v30_sm120");
    assert!(
        r30.contains("if (blk == 16 + sh_blocks)"),
        "v30 router+shared_gate_up keeps parallel 49-CTA shared-gate block"
    );

    // 2. GDN prefill v28 supports 96-CTA (32, 3, 1) exact wave on 48-SM GB10.
    let gdn28 = extract_kernel_body(&v28p, "gdn_prefill_tc_chunk16_recur_v28_sm120");
    assert!(
        gdn28.contains("gridDim.y == 3u"),
        "gdn_prefill_tc_chunk16_recur_v28_sm120 must support 96-CTA (32, 3, 1) wave-aligned grid"
    );

    // 3. gemv_nvfp4_fp16x_small_n_batched_sm120 trims SMEM < 34 KiB (fits 3 CTAs/SM <= 100 KiB).
    let sn_batch = extract_kernel_body(&sm120, "gemv_nvfp4_fp16x_small_n_batched_sm120");
    assert!(
        !sn_batch.contains("s_x[8][256]"),
        "gemv_nvfp4_fp16x_small_n_batched_sm120 must trim s_x below 32 KiB so total SMEM < 34 KiB at LB(256,3)"
    );

    // 4. 5 stack-spilling kernels un-spilled:
    assert!(
        sm120.contains("__launch_bounds__(128, 4) void fused_gdn_in_proj_4way_sm120("),
        "fused_gdn_in_proj_4way_sm120 must relax launch bounds from (128,6) to (128,4) to eliminate STACK 16"
    );
    assert!(
        sm120.contains("__launch_bounds__(256, 4) void gemv_nvfp4_fp16x_small_n_b2_sm120("),
        "gemv_nvfp4_fp16x_small_n_b2_sm120 must relax launch bounds from (256,6) to (256,4) to eliminate STACK 40"
    );
    let lm19 = extract_kernel_body(&sm120, "gemv_nvfp4_lmhead_topk_fast_v19_sm120");
    assert!(
        !lm19.contains("const uint16_t sc_pair[2]"),
        "lmhead_topk_fast_v19 must eliminate sc_pair[2] stack/reg pressure (STACK 8)"
    );
    let hc14 = extract_kernel_body(&sm120, "fused_hc_inject_norm_down_v14_sm120");
    assert!(
        !hc14.contains("uint2 wq[4];"),
        "hc_inject_norm_down_v14 must move wq[4]/sq[4] out of live registers (STACK 80)"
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

    // 1. Strip rejected .L2::256B prefetch from all PTX loads.
    assert!(
        !sm120.contains(".L2::256B."),
        "qwen4_sm120.cu must strip rejected .L2::256B prefetch from PTX load helpers"
    );

    // 2. ld_cs_u16_sm120 and ld_cs_u32_sm120 must emit L2::evict_first cache hint.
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

    // 3. Hardware E2M1 quantizer in V26 and V33.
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

    // 4. V27-V31 LM-head kernels keep vocab shared in L2 whenever gridDim.y > 1.
    for (label, body) in [
        ("v27", extract_kernel_body(&v27, "lmhead_nvfp4_w4a4_topk32_v27_sm120")),
        ("v29", extract_kernel_body(&v29, "lmhead_nvfp4_w4a4_topk32_v29_sm120")),
        ("v30", extract_kernel_body(&v30, "lmhead_nvfp4_w4a4_topk32_v30_sm120")),
        ("v31", extract_kernel_body(&v31, "lmhead_nvfp4_w4a4_topk32_masked_v31_sm120")),
    ] {
        assert!(
            body.contains("gridDim.y > 1"),
            "{label} LM-head must switch L2 policy to normal/evict_last when gridDim.y > 1"
        );
    }

    // 5. v9p_cp_async_ca_16_evict_first must not silently emit .cg when named .ca, and 1D TMA helper exists.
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

    // 1. s_sc padded from [16] to [24] in v20/v25/v26/v30 attention.
    assert!(!sm120.contains("s_sc[4][16][16]"), "v20 s_sc must be padded to eliminate 4-way conflict");
    assert!(!v25.contains("s_sc[4][16][16]"), "v25 s_sc must be padded to eliminate 4-way conflict");
    assert!(!v26.contains("s_sc[4][16][16]"), "v26 s_sc must be padded to eliminate 4-way conflict");
    assert!(!v30.contains("s_sc[4][32][16]"), "v30 s_sc must be padded to eliminate 4-way conflict");

    // 2. s_sw_all[64][32] padded to [64][36] in v26_down.
    assert!(!v26.contains("s_sw_all[64][32]"), "v26_down s_sw_all must be padded to eliminate 2-way conflict");

    // 3. s_mid in v32/v33 down uses zero-conflict XOR swizzle `hl ^ (j << 1)` or padded stride.
    assert!(v32.contains("(hl ^ (") || !v32.contains("s_mid[8][64]"), "v32 s_mid must be swizzled/padded");
    assert!(v33.contains("(hl ^ (") || !v33.contains("s_mid[8][64]"), "v33 s_mid must be swizzled/padded");

    // 4. s_wo in SIMT attention uses bank-free padded index `s_wo_idx_sm120`.
    assert!(
        sm120.contains("s_wo_idx_sm120("),
        "SIMT attention s_wo[8][264] must use bank-free s_wo_idx_sm120(d) = d + (d >> 5)"
    );

    // 5. s_kth/s_ktl in GDN prefill v27/v28/v30 use bank-conflict-free swizzle.
    assert!(v27.contains("kt_swz_v27("), "v27 GDN prefill must swizzle s_kth/s_ktl");
    assert!(v28p.contains("kt_swz_v27("), "v28 GDN prefill must swizzle s_kth/s_ktl");
    assert!(v30.contains("kt_swz_v27("), "v30 GDN prefill must swizzle s_kth/s_ktl");

    // 6. Prefill FA v_T[256][34] upgraded to conflict-free swizzled layout.
    assert!(
        !prefill.contains("v_T[256][34]"),
        "prefill FA s_kv.v_T[256][34] must be swizzled/padded to eliminate 8-way bank conflicts"
    );

    // 7. s_normed_h in HC norm+down kernels uses bank-free layout.
    assert!(
        !sm120.contains("s_normed_h[8192]"),
        "HC norm+down kernels must pad/swizzle s_normed_h to eliminate 4-way bank conflicts"
    );
}

#[test]
fn item_g_qsa_bugs_fixed_and_sparse_verify_wired() {
    let sm120 = kernel_file("qwen4_sm120.cu");
    let v26 = kernel_file("qwen4_sm120_prefill_v26.cuh");
    let v34 = kernel_file("qwen4_sm120_v34.cuh");
    let engine = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../qwen4-server/src/gpu_engine.rs"),
    )
    .expect("read gpu_engine.rs");

    // Bug #4: ceil max_blocks + 3D mRoPE support in QSA indexer prep.
    let prep = extract_kernel_body(&v26, "qsa_indexer_prep_pool_v26_sm120");
    assert!(
        prep.contains("(max_tokens + 3) >> 2"),
        "qsa_indexer_prep_pool_v26_sm120 must use ceil (max_tokens + 3) >> 2 for max_blocks"
    );
    assert!(
        v26.contains("idx_head_norm_rope_v26(") && v26.contains("pos_h") && v26.contains("pos_w"),
        "idx_head_norm_rope_v26 must support 3D mRoPE (pos_t, pos_h, pos_w)"
    );
    assert!(
        v34.contains("void qsa_indexer_prep_pool_mrope3d_v34_sm120("),
        "V34 must provide 3D mRoPE QSA indexer prep kernel"
    );

    // Bug #5: tail block forced to +INFINITY (0x7f800000u) and !isfinite filtered to 0.
    let score = extract_kernel_body(&v26, "qsa_indexer_score_topk_v26_sm120");
    assert!(
        !score.contains("1e9f"),
        "qsa_indexer_score_topk_v26_sm120 must replace 1e9f with +INFINITY (0x7f800000u)"
    );
    assert!(
        score.contains("0x7f800000u") && score.contains("isfinite"),
        "qsa_indexer_score_topk_v26_sm120 must force tail block to 0x7f800000u and filter !isfinite"
    );

    // Bug #6: guard p < 0 in full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120.
    let v13_prep = extract_kernel_body(&sm120, "full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120");
    assert!(
        v13_prep.contains("if (p < 0)"),
        "full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120 must guard p < 0 before indexing page_table"
    );

    // V34 included in qwen4_sm120.cu + split-K/packed QSA sparse verify + widened 4-tok verify.
    assert!(
        sm120.contains("#include \"qwen4_sm120_v34.cuh\""),
        "qwen4_sm120.cu must include qwen4_sm120_v34.cuh"
    );
    assert!(
        v34.contains("void full_attn_paged_fp8_qsa_sparse_verify_splitk_v34_sm120("),
        "V34 must implement split-K + packed QSA sparse verify kernel"
    );
    assert!(
        v34.contains("void full_attn_paged_fp8_verify_tc_pack4_v34_sm120("),
        "V34 must implement widened 4-token/CTA paged FP8 TC verify kernel"
    );

    // Wire V26_QSA_SPARSE_VERIFY = 7 and V34 into gpu_engine.rs.
    assert!(
        engine.contains("pub const V26_QSA_SPARSE_VERIFY: usize = 7;"),
        "gpu_engine.rs must expose V26_QSA_SPARSE_VERIFY = 7"
    );
    assert!(
        engine.contains("V26_QSA_SPARSE_VERIFY,"),
        "gpu_engine.rs must dispatch V26_QSA_SPARSE_VERIFY"
    );
}

#[test]
fn item_b_persistent_tma_moe_and_v33_weight_hoist() {
    let v33 = kernel_file("qwen4_sm120_v33.cuh");
    let v34 = kernel_file("qwen4_sm120_v34.cuh");
    let engine = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../qwen4-server/src/gpu_engine.rs"),
    )
    .expect("read gpu_engine.rs");

    // 1. V33 MoE gate_up_swiglu keeps 16 KiB SMEM (__launch_bounds__(256, 4)) and pure streaming
    //    ld_cs_u4_sm120 (both 16 KiB SMEM weight hoist and dynamic __ldg branching regressed on GB10).
    let v33_gu = extract_kernel_body(&v33, "moe_nvfp4_gate_up_swiglu_v33_sm120");
    assert!(
        v33_gu.contains("uint4 s_x[4][256];")
            && v33_gu.contains("ld_cs_u4_sm120(g_ptr + lane)")
            && v33_gu.contains("ld_cs_u4_sm120(g_ptr + lane + 32)"),
        "V33 MoE must keep 16 KiB SMEM and all-4-loads-first ld_cs_u4_sm120"
    );

    // 2. V34 persistent grouped MoE: fused group+plan, SwiGLU+HW-quant, down+reduce,
    //    register-pipelined 128-bit ld_cs_u4_sm120 bypassing GB10's 200 GB/s cp.async.cg cap.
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

    // 3. Engine wires V34 persistent TMA MoE with 48-to-96-CTA persistent grid.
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
    let engine = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../qwen4-server/src/gpu_engine.rs"),
    )
    .expect("read gpu_engine.rs");
    let vision = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../qwen4-server/src/qwen4_vision.rs"),
    )
    .expect("read qwen4_vision.rs");

    // 1. Native Blackwell m16n8k16 BF16->F32 GEMM (reads F32 directly, no f32_to_bf16_vec) + fused in_proj_a+b.
    let bf16_tc = extract_kernel_body(&v34, "gemm_bf16_f32_tc_sm121_v34_sm120");
    assert!(
        bf16_tc.contains("bf16_hi_lo_bits_v18_sm120(") && bf16_tc.contains("mma_m16n8k16_bf16_f32_sm120("),
        "gemm_bf16_f32_tc_sm121_v34_sm120 must use native Blackwell m16n8k16 BF16 MMA reading F32 directly"
    );
    let ab_fused = extract_kernel_body(&v34, "fused_gdn_in_proj_ab_bf16_tc_v34_sm120");
    assert!(
        ab_fused.contains("mma_m16n8k16_bf16_f32_sm120("),
        "fused_gdn_in_proj_ab_bf16_tc_v34_sm120 must fuse in_proj_a + in_proj_b on native BF16 TC"
    );

    // 2. Native Blackwell FP8 m16n8k32 ViT GEMM kernel.
    let vit_fp8 = extract_kernel_body(&v34, "vit_gemm_fp8_tc_v34_sm120");
    assert!(
        vit_fp8.contains("mma_m16n8k32_e4m3_f32_v34("),
        "vit_gemm_fp8_tc_v34_sm120 must execute native Blackwell FP8 m16n8k32 Tensor Cores"
    );

    // 3. Engine wires V34 native BF16 TC + fused in_proj_a+b + zero-workspace cuBLASLt heuristic preference.
    assert!(
        engine.contains("V34_GEMM_BF16_F32_TC")
            && engine.contains("V34_FUSED_GDN_IN_PROJ_AB")
            && engine.contains("let zero_ws: usize = 0;"),
        "gpu_engine.rs must wire V34 BF16 TC, fused in_proj_a+b, and zero-workspace cuBLASLt preference"
    );

    // 4. VisionEncoderGpu loads and dispatches vit_gemm_fp8_tc_v34_sm120.
    assert!(
        vision.contains("vit_gemm_fp8_tc_v34_sm120"),
        "qwen4_vision.rs must load and dispatch native Blackwell FP8 ViT GEMM"
    );
}

#[test]
fn item_h_fused_chain_and_fp8_m16n8k32_gqa8_prefill_fa() {
    let v34 = kernel_file("qwen4_sm120_v34.cuh");
    let engine = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../qwen4-server/src/gpu_engine.rs"),
    )
    .expect("read gpu_engine.rs");

    // 1. Grid(1, B) HC Inject + Grouped GemmaRMSNorm.
    assert!(
        v34.contains("void fused_hc_inject_norm_grid1b_v34_sm120("),
        "V34 must implement Grid(1,B) fused HC Inject + Grouped GemmaRMSNorm"
    );

    // 2. TC HC Up + Mix + Direct HW NVFP4 Quantization (eliminating standalone quant launch).
    let up_q = extract_kernel_body(&v34, "fused_hc_up_mix_quant_nvfp4_v34_sm120");
    assert!(
        up_q.contains("encode_e2m1x2_hw_sm120(") && up_q.contains("mma_m16n8k16"),
        "fused_hc_up_mix_quant_nvfp4_v34_sm120 must fuse TC up+mix with HW E2M1 quantization"
    );

    // 3. Fused 3-way QKV W4A4 projection (concatenated Q/K/V reading quantized X once).
    let qkv3 = extract_kernel_body(&v34, "fused_qkv_3way_w4a4_tc_v34_sm120");
    assert!(
        qkv3.contains("mma_nvfp4_m16n8k64_v26("),
        "fused_qkv_3way_w4a4_tc_v34_sm120 must fuse Q/K/V projections on native FP4 TC"
    );

    // 4. Native Blackwell FP8 m16n8k32 GQA-8 prefill FlashAttention (vectorized uint4 K/V loads).
    let fa_fp8 = extract_kernel_body(&v34, "full_attn_flash_fp8_m16n8k32_gqa8_prefill_v34_sm120");
    assert!(
        fa_fp8.contains("mma_m16n8k32_e4m3_f32_v34(")
            && fa_fp8.contains("reinterpret_cast<const uint4*>(k_cache_fp8"),
        "V34 prefill FlashAttention must use native FP8 m16n8k32 TC + vectorized uint4 K/V loads with GQA-8 sharing"
    );

    // 5. Engine wires V34 FP8 m16n8k32 GQA-8 prefill FA and fused HC/QKV kernels.
    assert!(
        engine.contains("V34_HC_INJECT_NORM_GRID1B")
            && engine.contains("V34_HC_UP_MIX_QUANT_NVFP4")
            && engine.contains("V34_FUSED_QKV_3WAY_W4A4")
            && engine.contains("V34_FULL_ATTN_FLASH_FP8_GQA8_PREFILL"),
        "gpu_engine.rs must register and wire all V34 Item H fused kernels"
    );
}

#[test]
fn item_gdn_replay_and_dflash2_path_fixed() {
    let sm120 = kernel_file("qwen4_sm120.cu");
    let prefill = kernel_file("qwen4_sm120_prefill.cu");
    let v25_ver = kernel_file("qwen4_sm120_pro6000_verify.cuh");
    let v25_df = kernel_file("qwen4_sm120_pro6000_dflash2.cuh");
    let v33 = kernel_file("qwen4_sm120_v33.cuh");
    let v34 = kernel_file("qwen4_sm120_v34.cuh");
    let engine = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../qwen4-server/src/gpu_engine.rs"),
    )
    .expect("read gpu_engine.rs");

    // 1. GDN replay uses 32B full-sector coalesced loads (16 BF16 = 32 B when gridDim.y == 8) + V34 deferred replay & fused conv/norm+gate.
    let rep25 = extract_kernel_body(&v25_ver, "gdn_replay_all30_multi_slot_v25_sm120");
    assert!(
        rep25.contains("gridDim.y == 8u"),
        "gdn_replay_all30_multi_slot_v25_sm120 must support 32B full-sector coalesced loads (gridDim.y == 8)"
    );
    assert!(
        v34.contains("void gdn_verify_deferred_replay_v34_sm120(")
            && v34.contains("void gdn_conv1d_norm_gate_v34_sm120("),
        "V34 must provide deferred-replay GDN verify and fused Conv1D/Norm+Gate kernels"
    );

    // 2. Negative cid < 0 guarded in both selector walks.
    let sw15 = extract_kernel_body(&sm120, "dflash2_candidate_selector_walk_v15_sm120");
    let sw25 = extract_kernel_body(&v25_df, "dflash2_candidate_selector_walk_multi_slot_v25_sm120");
    assert!(
        sw15.contains("if (cid < 0)") && sw25.contains("if (cid < 0)"),
        "both DFlash2 candidate selector walk kernels must guard cid < 0"
    );

    // 3. V33 shortlist LM-head: L2::evict_last, SMEM shortlist_ids staging, write (-inf, -1) on slen <= 0.
    let sh33 = extract_kernel_body(&v33, "dflash2_shortlist_lmhead_w4a4_v33_sm120");
    assert!(
        sh33.contains("createpolicy_l2_evict_last_sm120()")
            && sh33.contains("s_vid_tile[")
            && sh33.contains("out_ids[base] = -1"),
        "dflash2_shortlist_lmhead_w4a4_v33_sm120 must use L2::evict_last, stage shortlist_ids in SMEM once per V-tile, and write (-inf, -1) on slen <= 0"
    );

    // 4. warp_topk_insert_sm120 guards NaN and compares (val, -row).
    let tk_pos = sm120.find("void warp_topk_insert_sm120(").unwrap();
    let tk_body = &sm120[tk_pos..tk_pos + 1800];
    assert!(
        tk_body.contains("isnan(val)") && tk_body.contains("val > wv || (val == wv && row < wi)"),
        "warp_topk_insert_sm120 must reject NaN and tie-break by smaller token id (val, -row)"
    );

    // 5. FP32 expf/logf/rintf/floorf in DFlash2 RoPE and ViT pos_embed (no FP64 pipe stalls).
    let rope25 = extract_kernel_body(&v25_df, "dflash2_qk_norm_rope_multi_slot_v25_sm120");
    assert!(
        !rope25.contains("double inv_freq") && rope25.contains("expf(") && rope25.contains("logf("),
        "DFlash2 RoPE must use FP32 expf/logf instead of FP64 exp/log"
    );
    let vit_pos = extract_kernel_body(&prefill, "vit_pos_embed_interp_bf16_sm120");
    assert!(
        !vit_pos.contains("floor(pos_h)") && vit_pos.contains("floorf(pos_h)"),
        "ViT pos_embed must use FP32 floorf instead of FP64 floor"
    );

    // 6. V34 multi-slot DFlash2 FP8 m16n8k32, NVFP4 TC, fused gate+up+SwiGLU, and 1x QK^T sliding attn.
    assert!(
        v34.contains("void dflash2_gemm_fp8_m16n8k32_v34_sm120(")
            && v34.contains("void dflash2_gemm_nvfp4_tc_multi_slot_v34_sm120(")
            && v34.contains("void dflash2_gate_up_swiglu_fp8_v34_sm120(")
            && v34.contains("void dflash2_attn_sliding_1x_qkt_v34_sm120("),
        "V34 must provide multi-slot DFlash2 FP8 m16n8k32, NVFP4 TC, fused gate+up+SwiGLU, and 1x QK^T sliding attn"
    );

    // 7. Opus 5.5 P1-1 & P1-2 regression check: NVFP4 DFlash2 gate/up writes interleaved rows
    //    (stride `out_ld = g_mat.n + u_mat.n`, up offset by `g_mat.n * 2` bytes, NOT `b * g_mat.n * 2`),
    //    and every NVFP4/FP8 dispatch chain fails loudly when neither backend is ready.
    let df_nv = extract_kernel_body(&v34, "dflash2_gemm_nvfp4_tc_multi_slot_v34_sm120");
    assert!(
        df_nv.contains("const int ldy = (out_ld > 0) ? out_ld : N;")
            && df_nv.contains("(size_t)r_lo * ldy + c0"),
        "dflash2_gemm_nvfp4_tc_multi_slot_v34_sm120 must support strided out_ld for interleaved gate+up rows"
    );
    assert!(
        engine.contains("let gu_ld = g_mat.n + u_mat.n;")
            && engine.contains("spec.blk_mlp_gu.device_ptr() + (g_mat.n * 2) as u64")
            && !engine.contains("spec.blk_mlp_gu.device_ptr() + (b * g_mat.n * 2) as u64")
            && engine.contains("DFlash2 concurrent draft o-proj requires FP8 weights or NVFP4")
            && engine.contains("DFlash2 concurrent draft MLP requires FP8 weights or NVFP4")
            && engine.contains("DFlash2 concurrent ingest KV projection requires FP8 weights or NVFP4"),
        "gpu_engine.rs must interleave NVFP4 DFlash2 gate/up per row and fail loudly when kernel is absent"
    );

    // 7. Engine routes B=9..=15 to prequantize_x_nvfp4 (b < 9) and supports d.nvfp4 in concurrent DFlash2.
    assert!(
        engine.contains("if b < 9 {")
            && engine.contains("d.fp8.is_some() || d.nvfp4.is_some()")
            && engine.contains("V34_DFLASH2_GEMM_FP8_M16N8K32")
            && engine.contains("V34_DFLASH2_GATE_UP_SWIGLU_FP8"),
        "gpu_engine.rs must enable B=9..=15 NVFP4 TC and support d.nvfp4 + V34 kernels in concurrent DFlash2"
    );
}

#[test]
fn item_masked_lmhead_penalties_edge_cases_and_comments() {
    let sm120 = kernel_file("qwen4_sm120.cu");
    let sm121 = kernel_file("qwen4_sm121.cu");
    let v25_df = kernel_file("qwen4_sm120_pro6000_dflash2.cuh");
    let v25_ver = kernel_file("qwen4_sm120_pro6000_verify.cuh");
    let v31 = kernel_file("qwen4_sm120_v31.cuh");
    let v33 = kernel_file("qwen4_sm120_v33.cuh");
    let v34 = kernel_file("qwen4_sm120_v34.cuh");
    let engine = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../qwen4-server/src/gpu_engine.rs"),
    )
    .expect("read gpu_engine.rs");

    // 1. Masked V31 LM-head ported to V30 64-row slab (`V30_LM_BM`) + `V30_LM_MAX_SPLITS` (96/48).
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
        "gpu_engine.rs must enable v33_lmhead_v_blocks (96/48) and 64-row slab for masked V31 LM-head too"
    );

    // 2. V34 GPU sparse penalties/bias + 4-CTA Blackwell cluster DSMEM full-vocab sampler.
    assert!(
        v34.contains("void apply_sparse_penalties_bias_v34_sm120("),
        "V34 must implement sparse GPU penalty/bias kernel"
    );
    assert!(
        v34.contains("__cluster_dims__(4, 1, 1)")
            && v34.contains("void dsmem_cluster_vocab_sample_v34_sm120("),
        "V34 must implement 4-CTA Blackwell cluster DSMEM full-vocab sampler"
    );
    assert!(
        engine.contains("V34_APPLY_SPARSE_PENALTIES_BIAS")
            && engine.contains("V34_DSMEM_CLUSTER_VOCAB_SAMPLE"),
        "gpu_engine.rs must register V34 sparse penalties and DSMEM cluster sampler"
    );

    // 3. Odd block_size support in V25/V31 sliding attention + safe odd-B check in V21.
    let attn25 = extract_kernel_body(&v25_df, "dflash2_attn_sliding_bf16_tc_multi_slot_v25_sm120");
    let attn31 = extract_kernel_body(&v31, "dflash2_attn_sliding_bf16_tc_multi_slot_v31_sm120");
    assert!(
        !attn25.contains("(block_size & 1) != 0") && attn25.contains("has_qb1"),
        "V25 multi-slot sliding attn must support odd block_size instead of silent return"
    );
    assert!(
        !attn31.contains("(block_size & 1) != 0") && attn31.contains("has_qb1"),
        "V31 multi-slot sliding attn must support odd block_size instead of silent return"
    );

    // 4. gpu_mtp_stochastic_verify never emits -1 when grammar masks all tokens (falls back to EOS 248044).
    let mtp_ver = extract_kernel_body(&sm120, "gpu_mtp_stochastic_verify");
    assert!(
        mtp_ver.contains("248044"),
        "gpu_mtp_stochastic_verify must fall back to EOS (248044) instead of emitting -1 when all tokens are masked"
    );

    // 5. int32 row-offset overflow at B >= 262,144 fixed to size_t.
    assert!(
        !sm121.contains("const int base = b * 8192"),
        "qwen4_sm121.cu must use size_t for b * 8192 row offsets (overflows int32 at B >= 262,144)"
    );
    assert!(
        !v33.contains("qkv + row * 8192") && !v25_ver.contains("qkv + row * 8192"),
        "GDN verify kernels must use (size_t)row * 8192"
    );

    // 6. Comment / naming accuracy: sigmoid(z) note on gdn_rmsnorm_silu_gate_d128 & v32-in-v33 note.
    assert!(
        sm120.contains("despite historical `silu_gate` symbol name, computes `sigmoid_f(z)`"),
        "gdn_rmsnorm_silu_gate_d128 must document that it computes sigmoid(z), not SiLU(z)"
    );
    assert!(
        v33.contains("retained in v33.cuh to preserve v32.cuh's frozen ABI"),
        "qwen4_sm120_v33.cuh must document why moe_nvfp4_down_atomic_v32 lives in v33.cuh"
    );
}

#[test]
fn v34_cuh_all_21_kernels_have_balanced_syntax_and_exact_param_counts() {
    let v34 = kernel_file("qwen4_sm120_v34.cuh");

    // 1. Balanced braces, parentheses, and #if/#endif across the entire header.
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

    // 2. Every V34 kernel exists with the exact parameter count registered in V34_KERNEL_ABI.
    let expected: [(&str, usize); 21] = [
        ("qsa_indexer_prep_pool_mrope3d_v34_sm120", 13),
        ("full_attn_paged_fp8_qsa_sparse_verify_splitk_v34_sm120", 20),
        ("full_attn_paged_fp8_verify_tc_pack4_v34_sm120", 17),
        ("moe_group_and_plan_tiles_v34_sm120", 7),
        ("moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120", 20),
        ("moe_w4a4_tma_down_reduce_v34_sm120", 12),
        ("gemm_bf16_f32_tc_sm121_v34_sm120", 6),
        ("fused_gdn_in_proj_ab_bf16_tc_v34_sm120", 9),
        ("vit_gemm_fp8_tc_v34_sm120", 8),
        ("fused_hc_inject_norm_grid1b_v34_sm120", 9),
        ("fused_hc_up_mix_quant_nvfp4_v34_sm120", 11),
        ("fused_qkv_3way_w4a4_tc_v34_sm120", 20),
        ("full_attn_flash_fp8_m16n8k32_gqa8_prefill_v34_sm120", 9),
        ("gdn_verify_deferred_replay_v34_sm120", 20),
        ("gdn_conv1d_norm_gate_v34_sm120", 7),
        ("dflash2_gemm_fp8_m16n8k32_v34_sm120", 8),
        ("dflash2_gemm_nvfp4_tc_multi_slot_v34_sm120", 10),
        ("dflash2_gate_up_swiglu_fp8_v34_sm120", 7),
        ("dflash2_attn_sliding_1x_qkt_v34_sm120", 14),
        ("apply_sparse_penalties_bias_v34_sm120", 12),
        ("dsmem_cluster_vocab_sample_v34_sm120", 6),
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
        // Strip // comments before counting comma-separated params.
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

#[test]
fn p1_18_fused_full_attn_decode_d256_race_free_and_no_2048_window() {
    let sm121 = kernel_file("qwen4_sm121.cu");
    let body = extract_kernel_body(&sm121, "fused_full_attn_decode_d256");

    // 1. No hardcoded 2048 sliding-window truncation.
    assert!(
        !body.contains("pos + 1 > 2048") && !body.contains("window_start"),
        "fused_full_attn_decode_d256 must attend over full causal context [0, pos] with no 2048 cap"
    );
    assert!(
        body.contains("for (int kp = warp_id; kp < start_pos; kp += 8)"),
        "fused_full_attn_decode_d256 must scan historical KV cache [0, start_pos)"
    );

    // 2. Race-free in-batch K/V handling: historical cache is read-only, while kt=0..=t
    //    is computed in-CTA from k_in/v_in; only leader CTA persists KV cache for future steps.
    assert!(
        body.contains("for (int kt = 0; kt <= t; ++kt)"),
        "fused_full_attn_decode_d256 must compute in-batch kt=0..=t in-CTA to eliminate cross-CTA race"
    );
    assert!(
        body.contains("if (kt == t && (qh & 7) == 0)"),
        "only leader CTA at kt == t should persist k_cache[pos]/v_cache[pos]"
    );

    // 3. Bank-conflict-free SMEM output array & guarded exp_old.
    assert!(
        body.contains("s_wo[8][264]"),
        "fused_full_attn_decode_d256 must pad s_wo to [8][264] to avoid SMEM bank conflicts"
    );
    assert!(
        body.contains("(l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f"),
        "fused_full_attn_decode_d256 must guard exp_old on the first softmax step"
    );
}









