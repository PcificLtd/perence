use std::collections::HashSet;
use std::path::PathBuf;

use qwen4_kernels::ptx_kernels::{PdlConfig, all_kernel_specs, ptx_for_target};

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read_rel(rel: &str) -> String {
    std::fs::read_to_string(crate_dir().join(rel))
        .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"))
}

fn fn_slice<'a>(src: &'a str, marker: &str, end_marker: &str) -> &'a str {
    let start = src
        .find(marker)
        .unwrap_or_else(|| panic!("marker not found: {marker}"));
    let tail = &src[start..];
    let end = tail[1..]
        .find(end_marker)
        .map(|i| i + 1)
        .unwrap_or(tail.len());
    &tail[..end]
}

#[inline]
fn qsa_hscore_swz(row: usize, col: usize) -> usize {
    col ^ (((row & 3) << 3) | ((row >> 2) & 1))
}

#[test]
fn v9p_pdl_helpers_exclude_gb10_sm121a() {
    let common = read_rel("kernels/sm120/common.cuh");
    for helper in [
        "void v9p_pdl_wait_primary()",
        "void v9p_pdl_launch_dependents()",
    ] {
        let body = fn_slice(&common, helper, "\n}");
        assert!(
            body.contains("(__CUDA_ARCH__ != 1210)"),
            "{helper} must exclude __CUDA_ARCH__ == 1210 to prevent griddepcontrol leakage on Spark GB10"
        );
    }
}

#[test]
fn moe_m16_v34_guards_cp_async_cg_off_gb10_and_l2_batched_uses_evict_normal() {
    let moe = read_rel("kernels/sm120/moe.cuh");

    let m16 = fn_slice(
        &moe,
        "void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(
        m16.contains("(__CUDA_ARCH__ == 1210)"),
        "moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120 must guard cp.async.cg.L2::256B off GB10 sm_121a"
    );
    assert!(
        m16.contains("ld_l2_normal_u4_sm120("),
        "GB10 fallback in m16 gate_up must use non-evict-first ld_l2_normal_u4_sm120"
    );

    let l2_batched = fn_slice(
        &moe,
        "void moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120(",
        "\nextern \"C\" __global__",
    );
    let aligned_branch = fn_slice(l2_batched, "if (aligned_32) {", "} else {");
    assert!(
        aligned_branch.contains("ld_l2_normal_u8_v8_sm120(")
            && aligned_branch.contains("ld_l2_normal_u32_sm120("),
        "aligned_32 branch of moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120 must use L2 evict_normal loads"
    );
    assert!(
        !aligned_branch.contains("ld_cs_u8_v8_sm120(")
            && !aligned_branch.contains("ld_cs_u32_sm120("),
        "aligned_32 branch must not regress to evict_first ld_cs_* loads"
    );
}

#[test]
fn qsa_streaming_kv_helper_bypasses_l1_on_sm120a_without_gb10_cap() {
    let common = read_rel("kernels/sm120/common.cuh");
    let helper = fn_slice(&common, "void cp_async_ca_16b_zero_v36(", "\n}");
    assert!(
        helper.contains("cp.async.cg.shared.global"),
        "cp_async_ca_16b_zero_v36 must emit cp.async.cg.shared.global outside sm_121a to stop L1 KV pollution"
    );
    assert!(
        helper.contains("(__CUDA_ARCH__ == 1210)"),
        "cp_async_ca_16b_zero_v36 must keep a safe path on GB10 sm_121a to dodge the cp.async.cg cap"
    );
}

#[test]
fn qsa_hscore_xor_swizzle_is_bijection_and_zero_bank_conflict() {
    for width in [32usize, 64] {
        for r in 0..16usize {
            let mut seen = HashSet::with_capacity(width);
            for c in 0..width {
                let s = qsa_hscore_swz(r, c);
                assert!(s < width, "out of bounds w={width} r={r} c={c} -> {s}");
                assert!(seen.insert(s), "duplicate swizzle w={width} r={r} c={c} -> {s}");
            }
        }
    }

    for width in [32usize, 64] {
        let nt_count = width / 8;
        for row_base in [0usize, 8] {
            for nt in 0..nt_count {
                for off in [0usize, 1] {
                    let mut banks = HashSet::with_capacity(32);
                    for lane in 0..32usize {
                        let g = lane >> 2;
                        let t = lane & 3;
                        let r = row_base + g;
                        let c = (nt << 3) + (t << 1) + off;
                        let bank = (r * width + qsa_hscore_swz(r, c)) & 31;
                        assert!(
                            banks.insert(bank),
                            "bank conflict w={width} row_base={row_base} nt={nt} off={off} lane={lane} bank={bank}"
                        );
                    }
                    assert_eq!(banks.len(), 32);
                }
            }
        }
    }

    for width in [32usize, 64] {
        for r in 0..16usize {
            for c0 in (0..width).step_by(32) {
                let mut banks = HashSet::with_capacity(32);
                for lane in 0..32usize {
                    let bank = (r * width + qsa_hscore_swz(r, c0 + lane)) & 31;
                    assert!(
                        banks.insert(bank),
                        "read bank conflict w={width} r={r} c0={c0} lane={lane} bank={bank}"
                    );
                }
                assert_eq!(banks.len(), 32);
            }
        }
    }

    let qsa = read_rel("kernels/sm120/qsa.cuh");
    let v35 = fn_slice(
        &qsa,
        "void qsa_indexer_score_topk_tc_fp8_v35_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(
        v35.contains("float hscore[4][16][64];") && v35.contains("qsa_hscore_swz("),
        "v35 QSA scorer must use unpadded [64] hscore with qsa_hscore_swz"
    );
    let v36 = fn_slice(
        &qsa,
        "void qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(
        v36.contains("float hscore[2][4][16][32];") && v36.contains("qsa_hscore_swz("),
        "v36 bm32 QSA scorer must use unpadded [32] hscore with qsa_hscore_swz"
    );
}

#[test]
fn gdn_redundant_threadfences_removed_and_launch_bounds_updated() {
    let gdn = read_rel("kernels/sm120/gdn.cuh");
    let ms = fn_slice(
        &gdn,
        "void gdn_decode_multi_slot_bf16io_v34_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(
        !ms.contains("__threadfence();"),
        "gdn_decode_multi_slot_bf16io_v34_sm120 must remove both redundant __threadfence() calls around conv_tickets"
    );
    assert!(
        gdn.contains("__launch_bounds__(64, 4) void gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120("),
        "chunk32 GDN recurrence must use __launch_bounds__(64, 4) to eliminate the 510 vs 512 wave tail on RTX 5090"
    );

    let moe = read_rel("kernels/sm120/moe.cuh");
    assert!(
        moe.contains("__launch_bounds__(128, 6) void moe_w4a4_tma_down_reduce_m16_v34_sm120("),
        "moe_w4a4_tma_down_reduce_m16_v34_sm120 must use __launch_bounds__(128, 6) matching its 5,952 B SMEM"
    );

    let vit = read_rel("kernels/sm120/vision_and_ple.cuh");
    assert!(
        vit.contains("__launch_bounds__(128, 3) void vit_2d_rope_attn_tc_bf16_sm120("),
        "vit_2d_rope_attn_tc_bf16_sm120 must use __launch_bounds__(128, 3) matching its 30,504 B SMEM"
    );
}

#[test]
fn backend_stream_vmm_dtoh_name_and_cargo_invariants() {
    let backend = read_rel("src/backend.rs");

    let cuda_impl_block = fn_slice(
        &backend,
        "impl ComputeBackend for CudaBackend {",
        "\npub fn nvcc_cubin_args",
    );
    let rms_hc = fn_slice(
        cuda_impl_block,
        "fn fused_rmsnorm_hc_mix(",
        "fn fused_ple_gate_value(",
    );
    assert!(
        rms_hc.contains("self.raw_stream()") && !rms_hc.contains("self.stream,"),
        "CudaBackend::fused_rmsnorm_hc_mix must launch on self.raw_stream()"
    );

    let ple_gv = fn_slice(
        cuda_impl_block,
        "fn fused_ple_gate_value(",
        "fn fused_partial_rope_kv_scatter(",
    );
    assert!(
        ple_gv.contains("self.raw_stream()") && !ple_gv.contains("self.stream,"),
        "CudaBackend::fused_ple_gate_value must launch on self.raw_stream()"
    );

    let reclaim = fn_slice(&backend, "pub fn reclaim_idle_above(", "impl Drop for ElasticVmmKvPool");
    assert!(
        reclaim.contains("let keep_chunk = range.start;")
            && !reclaim.contains("let keep_chunk = range.end;"),
        "reclaim_idle_above must use range.start (range is keep..mapped_chunks)"
    );
    assert!(
        reclaim.contains("vmm_reclaim_full_batches(") && !reclaim.contains("create_fn("),
        "reclaim_idle_above must reclaim whole idle batches only (no cuMemCreate double-peak or live-data wipe inside partial batches)"
    );

    assert!(
        backend.contains("cuMemcpyDtoHAsync_v2")
            && backend.contains("pub unsafe fn copy_dtoh_async_on_stream("),
        "backend.rs must expose cuMemcpyDtoHAsync_v2 via copy_dtoh_async_on_stream"
    );

    let name_impl = fn_slice(&backend, "impl ComputeBackend for CudaBackend {", "fn is_cuda(&self)");
    assert!(
        name_impl.contains("cuda_backend_name("),
        "CudaBackend::name() must derive its label from device compute capability"
    );

    let cargo = read_rel("Cargo.toml");
    assert!(
        !cargo.contains("anyhow"),
        "unused anyhow dependency must be removed from crates/qwen4-kernels/Cargo.toml"
    );
}

#[test]
fn ptx_target_helper_parameterizes_target_without_mutating_defaults() {
    let specs = all_kernel_specs();
    assert_eq!(specs.len(), 3);
    for spec in specs {
        assert_eq!(spec.target_arch, "sm_121");
        assert!(!spec.ptx_source.contains("//"));
        assert!(!spec.ptx_source.contains("/*"));
        assert!(spec.ptx_source.contains(".target sm_121"));
        let sm120 = spec.with_target("sm_120a");
        assert!(sm120.contains(".target sm_120a"));
        assert!(!sm120.contains(".target sm_121"));
        let sm120_pdl = spec.with_target_and_pdl("sm_120a", PdlConfig::full_overlap());
        assert!(sm120_pdl.contains(".target sm_120a"));
        assert!(sm120_pdl.contains("griddepcontrol.wait;"));
    }
    let unchanged = ptx_for_target(".version 8.8\n.target sm_121\n", "sm_121");
    assert!(unchanged.contains(".target sm_121"));
}

#[test]
fn no_four_bit_kv_cache_anywhere_in_owned_cuda_kernels() {
    let sm120_dir = crate_dir().join("kernels/sm120");
    let rtx_dir = crate_dir().join("../perence-5090/kernels");
    let forbidden = ["kv_nvfp4", "nvfp4_kv", "kv_int4", "int4_kv", "kv_q4", "q4_kv", "fp4_kv", "kv_fp4"];
    for dir in [sm120_dir, rtx_dir] {
        for entry in std::fs::read_dir(&dir).expect("read kernel dir") {
            let path = entry.expect("dir entry").path();
            if !path.is_file() {
                continue;
            }
            let src = std::fs::read_to_string(&path).expect("read cuda source").to_ascii_lowercase();
            for pat in forbidden {
                assert!(
                    !src.contains(pat),
                    "forbidden 4-bit KV cache token `{pat}` found in {}",
                    path.display()
                );
            }
        }
    }
}
