use std::collections::HashSet;
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn read_repo(rel: &str) -> String {
    std::fs::read_to_string(repo_root().join(rel))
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
fn attn_sc32_swz(r: usize, c: usize) -> usize {
    c ^ ((r & 3) | ((r & 4) << 1) | ((r & 2) << 3))
}

#[inline]
fn attn_sc16_swz(r: usize, c: usize) -> usize {
    c ^ (((r & 3) << 2) | ((r >> 2) & 1))
}

#[inline]
fn byte_perm(a: u32, b: u32, sel: u32) -> u32 {
    let s = u64::from(a) | (u64::from(b) << 32);
    let mut out = 0u32;
    for i in 0..4 {
        let idx = (sel >> (i * 4)) & 7;
        out |= (((s >> (idx * 8)) & 0xff) as u32) << (i * 8);
    }
    out
}

fn union_selected_blocks(sel0: &[i32], sel1: &[i32]) -> Option<(Vec<i32>, Vec<u8>)> {
    for w in sel0.windows(2) {
        if w[1] <= w[0] {
            return None;
        }
    }
    let mut ublk = sel0.to_vec();
    let mut umask = vec![1u8; sel0.len()];
    for &blk in sel1 {
        if blk < 0 {
            continue;
        }
        match sel0.binary_search(&blk) {
            Ok(idx) => umask[idx] = 3u8,
            Err(_) => {
                if ublk.len() < 1024 {
                    ublk.push(blk);
                    umask.push(2u8);
                }
            }
        }
    }
    Some((ublk, umask))
}

#[test]
fn attn_swizzle_bijections_and_bank_conflicts() {
    for r in 0..16usize {
        let mut s32 = HashSet::with_capacity(32);
        for c in 0..32 {
            let v = attn_sc32_swz(r, c);
            assert!(v < 32 && s32.insert(v));
        }
        let mut s16 = HashSet::with_capacity(16);
        for c in 0..16 {
            let v = attn_sc16_swz(r, c);
            assert!(v < 16 && s16.insert(v));
        }
    }

    for nt in 0..4usize {
        for rb in [0usize, 8] {
            for off in [0usize, 1] {
                let mut banks = HashSet::with_capacity(32);
                for lane in 0..32usize {
                    let r = rb + (lane >> 2);
                    let c = (nt << 3) + ((lane & 3) << 1) + off;
                    assert!(banks.insert((r * 32 + attn_sc32_swz(r, c)) & 31));
                }
                assert_eq!(banks.len(), 32);
            }
        }
    }

    for rb in [0usize, 4, 8, 12] {
        for j in 0..4usize {
            let mut banks = HashSet::with_capacity(32);
            for lane in 0..32usize {
                let r = rb + (lane >> 3);
                let c = ((lane & 7) << 2) + j;
                assert!(banks.insert((r * 32 + attn_sc32_swz(r, c)) & 31));
            }
            assert_eq!(banks.len(), 32);
        }
    }

    for nt in 0..2usize {
        for rb in [0usize, 8] {
            for off in [0usize, 1] {
                let mut banks = HashSet::with_capacity(32);
                for lane in 0..32usize {
                    let r = rb + (lane >> 2);
                    let c = (nt << 3) + ((lane & 3) << 1) + off;
                    assert!(banks.insert((r * 16 + attn_sc16_swz(r, c)) & 31));
                }
                assert_eq!(banks.len(), 32);
            }
        }
    }

    for rb in [0usize, 8] {
        let mut banks = HashSet::with_capacity(32);
        for lane in 0..32usize {
            let g = lane >> 2;
            let t = lane & 3;
            let col = ((t << 2) ^ ((g & 7) << 4)) >> 2;
            assert!(banks.insert(((rb + g) * 64 + col) & 31));
        }
        assert_eq!(banks.len(), 32);
    }
}

#[test]
fn transpose_4x4_bytes_matches_m16n8k32_vt_fragment() {
    for d_start in [0usize, 8, 64, 192] {
        let mut v = [[0u8; 256]; 32];
        for (r, row) in v.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = ((r * 37 + c * 13) % 251) as u8;
            }
        }
        let mut w0 = [0u32; 32];
        let mut w1 = [0u32; 32];
        for lane in 0..32usize {
            let g = lane >> 2;
            let t = lane & 3;
            let sub = g & 3;
            let vr0 = (t << 2) + sub;
            let vr1 = 16 + vr0;
            let d0 = d_start + (g & !3);
            w0[lane] = u32::from_le_bytes([v[vr0][d0], v[vr0][d0 + 1], v[vr0][d0 + 2], v[vr0][d0 + 3]]);
            w1[lane] = u32::from_le_bytes([v[vr1][d0], v[vr1][d0 + 1], v[vr1][d0 + 2], v[vr1][d0 + 3]]);
        }
        let trans = |src: &[u32; 32]| -> [u32; 32] {
            let mut mid = [0u32; 32];
            for lane in 0..32usize {
                let sub = (lane >> 2) & 3;
                let p = src[lane ^ 8];
                mid[lane] = if sub < 2 {
                    byte_perm(src[lane], p, 0x5140)
                } else {
                    byte_perm(p, src[lane], 0x7362)
                };
            }
            let mut out = [0u32; 32];
            for lane in 0..32usize {
                let sub = (lane >> 2) & 3;
                let q = mid[lane ^ 4];
                out[lane] = if (sub & 1) == 0 {
                    byte_perm(mid[lane], q, 0x5140)
                } else {
                    byte_perm(q, mid[lane], 0x7362)
                };
            }
            out
        };
        let vb0 = trans(&w0);
        let vb1 = trans(&w1);
        for lane in 0..32usize {
            let g = lane >> 2;
            let t = lane & 3;
            let n_col = d_start + g;
            for i in 0..4usize {
                assert_eq!(((vb0[lane] >> (8 * i)) & 0xff) as u8, v[(t << 2) + i][n_col]);
                assert_eq!(((vb1[lane] >> (8 * i)) & 0xff) as u8, v[16 + (t << 2) + i][n_col]);
            }
        }
    }
}

#[test]
fn qsa_dual_token_union_handles_overlap_disjoint_and_unsorted() {
    let (ub, um) = union_selected_blocks(&[2, 5, 9], &[2, 5, 9]).unwrap();
    assert_eq!(ub, vec![2, 5, 9]);
    assert_eq!(um, vec![3, 3, 3]);

    let (ub, um) = union_selected_blocks(&[1, 4, 8], &[4, 10, 12]).unwrap();
    assert_eq!(ub, vec![1, 4, 8, 10, 12]);
    assert_eq!(um, vec![1, 3, 1, 2, 2]);

    let (ub, um) = union_selected_blocks(&[0, 1], &[5, 6]).unwrap();
    assert_eq!(ub, vec![0, 1, 5, 6]);
    assert_eq!(um, vec![1, 1, 2, 2]);

    assert!(union_selected_blocks(&[5, 2, 9], &[2, 9]).is_none());
    assert!(union_selected_blocks(&[2, 2, 9], &[2, 9]).is_none());
}

#[test]
fn common_helpers_expose_f8f6f4_guarded_l2_256b_cp_async_and_swizzles() {
    let common = read_repo("crates/qwen4-kernels/kernels/sm120/common.cuh");

    let mma = fn_slice(&common, "void mma_m16n8k32_e4m3_f32_v34(", "\n}");
    assert!(mma.contains("kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32"));
    assert!(mma.contains("__CUDA_ARCH__ >= 1200"));

    let cp = fn_slice(&common, "void cp_async_cg_16b_l2_256b_zero_sm120a(", "\n}");
    assert!(cp.contains("(__CUDA_ARCH__ != 1210)"));
    assert!(cp.contains("cp.async.cg.shared.global.L2::256B"));
    assert!(cp.contains("cp.async.ca.shared.global"));

    let cp36 = fn_slice(&common, "void cp_async_ca_16b_zero_v36(", "\n}");
    assert!(cp36.contains("(__CUDA_ARCH__ == 1210)"));
    assert!(cp36.contains("cp.async.cg.shared.global.L2::256B"));

    assert!(common.contains("int attn_sc32_swz_sm120a("));
    assert!(common.contains("int attn_sc16_swz_sm120a("));
    assert!(common.contains("float dot16_fp4_smem_v19_sm120("));
    assert!(common.contains("void gdn_rmsnorm_sigmoid_gate_epilogue_sm120("));
}

#[test]
fn qsa_and_attention_use_native_fp8_m16n8k32_dual_token_and_conflict_free_swizzle() {
    let qsa = read_repo("crates/qwen4-kernels/kernels/sm120/qsa.cuh");
    let attn = read_repo("crates/qwen4-kernels/kernels/sm120/attention.cuh");

    let splitk = fn_slice(
        &qsa,
        "void full_attn_paged_fp8_qsa_sparse_verify_splitk_v34_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(!splitk.contains("const uint32_t a1 = 0u;"));
    assert!(!splitk.contains("const uint32_t a3 = 0u;"));
    assert!(!splitk.contains("fp8x2_to_fp16x2_sm120"));
    assert!(splitk.contains("mma_m16n8k32_e4m3_f32_v34("));
    assert!(splitk.contains("transpose_4x4_bytes_v36("));
    assert!(splitk.contains("cp_async_cg_16b_l2_256b_zero_sm120a("));
    assert!(splitk.contains("attn_sc32_swz_sm120a("));
    assert!(splitk.contains("s_ublk[1024]"));
    assert!(splitk.contains("s_umask[1024]"));
    assert!(splitk.contains("s_sel0_sorted"));
    assert!(!splitk.contains("o_acc[nt][0] * l_den"));

    let pair2 = fn_slice(
        &qsa,
        "void full_attn_flash_fp8_qsa_sparse_prefill_pair2_v34_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(pair2.contains("sw_g"));
    assert!(pair2.contains("attn_sc32_swz_sm120a("));
    assert!(pair2.contains("transpose_4x4_bytes_v36("));
    assert!(pair2.contains("cp_async_cg_16b_l2_256b_zero_sm120a("));

    let pack4 = fn_slice(
        &attn,
        "void full_attn_paged_fp8_verify_tc_pack4_v34_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(pack4.contains("uint8_t s_kv[16][256]"));
    assert!(!pack4.contains("s_v[16][256]"));
    assert!(!pack4.contains("fp8x2_to_fp16x2_sm120"));
    assert!(pack4.contains("mma_m16n8k32_e4m3_f32_v34("));
    assert!(pack4.contains("transpose_4x4_bytes_v36("));
    assert!(pack4.contains("cp_async_cg_16b_l2_256b_zero_sm120a("));
    assert!(pack4.contains("attn_sc16_swz_sm120a("));
    assert!(!pack4.contains("a0 * inv_l"));

    let v25 = fn_slice(
        &attn,
        "void full_attn_paged_fp8_verify_tc_v25_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(!v25.contains("kv_tile_st_v20_sm120("));
    assert!(v25.contains("mma_m16n8k32_e4m3_f32_v34("));
    assert!(v25.contains("transpose_4x4_bytes_v36("));
    assert!(v25.contains("cp_async_cg_16b_l2_256b_zero_sm120a("));
    assert!(v25.contains("attn_sc16_swz_sm120a("));

    let v30 = fn_slice(
        &attn,
        "void full_attn_decode_fp8_batched4_v30_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(!v30.contains("kv_tile_st_v20_sm120("));
    assert!(v30.contains("mma_m16n8k32_e4m3_f32_v34("));
    assert!(v30.contains("transpose_4x4_bytes_v36("));
    assert!(v30.contains("cp_async_cg_16b_l2_256b_zero_sm120a("));
    assert!(v30.contains("attn_sc16_swz_sm120a("));
    assert!(!v30.contains("asm"));

    let gqa8 = fn_slice(
        &attn,
        "void full_attn_flash_fp8_m16n8k32_gqa8_prefill_v34_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(gqa8.contains("sw_g"));
    assert!(gqa8.contains("attn_sc32_swz_sm120a("));
    assert!(gqa8.contains("transpose_4x4_bytes_v36("));
    assert!(gqa8.contains("cp_async_cg_16b_l2_256b_zero_sm120a("));

    let bf16g = fn_slice(
        &attn,
        "void full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(bf16g.contains("attn_sc32_swz_sm120a("));
    assert!(bf16g.contains("transpose_4x4_bytes_v36("));
    assert!(bf16g.contains("cp_async_cg_16b_l2_256b_zero_sm120a("));
}

#[test]
fn gdn_lmhead_moe_ple_and_rtx5090_kernel_upgrades() {
    let gdn = read_repo("crates/qwen4-kernels/kernels/sm120/gdn.cuh");
    let gdn36 = fn_slice(
        &gdn,
        "void gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120(",
        "\n}",
    );
    assert!(!gdn36.contains("v9p_cp_async_ca_16("));
    assert!(gdn36.contains("cp_async_cg_16b_l2_256b_zero_sm120a("));

    let lm = read_repo("crates/qwen4-kernels/kernels/sm120/lmhead.cuh");
    let lm19 = fn_slice(
        &lm,
        "void gemv_nvfp4_lmhead_topk_fast_v19_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(!lm19.contains("#pragma unroll 1"));
    assert!(lm19.contains("dot16_fp4_smem_v19_sm120("));
    assert!(!lm19.contains("const bool has_b1"));
    assert!(!lm19.contains("const uint16_t sc_pair[2]"));

    let moe = read_repo("crates/qwen4-kernels/kernels/sm120/moe.cuh");
    let sh_gu = fn_slice(
        &moe,
        "void fused_shared_gu_swiglu_w4a4_v36_sm120(",
        "\nextern \"C\" __global__",
    );
    assert!(sh_gu.contains("cp_async_cg_16b_l2_256b_zero_sm120a("));
    assert!(sh_gu.contains("s_wg[4][2][8][64]") || sh_gu.contains("s_wg[2][4][8][64]"));

    let sh_dn = fn_slice(
        &moe,
        "void shared_down_w4a4_gated_v36_sm120(",
        "\n}",
    );
    assert!(sh_dn.contains("p_w"));

    let ple = read_repo("crates/qwen4-kernels/kernels/sm120/vision_and_ple.cuh");
    let ple_fn = fn_slice(
        &ple,
        "void fused_ple_engram_layer1_exact_4x2048(",
        "\nextern \"C\" __global__",
    );
    assert!(ple_fn.contains("float4"));
    assert!(ple_fn.contains("s_st["));

    let grp = read_repo("crates/perence-5090/kernels/grouped_fp16.cuh");
    assert!(grp.contains("L2::256B"));
    assert!(!grp.contains("v9p_cp_async_ca_16("));
    assert!(grp.contains("cp_async_cg_16b_l2_256b_zero_sm120a("));

    let wide = read_repo("crates/perence-5090/kernels/wide_sm120a.cuh");
    let router_sh = fn_slice(
        &wide,
        "void fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a(",
        "\nextern \"C\" __global__",
    );
    assert!(router_sh.contains("ld_l2_256b_u4_sm120("));
    assert!(!router_sh.contains("ld_cs_u4_sm120("));
}
