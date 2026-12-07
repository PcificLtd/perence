//! V30 Blackwell sm_120a regression tests for `kernels/qwen4_sm120_v30.cuh`:
//!   - source checks: the frozen 11-kernel `V30_KERNEL_ABI` (names, order, parameter counts,
//!     launch bounds, one PDL wait + one PDL trigger), include position after V29, no duplicate
//!     symbols, ABI parity with the kernels each V30 kernel widens, and the B <= 16 guards,
//!   - exact CPU models of the new index math:
//!       * PLE 9-tap conv history record / commit recovers the sequential conv state for every
//!         advance adv = 1..=16,
//!       * the 4-query-row attention CTAs cover every (token, query head) exactly once and their
//!         split ranges partition [0, max_kv_len),
//!       * the B = 9..=16 two-slab Tensor Core tiles and the lm_head warp rows cover every token
//!         exactly once,
//!       * the 2-warp GDN recurrence covers all 128 value columns of a head exactly once,
//!       * the V28 16-row tile table consumed by the W4A4 m16 MoE kernels covers every routed
//!         row once and fits the documented max_tiles bound.

use std::collections::HashSet;
use std::path::PathBuf;

// ============================================================================
// Source parsing (same conventions as v29_tdd.rs)
// ============================================================================

const CUH: &str = "qwen4_sm120_v30.cuh";

fn kernel_source(filename: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("kernels")
        .join(filename);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Removes `//` line comments and `/* */` block comments.
fn strip_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn squash(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

struct KernelSig {
    name: String,
    launch_bounds: String,
    params: Vec<String>,
    body: String,
}

fn matching_close(bytes: &[u8], open_idx: usize, open: u8, close: u8) -> usize {
    let mut depth = 0i32;
    for (i, &ch) in bytes.iter().enumerate().skip(open_idx) {
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return i;
            }
        }
    }
    panic!("unbalanced {}", open as char);
}

fn parse_kernels(src: &str) -> Vec<KernelSig> {
    let clean = strip_comments(src);
    let marker = "extern \"C\" __global__";
    let mut out = Vec::new();
    let mut offset = 0;
    while let Some(pos) = clean[offset..].find(marker) {
        let start = offset + pos + marker.len();
        let void_rel = clean[start..].find(" void ").expect("kernel return type");
        let head = &clean[start..start + void_rel];
        let launch_bounds = head
            .find("__launch_bounds__(")
            .map(|lb| {
                let s = lb + "__launch_bounds__(".len();
                let e = head[s..].find(')').expect("launch bounds close") + s;
                head[s..e].replace(' ', "")
            })
            .unwrap_or_default();
        let name_start = start + void_rel + " void ".len();
        let open = clean[name_start..].find('(').expect("param list") + name_start;
        let name = clean[name_start..open].trim().to_string();
        let bytes = clean.as_bytes();
        let close = matching_close(bytes, open, b'(', b')');
        let params_txt = clean[open + 1..close].trim();
        let params = if params_txt.is_empty() {
            Vec::new()
        } else {
            params_txt.split(',').map(squash).collect()
        };
        let body_open = clean[close..].find('{').expect("kernel body") + close;
        let body_close = matching_close(bytes, body_open, b'{', b'}');
        out.push(KernelSig {
            name,
            launch_bounds,
            params,
            body: clean[body_open..=body_close].to_string(),
        });
        offset = body_close;
    }
    out
}

fn find_kernel(src: &str, name: &str) -> KernelSig {
    parse_kernels(src)
        .into_iter()
        .find(|k| k.name == name)
        .unwrap_or_else(|| panic!("{name} not found"))
}

/// Every source that precedes the V30 header in the `qwen4_sm120.cu` translation unit.
fn base_sources() -> String {
    [
        "qwen4_sm120.cu",
        "qwen4_sm121.cu",
        "qwen4_sm120_prefill.cu",
        "qwen4_sm120_pro6000_dflash2.cuh",
        "qwen4_sm120_pro6000_verify.cuh",
        "qwen4_sm120_prefill_v26.cuh",
        "qwen4_sm120_v27_lmhead_gdn.cuh",
        "qwen4_sm120_v28_decode.cuh",
        "qwen4_sm120_v28_prefill.cuh",
        "qwen4_sm120_v29.cuh",
    ]
    .map(kernel_source)
    .concat()
}

/// The frozen `V30_KERNEL_ABI`: (name, parameter count, launch bounds, block roles).
const V30_KERNEL_ABI: [(&str, usize, &str, usize); 11] = [
    ("ple_conv_record_history_v30_sm120", 5, "256,6", 1),
    ("ple_conv_commit_history_v30_sm120", 4, "256,6", 1),
    ("full_attn_decode_fp8_batched4_v30_sm120", 13, "128,2", 1),
    ("fused_hc_down_up_mix_b16_v30_sm120", 15, "128,3", 1),
    ("gdn_in_proj_4way_conv_b16_v30_sm120", 24, "128,4", 2),
    ("fused_router_and_shared_gate_up_b16_v30_sm120", 16, "128,4", 3),
    ("fused_top8_and_shared_down_b16_v30_sm120", 10, "128,4", 2),
    ("lmhead_nvfp4_topk_b16_v30_sm120", 10, "128,4", 1),
    ("gdn_recur_2warp_v30_sm120", 12, "64,3", 1),
    ("moe_gate_up_w4a4_m16_v30_sm120", 15, "128,4", 1),
    ("moe_down_w4a4_m16_v30_sm120", 13, "128,4", 1),
];

#[test]
fn v30_cuh_abi_launch_bounds_pdl_include_and_no_duplicate_symbols() {
    let src = kernel_source(CUH);
    let cuh = strip_comments(&src);
    let kernels = parse_kernels(&src);

    let names: Vec<&str> = kernels.iter().map(|k| k.name.as_str()).collect();
    let expected: Vec<&str> = V30_KERNEL_ABI.iter().map(|e| e.0).collect();
    assert_eq!(
        &names[..V30_KERNEL_ABI.len()],
        expected,
        "frozen kernel set / order"
    );
    for (sig, &(name, params, lb, roles)) in kernels.iter().zip(V30_KERNEL_ABI.iter()) {
        assert_eq!(sig.params.len(), params, "{name}: parameter count");
        assert_eq!(sig.launch_bounds, lb, "{name}: __launch_bounds__");
        // One PDL wait and one trigger per block role (the V18 / V19 kernels split blocks into
        // roles that each wait and trigger once).
        let waits = sig.body.matches("pdl_wait_primary();").count();
        let triggers = sig.body.matches("pdl_launch_dependents();").count();
        assert_eq!(waits, roles, "{name}: PDL waits");
        assert_eq!(triggers, roles, "{name}: PDL triggers");
    }

    // Included last in qwen4_sm120.cu, right after the V29 header.
    let tu = kernel_source("qwen4_sm120.cu");
    let includes: Vec<&str> = tu
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("#include"))
        .collect();
    assert_eq!(
        includes[includes.len() - 6..],
        [
            "#include \"qwen4_sm120_v29.cuh\"",
            "#include \"qwen4_sm120_v30.cuh\"",
            "#include \"qwen4_sm120_v31.cuh\"",
            "#include \"qwen4_sm120_v32.cuh\"",
            "#include \"qwen4_sm120_v33.cuh\"",
            "#include \"qwen4_sm120_v34.cuh\""
        ]
    );
    assert_eq!(
        tu.trim_end().lines().last().unwrap().trim(),
        "#include \"qwen4_sm120_v34.cuh\""
    );

    // No headers, no inline PTX, every new symbol V30-namespaced and new to the TU.
    assert!(!cuh.contains("#include"), "the .cuh includes nothing");
    assert!(!cuh.contains("asm"), "no inline PTX of its own");
    let base = base_sources();
    let mut defined: Vec<String> = kernels.iter().map(|k| k.name.clone()).collect();
    for line in cuh.lines() {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("#define ") {
            defined.push(rest.split_whitespace().next().unwrap().to_string());
        }
        if t.starts_with("__device__ __forceinline__") {
            let open = t.find('(').expect("device fn params");
            defined.push(t[..open].split_whitespace().last().unwrap().to_string());
        }
    }
    let unique: HashSet<&String> = defined.iter().collect();
    assert_eq!(unique.len(), defined.len(), "duplicate definitions");
    for name in &defined {
        assert!(name.contains("V30") || name.contains("v30"), "{name}: not V30-namespaced");
        assert!(!base.contains(name.as_str()), "{name}: already defined");
    }
    for helper in [
        "pdl_wait_primary",
        "pdl_launch_dependents",
        "nvfp4_tc_begin_v17_sm120",
        "nvfp4_tc_load_chunk_v17_sm120",
        "mma_m16n8k16_f16_v17_sm120",
        "mma_m16n8k16_bf16_v17_sm120",
        "fp4x2_to_h2_bits_v17_sm120",
        "tc_tile_sum_v17_sm120",
        "bf16_hi_lo_bits_v18_sm120",
        "lmhead_tile_topk_v18_sm120",
        "lmhead_write_topk_v18_sm120",
        "mma_m16n8k16_f16_acc_v20_sm120",
        "kv_tile_ld_v20_sm120",
        "kv_tile_st_v20_sm120",
        "kv_tile_scale_ld_v20_sm120",
        "shfl_xor8_max_v20_sm120",
        "mma_nvfp4_m16n8k64_v26",
        "cp_async_8_zfill_v26",
        "acc_to_bfrag_bf16x3_v28",
        "lds_afrag_bf16x3_v28",
        "mma_bf16x3_v27",
        "argmax_update_sm120",
    ] {
        assert!(cuh.contains(&format!("{helper}(")), "{helper}: reused");
        assert!(
            base.contains(&format!(" {helper}(")),
            "{helper}: not defined in the including translation unit"
        );
    }
    assert!(src.contains("#define V30_MAX_B 16"));
}

#[test]
fn v30_kernels_keep_the_abi_of_the_kernels_they_widen() {
    let src = kernel_source(CUH);
    let k = parse_kernels(&src);
    let tu = kernel_source("qwen4_sm120.cu");
    let v26 = kernel_source("qwen4_sm120_prefill_v26.cuh");
    let v28d = kernel_source("qwen4_sm120_v28_decode.cuh");
    let v28p = kernel_source("qwen4_sm120_v28_prefill.cuh");

    let pairs: [(usize, &str, &str); 7] = [
        (2, "qwen4_sm120.cu", "full_attn_decode_fp8_tc_b8_v20_sm120"),
        (3, "qwen4_sm120.cu", "fused_hc_down_up_mix_tc_b8_v21_sm120"),
        (4, "qwen4_sm120.cu", "fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120"),
        (5, "qwen4_sm120.cu", "fused_router_and_shared_gate_up_tc_b8_v18_sm120"),
        (6, "qwen4_sm120.cu", "fused_top8_and_shared_down_v18_sm120"),
        (7, "qwen4_sm120.cu", "gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120"),
        (8, "qwen4_sm120_v28_prefill.cuh", "gdn_prefill_tc_chunk16_recur_v28_sm120"),
    ];
    for (idx, file, old) in pairs {
        let old_src = if file == "qwen4_sm120.cu" { &tu } else { &v28p };
        let old_sig = find_kernel(old_src, old);
        assert_eq!(k[idx].params, old_sig.params, "{}: ABI of {old}", k[idx].name);
    }
    // V17 and V19 GDN in_proj share one ABI, so V30 matches both.
    assert_eq!(
        k[4].params,
        find_kernel(&tu, "fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120").params
    );

    // W4A4 m16 MoE: the V26 W4A4 operands with V28's 16-row tile table in place of
    // (expert_counts, expert_offsets, tile_offsets), in the V28 argument order.
    let gu26 = find_kernel(&v26, "moe_nvfp4_w4a4_gate_up_swiglu_tc_v26_sm120").params;
    let gu28 = find_kernel(&v28d, "moe_nvfp4_gate_up_swiglu_w4a16_v28_sm120").params;
    let mut want: Vec<String> = gu26[..6].to_vec();
    want.extend_from_slice(&gu28[6..11]);
    want.extend_from_slice(&gu26[10..]);
    assert_eq!(k[9].params, want, "gate_up W4A4 m16 ABI");
    let dn26 = find_kernel(&v26, "moe_nvfp4_w4a4_down_tc_v26_sm120").params;
    let dn28 = find_kernel(&v28d, "moe_nvfp4_down_w4a16_v28_sm120").params;
    let mut want: Vec<String> = dn26[..3].to_vec();
    want.extend_from_slice(&dn28[3..9]);
    want.extend_from_slice(&dn26[8..]);
    assert_eq!(k[10].params, want, "down W4A4 m16 ABI");

    // PLE history kernels.
    assert_eq!(
        k[0].params,
        [
            "constfloat*__restrict__conv_state_in",
            "constfloat*__restrict__x_in",
            "float*__restrict__history_out",
            "intB",
            "inttotal_channels",
        ]
    );
    assert_eq!(
        k[1].params,
        [
            "constfloat*__restrict__history_in",
            "float*__restrict__conv_state_out",
            "intadv",
            "inttotal_channels",
        ]
    );

    // Every widened kernel accepts B = 1..=16 and nothing beyond.
    assert!(squash(&k[0].body).contains("B>=1&&B<=V30_MAX_B"));
    for idx in [2usize, 3, 4, 5, 6, 7] {
        let body = squash(&k[idx].body);
        assert!(body.contains("B>V30_MAX_B"), "{}: B <= 16 guard", k[idx].name);
        assert!(
            !body.contains("B>8)") && !body.contains("B>8||"),
            "{}: old B <= 8 guard left",
            k[idx].name
        );
    }
    assert!(squash(&k[1].body).contains("adv<1||adv>V30_MAX_B"));

    // Launch shapes documented next to each kernel.
    for s in [
        "Grid: ((total_channels + 255) / 256, 1, 1), Block: (256, 1, 1).",
        "Grid: (2, num_splits, (B + 3) / 4), Block: (128, 1, 1).",
        "Grid: (48, 1, 1), Block: (128, 1, 1), Cluster: (4, 1, 1).",
        "Grid: ((N_qkv + 15) / 16 + (N_z + 15) / 16 + (N_a + 15) / 16 + (N_b + 15) / 16, 1, 1),",
        "Grid: (16 + (N_sh + 15) / 16, 1, 1), Block: (128, 1, 1).",
        "Grid: (B + 128, 1, 1), Block: (128, 1, 1).",
        "Grid: (510, 1, 1), Block: (128, 1, 1).",
        "Grid: (32, 8, 1), Block: (64, 1, 1).",
        "Grid: (8, max_tiles, 1), Block: (128, 1, 1).",
        "Grid: (32, max_tiles, 1), Block: (128, 1, 1).",
    ] {
        assert!(src.contains(s), "missing launch shape `{s}`");
    }

    // Weight fragments are decoded once and feed both 8-row slabs.
    let helper = src
        .find("void nvfp4_tc_accum_b16_v30_sm120(")
        .expect("two-slab helper");
    let helper_body = &src[helper..helper + 4000];
    assert_eq!(helper_body.matches("fp4x2_to_h2_bits_v17_sm120(").count(), 4);
    assert_eq!(helper_body.matches("mma_m16n8k16_f16_v17_sm120(").count(), 2);

    // The GDN recurrence keeps the V28 per-warp math and only changes the CTA shape.
    let rec = squash(&k[8].body);
    assert!(rec.contains("gridDim.y!=8u||blockDim.x!=64u"));
    assert!(rec.contains("gridDim.x!=32u||gridDim.z!=1u"));
    assert!(rec.contains("(int)blockIdx.y*V30_GDN_DV_TILE+warp*8+(tq<<1)"));
    let old = squash(&find_kernel(&v28p, "gdn_prefill_tc_chunk16_recur_v28_sm120").body);
    let math = |b: &str| {
        let s = b.find("uint32_tah[4];").expect("math start");
        let e = b[s..].find("__syncthreads();}").expect("math end");
        b[s..s + e]
            .replace("s_acc[sub]", "s_acc")
            .replace("constfloatg_last=s_G[V27_CK-1];", "")
            .replace("constfloatg_lo=s_G[g];", "")
            .replace("constfloatg_hi=s_G[g+8];", "")
            .replace("constfloatpre_lo=__expf(g_lo);", "")
            .replace("constfloatpre_hi=__expf(g_hi);", "")
            .replace("constfloatsuf_lo=__expf(g_last-g_lo);", "")
            .replace("constfloatsuf_hi=__expf(g_last-g_hi);", "")
            .replace("constfloatdec_last=__expf(g_last);", "")
            .replace("}}//Thenextchunk", "//Thenextchunk")
            .replace("}", "")
    };
    assert_eq!(math(&rec), math(&old), "V28 per-warp chunk math");
}

// ============================================================================
// CPU models of the new index math
// ============================================================================

/// Sequential 9-tap conv state after feeding `xs` (newest row last).
fn sequential_state(init: &[[f32; 4]; 9], xs: &[[f32; 4]]) -> [[f32; 4]; 9] {
    let mut st = *init;
    for x in xs {
        st.rotate_left(1);
        st[8] = *x;
    }
    st
}

/// `ple_conv_record_history_v30_sm120` then `ple_conv_commit_history_v30_sm120` for one CTA
/// grid-striding over `total_channels` channels.
fn record_commit(init: &[f32], x: &[f32], b: usize, c: usize, adv: usize, grid: usize) -> Vec<f32> {
    let mut hist = vec![f32::NAN; (9 + b) * c];
    for blk in 0..grid {
        for tid in 0..256 {
            let mut ch = blk * 256 + tid;
            while ch < c {
                for r in 0..9 {
                    hist[r * c + ch] = init[r * c + ch];
                }
                for r in 0..b {
                    hist[(9 + r) * c + ch] = x[r * c + ch];
                }
                ch += grid * 256;
            }
        }
    }
    let mut out = vec![f32::NAN; 9 * c];
    for blk in 0..grid {
        for tid in 0..256 {
            let mut ch = blk * 256 + tid;
            while ch < c {
                for r in 0..9 {
                    out[r * c + ch] = hist[(adv + r) * c + ch];
                }
                ch += grid * 256;
            }
        }
    }
    out
}

#[test]
fn v30_ple_history_commit_recovers_the_sequential_state_for_every_advance() {
    const C: usize = 4;
    let init: Vec<f32> = (0..9 * C).map(|i| i as f32 * 0.5 - 3.0).collect();
    for b in 1..=16usize {
        let x: Vec<f32> = (0..b * C).map(|i| 100.0 + i as f32).collect();
        for adv in 1..=b {
            let out = record_commit(&init, &x, b, C, adv, 1);
            for ch in 0..C {
                let mut st0 = [[0.0f32; 4]; 9];
                for (r, row) in st0.iter_mut().enumerate() {
                    row[ch] = init[r * C + ch];
                }
                let xs: Vec<[f32; 4]> = (0..adv)
                    .map(|t| {
                        let mut v = [0.0f32; 4];
                        v[ch] = x[t * C + ch];
                        v
                    })
                    .collect();
                let want = sequential_state(&st0, &xs);
                for r in 0..9 {
                    assert_eq!(out[r * C + ch], want[r][ch], "B={b} adv={adv} r={r} ch={ch}");
                }
            }
        }
    }
    // 8192 channels: the (32, 1, 1) grid and the ceil(C / 256) grid touch every channel once.
    let c = 8192usize;
    let init: Vec<f32> = (0..9 * c).map(|i| i as f32).collect();
    let x: Vec<f32> = (0..16 * c).map(|i| -(i as f32)).collect();
    let a = record_commit(&init, &x, 16, c, 16, 32);
    let b = record_commit(&init, &x, 16, c, 16, c.div_ceil(256));
    assert_eq!(a, b);
    assert!(a.iter().all(|v| !v.is_nan()));
    assert_eq!(a[..c], x[7 * c..8 * c]);
}

#[test]
fn v30_attention_4row_ctas_cover_every_query_once_and_splits_partition_the_kv() {
    for b in 1..=16usize {
        let mut seen = vec![0u32; b * 16];
        for z in 0..b.div_ceil(4) {
            let q_base = z * 4;
            for kvh in 0..2usize {
                for r in 0..32usize {
                    let tok = q_base + (r >> 3);
                    let qh = kvh * 8 + (r & 7);
                    if tok < b {
                        seen[tok * 16 + qh] += 1;
                    }
                }
            }
            // Split boundaries cut from the CTA's union length (largest token of the group).
            for seq_pos in [0i64, 7, 24_575] {
                let max_kv = seq_pos + 1 + (q_base as i64 + 3).min(b as i64 - 1);
                for splits in [1i64, 3, 16, 32] {
                    let mut prev = 0i64;
                    for s in 0..splits {
                        let st = max_kv * s / splits;
                        let en = max_kv * (s + 1) / splits;
                        assert_eq!(st, prev);
                        assert!(en >= st);
                        prev = en;
                    }
                    assert_eq!(prev, max_kv);
                }
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "B={b}");
    }
}

#[test]
fn v30_two_slab_tiles_and_lmhead_warp_rows_cover_every_token_once() {
    for b in 1..=16usize {
        // m16n8k16 D tile: lane l, element j -> token 2 (l & 3) + (j & 1); slab s adds 8 s.
        let mut seen = vec![0u32; b];
        for slab in 0..2usize {
            if slab == 1 && b <= 8 {
                continue;
            }
            for l in 0..32usize {
                for j in 0..4usize {
                    let r = (l >> 2) + ((j >> 1) << 3);
                    let tok = 8 * slab + (((l & 3) << 1) | (j & 1));
                    if tok < b && r == 0 {
                        seen[tok] += 1;
                    }
                }
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "tile tokens B={b}");

        // lm_head: warp w owns rows w, w + 4, w + 8, w + 12.
        let mut rows = vec![0u32; b];
        for w in 0..4usize {
            for q in 0..4usize {
                let row = w + 4 * q;
                if row < b {
                    rows[row] += 1;
                }
            }
        }
        assert!(rows.iter().all(|&n| n == 1), "lm_head rows B={b}");
    }
}

#[test]
fn v30_lmhead_b16_reads_and_writes_only_live_rows_at_b_9_to_15() {
    // The concurrent plain step sweeps `B = 9..=15` rows (not a multiple of 16) in one launch.
    let src = kernel_source(CUH);
    let helper = squash(&strip_comments(&src[src.find("void nvfp4_tc_accum_b16_v30_sm120(").expect("helper")..]));
    let helper = &helper[..helper.find("constintn_chunks").expect("activation setup")];
    assert!(helper.contains("constbooltok0=g<B;constbooltok1=g+8<B;"));
    assert!(helper.contains("const__half*xg0=X+(size_t)(tok0?g:0)*(size_t)x_stride+o2;"));
    assert!(helper.contains("const__half*xg1=X+(size_t)(tok1?g+8:0)*(size_t)x_stride+o2;"));
    let k = squash(&find_kernel(&src, "lmhead_nvfp4_topk_b16_v30_sm120").body);
    assert!(k.contains("if(B<1||B>V30_MAX_B||N<=0||top_k<=0)return;"));
    assert!(k.contains("nvfp4_tc_accum_b16_v30_sm120(st,X_fp16,K,K,B,warp_id,lane,acc0,acc1);"));
    assert_eq!(k.matches("constintb=warp_id+4*q;if(b<B)").count(), 2, "Top-K update and write");

    let (grid, top_k) = (564usize, 32usize);
    for b in 9..=15usize {
        // Activation reads: lane group g reads token g (slab 0) and g + 8 (slab 1), padded
        // tokens read row 0, so every load stays inside the `[B, K]` FP16 rows.
        for g in 0..8usize {
            let t0 = if g < b { g } else { 0 };
            let t1 = if g + 8 < b { g + 8 } else { 0 };
            assert!(t0 < b && t1 < b, "B={b} g={g}");
        }
        // Partial writes: `[B, gridDim.x, top_k]`, live rows only, each once per block.
        let mut written = vec![0u32; b * grid * top_k];
        for blk in [0usize, grid - 1] {
            for w in 0..4usize {
                for q in 0..4usize {
                    let row = w + 4 * q;
                    if row < b {
                        for r in 0..top_k {
                            written[(row * grid + blk) * top_k + r] += 1;
                        }
                    }
                }
            }
        }
        assert!(written.iter().all(|&n| n <= 1), "B={b}: no slot written twice");
        let per_block = written.iter().filter(|&&n| n == 1).count();
        assert_eq!(per_block, 2 * b * top_k, "B={b}: every live row written by both sampled blocks");
    }
}

#[test]
fn v30_gdn_2warp_ctas_cover_all_value_columns_once() {
    let mut seen = [0u32; 128];
    for by in 0..8usize {
        for warp in 0..2usize {
            for tq in 0..4usize {
                let v_col = by * 16 + warp * 8 + (tq << 1);
                seen[v_col] += 1;
                seen[v_col + 1] += 1;
            }
        }
    }
    assert!(seen.iter().all(|&n| n == 1));
    assert_eq!(32 * 8, 256, "CTAs per launch");
}

#[test]
fn v30_moe_m16_tile_table_covers_every_routed_row_and_fits_max_tiles() {
    let mut seed = 0x1234_5678u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize
    };
    for b in [1usize, 2, 8, 9, 16, 64, 256] {
        let routes = 8 * b;
        let mut counts = [0usize; 256];
        for _ in 0..routes {
            counts[next() % 256] += 1;
        }
        let mut offsets = [0usize; 257];
        for e in 0..256 {
            offsets[e + 1] = offsets[e] + counts[e];
        }
        // moe_plan_tiles_m16_v28_sm120.
        let mut tiles = Vec::new();
        for e in 0..256 {
            for j in 0..counts[e].div_ceil(16) {
                tiles.push((e, offsets[e] + 16 * j, 16.min(counts[e] - 16 * j)));
            }
        }
        let max_tiles = (8 * b + 15 * (8 * b).min(256)).div_ceil(16);
        assert!(tiles.len() <= max_tiles, "B={b}");
        let mut seen = vec![0u32; routes];
        for &(e, start, len) in &tiles {
            assert!((1..=16).contains(&len));
            assert!(start >= offsets[e] && start + len <= offsets[e + 1]);
            for n in &mut seen[start..start + len] {
                *n += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "B={b}");
    }
}

#[test]
fn v30_moe_launch_orders_live_row_tiles_by_weight_block() {
    let src = kernel_source(CUH);
    for (name, weight_blocks) in [
        ("moe_gate_up_w4a4_m16_v30_sm120", 8usize),
        ("moe_down_w4a4_m16_v30_sm120", 32),
    ] {
        let body = squash(&find_kernel(&src, name).body);
        for mapping in [
            "blockIdx.y*gridDim.x+blockIdx.x",
            "block>=tiles*gridDim.x",
            "block/tiles",
            "block-weight_block*tiles",
        ] {
            assert!(body.contains(mapping), "{name}: missing {mapping}");
        }
        for tiles in [0usize, 1, 3, 16, 37, 128, 1024] {
            let max_tiles = tiles + 7;
            let mut launch = Vec::new();
            for y in 0..max_tiles {
                for x in 0..weight_blocks {
                    let block = y * weight_blocks + x;
                    if block < tiles * weight_blocks {
                        let weight_block = block / tiles;
                        launch.push((weight_block, block - weight_block * tiles));
                    }
                }
            }
            let expected: Vec<_> = (0..weight_blocks)
                .flat_map(|weight_block| (0..tiles).map(move |tile| (weight_block, tile)))
                .collect();
            assert_eq!(launch, expected, "{name}: {tiles} live row tiles");
        }
    }
}

#[test]
fn v30_moe_gate_up_weight_rows_fit_four_blocks_without_fragment_bank_conflicts() {
    let src = kernel_source(CUH);
    let body = squash(&find_kernel(&src, "moe_gate_up_w4a4_m16_v30_sm120").body);
    assert!(body.contains("s_wg[2][64][64]"));
    assert!(body.contains("s_wu[2][64][64]"));
    assert!(body.contains("c^((r&6)<<3)"));
    assert!(body.contains("w_swizzle=(g&6)<<3"));

    // A 64-byte row must still accept four aligned 16-byte copies.
    for row in 0..64 {
        let offsets: HashSet<_> = [0, 16, 32, 48]
            .map(|col| col ^ ((row & 6) << 3))
            .into_iter()
            .collect();
        assert_eq!(offsets, HashSet::from([0, 16, 32, 48]));
    }
    // Each warp reads four words in each of eight rows per MMA operand.
    for half in [0, 16, 32, 48] {
        let banks: HashSet<_> = (0..32)
            .map(|lane| {
                let row = lane >> 2;
                let col = (half + (lane & 3) * 4) ^ ((row & 6) << 3);
                (row * 64 + col) / 4 % 32
            })
            .collect();
        assert_eq!(banks.len(), 32, "fragment byte offset {half}");
    }
}

#[test]
fn v30_lmhead_reuses_weights_across_rows_and_preserves_v29_partials() {
    const NAME: &str = "lmhead_nvfp4_w4a4_topk32_v30_sm120";
    const ROWS: usize = 64;
    const VOCAB_TILE: usize = 128;
    const TOPK: usize = 32;
    let src = kernel_source(CUH);
    let kernels = parse_kernels(&src);
    assert_eq!(kernels.len(), V30_KERNEL_ABI.len() + 1);
    let sig = &kernels[V30_KERNEL_ABI.len()];
    assert_eq!(sig.name, NAME);
    let v29 = find_kernel(
        &kernel_source("qwen4_sm120_v29.cuh"),
        "lmhead_nvfp4_w4a4_topk32_v29_sm120",
    );
    assert_eq!(sig.params, v29.params);
    assert_eq!(sig.launch_bounds, "128,2");
    assert_eq!(sig.body.matches("pdl_wait_primary();").count(), 1);
    assert_eq!(sig.body.matches("pdl_launch_dependents();").count(), 1);
    assert!(squash(&src).contains(&format!("#defineV30_LM_BM{ROWS}")));
    let body = squash(&sig.body);
    for contract in [
        "row0=blockIdx.y*V30_LM_BM",
        "chunk=(V+nvb-1)/nvb",
        "v_beg=min(vb*chunk,V)",
        "v_end=min(v_beg+chunk,V)",
        "((size_t)row*nvb+vb)*V27_TOPK+lane",
        "warp_topk_insert_sm120(",
        "warp_sort32_desc_v27(",
    ] {
        assert!(body.contains(contract), "{NAME}: missing {contract}");
    }

    let better = |a: &(i32, usize), b: &(i32, usize)| b.0.cmp(&a.0).then(a.1.cmp(&b.1));
    for (b, v, nvb) in [(17usize, 3usize, 32usize), (65, 511, 3), (256, 4097, 32)] {
        // Many equal scores, including ties spanning weight tiles and the shortlist cutoff.
        // None models NaN, which V29 and V30 skip.
        let score = |row, id| {
            let n: usize = row * 3 + id * 7;
            (!n.is_multiple_of(19)).then_some((n % 5) as i32)
        };
        let chunk = v.div_ceil(nvb);
        let mut output = vec![None; b * nvb * TOPK];
        for vb in 0..nvb {
            let begin = v.min(vb * chunk);
            let end = v.min(begin + chunk);
            for group in 0..b.div_ceil(ROWS) {
                let mut shortlists = [(); ROWS].map(|()| Vec::new());
                for tile in (begin..end).step_by(VOCAB_TILE) {
                    for (local_row, top) in shortlists.iter_mut().enumerate() {
                        let row = group * ROWS + local_row;
                        if row < b {
                            top.extend(
                                (tile..end.min(tile + VOCAB_TILE))
                                    .filter_map(|id| score(row, id).map(|value| (value, id))),
                            );
                            top.sort_unstable_by(better);
                            top.truncate(TOPK);
                        }
                    }
                }
                for (local_row, top) in shortlists.into_iter().enumerate() {
                    let row = group * ROWS + local_row;
                    if row < b {
                        let base = (row * nvb + vb) * TOPK;
                        for (place, entry) in top.into_iter().enumerate() {
                            assert!(output[base + place].replace(entry).is_none());
                        }
                    }
                }
            }
            for row in 0..b {
                let mut exact: Vec<_> = (begin..end)
                    .filter_map(|id| score(row, id).map(|value| (value, id)))
                    .collect();
                exact.sort_unstable_by(better);
                let base = (row * nvb + vb) * TOPK;
                for place in 0..TOPK {
                    assert_eq!(
                        output[base + place],
                        exact.get(place).copied(),
                        "row={row} vb={vb}"
                    );
                }
            }
        }
    }
}
