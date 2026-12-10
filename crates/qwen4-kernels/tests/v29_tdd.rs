//! Track K (V29, Blackwell sm_120a / sm_121a) TDD for `kernels/qwen4_sm120_v29.cuh`:
//!   - source checks: kernel set, argument counts, launch bounds, PDL hooks, include position,
//!     no duplicate symbols, ABI parity with the kernels each V29 kernel replaces, and body
//!     parity where V29 keeps the predecessor's math unchanged (V7 HC inject, V27 lm_head,
//!     V25 stochastic verify, V25 batched shortlist lm_head),
//!   - exact CPU models checked against independent references:
//!       * the BF16 shared-gate dot against an FP64 dot of the BF16-rounded activations,
//!       * the HC inject + RMSNorm against FP64 for B past the old B <= 8 cap,
//!       * the 16-token HC up_mix (FP16 packed-FMA emulation) against FP64,
//!       * the 32-V-block lm_head partial Top-32 lists merging to the exact row Top-32,
//!       * K = 16 multi-slot stochastic verify with per-slot draft counts against an
//!         independent dense rejection sampler, plus first-token losslessness,
//!       * the device-length shortlist lm_head replayed with one captured argument set.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;

use half::{bf16, f16};
use qwen4_kernels::{
    StochasticVerifyParams, TopKFilterParams, decode_fp8_e4m3, decode_nvfp4_e2m1,
    encode_fp8_e4m3, encode_nvfp4_e2m1, gpu_mtp_stochastic_verify_ref,
    gpu_topk_softmax_filter_reduce_ref, philox_u01_ref,
};

// ============================================================================
// Shared helpers
// ============================================================================

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    /// Uniform in [-scale, scale).
    fn sym(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32;
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.sym(scale)).collect()
    }
}

fn bf16_round(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn f16_round(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn rel_l2(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let (num, den) = actual
        .iter()
        .zip(expected)
        .fold((0.0f64, 0.0f64), |(n, d), (&a, &e)| {
            (n + (f64::from(a) - e).powi(2), d + e * e)
        });
    (num / den.max(1e-300)).sqrt()
}

/// GPU Top-K order: value descending, then lower id first.
fn topk_cmp(a: &(f32, i32), b: &(f32, i32)) -> std::cmp::Ordering {
    b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1))
}

fn exact_topk(vals: &[(f32, i32)], k: usize) -> Vec<(f32, i32)> {
    let mut all: Vec<(f32, i32)> = vals.iter().copied().filter(|e| !e.0.is_nan()).collect();
    all.sort_by(topk_cmp);
    all.truncate(k);
    all
}

fn exact_row_topk(row: &[f32], k: usize) -> Vec<(f32, i32)> {
    let pairs: Vec<(f32, i32)> = row.iter().enumerate().map(|(i, &v)| (v, i as i32)).collect();
    exact_topk(&pairs, k)
}

/// Merges `[n_lists, k]` padded (-inf / -1) partial lists into the global Top-K.
fn merge_partials(vals: &[f32], ids: &[i32], k: usize) -> Vec<(f32, i32)> {
    let pairs: Vec<(f32, i32)> = vals
        .iter()
        .zip(ids)
        .filter(|&(_, &id)| id >= 0)
        .map(|(&v, &id)| (v, id))
        .collect();
    exact_topk(&pairs, k)
}

// ============================================================================
// Source checks
// ============================================================================

const CUH: &str = "qwen4_sm120_v29.cuh";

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

/// Every source that precedes the V29 header in the `qwen4_sm120.cu` translation unit.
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
    ]
    .map(kernel_source)
    .concat()
}

const EXPECTED_KERNELS: [(&str, usize, &str); 6] = [
    ("shared_gate_bf16_dot_v29_sm120", 5, "128,8"),
    ("fused_hc_inject_rmsnorm_wide_v29_sm120", 9, "256,6"),
    ("fused_hc_up_mix_nvfp4_wide_v29_sm120", 8, "256,4"),
    ("lmhead_nvfp4_w4a4_topk32_v29_sm120", 11, "128,2"),
    ("lmhead_topk_stoch_reduce_verify_multi_slot_v29_sm120", 18, "256,2"),
    ("dflash2_shortlist_lmhead_dynlen_v29_sm120", 11, "256,2"),
];

#[test]
fn v29_cuh_abi_launch_bounds_pdl_include_and_no_duplicate_symbols() {
    let src = kernel_source(CUH);
    let cuh = strip_comments(&src);
    let kernels = parse_kernels(&src);

    let names: Vec<&str> = kernels.iter().map(|k| k.name.as_str()).collect();
    let expected: Vec<&str> = EXPECTED_KERNELS.iter().map(|e| e.0).collect();
    assert_eq!(names, expected, "kernel set / order");
    for (sig, &(name, params, lb)) in kernels.iter().zip(EXPECTED_KERNELS.iter()) {
        assert_eq!(sig.params.len(), params, "{name}: parameter count");
        assert_eq!(sig.launch_bounds, lb, "{name}: __launch_bounds__");
        assert_eq!(
            sig.body.matches("pdl_wait_primary();").count(),
            1,
            "{name}: one PDL wait"
        );
        assert_eq!(
            sig.body.matches("pdl_launch_dependents();").count(),
            1,
            "{name}: one PDL trigger"
        );
    }

    // Included in qwen4_sm120.cu right after the V28 prefill header (V30 and V31 follow).
    let tu = kernel_source("qwen4_sm120.cu");
    let includes: Vec<&str> = tu
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("#include"))
        .collect();
    assert_eq!(
        includes[includes.len() - 8..],
        [
            "#include \"qwen4_sm120_v28_prefill.cuh\"",
            "#include \"qwen4_sm120_v29.cuh\"",
            "#include \"qwen4_sm120_v30.cuh\"",
            "#include \"qwen4_sm120_v31.cuh\"",
            "#include \"qwen4_sm120_v32.cuh\"",
            "#include \"qwen4_sm120_v33.cuh\"",
            "#include \"qwen4_sm120_v34.cuh\"",
            "#include \"qwen4_sm120_pro6000_levers.cuh\""
        ]
    );

    // No headers, no inline PTX, every new symbol V29-namespaced and new to the TU.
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
    assert_eq!(defined.len(), 6 + 4 + 1, "6 kernels, 4 macros, 1 helper");
    let unique: HashSet<&String> = defined.iter().collect();
    assert_eq!(unique.len(), defined.len(), "duplicate definitions");
    for name in &defined {
        assert!(
            name.contains("V29") || name.contains("v29"),
            "{name}: not V29-namespaced"
        );
        assert!(!base.contains(name.as_str()), "{name}: already defined");
    }
    for helper in [
        "pdl_wait_primary",
        "pdl_launch_dependents",
        "warp_reduce_sum",
        "warp_reduce_sum_all_sm120",
        "sigmoid_f",
        "silu_f",
        "decode_fp4x2_to_h2_sm120",
        "fp8x2_to_f2",
        "ld_cs_u4_sm120",
        "ld_cs_u16_sm120",
        "philox_u01_sm120",
        "stoch_head_v13_sm120",
        "stoch_pick_v13_sm120",
        "warp_topk_insert_sm120",
        "warp_sort32_desc_v27",
        "mma_nvfp4_m16n8k64_v26",
        "lds_b32_v26",
        "cp_async_8_zfill_v26",
        "v9p_cp_async_ca_16",
        "smem_x_swiz_u4_sm120",
        "shortlist_chunk_v21_sm120",
        "ld_evict_last_u16_v21_sm120",
        "argmax_update_sm120",
        "lmhead_stash_v19_sm120",
        "lmhead_warp_merge_v19_sm120",
    ] {
        assert!(cuh.contains(&format!("{helper}(")), "{helper}: reused");
        assert!(
            base.contains(&format!(" {helper}(")),
            "{helper}: not defined in the including translation unit"
        );
    }
    for m in [
        "#define V29_MAX_K 16",
        "#define V29_MAX_SPLITS 32",
        "#define V29_LM_VBLOCKS 32",
        "#define V29_HC_BM 16",
    ] {
        assert!(src.contains(m), "missing `{m}`");
    }
}

#[test]
fn v29_kernels_keep_the_abi_and_math_of_the_kernels_they_replace() {
    let src = kernel_source(CUH);
    let k = parse_kernels(&src);
    let tu = kernel_source("qwen4_sm120.cu");
    let v25 = kernel_source("qwen4_sm120_pro6000_verify.cuh");
    let v25d = kernel_source("qwen4_sm120_pro6000_dflash2.cuh");
    let v27 = kernel_source("qwen4_sm120_v27_lmhead_gdn.cuh");

    // --- V29-1 shared gate: one warp per row, BF16-rounded activations, zero SMEM.
    let sg = &k[0];
    assert!(!sg.body.contains("__shared__"));
    assert_eq!(sg.body.matches("bf16_round_v29(").count(), 4);
    for s in [
        "blockIdx.x * 4 + (threadIdx.x >> 5)",
        "for (int k = lane * 4; k < K; k += 128)",
        "(K & 3) == 0",
        "reinterpret_cast<const float4*>(x_row + k)",
        "reinterpret_cast<const uint2*>(w_bf16 + k)",
        "warp_reduce_sum_all_sm120(acc)",
        "if (lane == 0) y_f32[row] = acc;",
    ] {
        assert!(sg.body.contains(s), "shared gate: `{s}`");
    }
    assert!(src.contains("Grid: ((B + 3) / 4, 1, 1), Block: (128, 1, 1)."));

    // --- V29-2 HC inject: same ABI and same math as the V8-P0 kernel; PDL trigger at the end.
    let inj_old = find_kernel(&tu, "fused_hc_inject_rmsnorm_fp16_bf16_sm120");
    assert_eq!(k[1].params, inj_old.params, "inject ABI");
    let norm = |b: &str| {
        squash(b)
            .replace("pdl_launch_dependents();", "")
            .replace("};}", "}}")
    };
    assert_eq!(norm(&k[1].body), norm(&inj_old.body), "inject math");
    assert!(src.contains("Grid: (4, B, 1), Block: (256, 1, 1)."));

    // --- V29-3 HC up_mix: same ABI as V7, 16-token tiles on blockIdx.y, weights decoded once.
    let up_old = find_kernel(&tu, "fused_hc_up_mix_nvfp4_v7_sm120");
    assert_eq!(k[2].params, up_old.params, "up_mix ABI");
    let up = &k[2].body;
    for s in [
        "__shared__ __align__(16) __half s_low_h[V29_HC_BM][8][40];",
        "const int m0 = blockIdx.y * V29_HC_BM;",
        "const int tile = min(V29_HC_BM, B - m0);",
        "#pragma unroll 1",
        "sigmoid_f(a * tensor_scale) * normed[(size_t)tok * 8192 + row]",
        "const float val = contrib * 0.25f;",
        "out_fp16[idx] = __float2half_rn(val);",
        "silu_f(x_low[(size_t)(m0 + bi) * 256 + tid] * 0.25f)",
    ] {
        assert!(up.contains(s), "up_mix: `{s}`");
    }
    assert!(!up.contains("b0 += 8"), "no serial 8-token loop");
    assert_eq!(up.matches("decode_fp4x2_to_h2_sm120(").count(), 2);
    assert_eq!(up.matches("__hfma2(").count(), 14);
    assert_eq!(up.matches("__hmul2(").count(), 2);
    assert_eq!(16 * 8 * 40 * 2, 10_240);
    assert!(src.contains("Static SMEM: 10,240 B."));
    assert!(src.contains("Grid: (256, (B + 15) / 16, 1), Block: (256, 1, 1)."));

    // --- V29-4 lm_head: V27 body with nvb = num_v_blocks (default 32, cap 32).
    let lm_old = find_kernel(&v27, "lmhead_nvfp4_w4a4_topk32_v27_sm120");
    assert_eq!(k[3].params, lm_old.params, "lm_head ABI");
    let lm_new = squash(&k[3].body)
        .replace(
            "constintnvb=(num_v_blocks>0)?num_v_blocks:V29_LM_VBLOCKS;",
            "",
        )
        .replace("if(nvb>V29_MAX_SPLITS||vb>=nvb", "if(vb>=nvb");
    assert_eq!(
        lm_new,
        squash(&lm_old.body).replace("num_v_blocks", "nvb"),
        "lm_head math"
    );
    assert!(src.contains("Grid: (nvb, ceil(B / 32), 1), Block: (128, 1, 1)."));

    // --- V29-5 verify: V25 body with K <= 16 and n_drafts = clamp(slot_draft_lens[c]).
    let ver_old = find_kernel(&v25, "lmhead_stoch_verify_multi_slot_v25_sm120");
    let mut want_params = ver_old.params.clone();
    want_params.insert(10, "constint32_t*__restrict__slot_draft_lens".to_string());
    assert_eq!(k[4].params, want_params, "verify ABI");
    let ndecl = "constintn_drafts=(slot_draft_lens!=nullptr)?min(max(slot_draft_lens[c],0),k_drafts):k_drafts;";
    let ver_new = squash(&k[4].body);
    assert!(ver_new.contains(ndecl));
    assert!(
        ver_new.find("pdl_wait_primary();").unwrap() < ver_new.find(ndecl).unwrap(),
        "slot_draft_lens read after the PDL wait"
    );
    assert_eq!(
        ver_new
            .replace(ndecl, "")
            .replace("b<=n_drafts", "b<K")
            .replace("n_drafts", "k_drafts"),
        squash(&ver_old.body).replace("V25_MAX_K", "V29_MAX_K"),
        "verify math with slot_draft_lens == nullptr"
    );
    for s in [
        "static_cast<uint32_t>(j)",
        "static_cast<uint32_t>(j+16)",
        "rng_step,31u)",
        "num_partials>1024",
    ] {
        assert!(ver_new.contains(s), "verify: `{s}`");
    }

    // --- V29-6 shortlist: V25 batched ABI with the length behind a device pointer.
    let sl_old = find_kernel(&v25d, "gemv_nvfp4_shortlist_lmhead_topk_batched_v25_sm120");
    let want_params: Vec<String> = sl_old
        .params
        .iter()
        .map(|p| {
            if p == "intshortlist_len" {
                "constint32_t*__restrict__d_short_len".to_string()
            } else {
                p.clone()
            }
        })
        .collect();
    assert_eq!(k[5].params, want_params, "shortlist ABI");
    let sl_new = squash(&k[5].body);
    let read = "pdl_wait_primary();constintshortlist_len=d_short_len[0];if(shortlist_len<=0)return;pdl_launch_dependents();";
    assert!(sl_new.contains(read), "length read after the PDL wait");
    let tail = |b: &str| {
        let s = squash(b);
        let at = s.find("if(lane<8)s_cur_min").expect("tail marker");
        s[at..].to_string()
    };
    assert_eq!(tail(&k[5].body), tail(&sl_old.body), "shortlist math");
    assert!(src.contains("Grid: (num_partials, (B + 7) / 8, 1), Block: (256, 1, 1)."));
}

// ============================================================================
// V29-1: shared gate BF16 dot
// ============================================================================

/// CPU model of `shared_gate_bf16_dot_v29_sm120` for one row: lane-strided FP32 fma chains,
/// then the 5-step XOR butterfly.
fn shared_gate_model(w: &[bf16], x: &[f32]) -> f32 {
    let k = x.len();
    let mut lanes = [0.0f32; 32];
    for (lane, acc) in lanes.iter_mut().enumerate() {
        let mut kk = lane * 4;
        while kk < k {
            for j in 0..4 {
                *acc = bf16_round(x[kk + j]).mul_add(w[kk + j].to_f32(), *acc);
            }
            kk += 128;
        }
    }
    for off in [16usize, 8, 4, 2, 1] {
        let prev = lanes;
        for (l, v) in lanes.iter_mut().enumerate() {
            *v = prev[l] + prev[l ^ off];
        }
    }
    lanes[0]
}

#[test]
fn v29_shared_gate_dot_matches_bf16_gemm_reference_for_any_b() {
    let k = 2048;
    let mut rng = Lcg::new(29);
    let w: Vec<bf16> = rng.vec(k, 0.08).into_iter().map(bf16::from_f32).collect();
    for b in [1usize, 3, 4, 5, 9, 257] {
        let x = rng.vec(b * k, 3.0);
        // Grid ((B + 3) / 4) x 4 warps covers every row exactly once.
        let mut hits = vec![0u32; b];
        for bx in 0..b.div_ceil(4) {
            for warp in 0..4 {
                let row = bx * 4 + warp;
                if row < b {
                    hits[row] += 1;
                }
            }
        }
        assert!(hits.iter().all(|&h| h == 1), "B = {b}: row coverage");

        let (mut rounding_gap, mut tol_sum) = (0.0f64, 0.0f64);
        for r in 0..b {
            let xr = &x[r * k..(r + 1) * k];
            let got = shared_gate_model(&w, xr);
            let (want, mag) = xr.iter().zip(&w).fold((0.0f64, 0.0f64), |(s, m), (&xv, wv)| {
                let t = f64::from(bf16_round(xv)) * f64::from(wv.to_f32());
                (s + t, m + t.abs())
            });
            // BF16 x BF16 products are exact in FP32; only the 2,048-term FP32 sum rounds.
            let tol = mag * 1e-6;
            assert!(
                (f64::from(got) - want).abs() <= tol,
                "B = {b} row {r}: {got} vs {want}"
            );
            let unrounded: f64 = xr
                .iter()
                .zip(&w)
                .map(|(&xv, wv)| f64::from(xv) * f64::from(wv.to_f32()))
                .sum();
            rounding_gap += (unrounded - want).abs();
            tol_sum += tol;
        }
        // The BF16 rounding of x is part of the cuBLAS contract, not noise.
        assert!(rounding_gap > 10.0 * tol_sum, "B = {b}: BF16 rounding visible");
    }
}

// ============================================================================
// V29-2: HC inject + RMSNorm for any B
// ============================================================================

struct HcInjectCase {
    inject_w: Vec<f32>,  // [4, 8192] (BF16 values)
    prev: Vec<f32>,      // [B, 8192]
    block_out: Vec<f32>, // [B, 2048]
    streams: Vec<f32>,   // [B, 4, 2048]
    norm_w: Vec<f32>,    // [4, 2048] (BF16 values)
}

fn hc_inject_case(b: usize, seed: u64) -> HcInjectCase {
    let mut rng = Lcg::new(seed);
    let bfv = |v: Vec<f32>| v.into_iter().map(bf16_round).collect::<Vec<f32>>();
    HcInjectCase {
        inject_w: bfv(rng.vec(4 * 8192, 0.05)),
        prev: rng.vec(b * 8192, 1.5),
        block_out: rng.vec(b * 2048, 2.0),
        streams: rng.vec(b * 8192, 1.0),
        norm_w: bfv(rng.vec(4 * 2048, 0.3)),
    }
}

fn shfl_down_tree(mut v: [f32; 32]) -> f32 {
    for off in [16usize, 8, 4, 2, 1] {
        let prev = v;
        for (l, x) in v.iter_mut().enumerate() {
            *x = prev[l] + prev[if l + off < 32 { l + off } else { l }];
        }
    }
    v[0]
}

fn block_sum8(w: &[f32; 8]) -> f32 {
    (w[0] + w[1]) + (w[2] + w[3]) + ((w[4] + w[5]) + (w[6] + w[7]))
}

/// CPU model of `fused_hc_inject_rmsnorm_wide_v29_sm120` over the whole (4, B) grid.
/// Returns (in-place streams, F32 normed, FP16 normed).
fn hc_inject_model(c: &HcInjectCase, b: usize, eps: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut streams = c.streams.clone();
    let mut normed = vec![0.0f32; b * 8192];
    for t in 0..b {
        for s in 0..4 {
            let mut warp_dot = [0.0f32; 8];
            for (wid, wd) in warp_dot.iter_mut().enumerate() {
                let mut lanes = [0.0f32; 32];
                for (lane, dot) in lanes.iter_mut().enumerate() {
                    let tid = wid * 32 + lane;
                    for pass in 0..4 {
                        let base = (tid + pass * 256) * 8;
                        let w = &c.inject_w[s * 8192 + base..s * 8192 + base + 8];
                        let x = &c.prev[t * 8192 + base..t * 8192 + base + 8];
                        for h in [0usize, 4] {
                            let inner = w[h + 3].mul_add(x[h + 3], *dot);
                            let inner = w[h + 2].mul_add(x[h + 2], inner);
                            let inner = w[h + 1].mul_add(x[h + 1], inner);
                            *dot = w[h].mul_add(x[h], inner);
                        }
                    }
                }
                *wd = shfl_down_tree(lanes);
            }
            let alpha = 2.0 * sigmoid(block_sum8(&warp_dot) * 0.25);
            let off = t * 8192 + s * 2048;
            for i in 0..2048 {
                streams[off + i] = c.block_out[t * 2048 + i].mul_add(alpha, streams[off + i]);
            }
            let mut warp_sq = [0.0f32; 8];
            for (wid, wq) in warp_sq.iter_mut().enumerate() {
                let mut lanes = [0.0f32; 32];
                for (lane, lsq) in lanes.iter_mut().enumerate() {
                    let v = &streams[off + (wid * 32 + lane) * 8..][..8];
                    let a = v[0].mul_add(v[0], v[1].mul_add(v[1], v[2].mul_add(v[2], v[3] * v[3])));
                    *lsq = v[4].mul_add(v[4], v[5].mul_add(v[5], v[6].mul_add(v[6], v[7].mul_add(v[7], a))));
                }
                *wq = shfl_down_tree(lanes);
            }
            let inv = 1.0 / (block_sum8(&warp_sq) * (1.0 / 2048.0) + eps).sqrt();
            for i in 0..2048 {
                normed[off + i] = streams[off + i] * inv * (c.norm_w[s * 2048 + i] + 1.0);
            }
        }
    }
    let normed_h = normed.iter().map(|&v| f16_round(v)).collect();
    (streams, normed, normed_h)
}

#[test]
fn v29_hc_inject_rmsnorm_wide_matches_fp64_past_the_b8_cap() {
    let eps = 1e-6f32;
    for b in [1usize, 9, 33] {
        let c = hc_inject_case(b, 100 + b as u64);
        let (streams, normed, normed_h) = hc_inject_model(&c, b, eps);
        let mut want_streams = Vec::with_capacity(b * 8192);
        let mut want_normed = Vec::with_capacity(b * 8192);
        for t in 0..b {
            for s in 0..4 {
                let dot: f64 = (0..8192)
                    .map(|i| f64::from(c.inject_w[s * 8192 + i]) * f64::from(c.prev[t * 8192 + i]))
                    .sum();
                let alpha = 2.0 / (1.0 + (-dot * 0.25).exp());
                let v: Vec<f64> = (0..2048)
                    .map(|i| {
                        f64::from(c.streams[t * 8192 + s * 2048 + i])
                            + alpha * f64::from(c.block_out[t * 2048 + i])
                    })
                    .collect();
                let ms = v.iter().map(|x| x * x).sum::<f64>() / 2048.0;
                let inv = 1.0 / (ms + f64::from(eps)).sqrt();
                want_normed.extend(
                    v.iter()
                        .enumerate()
                        .map(|(i, x)| x * inv * (1.0 + f64::from(c.norm_w[s * 2048 + i]))),
                );
                want_streams.extend(v);
            }
        }
        assert!(rel_l2(&streams, &want_streams) < 1e-6, "B = {b}: streams");
        assert!(rel_l2(&normed, &want_normed) < 1e-5, "B = {b}: normed");
        assert!(
            normed_h
                .iter()
                .zip(&normed)
                .all(|(&h, &f)| h == f16_round(f)),
            "FP16 output is the RN cast of the F32 output"
        );
        // Grid (4, B): every (token, stream) block exactly once, no B cap.
        let blocks: HashSet<(usize, usize)> =
            (0..b).flat_map(|t| (0..4).map(move |s| (s, t))).collect();
        assert_eq!(blocks.len(), 4 * b);
    }
}

// ============================================================================
// V29-3: 16-token HC up_mix
// ============================================================================

struct Nvfp4Rows {
    packed: Vec<u8>, // [rows, cols / 2]
    scales: Vec<u8>, // [rows, cols / 16]
    cols: usize,
}

fn quantize_nvfp4(w: &[f32], cols: usize) -> Nvfp4Rows {
    let mut packed = vec![0u8; w.len() / 2];
    let mut scales = vec![0u8; w.len() / 16];
    for (blk, chunk) in w.chunks_exact(16).enumerate() {
        let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let sc = encode_fp8_e4m3(amax / 6.0);
        let s = decode_fp8_e4m3(sc);
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        for (j, pair) in chunk.chunks_exact(2).enumerate() {
            let lo = encode_nvfp4_e2m1(pair[0] * inv) & 0xF;
            let hi = encode_nvfp4_e2m1(pair[1] * inv) & 0xF;
            packed[blk * 8 + j] = lo | (hi << 4);
        }
        scales[blk] = sc;
    }
    Nvfp4Rows {
        packed,
        scales,
        cols,
    }
}

impl Nvfp4Rows {
    fn nib(&self, row: usize, k: usize) -> f32 {
        let byte = self.packed[row * self.cols / 2 + k / 2];
        decode_nvfp4_e2m1(if k.is_multiple_of(2) { byte & 0xF } else { byte >> 4 })
    }

    fn scale(&self, row: usize, k: usize) -> f32 {
        decode_fp8_e4m3(self.scales[row * self.cols / 16 + k / 16])
    }
}

fn hmul(a: f32, b: f32) -> f32 {
    f16::from_f64(f64::from(a) * f64::from(b)).to_f32()
}

fn hfma(a: f32, b: f32, c: f32) -> f32 {
    f16::from_f64(f64::from(a).mul_add(f64::from(b), f64::from(c))).to_f32()
}

/// One lane's packed __half2 chain: 8 half2 products over 16 weights starting at k0.
fn half2_chain(w: &Nvfp4Rows, row: usize, k0: usize, xs: &[f32]) -> f32 {
    let mut a = [0.0f32; 2];
    for (e, acc) in a.iter_mut().enumerate() {
        *acc = hmul(w.nib(row, k0 + e), xs[k0 + e]);
        for p in 1..8 {
            let k = k0 + 2 * p + e;
            *acc = hfma(w.nib(row, k), xs[k], *acc);
        }
    }
    a[0] + a[1]
}

/// CPU model of `fused_hc_up_mix_nvfp4_wide_v29_sm120` for one (token, col).
fn hc_up_mix_model(w: &Nvfp4Rows, ts: f32, xs_h: &[f32], normed_t: &[f32], col: usize) -> f32 {
    let mut c = [0.0f32; 4];
    for (s, cs) in c.iter_mut().enumerate() {
        let row = s * 2048 + col;
        let mut q = [0.0f32; 8];
        for (ql, a) in q.iter_mut().enumerate() {
            let k0 = ql * 32;
            let f0 = half2_chain(w, row, k0, xs_h);
            let f1 = half2_chain(w, row, k0 + 16, xs_h);
            *a = f1.mul_add(w.scale(row, k0 + 16), f0 * w.scale(row, k0));
        }
        let a = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
        *cs = sigmoid(a * ts) * normed_t[row];
    }
    ((c[0] + c[2]) + (c[1] + c[3])) * 0.25
}

#[test]
fn v29_hc_up_mix_wide_tiles_cover_every_token_and_match_fp64() {
    // Tile coverage: grid.y = ceil(B / 16), tile = min(16, B - m0), every token exactly once.
    for b in (1usize..=70).chain([2048]) {
        let mut hits = vec![0u32; b];
        for by in 0..b.div_ceil(16) {
            let m0 = by * 16;
            assert!(m0 < b);
            let tile = 16.min(b - m0);
            for bi in 0..tile {
                hits[m0 + bi] += 1;
            }
        }
        assert!(hits.iter().all(|&h| h == 1), "B = {b}");
    }
    assert_eq!(256 * 2048usize.div_ceil(16), 32_768, "CTAs at B = 2048");

    let b = 19usize;
    let mut rng = Lcg::new(7);
    let w = quantize_nvfp4(&rng.vec(8192 * 256, 0.4), 256);
    let ts = 0.75f32;
    let x_low = rng.vec(b * 256, 6.0);
    let normed = rng.vec(b * 8192, 1.2);
    let cols: Vec<usize> = (0..2048).step_by(37).chain([2047]).collect();
    let mut got = Vec::new();
    let mut want = Vec::new();
    for t in 0..b {
        let xs: Vec<f32> = x_low[t * 256..(t + 1) * 256]
            .iter()
            .map(|&v| f16_round(silu(v * 0.25)))
            .collect();
        let nt = &normed[t * 8192..(t + 1) * 8192];
        for &col in &cols {
            got.push(hc_up_mix_model(&w, ts, &xs, nt, col));
            let mut acc = 0.0f64;
            for s in 0..4 {
                let row = s * 2048 + col;
                let a: f64 = (0..256)
                    .map(|k| {
                        f64::from(w.nib(row, k) * w.scale(row, k))
                            * f64::from(silu(x_low[t * 256 + k] * 0.25))
                    })
                    .sum();
                acc += f64::from(nt[row]) / (1.0 + (-a * f64::from(ts)).exp());
            }
            want.push(acc * 0.25);
        }
    }
    let err = rel_l2(&got, &want);
    assert!(err < 3e-3, "FP16 packed-FMA up_mix vs FP64: {err}");
}

// ============================================================================
// V29-4: 32-V-block lm_head partial Top-32
// ============================================================================

fn resolve_nvb(num_v_blocks: i32) -> Option<usize> {
    let nvb = if num_v_blocks > 0 { num_v_blocks } else { 32 };
    (nvb <= 32).then_some(nvb as usize)
}

/// CPU model of the lm_head Top-32 epilogue over dense logits `[B, V]`:
/// returns `[B, nvb, 32]` sorted partial lists (padding -inf / -1).
fn lmhead_partials_model(logits: &[f32], v: usize, nvb: usize) -> (Vec<f32>, Vec<i32>) {
    let b = logits.len() / v;
    let chunk = v.div_ceil(nvb);
    let mut vals = vec![f32::NEG_INFINITY; b * nvb * 32];
    let mut ids = vec![-1i32; b * nvb * 32];
    for r in 0..b {
        for vb in 0..nvb {
            let beg = (vb * chunk).min(v);
            let end = (beg + chunk).min(v);
            let slice: Vec<(f32, i32)> = (beg..end).map(|i| (logits[r * v + i], i as i32)).collect();
            for (j, (val, id)) in exact_topk(&slice, 32).into_iter().enumerate() {
                vals[(r * nvb + vb) * 32 + j] = val;
                ids[(r * nvb + vb) * 32 + j] = id;
            }
        }
    }
    (vals, ids)
}

#[test]
fn v29_lmhead_32_vblock_partials_merge_to_exact_top32() {
    assert_eq!(resolve_nvb(0), Some(32));
    assert_eq!(resolve_nvb(-3), Some(32));
    assert_eq!(resolve_nvb(16), Some(16));
    assert_eq!(resolve_nvb(32), Some(32));
    assert_eq!(resolve_nvb(33), None, "more partials than the verify supports");
    let ctas = |b: usize| 32 * b.div_ceil(32);
    assert_eq!(ctas(256), 256);
    assert_eq!(ctas(384), 384);
    assert!(ctas(352) >= 2 * 170, "both CTA slots of all 170 SMs busy from B = 352");

    let mut rng = Lcg::new(4);
    for &(v, b, nvb) in &[(248_320usize, 2usize, 32usize), (40, 3, 32), (1003, 2, 16)] {
        let mut logits = rng.vec(v * b, 9.0);
        for r in 0..b {
            for &i in &[3usize, v / 2, v - 1] {
                logits[r * v + i] = 77.0; // ties across V-blocks: lower id first
            }
            logits[r * v + 1] = f32::NAN;
        }
        let (vals, ids) = lmhead_partials_model(&logits, v, nvb);
        for r in 0..b {
            let base = r * nvb * 32;
            for vb in 0..nvb {
                let p = &vals[base + vb * 32..base + (vb + 1) * 32];
                assert!(p.windows(2).all(|w| w[0] >= w[1] || w[1] == f32::NEG_INFINITY));
            }
            let merged = merge_partials(&vals[base..base + nvb * 32], &ids[base..base + nvb * 32], 32);
            assert_eq!(merged, exact_row_topk(&logits[r * v..(r + 1) * v], 32), "V = {v}");
            let ties: Vec<i32> = merged.iter().filter(|e| e.0 == 77.0).map(|e| e.1).collect();
            assert_eq!(ties, [3, (v / 2) as i32, (v - 1) as i32]);
        }
    }
}

// ============================================================================
// V29-5: K <= 16 multi-slot stochastic verify with per-slot draft counts
// ============================================================================

#[derive(Clone, Copy)]
struct SlotSampling {
    inv_temp: f32,
    top_p: f32,
    min_p: f32,
    seed_lo: u32,
    seed_hi: u32,
    step: u32,
    top_k_eff: u32,
}

struct VerifyIo<'a> {
    vals: &'a [f32],
    ids: &'a [i32],
    num_partials: usize,
    tokens: &'a [i32],
    dist: Option<(&'a [i32], &'a [f32], &'a [i32])>,
    stride_k: usize,
    slot_draft_lens: Option<&'a [i32]>,
}

/// CPU model of `lmhead_topk_stoch_reduce_verify_multi_slot_v29_sm120` (block c = slot c).
/// Returns the accepted ids of every slot. Rows past n_c are never read.
fn v29_verify_model(io: &VerifyIo<'_>, sampling: &[SlotSampling], k: usize) -> Option<Vec<Vec<i32>>> {
    if !(1..=16).contains(&k) || io.num_partials == 0 || io.num_partials > 1024 {
        return None;
    }
    let row = io.num_partials * 32;
    let kd = k - 1;
    let mut out = Vec::new();
    for (c, smp) in sampling.iter().enumerate() {
        let n = io
            .slot_draft_lens
            .map_or(kd, |l| (l[c].max(0) as usize).min(kd));
        let rows = c * k * row..(c * k + n + 1) * row;
        let filt = gpu_topk_softmax_filter_reduce_ref(
            &io.vals[rows.clone()],
            &io.ids[rows],
            n + 1,
            io.num_partials,
            32,
            &TopKFilterParams {
                inv_temp: smp.inv_temp,
                top_p: smp.top_p,
                min_p: smp.min_p,
                seed_lo: smp.seed_lo,
                seed_hi: smp.seed_hi,
                rng_step: smp.step,
                rng_substream: 0,
                top_k_eff: smp.top_k_eff as usize,
            },
        )
        .unwrap();
        let d0 = c * io.stride_k;
        let dist = io
            .dist
            .map(|(ids, probs, lens)| (&ids[d0 * 32..(d0 + n) * 32], &probs[d0 * 32..(d0 + n) * 32], &lens[d0..d0 + n]));
        out.push(
            gpu_mtp_stochastic_verify_ref(
                &filt.ids,
                &filt.probs,
                &filt.lens,
                &io.tokens[d0..d0 + n],
                dist,
                &StochasticVerifyParams {
                    inv_temp: smp.inv_temp,
                    seed_lo: smp.seed_lo,
                    seed_hi: smp.seed_hi,
                    rng_step: smp.step,
                },
            )
            .unwrap(),
        );
    }
    Some(out)
}

/// Independent dense-logit lossless speculative sampler (top-32 softmax at 1 / inv_temp,
/// accept with min(1, p / q), residual (p - q)_+ on reject, bonus from the next row).
fn dense_rejection_sample(rows: &[Vec<f32>], drafts: &[i32], q: &[Vec<(i32, f32)>], smp: &SlotSampling) -> Vec<i32> {
    let target = |row: &[f32]| -> Vec<(i32, f32)> {
        let top = exact_row_topk(row, 32);
        let mx = top[0].0;
        let w: Vec<f32> = top.iter().map(|e| ((e.0 - mx) * smp.inv_temp).exp()).collect();
        let s: f32 = w.iter().sum();
        top.iter().zip(w).map(|(e, wi)| (e.1, wi / s)).collect()
    };
    let pick = |dist: &[(i32, f32)], u: f32| -> i32 {
        let mut cdf = 0.0f32;
        for &(id, p) in dist {
            cdf += p;
            if cdf > u {
                return id;
            }
        }
        dist.last().unwrap().0
    };
    let mut out = Vec::new();
    for (j, &d) in drafts.iter().enumerate() {
        let p = target(&rows[j]);
        let p_d: f32 = p.iter().filter(|e| e.0 == d).map(|e| e.1).sum();
        let q_d: f32 = q[j].iter().filter(|e| e.0 == d).map(|e| e.1).sum();
        if q_d > 0.0 && philox_u01_ref(smp.seed_lo, smp.seed_hi, smp.step, j as u32) * q_d < p_d {
            out.push(d);
            continue;
        }
        let res: Vec<(i32, f32)> = p
            .iter()
            .map(|&(id, pi)| (id, (pi - q[j].iter().find(|e| e.0 == id).map_or(0.0, |e| e.1)).max(0.0)))
            .collect();
        let z: f32 = res.iter().map(|e| e.1).sum();
        let dist: Vec<(i32, f32)> = if z > 1e-12 {
            res.iter().map(|&(id, r)| (id, r / z)).collect()
        } else {
            p.clone()
        };
        out.push(pick(&dist, philox_u01_ref(smp.seed_lo, smp.seed_hi, smp.step, (j + 16) as u32)));
        return out;
    }
    out.push(pick(&target(&rows[drafts.len()]), philox_u01_ref(smp.seed_lo, smp.seed_hi, smp.step, 31)));
    out
}

const POISON_ID: i32 = 999;

/// `C * K` logit rows over `n` vocab entries; rows past each slot's n_c carry a huge logit at
/// `POISON_ID` so any read of a padded row would surface it.
fn verify_logits(c_count: usize, k: usize, n: usize, lens: &[usize], seed: u64, scale: f32) -> Vec<Vec<f32>> {
    let mut rng = Lcg::new(seed);
    (0..c_count * k)
        .map(|r| {
            let mut row = rng.vec(n, scale);
            if r % k > lens[r / k] {
                row[POISON_ID as usize] = 1.0e4;
            }
            row
        })
        .collect()
}

fn partials_of(rows: &[Vec<f32>], nvb: usize) -> (Vec<f32>, Vec<i32>) {
    let flat: Vec<f32> = rows.concat();
    lmhead_partials_model(&flat, rows[0].len(), nvb)
}

#[test]
fn v29_k16_verify_philox_substreams_stay_disjoint_only_up_to_k16() {
    let streams = |k: usize| -> Vec<u32> {
        let kd = k - 1;
        let mut s: Vec<u32> = (0..kd as u32).collect();
        s.extend((0..kd as u32).map(|j| j + 16));
        s.push(31);
        s
    };
    for k in 1..=16 {
        let s = streams(k);
        let set: HashSet<u32> = s.iter().copied().collect();
        assert_eq!(set.len(), s.len(), "K = {k}: accept / residual / bonus collide");
        assert!(s.iter().all(|&x| x < 32));
    }
    let s17 = streams(17);
    let set17: HashSet<u32> = s17.iter().copied().collect();
    assert!(set17.len() < s17.len(), "K = 17 reuses a substream: the guard must stay at 16");
}

#[test]
fn v29_k16_verify_with_slot_draft_lens_matches_dense_rejection_sampling() {
    let (c_count, k, n, nvb) = (4usize, 16usize, 2048usize, 32usize);
    let (kd, stride_k) = (k - 1, 16usize);
    let lens_i32 = [15i32, 7, 0, 3];
    let lens: Vec<usize> = lens_i32.iter().map(|&l| l as usize).collect();
    let rows = verify_logits(c_count, k, n, &lens, 1234, 0.6);
    let (vals, ids) = partials_of(&rows, nvb);
    let top_ids: Vec<Vec<i32>> = rows
        .iter()
        .map(|r| exact_row_topk(r, 32).iter().map(|e| e.1).collect())
        .collect();

    // Draft distributions of 8 target candidates per valid position; padded positions point at
    // POISON_ID with probability 1.
    let shape = [0.30f32, 0.22, 0.15, 0.11, 0.08, 0.06, 0.05, 0.03];
    let mut d_ids = vec![-1i32; c_count * stride_k * 32];
    let mut d_probs = vec![0.0f32; c_count * stride_k * 32];
    let mut d_lens = vec![0i32; c_count * stride_k];
    let mut pairs = vec![vec![Vec::new(); kd]; c_count];
    for c in 0..c_count {
        for (j, pj) in pairs[c].iter_mut().enumerate() {
            let slot = c * stride_k + j;
            if j >= lens[c] {
                d_ids[slot * 32] = POISON_ID;
                d_probs[slot * 32] = 1.0;
                d_lens[slot] = 1;
                continue;
            }
            d_lens[slot] = 8;
            for (r, &p) in shape.iter().enumerate() {
                let id = top_ids[c * k + j][(r * 3 + c + j) % 12];
                d_ids[slot * 32 + r] = id;
                d_probs[slot * 32 + r] = p;
                pj.push((id, p));
            }
        }
    }

    let mut seen_adv = HashSet::new();
    for round in 0..48u32 {
        let sampling: Vec<SlotSampling> = (0..c_count as u32)
            .map(|c| SlotSampling {
                inv_temp: 5.0,
                top_p: 1.0,
                min_p: 0.0,
                seed_lo: 0xC0FFEE + c,
                seed_hi: 77 * c,
                step: round * 5 + c,
                top_k_eff: 32,
            })
            .collect();
        let mut tokens = vec![POISON_ID; c_count * stride_k];
        for (c, smp) in sampling.iter().enumerate() {
            for j in 0..lens[c] {
                let u = philox_u01_ref(smp.seed_lo, smp.seed_hi, smp.step, 40 + j as u32);
                let mut cdf = 0.0;
                tokens[c * stride_k + j] = pairs[c][j].last().unwrap().0;
                for &(id, p) in &pairs[c][j] {
                    cdf += p;
                    if cdf > u {
                        tokens[c * stride_k + j] = id;
                        break;
                    }
                }
            }
        }
        let io = VerifyIo {
            vals: &vals,
            ids: &ids,
            num_partials: nvb,
            tokens: &tokens,
            dist: Some((&d_ids, &d_probs, &d_lens)),
            stride_k,
            slot_draft_lens: Some(&lens_i32),
        };
        let got = v29_verify_model(&io, &sampling, k).unwrap();
        for (c, smp) in sampling.iter().enumerate() {
            let want = dense_rejection_sample(
                &rows[c * k..c * k + lens[c] + 1],
                &tokens[c * stride_k..c * stride_k + lens[c]],
                &pairs[c][..lens[c]],
                smp,
            );
            assert_eq!(got[c], want, "round {round} slot {c}");
            assert!((1..=lens[c] + 1).contains(&got[c].len()));
            assert!(!got[c].contains(&POISON_ID), "padded row leaked a token");
            seen_adv.insert((c, got[c].len()));
        }
    }
    let slot0: HashSet<usize> = seen_adv.iter().filter(|e| e.0 == 0).map(|e| e.1).collect();
    assert!(slot0.len() >= 3, "K = 16 slot exercises early and long acceptance: {slot0:?}");
    assert!(seen_adv.contains(&(2, 1)), "n_c = 0 emits exactly the bonus token");

    // Without slot_draft_lens every slot verifies all 15 drafts (V25 behaviour at K = 16).
    let full = [15i32; 4];
    let io_full = VerifyIo {
        vals: &vals,
        ids: &ids,
        num_partials: nvb,
        tokens: &[POISON_ID; 64],
        dist: None,
        stride_k,
        slot_draft_lens: Some(&full),
    };
    let io_null = VerifyIo {
        slot_draft_lens: None,
        ..io_full
    };
    let greedy = [SlotSampling {
        inv_temp: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        seed_lo: 1,
        seed_hi: 2,
        step: 3,
        top_k_eff: 0,
    }; 4];
    assert_eq!(
        v29_verify_model(&io_null, &greedy, k),
        v29_verify_model(&io_full, &greedy, k)
    );
    assert!(v29_verify_model(&io_null, &greedy, 17).is_none(), "K = 17 rejected");
    assert!(v29_verify_model(&io_null, &greedy, 16).is_some());
}

#[test]
fn v25_verify_cap_is_raised_to_k16_with_v29_substreams_and_full_length_math() {
    // Source: V25_MAX_K == V29_MAX_K == 16, the V25 reducer guards K with it and sizes its
    // per-row shared buffers by it, and it draws accept / residual / bonus from j / j + 16 / 31
    // (disjoint for every K <= 16, see the substream test above).
    let v25 = kernel_source("qwen4_sm120_pro6000_verify.cuh");
    assert!(v25.contains("#define V25_MAX_K 16"), "V25 verify cap still below K = 16");
    assert!(kernel_source("qwen4_sm120_v29.cuh").contains("#define V29_MAX_K 16"));
    let ver = squash(&find_kernel(&strip_comments(&v25), "lmhead_stoch_verify_multi_slot_v25_sm120").body);
    for s in [
        "K>V25_MAX_K",
        "__shared__int32_ts_t_ids[V25_MAX_K][32];",
        "__shared__floats_t_probs[V25_MAX_K][32];",
        "__shared__ints_t_lens[V25_MAX_K];",
        "static_cast<uint32_t>(j)",
        "static_cast<uint32_t>(j+16)",
        "rng_step,31u)",
    ] {
        assert!(ver.contains(s), "V25 verify: `{s}`");
    }

    // Math: V25 (no slot_draft_lens) at K = 16 verifies all 15 drafts of every slot and matches
    // the independent dense rejection sampler, including the full-accept bonus from row 15.
    let (c_count, k, n, nvb, stride_k) = (3usize, 16usize, 2048usize, 32usize, 15usize);
    let lens = vec![15usize; c_count];
    let mut rows = verify_logits(c_count, k, n, &lens, 4321, 0.6);
    // A 1.0..2.0 peak on each row's argmax makes p(argmax) span ~0.2..0.65 against q = 0.4, so
    // accept chains vary from early rejects to the full 15-draft + bonus path.
    let mut peak = Lcg::new(77);
    for row in rows.iter_mut() {
        let am = exact_row_topk(row, 1)[0].1 as usize;
        row[am] += 1.5 + peak.sym(0.5);
    }
    let (vals, ids) = partials_of(&rows, nvb);
    let mut d_ids = vec![-1i32; c_count * stride_k * 32];
    let mut d_probs = vec![0.0f32; c_count * stride_k * 32];
    let mut d_lens = vec![0i32; c_count * stride_k];
    let mut pairs = vec![vec![Vec::new(); stride_k]; c_count];
    for c in 0..c_count {
        for (j, pj) in pairs[c].iter_mut().enumerate() {
            let slot = c * stride_k + j;
            let top = exact_row_topk(&rows[c * k + j], 4);
            d_lens[slot] = 4;
            for (r, (&(_, id), p)) in top.iter().zip([0.4f32, 0.3, 0.2, 0.1]).enumerate() {
                d_ids[slot * 32 + r] = id;
                d_probs[slot * 32 + r] = p;
                pj.push((id, p));
            }
        }
    }
    let mut max_adv = 0;
    for round in 0..32u32 {
        let sampling: Vec<SlotSampling> = (0..c_count as u32)
            .map(|c| SlotSampling {
                inv_temp: 2.0,
                top_p: 1.0,
                min_p: 0.0,
                seed_lo: 0xBEEF + c,
                seed_hi: 13 * c,
                step: round * 3 + c,
                top_k_eff: 32,
            })
            .collect();
        // Drafts are each row's target argmax so long accept chains reach the K = 16 bonus.
        let tokens: Vec<i32> = (0..c_count * stride_k)
            .map(|s| pairs[s / stride_k][s % stride_k][0].0)
            .collect();
        let io = VerifyIo {
            vals: &vals,
            ids: &ids,
            num_partials: nvb,
            tokens: &tokens,
            dist: Some((&d_ids, &d_probs, &d_lens)),
            stride_k,
            slot_draft_lens: None,
        };
        let got = v29_verify_model(&io, &sampling, k).unwrap();
        for (c, smp) in sampling.iter().enumerate() {
            let want = dense_rejection_sample(
                &rows[c * k..(c + 1) * k],
                &tokens[c * stride_k..(c + 1) * stride_k],
                &pairs[c],
                smp,
            );
            assert_eq!(got[c], want, "round {round} slot {c}");
            assert!((1..=k).contains(&got[c].len()));
            max_adv = max_adv.max(got[c].len());
        }
    }
    assert!(max_adv > 12, "K = 16 accept chains run past the old K = 12 cap: {max_adv}");
}

#[test]
fn v29_greedy_k16_verify_follows_the_argmax_chain_up_to_each_slot_len() {
    let (c_count, k, n, nvb, stride_k) = (3usize, 16usize, 4096usize, 32usize, 15usize);
    let lens_i32 = [15i32, 9, 2];
    let lens: Vec<usize> = lens_i32.iter().map(|&l| l as usize).collect();
    let rows = verify_logits(c_count, k, n, &lens, 99, 6.0);
    let (vals, ids) = partials_of(&rows, nvb);
    let am: Vec<i32> = rows.iter().map(|r| exact_row_topk(r, 1)[0].1).collect();
    // Slot 0 accepts all 15 drafts; slot 1 diverges at j = 4; slot 2 accepts its 2 drafts.
    let mut tokens = vec![POISON_ID; c_count * stride_k];
    for c in 0..c_count {
        for j in 0..lens[c] {
            tokens[c * stride_k + j] = if c == 1 && j == 4 { am[c * k + j] + 1 } else { am[c * k + j] };
        }
    }
    let greedy = [SlotSampling {
        inv_temp: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        seed_lo: 1,
        seed_hi: 2,
        step: 3,
        top_k_eff: 0,
    }; 3];
    let io = VerifyIo {
        vals: &vals,
        ids: &ids,
        num_partials: nvb,
        tokens: &tokens,
        dist: None,
        stride_k,
        slot_draft_lens: Some(&lens_i32),
    };
    let got = v29_verify_model(&io, &greedy, k).unwrap();
    assert_eq!(got[0], am[0..16].to_vec(), "15 accepts + bonus");
    assert_eq!(got[1], am[16..21].to_vec(), "diverge at j = 4");
    assert_eq!(got[2], am[32..35].to_vec(), "2 accepts + bonus from row n_c = 2");
    assert!(got.iter().all(|g| !g.contains(&POISON_ID)));
}

#[test]
fn v29_k16_verify_is_lossless_first_token_distribution_equals_target() {
    // A K = 16 slot with n_c = 1: the first emitted token must follow the filtered target p_0
    // whatever q is, and the 14 padded rows (poisoned) must never be read.
    let (k, n, nvb) = (16usize, 1024usize, 32usize);
    let rows = verify_logits(1, k, n, &[1], 4242, 0.35);
    let (vals, ids) = partials_of(&rows, nvb);
    let top0 = exact_row_topk(&rows[0], 32);
    let mx = top0[0].0;
    let w: Vec<f64> = top0.iter().map(|e| f64::from(((e.0 - mx) * 5.0).exp())).collect();
    let wsum: f64 = w.iter().sum();
    let q = [(top0[5].1, 0.4f32), (top0[0].1, 0.1), (top0[12].1, 0.3), (top0[31].1, 0.2)];
    let mut d_ids = vec![-1i32; 15 * 32];
    let mut d_probs = vec![0.0f32; 15 * 32];
    let mut d_lens = vec![1i32; 15];
    for (r, &(id, p)) in q.iter().enumerate() {
        d_ids[r] = id;
        d_probs[r] = p;
    }
    d_lens[0] = 4;
    let slot_len = [1i32];

    let trials = 20_000u32;
    let mut counts = HashMap::<i32, u32>::new();
    let mut tokens = vec![POISON_ID; 15];
    for step in 0..trials {
        let smp = SlotSampling {
            inv_temp: 5.0,
            top_p: 1.0,
            min_p: 0.0,
            seed_lo: 0x5EED,
            seed_hi: 0xBEEF,
            step,
            top_k_eff: 32,
        };
        let u = philox_u01_ref(smp.seed_lo, smp.seed_hi, step, 40);
        let mut cdf = 0.0;
        tokens[0] = q[3].0;
        for &(id, p) in &q {
            cdf += p;
            if cdf > u {
                tokens[0] = id;
                break;
            }
        }
        let io = VerifyIo {
            vals: &vals,
            ids: &ids,
            num_partials: nvb,
            tokens: &tokens,
            dist: Some((&d_ids, &d_probs, &d_lens)),
            stride_k: 15,
            slot_draft_lens: Some(&slot_len),
        };
        let got = v29_verify_model(&io, &[smp], k).unwrap();
        assert!(got[0].len() <= 2 && !got[0].contains(&POISON_ID));
        *counts.entry(got[0][0]).or_default() += 1;
    }
    for (e, wi) in top0.iter().zip(&w) {
        let p = wi / wsum;
        let emp = f64::from(*counts.get(&e.1).unwrap_or(&0)) / f64::from(trials);
        let sigma = (p * (1.0 - p) / f64::from(trials)).sqrt();
        assert!((emp - p).abs() <= 5.0 * sigma + 1e-3, "token {}: {emp} vs {p}", e.1);
    }
}

// ============================================================================
// V29-6: device-length shortlist lm_head (Graph A replay)
// ============================================================================

/// CPU model of the batched shortlist Stage-1 over precomputed shortlist logits `[B, len]`:
/// partial bx holds shortlist entries idx with (idx / 8) % num_partials == bx (warp-strided
/// sweep), Top-K by (value desc, vocab id asc), padding -inf / -1. `None` when nothing runs.
fn shortlist_model(
    logits: &[Vec<f32>],
    shortlist_ids: &[i32],
    shortlist_len: i32,
    num_partials: usize,
    top_k: usize,
) -> Option<(Vec<f32>, Vec<i32>)> {
    if shortlist_len <= 0 {
        return None;
    }
    let len = shortlist_len as usize;
    let b = logits.len();
    let mut vals = vec![f32::NEG_INFINITY; b * num_partials * top_k];
    let mut ids = vec![-1i32; b * num_partials * top_k];
    for (t, row) in logits.iter().enumerate() {
        for bx in 0..num_partials {
            let cands: Vec<(f32, i32)> = (0..len)
                .filter(|idx| (idx / 8) % num_partials == bx)
                .map(|idx| (row[idx], shortlist_ids[idx]))
                .collect();
            for (j, (v, id)) in exact_topk(&cands, top_k).into_iter().enumerate() {
                vals[(t * num_partials + bx) * top_k + j] = v;
                ids[(t * num_partials + bx) * top_k + j] = id;
            }
        }
    }
    Some((vals, ids))
}

/// Kernel arguments captured once into the draft graph: the length lives behind a pointer.
struct CapturedArgs {
    d_short_len: Rc<Cell<i32>>,
    num_partials: usize,
    top_k: usize,
}

fn replay(args: &CapturedArgs, logits: &[Vec<f32>], shortlist_ids: &[i32]) -> Option<(Vec<f32>, Vec<i32>)> {
    shortlist_model(logits, shortlist_ids, args.d_short_len.get(), args.num_partials, args.top_k)
}

#[test]
fn v29_dynlen_shortlist_replays_one_capture_as_the_shortlist_grows() {
    let (b, cap, vocab) = (12usize, 4096usize, 248_320i32);
    let mut rng = Lcg::new(66);
    let shortlist_ids: Vec<i32> = (0..cap as i32).map(|i| (i * 7919 + 13) % vocab).collect();
    let logits: Vec<Vec<f32>> = (0..b).map(|_| rng.vec(cap, 5.0)).collect();
    let cell = Rc::new(Cell::new(0));
    let args = CapturedArgs {
        d_short_len: Rc::clone(&cell),
        num_partials: 64,
        top_k: 32,
    };
    assert!(replay(&args, &logits, &shortlist_ids).is_none(), "len 0: no writes");
    for len in [1i32, 9, 300, 2047, 4096] {
        cell.set(len); // the only host write between replays
        let got = replay(&args, &logits, &shortlist_ids).unwrap();
        let want = shortlist_model(&logits, &shortlist_ids, len, 64, 32).unwrap();
        assert_eq!(got, want, "len {len}: same result as the by-value V25 launch");
        for (t, row) in logits.iter().enumerate() {
            let span = t * 64 * 32..(t + 1) * 64 * 32;
            let merged = merge_partials(&got.0[span.clone()], &got.1[span], 32);
            let all: Vec<(f32, i32)> = (0..len as usize).map(|i| (row[i], shortlist_ids[i])).collect();
            assert_eq!(merged, exact_topk(&all, 32), "len {len} token {t}");
        }
    }
}
