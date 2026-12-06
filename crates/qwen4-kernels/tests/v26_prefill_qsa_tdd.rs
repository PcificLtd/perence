//! Wave 2A (Blackwell sm_120a / sm_121a) TDD for `kernels/qwen4_sm120_prefill_v26.cuh`:
//!   - source ABI checks (names, parameter counts, launch bounds, PDL hooks, the native
//!     `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` instruction, no
//!     duplicate symbols against the including translation unit),
//!   - exact CPU models of every kernel checked against independent references: NVFP4
//!     activation quantization, the m16n8k64 fragment / scale mapping, W4A4 grouped MoE vs a
//!     W4A16 F32 reference, QSA indexer prep + pooling + top-512 radix selection, and sparse
//!     causal gated FP8 attention vs dense masked attention.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use half::bf16;
use qwen4_core::{
    INDEXER_BUDGET, INDEXER_COMPRESS_RATIO, INDEXER_HEAD_DIM, INDEXER_KV_HEADS, INDEXER_N_HEADS,
};
use qwen4_kernels::{decode_fp8_e4m3, decode_nvfp4_e2m1, encode_fp8_e4m3, encode_nvfp4_e2m1};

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

    fn below(&mut self, n: usize) -> usize {
        (self.next_u32() as usize) % n
    }
}

fn rand_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    (0..len).map(|_| rng.sym(scale)).collect()
}

fn rand_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    rand_vec(len, seed, scale)
        .into_iter()
        .map(bf16::from_f32)
        .collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn assert_allclose(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        let tol = atol + rtol * e.abs();
        assert!(
            diff <= tol,
            "{label} mismatch at idx {idx}: actual={a}, expected={e}, diff={diff}, tol={tol}"
        );
    }
}

fn assert_bits_eq(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label} bit mismatch at idx {idx}: actual={a}, expected={e}"
        );
    }
}

fn rel_l2(actual: &[f32], expected: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        num += f64::from(a - e).powi(2);
        den += f64::from(e).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

// ============================================================================
// Source ABI checks
// ============================================================================

const CUH: &str = "qwen4_sm120_prefill_v26.cuh";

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

struct KernelSig {
    name: String,
    launch_bounds: String,
    params: usize,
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
    panic!("unbalanced delimiters");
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
            0
        } else {
            params_txt.split(',').count()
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

const EXPECTED_KERNELS: [(&str, usize, &str); 8] = [
    ("nvfp4_quantize_rows_v26_sm120", 7, "128,8"),
    ("moe_plan_tiles_v26_sm120", 2, "256,1"),
    ("moe_nvfp4_w4a4_gate_up_swiglu_tc_v26_sm120", 14, "128,4"),
    ("moe_nvfp4_w4a4_down_tc_v26_sm120", 12, "128,6"),
    ("qsa_indexer_prep_pool_v26_sm120", 11, "128,8"),
    ("qsa_indexer_score_topk_v26_sm120", 9, "256,2"),
    (
        "full_attn_flash_fp8_qsa_sparse_prefill_v26_sm120",
        11,
        "128,4",
    ),
    (
        "full_attn_paged_fp8_qsa_sparse_verify_v26_sm120",
        16,
        "128,4",
    ),
];

const MXF4_MMA: &str = "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3";

#[test]
fn v26_cuh_declares_exactly_the_eight_kernels_with_exact_param_counts() {
    let kernels = parse_kernels(&kernel_source(CUH));
    let names: Vec<&str> = kernels.iter().map(|k| k.name.as_str()).collect();
    let expected: Vec<&str> = EXPECTED_KERNELS.iter().map(|e| e.0).collect();
    assert_eq!(names, expected, "kernel set / order");
    for (sig, &(name, params, lb)) in kernels.iter().zip(EXPECTED_KERNELS.iter()) {
        assert_eq!(sig.params, params, "{name}: parameter count");
        assert_eq!(sig.launch_bounds, lb, "{name}: __launch_bounds__");
    }
}

#[test]
fn v26_every_kernel_opens_with_pdl_wait_and_closes_with_launch_dependents() {
    for sig in parse_kernels(&kernel_source(CUH)) {
        let inner = sig.body[1..sig.body.len() - 1].trim();
        let first_code = inner
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with("__shared__"))
            .expect("kernel statement");
        assert_eq!(
            first_code, "pdl_wait_primary();",
            "{}: first statement after the shared declarations",
            sig.name
        );
        assert!(
            inner.ends_with("pdl_launch_dependents();"),
            "{}: last statement must be pdl_launch_dependents()",
            sig.name
        );
        assert_eq!(
            inner.matches("pdl_wait_primary();").count(),
            1,
            "{}: exactly one PDL wait",
            sig.name
        );
    }
}

#[test]
fn v26_moe_gemms_use_the_native_block_scaled_fp4_mma_behind_the_blackwell_arch_guard() {
    let src = kernel_source(CUH);
    let clean = strip_comments(&src);
    assert_eq!(clean.matches(MXF4_MMA).count(), 1, "one inline-asm site");
    let helper = clean
        .find("void mma_nvfp4_m16n8k64_v26(")
        .expect("mma helper");
    let guard = clean[helper..]
        .find("#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)")
        .expect("arch guard")
        + helper;
    let asm = clean.find(MXF4_MMA).unwrap();
    let elif = clean[guard..].find("#elif defined(__CUDA_ARCH__)").unwrap() + guard;
    assert!(guard < asm && asm < elif, "the PTX sits inside the guard");
    assert!(clean[elif..].find("__trap();").unwrap() < clean[elif..].find("#endif").unwrap());
    assert!(clean.contains("{%10}, {%11, %12}, {%13}, {%14, %15};"));

    for sig in parse_kernels(&src) {
        if sig.name.starts_with("moe_nvfp4_w4a4") {
            assert!(sig.body.contains("mma_nvfp4_m16n8k64_v26("), "{}", sig.name);
            assert!(!sig.body.contains("m16n8k16"), "{}: no W4A16 MMA", sig.name);
            assert!(sig.body.contains("moe_tile_expert_v26(tile_offsets"));
            assert!(sig.body.contains("(tq & 1) << 3"), "row g / g+8 scale lane");
        }
    }
}

#[test]
fn v26_defines_no_symbol_already_in_the_including_translation_unit() {
    let cuh = strip_comments(&kernel_source(CUH));
    let base = [
        kernel_source("qwen4_sm120.cu"),
        kernel_source("qwen4_sm121.cu"),
        kernel_source("qwen4_sm120_prefill.cu"),
        kernel_source("qwen4_sm120_pro6000_dflash2.cuh"),
        kernel_source("qwen4_sm120_pro6000_verify.cuh"),
    ]
    .concat();
    assert!(
        !cuh.contains("#include"),
        "the .cuh is included by qwen4_sm120.cu and includes nothing"
    );

    let mut defined: Vec<String> = parse_kernels(&cuh).into_iter().map(|k| k.name).collect();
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
        assert!(
            name.contains("V26") || name.contains("v26"),
            "{name}: not V26-namespaced"
        );
        assert!(
            !base.contains(name.as_str()),
            "{name}: already defined by the including translation unit"
        );
    }

    for helper in [
        "pdl_wait_primary",
        "pdl_launch_dependents",
        "silu_f",
        "sigmoid_f",
        "warp_reduce_sum_all_sm120",
        "warp_reduce_max_sm120",
        "fp8x2_to_f2",
        "f32_to_fp8_e4m3_sm120",
        "encode_e2m1_reg_sm120",
        "mrope_sincos_d64",
        "v9p_cp_async_ca_16",
        "v9p_cp_async_ca_16_evict_first",
        "v9p_make_evict_first_policy",
        "v9p_cp_async_commit",
        "mma_m16n8k16_f16_acc_v20_sm120",
        "mma_m16n8k16_f16_v17_sm120",
        "lds_u32_v20_sm120",
        "pack_h2_v20_sm120",
        "kv_tile_st_v20_sm120",
        "shfl_xor8_max_v20_sm120",
    ] {
        assert!(
            cuh.contains(&format!("{helper}(")),
            "{helper}: expected to be reused"
        );
        assert!(
            base.contains(&format!(" {helper}(")),
            "{helper}: not defined in the including translation unit"
        );
    }
    for define in [
        "V20_KV_STRIDE",
        "V20_P_STRIDE",
        "V25_MAX_SLOTS",
        "V25_MAX_K",
    ] {
        assert!(cuh.contains(define));
        assert!(base.contains(&format!("#define {define}")));
    }
}

#[test]
fn v26_kernels_keep_only_compile_time_indexed_register_arrays() {
    // Zero-stack rule: per-thread arrays are only fixed-size register tiles indexed by fully
    // unrolled loops (dynamic indexing would force them into local memory).
    let allowed = [
        "v[16]",
        "af[2][4]",
        "sfa[2]",
        "acc_g[2][2][4]",
        "acc_u[2][2][4]",
        "acc[2][2][4]",
        "qf[4][4]",
        "o_acc[8][4]",
        "sc[2][4]",
    ];
    let clean = strip_comments(&kernel_source(CUH));
    for line in clean.lines() {
        let t = line.trim_start();
        if t.starts_with("__shared__") || t.starts_with("#") || !t.ends_with(';') {
            continue;
        }
        for ty in [
            "float ",
            "int ",
            "int32_t ",
            "uint32_t ",
            "unsigned ",
            "uint8_t ",
        ] {
            let Some(rest) = t.strip_prefix(ty) else {
                continue;
            };
            for decl in rest.trim_end_matches(';').split(',') {
                let decl = decl.trim();
                if decl.contains('[') && !decl.contains('=') && !decl.contains('(') {
                    assert!(allowed.contains(&decl), "local array `{decl}`");
                }
            }
        }
    }
    for sig in parse_kernels(&kernel_source(CUH)) {
        if sig.name.starts_with("moe_nvfp4_w4a4") || sig.name.starts_with("nvfp4_quantize") {
            assert!(sig.body.contains("#pragma unroll 1"), "{}", sig.name);
        }
    }
}

#[test]
fn v26_static_smem_fits_three_moe_ctas_per_sm() {
    // gate_up (80B padded budget check) + down (64B XOR-swizzled + 1-shot s_sw_all[64][32] = 15,104 B -> 6 CTAs/SM).
    let gate_up = 2 * 32 * 80 + 2 * (2 * 64 * 80) + 2 * 32 * 8 + 2 * (2 * 64 * 8) + 3 * 32 * 4;
    let down = 2 * 32 * 64 + 2 * 64 * 64 + 2 * 32 * 8 + 64 * 32 + 2 * 32 * 4;
    assert_eq!(gate_up, 28_544);
    assert_eq!(down, 15_104);
    assert!(3 * gate_up <= 99 * 1024, "3 gate_up CTAs per 99 KiB SM");
    assert!(6 * down <= 99 * 1024, "6 down CTAs per 99 KiB SM");
    let src = kernel_source(CUH);
    assert!(src.contains("Static SMEM: 28,544 B"));
    assert!(src.contains("Static SMEM: 15,104 B"));
    assert!(src.contains("#define V26_SMEM_ROW 80"));
}

// ============================================================================
// V26-1: NVFP4 activation quantization
// ============================================================================

const INV_GS: f32 = 1.0 / 2688.0;
const INV_6: f32 = 1.0 / 6.0;

struct Nvfp4Rows {
    packed: Vec<u8>,
    scales: Vec<u8>,
    gs: Vec<f32>,
    k: usize,
}

impl Nvfp4Rows {
    fn value(&self, row: usize, i: usize) -> f32 {
        let byte = self.packed[row * self.k / 2 + i / 2];
        let nib = if i.is_multiple_of(2) {
            byte & 0xF
        } else {
            byte >> 4
        };
        decode_nvfp4_e2m1(nib)
            * decode_fp8_e4m3(self.scales[row * self.k / 16 + i / 16])
            * self.gs[row]
    }

    fn row_values(&self, row: usize) -> Vec<f32> {
        (0..self.k).map(|i| self.value(row, i)).collect()
    }
}

/// Exact model of one warp of `nvfp4_quantize_rows_v26_sm120` (returns row_gs).
fn quantize_row_v26(x: &[f32], packed: &mut [u8], scales: &mut [u8]) -> f32 {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let g = amax * INV_GS;
    let inv_g = if g > 0.0 { 1.0 / g } else { 0.0 };
    for (blk, chunk) in x.chunks_exact(16).enumerate() {
        let bmax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let sc = encode_fp8_e4m3((bmax * INV_6) * inv_g);
        let eff = decode_fp8_e4m3(sc) * g;
        let inv_eff = if eff > 1e-30 { 1.0 / eff } else { 0.0 };
        for (j, pair) in chunk.chunks_exact(2).enumerate() {
            let lo = encode_nvfp4_e2m1(pair[0] * inv_eff) & 0xF;
            let hi = encode_nvfp4_e2m1(pair[1] * inv_eff) & 0xF;
            packed[blk * 8 + j] = lo | (hi << 4);
        }
        scales[blk] = sc;
    }
    g
}

fn quantize_rows_v26(x: &[f32], k: usize) -> Nvfp4Rows {
    let rows = x.len() / k;
    let mut out = Nvfp4Rows {
        packed: vec![0; rows * k / 2],
        scales: vec![0; rows * k / 16],
        gs: vec![0.0; rows],
        k,
    };
    for r in 0..rows {
        out.gs[r] = quantize_row_v26(
            &x[r * k..(r + 1) * k],
            &mut out.packed[r * k / 2..(r + 1) * k / 2],
            &mut out.scales[r * k / 16..(r + 1) * k / 16],
        );
    }
    out
}

#[test]
fn v26_nvfp4_quantize_packs_even_element_low_nibble_and_odd_element_high_nibble() {
    let mut x = vec![0.0f32; 32];
    x[0] = 6.0;
    x[1] = -0.5;
    x[2] = 1.5;
    x[3] = 3.0;
    let q = quantize_rows_v26(&x, 32);
    assert_eq!(q.gs[0].to_bits(), (6.0f32 * INV_GS).to_bits());
    assert_eq!(q.scales[0], 0x7E, "row-amax block scale saturates at 448");
    assert_eq!(
        q.packed[0], 0x97,
        "elem 0 = +6 (0x7) low, elem 1 = -0.5 (0x9) high"
    );
    assert_eq!(
        q.packed[1], 0x53,
        "elem 2 = 1.5 (0x3) low, elem 3 = 3.0 (0x5) high"
    );
    assert_eq!(q.scales[1], 0, "all-zero block");
    assert!(q.packed[8..16].iter().all(|&b| b == 0));
    for (i, &v) in x.iter().take(4).enumerate() {
        assert!(
            (q.value(0, i) - v).abs() <= 1e-6 * v.abs().max(1.0),
            "elem {i}"
        );
    }
}

#[test]
fn v26_nvfp4_quantize_round_trip_error_is_bounded_for_k2048_and_k512() {
    for (k, seed) in [(2048usize, 11u64), (512, 12)] {
        let rows = 8;
        let mut x = rand_vec(rows * k, seed, 3.0);
        for r in 0..rows {
            let span = 0.01 * 10f32.powi(r as i32 % 4);
            for v in &mut x[r * k..(r + 1) * k] {
                *v *= span;
            }
            x[r * k + (r * 37) % k] = 40.0 * span;
        }
        let q = quantize_rows_v26(&x, k);
        for r in 0..rows {
            let row = &x[r * k..(r + 1) * k];
            let amax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert_eq!(q.gs[r].to_bits(), (amax * INV_GS).to_bits(), "row {r} gs");
            let amax_blk = (r * 37) % k / 16;
            assert_eq!(q.scales[r * k / 16 + amax_blk], 0x7E, "row {r} amax block");
            let deq = q.row_values(r);
            for (i, (&a, &e)) in deq.iter().zip(row.iter()).enumerate() {
                let eff = decode_fp8_e4m3(q.scales[r * k / 16 + i / 16]) * q.gs[r];
                assert!(
                    (a - e).abs() <= eff * 1.0 + 1e-7,
                    "k={k} row {r} elem {i}: {a} vs {e} (step {eff})"
                );
            }
            assert!(rel_l2(&deq, row) < 0.12, "k={k} row {r} rms error");
        }
    }
}

#[test]
fn v26_nvfp4_quantize_handles_zero_rows_and_bf16_inputs() {
    let q = quantize_rows_v26(&[0.0f32; 512], 512);
    assert_eq!(q.gs[0], 0.0);
    assert!(q.scales.iter().all(|&s| s == 0));
    assert!(q.packed.iter().all(|&b| b == 0));

    // BF16 path = the FP32 path on the bf16-rounded values (exact widening in load16_v26).
    let xb = rand_bf16(2048, 21, 2.0);
    let widened: Vec<f32> = xb
        .iter()
        .map(|v| f32::from_bits(u32::from(v.to_bits()) << 16))
        .collect();
    let via_f32: Vec<f32> = xb.iter().map(|v| v.to_f32()).collect();
    assert_bits_eq(&widened, &via_f32, "bf16 widening");
    let q = quantize_rows_v26(&widened, 2048);
    assert!(rel_l2(&q.row_values(0), &via_f32) < 0.12);
}

/// Per-row amax: a 60,000 outlier in row 0 must not leak into row 1's global scale.
#[test]
fn v26_w4a4_row_amax_quant_handles_outlier_row() {
    let k = 2048;
    let mut x = vec![0.0f32; 2 * k];
    for (i, v) in rand_vec(2 * k, 31, 0.005).into_iter().enumerate() {
        x[i] = 1.0 + v;
    }
    x[123] = 60_000.0;
    let q = quantize_rows_v26(&x, k);

    // Row 0: the outlier saturates its block scale; nothing turns into NaN / Inf.
    let row0 = q.row_values(0);
    assert!(row0.iter().all(|v| v.is_finite()), "row 0 NaN / Inf");
    assert_eq!(q.scales[123 / 16], 0x7E, "outlier block scale saturates at 448");
    assert!((row0[123] - 60_000.0).abs() <= 60_000.0 / 6.0, "outlier kept: {}", row0[123]);

    // Row 1: its scale comes from its own amax, identical to quantizing it alone.
    let alone = quantize_rows_v26(&x[k..], k);
    assert_eq!(q.gs[1].to_bits(), alone.gs[0].to_bits(), "row 1 gs");
    assert_eq!(&q.scales[k / 16..], &alone.scales[..], "row 1 block scales");
    assert_eq!(&q.packed[k / 2..], &alone.packed[..], "row 1 nibbles");
    let row1 = q.row_values(1);
    assert!(row1.iter().all(|v| v.is_finite()));
    let e = rel_l2(&row1, &x[k..]);
    assert!(e < 2e-2, "row 1 rel_l2 {e:.3e}");
}

// ============================================================================
// m16n8k64 fragment / scale mapping (PTX semantics vs the kernel's SMEM indexing)
// ============================================================================

fn nib(word: u32, i: usize) -> u8 {
    ((word >> (4 * i)) & 0xF) as u8
}

fn scale_byte(word: u32, kb: usize) -> f32 {
    decode_fp8_e4m3(((word >> (8 * kb)) & 0xFF) as u8)
}

/// PTX ISA semantics of `mma...kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` with
/// byte-id = thread-id = 0, computed from the per-lane registers alone.
fn ptx_mma_m16n8k64(
    a: &[[u32; 4]; 32],
    b: &[[u32; 2]; 32],
    sfa: &[u32; 32],
    sfb: &[u32; 32],
) -> [[f32; 4]; 32] {
    let mut d = [[0.0f32; 4]; 32];
    for row in 0..16 {
        for col in 0..8 {
            let mut acc = 0.0f64;
            for k in 0..64 {
                let a_lane = (row % 8) * 4 + (k % 32) / 8;
                let a_reg = row / 8 + 2 * (k / 32);
                let b_lane = col * 4 + (k % 32) / 8;
                let b_reg = k / 32;
                let av = decode_nvfp4_e2m1(nib(a[a_lane][a_reg], k % 8));
                let bv = decode_nvfp4_e2m1(nib(b[b_lane][b_reg], k % 8));
                let sa = scale_byte(sfa[(row % 8) * 4 + row / 8], k / 16);
                let sb = scale_byte(sfb[col * 4], k / 16);
                acc += f64::from(av) * f64::from(bv) * f64::from(sa) * f64::from(sb);
            }
            d[(row % 8) * 4 + col / 2][(row / 8) * 2 + col % 2] = acc as f32;
        }
    }
    d
}

fn rd32(tile: &[u8], stride: usize, row: usize, byte: usize) -> u32 {
    let o = row * stride + byte;
    u32::from_le_bytes([tile[o], tile[o + 1], tile[o + 2], tile[o + 3]])
}

struct SmemStage {
    a: Vec<u8>,
    sa: Vec<u8>,
    w: Vec<u8>,
    sw: Vec<u8>,
}

/// Per-lane registers of one m16n8k64 MMA: A, B, A scales, B scales.
type MmaFragments = ([[u32; 4]; 32], [[u32; 2]; 32], [u32; 32], [u32; 32]);

/// The fragment loads of `moe_nvfp4_w4a4_*_v26_sm120` for (warp, kk, mt, nt).
fn kernel_fragments(s: &SmemStage, warp: usize, kk: usize, mt: usize, nt: usize) -> MmaFragments {
    let mut a = [[0u32; 4]; 32];
    let mut b = [[0u32; 2]; 32];
    let mut sfa = [0u32; 32];
    let mut sfb = [0u32; 32];
    for lane in 0..32 {
        let g = lane >> 2;
        let tq = lane & 3;
        let bo = (kk << 5) + (tq << 2);
        let r = mt * 16 + g;
        a[lane] = [
            rd32(&s.a, 80, r, bo),
            rd32(&s.a, 80, r + 8, bo),
            rd32(&s.a, 80, r, bo + 16),
            rd32(&s.a, 80, r + 8, bo + 16),
        ];
        sfa[lane] = rd32(&s.sa, 8, r + ((tq & 1) << 3), kk << 2);
        let n = warp * 16 + nt * 8 + g;
        b[lane] = [rd32(&s.w, 80, n, bo), rd32(&s.w, 80, n, bo + 16)];
        sfb[lane] = rd32(&s.sw, 8, n, kk << 2);
    }
    (a, b, sfa, sfb)
}

#[test]
fn v26_mma_fragments_and_epilogue_mapping_compute_the_block_scaled_tile_product() {
    let mut rng = Lcg::new(31);
    let mut fill = |n: usize, lo: u32, span: u32| -> Vec<u8> {
        (0..n).map(|_| (lo + rng.next_u32() % span) as u8).collect()
    };
    let s = SmemStage {
        a: fill(32 * 80, 0, 256),
        sa: fill(32 * 8, 0x28, 0x18),
        w: fill(64 * 80, 0, 256),
        sw: fill(64 * 8, 0x28, 0x18),
    };
    // Dense reference straight from the [rows, K/2] / [rows, K/16] tile layout.
    let elem = |tile: &[u8], row: usize, k: usize| -> f32 {
        let byte = tile[row * 80 + k / 2];
        decode_nvfp4_e2m1(if k.is_multiple_of(2) {
            byte & 0xF
        } else {
            byte >> 4
        })
    };
    for kk in 0..2 {
        for warp in 0..4 {
            for mt in 0..2 {
                for nt in 0..2 {
                    let (a, b, sfa, sfb) = kernel_fragments(&s, warp, kk, mt, nt);
                    let d = ptx_mma_m16n8k64(&a, &b, &sfa, &sfb);
                    for (lane, regs) in d.iter().enumerate() {
                        let g = lane >> 2;
                        let tq = lane & 3;
                        for (i, &got) in regs.iter().enumerate() {
                            // Kernel epilogue: acc[i] -> row mt*16 + g + 8*(i/2), col 2*tq + i%2.
                            let row = mt * 16 + g + 8 * (i / 2);
                            let col = warp * 16 + nt * 8 + tq * 2 + i % 2;
                            let mut want = 0.0f64;
                            for k in kk * 64..kk * 64 + 64 {
                                let sa = decode_fp8_e4m3(s.sa[row * 8 + k / 16]);
                                let sb = decode_fp8_e4m3(s.sw[col * 8 + k / 16]);
                                want += f64::from(elem(&s.a, row, k))
                                    * f64::from(elem(&s.w, col, k))
                                    * f64::from(sa)
                                    * f64::from(sb);
                            }
                            assert!(
                                (f64::from(got) - want).abs() <= 1e-4 * want.abs().max(1.0),
                                "kk{kk} w{warp} mt{mt} nt{nt} lane{lane} i{i}: {got} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn v26_smem_row_padding_makes_fragment_loads_bank_conflict_free() {
    // 32-bit loads of byte offset 80 * row + 4 * tq (rows g = 0..7, tq = 0..3) hit 32 banks.
    for kk in 0..2 {
        for half in [0usize, 16] {
            let banks: HashSet<usize> = (0..32)
                .map(|lane| {
                    let byte = 80 * (lane >> 2) + (kk << 5) + half + ((lane & 3) << 2);
                    (byte / 4) % 32
                })
                .collect();
            assert_eq!(banks.len(), 32, "kk {kk} half {half}");
        }
    }
    // The unpadded 64 B stride would conflict 2-way.
    let banks: HashSet<usize> = (0..32)
        .map(|lane| (64 * (lane >> 2) + ((lane & 3) << 2)) / 4 % 32)
        .collect();
    assert!(banks.len() < 32);
}

// ============================================================================
// V26-2 .. V26-4: W4A4 grouped MoE
// ============================================================================

const HID: usize = 2048;
const MOE_I: usize = 512;
const TOPK: usize = 8;
const BM: usize = 32;

struct Grouping {
    counts: Vec<i32>,
    offsets: Vec<i32>,
    sorted: Vec<i32>,
}

/// `moe_group_experts_sm120` with a stable (ascending tok*8+slot) order inside each expert.
fn group_experts(topk_ids: &[i32]) -> Grouping {
    let mut counts = vec![0i32; 256];
    for &e in topk_ids {
        counts[e as usize] += 1;
    }
    let mut offsets = vec![0i32; 257];
    for e in 0..256 {
        offsets[e + 1] = offsets[e] + counts[e];
    }
    let mut cur: Vec<i32> = offsets[..256].to_vec();
    let mut sorted = vec![0i32; topk_ids.len()];
    for (i, &e) in topk_ids.iter().enumerate() {
        sorted[cur[e as usize] as usize] = i as i32;
        cur[e as usize] += 1;
    }
    Grouping {
        counts,
        offsets,
        sorted,
    }
}

/// `moe_plan_tiles_v26_sm120`.
fn plan_tiles(counts: &[i32]) -> Vec<i32> {
    let mut off = vec![0i32; 257];
    for e in 0..256 {
        off[e + 1] = off[e] + (counts[e] + BM as i32 - 1) / BM as i32;
    }
    off
}

/// `moe_tile_expert_v26`: upper_bound over the 257 offsets.
fn tile_expert(tile_offsets: &[i32], t: i32) -> usize {
    let (mut lo, mut hi) = (0usize, 257usize);
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if tile_offsets[mid] <= t {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo - 1
}

/// (expert, sorted index range) of every launched M tile, in blockIdx.y order.
fn tile_rows(g: &Grouping, tile_offsets: &[i32]) -> Vec<(usize, usize, usize)> {
    (0..tile_offsets[256])
        .map(|t| {
            let e = tile_expert(tile_offsets, t);
            let m0 = ((t - tile_offsets[e]) as usize) * BM;
            let tile_m = (g.counts[e] as usize - m0).min(BM);
            let start = g.offsets[e] as usize + m0;
            (e, start, start + tile_m)
        })
        .collect()
}

#[test]
fn v26_tile_plan_covers_every_routed_row_exactly_once_without_host_sync() {
    let b = 333usize;
    let mut rng = Lcg::new(41);
    let mut ids = Vec::with_capacity(b * TOPK);
    for _ in 0..b {
        let mut chosen = Vec::new();
        while chosen.len() < TOPK {
            // Skewed routing: experts 0..3 are hot, so several get multiple 32-row tiles.
            let e = if rng.below(3) == 0 {
                rng.below(256)
            } else {
                rng.below(12)
            } as i32;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        ids.extend(chosen);
    }
    let g = group_experts(&ids);
    let off = plan_tiles(&g.counts);
    let expected_tiles: i32 = g.counts.iter().map(|&c| (c + 31) / 32).sum();
    assert_eq!(off[256], expected_tiles);
    assert!(
        g.counts.iter().any(|&c| c > 64),
        "multi-tile experts exercised"
    );
    let grid_y = (b * TOPK / BM + 256) as i32;
    assert!(off[256] <= grid_y, "launch upper bound covers all tiles");

    let mut seen = vec![0u32; b * TOPK];
    for (e, s, end) in tile_rows(&g, &off) {
        assert!(g.counts[e] > 0, "tile owner has rows");
        assert!(end > s && end - s <= BM);
        for idx in s..end {
            let ts = g.sorted[idx] as usize;
            assert_eq!(ids[ts] as usize, e, "row routed to the tile's expert");
            seen[ts] += 1;
        }
    }
    assert!(
        seen.iter().all(|&c| c == 1),
        "every (tok, slot) exactly once"
    );
}

struct ExpertW {
    gate_p: Vec<u8>,
    gate_s: Vec<u8>,
    gate_ts: f32,
    up_p: Vec<u8>,
    up_s: Vec<u8>,
    up_ts: f32,
    down_p: Vec<u8>,
    down_s: Vec<u8>,
    down_ts: f32,
}

fn rand_expert(seed: u64) -> ExpertW {
    let mut rng = Lcg::new(seed);
    let mut bytes = |n: usize, lo: u32, span: u32| -> Vec<u8> {
        (0..n).map(|_| (lo + rng.next_u32() % span) as u8).collect()
    };
    ExpertW {
        gate_p: bytes(MOE_I * HID / 2, 0, 256),
        gate_s: bytes(MOE_I * HID / 16, 0x28, 0x18),
        gate_ts: 0.02,
        up_p: bytes(MOE_I * HID / 2, 0, 256),
        up_s: bytes(MOE_I * HID / 16, 0x28, 0x18),
        up_ts: 0.015,
        down_p: bytes(HID * MOE_I / 2, 0, 256),
        down_s: bytes(HID * MOE_I / 16, 0x28, 0x18),
        down_ts: 0.03,
    }
}

/// NVFP4 x NVFP4 block-scaled dot (what the MMA computes before the tensor-scale epilogue).
fn nvfp4_dot(a_p: &[u8], a_s: &[u8], b_p: &[u8], b_s: &[u8]) -> f32 {
    let mut acc = 0.0f32;
    for (kb, (&sa, &sb)) in a_s.iter().zip(b_s.iter()).enumerate() {
        let mut blk = 0.0f32;
        for (&x, &w) in a_p[kb * 8..kb * 8 + 8]
            .iter()
            .zip(b_p[kb * 8..kb * 8 + 8].iter())
        {
            blk += decode_nvfp4_e2m1(x & 0xF) * decode_nvfp4_e2m1(w & 0xF)
                + decode_nvfp4_e2m1(x >> 4) * decode_nvfp4_e2m1(w >> 4);
        }
        acc += blk * decode_fp8_e4m3(sa) * decode_fp8_e4m3(sb);
    }
    acc
}

/// Dequantized NVFP4 weight row `n` (K wide) times an F32 vector.
fn w_row_dot(p: &[u8], s: &[u8], ts: f32, n: usize, k: usize, x: &[f32]) -> f64 {
    let row_p = &p[n * k / 2..(n + 1) * k / 2];
    let row_s = &s[n * k / 16..(n + 1) * k / 16];
    let mut acc = 0.0f64;
    for (i, &xv) in x.iter().enumerate() {
        let byte = row_p[i / 2];
        let nb = if i.is_multiple_of(2) {
            byte & 0xF
        } else {
            byte >> 4
        };
        acc += f64::from(decode_nvfp4_e2m1(nb))
            * f64::from(decode_fp8_e4m3(row_s[i / 16]))
            * f64::from(xv);
    }
    acc * f64::from(ts)
}

struct MoeCase {
    b: usize,
    x: Vec<f32>,
    ids: Vec<i32>,
    topk_w: Vec<f32>,
    experts: BTreeMap<usize, ExpertW>,
}

fn moe_case() -> MoeCase {
    let b = 4usize;
    let pool = [3usize, 17, 64, 100, 128, 200, 254, 255, 9, 77];
    let experts: BTreeMap<usize, ExpertW> = pool
        .iter()
        .map(|&e| (e, rand_expert(1000 + e as u64)))
        .collect();
    let mut ids = Vec::new();
    let mut topk_w = Vec::new();
    let mut rng = Lcg::new(51);
    for t in 0..b {
        let mut ws: Vec<f32> = (0..TOPK).map(|_| 0.2 + rng.sym(0.1).abs()).collect();
        let sum: f32 = ws.iter().sum();
        ws.iter_mut().for_each(|w| *w /= sum);
        for s in 0..TOPK {
            ids.push(pool[(t * 3 + s) % pool.len()] as i32);
        }
        topk_w.extend(ws);
    }
    MoeCase {
        b,
        x: rand_vec(b * HID, 52, 1.0),
        ids,
        topk_w,
        experts,
    }
}

/// `moe_nvfp4_w4a4_gate_up_swiglu_tc_v26_sm120` over every launched tile.
fn gate_up_w4a4_model(c: &MoeCase, g: &Grouping, off: &[i32], act: &Nvfp4Rows) -> Vec<f32> {
    let mut mid = vec![f32::NAN; c.b * TOPK * MOE_I];
    for (e, s, end) in tile_rows(g, off) {
        let w = &c.experts[&e];
        for &ts in &g.sorted[s..end] {
            let ts = ts as usize;
            let tok = ts >> 3;
            let a_p = &act.packed[tok * HID / 2..(tok + 1) * HID / 2];
            let a_s = &act.scales[tok * HID / 16..(tok + 1) * HID / 16];
            let gg = act.gs[tok] * w.gate_ts;
            let gu = act.gs[tok] * w.up_ts;
            for n in 0..MOE_I {
                let ga = nvfp4_dot(
                    a_p,
                    a_s,
                    &w.gate_p[n * HID / 2..(n + 1) * HID / 2],
                    &w.gate_s[n * HID / 16..(n + 1) * HID / 16],
                );
                let ua = nvfp4_dot(
                    a_p,
                    a_s,
                    &w.up_p[n * HID / 2..(n + 1) * HID / 2],
                    &w.up_s[n * HID / 16..(n + 1) * HID / 16],
                );
                mid[ts * MOE_I + n] = bf16::from_f32(silu(ga * gg) * (ua * gu)).to_f32();
            }
        }
    }
    mid
}

/// `moe_nvfp4_w4a4_down_tc_v26_sm120` over every launched tile.
fn down_w4a4_model(c: &MoeCase, g: &Grouping, off: &[i32], midq: &Nvfp4Rows) -> Vec<f32> {
    let mut slot_out = vec![f32::NAN; c.b * TOPK * HID];
    for (e, s, end) in tile_rows(g, off) {
        let w = &c.experts[&e];
        for &ts in &g.sorted[s..end] {
            let ts = ts as usize;
            let a_p = &midq.packed[ts * MOE_I / 2..(ts + 1) * MOE_I / 2];
            let a_s = &midq.scales[ts * MOE_I / 16..(ts + 1) * MOE_I / 16];
            let rw = c.topk_w[ts] * midq.gs[ts] * w.down_ts;
            for n in 0..HID {
                let acc = nvfp4_dot(
                    a_p,
                    a_s,
                    &w.down_p[n * MOE_I / 2..(n + 1) * MOE_I / 2],
                    &w.down_s[n * MOE_I / 16..(n + 1) * MOE_I / 16],
                );
                slot_out[ts * HID + n] = bf16::from_f32(acc * rw).to_f32();
            }
        }
    }
    slot_out
}

/// `moe_reduce_8slots_shared_sm120` without the shared expert.
fn reduce_8slots(slot_out: &[f32], b: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; b * HID];
    for t in 0..b {
        for col in 0..HID {
            let mut sum = 0.0f32;
            for s in 0..TOPK {
                sum += slot_out[(t * TOPK + s) * HID + col];
            }
            out[t * HID + col] = sum;
        }
    }
    out
}

struct MoeRun {
    act: Nvfp4Rows,
    mid: Vec<f32>,
    midq: Nvfp4Rows,
    slot_out: Vec<f32>,
    out: Vec<f32>,
}

fn run_w4a4_pipeline(c: &MoeCase) -> MoeRun {
    let g = group_experts(&c.ids);
    let off = plan_tiles(&g.counts);
    let act = quantize_rows_v26(&c.x, HID);
    let mid = gate_up_w4a4_model(c, &g, &off, &act);
    assert!(
        mid.iter().all(|v| v.is_finite()),
        "every (tok, slot) mid row written"
    );
    // nvfp4_quantize_rows_v26_sm120(src_bf16 = mid_out_bf, K = 512, num_rows = B * 8).
    let midq = quantize_rows_v26(&mid, MOE_I);
    let slot_out = down_w4a4_model(c, &g, &off, &midq);
    assert!(
        slot_out.iter().all(|v| v.is_finite()),
        "every slot row written"
    );
    let out = reduce_8slots(&slot_out, c.b);
    MoeRun {
        act,
        mid,
        midq,
        slot_out,
        out,
    }
}

#[test]
fn v26_w4a4_gate_up_and_down_match_dequantized_operand_references_exactly() {
    let c = moe_case();
    let run = run_w4a4_pipeline(&c);
    // gate_up vs F64 dot of the dequantized NVFP4 activation row and weights.
    for ts in 0..c.b * TOPK {
        let tok = ts >> 3;
        let w = &c.experts[&(c.ids[ts] as usize)];
        let xa = run.act.row_values(tok);
        for n in (0..MOE_I).step_by(7) {
            let gr = w_row_dot(&w.gate_p, &w.gate_s, w.gate_ts, n, HID, &xa) as f32;
            let ur = w_row_dot(&w.up_p, &w.up_s, w.up_ts, n, HID, &xa) as f32;
            let want = silu(gr) * ur;
            let got = run.mid[ts * MOE_I + n];
            assert!(
                (got - want).abs() <= 1e-3 + 8e-3 * want.abs(),
                "mid[{ts}][{n}]: {got} vs {want}"
            );
        }
    }
    // down vs F64 dot of the dequantized NVFP4 mid row.
    for ts in 0..c.b * TOPK {
        let w = &c.experts[&(c.ids[ts] as usize)];
        let ma = run.midq.row_values(ts);
        for n in (0..HID).step_by(13) {
            let want = (w_row_dot(&w.down_p, &w.down_s, w.down_ts, n, MOE_I, &ma)
                * f64::from(c.topk_w[ts])) as f32;
            let got = run.slot_out[ts * HID + n];
            assert!(
                (got - want).abs() <= 1e-4 + 8e-3 * want.abs(),
                "slot_out[{ts}][{n}]: {got} vs {want}"
            );
        }
    }
}

#[test]
fn v26_w4a4_grouped_moe_tracks_the_w4a16_f32_reference() {
    let c = moe_case();
    let run = run_w4a4_pipeline(&c);
    let mut reference = vec![0.0f32; c.b * HID];
    for t in 0..c.b {
        let x = &c.x[t * HID..(t + 1) * HID];
        for s in 0..TOPK {
            let ts = t * TOPK + s;
            let w = &c.experts[&(c.ids[ts] as usize)];
            let mid: Vec<f32> = (0..MOE_I)
                .map(|n| {
                    let gr = w_row_dot(&w.gate_p, &w.gate_s, w.gate_ts, n, HID, x) as f32;
                    let ur = w_row_dot(&w.up_p, &w.up_s, w.up_ts, n, HID, x) as f32;
                    silu(gr) * ur
                })
                .collect();
            for n in 0..HID {
                reference[t * HID + n] +=
                    (w_row_dot(&w.down_p, &w.down_s, w.down_ts, n, MOE_I, &mid)
                        * f64::from(c.topk_w[ts])) as f32;
            }
        }
    }
    // Error budget from the two activation quantizations alone: gate and up each inherit the
    // input row's NVFP4 error, the down input adds the mid rows' NVFP4 error.
    for t in 0..c.b {
        let e_act = rel_l2(&run.act.row_values(t), &c.x[t * HID..(t + 1) * HID]);
        let mid_rows = &run.mid[t * TOPK * MOE_I..(t + 1) * TOPK * MOE_I];
        let mid_deq: Vec<f32> = (t * TOPK..(t + 1) * TOPK)
            .flat_map(|ts| run.midq.row_values(ts))
            .collect();
        let e_mid = rel_l2(&mid_deq, mid_rows);
        let budget = (2.0 * e_act * e_act + e_mid * e_mid).sqrt();
        let e = rel_l2(
            &run.out[t * HID..(t + 1) * HID],
            &reference[t * HID..(t + 1) * HID],
        );
        assert!(
            e <= 1.5 * budget,
            "token {t}: W4A4 vs W4A16 error {e} exceeds 1.5x quantization budget {budget}"
        );
        assert!(
            e > 0.25 * budget,
            "token {t}: activations really are 4-bit ({e} vs {budget})"
        );
    }
}

// ============================================================================
// V26-5: QSA indexer prep (norm + partial RoPE) and 4-token key pooling
// ============================================================================

const IDX_D: usize = 128;
const IDX_QK: usize = 640;
const ROT: usize = 32;
const R: usize = 4;
const SEL: usize = 512;
const DENSE_LEN: usize = 2048;
const EPS: f32 = 1e-6;

fn inv_freq_idx(pair: usize) -> f64 {
    // kMropeInvFreq64[2 * pair] = theta^(-2 * (2 * pair) / 64), theta = 1e7.
    10_000_000.0f64.powf(-((2 * (2 * pair)) as f64) / 64.0)
}

fn sincos_pos(pos: i32, pair: usize) -> (f32, f32) {
    let angle = f64::from(pos) * inv_freq_idx(pair);
    let two_pi = std::f64::consts::TAU;
    let reduced = (angle - (angle / two_pi).floor() * two_pi) as f32;
    reduced.sin_cos()
}

/// `idx_head_norm_rope_v26` on one 128-wide head.
fn idx_head_norm_rope(src: &[f32], w: &[bf16], pos: i32) -> Vec<f32> {
    let ss: f32 = src.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss * (1.0 / 128.0) + EPS).sqrt();
    let mut y: Vec<f32> = src
        .iter()
        .zip(w.iter())
        .map(|(&x, &wv)| x * inv * (1.0 + wv.to_f32()))
        .collect();
    for i in 0..ROT / 2 {
        let (s, c) = sincos_pos(pos, i);
        let (a, b) = (y[i], y[i + ROT / 2]);
        y[i] = a * c - b * s;
        y[i + ROT / 2] = a * s + b * c;
    }
    y
}

#[test]
fn v26_indexer_constants_match_the_qwen4_config() {
    assert_eq!(INDEXER_N_HEADS, 4);
    assert_eq!(INDEXER_KV_HEADS, 1);
    assert_eq!(INDEXER_HEAD_DIM, IDX_D);
    assert_eq!(INDEXER_COMPRESS_RATIO, R);
    assert_eq!(INDEXER_BUDGET, DENSE_LEN);
    assert_eq!(
        IDX_QK,
        (INDEXER_N_HEADS + INDEXER_KV_HEADS) * INDEXER_HEAD_DIM
    );
    assert_eq!(ROT, INDEXER_HEAD_DIM / 4, "partial_rotary_factor = 0.25");
    assert_eq!(SEL * R, INDEXER_BUDGET, "512 blocks x 4 tokens");
    let src = kernel_source(CUH);
    assert!(src.contains("#define V26_QSA_SEL 512"));
    assert!(src.contains("#define V26_QSA_DENSE_LEN 2048"));
    assert!(src.contains("mrope_sincos_d64(pos, (lane & 15) << 1, c, s)"));
    assert!(src.contains("__shfl_xor_sync(0xffffffffu, x0, 16)"));
}

#[test]
fn v26_indexer_partial_rope_rotates_only_the_first_32_dims_by_theta_1e7_frequencies() {
    let src = rand_vec(IDX_D, 61, 2.0);
    let w = rand_bf16(IDX_D, 62, 0.2);
    let plain = idx_head_norm_rope(&src, &w, 0);
    for pos in [1i32, 17, 4095, 131_071] {
        let y = idx_head_norm_rope(&src, &w, pos);
        assert_bits_eq(&y[ROT..], &plain[ROT..], "dims 32..128 unrotated");
        for i in 0..ROT / 2 {
            // Independent complex-number form: (a + ib) * e^{i pos theta^(-i/16)}.
            let theta = f64::from(pos) * 10_000_000.0f64.powf(-(i as f64) / 16.0);
            let (a, b) = (f64::from(plain[i]), f64::from(plain[i + 16]));
            let re = a * theta.cos() - b * theta.sin();
            let im = a * theta.sin() + b * theta.cos();
            assert!((f64::from(y[i]) - re).abs() < 2e-4, "pos {pos} pair {i} re");
            assert!(
                (f64::from(y[i + 16]) - im).abs() < 2e-4,
                "pos {pos} pair {i} im"
            );
        }
    }
}

struct IdxCaches {
    raw_k: Vec<f32>,
    pooled: Vec<f32>,
    max_tokens: usize,
}

struct IdxWeights {
    qn: Vec<bf16>,
    kn: Vec<bf16>,
}

struct PrepBatch<'a> {
    qk: &'a [f32],
    positions: &'a [i32],
    row_slot: &'a [i32],
}

/// One launch of `qsa_indexer_prep_pool_v26_sm120`, CTAs executed in `order`. Reads of earlier
/// keys go to a launch-start snapshot of raw_k_buf (concurrent CTAs cannot see each other's
/// writes), and every such read is asserted to target a position this launch does not write.
fn prep_pool_launch(
    w: &IdxWeights,
    batch: &PrepBatch<'_>,
    caches: &mut IdxCaches,
    order: &[usize],
) -> Vec<f32> {
    let bsz = batch.positions.len();
    let snapshot = caches.raw_k.clone();
    let written: HashSet<(i32, i32)> = (0..bsz)
        .map(|b| (batch.row_slot[b], batch.positions[b]))
        .collect();
    let max_blocks = caches.max_tokens / R;
    let mut q_out = vec![0.0f32; bsz * 4 * IDX_D];
    for &b in order {
        let p = batch.positions[b];
        let slot = batch.row_slot[b];
        for h in 0..4 {
            let q = idx_head_norm_rope(
                &batch.qk[b * IDX_QK + h * IDX_D..b * IDX_QK + (h + 1) * IDX_D],
                &w.qn,
                p,
            );
            q_out[(b * 4 + h) * IDX_D..(b * 4 + h + 1) * IDX_D].copy_from_slice(&q);
        }
        // s_k[d] / s_src[d] for d = 0..3 (warp d).
        let mut keys: Vec<Option<Vec<f32>>> = vec![None; 4];
        let mut src = [-1i32; 4];
        for d in 0..4usize {
            let in_block = d as i32 <= (p & 3);
            let in_batch = in_block
                && b >= d
                && batch.positions[b - d] == p - d as i32
                && batch.row_slot[b - d] == slot;
            if in_batch {
                let bd = b - d;
                keys[d] = Some(idx_head_norm_rope(
                    &batch.qk[bd * IDX_QK + 512..bd * IDX_QK + 640],
                    &w.kn,
                    p - d as i32,
                ));
            }
            src[d] = if in_batch {
                1
            } else if in_block {
                0
            } else {
                -1
            };
        }
        if p < 0 || p as usize >= caches.max_tokens {
            continue;
        }
        let slot_base = slot as usize * caches.max_tokens * IDX_D;
        let own = keys[0].as_ref().expect("own key");
        caches.raw_k[slot_base + p as usize * IDX_D..slot_base + (p as usize + 1) * IDX_D]
            .copy_from_slice(own);
        let next_in_batch =
            b + 1 < bsz && batch.positions[b + 1] == p + 1 && batch.row_slot[b + 1] == slot;
        if (p & 3) == 3 || !next_in_batch {
            for tid in 0..IDX_D {
                let mut sum = 0.0f32;
                for dd in (0..4usize).rev() {
                    let v = match src[dd] {
                        1 => keys[dd].as_ref().unwrap()[tid],
                        0 => {
                            let kp = p - dd as i32;
                            assert!(!written.contains(&(slot, kp)), "same-launch read at {kp}");
                            snapshot[slot_base + kp as usize * IDX_D + tid]
                        }
                        _ => 0.0,
                    };
                    sum += v;
                }
                caches.pooled[(slot as usize * max_blocks + (p as usize >> 2)) * IDX_D + tid] =
                    sum / ((p & 3) + 1) as f32;
            }
        }
    }
    q_out
}

#[test]
fn v26_indexer_pooling_is_identical_for_any_chunking_cta_order_and_slot_mix() {
    let max_tokens = 64usize;
    let lens = [23usize, 9, 30];
    let w = IdxWeights {
        qn: rand_bf16(IDX_D, 71, 0.3),
        kn: rand_bf16(IDX_D, 72, 0.3),
    };
    let qk: Vec<Vec<f32>> = lens
        .iter()
        .enumerate()
        .map(|(s, &l)| rand_vec(l * IDX_QK, 73 + s as u64, 1.5))
        .collect();

    // Reference: sequential keys per slot, pooled[j] = mean of keys 4j .. min(4j + 3, len - 1).
    let max_blocks = max_tokens / R;
    let mut ref_raw = vec![0.0f32; lens.len() * max_tokens * IDX_D];
    let mut ref_pool = vec![0.0f32; lens.len() * max_blocks * IDX_D];
    for (s, &l) in lens.iter().enumerate() {
        for p in 0..l {
            let k = idx_head_norm_rope(&qk[s][p * IDX_QK + 512..(p + 1) * IDX_QK], &w.kn, p as i32);
            ref_raw[(s * max_tokens + p) * IDX_D..(s * max_tokens + p + 1) * IDX_D]
                .copy_from_slice(&k);
        }
        for j in 0..l.div_ceil(R) {
            let hi = (4 * j + 3).min(l - 1);
            for d in 0..IDX_D {
                let mut sum = 0.0f32;
                for p in 4 * j..=hi {
                    sum += ref_raw[(s * max_tokens + p) * IDX_D + d];
                }
                ref_pool[(s * max_blocks + j) * IDX_D + d] = sum / (hi - 4 * j + 1) as f32;
            }
        }
    }

    // Schedules: per-launch chunk length for each slot, rows contiguous per slot.
    let schedules: [&[usize]; 4] = [&[64], &[1], &[5, 7, 1, 10, 3, 2, 6], &[4, 4, 3, 13, 9]];
    for (si, sched) in schedules.iter().enumerate() {
        for reverse in [false, true] {
            let mut caches = IdxCaches {
                raw_k: vec![0.0; lens.len() * max_tokens * IDX_D],
                pooled: vec![0.0; lens.len() * max_blocks * IDX_D],
                max_tokens,
            };
            let mut done = [0usize; 3];
            let mut step = 0usize;
            while done.iter().zip(lens.iter()).any(|(d, l)| d < l) {
                let chunk = sched[step % sched.len()];
                step += 1;
                let (mut rows, mut pos, mut slots) = (Vec::new(), Vec::new(), Vec::new());
                let mut expected_q = Vec::new();
                for (s, &l) in lens.iter().enumerate() {
                    let take = chunk.min(l - done[s]);
                    for p in done[s]..done[s] + take {
                        rows.extend_from_slice(&qk[s][p * IDX_QK..(p + 1) * IDX_QK]);
                        pos.push(p as i32);
                        slots.push(s as i32);
                        for h in 0..4 {
                            expected_q.extend(idx_head_norm_rope(
                                &qk[s][p * IDX_QK + h * IDX_D..p * IDX_QK + (h + 1) * IDX_D],
                                &w.qn,
                                p as i32,
                            ));
                        }
                    }
                    done[s] += take;
                }
                let mut order: Vec<usize> = (0..pos.len()).collect();
                if reverse {
                    order.reverse();
                }
                let batch = PrepBatch {
                    qk: &rows,
                    positions: &pos,
                    row_slot: &slots,
                };
                let q = prep_pool_launch(&w, &batch, &mut caches, &order);
                assert_bits_eq(&q, &expected_q, "idx_q_out");
            }
            assert_bits_eq(
                &caches.raw_k,
                &ref_raw,
                &format!("raw_k schedule {si} rev {reverse}"),
            );
            assert_bits_eq(
                &caches.pooled,
                &ref_pool,
                &format!("pooled schedule {si} rev {reverse}"),
            );
        }
    }
}

// ============================================================================
// V26-6: block scoring + exact top-512 radix selection
// ============================================================================

/// `qsa_indexer_score_topk_v26_sm120` for one query row: (selected_blocks row, num_selected,
/// keys). `q` is [4, 128], `pooled` is the slot's [max_blocks, 128].
fn score_topk_model(
    q: &[f32],
    pooled: &[f32],
    pos: i32,
    max_blocks: usize,
) -> (Vec<i32>, i32, Vec<u32>) {
    let seq_len = (pos + 1).min((max_blocks * 4) as i32).max(1) as usize;
    let nb = seq_len.div_ceil(R);
    if seq_len <= DENSE_LEN {
        let sel = (0..SEL)
            .map(|j| if j < nb { j as i32 } else { -1 })
            .collect();
        return (sel, nb as i32, Vec::new());
    }
    let keys: Vec<u32> = (0..nb)
        .map(|blk| {
            let k = &pooled[blk * IDX_D..(blk + 1) * IDX_D];
            let score = if blk == nb - 1 {
                1e9f32
            } else {
                (0..4)
                    .map(|h| {
                        let d: f32 = q[h * IDX_D..(h + 1) * IDX_D]
                            .iter()
                            .zip(k)
                            .map(|(a, b)| a * b)
                            .sum();
                        d.max(0.0)
                    })
                    .sum()
            };
            score.to_bits()
        })
        .collect();
    let mut prefix = 0u32;
    let mut mask = 0u32;
    let mut remaining = SEL as i64;
    for shift in [24u32, 16, 8, 0] {
        let mut hist = [0i64; 256];
        for &key in &keys {
            if key & mask == prefix {
                hist[((key >> shift) & 255) as usize] += 1;
            }
        }
        let mut cum = 0i64;
        let mut digit = 255usize;
        while digit > 0 {
            if cum + hist[digit] >= remaining {
                break;
            }
            cum += hist[digit];
            digit -= 1;
        }
        prefix |= (digit as u32) << shift;
        mask |= 255 << shift;
        remaining -= cum;
    }
    let mut sel = Vec::with_capacity(SEL);
    let mut run_eq = 0i64;
    for (blk, &key) in keys.iter().enumerate() {
        let eq = key == prefix;
        if key > prefix || (eq && run_eq < remaining) {
            sel.push(blk as i32);
        }
        if eq {
            run_eq += 1;
        }
    }
    (sel, SEL as i32, keys)
}

/// Sort-based reference: top 512 by (key desc, index asc), returned in ascending index order.
fn sort_topk(keys: &[u32]) -> Vec<i32> {
    let mut idx: Vec<usize> = (0..keys.len()).collect();
    idx.sort_by(|&a, &b| keys[b].cmp(&keys[a]).then(a.cmp(&b)));
    let mut top: Vec<i32> = idx[..SEL].iter().map(|&i| i as i32).collect();
    top.sort_unstable();
    top
}

#[test]
fn v26_score_topk_emits_identity_blocks_up_to_2048_tokens() {
    let max_blocks = 32_768usize;
    let q = rand_vec(4 * IDX_D, 81, 1.0);
    for (pos, nb) in [(0i32, 1usize), (100, 26), (2046, 512), (2047, 512)] {
        let (sel, ns, _) = score_topk_model(&q, &[], pos, max_blocks);
        assert_eq!(ns as usize, nb, "pos {pos}");
        for (j, &s) in sel.iter().enumerate() {
            assert_eq!(s, if j < nb { j as i32 } else { -1 }, "pos {pos} slot {j}");
        }
    }
    let src = kernel_source(CUH);
    assert!(src.contains("if (seq_len <= V26_QSA_DENSE_LEN)"));
}

#[test]
fn v26_score_topk_radix_select_equals_sorted_top_512_at_8192_tokens() {
    let max_blocks = 4096usize;
    let pos = 8191i32;
    let nb = 2048usize;
    let q = rand_vec(4 * IDX_D, 82, 1.0);
    let pooled = rand_vec(max_blocks * IDX_D, 83, 1.0);
    let (sel, ns, keys) = score_topk_model(&q, &pooled, pos, max_blocks);
    assert_eq!(ns, 512);
    assert_eq!(keys.len(), nb);
    assert_eq!(sel, sort_topk(&keys));
    assert!(sel.windows(2).all(|w| w[0] < w[1]), "ascending, distinct");
    assert_eq!(
        *sel.last().unwrap(),
        (nb - 1) as i32,
        "tail block always selected"
    );
    assert_eq!(f32::from_bits(keys[nb - 1]), 1e9);
    // Exactly the 512th largest key is the radix threshold.
    let mut sorted = keys.clone();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let t = sorted[SEL - 1];
    assert!(sel.iter().all(|&b| keys[b as usize] >= t));
    assert!(keys.iter().filter(|&&k| k > t).count() < SEL);
    assert!(keys.iter().filter(|&&k| k >= t).count() >= SEL);
}

#[test]
fn v26_score_topk_breaks_relu_zero_ties_by_lowest_block_index() {
    let max_blocks = 4096usize;
    let pos = 8191i32;
    let q = vec![1.0f32; 4 * IDX_D];
    // 100 positive blocks scattered, every other block scores exactly 0 after the ReLU.
    let mut pooled = vec![-0.01f32; max_blocks * IDX_D];
    let positive: Vec<usize> = (0..100).map(|i| 37 + i * 19).collect();
    for &b in &positive {
        for v in &mut pooled[b * IDX_D..(b + 1) * IDX_D] {
            *v = 0.02 + b as f32 * 1e-5;
        }
    }
    let (sel, _, keys) = score_topk_model(&q, &pooled, pos, max_blocks);
    assert_eq!(sel, sort_topk(&keys));
    let chosen: HashSet<i32> = sel.iter().copied().collect();
    for &b in &positive {
        assert!(chosen.contains(&(b as i32)), "positive block {b}");
    }
    assert!(chosen.contains(&2047));
    // 512 - 100 positives - tail = 411 zero-score blocks, the lowest-indexed ones.
    let zeros: Vec<i32> = sel
        .iter()
        .copied()
        .filter(|&b| keys[b as usize] == 0)
        .collect();
    assert_eq!(zeros.len(), 411);
    let expected_zeros: Vec<i32> = (0..2047)
        .filter(|b| !positive.contains(&(*b as usize)))
        .take(411)
        .collect();
    assert_eq!(zeros, expected_zeros);
}

// ============================================================================
// V26-7 / V26-8: sparse causal gated FP8 attention
// ============================================================================

const QH: usize = 16;
const AD: usize = 256;

/// Contiguous FP8 KV cache [len, 2, 256] + per-(token, head) scales, quantized like the prep
/// kernels (scale = amax / 448).
struct Fp8Cache {
    k: Vec<u8>,
    ks: Vec<f32>,
    v: Vec<u8>,
    vs: Vec<f32>,
}

fn quant_fp8_head(src: &[f32]) -> (Vec<u8>, f32) {
    let amax = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let (sc, inv) = if amax > 1e-30 {
        (amax / 448.0, 448.0 / amax)
    } else {
        (1.0, 0.0)
    };
    (src.iter().map(|&v| encode_fp8_e4m3(v * inv)).collect(), sc)
}

fn build_cache(len: usize, seed: u64) -> Fp8Cache {
    let kf = rand_vec(len * 2 * AD, seed, 1.0);
    let vf = rand_vec(len * 2 * AD, seed + 1, 1.0);
    let mut c = Fp8Cache {
        k: Vec::with_capacity(len * 2 * AD),
        ks: Vec::with_capacity(len * 2),
        v: Vec::with_capacity(len * 2 * AD),
        vs: Vec::with_capacity(len * 2),
    };
    for row in 0..len * 2 {
        let (kb, ksc) = quant_fp8_head(&kf[row * AD..(row + 1) * AD]);
        let (vb, vsc) = quant_fp8_head(&vf[row * AD..(row + 1) * AD]);
        c.k.extend(kb);
        c.ks.push(ksc);
        c.v.extend(vb);
        c.vs.push(vsc);
    }
    c
}

/// Physical row lookup: contiguous (`None`) or paged through one slot's page table.
struct RowMap<'a> {
    page_table: Option<&'a [i32]>,
    page_shift: u32,
}

impl RowMap<'_> {
    fn row(&self, kp: usize) -> usize {
        match self.page_table {
            None => kp,
            Some(pt) => {
                ((pt[kp >> self.page_shift] as usize) << self.page_shift)
                    + (kp & ((1 << self.page_shift) - 1))
            }
        }
    }
}

struct AttnQuery<'a> {
    q: &'a [f32],    // [16, 256] (pre-scaled)
    gate: &'a [f32], // [16, 256]
    sel: &'a [i32],
    num_sel: i32,
    q_pos: i32,
}

/// `qsa_tile_kp_v26`.
fn tile_kp(sel: &[i32], num_sel: i32, tile: usize, j: usize, q_pos: i32) -> Option<usize> {
    let si = tile * 4 + j / 4;
    if si as i32 >= num_sel {
        return None;
    }
    let blk = sel[si];
    if blk < 0 {
        return None;
    }
    let kp = blk * 4 + (j % 4) as i32;
    (kp <= q_pos).then_some(kp as usize)
}

/// `qsa_sparse_attn_core_v26` math (both KV heads), FP32: online softmax over 16-row tiles of
/// gathered selected-block positions.
fn sparse_attn_model(a: &AttnQuery<'_>, cache: &Fp8Cache, map: &RowMap<'_>) -> Vec<f32> {
    let mut out = vec![0.0f32; QH * AD];
    let num_sel = a.num_sel.min(SEL as i32);
    let num_tiles = (num_sel.max(0) as usize).div_ceil(4);
    for qh in 0..QH {
        let kvh = qh >> 3;
        let q = &a.q[qh * AD..(qh + 1) * AD];
        let mut m = f32::MIN;
        let mut l = 0.0f32;
        let mut acc = vec![0.0f32; AD];
        for tile in 0..num_tiles {
            for j in 0..16 {
                let Some(kp) = tile_kp(a.sel, num_sel, tile, j, a.q_pos) else {
                    continue;
                };
                let row = map.row(kp) * 2 + kvh;
                let s = q
                    .iter()
                    .zip(&cache.k[row * AD..(row + 1) * AD])
                    .map(|(&qv, &kb)| qv * decode_fp8_e4m3(kb))
                    .sum::<f32>()
                    * cache.ks[row];
                let new_m = m.max(s);
                let alpha = if l > 0.0 { (m - new_m).exp() } else { 0.0 };
                let p = (s - new_m).exp();
                for (o, &vb) in acc.iter_mut().zip(&cache.v[row * AD..(row + 1) * AD]) {
                    *o = *o * alpha + p * decode_fp8_e4m3(vb) * cache.vs[row];
                }
                l = l * alpha + p;
                m = new_m;
            }
        }
        let den = l.max(1e-6);
        for d in 0..AD {
            out[qh * AD + d] = acc[d] / den * sigmoid(a.gate[qh * AD + d]);
        }
    }
    out
}

/// Dense two-pass masked FP8 attention over the contiguous cache: key kp is visible iff
/// kp <= q_pos and `visible(kp)`.
fn dense_masked_attn(
    a: &AttnQuery<'_>,
    cache: &Fp8Cache,
    visible: &dyn Fn(usize) -> bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; QH * AD];
    let keys: Vec<usize> = (0..=a.q_pos as usize).filter(|&kp| visible(kp)).collect();
    for qh in 0..QH {
        let kvh = qh >> 3;
        let q = &a.q[qh * AD..(qh + 1) * AD];
        let scores: Vec<f64> = keys
            .iter()
            .map(|&kp| {
                let row = kp * 2 + kvh;
                let dot: f64 = q
                    .iter()
                    .zip(&cache.k[row * AD..(row + 1) * AD])
                    .map(|(&qv, &kb)| f64::from(qv) * f64::from(decode_fp8_e4m3(kb)))
                    .sum();
                dot * f64::from(cache.ks[row])
            })
            .collect();
        let mx = scores.iter().cloned().fold(f64::MIN, f64::max);
        let ps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
        let l: f64 = ps.iter().sum();
        for d in 0..AD {
            let mut o = 0.0f64;
            for (&kp, &p) in keys.iter().zip(ps.iter()) {
                let row = kp * 2 + kvh;
                o += p
                    * f64::from(decode_fp8_e4m3(cache.v[row * AD + d]))
                    * f64::from(cache.vs[row]);
            }
            out[qh * AD + d] = (o / l) as f32 * sigmoid(a.gate[qh * AD + d]);
        }
    }
    out
}

fn query_inputs(rows: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let q: Vec<f32> = rand_vec(rows * QH * AD, seed, 1.0)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    (q, rand_vec(rows * QH * AD, seed + 7, 2.0))
}

#[test]
fn v26_sparse_prefill_attention_matches_dense_attention_masked_to_the_selected_blocks() {
    let len = 8192usize;
    let cache = build_cache(len, 91);
    let max_blocks = len / R;
    let pooled = rand_vec(max_blocks * IDX_D, 92, 1.0);
    let start_pos = 8189i32;
    let b = 3usize;
    let (q, gate) = query_inputs(b, 93);
    let idx_q = rand_vec(b * 4 * IDX_D, 94, 1.0);
    for row in 0..b {
        let q_pos = start_pos + row as i32;
        let (sel, ns, _) = score_topk_model(
            &idx_q[row * 4 * IDX_D..(row + 1) * 4 * IDX_D],
            &pooled,
            q_pos,
            max_blocks,
        );
        assert_eq!(ns, 512);
        let a = AttnQuery {
            q: &q[row * QH * AD..(row + 1) * QH * AD],
            gate: &gate[row * QH * AD..(row + 1) * QH * AD],
            sel: &sel,
            num_sel: ns,
            q_pos,
        };
        let got = sparse_attn_model(
            &a,
            &cache,
            &RowMap {
                page_table: None,
                page_shift: 0,
            },
        );
        let chosen: HashSet<i32> = sel.iter().copied().collect();
        let visible = |kp: usize| chosen.contains(&((kp / R) as i32));
        let visible_count = (0..=q_pos as usize).filter(|&kp| visible(kp)).count();
        assert!(visible_count <= INDEXER_BUDGET, "O(N): at most 2048 keys");
        for kp in (q_pos as usize & !3)..=q_pos as usize {
            assert!(visible(kp), "own tail block {kp} visible");
        }
        let want = dense_masked_attn(&a, &cache, &visible);
        assert_allclose(
            &got,
            &want,
            2e-5,
            2e-4,
            &format!("sparse prefill row {row}"),
        );
    }
}

#[test]
fn v26_identity_selection_up_to_2048_tokens_is_exact_dense_causal_attention() {
    let len = 1500usize;
    let cache = build_cache(len, 101);
    let (q, gate) = query_inputs(4, 102);
    for (row, q_pos) in [0i32, 3, 777, 1499].into_iter().enumerate() {
        let (sel, ns, _) = score_topk_model(&[], &[], q_pos, 32_768);
        let a = AttnQuery {
            q: &q[row * QH * AD..(row + 1) * QH * AD],
            gate: &gate[row * QH * AD..(row + 1) * QH * AD],
            sel: &sel,
            num_sel: ns,
            q_pos,
        };
        let got = sparse_attn_model(
            &a,
            &cache,
            &RowMap {
                page_table: None,
                page_shift: 0,
            },
        );
        let want = dense_masked_attn(&a, &cache, &|_| true);
        assert_allclose(&got, &want, 2e-5, 2e-4, &format!("identity q_pos {q_pos}"));
    }
}

/// Sparse prefill as the engine dispatches it for `b` rows at `start_pos..`: one indexer
/// selection per query row (`qsa_indexer_score_topk_v26_sm120`), then attention over that row's
/// own selection (`full_attn_flash_fp8_qsa_sparse_prefill_v26_sm120`). Returns
/// `(selected blocks per row, [b, 16, 256] output)`.
fn sparse_prefill_rows(
    idx_q: &[f32],
    pooled: &[f32],
    q: &[f32],
    gate: &[f32],
    cache: &Fp8Cache,
    start_pos: i32,
    max_blocks: usize,
) -> (Vec<Vec<i32>>, Vec<f32>) {
    let b = idx_q.len() / (4 * IDX_D);
    let mut sels = Vec::with_capacity(b);
    let mut out = Vec::with_capacity(b * QH * AD);
    for row in 0..b {
        let q_pos = start_pos + row as i32;
        let (sel, ns, _) =
            score_topk_model(&idx_q[row * 4 * IDX_D..][..4 * IDX_D], pooled, q_pos, max_blocks);
        let a = AttnQuery {
            q: &q[row * QH * AD..][..QH * AD],
            gate: &gate[row * QH * AD..][..QH * AD],
            sel: &sel,
            num_sel: ns,
            q_pos,
        };
        out.extend(sparse_attn_model(&a, cache, &RowMap { page_table: None, page_shift: 0 }));
        sels.push(sel);
    }
    (sels, out)
}

/// Causality of sparse prefill: query `i` may depend only on positions `<= i`. With 16 queries
/// from position 2048, queries 0 and 1 both see 513 causal blocks, one more than the 512 budget.
/// Both rank blocks 2..=511 at 2, block 0 at 1 and block 1 at 0, so block 1 is the one evicted.
/// Rewriting only query 1 so that it ranks block 1 at 10 makes query 1 evict block 0 instead;
/// query 0's selection and output must stay bit-identical. A selection shared by several queries
/// would evict block 0 from query 0 as well.
#[test]
fn qsa_sparse_prefill_future_query_cannot_change_an_earlier_output() {
    let (b, start_pos) = (16usize, 2048i32);
    let max_seq = start_pos as usize + b;
    let max_blocks = max_seq / R;
    let cache = build_cache(max_seq, 111);
    let (q, gate) = query_inputs(b, 112);
    let mut idx_q = vec![0.0f32; b * 4 * IDX_D];
    let mut pooled = vec![0.0f32; max_blocks * IDX_D];
    idx_q[0] = 1.0;
    idx_q[4 * IDX_D] = 1.0;
    pooled[0] = 1.0;
    pooled[IDX_D + 1] = 10.0;
    for blk in 2..512 {
        pooled[blk * IDX_D] = 2.0;
    }
    let (sel_before, out_before) =
        sparse_prefill_rows(&idx_q, &pooled, &q, &gate, &cache, start_pos, max_blocks);
    assert!(sel_before[0].contains(&0) && !sel_before[0].contains(&1));
    assert_eq!(sel_before[1], sel_before[0]);

    idx_q[4 * IDX_D + 1] = 1.0;
    let (sel_after, out_after) =
        sparse_prefill_rows(&idx_q, &pooled, &q, &gate, &cache, start_pos, max_blocks);
    assert!(
        sel_after[1].contains(&1) && !sel_after[1].contains(&0),
        "the rewrite makes query 1 evict block 0"
    );
    assert_eq!(sel_after[0], sel_before[0], "query 1 changed query 0's selection");
    let bits = |o: &[f32]| o[..QH * AD].iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&out_after), bits(&out_before), "query 1 changed query 0's output");
    assert_ne!(out_after[QH * AD..2 * QH * AD], out_before[QH * AD..2 * QH * AD]);
}

#[test]
fn v26_paged_sparse_verify_matches_contiguous_sparse_and_dense_masked_attention() {
    let c_slots = 3usize;
    let k_tok = 4usize;
    let seq_lens = [3000i32, 100, 4500];
    let page_shift = 4u32;
    let page = 1usize << page_shift;
    let max_pages = 4600usize.div_ceil(page);
    let total_pages = c_slots * max_pages;

    // Per-slot contiguous caches, scattered into one paged pool through permuted page tables.
    let caches: Vec<Fp8Cache> = (0..c_slots)
        .map(|c| build_cache(4600, 111 + 10 * c as u64))
        .collect();
    let mut perm: Vec<i32> = (0..total_pages as i32).collect();
    let mut rng = Lcg::new(112);
    for i in (1..perm.len()).rev() {
        perm.swap(i, rng.below(i + 1));
    }
    let page_table: Vec<i32> = perm.clone();
    let mut pool = Fp8Cache {
        k: vec![0; total_pages * page * 2 * AD],
        ks: vec![0.0; total_pages * page * 2],
        v: vec![0; total_pages * page * 2 * AD],
        vs: vec![0.0; total_pages * page * 2],
    };
    for (c, cache) in caches.iter().enumerate() {
        let map = RowMap {
            page_table: Some(&page_table[c * max_pages..(c + 1) * max_pages]),
            page_shift,
        };
        for kp in 0..4600 {
            let dst = map.row(kp);
            for h in 0..2 {
                let (s, d) = (kp * 2 + h, dst * 2 + h);
                pool.k[d * AD..(d + 1) * AD].copy_from_slice(&cache.k[s * AD..(s + 1) * AD]);
                pool.v[d * AD..(d + 1) * AD].copy_from_slice(&cache.v[s * AD..(s + 1) * AD]);
                pool.ks[d] = cache.ks[s];
                pool.vs[d] = cache.vs[s];
            }
        }
    }

    let rows = c_slots * k_tok;
    let (q, gate) = query_inputs(rows, 113);
    let idx_q = rand_vec(rows * 4 * IDX_D, 114, 1.0);
    let max_blocks = 4600usize.div_ceil(R);
    let mut covered = vec![0u32; rows];
    for r in 0..rows {
        // Grid (2, C * K): row r = c * K + k at position seq_lens[c] + k.
        let c = r / k_tok;
        let k = r - c * k_tok;
        covered[r] += 1;
        let q_pos = seq_lens[c] + k as i32;
        let pooled = rand_vec(max_blocks * IDX_D, 115 + c as u64, 1.0);
        let (sel, ns, _) = score_topk_model(
            &idx_q[r * 4 * IDX_D..(r + 1) * 4 * IDX_D],
            &pooled,
            q_pos,
            max_blocks,
        );
        assert_eq!(
            ns,
            if q_pos + 1 > DENSE_LEN as i32 {
                512
            } else {
                (q_pos + 4) / 4
            }
        );
        let a = AttnQuery {
            q: &q[r * QH * AD..(r + 1) * QH * AD],
            gate: &gate[r * QH * AD..(r + 1) * QH * AD],
            sel: &sel,
            num_sel: ns,
            q_pos,
        };
        let paged = sparse_attn_model(
            &a,
            &pool,
            &RowMap {
                page_table: Some(&page_table[c * max_pages..(c + 1) * max_pages]),
                page_shift,
            },
        );
        let contiguous = sparse_attn_model(
            &a,
            &caches[c],
            &RowMap {
                page_table: None,
                page_shift: 0,
            },
        );
        assert_bits_eq(&paged, &contiguous, &format!("paged vs contiguous row {r}"));
        let chosen: HashSet<i32> = sel[..ns as usize].iter().copied().collect();
        let want = dense_masked_attn(&a, &caches[c], &|kp| chosen.contains(&((kp / R) as i32)));
        assert_allclose(&paged, &want, 2e-5, 2e-4, &format!("verify row {r}"));
    }
    assert!(covered.iter().all(|&n| n == 1));
}
