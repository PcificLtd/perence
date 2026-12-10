//! Wave 3A (Blackwell sm_120a / sm_121a) TDD for `kernels/qwen4_sm120_v27_lmhead_gdn.cuh`:
//!   - source ABI checks (names, parameter counts, launch bounds, PDL hooks, reuse of the
//!     arch-guarded `mma_nvfp4_m16n8k64_v26` and `v9p_mma_m16n8k16_bf16` helpers, no duplicate
//!     symbols against the including translation unit, register-only local arrays, SMEM budgets,
//!     bank-conflict-free fragment access),
//!   - exact CPU models of the kernels checked against independent references: the fused NVFP4
//!     lm_head + on-chip Top-32 against a dense FP32 matmul + sort over B = 40 rows (crossing the
//!     32-row tile) and 16 vocab blocks, and the chunk-16 GDN prep + split-BF16 Tensor Core
//!     recurrence against the sequential step-by-step recurrence over B = 37 tokens (two full
//!     chunks + a 5-token tail), including the final SSM state.

use std::collections::HashSet;
use std::path::PathBuf;

use half::bf16;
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
}

fn rand_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    (0..len).map(|_| rng.sym(scale)).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn max_abs_diff(a: &[f32], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0f64, |m, (&x, &y)| m.max((f64::from(x) - y).abs()))
}

// ============================================================================
// Source ABI checks
// ============================================================================

const CUH: &str = "qwen4_sm120_v27_lmhead_gdn.cuh";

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

const EXPECTED_KERNELS: [(&str, usize, &str); 3] = [
    ("lmhead_nvfp4_w4a4_topk32_v27_sm120", 11, "128,2"),
    ("gdn_prefill_tc_chunk16_prep_v27_sm120", 12, "128,4"),
    ("gdn_prefill_tc_chunk16_recur_v27_sm120", 12, "256,1"),
];

const MXF4_MMA: &str = "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3";
const BF16_MMA: &str = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";

fn base_sources() -> String {
    [
        kernel_source("qwen4_sm120.cu"),
        kernel_source("qwen4_sm121.cu"),
        kernel_source("qwen4_sm120_prefill.cu"),
        kernel_source("qwen4_sm120_pro6000_dflash2.cuh"),
        kernel_source("qwen4_sm120_pro6000_verify.cuh"),
        kernel_source("qwen4_sm120_prefill_v26.cuh"),
    ]
    .concat()
}

#[test]
fn v27_cuh_declares_exactly_the_three_kernels_with_exact_param_counts() {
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
fn v27_every_kernel_opens_with_pdl_wait_and_closes_with_launch_dependents() {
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
            "{}",
            sig.name
        );
        assert_eq!(
            inner.matches("pdl_launch_dependents();").count(),
            1,
            "{}",
            sig.name
        );
    }
}

#[test]
fn v27_tensor_core_paths_reuse_the_arch_guarded_mma_helpers() {
    let cuh = strip_comments(&kernel_source(CUH));
    assert!(!cuh.contains("asm"), "no inline PTX of its own");
    assert!(!cuh.contains("mma.sync"), "no inline PTX of its own");

    // The FP4 MMA lives in the V26 helper, behind the Blackwell guard with a trapping fallback.
    let v26 = strip_comments(&kernel_source("qwen4_sm120_prefill_v26.cuh"));
    let helper = v26
        .find("void mma_nvfp4_m16n8k64_v26(")
        .expect("v26 helper");
    let guard = v26[helper..]
        .find("#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)")
        .expect("arch guard")
        + helper;
    let asm = v26.find(MXF4_MMA).expect("mxf4 PTX");
    let elif = v26[guard..].find("#elif defined(__CUDA_ARCH__)").unwrap() + guard;
    assert!(
        guard < asm && asm < elif,
        "the FP4 PTX sits inside the guard"
    );
    assert!(v26[elif..].find("__trap();").unwrap() < v26[elif..].find("#endif").unwrap());
    assert!(strip_comments(&kernel_source("qwen4_sm120_prefill.cu")).contains(BF16_MMA));

    let kernels = parse_kernels(&kernel_source(CUH));
    let lm = &kernels[0];
    assert_eq!(lm.body.matches("mma_nvfp4_m16n8k64_v26(").count(), 1);
    assert!(lm.body.contains("(tq & 1) << 3"), "row g / g+8 scale lane");
    assert!(lm.body.contains("warp_topk_insert_sm120("));
    assert!(lm.body.contains("warp_sort32_desc_v27("));
    assert!(!lm.body.contains("m16n8k16"));

    let recur = &kernels[2];
    // P^T and QS^T (inside the k-step loop), Delta^T, Y^T, S^T update.
    assert_eq!(recur.body.matches("mma_bf16x3_v27(").count(), 5);
    assert!(cuh.contains("v9p_mma_m16n8k16_bf16(al[0], al[1], al[2], al[3], bh0, bh1"));
    assert!(cuh.contains("v9p_mma_m16n8k16_bf16(ah[0], ah[1], ah[2], ah[3], bl0, bl1"));
    assert!(cuh.contains("v9p_mma_m16n8k16_bf16(ah[0], ah[1], ah[2], ah[3], bh0, bh1"));
    // The output gate matches the engine's GDN finalize kernels (sigmoid(z)).
    for sig in &kernels[1..] {
        assert!(!sig.body.contains("silu_f("), "{}", sig.name);
    }
    assert!(recur.body.contains("sigmoid_f(zv.x)"));
}

#[test]
fn v27_defines_no_symbol_already_in_the_including_translation_unit() {
    let cuh = strip_comments(&kernel_source(CUH));
    let base = base_sources();
    assert!(!cuh.contains("#include"), "the .cuh includes nothing");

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
    assert_eq!(defined.len(), 3 + 8 + 7, "3 kernels, 8 macros, 7 helpers");
    let unique: HashSet<&String> = defined.iter().collect();
    assert_eq!(unique.len(), defined.len(), "duplicate definitions");
    for name in &defined {
        assert!(
            name.contains("V27") || name.contains("v27") || name == "warp_topk32_merge_chunk_v36",
            "{name}: not V27-namespaced"
        );
        assert!(!base.contains(name.as_str()), "{name}: already defined");
    }
    for helper in [
        "pdl_wait_primary",
        "pdl_launch_dependents",
        "sigmoid_f",
        "warp_reduce_sum_all_sm120",
        "warp_topk_insert_sm120",
        "v9p_mma_m16n8k16_bf16",
        "v9p_cp_async_ca_16",
        "v9p_cp_async_commit",
        "cp_async_8_zfill_v26",
        "lds_b32_v26",
        "mma_nvfp4_m16n8k64_v26",
    ] {
        assert!(cuh.contains(&format!("{helper}(")), "{helper}: reused");
        assert!(
            base.contains(&format!(" {helper}(")),
            "{helper}: not defined in the including translation unit"
        );
    }
    assert!(cuh.contains("v9p_cp_async_wait<1>()"));
    assert!(cuh.contains("V26_SMEM_ROW"));
    assert!(base.contains("#define V26_SMEM_ROW 80"));
}

#[test]
fn v27_kernels_keep_only_compile_time_indexed_register_arrays() {
    // Zero-stack rule: per-thread arrays are fixed-size register tiles indexed only by fully
    // unrolled loops (dynamic indexing would put them in local memory).
    let allowed = [
        "tk_v[8]",
        "tk_i[8]",
        "cur_min[8]",
        "fill_cnt[8]",
        "acc[2][4][4]",
        "af[2][4]",
        "sfa[2]",
        "t[16]",
        "s_acc[16][4]",
        "vr[2][4]",
        "pacc[2][4]",
        "qacc[2][4]",
        "dacc[2][4]",
        "ah[4]",
        "al[4]",
        "pre[2][2]",
        "suf[2][2]",
    ];
    let clean = strip_comments(&kernel_source(CUH));
    let mut seen = 0;
    for line in clean.lines() {
        let t = line.trim_start();
        if t.starts_with("__shared__") || t.starts_with('#') || !t.ends_with(';') {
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
                    seen += 1;
                }
            }
        }
    }
    assert!(seen >= allowed.len());
    // Every loop that indexes a register array is unrolled; only the streaming loops are not.
    let body = &parse_kernels(&kernel_source(CUH))[0].body;
    assert_eq!(
        body.matches("#pragma unroll 1").count(),
        1,
        "K / N stream loop"
    );
    let recur = &parse_kernels(&kernel_source(CUH))[2].body;
    assert_eq!(recur.matches("#pragma unroll 1").count(), 1, "chunk loop");
}

#[test]
fn v27_static_smem_budgets_fit_the_launch_bounds() {
    let lm = 2 * 32 * 80 + 2 * 128 * 80 + 2 * 32 * 8 + 2 * 128 * 8 + 32 * 136 * 4 + 32 * 4;
    let prep = 2 * 16 * 128 * 4 + 16 * 17 * 4 + 2 * 16 * 4;
    let recur = 4 * 16 * 136 * 2 + 2 * 128 * 24 * 2 + 4 * 16 * 24 * 2 + 16 * 132 * 4 + 16 * 4;
    assert_eq!(lm, 45_696);
    assert_eq!(prep, 17_600);
    assert_eq!(recur, 41_280);
    for s in [lm, prep, recur] {
        assert!(s <= 48 * 1024, "static SMEM limit");
    }
    assert!(2 * lm <= 99 * 1024, "2 lm_head CTAs per SM");
    assert!(4 * prep <= 99 * 1024, "4 prep CTAs per SM");
    let src = kernel_source(CUH);
    assert!(src.contains("Static SMEM: 45,696 B"));
    assert!(src.contains("Static SMEM: 17,600 B"));
    assert!(src.contains("Static SMEM: 41,280 B"));
    assert!(src.contains("#define V27_LM_TILE_LD 136"));
    assert!(src.contains("#define V27_GDN_LD 136"));
    assert!(src.contains("#define V27_GDN_TLD 24"));
    assert!(src.contains("#define V27_GDN_YLD 132"));
}

fn banks_distinct(words: &[usize]) -> bool {
    let banks: HashSet<usize> = words.iter().map(|w| w % 32).collect();
    banks.len() == words.len()
}

#[test]
fn v27_shared_memory_fragment_accesses_are_bank_conflict_free() {
    let lanes = || (0..32usize).map(|l| (l >> 2, l & 3));
    // lm_head logits tile: float2 stores [g][2tq], one phase per half warp. Stride 136 words
    // puts rows g and g + 1 8 banks apart; 132 would overlap them (2-way conflict).
    let tile_words = |ld: usize, half: usize| -> Vec<usize> {
        lanes()
            .skip(16 * half)
            .take(16)
            .flat_map(|(g, tq)| [g * ld + 2 * tq, g * ld + 2 * tq + 1])
            .collect()
    };
    for half in 0..2 {
        assert!(
            banks_distinct(&tile_words(136, half)),
            "s_tile store half {half}"
        );
    }
    assert!(!banks_distinct(&tile_words(132, 0)));
    // GDN K / Q B fragments: 32-bit loads [g][16 ks + 2 tq], bf16 stride 136 = 68 words.
    for ks in 0..8 {
        let words: Vec<usize> = lanes().map(|(g, tq)| g * 68 + ks * 8 + tq).collect();
        assert!(banks_distinct(&words), "s_kh ks {ks}");
    }
    // K^T / solve / mqk B fragments: [8n + g][2tq (+8)], bf16 stride 24 = 12 words.
    for extra in [0, 4] {
        let words: Vec<usize> = lanes().map(|(g, tq)| g * 12 + tq + extra).collect();
        assert!(banks_distinct(&words), "s_kth / s_sol");
    }
    // Y staging stores [8nt + 2tq + h][16w + g (+8)], stride 132 words.
    for h in 0..2 {
        for vo in [0, 8] {
            let words: Vec<usize> = lanes().map(|(g, tq)| (2 * tq + h) * 132 + g + vo).collect();
            assert!(banks_distinct(&words), "s_y");
        }
    }
}

// ============================================================================
// V27-1: NVFP4 lm_head + Top-32
// ============================================================================

const HID: usize = 2048;
const INV_GS: f32 = 1.0 / 2688.0;
const INV_6: f32 = 1.0 / 6.0;
const TOPK: usize = 32;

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

struct Nvfp4Mat {
    packed: Vec<u8>,
    scales: Vec<u8>,
}

impl Nvfp4Mat {
    /// e2m1 * ue4m3 of element i of `row` (exact in f32).
    fn dec(&self, row: usize, i: usize) -> f32 {
        let byte = self.packed[row * HID / 2 + i / 2];
        let nib = if i.is_multiple_of(2) {
            byte & 0xF
        } else {
            byte >> 4
        };
        decode_nvfp4_e2m1(nib) * decode_fp8_e4m3(self.scales[row * HID / 16 + i / 16])
    }

    fn dec_rows(&self, rows: usize) -> Vec<f32> {
        (0..rows * HID)
            .map(|x| self.dec(x / HID, x % HID))
            .collect()
    }
}

struct LmCase {
    b: usize,
    v: usize,
    nvb: usize,
    act: Nvfp4Mat,
    act_gs: Vec<f32>,
    w: Nvfp4Mat,
    w_ts: f32,
}

fn lm_case() -> LmCase {
    let (b, v, nvb) = (40, 2600, 16);
    let x = rand_vec(b * HID, 71, 2.0);
    let mut act = Nvfp4Mat {
        packed: vec![0; b * HID / 2],
        scales: vec![0; b * HID / 16],
    };
    let mut act_gs = vec![0.0; b];
    for (r, gs) in act_gs.iter_mut().enumerate() {
        *gs = quantize_row_v26(
            &x[r * HID..(r + 1) * HID],
            &mut act.packed[r * HID / 2..(r + 1) * HID / 2],
            &mut act.scales[r * HID / 16..(r + 1) * HID / 16],
        );
    }
    let mut rng = Lcg::new(72);
    let mut bytes = |n: usize, lo: u32, span: u32| -> Vec<u8> {
        (0..n).map(|_| (lo + rng.next_u32() % span) as u8).collect()
    };
    let w = Nvfp4Mat {
        packed: bytes(v * HID / 2, 0, 256),
        scales: bytes(v * HID / 16, 0x28, 0x18),
    };
    LmCase {
        b,
        v,
        nvb,
        act,
        act_gs,
        w,
        w_ts: 0.0125,
    }
}

/// Returns (dense FP32 reference logits, kernel-model logits), both [B, V].
///   reference: sum_i dequant(act)[i] * dequant(w)[i] in f64, rounded to f32.
///   kernel: f32 accumulation of the 32 m16n8k64 block-scaled k-step sums, then * (gs * ts).
fn lm_logits(c: &LmCase) -> (Vec<f32>, Vec<f32>) {
    let a = c.act.dec_rows(c.b);
    let w = c.w.dec_rows(c.v);
    let mut reference = vec![0.0f32; c.b * c.v];
    let mut model = vec![0.0f32; c.b * c.v];
    for r in 0..c.b {
        let ar = &a[r * HID..(r + 1) * HID];
        let rs = c.act_gs[r] * c.w_ts;
        for n in 0..c.v {
            let wr = &w[n * HID..(n + 1) * HID];
            let mut exact = 0.0f64;
            let mut acc = 0.0f32;
            for (ak, wk) in ar.chunks_exact(64).zip(wr.chunks_exact(64)) {
                let step: f64 = ak
                    .iter()
                    .zip(wk.iter())
                    .map(|(&x, &y)| f64::from(x) * f64::from(y))
                    .sum();
                exact += step;
                acc += step as f32;
            }
            reference[r * c.v + n] = (exact * f64::from(c.act_gs[r]) * f64::from(c.w_ts)) as f32;
            model[r * c.v + n] = acc * rs;
        }
    }
    (reference, model)
}

/// `warp_topk_insert_sm120` with eff_k = 32 (lane i = entry i).
struct WarpTopk {
    v: [f32; 32],
    i: [i32; 32],
    fill: usize,
    cur_min: f32,
}

impl WarpTopk {
    fn new() -> Self {
        Self {
            v: [f32::NEG_INFINITY; 32],
            i: [i32::MAX; 32],
            fill: 0,
            cur_min: f32::NEG_INFINITY,
        }
    }

    fn insert(&mut self, val: f32, id: i32) {
        if self.fill < TOPK {
            self.v[self.fill] = val;
            self.i[self.fill] = id;
            self.fill += 1;
            if self.fill == TOPK {
                self.cur_min = self.v.iter().copied().fold(f32::INFINITY, f32::min);
            }
            return;
        }
        if val.partial_cmp(&self.cur_min) != Some(std::cmp::Ordering::Greater) {
            return;
        }
        // Evict the strict-total-order minimum (smaller value, then larger id, then larger lane).
        let mut wl = 0;
        for l in 1..TOPK {
            let (ov, oi) = (self.v[l], self.i[l]);
            let (wv, wi) = (self.v[wl], self.i[wl]);
            if ov < wv || (ov == wv && oi >= wi) {
                wl = l;
            }
        }
        self.v[wl] = val;
        self.i[wl] = id;
        self.cur_min = self.v.iter().copied().fold(f32::INFINITY, f32::min);
    }

    /// `warp_sort32_desc_v27` + the kernel's store (missing entries -inf / -1).
    fn sorted(&self) -> Vec<(f32, i32)> {
        let mut e: Vec<(f32, i32)> = (0..TOPK)
            .map(|l| {
                if l < self.fill {
                    (self.v[l], self.i[l])
                } else {
                    (f32::NEG_INFINITY, i32::MAX)
                }
            })
            .collect();
        e.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        e.into_iter()
            .map(|(v, i)| (v, if i == i32::MAX { -1 } else { i }))
            .collect()
    }
}

/// Exact model of block (vb, mb)'s epilogue for one row: 128-column tiles, 4 ballot groups of 32
/// columns, candidates filtered against the pre-group state and inserted in ascending id order.
fn kernel_topk_row(logits_row: &[f32], v: usize, nvb: usize, vb: usize) -> Vec<(f32, i32)> {
    let chunk = v.div_ceil(nvb);
    let v_beg = (vb * chunk).min(v);
    let v_end = (v_beg + chunk).min(v);
    let mut list = WarpTopk::new();
    let n_tiles = (v_end - v_beg).div_ceil(128);
    for tile in 0..n_tiles {
        let vt0 = v_beg + tile * 128;
        for j in 0..4 {
            let cands: Vec<(f32, i32)> = (0..32)
                .filter_map(|lane| {
                    let vid = vt0 + j * 32 + lane;
                    let val = if vid < v_end {
                        logits_row[vid]
                    } else {
                        f32::NEG_INFINITY
                    };
                    let cand =
                        vid < v_end && !val.is_nan() && (list.fill < TOPK || val > list.cur_min);
                    cand.then_some((val, vid as i32))
                })
                .collect();
            for (val, id) in cands {
                list.insert(val, id);
            }
        }
    }
    list.sorted()
}

fn sort_topk(entries: impl Iterator<Item = (f32, i32)>) -> Vec<(f32, i32)> {
    let mut e: Vec<(f32, i32)> = entries.collect();
    e.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    e.truncate(TOPK);
    e
}

#[test]
fn v27_lmhead_topk32_partials_match_dense_fp32_matmul_and_sort() {
    let c = lm_case();
    let (reference, model) = lm_logits(&c);
    let chunk = c.v.div_ceil(c.nvb);
    assert_eq!(chunk, 163, "2 tiles per block: 128 + a 35-column tail");
    let mut max_rel = 0.0f32;
    for r in 0..c.b {
        let ref_row = &reference[r * c.v..(r + 1) * c.v];
        let mdl_row = &model[r * c.v..(r + 1) * c.v];
        let mut partials: Vec<(f32, i32)> = Vec::new();
        for vb in 0..c.nvb {
            let got = kernel_topk_row(mdl_row, c.v, c.nvb, vb);
            let lo = vb * chunk;
            let hi = (lo + chunk).min(c.v);
            let want = sort_topk((lo..hi).map(|n| (ref_row[n], n as i32)));
            assert_eq!(got.len(), TOPK);
            let got_ids: Vec<i32> = got.iter().map(|e| e.1).collect();
            let want_ids: Vec<i32> = want.iter().map(|e| e.1).collect();
            assert_eq!(got_ids, want_ids, "row {r} block {vb}: Top-32 ids / order");
            for (g, w) in got.iter().zip(want.iter()) {
                max_rel = max_rel.max((g.0 - w.0).abs() / w.0.abs().max(1e-3));
            }
            partials.extend(got);
        }
        // What lmhead_stoch_verify_multi_slot_v25_sm120's cursor merge sees.
        let merged = sort_topk(partials.into_iter());
        let global = sort_topk((0..c.v).map(|n| (ref_row[n], n as i32)));
        let m_ids: Vec<i32> = merged.iter().map(|e| e.1).collect();
        let g_ids: Vec<i32> = global.iter().map(|e| e.1).collect();
        assert_eq!(m_ids, g_ids, "row {r}: merged partials == global Top-32");
    }
    assert!(max_rel < 1e-5, "logit values: max rel err {max_rel}");
}

#[test]
fn v27_lmhead_topk_breaks_ties_toward_the_smaller_vocab_id_and_pads_short_slices() {
    // 300 logits drawn from 7 distinct values: many exact ties at the 32nd place.
    let mut rng = Lcg::new(5);
    let row: Vec<f32> = (0..300)
        .map(|_| (rng.next_u32() % 7) as f32 * 0.5)
        .collect();
    let got = kernel_topk_row(&row, 300, 1, 0);
    let want = sort_topk((0..300).map(|n| (row[n], n as i32)));
    assert_eq!(got, want);

    // A 20-column slice fills only 20 entries: the rest are -inf / -1.
    let got = kernel_topk_row(&row, 300, 15, 3);
    assert_eq!(
        &got[..20],
        &sort_topk((60..80).map(|n| (row[n], n as i32)))[..]
    );
    assert!(got[20..]
        .iter()
        .all(|&(v, i)| v == f32::NEG_INFINITY && i == -1));

    // NaN logits never enter.
    let mut nan_row = row.clone();
    nan_row[7] = f32::NAN;
    assert!(kernel_topk_row(&nan_row, 300, 1, 0)
        .iter()
        .all(|e| e.1 != 7));
}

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
                let av = decode_nvfp4_e2m1(nib(a[a_lane][a_reg], k % 8));
                let bv = decode_nvfp4_e2m1(nib(b[b_lane][k / 32], k % 8));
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

#[test]
fn v27_lmhead_fragments_cover_the_128_wide_vocab_tile_with_the_v26_mapping() {
    let mut rng = Lcg::new(31);
    let mut fill = |n: usize, lo: u32, span: u32| -> Vec<u8> {
        (0..n).map(|_| (lo + rng.next_u32() % span) as u8).collect()
    };
    let (sa_t, sw_t) = (fill(32 * 8, 0x28, 0x18), fill(128 * 8, 0x28, 0x18));
    let (a_t, w_t) = (fill(32 * 80, 0, 256), fill(128 * 80, 0, 256));
    let elem = |tile: &[u8], row: usize, k: usize| -> f32 {
        let byte = tile[row * 80 + k / 2];
        decode_nvfp4_e2m1(if k.is_multiple_of(2) {
            byte & 0xF
        } else {
            byte >> 4
        })
    };
    let mut covered = HashSet::new();
    for kk in 0..2 {
        for warp in 0..4 {
            for mt in 0..2 {
                for nt in 0..4 {
                    // The kernel's fragment loads for (kk, warp, mt, nt).
                    let mut a = [[0u32; 4]; 32];
                    let mut b = [[0u32; 2]; 32];
                    let mut sfa = [0u32; 32];
                    let mut sfb = [0u32; 32];
                    for lane in 0..32 {
                        let (g, tq) = (lane >> 2, lane & 3);
                        let bo = (kk << 5) + (tq << 2);
                        let r = mt * 16 + g;
                        a[lane] = [
                            rd32(&a_t, 80, r, bo),
                            rd32(&a_t, 80, r + 8, bo),
                            rd32(&a_t, 80, r, bo + 16),
                            rd32(&a_t, 80, r + 8, bo + 16),
                        ];
                        sfa[lane] = rd32(&sa_t, 8, r + ((tq & 1) << 3), kk << 2);
                        let n = warp * 32 + nt * 8 + g;
                        b[lane] = [rd32(&w_t, 80, n, bo), rd32(&w_t, 80, n, bo + 16)];
                        sfb[lane] = rd32(&sw_t, 8, n, kk << 2);
                    }
                    let d = ptx_mma_m16n8k64(&a, &b, &sfa, &sfb);
                    for (lane, regs) in d.iter().enumerate() {
                        let (g, tq) = (lane >> 2, lane & 3);
                        for (i, &got) in regs.iter().enumerate() {
                            // Epilogue: acc[mt][nt][i] -> s_tile[mt*16 + g + 8*(i/2)][col + i%2].
                            let row = mt * 16 + g + 8 * (i / 2);
                            let col = warp * 32 + nt * 8 + tq * 2 + i % 2;
                            covered.insert((kk, row, col));
                            let mut want = 0.0f64;
                            for k in kk * 64..kk * 64 + 64 {
                                let sa = decode_fp8_e4m3(sa_t[row * 8 + k / 16]);
                                let sb = decode_fp8_e4m3(sw_t[col * 8 + k / 16]);
                                want += f64::from(elem(&a_t, row, k))
                                    * f64::from(elem(&w_t, col, k))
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
    assert_eq!(
        covered.len(),
        2 * 32 * 128,
        "every (row, vocab col) exactly once"
    );
}

// ============================================================================
// V27-2 / V27-3: chunk-16 GDN prefill
// ============================================================================

const CK: usize = 16;
const D: usize = 128;

struct GdnCase {
    b: usize,
    qkv: Vec<f32>,
    a_proj: Vec<f32>,
    b_proj: Vec<f32>,
    a_log: Vec<bf16>,
    dt_bias: Vec<bf16>,
    z: Vec<f32>,
    norm_w: Vec<bf16>,
    state: Vec<bf16>,
}

fn gdn_case(b: usize) -> GdnCase {
    let to_bf = |v: Vec<f32>| v.into_iter().map(bf16::from_f32).collect::<Vec<_>>();
    GdnCase {
        b,
        qkv: rand_vec(b * 8192, 101, 1.0),
        a_proj: rand_vec(b * 32, 102, 3.0),
        b_proj: rand_vec(b * 32, 103, 3.0),
        a_log: to_bf(rand_vec(32, 104, 1.0)),
        dt_bias: to_bf(rand_vec(32, 105, 1.0)),
        z: rand_vec(b * 4096, 106, 3.0),
        norm_w: to_bf(
            rand_vec(128, 107, 0.5)
                .into_iter()
                .map(|x| 1.0 + x)
                .collect(),
        ),
        state: to_bf(rand_vec(32 * D * D, 108, 0.5)),
    }
}

fn gate_beta(c: &GdnCase, t: usize, vh: usize) -> (f32, f32) {
    let a_exp = -(c.a_log[vh].to_f32().exp());
    let xa = c.a_proj[t * 32 + vh] + c.dt_bias[vh].to_f32();
    let sp = if xa > 20.0 { xa } else { xa.exp().ln_1p() };
    (a_exp * sp, sigmoid(c.b_proj[t * 32 + vh]))
}

fn l2norm(x: &[f32]) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss + 1e-6).sqrt();
    x.iter().map(|v| v * inv).collect()
}

fn rms_gate(y: &[f64], z: &[f32], norm_w: &[bf16]) -> Vec<f64> {
    let ss: f64 = y.iter().map(|v| v * v).sum::<f64>() / 128.0;
    let inv = 1.0 / (ss + 1e-6).sqrt();
    y.iter()
        .zip(z.iter())
        .zip(norm_w.iter())
        .map(|((&yv, &zv), w)| yv * inv * f64::from(w.to_f32()) * f64::from(sigmoid(zv)))
        .collect()
}

/// Independent sequential reference (the math of `gdn_verify_pingpong_multi_slot_v25_sm120`) in
/// f64. Returns (out [B, 128] of head vh, final state [k][v]).
fn gdn_sequential(c: &GdnCase, vh: usize) -> (Vec<f64>, Vec<f64>) {
    let kh = vh / 2;
    let mut s: Vec<f64> = c.state[vh * D * D..(vh + 1) * D * D]
        .iter()
        .map(|x| f64::from(x.to_f32()))
        .collect();
    let mut out = vec![0.0f64; c.b * D];
    let norm64 = |x: &[f32]| -> Vec<f64> {
        let ss: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv = 1.0 / (ss + 1e-6).sqrt();
        x.iter().map(|&v| f64::from(v) * inv).collect()
    };
    for t in 0..c.b {
        let row = &c.qkv[t * 8192..(t + 1) * 8192];
        let q = norm64(&row[kh * D..(kh + 1) * D]);
        let k = norm64(&row[2048 + kh * D..2048 + (kh + 1) * D]);
        let v = &row[4096 + vh * D..4096 + (vh + 1) * D];
        let (g, beta) = gate_beta(c, t, vh);
        let decay = f64::from(g).exp();
        s.iter_mut().for_each(|x| *x *= decay);
        for (j, &vj) in v.iter().enumerate() {
            let pred: f64 = (0..D).map(|i| s[i * D + j] * k[i]).sum();
            let delta = f64::from(beta) * (f64::from(vj) - pred);
            for (i, &ki) in k.iter().enumerate() {
                s[i * D + j] += ki * delta;
            }
        }
        let y: Vec<f64> = (0..D)
            .map(|j| (0..D).map(|i| s[i * D + j] * q[i]).sum::<f64>() / 128f64.sqrt())
            .collect();
        let o = rms_gate(
            &y,
            &c.z[t * 4096 + vh * D..t * 4096 + (vh + 1) * D],
            &c.norm_w,
        );
        out[t * D..(t + 1) * D].copy_from_slice(&o);
    }
    (out, s)
}

/// Exact model of `gdn_prefill_tc_chunk16_prep_v27_sm120` for (chunk, vh).
struct PrepOut {
    q: Vec<f32>, // [16][128]
    k: Vec<f32>, // [16][128]
    g: [f32; CK],
    beta: [f32; CK],
    l: [[f32; CK]; CK],
    solve: [[f32; CK]; CK],
    mqk: [[f32; CK]; CK],
}

fn gdn_prep(c: &GdnCase, chunk: usize, vh: usize) -> PrepOut {
    let kh = vh / 2;
    let t0 = chunk * CK;
    let c_len = CK.min(c.b - t0);
    let mut p = PrepOut {
        q: vec![0.0; CK * D],
        k: vec![0.0; CK * D],
        g: [0.0; CK],
        beta: [0.0; CK],
        l: [[0.0; CK]; CK],
        solve: [[0.0; CK]; CK],
        mqk: [[0.0; CK]; CK],
    };
    let mut cum = 0.0f32;
    for i in 0..CK {
        if i < c_len {
            let (g, beta) = gate_beta(c, t0 + i, vh);
            cum += g;
            p.beta[i] = beta;
            let row = &c.qkv[(t0 + i) * 8192..(t0 + i + 1) * 8192];
            p.q[i * D..(i + 1) * D].copy_from_slice(&l2norm(&row[kh * D..(kh + 1) * D]));
            p.k[i * D..(i + 1) * D]
                .copy_from_slice(&l2norm(&row[2048 + kh * D..2048 + (kh + 1) * D]));
        }
        p.g[i] = cum;
    }
    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() };
    for i in 0..CK {
        for j in 0..CK {
            let e = (p.g[i] - p.g[j]).exp();
            let kk = dot(&p.k[i * D..(i + 1) * D], &p.k[j * D..(j + 1) * D]);
            let qk = dot(&p.q[i * D..(i + 1) * D], &p.k[j * D..(j + 1) * D]);
            p.l[i][j] = if j < i { p.beta[i] * e * kk } else { 0.0 };
            p.mqk[i][j] = if j <= i { e * qk } else { 0.0 };
        }
    }
    // Lane j: column j of T = (I + L)^-1, T[i][j] = -sum_{m < i} L[i][m] T[m][j].
    for j in 0..CK {
        let mut t = [0.0f32; CK];
        for i in 0..CK {
            let sum = (0..i).fold(0.0f32, |s, m| p.l[i][m].mul_add(t[m], s));
            t[i] = if i == j {
                1.0
            } else if i > j {
                -sum
            } else {
                0.0
            };
        }
        for (i, &ti) in t.iter().enumerate() {
            p.solve[i][j] = ti * p.beta[j];
        }
    }
    p
}

#[derive(Clone, Copy, PartialEq)]
enum Prec {
    /// FP32 operands (the chunk algebra alone).
    F32,
    /// Plain BF16 operands (one MMA).
    Bf16,
    /// The kernel: split BF16, al*bh + ah*bl + ah*bh.
    Bf16x3,
}

fn rbf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

/// One m16n8k16 step for one output element: acc + sum_k a[k] * b[k] (k = 16).
fn mma_step(prec: Prec, acc: f32, a: &[f32], b: &[f32]) -> f32 {
    let dot = |x: &dyn Fn(usize) -> f32, y: &dyn Fn(usize) -> f32| -> f32 {
        (0..a.len())
            .map(|i| f64::from(x(i)) * f64::from(y(i)))
            .sum::<f64>() as f32
    };
    match prec {
        Prec::F32 => acc + dot(&|i| a[i], &|i| b[i]),
        Prec::Bf16 => acc + dot(&|i| rbf(a[i]), &|i| rbf(b[i])),
        Prec::Bf16x3 => {
            let ah = |i: usize| rbf(a[i]);
            let al = |i: usize| rbf(a[i] - rbf(a[i]));
            let bh = |i: usize| rbf(b[i]);
            let bl = |i: usize| rbf(b[i] - rbf(b[i]));
            let acc = acc + dot(&al, &bh);
            let acc = acc + dot(&ah, &bl);
            acc + dot(&ah, &bh)
        }
    }
}

struct RecurOut {
    out: Vec<f32>,        // [B, 128] of head vh
    state_f32: Vec<f32>,  // [k][v] FP32 registers after the last chunk
    state_bf16: Vec<f32>, // [k][v] stored BF16
}

/// Raw (un-normalized) output of one column tile: what a `gridDim.y > 1` block with
/// `norm_w == nullptr` writes. Only the tile's columns of `y` / the state are filled.
struct RecurTile {
    y_raw: Vec<f32>,     // [B, 128] of head vh
    state_f32: Vec<f32>, // [k][v] FP32 registers after the last chunk
}

/// Exact model of one `gdn_prefill_tc_chunk16_recur_v27_sm120` block (head vh, value columns
/// `cols`) with S^T kept in FP32. Every value column runs the same per-column instruction
/// sequence whatever the tiling, so tiles compose to the untiled result bit for bit.
fn gdn_recur_cols(c: &GdnCase, vh: usize, prec: Prec, cols: std::ops::Range<usize>) -> RecurTile {
    let num_chunks = c.b.div_ceil(CK);
    let mut s: Vec<f32> = c.state[vh * D * D..(vh + 1) * D * D]
        .iter()
        .map(|x| x.to_f32())
        .collect();
    let q_scale = 1.0 / 128f32.sqrt();
    let mut y_raw = vec![0.0f32; c.b * D];
    for chunk in 0..num_chunks {
        let p = gdn_prep(c, chunk, vh);
        let t0 = chunk * CK;
        let c_len = CK.min(c.b - t0);
        let g_last = p.g[CK - 1];
        let pre: Vec<f32> = p.g.iter().map(|g| g.exp()).collect();
        let suf: Vec<f32> = p.g.iter().map(|g| (g_last - g).exp()).collect();
        let mut ds = vec![[0.0f32; CK]; D]; // Delta^T diag(suffix), [v][t]
        for v in cols.clone() {
            let s_col: Vec<f32> = (0..D).map(|k| s[k * D + v]).collect();
            let mut r = [0.0f32; CK];
            let mut qs = [0.0f32; CK];
            for t in 0..CK {
                let (mut pa, mut qa) = (0.0f32, 0.0f32);
                for ks in 0..8 {
                    let sk = &s_col[ks * 16..ks * 16 + 16];
                    pa = mma_step(prec, pa, sk, &p.k[t * D + ks * 16..t * D + ks * 16 + 16]);
                    qa = mma_step(prec, qa, sk, &p.q[t * D + ks * 16..t * D + ks * 16 + 16]);
                }
                let vv = if t < c_len {
                    c.qkv[(t0 + t) * 8192 + 4096 + vh * D + v]
                } else {
                    0.0
                };
                r[t] = vv - pre[t] * pa;
                qs[t] = qa;
            }
            let delta: [f32; CK] = std::array::from_fn(|t| mma_step(prec, 0.0, &r, &p.solve[t]));
            for t in 0..CK {
                let yv = mma_step(prec, pre[t] * qs[t], &delta, &p.mqk[t]) * q_scale;
                if t < c_len {
                    y_raw[(t0 + t) * D + v] = yv;
                }
                ds[v][t] = suf[t] * delta[t];
            }
        }
        let dec_last = g_last.exp();
        for k in 0..D {
            let k_col: Vec<f32> = (0..CK).map(|t| p.k[t * D + k]).collect();
            for v in cols.clone() {
                s[k * D + v] = mma_step(prec, s[k * D + v] * dec_last, &ds[v], &k_col);
            }
        }
    }
    RecurTile {
        y_raw,
        state_f32: s,
    }
}

/// Exact model of the `gridDim.y == 1` launch with `norm_w != nullptr`: one block per head and
/// the fused RMSNorm * norm_w * sigmoid(z) finalize.
fn gdn_recur(c: &GdnCase, vh: usize, prec: Prec) -> RecurOut {
    let tile = gdn_recur_cols(c, vh, prec, 0..D);
    let mut out = vec![0.0f32; c.b * D];
    for t in 0..c.b {
        let yt = &tile.y_raw[t * D..(t + 1) * D];
        let ss: f32 = yt.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / 128.0 + 1e-6).sqrt();
        for v in 0..D {
            let zi = c.z[t * 4096 + vh * D + v];
            out[t * D + v] = yt[v] * inv * c.norm_w[v].to_f32() * sigmoid(zi);
        }
    }
    let state_bf16 = tile.state_f32.iter().map(|&x| rbf(x)).collect();
    RecurOut {
        out,
        state_f32: tile.state_f32,
        state_bf16,
    }
}

/// Exact model of a `(32, grid_y, 1)` launch with `norm_w == nullptr`: block `blockIdx.y` owns
/// value columns `[blockIdx.y * dv_tile, (blockIdx.y + 1) * dv_tile)` and writes raw y there.
fn gdn_recur_tiled(c: &GdnCase, vh: usize, prec: Prec, grid_y: usize) -> RecurTile {
    assert_eq!(D % grid_y, 0);
    let dv_tile = D / grid_y;
    let mut y_raw = vec![0.0f32; c.b * D];
    let mut state_f32 = vec![0.0f32; D * D];
    for by in 0..grid_y {
        let cols = by * dv_tile..(by + 1) * dv_tile;
        let tile = gdn_recur_cols(c, vh, prec, cols.clone());
        for row in 0..c.b.max(D) {
            for v in cols.clone() {
                if row < c.b {
                    y_raw[row * D + v] = tile.y_raw[row * D + v];
                }
                if row < D {
                    state_f32[row * D + v] = tile.state_f32[row * D + v];
                }
            }
        }
    }
    RecurTile { y_raw, state_f32 }
}

const GDN_B: usize = 37;
const GDN_HEADS: [usize; 4] = [0, 1, 18, 31];

#[test]
fn v27_gdn_prep_solve_inverts_the_chunk_system_and_pads_the_tail_chunk() {
    let c = gdn_case(GDN_B);
    for vh in [0, 31] {
        for chunk in 0..3 {
            let p = gdn_prep(&c, chunk, vh);
            let c_len = CK.min(GDN_B - chunk * CK);
            // (I + L) solve == diag(beta) is what Delta = solve (V - prefix P) relies on.
            for i in 0..CK {
                for j in 0..CK {
                    let mut acc = p.solve[i][j];
                    for m in 0..CK {
                        acc += p.l[i][m] * p.solve[m][j];
                    }
                    let want = if i == j { p.beta[i] } else { 0.0 };
                    assert!(
                        (acc - want).abs() < 1e-5,
                        "vh{vh} c{chunk} ({i},{j}): {acc}"
                    );
                    if j > i {
                        assert_eq!(p.solve[i][j], 0.0, "lower triangular");
                        assert_eq!(p.mqk[i][j], 0.0, "causal");
                    }
                }
            }
            for i in c_len..CK {
                assert_eq!(p.g[i], p.g[c_len - 1], "G flat over the tail");
                assert_eq!(p.beta[i], 0.0);
                assert!(p.solve[i].iter().all(|&x| x == 0.0));
                assert!(p.mqk[i].iter().all(|&x| x == 0.0));
                assert!(p.k[i * D..(i + 1) * D].iter().all(|&x| x == 0.0));
                assert!((0..CK).all(|r| p.solve[r][i] == 0.0));
            }
            if chunk == 2 {
                assert_eq!(c_len, 5, "37 = 16 + 16 + 5");
            }
        }
    }
}

#[test]
fn v27_gdn_chunk16_tensor_core_recurrence_matches_the_sequential_recurrence() {
    let c = gdn_case(GDN_B);
    for vh in GDN_HEADS {
        let (ref_out, ref_state) = gdn_sequential(&c, vh);
        let got = gdn_recur(&c, vh, Prec::Bf16x3);
        let e_out = max_abs_diff(&got.out, &ref_out);
        let e_state = max_abs_diff(&got.state_f32, &ref_state);
        assert!(e_out < 1e-3, "vh{vh}: out max_abs {e_out:.3e}");
        assert!(e_state < 1e-3, "vh{vh}: FP32 state max_abs {e_state:.3e}");
        for (i, (&st, &r)) in got.state_bf16.iter().zip(ref_state.iter()).enumerate() {
            let tol = 1e-3 + r.abs() / 256.0;
            assert!(
                (f64::from(st) - r).abs() <= tol,
                "vh{vh}: stored BF16 state[{i}] = {st} vs {r}"
            );
        }
        let max_out = ref_out.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(max_out > 0.5, "the gated output is O(1): {max_out}");
    }
}

#[test]
fn v27_gdn_split_bf16_is_what_buys_the_1e3_parity() {
    let c = gdn_case(GDN_B);
    let vh = 18;
    let (ref_out, ref_state) = gdn_sequential(&c, vh);
    let err = |prec: Prec| {
        let r = gdn_recur(&c, vh, prec);
        (
            max_abs_diff(&r.out, &ref_out),
            max_abs_diff(&r.state_f32, &ref_state),
        )
    };
    let (f32_out, f32_state) = err(Prec::F32);
    let (x3_out, x3_state) = err(Prec::Bf16x3);
    let (x1_out, _) = err(Prec::Bf16);
    // The chunk algebra itself is exact to FP32 rounding.
    assert!(
        f32_out < 1e-4 && f32_state < 1e-5,
        "{f32_out:.3e} {f32_state:.3e}"
    );
    assert!(
        x3_out < 1e-3 && x3_state < 1e-4,
        "{x3_out:.3e} {x3_state:.3e}"
    );
    // Plain BF16 operands miss the 1e-3 target after RMSNorm.
    assert!(x1_out > 1e-3, "bf16x1 out err {x1_out:.3e}");
    assert!(x1_out > 10.0 * x3_out);
}

// ============================================================================
// V27-3 parallel-V column tiling: (32, gridDim.y, 1) with gridDim.y in {1, 2, 4, 8}
// ============================================================================

const GDN_GRID_Y: [usize; 4] = [1, 2, 4, 8];

#[test]
fn v27_gdn_column_tiles_reproduce_the_untiled_recurrence_bit_for_bit() {
    let c = gdn_case(GDN_B);
    for vh in GDN_HEADS {
        let full = gdn_recur_cols(&c, vh, Prec::Bf16x3, 0..D);
        for grid_y in GDN_GRID_Y {
            let tiled = gdn_recur_tiled(&c, vh, Prec::Bf16x3, grid_y);
            assert_eq!(tiled.y_raw, full.y_raw, "vh{vh} gridDim.y {grid_y}: raw y");
            assert_eq!(
                tiled.state_f32, full.state_f32,
                "vh{vh} gridDim.y {grid_y}: final state"
            );
        }
    }
}

#[test]
fn v27_gdn_column_tiled_raw_y_plus_rmsnorm_gate_matches_fused_and_sequential() {
    let c = gdn_case(GDN_B);
    for vh in GDN_HEADS {
        let (ref_out, _) = gdn_sequential(&c, vh);
        let fused = gdn_recur(&c, vh, Prec::Bf16x3);
        for grid_y in [4, 8] {
            let tiled = gdn_recur_tiled(&c, vh, Prec::Bf16x3, grid_y);
            // Second launch: gdn_rmsnorm_silu_gate_d128 over [B, 32, 128] (head vh populated).
            let mut raw = vec![0.0f32; GDN_B * 4096];
            for t in 0..GDN_B {
                raw[t * 4096 + vh * D..t * 4096 + (vh + 1) * D]
                    .copy_from_slice(&tiled.y_raw[t * D..(t + 1) * D]);
            }
            let mut gated = vec![0.0f32; GDN_B * 4096];
            qwen4_kernels::gdn_rmsnorm_silu_gate_d128_ref(&raw, &c.z, &c.norm_w, &mut gated, GDN_B)
                .unwrap();
            let got: Vec<f32> = (0..GDN_B)
                .flat_map(|t| gated[t * 4096 + vh * D..t * 4096 + (vh + 1) * D].to_vec())
                .collect();
            assert_eq!(
                got, fused.out,
                "vh{vh} gridDim.y {grid_y}: raw y + gdn_rmsnorm_silu_gate == fused (bitwise)"
            );
            let e = max_abs_diff(&got, &ref_out);
            assert!(e < 1e-3, "vh{vh} gridDim.y {grid_y}: vs sequential {e:.3e}");
        }
    }
}

#[test]
fn v27_gdn_recur_implements_the_documented_column_tile_contract() {
    let src = kernel_source(CUH);
    for doc in [
        "Grid: (32, gridDim.y, 1) with gridDim.y in {1, 2, 4, 8}",
        "dv_tile = 128 / gridDim.y",
        "norm_w == nullptr",
        "gdn_rmsnorm_silu_gate_d128",
    ] {
        assert!(src.contains(doc), "contract doc: {doc}");
    }
    let recur = &parse_kernels(&src)[2].body;
    for code in [
        "const int dv_tile = 128 / (int)gridDim.y;",
        "const int dv_off = (int)blockIdx.y * dv_tile;",
        "const bool fused_norm = norm_w != nullptr;",
        "if (vh >= 32 || B <= 0 || num_chunks <= 0 || (128 % (int)gridDim.y) != 0 || gridDim.y > 8 || (gridDim.y > 1 && fused_norm)) return;",
        "const int v_lo = dv_off + warp * 16 + g;",
        "const bool mma_warp = warp < (dv_tile >> 4);",
    ] {
        assert!(recur.contains(code), "recur body: {code}");
    }
    // Only the fused path dereferences norm_w and z; the raw path reads neither.
    let guard = recur.find("if (fused_norm) {").expect("fused-only branch");
    for read in ["norm_w + (lane << 2)", "z + o"] {
        let at = recur.find(read).unwrap_or_else(|| panic!("{read}"));
        assert!(at > guard, "{read} must sit behind `if (fused_norm)`");
    }
}
