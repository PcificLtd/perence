//! Wave 4A-2 (Blackwell sm_120a / sm_121a) TDD for `kernels/qwen4_sm120_v28_prefill.cuh`:
//!   - source ABI checks (names, exact parameter lists against the V27 / V26 kernels they replace,
//!     launch bounds, PDL hooks, Tensor Core helper reuse, movmatrix PTX, no duplicate symbols
//!     against the including translation unit, register-only local arrays, SMEM budgets),
//!   - exact CPU models of the three kernels checked against independent references:
//!       * the full-warp parallel-V GDN recurrence (each warp = 8 value columns, state as the B
//!         operand) against the sequential FP64 recurrence and against the V27 model, B = 37 .. 512,
//!       * the 16-query union QSA indexer (BF16 scoring, tile max, forced local blocks, radix
//!         top-512) at 16K and 32K context with planted needle blocks,
//!       * the union sparse FP8 attention against dense FP64 attention (identity selection,
//!         L <= 2048) and against both the exact sparse and the full dense reference at 16K.

use std::collections::HashSet;
use std::path::PathBuf;

use half::{bf16, f16};
use qwen4_kernels::{decode_fp8_e4m3, encode_fp8_e4m3, gdn_rmsnorm_silu_gate_d128_ref};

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

fn rel_l2(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want.iter()) {
        num += (f64::from(g) - w).powi(2);
        den += w * w;
    }
    assert!(den > 0.0, "reference is all zeros");
    (num / den).sqrt()
}

fn rbf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn rh(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

// ============================================================================
// Source ABI checks
// ============================================================================

const CUH: &str = "qwen4_sm120_v28_prefill.cuh";
const BF16_MMA: &str = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
const F16_MMA: &str = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32";
const MOVMATRIX: &str = "movmatrix.sync.aligned.m8n8.trans.b16";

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
        let params = clean[open + 1..close]
            .split(',')
            .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
            .filter(|p| !p.is_empty())
            .collect();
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

/// Every source of the translation unit that includes the V28 header before it.
fn base_sources() -> String {
    [
        "qwen4_sm120.cu",
        "qwen4_sm121.cu",
        "qwen4_sm120_prefill.cu",
        "qwen4_sm120_pro6000_dflash2.cuh",
        "qwen4_sm120_pro6000_verify.cuh",
        "qwen4_sm120_prefill_v26.cuh",
        "qwen4_sm120_v27_lmhead_gdn.cuh",
    ]
    .iter()
    .map(|f| kernel_source(f))
    .collect::<Vec<_>>()
    .concat()
}

const EXPECTED_KERNELS: [(&str, usize, &str); 3] = [
    ("gdn_prefill_tc_chunk16_recur_v28_sm120", 12, "128,2"),
    ("qsa_indexer_score_topk_union_v28_sm120", 8, "128,2"),
    (
        "full_attn_flash_fp8_qsa_union_prefill_v28_sm120",
        11,
        "128,2",
    ),
];

#[test]
fn v28_prefill_cuh_abi_launch_bounds_and_no_duplicate_symbols() {
    let src = kernel_source(CUH);
    let cuh = strip_comments(&src);
    let kernels = parse_kernels(&src);

    // Kernel set, order, parameter counts and launch bounds.
    let names: Vec<&str> = kernels.iter().map(|k| k.name.as_str()).collect();
    let expected: Vec<&str> = EXPECTED_KERNELS.iter().map(|e| e.0).collect();
    assert_eq!(names, expected, "kernel set / order");
    for (sig, &(name, params, lb)) in kernels.iter().zip(EXPECTED_KERNELS.iter()) {
        assert_eq!(sig.params.len(), params, "{name}: parameter count");
        assert_eq!(sig.launch_bounds, lb, "{name}: __launch_bounds__");
    }

    // Drop-in ABIs: identical parameter lists to the V27 recurrence and the V26 sparse prefill.
    let v27 = find_kernel(
        &kernel_source("qwen4_sm120_v27_lmhead_gdn.cuh"),
        "gdn_prefill_tc_chunk16_recur_v27_sm120",
    );
    assert_eq!(kernels[0].params, v27.params, "V28 GDN recur == V27 ABI");
    let v26 = find_kernel(
        &kernel_source("qwen4_sm120_prefill_v26.cuh"),
        "full_attn_flash_fp8_qsa_sparse_prefill_v26_sm120",
    );
    assert_eq!(kernels[2].params, v26.params, "V28 union attn == V26 ABI");
    assert_eq!(
        kernels[1].params,
        [
            "const float* __restrict__ idx_q",
            "const float* __restrict__ pooled_k_cache",
            "uint32_t* __restrict__ score_scratch",
            "int32_t* __restrict__ selected_blocks",
            "int32_t* __restrict__ num_selected",
            "int start_pos",
            "int max_blocks",
            "int B",
        ]
    );

    // PDL: wait first (after the shared declarations), trigger last, once each.
    for sig in &kernels {
        let inner = sig.body[1..sig.body.len() - 1].trim();
        let first_code = inner
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with("__shared__"))
            .expect("kernel statement");
        assert_eq!(first_code, "pdl_wait_primary();", "{}", sig.name);
        assert!(inner.ends_with("pdl_launch_dependents();"), "{}", sig.name);
        assert_eq!(inner.matches("pdl_wait_primary();").count(), 1);
        assert_eq!(inner.matches("pdl_launch_dependents();").count(), 1);
    }

    // Tensor Core paths: the PTX lives in the including TU's helpers, plus one movmatrix.
    let base = base_sources();
    let base_clean = strip_comments(&base);
    assert!(base_clean.contains(BF16_MMA) && base_clean.contains(F16_MMA));
    assert!(!cuh.contains("mma.sync"), "no MMA PTX of its own");
    assert_eq!(cuh.matches("asm volatile(").count(), 1, "only movmatrix");
    assert!(cuh.contains(MOVMATRIX));
    let gdn = &kernels[0].body;
    // P and QS (k-step loop), Delta, Y, S update (m-tile loop).
    assert_eq!(gdn.matches("mma_bf16x3_v27(").count(), 5);
    // S0 tile per k-step, R, Delta, diag(suf) Delta: accumulators become B operands in registers.
    assert_eq!(gdn.matches("acc_to_bfrag_bf16x3_v28(").count(), 4);
    assert!(
        !gdn.contains("s_y"),
        "Y leaves straight from the accumulators"
    );
    assert_eq!(
        kernels[1]
            .body
            .matches("mma_m16n8k16_bf16_v17_sm120(")
            .count(),
        1
    );
    assert!(
        kernels[2]
            .body
            .contains("mma_m16n8k16_f16_acc_v20_sm120(qf[ks][0]")
    );
    assert!(
        kernels[2]
            .body
            .contains("mma_m16n8k16_f16_v17_sm120(pa[mt][0]")
    );
    assert!(kernels[2].body.contains("sigmoid_f(gate_in[o])"));

    // Symbols: every definition is V28-namespaced, unique and absent from the including TU.
    assert!(!cuh.contains("#include"), "the .cuh includes nothing");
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
    assert_eq!(defined.len(), 3 + 3 + 5, "3 kernels, 3 macros, 5 helpers");
    let unique: HashSet<&String> = defined.iter().collect();
    assert_eq!(unique.len(), defined.len(), "duplicate definitions");
    for name in &defined {
        assert!(
            name.contains("V28") || name.contains("v28"),
            "{name}: not V28-namespaced"
        );
        assert!(!base.contains(name.as_str()), "{name}: already defined");
    }
    for helper in [
        "pdl_wait_primary",
        "pdl_launch_dependents",
        "sigmoid_f",
        "mma_m16n8k16_bf16_v17_sm120",
        "mma_m16n8k16_f16_acc_v20_sm120",
        "mma_m16n8k16_f16_v17_sm120",
        "lds_u32_v20_sm120",
        "pack_h2_v20_sm120",
        "kv_tile_st_v20_sm120",
        "ld_bf16x2_v27",
        "split_bf16_v27",
        "split_pack_bf16x2_v27",
        "mma_bf16x3_v27",
        "qsa_tile_kp_v26",
        "qsa_kv_row_v26",
        "qsa_kv_tile_ld_v26",
        "qsa_kv_scale_ld_v26",
    ] {
        assert!(cuh.contains(&format!("{helper}(")), "{helper}: reused");
        assert!(
            base.contains(&format!(" {helper}(")),
            "{helper}: not defined in the including translation unit"
        );
    }
    for mac in [
        "V20_KV_STRIDE 264",
        "V20_P_STRIDE 24",
        "V26_QSA_SEL 512",
        "V26_QSA_DENSE_LEN 2048",
        "V27_CK 16",
        "V27_GDN_LD 136",
        "V27_GDN_TLD 24",
    ] {
        assert!(base.contains(&format!("#define {mac}")), "{mac}");
        assert!(cuh.contains(mac.split(' ').next().unwrap()));
    }

    // Zero-stack rule: per-thread arrays are fixed register tiles indexed by unrolled loops.
    let allowed = [
        "s_acc[8][4]",
        "ah[4]",
        "al[4]",
        "acc[4][4]",
        "qf[16][4]",
        "o_acc[2][8][4]",
        "pa[2][4]",
        "al_lo[2]",
        "al_hi[2]",
        "pv_lo[2]",
        "pv_hi[2]",
    ];
    let mut seen = 0;
    for line in cuh.lines() {
        let t = line.trim_start();
        if t.starts_with("__shared__") || t.starts_with('#') || !t.ends_with(';') {
            continue;
        }
        for ty in ["float ", "int ", "int32_t ", "uint32_t ", "unsigned "] {
            let Some(rest) = t.strip_prefix(ty) else {
                continue;
            };
            for decl in rest.trim_end_matches(';').split(',') {
                let decl = decl.trim();
                if decl.contains('[') && !decl.contains('(') {
                    let name = decl.split('=').next().unwrap().trim();
                    if decl.contains('=') {
                        assert!(
                            ["pacc[4]", "qacc[4]", "dacc[4]", "sc[4]"].contains(&name),
                            "initialized local array `{name}`"
                        );
                    } else {
                        assert!(allowed.contains(&name), "local array `{name}`");
                    }
                    seen += 1;
                }
            }
        }
    }
    assert_eq!(seen, allowed.len() + 4);
    // Only the streaming loops stay rolled.
    for (sig, rolled) in kernels.iter().zip([1usize, 4, 2]) {
        assert_eq!(
            sig.body.matches("#pragma unroll 1").count(),
            rolled,
            "{}",
            sig.name
        );
    }

    // Static SMEM budgets (<= 48 KiB, 2 CTAs / SM within the 99 KiB carve-out).
    let gdn_smem = 4 * 16 * 136 * 2 + 2 * 128 * 24 * 2 + 4 * 16 * 24 * 2 + 16 * 4;
    let idx_smem = 64 * 136 * 2 + 256 * 4 + 2 * 4 * 4 + 2 * 4;
    let attn_smem = 16 * 264 * 2 + 32 * 24 * 2 + 32 * 24 * 4 + 32 * 4 + 3 * 16 * 4 + 3 * 32 * 4;
    assert_eq!(gdn_smem, 32_832);
    assert_eq!(idx_smem, 18_472);
    assert_eq!(attn_smem, 13_760);
    for (s, cap) in [
        (gdn_smem, 48 * 1024),
        (idx_smem, 48 * 1024),
        (attn_smem, 32 * 1024),
    ] {
        assert!(s <= cap && 2 * s <= 99 * 1024);
    }
    for doc in [
        "Static SMEM: 32,832 B",
        "Static SMEM: 18,472 B",
        "Static SMEM: 13,760 B",
        "Grid: (32, 4, 1) = 128 CTAs, Block: (128, 1, 1), norm_w = nullptr",
        "Grid: (min(ceil(B / 16), 2 * num_SMs), 1, 1) grid-striding over tiles, Block: (128, 1, 1).",
        "Grid: (2, ceil(B / 16), 4), Block: (128, 1, 1).",
        "gdn_rmsnorm_silu_gate_d128",
    ] {
        assert!(src.contains(doc), "doc: {doc}");
    }
    for code in [
        "if (vh >= 32 || B <= 0 || num_chunks <= 0 || gridDim.y != 4u || blockDim.x != 128u || norm_w != nullptr) return;",
        "const int v_col = (int)blockIdx.y * V28_GDN_DV_TILE + warp * 8 + (tq << 1);",
    ] {
        assert!(gdn.contains(code), "gdn: {code}");
    }
    assert!(!gdn.contains("z["), "raw-y path never reads z");
    let attn = &kernels[2].body;
    for code in [
        "const bool ok0 = row_live && kp0 >= 0 && kp0 <= row_pos;",
        "qsa_tile_kp_v26(sel_row, ns, tile + 1, ld_j, p_last)",
        "const int qh0 = kvh * 8 + hg * 2;",
    ] {
        assert!(attn.contains(code), "attn: {code}");
    }
    assert!(
        kernels[1]
            .body
            .contains("const int blk_lo = min(start_pos + q0, seq_len - 1) >> 2;")
    );
}

// ============================================================================
// V28-1: full-warp parallel-V GDN recurrence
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
        qkv: rand_vec(b * 8192, 201, 1.0),
        a_proj: rand_vec(b * 32, 202, 3.0),
        b_proj: rand_vec(b * 32, 203, 3.0),
        a_log: to_bf(rand_vec(32, 204, 1.0)),
        dt_bias: to_bf(rand_vec(32, 205, 1.0)),
        z: rand_vec(b * 4096, 206, 3.0),
        norm_w: to_bf(
            rand_vec(128, 207, 0.5)
                .into_iter()
                .map(|x| 1.0 + x)
                .collect(),
        ),
        state: to_bf(rand_vec(32 * D * D, 208, 0.5)),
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

/// Independent sequential FP64 recurrence. Returns (raw y [B, 128] = S^T q / sqrt(128), final
/// state [k][v]) of head vh.
fn gdn_sequential(c: &GdnCase, vh: usize) -> (Vec<f64>, Vec<f64>) {
    let kh = vh / 2;
    let mut s: Vec<f64> = c.state[vh * D * D..(vh + 1) * D * D]
        .iter()
        .map(|x| f64::from(x.to_f32()))
        .collect();
    let mut y = vec![0.0f64; c.b * D];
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
        for j in 0..D {
            y[t * D + j] = (0..D).map(|i| s[i * D + j] * q[i]).sum::<f64>() / 128f64.sqrt();
        }
    }
    (y, s)
}

/// Exact model of `gdn_prefill_tc_chunk16_prep_v27_sm120` for (chunk, vh): the ws_* inputs.
struct PrepOut {
    q: Vec<f32>, // [16][128]
    k: Vec<f32>, // [16][128]
    g: [f32; CK],
    solve: [[f32; CK]; CK],
    mqk: [[f32; CK]; CK],
}

fn gdn_prep(c: &GdnCase, chunk: usize, vh: usize) -> PrepOut {
    let kh = vh / 2;
    let t0 = chunk * CK;
    let c_len = CK.min(c.b - t0);
    let mut q = vec![0.0f32; CK * D];
    let mut k = vec![0.0f32; CK * D];
    let mut g = [0.0f32; CK];
    let mut beta = [0.0f32; CK];
    let mut cum = 0.0f32;
    for i in 0..CK {
        if i < c_len {
            let (gi, bi) = gate_beta(c, t0 + i, vh);
            cum += gi;
            beta[i] = bi;
            let row = &c.qkv[(t0 + i) * 8192..(t0 + i + 1) * 8192];
            q[i * D..(i + 1) * D].copy_from_slice(&l2norm(&row[kh * D..(kh + 1) * D]));
            k[i * D..(i + 1) * D]
                .copy_from_slice(&l2norm(&row[2048 + kh * D..2048 + (kh + 1) * D]));
        }
        g[i] = cum;
    }
    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() };
    let mut l = [[0.0f32; CK]; CK];
    let mut mqk = [[0.0f32; CK]; CK];
    for i in 0..CK {
        for j in 0..CK {
            let e = (g[i] - g[j]).exp();
            let kk = dot(&k[i * D..(i + 1) * D], &k[j * D..(j + 1) * D]);
            let qk = dot(&q[i * D..(i + 1) * D], &k[j * D..(j + 1) * D]);
            l[i][j] = if j < i { beta[i] * e * kk } else { 0.0 };
            mqk[i][j] = if j <= i { e * qk } else { 0.0 };
        }
    }
    let mut solve = [[0.0f32; CK]; CK];
    for j in 0..CK {
        let mut t = [0.0f32; CK];
        for i in 0..CK {
            let sum = (0..i).fold(0.0f32, |s, m| l[i][m].mul_add(t[m], s));
            t[i] = if i == j {
                1.0
            } else if i > j {
                -sum
            } else {
                0.0
            };
        }
        for (i, &ti) in t.iter().enumerate() {
            solve[i][j] = ti * beta[j];
        }
    }
    PrepOut {
        q,
        k,
        g,
        solve,
        mqk,
    }
}

/// A 16-element operand in split BF16: x = h + l.
struct Split {
    h: Vec<f32>,
    l: Vec<f32>,
}

fn split(x: &[f32]) -> Split {
    let h: Vec<f32> = x.iter().map(|&v| rbf(v)).collect();
    let l = x
        .iter()
        .zip(h.iter())
        .map(|(&v, &hv)| rbf(v - hv))
        .collect();
    Split { h, l }
}

fn dot64(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>() as f32
}

/// `mma_bf16x3_v27` for one output element: acc += al.bh; acc += ah.bl; acc += ah.bh.
fn mma3(acc: f32, a: &Split, b: &Split) -> f32 {
    let acc = acc + dot64(&a.l, &b.h);
    let acc = acc + dot64(&a.h, &b.l);
    acc + dot64(&a.h, &b.h)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Roles {
    /// V27: the state S^T is the A operand (warp = 16 value rows of S^T).
    V27,
    /// V28: the state S is the B operand (warp = 8 value columns = one n8 tile).
    V28,
}

/// One GEMM element with `state_side` (the operand that carries a value column) and `other`.
fn op(roles: Roles, acc: f32, state_side: &Split, other: &Split) -> f32 {
    match roles {
        Roles::V27 => mma3(acc, state_side, other),
        Roles::V28 => mma3(acc, other, state_side),
    }
}

struct RecurOut {
    y_raw: Vec<f32>,      // [B, 128] of head vh
    state_f32: Vec<f32>,  // [k][v] FP32 registers after the last chunk
    state_bf16: Vec<f32>, // [k][v] as stored
}

/// Exact model of the recurrence kernels for head vh. V28: CTA by in 0..4, warp w in 0..4 owns
/// columns 32 by + 8 w .. +7; V27: one column per accumulator row. Each column runs the same
/// instruction sequence, so the model iterates columns with the per-role operand order.
fn gdn_recur(c: &GdnCase, vh: usize, roles: Roles) -> RecurOut {
    let num_chunks = c.b.div_ceil(CK);
    let mut s: Vec<f32> = c.state[vh * D * D..(vh + 1) * D * D]
        .iter()
        .map(|x| x.to_f32())
        .collect();
    let cols: Vec<usize> = match roles {
        Roles::V27 => (0..D).collect(),
        Roles::V28 => (0..4)
            .flat_map(|by| (0..4).flat_map(move |w| (0..8).map(move |i| by * 32 + w * 8 + i)))
            .collect(),
    };
    assert_eq!(
        cols.iter().copied().collect::<HashSet<_>>().len(),
        D,
        "every value column is owned exactly once"
    );
    let q_scale = 1.0 / 128f32.sqrt();
    let mut y_raw = vec![0.0f32; c.b * D];
    for chunk in 0..num_chunks {
        let p = gdn_prep(c, chunk, vh);
        let t0 = chunk * CK;
        let c_len = CK.min(c.b - t0);
        let g_last = p.g[CK - 1];
        let pre: Vec<f32> = p.g.iter().map(|g| g.exp()).collect();
        let suf: Vec<f32> = p.g.iter().map(|g| (g_last - g).exp()).collect();
        let k_rows: Vec<Vec<Split>> = (0..CK)
            .map(|t| {
                (0..8)
                    .map(|ks| split(&p.k[t * D + ks * 16..t * D + ks * 16 + 16]))
                    .collect()
            })
            .collect();
        let q_rows: Vec<Vec<Split>> = (0..CK)
            .map(|t| {
                (0..8)
                    .map(|ks| split(&p.q[t * D + ks * 16..t * D + ks * 16 + 16]))
                    .collect()
            })
            .collect();
        let solve: Vec<Split> = (0..CK).map(|t| split(&p.solve[t])).collect();
        let mqk: Vec<Split> = (0..CK).map(|t| split(&p.mqk[t])).collect();
        let k_cols: Vec<Split> = (0..D)
            .map(|k| split(&(0..CK).map(|t| p.k[t * D + k]).collect::<Vec<_>>()))
            .collect();
        let mut ds: Vec<Split> = (0..D)
            .map(|_| Split {
                h: vec![],
                l: vec![],
            })
            .collect();
        for &v in &cols {
            let s_col: Vec<Split> = (0..8)
                .map(|ks| {
                    split(
                        &(0..16)
                            .map(|i| s[(ks * 16 + i) * D + v])
                            .collect::<Vec<_>>(),
                    )
                })
                .collect();
            let mut r = [0.0f32; CK];
            let mut qs = [0.0f32; CK];
            for t in 0..CK {
                let (mut pa, mut qa) = (0.0f32, 0.0f32);
                for ks in 0..8 {
                    pa = op(roles, pa, &s_col[ks], &k_rows[t][ks]);
                    qa = op(roles, qa, &s_col[ks], &q_rows[t][ks]);
                }
                let vv = if t < c_len {
                    c.qkv[(t0 + t) * 8192 + 4096 + vh * D + v]
                } else {
                    0.0
                };
                r[t] = vv - pre[t] * pa;
                qs[t] = qa;
            }
            let r_s = split(&r);
            let delta: Vec<f32> = (0..CK).map(|t| op(roles, 0.0, &r_s, &solve[t])).collect();
            let d_s = split(&delta);
            for t in 0..CK {
                let yv = op(roles, pre[t] * qs[t], &d_s, &mqk[t]) * q_scale;
                if t < c_len {
                    y_raw[(t0 + t) * D + v] = yv;
                }
            }
            ds[v] = split(&(0..CK).map(|t| suf[t] * delta[t]).collect::<Vec<_>>());
        }
        let dec_last = g_last.exp();
        for (k, k_col) in k_cols.iter().enumerate() {
            for &v in &cols {
                s[k * D + v] = op(roles, s[k * D + v] * dec_last, &ds[v], k_col);
            }
        }
    }
    let state_bf16 = s.iter().map(|&x| rbf(x)).collect();
    RecurOut {
        y_raw,
        state_f32: s,
        state_bf16,
    }
}

/// The caller's second launch (`gdn_rmsnorm_silu_gate_d128`) on head vh of raw y.
fn gate_head(c: &GdnCase, vh: usize, y_raw: &[f32]) -> Vec<f32> {
    let mut raw = vec![0.0f32; c.b * 4096];
    for t in 0..c.b {
        raw[t * 4096 + vh * D..t * 4096 + (vh + 1) * D].copy_from_slice(&y_raw[t * D..(t + 1) * D]);
    }
    let mut gated = vec![0.0f32; c.b * 4096];
    gdn_rmsnorm_silu_gate_d128_ref(&raw, &c.z, &c.norm_w, &mut gated, c.b).unwrap();
    (0..c.b)
        .flat_map(|t| gated[t * 4096 + vh * D..t * 4096 + (vh + 1) * D].to_vec())
        .collect()
}

fn gate_head_ref(c: &GdnCase, vh: usize, y: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; c.b * D];
    for t in 0..c.b {
        let yt = &y[t * D..(t + 1) * D];
        let ss: f64 = yt.iter().map(|v| v * v).sum::<f64>() / 128.0;
        let inv = 1.0 / (ss + 1e-6).sqrt();
        for v in 0..D {
            let zv = c.z[t * 4096 + vh * D + v];
            out[t * D + v] = yt[v] * inv * f64::from(c.norm_w[v].to_f32()) * f64::from(sigmoid(zv));
        }
    }
    out
}

/// The m16n8k16 fragment identity the V28 recurrence relies on: an FP32 accumulator tile packed
/// to 16-bit pairs and passed through movmatrix.trans is the B fragment of the same matrix.
fn movmatrix_maps_accumulators_to_b_fragments() {
    // X[r][c] = 100 r + c, a 16 x 8 tile.
    let x = |r: usize, c: usize| (100 * r + c) as u32;
    for half in 0..2 {
        // Source: lane l holds the pair (X[8 half + g][2tq], X[8 half + g][2tq + 1]).
        let src: Vec<(u32, u32)> = (0..32)
            .map(|l| {
                (
                    x(8 * half + l / 4, 2 * (l % 4)),
                    x(8 * half + l / 4, 2 * (l % 4) + 1),
                )
            })
            .collect();
        // movmatrix.trans: lane l receives row l / 4, cols 2 (l % 4) .. +1 of the transpose,
        // i.e. element (r, c) of the transpose comes from source element (c, r).
        let elem = |r: usize, c: usize| -> u32 {
            let p = src[r * 4 + c / 2];
            if c.is_multiple_of(2) { p.0 } else { p.1 }
        };
        for l in 0..32 {
            let (g, tq) = (l / 4, l % 4);
            let got = (elem(2 * tq, g), elem(2 * tq + 1, g));
            // B fragment (k = rows of X): b0 = X[2tq..2tq+1][g], b1 = X[2tq+8..2tq+9][g].
            let want = (x(8 * half + 2 * tq, g), x(8 * half + 2 * tq + 1, g));
            assert_eq!(got, want, "half {half} lane {l}");
        }
    }
}

#[test]
fn v28_gdn_recur_full_warp_4tile_matches_sequential_fp32_across_chunks() {
    movmatrix_maps_accumulators_to_b_fragments();
    // 64 / 256 / 512 = whole chunks, 37 = 2 chunks + 5-token tail, 250 = 15 chunks + 10-token tail.
    for (b, heads) in [
        (37usize, &[0usize, 31][..]),
        (64, &[0, 31][..]),
        (250, &[17][..]),
        (256, &[1][..]),
        (512, &[30][..]),
    ] {
        let c = gdn_case(b);
        assert_eq!(b % CK == 0, ![37, 250].contains(&b));
        for &vh in heads {
            let (ref_y, ref_state) = gdn_sequential(&c, vh);
            let v28 = gdn_recur(&c, vh, Roles::V28);
            let e_y = rel_l2(&v28.y_raw, &ref_y);
            let e_state = rel_l2(&v28.state_f32, &ref_state);
            let e_bf16 = rel_l2(&v28.state_bf16, &ref_state);
            let e_gated = rel_l2(
                &gate_head(&c, vh, &v28.y_raw),
                &gate_head_ref(&c, vh, &ref_y),
            );
            assert!(e_y < 2e-3, "B{b} vh{vh}: raw y rel_l2 {e_y:.3e}");
            assert!(e_gated < 2e-3, "B{b} vh{vh}: gated rel_l2 {e_gated:.3e}");
            assert!(
                e_state < 2e-3,
                "B{b} vh{vh}: FP32 state rel_l2 {e_state:.3e}"
            );
            assert!(
                e_bf16 < 4e-3,
                "B{b} vh{vh}: stored BF16 state rel_l2 {e_bf16:.3e}"
            );

            // Same chunk algebra as V27 with only the operand roles swapped.
            let v27 = gdn_recur(&c, vh, Roles::V27);
            let d_y = rel_l2(
                &v28.y_raw,
                &v27.y_raw.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
            );
            let d_s = rel_l2(
                &v28.state_f32,
                &v27.state_f32
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect::<Vec<_>>(),
            );
            assert!(
                d_y < 2e-3 && d_s < 2e-3,
                "B{b} vh{vh}: vs V27 {d_y:.3e} {d_s:.3e}"
            );
            // Rows past B are never written.
            assert_eq!(v28.y_raw.len(), b * D);
        }
    }
}

// ============================================================================
// V28-2: 16-query union QSA indexer
// ============================================================================

const QT: usize = 16;
const QSA_SEL: usize = 512;
const QSA_DENSE_LEN: usize = 2048;

struct IdxCase {
    b: usize,
    start_pos: usize,
    max_blocks: usize,
    idx_q: Vec<f32>,  // [B, 4, 128]
    pooled: Vec<f32>, // [max_blocks, 128]
}

struct TileSel {
    sel: Vec<i32>,
    num: usize,
    nb: usize,
    blk_lo: usize,
    p_last: usize,
}

/// Exact model of `qsa_indexer_score_topk_union_v28_sm120` for query tile qt: BF16 operands,
/// FP32 accumulation per 16-wide k-step, relu-sum over the 4 heads, max over live queries,
/// forced local blocks, then the kernel's 8-bit radix top-512.
fn union_indexer_tile(c: &IdxCase, qb: &[f32], pb: &[f32], qt: usize) -> TileSel {
    let q0 = qt * QT;
    let q_len = QT.min(c.b - q0);
    let p_last = c.start_pos + q0 + q_len - 1;
    let seq_len = (p_last + 1).min(c.max_blocks * 4).max(1);
    let nb = seq_len.div_ceil(4);
    if seq_len <= QSA_DENSE_LEN {
        let sel = (0..QSA_SEL)
            .map(|j| if j < nb { j as i32 } else { -1 })
            .collect();
        return TileSel {
            sel,
            num: nb,
            nb,
            blk_lo: 0,
            p_last,
        };
    }
    let blk_lo = (c.start_pos + q0).min(seq_len - 1) / 4;
    let mut keys = vec![0u32; nb];
    for (blk, key) in keys.iter_mut().enumerate().take(blk_lo) {
        let kr = &pb[blk * 128..(blk + 1) * 128];
        let mut m = 0.0f32;
        for qi in 0..q_len {
            let mut s = 0.0f32;
            for h in 0..4 {
                let qr = &qb[((q0 + qi) * 4 + h) * 128..((q0 + qi) * 4 + h + 1) * 128];
                let mut acc = 0.0f32;
                for ks in 0..8 {
                    acc += dot64(&qr[ks * 16..ks * 16 + 16], &kr[ks * 16..ks * 16 + 16]);
                }
                s += acc.max(0.0);
            }
            m = m.max(s);
        }
        *key = (m + 0.0).to_bits();
    }
    for key in keys.iter_mut().skip(blk_lo) {
        *key = 1e9f32.to_bits();
    }
    let sel_blocks = radix_top512(&keys);
    assert_eq!(
        sel_blocks,
        sort_top512(&keys),
        "radix select == sort definition"
    );
    let mut sel = vec![-1i32; QSA_SEL];
    for (j, &blk) in sel_blocks.iter().enumerate() {
        sel[j] = blk as i32;
    }
    TileSel {
        sel,
        num: QSA_SEL,
        nb,
        blk_lo,
        p_last,
    }
}

/// The kernel's four MSB-first 8-bit radix passes plus the ordered take.
fn radix_top512(keys: &[u32]) -> Vec<usize> {
    let (mut prefix, mut mask, mut remaining) = (0u32, 0u32, QSA_SEL as i64);
    for shift in [24u32, 16, 8, 0] {
        let mut hist = [0i64; 256];
        for &k in keys {
            if k & mask == prefix {
                hist[((k >> shift) & 255) as usize] += 1;
            }
        }
        let (mut cum, mut digit) = (0i64, 255usize);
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
    let mut run_eq = 0i64;
    let mut out = Vec::new();
    for (blk, &k) in keys.iter().enumerate() {
        let eq = k == prefix;
        if k > prefix || (eq && run_eq < remaining) {
            out.push(blk);
        }
        if eq {
            run_eq += 1;
        }
    }
    out
}

/// Top-512 by (key desc, block asc), returned in ascending block order.
fn sort_top512(keys: &[u32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..keys.len()).collect();
    idx.sort_by(|&a, &b| keys[b].cmp(&keys[a]).then(a.cmp(&b)));
    let mut top: Vec<usize> = idx.into_iter().take(QSA_SEL).collect();
    top.sort_unstable();
    top
}

fn bf16_round(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| rbf(x)).collect()
}

/// Sets pooled key `blk` to `gain` x the sum of query row q's four indexer heads.
fn plant_needle(c: &mut IdxCase, blk: usize, q: usize, gain: f32) {
    for d in 0..128 {
        let s: f32 = (0..4).map(|h| c.idx_q[(q * 4 + h) * 128 + d]).sum();
        c.pooled[blk * 128 + d] = gain * s;
    }
}

fn check_tile(t: &TileSel, local_from: usize, needles: &[usize], what: &str) {
    let live: Vec<i32> = t.sel[..t.num].to_vec();
    assert!(
        live.windows(2).all(|w| w[0] < w[1]),
        "{what}: ascending, unique"
    );
    assert!(
        t.sel[t.num..].iter().all(|&s| s == -1),
        "{what}: -1 padding"
    );
    for &blk in &live {
        assert!(
            blk >= 0 && (blk as usize) < t.nb,
            "{what}: block {blk} in range"
        );
        assert!(
            4 * blk as usize <= t.p_last,
            "{what}: block {blk} starts in the future"
        );
    }
    let set: HashSet<i32> = live.iter().copied().collect();
    for blk in local_from..t.nb {
        assert!(
            set.contains(&(blk as i32)),
            "{what}: local block {blk} missing"
        );
    }
    for &n in needles {
        assert!(
            set.contains(&(n as i32)),
            "{what}: needle block {n} missing"
        );
    }
}

#[test]
fn v28_qsa_union_indexer_preserves_local_blocks_and_causal_mask_at_16k_and_32k() {
    let max_blocks = 8192; // 32K tokens
    // (start_pos, B): straddles 16K with a 3-row tail; ends at 32,767 from an unaligned start;
    // crosses the L = 2048 identity boundary inside the batch.
    for (case_id, &(start_pos, b)) in [(16_384usize - 29, 35usize), (32_768 - 37, 37), (2_000, 64)]
        .iter()
        .enumerate()
    {
        let mut c = IdxCase {
            b,
            start_pos,
            max_blocks,
            idx_q: rand_vec(b * 512, 300 + case_id as u64, 1.0),
            pooled: rand_vec(max_blocks * 128, 310 + case_id as u64, 0.25),
        };
        let num_tiles = b.div_ceil(QT);
        // Needles, each aligned with ONE query of its tile: blocks far in the past.
        let mut needles: Vec<Vec<usize>> = vec![Vec::new(); num_tiles];
        for (qt, tile_needles) in needles.iter_mut().enumerate() {
            let q_len = QT.min(b - qt * QT);
            if c.start_pos + qt * QT + q_len <= QSA_DENSE_LEN {
                continue;
            }
            // Strictly before the tile's first own block, so visible to every query of the tile.
            let blk_lo = (c.start_pos + qt * QT) / 4;
            for (i, &blk) in [7 + 3 * qt, 333 + 101 * qt, 1_234 + 17 * qt]
                .iter()
                .enumerate()
            {
                let blk = blk % blk_lo;
                let q = qt * QT + (5 * i + 3) % q_len;
                plant_needle(&mut c, blk, q, 2.0);
                tile_needles.push(blk);
            }
        }
        // A needle after the batch's last position is never selected (causal).
        // (The 32K case ends at the cache's last block, so it has no future block to plant.)
        let future = (start_pos + b + 64) / 4;
        if future < max_blocks {
            plant_needle(&mut c, future, b - 1, 4.0);
        }
        let qb = bf16_round(&c.idx_q);
        let pb = bf16_round(&c.pooled);
        for (qt, tile_needles) in needles.iter().enumerate() {
            let t = union_indexer_tile(&c, &qb, &pb, qt);
            let what = format!("start {start_pos} tile {qt}");
            let q0 = qt * QT;
            let q_len = QT.min(b - q0);
            assert_eq!(t.p_last, start_pos + q0 + q_len - 1, "{what}");
            if t.p_last < QSA_DENSE_LEN {
                assert_eq!(t.num, t.nb, "{what}: identity count");
                assert!((0..t.nb).all(|j| t.sel[j] == j as i32), "{what}: identity");
                check_tile(&t, 0, &[], &what);
                continue;
            }
            assert_eq!(t.num, QSA_SEL, "{what}");
            assert_eq!(t.blk_lo, (start_pos + q0) / 4, "{what}: first local block");
            assert!(
                t.nb - t.blk_lo <= 5,
                "{what}: 16 positions span <= 5 blocks"
            );
            check_tile(&t, t.blk_lo, tile_needles, &what);
            assert!(
                !t.sel.contains(&(future as i32)),
                "{what}: future needle selected"
            );
            // Every query of the tile has its own block and all earlier positions of that block.
            for qi in 0..q_len {
                let blk = (start_pos + q0 + qi) / 4;
                assert!(t.sel.contains(&(blk as i32)), "{what}: q{qi} own block");
            }
        }
        // The selection table shrinks 16x: one row per tile.
        assert_eq!(num_tiles, b.div_ceil(16));
    }
}

// ============================================================================
// V28-3: block-union sparse FP8 attention
// ============================================================================

struct AttnCase {
    b: usize,
    start_pos: usize,
    q_rot: Vec<f32>, // [B, 16, 256]
    gate: Vec<f32>,  // [B, 16, 256]
    k8: Vec<u8>,     // [max_seq, 2, 256]
    ks: Vec<f32>,    // [max_seq, 2]
    v8: Vec<u8>,
    vs: Vec<f32>,
}

fn quantize_rows(x: &[f32], rows: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q = vec![0u8; rows * 256];
    let mut s = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &x[r * 256..(r + 1) * 256];
        let amax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = if amax > 0.0 { amax / 448.0 } else { 1.0 };
        s[r] = scale;
        for d in 0..256 {
            q[r * 256 + d] = encode_fp8_e4m3(row[d] / scale);
        }
    }
    (q, s)
}

fn attn_case(
    b: usize,
    start_pos: usize,
    max_seq: usize,
    seed: u64,
) -> (AttnCase, Vec<f32>, Vec<f32>) {
    let q_rot: Vec<f32> = rand_vec(b * 16 * 256, seed, 1.0)
        .iter()
        .map(|v| v / 16.0)
        .collect();
    let k = rand_vec(max_seq * 512, seed + 1, 1.0);
    let v = rand_vec(max_seq * 512, seed + 2, 1.0);
    let c = AttnCase {
        b,
        start_pos,
        q_rot,
        gate: rand_vec(b * 16 * 256, seed + 3, 2.0),
        k8: Vec::new(),
        ks: Vec::new(),
        v8: Vec::new(),
        vs: Vec::new(),
    };
    (c, k, v)
}

fn finish_case(c: &mut AttnCase, k: &[f32], v: &[f32], max_seq: usize) {
    let (k8, ks) = quantize_rows(k, max_seq * 2);
    let (v8, vs) = quantize_rows(v, max_seq * 2);
    c.k8 = k8;
    c.ks = ks;
    c.v8 = v8;
    c.vs = vs;
}

fn kv_pos_of(sel: &[i32], ns: usize, tile: usize, j: usize, p_last: usize) -> i64 {
    let si = tile * 4 + j / 4;
    if si >= ns || sel[si] < 0 {
        return -1;
    }
    let kp = sel[si] as usize * 4 + j % 4;
    if kp <= p_last { kp as i64 } else { -1 }
}

/// Exact model of one `full_attn_flash_fp8_qsa_union_prefill_v28_sm120` CTA (kvh, qt, hg).
fn union_attn_cta(
    c: &AttnCase,
    sel: &[i32],
    ns: usize,
    kvh: usize,
    qt: usize,
    hg: usize,
    out: &mut [f32],
) {
    let q0 = qt * QT;
    let q_len = QT.min(c.b - q0);
    let p_last = c.start_pos + q0 + q_len - 1;
    let ns = ns.min(QSA_SEL);
    let qh0 = kvh * 8 + hg * 2;
    let mut q16 = vec![[0.0f32; 256]; 32];
    let mut qsc = [1.0f32; 32];
    for m in 0..32 {
        let (hl, qi) = (m / 16, m % 16);
        if qi >= q_len {
            continue;
        }
        let src = &c.q_rot[((q0 + qi) * 16 + qh0 + hl) * 256..][..256];
        let qmax = src.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let inv = if qmax > 16384.0 { 16384.0 / qmax } else { 1.0 };
        qsc[m] = if qmax > 16384.0 { qmax / 16384.0 } else { 1.0 };
        for d in 0..256 {
            q16[m][d] = rh(src[d] * inv);
        }
    }
    let mut m_max = [-3.402_823_5e38f32; 32];
    let mut l_sum = [0.0f32; 32];
    let mut o = vec![[0.0f32; 256]; 32];
    for tile in 0..ns.div_ceil(4) {
        let kp: Vec<i64> = (0..16)
            .map(|j| kv_pos_of(sel, ns, tile, j, p_last))
            .collect();
        let row_of = |j: usize| (kp[j] as usize * 2 + kvh) * 256;
        let k16: Vec<Vec<f32>> = (0..16)
            .map(|j| {
                (0..256)
                    .map(|d| {
                        if kp[j] >= 0 {
                            decode_fp8_e4m3(c.k8[row_of(j) + d])
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        // V transposed: vt[d][j].
        let vt: Vec<Vec<f32>> = (0..256)
            .map(|d| {
                (0..16)
                    .map(|j| {
                        if kp[j] >= 0 {
                            decode_fp8_e4m3(c.v8[row_of(j) + d])
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        let ksc: Vec<f32> = (0..16)
            .map(|j| {
                if kp[j] >= 0 {
                    c.ks[kp[j] as usize * 2 + kvh]
                } else {
                    0.0
                }
            })
            .collect();
        let vsc: Vec<f32> = (0..16)
            .map(|j| {
                if kp[j] >= 0 {
                    c.vs[kp[j] as usize * 2 + kvh]
                } else {
                    0.0
                }
            })
            .collect();
        for m in 0..32 {
            let qi = m % 16;
            let live = qi < q_len;
            let row_pos = (c.start_pos + q0 + qi) as i64;
            let ok: Vec<bool> = (0..16)
                .map(|j| live && kp[j] >= 0 && kp[j] <= row_pos)
                .collect();
            let s: Vec<f32> = (0..16)
                .map(|j| dot64(&q16[m], &k16[j]) * qsc[m] * ksc[j])
                .collect();
            let any = ok.iter().any(|&x| x);
            let row_max = (0..16)
                .map(|j| if ok[j] { s[j] } else { -3.402_823_5e38 })
                .fold(-3.402_823_5e38f32, f32::max);
            let new_m = if l_sum[m] > 0.0 {
                m_max[m].max(row_max)
            } else {
                row_max
            };
            let alpha_raw = if l_sum[m] > 0.0 {
                (m_max[m] - new_m).exp()
            } else {
                0.0
            };
            let p: Vec<f32> = (0..16)
                .map(|j| if ok[j] { (s[j] - new_m).exp() } else { 0.0 })
                .collect();
            let part = |g: usize| (p[4 * g] + p[4 * g + 1]) + (p[4 * g + 2] + p[4 * g + 3]);
            let tile_l = (part(0) + part(1)) + (part(2) + part(3));
            let pv: Vec<f32> = (0..16).map(|j| p[j] * vsc[j]).collect();
            let pv_max = pv.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let inv_pv = if pv_max > 0.0 { 1.0 / pv_max } else { 0.0 };
            let (mut alpha, mut pvs, mut ph) = (1.0f32, 0.0f32, [0.0f32; 16]);
            if any {
                alpha = alpha_raw;
                pvs = pv_max;
                l_sum[m] = l_sum[m] * alpha_raw + tile_l;
                m_max[m] = new_m;
                for j in 0..16 {
                    ph[j] = rh(pv[j] * inv_pv);
                }
            }
            for (od, col) in o[m].iter_mut().zip(vt.iter()) {
                *od = dot64(&ph, col).mul_add(pvs, *od * alpha);
            }
        }
    }
    for m in 0..32 {
        let (hl, qi) = (m / 16, m % 16);
        if qi >= q_len {
            continue;
        }
        let l_den = l_sum[m].max(1e-6);
        let base = ((q0 + qi) * 16 + qh0 + hl) * 256;
        for d in 0..256 {
            out[base + d] = (o[m][d] / l_den) * sigmoid(c.gate[base + d]);
        }
    }
}

/// FP64 gated attention of row (q, qh) over the key positions `keys` (all <= q_pos).
fn ref_attn_row(c: &AttnCase, q: usize, qh: usize, keys: &[usize]) -> Vec<f64> {
    let kvh = qh / 8;
    let qv = &c.q_rot[(q * 16 + qh) * 256..][..256];
    let s: Vec<f64> = keys
        .iter()
        .map(|&kp| {
            let row = (kp * 2 + kvh) * 256;
            let sc = f64::from(c.ks[kp * 2 + kvh]);
            (0..256)
                .map(|d| f64::from(qv[d]) * f64::from(decode_fp8_e4m3(c.k8[row + d])) * sc)
                .sum()
        })
        .collect();
    let mx = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
    let den: f64 = w.iter().sum();
    let mut o = vec![0.0f64; 256];
    for (wi, &kp) in w.iter().zip(keys.iter()) {
        let row = (kp * 2 + kvh) * 256;
        let sc = f64::from(c.vs[kp * 2 + kvh]);
        for (d, od) in o.iter_mut().enumerate() {
            *od += wi / den * f64::from(decode_fp8_e4m3(c.v8[row + d])) * sc;
        }
    }
    let base = (q * 16 + qh) * 256;
    (0..256)
        .map(|d| o[d] * f64::from(sigmoid(c.gate[base + d])))
        .collect()
}

fn selected_keys(t: &TileSel, q_pos: usize) -> Vec<usize> {
    t.sel[..t.num]
        .iter()
        .flat_map(|&blk| (0..4).map(move |i| blk as usize * 4 + i))
        .filter(|&kp| kp <= q_pos)
        .collect()
}

#[test]
fn v28_qsa_union_sparse_attn_matches_dense_when_all_blocks_selected_and_preserves_causal_mask() {
    // --- L <= 2048: the union selection is the identity, so sparse == dense causal attention.
    let (b, start_pos, max_seq) = (45usize, 301usize, 512usize);
    let (mut c, mut k, mut v) = attn_case(b, start_pos, max_seq, 400);
    finish_case(&mut c, &k, &v, max_seq);
    let idx = IdxCase {
        b,
        start_pos,
        max_blocks: max_seq / 4,
        idx_q: vec![0.0; b * 512],
        pooled: vec![0.0; max_seq * 32],
    };
    let num_tiles = b.div_ceil(QT);
    let tiles: Vec<TileSel> = (0..num_tiles)
        .map(|qt| union_indexer_tile(&idx, &idx.idx_q, &idx.pooled, qt))
        .collect();
    let run_all = |c: &AttnCase, tiles: &[TileSel]| -> Vec<f32> {
        let mut out = vec![0.0f32; b * 16 * 256];
        for (qt, t) in tiles.iter().enumerate() {
            for kvh in 0..2 {
                for hg in 0..4 {
                    union_attn_cta(c, &t.sel, t.num, kvh, qt, hg, &mut out);
                }
            }
        }
        out
    };
    let got = run_all(&c, &tiles);
    let mut want = vec![0.0f64; b * 16 * 256];
    for q in 0..b {
        let keys: Vec<usize> = (0..=start_pos + q).collect();
        for qh in 0..16 {
            want[(q * 16 + qh) * 256..][..256].copy_from_slice(&ref_attn_row(&c, q, qh, &keys));
        }
    }
    let e = rel_l2(&got, &want);
    assert!(e < 2e-3, "identity selection vs dense FP64: rel_l2 {e:.3e}");

    // --- Per-query causal mask inside the tile's shared local blocks: rewriting every token
    // after query 0 of tile 1 leaves its output bit-identical and changes the tile's last query.
    let q_first = QT;
    let q_lastq = 2 * QT - 1;
    for p in start_pos + q_first + 1..max_seq {
        for i in 0..512 {
            k[p * 512 + i] = -k[p * 512 + i] * 1.7;
            v[p * 512 + i] = v[p * 512 + i] * 0.3 + 0.5;
        }
    }
    let mut c2 = AttnCase {
        b,
        start_pos,
        q_rot: c.q_rot.clone(),
        gate: c.gate.clone(),
        k8: Vec::new(),
        ks: Vec::new(),
        v8: Vec::new(),
        vs: Vec::new(),
    };
    finish_case(&mut c2, &k, &v, max_seq);
    let got2 = run_all(&c2, &tiles);
    let row = |o: &[f32], q: usize| o[q * 4096..(q + 1) * 4096].to_vec();
    assert_eq!(
        row(&got, q_first),
        row(&got2, q_first),
        "future tokens leaked into q{q_first}"
    );
    assert_ne!(
        row(&got, q_lastq),
        row(&got2, q_lastq),
        "q{q_lastq} sees those tokens"
    );
    // Tile 1's forced local block range includes positions after q_first's own.
    assert!(
        (start_pos + q_first) % 4 != 3,
        "q_first shares its block with later tokens"
    );

    // --- 16K needle: the indexer's union keeps blocks planted for single queries, and the union
    // sparse attention matches the exact sparse reference and (needles dominating) dense.
    let (b, max_seq) = (16usize, 16_384usize);
    let start_pos = max_seq - b;
    let mut idx = IdxCase {
        b,
        start_pos,
        max_blocks: max_seq / 4,
        idx_q: rand_vec(b * 512, 410, 1.0),
        pooled: rand_vec(max_seq * 32, 411, 0.25),
    };
    let needle_blocks = [37usize, 1_500, 3_333];
    for (i, &blk) in needle_blocks.iter().enumerate() {
        plant_needle(&mut idx, blk, [2, 9, 15][i], 2.0);
    }
    let t = union_indexer_tile(&idx, &bf16_round(&idx.idx_q), &bf16_round(&idx.pooled), 0);
    assert_eq!(t.num, QSA_SEL);
    check_tile(&t, t.blk_lo, &needle_blocks, "16K tile");

    let (mut c, mut k, v) = attn_case(b, start_pos, max_seq, 420);
    // Heads 0 and 1 (CTA kvh 0, hg 0) of every query share direction u; the needle tokens' keys
    // (KV head 0) are 32 u, a score of ~16 against ~0 elsewhere.
    let u: Vec<f32> = rand_vec(256, 421, 1.0)
        .iter()
        .map(|x| if *x >= 0.0 { 1.0 / 16.0 } else { -1.0 / 16.0 })
        .collect();
    for q in 0..b {
        for qh in 0..2 {
            let row = &mut c.q_rot[(q * 16 + qh) * 256..][..256];
            for (x, &ud) in row.iter_mut().zip(u.iter()) {
                *x = 0.5 * ud + 0.05 * *x;
            }
        }
    }
    for &blk in &needle_blocks {
        for p in blk * 4..blk * 4 + 4 {
            for d in 0..256 {
                k[p * 512 + d] = 32.0 * u[d] + 0.01 * k[p * 512 + d];
            }
        }
    }
    finish_case(&mut c, &k, &v, max_seq);
    let mut got = vec![0.0f32; b * 16 * 256];
    union_attn_cta(&c, &t.sel, t.num, 0, 0, 0, &mut got);
    let mut got_rows = Vec::new();
    let mut want_sparse = Vec::new();
    let mut want_dense = Vec::new();
    for q in 0..b {
        let q_pos = start_pos + q;
        let sparse_keys = selected_keys(&t, q_pos);
        assert!(sparse_keys.iter().all(|&kp| kp <= q_pos));
        let dense_keys: Vec<usize> = (0..=q_pos).collect();
        for qh in 0..2 {
            got_rows.extend_from_slice(&got[(q * 16 + qh) * 256..][..256]);
            want_sparse.extend(ref_attn_row(&c, q, qh, &sparse_keys));
            want_dense.extend(ref_attn_row(&c, q, qh, &dense_keys));
        }
    }
    let e_sparse = rel_l2(&got_rows, &want_sparse);
    let e_dense = rel_l2(&got_rows, &want_dense);
    assert!(e_sparse < 2e-3, "16K union vs exact sparse: {e_sparse:.3e}");
    assert!(e_dense < 2e-3, "16K needle union vs dense: {e_dense:.3e}");
}
