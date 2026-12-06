//! Wave 4A-2 (Blackwell sm_120a / sm_121a) TDD for `kernels/qwen4_sm120_v28_prefill.cuh`:
//!   - source ABI checks (name, exact parameter list against the V27 kernel it replaces, launch
//!     bounds, PDL hooks, Tensor Core helper reuse, movmatrix PTX, no duplicate symbols against
//!     the including translation unit, register-only local arrays, SMEM budget),
//!   - an exact CPU model of the full-warp parallel-V GDN recurrence (each warp = 8 value
//!     columns, state as the B operand) checked against the sequential FP64 recurrence and
//!     against the V27 model, B = 37 .. 512.

use std::collections::HashSet;
use std::path::PathBuf;

use half::bf16;
use qwen4_kernels::gdn_rmsnorm_silu_gate_d128_ref;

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

// ============================================================================
// Source ABI checks
// ============================================================================

const CUH: &str = "qwen4_sm120_v28_prefill.cuh";
const BF16_MMA: &str = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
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

const EXPECTED_KERNELS: [(&str, usize, &str); 1] =
    [("gdn_prefill_tc_chunk16_recur_v28_sm120", 12, "128,2")];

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

    // Drop-in ABI: identical parameter list to the V27 recurrence.
    let v27 = find_kernel(
        &kernel_source("qwen4_sm120_v27_lmhead_gdn.cuh"),
        "gdn_prefill_tc_chunk16_recur_v27_sm120",
    );
    assert_eq!(kernels[0].params, v27.params, "V28 GDN recur == V27 ABI");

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
    assert!(base_clean.contains(BF16_MMA));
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
    assert_eq!(defined.len(), 1 + 1 + 3, "1 kernel, 1 macro, 3 helpers");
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
        "ld_bf16x2_v27",
        "split_bf16_v27",
        "split_pack_bf16x2_v27",
        "mma_bf16x3_v27",
    ] {
        assert!(cuh.contains(&format!("{helper}(")), "{helper}: reused");
        assert!(
            base.contains(&format!(" {helper}(")),
            "{helper}: not defined in the including translation unit"
        );
    }
    for mac in [
        "V27_CK 16",
        "V27_GDN_LD 136",
        "V27_GDN_TLD 24",
    ] {
        assert!(base.contains(&format!("#define {mac}")), "{mac}");
        assert!(cuh.contains(mac.split(' ').next().unwrap()));
    }

    // Zero-stack rule: per-thread arrays are fixed register tiles indexed by unrolled loops.
    let allowed = ["s_acc[8][4]", "ah[4]", "al[4]"];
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
                            ["pacc[4]", "qacc[4]", "dacc[4]"].contains(&name),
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
    assert_eq!(seen, allowed.len() + 3);
    // Only the streaming chunk loop stays rolled.
    assert_eq!(gdn.matches("#pragma unroll 1").count(), 1);

    // Static SMEM budget (<= 48 KiB, 2 CTAs / SM within the 99 KiB carve-out).
    let gdn_smem = 4 * 16 * 136 * 2 + 2 * 128 * 24 * 2 + 4 * 16 * 24 * 2 + 16 * 4;
    assert_eq!(gdn_smem, 32_832);
    assert!(gdn_smem <= 48 * 1024 && 2 * gdn_smem <= 99 * 1024);
    for doc in [
        "Static SMEM: 32,832 B",
        "Grid: (32, 4, 1) = 128 CTAs, Block: (128, 1, 1), norm_w = nullptr",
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
