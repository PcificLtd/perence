//! Wave 4A (Blackwell sm_120a / sm_121a) TDD for `kernels/qwen4_sm120_v28_decode.cuh`:
//!   - source ABI checks (names, parameter counts, launch bounds, PDL hooks, reuse of the
//!     `v9p_mma_m16n8k16_bf16` / `v9p_mma_m16n8k16_f16` PTX wrappers, no duplicate symbols against
//!     the including translation unit, register-only local arrays, SMEM budgets, grid formulas),
//!   - exact CPU models of the four kernels checked against independent references:
//!       * the BF16-activation NVFP4 Tensor Core GEMM against an FP64 matmul on the unrounded FP32
//!         activations, with SwiGLU spikes of +-120,000 (which overflow FP16) and M up to 2,048
//!         (past the old M <= 1,024 cap of `nvfp4_gemm_per_tok_scale_prefill_v13_sm120`),
//!       * the 16-row MoE tile plan for balanced, skewed and sparse routings (exact coverage of every
//!         routed row, tile_len in 1..=16, no gaps, no overlaps, grid bound),
//!       * gate_up + SwiGLU + down + the deterministic 8-slot reduce against an FP64 reference.
//!
//! The MoE models are dimension-generic so the FP64 reference stays fast in debug builds; the
//! kernel's fixed Qwen4 sizes (hidden 2,048, intermediate 512) are pinned by the source checks.

use std::collections::HashSet;
use std::path::PathBuf;

use half::{bf16, f16};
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
        self.next_u32() as usize % n
    }
}

fn bf16_round(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn f16_round(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rel_l2(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let (num, den) = actual
        .iter()
        .zip(expected.iter())
        .fold((0.0f64, 0.0f64), |(n, d), (&a, &e)| {
            (n + (f64::from(a) - e).powi(2), d + e * e)
        });
    (num / den.max(1e-300)).sqrt()
}

/// Row-major NVFP4 matrix `[rows, cols]` in the engine layout: packed `[rows, cols / 2]`
/// (element 2j in bits 3..0, element 2j + 1 in bits 7..4) and UE4M3 scales `[rows, cols / 16]`.
struct Nvfp4Mat {
    rows: usize,
    cols: usize,
    packed: Vec<u8>,
    scales: Vec<u8>,
    /// e2m1 * ue4m3 per element (no tensor scale), decoded from `packed` / `scales`.
    deq: Vec<f32>,
}

impl Nvfp4Mat {
    fn quantize(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols);
        assert_eq!(cols % 16, 0);
        let mut packed = vec![0u8; rows * cols / 2];
        let mut scales = vec![0u8; rows * cols / 16];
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
        let deq = (0..rows * cols)
            .map(|i| {
                let byte = packed[i / 2];
                let nib = if i.is_multiple_of(2) {
                    byte & 0xF
                } else {
                    byte >> 4
                };
                decode_nvfp4_e2m1(nib) * decode_fp8_e4m3(scales[i / 16])
            })
            .collect();
        Self {
            rows,
            cols,
            packed,
            scales,
            deq,
        }
    }

    fn random(rows: usize, cols: usize, seed: u64, scale: f32) -> Self {
        let mut rng = Lcg::new(seed);
        let w: Vec<f32> = (0..rows * cols).map(|_| rng.sym(scale)).collect();
        Self::quantize(&w, rows, cols)
    }

    fn row(&self, r: usize) -> &[f32] {
        &self.deq[r * self.cols..(r + 1) * self.cols]
    }
}

// ============================================================================
// Source ABI checks
// ============================================================================

const CUH: &str = "qwen4_sm120_v28_decode.cuh";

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

const EXPECTED_KERNELS: [(&str, usize, &str); 4] = [
    ("nvfp4_gemm_bf16_tc_v28_sm120", 8, "128,4"),
    ("moe_plan_tiles_m16_v28_sm120", 6, "256,1"),
    ("moe_nvfp4_gate_up_swiglu_w4a16_v28_sm120", 13, "128,4"),
    ("moe_nvfp4_down_w4a16_v28_sm120", 11, "128,4"),
];

const BF16_MMA: &str = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
const F16_MMA: &str = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32";

/// Every source that precedes the V28 header in the `qwen4_sm120.cu` translation unit.
fn base_sources() -> String {
    [
        kernel_source("qwen4_sm120.cu"),
        kernel_source("qwen4_sm121.cu"),
        kernel_source("qwen4_sm120_prefill.cu"),
        kernel_source("qwen4_sm120_pro6000_dflash2.cuh"),
        kernel_source("qwen4_sm120_pro6000_verify.cuh"),
        kernel_source("qwen4_sm120_prefill_v26.cuh"),
        kernel_source("qwen4_sm120_v27_lmhead_gdn.cuh"),
    ]
    .concat()
}

/// Body of the `__device__` function `name` in `src` (comments stripped).
fn device_fn_body(src: &str, name: &str) -> String {
    let clean = strip_comments(src);
    let pos = clean
        .find(&format!(" {name}("))
        .unwrap_or_else(|| panic!("{name} not found"));
    let open = clean[pos..].find('{').unwrap() + pos;
    let close = matching_close(clean.as_bytes(), open, b'{', b'}');
    clean[open..=close].to_string()
}

#[test]
fn v28_decode_cuh_abi_launch_bounds_and_no_duplicate_symbols() {
    let src = kernel_source(CUH);
    let cuh = strip_comments(&src);
    let kernels = parse_kernels(&src);

    // --- Exact kernel set, order, argument counts and launch bounds.
    let names: Vec<&str> = kernels.iter().map(|k| k.name.as_str()).collect();
    let expected: Vec<&str> = EXPECTED_KERNELS.iter().map(|e| e.0).collect();
    assert_eq!(names, expected, "kernel set / order");
    for (sig, &(name, params, lb)) in kernels.iter().zip(EXPECTED_KERNELS.iter()) {
        assert_eq!(sig.params, params, "{name}: parameter count");
        assert_eq!(sig.launch_bounds, lb, "{name}: __launch_bounds__");
    }

    // --- PDL: wait first (after the shared declarations), trigger last, exactly once each.
    for sig in &kernels {
        let inner = sig.body[1..sig.body.len() - 1].trim();
        let first_code = inner
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with("__shared__"))
            .expect("kernel statement");
        assert_eq!(first_code, "pdl_wait_primary();", "{}", sig.name);
        assert!(inner.ends_with("pdl_launch_dependents();"), "{}", sig.name);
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

    // --- Tensor Core paths: the BF16 / FP16 m16n8k16 PTX lives in the V9 wrappers.
    assert!(!cuh.contains("asm"), "no inline PTX of its own");
    let prefill = kernel_source("qwen4_sm120_prefill.cu");
    assert!(device_fn_body(&prefill, "v9p_mma_m16n8k16_bf16").contains(BF16_MMA));
    assert!(device_fn_body(&prefill, "v9p_mma_m16n8k16_f16").contains(F16_MMA));

    let gemm = &kernels[0];
    // 2 M-tiles x 2 N-tiles per BK = 16 step, BF16 operands only (no FP16 activation path,
    // no per-token power-of-two rescale, no M cap).
    assert_eq!(gemm.body.matches("v9p_mma_m16n8k16_bf16(").count(), 2);
    assert!(!gemm.body.contains("v9p_mma_m16n8k16_f16("));
    assert!(!gemm.body.contains("__half"));
    assert!(!gemm.body.contains("1024"), "no M <= 1024 cap");
    assert!(!gemm.body.contains("frexpf"));
    assert!(
        gemm.body.contains("__floats2bfloat162_rn(v.x, v.y)"),
        "F32 -> BF16 on SMEM store"
    );
    assert!(
        gemm.body.contains("* tensor_scale"),
        "tensor scale once in the epilogue"
    );
    assert!(gemm.body.contains("(K & 63) != 0") && gemm.body.contains("(N & 15) != 0"));
    assert!(
        gemm.body.contains("min(n_glob, N - 1)"),
        "N tail rows clamp to a valid row"
    );

    let plan = &kernels[1];
    assert!(plan.body.contains("+ V28_MOE_BM - 1) / V28_MOE_BM"));
    for out in ["tile_expert[", "tile_start[", "tile_len[", "num_tiles[0]"] {
        assert!(plan.body.contains(out), "plan writes {out}");
    }
    assert!(plan.body.contains("__shfl_up_sync"), "warp inclusive scan");

    let gate_up = &kernels[2];
    let down = &kernels[3];
    for (sig, mma, n) in [
        (gate_up, "v9p_mma_m16n8k16_f16(", 2),
        (down, "v9p_mma_m16n8k16_bf16(", 1),
    ] {
        // One M tile (mt = 0) per CTA: one call per unrolled N-tile (gate + up for gate_up).
        assert_eq!(sig.body.matches(mma).count(), n, "{}", sig.name);
        assert!(
            sig.body.contains("if (t >= num_tiles[0]) return;"),
            "{}",
            sig.name
        );
        for p in ["tile_expert[t]", "tile_start[t]", "tile_len[t]"] {
            assert!(sig.body.contains(p), "{}: {p}", sig.name);
        }
        // Tiles are spread across CTAs: no serial per-expert tile loop, no active-expert list.
        assert!(!sig.body.contains("t0 +="), "{}", sig.name);
        assert!(!sig.body.contains("active_experts"), "{}", sig.name);
        assert!(
            sig.body.contains("v9p_cp_async_ca_16_evict_first("),
            "{}",
            sig.name
        );
        assert!(
            sig.body.contains("v9p_cp_async_ca_4_evict_first("),
            "{}",
            sig.name
        );
        assert!(sig.body.contains("v9p_cp_async_wait<1>()"), "{}", sig.name);
    }
    assert!(
        gate_up
            .body
            .contains("silu_f(acc_g[nt][0] * gts) * (acc_u[nt][0] * uts)")
    );
    assert!(
        gate_up
            .body
            .contains("constexpr int NUM_K_TILES = 2048 / 64;")
    );
    assert!(
        gate_up.body.contains("* 512 + col0"),
        "mid_out_bf [B * 8, 512]"
    );
    assert!(down.body.contains("topk_weights[id] * dts"));
    assert!(down.body.contains("constexpr int NUM_K_TILES = 512 / 64;"));
    assert!(
        down.body.contains("* 2048 + col0"),
        "slot_out_bf [B * 8, 2048]"
    );

    // --- No symbol of the including translation unit is redefined.
    let base = base_sources();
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
    assert_eq!(defined.len(), 4 + 3 + 3, "4 kernels, 3 macros, 3 helpers");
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
        "silu_f",
        "decode_fp4x2_to_bf16x2_sm120",
        "v9p_decode_fp4x2_to_h2",
        "v9p_fp8_to_half",
        "v9p_pack_bf2_u32",
        "v9p_pack_h2_u32",
        "v9p_mma_m16n8k16_bf16",
        "v9p_mma_m16n8k16_f16",
        "v9p_cp_async_ca_16",
        "v9p_cp_async_ca_16_evict_first",
        "v9p_cp_async_ca_4_evict_first",
        "v9p_cp_async_commit",
        "v9p_make_evict_first_policy",
    ] {
        assert!(cuh.contains(&format!("{helper}(")), "{helper}: reused");
        assert!(
            base.contains(&format!(" {helper}(")),
            "{helper}: not defined in the including translation unit"
        );
    }

    // --- Zero-stack rule: per-thread arrays are fixed-size register tiles indexed only by fully
    // unrolled loops.
    let allowed = [
        "acc[2][2][4]",
        "xr[4]",
        "acc_g[2][4]",
        "acc_u[2][4]",
        "acc[2][4]",
    ];
    let mut seen = HashSet::new();
    for line in cuh.lines() {
        let t = line.trim_start();
        if t.starts_with("__shared__") || t.starts_with('#') || !t.ends_with(';') {
            continue;
        }
        for ty in [
            "float ",
            "float4 ",
            "int ",
            "int32_t ",
            "uint32_t ",
            "uint8_t ",
        ] {
            let Some(rest) = t.strip_prefix(ty) else {
                continue;
            };
            for decl in rest.trim_end_matches(';').split(',') {
                let decl = decl.trim();
                if decl.contains('[') && !decl.contains('=') && !decl.contains('(') {
                    assert!(allowed.contains(&decl), "local array `{decl}`");
                    seen.insert(decl.to_string());
                }
            }
        }
    }
    assert_eq!(seen.len(), allowed.len(), "every register tile declared");
    for sig in kernels
        .iter()
        .filter(|k| k.name != "moe_plan_tiles_m16_v28_sm120")
    {
        assert_eq!(
            sig.body.matches("#pragma unroll 1").count(),
            1,
            "{}: K loop",
            sig.name
        );
    }

    // --- Static SMEM budgets (<= 48 KiB per CTA, 4 CTAs per SM at __launch_bounds__(128, 4)).
    let gemm_smem = 2 * 32 * 72 * 2 + 2 * 64 * 48 + 2 * 64 * 4;
    let plan_smem = 8 * 4;
    let gate_up_smem = 2 * 16 * 72 * 2 + 2 * (2 * 64 * 48) + 2 * (2 * 64 * 4) + 2 * 16 * 4;
    let down_smem = 2 * 16 * 72 * 2 + 2 * 64 * 48 + 2 * 64 * 4 + 2 * 16 * 4;
    assert_eq!(gemm_smem, 15_872);
    assert_eq!(plan_smem, 32);
    assert_eq!(gate_up_smem, 18_048);
    assert_eq!(down_smem, 11_392);
    for s in [gemm_smem, gate_up_smem, down_smem] {
        assert!(s <= 48 * 1024);
        assert!(4 * s <= 99 * 1024, "4 CTAs per SM");
    }
    for s in [
        "Static SMEM: 15,872 B",
        "Static SMEM: 32 B",
        "Static SMEM: 18,048 B",
        "Static SMEM: 11,392 B",
        "#define V28_X_LD 72",
        "#define V28_W_LD 48",
        "#define V28_MOE_BM 16",
        "Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: (128, 1, 1)",
        "Grid: (1, 1, 1), Block: (256, 1, 1)",
        "Grid: (8, max_tiles, 1), Block: (128, 1, 1)",
        "Grid: (32, max_tiles, 1), Block: (128, 1, 1)",
        "max_tiles = (8 * B + 15 * min(256, 8 * B) + 15) / 16",
    ] {
        assert!(src.contains(s), "missing `{s}`");
    }
}

fn banks_distinct(words: &[usize]) -> bool {
    let banks: HashSet<usize> = words.iter().map(|w| w % 32).collect();
    banks.len() == words.len()
}

#[test]
fn v28_smem_padding_keeps_fragment_loads_bank_conflict_free() {
    let lanes = || (0..32usize).map(|l| (l >> 2, l & 3));
    // A fragments: 32-bit loads [g (+8)][k_off + 2t (+8)], 16-bit stride 72 = 36 words.
    for k_off in [0usize, 16, 32, 48] {
        for extra in [0usize, 8] {
            let words: Vec<usize> = lanes()
                .map(|(g, t)| g * 36 + (k_off + extra) / 2 + t)
                .collect();
            assert!(banks_distinct(&words), "A k_off {k_off} +{extra}");
        }
    }
    // Stride 64 halves (32 words) would put all 8 rows in the same bank group.
    let words: Vec<usize> = lanes().map(|(g, t)| g * 32 + t).collect();
    assert!(!banks_distinct(&words));
    // B fragments: byte loads [8 nt + g][8 kb + t (+4)], 48-byte rows. The 4 quad lanes read
    // the same word (broadcast); the 8 rows hit 8 distinct banks.
    for kb in 0..4usize {
        let rows: Vec<usize> = (0..8usize).map(|g| (g * 48 + 8 * kb) / 4).collect();
        assert!(banks_distinct(&rows), "B kb {kb}");
    }
}

// ============================================================================
// V28-1: BF16-activation NVFP4 Tensor Core GEMM (shared_down_proj)
// ============================================================================

const GEMM_BM: usize = 32;
const GEMM_BN: usize = 64;
const GEMM_BK: usize = 64;

/// Exact model of `nvfp4_gemm_bf16_tc_v28_sm120`. CTA (bx, by) covers rows 32 by .. +31 and
/// columns 64 bx .. +63; warp w owns columns 16 w .. +15 (2 n8 tiles) over 2 m16 tiles (the
/// second skipped when the CTA has <= 16 valid rows). X is rounded to BF16 on the SMEM store,
/// the e2m1 * ue4m3 weight is exact in BF16, every m16n8k16 step adds a 16-product FP32 partial,
/// and the FP32 accumulator is multiplied by `tensor_scale` once.
fn gemm_bf16_tc_model(w: &Nvfp4Mat, ts: f32, x: &[f32], m: usize) -> Vec<f32> {
    let (n, k) = (w.rows, w.cols);
    assert_eq!(k % GEMM_BK, 0);
    assert_eq!(n % 16, 0);
    let xb: Vec<f32> = x.iter().map(|&v| bf16_round(v)).collect();
    let mut y = vec![f32::NAN; m * n];
    for by in 0..m.div_ceil(GEMM_BM) {
        let m_blk = by * GEMM_BM;
        let m_tiles = if m_blk + 16 < m { 2 } else { 1 };
        for bx in 0..n.div_ceil(GEMM_BN) {
            for warp in 0..4 {
                for mt in 0..m_tiles {
                    for col in 0..16 {
                        let n_glob = bx * GEMM_BN + warp * 16 + col;
                        let wr = w.row(n_glob.min(n - 1));
                        for r in 0..16 {
                            let m_glob = m_blk + mt * 16 + r;
                            let mut acc = 0.0f32;
                            if m_glob < m {
                                let xr = &xb[m_glob * k..(m_glob + 1) * k];
                                for (xs, ws) in xr.chunks_exact(16).zip(wr.chunks_exact(16)) {
                                    let partial: f32 = xs
                                        .iter()
                                        .zip(ws.iter())
                                        .map(|(&a, &b)| a * bf16_round(b))
                                        .sum();
                                    acc += partial;
                                }
                            }
                            if m_glob < m && n_glob < n {
                                y[m_glob * n + n_glob] = acc * ts;
                            }
                        }
                    }
                }
            }
        }
    }
    y
}

fn gemm_f64_reference(w: &Nvfp4Mat, ts: f32, x: &[f32], m: usize) -> Vec<f64> {
    let (n, k) = (w.rows, w.cols);
    let mut y = vec![0.0f64; m * n];
    for (r, yr) in y.chunks_exact_mut(n).enumerate() {
        let xr = &x[r * k..(r + 1) * k];
        for (c, out) in yr.iter_mut().enumerate() {
            let dot: f64 = xr
                .iter()
                .zip(w.row(c).iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            *out = dot * f64::from(ts);
        }
    }
    y
}

/// SwiGLU-like activations with +-120,000 spikes in ~1 of 64 elements (and a full spike row).
fn spiky_activations(m: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    let mut x: Vec<f32> = (0..m * k).map(|_| rng.sym(4.0)).collect();
    for (i, v) in x.iter_mut().enumerate() {
        if rng.below(64) == 0 {
            *v = if i % 2 == 0 { 120_000.0 } else { -120_000.0 };
        }
    }
    if m > 3 {
        for v in &mut x[3 * k..4 * k] {
            *v = 100_000.0 + rng.sym(20_000.0);
        }
    }
    x
}

#[test]
fn v28_shared_down_bf16_tc_handles_swiglu_spikes_above_65504_and_m2048() {
    // FP16 cannot carry these activations at all; BF16 keeps them within 2^-9 relative.
    assert!(f16::from_f32(120_000.0).to_f32().is_infinite());
    assert!(f16::from_f32(-100_000.0).to_f32().is_infinite());
    assert!(((bf16_round(120_000.0) - 120_000.0) / 120_000.0).abs() < 1.0 / 256.0);
    // e2m1 * ue4m3 products have <= 6 significant bits: exact in BF16 (8-bit significand).
    for nib in 0..16u8 {
        for sc in 0..0x7Eu8 {
            let p = decode_nvfp4_e2m1(nib) * decode_fp8_e4m3(sc);
            assert_eq!(bf16_round(p), p, "nib {nib:#x} scale {sc:#x}");
        }
    }

    let k = 512;
    let ts = 0.03125f32 * 1.37;
    let w_full = Nvfp4Mat::random(2048, k, 0x005E_EDD0, 1.0);
    // Large-M cases use the first 256 output rows (4 column blocks) to keep the FP64 reference
    // fast; they exercise grid.y up to 64 CTA rows, past the old M <= 1024 cap.
    let w_narrow = Nvfp4Mat {
        rows: 256,
        cols: k,
        packed: w_full.packed[..256 * k / 2].to_vec(),
        scales: w_full.scales[..256 * k / 16].to_vec(),
        deq: w_full.deq[..256 * k].to_vec(),
    };
    for (m, w) in [
        (1usize, &w_full),
        (17, &w_full),
        (120, &w_full),
        (256, &w_full),
        (1025, &w_narrow),
        (2048, &w_narrow),
    ] {
        let x = spiky_activations(m, k, 900 + m as u64);
        let model = gemm_bf16_tc_model(w, ts, &x, m);
        let reference = gemm_f64_reference(w, ts, &x, m);
        assert!(
            model.iter().all(|v| v.is_finite()),
            "M = {m}: NaN / Inf in the output (or an unwritten element)"
        );
        let err = rel_l2(&model, &reference);
        assert!(err < 1e-2, "M = {m}: rel_l2 {err}");
        // The BF16 path is far tighter than the 1e-2 budget (2^-9 rounding of X only).
        assert!(err < 4e-3, "M = {m}: rel_l2 {err}");
        let grid = (w.rows.div_ceil(GEMM_BN), m.div_ceil(GEMM_BM));
        assert_eq!(grid, (w.rows / 64, m.div_ceil(32)));
    }
    // Launch geometry quoted in the header: M = 256 -> 256 CTAs, M = 2048 -> 2048 CTAs at N = 2048.
    assert_eq!(2048usize.div_ceil(64) * 256usize.div_ceil(32), 256);
    assert_eq!(2048usize.div_ceil(64) * 2048usize.div_ceil(32), 2048);
}

#[test]
fn v28_shared_down_bf16_tc_masks_n_tails_and_small_m() {
    // N = 80 (N % 64 != 0): the second column block has 16 real columns; the clamped rows must
    // never be stored. K = 64 is a single k-tile.
    let w = Nvfp4Mat::random(80, 64, 77, 2.0);
    for m in [1usize, 16, 33] {
        let x = spiky_activations(m, 64, 78 + m as u64);
        let model = gemm_bf16_tc_model(&w, 0.5, &x, m);
        assert!(
            model.iter().all(|v| v.is_finite()),
            "M = {m}: unwritten element"
        );
        assert!(rel_l2(&model, &gemm_f64_reference(&w, 0.5, &x, m)) < 4e-3);
    }
}

// ============================================================================
// V28-2: 16-row MoE tile plan
// ============================================================================

const NUM_EXPERTS: usize = 256;
const TOPK: usize = 8;
const MOE_BM: usize = 16;

/// Distinct top-8 experts per token. `hot` > 0 draws from experts 0..hot with probability 3/4.
fn route(b: usize, seed: u64, pool: usize, hot: usize) -> Vec<i32> {
    let mut rng = Lcg::new(seed);
    let mut ids = Vec::with_capacity(b * TOPK);
    for _ in 0..b {
        let mut picked: Vec<i32> = Vec::with_capacity(TOPK);
        while picked.len() < TOPK {
            let e = if hot > 0 && rng.below(4) != 0 {
                rng.below(hot)
            } else {
                rng.below(pool)
            } as i32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        ids.extend(picked);
    }
    ids
}

struct Grouping {
    counts: Vec<i32>,
    offsets: Vec<i32>,
    /// tok * 8 + slot, grouped by expert, ascending within an expert.
    sorted_tok_slot: Vec<i32>,
}

fn group_experts(topk_ids: &[i32]) -> Grouping {
    let mut counts = vec![0i32; NUM_EXPERTS];
    for &e in topk_ids {
        counts[e as usize] += 1;
    }
    let mut offsets = vec![0i32; NUM_EXPERTS + 1];
    for e in 0..NUM_EXPERTS {
        offsets[e + 1] = offsets[e] + counts[e];
    }
    let mut cursor = offsets.clone();
    let mut sorted_tok_slot = vec![0i32; topk_ids.len()];
    for (ts, &e) in topk_ids.iter().enumerate() {
        sorted_tok_slot[cursor[e as usize] as usize] = ts as i32;
        cursor[e as usize] += 1;
    }
    Grouping {
        counts,
        offsets,
        sorted_tok_slot,
    }
}

/// Upper bound on the plan's tile count: sum_e ceil(c_e / 16) <= (8B + 15 A + 15) / 16 with
/// A = active experts <= min(256, 8B). The MoE GEMMs launch gridDim.y = max_tiles.
fn max_tiles(b: usize) -> usize {
    (8 * b + 15 * NUM_EXPERTS.min(8 * b)).div_ceil(16)
}

struct TilePlan {
    tile_expert: Vec<i32>,
    tile_start: Vec<i32>,
    tile_len: Vec<i32>,
    num_tiles: i32,
}

/// Exact model of `moe_plan_tiles_m16_v28_sm120`: thread e computes its 16-row tile count, a
/// block-wide exclusive scan gives its first tile, and it writes its tiles in order. Entries past
/// num_tiles stay untouched (-1 here).
fn plan_tiles_m16(counts: &[i32], offsets: &[i32], capacity: usize) -> TilePlan {
    let mut plan = TilePlan {
        tile_expert: vec![-1; capacity],
        tile_start: vec![-1; capacity],
        tile_len: vec![-1; capacity],
        num_tiles: 0,
    };
    let tiles: Vec<i32> = counts
        .iter()
        .map(|&c| (c + MOE_BM as i32 - 1) / MOE_BM as i32)
        .collect();
    let mut base = 0i32;
    for e in 0..NUM_EXPERTS {
        for j in 0..tiles[e] {
            let t = (base + j) as usize;
            plan.tile_expert[t] = e as i32;
            plan.tile_start[t] = offsets[e] + j * MOE_BM as i32;
            plan.tile_len[t] = (counts[e] - j * MOE_BM as i32).min(MOE_BM as i32);
        }
        base += tiles[e];
    }
    plan.num_tiles = base;
    plan
}

#[test]
fn v28_moe_plan_tiles_m16_covers_balanced_skewed_and_sparse_routing() {
    for b in [32usize, 64, 128, 256, 384] {
        let routings = [
            ("balanced", route(b, 10 + b as u64, NUM_EXPERTS, 0)),
            ("skewed", route(b, 20 + b as u64, NUM_EXPERTS, 12)),
            ("sparse", route(b, 30 + b as u64, 16, 0)),
        ];
        for (label, ids) in routings {
            let g = group_experts(&ids);
            let cap = max_tiles(b);
            let plan = plan_tiles_m16(&g.counts, &g.offsets, cap);
            let nt = plan.num_tiles as usize;
            assert!(nt <= cap, "{label} B = {b}: {nt} tiles > grid bound {cap}");

            // Every routed row [0, 8B) of sorted_tok_slot is covered exactly once, by a tile of
            // the expert that owns it.
            let mut covered = vec![0u8; b * TOPK];
            let mut prev_end = 0i32;
            for t in 0..nt {
                let (e, s, l) = (
                    plan.tile_expert[t] as usize,
                    plan.tile_start[t],
                    plan.tile_len[t],
                );
                assert!(
                    (1..=MOE_BM as i32).contains(&l),
                    "{label} B = {b}: tile_len {l}"
                );
                assert_eq!(s, prev_end, "{label} B = {b}: gap / overlap at tile {t}");
                assert!(
                    s >= g.offsets[e] && s + l <= g.offsets[e + 1],
                    "{label}: tile outside expert"
                );
                for row in s..s + l {
                    covered[row as usize] += 1;
                }
                prev_end = s + l;
            }
            assert_eq!(prev_end as usize, b * TOPK, "{label} B = {b}: total routes");
            assert!(covered.iter().all(|&c| c == 1), "{label} B = {b}: coverage");
            assert!(plan.tile_expert[nt..].iter().all(|&e| e == -1));
            // Only the last tile of an expert may be partial.
            for t in 1..nt {
                if plan.tile_expert[t] == plan.tile_expert[t - 1] {
                    assert_eq!(plan.tile_len[t - 1], MOE_BM as i32);
                }
            }

            // 16-row tiles never pad more MMA rows than V9's 32-row tiles.
            let pad16: i32 = (0..nt).map(|t| MOE_BM as i32 - plan.tile_len[t]).sum();
            let pad32: i32 = g.counts.iter().map(|&c| (c + 31) / 32 * 32 - c).sum();
            assert!(pad16 <= pad32, "{label} B = {b}");
        }
    }

    // C = 32 verify (B = 256, mean 8 routes / expert): V9 computes 32 rows per active expert,
    // the 16-row plan halves the padded MMA work for the balanced routing.
    let g = group_experts(&route(256, 10 + 256, NUM_EXPERTS, 0));
    let plan = plan_tiles_m16(&g.counts, &g.offsets, max_tiles(256));
    let rows16 = plan.num_tiles as usize * 16;
    let rows32: usize = g
        .counts
        .iter()
        .map(|&c| (c as usize).div_ceil(32) * 32)
        .sum();
    assert!(
        rows16 * 10 <= rows32 * 6,
        "rows16 {rows16} vs rows32 {rows32}"
    );
}

// ============================================================================
// V28-3/4: W4A16 routed MoE gate_up + SwiGLU, down, deterministic 8-slot reduce
// ============================================================================

const MOE_BN: usize = 64;

struct Expert {
    gate: Nvfp4Mat, // [inter, hidden]
    up: Nvfp4Mat,   // [inter, hidden]
    down: Nvfp4Mat, // [hidden, inter]
    gts: f32,
    uts: f32,
    dts: f32,
}

struct MoeCase {
    b: usize,
    hidden: usize,
    inter: usize,
    x_f16: Vec<f32>, // [B, hidden], FP16-representable
    topk_w: Vec<f32>,
    experts: Vec<Option<Expert>>,
    group: Grouping,
    shared_out: Vec<f32>,
    shared_gate: Vec<f32>,
}

fn moe_case(b: usize, hidden: usize, inter: usize, seed: u64) -> MoeCase {
    let ids = route(b, seed, NUM_EXPERTS, 24);
    let group = group_experts(&ids);
    let mut rng = Lcg::new(seed ^ 0xABCD);
    let x_f16: Vec<f32> = (0..b * hidden).map(|_| f16_round(rng.sym(3.0))).collect();
    let mut topk_w = Vec::with_capacity(b * TOPK);
    for _ in 0..b {
        let raw: Vec<f32> = (0..TOPK).map(|_| 0.05 + rng.sym(1.0).abs()).collect();
        let s: f32 = raw.iter().sum();
        topk_w.extend(raw.iter().map(|v| v / s));
    }
    let experts = (0..NUM_EXPERTS)
        .map(|e| {
            (group.counts[e] > 0).then(|| {
                let s = seed * 1000 + e as u64 * 7;
                Expert {
                    gate: Nvfp4Mat::random(inter, hidden, s + 1, 0.4),
                    up: Nvfp4Mat::random(inter, hidden, s + 2, 0.4),
                    down: Nvfp4Mat::random(hidden, inter, s + 3, 0.4),
                    gts: 0.11 + 0.001 * e as f32,
                    uts: 0.09,
                    dts: 0.21,
                }
            })
        })
        .collect();
    let shared_out: Vec<f32> = (0..b * hidden).map(|_| rng.sym(1.0)).collect();
    let shared_gate: Vec<f32> = (0..b).map(|_| rng.sym(2.0)).collect();
    MoeCase {
        b,
        hidden,
        inter,
        x_f16,
        topk_w,
        experts,
        group,
        shared_out,
        shared_gate,
    }
}

/// k16 FP32 partials (one m16n8k16 step each) accumulated in FP32.
fn mma_dot(a: &[f32], w: &[f32]) -> f32 {
    a.chunks_exact(16)
        .zip(w.chunks_exact(16))
        .fold(0.0f32, |acc, (x, y)| {
            acc + x.iter().zip(y.iter()).map(|(&p, &q)| p * q).sum::<f32>()
        })
}

/// Exact model of `moe_nvfp4_gate_up_swiglu_w4a16_v28_sm120` over gridDim = (inter / 64,
/// max_tiles): CTA (bx, t) handles rows tile_start[t] .. + tile_len[t] of sorted_tok_slot and
/// columns 64 bx .. +63. FP16 X, e2m1 * ue4m3 weights (exact in FP16), FP32 MMA accumulation,
/// FP32 SwiGLU, BF16 store. Returns mid_out [B * 8, inter] and the per-row write count.
fn gate_up_model(c: &MoeCase, plan: &TilePlan, grid_y: usize) -> (Vec<f32>, Vec<u32>) {
    let mut mid = vec![0.0f32; c.b * TOPK * c.inter];
    let mut writes = vec![0u32; c.b * TOPK * c.inter];
    for t in 0..grid_y {
        if t >= plan.num_tiles as usize {
            continue; // `if (t >= num_tiles[0]) return;`
        }
        let ex = c.experts[plan.tile_expert[t] as usize].as_ref().unwrap();
        for bx in 0..c.inter / MOE_BN {
            for r in 0..plan.tile_len[t] as usize {
                let ts = c.group.sorted_tok_slot[plan.tile_start[t] as usize + r] as usize;
                let tok = ts >> 3;
                let xr = &c.x_f16[tok * c.hidden..(tok + 1) * c.hidden];
                for n in bx * MOE_BN..(bx + 1) * MOE_BN {
                    let g = mma_dot(xr, ex.gate.row(n));
                    let u = mma_dot(xr, ex.up.row(n));
                    mid[ts * c.inter + n] = bf16_round(silu(g * ex.gts) * (u * ex.uts));
                    writes[ts * c.inter + n] += 1;
                }
            }
        }
    }
    (mid, writes)
}

/// Exact model of `moe_nvfp4_down_w4a16_v28_sm120` over gridDim = (hidden / 64, max_tiles):
/// BF16 mid, e2m1 * ue4m3 weights (exact in BF16), FP32 MMA accumulation, multiplied by
/// topk_weights[ts] * down_ts[e], BF16 store to slot_out [B * 8, hidden].
fn down_model(c: &MoeCase, plan: &TilePlan, grid_y: usize, mid: &[f32]) -> (Vec<f32>, Vec<u32>) {
    let mut slot_out = vec![0.0f32; c.b * TOPK * c.hidden];
    let mut writes = vec![0u32; c.b * TOPK * c.hidden];
    for t in 0..grid_y.min(plan.num_tiles as usize) {
        let ex = c.experts[plan.tile_expert[t] as usize].as_ref().unwrap();
        for bx in 0..c.hidden / MOE_BN {
            for r in 0..plan.tile_len[t] as usize {
                let ts = c.group.sorted_tok_slot[plan.tile_start[t] as usize + r] as usize;
                let rw = c.topk_w[ts] * ex.dts;
                let mr = &mid[ts * c.inter..(ts + 1) * c.inter];
                for n in bx * MOE_BN..(bx + 1) * MOE_BN {
                    slot_out[ts * c.hidden + n] = bf16_round(mma_dot(mr, ex.down.row(n)) * rw);
                    writes[ts * c.hidden + n] += 1;
                }
            }
        }
    }
    (slot_out, writes)
}

/// Exact model of `moe_reduce_8slots_shared_sm120`: shared term first, then slots 0..7 in order.
fn reduce_model(c: &MoeCase, slot_out: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; c.b * c.hidden];
    for b in 0..c.b {
        let gate = sigmoid(c.shared_gate[b]);
        for col in 0..c.hidden {
            let mut sum = gate * c.shared_out[b * c.hidden + col];
            for slot in 0..TOPK {
                sum += slot_out[(b * TOPK + slot) * c.hidden + col];
            }
            out[b * c.hidden + col] = sum;
        }
    }
    out
}

/// FP64 reference of the routed MoE + gated shared expert, with no intermediate rounding.
fn moe_f64_reference(c: &MoeCase, topk_ids: &[i32]) -> Vec<f64> {
    let mut out = vec![0.0f64; c.b * c.hidden];
    for b in 0..c.b {
        let xr = &c.x_f16[b * c.hidden..(b + 1) * c.hidden];
        let gate = 1.0 / (1.0 + (-f64::from(c.shared_gate[b])).exp());
        for col in 0..c.hidden {
            out[b * c.hidden + col] = gate * f64::from(c.shared_out[b * c.hidden + col]);
        }
        for slot in 0..TOPK {
            let ex = c.experts[topk_ids[b * TOPK + slot] as usize]
                .as_ref()
                .unwrap();
            let dot = |w: &[f32]| -> f64 {
                xr.iter()
                    .zip(w.iter())
                    .map(|(&p, &q)| f64::from(p) * f64::from(q))
                    .sum()
            };
            let mid: Vec<f64> = (0..c.inter)
                .map(|n| {
                    let g = dot(ex.gate.row(n)) * f64::from(ex.gts);
                    let u = dot(ex.up.row(n)) * f64::from(ex.uts);
                    g / (1.0 + (-g).exp()) * u
                })
                .collect();
            let rw = f64::from(c.topk_w[b * TOPK + slot]) * f64::from(ex.dts);
            for col in 0..c.hidden {
                let d: f64 = mid
                    .iter()
                    .zip(ex.down.row(col).iter())
                    .map(|(&p, &q)| p * f64::from(q))
                    .sum();
                out[b * c.hidden + col] += d * rw;
            }
        }
    }
    out
}

#[test]
fn v28_w4a16_moe_gate_up_and_down_match_exact_fp32_reference() {
    // Reduced (hidden, inter) = (256, 128) keeps 2 gate_up and 4 down column blocks per tile and
    // multiple BK = 64 k-tiles; the real sizes are pinned by the source checks.
    let (hidden, inter) = (256usize, 128usize);
    for (b, seed) in [(64usize, 41u64), (120, 42), (256, 43)] {
        let c = moe_case(b, hidden, inter, seed);
        let ids = route(b, seed, NUM_EXPERTS, 24);
        let grid_y = max_tiles(b);
        let plan = plan_tiles_m16(&c.group.counts, &c.group.offsets, grid_y);
        assert!(plan.num_tiles as usize <= grid_y);

        let (mid, mid_writes) = gate_up_model(&c, &plan, grid_y);
        assert!(
            mid_writes.iter().all(|&w| w == 1),
            "B = {b}: every mid element written once"
        );
        let (slot_out, slot_writes) = down_model(&c, &plan, grid_y, &mid);
        assert!(
            slot_writes.iter().all(|&w| w == 1),
            "B = {b}: every slot element written once"
        );
        let out = reduce_model(&c, &slot_out);
        assert!(out.iter().all(|v| v.is_finite()));

        let reference = moe_f64_reference(&c, &ids);
        let err = rel_l2(&out, &reference);
        assert!(err < 1e-2, "B = {b}: rel_l2 {err}");

        // The routed contribution alone (shared term removed) also stays within budget.
        let routed: Vec<f32> = out
            .iter()
            .enumerate()
            .map(|(i, &v)| v - sigmoid(c.shared_gate[i / hidden]) * c.shared_out[i])
            .collect();
        let routed_ref: Vec<f64> = reference
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                v - f64::from(sigmoid(c.shared_gate[i / hidden])) * f64::from(c.shared_out[i])
            })
            .collect();
        let routed_err = rel_l2(&routed, &routed_ref);
        assert!(routed_err < 1e-2, "B = {b}: routed rel_l2 {routed_err}");
    }
}
