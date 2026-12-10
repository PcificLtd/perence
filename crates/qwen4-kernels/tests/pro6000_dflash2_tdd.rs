//! Wave 1A-1 (RTX PRO 6000, sm_120a): batched multi-slot DFlash2 drafter kernels.
//!
//! The kernels live in `kernels/qwen4_sm120_pro6000_dflash2.cuh`. These tests pin the source
//! contract (names, parameter counts, PDL hooks, no 16-slot caps) and check, on the CPU, that a
//! reference that mirrors each batched kernel's grid / slicing math produces exactly what the
//! existing single-slot kernel semantics produce when run once per slot.

use std::path::PathBuf;

use half::{bf16, f16};
use qwen4_kernels::{decode_fp8_e4m3, decode_nvfp4_e2m1, encode_fp8_e4m3, philox_u01_ref};

const HIDDEN: usize = 2048;
const QKV_ROW: usize = 2560;
const HEAD_DIM: usize = 128;
const NUM_Q_HEADS: usize = 16;
const NUM_KV_HEADS: usize = 2;
const RING_TOKENS: usize = 2048;
const RING_LEN: usize = RING_TOKENS * NUM_KV_HEADS * HEAD_DIM;

// ---------------------------------------------------------------------------------------------
// Source contract
// ---------------------------------------------------------------------------------------------

fn header_source() -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("kernels")
        .join("qwen4_sm120_pro6000_dflash2.cuh");
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

fn strip_line_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.find("//").map_or(l, |i| &l[..i]))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Returns (parameter count, body) of `extern "C" __global__ ... void name(...)`.
fn kernel_signature(src: &str, name: &str) -> (usize, String) {
    let needle = format!("void {name}(");
    let start = src
        .find(&needle)
        .unwrap_or_else(|| panic!("kernel {name} not found"));
    let decl_start = src[..start].rfind(['}', ';']).map_or(0, |i| i + 1);
    assert!(
        src[decl_start..start].contains("extern \"C\" __global__"),
        "{name} must be extern \"C\" __global__"
    );
    let bytes = src.as_bytes();
    let mut i = start + needle.len();
    let mut depth = 1usize;
    let mut commas = 0usize;
    let mut saw_param = false;
    while depth > 0 {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b',' if depth == 1 => commas += 1,
            c if !c.is_ascii_whitespace() => saw_param = true,
            _ => {}
        }
        i += 1;
    }
    let params = if saw_param { commas + 1 } else { 0 };
    let open = i + src[i..].find('{').expect("kernel body");
    let mut depth = 0usize;
    let mut j = open;
    loop {
        match bytes[j] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            _ => {}
        }
        j += 1;
    }
    (params, src[open..=j].to_string())
}

const KERNELS: [(&str, usize); 8] = [
    ("dflash2_embed_multi_slot_v25_sm120", 6),
    ("dflash2_gemm_fp8_tc_batched_v25_sm120", 8),
    ("dflash2_gemm_bf16_tc_batched_v25_sm120", 7),
    ("dflash2_qk_norm_rope_multi_slot_v25_sm120", 15),
    ("dflash2_attn_sliding_bf16_tc_multi_slot_v25_sm120", 13),
    ("dflash2_candidate_selector_walk_multi_slot_v25_sm120", 17),
    ("dflash2_gather_tail_rows_v25_sm120", 5),
    ("gemv_nvfp4_shortlist_lmhead_topk_batched_v25_sm120", 11),
];

#[test]
fn header_declares_all_eight_kernels_with_exact_param_counts_and_pdl() {
    let src = strip_line_comments(&header_source());
    for (name, expected) in KERNELS {
        let (params, body) = kernel_signature(&src, name);
        assert_eq!(params, expected, "{name} parameter count");
        assert!(
            body.contains("pdl_wait_primary()"),
            "{name} must call pdl_wait_primary"
        );
        assert!(
            body.contains("pdl_launch_dependents()"),
            "{name} must call pdl_launch_dependents"
        );
        assert!(
            !body.contains("cudaDeviceSynchronize"),
            "{name} must stay CUDA-Graph safe"
        );
    }
    assert_eq!(
        src.matches("extern \"C\" __global__").count(),
        KERNELS.len()
    );
}

#[test]
fn header_has_no_sixteen_slot_caps_and_supports_wide_batches() {
    let src = strip_line_comments(&header_source());
    for forbidden in [
        "C > 16",
        "C >= 16",
        "C <= 16",
        "C < 16",
        "MAX_SLOTS",
        "B > 8)",
        "B > 16",
    ] {
        assert!(
            !src.contains(forbidden),
            "found slot / batch cap `{forbidden}`"
        );
    }
    let (_, fp8) = kernel_signature(&src, "dflash2_gemm_fp8_tc_batched_v25_sm120");
    assert!(
        fp8.contains("B > 1024"),
        "fp8 GEMM must accept B up to 1024"
    );
    assert!(
        fp8.contains("__ldg") && fp8.contains("gridDim.y > 1"),
        "fp8 GEMM keeps W in L2 for M tiles"
    );
    assert!(
        fp8.contains("acc[4][4]"),
        "fp8 GEMM reuses W across 4 m8 sub-tiles"
    );
    let (_, bf) = kernel_signature(&src, "dflash2_gemm_bf16_tc_batched_v25_sm120");
    assert!(bf.contains("B > 1024") && bf.contains("acc[4][4]"));
    let (_, sl) = kernel_signature(&src, "gemv_nvfp4_shortlist_lmhead_topk_batched_v25_sm120");
    assert!(sl.contains("B > 1024") && sl.contains("blockIdx.y * 8"));
    let (_, attn) = kernel_signature(&src, "dflash2_attn_sliding_bf16_tc_multi_slot_v25_sm120");
    assert!(attn.contains("d_slot_ids != nullptr") && attn.contains("ring_slot_stride_elems"));
}

// ---------------------------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------------------------

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = ((state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            (bits * 2.0 - 1.0) * scale
        })
        .collect()
}

fn bf16r(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn bf16_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    deterministic_vec(len, seed, scale)
        .into_iter()
        .map(bf16r)
        .collect()
}

fn assert_bits_eq(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{label}[{i}]: {a} vs {e}");
    }
}

fn assert_close(actual: &[f32], expected: &[f32], atol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= atol, "{label}[{i}]: {a} vs {e}");
    }
}

// ---------------------------------------------------------------------------------------------
// Batched FP8 / BF16 Tensor Core GEMM
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct GemmDims {
    n: usize,
    k: usize,
    b: usize,
    add_residual: bool,
}

/// Weight row source shared by both refs: FP8 E4M3 with per-row scale, or BF16.
enum Weights<'a> {
    Fp8 { w: &'a [u8], row_scale: &'a [f32] },
    Bf16 { w: &'a [f32] },
}

impl Weights<'_> {
    fn row_value(&self, row: usize, x: &[f32], k: usize) -> f32 {
        match self {
            Weights::Fp8 { w, row_scale } => {
                let dot: f32 = w[row * k..(row + 1) * k]
                    .iter()
                    .zip(x)
                    .map(|(&q, &xv)| decode_fp8_e4m3(q) * xv)
                    .sum();
                dot * row_scale[row]
            }
            Weights::Bf16 { w } => w[row * k..(row + 1) * k]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum(),
        }
    }
}

fn store_out(y: &mut [f32], o: usize, val: f32, add_residual: bool) {
    y[o] = if add_residual {
        bf16r(y[o] + val)
    } else {
        bf16r(val)
    };
}

/// Single-slot V17 / V18 semantics: `1 <= B <= 8`, Y[col, row] for col < B.
fn gemv_tc_b8_ref(w: &Weights<'_>, x: &[f32], y: &mut [f32], d: GemmDims) {
    assert!((1..=8).contains(&d.b));
    for col in 0..d.b {
        for row in 0..d.n {
            let val = w.row_value(row, &x[col * d.k..(col + 1) * d.k], d.k);
            store_out(y, col * d.n + row, val, d.add_residual);
        }
    }
}

/// Mirrors the V25 grid: block (bx, by) = 16 rows x 32 tokens, sub-tile mt = 8 tokens, thread
/// (l = tid >> 2, j = tid & 3) stores element col = 2 (l & 3) + (j & 1), row = (l >> 2) + 8 (j >> 1).
fn gemm_tc_batched_ref(w: &Weights<'_>, x: &[f32], y: &mut [f32], d: GemmDims, writes: &mut [u32]) {
    assert!(d.n.is_multiple_of(16) && d.k.is_multiple_of(64) && (1..=1024).contains(&d.b));
    for by in 0..d.b.div_ceil(32) {
        let m_base = by * 32;
        for bx in 0..d.n / 16 {
            for mt in 0..4 {
                for tid in 0..128 {
                    let (l, j) = (tid >> 2, tid & 3);
                    let col = ((l & 3) << 1) | (j & 1);
                    let row = bx * 16 + (l >> 2) + ((j >> 1) << 3);
                    let tok = m_base + mt * 8 + col;
                    if tok < d.b && row < d.n {
                        let val = w.row_value(row, &x[tok * d.k..(tok + 1) * d.k], d.k);
                        store_out(y, tok * d.n + row, val, d.add_residual);
                        writes[tok * d.n + row] += 1;
                    }
                }
            }
        }
    }
}

fn check_batched_gemm_matches_per_slot(
    w: &Weights<'_>,
    n: usize,
    k: usize,
    b: usize,
    add_residual: bool,
) {
    let x = bf16_vec(b * k, 11, 1.0);
    let y0 = bf16_vec(b * n, 12, 1.0);
    let mut y_batched = y0.clone();
    let mut writes = vec![0u32; b * n];
    gemm_tc_batched_ref(
        w,
        &x,
        &mut y_batched,
        GemmDims {
            n,
            k,
            b,
            add_residual,
        },
        &mut writes,
    );
    assert!(
        writes.iter().all(|&c| c == 1),
        "every (token, row) written exactly once"
    );

    let mut y_slots = y0.clone();
    for base in (0..b).step_by(8) {
        let cnt = (b - base).min(8);
        gemv_tc_b8_ref(
            w,
            &x[base * k..],
            &mut y_slots[base * n..],
            GemmDims {
                n,
                k,
                b: cnt,
                add_residual,
            },
        );
    }
    assert_bits_eq(&y_batched, &y_slots, "batched vs per-slot");

    for tok in 0..b {
        for row in 0..n {
            let exact = w.row_value(row, &x[tok * k..(tok + 1) * k], k) as f64
                + if add_residual {
                    y0[tok * n + row] as f64
                } else {
                    0.0
                };
            let got = y_batched[tok * n + row] as f64;
            assert!(
                (got - exact).abs() <= exact.abs() / 128.0 + 1e-6,
                "tok {tok} row {row}"
            );
        }
    }
}

#[test]
fn batched_fp8_gemm_b40_crosses_32_token_tile_and_matches_per_slot() {
    let (n, k) = (48, 192);
    let w: Vec<u8> = deterministic_vec(n * k, 21, 2.0)
        .into_iter()
        .map(encode_fp8_e4m3)
        .collect();
    let row_scale: Vec<f32> = (0..n).map(|r| 0.01 + 0.001 * r as f32).collect();
    let weights = Weights::Fp8 {
        w: &w,
        row_scale: &row_scale,
    };
    check_batched_gemm_matches_per_slot(&weights, n, k, 40, false);
    check_batched_gemm_matches_per_slot(&weights, n, k, 40, true);
    check_batched_gemm_matches_per_slot(&weights, n, k, 1, false);
    check_batched_gemm_matches_per_slot(&weights, n, k, 64, true);
}

#[test]
fn batched_bf16_gemm_b40_crosses_32_token_tile_and_matches_per_slot() {
    let (n, k) = (32, 128);
    let w = bf16_vec(n * k, 31, 0.5);
    let weights = Weights::Bf16 { w: &w };
    check_batched_gemm_matches_per_slot(&weights, n, k, 40, false);
    check_batched_gemm_matches_per_slot(&weights, n, k, 40, true);
}

// ---------------------------------------------------------------------------------------------
// Embed + tail-row gather
// ---------------------------------------------------------------------------------------------

#[test]
fn multi_slot_embed_and_tail_gather_mappings() {
    let (c_slots, block_size, vocab, mask_id) = (3usize, 8usize, 6usize, 5i32);
    let table = bf16_vec(vocab * HIDDEN, 41, 1.0);
    let anchors = [2i32, 0, 4];

    // Embed: grid (8, C * block_size), element d = blockIdx.x * 256 + tid.
    let mut out = vec![0.0f32; c_slots * block_size * HIDDEN];
    for r in 0..c_slots * block_size {
        let (c, k) = (r / block_size, r % block_size);
        let tok = if k == 0 { anchors[c] } else { mask_id } as usize;
        for bx in 0..8 {
            for tid in 0..256 {
                let d = bx * 256 + tid;
                out[r * HIDDEN + d] = table[tok * HIDDEN + d];
            }
        }
    }
    for (c, &anchor) in anchors.iter().enumerate() {
        // Single-slot V15 embed for slot c.
        for b in 0..block_size {
            let tok = if b == 0 { anchor } else { mask_id } as usize;
            let row = &out[(c * block_size + b) * HIDDEN..(c * block_size + b + 1) * HIDDEN];
            assert_bits_eq(row, &table[tok * HIDDEN..(tok + 1) * HIDDEN], "embed row");
        }
    }

    // Tail gather: grid (8, C * (block_size - 1)), row r -> src row c * block_size + 1 + r % (bs - 1).
    let tail = block_size - 1;
    let mut gathered = vec![0.0f32; c_slots * tail * HIDDEN];
    let mut gathered_f16 = vec![0.0f32; c_slots * tail * HIDDEN];
    for r in 0..c_slots * tail {
        let src_row = (r / tail) * block_size + 1 + r % tail;
        for d in 0..HIDDEN {
            let v = out[src_row * HIDDEN + d];
            gathered[r * HIDDEN + d] = v;
            gathered_f16[r * HIDDEN + d] = f16::from_f32(v).to_f32();
        }
    }
    for c in 0..c_slots {
        let src = &out[(c * block_size + 1) * HIDDEN..(c + 1) * block_size * HIDDEN];
        assert_bits_eq(
            &gathered[c * tail * HIDDEN..(c + 1) * tail * HIDDEN],
            src,
            "tail rows",
        );
        assert_close(
            &gathered_f16[c * tail * HIDDEN..(c + 1) * tail * HIDDEN],
            src,
            1e-3,
            "tail fp16",
        );
    }
}

// ---------------------------------------------------------------------------------------------
// QK norm + RoPE + ring write
// ---------------------------------------------------------------------------------------------

struct RopeCfg {
    eps: f32,
    theta: f32,
    write_ctx: bool,
}

struct Rings<'a> {
    k: &'a mut [f32],
    v: &'a mut [f32],
}

/// Exact V15 per-head math: RMS norm, FP64 range-reduced NeoX RoPE (BF16 head in, FP32 out).
fn norm_rope_head(head: &[f32], w: &[f32], pos: i32, cfg: &RopeCfg) -> [f32; HEAD_DIM] {
    let ss: f32 = head.iter().map(|x| x * x).sum();
    let inv = 1.0 / ((ss / HEAD_DIM as f32) + cfg.eps).sqrt();
    let y: Vec<f32> = head.iter().zip(w).map(|(x, wv)| x * inv * wv).collect();
    let mut out = [0.0f32; HEAD_DIM];
    for (d, o) in out.iter_mut().enumerate() {
        let partner = y[d ^ 64];
        let pair = (d & 63) as f64;
        let inv_freq = (-(2.0 * pair / 128.0) * (cfg.theta as f64).ln()).exp();
        let ang = pos as f64 * inv_freq;
        let two_pi = std::f64::consts::TAU;
        let red = (ang - (ang / two_pi).round_ties_even() * two_pi) as f32;
        let (s, c) = red.sin_cos();
        *o = if d < 64 {
            y[d] * c - partner * s
        } else {
            y[d].mul_add(c, partner * s)
        };
    }
    out
}

fn rope_row(
    row: &mut [f32],
    q_norm: &[f32],
    k_norm: &[f32],
    pos: i32,
    rings: &mut Rings<'_>,
    cfg: &RopeCfg,
) {
    let heads = if cfg.write_ctx {
        NUM_KV_HEADS
    } else {
        NUM_Q_HEADS + NUM_KV_HEADS
    };
    for h in 0..heads {
        let head = &row[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        let w = if !cfg.write_ctx && h < NUM_Q_HEADS {
            q_norm
        } else {
            k_norm
        };
        let rot = norm_rope_head(head, w, pos, cfg);
        if cfg.write_ctx {
            let dst = ((pos as usize & (RING_TOKENS - 1)) * NUM_KV_HEADS + h) * HEAD_DIM;
            for d in 0..HEAD_DIM {
                rings.k[dst + d] = bf16r(rot[d]);
                rings.v[dst + d] = row[(NUM_KV_HEADS + h) * HEAD_DIM + d];
            }
        } else {
            for (dst, r) in row[h * HEAD_DIM..(h + 1) * HEAD_DIM].iter_mut().zip(rot) {
                *dst = bf16r(r);
            }
        }
    }
}

fn row_width(write_ctx: bool) -> usize {
    if write_ctx {
        2 * NUM_KV_HEADS * HEAD_DIM
    } else {
        QKV_ROW
    }
}

/// Single-slot V15: row b at position d_start_pos + b into one slot's ring.
fn qk_norm_rope_v15_ref(
    qkv: &mut [f32],
    norms: (&[f32], &[f32]),
    rings: &mut Rings<'_>,
    start_pos: i32,
    b: usize,
    cfg: &RopeCfg,
) {
    let width = row_width(cfg.write_ctx);
    for bi in 0..b {
        rope_row(
            &mut qkv[bi * width..(bi + 1) * width],
            norms.0,
            norms.1,
            start_pos + bi as i32,
            rings,
            cfg,
        );
    }
}

/// V25 multi-slot: row b at d_row_positions[b] into ring slot d_row_slots[b].
fn qk_norm_rope_multi_slot_ref(
    qkv: &mut [f32],
    norms: (&[f32], &[f32]),
    rings: &mut Rings<'_>,
    row_slots: &[i32],
    row_positions: &[i32],
    ring_slot_stride: usize,
    cfg: &RopeCfg,
) {
    let width = row_width(cfg.write_ctx);
    for b in 0..row_positions.len() {
        let base = row_slots[b] as usize * ring_slot_stride;
        let mut slot_rings = Rings {
            k: &mut rings.k[base..base + ring_slot_stride],
            v: &mut rings.v[base..base + ring_slot_stride],
        };
        rope_row(
            &mut qkv[b * width..(b + 1) * width],
            norms.0,
            norms.1,
            row_positions[b],
            &mut slot_rings,
            cfg,
        );
    }
}

#[test]
fn multi_slot_ctx_ingest_variable_lengths_and_ring_wraparound_matches_per_slot() {
    let cfg = RopeCfg {
        eps: 1e-6,
        theta: 10_000_000.0,
        write_ctx: true,
    };
    let q_norm = bf16_vec(HEAD_DIM, 51, 1.0);
    let k_norm: Vec<f32> = bf16_vec(HEAD_DIM, 52, 0.2)
        .into_iter()
        .map(|v| bf16r(1.0 + v))
        .collect();
    // Logical slot -> physical ring slot, accepted count, first position (slot 1 crosses 2048).
    let phys = [2usize, 0, 1];
    let accepted = [3usize, 5, 2];
    let starts = [5i32, 2045, 4100];
    let width = row_width(true);
    let total_rows: usize = accepted.iter().sum();
    let kv = bf16_vec(total_rows * width, 53, 1.5);

    let ring_init_k = bf16_vec(phys.len() * RING_LEN, 54, 1.0);
    let ring_init_v = bf16_vec(phys.len() * RING_LEN, 55, 1.0);
    let (mut bk, mut bv) = (ring_init_k.clone(), ring_init_v.clone());
    let mut row_slots = Vec::new();
    let mut row_positions = Vec::new();
    for c in 0..phys.len() {
        for i in 0..accepted[c] {
            row_slots.push(phys[c] as i32);
            row_positions.push(starts[c] + i as i32);
        }
    }
    let mut kv_batched = kv.clone();
    qk_norm_rope_multi_slot_ref(
        &mut kv_batched,
        (&q_norm, &k_norm),
        &mut Rings {
            k: &mut bk,
            v: &mut bv,
        },
        &row_slots,
        &row_positions,
        RING_LEN,
        &cfg,
    );

    let mut row0 = 0;
    for c in 0..phys.len() {
        let p = phys[c];
        let mut sk = ring_init_k[p * RING_LEN..(p + 1) * RING_LEN].to_vec();
        let mut sv = ring_init_v[p * RING_LEN..(p + 1) * RING_LEN].to_vec();
        let mut rows = kv[row0 * width..(row0 + accepted[c]) * width].to_vec();
        qk_norm_rope_v15_ref(
            &mut rows,
            (&q_norm, &k_norm),
            &mut Rings {
                k: &mut sk,
                v: &mut sv,
            },
            starts[c],
            accepted[c],
            &cfg,
        );
        assert_bits_eq(&bk[p * RING_LEN..(p + 1) * RING_LEN], &sk, "k ring");
        assert_bits_eq(&bv[p * RING_LEN..(p + 1) * RING_LEN], &sv, "v ring");
        row0 += accepted[c];
    }
    // Wraparound landed at ring rows 2045, 2046, 2047, 0, 1 of physical slot 0.
    for ring_row in [2045usize, 2047, 0, 1] {
        let o = ring_row * NUM_KV_HEADS * HEAD_DIM;
        assert_ne!(
            bk[o].to_bits(),
            ring_init_k[o].to_bits(),
            "ring row {ring_row} written"
        );
    }
    assert_bits_eq(&kv_batched, &kv, "ctx ingest leaves kv input untouched");
}

#[test]
fn multi_slot_draft_rope_in_place_matches_per_slot() {
    let cfg = RopeCfg {
        eps: 1e-6,
        theta: 10_000_000.0,
        write_ctx: false,
    };
    let q_norm = bf16_vec(HEAD_DIM, 61, 1.0);
    let k_norm = bf16_vec(HEAD_DIM, 62, 1.0);
    let prefixes = [0i32, 17, 2044, 9000];
    let block_size = 8usize;
    let qkv = bf16_vec(prefixes.len() * block_size * QKV_ROW, 63, 2.0);
    let mut ring_k = vec![0.0f32; RING_LEN];
    let mut ring_v = vec![0.0f32; RING_LEN];

    let row_slots: Vec<i32> = (0..prefixes.len() * block_size)
        .map(|r| (r / block_size) as i32)
        .collect();
    let row_positions: Vec<i32> = (0..prefixes.len() * block_size)
        .map(|r| prefixes[r / block_size] + (r % block_size) as i32)
        .collect();
    let mut batched = qkv.clone();
    qk_norm_rope_multi_slot_ref(
        &mut batched,
        (&q_norm, &k_norm),
        &mut Rings {
            k: &mut ring_k,
            v: &mut ring_v,
        },
        &row_slots,
        &row_positions,
        0,
        &cfg,
    );
    for (c, &prefix) in prefixes.iter().enumerate() {
        let mut rows = qkv[c * block_size * QKV_ROW..(c + 1) * block_size * QKV_ROW].to_vec();
        let (mut k, mut v) = (vec![0.0f32; RING_LEN], vec![0.0f32; RING_LEN]);
        qk_norm_rope_v15_ref(
            &mut rows,
            (&q_norm, &k_norm),
            &mut Rings {
                k: &mut k,
                v: &mut v,
            },
            prefix,
            block_size,
            &cfg,
        );
        assert_bits_eq(
            &batched[c * block_size * QKV_ROW..(c + 1) * block_size * QKV_ROW],
            &rows,
            "draft rows",
        );
    }
    assert!(
        ring_k.iter().chain(&ring_v).all(|&v| v == 0.0),
        "draft mode never writes rings"
    );
}

// ---------------------------------------------------------------------------------------------
// Multi-slot sliding-window attention (split-KV partials + V15 reduce)
// ---------------------------------------------------------------------------------------------

struct AttnIn<'a> {
    qkv: &'a [f32],
    k_rings: &'a [f32],
    v_rings: &'a [f32],
    prefix_lens: &'a [i32],
    slot_ids: Option<&'a [i32]>,
    ring_stride: usize,
    block_size: usize,
    is_causal: bool,
}

/// Single-slot attention math in FP64: query qb of a slot attends ring positions
/// [max(0, prefix + qb - 2047), prefix) plus block keys kb <= qb (all when not causal).
fn attn_single_slot_ref(
    qkv: &[f32],
    k_ring: &[f32],
    v_ring: &[f32],
    prefix: i32,
    block_size: usize,
    is_causal: bool,
) -> Vec<f32> {
    let scale = 1.0 / (HEAD_DIM as f64).sqrt();
    let mut out = vec![0.0f32; block_size * NUM_Q_HEADS * HEAD_DIM];
    for qb in 0..block_size {
        for qh in 0..NUM_Q_HEADS {
            let kvh = qh / 8;
            let q = &qkv[qb * QKV_ROW + qh * HEAD_DIM..][..HEAD_DIM];
            let mut keys: Vec<(&[f32], &[f32])> = Vec::new();
            let start = (prefix + qb as i32 - 2047).max(0);
            for pos in start..prefix {
                let off = ((pos as usize & 2047) * 2 + kvh) * HEAD_DIM;
                keys.push((&k_ring[off..off + HEAD_DIM], &v_ring[off..off + HEAD_DIM]));
            }
            let n_blk = if is_causal { qb + 1 } else { block_size };
            for kb in 0..n_blk {
                let off = kb * QKV_ROW + kvh * HEAD_DIM;
                keys.push((
                    &qkv[off + 2048..off + 2048 + HEAD_DIM],
                    &qkv[off + 2304..off + 2304 + HEAD_DIM],
                ));
            }
            let scores: Vec<f64> = keys
                .iter()
                .map(|(k, _)| {
                    q.iter()
                        .zip(*k)
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let ps: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
            let l: f64 = ps.iter().sum();
            for d in 0..HEAD_DIM {
                let acc: f64 = ps
                    .iter()
                    .zip(&keys)
                    .map(|(p, (_, v))| p * v[d] as f64)
                    .sum();
                out[(qb * NUM_Q_HEADS + qh) * HEAD_DIM + d] = (acc / l) as f32;
            }
        }
    }
    out
}

/// Mirrors the V25 grid (2, num_splits, C * block_size / 2): per-slot ring / prefix / qkv slicing,
/// split ranges cut from the tok_pair union window, BF16 P, partials at global row slot * bs + qb.
fn attn_multi_slot_partials_ref(
    a: &AttnIn<'_>,
    num_splits: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let c_slots = a.prefix_lens.len();
    let pairs_per_slot = a.block_size / 2;
    let rows = c_slots * a.block_size * NUM_Q_HEADS * num_splits;
    let (mut po, mut pm, mut pl) = (
        vec![0.0f32; rows * HEAD_DIM],
        vec![0.0f32; rows],
        vec![0.0f32; rows],
    );
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    for z in 0..c_slots * pairs_per_slot {
        let slot_idx = z / pairs_per_slot;
        let tok_pair = z % pairs_per_slot;
        let phys = a.slot_ids.map_or(slot_idx, |s| s[slot_idx] as usize);
        let k_ring = &a.k_rings[phys * a.ring_stride..];
        let v_ring = &a.v_rings[phys * a.ring_stride..];
        let qkv_slot = &a.qkv[slot_idx * a.block_size * QKV_ROW..];
        let prefix = a.prefix_lens[slot_idx];
        for split in 0..num_splits as i32 {
            let qb0 = (tok_pair * 2) as i32;
            let min_ctx_start = (prefix + qb0 - 2047).max(0);
            let ctx_count = (prefix - min_ctx_start).max(0);
            let per = (ctx_count + num_splits as i32 - 1) / num_splits as i32;
            let k_beg = prefix.min(min_ctx_start + split * per);
            let k_end = prefix.min(k_beg + per);
            let n_ctx = (k_end - k_beg).max(0);
            let total = n_ctx + if split == 0 { a.block_size as i32 } else { 0 };
            for kvh in 0..NUM_KV_HEADS {
                for qb in [qb0, qb0 + 1] {
                    let start = (prefix + qb - 2047).max(0);
                    for g in 0..8 {
                        let qh = kvh * 8 + g;
                        let q = &qkv_slot[qb as usize * QKV_ROW + qh * HEAD_DIM..][..HEAD_DIM];
                        let mut scores = Vec::new();
                        for idx in 0..total {
                            let (key, val, ok) = if idx < n_ctx {
                                let off = (((k_beg + idx) as usize & 2047) * 2 + kvh) * HEAD_DIM;
                                (
                                    &k_ring[off..off + HEAD_DIM],
                                    &v_ring[off..off + HEAD_DIM],
                                    k_beg + idx >= start,
                                )
                            } else {
                                let kb = idx - n_ctx;
                                let off = kb as usize * QKV_ROW + kvh * HEAD_DIM;
                                (
                                    &qkv_slot[off + 2048..off + 2048 + HEAD_DIM],
                                    &qkv_slot[off + 2304..off + 2304 + HEAD_DIM],
                                    !a.is_causal || kb <= qb,
                                )
                            };
                            if ok {
                                let s: f32 =
                                    q.iter().zip(key).map(|(x, y)| x * y).sum::<f32>() * scale;
                                scores.push((s, val));
                            }
                        }
                        let m = scores.iter().fold(-1e30f32, |m, (s, _)| m.max(*s));
                        let row = (slot_idx * a.block_size + qb as usize) * NUM_Q_HEADS + qh;
                        let idx = row * num_splits + split as usize;
                        let mut l = 0.0f32;
                        for (s, val) in &scores {
                            let p = bf16r((s - m).exp());
                            l += p;
                            for (d, v) in val.iter().enumerate() {
                                po[idx * HEAD_DIM + d] += p * v;
                            }
                        }
                        pm[idx] = m;
                        pl[idx] = l;
                    }
                }
            }
        }
    }
    (po, pm, pl)
}

/// Existing `dflash2_attn_splitkv_reduce_v15_sm120` with B = C * block_size.
fn splitkv_reduce_v15_ref(
    po: &[f32],
    pm: &[f32],
    pl: &[f32],
    num_splits: usize,
    b: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; b * NUM_Q_HEADS * HEAD_DIM];
    for r in 0..b * NUM_Q_HEADS {
        let base = r * num_splits;
        let mm = pm[base..base + num_splits]
            .iter()
            .fold(-1e30f32, |a, &m| a.max(m));
        for d in 0..HEAD_DIM {
            let (mut l, mut acc) = (0.0f32, 0.0f32);
            for s in 0..num_splits {
                let e = (pm[base + s] - mm).exp();
                l = pl[base + s].mul_add(e, l);
                acc = po[(base + s) * HEAD_DIM + d].mul_add(e, acc);
            }
            out[r * HEAD_DIM + d] = if l > 0.0 { acc / l } else { 0.0 };
        }
    }
    out
}

#[test]
fn multi_slot_sliding_attention_c4_k8_matches_per_slot() {
    let (c_slots, block_size) = (4usize, 8usize);
    let prefix_lens = [0i32, 37, 2050, 5000];
    let slot_ids = [2i32, 0, 3, 1];
    let k_rings = bf16_vec(4 * RING_LEN, 71, 1.0);
    let v_rings = bf16_vec(4 * RING_LEN, 72, 1.0);
    let qkv = bf16_vec(c_slots * block_size * QKV_ROW, 73, 1.0);
    for is_causal in [true, false] {
        for num_splits in [1usize, 3] {
            let a = AttnIn {
                qkv: &qkv,
                k_rings: &k_rings,
                v_rings: &v_rings,
                prefix_lens: &prefix_lens,
                slot_ids: Some(&slot_ids),
                ring_stride: RING_LEN,
                block_size,
                is_causal,
            };
            let (po, pm, pl) = attn_multi_slot_partials_ref(&a, num_splits);
            let out = splitkv_reduce_v15_ref(&po, &pm, &pl, num_splits, c_slots * block_size);
            for c in 0..c_slots {
                let p = slot_ids[c] as usize;
                let expect = attn_single_slot_ref(
                    &qkv[c * block_size * QKV_ROW..(c + 1) * block_size * QKV_ROW],
                    &k_rings[p * RING_LEN..(p + 1) * RING_LEN],
                    &v_rings[p * RING_LEN..(p + 1) * RING_LEN],
                    prefix_lens[c],
                    block_size,
                    is_causal,
                );
                let rows = block_size * NUM_Q_HEADS * HEAD_DIM;
                assert_close(
                    &out[c * rows..(c + 1) * rows],
                    &expect,
                    2e-2,
                    "attention slot",
                );
            }
        }
    }
    // d_slot_ids == nullptr maps logical slot c to ring c.
    let identity = AttnIn {
        qkv: &qkv,
        k_rings: &k_rings,
        v_rings: &v_rings,
        prefix_lens: &prefix_lens,
        slot_ids: None,
        ring_stride: RING_LEN,
        block_size,
        is_causal: true,
    };
    let (po, pm, pl) = attn_multi_slot_partials_ref(&identity, 2);
    let out = splitkv_reduce_v15_ref(&po, &pm, &pl, 2, c_slots * block_size);
    let rows = block_size * NUM_Q_HEADS * HEAD_DIM;
    let expect = attn_single_slot_ref(
        &qkv[3 * block_size * QKV_ROW..],
        &k_rings[3 * RING_LEN..],
        &v_rings[3 * RING_LEN..],
        prefix_lens[3],
        block_size,
        true,
    );
    assert_close(&out[3 * rows..], &expect, 2e-2, "identity slot map");
}

// ---------------------------------------------------------------------------------------------
// Multi-slot CandidateSelector walk
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SelCfg {
    num_steps: usize,
    top_k: usize,
    cand_stride: usize,
    state_rank: usize,
}

struct SelIn<'a> {
    cand_ids: &'a [i32],
    unary: &'a [f32],
    proj: &'a [f32],
    pred_cb: &'a [f32],
    succ_cb: &'a [f32],
    anchor: &'a [i32],
    sample_f32: &'a [f32],
    rng: &'a [u32],
}

#[derive(Clone, PartialEq, Debug)]
struct SelOut {
    draft: Vec<i32>,
    topk_ids: Vec<i32>,
    topk_probs: Vec<f32>,
    topk_lens: Vec<i32>,
}

impl SelOut {
    fn zeros(c_slots: usize, num_steps: usize) -> Self {
        Self {
            draft: vec![0; c_slots * num_steps],
            topk_ids: vec![0; c_slots * num_steps * 32],
            topk_probs: vec![0.0; c_slots * num_steps * 32],
            topk_lens: vec![0; c_slots * num_steps],
        }
    }
}

/// Exact V15 single-slot walk (CPU arithmetic for the device fast-math ops).
fn selector_walk_v15_ref(inp: &SelIn<'_>, out: &mut SelOut, cfg: SelCfg) {
    let SelCfg {
        num_steps,
        top_k,
        cand_stride,
        state_rank,
    } = cfg;
    let inv_temp = inp.sample_f32[0];
    let greedy = inv_temp <= 0.0 || inp.rng[3] == 1;
    let mut prev = inp.anchor[0] as usize;
    for step in 0..num_steps {
        let a: Vec<f32> = (0..state_rank)
            .map(|r| inp.pred_cb[prev * state_rank + r] * inp.proj[step * state_rank + r])
            .collect();
        let cand = &inp.cand_ids[step * cand_stride..];
        let scores: Vec<f32> = (0..top_k)
            .map(|c| {
                let succ = &inp.succ_cb[cand[c] as usize * state_rank..][..state_rank];
                let dot: f32 = a.iter().zip(succ).map(|(x, w)| x * w).sum();
                inp.unary[step * cand_stride + c].max(1e-30).ln() + dot
            })
            .collect();
        let mut probs = vec![0.0f32; top_k];
        let mut chosen = 0usize;
        if greedy {
            for c in 1..top_k {
                if scores[c] > scores[chosen] {
                    chosen = c;
                }
            }
            probs[chosen] = 1.0;
        } else {
            let mx = scores
                .iter()
                .fold(-3.402_823_5e38f32, |m, s| m.max(s * inv_temp));
            let mut sum = 0.0f32;
            for (p, s) in probs.iter_mut().zip(&scores) {
                *p = (s * inv_temp - mx).exp();
                sum += *p;
            }
            for p in &mut probs {
                *p /= sum;
            }
            let u = philox_u01_ref(inp.rng[0], inp.rng[1], inp.rng[2], step as u32);
            let mut cum = 0.0f32;
            chosen = top_k - 1;
            for (c, p) in probs.iter().enumerate() {
                cum += p;
                if u < cum {
                    chosen = c;
                    break;
                }
            }
        }
        let tok = cand[chosen];
        for c in 0..top_k {
            out.topk_ids[step * 32 + c] = cand[c];
            out.topk_probs[step * 32 + c] = probs[c];
        }
        out.draft[step] = tok;
        out.topk_lens[step] = top_k as i32;
        prev = tok as usize;
    }
}

/// V25: block c slices every per-slot input / output exactly as the kernel does.
fn selector_walk_multi_slot_ref(inp: &SelIn<'_>, out: &mut SelOut, cfg: SelCfg, c_slots: usize) {
    let SelCfg {
        num_steps,
        cand_stride,
        state_rank,
        ..
    } = cfg;
    for c in 0..c_slots {
        let slot_in = SelIn {
            cand_ids: &inp.cand_ids[c * num_steps * cand_stride..],
            unary: &inp.unary[c * num_steps * cand_stride..],
            proj: &inp.proj[c * num_steps * state_rank..],
            pred_cb: inp.pred_cb,
            succ_cb: inp.succ_cb,
            anchor: &inp.anchor[c..],
            sample_f32: &inp.sample_f32[c * 3..],
            rng: &inp.rng[c * 4..],
        };
        let mut slot_out = SelOut::zeros(1, num_steps);
        selector_walk_v15_ref(&slot_in, &mut slot_out, cfg);
        out.draft[c * num_steps..(c + 1) * num_steps].copy_from_slice(&slot_out.draft);
        out.topk_ids[c * num_steps * 32..(c + 1) * num_steps * 32]
            .copy_from_slice(&slot_out.topk_ids);
        out.topk_probs[c * num_steps * 32..(c + 1) * num_steps * 32]
            .copy_from_slice(&slot_out.topk_probs);
        out.topk_lens[c * num_steps..(c + 1) * num_steps].copy_from_slice(&slot_out.topk_lens);
    }
}

fn check_selector(inv_temps: [f32; 4], greedy_flags: [u32; 4]) {
    let cfg = SelCfg {
        num_steps: 7,
        top_k: 8,
        cand_stride: 32,
        state_rank: 64,
    };
    let (c_slots, vocab) = (4usize, 300usize);
    let pred_cb = bf16_vec(vocab * cfg.state_rank, 81, 1.0);
    let succ_cb = bf16_vec(vocab * cfg.state_rank, 82, 1.0);
    let per_slot = cfg.num_steps * cfg.cand_stride;
    let cand_ids: Vec<i32> = (0..c_slots * per_slot)
        .map(|i| ((i * 37 + 11) % vocab) as i32)
        .collect();
    let unary: Vec<f32> = deterministic_vec(c_slots * per_slot, 83, 0.5)
        .into_iter()
        .map(|v| 0.5 + v)
        .collect();
    let proj = bf16_vec(c_slots * cfg.num_steps * cfg.state_rank, 84, 1.0);
    let anchor = [3i32, 77, 150, 299];
    let sample_f32: Vec<f32> = inv_temps.iter().flat_map(|&t| [t, 1.0, 0.0]).collect();
    let rng: Vec<u32> = (0..c_slots as u32)
        .flat_map(|c| [0x1234 + c, 0xBEEF, 9 + c, greedy_flags[c as usize]])
        .collect();
    let inp = SelIn {
        cand_ids: &cand_ids,
        unary: &unary,
        proj: &proj,
        pred_cb: &pred_cb,
        succ_cb: &succ_cb,
        anchor: &anchor,
        sample_f32: &sample_f32,
        rng: &rng,
    };
    let mut batched = SelOut::zeros(c_slots, cfg.num_steps);
    selector_walk_multi_slot_ref(&inp, &mut batched, cfg, c_slots);

    for c in 0..c_slots {
        // Independent per-slot buffers, as the single-slot kernel would see them.
        let cid = cand_ids[c * per_slot..(c + 1) * per_slot].to_vec();
        let un = unary[c * per_slot..(c + 1) * per_slot].to_vec();
        let pj = proj[c * cfg.num_steps * cfg.state_rank..(c + 1) * cfg.num_steps * cfg.state_rank]
            .to_vec();
        let single_in = SelIn {
            cand_ids: &cid,
            unary: &un,
            proj: &pj,
            pred_cb: &pred_cb,
            succ_cb: &succ_cb,
            anchor: &anchor[c..=c],
            sample_f32: &sample_f32[c * 3..c * 3 + 3],
            rng: &rng[c * 4..c * 4 + 4],
        };
        let mut single = SelOut::zeros(1, cfg.num_steps);
        selector_walk_v15_ref(&single_in, &mut single, cfg);
        let s = cfg.num_steps;
        assert_eq!(
            &batched.draft[c * s..(c + 1) * s],
            &single.draft[..],
            "slot {c} draft"
        );
        assert_eq!(
            &batched.topk_ids[c * s * 32..(c + 1) * s * 32],
            &single.topk_ids[..],
            "slot {c} ids"
        );
        assert_bits_eq(
            &batched.topk_probs[c * s * 32..(c + 1) * s * 32],
            &single.topk_probs,
            "probs",
        );
        assert_eq!(
            &batched.topk_lens[c * s..(c + 1) * s],
            &single.topk_lens[..],
            "slot {c} lens"
        );
        let greedy = inv_temps[c] <= 0.0 || greedy_flags[c] == 1;
        for step in 0..s {
            let row = &single.topk_probs[step * 32..step * 32 + cfg.top_k];
            let sum: f32 = row.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "slot {c} step {step} probs sum {sum}"
            );
            if greedy {
                assert!(row.iter().all(|&p| p == 0.0 || p == 1.0));
            }
        }
    }
}

#[test]
fn multi_slot_candidate_selector_greedy_c4_steps7_matches_per_slot() {
    check_selector([0.0; 4], [0; 4]);
}

#[test]
fn multi_slot_candidate_selector_t02_c4_steps7_matches_per_slot() {
    check_selector([5.0; 4], [0; 4]);
    // Mixed per-slot sampling: slot 1 greedy by temperature, slot 2 greedy by rng[3] flag.
    check_selector([5.0, 0.0, 5.0, 2.0], [0, 0, 1, 0]);
}

// ---------------------------------------------------------------------------------------------
// Batched shortlist NVFP4 lm_head Top-K partials
// ---------------------------------------------------------------------------------------------

struct ShortlistW<'a> {
    w_u8: &'a [u8],
    w_scale: &'a [u8],
    tensor_scale: f32,
    ids: &'a [i32],
    k: usize,
}

impl ShortlistW<'_> {
    fn logit(&self, row: usize, x: &[f32]) -> f32 {
        let k = self.k;
        let mut acc = 0.0f32;
        for gi in 0..k / 16 {
            let sc = decode_fp8_e4m3(self.w_scale[row * (k / 16) + gi]);
            let mut s = 0.0f32;
            for e in 0..16 {
                let kk = gi * 16 + e;
                let byte = self.w_u8[row * (k / 2) + kk / 2];
                let nib = if kk % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                s += decode_nvfp4_e2m1(nib) * x[kk];
            }
            acc += s * sc;
        }
        acc * self.tensor_scale
    }
}

/// Block bx's Top-K over the shortlist entries its 8 warps scan (idx = bx * 8 + w + m * grid_x * 8),
/// descending with lowest-id ties, padded with (-inf, -1).
fn shortlist_block_topk(
    w: &ShortlistW<'_>,
    x: &[f32],
    bx: usize,
    grid_x: usize,
    top_k: usize,
) -> Vec<(f32, i32)> {
    let mut cands: Vec<(f32, i32)> = (0..w.ids.len())
        .filter(|idx| (idx % (grid_x * 8)) / 8 == bx)
        .map(|idx| (w.logit(w.ids[idx] as usize, x), w.ids[idx]))
        .collect();
    cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    cands.resize(top_k, (f32::NEG_INFINITY, -1));
    cands.truncate(top_k);
    cands
}

/// Single V21 launch, 1 <= B <= 8: partials [B, grid_x, top_k].
fn shortlist_topk_v21_ref(
    w: &ShortlistW<'_>,
    x: &[f32],
    b: usize,
    top_k: usize,
    grid_x: usize,
) -> (Vec<f32>, Vec<i32>) {
    assert!((1..=8).contains(&b));
    let mut vals = vec![0.0f32; b * grid_x * top_k];
    let mut ids = vec![0i32; b * grid_x * top_k];
    for bi in 0..b {
        for bx in 0..grid_x {
            let list = shortlist_block_topk(w, &x[bi * w.k..(bi + 1) * w.k], bx, grid_x, top_k);
            for (r, (v, id)) in list.into_iter().enumerate() {
                vals[(bi * grid_x + bx) * top_k + r] = v;
                ids[(bi * grid_x + bx) * top_k + r] = id;
            }
        }
    }
    (vals, ids)
}

/// V25 grid (grid_x, ceil(B / 8)): slice by = tokens b_base .. b_base + b_cnt.
fn shortlist_topk_batched_ref(
    w: &ShortlistW<'_>,
    x: &[f32],
    b: usize,
    top_k: usize,
    grid_x: usize,
) -> (Vec<f32>, Vec<i32>) {
    assert!((1..=512).contains(&b) && (1..=32).contains(&top_k));
    let eff_k = top_k;
    let mut vals = vec![f32::NAN; b * grid_x * eff_k];
    let mut ids = vec![i32::MIN; b * grid_x * eff_k];
    for by in 0..b.div_ceil(8) {
        let b_base = by * 8;
        let b_cnt = (b - b_base).min(8);
        for bx in 0..grid_x {
            for bi in 0..b_cnt {
                let xt = &x[(b_base + bi) * w.k..(b_base + bi + 1) * w.k];
                for (r, (v, id)) in shortlist_block_topk(w, xt, bx, grid_x, top_k)
                    .into_iter()
                    .enumerate()
                {
                    let o = (b_base + bi) * grid_x * eff_k + bx * eff_k + r;
                    vals[o] = v;
                    ids[o] = id;
                }
            }
        }
    }
    (vals, ids)
}

#[test]
fn batched_shortlist_lmhead_b21_three_slots_matches_per_slot_launches() {
    let (vocab, k, shortlist_len, top_k, grid_x, b) =
        (400usize, 256usize, 150usize, 8usize, 5usize, 21usize);
    let w_u8: Vec<u8> = (0..vocab * k / 2)
        .map(|i| ((i * 131 + 7) % 256) as u8)
        .collect();
    let w_scale: Vec<u8> = deterministic_vec(vocab * k / 16, 91, 1.0)
        .into_iter()
        .map(|v| encode_fp8_e4m3(0.25 + v.abs()))
        .collect();
    let ids: Vec<i32> = (0..shortlist_len)
        .map(|i| ((i * 97 + 13) % vocab) as i32)
        .collect();
    let w = ShortlistW {
        w_u8: &w_u8,
        w_scale: &w_scale,
        tensor_scale: 0.75,
        ids: &ids,
        k,
    };
    let x: Vec<f32> = deterministic_vec(b * k, 92, 1.0)
        .into_iter()
        .map(|v| f16::from_f32(v).to_f32())
        .collect();

    let (bv, bi) = shortlist_topk_batched_ref(&w, &x, b, top_k, grid_x);
    assert!(
        bv.iter().all(|v| !v.is_nan()) && bi.iter().all(|&i| i != i32::MIN),
        "full coverage"
    );

    // 3 slots x 7 drafts, launched as V21 calls of <= 8 tokens.
    for base in (0..b).step_by(8) {
        let cnt = (b - base).min(8);
        let (sv, si) = shortlist_topk_v21_ref(&w, &x[base * k..], cnt, top_k, grid_x);
        let span = base * grid_x * top_k..(base + cnt) * grid_x * top_k;
        assert_bits_eq(&bv[span.clone()], &sv, "partial vals");
        assert_eq!(&bi[span], &si[..], "partial ids");
    }

    // Merging each token's partials gives the brute-force shortlist Top-K.
    for t in 0..b {
        let mut merged: Vec<(f32, i32)> = (0..grid_x * top_k)
            .map(|j| (bv[t * grid_x * top_k + j], bi[t * grid_x * top_k + j]))
            .filter(|p| p.1 >= 0)
            .collect();
        merged.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut brute: Vec<(f32, i32)> = ids
            .iter()
            .map(|&id| (w.logit(id as usize, &x[t * k..(t + 1) * k]), id))
            .collect();
        brute.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        assert_eq!(&merged[..top_k], &brute[..top_k], "token {t} global top-k");
    }
}

#[test]
fn dflash2_rope_fp64_precision_at_1m_context() {
    // 1. Both DFlash2 RoPE kernels (V15 single-stream and V25 multi-slot) must compute
    //    `inv_freq`, `pos * inv_freq`, and 2*pi range reduction in `double` precision so
    //    512K..1M context positions do not suffer float32 mantissa cancellation.
    let v25_src = include_str!("../kernels/qwen4_sm120_pro6000_dflash2.cuh");
    let v15_src = include_str!("../kernels/qwen4_sm120.cu");

    let extract = |src: &str, sym: &str| -> String {
        let start = src
            .find(&format!("void {sym}("))
            .unwrap_or_else(|| panic!("missing kernel `{sym}`"));
        let tail = &src[start..];
        let end = tail[1..]
            .find("\nextern \"C\" __global__")
            .map(|i| i + 1)
            .unwrap_or(tail.len());
        tail[..end].to_string()
    };

    let rope25 = extract(v25_src, "dflash2_qk_norm_rope_multi_slot_v25_sm120");
    let rope15 = extract(v15_src, "dflash2_qk_norm_rope_kv_write_v15_sm120");

    for (name, body) in [
        ("dflash2_qk_norm_rope_multi_slot_v25_sm120", &rope25),
        ("dflash2_qk_norm_rope_kv_write_v15_sm120", &rope15),
    ] {
        assert!(
            body.contains("const double inv_freq =")
                && (body.contains("const double inv_freq = exp(")
                    || body.contains("kDflash2InvFreq64[pair]"))
                && body.contains("const double ang = (double)pos * inv_freq;")
                && !body.contains("const float inv_freq")
                && !body.contains("const float ang")
                && body.contains("rint(")
                && !body.contains("rintf("),
            "{name} must compute inv_freq, pos * inv_freq, and 2*pi range reduction in FP64 double"
        );
    }

    // 2. Numerical proof at pos = 524_288 and pos = 1_048_576:
    //    FP32 phase computation drifts by > 1e-2 rad at 1M, while FP64 range-reduced phase
    //    matches exact f64 sin/cos within 1e-6 across all 64 pairs.
    let theta_f64 = 10_000_000.0f64;
    let theta_f32 = 10_000_000.0f32;
    let two_pi_f64 = std::f64::consts::TAU;
    let inv_two_pi_f64 = 1.0f64 / two_pi_f64;
    let two_pi_f32 = std::f32::consts::TAU;

    let mut max_f32_err = 0.0f64;
    let mut max_f64_err = 0.0f64;
    for pos in [524_288i32, 1_048_576i32] {
        for pair in 0..64usize {
            // Exact reference
            let inv_exact = (-(2.0 * pair as f64 / 128.0) * theta_f64.ln()).exp();
            let ang_exact = pos as f64 * inv_exact;
            let (s_ref, c_ref) = ang_exact.sin_cos();

            // Kernel FP64 range reduction -> f32 sin_cos
            let red_f64 = (ang_exact - (ang_exact * inv_two_pi_f64).round_ties_even() * two_pi_f64) as f32;
            let (s_f64, c_f64) = red_f64.sin_cos();
            max_f64_err = max_f64_err
                .max((s_f64 as f64 - s_ref).abs())
                .max((c_f64 as f64 - c_ref).abs());

            // Broken FP32 phase computation
            let inv_f32 = (-(2.0f32 * pair as f32 / 128.0f32) * theta_f32.ln()).exp();
            let ang_f32 = pos as f32 * inv_f32;
            let red_f32 = ang_f32 - (ang_f32 * (1.0f32 / two_pi_f32)).round_ties_even() * two_pi_f32;
            let (s_f32, c_f32) = red_f32.sin_cos();
            max_f32_err = max_f32_err
                .max((s_f32 as f64 - s_ref).abs())
                .max((c_f32 as f64 - c_ref).abs());
        }
    }
    assert!(
        max_f32_err > 1e-2,
        "expected FP32 phase error > 1e-2 at 1M context, got {max_f32_err}"
    );
    assert!(
        max_f64_err < 1e-6,
        "FP64 range-reduced RoPE must stay within 1e-6 at 512K..1M, got {max_f64_err}"
    );
}

#[test]
fn pro6000_kernel_audit_fixes_v30_splits_1024_shortlist_and_64bit_splitkv() {
    // Bug 1: V30/V31/V33 LM-head kernels must allow runtime nvb up to 564 (covering 188-SM PRO 6000
    // 2x=376 and 3x=564 splits) while preserving legacy `#define V30_LM_MAX_SPLITS 340` for 5090 tests.
    let v30 = include_str!("../kernels/qwen4_sm120_v30.cuh");
    let v31 = include_str!("../kernels/qwen4_sm120_v31.cuh");
    let v33 = include_str!("../kernels/qwen4_sm120_v33.cuh");
    assert!(
        v30.contains("#define V30_LM_MAX_SPLITS 340"),
        "must preserve legacy V30_LM_MAX_SPLITS 340 constant"
    );
    assert!(
        v30.contains("#define V30_LM_MAX_SPLITS_RUNTIME 564"),
        "v30 must define V30_LM_MAX_SPLITS_RUNTIME 564 for 188-SM PRO 6000"
    );
    for (name, src) in [("v30", v30), ("v31", v31), ("v33", v33)] {
        assert!(
            src.contains("nvb > V30_LM_MAX_SPLITS_RUNTIME"),
            "{name} must guard nvb against V30_LM_MAX_SPLITS_RUNTIME (564), not 340"
        );
    }

    // Bug 2: V25 and V29 batched shortlist lm_head must accept B up to 1024 (C=64 x K=16 on PRO 6000).
    let v25 = include_str!("../kernels/qwen4_sm120_pro6000_dflash2.cuh");
    let v29 = include_str!("../kernels/qwen4_sm120_v29.cuh");
    assert!(
        v25.contains("if (B < 1 || B > 1024 || shortlist_len <= 0"),
        "gemv_nvfp4_shortlist_lmhead_topk_batched_v25_sm120 must allow B <= 1024 (C=64 x K=16)"
    );
    assert!(
        v29.contains("if (B < 1 || B > 1024 || top_k <= 0"),
        "dflash2_shortlist_lmhead_dynlen_v29_sm120 must allow B <= 1024 (C=64 x K=16)"
    );

    // Bug 3: fused_full_attn_decode_fp8_d256_impl must use int64_t for kp_start/kp_end split math.
    let sm120 = include_str!("../kernels/qwen4_sm120.cu");
    let impl_pos = sm120
        .find("void fused_full_attn_decode_fp8_d256_impl(")
        .expect("fused_full_attn_decode_fp8_d256_impl");
    let impl_body = &sm120[impl_pos..impl_pos + 1600];
    assert!(
        impl_body.contains("(int64_t)total_kv * split_id")
            && impl_body.contains("(int64_t)total_kv * (split_id + 1)"),
        "fused_full_attn_decode_fp8_d256_impl must use 64-bit split range arithmetic"
    );
}
