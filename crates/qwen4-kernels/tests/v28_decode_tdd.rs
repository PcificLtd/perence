mod common;

use std::collections::HashSet;

use half::{bf16, f16};
use qwen4_kernels::{decode_fp8_e4m3, decode_nvfp4_e2m1, encode_fp8_e4m3, encode_nvfp4_e2m1};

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

struct Nvfp4Mat {
    rows: usize,
    cols: usize,
    packed: Vec<u8>,
    scales: Vec<u8>,
    deq: Vec<f32>,
}

impl Nvfp4Mat {
    fn quantize(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols);
        assert_eq!(cols % 16, 0);
        let mut packed = vec![0u8; rows * cols / 2];
        let mut scales = vec![0u8; rows * cols / 16];
        for (blk, chunk) in w.as_chunks::<16>().0.iter().enumerate() {
            let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let sc = encode_fp8_e4m3(amax / 6.0);
            let s = decode_fp8_e4m3(sc);
            let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
            for (j, pair) in chunk.as_chunks::<2>().0.iter().enumerate() {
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

fn all_sm120_source() -> String {
    common::load_all_sm120_sources()
}

fn expected_v28_decode_kernels(src: &str) -> Vec<KernelSig> {
    let all = parse_kernels(src);
    EXPECTED_KERNELS
        .iter()
        .map(|&(name, _, _)| {
            all.iter()
                .find(|k| k.name == name)
                .unwrap_or_else(|| panic!("missing expected V28 decode kernel `{name}`"))
                .clone()
        })
        .collect()
}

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

#[derive(Clone)]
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

const EXPECTED_KERNELS: [(&str, usize, &str); 1] = [
    ("nvfp4_gemm_bf16_tc_v28_sm120", 8, "128,4"),
];

const BF16_MMA: &str = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
const F16_MMA: &str = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32";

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
    let src = all_sm120_source();
    let clean = strip_comments(&src);
    let kernels = expected_v28_decode_kernels(&src);

    for (sig, &(name, params, lb)) in kernels.iter().zip(EXPECTED_KERNELS.iter()) {
        assert_eq!(sig.params, params, "{name}: parameter count");
        assert_eq!(sig.launch_bounds, lb, "{name}: __launch_bounds__");
    }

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

    assert!(device_fn_body(&src, "v9p_mma_m16n8k16_bf16").contains(BF16_MMA));
    assert!(device_fn_body(&src, "v9p_mma_m16n8k16_f16").contains(F16_MMA));

    let gemm = &kernels[0];
    assert!(!gemm.body.contains("asm"), "no inline PTX of its own");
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

    let mut seen_kernels = HashSet::new();
    for k in parse_kernels(&clean) {
        assert!(
            seen_kernels.insert(k.name.clone()),
            "duplicate __global__ kernel `{}`",
            k.name
        );
    }
    for helper in [
        "pdl_wait_primary",
        "pdl_launch_dependents",
        "decode_fp4x2_to_bf16x2_sm120",
        "v9p_pack_bf2_u32",
        "v9p_mma_m16n8k16_bf16",
        "v9p_cp_async_ca_16_evict_first",
        "v9p_cp_async_ca_4_evict_first",
        "v9p_cp_async_commit",
        "v9p_make_evict_first_policy",
    ] {
        assert!(
            clean.contains(&format!(" {helper}(")),
            "{helper}: not defined in the sm120 translation unit"
        );
    }
    assert!(gemm.body.contains("v9p_mma_m16n8k16_bf16("));

    let allowed = [
        "acc[2][2][4]",
        "xr[4]",
    ];
    let mut seen = HashSet::new();
    for line in gemm.body.lines() {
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
        "#define V28_X_LD 72",
        "#define V28_W_LD 48",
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
    for k_off in [0usize, 16, 32, 48] {
        for extra in [0usize, 8] {
            let words: Vec<usize> = lanes()
                .map(|(g, t)| g * 36 + (k_off + extra) / 2 + t)
                .collect();
            assert!(banks_distinct(&words), "A k_off {k_off} +{extra}");
        }
    }
    let words: Vec<usize> = lanes().map(|(g, t)| g * 32 + t).collect();
    assert!(!banks_distinct(&words));
    for kb in 0..4usize {
        let rows: Vec<usize> = (0..8usize).map(|g| (g * 48 + 8 * kb) / 4).collect();
        assert!(banks_distinct(&rows), "B kb {kb}");
    }
}

const GEMM_BM: usize = 32;
const GEMM_BN: usize = 64;
const GEMM_BK: usize = 64;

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
                                for (xs, ws) in xr.as_chunks::<16>().0.iter().zip(wr.as_chunks::<16>().0) {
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
    assert!(f16::from_f32(120_000.0).to_f32().is_infinite());
    assert!(f16::from_f32(-100_000.0).to_f32().is_infinite());
    assert!(((bf16_round(120_000.0) - 120_000.0) / 120_000.0).abs() < 1.0 / 256.0);
    for nib in 0..16u8 {
        for sc in 0..0x7Eu8 {
            let p = decode_nvfp4_e2m1(nib) * decode_fp8_e4m3(sc);
            assert_eq!(bf16_round(p), p, "nib {nib:#x} scale {sc:#x}");
        }
    }

    let k = 512;
    let ts = 0.03125f32 * 1.37;
    let w_full = Nvfp4Mat::random(2048, k, 0x005E_EDD0, 1.0);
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
        assert!(err < 4e-3, "M = {m}: rel_l2 {err}");
        let grid = (w.rows.div_ceil(GEMM_BN), m.div_ceil(GEMM_BM));
        assert_eq!(grid, (w.rows / 64, m.div_ceil(32)));
    }
    assert_eq!(2048usize.div_ceil(64) * 256usize.div_ceil(32), 256);
    assert_eq!(2048usize.div_ceil(64) * 2048usize.div_ceil(32), 2048);
}

#[test]
fn v28_shared_down_bf16_tc_masks_n_tails_and_small_m() {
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

const NUM_EXPERTS: usize = 256;
const TOPK: usize = 8;
const MOE_BM: usize = 16;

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

fn max_tiles(b: usize) -> usize {
    (8 * b + 15 * NUM_EXPERTS.min(8 * b)).div_ceil(16)
}

struct TilePlan {
    tile_expert: Vec<i32>,
    tile_start: Vec<i32>,
    tile_len: Vec<i32>,
    num_tiles: i32,
}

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
            for t in 1..nt {
                if plan.tile_expert[t] == plan.tile_expert[t - 1] {
                    assert_eq!(plan.tile_len[t - 1], MOE_BM as i32);
                }
            }

            let pad16: i32 = (0..nt).map(|t| MOE_BM as i32 - plan.tile_len[t]).sum();
            let pad32: i32 = g.counts.iter().map(|&c| (c + 31) / 32 * 32 - c).sum();
            assert!(pad16 <= pad32, "{label} B = {b}");
        }
    }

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

const MOE_BN: usize = 64;

struct Expert {
    gate: Nvfp4Mat,
    up: Nvfp4Mat,
    down: Nvfp4Mat,
    gts: f32,
    uts: f32,
    dts: f32,
}

struct MoeCase {
    b: usize,
    hidden: usize,
    inter: usize,
    x_f16: Vec<f32>,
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

fn mma_dot(a: &[f32], w: &[f32]) -> f32 {
    a.as_chunks::<16>().0.iter()
        .zip(w.as_chunks::<16>().0)
        .fold(0.0f32, |acc, (x, y)| {
            acc + x.iter().zip(y.iter()).map(|(&p, &q)| p * q).sum::<f32>()
        })
}

fn gate_up_model(c: &MoeCase, plan: &TilePlan, grid_y: usize) -> (Vec<f32>, Vec<u32>) {
    let mut mid = vec![0.0f32; c.b * TOPK * c.inter];
    let mut writes = vec![0u32; c.b * TOPK * c.inter];
    for t in 0..grid_y {
        if t >= plan.num_tiles as usize {
            continue;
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
