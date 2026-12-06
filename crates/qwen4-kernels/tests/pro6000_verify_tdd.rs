//! Wave 1A-2 (RTX PRO 6000 Blackwell sm_120a) TDD for the V25 batched multi-slot multi-token
//! verify kernels in `kernels/qwen4_sm120_pro6000_verify.cuh`:
//!   - source ABI checks (names, parameter counts, launch bounds, PDL hooks, 64-slot caps,
//!     no duplicate symbols against `qwen4_sm120.cu`),
//!   - exact CPU models of every kernel checked against sequential single-token references.

use std::collections::HashSet;
use std::path::PathBuf;

use half::bf16;
use qwen4_kernels::{
    GdnSm120VerifyPingPongIo, StochasticVerifyParams, TopKFilterParams, decode_fp8_e4m3,
    encode_fp8_e4m3, fused_linear_attn_verify_pingpong_sm120_d128_ref, gdn_replay_all30_sm120_ref,
    gdn_rmsnorm_silu_gate_d128_ref, gpu_mtp_stochastic_verify_ref,
    gpu_topk_softmax_filter_reduce_ref, philox_u01_ref,
};

// ============================================================================
// Shared helpers
// ============================================================================

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        out.push((bits * 2.0 - 1.0) * scale);
    }
    out
}

fn deterministic_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    deterministic_vec(len, seed, scale)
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

fn bf16_to_f32(v: &[bf16]) -> Vec<f32> {
    v.iter().map(|x| x.to_f32()).collect()
}

// ============================================================================
// Source ABI checks
// ============================================================================

const CUH: &str = "qwen4_sm120_pro6000_verify.cuh";

fn kernel_source(filename: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("kernels")
        .join(filename);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Removes `//` line comments and `/* */` block comments (CUDA sources here have no string
/// literals containing `//` apart from `extern "C"`).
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

const EXPECTED_KERNELS: [(&str, usize, &str); 10] = [
    ("gdn_conv1d_silu_multi_slot_verify_v25_sm120", 7, "256,4"),
    ("gdn_conv_rollback_all30_multi_slot_v25_sm120", 7, "256,4"),
    ("gdn_verify_pingpong_multi_slot_v25_sm120", 18, "128,8"),
    ("gdn_replay_all30_multi_slot_v25_sm120", 10, "128,8"),
    (
        "full_attn_prep_mrope_kv_paged_verify_v25_sm120",
        20,
        "256,4",
    ),
    ("full_attn_paged_fp8_verify_tc_v25_sm120", 17, "128,4"),
    ("ple_engram_layer1_verify_multi_slot_v25_sm120", 12, "256,4"),
    ("ple_conv_rollback_multi_slot_v25_sm120", 6, "256,4"),
    ("gpu_logits_topk32_stage1_v25_sm120", 7, "256,4"),
    ("lmhead_stoch_verify_multi_slot_v25_sm120", 17, "256,2"),
];

#[test]
fn v25_cuh_declares_exactly_the_ten_kernels_with_exact_param_counts() {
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
fn v25_every_kernel_is_pdl_enabled() {
    for sig in parse_kernels(&kernel_source(CUH)) {
        let wait = sig.body.find("pdl_wait_primary();");
        let launch = sig.body.rfind("pdl_launch_dependents();");
        assert!(wait.is_some(), "{}: missing pdl_wait_primary", sig.name);
        assert!(
            launch.is_some(),
            "{}: missing pdl_launch_dependents",
            sig.name
        );
        assert!(wait < launch, "{}: launch_dependents before wait", sig.name);
    }
}

#[test]
fn v25_has_64_slot_and_16_token_caps_and_no_16_slot_caps() {
    let src = kernel_source(CUH);
    assert!(src.contains("#define V25_MAX_SLOTS 64"));
    assert!(src.contains("#define V25_MAX_K 16"));
    let clean = strip_comments(&src);
    for banned in ["c >= 16", "C > 16", "c < 16", "B > 8", "16-slot"] {
        assert!(!clean.contains(banned), "hardcoded cap `{banned}` remains");
    }
    for sig in parse_kernels(&src) {
        if sig.name.starts_with("gpu_logits_topk32") {
            continue;
        }
        assert!(
            sig.body.contains("V25_MAX_SLOTS") && sig.body.contains("V25_MAX_K"),
            "{}: missing 64-slot / 16-token guard",
            sig.name
        );
    }
}

/// The engine uploads one explicit mRoPE position per verify row (`[C * K]`, row `c * K + k`),
/// the same per-row layout every other attention prep kernel reads. With slot bases `[0, 64]` and
/// `K = 4` that is `[0, 1, 2, 3, 64, 65, 66, 67]`; slot 1 must rotate at `64..=67`. Reading a
/// per-slot base (`pos_t[c] + k`) from that layout would rotate slot 1 at `1..=4`.
#[test]
fn v25_prep_rotates_every_verify_row_at_its_own_uploaded_position() {
    let prep = parse_kernels(&kernel_source(CUH))
        .into_iter()
        .find(|k| k.name == "full_attn_prep_mrope_kv_paged_verify_v25_sm120")
        .expect("V25 prep kernel");
    let body: String = prep.body.split_whitespace().collect();
    for axis in ["pos_t", "pos_h", "pos_w"] {
        assert!(
            body.contains(&format!("{axis}[row_idx]")),
            "{axis}: verify row must read its own uploaded position"
        );
        assert!(
            !body.contains(&format!("{axis}[c]")),
            "{axis}: a per-slot base read mis-rotates every slot after the first"
        );
    }
}

#[test]
fn v25_defines_no_symbol_already_in_the_including_translation_unit() {
    let cuh = strip_comments(&kernel_source(CUH));
    let base = [
        kernel_source("qwen4_sm120.cu"),
        kernel_source("qwen4_sm121.cu"),
        kernel_source("qwen4_sm120_prefill.cu"),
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
    assert_eq!(
        unique.len(),
        defined.len(),
        "duplicate definitions inside the .cuh"
    );
    for name in &defined {
        assert!(
            name.contains("V25") || name.contains("v25"),
            "{name}: not V25-namespaced"
        );
        assert!(
            !base.contains(name.as_str()),
            "{name}: already defined by qwen4_sm120.cu"
        );
    }

    for helper in [
        "pdl_wait_primary",
        "pdl_launch_dependents",
        "silu_f",
        "sigmoid_f",
        "warp_reduce_sum",
        "warp_reduce_max_sm120",
        "warp_reduce_sum_all_sm120",
        "f32_to_fp8_e4m3_sm120",
        "mrope_sincos_d64",
        "mma_m16n8k16_f16_acc_v20_sm120",
        "mma_m16n8k16_f16_v17_sm120",
        "lds_u32_v20_sm120",
        "pack_h2_v20_sm120",
        "kv_tile_st_v20_sm120",
        "shfl_xor8_max_v20_sm120",
        "philox_u01_sm120",
        "warp_topk_insert_sm120",
        "block_merge_warps_topk_sm120",
        "stoch_head_v13_sm120",
        "stoch_pick_v13_sm120",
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
    for define in ["V20_KV_STRIDE", "V20_P_STRIDE"] {
        assert!(base.contains(&format!("#define {define}")));
    }
}

#[test]
fn v25_kernels_keep_only_compile_time_indexed_register_arrays() {
    // Zero-stack rule: per-thread arrays are only the fixed-size register tiles of the reference
    // kernels, each indexed by fully unrolled loops.
    let allowed = [
        "s_reg[8]",
        "q[8]",
        "kv[8]",
        "qf[4][4]",
        "o_acc[8][4]",
        "sc[2][4]",
    ];
    for sig in parse_kernels(&kernel_source(CUH)) {
        for line in sig.body.lines() {
            let t = line.trim_start();
            if t.starts_with("__shared__") || !t.ends_with(';') {
                continue;
            }
            for ty in ["float ", "int ", "int32_t ", "uint32_t ", "unsigned "] {
                let Some(rest) = t.strip_prefix(ty) else {
                    continue;
                };
                for decl in rest.trim_end_matches(';').split(',') {
                    let decl = decl.trim();
                    if decl.contains('[') && !decl.contains('=') && !decl.contains('(') {
                        assert!(
                            allowed.contains(&decl),
                            "{}: local array `{decl}`",
                            sig.name
                        );
                    }
                }
            }
        }
    }
}

// ============================================================================
// V25-1 / V25-2: GDN conv1d + rollback
// ============================================================================

const GDN_CH: usize = 8192;

fn gdn_conv_tap(s0: f32, s1: f32, s2: f32, x: f32, w: &[bf16]) -> f32 {
    let (w0, w1, w2, w3) = (w[0].to_f32(), w[1].to_f32(), w[2].to_f32(), w[3].to_f32());
    silu(s0.mul_add(w0, s1.mul_add(w1, s2.mul_add(w2, x * w3))))
}

/// Sequential single-token conv (`gdn_decode_multi_slot_v13_sm120` conv path): in-place shift.
fn gdn_conv_step_ref(state: &mut [f32], conv_w: &[bf16], x: &[f32], y: &mut [f32]) {
    for (ch, (st, (&xv, yv))) in state
        .chunks_exact_mut(3)
        .zip(x.iter().zip(y.iter_mut()))
        .enumerate()
    {
        *yv = gdn_conv_tap(st[0], st[1], st[2], xv, &conv_w[ch * 4..ch * 4 + 4]);
        st[0] = st[1];
        st[1] = st[2];
        st[2] = xv;
    }
}

/// CPU model of `gdn_conv1d_silu_multi_slot_verify_v25_sm120` (states are read-only).
fn gdn_conv1d_multi_slot_verify_model(
    qkv_raw: &[f32],
    conv_w: &[bf16],
    states: &[Vec<f32>],
    k: usize,
    qkv_out: &mut [f32],
    hist: &mut [f32],
) {
    for (c, st) in states.iter().enumerate() {
        for ch in 0..GDN_CH {
            let (mut s0, mut s1, mut s2) = (st[ch * 3], st[ch * 3 + 1], st[ch * 3 + 2]);
            let h = |i: usize| (c * (k + 3) + i) * GDN_CH + ch;
            hist[h(0)] = s0;
            hist[h(1)] = s1;
            hist[h(2)] = s2;
            for t in 0..k {
                let row = (c * k + t) * GDN_CH + ch;
                let x0 = qkv_raw[row];
                qkv_out[row] = gdn_conv_tap(s0, s1, s2, x0, &conv_w[ch * 4..ch * 4 + 4]);
                hist[h(t + 3)] = x0;
                s0 = s1;
                s1 = s2;
                s2 = x0;
            }
        }
    }
}

/// CPU model of `gdn_conv_rollback_all30_multi_slot_v25_sm120`.
fn gdn_conv_rollback_model(
    hist_pool: &[f32],
    state_table: &mut [Vec<f32>],
    num_accepted: &[i32],
    max_slots_stride: usize,
    num_layers: usize,
    k: usize,
) {
    let c_count = num_accepted.len();
    for layer in 0..num_layers {
        for (c, &acc) in num_accepted.iter().enumerate() {
            let adv = acc.clamp(0, k as i32) as usize;
            let st = &mut state_table[layer * max_slots_stride + c];
            for ch in 0..GDN_CH {
                for j in 0..3 {
                    st[ch * 3 + j] =
                        hist_pool[((layer * c_count + c) * (k + 3) + adv + j) * GDN_CH + ch];
                }
            }
        }
    }
}

#[test]
fn v25_gdn_conv_multi_slot_verify_and_rollback_match_sequential_bit_for_bit() {
    let (num_layers, c_count, k, max_slots_stride) = (3usize, 4usize, 6usize, 64usize);
    let num_accepted = [1i32, 3, 6, 4];
    let conv_w = deterministic_bf16(GDN_CH * 4, 11, 0.6);

    let mut state_table: Vec<Vec<f32>> = vec![Vec::new(); num_layers * max_slots_stride];
    for layer in 0..num_layers {
        for c in 0..c_count {
            state_table[layer * max_slots_stride + c] =
                deterministic_vec(GDN_CH * 3, 100 + (layer * 64 + c) as u64, 1.5);
        }
    }
    let snapshot = state_table.clone();
    let slice_len = c_count * (k + 3) * GDN_CH;
    let mut hist_pool = vec![0.0f32; num_layers * slice_len];
    let mut expected_post: Vec<Vec<f32>> = vec![Vec::new(); num_layers * c_count];

    for layer in 0..num_layers {
        let qkv_raw = deterministic_vec(c_count * k * GDN_CH, 500 + layer as u64, 2.0);
        let mut qkv_out = vec![0.0f32; c_count * k * GDN_CH];
        let states: Vec<Vec<f32>> = (0..c_count)
            .map(|c| state_table[layer * max_slots_stride + c].clone())
            .collect();
        gdn_conv1d_multi_slot_verify_model(
            &qkv_raw,
            &conv_w,
            &states,
            k,
            &mut qkv_out,
            &mut hist_pool[layer * slice_len..(layer + 1) * slice_len],
        );

        for c in 0..c_count {
            let mut seq_state = states[c].clone();
            let mut y = vec![0.0f32; GDN_CH];
            for t in 0..k {
                let row = (c * k + t) * GDN_CH;
                gdn_conv_step_ref(&mut seq_state, &conv_w, &qkv_raw[row..row + GDN_CH], &mut y);
                assert_bits_eq(
                    &qkv_out[row..row + GDN_CH],
                    &y,
                    &format!("conv y l{layer} c{c} t{t}"),
                );
                if t + 1 == num_accepted[c] as usize {
                    expected_post[layer * c_count + c] = seq_state.clone();
                }
            }
        }
    }
    assert_eq!(
        state_table, snapshot,
        "verify must leave the pre-step conv state untouched"
    );

    gdn_conv_rollback_model(
        &hist_pool,
        &mut state_table,
        &num_accepted,
        max_slots_stride,
        num_layers,
        k,
    );
    for layer in 0..num_layers {
        for c in 0..c_count {
            assert_bits_eq(
                &state_table[layer * max_slots_stride + c],
                &expected_post[layer * c_count + c],
                &format!("conv rollback l{layer} c{c}"),
            );
        }
        for c in c_count..max_slots_stride {
            assert!(
                state_table[layer * max_slots_stride + c].is_empty(),
                "unused slot touched"
            );
        }
    }
}

// ============================================================================
// V25-3 / V25-4: GDN ping-pong verify + replay-on-reject
// ============================================================================

const GDN_STATE: usize = 32 * 128 * 128;
const GDN_LOG_KV: usize = 48 * 128;

struct GdnVerifyInputs<'a> {
    qkv: &'a [f32],
    a_proj: &'a [f32],
    b_proj: &'a [f32],
    a_log: &'a [bf16],
    dt_bias: &'a [bf16],
}

struct GdnVerifyOut {
    ssm_out: Vec<Vec<bf16>>,
    raw_out: Vec<f32>,
    kv_log: Vec<bf16>,
    gb_log: Vec<f32>,
}

fn gdn_single_slot_verify(
    inp: &GdnVerifyInputs<'_>,
    rows: std::ops::Range<usize>,
    ssm_in: &[bf16],
) -> (Vec<bf16>, Vec<f32>, Vec<bf16>, Vec<f32>) {
    let n = rows.len();
    let mut ssm_out = vec![bf16::ZERO; GDN_STATE];
    let mut raw = vec![0.0f32; n * 4096];
    let mut kv_log = vec![bf16::ZERO; n.saturating_sub(1) * GDN_LOG_KV];
    let mut gb_log = vec![0.0f32; n.saturating_sub(1) * 64];
    let mut io = GdnSm120VerifyPingPongIo {
        qkv: &inp.qkv[rows.start * GDN_CH..rows.end * GDN_CH],
        a_proj: &inp.a_proj[rows.start * 32..rows.end * 32],
        b_proj: &inp.b_proj[rows.start * 32..rows.end * 32],
        a_log: inp.a_log,
        dt_bias: inp.dt_bias,
        ssm_in,
        ssm_out: &mut ssm_out,
        raw_out: &mut raw,
        replay_kv_log: Some(&mut kv_log),
        replay_gb_log: Some(&mut gb_log),
    };
    fused_linear_attn_verify_pingpong_sm120_d128_ref(n, &mut io).unwrap();
    (ssm_out, raw, kv_log, gb_log)
}

/// CPU model of `gdn_verify_pingpong_multi_slot_v25_sm120` (pre-norm part): block (vh, tile, c)
/// runs the V14 single-slot body over rows c * K .. c * K + K - 1 and logs into slot c's region.
fn gdn_verify_multi_slot_model(
    inp: &GdnVerifyInputs<'_>,
    ssm_in: &[Vec<bf16>],
    k: usize,
    max_log_steps: usize,
) -> GdnVerifyOut {
    let c_count = ssm_in.len();
    let mut out = GdnVerifyOut {
        ssm_out: Vec::with_capacity(c_count),
        raw_out: vec![0.0f32; c_count * k * 4096],
        kv_log: vec![bf16::ZERO; c_count * max_log_steps * GDN_LOG_KV],
        gb_log: vec![0.0f32; c_count * max_log_steps * 64],
    };
    for (c, s_in) in ssm_in.iter().enumerate() {
        let (s_out, raw, kv, gb) = gdn_single_slot_verify(inp, c * k..(c + 1) * k, s_in);
        out.ssm_out.push(s_out);
        out.raw_out[c * k * 4096..(c + 1) * k * 4096].copy_from_slice(&raw);
        let steps = (k - 1).min(max_log_steps);
        let kv_base = c * max_log_steps * GDN_LOG_KV;
        out.kv_log[kv_base..kv_base + steps * GDN_LOG_KV]
            .copy_from_slice(&kv[..steps * GDN_LOG_KV]);
        let gb_base = c * max_log_steps * 64;
        out.gb_log[gb_base..gb_base + steps * 64].copy_from_slice(&gb[..steps * 64]);
    }
    out
}

struct ReplayCfg {
    max_slots_stride: usize,
    max_log_steps: usize,
    num_layers: usize,
    c_count: usize,
    k: usize,
}

/// CPU model of `gdn_replay_all30_multi_slot_v25_sm120`.
fn gdn_replay_multi_slot_model(
    cfg: &ReplayCfg,
    ssm_in_table: &[Vec<bf16>],
    ssm_out_table: &mut [Vec<bf16>],
    kv_pool: &[bf16],
    gb_pool: &[f32],
    num_accepted: &[i32],
) {
    for layer in 0..cfg.num_layers {
        for (c, &adv) in num_accepted.iter().enumerate().take(cfg.c_count) {
            if adv >= cfg.k as i32 {
                continue;
            }
            let idx = layer * cfg.max_slots_stride + c;
            let lc = layer * cfg.c_count + c;
            let kv = &kv_pool
                [lc * cfg.max_log_steps * GDN_LOG_KV..(lc + 1) * cfg.max_log_steps * GDN_LOG_KV];
            let gb = &gb_pool[lc * cfg.max_log_steps * 64..(lc + 1) * cfg.max_log_steps * 64];
            gdn_replay_all30_sm120_ref(
                &ssm_in_table[idx],
                &mut ssm_out_table[idx],
                kv,
                gb,
                1,
                cfg.max_log_steps,
                adv.max(0) as usize,
            )
            .unwrap();
        }
    }
}

/// Self-resetting arrival counter of V25-3: 16 column blocks per (slot, head); the 16th applies
/// the norm gate and resets the counter for the next launch.
#[test]
fn v25_gdn_head_done_counter_elects_one_gate_block_per_slot_head_and_self_resets() {
    let c_count = 64usize;
    let mut head_done = vec![0u32; c_count * 32];
    for _launch in 0..3 {
        let mut gate_blocks = vec![0u32; c_count * 32];
        for c in 0..c_count {
            for col_tile in 0..16u32 {
                for vh in 0..32usize {
                    let ctr = &mut head_done[c * 32 + vh];
                    let prev = *ctr;
                    *ctr += 1;
                    if prev == 15 {
                        *ctr = 0;
                        gate_blocks[c * 32 + vh] += 1;
                        assert_eq!(col_tile, 15);
                    }
                }
            }
        }
        assert!(gate_blocks.iter().all(|&g| g == 1));
        assert!(head_done.iter().all(|&h| h == 0));
    }
}

#[test]
fn v25_gdn_verify_replay_on_reject_and_bank_flip_on_full_accept_match_sequential() {
    let cfg = ReplayCfg {
        max_slots_stride: 64,
        max_log_steps: 11,
        num_layers: 2,
        c_count: 3,
        k: 5,
    };
    let num_accepted = [5i32, 2, 1];
    let a_log = deterministic_bf16(32, 7, 0.5);
    let dt_bias = deterministic_bf16(32, 8, 0.5);
    let norm_w = deterministic_bf16(128, 9, 1.0);

    let mut in_table: Vec<Vec<bf16>> = vec![Vec::new(); cfg.num_layers * cfg.max_slots_stride];
    let mut out_table: Vec<Vec<bf16>> = vec![Vec::new(); cfg.num_layers * cfg.max_slots_stride];
    let lc_count = cfg.num_layers * cfg.c_count;
    let mut kv_pool = vec![bf16::ZERO; lc_count * cfg.max_log_steps * GDN_LOG_KV];
    let mut gb_pool = vec![0.0f32; lc_count * cfg.max_log_steps * 64];
    let rows = cfg.c_count * cfg.k;
    let mut layer_inputs = Vec::new();

    for layer in 0..cfg.num_layers {
        let qkv = deterministic_vec(rows * GDN_CH, 1000 + layer as u64, 1.0);
        let a_proj = deterministic_vec(rows * 32, 2000 + layer as u64, 1.0);
        let b_proj = deterministic_vec(rows * 32, 3000 + layer as u64, 1.0);
        let z = deterministic_vec(rows * 4096, 4000 + layer as u64, 1.0);
        let ssm_in: Vec<Vec<bf16>> = (0..cfg.c_count)
            .map(|c| deterministic_bf16(GDN_STATE, 5000 + (layer * 64 + c) as u64, 0.05))
            .collect();
        let inp = GdnVerifyInputs {
            qkv: &qkv,
            a_proj: &a_proj,
            b_proj: &b_proj,
            a_log: &a_log,
            dt_bias: &dt_bias,
        };
        let v = gdn_verify_multi_slot_model(&inp, &ssm_in, cfg.k, cfg.max_log_steps);

        // Fused V14 per-head RMSNorm + sigmoid(z) gate over all C * K rows. Convention: the
        // Qwen4 GDN output gate is out = RMSNorm(y) * norm_w * sigmoid(z) (no extra `z *`
        // factor, so not SiLU); `gdn_rmsnorm_silu_gate_d128` keeps the historical "silu" name.
        let mut gated = vec![0.0f32; rows * 4096];
        gdn_rmsnorm_silu_gate_d128_ref(&v.raw_out, &z, &norm_w, &mut gated, rows).unwrap();
        for c in 0..cfg.c_count {
            let mut single = vec![0.0f32; cfg.k * 4096];
            let span = c * cfg.k * 4096..(c + 1) * cfg.k * 4096;
            gdn_rmsnorm_silu_gate_d128_ref(
                &v.raw_out[span.clone()],
                &z[span.clone()],
                &norm_w,
                &mut single,
                cfg.k,
            )
            .unwrap();
            assert_bits_eq(
                &gated[span],
                &single,
                &format!("norm gate rows of slot {c}"),
            );
        }

        let lc0 = layer * cfg.c_count;
        kv_pool[lc0 * cfg.max_log_steps * GDN_LOG_KV
            ..(lc0 + cfg.c_count) * cfg.max_log_steps * GDN_LOG_KV]
            .copy_from_slice(&v.kv_log);
        gb_pool[lc0 * cfg.max_log_steps * 64..(lc0 + cfg.c_count) * cfg.max_log_steps * 64]
            .copy_from_slice(&v.gb_log);
        for c in 0..cfg.c_count {
            in_table[layer * cfg.max_slots_stride + c] = ssm_in[c].clone();
            out_table[layer * cfg.max_slots_stride + c] = v.ssm_out[c].clone();
        }
        layer_inputs.push((qkv, a_proj, b_proj, ssm_in, v));
    }

    let in_snapshot = in_table.clone();
    let out_before = out_table.clone();
    gdn_replay_multi_slot_model(
        &cfg,
        &in_table,
        &mut out_table,
        &kv_pool,
        &gb_pool,
        &num_accepted,
    );
    assert_eq!(in_table, in_snapshot, "S_live must never be written");

    for (layer, (qkv, a_proj, b_proj, ssm_in, v)) in layer_inputs.iter().enumerate() {
        let inp = GdnVerifyInputs {
            qkv,
            a_proj,
            b_proj,
            a_log: &a_log,
            dt_bias: &dt_bias,
        };
        for c in 0..cfg.c_count {
            let adv = num_accepted[c] as usize;
            let committed = &out_table[layer * cfg.max_slots_stride + c];
            if adv == cfg.k {
                assert_eq!(
                    committed,
                    &out_before[layer * cfg.max_slots_stride + c],
                    "full accept keeps S_alt"
                );
                assert_eq!(committed, &v.ssm_out[c]);
            }
            // Same-math oracle: a verify of exactly adv rows (f32 working state).
            let (direct, direct_raw, _, _) =
                gdn_single_slot_verify(&inp, c * cfg.k..c * cfg.k + adv, &ssm_in[c]);
            assert_allclose(
                &bf16_to_f32(committed),
                &bf16_to_f32(&direct),
                2e-3,
                2e-2,
                &format!("committed vs direct l{layer} c{c} adv{adv}"),
            );
            assert_bits_eq(
                &v.raw_out[c * cfg.k * 4096..(c * cfg.k + adv) * 4096],
                &direct_raw,
                &format!("raw_out prefix l{layer} c{c}"),
            );
            // Sequential single-token oracle (BF16 state round trip after every token).
            let mut seq = ssm_in[c].clone();
            for t in 0..adv {
                let row = c * cfg.k + t;
                let (next, _, _, _) = gdn_single_slot_verify(&inp, row..row + 1, &seq);
                seq = next;
            }
            assert_allclose(
                &bf16_to_f32(committed),
                &bf16_to_f32(&seq),
                4e-3,
                3e-2,
                &format!("committed vs sequential l{layer} c{c} adv{adv}"),
            );
        }
    }
}

// ============================================================================
// V25-5 / V25-6: paged FP8 KV scatter + causal multi-slot verify attention
// ============================================================================

const ATTN_D: usize = 256;

struct PagedKv {
    k_pages: Vec<u8>,
    k_scales: Vec<f32>,
    v_pages: Vec<u8>,
    v_scales: Vec<f32>,
    page_table: Vec<i32>,
    max_pages_per_seq: usize,
    page_shift: usize,
}

impl PagedKv {
    fn row(&self, c: usize, p: usize) -> usize {
        let page = self.page_table[c * self.max_pages_per_seq + (p >> self.page_shift)] as usize;
        (page << self.page_shift) + (p & ((1 << self.page_shift) - 1))
    }
}

/// V13 / V25-5 per-head dynamic FP8 quantization: scale = amax / 448 (1 when ~0).
fn quantize_head_v25(src: &[f32]) -> (Vec<u8>, f32) {
    let amax = src.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let scale = if amax > 1e-30 {
        amax * (1.0 / 448.0)
    } else {
        1.0
    };
    let inv = if amax > 1e-30 { 448.0 / amax } else { 0.0 };
    (
        src.iter()
            .map(|&x| encode_fp8_e4m3((x * inv).clamp(-448.0, 448.0)))
            .collect(),
        scale,
    )
}

/// CPU model of the V25-5 KV scatter for verify row (c, k): position p = seq_lens[c] + k.
/// Returns the dequantized (K, V) head pair written, for the logical-order oracle.
fn prep_scatter_model(
    kv: &mut PagedKv,
    c: usize,
    p: usize,
    kvh: usize,
    k_head: &[f32],
    v_head: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let row = kv.row(c, p);
    let (kq, ks) = quantize_head_v25(k_head);
    let (vq, vs) = quantize_head_v25(v_head);
    let off = row * 512 + kvh * ATTN_D;
    kv.k_pages[off..off + ATTN_D].copy_from_slice(&kq);
    kv.v_pages[off..off + ATTN_D].copy_from_slice(&vq);
    kv.k_scales[row * 2 + kvh] = ks;
    kv.v_scales[row * 2 + kvh] = vs;
    (
        kq.iter().map(|&b| decode_fp8_e4m3(b) * ks).collect(),
        vq.iter().map(|&b| decode_fp8_e4m3(b) * vs).collect(),
    )
}

/// Dequantized (K, V) head pair at one logical position.
type DequantKv = (Vec<f32>, Vec<f32>);

struct AttnPartial {
    m: f32,
    l: f32,
    o: Vec<f32>,
}

/// CPU model of one (kvh, split, c, tok_pair) block of `full_attn_paged_fp8_verify_tc_v25_sm120`
/// for one row: exact online softmax over this split's KV range, gathered through the page table.
fn attn_split_partial(
    kv: &PagedKv,
    q: &[f32],
    c: usize,
    kvh: usize,
    kp_range: (usize, usize),
    row_len: usize,
) -> AttnPartial {
    let mut m = f32::NEG_INFINITY;
    let mut l = 0.0f32;
    let mut o = vec![0.0f32; ATTN_D];
    for kp in kp_range.0..kp_range.1.min(row_len) {
        let row = kv.row(c, kp);
        let off = row * 512 + kvh * ATTN_D;
        let ks = kv.k_scales[row * 2 + kvh];
        let vs = kv.v_scales[row * 2 + kvh];
        let dot: f32 = q
            .iter()
            .zip(&kv.k_pages[off..off + ATTN_D])
            .map(|(&qv, &kb)| qv * decode_fp8_e4m3(kb))
            .sum();
        let s = dot * ks;
        let new_m = m.max(s);
        let alpha = if l > 0.0 { (m - new_m).exp() } else { 0.0 };
        let p = (s - new_m).exp();
        for (ov, &vb) in o.iter_mut().zip(&kv.v_pages[off..off + ATTN_D]) {
            *ov = *ov * alpha + p * vs * decode_fp8_e4m3(vb);
        }
        l = l * alpha + p;
        m = new_m;
    }
    AttnPartial { m, l, o }
}

struct VerifyAttnCfg {
    c_count: usize,
    k: usize,
    num_splits: usize,
}

/// CPU model of the full V25-6 grid (2, num_splits, C * ceil(K / 2)) + split-KV reduce.
fn verify_attn_model(
    cfg: &VerifyAttnCfg,
    kv: &PagedKv,
    q_rot: &[f32],
    gate: &[f32],
    seq_lens: &[i32],
) -> Vec<f32> {
    let (c_count, k) = (cfg.c_count, cfg.k);
    let mut out = vec![f32::NAN; c_count * k * 16 * ATTN_D];
    let pairs = k.div_ceil(2);
    let mut parts: Vec<Vec<AttnPartial>> = (0..c_count * k * 16).map(|_| Vec::new()).collect();
    for z in 0..c_count * pairs {
        let (c, tok_pair) = (z / pairs, z % pairs);
        let base_len = seq_lens[c] as usize;
        let max_kv_len = base_len + 1 + (tok_pair * 2 + 1).min(k - 1);
        for split in 0..cfg.num_splits {
            let kp_start = max_kv_len * split / cfg.num_splits;
            let kp_end = max_kv_len * (split + 1) / cfg.num_splits;
            for kvh in 0..2 {
                for m_row in 0..16 {
                    let tok = tok_pair * 2 + m_row / 8;
                    if tok >= k {
                        continue;
                    }
                    let qh = kvh * 8 + m_row % 8;
                    let grow = c * k + tok;
                    let q = &q_rot[(grow * 16 + qh) * ATTN_D..(grow * 16 + qh + 1) * ATTN_D];
                    let row_len = base_len + 1 + tok;
                    parts[grow * 16 + qh].push(attn_split_partial(
                        kv,
                        q,
                        c,
                        kvh,
                        (kp_start, kp_end),
                        row_len,
                    ));
                }
            }
        }
    }
    for (head_row, splits) in parts.iter().enumerate() {
        assert_eq!(
            splits.len(),
            cfg.num_splits,
            "every (row, head) gets one partial per split"
        );
        let g_max = splits
            .iter()
            .filter(|p| p.l > 0.0)
            .fold(f32::NEG_INFINITY, |a, p| a.max(p.m));
        let mut g_l = 0.0f32;
        let mut g_o = vec![0.0f32; ATTN_D];
        for p in splits.iter().filter(|p| p.l > 0.0) {
            let w = (p.m - g_max).exp();
            g_l += p.l * w;
            for (go, &po) in g_o.iter_mut().zip(&p.o) {
                *go += po * w;
            }
        }
        for (d, &go) in g_o.iter().enumerate() {
            let idx = head_row * ATTN_D + d;
            out[idx] = go / g_l.max(1e-6) * sigmoid(gate[idx]);
        }
    }
    out
}

#[test]
fn v25_verify_attention_grid_covers_every_slot_token_exactly_once() {
    for (c_count, k) in [(4usize, 8usize), (3, 7), (64, 12), (1, 1)] {
        let pairs = k.div_ceil(2);
        let mut seen = HashSet::new();
        for z in 0..c_count * pairs {
            let (c, tok_pair) = (z / pairs, z % pairs);
            for hr in 0..2 {
                let tok = tok_pair * 2 + hr;
                if tok < k {
                    assert!(seen.insert(c * k + tok), "row visited twice");
                }
            }
        }
        assert_eq!(seen.len(), c_count * k);
    }
}

#[test]
fn v25_paged_fp8_verify_attention_matches_exact_causal_attention() {
    let (c_count, k, page_shift) = (4usize, 8usize, 4usize);
    let seq_lens = [3i32, 21, 40, 0];
    let max_pages_per_seq = 4usize;
    let num_pages = 32usize;
    let page_rows = num_pages << page_shift;

    // Non-contiguous, interleaved physical pages (deterministic permutation of 0..32).
    let perm: Vec<i32> = (0..num_pages)
        .map(|i| ((i * 13 + 5) % num_pages) as i32)
        .collect();
    let mut page_table = vec![-1i32; c_count * max_pages_per_seq];
    let mut next = 0;
    for c in 0..c_count {
        let need = (seq_lens[c] as usize + k).div_ceil(1 << page_shift);
        for pg in 0..need {
            page_table[c * max_pages_per_seq + pg] = perm[next];
            next += 1;
        }
    }
    let mut kv = PagedKv {
        k_pages: vec![0u8; page_rows * 512],
        k_scales: vec![0.0; page_rows * 2],
        v_pages: vec![0u8; page_rows * 512],
        v_scales: vec![0.0; page_rows * 2],
        page_table,
        max_pages_per_seq,
        page_shift,
    };

    // Logical-order oracle cache: logical[c][p][kvh] = (K, V) dequantized.
    let mut logical: Vec<Vec<[DequantKv; 2]>> = vec![Vec::new(); c_count];
    let mut used_rows = HashSet::new();
    for c in 0..c_count {
        let total = seq_lens[c] as usize + k;
        for p in 0..total {
            assert!(
                used_rows.insert(kv.row(c, p)),
                "slots must not share page rows"
            );
            let seed = (c * 1000 + p) as u64;
            let pair = [0usize, 1].map(|kvh| {
                let k_head = deterministic_vec(ATTN_D, seed * 4 + kvh as u64, 1.0);
                let v_head = deterministic_vec(ATTN_D, seed * 4 + 2 + kvh as u64, 2.0);
                prep_scatter_model(&mut kv, c, p, kvh, &k_head, &v_head)
            });
            logical[c].push(pair);
        }
    }

    let rows = c_count * k;
    let q_rot = deterministic_vec(rows * 16 * ATTN_D, 77, 0.25);
    let gate = deterministic_vec(rows * 16 * ATTN_D, 78, 2.0);

    // Exact causal oracle in f64: token tok of slot c sees logical positions 0 ..= base + tok.
    let mut expected = vec![0.0f32; rows * 16 * ATTN_D];
    for c in 0..c_count {
        for tok in 0..k {
            let row_len = seq_lens[c] as usize + 1 + tok;
            for qh in 0..16 {
                let kvh = qh / 8;
                let base = ((c * k + tok) * 16 + qh) * ATTN_D;
                let q = &q_rot[base..base + ATTN_D];
                let scores: Vec<f64> = (0..row_len)
                    .map(|p| {
                        q.iter()
                            .zip(&logical[c][p][kvh].0)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum()
                    })
                    .collect();
                let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f64 = w.iter().sum();
                for d in 0..ATTN_D {
                    let o: f64 = (0..row_len)
                        .map(|p| w[p] * f64::from(logical[c][p][kvh].1[d]))
                        .sum();
                    expected[base + d] = (o / sum) as f32 * sigmoid(gate[base + d]);
                }
            }
        }
    }

    for num_splits in [1usize, 3, 5] {
        let cfg = VerifyAttnCfg {
            c_count,
            k,
            num_splits,
        };
        let got = verify_attn_model(&cfg, &kv, &q_rot, &gate, &seq_lens);
        assert_allclose(
            &got,
            &expected,
            2e-5,
            2e-4,
            &format!("verify attention splits={num_splits}"),
        );
    }
}

#[test]
fn v25_prep_scatter_writes_token_k_at_base_plus_k_without_touching_the_prefix() {
    let (c_count, k, page_shift, max_pages_per_seq) = (3usize, 5usize, 4usize, 3usize);
    let seq_lens = [14i32, 0, 30];
    let page_table: Vec<i32> = vec![7, 2, 9, 4, -1, -1, 0, 5, 8];
    let rows = 16usize << page_shift;
    let mut kv = PagedKv {
        k_pages: vec![0xAAu8; rows * 512],
        k_scales: vec![-1.0; rows * 2],
        v_pages: vec![0xAAu8; rows * 512],
        v_scales: vec![-1.0; rows * 2],
        page_table,
        max_pages_per_seq,
        page_shift,
    };
    let before = kv.k_pages.clone();
    let mut written = HashSet::new();
    for row_idx in 0..c_count * k {
        let (c, tok) = (row_idx / k, row_idx % k);
        let p = seq_lens[c] as usize + tok;
        let k_head = deterministic_vec(ATTN_D, row_idx as u64, 3.0);
        for kvh in 0..2 {
            prep_scatter_model(&mut kv, c, p, kvh, &k_head, &k_head);
        }
        assert!(written.insert(kv.row(c, p)));
    }
    for row in 0..rows {
        let changed = kv.k_pages[row * 512..(row + 1) * 512] != before[row * 512..(row + 1) * 512];
        assert_eq!(
            changed,
            written.contains(&row),
            "row {row}: only verify rows may change"
        );
        if written.contains(&row) {
            assert!(kv.k_scales[row * 2] > 0.0 && kv.v_scales[row * 2 + 1] > 0.0);
        }
    }
    // Slot 0 token 2 -> p = 16 -> second page (2) row 0; slot 2 token 3 -> p = 33 -> page 8 row 1.
    assert_eq!(kv.row(0, 16), 2 << page_shift);
    assert_eq!(kv.row(2, 33), (8 << page_shift) + 1);
}

// ============================================================================
// V25-7: PLE Engram conv history + rollback
// ============================================================================

const PLE_CH: usize = 8192;

struct PleWeights {
    norm_query: Vec<bf16>,
    norm_key: Vec<bf16>,
    norm_conv: Vec<bf16>,
    conv_w: Vec<bf16>,
    eps: f32,
}

/// Per-stream gate pipeline of `fused_ple_engram_layer1_multi_slot_v14_sm120`: returns the
/// GemmaRMSNorm'd conv input `gv_norm[2048]` and `q + gated_v` (pre-conv residual).
fn ple_stream_pre_conv(
    w: &PleWeights,
    s: usize,
    hc: &[f32],
    kp: &[f32],
    vp: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let s_base = s * 2048;
    let q = &hc[s_base..s_base + 2048];
    let kk = &kp[s_base..s_base + 2048];
    let q_sq: f32 = q.iter().map(|x| x * x).sum();
    let k_sq: f32 = kk.iter().map(|x| x * x).sum();
    let inv_q = 1.0 / (q_sq / 2048.0 + w.eps).sqrt();
    let inv_k = 1.0 / (k_sq / 2048.0 + w.eps).sqrt();
    let dot: f32 = (0..2048)
        .map(|col| {
            let ch = s_base + col;
            (q[col] * inv_q * (1.0 + w.norm_query[ch].to_f32()))
                * (kk[col] * inv_k * (1.0 + w.norm_key[ch].to_f32()))
        })
        .sum();
    let g = dot / 2048f32.sqrt();
    let gate = sigmoid(g.abs().max(1e-6).sqrt() * g.signum() * f32::from(g != 0.0));
    let gv: Vec<f32> = vp.iter().map(|&v| gate * v).collect();
    let gv_sq: f32 = gv.iter().map(|x| x * x).sum();
    let inv_gv = 1.0 / (gv_sq / 2048.0 + w.eps).sqrt();
    let gv_norm = (0..2048)
        .map(|col| gv[col] * inv_gv * (1.0 + w.norm_conv[s_base + col].to_f32()))
        .collect();
    let resid = (0..2048).map(|col| q[col] + gv[col]).collect();
    (gv_norm, resid)
}

fn ple_conv_raw(w: &PleWeights, ch: usize, s0: f32, s3: f32, s6: f32, x: f32) -> f32 {
    let cw = &w.conv_w[ch * 4..ch * 4 + 4];
    s0.mul_add(
        cw[0].to_f32(),
        s3.mul_add(
            cw[1].to_f32(),
            s6.mul_add(cw[2].to_f32(), x * cw[3].to_f32()),
        ),
    )
}

/// Sequential single-token V14 PLE: in-place 9-entry shift register.
fn ple_token_ref(w: &PleWeights, hc: &mut [f32], kp: &[f32], vp: &[f32], state: &mut [f32]) {
    for s in 0..4 {
        let (gv_norm, resid) = ple_stream_pre_conv(w, s, hc, kp, vp);
        for col in 0..2048 {
            let ch = s * 2048 + col;
            let st = &mut state[ch * 9..ch * 9 + 9];
            let conv = ple_conv_raw(w, ch, st[0], st[3], st[6], gv_norm[col]);
            st.copy_within(1..9, 0);
            st[8] = gv_norm[col];
            hc[ch] = resid[col] + silu(conv);
        }
    }
}

/// CPU model of `ple_engram_layer1_verify_multi_slot_v25_sm120` (states read-only).
fn ple_verify_multi_slot_model(
    w: &PleWeights,
    hc_streams: &mut [f32],
    k_proj: &[f32],
    v_proj: &[f32],
    states: &[Vec<f32>],
    hist: &mut [f32],
    k: usize,
) {
    for (c, st) in states.iter().enumerate() {
        let h = |i: usize, ch: usize| (c * (k + 9) + i) * PLE_CH + ch;
        for ch in 0..PLE_CH {
            for i in 0..9 {
                hist[h(i, ch)] = st[ch * 9 + i];
            }
        }
        for t in 0..k {
            let row = c * k + t;
            let hc = &mut hc_streams[row * PLE_CH..(row + 1) * PLE_CH];
            let kp = &k_proj[row * PLE_CH..(row + 1) * PLE_CH];
            let vp = &v_proj[row * 2048..(row + 1) * 2048];
            for s in 0..4 {
                let (gv_norm, resid) = ple_stream_pre_conv(w, s, hc, kp, vp);
                for col in 0..2048 {
                    let ch = s * 2048 + col;
                    let conv = ple_conv_raw(
                        w,
                        ch,
                        hist[h(t, ch)],
                        hist[h(t + 3, ch)],
                        hist[h(t + 6, ch)],
                        gv_norm[col],
                    );
                    hist[h(t + 9, ch)] = gv_norm[col];
                    hc[ch] = resid[col] + silu(conv);
                }
            }
        }
    }
}

/// CPU model of `ple_conv_rollback_multi_slot_v25_sm120`.
fn ple_rollback_model(hist: &[f32], states: &mut [Vec<f32>], num_accepted: &[i32], k: usize) {
    for (c, (st, &acc)) in states.iter_mut().zip(num_accepted).enumerate() {
        let adv = acc.clamp(0, k as i32) as usize;
        for ch in 0..PLE_CH {
            for i in 0..9 {
                st[ch * 9 + i] = hist[(c * (k + 9) + adv + i) * PLE_CH + ch];
            }
        }
    }
}

#[test]
fn v25_ple_multi_slot_verify_and_rollback_match_sequential_bit_for_bit() {
    let (c_count, k) = (3usize, 5usize);
    let num_accepted = [5i32, 1, 3];
    let w = PleWeights {
        norm_query: deterministic_bf16(PLE_CH, 21, 0.3),
        norm_key: deterministic_bf16(PLE_CH, 22, 0.3),
        norm_conv: deterministic_bf16(PLE_CH, 23, 0.3),
        conv_w: deterministic_bf16(PLE_CH * 4, 24, 0.7),
        eps: 1e-6,
    };
    let rows = c_count * k;
    let hc0 = deterministic_vec(rows * PLE_CH, 31, 1.0);
    let k_proj = deterministic_vec(rows * PLE_CH, 32, 1.0);
    let v_proj = deterministic_vec(rows * 2048, 33, 1.0);
    let mut states: Vec<Vec<f32>> = (0..c_count)
        .map(|c| deterministic_vec(PLE_CH * 9, 40 + c as u64, 1.0))
        .collect();
    let snapshot = states.clone();

    let mut hc = hc0.clone();
    let mut hist = vec![0.0f32; c_count * (k + 9) * PLE_CH];
    ple_verify_multi_slot_model(&w, &mut hc, &k_proj, &v_proj, &states, &mut hist, k);
    assert_eq!(
        states, snapshot,
        "verify must not clobber conv_state_ptrs[c]"
    );

    let mut expected_post = Vec::new();
    for c in 0..c_count {
        let mut seq_state = states[c].clone();
        let mut seq_hc = hc0.clone();
        let mut post = Vec::new();
        for t in 0..k {
            let row = c * k + t;
            let span = row * PLE_CH..(row + 1) * PLE_CH;
            ple_token_ref(
                &w,
                &mut seq_hc[span.clone()],
                &k_proj[span.clone()],
                &v_proj[row * 2048..(row + 1) * 2048],
                &mut seq_state,
            );
            assert_bits_eq(
                &hc[span.clone()],
                &seq_hc[span],
                &format!("ple hc c{c} t{t}"),
            );
            if t + 1 == num_accepted[c] as usize {
                post = seq_state.clone();
            }
        }
        expected_post.push(post);
    }

    ple_rollback_model(&hist, &mut states, &num_accepted, k);
    for c in 0..c_count {
        assert_bits_eq(&states[c], &expected_post[c], &format!("ple rollback c{c}"));
    }
}

// ============================================================================
// V25-8 / V25-9: Stage-1 logits Top-32 + C-slot lossless stochastic verify
// ============================================================================

fn topk_cmp(a: &(f32, i32), b: &(f32, i32)) -> std::cmp::Ordering {
    // GPU order: value descending (IEEE `>`, so -0 == +0), then lower id first.
    b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1))
}

/// CPU model of `gpu_logits_topk32_stage1_v25_sm120`.
fn topk_stage1_model(logits: &[f32], n: usize, top_k: usize, nbpr: usize) -> (Vec<f32>, Vec<i32>) {
    let b_rows = logits.len() / n;
    let mut vals = vec![f32::NEG_INFINITY; b_rows * nbpr * top_k];
    let mut ids = vec![-1i32; b_rows * nbpr * top_k];
    let n4 = n.div_ceil(4);
    let chunk4 = n4.div_ceil(nbpr);
    for b in 0..b_rows {
        for blk in 0..nbpr {
            let beg = (blk * chunk4).min(n4) * 4;
            let end = ((blk * chunk4 + chunk4).min(n4) * 4).min(n);
            let mut cands: Vec<(f32, i32)> = (beg..end)
                .filter(|&i| !logits[b * n + i].is_nan())
                .map(|i| (logits[b * n + i], i as i32))
                .collect();
            cands.sort_by(topk_cmp);
            let base = (b * nbpr + blk) * top_k;
            for (r, &(v, id)) in cands.iter().take(top_k).enumerate() {
                vals[base + r] = v;
                ids[base + r] = id;
            }
        }
    }
    (vals, ids)
}

fn exact_row_topk(row: &[f32], top_k: usize) -> Vec<(f32, i32)> {
    let mut all: Vec<(f32, i32)> = row
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.is_nan())
        .map(|(i, &v)| (v, i as i32))
        .collect();
    all.sort_by(topk_cmp);
    all.truncate(top_k);
    all
}

#[test]
fn v25_stage1_partials_merge_to_the_exact_row_topk() {
    for &(n, b_rows, top_k, nbpr) in &[
        (248_320usize, 2usize, 32usize, 16usize),
        (1003, 3, 32, 16),
        (1003, 3, 1, 7),
        (4096, 2, 20, 16),
    ] {
        let mut logits = deterministic_vec(n * b_rows, n as u64 + top_k as u64, 8.0);
        // Exact ties across slices (lower id must win) and NaNs (must be skipped).
        for b in 0..b_rows {
            for &i in &[5usize, n / 2, n - 3, n / 3] {
                logits[b * n + i] = 50.0;
            }
            logits[b * n + 7] = f32::NAN;
            logits[b * n + n - 1] = f32::NAN;
        }
        let (vals, ids) = topk_stage1_model(&logits, n, top_k, nbpr);
        for b in 0..b_rows {
            let base = b * nbpr * top_k;
            let mut merged: Vec<(f32, i32)> = vals[base..base + nbpr * top_k]
                .iter()
                .zip(&ids[base..base + nbpr * top_k])
                .filter(|&(_, &id)| id >= 0)
                .map(|(&v, &id)| (v, id))
                .collect();
            for blk in 0..nbpr {
                let p = &vals[base + blk * top_k..base + (blk + 1) * top_k];
                assert!(
                    p.windows(2)
                        .all(|w| w[0] >= w[1] || w[1] == f32::NEG_INFINITY),
                    "partial sorted desc"
                );
            }
            merged.sort_by(topk_cmp);
            merged.truncate(top_k);
            assert_eq!(
                merged,
                exact_row_topk(&logits[b * n..(b + 1) * n], top_k),
                "n={n} b={b} k={top_k}"
            );
            let tie_ids: Vec<i32> = merged.iter().filter(|e| e.0 == 50.0).map(|e| e.1).collect();
            let mut want: Vec<i32> =
                [5i32, (n / 3) as i32, (n / 2) as i32, (n - 3) as i32].to_vec();
            want.truncate(top_k);
            assert_eq!(tie_ids, want, "ties resolved by lower id");
        }
    }
}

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

struct PartialsView<'a> {
    vals: &'a [f32],
    ids: &'a [i32],
    num_partials: usize,
    top_k: usize,
}

struct DraftBatch<'a> {
    tokens: &'a [i32],
    dist: Option<(&'a [i32], &'a [f32], &'a [i32])>,
    stride_k: usize,
}

/// CPU model of `lmhead_stoch_verify_multi_slot_v25_sm120` (block c = slot c).
fn stoch_verify_multi_slot_model(
    parts: &PartialsView<'_>,
    sampling: &[SlotSampling],
    drafts: &DraftBatch<'_>,
    k: usize,
    accept_stride_k: usize,
    out_ids: &mut [i32],
    out_num: &mut [i32],
) {
    let row_stride = parts.num_partials * parts.top_k;
    let kd = k - 1;
    for (c, smp) in sampling.iter().enumerate() {
        let rows = c * k * row_stride..(c + 1) * k * row_stride;
        let filt = gpu_topk_softmax_filter_reduce_ref(
            &parts.vals[rows.clone()],
            &parts.ids[rows],
            k,
            parts.num_partials,
            parts.top_k,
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
        let d0 = c * drafts.stride_k;
        let dist = drafts.dist.map(|(ids, probs, lens)| {
            (
                &ids[d0 * 32..(d0 + kd) * 32],
                &probs[d0 * 32..(d0 + kd) * 32],
                &lens[d0..d0 + kd],
            )
        });
        let accepted = gpu_mtp_stochastic_verify_ref(
            &filt.ids,
            &filt.probs,
            &filt.lens,
            &drafts.tokens[d0..d0 + kd],
            dist,
            &StochasticVerifyParams {
                inv_temp: smp.inv_temp,
                seed_lo: smp.seed_lo,
                seed_hi: smp.seed_hi,
                rng_step: smp.step,
            },
        )
        .unwrap();
        out_ids[c * accept_stride_k..c * accept_stride_k + accepted.len()]
            .copy_from_slice(&accepted);
        out_num[c] = accepted.len() as i32;
    }
}

fn argmax(row: &[f32]) -> i32 {
    exact_row_topk(row, 1)[0].1
}

#[test]
fn v25_greedy_multi_slot_verify_matches_argmax_chain_per_slot() {
    let (c_count, k, n, top_k, nbpr) = (4usize, 6usize, 4096usize, 32usize, 16usize);
    let (draft_stride_k, accept_stride_k) = (12usize, 13usize);
    let logits = deterministic_vec(c_count * k * n, 99, 6.0);
    let (vals, ids) = topk_stage1_model(&logits, n, top_k, nbpr);
    let am: Vec<i32> = (0..c_count * k)
        .map(|r| argmax(&logits[r * n..(r + 1) * n]))
        .collect();

    // slot 0: all drafts match (adv = K); slots 1/2/3 diverge at j = 2 / 0 / K - 2.
    let diverge = [usize::MAX, 2, 0, k - 2];
    let mut tokens = vec![-5i32; c_count * draft_stride_k];
    for c in 0..c_count {
        for j in 0..k - 1 {
            let tgt = am[c * k + j];
            tokens[c * draft_stride_k + j] = if j == diverge[c] {
                (tgt + 1) % n as i32
            } else {
                tgt
            };
        }
    }
    let greedy = SlotSampling {
        inv_temp: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        seed_lo: 1,
        seed_hi: 2,
        step: 3,
        top_k_eff: 0,
    };
    let mut out_ids = vec![-7i32; c_count * accept_stride_k];
    let mut out_num = vec![0i32; c_count];
    stoch_verify_multi_slot_model(
        &PartialsView {
            vals: &vals,
            ids: &ids,
            num_partials: nbpr,
            top_k,
        },
        &[greedy; 4],
        &DraftBatch {
            tokens: &tokens,
            dist: None,
            stride_k: draft_stride_k,
        },
        k,
        accept_stride_k,
        &mut out_ids,
        &mut out_num,
    );
    for c in 0..c_count {
        let adv = if diverge[c] == usize::MAX {
            k
        } else {
            diverge[c] + 1
        };
        assert_eq!(out_num[c] as usize, adv, "slot {c} num_accepted");
        assert_eq!(
            &out_ids[c * accept_stride_k..c * accept_stride_k + adv],
            &am[c * k..c * k + adv],
            "slot {c} ids"
        );
        assert!(
            out_ids[c * accept_stride_k + adv..(c + 1) * accept_stride_k]
                .iter()
                .all(|&x| x == -7)
        );
    }
}

/// Independent dense-logit implementation of lossless speculative sampling at temperature T:
/// p = softmax(top-32(logits) / T); accept d with prob min(1, p(d) / q(d)); on reject sample
/// (p - q)_+ / Z; after K - 1 accepts sample the bonus from p_K. Same Philox substreams.
fn dense_rejection_sample(
    logit_rows: &[Vec<f32>],
    drafts: &[i32],
    q: &[Vec<(i32, f32)>],
    smp: &SlotSampling,
) -> Vec<i32> {
    let target = |row: &[f32]| -> Vec<(i32, f32)> {
        let top = exact_row_topk(row, 32);
        let mx = top[0].0;
        let w: Vec<f32> = top
            .iter()
            .map(|e| ((e.0 - mx) * smp.inv_temp).exp())
            .collect();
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
        let p = target(&logit_rows[j]);
        let p_d: f32 = p.iter().filter(|e| e.0 == d).map(|e| e.1).sum();
        let q_d: f32 = q[j].iter().filter(|e| e.0 == d).map(|e| e.1).sum();
        let u = philox_u01_ref(smp.seed_lo, smp.seed_hi, smp.step, j as u32);
        if q_d > 0.0 && u * q_d < p_d {
            out.push(d);
            continue;
        }
        let res: Vec<(i32, f32)> = p
            .iter()
            .map(|&(id, pi)| {
                let qi = q[j].iter().find(|e| e.0 == id).map_or(0.0, |e| e.1);
                (id, (pi - qi).max(0.0))
            })
            .collect();
        let z: f32 = res.iter().map(|e| e.1).sum();
        let dist: Vec<(i32, f32)> = if z > 1e-12 {
            res.iter().map(|&(id, r)| (id, r / z)).collect()
        } else {
            p.clone()
        };
        out.push(pick(
            &dist,
            philox_u01_ref(smp.seed_lo, smp.seed_hi, smp.step, (j + 16) as u32),
        ));
        return out;
    }
    let p = target(&logit_rows[drafts.len()]);
    out.push(pick(
        &p,
        philox_u01_ref(smp.seed_lo, smp.seed_hi, smp.step, 31),
    ));
    out
}

struct DraftDists {
    ids: Vec<i32>,
    probs: Vec<f32>,
    lens: Vec<i32>,
    as_pairs: Vec<Vec<Vec<(i32, f32)>>>,
}

/// Draft distribution of 8 tokens per (slot, position) built from the target's own top
/// candidates in a shuffled order, so acceptance and rejection both occur.
fn make_draft_dists(
    top_ids: &[Vec<i32>],
    c_count: usize,
    kd: usize,
    stride_k: usize,
) -> DraftDists {
    let mut d = DraftDists {
        ids: vec![-1; c_count * stride_k * 32],
        probs: vec![0.0; c_count * stride_k * 32],
        lens: vec![0; c_count * stride_k],
        as_pairs: vec![vec![Vec::new(); kd]; c_count],
    };
    let shape = [0.30f32, 0.22, 0.15, 0.11, 0.08, 0.06, 0.05, 0.03];
    for c in 0..c_count {
        for j in 0..kd {
            let cands = &top_ids[c * (kd + 1) + j];
            let slot = c * stride_k + j;
            d.lens[slot] = 8;
            for (r, &p) in shape.iter().enumerate() {
                let id = cands[(r * 3 + c + j) % 12];
                d.ids[slot * 32 + r] = id;
                d.probs[slot * 32 + r] = p;
                d.as_pairs[c][j].push((id, p));
            }
        }
    }
    d
}

#[test]
fn v25_stochastic_multi_slot_verify_t02_matches_exact_rejection_sampling() {
    let (c_count, k, n, top_k, nbpr) = (3usize, 7usize, 2048usize, 32usize, 16usize);
    let (kd, stride_k, accept_stride_k) = (k - 1, 11usize, 12usize);
    let logits = deterministic_vec(c_count * k * n, 1234, 0.6);
    let (vals, ids) = topk_stage1_model(&logits, n, top_k, nbpr);
    let rows: Vec<Vec<f32>> = (0..c_count * k)
        .map(|r| logits[r * n..(r + 1) * n].to_vec())
        .collect();
    let top_ids: Vec<Vec<i32>> = rows
        .iter()
        .map(|r| exact_row_topk(r, 32).iter().map(|e| e.1).collect())
        .collect();
    let dd = make_draft_dists(&top_ids, c_count, kd, stride_k);

    let mut seen_adv = HashSet::new();
    for round in 0..64u32 {
        let sampling: Vec<SlotSampling> = (0..c_count as u32)
            .map(|c| SlotSampling {
                inv_temp: 5.0,
                top_p: 1.0,
                min_p: 0.0,
                seed_lo: 0xC0FFEE + c,
                seed_hi: 77 * c,
                step: round * 3 + c,
                top_k_eff: 32,
            })
            .collect();
        // Drafts sampled from q with a substream the verifier never uses (40).
        let mut tokens = vec![-1i32; c_count * stride_k];
        for (c, smp) in sampling.iter().enumerate() {
            for j in 0..kd {
                let u = philox_u01_ref(smp.seed_lo, smp.seed_hi, smp.step, 40 + j as u32);
                let mut cdf = 0.0;
                tokens[c * stride_k + j] = dd.as_pairs[c][j].last().unwrap().0;
                for &(id, p) in &dd.as_pairs[c][j] {
                    cdf += p;
                    if cdf > u {
                        tokens[c * stride_k + j] = id;
                        break;
                    }
                }
            }
        }
        let mut out_ids = vec![-9i32; c_count * accept_stride_k];
        let mut out_num = vec![0i32; c_count];
        stoch_verify_multi_slot_model(
            &PartialsView {
                vals: &vals,
                ids: &ids,
                num_partials: nbpr,
                top_k,
            },
            &sampling,
            &DraftBatch {
                tokens: &tokens,
                dist: Some((&dd.ids, &dd.probs, &dd.lens)),
                stride_k,
            },
            k,
            accept_stride_k,
            &mut out_ids,
            &mut out_num,
        );
        for (c, smp) in sampling.iter().enumerate() {
            let want = dense_rejection_sample(
                &rows[c * k..(c + 1) * k],
                &tokens[c * stride_k..c * stride_k + kd],
                &dd.as_pairs[c],
                smp,
            );
            let adv = out_num[c] as usize;
            assert!((1..=k).contains(&adv));
            assert_eq!(
                &out_ids[c * accept_stride_k..c * accept_stride_k + adv],
                want.as_slice(),
                "round {round} slot {c}"
            );
            seen_adv.insert(adv);
        }
    }
    assert!(
        seen_adv.len() >= 3,
        "rounds must exercise both early rejection and long acceptance: {seen_adv:?}"
    );
}

#[test]
fn v25_stochastic_verify_is_lossless_first_token_distribution_equals_target() {
    // One draft (K = 2): the first emitted token must be distributed exactly as the filtered
    // target p_0 regardless of q (Leviathan et al. 2023), measured over 20,000 Philox steps.
    let (k, n, top_k, nbpr) = (2usize, 48usize, 32usize, 4usize);
    let mut logits = deterministic_vec(k * n, 4242, 0.35);
    for (i, v) in logits.iter_mut().take(n).enumerate() {
        *v += 0.05 * (i % 7) as f32;
    }
    let (vals, ids) = topk_stage1_model(&logits, n, top_k, nbpr);
    let top0 = exact_row_topk(&logits[..n], 32);
    let mx = top0[0].0;
    let w: Vec<f64> = top0
        .iter()
        .map(|e| f64::from(((e.0 - mx) * 5.0).exp()))
        .collect();
    let wsum: f64 = w.iter().sum();

    let q: Vec<(i32, f32)> = [
        (top0[5].1, 0.4f32),
        (top0[0].1, 0.1),
        (top0[12].1, 0.3),
        (top0[31].1, 0.2),
    ]
    .to_vec();
    let d_ids: Vec<i32> = (0..32).map(|r| if r < 4 { q[r].0 } else { -1 }).collect();
    let d_probs: Vec<f32> = (0..32).map(|r| if r < 4 { q[r].1 } else { 0.0 }).collect();
    let d_lens = [4i32];

    let trials = 20_000u32;
    let mut counts = std::collections::HashMap::<i32, u32>::new();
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
        let mut d = q[3].0;
        for &(id, p) in &q {
            cdf += p;
            if cdf > u {
                d = id;
                break;
            }
        }
        let mut out_ids = vec![0i32; 2];
        let mut out_num = vec![0i32; 1];
        stoch_verify_multi_slot_model(
            &PartialsView {
                vals: &vals,
                ids: &ids,
                num_partials: nbpr,
                top_k,
            },
            &[smp],
            &DraftBatch {
                tokens: &[d],
                dist: Some((&d_ids, &d_probs, &d_lens)),
                stride_k: 1,
            },
            k,
            2,
            &mut out_ids,
            &mut out_num,
        );
        *counts.entry(out_ids[0]).or_default() += 1;
    }
    for (e, wi) in top0.iter().zip(&w) {
        let p = wi / wsum;
        let emp = f64::from(*counts.get(&e.1).unwrap_or(&0)) / f64::from(trials);
        let sigma = (p * (1.0 - p) / f64::from(trials)).sqrt();
        assert!(
            (emp - p).abs() <= 5.0 * sigma + 1e-3,
            "token {}: empirical {emp} vs target {p}",
            e.1
        );
    }
}
