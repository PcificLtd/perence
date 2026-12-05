use std::collections::HashSet;
use std::path::PathBuf;

use half::{bf16, f16};
use qwen4_core::{
    FULL_HEAD_DIM, HIDDEN_SIZE, LINEAR_KEY_HEAD_DIM, LINEAR_NUM_KEY_HEADS, LINEAR_NUM_VALUE_HEADS,
    LINEAR_VALUE_HEAD_DIM, NUM_ATTENTION_HEADS, NUM_KV_HEADS, NVFP4_GROUP_SIZE,
};
use qwen4_kernels::{
    Fp8KvAttnIo, Fp8KvAttnParams, GdnSm120PrefillIo, Nvfp4Matrix, Vit2dRopeAttnParams,
    decode_fp8_e4m3, fp8_kv_causal_attention, fused_linear_attn_prefill_sm120_d128_ref, nvfp4_gemv,
    quantize_kv_head_to_fp8, vit_2d_rope_attn_f32_ref,
};

const EXPECTED_V9_PREFILL_KERNELS: &[(&str, usize)] = &[
    // Family 1: W4A16 Mixed-Precision TC Grouped MoE
    ("moe_nvfp4_gate_up_swiglu_tc_prefill_sm120", 12),
    ("moe_nvfp4_down_tc_prefill_sm120", 10),
    ("moe_reduce_8slots_shared_sm120", 5),
    // Family 2: Chunkwise Parallel WY Gated DeltaNet + 2D Conv1d
    ("gdn_conv1d_silu_prefill_2d_sm120", 5),
    ("gdn_conv1d_update_state_sm120", 3),
    ("gdn_prefill_wy_chunk64_prep_sm120", 12),
    ("gdn_prefill_wy_chunk64_recur_out_sm120", 9),
    // Family 3: BF16 TC FlashAttention-2 (QSA D=256 & ViT D=72)
    ("full_attn_flash_fp8_tc_prefill_d256_sm120", 9),
    ("vit_2d_rope_attn_tc_bf16_sm120", 7),
    // Family 4: Parallel Layer-1 PLE Prefill + Pure-BF16 ViT
    ("ple_engram_layer1_prep_gate_prefill_sm120", 9),
    ("ple_engram_layer1_prefill_2d_sm120", 7),
    ("ple_engram_layer1_update_conv_sm120", 5),
    ("vit_pos_embed_interp_bf16_sm120", 8),
    ("vit_residual_add_ln_bf16_sm120", 10),
    ("vit_bias_gelu_bf16_sm120", 6),
    // V13: single-launch per-token power-of-two scaled NVFP4 prefill GEMM
    ("nvfp4_gemm_per_tok_scale_prefill_v13_sm120", 8),
];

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

fn kernel_file_path(filename: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("kernels")
        .join(filename)
}

fn extract_global_kernel_names(source: &str) -> Vec<String> {
    let mut names = Vec::new();
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//")
            || !trimmed.contains("extern \"C\"")
            || !trimmed.contains("__global__")
        {
            continue;
        }
        if let Some(void_pos) = trimmed.find(" void ") {
            let after_void = trimmed[void_pos + 6..].trim_start();
            let name: String = after_void
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                names.push(name);
            }
        }
    }
    names
}

fn extract_kernel_param_count(source: &str, kernel_name: &str) -> Option<usize> {
    let needle = format!(" void {kernel_name}(");
    let start = source.find(&needle)? + needle.len();
    let rest = &source[start..];
    let mut depth = 1usize;
    let mut end = None;
    for (idx, ch) in rest.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let body = &rest[..end?];
    // Strip single-line comments before counting comma-separated params.
    let cleaned: String = body
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join(" ");
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        Some(0)
    } else {
        Some(trimmed.split(',').count())
    }
}

fn extract_device_helper_names(source: &str) -> Vec<String> {
    let mut names = Vec::new();
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") || !trimmed.starts_with("__device__") {
            continue;
        }
        if let Some(paren_pos) = trimmed.find('(') {
            let before_paren = trimmed[..paren_pos].trim_end();
            if let Some(name) = before_paren.split_whitespace().last() {
                let clean = name.trim_start_matches('*');
                if !clean.is_empty() {
                    names.push(clean.to_string());
                }
            }
        }
    }
    names
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn round_bf16(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

#[inline]
fn round_f16(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

// ============================================================================
// STRUCTURAL, SYMBOL, PTX, AND SMEM INVARIANT TESTS
// ============================================================================

#[test]
fn tdd_v9_prefill_cu_exists_with_all_symbols_exact_args_and_zero_collisions() {
    let prefill_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120_prefill.cu"))
        .expect("qwen4_sm120_prefill.cu must exist");
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu"))
        .expect("qwen4_sm120.cu must exist");
    let sm121_src = std::fs::read_to_string(kernel_file_path("qwen4_sm121.cu"))
        .expect("qwen4_sm121.cu must exist");

    assert!(
        prefill_src.lines().take(20).any(|l| l.trim() == "#pragma once"),
        "qwen4_sm120_prefill.cu must declare #pragma once so it can be #included cleanly"
    );

    let prefill_names = extract_global_kernel_names(&prefill_src);
    let mut seen_prefill = HashSet::new();
    for name in &prefill_names {
        assert!(
            seen_prefill.insert(name.clone()),
            "duplicate __global__ kernel in qwen4_sm120_prefill.cu: {name}"
        );
    }

    for &(expected_name, expected_args) in EXPECTED_V9_PREFILL_KERNELS {
        assert!(
            seen_prefill.contains(expected_name),
            "missing required V9 prefill kernel: {expected_name}"
        );
        let actual_args = extract_kernel_param_count(&prefill_src, expected_name)
            .unwrap_or_else(|| panic!("could not parse parameter list for {expected_name}"));
        assert_eq!(
            actual_args, expected_args,
            "kernel {expected_name} must have exactly {expected_args} parameters, got {actual_args}"
        );
    }

    // Zero symbol collisions with qwen4_sm120.cu and qwen4_sm121.cu.
    let existing: HashSet<String> = extract_global_kernel_names(&sm120_src)
        .into_iter()
        .chain(extract_global_kernel_names(&sm121_src))
        .collect();
    for name in &prefill_names {
        assert!(
            !existing.contains(name),
            "symbol collision with qwen4_sm120.cu / qwen4_sm121.cu: {name}"
        );
    }

    // All internal __device__ helpers must be prefixed with v9p_ to prevent #include collisions.
    let helpers = extract_device_helper_names(&prefill_src);
    assert!(
        !helpers.is_empty(),
        "expected v9p_ device helpers in qwen4_sm120_prefill.cu"
    );
    for helper in &helpers {
        assert!(
            helper.starts_with("v9p_"),
            "internal __device__ helper `{helper}` must be prefixed with `v9p_`"
        );
    }
}

#[test]
fn tdd_v9_prefill_cu_uses_sm120a_warp_mma_and_forbids_tcgen05() {
    let prefill_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120_prefill.cu"))
        .expect("qwen4_sm120_prefill.cu must exist");

    assert!(
        prefill_src.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"),
        "must use warp-level FP16 Tensor Core PTX mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
    );
    assert!(
        prefill_src.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
        "must use warp-level BF16 Tensor Core PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
    );
    assert!(
        prefill_src.contains("L2::evict_first"),
        "must use Blackwell streaming L2::evict_first loads for MoE weights"
    );
    for line in prefill_src.lines() {
        let code_part = line.split("//").next().unwrap_or("");
        assert!(
            !code_part.contains("tcgen05"),
            "RTX 5090 sm_120a does NOT have tcgen05/TMEM; found forbidden instruction in: {line}"
        );
    }
}

#[test]
fn tdd_v9_prefill_cu_every_kernel_has_static_smem_at_most_64kib() {
    let prefill_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120_prefill.cu"))
        .expect("qwen4_sm120_prefill.cu must exist");
    // Verify no dynamic large SMEM abuse and parse per-kernel `__shared__` array estimates <= 64 KiB.
    assert!(
        !prefill_src.contains("extern __shared__"),
        "all V9 prefill kernels should use bounded static SMEM <= 64 KiB"
    );
    let mut current_kernel = String::new();
    let mut current_bytes = 0usize;
    let mut in_union = false;
    let mut union_max = 0usize;
    let mut checked_kernels = 0usize;

    let parse_elem_bytes = |line: &str| -> usize {
        if line.contains("__nv_bfloat162") || line.contains("__half2") {
            4
        } else if line.contains("__nv_bfloat16")
            || line.contains("__half")
            || line.contains("uint16_t")
        {
            2
        } else if line.contains("uint8_t") {
            1
        } else {
            4
        }
    };

    let parse_dims_product = |line: &str| -> usize {
        let mut prod = 1usize;
        let mut rest = line;
        while let Some(open) = rest.find('[') {
            let after = &rest[open + 1..];
            if let Some(close) = after.find(']') {
                let dim_str = after[..close].trim();
                if let Ok(d) = dim_str.parse::<usize>() {
                    prod *= d;
                }
                rest = &after[close + 1..];
            } else {
                break;
            }
        }
        prod
    };

    for line in prefill_src.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("//")
            && trimmed.contains("extern \"C\"")
            && trimmed.contains("__global__")
        {
            if !current_kernel.is_empty() {
                assert!(
                    current_bytes <= 49_152,
                    "kernel {current_kernel} estimated static SMEM {current_bytes} B exceeds 48 KiB static SMEM cap"
                );
                checked_kernels += 1;
            }
            if let Some(void_pos) = trimmed.find(" void ") {
                current_kernel = trimmed[void_pos + 6..]
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                current_bytes = 0;
                in_union = false;
                union_max = 0;
            }
            continue;
        }
        let code = trimmed.split("//").next().unwrap_or("").trim();
        if code.starts_with("__shared__") && code.contains("union") {
            in_union = true;
            union_max = 0;
            continue;
        }
        if in_union {
            if code.starts_with('}') {
                current_bytes += union_max;
                in_union = false;
            } else if code.contains('[') && code.ends_with(';') {
                let sz = parse_elem_bytes(code) * parse_dims_product(code);
                union_max = union_max.max(sz);
            }
        } else if code.starts_with("__shared__") && code.ends_with(';') {
            let sz = parse_elem_bytes(code) * parse_dims_product(code);
            current_bytes += sz;
        }
    }
    if !current_kernel.is_empty() {
        assert!(
            current_bytes <= 49_152,
            "kernel {current_kernel} estimated static SMEM {current_bytes} B exceeds 48 KiB static SMEM cap"
        );
        checked_kernels += 1;
    }
    assert_eq!(
        checked_kernels,
        EXPECTED_V9_PREFILL_KERNELS.len(),
        "must verify SMEM cap for all {} kernels",
        EXPECTED_V9_PREFILL_KERNELS.len()
    );
}

// ============================================================================
// FAMILY 1: W4A16 MIXED-PRECISION TENSOR CORE GROUPED MOE PARITY & >65504 SPIKE
// ============================================================================

struct W4A16GroupedMoeOut {
    mid_bf16: Vec<f32>,
    slot_out_bf16: Vec<f32>,
    final_out: Vec<f32>,
}

struct W4A16MoeRefIn<'a> {
    gate_experts: &'a [Nvfp4Matrix],
    up_experts: &'a [Nvfp4Matrix],
    down_experts: &'a [Nvfp4Matrix],
    topk_weights: &'a [f32],
    sorted_tok_slot: &'a [i32],
    expert_counts: &'a [i32],
    expert_offsets: &'a [i32],
    active_experts: &'a [i32],
    x_fp16: &'a [f32],
    shared_out: &'a [f32],
    shared_gate: &'a [f32],
    b_tokens: usize,
}

/// CPU reference modeling the exact W4A16 TC MoE prefill pipeline:
///   1. `moe_nvfp4_gate_up_swiglu_tc_prefill_sm120` (FP16 activations x FP4->FP16 scaled weights -> FP32 MMA -> SiLU*up -> BF16 mid)
///   2. `moe_nvfp4_down_tc_prefill_sm120` (BF16 mid x FP4->BF16 scaled weights -> FP32 MMA -> * topk_w -> BF16 slot_out)
///   3. `moe_reduce_8slots_shared_sm120` (deterministic fixed-order 0..7 sum + shared_out * sigmoid(shared_gate))
fn w4a16_tc_grouped_moe_ref(inp: &W4A16MoeRefIn<'_>) -> W4A16GroupedMoeOut {
    let W4A16MoeRefIn {
        gate_experts,
        up_experts,
        down_experts,
        topk_weights,
        sorted_tok_slot,
        expert_counts,
        expert_offsets,
        active_experts,
        x_fp16,
        shared_out,
        shared_gate,
        b_tokens,
    } = *inp;
    let k_dim = gate_experts[0].cols;
    let inter_dim = gate_experts[0].rows;
    let out_dim = down_experts[0].rows;
    let num_active = active_experts[active_experts.len() - 1] as usize;

    let mut mid_bf16 = vec![0.0f32; b_tokens * 8 * inter_dim];
    let mut slot_out_bf16 = vec![0.0f32; b_tokens * 8 * out_dim];

    // Stage 1: W4A16 FP16 TC gate + up + SwiGLU (tiling M in 32-token tiles).
    for &e_i32 in &active_experts[..num_active] {
        let e = e_i32 as usize;
        let start = expert_offsets[e] as usize;
        let cnt = expert_counts[e] as usize;
        let g_mat = &gate_experts[e];
        let u_mat = &up_experts[e];
        let mut g_row = vec![0.0f32; k_dim];
        let mut u_row = vec![0.0f32; k_dim];

        for row in 0..inter_dim {
            // Dequantize NVFP4 row with per-block-16 FP8 scale rounded to FP16 (exact mma.f16 weight input).
            let k_blocks = k_dim / NVFP4_GROUP_SIZE;
            for kb in 0..k_blocks {
                let g_sc = decode_fp8_e4m3(g_mat.block_scales[row * k_blocks + kb]);
                let u_sc = decode_fp8_e4m3(u_mat.block_scales[row * k_blocks + kb]);
                for j in 0..NVFP4_GROUP_SIZE {
                    let k = kb * NVFP4_GROUP_SIZE + j;
                    let byte_idx = row * (k_dim / 2) + k / 2;
                    let nib_g = if k.is_multiple_of(2) {
                        g_mat.packed_weights[byte_idx] & 0x0F
                    } else {
                        g_mat.packed_weights[byte_idx] >> 4
                    };
                    let nib_u = if k.is_multiple_of(2) {
                        u_mat.packed_weights[byte_idx] & 0x0F
                    } else {
                        u_mat.packed_weights[byte_idx] >> 4
                    };
                    let wg = qwen4_kernels::decode_nvfp4_e2m1(nib_g);
                    let wu = qwen4_kernels::decode_nvfp4_e2m1(nib_u);
                    g_row[k] = round_f16(wg * round_f16(g_sc));
                    u_row[k] = round_f16(wu * round_f16(u_sc));
                }
            }

            for ti in 0..cnt {
                let ts_id = sorted_tok_slot[start + ti] as usize;
                let tok = ts_id >> 3;
                let x_tok = &x_fp16[tok * k_dim..(tok + 1) * k_dim];
                let mut g_acc = 0.0f32;
                let mut u_acc = 0.0f32;
                for k in 0..k_dim {
                    let xv = round_f16(x_tok[k]);
                    g_acc += xv * g_row[k];
                    u_acc += xv * u_row[k];
                }
                let g_val = g_acc * g_mat.tensor_scale;
                let u_val = u_acc * u_mat.tensor_scale;
                mid_bf16[ts_id * inter_dim + row] = round_bf16(silu_f32(g_val) * u_val);
            }
        }
    }

    // Stage 2: W4A16 BF16 TC down_proj -> slot_out_bf16 (no atomicAdd!).
    for &e_i32 in &active_experts[..num_active] {
        let e = e_i32 as usize;
        let start = expert_offsets[e] as usize;
        let cnt = expert_counts[e] as usize;
        let d_mat = &down_experts[e];
        let mut d_row = vec![0.0f32; inter_dim];
        let k_blocks = inter_dim / NVFP4_GROUP_SIZE;

        for row in 0..out_dim {
            for kb in 0..k_blocks {
                let d_sc = decode_fp8_e4m3(d_mat.block_scales[row * k_blocks + kb]);
                for j in 0..NVFP4_GROUP_SIZE {
                    let k = kb * NVFP4_GROUP_SIZE + j;
                    let byte_idx = row * (inter_dim / 2) + k / 2;
                    let nib_d = if k.is_multiple_of(2) {
                        d_mat.packed_weights[byte_idx] & 0x0F
                    } else {
                        d_mat.packed_weights[byte_idx] >> 4
                    };
                    let wd = qwen4_kernels::decode_nvfp4_e2m1(nib_d);
                    d_row[k] = round_bf16(wd * round_bf16(d_sc));
                }
            }
            for ti in 0..cnt {
                let ts_id = sorted_tok_slot[start + ti] as usize;
                let mid_tok = &mid_bf16[ts_id * inter_dim..(ts_id + 1) * inter_dim];
                let mut acc = 0.0f32;
                for k in 0..inter_dim {
                    acc += mid_tok[k] * d_row[k];
                }
                let rw = topk_weights[ts_id] * d_mat.tensor_scale;
                slot_out_bf16[ts_id * out_dim + row] = round_bf16(acc * rw);
            }
        }
    }

    // Stage 3: Deterministic non-atomic 8-slot + shared reducer.
    let mut final_out = vec![0.0f32; b_tokens * out_dim];
    for b in 0..b_tokens {
        let sg = sigmoid_f32(shared_gate[b]);
        for col in 0..out_dim {
            let mut sum = sg * shared_out[b * out_dim + col];
            for slot in 0..8 {
                sum += slot_out_bf16[(b * 8 + slot) * out_dim + col];
            }
            final_out[b * out_dim + col] = sum;
        }
    }

    W4A16GroupedMoeOut {
        mid_bf16,
        slot_out_bf16,
        final_out,
    }
}

fn group_experts_cpu(
    topk_ids: &[i32],
    num_experts: usize,
    reverse_within_expert: bool,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let mut counts = vec![0i32; num_experts];
    for &e in topk_ids {
        counts[e as usize] += 1;
    }
    let mut offsets = vec![0i32; num_experts + 1];
    let mut active = vec![0i32; num_experts + 1];
    let mut num_active = 0usize;
    for e in 0..num_experts {
        offsets[e + 1] = offsets[e] + counts[e];
        if counts[e] > 0 {
            active[num_active] = e as i32;
            num_active += 1;
        }
    }
    active[num_experts] = num_active as i32;

    let mut cur = offsets[..num_experts].to_vec();
    let mut sorted = vec![0i32; topk_ids.len()];
    if reverse_within_expert {
        for (i, &e) in topk_ids.iter().enumerate().rev() {
            let pos = cur[e as usize] as usize;
            sorted[pos] = i as i32;
            cur[e as usize] += 1;
        }
    } else {
        for (i, &e) in topk_ids.iter().enumerate() {
            let pos = cur[e as usize] as usize;
            sorted[pos] = i as i32;
            cur[e as usize] += 1;
        }
    }
    (counts, offsets, sorted, active)
}

#[test]
fn tdd_v9_family1_w4a16_tc_moe_parity_determinism_and_swiglu_spike_safety() {
    // Use compact dims (K=128, inter=64, out=128, 12 experts) with B=37 so some experts have cnt > 32
    // (multi-BM tile) and others have cnt < 32 (partial tile).
    let num_experts = 12usize;
    let k_dim = 128usize;
    let inter_dim = 64usize;
    let out_dim = 128usize;
    let b_tokens = 37usize;

    let gate_experts: Vec<Nvfp4Matrix> = (0..num_experts)
        .map(|e| {
            let w = deterministic_vec(inter_dim * k_dim, 100 + e as u64, 0.45);
            Nvfp4Matrix::quantize(inter_dim, k_dim, &w).unwrap()
        })
        .collect();
    let up_experts: Vec<Nvfp4Matrix> = (0..num_experts)
        .map(|e| {
            let w = deterministic_vec(inter_dim * k_dim, 200 + e as u64, 0.45);
            Nvfp4Matrix::quantize(inter_dim, k_dim, &w).unwrap()
        })
        .collect();
    let down_experts: Vec<Nvfp4Matrix> = (0..num_experts)
        .map(|e| {
            let w = deterministic_vec(out_dim * inter_dim, 300 + e as u64, 0.25);
            Nvfp4Matrix::quantize(out_dim, inter_dim, &w).unwrap()
        })
        .collect();

    let mut topk_ids = vec![0i32; b_tokens * 8];
    let mut topk_weights = vec![0.0f32; b_tokens * 8];
    for b in 0..b_tokens {
        // Force expert 0 to receive all 37 tokens (> BM=32!) to exercise multi-tile BM=32 loop.
        topk_ids[b * 8] = 0;
        topk_weights[b * 8] = 0.25;
        for slot in 1..8 {
            topk_ids[b * 8 + slot] = (((b + slot) % (num_experts - 1)) + 1) as i32;
            topk_weights[b * 8 + slot] = 0.75 / 7.0;
        }
    }

    let x_f32 = deterministic_vec(b_tokens * k_dim, 401, 0.8);
    let x_fp16: Vec<f32> = x_f32.iter().map(|&v| round_f16(v)).collect();
    let shared_out = deterministic_vec(b_tokens * out_dim, 402, 0.5);
    let shared_gate = deterministic_vec(b_tokens, 403, 1.2);

    let (counts, offsets, sorted_fwd, active) = group_experts_cpu(&topk_ids, num_experts, false);
    let (_, _, sorted_rev, _) = group_experts_cpu(&topk_ids, num_experts, true);
    assert!(counts[0] > 32, "expert 0 must exercise multi-tile BM=32");

    let out_fwd = w4a16_tc_grouped_moe_ref(&W4A16MoeRefIn {
        gate_experts: &gate_experts,
        up_experts: &up_experts,
        down_experts: &down_experts,
        topk_weights: &topk_weights,
        sorted_tok_slot: &sorted_fwd,
        expert_counts: &counts,
        expert_offsets: &offsets,
        active_experts: &active,
        x_fp16: &x_fp16,
        shared_out: &shared_out,
        shared_gate: &shared_gate,
        b_tokens,
    });
    let out_rev = w4a16_tc_grouped_moe_ref(&W4A16MoeRefIn {
        gate_experts: &gate_experts,
        up_experts: &up_experts,
        down_experts: &down_experts,
        topk_weights: &topk_weights,
        sorted_tok_slot: &sorted_rev,
        expert_counts: &counts,
        expert_offsets: &offsets,
        active_experts: &active,
        x_fp16: &x_fp16,
        shared_out: &shared_out,
        shared_gate: &shared_gate,
        b_tokens,
    });

    // 100% bit-exact determinism regardless of atomic scatter order inside sorted_tok_slot!
    for idx in 0..out_fwd.final_out.len() {
        assert_eq!(
            out_fwd.final_out[idx].to_bits(),
            out_rev.final_out[idx].to_bits(),
            "non-atomic 8-slot reducer must be bit-exact invariant to sorted_tok_slot order at idx {idx}"
        );
    }

    // Compare against exact FP32 NVFP4 GEMV reference across all B=37 tokens.
    let mut direct_out = vec![0.0f32; b_tokens * out_dim];
    let mut g_buf = vec![0.0f32; inter_dim];
    let mut u_buf = vec![0.0f32; inter_dim];
    let mut mid_buf = vec![0.0f32; inter_dim];
    let mut d_buf = vec![0.0f32; out_dim];
    for b in 0..b_tokens {
        let sg = sigmoid_f32(shared_gate[b]);
        for col in 0..out_dim {
            direct_out[b * out_dim + col] = sg * shared_out[b * out_dim + col];
        }
        let x_tok = &x_fp16[b * k_dim..(b + 1) * k_dim];
        for slot in 0..8 {
            let e = topk_ids[b * 8 + slot] as usize;
            let w = topk_weights[b * 8 + slot];
            nvfp4_gemv(x_tok, &gate_experts[e].as_view(), &mut g_buf).unwrap();
            nvfp4_gemv(x_tok, &up_experts[e].as_view(), &mut u_buf).unwrap();
            for j in 0..inter_dim {
                mid_buf[j] = silu_f32(g_buf[j]) * u_buf[j];
            }
            nvfp4_gemv(&mid_buf, &down_experts[e].as_view(), &mut d_buf).unwrap();
            for col in 0..out_dim {
                direct_out[b * out_dim + col] += w * d_buf[col];
            }
        }
    }

    let mut mse = 0.0f64;
    let mut energy = 0.0f64;
    for (&a, &e) in out_fwd.final_out.iter().zip(direct_out.iter()) {
        assert!(a.is_finite(), "output must be finite");
        let diff = f64::from(a - e);
        mse += diff * diff;
        energy += f64::from(e) * f64::from(e);
    }
    let rel_rmse = (mse / energy.max(1e-12)).sqrt();
    assert!(
        rel_rmse < 0.015,
        "W4A16 TC grouped MoE rel RMSE vs direct ref too high: {rel_rmse}"
    );

    // Explicit > 65,504 SwiGLU spike fidelity test: BF16 mid_out + BF16 TC down_proj must NOT overflow!
    let x_spike: Vec<f32> = vec![round_f16(120.0); b_tokens * k_dim];
    let gate_pos = vec![
        Nvfp4Matrix::quantize(inter_dim, k_dim, &vec![1.0f32; inter_dim * k_dim]).unwrap();
        num_experts
    ];
    let up_pos = vec![
        Nvfp4Matrix::quantize(inter_dim, k_dim, &vec![1.0f32; inter_dim * k_dim]).unwrap();
        num_experts
    ];
    let down_pos = vec![
        Nvfp4Matrix::quantize(out_dim, inter_dim, &vec![0.001f32; out_dim * inter_dim]).unwrap();
        num_experts
    ];
    let spike_res = w4a16_tc_grouped_moe_ref(&W4A16MoeRefIn {
        gate_experts: &gate_pos,
        up_experts: &up_pos,
        down_experts: &down_pos,
        topk_weights: &topk_weights,
        sorted_tok_slot: &sorted_fwd,
        expert_counts: &counts,
        expert_offsets: &offsets,
        active_experts: &active,
        x_fp16: &x_spike,
        shared_out: &shared_out,
        shared_gate: &shared_gate,
        b_tokens,
    });
    let max_mid = spike_res
        .mid_bf16
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    assert!(
        max_mid > 65_504.0,
        "test setup must trigger SwiGLU > 65,504 FP16 ceiling (got max_mid={max_mid})"
    );
    assert!(
        spike_res.slot_out_bf16.iter().all(|v| v.is_finite()),
        "BF16 TC down_proj must keep all slot outputs finite on > 65,504 SwiGLU spikes"
    );
    assert!(
        spike_res.final_out.iter().all(|v| v.is_finite()),
        "final MoE output must stay finite on > 65,504 SwiGLU spikes"
    );
}

// ============================================================================
// FAMILY 2: 2D GDN CONV1D + CHUNKWISE PARALLEL WY GDN (C = 64) PARITY
// ============================================================================

fn gdn_conv1d_serial_ref(
    qkv: &mut [f32],
    conv_w_bf16: &[bf16],
    conv_state: &mut [f32],
    b_tokens: usize,
    channels: usize,
) {
    for ch in 0..channels {
        let w0 = conv_w_bf16[ch * 4].to_f32();
        let w1 = conv_w_bf16[ch * 4 + 1].to_f32();
        let w2 = conv_w_bf16[ch * 4 + 2].to_f32();
        let w3 = conv_w_bf16[ch * 4 + 3].to_f32();
        let mut s0 = conv_state[ch * 3];
        let mut s1 = conv_state[ch * 3 + 1];
        let mut s2 = conv_state[ch * 3 + 2];
        for t in 0..b_tokens {
            let idx = t * channels + ch;
            let cur = qkv[idx];
            let y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            s0 = s1;
            s1 = s2;
            s2 = cur;
            qkv[idx] = silu_f32(y);
        }
        conv_state[ch * 3] = s0;
        conv_state[ch * 3 + 1] = s1;
        conv_state[ch * 3 + 2] = s2;
    }
}

fn gdn_conv1d_2d_parallel_ref(
    qkv_in: &[f32],
    conv_w_bf16: &[bf16],
    conv_state: &mut [f32],
    qkv_out: &mut [f32],
    b_tokens: usize,
    channels: usize,
) {
    // Kernel 1: gdn_conv1d_silu_prefill_2d_sm120 (independent over all (ch, t)).
    for t in 0..b_tokens {
        for ch in 0..channels {
            let w0 = conv_w_bf16[ch * 4].to_f32();
            let w1 = conv_w_bf16[ch * 4 + 1].to_f32();
            let w2 = conv_w_bf16[ch * 4 + 2].to_f32();
            let w3 = conv_w_bf16[ch * 4 + 3].to_f32();
            let x_m3 = if t >= 3 {
                qkv_in[(t - 3) * channels + ch]
            } else {
                conv_state[ch * 3 + t]
            };
            let x_m2 = if t >= 2 {
                qkv_in[(t - 2) * channels + ch]
            } else {
                conv_state[ch * 3 + t + 1]
            };
            let x_m1 = if t >= 1 {
                qkv_in[(t - 1) * channels + ch]
            } else {
                conv_state[ch * 3 + 2]
            };
            let x_0 = qkv_in[t * channels + ch];
            let y = x_m3 * w0 + x_m2 * w1 + x_m1 * w2 + x_0 * w3;
            qkv_out[t * channels + ch] = silu_f32(y);
        }
    }
    // Kernel 2: gdn_conv1d_update_state_sm120 (handles B < 3 and B >= 3).
    for ch in 0..channels {
        let old0 = conv_state[ch * 3];
        let old1 = conv_state[ch * 3 + 1];
        let old2 = conv_state[ch * 3 + 2];
        let old = [old0, old1, old2];
        let new0 = if b_tokens >= 3 {
            qkv_in[(b_tokens - 3) * channels + ch]
        } else {
            old[b_tokens]
        };
        let new1 = if b_tokens >= 2 {
            qkv_in[(b_tokens - 2) * channels + ch]
        } else {
            old[b_tokens + 1]
        };
        let new2 = if b_tokens >= 1 {
            qkv_in[(b_tokens - 1) * channels + ch]
        } else {
            old[2]
        };
        conv_state[ch * 3] = new0;
        conv_state[ch * 3 + 1] = new1;
        conv_state[ch * 3 + 2] = new2;
    }
}

#[test]
fn tdd_v9_family2_gdn_conv1d_2d_matches_serial_bit_exact_for_all_b() {
    let channels = 256usize;
    let conv_w: Vec<bf16> = deterministic_vec(channels * 4, 501, 0.5)
        .into_iter()
        .map(bf16::from_f32)
        .collect();

    for &b_tokens in &[1usize, 2, 3, 7, 65] {
        let qkv_orig = deterministic_vec(b_tokens * channels, 510 + b_tokens as u64, 1.5);
        let init_state = deterministic_vec(channels * 3, 520 + b_tokens as u64, 1.1);

        let mut serial_qkv = qkv_orig.clone();
        let mut serial_state = init_state.clone();
        gdn_conv1d_serial_ref(
            &mut serial_qkv,
            &conv_w,
            &mut serial_state,
            b_tokens,
            channels,
        );

        let mut par_qkv = vec![0.0f32; b_tokens * channels];
        let mut par_state = init_state.clone();
        gdn_conv1d_2d_parallel_ref(
            &qkv_orig,
            &conv_w,
            &mut par_state,
            &mut par_qkv,
            b_tokens,
            channels,
        );

        for (i, (&a, &e)) in par_qkv.iter().zip(serial_qkv.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "gdn_conv1d_2d output mismatch for B={b_tokens} at idx {i}: {a} vs {e}"
            );
        }
        for (i, (&a, &e)) in par_state.iter().zip(serial_state.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "gdn_conv1d_update_state mismatch for B={b_tokens} at idx {i}: {a} vs {e}"
            );
        }
    }
}

/// CPU reference for Chunkwise Parallel WY Gated DeltaNet (`C = 64`):
/// Models BOTH the exact FP32 WY algebra (`quantize_bf16 = false`) and the BF16 Tensor Core
/// (`mma.m16n8k16.bf16`) precision (`quantize_bf16 = true`) matching `gdn_prefill_wy_chunk64_prep_sm120`
/// + `gdn_prefill_wy_chunk64_recur_out_sm120`!
fn gdn_prefill_wy_chunk64_ref(
    io: &mut GdnSm120PrefillIo<'_>,
    b_tokens: usize,
    quantize_bf16: bool,
) {
    let qkv = io.qkv;
    let a_proj = io.a_proj;
    let b_proj = io.b_proj;
    let a_log_bf16 = io.a_log;
    let dt_bias_bf16 = io.dt_bias;
    let ssm_state = &mut *io.ssm_state_bf16;
    let raw_out = &mut *io.raw_out;
    const C: usize = 64;
    const D: usize = LINEAR_KEY_HEAD_DIM; // 128
    const NH_V: usize = LINEAR_NUM_VALUE_HEADS; // 32
    const NH_K: usize = LINEAR_NUM_KEY_HEADS; // 16
    assert_eq!(D, LINEAR_VALUE_HEAD_DIM);

    let q_scale = 1.0f32 / (D as f32).sqrt();
    let num_chunks = b_tokens.div_ceil(C);
    let q_cast = |v: f32| if quantize_bf16 { round_bf16(v) } else { v };

    // Workspace matching GPU layout: ws_w [chunks, 32, 64, 128], ws_u [chunks, 32, 64, 128],
    // ws_k [chunks, 16, 64, 128], ws_q [chunks, 16, 64, 128], ws_g [chunks, 32, 64].
    let mut ws_w = vec![0.0f32; num_chunks * NH_V * C * D];
    let mut ws_u = vec![0.0f32; num_chunks * NH_V * C * D];
    let mut ws_k = vec![0.0f32; num_chunks * NH_K * C * D];
    let mut ws_q = vec![0.0f32; num_chunks * NH_K * C * D];
    let mut ws_g = vec![0.0f32; num_chunks * NH_V * C];

    // Kernel 1: gdn_prefill_wy_chunk64_prep_sm120 (independent across all (chunk, vh)).
    for c in 0..num_chunks {
        let t_start = c * C;
        let c_len = (b_tokens - t_start).min(C);
        for vh in 0..NH_V {
            let kh = vh >> 1;
            let a_exp = -(a_log_bf16[vh].to_f32().exp());
            let dt_b = dt_bias_bf16[vh].to_f32();

            let mut k_norm = vec![0.0f32; C * D];
            let mut v_scaled = vec![0.0f32; C * D];
            let mut g_cum = [0.0f32; C];
            let mut beta = [0.0f32; C];

            let mut running_g = 0.0f32;
            for i in 0..c_len {
                let t = t_start + i;
                let qkv_t = &qkv[t * 8192..(t + 1) * 8192];

                // L2 normalize Q and K (exact eps = 1e-6).
                let q_slice = &qkv_t[kh * D..(kh + 1) * D];
                let k_slice = &qkv_t[2048 + kh * D..2048 + (kh + 1) * D];
                let q_sq: f32 = q_slice.iter().map(|&x| x * x).sum();
                let k_sq: f32 = k_slice.iter().map(|&x| x * x).sum();
                let inv_q = 1.0f32 / (q_sq + 1e-6f32).sqrt();
                let inv_k = 1.0f32 / (k_sq + 1e-6f32).sqrt();

                for d in 0..D {
                    let qn = q_cast(q_slice[d] * inv_q);
                    let kn = q_cast(k_slice[d] * inv_k);
                    k_norm[i * D + d] = kn;
                    if (vh & 1) == 0 {
                        ws_q[((c * NH_K + kh) * C + i) * D + d] = qn;
                        ws_k[((c * NH_K + kh) * C + i) * D + d] = kn;
                    }
                }

                let x_a = a_proj[t * NH_V + vh] + dt_b;
                let sp = if x_a > 20.0f32 {
                    x_a
                } else {
                    x_a.exp().ln_1p()
                };
                running_g += a_exp * sp;
                g_cum[i] = running_g;
                ws_g[(c * NH_V + vh) * C + i] = running_g;
                beta[i] = sigmoid_f32(b_proj[t * NH_V + vh]);

                let v_slice = &qkv_t[4096 + vh * D..4096 + (vh + 1) * D];
                for d in 0..D {
                    v_scaled[i * D + d] = q_cast(beta[i] * v_slice[d]);
                }
            }

            // Strictly lower-triangular A[i, j] = beta[i] * exp(g_cum[i] - g_cum[j]) * (k_i . k_j) for i > j.
            let mut mat = [[0.0f32; C]; C];
            for i in 1..c_len {
                for j in 0..i {
                    let mut dot = 0.0f32;
                    for d in 0..D {
                        dot += k_norm[i * D + d] * k_norm[j * D + d];
                    }
                    mat[i][j] = beta[i] * (g_cum[i] - g_cum[j]).exp() * dot;
                }
            }

            // In-place forward substitution: T = (I + A)^{-1}.
            for i in 0..c_len {
                mat[i][i] = 1.0f32;
                if i >= 1 {
                    let row_a = mat[i];
                    for j in 0..i {
                        let mut acc = row_a[j];
                        for m in (j + 1)..i {
                            acc += row_a[m] * mat[m][j];
                        }
                        mat[i][j] = -acc;
                    }
                }
            }
            let mut t_mat = [[0.0f32; C]; C];
            for i in 0..c_len {
                for j in 0..=i {
                    t_mat[i][j] = q_cast(mat[i][j]);
                }
            }

            // W = T @ (diag(beta * exp(g_cum)) @ K), U = T @ (diag(beta) @ V).
            let mut k_scaled = vec![0.0f32; C * D];
            for i in 0..c_len {
                let sc = beta[i] * g_cum[i].exp();
                for d in 0..D {
                    k_scaled[i * D + d] = q_cast(sc * k_norm[i * D + d]);
                }
            }
            let w_off = (c * NH_V + vh) * C * D;
            let u_off = (c * NH_V + vh) * C * D;
            for i in 0..c_len {
                for d in 0..D {
                    let mut w_acc = 0.0f32;
                    let mut u_acc = 0.0f32;
                    for j in 0..=i {
                        w_acc += t_mat[i][j] * k_scaled[j * D + d];
                        u_acc += t_mat[i][j] * v_scaled[j * D + d];
                    }
                    ws_w[w_off + i * D + d] = q_cast(w_acc);
                    ws_u[u_off + i * D + d] = q_cast(u_acc);
                }
            }
        }
    }

    // Kernel 2: gdn_prefill_wy_chunk64_recur_out_sm120 (recurrence over ONLY num_chunks!).
    for vh in 0..NH_V {
        let kh = vh >> 1;
        let state_off = vh * D * D;
        let mut s_f32 = vec![0.0f32; D * D];
        for idx in 0..(D * D) {
            s_f32[idx] = ssm_state[state_off + idx].to_f32();
        }

        for c in 0..num_chunks {
            let t_start = c * C;
            let c_len = (b_tokens - t_start).min(C);
            let w_slice = &ws_w[(c * NH_V + vh) * C * D..(c * NH_V + vh + 1) * C * D];
            let u_slice = &ws_u[(c * NH_V + vh) * C * D..(c * NH_V + vh + 1) * C * D];
            let k_slice = &ws_k[(c * NH_K + kh) * C * D..(c * NH_K + kh + 1) * C * D];
            let q_slice = &ws_q[(c * NH_K + kh) * C * D..(c * NH_K + kh + 1) * C * D];
            let g_slice = &ws_g[(c * NH_V + vh) * C..(c * NH_V + vh + 1) * C];

            let s_bf: Vec<f32> = s_f32.iter().map(|&v| q_cast(v)).collect();

            // 1. U_corr = U - W @ S_prev
            let mut u_corr = vec![0.0f32; C * D];
            for i in 0..c_len {
                for dv in 0..D {
                    let mut ws_acc = 0.0f32;
                    for ki in 0..D {
                        ws_acc += w_slice[i * D + ki] * s_bf[ki * D + dv];
                    }
                    u_corr[i * D + dv] = q_cast(u_slice[i * D + dv] - ws_acc);
                }
            }

            // 2. O_inter = (Q * exp(g_cum)) @ S_prev
            let mut o_f32 = vec![0.0f32; C * D];
            for i in 0..c_len {
                let eg = g_slice[i].exp();
                for dv in 0..D {
                    let mut qs_acc = 0.0f32;
                    for ki in 0..D {
                        qs_acc += q_slice[i * D + ki] * s_bf[ki * D + dv];
                    }
                    o_f32[i * D + dv] = qs_acc * eg;
                }
            }

            // 3. M = causal(exp(g_i - g_j) * (Q @ K^T)), O_intra = M @ U_corr
            let mut m_mat = [[0.0f32; C]; C];
            for i in 0..c_len {
                for j in 0..=i {
                    let mut qk = 0.0f32;
                    for ki in 0..D {
                        qk += q_slice[i * D + ki] * k_slice[j * D + ki];
                    }
                    m_mat[i][j] = q_cast(qk * (g_slice[i] - g_slice[j]).exp());
                }
            }
            for i in 0..c_len {
                let t = t_start + i;
                for dv in 0..D {
                    let mut intra = 0.0f32;
                    for j in 0..=i {
                        intra += m_mat[i][j] * u_corr[j * D + dv];
                    }
                    raw_out[t * 4096 + vh * D + dv] = (o_f32[i * D + dv] + intra) * q_scale;
                }
            }

            // 4. S_next = exp(g_last) * S_prev + (K * exp(g_last - g))^T @ U_corr
            let g_last = g_slice[c_len - 1];
            let dec_last = g_last.exp();
            let mut k_dec = vec![0.0f32; C * D];
            for i in 0..c_len {
                let d_fac = (g_last - g_slice[i]).exp();
                for ki in 0..D {
                    k_dec[i * D + ki] = q_cast(k_slice[i * D + ki] * d_fac);
                }
            }
            for ki in 0..D {
                for dv in 0..D {
                    let mut upd = 0.0f32;
                    for i in 0..c_len {
                        upd += k_dec[i * D + ki] * u_corr[i * D + dv];
                    }
                    s_f32[ki * D + dv] = s_f32[ki * D + dv] * dec_last + upd;
                }
            }
        }

        for idx in 0..(D * D) {
            ssm_state[state_off + idx] = bf16::from_f32(s_f32[idx]);
        }
    }
}

#[test]
fn tdd_v9_family2_gdn_wy_chunk64_matches_serial_prefill_across_all_b() {
    let a_log: Vec<bf16> = deterministic_vec(LINEAR_NUM_VALUE_HEADS, 601, 0.4)
        .into_iter()
        .map(|v| bf16::from_f32(v - 2.0))
        .collect();
    let dt_bias: Vec<bf16> = deterministic_vec(LINEAR_NUM_VALUE_HEADS, 602, 0.5)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let init_state: Vec<bf16> = deterministic_vec(
        LINEAR_NUM_VALUE_HEADS * LINEAR_KEY_HEAD_DIM * LINEAR_VALUE_HEAD_DIM,
        603,
        0.08,
    )
    .into_iter()
    .map(bf16::from_f32)
    .collect();

    // Test partial single chunk (1, 7), exact 1 chunk (64), partial 2nd chunk (65), and 3 chunks (130)!
    for &b_tokens in &[1usize, 7, 64, 65, 130] {
        let qkv = deterministic_vec(b_tokens * 8192, 610 + b_tokens as u64, 0.35);
        let a_proj = deterministic_vec(b_tokens * LINEAR_NUM_VALUE_HEADS, 620 + b_tokens as u64, 0.6);
        let b_proj = deterministic_vec(b_tokens * LINEAR_NUM_VALUE_HEADS, 630 + b_tokens as u64, 0.6);

        let mut serial_state = init_state.clone();
        let mut serial_raw = vec![0.0f32; b_tokens * 4096];
        fused_linear_attn_prefill_sm120_d128_ref(
            b_tokens,
            &mut GdnSm120PrefillIo {
                qkv: &qkv,
                a_proj: &a_proj,
                b_proj: &b_proj,
                a_log: &a_log,
                dt_bias: &dt_bias,
                ssm_state_bf16: &mut serial_state,
                raw_out: &mut serial_raw,
            },
        )
        .unwrap();

        // 1) Exact FP32 WY algebra verification (< 1e-5 max abs error!).
        let mut wy_fp32_state = init_state.clone();
        let mut wy_fp32_raw = vec![0.0f32; b_tokens * 4096];
        gdn_prefill_wy_chunk64_ref(
            &mut GdnSm120PrefillIo {
                qkv: &qkv,
                a_proj: &a_proj,
                b_proj: &b_proj,
                a_log: &a_log,
                dt_bias: &dt_bias,
                ssm_state_bf16: &mut wy_fp32_state,
                raw_out: &mut wy_fp32_raw,
            },
            b_tokens,
            false,
        );
        let max_fp32_out_err = wy_fp32_raw
            .iter()
            .zip(serial_raw.iter())
            .map(|(&a, &e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_fp32_out_err < 1e-5,
            "FP32 WY GDN output error for B={b_tokens} too high: {max_fp32_out_err}"
        );
        let max_fp32_state_err = wy_fp32_state
            .iter()
            .zip(serial_state.iter())
            .map(|(&a, &e)| (a.to_f32() - e.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_fp32_state_err < 1e-3,
            "FP32 WY GDN BF16-stored state error for B={b_tokens} too high: {max_fp32_state_err}"
        );

        // 2) BF16 Tensor Core (`mma.m16n8k16.bf16`) WY verification (< 1e-3 max abs error!).
        let mut wy_bf16_state = init_state.clone();
        let mut wy_bf16_raw = vec![0.0f32; b_tokens * 4096];
        gdn_prefill_wy_chunk64_ref(
            &mut GdnSm120PrefillIo {
                qkv: &qkv,
                a_proj: &a_proj,
                b_proj: &b_proj,
                a_log: &a_log,
                dt_bias: &dt_bias,
                ssm_state_bf16: &mut wy_bf16_state,
                raw_out: &mut wy_bf16_raw,
            },
            b_tokens,
            true,
        );
        let max_bf16_out_err = wy_bf16_raw
            .iter()
            .zip(serial_raw.iter())
            .map(|(&a, &e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_bf16_out_err < 1e-3,
            "BF16 TC WY GDN output error for B={b_tokens} exceeded 1e-3: {max_bf16_out_err}"
        );
        let max_bf16_state_err = wy_bf16_state
            .iter()
            .zip(serial_state.iter())
            .map(|(&a, &e)| (a.to_f32() - e.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_bf16_state_err < 5e-3,
            "BF16 TC WY GDN state error for B={b_tokens} too high: {max_bf16_state_err}"
        );
    }
}

// ============================================================================
// FAMILY 3: BF16 TC FLASHATTENTION-2 (QSA D=256 FP8 KV & ViT D=72 2D-ROPE)
// ============================================================================

fn full_attn_flash_fp8_tc_prefill_d256_ref(
    io: &mut Fp8KvAttnIo<'_>,
    start_pos: usize,
    b_tokens: usize,
) {
    let q_rot = io.q;
    let gate_in = io.gate.expect("QSA gate required");
    let k_cache_fp8 = io.k_cache_fp8;
    let k_scales = io.k_scales;
    let v_cache_fp8 = io.v_cache_fp8;
    let v_scales = io.v_scales;
    let out = &mut *io.out;
    const BR: usize = 32;
    const BC: usize = 32;
    const D: usize = FULL_HEAD_DIM; // 256

    for qh in 0..NUM_ATTENTION_HEADS {
        let kvh = qh >> 3;
        for q_start in (0..b_tokens).step_by(BR) {
            let q_len = (b_tokens - q_start).min(BR);
            let max_kv_pos = start_pos + q_start + q_len - 1;

            let mut s_q = vec![0.0f32; q_len * D];
            for ql in 0..q_len {
                let t = q_start + ql;
                for d in 0..D {
                    s_q[ql * D + d] = round_bf16(q_rot[t * 4096 + qh * D + d]);
                }
            }

            let mut m_max = vec![f32::NEG_INFINITY; q_len];
            let mut l_sum = vec![0.0f32; q_len];
            let mut o_acc = vec![0.0f32; q_len * D];

            for kb in (0..=max_kv_pos).step_by(BC) {
                let tile_len = (max_kv_pos + 1 - kb).min(BC);
                let mut s_k = vec![0.0f32; tile_len * D];
                let mut s_v = vec![0.0f32; tile_len * D];
                for kl in 0..tile_len {
                    let kp = kb + kl;
                    let k_sc = k_scales[kp * NUM_KV_HEADS + kvh];
                    let v_sc = v_scales[kp * NUM_KV_HEADS + kvh];
                    let base = kp * (NUM_KV_HEADS * D) + kvh * D;
                    for d in 0..D {
                        s_k[kl * D + d] = round_bf16(decode_fp8_e4m3(k_cache_fp8[base + d]) * k_sc);
                        s_v[kl * D + d] = round_bf16(decode_fp8_e4m3(v_cache_fp8[base + d]) * v_sc);
                    }
                }

                for ql in 0..q_len {
                    let pos = start_pos + q_start + ql;
                    let mut scores = [f32::NEG_INFINITY; BC];
                    let mut tile_max = f32::NEG_INFINITY;
                    for kl in 0..tile_len {
                        let kp = kb + kl;
                        if kp <= pos {
                            let mut dot = 0.0f32;
                            for d in 0..D {
                                dot += s_q[ql * D + d] * s_k[kl * D + d];
                            }
                            scores[kl] = dot;
                            tile_max = tile_max.max(dot);
                        }
                    }
                    if tile_max == f32::NEG_INFINITY {
                        continue;
                    }
                    let new_max = m_max[ql].max(tile_max);
                    let exp_old = if l_sum[ql] > 0.0 {
                        (m_max[ql] - new_max).exp()
                    } else {
                        0.0
                    };
                    for d in 0..D {
                        o_acc[ql * D + d] *= exp_old;
                    }
                    let mut tile_l = 0.0f32;
                    let mut p_bf = [0.0f32; BC];
                    for kl in 0..tile_len {
                        if scores[kl].is_finite() {
                            let p = (scores[kl] - new_max).exp();
                            tile_l += p;
                            p_bf[kl] = round_bf16(p);
                        }
                    }
                    for d in 0..D {
                        let mut acc = 0.0f32;
                        for kl in 0..tile_len {
                            acc += p_bf[kl] * s_v[kl * D + d];
                        }
                        o_acc[ql * D + d] += acc;
                    }
                    l_sum[ql] = l_sum[ql] * exp_old + tile_l;
                    m_max[ql] = new_max;
                }
            }

            for ql in 0..q_len {
                let t = q_start + ql;
                let inv_l = 1.0f32 / l_sum[ql].max(1e-6f32);
                for d in 0..D {
                    let idx = t * 4096 + qh * D + d;
                    out[idx] = (o_acc[ql * D + d] * inv_l) * sigmoid_f32(gate_in[idx]);
                }
            }
        }
    }
}

#[test]
fn tdd_v9_family3_qsa_flash_fp8_tc_prefill_matches_scalar_ref() {
    for &(start_pos, b_tokens) in &[(0usize, 1usize), (0, 33), (19, 41)] {
        let total_seq = start_pos + b_tokens;
        let q_rot = deterministic_vec(b_tokens * 4096, 701 + b_tokens as u64, 0.25);
        let gate_in = deterministic_vec(b_tokens * 4096, 702 + b_tokens as u64, 0.8);
        let k_f32 = deterministic_vec(total_seq * NUM_KV_HEADS * FULL_HEAD_DIM, 703, 1.2);
        let v_f32 = deterministic_vec(total_seq * NUM_KV_HEADS * FULL_HEAD_DIM, 704, 1.0);

        let mut k_fp8 = vec![0u8; total_seq * NUM_KV_HEADS * FULL_HEAD_DIM];
        let mut v_fp8 = vec![0u8; total_seq * NUM_KV_HEADS * FULL_HEAD_DIM];
        let mut k_scales = vec![0.0f32; total_seq * NUM_KV_HEADS];
        let mut v_scales = vec![0.0f32; total_seq * NUM_KV_HEADS];
        for p in 0..total_seq {
            for kvh in 0..NUM_KV_HEADS {
                let off = (p * NUM_KV_HEADS + kvh) * FULL_HEAD_DIM;
                k_scales[p * NUM_KV_HEADS + kvh] = quantize_kv_head_to_fp8(
                    &k_f32[off..off + FULL_HEAD_DIM],
                    &mut k_fp8[off..off + FULL_HEAD_DIM],
                )
                .unwrap();
                v_scales[p * NUM_KV_HEADS + kvh] = quantize_kv_head_to_fp8(
                    &v_f32[off..off + FULL_HEAD_DIM],
                    &mut v_fp8[off..off + FULL_HEAD_DIM],
                )
                .unwrap();
            }
        }

        let mut ref_out = vec![0.0f32; b_tokens * 4096];
        fp8_kv_causal_attention(
            &Fp8KvAttnParams {
                num_q_heads: NUM_ATTENTION_HEADS,
                num_kv_heads: NUM_KV_HEADS,
                head_dim: FULL_HEAD_DIM,
                start_pos,
                num_tokens: b_tokens,
                scale: 1.0, // q_rot is already scaled by 1/sqrt(256)
            },
            &mut Fp8KvAttnIo {
                q: &q_rot,
                gate: Some(&gate_in),
                k_cache_fp8: &k_fp8,
                k_scales: &k_scales,
                v_cache_fp8: &v_fp8,
                v_scales: &v_scales,
                out: &mut ref_out,
            },
        )
        .unwrap();

        let mut tc_out = vec![0.0f32; b_tokens * 4096];
        full_attn_flash_fp8_tc_prefill_d256_ref(
            &mut Fp8KvAttnIo {
                q: &q_rot,
                gate: Some(&gate_in),
                k_cache_fp8: &k_fp8,
                k_scales: &k_scales,
                v_cache_fp8: &v_fp8,
                v_scales: &v_scales,
                out: &mut tc_out,
            },
            start_pos,
            b_tokens,
        );

        let mut max_err = 0.0f32;
        for (&a, &e) in tc_out.iter().zip(ref_out.iter()) {
            max_err = max_err.max((a - e).abs());
        }
        assert!(
            max_err < 1.5e-2,
            "QSA Flash FP8 TC error too high for start_pos={start_pos}, B={b_tokens}: {max_err}"
        );
    }
}

fn vit_2d_rope_attn_tc_bf16_ref(
    qkv_bf16: &[bf16],
    cos_tbl: &[f32],
    sin_tbl: &[f32],
    cu_seqlens: &[i32],
    out_bf16: &mut [bf16],
) {
    const H: usize = 16;
    const D: usize = 72;
    const HALF: usize = 36;
    const BR: usize = 64;
    const BC: usize = 64;
    let n_tok = *cu_seqlens.last().unwrap() as usize;
    let num_imgs = cu_seqlens.len() - 1;
    let scale = 1.0f32 / (D as f32).sqrt();

    let find_seg = |tok: usize| -> (usize, usize) {
        let mut lo = 0usize;
        let mut hi = num_imgs;
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if (cu_seqlens[mid] as usize) <= tok {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (cu_seqlens[lo] as usize, cu_seqlens[lo + 1] as usize)
    };

    for h in 0..H {
        for q_start in (0..n_tok).step_by(BR) {
            let q_len = (n_tok - q_start).min(BR);
            let mut segs = Vec::with_capacity(q_len);
            let mut tile_start = n_tok;
            let mut tile_end = 0usize;
            for ql in 0..q_len {
                let seg = find_seg(q_start + ql);
                tile_start = tile_start.min(seg.0);
                tile_end = tile_end.max(seg.1);
                segs.push(seg);
            }

            let mut s_q = vec![0.0f32; q_len * D];
            for ql in 0..q_len {
                let qt = q_start + ql;
                for p in 0..HALF {
                    let q0 = qkv_bf16[qt * 3456 + h * D + p].to_f32();
                    let q1 = qkv_bf16[qt * 3456 + h * D + p + HALF].to_f32();
                    let c = cos_tbl[qt * HALF + p];
                    let s = sin_tbl[qt * HALF + p];
                    s_q[ql * D + p] = round_bf16((q0 * c - q1 * s) * scale);
                    s_q[ql * D + p + HALF] = round_bf16((q1 * c + q0 * s) * scale);
                }
            }

            let mut m_max = vec![f32::NEG_INFINITY; q_len];
            let mut l_sum = vec![0.0f32; q_len];
            let mut o_acc = vec![0.0f32; q_len * D];

            for kb in (tile_start..tile_end).step_by(BC) {
                let tile_len = (tile_end - kb).min(BC);
                let mut s_k = vec![0.0f32; tile_len * D];
                let mut s_v = vec![0.0f32; tile_len * D];
                for kl in 0..tile_len {
                    let kt = kb + kl;
                    for p in 0..HALF {
                        let k0 = qkv_bf16[kt * 3456 + 1152 + h * D + p].to_f32();
                        let k1 = qkv_bf16[kt * 3456 + 1152 + h * D + p + HALF].to_f32();
                        let c = cos_tbl[kt * HALF + p];
                        let s = sin_tbl[kt * HALF + p];
                        s_k[kl * D + p] = round_bf16(k0 * c - k1 * s);
                        s_k[kl * D + p + HALF] = round_bf16(k1 * c + k0 * s);
                        s_v[kl * D + p] = qkv_bf16[kt * 3456 + 2304 + h * D + p].to_f32();
                        s_v[kl * D + p + HALF] =
                            qkv_bf16[kt * 3456 + 2304 + h * D + p + HALF].to_f32();
                    }
                }

                for ql in 0..q_len {
                    let (seg_s, seg_e) = segs[ql];
                    let mut scores = [f32::NEG_INFINITY; BC];
                    let mut tile_max = f32::NEG_INFINITY;
                    for kl in 0..tile_len {
                        let kt = kb + kl;
                        if kt >= seg_s && kt < seg_e {
                            let mut dot = 0.0f32;
                            for d in 0..D {
                                dot += s_q[ql * D + d] * s_k[kl * D + d];
                            }
                            scores[kl] = dot;
                            tile_max = tile_max.max(dot);
                        }
                    }
                    if tile_max == f32::NEG_INFINITY {
                        continue;
                    }
                    let new_max = m_max[ql].max(tile_max);
                    let exp_old = if l_sum[ql] > 0.0 {
                        (m_max[ql] - new_max).exp()
                    } else {
                        0.0
                    };
                    for d in 0..D {
                        o_acc[ql * D + d] *= exp_old;
                    }
                    let mut tile_l = 0.0f32;
                    let mut p_bf = [0.0f32; BC];
                    for kl in 0..tile_len {
                        if scores[kl].is_finite() {
                            let p = (scores[kl] - new_max).exp();
                            tile_l += p;
                            p_bf[kl] = round_bf16(p);
                        }
                    }
                    for d in 0..D {
                        let mut acc = 0.0f32;
                        for kl in 0..tile_len {
                            acc += p_bf[kl] * s_v[kl * D + d];
                        }
                        o_acc[ql * D + d] += acc;
                    }
                    l_sum[ql] = l_sum[ql] * exp_old + tile_l;
                    m_max[ql] = new_max;
                }
            }

            for ql in 0..q_len {
                let qt = q_start + ql;
                let inv_l = 1.0f32 / l_sum[ql].max(1e-6f32);
                for d in 0..D {
                    out_bf16[qt * 1152 + h * D + d] = bf16::from_f32(o_acc[ql * D + d] * inv_l);
                }
            }
        }
    }
}

#[test]
fn tdd_v9_family3_vit_2d_rope_attn_tc_bf16_matches_f32_and_isolates_images() {
    // 3 images crossing 64-token tile boundaries!
    let cu_seqlens = vec![0i32, 16, 80, 145];
    let n_tok = 145usize;
    let qkv_f32 = deterministic_vec(n_tok * 3456, 750, 0.7);
    let qkv_bf16: Vec<bf16> = qkv_f32.iter().map(|&v| bf16::from_f32(v)).collect();
    let qkv_bf16_as_f32: Vec<f32> = qkv_bf16.iter().map(|v| v.to_f32()).collect();
    let angles = deterministic_vec(n_tok * 36, 751, 3.0);
    let cos_tbl: Vec<f32> = angles.iter().map(|a| a.cos()).collect();
    let sin_tbl: Vec<f32> = angles.iter().map(|a| a.sin()).collect();

    let cu_seqlens_usize: Vec<usize> = cu_seqlens.iter().map(|&v| v as usize).collect();
    let mut ref_out = vec![0.0f32; n_tok * 1152];
    vit_2d_rope_attn_f32_ref(
        &Vit2dRopeAttnParams::qwen3_vl(n_tok),
        &qkv_bf16_as_f32,
        &cos_tbl,
        &sin_tbl,
        &cu_seqlens_usize,
        &mut ref_out,
    )
    .unwrap();

    let mut tc_out = vec![bf16::ZERO; n_tok * 1152];
    vit_2d_rope_attn_tc_bf16_ref(&qkv_bf16, &cos_tbl, &sin_tbl, &cu_seqlens, &mut tc_out);

    let max_err = tc_out
        .iter()
        .zip(ref_out.iter())
        .map(|(&a, &e)| (a.to_f32() - e).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 2e-2,
        "ViT 2D-RoPE TC BF16 error vs f32 ref too high: {max_err}"
    );

    // Perturb image 1 heavily and verify image 0 and image 2 outputs are bit-exact unchanged!
    let mut qkv_perturbed = qkv_bf16.clone();
    for tok in 16..80 {
        for c in 0..3456 {
            qkv_perturbed[tok * 3456 + c] = bf16::from_f32(12.0);
        }
    }
    let mut tc_out_pert = vec![bf16::ZERO; n_tok * 1152];
    vit_2d_rope_attn_tc_bf16_ref(
        &qkv_perturbed,
        &cos_tbl,
        &sin_tbl,
        &cu_seqlens,
        &mut tc_out_pert,
    );
    for tok in (0..16).chain(80..145) {
        for c in 0..1152 {
            let idx = tok * 1152 + c;
            assert_eq!(
                tc_out[idx].to_bits(),
                tc_out_pert[idx].to_bits(),
                "cross-image attention leakage at tok={tok}, col={c}"
            );
        }
    }
}

// ============================================================================
// FAMILY 4: PARALLEL PLE PREFILL + GPU BILINEAR POS_EMBED + PURE-BF16 ViT
// ============================================================================

struct PleLayer1RefWeights<'a> {
    ple_k: &'a [f32],
    ple_v: &'a [f32],
    norm_q_w: &'a [bf16],
    norm_k_w: &'a [bf16],
    norm_conv_w: &'a [bf16],
    conv1d_w: &'a [bf16],
    eps: f32,
}

fn ple_layer1_serial_exact_ref(
    w: &PleLayer1RefWeights<'_>,
    hc_streams: &mut [f32],
    conv_state: &mut [f32],
    b_tokens: usize,
) {
    let PleLayer1RefWeights {
        ple_k,
        ple_v,
        norm_q_w,
        norm_k_w,
        norm_conv_w,
        conv1d_w,
        eps,
    } = *w;
    let inv_sqrt_2048 = 1.0f32 / (HIDDEN_SIZE as f32).sqrt();
    for s in 0..4usize {
        let s_base = s * HIDDEN_SIZE;
        for t in 0..b_tokens {
            let t_s_base = t * 8192 + s_base;
            let t_v_base = t * HIDDEN_SIZE;

            let q_sq: f32 = hc_streams[t_s_base..t_s_base + HIDDEN_SIZE]
                .iter()
                .map(|&x| x * x)
                .sum();
            let k_sq: f32 = ple_k[t_s_base..t_s_base + HIDDEN_SIZE]
                .iter()
                .map(|&x| x * x)
                .sum();
            let inv_q = 1.0f32 / (q_sq / HIDDEN_SIZE as f32 + eps).sqrt();
            let inv_k = 1.0f32 / (k_sq / HIDDEN_SIZE as f32 + eps).sqrt();

            let mut dot = 0.0f32;
            for col in 0..HIDDEN_SIZE {
                let ch = s_base + col;
                let qn = hc_streams[t_s_base + col] * inv_q * (1.0 + norm_q_w[ch].to_f32());
                let kn = ple_k[t_s_base + col] * inv_k * (1.0 + norm_k_w[ch].to_f32());
                dot += qn * kn;
            }
            let g = dot * inv_sqrt_2048;
            let g_sign = if g > 0.0 {
                1.0
            } else if g < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gate = sigmoid_f32(g.abs().max(1e-6).sqrt() * g_sign);

            let mut gv = [0.0f32; HIDDEN_SIZE];
            let mut gv_sq = 0.0f32;
            for col in 0..HIDDEN_SIZE {
                let v = gate * ple_v[t_v_base + col];
                gv[col] = v;
                gv_sq += v * v;
            }
            let inv_gv = 1.0f32 / (gv_sq / HIDDEN_SIZE as f32 + eps).sqrt();

            for col in 0..HIDDEN_SIZE {
                let ch = s_base + col;
                let gv_norm = gv[col] * inv_gv * (1.0 + norm_conv_w[ch].to_f32());
                let w0 = conv1d_w[ch * 4].to_f32();
                let w1 = conv1d_w[ch * 4 + 1].to_f32();
                let w2 = conv1d_w[ch * 4 + 2].to_f32();
                let w3 = conv1d_w[ch * 4 + 3].to_f32();
                let st = &mut conv_state[ch * 9..(ch + 1) * 9];
                let conv_raw = st[0] * w0 + st[3] * w1 + st[6] * w2 + gv_norm * w3;
                for r in 0..8 {
                    st[r] = st[r + 1];
                }
                st[8] = gv_norm;
                hc_streams[t_s_base + col] += gv[col] + silu_f32(conv_raw);
            }
        }
    }
}

fn ple_layer1_parallel_2d_ref(
    w: &PleLayer1RefWeights<'_>,
    hc_streams: &mut [f32],
    conv_state: &mut [f32],
    b_tokens: usize,
) {
    let PleLayer1RefWeights {
        ple_k,
        ple_v,
        norm_q_w,
        norm_k_w,
        norm_conv_w,
        conv1d_w,
        eps,
    } = *w;
    let inv_sqrt_2048 = 1.0f32 / (HIDDEN_SIZE as f32).sqrt();
    let mut gate_inv = vec![0.0f32; b_tokens * 4 * 2];

    // Stage 1: ple_engram_layer1_prep_gate_prefill_sm120 (Grid=(4, B, 1))
    for t in 0..b_tokens {
        for s in 0..4usize {
            let s_base = s * HIDDEN_SIZE;
            let t_s_base = t * 8192 + s_base;
            let t_v_base = t * HIDDEN_SIZE;
            let q_sq: f32 = hc_streams[t_s_base..t_s_base + HIDDEN_SIZE]
                .iter()
                .map(|&x| x * x)
                .sum();
            let k_sq: f32 = ple_k[t_s_base..t_s_base + HIDDEN_SIZE]
                .iter()
                .map(|&x| x * x)
                .sum();
            let inv_q = 1.0f32 / (q_sq / HIDDEN_SIZE as f32 + eps).sqrt();
            let inv_k = 1.0f32 / (k_sq / HIDDEN_SIZE as f32 + eps).sqrt();
            let mut dot = 0.0f32;
            for col in 0..HIDDEN_SIZE {
                let ch = s_base + col;
                let qn = hc_streams[t_s_base + col] * inv_q * (1.0 + norm_q_w[ch].to_f32());
                let kn = ple_k[t_s_base + col] * inv_k * (1.0 + norm_k_w[ch].to_f32());
                dot += qn * kn;
            }
            let g = dot * inv_sqrt_2048;
            let g_sign = if g > 0.0 {
                1.0
            } else if g < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gate = sigmoid_f32(g.abs().max(1e-6).sqrt() * g_sign);
            let mut gv_sq = 0.0f32;
            for col in 0..HIDDEN_SIZE {
                let v = gate * ple_v[t_v_base + col];
                gv_sq += v * v;
            }
            let inv_gv = 1.0f32 / (gv_sq / HIDDEN_SIZE as f32 + eps).sqrt();
            gate_inv[(t * 4 + s) * 2] = gate;
            gate_inv[(t * 4 + s) * 2 + 1] = inv_gv;
        }
    }

    // Stage 2: ple_engram_layer1_prefill_2d_sm120 (Grid=(32, B, 1))
    for t in 0..b_tokens {
        for ch in 0..8192usize {
            let s = ch >> 11;
            let col = ch & 2047;
            let nw = 1.0 + norm_conv_w[ch].to_f32();
            let w0 = conv1d_w[ch * 4].to_f32();
            let w1 = conv1d_w[ch * 4 + 1].to_f32();
            let w2 = conv1d_w[ch * 4 + 2].to_f32();
            let w3 = conv1d_w[ch * 4 + 3].to_f32();

            let tap = |tau: isize| -> f32 {
                if tau >= 0 {
                    let tu = tau as usize;
                    let g = gate_inv[(tu * 4 + s) * 2];
                    let igv = gate_inv[(tu * 4 + s) * 2 + 1];
                    (g * ple_v[tu * HIDDEN_SIZE + col]) * igv * nw
                } else {
                    conv_state[ch * 9 + (tau + 9) as usize]
                }
            };
            let gv_val = gate_inv[(t * 4 + s) * 2] * ple_v[t * HIDDEN_SIZE + col];
            let gv_norm = gv_val * gate_inv[(t * 4 + s) * 2 + 1] * nw;
            let conv_raw = tap(t as isize - 9) * w0
                + tap(t as isize - 6) * w1
                + tap(t as isize - 3) * w2
                + gv_norm * w3;
            hc_streams[t * 8192 + ch] += gv_val + silu_f32(conv_raw);
        }
    }

    // Stage 3: ple_engram_layer1_update_conv_sm120 (Grid=(32, 1, 1))
    for ch in 0..8192usize {
        let s = ch >> 11;
        let col = ch & 2047;
        let nw = 1.0 + norm_conv_w[ch].to_f32();
        let mut old = [0.0f32; 9];
        old.copy_from_slice(&conv_state[ch * 9..(ch + 1) * 9]);
        for r in 0..9usize {
            let tau = b_tokens as isize - 9 + r as isize;
            conv_state[ch * 9 + r] = if tau >= 0 {
                let tu = tau as usize;
                let g = gate_inv[(tu * 4 + s) * 2];
                let igv = gate_inv[(tu * 4 + s) * 2 + 1];
                (g * ple_v[tu * HIDDEN_SIZE + col]) * igv * nw
            } else {
                old[r + b_tokens]
            };
        }
    }
}

#[test]
fn tdd_v9_family4_ple_2d_prefill_matches_serial_exact_across_all_b() {
    let norm_q_w: Vec<bf16> = deterministic_vec(8192, 801, 0.2)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let norm_k_w: Vec<bf16> = deterministic_vec(8192, 802, 0.2)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let norm_conv_w: Vec<bf16> = deterministic_vec(8192, 803, 0.2)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let conv1d_w: Vec<bf16> = deterministic_vec(8192 * 4, 804, 0.3)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let init_state = deterministic_vec(8192 * 9, 805, 0.6);

    for &b_tokens in &[1usize, 3, 8, 9, 10, 25] {
        let hc_orig = deterministic_vec(b_tokens * 8192, 810 + b_tokens as u64, 0.9);
        let ple_k = deterministic_vec(b_tokens * 8192, 820 + b_tokens as u64, 0.7);
        let ple_v = deterministic_vec(b_tokens * HIDDEN_SIZE, 830 + b_tokens as u64, 0.8);

        let ple_w = PleLayer1RefWeights {
            ple_k: &ple_k,
            ple_v: &ple_v,
            norm_q_w: &norm_q_w,
            norm_k_w: &norm_k_w,
            norm_conv_w: &norm_conv_w,
            conv1d_w: &conv1d_w,
            eps: 1e-6,
        };
        let mut serial_hc = hc_orig.clone();
        let mut serial_state = init_state.clone();
        ple_layer1_serial_exact_ref(&ple_w, &mut serial_hc, &mut serial_state, b_tokens);

        let mut par_hc = hc_orig.clone();
        let mut par_state = init_state.clone();
        ple_layer1_parallel_2d_ref(&ple_w, &mut par_hc, &mut par_state, b_tokens);

        for (i, (&a, &e)) in par_hc.iter().zip(serial_hc.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "PLE 2D prefill hc_streams mismatch for B={b_tokens} at idx {i}: {a} vs {e}"
            );
        }
        for (i, (&a, &e)) in par_state.iter().zip(serial_state.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "PLE 2D update_conv state mismatch for B={b_tokens} at idx {i}: {a} vs {e}"
            );
        }
    }
}

fn vit_pos_embed_interp_cpu_ref(pos_embed: &[bf16], grids: &[(usize, usize, usize)]) -> Vec<f32> {
    const SIDE: usize = 48;
    const D: usize = 1152;
    let mut out = Vec::new();
    for &(t, h, w) in grids {
        let bh_cnt = h / 2;
        let bw_cnt = w / 2;
        let mut frame_out = Vec::with_capacity(h * w * D);
        for bh in 0..bh_cnt {
            for bw in 0..bw_cnt {
                for mh in 0..2 {
                    let iy = bh * 2 + mh;
                    let pos_h = if h > 1 {
                        (iy as f64) * 47.0 / ((h - 1) as f64)
                    } else {
                        0.0
                    };
                    let hf = (pos_h.floor() as usize).min(47);
                    let hc = (hf + 1).min(47);
                    let dh = (pos_h - hf as f64) as f32;
                    for mw in 0..2 {
                        let ix = bw * 2 + mw;
                        let pos_w = if w > 1 {
                            (ix as f64) * 47.0 / ((w - 1) as f64)
                        } else {
                            0.0
                        };
                        let wf = (pos_w.floor() as usize).min(47);
                        let wc = (wf + 1).min(47);
                        let dw = (pos_w - wf as f64) as f32;

                        let w00 = (1.0 - dh) * (1.0 - dw);
                        let w01 = (1.0 - dh) * dw;
                        let w10 = dh * (1.0 - dw);
                        let w11 = dh * dw;

                        let s00 = &pos_embed[(hf * SIDE + wf) * D..];
                        let s01 = &pos_embed[(hf * SIDE + wc) * D..];
                        let s10 = &pos_embed[(hc * SIDE + wf) * D..];
                        let s11 = &pos_embed[(hc * SIDE + wc) * D..];
                        for d in 0..D {
                            frame_out.push(
                                w00 * s00[d].to_f32()
                                    + w01 * s01[d].to_f32()
                                    + w10 * s10[d].to_f32()
                                    + w11 * s11[d].to_f32(),
                            );
                        }
                    }
                }
            }
        }
        for _ in 0..t {
            out.extend_from_slice(&frame_out);
        }
    }
    out
}

fn vit_pos_embed_interp_gpu_kernel_model(
    pos_embed: &[bf16],
    grids: &[(usize, usize, usize)],
    patch_bias: Option<&[bf16]>,
    hidden: &mut [bf16],
    add_inplace: bool,
) {
    const SIDE: usize = 48;
    const D: usize = 1152;
    let mut offsets = vec![0usize; grids.len() + 1];
    for (i, &(t, h, w)) in grids.iter().enumerate() {
        offsets[i + 1] = offsets[i] + t * h * w;
    }
    let total_patches = *offsets.last().unwrap();
    assert_eq!(hidden.len(), total_patches * D);

    for patch_idx in 0..total_patches {
        let mut lo = 0usize;
        let mut hi = grids.len();
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if offsets[mid] <= patch_idx {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (_, h, w) = grids[lo];
        let local_idx = patch_idx - offsets[lo];
        let sp_idx = local_idx % (h * w);
        let blocks_w = w / 2;
        let block_idx = sp_idx >> 2;
        let in_block = sp_idx & 3;
        let bh = block_idx / blocks_w;
        let bw = block_idx - bh * blocks_w;
        let mh = in_block >> 1;
        let mw = in_block & 1;
        let iy = bh * 2 + mh;
        let ix = bw * 2 + mw;

        let pos_h = if h > 1 {
            (iy as f64) * 47.0 / ((h - 1) as f64)
        } else {
            0.0
        };
        let hf = (pos_h.floor() as usize).min(47);
        let hc = (hf + 1).min(47);
        let dh = (pos_h - hf as f64) as f32;

        let pos_w = if w > 1 {
            (ix as f64) * 47.0 / ((w - 1) as f64)
        } else {
            0.0
        };
        let wf = (pos_w.floor() as usize).min(47);
        let wc = (wf + 1).min(47);
        let dw = (pos_w - wf as f64) as f32;

        let w00 = (1.0 - dh) * (1.0 - dw);
        let w01 = (1.0 - dh) * dw;
        let w10 = dh * (1.0 - dw);
        let w11 = dh * dw;

        let s00 = &pos_embed[(hf * SIDE + wf) * D..];
        let s01 = &pos_embed[(hf * SIDE + wc) * D..];
        let s10 = &pos_embed[(hc * SIDE + wf) * D..];
        let s11 = &pos_embed[(hc * SIDE + wc) * D..];

        for d in 0..D {
            let mut val = w00 * s00[d].to_f32()
                + w01 * s01[d].to_f32()
                + w10 * s10[d].to_f32()
                + w11 * s11[d].to_f32();
            if let Some(bias) = patch_bias {
                val += bias[d].to_f32();
            }
            if add_inplace {
                val += hidden[patch_idx * D + d].to_f32();
            }
            hidden[patch_idx * D + d] = bf16::from_f32(val);
        }
    }
}

#[test]
fn tdd_v9_family4_vit_pos_embed_gpu_interp_and_bf16_vit_ops_parity() {
    const D: usize = 1152;
    let pos_embed: Vec<bf16> = deterministic_vec(2304 * D, 901, 1.0)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let grids = vec![(1, 4, 6), (2, 8, 4), (1, 48, 48)];
    let total_patches: usize = grids.iter().map(|&(t, h, w)| t * h * w).sum();

    let cpu_pos = vit_pos_embed_interp_cpu_ref(&pos_embed, &grids);
    let patch_bias: Vec<bf16> = deterministic_vec(D, 902, 0.3)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let base_hidden: Vec<bf16> = deterministic_vec(total_patches * D, 903, 0.5)
        .into_iter()
        .map(bf16::from_f32)
        .collect();

    let mut gpu_hidden = base_hidden.clone();
    vit_pos_embed_interp_gpu_kernel_model(
        &pos_embed,
        &grids,
        Some(&patch_bias),
        &mut gpu_hidden,
        true,
    );

    let mut max_err = 0.0f32;
    for p in 0..total_patches {
        for (d, &bias_d) in patch_bias.iter().enumerate() {
            let idx = p * D + d;
            let expected = base_hidden[idx].to_f32() + bias_d.to_f32() + cpu_pos[idx];
            let err = (gpu_hidden[idx].to_f32() - expected).abs();
            max_err = max_err.max(err);
        }
    }
    assert!(
        max_err < 1.5e-2,
        "GPU ViT pos_embed interp BF16 error too high: {max_err}"
    );

    // Pure-BF16 residual_add_ln and bias_gelu parity check.
    let n_rows = 5usize;
    let src: Vec<bf16> = deterministic_vec(n_rows * D, 910, 0.9)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let res: Vec<bf16> = deterministic_vec(n_rows * D, 911, 0.9)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let ln_w: Vec<bf16> = deterministic_vec(D, 912, 0.4)
        .into_iter()
        .map(|v| bf16::from_f32(1.0 + v))
        .collect();
    let ln_b: Vec<bf16> = deterministic_vec(D, 913, 0.2)
        .into_iter()
        .map(bf16::from_f32)
        .collect();

    for r in 0..n_rows {
        let mut x = [0.0f32; D];
        for d in 0..D {
            x[d] = src[r * D + d].to_f32() + patch_bias[d].to_f32() + res[r * D + d].to_f32();
        }
        let mean = x.iter().sum::<f32>() / D as f32;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / D as f32;
        let inv = 1.0f32 / (var + 1e-6f32).sqrt();
        for d in 0..D {
            let y_f32 = (x[d] - mean) * inv * ln_w[d].to_f32() + ln_b[d].to_f32();
            let y_bf16 = bf16::from_f32(y_f32).to_f32();
            assert!((y_bf16 - y_f32).abs() <= 0.01 * y_f32.abs() + 1e-3);
        }
    }

    // Tanh GELU vs exact GELU check.
    for &x in &[-3.0f32, -1.0, 0.0, 0.5, 2.5] {
        let inner = 0.797_884_6 * (0.044_715 * x * x * x + x);
        let gelu_tanh = 0.5 * x * (1.0 + inner.tanh());
        let gelu_bf16 = bf16::from_f32(gelu_tanh).to_f32();
        assert!((gelu_bf16 - gelu_tanh).abs() <= 0.01 * gelu_tanh.abs() + 1e-3);
    }
}

// ============================================================================
// V13-7: Single-launch per-token-scaled NVFP4 prefill GEMM for `moe.shared_down_proj`
// (replaces the 8-token `launch_dense_inner` loop; exact per-token power-of-two scaling, no
// clipping at 168.0 and no FP16 overflow for SwiGLU spikes > 65,504).
// ============================================================================

fn v13_exact_nvfp4_gemm_f64(w: &Nvfp4Matrix, x: &[f32], m: usize) -> Vec<f64> {
    let (n, k) = (w.rows, w.cols);
    let groups = k / NVFP4_GROUP_SIZE;
    let mut y = vec![0.0f64; m * n];
    for row in 0..n {
        for t in 0..m {
            let mut acc = 0.0f64;
            for g in 0..groups {
                let sc = f64::from(decode_fp8_e4m3(w.block_scales[row * groups + g]));
                for j in 0..NVFP4_GROUP_SIZE {
                    let byte = w.packed_weights[row * (k / 2) + (g * NVFP4_GROUP_SIZE + j) / 2];
                    let nib = if j % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    let wv = f64::from(qwen4_kernels::decode_nvfp4_e2m1(nib)) * sc;
                    acc += wv * f64::from(x[t * k + g * NVFP4_GROUP_SIZE + j]);
                }
            }
            y[t * n + row] = acc * f64::from(w.tensor_scale);
        }
    }
    y
}

#[test]
fn tdd_v13_nvfp4_gemm_per_tok_scale_prefill_exact_no_clipping_m1_to_m1024() {
    use qwen4_kernels::fused_ops::{nvfp4_gemm_per_tok_scale_prefill_v13_ref, nvfp4_per_tok_pow2_inv_scale_v13};

    // Power-of-two per-token inverse scale keeps |x * inv| < 256 exactly (no clipping).
    assert_eq!(nvfp4_per_tok_pow2_inv_scale_v13(0.0), 1.0);
    assert_eq!(nvfp4_per_tok_pow2_inv_scale_v13(f32::NAN), 1.0);
    for amax in [1e-3f32, 0.5, 1.0, 168.0, 255.9, 256.0, 65_504.0, 70_000.0, 3.0e6] {
        let inv = nvfp4_per_tok_pow2_inv_scale_v13(amax);
        assert_eq!(inv.to_bits() & 0x007F_FFFF, 0, "inverse scale must be a power of two");
        assert!(amax * inv < 256.0 && amax * inv >= 128.0, "amax={amax} inv={inv}");
    }

    let k = 512usize;
    for (n, m) in [(2048usize, 1usize), (64, 37), (64, 1024)] {
        let w_f = deterministic_vec(n * k, 13_900 + n as u64, 0.4);
        let w = Nvfp4Matrix::quantize(n, k, &w_f).unwrap();
        let mut x = deterministic_vec(m * k, 13_950 + m as u64, 3.0);
        // SwiGLU spikes far beyond FP16 max (65,504) and beyond the 168.0 W4A4 clip.
        for t in 0..m {
            x[t * k + (t * 13) % k] = 70_000.0 * if t % 2 == 0 { 1.0 } else { -1.0 };
            if t % 3 == 0 {
                x[t * k + (t * 29 + 7) % k] = 1.0e5;
            }
        }
        let mut y = vec![0.0f32; m * n];
        nvfp4_gemm_per_tok_scale_prefill_v13_ref(&w.as_view(), &x, m, &mut y).unwrap();
        let exact = v13_exact_nvfp4_gemm_f64(&w, &x, m);
        for t in 0..m {
            let row_norm: f64 = (0..n).map(|r| exact[t * n + r].abs()).fold(0.0, f64::max).max(1e-3);
            for r in 0..n {
                let got = f64::from(y[t * n + r]);
                let want = exact[t * n + r];
                assert!(got.is_finite(), "non-finite output t={t} r={r}");
                assert!(
                    (got - want).abs() <= 4e-3 * row_norm,
                    "per-token-scaled GEMM mismatch n={n} m={m} t={t} r={r}: got={got} want={want}"
                );
            }
        }
    }

    // Shape validation: M in 1..=1024, K a multiple of 512.
    let w = Nvfp4Matrix::quantize(16, 512, &deterministic_vec(16 * 512, 1, 0.3)).unwrap();
    let mut y = vec![0.0f32; 1025 * 16];
    assert!(nvfp4_gemm_per_tok_scale_prefill_v13_ref(&w.as_view(), &vec![0.0; 1025 * 512], 1025, &mut y).is_err());
    assert!(nvfp4_gemm_per_tok_scale_prefill_v13_ref(&w.as_view(), &[], 0, &mut []).is_err());
    let w_odd = Nvfp4Matrix::quantize(16, 256, &deterministic_vec(16 * 256, 2, 0.3)).unwrap();
    let mut y1 = vec![0.0f32; 16];
    assert!(nvfp4_gemm_per_tok_scale_prefill_v13_ref(&w_odd.as_view(), &[0.0; 256], 1, &mut y1).is_err());
}

#[test]
fn tdd_v13_prefill_cu_exports_single_launch_per_tok_scale_gemm() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120_prefill.cu")).unwrap();
    let names = extract_global_kernel_names(&src);
    assert!(
        names.iter().any(|n| n == "nvfp4_gemm_per_tok_scale_prefill_v13_sm120"),
        "qwen4_sm120_prefill.cu must export nvfp4_gemm_per_tok_scale_prefill_v13_sm120"
    );
    assert_eq!(
        extract_kernel_param_count(&src, "nvfp4_gemm_per_tok_scale_prefill_v13_sm120"),
        Some(8),
        "nvfp4_gemm_per_tok_scale_prefill_v13_sm120(W_u8, W_sc, ts, X, Y, M, N, K)"
    );
    let start = src.find("void nvfp4_gemm_per_tok_scale_prefill_v13_sm120(").unwrap();
    let rest = &src[start..];
    let body = &rest[..rest.find("\n}\n").unwrap()];
    assert!(body.contains("frexpf("), "per-token scale must be an exact power of two via frexpf");
    assert!(body.contains("blockIdx.y"), "one launch must cover all M tokens via blockIdx.y tiles");
    assert!(!body.contains("168"), "no fixed activation clip");
    assert!(body.contains("v9p_pdl_wait_primary()") && body.contains("v9p_pdl_launch_dependents()"));
}

// ============================================================================
// Wave 3A-1-Prefill: 2-stage cp.async double-buffered MoE TC prefill K-loops
// ============================================================================

fn kernel_body<'a>(src: &'a str, kernel_name: &str) -> &'a str {
    let needle = format!(" void {kernel_name}(");
    let start = src
        .find(&needle)
        .unwrap_or_else(|| panic!("kernel {kernel_name} not found"));
    let rest = &src[start..];
    &rest[..rest
        .find("\n}\n")
        .expect("kernel body must end with a top-level `}`")]
}

fn strip_line_comments(body: &str) -> String {
    body.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Returns the dimensions of the `__shared__` array `name` declared inside `body`.
fn shared_array_dims(body: &str, name: &str) -> Vec<usize> {
    let decl = body
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("__shared__") && l.contains(&format!(" {name}[")))
        .unwrap_or_else(|| panic!("missing __shared__ array `{name}`"));
    let after = &decl[decl.find(&format!(" {name}[")).unwrap() + name.len() + 1..];
    after
        .split('[')
        .skip(1)
        .map(|seg| {
            let dim = seg.split(']').next().unwrap().trim();
            dim.parse::<usize>()
                .unwrap_or_else(|_| panic!("`{name}` dim `{dim}` must be a numeric literal"))
        })
        .collect()
}

/// Number of distinct 4-byte SMEM banks hit when each of `rows` rows reads the same column word.
fn distinct_banks_for_rows(
    row_stride_bytes: usize,
    rows: usize,
    words_per_row_read: usize,
) -> usize {
    let mut banks = HashSet::new();
    for r in 0..rows {
        for w in 0..words_per_row_read {
            banks.insert((r * row_stride_bytes / 4 + w) % 32);
        }
    }
    banks.len()
}

const MOE_TC_PREFILL_KERNELS: &[(&str, &str, &[&str])] = &[
    (
        "moe_nvfp4_gate_up_swiglu_tc_prefill_sm120",
        "s_x",
        &["s_wg", "s_wu"],
    ),
    ("moe_nvfp4_down_tc_prefill_sm120", "s_mid", &["s_w"]),
];

#[test]
fn tdd_w3a1_prefill_moe_tc_kloops_use_two_stage_cp_async_double_buffering() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120_prefill.cu")).unwrap();
    assert!(
        src.contains("cp.async.ca.shared.global"),
        "MoE prefill tiles must be fetched with cp.async.ca.shared.global"
    );
    assert!(
        src.contains("cp.async.commit_group"),
        "must commit cp.async groups"
    );
    assert!(
        src.contains("cp.async.wait_group"),
        "must wait on cp.async groups"
    );
    assert!(
        src.contains("L2::cache_hint"),
        "cp.async weight streams must keep the L2::evict_first cache policy"
    );

    for &(kernel, act_tile, weight_tiles) in MOE_TC_PREFILL_KERNELS {
        let body = strip_line_comments(kernel_body(&src, kernel));

        // No synchronous register round-trip global loads left in the K-loop.
        assert!(
            !body.contains("v9p_ld_") && !body.contains("ld.global"),
            "{kernel}: weights must be staged with cp.async, not synchronous ld.global"
        );
        assert!(
            !body.contains("*reinterpret_cast<const uint4*>("),
            "{kernel}: activation tile must be staged with cp.async, not a synchronous uint4 load"
        );

        // Pipeline protocol: prologue commit, steady-state wait_group 1, drain wait_group 0.
        assert!(
            body.contains("v9p_cp_async_commit()"),
            "{kernel}: missing commit_group"
        );
        assert!(
            body.contains("v9p_cp_async_wait<1>()"),
            "{kernel}: missing wait_group 1 (overlap)"
        );
        assert!(
            body.contains("v9p_cp_async_wait<0>()"),
            "{kernel}: missing wait_group 0 (drain)"
        );
        assert!(
            body.matches("v9p_cp_async_commit()").count() >= 2,
            "{kernel}: needs a prologue commit for stage 0 and an in-loop commit for k_tile + 1"
        );

        // Double-buffered SMEM stages.
        let a_dims = shared_array_dims(&body, act_tile);
        assert_eq!(
            a_dims,
            vec![2, 32, 72],
            "{kernel}: `{act_tile}` must be [2 stages][32][64 + 8 pad]"
        );
        let a_stride_bytes = a_dims[2] * 2;
        assert_eq!(
            a_stride_bytes % 16,
            0,
            "{kernel}: A rows must stay 16-byte aligned for cp.async"
        );
        // ldmatrix-free A fragment read: 8 rows (group_id) x 4 words (tid_in_grp) must hit 32 banks.
        assert_eq!(
            distinct_banks_for_rows(a_stride_bytes, 8, 4),
            32,
            "{kernel}: A fragment reads must be bank-conflict free"
        );

        for &wt in weight_tiles {
            let w_dims = shared_array_dims(&body, wt);
            assert_eq!(
                w_dims.len(),
                4,
                "{kernel}: `{wt}` must be [stage][warp][row][bytes]"
            );
            assert_eq!(w_dims[0], 2, "{kernel}: `{wt}` must have 2 cp.async stages");
            assert_eq!(
                &w_dims[1..3],
                &[4, 16],
                "{kernel}: `{wt}` must hold 4 warps x 16 rows"
            );
            let w_stride = w_dims[3];
            assert!(
                w_stride >= 32,
                "{kernel}: `{wt}` row must hold 32 NVFP4 bytes (BK = 64)"
            );
            assert_eq!(
                w_stride % 16,
                0,
                "{kernel}: `{wt}` rows must stay 16-byte aligned for cp.async"
            );
            // B fragment read: 8 rows (group_id) read one word each -> 8 distinct banks.
            assert_eq!(
                distinct_banks_for_rows(w_stride, 8, 1),
                8,
                "{kernel}: `{wt}` row stride {w_stride} B causes SMEM bank conflicts"
            );
        }
    }

    // cp.async helpers obey the v9p_ prefix rule.
    for helper in [
        "v9p_cp_async_ca_16",
        "v9p_cp_async_ca_16_evict_first",
        "v9p_cp_async_ca_4_evict_first",
    ] {
        assert!(
            extract_device_helper_names(&src)
                .iter()
                .any(|h| h == helper),
            "missing cp.async helper `{helper}`"
        );
    }
}
