//! Exact mathematical implementations of Qwen4-35B-A3B fused kernels and NVFP4/FP8 codecs.

use half::bf16;
use qwen4_core::{
    DEFAULT_PAGE_SIZE, FULL_HEAD_DIM, HC_COUNT, HIDDEN_SIZE, INDEXER_BUDGET,
    INDEXER_COMPRESS_RATIO, INDEXER_HEAD_DIM, INDEXER_N_HEADS, LINEAR_KEY_HEAD_DIM,
    LINEAR_NUM_KEY_HEADS, LINEAR_NUM_VALUE_HEADS, LINEAR_VALUE_HEAD_DIM, NUM_ATTENTION_HEADS,
    NUM_KV_HEADS, NVFP4_GROUP_SIZE, PARTIAL_ROTARY_FACTOR,
};

use crate::{KernelError, Result};

/// Minimum magnitude clamp in Qwen4's PLE n-gram gating (`qwen4_gate`).
pub const PLE_CLAMP_EPS: f32 = 1e-6;

/// Tile size along the selected KV sequence in QSA online-softmax FlashAttention.
const QSA_KV_TILE_SIZE: usize = 32;

/// Exact 16-entry lookup table for NVIDIA Blackwell NVFP4 E2M1 (1 sign, 2 exp, 1 mantissa).
const NVFP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsNormHcMixParams {
    pub num_tokens: usize,
    pub hc_count: usize,
    pub hidden_size: usize,
    pub eps: f32,
}

impl RmsNormHcMixParams {
    pub fn qwen4(num_tokens: usize) -> Self {
        Self {
            num_tokens,
            hc_count: HC_COUNT,
            hidden_size: HIDDEN_SIZE,
            eps: 1e-6,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PleGateParams {
    pub num_tokens: usize,
    pub hidden_size: usize,
    pub eps: f32,
}

impl PleGateParams {
    pub fn qwen4(num_tokens: usize) -> Self {
        Self {
            num_tokens,
            hidden_size: HIDDEN_SIZE,
            eps: PLE_CLAMP_EPS,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartialRopeKvParams {
    pub num_tokens: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
}

impl PartialRopeKvParams {
    pub fn qwen4(num_tokens: usize) -> Self {
        Self {
            num_tokens,
            num_q_heads: NUM_ATTENTION_HEADS,
            num_kv_heads: NUM_KV_HEADS,
            head_dim: FULL_HEAD_DIM,
            rotary_dim: ((FULL_HEAD_DIM as f32) * PARTIAL_ROTARY_FACTOR) as usize,
            rope_theta: 10_000_000.0,
        }
    }
}

pub struct PartialRopeKvIo<'a> {
    pub q: &'a mut [f32],
    pub k: &'a mut [f32],
    pub v: &'a [f32],
    pub positions: &'a [u32],
    pub slot_mapping: &'a [usize],
    pub k_cache: &'a mut [bf16],
    pub v_cache: &'a mut [bf16],
}

#[derive(Debug, Clone, Copy)]
pub struct Nvfp4WeightView<'a> {
    pub rows: usize,
    pub cols: usize,
    pub packed_weights: &'a [u8],
    pub block_scales: &'a [u8],
    pub tensor_scale: f32,
}

impl<'a> Nvfp4WeightView<'a> {
    fn validate(&self, label: &'static str) -> Result<()> {
        if self.rows == 0 || self.cols == 0 || !self.cols.is_multiple_of(NVFP4_GROUP_SIZE) {
            return Err(KernelError::InvalidArgument(format!(
                "{label}: rows ({}) and cols ({}) must be non-zero and cols divisible by {NVFP4_GROUP_SIZE}",
                self.rows, self.cols
            )));
        }
        let expected_packed = self.rows * (self.cols / 2);
        if self.packed_weights.len() != expected_packed {
            return Err(KernelError::ShapeMismatch {
                name: label,
                expected: expected_packed,
                actual: self.packed_weights.len(),
            });
        }
        let expected_scales = self.rows * (self.cols / NVFP4_GROUP_SIZE);
        if self.block_scales.len() != expected_scales {
            return Err(KernelError::ShapeMismatch {
                name: label,
                expected: expected_scales,
                actual: self.block_scales.len(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Nvfp4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub packed_weights: Vec<u8>,
    pub block_scales: Vec<u8>,
    pub tensor_scale: f32,
}

impl Nvfp4Matrix {
    /// Quantize a row-major FP32 matrix `[rows, cols]` into NVFP4 E2M1 with block-16 FP8 E4M3
    /// local scales and a global FP32 tensor scale.
    pub fn quantize(rows: usize, cols: usize, data: &[f32]) -> Result<Self> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_SIZE) {
            return Err(KernelError::InvalidArgument(format!(
                "NVFP4 matrix shape ({rows}x{cols}) must be non-zero with cols divisible by {NVFP4_GROUP_SIZE}"
            )));
        }
        if data.len() != rows * cols {
            return Err(KernelError::ShapeMismatch {
                name: "nvfp4_quantize_input",
                expected: rows * cols,
                actual: data.len(),
            });
        }

        let global_max = data.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        // Target max FP8 block scale around 64.0 (well inside E4M3FN max 448.0 and above subnormals).
        let tensor_scale = if global_max > 0.0 {
            global_max / (6.0 * 64.0)
        } else {
            1.0
        };

        let groups_per_row = cols / NVFP4_GROUP_SIZE;
        let mut packed_weights = vec![0u8; rows * (cols / 2)];
        let mut block_scales = vec![0u8; rows * groups_per_row];

        for r in 0..rows {
            let row_in = &data[r * cols..(r + 1) * cols];
            let row_packed = &mut packed_weights[r * (cols / 2)..(r + 1) * (cols / 2)];
            let row_scales = &mut block_scales[r * groups_per_row..(r + 1) * groups_per_row];

            for g in 0..groups_per_row {
                let block = &row_in[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
                let block_max = block.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let raw_scale = (block_max / 6.0) / tensor_scale;
                let fp8_scale = encode_fp8_e4m3(raw_scale);
                row_scales[g] = fp8_scale;

                let eff_scale = decode_fp8_e4m3(fp8_scale) * tensor_scale;
                let inv_scale = if eff_scale > 0.0 { 1.0 / eff_scale } else { 0.0 };

                let packed_base = g * (NVFP4_GROUP_SIZE / 2);
                for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                    let lo = encode_nvfp4_e2m1(block[pair * 2] * inv_scale);
                    let hi = encode_nvfp4_e2m1(block[pair * 2 + 1] * inv_scale);
                    row_packed[packed_base + pair] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            packed_weights,
            block_scales,
            tensor_scale,
        })
    }

    pub fn as_view(&self) -> Nvfp4WeightView<'_> {
        Nvfp4WeightView {
            rows: self.rows,
            cols: self.cols,
            packed_weights: &self.packed_weights,
            block_scales: &self.block_scales,
            tensor_scale: self.tensor_scale,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearAttnParams {
    pub num_tokens: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub key_dim: usize,
    pub val_dim: usize,
    pub scale: f32,
}

impl LinearAttnParams {
    pub fn qwen4(num_tokens: usize) -> Self {
        Self {
            num_tokens,
            num_k_heads: LINEAR_NUM_KEY_HEADS,
            num_v_heads: LINEAR_NUM_VALUE_HEADS,
            key_dim: LINEAR_KEY_HEAD_DIM,
            val_dim: LINEAR_VALUE_HEAD_DIM,
            scale: 1.0 / (LINEAR_KEY_HEAD_DIM as f32).sqrt(),
        }
    }

    /// Bytes per head for the BF16 recurrent state (`128 x 128 x 2 = 32 KiB`).
    pub fn bf16_state_bytes_per_head(&self) -> usize {
        self.key_dim * self.val_dim * 2
    }
}

pub struct LinearAttnIo<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub decay: &'a [f32],
    pub beta: &'a [f32],
    pub state: &'a mut [f32],
    pub out: &'a mut [f32],
}

pub struct LinearAttnBf16Io<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub decay: &'a [f32],
    pub beta: &'a [f32],
    pub state_bf16: &'a mut [bf16],
    pub out: &'a mut [f32],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QsaSparseAttnParams {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub page_size: usize,
    pub seq_len: usize,
    pub scale: f32,
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
}

impl QsaSparseAttnParams {
    pub fn qwen4(seq_len: usize) -> Self {
        Self {
            num_q_heads: NUM_ATTENTION_HEADS,
            num_kv_heads: NUM_KV_HEADS,
            head_dim: FULL_HEAD_DIM,
            page_size: DEFAULT_PAGE_SIZE,
            seq_len,
            scale: 1.0 / (FULL_HEAD_DIM as f32).sqrt(),
            indexer_n_heads: INDEXER_N_HEADS,
            indexer_head_dim: INDEXER_HEAD_DIM,
            indexer_budget: INDEXER_BUDGET,
            indexer_compress_ratio: INDEXER_COMPRESS_RATIO,
        }
    }
}

pub struct QsaSparseAttnIo<'a> {
    pub q: &'a [f32],
    pub indexer_q: &'a [f32],
    pub indexer_weights: &'a [f32],
    pub indexer_k_fp8: &'a [u8],
    pub indexer_k_scales: &'a [f32],
    pub k_cache: &'a [bf16],
    pub v_cache: &'a [bf16],
    pub page_table: &'a [usize],
    pub out: &'a mut [f32],
}

/// Decode a 4-bit NVFP4 E2M1 nibble into FP32.
#[inline]
pub fn decode_nvfp4_e2m1(nibble: u8) -> f32 {
    NVFP4_E2M1_LUT[(nibble & 0x0F) as usize]
}

/// Encode an FP32 value to the nearest 4-bit NVFP4 E2M1 nibble (round-to-nearest-even).
#[inline]
pub fn encode_nvfp4_e2m1(value: f32) -> u8 {
    let sign = if value.is_sign_negative() { 0x08u8 } else { 0x00u8 };
    let a = value.abs();
    let mag = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

/// Decode an OCP FP8 E4M3FN byte into FP32.
#[inline]
pub fn decode_fp8_e4m3(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        // Subnormal or signed zero: (-1)^s * (mant / 8) * 2^-6 = (-1)^s * mant * 2^-9
        sign * (f32::from(mant) * (1.0 / 512.0))
    } else {
        let scale = f32::from_bits(((u32::from(exp) + 120) & 0xFF) << 23);
        sign * (1.0 + f32::from(mant) * 0.125) * scale
    }
}

/// Encode an FP32 value into OCP FP8 E4M3FN (saturating at `+-448.0`, round-to-nearest-even).
#[inline]
pub fn encode_fp8_e4m3(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7F;
    }
    let sign = if value.is_sign_negative() { 0x80u8 } else { 0x00u8 };
    let abs_v = value.abs();
    if abs_v == 0.0 {
        return sign;
    }
    if abs_v >= 448.0 {
        return sign | 0x7E;
    }
    if abs_v < (1.0 / 64.0) {
        let mant = (abs_v * 512.0).round_ties_even() as u8;
        if mant >= 8 {
            return sign | (1 << 3);
        }
        return sign | mant;
    }

    let u = abs_v.to_bits();
    let f32_exp = ((u >> 23) & 0xFF) as i32 - 127;
    let f32_mant = u & 0x007F_FFFF;

    let mut mant3 = f32_mant >> 20;
    let rem = f32_mant & 0x000F_FFFF;
    let half = 0x0008_0000;
    if rem > half || (rem == half && (mant3 & 1) == 1) {
        mant3 += 1;
    }
    let mut exp4 = f32_exp + 7;
    if mant3 == 8 {
        mant3 = 0;
        exp4 += 1;
    }
    if exp4 > 15 || (exp4 == 15 && mant3 >= 7) {
        return sign | 0x7E;
    }
    sign | ((exp4 as u8) << 3) | (mant3 as u8)
}

fn check_len(name: &'static str, expected: usize, actual: usize) -> Result<()> {
    if actual != expected {
        return Err(KernelError::ShapeMismatch {
            name,
            expected,
            actual,
        });
    }
    Ok(())
}

/// Fused RMSNorm + 4-stream Hyper-Connections gather/mix (`HC_COUNT = 4`, `HIDDEN_SIZE = 2048`).
pub fn fused_rmsnorm_hc_mix(
    params: &RmsNormHcMixParams,
    streams: &[f32],
    hc_weights: &[f32],
    norm_weight: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if params.hc_count == 0 || params.hidden_size == 0 {
        return Err(KernelError::InvalidArgument(
            "hc_count and hidden_size must be non-zero".to_string(),
        ));
    }
    let h = params.hidden_size;
    let hc = params.hc_count;
    check_len("streams", params.num_tokens * hc * h, streams.len())?;
    check_len("hc_weights", params.num_tokens * hc, hc_weights.len())?;
    check_len("norm_weight", h, norm_weight.len())?;
    check_len("out", params.num_tokens * h, out.len())?;

    // Single reusable stack/scratch buffer mirroring CTA shared memory (`smem_mixed[2048]`).
    let mut mixed = vec![0.0f32; h];
    for t in 0..params.num_tokens {
        let w_base = t * hc;
        let s_base = t * hc * h;
        let mut sum_sq = 0.0f64;

        for (d, slot) in mixed.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for s in 0..hc {
                acc += hc_weights[w_base + s] * streams[s_base + s * h + d];
            }
            *slot = acc;
            sum_sq += f64::from(acc) * f64::from(acc);
        }

        let inv_rms = (1.0 / ((sum_sq / (h as f64)) + f64::from(params.eps)).sqrt()) as f32;
        let out_slice = &mut out[t * h..(t + 1) * h];
        for d in 0..h {
            out_slice[d] = mixed[d] * inv_rms * norm_weight[d];
        }
    }
    Ok(())
}

/// Fused Qwen4 PLE n-gram gating (`abs -> clamp(1e-6) -> sqrt -> sign -> sigmoid * value`)
/// supporting `HIDDEN_SIZE = 2048`.
pub fn fused_ple_gate_value(
    params: &PleGateParams,
    gate: &[f32],
    value: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if params.hidden_size == 0 || params.eps <= 0.0 {
        return Err(KernelError::InvalidArgument(
            "hidden_size must be non-zero and eps > 0".to_string(),
        ));
    }
    let total = params.num_tokens * params.hidden_size;
    check_len("gate", total, gate.len())?;
    check_len("value", total, value.len())?;
    check_len("out", total, out.len())?;

    let eps = params.eps;
    for i in 0..total {
        let g = gate[i];
        let rooted = g.abs().max(eps).sqrt();
        let signed = if g > 0.0 {
            rooted
        } else if g < 0.0 {
            -rooted
        } else {
            0.0
        };
        let sig = 1.0 / (1.0 + (-signed).exp());
        out[i] = sig * value[i];
    }
    Ok(())
}

/// Fused Partial RoPE (`rotary_dim = 64` of `head_dim = 256`) on `Q` and `K` + BF16 paged KV
/// cache scatter-write.
pub fn fused_partial_rope_kv_scatter(
    params: &PartialRopeKvParams,
    io: &mut PartialRopeKvIo<'_>,
) -> Result<()> {
    if params.head_dim == 0
        || params.rotary_dim > params.head_dim
        || !params.rotary_dim.is_multiple_of(2)
    {
        return Err(KernelError::InvalidArgument(format!(
            "invalid RoPE geometry: rotary_dim={} head_dim={}",
            params.rotary_dim, params.head_dim
        )));
    }
    let nt = params.num_tokens;
    let nqh = params.num_q_heads;
    let nkvh = params.num_kv_heads;
    let hd = params.head_dim;

    check_len("q", nt * nqh * hd, io.q.len())?;
    check_len("k", nt * nkvh * hd, io.k.len())?;
    check_len("v", nt * nkvh * hd, io.v.len())?;
    check_len("positions", nt, io.positions.len())?;
    check_len("slot_mapping", nt, io.slot_mapping.len())?;
    if io.k_cache.len() != io.v_cache.len() {
        return Err(KernelError::ShapeMismatch {
            name: "v_cache",
            expected: io.k_cache.len(),
            actual: io.v_cache.len(),
        });
    }

    let kv_stride = nkvh * hd;
    let total_slots = io.k_cache.len().checked_div(kv_stride).unwrap_or(0);
    let half = params.rotary_dim / 2;

    // Precompute inverse frequencies once for the rotary dimension.
    let inv_freqs: Vec<f64> = (0..half)
        .map(|i| 1.0 / params.rope_theta.powf((2 * i) as f64 / (params.rotary_dim as f64)))
        .collect();

    for t in 0..nt {
        let slot = io.slot_mapping[t];
        if slot >= total_slots {
            return Err(KernelError::OutOfBounds {
                name: "slot_mapping",
                index: slot,
                limit: total_slots,
            });
        }
        let pos = f64::from(io.positions[t]);

        // Precompute cos/sin for this token's position.
        let mut cos_tab = vec![0.0f32; half];
        let mut sin_tab = vec![0.0f32; half];
        for i in 0..half {
            let angle = pos * inv_freqs[i];
            cos_tab[i] = angle.cos() as f32;
            sin_tab[i] = angle.sin() as f32;
        }

        // Apply partial RoPE to Q heads (only dims 0..rotary_dim).
        for qh in 0..nqh {
            let base = (t * nqh + qh) * hd;
            for i in 0..half {
                let x0 = io.q[base + i];
                let x1 = io.q[base + i + half];
                let c = cos_tab[i];
                let s = sin_tab[i];
                io.q[base + i] = x0 * c - x1 * s;
                io.q[base + i + half] = x1 * c + x0 * s;
            }
        }

        // Apply partial RoPE to K heads and scatter BF16 K + V into the paged KV slot in one pass.
        for kvh in 0..nkvh {
            let src = (t * nkvh + kvh) * hd;
            let dst = (slot * nkvh + kvh) * hd;

            for i in 0..half {
                let x0 = io.k[src + i];
                let x1 = io.k[src + i + half];
                let c = cos_tab[i];
                let s = sin_tab[i];
                let r0 = x0 * c - x1 * s;
                let r1 = x1 * c + x0 * s;
                io.k[src + i] = r0;
                io.k[src + i + half] = r1;
                io.k_cache[dst + i] = bf16::from_f32(r0);
                io.k_cache[dst + i + half] = bf16::from_f32(r1);
                io.v_cache[dst + i] = bf16::from_f32(io.v[src + i]);
                io.v_cache[dst + i + half] = bf16::from_f32(io.v[src + i + half]);
            }

            // Copy unrotated trailing dimensions directly to BF16 KV cache.
            for d in params.rotary_dim..hd {
                io.k_cache[dst + d] = bf16::from_f32(io.k[src + d]);
                io.v_cache[dst + d] = bf16::from_f32(io.v[src + d]);
            }
        }
    }
    Ok(())
}

/// Fused NVFP4 E2M1 block-16 dequantized GEMV + SwiGLU (`silu(gate) * up`) for MoE experts.
pub fn fused_swiglu_nvfp4_gemv(
    x: &[f32],
    gate_proj: &Nvfp4WeightView<'_>,
    up_proj: &Nvfp4WeightView<'_>,
    out: &mut [f32],
) -> Result<()> {
    gate_proj.validate("gate_proj")?;
    up_proj.validate("up_proj")?;
    if gate_proj.rows != up_proj.rows || gate_proj.cols != up_proj.cols {
        return Err(KernelError::InvalidArgument(format!(
            "gate_proj ({}x{}) and up_proj ({}x{}) shapes must match",
            gate_proj.rows, gate_proj.cols, up_proj.rows, up_proj.cols
        )));
    }
    check_len("x", gate_proj.cols, x.len())?;
    check_len("out", gate_proj.rows, out.len())?;

    let rows = gate_proj.rows;
    let cols = gate_proj.cols;
    let groups = cols / NVFP4_GROUP_SIZE;
    let bytes_per_row = cols / 2;

    for (r, out_slot) in out.iter_mut().enumerate().take(rows) {
        let g_packed = &gate_proj.packed_weights[r * bytes_per_row..(r + 1) * bytes_per_row];
        let g_scales = &gate_proj.block_scales[r * groups..(r + 1) * groups];
        let u_packed = &up_proj.packed_weights[r * bytes_per_row..(r + 1) * bytes_per_row];
        let u_scales = &up_proj.block_scales[r * groups..(r + 1) * groups];

        let mut gate_acc = 0.0f32;
        let mut up_acc = 0.0f32;

        // Single pass over x keeping the activation vector hot across both gate and up dots.
        for g in 0..groups {
            let g_scale = decode_fp8_e4m3(g_scales[g]) * gate_proj.tensor_scale;
            let u_scale = decode_fp8_e4m3(u_scales[g]) * up_proj.tensor_scale;
            let x_block = &x[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
            let byte_base = g * (NVFP4_GROUP_SIZE / 2);

            let mut g_block_sum = 0.0f32;
            let mut u_block_sum = 0.0f32;
            for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                let gb = g_packed[byte_base + pair];
                let ub = u_packed[byte_base + pair];
                let x0 = x_block[pair * 2];
                let x1 = x_block[pair * 2 + 1];

                g_block_sum += decode_nvfp4_e2m1(gb & 0x0F) * x0
                    + decode_nvfp4_e2m1((gb >> 4) & 0x0F) * x1;
                u_block_sum += decode_nvfp4_e2m1(ub & 0x0F) * x0
                    + decode_nvfp4_e2m1((ub >> 4) & 0x0F) * x1;
            }
            gate_acc += g_block_sum * g_scale;
            up_acc += u_block_sum * u_scale;
        }

        let silu_gate = gate_acc / (1.0 + (-gate_acc).exp());
        *out_slot = silu_gate * up_acc;
    }
    Ok(())
}

struct LinearAttnInputs<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    decay: &'a [f32],
    beta: &'a [f32],
}

fn validate_linear_attn_shapes(
    params: &LinearAttnParams,
    inputs: &LinearAttnInputs<'_>,
    state_len: usize,
    out_len: usize,
) -> Result<usize> {
    if params.num_k_heads == 0
        || params.num_v_heads == 0
        || !params.num_v_heads.is_multiple_of(params.num_k_heads)
        || params.key_dim == 0
        || params.val_dim == 0
    {
        return Err(KernelError::InvalidArgument(
            "invalid linear attention head dimensions".to_string(),
        ));
    }
    let nt = params.num_tokens;
    check_len("q", nt * params.num_k_heads * params.key_dim, inputs.q.len())?;
    check_len("k", nt * params.num_k_heads * params.key_dim, inputs.k.len())?;
    check_len("v", nt * params.num_v_heads * params.val_dim, inputs.v.len())?;
    check_len("decay", nt * params.num_v_heads, inputs.decay.len())?;
    check_len("beta", nt * params.num_v_heads, inputs.beta.len())?;
    check_len(
        "state",
        params.num_v_heads * params.key_dim * params.val_dim,
        state_len,
    )?;
    check_len("out", nt * params.num_v_heads * params.val_dim, out_len)?;
    Ok(params.num_v_heads / params.num_k_heads)
}

/// Core state-resident Gated DeltaNet recurrence for one value head `h` across `num_tokens`.
fn run_head_deltanet_tokens(
    params: &LinearAttnParams,
    head_pair: (usize, usize),
    inputs: &LinearAttnInputs<'_>,
    head_state: &mut [f32],
    out: &mut [f32],
) {
    let (h, kh) = head_pair;
    let kd = params.key_dim;
    let vd = params.val_dim;
    let mut v_pred = vec![0.0f32; vd];
    let mut delta = vec![0.0f32; vd];

    for t in 0..params.num_tokens {
        let q_vec = &inputs.q
            [(t * params.num_k_heads + kh) * kd..(t * params.num_k_heads + kh + 1) * kd];
        let k_vec = &inputs.k
            [(t * params.num_k_heads + kh) * kd..(t * params.num_k_heads + kh + 1) * kd];
        let v_vec =
            &inputs.v[(t * params.num_v_heads + h) * vd..(t * params.num_v_heads + h + 1) * vd];
        let alpha = inputs.decay[t * params.num_v_heads + h];
        let b = inputs.beta[t * params.num_v_heads + h];

        // Step 1 + 2: Decay state and predict current value along k_t: v_pred = (alpha * S)^T k_t.
        v_pred.fill(0.0);
        for (i, &ki) in k_vec.iter().enumerate() {
            let row = &mut head_state[i * vd..(i + 1) * vd];
            for j in 0..vd {
                let s_decayed = row[j] * alpha;
                row[j] = s_decayed;
                v_pred[j] += s_decayed * ki;
            }
        }

        // Step 3: Delta-rule correction delta_t = beta_t * (v_t - v_pred).
        for j in 0..vd {
            delta[j] = b * (v_vec[j] - v_pred[j]);
        }

        // Step 4 + 5: Rank-1 state update S += k_t outer delta_t and query readout out_t = scale * S^T q_t.
        let out_vec =
            &mut out[(t * params.num_v_heads + h) * vd..(t * params.num_v_heads + h + 1) * vd];
        out_vec.fill(0.0);
        for i in 0..kd {
            let ki = k_vec[i];
            let qi = q_vec[i];
            let row = &mut head_state[i * vd..(i + 1) * vd];
            for j in 0..vd {
                let s_new = row[j] + ki * delta[j];
                row[j] = s_new;
                out_vec[j] += s_new * qi;
            }
        }
        for val in out_vec.iter_mut() {
            *val *= params.scale;
        }
    }
}

/// Fused Gated DeltaNet / linear-attention recurrent update (`128 x 128` head state) supporting
/// both 1-token decode and multi-token DFlash2 8-token verify in a single state-resident pass.
pub fn fused_linear_attn_step(params: &LinearAttnParams, io: &mut LinearAttnIo<'_>) -> Result<()> {
    let inputs = LinearAttnInputs {
        q: io.q,
        k: io.k,
        v: io.v,
        decay: io.decay,
        beta: io.beta,
    };
    let heads_per_k =
        validate_linear_attn_shapes(params, &inputs, io.state.len(), io.out.len())?;

    let head_elems = params.key_dim * params.val_dim;
    for h in 0..params.num_v_heads {
        let kh = h / heads_per_k;
        let head_state = &mut io.state[h * head_elems..(h + 1) * head_elems];
        run_head_deltanet_tokens(params, (h, kh), &inputs, head_state, io.out);
    }
    Ok(())
}

/// Fused Gated DeltaNet update over persistent BF16 head state (`32 KiB/head` for `128 x 128`):
/// loads each head's BF16 state into an FP32 working tile once, runs all `num_tokens` steps in
/// place, and stores the final state back to BF16 once.
pub fn fused_linear_attn_step_bf16_state(
    params: &LinearAttnParams,
    io: &mut LinearAttnBf16Io<'_>,
) -> Result<()> {
    let inputs = LinearAttnInputs {
        q: io.q,
        k: io.k,
        v: io.v,
        decay: io.decay,
        beta: io.beta,
    };
    let heads_per_k =
        validate_linear_attn_shapes(params, &inputs, io.state_bf16.len(), io.out.len())?;

    let head_elems = params.key_dim * params.val_dim;
    let mut head_f32 = vec![0.0f32; head_elems];
    for h in 0..params.num_v_heads {
        let kh = h / heads_per_k;
        let state_slice = &mut io.state_bf16[h * head_elems..(h + 1) * head_elems];
        for (dst, &src) in head_f32.iter_mut().zip(state_slice.iter()) {
            *dst = src.to_f32();
        }
        run_head_deltanet_tokens(params, (h, kh), &inputs, &mut head_f32, io.out);
        for (dst, &src) in state_slice.iter_mut().zip(head_f32.iter()) {
            *dst = bf16::from_f32(src);
        }
    }
    Ok(())
}

/// FP8 sparse indexer top-k micro-block selector for Qwen Sparse Attention (QSA).
/// Returns the selected block indices sorted ascending (at most `ceil(budget / compress_ratio)`).
pub fn qsa_select_top_k_blocks(
    params: &QsaSparseAttnParams,
    indexer_q: &[f32],
    indexer_weights: &[f32],
    indexer_k_fp8: &[u8],
    indexer_k_scales: &[f32],
) -> Result<Vec<usize>> {
    if params.indexer_compress_ratio == 0
        || params.indexer_n_heads == 0
        || params.indexer_head_dim == 0
    {
        return Err(KernelError::InvalidArgument(
            "indexer_compress_ratio, indexer_n_heads, and indexer_head_dim must be non-zero"
                .to_string(),
        ));
    }
    if params.seq_len == 0 || params.indexer_budget == 0 {
        return Ok(Vec::new());
    }

    let num_blocks = params.seq_len.div_ceil(params.indexer_compress_ratio);
    let idx_h = params.indexer_n_heads;
    let idx_d = params.indexer_head_dim;

    check_len("indexer_q", idx_h * idx_d, indexer_q.len())?;
    check_len("indexer_weights", idx_h, indexer_weights.len())?;
    check_len("indexer_k_fp8", num_blocks * idx_d, indexer_k_fp8.len())?;
    check_len("indexer_k_scales", num_blocks, indexer_k_scales.len())?;

    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let k_fp8_block = &indexer_k_fp8[b * idx_d..(b + 1) * idx_d];
        let k_scale = indexer_k_scales[b];
        let mut block_score = 0.0f32;

        for (h, &w_h) in indexer_weights.iter().enumerate() {
            let q_h = &indexer_q[h * idx_d..(h + 1) * idx_d];
            let mut dot = 0.0f32;
            for d in 0..idx_d {
                dot += q_h[d] * (decode_fp8_e4m3(k_fp8_block[d]) * k_scale);
            }
            block_score += w_h * dot.max(0.0);
        }
        scored.push((b, block_score));
    }

    let budget_blocks = params
        .indexer_budget
        .div_ceil(params.indexer_compress_ratio)
        .min(num_blocks);

    // Deterministic top-k: highest score first, smaller block index breaks ties.
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut selected: Vec<usize> = scored.into_iter().take(budget_blocks).map(|(b, _)| b).collect();
    selected.sort_unstable();
    Ok(selected)
}

/// Tiled online-softmax FlashAttention over selected token positions stored in paged BF16 KV cache.
pub fn qsa_flash_attention_selected(
    params: &QsaSparseAttnParams,
    q: &[f32],
    k_cache: &[bf16],
    v_cache: &[bf16],
    page_table: &[usize],
    selected_tokens: &[usize],
    out: &mut [f32],
) -> Result<()> {
    if params.num_q_heads == 0
        || params.num_kv_heads == 0
        || !params.num_q_heads.is_multiple_of(params.num_kv_heads)
        || params.head_dim == 0
        || params.page_size == 0
    {
        return Err(KernelError::InvalidArgument(
            "invalid QSA attention geometry".to_string(),
        ));
    }
    check_len("q", params.num_q_heads * params.head_dim, q.len())?;
    check_len("out", params.num_q_heads * params.head_dim, out.len())?;
    if k_cache.len() != v_cache.len() {
        return Err(KernelError::ShapeMismatch {
            name: "v_cache",
            expected: k_cache.len(),
            actual: v_cache.len(),
        });
    }

    if selected_tokens.is_empty() {
        out.fill(0.0);
        return Ok(());
    }

    let kv_stride = params.num_kv_heads * params.head_dim;
    let total_slots = k_cache.len() / kv_stride;
    let gqa_group = params.num_q_heads / params.num_kv_heads;
    let hd = params.head_dim;

    // Resolve logical token positions through `page_table` once so every query head reuses physical slots.
    let mut phys_slots = Vec::with_capacity(selected_tokens.len());
    for &pos in selected_tokens {
        if pos >= params.seq_len {
            return Err(KernelError::OutOfBounds {
                name: "selected_tokens",
                index: pos,
                limit: params.seq_len,
            });
        }
        let logical_page = pos / params.page_size;
        if logical_page >= page_table.len() {
            return Err(KernelError::OutOfBounds {
                name: "page_table",
                index: logical_page,
                limit: page_table.len(),
            });
        }
        let phys_page = page_table[logical_page];
        let slot = phys_page * params.page_size + (pos % params.page_size);
        if slot >= total_slots {
            return Err(KernelError::OutOfBounds {
                name: "kv_cache_slot",
                index: slot,
                limit: total_slots,
            });
        }
        phys_slots.push(slot);
    }

    let mut tile_scores = [0.0f32; QSA_KV_TILE_SIZE];
    let mut acc = vec![0.0f32; hd];

    for qh in 0..params.num_q_heads {
        let kvh = qh / gqa_group;
        let q_head = &q[qh * hd..(qh + 1) * hd];
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        acc.fill(0.0);

        for tile in phys_slots.chunks(QSA_KV_TILE_SIZE) {
            let mut tile_max = f32::NEG_INFINITY;
            for (j, &slot) in tile.iter().enumerate() {
                let k_base = (slot * params.num_kv_heads + kvh) * hd;
                let k_slice = &k_cache[k_base..k_base + hd];
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_head[d] * k_slice[d].to_f32();
                }
                let score = dot * params.scale;
                tile_scores[j] = score;
                if score > tile_max {
                    tile_max = score;
                }
            }

            let m_new = m.max(tile_max);
            let alpha = if m.is_finite() { (m - m_new).exp() } else { 0.0 };
            l *= alpha;
            for a in acc.iter_mut() {
                *a *= alpha;
            }

            for (j, &slot) in tile.iter().enumerate() {
                let p = (tile_scores[j] - m_new).exp();
                l += p;
                let v_base = (slot * params.num_kv_heads + kvh) * hd;
                let v_slice = &v_cache[v_base..v_base + hd];
                for d in 0..hd {
                    acc[d] += p * v_slice[d].to_f32();
                }
            }
            m = m_new;
        }

        let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
        let out_head = &mut out[qh * hd..(qh + 1) * hd];
        for d in 0..hd {
            out_head[d] = acc[d] * inv_l;
        }
    }
    Ok(())
}

/// Complete Qwen Sparse Attention (QSA): FP8 sparse indexer top-k selection (`indexer_budget = 2048`)
/// followed by tiled online-softmax FlashAttention over selected BF16 KV pages.
/// Returns the exact selected token indices.
pub fn qsa_sparse_attention(
    params: &QsaSparseAttnParams,
    io: &mut QsaSparseAttnIo<'_>,
) -> Result<Vec<usize>> {
    let selected_blocks = qsa_select_top_k_blocks(
        params,
        io.indexer_q,
        io.indexer_weights,
        io.indexer_k_fp8,
        io.indexer_k_scales,
    )?;

    let mut selected_tokens = Vec::with_capacity(params.indexer_budget.min(params.seq_len));
    for block in selected_blocks {
        let start = block * params.indexer_compress_ratio;
        let end = (start + params.indexer_compress_ratio).min(params.seq_len);
        for pos in start..end {
            if selected_tokens.len() < params.indexer_budget {
                selected_tokens.push(pos);
            }
        }
    }

    qsa_flash_attention_selected(
        params,
        io.q,
        io.k_cache,
        io.v_cache,
        io.page_table,
        &selected_tokens,
        io.out,
    )?;

    Ok(selected_tokens)
}
