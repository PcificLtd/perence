//! Exact mathematical implementations of Qwen4-35B-A3B fused kernels and NVFP4/FP8 codecs.

use half::{bf16, f16};
use qwen4_core::{
    DEFAULT_PAGE_SIZE, FULL_HEAD_DIM, HC_COUNT, HIDDEN_SIZE, INDEXER_BUDGET,
    INDEXER_COMPRESS_RATIO, INDEXER_HEAD_DIM, INDEXER_N_HEADS, LINEAR_KEY_HEAD_DIM,
    LINEAR_NUM_KEY_HEADS, LINEAR_NUM_VALUE_HEADS, LINEAR_VALUE_HEAD_DIM, NUM_ATTENTION_HEADS,
    NUM_KV_HEADS, NVFP4_GROUP_SIZE, PARTIAL_ROTARY_FACTOR,
};

use crate::{KernelError, Result};

/// Minimum magnitude clamp in Qwen4's PLE n-gram gating (`qwen4_gate`).
pub const PLE_CLAMP_EPS: f32 = 1e-6;

/// Maximum finite magnitude representable in OCP FP8 E4M3FN (`448.0`).
pub const FP8_E4M3_MAX: f32 = 448.0;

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

// ============================================================================
// RTX 5090 (sm_120a) CPU Numerical Reference Kernels
// ============================================================================

/// Parameters for causal FP8 E4M3 KV-cache full attention (`full_attn_flash_fp8_d256` /
/// `fused_full_attn_decode_fp8_d256`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fp8KvAttnParams {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub start_pos: usize,
    pub num_tokens: usize,
    pub scale: f32,
}

impl Fp8KvAttnParams {
    pub fn qwen4(start_pos: usize, num_tokens: usize) -> Self {
        Self {
            num_q_heads: NUM_ATTENTION_HEADS,
            num_kv_heads: NUM_KV_HEADS,
            head_dim: FULL_HEAD_DIM,
            start_pos,
            num_tokens,
            scale: 1.0 / (FULL_HEAD_DIM as f32).sqrt(),
        }
    }
}

/// Input/output slices for FP8 E4M3 KV-cache causal attention.
pub struct Fp8KvAttnIo<'a> {
    pub q: &'a [f32],
    pub gate: Option<&'a [f32]>,
    pub k_cache_fp8: &'a [u8],
    pub k_scales: &'a [f32],
    pub v_cache_fp8: &'a [u8],
    pub v_scales: &'a [f32],
    pub out: &'a mut [f32],
}

/// Minimum finite `max_abs` / `eff_scale` threshold before computing reciprocals, ensuring
/// `448.0 / max_abs` and `1.0 / eff_scale` never overflow to `+inf` (which would turn `0.0`
/// elements into `0.0 * inf = NaN`).
const SUBNORMAL_SCALE_FLOOR: f32 = 1e-30;

/// Quantize a single K or V head vector into OCP FP8 E4M3FN using dynamic per-token-head scaling
/// (`scale = max_abs / 448.0`) for zero clipping and near-BF16 accuracy.
pub fn quantize_kv_head_to_fp8(src: &[f32], dst_fp8: &mut [u8]) -> Result<f32> {
    if src.is_empty() {
        return Err(KernelError::InvalidArgument(
            "FP8 KV head vector must be non-empty".to_string(),
        ));
    }
    check_len("dst_fp8", src.len(), dst_fp8.len())?;

    let max_abs = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if !max_abs.is_finite() || max_abs <= SUBNORMAL_SCALE_FLOOR {
        dst_fp8.fill(0);
        return Ok(1.0);
    }

    let scale = max_abs / FP8_E4M3_MAX;
    let inv_scale = FP8_E4M3_MAX / max_abs;
    for (dst, &val) in dst_fp8.iter_mut().zip(src.iter()) {
        *dst = encode_fp8_e4m3((val * inv_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX));
    }
    Ok(scale)
}

/// Dequantize a single FP8 E4M3FN K or V head vector back to FP32 using its per-token-head scale.
pub fn dequantize_kv_head_from_fp8(src_fp8: &[u8], scale: f32, dst: &mut [f32]) -> Result<()> {
    check_len("dst", src_fp8.len(), dst.len())?;
    for (out, &byte) in dst.iter_mut().zip(src_fp8.iter()) {
        *out = decode_fp8_e4m3(byte) * scale;
    }
    Ok(())
}

fn validate_fp8_kv_attn(params: &Fp8KvAttnParams, io: &Fp8KvAttnIo<'_>) -> Result<usize> {
    if params.num_q_heads == 0
        || params.num_kv_heads == 0
        || !params.num_q_heads.is_multiple_of(params.num_kv_heads)
        || params.head_dim == 0
    {
        return Err(KernelError::InvalidArgument(
            "invalid FP8 KV attention head geometry".to_string(),
        ));
    }
    let q_expected = params.num_tokens * params.num_q_heads * params.head_dim;
    check_len("q", q_expected, io.q.len())?;
    check_len("out", q_expected, io.out.len())?;
    if let Some(gate) = io.gate {
        check_len("gate", q_expected, gate.len())?;
    }
    if io.k_cache_fp8.len() != io.v_cache_fp8.len() {
        return Err(KernelError::ShapeMismatch {
            name: "v_cache_fp8",
            expected: io.k_cache_fp8.len(),
            actual: io.v_cache_fp8.len(),
        });
    }
    if io.k_scales.len() != io.v_scales.len() {
        return Err(KernelError::ShapeMismatch {
            name: "v_scales",
            expected: io.k_scales.len(),
            actual: io.v_scales.len(),
        });
    }

    let kv_stride = params.num_kv_heads * params.head_dim;
    let total_seq = io.k_cache_fp8.len() / kv_stride;
    if io.k_cache_fp8.len() != total_seq * kv_stride {
        return Err(KernelError::InvalidArgument(
            "k_cache_fp8 length must be a multiple of num_kv_heads * head_dim".to_string(),
        ));
    }
    check_len("k_scales", total_seq * params.num_kv_heads, io.k_scales.len())?;

    let end_pos = params
        .start_pos
        .checked_add(params.num_tokens)
        .ok_or_else(|| {
            KernelError::InvalidArgument("start_pos + num_tokens overflow".to_string())
        })?;
    if end_pos > total_seq {
        return Err(KernelError::OutOfBounds {
            name: "fp8_kv_seq",
            index: end_pos,
            limit: total_seq,
        });
    }
    Ok(params.num_q_heads / params.num_kv_heads)
}

/// Full-context causal FlashAttention over FP8 E4M3 KV cache (no 2048 cap), matching
/// `full_attn_flash_fp8_d256` in `qwen4_sm120.cu`.
pub fn fp8_kv_causal_attention(params: &Fp8KvAttnParams, io: &mut Fp8KvAttnIo<'_>) -> Result<()> {
    let gqa_group = validate_fp8_kv_attn(params, io)?;
    let hd = params.head_dim;
    let nkvh = params.num_kv_heads;
    let nqh = params.num_q_heads;

    let mut acc = vec![0.0f32; hd];
    for t in 0..params.num_tokens {
        let pos = params.start_pos + t;
        for qh in 0..nqh {
            let kvh = qh / gqa_group;
            let q_off = (t * nqh + qh) * hd;
            let q_head = &io.q[q_off..q_off + hd];

            let mut m_max = f32::NEG_INFINITY;
            let mut l_sum = 0.0f32;
            acc.fill(0.0);

            for kp in 0..=pos {
                let k_off = (kp * nkvh + kvh) * hd;
                let k_sc = io.k_scales[kp * nkvh + kvh];
                let k_slice = &io.k_cache_fp8[k_off..k_off + hd];
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_head[d] * decode_fp8_e4m3(k_slice[d]);
                }
                let score = dot * k_sc * params.scale;

                let new_max = m_max.max(score);
                let exp_old = if m_max.is_finite() {
                    (m_max - new_max).exp()
                } else {
                    0.0
                };
                let exp_cur = (score - new_max).exp();
                let ev = exp_cur * io.v_scales[kp * nkvh + kvh];

                let v_slice = &io.v_cache_fp8[k_off..k_off + hd];
                for d in 0..hd {
                    acc[d] = acc[d] * exp_old + ev * decode_fp8_e4m3(v_slice[d]);
                }
                l_sum = l_sum * exp_old + exp_cur;
                m_max = new_max;
            }

            let inv_l = 1.0 / l_sum.max(1e-6);
            let out_head = &mut io.out[q_off..q_off + hd];
            if let Some(gate) = io.gate {
                let g_head = &gate[q_off..q_off + hd];
                for d in 0..hd {
                    let sig = 1.0 / (1.0 + (-g_head[d]).exp());
                    out_head[d] = (acc[d] * inv_l) * sig;
                }
            } else {
                for d in 0..hd {
                    out_head[d] = acc[d] * inv_l;
                }
            }
        }
    }
    Ok(())
}

/// Split-KV online-softmax decode attention over FP8 E4M3 KV cache, matching
/// `fused_full_attn_decode_fp8_d256` + `full_attn_splitkv_reduce_d256` in `qwen4_sm120.cu`.
pub fn fp8_kv_decode_splitk_attention(
    params: &Fp8KvAttnParams,
    num_splits: usize,
    io: &mut Fp8KvAttnIo<'_>,
) -> Result<()> {
    if num_splits == 0 {
        return Err(KernelError::InvalidArgument(
            "num_splits must be >= 1".to_string(),
        ));
    }
    let gqa_group = validate_fp8_kv_attn(params, io)?;
    let hd = params.head_dim;
    let nkvh = params.num_kv_heads;
    let nqh = params.num_q_heads;

    let mut split_m = vec![f32::NEG_INFINITY; num_splits];
    let mut split_l = vec![0.0f32; num_splits];
    let mut split_o = vec![0.0f32; num_splits * hd];

    for t in 0..params.num_tokens {
        let pos = params.start_pos + t;
        let total_kv = pos + 1;
        for qh in 0..nqh {
            let kvh = qh / gqa_group;
            let q_off = (t * nqh + qh) * hd;
            let q_head = &io.q[q_off..q_off + hd];

            for split_id in 0..num_splits {
                let kp_start = (total_kv * split_id) / num_splits;
                let kp_end = (total_kv * (split_id + 1)) / num_splits;
                let o_slice = &mut split_o[split_id * hd..(split_id + 1) * hd];
                o_slice.fill(0.0);

                let mut m_max = f32::NEG_INFINITY;
                let mut l_sum = 0.0f32;
                for kp in kp_start..kp_end {
                    let k_off = (kp * nkvh + kvh) * hd;
                    let k_sc = io.k_scales[kp * nkvh + kvh];
                    let k_slice = &io.k_cache_fp8[k_off..k_off + hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_head[d] * decode_fp8_e4m3(k_slice[d]);
                    }
                    let score = dot * k_sc * params.scale;

                    let new_max = m_max.max(score);
                    let exp_old = if m_max.is_finite() {
                        (m_max - new_max).exp()
                    } else {
                        0.0
                    };
                    let exp_cur = (score - new_max).exp();
                    let ev = exp_cur * io.v_scales[kp * nkvh + kvh];

                    let v_slice = &io.v_cache_fp8[k_off..k_off + hd];
                    for d in 0..hd {
                        o_slice[d] = o_slice[d] * exp_old + ev * decode_fp8_e4m3(v_slice[d]);
                    }
                    l_sum = l_sum * exp_old + exp_cur;
                    m_max = new_max;
                }
                split_m[split_id] = m_max;
                split_l[split_id] = l_sum;
            }

            // Merge split online-softmax states across all `num_splits`.
            let g_max = split_m
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut g_l = 0.0f32;
            let out_head = &mut io.out[q_off..q_off + hd];
            out_head.fill(0.0);

            for split_id in 0..num_splits {
                if split_l[split_id] > 0.0 {
                    let scale_s = (split_m[split_id] - g_max).exp();
                    g_l += split_l[split_id] * scale_s;
                    let o_slice = &split_o[split_id * hd..(split_id + 1) * hd];
                    for d in 0..hd {
                        out_head[d] += o_slice[d] * scale_s;
                    }
                }
            }

            let inv_l = 1.0 / g_l.max(1e-6);
            if let Some(gate) = io.gate {
                let g_head = &gate[q_off..q_off + hd];
                for d in 0..hd {
                    let sig = 1.0 / (1.0 + (-g_head[d]).exp());
                    out_head[d] = (out_head[d] * inv_l) * sig;
                }
            } else {
                for val in out_head.iter_mut() {
                    *val *= inv_l;
                }
            }
        }
    }
    Ok(())
}

/// Exact single-pass NVFP4 E2M1 block-16 GEMV (`Y = W * X`), matching `gemv_nvfp4_b1_2row_sm120`
/// and `gemv_nvfp4_lmhead_b1_sm120`.
pub fn nvfp4_gemv(x: &[f32], w: &Nvfp4WeightView<'_>, out: &mut [f32]) -> Result<()> {
    nvfp4_gemv_splitk(x, w, 1, out)
}

/// Split-K NVFP4 E2M1 block-16 GEMV (`Y = sum_s partial_s`), matching `gemv_nvfp4_b1_sm120_splitk`.
pub fn nvfp4_gemv_splitk(
    x: &[f32],
    w: &Nvfp4WeightView<'_>,
    split_k: usize,
    out: &mut [f32],
) -> Result<()> {
    if split_k == 0 {
        return Err(KernelError::InvalidArgument(
            "split_k must be >= 1".to_string(),
        ));
    }
    w.validate("nvfp4_gemv_splitk")?;
    check_len("x", w.cols, x.len())?;
    check_len("out", w.rows, out.len())?;

    let groups = w.cols / NVFP4_GROUP_SIZE;
    let bytes_per_row = w.cols / 2;

    for (r, out_slot) in out.iter_mut().enumerate().take(w.rows) {
        let packed = &w.packed_weights[r * bytes_per_row..(r + 1) * bytes_per_row];
        let scales = &w.block_scales[r * groups..(r + 1) * groups];

        let mut total = 0.0f32;
        for s in 0..split_k {
            let g_start = (groups * s) / split_k;
            let g_end = (groups * (s + 1)) / split_k;
            let mut split_acc = 0.0f32;
            for g in g_start..g_end {
                let sc = decode_fp8_e4m3(scales[g]);
                let x_block = &x[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
                let byte_base = g * (NVFP4_GROUP_SIZE / 2);
                let mut g_sum = 0.0f32;
                for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                    let b = packed[byte_base + pair];
                    g_sum += decode_nvfp4_e2m1(b & 0x0F) * x_block[pair * 2]
                        + decode_nvfp4_e2m1((b >> 4) & 0x0F) * x_block[pair * 2 + 1];
                }
                split_acc += g_sum * sc;
            }
            total += split_acc * w.tensor_scale;
        }
        *out_slot = total;
    }
    Ok(())
}

/// Parameters for Qwen3-VL ViT bidirectional 2D-RoPE FlashAttention (`vit_2d_rope_attn_bf16_sm120`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vit2dRopeAttnParams {
    pub num_tokens: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub block_k: usize,
}

impl Vit2dRopeAttnParams {
    pub fn qwen3_vl(num_tokens: usize) -> Self {
        Self {
            num_tokens,
            num_heads: 16,
            head_dim: 72,
            block_k: 32,
        }
    }
}

fn validate_vit_2d_rope_attn(
    params: &Vit2dRopeAttnParams,
    qkv: &[f32],
    cos_tbl: &[f32],
    sin_tbl: &[f32],
    cu_seqlens: &[usize],
    attn_out: &[f32],
) -> Result<()> {
    if params.num_heads == 0
        || params.head_dim == 0
        || !params.head_dim.is_multiple_of(2)
        || params.block_k == 0
    {
        return Err(KernelError::InvalidArgument(
            "invalid ViT 2D-RoPE attention parameters".to_string(),
        ));
    }
    let embed = params.num_heads * params.head_dim;
    let half_d = params.head_dim / 2;
    check_len("qkv", params.num_tokens * 3 * embed, qkv.len())?;
    check_len("cos_tbl", params.num_tokens * half_d, cos_tbl.len())?;
    check_len("sin_tbl", params.num_tokens * half_d, sin_tbl.len())?;
    check_len("attn_out", params.num_tokens * embed, attn_out.len())?;
    if cu_seqlens.len() < 2
        || cu_seqlens[0] != 0
        || cu_seqlens[cu_seqlens.len() - 1] != params.num_tokens
    {
        return Err(KernelError::InvalidArgument(
            "cu_seqlens must start at 0, end at num_tokens, and have at least 2 entries"
                .to_string(),
        ));
    }
    for win in cu_seqlens.windows(2) {
        if win[0] > win[1] {
            return Err(KernelError::InvalidArgument(
                "cu_seqlens must be monotonically non-decreasing".to_string(),
            ));
        }
    }
    Ok(())
}

/// Exact FP32 reference for Qwen3-VL ViT 2D-RoPE bidirectional attention (`vit_2d_rope_attn_f32`).
pub fn vit_2d_rope_attn_f32_ref(
    params: &Vit2dRopeAttnParams,
    qkv: &[f32],
    cos_tbl: &[f32],
    sin_tbl: &[f32],
    cu_seqlens: &[usize],
    attn_out: &mut [f32],
) -> Result<()> {
    validate_vit_2d_rope_attn(params, qkv, cos_tbl, sin_tbl, cu_seqlens, attn_out)?;
    let h = params.num_heads;
    let d = params.head_dim;
    let half = d / 2;
    let embed = h * d;
    let qkv_stride = 3 * embed;
    let scale = 1.0 / (d as f32).sqrt();

    let mut q_rot = vec![0.0f32; d];
    let mut o_acc = vec![0.0f32; d];

    for seg in cu_seqlens.windows(2) {
        let seg_start = seg[0];
        let seg_end = seg[1];
        for head in 0..h {
            for q_tok in seg_start..seg_end {
                let q_base = q_tok * qkv_stride + head * d;
                let qc_base = q_tok * half;
                for p in 0..half {
                    let q0 = qkv[q_base + p];
                    let q1 = qkv[q_base + p + half];
                    let c = cos_tbl[qc_base + p];
                    let s = sin_tbl[qc_base + p];
                    q_rot[p] = (q0 * c - q1 * s) * scale;
                    q_rot[p + half] = (q1 * c + q0 * s) * scale;
                }

                let mut m_max = f32::NEG_INFINITY;
                let mut l_sum = 0.0f32;
                o_acc.fill(0.0);

                for kt in seg_start..seg_end {
                    let k_base = kt * qkv_stride + embed + head * d;
                    let v_base = kt * qkv_stride + 2 * embed + head * d;
                    let kc_base = kt * half;

                    let mut dot = 0.0f32;
                    for p in 0..half {
                        let k0 = qkv[k_base + p];
                        let k1 = qkv[k_base + p + half];
                        let c = cos_tbl[kc_base + p];
                        let s = sin_tbl[kc_base + p];
                        let rk0 = k0 * c - k1 * s;
                        let rk1 = k1 * c + k0 * s;
                        dot += q_rot[p] * rk0 + q_rot[p + half] * rk1;
                    }

                    let new_max = m_max.max(dot);
                    let exp_old = if m_max.is_finite() {
                        (m_max - new_max).exp()
                    } else {
                        0.0
                    };
                    let exp_cur = (dot - new_max).exp();

                    for dim in 0..d {
                        o_acc[dim] = o_acc[dim] * exp_old + exp_cur * qkv[v_base + dim];
                    }
                    l_sum = l_sum * exp_old + exp_cur;
                    m_max = new_max;
                }

                let inv_l = 1.0 / l_sum.max(1e-6);
                let out_base = q_tok * embed + head * d;
                for dim in 0..d {
                    attn_out[out_base + dim] = o_acc[dim] * inv_l;
                }
            }
        }
    }
    Ok(())
}

/// BF16 tiled ViT 2D-RoPE FlashAttention CPU reference (`BLOCK_K = 32` shared-memory tiles,
/// BF16 Q/K/V quantization with FP32 online-softmax accumulation), matching
/// `vit_2d_rope_attn_bf16_sm120` in `qwen4_sm120.cu`.
pub fn vit_2d_rope_attn_bf16_tiled(
    params: &Vit2dRopeAttnParams,
    qkv: &[f32],
    cos_tbl: &[f32],
    sin_tbl: &[f32],
    cu_seqlens: &[usize],
    attn_out: &mut [f32],
) -> Result<()> {
    validate_vit_2d_rope_attn(params, qkv, cos_tbl, sin_tbl, cu_seqlens, attn_out)?;
    let h = params.num_heads;
    let d = params.head_dim;
    let half = d / 2;
    let embed = h * d;
    let qkv_stride = 3 * embed;
    let scale = 1.0 / (d as f32).sqrt();
    let bk = params.block_k;

    let mut q_bf = vec![bf16::ZERO; d];
    let mut k_tile = vec![bf16::ZERO; bk * d];
    let mut v_tile = vec![bf16::ZERO; bk * d];
    let mut o_acc = vec![0.0f32; d];

    for seg in cu_seqlens.windows(2) {
        let seg_start = seg[0];
        let seg_end = seg[1];
        for head in 0..h {
            for q_tok in seg_start..seg_end {
                let q_base = q_tok * qkv_stride + head * d;
                let qc_base = q_tok * half;
                for p in 0..half {
                    let q0 = qkv[q_base + p];
                    let q1 = qkv[q_base + p + half];
                    let c = cos_tbl[qc_base + p];
                    let s = sin_tbl[qc_base + p];
                    q_bf[p] = bf16::from_f32((q0 * c - q1 * s) * scale);
                    q_bf[p + half] = bf16::from_f32((q1 * c + q0 * s) * scale);
                }

                let mut m_max = f32::NEG_INFINITY;
                let mut l_sum = 0.0f32;
                o_acc.fill(0.0);

                let mut tile_start = seg_start;
                while tile_start < seg_end {
                    let tile_len = (seg_end - tile_start).min(bk);
                    for kl in 0..tile_len {
                        let kt = tile_start + kl;
                        let k_base = kt * qkv_stride + embed + head * d;
                        let v_base = kt * qkv_stride + 2 * embed + head * d;
                        let kc_base = kt * half;
                        let k_dst = &mut k_tile[kl * d..(kl + 1) * d];
                        let v_dst = &mut v_tile[kl * d..(kl + 1) * d];
                        for p in 0..half {
                            let k0 = qkv[k_base + p];
                            let k1 = qkv[k_base + p + half];
                            let c = cos_tbl[kc_base + p];
                            let s = sin_tbl[kc_base + p];
                            k_dst[p] = bf16::from_f32(k0 * c - k1 * s);
                            k_dst[p + half] = bf16::from_f32(k1 * c + k0 * s);
                            v_dst[p] = bf16::from_f32(qkv[v_base + p]);
                            v_dst[p + half] = bf16::from_f32(qkv[v_base + p + half]);
                        }
                    }

                    for kl in 0..tile_len {
                        let k_row = &k_tile[kl * d..(kl + 1) * d];
                        let v_row = &v_tile[kl * d..(kl + 1) * d];
                        // Mirrors Blackwell BF16x2 pair multiply + FP32 warp reduction.
                        let mut dot = 0.0f32;
                        for p in 0..half {
                            let p_lo = bf16::from_f32(q_bf[p].to_f32() * k_row[p].to_f32());
                            let p_hi =
                                bf16::from_f32(q_bf[p + half].to_f32() * k_row[p + half].to_f32());
                            dot += p_lo.to_f32() + p_hi.to_f32();
                        }

                        let new_max = m_max.max(dot);
                        let exp_old = if m_max.is_finite() {
                            (m_max - new_max).exp()
                        } else {
                            0.0
                        };
                        let exp_cur = (dot - new_max).exp();
                        for dim in 0..d {
                            o_acc[dim] = o_acc[dim] * exp_old + exp_cur * v_row[dim].to_f32();
                        }
                        l_sum = l_sum * exp_old + exp_cur;
                        m_max = new_max;
                    }
                    tile_start += bk;
                }

                let inv_l = 1.0 / l_sum.max(1e-6);
                let out_base = q_tok * embed + head * d;
                for dim in 0..d {
                    attn_out[out_base + dim] = o_acc[dim] * inv_l;
                }
            }
        }
    }
    Ok(())
}

/// Dequantize raw FP8 E4M3 n-gram Engram rows into FP32 using `weight_scale`, matching
/// `dequant_fp8_engram_to_f32` in `qwen4_sm120.cu`.
pub fn dequant_fp8_engram_to_f32(
    src_fp8: &[u8],
    weight_scale: f32,
    dst: &mut [f32],
) -> Result<()> {
    check_len("dst", src_fp8.len(), dst.len())?;
    for (out, &byte) in dst.iter_mut().zip(src_fp8.iter()) {
        *out = decode_fp8_e4m3(byte) * weight_scale;
    }
    Ok(())
}

/// Exact NVIDIA Blackwell cuBLASLt `VEC16_UE4M3` (`128 x 4` swizzled `32 x 4 x 4`) byte offset
/// for a block-16 scale factor at `(row, k_block)`.
#[inline]
pub fn cublaslt_nvfp4_scale_swizzle_offset(
    row: usize,
    k_block: usize,
    k_blocks_padded: usize,
) -> usize {
    let num_k_tiles = k_blocks_padded / 4;
    let tile_m = row / 128;
    let tile_k = k_block / 4;
    let m_sub = (row % 128) / 32;
    let m_inner = row % 32;
    let k_inner = k_block % 4;
    (tile_m * num_k_tiles + tile_k) * 512 + m_inner * 16 + m_sub * 4 + k_inner
}

/// Result of quantizing FP32 prefill activations `[rows, cols]` into cuBLASLt block-16 NVFP4
/// packed nibbles + `128 x 4` swizzled FP8 E4M3 block scales.
#[derive(Debug, Clone)]
pub struct QuantizedNvfp4Activations {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub padded_k_blocks: usize,
    pub packed_data: Vec<u8>,
    pub swizzled_scales: Vec<u8>,
    pub tensor_scale: f32,
}

/// Quantize FP32 prefill activations `[rows, cols]` to packed NVFP4 E2M1 `[rows, cols / 2]` and
/// `128 x 4` swizzled FP8 E4M3 block-16 scales `[pad128(rows), pad4(cols / 16)]`, matching
/// `quantize_f32_to_nvfp4_block16_swizzled` in `qwen4_sm120.cu`.
pub fn quantize_f32_to_nvfp4_block16_swizzled(
    rows: usize,
    cols: usize,
    data: &[f32],
    tensor_scale: f32,
) -> Result<QuantizedNvfp4Activations> {
    if rows == 0
        || cols == 0
        || !cols.is_multiple_of(NVFP4_GROUP_SIZE)
        || !tensor_scale.is_finite()
        || tensor_scale <= 0.0
    {
        return Err(KernelError::InvalidArgument(format!(
            "invalid NVFP4 activation shape ({rows}x{cols}) or tensor_scale ({tensor_scale})"
        )));
    }
    check_len("data", rows * cols, data.len())?;

    let k_blocks = cols / NVFP4_GROUP_SIZE;
    let padded_rows = rows.div_ceil(128) * 128;
    let padded_k_blocks = k_blocks.div_ceil(4) * 4;
    let mut packed_data = vec![0u8; rows * (cols / 2)];
    let mut swizzled_scales = vec![0u8; padded_rows * padded_k_blocks];

    for r in 0..rows {
        let row_in = &data[r * cols..(r + 1) * cols];
        let row_packed = &mut packed_data[r * (cols / 2)..(r + 1) * (cols / 2)];
        for kb in 0..k_blocks {
            let block = &row_in[kb * NVFP4_GROUP_SIZE..(kb + 1) * NVFP4_GROUP_SIZE];
            let block_max = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let raw_scale = (block_max / 6.0) / tensor_scale;
            let fp8_scale = encode_fp8_e4m3(raw_scale.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX));
            let swizzle_off = cublaslt_nvfp4_scale_swizzle_offset(r, kb, padded_k_blocks);
            swizzled_scales[swizzle_off] = fp8_scale;

            let eff_scale = decode_fp8_e4m3(fp8_scale) * tensor_scale;
            let inv_scale = if eff_scale > SUBNORMAL_SCALE_FLOOR {
                1.0 / eff_scale
            } else {
                0.0
            };
            let byte_base = kb * (NVFP4_GROUP_SIZE / 2);
            for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                let lo = encode_nvfp4_e2m1(block[pair * 2] * inv_scale);
                let hi = encode_nvfp4_e2m1(block[pair * 2 + 1] * inv_scale);
                row_packed[byte_base + pair] = (lo & 0x0F) | ((hi & 0x0F) << 4);
            }
        }
    }

    Ok(QuantizedNvfp4Activations {
        rows,
        cols,
        padded_rows,
        padded_k_blocks,
        packed_data,
        swizzled_scales,
        tensor_scale,
    })
}

/// Two-stage batched vocabulary argmax CPU reference matching `gpu_argmax_batch_vocab`
/// (`grid = (num_blocks_per_row, B, 1)` with vectorized 4-wide loads) followed by
/// `gpu_argmax_batch_vocab_reduce` (`grid = (B, 1, 1)`).
///
/// Ties deterministically select the lowest token index.
pub fn gpu_argmax_batch_vocab_ref(
    logits: &[f32],
    vocab_size: usize,
    batch_size: usize,
    num_blocks_per_row: usize,
) -> Result<(Vec<i32>, Vec<f32>)> {
    if vocab_size == 0 || num_blocks_per_row == 0 {
        return Err(KernelError::InvalidArgument(
            "vocab_size and num_blocks_per_row must be non-zero".to_string(),
        ));
    }
    let expected = batch_size
        .checked_mul(vocab_size)
        .ok_or_else(|| KernelError::InvalidArgument("batch_size * vocab_size overflow".into()))?;
    check_len("logits", expected, logits.len())?;

    let mut out_ids = vec![0i32; batch_size];
    let mut out_vals = vec![f32::NEG_INFINITY; batch_size];
    let mut partial_vals = vec![f32::NEG_INFINITY; num_blocks_per_row];
    let mut partial_ids = vec![0i32; num_blocks_per_row];

    let vec_count = vocab_size / 4;
    let tail_start = vec_count * 4;

    for b in 0..batch_size {
        let row = &logits[b * vocab_size..(b + 1) * vocab_size];

        // Stage 1: `num_blocks_per_row` blocks scanning 4-wide chunks in parallel.
        for blk in 0..num_blocks_per_row {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0i32;
            let mut v4 = blk;
            while v4 < vec_count {
                let base = v4 * 4;
                for lane in 0..4 {
                    let idx = (base + lane) as i32;
                    let val = row[base + lane];
                    if val > best_v || (val == best_v && idx < best_i) {
                        best_v = val;
                        best_i = idx;
                    }
                }
                v4 += num_blocks_per_row;
            }
            if blk == 0 {
                for (offset, &val) in row[tail_start..vocab_size].iter().enumerate() {
                    let idx = (tail_start + offset) as i32;
                    if val > best_v || (val == best_v && idx < best_i) {
                        best_v = val;
                        best_i = idx;
                    }
                }
            }
            partial_vals[blk] = best_v;
            partial_ids[blk] = best_i;
        }

        // Stage 2: single-block reduction across `num_blocks_per_row` partials.
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = i32::MAX;
        for blk in 0..num_blocks_per_row {
            let val = partial_vals[blk];
            let id = partial_ids[blk];
            if val > best_v || (val == best_v && id < best_i) {
                best_v = val;
                best_i = id;
            }
        }
        out_ids[b] = best_i;
        out_vals[b] = best_v;
    }

    Ok((out_ids, out_vals))
}

/// Lossless MTP greedy speculative verification CPU reference matching `gpu_mtp_greedy_verify`.
///
/// Compares `draft_ids[0..k_drafts]` against `target_argmax_ids[0..k_drafts]`, returning all
/// accepted draft tokens plus either the first mismatch's correction token or the bonus token
/// `target_argmax_ids[k_drafts]` (`1 <= num_accepted <= k_drafts + 1`).
pub fn gpu_mtp_greedy_verify_ref(
    target_argmax_ids: &[i32],
    draft_ids: &[i32],
) -> Result<(Vec<i32>, usize)> {
    let k_drafts = draft_ids.len();
    check_len("target_argmax_ids", k_drafts + 1, target_argmax_ids.len())?;

    let mut accepted = Vec::with_capacity(k_drafts + 1);
    for i in 0..k_drafts {
        let tgt = target_argmax_ids[i];
        accepted.push(tgt);
        if draft_ids[i] != tgt {
            let count = accepted.len();
            return Ok((accepted, count));
        }
    }
    accepted.push(target_argmax_ids[k_drafts]);
    let count = accepted.len();
    Ok((accepted, count))
}

/// Input/output slices for the `sm_120a` 256-block state-resident Gated DeltaNet prefill kernel
/// (`fused_linear_attn_prefill_sm120_d128`).
pub struct GdnSm120PrefillIo<'a> {
    pub qkv: &'a [f32],
    pub a_proj: &'a [f32],
    pub b_proj: &'a [f32],
    pub a_log: &'a [bf16],
    pub dt_bias: &'a [bf16],
    pub ssm_state_bf16: &'a mut [bf16],
    pub raw_out: &'a mut [f32],
}

/// State-resident tiled Gated DeltaNet prefill CPU reference matching
/// `fused_linear_attn_prefill_sm120_d128` (`grid = (32, 8, 1)` = 256 blocks, each owning 16
/// contiguous `dv` columns loaded once via 128-bit `uint4`, updated across all `num_tokens` on
/// chip, and stored back to BF16 once at the end).
pub fn fused_linear_attn_prefill_sm120_d128_ref(
    num_tokens: usize,
    io: &mut GdnSm120PrefillIo<'_>,
) -> Result<()> {
    let nk = LINEAR_NUM_KEY_HEADS; // 16
    let nv = LINEAR_NUM_VALUE_HEADS; // 32
    let dk = LINEAR_KEY_HEAD_DIM; // 128
    let dv = LINEAR_VALUE_HEAD_DIM; // 128
    let qkv_stride = nk * dk + nk * dk + nv * dv; // 8192

    check_len("qkv", num_tokens * qkv_stride, io.qkv.len())?;
    check_len("a_proj", num_tokens * nv, io.a_proj.len())?;
    check_len("b_proj", num_tokens * nv, io.b_proj.len())?;
    check_len("a_log", nv, io.a_log.len())?;
    check_len("dt_bias", nv, io.dt_bias.len())?;
    check_len("ssm_state_bf16", nv * dk * dv, io.ssm_state_bf16.len())?;
    check_len("raw_out", num_tokens * nv * dv, io.raw_out.len())?;

    let q_scale = 1.0f32 / (dk as f32).sqrt();
    let tiles_per_head = dv / 16; // 8 column tiles of 16 contiguous dv columns each

    let mut tile_state = vec![0.0f32; dk * 16];
    let mut q_norm = [0.0f32; 128];
    let mut k_norm = [0.0f32; 128];
    let mut pred_v = [0.0f32; 16];
    let mut delta = [0.0f32; 16];
    let mut y_tile = [0.0f32; 16];

    for vh in 0..nv {
        let kh = vh >> 1;
        let a_exp = -io.a_log[vh].to_f32().exp();
        let dt_b = io.dt_bias[vh].to_f32();
        let head_state_base = vh * dk * dv;

        for tile in 0..tiles_per_head {
            let dv_base = tile * 16;

            // Load [128, 16] BF16 state tile ONCE (mirrors 256-block uint4 coalesced load).
            for ki in 0..dk {
                let src_row = head_state_base + ki * dv + dv_base;
                for c in 0..16 {
                    tile_state[ki * 16 + c] = io.ssm_state_bf16[src_row + c].to_f32();
                }
            }

            // Process all `num_tokens` entirely on-chip with zero state writebacks per token.
            for t in 0..num_tokens {
                let qkv_t = &io.qkv[t * qkv_stride..(t + 1) * qkv_stride];
                let q_src = &qkv_t[kh * dk..(kh + 1) * dk];
                let k_src = &qkv_t[2048 + kh * dk..2048 + (kh + 1) * dk];

                let mut q_sq = 0.0f32;
                let mut k_sq = 0.0f32;
                for ki in 0..dk {
                    q_sq += q_src[ki] * q_src[ki];
                    k_sq += k_src[ki] * k_src[ki];
                }
                let q_inv = (1.0f32 / (q_sq + 1e-6f32).sqrt()) * q_scale;
                let k_inv = 1.0f32 / (k_sq + 1e-6f32).sqrt();
                for ki in 0..dk {
                    q_norm[ki] = q_src[ki] * q_inv;
                    k_norm[ki] = k_src[ki] * k_inv;
                }

                let x_a = io.a_proj[t * nv + vh] + dt_b;
                let sp = if x_a > 20.0 { x_a } else { x_a.exp().ln_1p() };
                let decay = (a_exp * sp).exp();
                let beta = 1.0f32 / (1.0f32 + (-io.b_proj[t * nv + vh]).exp());

                pred_v.fill(0.0);
                for (ki, &k_val) in k_norm.iter().enumerate() {
                    let row = &mut tile_state[ki * 16..(ki + 1) * 16];
                    for c in 0..16 {
                        let s_dec = row[c] * decay;
                        row[c] = s_dec;
                        pred_v[c] += s_dec * k_val;
                    }
                }

                let v_tile = &qkv_t[4096 + vh * dv + dv_base..4096 + vh * dv + dv_base + 16];
                for c in 0..16 {
                    delta[c] = beta * (v_tile[c] - pred_v[c]);
                }

                y_tile.fill(0.0);
                for ki in 0..dk {
                    let k_val = k_norm[ki];
                    let q_val = q_norm[ki];
                    let row = &mut tile_state[ki * 16..(ki + 1) * 16];
                    for c in 0..16 {
                        let s_new = row[c] + k_val * delta[c];
                        row[c] = s_new;
                        y_tile[c] += s_new * q_val;
                    }
                }

                let out_base = t * (nv * dv) + vh * dv + dv_base;
                io.raw_out[out_base..out_base + 16].copy_from_slice(&y_tile);
            }

            // Store final updated [128, 16] tile back to BF16 ONCE.
            for ki in 0..dk {
                let dst_row = head_state_base + ki * dv + dv_base;
                for c in 0..16 {
                    io.ssm_state_bf16[dst_row + c] = bf16::from_f32(tile_state[ki * 16 + c]);
                }
            }
        }
    }

    Ok(())
}

/// Companion per-head RMSNorm (non-shifted `norm_w`) + `sigmoid(z)` finalize CPU reference
/// matching `gdn_rmsnorm_silu_gate_d128` in `qwen4_sm120.cu` and `fused_linear_attn_smem_d128`
/// line 673 in `qwen4_sm121.cu`.
pub fn gdn_rmsnorm_silu_gate_d128_ref(
    raw_out: &[f32],
    z: &[f32],
    norm_w: &[bf16],
    out: &mut [f32],
    num_tokens: usize,
) -> Result<()> {
    let nv = LINEAR_NUM_VALUE_HEADS; // 32
    let dv = LINEAR_VALUE_HEAD_DIM; // 128
    let total = num_tokens * nv * dv;

    check_len("raw_out", total, raw_out.len())?;
    check_len("z", total, z.len())?;
    check_len("norm_w", dv, norm_w.len())?;
    check_len("out", total, out.len())?;

    for t in 0..num_tokens {
        for vh in 0..nv {
            let base = (t * nv + vh) * dv;
            let mut sum_sq = 0.0f32;
            for d in 0..dv {
                let y = raw_out[base + d];
                sum_sq += y * y;
            }
            let inv_rms = 1.0f32 / (sum_sq / (dv as f32) + 1e-6f32).sqrt();
            for d in 0..dv {
                let sig_z = 1.0f32 / (1.0f32 + (-z[base + d]).exp());
                out[base + d] = raw_out[base + d] * inv_rms * norm_w[d].to_f32() * sig_z;
            }
        }
    }
    Ok(())
}

/// Parallel warp+block Top-8 MoE router CPU reference matching `moe_router_top8_256_fast`
/// in `qwen4_sm120.cu` and `moe_router_top8_256` in `qwen4_sm121.cu`:
/// softmax over all 256 experts -> 8 iterations of parallel argmax (lowest index wins ties)
/// -> renormalize top-8 weights to sum to 1.0.
pub fn moe_router_top8_256_fast_ref(
    logits: &[f32],
    num_tokens: usize,
) -> Result<(Vec<i32>, Vec<f32>)> {
    const NUM_EXPERTS: usize = 256;
    const TOP_K: usize = 8;
    check_len("logits", num_tokens * NUM_EXPERTS, logits.len())?;

    let mut top_idx = vec![0i32; num_tokens * TOP_K];
    let mut top_weights = vec![0.0f32; num_tokens * TOP_K];

    for b in 0..num_tokens {
        let row = &logits[b * NUM_EXPERTS..(b + 1) * NUM_EXPERTS];
        let max_val = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        let mut probs = [0.0f32; NUM_EXPERTS];
        let mut sum = 0.0f32;
        for (dst, &v) in probs.iter_mut().zip(row.iter()) {
            let p = (v - max_val).exp();
            *dst = p;
            sum += p;
        }
        let inv_sum = 1.0f32 / sum.max(1e-12);
        for p in &mut probs {
            *p *= inv_sum;
        }

        let mut sel_i = [0i32; TOP_K];
        let mut sel_v = [0.0f32; TOP_K];
        let mut norm_sum = 0.0f32;

        // Mirrors 8 iterations of 8-warp parallel argmax with lowest-index tie-breaking.
        for k in 0..TOP_K {
            let mut warp_v = [-2.0f32; 8];
            let mut warp_i = [i32::MAX; 8];
            for w in 0..8 {
                let mut bv = -2.0f32;
                let mut bi = i32::MAX;
                for lane in 0..32 {
                    let e = (w * 32 + lane) as i32;
                    let val = probs[e as usize];
                    if val > bv || (val == bv && e < bi) {
                        bv = val;
                        bi = e;
                    }
                }
                warp_v[w] = bv;
                warp_i[w] = bi;
            }

            let mut best_v = -2.0f32;
            let mut best_i = i32::MAX;
            for w in 0..8 {
                let val = warp_v[w];
                let idx = warp_i[w];
                if val > best_v || (val == best_v && idx < best_i) {
                    best_v = val;
                    best_i = idx;
                }
            }

            sel_i[k] = best_i;
            sel_v[k] = best_v;
            norm_sum += best_v;
            probs[best_i as usize] = -2.0;
        }

        let inv = 1.0f32 / norm_sum.max(1e-12);
        for k in 0..TOP_K {
            top_idx[b * TOP_K + k] = sel_i[k];
            top_weights[b * TOP_K + k] = sel_v[k] * inv;
        }
    }

    Ok((top_idx, top_weights))
}

/// Fused Hyper-Connections Grouped Gemma RMSNorm (`[4, 2048]`, per-stream `hc_norm_w[s*2048 + i]`
/// with `1.0 + w`) + `hc.down` (`[256, 8192]` NVFP4) CPU reference matching
/// `fused_hc_norm_down_nvfp4_b1` in `qwen4_sm120.cu`.
///
/// Writes exact FP32 normalized activations to `hc_normed_out[8192]` and raw NVFP4 dot products
/// (evaluated via FP16 SMEM-staged activations) to `hc_low_out[256]`.
pub fn fused_hc_norm_down_nvfp4_b1_ref(
    hc_streams: &[f32],
    hc_norm_w: &[bf16],
    down_proj: &Nvfp4WeightView<'_>,
    eps: f32,
    hc_normed_out: &mut [f32],
    hc_low_out: &mut [f32],
) -> Result<()> {
    const TOTAL_DIM: usize = HC_COUNT * HIDDEN_SIZE; // 8192
    const LOW_RANK: usize = 256;

    down_proj.validate("hc_down_proj")?;
    if down_proj.rows != LOW_RANK || down_proj.cols != TOTAL_DIM {
        return Err(KernelError::InvalidArgument(format!(
            "hc_down_proj must be [{LOW_RANK}, {TOTAL_DIM}], got [{}, {}]",
            down_proj.rows, down_proj.cols
        )));
    }
    check_len("hc_streams", TOTAL_DIM, hc_streams.len())?;
    check_len("hc_norm_w", TOTAL_DIM, hc_norm_w.len())?;
    check_len("hc_normed_out", TOTAL_DIM, hc_normed_out.len())?;
    check_len("hc_low_out", LOW_RANK, hc_low_out.len())?;

    // Phase 1: Per-stream Gemma RMSNorm + FP16 staging (mirrors 16 KiB `s_normed_h[8192]` SMEM).
    let mut normed_f16 = vec![f16::ZERO; TOTAL_DIM];
    for s in 0..HC_COUNT {
        let base = s * HIDDEN_SIZE;
        let sq: f32 = hc_streams[base..base + HIDDEN_SIZE]
            .iter()
            .map(|&v| v * v)
            .sum();
        let inv = 1.0f32 / (sq / (HIDDEN_SIZE as f32) + eps).sqrt();
        for i in 0..HIDDEN_SIZE {
            let g = 1.0f32 + hc_norm_w[base + i].to_f32();
            let val = hc_streams[base + i] * inv * g;
            hc_normed_out[base + i] = val;
            normed_f16[base + i] = f16::from_f32(val);
        }
    }

    // Phase 2: NVFP4 block-16 dot product against FP16-staged activations.
    let groups = TOTAL_DIM / NVFP4_GROUP_SIZE;
    let bytes_per_row = TOTAL_DIM / 2;
    for (row, out_slot) in hc_low_out.iter_mut().enumerate() {
        let w_row = &down_proj.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
        let s_row = &down_proj.block_scales[row * groups..(row + 1) * groups];
        let mut acc = 0.0f32;
        for g in 0..groups {
            let sc = decode_fp8_e4m3(s_row[g]);
            let x_blk = &normed_f16[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
            let byte_base = g * (NVFP4_GROUP_SIZE / 2);
            let mut acc_lo = f16::ZERO;
            let mut acc_hi = f16::ZERO;
            for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                let b = w_row[byte_base + pair];
                let w0 = f16::from_f32(decode_nvfp4_e2m1(b & 0x0F));
                let w1 = f16::from_f32(decode_nvfp4_e2m1(b >> 4));
                acc_lo = f16::from_f32(w0.to_f32().mul_add(x_blk[pair * 2].to_f32(), acc_lo.to_f32()));
                acc_hi = f16::from_f32(w1.to_f32().mul_add(x_blk[pair * 2 + 1].to_f32(), acc_hi.to_f32()));
            }
            acc = (acc_lo.to_f32() + acc_hi.to_f32()).mul_add(sc, acc);
        }
        *out_slot = acc * down_proj.tensor_scale;
    }

    Ok(())
}

/// Fused Hyper-Connections `hc.inject` (`[4, 8192]` BF16) + `hc_combine` (`[4, 2048]`) CPU
/// reference matching `fused_hc_inject_combine_bf16_b1` in `qwen4_sm120.cu`:
///   `scale[s] = 2.0 * sigmoid(dot(inject_w[s], hc_normed) * 0.25)`
///   `hc_streams[s, col] += scale[s] * block_out[col]`
pub fn fused_hc_inject_combine_bf16_b1_ref(
    inject_w: &[bf16],
    hc_normed: &[f32],
    block_out: &[f32],
    hc_streams: &mut [f32],
) -> Result<()> {
    const TOTAL_DIM: usize = HC_COUNT * HIDDEN_SIZE; // 8192
    check_len("inject_w", HC_COUNT * TOTAL_DIM, inject_w.len())?;
    check_len("hc_normed", TOTAL_DIM, hc_normed.len())?;
    check_len("block_out", HIDDEN_SIZE, block_out.len())?;
    check_len("hc_streams", TOTAL_DIM, hc_streams.len())?;

    for s in 0..HC_COUNT {
        let w_row = &inject_w[s * TOTAL_DIM..(s + 1) * TOTAL_DIM];
        let mut dot = 0.0f32;
        for (&w, &x) in w_row.iter().zip(hc_normed.iter()) {
            dot = w.to_f32().mul_add(x, dot);
        }
        let scale = 2.0f32 / (1.0f32 + (-(dot * 0.25f32)).exp());
        let stream_slice = &mut hc_streams[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE];
        for (dst, &bo) in stream_slice.iter_mut().zip(block_out.iter()) {
            *dst = bo.mul_add(scale, *dst);
        }
    }

    Ok(())
}

/// Batched pre-converted FP16-activation NVFP4 GEMV (`B = 1..=4`, e.g. MTP verify & `lm_head`)
/// CPU reference matching `f32_to_fp16_vec` + `gemv_nvfp4_fp16x_b4_sm120` in `qwen4_sm120.cu`.
pub fn gemv_nvfp4_fp16x_b4_ref(
    w: &Nvfp4WeightView<'_>,
    x_f32: &[f32],
    batch_size: usize,
    y_out: &mut [f32],
) -> Result<()> {
    w.validate("gemv_nvfp4_fp16x_b4")?;
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size must be non-zero".to_string(),
        ));
    }
    check_len("x_f32", batch_size * w.cols, x_f32.len())?;
    check_len("y_out", batch_size * w.rows, y_out.len())?;

    let x_fp16: Vec<f16> = x_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let groups = w.cols / NVFP4_GROUP_SIZE;
    let bytes_per_row = w.cols / 2;

    for row in 0..w.rows {
        let w_row = &w.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
        let s_row = &w.block_scales[row * groups..(row + 1) * groups];
        let mut acc = vec![0.0f32; batch_size];

        for g in 0..groups {
            let sc = decode_fp8_e4m3(s_row[g]);
            let byte_base = g * (NVFP4_GROUP_SIZE / 2);
            let mut w_lo = [f16::ZERO; NVFP4_GROUP_SIZE / 2];
            let mut w_hi = [f16::ZERO; NVFP4_GROUP_SIZE / 2];
            for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                let b = w_row[byte_base + pair];
                w_lo[pair] = f16::from_f32(decode_nvfp4_e2m1(b & 0x0F));
                w_hi[pair] = f16::from_f32(decode_nvfp4_e2m1(b >> 4));
            }
            for (b_idx, acc_b) in acc.iter_mut().enumerate() {
                let x_blk = &x_fp16[b_idx * w.cols + g * NVFP4_GROUP_SIZE
                    ..b_idx * w.cols + (g + 1) * NVFP4_GROUP_SIZE];
                let mut a_lo = f16::ZERO;
                let mut a_hi = f16::ZERO;
                for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                    a_lo = f16::from_f32(
                        w_lo[pair]
                            .to_f32()
                            .mul_add(x_blk[pair * 2].to_f32(), a_lo.to_f32()),
                    );
                    a_hi = f16::from_f32(
                        w_hi[pair]
                            .to_f32()
                            .mul_add(x_blk[pair * 2 + 1].to_f32(), a_hi.to_f32()),
                    );
                }
                *acc_b = (a_lo.to_f32() + a_hi.to_f32()).mul_add(sc, *acc_b);
            }
        }

        for (b_idx, &acc_b) in acc.iter().enumerate() {
            y_out[b_idx * w.rows + row] = acc_b * w.tensor_scale;
        }
    }

    Ok(())
}

/// Fused shared expert `down_proj` (`[2048, 512]` NVFP4) scaled by `sigmoid(dot(gate_w, x_in))`
/// CPU reference matching `fused_shared_down_gated_nvfp4_b1` in `qwen4_sm120.cu`.
pub fn fused_shared_down_gated_nvfp4_b1_ref(
    down_proj: &Nvfp4WeightView<'_>,
    gate_w: &[bf16],
    x_in: &[f32],
    mid_in: &[f32],
    shared_out: &mut [f32],
) -> Result<()> {
    const MID_DIM: usize = 512;
    down_proj.validate("shared_down_proj")?;
    if down_proj.rows != HIDDEN_SIZE || down_proj.cols != MID_DIM {
        return Err(KernelError::InvalidArgument(format!(
            "shared_down_proj must be [{HIDDEN_SIZE}, {MID_DIM}], got [{}, {}]",
            down_proj.rows, down_proj.cols
        )));
    }
    check_len("gate_w", HIDDEN_SIZE, gate_w.len())?;
    check_len("x_in", HIDDEN_SIZE, x_in.len())?;
    check_len("mid_in", MID_DIM, mid_in.len())?;
    check_len("shared_out", HIDDEN_SIZE, shared_out.len())?;

    let mut gate_dot = 0.0f32;
    for (&w, &x) in gate_w.iter().zip(x_in.iter()) {
        gate_dot = w.to_f32().mul_add(x, gate_dot);
    }
    let eff_scale = (1.0f32 / (1.0f32 + (-gate_dot).exp())) * down_proj.tensor_scale;

    let groups = MID_DIM / NVFP4_GROUP_SIZE;
    let bytes_per_row = MID_DIM / 2;
    for (row, out_slot) in shared_out.iter_mut().enumerate() {
        let w_row = &down_proj.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
        let s_row = &down_proj.block_scales[row * groups..(row + 1) * groups];
        let mut acc = 0.0f32;
        for g in 0..groups {
            let sc = decode_fp8_e4m3(s_row[g]);
            let m_blk = &mid_in[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
            let byte_base = g * (NVFP4_GROUP_SIZE / 2);
            let mut blk_sum = 0.0f32;
            for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                let b = w_row[byte_base + pair];
                blk_sum = decode_nvfp4_e2m1(b & 0x0F).mul_add(m_blk[pair * 2], blk_sum);
                blk_sum = decode_nvfp4_e2m1(b >> 4).mul_add(m_blk[pair * 2 + 1], blk_sum);
            }
            acc = blk_sum.mul_add(sc, acc);
        }
        *out_slot = acc * eff_scale;
    }

    Ok(())
}

/// Batched Hyper-Connections Grouped Gemma RMSNorm + `hc.down` (`[256, 8192]` NVFP4) CPU reference
/// matching `fused_hc_norm_down_nvfp4_b1` launched with `grid = (256, batch_size, 1)`.
pub fn fused_hc_norm_down_nvfp4_batched_ref(
    hc_streams: &[f32],
    hc_norm_w: &[bf16],
    down_proj: &Nvfp4WeightView<'_>,
    eps: f32,
    batch_size: usize,
    hc_normed_out: &mut [f32],
    hc_low_out: &mut [f32],
) -> Result<()> {
    const TOTAL_DIM: usize = HC_COUNT * HIDDEN_SIZE; // 8192
    const LOW_RANK: usize = 256;
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size must be non-zero".to_string(),
        ));
    }
    check_len("hc_streams", batch_size * TOTAL_DIM, hc_streams.len())?;
    check_len("hc_norm_w", TOTAL_DIM, hc_norm_w.len())?;
    check_len("hc_normed_out", batch_size * TOTAL_DIM, hc_normed_out.len())?;
    check_len("hc_low_out", batch_size * LOW_RANK, hc_low_out.len())?;

    for tok in 0..batch_size {
        fused_hc_norm_down_nvfp4_b1_ref(
            &hc_streams[tok * TOTAL_DIM..(tok + 1) * TOTAL_DIM],
            hc_norm_w,
            down_proj,
            eps,
            &mut hc_normed_out[tok * TOTAL_DIM..(tok + 1) * TOTAL_DIM],
            &mut hc_low_out[tok * LOW_RANK..(tok + 1) * LOW_RANK],
        )?;
    }
    Ok(())
}

/// Batched Hyper-Connections `hc.up` (`[8192, 256]` NVFP4) + `mix_reduce` (`[B, 4, 2048] -> [B, 2048]`)
/// CPU reference matching `fused_hc_up_mix_nvfp4_batched_sm120` launched with `grid = (256, batch_size, 1)`.
pub fn fused_hc_up_mix_nvfp4_batched_ref(
    up_proj: &Nvfp4WeightView<'_>,
    hc_low: &[f32],
    hc_normed: &[f32],
    batch_size: usize,
    x_out: &mut [f32],
) -> Result<()> {
    const TOTAL_DIM: usize = HC_COUNT * HIDDEN_SIZE; // 8192
    const LOW_RANK: usize = 256;
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size must be non-zero".to_string(),
        ));
    }
    up_proj.validate("hc_up_proj")?;
    if up_proj.rows != TOTAL_DIM || up_proj.cols != LOW_RANK {
        return Err(KernelError::InvalidArgument(format!(
            "hc_up_proj must be [{TOTAL_DIM}, {LOW_RANK}], got [{}, {}]",
            up_proj.rows, up_proj.cols
        )));
    }
    check_len("hc_low", batch_size * LOW_RANK, hc_low.len())?;
    check_len("hc_normed", batch_size * TOTAL_DIM, hc_normed.len())?;
    check_len("x_out", batch_size * HIDDEN_SIZE, x_out.len())?;

    let groups = LOW_RANK / NVFP4_GROUP_SIZE; // 16
    let bytes_per_row = LOW_RANK / 2; // 128
    let mut s_low = [0.0f32; LOW_RANK];

    for tok in 0..batch_size {
        for (dst, &v) in s_low
            .iter_mut()
            .zip(hc_low[tok * LOW_RANK..(tok + 1) * LOW_RANK].iter())
        {
            let x = v * 0.25f32;
            *dst = x / (1.0f32 + (-x).exp());
        }
        let normed_tok = &hc_normed[tok * TOTAL_DIM..(tok + 1) * TOTAL_DIM];
        let out_tok = &mut x_out[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE];

        for (col, out_slot) in out_tok.iter_mut().enumerate() {
            let mut contrib = 0.0f32;
            for s in 0..HC_COUNT {
                let row = s * HIDDEN_SIZE + col;
                let w_row = &up_proj.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
                let s_row = &up_proj.block_scales[row * groups..(row + 1) * groups];
                let mut acc = 0.0f32;
                for g in 0..groups {
                    let sc = decode_fp8_e4m3(s_row[g]);
                    let x_blk = &s_low[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
                    let byte_base = g * (NVFP4_GROUP_SIZE / 2);
                    let mut blk_sum = 0.0f32;
                    for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                        let b = w_row[byte_base + pair];
                        blk_sum = decode_nvfp4_e2m1(b & 0x0F).mul_add(x_blk[pair * 2], blk_sum);
                        blk_sum = decode_nvfp4_e2m1(b >> 4).mul_add(x_blk[pair * 2 + 1], blk_sum);
                    }
                    acc = blk_sum.mul_add(sc, acc);
                }
                let gate = 1.0f32 / (1.0f32 + (-(acc * up_proj.tensor_scale)).exp());
                contrib = gate.mul_add(normed_tok[row], contrib);
            }
            *out_slot = contrib * 0.25f32;
        }
    }

    Ok(())
}

/// Batched Hyper-Connections `hc.inject` (`[4, 8192]` BF16) + `hc_combine` (`[B, 4, 2048]`) CPU
/// reference matching `fused_hc_inject_combine_bf16_b1` launched with `grid = (4, batch_size, 1)`.
pub fn fused_hc_inject_combine_bf16_batched_ref(
    inject_w: &[bf16],
    hc_normed: &[f32],
    block_out: &[f32],
    batch_size: usize,
    hc_streams: &mut [f32],
) -> Result<()> {
    const TOTAL_DIM: usize = HC_COUNT * HIDDEN_SIZE; // 8192
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size must be non-zero".to_string(),
        ));
    }
    check_len("inject_w", HC_COUNT * TOTAL_DIM, inject_w.len())?;
    check_len("hc_normed", batch_size * TOTAL_DIM, hc_normed.len())?;
    check_len("block_out", batch_size * HIDDEN_SIZE, block_out.len())?;
    check_len("hc_streams", batch_size * TOTAL_DIM, hc_streams.len())?;

    for tok in 0..batch_size {
        fused_hc_inject_combine_bf16_b1_ref(
            inject_w,
            &hc_normed[tok * TOTAL_DIM..(tok + 1) * TOTAL_DIM],
            &block_out[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE],
            &mut hc_streams[tok * TOTAL_DIM..(tok + 1) * TOTAL_DIM],
        )?;
    }
    Ok(())
}

/// Batched Hyper-Connections `hc.inject` (`[4, 8192]` FP8 E4M3) + `hc_combine` (`[B, 4, 2048]`)
/// CPU reference matching `fused_hc_inject_combine_fp8_b1` launched with `grid = (4, batch_size, 1)`.
pub fn fused_hc_inject_combine_fp8_batched_ref(
    inject_w_fp8: &[u8],
    row_scale: &[f32],
    hc_normed: &[f32],
    block_out: &[f32],
    batch_size: usize,
    hc_streams: &mut [f32],
) -> Result<()> {
    const TOTAL_DIM: usize = HC_COUNT * HIDDEN_SIZE; // 8192
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size must be non-zero".to_string(),
        ));
    }
    check_len("inject_w_fp8", HC_COUNT * TOTAL_DIM, inject_w_fp8.len())?;
    check_len("row_scale", HC_COUNT, row_scale.len())?;
    check_len("hc_normed", batch_size * TOTAL_DIM, hc_normed.len())?;
    check_len("block_out", batch_size * HIDDEN_SIZE, block_out.len())?;
    check_len("hc_streams", batch_size * TOTAL_DIM, hc_streams.len())?;

    for tok in 0..batch_size {
        let normed_tok = &hc_normed[tok * TOTAL_DIM..(tok + 1) * TOTAL_DIM];
        let bo_tok = &block_out[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE];
        let streams_tok = &mut hc_streams[tok * TOTAL_DIM..(tok + 1) * TOTAL_DIM];
        for (s, &rs) in row_scale.iter().enumerate() {
            let w_row = &inject_w_fp8[s * TOTAL_DIM..(s + 1) * TOTAL_DIM];
            let mut dot = 0.0f32;
            for (&w_byte, &x) in w_row.iter().zip(normed_tok.iter()) {
                dot = decode_fp8_e4m3(w_byte).mul_add(x, dot);
            }
            let scale = 2.0f32 / (1.0f32 + (-((dot * rs) * 0.25f32)).exp());
            let stream_slice = &mut streams_tok[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE];
            for (dst, &bo) in stream_slice.iter_mut().zip(bo_tok.iter()) {
                *dst = bo.mul_add(scale, *dst);
            }
        }
    }
    Ok(())
}

/// Weights for the 4-way fused GDN input projection (`fused_gdn_in_proj_4way_sm120`).
pub struct GdnInProj4WayWeights<'a> {
    pub qkv: Nvfp4WeightView<'a>,
    pub z: Nvfp4WeightView<'a>,
    pub a_bf16: &'a [bf16],
    pub b_bf16: &'a [bf16],
    pub n_a: usize,
    pub n_b: usize,
}

/// Output slices for the 4-way fused GDN input projection (`fused_gdn_in_proj_4way_sm120`).
pub struct GdnInProj4WayOut<'a> {
    pub y_qkv: &'a mut [f32],
    pub y_z: &'a mut [f32],
    pub y_a: &'a mut [f32],
    pub y_b: &'a mut [f32],
}

/// 4-way fused GDN input projection CPU reference matching `fused_gdn_in_proj_4way_sm120`:
///   - `qkv` (NVFP4, FP16 activation)
///   - `z` (NVFP4, FP16 activation)
///   - `a` (BF16, exact F32 activation)
///   - `b` (BF16, exact F32 activation)
pub fn fused_gdn_in_proj_4way_ref(
    weights: &GdnInProj4WayWeights<'_>,
    x_f32: &[f32],
    batch_size: usize,
    out: &mut GdnInProj4WayOut<'_>,
) -> Result<()> {
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size must be non-zero".to_string(),
        ));
    }
    weights.qkv.validate("gdn_in_proj_qkv")?;
    weights.z.validate("gdn_in_proj_z")?;
    let k = weights.qkv.cols;
    if weights.z.cols != k {
        return Err(KernelError::InvalidArgument(format!(
            "gdn_in_proj_z cols ({}) must match qkv cols ({k})",
            weights.z.cols
        )));
    }
    check_len("a_bf16", weights.n_a * k, weights.a_bf16.len())?;
    check_len("b_bf16", weights.n_b * k, weights.b_bf16.len())?;
    check_len("x_f32", batch_size * k, x_f32.len())?;
    check_len("y_a", batch_size * weights.n_a, out.y_a.len())?;
    check_len("y_b", batch_size * weights.n_b, out.y_b.len())?;

    gemv_nvfp4_fp16x_b4_ref(&weights.qkv, x_f32, batch_size, out.y_qkv)?;
    gemv_nvfp4_fp16x_b4_ref(&weights.z, x_f32, batch_size, out.y_z)?;

    for bi in 0..batch_size {
        let x_tok = &x_f32[bi * k..(bi + 1) * k];
        for r in 0..weights.n_a {
            let w_row = &weights.a_bf16[r * k..(r + 1) * k];
            let mut acc = 0.0f32;
            for (&w, &x) in w_row.iter().zip(x_tok.iter()) {
                acc = w.to_f32().mul_add(x, acc);
            }
            out.y_a[bi * weights.n_a + r] = acc;
        }
        for r in 0..weights.n_b {
            let w_row = &weights.b_bf16[r * k..(r + 1) * k];
            let mut acc = 0.0f32;
            for (&w, &x) in w_row.iter().zip(x_tok.iter()) {
                acc = w.to_f32().mul_add(x, acc);
            }
            out.y_b[bi * weights.n_b + r] = acc;
        }
    }
    Ok(())
}

/// Weights for the 3-way fused Full Attention QKV projection (`fused_qkv_proj_3way_sm120`).
pub struct QkvProj3WayWeights<'a> {
    pub q: Nvfp4WeightView<'a>,
    pub k: Nvfp4WeightView<'a>,
    pub v: Nvfp4WeightView<'a>,
}

/// Output slices for the 3-way fused Full Attention QKV projection (`fused_qkv_proj_3way_sm120`).
pub struct QkvProj3WayOut<'a> {
    pub y_q: &'a mut [f32],
    pub y_k: &'a mut [f32],
    pub y_v: &'a mut [f32],
}

/// 3-way fused Full Attention QKV NVFP4 projection CPU reference matching
/// `fused_qkv_proj_3way_sm120` across `B = 1..=4`.
pub fn fused_qkv_proj_3way_ref(
    weights: &QkvProj3WayWeights<'_>,
    x_f32: &[f32],
    batch_size: usize,
    out: &mut QkvProj3WayOut<'_>,
) -> Result<()> {
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size must be non-zero".to_string(),
        ));
    }
    weights.q.validate("qkv_3way_q")?;
    weights.k.validate("qkv_3way_k")?;
    weights.v.validate("qkv_3way_v")?;
    let k = weights.q.cols;
    if weights.k.cols != k || weights.v.cols != k {
        return Err(KernelError::InvalidArgument(format!(
            "q/k/v cols mismatch: q={k}, k={}, v={}",
            weights.k.cols, weights.v.cols
        )));
    }
    gemv_nvfp4_fp16x_b4_ref(&weights.q, x_f32, batch_size, out.y_q)?;
    gemv_nvfp4_fp16x_b4_ref(&weights.k, x_f32, batch_size, out.y_k)?;
    gemv_nvfp4_fp16x_b4_ref(&weights.v, x_f32, batch_size, out.y_v)?;
    Ok(())
}

/// Dual-output batched Hyper-Connections `hc.up` + `mix_reduce` CPU reference matching
/// `fused_hc_up_mix_nvfp4_batched_fp16_sm120` (writes both F32 `x_out` and optional FP16 `x_out_fp16`).
pub fn fused_hc_up_mix_nvfp4_batched_fp16_ref(
    up_proj: &Nvfp4WeightView<'_>,
    hc_low: &[f32],
    hc_normed: &[f32],
    batch_size: usize,
    x_out: &mut [f32],
    x_out_fp16: Option<&mut [f16]>,
) -> Result<()> {
    fused_hc_up_mix_nvfp4_batched_ref(up_proj, hc_low, hc_normed, batch_size, x_out)?;
    if let Some(fp16_buf) = x_out_fp16 {
        check_len("x_out_fp16", batch_size * HIDDEN_SIZE, fp16_buf.len())?;
        for (dst, &val) in fp16_buf.iter_mut().zip(x_out.iter()) {
            *dst = f16::from_f32(val);
        }
    }
    Ok(())
}

/// Dual-output GDN RMSNorm + `sigmoid(z)` finalize CPU reference matching
/// `gdn_rmsnorm_silu_gate_fp16_d128` (writes both F32 `out` and optional FP16 `out_fp16`).
pub fn gdn_rmsnorm_silu_gate_fp16_d128_ref(
    raw_out: &[f32],
    z: &[f32],
    norm_w: &[bf16],
    out: &mut [f32],
    out_fp16: Option<&mut [f16]>,
    num_tokens: usize,
) -> Result<()> {
    gdn_rmsnorm_silu_gate_d128_ref(raw_out, z, norm_w, out, num_tokens)?;
    if let Some(fp16_buf) = out_fp16 {
        check_len("out_fp16", out.len(), fp16_buf.len())?;
        for (dst, &val) in fp16_buf.iter_mut().zip(out.iter()) {
            *dst = f16::from_f32(val);
        }
    }
    Ok(())
}

/// Batched shared expert `down_proj` (`[2048, 512]` NVFP4) * `sigmoid(dot(gate_w, x_in))`
/// CPU reference matching `fused_shared_down_gated_nvfp4_b1` launched with `grid = (256, B, 1)`.
pub fn fused_shared_down_gated_nvfp4_batched_ref(
    down_proj: &Nvfp4WeightView<'_>,
    gate_w: &[bf16],
    x_in: &[f32],
    mid_in: &[f32],
    batch_size: usize,
    shared_out: &mut [f32],
) -> Result<()> {
    const MID_DIM: usize = 512;
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size must be non-zero".to_string(),
        ));
    }
    check_len("x_in", batch_size * HIDDEN_SIZE, x_in.len())?;
    check_len("mid_in", batch_size * MID_DIM, mid_in.len())?;
    check_len("shared_out", batch_size * HIDDEN_SIZE, shared_out.len())?;

    for tok in 0..batch_size {
        fused_shared_down_gated_nvfp4_b1_ref(
            down_proj,
            gate_w,
            &x_in[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE],
            &mid_in[tok * MID_DIM..(tok + 1) * MID_DIM],
            &mut shared_out[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE],
        )?;
    }
    Ok(())
}

/// Batched FP16-activation fused shared expert `gate + up + SwiGLU` CPU reference matching
/// `fused_shared_gate_up_swiglu_nvfp4_fp16x_sm120` launched with `grid = ((N + 3) / 4, B, 1)`.
pub fn fused_shared_gate_up_swiglu_nvfp4_fp16x_ref(
    gate_proj: &Nvfp4WeightView<'_>,
    up_proj: &Nvfp4WeightView<'_>,
    x_f32: &[f32],
    batch_size: usize,
    mid_out: &mut [f32],
) -> Result<()> {
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size must be non-zero".to_string(),
        ));
    }
    gate_proj.validate("shared_gate_proj")?;
    up_proj.validate("shared_up_proj")?;
    if gate_proj.rows != up_proj.rows || gate_proj.cols != up_proj.cols {
        return Err(KernelError::InvalidArgument(format!(
            "shared gate/up shape mismatch: [{}, {}] vs [{}, {}]",
            gate_proj.rows, gate_proj.cols, up_proj.rows, up_proj.cols
        )));
    }
    let n = gate_proj.rows;
    check_len("mid_out", batch_size * n, mid_out.len())?;

    let mut g_out = vec![0.0f32; batch_size * n];
    let mut u_out = vec![0.0f32; batch_size * n];
    gemv_nvfp4_fp16x_b4_ref(gate_proj, x_f32, batch_size, &mut g_out)?;
    gemv_nvfp4_fp16x_b4_ref(up_proj, x_f32, batch_size, &mut u_out)?;

    for ((dst, &g), &u) in mid_out.iter_mut().zip(g_out.iter()).zip(u_out.iter()) {
        let silu_g = g / (1.0f32 + (-g).exp());
        *dst = silu_g * u;
    }
    Ok(())
}

/// Expert weight tensors for direct zero-grouping batched NVFP4 MoE
/// (`moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120` + `moe_nvfp4_down_reduce_b1_sm120`).
pub struct MoeNvfp4DirectWeights<'a> {
    pub num_experts: usize,
    pub gate_u8: &'a [u8],
    pub gate_sc: &'a [u8],
    pub gate_ts: &'a [f32],
    pub up_u8: &'a [u8],
    pub up_sc: &'a [u8],
    pub up_ts: &'a [f32],
    pub down_u8: &'a [u8],
    pub down_sc: &'a [u8],
    pub down_ts: &'a [f32],
}

/// Input/output buffers for direct zero-grouping batched NVFP4 MoE (`B = 1..=4`).
pub struct MoeNvfp4DirectIo<'a> {
    pub topk_ids: &'a [i32],
    pub topk_weights: &'a [f32],
    pub x_f32: &'a [f32],
    pub shared_out: &'a [f32],
    pub shared_gate: Option<&'a [f32]>,
    pub block_out: &'a mut [f32],
}

/// Direct zero-grouping / zero-atomic batched NVFP4 MoE CPU reference matching
/// `moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120` (`grid = (128, 8, B)`) followed by
/// `moe_nvfp4_down_reduce_b1_sm120` (`grid = (512, B, 1)`).
pub fn moe_nvfp4_direct_batched_ref(
    weights: &MoeNvfp4DirectWeights<'_>,
    batch_size: usize,
    io: &mut MoeNvfp4DirectIo<'_>,
) -> Result<()> {
    const TOP_K: usize = 8;
    const MID_DIM: usize = 512;
    const GATE_UP_BYTES: usize = MID_DIM * (HIDDEN_SIZE / 2);
    const GATE_UP_SCALES: usize = MID_DIM * (HIDDEN_SIZE / NVFP4_GROUP_SIZE);
    const DOWN_BYTES: usize = HIDDEN_SIZE * (MID_DIM / 2);
    const DOWN_SCALES: usize = HIDDEN_SIZE * (MID_DIM / NVFP4_GROUP_SIZE);

    if batch_size == 0 || weights.num_experts == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size and num_experts must be non-zero".to_string(),
        ));
    }
    let ne = weights.num_experts;
    check_len("gate_u8", ne * GATE_UP_BYTES, weights.gate_u8.len())?;
    check_len("gate_sc", ne * GATE_UP_SCALES, weights.gate_sc.len())?;
    check_len("gate_ts", ne, weights.gate_ts.len())?;
    check_len("up_u8", ne * GATE_UP_BYTES, weights.up_u8.len())?;
    check_len("up_sc", ne * GATE_UP_SCALES, weights.up_sc.len())?;
    check_len("up_ts", ne, weights.up_ts.len())?;
    check_len("down_u8", ne * DOWN_BYTES, weights.down_u8.len())?;
    check_len("down_sc", ne * DOWN_SCALES, weights.down_sc.len())?;
    check_len("down_ts", ne, weights.down_ts.len())?;
    check_len("topk_ids", batch_size * TOP_K, io.topk_ids.len())?;
    check_len("topk_weights", batch_size * TOP_K, io.topk_weights.len())?;
    check_len("x_f32", batch_size * HIDDEN_SIZE, io.x_f32.len())?;
    check_len("shared_out", batch_size * HIDDEN_SIZE, io.shared_out.len())?;
    check_len("block_out", batch_size * HIDDEN_SIZE, io.block_out.len())?;
    if let Some(sg) = io.shared_gate {
        check_len("shared_gate", batch_size, sg.len())?;
    }

    let mut mid_bf16 = vec![bf16::ZERO; batch_size * TOP_K * MID_DIM];
    let mut g_tmp = vec![0.0f32; MID_DIM];
    let mut u_tmp = vec![0.0f32; MID_DIM];

    // Stage 1: Direct gate+up+SwiGLU (FP16 activation -> BF16 mid_bf16 [B, 8, 512]).
    for tok in 0..batch_size {
        let x_tok = &io.x_f32[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE];
        for slot in 0..TOP_K {
            let e_i32 = io.topk_ids[tok * TOP_K + slot];
            if e_i32 < 0 || (e_i32 as usize) >= ne {
                return Err(KernelError::OutOfBounds {
                    name: "topk_ids",
                    index: e_i32.max(0) as usize,
                    limit: ne,
                });
            }
            let e = e_i32 as usize;
            let g_view = Nvfp4WeightView {
                rows: MID_DIM,
                cols: HIDDEN_SIZE,
                packed_weights: &weights.gate_u8[e * GATE_UP_BYTES..(e + 1) * GATE_UP_BYTES],
                block_scales: &weights.gate_sc[e * GATE_UP_SCALES..(e + 1) * GATE_UP_SCALES],
                tensor_scale: weights.gate_ts[e],
            };
            let u_view = Nvfp4WeightView {
                rows: MID_DIM,
                cols: HIDDEN_SIZE,
                packed_weights: &weights.up_u8[e * GATE_UP_BYTES..(e + 1) * GATE_UP_BYTES],
                block_scales: &weights.up_sc[e * GATE_UP_SCALES..(e + 1) * GATE_UP_SCALES],
                tensor_scale: weights.up_ts[e],
            };
            gemv_nvfp4_fp16x_b4_ref(&g_view, x_tok, 1, &mut g_tmp)?;
            gemv_nvfp4_fp16x_b4_ref(&u_view, x_tok, 1, &mut u_tmp)?;

            let mid_dst = &mut mid_bf16[(tok * TOP_K + slot) * MID_DIM
                ..(tok * TOP_K + slot + 1) * MID_DIM];
            for ((dst, &g), &u) in mid_dst.iter_mut().zip(g_tmp.iter()).zip(u_tmp.iter()) {
                let silu_g = g / (1.0f32 + (-g).exp());
                *dst = bf16::from_f32(silu_g * u);
            }
        }
    }

    // Stage 2: Direct zero-atomic down_reduce with BF16x2 arithmetic + fused shared_out.
    let down_groups = MID_DIM / NVFP4_GROUP_SIZE; // 32
    let down_row_bytes = MID_DIM / 2; // 256
    for tok in 0..batch_size {
        let sg = match io.shared_gate {
            Some(gates) => 1.0f32 / (1.0f32 + (-gates[tok]).exp()),
            None => 1.0f32,
        };
        let sh_tok = &io.shared_out[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE];
        let out_tok = &mut io.block_out[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE];

        for row in 0..HIDDEN_SIZE {
            let mut sum = 0.0f32;
            for slot in 0..TOP_K {
                let e = io.topk_ids[tok * TOP_K + slot] as usize;
                let rw = io.topk_weights[tok * TOP_K + slot] * weights.down_ts[e];
                let mid_slot = &mid_bf16[(tok * TOP_K + slot) * MID_DIM
                    ..(tok * TOP_K + slot + 1) * MID_DIM];
                let w_row_base = e * DOWN_BYTES + row * down_row_bytes;
                let s_row_base = e * DOWN_SCALES + row * down_groups;

                let mut expert_dot = 0.0f32;
                for g in 0..down_groups {
                    let sc = decode_fp8_e4m3(weights.down_sc[s_row_base + g]);
                    let byte_base = w_row_base + g * (NVFP4_GROUP_SIZE / 2);
                    let m_blk = &mid_slot[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
                    let mut a_lo = bf16::ZERO;
                    let mut a_hi = bf16::ZERO;
                    for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                        let b = weights.down_u8[byte_base + pair];
                        let w0 = bf16::from_f32(decode_nvfp4_e2m1(b & 0x0F));
                        let w1 = bf16::from_f32(decode_nvfp4_e2m1(b >> 4));
                        a_lo = bf16::from_f32(
                            w0.to_f32().mul_add(m_blk[pair * 2].to_f32(), a_lo.to_f32()),
                        );
                        a_hi = bf16::from_f32(
                            w1.to_f32()
                                .mul_add(m_blk[pair * 2 + 1].to_f32(), a_hi.to_f32()),
                        );
                    }
                    expert_dot = (a_lo.to_f32() + a_hi.to_f32()).mul_add(sc, expert_dot);
                }
                sum = expert_dot.mul_add(rw, sum);
            }
            out_tok[row] = sg.mul_add(sh_tok[row], sum);
        }
    }

    Ok(())
}

/// Weights for V6 Mega-Fusion 1A (`fused_router_and_shared_gate_up_sm120`).
pub struct RouterSharedGateUpWeights<'a> {
    pub router_w_bf16: &'a [bf16],
    pub sh_gate: Nvfp4WeightView<'a>,
    pub sh_up: Nvfp4WeightView<'a>,
}

/// Output buffers for V6 Mega-Fusion 1A (`fused_router_and_shared_gate_up_sm120`).
pub struct RouterSharedGateUpOut<'a> {
    pub router_logits: &'a mut [f32],
    pub sh_mid: &'a mut [f32],
}

/// CPU reference matching `fused_router_and_shared_gate_up_sm120` across `B = 1..=4`:
///   - `router_logits [B, 256]` from BF16 `[256, K]` dot F32 `x_f32 [B, K]`
///   - `sh_mid [B, N_sh]` from NVFP4 `[N_sh, K]` gate+up+SwiGLU on FP16-rounded `x_f32`
pub fn fused_router_and_shared_gate_up_sm120_ref(
    weights: &RouterSharedGateUpWeights<'_>,
    x_f32: &[f32],
    batch_size: usize,
    out: &mut RouterSharedGateUpOut<'_>,
) -> Result<()> {
    const NUM_EXPERTS: usize = 256;
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size must be non-zero".to_string(),
        ));
    }
    weights.sh_gate.validate("v6_sh_gate")?;
    weights.sh_up.validate("v6_sh_up")?;
    let k = weights.sh_gate.cols;
    let n_sh = weights.sh_gate.rows;
    if weights.sh_up.rows != n_sh || weights.sh_up.cols != k {
        return Err(KernelError::InvalidArgument(format!(
            "sh_gate [{n_sh}, {k}] and sh_up [{}, {}] shape mismatch",
            weights.sh_up.rows, weights.sh_up.cols
        )));
    }
    check_len("router_w_bf16", NUM_EXPERTS * k, weights.router_w_bf16.len())?;
    check_len("x_f32", batch_size * k, x_f32.len())?;
    check_len("router_logits", batch_size * NUM_EXPERTS, out.router_logits.len())?;
    check_len("sh_mid", batch_size * n_sh, out.sh_mid.len())?;

    for tok in 0..batch_size {
        let x_tok = &x_f32[tok * k..(tok + 1) * k];
        for row in 0..NUM_EXPERTS {
            let w_row = &weights.router_w_bf16[row * k..(row + 1) * k];
            let mut acc = 0.0f32;
            for (&w, &x) in w_row.iter().zip(x_tok.iter()) {
                acc = w.to_f32().mul_add(x, acc);
            }
            out.router_logits[tok * NUM_EXPERTS + row] = acc;
        }
    }

    fused_shared_gate_up_swiglu_nvfp4_fp16x_ref(
        &weights.sh_gate,
        &weights.sh_up,
        x_f32,
        batch_size,
        out.sh_mid,
    )?;

    Ok(())
}

/// Output buffers for V6 Mega-Fusion 1B (`fused_top8_and_shared_down_sm120`).
pub struct Top8SharedDownOut<'a> {
    pub topk_ids: &'a mut [i32],
    pub topk_weights: &'a mut [f32],
    pub shared_out: &'a mut [f32],
}

/// CPU reference matching `fused_top8_and_shared_down_sm120` across `B = 1..=4`:
///   - Top-8 softmax+renorm router (`topk_ids [B, 8]`, `topk_weights [B, 8]`)
///   - Gated NVFP4 shared expert `down_proj` (`shared_out [B, 2048]`) using F32 `sh_mid` SMEM
pub fn fused_top8_and_shared_down_sm120_ref(
    router_logits: &[f32],
    down_proj: &Nvfp4WeightView<'_>,
    gate_w: &[bf16],
    x_in: &[f32],
    sh_mid: &[f32],
    batch_size: usize,
    out: &mut Top8SharedDownOut<'_>,
) -> Result<()> {
    const TOP_K: usize = 8;
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size must be non-zero".to_string(),
        ));
    }
    check_len("topk_ids", batch_size * TOP_K, out.topk_ids.len())?;
    check_len("topk_weights", batch_size * TOP_K, out.topk_weights.len())?;

    let (ids, weights) = moe_router_top8_256_fast_ref(router_logits, batch_size)?;
    out.topk_ids.copy_from_slice(&ids);
    out.topk_weights.copy_from_slice(&weights);

    fused_shared_down_gated_nvfp4_batched_ref(
        down_proj,
        gate_w,
        x_in,
        sh_mid,
        batch_size,
        out.shared_out,
    )?;

    Ok(())
}

/// Shared inputs for V6 Mega-Fusion 2 (`fused_hc_inject_and_norm_down_{bf16,fp8}_sm120`).
pub struct HcInjectNormDownIn<'a> {
    pub prev_hc_normed: &'a [f32],
    pub block_out: &'a [f32],
    pub hc_streams_in: &'a [f32],
    pub next_norm_w: &'a [bf16],
    pub next_down_proj: Nvfp4WeightView<'a>,
    pub eps: f32,
}

/// Out-of-place race-free output buffers for V6 Mega-Fusion 2
/// (`fused_hc_inject_and_norm_down_{bf16,fp8}_sm120`).
pub struct HcInjectNormDownOut<'a> {
    pub hc_streams_out: &'a mut [f32],
    pub next_hc_normed: &'a mut [f32],
    pub next_hc_low: &'a mut [f32],
}

/// CPU reference matching `fused_hc_inject_and_norm_down_bf16_sm120` across `B = 1..=4`.
pub fn fused_hc_inject_and_norm_down_bf16_sm120_ref(
    prev_inject_w: &[bf16],
    input: &HcInjectNormDownIn<'_>,
    batch_size: usize,
    out: &mut HcInjectNormDownOut<'_>,
) -> Result<()> {
    const TOTAL_DIM: usize = HC_COUNT * HIDDEN_SIZE;
    check_len(
        "hc_streams_in",
        batch_size * TOTAL_DIM,
        input.hc_streams_in.len(),
    )?;
    check_len("hc_streams_out", batch_size * TOTAL_DIM, out.hc_streams_out.len())?;

    out.hc_streams_out.copy_from_slice(input.hc_streams_in);
    fused_hc_inject_combine_bf16_batched_ref(
        prev_inject_w,
        input.prev_hc_normed,
        input.block_out,
        batch_size,
        out.hc_streams_out,
    )?;
    fused_hc_norm_down_nvfp4_batched_ref(
        out.hc_streams_out,
        input.next_norm_w,
        &input.next_down_proj,
        input.eps,
        batch_size,
        out.next_hc_normed,
        out.next_hc_low,
    )?;
    Ok(())
}

/// CPU reference matching `fused_hc_inject_and_norm_down_fp8_sm120` across `B = 1..=4`.
pub fn fused_hc_inject_and_norm_down_fp8_sm120_ref(
    prev_inject_w_fp8: &[u8],
    prev_inject_row_scale: &[f32],
    input: &HcInjectNormDownIn<'_>,
    batch_size: usize,
    out: &mut HcInjectNormDownOut<'_>,
) -> Result<()> {
    const TOTAL_DIM: usize = HC_COUNT * HIDDEN_SIZE;
    check_len(
        "hc_streams_in",
        batch_size * TOTAL_DIM,
        input.hc_streams_in.len(),
    )?;
    check_len("hc_streams_out", batch_size * TOTAL_DIM, out.hc_streams_out.len())?;

    out.hc_streams_out.copy_from_slice(input.hc_streams_in);
    fused_hc_inject_combine_fp8_batched_ref(
        prev_inject_w_fp8,
        prev_inject_row_scale,
        input.prev_hc_normed,
        input.block_out,
        batch_size,
        out.hc_streams_out,
    )?;
    fused_hc_norm_down_nvfp4_batched_ref(
        out.hc_streams_out,
        input.next_norm_w,
        &input.next_down_proj,
        input.eps,
        batch_size,
        out.next_hc_normed,
        out.next_hc_low,
    )?;
    Ok(())
}

/// Shared inputs for V7 4-block `fused_hc_inject_rmsnorm_fp16_{bf16,fp8}_sm120` across `B = 1..=8`.
pub struct HcInjectRmsNormFp16In<'a> {
    pub prev_hc_normed: &'a [f32],
    pub block_out: &'a [f32],
    pub next_norm_w: &'a [bf16],
    pub eps: f32,
}

/// In-place stream + dual F32/FP16 normalized outputs for V7 4-block
/// `fused_hc_inject_rmsnorm_fp16_{bf16,fp8}_sm120`.
pub struct HcInjectRmsNormFp16Out<'a> {
    pub hc_streams: &'a mut [f32],
    pub next_hc_normed: &'a mut [f32],
    pub next_hc_normed_fp16: &'a mut [f16],
}

fn hc_per_stream_gemma_rmsnorm_dual_fp16(
    hc_streams: &[f32],
    next_norm_w: &[bf16],
    eps: f32,
    batch_size: usize,
    next_hc_normed: &mut [f32],
    next_hc_normed_fp16: &mut [f16],
) -> Result<()> {
    const TOTAL_DIM: usize = HC_COUNT * HIDDEN_SIZE; // 8192
    check_len("hc_streams", batch_size * TOTAL_DIM, hc_streams.len())?;
    check_len("next_norm_w", TOTAL_DIM, next_norm_w.len())?;
    check_len("next_hc_normed", batch_size * TOTAL_DIM, next_hc_normed.len())?;
    check_len(
        "next_hc_normed_fp16",
        batch_size * TOTAL_DIM,
        next_hc_normed_fp16.len(),
    )?;

    for tok in 0..batch_size {
        let base_tok = tok * TOTAL_DIM;
        for s in 0..HC_COUNT {
            let off = s * HIDDEN_SIZE;
            let src = &hc_streams[base_tok + off..base_tok + off + HIDDEN_SIZE];
            let nw = &next_norm_w[off..off + HIDDEN_SIZE];
            let sum_sq: f32 = src.iter().map(|&v| v * v).sum();
            let inv_rms = 1.0f32 / (sum_sq / (HIDDEN_SIZE as f32) + eps).sqrt();
            for col in 0..HIDDEN_SIZE {
                let n = src[col] * inv_rms * (1.0f32 + nw[col].to_f32());
                next_hc_normed[base_tok + off + col] = n;
                next_hc_normed_fp16[base_tok + off + col] = f16::from_f32(n);
            }
        }
    }
    Ok(())
}

/// CPU reference matching V7 4-block `fused_hc_inject_rmsnorm_fp16_bf16_sm120` across `B = 1..=8`.
pub fn fused_hc_inject_rmsnorm_fp16_bf16_sm120_ref(
    inject_w_bf16: &[bf16],
    input: &HcInjectRmsNormFp16In<'_>,
    batch_size: usize,
    out: &mut HcInjectRmsNormFp16Out<'_>,
) -> Result<()> {
    fused_hc_inject_combine_bf16_batched_ref(
        inject_w_bf16,
        input.prev_hc_normed,
        input.block_out,
        batch_size,
        out.hc_streams,
    )?;
    hc_per_stream_gemma_rmsnorm_dual_fp16(
        out.hc_streams,
        input.next_norm_w,
        input.eps,
        batch_size,
        out.next_hc_normed,
        out.next_hc_normed_fp16,
    )
}

/// CPU reference matching V7 4-block `fused_hc_inject_rmsnorm_fp16_fp8_sm120` across `B = 1..=8`.
pub fn fused_hc_inject_rmsnorm_fp16_fp8_sm120_ref(
    inject_w_fp8: &[u8],
    row_scale: &[f32],
    input: &HcInjectRmsNormFp16In<'_>,
    batch_size: usize,
    out: &mut HcInjectRmsNormFp16Out<'_>,
) -> Result<()> {
    fused_hc_inject_combine_fp8_batched_ref(
        inject_w_fp8,
        row_scale,
        input.prev_hc_normed,
        input.block_out,
        batch_size,
        out.hc_streams,
    )?;
    hc_per_stream_gemma_rmsnorm_dual_fp16(
        out.hc_streams,
        input.next_norm_w,
        input.eps,
        batch_size,
        out.next_hc_normed,
        out.next_hc_normed_fp16,
    )
}

/// Input/output slices for V7-P1 zero-rollback streaming-checkpoint Gated DeltaNet verify
/// (`fused_linear_attn_verify_ckpt_sm120_d128`).
pub struct GdnSm120VerifyCkptIo<'a> {
    pub qkv: &'a [f32],
    pub a_proj: &'a [f32],
    pub b_proj: &'a [f32],
    pub a_log: &'a [bf16],
    pub dt_bias: &'a [bf16],
    pub ssm_state_bf16: &'a mut [bf16],
    pub raw_out: &'a mut [f32],
    pub ssm_ckpt_base: Option<&'a mut [bf16]>,
}

/// CPU reference matching V7-P1 `fused_linear_attn_verify_ckpt_sm120_d128`:
/// updates BF16 `ssm_state_bf16` across `num_tokens` on-chip and emits per-token BF16
/// checkpoints for every intermediate token `t < num_tokens - 1` into `ssm_ckpt_base` at
/// stride `ckpt_slot_stride_elems`.
pub fn fused_linear_attn_verify_ckpt_sm120_d128_ref(
    num_tokens: usize,
    ckpt_slot_stride_elems: usize,
    io: &mut GdnSm120VerifyCkptIo<'_>,
) -> Result<()> {
    let nk = LINEAR_NUM_KEY_HEADS; // 16
    let nv = LINEAR_NUM_VALUE_HEADS; // 32
    let dk = LINEAR_KEY_HEAD_DIM; // 128
    let dv = LINEAR_VALUE_HEAD_DIM; // 128
    let qkv_stride = nk * dk + nk * dk + nv * dv; // 8192
    let layer_state_elems = nv * dk * dv; // 524,288

    check_len("qkv", num_tokens * qkv_stride, io.qkv.len())?;
    check_len("a_proj", num_tokens * nv, io.a_proj.len())?;
    check_len("b_proj", num_tokens * nv, io.b_proj.len())?;
    check_len("a_log", nv, io.a_log.len())?;
    check_len("dt_bias", nv, io.dt_bias.len())?;
    check_len("ssm_state_bf16", layer_state_elems, io.ssm_state_bf16.len())?;
    check_len("raw_out", num_tokens * nv * dv, io.raw_out.len())?;

    if let Some(ref ckpt) = io.ssm_ckpt_base
        && num_tokens > 1
    {
        if ckpt_slot_stride_elems < layer_state_elems {
            return Err(KernelError::InvalidArgument(format!(
                "ckpt_slot_stride_elems ({ckpt_slot_stride_elems}) must be >= {layer_state_elems}"
            )));
        }
        let min_ckpt = (num_tokens - 2)
            .checked_mul(ckpt_slot_stride_elems)
            .and_then(|v| v.checked_add(layer_state_elems))
            .ok_or_else(|| KernelError::InvalidArgument("ckpt buffer size overflow".into()))?;
        if ckpt.len() < min_ckpt {
            return Err(KernelError::ShapeMismatch {
                name: "ssm_ckpt_base",
                expected: min_ckpt,
                actual: ckpt.len(),
            });
        }
    }

    let q_scale = 1.0f32 / (dk as f32).sqrt();
    let tiles_per_head = dv / 16;

    let mut tile_state = vec![0.0f32; dk * 16];
    let mut pred_v = [0.0f32; 16];
    let mut delta = [0.0f32; 16];
    let mut y_tile = [0.0f32; 16];

    for vh in 0..nv {
        let kh = vh >> 1;
        let a_exp = -io.a_log[vh].to_f32().exp();
        let dt_b = io.dt_bias[vh].to_f32();
        let head_state_base = vh * dk * dv;

        for tile in 0..tiles_per_head {
            let dv_base = tile * 16;

            for ki in 0..dk {
                let src_row = head_state_base + ki * dv + dv_base;
                for c in 0..16 {
                    tile_state[ki * 16 + c] = io.ssm_state_bf16[src_row + c].to_f32();
                }
            }

            for t in 0..num_tokens {
                let qkv_t = &io.qkv[t * qkv_stride..(t + 1) * qkv_stride];
                let q_src = &qkv_t[kh * dk..(kh + 1) * dk];
                let k_src = &qkv_t[2048 + kh * dk..2048 + (kh + 1) * dk];

                let mut q_sq = 0.0f32;
                let mut k_sq = 0.0f32;
                for ki in 0..dk {
                    q_sq += q_src[ki] * q_src[ki];
                    k_sq += k_src[ki] * k_src[ki];
                }
                let q_inv = (1.0f32 / (q_sq + 1e-6f32).sqrt()) * q_scale;
                let k_inv = 1.0f32 / (k_sq + 1e-6f32).sqrt();

                let x_a = io.a_proj[t * nv + vh] + dt_b;
                let sp = if x_a > 20.0 { x_a } else { x_a.exp().ln_1p() };
                let decay = (a_exp * sp).exp();
                let beta = 1.0f32 / (1.0f32 + (-io.b_proj[t * nv + vh]).exp());

                pred_v.fill(0.0);
                for (ki, &k_raw) in k_src.iter().enumerate() {
                    let k_val = k_raw * k_inv;
                    let row = &mut tile_state[ki * 16..(ki + 1) * 16];
                    for c in 0..16 {
                        let s_dec = row[c] * decay;
                        row[c] = s_dec;
                        pred_v[c] += s_dec * k_val;
                    }
                }

                let v_tile = &qkv_t[4096 + vh * dv + dv_base..4096 + vh * dv + dv_base + 16];
                for c in 0..16 {
                    delta[c] = beta * (v_tile[c] - pred_v[c]);
                }

                y_tile.fill(0.0);
                for ki in 0..dk {
                    let k_val = k_src[ki] * k_inv;
                    let q_val = q_src[ki] * q_inv;
                    let row = &mut tile_state[ki * 16..(ki + 1) * 16];
                    for c in 0..16 {
                        let s_new = row[c] + k_val * delta[c];
                        row[c] = s_new;
                        y_tile[c] += s_new * q_val;
                    }
                }

                let out_base = t * (nv * dv) + vh * dv + dv_base;
                io.raw_out[out_base..out_base + 16].copy_from_slice(&y_tile);

                if t + 1 < num_tokens
                    && let Some(ref mut ckpt) = io.ssm_ckpt_base
                {
                    let ckpt_head = t * ckpt_slot_stride_elems + head_state_base;
                    for ki in 0..dk {
                        let dst_row = ckpt_head + ki * dv + dv_base;
                        for c in 0..16 {
                            ckpt[dst_row + c] = bf16::from_f32(tile_state[ki * 16 + c]);
                        }
                    }
                }
            }

            for ki in 0..dk {
                let dst_row = head_state_base + ki * dv + dv_base;
                for c in 0..16 {
                    io.ssm_state_bf16[dst_row + c] = bf16::from_f32(tile_state[ki * 16 + c]);
                }
            }
        }
    }

    Ok(())
}

/// CPU reference matching V7-P2 SMEM-staged `gemv_nvfp4_fp16x_b{3,4,5,6,8}_sm120` and
/// `gemv_nvfp4_fp16x_small_n_batched_sm120` across `B = 1..=8`.
pub fn gemv_nvfp4_fp16x_b8_ref(
    weight: &Nvfp4WeightView<'_>,
    x_f32: &[f32],
    batch_size: usize,
    out: &mut [f32],
) -> Result<()> {
    gemv_nvfp4_fp16x_b4_ref(weight, x_f32, batch_size, out)
}

/// CPU reference matching V7-P2 single-weight-read `fused_hc_up_mix_nvfp4_v7_sm120` across
/// `B = 1..=8`, staging `silu(x_low * 0.25)` in FP16 SMEM and writing both F32 `x_out` and
/// optional FP16 `x_out_fp16`.
pub fn fused_hc_up_mix_nvfp4_v7_ref(
    up_proj: &Nvfp4WeightView<'_>,
    hc_low: &[f32],
    hc_normed: &[f32],
    batch_size: usize,
    x_out: &mut [f32],
    x_out_fp16: Option<&mut [f16]>,
) -> Result<()> {
    const TOTAL_DIM: usize = HC_COUNT * HIDDEN_SIZE; // 8192
    const LOW_RANK: usize = 256;
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size must be non-zero".to_string(),
        ));
    }
    up_proj.validate("hc_up_proj")?;
    if up_proj.rows != TOTAL_DIM || up_proj.cols != LOW_RANK {
        return Err(KernelError::InvalidArgument(format!(
            "hc_up_proj must be [{TOTAL_DIM}, {LOW_RANK}], got [{}, {}]",
            up_proj.rows, up_proj.cols
        )));
    }
    check_len("hc_low", batch_size * LOW_RANK, hc_low.len())?;
    check_len("hc_normed", batch_size * TOTAL_DIM, hc_normed.len())?;
    check_len("x_out", batch_size * HIDDEN_SIZE, x_out.len())?;

    let groups = LOW_RANK / NVFP4_GROUP_SIZE; // 16
    let bytes_per_row = LOW_RANK / 2; // 128
    let mut s_low_h = [0.0f32; LOW_RANK];

    for tok in 0..batch_size {
        for (dst, &v) in s_low_h
            .iter_mut()
            .zip(hc_low[tok * LOW_RANK..(tok + 1) * LOW_RANK].iter())
        {
            let x = v * 0.25f32;
            let silu = x / (1.0f32 + (-x).exp());
            *dst = f16::from_f32(silu).to_f32();
        }
        let normed_tok = &hc_normed[tok * TOTAL_DIM..(tok + 1) * TOTAL_DIM];
        let out_tok = &mut x_out[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE];

        for (col, out_slot) in out_tok.iter_mut().enumerate() {
            let mut contrib = 0.0f32;
            for s in 0..HC_COUNT {
                let row = s * HIDDEN_SIZE + col;
                let w_row = &up_proj.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
                let s_row = &up_proj.block_scales[row * groups..(row + 1) * groups];
                let mut acc = 0.0f32;
                for g in 0..groups {
                    let sc = decode_fp8_e4m3(s_row[g]);
                    let x_blk = &s_low_h[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
                    let byte_base = g * (NVFP4_GROUP_SIZE / 2);
                    let mut a_lo = f16::ZERO;
                    let mut a_hi = f16::ZERO;
                    for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                        let b = w_row[byte_base + pair];
                        let w0 = decode_nvfp4_e2m1(b & 0x0F);
                        let w1 = decode_nvfp4_e2m1(b >> 4);
                        a_lo = f16::from_f32(w0.mul_add(x_blk[pair * 2], a_lo.to_f32()));
                        a_hi = f16::from_f32(w1.mul_add(x_blk[pair * 2 + 1], a_hi.to_f32()));
                    }
                    acc = (a_lo.to_f32() + a_hi.to_f32()).mul_add(sc, acc);
                }
                let gate = 1.0f32 / (1.0f32 + (-(acc * up_proj.tensor_scale)).exp());
                contrib = gate.mul_add(normed_tok[row], contrib);
            }
            *out_slot = contrib * 0.25f32;
        }
    }

    if let Some(fp16_buf) = x_out_fp16 {
        check_len("x_out_fp16", batch_size * HIDDEN_SIZE, fp16_buf.len())?;
        for (dst, &val) in fp16_buf.iter_mut().zip(x_out.iter()) {
            *dst = f16::from_f32(val);
        }
    }
    Ok(())
}

/// CPU reference matching V7-P3 L2-resident shortlist `lm_head` + fused Stage-1 argmax
/// (`gemv_nvfp4_lmhead_shortlist_argmax_b1_sm120` with persistent `num_blocks` blocks feeding
/// `gpu_argmax_batch_vocab_reduce`).
pub fn gemv_nvfp4_lmhead_shortlist_argmax_b1_ref(
    weight: &Nvfp4WeightView<'_>,
    x_f32: &[f32],
    shortlist_ids: &[i32],
    num_blocks: usize,
) -> Result<(Vec<f32>, Vec<i32>, i32, f32)> {
    weight.validate("lmhead_shortlist_weight")?;
    if num_blocks == 0 {
        return Err(KernelError::InvalidArgument(
            "num_blocks must be non-zero".to_string(),
        ));
    }
    let k = weight.cols;
    check_len("x_f32", k, x_f32.len())?;

    let x_h: Vec<f32> = x_f32.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    let groups = k / NVFP4_GROUP_SIZE;
    let bytes_per_row = k / 2;

    let mut partial_vals = vec![f32::NEG_INFINITY; num_blocks];
    let mut partial_ids = vec![i32::MAX; num_blocks];

    let stride = num_blocks * 4;
    for blk in 0..num_blocks {
        let mut blk_v = f32::NEG_INFINITY;
        let mut blk_i = i32::MAX;
        for warp in 0..4 {
            let mut idx = blk * 4 + warp;
            while idx < shortlist_ids.len() {
                let row_i32 = shortlist_ids[idx];
                if row_i32 < 0 || (row_i32 as usize) >= weight.rows {
                    return Err(KernelError::OutOfBounds {
                        name: "shortlist_ids",
                        index: row_i32.max(0) as usize,
                        limit: weight.rows,
                    });
                }
                let row = row_i32 as usize;
                let w_row = &weight.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
                let s_row = &weight.block_scales[row * groups..(row + 1) * groups];
                let mut acc = 0.0f32;
                for g in 0..groups {
                    let sc = decode_fp8_e4m3(s_row[g]);
                    let x_blk = &x_h[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
                    let byte_base = g * (NVFP4_GROUP_SIZE / 2);
                    let mut a_lo = f16::ZERO;
                    let mut a_hi = f16::ZERO;
                    for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                        let b = w_row[byte_base + pair];
                        let w0 = decode_nvfp4_e2m1(b & 0x0F);
                        let w1 = decode_nvfp4_e2m1(b >> 4);
                        a_lo = f16::from_f32(w0.mul_add(x_blk[pair * 2], a_lo.to_f32()));
                        a_hi = f16::from_f32(w1.mul_add(x_blk[pair * 2 + 1], a_hi.to_f32()));
                    }
                    acc = (a_lo.to_f32() + a_hi.to_f32()).mul_add(sc, acc);
                }
                let val = acc * weight.tensor_scale;
                if val > blk_v || (val == blk_v && row_i32 < blk_i) {
                    blk_v = val;
                    blk_i = row_i32;
                }
                idx += stride;
            }
        }
        partial_vals[blk] = blk_v;
        partial_ids[blk] = blk_i;
    }

    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = i32::MAX;
    for blk in 0..num_blocks {
        let v = partial_vals[blk];
        let id = partial_ids[blk];
        if v > best_v || (v == best_v && id < best_i) {
            best_v = v;
            best_i = id;
        }
    }
    Ok((partial_vals, partial_ids, best_i, best_v))
}

/// Output and conv1d state/checkpoint buffers for V7-P5 `fused_gdn_in_proj_4way_conv_sm120`.
pub struct GdnInProj4WayConvIo<'a> {
    pub conv_w: &'a [bf16],
    pub conv_state: &'a mut [f32],
    pub conv_ckpt_base: Option<&'a mut [f32]>,
    pub conv_ckpt_slot_stride_elems: usize,
    pub y_qkv: &'a mut [f32],
    pub y_z: &'a mut [f32],
    pub y_a: &'a mut [f32],
    pub y_b: &'a mut [f32],
}

/// CPU reference matching V7-P5 `fused_gdn_in_proj_4way_conv_sm120` across `B = 1..=8`:
/// computes the 4-way GDN input projection, fuses 4-tap depthwise `conv1d + SiLU` in-register
/// on `y_qkv`, updates rolling `conv_state [N_qkv, 3]`, and emits optional per-token
/// `conv_ckpt_base` snapshots for every intermediate token `t < B - 1`.
pub fn fused_gdn_in_proj_4way_conv_ref(
    weights: &GdnInProj4WayWeights<'_>,
    x_f32: &[f32],
    batch_size: usize,
    io: &mut GdnInProj4WayConvIo<'_>,
) -> Result<()> {
    let n_qkv = weights.qkv.rows;
    check_gdn_conv_io(io, n_qkv, batch_size)?;
    let mut proj_out = GdnInProj4WayOut {
        y_qkv: io.y_qkv,
        y_z: io.y_z,
        y_a: io.y_a,
        y_b: io.y_b,
    };
    fused_gdn_in_proj_4way_ref(weights, x_f32, batch_size, &mut proj_out)?;
    apply_gdn_conv1d_silu(io, n_qkv, batch_size);
    Ok(())
}

fn check_gdn_conv_io(io: &GdnInProj4WayConvIo<'_>, n_qkv: usize, batch_size: usize) -> Result<()> {
    check_len("conv_w", n_qkv * 4, io.conv_w.len())?;
    check_len("conv_state", n_qkv * 3, io.conv_state.len())?;

    if let Some(ref ckpt) = io.conv_ckpt_base
        && batch_size > 1
    {
        if io.conv_ckpt_slot_stride_elems < n_qkv * 3 {
            return Err(KernelError::InvalidArgument(format!(
                "conv_ckpt_slot_stride_elems ({}) must be >= {}",
                io.conv_ckpt_slot_stride_elems,
                n_qkv * 3
            )));
        }
        let min_ckpt = (batch_size - 2)
            .checked_mul(io.conv_ckpt_slot_stride_elems)
            .and_then(|v| v.checked_add(n_qkv * 3))
            .ok_or_else(|| KernelError::InvalidArgument("conv_ckpt size overflow".into()))?;
        if ckpt.len() < min_ckpt {
            return Err(KernelError::ShapeMismatch {
                name: "conv_ckpt_base",
                expected: min_ckpt,
                actual: ckpt.len(),
            });
        }
    }
    Ok(())
}

/// In-place 4-tap causal depthwise `conv1d + SiLU` over the pre-conv `io.y_qkv`, rolling
/// `conv_state [N_qkv, 3]` forward and snapshotting it after every token `t < B - 1`.
fn apply_gdn_conv1d_silu(io: &mut GdnInProj4WayConvIo<'_>, n_qkv: usize, batch_size: usize) {
    for ch in 0..n_qkv {
        let w0 = io.conv_w[ch * 4].to_f32();
        let w1 = io.conv_w[ch * 4 + 1].to_f32();
        let w2 = io.conv_w[ch * 4 + 2].to_f32();
        let w3 = io.conv_w[ch * 4 + 3].to_f32();
        let st_off = ch * 3;
        let mut s0 = io.conv_state[st_off];
        let mut s1 = io.conv_state[st_off + 1];
        let mut s2 = io.conv_state[st_off + 2];

        for t in 0..batch_size {
            let idx = t * n_qkv + ch;
            let cur = io.y_qkv[idx];
            let y = s0.mul_add(w0, s1.mul_add(w1, s2.mul_add(w2, cur * w3)));
            s0 = s1;
            s1 = s2;
            s2 = cur;
            if t + 1 < batch_size
                && let Some(ref mut ckpt) = io.conv_ckpt_base
            {
                let c_off = t * io.conv_ckpt_slot_stride_elems + st_off;
                ckpt[c_off] = s0;
                ckpt[c_off + 1] = s1;
                ckpt[c_off + 2] = s2;
            }
            io.y_qkv[idx] = y / (1.0f32 + (-y).exp());
        }

        io.conv_state[st_off] = s0;
        io.conv_state[st_off + 1] = s1;
        io.conv_state[st_off + 2] = s2;
    }
}

/// CPU reference matching V7-P5 multi-split batched FP8 full attention
/// (`fused_full_attn_decode_fp8_d256_batched_devpos` + `full_attn_splitkv_reduce_fp16_d256`)
/// across `B = 1..=8` with dual F32 + optional FP16 output.
pub fn fp8_kv_decode_splitk_fp16_attention(
    params: &Fp8KvAttnParams,
    num_splits: usize,
    io: &mut Fp8KvAttnIo<'_>,
    out_fp16: Option<&mut [f16]>,
) -> Result<()> {
    fp8_kv_decode_splitk_attention(params, num_splits, io)?;
    if let Some(fp16_buf) = out_fp16 {
        check_len("out_fp16", io.out.len(), fp16_buf.len())?;
        for (dst, &val) in fp16_buf.iter_mut().zip(io.out.iter()) {
            *dst = f16::from_f32(val);
        }
    }
    Ok(())
}

/// Quantize FP32 prefill activations `[rows, cols]` into NVFP4 E2M1 zero-padded to
/// `[m_padded, cols / 2]` (for bucketed `b_gemm % 16 == 0` cuBLASLt prefill) and `128 x 4`
/// swizzled FP8 E4M3 block-16 scales `[pad128(max(rows, m_padded)), pad4(cols / 16)]`, matching
/// `quantize_f32_to_nvfp4_block16_swizzled_padded` in `qwen4_sm120.cu`.
pub fn quantize_f32_to_nvfp4_block16_swizzled_padded(
    rows: usize,
    m_padded: usize,
    cols: usize,
    data: &[f32],
    tensor_scale: f32,
) -> Result<QuantizedNvfp4Activations> {
    let eff_m_padded = rows.max(m_padded);
    let mut quant = quantize_f32_to_nvfp4_block16_swizzled(rows, cols, data, tensor_scale)?;
    let target_packed = eff_m_padded * (cols / 2);
    if quant.packed_data.len() < target_packed {
        quant.packed_data.resize(target_packed, 0u8);
    }
    let padded_rows = eff_m_padded.div_ceil(128) * 128;
    if padded_rows > quant.padded_rows {
        quant.padded_rows = padded_rows;
        quant
            .swizzled_scales
            .resize(padded_rows * quant.padded_k_blocks, 0u8);
    }
    Ok(quant)
}

/// CPU reference matching `splice_ple_conv_state_after_reject_gpu` in `qwen4_sm120.cu`:
/// splices `live[c, 0..9] = pre[c, adv..9] ++ post[c, 9 - verify_b .. 9 - verify_b + adv]`.
pub fn splice_ple_conv_state_after_reject_ref(
    pre: &[f32],
    post: &[f32],
    verify_b: usize,
    adv: usize,
    live: &mut [f32],
) -> Result<()> {
    if pre.is_empty() || !pre.len().is_multiple_of(9) {
        return Err(KernelError::InvalidArgument(format!(
            "pre len ({}) must be a non-zero multiple of 9",
            pre.len()
        )));
    }
    check_len("post", pre.len(), post.len())?;
    check_len("live", pre.len(), live.len())?;
    if !(2..=8).contains(&verify_b) || adv == 0 || adv >= verify_b {
        return Err(KernelError::InvalidArgument(format!(
            "invalid verify_b={verify_b}, adv={adv} (expected 2<=verify_b<=8 and 1<=adv<verify_b)"
        )));
    }

    let keep_pre = 9 - adv;
    let post_g0_off = 9 - verify_b;
    let channels = pre.len() / 9;
    for c in 0..channels {
        let base = c * 9;
        let mut out = [0.0f32; 9];
        for (k, slot) in out.iter_mut().enumerate() {
            if k < keep_pre {
                *slot = pre[base + adv + k];
            } else {
                *slot = post[base + post_g0_off + (k - keep_pre)];
            }
        }
        live[base..base + 9].copy_from_slice(&out);
    }
    Ok(())
}

/// In-place aliasing variant matching `splice_ple_conv_state_after_reject_gpu` when
/// `ple_conv_live == ple_conv_post` (buffers all 9 taps in locals before overwriting).
pub fn splice_ple_conv_state_after_reject_inplace_ref(
    pre: &[f32],
    post_and_live: &mut [f32],
    verify_b: usize,
    adv: usize,
) -> Result<()> {
    if pre.is_empty() || !pre.len().is_multiple_of(9) {
        return Err(KernelError::InvalidArgument(format!(
            "pre len ({}) must be a non-zero multiple of 9",
            pre.len()
        )));
    }
    check_len("post_and_live", pre.len(), post_and_live.len())?;
    if !(2..=8).contains(&verify_b) || adv == 0 || adv >= verify_b {
        return Err(KernelError::InvalidArgument(format!(
            "invalid verify_b={verify_b}, adv={adv} (expected 2<=verify_b<=8 and 1<=adv<verify_b)"
        )));
    }

    let keep_pre = 9 - adv;
    let post_g0_off = 9 - verify_b;
    let channels = pre.len() / 9;
    for c in 0..channels {
        let base = c * 9;
        let mut out = [0.0f32; 9];
        for (k, slot) in out.iter_mut().enumerate() {
            if k < keep_pre {
                *slot = pre[base + adv + k];
            } else {
                *slot = post_and_live[base + post_g0_off + (k - keep_pre)];
            }
        }
        post_and_live[base..base + 9].copy_from_slice(&out);
    }
    Ok(())
}

/// Exact Salmon et al. (2011) Philox-4x32-10 uniform float in `[0.0, 1.0)` matching
/// `philox_u01_sm120` in `qwen4_sm120.cu` bit-for-bit.
pub fn philox_u01_ref(seed_lo: u32, seed_hi: u32, step: u32, substream: u32) -> f32 {
    const M0: u32 = 0xD251_1F53;
    const M1: u32 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;

    let mut c0 = step;
    let mut c1 = substream;
    let mut c2 = 0u32;
    let mut c3 = 0u32;
    let mut k0 = seed_lo;
    let mut k1 = seed_hi;

    for _ in 0..10 {
        let p0 = u64::from(M0) * u64::from(c0);
        let p1 = u64::from(M1) * u64::from(c2);
        let hi0 = (p0 >> 32) as u32;
        let lo0 = p0 as u32;
        let hi1 = (p1 >> 32) as u32;
        let lo1 = p1 as u32;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 = k0.wrapping_add(W0);
        k1 = k1.wrapping_add(W1);
    }
    ((c0 >> 8) as f32) * (1.0f32 / 16_777_216.0f32)
}

/// Parameters for `gpu_topk_softmax_filter_reduce_ref`, mirroring `d_sample_f32` + `d_rng_u32`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopKFilterParams {
    pub inv_temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub rng_step: u32,
    pub rng_substream: u32,
    pub top_k_eff: usize,
}

/// Output buffers produced by `gpu_topk_softmax_filter_reduce_ref`.
#[derive(Debug, Clone, PartialEq)]
pub struct TopKFilterOut {
    pub ids: Vec<i32>,
    pub probs: Vec<f32>,
    pub lens: Vec<i32>,
    pub sampled_ids: Vec<i32>,
}

fn descending_topk_cmp(a: &(f32, i32), b: &(f32, i32)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

/// CPU reference matching `gemv_nvfp4_lmhead_topk_batched_sm120`: computes NVFP4 FP16-activation
/// logits across `B = 1..=8` and emits `num_partials` descending partial Top-K lists per token.
pub fn gemv_nvfp4_lmhead_topk_batched_ref(
    lm_head: &Nvfp4Matrix,
    x_f32: &[f32],
    batch_size: usize,
    top_k: usize,
    num_partials: usize,
) -> Result<(Vec<f32>, Vec<i32>)> {
    if batch_size == 0 || batch_size > 8 || top_k == 0 || num_partials == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size (1..=8), top_k (>0), and num_partials (>0) required".into(),
        ));
    }
    let k_dim = lm_head.cols;
    let vocab = lm_head.rows;
    check_len("x_f32", batch_size * k_dim, x_f32.len())?;

    let eff_k = top_k.min(32);
    let mut partial_vals = vec![f32::NEG_INFINITY; batch_size * num_partials * top_k];
    let mut partial_ids = vec![-1i32; batch_size * num_partials * top_k];

    for b in 0..batch_size {
        let x_fp16: Vec<f32> = x_f32[b * k_dim..(b + 1) * k_dim]
            .iter()
            .map(|&v| f16::from_f32(v).to_f32())
            .collect();
        let mut logits = vec![0.0f32; vocab];
        nvfp4_gemv(&x_fp16, &lm_head.as_view(), &mut logits)?;

        for blk in 0..num_partials {
            let mut cands: Vec<(f32, i32)> = Vec::new();
            let stride = num_partials * 4;
            for w in 0..4 {
                let mut row = blk * 4 + w;
                while row < vocab {
                    cands.push((logits[row], row as i32));
                    row += stride;
                }
            }
            cands.sort_by(descending_topk_cmp);
            let out_base = (b * num_partials + blk) * top_k;
            for (r, &(val, id)) in cands.iter().take(eff_k).enumerate() {
                partial_vals[out_base + r] = val;
                partial_ids[out_base + r] = id;
            }
        }
    }

    Ok((partial_vals, partial_ids))
}

/// CPU reference matching `gemv_nvfp4_lmhead_shortlist_topk_b1_sm120` for `B = 1` shortlist Top-K.
pub fn gemv_nvfp4_lmhead_shortlist_topk_b1_ref(
    lm_head: &Nvfp4Matrix,
    x_f32: &[f32],
    shortlist_ids: &[i32],
    top_k: usize,
    num_partials: usize,
) -> Result<(Vec<f32>, Vec<i32>)> {
    if shortlist_ids.is_empty() || top_k == 0 || num_partials == 0 {
        return Err(KernelError::InvalidArgument(
            "shortlist_ids (non-empty), top_k (>0), and num_partials (>0) required".into(),
        ));
    }
    let k_dim = lm_head.cols;
    check_len("x_f32", k_dim, x_f32.len())?;

    let x_fp16: Vec<f32> = x_f32.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    let mut full_logits = vec![0.0f32; lm_head.rows];
    nvfp4_gemv(&x_fp16, &lm_head.as_view(), &mut full_logits)?;

    let eff_k = top_k.min(32);
    let mut partial_vals = vec![f32::NEG_INFINITY; num_partials * top_k];
    let mut partial_ids = vec![-1i32; num_partials * top_k];
    let stride = num_partials * 4;

    for blk in 0..num_partials {
        let mut cands: Vec<(f32, i32)> = Vec::new();
        for w in 0..4 {
            let mut idx = blk * 4 + w;
            while idx < shortlist_ids.len() {
                let row = shortlist_ids[idx];
                if row < 0 || (row as usize) >= lm_head.rows {
                    return Err(KernelError::OutOfBounds {
                        name: "shortlist_ids",
                        index: row.max(0) as usize,
                        limit: lm_head.rows,
                    });
                }
                cands.push((full_logits[row as usize], row));
                idx += stride;
            }
        }
        cands.sort_by(descending_topk_cmp);
        let out_base = blk * top_k;
        for (r, &(val, id)) in cands.iter().take(eff_k).enumerate() {
            partial_vals[out_base + r] = val;
            partial_ids[out_base + r] = id;
        }
    }

    Ok((partial_vals, partial_ids))
}

/// CPU reference matching `gpu_topk_softmax_filter_reduce` in `qwen4_sm120.cu`.
pub fn gpu_topk_softmax_filter_reduce_ref(
    partial_vals: &[f32],
    partial_ids: &[i32],
    batch_size: usize,
    num_partials: usize,
    partial_top_k: usize,
    params: &TopKFilterParams,
) -> Result<TopKFilterOut> {
    if batch_size == 0 || num_partials == 0 || partial_top_k == 0 {
        return Err(KernelError::InvalidArgument(
            "batch_size, num_partials, and partial_top_k must be > 0".into(),
        ));
    }
    let batch_stride = num_partials * partial_top_k;
    check_len("partial_vals", batch_size * batch_stride, partial_vals.len())?;
    check_len("partial_ids", batch_size * batch_stride, partial_ids.len())?;

    let max_k = partial_top_k.min(32);
    let mut k_eff = if params.top_k_eff == 0 {
        max_k
    } else {
        params.top_k_eff.min(max_k)
    };
    if params.inv_temp <= 0.0 {
        k_eff = 1;
    }

    let mut out_ids = vec![-1i32; batch_size * 32];
    let mut out_probs = vec![0.0f32; batch_size * 32];
    let mut out_lens = vec![0i32; batch_size];
    let mut out_sampled_ids = vec![-1i32; batch_size];

    for b in 0..batch_size {
        let base = b * batch_stride;
        let mut cands: Vec<(f32, i32)> = partial_vals[base..base + batch_stride]
            .iter()
            .zip(partial_ids[base..base + batch_stride].iter())
            .filter_map(|(&v, &id)| {
                if id >= 0 && id != i32::MAX && v.is_finite() {
                    Some((v, id))
                } else {
                    None
                }
            })
            .collect();
        cands.sort_by(descending_topk_cmp);
        cands.truncate(k_eff);

        let valid_k = cands.len();
        if params.inv_temp <= 0.0 || valid_k <= 1 {
            let m = usize::from(valid_k > 0);
            out_lens[b] = m as i32;
            if m == 1 {
                out_ids[b * 32] = cands[0].1;
                out_probs[b * 32] = 1.0;
                out_sampled_ids[b] = cands[0].1;
            }
            continue;
        }

        let v_max = cands[0].0;
        let mut probs: Vec<f32> = cands
            .iter()
            .map(|&(v, _)| ((v - v_max) * params.inv_temp).exp())
            .collect();
        let sum_p: f32 = probs.iter().sum();
        if sum_p > 0.0 {
            for p in &mut probs {
                *p /= sum_p;
            }
        } else {
            probs[0] = 1.0;
            for p in probs.iter_mut().skip(1) {
                *p = 0.0;
            }
        }

        let p_max = probs[0];
        if params.min_p > 0.0 {
            for p in probs.iter_mut().skip(1) {
                if *p < params.min_p * p_max {
                    *p = 0.0;
                }
            }
        }

        let mut cdf = 0.0f32;
        let mut kept_ids = Vec::with_capacity(valid_k);
        let mut kept_probs = Vec::with_capacity(valid_k);
        for (i, (&(_, id), &p)) in cands.iter().zip(probs.iter()).enumerate() {
            let prev_cdf = cdf;
            cdf += p;
            let keep = i == 0 || (p > 0.0 && (params.top_p >= 1.0 || prev_cdf < params.top_p));
            if keep {
                kept_ids.push(id);
                kept_probs.push(p);
            }
        }

        let m = kept_ids.len();
        let renorm_sum: f32 = kept_probs.iter().sum();
        if renorm_sum > 0.0 {
            for p in &mut kept_probs {
                *p /= renorm_sum;
            }
        }
        out_lens[b] = m as i32;
        for i in 0..m {
            out_ids[b * 32 + i] = kept_ids[i];
            out_probs[b * 32 + i] = kept_probs[i];
        }

        let u = philox_u01_ref(
            params.seed_lo,
            params.seed_hi,
            params.rng_step.wrapping_add(b as u32),
            params.rng_substream,
        );
        let mut scdf = 0.0f32;
        let mut pick = m - 1;
        for (i, &p) in kept_probs.iter().enumerate() {
            scdf += p;
            if scdf > u {
                pick = i;
                break;
            }
        }
        out_sampled_ids[b] = kept_ids[pick];
    }

    Ok(TopKFilterOut {
        ids: out_ids,
        probs: out_probs,
        lens: out_lens,
        sampled_ids: out_sampled_ids,
    })
}

/// Sampling and RNG parameters for `gpu_mtp_stochastic_verify_ref`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StochasticVerifyParams {
    pub inv_temp: f32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub rng_step: u32,
}

/// CPU reference matching `gpu_mtp_stochastic_verify` in `qwen4_sm120.cu`: exact lossless
/// speculative rejection sampling for greedy (`inv_temp <= 0.0`), stochastic MTP drafts
/// (`draft_dist = Some(...)`), and point-mass JSON/N-gram drafts (`draft_dist = None` or `len=1, p=1.0`).
pub fn gpu_mtp_stochastic_verify_ref(
    target_ids: &[i32],
    target_probs: &[f32],
    target_lens: &[i32],
    draft_tokens: &[i32],
    draft_dist: Option<(&[i32], &[f32], &[i32])>,
    params: &StochasticVerifyParams,
) -> Result<Vec<i32>> {
    let k_drafts = draft_tokens.len();
    let b = k_drafts + 1;
    check_len("target_ids", b * 32, target_ids.len())?;
    check_len("target_probs", b * 32, target_probs.len())?;
    check_len("target_lens", b, target_lens.len())?;
    if let Some((d_ids, d_probs, d_lens)) = draft_dist {
        check_len("draft_ids", k_drafts * 32, d_ids.len())?;
        check_len("draft_probs", k_drafts * 32, d_probs.len())?;
        check_len("draft_lens", k_drafts, d_lens.len())?;
    }

    let mut accepted = Vec::with_capacity(b);
    if params.inv_temp <= 0.0 {
        for (j, &d_tok) in draft_tokens.iter().enumerate() {
            let tgt = target_ids[j * 32];
            accepted.push(tgt);
            if d_tok != tgt {
                return Ok(accepted);
            }
        }
        accepted.push(target_ids[k_drafts * 32]);
        return Ok(accepted);
    }

    for (j, &d_tok) in draft_tokens.iter().enumerate() {
        let t_len = (target_lens[j].clamp(0, 32)) as usize;
        let t_id_slice = &target_ids[j * 32..j * 32 + t_len];
        let t_p_slice = &target_probs[j * 32..j * 32 + t_len];
        let p_t: f32 = t_id_slice
            .iter()
            .zip(t_p_slice.iter())
            .filter_map(|(&id, &p)| (id == d_tok).then_some(p))
            .sum();

        let q_d: f32 = if let Some((d_ids, d_probs, d_lens)) = draft_dist {
            let d_len = (d_lens[j].clamp(0, 32)) as usize;
            d_ids[j * 32..j * 32 + d_len]
                .iter()
                .zip(d_probs[j * 32..j * 32 + d_len].iter())
                .filter_map(|(&id, &p)| (id == d_tok).then_some(p))
                .sum()
        } else {
            1.0
        };

        let u = philox_u01_ref(params.seed_lo, params.seed_hi, params.rng_step, j as u32);
        if q_d > 0.0 && u * q_d < p_t {
            accepted.push(d_tok);
        } else {
            let mut res = vec![0.0f32; t_len];
            let mut r_sum = 0.0f32;
            for i in 0..t_len {
                let tid = t_id_slice[i];
                let q_i = if let Some((d_ids, d_probs, d_lens)) = draft_dist {
                    let d_len = (d_lens[j].clamp(0, 32)) as usize;
                    d_ids[j * 32..j * 32 + d_len]
                        .iter()
                        .position(|&id| id == tid)
                        .map_or(0.0, |pos| d_probs[j * 32 + pos])
                } else if tid == d_tok {
                    1.0
                } else {
                    0.0
                };
                let r_i = (t_p_slice[i] - q_i).max(0.0);
                res[i] = r_i;
                r_sum += r_i;
            }
            let u2 = philox_u01_ref(
                params.seed_lo,
                params.seed_hi,
                params.rng_step,
                (j + 16) as u32,
            );
            let mut cdf = 0.0f32;
            let mut pick = t_len.saturating_sub(1);
            for i in 0..t_len {
                let p_i = if r_sum > 1e-12 {
                    res[i] / r_sum
                } else {
                    t_p_slice[i]
                };
                cdf += p_i;
                if cdf > u2 {
                    pick = i;
                    break;
                }
            }
            accepted.push(t_id_slice[pick]);
            return Ok(accepted);
        }
    }

    let t_len = (target_lens[k_drafts].clamp(1, 32)) as usize;
    let t_id_slice = &target_ids[k_drafts * 32..k_drafts * 32 + t_len];
    let t_p_slice = &target_probs[k_drafts * 32..k_drafts * 32 + t_len];
    let u_bonus = philox_u01_ref(params.seed_lo, params.seed_hi, params.rng_step, 31);
    let mut cdf = 0.0f32;
    let mut pick = t_len - 1;
    for (i, &p) in t_p_slice.iter().enumerate() {
        cdf += p;
        if cdf > u_bonus {
            pick = i;
            break;
        }
    }
    accepted.push(t_id_slice[pick]);
    Ok(accepted)
}

/// Output buffers produced by `moe_group_experts_ref`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeGroupExpertsOut {
    pub expert_counts: Vec<i32>,
    pub expert_offsets: Vec<i32>,
    pub sorted_tok_slot: Vec<i32>,
    pub active_experts: Vec<i32>,
}

/// CPU reference matching `moe_group_experts_sm120`.
pub fn moe_group_experts_ref(
    topk_ids: &[i32],
    batch_size: usize,
) -> Result<MoeGroupExpertsOut> {
    let total = batch_size * 8;
    check_len("topk_ids", total, topk_ids.len())?;

    let mut counts = vec![0i32; 256];
    for &e in topk_ids {
        if !(0..256).contains(&e) {
            return Err(KernelError::OutOfBounds {
                name: "topk_ids",
                index: e.max(0) as usize,
                limit: 256,
            });
        }
        counts[e as usize] += 1;
    }

    let mut offsets = vec![0i32; 257];
    let mut active = vec![0i32; 257];
    let mut cur = vec![0i32; 256];
    let mut off = 0i32;
    let mut n_act = 0usize;
    for e in 0..256 {
        offsets[e] = off;
        cur[e] = off;
        if counts[e] > 0 {
            active[n_act] = e as i32;
            n_act += 1;
        }
        off += counts[e];
    }
    offsets[256] = off;
    active[256] = n_act as i32;

    let mut sorted_tok_slot = vec![0i32; total];
    for (i, &e) in topk_ids.iter().enumerate() {
        let pos = cur[e as usize] as usize;
        cur[e as usize] += 1;
        sorted_tok_slot[pos] = i as i32;
    }

    Ok(MoeGroupExpertsOut {
        expert_counts: counts,
        expert_offsets: offsets,
        sorted_tok_slot,
        active_experts: active,
    })
}

// ============================================================================
// V9 CPU REFERENCES: Single-Graph Multi-Step MTP + Ping-Pong S_A/S_B ReplaySSM
// ============================================================================

/// Mutable output buffers updated by `mtp_advance_ctrl_ref`.
pub struct MtpAdvanceCtrlIo<'a> {
    pub d_mtp_ctrl: &'a mut [i32],
    pub d_draft_tokens: Option<&'a mut [i32]>,
    pub step_ids: Option<&'a [i32]>,
    pub step_probs: Option<&'a [f32]>,
    pub step_len: Option<i32>,
    pub draft_ids: Option<&'a mut [i32]>,
    pub draft_probs: Option<&'a mut [f32]>,
    pub draft_lens: Option<&'a mut [i32]>,
}

/// CPU reference matching `mtp_advance_ctrl_sm120`: updates `d_mtp_ctrl = [sampled_tok,
/// rope_pos + adv_kv_delta, kv_pos + adv_kv_delta]` and copies the step Top-K distribution into
/// `draft_*[step_idx]`.
pub fn mtp_advance_ctrl_ref(
    io: &mut MtpAdvanceCtrlIo<'_>,
    sampled_tok: i32,
    step_idx: usize,
    adv_kv_delta: i32,
) -> Result<()> {
    if io.d_mtp_ctrl.len() < 3 {
        return Err(KernelError::ShapeMismatch {
            name: "d_mtp_ctrl",
            expected: 3,
            actual: io.d_mtp_ctrl.len(),
        });
    }
    io.d_mtp_ctrl[0] = sampled_tok;
    io.d_mtp_ctrl[1] += adv_kv_delta;
    io.d_mtp_ctrl[2] += adv_kv_delta;

    if let Some(ref mut dtoks) = io.d_draft_tokens {
        if step_idx >= dtoks.len() {
            return Err(KernelError::OutOfBounds {
                name: "d_draft_tokens",
                index: step_idx,
                limit: dtoks.len(),
            });
        }
        dtoks[step_idx] = sampled_tok;
    }
    if let (Some(sl), Some(ref mut dlens)) = (io.step_len, io.draft_lens.as_deref_mut()) {
        if step_idx >= dlens.len() {
            return Err(KernelError::OutOfBounds {
                name: "draft_lens",
                index: step_idx,
                limit: dlens.len(),
            });
        }
        dlens[step_idx] = sl;
    }
    if let (Some(s_ids), Some(ref mut d_ids)) = (io.step_ids, io.draft_ids.as_deref_mut()) {
        check_len("step_ids", 32, s_ids.len())?;
        let off = step_idx * 32;
        if off + 32 > d_ids.len() {
            return Err(KernelError::OutOfBounds {
                name: "draft_ids",
                index: off + 32,
                limit: d_ids.len(),
            });
        }
        d_ids[off..off + 32].copy_from_slice(s_ids);
    }
    if let (Some(s_p), Some(ref mut d_p)) = (io.step_probs, io.draft_probs.as_deref_mut()) {
        check_len("step_probs", 32, s_p.len())?;
        let off = step_idx * 32;
        if off + 32 > d_p.len() {
            return Err(KernelError::OutOfBounds {
                name: "draft_probs",
                index: off + 32,
                limit: d_p.len(),
            });
        }
        d_p[off..off + 32].copy_from_slice(s_p);
    }
    Ok(())
}

/// Inputs and outputs for `fused_mtp_embed_and_norm_fp16_ref`.
pub struct MtpEmbedNormFp16Io<'a> {
    pub embed_w: &'a [bf16],
    pub tok_ids: &'a [i32],
    pub hc_streams: &'a [f32],
    pub norm_emb_w: &'a [bf16],
    pub norm_hid_w: &'a [bf16],
    pub emb_norm_fp16: &'a mut [f16],
    pub hid_norm_fp16: &'a mut [f16],
}

/// CPU reference matching `fused_mtp_embed_and_norm_fp16_sm120`: direct embedding lookup + Gemma
/// RMSNorm (`norm_emb_w`) -> `emb_norm_fp16 [sync_b, 2048]` and 4-stream grouped Gemma RMSNorm
/// (`norm_hid_w [4, 2048]`) -> `hid_norm_fp16 [sync_b, 4, 2048]`.
pub fn fused_mtp_embed_and_norm_fp16_ref(
    io: &mut MtpEmbedNormFp16Io<'_>,
    eps: f32,
    sync_b: usize,
) -> Result<()> {
    let h = HIDDEN_SIZE;
    check_len("tok_ids", sync_b, io.tok_ids.len())?;
    check_len("hc_streams", sync_b * 4 * h, io.hc_streams.len())?;
    check_len("norm_emb_w", h, io.norm_emb_w.len())?;
    check_len("norm_hid_w", 4 * h, io.norm_hid_w.len())?;
    check_len("emb_norm_fp16", sync_b * h, io.emb_norm_fp16.len())?;
    check_len("hid_norm_fp16", sync_b * 4 * h, io.hid_norm_fp16.len())?;

    let vocab = io.embed_w.len() / h;
    for b in 0..sync_b {
        let tok = io.tok_ids[b];
        if tok < 0 || (tok as usize) >= vocab {
            return Err(KernelError::OutOfBounds {
                name: "tok_ids",
                index: tok.max(0) as usize,
                limit: vocab,
            });
        }
        let e_base = (tok as usize) * h;
        let mut sq_e = 0.0f32;
        for d in 0..h {
            let v = io.embed_w[e_base + d].to_f32();
            sq_e += v * v;
        }
        let inv_e = 1.0f32 / (sq_e / h as f32 + eps).sqrt();
        for d in 0..h {
            let v = io.embed_w[e_base + d].to_f32();
            let g = 1.0f32 + io.norm_emb_w[d].to_f32();
            io.emb_norm_fp16[b * h + d] = f16::from_f32(v * inv_e * g);
        }

        for s in 0..4 {
            let h_base = (b * 4 + s) * h;
            let w_base = s * h;
            let mut sq_h = 0.0f32;
            for d in 0..h {
                let v = io.hc_streams[h_base + d];
                sq_h += v * v;
            }
            let inv_h = 1.0f32 / (sq_h / h as f32 + eps).sqrt();
            for d in 0..h {
                let v = io.hc_streams[h_base + d];
                let g = 1.0f32 + io.norm_hid_w[w_base + d].to_f32();
                io.hid_norm_fp16[h_base + d] = f16::from_f32(v * inv_h * g);
            }
        }
    }
    Ok(())
}

/// CPU reference matching `fused_mtp_fc_add_hc_sm120`: computes NVFP4 `fc_embedding` on
/// `emb_norm_fp16 [sync_b, 2048]` and `fc_hidden` on `hid_norm_fp16 [sync_b, 4, 2048]`, writing
/// `hc_out[b, s, d] = fc_hid[b, s, d] + fc_emb[b, d]`.
pub fn fused_mtp_fc_add_hc_ref(
    w_emb: &Nvfp4WeightView<'_>,
    w_hid: &Nvfp4WeightView<'_>,
    emb_norm_fp16: &[f16],
    hid_norm_fp16: &[f16],
    hc_out: &mut [f32],
    sync_b: usize,
) -> Result<()> {
    let h = HIDDEN_SIZE;
    if w_emb.rows != h || w_emb.cols != h {
        return Err(KernelError::InvalidArgument(format!(
            "w_emb must be [{h}, {h}], got [{}, {}]",
            w_emb.rows, w_emb.cols
        )));
    }
    if w_hid.rows != h || w_hid.cols != h {
        return Err(KernelError::InvalidArgument(format!(
            "w_hid must be [{h}, {h}], got [{}, {}]",
            w_hid.rows, w_hid.cols
        )));
    }
    check_len("emb_norm_fp16", sync_b * h, emb_norm_fp16.len())?;
    check_len("hid_norm_fp16", sync_b * 4 * h, hid_norm_fp16.len())?;
    check_len("hc_out", sync_b * 4 * h, hc_out.len())?;

    let mut x_tmp = vec![0.0f32; h];
    let mut emb_y = vec![0.0f32; h];
    let mut hid_y = vec![0.0f32; h];

    for b in 0..sync_b {
        for d in 0..h {
            x_tmp[d] = emb_norm_fp16[b * h + d].to_f32();
        }
        nvfp4_gemv(&x_tmp, w_emb, &mut emb_y)?;

        for s in 0..4 {
            let base = (b * 4 + s) * h;
            for d in 0..h {
                x_tmp[d] = hid_norm_fp16[base + d].to_f32();
            }
            nvfp4_gemv(&x_tmp, w_hid, &mut hid_y)?;
            for d in 0..h {
                hc_out[base + d] = hid_y[d] + emb_y[d];
            }
        }
    }
    Ok(())
}

/// Inputs and outputs for `fused_linear_attn_verify_pingpong_sm120_d128_ref`.
pub struct GdnSm120VerifyPingPongIo<'a> {
    pub qkv: &'a [f32],
    pub a_proj: &'a [f32],
    pub b_proj: &'a [f32],
    pub a_log: &'a [bf16],
    pub dt_bias: &'a [bf16],
    pub ssm_in: &'a [bf16],
    pub ssm_out: &'a mut [bf16],
    pub raw_out: &'a mut [f32],
    pub replay_kv_log: Option<&'a mut [bf16]>,
    pub replay_gb_log: Option<&'a mut [f32]>,
}

/// CPU reference matching V9 `fused_linear_attn_verify_pingpong_sm120_d128`: reads `ssm_in`
/// (`S_live`) without modifying it, writes ONLY the final post-(B-1) state into `ssm_out`
/// (`S_alt`), and logs compact normalized `(k_norm [16,128], v [32,128])` BF16 + `(g [32],
/// beta [32])` F32 for `t = 0..B-2`.
pub fn fused_linear_attn_verify_pingpong_sm120_d128_ref(
    num_tokens: usize,
    io: &mut GdnSm120VerifyPingPongIo<'_>,
) -> Result<()> {
    let nk = LINEAR_NUM_KEY_HEADS; // 16
    let nv = LINEAR_NUM_VALUE_HEADS; // 32
    let dk = LINEAR_KEY_HEAD_DIM; // 128
    let dv = LINEAR_VALUE_HEAD_DIM; // 128
    let qkv_stride = nk * dk + nk * dk + nv * dv; // 8192
    let layer_state_elems = nv * dk * dv; // 524,288

    check_len("qkv", num_tokens * qkv_stride, io.qkv.len())?;
    check_len("a_proj", num_tokens * nv, io.a_proj.len())?;
    check_len("b_proj", num_tokens * nv, io.b_proj.len())?;
    check_len("a_log", nv, io.a_log.len())?;
    check_len("dt_bias", nv, io.dt_bias.len())?;
    check_len("ssm_in", layer_state_elems, io.ssm_in.len())?;
    check_len("ssm_out", layer_state_elems, io.ssm_out.len())?;
    check_len("raw_out", num_tokens * nv * dv, io.raw_out.len())?;

    if num_tokens > 1 {
        if let Some(ref kv_log) = io.replay_kv_log {
            check_len("replay_kv_log", (num_tokens - 1) * 48 * dk, kv_log.len())?;
        }
        if let Some(ref gb_log) = io.replay_gb_log {
            check_len("replay_gb_log", (num_tokens - 1) * 64, gb_log.len())?;
        }
    }

    let q_scale = 1.0f32 / (dk as f32).sqrt();
    let tiles_per_head = dv / 8;

    let mut tile_state = vec![0.0f32; dk * 8];
    let mut pred_v = [0.0f32; 8];
    let mut delta = [0.0f32; 8];
    let mut y_tile = [0.0f32; 8];

    for vh in 0..nv {
        let kh = vh >> 1;
        let a_exp = -io.a_log[vh].to_f32().exp();
        let dt_b = io.dt_bias[vh].to_f32();
        let head_state_base = vh * dk * dv;

        for tile in 0..tiles_per_head {
            let dv_base = tile * 8;
            for ki in 0..dk {
                let src_row = head_state_base + ki * dv + dv_base;
                for c in 0..8 {
                    tile_state[ki * 8 + c] = io.ssm_in[src_row + c].to_f32();
                }
            }

            for t in 0..num_tokens {
                let qkv_t = &io.qkv[t * qkv_stride..(t + 1) * qkv_stride];
                let q_src = &qkv_t[kh * dk..(kh + 1) * dk];
                let k_src = &qkv_t[2048 + kh * dk..2048 + (kh + 1) * dk];

                let mut q_sq = 0.0f32;
                let mut k_sq = 0.0f32;
                for ki in 0..dk {
                    q_sq += q_src[ki] * q_src[ki];
                    k_sq += k_src[ki] * k_src[ki];
                }
                let q_inv = (1.0f32 / (q_sq + 1e-6f32).sqrt()) * q_scale;
                let k_inv = 1.0f32 / (k_sq + 1e-6f32).sqrt();

                let x_a = io.a_proj[t * nv + vh] + dt_b;
                let sp = if x_a > 20.0 { x_a } else { x_a.exp().ln_1p() };
                let decay = (a_exp * sp).exp();
                let beta = 1.0f32 / (1.0f32 + (-io.b_proj[t * nv + vh]).exp());

                if t + 1 < num_tokens {
                    if let Some(ref mut kv_log) = io.replay_kv_log {
                        let kv_t_base = t * 48 * dk;
                        if (vh & 1) == 0 && tile == 0 {
                            for ki in 0..dk {
                                kv_log[kv_t_base + kh * dk + ki] = bf16::from_f32(k_src[ki] * k_inv);
                            }
                        }
                        for c in 0..8 {
                            kv_log[kv_t_base + (16 + vh) * dk + dv_base + c] =
                                bf16::from_f32(qkv_t[4096 + vh * dv + dv_base + c]);
                        }
                    }
                    if let Some(ref mut gb_log) = io.replay_gb_log
                        && tile == 0
                    {
                        let gb_t_base = t * 64;
                        gb_log[gb_t_base + vh] = decay;
                        gb_log[gb_t_base + 32 + vh] = beta;
                    }
                }

                pred_v.fill(0.0);
                for (ki, &k_raw) in k_src.iter().enumerate() {
                    let k_val = k_raw * k_inv;
                    let row = &mut tile_state[ki * 8..(ki + 1) * 8];
                    for c in 0..8 {
                        let s_dec = row[c] * decay;
                        row[c] = s_dec;
                        pred_v[c] += s_dec * k_val;
                    }
                }

                let v_tile = &qkv_t[4096 + vh * dv + dv_base..4096 + vh * dv + dv_base + 8];
                for c in 0..8 {
                    delta[c] = beta * (v_tile[c] - pred_v[c]);
                }

                y_tile.fill(0.0);
                for ki in 0..dk {
                    let k_val = k_src[ki] * k_inv;
                    let q_val = q_src[ki] * q_inv;
                    let row = &mut tile_state[ki * 8..(ki + 1) * 8];
                    for c in 0..8 {
                        let s_new = row[c] + k_val * delta[c];
                        row[c] = s_new;
                        y_tile[c] += s_new * q_val;
                    }
                }

                let out_dst = &mut io.raw_out[t * 4096 + vh * dv + dv_base..t * 4096 + vh * dv + dv_base + 8];
                out_dst.copy_from_slice(&y_tile);
            }

            for ki in 0..dk {
                let dst_row = head_state_base + ki * dv + dv_base;
                for c in 0..8 {
                    io.ssm_out[dst_row + c] = bf16::from_f32(tile_state[ki * 8 + c]);
                }
            }
        }
    }

    Ok(())
}

/// CPU reference matching V9 `gdn_replay_all30_sm120`: replays `adv` steps from `ssm_in_pool`
/// using the compact per-layer `(k_norm, v)` BF16 and `(g, beta)` F32 logs into `ssm_out_pool`
/// across all `num_layers` GDN linear layers.
pub fn gdn_replay_all30_sm120_ref(
    ssm_in_pool: &[bf16],
    ssm_out_pool: &mut [bf16],
    replay_kv_pool: &[bf16],
    replay_gb_pool: &[f32],
    num_layers: usize,
    max_log_steps: usize,
    adv: usize,
) -> Result<()> {
    let nv = LINEAR_NUM_VALUE_HEADS; // 32
    let dk = LINEAR_KEY_HEAD_DIM; // 128
    let dv = LINEAR_VALUE_HEAD_DIM; // 128
    let ssm_layer_stride = nv * dk * dv;
    let kv_layer_stride = max_log_steps * 48 * dk;
    let gb_layer_stride = max_log_steps * 64;

    check_len("ssm_in_pool", num_layers * ssm_layer_stride, ssm_in_pool.len())?;
    check_len("ssm_out_pool", num_layers * ssm_layer_stride, ssm_out_pool.len())?;
    check_len("replay_kv_pool", num_layers * kv_layer_stride, replay_kv_pool.len())?;
    check_len("replay_gb_pool", num_layers * gb_layer_stride, replay_gb_pool.len())?;

    let steps = adv.min(max_log_steps);
    let mut head_state = vec![0.0f32; dk * dv];
    let mut pred_v = vec![0.0f32; dv];

    for layer in 0..num_layers {
        let ssm_in_l = &ssm_in_pool[layer * ssm_layer_stride..(layer + 1) * ssm_layer_stride];
        let ssm_out_l = &mut ssm_out_pool[layer * ssm_layer_stride..(layer + 1) * ssm_layer_stride];
        let kv_l = &replay_kv_pool[layer * kv_layer_stride..(layer + 1) * kv_layer_stride];
        let gb_l = &replay_gb_pool[layer * gb_layer_stride..(layer + 1) * gb_layer_stride];

        for vh in 0..nv {
            let kh = vh >> 1;
            let h_off = vh * dk * dv;
            for i in 0..(dk * dv) {
                head_state[i] = ssm_in_l[h_off + i].to_f32();
            }

            for t in 0..steps {
                let kv_t = &kv_l[t * 48 * dk..(t + 1) * 48 * dk];
                let gb_t = &gb_l[t * 64..(t + 1) * 64];
                let decay = gb_t[vh];
                let beta = gb_t[32 + vh];
                let k_norm = &kv_t[kh * dk..(kh + 1) * dk];
                let v_vec = &kv_t[(16 + vh) * dk..(17 + vh) * dk];

                pred_v.fill(0.0);
                for (ki, &kn_bf) in k_norm.iter().enumerate() {
                    let kn = kn_bf.to_f32();
                    let row = &mut head_state[ki * dv..(ki + 1) * dv];
                    for c in 0..dv {
                        let s_dec = row[c] * decay;
                        row[c] = s_dec;
                        pred_v[c] += s_dec * kn;
                    }
                }
                for (ki, &kn_bf) in k_norm.iter().enumerate() {
                    let kn = kn_bf.to_f32();
                    let row = &mut head_state[ki * dv..(ki + 1) * dv];
                    for c in 0..dv {
                        let delta = beta * (v_vec[c].to_f32() - pred_v[c]);
                        row[c] += kn * delta;
                    }
                }
            }

            for i in 0..(dk * dv) {
                ssm_out_l[h_off + i] = bf16::from_f32(head_state[i]);
            }
        }
    }

    Ok(())
}

// ============================================================================
// V13 CPU REFERENCES: weight-resident batched hc_down, expert-major / staged MoE, fused T=0.2
// stochastic reduce+verify, `%globaltimer` round stamps, per-token-scaled NVFP4 prefill GEMM,
// and 16-slot continuous-batching decode (paged FP8 attention + Gated DeltaNet).
// ============================================================================

/// Maximum decode batch (`B`) or concurrent sequences (`C`) handled by the V13 decode kernels
/// (the multi-slot CUDA kernels guard `c >= 64`).
pub const V13_MAX_DECODE_BATCH: usize = 64;

/// Maximum tokens in a V13 expert map: `moe_build_expert_groups_v13_sm120` stages `B * 8`
/// entries in `s_ids[128]`, so the expert-major MoE path stays at 16 tokens.
pub const MOE_V13_MAX_BATCH: usize = 16;

/// Maximum `tok * 8 + slot` entries in a V13 expert map (`16 tokens x top-8`).
pub const MOE_V13_MAX_ENTRIES: usize = MOE_V13_MAX_BATCH * 8;

fn check_v13_batch(name: &'static str, batch: usize) -> Result<()> {
    check_batch_in(name, batch, V13_MAX_DECODE_BATCH)
}

fn check_moe_v13_batch(name: &'static str, batch: usize) -> Result<()> {
    check_batch_in(name, batch, MOE_V13_MAX_BATCH)
}

fn check_batch_in(name: &'static str, batch: usize, max: usize) -> Result<()> {
    if batch == 0 || batch > max {
        return Err(KernelError::InvalidArgument(format!(
            "{name} must be in 1..={max}, got {batch}"
        )));
    }
    Ok(())
}

/// Weight-resident batched hc norm + `hc.down` reference matching
/// `fused_hc_norm_down_nvfp4_batched_v13_sm120` (grid `(256, 1, 1)`, one weight-row load per
/// block, then a `b = 0..B` loop). Per-token arithmetic is identical to
/// `fused_hc_norm_down_nvfp4_b1_ref`; only the weight read count changes (`1` instead of `B`).
pub fn fused_hc_norm_down_nvfp4_batched_v13_ref(
    hc_streams: &[f32],
    hc_norm_w: &[bf16],
    down_proj: &Nvfp4WeightView<'_>,
    eps: f32,
    batch_size: usize,
    hc_normed_out: &mut [f32],
    hc_low_out: &mut [f32],
) -> Result<()> {
    check_v13_batch("batch_size", batch_size)?;
    fused_hc_norm_down_nvfp4_batched_ref(
        hc_streams,
        hc_norm_w,
        down_proj,
        eps,
        batch_size,
        hc_normed_out,
        hc_low_out,
    )
}

/// Compact expert map built by `moe_build_expert_groups_v13_sm120` from `[B, 8]` router ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeExpertGroupsV13 {
    /// Number of unique experts selected across all `B` tokens.
    pub num_active: usize,
    /// `[128]` unique expert ids in ascending order, padded with `-1`.
    pub active_experts: Vec<i32>,
    /// `[129]` prefix offsets into `group_entries`, padded with the total entry count.
    pub group_offsets: Vec<i32>,
    /// `[128]` flat `tok * 8 + slot` indices grouped by expert (ascending inside a group), padded with `-1`.
    pub group_entries: Vec<i32>,
}

/// Deterministic CPU reference for `moe_build_expert_groups_v13_sm120`.
pub fn moe_build_expert_groups_v13_ref(
    topk_ids: &[i32],
    batch_size: usize,
) -> Result<MoeExpertGroupsV13> {
    check_moe_v13_batch("batch_size", batch_size)?;
    let total = batch_size * 8;
    check_len("topk_ids", total, topk_ids.len())?;
    if let Some(&bad) = topk_ids.iter().find(|&&e| !(0..256).contains(&e)) {
        return Err(KernelError::OutOfBounds {
            name: "topk_ids",
            index: bad.max(0) as usize,
            limit: 256,
        });
    }

    let mut active: Vec<i32> = topk_ids.to_vec();
    active.sort_unstable();
    active.dedup();
    let num_active = active.len();

    let mut group_offsets = vec![total as i32; MOE_V13_MAX_ENTRIES + 1];
    let mut group_entries = vec![-1i32; MOE_V13_MAX_ENTRIES];
    let mut pos = 0usize;
    for (gi, &e) in active.iter().enumerate() {
        group_offsets[gi] = pos as i32;
        for (i, _) in topk_ids.iter().enumerate().filter(|&(_, &x)| x == e) {
            group_entries[pos] = i as i32;
            pos += 1;
        }
    }
    active.resize(MOE_V13_MAX_ENTRIES, -1);

    Ok(MoeExpertGroupsV13 {
        num_active,
        active_experts: active,
        group_offsets,
        group_entries,
    })
}

const MOE_V13_MID: usize = 512;
const MOE_V13_GATE_UP_BYTES: usize = MOE_V13_MID * (HIDDEN_SIZE / 2);
const MOE_V13_GATE_UP_SCALES: usize = MOE_V13_MID * (HIDDEN_SIZE / NVFP4_GROUP_SIZE);
const MOE_V13_DOWN_ROW_BYTES: usize = MOE_V13_MID / 2;
const MOE_V13_DOWN_ROW_GROUPS: usize = MOE_V13_MID / NVFP4_GROUP_SIZE;

fn check_moe_v13_weights(weights: &MoeNvfp4DirectWeights<'_>) -> Result<()> {
    let ne = weights.num_experts;
    if ne == 0 || ne > 256 {
        return Err(KernelError::InvalidArgument(format!(
            "num_experts must be in 1..=256, got {ne}"
        )));
    }
    check_len("gate_u8", ne * MOE_V13_GATE_UP_BYTES, weights.gate_u8.len())?;
    check_len("gate_sc", ne * MOE_V13_GATE_UP_SCALES, weights.gate_sc.len())?;
    check_len("gate_ts", ne, weights.gate_ts.len())?;
    check_len("up_u8", ne * MOE_V13_GATE_UP_BYTES, weights.up_u8.len())?;
    check_len("up_sc", ne * MOE_V13_GATE_UP_SCALES, weights.up_sc.len())?;
    check_len("up_ts", ne, weights.up_ts.len())?;
    check_len("down_u8", ne * HIDDEN_SIZE * MOE_V13_DOWN_ROW_BYTES, weights.down_u8.len())?;
    check_len("down_sc", ne * HIDDEN_SIZE * MOE_V13_DOWN_ROW_GROUPS, weights.down_sc.len())?;
    check_len("down_ts", ne, weights.down_ts.len())
}

fn check_moe_v13_groups(
    groups: &MoeExpertGroupsV13,
    batch_size: usize,
    num_experts: usize,
) -> Result<()> {
    check_len("active_experts", MOE_V13_MAX_ENTRIES, groups.active_experts.len())?;
    check_len("group_offsets", MOE_V13_MAX_ENTRIES + 1, groups.group_offsets.len())?;
    check_len("group_entries", MOE_V13_MAX_ENTRIES, groups.group_entries.len())?;
    let total = batch_size * 8;
    if groups.num_active > total {
        return Err(KernelError::OutOfBounds {
            name: "num_active",
            index: groups.num_active,
            limit: total,
        });
    }
    for gi in 0..groups.num_active {
        let e = groups.active_experts[gi];
        if e < 0 || e as usize >= num_experts {
            return Err(KernelError::OutOfBounds {
                name: "active_experts",
                index: e.max(0) as usize,
                limit: num_experts,
            });
        }
        let (beg, end) = (groups.group_offsets[gi], groups.group_offsets[gi + 1]);
        if beg < 0 || end < beg || end as usize > total {
            return Err(KernelError::InvalidArgument(format!(
                "group_offsets[{gi}..={}] = [{beg}, {end}] invalid for {total} entries",
                gi + 1
            )));
        }
        for &ent in &groups.group_entries[beg as usize..end as usize] {
            if ent < 0 || ent as usize >= total {
                return Err(KernelError::OutOfBounds {
                    name: "group_entries",
                    index: ent.max(0) as usize,
                    limit: total,
                });
            }
        }
    }
    Ok(())
}

/// Expert-major NVFP4 MoE `gate+up+SwiGLU` reference matching
/// `moe_nvfp4_gate_up_swiglu_expert_major_v13_sm120`: each unique expert's gate/up weights are
/// applied ONCE to every token routed to it (batched GEMV over the expert's token list). Writes
/// BF16 `mid_out[(tok * 8 + slot) * 512 + row]`.
pub fn moe_nvfp4_gate_up_swiglu_expert_major_v13_ref(
    weights: &MoeNvfp4DirectWeights<'_>,
    groups: &MoeExpertGroupsV13,
    x_f32: &[f32],
    batch_size: usize,
    mid_out: &mut [bf16],
) -> Result<()> {
    check_moe_v13_batch("batch_size", batch_size)?;
    check_moe_v13_weights(weights)?;
    check_moe_v13_groups(groups, batch_size, weights.num_experts)?;
    check_len("x_f32", batch_size * HIDDEN_SIZE, x_f32.len())?;
    check_len("mid_out", batch_size * 8 * MOE_V13_MID, mid_out.len())?;

    for gi in 0..groups.num_active {
        let e = groups.active_experts[gi] as usize;
        let beg = groups.group_offsets[gi] as usize;
        let end = groups.group_offsets[gi + 1] as usize;
        let entries = &groups.group_entries[beg..end];
        let n = entries.len();
        if n == 0 {
            continue;
        }
        let mut x_g = Vec::with_capacity(n * HIDDEN_SIZE);
        for &ent in entries {
            let tok = ent as usize / 8;
            x_g.extend_from_slice(&x_f32[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE]);
        }
        let g_view = Nvfp4WeightView {
            rows: MOE_V13_MID,
            cols: HIDDEN_SIZE,
            packed_weights: &weights.gate_u8[e * MOE_V13_GATE_UP_BYTES..(e + 1) * MOE_V13_GATE_UP_BYTES],
            block_scales: &weights.gate_sc[e * MOE_V13_GATE_UP_SCALES..(e + 1) * MOE_V13_GATE_UP_SCALES],
            tensor_scale: weights.gate_ts[e],
        };
        let u_view = Nvfp4WeightView {
            rows: MOE_V13_MID,
            cols: HIDDEN_SIZE,
            packed_weights: &weights.up_u8[e * MOE_V13_GATE_UP_BYTES..(e + 1) * MOE_V13_GATE_UP_BYTES],
            block_scales: &weights.up_sc[e * MOE_V13_GATE_UP_SCALES..(e + 1) * MOE_V13_GATE_UP_SCALES],
            tensor_scale: weights.up_ts[e],
        };
        let mut g_tmp = vec![0.0f32; n * MOE_V13_MID];
        let mut u_tmp = vec![0.0f32; n * MOE_V13_MID];
        gemv_nvfp4_fp16x_b4_ref(&g_view, &x_g, n, &mut g_tmp)?;
        gemv_nvfp4_fp16x_b4_ref(&u_view, &x_g, n, &mut u_tmp)?;
        for (j, &ent) in entries.iter().enumerate() {
            let dst = &mut mid_out[ent as usize * MOE_V13_MID..(ent as usize + 1) * MOE_V13_MID];
            let g_row = &g_tmp[j * MOE_V13_MID..(j + 1) * MOE_V13_MID];
            let u_row = &u_tmp[j * MOE_V13_MID..(j + 1) * MOE_V13_MID];
            for ((d, &g), &u) in dst.iter_mut().zip(g_row.iter()).zip(u_row.iter()) {
                let silu_g = g / (1.0f32 + (-g).exp());
                *d = bf16::from_f32(silu_g * u);
            }
        }
    }
    Ok(())
}

/// BF16x2 NVFP4 dot of one 16-weight group (`a_lo` even / `a_hi` odd chains) as in the down kernels.
fn moe_v13_down_group_dot(w_bytes: &[u8], m_blk: &[bf16]) -> f32 {
    let mut a_lo = bf16::ZERO;
    let mut a_hi = bf16::ZERO;
    for pair in 0..(NVFP4_GROUP_SIZE / 2) {
        let b = w_bytes[pair];
        let w0 = bf16::from_f32(decode_nvfp4_e2m1(b & 0x0F));
        let w1 = bf16::from_f32(decode_nvfp4_e2m1(b >> 4));
        a_lo = bf16::from_f32(w0.to_f32().mul_add(m_blk[pair * 2].to_f32(), a_lo.to_f32()));
        a_hi = bf16::from_f32(w1.to_f32().mul_add(m_blk[pair * 2 + 1].to_f32(), a_hi.to_f32()));
    }
    a_lo.to_f32() + a_hi.to_f32()
}

/// Expert-major NVFP4 MoE `down_proj` reference matching
/// `moe_nvfp4_down_reduce_expert_major_v13_sm120`: each unique expert's down weights are applied
/// ONCE to every routed `(tok, slot)` and the routed-weighted dot is written (atomic-free) to
/// `slot_out[(tok * 8 + slot) * 2048 + row] = dot * topk_weight * down_ts[e]`.
pub fn moe_nvfp4_down_reduce_expert_major_v13_ref(
    weights: &MoeNvfp4DirectWeights<'_>,
    groups: &MoeExpertGroupsV13,
    topk_weights: &[f32],
    mid_bf16: &[bf16],
    batch_size: usize,
    slot_out: &mut [f32],
) -> Result<()> {
    check_moe_v13_batch("batch_size", batch_size)?;
    check_moe_v13_weights(weights)?;
    check_moe_v13_groups(groups, batch_size, weights.num_experts)?;
    check_len("topk_weights", batch_size * 8, topk_weights.len())?;
    check_len("mid_bf16", batch_size * 8 * MOE_V13_MID, mid_bf16.len())?;
    check_len("slot_out", batch_size * 8 * HIDDEN_SIZE, slot_out.len())?;

    for gi in 0..groups.num_active {
        let e = groups.active_experts[gi] as usize;
        let beg = groups.group_offsets[gi] as usize;
        let end = groups.group_offsets[gi + 1] as usize;
        for row in 0..HIDDEN_SIZE {
            let w_row = (e * HIDDEN_SIZE + row) * MOE_V13_DOWN_ROW_BYTES;
            let s_row = (e * HIDDEN_SIZE + row) * MOE_V13_DOWN_ROW_GROUPS;
            for &ent in &groups.group_entries[beg..end] {
                let ent = ent as usize;
                let mid = &mid_bf16[ent * MOE_V13_MID..(ent + 1) * MOE_V13_MID];
                let mut dot = 0.0f32;
                for g in 0..MOE_V13_DOWN_ROW_GROUPS {
                    let sc = decode_fp8_e4m3(weights.down_sc[s_row + g]);
                    let wb = &weights.down_u8[w_row + g * 8..w_row + g * 8 + 8];
                    let m_blk = &mid[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
                    dot = moe_v13_down_group_dot(wb, m_blk).mul_add(sc, dot);
                }
                let rw = topk_weights[ent] * weights.down_ts[e];
                slot_out[ent * HIDDEN_SIZE + row] = dot * rw;
            }
        }
    }
    Ok(())
}

/// Deterministic fixed-order 8-slot + shared-expert FP32 reducer reference matching
/// `moe_reduce_8slots_shared_f32_v13_sm120`:
/// `out[b, col] = fma(sigmoid(shared_gate[b]) or 1, shared_out[b, col], sum_{slot=0..8} slot_out)`.
pub fn moe_reduce_8slots_shared_f32_v13_ref(
    slot_out: &[f32],
    shared_out: &[f32],
    shared_gate: Option<&[f32]>,
    batch_size: usize,
    out: &mut [f32],
) -> Result<()> {
    check_v13_batch("batch_size", batch_size)?;
    check_len("slot_out", batch_size * 8 * HIDDEN_SIZE, slot_out.len())?;
    check_len("shared_out", batch_size * HIDDEN_SIZE, shared_out.len())?;
    check_len("out", batch_size * HIDDEN_SIZE, out.len())?;
    if let Some(sg) = shared_gate {
        check_len("shared_gate", batch_size, sg.len())?;
    }
    for b in 0..batch_size {
        let sg = shared_gate.map_or(1.0f32, |g| 1.0f32 / (1.0f32 + (-g[b]).exp()));
        for col in 0..HIDDEN_SIZE {
            let mut sum = 0.0f32;
            for slot in 0..8 {
                sum += slot_out[(b * 8 + slot) * HIDDEN_SIZE + col];
            }
            out[b * HIDDEN_SIZE + col] = sg.mul_add(shared_out[b * HIDDEN_SIZE + col], sum);
        }
    }
    Ok(())
}

/// Input/output buffers for `moe_nvfp4_down_reduce_staged_v13_ref`.
pub struct MoeDownReduceStagedV13Io<'a> {
    pub topk_ids: &'a [i32],
    pub topk_weights: &'a [f32],
    /// `[B, 8, 512]` BF16 SwiGLU activations (staged into 8 KiB SMEM per block on GPU).
    pub mid_bf16: &'a [bf16],
    pub shared_out: &'a [f32],
    pub shared_gate: Option<&'a [f32]>,
    pub out: &'a mut [f32],
}

/// Staged NVFP4 MoE down+reduce reference matching `moe_nvfp4_down_reduce_l2_staged_v13_sm120`:
/// one warp per top-8 slot, each half-warp lane `hl` owns 32 contiguous weights (2 groups), a
/// 16-lane `xor` butterfly (`8, 4, 2, 1`) reduces the row, and the 8 slot partials are summed in
/// fixed slot order before `fma(sigmoid(shared_gate), shared_out, sum)`.
pub fn moe_nvfp4_down_reduce_staged_v13_ref(
    weights: &MoeNvfp4DirectWeights<'_>,
    batch_size: usize,
    io: &mut MoeDownReduceStagedV13Io<'_>,
) -> Result<()> {
    check_v13_batch("batch_size", batch_size)?;
    check_moe_v13_weights(weights)?;
    check_len("topk_ids", batch_size * 8, io.topk_ids.len())?;
    check_len("topk_weights", batch_size * 8, io.topk_weights.len())?;
    check_len("mid_bf16", batch_size * 8 * MOE_V13_MID, io.mid_bf16.len())?;
    check_len("shared_out", batch_size * HIDDEN_SIZE, io.shared_out.len())?;
    check_len("out", batch_size * HIDDEN_SIZE, io.out.len())?;
    if let Some(sg) = io.shared_gate {
        check_len("shared_gate", batch_size, sg.len())?;
    }
    if let Some(&bad) = io
        .topk_ids
        .iter()
        .find(|&&e| e < 0 || e as usize >= weights.num_experts)
    {
        return Err(KernelError::OutOfBounds {
            name: "topk_ids",
            index: bad.max(0) as usize,
            limit: weights.num_experts,
        });
    }

    for tok in 0..batch_size {
        let sg = io
            .shared_gate
            .map_or(1.0f32, |g| 1.0f32 / (1.0f32 + (-g[tok]).exp()));
        for row in 0..HIDDEN_SIZE {
            let mut total = 0.0f32;
            for slot in 0..8 {
                let ent = tok * 8 + slot;
                let e = io.topk_ids[ent] as usize;
                let mid = &io.mid_bf16[ent * MOE_V13_MID..(ent + 1) * MOE_V13_MID];
                let w_row = (e * HIDDEN_SIZE + row) * MOE_V13_DOWN_ROW_BYTES;
                let s_row = (e * HIDDEN_SIZE + row) * MOE_V13_DOWN_ROW_GROUPS;
                let mut lanes = [0.0f32; 16];
                for (hl, lane_v) in lanes.iter_mut().enumerate() {
                    let g0 = hl * 2;
                    let sc0 = decode_fp8_e4m3(weights.down_sc[s_row + g0]);
                    let sc1 = decode_fp8_e4m3(weights.down_sc[s_row + g0 + 1]);
                    let d0 = moe_v13_down_group_dot(
                        &weights.down_u8[w_row + g0 * 8..w_row + g0 * 8 + 8],
                        &mid[g0 * 16..g0 * 16 + 16],
                    );
                    let d1 = moe_v13_down_group_dot(
                        &weights.down_u8[w_row + g0 * 8 + 8..w_row + g0 * 8 + 16],
                        &mid[g0 * 16 + 16..g0 * 16 + 32],
                    );
                    *lane_v = d1.mul_add(sc1, d0 * sc0);
                }
                for off in [8usize, 4, 2, 1] {
                    let prev = lanes;
                    for (i, v) in lanes.iter_mut().enumerate() {
                        *v = prev[i] + prev[i ^ off];
                    }
                }
                let rw = io.topk_weights[ent] * weights.down_ts[e];
                total += lanes[0] * rw;
            }
            io.out[tok * HIDDEN_SIZE + row] =
                sg.mul_add(io.shared_out[tok * HIDDEN_SIZE + row], total);
        }
    }
    Ok(())
}

/// Outputs of `lmhead_topk_stoch_reduce_verify_v13_ref`.
#[derive(Debug, Clone, PartialEq)]
pub struct StochReduceVerifyV13Out {
    /// Accepted draft prefix + correction / bonus token (`1..=k_drafts + 1` ids).
    pub accepted: Vec<i32>,
    /// Filtered target distributions for all `B = k_drafts + 1` positions.
    pub target: TopKFilterOut,
    /// Per-position telemetry over the temperature softmax of the merged top-`k_eff` (pre top-p).
    pub top1_prob: Vec<f32>,
    pub margin: Vec<f32>,
    pub entropy_top32: Vec<f32>,
}

/// Fused 510-partial top-32 reduce + `inv_temp` softmax + top-k/top-p filter + lossless
/// stochastic speculative verify (`min(1, p_target / p_draft)`) reference matching the single-block
/// `lmhead_topk_stoch_reduce_verify_v13_sm120`. Exactly equals `gpu_topk_softmax_filter_reduce_ref`
/// followed by `gpu_mtp_stochastic_verify_ref` with the same sampling/RNG parameters.
pub fn lmhead_topk_stoch_reduce_verify_v13_ref(
    partial_vals: &[f32],
    partial_ids: &[i32],
    num_partials: usize,
    partial_top_k: usize,
    params: &TopKFilterParams,
    draft_tokens: &[i32],
    draft_dist: Option<(&[i32], &[f32], &[i32])>,
) -> Result<StochReduceVerifyV13Out> {
    let b = draft_tokens.len() + 1;
    if b > 8 {
        return Err(KernelError::InvalidArgument(format!(
            "k_drafts + 1 must be <= 8, got {b}"
        )));
    }
    if num_partials == 0 || num_partials > 1024 {
        return Err(KernelError::InvalidArgument(format!(
            "num_partials must be in 1..=1024, got {num_partials}"
        )));
    }
    let target = gpu_topk_softmax_filter_reduce_ref(
        partial_vals,
        partial_ids,
        b,
        num_partials,
        partial_top_k,
        params,
    )?;
    let vparams = StochasticVerifyParams {
        inv_temp: params.inv_temp,
        seed_lo: params.seed_lo,
        seed_hi: params.seed_hi,
        rng_step: params.rng_step,
    };
    let accepted = gpu_mtp_stochastic_verify_ref(
        &target.ids,
        &target.probs,
        &target.lens,
        draft_tokens,
        draft_dist,
        &vparams,
    )?;

    let max_k = partial_top_k.min(32);
    let k_eff = if params.top_k_eff == 0 {
        max_k
    } else {
        params.top_k_eff.min(max_k)
    };
    let stride = num_partials * partial_top_k;
    let mut top1_prob = vec![1.0f32; b];
    let mut margin = vec![1.0f32; b];
    let mut entropy_top32 = vec![0.0f32; b];
    if params.inv_temp > 0.0 {
        for t in 0..b {
            let mut cands: Vec<(f32, i32)> = partial_vals[t * stride..(t + 1) * stride]
                .iter()
                .zip(partial_ids[t * stride..(t + 1) * stride].iter())
                .filter(|&(&v, &id)| id >= 0 && id != i32::MAX && v.is_finite())
                .map(|(&v, &id)| (v, id))
                .collect();
            cands.sort_by(descending_topk_cmp);
            cands.truncate(k_eff);
            if cands.is_empty() {
                top1_prob[t] = 0.0;
                margin[t] = 0.0;
                continue;
            }
            let e: Vec<f32> = cands
                .iter()
                .map(|&(v, _)| ((v - cands[0].0) * params.inv_temp).exp())
                .collect();
            let s: f32 = e.iter().sum();
            let p: Vec<f32> = e.iter().map(|&v| v / s).collect();
            top1_prob[t] = p[0];
            margin[t] = p[0] - p.get(1).copied().unwrap_or(0.0);
            entropy_top32[t] = p
                .iter()
                .filter(|&&v| v > 0.0)
                .map(|&v| -v * v.ln())
                .sum();
        }
    }

    Ok(StochReduceVerifyV13Out {
        accepted,
        target,
        top1_prob,
        margin,
        entropy_top32,
    })
}

/// Host mirror of the CUDA `PerenceRoundStamp` (`%globaltimer` ns stamps + verify telemetry) in
/// the `g_perence_trace_ring` device ring of `qwen4_sm120.cu`.
#[repr(C, align(16))]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct PerenceRoundStampV13 {
    /// Verify forward begin / end (`%globaltimer` ns).
    pub tvb: u64,
    pub tve: u64,
    /// MTP draft begin / end (`%globaltimer` ns).
    pub tdb: u64,
    pub tde: u64,
    pub p1: f32,
    pub margin: f32,
    pub ent: f32,
    pub round: u32,
}

/// Exact power-of-two per-token inverse activation scale used by
/// `nvfp4_gemm_per_tok_scale_prefill_v13_sm120`: `amax = m * 2^E` (`m` in `[0.5, 1)`) gives
/// `inv = 2^(8 - E)`, so `|x * inv| < 256` (FP16-safe, never clipped). Zero / non-finite -> `1.0`.
pub fn nvfp4_per_tok_pow2_inv_scale_v13(amax: f32) -> f32 {
    if !amax.is_finite() || amax <= 0.0 {
        return 1.0;
    }
    let mut v = amax;
    let mut bias = 0i32;
    if v < f32::MIN_POSITIVE {
        v *= 16_777_216.0; // 2^24 lifts subnormals into the normal range.
        bias = -24;
    }
    let e = ((v.to_bits() >> 23) & 0xFF) as i32 - 126 + bias;
    let inv_exp = (8 - e).min(127);
    f32::from_bits(((inv_exp + 127) as u32) << 23)
}

/// Single-launch per-token-scaled NVFP4 prefill GEMM reference matching
/// `nvfp4_gemm_per_tok_scale_prefill_v13_sm120` (`Y[M, N] = X[M, K] * W[N, K]^T`, `M` in
/// `1..=1024`, `K % 512 == 0`): each token is scaled by its exact power-of-two inverse amax into
/// FP16, dotted per 16-weight group with FP16 even/odd chains, and rescaled exactly.
pub fn nvfp4_gemm_per_tok_scale_prefill_v13_ref(
    w: &Nvfp4WeightView<'_>,
    x: &[f32],
    m: usize,
    y: &mut [f32],
) -> Result<()> {
    w.validate("nvfp4_gemm_per_tok_scale_prefill_v13")?;
    if m == 0 || m > 1024 {
        return Err(KernelError::InvalidArgument(format!(
            "M must be in 1..=1024, got {m}"
        )));
    }
    if !w.cols.is_multiple_of(512) {
        return Err(KernelError::InvalidArgument(format!(
            "K must be a multiple of 512, got {}",
            w.cols
        )));
    }
    let (n, k) = (w.rows, w.cols);
    check_len("x", m * k, x.len())?;
    check_len("y", m * n, y.len())?;

    let groups = k / NVFP4_GROUP_SIZE;
    let bytes_per_row = k / 2;
    let mut xh = vec![f16::ZERO; k];
    for t in 0..m {
        let x_t = &x[t * k..(t + 1) * k];
        let amax = x_t.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let inv = nvfp4_per_tok_pow2_inv_scale_v13(amax);
        let descale = 1.0f32 / inv;
        for (dst, &v) in xh.iter_mut().zip(x_t.iter()) {
            *dst = f16::from_f32(v * inv);
        }
        for row in 0..n {
            let w_row = &w.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
            let s_row = &w.block_scales[row * groups..(row + 1) * groups];
            let mut acc = 0.0f32;
            for g in 0..groups {
                let sc = decode_fp8_e4m3(s_row[g]);
                let mut a_lo = f16::ZERO;
                let mut a_hi = f16::ZERO;
                for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                    let b = w_row[g * 8 + pair];
                    let w0 = decode_nvfp4_e2m1(b & 0x0F);
                    let w1 = decode_nvfp4_e2m1(b >> 4);
                    let xi = g * NVFP4_GROUP_SIZE + pair * 2;
                    a_lo = f16::from_f32(w0.mul_add(xh[xi].to_f32(), a_lo.to_f32()));
                    a_hi = f16::from_f32(w1.mul_add(xh[xi + 1].to_f32(), a_hi.to_f32()));
                }
                acc = (a_lo.to_f32() + a_hi.to_f32()).mul_add(sc, acc);
            }
            y[t * n + row] = (acc * w.tensor_scale) * descale;
        }
    }
    Ok(())
}

/// Geometry for `full_attn_paged_fp8_decode_multi_slot_v13_ref`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PagedFp8MultiSlotV13Params {
    /// Concurrent decode sequences `C` (`1..=16`).
    pub num_slots: usize,
    /// Tokens per KV page (`16` or `64`).
    pub page_size: usize,
    pub max_pages_per_seq: usize,
    pub scale: f32,
}

/// Buffers for `full_attn_paged_fp8_decode_multi_slot_v13_ref`.
pub struct PagedFp8MultiSlotV13Io<'a> {
    /// `[C, 16, 256]` rotated queries.
    pub q: &'a [f32],
    /// `[C, 16, 256]` output gates (`sigmoid` applied).
    pub gate: &'a [f32],
    /// `[num_pages, page_size, 2, 256]` FP8 E4M3 keys / values.
    pub k_pages: &'a [u8],
    /// `[num_pages, page_size, 2]` per-token-head dequant scales.
    pub k_scales: &'a [f32],
    pub v_pages: &'a [u8],
    pub v_scales: &'a [f32],
    /// `[C, max_pages_per_seq]` physical page ids.
    pub page_table: &'a [i32],
    /// `[C]` tokens in each sequence (including the current decode token).
    pub seq_lens: &'a [i32],
    /// `[C, 16, 256]` gated attention output.
    pub out: &'a mut [f32],
}

/// 16-slot continuous-batching paged FP8 decode attention reference matching
/// `full_attn_paged_fp8_decode_multi_slot_v13_sm120`; per slot it is bit-identical to
/// `fp8_kv_causal_attention` over that slot's gathered pages.
pub fn full_attn_paged_fp8_decode_multi_slot_v13_ref(
    params: &PagedFp8MultiSlotV13Params,
    io: &mut PagedFp8MultiSlotV13Io<'_>,
) -> Result<()> {
    let c_slots = params.num_slots;
    check_v13_batch("num_slots", c_slots)?;
    if params.page_size != 16 && params.page_size != 64 {
        return Err(KernelError::InvalidArgument(format!(
            "page_size must be 16 or 64, got {}",
            params.page_size
        )));
    }
    let (nq, nkv, hd) = (NUM_ATTENTION_HEADS, NUM_KV_HEADS, FULL_HEAD_DIM);
    let gqa = nq / nkv;
    let page_elems = params.page_size * nkv * hd;
    let num_pages = io.k_pages.len() / page_elems;
    check_len("k_pages", num_pages * page_elems, io.k_pages.len())?;
    check_len("v_pages", num_pages * page_elems, io.v_pages.len())?;
    check_len("k_scales", num_pages * params.page_size * nkv, io.k_scales.len())?;
    check_len("v_scales", num_pages * params.page_size * nkv, io.v_scales.len())?;
    check_len("q", c_slots * nq * hd, io.q.len())?;
    check_len("gate", c_slots * nq * hd, io.gate.len())?;
    check_len("out", c_slots * nq * hd, io.out.len())?;
    check_len("page_table", c_slots * params.max_pages_per_seq, io.page_table.len())?;
    check_len("seq_lens", c_slots, io.seq_lens.len())?;
    let max_len = params.max_pages_per_seq * params.page_size;
    for c in 0..c_slots {
        let len = io.seq_lens[c];
        if len < 0 || len as usize > max_len {
            return Err(KernelError::OutOfBounds {
                name: "seq_lens",
                index: len.max(0) as usize,
                limit: max_len,
            });
        }
        let used_pages = (len as usize).div_ceil(params.page_size);
        for p in 0..used_pages {
            let page = io.page_table[c * params.max_pages_per_seq + p];
            if page < 0 || page as usize >= num_pages {
                return Err(KernelError::OutOfBounds {
                    name: "page_table",
                    index: page.max(0) as usize,
                    limit: num_pages,
                });
            }
        }
    }

    let mut acc = vec![0.0f32; hd];
    for c in 0..c_slots {
        let len = io.seq_lens[c] as usize;
        for qh in 0..nq {
            let kvh = qh / gqa;
            let q_off = (c * nq + qh) * hd;
            let q_head = &io.q[q_off..q_off + hd];
            let mut m_max = f32::NEG_INFINITY;
            let mut l_sum = 0.0f32;
            acc.fill(0.0);
            for kp in 0..len {
                let page = io.page_table[c * params.max_pages_per_seq + kp / params.page_size] as usize;
                let tok = page * params.page_size + kp % params.page_size;
                let k_off = (tok * nkv + kvh) * hd;
                let k_sc = io.k_scales[tok * nkv + kvh];
                let dot: f32 = q_head
                    .iter()
                    .zip(&io.k_pages[k_off..k_off + hd])
                    .map(|(&q, &k)| q * decode_fp8_e4m3(k))
                    .sum();
                let score = dot * k_sc * params.scale;
                let new_max = m_max.max(score);
                let exp_old = if m_max.is_finite() {
                    (m_max - new_max).exp()
                } else {
                    0.0
                };
                let exp_cur = (score - new_max).exp();
                let ev = exp_cur * io.v_scales[tok * nkv + kvh];
                for (a, &v) in acc.iter_mut().zip(&io.v_pages[k_off..k_off + hd]) {
                    *a = *a * exp_old + ev * decode_fp8_e4m3(v);
                }
                l_sum = l_sum * exp_old + exp_cur;
                m_max = new_max;
            }
            let inv_l = 1.0 / l_sum.max(1e-6);
            for (d, &a) in acc.iter().enumerate() {
                let sig = 1.0 / (1.0 + (-io.gate[q_off + d]).exp());
                io.out[q_off + d] = (a * inv_l) * sig;
            }
        }
    }
    Ok(())
}

/// Buffers for `gdn_decode_multi_slot_v13_ref`. `ssm_pool` / `conv_pool` model the per-slot
/// device pointer arrays of `gdn_decode_multi_slot_v13_sm120`: slot `c` uses pool entry
/// `slot_ids[c]` (`[32, 128, 128]` BF16 state and the single-stream `[8192, 3]` FP32 shift-register
/// conv state `[x(t-3), x(t-2), x(t-1)]`, so prefill state moves into a slot with a plain copy).
pub struct GdnMultiSlotV13Io<'a> {
    /// `[C, 8192]` raw (pre-conv) `qkv` projections.
    pub qkv_raw: &'a [f32],
    /// `[8192, 4]` depthwise conv taps (`0` = oldest, `3` = current).
    pub conv_w: &'a [bf16],
    pub a_proj: &'a [f32],
    pub b_proj: &'a [f32],
    pub a_log: &'a [bf16],
    pub dt_bias: &'a [bf16],
    pub ssm_pool: &'a mut [bf16],
    pub conv_pool: &'a mut [f32],
    pub slot_ids: &'a [usize],
    /// `[C, 32, 128]` raw (pre-RMSNorm) Gated DeltaNet output.
    pub raw_out: &'a mut [f32],
}

/// 16-slot continuous-batching Gated DeltaNet decode reference matching
/// `gdn_decode_multi_slot_v13_sm120`: per slot, the same 4-tap causal conv + SiLU and `[8192, 3]`
/// shift-register update as `fused_gdn_in_proj_4way_conv_ref`, then one exact
/// `fused_linear_attn_prefill_sm120_d128_ref` step on that slot's BF16 recurrent state.
pub fn gdn_decode_multi_slot_v13_ref(num_slots: usize, io: &mut GdnMultiSlotV13Io<'_>) -> Result<()> {
    const QKV: usize = 8192;
    check_v13_batch("num_slots", num_slots)?;
    let nv = LINEAR_NUM_VALUE_HEADS;
    let head_elems = nv * LINEAR_KEY_HEAD_DIM * LINEAR_VALUE_HEAD_DIM;
    let pool = io.ssm_pool.len() / head_elems;
    check_len("ssm_pool", pool * head_elems, io.ssm_pool.len())?;
    check_len("conv_pool", pool * QKV * 3, io.conv_pool.len())?;
    check_len("qkv_raw", num_slots * QKV, io.qkv_raw.len())?;
    check_len("conv_w", QKV * 4, io.conv_w.len())?;
    check_len("a_proj", num_slots * nv, io.a_proj.len())?;
    check_len("b_proj", num_slots * nv, io.b_proj.len())?;
    check_len("slot_ids", num_slots, io.slot_ids.len())?;
    check_len("raw_out", num_slots * nv * LINEAR_VALUE_HEAD_DIM, io.raw_out.len())?;
    for (c, &s) in io.slot_ids.iter().enumerate() {
        if s >= pool {
            return Err(KernelError::OutOfBounds {
                name: "slot_ids",
                index: s,
                limit: pool,
            });
        }
        if io.slot_ids[..c].contains(&s) {
            return Err(KernelError::InvalidArgument(format!(
                "slot_ids must be distinct (slot {s} repeated)"
            )));
        }
    }

    let mut qkv_conv = vec![0.0f32; QKV];
    for c in 0..num_slots {
        let s = io.slot_ids[c];
        let state = &mut io.conv_pool[s * QKV * 3..(s + 1) * QKV * 3];
        let x_raw = &io.qkv_raw[c * QKV..(c + 1) * QKV];
        for ch in 0..QKV {
            let st = &mut state[ch * 3..ch * 3 + 3];
            let x0 = x_raw[ch];
            let w = &io.conv_w[ch * 4..ch * 4 + 4];
            let y = st[0].mul_add(
                w[0].to_f32(),
                st[1].mul_add(w[1].to_f32(), st[2].mul_add(w[2].to_f32(), x0 * w[3].to_f32())),
            );
            qkv_conv[ch] = y / (1.0 + (-y).exp());
            st[0] = st[1];
            st[1] = st[2];
            st[2] = x0;
        }
        let mut step = GdnSm120PrefillIo {
            qkv: &qkv_conv,
            a_proj: &io.a_proj[c * nv..(c + 1) * nv],
            b_proj: &io.b_proj[c * nv..(c + 1) * nv],
            a_log: io.a_log,
            dt_bias: io.dt_bias,
            ssm_state_bf16: &mut io.ssm_pool[s * head_elems..(s + 1) * head_elems],
            raw_out: &mut io.raw_out[c * nv * LINEAR_VALUE_HEAD_DIM..(c + 1) * nv * LINEAR_VALUE_HEAD_DIM],
        };
        fused_linear_attn_prefill_sm120_d128_ref(1, &mut step)?;
    }
    Ok(())
}

/// Geometry for `full_attn_prep_mrope_kv_paged_multi_slot_v13_ref`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvPrepV13Params {
    /// Concurrent decode sequences `C` (`1..=16`).
    pub num_slots: usize,
    /// Tokens per KV page (`16` or `64`).
    pub page_size: usize,
    pub max_pages_per_seq: usize,
}

/// Buffers for `full_attn_prep_mrope_kv_paged_multi_slot_v13_ref` (one decode token per slot).
pub struct PagedKvPrepV13Io<'a> {
    /// `[C, 16, 512]` per head: `q[0..256]`, `gate[256..512]`.
    pub q_and_gate: &'a [f32],
    /// `[C, 2, 256]`.
    pub k_in: &'a [f32],
    /// `[C, 2, 256]`.
    pub v_in: &'a [f32],
    /// `[256]` GemmaRMSNorm weights (`1 + w`).
    pub q_norm_w: &'a [bf16],
    pub k_norm_w: &'a [bf16],
    /// `[C]` 3D mRoPE positions of each slot's decode token.
    pub pos_t: &'a [i32],
    pub pos_h: &'a [i32],
    pub pos_w: &'a [i32],
    /// `[C, max_pages_per_seq]` physical page ids.
    pub page_table: &'a [i32],
    /// `[C]` tokens per slot including this one; the token is written at row `seq_lens[c] - 1`.
    pub seq_lens: &'a [i32],
    /// `[C, 16, 256]` normed, `1/sqrt(256)`-scaled and rotated queries.
    pub q_rot_out: &'a mut [f32],
    /// `[C, 16, 256]` output gates.
    pub gate_out: &'a mut [f32],
    /// `[num_pages, page_size, 2, 256]` FP8 E4M3 keys / values.
    pub k_pages: &'a mut [u8],
    /// `[num_pages, page_size, 2]` per-token-head dequant scales.
    pub k_scales: &'a mut [f32],
    pub v_pages: &'a mut [u8],
    pub v_scales: &'a mut [f32],
}

/// Exact double-precision mRoPE inverse frequencies (`theta = 1e7`, rotary dim 64), the same
/// table as `kMropeInvFreq64` in `qwen4_sm121.cu`.
fn mrope_inv_freq_d64(pair: usize) -> f64 {
    1e7f64.powf(-(pair as f64) / 32.0)
}

/// GemmaRMSNorm (`x * rsqrt(mean(x^2) + 1e-6) * extra_scale * (1 + w)`) of one 256-wide head
/// followed by the interleaved 3D mRoPE rotation of its first 64 dims (`mrope_section` =
/// `[11, 11, 10]` pairs: `pair % 3 == 1` -> height, `pair % 3 == 2 && pair < 30` -> width, else
/// temporal), mirroring `full_attn_prep_mrope_kv_fp8_d256_impl`.
fn norm_mrope_head_d256(x: &[f32], w: &[bf16], extra_scale: f32, pos: [i32; 3], out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / 256.0;
    let r = (1.0 / (ms + 1e-6).sqrt()) * extra_scale;
    for ((o, &v), &wi) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * (1.0 + wi.to_f32());
    }
    for pair in 0..32usize {
        let p = match pair % 3 {
            1 => pos[1],
            2 if pair < 30 => pos[2],
            _ => pos[0],
        };
        let angle = f64::from(p) * mrope_inv_freq_d64(pair);
        let reduced = angle - (angle / std::f64::consts::TAU).floor() * std::f64::consts::TAU;
        let (sn, cs) = (reduced as f32).sin_cos();
        let (a, b) = (out[pair], out[pair + 32]);
        out[pair] = a * cs - b * sn;
        out[pair + 32] = a * sn + b * cs;
    }
}

/// Dynamic per-token-head FP8 E4M3 quantization exactly as the CUDA prep kernels do it
/// (`scale = max * (1 / 448)`, `inv = 448 / max`, `1e-30` floor -> scale `1`, all-zero bytes).
fn quantize_head_fp8_like_cuda(src: &[f32], dst: &mut [u8]) -> f32 {
    let max_abs = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let (scale, inv) = if max_abs > SUBNORMAL_SCALE_FLOOR {
        (max_abs * (1.0 / FP8_E4M3_MAX), FP8_E4M3_MAX / max_abs)
    } else {
        (1.0, 0.0)
    };
    for (d, &v) in dst.iter_mut().zip(src) {
        *d = encode_fp8_e4m3((v * inv).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX));
    }
    scale
}

/// 16-slot continuous-batching Q/K norm + mRoPE + paged FP8 KV scatter reference matching
/// `full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120`: per slot `c`, the decode token at
/// position `p = seq_lens[c] - 1` writes its quantized K / V and scales into page row
/// `(page_table[c, p / page_size], p % page_size)`; Q is written contiguously for attention.
pub fn full_attn_prep_mrope_kv_paged_multi_slot_v13_ref(
    params: &PagedKvPrepV13Params,
    io: &mut PagedKvPrepV13Io<'_>,
) -> Result<()> {
    let c_slots = params.num_slots;
    check_v13_batch("num_slots", c_slots)?;
    if params.page_size != 16 && params.page_size != 64 {
        return Err(KernelError::InvalidArgument(format!(
            "page_size must be 16 or 64, got {}",
            params.page_size
        )));
    }
    let (nq, nkv, hd) = (NUM_ATTENTION_HEADS, NUM_KV_HEADS, FULL_HEAD_DIM);
    let row_elems = nkv * hd;
    let num_rows = io.k_pages.len() / row_elems;
    if !num_rows.is_multiple_of(params.page_size) {
        return Err(KernelError::InvalidArgument(format!(
            "k_pages holds {num_rows} rows, not a multiple of page_size {}",
            params.page_size
        )));
    }
    let num_pages = num_rows / params.page_size;
    check_len("k_pages", num_rows * row_elems, io.k_pages.len())?;
    check_len("v_pages", num_rows * row_elems, io.v_pages.len())?;
    check_len("k_scales", num_rows * nkv, io.k_scales.len())?;
    check_len("v_scales", num_rows * nkv, io.v_scales.len())?;
    check_len("q_and_gate", c_slots * nq * 2 * hd, io.q_and_gate.len())?;
    check_len("k_in", c_slots * row_elems, io.k_in.len())?;
    check_len("v_in", c_slots * row_elems, io.v_in.len())?;
    check_len("q_norm_w", hd, io.q_norm_w.len())?;
    check_len("k_norm_w", hd, io.k_norm_w.len())?;
    for (name, v) in [("pos_t", io.pos_t), ("pos_h", io.pos_h), ("pos_w", io.pos_w), ("seq_lens", io.seq_lens)] {
        check_len(name, c_slots, v.len())?;
    }
    check_len("page_table", c_slots * params.max_pages_per_seq, io.page_table.len())?;
    check_len("q_rot_out", c_slots * nq * hd, io.q_rot_out.len())?;
    check_len("gate_out", c_slots * nq * hd, io.gate_out.len())?;

    let max_len = params.max_pages_per_seq * params.page_size;
    let mut rows = Vec::with_capacity(c_slots);
    for c in 0..c_slots {
        let len = io.seq_lens[c];
        if len < 1 || len as usize > max_len {
            return Err(KernelError::OutOfBounds {
                name: "seq_lens",
                index: len.max(0) as usize,
                limit: max_len,
            });
        }
        let p = len as usize - 1;
        let page = io.page_table[c * params.max_pages_per_seq + p / params.page_size];
        if page < 0 || page as usize >= num_pages {
            return Err(KernelError::OutOfBounds {
                name: "page_table",
                index: page.max(0) as usize,
                limit: num_pages,
            });
        }
        let row = page as usize * params.page_size + p % params.page_size;
        if rows.contains(&row) {
            return Err(KernelError::InvalidArgument(format!(
                "two slots scatter into the same KV page row {row}"
            )));
        }
        rows.push(row);
    }

    let q_scale = 1.0 / (hd as f32).sqrt();
    let mut head = vec![0.0f32; hd];
    for (c, &row) in rows.iter().enumerate() {
        let pos = [io.pos_t[c], io.pos_h[c], io.pos_w[c]];
        for qh in 0..nq {
            let src = &io.q_and_gate[(c * nq + qh) * 2 * hd..(c * nq + qh + 1) * 2 * hd];
            let off = (c * nq + qh) * hd;
            norm_mrope_head_d256(&src[..hd], io.q_norm_w, q_scale, pos, &mut io.q_rot_out[off..off + hd]);
            io.gate_out[off..off + hd].copy_from_slice(&src[hd..]);
        }
        for kvh in 0..nkv {
            let src = (c * nkv + kvh) * hd;
            let dst = (row * nkv + kvh) * hd;
            norm_mrope_head_d256(&io.k_in[src..src + hd], io.k_norm_w, 1.0, pos, &mut head);
            io.k_scales[row * nkv + kvh] =
                quantize_head_fp8_like_cuda(&head, &mut io.k_pages[dst..dst + hd]);
            io.v_scales[row * nkv + kvh] =
                quantize_head_fp8_like_cuda(&io.v_in[src..src + hd], &mut io.v_pages[dst..dst + hd]);
        }
    }
    Ok(())
}

/// Maximum decode batch of the V14 hc and GDN mega-fused kernels (`B = 1..=8`).
pub const V14_MAX_HC_GDN_BATCH: usize = 8;

fn check_v14_hc_gdn_batch(name: &'static str, batch: usize) -> Result<()> {
    if batch == 0 || batch > V14_MAX_HC_GDN_BATCH {
        return Err(KernelError::InvalidArgument(format!(
            "{name} must be in 1..={V14_MAX_HC_GDN_BATCH}, got {batch}"
        )));
    }
    Ok(())
}

/// Out-of-place outputs of `fused_hc_inject_norm_down_v14_sm120`.
pub struct HcInjectNormDownV14Out<'a> {
    pub hc_streams_out: &'a mut [f32],
    pub next_hc_normed: &'a mut [f32],
    pub next_hc_normed_fp16: &'a mut [f16],
    pub next_hc_low: &'a mut [f32],
}

/// Reference for `fused_hc_inject_norm_down_v14_sm120` (grid `(256, 1, 1)`, `B = 1..=8`): BF16
/// `hc.inject` scale + out-of-place stream combine + per-stream Gemma RMSNorm (F32 and FP16
/// copies) + weight-resident NVFP4 `hc.down`. Per-token arithmetic equals
/// `fused_hc_inject_rmsnorm_fp16_bf16_sm120` followed by `fused_hc_norm_down_nvfp4_batched_v13_sm120`.
pub fn fused_hc_inject_norm_down_v14_ref(
    inject_w_bf16: &[bf16],
    input: &HcInjectNormDownIn<'_>,
    batch_size: usize,
    out: &mut HcInjectNormDownV14Out<'_>,
) -> Result<()> {
    check_v14_hc_gdn_batch("batch_size", batch_size)?;
    check_len(
        "next_hc_normed_fp16",
        batch_size * HC_COUNT * HIDDEN_SIZE,
        out.next_hc_normed_fp16.len(),
    )?;
    let mut v6_out = HcInjectNormDownOut {
        hc_streams_out: out.hc_streams_out,
        next_hc_normed: out.next_hc_normed,
        next_hc_low: out.next_hc_low,
    };
    fused_hc_inject_and_norm_down_bf16_sm120_ref(inject_w_bf16, input, batch_size, &mut v6_out)?;
    for (dst, &v) in out.next_hc_normed_fp16.iter_mut().zip(out.next_hc_normed.iter()) {
        *dst = f16::from_f32(v);
    }
    Ok(())
}

/// Per-head RMSNorm + `sigmoid(z)` gate buffers fused into
/// `fused_gdn_verify_pingpong_rmsnorm_gate_v14_sm120`.
pub struct GdnRmsNormGateV14Io<'a> {
    /// `[B, 32, 128]` gate input.
    pub z: &'a [f32],
    /// `[128]` non-shifted BF16 norm weight.
    pub norm_w: &'a [bf16],
    /// `[B, 32, 128]` gated output.
    pub out: &'a mut [f32],
    /// Optional `[B, 32, 128]` FP16 copy of `out`.
    pub out_fp16: Option<&'a mut [f16]>,
}

/// Reference for `fused_gdn_verify_pingpong_rmsnorm_gate_v14_sm120` (`B = 1..=8`): the V9 ping-pong
/// verify recurrence (state, `raw_out` and replay logs unchanged) followed, inside the same launch,
/// by the per-head RMSNorm + `sigmoid(z)` gate of `gdn_rmsnorm_silu_gate_fp16_d128`.
pub fn fused_gdn_verify_pingpong_rmsnorm_gate_v14_ref(
    num_tokens: usize,
    io: &mut GdnSm120VerifyPingPongIo<'_>,
    gate: &mut GdnRmsNormGateV14Io<'_>,
) -> Result<()> {
    check_v14_hc_gdn_batch("num_tokens", num_tokens)?;
    fused_linear_attn_verify_pingpong_sm120_d128_ref(num_tokens, io)?;
    gdn_rmsnorm_silu_gate_fp16_d128_ref(
        io.raw_out,
        gate.z,
        gate.norm_w,
        gate.out,
        gate.out_fp16.as_deref_mut(),
        num_tokens,
    )
}

/// Input/output buffers for `moe_nvfp4_down_shared_reduce_v14_ref`.
pub struct MoeDownSharedReduceV14Io<'a> {
    pub topk_ids: &'a [i32],
    pub topk_weights: &'a [f32],
    /// `[B, 8, 512]` BF16 routed SwiGLU activations.
    pub mid_bf16: &'a [bf16],
    /// `[B, 512]` F32 shared-expert SwiGLU activations.
    pub shared_mid: &'a [f32],
    /// Optional `[B]` pre-sigmoid shared-expert gate (`None` means gate 1).
    pub shared_gate: Option<&'a [f32]>,
    pub out: &'a mut [f32],
}

/// F32 dot of one 16-weight NVFP4 group, even/odd interleaved in one chain (shared expert path).
fn moe_v14_shared_group_dot(w_bytes: &[u8], m_blk: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for pair in 0..(NVFP4_GROUP_SIZE / 2) {
        let b = w_bytes[pair];
        acc = decode_nvfp4_e2m1(b & 0x0F).mul_add(m_blk[pair * 2], acc);
        acc = decode_nvfp4_e2m1(b >> 4).mul_add(m_blk[pair * 2 + 1], acc);
    }
    acc
}

/// 16-lane `xor` butterfly (`8, 4, 2, 1`) as done by a CUDA half-warp; returns lane 0.
fn half_warp_xor_sum(mut lanes: [f32; 16]) -> f32 {
    for off in [8usize, 4, 2, 1] {
        let prev = lanes;
        for (i, v) in lanes.iter_mut().enumerate() {
            *v = prev[i] + prev[i ^ off];
        }
    }
    lanes[0]
}

/// Reference for `moe_nvfp4_down_shared_reduce_v14_sm120` (grid `(256, B, 1)`, `B = 1..=16`):
/// the V13 staged routed down (`moe_nvfp4_down_reduce_staged_v13_ref` arithmetic) plus the shared
/// expert `down_proj` (`[2048, 512]` NVFP4, F32 `shared_mid`) computed in the same block, combined as
/// `out = fma(sigmoid(shared_gate), shared_dot * shared_ts, routed_sum)`.
pub fn moe_nvfp4_down_shared_reduce_v14_ref(
    weights: &MoeNvfp4DirectWeights<'_>,
    shared_down: &Nvfp4WeightView<'_>,
    batch_size: usize,
    io: &mut MoeDownSharedReduceV14Io<'_>,
) -> Result<()> {
    check_v13_batch("batch_size", batch_size)?;
    shared_down.validate("shared_down")?;
    if shared_down.rows != HIDDEN_SIZE || shared_down.cols != MOE_V13_MID {
        return Err(KernelError::InvalidArgument(format!(
            "shared_down must be [{HIDDEN_SIZE}, {MOE_V13_MID}], got [{}, {}]",
            shared_down.rows, shared_down.cols
        )));
    }
    check_len("shared_mid", batch_size * MOE_V13_MID, io.shared_mid.len())?;

    // Shared expert rows, in the kernel's half-warp layout (lane `hl` owns groups 2hl, 2hl + 1).
    let mut shared_out = vec![0.0f32; batch_size * HIDDEN_SIZE];
    for tok in 0..batch_size {
        let m = &io.shared_mid[tok * MOE_V13_MID..(tok + 1) * MOE_V13_MID];
        for row in 0..HIDDEN_SIZE {
            let w_row = row * MOE_V13_DOWN_ROW_BYTES;
            let s_row = row * MOE_V13_DOWN_ROW_GROUPS;
            let mut lanes = [0.0f32; 16];
            for (hl, lane_v) in lanes.iter_mut().enumerate() {
                let g0 = hl * 2;
                let sc0 = decode_fp8_e4m3(shared_down.block_scales[s_row + g0]);
                let sc1 = decode_fp8_e4m3(shared_down.block_scales[s_row + g0 + 1]);
                let w = &shared_down.packed_weights[w_row + g0 * 8..w_row + g0 * 8 + 16];
                let d0 = moe_v14_shared_group_dot(&w[..8], &m[g0 * 16..g0 * 16 + 16]);
                let d1 = moe_v14_shared_group_dot(&w[8..], &m[g0 * 16 + 16..g0 * 16 + 32]);
                *lane_v = d1.mul_add(sc1, d0 * sc0);
            }
            shared_out[tok * HIDDEN_SIZE + row] =
                half_warp_xor_sum(lanes) * shared_down.tensor_scale;
        }
    }

    let mut staged = MoeDownReduceStagedV13Io {
        topk_ids: io.topk_ids,
        topk_weights: io.topk_weights,
        mid_bf16: io.mid_bf16,
        shared_out: &shared_out,
        shared_gate: io.shared_gate,
        out: io.out,
    };
    moe_nvfp4_down_reduce_staged_v13_ref(weights, batch_size, &mut staged)
}

/// `__shfl_down_sync` tree (`16, 8, 4, 2, 1`) over one 32-lane warp; returns lane 0.
fn warp_shfl_down_sum(mut lanes: [f32; 32]) -> f32 {
    for off in [16usize, 8, 4, 2, 1] {
        let prev = lanes;
        for (i, v) in lanes.iter_mut().enumerate() {
            *v = prev[i] + if i + off < 32 { prev[i + off] } else { prev[i] };
        }
    }
    lanes[0]
}

/// Per-warp `warp_reduce_sum` of 256 thread partials (8 warps).
fn block256_warp_sums(partials: &[f32; 256]) -> [f32; 8] {
    let mut sums = [0.0f32; 8];
    for (w, sum) in sums.iter_mut().enumerate() {
        let mut lanes = [0.0f32; 32];
        lanes.copy_from_slice(&partials[w * 32..(w + 1) * 32]);
        *sum = warp_shfl_down_sum(lanes);
    }
    sums
}

/// 256-thread block sum as done by `warp_reduce_sum` per warp, then a second `warp_reduce_sum`
/// over `s_red[0..8]` (lanes 8..31 zero) in warp 0.
fn block256_tree_sum(partials: &[f32; 256]) -> f32 {
    let mut lanes = [0.0f32; 32];
    lanes[..8].copy_from_slice(&block256_warp_sums(partials));
    warp_shfl_down_sum(lanes)
}

const V14_1_K8192: usize = 8192;

/// Reference for `gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120` (grid `(N, 1, 1)`, block 256,
/// `K = 8192`, `B = 1..=8`): thread `tid` owns weight bytes `[16 tid, 16 tid + 16)` (NVFP4 groups
/// `2 tid` and `2 tid + 1`) and reuses them for every token. Each group is an FP16 even/odd `half2`
/// chain scaled in F32, then the block reduces with `warp_reduce_sum` twice.
pub fn gemv_nvfp4_fp16x_small_n_k8192_b8_v14_ref(
    w: &Nvfp4WeightView<'_>,
    x_f32: &[f32],
    batch_size: usize,
    y_out: &mut [f32],
) -> Result<()> {
    w.validate("gemv_nvfp4_fp16x_small_n_k8192_b8_v14")?;
    check_v14_hc_gdn_batch("batch_size", batch_size)?;
    if w.cols != V14_1_K8192 {
        return Err(KernelError::InvalidArgument(format!(
            "gemv_nvfp4_fp16x_small_n_k8192_b8_v14 requires K = {V14_1_K8192}, got {}",
            w.cols
        )));
    }
    check_len("x_f32", batch_size * V14_1_K8192, x_f32.len())?;
    check_len("y_out", batch_size * w.rows, y_out.len())?;

    let x_fp16: Vec<f16> = x_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let bytes_per_row = V14_1_K8192 / 2;
    let groups_per_row = V14_1_K8192 / NVFP4_GROUP_SIZE;
    let half_chain = |bytes: &[u8], x: &[f16]| -> f32 {
        let mut lo = f16::ZERO;
        let mut hi = f16::ZERO;
        for (p, &b) in bytes.iter().enumerate() {
            let w_lo = f16::from_f32(decode_nvfp4_e2m1(b & 0x0F)).to_f32();
            let w_hi = f16::from_f32(decode_nvfp4_e2m1(b >> 4)).to_f32();
            lo = f16::from_f32(w_lo.mul_add(x[p * 2].to_f32(), lo.to_f32()));
            hi = f16::from_f32(w_hi.mul_add(x[p * 2 + 1].to_f32(), hi.to_f32()));
        }
        lo.to_f32() + hi.to_f32()
    };

    let mut partials = [0.0f32; 256];
    for row in 0..w.rows {
        let w_row = &w.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
        let s_row = &w.block_scales[row * groups_per_row..(row + 1) * groups_per_row];
        for b in 0..batch_size {
            let x_tok = &x_fp16[b * V14_1_K8192..(b + 1) * V14_1_K8192];
            for (tid, part) in partials.iter_mut().enumerate() {
                let bytes = &w_row[tid * 16..tid * 16 + 16];
                let x = &x_tok[tid * 32..tid * 32 + 32];
                let sc0 = decode_fp8_e4m3(s_row[tid * 2]);
                let sc1 = decode_fp8_e4m3(s_row[tid * 2 + 1]);
                let acc = half_chain(&bytes[..8], &x[..16]).mul_add(sc0, 0.0);
                *part = half_chain(&bytes[8..], &x[16..]).mul_add(sc1, acc);
            }
            y_out[b * w.rows + row] = block256_tree_sum(&partials) * w.tensor_scale;
        }
    }
    Ok(())
}

/// Shared-expert gate GEMV fused into `moe_nvfp4_down_shared_gated_reduce_v14_sm120`.
#[derive(Clone, Copy)]
pub struct MoeSharedGateWeightV14<'a> {
    /// `[2048]` BF16 shared-expert gate row.
    pub shared_gate_w: &'a [bf16],
    /// `[B, 2048]` F32 MoE input hidden state.
    pub x_in: &'a [f32],
}

/// Input/output buffers for `moe_nvfp4_down_shared_gated_reduce_v14_ref`.
pub struct MoeDownSharedGatedReduceV14Io<'a> {
    pub topk_ids: &'a [i32],
    pub topk_weights: &'a [f32],
    /// `[B, 8, 512]` BF16 routed SwiGLU activations.
    pub mid_bf16: &'a [bf16],
    /// `[B, 512]` F32 shared-expert SwiGLU activations.
    pub shared_mid: &'a [f32],
    /// Shared-expert gate weights (`None` means gate 1, as with a null `shared_gate_w`).
    pub shared_gate: Option<MoeSharedGateWeightV14<'a>>,
    pub out: &'a mut [f32],
}

/// Reference for `moe_nvfp4_down_shared_gated_reduce_v14_sm120` (grid `(256, B, 1)`, `B = 1..=16`):
/// `moe_nvfp4_down_shared_reduce_v14_ref` with the pre-sigmoid shared gate computed in-block as
/// `dot(shared_gate_w, x_in[tok])`. Thread `tid` owns elements `[8 tid, 8 tid + 8)` (one F32 FMA
/// chain), each warp reduces with `warp_reduce_sum`, and the 8 warp sums are added in order.
pub fn moe_nvfp4_down_shared_gated_reduce_v14_ref(
    weights: &MoeNvfp4DirectWeights<'_>,
    shared_down: &Nvfp4WeightView<'_>,
    batch_size: usize,
    io: &mut MoeDownSharedGatedReduceV14Io<'_>,
) -> Result<()> {
    check_v13_batch("batch_size", batch_size)?;
    let logits = match io.shared_gate {
        Some(gate) => {
            check_len("shared_gate_w", HIDDEN_SIZE, gate.shared_gate_w.len())?;
            check_len("x_in", batch_size * HIDDEN_SIZE, gate.x_in.len())?;
            let mut logits = vec![0.0f32; batch_size];
            let mut partials = [0.0f32; 256];
            for (tok, logit) in logits.iter_mut().enumerate() {
                let x = &gate.x_in[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE];
                for (tid, part) in partials.iter_mut().enumerate() {
                    *part = (tid * 8..tid * 8 + 8)
                        .fold(0.0f32, |acc, i| gate.shared_gate_w[i].to_f32().mul_add(x[i], acc));
                }
                *logit = block256_warp_sums(&partials).iter().sum();
            }
            Some(logits)
        }
        None => None,
    };
    let mut v14 = MoeDownSharedReduceV14Io {
        topk_ids: io.topk_ids,
        topk_weights: io.topk_weights,
        mid_bf16: io.mid_bf16,
        shared_mid: io.shared_mid,
        shared_gate: logits.as_deref(),
        out: io.out,
    };
    moe_nvfp4_down_shared_reduce_v14_ref(weights, shared_down, batch_size, &mut v14)
}

/// Layer-1 PLE / Engram weights shared by `fused_ple_engram_layer1_exact_4x2048` and
/// `fused_ple_engram_layer1_multi_slot_v14_sm120`.
#[derive(Clone, Copy)]
pub struct PleEngramLayer1Weights<'a> {
    /// `[8192]` BF16 Gemma (`1 + w`) query norm.
    pub norm_query: &'a [bf16],
    /// `[8192]` BF16 Gemma (`1 + w`) key norm.
    pub norm_key: &'a [bf16],
    /// `[8192]` BF16 Gemma (`1 + w`) norm applied before the conv.
    pub norm_conv: &'a [bf16],
    /// `[8192, 4]` BF16 causal depthwise conv (kernel 4, dilation 3).
    pub conv_w: &'a [bf16],
    pub eps: f32,
}

const PLE_TOTAL: usize = HC_COUNT * HIDDEN_SIZE;
const PLE_CONV_STATE_LEN: usize = 9;

/// Reference for `fused_ple_engram_layer1_exact_4x2048` (grid `(4, 1, 1)`, block 256): per stream
/// and token, Gemma RMSNorm on q and k, signed-sqrt sigmoid gate of `dot / sqrt(2048)`, Gemma RMSNorm
/// of `gate * v` before the dilated conv on the rolling 9-entry state, and the in-place residual
/// `hc = q + gated_v + silu(conv)`. Reductions follow the kernel's thread layout (`col = tid + 256 j`).
pub fn fused_ple_engram_layer1_exact_ref(
    w: &PleEngramLayer1Weights<'_>,
    hc_streams: &mut [f32],
    k_proj: &[f32],
    v_proj: &[f32],
    conv_state: &mut [f32],
    batch_size: usize,
) -> Result<()> {
    if batch_size == 0 {
        return Err(KernelError::InvalidArgument("batch_size must be non-zero".to_string()));
    }
    check_len("norm_query", PLE_TOTAL, w.norm_query.len())?;
    check_len("norm_key", PLE_TOTAL, w.norm_key.len())?;
    check_len("norm_conv", PLE_TOTAL, w.norm_conv.len())?;
    check_len("conv_w", PLE_TOTAL * 4, w.conv_w.len())?;
    check_len("hc_streams", batch_size * PLE_TOTAL, hc_streams.len())?;
    check_len("k_proj", batch_size * PLE_TOTAL, k_proj.len())?;
    check_len("v_proj", batch_size * HIDDEN_SIZE, v_proj.len())?;
    check_len("conv_state", PLE_TOTAL * PLE_CONV_STATE_LEN, conv_state.len())?;

    let n = HIDDEN_SIZE as f32;
    let inv_sqrt_n = 1.0 / n.sqrt();
    let col = |tid: usize, j: usize| tid + j * 256;
    let mut pa = [0.0f32; 256];
    let mut pb = [0.0f32; 256];
    for s in 0..HC_COUNT {
        let s_base = s * HIDDEN_SIZE;
        for t in 0..batch_size {
            let q = &hc_streams[t * PLE_TOTAL + s_base..t * PLE_TOTAL + s_base + HIDDEN_SIZE];
            let k = &k_proj[t * PLE_TOTAL + s_base..t * PLE_TOTAL + s_base + HIDDEN_SIZE];
            let v = &v_proj[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE];

            for tid in 0..256 {
                pa[tid] = (0..8).fold(0.0f32, |a, j| q[col(tid, j)].mul_add(q[col(tid, j)], a));
                pb[tid] = (0..8).fold(0.0f32, |a, j| k[col(tid, j)].mul_add(k[col(tid, j)], a));
            }
            let inv_q = 1.0 / (block256_tree_sum(&pa) / n + w.eps).sqrt();
            let inv_k = 1.0 / (block256_tree_sum(&pb) / n + w.eps).sqrt();

            for (tid, p) in pa.iter_mut().enumerate() {
                *p = (0..8).fold(0.0f32, |a, j| {
                    let c = col(tid, j);
                    let qn = q[c] * inv_q * (1.0 + w.norm_query[s_base + c].to_f32());
                    let kn = k[c] * inv_k * (1.0 + w.norm_key[s_base + c].to_f32());
                    qn.mul_add(kn, a)
                });
            }
            let g = block256_tree_sum(&pa) * inv_sqrt_n;
            let g_sign = if g > 0.0 {
                1.0
            } else if g < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gate = 1.0 / (1.0 + (-(g.abs().max(PLE_CLAMP_EPS).sqrt() * g_sign)).exp());

            for (tid, p) in pa.iter_mut().enumerate() {
                *p = (0..8).fold(0.0f32, |a, j| {
                    let gv = gate * v[col(tid, j)];
                    gv.mul_add(gv, a)
                });
            }
            let inv_gv = 1.0 / (block256_tree_sum(&pa) / n + w.eps).sqrt();

            for (c, &v_c) in v.iter().enumerate() {
                let ch = s_base + c;
                let gv = gate * v_c;
                let gv_norm = gv * inv_gv * (1.0 + w.norm_conv[ch].to_f32());
                let cw = &w.conv_w[ch * 4..ch * 4 + 4];
                let st = &mut conv_state[ch * PLE_CONV_STATE_LEN..(ch + 1) * PLE_CONV_STATE_LEN];
                let conv_raw = st[0].mul_add(
                    cw[0].to_f32(),
                    st[3].mul_add(cw[1].to_f32(), st[6].mul_add(cw[2].to_f32(), gv_norm * cw[3].to_f32())),
                );
                st.copy_within(1.., 0);
                st[PLE_CONV_STATE_LEN - 1] = gv_norm;
                let idx = t * PLE_TOTAL + ch;
                let silu = conv_raw / (1.0 + (-conv_raw).exp());
                hc_streams[idx] = hc_streams[idx] + gv + silu;
            }
        }
    }
    Ok(())
}

/// Reference for `fused_ple_engram_layer1_multi_slot_v14_sm120` (grid `(4, C, 1)`, block 256): row
/// `r` of the `[C, 4, 2048]` / `[C, 2048]` buffers runs the exact single-token Layer-1 PLE body on
/// its own slot conv state `conv_states[r]` (the device kernel reads `conv_state_ptrs[r]`), so slot
/// to row assignment can rotate between steps without touching other slots' states.
pub fn fused_ple_engram_layer1_multi_slot_v14_ref(
    w: &PleEngramLayer1Weights<'_>,
    hc_streams: &mut [f32],
    k_proj: &[f32],
    v_proj: &[f32],
    conv_states: &mut [&mut [f32]],
    num_rows: usize,
) -> Result<()> {
    if num_rows == 0 {
        return Err(KernelError::InvalidArgument("C must be non-zero".to_string()));
    }
    check_len("conv_states", num_rows, conv_states.len())?;
    check_len("hc_streams", num_rows * PLE_TOTAL, hc_streams.len())?;
    check_len("k_proj", num_rows * PLE_TOTAL, k_proj.len())?;
    check_len("v_proj", num_rows * HIDDEN_SIZE, v_proj.len())?;
    for (row, state) in conv_states.iter_mut().enumerate() {
        fused_ple_engram_layer1_exact_ref(
            w,
            &mut hc_streams[row * PLE_TOTAL..(row + 1) * PLE_TOTAL],
            &k_proj[row * PLE_TOTAL..(row + 1) * PLE_TOTAL],
            &v_proj[row * HIDDEN_SIZE..(row + 1) * HIDDEN_SIZE],
            state,
            1,
        )?;
    }
    Ok(())
}

// ============================================================================
// V15 (Wave 5A): DFlash2 draft model references (`dflash2_*_v15_sm120`) and the B = 8
// expert-major MoE parity reference (8 rows / block, chunk-of-4 token reuse).
// ============================================================================

/// DFlash2 draft query heads.
pub const DFLASH2_NUM_Q_HEADS: usize = 16;
/// DFlash2 draft KV heads (GQA group of 8).
pub const DFLASH2_NUM_KV_HEADS: usize = 2;
/// DFlash2 draft head dim (full NeoX rotary, `partial_rotary_factor = 1.0`).
pub const DFLASH2_HEAD_DIM: usize = 128;
/// DFlash2 BF16 draft KV ring length; slot of position `p` is `p & (DFLASH2_SLIDING_WINDOW - 1)`.
pub const DFLASH2_SLIDING_WINDOW: usize = 2048;
/// Row stride of the fused draft `[Q (2048) | K (256) | V (256)]` projection.
pub const DFLASH2_QKV_STRIDE: usize = (DFLASH2_NUM_Q_HEADS + 2 * DFLASH2_NUM_KV_HEADS) * DFLASH2_HEAD_DIM;
/// Row stride of the selector top-k outputs (`out_topk_ids` / `out_topk_probs`).
pub const DFLASH2_TOPK_STRIDE: usize = 32;
const DFLASH2_CONV_GROUP: usize = 16;
const DFLASH2_CONV_GROUPS: usize = HIDDEN_SIZE / DFLASH2_CONV_GROUP;
const DFLASH2_KV_WIDTH: usize = DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM;

/// `DFlashGroupedConv` reference matching `dflash2_grouped_conv_v15_sm120` (`hidden = 2048`,
/// 2 taps, 128 groups of 16 channels). `prepare` builds the per-token effective depthwise kernel
/// `k[t][h] = base_kernel[side][t][h] + coeffs_all[b][side][t][h / 16]`; `finish` applies it as a
/// causal 2-tap conv that never crosses a `block_size` boundary:
/// `out[b][h] = k[0][h] * x[b][h] + (b % block_size >= 1 ? k[1][h] * x[b - 1][h] : 0)`.
/// `x` is `[B, 2048]`, `coeffs_all` `[B, 2, 2, 128]`, `base_kernel` `[2, 2, 2048]`; `out` is the
/// FP32 value the kernel rounds to BF16.
pub fn dflash2_grouped_conv_ref(
    x: &[bf16],
    coeffs_all: &[bf16],
    base_kernel: &[bf16],
    batch: usize,
    side: usize,
    block_size: usize,
    out: &mut [f32],
) -> Result<()> {
    if batch == 0 || side > 1 || block_size == 0 {
        return Err(KernelError::InvalidArgument(format!(
            "dflash2_grouped_conv: batch {batch} must be > 0, side {side} must be 0 or 1, block_size {block_size} must be > 0"
        )));
    }
    check_len("x", batch * HIDDEN_SIZE, x.len())?;
    check_len("coeffs_all", batch * 4 * DFLASH2_CONV_GROUPS, coeffs_all.len())?;
    check_len("base_kernel", 4 * HIDDEN_SIZE, base_kernel.len())?;
    check_len("out", batch * HIDDEN_SIZE, out.len())?;

    for b in 0..batch {
        let c0 = &coeffs_all[((b * 2 + side) * 2) * DFLASH2_CONV_GROUPS..][..DFLASH2_CONV_GROUPS];
        let c1 = &coeffs_all[((b * 2 + side) * 2 + 1) * DFLASH2_CONV_GROUPS..][..DFLASH2_CONV_GROUPS];
        for h in 0..HIDDEN_SIZE {
            let g = h / DFLASH2_CONV_GROUP;
            let k0 = base_kernel[(side * 2) * HIDDEN_SIZE + h].to_f32() + c0[g].to_f32();
            let tap0 = k0 * x[b * HIDDEN_SIZE + h].to_f32();
            out[b * HIDDEN_SIZE + h] = if b % block_size >= 1 {
                let k1 = base_kernel[(side * 2 + 1) * HIDDEN_SIZE + h].to_f32() + c1[g].to_f32();
                k1.mul_add(x[(b - 1) * HIDDEN_SIZE + h].to_f32(), tap0)
            } else {
                tap0
            };
        }
    }
    Ok(())
}

/// RMSNorm epsilon and NeoX RoPE base shared by the DFlash2 Q/K norm + rotary references.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DFlash2RopeParams {
    pub eps: f32,
    pub rope_theta: f32,
}

/// Qwen3 head RMSNorm (`weight[d]` directly, not `1 + weight[d]`) followed by exact NeoX full
/// RoPE at `pos` on one 128-dim head, in place: pairs `(d, d + 64)` rotate by
/// `pos * rope_theta^(-2 d / 128)`. Matches one block of `dflash2_qk_norm_rope_kv_write_v15_sm120`
/// before its BF16 store.
pub fn dflash2_head_norm_rope_ref(
    head: &mut [f32],
    norm_w: &[bf16],
    pos: usize,
    rope: DFlash2RopeParams,
) -> Result<()> {
    check_len("head", DFLASH2_HEAD_DIM, head.len())?;
    check_len("norm_w", DFLASH2_HEAD_DIM, norm_w.len())?;
    let mean_sq = head.iter().map(|v| v * v).sum::<f32>() / DFLASH2_HEAD_DIM as f32;
    let inv = 1.0 / (mean_sq + rope.eps).sqrt();
    let mut y = [0.0f32; DFLASH2_HEAD_DIM];
    for ((yd, &hd), w) in y.iter_mut().zip(head.iter()).zip(norm_w) {
        *yd = hd * inv * w.to_f32();
    }
    let half = DFLASH2_HEAD_DIM / 2;
    for i in 0..half {
        let inv_freq = f64::from(rope.rope_theta).powf(-2.0 * i as f64 / DFLASH2_HEAD_DIM as f64);
        let (s, c) = (pos as f64 * inv_freq).sin_cos();
        let (s, c) = (s as f32, c as f32);
        head[i] = y[i] * c - y[i + half] * s;
        head[i + half] = y[i + half] * c + y[i] * s;
    }
    Ok(())
}

/// Context write path of `dflash2_qk_norm_rope_kv_write_v15_sm120` (`write_ctx = 1`): token `b`
/// of `kv` (`[B, 512]` = `[K (2 x 128) | V (2 x 128)]`) lands at ring slot
/// `(start_pos + b) & 2047`; K is RMSNormed with `k_norm_w` and roped at `start_pos + b`, V is
/// copied. Both rings are BF16 `[2048, 2, 128]`.
pub fn dflash2_kv_ring_write_ref(
    kv: &[bf16],
    k_norm_w: &[bf16],
    start_pos: usize,
    batch: usize,
    rope: DFlash2RopeParams,
    k_ring: &mut [bf16],
    v_ring: &mut [bf16],
) -> Result<()> {
    check_len("kv", batch * 2 * DFLASH2_KV_WIDTH, kv.len())?;
    check_len("k_ring", DFLASH2_SLIDING_WINDOW * DFLASH2_KV_WIDTH, k_ring.len())?;
    check_len("v_ring", DFLASH2_SLIDING_WINDOW * DFLASH2_KV_WIDTH, v_ring.len())?;
    for b in 0..batch {
        let pos = start_pos + b;
        let slot = pos & (DFLASH2_SLIDING_WINDOW - 1);
        let row = &kv[b * 2 * DFLASH2_KV_WIDTH..(b + 1) * 2 * DFLASH2_KV_WIDTH];
        for kvh in 0..DFLASH2_NUM_KV_HEADS {
            let src = &row[kvh * DFLASH2_HEAD_DIM..(kvh + 1) * DFLASH2_HEAD_DIM];
            let mut head: Vec<f32> = src.iter().map(|v| v.to_f32()).collect();
            dflash2_head_norm_rope_ref(&mut head, k_norm_w, pos, rope)?;
            let dst = (slot * DFLASH2_NUM_KV_HEADS + kvh) * DFLASH2_HEAD_DIM;
            for (d, &v) in head.iter().enumerate() {
                k_ring[dst + d] = bf16::from_f32(v);
            }
            v_ring[dst..dst + DFLASH2_HEAD_DIM]
                .copy_from_slice(&row[DFLASH2_KV_WIDTH + kvh * DFLASH2_HEAD_DIM..][..DFLASH2_HEAD_DIM]);
        }
    }
    Ok(())
}

/// Shape parameters of `dflash2_sliding_attn_ref`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DFlash2SlidingAttnParams {
    /// Committed context length; block token `b` sits at position `prefix_len + b`.
    pub prefix_len: usize,
    /// Causal mask inside the block (`kb <= qb`) instead of full block attention.
    pub is_causal: bool,
    /// Number of split-KV partitions of the ring context (merged by log-sum-exp).
    pub num_splits: usize,
    pub rope: DFlash2RopeParams,
}

/// Buffers of `dflash2_sliding_attn_ref`.
pub struct DFlash2SlidingAttnIo<'a> {
    /// `[B, 2560]` raw draft `[Q | K | V]` projections (pre-norm, pre-rope).
    pub qkv_blk: &'a [bf16],
    pub q_norm_w: &'a [bf16],
    pub k_norm_w: &'a [bf16],
    /// `[2048, 2, 128]` BF16 rings of normed + roped context K and raw V.
    pub k_ring: &'a [bf16],
    pub v_ring: &'a [bf16],
    /// `[B, 16, 128]` attention output (FP32 value the kernels round to BF16).
    pub out: &'a mut [f32],
}

/// Online-softmax FP32 partial of one split (`m`, `l`, unnormalized `acc`).
struct DFlash2AttnPartial {
    m: f32,
    l: f32,
    acc: [f32; DFLASH2_HEAD_DIM],
}

impl DFlash2AttnPartial {
    fn new() -> Self {
        Self { m: -1e30, l: 0.0, acc: [0.0; DFLASH2_HEAD_DIM] }
    }

    fn push(&mut self, q: &[f32], k: impl Fn(usize) -> f32, v: impl Fn(usize) -> f32, scale: f32) {
        let s = (0..DFLASH2_HEAD_DIM).map(|d| q[d] * k(d)).sum::<f32>() * scale;
        let m_new = self.m.max(s);
        let corr = (self.m - m_new).exp();
        let p = (s - m_new).exp();
        self.l = self.l.mul_add(corr, p);
        for (d, a) in self.acc.iter_mut().enumerate() {
            *a = a.mul_add(corr, p * v(d));
        }
        self.m = m_new;
    }
}

/// Exact DFlash2 draft attention reference covering `dflash2_qk_norm_rope_kv_write_v15_sm120`
/// (`write_ctx = 0`, in-place BF16 Q/K norm + NeoX RoPE), `dflash2_attn_sliding_bf16_v15_sm120`
/// and `dflash2_attn_splitkv_reduce_v15_sm120`: 16 Q / 2 KV heads, head_dim 128, scale
/// `1 / sqrt(128)`, 2048-token sliding window. Query `qb` at `pos_q = prefix + qb` attends ring
/// context `[max(0, pos_q - 2047), prefix)` split into `num_splits` equal partitions, plus (in
/// split 0) block tokens `0..=qb` (causal) or `0..B`; partials merge by log-sum-exp rescaling.
pub fn dflash2_sliding_attn_ref(
    params: &DFlash2SlidingAttnParams,
    batch: usize,
    io: &mut DFlash2SlidingAttnIo<'_>,
) -> Result<()> {
    if batch == 0 || params.num_splits == 0 {
        return Err(KernelError::InvalidArgument(format!(
            "dflash2_sliding_attn: batch {batch} and num_splits {} must be > 0",
            params.num_splits
        )));
    }
    const HD: usize = DFLASH2_HEAD_DIM;
    check_len("qkv_blk", batch * DFLASH2_QKV_STRIDE, io.qkv_blk.len())?;
    check_len("k_ring", DFLASH2_SLIDING_WINDOW * DFLASH2_KV_WIDTH, io.k_ring.len())?;
    check_len("v_ring", DFLASH2_SLIDING_WINDOW * DFLASH2_KV_WIDTH, io.v_ring.len())?;
    check_len("out", batch * DFLASH2_NUM_Q_HEADS * HD, io.out.len())?;

    // In-place kernel semantics: normed + roped Q / K are stored back as BF16.
    let heads = DFLASH2_NUM_Q_HEADS + DFLASH2_NUM_KV_HEADS;
    let mut qk = vec![0.0f32; batch * heads * HD];
    for b in 0..batch {
        for h in 0..heads {
            let src = &io.qkv_blk[b * DFLASH2_QKV_STRIDE + h * HD..][..HD];
            let mut head: Vec<f32> = src.iter().map(|v| v.to_f32()).collect();
            let w = if h < DFLASH2_NUM_Q_HEADS { io.q_norm_w } else { io.k_norm_w };
            dflash2_head_norm_rope_ref(&mut head, w, params.prefix_len + b, params.rope)?;
            for (dst, v) in qk[(b * heads + h) * HD..][..HD].iter_mut().zip(head) {
                *dst = bf16::from_f32(v).to_f32();
            }
        }
    }

    let scale = (HD as f32).sqrt().recip();
    let prefix = params.prefix_len;
    let group = DFLASH2_NUM_Q_HEADS / DFLASH2_NUM_KV_HEADS;
    let v_off = DFLASH2_NUM_Q_HEADS * HD + DFLASH2_KV_WIDTH;
    for qb in 0..batch {
        let pos_q = prefix + qb;
        let ctx_start = pos_q.saturating_sub(DFLASH2_SLIDING_WINDOW - 1).min(prefix);
        let per = (prefix - ctx_start).div_ceil(params.num_splits);
        let nb = if params.is_causal { qb + 1 } else { batch };
        for qh in 0..DFLASH2_NUM_Q_HEADS {
            let kvh = qh / group;
            let q = &qk[(qb * heads + qh) * HD..][..HD];
            let mut parts = Vec::with_capacity(params.num_splits);
            for split in 0..params.num_splits {
                let mut part = DFlash2AttnPartial::new();
                let k_beg = (ctx_start + split * per).min(prefix);
                let k_end = (k_beg + per).min(prefix);
                for kp in k_beg..k_end {
                    let base = ((kp & (DFLASH2_SLIDING_WINDOW - 1)) * DFLASH2_NUM_KV_HEADS + kvh) * HD;
                    part.push(q, |d| io.k_ring[base + d].to_f32(), |d| io.v_ring[base + d].to_f32(), scale);
                }
                if split == 0 {
                    for kb in 0..nb {
                        let k = &qk[(kb * heads + DFLASH2_NUM_Q_HEADS + kvh) * HD..][..HD];
                        let v = &io.qkv_blk[kb * DFLASH2_QKV_STRIDE + v_off + kvh * HD..][..HD];
                        part.push(q, |d| k[d], |d| v[d].to_f32(), scale);
                    }
                }
                parts.push(part);
            }
            let m_max = parts.iter().map(|p| p.m).fold(-1e30f32, f32::max);
            let l_sum: f32 = parts.iter().map(|p| p.l * (p.m - m_max).exp()).sum();
            let out = &mut io.out[(qb * DFLASH2_NUM_Q_HEADS + qh) * HD..][..HD];
            for (d, o) in out.iter_mut().enumerate() {
                let acc: f32 = parts.iter().map(|p| p.acc[d] * (p.m - m_max).exp()).sum();
                *o = acc / l_sum;
            }
        }
    }
    Ok(())
}

/// Inputs of `dflash2_candidate_selector_walk_ref` (`dflash2_candidate_selector_walk_v15_sm120`).
pub struct DFlash2SelectorInputs<'a> {
    /// `[num_steps, cand_stride]` candidate token ids (first `top_k` used).
    pub cand_ids: &'a [i32],
    /// `[num_steps, cand_stride]` unary candidate logits.
    pub unary_logits: &'a [f32],
    /// `[num_steps, state_rank]` projected draft hidden states.
    pub proj_hidden: &'a [bf16],
    /// `[vocab, state_rank]` predecessor codebook.
    pub pred_codebook: &'a [bf16],
    /// `[vocab, state_rank]` successor codebook.
    pub succ_codebook: &'a [bf16],
    pub anchor_token: i32,
    /// `d_sample_f32[0]`; `<= 0` selects greedy.
    pub inv_temp: f32,
    /// `d_rng_u32`: Philox key `(rng[0], rng[1])`, counter `rng[2]`, `rng[3] == 1` forces greedy.
    pub rng: [u32; 4],
    pub num_steps: usize,
    pub top_k: usize,
    pub cand_stride: usize,
    pub state_rank: usize,
}

/// Outputs of `dflash2_candidate_selector_walk_ref`.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2SelectorOut {
    /// `[num_steps]` chosen draft tokens.
    pub draft_ids: Vec<i32>,
    /// `[num_steps, 32]` candidate ids (`-1` past `top_k`).
    pub topk_ids: Vec<i32>,
    /// `[num_steps, 32]` selection distribution (one-hot when greedy, `0` past `top_k`).
    pub topk_probs: Vec<f32>,
    /// `[num_steps]` valid entries per step (`top_k`).
    pub topk_lens: Vec<i32>,
}

/// Exact `CandidateSelector` sequential walk: equivalent to building the full
/// `[num_steps, top_k, top_k]` pairwise lattice and sampling a path through it, but only scores
/// the row of the predecessor actually chosen. Step `s` scores candidate `c` as
/// `unary[s][c] + sum_r pred[prev][r] * proj[s][r] * succ[cand[s][c]][r]` (`prev` = anchor at
/// step 0, else the previous choice), then picks the argmax (greedy) or samples the
/// `softmax(score * inv_temp)` with Philox `u = philox_u01(rng[0], rng[1], rng[2], s)`.
pub fn dflash2_candidate_selector_walk_ref(inp: &DFlash2SelectorInputs<'_>) -> Result<DFlash2SelectorOut> {
    let (steps, k, stride, rank) = (inp.num_steps, inp.top_k, inp.cand_stride, inp.state_rank);
    if steps == 0 || k == 0 || k > DFLASH2_TOPK_STRIDE || k > stride || rank == 0 || rank % 8 != 0 || rank > 1024 {
        return Err(KernelError::InvalidArgument(format!(
            "dflash2_candidate_selector_walk: num_steps {steps} > 0, top_k {k} in 1..=min(32, cand_stride {stride}), \
             state_rank {rank} a multiple of 8 in 8..=1024 required"
        )));
    }
    check_len("cand_ids", steps * stride, inp.cand_ids.len())?;
    check_len("unary_logits", steps * stride, inp.unary_logits.len())?;
    check_len("proj_hidden", steps * rank, inp.proj_hidden.len())?;
    let vocab = inp.pred_codebook.len() / rank;
    check_len("pred_codebook", vocab * rank, inp.pred_codebook.len())?;
    check_len("succ_codebook", vocab * rank, inp.succ_codebook.len())?;
    let check_tok = |name: &'static str, t: i32| -> Result<usize> {
        if t < 0 || t as usize >= vocab {
            return Err(KernelError::OutOfBounds { name, index: t.max(0) as usize, limit: vocab });
        }
        Ok(t as usize)
    };
    check_tok("anchor_token", inp.anchor_token)?;
    for s in 0..steps {
        for &c in &inp.cand_ids[s * stride..s * stride + k] {
            check_tok("cand_ids", c)?;
        }
    }

    let greedy = inp.inv_temp <= 0.0 || inp.rng[3] == 1;
    let mut out = DFlash2SelectorOut {
        draft_ids: vec![0; steps],
        topk_ids: vec![-1; steps * DFLASH2_TOPK_STRIDE],
        topk_probs: vec![0.0; steps * DFLASH2_TOPK_STRIDE],
        topk_lens: vec![k as i32; steps],
    };
    let mut prev = inp.anchor_token as usize;
    let mut a = vec![0.0f32; rank];
    let mut scores = vec![0.0f32; k];
    for s in 0..steps {
        for (r, ar) in a.iter_mut().enumerate() {
            *ar = inp.pred_codebook[prev * rank + r].to_f32() * inp.proj_hidden[s * rank + r].to_f32();
        }
        for (c, sc) in scores.iter_mut().enumerate() {
            let cid = inp.cand_ids[s * stride + c] as usize;
            let succ = &inp.succ_codebook[cid * rank..(cid + 1) * rank];
            let dot: f32 = a.iter().zip(succ).map(|(&x, w)| x * w.to_f32()).sum();
            *sc = inp.unary_logits[s * stride + c] + dot;
        }
        let probs = &mut out.topk_probs[s * DFLASH2_TOPK_STRIDE..][..k];
        let chosen = if greedy {
            let mut best = 0usize;
            for c in 1..k {
                if scores[c] > scores[best] {
                    best = c;
                }
            }
            probs[best] = 1.0;
            best
        } else {
            let m = scores.iter().map(|v| v * inp.inv_temp).fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (p, &sc) in probs.iter_mut().zip(&scores) {
                *p = (sc * inp.inv_temp - m).exp();
                sum += *p;
            }
            for p in probs.iter_mut() {
                *p /= sum;
            }
            let u = philox_u01_ref(inp.rng[0], inp.rng[1], inp.rng[2], s as u32);
            let mut cum = 0.0f32;
            let mut pick = k - 1;
            for (c, &p) in probs.iter().enumerate() {
                cum += p;
                if u < cum {
                    pick = c;
                    break;
                }
            }
            pick
        };
        out.topk_ids[s * DFLASH2_TOPK_STRIDE..][..k].copy_from_slice(&inp.cand_ids[s * stride..s * stride + k]);
        let tok = inp.cand_ids[s * stride + chosen];
        out.draft_ids[s] = tok;
        prev = tok as usize;
    }
    Ok(out)
}

/// One NVFP4 16-weight group decoded once to FP16 even / odd lanes (`half2` pairs on the GPU).
fn fp4_group_to_f16_pairs(w_bytes: &[u8]) -> ([f16; NVFP4_GROUP_SIZE / 2], [f16; NVFP4_GROUP_SIZE / 2]) {
    let mut lo = [f16::ZERO; NVFP4_GROUP_SIZE / 2];
    let mut hi = [f16::ZERO; NVFP4_GROUP_SIZE / 2];
    for (pair, &b) in w_bytes.iter().take(NVFP4_GROUP_SIZE / 2).enumerate() {
        lo[pair] = f16::from_f32(decode_nvfp4_e2m1(b & 0x0F));
        hi[pair] = f16::from_f32(decode_nvfp4_e2m1(b >> 4));
    }
    (lo, hi)
}

/// FP16x2 chain dot of a pre-decoded group against 16 FP16 activations.
fn fp16x_pre_decoded_group_dot(w: &([f16; NVFP4_GROUP_SIZE / 2], [f16; NVFP4_GROUP_SIZE / 2]), x_blk: &[f16]) -> f32 {
    let mut a_lo = f16::ZERO;
    let mut a_hi = f16::ZERO;
    for pair in 0..(NVFP4_GROUP_SIZE / 2) {
        a_lo = f16::from_f32(w.0[pair].to_f32().mul_add(x_blk[pair * 2].to_f32(), a_lo.to_f32()));
        a_hi = f16::from_f32(w.1[pair].to_f32().mul_add(x_blk[pair * 2 + 1].to_f32(), a_hi.to_f32()));
    }
    a_lo.to_f32() + a_hi.to_f32()
}

/// B = 8 expert-major MoE reference matching the V15 pair
/// `moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120` (8 rows / block; each weight group is
/// decoded ONCE per chunk of up to 4 tokens routed to the expert and applied to all of them) and
/// `moe_nvfp4_down_reduce_expert_major_v15_sm120` (8 rows / block). Per-token arithmetic is the
/// same as the V13 expert-major references, so `mid_out` and `slot_out` match them.
pub fn moe_expert_major_v15_parity_ref(
    weights: &MoeNvfp4DirectWeights<'_>,
    groups: &MoeExpertGroupsV13,
    x_f32: &[f32],
    topk_weights: &[f32],
    batch_size: usize,
    mid_out: &mut [bf16],
    slot_out: &mut [f32],
) -> Result<()> {
    const ROWS_PER_BLOCK: usize = 8;
    const TOKEN_CHUNK: usize = 4;
    check_moe_v13_batch("batch_size", batch_size)?;
    check_moe_v13_weights(weights)?;
    check_moe_v13_groups(groups, batch_size, weights.num_experts)?;
    check_len("x_f32", batch_size * HIDDEN_SIZE, x_f32.len())?;
    check_len("topk_weights", batch_size * 8, topk_weights.len())?;
    check_len("mid_out", batch_size * 8 * MOE_V13_MID, mid_out.len())?;
    check_len("slot_out", batch_size * 8 * HIDDEN_SIZE, slot_out.len())?;

    let x16: Vec<f16> = x_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let k_groups = HIDDEN_SIZE / NVFP4_GROUP_SIZE;
    for gi in 0..groups.num_active {
        let e = groups.active_experts[gi] as usize;
        let beg = groups.group_offsets[gi] as usize;
        let end = groups.group_offsets[gi + 1] as usize;
        let entries = &groups.group_entries[beg..end];

        for row_blk in 0..MOE_V13_MID / ROWS_PER_BLOCK {
            for warp in 0..ROWS_PER_BLOCK {
                let row = row_blk * ROWS_PER_BLOCK + warp;
                let w_off = e * MOE_V13_GATE_UP_BYTES + row * (HIDDEN_SIZE / 2);
                let s_off = e * MOE_V13_GATE_UP_SCALES + row * k_groups;
                for chunk in entries.chunks(TOKEN_CHUNK) {
                    let mut g_acc = [0.0f32; TOKEN_CHUNK];
                    let mut u_acc = [0.0f32; TOKEN_CHUNK];
                    for g in 0..k_groups {
                        let gw = fp4_group_to_f16_pairs(&weights.gate_u8[w_off + g * 8..]);
                        let uw = fp4_group_to_f16_pairs(&weights.up_u8[w_off + g * 8..]);
                        let gs = decode_fp8_e4m3(weights.gate_sc[s_off + g]);
                        let us = decode_fp8_e4m3(weights.up_sc[s_off + g]);
                        for (t, &ent) in chunk.iter().enumerate() {
                            let tok = ent as usize / 8;
                            let x_blk = &x16[tok * HIDDEN_SIZE + g * NVFP4_GROUP_SIZE..][..NVFP4_GROUP_SIZE];
                            g_acc[t] = fp16x_pre_decoded_group_dot(&gw, x_blk).mul_add(gs, g_acc[t]);
                            u_acc[t] = fp16x_pre_decoded_group_dot(&uw, x_blk).mul_add(us, u_acc[t]);
                        }
                    }
                    for (t, &ent) in chunk.iter().enumerate() {
                        let gv = g_acc[t] * weights.gate_ts[e];
                        let uv = u_acc[t] * weights.up_ts[e];
                        let silu_g = gv / (1.0f32 + (-gv).exp());
                        mid_out[ent as usize * MOE_V13_MID + row] = bf16::from_f32(silu_g * uv);
                    }
                }
            }
        }
    }

    for gi in 0..groups.num_active {
        let e = groups.active_experts[gi] as usize;
        let beg = groups.group_offsets[gi] as usize;
        let end = groups.group_offsets[gi + 1] as usize;
        for row_blk in 0..HIDDEN_SIZE / ROWS_PER_BLOCK {
            for warp in 0..ROWS_PER_BLOCK {
                let row = row_blk * ROWS_PER_BLOCK + warp;
                let w_row = (e * HIDDEN_SIZE + row) * MOE_V13_DOWN_ROW_BYTES;
                let s_row = (e * HIDDEN_SIZE + row) * MOE_V13_DOWN_ROW_GROUPS;
                for &ent in &groups.group_entries[beg..end] {
                    let ent = ent as usize;
                    let mid = &mid_out[ent * MOE_V13_MID..(ent + 1) * MOE_V13_MID];
                    let mut dot = 0.0f32;
                    for g in 0..MOE_V13_DOWN_ROW_GROUPS {
                        let sc = decode_fp8_e4m3(weights.down_sc[s_row + g]);
                        let wb = &weights.down_u8[w_row + g * 8..w_row + g * 8 + 8];
                        let m_blk = &mid[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
                        dot = moe_v13_down_group_dot(wb, m_blk).mul_add(sc, dot);
                    }
                    slot_out[ent * HIDDEN_SIZE + row] = dot * (topk_weights[ent] * weights.down_ts[e]);
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// V16 (Wave 6A): DFlash2 FP8 GEMV (`dflash2_gemv_fp8_b8_v16_sm120`), B = 8 shortlist lm_head
// Top-K (`gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120`) and the BF16-slot MoE reducer
// (`moe_reduce_8slots_shared_bf16_v16_sm120`).
// ============================================================================

/// Shape of `dflash2_gemv_fp8_b8_ref`: `Y[batch, n] (+)= row_scale[n] * (W_fp8[n, k] . X[batch, k])`.
#[derive(Debug, Clone, Copy)]
pub struct DFlash2GemvFp8Params {
    pub n: usize,
    pub k: usize,
    pub batch: usize,
    pub add_residual: bool,
}

fn check_v16_b8(name: &'static str, batch: usize) -> Result<()> {
    if batch == 0 || batch > 8 {
        return Err(KernelError::InvalidArgument(format!("{name} must be in 1..=8, got {batch}")));
    }
    Ok(())
}

fn check_fp8_gemv_shape(n: usize, k: usize) -> Result<()> {
    if n == 0 || k == 0 || !k.is_multiple_of(32) {
        return Err(KernelError::InvalidArgument(format!(
            "fp8 gemv shape ({n}x{k}) must be non-zero with k divisible by 32"
        )));
    }
    Ok(())
}

/// Per-row FP8 E4M3 quantization of a BF16 `[n, k]` weight: `row_scale[r] = amax(row) / 448`
/// and `W_fp8[r, i] = e4m3(W[r, i] / row_scale[r])` (all-zero rows store zeros with scale 1).
pub fn quantize_bf16_to_fp8_e4m3_rowwise_ref(w: &[bf16], n: usize, k: usize) -> Result<(Vec<u8>, Vec<f32>)> {
    check_fp8_gemv_shape(n, k)?;
    check_len("w", n * k, w.len())?;
    let mut w_fp8 = vec![0u8; n * k];
    let mut row_scale = vec![0.0f32; n];
    let mut row = vec![0.0f32; k];
    for (r, scale) in row_scale.iter_mut().enumerate() {
        for (dst, src) in row.iter_mut().zip(&w[r * k..(r + 1) * k]) {
            *dst = src.to_f32();
        }
        *scale = quantize_kv_head_to_fp8(&row, &mut w_fp8[r * k..(r + 1) * k])?;
    }
    Ok((w_fp8, row_scale))
}

/// CPU reference of `dflash2_gemv_fp8_b8_v16_sm120` for `1 <= batch <= 8`:
/// `val = row_scale[r] * sum_i e4m3(W[r, i]) * X[b, i]` in FP32, then
/// `Y[b, r] = bf16(Y[b, r] + val)` when `add_residual`, else `bf16(val)`.
pub fn dflash2_gemv_fp8_b8_ref(
    w_fp8: &[u8],
    row_scale: &[f32],
    x: &[bf16],
    y: &mut [bf16],
    params: &DFlash2GemvFp8Params,
) -> Result<()> {
    let DFlash2GemvFp8Params { n, k, batch, add_residual } = *params;
    check_fp8_gemv_shape(n, k)?;
    check_v16_b8("batch", batch)?;
    check_len("w_fp8", n * k, w_fp8.len())?;
    check_len("row_scale", n, row_scale.len())?;
    check_len("x", batch * k, x.len())?;
    check_len("y", batch * n, y.len())?;
    for r in 0..n {
        let w_row = &w_fp8[r * k..(r + 1) * k];
        for b in 0..batch {
            let acc: f32 = w_row
                .iter()
                .zip(&x[b * k..(b + 1) * k])
                .map(|(&q, xv)| decode_fp8_e4m3(q) * xv.to_f32())
                .sum();
            let val = acc * row_scale[r];
            let o = b * n + r;
            y[o] = bf16::from_f32(if add_residual { y[o].to_f32() + val } else { val });
        }
    }
    Ok(())
}

/// CPU reference of `gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120` (Block = 256, 8 warps):
/// block `blk` warp `w` scores shortlist entries `idx = blk * 8 + w (+ num_partials * 8)...`
/// for every token, and `partial_vals/ids[b, blk, 0..top_k]` hold that block's descending Top-K
/// with the GLOBAL vocab id `shortlist_ids[idx]` (empty slots: `-inf` / `-1`).
pub fn shortlist_lmhead_topk_b8_ref(
    lm_head: &Nvfp4Matrix,
    x_f32: &[f32],
    batch_size: usize,
    shortlist_ids: &[i32],
    top_k: usize,
    num_partials: usize,
) -> Result<(Vec<f32>, Vec<i32>)> {
    const WARPS: usize = 8;
    check_v16_b8("batch_size", batch_size)?;
    if shortlist_ids.is_empty() || top_k == 0 || num_partials == 0 {
        return Err(KernelError::InvalidArgument(
            "shortlist_ids (non-empty), top_k (>0), and num_partials (>0) required".into(),
        ));
    }
    let k_dim = lm_head.cols;
    check_len("x_f32", batch_size * k_dim, x_f32.len())?;
    if let Some(&bad) = shortlist_ids.iter().find(|&&id| id < 0 || id as usize >= lm_head.rows) {
        return Err(KernelError::OutOfBounds {
            name: "shortlist_ids",
            index: bad.max(0) as usize,
            limit: lm_head.rows,
        });
    }

    let eff_k = top_k.min(32);
    let mut partial_vals = vec![f32::NEG_INFINITY; batch_size * num_partials * top_k];
    let mut partial_ids = vec![-1i32; batch_size * num_partials * top_k];
    let mut logits = vec![0.0f32; lm_head.rows];
    for b in 0..batch_size {
        let x_fp16: Vec<f32> = x_f32[b * k_dim..(b + 1) * k_dim]
            .iter()
            .map(|&v| f16::from_f32(v).to_f32())
            .collect();
        nvfp4_gemv(&x_fp16, &lm_head.as_view(), &mut logits)?;
        for blk in 0..num_partials {
            let mut cands: Vec<(f32, i32)> = (0..WARPS)
                .flat_map(|w| (blk * WARPS + w..shortlist_ids.len()).step_by(num_partials * WARPS))
                .map(|idx| (logits[shortlist_ids[idx] as usize], shortlist_ids[idx]))
                .collect();
            cands.sort_by(descending_topk_cmp);
            let out_base = (b * num_partials + blk) * top_k;
            for (r, &(val, id)) in cands.iter().take(eff_k).enumerate() {
                partial_vals[out_base + r] = val;
                partial_ids[out_base + r] = id;
            }
        }
    }
    Ok((partial_vals, partial_ids))
}

/// CPU reference of `moe_reduce_8slots_shared_bf16_v16_sm120`: FP32 fixed-order sum of the 8
/// BF16 slots, `out[b, col] = fma(sigmoid(shared_gate[b]) or 1, shared_out[b, col], sum)`.
pub fn moe_bf16slot_reduce_ref(
    slot_out_bf: &[bf16],
    shared_out: &[f32],
    shared_gate: Option<&[f32]>,
    batch_size: usize,
    out: &mut [f32],
) -> Result<()> {
    check_len("slot_out_bf", batch_size * 8 * HIDDEN_SIZE, slot_out_bf.len())?;
    let slot_f32: Vec<f32> = slot_out_bf.iter().map(|v| v.to_f32()).collect();
    moe_reduce_8slots_shared_f32_v13_ref(&slot_f32, shared_out, shared_gate, batch_size, out)
}

// ============================================================================
// V17 (Wave 7A): Tensor Core `mma.sync.aligned.m16n8k16` GEMVs for B = 1..=8 tokens.
// One block = 16 output rows (MMA `M`) x up to 8 tokens (MMA `N`); 4 warps split `K` into
// 64-wide chunks `c = warp, warp + 4, ...`; each chunk is 4 MMAs of `K = 16`. For NVFP4 every MMA
// is exactly one block-16 scale group, so each FP32 MMA result is scaled per row in FP32:
// `acc_w = fma(dot16(group), scale, acc_w)`, and the 4 warp partials are summed in warp order.
// The 16 FP4 x FP16 (or FP8 x BF16) products of one MMA are exact in FP32; their FP32 sum is
// modelled here in ascending `k` order.
// ============================================================================

/// Rows per block (`M` of `m16n8k16`) in the V17 Tensor Core GEMVs.
pub const V17_TC_ROWS: usize = 16;
/// `K` elements per warp chunk (4 MMAs of `K = 16`) in the V17 Tensor Core GEMVs.
pub const V17_TC_K_CHUNK: usize = 64;
/// Warps per block splitting `K` in the V17 Tensor Core GEMVs.
pub const V17_TC_WARPS: usize = 4;
/// FP16 staging bound for the shared expert `sh_mid` in `fused_top8_and_shared_down_v17_sm120`.
pub const V17_SH_MID_FP16_BOUND: f32 = 16384.0;

fn check_v17_tc_shape(name: &'static str, n: usize, k: usize, batch: usize) -> Result<()> {
    check_v16_b8("batch", batch)?;
    if n == 0 || !n.is_multiple_of(V17_TC_ROWS) || k == 0 || !k.is_multiple_of(V17_TC_K_CHUNK) {
        return Err(KernelError::InvalidArgument(format!(
            "{name}: N ({n}) must be a non-zero multiple of {V17_TC_ROWS} and K ({k}) a non-zero multiple of {V17_TC_K_CHUNK}"
        )));
    }
    Ok(())
}

/// One row of the V17 NVFP4 Tensor Core GEMV against FP16-rounded activations `x_h` (`len K`),
/// before the tensor scale: per-warp FP32 group accumulation, then `((w0 + w1) + w2) + w3`.
fn nvfp4_tc_row_v17(w_row: &[u8], s_row: &[u8], x_h: &[f32]) -> f32 {
    let mut warp_acc = [0.0f32; V17_TC_WARPS];
    for (g, (w_grp, &sc_raw)) in w_row.chunks_exact(NVFP4_GROUP_SIZE / 2).zip(s_row).enumerate() {
        let x_blk = &x_h[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
        let mut dot = 0.0f32;
        for (p, &b) in w_grp.iter().enumerate() {
            dot += decode_nvfp4_e2m1(b & 0x0F) * x_blk[2 * p];
            dot += decode_nvfp4_e2m1(b >> 4) * x_blk[2 * p + 1];
        }
        let warp = (g / (V17_TC_K_CHUNK / NVFP4_GROUP_SIZE)) % V17_TC_WARPS;
        warp_acc[warp] = dot.mul_add(decode_fp8_e4m3(sc_raw), warp_acc[warp]);
    }
    ((warp_acc[0] + warp_acc[1]) + warp_acc[2]) + warp_acc[3]
}

/// CPU reference of `gemv_nvfp4_tc_b8_v17_sm120` (also the projection core of
/// `fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120` and `fused_qkv_proj_3way_tc_b8_v17_sm120`):
/// `Y[b, n] = tensor_scale * sum_g scale[n, g] * dot16(W[n, g], fp16(X[b, g]))` with the
/// m16n8k16 per-warp FP32 accumulation order. Requires `N % 16 == 0`, `K % 64 == 0`, `1 <= B <= 8`.
pub fn gemv_nvfp4_tc_b8_v17_ref(
    w: &Nvfp4WeightView<'_>,
    x_f32: &[f32],
    batch_size: usize,
    y_out: &mut [f32],
) -> Result<()> {
    w.validate("gemv_nvfp4_tc_b8_v17")?;
    check_v17_tc_shape("gemv_nvfp4_tc_b8_v17", w.rows, w.cols, batch_size)?;
    check_len("x_f32", batch_size * w.cols, x_f32.len())?;
    check_len("y_out", batch_size * w.rows, y_out.len())?;
    let k = w.cols;
    let x_h: Vec<f32> = x_f32.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    let bytes_per_row = k / 2;
    let groups = k / NVFP4_GROUP_SIZE;
    for row in 0..w.rows {
        let w_row = &w.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
        let s_row = &w.block_scales[row * groups..(row + 1) * groups];
        for b in 0..batch_size {
            y_out[b * w.rows + row] = nvfp4_tc_row_v17(w_row, s_row, &x_h[b * k..(b + 1) * k]) * w.tensor_scale;
        }
    }
    Ok(())
}

/// CPU reference of `fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120`: `qkv` and `z` through the V17
/// Tensor Core projection, `a` / `b` as the exact F32 BF16 dot products, then the same 4-tap
/// causal `conv1d + SiLU`, `conv_state` roll and `t < B - 1` checkpoints as
/// `fused_gdn_in_proj_4way_conv_ref`.
pub fn fused_gdn_in_proj_4way_conv_tc_b8_v17_ref(
    weights: &GdnInProj4WayWeights<'_>,
    x_f32: &[f32],
    batch_size: usize,
    io: &mut GdnInProj4WayConvIo<'_>,
) -> Result<()> {
    let n_qkv = weights.qkv.rows;
    check_gdn_conv_io(io, n_qkv, batch_size)?;
    check_v17_tc_shape("gdn_in_proj_qkv_v17", n_qkv, weights.qkv.cols, batch_size)?;
    check_v17_tc_shape("gdn_in_proj_z_v17", weights.z.rows, weights.z.cols, batch_size)?;
    let mut proj_out = GdnInProj4WayOut {
        y_qkv: io.y_qkv,
        y_z: io.y_z,
        y_a: io.y_a,
        y_b: io.y_b,
    };
    fused_gdn_in_proj_4way_ref(weights, x_f32, batch_size, &mut proj_out)?;
    gemv_nvfp4_tc_b8_v17_ref(&weights.qkv, x_f32, batch_size, io.y_qkv)?;
    gemv_nvfp4_tc_b8_v17_ref(&weights.z, x_f32, batch_size, io.y_z)?;
    apply_gdn_conv1d_silu(io, n_qkv, batch_size);
    Ok(())
}

/// CPU reference of `fused_qkv_proj_3way_tc_b8_v17_sm120`: three V17 Tensor Core projections.
pub fn fused_qkv_proj_3way_tc_b8_v17_ref(
    weights: &QkvProj3WayWeights<'_>,
    x_f32: &[f32],
    batch_size: usize,
    out: &mut QkvProj3WayOut<'_>,
) -> Result<()> {
    let k = weights.q.cols;
    if weights.k.cols != k || weights.v.cols != k {
        return Err(KernelError::InvalidArgument(format!(
            "q/k/v cols mismatch: q={k}, k={}, v={}",
            weights.k.cols, weights.v.cols
        )));
    }
    gemv_nvfp4_tc_b8_v17_ref(&weights.q, x_f32, batch_size, out.y_q)?;
    gemv_nvfp4_tc_b8_v17_ref(&weights.k, x_f32, batch_size, out.y_k)?;
    gemv_nvfp4_tc_b8_v17_ref(&weights.v, x_f32, batch_size, out.y_v)?;
    Ok(())
}

/// CPU reference of `hc_down_nvfp4_k8192_b8_v17_sm120` (2 rows per block, X read once for both):
/// every row keeps the exact per-thread FP16 chain and block reduction of
/// `gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120`, so it is bit-identical to the V14 reference.
/// Requires an even `N`.
pub fn hc_down_nvfp4_k8192_b8_v17_ref(
    w: &Nvfp4WeightView<'_>,
    x_f32: &[f32],
    batch_size: usize,
    y_out: &mut [f32],
) -> Result<()> {
    if !w.rows.is_multiple_of(2) {
        return Err(KernelError::InvalidArgument(format!(
            "hc_down_nvfp4_k8192_b8_v17 requires an even N (2 rows per block), got {}",
            w.rows
        )));
    }
    gemv_nvfp4_fp16x_small_n_k8192_b8_v14_ref(w, x_f32, batch_size, y_out)
}

/// CPU reference of `dflash2_gemv_fp8_tc_b8_v17_sm120` (`mma.sync m16n8k16 .bf16`, FP32
/// accumulation across all `K`): warp `w` sums `e4m3(W[r, i]) * X[b, i]` over its 64-wide chunks
/// `c = w, w + 4, ...`, the 4 partials are added in warp order, scaled by `row_scale[r]` and
/// stored as BF16 (`Y[b, r] = bf16(Y[b, r] + val)` when `add_residual`).
/// Requires `N % 16 == 0`, `K % 64 == 0`, `1 <= B <= 8`.
pub fn dflash2_gemv_fp8_tc_b8_v17_ref(
    w_fp8: &[u8],
    row_scale: &[f32],
    x: &[bf16],
    y: &mut [bf16],
    params: &DFlash2GemvFp8Params,
) -> Result<()> {
    let DFlash2GemvFp8Params { n, k, batch, add_residual } = *params;
    check_v17_tc_shape("dflash2_gemv_fp8_tc_b8_v17", n, k, batch)?;
    check_len("w_fp8", n * k, w_fp8.len())?;
    check_len("row_scale", n, row_scale.len())?;
    check_len("x", batch * k, x.len())?;
    check_len("y", batch * n, y.len())?;
    for r in 0..n {
        let w_row = &w_fp8[r * k..(r + 1) * k];
        for b in 0..batch {
            let x_row = &x[b * k..(b + 1) * k];
            let mut warp_acc = [0.0f32; V17_TC_WARPS];
            for (c, (w_chunk, x_chunk)) in w_row
                .chunks_exact(V17_TC_K_CHUNK)
                .zip(x_row.chunks_exact(V17_TC_K_CHUNK))
                .enumerate()
            {
                let acc = &mut warp_acc[c % V17_TC_WARPS];
                for (&q, xv) in w_chunk.iter().zip(x_chunk) {
                    *acc += decode_fp8_e4m3(q) * xv.to_f32();
                }
            }
            let val = (((warp_acc[0] + warp_acc[1]) + warp_acc[2]) + warp_acc[3]) * row_scale[r];
            let o = b * n + r;
            y[o] = bf16::from_f32(if add_residual { y[o].to_f32() + val } else { val });
        }
    }
    Ok(())
}

/// CPU reference of `fused_top8_and_shared_down_v17_sm120` for `B = 1..=8`:
///   - router: softmax + 8-step lowest-index-tie argmax + renormalisation
///     (`moe_router_top8_256_fast_ref`);
///   - shared expert down (`[2048, 512]` NVFP4) through the V17 Tensor Core projection on
///     `fp16(sh_mid * inv_mid_sc)` with `mid_sc = max|sh_mid| / 16384` when `max|sh_mid| > 16384`
///     (else 1), times `sigmoid(gate_w . x_in) * down_ts * mid_sc`.
pub fn fused_top8_and_shared_down_v17_ref(
    router_logits: &[f32],
    down_proj: &Nvfp4WeightView<'_>,
    gate_w: &[bf16],
    x_in: &[f32],
    sh_mid: &[f32],
    batch_size: usize,
    out: &mut Top8SharedDownOut<'_>,
) -> Result<()> {
    check_v16_b8("batch_size", batch_size)?;
    check_len("gate_w", HIDDEN_SIZE, gate_w.len())?;
    check_len("x_in", batch_size * HIDDEN_SIZE, x_in.len())?;
    let gate_scalar: Vec<f32> = x_in
        .chunks_exact(HIDDEN_SIZE)
        .map(|x_tok| {
            let gate_dot = gate_w.iter().zip(x_tok).fold(0.0f32, |acc, (w, &x)| w.to_f32().mul_add(x, acc));
            1.0f32 / (1.0f32 + (-gate_dot).exp())
        })
        .collect();
    top8_and_shared_down_tc_core(router_logits, down_proj, &gate_scalar, sh_mid, batch_size, out)
}

/// Router top-8 plus the V17 Tensor Core shared-expert down projection, gated per token by
/// `gate_scalar[tok]` (shared by `fused_top8_and_shared_down_v17_ref` and `_v18_ref`).
fn top8_and_shared_down_tc_core(
    router_logits: &[f32],
    down_proj: &Nvfp4WeightView<'_>,
    gate_scalar: &[f32],
    sh_mid: &[f32],
    batch_size: usize,
    out: &mut Top8SharedDownOut<'_>,
) -> Result<()> {
    const TOP_K: usize = 8;
    const MID_DIM: usize = 512;
    down_proj.validate("shared_down_proj_v17")?;
    if down_proj.rows != HIDDEN_SIZE || down_proj.cols != MID_DIM {
        return Err(KernelError::InvalidArgument(format!(
            "shared_down_proj must be [{HIDDEN_SIZE}, {MID_DIM}], got [{}, {}]",
            down_proj.rows, down_proj.cols
        )));
    }
    check_v16_b8("batch_size", batch_size)?;
    check_len("topk_ids", batch_size * TOP_K, out.topk_ids.len())?;
    check_len("topk_weights", batch_size * TOP_K, out.topk_weights.len())?;
    check_len("gate_scalar", batch_size, gate_scalar.len())?;
    check_len("sh_mid", batch_size * MID_DIM, sh_mid.len())?;
    check_len("shared_out", batch_size * HIDDEN_SIZE, out.shared_out.len())?;

    let (ids, weights) = moe_router_top8_256_fast_ref(router_logits, batch_size)?;
    out.topk_ids.copy_from_slice(&ids);
    out.topk_weights.copy_from_slice(&weights);

    let bytes_per_row = MID_DIM / 2;
    let groups = MID_DIM / NVFP4_GROUP_SIZE;
    for tok in 0..batch_size {
        let mid = &sh_mid[tok * MID_DIM..(tok + 1) * MID_DIM];
        let max_m = mid.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let (mid_sc, inv_mid_sc) = if max_m > V17_SH_MID_FP16_BOUND {
            (max_m * (1.0 / V17_SH_MID_FP16_BOUND), V17_SH_MID_FP16_BOUND / max_m)
        } else {
            (1.0, 1.0)
        };
        let x_h: Vec<f32> = mid.iter().map(|&v| f16::from_f32(v * inv_mid_sc).to_f32()).collect();
        let eff = gate_scalar[tok] * down_proj.tensor_scale * mid_sc;
        for row in 0..HIDDEN_SIZE {
            let w_row = &down_proj.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
            let s_row = &down_proj.block_scales[row * groups..(row + 1) * groups];
            out.shared_out[tok * HIDDEN_SIZE + row] = nvfp4_tc_row_v17(w_row, s_row, &x_h) * eff;
        }
    }
    Ok(())
}

// ============================================================================
// V18 (Wave 8A): Tensor Core `m16n8k16` split-K hc.down, hc.up mix, router + shared gate/up,
// top-8 + shared down on a precomputed gate scalar, DFlash2 BF16 GEMV and lm_head Top-K.
// Every NVFP4 projection reuses the V17 per-warp FP32 group accumulation
// (`nvfp4_tc_row_v17`), so the references below only model what changes around it.
// ============================================================================

/// K splits (`blockIdx.y`) of `hc_down_nvfp4_tc_splitk_v18_sm120`.
pub const V18_HC_DOWN_SPLITS: usize = 8;

/// CPU reference of `hc_down_nvfp4_tc_splitk_v18_sm120`: split `s` of `K / 8` columns runs the
/// V17 Tensor Core tile (4 warps over its local 64-wide chunks, warp partials summed in warp
/// order) into an FP32 partial; the last arriving split sums the 8 partials in split order
/// `((p0 + p1) + ...) + p7` and multiplies by the tensor scale once.
/// Requires `N % 16 == 0`, `K % 512 == 0`, `1 <= B <= 8`.
pub fn hc_down_nvfp4_tc_splitk_v18_ref(
    w: &Nvfp4WeightView<'_>,
    x_f32: &[f32],
    batch_size: usize,
    y_out: &mut [f32],
) -> Result<()> {
    w.validate("hc_down_nvfp4_tc_splitk_v18")?;
    check_v17_tc_shape("hc_down_nvfp4_tc_splitk_v18", w.rows, w.cols, batch_size)?;
    if !w.cols.is_multiple_of(V18_HC_DOWN_SPLITS * V17_TC_K_CHUNK) {
        return Err(KernelError::InvalidArgument(format!(
            "hc_down_nvfp4_tc_splitk_v18: K ({}) must be a multiple of {}",
            w.cols,
            V18_HC_DOWN_SPLITS * V17_TC_K_CHUNK
        )));
    }
    check_len("x_f32", batch_size * w.cols, x_f32.len())?;
    check_len("y_out", batch_size * w.rows, y_out.len())?;
    let k = w.cols;
    let k_split = k / V18_HC_DOWN_SPLITS;
    let x_h: Vec<f32> = x_f32.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    let bytes_per_row = k / 2;
    let groups = k / NVFP4_GROUP_SIZE;
    for row in 0..w.rows {
        let w_row = &w.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
        let s_row = &w.block_scales[row * groups..(row + 1) * groups];
        for b in 0..batch_size {
            let x_tok = &x_h[b * k..(b + 1) * k];
            let mut total = 0.0f32;
            for s in 0..V18_HC_DOWN_SPLITS {
                total += nvfp4_tc_row_v17(
                    &w_row[s * k_split / 2..(s + 1) * k_split / 2],
                    &s_row[s * k_split / NVFP4_GROUP_SIZE..(s + 1) * k_split / NVFP4_GROUP_SIZE],
                    &x_tok[s * k_split..(s + 1) * k_split],
                );
            }
            y_out[b * w.rows + row] = total * w.tensor_scale;
        }
    }
    Ok(())
}

/// CPU reference of `fused_hc_up_mix_tc_b8_v18_sm120` (same semantics as
/// `fused_hc_up_mix_nvfp4_v7_sm120`): `x_h = fp16(silu(0.25 * hc_low))`, stream `s` row
/// `s * 2048 + col` through the V17 Tensor Core tile, `gate_s = sigmoid(dot * tensor_scale)`,
/// `out = 0.25 * fma(gate_3, n_3, fma(gate_2, n_2, fma(gate_1, n_1, gate_0 * n_0)))` and the
/// optional FP16 copy of `out`.
pub fn fused_hc_up_mix_tc_b8_v18_ref(
    up_proj: &Nvfp4WeightView<'_>,
    hc_low: &[f32],
    hc_normed: &[f32],
    batch_size: usize,
    x_out: &mut [f32],
    x_out_fp16: Option<&mut [f16]>,
) -> Result<()> {
    const TOTAL_DIM: usize = HC_COUNT * HIDDEN_SIZE;
    const LOW_RANK: usize = 256;
    check_v16_b8("batch_size", batch_size)?;
    up_proj.validate("hc_up_proj_v18")?;
    if up_proj.rows != TOTAL_DIM || up_proj.cols != LOW_RANK {
        return Err(KernelError::InvalidArgument(format!(
            "hc_up_proj must be [{TOTAL_DIM}, {LOW_RANK}], got [{}, {}]",
            up_proj.rows, up_proj.cols
        )));
    }
    check_len("hc_low", batch_size * LOW_RANK, hc_low.len())?;
    check_len("hc_normed", batch_size * TOTAL_DIM, hc_normed.len())?;
    check_len("x_out", batch_size * HIDDEN_SIZE, x_out.len())?;
    let groups = LOW_RANK / NVFP4_GROUP_SIZE;
    let bytes_per_row = LOW_RANK / 2;
    for tok in 0..batch_size {
        let x_h: Vec<f32> = hc_low[tok * LOW_RANK..(tok + 1) * LOW_RANK]
            .iter()
            .map(|&v| {
                let x = v * 0.25f32;
                f16::from_f32(x / (1.0f32 + (-x).exp())).to_f32()
            })
            .collect();
        let normed_tok = &hc_normed[tok * TOTAL_DIM..(tok + 1) * TOTAL_DIM];
        for col in 0..HIDDEN_SIZE {
            let mut contrib = 0.0f32;
            for s in 0..HC_COUNT {
                let row = s * HIDDEN_SIZE + col;
                let w_row = &up_proj.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
                let s_row = &up_proj.block_scales[row * groups..(row + 1) * groups];
                let dot = nvfp4_tc_row_v17(w_row, s_row, &x_h);
                let gate = 1.0f32 / (1.0f32 + (-(dot * up_proj.tensor_scale)).exp());
                contrib = gate.mul_add(normed_tok[row], contrib);
            }
            x_out[tok * HIDDEN_SIZE + col] = contrib * 0.25f32;
        }
    }
    if let Some(fp16_buf) = x_out_fp16 {
        check_len("x_out_fp16", batch_size * HIDDEN_SIZE, fp16_buf.len())?;
        for (dst, &val) in fp16_buf.iter_mut().zip(x_out.iter()) {
            *dst = f16::from_f32(val);
        }
    }
    Ok(())
}

/// BF16 split of an FP32 activation for the V18 router MMA: `x = hi + lo + O(2^-16 |x|)` with
/// `hi = bf16(x)` and `lo = bf16(x - hi)`, so the BF16 Tensor Core keeps ~16 mantissa bits.
pub fn bf16_hi_lo_split_v18(x: f32) -> (bf16, bf16) {
    let hi = bf16::from_f32(x);
    (hi, bf16::from_f32(x - hi.to_f32()))
}

/// CPU reference of `fused_router_and_shared_gate_up_tc_b8_v18_sm120` for `1 <= B <= 8`:
///   - `router_logits[b, e]`: BF16 `W_router[e]` against `bf16_hi_lo_split_v18(x_f32[b])` on the
///     BF16 Tensor Core (FP32 accumulation, warp `w` owns chunks `c = w, w + 4, ...`, warp
///     partials summed in warp order);
///   - `sh_mid[b, n] = silu(g * sh_gate_ts) * (u * sh_up_ts)` with `g` / `u` the V17 Tensor Core
///     NVFP4 dots on `fp16(x_f32[b])`;
///   - `sh_gate_scalar[b] = sigmoid(sh_gate_w . x_f32[b])` in FP32.
///
/// Requires `N_sh % 16 == 0` and `K % 64 == 0`.
pub fn fused_router_and_shared_gate_up_tc_b8_v18_ref(
    weights: &RouterSharedGateUpWeights<'_>,
    sh_gate_w: &[bf16],
    x_f32: &[f32],
    batch_size: usize,
    out: &mut RouterSharedGateUpOut<'_>,
    sh_gate_scalar: &mut [f32],
) -> Result<()> {
    const NUM_EXPERTS: usize = 256;
    weights.sh_gate.validate("v18_sh_gate")?;
    weights.sh_up.validate("v18_sh_up")?;
    let k = weights.sh_gate.cols;
    let n_sh = weights.sh_gate.rows;
    check_v17_tc_shape("router_shared_gate_up_tc_v18", n_sh, k, batch_size)?;
    if weights.sh_up.rows != n_sh || weights.sh_up.cols != k {
        return Err(KernelError::InvalidArgument(format!(
            "sh_gate [{n_sh}, {k}] and sh_up [{}, {}] shape mismatch",
            weights.sh_up.rows, weights.sh_up.cols
        )));
    }
    check_len("router_w_bf16", NUM_EXPERTS * k, weights.router_w_bf16.len())?;
    check_len("sh_gate_w", k, sh_gate_w.len())?;
    check_len("x_f32", batch_size * k, x_f32.len())?;
    check_len("router_logits", batch_size * NUM_EXPERTS, out.router_logits.len())?;
    check_len("sh_mid", batch_size * n_sh, out.sh_mid.len())?;
    check_len("sh_gate_scalar", batch_size, sh_gate_scalar.len())?;

    for b in 0..batch_size {
        let x_tok = &x_f32[b * k..(b + 1) * k];
        let split: Vec<(f32, f32)> = x_tok
            .iter()
            .map(|&v| {
                let (hi, lo) = bf16_hi_lo_split_v18(v);
                (hi.to_f32(), lo.to_f32())
            })
            .collect();
        for e in 0..NUM_EXPERTS {
            let w_row = &weights.router_w_bf16[e * k..(e + 1) * k];
            let mut warp_acc = [0.0f32; V17_TC_WARPS];
            for (c, (w_chunk, x_chunk)) in w_row
                .chunks_exact(V17_TC_K_CHUNK)
                .zip(split.chunks_exact(V17_TC_K_CHUNK))
                .enumerate()
            {
                let acc = &mut warp_acc[c % V17_TC_WARPS];
                for (w, &(hi, lo)) in w_chunk.iter().zip(x_chunk) {
                    let wf = w.to_f32();
                    *acc += wf * hi + wf * lo;
                }
            }
            out.router_logits[b * NUM_EXPERTS + e] = ((warp_acc[0] + warp_acc[1]) + warp_acc[2]) + warp_acc[3];
        }
        let gate_dot = sh_gate_w.iter().zip(x_tok).fold(0.0f32, |acc, (w, &x)| w.to_f32().mul_add(x, acc));
        sh_gate_scalar[b] = 1.0f32 / (1.0f32 + (-gate_dot).exp());
    }

    let mut g = vec![0.0f32; batch_size * n_sh];
    let mut u = vec![0.0f32; batch_size * n_sh];
    gemv_nvfp4_tc_b8_v17_ref(&weights.sh_gate, x_f32, batch_size, &mut g)?;
    gemv_nvfp4_tc_b8_v17_ref(&weights.sh_up, x_f32, batch_size, &mut u)?;
    for ((dst, &gv), &uv) in out.sh_mid.iter_mut().zip(&g).zip(&u) {
        *dst = gv / (1.0f32 + (-gv).exp()) * uv;
    }
    Ok(())
}

/// CPU reference of `fused_top8_and_shared_down_v18_sm120`: identical to
/// `fused_top8_and_shared_down_v17_ref` except the shared-expert gate is the precomputed
/// `sh_gate_scalar[b]` (written by `fused_router_and_shared_gate_up_tc_b8_v18_sm120`), so
/// `shared_out[b] = sh_gate_scalar[b] * down_ts * mid_sc * tc_dot(fp16(sh_mid[b] * inv_mid_sc))`.
pub fn fused_top8_and_shared_down_v18_ref(
    router_logits: &[f32],
    down_proj: &Nvfp4WeightView<'_>,
    sh_gate_scalar: &[f32],
    sh_mid: &[f32],
    batch_size: usize,
    out: &mut Top8SharedDownOut<'_>,
) -> Result<()> {
    top8_and_shared_down_tc_core(router_logits, down_proj, sh_gate_scalar, sh_mid, batch_size, out)
}

/// CPU reference of `dflash2_gemv_bf16_tc_b8_v18_sm120` (same ABI and semantics as
/// `dflash2_gemv_bf16_b8_v15_sm120`) on the BF16 Tensor Core: warp `w` sums `W[r, i] * X[b, i]` in
/// FP32 over its 64-wide chunks `c = w, w + 4, ...`, the 4 partials are added in warp order and
/// stored as BF16 (`Y[b, r] = bf16(Y[b, r] + val)` when `add_residual`).
/// Requires `N % 16 == 0`, `K % 64 == 0`, `1 <= B <= 8`.
pub fn dflash2_gemv_bf16_tc_b8_v18_ref(w: &[bf16], x: &[bf16], y: &mut [bf16], params: &DFlash2GemvFp8Params) -> Result<()> {
    let DFlash2GemvFp8Params { n, k, batch, add_residual } = *params;
    check_v17_tc_shape("dflash2_gemv_bf16_tc_b8_v18", n, k, batch)?;
    check_len("w", n * k, w.len())?;
    check_len("x", batch * k, x.len())?;
    check_len("y", batch * n, y.len())?;
    for r in 0..n {
        let w_row = &w[r * k..(r + 1) * k];
        for b in 0..batch {
            let mut warp_acc = [0.0f32; V17_TC_WARPS];
            for (c, (w_chunk, x_chunk)) in w_row
                .chunks_exact(V17_TC_K_CHUNK)
                .zip(x[b * k..(b + 1) * k].chunks_exact(V17_TC_K_CHUNK))
                .enumerate()
            {
                let acc = &mut warp_acc[c % V17_TC_WARPS];
                for (wv, xv) in w_chunk.iter().zip(x_chunk) {
                    *acc += wv.to_f32() * xv.to_f32();
                }
            }
            let val = ((warp_acc[0] + warp_acc[1]) + warp_acc[2]) + warp_acc[3];
            let o = b * n + r;
            y[o] = bf16::from_f32(if add_residual { y[o].to_f32() + val } else { val });
        }
    }
    Ok(())
}

/// Shared Stage-1 Top-K of the V18 Tensor Core lm_head kernels: block `blk` owns the 16-entry
/// tiles `t = blk, blk + num_partials, ...` of `0..len`; entry `idx` scores row `row_of(idx)` with
/// the V17 Tensor Core dot times the tensor scale. `partial_vals/ids[b, blk, 0..top_k]` hold the
/// block's descending Top-`min(top_k, 32)` (ties: lowest id), empty slots `-inf` / `-1`.
fn lmhead_topk_tc_v18_core(
    lm_head: &Nvfp4Matrix,
    x_f32: &[f32],
    batch_size: usize,
    len: usize,
    row_of: impl Fn(usize) -> usize,
    top_k: usize,
    num_partials: usize,
) -> Result<(Vec<f32>, Vec<i32>)> {
    check_v17_tc_shape("lmhead_topk_tc_v18", V17_TC_ROWS, lm_head.cols, batch_size)?;
    if top_k == 0 || num_partials == 0 || len == 0 {
        return Err(KernelError::InvalidArgument(
            "lmhead_topk_tc_v18: top_k (>0), num_partials (>0) and a non-empty row set required".into(),
        ));
    }
    let k = lm_head.cols;
    check_len("x_f32", batch_size * k, x_f32.len())?;
    let x_h: Vec<f32> = x_f32.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    let bytes_per_row = k / 2;
    let groups = k / NVFP4_GROUP_SIZE;
    let eff_k = top_k.min(32);
    let mut partial_vals = vec![f32::NEG_INFINITY; batch_size * num_partials * top_k];
    let mut partial_ids = vec![-1i32; batch_size * num_partials * top_k];
    for blk in 0..num_partials {
        let entries: Vec<usize> = (blk * V17_TC_ROWS..len)
            .step_by(num_partials * V17_TC_ROWS)
            .flat_map(|t0| t0..(t0 + V17_TC_ROWS).min(len))
            .map(&row_of)
            .collect();
        for b in 0..batch_size {
            let x_tok = &x_h[b * k..(b + 1) * k];
            let mut cands: Vec<(f32, i32)> = entries
                .iter()
                .map(|&row| {
                    let w_row = &lm_head.packed_weights[row * bytes_per_row..(row + 1) * bytes_per_row];
                    let s_row = &lm_head.block_scales[row * groups..(row + 1) * groups];
                    (nvfp4_tc_row_v17(w_row, s_row, x_tok) * lm_head.tensor_scale, row as i32)
                })
                .collect();
            cands.sort_by(descending_topk_cmp);
            let out_base = (b * num_partials + blk) * top_k;
            for (r, &(val, id)) in cands.iter().take(eff_k).enumerate() {
                partial_vals[out_base + r] = val;
                partial_ids[out_base + r] = id;
            }
        }
    }
    Ok((partial_vals, partial_ids))
}

/// CPU reference of `gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120` (same ABI and partial layout as
/// `gemv_nvfp4_lmhead_topk_batched_sm120`): persistent block `blk` scores the 16-row tiles
/// `t = blk, blk + num_partials, ...` of the vocab. Requires `vocab % 16 == 0`, `K % 64 == 0`.
pub fn gemv_nvfp4_lmhead_topk_tc_b8_v18_ref(
    lm_head: &Nvfp4Matrix,
    x_f32: &[f32],
    batch_size: usize,
    top_k: usize,
    num_partials: usize,
) -> Result<(Vec<f32>, Vec<i32>)> {
    if !lm_head.rows.is_multiple_of(V17_TC_ROWS) {
        return Err(KernelError::InvalidArgument(format!(
            "gemv_nvfp4_lmhead_topk_tc_b8_v18: vocab ({}) must be a multiple of {V17_TC_ROWS}",
            lm_head.rows
        )));
    }
    lmhead_topk_tc_v18_core(lm_head, x_f32, batch_size, lm_head.rows, |row| row, top_k, num_partials)
}

/// CPU reference of `gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120` (same ABI and partial
/// layout as `gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120`): persistent block `blk` scores the
/// 16-entry shortlist tiles `t = blk, blk + num_partials, ...` (the last tile may be partial)
/// with the GLOBAL vocab id `shortlist_ids[idx]`.
pub fn gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_ref(
    lm_head: &Nvfp4Matrix,
    x_f32: &[f32],
    batch_size: usize,
    shortlist_ids: &[i32],
    top_k: usize,
    num_partials: usize,
) -> Result<(Vec<f32>, Vec<i32>)> {
    if let Some(&bad) = shortlist_ids.iter().find(|&&id| id < 0 || id as usize >= lm_head.rows) {
        return Err(KernelError::OutOfBounds {
            name: "shortlist_ids",
            index: bad.max(0) as usize,
            limit: lm_head.rows,
        });
    }
    lmhead_topk_tc_v18_core(
        lm_head,
        x_f32,
        batch_size,
        shortlist_ids.len(),
        |idx| shortlist_ids[idx] as usize,
        top_k,
        num_partials,
    )
}

// ============================================================================
// V19 (Wave 9A): router + expert groups + shared down in one launch, atomic MoE down onto the
// pre-seeded shared output, GDN a / b on the BF16 hi/lo Tensor Core, lm_head fast stochastic
// Top-K (parallel per-token warp merge), DFlash2 NVFP4 x BF16 Tensor Core linears and the fused
// DFlash2 grouped conv + RMSNorm.
// ============================================================================

/// CPU reference of `fused_top8_groups_and_shared_down_v19_sm120`: the
/// `fused_top8_and_shared_down_v18_ref` router and shared-expert down projection (written to
/// `out.shared_out`, the kernel's `block_out` seed), plus the `moe_build_expert_groups_v13_ref`
/// map of the selected ids, which block 0 builds from the same SMEM ids.
pub fn fused_top8_groups_and_shared_down_v19_ref(
    router_logits: &[f32],
    down_proj: &Nvfp4WeightView<'_>,
    sh_gate_scalar: &[f32],
    sh_mid: &[f32],
    batch_size: usize,
    out: &mut Top8SharedDownOut<'_>,
) -> Result<MoeExpertGroupsV13> {
    top8_and_shared_down_tc_core(router_logits, down_proj, sh_gate_scalar, sh_mid, batch_size, out)?;
    moe_build_expert_groups_v13_ref(out.topk_ids, batch_size)
}

/// CPU reference of `moe_nvfp4_down_atomic_v19_sm120`: every routed entry `ent = tok * 8 + slot`
/// adds its FP32 `dot * topk_weight * down_ts[e]` (the `moe_nvfp4_down_reduce_expert_major_v13_ref`
/// slot value, no BF16 rounding) onto `block_out[tok]`, which holds the gated shared-expert output
/// on entry. The GPU adds with `atomicAdd` in arbitrary order; this models group order.
pub fn moe_nvfp4_down_atomic_v19_ref(
    weights: &MoeNvfp4DirectWeights<'_>,
    groups: &MoeExpertGroupsV13,
    topk_weights: &[f32],
    mid_bf16: &[bf16],
    batch_size: usize,
    block_out: &mut [f32],
) -> Result<()> {
    check_v16_b8("batch_size", batch_size)?;
    check_len("block_out", batch_size * HIDDEN_SIZE, block_out.len())?;
    let mut slot_out = vec![0.0f32; batch_size * 8 * HIDDEN_SIZE];
    moe_nvfp4_down_reduce_expert_major_v13_ref(weights, groups, topk_weights, mid_bf16, batch_size, &mut slot_out)?;
    for &ent in &groups.group_entries[..batch_size * 8] {
        let ent = ent as usize;
        let tok = ent / 8;
        let dst = &mut block_out[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE];
        for (d, &s) in dst.iter_mut().zip(&slot_out[ent * HIDDEN_SIZE..(ent + 1) * HIDDEN_SIZE]) {
            *d += s;
        }
    }
    Ok(())
}

/// One BF16 row against the hi / lo BF16 split of an FP32 activation on the BF16 Tensor Core:
/// warp `w` accumulates `w * hi + w * lo` in FP32 over its 64-wide chunks `c = w, w + 4, ...`, the
/// 4 warp partials are summed in warp order (the V18 router tile).
fn bf16_hilo_tc_row_v19(w_row: &[bf16], x_split: &[(f32, f32)]) -> f32 {
    let mut warp_acc = [0.0f32; V17_TC_WARPS];
    for (c, (w_chunk, x_chunk)) in w_row
        .chunks_exact(V17_TC_K_CHUNK)
        .zip(x_split.chunks_exact(V17_TC_K_CHUNK))
        .enumerate()
    {
        let acc = &mut warp_acc[c % V17_TC_WARPS];
        for (w, &(hi, lo)) in w_chunk.iter().zip(x_chunk) {
            let wf = w.to_f32();
            *acc += wf * hi + wf * lo;
        }
    }
    ((warp_acc[0] + warp_acc[1]) + warp_acc[2]) + warp_acc[3]
}

/// CPU reference of `fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120`: identical to
/// `fused_gdn_in_proj_4way_conv_tc_b8_v17_ref` (qkv / z Tensor Core projections, conv1d + SiLU,
/// `conv_state` roll and checkpoints) except `y_a` / `y_b` come from 16-row BF16 Tensor Core
/// tiles against `bf16_hi_lo_split_v18(x_f32)` (~16 mantissa bits of `x`, error `< 2e-5` of the
/// output scale). Requires `K % 64 == 0`.
pub fn fused_gdn_in_proj_4way_conv_tc_b8_v19_ref(
    weights: &GdnInProj4WayWeights<'_>,
    x_f32: &[f32],
    batch_size: usize,
    io: &mut GdnInProj4WayConvIo<'_>,
) -> Result<()> {
    fused_gdn_in_proj_4way_conv_tc_b8_v17_ref(weights, x_f32, batch_size, io)?;
    let k = weights.qkv.cols;
    for b in 0..batch_size {
        let split: Vec<(f32, f32)> = x_f32[b * k..(b + 1) * k]
            .iter()
            .map(|&v| {
                let (hi, lo) = bf16_hi_lo_split_v18(v);
                (hi.to_f32(), lo.to_f32())
            })
            .collect();
        for r in 0..weights.n_a {
            io.y_a[b * weights.n_a + r] = bf16_hilo_tc_row_v19(&weights.a_bf16[r * k..(r + 1) * k], &split);
        }
        for r in 0..weights.n_b {
            io.y_b[b * weights.n_b + r] = bf16_hilo_tc_row_v19(&weights.b_bf16[r * k..(r + 1) * k], &split);
        }
    }
    Ok(())
}

/// Warps per block of `gemv_nvfp4_lmhead_topk_fast_v19_sm120` (Block = 256 threads).
pub const V19_LMHEAD_WARPS: usize = 8;

/// CPU reference of `gemv_nvfp4_lmhead_topk_fast_v19_sm120` (same ABI and partial layout as
/// `gemv_nvfp4_lmhead_topk_batched_sm120`, Block = 256): warp `w` of block `blk` scores rows
/// `blk * 8 + w + j * 8 * num_partials` (FP16 activations, `nvfp4_gemv` logits) and keeps its
/// register Top-`eff_k`; warp `b` then sorts token `b`'s 8 lists and merges them with the 8-lane
/// sorted-cursor merge. `partial_vals/ids[b, blk, 0..top_k]` are descending (ties: lowest id)
/// with empty slots `-inf` / `-1`.
pub fn gemv_nvfp4_lmhead_topk_fast_v19_ref(
    lm_head: &Nvfp4Matrix,
    x_f32: &[f32],
    batch_size: usize,
    top_k: usize,
    num_partials: usize,
) -> Result<(Vec<f32>, Vec<i32>)> {
    if batch_size == 0 || batch_size > 8 || top_k == 0 || num_partials == 0 {
        return Err(KernelError::InvalidArgument(
            "gemv_nvfp4_lmhead_topk_fast_v19: batch_size (1..=8), top_k (>0) and num_partials (>0) required".into(),
        ));
    }
    let k_dim = lm_head.cols;
    let vocab = lm_head.rows;
    check_len("x_f32", batch_size * k_dim, x_f32.len())?;
    let eff_k = top_k.min(32);
    let empty = (f32::NEG_INFINITY, i32::MAX);
    let mut partial_vals = vec![f32::NEG_INFINITY; batch_size * num_partials * top_k];
    let mut partial_ids = vec![-1i32; batch_size * num_partials * top_k];
    let mut logits = vec![0.0f32; vocab];
    for b in 0..batch_size {
        let x_fp16: Vec<f32> = x_f32[b * k_dim..(b + 1) * k_dim]
            .iter()
            .map(|&v| f16::from_f32(v).to_f32())
            .collect();
        nvfp4_gemv(&x_fp16, &lm_head.as_view(), &mut logits)?;
        for blk in 0..num_partials {
            let lists: Vec<Vec<(f32, i32)>> = (0..V19_LMHEAD_WARPS)
                .map(|w| {
                    let mut list: Vec<(f32, i32)> = (blk * V19_LMHEAD_WARPS + w..vocab)
                        .step_by(num_partials * V19_LMHEAD_WARPS)
                        .map(|row| (logits[row], row as i32))
                        .collect();
                    list.sort_by(descending_topk_cmp);
                    list.resize(eff_k, empty);
                    list.truncate(eff_k);
                    list
                })
                .collect();
            let mut cursor = [0usize; V19_LMHEAD_WARPS];
            let out_base = (b * num_partials + blk) * top_k;
            for r in 0..eff_k {
                let mut best = (empty, 0usize);
                for (w, list) in lists.iter().enumerate() {
                    let head = list.get(cursor[w]).copied().unwrap_or(empty);
                    if head.0 > best.0.0 || (head.0 == best.0.0 && head.1 < best.0.1) {
                        best = (head, w);
                    }
                }
                cursor[best.1] += 1;
                partial_vals[out_base + r] = best.0.0;
                partial_ids[out_base + r] = if best.0.1 == i32::MAX { -1 } else { best.0.1 };
            }
        }
    }
    Ok((partial_vals, partial_ids))
}

/// CPU reference of `dflash2_gemv_nvfp4_tc_b8_v19_sm120` (NVFP4 weights x BF16 activations on
/// `m16n8k16 .bf16`): the V17 per-warp FP32 group accumulation (`nvfp4_tc_row_v17`) on the BF16
/// values of `x`, times the tensor scale, stored as BF16 (`Y = bf16(Y + val)` in FP32 when
/// `add_residual`). Requires `N % 16 == 0`, `K % 64 == 0`, `1 <= B <= 8`.
pub fn dflash2_gemv_nvfp4_tc_b8_v19_ref(
    w: &Nvfp4WeightView<'_>,
    x: &[bf16],
    y: &mut [bf16],
    batch: usize,
    add_residual: bool,
) -> Result<()> {
    w.validate("dflash2_gemv_nvfp4_tc_b8_v19")?;
    check_v17_tc_shape("dflash2_gemv_nvfp4_tc_b8_v19", w.rows, w.cols, batch)?;
    let (n, k) = (w.rows, w.cols);
    check_len("x", batch * k, x.len())?;
    check_len("y", batch * n, y.len())?;
    let x_f: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
    let (bytes_per_row, groups) = (k / 2, k / NVFP4_GROUP_SIZE);
    for r in 0..n {
        let w_row = &w.packed_weights[r * bytes_per_row..(r + 1) * bytes_per_row];
        let s_row = &w.block_scales[r * groups..(r + 1) * groups];
        for b in 0..batch {
            let val = nvfp4_tc_row_v17(w_row, s_row, &x_f[b * k..(b + 1) * k]) * w.tensor_scale;
            let o = b * n + r;
            y[o] = bf16::from_f32(if add_residual { y[o].to_f32() + val } else { val });
        }
    }
    Ok(())
}

/// CPU reference of `dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_sm120`:
/// `Y_mid[b, r] = bf16(silu(g) * u)` with `g = gate_ts * dot(W_gate[r], x[b])` and
/// `u = up_ts * dot(W_up[r], x[b])` from the V17 per-warp FP32 group accumulation on BF16 `x`.
/// Requires `Inter % 16 == 0`, `K % 64 == 0`, `1 <= B <= 8`.
pub fn dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_ref(
    gate: &Nvfp4WeightView<'_>,
    up: &Nvfp4WeightView<'_>,
    x: &[bf16],
    batch: usize,
    y_mid: &mut [bf16],
) -> Result<()> {
    gate.validate("dflash2_gate_v19")?;
    up.validate("dflash2_up_v19")?;
    let (inter, k) = (gate.rows, gate.cols);
    check_v17_tc_shape("dflash2_gate_up_swiglu_nvfp4_tc_b8_v19", inter, k, batch)?;
    if up.rows != inter || up.cols != k {
        return Err(KernelError::InvalidArgument(format!(
            "gate [{inter}, {k}] and up [{}, {}] shape mismatch",
            up.rows, up.cols
        )));
    }
    check_len("x", batch * k, x.len())?;
    check_len("y_mid", batch * inter, y_mid.len())?;
    let x_f: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
    let (bytes_per_row, groups) = (k / 2, k / NVFP4_GROUP_SIZE);
    for r in 0..inter {
        let (bytes, scales) = (r * bytes_per_row..(r + 1) * bytes_per_row, r * groups..(r + 1) * groups);
        let (gw, gs) = (&gate.packed_weights[bytes.clone()], &gate.block_scales[scales.clone()]);
        let (uw, us) = (&up.packed_weights[bytes], &up.block_scales[scales]);
        for b in 0..batch {
            let x_tok = &x_f[b * k..(b + 1) * k];
            let g = nvfp4_tc_row_v17(gw, gs, x_tok) * gate.tensor_scale;
            let u = nvfp4_tc_row_v17(uw, us, x_tok) * up.tensor_scale;
            y_mid[b * inter + r] = bf16::from_f32(g / (1.0f32 + (-g).exp()) * u);
        }
    }
    Ok(())
}

/// CPU reference of `dflash2_rmsnorm_bf16_v15_sm120` (Qwen3 RMSNorm, `weight[h]` directly,
/// `H <= 2048`): `r = x + residual` in FP32, `residual_out = bf16(r)`, the sum of squares in the
/// kernel's order (thread `t` chains `h = t + 256 i` with `fma`, xor-butterfly warp sums, warps
/// added in order), `out = bf16(r * (1 / sqrt(ss / H + eps)) * weight)`. The GPU uses `rsqrtf`.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_rmsnorm_bf16_v15_ref(
    x: &[bf16],
    residual: Option<&[bf16]>,
    weight: &[bf16],
    batch: usize,
    h: usize,
    eps: f32,
    out: &mut [bf16],
    mut residual_out: Option<&mut [bf16]>,
) -> Result<()> {
    if batch == 0 || h == 0 || h > HIDDEN_SIZE {
        return Err(KernelError::InvalidArgument(format!(
            "dflash2_rmsnorm_bf16_v15: batch {batch} must be > 0 and H {h} in 1..={HIDDEN_SIZE}"
        )));
    }
    check_len("x", batch * h, x.len())?;
    check_len("weight", h, weight.len())?;
    check_len("out", batch * h, out.len())?;
    if let Some(res) = residual {
        check_len("residual", batch * h, res.len())?;
    }
    if let Some(res_out) = residual_out.as_deref() {
        check_len("residual_out", batch * h, res_out.len())?;
    }
    for b in 0..batch {
        let r: Vec<f32> = (0..h)
            .map(|i| x[b * h + i].to_f32() + residual.map_or(0.0, |res| res[b * h + i].to_f32()))
            .collect();
        let mut lanes = [[0.0f32; 32]; 8];
        for (tid, lane_ss) in lanes.iter_mut().flatten().enumerate() {
            *lane_ss = (0..8).map(|i| tid + i * 256).filter(|&i| i < h).fold(0.0f32, |ss, i| r[i].mul_add(r[i], ss));
        }
        let total = lanes.iter().fold(0.0f32, |acc, warp| {
            let mut v = *warp;
            for off in [16usize, 8, 4, 2, 1] {
                let prev = v;
                for (l, dst) in v.iter_mut().enumerate() {
                    *dst = prev[l] + prev[l ^ off];
                }
            }
            acc + v[0]
        });
        let inv = 1.0f32 / (total / h as f32 + eps).sqrt();
        for i in 0..h {
            out[b * h + i] = bf16::from_f32(r[i] * inv * weight[i].to_f32());
        }
        if let Some(res_out) = residual_out.as_deref_mut() {
            for i in 0..h {
                res_out[b * h + i] = bf16::from_f32(r[i]);
            }
        }
    }
    Ok(())
}

/// CPU reference of `dflash2_grouped_conv_rmsnorm_v19_sm120`: `dflash2_grouped_conv_ref` with
/// `side = 1` (v15 `[B, 2, 2, 128]` coeffs, `[2, 2, 2048]` base kernel, tap 1 masked at block
/// starts), rounded to BF16, then `dflash2_rmsnorm_bf16_v15_ref` with the optional residual,
/// exactly the two-launch sequence the kernel fuses.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_grouped_conv_rmsnorm_v19_ref(
    x: &[bf16],
    coeffs: &[bf16],
    base_kernel: &[bf16],
    residual: Option<&[bf16]>,
    norm_w: &[bf16],
    batch: usize,
    block_size: usize,
    eps: f32,
    out: &mut [bf16],
    residual_out: Option<&mut [bf16]>,
) -> Result<()> {
    let mut conv = vec![0.0f32; batch * HIDDEN_SIZE];
    dflash2_grouped_conv_ref(x, coeffs, base_kernel, batch, 1, block_size, &mut conv)?;
    let conv_bf: Vec<bf16> = conv.iter().map(|&v| bf16::from_f32(v)).collect();
    dflash2_rmsnorm_bf16_v15_ref(&conv_bf, residual, norm_w, batch, HIDDEN_SIZE, eps, out, residual_out)
}

// ============================================================================
// V20 (Wave 10A): parallel per-token router blocks with an arrival-counter expert-group build,
// and the GQA 8:1 m16n8k16 Tensor Core FlashDecoding full attention.
// ============================================================================

/// Arrival-counter model of `fused_top8_groups_and_shared_down_v20_sm120`: router block
/// `arrival_order[i]` is the `i`-th to `atomicAdd(router_done, 1)`. The block that reads
/// `B - 1` is the last one, so it alone builds the expert-group map, and it stores 0 so the
/// next layer (or CUDA Graph replay) starts from a zeroed counter. Returns that block's index.
/// A non-zero counter on entry means a previous launch missed its reset: the build would be
/// skipped or fire before every token's ids are visible, so it is rejected.
pub fn router_arrival_v20_ref(router_done: &mut u32, batch_size: usize, arrival_order: &[usize]) -> Result<usize> {
    check_v16_b8("batch_size", batch_size)?;
    check_len("arrival_order", batch_size, arrival_order.len())?;
    let mut seen = [false; 8];
    for &blk in arrival_order {
        if blk >= batch_size || seen[blk] {
            return Err(KernelError::InvalidArgument(format!(
                "arrival_order must be a permutation of 0..{batch_size}, got {arrival_order:?}"
            )));
        }
        seen[blk] = true;
    }
    if *router_done != 0 {
        return Err(KernelError::InvalidArgument(format!(
            "router_done must be 0 on entry (stale counter {})",
            *router_done
        )));
    }
    let last = batch_size as u32 - 1;
    let mut builder = None;
    for &blk in arrival_order {
        let arrived = *router_done;
        *router_done += 1;
        if arrived == last {
            *router_done = 0;
            builder = Some(blk);
        }
    }
    builder.ok_or_else(|| KernelError::InvalidArgument("no router block built the expert groups".to_string()))
}

/// CPU reference of `fused_top8_groups_and_shared_down_v20_sm120`: semantics identical to
/// `fused_top8_groups_and_shared_down_v19_ref` (per-token router blocks run the same softmax /
/// 8-step argmax / renormalisation, the shared down tiles are unchanged), with the group map
/// built by the last arriving router block of `router_arrival_v20_ref`, which resets
/// `router_done` to 0.
pub fn fused_top8_groups_and_shared_down_v20_ref(
    router_logits: &[f32],
    down_proj: &Nvfp4WeightView<'_>,
    sh_gate_scalar: &[f32],
    sh_mid: &[f32],
    batch_size: usize,
    router_done: &mut u32,
    out: &mut Top8SharedDownOut<'_>,
) -> Result<MoeExpertGroupsV13> {
    let order: Vec<usize> = (0..batch_size.min(8)).collect();
    router_arrival_v20_ref(router_done, batch_size, &order)?;
    fused_top8_groups_and_shared_down_v19_ref(router_logits, down_proj, sh_gate_scalar, sh_mid, batch_size, out)
}

/// PTX semantics of `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` with `C = 0`, from the
/// per-lane fragments (lane `l`, `g = l >> 2`, `t = l & 3`, low half = lower index):
/// `a0 = A[g][2t..]`, `a1 = A[g+8][2t..]`, `a2 = A[g][2t+8..]`, `a3 = A[g+8][2t+8..]`,
/// `b0 = B[2t..][g]`, `b1 = B[2t+8..][g]`; returns `d0, d1 = D[g][2t, 2t+1]`,
/// `d2, d3 = D[g+8][2t, 2t+1]` with `D = A . B` summed in FP32.
pub fn mma_m16n8k16_f16_emulate_v20(a: &[[u32; 4]; 32], b: &[[u32; 2]; 32]) -> [[f32; 4]; 32] {
    let lo = |x: u32| f16::from_bits(x as u16).to_f32();
    let hi = |x: u32| f16::from_bits((x >> 16) as u16).to_f32();
    let mut am = [[0.0f32; 16]; 16];
    let mut bm = [[0.0f32; 8]; 16];
    for l in 0..32 {
        let (g, t) = (l >> 2, l & 3);
        for (r, &reg) in a[l].iter().enumerate() {
            let row = g + 8 * (r & 1);
            let col = 2 * t + 8 * (r >> 1);
            am[row][col] = lo(reg);
            am[row][col + 1] = hi(reg);
        }
        for (r, &reg) in b[l].iter().enumerate() {
            let k = 2 * t + 8 * r;
            bm[k][g] = lo(reg);
            bm[k + 1][g] = hi(reg);
        }
    }
    let mut d = [[0.0f32; 4]; 32];
    for (l, dl) in d.iter_mut().enumerate() {
        let (g, t) = (l >> 2, l & 3);
        for (r, v) in dl.iter_mut().enumerate() {
            let row = g + 8 * (r >> 1);
            let col = 2 * t + (r & 1);
            *v = (0..16).map(|k| am[row][k] * bm[k][col]).sum();
        }
    }
    d
}

const V20_ATTN_TILE: usize = 16;
const V20_FP16_Q_LIMIT: f32 = 16384.0;

/// The kernel's 8-lane butterfly sum (`xor 1, 2, 4`) of `p[2L] + p[2L + 1]` held by lane `L`.
fn v20_tree8(p: &[f32; V20_ATTN_TILE]) -> f32 {
    let l: [f32; 8] = std::array::from_fn(|i| p[2 * i] + p[2 * i + 1]);
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

/// CPU reference of `full_attn_decode_fp8_tc_b8_v20_sm120` (+ `full_attn_splitkv_reduce_fp16_d256`
/// when `num_splits > 1`), the GQA 8:1 m16n8k16 Tensor Core FlashDecoding kernel with the ABI of
/// `fused_full_attn_decode_fp8_d256_batched_devpos`. `io.q` is the unscaled query; the kernel's
/// `q_rot` is `q * params.scale`.
///
/// Per block `(kvh, split, tok_pair)` the 16 MMA rows are `m -> (tok = 2 * tok_pair + m / 8,
/// qh = 8 * kvh + m % 8)`; the split range is cut from `max_kv_len = start_pos + 1 +
/// min(2 * tok_pair + 1, B - 1)` and each row masks to its own causal length
/// `start_pos + 1 + tok`. Numerics:
/// - `q_rot` rows are staged as FP16 `q_rot * inv` with `q_sc = qmax / 16384` (`inv = 16384 / qmax`)
///   when `qmax > 16384`, else 1; raw FP8 K / V bytes are exact in FP16.
/// - `score[m][j] = (sum_w dot_w) * q_sc[m] * k_scale[j]`, `dot_w` the FP32 dot over the 64-wide
///   column chunk of warp `w`, warps added in order.
/// - Online softmax per 16-position tile; `p * v_scale` is stored as FP16 normalised by its row
///   max `pv_max`, and the FP32 `P . V` tile is accumulated as `o = tile * pv_max + o * alpha`.
pub fn full_attn_decode_fp8_tc_b8_v20_ref(
    params: &Fp8KvAttnParams,
    num_splits: usize,
    io: &mut Fp8KvAttnIo<'_>,
    out_fp16: Option<&mut [f16]>,
) -> Result<()> {
    const QH: usize = 16;
    const KVH: usize = 2;
    const HD: usize = 256;
    if params.num_q_heads != QH || params.num_kv_heads != KVH || params.head_dim != HD {
        return Err(KernelError::InvalidArgument(format!(
            "full_attn_decode_fp8_tc_b8_v20 needs 16 Q heads / 2 KV heads / head_dim 256, got {} / {} / {}",
            params.num_q_heads, params.num_kv_heads, params.head_dim
        )));
    }
    check_v16_b8("num_tokens", params.num_tokens)?;
    if num_splits == 0 {
        return Err(KernelError::InvalidArgument("num_splits must be >= 1".to_string()));
    }
    validate_fp8_kv_attn(params, io)?;
    let gate = io
        .gate
        .ok_or_else(|| KernelError::InvalidArgument("full_attn_decode_fp8_tc_b8_v20 requires gate_in".to_string()))?;
    if let Some(ref buf) = out_fp16 {
        check_len("out_fp16", io.out.len(), buf.len())?;
    }

    let batch = params.num_tokens;
    let seq = params.start_pos;
    let slot = |tok: usize, qh: usize, s: usize| (tok * QH + qh) * num_splits + s;
    let mut po = vec![0.0f32; batch * QH * num_splits * HD];
    let mut pm = vec![f32::MIN; batch * QH * num_splits];
    let mut pl = vec![0.0f32; batch * QH * num_splits];

    let mut kv = vec![[0.0f32; HD]; V20_ATTN_TILE];
    for tok_pair in 0..batch.div_ceil(2) {
        let max_kv_len = seq + 1 + (2 * tok_pair + 1).min(batch - 1);
        for kvh in 0..KVH {
            // Stage the 16 FP16 query rows.
            let mut q_h = vec![[0.0f32; HD]; 16];
            let mut q_sc = [1.0f32; 16];
            let mut row_len = [0usize; 16];
            for m in 0..16 {
                let tok = 2 * tok_pair + m / 8;
                if tok >= batch {
                    continue;
                }
                let off = (tok * QH + kvh * 8 + m % 8) * HD;
                let q_rot: Vec<f32> = io.q[off..off + HD].iter().map(|&x| x * params.scale).collect();
                let qmax = q_rot.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                let inv = if qmax > V20_FP16_Q_LIMIT { V20_FP16_Q_LIMIT / qmax } else { 1.0 };
                q_sc[m] = if qmax > V20_FP16_Q_LIMIT { qmax / V20_FP16_Q_LIMIT } else { 1.0 };
                for (d, &x) in q_rot.iter().enumerate() {
                    q_h[m][d] = f16::from_f32(x * inv).to_f32();
                }
                row_len[m] = seq + 1 + tok;
            }

            for split in 0..num_splits {
                let kp_start = max_kv_len * split / num_splits;
                let kp_end = max_kv_len * (split + 1) / num_splits;
                let mut m_max = [f32::MIN; 16];
                let mut l_sum = [0.0f32; 16];
                let mut o = vec![[0.0f32; HD]; 16];

                let mut kp_base = kp_start;
                while kp_base < kp_end {
                    let mut ksc = [0.0f32; V20_ATTN_TILE];
                    let mut vsc = [0.0f32; V20_ATTN_TILE];
                    for (j, row) in kv.iter_mut().enumerate() {
                        let kp = kp_base + j;
                        if kp < kp_end {
                            let base = (kp * KVH + kvh) * HD;
                            for (d, x) in row.iter_mut().enumerate() {
                                *x = decode_fp8_e4m3(io.k_cache_fp8[base + d]);
                            }
                            ksc[j] = io.k_scales[kp * KVH + kvh];
                            vsc[j] = io.v_scales[kp * KVH + kvh];
                        } else {
                            row.fill(0.0);
                        }
                    }

                    let mut p_h = [[0.0f32; V20_ATTN_TILE]; 16];
                    let mut alpha = [1.0f32; 16];
                    let mut pv_scale = [0.0f32; 16];
                    for m in 0..16 {
                        let mut score = [0.0f32; V20_ATTN_TILE];
                        let mut valid = [false; V20_ATTN_TILE];
                        for j in 0..V20_ATTN_TILE {
                            let kp = kp_base + j;
                            let dots: [f32; 4] = std::array::from_fn(|w| {
                                (w * 64..w * 64 + 64).map(|d| q_h[m][d] * kv[j][d]).sum::<f32>()
                            });
                            score[j] = (((dots[0] + dots[1]) + dots[2]) + dots[3]) * q_sc[m] * ksc[j];
                            valid[j] = kp < row_len[m] && kp < kp_end;
                        }
                        if !valid.iter().any(|&v| v) {
                            continue;
                        }
                        let row_max = (0..V20_ATTN_TILE).filter(|&j| valid[j]).fold(f32::MIN, |a, j| a.max(score[j]));
                        let new_m = if l_sum[m] > 0.0 { m_max[m].max(row_max) } else { row_max };
                        alpha[m] = if l_sum[m] > 0.0 { (m_max[m] - new_m).exp() } else { 0.0 };
                        let p: [f32; V20_ATTN_TILE] =
                            std::array::from_fn(|j| if valid[j] { (score[j] - new_m).exp() } else { 0.0 });
                        l_sum[m] = l_sum[m] * alpha[m] + v20_tree8(&p);
                        m_max[m] = new_m;
                        let pv: [f32; V20_ATTN_TILE] = std::array::from_fn(|j| p[j] * vsc[j]);
                        let pv_max = pv.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                        let inv_pv = if pv_max > 0.0 { 1.0 / pv_max } else { 0.0 };
                        for j in 0..V20_ATTN_TILE {
                            p_h[m][j] = f16::from_f32(pv[j] * inv_pv).to_f32();
                        }
                        pv_scale[m] = pv_max;
                    }

                    for (j, row) in kv.iter_mut().enumerate() {
                        let kp = kp_base + j;
                        if kp < kp_end {
                            let base = (kp * KVH + kvh) * HD;
                            for (d, x) in row.iter_mut().enumerate() {
                                *x = decode_fp8_e4m3(io.v_cache_fp8[base + d]);
                            }
                        } else {
                            row.fill(0.0);
                        }
                    }
                    for m in 0..16 {
                        for d in 0..HD {
                            let tile: f32 = (0..V20_ATTN_TILE).map(|j| p_h[m][j] * kv[j][d]).sum();
                            o[m][d] = tile.mul_add(pv_scale[m], o[m][d] * alpha[m]);
                        }
                    }
                    kp_base += V20_ATTN_TILE;
                }

                for m in 0..16 {
                    let tok = 2 * tok_pair + m / 8;
                    if tok >= batch {
                        continue;
                    }
                    let s = slot(tok, kvh * 8 + m % 8, split);
                    pl[s] = l_sum[m];
                    if l_sum[m] > 0.0 {
                        pm[s] = m_max[m];
                        po[s * HD..(s + 1) * HD].copy_from_slice(&o[m]);
                    }
                }
            }
        }
    }

    for tok in 0..batch {
        for qh in 0..QH {
            let mut g_max = f32::MIN;
            for s in 0..num_splits {
                if pl[slot(tok, qh, s)] > 0.0 {
                    g_max = g_max.max(pm[slot(tok, qh, s)]);
                }
            }
            let mut g_l = 0.0f32;
            let mut g_o = [0.0f32; HD];
            for s in 0..num_splits {
                let idx = slot(tok, qh, s);
                if num_splits == 1 {
                    g_l = pl[idx];
                    g_o.copy_from_slice(&po[idx * HD..(idx + 1) * HD]);
                } else if pl[idx] > 0.0 {
                    let scale_s = (pm[idx] - g_max).exp();
                    g_l = pl[idx].mul_add(scale_s, g_l);
                    for (acc, &v) in g_o.iter_mut().zip(&po[idx * HD..(idx + 1) * HD]) {
                        *acc = v.mul_add(scale_s, *acc);
                    }
                }
            }
            let off = (tok * QH + qh) * HD;
            for d in 0..HD {
                let sig = 1.0 / (1.0 + (-gate[off + d]).exp());
                io.out[off + d] = (g_o[d] / g_l.max(1e-6)) * sig;
            }
        }
    }
    if let Some(buf) = out_fp16 {
        for (dst, &val) in buf.iter_mut().zip(io.out.iter()) {
            *dst = f16::from_f32(val);
        }
    }
    Ok(())
}

// ============================================================================
// V21 (Wave 11A): target hc.down + hc.up mix in one launch, DFlash2 GQA 8:1 BF16 Tensor Core
// sliding attention, the 256-thread L2::evict_last shortlist lm_head and the DFlash2
// conv_proj GEMV + grouped conv fused through a last-block arrival counter.
// ============================================================================

/// Counters of `fused_hc_down_up_mix_tc_b8_v21_sm120`: `[0, 16)` per-row-tile split arrivals,
/// `[16]` closed row tiles (the grid barrier), `[17]` blocks past the barrier.
pub const V21_HC_DONE_COUNTERS: usize = 18;
/// Blocks of `fused_hc_down_up_mix_tc_b8_v21_sm120` (16 row tiles x 8 K splits = 128 col tiles).
pub const V21_HC_BLOCKS: usize = 128;
const V21_HC_TILES: usize = 16;

/// Outputs and counters of `fused_hc_down_up_mix_tc_b8_v21_ref`.
pub struct HcDownUpMixV21Io<'a> {
    /// `[B, 256]` FP16 `silu(0.25 * hc_down)` (the kernel's phase-1 -> phase-2 hand-off).
    pub x_low_fp16: &'a mut [f16],
    /// `[B, 2048]` mixed hidden state.
    pub x_out: &'a mut [f32],
    /// Optional `[B, 2048]` FP16 copy of `x_out`.
    pub x_out_fp16: Option<&'a mut [f16]>,
    /// `done_u32[18]`, zero on entry and on exit.
    pub done_u32: &'a mut [u32; V21_HC_DONE_COUNTERS],
}

fn check_v21_permutation(name: &str, n: usize, order: &[usize]) -> Result<()> {
    let mut seen = vec![false; n];
    if order.len() != n || order.iter().any(|&b| b >= n || std::mem::replace(&mut seen[b], true)) {
        return Err(KernelError::InvalidArgument(format!(
            "{name}: arrival order must be a permutation of 0..{n}, got {} entries",
            order.len()
        )));
    }
    Ok(())
}

/// Generic last-block arrival counter (`dflash2_conv_proj_and_grouped_conv_v21_sm120`'s
/// `conv_done`): block `arrival_order[i]` is the `i`-th to `atomicAdd(counter, 1)`; the block that
/// reads `num_blocks - 1` runs the tail and stores 0, so the next launch (or CUDA Graph replay)
/// starts from a zeroed counter. Returns that block. A non-zero counter on entry (a missed reset)
/// is rejected.
pub fn arrival_counter_v21_ref(counter: &mut u32, num_blocks: usize, arrival_order: &[usize]) -> Result<usize> {
    if num_blocks == 0 {
        return Err(KernelError::InvalidArgument("arrival_counter_v21: num_blocks must be > 0".to_string()));
    }
    check_v21_permutation("arrival_counter_v21", num_blocks, arrival_order)?;
    if *counter != 0 {
        return Err(KernelError::InvalidArgument(format!("arrival counter must be 0 on entry (stale {})", *counter)));
    }
    let mut tail = None;
    for &blk in arrival_order {
        let arrived = *counter;
        *counter += 1;
        if arrived as usize == num_blocks - 1 {
            *counter = 0;
            tail = Some(blk);
        }
    }
    tail.ok_or_else(|| KernelError::InvalidArgument("no block ran the arrival tail".to_string()))
}

/// Counter model of `fused_hc_down_up_mix_tc_b8_v21_sm120` for the 128 blocks finishing their
/// phase-1 split in `arrival_order` (and leaving the grid barrier in the same order):
/// block `blk` (row tile `blk & 15`) bumps `done[tile]`; the one reading 7 writes the tile's
/// `x_low`, re-arms `done[tile] = 0` and bumps `done[16]`. Every block waits for `done[16] == 16`,
/// stages `x_low`, then bumps `done[17]`; the one reading 127 resets `done[16]` and `done[17]`.
/// Returns the closing block of each row tile. Stale (non-zero) counters on entry are rejected.
pub fn hc_down_up_arrival_v21_ref(done: &mut [u32; V21_HC_DONE_COUNTERS], arrival_order: &[usize]) -> Result<[usize; V21_HC_TILES]> {
    check_v21_permutation("hc_down_up_arrival_v21", V21_HC_BLOCKS, arrival_order)?;
    if done.iter().any(|&c| c != 0) {
        return Err(KernelError::InvalidArgument(format!("done_u32 must be all 0 on entry, got {done:?}")));
    }
    let splits = (V21_HC_BLOCKS / V21_HC_TILES) as u32;
    let mut closers = [usize::MAX; V21_HC_TILES];
    for &blk in arrival_order {
        let tile = blk % V21_HC_TILES;
        let arrived = done[tile];
        done[tile] += 1;
        if arrived == splits - 1 {
            done[tile] = 0;
            done[V21_HC_TILES] += 1;
            closers[tile] = blk;
        }
    }
    if done[V21_HC_TILES] as usize != V21_HC_TILES {
        return Err(KernelError::InvalidArgument("grid barrier never opens: not every row tile closed".to_string()));
    }
    for _ in arrival_order {
        let exited = done[V21_HC_TILES + 1];
        done[V21_HC_TILES + 1] += 1;
        if exited as usize == V21_HC_BLOCKS - 1 {
            done[V21_HC_TILES] = 0;
            done[V21_HC_TILES + 1] = 0;
        }
    }
    Ok(closers)
}

/// CPU reference of `fused_hc_down_up_mix_tc_b8_v21_sm120`: phase 1 is
/// `hc_down_nvfp4_tc_splitk_v18_ref` (split order, one tensor-scale multiply), handed over as
/// `x_low_fp16 = fp16(silu(0.25 * hc_down))`; phase 2 is `fused_hc_up_mix_tc_b8_v18_ref` on the
/// same FP32 `hc_down` (it rounds `silu(0.25 x)` to FP16 identically), so `x_out` / `x_out_fp16`
/// are bit-identical to the two V18 launches. The counters follow `hc_down_up_arrival_v21_ref`.
pub fn fused_hc_down_up_mix_tc_b8_v21_ref(
    down_proj: &Nvfp4WeightView<'_>,
    x_f32: &[f32],
    up_proj: &Nvfp4WeightView<'_>,
    hc_normed: &[f32],
    batch_size: usize,
    io: &mut HcDownUpMixV21Io<'_>,
) -> Result<()> {
    const LOW_RANK: usize = 256;
    check_v16_b8("batch_size", batch_size)?;
    if down_proj.rows != LOW_RANK || down_proj.cols != HC_COUNT * HIDDEN_SIZE {
        return Err(KernelError::InvalidArgument(format!(
            "hc_down_proj must be [{LOW_RANK}, {}], got [{}, {}]",
            HC_COUNT * HIDDEN_SIZE,
            down_proj.rows,
            down_proj.cols
        )));
    }
    check_len("x_low_fp16", batch_size * LOW_RANK, io.x_low_fp16.len())?;
    let order: Vec<usize> = (0..V21_HC_BLOCKS).collect();
    hc_down_up_arrival_v21_ref(io.done_u32, &order)?;
    let mut hc_low = vec![0.0f32; batch_size * LOW_RANK];
    hc_down_nvfp4_tc_splitk_v18_ref(down_proj, x_f32, batch_size, &mut hc_low)?;
    for (dst, &v) in io.x_low_fp16.iter_mut().zip(&hc_low) {
        let x = v * 0.25f32;
        *dst = f16::from_f32(x / (1.0f32 + (-x).exp()));
    }
    fused_hc_up_mix_tc_b8_v18_ref(up_proj, &hc_low, hc_normed, batch_size, io.x_out, io.x_out_fp16.as_deref_mut())
}

/// Shape of `dflash2_attn_sliding_bf16_tc_b8_v21_ref`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DFlash2AttnTcV21Params {
    /// Committed context length; block token `b` sits at position `prefix_len + b`.
    pub prefix_len: usize,
    pub num_splits: usize,
    pub is_causal: bool,
    /// Block tokens; the kernel derives `B = 2 * gridDim.z`, so it must be even (2, 4, 6, 8).
    pub batch: usize,
}

/// FP32 split partials (V15 layout `(qb * 16 + qh) * num_splits + split`) and the reduced output.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2AttnTcV21Out {
    /// `[B, 16, 128]` FP32 value the kernel (num_splits == 1) or the V15 reduce rounds to BF16.
    pub out: Vec<f32>,
    pub partial_out: Vec<f32>,
    pub partial_m: Vec<f32>,
    pub partial_l: Vec<f32>,
}

const V21_ATTN_TILE: usize = 16;

/// Source of one key of a V21 attention tile.
#[derive(Clone, Copy)]
enum V21AttnKey {
    /// Ring context at this absolute position.
    Ctx(usize),
    /// In-flight block token `kb`.
    Blk(usize),
    /// Tile padding (zero K / V).
    Pad,
}

/// CPU reference of `dflash2_attn_sliding_bf16_tc_b8_v21_sm120` (+ `dflash2_attn_splitkv_reduce_v15_sm120`)
/// on the in-place normed + roped BF16 `qkv_blk`. Block `(kvh, split, tok_pair)` owns the 16 MMA
/// rows `m -> (qb = 2 tok_pair + m / 8, qh = 8 kvh + m % 8)`; its split range is cut from the
/// union window of `tok0 = 2 tok_pair` (`[max(0, prefix + tok0 - 2047), prefix)`), split 0 also
/// walks the `B` block keys, and each row masks to its own window / causal limit. Per 16-key tile:
/// FP32 `score = (q . k) / sqrt(128)`, masked keys `-inf`, online softmax from `m = -1e30`,
/// `p` rounded to BF16 for both `l` and the `P . V` accumulation. Empty rows keep
/// `(m, l, acc) = (-1e30, 0, 0)`.
pub fn dflash2_attn_sliding_bf16_tc_b8_v21_ref(
    params: &DFlash2AttnTcV21Params,
    qkv_blk: &[bf16],
    k_ring: &[bf16],
    v_ring: &[bf16],
) -> Result<DFlash2AttnTcV21Out> {
    const HD: usize = DFLASH2_HEAD_DIM;
    const QH: usize = DFLASH2_NUM_Q_HEADS;
    const WIN: usize = DFLASH2_SLIDING_WINDOW;
    let DFlash2AttnTcV21Params { prefix_len: prefix, num_splits, is_causal, batch } = *params;
    if batch == 0 || batch > 8 || !batch.is_multiple_of(2) || num_splits == 0 {
        return Err(KernelError::InvalidArgument(format!(
            "dflash2_attn_sliding_bf16_tc_b8_v21: batch {batch} must be even in 2..=8 and num_splits {num_splits} > 0"
        )));
    }
    check_len("qkv_blk", batch * DFLASH2_QKV_STRIDE, qkv_blk.len())?;
    check_len("k_ring", WIN * DFLASH2_KV_WIDTH, k_ring.len())?;
    check_len("v_ring", WIN * DFLASH2_KV_WIDTH, v_ring.len())?;

    let scale = (HD as f32).sqrt().recip();
    let rows = batch * QH;
    let mut po = vec![0.0f32; rows * num_splits * HD];
    let mut pm = vec![-1e30f32; rows * num_splits];
    let mut pl = vec![0.0f32; rows * num_splits];
    let mut kt = vec![[0.0f32; HD]; V21_ATTN_TILE];
    let mut vt = vec![[0.0f32; HD]; V21_ATTN_TILE];
    for tok_pair in 0..batch / 2 {
        let min_ctx_start = (prefix + 2 * tok_pair).saturating_sub(WIN - 1);
        let per = (prefix - min_ctx_start).div_ceil(num_splits);
        for kvh in 0..DFLASH2_NUM_KV_HEADS {
            let qb_of = |m: usize| 2 * tok_pair + m / 8;
            let qh_of = |m: usize| kvh * 8 + m % 8;
            let q: Vec<[f32; HD]> = (0..16)
                .map(|m| {
                    let off = qb_of(m) * DFLASH2_QKV_STRIDE + qh_of(m) * HD;
                    std::array::from_fn(|d| qkv_blk[off + d].to_f32())
                })
                .collect();
            for split in 0..num_splits {
                let k_beg = (min_ctx_start + split * per).min(prefix);
                let k_end = (k_beg + per).min(prefix);
                let n_ctx = k_end - k_beg;
                let total = n_ctx + if split == 0 { batch } else { 0 };
                let mut m_run = [-1e30f32; 16];
                let mut l_run = [0.0f32; 16];
                let mut o = vec![[0.0f32; HD]; 16];
                for tile in (0..total).step_by(V21_ATTN_TILE) {
                    let mut kind = [V21AttnKey::Pad; V21_ATTN_TILE];
                    for j in 0..V21_ATTN_TILE {
                        let idx = tile + j;
                        if idx < n_ctx {
                            let base = (((k_beg + idx) & (WIN - 1)) * DFLASH2_NUM_KV_HEADS + kvh) * HD;
                            kt[j] = std::array::from_fn(|d| k_ring[base + d].to_f32());
                            vt[j] = std::array::from_fn(|d| v_ring[base + d].to_f32());
                            kind[j] = V21AttnKey::Ctx(k_beg + idx);
                        } else if idx < total {
                            let kb = idx - n_ctx;
                            let base = kb * DFLASH2_QKV_STRIDE + kvh * HD;
                            kt[j] = std::array::from_fn(|d| qkv_blk[base + QH * HD + d].to_f32());
                            vt[j] = std::array::from_fn(|d| qkv_blk[base + QH * HD + DFLASH2_KV_WIDTH + d].to_f32());
                            kind[j] = V21AttnKey::Blk(kb);
                        }
                    }
                    for m in 0..16 {
                        let qb = qb_of(m);
                        let row_start = (prefix + qb).saturating_sub(WIN - 1);
                        let s: [f32; V21_ATTN_TILE] = std::array::from_fn(|j| {
                            let valid = match kind[j] {
                                V21AttnKey::Ctx(pos) => pos >= row_start,
                                V21AttnKey::Blk(kb) => !is_causal || kb <= qb,
                                V21AttnKey::Pad => false,
                            };
                            if valid {
                                (0..HD).map(|d| q[m][d] * kt[j][d]).sum::<f32>() * scale
                            } else {
                                f32::NEG_INFINITY
                            }
                        });
                        let m_new = s.iter().fold(m_run[m], |a, &x| a.max(x));
                        let corr = (m_run[m] - m_new).exp();
                        let p: [f32; V21_ATTN_TILE] = std::array::from_fn(|j| bf16::from_f32((s[j] - m_new).exp()).to_f32());
                        l_run[m] = l_run[m] * corr + p.iter().sum::<f32>();
                        for d in 0..HD {
                            let tile_pv: f32 = (0..V21_ATTN_TILE).map(|j| p[j] * vt[j][d]).sum();
                            o[m][d] = o[m][d] * corr + tile_pv;
                        }
                        m_run[m] = m_new;
                    }
                }
                for m in 0..16 {
                    let idx = (qb_of(m) * QH + qh_of(m)) * num_splits + split;
                    pm[idx] = m_run[m];
                    pl[idx] = l_run[m];
                    po[idx * HD..(idx + 1) * HD].copy_from_slice(&o[m]);
                }
            }
        }
    }

    let mut out = vec![0.0f32; rows * HD];
    for row in 0..rows {
        let base = row * num_splits;
        let mm = (0..num_splits).map(|s| pm[base + s]).fold(-1e30f32, f32::max);
        let e: Vec<f32> = (0..num_splits).map(|s| (pm[base + s] - mm).exp()).collect();
        let l: f32 = (0..num_splits).map(|s| pl[base + s] * e[s]).sum();
        for d in 0..HD {
            let a: f32 = (0..num_splits).map(|s| po[(base + s) * HD + d] * e[s]).sum();
            out[row * HD + d] = if l > 0.0 { a / l } else { 0.0 };
        }
    }
    Ok(DFlash2AttnTcV21Out { out, partial_out: po, partial_m: pm, partial_l: pl })
}

/// CPU reference of `gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120` (ABI and partial layout of
/// `gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120`, Block = 256): warp `w` of block `blk` scores
/// shortlist entries `idx = blk * 8 + w + j * 8 * num_partials` (FP16 activations, `nvfp4_gemv`
/// logits of row `shortlist_ids[idx]`, reported with that GLOBAL vocab id) and keeps its register
/// Top-`eff_k`; warp `b` then merges token `b`'s 8 sorted lists exactly like
/// `gemv_nvfp4_lmhead_topk_fast_v19_ref`. Requires `K % 32 == 0` and `K <= 2048` (X is staged in
/// 32 KiB of SMEM).
pub fn gemv_nvfp4_shortlist_lmhead_topk_fast_v21_ref(
    lm_head: &Nvfp4Matrix,
    x_f32: &[f32],
    batch_size: usize,
    shortlist_ids: &[i32],
    top_k: usize,
    num_partials: usize,
) -> Result<(Vec<f32>, Vec<i32>)> {
    if batch_size == 0 || batch_size > 8 || top_k == 0 || num_partials == 0 || shortlist_ids.is_empty() {
        return Err(KernelError::InvalidArgument(
            "gemv_nvfp4_shortlist_lmhead_topk_fast_v21: batch_size (1..=8), top_k (>0), num_partials (>0) and a non-empty shortlist required".into(),
        ));
    }
    let k_dim = lm_head.cols;
    if k_dim == 0 || k_dim > HIDDEN_SIZE || !k_dim.is_multiple_of(32) {
        return Err(KernelError::InvalidArgument(format!(
            "gemv_nvfp4_shortlist_lmhead_topk_fast_v21: K ({k_dim}) must be a multiple of 32 in 32..={HIDDEN_SIZE}"
        )));
    }
    if let Some(&bad) = shortlist_ids.iter().find(|&&id| id < 0 || id as usize >= lm_head.rows) {
        return Err(KernelError::OutOfBounds { name: "shortlist_ids", index: bad.max(0) as usize, limit: lm_head.rows });
    }
    check_len("x_f32", batch_size * k_dim, x_f32.len())?;
    let eff_k = top_k.min(32);
    let empty = (f32::NEG_INFINITY, i32::MAX);
    let warps = V19_LMHEAD_WARPS;
    let mut partial_vals = vec![f32::NEG_INFINITY; batch_size * num_partials * top_k];
    let mut partial_ids = vec![-1i32; batch_size * num_partials * top_k];
    let mut logits = vec![0.0f32; lm_head.rows];
    for b in 0..batch_size {
        let x_fp16: Vec<f32> = x_f32[b * k_dim..(b + 1) * k_dim].iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        nvfp4_gemv(&x_fp16, &lm_head.as_view(), &mut logits)?;
        for blk in 0..num_partials {
            let lists: Vec<Vec<(f32, i32)>> = (0..warps)
                .map(|w| {
                    let mut list: Vec<(f32, i32)> = (blk * warps + w..shortlist_ids.len())
                        .step_by(num_partials * warps)
                        .map(|idx| (logits[shortlist_ids[idx] as usize], shortlist_ids[idx]))
                        .collect();
                    list.sort_by(descending_topk_cmp);
                    list.resize(eff_k, empty);
                    list.truncate(eff_k);
                    list
                })
                .collect();
            let mut cursor = vec![0usize; warps];
            let out_base = (b * num_partials + blk) * top_k;
            for r in 0..eff_k {
                let mut best = (empty, 0usize);
                for (w, list) in lists.iter().enumerate() {
                    let head = list.get(cursor[w]).copied().unwrap_or(empty);
                    if head.0 > best.0.0 || (head.0 == best.0.0 && head.1 < best.0.1) {
                        best = (head, w);
                    }
                }
                cursor[best.1] += 1;
                partial_vals[out_base + r] = best.0.0;
                partial_ids[out_base + r] = if best.0.1 == i32::MAX { -1 } else { best.0.1 };
            }
        }
    }
    Ok((partial_vals, partial_ids))
}

/// Blocks of `dflash2_conv_proj_and_grouped_conv_v21_sm120` (`conv_proj` N = 512 / 16 rows).
pub const V21_CONV_PROJ_BLOCKS: usize = 32;

/// Outputs and counter of `dflash2_conv_proj_and_grouped_conv_v21_ref`.
pub struct DFlash2ConvProjV21Io<'a> {
    /// `[B, 512]` = `[B, 2 sides, 2 taps, 128 groups]` BF16 coefficients (both sides written).
    pub coeffs_all: &'a mut [bf16],
    /// `[B, 2048]` BF16 grouped conv output of `side`.
    pub conv_out: &'a mut [bf16],
    /// `conv_done[1]`, zero on entry and on exit.
    pub conv_done: &'a mut u32,
}

/// CPU reference of `dflash2_conv_proj_and_grouped_conv_v21_sm120`: the 32 row blocks run
/// `dflash2_gemv_bf16_tc_b8_v18_ref` (`conv_proj [512, 2048]` -> BF16 `coeffs_all`), the 32nd
/// arrival on `conv_done` (`arrival_counter_v21_ref`, self-resetting) then applies
/// `dflash2_grouped_conv_ref` of `side` to the same `X` and BF16 coefficients, stored as BF16.
pub fn dflash2_conv_proj_and_grouped_conv_v21_ref(
    w_proj: &[bf16],
    x: &[bf16],
    base_kernel: &[bf16],
    batch: usize,
    side: usize,
    block_size: usize,
    io: &mut DFlash2ConvProjV21Io<'_>,
) -> Result<()> {
    check_v16_b8("batch", batch)?;
    if side > 1 || block_size == 0 {
        return Err(KernelError::InvalidArgument(format!(
            "dflash2_conv_proj_and_grouped_conv_v21: side {side} must be 0 or 1 and block_size {block_size} > 0"
        )));
    }
    check_len("conv_out", batch * HIDDEN_SIZE, io.conv_out.len())?;
    let n = V21_CONV_PROJ_BLOCKS * V17_TC_ROWS;
    let shape = DFlash2GemvFp8Params { n, k: HIDDEN_SIZE, batch, add_residual: false };
    dflash2_gemv_bf16_tc_b8_v18_ref(w_proj, x, io.coeffs_all, &shape)?;
    let order: Vec<usize> = (0..V21_CONV_PROJ_BLOCKS).collect();
    arrival_counter_v21_ref(io.conv_done, V21_CONV_PROJ_BLOCKS, &order)?;
    let mut conv = vec![0.0f32; batch * HIDDEN_SIZE];
    dflash2_grouped_conv_ref(x, io.coeffs_all, base_kernel, batch, side, block_size, &mut conv)?;
    for (dst, &v) in io.conv_out.iter_mut().zip(&conv) {
        *dst = bf16::from_f32(v);
    }
    Ok(())
}
