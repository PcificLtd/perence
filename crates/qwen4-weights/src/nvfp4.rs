//! NVFP4 (E2M1 4-bit packed 2-per-byte + FP8 E4M3FN block-16 scales + FP32 tensor scale).

use half::bf16;
use qwen4_core::NVFP4_GROUP_SIZE;

use crate::WeightsError;

/// Maximum finite magnitude representable in FP4 E2M1 (`0b0111`).
pub const FP4_E2M1_MAX: f32 = 6.0;

/// Maximum finite magnitude representable in FP8 E4M3FN (`0x7E`).
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Exact unsigned FP4 E2M1 codebook magnitudes for codes `0..=7`.
const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Compile-time lookup table of all 127 finite non-negative FP8 E4M3FN values (`0x00..=0x7E`).
const FP8_E4M3_POS_TABLE: [f32; 127] = build_fp8_e4m3_pos_table();

const fn build_fp8_e4m3_pos_table() -> [f32; 127] {
    let mut table = [0.0f32; 127];
    let mut code = 0usize;
    while code < 127 {
        let exp = (code >> 3) & 0x0F;
        let mant = code & 0x07;
        table[code] = if exp == 0 {
            // Subnormal: 2^-6 * (mant / 8) = mant / 512
            (mant as f32) / 512.0
        } else {
            // Normal: 2^(exp - 7) * (1 + mant / 8)
            let f32_exp = ((exp as i32 - 7 + 127) as u32) << 23;
            let pow2 = f32::from_bits(f32_exp);
            pow2 * (1.0 + (mant as f32) / 8.0)
        };
        code += 1;
    }
    table
}

/// Decodes a 4-bit FP4 E2M1 nibble into `f32`.
#[inline]
pub fn e2m1_nibble_to_f32(nibble: u8) -> f32 {
    let mag = E2M1_MAGNITUDES[(nibble & 0x07) as usize];
    if (nibble & 0x08) != 0 { -mag } else { mag }
}

/// Quantizes an `f32` value to the nearest 4-bit FP4 E2M1 nibble using round-to-nearest-even.
#[inline]
pub fn f32_to_e2m1_nibble(value: f32) -> u8 {
    if value.is_nan() || value == 0.0 {
        return 0;
    }
    let sign = if value.is_sign_negative() { 0x08u8 } else { 0u8 };
    let abs = value.abs();

    // Exact tie-to-even boundaries between {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
    let code = if abs <= 0.25 {
        0u8
    } else if abs < 0.75 {
        1u8
    } else if abs <= 1.25 {
        2u8
    } else if abs < 1.75 {
        3u8
    } else if abs <= 2.5 {
        4u8
    } else if abs < 3.5 {
        5u8
    } else if abs <= 5.0 {
        6u8
    } else {
        7u8
    };

    if code == 0 { 0 } else { sign | code }
}

/// Decodes an 8-bit FP8 E4M3FN bit pattern into `f32`.
#[inline]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let payload = bits & 0x7F;
    if payload == 0x7F {
        return f32::NAN;
    }
    let mag = FP8_E4M3_POS_TABLE[payload as usize];
    if (bits & 0x80) != 0 { -mag } else { mag }
}

/// Quantizes an `f32` value to an 8-bit FP8 E4M3FN bit pattern (round-to-nearest-even, clamped).
#[inline]
pub fn f32_to_fp8_e4m3(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7F;
    }
    let sign = if value.is_sign_negative() { 0x80u8 } else { 0u8 };
    let abs = value.abs();
    if abs == 0.0 {
        return 0;
    }
    if abs >= FP8_E4M3_MAX {
        return sign | 0x7E;
    }

    let hi = FP8_E4M3_POS_TABLE.partition_point(|&v| v < abs);
    if hi == 0 {
        return 0;
    }
    let lo = hi - 1;
    let d_lo = abs - FP8_E4M3_POS_TABLE[lo];
    let d_hi = FP8_E4M3_POS_TABLE[hi] - abs;

    let best = if d_lo < d_hi {
        lo
    } else if d_hi < d_lo {
        hi
    } else if lo.is_multiple_of(2) {
        lo
    } else {
        hi
    };

    if best == 0 { 0 } else { sign | (best as u8) }
}

/// Block-16 NVFP4 tensor matching NVIDIA ModelOpt / Blackwell `sm_121` layout.
///
/// Every contiguous block of 16 elements along the contraction axis (`cols`) packs into
/// 8 `uint8` bytes (even element in low nibble, odd element in high nibble) plus 1 FP8 E4M3FN
/// local block scale (`block_scales`), combined with a global FP32 `tensor_scale` (`weight_scale_2`).
#[derive(Debug, Clone, PartialEq)]
pub struct Nvfp4Tensor {
    pub packed: Vec<u8>,
    pub block_scales: Vec<u8>,
    pub tensor_scale: f32,
    pub rows: usize,
    pub cols: usize,
}

impl Nvfp4Tensor {
    /// Packs a row-major `f32` matrix `[rows, cols]` (`cols % 16 == 0`) into NVFP4.
    pub fn pack_f32(data: &[f32], rows: usize, cols: usize) -> Result<Self, WeightsError> {
        if cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_SIZE) {
            return Err(WeightsError::InvalidNvfp4Layout(format!(
                "NVFP4 cols ({cols}) must be a positive multiple of {NVFP4_GROUP_SIZE}"
            )));
        }
        let expected_elems = rows.checked_mul(cols).ok_or_else(|| {
            WeightsError::InvalidNvfp4Layout("rows * cols overflows usize".to_string())
        })?;
        if data.len() != expected_elems {
            return Err(WeightsError::ShapeMismatch(format!(
                "NVFP4 input length {} does not match {rows}x{cols} ({expected_elems})",
                data.len()
            )));
        }

        let mut amax_global = 0.0f32;
        for &v in data {
            if !v.is_finite() {
                return Err(WeightsError::InvalidNvfp4Layout(
                    "NVFP4 input contains NaN or Inf".to_string(),
                ));
            }
            amax_global = amax_global.max(v.abs());
        }

        // ModelOpt two-level scale formula: maximizes utilization of the FP8 E4M3 dynamic range
        // across all 16-element blocks while preventing saturation.
        let tensor_scale = if amax_global > 0.0 {
            amax_global / (FP4_E2M1_MAX * FP8_E4M3_MAX)
        } else {
            1.0
        };

        let mut packed = Vec::with_capacity(expected_elems / 2);
        let mut block_scales = Vec::with_capacity(expected_elems / NVFP4_GROUP_SIZE);

        for block in data.chunks_exact(NVFP4_GROUP_SIZE) {
            let amax_block = block.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let raw_block_scale = if amax_block > 0.0 {
                amax_block / (FP4_E2M1_MAX * tensor_scale)
            } else {
                0.0
            };
            let scale_fp8 = f32_to_fp8_e4m3(raw_block_scale);
            block_scales.push(scale_fp8);

            let eff_scale = fp8_e4m3_to_f32(scale_fp8) * tensor_scale;
            let inv_scale = if eff_scale > 0.0 {
                1.0 / eff_scale
            } else {
                0.0
            };

            for pair in block.chunks_exact(2) {
                let lo = f32_to_e2m1_nibble(pair[0] * inv_scale);
                let hi = f32_to_e2m1_nibble(pair[1] * inv_scale);
                packed.push((hi << 4) | (lo & 0x0F));
            }
        }

        Ok(Self {
            packed,
            block_scales,
            tensor_scale,
            rows,
            cols,
        })
    }

    /// Packs a row-major `bf16` matrix `[rows, cols]` (`cols % 16 == 0`) into NVFP4.
    pub fn pack_bf16(data: &[bf16], rows: usize, cols: usize) -> Result<Self, WeightsError> {
        let f32_data: Vec<f32> = data.iter().map(|v| v.to_f32()).collect();
        Self::pack_f32(&f32_data, rows, cols)
    }

    /// Constructs a validated `Nvfp4Tensor` from raw checkpoint buffers.
    pub fn from_raw(
        packed: Vec<u8>,
        block_scales: Vec<u8>,
        tensor_scale: f32,
        rows: usize,
        cols: usize,
    ) -> Result<Self, WeightsError> {
        if cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_SIZE) {
            return Err(WeightsError::InvalidNvfp4Layout(format!(
                "NVFP4 cols ({cols}) must be a positive multiple of {NVFP4_GROUP_SIZE}"
            )));
        }
        if !tensor_scale.is_finite() || tensor_scale <= 0.0 {
            return Err(WeightsError::InvalidNvfp4Layout(format!(
                "NVFP4 tensor_scale must be finite and positive, got {tensor_scale}"
            )));
        }
        let num_elems = rows.checked_mul(cols).ok_or_else(|| {
            WeightsError::InvalidNvfp4Layout("rows * cols overflows usize".to_string())
        })?;
        let expected_packed = num_elems / 2;
        let expected_scales = num_elems / NVFP4_GROUP_SIZE;
        if packed.len() != expected_packed {
            return Err(WeightsError::InvalidNvfp4Layout(format!(
                "expected {expected_packed} packed bytes for {rows}x{cols}, got {}",
                packed.len()
            )));
        }
        if block_scales.len() != expected_scales {
            return Err(WeightsError::InvalidNvfp4Layout(format!(
                "expected {expected_scales} FP8 block scales for {rows}x{cols}, got {}",
                block_scales.len()
            )));
        }
        Ok(Self {
            packed,
            block_scales,
            tensor_scale,
            rows,
            cols,
        })
    }

    /// Dequantizes the NVFP4 tensor back into row-major `f32`.
    pub fn unpack_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for (packed_block, &scale_fp8) in self
            .packed
            .chunks_exact(NVFP4_GROUP_SIZE / 2)
            .zip(&self.block_scales)
        {
            let eff_scale = fp8_e4m3_to_f32(scale_fp8) * self.tensor_scale;
            for &byte in packed_block {
                out.push(e2m1_nibble_to_f32(byte & 0x0F) * eff_scale);
                out.push(e2m1_nibble_to_f32((byte >> 4) & 0x0F) * eff_scale);
            }
        }
        out
    }

    /// Dequantizes the NVFP4 tensor back into row-major `bf16`.
    pub fn unpack_bf16(&self) -> Vec<bf16> {
        self.unpack_f32().into_iter().map(bf16::from_f32).collect()
    }

    /// Total payload bytes (`packed.len() + block_scales.len()`), matching `DType::NVFP4.storage_bytes`.
    pub fn storage_bytes(&self) -> usize {
        self.packed.len() + self.block_scales.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2m1_ties_round_to_even_and_fp8_handles_subnormals_and_nan() {
        // Exact tie-to-even midpoints for E2M1
        assert_eq!(f32_to_e2m1_nibble(0.25), 0); // 0.0 (even)
        assert_eq!(f32_to_e2m1_nibble(0.75), 2); // 1.0 (even)
        assert_eq!(f32_to_e2m1_nibble(1.25), 2); // 1.0 (even)
        assert_eq!(f32_to_e2m1_nibble(1.75), 4); // 2.0 (even)
        assert_eq!(f32_to_e2m1_nibble(2.5), 4); // 2.0 (even)
        assert_eq!(f32_to_e2m1_nibble(3.5), 6); // 4.0 (even)
        assert_eq!(f32_to_e2m1_nibble(5.0), 6); // 4.0 (even)
        assert_eq!(f32_to_e2m1_nibble(99.0), 7); // clamped to 6.0

        // FP8 E4M3FN subnormal minimum (1/512) and NaN/saturation
        let sub_min = 1.0 / 512.0;
        assert_eq!(f32_to_fp8_e4m3(sub_min), 0x01);
        assert_eq!(fp8_e4m3_to_f32(0x01), sub_min);
        assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7E);
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0);
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
        assert_eq!(f32_to_fp8_e4m3(f32::NAN), 0x7F);

        // Reject cols not divisible by 16
        assert!(Nvfp4Tensor::pack_f32(&[0.0; 10], 1, 10).is_err());
    }
}
