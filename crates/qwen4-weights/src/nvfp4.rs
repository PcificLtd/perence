use half::bf16;
use qwen4_core::NVFP4_GROUP_SIZE;

use crate::WeightsError;

pub const FP4_E2M1_MAX: f32 = 6.0;

pub const FP8_E4M3_MAX: f32 = 448.0;

const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

const FP8_E4M3_POS_TABLE: [f32; 127] = build_fp8_e4m3_pos_table();

const fn build_fp8_e4m3_pos_table() -> [f32; 127] {
    let mut table = [0.0f32; 127];
    let mut code = 0usize;
    while code < 127 {
        let exp = (code >> 3) & 0x0F;
        let mant = code & 0x07;
        table[code] = if exp == 0 {
            (mant as f32) / 512.0
        } else {
            let f32_exp = ((exp as i32 - 7 + 127) as u32) << 23;
            let pow2 = f32::from_bits(f32_exp);
            pow2 * (1.0 + (mant as f32) / 8.0)
        };
        code += 1;
    }
    table
}

#[inline]
pub fn e2m1_nibble_to_f32(nibble: u8) -> f32 {
    let mag = E2M1_MAGNITUDES[(nibble & 0x07) as usize];
    if (nibble & 0x08) != 0 { -mag } else { mag }
}

#[inline]
pub fn f32_to_e2m1_nibble(value: f32) -> u8 {
    if value.is_nan() || value == 0.0 {
        return 0;
    }
    let sign = if value.is_sign_negative() { 0x08u8 } else { 0u8 };
    let abs = value.abs();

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

#[inline]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let payload = bits & 0x7F;
    if payload == 0x7F {
        return f32::NAN;
    }
    let mag = FP8_E4M3_POS_TABLE[payload as usize];
    if (bits & 0x80) != 0 { -mag } else { mag }
}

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

#[derive(Debug, Clone, PartialEq)]
pub struct Nvfp4Tensor {
    pub packed: Vec<u8>,
    pub block_scales: Vec<u8>,
    pub tensor_scale: f32,
    pub rows: usize,
    pub cols: usize,
}

impl Nvfp4Tensor {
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

        let tensor_scale = if amax_global > 0.0 {
            amax_global / (FP4_E2M1_MAX * FP8_E4M3_MAX)
        } else {
            1.0
        };

        let mut packed = Vec::with_capacity(expected_elems / 2);
        let mut block_scales = Vec::with_capacity(expected_elems / NVFP4_GROUP_SIZE);

        for block in data.as_chunks::<NVFP4_GROUP_SIZE>().0 {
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

            for pair in block.as_chunks::<2>().0 {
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

    pub fn pack_bf16(data: &[bf16], rows: usize, cols: usize) -> Result<Self, WeightsError> {
        let f32_data: Vec<f32> = data.iter().map(|v| v.to_f32()).collect();
        Self::pack_f32(&f32_data, rows, cols)
    }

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

    pub fn unpack_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for (packed_block, &scale_fp8) in self
            .packed
            .as_chunks::<{ NVFP4_GROUP_SIZE / 2 }>()
            .0
            .iter()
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

    pub fn unpack_bf16(&self) -> Vec<bf16> {
        self.unpack_f32().into_iter().map(bf16::from_f32).collect()
    }

    pub fn storage_bytes(&self) -> usize {
        self.packed.len() + self.block_scales.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2m1_ties_round_to_even_and_fp8_handles_subnormals_and_nan() {
        assert_eq!(f32_to_e2m1_nibble(0.25), 0);
        assert_eq!(f32_to_e2m1_nibble(0.75), 2);
        assert_eq!(f32_to_e2m1_nibble(1.25), 2);
        assert_eq!(f32_to_e2m1_nibble(1.75), 4);
        assert_eq!(f32_to_e2m1_nibble(2.5), 4);
        assert_eq!(f32_to_e2m1_nibble(3.5), 6);
        assert_eq!(f32_to_e2m1_nibble(5.0), 6);
        assert_eq!(f32_to_e2m1_nibble(99.0), 7);

        let sub_min = 1.0 / 512.0;
        assert_eq!(f32_to_fp8_e4m3(sub_min), 0x01);
        assert_eq!(fp8_e4m3_to_f32(0x01), sub_min);
        assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7E);
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0);
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
        assert_eq!(f32_to_fp8_e4m3(f32::NAN), 0x7F);

        assert!(Nvfp4Tensor::pack_f32(&[0.0; 10], 1, 10).is_err());
    }
}
