use half::bf16;

use crate::WeightsError;

pub const NVFP4_GROUP_SIZE: usize = 16;
pub const MXFP8_GROUP_SIZE: usize = 32;
pub const FP4_E2M1_MAX: f32 = 6.0;
pub const FP8_E4M3_MAX: f32 = 448.0;
pub const NVFP4_OUTER_SCALE_DIVISOR: f32 = inkling2_core::config::NVFP4_AMAX_OUTER_SCALE_DIVISOR;

pub const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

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
    } else if lo % 2 == 0 {
        lo
    } else {
        hi
    };
    if best == 0 { 0 } else { sign | (best as u8) }
}

#[inline]
pub fn fp8_e4m3fn_to_f32(bits: u8) -> f32 {
    fp8_e4m3_to_f32(bits)
}

#[inline]
pub fn f32_to_fp8_e4m3fn(value: f32) -> u8 {
    f32_to_fp8_e4m3(value)
}

#[inline]
pub fn ue8m0_to_f32(byte: u8) -> f32 {
    if byte == 0xFF {
        f32::NAN
    } else {
        f32::exp2(byte as f32 - 127.0)
    }
}

#[inline]
pub fn f32_to_ue8m0(value: f32) -> u8 {
    if !value.is_finite() || value <= 0.0 {
        return 0xFF;
    }
    let e = value.log2().round() as i32 + 127;
    e.clamp(0, 254) as u8
}

#[inline]
pub fn mxfp8_scale_to_f32(byte: u8) -> f32 {
    ue8m0_to_f32(byte)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Nvfp4Quantized {
    pub packed: Vec<u8>,
    pub block_scales: Vec<u8>,
    pub global_scale: f32,
    pub rows: usize,
    pub cols: usize,
}

impl Nvfp4Quantized {
    pub fn storage_bytes(&self) -> usize {
        self.packed.len() + self.block_scales.len()
    }

    pub fn dequantize_f32(&self) -> Vec<f32> {
        dequantize_nvfp4(&self.packed, &self.block_scales, self.global_scale, self.rows, self.cols)
            .expect("quantizer output always satisfies dequantizer shape checks")
    }

    pub fn dequantize_bf16(&self) -> Vec<bf16> {
        self.dequantize_f32().into_iter().map(bf16::from_f32).collect()
    }
}

fn check_nvfp4_shape(rows: usize, cols: usize, elems: usize) -> Result<(), WeightsError> {
    if cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_SIZE) {
        return Err(WeightsError::InvalidQuantLayout(format!(
            "NVFP4 cols ({cols}) must be a positive multiple of {NVFP4_GROUP_SIZE}"
        )));
    }
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        WeightsError::InvalidQuantLayout("NVFP4 rows * cols overflows usize".to_string())
    })?;
    if elems != expected {
        return Err(WeightsError::ShapeMismatch(format!(
            "element count {elems} does not match {rows}x{cols} ({expected})"
        )));
    }
    Ok(())
}

fn quantize_f32_inner(
    data: &[f32],
    rows: usize,
    cols: usize,
    global_scale: f32,
) -> Result<Nvfp4Quantized, WeightsError> {
    check_nvfp4_shape(rows, cols, data.len())?;
    if !global_scale.is_finite() || global_scale <= 0.0 {
        return Err(WeightsError::InvalidQuantLayout(format!(
            "NVFP4 global scale must be finite and positive, got {global_scale}"
        )));
    }
    for &v in data {
        if !v.is_finite() {
            return Err(WeightsError::InvalidQuantLayout(
                "NVFP4 input contains NaN or Inf".to_string(),
            ));
        }
    }
    let mut packed = Vec::with_capacity(data.len() / 2);
    let mut block_scales = Vec::with_capacity(data.len() / NVFP4_GROUP_SIZE);
    for block in data.chunks_exact(NVFP4_GROUP_SIZE) {
        let amax_block = block.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let raw_scale = if amax_block > 0.0 {
            amax_block / (FP4_E2M1_MAX * global_scale)
        } else {
            0.0
        };
        let scale_byte = f32_to_fp8_e4m3(raw_scale);
        block_scales.push(scale_byte);
        let eff_scale = fp8_e4m3_to_f32(scale_byte) * global_scale;
        let inv_scale = if eff_scale > 0.0 { 1.0 / eff_scale } else { 0.0 };
        for pair in block.chunks_exact(2) {
            let lo = f32_to_e2m1_nibble(pair[0] * inv_scale);
            let hi = f32_to_e2m1_nibble(pair[1] * inv_scale);
            packed.push((hi << 4) | (lo & 0x0F));
        }
    }
    Ok(Nvfp4Quantized {
        packed,
        block_scales,
        global_scale,
        rows,
        cols,
    })
}

pub fn quantize_f32_to_nvfp4_with_global(
    data: &[f32],
    rows: usize,
    cols: usize,
    global_scale: f32,
) -> Result<Nvfp4Quantized, WeightsError> {
    quantize_f32_inner(data, rows, cols, global_scale)
}

pub fn quantize_bf16_to_nvfp4_with_global(
    data: &[bf16],
    rows: usize,
    cols: usize,
    global_scale: f32,
) -> Result<Nvfp4Quantized, WeightsError> {
    let f32_data: Vec<f32> = data.iter().map(|v| v.to_f32()).collect();
    quantize_f32_inner(&f32_data, rows, cols, global_scale)
}

pub fn quantize_f32_to_nvfp4(
    data: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Nvfp4Quantized, WeightsError> {
    check_nvfp4_shape(rows, cols, data.len())?;
    let mut amax_global = 0.0f32;
    for &v in data {
        if !v.is_finite() {
            return Err(WeightsError::InvalidQuantLayout(
                "NVFP4 input contains NaN or Inf".to_string(),
            ));
        }
        amax_global = amax_global.max(v.abs());
    }
    let global_scale = if amax_global > 0.0 {
        amax_global / (FP4_E2M1_MAX * FP8_E4M3_MAX)
    } else {
        1.0
    };
    quantize_f32_inner(data, rows, cols, global_scale)
}

pub fn quantize_bf16_to_nvfp4(
    data: &[bf16],
    rows: usize,
    cols: usize,
) -> Result<Nvfp4Quantized, WeightsError> {
    let f32_data: Vec<f32> = data.iter().map(|v| v.to_f32()).collect();
    quantize_f32_to_nvfp4(&f32_data, rows, cols)
}

pub fn expert_global_scales(amax: &[f32], denominator: f32) -> Result<Vec<f32>, WeightsError> {
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(WeightsError::InvalidQuantLayout(format!(
            "NVFP4 outer scale denominator must be finite and positive, got {denominator}"
        )));
    }
    Ok(amax.iter().map(|&a| a / denominator).collect())
}

fn check_nvfp4_buffers(
    packed: &[u8],
    block_scales: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(), WeightsError> {
    if cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_SIZE) {
        return Err(WeightsError::InvalidQuantLayout(format!(
            "NVFP4 cols ({cols}) must be a positive multiple of {NVFP4_GROUP_SIZE}"
        )));
    }
    let elems = rows.checked_mul(cols).ok_or_else(|| {
        WeightsError::InvalidQuantLayout("NVFP4 rows * cols overflows usize".to_string())
    })?;
    if packed.len() != elems / 2 {
        return Err(WeightsError::ShapeMismatch(format!(
            "packed length {} does not match {rows}x{cols} ({} bytes)",
            packed.len(),
            elems / 2
        )));
    }
    if block_scales.len() != elems / NVFP4_GROUP_SIZE {
        return Err(WeightsError::ShapeMismatch(format!(
            "block scale length {} does not match {rows}x{cols} ({} bytes)",
            block_scales.len(),
            elems / NVFP4_GROUP_SIZE
        )));
    }
    Ok(())
}

fn dequantize_block_row(
    packed_row: &[u8],
    scales_row: &[u8],
    global_scale: f32,
    out: &mut Vec<f32>,
) {
    for (byte, &scale_byte) in packed_row.chunks_exact(NVFP4_GROUP_SIZE / 2).zip(scales_row) {
        let eff = fp8_e4m3_to_f32(scale_byte) * global_scale;
        for &b in byte {
            out.push(e2m1_nibble_to_f32(b & 0x0F) * eff);
            out.push(e2m1_nibble_to_f32((b >> 4) & 0x0F) * eff);
        }
    }
}

pub fn dequantize_nvfp4(
    packed: &[u8],
    block_scales: &[u8],
    global_scale: f32,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, WeightsError> {
    check_nvfp4_buffers(packed, block_scales, rows, cols)?;
    if !global_scale.is_finite() || global_scale < 0.0 {
        return Err(WeightsError::InvalidQuantLayout(format!(
            "NVFP4 global scale must be finite and non-negative, got {global_scale}"
        )));
    }
    let packed_per_row = cols / 2;
    let scales_per_row = cols / NVFP4_GROUP_SIZE;
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        dequantize_block_row(
            &packed[r * packed_per_row..(r + 1) * packed_per_row],
            &block_scales[r * scales_per_row..(r + 1) * scales_per_row],
            global_scale,
            &mut out,
        );
    }
    Ok(out)
}

pub fn dequantize_nvfp4_with_row_scales(
    packed: &[u8],
    block_scales: &[u8],
    row_scales: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, WeightsError> {
    check_nvfp4_buffers(packed, block_scales, rows, cols)?;
    if row_scales.len() != rows {
        return Err(WeightsError::ShapeMismatch(format!(
            "row scale length {} does not match rows ({rows})",
            row_scales.len()
        )));
    }
    let packed_per_row = cols / 2;
    let scales_per_row = cols / NVFP4_GROUP_SIZE;
    let mut out = Vec::with_capacity(rows * cols);
    for (r, &global) in row_scales.iter().enumerate() {
        if !global.is_finite() || global < 0.0 {
            return Err(WeightsError::InvalidQuantLayout(format!(
                "NVFP4 row {r} global scale must be finite and non-negative, got {global}"
            )));
        }
        dequantize_block_row(
            &packed[r * packed_per_row..(r + 1) * packed_per_row],
            &block_scales[r * scales_per_row..(r + 1) * scales_per_row],
            global,
            &mut out,
        );
    }
    Ok(out)
}

pub fn dequantize_nvfp4_experts(
    packed: &[u8],
    block_scales: &[u8],
    expert_globals: &[f32],
    experts: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, WeightsError> {
    if expert_globals.len() != experts {
        return Err(WeightsError::ShapeMismatch(format!(
            "expert global count {} does not match experts ({experts})",
            expert_globals.len()
        )));
    }
    let packed_per_expert = rows.checked_mul(cols / 2).ok_or_else(|| {
        WeightsError::InvalidQuantLayout("NVFP4 expert packed size overflow".to_string())
    })?;
    let scales_per_expert = rows.checked_mul(cols / NVFP4_GROUP_SIZE).ok_or_else(|| {
        WeightsError::InvalidQuantLayout("NVFP4 expert scale size overflow".to_string())
    })?;
    if packed.len() != experts * packed_per_expert || block_scales.len() != experts * scales_per_expert
    {
        return Err(WeightsError::ShapeMismatch(format!(
            "expert buffers do not match [{experts}, {rows}, {cols}] layout"
        )));
    }
    let mut out = Vec::with_capacity(experts * rows * cols);
    for (e, &global) in expert_globals.iter().enumerate() {
        let mut part = dequantize_nvfp4(
            &packed[e * packed_per_expert..(e + 1) * packed_per_expert],
            &block_scales[e * scales_per_expert..(e + 1) * scales_per_expert],
            global,
            rows,
            cols,
        )?;
        out.append(&mut part);
    }
    Ok(out)
}

pub fn dequantize_nvfp4_to_bf16(
    packed: &[u8],
    block_scales: &[u8],
    global_scale: f32,
    rows: usize,
    cols: usize,
) -> Result<Vec<bf16>, WeightsError> {
    Ok(dequantize_nvfp4(packed, block_scales, global_scale, rows, cols)?
        .into_iter()
        .map(bf16::from_f32)
        .collect())
}

fn check_mxfp8_shape(rows: usize, cols: usize, elems: usize) -> Result<(), WeightsError> {
    if cols == 0 || !cols.is_multiple_of(MXFP8_GROUP_SIZE) {
        return Err(WeightsError::InvalidQuantLayout(format!(
            "MXFP8 cols ({cols}) must be a positive multiple of {MXFP8_GROUP_SIZE}"
        )));
    }
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        WeightsError::InvalidQuantLayout("MXFP8 rows * cols overflows usize".to_string())
    })?;
    if elems != expected {
        return Err(WeightsError::ShapeMismatch(format!(
            "element count {elems} does not match {rows}x{cols} ({expected})"
        )));
    }
    Ok(())
}

pub fn dequantize_mxfp8(
    data: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, WeightsError> {
    check_mxfp8_shape(rows, cols, data.len())?;
    let scales_per_row = cols / MXFP8_GROUP_SIZE;
    if scales.len() != rows * scales_per_row {
        return Err(WeightsError::ShapeMismatch(format!(
            "MXFP8 scale length {} does not match {rows}x{cols} ({} bytes)",
            scales.len(),
            rows * scales_per_row
        )));
    }
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let row_scales = &scales[r * scales_per_row..(r + 1) * scales_per_row];
        for (block, &scale_byte) in row.chunks_exact(MXFP8_GROUP_SIZE).zip(row_scales) {
            let scale = ue8m0_to_f32(scale_byte);
            for &code in block {
                out.push(fp8_e4m3_to_f32(code) * scale);
            }
        }
    }
    Ok(out)
}

pub fn dequantize_mxfp8_experts(
    data: &[u8],
    scales: &[u8],
    experts: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, WeightsError> {
    check_mxfp8_shape(rows, cols, rows * cols)?;
    let data_per_expert = rows * cols;
    let scales_per_expert = rows * (cols / MXFP8_GROUP_SIZE);
    if data.len() != experts * data_per_expert || scales.len() != experts * scales_per_expert {
        return Err(WeightsError::ShapeMismatch(format!(
            "MXFP8 expert buffers do not match [{experts}, {rows}, {cols}] layout"
        )));
    }
    let mut out = Vec::with_capacity(experts * data_per_expert);
    for e in 0..experts {
        let mut part = dequantize_mxfp8(
            &data[e * data_per_expert..(e + 1) * data_per_expert],
            &scales[e * scales_per_expert..(e + 1) * scales_per_expert],
            rows,
            cols,
        )?;
        out.append(&mut part);
    }
    Ok(out)
}

pub fn quantize_f32_to_mxfp8(
    data: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>), WeightsError> {
    check_mxfp8_shape(rows, cols, data.len())?;
    for &v in data {
        if !v.is_finite() {
            return Err(WeightsError::InvalidQuantLayout(
                "MXFP8 input contains NaN or Inf".to_string(),
            ));
        }
    }
    let mut codes = Vec::with_capacity(data.len());
    let mut scales = Vec::with_capacity(data.len() / MXFP8_GROUP_SIZE);
    for block in data.chunks_exact(MXFP8_GROUP_SIZE) {
        let amax = block.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        if amax == 0.0 {
            scales.push(127);
            codes.extend(std::iter::repeat_n(0u8, MXFP8_GROUP_SIZE));
            continue;
        }
        let mut exp = (amax / FP8_E4M3_MAX).log2().ceil() as i32;
        exp = exp.clamp(-127, 127);
        scales.push((exp + 127) as u8);
        let scale = f32::exp2(exp as f32);
        for &v in block {
            codes.push(f32_to_fp8_e4m3(v / scale));
        }
    }
    let _ = (rows, cols);
    Ok((codes, scales))
}

pub fn quantize_bf16_to_mxfp8(
    data: &[bf16],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>), WeightsError> {
    let f32_data: Vec<f32> = data.iter().map(|v| v.to_f32()).collect();
    quantize_f32_to_mxfp8(&f32_data, rows, cols)
}

pub fn swizzle_nvfp4_scales_128x4(
    scales: &[u8],
    rows: usize,
    scale_cols: usize,
) -> Result<Vec<u8>, WeightsError> {
    Ok(qwen4_weights::swizzle_nvfp4_scales_128x4(scales, rows, scale_cols)?)
}

pub fn unswizzle_nvfp4_scales_128x4(
    swizzled: &[u8],
    rows: usize,
    scale_cols: usize,
) -> Result<Vec<u8>, WeightsError> {
    Ok(qwen4_weights::unswizzle_nvfp4_scales_128x4(swizzled, rows, scale_cols)?)
}

pub fn bf16_bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>, WeightsError> {
    if !bytes.len().is_multiple_of(2) {
        return Err(WeightsError::ShapeMismatch(format!(
            "BF16 byte length {} is odd",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect())
}

pub fn f32_slice_to_bf16_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 2);
    for &v in data {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16s(values: &[f32]) -> Vec<bf16> {
        values.iter().map(|&v| bf16::from_f32(v)).collect()
    }

    #[test]
    fn e2m1_lut_and_ties_are_exact() {
        let expected = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for code in 0..8u8 {
            assert_eq!(e2m1_nibble_to_f32(code), expected[code as usize], "code {code}");
            assert_eq!(e2m1_nibble_to_f32(code | 0x08), -expected[code as usize]);
        }
        assert_eq!(f32_to_e2m1_nibble(0.25), 0);
        assert_eq!(f32_to_e2m1_nibble(0.75), 2);
        assert_eq!(f32_to_e2m1_nibble(1.25), 2);
        assert_eq!(f32_to_e2m1_nibble(1.75), 4);
        assert_eq!(f32_to_e2m1_nibble(2.5), 4);
        assert_eq!(f32_to_e2m1_nibble(3.5), 6);
        assert_eq!(f32_to_e2m1_nibble(5.0), 6);
        assert_eq!(f32_to_e2m1_nibble(99.0), 7);
        assert_eq!(f32_to_e2m1_nibble(-0.75), 0x0A);
        assert_eq!(f32_to_e2m1_nibble(f32::NAN), 0);
    }

    #[test]
    fn fp8_and_ue8m0_primitives_are_exact() {
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x40), 2.0);
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(fp8_e4m3_to_f32(0xBE), -1.75);
        assert_eq!(fp8_e4m3_to_f32(0xC0), -2.0);
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
        assert!(fp8_e4m3_to_f32(0xFF).is_nan());
        assert_eq!(f32_to_fp8_e4m3(1.0), 0x38);
        assert_eq!(f32_to_fp8_e4m3(448.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3(-1000.0), 0xFE);
        assert_eq!(f32_to_fp8_e4m3(f32::NAN), 0x7F);
        assert_eq!(f32_to_fp8_e4m3(1.0 / 512.0), 0x01);

        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(ue8m0_to_f32(126), 0.5);
        assert_eq!(ue8m0_to_f32(0), f32::exp2(-127.0));
        assert_eq!(ue8m0_to_f32(254), f32::exp2(127.0));
        assert!(ue8m0_to_f32(0xFF).is_nan());
        assert_eq!(f32_to_ue8m0(1.0), 127);
        assert_eq!(f32_to_ue8m0(2.0), 128);
        assert_eq!(f32_to_ue8m0(0.0), 0xFF);
    }

    const HAND_PACKED: [u8; 8] = [0x17, 0x3A, 0xC4, 0xD5, 0xE6, 0x20, 0xB0, 0xFA];

    #[test]
    fn nvfp4_dequant_hand_block_is_exact() {
        let out = dequantize_nvfp4(&HAND_PACKED, &[0x38], 0.5, 1, 16).unwrap();
        let expected = [
            3.0f32, 0.25, -0.5, 0.75, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 0.0, 0.5, 0.0, -0.75,
            -0.5, -3.0,
        ];
        assert_eq!(out, expected);
        assert!(dequantize_nvfp4(&HAND_PACKED, &[0x38], 1.0, 1, 15).is_err());
        assert!(dequantize_nvfp4(&HAND_PACKED[..7], &[0x38], 1.0, 1, 16).is_err());
        assert!(dequantize_nvfp4(&HAND_PACKED, &[0x38], -1.0, 1, 16).is_err());
    }

    #[test]
    fn nvfp4_quantize_representable_roundtrip_is_bit_exact() {
        let values = [
            6.0f32, 0.5, -1.0, 1.5, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 0.0, 1.0, 0.0, -1.5, -1.0,
            -6.0,
        ];
        let q = quantize_bf16_to_nvfp4_with_global(&bf16s(&values), 1, 16, 1.0).unwrap();
        assert_eq!(q.packed, HAND_PACKED);
        assert_eq!(q.block_scales, vec![0x38]);
        assert_eq!(q.dequantize_f32(), values);
        let globals = expert_global_scales(&[1344.0, 5376.0], NVFP4_OUTER_SCALE_DIVISOR).unwrap();
        assert_eq!(globals, vec![0.5, 2.0]);
        assert!(expert_global_scales(&[1.0], 0.0).is_err());
    }

    #[test]
    fn nvfp4_default_quantize_bounds_error_and_experts_dequant() {
        let mut data = Vec::with_capacity(4 * 64);
        let mut state = 0x1234_5678u32;
        for _ in 0..(4 * 64) {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = (state >> 8) as f32 / (1u32 << 24) as f32;
            data.push(u * 2.0 - 1.0);
        }
        let q = quantize_bf16_to_nvfp4(&bf16s(&data), 4, 64).unwrap();
        let back = q.dequantize_f32();
        let mut max_err = 0.0f32;
        let mut sum_err = 0.0f32;
        for (a, b) in data.iter().zip(&back) {
            max_err = max_err.max((a - b).abs());
            sum_err += (a - b).abs();
        }
        assert!(max_err < 0.35, "max err {max_err}");
        assert!((sum_err / data.len() as f32) < 0.08, "mean err {}", sum_err / data.len() as f32);
        let mut packed = HAND_PACKED.to_vec();
        packed.extend([0x11u8; 8]);
        let out = dequantize_nvfp4_experts(&packed, &[0x38, 0x30], &[0.5, 2.0], 2, 1, 16).unwrap();
        assert_eq!(&out[16..], &[0.5f32; 16]);
        assert_eq!(out[0], 3.0);
        assert!(quantize_bf16_to_nvfp4(&bf16s(&[0.0; 10]), 1, 10).is_err());
        assert!(quantize_f32_to_nvfp4(&[f32::NAN; 16], 1, 16).is_err());
        assert!(quantize_f32_to_nvfp4_with_global(&[0.0; 16], 1, 16, 0.0).is_err());
    }

    #[test]
    fn mxfp8_dequant_and_quantize_are_exact_where_representable() {
        let mut data = vec![0x38u8; 32];
        data.extend(vec![0x38u8; 32]);
        let out = dequantize_mxfp8(&data, &[127, 128], 1, 64).unwrap();
        assert_eq!(&out[..32], &[1.0f32; 32]);
        assert_eq!(&out[32..], &[2.0f32; 32]);
        let (codes, scales) = quantize_f32_to_mxfp8(&[4.0f32; 32], 1, 32).unwrap();
        assert_eq!(scales, vec![121]);
        assert_eq!(codes, vec![0x78u8; 32]);
        assert_eq!(dequantize_mxfp8(&codes, &scales, 1, 32).unwrap(), vec![4.0f32; 32]);
        let out2 = dequantize_mxfp8_experts(&data, &[127, 128], 1, 1, 64).unwrap();
        assert_eq!(out2, out);
        assert!(dequantize_mxfp8(&data, &[127], 1, 64).is_err());
        assert!(quantize_f32_to_mxfp8(&[0.0f32; 16], 1, 16).is_err());
        assert_eq!(bf16_bytes_to_f32(&f32_slice_to_bf16_bytes(&[1.5, -2.0])).unwrap(), vec![1.5, -2.0]);
        assert!(bf16_bytes_to_f32(&[1u8]).is_err());
    }

    #[test]
    fn swizzle_128x4_lane_layout_and_roundtrip() {
        let (rows, cols) = (128usize, 4usize);
        let scales: Vec<u8> = (0..rows * cols).map(|i| ((i * 37 + 11) % 251 + 1) as u8).collect();
        let sw = swizzle_nvfp4_scales_128x4(&scales, rows, cols).unwrap();
        assert_eq!(sw.len(), 512);
        for sub in 0..4 {
            for c in 0..4 {
                assert_eq!(sw[sub * 4 + c], scales[sub * 32 * cols + c]);
                assert_eq!(sw[31 * 16 + sub * 4 + c], scales[(sub * 32 + 31) * cols + c]);
            }
        }
        assert_eq!(unswizzle_nvfp4_scales_128x4(&sw, rows, cols).unwrap(), scales);
        let (r2, c2) = (130usize, 5usize);
        let s2: Vec<u8> = (0..r2 * c2).map(|i| ((i * 19 + 5) % 251 + 1) as u8).collect();
        let sw2 = swizzle_nvfp4_scales_128x4(&s2, r2, c2).unwrap();
        assert_eq!(sw2.len(), 256 * 8);
        assert_eq!(sw2.iter().filter(|&&b| b != 0).count(), r2 * c2);
        assert_eq!(unswizzle_nvfp4_scales_128x4(&sw2, r2, c2).unwrap(), s2);
        assert!(swizzle_nvfp4_scales_128x4(&[1u8; 3], 2, 2).is_err());
    }
}
