use half::bf16;

use crate::WeightsError;

pub const NVFP4_GROUP_SIZE: usize = 16;
pub const MXFP4_GROUP_SIZE: usize = 32;
pub const FP8_BLOCK_SIZE: usize = 32;
pub const FP4_E2M1_MAX: f32 = 6.0;
pub const FP8_E4M3_MAX: f32 = 448.0;
pub const NVFP4_OUTER_SCALE_DIVISOR: f32 = FP4_E2M1_MAX * FP8_E4M3_MAX;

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
        return sign;
    }
    if abs >= FP8_E4M3_MAX {
        return sign | 0x7E;
    }
    let mut lo = 0usize;
    let mut hi = 126usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if FP8_E4M3_POS_TABLE[mid] < abs {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let upper = lo;
    if upper == 0 {
        return sign;
    }
    let lower = upper - 1;
    let d_lo = abs - FP8_E4M3_POS_TABLE[lower];
    let d_hi = FP8_E4M3_POS_TABLE[upper] - abs;
    let best = if d_lo < d_hi {
        lower
    } else if d_hi < d_lo {
        upper
    } else if (lower & 1) == 0 {
        lower
    } else {
        upper
    };
    sign | (best as u8)
}

#[inline]
pub fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        0.0
    } else if e == 255 {
        f32::NAN
    } else {
        f32::from_bits((u32::from(e)) << 23)
    }
}

#[inline]
pub fn f32_to_ue8m0_ceil(val: f32) -> u8 {
    if val <= 0.0 || !val.is_finite() {
        return 0;
    }
    let bits = val.to_bits();
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x7F_FFFF;
    let round_up = u32::from(mant != 0 && (exp != 0 || mant > 0x40_0000));
    (exp + round_up).min(254) as u8
}

#[derive(Debug, Clone)]
pub struct Nvfp4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
    pub scales: Vec<u8>,
    pub tensor_scale: f32,
}

pub fn convert_mxfp4_to_nvfp4(
    mxfp4_data: &[u8],
    mxfp4_scales: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Nvfp4Matrix, WeightsError> {
    if !cols.is_multiple_of(MXFP4_GROUP_SIZE) {
        return Err(WeightsError::InvalidTensor {
            name: "mxfp4".into(),
            reason: format!("cols {cols} must be a multiple of {MXFP4_GROUP_SIZE}"),
        });
    }
    let expected_data = rows * (cols / 2);
    let expected_scales = rows * (cols / MXFP4_GROUP_SIZE);
    if mxfp4_data.len() != expected_data || mxfp4_scales.len() != expected_scales {
        return Err(WeightsError::InvalidTensor {
            name: "mxfp4".into(),
            reason: format!(
                "size mismatch: data={} (want {expected_data}), scales={} (want {expected_scales})",
                mxfp4_data.len(),
                mxfp4_scales.len()
            ),
        });
    }

    let max_e = mxfp4_scales
        .iter()
        .copied()
        .filter(|&e| e != 255)
        .max()
        .unwrap_or(0);

    let (tensor_scale, inv_tensor_scale) = if max_e == 0 {
        (1.0f32, 1.0f32)
    } else {
        let max_s = ue8m0_to_f32(max_e);
        let ts = max_s / 256.0;
        (ts, 1.0 / ts)
    };

    let mut nvfp4_scales = Vec::with_capacity(expected_scales * 2);
    for &e in mxfp4_scales {
        let s = if e == 0 || e == 255 {
            0u8
        } else {
            f32_to_fp8_e4m3(ue8m0_to_f32(e) * inv_tensor_scale)
        };
        nvfp4_scales.push(s);
        nvfp4_scales.push(s);
    }

    Ok(Nvfp4Matrix {
        rows,
        cols,
        data: mxfp4_data.to_vec(),
        scales: nvfp4_scales,
        tensor_scale,
    })
}

pub fn dequantize_mxfp4_to_f32(
    mxfp4_data: &[u8],
    mxfp4_scales: &[u8],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    let blocks_per_row = cols / MXFP4_GROUP_SIZE;
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let sc = ue8m0_to_f32(mxfp4_scales[r * blocks_per_row + b]);
            let base = r * cols + b * MXFP4_GROUP_SIZE;
            let byte_base = base / 2;
            for i in 0..(MXFP4_GROUP_SIZE / 2) {
                let packed = mxfp4_data[byte_base + i];
                out[base + 2 * i] = e2m1_nibble_to_f32(packed & 0x0F) * sc;
                out[base + 2 * i + 1] = e2m1_nibble_to_f32(packed >> 4) * sc;
            }
        }
    }
    out
}

pub fn quantize_f32_to_nvfp4(
    src: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Nvfp4Matrix, WeightsError> {
    if !cols.is_multiple_of(NVFP4_GROUP_SIZE) {
        return Err(WeightsError::InvalidTensor {
            name: "nvfp4".into(),
            reason: format!("cols {cols} must be a multiple of {NVFP4_GROUP_SIZE}"),
        });
    }
    if src.len() != rows * cols {
        return Err(WeightsError::InvalidTensor {
            name: "nvfp4".into(),
            reason: format!("len {} != rows*cols {}", src.len(), rows * cols),
        });
    }

    let mut global_amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > global_amax {
            global_amax = a;
        }
    }
    let tensor_scale = if global_amax == 0.0 {
        1.0
    } else {
        global_amax / NVFP4_OUTER_SCALE_DIVISOR
    };
    let blocks_per_row = cols / NVFP4_GROUP_SIZE;
    let mut data = vec![0u8; rows * (cols / 2)];
    let mut scales = vec![0u8; rows * blocks_per_row];

    for r in 0..rows {
        for b in 0..blocks_per_row {
            let base = r * cols + b * NVFP4_GROUP_SIZE;
            let mut b_amax = 0.0f32;
            for i in 0..NVFP4_GROUP_SIZE {
                let a = src[base + i].abs();
                if a > b_amax {
                    b_amax = a;
                }
            }
            let sc_f32 = if b_amax == 0.0 {
                0.0
            } else {
                b_amax / (FP4_E2M1_MAX * tensor_scale)
            };
            let sc_fp8 = f32_to_fp8_e4m3(sc_f32);
            scales[r * blocks_per_row + b] = sc_fp8;
            let eff_scale = fp8_e4m3_to_f32(sc_fp8) * tensor_scale;
            let inv_eff = if eff_scale == 0.0 {
                0.0
            } else {
                1.0 / eff_scale
            };

            let byte_base = base / 2;
            for i in 0..(NVFP4_GROUP_SIZE / 2) {
                let lo = f32_to_e2m1_nibble(src[base + 2 * i] * inv_eff);
                let hi = f32_to_e2m1_nibble(src[base + 2 * i + 1] * inv_eff);
                data[byte_base + i] = (lo & 0x0F) | ((hi & 0x0F) << 4);
            }
        }
    }

    Ok(Nvfp4Matrix {
        rows,
        cols,
        data,
        scales,
        tensor_scale,
    })
}

pub fn quantize_bf16_bytes_to_nvfp4(
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Nvfp4Matrix, WeightsError> {
    if !cols.is_multiple_of(NVFP4_GROUP_SIZE) {
        return Err(WeightsError::InvalidTensor {
            name: "nvfp4".into(),
            reason: format!("cols {cols} must be a multiple of {NVFP4_GROUP_SIZE}"),
        });
    }
    if bf16_bytes.len() != rows * cols * 2 {
        return Err(WeightsError::InvalidTensor {
            name: "bf16".into(),
            reason: format!("bf16 bytes {} != {}", bf16_bytes.len(), rows * cols * 2),
        });
    }
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(rows.max(1));

    let rows_per_t = rows.div_ceil(nthreads);
    let global_amax = std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(nthreads);
        for t in 0..nthreads {
            let r0 = t * rows_per_t;
            let r1 = (r0 + rows_per_t).min(rows);
            if r0 >= r1 {
                continue;
            }
            let slice = &bf16_bytes[r0 * cols * 2..r1 * cols * 2];
            hs.push(s.spawn(move || {
                let mut amax = 0.0f32;
                for &c in slice.as_chunks::<2>().0 {
                    let v = bf16::from_bits(u16::from_le_bytes(c))
                        .to_f32()
                        .abs();
                    if v > amax {
                        amax = v;
                    }
                }
                amax
            }));
        }
        let mut g = 0.0f32;
        for h in hs {
            g = g.max(h.join().unwrap_or(0.0));
        }
        g
    });

    let tensor_scale = if global_amax == 0.0 {
        1.0
    } else {
        global_amax / NVFP4_OUTER_SCALE_DIVISOR
    };
    let blocks_per_row = cols / NVFP4_GROUP_SIZE;
    let mut data = vec![0u8; rows * (cols / 2)];
    let mut scales = vec![0u8; rows * blocks_per_row];

    std::thread::scope(|s| {
        let data_chunks = data.chunks_mut(rows_per_t * (cols / 2));
        let scale_chunks = scales.chunks_mut(rows_per_t * blocks_per_row);
        for (t, (dc, sc_out)) in data_chunks.zip(scale_chunks).enumerate() {
            let r0 = t * rows_per_t;
            let r1 = (r0 + rows_per_t).min(rows);
            let local_rows = r1 - r0;
            let src_slice = &bf16_bytes[r0 * cols * 2..r1 * cols * 2];
            s.spawn(move || {
                let mut blk = [0.0f32; NVFP4_GROUP_SIZE];
                for r in 0..local_rows {
                    for b in 0..blocks_per_row {
                        let base = r * cols + b * NVFP4_GROUP_SIZE;
                        let mut b_amax = 0.0f32;
                        for (i, slot) in blk.iter_mut().enumerate() {
                            let off = (base + i) * 2;
                            let v = bf16::from_bits(u16::from_le_bytes([
                                src_slice[off],
                                src_slice[off + 1],
                            ]))
                            .to_f32();
                            *slot = v;
                            let a = v.abs();
                            if a > b_amax {
                                b_amax = a;
                            }
                        }
                        let sc_f32 = if b_amax == 0.0 {
                            0.0
                        } else {
                            b_amax / (FP4_E2M1_MAX * tensor_scale)
                        };
                        let sc_fp8 = f32_to_fp8_e4m3(sc_f32);
                        sc_out[r * blocks_per_row + b] = sc_fp8;
                        let eff_scale = fp8_e4m3_to_f32(sc_fp8) * tensor_scale;
                        let inv_eff = if eff_scale == 0.0 {
                            0.0
                        } else {
                            1.0 / eff_scale
                        };
                        let byte_base = base / 2;
                        for i in 0..(NVFP4_GROUP_SIZE / 2) {
                            let lo = f32_to_e2m1_nibble(blk[2 * i] * inv_eff);
                            let hi = f32_to_e2m1_nibble(blk[2 * i + 1] * inv_eff);
                            dc[byte_base + i] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                        }
                    }
                }
            });
        }
    });

    Ok(Nvfp4Matrix {
        rows,
        cols,
        data,
        scales,
        tensor_scale,
    })
}

pub fn dequantize_nvfp4_to_f32(mat: &Nvfp4Matrix) -> Vec<f32> {
    let mut out = vec![0.0f32; mat.rows * mat.cols];
    let blocks_per_row = mat.cols / NVFP4_GROUP_SIZE;
    for r in 0..mat.rows {
        for b in 0..blocks_per_row {
            let sc = fp8_e4m3_to_f32(mat.scales[r * blocks_per_row + b]) * mat.tensor_scale;
            let base = r * mat.cols + b * NVFP4_GROUP_SIZE;
            let byte_base = base / 2;
            for i in 0..(NVFP4_GROUP_SIZE / 2) {
                let packed = mat.data[byte_base + i];
                out[base + 2 * i] = e2m1_nibble_to_f32(packed & 0x0F) * sc;
                out[base + 2 * i + 1] = e2m1_nibble_to_f32(packed >> 4) * sc;
            }
        }
    }
    out
}

pub fn quantize_bf16_bytes_to_fp8_block32(
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<f32>), WeightsError> {
    if !cols.is_multiple_of(FP8_BLOCK_SIZE) || bf16_bytes.len() != rows * cols * 2 {
        return Err(WeightsError::InvalidTensor {
            name: "fp8_block32".into(),
            reason: format!("bad dims rows={rows} cols={cols} bytes={}", bf16_bytes.len()),
        });
    }
    let blocks_per_row = cols / FP8_BLOCK_SIZE;
    let mut data = vec![0u8; rows * cols];
    let mut scales = vec![0.0f32; rows * blocks_per_row];
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(rows.max(1));
    let rows_per_t = rows.div_ceil(nthreads);

    std::thread::scope(|s| {
        for (t, (dc, sc_out)) in data
            .chunks_mut(rows_per_t * cols)
            .zip(scales.chunks_mut(rows_per_t * blocks_per_row))
            .enumerate()
        {
            let r0 = t * rows_per_t;
            let r1 = (r0 + rows_per_t).min(rows);
            let local_rows = r1 - r0;
            let src_slice = &bf16_bytes[r0 * cols * 2..r1 * cols * 2];
            s.spawn(move || {
                let mut tmp = [0.0f32; FP8_BLOCK_SIZE];
                for r in 0..local_rows {
                    for b in 0..blocks_per_row {
                        let base = r * cols + b * FP8_BLOCK_SIZE;
                        let mut amax = 0.0f32;
                        for (i, slot) in tmp.iter_mut().enumerate() {
                            let off = (base + i) * 2;
                            let v = bf16::from_bits(u16::from_le_bytes([
                                src_slice[off],
                                src_slice[off + 1],
                            ]))
                            .to_f32();
                            *slot = v;
                            let a = v.abs();
                            if a > amax {
                                amax = a;
                            }
                        }
                        let sc = if amax == 0.0 { 0.0 } else { amax / FP8_E4M3_MAX };
                        sc_out[r * blocks_per_row + b] = sc;
                        let inv = if sc == 0.0 { 0.0 } else { 1.0 / sc };
                        for (i, &v) in tmp.iter().enumerate() {
                            dc[base + i] = f32_to_fp8_e4m3(v * inv);
                        }
                    }
                }
            });
        }
    });
    Ok((data, scales))
}

pub fn swizzle_nvfp4_scales_128x4(scales: &[u8], rows: usize, k_blocks: usize) -> Vec<u8> {
    let rows_pad = rows.div_ceil(128) * 128;
    let kb_pad = k_blocks.div_ceil(4) * 4;
    let k_tiles = kb_pad / 4;
    let mut dst = vec![0u8; rows_pad * kb_pad];
    for r in 0..rows {
        let r_tile = r / 128;
        let r_inner = r % 128;
        let r_sub = r_inner / 32;
        let r_lane = r_inner % 32;
        for kb in 0..k_blocks {
            let k_tile = kb / 4;
            let k_lane = kb % 4;
            let tile_idx = r_tile * k_tiles + k_tile;
            let dst_idx = tile_idx * 512 + r_lane * 16 + r_sub * 4 + k_lane;
            dst[dst_idx] = scales[r * k_blocks + kb];
        }
    }
    dst
}

pub fn transpose_w2_nvfp4_col_major(
    src_u8: &[u8],
    src_sc: &[u8],
    latent_dim: usize,
    inter_dim: usize,
) -> Result<(Vec<u8>, Vec<u8>), WeightsError> {
    if !latent_dim.is_multiple_of(NVFP4_GROUP_SIZE)
        || !inter_dim.is_multiple_of(NVFP4_GROUP_SIZE)
    {
        return Err(WeightsError::CorruptImage(format!(
            "W2 dims ({latent_dim}, {inter_dim}) must be multiples of {NVFP4_GROUP_SIZE}"
        )));
    }
    let src_row_u8 = inter_dim / 2;
    let src_row_sc = inter_dim / NVFP4_GROUP_SIZE;
    let dst_row_u8 = latent_dim / 2;
    let dst_row_sc = latent_dim / NVFP4_GROUP_SIZE;
    if src_u8.len() != latent_dim * src_row_u8 || src_sc.len() != latent_dim * src_row_sc {
        return Err(WeightsError::CorruptImage(format!(
            "W2 buffer length mismatch for ({latent_dim}, {inter_dim})"
        )));
    }
    let mut dst_u8 = vec![0u8; inter_dim * dst_row_u8];
    let mut dst_sc = vec![0u8; inter_dim * dst_row_sc];
    let mut tile = [0.0f32; NVFP4_GROUP_SIZE * NVFP4_GROUP_SIZE];

    for kblk in 0..src_row_sc {
        for rblk in 0..dst_row_sc {
            for r_in in 0..NVFP4_GROUP_SIZE {
                let row = rblk * NVFP4_GROUP_SIZE + r_in;
                let sc = fp8_e4m3_to_f32(src_sc[row * src_row_sc + kblk]);
                let row_off = row * src_row_u8 + kblk * (NVFP4_GROUP_SIZE / 2);
                for c_in in 0..NVFP4_GROUP_SIZE {
                    let byte = src_u8[row_off + (c_in >> 1)];
                    let nib = if (c_in & 1) != 0 {
                        byte >> 4
                    } else {
                        byte & 0x0F
                    };
                    tile[c_in * NVFP4_GROUP_SIZE + r_in] = e2m1_nibble_to_f32(nib) * sc;
                }
            }
            for c_out in 0..NVFP4_GROUP_SIZE {
                let col = kblk * NVFP4_GROUP_SIZE + c_out;
                let src_t = &tile[c_out * NVFP4_GROUP_SIZE..(c_out + 1) * NVFP4_GROUP_SIZE];
                let mut amax = 0.0f32;
                for &v in src_t {
                    let a = v.abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let sc_fp8 = if amax == 0.0 {
                    0u8
                } else {
                    f32_to_fp8_e4m3(amax * (1.0 / FP4_E2M1_MAX))
                };
                let eff = fp8_e4m3_to_f32(sc_fp8);
                let inv = if eff == 0.0 { 0.0 } else { 1.0 / eff };
                dst_sc[col * dst_row_sc + rblk] = sc_fp8;
                let dst_off = col * dst_row_u8 + rblk * (NVFP4_GROUP_SIZE / 2);
                for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                    let lo = f32_to_e2m1_nibble(src_t[pair * 2] * inv);
                    let hi = f32_to_e2m1_nibble(src_t[pair * 2 + 1] * inv);
                    dst_u8[dst_off + pair] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
            }
        }
    }
    Ok((dst_u8, dst_sc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxfp4_to_nvfp4_conversion_is_bit_exact() {
        let rows = 8;
        let cols = 64;
        let mut mxfp4_data = vec![0u8; rows * (cols / 2)];
        let mut mxfp4_scales = vec![0u8; rows * (cols / 32)];
        for (i, b) in mxfp4_data.iter_mut().enumerate() {
            let lo = (i as u8) & 0x0F;
            let hi = (i as u8).wrapping_mul(5).wrapping_add(3) & 0x0F;
            *b = lo | (hi << 4);
        }
        for (i, s) in mxfp4_scales.iter_mut().enumerate() {
            *s = (120 + (i % 13)) as u8;
        }

        let ref_f32 = dequantize_mxfp4_to_f32(&mxfp4_data, &mxfp4_scales, rows, cols);
        let nv = convert_mxfp4_to_nvfp4(&mxfp4_data, &mxfp4_scales, rows, cols).unwrap();
        let got_f32 = dequantize_nvfp4_to_f32(&nv);

        let mut max_err = 0.0f32;
        for (a, b) in ref_f32.iter().zip(got_f32.iter()) {
            let e = (a - b).abs();
            if e > max_err {
                max_err = e;
            }
        }
        assert_eq!(max_err, 0.0, "MXFP4->NVFP4 must be mathematically exact");
    }

    #[test]
    fn nvfp4_roundtrip_accuracy_high_cosine_on_gaussian_like_weights() {
        let rows = 16;
        let cols = 128;
        let mut src = Vec::with_capacity(rows * cols);
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..(rows * cols) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((state >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
            src.push(u * 0.25);
        }
        let nv = quantize_f32_to_nvfp4(&src, rows, cols).unwrap();
        let rec = dequantize_nvfp4_to_f32(&nv);
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in src.iter().zip(rec.iter()) {
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.992, "expected NVFP4 cosine > 0.992, got {cos}");
    }

    #[test]
    fn swizzle_128x4_is_bijective_on_aligned_shape() {
        let rows = 128;
        let kb = 8;
        let src: Vec<u8> = (0..(rows * kb)).map(|i| (i % 251) as u8).collect();
        let swz = swizzle_nvfp4_scales_128x4(&src, rows, kb);
        assert_eq!(swz.len(), rows * kb);
        let sum_src: u64 = src.iter().map(|&x| u64::from(x)).sum();
        let sum_swz: u64 = swz.iter().map(|&x| u64::from(x)).sum();
        assert_eq!(sum_src, sum_swz);
        assert_eq!(swz[512 + 16 + 4 + 1], src[33 * kb + 5]);
    }

    #[test]
    fn transpose_w2_nvfp4_col_major_matches_reference_values() {
        let latent = 32;
        let inter = 48;
        let mut src = Vec::with_capacity(latent * inter);
        let mut state: u64 = 0xfeed_face_cafe_babe;
        for _ in 0..(latent * inter) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((state >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
            src.push(u * 0.5);
        }
        let nv = quantize_f32_to_nvfp4(&src, latent, inter).unwrap();
        let ref_f32 = dequantize_nvfp4_to_f32(&nv);
        let (tr_u8, tr_sc) =
            transpose_w2_nvfp4_col_major(&nv.data, &nv.scales, latent, inter).unwrap();
        assert_eq!(tr_u8.len(), inter * (latent / 2));
        assert_eq!(tr_sc.len(), inter * (latent / NVFP4_GROUP_SIZE));
        let tr_mat = Nvfp4Matrix {
            rows: inter,
            cols: latent,
            data: tr_u8,
            scales: tr_sc,
            tensor_scale: nv.tensor_scale,
        };
        let got_f32 = dequantize_nvfp4_to_f32(&tr_mat);
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for c in 0..inter {
            for r in 0..latent {
                let a = ref_f32[r * inter + c];
                let b = got_f32[c * latent + r];
                dot += f64::from(a) * f64::from(b);
                na += f64::from(a) * f64::from(a);
                nb += f64::from(b) * f64::from(b);
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.98, "expected transposed W2 cosine > 0.98, got {cos}");
    }
}
