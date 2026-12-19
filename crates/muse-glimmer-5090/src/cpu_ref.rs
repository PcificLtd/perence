#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub fn apply_output_multiplier_and_softcap(logit: f32, output_multiplier: f32, softcap: f32) -> f32 {
    let scaled = logit * output_multiplier;
    if softcap <= 0.0 {
        scaled
    } else {
        softcap * (scaled / softcap).tanh()
    }
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
    let inv = (mean_sq + eps).sqrt().recip();
    if weight.is_empty() {
        x.iter().map(|&v| v * inv).collect()
    } else {
        x.iter()
            .zip(weight.iter())
            .map(|(&v, &w)| v * inv * w)
            .collect()
    }
}

pub fn centered_rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
    let inv = (mean_sq + eps).sqrt().recip();
    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| v * inv * (1.0 + w))
        .collect()
}

pub fn rope_apply_inplace(vec: &mut [f32], pos: usize, rope_theta: f32) {
    if rope_theta <= 0.0 {
        return;
    }
    let dim = vec.len();
    let half = dim / 2;
    let p = pos as f64;
    let theta = rope_theta as f64;
    for i in 0..half {
        let freq = 1.0 / theta.powf((2 * i) as f64 / dim as f64);
        let angle = p * freq;
        let (sin_a, cos_a) = (angle.sin() as f32, angle.cos() as f32);
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * cos_a - x1 * sin_a;
        vec[i + half] = x1 * cos_a + x0 * sin_a;
    }
}

pub fn dflash2_dynamic_conv2(
    prev: &[f32],
    curr: &[f32],
    k_prev: &[f32],
    k_curr: &[f32],
    group_size: usize,
) -> Vec<f32> {
    let n = curr.len();
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let g = i / group_size;
        out[i] = k_prev[g] * prev[i] + k_curr[g] * curr[i];
    }
    out
}

pub fn dflash2_transition_score(
    h_proj: &[f32],
    pred_codebook_row: &[f32],
    succ_codebook_row: &[f32],
) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..h_proj.len() {
        acc += h_proj[i] * pred_codebook_row[i] * succ_codebook_row[i];
    }
    acc
}

pub fn nvfp4_matvec_ref(
    w_packed: &[u8],
    scales_fp8: &[u8],
    scale2: f32,
    x: &[f32],
    n_out: usize,
    k_in: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; n_out];
    let k_bytes = k_in / 2;
    let k_groups = k_in / 16;
    for (n, yn) in y.iter_mut().enumerate().take(n_out) {
        let row_w = &w_packed[n * k_bytes..(n + 1) * k_bytes];
        let row_s = &scales_fp8[n * k_groups..(n + 1) * k_groups];
        let mut acc = 0.0f32;
        for (g, &rs) in row_s.iter().enumerate().take(k_groups) {
            let s = crate::mgbin_format::fp8_e4m3_to_f32(rs) * scale2;
            let base_k = g * 16;
            let base_b = g * 8;
            for b in 0..8 {
                let byte = row_w[base_b + b];
                let w0 = crate::mgbin_format::e2m1_nibble_to_f32(byte & 0x0F) * s;
                let w1 = crate::mgbin_format::e2m1_nibble_to_f32(byte >> 4) * s;
                acc += w0 * x[base_k + b * 2] + w1 * x[base_k + b * 2 + 1];
            }
        }
        *yn = acc;
    }
    y
}
