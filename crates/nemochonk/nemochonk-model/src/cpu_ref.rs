use half::bf16;

use nemochonk_core::{
    ACTIVATION_TANH_CLAMP_SCALE, MOE_ROUTED_SCALE, NORM_EPS, WIDE_RESIDUAL_MAX_FORGET,
};

#[inline]
pub fn bf16_round(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub fn clamped_relu2(x: f32) -> f32 {
    let c = bf16_round(ACTIVATION_TANH_CLAMP_SCALE * (x / ACTIVATION_TANH_CLAMP_SCALE).tanh());
    let r = c.max(0.0);
    r * r
}

pub fn wide_residual_read_rmsnorm(
    streams: &[Vec<f32>],
    read_logit: &[f32],
    norm_w: &[f32],
) -> Vec<f32> {
    let d = norm_w.len();
    let factors: Vec<f32> = read_logit.iter().map(|&l| bf16_round(sigmoid(l))).collect();
    let mut mix = vec![0.0f32; d];
    for c in 0..d {
        let mut acc = 0.0f32;
        for (s, &f) in factors.iter().enumerate() {
            acc += f * streams[s][c];
        }
        mix[c] = bf16_round(acc);
    }
    let ss: f32 = mix.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (ss / (d as f32) + NORM_EPS).sqrt();
    mix.iter()
        .zip(norm_w.iter())
        .map(|(&v, &w)| bf16_round(v * inv * w))
        .collect()
}

pub fn wide_residual_write(
    streams: &mut [Vec<f32>],
    update: &[f32],
    write_logit: &[f32],
    retention_logit: &[f32],
) {
    for s in 0..streams.len() {
        let w = 2.0 * sigmoid(write_logit[s]);
        let r = 1.0 - WIDE_RESIDUAL_MAX_FORGET * sigmoid(-retention_logit[s]);
        for (dst, &u) in streams[s].iter_mut().zip(update.iter()) {
            *dst = bf16_round(*dst * r + u * w);
        }
    }
}

pub fn route_normalized_sigmoid_topk(
    logits: &[f32],
    biases: &[f32],
    top_k: usize,
) -> (Vec<usize>, Vec<f32>) {
    let scores: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let mut ranked: Vec<(usize, f32)> = scores
        .iter()
        .zip(biases.iter())
        .enumerate()
        .map(|(i, (&s, &b))| (i, s + b))
        .collect();
    ranked.sort_by(|a, b| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    });
    let ids: Vec<usize> = ranked.iter().take(top_k).map(|&(i, _)| i).collect();
    let sum: f32 = ids.iter().map(|&i| scores[i]).sum();
    let inv = MOE_ROUTED_SCALE / (sum + 1e-20);
    let weights: Vec<f32> = ids.iter().map(|&i| scores[i] * inv).collect();
    (ids, weights)
}

pub fn gdp_single_head_step(
    state: &mut [f32],
    dims: (usize, usize),
    q: &[f32],
    k_hh: &[&[f32]],
    v_hh: &[&[f32]],
    decay_params: (f32, f32, f32),
    beta_raw: &[f32],
) -> Vec<f32> {
    let (dv, dk) = dims;
    let (decay_raw, a_log, dt_bias) = decay_params;
    let d_in = decay_raw + dt_bias;
    let sp = if d_in <= 20.0 {
        (1.0 + d_in.exp()).ln()
    } else {
        d_in
    };
    let g = (-a_log.exp() * sp).exp();
    for s in state.iter_mut() {
        *s *= g;
    }

    for r in 0..k_hh.len() {
        let knorm: f32 = (k_hh[r].iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
        let k_hat: Vec<f32> = k_hh[r].iter().map(|&x| x / knorm).collect();
        let beta = sigmoid(beta_raw[r]);
        for vi in 0..dv {
            let row = &mut state[vi * dk..(vi + 1) * dk];
            let mut pred = 0.0f32;
            for ki in 0..dk {
                pred += row[ki] * k_hat[ki];
            }
            let err = v_hh[r][vi] - pred;
            for ki in 0..dk {
                row[ki] += beta * err * k_hat[ki];
            }
        }
    }

    let qnorm: f32 = (q.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
    let q_scale = 1.0 / (dk as f32).sqrt();
    let q_hat: Vec<f32> = q.iter().map(|&x| (x / qnorm) * q_scale).collect();
    let mut out = vec![0.0f32; dv];
    for vi in 0..dv {
        let row = &state[vi * dk..(vi + 1) * dk];
        let mut acc = 0.0f32;
        for ki in 0..dk {
            acc += row[ki] * q_hat[ki];
        }
        out[vi] = acc;
    }
    out
}

pub fn dsa_indexer_score(q_heads: &[&[f32]], k_vec: &[f32], head_weights: &[f32]) -> f32 {
    let n_heads = q_heads.len() as f32;
    let hd = k_vec.len() as f32;
    let w_scale = 1.0 / (hd * n_heads).sqrt();
    let mut total = 0.0f32;
    for (h, &qh) in q_heads.iter().enumerate() {
        let dot: f32 = qh.iter().zip(k_vec.iter()).map(|(&a, &b)| a * b).sum();
        total += (head_weights[h] * w_scale) * dot.max(0.0);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamped_relu2_respects_clamp_scale_and_zero_negatives() {
        assert_eq!(clamped_relu2(-5.0), 0.0);
        assert_eq!(clamped_relu2(0.0), 0.0);
        let huge = clamped_relu2(1000.0);
        assert!((huge - 256.0).abs() < 1e-2, "expected 16^2=256, got {huge}");
    }

    #[test]
    fn wide_residual_read_write_matches_reference_equations() {
        let mut streams = vec![vec![1.0; 4], vec![2.0; 4], vec![-1.0; 4]];
        let rl = [0.0, 0.0, 0.0];
        let nw = [1.0; 4];
        let normed = wide_residual_read_rmsnorm(&streams, &rl, &nw);
        for &v in &normed {
            assert!((v - 1.0).abs() < 1e-2, "got {v}");
        }
        wide_residual_write(&mut streams, &[2.0; 4], &[0.0; 3], &[0.0; 3]);
        assert!((streams[0][0] - (0.95 * 1.0 + 2.0)).abs() < 0.05);
    }

    #[test]
    fn normalized_sigmoid_routing_sums_to_routed_scale() {
        let logits: Vec<f32> = (0..512).map(|i| (i as f32) * 0.01 - 2.5).collect();
        let biases = vec![0.0f32; 512];
        let (ids, w) = route_normalized_sigmoid_topk(&logits, &biases, 10);
        assert_eq!(ids.len(), 10);
        assert_eq!(ids[0], 511);
        let sum: f32 = w.iter().sum();
        assert!((sum - MOE_ROUTED_SCALE).abs() < 1e-4, "sum={sum}");
    }

    #[test]
    fn gdp_3_householder_step_produces_finite_nonzero_output() {
        let mut state = vec![0.0f32; 4 * 8];
        let q = [1.0f32; 8];
        let k0 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let k1 = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let k2 = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let v0 = [1.0, 2.0, 3.0, 4.0];
        let v1 = [0.5, 0.5, 0.5, 0.5];
        let v2 = [-1.0, 0.0, 1.0, 2.0];
        let out = gdp_single_head_step(
            &mut state,
            (4, 8),
            &q,
            &[&k0, &k1, &k2],
            &[&v0, &v1, &v2],
            (0.0, 0.0, 0.0),
            &[0.0, 0.0, 0.0],
        );
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|x| x.is_finite()));
        assert!(out.iter().any(|&x| x.abs() > 1e-3));
    }

    #[test]
    fn dsa_indexer_score_matches_relu_weighted_sum() {
        let q0 = [1.0f32; 4];
        let q1 = [-1.0f32; 4];
        let k = [2.0f32; 4];
        let s = dsa_indexer_score(&[&q0, &q1], &k, &[2.0, 5.0]);
        let expected = 2.0 / 8.0f32.sqrt() * 8.0;
        assert!((s - expected).abs() < 1e-5);
    }
}
