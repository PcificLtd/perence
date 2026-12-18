use crate::model_config::KvCacheDType;
use crate::ncbin_format::{f32_to_fp8_e4m3, fp8_e4m3_to_f32};

use crate::mtp_speculator::verify_mtp_greedy_round;

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub fn squared_relu_clamped(x: f32, clamp_scale: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let c = clamp_scale * (x / clamp_scale).tanh();
    c * c
}

pub fn rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-20);
    exps.into_iter().map(|e| e / sum).collect()
}

pub fn wide_residual_read(streams: &[Vec<f32>], read_logits: &[f32]) -> Vec<f32> {
    assert!(!streams.is_empty());
    assert_eq!(streams.len(), read_logits.len());
    let dim = streams[0].len();
    let mut out = vec![0.0f32; dim];
    for (stream, &logit) in streams.iter().zip(read_logits.iter()) {
        let w = sigmoid(logit);
        for (dst, &src) in out.iter_mut().zip(stream.iter()) {
            *dst += w * src;
        }
    }
    out
}

pub fn wide_residual_write(
    streams: &mut [Vec<f32>],
    delta: &[f32],
    write_logits: &[f32],
    retention_logits: &[f32],
    max_forget: f32,
) {
    assert_eq!(streams.len(), write_logits.len());
    assert_eq!(streams.len(), retention_logits.len());
    for ((stream, &w_logit), &ret_logit) in streams
        .iter_mut()
        .zip(write_logits.iter())
        .zip(retention_logits.iter())
    {
        let w = 2.0 * sigmoid(w_logit);
        let retention = 1.0 - max_forget * sigmoid(-ret_logit);
        for (dst, &d) in stream.iter_mut().zip(delta.iter()) {
            *dst = (*dst) * retention + w * d;
        }
    }
}

pub struct GdpStepInput<'a> {
    pub q_in: &'a [f32],
    pub k_in: &'a [f32],
    pub v_in: &'a [f32],
    pub o_gate: &'a [f32],
    pub decay: &'a [f32],
    pub betas_h3: &'a [f32],
    pub n_heads: usize,
    pub qk_dim: usize,
    pub v_dim: usize,
}

pub fn gdp_householder3_step(
    inp: &GdpStepInput<'_>,
    state: &mut [f32],
    conv_ring: &mut [f32],
) -> Vec<f32> {
    let q_in = inp.q_in;
    let k_in = inp.k_in;
    let v_in = inp.v_in;
    let o_gate = inp.o_gate;
    let decay = inp.decay;
    let betas_h3 = inp.betas_h3;
    let n_heads = inp.n_heads;
    let qk_dim = inp.qk_dim;
    let v_dim = inp.v_dim;
    assert_eq!(q_in.len(), n_heads * qk_dim);
    assert_eq!(k_in.len(), n_heads * qk_dim);
    assert_eq!(v_in.len(), n_heads * v_dim);
    assert_eq!(o_gate.len(), n_heads * v_dim);
    assert_eq!(decay.len(), n_heads);
    assert_eq!(betas_h3.len(), n_heads * 3);
    assert_eq!(state.len(), n_heads * qk_dim * v_dim);

    let total_conv_ch = q_in.len() + k_in.len() + v_in.len();

    let mut conv_out = vec![0.0f32; total_conv_ch];
    if conv_ring.len() >= 4 * total_conv_ch {
        for tap in (1..4).rev() {
            let src_start = (tap - 1) * total_conv_ch;
            let dst_start = tap * total_conv_ch;
            conv_ring.copy_within(src_start..src_start + total_conv_ch, dst_start);
        }
        conv_ring[..q_in.len()].copy_from_slice(q_in);
        conv_ring[q_in.len()..q_in.len() + k_in.len()].copy_from_slice(k_in);
        conv_ring[q_in.len() + k_in.len()..total_conv_ch].copy_from_slice(v_in);
        let tap_w = [0.4f32, 0.3, 0.2, 0.1];
        for (tap, &w) in tap_w.iter().enumerate() {
            let base = tap * total_conv_ch;
            for (dst, &src) in conv_out.iter_mut().zip(&conv_ring[base..base + total_conv_ch]) {
                *dst += w * src;
            }
        }
        for v in &mut conv_out {
            *v = silu(*v);
        }
    } else {
        conv_out[..q_in.len()].copy_from_slice(q_in);
        conv_out[q_in.len()..q_in.len() + k_in.len()].copy_from_slice(k_in);
        conv_out[q_in.len() + k_in.len()..].copy_from_slice(v_in);
    }

    let q_conv = &conv_out[..q_in.len()];
    let k_conv = &conv_out[q_in.len()..q_in.len() + k_in.len()];
    let v_conv = &conv_out[q_in.len() + k_in.len()..];

    let mut out = vec![0.0f32; n_heads * v_dim];
    for h in 0..n_heads {
        let s_base = h * qk_dim * v_dim;
        let q_h = &q_conv[h * qk_dim..(h + 1) * qk_dim];
        let k_h = &k_conv[h * qk_dim..(h + 1) * qk_dim];
        let v_h = &v_conv[h * v_dim..(h + 1) * v_dim];
        let g_h = &o_gate[h * v_dim..(h + 1) * v_dim];

        let dec = decay[h].clamp(0.0, 1.0);
        for s in &mut state[s_base..s_base + qk_dim * v_dim] {
            *s *= dec;
        }

        let k_norm = (k_h.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
        for r in 0..3 {
            let beta = sigmoid(betas_h3[h * 3 + r]);

            let mut k_hat = vec![0.0f32; qk_dim];
            for i in 0..qk_dim {
                k_hat[i] = k_h[(i + r) % qk_dim] / k_norm;
            }
            let mut pred_v = vec![0.0f32; v_dim];
            for (i, &ki) in k_hat.iter().enumerate() {
                let row = s_base + i * v_dim;
                for j in 0..v_dim {
                    pred_v[j] += state[row + j] * ki;
                }
            }
            for (i, &ki) in k_hat.iter().enumerate() {
                let row = s_base + i * v_dim;
                for j in 0..v_dim {
                    let err = v_h[j] - pred_v[j];
                    state[row + j] += beta * ki * err;
                }
            }
        }

        let mut raw_y = vec![0.0f32; v_dim];
        for (i, &qi) in q_h.iter().enumerate() {
            let row = s_base + i * v_dim;
            for j in 0..v_dim {
                raw_y[j] += state[row + j] * qi;
            }
        }
        let normed = rms_norm(&raw_y, 1e-5);
        for j in 0..v_dim {
            out[h * v_dim + j] = normed[j] * silu(g_h[j]);
        }
    }
    out
}

fn quantize_kv_vec(vec: &[f32], dtype: KvCacheDType) -> Vec<f32> {
    match dtype {
        KvCacheDType::Bf16 => vec
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect(),
        KvCacheDType::Fp8E4M3 => {
            let max_abs = vec.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            if max_abs == 0.0 {
                return vec![0.0f32; vec.len()];
            }
            let scale = max_abs / 448.0;
            vec.iter()
                .map(|&v| fp8_e4m3_to_f32(f32_to_fp8_e4m3(v / scale)) * scale)
                .collect()
        }
    }
}

pub struct DsaStepInput<'a> {
    pub q: &'a [f32],
    pub k_cache: &'a [Vec<f32>],
    pub v_cache: &'a [Vec<f32>],
    pub indexer_scores: &'a [f32],
    pub topk: usize,
    pub n_q_heads: usize,
    pub head_dim: usize,
    pub kv_dtype: KvCacheDType,
}

pub fn dsa_sparse_attention_step(inp: &DsaStepInput<'_>) -> Vec<f32> {
    let q = inp.q;
    let k_cache = inp.k_cache;
    let v_cache = inp.v_cache;
    let indexer_scores = inp.indexer_scores;
    let topk = inp.topk;
    let n_q_heads = inp.n_q_heads;
    let head_dim = inp.head_dim;
    let kv_dtype = inp.kv_dtype;
    assert_eq!(q.len(), n_q_heads * head_dim);
    assert_eq!(k_cache.len(), v_cache.len());
    assert_eq!(k_cache.len(), indexer_scores.len());

    let seq_len = k_cache.len();
    if seq_len == 0 {
        return vec![0.0f32; q.len()];
    }

    let k_keep = topk.min(seq_len).max(1);
    let mut ranked: Vec<(usize, f32)> = indexer_scores.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(k_keep);

    let selected_k: Vec<Vec<f32>> = ranked
        .iter()
        .map(|&(pos, _)| quantize_kv_vec(&k_cache[pos], kv_dtype))
        .collect();
    let selected_v: Vec<Vec<f32>> = ranked
        .iter()
        .map(|&(pos, _)| quantize_kv_vec(&v_cache[pos], kv_dtype))
        .collect();

    let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; n_q_heads * head_dim];

    for h in 0..n_q_heads {
        let q_h = &q[h * head_dim..(h + 1) * head_dim];
        let mut attn_logits = Vec::with_capacity(k_keep);
        for k_vec in &selected_k {
            let dot: f32 = q_h.iter().zip(k_vec.iter()).map(|(&a, &b)| a * b).sum();
            attn_logits.push(dot * inv_sqrt_d);
        }
        let probs = softmax(&attn_logits);
        let dst = &mut out[h * head_dim..(h + 1) * head_dim];
        for (p, v_vec) in probs.iter().zip(selected_v.iter()) {
            for (d, &v) in dst.iter_mut().zip(v_vec.iter()) {
                *d += p * v;
            }
        }
    }
    out
}

pub fn dsa_coarse_to_fine_select(
    exact_scores: &[f32],
    superblock_size: usize,
    top_superblocks: usize,
    final_topk: usize,
) -> Vec<usize> {
    if exact_scores.is_empty() {
        return Vec::new();
    }
    let sb_len = superblock_size.max(1);
    let mut sb_ranked: Vec<(usize, f32)> = exact_scores
        .chunks(sb_len)
        .enumerate()
        .map(|(sb_idx, chunk)| {
            let max_s = chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            (sb_idx, max_s)
        })
        .collect();
    sb_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    sb_ranked.truncate(top_superblocks.max(1));

    let mut fine_candidates: Vec<(usize, f32)> = Vec::new();
    for (sb_idx, _) in sb_ranked {
        let start = sb_idx * sb_len;
        let end = (start + sb_len).min(exact_scores.len());
        for (pos, &score) in exact_scores[start..end].iter().enumerate() {
            fine_candidates.push((start + pos, score));
        }
    }
    fine_candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    fine_candidates.truncate(final_topk.min(fine_candidates.len()));
    fine_candidates.into_iter().map(|(pos, _)| pos).collect()
}

pub fn latent_moe_forward(
    x: &[f32],
    dim: usize,
    latent_dim: usize,
    expert_hidden: usize,
    num_experts: usize,
    top_k: usize,
    routed_scale: f32,
) -> Vec<f32> {
    assert_eq!(x.len(), dim);

    let mut latent = vec![0.0f32; latent_dim];
    for (j, slot) in latent.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (i, &xv) in x.iter().enumerate() {
            let w = (((i * 7 + j * 13) % 19) as f32 - 9.0) * 0.03;
            acc += xv * w;
        }
        *slot = acc;
    }
    let latent_norm = rms_norm(&latent, 1e-5);

    let mut scores: Vec<(usize, f32, f32)> = (0..num_experts)
        .map(|e| {
            let raw: f32 = x
                .iter()
                .enumerate()
                .map(|(i, &xv)| xv * ((((e + 1) * (i + 3)) % 17) as f32 - 8.0) * 0.05)
                .sum();
            let sig = sigmoid(raw);
            let bias = ((e % 5) as f32 - 2.0) * 0.01;
            (e, sig + bias, sig)
        })
        .collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scores.truncate(top_k.min(num_experts));

    let denom: f32 = scores.iter().map(|s| s.2).sum::<f32>().max(1e-6);

    let mut routed_latent = vec![0.0f32; latent_dim];
    for &(expert_id, _, raw_sig) in &scores {
        let weight = (raw_sig / denom) * routed_scale;
        let mut hidden = vec![0.0f32; expert_hidden];
        for (h, slot) in hidden.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (l, &lv) in latent_norm.iter().enumerate() {
                let w1 = ((((expert_id + 1) * 11 + h * 5 + l * 3) % 23) as f32 - 11.0) * 0.04;
                acc += lv * w1;
            }
            *slot = squared_relu_clamped(acc, 16.0);
        }
        for (l, out_l) in routed_latent.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (h, &hv) in hidden.iter().enumerate() {
                let w2 = ((((expert_id + 2) * 7 + l * 13 + h * 5) % 19) as f32 - 9.0) * 0.03;
                acc += hv * w2;
            }
            *out_l += weight * acc;
        }
    }

    let mut out = vec![0.0f32; dim];
    for (i, dst) in out.iter_mut().enumerate() {
        let mut up_acc = 0.0f32;
        for (l, &rl) in routed_latent.iter().enumerate() {
            let wu = (((i * 11 + l * 7) % 17) as f32 - 8.0) * 0.04;
            up_acc += rl * wu;
        }
        let shared = squared_relu_clamped(x[i] * 0.5, 16.0) * 0.25;
        *dst = up_acc + shared;
    }
    out
}

#[derive(Debug, Clone, Copy)]
pub struct MiniNemoChonkSpec {
    pub vocab_size: usize,
    pub dim: usize,
    pub latent_dim: usize,
    pub expert_hidden: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub dsa_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_topk: usize,
    pub gdp_heads: usize,
    pub gdp_qk_dim: usize,
    pub gdp_v_dim: usize,
}

impl MiniNemoChonkSpec {
    pub const fn tiny_test() -> Self {
        Self {
            vocab_size: 64,
            dim: 16,
            latent_dim: 8,
            expert_hidden: 16,
            num_experts: 8,
            top_k: 2,
            dsa_heads: 4,
            dsa_head_dim: 4,
            dsa_topk: 8,
            gdp_heads: 2,
            gdp_qk_dim: 4,
            gdp_v_dim: 4,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MtpGenerationStats {
    pub rounds: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
}

#[derive(Debug, Clone)]
pub struct MiniNemoChonkModel {
    spec: MiniNemoChonkSpec,
    embed: Vec<f32>,
    lm_head: Vec<f32>,
    mtp_bias: Vec<f32>,
}

impl MiniNemoChonkModel {
    pub fn new_deterministic(spec: MiniNemoChonkSpec, seed: u64) -> Self {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut next_f32 = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = ((state >> 32) as u32) as f32 / (u32::MAX as f32);
            (bits - 0.5) * 0.4
        };
        let embed: Vec<f32> = (0..spec.vocab_size * spec.dim).map(|_| next_f32()).collect();
        let lm_head: Vec<f32> = (0..spec.vocab_size * spec.dim).map(|_| next_f32()).collect();
        let mtp_bias: Vec<f32> = (0..spec.dim).map(|_| next_f32() * 0.05).collect();
        Self {
            spec,
            embed,
            lm_head,
            mtp_bias,
        }
    }

    fn forward_sequence_hidden(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let d = self.spec.dim;
        let mut streams = vec![vec![0.0f32; d]; 3];
        let mut gdp_state =
            vec![0.0f32; self.spec.gdp_heads * self.spec.gdp_qk_dim * self.spec.gdp_v_dim];
        let mut conv_ring = vec![
            0.0f32;
            4 * (2 * self.spec.gdp_heads * self.spec.gdp_qk_dim
                + self.spec.gdp_heads * self.spec.gdp_v_dim)
        ];
        let mut k_cache: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        let mut v_cache: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        let mut idx_scores: Vec<f32> = Vec::with_capacity(tokens.len());
        let mut hiddens = Vec::with_capacity(tokens.len());

        for (pos, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize) % self.spec.vocab_size;
            let emb = &self.embed[tid * d..(tid + 1) * d];
            wide_residual_write(&mut streams, emb, &[0.2, 0.0, -0.2], &[0.0; 3], 0.1);

            let x_gdp = rms_norm(&wide_residual_read(&streams, &[0.1, 0.0, -0.1]), 1e-5);
            let qk_len = self.spec.gdp_heads * self.spec.gdp_qk_dim;
            let v_len = self.spec.gdp_heads * self.spec.gdp_v_dim;
            let gdp_out = gdp_householder3_step(
                &GdpStepInput {
                    q_in: &x_gdp[..qk_len],
                    k_in: &x_gdp[..qk_len],
                    v_in: &x_gdp[..v_len],
                    o_gate: &x_gdp[..v_len],
                    decay: &vec![0.92f32; self.spec.gdp_heads],
                    betas_h3: &vec![0.15f32; self.spec.gdp_heads * 3],
                    n_heads: self.spec.gdp_heads,
                    qk_dim: self.spec.gdp_qk_dim,
                    v_dim: self.spec.gdp_v_dim,
                },
                &mut gdp_state,
                &mut conv_ring,
            );
            let mut gdp_delta = vec![0.0f32; d];
            for i in 0..d {
                gdp_delta[i] = gdp_out[i % gdp_out.len()];
            }
            wide_residual_write(&mut streams, &gdp_delta, &[0.0, 0.2, -0.1], &[0.1; 3], 0.1);

            let x_dsa = rms_norm(&wide_residual_read(&streams, &[0.0, 0.1, 0.0]), 1e-5);
            let k_vec = x_dsa[..self.spec.dsa_head_dim].to_vec();
            let v_vec = x_dsa[self.spec.dsa_head_dim..2 * self.spec.dsa_head_dim].to_vec();
            k_cache.push(k_vec);
            v_cache.push(v_vec);
            idx_scores.push(x_dsa[0] + (pos as f32) * 0.01);
            let dsa_out = dsa_sparse_attention_step(&DsaStepInput {
                q: &x_dsa[..self.spec.dsa_heads * self.spec.dsa_head_dim],
                k_cache: &k_cache,
                v_cache: &v_cache,
                indexer_scores: &idx_scores,
                topk: self.spec.dsa_topk,
                n_q_heads: self.spec.dsa_heads,
                head_dim: self.spec.dsa_head_dim,
                kv_dtype: KvCacheDType::Fp8E4M3,
            });
            wide_residual_write(&mut streams, &dsa_out, &[-0.1, 0.1, 0.2], &[0.0; 3], 0.1);

            let x_moe = rms_norm(&wide_residual_read(&streams, &[0.0, 0.0, 0.1]), 1e-5);
            let moe_out = latent_moe_forward(
                &x_moe,
                d,
                self.spec.latent_dim,
                self.spec.expert_hidden,
                self.spec.num_experts,
                self.spec.top_k,
                3.16,
            );
            wide_residual_write(&mut streams, &moe_out, &[0.1, 0.1, 0.1], &[0.0; 3], 0.1);

            hiddens.push(rms_norm(&wide_residual_read(&streams, &[0.0; 3]), 1e-5));
        }

        hiddens
    }

    fn argmax_from_hidden(&self, hidden: &[f32]) -> u32 {
        let d = self.spec.dim;
        let mut best_id = 0u32;
        let mut best_logit = f32::NEG_INFINITY;
        for v in 0..self.spec.vocab_size {
            let row = &self.lm_head[v * d..(v + 1) * d];
            let logit: f32 = hidden.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
            if logit > best_logit {
                best_logit = logit;
                best_id = v as u32;
            }
        }
        best_id
    }

    fn mtp_draft_next(&self, hidden: &[f32], depth: usize) -> Vec<u32> {
        let mut h = hidden.to_vec();
        let mut drafts = Vec::with_capacity(depth);
        for _ in 0..depth {
            for (dst, &b) in h.iter_mut().zip(self.mtp_bias.iter()) {
                *dst += b;
            }
            let h_norm = rms_norm(&h, 1e-5);
            let tok = self.argmax_from_hidden(&h_norm);
            drafts.push(tok);
            let tid = (tok as usize) % self.spec.vocab_size;
            let emb = &self.embed[tid * self.spec.dim..(tid + 1) * self.spec.dim];
            for (dst, &e) in h.iter_mut().zip(emb.iter()) {
                *dst = 0.5 * (*dst) + 0.5 * e;
            }
        }
        drafts
    }

    pub fn generate_greedy_plain(&self, prompt: &[u32], max_new_tokens: usize) -> Vec<u32> {
        let mut seq = prompt.to_vec();
        let mut out = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            let hiddens = self.forward_sequence_hidden(&seq);
            let next_tok = self.argmax_from_hidden(hiddens.last().expect("non-empty prompt"));
            seq.push(next_tok);
            out.push(next_tok);
        }
        out
    }

    pub fn generate_greedy_with_mtp(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        mtp_depth: usize,
    ) -> (Vec<u32>, MtpGenerationStats) {
        let mut seq = prompt.to_vec();
        let mut out = Vec::with_capacity(max_new_tokens);
        let mut stats = MtpGenerationStats::default();
        let depth = mtp_depth.min(3);

        while out.len() < max_new_tokens {
            let remaining = max_new_tokens - out.len();
            let base_hiddens = self.forward_sequence_hidden(&seq);
            let last_h = base_hiddens.last().expect("non-empty prompt");
            let first_target = self.argmax_from_hidden(last_h);

            let k = depth.min(remaining.saturating_sub(1));
            if k == 0 {
                seq.push(first_target);
                out.push(first_target);
                stats.rounds += 1;
                break;
            }

            let mut draft_seq = seq.clone();
            draft_seq.push(first_target);
            let after_first = self.forward_sequence_hidden(&draft_seq);
            let drafts = self.mtp_draft_next(after_first.last().unwrap(), k);

            let mut verify_seq = draft_seq;
            verify_seq.extend_from_slice(&drafts);
            let verify_hiddens = self.forward_sequence_hidden(&verify_seq);
            let start = seq.len();
            let target_argmax: Vec<u32> = verify_hiddens[start..=start + k]
                .iter()
                .map(|h| self.argmax_from_hidden(h))
                .collect();

            let outcome = verify_mtp_greedy_round(&drafts, &target_argmax);
            stats.rounds += 1;
            stats.total_drafted += k;
            stats.total_accepted += outcome.accepted_draft_count;

            seq.push(first_target);
            out.push(first_target);
            for tok in outcome.committed_tokens {
                if out.len() >= max_new_tokens {
                    break;
                }
                seq.push(tok);
                out.push(tok);
            }
        }

        (out, stats)
    }
}

pub fn cpu_gdp_householder3_sequence_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    betas: &[[f32; 3]],
    dims: (usize, usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    let (seq_len, qk_dim, v_dim) = dims;
    let mut state = vec![0.0f32; qk_dim * v_dim];
    let mut out = vec![0.0f32; seq_len * v_dim];

    for t in 0..seq_len {
        let dec = decay[t].clamp(0.0, 1.0);
        for s in &mut state {
            *s *= dec;
        }
        let k_t = &k[t * qk_dim..(t + 1) * qk_dim];
        let v_t = &v[t * v_dim..(t + 1) * v_dim];
        let q_t = &q[t * qk_dim..(t + 1) * qk_dim];
        let k_norm = (k_t.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();

        for r in 0..3 {
            let beta = sigmoid(betas[t][r]);
            let mut k_hat = vec![0.0f32; qk_dim];
            for i in 0..qk_dim {
                k_hat[i] = k_t[(i + r) % qk_dim] / k_norm;
            }
            let mut pred = vec![0.0f32; v_dim];
            for (i, &ki) in k_hat.iter().enumerate() {
                for j in 0..v_dim {
                    pred[j] += state[i * v_dim + j] * ki;
                }
            }
            for (i, &ki) in k_hat.iter().enumerate() {
                for j in 0..v_dim {
                    state[i * v_dim + j] += beta * ki * (v_t[j] - pred[j]);
                }
            }
        }

        for i in 0..qk_dim {
            let qi = q_t[i];
            for j in 0..v_dim {
                out[t * v_dim + j] += state[i * v_dim + j] * qi;
            }
        }
    }
    (out, state)
}

pub fn cpu_gdp_wy_chunk64_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    betas: &[[f32; 3]],
    dims: (usize, usize, usize),
    chunk_size: usize,
) -> (Vec<f32>, Vec<f32>) {
    let (seq_len, qk_dim, v_dim) = dims;
    let chunk_size = chunk_size.max(1);
    let mut state = vec![0.0f32; qk_dim * v_dim];
    let mut out = vec![0.0f32; seq_len * v_dim];

    let mut c0 = 0usize;
    while c0 < seq_len {
        let clen = (seq_len - c0).min(chunk_size);
        let m_steps = clen * 3;

        let mut cum_d = vec![1.0f32; clen];
        let mut running_d = 1.0f32;
        for t in 0..clen {
            running_d *= decay[c0 + t].clamp(0.0, 1.0);
            cum_d[t] = running_d;
        }
        let d_chunk_total = running_d;

        let mut k_mat = vec![0.0f32; m_steps * qk_dim];
        let mut step_beta = vec![0.0f32; m_steps];
        let mut step_d = vec![1.0f32; m_steps];
        let mut step_v = vec![0.0f32; m_steps * v_dim];

        for t in 0..clen {
            let k_t = &k[(c0 + t) * qk_dim..(c0 + t + 1) * qk_dim];
            let v_t = &v[(c0 + t) * v_dim..(c0 + t + 1) * v_dim];
            let k_norm = (k_t.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
            for r in 0..3 {
                let m = t * 3 + r;
                step_beta[m] = sigmoid(betas[c0 + t][r]);
                step_d[m] = cum_d[t];
                for i in 0..qk_dim {
                    k_mat[m * qk_dim + i] = k_t[(i + r) % qk_dim] / k_norm;
                }
                step_v[m * v_dim..(m + 1) * v_dim].copy_from_slice(v_t);
            }
        }

        let mut k_s = vec![0.0f32; m_steps * v_dim];
        for m in 0..m_steps {
            let dm = step_d[m];
            for i in 0..qk_dim {
                let ki = k_mat[m * qk_dim + i] * dm;
                for j in 0..v_dim {
                    k_s[m * v_dim + j] += ki * state[i * v_dim + j];
                }
            }
        }

        let mut eff_e = vec![0.0f32; m_steps * v_dim];
        for m in 0..m_steps {
            let bm = step_beta[m];
            let dm = step_d[m];
            let mut pred_intra = vec![0.0f32; v_dim];
            for n in 0..m {
                let dot_mn: f32 = (0..qk_dim)
                    .map(|i| k_mat[m * qk_dim + i] * k_mat[n * qk_dim + i])
                    .sum();
                let coeff = (dm / step_d[n].max(1e-20)) * dot_mn;
                for j in 0..v_dim {
                    pred_intra[j] += coeff * eff_e[n * v_dim + j];
                }
            }
            for j in 0..v_dim {
                eff_e[m * v_dim + j] = bm * (step_v[m * v_dim + j] - k_s[m * v_dim + j] - pred_intra[j]);
            }
        }

        for t in 0..clen {
            let q_t = &q[(c0 + t) * qk_dim..(c0 + t + 1) * qk_dim];
            let dt = cum_d[t];
            let dst = &mut out[(c0 + t) * v_dim..(c0 + t + 1) * v_dim];

            for (i, &qi) in q_t.iter().enumerate() {
                let qd = qi * dt;
                for j in 0..v_dim {
                    dst[j] += qd * state[i * v_dim + j];
                }
            }

            let m_end = (t + 1) * 3;
            for m in 0..m_end {
                let qk: f32 = (0..qk_dim).map(|i| q_t[i] * k_mat[m * qk_dim + i]).sum();
                let w = (dt / step_d[m].max(1e-20)) * qk;
                for j in 0..v_dim {
                    dst[j] += w * eff_e[m * v_dim + j];
                }
            }
        }

        for s in &mut state {
            *s *= d_chunk_total;
        }
        for m in 0..m_steps {
            let decay_to_end = d_chunk_total / step_d[m].max(1e-20);
            for i in 0..qk_dim {
                let ki = k_mat[m * qk_dim + i] * decay_to_end;
                for j in 0..v_dim {
                    state[i * v_dim + j] += ki * eff_e[m * v_dim + j];
                }
            }
        }

        c0 += clen;
    }

    (out, state)
}

pub fn cpu_dsa_mqa_fp8kv_ref(
    q_h: &[f32],
    k_kv: &[f32],
    v_kv: &[f32],
    head_dim: usize,
    kv_len: usize,
) -> Vec<f32> {
    let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
    let mut scores = Vec::with_capacity(kv_len);
    let mut v_quant = Vec::with_capacity(kv_len);
    for t in 0..kv_len {
        let k_q = quantize_kv_vec(&k_kv[t * head_dim..(t + 1) * head_dim], KvCacheDType::Fp8E4M3);
        let v_q = quantize_kv_vec(&v_kv[t * head_dim..(t + 1) * head_dim], KvCacheDType::Fp8E4M3);
        let dot: f32 = q_h.iter().zip(k_q.iter()).map(|(&a, &b)| a * b).sum();
        scores.push(dot * inv_sqrt_d);
        v_quant.push(v_q);
    }
    let probs = softmax(&scores);
    let mut out = vec![0.0f32; head_dim];
    for (p, v_q) in probs.iter().zip(v_quant.iter()) {
        for (dst, &vv) in out.iter_mut().zip(v_q.iter()) {
            *dst += p * vv;
        }
    }
    out
}

pub fn cpu_dsa_mqa_16head_fused_fp8_ref(
    q_all: &[f32],
    k_kv: &[f32],
    v_kv: &[f32],
    n_heads: usize,
    head_dim: usize,
    kv_len: usize,
) -> (Vec<f32>, usize) {
    let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
    let mut m_max = vec![f32::NEG_INFINITY; n_heads];
    let mut l_sum = vec![0.0f32; n_heads];
    let mut acc = vec![0.0f32; n_heads * head_dim];
    let mut kv_loads = 0usize;

    for t in 0..kv_len {

        let k_q = quantize_kv_vec(&k_kv[t * head_dim..(t + 1) * head_dim], KvCacheDType::Fp8E4M3);
        let v_q = quantize_kv_vec(&v_kv[t * head_dim..(t + 1) * head_dim], KvCacheDType::Fp8E4M3);
        kv_loads += 1;

        for h in 0..n_heads {
            let q_h = &q_all[h * head_dim..(h + 1) * head_dim];
            let dot: f32 = q_h.iter().zip(k_q.iter()).map(|(&a, &b)| a * b).sum::<f32>() * inv_sqrt_d;
            let m_new = m_max[h].max(dot);
            let alpha = (m_max[h] - m_new).exp();
            let p = (dot - m_new).exp();
            l_sum[h] = l_sum[h] * alpha + p;
            let row = &mut acc[h * head_dim..(h + 1) * head_dim];
            for (dst, &vv) in row.iter_mut().zip(v_q.iter()) {
                *dst = (*dst) * alpha + p * vv;
            }
            m_max[h] = m_new;
        }
    }

    for h in 0..n_heads {
        let inv_l = 1.0 / l_sum[h].max(1e-20);
        for d in 0..head_dim {
            acc[h * head_dim + d] *= inv_l;
        }
    }
    (acc, kv_loads)
}

#[inline]
fn pow2_ceil_ue8m0_scale(amax: f32) -> f32 {
    if amax <= 0.0 {
        return 0.0;
    }
    let s = (amax / 448.0).max(1e-30);
    let bits = s.to_bits();
    let ceil_bits = (bits + 0x007F_FFFFu32) & 0x7F80_0000u32;
    f32::from_bits(ceil_bits)
}

pub fn cpu_lmhead_fp8_ue8m0_ref(hidden: &[f32], w_f32: &[f32], vocab: usize, dim: usize) -> Vec<f32> {
    let mut logits = vec![0.0f32; vocab];
    for (v, out_slot) in logits.iter_mut().enumerate() {
        let row = &w_f32[v * dim..(v + 1) * dim];
        let mut acc = 0.0f32;
        for b0 in (0..dim).step_by(32) {
            let b1 = (b0 + 32).min(dim);
            let amax = row[b0..b1].iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let sc = pow2_ceil_ue8m0_scale(amax);
            if sc == 0.0 {
                continue;
            }
            let inv = 1.0 / sc;
            let mut blk_dot = 0.0f32;
            for k in b0..b1 {
                let wq = fp8_e4m3_to_f32(f32_to_fp8_e4m3(row[k] * inv));
                blk_dot += wq * hidden[k];
            }
            acc += blk_dot * sc;
        }
        *out_slot = acc;
    }
    logits
}

pub fn cpu_lmhead_fp8_ue8m0_multicta_argmax_ref(
    hidden: &[f32],
    w_f32: &[f32],
    vocab: usize,
    dim: usize,
    num_ctas: usize,
) -> (u32, f32, usize) {
    let logits = cpu_lmhead_fp8_ue8m0_ref(hidden, w_f32, vocab, dim);
    let ctas = num_ctas.max(1);
    let mut partial_val = vec![f32::NEG_INFINITY; ctas];
    let mut partial_idx = vec![0u32; ctas];

    for bid in 0..ctas {
        let mut bv = f32::NEG_INFINITY;
        let mut bi = 0u32;
        let mut idx = bid;
        while idx < vocab {
            let v = logits[idx];
            if v > bv || (v == bv && (idx as u32) < bi) {
                bv = v;
                bi = idx as u32;
            }
            idx += ctas;
        }
        partial_val[bid] = bv;
        partial_idx[bid] = bi;
    }

    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = 0u32;
    for bid in 0..ctas {
        let v = partial_val[bid];
        let i = partial_idx[bid];
        if v > best_v || (v == best_v && i < best_i) {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v, ctas)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSamplingConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

pub fn cpu_gpu_sample_topp_minp_ref(logits: &[f32], cfg: GpuSamplingConfig) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let mut best_i = 0usize;
    let mut max_l = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_l {
            max_l = v;
            best_i = i;
        }
    }
    if cfg.temperature <= 1e-5 {
        return best_i as u32;
    }

    let inv_t = 1.0 / cfg.temperature;
    let min_logit_cut = if cfg.min_p > 0.0 {
        max_l + cfg.min_p.ln() * cfg.temperature
    } else {
        max_l - 18.0 * cfg.temperature
    };
    let mut cands: Vec<(usize, f32)> = Vec::new();
    let mut total_sum = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        if v >= min_logit_cut {
            let p = ((v - max_l) * inv_t).exp();
            cands.push((i, p));
            total_sum += p as f64;
        }
    }
    if cands.is_empty() || total_sum <= 0.0 {
        return best_i as u32;
    }

    cands.sort_by(|a, b| b.1.total_cmp(&a.1));
    let inv_total = 1.0 / total_sum;
    let top_p = cfg.top_p.clamp(1e-4, 1.0) as f64;
    let mut cum = 0.0f64;
    let mut keep = cands.len();
    for (idx, &(_, p)) in cands.iter().enumerate() {
        cum += (p as f64) * inv_total;
        if top_p < 0.9999 && cum >= top_p {
            keep = idx + 1;
            break;
        }
    }
    let renorm: f64 = cands[..keep].iter().map(|&(_, p)| p as f64).sum();

    let st = cfg.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = st;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let u = ((z >> 40) as f64) / ((1u32 << 24) as f64);
    let target = u * renorm;

    let mut acc = 0.0f64;
    for &(i, p) in &cands[..keep] {
        acc += p as f64;
        if acc >= target {
            return i as u32;
        }
    }
    cands[0].0 as u32
}

#[derive(Debug, Clone)]
pub struct CauchySubspaceIndex {
    vocab: usize,
    dim: usize,
    num_subspaces: usize,
    subspace_len: usize,
    pos_norms: Vec<f32>,
    neg_norms: Vec<f32>,
}

impl CauchySubspaceIndex {
    pub fn build_from_fp8_ue8m0_weights(
        w_f32: &[f32],
        vocab: usize,
        dim: usize,
        num_subspaces: usize,
    ) -> Self {
        let num_subspaces = num_subspaces.max(1).min(dim.max(1));
        let subspace_len = dim.div_ceil(num_subspaces);
        let mut pos_norms = vec![0.0f32; vocab * num_subspaces];
        let mut neg_norms = vec![0.0f32; vocab * num_subspaces];

        for v in 0..vocab {
            let row = &w_f32[v * dim..(v + 1) * dim];
            let mut w_q = vec![0.0f32; dim];
            for b0 in (0..dim).step_by(32) {
                let b1 = (b0 + 32).min(dim);
                let amax = row[b0..b1].iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                let sc = pow2_ceil_ue8m0_scale(amax);
                if sc == 0.0 {
                    continue;
                }
                let inv = 1.0 / sc;
                for k in b0..b1 {
                    w_q[k] = fp8_e4m3_to_f32(f32_to_fp8_e4m3(row[k] * inv)) * sc;
                }
            }
            for g in 0..num_subspaces {
                let s0 = g * subspace_len;
                let s1 = (s0 + subspace_len).min(dim);
                let mut pos_sq = 0.0f32;
                let mut neg_sq = 0.0f32;
                for &x in &w_q[s0..s1] {
                    if x > 0.0 {
                        pos_sq += x * x;
                    } else if x < 0.0 {
                        neg_sq += x * x;
                    }
                }
                pos_norms[v * num_subspaces + g] = pos_sq.sqrt() * (1.0 + 1e-5) + 1e-6;
                neg_norms[v * num_subspaces + g] = neg_sq.sqrt() * (1.0 + 1e-5) + 1e-6;
            }
        }

        Self {
            vocab,
            dim,
            num_subspaces,
            subspace_len,
            pos_norms,
            neg_norms,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub fn num_subspaces(&self) -> usize {
        self.num_subspaces
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CauchyExactArgmaxResult {
    pub best_token: u32,
    pub best_logit: f32,
    pub rows_evaluated: usize,
    pub rows_pruned: usize,
}

#[inline]
fn exact_fp8_ue8m0_row_dot(hidden: &[f32], row: &[f32]) -> f32 {
    let dim = hidden.len();
    let mut acc = 0.0f32;
    for b0 in (0..dim).step_by(32) {
        let b1 = (b0 + 32).min(dim);
        let amax = row[b0..b1].iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let sc = pow2_ceil_ue8m0_scale(amax);
        if sc == 0.0 {
            continue;
        }
        let inv = 1.0 / sc;
        let mut blk_dot = 0.0f32;
        for k in b0..b1 {
            let wq = fp8_e4m3_to_f32(f32_to_fp8_e4m3(row[k] * inv));
            blk_dot += wq * hidden[k];
        }
        acc += blk_dot * sc;
    }
    acc
}

pub fn cpu_lmhead_fp8_cauchy_exact_ref(
    hidden: &[f32],
    w_f32: &[f32],
    index: &CauchySubspaceIndex,
    hot_shortlist_len: usize,
) -> CauchyExactArgmaxResult {
    let vocab = index.vocab;
    let dim = index.dim;
    let ns = index.num_subspaces;
    let slen = index.subspace_len;

    let mut h_pos = vec![0.0f32; ns];
    let mut h_neg = vec![0.0f32; ns];
    for g in 0..ns {
        let s0 = g * slen;
        let s1 = (s0 + slen).min(dim);
        let mut psq = 0.0f32;
        let mut nsq = 0.0f32;
        for &x in &hidden[s0..s1] {
            if x > 0.0 {
                psq += x * x;
            } else if x < 0.0 {
                nsq += x * x;
            }
        }
        h_pos[g] = psq.sqrt();
        h_neg[g] = nsq.sqrt();
    }

    let mut bounds: Vec<(usize, f32)> = (0..vocab)
        .map(|v| {
            let wp = &index.pos_norms[v * ns..(v + 1) * ns];
            let wn = &index.neg_norms[v * ns..(v + 1) * ns];
            let mut ub = 0.0f32;
            for g in 0..ns {
                ub += wp[g] * h_pos[g] + wn[g] * h_neg[g];
            }
            (v, ub)
        })
        .collect();

    let probe_n = hot_shortlist_len.min(vocab);
    bounds.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = 0u32;
    let mut evaluated = 0usize;
    let mut pruned = 0usize;

    for (rank, &(v, ub)) in bounds.iter().enumerate() {
        if rank >= probe_n && ub < best_v {

            pruned += vocab - rank;
            break;
        }
        if ub < best_v {
            pruned += 1;
            continue;
        }
        let val = exact_fp8_ue8m0_row_dot(hidden, &w_f32[v * dim..(v + 1) * dim]);
        evaluated += 1;
        if val > best_v || (val == best_v && (v as u32) < best_i) {
            best_v = val;
            best_i = v as u32;
        }
    }

    CauchyExactArgmaxResult {
        best_token: best_i,
        best_logit: best_v,
        rows_evaluated: evaluated,
        rows_pruned: pruned,
    }
}

pub fn cpu_moe_w1_w2_dense_ref(
    x: &[f32],
    w1: &[f32],
    w2_rowmajor: &[f32],
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let mut mid = vec![0.0f32; hidden_dim];
    for h in 0..hidden_dim {
        let row = &w1[h * in_dim..(h + 1) * in_dim];
        let dot: f32 = x.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
        mid[h] = squared_relu_clamped(dot, 16.0);
    }
    let mut out = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let row = &w2_rowmajor[r * hidden_dim..(r + 1) * hidden_dim];
        out[r] = mid.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
pub struct ZeroSkipW2Result {
    pub output: Vec<f32>,
    pub active_columns_loaded: usize,
    pub skipped_zero_columns: usize,
}

pub fn cpu_moe_w1_w2_colmajor_zero_skip_ref(
    x: &[f32],
    w1: &[f32],
    w2_colmajor: &[f32],
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
) -> ZeroSkipW2Result {
    let mut active_cols = Vec::new();
    let mut active_vals = Vec::new();
    for h in 0..hidden_dim {
        let row = &w1[h * in_dim..(h + 1) * in_dim];
        let dot: f32 = x.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
        let act = squared_relu_clamped(dot, 16.0);
        if act > 0.0 {
            active_cols.push(h);
            active_vals.push(act);
        }
    }

    let mut out = vec![0.0f32; out_dim];
    for (&col, &val) in active_cols.iter().zip(active_vals.iter()) {
        let w_col = &w2_colmajor[col * out_dim..(col + 1) * out_dim];
        for (dst, &w) in out.iter_mut().zip(w_col.iter()) {
            *dst += val * w;
        }
    }

    let active_columns_loaded = active_cols.len();
    ZeroSkipW2Result {
        output: out,
        active_columns_loaded,
        skipped_zero_columns: hidden_dim.saturating_sub(active_columns_loaded),
    }
}

pub fn precompute_fp8_block32_sign_split_norms(
    w_fp8: &[u8],
    w_sc: &[f32],
    vocab: usize,
    k_dim: usize,
    num_subspaces: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n_blk32 = k_dim / 32;
    let sub_len = k_dim / num_subspaces;
    let mut pos_norms = vec![0.0f32; vocab * num_subspaces];
    let mut neg_norms = vec![0.0f32; vocab * num_subspaces];
    for r in 0..vocab {
        for g in 0..num_subspaces {
            let c0 = g * sub_len;
            let c1 = c0 + sub_len;
            let mut psq = 0.0f32;
            let mut nsq = 0.0f32;
            for c in c0..c1 {
                let sc = w_sc[r * n_blk32 + (c / 32)];
                let val = fp8_e4m3_to_f32(w_fp8[r * k_dim + c]) * sc;
                if val > 0.0 {
                    psq += val * val;
                } else if val < 0.0 {
                    nsq += val * val;
                }
            }
            pos_norms[r * num_subspaces + g] = psq.sqrt();
            neg_norms[r * num_subspaces + g] = nsq.sqrt();
        }
    }
    (pos_norms, neg_norms)
}

pub fn lmhead_fp8_block32_full_ref(
    hidden: &[f32],
    w_fp8: &[u8],
    w_sc: &[f32],
    vocab: usize,
    k_dim: usize,
) -> Vec<f32> {
    let n_blk32 = k_dim / 32;
    let mut logits = vec![0.0f32; vocab];
    for (r, out) in logits.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for b in 0..n_blk32 {
            let sc = w_sc[r * n_blk32 + b];
            let mut blk_dot = 0.0f32;
            for j in 0..32 {
                let c = b * 32 + j;
                blk_dot += fp8_e4m3_to_f32(w_fp8[r * k_dim + c]) * hidden[c];
            }
            acc = blk_dot.mul_add(sc, acc);
        }
        *out = acc;
    }
    logits
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fp8Block32CauchyExactResult {
    pub best_token: usize,
    pub best_logit: f32,
    pub rows_evaluated: usize,
    pub rows_skipped: usize,
    pub skip_fraction: f32,
}

pub struct Fp8Block32CauchyMatrix<'a> {
    pub w_fp8: &'a [u8],
    pub w_sc: &'a [f32],
    pub w_pos_norms: &'a [f32],
    pub w_neg_norms: &'a [f32],
    pub vocab: usize,
    pub k_dim: usize,
    pub num_subspaces: usize,
}

pub fn lmhead_fp8_block32_cauchy_exact_ref(
    hidden: &[f32],
    mat: &Fp8Block32CauchyMatrix<'_>,
    hint_tokens: &[usize],
) -> Fp8Block32CauchyExactResult {
    let vocab = mat.vocab;
    let k_dim = mat.k_dim;
    let num_subspaces = mat.num_subspaces;
    let w_fp8 = mat.w_fp8;
    let w_sc = mat.w_sc;
    let w_pos_norms = mat.w_pos_norms;
    let w_neg_norms = mat.w_neg_norms;
    let n_blk32 = k_dim / 32;
    let sub_len = k_dim / num_subspaces;
    let mut h_pos = vec![0.0f32; num_subspaces];
    let mut h_neg = vec![0.0f32; num_subspaces];
    for g in 0..num_subspaces {
        let mut psq = 0.0f32;
        let mut nsq = 0.0f32;
        for &x in &hidden[g * sub_len..(g + 1) * sub_len] {
            if x > 0.0 {
                psq += x * x;
            } else if x < 0.0 {
                nsq += x * x;
            }
        }
        h_pos[g] = psq.sqrt();
        h_neg[g] = nsq.sqrt();
    }

    let eval_row = |r: usize| -> f32 {
        let mut acc = 0.0f32;
        for b in 0..n_blk32 {
            let sc = w_sc[r * n_blk32 + b];
            let mut blk_dot = 0.0f32;
            for j in 0..32 {
                let c = b * 32 + j;
                blk_dot += fp8_e4m3_to_f32(w_fp8[r * k_dim + c]) * hidden[c];
            }
            acc = blk_dot.mul_add(sc, acc);
        }
        acc
    };

    let mut best_token = 0usize;
    let mut best_logit = f32::NEG_INFINITY;
    let mut evaluated = 0usize;
    let mut skipped = 0usize;

    for &ht in hint_tokens {
        if ht < vocab {
            let v = eval_row(ht);
            evaluated += 1;
            if v > best_logit || (v == best_logit && ht < best_token) {
                best_logit = v;
                best_token = ht;
            }
        }
    }

    for r in 0..vocab {
        let mut ub = 0.0f32;
        for g in 0..num_subspaces {
            ub += w_pos_norms[r * num_subspaces + g]
                .mul_add(h_pos[g], w_neg_norms[r * num_subspaces + g] * h_neg[g]);
        }
        if ub.is_finite() && (ub + 1e-3f32) < best_logit {
            skipped += 1;
            continue;
        }
        let v = eval_row(r);
        evaluated += 1;
        if v > best_logit || (v == best_logit && r < best_token) {
            best_logit = v;
            best_token = r;
        }
    }

    Fp8Block32CauchyExactResult {
        best_token,
        best_logit,
        rows_evaluated: evaluated,
        rows_skipped: skipped,
        skip_fraction: skipped as f32 / vocab.max(1) as f32,
    }
}

pub fn moe_w2_rowmajor_zero_skip_ref(
    mid: &[f32],
    w2_rowmajor: &[f32],
    out_dim: usize,
    hidden_dim: usize,
) -> (Vec<f32>, usize, usize) {
    let n_blks = hidden_dim / 32;
    let mut active_blocks = Vec::new();
    for b in 0..n_blks {
        if mid[b * 32..(b + 1) * 32].iter().any(|&v| v != 0.0) {
            active_blocks.push(b);
        }
    }
    let mut out = vec![0.0f32; out_dim];
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &w2_rowmajor[r * hidden_dim..(r + 1) * hidden_dim];
        let mut acc = 0.0f32;
        for &b in &active_blocks {
            for j in 0..32 {
                let c = b * 32 + j;
                acc += row[c] * mid[c];
            }
        }
        *slot = acc;
    }
    (out, active_blocks.len(), n_blks)
}

#[derive(Debug, Clone)]
pub struct Fp8Block32MinPCauchyResult {
    pub logits: Vec<f32>,
    pub rows_evaluated: usize,
    pub rows_skipped: usize,
    pub skip_fraction: f32,
}

pub fn lmhead_fp8_block32_minp_cauchy_exact_ref(
    hidden: &[f32],
    mat: &Fp8Block32CauchyMatrix<'_>,
    hint_tokens: &[usize],
    temperature: f32,
    min_p: f32,
) -> Fp8Block32MinPCauchyResult {
    let vocab = mat.vocab;
    let k_dim = mat.k_dim;
    let num_subspaces = mat.num_subspaces;
    let n_blk32 = k_dim / 32;
    let sub_len = k_dim / num_subspaces;

    let mut h_pos = vec![0.0f32; num_subspaces];
    let mut h_neg = vec![0.0f32; num_subspaces];
    for g in 0..num_subspaces {
        let mut psq = 0.0f32;
        let mut nsq = 0.0f32;
        for &x in &hidden[g * sub_len..(g + 1) * sub_len] {
            if x > 0.0 {
                psq += x * x;
            } else if x < 0.0 {
                nsq += x * x;
            }
        }
        h_pos[g] = psq.sqrt();
        h_neg[g] = nsq.sqrt();
    }

    let eval_row = |r: usize| -> f32 {
        let mut acc = 0.0f32;
        for b in 0..n_blk32 {
            let sc = mat.w_sc[r * n_blk32 + b];
            let mut blk_dot = 0.0f32;
            for j in 0..32 {
                let c = b * 32 + j;
                blk_dot += fp8_e4m3_to_f32(mat.w_fp8[r * k_dim + c]) * hidden[c];
            }
            acc = blk_dot.mul_add(sc, acc);
        }
        acc
    };

    let mut logits = vec![f32::NEG_INFINITY; vocab];
    let mut best_logit = f32::NEG_INFINITY;
    let mut evaluated = 0usize;
    let mut skipped = 0usize;

    for &ht in hint_tokens {
        if ht < vocab {
            let v = eval_row(ht);
            logits[ht] = v;
            evaluated += 1;
            if v > best_logit {
                best_logit = v;
            }
        }
    }

    let min_p_margin = temperature * min_p.ln();
    for (r, slot) in logits.iter_mut().enumerate() {
        if slot.is_finite() {
            continue;
        }
        let mut ub = 0.0f32;
        for g in 0..num_subspaces {
            ub += mat.w_pos_norms[r * num_subspaces + g].mul_add(
                h_pos[g],
                mat.w_neg_norms[r * num_subspaces + g] * h_neg[g],
            );
        }
        let prune_cutoff = best_logit + min_p_margin - 1e-3f32;
        if ub.is_finite() && ub < prune_cutoff {
            skipped += 1;
            continue;
        }
        let v = eval_row(r);
        *slot = v;
        evaluated += 1;
        if v > best_logit {
            best_logit = v;
        }
    }

    Fp8Block32MinPCauchyResult {
        logits,
        rows_evaluated: evaluated,
        rows_skipped: skipped,
        skip_fraction: skipped as f32 / vocab.max(1) as f32,
    }
}

#[derive(Debug, Clone)]
pub struct Fp8SubspaceResidualBounds {
    pub vocab: usize,
    pub k_dim: usize,
    pub rank: usize,
    pub basis_u: Vec<f32>,
    pub proj_c: Vec<f32>,
    pub resid_l2: Vec<f32>,
}

pub fn precompute_fp8_block32_orthonormal_subspace_bounds(
    w_fp8: &[u8],
    w_sc: &[f32],
    basis_u: &[f32],
    vocab: usize,
    k_dim: usize,
    rank: usize,
) -> Fp8SubspaceResidualBounds {
    let n_blk32 = k_dim / 32;
    let mut proj_c = vec![0.0f32; vocab * rank];
    let mut resid_l2 = vec![0.0f32; vocab];
    let mut w_row = vec![0.0f32; k_dim];

    for v in 0..vocab {
        for b in 0..n_blk32 {
            let sc = w_sc[v * n_blk32 + b];
            for j in 0..32 {
                let c = b * 32 + j;
                w_row[c] = fp8_e4m3_to_f32(w_fp8[v * k_dim + c]) * sc;
            }
        }
        let mut total_sq = 0.0f64;
        for &val in &w_row {
            total_sq += (val as f64) * (val as f64);
        }
        let mut proj_sq = 0.0f64;
        for r in 0..rank {
            let u_row = &basis_u[r * k_dim..(r + 1) * k_dim];
            let mut dot = 0.0f64;
            for c in 0..k_dim {
                dot += (u_row[c] as f64) * (w_row[c] as f64);
            }
            proj_c[v * rank + r] = dot as f32;
            proj_sq += dot * dot;
        }

        let perp_sq = (total_sq - proj_sq).max(0.0) + 1e-6 * total_sq;
        resid_l2[v] = perp_sq.sqrt() as f32;
    }

    Fp8SubspaceResidualBounds {
        vocab,
        k_dim,
        rank,
        basis_u: basis_u.to_vec(),
        proj_c,
        resid_l2,
    }
}

pub fn lmhead_fp8_block32_subspace_minp_cauchy_exact_ref(
    hidden: &[f32],
    w_fp8: &[u8],
    w_sc: &[f32],
    bounds: &Fp8SubspaceResidualBounds,
    hint_tokens: &[usize],
    temperature: f32,
    min_p: f32,
) -> Fp8Block32MinPCauchyResult {
    let vocab = bounds.vocab;
    let k_dim = bounds.k_dim;
    let rank = bounds.rank;
    let n_blk32 = k_dim / 32;

    let mut a = vec![0.0f32; rank];
    for (r, a_slot) in a.iter_mut().enumerate() {
        let u_row = &bounds.basis_u[r * k_dim..(r + 1) * k_dim];
        let mut dot = 0.0f64;
        for c in 0..k_dim {
            dot += (u_row[c] as f64) * (hidden[c] as f64);
        }
        *a_slot = dot as f32;
    }
    let mut x_perp_sq = 0.0f64;
    for (c, &hc) in hidden.iter().enumerate() {
        let mut recon = 0.0f64;
        for (r, &ar) in a.iter().enumerate() {
            recon += (bounds.basis_u[r * k_dim + c] as f64) * (ar as f64);
        }
        let diff = (hc as f64) - recon;
        x_perp_sq += diff * diff;
    }
    let x_perp_norm = x_perp_sq.sqrt() as f32;

    let eval_row = |v: usize| -> f32 {
        let mut acc = 0.0f32;
        for b in 0..n_blk32 {
            let sc = w_sc[v * n_blk32 + b];
            let mut blk_dot = 0.0f32;
            for j in 0..32 {
                let c = b * 32 + j;
                blk_dot += fp8_e4m3_to_f32(w_fp8[v * k_dim + c]) * hidden[c];
            }
            acc = blk_dot.mul_add(sc, acc);
        }
        acc
    };

    let mut logits = vec![f32::NEG_INFINITY; vocab];
    let mut best_logit = f32::NEG_INFINITY;
    let mut evaluated = 0usize;
    let mut skipped = 0usize;

    for &ht in hint_tokens {
        if ht < vocab {
            let val = eval_row(ht);
            logits[ht] = val;
            evaluated += 1;
            if val > best_logit {
                best_logit = val;
            }
        }
    }

    let min_p_margin = temperature * min_p.ln();
    for (v, slot) in logits.iter_mut().enumerate() {
        if slot.is_finite() {
            continue;
        }
        let c_row = &bounds.proj_c[v * rank..(v + 1) * rank];
        let mut sub_dot = 0.0f32;
        for r in 0..rank {
            sub_dot = c_row[r].mul_add(a[r], sub_dot);
        }
        let ub = bounds.resid_l2[v].mul_add(x_perp_norm, sub_dot);
        let prune_cutoff = best_logit + min_p_margin - 1e-3f32;
        if ub.is_finite() && ub < prune_cutoff {
            skipped += 1;
            continue;
        }
        let val = eval_row(v);
        *slot = val;
        evaluated += 1;
        if val > best_logit {
            best_logit = val;
        }
    }

    Fp8Block32MinPCauchyResult {
        logits,
        rows_evaluated: evaluated,
        rows_skipped: skipped,
        skip_fraction: skipped as f32 / vocab.max(1) as f32,
    }
}

pub fn wide_res_read_rmsnorm_gemv_ref(
    streams: &[Vec<f32>; 3],
    read_logits: &[f32; 3],
    norm_w: &[f32],
    w_dense: &[f32],
    out_dim: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let d = streams[0].len();
    let w_sm = [
        sigmoid(read_logits[0]),
        sigmoid(read_logits[1]),
        sigmoid(read_logits[2]),
    ];

    let mut mixed = vec![0.0f32; d];
    for c in 0..d {
        mixed[c] = w_sm[0] * streams[0][c] + w_sm[1] * streams[1][c] + w_sm[2] * streams[2][c];
    }
    let ms: f32 = mixed.iter().map(|v| v * v).sum::<f32>() / d as f32;
    let inv_rms = 1.0 / (ms + eps).sqrt();
    let normed: Vec<f32> = mixed
        .iter()
        .zip(norm_w.iter())
        .map(|(&m, &nw)| m * inv_rms * nw)
        .collect();
    let mut unfused = vec![0.0f32; out_dim];
    for (r, out) in unfused.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for c in 0..d {
            acc += w_dense[r * d + c] * normed[c];
        }
        *out = acc;
    }

    let mut fused = vec![0.0f32; out_dim];
    for (r, out) in fused.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for c in 0..d {
            let x_c = (w_sm[0] * streams[0][c]
                + w_sm[1] * streams[1][c]
                + w_sm[2] * streams[2][c])
                * inv_rms
                * norm_w[c];
            acc = w_dense[r * d + c].mul_add(x_c, acc);
        }
        *out = acc;
    }
    (fused, unfused)
}

#[derive(Debug, Clone)]
pub struct MoePrologueMegaGemvResult {
    pub shared_mid: Vec<f32>,
    pub latent_h: Vec<f32>,
    pub router_logits: Vec<f32>,
    pub max_abs_err_vs_separate: f32,
}

pub fn moe_prologue_mega_gemv_ref(
    x: &[f32],
    shared_w1: &[f32],
    shared_rows: usize,
    latent_down: &[f32],
    latent_rows: usize,
    router_w: &[f32],
    router_rows: usize,
) -> MoePrologueMegaGemvResult {
    let d = x.len();
    let total_rows = shared_rows + latent_rows + router_rows;
    let mut mega = vec![0.0f32; total_rows];

    for (row, dst) in mega.iter_mut().enumerate() {
        let w_row = if row < shared_rows {
            &shared_w1[row * d..(row + 1) * d]
        } else if row < shared_rows + latent_rows {
            let lr = row - shared_rows;
            &latent_down[lr * d..(lr + 1) * d]
        } else {
            let rr = row - shared_rows - latent_rows;
            &router_w[rr * d..(rr + 1) * d]
        };
        let mut acc = 0.0f32;
        for c in 0..d {
            acc = w_row[c].mul_add(x[c], acc);
        }
        *dst = if row < shared_rows {
            squared_relu_clamped(acc, 16.0)
        } else {
            acc
        };
    }

    let shared_mid = mega[..shared_rows].to_vec();
    let latent_h = mega[shared_rows..shared_rows + latent_rows].to_vec();
    let router_logits = mega[shared_rows + latent_rows..].to_vec();

    let mut max_err = 0.0f32;
    for r in 0..shared_rows {
        let dot: f32 = (0..d).map(|c| shared_w1[r * d + c] * x[c]).sum();
        max_err = max_err.max((shared_mid[r] - squared_relu_clamped(dot, 16.0)).abs());
    }
    for r in 0..latent_rows {
        let dot: f32 = (0..d).map(|c| latent_down[r * d + c] * x[c]).sum();
        max_err = max_err.max((latent_h[r] - dot).abs());
    }
    for r in 0..router_rows {
        let dot: f32 = (0..d).map(|c| router_w[r * d + c] * x[c]).sum();
        max_err = max_err.max((router_logits[r] - dot).abs());
    }

    MoePrologueMegaGemvResult {
        shared_mid,
        latent_h,
        router_logits,
        max_abs_err_vs_separate: max_err,
    }
}

pub fn moe_epilogue_reduce10_latent_up_wide_write_ref(
    streams_in: &[Vec<f32>; 3],
    pair_out_10: &[Vec<f32>],
    shared_mid: &[f32],
    latent_up: &[f32],
    shared_w2: &[f32],
    write_logits: &[f32; 3],
    ret_logits: &[f32; 3],
) -> f32 {
    let d = streams_in[0].len();
    let lat_dim = pair_out_10[0].len();
    let sh_dim = shared_mid.len();

    let mut reduced = vec![0.0f32; lat_dim];
    for slot in pair_out_10 {
        for j in 0..lat_dim {
            reduced[j] += slot[j];
        }
    }
    let mut delta_ref = vec![0.0f32; d];
    for r in 0..d {
        let mut acc = 0.0f32;
        for j in 0..lat_dim {
            acc += latent_up[r * lat_dim + j] * reduced[j];
        }
        for j in 0..sh_dim {
            acc += shared_w2[r * sh_dim + j] * shared_mid[j];
        }
        delta_ref[r] = acc;
    }
    let mut streams_ref = streams_in.clone();
    wide_residual_write(&mut streams_ref, &delta_ref, write_logits, ret_logits, 0.1);

    let mut streams_fused = streams_in.clone();
    let mut w_write = [0.0f32; 3];
    let mut w_ret = [0.0f32; 3];
    for s in 0..3 {
        w_write[s] = 2.0 * sigmoid(write_logits[s]);
        w_ret[s] = 1.0 - 0.1 * sigmoid(-ret_logits[s]);
    }
    for r in 0..d {
        let mut acc = 0.0f32;
        for j in 0..lat_dim {
            let mut sum10 = 0.0f32;
            for slot in pair_out_10 {
                sum10 += slot[j];
            }
            acc = latent_up[r * lat_dim + j].mul_add(sum10, acc);
        }
        for j in 0..sh_dim {
            acc = shared_w2[r * sh_dim + j].mul_add(shared_mid[j], acc);
        }
        for s in 0..3 {
            streams_fused[s][r] = w_ret[s] * streams_fused[s][r] + w_write[s] * acc;
        }
    }

    let mut max_err = 0.0f32;
    for s in 0..3 {
        for r in 0..d {
            max_err = max_err.max((streams_ref[s][r] - streams_fused[s][r]).abs());
        }
    }
    max_err
}

pub fn splitk_moe_fp4_gemm_ref(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    split_k: usize,
) -> f32 {
    let split_k = split_k.max(1);
    let chunk = k.div_ceil(split_k);
    let mut partial = vec![0.0f32; split_k * m * n];
    for sk in 0..split_k {
        let k0 = sk * chunk;
        let k1 = (k0 + chunk).min(k);
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for kk in k0..k1 {
                    acc = a[row * k + kk].mul_add(b[col * k + kk], acc);
                }
                partial[(sk * m + row) * n + col] = acc;
            }
        }
    }
    let mut max_err = 0.0f32;
    for row in 0..m {
        for col in 0..n {
            let mut ref_v = 0.0f32;
            for kk in 0..k {
                ref_v += a[row * k + kk] * b[col * k + kk];
            }
            let mut sk_v = 0.0f32;
            for sk in 0..split_k {
                sk_v += partial[(sk * m + row) * n + col];
            }
            max_err = max_err.max((ref_v - sk_v).abs());
        }
    }
    max_err
}

pub fn cpu_dsa_sign_aware_superblock_recall_ref() -> (bool, f32, f32) {
    let n_sb = 1024usize;
    let dim = 128usize;
    let needle_sb = 777usize;
    let q = vec![-0.5f32; dim];
    let mut sb_max = vec![0.05f32; n_sb * dim];
    let mut sb_min = vec![-0.05f32; n_sb * dim];
    for d in 0..dim {

        sb_max[needle_sb * dim + d] = -0.05;
        sb_min[needle_sb * dim + d] = -3.5;
    }
    let mut scores = vec![0.0f32; n_sb];
    for sb in 0..n_sb {
        let mut dot = 0.0f32;
        for d in 0..dim {
            let qv = q[d];
            let kv = if qv >= 0.0 {
                sb_max[sb * dim + d]
            } else {
                sb_min[sb * dim + d]
            };
            dot += qv * kv;
        }
        scores[sb] = dot.max(0.0);
    }
    let s_needle = scores[needle_sb];
    let s_bg = scores[0];
    let best_idx = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    (best_idx == needle_sb, s_needle, s_bg)
}

pub fn cpu_moe_w2_block16_mask_zeroskip_ref() -> (f32, f32) {
    let rows = 64usize;
    let inter = 1024usize;
    let n_blk16 = inter / 16;
    let mut state = 987654321u64;
    let mut next_f = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let w: Vec<f32> = (0..rows * inter).map(|_| next_f()).collect();

    let mut x = vec![0.0f32; inter];
    for b in 0..n_blk16 {
        if next_f() > 0.35 {
            for j in 0..16 {
                let v = next_f();
                if v > 0.0 {
                    x[b * 16 + j] = (v * 2.0).min(16.0).powi(2);
                }
            }
        }
    }
    let mut mask = vec![false; n_blk16];
    let mut skipped = 0usize;
    for b in 0..n_blk16 {
        let nz = (0..16).any(|j| x[b * 16 + j] != 0.0);
        mask[b] = nz;
        if !nz {
            skipped += 1;
        }
    }
    let mut max_err = 0.0f32;
    for r in 0..rows {
        let mut ref_acc = 0.0f32;
        let mut skip_acc = 0.0f32;
        for b in 0..n_blk16 {
            for j in 0..16 {
                ref_acc += w[r * inter + b * 16 + j] * x[b * 16 + j];
            }
            if mask[b] {
                for j in 0..16 {
                    skip_acc += w[r * inter + b * 16 + j] * x[b * 16 + j];
                }
            }
        }
        max_err = max_err.max((ref_acc - skip_acc).abs());
    }
    (max_err, skipped as f32 / n_blk16 as f32)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nvfp4PrescreenFp8Result {
    pub missed_survivors: usize,
    pub max_survivor_err: f32,
    pub fp8_pruned_ratio: f32,
}

pub fn cpu_lmhead_nvfp4_prescreen_fp8_exact_ref(
    vocab: usize,
    dim: usize,
    temperature: f32,
    min_p: f32,
    seed: u64,
) -> Nvfp4PrescreenFp8Result {
    let mut st = seed;
    let mut next_f = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let mut w_fp8 = vec![0.0f32; vocab * dim];
    let mut w_nvfp4 = vec![0.0f32; vocab * dim];
    let mut delta_l2 = vec![0.0f32; vocab];

    for (v, d_slot) in delta_l2.iter_mut().enumerate().take(vocab) {
        let mut d2 = 0.0f32;
        for blk in 0..(dim / 16) {
            let base = v * dim + blk * 16;
            let mut amax = 0.0f32;
            for j in 0..16 {
                let val = next_f() * 0.08;
                w_fp8[base + j] = val;
                amax = amax.max(val.abs());
            }
            let sc = (amax / 6.0).max(1e-12);
            for j in 0..16 {
                let q = crate::ncbin_format::e2m1_nibble_to_f32(
                    crate::ncbin_format::f32_to_e2m1_nibble(w_fp8[base + j] / sc),
                ) * sc;
                w_nvfp4[base + j] = q;
                let diff = w_fp8[base + j] - q;
                d2 += diff * diff;
            }
        }
        *d_slot = d2.sqrt();
    }

    let mut x = vec![0.0f32; dim];
    let mut norm34 = 0.0f32;
    for d in 0..dim {
        norm34 += w_fp8[34 * dim + d] * w_fp8[34 * dim + d];
    }
    let inv34 = 1.0 / norm34.sqrt();
    let mut x_norm2 = 0.0f32;
    for d in 0..dim {
        x[d] = w_fp8[34 * dim + d] * inv34 * 24.0 + next_f() * 0.02;
        x_norm2 += x[d] * x[d];
    }
    let x_norm = x_norm2.sqrt();

    let mut exact = vec![0.0f32; vocab];
    let mut max_exact = f32::NEG_INFINITY;
    for v in 0..vocab {
        let mut acc = 0.0f32;
        for d in 0..dim {
            acc += w_fp8[v * dim + d] * x[d];
        }
        exact[v] = acc;
        if acc > max_exact {
            max_exact = acc;
        }
    }

    let margin = temperature * min_p.ln() - 1e-3;
    let best_lb = exact[34];
    let mut evaluated_fp8 = 0usize;
    let mut approx_out = vec![f32::NEG_INFINITY; vocab];
    for v in 0..vocab {
        let mut d_nv = 0.0f32;
        for d in 0..dim {
            d_nv += w_nvfp4[v * dim + d] * x[d];
        }
        let ub = d_nv + delta_l2[v] * x_norm;
        if ub >= best_lb + margin {
            evaluated_fp8 += 1;
            approx_out[v] = exact[v];
        }
    }

    let thresh = max_exact + temperature * min_p.ln();
    let mut missed = 0usize;
    let mut max_err = 0.0f32;
    for v in 0..vocab {
        if exact[v] >= thresh {
            if !approx_out[v].is_finite() {
                missed += 1;
            } else {
                max_err = max_err.max((exact[v] - approx_out[v]).abs());
            }
        }
    }
    Nvfp4PrescreenFp8Result {
        missed_survivors: missed,
        max_survivor_err: max_err,
        fp8_pruned_ratio: 1.0 - (evaluated_fp8 as f32 / vocab as f32),
    }
}
