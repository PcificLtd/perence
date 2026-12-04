//! Exact Qwen4-35B-A3B layer building blocks parameterized by `Qwen4Config`:
//! - `HyperConnectionLayer` (4-stream residual mixing with low-rank dynamic weights + RMSNorm)
//! - `PleEngramLayer` (SSD-backed `EngramTable` n-gram lookup + fused PLE gate + causal short 1D conv)
//! - `LinearAttentionLayer` (Gated DeltaNet over BF16 recurrent state in `SsmStatePool` + causal conv)
//! - `FullAttentionLayer` (Partial RoPE + paged BF16/FP8 KV scatter + QSA sparse attention + layer-ready callback)
//! - `SparseMoeBlock` (routed top-k experts + shared expert via NVFP4 `fused_swiglu_nvfp4_gemv`)

use half::bf16;
use qwen4_cache::kv_pool::KvPageId;
use qwen4_core::{KvCacheDType, LayerKind, NVFP4_GROUP_SIZE, Qwen4Config};
use qwen4_kernels::{
    LinearAttnBf16Io, LinearAttnParams, Nvfp4Matrix, Nvfp4WeightView, PLE_CLAMP_EPS,
    PartialRopeKvIo, PartialRopeKvParams, PleGateParams, QsaSparseAttnIo, QsaSparseAttnParams,
    RmsNormHcMixParams, decode_fp8_e4m3, decode_nvfp4_e2m1, encode_fp8_e4m3,
    fused_linear_attn_step_bf16_state, fused_partial_rope_kv_scatter, fused_ple_gate_value,
    fused_rmsnorm_hc_mix, fused_swiglu_nvfp4_gemv, qsa_sparse_attention,
};
use qwen4_weights::{EngramTable, NgramHasher, fp8_e4m3_to_f32};

use crate::{ModelError, Result};

/// Deterministic SplitMix64 PRNG for reproducible synthetic weight initialization.
#[derive(Debug, Clone)]
pub(crate) struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-scale, +scale]`.
    pub(crate) fn next_f32_signed(&mut self, scale: f32) -> f32 {
        let bits = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (bits * 2.0 - 1.0) * scale
    }

    pub(crate) fn matrix(&mut self, rows: usize, cols: usize, gain: f32) -> Vec<f32> {
        let scale = gain / (cols.max(1) as f32).sqrt();
        let mut out = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            out.push(self.next_f32_signed(scale));
        }
        out
    }

    pub(crate) fn nvfp4_matrix(
        &mut self,
        rows: usize,
        cols: usize,
        gain: f32,
    ) -> Result<Nvfp4Matrix> {
        let raw = self.matrix(rows, cols, gain);
        Ok(Nvfp4Matrix::quantize(rows, cols, &raw)?)
    }
}

/// Computes `y = W * x` for row-major `W: [rows, cols]` and `x: [cols]`.
#[inline]
pub(crate) fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    for (r, out_slot) in out.iter_mut().enumerate().take(rows) {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        *out_slot = acc;
    }
}

/// Computes `Y = X * W^T` for `X: [num_tokens, cols]` and `W: [rows, cols]` -> `Y: [num_tokens, rows]`.
pub(crate) fn matmul_batch(
    w: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    num_tokens: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; num_tokens * rows];
    for t in 0..num_tokens {
        matvec(
            w,
            rows,
            cols,
            &x[t * cols..(t + 1) * cols],
            &mut out[t * rows..(t + 1) * rows],
        );
    }
    out
}

/// Dequantized NVFP4 block-16 GEMV matching `qwen4_kernels::fused_swiglu_nvfp4_gemv` numerics.
pub(crate) fn nvfp4_gemv(x: &[f32], mat: &Nvfp4WeightView<'_>, out: &mut [f32]) -> Result<()> {
    if x.len() != mat.cols || out.len() != mat.rows {
        return Err(ModelError::ShapeMismatch(format!(
            "nvfp4_gemv mismatch: mat={}x{}, x={}, out={}",
            mat.rows,
            mat.cols,
            x.len(),
            out.len()
        )));
    }
    let groups = mat.cols / NVFP4_GROUP_SIZE;
    let bytes_per_row = mat.cols / 2;

    for (r, out_slot) in out.iter_mut().enumerate().take(mat.rows) {
        let packed = &mat.packed_weights[r * bytes_per_row..(r + 1) * bytes_per_row];
        let scales = &mat.block_scales[r * groups..(r + 1) * groups];
        let mut acc = 0.0f32;

        for g in 0..groups {
            let eff_scale = decode_fp8_e4m3(scales[g]) * mat.tensor_scale;
            let x_blk = &x[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE];
            let byte_base = g * (NVFP4_GROUP_SIZE / 2);
            let mut blk_sum = 0.0f32;
            for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                let b = packed[byte_base + pair];
                blk_sum += decode_nvfp4_e2m1(b & 0x0F) * x_blk[pair * 2]
                    + decode_nvfp4_e2m1((b >> 4) & 0x0F) * x_blk[pair * 2 + 1];
            }
            acc += blk_sum * eff_scale;
        }
        *out_slot = acc;
    }
    Ok(())
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

pub(crate) fn rms_norm_vec(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let h = x.len();
    let mut sum_sq = 0.0f64;
    for &v in x {
        sum_sq += f64::from(v) * f64::from(v);
    }
    let inv_rms = (1.0 / (sum_sq / (h as f64) + f64::from(eps)).sqrt()) as f32;
    for d in 0..h {
        out[d] = x[d] * inv_rms * weight[d];
    }
}

/// Output of `HyperConnectionLayer::gather_and_norm`, carrying both the RMSNorm'd sublayer input
/// and the per-token dynamic scatter/residual coefficients needed to distribute the sublayer output.
#[derive(Debug, Clone)]
pub struct HcGatherOutput {
    pub normed_input: Vec<f32>,
    pub beta_out: Vec<f32>,
    pub h_res: Vec<f32>,
}

/// 4-stream Hyper-Connections layer (`hc_count = 4`, `hc_lowrank = 256`) calling
/// `qwen4_kernels::fused_rmsnorm_hc_mix` to gather streams and distributing sublayer updates back
/// across all `hc_count` residual streams.
#[derive(Debug, Clone)]
pub struct HyperConnectionLayer {
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub hidden_size: usize,
    pub rms_norm_eps: f32,
    pub norm_weight: Vec<f32>,
    pub down_proj: Vec<f32>,
    pub up_in: Vec<f32>,
    pub base_in: Vec<f32>,
    pub up_out: Vec<f32>,
    pub base_out: Vec<f32>,
    pub up_res: Vec<f32>,
    pub base_res: Vec<f32>,
}

impl HyperConnectionLayer {
    pub(crate) fn new_synthetic(config: &Qwen4Config, rng: &mut DeterministicRng) -> Self {
        let hc = config.hc_count;
        let lr = config.hc_lowrank;
        let h = config.hidden_size;

        let mut base_in = vec![1.0 / (hc as f32); hc];
        for (i, w) in base_in.iter_mut().enumerate() {
            *w += 0.02 * (i as f32);
        }
        let base_out = vec![1.0 / (hc as f32); hc];
        // Initialize base_res diagonally dominant so residual streams remain well-conditioned across 40 layers
        let mut base_res = vec![0.0f32; hc * hc];
        for r in 0..hc {
            for c in 0..hc {
                base_res[r * hc + c] = if r == c { 2.5 } else { 0.0 };
            }
        }

        Self {
            hc_count: hc,
            hc_lowrank: lr,
            hidden_size: h,
            rms_norm_eps: config.rms_norm_eps,
            norm_weight: vec![1.0; h],
            down_proj: rng.matrix(lr, h, 0.25),
            up_in: rng.matrix(hc, lr, 0.15),
            base_in,
            up_out: rng.matrix(hc, lr, 0.15),
            base_out,
            up_res: rng.matrix(hc * hc, lr, 0.15),
            base_res,
        }
    }

    /// Gathers `hc_count` residual streams per token using low-rank dynamic weights and runs
    /// `qwen4_kernels::fused_rmsnorm_hc_mix`.
    pub fn gather_and_norm(&self, streams: &[f32], num_tokens: usize) -> Result<HcGatherOutput> {
        let hc = self.hc_count;
        let h = self.hidden_size;
        let lr = self.hc_lowrank;
        if streams.len() != num_tokens * hc * h {
            return Err(ModelError::ShapeMismatch(format!(
                "HC streams expected {}, got {}",
                num_tokens * hc * h,
                streams.len()
            )));
        }

        let mut alpha_in = vec![0.0f32; num_tokens * hc];
        let mut beta_out = vec![0.0f32; num_tokens * hc];
        let mut h_res = vec![0.0f32; num_tokens * hc * hc];

        let mut mean_stream = vec![0.0f32; h];
        let mut lowrank = vec![0.0f32; lr];
        let mut raw_res = vec![0.0f32; hc * hc];

        for t in 0..num_tokens {
            mean_stream.fill(0.0);
            let s_base = t * hc * h;
            let inv_hc = 1.0 / (hc as f32);
            for s in 0..hc {
                let slice = &streams[s_base + s * h..s_base + (s + 1) * h];
                for d in 0..h {
                    mean_stream[d] += slice[d] * inv_hc;
                }
            }

            // Low-rank dynamic coefficient projection: z = tanh(down_proj * mean_stream)
            matvec(&self.down_proj, lr, h, &mean_stream, &mut lowrank);
            for z in &mut lowrank {
                *z = z.tanh();
            }

            matvec(
                &self.up_in,
                hc,
                lr,
                &lowrank,
                &mut alpha_in[t * hc..(t + 1) * hc],
            );
            for s in 0..hc {
                alpha_in[t * hc + s] += self.base_in[s];
            }

            matvec(
                &self.up_out,
                hc,
                lr,
                &lowrank,
                &mut beta_out[t * hc..(t + 1) * hc],
            );
            for s in 0..hc {
                beta_out[t * hc + s] = sigmoid(beta_out[t * hc + s] + self.base_out[s]);
            }

            matvec(&self.up_res, hc * hc, lr, &lowrank, &mut raw_res);
            // Row-wise softmax normalization on H_res guarantees convex residual mixing stability
            let res_dst = &mut h_res[t * hc * hc..(t + 1) * hc * hc];
            for r in 0..hc {
                let mut row_max = f32::NEG_INFINITY;
                for c in 0..hc {
                    let val = self.base_res[r * hc + c] + raw_res[r * hc + c];
                    res_dst[r * hc + c] = val;
                    if val > row_max {
                        row_max = val;
                    }
                }
                let mut denom = 0.0f32;
                for c in 0..hc {
                    let e = (res_dst[r * hc + c] - row_max).exp();
                    res_dst[r * hc + c] = e;
                    denom += e;
                }
                let inv_denom = 1.0 / denom;
                for c in 0..hc {
                    res_dst[r * hc + c] *= inv_denom;
                }
            }
        }

        let mut normed_input = vec![0.0f32; num_tokens * h];
        let params = RmsNormHcMixParams {
            num_tokens,
            hc_count: hc,
            hidden_size: h,
            eps: self.rms_norm_eps,
        };
        fused_rmsnorm_hc_mix(&params, streams, &alpha_in, &self.norm_weight, &mut normed_input)?;

        Ok(HcGatherOutput {
            normed_input,
            beta_out,
            h_res,
        })
    }

    /// Distributes `sublayer_out` back across the `hc_count` residual streams using the dynamic
    /// `h_res` stream mixing matrix and `beta_out` scatter weights.
    pub fn distribute_update(
        &self,
        streams: &mut [f32],
        gather: &HcGatherOutput,
        sublayer_out: &[f32],
        num_tokens: usize,
    ) -> Result<()> {
        let hc = self.hc_count;
        let h = self.hidden_size;
        if streams.len() != num_tokens * hc * h || sublayer_out.len() != num_tokens * h {
            return Err(ModelError::ShapeMismatch(
                "HC distribute_update shape mismatch".to_string(),
            ));
        }

        let mut next_streams = vec![0.0f32; hc * h];
        for t in 0..num_tokens {
            let s_base = t * hc * h;
            let old = &streams[s_base..s_base + hc * h];
            let sub = &sublayer_out[t * h..(t + 1) * h];
            let res = &gather.h_res[t * hc * hc..(t + 1) * hc * hc];
            let beta = &gather.beta_out[t * hc..(t + 1) * hc];

            next_streams.fill(0.0);
            for dst in 0..hc {
                let dst_slice = &mut next_streams[dst * h..(dst + 1) * h];
                let b = beta[dst];
                for src in 0..hc {
                    let w = res[dst * hc + src];
                    let src_slice = &old[src * h..(src + 1) * h];
                    for d in 0..h {
                        dst_slice[d] += w * src_slice[d];
                    }
                }
                for d in 0..h {
                    dst_slice[d] += b * sub[d];
                }
            }
            streams[s_base..s_base + hc * h].copy_from_slice(&next_streams);
        }
        Ok(())
    }
}

/// PLE / Engram n-gram lookup layer (active at `ple_layer_ids = [2]`):
/// performs multi-head n-gram lookup against `qwen4_weights::EngramTable`, applies
/// `qwen4_kernels::fused_ple_gate_value`, and runs causal short 1D depthwise convolution.
#[derive(Debug, Clone)]
pub struct PleEngramLayer {
    pub layer_idx: usize,
    pub hidden_size: usize,
    pub ple_embed_dim: usize,
    pub conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub rms_norm_eps: f32,
    pub engram_scale: f32,
    fallback_table_fp8: Vec<u8>,
    fallback_num_rows: usize,
    pub key_proj: Vec<f32>,
    pub value_proj: Vec<f32>,
    pub gate_proj: Vec<f32>,
    pub norm_weight: Vec<f32>,
    pub conv_weight: Vec<f32>,
    pub out_proj: Vec<f32>,
}

impl PleEngramLayer {
    pub(crate) fn new_synthetic(
        layer_idx: usize,
        config: &Qwen4Config,
        rng: &mut DeterministicRng,
    ) -> Self {
        let h = config.hidden_size;
        let ple_dim = config.ple_embed_dim;
        let k = config.ple_conv_kernel_size;
        let fallback_num_rows = 64usize;
        let mut fallback_table_fp8 = Vec::with_capacity(fallback_num_rows * ple_dim);
        for _ in 0..(fallback_num_rows * ple_dim) {
            let v = rng.next_f32_signed(0.5);
            fallback_table_fp8.push(encode_fp8_e4m3(v));
        }

        Self {
            layer_idx,
            hidden_size: h,
            ple_embed_dim: ple_dim,
            conv_kernel_size: k,
            ngram_size: config.ngram_size,
            heads_per_ngram: config.heads_per_ngram,
            rms_norm_eps: config.rms_norm_eps,
            engram_scale: 0.25,
            fallback_table_fp8,
            fallback_num_rows,
            key_proj: rng.matrix(h, ple_dim, 0.3),
            value_proj: rng.matrix(h, ple_dim, 0.3),
            gate_proj: rng.matrix(h, h, 0.3),
            norm_weight: vec![1.0; h],
            conv_weight: rng.matrix(h, k, 0.35),
            out_proj: rng.matrix(h, h, 0.25),
        }
    }

    pub fn conv_state_len(&self) -> usize {
        self.hidden_size * self.conv_kernel_size
    }

    /// Runs PLE n-gram lookup, fused PLE gating (`fused_ple_gate_value`), and causal short 1D conv.
    /// `history_prefix` holds token IDs already processed prior to `new_tokens` so n-gram windows
    /// match identically between full prefill and incremental decode.
    pub fn forward(
        &self,
        hidden: &[f32],
        history_prefix: &[u32],
        new_tokens: &[u32],
        conv_state: &mut [f32],
        engram_table: Option<&EngramTable>,
    ) -> Result<Vec<f32>> {
        let num_tokens = new_tokens.len();
        let h = self.hidden_size;
        let ple_dim = self.ple_embed_dim;
        let k = self.conv_kernel_size;

        if hidden.len() != num_tokens * h {
            return Err(ModelError::ShapeMismatch(format!(
                "PLE hidden len expected {}, got {}",
                num_tokens * h,
                hidden.len()
            )));
        }
        if conv_state.len() != self.conv_state_len() {
            return Err(ModelError::ShapeMismatch(format!(
                "PLE conv_state len expected {}, got {}",
                self.conv_state_len(),
                conv_state.len()
            )));
        }
        if let Some(table) = engram_table
            && table.row_bytes() != ple_dim
        {
            return Err(ModelError::ShapeMismatch(format!(
                "EngramTable row_bytes {} != ple_embed_dim {}",
                table.row_bytes(),
                ple_dim
            )));
        }

        let num_rows = engram_table
            .map(EngramTable::num_rows)
            .unwrap_or(self.fallback_num_rows);
        let hasher = NgramHasher::new(self.ngram_size, self.heads_per_ngram, num_rows)?;

        let mut gate_buf = vec![0.0f32; num_tokens * h];
        let mut value_buf = vec![0.0f32; num_tokens * h];
        let mut engram_vec = vec![0.0f32; ple_dim];
        let mut key_raw = vec![0.0f32; h];
        let mut key_norm = vec![0.0f32; h];
        let mut h_gate_raw = vec![0.0f32; h];
        let mut h_gate_norm = vec![0.0f32; h];
        let mut window = vec![0u32; self.ngram_size];

        let inv_heads = 1.0 / (self.heads_per_ngram as f32);
        let prefix_len = history_prefix.len();

        for (t, &_tok) in new_tokens.iter().enumerate() {
            // Reconstruct exact left-padded n-gram window ending at global position `prefix_len + t`
            window.fill(0);
            let global_pos = prefix_len + t;
            let avail = (global_pos + 1).min(self.ngram_size);
            let dst_start = self.ngram_size - avail;
            for offset in 0..avail {
                let src_idx = global_pos + 1 - avail + offset;
                window[dst_start + offset] = if src_idx < prefix_len {
                    history_prefix[src_idx]
                } else {
                    new_tokens[src_idx - prefix_len]
                };
            }

            let row_indices = hasher.hash_ngram(&window);
            engram_vec.fill(0.0);
            for &row_idx in &row_indices {
                if let Some(table) = engram_table {
                    let row = table.lookup_row_f32(row_idx, self.engram_scale)?;
                    for d in 0..ple_dim {
                        engram_vec[d] += row[d] * inv_heads;
                    }
                } else {
                    let row = &self.fallback_table_fp8[row_idx * ple_dim..(row_idx + 1) * ple_dim];
                    for d in 0..ple_dim {
                        engram_vec[d] += fp8_e4m3_to_f32(row[d]) * self.engram_scale * inv_heads;
                    }
                }
            }

            let h_t = &hidden[t * h..(t + 1) * h];
            matvec(&self.key_proj, h, ple_dim, &engram_vec, &mut key_raw);
            matvec(
                &self.value_proj,
                h,
                ple_dim,
                &engram_vec,
                &mut value_buf[t * h..(t + 1) * h],
            );
            matvec(&self.gate_proj, h, h, h_t, &mut h_gate_raw);

            rms_norm_vec(&key_raw, &self.norm_weight, self.rms_norm_eps, &mut key_norm);
            rms_norm_vec(
                &h_gate_raw,
                &self.norm_weight,
                self.rms_norm_eps,
                &mut h_gate_norm,
            );

            let gate_dst = &mut gate_buf[t * h..(t + 1) * h];
            for d in 0..h {
                gate_dst[d] = h_gate_norm[d] * key_norm[d];
            }
        }

        let mut gated = vec![0.0f32; num_tokens * h];
        fused_ple_gate_value(
            &PleGateParams {
                num_tokens,
                hidden_size: h,
                eps: PLE_CLAMP_EPS,
            },
            &gate_buf,
            &value_buf,
            &mut gated,
        )?;

        // Causal short 1D depthwise convolution over gated outputs, updating persistent `conv_state`.
        let mut conv_out = vec![0.0f32; num_tokens * h];
        for t in 0..num_tokens {
            let g_t = &gated[t * h..(t + 1) * h];
            let c_t = &mut conv_out[t * h..(t + 1) * h];
            for d in 0..h {
                let st = &mut conv_state[d * k..(d + 1) * k];
                for tap in 0..(k - 1) {
                    st[tap] = st[tap + 1];
                }
                st[k - 1] = g_t[d];

                let w = &self.conv_weight[d * k..(d + 1) * k];
                let mut acc = 0.0f32;
                for tap in 0..k {
                    acc += w[tap] * st[tap];
                }
                c_t[d] = silu(acc);
            }
        }

        Ok(matmul_batch(&self.out_proj, h, h, &conv_out, num_tokens))
    }
}

/// Linear-attention (Gated DeltaNet) layer (30 of 40 layers in Qwen4-35B-A3B).
/// Updates persistent BF16 recurrent state + BF16 causal conv window stored in `SsmStatePool`.
#[derive(Debug, Clone)]
pub struct LinearAttentionLayer {
    pub layer_idx: usize,
    pub linear_slot_idx: usize,
    pub hidden_size: usize,
    pub num_k_heads: usize,
    pub key_dim: usize,
    pub num_v_heads: usize,
    pub val_dim: usize,
    pub conv_kernel_dim: usize,
    pub rms_norm_eps: f32,
    pub qkv_proj: Vec<f32>,
    pub decay_proj: Vec<f32>,
    pub beta_proj: Vec<f32>,
    pub conv_weight: Vec<f32>,
    pub out_norm_weight: Vec<f32>,
    pub o_proj: Vec<f32>,
}

impl LinearAttentionLayer {
    pub(crate) fn new_synthetic(
        layer_idx: usize,
        linear_slot_idx: usize,
        config: &Qwen4Config,
        rng: &mut DeterministicRng,
    ) -> Self {
        let h = config.hidden_size;
        let qkv_dim = config.linear_num_key_heads * config.linear_key_head_dim * 2
            + config.linear_num_value_heads * config.linear_value_head_dim;
        let v_total = config.linear_num_value_heads * config.linear_value_head_dim;

        Self {
            layer_idx,
            linear_slot_idx,
            hidden_size: h,
            num_k_heads: config.linear_num_key_heads,
            key_dim: config.linear_key_head_dim,
            num_v_heads: config.linear_num_value_heads,
            val_dim: config.linear_value_head_dim,
            conv_kernel_dim: config.linear_conv_kernel_dim,
            rms_norm_eps: config.rms_norm_eps,
            qkv_proj: rng.matrix(qkv_dim, h, 0.35),
            decay_proj: rng.matrix(config.linear_num_value_heads, h, 0.25),
            beta_proj: rng.matrix(config.linear_num_value_heads, h, 0.25),
            conv_weight: rng.matrix(qkv_dim, config.linear_conv_kernel_dim, 0.4),
            out_norm_weight: vec![1.0; config.linear_value_head_dim],
            o_proj: rng.matrix(h, v_total, 0.3),
        }
    }

    pub fn qkv_dim(&self) -> usize {
        self.num_k_heads * self.key_dim * 2 + self.num_v_heads * self.val_dim
    }

    pub fn ssm_state_elems(&self) -> usize {
        self.num_v_heads * self.key_dim * self.val_dim
    }

    pub fn conv_state_elems(&self) -> usize {
        self.qkv_dim() * self.conv_kernel_dim
    }

    /// Executes chunked prefill or multi-token DFlash2 verify step against this layer's
    /// persistent BF16 `ssm_state` and `conv_state` slices.
    pub fn forward(
        &self,
        x: &[f32],
        num_tokens: usize,
        ssm_state_bf16: &mut [bf16],
        conv_state_bf16: &mut [bf16],
    ) -> Result<Vec<f32>> {
        let h = self.hidden_size;
        let qkv_dim = self.qkv_dim();
        let k_len = self.num_k_heads * self.key_dim;
        let v_len = self.num_v_heads * self.val_dim;
        let conv_k = self.conv_kernel_dim;

        if x.len() != num_tokens * h {
            return Err(ModelError::ShapeMismatch(format!(
                "linear attn input expected {}, got {}",
                num_tokens * h,
                x.len()
            )));
        }
        if ssm_state_bf16.len() != self.ssm_state_elems() {
            return Err(ModelError::ShapeMismatch(format!(
                "linear attn ssm_state expected {}, got {}",
                self.ssm_state_elems(),
                ssm_state_bf16.len()
            )));
        }
        if conv_state_bf16.len() != self.conv_state_elems() {
            return Err(ModelError::ShapeMismatch(format!(
                "linear attn conv_state expected {}, got {}",
                self.conv_state_elems(),
                conv_state_bf16.len()
            )));
        }

        let qkv_raw = matmul_batch(&self.qkv_proj, qkv_dim, h, x, num_tokens);
        let mut decay = matmul_batch(&self.decay_proj, self.num_v_heads, h, x, num_tokens);
        let mut beta = matmul_batch(&self.beta_proj, self.num_v_heads, h, x, num_tokens);
        for d in &mut decay {
            // Stable positive decay in (0.5, 0.95)
            *d = 0.5 + 0.45 * sigmoid(*d);
        }
        for b in &mut beta {
            *b = sigmoid(*b);
        }

        // Depthwise causal short 1D conv updating BF16 conv_state token-by-token
        let mut q = vec![0.0f32; num_tokens * k_len];
        let mut k = vec![0.0f32; num_tokens * k_len];
        let mut v = vec![0.0f32; num_tokens * v_len];
        let mut conv_token = vec![0.0f32; qkv_dim];

        for t in 0..num_tokens {
            let raw_t = &qkv_raw[t * qkv_dim..(t + 1) * qkv_dim];
            for c in 0..qkv_dim {
                let st = &mut conv_state_bf16[c * conv_k..(c + 1) * conv_k];
                for tap in 0..(conv_k - 1) {
                    st[tap] = st[tap + 1];
                }
                st[conv_k - 1] = bf16::from_f32(raw_t[c]);

                let w = &self.conv_weight[c * conv_k..(c + 1) * conv_k];
                let mut acc = 0.0f32;
                for tap in 0..conv_k {
                    acc += w[tap] * st[tap].to_f32();
                }
                conv_token[c] = silu(acc);
            }

            let q_dst = &mut q[t * k_len..(t + 1) * k_len];
            let k_dst = &mut k[t * k_len..(t + 1) * k_len];
            let v_dst = &mut v[t * v_len..(t + 1) * v_len];
            q_dst.copy_from_slice(&conv_token[..k_len]);
            k_dst.copy_from_slice(&conv_token[k_len..2 * k_len]);
            v_dst.copy_from_slice(&conv_token[2 * k_len..]);

            // L2-normalize Q and K per key head for Gated DeltaNet numerical stability
            for kh in 0..self.num_k_heads {
                l2_normalize_in_place(&mut q_dst[kh * self.key_dim..(kh + 1) * self.key_dim], 1e-6);
                l2_normalize_in_place(&mut k_dst[kh * self.key_dim..(kh + 1) * self.key_dim], 1e-6);
            }
        }

        let mut attn_out = vec![0.0f32; num_tokens * v_len];
        let params = LinearAttnParams {
            num_tokens,
            num_k_heads: self.num_k_heads,
            num_v_heads: self.num_v_heads,
            key_dim: self.key_dim,
            val_dim: self.val_dim,
            scale: 1.0 / (self.key_dim as f32).sqrt(),
        };
        let mut io = LinearAttnBf16Io {
            q: &q,
            k: &k,
            v: &v,
            decay: &decay,
            beta: &beta,
            state_bf16: ssm_state_bf16,
            out: &mut attn_out,
        };
        fused_linear_attn_step_bf16_state(&params, &mut io)?;

        // Per-head RMSNorm on linear attention output before output projection
        let mut normed_out = vec![0.0f32; num_tokens * v_len];
        for t in 0..num_tokens {
            for vh in 0..self.num_v_heads {
                let start = (t * self.num_v_heads + vh) * self.val_dim;
                let end = start + self.val_dim;
                rms_norm_vec(
                    &attn_out[start..end],
                    &self.out_norm_weight,
                    self.rms_norm_eps,
                    &mut normed_out[start..end],
                );
            }
        }

        Ok(matmul_batch(&self.o_proj, h, v_len, &normed_out, num_tokens))
    }
}

fn l2_normalize_in_place(vec: &mut [f32], eps: f32) {
    let mut sum_sq = 0.0f64;
    for &v in vec.iter() {
        sum_sq += f64::from(v) * f64::from(v);
    }
    let inv = (1.0 / (sum_sq + f64::from(eps)).sqrt()) as f32;
    for v in vec.iter_mut() {
        *v *= inv;
    }
}

/// Full-attention QSA layer (10 of 40 layers `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`).
/// Runs Partial RoPE + paged BF16/FP8 KV scatter, fires the layer-wise completion callback for
/// immediate 1P1D RDMA pipelining, and executes FP8-indexed QSA sparse FlashAttention.
#[derive(Debug, Clone)]
pub struct FullAttentionLayer {
    pub layer_idx: usize,
    pub full_slot_idx: usize,
    pub hidden_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub indexer_q_proj: Vec<f32>,
    pub indexer_w_proj: Vec<f32>,
    pub indexer_k_proj: Vec<f32>,
}

/// Runtime context passed into `FullAttentionLayer::forward`.
pub struct FullAttnContext<'a> {
    pub positions: &'a [u32],
    pub page_table: &'a [usize],
    pub kv_pages: &'a [KvPageId],
    pub page_size: usize,
    pub kv_dtype: KvCacheDType,
    pub k_cache: &'a mut [bf16],
    pub v_cache: &'a mut [bf16],
}

impl FullAttentionLayer {
    pub(crate) fn new_synthetic(
        layer_idx: usize,
        full_slot_idx: usize,
        config: &Qwen4Config,
        rng: &mut DeterministicRng,
    ) -> Self {
        let h = config.hidden_size;
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let idx_q_dim = config.indexer_n_heads * config.indexer_head_dim;

        Self {
            layer_idx,
            full_slot_idx,
            hidden_size: h,
            num_q_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            rotary_dim: config.rotary_dim(),
            rope_theta: config.rope_theta,
            indexer_n_heads: config.indexer_n_heads,
            indexer_head_dim: config.indexer_head_dim,
            indexer_budget: config.indexer_budget,
            indexer_compress_ratio: config.indexer_compress_ratio,
            q_proj: rng.matrix(q_dim, h, 0.35),
            k_proj: rng.matrix(kv_dim, h, 0.35),
            v_proj: rng.matrix(kv_dim, h, 0.35),
            o_proj: rng.matrix(h, q_dim, 0.3),
            indexer_q_proj: rng.matrix(idx_q_dim, h, 0.3),
            indexer_w_proj: rng.matrix(config.indexer_n_heads, h, 0.25),
            indexer_k_proj: rng.matrix(config.indexer_head_dim, kv_dim, 0.3),
        }
    }

    /// Executes Partial RoPE + paged BF16/FP8 KV scatter, invokes `on_kv_layer_ready`,
    /// and computes QSA sparse FlashAttention + output projection.
    pub fn forward<F>(
        &self,
        x: &[f32],
        ctx: &mut FullAttnContext<'_>,
        on_kv_layer_ready: &mut F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(usize, &[KvPageId]),
    {
        let positions = ctx.positions;
        let page_table = ctx.page_table;
        let kv_pages = ctx.kv_pages;
        let page_size = ctx.page_size;
        let kv_dtype = ctx.kv_dtype;
        let k_cache = &mut *ctx.k_cache;
        let v_cache = &mut *ctx.v_cache;
        let num_tokens = positions.len();
        let h = self.hidden_size;
        let q_dim = self.num_q_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;

        if x.len() != num_tokens * h {
            return Err(ModelError::ShapeMismatch(format!(
                "full attn input expected {}, got {}",
                num_tokens * h,
                x.len()
            )));
        }

        let mut q = matmul_batch(&self.q_proj, q_dim, h, x, num_tokens);
        let mut k = matmul_batch(&self.k_proj, kv_dim, h, x, num_tokens);
        let v = matmul_batch(&self.v_proj, kv_dim, h, x, num_tokens);

        let mut slot_mapping = Vec::with_capacity(num_tokens);
        for &pos in positions {
            let p = pos as usize;
            let logical_page = p / page_size;
            let phys_page = *page_table.get(logical_page).ok_or_else(|| {
                ModelError::InvalidState(format!(
                    "page_table len {} too small for position {p} (page_size={page_size})",
                    page_table.len()
                ))
            })?;
            slot_mapping.push(phys_page * page_size + (p % page_size));
        }

        let rope_params = PartialRopeKvParams {
            num_tokens,
            num_q_heads: self.num_q_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            rotary_dim: self.rotary_dim,
            rope_theta: self.rope_theta,
        };
        let mut rope_io = PartialRopeKvIo {
            q: &mut q,
            k: &mut k,
            v: &v,
            positions,
            slot_mapping: &slot_mapping,
            k_cache,
            v_cache,
        };
        fused_partial_rope_kv_scatter(&rope_params, &mut rope_io)?;

        // When configured for FP8 E4M3 KV cache, apply exact FP8 quantization to the scattered slots
        // so attention reads the exact FP8-quantized KV values that will be transferred over RDMA.
        if kv_dtype == KvCacheDType::FP8E4M3 {
            for &slot in &slot_mapping {
                let base = slot * kv_dim;
                for i in 0..kv_dim {
                    let kq = decode_fp8_e4m3(encode_fp8_e4m3(k_cache[base + i].to_f32()));
                    let vq = decode_fp8_e4m3(encode_fp8_e4m3(v_cache[base + i].to_f32()));
                    k_cache[base + i] = bf16::from_f32(kq);
                    v_cache[base + i] = bf16::from_f32(vq);
                }
            }
        }

        // Fire layer-wise completion callback immediately after KV scatter so 1P1D prefill
        // can post asynchronous RDMA writes for this full-attention layer without stalling!
        on_kv_layer_ready(self.layer_idx, kv_pages);

        let idx_q_dim = self.indexer_n_heads * self.indexer_head_dim;
        let idx_q_all = matmul_batch(&self.indexer_q_proj, idx_q_dim, h, x, num_tokens);
        let mut idx_w_all = matmul_batch(&self.indexer_w_proj, self.indexer_n_heads, h, x, num_tokens);
        for w in &mut idx_w_all {
            *w = softplus(*w);
        }

        let mut attn_out = vec![0.0f32; num_tokens * q_dim];
        let mut k_pos_f32 = vec![0.0f32; kv_dim];
        let mut k_idx_pos = vec![0.0f32; self.indexer_head_dim];

        for (t, &pos_u32) in positions.iter().enumerate() {
            let seq_len = (pos_u32 as usize) + 1;
            let num_blocks = seq_len.div_ceil(self.indexer_compress_ratio);
            let mut indexer_k_fp8 = vec![0u8; num_blocks * self.indexer_head_dim];
            let mut indexer_k_scales = vec![1.0f32; num_blocks];
            let mut block_acc = vec![0.0f32; self.indexer_head_dim];

            // Build causal compressed FP8 indexer blocks directly from paged `k_cache[0..seq_len]`
            // so prefill, incremental decode, and Spark-2 RDMA handoff see bit-identical indexer keys.
            for b in 0..num_blocks {
                let start = b * self.indexer_compress_ratio;
                let end = (start + self.indexer_compress_ratio).min(seq_len);
                let count = (end - start) as f32;
                block_acc.fill(0.0);

                for p in start..end {
                    let phys_page = page_table[p / page_size];
                    let slot = phys_page * page_size + (p % page_size);
                    let src = &k_cache[slot * kv_dim..(slot + 1) * kv_dim];
                    for (dst, &val) in k_pos_f32.iter_mut().zip(src.iter()) {
                        *dst = val.to_f32();
                    }
                    matvec(
                        &self.indexer_k_proj,
                        self.indexer_head_dim,
                        kv_dim,
                        &k_pos_f32,
                        &mut k_idx_pos,
                    );
                    for d in 0..self.indexer_head_dim {
                        block_acc[d] += k_idx_pos[d] / count;
                    }
                }

                let max_abs = block_acc.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale = if max_abs > 0.0 { max_abs / 240.0 } else { 1.0 };
                indexer_k_scales[b] = scale;
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                let dst = &mut indexer_k_fp8
                    [b * self.indexer_head_dim..(b + 1) * self.indexer_head_dim];
                for d in 0..self.indexer_head_dim {
                    dst[d] = encode_fp8_e4m3(block_acc[d] * inv);
                }
            }

            let qsa_params = QsaSparseAttnParams {
                num_q_heads: self.num_q_heads,
                num_kv_heads: self.num_kv_heads,
                head_dim: self.head_dim,
                page_size,
                seq_len,
                scale: 1.0 / (self.head_dim as f32).sqrt(),
                indexer_n_heads: self.indexer_n_heads,
                indexer_head_dim: self.indexer_head_dim,
                indexer_budget: self.indexer_budget,
                indexer_compress_ratio: self.indexer_compress_ratio,
            };
            let mut qsa_io = QsaSparseAttnIo {
                q: &q[t * q_dim..(t + 1) * q_dim],
                indexer_q: &idx_q_all[t * idx_q_dim..(t + 1) * idx_q_dim],
                indexer_weights: &idx_w_all[t * self.indexer_n_heads..(t + 1) * self.indexer_n_heads],
                indexer_k_fp8: &indexer_k_fp8,
                indexer_k_scales: &indexer_k_scales,
                k_cache,
                v_cache,
                page_table,
                out: &mut attn_out[t * q_dim..(t + 1) * q_dim],
            };
            qsa_sparse_attention(&qsa_params, &mut qsa_io)?;
        }

        Ok(matmul_batch(&self.o_proj, h, q_dim, &attn_out, num_tokens))
    }
}

/// One NVFP4-quantized SwiGLU expert (`gate_proj`, `up_proj`, `down_proj`).
#[derive(Debug, Clone)]
pub struct Nvfp4Expert {
    pub gate_proj: Nvfp4Matrix,
    pub up_proj: Nvfp4Matrix,
    pub down_proj: Nvfp4Matrix,
}

impl Nvfp4Expert {
    pub(crate) fn new_synthetic(
        hidden_size: usize,
        intermediate_size: usize,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        Ok(Self {
            gate_proj: rng.nvfp4_matrix(intermediate_size, hidden_size, 0.35)?,
            up_proj: rng.nvfp4_matrix(intermediate_size, hidden_size, 0.35)?,
            down_proj: rng.nvfp4_matrix(hidden_size, intermediate_size, 0.35)?,
        })
    }
}

/// Sparse MoE block (256 routed experts top-8 + shared expert in Qwen4-35B-A3B)
/// using NVFP4 `qwen4_kernels::fused_swiglu_nvfp4_gemv` + router softmax.
#[derive(Debug, Clone)]
pub struct SparseMoeBlock {
    pub hidden_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_intermediate_size: usize,
    pub router_weight: Vec<f32>,
    pub experts: Vec<Nvfp4Expert>,
    pub shared_expert: Nvfp4Expert,
    pub shared_gate_weight: Vec<f32>,
}

impl SparseMoeBlock {
    pub(crate) fn new_synthetic(config: &Qwen4Config, rng: &mut DeterministicRng) -> Result<Self> {
        let h = config.hidden_size;
        let mut experts = Vec::with_capacity(config.num_experts);
        for _ in 0..config.num_experts {
            experts.push(Nvfp4Expert::new_synthetic(
                h,
                config.moe_intermediate_size,
                rng,
            )?);
        }
        let shared_expert =
            Nvfp4Expert::new_synthetic(h, config.shared_expert_intermediate_size, rng)?;
        let shared_gate_weight = rng.matrix(1, h, 0.25);

        Ok(Self {
            hidden_size: h,
            num_experts: config.num_experts,
            num_experts_per_tok: config.num_experts_per_tok,
            moe_intermediate_size: config.moe_intermediate_size,
            shared_intermediate_size: config.shared_expert_intermediate_size,
            router_weight: rng.matrix(config.num_experts, h, 0.35),
            experts,
            shared_expert,
            shared_gate_weight,
        })
    }

    pub fn forward(&self, x: &[f32], num_tokens: usize) -> Result<Vec<f32>> {
        let h = self.hidden_size;
        if x.len() != num_tokens * h {
            return Err(ModelError::ShapeMismatch(format!(
                "MoE input expected {}, got {}",
                num_tokens * h,
                x.len()
            )));
        }

        let mut out = vec![0.0f32; num_tokens * h];
        let mut router_logits = vec![0.0f32; self.num_experts];
        let mut inter = vec![0.0f32; self.moe_intermediate_size];
        let mut shared_inter = vec![0.0f32; self.shared_intermediate_size];
        let mut expert_out = vec![0.0f32; h];

        for t in 0..num_tokens {
            let x_t = &x[t * h..(t + 1) * h];
            let out_t = &mut out[t * h..(t + 1) * h];

            // Router logits -> softmax -> top-k selection -> renormalize
            matvec(
                &self.router_weight,
                self.num_experts,
                h,
                x_t,
                &mut router_logits,
            );
            let max_l = router_logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<(usize, f32)> = router_logits
                .iter()
                .enumerate()
                .map(|(idx, &l)| (idx, (l - max_l).exp()))
                .collect();
            let sum_exp: f32 = probs.iter().map(|(_, p)| *p).sum();
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            for (_, p) in &mut probs {
                *p *= inv_sum;
            }

            probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let k = self.num_experts_per_tok.min(self.num_experts);
            let topk_sum: f32 = probs[..k].iter().map(|(_, p)| *p).sum();
            let inv_topk = if topk_sum > 0.0 { 1.0 / topk_sum } else { 1.0 };

            for &(expert_idx, raw_p) in &probs[..k] {
                let weight = raw_p * inv_topk;
                let expert = &self.experts[expert_idx];
                fused_swiglu_nvfp4_gemv(
                    x_t,
                    &expert.gate_proj.as_view(),
                    &expert.up_proj.as_view(),
                    &mut inter,
                )?;
                nvfp4_gemv(&inter, &expert.down_proj.as_view(), &mut expert_out)?;
                for d in 0..h {
                    out_t[d] += weight * expert_out[d];
                }
            }

            // Shared expert with sigmoid scalar gate
            fused_swiglu_nvfp4_gemv(
                x_t,
                &self.shared_expert.gate_proj.as_view(),
                &self.shared_expert.up_proj.as_view(),
                &mut shared_inter,
            )?;
            nvfp4_gemv(
                &shared_inter,
                &self.shared_expert.down_proj.as_view(),
                &mut expert_out,
            )?;
            let gate_dot: f32 = self
                .shared_gate_weight
                .iter()
                .zip(x_t.iter())
                .map(|(&w, &v)| w * v)
                .sum();
            let shared_gate = sigmoid(gate_dot);
            for d in 0..h {
                out_t[d] += shared_gate * expert_out[d];
            }
        }

        Ok(out)
    }
}

/// Hybrid attention sublayer variant inside a `DecoderLayer`.
#[derive(Debug, Clone)]
pub enum AttentionSublayer {
    Linear(LinearAttentionLayer),
    Full(FullAttentionLayer),
}

/// Complete Qwen4 decoder layer combining Hyper-Connections, Linear or Full QSA attention,
/// optional PLE/Engram n-gram injection (`ple_layer_ids = [2]`), and NVFP4 Sparse MoE.
#[derive(Debug, Clone)]
pub struct DecoderLayer {
    pub layer_idx: usize,
    pub pre_attn_hc: HyperConnectionLayer,
    pub attention: AttentionSublayer,
    pub ple_engram: Option<PleEngramLayer>,
    pub pre_moe_hc: HyperConnectionLayer,
    pub moe: SparseMoeBlock,
}

impl DecoderLayer {
    pub(crate) fn new_synthetic(
        layer_idx: usize,
        linear_slot_idx: usize,
        full_slot_idx: usize,
        config: &Qwen4Config,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let attention = match config.layer_kind(layer_idx) {
            LayerKind::LinearAttention => AttentionSublayer::Linear(
                LinearAttentionLayer::new_synthetic(layer_idx, linear_slot_idx, config, rng),
            ),
            LayerKind::FullAttention => AttentionSublayer::Full(FullAttentionLayer::new_synthetic(
                layer_idx,
                full_slot_idx,
                config,
                rng,
            )),
        };

        let ple_engram = if config.ple_layer_ids.contains(&layer_idx) {
            Some(PleEngramLayer::new_synthetic(layer_idx, config, rng))
        } else {
            None
        };

        Ok(Self {
            layer_idx,
            pre_attn_hc: HyperConnectionLayer::new_synthetic(config, rng),
            attention,
            ple_engram,
            pre_moe_hc: HyperConnectionLayer::new_synthetic(config, rng),
            moe: SparseMoeBlock::new_synthetic(config, rng)?,
        })
    }

    pub fn layer_kind(&self) -> LayerKind {
        match self.attention {
            AttentionSublayer::Linear(_) => LayerKind::LinearAttention,
            AttentionSublayer::Full(_) => LayerKind::FullAttention,
        }
    }
}
