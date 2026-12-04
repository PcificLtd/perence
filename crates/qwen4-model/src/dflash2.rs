//! 5-layer DFlash2 sliding-window speculative draft model and lossless block verifier.
//! Includes:
//! - Strictly bounded `qwen4_cache::DFlash2StreamCache` (`sliding_window = 2048` = 10 MiB/stream)
//! - Clean BF16 SSM + KV + draft-cache rollback on rejected suffixes
//! - Hack #2: `PromptLookupDrafter` (zero-compute verbatim suffix-match speculation on repeated prompts/code)
//! - Hack #3: `AdaptiveDraftController` (confidence + rolling acceptance gated draft depth: 8 / 2 / 0)
//! - Hack #6: Low-rank vocab shortlisting (`selector_rank`, `selector_top_k`) avoiding full-vocab scans

use std::collections::VecDeque;

use qwen4_cache::draft_cache::DFlash2StreamCache;
use qwen4_cache::ssm_pool::SsmStatePool;
use qwen4_core::DFlash2Config;

use crate::forward::{KvCacheStorage, Qwen4Model, SequenceState};
use crate::layers::{DeterministicRng, matmul_batch, matvec, rms_norm_vec, silu};
use crate::{ModelError, Result};

/// Hack #2: Prompt Lookup Decoding (suffix-match speculation).
/// Checks whether the last `ngram_size` tokens (ending with `anchor_token`) match an earlier
/// span in the context history; if matched, proposes up to `max_len` verbatim continuation tokens
/// directly from the prompt with zero neural draft compute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptLookupDrafter {
    pub ngram_size: usize,
    pub max_draft_len: usize,
}

impl Default for PromptLookupDrafter {
    fn default() -> Self {
        Self::new(3, 8)
    }
}

impl PromptLookupDrafter {
    pub fn new(ngram_size: usize, max_draft_len: usize) -> Self {
        Self {
            ngram_size: ngram_size.max(1),
            max_draft_len: max_draft_len.max(1),
        }
    }

    /// Searches `token_history` backwards for the most recent occurrence of the trailing
    /// `ngram_size`-gram formed by `[token_history.., anchor_token]` and returns up to
    /// `max_len.min(self.max_draft_len)` verbatim continuation tokens immediately following it.
    pub fn propose_from_history(
        &self,
        token_history: &[u32],
        anchor_token: u32,
        max_len: usize,
    ) -> Option<Vec<u32>> {
        let target_len = max_len.min(self.max_draft_len);
        if target_len == 0 {
            return None;
        }
        let n = self.ngram_size;
        let full_len = token_history.len() + 1;
        // Need at least an earlier occurrence plus 1 continuation token before the trailing suffix
        if full_len <= n {
            return None;
        }

        let mut needle = Vec::with_capacity(n);
        let hist_needed = n - 1;
        needle.extend_from_slice(&token_history[token_history.len() - hist_needed..]);
        needle.push(anchor_token);

        // Scan backwards from the latest earlier position that has at least 1 continuation token
        // before the current suffix starts.
        let latest_match_start = token_history.len().checked_sub(n)?;
        for start in (0..=latest_match_start).rev() {
            let candidate_end = start + n;
            if &token_history[start..candidate_end] == needle.as_slice() {
                let avail_end = token_history.len();
                let take = (avail_end - candidate_end).min(target_len);
                if take > 0 {
                    return Some(token_history[candidate_end..candidate_end + take].to_vec());
                }
            }
        }
        None
    }
}

/// Hack #3: Confidence-Gated Adaptive Draft Depth Controller.
/// Tracks a rolling window of verification acceptance ratios and combines it with the draft
/// model's top-1 confidence score to dynamically scale speculative depth (`8` / `2` / `0`).
#[derive(Debug, Clone)]
pub struct AdaptiveDraftController {
    window_size: usize,
    history: VecDeque<f32>,
    pub high_confidence_threshold: f32,
    pub low_confidence_threshold: f32,
    pub high_accept_rate: f32,
    pub low_accept_rate: f32,
    pub max_draft_len: usize,
    pub reduced_draft_len: usize,
}

impl Default for AdaptiveDraftController {
    fn default() -> Self {
        Self {
            window_size: 8,
            history: VecDeque::with_capacity(8),
            high_confidence_threshold: 0.65,
            low_confidence_threshold: 0.25,
            high_accept_rate: 0.50,
            low_accept_rate: 0.20,
            max_draft_len: 8,
            reduced_draft_len: 2,
        }
    }
}

impl AdaptiveDraftController {
    pub fn new(window_size: usize, max_draft_len: usize, reduced_draft_len: usize) -> Self {
        Self {
            window_size: window_size.max(1),
            history: VecDeque::with_capacity(window_size.max(1)),
            max_draft_len,
            reduced_draft_len: reduced_draft_len.min(max_draft_len),
            ..Self::default()
        }
    }

    /// Records the result of a speculative verification step (`matched` out of `proposed`).
    pub fn record_verification(&mut self, matched: usize, proposed: usize) {
        if proposed == 0 {
            return;
        }
        let ratio = (matched as f32 / proposed as f32).clamp(0.0, 1.0);
        if self.history.len() >= self.window_size {
            self.history.pop_front();
        }
        self.history.push_back(ratio);
    }

    /// Mean acceptance ratio over the rolling window (returns `1.0` before the first observation).
    pub fn rolling_acceptance_rate(&self) -> f32 {
        if self.history.is_empty() {
            return 1.0;
        }
        let sum: f32 = self.history.iter().copied().sum();
        sum / (self.history.len() as f32)
    }

    /// Chooses the speculative draft depth (`max_draft_len` = 8, `reduced_draft_len` = 2, or `0`)
    /// based on both the draft model's top-1 confidence score and rolling acceptance history.
    pub fn recommend_draft_len(&self, draft_top1_confidence: f32) -> usize {
        let conf = draft_top1_confidence.clamp(0.0, 1.0);
        let accept_rate = self.rolling_acceptance_rate();

        if conf < self.low_confidence_threshold {
            return 0;
        }
        if !self.history.is_empty()
            && accept_rate < self.low_accept_rate
            && conf < self.high_confidence_threshold
        {
            return 0;
        }
        if conf >= self.high_confidence_threshold && accept_rate >= self.high_accept_rate {
            self.max_draft_len
        } else {
            self.reduced_draft_len
        }
    }
}

/// Detailed draft proposal returned by `DFlash2DraftModel::propose_block_detailed`,
/// exposing the per-slot low-rank candidate shortlists and top-1 confidence score.
#[derive(Debug, Clone)]
pub struct DraftProposal {
    pub tokens: Vec<u32>,
    pub slot_shortlists: Vec<Vec<u32>>,
    pub top1_confidence: f32,
    pub lm_head_rows_evaluated: usize,
}

/// Mutable KV + SSM + DFlash2 cache pools passed into `DFlash2DraftModel::verify_and_accept_block`.
pub struct VerifyPools<'a> {
    pub kv_storage: &'a mut KvCacheStorage,
    pub ssm_pool: &'a mut SsmStatePool,
    pub draft_cache: &'a mut DFlash2StreamCache,
}

/// Result of verifying a proposed draft block against the target `Qwen4Model`.
#[derive(Debug, Clone)]
pub struct VerifyBlockResult {
    /// Accepted token IDs: longest matching draft prefix followed by 1 bonus/corrected target token.
    pub accepted_tokens: Vec<u32>,
    /// Number of draft tokens that matched target argmax (`0..=draft_tokens.len()`).
    pub matched_draft_count: usize,
    /// Bonus or corrected token sampled from the target logits immediately after the matched prefix.
    pub bonus_token: u32,
    /// Number of rejected draft tokens rolled back (`draft_tokens.len() - matched_draft_count`).
    pub rejected_draft_count: usize,
    /// Tapped target hidden states at the last accepted position for the next DFlash2 proposal step.
    pub tapped_hidden_states: Vec<Vec<f32>>,
    /// Target logits at the last accepted position.
    pub final_logits: Vec<f32>,
}

#[derive(Debug, Clone)]
struct DraftLayer {
    hidden_size: usize,
    intermediate_size: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    attn_norm_weight: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    mlp_norm_weight: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
}

impl DraftLayer {
    fn new_synthetic(config: &DFlash2Config, rng: &mut DeterministicRng) -> Self {
        let h = config.hidden_size;
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;

        Self {
            hidden_size: h,
            intermediate_size: config.intermediate_size,
            num_q_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            attn_norm_weight: vec![1.0; h],
            q_proj: rng.matrix(q_dim, h, 0.35),
            k_proj: rng.matrix(kv_dim, h, 0.35),
            v_proj: rng.matrix(kv_dim, h, 0.35),
            o_proj: rng.matrix(h, q_dim, 0.3),
            mlp_norm_weight: vec![1.0; h],
            gate_proj: rng.matrix(config.intermediate_size, h, 0.35),
            up_proj: rng.matrix(config.intermediate_size, h, 0.35),
            down_proj: rng.matrix(h, config.intermediate_size, 0.3),
        }
    }

    fn forward_block(&self, x: &mut [f32], num_tokens: usize, eps: f32) {
        let h = self.hidden_size;
        let q_dim = self.num_q_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let gqa_group = (self.num_q_heads / self.num_kv_heads).max(1);
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        let mut normed = vec![0.0f32; num_tokens * h];
        for t in 0..num_tokens {
            rms_norm_vec(
                &x[t * h..(t + 1) * h],
                &self.attn_norm_weight,
                eps,
                &mut normed[t * h..(t + 1) * h],
            );
        }

        let q = matmul_batch(&self.q_proj, q_dim, h, &normed, num_tokens);
        let k = matmul_batch(&self.k_proj, kv_dim, h, &normed, num_tokens);
        let v = matmul_batch(&self.v_proj, kv_dim, h, &normed, num_tokens);

        let mut attn_out = vec![0.0f32; num_tokens * q_dim];
        let mut scores = vec![0.0f32; num_tokens];
        for t in 0..num_tokens {
            for qh in 0..self.num_q_heads {
                let kvh = qh / gqa_group;
                let q_vec = &q[(t * self.num_q_heads + qh) * self.head_dim
                    ..(t * self.num_q_heads + qh + 1) * self.head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for (s_pos, score_slot) in scores.iter_mut().enumerate().take(num_tokens) {
                    let k_vec = &k[(s_pos * self.num_kv_heads + kvh) * self.head_dim
                        ..(s_pos * self.num_kv_heads + kvh + 1) * self.head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..self.head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let sc = dot * scale;
                    *score_slot = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut denom = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    denom += *sc;
                }
                let inv_d = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let out_head = &mut attn_out[(t * self.num_q_heads + qh) * self.head_dim
                    ..(t * self.num_q_heads + qh + 1) * self.head_dim];
                for (s_pos, &w) in scores.iter().enumerate() {
                    let p = w * inv_d;
                    let v_vec = &v[(s_pos * self.num_kv_heads + kvh) * self.head_dim
                        ..(s_pos * self.num_kv_heads + kvh + 1) * self.head_dim];
                    for d in 0..self.head_dim {
                        out_head[d] += p * v_vec[d];
                    }
                }
            }
        }

        let proj_out = matmul_batch(&self.o_proj, h, q_dim, &attn_out, num_tokens);
        for (dst, src) in x.iter_mut().zip(proj_out.iter()) {
            *dst += *src;
        }

        let mut gate_buf = vec![0.0f32; self.intermediate_size];
        let mut up_buf = vec![0.0f32; self.intermediate_size];
        let mut mlp_out = vec![0.0f32; h];
        let mut x_norm = vec![0.0f32; h];

        for t in 0..num_tokens {
            let x_t = &mut x[t * h..(t + 1) * h];
            rms_norm_vec(x_t, &self.mlp_norm_weight, eps, &mut x_norm);
            matvec(&self.gate_proj, self.intermediate_size, h, &x_norm, &mut gate_buf);
            matvec(&self.up_proj, self.intermediate_size, h, &x_norm, &mut up_buf);
            for i in 0..self.intermediate_size {
                gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
            }
            matvec(&self.down_proj, h, self.intermediate_size, &gate_buf, &mut mlp_out);
            for d in 0..h {
                x_t[d] += mlp_out[d];
            }
        }
    }
}

/// 5-layer DFlash2 sliding-window speculative draft model strictly using `DFlash2StreamCache`
/// (`sliding_window = 2048`), proposing up to `block_size = 8` candidate tokens via low-rank
/// vocab shortlisting (`selector_rank`, `selector_top_k`) and performing lossless speculative
/// verification + SSM/KV/draft-cache rollback.
#[derive(Debug, Clone)]
pub struct DFlash2DraftModel {
    config: DFlash2Config,
    vocab_size: usize,
    embed_tokens: Vec<f32>,
    target_fusion_proj: Vec<f32>,
    target_fusion_norm: Vec<f32>,
    layers: Vec<DraftLayer>,
    final_norm_weight: Vec<f32>,
    /// Low-rank hidden -> selector subspace projection (`[selector_rank, hidden_size]`).
    selector_down: Vec<f32>,
    /// Low-rank vocabulary selector keys (`[vocab_size, selector_rank]`).
    selector_vocab_keys: Vec<f32>,
    /// Full-rank LM head evaluated ONLY on the `selector_top_k` shortlisted candidate rows.
    lm_head: Vec<f32>,
}

impl DFlash2DraftModel {
    pub fn new_synthetic(config: DFlash2Config, vocab_size: usize, seed: u64) -> Result<Self> {
        if config.num_hidden_layers == 0
            || config.hidden_size == 0
            || config.block_size == 0
            || config.sliding_window == 0
            || config.selector_rank == 0
            || config.selector_top_k == 0
            || vocab_size == 0
        {
            return Err(ModelError::InvalidConfig(
                "DFlash2DraftModel dimensions, block_size, sliding_window, selector_rank, selector_top_k, and vocab_size must be non-zero"
                    .to_string(),
            ));
        }
        let mut rng = DeterministicRng::new(seed);
        let h = config.hidden_size;
        let tap_count = config.target_layer_ids.len().max(1);
        let embed_tokens = rng.matrix(vocab_size, h, 0.7);
        let target_fusion_proj = rng.matrix(h, tap_count * h, 0.35);
        let target_fusion_norm = vec![1.0; h];
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            layers.push(DraftLayer::new_synthetic(&config, &mut rng));
        }
        let final_norm_weight = vec![1.0; h];
        let selector_down = rng.matrix(config.selector_rank, h, 0.5);
        let selector_vocab_keys = rng.matrix(vocab_size, config.selector_rank, 0.5);
        let lm_head = rng.matrix(vocab_size, h, 0.7);

        Ok(Self {
            config,
            vocab_size,
            embed_tokens,
            target_fusion_proj,
            target_fusion_norm,
            layers,
            final_norm_weight,
            selector_down,
            selector_vocab_keys,
            lm_head,
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.config
    }

    /// Hack #6: Low-rank candidate shortlist selector (`selector_rank`, `selector_top_k`).
    /// Selects the top `selector_top_k.min(vocab_size)` vocabulary IDs in low-rank space
    /// so the draft LM head never scans the full vocabulary.
    pub fn select_shortlist(&self, normed_hidden: &[f32]) -> Vec<u32> {
        let h = self.config.hidden_size;
        let rank = self.config.selector_rank;
        let k = self.config.selector_top_k.min(self.vocab_size);

        let mut query_lr = vec![0.0f32; rank];
        matvec(&self.selector_down, rank, h, normed_hidden, &mut query_lr);

        let mut scored: Vec<(u32, f32)> = Vec::with_capacity(self.vocab_size);
        for tok in 0..self.vocab_size {
            let key = &self.selector_vocab_keys[tok * rank..(tok + 1) * rank];
            let mut dot = 0.0f32;
            for r in 0..rank {
                dot += query_lr[r] * key[r];
            }
            scored.push((tok as u32, dot));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.into_iter().take(k).map(|(tok, _)| tok).collect()
    }

    /// Proposes `draft_len` candidate tokens (`<= config.block_size`) using low-rank vocab
    /// shortlisting, returning tokens, per-slot shortlists, top-1 confidence, and exact
    /// LM-head row evaluation count.
    pub fn propose_block_detailed(
        &self,
        anchor_token: u32,
        tapped_hidden_states: &[Vec<f32>],
        draft_cache: &mut DFlash2StreamCache,
        draft_len: usize,
    ) -> Result<DraftProposal> {
        let block_size = draft_len.min(self.config.block_size);
        if block_size == 0 {
            return Ok(DraftProposal {
                tokens: Vec::new(),
                slot_shortlists: Vec::new(),
                top1_confidence: 0.0,
                lm_head_rows_evaluated: 0,
            });
        }

        let h = self.config.hidden_size;
        let tap_count = self.config.target_layer_ids.len().max(1);
        let mut concat_taps = vec![0.0f32; tap_count * h];
        for (i, tap) in tapped_hidden_states.iter().take(tap_count).enumerate() {
            if tap.len() == h {
                concat_taps[i * h..(i + 1) * h].copy_from_slice(tap);
            }
        }
        let mut fused_raw = vec![0.0f32; h];
        let mut fused_cond = vec![0.0f32; h];
        matvec(
            &self.target_fusion_proj,
            h,
            tap_count * h,
            &concat_taps,
            &mut fused_raw,
        );
        rms_norm_vec(&fused_raw, &self.target_fusion_norm, 1e-6, &mut fused_cond);

        let win = draft_cache.window_range();
        let ctx_take = win.len().min(16);
        let ctx_start = win.end.saturating_sub(ctx_take);
        let mut block_tokens = Vec::with_capacity(ctx_take + 1 + block_size);
        for pos in ctx_start..win.end {
            if let Some(tok) = draft_cache.token_at_logical_pos(pos) {
                block_tokens.push(tok);
            }
        }
        let anchor_offset = block_tokens.len();
        block_tokens.push(anchor_token);
        for _ in 0..block_size {
            block_tokens.push(self.config.mask_token_id);
        }

        let total = block_tokens.len();
        let mut hidden = vec![0.0f32; total * h];
        for (idx, &tok) in block_tokens.iter().enumerate() {
            let tid = (tok as usize) % self.vocab_size;
            let emb = &self.embed_tokens[tid * h..(tid + 1) * h];
            let dst = &mut hidden[idx * h..(idx + 1) * h];
            dst.copy_from_slice(emb);
            if idx >= anchor_offset {
                let pos_phase = ((idx - anchor_offset + 1) as f32) * 0.05;
                for d in 0..h {
                    dst[d] += fused_cond[d] + pos_phase * ((d as f32 + 1.0) * 0.1).sin();
                }
            }
        }

        for layer in &self.layers {
            layer.forward_block(&mut hidden, total, 1e-6);
        }

        let mut tokens = Vec::with_capacity(block_size);
        let mut slot_shortlists = Vec::with_capacity(block_size);
        let mut normed = vec![0.0f32; h];
        let mut lm_head_rows_evaluated = 0usize;
        let mut confidence_sum = 0.0f32;

        for slot in 0..block_size {
            let pos = anchor_offset + 1 + slot;
            rms_norm_vec(
                &hidden[pos * h..(pos + 1) * h],
                &self.final_norm_weight,
                1e-6,
                &mut normed,
            );

            // Evaluate full LM head strictly on the `selector_top_k` shortlisted candidate rows!
            let shortlist = self.select_shortlist(&normed);
            let mut candidate_logits = Vec::with_capacity(shortlist.len());
            let mut max_logit = f32::NEG_INFINITY;
            let mut best_tok = shortlist[0];

            for &cand_tok in &shortlist {
                let row = &self.lm_head[(cand_tok as usize) * h..(cand_tok as usize + 1) * h];
                let mut dot = 0.0f32;
                for d in 0..h {
                    dot += row[d] * normed[d];
                }
                lm_head_rows_evaluated += 1;
                if dot > max_logit {
                    max_logit = dot;
                    best_tok = cand_tok;
                }
                candidate_logits.push(dot);
            }

            let denom: f32 = candidate_logits
                .iter()
                .map(|&l| (l - max_logit).exp())
                .sum();
            let top1_prob = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            confidence_sum += top1_prob;

            tokens.push(best_tok);
            slot_shortlists.push(shortlist);
        }

        draft_cache.append_token(anchor_token);
        draft_cache.append_tokens(&tokens);

        Ok(DraftProposal {
            tokens,
            slot_shortlists,
            top1_confidence: confidence_sum / (block_size as f32),
            lm_head_rows_evaluated,
        })
    }

    /// Proposes `config.block_size` (8) candidate draft tokens conditioned on `anchor_token`,
    /// tapped target hidden states (`target_layer_ids`), and the bounded `DFlash2StreamCache` window.
    pub fn propose_block(
        &self,
        anchor_token: u32,
        tapped_hidden_states: &[Vec<f32>],
        draft_cache: &mut DFlash2StreamCache,
    ) -> Result<Vec<u32>> {
        let proposal = self.propose_block_detailed(
            anchor_token,
            tapped_hidden_states,
            draft_cache,
            self.config.block_size,
        )?;
        Ok(proposal.tokens)
    }

    /// Unified speculative drafter combining Hack #2 (`PromptLookupDrafter` first),
    /// Hack #3 (`AdaptiveDraftController` depth gating), and Hack #6 (shortlisted DFlash2).
    pub fn propose_adaptive_speculative(
        &self,
        token_history: &[u32],
        anchor_token: u32,
        tapped_hidden_states: &[Vec<f32>],
        draft_cache: &mut DFlash2StreamCache,
        lookup: &PromptLookupDrafter,
        controller: &AdaptiveDraftController,
    ) -> Result<Vec<u32>> {
        // Hack #2: Try zero-compute prompt suffix lookup first
        let max_len = controller.max_draft_len.min(self.config.block_size);
        if let Some(verbatim) = lookup.propose_from_history(token_history, anchor_token, max_len) {
            return Ok(verbatim);
        }

        // Hack #6 + #3: Run shortlisted DFlash2 and gate final draft length by confidence + rolling acceptance
        let pre_len = draft_cache.total_tokens_seen();
        let proposal = self.propose_block_detailed(
            anchor_token,
            tapped_hidden_states,
            draft_cache,
            max_len,
        )?;
        let _ = draft_cache.rollback_to(pre_len);
        let depth = controller.recommend_draft_len(proposal.top1_confidence);
        Ok(proposal.tokens.into_iter().take(depth).collect())
    }

    /// Lossless speculative block verification:
    /// 1. Snapshots BF16 SSM + conv + PLE state before verification.
    /// 2. Verifies `[anchor_token, draft_tokens...]` in ONE single target forward pass.
    /// 3. Accepts the longest matching prefix of `draft_tokens` + 1 bonus/corrected token from target logits.
    /// 4. Rolls back rejected suffix cleanly across `SsmStatePool`, `SequenceState`, and `DFlash2StreamCache`,
    ///    releasing the temporary snapshot slot with zero leaks.
    pub fn verify_and_accept_block(
        &self,
        target: &Qwen4Model,
        anchor_token: u32,
        draft_tokens: &[u32],
        seq: &mut SequenceState,
        pools: &mut VerifyPools<'_>,
    ) -> Result<VerifyBlockResult> {
        let kv_storage = &mut *pools.kv_storage;
        let ssm_pool = &mut *pools.ssm_pool;
        let draft_cache = &mut *pools.draft_cache;
        let pre_draft_len = draft_cache.total_tokens_seen();
        let checkpoint = target.snapshot_sequence(seq, ssm_pool)?;

        draft_cache.append_token(anchor_token);
        draft_cache.append_tokens(draft_tokens);

        let mut verify_input = Vec::with_capacity(1 + draft_tokens.len());
        verify_input.push(anchor_token);
        verify_input.extend_from_slice(draft_tokens);

        let verify_out = match target.decode_verify_block(
            &verify_input,
            seq,
            kv_storage,
            ssm_pool,
            &self.config.target_layer_ids,
        ) {
            Ok(out) => out,
            Err(err) => {
                let _ = target.rollback_sequence_with_kv(seq, checkpoint, kv_storage, ssm_pool);
                let _ = draft_cache.rollback_to(pre_draft_len);
                return Err(err);
            }
        };

        let mut matched = 0usize;
        let mut bonus_token = 0u32;
        for (i, &draft_tok) in draft_tokens.iter().enumerate() {
            let target_tok = Qwen4Model::argmax_token(&verify_out.token_logits[i]);
            if draft_tok == target_tok {
                matched += 1;
            } else {
                bonus_token = target_tok;
                break;
            }
        }
        if matched == draft_tokens.len() {
            bonus_token = Qwen4Model::argmax_token(&verify_out.token_logits[draft_tokens.len()]);
        }

        let mut accepted_tokens = Vec::with_capacity(matched + 1);
        accepted_tokens.extend_from_slice(&draft_tokens[..matched]);
        accepted_tokens.push(bonus_token);
        let rejected_draft_count = draft_tokens.len() - matched;

        let (tapped_hidden_states, final_logits) = if rejected_draft_count > 0 {
            target.rollback_sequence_with_kv(seq, checkpoint, kv_storage, ssm_pool)?;
            draft_cache.rollback_to(pre_draft_len + 1 + matched)?;

            let accepted_prefix = &verify_input[..=matched];
            let mut last_tapped = Vec::new();
            let mut last_logits = Vec::new();
            for (idx, &tok) in accepted_prefix.iter().enumerate() {
                let taps = if idx + 1 == accepted_prefix.len() {
                    self.config.target_layer_ids.as_slice()
                } else {
                    &[]
                };
                let step = target.decode_verify_block(&[tok], seq, kv_storage, ssm_pool, taps)?;
                last_tapped = step.tapped_hidden_states;
                last_logits = step
                    .token_logits
                    .into_iter()
                    .last()
                    .ok_or_else(|| ModelError::InvalidState("empty replay logits".to_string()))?;
            }
            (last_tapped, last_logits)
        } else {
            ssm_pool.release(checkpoint.ssm_snapshot_slot)?;
            let last_logits = verify_out
                .token_logits
                .into_iter()
                .last()
                .ok_or_else(|| ModelError::InvalidState("empty verify logits".to_string()))?;
            (verify_out.tapped_hidden_states, last_logits)
        };

        Ok(VerifyBlockResult {
            accepted_tokens,
            matched_draft_count: matched,
            bonus_token,
            rejected_draft_count,
            tapped_hidden_states,
            final_logits,
        })
    }
}
