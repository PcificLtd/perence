

use super::config_and_types::*;


/// QSA indexer cache length below [`HIGH_VRAM_THRESHOLD_BYTES`]: `raw_k_buf` is indexed by
/// absolute position, so it needs one row per covered token; 32,768 tokens cost 200 MiB
/// (160 MiB raw + 40 MiB pooled) instead of 400 MiB at 64K on a 32 GB card.
pub const QSA_MAX_TOKENS_BELOW_48_GIB: usize = 32_768;

/// Tokens the single-stream QSA indexer caches cover: `QWEN4_QSA_MAX_SEQ_LEN` when set, else
/// the context capped to [`QSA_MAX_TOKENS_BELOW_48_GIB`] below 48 GiB; never past `max_seq_len`.
/// Chunks past the covered tokens keep dense attention.
pub fn qsa_max_tokens(override_tokens: Option<usize>, max_seq_len: usize, total_vram_bytes: usize) -> usize {
    let default = if total_vram_bytes >= HIGH_VRAM_THRESHOLD_BYTES {
        max_seq_len
    } else {
        QSA_MAX_TOKENS_BELOW_48_GIB
    };
    override_tokens.unwrap_or(default).min(max_seq_len)
}
/// Causal length up to which the QSA indexer selects every block (`V26_QSA_DENSE_LEN`), so the
/// dense FlashAttention computes the same result.
pub const QSA_DENSE_LEN: usize = 2048;
/// Top-k key blocks per query of the QSA indexer (`V26_QSA_SEL`, 4 tokens per block).
pub const QSA_SELECTED_BLOCKS: usize = 512;
/// Tokens per pooled QSA key block.
pub const QSA_BLOCK_TOKENS: usize = 4;
/// `[q heads 0..3 x 128 | k head x 128]` columns of `index_qk_proj`.
pub const QSA_INDEX_QK_DIM: usize = 640;
/// QSA indexer head dimension.
pub const QSA_HEAD_DIM: usize = 128;
/// Upper bound on the grid of `qsa_indexer_score_topk_v26_sm120` (2x SMs up to 188-SM RTX PRO 6000
/// = 376 CTAs; RTX 5090 170 SMs uses 340 CTAs).
pub const QSA_SCORE_MAX_GRID: usize = 376;

/// Grid width for QSA indexer scoring at chunk size `b` on a GPU with `sm_count` SMs.
pub fn qsa_score_grid_for_sm(sm_count: usize, b: usize) -> usize {
    let tiles = b.div_ceil(16).max(1);
    tiles.min((2 * sm_count).clamp(1, QSA_SCORE_MAX_GRID))
}

/// `true` when a prefill chunk runs the QSA indexer: always for text-only chunks, and for
/// chunks holding image tokens when `QWEN4_QSA_MULTIMODAL` is on.
pub fn qsa_chunk_eligible(qsa_multimodal: bool, has_mm: bool) -> bool {
    qsa_multimodal || !has_mm
}

/// KV positions the QSA indexer records for a `b`-row chunk at `start_pos`: contiguous for text
/// and image chunks alike (the indexer keys by KV row, not by mRoPE position).
pub fn qsa_chunk_positions(start_pos: i32, b: i32) -> Vec<i32> {
    (start_pos..start_pos + b).collect()
}

/// QSA indexer decision for one single-stream forward of `b` rows at `start_pos`, given
/// `valid_len` indexed positions and a `max_tokens` cache: `None` keeps dense attention and
/// skips the indexer (decode / verify forwards of `<= 8` rows, a chunk that would leave a gap
/// of unindexed keys, or positions past the cache); `Some(sparse)` runs the indexer, and the
/// sparse attention when the chunk ends past [`QSA_DENSE_LEN`]. After `Some`, the caller sets
/// `valid_len = start_pos + b`.
/// Default scheduler QSA sparse prefill cutoff on unified-memory GB10 (`sm_121a`): keeps tiled
/// Tensor-Core dense FlashAttention (`v34`) active through 12K tokens (where it beats 1-query/CTA
/// `v26` sparse prefill by up to 3.5x) while keeping the QSA pooled-K index warm for decode and
/// longer prompts.
pub const QSA_UMA_GB10_PREFILL_MIN_LEN: usize = 4_096;

/// Default scheduler QSA sparse prefill cutoff on discrete Blackwell GPUs (`RTX 5090`):
/// 2-query-paired native FP8 QSA sparse prefill beats dense FlashAttention past 4K tokens.
pub const QSA_DISCRETE_PREFILL_MIN_LEN: usize = 4_096;

/// Resolves the scheduler/ECU cutoff past which prefill switches from dense FlashAttention to QSA
/// sparse attention (clamped `>= QSA_DENSE_LEN`).
pub fn resolve_qsa_prefill_min_len(unified_memory: bool, env_override: Option<usize>) -> usize {
    let default_len = if unified_memory {
        QSA_UMA_GB10_PREFILL_MIN_LEN
    } else {
        QSA_DISCRETE_PREFILL_MIN_LEN
    };
    env_override.unwrap_or(default_len).max(QSA_DENSE_LEN)
}

/// Default minimum context position (`8,192`) above which single-stream decode activates QSA
/// sparse attention over the top-512 compressed 4:1 blocks (2,048 tokens) + recent local window,
/// cutting 512K..1M KV DRAM reads by 15x-30x (`QWEN4_QSA_DECODE_MIN_POS`, `0` disables).
pub const QSA_DECODE_SPARSE_MIN_POS: usize = 8_192;
/// Number of recent compressed 4-token blocks (`16 * 4 = 64` tokens) unconditionally pinned via
/// `+INFINITY` in `qsa_indexer_score_topk_decode_local_v35_sm120`.
pub const QSA_DECODE_LOCAL_WINDOW_BLOCKS: i32 = 16;

/// Resolves `QWEN4_QSA_DECODE_MIN_POS` (`None` -> `8,192`, `Some(0)` disables sparse decode).
pub fn resolve_qsa_decode_min_pos(env_override: Option<usize>) -> usize {
    env_override.unwrap_or(QSA_DECODE_SPARSE_MIN_POS)
}

/// QSA sparse decode plan for single-stream decode/verify (`1 <= b <= MAX_DECODE_BATCH`):
/// - Returns `None` if `min_pos == 0`, `b` is outside `1..=MAX_DECODE_BATCH`, `start_pos > valid_len`
///   (index gap), or `start_pos + b > max_tokens`.
/// - Returns `Some(true)` once `start_pos + b > min_pos.max(QSA_DENSE_LEN)` so decode runs QSA
///   indexer + sparse attention over 2,048 selected tokens instead of scanning the full KV cache.
/// - Returns `Some(false)` below `min_pos` so dense decode stays active while QSA keys remain contiguous.
pub fn qsa_decode_plan(
    valid_len: usize,
    start_pos: usize,
    b: usize,
    max_tokens: usize,
    min_pos: usize,
) -> Option<bool> {
    if min_pos == 0 || !(1..=MAX_DECODE_BATCH).contains(&b) {
        return None;
    }
    let end = start_pos.checked_add(b)?;
    (start_pos <= valid_len && end <= max_tokens).then(|| end > min_pos.max(QSA_DENSE_LEN))
}

/// Scheduler-parameterized QSA indexer plan: returns `Some(false)` when the indexer keeps
/// `pooled_k_cache` warm while prefill stays on tiled Tensor-Core dense attention, and
/// `Some(true)` once `start_pos + b` exceeds `qsa_prefill_min_len`.
pub fn qsa_forward_plan_at(
    valid_len: usize,
    start_pos: usize,
    b: usize,
    max_tokens: usize,
    qsa_prefill_min_len: usize,
) -> Option<bool> {
    let end = start_pos + b;
    (b > MAX_DECODE_BATCH && start_pos <= valid_len && end <= max_tokens)
        .then(|| end > qsa_prefill_min_len.max(QSA_DENSE_LEN))
}

pub fn qsa_forward_plan(valid_len: usize, start_pos: usize, b: usize, max_tokens: usize) -> Option<bool> {
    qsa_forward_plan_at(valid_len, start_pos, b, max_tokens, QSA_DENSE_LEN)
}

/// `true` when QSA sparse prefill should run the 2-query-paired native FP8 `m16n8k32` kernel
/// (`full_attn_flash_fp8_qsa_sparse_prefill_pair2_v34_sm120`) filling all 16 MMA rows.
pub fn should_use_v34_qsa_sparse_prefill_pair2(use_sm120: bool, b: i32, loaded: bool) -> bool {
    use_sm120 && loaded && b >= 2
}

/// Returns `true` when QSA `index_qk_proj` can read `ctx.x_bf16_tmp` directly in cuBLAS BF16 GEMM
/// (skipping 10 `f32_to_bf16_vec` launches per prefill chunk).
pub fn should_use_hc_bf16_for_qsa_indexer(
    b: i32,
    has_cublas: bool,
    qsa_weight_is_bf16: bool,
    x_bf16_ready: bool,
) -> bool {
    b >= 8 && has_cublas && qsa_weight_is_bf16 && x_bf16_ready
}

/// `true` when the QSA prefill indexer should run the BF16 Tensor-Core 16-query tiled scorer
/// + 2-pass uint16 top-512 radix selector (`qsa_indexer_score_topk_tc_v34_sm120`).
pub fn should_use_v34_qsa_score_topk_tc(use_sm120: bool, b: i32, loaded: bool) -> bool {
    use_sm120 && loaded && b >= 16
}

/// Maximum VRAM budget (192 MiB) for `QsaGpu::score` scratch on 32 GiB discrete GPUs so 64K
/// context saturates all `340` CTAs (`2 CTAs/SM`) while 256K stays strictly bounded in VRAM.
pub const QSA_SCORE_SCRATCH_MAX_BYTES_DISCRETE: usize = 192 * 1024 * 1024;
/// Maximum VRAM budget (4 GiB) for `QsaGpu::score` scratch on 80+ GiB discrete GPUs (RTX PRO 6000
/// 96 GB), running all `256` `BM=32` 1-pass QSA indexer tiles of `B=8192` in 1 single wave at 1M!
pub const QSA_SCORE_SCRATCH_MAX_BYTES_HIGH_VRAM: usize = 4 * 1024 * 1024 * 1024;
/// Maximum VRAM budget (2 GiB) for `QsaGpu::score` scratch on `48..80 GiB` discrete GPUs.
pub const QSA_SCORE_SCRATCH_MAX_BYTES_MID_HIGH_VRAM: usize = 2 * 1024 * 1024 * 1024;

/// VRAM-scaled ceiling for `QsaGpu::score` scratch on discrete GPUs.
pub fn qsa_score_scratch_max_bytes_for_vram(total_vram_bytes: usize) -> usize {
    if total_vram_bytes >= 80 * 1024 * 1024 * 1024 {
        QSA_SCORE_SCRATCH_MAX_BYTES_HIGH_VRAM
    } else if total_vram_bytes >= HIGH_VRAM_THRESHOLD_BYTES {
        QSA_SCORE_SCRATCH_MAX_BYTES_MID_HIGH_VRAM
    } else {
        QSA_SCORE_SCRATCH_MAX_BYTES_DISCRETE
    }
}

/// Number of `u32` rows allocated in `QsaGpu::score` for a 32 GiB discrete budget:
/// - On 48-SM GB10 (`sm_count < 120`): preserves `(qsa_score_grid * 3).min(QSA_SCORE_MAX_GRID)` = 288.
/// - On wide discrete GPUs (`sm_count >= 120`, RTX 5090): allocates `qsa_score_grid * 8` (`2720`
///   u32 rows = `340 * 16` u16 rows = `170 MiB` at 64K, capped at `192 MiB`) so 16-query TC
///   scoring runs at full `340 CTAs (2 CTAs/SM)` through 64K instead of starving 102/170 SMs at 40K.
pub fn qsa_score_scratch_rows_for_ctx(sm_count: usize, max_blocks: usize) -> usize {
    qsa_score_scratch_rows_for_ctx_and_vram(sm_count, max_blocks, 32 * 1024 * 1024 * 1024)
}

/// VRAM-aware [`qsa_score_scratch_rows_for_ctx`]: on `>= 48 GiB` discrete GPUs (such as 96 GiB
/// RTX PRO 6000), raises the scratch cap to 2-3 GiB so 256K, 512K, and 1M QSA prefill saturate
/// all `2 * sm_count` CTAs (`376` on 188-SM PRO 6000) instead of starving at 42-48 CTAs.
pub fn qsa_score_scratch_rows_for_ctx_and_vram(
    sm_count: usize,
    max_blocks: usize,
    total_vram_bytes: usize,
) -> usize {
    if sm_count >= W4A4_WIDE_GPU_MIN_SMS {
        let base_ideal = qsa_score_grid(sm_count).saturating_mul(8);
        let ideal = if total_vram_bytes >= 80 * 1024 * 1024 * 1024 {
            base_ideal.max(4096)
        } else {
            base_ideal
        };
        let row_bytes = max_blocks.max(1).saturating_mul(4);
        let budget = qsa_score_scratch_max_bytes_for_vram(total_vram_bytes);
        let cap_rows = (budget / row_bytes).max(qsa_score_grid(sm_count));
        ideal.min(cap_rows)
    } else {
        qsa_score_scratch_rows(sm_count)
    }
}

pub fn qsa_score_scratch_rows(sm_count: usize) -> usize {
    (qsa_score_grid(sm_count) * 3).min(QSA_SCORE_MAX_GRID)
}

/// Safe `(grid, score_stride)` for `qsa_indexer_score_topk_tc_v34_sm120`: `stride` is a multiple
/// of 32 covering `nb_max` and `grid` is strictly bounded so `grid * 16 * stride * 2 <= scratch`.
pub fn qsa_tc_score_grid_and_stride(
    sm_count: usize,
    b: usize,
    max_pos: usize,
    max_blocks: usize,
    score_u32_rows: usize,
) -> (usize, usize) {
    let nb_max = (max_pos + 1).div_ceil(QSA_BLOCK_TOKENS).clamp(1, max_blocks.max(1));
    let stride = nb_max.div_ceil(32) * 32;
    let total_bytes = score_u32_rows.saturating_mul(max_blocks.max(1)).saturating_mul(4);
    let bytes_per_cta = 16usize.saturating_mul(stride).saturating_mul(2).max(1);
    let max_ctas_by_mem = (total_bytes / bytes_per_cta).max(1);
    let tiles = b.div_ceil(16).max(1);
    let target_grid = tiles.min(score_u32_rows.clamp(1, QSA_SCORE_MAX_GRID));
    let raw_grid = target_grid.min(max_ctas_by_mem).max(1);
    let sm = sm_count.max(1);
    let aligned_grid = if raw_grid < tiles && raw_grid > sm {
        (raw_grid / sm) * sm
    } else {
        raw_grid
    };
    (aligned_grid.max(1), stride)
}

/// Device bytes of the single-stream QSA indexer cache for `max_tokens` positions over the 10
/// full-attention layers: `raw_k_buf [max_tokens, 128]` + `pooled_k_cache [max_tokens / 4, 128]`
/// F32 per layer.
pub fn qsa_indexer_cache_bytes(max_tokens: usize) -> usize {
    qwen4_core::NUM_FULL_ATTENTION_LAYERS
        * (max_tokens + max_tokens / QSA_BLOCK_TOKENS)
        * QSA_HEAD_DIM
        * 4
}

/// Device bytes of the BF16 single-stream QSA indexer cache (`raw_k` + `pooled_k` in BF16 = 400 MiB at 131K).
pub fn qsa_indexer_cache_bytes_bf16(max_tokens: usize) -> usize {
    qwen4_core::NUM_FULL_ATTENTION_LAYERS
        * (max_tokens + max_tokens / QSA_BLOCK_TOKENS)
        * QSA_HEAD_DIM
        * 2
}

/// `true` when the single-stream QSA indexer can store `raw_k`, `pooled_k`, and `idx_q` in BF16.
pub fn should_use_v34_qsa_bf16_cache(
    use_sm120: bool,
    prep_bf16_loaded: bool,
    score_bf16_loaded: bool,
) -> bool {
    use_sm120 && prep_bf16_loaded && score_bf16_loaded
}

/// Returns `true` when wide discrete Blackwell GPUs (`sm_count >= 120`) should dispatch the
/// Wave 4A Token-1 QSA sparse flash attention kernel (`1` query = exact `N=8` GQA in `m16n8k32`,
/// ZERO union bloat -> always `<= 64` KV tiles, 4 Q-regs, double-buffered `s_kv[2]`, 4 CTAs/SM!).
pub fn should_use_qsa_sparse_tok1_v36(
    use_sm120: bool,
    sm_count: usize,
    b: i32,
    loaded: bool,
) -> bool {
    use_sm120 && loaded && sm_count >= W4A4_WIDE_GPU_MIN_SMS && b >= 64
}

/// Launch grid `(pad128(max(b, b_gemm)), 2, 1)` for `full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120`.
pub fn full_attn_flash_qsa_tok1_grid(b: i32, b_gemm: i32) -> (u32, u32, u32) {
    let rows_padded = (b.max(b_gemm).max(1) as usize).div_ceil(128) * 128;
    (rows_padded as u32, 2, 1)
}

/// Safe `(grid, score_stride)` for Wave 4D 1-pass `BM=32` FP8 QSA indexer
/// (`qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120`): strictly bounded so
/// `grid * 32 * stride * 2 <= score_u32_rows * max_blocks * 4`.
pub fn qsa_bm32_grid_and_stride(
    sm_count: usize,
    b: usize,
    max_pos: usize,
    max_blocks: usize,
    score_u32_rows: usize,
) -> (usize, usize) {
    let nb_max = (max_pos + 1).div_ceil(QSA_BLOCK_TOKENS).clamp(1, max_blocks.max(1));
    let stride = nb_max.div_ceil(32) * 32;
    let total_bytes = score_u32_rows.saturating_mul(max_blocks.max(1)).saturating_mul(4);
    let bytes_per_cta = 32usize.saturating_mul(stride).saturating_mul(2).max(1);
    let max_ctas_by_mem = (total_bytes / bytes_per_cta).max(1);
    let tiles = b.div_ceil(32).max(1);
    let target_grid = tiles.min(score_u32_rows.clamp(1, QSA_SCORE_MAX_GRID));
    let raw_grid = target_grid.min(max_ctas_by_mem).max(1);
    let sm = sm_count.max(1);
    let aligned_grid = if raw_grid < tiles && raw_grid >= sm {
        (raw_grid / sm) * sm
    } else {
        raw_grid
    };
    (aligned_grid.max(1), stride)
}

/// Returns `true` when wide discrete Blackwell GPUs (`sm_count >= 120`) should dispatch the
/// Wave 4D 1-pass `BM=32` FP8 QSA indexer (2x fewer `pooled_k` reads, half regs, 0 SMEM atomics).
pub fn should_use_qsa_bm32_1pass_v36(
    use_sm120: bool,
    sm_count: usize,
    b: usize,
    max_pos: usize,
    loaded: bool,
) -> bool {
    use_sm120 && loaded && sm_count >= W4A4_WIDE_GPU_MIN_SMS && b >= 32 && max_pos >= 2048
}

/// Device bytes of the per-forward QSA scratch for `max_b` rows and `max_tokens` positions:
/// `index_qk [B, 640]`, `idx_q [B, 4, 128]` F32, `selected_blocks [B, 512]`, `num_selected`,
/// `positions [B]` i32 and the `[grid, max_tokens / 4]` u32 score scratch.
pub fn qsa_scratch_bytes(max_b: usize, max_tokens: usize) -> usize {
    max_b * (QSA_INDEX_QK_DIM + 4 * QSA_HEAD_DIM + QSA_SELECTED_BLOCKS + 2) * 4
        + QSA_SCORE_MAX_GRID * (max_tokens / QSA_BLOCK_TOKENS) * 4
}

/// `gridDim.x` of the QSA indexer scorers: `2 x SMs`, capped by [`QSA_SCORE_MAX_GRID`] (the
/// `[grid, max_blocks]` score scratch rows).
pub fn qsa_score_grid(sm_count: usize) -> usize {
    (2 * sm_count).clamp(1, QSA_SCORE_MAX_GRID)
}

#[cfg(feature = "cuda")]
mod cuda_part {
    use super::*;
    use super::super::LiveQwen4Engine;
    use super::super::config_and_types::cuda_reexports::*;
    
    
    use super::super::spec_and_grammar::cuda_reexports::*;
    
    use super::super::boot_and_vmm::*;
    
    
    
    use super::super::moe_and_layers::*;
    
    use std::ffi::c_void;
    
    use std::path::Path;
    
    
    

    use anyhow::{Context, Result, bail};
    
    use qwen4_core::{
        FULL_ATTENTION_INTERVAL, HIDDEN_SIZE, NUM_LAYERS,
    };
    
    use qwen4_kernels::{
        ComputeBackend, CudaBackend, DeviceBuffer,
    };
    
    use qwen4_weights::{
        LoadFilter, SafetensorsIndex,
    };
    
    

    
    
    
    
    
    


    /// QSA indexer weights of one full-attention layer.
    pub(in crate::gpu_engine) struct QsaLayerGpu {
        /// `[640, 2048]` (4 query heads x 128 | 1 key head x 128).
        pub(in crate::gpu_engine) index_qk_proj: DenseWeight,
        pub(in crate::gpu_engine) q_norm: GpuView, // [128] bf16
        pub(in crate::gpu_engine) k_norm: GpuView, // [128] bf16
    }

    /// Single-stream QSA indexer state: weights of the 10 full-attention layers, per-layer
    /// ElasticVMM-backed raw / 4-token pooled key caches over `max_tokens` positions (mapping
    /// only active context chunks so idle VRAM drops ~6 GiB while keeping fixed VAs for CUDA
    /// Graphs!), optional FP8 E4M3 pooled-key scales (2x less DRAM at 1M!), and Split-K Top-512
    /// 188-SM scratch.
    pub(in crate::gpu_engine) struct QsaGpu {
        pub(in crate::gpu_engine) layers: Vec<QsaLayerGpu>,
        /// Checkpoint fallback storage of the indexer weights (`None` when read from the `.q4bin`).
        pub(in crate::gpu_engine) _weights_buf: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) max_tokens: usize,
        pub(in crate::gpu_engine) raw_k: Vec<ElasticKvBacking>,             // 10 x [max_tokens, 128] bf16/f32
        pub(in crate::gpu_engine) pooled_k: Vec<ElasticKvBacking>,          // 10 x [max_tokens / 4, 128] fp8/bf16/f32
        pub(in crate::gpu_engine) pooled_k_scales: Option<Vec<DeviceBuffer>>, // 10 x [max_tokens / 4] f32 (when fp8_cache)
        pub(in crate::gpu_engine) qk: DeviceBuffer,                         // [max_b, 640] f32
        pub(in crate::gpu_engine) idx_q: DeviceBuffer,                      // [max_b, 4, 128] bf16/f32
        pub(in crate::gpu_engine) positions: DeviceBuffer,                  // [max_b] i32
        pub(in crate::gpu_engine) selected: DeviceBuffer,                   // [max_b, 512] i32
        pub(in crate::gpu_engine) num_selected: DeviceBuffer,               // [max_b] i32
        pub(in crate::gpu_engine) score: ElasticKvBacking,                  // [score_scratch_rows, max_tokens / 4] u32 (lazy)
        pub(in crate::gpu_engine) splitk_hi_hist: DeviceBuffer,             // [8, 256] u32 (8 KiB, zeroed at alloc & self-reset)
        pub(in crate::gpu_engine) splitk_lo_hist: DeviceBuffer,             // [8, 256] u32 (8 KiB, zeroed at alloc & self-reset)
        pub(in crate::gpu_engine) splitk_meta: DeviceBuffer,                // [8, 4] i32 (128 B, zeroed at alloc & self-reset)
        pub(in crate::gpu_engine) splitk_eq_buf: DeviceBuffer,              // [8, 4096] u32 (128 KiB, L2-resident tie cache)
        pub(in crate::gpu_engine) score_grid: u32,
        pub(in crate::gpu_engine) score_scratch_rows: u32,
        pub(in crate::gpu_engine) sm_count: usize,
        /// When `true`, `raw_k` and `idx_q` are 2-byte BF16 (instead of FP32).
        pub(in crate::gpu_engine) bf16_cache: bool,
        /// When `true`, `pooled_k` is 1-byte FP8 E4M3 + per-block F32 scales (`pooled_k_scales`),
        /// halving 1M QSA indexer DRAM bandwidth (`640 MB -> 320 MB`).
        pub(in crate::gpu_engine) fp8_cache: bool,
        /// Positions `0..valid_len` of the caches hold the keys of the current KV cache.
        pub(in crate::gpu_engine) valid_len: usize,
    }

    impl QsaGpu {
        /// Ensures physical 2 MiB VMM backing is mapped for `end_tokens` across all 10 layers
        /// and score scratch (fixed VAs -> 100% CUDA-Graph safe!).
        pub(in crate::gpu_engine) fn ensure_mapped(&mut self, end_tokens: usize, is_prefill_tc: bool, b: usize) -> Result<()> {
            let clamped = end_tokens.min(self.max_tokens);
            let blocks = clamped.div_ceil(QSA_BLOCK_TOKENS);
            let raw_elem = if self.bf16_cache { 2 } else { 4 };
            let pool_elem = if self.fp8_cache {
                1
            } else if self.bf16_cache {
                2
            } else {
                4
            };
            let raw_bytes = clamped * QSA_HEAD_DIM * raw_elem;
            let pool_bytes = blocks * QSA_HEAD_DIM * pool_elem;
            for rk in &mut self.raw_k {
                rk.ensure_mapped(raw_bytes)?;
            }
            for pk in &mut self.pooled_k {
                pk.ensure_mapped(pool_bytes)?;
            }
            let max_blocks = self.max_tokens / QSA_BLOCK_TOKENS;
            let max_pos = clamped.saturating_sub(1);
            let score_bytes = if is_prefill_tc {
                let (tc_grid, stride) = qsa_tc_score_grid_and_stride(
                    self.sm_count,
                    b.max(1),
                    max_pos,
                    max_blocks,
                    self.score_scratch_rows as usize,
                );
                let tc_bytes = tc_grid * 16 * stride * 2;
                if self.fp8_cache
                    && should_use_qsa_bm32_1pass_v36(true, self.sm_count, b.max(1), max_pos, true)
                {
                    let (bm32_grid, bm32_stride) = qsa_bm32_grid_and_stride(
                        self.sm_count,
                        b.max(1),
                        max_pos,
                        max_blocks,
                        self.score_scratch_rows as usize,
                    );
                    tc_bytes.max(bm32_grid * 32 * bm32_stride * 2)
                } else {
                    tc_bytes
                }
            } else {
                // Split-K decode writes `[B, max_blocks]` u16 (`<= 4 MiB` at 1M!).
                (b.max(MAX_DECODE_BATCH) * max_blocks * 2)
                    .max((self.score_grid as usize).min(b.max(1)) * max_blocks * 4)
            };
            self.score.ensure_mapped(score_bytes)?;
            Ok(())
        }

        /// Reclaims physical 2 MiB VMM pages above the idle 16K baseline when resetting state.
        pub(in crate::gpu_engine) fn reclaim_idle(&mut self) {
            let raw_elem = if self.bf16_cache { 2 } else { 4 };
            let pool_elem = if self.fp8_cache {
                1
            } else if self.bf16_cache {
                2
            } else {
                4
            };
            let idle_raw = 16_384 * QSA_HEAD_DIM * raw_elem;
            let idle_pool = 4_096 * QSA_HEAD_DIM * pool_elem;
            for rk in &mut self.raw_k {
                let _ = rk.reclaim_idle_above(idle_raw);
            }
            for pk in &mut self.pooled_k {
                let _ = pk.reclaim_idle_above(idle_pool);
            }
            let _ = self.score.reclaim_idle_above(32 * 1024 * 1024);
        }

        /// Layer `full_idx`'s indexer context for one forward (`sparse`: run the selection and
        /// the sparse attention).
        pub(in crate::gpu_engine) fn layer_ctx(&self, full_idx: usize, sparse: bool) -> QsaLayerCtx<'_> {
            let l = &self.layers[full_idx];
            QsaLayerCtx {
                index_qk_proj: &l.index_qk_proj,
                q_norm: l.q_norm,
                k_norm: l.k_norm,
                qk: self.qk.device_ptr(),
                idx_q: self.idx_q.device_ptr(),
                positions: self.positions.device_ptr(),
                raw_k: self.raw_k[full_idx].device_ptr(),
                pooled_k: self.pooled_k[full_idx].device_ptr(),
                pooled_k_scales: self
                    .pooled_k_scales
                    .as_ref()
                    .map_or(0u64, |v| v[full_idx].device_ptr()),
                max_tokens: self.max_tokens as i32,
                selected: self.selected.device_ptr(),
                num_selected: self.num_selected.device_ptr(),
                score: self.score.device_ptr(),
                splitk_hi_hist: self.splitk_hi_hist.device_ptr(),
                splitk_lo_hist: self.splitk_lo_hist.device_ptr(),
                splitk_meta: self.splitk_meta.device_ptr(),
                splitk_eq_buf: self.splitk_eq_buf.device_ptr(),
                score_grid: self.score_grid,
                score_scratch_rows: self.score_scratch_rows,
                sm_count: self.sm_count,
                bf16_cache: self.bf16_cache,
                fp8_cache: self.fp8_cache,
                sparse,
            }
        }
    }

    /// Loads the QSA indexer of every full-attention layer: from the `.q4bin` when it carries
    /// them, else from `checkpoint_dir`'s safetensors into one device buffer (~26 MB). `None`
    /// when neither has them (the engine then keeps dense attention).
    pub(in crate::gpu_engine) fn load_qsa_indexer_weights(
        flat_img: &DeviceFlatWeights,
        checkpoint_dir: &Path,
        backend: &CudaBackend,
    ) -> Result<Option<(Vec<QsaLayerGpu>, Option<DeviceBuffer>)>> {
        let full_layers: Vec<usize> = (0..NUM_LAYERS)
            .filter(|&l| (l + 1).is_multiple_of(FULL_ATTENTION_INTERVAL))
            .collect();
        let names: Vec<[(String, usize); 3]> =
            full_layers.iter().map(|&l| qsa_indexer_tensor_names(l)).collect();
        if names.iter().flatten().all(|(n, _)| flat_img.contains(n)) {
            let layers = names
                .iter()
                .map(|[(w, _), (qn, _), (kn, _)]| {
                    Ok(QsaLayerGpu {
                        index_qk_proj: view_dense(flat_img, w)?,
                        q_norm: view_raw(flat_img, qn)?,
                        k_norm: view_raw(flat_img, kn)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(Some((layers, None)));
        }
        if !checkpoint_dir.is_dir() {
            return Ok(None);
        }
        let idx = SafetensorsIndex::open_dir(
            checkpoint_dir,
            LoadFilter {
                skip_visual: true,
                skip_mtp: true,
                skip_ple_table: true,
            },
        )
        .context("open safetensors for the QSA indexer fallback")?;
        if !names.iter().flatten().all(|(n, _)| idx.contains(n)) {
            return Ok(None);
        }
        let total: usize = names.iter().flatten().map(|(_, bytes)| bytes).sum();
        let mut host = Vec::with_capacity(total);
        for (name, bytes) in names.iter().flatten() {
            let data = idx.tensor_bytes(name)?;
            if data.len() != *bytes {
                bail!("unexpected byte size for `{name}`: got {}, expected {bytes}", data.len());
            }
            host.extend_from_slice(data);
        }
        let mut dev = backend
            .alloc_device_bytes_raw(host.len())
            .context("alloc QSA indexer weights")?;
        dev.copy_from_host(&host).context("upload QSA indexer weights")?;
        let mut off = dev.device_ptr();
        let mut take = |bytes: usize| {
            let view = GpuView { ptr: off };
            off += bytes as u64;
            view
        };
        let layers = names
            .iter()
            .map(|[(_, wb), (_, qb), (_, kb)]| QsaLayerGpu {
                index_qk_proj: DenseWeight::Bf16 {
                    buf: take(*wb),
                    n: QSA_INDEX_QK_DIM as i32,
                    k: HIDDEN_SIZE as i32,
                },
                q_norm: take(*qb),
                k_norm: take(*kb),
            })
            .collect();
        Ok(Some((layers, Some(dev))))
    }

    /// Allocates the single-stream QSA indexer caches (`max_tokens` positions, a multiple of 4)
    /// and the `max_b`-row scratch around `layers`, backing large caches (`raw_k`, `pooled_k`,
    /// `score`) with ElasticVMM lazy physical pages so idle VRAM drops by ~6 GiB while keeping
    /// permanent virtual addresses for CUDA Graphs.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu_engine) fn alloc_qsa_gpu(
        backend: &CudaBackend,
        (layers, weights_buf): (Vec<QsaLayerGpu>, Option<DeviceBuffer>),
        max_tokens: usize,
        max_b: usize,
        sm_count: usize,
        total_vram_bytes: usize,
        bf16_cache: bool,
        fp8_cache: bool,
    ) -> Result<QsaGpu> {
        let max_tokens = max_tokens.div_ceil(QSA_BLOCK_TOKENS) * QSA_BLOCK_TOKENS;
        let blocks = max_tokens / QSA_BLOCK_TOKENS;
        let full = layers.len();
        let raw_elem = if bf16_cache { 2 } else { 4 };
        let pool_elem = if fp8_cache {
            1
        } else if bf16_cache {
            2
        } else {
            4
        };
        let score_grid = qsa_score_grid(sm_count);
        let score_scratch_rows =
            qsa_score_scratch_rows_for_ctx_and_vram(sm_count, blocks, total_vram_bytes);
        let raw = |bytes: usize, what: &str| {
            backend
                .alloc_device_bytes_raw(bytes)
                .with_context(|| format!("alloc QSA {what}"))
        };
        let elastic_or_raw = |total_bytes: usize, initial_bytes: usize, what: &str| -> Result<ElasticKvBacking> {
            const MIN_ELASTIC_BYTES: usize = 8 * 1024 * 1024;
            if total_bytes >= MIN_ELASTIC_BYTES
                && backend.device_properties().vmm_supported
                && let Ok(pool) = backend.alloc_elastic_vmm_kv_pool(
                    total_bytes,
                    initial_bytes.min(total_bytes),
                    initial_bytes.min(total_bytes),
                )
            {
                return Ok(ElasticKvBacking::ElasticVmm(pool));
            }
            Ok(ElasticKvBacking::Device(
                backend
                    .alloc_device_bytes_raw(total_bytes)
                    .with_context(|| format!("alloc QSA {what}"))?,
            ))
        };
        let raw_layer_bytes = max_tokens * QSA_HEAD_DIM * raw_elem;
        let raw_init_bytes = 16_384.min(max_tokens) * QSA_HEAD_DIM * raw_elem;
        let pool_layer_bytes = blocks * QSA_HEAD_DIM * pool_elem;
        let pool_init_bytes = 4_096.min(blocks) * QSA_HEAD_DIM * pool_elem;
        let raw_k = (0..full)
            .map(|_| elastic_or_raw(raw_layer_bytes, raw_init_bytes, "raw key cache"))
            .collect::<Result<Vec<_>>>()?;
        let pooled_k = (0..full)
            .map(|_| elastic_or_raw(pool_layer_bytes, pool_init_bytes, "pooled key cache"))
            .collect::<Result<Vec<_>>>()?;
        let pooled_k_scales = if fp8_cache {
            Some(
                (0..full)
                    .map(|_| raw(blocks * 4, "pooled key FP8 scales"))
                    .collect::<Result<Vec<_>>>()?,
            )
        } else {
            None
        };
        let score_total_bytes = score_scratch_rows * blocks * 4;
        let score = elastic_or_raw(
            score_total_bytes,
            (32 * 1024 * 1024).min(score_total_bytes),
            "score scratch",
        )?;
        Ok(QsaGpu {
            layers,
            _weights_buf: weights_buf,
            max_tokens,
            raw_k,
            pooled_k,
            pooled_k_scales,
            qk: raw(max_b * QSA_INDEX_QK_DIM * 4, "index_qk")?,
            idx_q: raw(max_b * 4 * QSA_HEAD_DIM * raw_elem, "idx_q")?,
            positions: raw(max_b * 4, "positions")?,
            selected: raw(max_b * QSA_SELECTED_BLOCKS * 4, "selected blocks")?,
            num_selected: raw(max_b * 4, "num selected")?,
            score,
            splitk_hi_hist: backend.alloc_device_bytes(MAX_DECODE_BATCH * 256 * 4)?,
            splitk_lo_hist: backend.alloc_device_bytes(MAX_DECODE_BATCH * 256 * 4)?,
            splitk_meta: backend.alloc_device_bytes(MAX_DECODE_BATCH * 4 * 4)?,
            splitk_eq_buf: backend.alloc_device_bytes(MAX_DECODE_BATCH * 4096 * 4)?,
            score_grid: score_grid as u32,
            score_scratch_rows: score_scratch_rows as u32,
            sm_count,
            bf16_cache,
            fp8_cache,
            valid_len: 0,
        })
    }

    /// One full-attention layer's QSA indexer weights and the single-stream indexer buffers
    /// (`raw_k` / `pooled_k` already offset to this layer).
    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) struct QsaLayerCtx<'a> {
        pub(in crate::gpu_engine) index_qk_proj: &'a DenseWeight,
        pub(in crate::gpu_engine) q_norm: GpuView,
        pub(in crate::gpu_engine) k_norm: GpuView,
        pub(in crate::gpu_engine) qk: u64,
        pub(in crate::gpu_engine) idx_q: u64,
        pub(in crate::gpu_engine) positions: u64,
        pub(in crate::gpu_engine) raw_k: u64,
        pub(in crate::gpu_engine) pooled_k: u64,
        pub(in crate::gpu_engine) pooled_k_scales: u64,
        pub(in crate::gpu_engine) max_tokens: i32,
        pub(in crate::gpu_engine) selected: u64,
        pub(in crate::gpu_engine) num_selected: u64,
        pub(in crate::gpu_engine) score: u64,
        pub(in crate::gpu_engine) splitk_hi_hist: u64,
        pub(in crate::gpu_engine) splitk_lo_hist: u64,
        pub(in crate::gpu_engine) splitk_meta: u64,
        pub(in crate::gpu_engine) splitk_eq_buf: u64,
        pub(in crate::gpu_engine) score_grid: u32,
        pub(in crate::gpu_engine) score_scratch_rows: u32,
        pub(in crate::gpu_engine) sm_count: usize,
        /// `raw_k` and `idx_q` are stored in 2-byte BF16.
        pub(in crate::gpu_engine) bf16_cache: bool,
        /// `pooled_k` is stored in 1-byte FP8 E4M3 with per-block F32 scales (`pooled_k_scales`).
        pub(in crate::gpu_engine) fp8_cache: bool,
        /// Run the block selection and the sparse attention (`start_pos + b > 2048`).
        pub(in crate::gpu_engine) sparse: bool,
    }

    /// QSA indexer of one full-attention layer for a `b`-row single-stream prefill chunk (input
    /// `x_in`, positions already in `qsa.positions`): `index_qk = x_in @ index_qk_proj^T`
    /// (`[B, 640]`), per-head GemmaRMSNorm + partial RoPE into `idx_q` and the layer's raw /
    /// 4-token pooled key caches, then (only when `qsa.sparse`) the exact top-512 block selection
    /// the sparse attention reads, one per query (`[B, 512]`): query `i`'s selection depends only
    /// on its own index query and the blocks at or before its position, so prefill stays causal.
    pub(in crate::gpu_engine) fn dispatch_qsa_indexer(
        ctx: &DenseCtx<'_>,
        qsa: &QsaLayerCtx<'_>,
        s: &ScratchGpu,
        row_offset: usize,
        b: i32,
        start_pos: i32,
        x_bf16_ready: bool,
    ) -> Result<()> {
        let x_bf16_off = ctx.x_bf16_tmp + (row_offset * HIDDEN_SIZE * 2) as u64;
        let x_f32_off = s.x_in.device_ptr() + (row_offset * HIDDEN_SIZE * 4) as u64;
        if let (Some(cb), DenseWeight::Bf16 { buf, n, k: kdim }) = (ctx.cublas, qsa.index_qk_proj)
            && should_use_hc_bf16_for_qsa_indexer(b, true, true, x_bf16_ready)
        {
            cb.gemm_bf16_f32(buf.device_ptr(), x_bf16_off, qsa.qk, (*n, b, *kdim))?;
        } else {
            launch_dense(ctx, qsa.index_qk_proj, x_f32_off, qsa.qk, b)?;
        }
        let mut p_qk = qsa.qk;
        let mut p_qn = qsa.q_norm.device_ptr();
        let mut p_kn = qsa.k_norm.device_ptr();
        let mut p_pos = qsa.positions;
        let mut p_slot = 0u64;
        let mut p_idx_q = qsa.idx_q;
        let mut p_raw = qsa.raw_k;
        let mut p_pool = qsa.pooled_k;
        let mut max_tokens = qsa.max_tokens;
        let mut eps = 1e-6f32;
        let mut b_arg = b;
        if qsa.fp8_cache {
            let Some(prep_fp8) = ctx.k.qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120.as_ref() else {
                bail!("FP8 QSA cache requires qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120");
            };
            let mut p_ph = s.pos_h.device_ptr() + (row_offset * 4) as u64;
            let mut p_pw = s.pos_w.device_ptr() + (row_offset * 4) as u64;
            let mut p_pool_sc = qsa.pooled_k_scales;
            // SAFETY: Arguments match `qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120` (14 args).
            unsafe {
                let mut args = kernel_args![
                    p_qk, p_qn, p_kn, p_pos, p_ph, p_pw, p_slot, p_idx_q, p_raw, p_pool,
                    p_pool_sc, max_tokens, eps, b_arg
                ];
                launch_pdl_if_supported(
                    prep_fp8,
                    (b as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
        } else if qsa.bf16_cache {
            let Some(prep_bf16) = ctx.k.qsa_indexer_prep_pool_mrope3d_bf16_v34_sm120.as_ref() else {
                bail!("BF16 QSA cache requires qsa_indexer_prep_pool_mrope3d_bf16_v34_sm120");
            };
            let mut p_ph = s.pos_h.device_ptr() + (row_offset * 4) as u64;
            let mut p_pw = s.pos_w.device_ptr() + (row_offset * 4) as u64;
            // SAFETY: Arguments match `qsa_indexer_prep_pool_mrope3d_bf16_v34_sm120` (13 args).
            unsafe {
                let mut args = kernel_args![
                    p_qk, p_qn, p_kn, p_pos, p_ph, p_pw, p_slot, p_idx_q, p_raw, p_pool, max_tokens,
                    eps, b_arg
                ];
                launch_pdl_if_supported(
                    prep_bf16,
                    (b as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
        } else if ctx.k.v34[V34_QSA_PREP_POOL_MROPE3D].is_some() {
            let mut p_ph = s.pos_h.device_ptr() + (row_offset * 4) as u64;
            let mut p_pw = s.pos_w.device_ptr() + (row_offset * 4) as u64;
            launch_v34(
                ctx.k,
                V34_QSA_PREP_POOL_MROPE3D,
                ((b as u32, 1, 1), (128, 1, 1)),
                ctx.stream,
                ctx.use_pdl,
                &mut kernel_args![
                    p_qk, p_qn, p_kn, p_pos, p_ph, p_pw, p_slot, p_idx_q, p_raw, p_pool, max_tokens, eps, b_arg
                ],
            )?;
        } else {
            launch_v26(
                ctx.k,
                V26_QSA_PREP_POOL,
                ((b as u32, 1, 1), (128, 1, 1)),
                ctx.stream,
                ctx.use_pdl,
                &mut kernel_args![p_qk, p_qn, p_kn, p_pos, p_slot, p_idx_q, p_raw, p_pool, max_tokens, eps, b_arg],
            )?;
        }
        if !qsa.sparse {
            return Ok(());
        }
        let mut p_score = qsa.score;
        let mut p_sel = qsa.selected;
        let mut p_nsel = qsa.num_selected;
        let mut max_blocks = (qsa.max_tokens + QSA_BLOCK_TOKENS as i32 - 1) / QSA_BLOCK_TOKENS as i32;
        if qsa.fp8_cache {
            let mut p_pool_sc = qsa.pooled_k_scales;
            let max_pos = (start_pos + b - 1).max(0) as usize;
            if should_use_qsa_bm32_1pass_v36(
                ctx.use_sm120,
                qsa.sm_count,
                b as usize,
                max_pos,
                ctx.k
                    .qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120
                    .is_some(),
            ) {
                let bm32_fn = ctx
                    .k
                    .qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120
                    .as_ref()
                    .expect("checked above");
                let (bm32_grid, stride) = qsa_bm32_grid_and_stride(
                    qsa.sm_count,
                    b as usize,
                    max_pos,
                    max_blocks as usize,
                    qsa.score_scratch_rows as usize,
                );
                let mut score_stride = stride as i32;
                // SAFETY: Arguments match `qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120` (11 args).
                unsafe {
                    let mut args = kernel_args![
                        p_idx_q, p_pool, p_pool_sc, p_pos, p_slot, p_score, p_sel, p_nsel,
                        max_blocks, score_stride, b_arg
                    ];
                    launch_pdl_if_supported(
                        bm32_fn,
                        (bm32_grid as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        ctx.stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
                return Ok(());
            }
            if should_use_v34_qsa_score_topk_tc(
                ctx.use_sm120,
                b,
                ctx.k.qsa_indexer_score_topk_tc_fp8_v35_sm120.is_some(),
            ) {
                let tc_fp8 = ctx
                    .k
                    .qsa_indexer_score_topk_tc_fp8_v35_sm120
                    .as_ref()
                    .expect("checked above");
                let (tc_grid, stride) = qsa_tc_score_grid_and_stride(
                    qsa.sm_count,
                    b as usize,
                    max_pos,
                    max_blocks as usize,
                    qsa.score_scratch_rows as usize,
                );
                let mut score_stride = stride as i32;
                // SAFETY: Arguments match `qsa_indexer_score_topk_tc_fp8_v35_sm120` (11 args).
                unsafe {
                    let mut args = kernel_args![
                        p_idx_q, p_pool, p_pool_sc, p_pos, p_slot, p_score, p_sel, p_nsel,
                        max_blocks, score_stride, b_arg
                    ];
                    launch_pdl_if_supported(
                        tc_fp8,
                        (tc_grid as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        ctx.stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
                return Ok(());
            }
            if b <= MAX_DECODE_BATCH as i32 && p_slot == 0 {
                dispatch_qsa_decode_splitk_fp8(ctx, qsa, p_pos, b)?;
                return Ok(());
            }
            bail!("FP8 QSA cache requires V35 FP8 TC prefill or Split-K decode kernels");
        }
        if qsa.bf16_cache {
            if should_use_v34_qsa_score_topk_tc(
                ctx.use_sm120,
                b,
                ctx.k.qsa_indexer_score_topk_tc_bf16_v34_sm120.is_some(),
            ) {
                let tc_bf16 = ctx
                    .k
                    .qsa_indexer_score_topk_tc_bf16_v34_sm120
                    .as_ref()
                    .expect("checked by should_use_v34_qsa_score_topk_tc");
                let max_pos = (start_pos + b - 1).max(0) as usize;
                let (tc_grid, stride) = qsa_tc_score_grid_and_stride(
                    qsa.sm_count,
                    b as usize,
                    max_pos,
                    max_blocks as usize,
                    qsa.score_scratch_rows as usize,
                );
                let mut score_stride = stride as i32;
                // SAFETY: Arguments match `qsa_indexer_score_topk_tc_bf16_v34_sm120` (10 args).
                unsafe {
                    let mut args = kernel_args![
                        p_idx_q, p_pool, p_pos, p_slot, p_score, p_sel, p_nsel, max_blocks,
                        score_stride, b_arg
                    ];
                    launch_pdl_if_supported(
                        tc_bf16,
                        (tc_grid as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        ctx.stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
                return Ok(());
            }
            if b <= MAX_DECODE_BATCH as i32
                && p_slot == 0
                && let (Some(splitk_score_fn), Some(topk_fn)) = (
                    ctx.k.qsa_decode_score_splitk_v35_sm120.as_ref(),
                    ctx.k.qsa_decode_topk_from_keys_v35_sm120.as_ref(),
                )
            {
                let mut local_win_blocks = QSA_DECODE_LOCAL_WINDOW_BLOCKS;
                let max_pos = (start_pos + b - 1).max(0) as usize;
                let nb_max = (max_pos + 1).div_ceil(QSA_BLOCK_TOKENS).clamp(1, max_blocks as usize);
                let split_grid = nb_max
                    .div_ceil(64)
                    .clamp(1, qsa.sm_count.saturating_mul(2).max(1)) as u32;
                // SAFETY: Arguments match `qsa_decode_score_splitk_v35_sm120` (7 args) and
                // `qsa_decode_topk_from_keys_v35_sm120` (6 args).
                unsafe {
                    let mut score_args = kernel_args![
                        p_idx_q,
                        p_pool,
                        p_pos,
                        p_score,
                        max_blocks,
                        local_win_blocks,
                        b_arg
                    ];
                    launch_pdl_if_supported(
                        splitk_score_fn,
                        (split_grid, 1, 1),
                        (256, 1, 1),
                        0,
                        ctx.stream,
                        ctx.use_pdl,
                        &mut score_args,
                    )?;
                    let mut topk_args =
                        kernel_args![p_pos, p_score, p_sel, p_nsel, max_blocks, b_arg];
                    launch_pdl_if_supported(
                        topk_fn,
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        ctx.stream,
                        ctx.use_pdl,
                        &mut topk_args,
                    )?;
                }
                return Ok(());
            }
            if b <= MAX_DECODE_BATCH as i32
                && let Some(dec_local_fn) =
                    ctx.k.qsa_indexer_score_topk_decode_local_v35_sm120.as_ref()
            {
                let mut local_win_blocks = QSA_DECODE_LOCAL_WINDOW_BLOCKS;
                let grid = (b as u32).min(qsa.score_grid);
                // SAFETY: Arguments match `qsa_indexer_score_topk_decode_local_v35_sm120` (10 args).
                unsafe {
                    let mut args = kernel_args![
                        p_idx_q,
                        p_pool,
                        p_pos,
                        p_slot,
                        p_score,
                        p_sel,
                        p_nsel,
                        max_blocks,
                        local_win_blocks,
                        b_arg
                    ];
                    launch_pdl_if_supported(
                        dec_local_fn,
                        (grid, 1, 1),
                        (256, 1, 1),
                        0,
                        ctx.stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
                return Ok(());
            }
            let Some(score_bf16) = ctx.k.qsa_indexer_score_topk_bf16_v34_sm120.as_ref() else {
                bail!("BF16 QSA cache (b < 16) requires qsa_indexer_score_topk_bf16_v34_sm120");
            };
            let grid = (b as u32).min(qsa.score_grid);
            // SAFETY: Arguments match `qsa_indexer_score_topk_bf16_v34_sm120` (9 args).
            unsafe {
                let mut args = kernel_args![
                    p_idx_q, p_pool, p_pos, p_slot, p_score, p_sel, p_nsel, max_blocks, b_arg
                ];
                launch_pdl_if_supported(
                    score_bf16,
                    (grid, 1, 1),
                    (256, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            return Ok(());
        }
        if should_use_v34_qsa_score_topk_tc(
            ctx.use_sm120,
            b,
            ctx.k.qsa_indexer_score_topk_tc_v34_sm120.is_some(),
        ) {
            let max_pos = (start_pos + b - 1).max(0) as usize;
            let (tc_grid, stride) = qsa_tc_score_grid_and_stride(
                qsa.sm_count,
                b as usize,
                max_pos,
                max_blocks as usize,
                qsa.score_scratch_rows as usize,
            );
            let mut score_stride = stride as i32;
            let tc_fn = ctx
                .k
                .qsa_indexer_score_topk_tc_v34_sm120
                .as_ref()
                .expect("checked by should_use_v34_qsa_score_topk_tc");
            // SAFETY: Arguments match `qsa_indexer_score_topk_tc_v34_sm120` (10 args).
            unsafe {
                let mut args = kernel_args![
                    p_idx_q, p_pool, p_pos, p_slot, p_score, p_sel, p_nsel, max_blocks, score_stride, b_arg
                ];
                launch_pdl_if_supported(
                    tc_fn,
                    (tc_grid as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            return Ok(());
        }
        let grid = (b as u32).min(qsa.score_grid);
        launch_v26(
            ctx.k,
            V26_QSA_SCORE_TOPK,
            ((grid, 1, 1), (256, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![p_idx_q, p_pool, p_pos, p_slot, p_score, p_sel, p_nsel, max_blocks, b_arg],
        )
    }

    /// Fixed-grid 188-SM Native Blackwell FP8 Tensor Core (`mma_m16n8k32_e4m3_f32_v34`) Split-K
    /// decode scorer + fused 1-launch Top-512 radix select, ascending bitonic sort & histogram
    /// self-reset (`score_splitk_tc_fp8 -> topk_select_sort_v36`). 100% CUDA-Graph capture safe!
    pub(in crate::gpu_engine) fn dispatch_qsa_decode_splitk_fp8(
        ctx: &DenseCtx<'_>,
        qsa: &QsaLayerCtx<'_>,
        mut p_pos: u64,
        b: i32,
    ) -> Result<()> {
        let (Some(score_fn), Some(select_sort_fn)) = (
            ctx.k.qsa_decode_score_splitk_tc_fp8_v35_sm120.as_ref(),
            ctx.k.qsa_decode_topk_select_sort_v36_sm120.as_ref(),
        ) else {
            bail!("V35/V36 FP8 Split-K QSA decode kernels missing from cubin");
        };
        let mut p_idx_q = qsa.idx_q;
        let mut p_pool = qsa.pooled_k;
        let mut p_pool_sc = qsa.pooled_k_scales;
        let mut p_score = qsa.score;
        let mut p_hi = qsa.splitk_hi_hist;
        let mut p_lo = qsa.splitk_lo_hist;
        let mut p_meta = qsa.splitk_meta;
        let mut p_eq = qsa.splitk_eq_buf;
        let mut p_sel = qsa.selected;
        let mut p_nsel = qsa.num_selected;
        let mut max_blocks = (qsa.max_tokens + QSA_BLOCK_TOKENS as i32 - 1) / QSA_BLOCK_TOKENS as i32;
        let mut local_win_blocks = QSA_DECODE_LOCAL_WINDOW_BLOCKS;
        let mut b_arg = b;
        let score_grid = (qsa.sm_count.saturating_mul(2).max(1)) as u32;
        let select_splits = (qsa.sm_count.div_ceil(b.max(1) as usize)).clamp(1, 64) as u32;
        // SAFETY: Argument lists match `qsa_decode_score_splitk_tc_fp8_v35_sm120` (9 args)
        // and `qsa_decode_topk_select_sort_v36_sm120` (10 args) verbatim.
        unsafe {
            let mut score_args = kernel_args![
                p_idx_q,
                p_pool,
                p_pool_sc,
                p_pos,
                p_score,
                p_hi,
                max_blocks,
                local_win_blocks,
                b_arg
            ];
            launch_pdl_if_supported(
                score_fn,
                (score_grid, 1, 1),
                (128, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut score_args,
            )?;
            let mut select_args = kernel_args![
                p_pos,
                p_score,
                p_hi,
                p_lo,
                p_meta,
                p_eq,
                p_sel,
                p_nsel,
                max_blocks,
                b_arg
            ];
            launch_pdl_if_supported(
                select_sort_fn,
                (b as u32, select_splits, 1),
                (256, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut select_args,
            )?;
        }
        Ok(())
    }

    /// CUDA-Graph-safe `_devpos` QSA indexer for single-stream FP8 sparse decode (`B = 1..=8`):
    /// projects `x_in -> index_qk`, updates FP8 `raw_k`/`pooled_k` using device `pos_ptrs`, and
    /// selects top-512 blocks across all 188 SMs with fixed grid dimensions.
    pub(in crate::gpu_engine) fn dispatch_qsa_indexer_devpos(
        ctx: &DenseCtx<'_>,
        qsa: &QsaLayerCtx<'_>,
        s: &ScratchGpu,
        pos_ptrs: (u64, u64, u64),
        b: i32,
    ) -> Result<()> {
        let Some(prep_fp8) = ctx.k.qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120.as_ref() else {
            bail!("devpos QSA graph decode requires qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120");
        };
        launch_dense(ctx, qsa.index_qk_proj, s.x_in.device_ptr(), qsa.qk, b)?;
        let mut p_qk = qsa.qk;
        let mut p_qn = qsa.q_norm.device_ptr();
        let mut p_kn = qsa.k_norm.device_ptr();
        let (mut p_pt, mut p_ph, mut p_pw) = pos_ptrs;
        let mut p_slot = 0u64;
        let mut p_idx_q = qsa.idx_q;
        let mut p_raw = qsa.raw_k;
        let mut p_pool = qsa.pooled_k;
        let mut p_pool_sc = qsa.pooled_k_scales;
        let mut max_tokens = qsa.max_tokens;
        let mut eps = 1e-6f32;
        let mut b_arg = b;
        // SAFETY: Arguments match `qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120` (14 args).
        unsafe {
            let mut args = kernel_args![
                p_qk, p_qn, p_kn, p_pt, p_ph, p_pw, p_slot, p_idx_q, p_raw, p_pool, p_pool_sc,
                max_tokens, eps, b_arg
            ];
            launch_pdl_if_supported(
                prep_fp8,
                (b as u32, 1, 1),
                (128, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args,
            )?;
        }
        dispatch_qsa_decode_splitk_fp8(ctx, qsa, p_pt, b)
    }

    impl LiveQwen4Engine {

        pub(in crate::gpu_engine) fn invalidate_qsa(&mut self) {
            if let Some(q) = self.wave3c.qsa.as_mut() {
                q.valid_len = 0;
            }
        }

        /// Packs `[10, valid_blocks, 128]` F32 QSA pooled keys into a compact BF16 scratch buffer
        /// (640 B/tok) using `qsa_pooled_k_f32_to_bf16_sm120`, returning `(device_ptr, bytes, valid_len)`.
        pub(in crate::gpu_engine) fn pack_qsa_pooled_k_compact(&mut self, prompt_len: usize) -> Result<Option<(u64, usize, usize)>> {
            let Some(qsa) = self.wave3c.qsa.as_ref() else {
                return Ok(None);
            };
            if qsa.fp8_cache {
                return Ok(None);
            }
            let valid_len = qsa.valid_len.min(prompt_len);
            let valid_blocks = valid_len / QSA_BLOCK_TOKENS;
            if valid_blocks == 0 {
                return Ok(None);
            }
            let num_layers = qsa.layers.len();
            let row_bytes = valid_blocks * QSA_HEAD_DIM * 2;
            let compact_bytes = num_layers * row_bytes;
            let cur_cap = self.qsa_compact_scratch.as_ref().map_or(0, DeviceBuffer::bytes);
            if cur_cap < compact_bytes {
                let alloc_bytes = compact_bytes.div_ceil(4096) * 4096;
                self.qsa_compact_scratch = Some(
                    self.backend
                        .alloc_device_bytes_raw(alloc_bytes)
                        .context("alloc qsa_compact_scratch")?,
                );
            }
            let dst_ptr = self
                .qsa_compact_scratch
                .as_ref()
                .expect("qsa_compact_scratch allocated")
                .device_ptr();
            if qsa.bf16_cache {
                let stream = self.backend.raw_stream();
                for l in 0..num_layers {
                    self.mem_ops.memcpy_dtod_async(
                        dst_ptr + (l * row_bytes) as u64,
                        qsa.pooled_k[l].device_ptr(),
                        row_bytes,
                        stream,
                    )?;
                }
                return Ok(Some((dst_ptr, compact_bytes, valid_blocks * QSA_BLOCK_TOKENS)));
            }
            let Some(pack_fn) = self.kernels.qsa_pooled_k_f32_to_bf16_sm120.as_ref() else {
                return Ok(None);
            };
            let total_elems = (valid_blocks * QSA_HEAD_DIM) as u32;
            let grid_x = total_elems.div_ceil(256).clamp(1, 1024);
            let mut n_layers = 1i32;
            let mut src_stride_blocks = (qsa.max_tokens / QSA_BLOCK_TOKENS) as i32;
            let mut v_blocks = valid_blocks as i32;
            for l in 0..num_layers {
                let mut p_src = qsa.pooled_k[l].device_ptr();
                let mut p_dst = dst_ptr + (l * row_bytes) as u64;
                // SAFETY: Kernel arguments match `qsa_pooled_k_f32_to_bf16_sm120` (5 args).
                unsafe {
                    let mut args: [*mut c_void; 5] = [
                        (&mut p_src as *mut u64).cast(),
                        (&mut p_dst as *mut u64).cast(),
                        (&mut n_layers as *mut i32).cast(),
                        (&mut src_stride_blocks as *mut i32).cast(),
                        (&mut v_blocks as *mut i32).cast(),
                    ];
                    pack_fn.launch(
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        self.backend.raw_stream(),
                        &mut args,
                    )?;
                }
            }
            Ok(Some((dst_ptr, compact_bytes, valid_blocks * QSA_BLOCK_TOKENS)))
        }

        /// Unpacks compact BF16 QSA pooled keys from `src_bf16_dev` back into `self.wave3c.qsa.pooled_k`
        /// and sets `q.valid_len = valid_len` so restored snapshots keep sparse O(N) QSA active.
        pub(in crate::gpu_engine) fn restore_qsa_pooled_k_from_dev(&mut self, src_bf16_dev: u64, bytes: usize, valid_len: usize) -> Result<bool> {
            let Some(qsa) = self.wave3c.qsa.as_mut() else {
                return Ok(false);
            };
            if qsa.fp8_cache {
                return Ok(false);
            }
            let valid_blocks = valid_len / QSA_BLOCK_TOKENS;
            let num_layers = qsa.layers.len();
            let row_bytes = valid_blocks * QSA_HEAD_DIM * 2;
            let expected = num_layers * row_bytes;
            if valid_blocks == 0 || bytes != expected || valid_len > qsa.max_tokens {
                return Ok(false);
            }
            qsa.ensure_mapped(valid_len, false, 1)?;
            if qsa.bf16_cache {
                let stream = self.backend.raw_stream();
                for l in 0..num_layers {
                    self.mem_ops.memcpy_dtod_async(
                        qsa.pooled_k[l].device_ptr(),
                        src_bf16_dev + (l * row_bytes) as u64,
                        row_bytes,
                        stream,
                    )?;
                }
                qsa.valid_len = valid_blocks * QSA_BLOCK_TOKENS;
                return Ok(true);
            }
            let Some(unpack_fn) = self.kernels.qsa_pooled_k_bf16_to_f32_sm120.as_ref() else {
                return Ok(false);
            };
            let total_elems = (valid_blocks * QSA_HEAD_DIM) as u32;
            let grid_x = total_elems.div_ceil(256).clamp(1, 1024);
            let mut n_layers = 1i32;
            let mut dst_stride_blocks = (qsa.max_tokens / QSA_BLOCK_TOKENS) as i32;
            let mut v_blocks = valid_blocks as i32;
            for l in 0..num_layers {
                let mut p_src = src_bf16_dev + (l * row_bytes) as u64;
                let mut p_dst = qsa.pooled_k[l].device_ptr();
                // SAFETY: Kernel arguments match `qsa_pooled_k_bf16_to_f32_sm120` (5 args).
                unsafe {
                    let mut args: [*mut c_void; 5] = [
                        (&mut p_src as *mut u64).cast(),
                        (&mut p_dst as *mut u64).cast(),
                        (&mut n_layers as *mut i32).cast(),
                        (&mut dst_stride_blocks as *mut i32).cast(),
                        (&mut v_blocks as *mut i32).cast(),
                    ];
                    unpack_fn.launch(
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        self.backend.raw_stream(),
                        &mut args,
                    )?;
                }
            }
            qsa.valid_len = valid_blocks * QSA_BLOCK_TOKENS;
            Ok(true)
        }
    }
}
#[cfg(feature = "cuda")]
pub(super) mod cuda_reexports {
    pub(in crate::gpu_engine) use super::cuda_part::*;
}
