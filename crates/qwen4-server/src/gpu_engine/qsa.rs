
use super::config_and_types::*;

#[cfg(test)]
#[path = "tests/qsa.rs"]
mod tests;

pub const QSA_MAX_TOKENS_BELOW_48_GIB: usize = 32_768;

pub fn qsa_max_tokens(override_tokens: Option<usize>, max_seq_len: usize, total_vram_bytes: usize) -> usize {
    let default = if total_vram_bytes >= HIGH_VRAM_THRESHOLD_BYTES {
        max_seq_len
    } else {
        QSA_MAX_TOKENS_BELOW_48_GIB
    };
    override_tokens.unwrap_or(default).min(max_seq_len)
}
pub const QSA_DENSE_LEN: usize = 2048;
pub const QSA_SELECTED_BLOCKS: usize = 512;
pub const QSA_BLOCK_TOKENS: usize = 4;
pub const QSA_INDEX_QK_DIM: usize = 640;
pub const QSA_HEAD_DIM: usize = 128;
pub const QSA_SCORE_MAX_GRID: usize = 376;

pub fn qsa_score_grid_for_sm(sm_count: usize, b: usize) -> usize {
    let tiles = b.div_ceil(16).max(1);
    tiles.min((2 * sm_count).clamp(1, QSA_SCORE_MAX_GRID))
}

pub fn qsa_chunk_eligible(qsa_multimodal: bool, has_mm: bool) -> bool {
    qsa_multimodal || !has_mm
}

pub fn qsa_chunk_positions(start_pos: i32, b: i32) -> Vec<i32> {
    (start_pos..start_pos + b).collect()
}

pub const QSA_UMA_GB10_PREFILL_MIN_LEN: usize = 4_096;

pub const QSA_DISCRETE_PREFILL_MIN_LEN: usize = 4_096;

pub fn resolve_qsa_prefill_min_len(unified_memory: bool, env_override: Option<usize>) -> usize {
    let default_len = if unified_memory {
        QSA_UMA_GB10_PREFILL_MIN_LEN
    } else {
        QSA_DISCRETE_PREFILL_MIN_LEN
    };
    env_override.unwrap_or(default_len).max(QSA_DENSE_LEN)
}

pub const QSA_DECODE_SPARSE_MIN_POS: usize = 8_192;
pub const QSA_DECODE_LOCAL_WINDOW_BLOCKS: i32 = 16;

pub fn resolve_qsa_decode_min_pos(env_override: Option<usize>) -> usize {
    env_override.unwrap_or(QSA_DECODE_SPARSE_MIN_POS)
}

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

pub fn qsa_forward_plan_at(
    valid_len: usize,
    start_pos: usize,
    b: usize,
    max_tokens: usize,
    qsa_prefill_min_len: usize,
) -> Option<bool> {
    let end = start_pos.checked_add(b)?;
    (b > MAX_DECODE_BATCH && start_pos <= valid_len && end <= max_tokens)
        .then(|| end > qsa_prefill_min_len.max(QSA_DENSE_LEN))
}

pub fn qsa_forward_plan(valid_len: usize, start_pos: usize, b: usize, max_tokens: usize) -> Option<bool> {
    qsa_forward_plan_at(valid_len, start_pos, b, max_tokens, QSA_DENSE_LEN)
}

pub fn should_use_v34_qsa_sparse_prefill_pair2(use_sm120: bool, b: i32, loaded: bool) -> bool {
    use_sm120 && loaded && b >= 2
}

pub fn should_use_hc_bf16_for_qsa_indexer(
    b: i32,
    has_cublas: bool,
    qsa_weight_is_bf16: bool,
    x_bf16_ready: bool,
) -> bool {
    b >= 8 && has_cublas && qsa_weight_is_bf16 && x_bf16_ready
}

pub fn should_use_v34_qsa_score_topk_tc(use_sm120: bool, b: i32, loaded: bool) -> bool {
    use_sm120 && loaded && b > MAX_DECODE_BATCH as i32
}

pub const QSA_SCORE_SCRATCH_MAX_BYTES_DISCRETE: usize = 192 * 1024 * 1024;
pub const RTX5090_QSA_SCORE_BYTES: usize = 512 * 1024 * 1024;
pub const QSA_SCORE_SCRATCH_MAX_BYTES_HIGH_VRAM: usize = 4 * 1024 * 1024 * 1024;
pub const QSA_SCORE_SCRATCH_MAX_BYTES_MID_HIGH_VRAM: usize = 2 * 1024 * 1024 * 1024;

pub fn qsa_score_scratch_max_bytes_for_vram(total_vram_bytes: usize) -> usize {
    if total_vram_bytes >= 80 * 1024 * 1024 * 1024 {
        QSA_SCORE_SCRATCH_MAX_BYTES_HIGH_VRAM
    } else if total_vram_bytes >= HIGH_VRAM_THRESHOLD_BYTES {
        QSA_SCORE_SCRATCH_MAX_BYTES_MID_HIGH_VRAM
    } else {
        QSA_SCORE_SCRATCH_MAX_BYTES_DISCRETE
    }
}

pub fn qsa_score_scratch_rows_for_ctx(sm_count: usize, max_blocks: usize) -> usize {
    qsa_score_scratch_rows_for_ctx_and_vram(sm_count, max_blocks, 32 * 1024 * 1024 * 1024)
}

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
        let budget = if sm_count == qwen4_core::RTX5090_SM_COUNT
            && (31 * 1024 * 1024 * 1024..HIGH_VRAM_THRESHOLD_BYTES).contains(&total_vram_bytes)
        {
            if max_blocks == 500_000 / QSA_BLOCK_TOKENS {
                768 * 1024 * 1024
            } else {
                RTX5090_QSA_SCORE_BYTES
            }
        } else {
            qsa_score_scratch_max_bytes_for_vram(total_vram_bytes)
        };
        let cap_rows = (budget / row_bytes).max(qsa_score_grid(sm_count));
        ideal.min(cap_rows)
    } else {
        qsa_score_scratch_rows(sm_count)
    }
}

pub fn qsa_score_scratch_rows(sm_count: usize) -> usize {
    (qsa_score_grid(sm_count) * 3).min(QSA_SCORE_MAX_GRID)
}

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

#[cfg(any(feature = "cuda", test))]
fn qsa_selector_block(rows: usize, stride: usize) -> (usize, u32) {
    if rows >= 768 && stride <= 24_576 { (0, 128) } else { (1, 512) }
}

#[cfg(any(feature = "cuda", test))]
fn qsa_score_batches(
    enabled: bool,
    sm_count: usize,
    rows: usize,
    tile: usize,
    grid: usize,
    stride: usize,
) -> impl Iterator<Item = (std::ops::Range<usize>, usize, usize)> {
    let splits = if enabled
        && sm_count == qwen4_core::RTX_PRO_6000_SM_COUNT
        && rows > MAX_DECODE_BATCH
        && stride > QSA_SELECTED_BLOCKS
    {
        qsa_score_grid(sm_count).div_ceil(grid).max(2).min(stride.div_ceil(1024 / tile))
    } else {
        1
    };
    let capacity = if splits > 1 { grid * tile } else { rows };
    (0..rows).step_by(capacity.max(1)).map(move |first| {
        let region = first..(first + capacity).min(rows);
        let blocks = grid.min(region.len().div_ceil(tile));
        (region, blocks, splits)
    })
}

pub fn qsa_indexer_cache_bytes(max_tokens: usize) -> usize {
    qwen4_core::NUM_FULL_ATTENTION_LAYERS
        * (max_tokens + max_tokens / QSA_BLOCK_TOKENS)
        * QSA_HEAD_DIM
        * 4
}

pub fn qsa_indexer_cache_bytes_bf16(max_tokens: usize) -> usize {
    qwen4_core::NUM_FULL_ATTENTION_LAYERS
        * (max_tokens + max_tokens / QSA_BLOCK_TOKENS)
        * QSA_HEAD_DIM
        * 2
}

pub fn qsa_indexer_cache_bytes_fp8(max_tokens: usize, alignment: usize) -> usize {
    qsa_indexer_cache_bytes_fp8_chunked(max_tokens, max_tokens, alignment)
}

pub fn qsa_raw_key_slots(max_b: usize) -> usize {
    max_b.max(MAX_DECODE_BATCH)
        .saturating_add(QSA_BLOCK_TOKENS - 1)
        .min(i32::MAX as usize)
        .next_power_of_two()
}

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy)]
pub(in crate::gpu_engine) struct QsaSnapshot {
    tokens: usize,
    keys: usize,
    scales: usize,
    stride: usize,
    pub(in crate::gpu_engine) tail_offset: usize,
    pub(in crate::gpu_engine) bytes: usize,
}

#[cfg(any(feature = "cuda", test))]
impl QsaSnapshot {
    pub(in crate::gpu_engine) fn new(tokens: usize, slots: usize, layers: usize) -> Option<Self> {
        if tokens == 0 || layers == 0 || slots < QSA_BLOCK_TOKENS || !slots.is_power_of_two() {
            return None;
        }
        let blocks = tokens.div_ceil(QSA_BLOCK_TOKENS);
        let keys = blocks.checked_mul(QSA_HEAD_DIM)?;
        let scales = blocks.checked_mul(size_of::<f32>())?;
        let tail = tokens % QSA_BLOCK_TOKENS;
        let row = QSA_HEAD_DIM * size_of::<u16>();
        let stride = keys.checked_add(scales)?.checked_add(tail * row)?;
        Some(Self {
            tokens,
            keys,
            scales,
            stride,
            tail_offset: ((tokens - tail) % slots).checked_mul(row)?,
            bytes: stride.checked_mul(layers)?,
        })
    }

    pub(in crate::gpu_engine) fn ranges(self, layer: usize) -> [std::ops::Range<usize>; 3] {
        let start = self.stride * layer;
        let scale = start + self.keys;
        let raw = scale + self.scales;
        [start..scale, scale..raw, raw..start + self.stride]
    }

    pub(in crate::gpu_engine) fn matches(self, prompt: usize, valid: usize, bytes: usize) -> bool {
        self.tokens == prompt && self.tokens == valid && self.bytes == bytes
    }
}

pub fn qsa_indexer_cache_bytes_fp8_chunked(
    max_tokens: usize,
    max_b: usize,
    alignment: usize,
) -> usize {
    let blocks = max_tokens.div_ceil(QSA_BLOCK_TOKENS);
    let raw_rows = (blocks * QSA_BLOCK_TOKENS).min(qsa_raw_key_slots(max_b));
    let raw = (raw_rows * QSA_HEAD_DIM * 2).next_multiple_of(alignment);
    let pooled = (blocks * QSA_HEAD_DIM).next_multiple_of(alignment);
    qwen4_core::NUM_FULL_ATTENTION_LAYERS * (raw + pooled + blocks * 4)
}

pub fn should_use_v34_qsa_bf16_cache(
    use_sm120: bool,
    prep_bf16_loaded: bool,
    score_bf16_loaded: bool,
) -> bool {
    use_sm120 && prep_bf16_loaded && score_bf16_loaded
}

pub fn should_use_qsa_sparse_tok1_v36(
    use_sm120: bool,
    sm_count: usize,
    b: i32,
    loaded: bool,
) -> bool {
    use_sm120 && loaded && sm_count >= W4A4_WIDE_GPU_MIN_SMS && b >= 64
}

pub fn full_attn_flash_qsa_tok1_grid(b: i32, b_gemm: i32) -> (u32, u32, u32) {
    let rows_padded = (b.max(b_gemm).max(1) as usize).div_ceil(128) * 128;
    (rows_padded as u32, 2, 1)
}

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

pub fn should_use_qsa_bm32_1pass_v36(
    use_sm120: bool,
    sm_count: usize,
    b: usize,
    max_pos: usize,
    loaded: bool,
) -> bool {
    use_sm120 && loaded && sm_count >= W4A4_WIDE_GPU_MIN_SMS && b >= 32 && max_pos >= 2048
}

pub fn qsa_scratch_bytes(max_b: usize, max_tokens: usize) -> usize {
    max_b * (QSA_INDEX_QK_DIM + 4 * QSA_HEAD_DIM + QSA_SELECTED_BLOCKS + 2) * 4
        + QSA_SCORE_MAX_GRID * (max_tokens / QSA_BLOCK_TOKENS) * 4
}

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

    pub(in crate::gpu_engine) struct QsaLayerGpu {
        pub(in crate::gpu_engine) index_qk_proj: DenseWeight,
        pub(in crate::gpu_engine) q_norm: GpuView,
        pub(in crate::gpu_engine) k_norm: GpuView,
    }

    pub(in crate::gpu_engine) struct QsaGpu {
        pub(in crate::gpu_engine) layers: Vec<QsaLayerGpu>,
        pub(in crate::gpu_engine) _weights_buf: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) max_tokens: usize,
        pub(in crate::gpu_engine) raw_k: Vec<ElasticKvBacking>,
        raw_slots: usize,
        pub(in crate::gpu_engine) pooled_k: Vec<ElasticKvBacking>,
        pooled_k_scales: Vec<DeviceBuffer>,
        pub(in crate::gpu_engine) qk: DeviceBuffer,
        pub(in crate::gpu_engine) idx_q: DeviceBuffer,
        pub(in crate::gpu_engine) positions: DeviceBuffer,
        pub(in crate::gpu_engine) selected: DeviceBuffer,
        pub(in crate::gpu_engine) num_selected: DeviceBuffer,
        pub(in crate::gpu_engine) score: ElasticKvBacking,
        pub(in crate::gpu_engine) splitk_hi_hist: DeviceBuffer,
        pub(in crate::gpu_engine) splitk_lo_hist: DeviceBuffer,
        pub(in crate::gpu_engine) splitk_meta: DeviceBuffer,
        pub(in crate::gpu_engine) splitk_eq_buf: DeviceBuffer,
        pub(in crate::gpu_engine) score_grid: u32,
        pub(in crate::gpu_engine) score_scratch_rows: u32,
        pub(in crate::gpu_engine) sm_count: usize,
        pub(in crate::gpu_engine) valid_len: usize,
    }

    impl QsaGpu {
        fn key_cache_bytes(&self, clamped: usize) -> (usize, usize) {
            let blocks = clamped.div_ceil(QSA_BLOCK_TOKENS);
            (
                clamped.min(self.raw_slots) * QSA_HEAD_DIM * 2,
                blocks * QSA_HEAD_DIM,
            )
        }

        pub(in crate::gpu_engine) fn snapshot(&self, prompt: usize) -> Option<QsaSnapshot> {
            if self.valid_len != prompt || prompt > self.max_tokens {
                return None;
            }
            QsaSnapshot::new(prompt, self.raw_slots, self.layers.len())
        }

        pub(in crate::gpu_engine) fn regions(
            &self,
            plan: QsaSnapshot,
        ) -> impl Iterator<Item = (std::ops::Range<usize>, u64)> {
            (0..self.layers.len()).flat_map(move |l| {
                let [keys, scales, tail] = plan.ranges(l);
                [
                    (keys, self.pooled_k[l].device_ptr()),
                    (scales, self.pooled_k_scales[l].device_ptr()),
                    (tail, self.raw_k[l].device_ptr() + plan.tail_offset as u64),
                ]
            }).filter(|(r, _)| !r.is_empty())
        }

        pub(in crate::gpu_engine) fn restore(
            &mut self,
            prompt: usize,
            valid: usize,
            bytes: usize,
            mut copy: impl FnMut(u64, std::ops::Range<usize>) -> Result<()>,
        ) -> Result<bool> {
            let Some(plan) = QsaSnapshot::new(prompt, self.raw_slots, self.layers.len()) else {
                return Ok(false);
            };
            if prompt > self.max_tokens || !plan.matches(prompt, valid, bytes) {
                return Ok(false);
            }
            self.valid_len = 0;
            self.ensure_key_caches_mapped(prompt)?;
            for (range, dst) in self.regions(plan) {
                copy(dst, range)?;
            }
            self.valid_len = prompt;
            Ok(true)
        }

        pub(in crate::gpu_engine) fn ensure_key_caches_mapped(&mut self, end_tokens: usize) -> Result<()> {
            let clamped = end_tokens.min(self.max_tokens);
            let (raw_bytes, pool_bytes) = self.key_cache_bytes(clamped);
            for rk in &mut self.raw_k {
                rk.ensure_mapped(raw_bytes)?;
            }
            for pk in &mut self.pooled_k {
                pk.ensure_mapped(pool_bytes)?;
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn ensure_mapped(&mut self, end_tokens: usize, is_prefill_tc: bool, b: usize) -> Result<()> {
            let clamped = end_tokens.min(self.max_tokens);
            self.ensure_key_caches_mapped(clamped)?;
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
                if should_use_qsa_bm32_1pass_v36(true, self.sm_count, b.max(1), max_pos, true)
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
                (b.max(MAX_DECODE_BATCH) * max_blocks * 2)
                    .max((self.score_grid as usize).min(b.max(1)) * max_blocks * 4)
            };
            self.score.ensure_mapped(score_bytes)?;
            Ok(())
        }

        pub(in crate::gpu_engine) fn reclaim_idle(&mut self) {
            let (idle_raw, idle_pool) = self.key_cache_bytes(16_384);
            for rk in &mut self.raw_k {
                let _ = rk.reclaim_idle_above(idle_raw);
            }
            for pk in &mut self.pooled_k {
                let _ = pk.reclaim_idle_above(idle_pool);
            }
            let _ = self.score.reclaim_idle_above(32 * 1024 * 1024);
        }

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
                raw_mask: (self.raw_slots - 1) as u32,
                pooled_k: self.pooled_k[full_idx].device_ptr(),
                pooled_k_scales: self.pooled_k_scales[full_idx].device_ptr(),
                max_tokens: self.max_tokens as i32,
                selected: self.selected.device_ptr(),
                num_selected: self.num_selected.device_ptr(),
                score: self.score.device_ptr(),
                splitk_hi_hist: self.splitk_hi_hist.device_ptr(),
                splitk_lo_hist: self.splitk_lo_hist.device_ptr(),
                splitk_meta: self.splitk_meta.device_ptr(),
                splitk_eq_buf: self.splitk_eq_buf.device_ptr(),
                score_scratch_rows: self.score_scratch_rows,
                sm_count: self.sm_count,
                sparse,
            }
        }
    }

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

    pub(in crate::gpu_engine) fn alloc_qsa_gpu(
        backend: &CudaBackend,
        (layers, weights_buf): (Vec<QsaLayerGpu>, Option<DeviceBuffer>),
        max_tokens: usize,
        max_b: usize,
        sm_count: usize,
        total_vram_bytes: usize,
        raw_ring: bool,
    ) -> Result<QsaGpu> {
        let max_tokens = max_tokens.div_ceil(QSA_BLOCK_TOKENS) * QSA_BLOCK_TOKENS;
        let raw_slots = qsa_raw_key_slots(if raw_ring { max_b.min(max_tokens) } else { max_tokens });
        let blocks = max_tokens / QSA_BLOCK_TOKENS;
        let full = layers.len();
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
        let raw_layer_bytes = max_tokens.min(raw_slots) * QSA_HEAD_DIM * 2;
        let raw_init_bytes = raw_layer_bytes.min(16_384 * QSA_HEAD_DIM * 2);
        let pool_layer_bytes = blocks * QSA_HEAD_DIM;
        let pool_init_bytes = 4_096.min(blocks) * QSA_HEAD_DIM;
        let raw_k = (0..full)
            .map(|_| elastic_or_raw(raw_layer_bytes, raw_init_bytes, "raw key cache"))
            .collect::<Result<Vec<_>>>()?;
        let pooled_k = (0..full)
            .map(|_| elastic_or_raw(pool_layer_bytes, pool_init_bytes, "pooled key cache"))
            .collect::<Result<Vec<_>>>()?;
        let pooled_k_scales = (0..full)
            .map(|_| raw(blocks * 4, "pooled key FP8 scales"))
            .collect::<Result<Vec<_>>>()?;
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
            raw_slots,
            pooled_k,
            pooled_k_scales,
            qk: raw(max_b * QSA_INDEX_QK_DIM * 4, "index_qk")?,
            idx_q: raw(max_b * 4 * QSA_HEAD_DIM * 2, "idx_q")?,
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
            valid_len: 0,
        })
    }

    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) struct QsaLayerCtx<'a> {
        pub(in crate::gpu_engine) index_qk_proj: &'a DenseWeight,
        pub(in crate::gpu_engine) q_norm: GpuView,
        pub(in crate::gpu_engine) k_norm: GpuView,
        pub(in crate::gpu_engine) qk: u64,
        pub(in crate::gpu_engine) idx_q: u64,
        pub(in crate::gpu_engine) positions: u64,
        pub(in crate::gpu_engine) raw_k: u64,
        raw_mask: u32,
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
        pub(in crate::gpu_engine) score_scratch_rows: u32,
        pub(in crate::gpu_engine) sm_count: usize,
        pub(in crate::gpu_engine) sparse: bool,
    }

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
        let Some(prep_fp8) = ctx.k.qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120.as_ref() else {
            bail!("FP8 QSA cache requires qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120");
        };
        let mut p_ph = s.pos_h.device_ptr() + (row_offset * 4) as u64;
        let mut p_pw = s.pos_w.device_ptr() + (row_offset * 4) as u64;
        let mut p_pool_sc = qsa.pooled_k_scales;
        let mut raw_mask = qsa.raw_mask;
        let params = 14 + usize::from(ctx.k.qsa_raw_ring);
        unsafe {
            let mut args = kernel_args![
                p_qk, p_qn, p_kn, p_pos, p_ph, p_pw, p_slot, p_idx_q, p_raw, p_pool,
                p_pool_sc, max_tokens, eps, b_arg, raw_mask
            ];
            launch_pdl_if_supported(
                prep_fp8,
                (b as u32, 1, 1),
                (128, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args[..params],
            )?;
        }
        if !qsa.sparse {
            return Ok(());
        }
        let mut p_score = qsa.score;
        let mut max_blocks = (qsa.max_tokens + QSA_BLOCK_TOKENS as i32 - 1) / QSA_BLOCK_TOKENS as i32;
        let mut p_pool_sc = qsa.pooled_k_scales;
        let max_pos = (start_pos + b - 1).max(0) as usize;
        let wide = &ctx.k.qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120;
        let narrow = &ctx.k.qsa_indexer_score_topk_tc_fp8_v35_sm120;
        let rows = b as usize;
        let (scorer, tile) = if should_use_qsa_bm32_1pass_v36(
            ctx.use_sm120, qsa.sm_count, rows, max_pos, wide.is_some(),
        ) {
            (wide.as_ref().expect("checked above"), 32)
        } else if should_use_v34_qsa_score_topk_tc(ctx.use_sm120, b, narrow.is_some()) {
            (narrow.as_ref().expect("checked above"), 16)
        } else if b <= MAX_DECODE_BATCH as i32 && p_slot == 0 {
            return dispatch_qsa_decode_splitk_fp8(ctx, qsa, p_pos, b);
        } else {
            bail!("FP8 QSA cache requires V35 FP8 TC prefill or Split-K decode kernels")
        };
        let plan = if tile == 32 { qsa_bm32_grid_and_stride } else { qsa_tc_score_grid_and_stride };
        let (grid, stride) = plan(
            qsa.sm_count, rows, max_pos, max_blocks as usize, qsa.score_scratch_rows as usize,
        );
        let batches = qsa_score_batches(
            ctx.k.qsa_indexer_split && p_slot == 0, qsa.sm_count, rows, tile, grid, stride,
        );
        let mut score_stride = stride as i32;
        for (region, blocks, splits) in batches {
            let first = region.start;
            let mut n = region.len() as i32;
            let mut positions = p_pos + (first * size_of::<i32>()) as u64;
            let mut selected = qsa.selected + (first * QSA_SELECTED_BLOCKS * size_of::<i32>()) as u64;
            let mut counts = qsa.num_selected + (first * size_of::<i32>()) as u64;
            let mut launch = |mut queries: u64, x: usize, y: usize| unsafe {
                let mut args = kernel_args![
                    queries, p_pool, p_pool_sc, positions, p_slot, p_score, selected, counts,
                    max_blocks, score_stride, n
                ];
                launch_pdl_if_supported(
                    scorer,
                    (x as u32, y as u32, 1),
                    ((tile * 8) as u32, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )
            };
            let queries = p_idx_q + (first * 4 * QSA_HEAD_DIM * size_of::<u16>()) as u64;
            launch(queries, blocks, splits)?;
            if splits == 1 {
                continue;
            }
            let Some(selectors) = &ctx.k.qsa_ordered_selectors else {
                launch(0, region.len(), 1)?;
                continue;
            };
            let (index, threads) = qsa_selector_block(region.len(), stride);
            unsafe {
                let mut args = kernel_args![positions, p_score, selected, counts, max_blocks, score_stride];
                launch_pdl_if_supported(
                    &selectors[index],
                    (region.len() as u32, 1, 1),
                    (threads, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }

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
        let mut raw_mask = qsa.raw_mask;
        let params = 14 + usize::from(ctx.k.qsa_raw_ring);
        unsafe {
            let mut args = kernel_args![
                p_qk, p_qn, p_kn, p_pt, p_ph, p_pw, p_slot, p_idx_q, p_raw, p_pool, p_pool_sc,
                max_tokens, eps, b_arg, raw_mask
            ];
            launch_pdl_if_supported(
                prep_fp8,
                (b as u32, 1, 1),
                (128, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args[..params],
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
    }
}
#[cfg(feature = "cuda")]
pub(super) mod cuda_reexports {
    pub(in crate::gpu_engine) use super::cuda_part::*;
}
