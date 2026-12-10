use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use qwen4_core::{
    HIDDEN_SIZE, VOCAB_SIZE,
};
use qwen4_kernels::{
    CapturedGraph, DeviceBuffer,
};
use qwen4_weights::SsdEngramRuntime;
use tracing::{info, warn};

use crate::qwen4_sampler::{SamplingParams, TokenSampler};
use crate::qwen4_tokenizer::{
    ENDOFTEXT_ID, IM_END_ID,
};
use super::*;
use super::config_and_types::*;
use super::config_and_types::cuda_reexports::*;
use super::scheduler::*;
use super::spec_and_grammar::*;
use super::spec_and_grammar::cuda_reexports::*;
use super::boot_and_vmm::*;
use super::moe_and_layers::*;
use super::config_and_types::cuda_memcpy2d_abi::CuMemcpy2D;



impl LiveQwen4Engine {

    /// BF16 DFlash2 tap rows of a non-speculative concurrent step (`[C, 10240]` at the start of
    /// `spec.dflash2_verify_taps`), or `0` without a speculative pool or DFlash2. Fixed for the
    /// pool's lifetime, so captured decode graphs stay valid.
    pub(in crate::gpu_engine) fn concurrent_ring_taps(&self, pool: &ConcurrentGpuPool) -> u64 {
        match (&pool.spec, &self.dflash2) {
            (Some(spec), Some(_)) => spec.dflash2_verify_taps.device_ptr(),
            _ => 0,
        }
    }

    /// Keeps each speculative slot's DFlash2 ring in step with a non-speculative concurrent
    /// step: ingests row `c`'s taps at its fed position for every eligible slot (and re-anchors
    /// gapped/empty rings when V31 partial-ring attention is loaded), so the next tick may run
    /// a speculative round. Launch-only.
    pub(in crate::gpu_engine) fn ingest_concurrent_ring_rows(
        &self,
        pool: &mut ConcurrentGpuPool,
        rows: &[DecodeRow<'_>],
    ) -> Result<()> {
        let _nvtx = crate::nvtx::range(c"ring_ingest");
        if self.concurrent_ring_taps(pool) == 0 || self.dflash2_engine_launch().is_none() {
            return Ok(());
        }
        let allow_partial = self.kernels.dflash2_attn_partial_v31.is_some();
        let Some(spec) = pool.spec.as_mut() else {
            return Ok(());
        };
        let mut ingest = Vec::new();
        let mut tap_rows = Vec::new();
        for (row, r) in rows.iter().enumerate() {
            let Some(pos) = r.kv_len.checked_sub(1) else {
                continue;
            };
            if !super::should_ingest_concurrent_ring_row(
                r.slot,
                spec.spec_slots,
                spec.dflash2_coverage.get(r.slot).copied(),
                pos,
                allow_partial,
            ) {
                continue;
            }
            tap_rows.push(row);
            ingest.push(SpecIngestRow {
                ring_slot: r.slot as i32,
                ring_pos: pos as i32,
                tap_row: row,
            });
        }
        let runs = super::coalesce_spec_ingest_runs(&tap_rows);
        for ing in &ingest {
            spec.dflash2_coverage[ing.ring_slot as usize].advance(ing.ring_pos as usize, 1);
        }
        let Some(spec) = pool.spec.as_ref() else {
            return Ok(());
        };
        self.launch_spec_ingest(spec, &ingest, &runs)
    }

    /// One iteration-level decode step over `rows` (`C = 1..=16` slots, row `c` = one slot's
    /// next token): ONE batched 40-layer forward at `B = C` (per-slot GDN state, paged FP8
    /// attention, per-slot Layer-1 PLE, expert-major MoE reading each unique expert once),
    /// then the fused NVFP4 `lm_head` top-32 in chunks of <= 8 rows and per-slot sampling.
    /// Embedding -> 40 layers at `B = C` (per-slot GDN state, paged attention, Layer-1 PLE on
    /// each row's own conv state) -> final HC mix. Launch-only (no host syncs, no H2D), so it
    /// can be captured into a [`ConcurrentDecodeGraph`]. Returns the FP16 `x` of the final mix.
    pub(in crate::gpu_engine) fn launch_concurrent_forward(
        &self,
        pool: &ConcurrentGpuPool,
        c: usize,
        ple_states: &[u64],
        plain_attn_splits: usize,
    ) -> Result<Option<u64>> {
        let dflash2_taps_bf16 = self.concurrent_ring_taps(pool);
        let stream = self.backend.raw_stream();
        let c_i32 = c as i32;
        let ple_active = !ple_states.is_empty();
        // Wave 4.13: Execute VRAM-resident Engram gather INSIDE `ConcurrentDecodeGraph`
        // (eliminating the 116.8 us/step eager launch + sync gap around `engram_gather` on C=4!).
        if ple_active
            && let Some(ref desc) = self.engram_ats_gpu
            && desc.vram_resident
            && c <= desc.max_batch
        {
            self.launch_engram_gpu_gather_on_stream(desc, c_i32, stream)?;
        }
        let mut p_emb = self.embed_tokens.device_ptr();
        let mut p_tok = self.scratch.token_ids.device_ptr();
        let mut p_hc = self.scratch.hc_streams.device_ptr();
        let mut b_arg = c_i32;
        // SAFETY: Kernel arguments match `embed_tokens_to_hc4`.
        unsafe {
            let mut args: [*mut c_void; 4] = [
                (&mut p_emb as *mut u64).cast(),
                (&mut p_tok as *mut u64).cast(),
                (&mut p_hc as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            self.kernels.embed_tokens_to_hc4.launch(
                (c as u32, 8, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )?;
        }

        let mut hc_state = HcPingPongState::primary();
        let mut full_idx = 0usize;
        for l in 0..self.layers.len() {
            let next_hc = if l == 0 && ple_active {
                None
            } else if l + 1 < self.layers.len() {
                Some(&self.layers[l + 1].attn_hc)
            } else {
                Some(&self.final_hc)
            };
            let multi = match &self.layers[l].attn {
                AttnGpu::Linear(_) => pool.gdn_layer(
                    self.linear_layer_indices[l]
                        .ok_or_else(|| anyhow!("layer {l} has no linear-state index"))?,
                ),
                AttnGpu::Full(_) => {
                    full_idx += 1;
                    if plain_attn_splits >= 1 {
                        pool.attn_layer_v25_decode(full_idx - 1, c, plain_attn_splits)
                    } else {
                        pool.attn_layer(full_idx - 1)
                    }
                }
            };
            let ctx = DenseCtx {
                multi_slot: Some(multi),
                dflash2_taps_bf16,
                ..self.dense_ctx()
            };
            dispatch_layer(
                &ctx,
                &self.layers[l],
                next_hc,
                &self.scratch,
                (c_i32, 0),
                None,
                &mut hc_state,
            )?;
            if l == 0
                && ple_active
                && let Some(ref ple) = self.ple_layer1
            {
                debug_assert!(!hc_state.next_norm_down_done);
                dispatch_ple_engram_layer1_multi_slot(
                    &self.dense_ctx(),
                    ple,
                    &self.scratch,
                    ple_states,
                    pool.ple_conv_ptrs.device_ptr(),
                )?;
            }
        }
        launch_hc_mix(&self.dense_ctx(), &self.final_hc, &self.scratch, c_i32, &mut hc_state)
    }

    /// Stage-1 Top-32 partials `[b, nvb, 32]` (raw logits + ids) into
    /// `spec.lmhead_stage1_vals / ids` for `b = 1..=spec.b_max` FP32 hidden rows at `x_f32`
    /// (`[b, 2048]`). When `vocab_mask` is `Some((ptr, words))` and V31 masked `lm_head` is
    /// loaded, disallowed tokens are masked to `-inf` strictly BEFORE top-32 selection.
    pub(in crate::gpu_engine) fn launch_batched_lmhead_stage1_v25_masked(
        &self,
        spec: &ConcurrentSpecPool,
        x_f32: u64,
        b: usize,
        vocab_mask: Option<(u64, usize)>,
    ) -> Result<Option<usize>> {
        let Some(stage1) = self.kernels.v25_multi_slot[V25_LOGITS_TOPK32_STAGE1].as_ref() else {
            return Ok(None);
        };
        // Fail closed: never launch an unmasked GPU `lm_head` when a grammar mask was requested.
        let use_fused_v27 = self.wave3c.v27_fused_lmhead
            && self.wave3c.lm_head_ts.is_some()
            && matches!(self.lm_head, DenseWeight::Nvfp4 { .. });
        if vocab_mask.is_some()
            && !batched_lmhead_can_mask(
                use_fused_v27,
                self.kernels.v31[V31_LMHEAD_MASKED].is_some(),
                self.kernels.v31[V31_APPLY_VOCAB_BITMASK].is_some(),
            )
        {
            return Ok(None);
        }
        if b == 0 || b > spec.b_max {
            bail!("batched lm_head needs 1..={} rows, got {b}", spec.b_max);
        }
        let vocab = match &self.lm_head {
            DenseWeight::Bf16 { n, .. }
            | DenseWeight::Fp8 { n, .. }
            | DenseWeight::Nvfp4 { n, .. } => *n as usize,
        };
        if vocab != VOCAB_SIZE {
            bail!("batched lm_head expects {VOCAB_SIZE} vocab rows, lm_head has {vocab}");
        }
        let ctx = self.dense_ctx();
        if let (true, Some(ts), DenseWeight::Nvfp4 { w, scales, .. }) =
            (self.wave3c.v27_fused_lmhead, self.wave3c.lm_head_ts.as_ref(), &self.lm_head)
        {
            let v29 = self.wave3c.v29.lmhead;
            let nvb = if v29 && self.wave3c.v30.lmhead {
                super::v33_lmhead_v_blocks_for_sm(
                    b,
                    spec.b_max,
                    self.hardware_profile.unified_memory,
                    self.hardware_profile.sm_count,
                )
            } else {
                concurrent_verify_lmhead_blocks(v29)
            };
            let row_bytes = (nvb * LMHEAD_TOPK_MAX_K * 4) as u64;
            let s = &self.scratch;
            for row0 in (0..b).step_by(s.max_b) {
                let chunk = (b - row0).min(s.max_b);
                launch_v26_quantize_rows(
                    &ctx,
                    (x_f32 + (row0 * HIDDEN_SIZE * 4) as u64, 0),
                    (s.v26_x_packed.device_ptr(), s.v26_x_scales.device_ptr(), s.v26_x_gs.device_ptr()),
                    chunk,
                    HIDDEN_SIZE,
                )?;
                let mut p_apk = s.v26_x_packed.device_ptr();
                let mut p_asc = s.v26_x_scales.device_ptr();
                let mut p_ags = s.v26_x_gs.device_ptr();
                let mut p_w = w.device_ptr();
                let mut p_wsc = scales.device_ptr();
                let mut p_ts = ts.device_ptr();
                let mut p_vals = spec.lmhead_stage1_vals.device_ptr() + row0 as u64 * row_bytes;
                let mut p_ids = spec.lmhead_stage1_ids.device_ptr() + row0 as u64 * row_bytes;
                let (mut b_arg, mut v_arg) = (chunk as i32, VOCAB_SIZE as i32);
                let mut blocks = nvb as i32;
                if let (Some((mask_base, mask_words)), Some(masked_fn)) =
                    (vocab_mask, self.kernels.v31[V31_LMHEAD_MASKED].as_ref())
                {
                    let mut p_mask = mask_base + (row0 * mask_words * 4) as u64;
                    let mut mw = mask_words as i32;
                    let dims = v30_lmhead_dims(chunk, nvb);
                    let args = &mut kernel_args![
                        p_apk, p_asc, p_ags, p_w, p_wsc, p_ts, p_vals, p_ids, b_arg, v_arg,
                        blocks, p_mask, mw
                    ];
                    // SAFETY: Kernel arguments match `lmhead_nvfp4_w4a4_topk32_masked_v31_sm120` (13 args, 64-row slab).
                    unsafe {
                        launch_pdl_if_supported(
                            masked_fn, dims.0, dims.1, 0, ctx.stream, ctx.use_pdl, args,
                        )?;
                    }
                    continue;
                }
                let args = &mut kernel_args![
                    p_apk, p_asc, p_ags, p_w, p_wsc, p_ts, p_vals, p_ids, b_arg, v_arg, blocks
                ];
                if v29 && self.wave3c.v30.lmhead {
                    let dims = v30_lmhead_dims(chunk, nvb);
                    launch_v30(&self.kernels, V30_LMHEAD_W4A4_TOPK32, dims, ctx.stream, ctx.use_pdl, args)?;
                } else if v29 {
                    let dims = v29_lmhead_dims(chunk, nvb);
                    launch_v29(&self.kernels, V29_LMHEAD_TOPK32, dims, ctx.stream, ctx.use_pdl, args)?;
                } else {
                    let dims = v29_lmhead_dims(chunk, nvb);
                    launch_v27(&self.kernels, V27_LMHEAD_TOPK32, dims, ctx.stream, ctx.use_pdl, args)?;
                }
            }
            return Ok(Some(nvb));
        }
        let row_bytes = (CONCURRENT_SPEC_LMHEAD_BLOCKS * LMHEAD_TOPK_MAX_K * 4) as u64;
        let Some(logits) = spec.multi_slot_logits.as_ref().map(DeviceBuffer::device_ptr) else {
            bail!("batched lm_head has neither the fused V27 kernel nor a logits buffer");
        };
        for row0 in (0..b).step_by(CONCURRENT_SPEC_LOGITS_ROWS) {
            let chunk = (b - row0).min(CONCURRENT_SPEC_LOGITS_ROWS);
            let x_chunk = x_f32 + (row0 * HIDDEN_SIZE * 4) as u64;
            if !launch_cublaslt_nvfp4_rows(&ctx, &self.lm_head, x_chunk, logits, chunk as i32)? {
                for r in (0..chunk).step_by(MAX_DECODE_BATCH) {
                    let n = (chunk - r).min(MAX_DECODE_BATCH);
                    launch_dense(
                        &ctx,
                        &self.lm_head,
                        x_chunk + (r * HIDDEN_SIZE * 4) as u64,
                        logits + (r * VOCAB_SIZE * 4) as u64,
                        n as i32,
                    )?;
                }
            }
            if let (Some((mask_base, mask_words)), Some(mask_fn)) =
                (vocab_mask, self.kernels.v31[V31_APPLY_VOCAB_BITMASK].as_ref())
            {
                let mut p_logits = logits;
                let mut p_mask = mask_base + (row0 * mask_words * 4) as u64;
                let (mut b_arg, mut v_arg, mut mw) =
                    (chunk as i32, VOCAB_SIZE as i32, mask_words as i32);
                // SAFETY: Kernel arguments match `apply_vocab_bitmask_f32_v31_sm120` (5 args).
                unsafe {
                    let mut args = kernel_args![p_logits, p_mask, b_arg, v_arg, mw];
                    mask_fn.launch(
                        ((VOCAB_SIZE as u32).div_ceil(256), chunk as u32, 1),
                        (256, 1, 1),
                        0,
                        ctx.stream,
                        &mut args,
                    )?;
                }
            }
            let mut p_logits = logits;
            let mut n_arg = VOCAB_SIZE as i32;
            let mut b_arg = chunk as i32;
            let mut k_arg = LMHEAD_TOPK_MAX_K as i32;
            let mut p_vals = spec.lmhead_stage1_vals.device_ptr() + row0 as u64 * row_bytes;
            let mut p_ids = spec.lmhead_stage1_ids.device_ptr() + row0 as u64 * row_bytes;
            let mut blocks = CONCURRENT_SPEC_LMHEAD_BLOCKS as i32;
            // SAFETY: Kernel arguments match `gpu_logits_topk32_stage1_v25_sm120` (7 args):
            // `[chunk, VOCAB_SIZE]` logits, and `[chunk, 16, 32]` partials at row `row0` of the
            // `[B_max, 16, 32]` buffers (`row0 + chunk <= b <= B_max`).
            unsafe {
                let mut args: [*mut c_void; 7] = [
                    (&mut p_logits as *mut u64).cast(),
                    (&mut n_arg as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut p_vals as *mut u64).cast(),
                    (&mut p_ids as *mut u64).cast(),
                    (&mut blocks as *mut i32).cast(),
                ];
                stage1.launch(
                    (CONCURRENT_SPEC_LMHEAD_BLOCKS as u32, chunk as u32, 1),
                    (256, 1, 1),
                    0,
                    ctx.stream,
                    &mut args,
                )?;
            }
        }
        Ok(Some(CONCURRENT_SPEC_LMHEAD_BLOCKS))
    }

    /// Flushes all slices packed into the active 128 KiB ring frame of `self.ctrl_mapped` to
    /// the GPU in ONE `copy_mapped_slices_sm120` launch (zero pageable `cuMemcpyHtoDAsync_v2`
    /// calls), then advances `ctrl_ring_slot` across 16 independent frames so consecutive
    /// async launches never overwrite in-flight host-mapped descriptors or payloads.
    pub(in crate::gpu_engine) fn flush_mapped_ctrl_slices(&mut self, stream: *mut c_void) -> Result<()> {
        const CTRL_RING_FRAMES: usize = 16;
        const CTRL_FRAME_BYTES: usize = 128 * 1024;
        if self.ctrl_packer.is_empty() {
            return Ok(());
        }
        let Some(mapped) = self.ctrl_mapped.as_mut() else {
            self.ctrl_packer.reset();
            return Ok(());
        };
        let frame_off = (self.ctrl_ring_slot % CTRL_RING_FRAMES) * CTRL_FRAME_BYTES;
        let frame_end = (frame_off + CTRL_FRAME_BYTES).min(mapped.len());
        if let Some(ref copy_fn) = self.kernels.copy_mapped_slices_sm120 {
            self.ctrl_packer
                .write_headers(&mut mapped.as_mut_slice()[frame_off..frame_end]);
            std::sync::atomic::fence(Ordering::Release);
            let base_dev = mapped.device_ptr() + frame_off as u64;
            let mut p_base = base_dev;
            let mut p_dst = base_dev + super::MappedSlicePacker::DST_PTRS_OFF as u64;
            let mut p_off = base_dev + super::MappedSlicePacker::SRC_OFFS_OFF as u64;
            let mut p_len = base_dev + super::MappedSlicePacker::BYTE_LENS_OFF as u64;
            let mut n_slices = self.ctrl_packer.len() as i32;
            // SAFETY: Kernel arguments match `copy_mapped_slices_sm120` (5 args).
            unsafe {
                let mut args: [*mut c_void; 5] = [
                    (&mut p_base as *mut u64).cast(),
                    (&mut p_dst as *mut u64).cast(),
                    (&mut p_off as *mut u64).cast(),
                    (&mut p_len as *mut u64).cast(),
                    (&mut n_slices as *mut i32).cast(),
                ];
                copy_fn.launch((n_slices as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)?;
            }
        } else {
            let slice = &mapped.as_slice()[frame_off..frame_end];
            for (dst, off, len) in self.ctrl_packer.slices() {
                // SAFETY: Source slice lives in pinned `ctrl_mapped`; stream-ordered upload.
                unsafe {
                    self.backend
                        .copy_htod_async_on_stream(dst, &slice[off..off + len], stream)?;
                }
            }
        }
        self.ctrl_packer.reset();
        self.ctrl_ring_slot = (self.ctrl_ring_slot + 1) % CTRL_RING_FRAMES;
        Ok(())
    }

    /// Packs `(dst, bytes)` into the active 128 KiB ring frame of `self.ctrl_mapped` (flushing
    /// and advancing to the next frame if full), or falls back to `memcpy_htod_async` only if
    /// `ctrl_mapped` could not be allocated.
    pub(in crate::gpu_engine) fn push_mapped_ctrl_slice(
        &mut self,
        dst: u64,
        bytes: &[u8],
        stream: *mut c_void,
    ) -> Result<()> {
        const CTRL_RING_FRAMES: usize = 16;
        const CTRL_FRAME_BYTES: usize = 128 * 1024;
        if bytes.is_empty() {
            return Ok(());
        }
        if let Some(mapped) = self.ctrl_mapped.as_mut() {
            let frame_off = (self.ctrl_ring_slot % CTRL_RING_FRAMES) * CTRL_FRAME_BYTES;
            let frame_end = (frame_off + CTRL_FRAME_BYTES).min(mapped.len());
            if self
                .ctrl_packer
                .push(&mut mapped.as_mut_slice()[frame_off..frame_end], dst, bytes)
            {
                return Ok(());
            }
            self.flush_mapped_ctrl_slices(stream)?;
            if let Some(mapped2) = self.ctrl_mapped.as_mut() {
                let frame_off2 = (self.ctrl_ring_slot % CTRL_RING_FRAMES) * CTRL_FRAME_BYTES;
                let frame_end2 = (frame_off2 + CTRL_FRAME_BYTES).min(mapped2.len());
                if self.ctrl_packer.push(
                    &mut mapped2.as_mut_slice()[frame_off2..frame_end2],
                    dst,
                    bytes,
                ) {
                    return Ok(());
                }
            }
        }
        self.mem_ops.memcpy_htod_async(dst, bytes, stream)
    }

    /// Steps 1-2 of every concurrent step: per-row `(slot, live SSM bank)` SSM / conv pointer
    /// tables (rebuilt only when that mapping changed; a speculative round flips banks) and
    /// per-row page tables (only rows whose table changed), packed via zero-copy `ctrl_mapped`.
    pub(in crate::gpu_engine) fn stage_concurrent_slot_tables(
        &mut self,
        pool: &mut ConcurrentGpuPool,
        rows: &[DecodeRow<'_>],
    ) -> Result<()> {
        use qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
        // Validate all page-table lengths BEFORE queueing any slices or updating cached host
        // state so an error can never leave `pool.row_slots` / `pool.row_tables` out of sync
        // with the GPU tables.
        for r in rows {
            if r.page_table.len() > pool.max_pages_per_seq {
                bail!(
                    "slot {} needs {} pages > {}",
                    r.slot,
                    r.page_table.len(),
                    pool.max_pages_per_seq
                );
            }
        }
        debug_assert!(
            self.ctrl_packer.is_empty(),
            "ctrl_packer must be flushed before staging concurrent slot tables"
        );
        let stream = self.backend.raw_stream();
        let slots: Vec<(usize, u8)> =
            rows.iter().map(|r| (r.slot, pool.slot_ssm_bank(r.slot))).collect();
        let slots_changed = pool.row_slots != slots;
        let mut updated_tables: Vec<(usize, Vec<u32>)> = Vec::new();
        let upload_res: Result<()> = (|| {
            if slots_changed {
                let mut ssm_tbl =
                    Vec::with_capacity(CONCURRENT_GDN_LAYERS * MAX_CONCURRENT_SLOTS * 8);
                let mut conv_tbl = Vec::with_capacity(ssm_tbl.capacity());
                for lin in 0..CONCURRENT_GDN_LAYERS {
                    for row in 0..MAX_CONCURRENT_SLOTS {
                        let (ssm, conv) = slots.get(row).map_or(
                            (
                                pool.dummy_ssm_layer.device_ptr(),
                                pool.dummy_conv_layer.device_ptr(),
                            ),
                            |&(slot, _)| {
                                (
                                    pool.slot_ssm_bank_ptrs(slot, lin).0,
                                    pool.slot_conv_ptr(slot, lin),
                                )
                            },
                        );
                        ssm_tbl.extend_from_slice(&ssm.to_le_bytes());
                        conv_tbl.extend_from_slice(&conv.to_le_bytes());
                    }
                }
                self.push_mapped_ctrl_slice(
                    pool.ssm_ptr_tables.device_ptr(),
                    &ssm_tbl,
                    stream,
                )?;
                self.push_mapped_ctrl_slice(
                    pool.conv_ptr_tables.device_ptr(),
                    &conv_tbl,
                    stream,
                )?;
            }
            for (row, r) in rows.iter().enumerate() {
                let unchanged = pool
                    .row_tables
                    .get(row)
                    .is_some_and(|existing| existing.as_slice() == r.page_table);
                if !unchanged {
                    let bytes: Vec<u8> =
                        r.page_table.iter().flat_map(|p| p.to_le_bytes()).collect();
                    self.push_mapped_ctrl_slice(
                        pool.page_tables.device_ptr()
                            + (row * pool.max_pages_per_seq * 4) as u64,
                        &bytes,
                        stream,
                    )?;
                    updated_tables.push((row, r.page_table.to_vec()));
                }
            }
            self.flush_mapped_ctrl_slices(stream)
        })();
        if let Err(err) = upload_res {
            self.ctrl_packer.reset();
            return Err(err);
        }
        if slots_changed {
            pool.row_slots = slots;
        }
        pool.row_tables.resize(rows.len(), Vec::new());
        let mut max_page_seen = 0usize;
        let mut max_slot_seen = 0usize;
        for r in rows {
            max_slot_seen = max_slot_seen.max(r.slot + 1);
            if let Some(&p) = r.page_table.iter().max() {
                max_page_seen = max_page_seen.max(p as usize + 1);
            }
        }
        if max_slot_seen > 0 {
            pool.ensure_slot_state_mapped(max_slot_seen)?;
        }
        if max_page_seen > 0 {
            pool.ensure_kv_pages_mapped(max_page_seen)?;
        }
        for (row, table) in updated_tables {
            pool.row_tables[row] = table;
        }
        Ok(())
    }

    /// Partitions `rows` into speculative-eligible indices and plain-only `(index, veto)` pairs,
    /// allowing partial-ring drafting when the V31 kernel is loaded and gating low-acceptance
    /// slots via `SlotSpecTracker` and the active [`crate::adaptive_ecu::SchedMode`].
    pub(in crate::gpu_engine) fn partition_concurrent_spec_rows(
        &self,
        pool: &ConcurrentGpuPool,
        rows: &[DecodeRow<'_>],
        k: usize,
        slot_grammars: &[Option<crate::json_grammar::JsonGrammarState>],
        slot_drafts: &[Option<SlotDraftState>],
    ) -> ConcurrentSpecPartition {
        let t_plan = Instant::now();
        let ready = self
            .dflash2
            .as_ref()
            .is_some_and(|d| d.fp8.is_some() || d.nvfp4.is_some())
            && self.kernels.dflash2_kernels().is_some()
            && self.kernels.gpu_topk_softmax_filter_reduce.is_some()
            && self.kernels.v25_loaded().iter().all(|&ok| ok)
            && matches!(self.lm_head, DenseWeight::Nvfp4 { .. });
        let spec = pool.spec.as_ref().filter(|sp| ready && sp.shortlist_len() > 0);
        let allow_partial = self.kernels.dflash2_attn_partial_v31.is_some();
        let views: Vec<ConcurrentSpecRowView<'_>> = rows
            .iter()
            .map(|r| ConcurrentSpecRowView {
                slot: r.slot,
                kv_len: r.kv_len,
                reserved_kv_rows: r.page_table.len()
                    * qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS,
                coverage: spec
                    .and_then(|sp| sp.dflash2_coverage.get(r.slot).copied())
                    .unwrap_or_default(),
                sampling: r.sampling,
            })
            .collect();
        let mut part = partition_concurrent_spec_slots(
            spec.map(|sp| sp.spec_slots),
            self.config.max_seq_len,
            self.scratch.max_b,
            &views,
            k,
            allow_partial,
        );
        if let Some(sp) = spec {
            use crate::adaptive_ecu::SchedMode;
            let active_c = rows.len();
            let unified = self.hardware_profile.unified_memory;
            let eff_k = super::select_adaptive_spec_k_v10(
                &[0],
                &[CONCURRENT_SPEC_K - 1],
                &[2.4],
                (self.scratch.max_b, active_c, k),
                self.wave3c.concurrent_spec_max_k,
                unified,
            );
            let use_fused_v27 = self.wave3c.v27_fused_lmhead
                && self.wave3c.lm_head_ts.is_some()
                && matches!(self.lm_head, DenseWeight::Nvfp4 { .. });
            let spec_can_mask = batched_lmhead_can_mask(
                use_fused_v27,
                self.kernels.v31[V31_LMHEAD_MASKED].is_some(),
                self.kernels.v31[V31_APPLY_VOCAB_BITMASK].is_some(),
            );
            let mut kept = Vec::with_capacity(part.spec_indices.len());
            for idx in part.spec_indices {
                let slot = rows[idx].slot;
                let grammar_ref = slot_grammars.get(slot).and_then(|g| g.as_ref());
                let has_grammar = grammar_ref.is_some();
                let has_tool_grammar = slot_drafts
                    .get(slot)
                    .and_then(|st| st.as_ref())
                    .is_some_and(|st| st.tool_grammar.is_some());
                let tool_in_thinking = has_tool_grammar
                    && self.tokenizer.think_open_id().is_some_and(|open| {
                        let hist = rows[idx].history;
                        let open_pos = hist.iter().rposition(|&t| t == open);
                        let close_pos = self
                            .tokenizer
                            .think_close_id()
                            .and_then(|close| hist.iter().rposition(|&t| t == close));
                        match (open_pos, close_pos) {
                            (Some(o), Some(c)) => o > c,
                            (Some(_), None) => true,
                            _ => false,
                        }
                    });
                let in_thinking = grammar_ref
                    .map_or(tool_in_thinking, |g| g.is_in_thinking());
                let ecu_has_grammar = ecu_spec_gate_has_grammar(
                    active_c,
                    has_grammar || has_tool_grammar,
                    in_thinking,
                );
                if has_grammar && !spec_can_mask {
                    part.plain_vetoes.push((idx, SpecRowVeto::SeqLimit));
                    continue;
                }
                let allow = match self.sched_mode {
                    SchedMode::AlwaysPlain => active_c <= 1,
                    SchedMode::AlwaysSpec => true,
                    SchedMode::Wave9 => sp
                        .slot_spec_trackers
                        .get(slot)
                        .is_none_or(|tr| tr.allow_spec(active_c)),
                    SchedMode::EcuAdaptive => {
                        let energy_mult = self
                            .ecu_supervisor
                            .power_policy()
                            .spec_energy_multiplier(self.ecu_supervisor.snapshot().temp_c);
                        let gate_ctx = EcuSpecGateCtx {
                            active_c,
                            k: eff_k,
                            has_grammar: ecu_has_grammar,
                            unified,
                            timers: &self.ecu_timers,
                            model: &self.ecu_model,
                            energy_multiplier: energy_mult,
                        };
                        sp.slot_spec_trackers
                            .get(slot)
                            .is_none_or(|tr| ecu_slot_allow_spec_with_energy(tr, &gate_ctx))
                    }
                };
                if allow {
                    if ecu_has_grammar {
                        part.has_active_json_spec = true;
                    }
                    kept.push(idx);
                } else {
                    part.plain_vetoes.push((idx, SpecRowVeto::LowAcceptance));
                }
            }
            part.spec_indices = kept;
        }
        self.ecu_telemetry
            .record_plan_ns(t_plan.elapsed().as_nanos() as u64);
        part
    }

    /// Memory-bounds admission check for per-slot speculative decode: returns `true` when the
    /// speculative pool, DFlash2, V25 kernels, and NVFP4 `lm_head` are ready, V31 partial-ring
    /// attention is loaded whenever any slot lacks a full ring, and every row fits `k` rows of
    /// KV/context/pool memory (per-slot sampling penalties, low acceptance, or empty rings ride
    /// inside the same pass at `slot_draft_lens[c] = 0`).
    pub(in crate::gpu_engine) fn can_run_concurrent_spec_memory_bounds_rows(
        &self,
        pool: &ConcurrentGpuPool,
        rows: &[DecodeRow<'_>],
        k: usize,
    ) -> bool {
        let ready = self
            .dflash2
            .as_ref()
            .is_some_and(|d| d.fp8.is_some() || d.nvfp4.is_some())
            && self.kernels.dflash2_kernels().is_some()
            && self.kernels.gpu_topk_softmax_filter_reduce.is_some()
            && self.kernels.v25_loaded().iter().all(|&ok| ok)
            && matches!(self.lm_head, DenseWeight::Nvfp4 { .. });
        let spec = pool.spec.as_ref().filter(|sp| ready && sp.shortlist_len() > 0);
        let allow_partial = self.kernels.dflash2_attn_partial_v31.is_some();
        let views: Vec<ConcurrentSpecRowView<'_>> = rows
            .iter()
            .map(|r| ConcurrentSpecRowView {
                slot: r.slot,
                kv_len: r.kv_len,
                reserved_kv_rows: r.page_table.len()
                    * qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS,
                coverage: spec
                    .and_then(|sp| sp.dflash2_coverage.get(r.slot).copied())
                    .unwrap_or_default(),
                sampling: r.sampling,
            })
            .collect();
        if !allow_partial
            && views.iter().any(|r| {
                r.kv_len
                    .checked_sub(1)
                    .is_none_or(|pos| !r.coverage.is_valid(DFLASH2_SLIDING_WINDOW, pos))
            })
        {
            return false;
        }
        let max_rows = spec.map_or(self.scratch.max_b, |sp| self.scratch.max_b.min(sp.b_max));
        can_run_concurrent_spec_memory_bounds(
            spec.map(|sp| sp.spec_slots),
            self.config.max_seq_len,
            max_rows,
            &views,
            k,
        )
    }

    /// Stage 1 of a speculative round for `c` slots (`B = c * 8` rows, controls already on
    /// the device: `d_anchors`, `d_base_pos`, `d_slot_ids`, `d_row_pos` / `d_row_slots` of
    /// the block rows, the draft half of `d_sample_f32` / `d_rng_u32`): the batched 5-layer
    /// FP8 DFlash2 block pass over every slot's ring (the single-stream `emit_dflash2_draft`
    /// op order: input RMSNorm, pre conv, QKV, QK norm + RoPE, sliding attention, O, post
    /// conv + RMSNorm, pre conv, gate / up + SwiGLU, down, post conv + next RMSNorm), then
    /// the final norm, `hidden_proj` and the shortlist `lm_head` Top-32 of the `c * 7` MASK
    /// rows, their `T = 1` softmax, and one candidate-selector walk per slot into
    /// `d_draft_ids [c, 7]` and `d_draft_topk_* [c, 7, 32]`. Launch-only.
    /// Graph A: [`Self::launch_spec_draft`] through a per-`c` CUDA graph. Every draft kernel
    /// argument is a fixed pool / engine address or a function of `c`, except the shortlist
    /// length, which `dflash2_shortlist_lmhead_dynlen_v29_sm120` reads from `d_short_len`;
    /// so with that kernel on, a `c`'s first round runs eagerly, its second captures and
    /// later rounds replay (bounded LRU, a failed capture keeps that `c` eager).
    pub(in crate::gpu_engine) fn launch_spec_draft_graphed(
        &mut self,
        spec: &mut ConcurrentSpecPool,
        c: usize,
        draft_blk: usize,
    ) -> Result<()> {
        let key = concurrent_spec_graph_key(c, draft_blk, false, false, 1);
        let enabled = self.concurrent_spec_graphs_env && self.wave3c.v29.dflash2_dynlen;
        match spec.draft_graphs.action(key, enabled, self.use_cuda_graphs, false) {
            SpecGraphAction::Replay => match spec.draft_graphs.get(key) {
                Some(graph) => {
                    graph.launch_on(&self.backend)?;
                    self.wave3c.concurrent_spec_draft_graph_hits += 1;
                    Ok(())
                }
                None => self.launch_spec_draft(spec, c, draft_blk),
            },
            SpecGraphAction::Capture => {
                let launched = match self.backend.begin_graph_capture() {
                    Ok(()) => self.launch_spec_draft(spec, c, draft_blk),
                    Err(err) => Err(anyhow!("begin graph capture: {err}")),
                };
                let graph = self.backend.end_graph_capture();
                match (launched, graph) {
                    (Ok(()), Ok(graph)) => {
                        graph.launch_on(&self.backend)?;
                        spec.draft_graphs.insert(key, graph);
                        Ok(())
                    }
                    (launched, graph) => {
                        warn!(
                            c,
                            draft_blk,
                            capture = ?launched.err(),
                            instantiate = ?graph.err(),
                            "concurrent speculative draft graph capture failed; this C stays eager"
                        );
                        spec.draft_graphs.mark_failed(key);
                        self.launch_spec_draft(spec, c, draft_blk)
                    }
                }
            }
            SpecGraphAction::Eager => self.launch_spec_draft(spec, c, draft_blk),
        }
    }

    pub(in crate::gpu_engine) fn launch_spec_draft(
        &self,
        spec: &ConcurrentSpecPool,
        c: usize,
        draft_blk: usize,
    ) -> Result<()> {
        let Some((dl, d)) = self.dflash2_engine_launch() else {
            bail!("concurrent speculative draft needs DFlash2 and its V15 kernels");
        };
        if d.fp8.is_none() && d.nvfp4.is_none() {
            bail!("concurrent speculative draft needs FP8 or NVFP4 DFlash2 linears");
        }
        let k = &self.kernels;
        let (blk, h) = (draft_blk.clamp(2, CONCURRENT_SPEC_K), DFLASH2_HIDDEN);
        let b = c * blk;
        let draft_steps = blk - 1;
        let tail_rows = c * draft_steps;
        let (b_h, b_res, b_norm, b_conv) = (
            spec.blk_h.device_ptr(),
            spec.blk_res.device_ptr(),
            spec.blk_norm.device_ptr(),
            spec.blk_conv.device_ptr(),
        );
        // `[B, 512]` conv coefficients live in `tail_hidden` until the layers are done.
        let b_coeffs = spec.tail_hidden.device_ptr();
        let (b_qkv, b_attn) = (spec.blk_qkv.device_ptr(), spec.blk_attn_out.device_ptr());
        let rings = spec.dflash2_rings.device_ptr();
        let (row_slots, row_pos) = (spec.d_row_slots.device_ptr(), spec.d_row_pos.device_ptr());
        const CONV_PROJ_N: usize = 512;

        // 1. Row c * 8 embeds slot c's anchor, rows c * 8 + 1..8 the MASK token.
        let mut p_emb = self.embed_tokens.device_ptr();
        let mut p_anchor = spec.d_anchors.device_ptr();
        let mut mask = d.cfg.mask_token_id;
        let mut p_out = b_h;
        let (mut c_a, mut blk_a) = (c as i32, blk as i32);
        launch_v25(
            k,
            V25_DFLASH2_EMBED,
            (((h as u32).div_ceil(256), b as u32, 1), (256, 1, 1)),
            dl.stream,
            dl.use_pdl,
            &mut kernel_args![p_emb, p_anchor, mask, p_out, c_a, blk_a],
        )?;

        // 2. Five layers over all B rows.
        let conv_rmsnorm = dl.k.conv_rmsnorm_v19.filter(|_| dl.v19);
        let splits = V21_DFLASH2_SPLITKV_SPLITS as i32;
        let mut x = b_h;
        let mut normed_by_prev = false;
        for l in 0..DFLASH2_NUM_LAYERS {
            let ly = &d.layout.layers[l];
            if !normed_by_prev {
                let residual = if l == 0 { 0 } else { b_res };
                launch_dflash2_rmsnorm(&dl, x, residual, d.w(ly.input_norm), b_norm, b_res, b)?;
            }
            launch_v25_gemm_bf16(&dl, k, d.w(ly.attn_conv_proj), (b_norm, b_coeffs), (CONV_PROJ_N, h), b)?;
            launch_dflash2_grouped_conv_rows(&dl, (b_norm, b_coeffs, d.w(ly.attn_conv_base), b_conv), 0, b)?;
            if let Some(nv) = d.nvfp4.as_ref().filter(|_| k.v34[V34_DFLASH2_GEMM_NVFP4_TC].is_some()) {
                let qkv_mat = nv.layout.layers[l].qkv;
                launch_v34_gemm_nvfp4_dflash2(&dl, k, nv, qkv_mat, (b_conv, b_qkv), b, qkv_mat.n)?;
            } else if let Some(fp8) = d.fp8.as_ref() {
                launch_v25_gemm_fp8(&dl, k, fp8, fp8.layout.layers[l].qkv, (b_conv, b_qkv), b)?;
            } else {
                bail!("concurrent speculative draft requires V34 NVFP4 kernel when only NVFP4 DFlash2 is loaded");
            }
            launch_v25_qk_norm_rope(&dl, k, d, (l, rings), (b_qkv, row_slots, row_pos), b, false)?;
            {
                let mut p_qkv = b_qkv;
                let mut p_kr = rings + (2 * l * DFLASH2_RING_KV_LAYER_BYTES) as u64;
                let mut p_vr = rings + ((2 * l + 1) * DFLASH2_RING_KV_LAYER_BYTES) as u64;
                let mut p_prefix = spec.d_base_pos.device_ptr();
                let mut p_ctx_from = spec.d_ctx_from.device_ptr();
                let mut p_slots = spec.d_slot_ids.device_ptr();
                let mut p_o = 0u64;
                let mut p_po = spec.dflash2_splitkv_out.device_ptr();
                let mut p_pm = spec.dflash2_splitkv_m.device_ptr();
                let mut p_pl = spec.dflash2_splitkv_l.device_ptr();
                let (mut ns, mut causal) = (splits, 1i32);
                let mut stride = (CONCURRENT_SPEC_RING_BYTES / 2) as i32;
                let dims = ((2, splits as u32, (c * blk.div_ceil(2)) as u32), (128, 1, 1));
                if k.v34[V34_DFLASH2_ATTN_SLIDING_1X_QKT].is_some() {
                    launch_v34(
                        k,
                        V34_DFLASH2_ATTN_SLIDING_1X_QKT,
                        dims,
                        dl.stream,
                        dl.use_pdl,
                        &mut kernel_args![
                            p_qkv, p_kr, p_vr, p_prefix, p_ctx_from, p_slots, p_o, p_po, p_pm,
                            p_pl, ns, causal, blk_a, stride
                        ],
                    )?;
                } else if let Some(ref func) = k.dflash2_attn_partial_v31 {
                    // SAFETY: Kernel arguments match `dflash2_attn_sliding_bf16_tc_multi_slot_v31_sm120` (14 args).
                    unsafe {
                        let mut args = kernel_args![
                            p_qkv, p_kr, p_vr, p_prefix, p_ctx_from, p_slots, p_o, p_po, p_pm,
                            p_pl, ns, causal, blk_a, stride
                        ];
                        launch_pdl_if_supported(
                            func,
                            dims.0,
                            dims.1,
                            0,
                            dl.stream,
                            dl.use_pdl,
                            &mut args,
                        )?;
                    }
                } else {
                    launch_v25(
                        k,
                        V25_DFLASH2_ATTN,
                        dims,
                        dl.stream,
                        dl.use_pdl,
                        &mut kernel_args![
                            p_qkv, p_kr, p_vr, p_prefix, p_slots, p_o, p_po, p_pm, p_pl, ns,
                            causal, blk_a, stride
                        ],
                    )?;
                }
            }
            launch_dflash2_attn_reduce_rows(
                &dl,
                (
                    spec.dflash2_splitkv_out.device_ptr(),
                    spec.dflash2_splitkv_m.device_ptr(),
                    spec.dflash2_splitkv_l.device_ptr(),
                ),
                b_attn,
                splits,
                b,
            )?;
            if let Some(nv) = d.nvfp4.as_ref().filter(|_| k.v34[V34_DFLASH2_GEMM_NVFP4_TC].is_some()) {
                let o_mat = nv.layout.layers[l].o;
                launch_v34_gemm_nvfp4_dflash2(&dl, k, nv, o_mat, (b_attn, b_h), b, o_mat.n)?;
            } else if let Some(fp8) = d.fp8.as_ref() {
                launch_v25_gemm_fp8(&dl, k, fp8, fp8.layout.layers[l].o, (b_attn, b_h), b)?;
            } else {
                bail!("DFlash2 concurrent draft o-proj requires FP8 weights or NVFP4 weights with V34_DFLASH2_GEMM_NVFP4_TC loaded");
            }
            match conv_rmsnorm {
                Some(func) => launch_dflash2_conv_rmsnorm_rows(
                    &dl,
                    func,
                    (b_h, b_coeffs, d.w(ly.attn_conv_base)),
                    (b_res, d.w(ly.post_attn_norm)),
                    (b_norm, b_res),
                    b,
                )?,
                None => {
                    launch_dflash2_grouped_conv_rows(&dl, (b_h, b_coeffs, d.w(ly.attn_conv_base), b_conv), 1, b)?;
                    launch_dflash2_rmsnorm(&dl, b_conv, b_res, d.w(ly.post_attn_norm), b_norm, b_res, b)?;
                }
            }
            launch_v25_gemm_bf16(&dl, k, d.w(ly.mlp_conv_proj), (b_norm, b_coeffs), (CONV_PROJ_N, h), b)?;
            launch_dflash2_grouped_conv_rows(&dl, (b_norm, b_coeffs, d.w(ly.mlp_conv_base), b_conv), 0, b)?;
            if let Some(nv) = d.nvfp4.as_ref().filter(|_| k.v34[V34_DFLASH2_GEMM_NVFP4_TC].is_some()) {
                let g_mat = nv.layout.layers[l].gate;
                let u_mat = nv.layout.layers[l].up;
                let d_mat = nv.layout.layers[l].down;
                let gu_ld = g_mat.n + u_mat.n;
                launch_v34_gemm_nvfp4_dflash2(
                    &dl,
                    k,
                    nv,
                    g_mat,
                    (b_conv, spec.blk_mlp_gu.device_ptr()),
                    b,
                    gu_ld,
                )?;
                launch_v34_gemm_nvfp4_dflash2(
                    &dl,
                    k,
                    nv,
                    u_mat,
                    (b_conv, spec.blk_mlp_gu.device_ptr() + (g_mat.n * 2) as u64),
                    b,
                    gu_ld,
                )?;
                launch_dflash2_swiglu_rows(&dl, spec.blk_mlp_gu.device_ptr(), spec.blk_mlp_mid.device_ptr(), b)?;
                launch_v34_gemm_nvfp4_dflash2(
                    &dl,
                    k,
                    nv,
                    d_mat,
                    (spec.blk_mlp_mid.device_ptr(), b_h),
                    b,
                    d_mat.n,
                )?;
            } else if let Some(fp8) = d.fp8.as_ref() {
                let fl = &fp8.layout.layers[l];
                if super::should_use_v34_dflash2_fp8_gemm(
                    b,
                    k.v34[V34_DFLASH2_GATE_UP_SWIGLU_FP8].is_some(),
                ) {
                    let mut pw = fp8.w(fl.gate_up);
                    let mut ps = fp8.s(fl.gate_up);
                    let mut px = b_conv;
                    let mut pm = spec.blk_mlp_mid.device_ptr();
                    let mut n_mid = (fl.gate_up.n / 2) as i32;
                    let mut k_a = fl.gate_up.k as i32;
                    let mut b_a = b as i32;
                    launch_v34(
                        k,
                        V34_DFLASH2_GATE_UP_SWIGLU_FP8,
                        (((n_mid as usize).div_ceil(32) as u32, b.div_ceil(32) as u32, 1), (128, 1, 1)),
                        dl.stream,
                        dl.use_pdl,
                        &mut kernel_args![pw, ps, px, pm, n_mid, k_a, b_a],
                    )?;
                } else {
                    launch_v25_gemm_fp8(&dl, k, fp8, fl.gate_up, (b_conv, spec.blk_mlp_gu.device_ptr()), b)?;
                    launch_dflash2_swiglu_rows(&dl, spec.blk_mlp_gu.device_ptr(), spec.blk_mlp_mid.device_ptr(), b)?;
                }
                launch_v25_gemm_fp8(&dl, k, fp8, fl.down, (spec.blk_mlp_mid.device_ptr(), b_h), b)?;
            } else {
                bail!("DFlash2 concurrent draft MLP requires FP8 weights or NVFP4 weights with V34_DFLASH2_GEMM_NVFP4_TC loaded");
            }
            match conv_rmsnorm {
                Some(func) => {
                    // The next layer's input RMSNorm, or the final norm (no residual out).
                    let (norm_w, residual_out) = match d.layout.layers.get(l + 1) {
                        Some(next) => (d.w(next.input_norm), b_res),
                        None => (d.w(d.layout.norm), 0),
                    };
                    launch_dflash2_conv_rmsnorm_rows(
                        &dl,
                        func,
                        (b_h, b_coeffs, d.w(ly.mlp_conv_base)),
                        (b_res, norm_w),
                        (b_norm, residual_out),
                        b,
                    )?;
                    normed_by_prev = true;
                }
                None => {
                    launch_dflash2_grouped_conv_rows(&dl, (b_h, b_coeffs, d.w(ly.mlp_conv_base), b_conv), 1, b)?;
                    x = b_conv;
                }
            }
        }
        if !normed_by_prev {
            launch_dflash2_rmsnorm(&dl, x, b_res, d.w(d.layout.norm), b_norm, 0, b)?;
        }

        // 3. MASK rows 1..8 of every slot -> `[c * 7, 2048]` BF16 (selector state) + FP16
        // (shortlist lm_head input, in `blk_attn_out`).
        let tail = spec.tail_hidden.device_ptr();
        {
            let (mut p_src, mut p_bf16, mut p_fp16) = (b_norm, tail, b_attn);
            launch_v25(
                k,
                V25_DFLASH2_GATHER_TAIL,
                (((h as u32).div_ceil(256), tail_rows as u32, 1), (256, 1, 1)),
                dl.stream,
                dl.use_pdl,
                &mut kernel_args![p_src, p_bf16, p_fp16, c_a, blk_a],
            )?;
        }
        launch_v25_gemm_bf16(
            &dl,
            k,
            d.w(d.layout.hidden_proj),
            (tail, spec.proj_hidden.device_ptr()),
            (DFLASH2_SELECTOR_RANK, h),
            tail_rows,
        )?;
        let DenseWeight::Nvfp4 {
            w: lm_w,
            scales: lm_sc,
            tensor_scale: lm_ts,
            k: lm_k,
            ..
        } = &self.lm_head
        else {
            bail!("concurrent speculative draft needs the NVFP4 lm_head");
        };
        let min_w4a4_tail = if self.hardware_profile.sm_count >= 180 { 1 } else { 16 };
        let mut num_partials = CONCURRENT_SPEC_LMHEAD_BLOCKS as i32;
        if tail_rows >= min_w4a4_tail
            && tail_rows <= self.scratch.max_b
            && self.wave3c.v29.dflash2_dynlen
            && let (Some(ts_buf), Some(q16_fn), Some(w4a4_fn)) = (
                self.wave3c.lm_head_ts.as_ref(),
                k.nvfp4_quantize_rows_fp16_v33_sm120.as_ref(),
                k.dflash2_shortlist_lmhead_w4a4_v33_sm120.as_ref(),
            )
        {
            let nvb = super::v33_shortlist_nvb_for_sm(
                tail_rows,
                spec.b_max,
                self.hardware_profile.unified_memory,
                self.hardware_profile.sm_count,
            );
            num_partials = nvb as i32;
            let s = &self.scratch;
            let mut p_src = b_attn;
            let mut p_apk = s.v26_x_packed.device_ptr();
            let mut p_asc = s.v26_x_scales.device_ptr();
            let mut p_ags = s.v26_x_gs.device_ptr();
            let mut rows_a = tail_rows as i32;
            let mut k_a = *lm_k;
            // SAFETY: Kernel arguments match `nvfp4_quantize_rows_fp16_v33_sm120` (6 args).
            unsafe {
                launch_pdl_if_supported(
                    q16_fn,
                    ((tail_rows as u32).div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    dl.stream,
                    dl.use_pdl,
                    &mut kernel_args![p_src, p_apk, p_asc, p_ags, rows_a, k_a],
                )?;
            }
            let mut p_w = lm_w.device_ptr();
            let mut p_wsc = lm_sc.device_ptr();
            let mut p_ts = ts_buf.device_ptr();
            let mut p_short = spec.shortlist_ids.device_ptr();
            let mut p_short_len = spec.d_short_len.device_ptr();
            let mut p_pv = spec.lmhead_stage1_vals.device_ptr();
            let mut p_pi = spec.lmhead_stage1_ids.device_ptr();
            let mut b_a = tail_rows as i32;
            let mut blocks = num_partials;
            let dims = v30_lmhead_dims(tail_rows, nvb);
            // SAFETY: Kernel arguments match `dflash2_shortlist_lmhead_w4a4_v33_sm120` (12 args).
            unsafe {
                launch_pdl_if_supported(
                    w4a4_fn,
                    dims.0,
                    dims.1,
                    0,
                    dl.stream,
                    dl.use_pdl,
                    &mut kernel_args![
                        p_apk, p_asc, p_ags, p_w, p_wsc, p_ts, p_short, p_short_len,
                        p_pv, p_pi, b_a, blocks
                    ],
                )?;
            }
        } else {
            let (mut p_w, mut p_s, mut ts) = (lm_w.device_ptr(), lm_sc.device_ptr(), *lm_ts);
            let mut p_x = b_attn;
            let mut p_short = spec.shortlist_ids.device_ptr();
            let (mut k_a, mut b_a, mut tk) = (*lm_k, tail_rows as i32, LMHEAD_TOPK_MAX_K as i32);
            let mut p_pv = spec.lmhead_stage1_vals.device_ptr();
            let mut p_pi = spec.lmhead_stage1_ids.device_ptr();
            let dims = ((num_partials as u32, tail_rows.div_ceil(8) as u32, 1), (256, 1, 1));
            if self.wave3c.v29.dflash2_dynlen {
                // V29: the length comes from `d_short_len` (written by
                // `upload_shortlist_appendix`), so Graph A replays this launch as captured.
                let mut p_short_len = spec.d_short_len.device_ptr();
                launch_v29(
                    k,
                    V29_DFLASH2_SHORTLIST_DYNLEN,
                    dims,
                    dl.stream,
                    dl.use_pdl,
                    &mut kernel_args![p_w, p_s, ts, p_x, p_short, p_short_len, k_a, b_a, tk, p_pv, p_pi],
                )?;
            } else {
                let mut short_len = spec.shortlist_len() as i32;
                launch_v25(
                    k,
                    V25_SHORTLIST_LMHEAD,
                    dims,
                    dl.stream,
                    dl.use_pdl,
                    &mut kernel_args![p_w, p_s, ts, p_x, p_short, short_len, k_a, b_a, tk, p_pv, p_pi],
                )?;
            }
        }
        // Stage 2 under the drafter's fixed `T = 1` control (as `emit_dflash2_topk_reduce`).
        let Some(reduce_fn) = k.gpu_topk_softmax_filter_reduce.as_ref() else {
            bail!("concurrent speculative draft needs `gpu_topk_softmax_filter_reduce`");
        };
        let lens = spec.d_lens.device_ptr();
        {
            let mut p_pvals = spec.lmhead_stage1_vals.device_ptr();
            let mut p_pids = spec.lmhead_stage1_ids.device_ptr();
            let (mut np, mut ptk) = (num_partials, LMHEAD_TOPK_MAX_K as i32);
            let mut p_sf32 = d.d_cand_f32.device_ptr();
            let mut p_ru32 = d.d_cand_u32.device_ptr();
            let mut substream = DFLASH2_RNG_SUBSTREAM;
            let mut p_oid = spec.d_cand_ids.device_ptr();
            let mut p_oprob = spec.d_cand_probs.device_ptr();
            let mut p_olen = lens;
            let mut p_osamp = 0u64;
            let mut b_a = tail_rows as i32;
            let mut args: [*mut c_void; 12] = kernel_args![
                p_pvals, p_pids, np, ptk, p_sf32, p_ru32, substream, p_oid, p_oprob, p_olen,
                p_osamp, b_a
            ];
            // SAFETY: Kernel arguments match `gpu_topk_softmax_filter_reduce` (12 args):
            // `[c * 7, 16, 32]` Stage-1 partials in, `[c * 7, 32]` ids / probs + `[c * 7]`
            // lens out (all within `B_max` rows).
            unsafe {
                launch_pdl_if_supported(
                    reduce_fn,
                    (tail_rows as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    dl.stream,
                    dl.use_pdl,
                    &mut args,
                )?;
            }
        }
        // One selector walk per slot (slot c's slices; codebooks shared).
        let mut p_cand = spec.d_cand_ids.device_ptr();
        let mut p_unary = spec.d_cand_probs.device_ptr();
        let mut p_proj = spec.proj_hidden.device_ptr();
        let mut p_pred = d.w(d.layout.pred_codebook);
        let mut p_succ = d.w(d.layout.succ_codebook);
        let mut p_sf32 = spec.d_sample_f32.device_ptr();
        let mut p_ru32 = spec.d_rng_u32.device_ptr();
        let mut p_draft = spec.d_draft_ids.device_ptr();
        let mut p_tids = spec.d_draft_topk_ids.device_ptr();
        let mut p_tprobs = spec.d_draft_probs.device_ptr();
        let mut p_tlens = lens + (spec.b_max * 4) as u64;
        let mut steps = draft_steps as i32;
        let mut top_k = DFLASH2_SELECTOR_TOP_K as i32;
        let mut cand_stride = LMHEAD_TOPK_MAX_K as i32;
        let mut rank = DFLASH2_SELECTOR_RANK as i32;
        launch_v25(
            k,
            V25_DFLASH2_SELECTOR,
            ((c as u32, 1, 1), (256, 1, 1)),
            dl.stream,
            dl.use_pdl,
            &mut kernel_args![
                p_cand, p_unary, p_proj, p_pred, p_succ, p_anchor, p_sf32, p_ru32, p_draft,
                p_tids, p_tprobs, p_tlens, steps, top_k, cand_stride, rank, c_a
            ],
        )
    }

    /// Graph stage `g` of a speculative round's verify (see [`SpecVerifyStage::graph_stage`]):
    /// `0` embed + Layer 0, `1` PLE + Layers 1..40 + final HC mix, `2` `lm_head` + stochastic
    /// verify, `3` rollback. Launch-only; every kernel argument is a function of `(c, k_rows,
    /// ple_active)` and `hc_state`, so a capture replays for any round of that shape. Returns
    /// the HC ping-pong state the stage leaves.
    pub(in crate::gpu_engine) fn launch_spec_graph_stage(
        &self,
        pool: &ConcurrentGpuPool,
        spec: &ConcurrentSpecPool,
        g: usize,
        (c, k_rows): (usize, usize),
        ple_active: bool,
        hc_state: HcPingPongState,
    ) -> Result<HcPingPongState> {
        match g {
            0 => self.launch_spec_verify_layer0(pool, spec, (c, k_rows), ple_active),
            1 => self.launch_spec_verify_rest(pool, spec, (c, k_rows), ple_active, hc_state),
            2 => self.launch_spec_lmhead_verify(spec, (c, k_rows)).map(|()| hc_state),
            3 => self.launch_spec_rollback(pool, spec, (c, k_rows), ple_active).map(|()| hc_state),
            _ => bail!("speculative verify has {CONCURRENT_SPEC_GRAPH_STAGES} graph stages, got {g}"),
        }
    }

    /// Stage 3a of a speculative round: embedding of the `B = c * k_rows` verify tokens
    /// (`spec.d_tokens`) into `hc_streams`, then Layer 0. Reads no Engram row, so the round's
    /// Engram upload overlaps it. Launch-only.
    pub(in crate::gpu_engine) fn launch_spec_verify_layer0(
        &self,
        pool: &ConcurrentGpuPool,
        spec: &ConcurrentSpecPool,
        (c, k_rows): (usize, usize),
        ple_active: bool,
    ) -> Result<HcPingPongState> {
        let stream = self.backend.raw_stream();
        let b = c * k_rows;
        let mut p_emb = self.embed_tokens.device_ptr();
        let mut p_tok = spec.d_tokens.device_ptr();
        let mut p_hc = self.scratch.hc_streams.device_ptr();
        let mut b_arg = b as i32;
        // SAFETY: Kernel arguments match `embed_tokens_to_hc4` (`[B]` tokens -> `[B, 4, 2048]`).
        unsafe {
            let mut args: [*mut c_void; 4] = kernel_args![p_emb, p_tok, p_hc, b_arg];
            self.kernels.embed_tokens_to_hc4.launch((b as u32, 8, 1), (256, 1, 1), 0, stream, &mut args)?;
        }
        if let Some(prof) = &self.verify_layer_prof {
            prof.start(stream)?;
        }
        let mut hc_state = HcPingPongState::primary();
        self.launch_spec_verify_layer(pool, spec, (c, k_rows), ple_active, (0, 0), &mut hc_state)?;
        Ok(hc_state)
    }

    /// Stage 3b of a speculative round: the Layer-1 PLE over this round's Engram rows (after
    /// Layer 0), Layers 1..40 and the final HC mix into `scratch.x_in [B, 2048]`.
    /// Launch-only.
    pub(in crate::gpu_engine) fn launch_spec_verify_rest(
        &self,
        pool: &ConcurrentGpuPool,
        spec: &ConcurrentSpecPool,
        (c, k_rows): (usize, usize),
        ple_active: bool,
        mut hc_state: HcPingPongState,
    ) -> Result<HcPingPongState> {
        let stream = self.backend.raw_stream();
        let b_i32 = (c * k_rows) as i32;
        if ple_active && let Some(ref ple) = self.ple_layer1 {
            debug_assert!(!hc_state.next_norm_down_done);
            let ctx = self.dense_ctx();
            let s = &self.scratch;
            launch_ple_projections(&ctx, ple, s, b_i32)?;
            let mut p_hc = s.hc_streams.device_ptr();
            let mut p_k = s.qkv_buf.device_ptr();
            let mut p_v = s.block_out.device_ptr();
            let mut p_nq = ple.norm_query.device_ptr();
            let mut p_nk = ple.norm_key.device_ptr();
            let mut p_nc = ple.norm_conv.device_ptr();
            let mut p_cw = ple.conv1d.device_ptr();
            let mut p_tbl = pool.ple_conv_ptrs.device_ptr();
            let mut p_hist = spec.ple_conv_hist.device_ptr();
            let mut eps = 1e-6f32;
            let (mut c_a, mut k_a) = (c as i32, k_rows as i32);
            launch_v25(
                &self.kernels,
                V25_PLE_VERIFY,
                ((4, c as u32, 1), (256, 1, 1)),
                stream,
                self.use_pdl,
                &mut kernel_args![p_hc, p_k, p_v, p_nq, p_nk, p_nc, p_cw, p_tbl, p_hist, eps, c_a, k_a],
            )?;
        }
        let verify_ctx = self.dense_ctx();
        if should_enter_v34_bf16_hc_after_layer0(
            self.use_sm120,
            b_i32,
            self.kernels.has_v34_bf16_hc_prefill(),
            false,
            self.layers.len() > 1,
            self.layers.len() > 1
                && hc_wide_v29_ok(&verify_ctx, &self.layers[1].attn_hc, b_i32),
        ) && !hc_state.next_norm_down_done
        {
            launch_enter_bf16_hc_prefill(
                &verify_ctx,
                &self.layers[1].attn_hc,
                &self.scratch,
                b_i32,
                &mut hc_state,
            )?;
        }
        let mut full_idx = usize::from(matches!(self.layers[0].attn, AttnGpu::Full(_)));
        for l in 1..self.layers.len() {
            let is_full = matches!(self.layers[l].attn, AttnGpu::Full(_));
            self.launch_spec_verify_layer(pool, spec, (c, k_rows), ple_active, (l, full_idx), &mut hc_state)?;
            full_idx += usize::from(is_full);
        }
        debug_assert!(!hc_state.bf16_prefill);
        launch_hc_mix(&self.dense_ctx(), &self.final_hc, &self.scratch, b_i32, &mut hc_state)?;
        Ok(hc_state)
    }

    /// One verify layer `l` (`full_idx` = full-attention layers before it) over `B = c *
    /// k_rows` rows: HC read, V25 multi-slot GDN verify (live SSM bank read-only, post-`K`
    /// state into the alt bank, conv / replay history logged) or V25 paged attention verify
    /// (all `K` rows' FP8 K/V scattered), the same MoE / dense path as prefill at `B` rows,
    /// DFlash2 taps captured at their layers into `spec.dflash2_verify_taps`. Launch-only.
    pub(in crate::gpu_engine) fn launch_spec_verify_layer(
        &self,
        pool: &ConcurrentGpuPool,
        spec: &ConcurrentSpecPool,
        (c, k_rows): (usize, usize),
        ple_active: bool,
        (l, full_idx): (usize, usize),
        hc_state: &mut HcPingPongState,
    ) -> Result<()> {
        use qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
        const LOG: usize = CONCURRENT_SPEC_REPLAY_ROWS;
        let b_i32 = (c * k_rows) as i32;
        // Layer 0 skips fused FP32 next_hc when PLE runs or when BF16 HC enters at Layer 1;
        // Layer 39 exits BF16 HC back to FP32 `hc_streams` before `final_hc`.
        let enter_bf16_hc = l == 0
            && should_enter_v34_bf16_hc_after_layer0(
                self.use_sm120,
                b_i32,
                self.kernels.has_v34_bf16_hc_prefill(),
                false,
                self.layers.len() > 1,
                self.layers.len() > 1
                    && hc_wide_v29_ok(&self.dense_ctx(), &self.layers[1].attn_hc, b_i32),
            );
        let next_hc = if l == 0 && should_skip_layer0_next_hc(ple_active, enter_bf16_hc) {
            None
        } else if l + 1 < self.layers.len() {
            Some(&self.layers[l + 1].attn_hc)
        } else if should_exit_bf16_hc_before_final(hc_state.bf16_prefill) {
            None
        } else {
            Some(&self.final_hc)
        };
        let multi = match &self.layers[l].attn {
            AttnGpu::Linear(_) => {
                let lin = self.linear_layer_indices[l]
                    .ok_or_else(|| anyhow!("layer {l} has no linear-state index"))?;
                MultiSlotLayer::GdnVerify(GdnVerifyLayer {
                    conv_ptr_table: pool.conv_ptr_tables.device_ptr()
                        + (lin * MAX_CONCURRENT_SLOTS * 8) as u64,
                    ssm_live_table: spec.d_ssm_live_ptrs.device_ptr()
                        + (lin * spec.spec_slots * 8) as u64,
                    ssm_alt_table: spec.d_ssm_alt_ptrs.device_ptr()
                        + (lin * spec.spec_slots * 8) as u64,
                    // `[30, C, K + 3, 8192]` packed for this round's `c` and `k`: the
                    // conv rollback indexes the same way.
                    conv_hist: spec.gdn_conv_hist.device_ptr()
                        + gdn_conv_hist_layer_offset_bytes(lin, c, k_rows) as u64,
                    replay_kv: spec.gdn_replay_kv.device_ptr()
                        + (lin * c * LOG * 48 * 128 * 2) as u64,
                    replay_gb: spec.gdn_replay_gb.device_ptr() + (lin * c * LOG * 64 * 4) as u64,
                    deferred: self.deferred_gdn_replay_active(spec).then(|| {
                        let layer_off = (lin * spec.spec_slots * 8) as u64;
                        GdnDeferredReplayPtrs {
                            prev_replay_kv_table: spec.d_prev_replay_kv_ptrs.device_ptr() + layer_off,
                            prev_replay_gb_table: spec.d_prev_replay_gb_ptrs.device_ptr() + layer_off,
                            prev_adv: spec.d_prev_adv.device_ptr(),
                            out_replay_kv_table: spec.d_out_replay_kv_ptrs.device_ptr() + layer_off,
                            out_replay_gb_table: spec.d_out_replay_gb_ptrs.device_ptr() + layer_off,
                        }
                    }),
                    head_done: spec.head_done.device_ptr(),
                    c: c as i32,
                    k: k_rows as i32,
                    max_log_steps: LOG as i32,
                })
            }
            AttnGpu::Full(_) => {
                let kv = &pool.kv_layers[full_idx];
                MultiSlotLayer::AttnVerify(AttnVerifyLayer {
                    k_pages: kv.k_pages.device_ptr(),
                    k_scales: kv.k_scales.device_ptr(),
                    v_pages: kv.v_pages.device_ptr(),
                    v_scales: kv.v_scales.device_ptr(),
                    page_tables: pool.page_tables.device_ptr(),
                    seq_lens: spec.d_base_pos.device_ptr(),
                    max_pages_per_seq: pool.max_pages_per_seq as i32,
                    c: c as i32,
                    k: k_rows as i32,
                    // The drafter's split-KV buffers are idle during the verify.
                    splits: spec.verify_attn_splits as u32,
                    partial_out: spec.dflash2_splitkv_out.device_ptr(),
                    partial_m: spec.dflash2_splitkv_m.device_ptr(),
                    partial_l: spec.dflash2_splitkv_l.device_ptr(),
                })
            }
        };
        let ctx = DenseCtx {
            multi_slot: Some(multi),
            dflash2_taps_bf16: spec.dflash2_verify_taps.device_ptr(),
            layer_prof: self.verify_layer_prof.as_ref(),
            ..self.dense_ctx()
        };
        dispatch_layer(&ctx, &self.layers[l], next_hc, &self.scratch, (b_i32, 0), None, hc_state)
    }

    /// Stage 4 of a speculative round: batched `lm_head` Top-32 of the `c * k` verify rows,
    /// then one lossless stochastic verify block per slot (`d_accepted_ids [c, k]`,
    /// `d_num_accepted [c]`). Launch-only.
    pub(in crate::gpu_engine) fn launch_spec_lmhead_verify(&self, spec: &ConcurrentSpecPool, (c, k_rows): (usize, usize)) -> Result<()> {
        self.launch_spec_lmhead_verify_masked(spec, (c, k_rows), None)
    }

    pub(in crate::gpu_engine) fn launch_spec_lmhead_verify_masked(
        &self,
        spec: &ConcurrentSpecPool,
        (c, k_rows): (usize, usize),
        vocab_mask: Option<(u64, usize)>,
    ) -> Result<()> {
        let stream = self.backend.raw_stream();
        let k = &self.kernels;
        let Some(num_partials) = self.launch_batched_lmhead_stage1_v25_masked(
            spec,
            self.scratch.x_in.device_ptr(),
            c * k_rows,
            vocab_mask,
        )?
        else {
            bail!("concurrent speculative verify needs `gpu_logits_topk32_stage1_v25_sm120`");
        };
        let mut p_pv = spec.lmhead_stage1_vals.device_ptr();
        let mut p_pi = spec.lmhead_stage1_ids.device_ptr();
        let (mut np, mut ptk) = (num_partials as i32, LMHEAD_TOPK_MAX_K as i32);
        let mut p_sf32 = spec.d_sample_f32.device_ptr() + (spec.spec_slots * 3 * 4) as u64;
        let mut p_ru32 = spec.d_rng_u32.device_ptr() + (spec.spec_slots * 4 * 4) as u64;
        let mut p_dtok = spec.d_draft_ids.device_ptr();
        // `K = 8`: the selector's `[c, 7, 32]` draft distributions. `K = 12 / 16`: the
        // `[c, k - 1, 32]` rows `stage_hybrid_draft_rows` built (DFlash2 rows + Dirac rows).
        let (mut p_dids, mut p_dprobs, mut p_dlens) = if k_rows == CONCURRENT_SPEC_K {
            (
                spec.d_draft_topk_ids.device_ptr(),
                spec.d_draft_probs.device_ptr(),
                spec.d_lens.device_ptr() + (spec.b_max * 4) as u64,
            )
        } else {
            (
                spec.d_cand_ids.device_ptr(),
                spec.d_cand_probs.device_ptr(),
                spec.d_lens.device_ptr(),
            )
        };
        let mut p_acc = spec.d_accepted_ids.device_ptr();
        let mut p_num = spec.d_num_accepted.device_ptr();
        let (mut c_a, mut k_a, mut kd) = (c as i32, k_rows as i32, (k_rows - 1) as i32);
        let (mut dstride, mut astride) = ((k_rows - 1) as i32, k_rows as i32);
        if self.wave3c.v29.verify {
            // V29: same math for K <= 16 and any partial count; each slot verifies only its
            // own `slot_draft_lens[c]` drafts, so padded rows can never emit a token.
            let mut p_slot_lens = spec.d_slot_draft_lens.device_ptr();
            return launch_v29(
                k,
                V29_STOCH_VERIFY,
                ((c as u32, 1, 1), (256, 1, 1)),
                stream,
                self.use_pdl,
                &mut kernel_args![
                    p_pv, p_pi, np, ptk, p_sf32, p_ru32, p_dtok, p_dids, p_dprobs, p_dlens,
                    p_slot_lens, p_acc, p_num, c_a, k_a, kd, dstride, astride
                ],
            );
        }
        launch_v25(
            k,
            V25_STOCH_VERIFY,
            ((c as u32, 1, 1), (256, 1, 1)),
            stream,
            self.use_pdl,
            &mut kernel_args![
                p_pv, p_pi, np, ptk, p_sf32, p_ru32, p_dtok, p_dids, p_dprobs, p_dlens, p_acc,
                p_num, c_a, k_a, kd, dstride, astride
            ],
        )
    }

    /// Stage 5.1 of a speculative round: rollback of every slot's GDN SSM (replay into the
    /// alt bank), GDN conv and PLE conv state to `num_accepted[c]`, read from the device: no
    /// host sync between verify and rollback. Launch-only.
    pub(in crate::gpu_engine) fn deferred_gdn_replay_active(&self, spec: &ConcurrentSpecPool) -> bool {
        self.kernels.has_v34_deferred_gdn_replay() && spec.deferred_replay_ready()
    }

    /// Flushes any slots in `slots` that carry a deferred GDN partial-acceptance replay log
    /// before they leave speculative decode (plain decode, mixed decode, or single-stream handoff).
    pub(in crate::gpu_engine) fn flush_deferred_gdn_replay_slots(
        &mut self,
        pool: &mut ConcurrentGpuPool,
        slots: &[usize],
    ) -> Result<()> {
        if self.kernels.gdn_flush_deferred_replay_v34_sm120.is_none() {
            return Ok(());
        }
        let (dirty, spec_slots) = match pool.spec.as_ref() {
            Some(spec) if spec.deferred_replay_ready() => {
                (spec.deferred_gdn.dirty_slots_in(slots), spec.spec_slots)
            }
            _ => return Ok(()),
        };
        if dirty.is_empty() {
            return Ok(());
        }
        let c = dirty.len();
        let mut live_tbl = vec![0u64; CONCURRENT_GDN_LAYERS * spec_slots];
        let mut alt_tbl = vec![0u64; CONCURRENT_GDN_LAYERS * spec_slots];
        let mut kv_tbl = vec![0u64; CONCURRENT_GDN_LAYERS * spec_slots];
        let mut gb_tbl = vec![0u64; CONCURRENT_GDN_LAYERS * spec_slots];
        let mut adv_counts = vec![0i32; c];
        let mut dirty_slot_ids = Vec::with_capacity(c);
        {
            let spec = pool.spec.as_ref().expect("checked Some above");
            for (row, &(slot, adv, bank)) in dirty.iter().enumerate() {
                adv_counts[row] = adv;
                dirty_slot_ids.push(slot);
                for lin in 0..CONCURRENT_GDN_LAYERS {
                    let (live, alt) = pool.slot_ssm_bank_ptrs(slot, lin);
                    live_tbl[lin * spec_slots + row] = live;
                    alt_tbl[lin * spec_slots + row] = alt;
                    kv_tbl[lin * spec_slots + row] = spec.replay_kv_slot_ptr(bank, lin, slot);
                    gb_tbl[lin * spec_slots + row] = spec.replay_gb_slot_ptr(bank, lin, slot);
                }
            }
        }
        let stream = self.backend.raw_stream();
        let u64_bytes = |v: &[u64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let (p_live_d, p_alt_d, p_kv_d, p_gb_d, p_adv_d) = {
            let spec = pool.spec.as_ref().expect("checked Some above");
            (
                spec.d_ssm_live_ptrs.device_ptr(),
                spec.d_ssm_alt_ptrs.device_ptr(),
                spec.d_prev_replay_kv_ptrs.device_ptr(),
                spec.d_prev_replay_gb_ptrs.device_ptr(),
                spec.d_prev_adv.device_ptr(),
            )
        };
        self.ctrl_packer.reset();
        self.push_mapped_ctrl_slice(p_live_d, &u64_bytes(&live_tbl), stream)?;
        self.push_mapped_ctrl_slice(p_alt_d, &u64_bytes(&alt_tbl), stream)?;
        self.push_mapped_ctrl_slice(p_kv_d, &u64_bytes(&kv_tbl), stream)?;
        self.push_mapped_ctrl_slice(p_gb_d, &u64_bytes(&gb_tbl), stream)?;
        self.push_mapped_ctrl_slice(p_adv_d, i32_slice_as_bytes(&adv_counts), stream)?;
        self.flush_mapped_ctrl_slices(stream)?;

        let Some(flush_fn) = self.kernels.gdn_flush_deferred_replay_v34_sm120.as_ref() else {
            return Ok(());
        };
        let mut p_live = p_live_d;
        let mut p_alt = p_alt_d;
        let mut p_kv = p_kv_d;
        let mut p_gb = p_gb_d;
        let mut p_adv = p_adv_d;
        let mut stride = spec_slots as i32;
        let mut log = CONCURRENT_SPEC_REPLAY_ROWS as i32;
        let mut layers = CONCURRENT_GDN_LAYERS as i32;
        let mut c_a = c as i32;
        // SAFETY: Arguments match `gdn_flush_deferred_replay_v34_sm120` (9 args).
        unsafe {
            let mut args = kernel_args![
                p_live, p_alt, p_kv, p_gb, p_adv, stride, log, layers, c_a
            ];
            launch_pdl_if_supported(
                flush_fn,
                (32, 8, (CONCURRENT_GDN_LAYERS * c) as u32),
                (128, 1, 1),
                0,
                stream,
                self.use_pdl,
                &mut args,
            )?;
        }
        if let Some(spec) = pool.spec.as_mut() {
            spec.deferred_gdn.mark_flushed(&dirty_slot_ids, &mut spec.ssm_bank);
        }
        // Live SSM bank changed for flushed slots: force `stage_concurrent_slot_tables` to refresh.
        pool.row_slots.clear();
        Ok(())
    }

    pub(in crate::gpu_engine) fn launch_spec_rollback(
        &self,
        pool: &ConcurrentGpuPool,
        spec: &ConcurrentSpecPool,
        (c, k_rows): (usize, usize),
        ple_active: bool,
    ) -> Result<()> {
        use qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
        let stream = self.backend.raw_stream();
        let k = &self.kernels;
        let mut p_num = spec.d_num_accepted.device_ptr();
        let (mut c_a, mut k_a) = (c as i32, k_rows as i32);
        let mut layers = CONCURRENT_GDN_LAYERS as i32;
        if !self.deferred_gdn_replay_active(spec) {
            let mut p_live = spec.d_ssm_live_ptrs.device_ptr();
            let mut p_alt = spec.d_ssm_alt_ptrs.device_ptr();
            let mut p_rkv = spec.gdn_replay_kv.device_ptr();
            let mut p_rgb = spec.gdn_replay_gb.device_ptr();
            let mut stride = spec.spec_slots as i32;
            let mut log = CONCURRENT_SPEC_REPLAY_ROWS as i32;
            launch_v25(
                k,
                V25_GDN_REPLAY,
                (
                    (
                        32,
                        super::concurrent_gdn_replay_col_tiles(),
                        (CONCURRENT_GDN_LAYERS * c) as u32,
                    ),
                    (128, 1, 1),
                ),
                stream,
                self.use_pdl,
                &mut kernel_args![p_live, p_alt, p_rkv, p_rgb, p_num, stride, log, layers, c_a, k_a],
            )?;
        }
        let mut p_hist = spec.gdn_conv_hist.device_ptr();
        let mut p_conv = pool.conv_ptr_tables.device_ptr();
        let mut conv_stride = MAX_CONCURRENT_SLOTS as i32;
        launch_v25(
            k,
            V25_GDN_CONV_ROLLBACK,
            ((32, c as u32, CONCURRENT_GDN_LAYERS as u32), (256, 1, 1)),
            stream,
            self.use_pdl,
            &mut kernel_args![p_hist, p_conv, p_num, conv_stride, layers, c_a, k_a],
        )?;
        if ple_active {
            let mut p_phist = spec.ple_conv_hist.device_ptr();
            let mut p_ple = pool.ple_conv_ptrs.device_ptr();
            let mut channels = 8192i32;
            launch_v25(
                k,
                V25_PLE_ROLLBACK,
                ((32, c as u32, 1), (256, 1, 1)),
                stream,
                self.use_pdl,
                &mut kernel_args![p_phist, p_ple, p_num, channels, c_a, k_a],
            )?;
        }
        Ok(())
    }

    /// The round's Engram rows on `stream`: row `c * k + j`'s n-gram window is the slot's last
    /// 3 history tokens (ending with the anchor) then drafts `0..j`, in the reused
    /// `engram_window_tokens` buffer. Returns the host milliseconds spent.
    pub(in crate::gpu_engine) fn upload_spec_engram_rows(
        &mut self,
        rows: &[DecodeRow<'_>],
        drafts: &[i32],
        k: usize,
        stream: *mut c_void,
    ) -> Result<f64> {
        let t_engram = Instant::now();
        let row_histories: Vec<&[i32]> = rows.iter().map(|r| r.history).collect();
        let mut windows = std::mem::take(&mut self.engram_window_tokens);
        let ranges = engram_verify_windows(&row_histories, drafts, k, &mut windows);
        let histories: Vec<&[i32]> = ranges.iter().map(|r| &windows[r.clone()]).collect();
        if let Some(ref rt) = self.ssd_engram {
            let (prefetch, _) = self.engram_lookup_io(histories.len());
            prefetch_engram_rows(rt, prefetch, &histories);
        }
        let uploaded = self.upload_engram_rows_on_stream(&histories, stream);
        self.engram_window_tokens = windows;
        uploaded?;
        Ok(t_engram.elapsed().as_secs_f64() * 1e3)
    }

    /// Batched DFlash2 context ingest: compacts the tap rows of `runs` (`(src_row, dst_row,
    /// rows)` of [`concurrent_spec_tap_runs`]) from the BF16 `[B_max, 10240]` taps (first half
    /// of `dflash2_verify_taps`) into its second half, then `fc` -> `hidden_norm` -> per
    /// layer `kv` + K norm / RoPE written into ring slot `rows[i].ring_slot` at
    /// `rows[i].ring_pos`. Launch-only (the row tables are pageable uploads).
    pub(in crate::gpu_engine) fn launch_spec_ingest(
        &self,
        spec: &ConcurrentSpecPool,
        rows: &[SpecIngestRow],
        runs: &[(usize, usize, usize)],
    ) -> Result<()> {
        let total = rows.len();
        if total == 0 {
            return Ok(());
        }
        if total > spec.b_max {
            bail!("DFlash2 ingest of {total} rows exceeds {} rows", spec.b_max);
        }
        let Some((dl, d)) = self.dflash2_engine_launch() else {
            bail!("concurrent DFlash2 ingest needs DFlash2 and its V15 kernels");
        };
        if d.fp8.is_none() && d.nvfp4.is_none() {
            bail!("concurrent DFlash2 ingest needs FP8 or NVFP4 DFlash2 linears");
        }
        let k = &self.kernels;
        let stream = dl.stream;
        let pos: Vec<i32> = rows.iter().map(|r| r.ring_pos).collect();
        let slots: Vec<i32> = rows.iter().map(|r| r.ring_slot).collect();
        self.mem_ops
            .memcpy_htod_async(spec.d_row_pos.device_ptr(), i32_slice_as_bytes(&pos), stream)?;
        self.mem_ops
            .memcpy_htod_async(spec.d_row_slots.device_ptr(), i32_slice_as_bytes(&slots), stream)?;
        let row_bytes = DFLASH2_TAP_ROW_ELEMS * 2;
        let taps = spec.dflash2_verify_taps.device_ptr();
        let compact = taps + (spec.b_max * row_bytes) as u64;
        for &(src, dst, n) in runs {
            self.mem_ops.memcpy_dtod_async(
                compact + (dst * row_bytes) as u64,
                taps + (src * row_bytes) as u64,
                n * row_bytes,
                stream,
            )?;
        }
        let (b_h, b_norm, b_kv) =
            (spec.blk_h.device_ptr(), spec.blk_norm.device_ptr(), spec.blk_qkv.device_ptr());
        if let Some(fp8) = d.fp8.as_ref() {
            launch_v25_gemm_fp8(&dl, k, fp8, fp8.layout.fc, (compact, b_h), total)?;
        } else {
            launch_v25_gemm_bf16(
                &dl,
                k,
                d.w(d.layout.fc),
                (compact, b_h),
                (DFLASH2_HIDDEN, DFLASH2_TAP_ROW_ELEMS),
                total,
            )?;
        }
        launch_dflash2_rmsnorm(&dl, b_h, 0, d.w(d.layout.hidden_norm), b_norm, 0, total)?;
        let rings = spec.dflash2_rings.device_ptr();
        for l in 0..DFLASH2_NUM_LAYERS {
            if let Some(nv) = d.nvfp4.as_ref().filter(|_| k.v34[V34_DFLASH2_GEMM_NVFP4_TC].is_some()) {
                let kv_mat = nv.layout.layers[l].kv();
                launch_v34_gemm_nvfp4_dflash2(&dl, k, nv, kv_mat, (b_norm, b_kv), total, kv_mat.n)?;
            } else if let Some(fp8) = d.fp8.as_ref() {
                launch_v25_gemm_fp8(&dl, k, fp8, fp8.layout.layers[l].kv(), (b_norm, b_kv), total)?;
            } else {
                bail!("DFlash2 concurrent ingest KV projection requires FP8 weights or NVFP4 weights with V34_DFLASH2_GEMM_NVFP4_TC loaded");
            }
            launch_v25_qk_norm_rope(
                &dl,
                k,
                d,
                (l, rings),
                (b_kv, spec.d_row_slots.device_ptr(), spec.d_row_pos.device_ptr()),
                total,
                true,
            )?;
        }
        Ok(())
    }

    /// `[c, k - 1, 32]` draft distributions of a hybrid round for the stochastic verify,
    /// stream-ordered after the draft. `K = 8` uses the selector's own `[c, 7]` rows in
    /// place; wider rounds use the candidate buffers (draft-stage scratch, dead once the
    /// selector ran), into which the selector's 7 rows per slot are re-strided to `[c, k - 1]`
    /// (one 2D DtoD copy per buffer, only when DFlash2 ran). Then every slot's rows
    /// `dirac_from[c]..k - 1` get Dirac rows (one 2D host upload per buffer and run of slots
    /// sharing `dirac_from`, see [`dirac_row_runs`]).
    pub(in crate::gpu_engine) fn stage_hybrid_draft_rows(
        &self,
        spec: &ConcurrentSpecPool,
        (c, k, draft_d): (usize, usize, usize),
        merged: &[i32],
        (dirac_from, dflash2_ran): (&[usize], bool),
    ) -> Result<()> {
        let kd = k - 1;
        let stream = self.backend.raw_stream();
        let row = LMHEAD_TOPK_MAX_K * 4;
        let selector = [
            spec.d_draft_topk_ids.device_ptr(),
            spec.d_draft_probs.device_ptr(),
            spec.d_lens.device_ptr() + (spec.b_max * 4) as u64,
        ];
        let targets = if k == CONCURRENT_SPEC_K {
            [(selector[0], row), (selector[1], row), (selector[2], 4)]
        } else {
            [
                (spec.d_cand_ids.device_ptr(), row),
                (spec.d_cand_probs.device_ptr(), row),
                (spec.d_lens.device_ptr(), 4),
            ]
        };
        if k != CONCURRENT_SPEC_K && dflash2_ran {
            if kd == draft_d {
                for ((dst, w), src) in targets.into_iter().zip(selector) {
                    self.mem_ops.memcpy_dtod_async(dst, src, c * kd * w, stream)?;
                }
            } else {
                let copy_d = kd.min(draft_d);
                for ((dst, w), src) in targets.into_iter().zip(selector) {
                    self.mem_ops.memcpy_dtod_2d_async(
                        &CuMemcpy2D::device(dst, kd * w, src, draft_d * w, copy_d * w, c),
                        stream,
                    )?;
                }
            }
        }
        for (c0, n, from) in dirac_row_runs(dirac_from) {
            if from >= kd {
                continue;
            }
            let rows = kd - from;
            let tokens: Vec<i32> = (c0..c0 + n)
                .flat_map(|ci| merged[ci * kd + from..(ci + 1) * kd].iter().copied())
                .collect();
            let (ids, probs, lens) = dirac_draft_rows(&tokens);
            let payloads = [i32_slice_as_bytes(&ids), f32_slice_as_bytes(&probs), i32_slice_as_bytes(&lens)];
            for ((dst, w), bytes) in targets.into_iter().zip(payloads) {
                self.mem_ops.memcpy_htod_2d_async(
                    dst + ((c0 * kd + from) * w) as u64,
                    kd * w,
                    bytes,
                    (rows * w, n),
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// One concurrent speculative round over `rows` (`C = 2..=spec_slots`, admitted by
    /// [`Self::can_run_concurrent_spec_rows`]), drafted by the 3-stage lossless hybrid
    /// planner:
    /// - Stage A: each slot's chained grammar literal + suffix continuation; when every slot
    ///   has [`HYBRID_STAGE_A_MIN_TOKENS`] such tokens the DFlash2 draft and its readback are
    ///   skipped and every row is a Dirac row;
    /// - Stage B: otherwise the batched DFlash2 draft (7 drafts per slot, one 896-byte
    ///   readback);
    /// - Stage C: per slot, a Stage A burst overrides DFlash2, a short grammar prefix owns
    ///   its rows on Dirac rows, or grammar + suffix on the virtual tail behind DFlash2's drafts
    ///   extends them, up to `K - 1 = 15` (see [`hybrid_slot_drafts`]).
    ///
    /// Then ONE 40-layer verify forward over `B = C * k` rows (`k = 8 / 12 / 16`, see
    /// [`select_hybrid_spec_k`]), batched `lm_head` + lossless stochastic verify (each slot
    /// stops at its own draft count via `slot_draft_lens`), zero-sync rollback to each slot's
    /// `num_accepted`, SSM bank flip, one accept readback, then the batched DFlash2 context
    /// ingest of the accepted rows. Returns `1..=k` tokens per row, in row order.
    pub(in crate::gpu_engine) fn decode_concurrent_spec_step(
        &mut self,
        pool: &mut ConcurrentGpuPool,
        rows: &[DecodeRow<'_>],
        slot_drafts: &mut [Option<SlotDraftState>],
        slot_grammars: &[Option<crate::json_grammar::JsonGrammarState>],
        samplers: &mut [Option<TokenSampler>],
    ) -> Result<Vec<Vec<i32>>> {
        // DFlash2 drafts `draft_blk - 1` tokens per slot (block rows at stride `draft_blk`,
        // compact `4` when `initial_target_k <= 4` without grammar or `8` otherwise); verify
        // runs `k` rows per slot (`2..=16`), with per-slot draft counts via `slot_draft_lens`.
        const K: usize = CONCURRENT_SPEC_K;
        let c = rows.len();
        let stream = self.backend.raw_stream();
        // `QWEN4_PROFILE_VERIFY_LAYERS`: arm the per-layer profile on its warmed round.
        let round = self.spec_rounds_run;
        self.spec_rounds_run += 1;
        if self.verify_layer_prof_pending.as_ref().is_some_and(|(_, arm)| arm.fires(round, c)) {
            self.verify_layer_prof = self.verify_layer_prof_pending.take().map(|(prof, _)| prof);
        }
        let shared_first_page = if c >= 4 {
            rows.first().and_then(|r| r.page_table.first().copied()).filter(|&p0| {
                rows.iter().skip(1).all(|r| r.page_table.first() == Some(&p0))
            })
        } else {
            None
        };
        if stream == self.backend.primary_raw_stream() {
            self.update_concurrent_l2_pin(pool, c, shared_first_page);
        }
        let t_round_total = Instant::now();
        let t_draft = Instant::now();
        // Widest K every slot has KV pages, context room, and verify scratch for.
        let k_fit = [CONCURRENT_SPEC_MAX_K, CONCURRENT_SPEC_MID_K, K, 6, 4, 2]
            .into_iter()
            .find(|&k| self.can_run_concurrent_spec_memory_bounds_rows(pool, rows, k))
            .unwrap_or(2);
        let max_rows = match pool.spec.as_ref() {
            Some(spec) => self.scratch.max_b.min(spec.b_max),
            None => bail!("concurrent speculative step without a speculative pool"),
        };
        let cap = widest_concurrent_spec_k_for_cap(c, max_rows, max_rows)
            .min(k_fit)
            .saturating_sub(1);
        // Per-slot speculation mode: penalized slots (`!can_use_gpu_stochastic_sampling`) and
        // uninitialized-ring slots ride inside this SAME 40-layer pass at
        // `slot_draft_lens[ci] = 0` (`k_i = 1`), with penalized slots resampled on host from
        // `scratch.x_in[ci * k]` so they never poison healthy slots in the batch.
        // Cooldown (`LowAcceptance`) slots already pay for all `K` rows once `spec_mode` is
        // elected, so they continue drafting (`SpecDraft`) for free accepted tokens and early
        // EMA recovery.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum PerSlotMode {
            SpecDraft,
            HostPenaltyAnchor,
            MissingRingAnchor,
        }
        let allow_partial = self.kernels.dflash2_attn_partial_v31.is_some();
        let row_modes: Vec<PerSlotMode> = rows
            .iter()
            .map(|r| {
                if !can_use_gpu_stochastic_sampling(r.sampling, true) {
                    return PerSlotMode::HostPenaltyAnchor;
                }
                let pos = r.kv_len.saturating_sub(1);
                let ring_ok = pool
                    .spec
                    .as_ref()
                    .and_then(|sp| sp.dflash2_coverage.get(r.slot))
                    .is_some_and(|cov| {
                        if allow_partial {
                            cov.is_partial_valid(pos)
                        } else {
                            cov.is_valid(DFLASH2_SLIDING_WINDOW, pos)
                        }
                    });
                if !ring_ok {
                    return PerSlotMode::MissingRingAnchor;
                }
                PerSlotMode::SpecDraft
            })
            .collect();
        // Stage A: every slot's deterministic burst (hard grammar forced span, then legacy
        // lookahead literal, then suffix tokens).
        let now_pat = Instant::now();
        let tok = Arc::clone(&self.tokenizer);
        let any_session_pat = rows.iter().any(|r| {
            slot_drafts
                .get(r.slot)
                .and_then(Option::as_ref)
                .is_some_and(|st| st.session_pattern_binding().is_some())
        });
        let session_patterns_guard = any_session_pat.then(|| {
            self.session_patterns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        let session_patterns_ref = session_patterns_guard.as_deref();
        let bursts: Vec<HybridBurst> = rows
            .iter()
            .map(|r| match slot_drafts.get_mut(r.slot).and_then(Option::as_mut) {
                Some(st) => {
                    st.sync(r.history);
                    let forced_from_grammar = slot_grammars
                        .get(r.slot)
                        .and_then(Option::as_ref)
                        .and_then(|g| g.deterministic_forced_text())
                        .and_then(|lit| {
                            let ids = tok.tokenize_segment(&lit, false);
                            (!ids.is_empty() && tok.decode(&ids) == lit).then_some(ids)
                        });
                    let literal = forced_from_grammar.unwrap_or_else(|| {
                        st.literal_after(&st.committed_text)
                            .map(|lit| tok.tokenize_segment(&lit, false))
                            .unwrap_or_default()
                    });
                    let mut burst = hybrid_stage_a_burst(literal, st.matcher(), r.token, cap);
                    if burst.tokens.len() < cap {
                        let grammar_ctx = burst.grammar > 0;
                        super::extend_drafts_with_v10_patterns(
                            &mut burst.tokens,
                            r.history,
                            r.token,
                            st,
                            session_patterns_ref,
                            (cap, grammar_ctx),
                            now_pat,
                        );
                    }
                    burst
                }
                None => HybridBurst::default(),
            })
            .collect();
        drop(session_patterns_guard);
        let burst_lens: Vec<usize> = bursts.iter().map(|b| b.tokens.len()).collect();
        let slot_emas: Vec<f32> = pool
            .spec
            .as_ref()
            .map(|sp| {
                rows.iter()
                    .map(|r| {
                        sp.slot_spec_trackers
                            .get(r.slot)
                            .map_or(2.5, effective_slot_ema_for_adaptive_k)
                    })
                    .collect()
            })
            .unwrap_or_default();
        let initial_target_k = super::select_adaptive_spec_k_v10(
            &burst_lens,
            &burst_lens,
            &slot_emas,
            (max_rows, c, k_fit),
            self.wave3c.concurrent_spec_max_k,
            self.hardware_profile.unified_memory,
        );
        let any_slot_grammar = rows.iter().any(|r| {
            slot_grammars
                .get(r.slot)
                .and_then(Option::as_ref)
                .is_some()
        });
        let draft_blk = super::select_dflash2_draft_block_size(initial_target_k, any_slot_grammar);
        let draft_d = draft_blk - 1;
        let skip_draft = super::hybrid_all_covered_for_k(&burst_lens, initial_target_k);
        self.stage_concurrent_slot_tables(pool, rows)?;
        let ple_active = self.ssd_engram.is_some() && self.ple_layer1.is_some();
        let slots: Vec<usize> = rows.iter().map(|r| r.slot).collect();
        let base_pos: Vec<i32> = rows.iter().map(|r| r.kv_len as i32 - 1).collect();
        let anchors: Vec<i32> = rows.iter().map(|r| r.token).collect();
        let spec_slots = pool
            .spec
            .as_ref()
            .map(|sp| sp.spec_slots)
            .ok_or_else(|| anyhow!("concurrent speculative step without a speculative pool"))?;
        // Live / alt SSM tables `[30, spec_slots]` (row c of layer lin at lin * spec_slots + c).
        let mut live_tbl = vec![0u64; CONCURRENT_GDN_LAYERS * spec_slots];
        let mut alt_tbl = vec![0u64; CONCURRENT_GDN_LAYERS * spec_slots];
        for lin in 0..CONCURRENT_GDN_LAYERS {
            for (row, &slot) in slots.iter().enumerate() {
                let (live, alt) = pool.slot_ssm_bank_ptrs(slot, lin);
                live_tbl[lin * spec_slots + row] = live;
                alt_tbl[lin * spec_slots + row] = alt;
            }
        }
        let ple_ptrs: Vec<u64> = slots.iter().map(|&slot| pool.slot_ple_ptr(slot)).collect();
        let u64_bytes = |v: &[u64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let ple_conv_dev = pool.ple_conv_ptrs.device_ptr();
        let Some(spec) = pool.spec.as_mut() else {
            bail!("concurrent speculative step without a speculative pool");
        };
        // Per-slot sampling controls: the draft selector draws at Philox step `s`, the
        // verify at `s + 1`, and the slot's counter advances by 2 every round.
        let mut sample_f32 = vec![0f32; 2 * spec_slots * 3];
        let mut rng_u32 = vec![0u32; 2 * spec_slots * 4];
        let safe_greedy = SamplingParams { temperature: 0.0, ..SamplingParams::default() };
        for (row, r) in rows.iter().enumerate() {
            let effective_sampling = if row_modes[row] == PerSlotMode::HostPenaltyAnchor {
                &safe_greedy
            } else {
                r.sampling
            };
            let (seed, step) = spec.rng[r.slot].get_or_insert_with(|| {
                let seed = if r.sampling.seed != 0 {
                    r.sampling.seed
                } else {
                    fresh_entropy_seed()
                };
                (seed, 0)
            });
            for (half, philox) in [*step, step.wrapping_add(1)].into_iter().enumerate() {
                let (f, u) = pack_gpu_sample_ctrl(effective_sampling, *seed, philox);
                let fo = (half * spec_slots + row) * 3;
                let uo = (half * spec_slots + row) * 4;
                sample_f32[fo..fo + 3].copy_from_slice(&f);
                rng_u32[uo..uo + 4].copy_from_slice(&u);
            }
            *step = step.wrapping_add(2);
        }
        let row_pos: Vec<i32> = base_pos
            .iter()
            .flat_map(|&p| (0..draft_blk as i32).map(move |k| p + k))
            .collect();
        let row_slots: Vec<i32> =
            slots.iter().flat_map(|&s| std::iter::repeat_n(s as i32, draft_blk)).collect();
        let slot_ids: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
        let ctx_from: Vec<i32> = slots
            .iter()
            .zip(&base_pos)
            .enumerate()
            .map(|(ci, (&s, &p))| {
                if row_modes[ci] == PerSlotMode::MissingRingAnchor {
                    // Clamp context start to `base_pos` so V31 partial-ring attention never
                    // reads uninitialized ring positions while this slot rides at k_i = 1.
                    p.max(0)
                } else {
                    spec.dflash2_coverage
                        .get(s)
                        .map_or(p.max(0), |cov| {
                            cov.ctx_from(DFLASH2_SLIDING_WINDOW, p.max(0) as usize) as i32
                        })
                }
            })
            .collect();
        let u32_bytes: Vec<u8> = rng_u32.iter().flat_map(|x| x.to_le_bytes()).collect();
        let deferred_gdn_active = self.deferred_gdn_replay_active(spec);
        let (prev_adv_vec, prev_bank_vec, round_out_banks) = if deferred_gdn_active {
            spec.deferred_gdn.prepare_round(&slots)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        let mut prev_kv_tbl = Vec::new();
        let mut prev_gb_tbl = Vec::new();
        let mut out_kv_tbl = Vec::new();
        let mut out_gb_tbl = Vec::new();
        if deferred_gdn_active {
            prev_kv_tbl.resize(CONCURRENT_GDN_LAYERS * spec_slots, 0u64);
            prev_gb_tbl.resize(CONCURRENT_GDN_LAYERS * spec_slots, 0u64);
            out_kv_tbl.resize(CONCURRENT_GDN_LAYERS * spec_slots, 0u64);
            out_gb_tbl.resize(CONCURRENT_GDN_LAYERS * spec_slots, 0u64);
            for lin in 0..CONCURRENT_GDN_LAYERS {
                for (row, &slot) in slots.iter().enumerate() {
                    prev_kv_tbl[lin * spec_slots + row] =
                        spec.replay_kv_slot_ptr(prev_bank_vec[row], lin, slot);
                    prev_gb_tbl[lin * spec_slots + row] =
                        spec.replay_gb_slot_ptr(prev_bank_vec[row], lin, slot);
                    out_kv_tbl[lin * spec_slots + row] =
                        spec.replay_kv_slot_ptr(round_out_banks[row], lin, slot);
                    out_gb_tbl[lin * spec_slots + row] =
                        spec.replay_gb_slot_ptr(round_out_banks[row], lin, slot);
                }
            }
        }
        let live_bytes = u64_bytes(&live_tbl);
        let alt_bytes = u64_bytes(&alt_tbl);
        let ple_bytes = u64_bytes(&ple_ptrs);
        self.ctrl_packer.reset();
        if ple_active {
            self.push_mapped_ctrl_slice(ple_conv_dev, &ple_bytes, stream)?;
        }
        let meta_slices = [
            (&spec.d_slot_ids, i32_slice_as_bytes(&slot_ids)),
            (&spec.d_base_pos, i32_slice_as_bytes(&base_pos)),
            (&spec.d_ctx_from, i32_slice_as_bytes(&ctx_from)),
            (&spec.d_anchors, i32_slice_as_bytes(&anchors)),
            (&spec.d_row_pos, i32_slice_as_bytes(&row_pos)),
            (&spec.d_row_slots, i32_slice_as_bytes(&row_slots)),
            (&spec.d_sample_f32, f32_slice_as_bytes(&sample_f32)),
            (&spec.d_rng_u32, u32_bytes.as_slice()),
            (&spec.d_ssm_live_ptrs, live_bytes.as_slice()),
            (&spec.d_ssm_alt_ptrs, alt_bytes.as_slice()),
        ];
        for (slot_buf, bytes) in meta_slices {
            self.push_mapped_ctrl_slice(slot_buf.device_ptr(), bytes, stream)?;
        }
        if deferred_gdn_active {
            let pkv_b = u64_bytes(&prev_kv_tbl);
            let pgb_b = u64_bytes(&prev_gb_tbl);
            let okv_b = u64_bytes(&out_kv_tbl);
            let ogb_b = u64_bytes(&out_gb_tbl);
            self.push_mapped_ctrl_slice(spec.d_prev_replay_kv_ptrs.device_ptr(), &pkv_b, stream)?;
            self.push_mapped_ctrl_slice(spec.d_prev_replay_gb_ptrs.device_ptr(), &pgb_b, stream)?;
            self.push_mapped_ctrl_slice(spec.d_out_replay_kv_ptrs.device_ptr(), &okv_b, stream)?;
            self.push_mapped_ctrl_slice(spec.d_out_replay_gb_ptrs.device_ptr(), &ogb_b, stream)?;
            self.push_mapped_ctrl_slice(
                spec.d_prev_adv.device_ptr(),
                i32_slice_as_bytes(&prev_adv_vec),
                stream,
            )?;
        }
        // The round's single shortlist upload: last round's accepted tokens plus these
        // anchors, in one rebuild, packed into the same mapped batch.
        spec.shortlist_appendix.add_tokens_for_slots(
            slots.iter().zip(&anchors).map(|(&slot, anchor)| (slot, std::slice::from_ref(anchor))),
        );
        let short_len = [spec.shortlist_len() as i32];
        self.push_mapped_ctrl_slice(
            spec.d_short_len.device_ptr(),
            i32_slice_as_bytes(&short_len),
            stream,
        )?;
        if spec.shortlist_appendix.take_dirty() {
            let payload = spec.shortlist_appendix.device_payload();
            self.push_mapped_ctrl_slice(
                spec.shortlist_ids.device_ptr()
                    + (spec.shortlist_appendix.base_len() * 4) as u64,
                i32_slice_as_bytes(&payload),
                stream,
            )?;
        }
        self.flush_mapped_ctrl_slices(stream)?;

        // Stage B: batched DFlash2 draft (Graph A replay once this `c` ran eagerly and
        // captured), then the 896-byte draft readback; skipped when Stage A covered every
        // slot.
        let dflash2_drafts: Option<Vec<i32>> = if skip_draft {
            None
        } else {
            let _nvtx_draft = crate::nvtx::range(c"draft");
            self.launch_spec_draft_graphed(spec, c, draft_blk)?;
            let draft_bytes = c * draft_d * 4;
            self.mem_ops.memcpy_dtoh_async(
                &mut spec.pinned_readback.as_mut_slice()[..draft_bytes],
                spec.d_draft_ids.device_ptr(),
                stream,
            )?;
            self.backend.synchronize()?;
            Some(
                spec.pinned_readback.as_slice()[..draft_bytes]
                    .chunks_exact(4)
                    .map(|w| i32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                    .collect(),
            )
        };
        // Stage C: per-slot override / splice / post-DFlash2 extension.
        let session_patterns_guard2 = any_session_pat.then(|| {
            self.session_patterns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        let session_patterns_ref2 = session_patterns_guard2.as_deref();
        let slot_tracker_stats: Vec<(f32, u32)> = rows
            .iter()
            .map(|r| {
                spec.slot_spec_trackers
                    .get(r.slot)
                    .map_or((4.0, 0), |tr| (tr.ema_emit, tr.rounds))
            })
            .collect();
        let plans: Vec<HybridSlotDraft> = rows
            .iter()
            .enumerate()
            .map(|(ci, r)| {
                match row_modes[ci] {
                    PerSlotMode::HostPenaltyAnchor | PerSlotMode::MissingRingAnchor => {
                        return HybridSlotDraft::default();
                    }
                    PerSlotMode::SpecDraft => {}
                }
                let (ema_emit, rounds) = slot_tracker_stats[ci];
                let slot_cap = allocate_per_slot_draft_cap(
                    ema_emit,
                    rounds,
                    bursts[ci].tokens.len(),
                    cap,
                );
                let dflash2 = dflash2_drafts.as_ref().map(|d| &d[ci * draft_d..(ci + 1) * draft_d]);
                let st = slot_drafts.get(r.slot).and_then(Option::as_ref);
                let mut plan = hybrid_slot_drafts(dflash2, &bursts[ci], slot_cap, |base| match st {
                    Some(st) => {
                        let text = format!("{}{}", st.committed_text, tok.decode(base));
                        let literal = st
                            .literal_after(&text)
                            .map(|lit| tok.tokenize_segment(&lit, false))
                            .unwrap_or_default();
                        let mut ext = base.to_vec();
                        let (grammar, _) =
                            chain_grammar_and_suffix(&mut ext, &literal, st.matcher(), r.token, slot_cap, false);
                        if ext.len() < slot_cap {
                            super::extend_drafts_with_v10_patterns(
                                &mut ext,
                                r.history,
                                r.token,
                                st,
                                session_patterns_ref2,
                                (slot_cap, grammar > 0),
                                now_pat,
                            );
                        }
                        (ext.split_off(base.len()), grammar)
                    }
                    None => (Vec::new(), 0),
                });
                if let Some(gram) = slot_grammars.get(r.slot).and_then(Option::as_ref) {
                    super::prune_and_extend_slot_plan_with_grammar(
                        &mut plan,
                        gram,
                        &self.grammar_vocab,
                        &[ENDOFTEXT_ID, IM_END_ID],
                        slot_cap,
                        |lit| {
                            let ids = tok.tokenize_segment(lit, false);
                            if !ids.is_empty() && tok.decode(&ids) == lit {
                                ids
                            } else {
                                Vec::new()
                            }
                        },
                    );
                }
                plan
            })
            .collect();
        drop(session_patterns_guard2);
        let lens: Vec<usize> = plans.iter().map(|p| p.drafts.len()).collect();
        let any_active_grammar_pre = rows.iter().any(|r| {
            slot_grammars
                .get(r.slot)
                .and_then(Option::as_ref)
                .is_some_and(|g| !g.is_in_thinking())
        });
        let max_burst_len = burst_lens.iter().copied().max().unwrap_or(0);
        let grammar_k_fit = k_fit.min(super::resolve_concurrent_grammar_k_cap(
            any_active_grammar_pre,
            max_burst_len,
        ));
        let k = super::select_adaptive_spec_k_v10(
            &burst_lens,
            &lens,
            &slot_emas,
            (max_rows, c, grammar_k_fit),
            self.wave3c.concurrent_spec_max_k,
            self.hardware_profile.unified_memory,
        );
        let (drafts, slot_lens, dirac_from) = pack_hybrid_round(&plans, k);
        // Text decode: t = h = w. Pack drafts, lens, RoPE positions, and tokens into one
        // zero-copy mapped batch instead of 6 separate pageable `cuMemcpyHtoDAsync_v2` calls.
        let rope = concurrent_spec_verify_positions(rows.iter().map(|r| r.rope_pos), k);
        let tokens = concurrent_spec_verify_tokens(&anchors, &drafts, k);
        let pos_t_ptr = self.scratch.pos_t.device_ptr();
        let pos_h_ptr = self.scratch.pos_h.device_ptr();
        let pos_w_ptr = self.scratch.pos_w.device_ptr();
        self.ctrl_packer.reset();
        if dflash2_drafts.as_deref() != Some(drafts.as_slice()) {
            self.push_mapped_ctrl_slice(
                spec.d_draft_ids.device_ptr(),
                i32_slice_as_bytes(&drafts),
                stream,
            )?;
        }
        self.push_mapped_ctrl_slice(
            spec.d_slot_draft_lens.device_ptr(),
            i32_slice_as_bytes(&slot_lens),
            stream,
        )?;
        let rope_bytes = i32_slice_as_bytes(&rope);
        for dst in [pos_t_ptr, pos_h_ptr, pos_w_ptr] {
            self.push_mapped_ctrl_slice(dst, rope_bytes, stream)?;
        }
        self.push_mapped_ctrl_slice(
            spec.d_tokens.device_ptr(),
            i32_slice_as_bytes(&tokens),
            stream,
        )?;
        self.flush_mapped_ctrl_slices(stream)?;
        self.stage_hybrid_draft_rows(
            spec,
            (c, k, draft_d),
            &drafts,
            (&dirac_from, dflash2_drafts.is_some()),
        )?;
        self.concurrent_spec_stats.record_hybrid(
            skip_draft,
            plans.iter().map(|p| p.grammar).sum(),
            plans.iter().map(|p| p.suffix).sum(),
        );
        let draft_ms = t_draft.elapsed().as_secs_f64() * 1e3;

        // Stages 3-5.1: embed + Layer 0, the Engram upload overlapping Layer 0, PLE + Layers
        // 1..40, `lm_head` + verify, rollback, as captured graphs once this round shape ran
        // eagerly (see `concurrent_spec_verify_plan`, `SpecGraphCache`).
        let w4a4_moe = should_use_w4a4_prefill_moe(
            (c * k) as i32,
            self.wave3c.w4a4_prefill_min_b,
            self.use_sm120,
        );
        // Split-KV partitions for the longest slot's `kv_len + k` causal scan, when the merge
        // kernel is loaded and the partials fit the drafter's split-KV buffers.
        let max_kv_len = rows.iter().map(|r| r.kv_len).max().unwrap_or(0) + k;
        let want_splits = super::choose_paged_verify_splits_for_sm(
            max_kv_len,
            self.sm_grid.sm_count,
            self.wave3c.paged_verify_splits_env.as_deref(),
        );
        let has_active_grammar = super::spec_rows_need_grammar_masks(
            &slots,
            &drafts,
            k,
            slot_grammars,
            &self.grammar_vocab.eos_ids,
        );
        let (action, graph_key) = {
            let Some(spec) = pool.spec.as_mut() else {
                bail!("concurrent speculative step without a speculative pool");
            };
            spec.verify_attn_splits = if want_splits > 1
                && self.kernels.full_attn_splitkv_reduce_fp16_d256.is_some()
                && verify_split_partials_fit(
                    spec.b_max,
                    spec.dflash2_splitkv_out.bytes(),
                    spec.dflash2_splitkv_m.bytes(),
                    want_splits,
                ) {
                want_splits
            } else {
                1
            };
            self.wave3c.paged_verify_splits = spec.verify_attn_splits;
            let graph_key = concurrent_spec_graph_key(c, k, ple_active, w4a4_moe, spec.verify_attn_splits);
            let action = spec.spec_graphs.action(
                graph_key,
                self.concurrent_spec_graphs_env,
                self.use_cuda_graphs,
                self.verify_layer_prof.is_some(),
            );
            (action, graph_key)
        };
        let side_stream = self.spec_engram_overlap.as_ref().map(|(s, _)| s.raw());
        let mut captured: [Option<CapturedGraph>; CONCURRENT_SPEC_GRAPH_STAGES] =
            std::array::from_fn(|_| None);
        let mut completed_stage2: Option<CapturedGraph> = None;
        let mut completed_stage2_masked: Option<(CapturedGraph, u64)> = None;
        let mut stage2_capture_failed = false;
        let mut capture_ok = action != SpecGraphAction::Eager;
        let mut verify_grammar_mask: Option<(u64, usize)> = None;
        // Launch parallel CPU grammar bitmask computation on idle cores RIGHT NOW — before
        // VerifyLayer0 + VerifyRest (~20-40 ms GPU work) — so 100% of mask construction is
        // hidden behind the 40-layer GPU forward pass!
        let mut grammar_mask_job: Option<crate::json_grammar::PendingGrammarMasks> =
            has_active_grammar.then(|| {
                let vocab = Arc::clone(&self.grammar_vocab);
                let row_grammars: Vec<Option<crate::json_grammar::JsonGrammarState>> = rows
                    .iter()
                    .map(|r| slot_grammars.get(r.slot).and_then(Option::as_ref).cloned())
                    .collect();
                let drafts_owned = drafts.clone();
                crate::json_grammar::submit_verify_grammar_masks_async(
                    vocab,
                    row_grammars,
                    drafts_owned,
                    k,
                    [ENDOFTEXT_ID, IM_END_ID],
                )
            });
        let mut hc_state = HcPingPongState::primary();
        let mut hc_after_l0 = hc_state;
        let mut engram_host_ms = 0.0;
        let mut ran_masked_eager = false;
        for stage in concurrent_spec_verify_plan(ple_active, side_stream.is_some()) {
            match stage {
                SpecVerifyStage::RecordBeforeVerify => {
                    self.spec_stage_events.record(SPEC_EV_BEFORE_VERIFY, stream)?;
                }
                SpecVerifyStage::EngramUploadMain => {
                    engram_host_ms = self.upload_spec_engram_rows(rows, &drafts, k, stream)?;
                }
                SpecVerifyStage::EngramUploadSide => {
                    let Some(side) = side_stream else {
                        bail!("Engram overlap stage without an Engram stream");
                    };
                    engram_host_ms = self.upload_spec_engram_rows(rows, &drafts, k, side)?;
                    let Some((_, ev)) = self.spec_engram_overlap.as_ref() else {
                        bail!("Engram overlap stage without an Engram event");
                    };
                    // SAFETY: `side` is the live Engram stream in this context.
                    unsafe { ev.record_on_raw(side)? };
                }
                SpecVerifyStage::WaitEngram => {
                    let Some((_, ev)) = self.spec_engram_overlap.as_ref() else {
                        bail!("Engram wait stage without an Engram event");
                    };
                    // SAFETY: `stream` is the engine's live main stream in this context.
                    unsafe { ev.wait_on_raw_stream(stream)? };
                }
                SpecVerifyStage::VerifyLayer0
                | SpecVerifyStage::VerifyRest
                | SpecVerifyStage::LmHeadVerify
                | SpecVerifyStage::Rollback => {
                    let _nvtx_stage = crate::nvtx::range(match stage {
                        SpecVerifyStage::VerifyLayer0 => c"verify_layer0",
                        SpecVerifyStage::VerifyRest => c"verify",
                        SpecVerifyStage::LmHeadVerify => c"lm_head_stoch_verify",
                        SpecVerifyStage::Rollback => c"rollback",
                        _ => c"verify",
                    });
                    let Some(g) = stage.graph_stage() else {
                        bail!("{stage:?} is not a graph stage");
                    };
                    // Join the background parallel grammar bitmask job (overlapped behind
                    // VerifyLayer0 + VerifyRest) and memcpy into pinned staging before Stage 2.
                    if g == 2 && has_active_grammar {
                        let t_gwait = Instant::now();
                        let row_masks = if let Some(handle) = grammar_mask_job.take() {
                            handle.wait().unwrap_or_else(|| {
                                let row_grammars: Vec<Option<crate::json_grammar::JsonGrammarState>> = rows
                                    .iter()
                                    .map(|r| slot_grammars.get(r.slot).and_then(Option::as_ref).cloned())
                                    .collect();
                                crate::json_grammar::build_verify_grammar_masks_parallel(
                                    &self.grammar_vocab,
                                    &row_grammars,
                                    &drafts,
                                    k,
                                    &[ENDOFTEXT_ID, IM_END_ID],
                                )
                            })
                        } else {
                            let row_grammars: Vec<Option<crate::json_grammar::JsonGrammarState>> = rows
                                .iter()
                                .map(|r| slot_grammars.get(r.slot).and_then(Option::as_ref).cloned())
                                .collect();
                            crate::json_grammar::build_verify_grammar_masks_parallel(
                                &self.grammar_vocab,
                                &row_grammars,
                                &drafts,
                                k,
                                &[ENDOFTEXT_ID, IM_END_ID],
                            )
                        };
                        let gwait_us = t_gwait.elapsed().as_micros() as u64;
                        self.grammar_mask_wait_us_total =
                            self.grammar_mask_wait_us_total.saturating_add(gwait_us);
                        self.grammar_mask_steps_total =
                            self.grammar_mask_steps_total.saturating_add(1);
                        let gwait_ms = gwait_us as f64 / 1000.0;
                        self.flight_recorder.record(
                            crate::telemetry::GapCause::GrammarMask,
                            gwait_ms,
                            c,
                            format!("spec_verify_join c={c} k={k}"),
                        );
                        verify_grammar_mask = Some(self.upload_grammar_masks(&row_masks, stream)?);
                    }
                    let Some(spec) = pool.spec.as_ref() else {
                        bail!("concurrent speculative step without a speculative pool");
                    };
                    let replay = match action {
                        SpecGraphAction::Replay => spec.spec_graphs.get(graph_key),
                        _ => None,
                    };
                    let has_cached_stage = replay.is_some_and(|gr| gr.stages[g].is_some());
                    let stage2_failed = spec.spec_graphs.is_stage2_failed(graph_key);
                    match plan_spec_stage_exec(
                        action,
                        g,
                        has_cached_stage,
                        verify_grammar_mask.is_some(),
                        capture_ok,
                        stage2_failed,
                    ) {
                        SpecStageExec::MaskedEager => {
                            // Fixed-VA masked Stage-2 CUDA Graph capture/replay: `upload_grammar_masks`
                            // writes into the stable `d_vocab_mask` buffer, so capturing/replaying
                            // Stage-2 masked eliminates ALL `MaskedEager` graph breaks on JSON/Tools!
                            if let Some((mask_ptr, _)) = verify_grammar_mask
                                && action != SpecGraphAction::Eager
                                && capture_ok
                                && !stage2_failed
                            {
                                if let Some(gr) = replay
                                    && gr.stage2_masked_ptr == mask_ptr
                                    && let Some(mg) = gr.stage2_masked.as_ref()
                                {
                                    mg.launch_on(&self.backend)?;
                                    continue;
                                }
                                let launched = match self.backend.begin_graph_capture() {
                                    Ok(()) => self.launch_spec_lmhead_verify_masked(
                                        spec,
                                        (c, k),
                                        verify_grammar_mask,
                                    ),
                                    Err(err) => Err(anyhow!("begin masked stage2 capture: {err}")),
                                };
                                let graph = self.backend.end_graph_capture();
                                if let (Ok(()), Ok(mg)) = (launched, graph) {
                                    mg.launch_on(&self.backend)?;
                                    completed_stage2_masked = Some((mg, mask_ptr));
                                    continue;
                                }
                            }
                            // Fallback: run masked Stage-2 eagerly when capture is disabled or fails.
                            ran_masked_eager = true;
                            self.launch_spec_lmhead_verify_masked(spec, (c, k), verify_grammar_mask)?;
                            continue;
                        }
                        SpecStageExec::Replay => {
                            let Some(graphs) = replay else {
                                bail!("replay stage without cached graphs");
                            };
                            let Some(graph) = graphs.stages[g].as_ref() else {
                                bail!("replay stage {g} missing cached graph");
                            };
                            graph.launch_on(&self.backend)?;
                            if g == 0 {
                                hc_state = graphs.hc_after_l0;
                            }
                        }
                        SpecStageExec::Capture => {
                            let launched = match self.backend.begin_graph_capture() {
                                Ok(()) => self.launch_spec_graph_stage(pool, spec, g, (c, k), ple_active, hc_state),
                                Err(err) => Err(anyhow!("begin graph capture: {err}")),
                            };
                            let graph = self.backend.end_graph_capture();
                            match (launched, graph) {
                                (Ok(next), Ok(graph)) => {
                                    graph.launch_on(&self.backend)?;
                                    if action == SpecGraphAction::Replay && g == 2 {
                                        completed_stage2 = Some(graph);
                                    } else {
                                        captured[g] = Some(graph);
                                    }
                                    hc_state = next;
                                }
                                (launched, graph) => {
                                    let partial_stage2 = action == SpecGraphAction::Replay && g == 2;
                                    warn!(
                                        c,
                                        k,
                                        stage = g,
                                        capture = ?launched.err(),
                                        instantiate = ?graph.err(),
                                        "{}",
                                        if partial_stage2 {
                                            "concurrent speculative stage-2 graph capture failed; stage 2 stays eager while stages 0/1/3 stay cached"
                                        } else {
                                            "concurrent speculative graph capture failed; shape stays eager"
                                        }
                                    );
                                    capture_ok = false;
                                    if partial_stage2 {
                                        stage2_capture_failed = true;
                                    }
                                    hc_state = self.launch_spec_graph_stage(
                                        pool,
                                        spec,
                                        g,
                                        (c, k),
                                        ple_active,
                                        hc_state,
                                    )?;
                                }
                            }
                        }
                        SpecStageExec::Eager => {
                            hc_state = self.launch_spec_graph_stage(pool, spec, g, (c, k), ple_active, hc_state)?;
                        }
                    }
                    if g == 0 {
                        hc_after_l0 = hc_state;
                    }
                }
                SpecVerifyStage::RecordAfterForward => {
                    self.spec_stage_events.record(SPEC_EV_AFTER_FORWARD, stream)?;
                }
                SpecVerifyStage::RecordAfterLmhead => {
                    self.spec_stage_events.record(SPEC_EV_AFTER_LMHEAD, stream)?;
                }
                SpecVerifyStage::RecordAfterRollback => {
                    self.spec_stage_events.record(SPEC_EV_AFTER_ROLLBACK, stream)?;
                }
            }
        }
        match action {
            SpecGraphAction::Replay => {
                if let Some(spec) = pool.spec.as_mut() {
                    if let Some(g2) = completed_stage2 {
                        if let Some(entry) = spec.spec_graphs.get_mut(graph_key) {
                            entry.stages[2] = Some(g2);
                            self.wave3c.concurrent_spec_graph_captures += 1;
                            qwen4_kernels::global_kernel_coverage().record_cuda_graph_recapture();
                        }
                    } else if stage2_capture_failed {
                        spec.spec_graphs.mark_stage2_failed(graph_key);
                    }
                    if let Some((mg, mptr)) = completed_stage2_masked
                        && let Some(entry) = spec.spec_graphs.get_mut(graph_key)
                    {
                        entry.stage2_masked = Some(mg);
                        entry.stage2_masked_ptr = mptr;
                        self.wave3c.concurrent_spec_graph_captures += 1;
                        qwen4_kernels::global_kernel_coverage().record_cuda_graph_recapture();
                    }
                }
                self.wave3c.concurrent_spec_graph_hits += 1;
                if ran_masked_eager {
                    qwen4_kernels::global_kernel_coverage().record_masked_eager_decode_step();
                } else {
                    qwen4_kernels::global_kernel_coverage().record_decode_step(true);
                }
            }
            SpecGraphAction::Capture => {
                if let Some(spec) = pool.spec.as_mut() {
                    let present = std::array::from_fn(|i| captured[i].is_some());
                    let stage2_optional =
                        has_active_grammar || spec.spec_graphs.is_stage2_failed(graph_key);
                    if capture_ok && spec_round_capture_complete(present, stage2_optional) {
                        self.wave3c.concurrent_spec_graph_captures += 1;
                        qwen4_kernels::global_kernel_coverage().record_cuda_graph_recapture();
                        let (stage2_masked, stage2_masked_ptr) = match completed_stage2_masked {
                            Some((mg, mptr)) => (Some(mg), mptr),
                            None => (None, 0),
                        };
                        let evicted = spec.spec_graphs.insert(
                            graph_key,
                            SpecRoundGraphs {
                                stages: captured,
                                stage2_masked,
                                stage2_masked_ptr,
                                hc_after_l0,
                            },
                        );
                        self.wave3c.concurrent_spec_graph_evictions += u64::from(evicted);
                    } else {
                        spec.spec_graphs.mark_failed(graph_key);
                    }
                }
                if capture_ok && ran_masked_eager {
                    qwen4_kernels::global_kernel_coverage().record_masked_eager_decode_step();
                } else {
                    qwen4_kernels::global_kernel_coverage().record_decode_step_with_reason(
                        capture_ok,
                        if capture_ok {
                            qwen4_kernels::backend::GRAPH_BREAK_NONE
                        } else {
                            qwen4_kernels::backend::GRAPH_BREAK_CAPTURE_FAILED
                        },
                    );
                }
            }
            SpecGraphAction::Eager => {
                self.wave3c.concurrent_spec_graph_eager += 1;
                let reason = if has_active_grammar {
                    qwen4_kernels::backend::GRAPH_BREAK_MASKED_VERIFY
                } else {
                    qwen4_kernels::backend::GRAPH_BREAK_EAGER_FALLBACK
                };
                qwen4_kernels::global_kernel_coverage().record_decode_step_with_reason(false, reason);
            }
        }

        // 5.2 + 5.3: read back 1,152-byte accept counts, then commit SSM banks (flipping
        // unconditionally when standalone V25_GDN_REPLAY ran, or via DeferredGdnReplayTracker
        // when V34_GDN_VERIFY_DEFERRED_REPLAY deferred partial-acceptance replay).
        let Some(spec) = pool.spec.as_mut() else {
            bail!("concurrent speculative step without a speculative pool");
        };
        if !deferred_gdn_active {
            for &slot in &slots {
                spec.ssm_bank[slot] = flip_ssm_bank(spec.ssm_bank[slot]);
            }
        }
        let acc_bytes = c * k * 4;
        let rb = spec.pinned_readback.as_mut_slice();
        let (acc_rb, num_rb) = rb.split_at_mut(acc_bytes);
        self.mem_ops
            .memcpy_dtoh_async(acc_rb, spec.d_accepted_ids.device_ptr(), stream)?;
        self.mem_ops
            .memcpy_dtoh_async(&mut num_rb[..c * 4], spec.d_num_accepted.device_ptr(), stream)?;
        self.backend.synchronize()?;
        // Exact GPU time of each stage from the 4 events the sync above already covers.
        let ev = &self.spec_stage_events;
        let verify_ms = f64::from(ev.elapsed_ms(SPEC_EV_BEFORE_VERIFY, SPEC_EV_AFTER_FORWARD)?);
        let lmhead_ms = f64::from(ev.elapsed_ms(SPEC_EV_AFTER_FORWARD, SPEC_EV_AFTER_LMHEAD)?);
        let rollback_ms = f64::from(ev.elapsed_ms(SPEC_EV_AFTER_LMHEAD, SPEC_EV_AFTER_ROLLBACK)?);
        if let Some(prof) = self.verify_layer_prof.take() {
            info!(c, k, "verify layer profile (GPU ms over 40 layers): {}", verify_layer_profile_line(&prof.totals()?));
        }
        let word = |b: &[u8], i: usize| i32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
        let rb = spec.pinned_readback.as_slice();
        let mut accepted = Vec::with_capacity(c);
        let mut counts = Vec::with_capacity(c);
        for (ci, &slot) in slots.iter().enumerate() {
            let n = word(&rb[acc_bytes..], ci);
            if !(1..=k as i32).contains(&n) {
                bail!("speculative verify accepted {n} tokens for slot {slot} (1..={k})");
            }
            let n = n as usize;
            counts.push(n);
            accepted.push((0..n).map(|j| word(rb, ci * k + j)).collect::<Vec<i32>>());
        }
        if deferred_gdn_active {
            let always_deferred = self.sm_grid.sm_count >= 120
                && self
                    .kernels
                    .gdn_verify_deferred_replay_cluster4_rtx5090_sm120a
                    .is_some()
                && k <= CONCURRENT_SPEC_REPLAY_ROWS;
            if always_deferred {
                spec.deferred_gdn.finish_round_always_deferred(
                    &slots,
                    &round_out_banks,
                    &counts,
                );
            } else {
                spec.deferred_gdn.finish_round(
                    &slots,
                    &round_out_banks,
                    &counts,
                    k,
                    &mut spec.ssm_bank,
                );
            }
        }
        // Exact host resampling for penalized / logit_bias / min_p+top_p slots riding at
        // `slot_draft_lens[ci] = 0` (`k_i = 1`). Row `ci * k` already committed the exact
        // anchor KV/SSM state (which depends only on the input token, not the sampled output),
        // and `scratch.x_in[ci * k]` still holds its exact post-40-layer hidden state.
        let x_f32_anchor = self.scratch.x_in.device_ptr();
        for (ci, &mode) in row_modes.iter().enumerate() {
            if mode != PerSlotMode::HostPenaltyAnchor {
                continue;
            }
            let x_row = ci * k;
            {
                let ctx = self.dense_ctx();
                launch_dense(
                    &ctx,
                    &self.lm_head,
                    x_f32_anchor + (x_row * HIDDEN_SIZE * 4) as u64,
                    self.scratch.logits.device_ptr(),
                    1,
                )?;
            }
            self.sync_and_read_logits(1)?;
            let slot = slots[ci];
            let sampler = samplers
                .get_mut(slot)
                .and_then(Option::as_mut);
            let mut fallback_sampler = TokenSampler::new(rows[ci].sampling.seed);
            let sampler_ref = sampler.unwrap_or(&mut fallback_sampler);
            let grammar = slot_grammars.get(slot).and_then(Option::as_ref);
            let exact_tok = match grammar {
                Some(g) if !g.is_in_thinking() => {
                    let mask = g.build_token_mask(&self.grammar_vocab);
                    sample_full_logits_row(
                        sampler_ref,
                        &mut self.host_logits[..VOCAB_SIZE],
                        rows[ci].sampling,
                        rows[ci].generated,
                        Some(&mask),
                    )
                }
                Some(g) => sample_thinking_non_eos_logits(
                    sampler_ref,
                    &mut self.host_logits[..VOCAB_SIZE],
                    rows[ci].sampling,
                    rows[ci].generated,
                    &self.grammar_vocab.eos_ids,
                    g.think_close_id(),
                ),
                None => sample_full_logits_row(
                    sampler_ref,
                    &mut self.host_logits[..VOCAB_SIZE],
                    rows[ci].sampling,
                    rows[ci].generated,
                    None,
                ),
            };
            accepted[ci] = vec![exact_tok];
            counts[ci] = 1;
        }
        if !has_active_grammar {
            // Unmasked verify guard: if a thinking-grammar slot's final (unconsumed) bonus or
            // rejected-draft correction token happens to be EOS, resample that single row from
            // `scratch.x_in` under `p(x | x != EOS)` (exact on a bonus token; on the negligible
            // edge case of a rejected draft whose residual `norm(max(0, p - q))` drew EOS
            // despite near-zero thinking EOS probability, replaces that single token without
            // subtracting `q`) so KV/SSM/grammar state stays aligned and EOS never terminates
            // before `</think>` + JSON.
            let eos_rows = super::spec_thinking_eos_rows(
                &slots,
                &accepted,
                k,
                slot_grammars,
                &self.grammar_vocab.eos_ids,
            );
            if !eos_rows.is_empty() {
                let x_f32 = self.scratch.x_in.device_ptr();
                for (ci, x_row) in eos_rows {
                    {
                        let ctx = self.dense_ctx();
                        launch_dense(
                            &ctx,
                            &self.lm_head,
                            x_f32 + (x_row * HIDDEN_SIZE * 4) as u64,
                            self.scratch.logits.device_ptr(),
                            1,
                        )?;
                    }
                    self.sync_and_read_logits(1)?;
                    let slot = slots[ci];
                    let (seed, step) = pool
                        .spec
                        .as_ref()
                        .and_then(|sp| sp.rng[slot])
                        .unwrap_or((rows[ci].sampling.seed, 0));
                    let mut sampler = TokenSampler::new(seed ^ u64::from(step));
                    let close_id = slot_grammars
                        .get(slot)
                        .and_then(Option::as_ref)
                        .and_then(|g| g.think_close_id());
                    let replacement = sample_thinking_non_eos_logits(
                        &mut sampler,
                        &mut self.host_logits[..VOCAB_SIZE],
                        rows[ci].sampling,
                        rows[ci].generated,
                        &self.grammar_vocab.eos_ids,
                        close_id,
                    );
                    if let Some(last_tok) = accepted[ci].last_mut() {
                        *last_tok = replacement;
                    }
                }
            }
        }
        if k > K {
            self.wave3c.suffix_k12_rounds += 1;
        }

        // 5.4: batched DFlash2 context ingest of every slot's accepted rows.
        let t_ingest = Instant::now();
        let ingest_rows = concurrent_spec_ingest_rows(&slots, &base_pos, &counts, k);
        let runs = concurrent_spec_tap_runs(&counts, k);
        let Some(spec) = pool.spec.as_ref() else {
            bail!("concurrent speculative step without a speculative pool");
        };
        self.launch_spec_ingest(spec, &ingest_rows, &runs)?;
        let Some(spec) = pool.spec.as_mut() else {
            bail!("concurrent speculative step without a speculative pool");
        };
        let unified = self.hardware_profile.unified_memory;
        let fixed_threshold = self.sched_mode == crate::adaptive_ecu::SchedMode::Wave9;
        let live_breakeven = self.ecu_timers.online_breakeven_emit(c, k, &self.ecu_model);
        for (ci, ((&slot, &pos), &n)) in slots.iter().zip(&base_pos).zip(&counts).enumerate() {
            spec.dflash2_coverage[slot].advance(pos as usize, n);
            if let Some(tr) = spec.slot_spec_trackers.get_mut(slot) {
                if self.sched_mode == crate::adaptive_ecu::SchedMode::AlwaysSpec {
                    // Never enter cooldown under explicit AlwaysSpec mode.
                } else if slot_lens[ci] > 0 {
                    if fixed_threshold {
                        tr.record_spec_round_for_hw(n, c, unified);
                    } else {
                        let has_active_json = slot_grammars
                            .get(slot)
                            .and_then(Option::as_ref)
                            .is_some_and(|g| !g.is_in_thinking());
                        let is_pro6000 = !unified && self.hardware_profile.sm_count >= 180;
                        let masked_overhead = if !unified && has_active_json && c >= 2 {
                            if is_pro6000 {
                                if c >= 6 { 1.25 } else { 1.0 }
                            } else {
                                1.50
                            }
                        } else {
                            1.0
                        };
                        let slot_be = super::effective_spec_breakeven_for_grammar_hw(
                            live_breakeven * masked_overhead,
                            has_active_json,
                            unified,
                        );
                        tr.record_spec_round_with_breakeven(n, c, slot_be, unified);
                    }
                }
            }
        }
        // One rebuild for every slot's accepted tokens; the next round's single upload (or a
        // release) carries them to the device before the next draft reads the shortlist.
        spec.shortlist_appendix.add_tokens_for_slots(
            slots.iter().zip(&accepted).map(|(&slot, toks)| (slot, toks.as_slice())),
        );
        let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1e3;
        self.concurrent_spec_stats.record_slot_emissions(&counts);
        self.concurrent_spec_stats.record_round(
            counts.iter().sum(),
            [
                draft_ms,
                engram_host_ms,
                verify_ms,
                lmhead_ms,
                rollback_ms,
                ingest_ms,
            ],
        );
        if super::should_record_ecu_verify_round(
            self.use_cuda_graphs,
            self.concurrent_spec_graphs_env,
            action == SpecGraphAction::Replay,
            has_active_grammar
                || row_modes.iter().any(|&m| m == PerSlotMode::HostPenaltyAnchor),
        ) {
            let round_ms = t_round_total.elapsed().as_secs_f32() * 1000.0;
            self.ecu_timers.record_verify_round_k(c, k, round_ms);
        }
        self.ecu_telemetry.record_concurrent_step(true, 0, k);
        Ok(accepted)
    }

    pub(in crate::gpu_engine) fn decode_concurrent_step(
        &mut self,
        pool: &mut ConcurrentGpuPool,
        rows: &[DecodeRow<'_>],
        samplers: &mut [Option<TokenSampler>],
        slot_grammars: &[Option<crate::json_grammar::JsonGrammarState>],
        skip_ring_ingest: bool,
    ) -> Result<Vec<i32>> {
        use qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
        let c = rows.len();
        if c == 0 || c > MAX_CONCURRENT_SLOTS {
            bail!("concurrent decode step needs 1..={MAX_CONCURRENT_SLOTS} rows, got {c}");
        }
        let stream = self.backend.raw_stream();
        let shared_first_page = if c >= 4 {
            rows.first().and_then(|r| r.page_table.first().copied()).filter(|&p0| {
                rows.iter().skip(1).all(|r| r.page_table.first() == Some(&p0))
            })
        } else {
            None
        };
        if stream == self.backend.primary_raw_stream() {
            self.update_concurrent_l2_pin(pool, c, shared_first_page);
        }

        // Flush any deferred GDN replay logs before slots run plain concurrent decode.
        let plain_slot_ids: Vec<usize> = rows.iter().map(|r| r.slot).collect();
        self.flush_deferred_gdn_replay_slots(pool, &plain_slot_ids)?;
        // 1. + 2. Per-row slot state pointer tables and page tables.
        self.stage_concurrent_slot_tables(pool, rows)?;
        // 3. Tokens, mRoPE positions (text decode: t = h = w) and KV lengths staged through
        // `pool.step_ctrl_pinned` (zero per-step pageable driver staging copies).
        const TOKS_OFF: usize = 0;
        const POS_OFF: usize = MAX_CONCURRENT_SLOTS * 4;
        const LENS_OFF: usize = MAX_CONCURRENT_SLOTS * 8;
        const BASE_LENS_OFF: usize = MAX_CONCURRENT_SLOTS * 12;
        const PLE_OFF: usize = MAX_CONCURRENT_SLOTS * 16;
        const ENGRAM_OFF: usize = MAX_CONCURRENT_SLOTS * 16 + CONCURRENT_PLE_PTR_TABLE_BYTES;
        let ple_active = self.ssd_engram.is_some() && self.ple_layer1.is_some();
        // Cliff-aware bucketed graph shape (`[1,2,4,8,12,16,24,32,48,64]`): pad rows `c..graph_b`
        // onto `dummy_ssm_layer` / `dummy_conv_layer` / `dummy_ple_conv` / `dummy_kv_page_id`
        // so live slots are never touched while eliminating mid-request graph LRU thrash.
        let b_cliff = (self.wave3c.w4a4_prefill_min_b.max(1) as usize).saturating_sub(1);
        let graph_bucket = if self.use_cuda_graphs && self.concurrent_graphs_env {
            concurrent_decode_graph_bucket(c, b_cliff, MAX_CONCURRENT_SLOTS)
        } else {
            None
        };
        let run_b = graph_bucket.unwrap_or(c);
        let ple_states: Vec<u64> = if ple_active {
            let mut v: Vec<u64> = rows.iter().map(|r| pool.slot_ple_ptr(r.slot)).collect();
            v.resize(run_b, pool.dummy_ple_conv.device_ptr());
            v
        } else {
            Vec::new()
        };
        // Ensure padded rows `c..run_b` have valid dummy page_tables[row][0] = dummy_kv_page_id.
        if run_b > c {
            let dummy_page = [pool.dummy_kv_page_id];
            let dummy_bytes = pool.dummy_kv_page_id.to_le_bytes();
            pool.row_tables.resize(run_b, Vec::new());
            for row in c..run_b {
                if pool.row_tables[row].as_slice() != dummy_page {
                    self.mem_ops.memcpy_htod_async(
                        pool.page_tables.device_ptr() + (row * pool.max_pages_per_seq * 4) as u64,
                        &dummy_bytes,
                        stream,
                    )?;
                    pool.row_tables[row] = dummy_page.to_vec();
                }
            }
        }
        let ple_ptrs_indirect = !ple_states.is_empty()
            && self.kernels.fused_ple_engram_layer1_multi_slot_v14_sm120.is_some();
        let max_kv_len = rows.iter().map(|r| r.kv_len).max().unwrap_or(0);
        let v25_loaded = self.kernels.v25_loaded();
        let can_v25_plain_attn = self.v25_plain_attn_enabled
            && v25_loaded[V25_FULL_ATTN_PREP]
            && v25_loaded[V25_FULL_ATTN_VERIFY];
        let max_splits_fit = if can_v25_plain_attn
            && self.kernels.full_attn_splitkv_reduce_fp16_d256.is_some()
            && let Some(ref sp) = pool.spec
        {
            let out_b = sp.dflash2_splitkv_out.bytes();
            let ml_b = sp.dflash2_splitkv_m.bytes();
            [8usize, 4, 2, 1]
                .into_iter()
                .find(|&s| s == 1 || verify_split_partials_fit(run_b, out_b, ml_b, s))
                .unwrap_or(1)
        } else {
            1
        };
        let plain_attn_splits = if can_v25_plain_attn {
            choose_paged_decode_splits(
                run_b,
                max_kv_len,
                self.hardware_profile.sm_count,
                max_splits_fit,
            )
        } else {
            0
        };
        self.ecu_telemetry.record_concurrent_step(false, plain_attn_splits, 0);
        // Alternate double-buffered pinned control staging (`step_ctrl_pinned[0/1]`) so host
        // writes for step N+1 never race step N's in-flight H2D transfers.
        let buf_idx = pool.step_ctrl_buf_idx;
        pool.step_ctrl_buf_idx ^= 1;
        {
            let ctrl = pool.step_ctrl_pinned[buf_idx].as_mut_slice();
            for (i, r) in rows.iter().enumerate() {
                ctrl[TOKS_OFF + i * 4..TOKS_OFF + (i + 1) * 4]
                    .copy_from_slice(&r.token.to_le_bytes());
                ctrl[POS_OFF + i * 4..POS_OFF + (i + 1) * 4]
                    .copy_from_slice(&r.rope_pos.to_le_bytes());
                ctrl[LENS_OFF + i * 4..LENS_OFF + (i + 1) * 4]
                    .copy_from_slice(&(r.kv_len as i32).to_le_bytes());
                ctrl[BASE_LENS_OFF + i * 4..BASE_LENS_OFF + (i + 1) * 4]
                    .copy_from_slice(&(r.kv_len.saturating_sub(1) as i32).to_le_bytes());
            }
            for i in c..run_b {
                ctrl[TOKS_OFF + i * 4..TOKS_OFF + (i + 1) * 4].copy_from_slice(&0i32.to_le_bytes());
                ctrl[POS_OFF + i * 4..POS_OFF + (i + 1) * 4].copy_from_slice(&0i32.to_le_bytes());
                ctrl[LENS_OFF + i * 4..LENS_OFF + (i + 1) * 4].copy_from_slice(&1i32.to_le_bytes());
                ctrl[BASE_LENS_OFF + i * 4..BASE_LENS_OFF + (i + 1) * 4].copy_from_slice(&0i32.to_le_bytes());
            }
            if ple_ptrs_indirect {
                for (i, &ptr) in ple_states.iter().enumerate() {
                    ctrl[PLE_OFF + i * 8..PLE_OFF + (i + 1) * 8]
                        .copy_from_slice(&ptr.to_le_bytes());
                }
            }
            if ple_active
                && self
                    .engram_ats_gpu
                    .as_ref()
                    .is_some_and(|d| d.vram_resident && run_b <= d.max_batch)
            {
                let dummy_hist = [0i32];
                for i in 0..run_b {
                    let h = rows.get(i).map_or(&dummy_hist[..], |r| r.history);
                    let triple = SsdEngramRuntime::normalized_ngram_triple(h);
                    let base = ENGRAM_OFF + i * 12;
                    ctrl[base..base + 4].copy_from_slice(&triple[0].to_le_bytes());
                    ctrl[base + 4..base + 8].copy_from_slice(&triple[1].to_le_bytes());
                    ctrl[base + 8..base + 12].copy_from_slice(&triple[2].to_le_bytes());
                }
            }
        }
        let ctrl = pool.step_ctrl_pinned[buf_idx].as_slice();
        self.mem_ops.memcpy_htod_async(
            self.scratch.token_ids.device_ptr(),
            &ctrl[TOKS_OFF..TOKS_OFF + run_b * 4],
            stream,
        )?;
        for dst in [&self.scratch.pos_t, &self.scratch.pos_h, &self.scratch.pos_w] {
            self.mem_ops.memcpy_htod_async(
                dst.device_ptr(),
                &ctrl[POS_OFF..POS_OFF + run_b * 4],
                stream,
            )?;
        }
        self.mem_ops.memcpy_htod_async(
            pool.seq_lens.device_ptr(),
            &ctrl[LENS_OFF..LENS_OFF + run_b * 4],
            stream,
        )?;
        if plain_attn_splits >= 1 {
            self.mem_ops.memcpy_htod_async(
                pool.base_seq_lens.device_ptr(),
                &ctrl[BASE_LENS_OFF..BASE_LENS_OFF + run_b * 4],
                stream,
            )?;
        }
        let ple_vram_in_graph = ple_active
            && self
                .engram_ats_gpu
                .as_ref()
                .is_some_and(|d| d.vram_resident && run_b <= d.max_batch);
        if ple_vram_in_graph {
            let d_ngrams_ptr = self
                .engram_ats_gpu
                .as_ref()
                .expect("checked above")
                .d_ngrams
                .device_ptr();
            self.mem_ops.memcpy_htod_async(
                d_ngrams_ptr,
                &ctrl[ENGRAM_OFF..ENGRAM_OFF + run_b * 12],
                stream,
            )?;
        } else if ple_active {
            let dummy_hist = [0i32];
            let mut histories: Vec<&[i32]> = rows.iter().map(|r| r.history).collect();
            histories.resize(run_b, &dummy_hist[..]);
            if let Some(ref rt) = self.ssd_engram {
                let (prefetch, _) = self.engram_lookup_io(histories.len());
                prefetch_engram_rows(rt, prefetch, &histories);
            }
            // Host Engram lookup + H2D before the forward, so the forward (and its graph)
            // only reads the fixed `ple_engram_in` buffer.
            self.upload_engram_rows(&histories)?;
        }
        if ple_ptrs_indirect {
            let ctrl = pool.step_ctrl_pinned[buf_idx].as_slice();
            self.mem_ops.memcpy_htod_async(
                pool.ple_conv_ptrs.device_ptr(),
                &ctrl[PLE_OFF..PLE_OFF + run_b * 8],
                stream,
            )?;
        }

        // Launch parallel CPU grammar mask building BEFORE the 40-layer forward pass so mask
        // computation overlaps 100% behind GPU execution on plain concurrent decode too!
        let has_active_grammar_pre =
            super::rows_need_grammar_masks(rows.iter().map(|r| r.slot), slot_grammars);
        let prebuilt_masks_job: Option<crate::json_grammar::PendingGrammarMasks> =
            has_active_grammar_pre.then(|| {
                let vocab = Arc::clone(&self.grammar_vocab);
                let row_grammars: Vec<Option<crate::json_grammar::JsonGrammarState>> = rows
                    .iter()
                    .map(|r| slot_grammars.get(r.slot).and_then(Option::as_ref).cloned())
                    .collect();
                crate::json_grammar::submit_verify_grammar_masks_async(
                    vocab,
                    row_grammars,
                    Vec::new(),
                    1,
                    [ENDOFTEXT_ID, IM_END_ID],
                )
            });

        // 4. + 5. Embedding, 40 layers at B = run_b, final HC mix: one graph launch per step
        // once `(bucket, plain_attn_splits)` is captured, eager otherwise (with a 1-step eager
        // warmup per bucket before capture and per-key retry budget on capture error).
        let final_x_fp16 = match graph_bucket {
            Some(bucket) if !pool.graph_failures.is_disabled(&(bucket, plain_attn_splits)) => {
                let gkey = (bucket, plain_attn_splits);
                let reusable = pool
                    .decode_graphs
                    .get(&gkey)
                    .is_some_and(|g| {
                        concurrent_graph_reusable(&g.ple_states, &ple_states, ple_ptrs_indirect)
                    });
                if !reusable && pool.warmed_buckets.insert(gkey) {
                    // First step at this `(bucket, plain_attn_splits)` warms up lazy cubin /
                    // cuBLASLt plans eagerly before capturing the CUDA Graph on the next step.
                    self.launch_concurrent_forward(pool, bucket, &ple_states, plain_attn_splits)?
                } else {
                    if !reusable {
                        pool.decode_graphs.remove(&gkey);
                        // Evict oldest graph BEFORE capturing/uploading the replacement so a
                        // memory-constrained card never transiently holds MAX + 1 graphs.
                        if let Some(evicted) = lru_evict_before_insert(
                            &mut pool.decode_graph_lru,
                            gkey,
                            MAX_CONCURRENT_DECODE_GRAPHS,
                        ) {
                            pool.decode_graphs.remove(&evicted);
                        }
                        self.backend.begin_graph_capture()?;
                        let captured = self.launch_concurrent_forward(pool, bucket, &ple_states, plain_attn_splits);
                        let graph = self.backend.end_graph_capture();
                        match (captured, graph) {
                            (Ok(final_x_fp16), Ok(graph)) => {
                                pool.graph_failures.record_success(&gkey);
                                qwen4_kernels::global_kernel_coverage().record_cuda_graph_recapture();
                                if let Some(evicted) = lru_touch_decode_graph_key(
                                    &mut pool.decode_graph_lru,
                                    gkey,
                                    MAX_CONCURRENT_DECODE_GRAPHS,
                                ) {
                                    pool.decode_graphs.remove(&evicted);
                                }
                                pool.decode_graphs.insert(
                                    gkey,
                                    ConcurrentDecodeGraph {
                                        graph,
                                        ple_states: ple_states.clone(),
                                        final_x_fp16,
                                    },
                                );
                            }
                            (cap, graph) => {
                                let attempts = pool.graph_failures.record_failure(gkey);
                                warn!(
                                    c,
                                    bucket,
                                    plain_attn_splits,
                                    attempts,
                                    capture = ?cap.err(),
                                    instantiate = ?graph.err(),
                                    "concurrent decode graph capture failed for bucket; falling back to eager for this key"
                                );
                            }
                        }
                    } else {
                        let _ = lru_touch_decode_graph_key(
                            &mut pool.decode_graph_lru,
                            gkey,
                            MAX_CONCURRENT_DECODE_GRAPHS,
                        );
                    }
                    if let Some(g) = pool.decode_graphs.get(&gkey) {
                        g.graph.launch_on(&self.backend)?;
                        qwen4_kernels::global_kernel_coverage().record_decode_step(true);
                        g.final_x_fp16
                    } else {
                        qwen4_kernels::global_kernel_coverage().record_decode_step_with_reason(
                            false,
                            qwen4_kernels::backend::GRAPH_BREAK_CAPTURE_FAILED,
                        );
                        self.launch_concurrent_forward(pool, bucket, &ple_states, plain_attn_splits)?
                    }
                }
            }
            _ => {
                qwen4_kernels::global_kernel_coverage().record_decode_step_with_reason(
                    false,
                    qwen4_kernels::backend::GRAPH_BREAK_EAGER_FALLBACK,
                );
                self.launch_concurrent_forward(pool, run_b, &ple_states, plain_attn_splits)?
            }
        };
        if !skip_ring_ingest {
            self.ingest_concurrent_ring_rows(pool, rows)?;
        }

        let prebuilt_masks = prebuilt_masks_job.and_then(|h| {
            let t_gwait = Instant::now();
            let res = h.wait();
            let gwait_us = t_gwait.elapsed().as_micros() as u64;
            self.grammar_mask_wait_us_total =
                self.grammar_mask_wait_us_total.saturating_add(gwait_us);
            self.grammar_mask_steps_total =
                self.grammar_mask_steps_total.saturating_add(1);
            res
        });
        // 6. Sample ONLY the `C` live decode rows (`0..c`) via batched V31 masked / fused top-32 / full logits.
        self.sample_concurrent_decode_rows(
            pool,
            rows,
            samplers,
            slot_grammars,
            final_x_fp16,
            prebuilt_masks,
        )
    }

    pub(in crate::gpu_engine) fn sample_concurrent_decode_rows(
        &mut self,
        pool: &mut ConcurrentGpuPool,
        rows: &[DecodeRow<'_>],
        samplers: &mut [Option<TokenSampler>],
        slot_grammars: &[Option<crate::json_grammar::JsonGrammarState>],
        final_x_fp16: Option<u64>,
        prebuilt_masks: Option<Vec<Arc<[u32]>>>,
    ) -> Result<Vec<i32>> {
        let c = rows.len();
        let stream = self.backend.raw_stream();
        // 6. Fused NVFP4 lm_head top-32 per <= 16-row sweep (eager: the sweeps reuse one
        // partials buffer). The `[n, full_lmhead_partials, 32]` partials are merged to `[n, 32]` on the GPU
        // (pinned `[n, 32]` readback instead of every raw partial), then sampled per slot on the host.
        // Rows with active history penalties skip the top-32 and sample from full logits (6c).
        // 6a. Batched Stage-1 Top-32 path: used whenever `C >= 16` with `128x4` scales, OR
        // whenever any row has a JSON grammar (pre-top-32 GPU masking!); its `[C, nvb, 32]`
        // partials are merged on the GPU the same way.
        let has_active_grammar = super::rows_need_grammar_masks(rows.iter().map(|r| r.slot), slot_grammars);
        let row_masks: Option<Vec<Arc<[u32]>>> = if prebuilt_masks.is_some() {
            prebuilt_masks
        } else {
            has_active_grammar.then(|| {
                let vocab = &self.grammar_vocab;
                rows.iter()
                    .map(|r| match slot_grammars.get(r.slot).and_then(Option::as_ref) {
                        Some(g) => g.build_token_mask(vocab),
                        None => Arc::clone(&vocab.all_tokens_mask),
                    })
                    .collect()
            })
        };
        let gpu_mask = if let Some(ref masks) = row_masks {
            Some(self.upload_grammar_masks(masks, stream)?)
        } else {
            None
        };
        let lm_head_128x4 =
            matches!(self.lm_head, DenseWeight::Nvfp4 { scales_128x4: Some(_), .. });
        let use_batched_lmhead = should_use_batched_lmhead_concurrent(
            self.kernels.gpu_topk_softmax_filter_reduce.is_some(),
            c,
            lm_head_128x4,
            gpu_mask.is_some(),
            self.kernels.v31[V31_LMHEAD_MASKED].is_some(),
        );
        let mut full_rows = concurrent_full_logits_rows(rows);
        let mut extra_full_rows: Vec<usize> = Vec::new();
        let mut next = vec![0i32; c];
        if full_rows.len() < c
            && use_batched_lmhead
            && let Some(spec) = pool.spec.as_ref()
            && let Some(num_partials) = self.launch_batched_lmhead_stage1_v25_masked(
                spec,
                self.scratch.x_in.device_ptr(),
                c,
                gpu_mask,
            )?
        {
            // GPU merge of the `[C, nvb, 32]` raw partials (best first, ties to the lower id)
            // under neutral params, then a `C * 260`-byte pinned readback of the final ids,
            // probs and lens: no host copy or sort of the raw partials.
            self.upload_gpu_sample_ctrl(0, &concurrent_topk_reduce_sampling(), 0, 0)?;
            let s = &self.scratch;
            let out = [
                s.target_topk_ids.device_ptr(),
                s.target_topk_probs.device_ptr(),
                s.target_topk_lens.device_ptr(),
            ];
            dispatch_topk_softmax_filter_reduce_from(
                &self.dense_ctx(),
                s,
                (spec.lmhead_stage1_vals.device_ptr(), spec.lmhead_stage1_ids.device_ptr()),
                (num_partials as i32, LMHEAD_TOPK_MAX_K as i32),
                0,
                (out[0], out[1], out[2], 0),
                c as i32,
            )?;
            let rb = pool.topk_readback.as_mut_slice();
            for ((off, len), src) in concurrent_topk_readback_spans(c).into_iter().zip(out) {
                self.mem_ops.memcpy_dtoh_async(&mut rb[off..off + len], src, stream)?;
            }
            self.backend.synchronize()?;
            let rb = pool.topk_readback.as_slice();
            for (i, row) in rows.iter().enumerate() {
                if full_rows.contains(&i) {
                    continue;
                }
                let cands = concurrent_topk_readback_row(rb, i);
                let sampler = samplers[row.slot]
                    .get_or_insert_with(|| TokenSampler::new(row.sampling.seed));
                if let Some(ref masks) = row_masks {
                    next[i] = sample_from_topk_candidates_masked(
                        sampler,
                        &cands,
                        row.sampling,
                        row.generated,
                        Some(&*masks[i]),
                    );
                } else if slot_grammars
                    .get(row.slot)
                    .and_then(Option::as_ref)
                    .is_some_and(crate::json_grammar::JsonGrammarState::is_in_thinking)
                {
                    match sample_from_topk_candidates_forbid_ids(
                        sampler,
                        &cands,
                        row.sampling,
                        row.generated,
                        &self.grammar_vocab.eos_ids,
                    ) {
                        Some(tok) => next[i] = tok,
                        None => extra_full_rows.push(i),
                    }
                } else {
                    next[i] = sample_from_topk_candidates(
                        sampler,
                        &cands,
                        row.sampling,
                        row.generated,
                    );
                }
            }
        } else if row_masks.is_some() || full_rows.len() == c {
            // Every row samples from full logits: an active JSON grammar without the V31
            // masked Stage-1 kernel or spec pool (NEVER fall through to unmasked fused
            // top-32!), or penalties active on every row (the top-32 would go unused).
            full_rows = (0..c).collect();
        } else {
            self.sample_concurrent_rows_fused_top32(
                pool,
                (rows, slot_grammars),
                samplers,
                final_x_fp16,
                (&full_rows, &mut extra_full_rows),
                &mut next,
            )?;
        }
        if !extra_full_rows.is_empty() {
            full_rows.extend(extra_full_rows);
            full_rows.sort_unstable();
            full_rows.dedup();
        }

        // 6c. Full-vocabulary logits for the remaining rows, sampled exactly like
        // single-stream decode (penalties over every token, then the grammar mask's veto).
        if !full_rows.is_empty() {
            self.sample_concurrent_rows_full_logits(
                rows,
                samplers,
                slot_grammars,
                &full_rows,
                row_masks.as_deref(),
                &mut next,
            )?;
        }
        Ok(next)
    }

    /// Samples every row of a concurrent plain step not in `skip_rows` from the fused NVFP4
    /// `lm_head` top-32 of its sweep ([`concurrent_fused_lmhead_chunks`]: up to 16 rows per
    /// vocabulary sweep), GPU-reduced to a pinned readback when the reduce kernel is loaded,
    /// raw partials merged on the host otherwise.
    pub(in crate::gpu_engine) fn sample_concurrent_rows_fused_top32(
        &mut self,
        pool: &mut ConcurrentGpuPool,
        (rows, slot_grammars): (&[DecodeRow<'_>], &[Option<crate::json_grammar::JsonGrammarState>]),
        samplers: &mut [Option<TokenSampler>],
        final_x_fp16: Option<u64>,
        (skip_rows, fallback_full_rows): (&[usize], &mut Vec<usize>),
        next: &mut [i32],
    ) -> Result<()> {
        let c = rows.len();
        let stream = self.backend.raw_stream();
        let gpu_reduce = self.kernels.gpu_topk_softmax_filter_reduce.is_some();
        if gpu_reduce {
            self.upload_gpu_sample_ctrl(0, &concurrent_topk_reduce_sampling(), 0, 0)?;
        }
        let ctx = self.dense_ctx();
        let x_f32 = self.scratch.x_in.device_ptr();
        let partials = ctx.sm_grid.full_lmhead_partials as usize * LMHEAD_TOPK_MAX_K;
        let wide = fused_lmhead_topk_b16(&ctx, &self.lm_head).is_some();
        for (r0, n) in concurrent_fused_lmhead_chunks(c, wide) {
            if (r0..r0 + n).all(|r| skip_rows.contains(&r)) {
                continue;
            }
            let all_greedy = gpu_reduce
                && (r0..r0 + n)
                    .filter(|r| !skip_rows.contains(r))
                    .all(|r| {
                        rows[r].sampling.temperature <= 0.0
                            && slot_grammars
                                .get(rows[r].slot)
                                .and_then(Option::as_ref)
                                .is_none()
                    });
            let chunk_top_k: i32 = if all_greedy { 1 } else { LMHEAD_TOPK_MAX_K as i32 };
            let fp16 = final_x_fp16.map(|p| p + (r0 * HIDDEN_SIZE * 2) as u64);
            if !dispatch_fused_lmhead_topk(
                &ctx,
                &self.lm_head,
                &self.scratch,
                (x_f32 + (r0 * HIDDEN_SIZE * 4) as u64, fp16),
                n as i32,
                chunk_top_k,
            )? {
                bail!("continuous batching requires the fused NVFP4 lm_head top-k kernels");
            }
            if gpu_reduce {
                let s = &self.scratch;
                let out = [
                    s.target_topk_ids.device_ptr(),
                    s.target_topk_probs.device_ptr(),
                    s.target_topk_lens.device_ptr(),
                ];
                dispatch_topk_softmax_filter_reduce(
                    &ctx,
                    s,
                    ctx.sm_grid.full_lmhead_partials,
                    chunk_top_k,
                    0,
                    (out[0], out[1], out[2], 0),
                    n as i32,
                )?;
                let rb = pool.topk_readback.as_mut_slice();
                for ((off, len), src) in concurrent_topk_readback_spans(n).into_iter().zip(out) {
                    self.mem_ops.memcpy_dtoh_async(&mut rb[off..off + len], src, stream)?;
                }
                self.backend.synchronize()?;
                let rb = pool.topk_readback.as_slice();
                for i in 0..n {
                    if skip_rows.contains(&(r0 + i)) {
                        continue;
                    }
                    let row = &rows[r0 + i];
                    let cands = concurrent_topk_readback_row(rb, i);
                    let sampler = samplers[row.slot]
                        .get_or_insert_with(|| TokenSampler::new(row.sampling.seed));
                    if slot_grammars
                        .get(row.slot)
                        .and_then(Option::as_ref)
                        .is_some_and(crate::json_grammar::JsonGrammarState::is_in_thinking)
                    {
                        match sample_from_topk_candidates_forbid_ids(
                            sampler,
                            &cands,
                            row.sampling,
                            row.generated,
                            &self.grammar_vocab.eos_ids,
                        ) {
                            Some(tok) => next[r0 + i] = tok,
                            None => fallback_full_rows.push(r0 + i),
                        }
                    } else {
                        next[r0 + i] = sample_from_topk_candidates(
                            sampler,
                            &cands,
                            row.sampling,
                            row.generated,
                        );
                    }
                }
                continue;
            }
            let mut vals = vec![0u8; n * partials * 4];
            let mut ids = vec![0u8; n * partials * 4];
            self.mem_ops.memcpy_dtoh_async(
                &mut vals,
                self.scratch.lmhead_partial_vals.device_ptr(),
                stream,
            )?;
            self.mem_ops.memcpy_dtoh_async(
                &mut ids,
                self.scratch.lmhead_partial_ids.device_ptr(),
                stream,
            )?;
            self.backend.synchronize()?;
            for i in 0..n {
                if skip_rows.contains(&(r0 + i)) {
                    continue;
                }
                let row = &rows[r0 + i];
                let span = i * partials * 4..(i + 1) * partials * 4;
                let v: Vec<f32> = vals[span.clone()]
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                let d: Vec<i32> = ids[span]
                    .chunks_exact(4)
                    .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                let cands = merge_lmhead_topk_partials(&v, &d, LMHEAD_TOPK_MAX_K);
                let sampler = samplers[row.slot]
                    .get_or_insert_with(|| TokenSampler::new(row.sampling.seed));
                if slot_grammars
                    .get(row.slot)
                    .and_then(Option::as_ref)
                    .is_some_and(crate::json_grammar::JsonGrammarState::is_in_thinking)
                {
                    match sample_from_topk_candidates_forbid_ids(
                        sampler,
                        &cands,
                        row.sampling,
                        row.generated,
                        &self.grammar_vocab.eos_ids,
                    ) {
                        Some(tok) => next[r0 + i] = tok,
                        None => fallback_full_rows.push(r0 + i),
                    }
                } else {
                    next[r0 + i] = sample_from_topk_candidates(
                        sampler,
                        &cands,
                        row.sampling,
                        row.generated,
                    );
                }
            }
        }
        Ok(())
    }

    /// Samples `full_rows` (ascending) of a concurrent plain step from full `[VOCAB_SIZE]`
    /// logits of the final hidden rows in `scratch.x_in` ([`full_logits_row_spans`]: one
    /// dense `lm_head` launch and readback per 8-row chunk holding any of them), each through
    /// [`sample_full_logits_row`] with its grammar mask when the step has one.
    pub(in crate::gpu_engine) fn sample_concurrent_rows_full_logits(
        &mut self,
        rows: &[DecodeRow<'_>],
        samplers: &mut [Option<TokenSampler>],
        slot_grammars: &[Option<crate::json_grammar::JsonGrammarState>],
        full_rows: &[usize],
        masks: Option<&[Arc<[u32]>]>,
        next: &mut [i32],
    ) -> Result<()> {
        let x_f32 = self.scratch.x_in.device_ptr();
        for (r0, n) in full_logits_row_spans(full_rows) {
            {
                let ctx = self.dense_ctx();
                launch_dense(
                    &ctx,
                    &self.lm_head,
                    x_f32 + (r0 * HIDDEN_SIZE * 4) as u64,
                    self.scratch.logits.device_ptr(),
                    n as i32,
                )?;
            }
            self.sync_and_read_logits(n)?;
            for &r in full_rows.iter().filter(|&&r| (r0..r0 + n).contains(&r)) {
                let row = &rows[r];
                let i = r - r0;
                let sampler = samplers[row.slot]
                    .get_or_insert_with(|| TokenSampler::new(row.sampling.seed));
                let row_logits = &mut self.host_logits[i * VOCAB_SIZE..(i + 1) * VOCAB_SIZE];
                if let Some(m) = masks {
                    next[r] = sample_full_logits_row(
                        sampler,
                        row_logits,
                        row.sampling,
                        row.generated,
                        Some(&*m[r]),
                    );
                } else if let Some(g) = slot_grammars
                    .get(row.slot)
                    .and_then(Option::as_ref)
                    .filter(|g| g.is_in_thinking())
                {
                    next[r] = sample_thinking_non_eos_logits(
                        sampler,
                        row_logits,
                        row.sampling,
                        row.generated,
                        &self.grammar_vocab.eos_ids,
                        g.think_close_id(),
                    );
                } else {
                    next[r] = sample_full_logits_row(
                        sampler,
                        row_logits,
                        row.sampling,
                        row.generated,
                        None,
                    );
                }
            }
        }
        Ok(())
    }
}
