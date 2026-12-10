use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use qwen4_cache::FrozenToolState;
use qwen4_core::{
    HIDDEN_SIZE, KvCacheDType, VOCAB_SIZE,
};
use tracing::warn;

use crate::qwen4_sampler::TokenSampler;
use crate::qwen4_tokenizer::{
    ENDOFTEXT_ID, IM_END_ID,
};
use super::*;
use super::config_and_types::*;
use super::config_and_types::cuda_reexports::*;
use super::scheduler::*;
use super::prefix_and_caches::*;
use super::prefix_and_caches::cuda_reexports::*;
use super::spec_and_grammar::*;
use super::spec_and_grammar::cuda_reexports::*;
use super::qsa::*;
use super::boot_and_vmm::*;
use super::moe_and_layers::*;



impl LiveQwen4Engine {

    /// 1-launch GPU page-gather/scatter (`kv_fp8_scatter_gather_all_layers_sm120`) +
    /// 1-launch SSM/conv/PLE copy (`ssm_conv_copy_all_layers_sm120`) via `kv_transfer_mapped`,
    /// replacing up to 57,862 tiny `cuMemcpyDtoDAsync_v2` calls. `direction == 0` scatters
    /// contiguous single-stream -> paged slot; `direction == 1` gathers paged slot -> single.
    pub(in crate::gpu_engine) fn try_launch_kv_ssm_transfer_fused(
        &mut self,
        pool: &ConcurrentGpuPool,
        slot: usize,
        copies: &[super::KvPageCopy],
        direction: i32,
    ) -> Result<bool> {
        if self.kv_transfer_in_flight {
            if let Some(ref ev) = self.kv_transfer_done {
                ev.synchronize()?;
            } else {
                self.backend.synchronize()?;
            }
            self.kv_transfer_in_flight = false;
        }
        let (Some(kv_fn), Some(ssm_fn), Some(mapped)) = (
            self.kernels.kv_fp8_scatter_gather_all_layers_sm120.as_ref(),
            self.kernels.ssm_conv_copy_all_layers_sm120.as_ref(),
            self.kv_transfer_mapped.as_mut(),
        ) else {
            return Ok(false);
        };
        const FULL_LAYERS: usize = qwen4_core::NUM_FULL_ATTENTION_LAYERS;
        const MAX_REGIONS: usize = CONCURRENT_GDN_LAYERS * 2 + 1;
        let descs = super::expand_kv_copy_descs_16row(copies);

        // Layout inside `kv_transfer_mapped` (1 MiB zero-copy DEVICEMAP):
        //   [0..640)     8 * 10 * u64 KV layer pointer tables (ck, cv, cks, cvs, pk, pv, pks, pvs)
        //   [640..1664)  64 * u64 ssm/conv/ple src_ptrs + 64 * u64 dst_ptrs
        //   [1664..1920) 64 * u32 ssm/conv/ple byte_lens
        //   [2048..)     descs.len() * 16 bytes (`[u32; 4]` per 16-row tile)
        const KV_TBL_BYTES: usize = 8 * FULL_LAYERS * 8;
        const SSM_SRC_OFF: usize = KV_TBL_BYTES;
        const SSM_DST_OFF: usize = SSM_SRC_OFF + 64 * 8;
        const SSM_LEN_OFF: usize = SSM_DST_OFF + 64 * 8;
        const DESC_OFF: usize = 2048;
        let needed = DESC_OFF + descs.len() * 16;
        if needed > mapped.len() {
            return Ok(false);
        }

        let mut ck = [0u64; FULL_LAYERS];
        let mut cv = [0u64; FULL_LAYERS];
        let mut cks = [0u64; FULL_LAYERS];
        let mut cvs = [0u64; FULL_LAYERS];
        let mut pk = [0u64; FULL_LAYERS];
        let mut pv = [0u64; FULL_LAYERS];
        let mut pks = [0u64; FULL_LAYERS];
        let mut pvs = [0u64; FULL_LAYERS];
        let mut ssm_src = [0u64; MAX_REGIONS];
        let mut ssm_dst = [0u64; MAX_REGIONS];
        let mut ssm_len = [0u32; MAX_REGIONS];
        let mut full_idx = 0usize;
        let mut reg_idx = 0usize;

        for (l, layer) in self.layers.iter().enumerate() {
            match &layer.attn {
                AttnGpu::Full(fa) => {
                    let (Some(ks), Some(vs)) = (fa.k_scales.as_ref(), fa.v_scales.as_ref())
                    else {
                        bail!("continuous batching requires an FP8 KV cache");
                    };
                    let pl = &pool.kv_layers[full_idx];
                    ck[full_idx] = fa.k_cache.device_ptr();
                    cv[full_idx] = fa.v_cache.device_ptr();
                    cks[full_idx] = ks.device_ptr();
                    cvs[full_idx] = vs.device_ptr();
                    pk[full_idx] = pl.k_pages.device_ptr();
                    pv[full_idx] = pl.v_pages.device_ptr();
                    pks[full_idx] = pl.k_scales.device_ptr();
                    pvs[full_idx] = pl.v_scales.device_ptr();
                    full_idx += 1;
                }
                AttnGpu::Linear(la) => {
                    let lin = self.linear_layer_indices[l]
                        .ok_or_else(|| anyhow!("layer {l} has no linear-state index"))?;
                    let (s_src, s_dst) = if direction == 0 {
                        (la.ssm_ptr(self.active_ssm_bank), pool.slot_ssm_ptr(slot, lin))
                    } else {
                        (pool.slot_ssm_bank_ptrs(slot, lin).0, la.ssm_ptr(0))
                    };
                    ssm_src[reg_idx] = s_src;
                    ssm_dst[reg_idx] = s_dst;
                    ssm_len[reg_idx] = CONCURRENT_SSM_LAYER_BYTES as u32;
                    reg_idx += 1;

                    let (c_src, c_dst) = if direction == 0 {
                        (la.conv_state.device_ptr(), pool.slot_conv_ptr(slot, lin))
                    } else {
                        (pool.slot_conv_ptr(slot, lin), la.conv_state.device_ptr())
                    };
                    ssm_src[reg_idx] = c_src;
                    ssm_dst[reg_idx] = c_dst;
                    ssm_len[reg_idx] = CONCURRENT_CONV_LAYER_BYTES as u32;
                    reg_idx += 1;
                }
            }
        }
        if let Some(ref ple) = self.ple_layer1 {
            let (p_src, p_dst) = if direction == 0 {
                (ple.conv_state.device_ptr(), pool.slot_ple_ptr(slot))
            } else {
                (pool.slot_ple_ptr(slot), ple.conv_state.device_ptr())
            };
            ssm_src[reg_idx] = p_src;
            ssm_dst[reg_idx] = p_dst;
            ssm_len[reg_idx] = CONCURRENT_PLE_CONV_BYTES as u32;
            reg_idx += 1;
        }

        let base_dev = mapped.device_ptr();
        let buf = mapped.as_mut_slice();
        let write_u64s = |dst: &mut [u8], off: usize, vals: &[u64]| {
            for (i, &v) in vals.iter().enumerate() {
                let at = off + i * 8;
                dst[at..at + 8].copy_from_slice(&v.to_le_bytes());
            }
        };
        let stride = FULL_LAYERS * 8;
        write_u64s(buf, 0, &ck);
        write_u64s(buf, stride, &cv);
        write_u64s(buf, stride * 2, &cks);
        write_u64s(buf, stride * 3, &cvs);
        write_u64s(buf, stride * 4, &pk);
        write_u64s(buf, stride * 5, &pv);
        write_u64s(buf, stride * 6, &pks);
        write_u64s(buf, stride * 7, &pvs);
        write_u64s(buf, SSM_SRC_OFF, &ssm_src[..reg_idx]);
        write_u64s(buf, SSM_DST_OFF, &ssm_dst[..reg_idx]);
        for (i, &len) in ssm_len[..reg_idx].iter().enumerate() {
            let at = SSM_LEN_OFF + i * 4;
            buf[at..at + 4].copy_from_slice(&len.to_le_bytes());
        }
        for (i, d) in descs.iter().enumerate() {
            let at = DESC_OFF + i * 16;
            buf[at..at + 4].copy_from_slice(&d[0].to_le_bytes());
            buf[at + 4..at + 8].copy_from_slice(&d[1].to_le_bytes());
            buf[at + 8..at + 12].copy_from_slice(&d[2].to_le_bytes());
            buf[at + 12..at + 16].copy_from_slice(&d[3].to_le_bytes());
        }
        std::sync::atomic::fence(Ordering::Release);

        let stream = self.backend.raw_stream();
        if !descs.is_empty() {
            let mut p_ck = base_dev;
            let mut p_cv = base_dev + stride as u64;
            let mut p_cks = base_dev + (stride * 2) as u64;
            let mut p_cvs = base_dev + (stride * 3) as u64;
            let mut p_pk = base_dev + (stride * 4) as u64;
            let mut p_pv = base_dev + (stride * 5) as u64;
            let mut p_pks = base_dev + (stride * 6) as u64;
            let mut p_pvs = base_dev + (stride * 7) as u64;
            let mut p_desc = base_dev + DESC_OFF as u64;
            let mut num_descs = descs.len() as i32;
            let mut dir = direction;
            // SAFETY: Kernel arguments match `kv_fp8_scatter_gather_all_layers_sm120` (11 args).
            unsafe {
                let mut args: [*mut c_void; 11] = [
                    (&mut p_ck as *mut u64).cast(),
                    (&mut p_cv as *mut u64).cast(),
                    (&mut p_cks as *mut u64).cast(),
                    (&mut p_cvs as *mut u64).cast(),
                    (&mut p_pk as *mut u64).cast(),
                    (&mut p_pv as *mut u64).cast(),
                    (&mut p_pks as *mut u64).cast(),
                    (&mut p_pvs as *mut u64).cast(),
                    (&mut p_desc as *mut u64).cast(),
                    (&mut num_descs as *mut i32).cast(),
                    (&mut dir as *mut i32).cast(),
                ];
                kv_fn.launch(
                    (descs.len() as u32, FULL_LAYERS as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }
        if reg_idx > 0 {
            for i in 0..reg_idx {
                debug_assert_eq!(ssm_src[i] % 16, 0, "ssm_conv_copy src must be 16-byte aligned");
                debug_assert_eq!(ssm_dst[i] % 16, 0, "ssm_conv_copy dst must be 16-byte aligned");
                debug_assert_eq!(ssm_len[i] % 16, 0, "ssm_conv_copy len must be a multiple of 16");
            }
            let mut p_src = base_dev + SSM_SRC_OFF as u64;
            let mut p_dst = base_dev + SSM_DST_OFF as u64;
            let mut p_len = base_dev + SSM_LEN_OFF as u64;
            let mut n_reg = reg_idx as i32;
            let mut bpr = 4i32;
            // SAFETY: Kernel arguments match `ssm_conv_copy_all_layers_sm120` (5 args).
            unsafe {
                let mut args: [*mut c_void; 5] = [
                    (&mut p_src as *mut u64).cast(),
                    (&mut p_dst as *mut u64).cast(),
                    (&mut p_len as *mut u64).cast(),
                    (&mut n_reg as *mut i32).cast(),
                    (&mut bpr as *mut i32).cast(),
                ];
                ssm_fn.launch(
                    ((reg_idx as u32) * (bpr as u32), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }
        if let Some(ref ev) = self.kv_transfer_done {
            // SAFETY: `stream` is `self.backend.raw_stream()`.
            unsafe { ev.record_on_raw(stream)? };
        }
        self.kv_transfer_in_flight = true;
        Ok(true)
    }

    /// Moves the single-stream state a prefill just produced into `slot` using 1-launch GPU
    /// page-scatter (`kv_fp8_scatter_gather_all_layers_sm120` + `ssm_conv_copy_all_layers_sm120`),
    /// falling back to `cuMemcpyDtoDAsync` only if the cubin predates those kernels.
    pub(in crate::gpu_engine) fn copy_prefill_state_to_slot(
        &mut self,
        pool: &mut ConcurrentGpuPool,
        slot: usize,
        page_table: &[u32],
        len: usize,
        shared_rows: usize,
    ) -> Result<()> {
        pool.ensure_slot_state_mapped(slot + 1)?;
        if let Some(&max_page) = page_table.iter().max() {
            pool.ensure_kv_pages_mapped(max_page as usize + 1)?;
        }
        let copies = kv_page_copy_plan_after_shared(page_table, len, shared_rows);
        if self.try_launch_kv_ssm_transfer_fused(pool, slot, &copies, 0)? {
            return Ok(());
        }
        let stream = self.backend.raw_stream();
        let kv_row = qwen4_core::NUM_KV_HEADS * qwen4_core::FULL_HEAD_DIM;
        let scale_row = qwen4_core::NUM_KV_HEADS * 4;
        let mut full_idx = 0usize;
        for (l, layer) in self.layers.iter().enumerate() {
            match &layer.attn {
                AttnGpu::Full(fa) => {
                    let (Some(ks), Some(vs)) = (fa.k_scales.as_ref(), fa.v_scales.as_ref())
                    else {
                        bail!("continuous batching requires an FP8 KV cache");
                    };
                    let dst = &pool.kv_layers[full_idx];
                    for c in &copies {
                        for (src, dst, row_bytes) in [
                            (fa.k_cache.device_ptr(), dst.k_pages.device_ptr(), kv_row),
                            (fa.v_cache.device_ptr(), dst.v_pages.device_ptr(), kv_row),
                            (ks.device_ptr(), dst.k_scales.device_ptr(), scale_row),
                            (vs.device_ptr(), dst.v_scales.device_ptr(), scale_row),
                        ] {
                            self.mem_ops.memcpy_dtod_async(
                                dst + (c.dst_row * row_bytes) as u64,
                                src + (c.src_row * row_bytes) as u64,
                                c.rows * row_bytes,
                                stream,
                            )?;
                        }
                    }
                    full_idx += 1;
                }
                AttnGpu::Linear(la) => {
                    let lin = self.linear_layer_indices[l]
                        .ok_or_else(|| anyhow!("layer {l} has no linear-state index"))?;
                    self.mem_ops.memcpy_dtod_async(
                        pool.slot_ssm_ptr(slot, lin),
                        la.ssm_ptr(self.active_ssm_bank),
                        CONCURRENT_SSM_LAYER_BYTES,
                        stream,
                    )?;
                    self.mem_ops.memcpy_dtod_async(
                        pool.slot_conv_ptr(slot, lin),
                        la.conv_state.device_ptr(),
                        CONCURRENT_CONV_LAYER_BYTES,
                        stream,
                    )?;
                }
            }
        }
        if let Some(ref ple) = self.ple_layer1 {
            self.mem_ops.memcpy_dtod_async(
                pool.slot_ple_ptr(slot),
                ple.conv_state.device_ptr(),
                CONCURRENT_PLE_CONV_BYTES,
                stream,
            )?;
        }
        Ok(())
    }

    /// Hands a freshly prefilled `slot` to the concurrent speculative pool (no-op without
    /// one or for `slot >= spec_slots`): DtoD-copies the single-stream DFlash2 ring into the
    /// slot's ring with its coverage, resets the slot to SSM bank 0 and registers the last
    /// 256 prompt tokens in the shortlist appendix. (The slot's seeded suffix matcher lives in
    /// its [`SlotDraftState`].)
    /// The verify conv history needs no seeding: the GDN and PLE verify kernels write each
    /// slot's live conv taps into history rows `0..3` / `0..9` before the rollback reads
    /// them. Stream-ordered after [`Self::copy_prefill_state_to_slot`].
    pub(in crate::gpu_engine) fn handoff_prefill_to_spec(
        &self,
        pool: &mut ConcurrentGpuPool,
        slot: usize,
        prompt_tokens: &[i32],
    ) -> Result<()> {
        let Some(spec) = pool.spec.as_mut().filter(|s| slot < s.spec_slots) else {
            return Ok(());
        };
        spec.ensure_slots_mapped(slot + 1)?;
        let stream = self.backend.raw_stream();
        match self.dflash2.as_ref() {
            Some(d) => {
                if d.ring.bytes() != CONCURRENT_SPEC_RING_BYTES {
                    bail!(
                        "DFlash2 ring is {} bytes, the concurrent spec pool expects {}",
                        d.ring.bytes(),
                        CONCURRENT_SPEC_RING_BYTES
                    );
                }
                self.mem_ops.memcpy_dtod_async(
                    spec.ring_ptr(slot),
                    d.ring.device_ptr(),
                    CONCURRENT_SPEC_RING_BYTES,
                    stream,
                )?;
                spec.dflash2_coverage[slot] = d.coverage;
            }
            None => spec.dflash2_coverage[slot].reset(),
        }
        spec.ssm_bank[slot] = 0;
        spec.rng[slot] = None;
        // Last, so a failed handoff (never paired with `release_slot`) leaves no prompt
        // tokens behind in the appendix.
        let recent = &prompt_tokens
            [prompt_tokens.len().saturating_sub(CONCURRENT_SPEC_PROMPT_SHORTLIST_TOKENS)..];
        spec.shortlist_appendix.register_slot(slot, recent);
        if let Err(err) = spec.upload_shortlist_appendix(&self.mem_ops, stream) {
            spec.shortlist_appendix.release_slot(slot);
            return Err(err);
        }
        Ok(())
    }

    /// Parks an in-flight background prefill's `0..prefilled_rows` single-stream state into
    /// its reserved slot so an arriving Interactive request can prefill immediately.
    pub(in crate::gpu_engine) fn park_bg_prefill_to_slot(
        &mut self,
        pool: &mut ConcurrentGpuPool,
        slot: usize,
        page_table: &[u32],
        prefilled_rows: usize,
        shared_prefix_rows: usize,
    ) -> Result<()> {
        self.copy_prefill_state_to_slot(
            pool,
            slot,
            page_table,
            prefilled_rows,
            shared_prefix_rows,
        )?;
        if let (Some(spec), Some(d)) = (
            pool.spec.as_mut().filter(|s| slot < s.spec_slots),
            self.dflash2.as_ref(),
        ) && d.ring.bytes() == CONCURRENT_SPEC_RING_BYTES
        {
            self.mem_ops.memcpy_dtod_async(
                spec.ring_ptr(slot),
                d.ring.device_ptr(),
                CONCURRENT_SPEC_RING_BYTES,
                self.backend.raw_stream(),
            )?;
            spec.dflash2_coverage[slot] = d.coverage;
        }
        Ok(())
    }

    /// Restores a parked background prefill's `0..prefilled_rows` state from its slot back to
    /// the single-stream buffers so chunked prefill can resume seamlessly.
    pub(in crate::gpu_engine) fn resume_bg_prefill_from_slot(
        &mut self,
        pool: &ConcurrentGpuPool,
        slot: usize,
        page_table: &[u32],
        prefilled_rows: usize,
    ) -> Result<()> {
        self.copy_slot_state_to_single_stream(pool, slot, page_table, prefilled_rows)?;
        self.cur_pos = prefilled_rows as i32;
        // The intervening request overwrote the single-stream QSA indexer raw_k/pooled_k
        // buffers; invalidate QSA so resumed prefill chunks never score stale indexer keys.
        self.invalidate_qsa();
        self.mtp_kv_valid_len = 0;
        if let Some(ref cur) = self.bg_prefill
            && cur.slot == slot
        {
            self.next_rope_pos = cur.next_rope_pos;
        }
        self.active_ssm_bank = 0;
        self.vram_state_clean_key = None;
        self.live_single_prefix = None;
        self.vram_kv_prefix_sig = None;
        if let (Some(spec), Some(d)) = (
            pool.spec.as_ref().filter(|s| slot < s.spec_slots),
            self.dflash2.as_mut(),
        ) && d.ring.bytes() == CONCURRENT_SPEC_RING_BYTES
        {
            self.mem_ops.memcpy_dtod_async(
                d.ring.device_ptr(),
                spec.ring_ptr(slot),
                CONCURRENT_SPEC_RING_BYTES,
                self.backend.raw_stream(),
            )?;
            d.coverage = spec.dflash2_coverage[slot];
        }
        Ok(())
    }

    /// Advances a text-only background prompt's prefill by at most `chunk_limit` tokens on the
    /// single-stream buffers, returning `Ok(None)` when more chunks remain or
    /// `Ok(Some((tok0, summary)))` on the final chunk.
    pub(in crate::gpu_engine) fn step_bg_prefill_chunk(
        &mut self,
        slot: usize,
        input: &GenerateInput,
        ext: &GenerateRequestExt,
        expected_cursor: usize,
        chunk_limit: usize,
        force_dflash2_prefill: bool,
    ) -> Result<Option<(Option<i32>, GenerateSummary)>> {
        let prompt_len = input.prompt_tokens.len();
        if prompt_len == 0 || prompt_len > self.config.max_seq_len {
            bail!(
                "prompt length {prompt_len} out of bounds (max {})",
                self.config.max_seq_len
            );
        }
        self.backend.make_current()?;
        let engram_rt = self.ssd_engram.clone();
        let _engram_pause = WarmupPauseGuard::new(move |paused| {
            if let Some(rt) = &engram_rt {
                rt.pause_warmup(paused);
            }
        });
        let session = session_prefix_for(input, ext);
        let now_inst = Instant::now();
        let static_prefix_policy = super::resolve_static_prefix_policy(ext);

        // First chunk initializes single-stream state (including ViT vision embeddings + L1 / L2 / static system prefix restore).
        if expected_cursor == 0 || self.bg_prefill.as_ref().is_none_or(|c| c.slot != slot) {
            self.bg_prefill = None;
            let t_start = now_inst;
            let mut prefill_breakdown = PrefillBreakdown::default();
            let vision_policy = VisionCachePolicy::for_request(ext);
            let vision_claim = vision_policy.fenced_device_claim(&self.run_fence, t_start);
            self.release_stale_device_images();
            let vision_keys = request_vision_keys(input, ext, &vision_policy);
            let mut mm_embeds_ptr = 0u64;
            let mut mm_slots_all: Vec<i32> = Vec::new();
            let mut mm_pinned_guards: Vec<super::VisionDevBuf> = Vec::new();
            let mut vision_cache_hits = 0usize;
            if !input.images.is_empty() {
                let _ = self.inject_l3_vision_embeddings(
                    input,
                    ext,
                    (&vision_policy, &vision_keys, vision_claim.as_ref()),
                )?;
                vision_cache_hits = input
                    .images
                    .iter()
                    .zip(&vision_keys)
                    .filter(|(img, key)| self.vision_cache.contains(key, img.grid_thw, t_start))
                    .count();
                let (ptr, slots_vec, guards, vis_us) =
                    self.prepare_prompt_vision_embeddings(input, ext, &vision_keys, true)?;
                mm_embeds_ptr = ptr;
                mm_slots_all = slots_vec;
                mm_pinned_guards = guards;
                prefill_breakdown.vision_us = vis_us;
            }
            // Concurrent prefill/decode uses DFlash2 (never MTP), so snapshots without MTP KV
            // are always valid here.
            let mtp_active = false;
            let ple_active = self.ple_layer1.is_some();
            let compat_ctx = SnapshotCompatCtx {
                prompt_len,
                kv_dtype: self.kv_cache_dtype,
                mtp_active,
                ple_active,
                mm_slots: &mm_slots_all,
                pos_t: &input.pos_t,
                pos_h: &input.pos_h,
                pos_w: &input.pos_w,
                weights_fingerprint: self.weights_fingerprint,
            };
            let matched_state = if let Some(ref mut bank) = self.tool_state_bank {
                let tool_id = input.tool_hint.as_ref().map(|h| h.tool.as_tool_id());
                let release = input.tool_hint.as_ref().map(|h| h.release.as_str());
                bank.resolve_for_request(tool_id, release, &input.prompt_tokens)
                    .filter(|st| snapshot_is_compatible(st.header(), &compat_ctx))
            } else {
                None
            };
            let session_state = session
                .as_ref()
                .and_then(|sp| self.lookup_session_state(sp, &input.prompt_tokens, &compat_ctx));
            let static_prefix_depth = static_prefix_policy.and_then(|_| {
                let role = self.tokenizer.tokenize_segment("system", false);
                auto_system_prefix_tokens(&input.prompt_tokens, &role)
            });
            let static_prefix_state = match (static_prefix_policy, static_prefix_depth) {
                (Some((tenant_id, _, _)), Some(d)) => self
                    .static_prefix_cache
                    .lookup_prefix(tenant_id, &input.prompt_tokens, d, now_inst)
                    .cloned()
                    .filter(|st| snapshot_is_compatible(st.header(), &compat_ctx)),
                _ => None,
            };
            let radix_prefix_state = static_prefix_policy.and_then(|(tenant_id, _, _)| {
                self.unified_radix_cache
                    .lookup_longest(tenant_id, &input.prompt_tokens, now_inst)
                    .map(|hit| Arc::clone(hit.ssm_slot_data))
                    .filter(|st| snapshot_is_compatible(st.header(), &compat_ctx))
            });
            let draft_prefix_state = static_prefix_policy.and_then(|(tenant_id, _, _)| {
                self.draft_resident_pool
                    .lookup_longest_for_tenant(tenant_id, &input.prompt_tokens, now_inst)
                    .map(|(_, st)| Arc::clone(st))
                    .filter(|st| snapshot_is_compatible(st.header(), &compat_ctx))
            });
            let best_static_or_radix = [static_prefix_state, radix_prefix_state, draft_prefix_state]
                .into_iter()
                .flatten()
                .max_by_key(|st| st.header().prompt_token_len);
            let source = select_prefix_source(
                matched_state.as_ref().map(|st| st.header().prompt_token_len),
                session_state.as_ref().map(|st| st.header().prompt_token_len),
                prompt_len,
            );
            let source_depth = match source {
                PrefixSource::None => 0,
                PrefixSource::ToolBank(d) | PrefixSource::Session(d) => d,
            };
            let use_static_prefix = best_static_or_radix
                .as_ref()
                .is_some_and(|st| st.header().prompt_token_len > source_depth);
            let mut state_restore_ms = 0.0f64;
            let mut prefix_reused_tokens = 0usize;
            let mut session_cache_reused_tokens = 0usize;
            // Ring identity of the checkpoint the prefix came from.
            let mut ring_id: Option<Dflash2RingId> = None;
            let start = if use_static_prefix
                && let Some(state) = best_static_or_radix
            {
                let depth = state.header().prompt_token_len;
                let t_rest = Instant::now();
                match self.restore_session_state(&state) {
                    Ok(()) => {
                        let rest_us = t_rest.elapsed().as_micros() as u64;
                        state_restore_ms = rest_us as f64 / 1000.0;
                        prefill_breakdown.restore_us = rest_us;
                        prefix_reused_tokens = depth;
                        self.static_prefix_hits += 1;
                        ring_id = static_prefix_policy.map(|(tenant_id, _, _)| {
                            dflash2_static_prefix_ring_id(tenant_id, &input.prompt_tokens[..depth])
                        });
                        depth
                    }
                    Err(_) => {
                        self.reset_request_state()?;
                        0
                    }
                }
            } else if let (PrefixSource::Session(depth), Some(state)) = (source, session_state) {
                let t_rest = Instant::now();
                match self.restore_session_state(&state) {
                    Ok(()) => {
                        let rest_us = t_rest.elapsed().as_micros() as u64;
                        state_restore_ms = rest_us as f64 / 1000.0;
                        prefill_breakdown.restore_us = rest_us;
                        session_cache_reused_tokens = depth;
                        ring_id = session.as_ref().and_then(|sp| {
                            dflash2_session_ring_id(
                                sp.contract.as_ref(),
                                &input.prompt_tokens[..depth],
                                &sp.image_hashes,
                                &sp.mrope,
                            )
                        });
                        depth
                    }
                    Err(_) => {
                        self.reset_request_state()?;
                        0
                    }
                }
            } else if let (PrefixSource::ToolBank(_), Some(state)) = (source, matched_state) {
                let slen = state.header().prompt_token_len;
                let t_rest = Instant::now();
                match self.restore_tool_state(&state) {
                    Ok(()) => {
                        let rest_us = t_rest.elapsed().as_micros() as u64;
                        state_restore_ms = rest_us as f64 / 1000.0;
                        prefill_breakdown.restore_us = rest_us;
                        prefix_reused_tokens = slen;
                        ring_id = Some(dflash2_tool_bank_ring_id(&input.prompt_tokens[..slen]));
                        slen
                    }
                    Err(_) => {
                        self.reset_request_state()?;
                        0
                    }
                }
            } else {
                self.reset_request_state()?;
                0
            };
            self.vram_state_clean_key = None;
            self.live_single_prefix = None;
        self.live_single_prefix = None;
            let need_dflash2_prefill =
                should_run_speculative_prefill(input.max_tokens) || force_dflash2_prefill;
            if need_dflash2_prefill {
                self.dflash2_begin_request(ring_id.as_ref())?;
            } else if let Some(ref mut d) = self.dflash2 {
                d.coverage.reset();
            }
            let bg_next_rope_pos = mrope_next_pos(&input.pos_t, &input.pos_h, &input.pos_w);
            self.next_rope_pos = bg_next_rope_pos;
            let checkpoint_split = if ext.contract.is_none() && chunk_limit == 0 {
                // Wave 9B: Concurrent generic mixed prefill (Bursty / Soak) skips synchronous
                // pre-tok0 L2 checkpoint splits so the final tail chunk fuses directly onto
                // active decode with zero 185 ms stall (single-stream Multi-Turn & explicit
                // contract sessions keep full checkpoint splits!).
                None
            } else {
                session
                    .as_ref()
                    .filter(|sp| sp.save)
                    .and_then(|_| safe_session_checkpoint_depth(&input.prompt_tokens))
                    .filter(|&d| d > start)
            };
            let static_prefix_split = match (static_prefix_policy, static_prefix_depth) {
                (Some((tenant_id, _, true)), Some(d))
                    if d > start
                        && d < prompt_len
                        && !self.static_prefix_cache.contains(
                            tenant_id,
                            &input.prompt_tokens[..d],
                            now_inst,
                        ) =>
                {
                    Some(d)
                }
                _ => None,
            };
            let req_seed = if input.sampling.seed != 0 {
                input.sampling.seed
            } else {
                fresh_entropy_seed()
            };
            self.bg_prefill = Some(BgPrefillCursor {
                slot,
                start,
                prompt_len,
                next_rope_pos: bg_next_rope_pos,
                prefix_reused_tokens,
                session_cache_reused_tokens,
                state_restore_ms,
                prefill_breakdown,
                t_start,
                t_prefill_us: 0,
                need_dflash2_prefill,
                static_prefix_split,
                checkpoint_split,
                req_seed,
                gpu_rng_step: 0,
                mm_embeds_ptr,
                mm_slots_all,
                _mm_pinned_guards: mm_pinned_guards,
                vision_policy,
                vision_keys,
                vision_cache_hits,
            });
        }

        if chunk_limit == 0
            && self
                .bg_prefill
                .as_ref()
                .is_some_and(|c| c.start < c.prompt_len)
        {
            return Ok(None);
        }
        let mut cur = self
            .bg_prefill
            .take()
            .ok_or_else(|| anyhow!("missing background prefill cursor"))?;
        self.ecu_supervisor
            .set_workload_regime(crate::adaptive_ecu::WorkloadRegime::ComputePrefill);
        let power_temp_c = self.ecu_supervisor.snapshot().temp_c;
        let eff_chunk = self
            .ecu_supervisor
            .power_policy()
            .prefill_chunk_cap(chunk_limit.clamp(1, self.max_prefill_chunk), power_temp_c)
            .max(1);
        let end = (cur.start + eff_chunk)
            .min(cur.prompt_len)
            .min(cur.checkpoint_split.unwrap_or(usize::MAX))
            .min(cur.static_prefix_split.unwrap_or(usize::MAX));
        let b = end - cur.start;
        let is_last = end == cur.prompt_len;

        let single_has_grammar = input.json_schema.is_some();
        let use_fused_topk = self.can_use_fused_nvfp4_lmhead_topk();
        let decode_out_mode = if single_has_grammar {
            DecodeOutputMode::LogitsOnly
        } else {
            select_decode_output_mode(
                &input.sampling,
                self.kernels.supports_gpu_argmax(),
                use_fused_topk,
            )
        };
        let prefill_tok0_uses_gpu_topk =
            decode_out_mode != DecodeOutputMode::LogitsOnly && use_fused_topk;

        let last_lm_mode = if !is_last {
            LmHeadMode::Skip
        } else if prefill_tok0_uses_gpu_topk {
            self.upload_gpu_sample_ctrl(0, &input.sampling, cur.req_seed, cur.gpu_rng_step)?;
            cur.gpu_rng_step = cur.gpu_rng_step.wrapping_add(1);
            LmHeadMode::LastTokenGpuTopK {
                top_k: if gpu_sampling_is_greedy(&input.sampling) {
                    1
                } else {
                    LMHEAD_TOPK_MAX_K as i32
                },
            }
        } else {
            LmHeadMode::LastToken
        };

        let stream = self.backend.raw_stream();
        let t_chunk = Instant::now();
        let ev_chunk_start = self.mem_ops.create_timing_event().ok();
        let ev_chunk_end = self.mem_ops.create_timing_event().ok();
        if let Some(ev) = ev_chunk_start {
            let _ = self.mem_ops.record_event(ev, stream);
        }
        {
            let _nvtx = crate::nvtx::range(c"prefill_chunk");
            let chunk_mm_slots = (!cur.mm_slots_all.is_empty()).then(|| &cur.mm_slots_all[cur.start..end]);
            self.dispatch_40_layers(&ForwardStep {
                tokens: &input.prompt_tokens[cur.start..end],
                pos_t: &input.pos_t[cur.start..end],
                pos_h: &input.pos_h[cur.start..end],
                pos_w: &input.pos_w[cur.start..end],
                mm_embeds_ptr: cur.mm_embeds_ptr,
                mm_slots: chunk_mm_slots,
                engram_history: &input.prompt_tokens[..end],
                engram_prefix_len: cur.start,
                start_pos: cur.start as i32,
                lm_head_mode: last_lm_mode,
                record_ckpts: false,
            })?;
        }
        if let Some(ev) = ev_chunk_end {
            let _ = self.mem_ops.record_event(ev, stream);
        }
        if cur.need_dflash2_prefill {
            self.dflash2_ingest_forward(cur.start, b, cur.prompt_len)?;
        }
        if cur.static_prefix_split == Some(end)
            && let Some((tenant_id, ttl_secs, true)) = static_prefix_policy
        {
            cur.static_prefix_split = None;
            let full_rope_pos = cur.next_rope_pos;
            self.next_rope_pos =
                mrope_next_pos(&input.pos_t[..end], &input.pos_h[..end], &input.pos_w[..end]);
            self.save_static_prefix_state(ext, tenant_id, &input.prompt_tokens[..end], ttl_secs);
            self.next_rope_pos = full_rope_pos;
        }
        if cur.checkpoint_split == Some(end)
            && let Some(ref sp) = session
        {
            cur.checkpoint_split = None;
            let full_rope_pos = cur.next_rope_pos;
            self.next_rope_pos =
                mrope_next_pos(&input.pos_t[..end], &input.pos_h[..end], &input.pos_w[..end]);
            self.save_session_state(sp, &input.prompt_tokens[..end]);
            self.next_rope_pos = full_rope_pos;
        }
        let chunk_cpu_us = t_chunk.elapsed().as_micros() as u64;
        cur.t_prefill_us += chunk_cpu_us;
        cur.start = end;
        self.cur_pos = end as i32;
        self.next_rope_pos = cur.next_rope_pos;

        if !is_last {
            if let Some(ev) = ev_chunk_start {
                self.mem_ops.destroy_event(ev);
            }
            if let Some(ev) = ev_chunk_end {
                self.mem_ops.destroy_event(ev);
            }
            self.bg_prefill = Some(cur);
            return Ok(None);
        }

        let t_tok0 = Instant::now();
        let mut sampler = TokenSampler::new(input.sampling.seed);
        let tok0 = if prefill_tok0_uses_gpu_topk {
            let out_ptr = self.scratch.argmax_out_ids.device_ptr();
            self.sync_and_read_i32_ids(out_ptr, 1)?[0]
        } else if decode_out_mode == DecodeOutputMode::GpuGreedyTop1 {
            let ctx = self.dense_ctx();
            let out_ptr = self.scratch.argmax_out_ids.device_ptr();
            dispatch_gpu_argmax(&ctx, &self.scratch, out_ptr, 1)?;
            self.sync_and_read_i32_ids(out_ptr, 1)?[0]
        } else {
            self.sync_and_read_logits(1)?;
            if let Some(ref schema) = input.json_schema {
                let gram = self.new_grammar_state(schema, ext, &input.prompt_tokens);
                super::mask_host_logits(&gram, &self.grammar_vocab, &mut self.host_logits[..VOCAB_SIZE]);
            }
            sampler.sample(&self.host_logits[..VOCAB_SIZE], &input.sampling, &[])
        };
        if !input.images.is_empty() {
            if let Err(err) = self.store_new_vision_embeddings(
                input,
                ext,
                &cur.vision_policy,
                &cur.vision_keys,
            ) {
                warn!(error = %err, "chunked multimodal async vision L3 write-through failed");
            }
            self.vision_cache.drop_unclaimed();
            self.release_stale_device_images();
        }
        let drain_us = t_tok0.elapsed().as_micros() as u64;
        let last_chunk_gpu_us = match (ev_chunk_start, ev_chunk_end) {
            (Some(s), Some(e)) => self.mem_ops.event_elapsed_us(s, e),
            _ => None,
        };
        if let Some(ev) = ev_chunk_start {
            self.mem_ops.destroy_event(ev);
        }
        if let Some(ev) = ev_chunk_end {
            self.mem_ops.destroy_event(ev);
        }
        if let Some(gpu_us) = last_chunk_gpu_us {
            let extra_gpu_us = gpu_us.saturating_sub(chunk_cpu_us);
            cur.prefill_breakdown.prefill_us = cur.t_prefill_us.saturating_add(extra_gpu_us);
            cur.prefill_breakdown.tok0_us = drain_us.saturating_sub(extra_gpu_us);
        } else {
            cur.prefill_breakdown.prefill_us = cur.t_prefill_us;
            cur.prefill_breakdown.tok0_us = drain_us;
        }
        let ttft_ms = cur.t_start.elapsed().as_secs_f64() * 1000.0;
        let is_eos = tok0 == ENDOFTEXT_ID || tok0 == IM_END_ID;
        let tok0_opt = (!is_eos).then_some(tok0);
        let decode_stats = DecodeStats {
            prefill_breakdown: cur.prefill_breakdown,
            ..DecodeStats::default()
        };
        let summary = GenerateSummary {
            prompt_tokens: prompt_len,
            completion_tokens: usize::from(tok0_opt.is_some()),
            finish_reason: if is_eos { "stop" } else { "length" },
            ttft_ms,
            state_restore_ms: cur.state_restore_ms,
            prefix_reused_tokens: cur.prefix_reused_tokens,
            vision_cache_hits: cur.vision_cache_hits,
            session_cache_reused_tokens: cur.session_cache_reused_tokens,
            decode_stats,
            ..GenerateSummary::default()
        };
        Ok(Some((tok0_opt, summary)))
    }

    /// Exact inverse of [`Self::copy_prefill_state_to_slot`]: 1-launch GPU page-gather +
    /// 1-launch SSM/conv/PLE copy from paged concurrent `slot` back into contiguous
    /// single-stream buffers (SSM bank 0).
    pub(in crate::gpu_engine) fn copy_slot_state_to_single_stream(
        &mut self,
        pool: &ConcurrentGpuPool,
        slot: usize,
        page_table: &[u32],
        len: usize,
    ) -> Result<()> {
        self.ensure_single_stream_kv_mapped(len)?;
        let copies = kv_page_copy_plan(page_table, len);
        if self.try_launch_kv_ssm_transfer_fused(pool, slot, &copies, 1)? {
            return Ok(());
        }
        let stream = self.backend.raw_stream();
        let kv_row = qwen4_core::NUM_KV_HEADS * qwen4_core::FULL_HEAD_DIM;
        let scale_row = qwen4_core::NUM_KV_HEADS * 4;
        let mut full_idx = 0usize;
        for (l, layer) in self.layers.iter().enumerate() {
            match &layer.attn {
                AttnGpu::Full(fa) => {
                    let (Some(ks), Some(vs)) = (fa.k_scales.as_ref(), fa.v_scales.as_ref())
                    else {
                        bail!("continuous batching requires an FP8 KV cache");
                    };
                    let src_layer = &pool.kv_layers[full_idx];
                    for c in &copies {
                        for (dst, src, row_bytes) in [
                            (fa.k_cache.device_ptr(), src_layer.k_pages.device_ptr(), kv_row),
                            (fa.v_cache.device_ptr(), src_layer.v_pages.device_ptr(), kv_row),
                            (ks.device_ptr(), src_layer.k_scales.device_ptr(), scale_row),
                            (vs.device_ptr(), src_layer.v_scales.device_ptr(), scale_row),
                        ] {
                            self.mem_ops.memcpy_dtod_async(
                                dst + (c.src_row * row_bytes) as u64,
                                src + (c.dst_row * row_bytes) as u64,
                                c.rows * row_bytes,
                                stream,
                            )?;
                        }
                    }
                    full_idx += 1;
                }
                AttnGpu::Linear(la) => {
                    let lin = self.linear_layer_indices[l]
                        .ok_or_else(|| anyhow!("layer {l} has no linear-state index"))?;
                    self.mem_ops.memcpy_dtod_async(
                        la.ssm_ptr(0),
                        pool.slot_ssm_bank_ptrs(slot, lin).0,
                        CONCURRENT_SSM_LAYER_BYTES,
                        stream,
                    )?;
                    self.mem_ops.memcpy_dtod_async(
                        la.conv_state.device_ptr(),
                        pool.slot_conv_ptr(slot, lin),
                        CONCURRENT_CONV_LAYER_BYTES,
                        stream,
                    )?;
                }
            }
        }
        if let Some(ref ple) = self.ple_layer1 {
            self.mem_ops.memcpy_dtod_async(
                ple.conv_state.device_ptr(),
                pool.slot_ple_ptr(slot),
                CONCURRENT_PLE_CONV_BYTES,
                stream,
            )?;
        }
        Ok(())
    }

    /// Unified ragged mixed prefill + decode forward pass: runs `[C decode rows | P prefill rows]`
    /// through ONE 40-layer pass, sharing all 35B dense/MoE weights while dispatching multi-slot
    /// paged decode ops for rows `0..C` and single-stream prefill ops for rows `C..C+P`.
    /// Returns `None` on chunk 0 (not yet initialized), the final chunk, or checkpoint split
    /// boundaries so standalone `step_bg_prefill_chunk` handles state handoff cleanly.
    /// Item 6C: Batched front-door short-prompt prefill (`2 <= N <= 8`, `<= 512` tok/prompt,
    /// total `<= 2048` tokens). Runs ONE 40-layer forward pass sharing all dense/HC/QKV/MoE
    /// weight reads while isolating per-prompt PLE, GDN, causal full-attention KV pages,
    /// grammar-masked `tok0` sampling, and DFlash2 rings.
    pub(in crate::gpu_engine) fn prefill_slots_batched_cuda(
        &mut self,
        pool: &mut ConcurrentGpuPool,
        slots: &[(usize, Vec<u32>)],
        jobs: &[ConcurrentJob],
        samplers: &mut [Option<TokenSampler>],
        slot_grammars: &[Option<crate::json_grammar::JsonGrammarState>],
    ) -> Option<Result<Vec<SlotPrefillOutcome>>> {
        let n = slots.len();
        if !(2..=MAX_BATCHED_SHORT_PREFILL).contains(&n)
            || n != jobs.len()
            || self.kv_cache_dtype != KvCacheDType::FP8E4M3
            || !self.use_sm120
        {
            return None;
        }
        let lens: Vec<usize> = jobs.iter().map(|j| j.input.prompt_tokens.len()).collect();
        let (row_slices, total_b, last_rows) = batched_prefill_row_slices(&lens);
        if total_b == 0 || total_b > self.scratch.max_b {
            return None;
        }
        for ((_, pt), &len) in slots.iter().zip(&lens) {
            if len == 0 || len > MAX_BATCHED_SHORT_PROMPT_LEN || pt.len() > 32 {
                return None;
            }
        }

        let res: Result<Vec<SlotPrefillOutcome>> = (|| {
            let t0 = Instant::now();
            let stream = self.backend.raw_stream();
            self.release_single_stream_l2_persist();
            let mut max_page = 0u32;
            let mut max_slot = 0usize;
            for (s, pt) in slots {
                max_slot = max_slot.max(*s + 1);
                if let Some(&mp) = pt.iter().max() {
                    max_page = max_page.max(mp);
                }
            }
            if max_slot > 0 {
                pool.ensure_slot_state_mapped(max_slot)?;
            }
            if max_page > 0 || !slots[0].1.is_empty() {
                pool.ensure_kv_pages_mapped(max_page as usize + 1)?;
            }
            if let Some(spec) = pool.spec.as_mut() {
                for &(slot, _) in slots {
                    if slot < spec.spec_slots {
                        spec.ssm_bank[slot] = 0;
                        spec.deferred_gdn.clear_slot(slot);
                    }
                }
            }
            pool.row_slots.clear();

            // Zero each slot's bank-0 SSM, conv, and PLE conv states asynchronously.
            for &(slot, _) in slots {
                for lin in 0..CONCURRENT_GDN_LAYERS {
                    let ssm_ptr = pool.slot_ssm_bank_ptrs(slot, lin).0;
                    let conv_ptr = pool.slot_conv_ptr(slot, lin);
                    self.mem_ops
                        .memset_zero_async(ssm_ptr, CONCURRENT_SSM_LAYER_BYTES, stream)?;
                    self.mem_ops
                        .memset_zero_async(conv_ptr, CONCURRENT_CONV_LAYER_BYTES, stream)?;
                }
                if self.ple_layer1.is_some() {
                    self.mem_ops.memset_zero_async(
                        pool.slot_ple_ptr(slot),
                        CONCURRENT_PLE_CONV_BYTES,
                        stream,
                    )?;
                }
            }

            // Pack tokens, per-prompt 0..len_i positions, and isolated Engram n-gram windows.
            let mut toks = Vec::with_capacity(total_b);
            let mut pos_t = Vec::with_capacity(total_b);
            let mut pos_h = Vec::with_capacity(total_b);
            let mut pos_w = Vec::with_capacity(total_b);
            for job in jobs {
                let pt_slice = &job.input.prompt_tokens;
                toks.extend_from_slice(pt_slice);
                if job.input.pos_t.len() == pt_slice.len() {
                    pos_t.extend_from_slice(&job.input.pos_t);
                    pos_h.extend_from_slice(&job.input.pos_h);
                    pos_w.extend_from_slice(&job.input.pos_w);
                } else {
                    for p in 0..pt_slice.len() as i32 {
                        pos_t.push(p);
                        pos_h.push(p);
                        pos_w.push(p);
                    }
                }
            }
            self.mem_ops.memcpy_htod_async(
                self.scratch.token_ids.device_ptr(),
                i32_slice_as_bytes(&toks),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_t.device_ptr(),
                i32_slice_as_bytes(&pos_t),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_h.device_ptr(),
                i32_slice_as_bytes(&pos_h),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_w.device_ptr(),
                i32_slice_as_bytes(&pos_w),
                stream,
            )?;

            let ple_active = self.ssd_engram.is_some() && self.ple_layer1.is_some();
            if ple_active {
                let mut histories: Vec<&[i32]> = Vec::with_capacity(total_b);
                for job in jobs {
                    let p = &job.input.prompt_tokens;
                    for t in 0..p.len() {
                        histories.push(&p[..t + 1]);
                    }
                }
                if let Some(ref rt) = self.ssd_engram {
                    let (prefetch, _) = self.engram_lookup_io(histories.len());
                    prefetch_engram_rows(rt, prefetch, &histories);
                }
                self.upload_engram_rows(&histories)?;
            }

            // 1. Unified embedding over all `B_tot` tokens.
            let mut p_emb = self.embed_tokens.device_ptr();
            let mut p_tok = self.scratch.token_ids.device_ptr();
            let mut p_hc = self.scratch.hc_streams.device_ptr();
            let mut b_arg = total_b as i32;
            // SAFETY: Kernel arguments match `embed_tokens_to_hc4` (4 args).
            unsafe {
                let mut args = kernel_args![p_emb, p_tok, p_hc, b_arg];
                self.kernels.embed_tokens_to_hc4.launch(
                    (total_b as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }

            let mut attn_slices = [BatchedPrefillAttnSlice::default(); MAX_BATCHED_SHORT_PREFILL];
            for (i, (&(off, len), (_, pt))) in row_slices.iter().zip(slots).enumerate() {
                let mut pt_arr = [0u32; 32];
                pt_arr[..pt.len()].copy_from_slice(pt);
                attn_slices[i] = BatchedPrefillAttnSlice {
                    row_offset: off,
                    len,
                    num_pages: pt.len(),
                    page_table: pt_arr,
                };
            }

            // 2. Unified 40-layer forward pass sharing 100% of dense/HC/QKV/MoE weights!
            let base_ctx = self.dense_ctx();
            let enter_bf16_hc = should_enter_v34_bf16_hc_after_layer0(
                self.use_sm120,
                total_b as i32,
                self.kernels.has_v34_bf16_hc_prefill(),
                false,
                self.layers.len() > 1,
                self.layers.len() > 1
                    && hc_wide_v29_ok(&base_ctx, &self.layers[1].attn_hc, total_b as i32),
            );
            let mut hc_state = HcPingPongState::primary();
            let mut full_idx = 0usize;
            let mut lin_idx = 0usize;
            for l in 0..self.layers.len() {
                if l == 1
                    && ple_active
                    && let Some(ref ple) = self.ple_layer1
                {
                    launch_ple_projections(&base_ctx, ple, &self.scratch, total_b as i32)?;
                    for (&(off, len), &(slot, _)) in row_slices.iter().zip(slots) {
                        self.mem_ops.memset_zero_async(
                            ple.conv_state.device_ptr(),
                            CONCURRENT_PLE_CONV_BYTES,
                            stream,
                        )?;
                        dispatch_ple_engram_conv_offset(
                            &base_ctx,
                            ple,
                            &self.scratch,
                            off,
                            len as i32,
                        )?;
                        self.mem_ops.memcpy_dtod_async(
                            pool.slot_ple_ptr(slot),
                            ple.conv_state.device_ptr(),
                            CONCURRENT_PLE_CONV_BYTES,
                            stream,
                        )?;
                    }
                }
                if l == 1 && enter_bf16_hc && !hc_state.next_norm_down_done {
                    launch_enter_bf16_hc_prefill(
                        &base_ctx,
                        &self.layers[1].attn_hc,
                        &self.scratch,
                        total_b as i32,
                        &mut hc_state,
                    )?;
                }
                let multi = match &self.layers[l].attn {
                    AttnGpu::Linear(_) => {
                        let mut gdn_slices = [BatchedPrefillGdnSlice::default(); MAX_BATCHED_SHORT_PREFILL];
                        for (i, (&(off, len), &(slot, _))) in row_slices.iter().zip(slots).enumerate() {
                            gdn_slices[i] = BatchedPrefillGdnSlice {
                                row_offset: off,
                                len,
                                ssm_ptr: pool.slot_ssm_bank_ptrs(slot, lin_idx).0,
                                conv_ptr: pool.slot_conv_ptr(slot, lin_idx),
                            };
                        }
                        lin_idx += 1;
                        MultiSlotLayer::BatchedPrefillGdn {
                            decode_c: 0,
                            ssm_ptr_table: 0,
                            conv_ptr_table: 0,
                            conv_tickets: 0,
                            count: n,
                            slices: gdn_slices,
                        }
                    }
                    AttnGpu::Full(_) => {
                        let kv = &pool.kv_layers[full_idx];
                        full_idx += 1;
                        MultiSlotLayer::BatchedPrefillAttn {
                            decode_c: 0,
                            k_pages: kv.k_pages.device_ptr(),
                            v_pages: kv.v_pages.device_ptr(),
                            k_scales: kv.k_scales.device_ptr(),
                            v_scales: kv.v_scales.device_ptr(),
                            page_tables: 0,
                            seq_lens: 0,
                            max_pages_per_seq: 0,
                            count: n,
                            slices: attn_slices,
                        }
                    }
                };
                let next_hc = if l == 0 && (ple_active || enter_bf16_hc) {
                    None
                } else if l + 1 < self.layers.len() {
                    Some(&self.layers[l + 1].attn_hc)
                } else {
                    None
                };
                let ctx = DenseCtx {
                    multi_slot: Some(multi),
                    ..base_ctx
                };
                dispatch_layer(
                    &ctx,
                    &self.layers[l],
                    next_hc,
                    &self.scratch,
                    (total_b as i32, 0),
                    None,
                    &mut hc_state,
                )?;
            }

            // 3. Gather each prompt's last row `off_i + len_i - 1` into rows `0..N`, run
            //    `final_hc` on those `N` rows, and sample `tok0` in ONE batched `lm_head`!
            let hc_base = self.scratch.hc_streams_ptr(hc_state.streams);
            for (i, &last_r) in last_rows.iter().enumerate() {
                if last_r != i {
                    self.mem_ops.memcpy_dtod_async(
                        hc_base + (i * HC_STREAM_BYTES) as u64,
                        hc_base + (last_r * HC_STREAM_BYTES) as u64,
                        HC_STREAM_BYTES,
                        stream,
                    )?;
                }
            }
            let final_x_fp16 =
                launch_hc_mix(&self.dense_ctx(), &self.final_hc, &self.scratch, n as i32, &mut hc_state)?;

            let sample_rows: Vec<DecodeRow<'_>> = slots
                .iter()
                .zip(jobs)
                .map(|(&(slot, ref pt), job)| DecodeRow {
                    slot,
                    token: *job.input.prompt_tokens.last().unwrap_or(&0),
                    rope_pos: job.input.prompt_tokens.len() as i32 - 1,
                    kv_len: job.input.prompt_tokens.len(),
                    page_table: pt.as_slice(),
                    history: &job.input.prompt_tokens,
                    generated: &[],
                    sampling: &job.input.sampling,
                })
                .collect();
            let tok0s = self.sample_concurrent_decode_rows(
                pool,
                &sample_rows,
                samplers,
                slot_grammars,
                final_x_fp16,
                None,
            )?;

            // Populate DFlash2 rings for each slot from the captured `d.taps` rows `[off_i..off_i+len_i]`.
            if self.dflash2.is_some() && pool.spec.is_some() {
                for (&(off, len), (&(slot, _), job)) in row_slices.iter().zip(slots.iter().zip(jobs)) {
                    if let Some(ref mut d) = self.dflash2 {
                        d.coverage.reset();
                    }
                    self.dflash2_ingest_forward_at_tap_row(0, len, len, off)?;
                    self.handoff_prefill_to_spec(pool, slot, &job.input.prompt_tokens)?;
                }
            }

            self.invalidate_qsa();
            self.cur_pos = 0;
            self.mtp_kv_valid_len = 0;

            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            let mut outcomes = Vec::with_capacity(n);
            for (job, tok0) in jobs.iter().zip(tok0s) {
                let plen = job.input.prompt_tokens.len();
                let is_eos = tok0 == ENDOFTEXT_ID || tok0 == IM_END_ID;
                let summary = GenerateSummary {
                    prompt_tokens: plen,
                    completion_tokens: usize::from(!is_eos),
                    ttft_ms,
                    finish_reason: if is_eos { "stop" } else { "length" },
                    ..GenerateSummary::default()
                };
                outcomes.push(SlotPrefillOutcome {
                    tok0: (!is_eos).then_some(tok0),
                    summary,
                    rope_pos: plen as i32,
                });
            }
            Ok(outcomes)
        })();
        Some(res)
    }

    /// Wave 9B: Fuses `C` active decode rows (`0..C`) + `1..=MAX_BATCHED_SHORT_PREFILL`
    /// arriving short prompts (`C..C+sum(len_i)`) into ONE 40-layer forward pass, sampling
    /// both the `C` decode tokens and all `N` `tok0`s in ONE batched `lm_head` call!
    pub(in crate::gpu_engine) fn step_mixed_short_prefill_decode_cuda(
        &mut self,
        pool: &mut ConcurrentGpuPool,
        slots: &[(usize, Vec<u32>)],
        jobs: &[ConcurrentJob],
        decode_rows: &[DecodeRow<'_>],
        samplers: &mut [Option<TokenSampler>],
        slot_grammars: &[Option<crate::json_grammar::JsonGrammarState>],
    ) -> Option<Result<(Vec<i32>, Vec<SlotPrefillOutcome>)>> {
        use qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
        let c = decode_rows.len();
        let n = slots.len();
        if c == 0
            || c > MAX_CONCURRENT_SLOTS
            || !(1..=MAX_BATCHED_SHORT_PREFILL).contains(&n)
            || n != jobs.len()
            || self.kv_cache_dtype != KvCacheDType::FP8E4M3
            || !self.use_sm120
            || self.kernels.gdn_decode_multi_slot_v13_sm120.is_none()
            || self.kernels.full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120.is_none()
            || self.kernels.full_attn_paged_fp8_decode_multi_slot_v13_sm120.is_none()
        {
            return None;
        }
        let lens: Vec<usize> = jobs.iter().map(|j| j.input.prompt_tokens.len()).collect();
        let (local_slices, p_tot, local_last) = batched_prefill_row_slices(&lens);
        let total_b = c + p_tot;
        if p_tot == 0 || total_b > self.scratch.max_b {
            return None;
        }
        for ((_, pt), &len) in slots.iter().zip(&lens) {
            if len == 0 || len > MAX_BATCHED_SHORT_PROMPT_LEN || pt.len() > 32 {
                return None;
            }
        }
        let row_slices: Vec<(usize, usize)> =
            local_slices.into_iter().map(|(off, len)| (c + off, len)).collect();
        let last_rows: Vec<usize> = local_last.into_iter().map(|r| c + r).collect();

        let res: Result<(Vec<i32>, Vec<SlotPrefillOutcome>)> = (|| {
            let t0 = Instant::now();
            let stream = self.backend.raw_stream();
            self.release_single_stream_l2_persist();
            let decode_slot_ids: Vec<usize> = decode_rows.iter().map(|r| r.slot).collect();
            self.flush_deferred_gdn_replay_slots(pool, &decode_slot_ids)?;
            self.stage_concurrent_slot_tables(pool, decode_rows)?;

            let mut max_page = 0u32;
            let mut max_slot = 0usize;
            for (s, pt) in slots {
                max_slot = max_slot.max(*s + 1);
                if let Some(&mp) = pt.iter().max() {
                    max_page = max_page.max(mp);
                }
            }
            if max_slot > 0 {
                pool.ensure_slot_state_mapped(max_slot)?;
            }
            if max_page > 0 || !slots[0].1.is_empty() {
                pool.ensure_kv_pages_mapped(max_page as usize + 1)?;
            }
            if let Some(spec) = pool.spec.as_mut() {
                for &(slot, _) in slots {
                    if slot < spec.spec_slots {
                        spec.ssm_bank[slot] = 0;
                        spec.deferred_gdn.clear_slot(slot);
                    }
                }
            }

            for &(slot, _) in slots {
                for lin in 0..CONCURRENT_GDN_LAYERS {
                    let ssm_ptr = pool.slot_ssm_bank_ptrs(slot, lin).0;
                    let conv_ptr = pool.slot_conv_ptr(slot, lin);
                    self.mem_ops
                        .memset_zero_async(ssm_ptr, CONCURRENT_SSM_LAYER_BYTES, stream)?;
                    self.mem_ops
                        .memset_zero_async(conv_ptr, CONCURRENT_CONV_LAYER_BYTES, stream)?;
                }
                if self.ple_layer1.is_some() {
                    self.mem_ops.memset_zero_async(
                        pool.slot_ple_ptr(slot),
                        CONCURRENT_PLE_CONV_BYTES,
                        stream,
                    )?;
                }
            }

            let mut toks = Vec::with_capacity(total_b);
            let mut pos_t = Vec::with_capacity(total_b);
            let mut pos_h = Vec::with_capacity(total_b);
            let mut pos_w = Vec::with_capacity(total_b);
            let mut seq_lens = Vec::with_capacity(c);
            for r in decode_rows {
                toks.push(r.token);
                pos_t.push(r.rope_pos);
                pos_h.push(r.rope_pos);
                pos_w.push(r.rope_pos);
                seq_lens.push(r.kv_len as i32);
            }
            for job in jobs {
                let pt_slice = &job.input.prompt_tokens;
                toks.extend_from_slice(pt_slice);
                if job.input.pos_t.len() == pt_slice.len() {
                    pos_t.extend_from_slice(&job.input.pos_t);
                    pos_h.extend_from_slice(&job.input.pos_h);
                    pos_w.extend_from_slice(&job.input.pos_w);
                } else {
                    for p in 0..pt_slice.len() as i32 {
                        pos_t.push(p);
                        pos_h.push(p);
                        pos_w.push(p);
                    }
                }
            }
            self.mem_ops.memcpy_htod_async(
                self.scratch.token_ids.device_ptr(),
                i32_slice_as_bytes(&toks),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_t.device_ptr(),
                i32_slice_as_bytes(&pos_t),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_h.device_ptr(),
                i32_slice_as_bytes(&pos_h),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_w.device_ptr(),
                i32_slice_as_bytes(&pos_w),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                pool.seq_lens.device_ptr(),
                i32_slice_as_bytes(&seq_lens),
                stream,
            )?;

            let ple_active = self.ssd_engram.is_some() && self.ple_layer1.is_some();
            let ple_states: Vec<u64> = if ple_active {
                decode_rows.iter().map(|r| pool.slot_ple_ptr(r.slot)).collect()
            } else {
                Vec::new()
            };
            if ple_active {
                let mut histories: Vec<&[i32]> = Vec::with_capacity(total_b);
                for r in decode_rows {
                    histories.push(r.history);
                }
                for job in jobs {
                    let p = job.input.prompt_tokens.as_slice();
                    for t in 0..p.len() {
                        histories.push(&p[..t + 1]);
                    }
                }
                if let Some(ref rt) = self.ssd_engram {
                    let (prefetch, _) = self.engram_lookup_io(histories.len());
                    prefetch_engram_rows(rt, prefetch, &histories);
                }
                self.upload_engram_rows(&histories)?;
                if self.kernels.fused_ple_engram_layer1_multi_slot_v14_sm120.is_some() {
                    let ple_bytes: Vec<u8> =
                        ple_states.iter().flat_map(|p| p.to_le_bytes()).collect();
                    self.mem_ops.memcpy_htod_async(
                        pool.ple_conv_ptrs.device_ptr(),
                        &ple_bytes,
                        stream,
                    )?;
                }
            }

            let mut p_emb = self.embed_tokens.device_ptr();
            let mut p_tok = self.scratch.token_ids.device_ptr();
            let mut p_hc = self.scratch.hc_streams.device_ptr();
            let mut b_arg = total_b as i32;
            unsafe {
                let mut args = kernel_args![p_emb, p_tok, p_hc, b_arg];
                self.kernels.embed_tokens_to_hc4.launch(
                    (total_b as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }

            let mut attn_slices = [BatchedPrefillAttnSlice::default(); MAX_BATCHED_SHORT_PREFILL];
            for (i, (&(off, len), (_, pt))) in row_slices.iter().zip(slots).enumerate() {
                let mut pt_arr = [0u32; 32];
                pt_arr[..pt.len()].copy_from_slice(pt);
                attn_slices[i] = BatchedPrefillAttnSlice {
                    row_offset: off,
                    len,
                    num_pages: pt.len(),
                    page_table: pt_arr,
                };
            }

            let base_ctx = self.dense_ctx();
            let enter_bf16_hc = should_enter_v34_bf16_hc_after_layer0(
                self.use_sm120,
                total_b as i32,
                self.kernels.has_v34_bf16_hc_prefill(),
                false,
                self.layers.len() > 1,
                self.layers.len() > 1
                    && hc_wide_v29_ok(&base_ctx, &self.layers[1].attn_hc, total_b as i32),
            );
            let mut hc_state = HcPingPongState::primary();
            let mut full_idx = 0usize;
            let mut lin_idx = 0usize;
            for l in 0..self.layers.len() {
                if l == 1
                    && ple_active
                    && let Some(ref ple) = self.ple_layer1
                {
                    launch_ple_projections(&base_ctx, ple, &self.scratch, total_b as i32)?;
                    if let Some(ref ms_ple) =
                        self.kernels.fused_ple_engram_layer1_multi_slot_v14_sm120
                    {
                        let mut p_hc_p = self.scratch.hc_streams.device_ptr();
                        let mut p_k_p = self.scratch.qkv_buf.device_ptr();
                        let mut p_v_p = self.scratch.block_out.device_ptr();
                        let mut p_nq = ple.norm_query.device_ptr();
                        let mut p_nk = ple.norm_key.device_ptr();
                        let mut p_nc = ple.norm_conv.device_ptr();
                        let mut p_cw = ple.conv1d.device_ptr();
                        let mut p_cs_tbl = pool.ple_conv_ptrs.device_ptr();
                        let mut eps = 1e-6f32;
                        let mut c_arg = c as i32;
                        unsafe {
                            let mut args = kernel_args![
                                p_hc_p, p_k_p, p_v_p, p_nq, p_nk, p_nc, p_cw, p_cs_tbl, eps,
                                c_arg
                            ];
                            launch_pdl_if_supported(
                                ms_ple,
                                (4, c as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                self.use_pdl,
                                &mut args,
                            )?;
                        }
                    } else {
                        for (i, &ple_ptr) in ple_states.iter().enumerate() {
                            let mut p_hc_i = self.scratch.hc_streams.device_ptr()
                                + (i * HC_STREAM_BYTES) as u64;
                            let mut p_k_i =
                                self.scratch.qkv_buf.device_ptr() + (i * 8192 * 4) as u64;
                            let mut p_v_i =
                                self.scratch.block_out.device_ptr() + (i * HIDDEN_SIZE * 4) as u64;
                            let mut p_nq = ple.norm_query.device_ptr();
                            let mut p_nk = ple.norm_key.device_ptr();
                            let mut p_nc = ple.norm_conv.device_ptr();
                            let mut p_cw = ple.conv1d.device_ptr();
                            let mut p_cs = ple_ptr;
                            let mut eps = 1e-6f32;
                            let mut one = 1i32;
                            unsafe {
                                let mut args = kernel_args![
                                    p_hc_i, p_k_i, p_v_i, p_nq, p_nk, p_nc, p_cw, p_cs, eps, one
                                ];
                                self.kernels.fused_ple_engram_layer1_exact_4x2048.launch(
                                    (4, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut args,
                                )?;
                            }
                        }
                    }
                    for (&(off, len), &(slot, _)) in row_slices.iter().zip(slots) {
                        self.mem_ops.memset_zero_async(
                            ple.conv_state.device_ptr(),
                            CONCURRENT_PLE_CONV_BYTES,
                            stream,
                        )?;
                        dispatch_ple_engram_conv_offset(
                            &base_ctx,
                            ple,
                            &self.scratch,
                            off,
                            len as i32,
                        )?;
                        self.mem_ops.memcpy_dtod_async(
                            pool.slot_ple_ptr(slot),
                            ple.conv_state.device_ptr(),
                            CONCURRENT_PLE_CONV_BYTES,
                            stream,
                        )?;
                    }
                }
                if l == 1 && enter_bf16_hc && !hc_state.next_norm_down_done {
                    launch_enter_bf16_hc_prefill(
                        &base_ctx,
                        &self.layers[1].attn_hc,
                        &self.scratch,
                        total_b as i32,
                        &mut hc_state,
                    )?;
                }
                let multi = match &self.layers[l].attn {
                    AttnGpu::Linear(_) => {
                        let tbl_off = (lin_idx * MAX_CONCURRENT_SLOTS * 8) as u64;
                        let mut gdn_slices =
                            [BatchedPrefillGdnSlice::default(); MAX_BATCHED_SHORT_PREFILL];
                        for (i, (&(off, len), &(slot, _))) in row_slices.iter().zip(slots).enumerate() {
                            gdn_slices[i] = BatchedPrefillGdnSlice {
                                row_offset: off,
                                len,
                                ssm_ptr: pool.slot_ssm_bank_ptrs(slot, lin_idx).0,
                                conv_ptr: pool.slot_conv_ptr(slot, lin_idx),
                            };
                        }
                        lin_idx += 1;
                        MultiSlotLayer::BatchedPrefillGdn {
                            decode_c: c as i32,
                            ssm_ptr_table: pool.ssm_ptr_tables.device_ptr() + tbl_off,
                            conv_ptr_table: pool.conv_ptr_tables.device_ptr() + tbl_off,
                            conv_tickets: pool.conv_tickets.device_ptr(),
                            count: n,
                            slices: gdn_slices,
                        }
                    }
                    AttnGpu::Full(_) => {
                        let kv = &pool.kv_layers[full_idx];
                        full_idx += 1;
                        MultiSlotLayer::BatchedPrefillAttn {
                            decode_c: c as i32,
                            k_pages: kv.k_pages.device_ptr(),
                            v_pages: kv.v_pages.device_ptr(),
                            k_scales: kv.k_scales.device_ptr(),
                            v_scales: kv.v_scales.device_ptr(),
                            page_tables: pool.page_tables.device_ptr(),
                            seq_lens: pool.seq_lens.device_ptr(),
                            max_pages_per_seq: pool.max_pages_per_seq as i32,
                            count: n,
                            slices: attn_slices,
                        }
                    }
                };
                let next_hc = if l == 0 && (ple_active || enter_bf16_hc) {
                    None
                } else if l + 1 < self.layers.len() {
                    Some(&self.layers[l + 1].attn_hc)
                } else {
                    None
                };
                let ctx = DenseCtx {
                    multi_slot: Some(multi),
                    ..base_ctx
                };
                dispatch_layer(
                    &ctx,
                    &self.layers[l],
                    next_hc,
                    &self.scratch,
                    (total_b as i32, 0),
                    None,
                    &mut hc_state,
                )?;
            }

            // Keep decode rows `0..C` in place and gather each short prompt's last row
            // `last_rows[i] >= C + i` into `C..C+N`, then sample all `C + N` in ONE pass!
            let hc_base = self.scratch.hc_streams_ptr(hc_state.streams);
            for (i, &last_r) in last_rows.iter().enumerate() {
                let dst_r = c + i;
                if last_r != dst_r {
                    self.mem_ops.memcpy_dtod_async(
                        hc_base + (dst_r * HC_STREAM_BYTES) as u64,
                        hc_base + (last_r * HC_STREAM_BYTES) as u64,
                        HC_STREAM_BYTES,
                        stream,
                    )?;
                }
            }
            let final_x_fp16 = launch_hc_mix(
                &self.dense_ctx(),
                &self.final_hc,
                &self.scratch,
                (c + n) as i32,
                &mut hc_state,
            )?;

            if let (Some(d), Some(spec)) = (self.dflash2.as_ref(), pool.spec.as_ref()) {
                let decode_tap_bytes = c * DFLASH2_NUM_LAYERS * HIDDEN_SIZE * 2;
                self.mem_ops.memcpy_dtod_async(
                    spec.dflash2_verify_taps.device_ptr(),
                    d.taps.device_ptr(),
                    decode_tap_bytes,
                    stream,
                )?;
            }
            self.ingest_concurrent_ring_rows(pool, decode_rows)?;

            let mut sample_rows: Vec<DecodeRow<'_>> = Vec::with_capacity(c + n);
            sample_rows.extend_from_slice(decode_rows);
            for (&(slot, ref pt), job) in slots.iter().zip(jobs) {
                sample_rows.push(DecodeRow {
                    slot,
                    token: *job.input.prompt_tokens.last().unwrap_or(&0),
                    rope_pos: job.input.prompt_tokens.len() as i32 - 1,
                    kv_len: job.input.prompt_tokens.len(),
                    page_table: pt.as_slice(),
                    history: &job.input.prompt_tokens,
                    generated: &[],
                    sampling: &job.input.sampling,
                });
            }
            let all_toks = self.sample_concurrent_decode_rows(
                pool,
                &sample_rows,
                samplers,
                slot_grammars,
                final_x_fp16,
                None,
            )?;
            let decode_toks = all_toks[..c].to_vec();
            let tok0s = &all_toks[c..];

            if self.dflash2.is_some() && pool.spec.is_some() {
                for (&(off, len), (&(slot, _), job)) in
                    row_slices.iter().zip(slots.iter().zip(jobs))
                {
                    if let Some(ref mut d) = self.dflash2 {
                        d.coverage.reset();
                    }
                    self.dflash2_ingest_forward_at_tap_row(0, len, len, off)?;
                    self.handoff_prefill_to_spec(pool, slot, &job.input.prompt_tokens)?;
                }
            }

            self.invalidate_qsa();
            self.cur_pos = 0;
            self.mtp_kv_valid_len = 0;

            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            let mut outcomes = Vec::with_capacity(n);
            for (job, &tok0) in jobs.iter().zip(tok0s) {
                let plen = job.input.prompt_tokens.len();
                let is_eos = tok0 == ENDOFTEXT_ID || tok0 == IM_END_ID;
                let summary = GenerateSummary {
                    prompt_tokens: plen,
                    completion_tokens: usize::from(!is_eos),
                    ttft_ms,
                    finish_reason: if is_eos { "stop" } else { "length" },
                    ..GenerateSummary::default()
                };
                outcomes.push(SlotPrefillOutcome {
                    tok0: (!is_eos).then_some(tok0),
                    summary,
                    rope_pos: plen as i32,
                });
            }
            Ok((decode_toks, outcomes))
        })();
        Some(res)
    }

    pub(in crate::gpu_engine) fn step_mixed_prefill_decode_cuda(
        &mut self,
        pool: &mut ConcurrentGpuPool,
        bg: MixedPrefillArgs<'_>,
        input: &GenerateInput,
        decode_rows: &[DecodeRow<'_>],
        samplers: &mut [Option<TokenSampler>],
        slot_grammars: &[Option<crate::json_grammar::JsonGrammarState>],
    ) -> Option<Result<(Vec<i32>, BgPrefillStep)>> {
        use qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
        let c = decode_rows.len();
        if c == 0
            || c > MAX_CONCURRENT_SLOTS
            || self.kv_cache_dtype != KvCacheDType::FP8E4M3
            || self.kernels.gdn_decode_multi_slot_v13_sm120.is_none()
            || self.kernels.full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120.is_none()
            || self.kernels.full_attn_paged_fp8_decode_multi_slot_v13_sm120.is_none()
        {
            return None;
        }
        let cur_ref = self.bg_prefill.as_ref()?;
        if cur_ref.slot != bg.slot || cur_ref.start != bg.cursor {
            return None;
        }
        let max_p = self.max_prefill_chunk.saturating_sub(c);
        let p = bg.chunk_limit.min(max_p);
        if p == 0 {
            return None;
        }
        self.ecu_supervisor.set_workload_regime(if p >= 256 {
            crate::adaptive_ecu::WorkloadRegime::ComputePrefill
        } else {
            super::classify_decode_workload_regime(c)
        });
        let end = (cur_ref.start + p)
            .min(cur_ref.prompt_len)
            .min(cur_ref.checkpoint_split.unwrap_or(usize::MAX))
            .min(cur_ref.static_prefix_split.unwrap_or(usize::MAX));
        if end <= cur_ref.start
            || cur_ref.checkpoint_split == Some(end)
            || cur_ref.static_prefix_split == Some(end)
        {
            return None;
        }
        let is_last = end == cur_ref.prompt_len;
        if is_last
            && !super::can_fuse_mixed_bg_tail(
                end,
                cur_ref.prompt_len,
                cur_ref.checkpoint_split.is_some(),
                cur_ref.static_prefix_split.is_some(),
                !cur_ref.mm_slots_all.is_empty(),
                input.json_schema.is_some(),
            )
        {
            return None;
        }
        let p_rows = end - cur_ref.start;
        let total_b = c + p_rows;
        if total_b > self.scratch.max_b {
            return None;
        }

        let res: Result<(Vec<i32>, BgPrefillStep)> = (|| {
            let mut cur = self
                .bg_prefill
                .take()
                .ok_or_else(|| anyhow!("missing background prefill cursor"))?;
            let stream = self.backend.raw_stream();
            let t_mixed = Instant::now();
            self.release_single_stream_l2_persist();
            let mixed_slot_ids: Vec<usize> = decode_rows.iter().map(|r| r.slot).collect();
            self.flush_deferred_gdn_replay_slots(pool, &mixed_slot_ids)?;
            self.stage_concurrent_slot_tables(pool, decode_rows)?;

            // Stage combined tokens, 3D mRoPE positions, and paged decode seq_lens.
            let mut toks = Vec::with_capacity(total_b);
            let mut pt = Vec::with_capacity(total_b);
            let mut ph = Vec::with_capacity(total_b);
            let mut pw = Vec::with_capacity(total_b);
            let mut seq_lens = Vec::with_capacity(c);
            for r in decode_rows {
                toks.push(r.token);
                pt.push(r.rope_pos);
                ph.push(r.rope_pos);
                pw.push(r.rope_pos);
                seq_lens.push(r.kv_len as i32);
            }
            toks.extend_from_slice(&input.prompt_tokens[cur.start..end]);
            pt.extend_from_slice(&input.pos_t[cur.start..end]);
            ph.extend_from_slice(&input.pos_h[cur.start..end]);
            pw.extend_from_slice(&input.pos_w[cur.start..end]);

            self.mem_ops.memcpy_htod_async(
                self.scratch.token_ids.device_ptr(),
                i32_slice_as_bytes(&toks),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_t.device_ptr(),
                i32_slice_as_bytes(&pt),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_h.device_ptr(),
                i32_slice_as_bytes(&ph),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_w.device_ptr(),
                i32_slice_as_bytes(&pw),
                stream,
            )?;
            let base_seq_lens: Vec<i32> =
                seq_lens.iter().map(|&l| l.saturating_sub(1)).collect();
            let max_kv_len = seq_lens.iter().copied().max().unwrap_or(1).max(1) as usize;
            let max_splits_fit = pool.spec.as_ref().map_or(1, |sp| {
                let cap_elems = sp.dflash2_splitkv_out.bytes() / 4;
                let per_split = c * 16 * 256;
                if per_split == 0 { 1 } else { (cap_elems / per_split).clamp(1, 32) }
            });
            let mixed_v25_splits = if self.v25_plain_attn_enabled
                && self.kernels.v25_loaded().iter().all(|&ok| ok)
                && self.kernels.full_attn_splitkv_reduce_fp16_d256.is_some()
            {
                choose_paged_decode_splits(
                    c,
                    max_kv_len,
                    self.hardware_profile.sm_count,
                    max_splits_fit,
                )
            } else {
                0
            };
            let mixed_v25_decode = if mixed_v25_splits >= 1 {
                let (po, pm, pl) = if mixed_v25_splits > 1 {
                    pool.spec.as_ref().map_or((0, 0, 0), |sp| {
                        (
                            sp.dflash2_splitkv_out.device_ptr(),
                            sp.dflash2_splitkv_m.device_ptr(),
                            sp.dflash2_splitkv_l.device_ptr(),
                        )
                    })
                } else {
                    (0, 0, 0)
                };
                Some((
                    pool.base_seq_lens.device_ptr(),
                    mixed_v25_splits as u32,
                    po,
                    pm,
                    pl,
                ))
            } else {
                None
            };
            self.mem_ops.memcpy_htod_async(
                pool.seq_lens.device_ptr(),
                i32_slice_as_bytes(&seq_lens),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                pool.base_seq_lens.device_ptr(),
                i32_slice_as_bytes(&base_seq_lens),
                stream,
            )?;

            let ple_active = self.ssd_engram.is_some() && self.ple_layer1.is_some();
            let ple_states: Vec<u64> = if ple_active {
                decode_rows.iter().map(|r| pool.slot_ple_ptr(r.slot)).collect()
            } else {
                Vec::new()
            };
            if ple_active {
                let mut histories: Vec<&[i32]> = Vec::with_capacity(total_b);
                for r in decode_rows {
                    histories.push(r.history);
                }
                for t in 0..p_rows {
                    histories.push(&input.prompt_tokens[..cur.start + t + 1]);
                }
                if let Some(ref rt) = self.ssd_engram {
                    let (prefetch, _) = self.engram_lookup_io(histories.len());
                    prefetch_engram_rows(rt, prefetch, &histories);
                }
                self.upload_engram_rows(&histories)?;
                if self.kernels.fused_ple_engram_layer1_multi_slot_v14_sm120.is_some() {
                    let ple_bytes: Vec<u8> =
                        ple_states.iter().flat_map(|p| p.to_le_bytes()).collect();
                    self.mem_ops.memcpy_htod_async(
                        pool.ple_conv_ptrs.device_ptr(),
                        &ple_bytes,
                        stream,
                    )?;
                }
            }

            // 1. Unified embedding over all `B = C + P` rows (multimodal-safe!).
            let mut p_emb = self.embed_tokens.device_ptr();
            let mut p_tok = self.scratch.token_ids.device_ptr();
            let mut p_hc = self.scratch.hc_streams.device_ptr();
            let mut b_arg = total_b as i32;
            if !cur.mm_slots_all.is_empty() && cur.mm_embeds_ptr != 0 {
                let mut mm_slots = Vec::with_capacity(total_b);
                mm_slots.resize(c, -1i32);
                mm_slots.extend_from_slice(&cur.mm_slots_all[cur.start..end]);
                self.mem_ops.memcpy_htod_async(
                    self.scratch.mm_slot_for_tok.device_ptr(),
                    i32_slice_as_bytes(&mm_slots),
                    stream,
                )?;
                let mut p_mm = cur.mm_embeds_ptr;
                let mut p_slot = self.scratch.mm_slot_for_tok.device_ptr();
                // SAFETY: Kernel arguments match `embed_tokens_with_mm_to_hc4`.
                unsafe {
                    let mut args: [*mut c_void; 6] = [
                        (&mut p_emb as *mut u64).cast(),
                        (&mut p_tok as *mut u64).cast(),
                        (&mut p_mm as *mut u64).cast(),
                        (&mut p_slot as *mut u64).cast(),
                        (&mut p_hc as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    self.kernels.embed_tokens_with_mm_to_hc4.launch(
                        (total_b as u32, 8, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            } else {
                // SAFETY: Kernel arguments match `embed_tokens_to_hc4`.
                unsafe {
                    let mut args: [*mut c_void; 4] = [
                        (&mut p_emb as *mut u64).cast(),
                        (&mut p_tok as *mut u64).cast(),
                        (&mut p_hc as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    self.kernels.embed_tokens_to_hc4.launch(
                        (total_b as u32, 8, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            }

            // Wave 9A: QSA indexer for mixed prefill chunks contiguous with indexed keys.
            let qsa_multimodal = self.wave3c.qsa_multimodal;
            let qsa_min_len = self.wave3c.qsa_prefill_min_len;
            // Wave 9A: For small mixed chunks (`p_rows <= 384`), dense BF16+FP8 FlashAttn beats
            // running the QSA indexer + top-512 radix select up through 8,192 tokens (~3-5 ms/pass
            // faster on Bursty 16-req's 5.7K prompts); longer prompts (> 8K) still run QSA sparse!
            let qsa_sparse = match self.wave3c.qsa.as_mut() {
                Some(q)
                    if cur.prompt_len > 8192
                        && qsa_chunk_eligible(qsa_multimodal, !cur.mm_slots_all.is_empty()) => {
                    let plan = qsa_forward_plan_at(
                        q.valid_len,
                        cur.start,
                        p_rows,
                        q.max_tokens,
                        qsa_min_len,
                    );
                    if plan.is_some() {
                        let positions = qsa_chunk_positions(cur.start as i32, p_rows as i32);
                        self.mem_ops.memcpy_htod_async(
                            q.positions.device_ptr(),
                            i32_slice_as_bytes(&positions),
                            stream,
                        )?;
                        q.valid_len = cur.start + p_rows;
                    }
                    plan
                }
                _ => None,
            };

            // 2. Unified 40-layer forward over `B = C + P` rows (with V34 BF16 HC for total_b >= 128!).
            let base_ctx = self.dense_ctx();
            let enter_bf16_hc = should_enter_v34_bf16_hc_after_layer0(
                self.use_sm120,
                total_b as i32,
                self.kernels.has_v34_bf16_hc_prefill(),
                false,
                self.layers.len() > 1,
                self.layers.len() > 1
                    && hc_wide_v29_ok(&base_ctx, &self.layers[1].attn_hc, total_b as i32),
            );
            let mut hc_state = HcPingPongState::primary();
            let mut full_idx = 0usize;
            let mut lin_idx = 0usize;
            for l in 0..self.layers.len() {
                if l == 1
                    && ple_active
                    && let Some(ref ple) = self.ple_layer1
                {
                    launch_ple_projections(&base_ctx, ple, &self.scratch, total_b as i32)?;
                    if let Some(ref ms_ple) =
                        self.kernels.fused_ple_engram_layer1_multi_slot_v14_sm120
                    {
                        let mut p_hc_p = self.scratch.hc_streams.device_ptr();
                        let mut p_k_p = self.scratch.qkv_buf.device_ptr();
                        let mut p_v_p = self.scratch.block_out.device_ptr();
                        let mut p_nq = ple.norm_query.device_ptr();
                        let mut p_nk = ple.norm_key.device_ptr();
                        let mut p_nc = ple.norm_conv.device_ptr();
                        let mut p_cw = ple.conv1d.device_ptr();
                        let mut p_cs_tbl = pool.ple_conv_ptrs.device_ptr();
                        let mut eps = 1e-6f32;
                        let mut c_arg = c as i32;
                        // SAFETY: Kernel arguments match `fused_ple_engram_layer1_multi_slot_v14_sm120`.
                        unsafe {
                            let mut args: [*mut c_void; 10] = [
                                (&mut p_hc_p as *mut u64).cast(),
                                (&mut p_k_p as *mut u64).cast(),
                                (&mut p_v_p as *mut u64).cast(),
                                (&mut p_nq as *mut u64).cast(),
                                (&mut p_nk as *mut u64).cast(),
                                (&mut p_nc as *mut u64).cast(),
                                (&mut p_cw as *mut u64).cast(),
                                (&mut p_cs_tbl as *mut u64).cast(),
                                (&mut eps as *mut f32).cast(),
                                (&mut c_arg as *mut i32).cast(),
                            ];
                            launch_pdl_if_supported(
                                ms_ple,
                                (4, c as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                self.use_pdl,
                                &mut args,
                            )?;
                        }
                    } else {
                        for (i, &ple_ptr) in ple_states.iter().enumerate() {
                            let mut p_hc_i = self.scratch.hc_streams.device_ptr()
                                + (i * HC_STREAM_BYTES) as u64;
                            let mut p_k_i =
                                self.scratch.qkv_buf.device_ptr() + (i * 8192 * 4) as u64;
                            let mut p_v_i =
                                self.scratch.block_out.device_ptr() + (i * HIDDEN_SIZE * 4) as u64;
                            let mut p_nq = ple.norm_query.device_ptr();
                            let mut p_nk = ple.norm_key.device_ptr();
                            let mut p_nc = ple.norm_conv.device_ptr();
                            let mut p_cw = ple.conv1d.device_ptr();
                            let mut p_cs = ple_ptr;
                            let mut eps = 1e-6f32;
                            let mut one = 1i32;
                            // SAFETY: Kernel arguments match `fused_ple_engram_layer1_exact_4x2048`.
                            unsafe {
                                let mut args: [*mut c_void; 10] = [
                                    (&mut p_hc_i as *mut u64).cast(),
                                    (&mut p_k_i as *mut u64).cast(),
                                    (&mut p_v_i as *mut u64).cast(),
                                    (&mut p_nq as *mut u64).cast(),
                                    (&mut p_nk as *mut u64).cast(),
                                    (&mut p_nc as *mut u64).cast(),
                                    (&mut p_cw as *mut u64).cast(),
                                    (&mut p_cs as *mut u64).cast(),
                                    (&mut eps as *mut f32).cast(),
                                    (&mut one as *mut i32).cast(),
                                ];
                                self.kernels.fused_ple_engram_layer1_exact_4x2048.launch(
                                    (4, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut args,
                                )?;
                            }
                        }
                    }
                    dispatch_ple_engram_conv_offset(
                        &base_ctx,
                        ple,
                        &self.scratch,
                        c,
                        p_rows as i32,
                    )?;
                }
                if l == 1 && enter_bf16_hc && !hc_state.next_norm_down_done {
                    launch_enter_bf16_hc_prefill(
                        &base_ctx,
                        &self.layers[1].attn_hc,
                        &self.scratch,
                        total_b as i32,
                        &mut hc_state,
                    )?;
                }
                let multi = match &self.layers[l].attn {
                    AttnGpu::Linear(_) => {
                        let off = (lin_idx * MAX_CONCURRENT_SLOTS * 8) as u64;
                        lin_idx += 1;
                        MultiSlotLayer::MixedGdn {
                            decode_c: c as i32,
                            ssm_ptr_table: pool.ssm_ptr_tables.device_ptr() + off,
                            conv_ptr_table: pool.conv_ptr_tables.device_ptr() + off,
                            conv_tickets: pool.conv_tickets.device_ptr(),
                        }
                    }
                    AttnGpu::Full(_) => {
                        let kv = &pool.kv_layers[full_idx];
                        full_idx += 1;
                        MultiSlotLayer::MixedAttn {
                            decode_c: c as i32,
                            k_pages: kv.k_pages.device_ptr(),
                            k_scales: kv.k_scales.device_ptr(),
                            v_pages: kv.v_pages.device_ptr(),
                            v_scales: kv.v_scales.device_ptr(),
                            page_tables: pool.page_tables.device_ptr(),
                            seq_lens: pool.seq_lens.device_ptr(),
                            max_pages_per_seq: pool.max_pages_per_seq as i32,
                            v25_decode: mixed_v25_decode,
                        }
                    }
                };
                let next_hc = if l == 0 && (ple_active || enter_bf16_hc) {
                    None
                } else if l + 1 < self.layers.len() {
                    Some(&self.layers[l + 1].attn_hc)
                } else {
                    None
                };
                let qsa_ctx = match (&self.layers[l].attn, qsa_sparse, self.wave3c.qsa.as_ref()) {
                    (AttnGpu::Full(_), Some(sparse), Some(q)) => {
                        Some(q.layer_ctx(full_idx - 1, sparse))
                    }
                    _ => None,
                };
                let ctx = DenseCtx {
                    multi_slot: Some(multi),
                    qsa: qsa_ctx,
                    ..base_ctx
                };
                dispatch_layer(
                    &ctx,
                    &self.layers[l],
                    next_hc,
                    &self.scratch,
                    (total_b as i32, cur.start as i32),
                    None,
                    &mut hc_state,
                )?;
            }

            // 3. Final HC mix: rows `0..C` for active decode slots, plus row `total_b - 1`
            //    copied into row `C` when `is_last` (Wave 9B fused final tail chunk!).
            let sample_n = if is_last { c + 1 } else { c };
            if is_last && total_b - 1 != c {
                let hc_base = self.scratch.hc_streams_ptr(hc_state.streams);
                self.mem_ops.memcpy_dtod_async(
                    hc_base + (c * HC_STREAM_BYTES) as u64,
                    hc_base + ((total_b - 1) * HC_STREAM_BYTES) as u64,
                    HC_STREAM_BYTES,
                    stream,
                )?;
            }
            let final_x_fp16 = launch_hc_mix(
                &self.dense_ctx(),
                &self.final_hc,
                &self.scratch,
                sample_n as i32,
                &mut hc_state,
            )?;
            if let (Some(d), Some(spec)) = (self.dflash2.as_ref(), pool.spec.as_ref()) {
                let decode_tap_bytes = c * DFLASH2_NUM_LAYERS * HIDDEN_SIZE * 2;
                self.mem_ops.memcpy_dtod_async(
                    spec.dflash2_verify_taps.device_ptr(),
                    d.taps.device_ptr(),
                    decode_tap_bytes,
                    stream,
                )?;
            }
            self.ingest_concurrent_ring_rows(pool, decode_rows)?;
            if cur.need_dflash2_prefill {
                self.dflash2_ingest_forward_at_tap_row(cur.start, p_rows, cur.prompt_len, c)?;
            }
            if is_last {
                let mut all_rows: Vec<DecodeRow<'_>> = Vec::with_capacity(c + 1);
                all_rows.extend_from_slice(decode_rows);
                all_rows.push(DecodeRow {
                    slot: cur.slot,
                    token: *input.prompt_tokens.last().unwrap_or(&0),
                    rope_pos: cur.next_rope_pos - 1,
                    kv_len: cur.prompt_len,
                    page_table: bg.page_table,
                    history: &input.prompt_tokens,
                    generated: &[],
                    sampling: &input.sampling,
                });
                let all_toks = self.sample_concurrent_decode_rows(
                    pool,
                    &all_rows,
                    samplers,
                    slot_grammars,
                    final_x_fp16,
                    None,
                )?;
                let decode_toks = all_toks[..c].to_vec();
                let tok0_raw = all_toks[c];
                let is_eos = tok0_raw == ENDOFTEXT_ID || tok0_raw == IM_END_ID;
                let chunk_us = t_mixed.elapsed().as_micros() as u64;
                cur.t_prefill_us += chunk_us;
                self.cur_pos = end as i32;
                self.next_rope_pos = cur.next_rope_pos;
                let ttft_ms = cur.t_start.elapsed().as_secs_f64() * 1e3;
                let summary = GenerateSummary {
                    prompt_tokens: cur.prompt_len,
                    completion_tokens: usize::from(!is_eos),
                    ttft_ms,
                    finish_reason: if is_eos { "stop" } else { "length" },
                    prefix_reused_tokens: cur.prefix_reused_tokens,
                    session_cache_reused_tokens: cur.session_cache_reused_tokens,
                    state_restore_ms: cur.state_restore_ms,
                    ..GenerateSummary::default()
                };
                let out = SlotPrefillOutcome {
                    tok0: (!is_eos).then_some(tok0_raw),
                    summary,
                    rope_pos: cur.next_rope_pos,
                };
                Ok((decode_toks, BgPrefillStep::Finished(Box::new(out))))
            } else {
                let decode_toks = self.sample_concurrent_decode_rows(
                    pool,
                    decode_rows,
                    samplers,
                    slot_grammars,
                    final_x_fp16,
                    None,
                )?;
                cur.t_prefill_us += t_mixed.elapsed().as_micros() as u64;
                cur.start = end;
                self.cur_pos = end as i32;
                self.next_rope_pos = cur.next_rope_pos;
                self.bg_prefill = Some(cur);
                Ok((decode_toks, BgPrefillStep::InProgress { next_cursor: end }))
            }
        })();
        Some(res)
    }

    /// Backward-compatible wrapper over [`Self::prefill_prefix_only_ext`].
    pub fn prefill_prefix_only(
        &mut self,
        tokens: &[i32],
        tenant_id: Option<&str>,
        ttl_secs: u64,
        cache_snapshot: bool,
    ) -> Result<super::PrefixPrefillStats> {
        self.prefill_prefix_only_ext(&super::WsPrefillEngineRequest {
            tokens,
            tenant_id,
            ttl_secs,
            cache_snapshot,
            ..super::WsPrefillEngineRequest::default()
        })
    }

    /// Prefills ONLY `req.tokens` (text-only, no decode/sampling), checking the full 4-tier
    /// cache hierarchy:
    /// 1. Hot VRAM continuation (`live_single_prefix`, `0.00 ms`).
    /// 2. Multi-tenant `draft_resident_pool` (for concurrent typing sessions).
    /// 3. Durable L1 `ToolStateBank` (`.q4state` explicit contract or hibernated tenant state,
    ///    `< 0.1 ms` VRAM DtoD).
    /// 4. L2 `static_prefix_cache` and `unified_radix_cache` (plus `session_caches` /
    ///    `blind_cache` when `run_id` is supplied).
    pub fn prefill_prefix_only_ext(
        &mut self,
        req: &super::WsPrefillEngineRequest<'_>,
    ) -> Result<super::PrefixPrefillStats> {
        let tokens = req.tokens;
        let tenant_id = req.tenant_id;
        let session_id = req.session_id;
        let run_admitted = super::ws_checkpoint_run_admitted(
            &self.run_fence,
            tenant_id,
            req.run_id,
            req.run_generation,
        );
        let cache_snapshot =
            req.cache_snapshot && !req.no_store && req.cache_key.is_none() && run_admitted;
        let allow_cache_write = !req.no_store && req.cache_key.is_none() && run_admitted;
        let total_tokens = tokens.len();
        if total_tokens == 0 {
            bail!("prefill_prefix_only requires non-empty tokens");
        }
        if total_tokens >= self.config.max_seq_len {
            bail!(
                "prefill_prefix_only length {total_tokens} reaches or exceeds max_seq_len {}",
                self.config.max_seq_len
            );
        }
        self.backend.make_current()?;
        let now = Instant::now();
        let ttl_secs = req.ttl_secs.max(1);
        let ttl = std::time::Duration::from_secs(ttl_secs);

        // 1. Hot VRAM continuation check (`0.00 ms` restore copy when extending the live prefix).
        let live_match = self.live_single_prefix.as_ref().and_then(|live| {
            if live.expires_at.is_some_and(|exp| now >= exp) {
                return None;
            }
            let depth = live.tokens.len();
            if depth == 0
                || self.cur_pos < 0
                || self.cur_pos as usize != depth
                || live.weights_fingerprint != self.weights_fingerprint
                || live.tenant_scope.as_deref() != tenant_id
                || depth > total_tokens
            {
                return None;
            }
            tokens.starts_with(&live.tokens).then_some(depth)
        });

        let mut used_live_vram = false;
        let mut restore_ms = 0.0f64;
        let mut cached_snapshot = false;
        let mut restored_tier: Option<&'static str> = None;

        let mut start = if let Some(live_depth) = live_match {
            used_live_vram = true;
            restored_tier = Some("live_vram");
            if live_depth == total_tokens {
                if cache_snapshot && !self.static_prefix_cache.contains(tenant_id, tokens, now) {
                    let aligned = (total_tokens / qwen4_core::DEFAULT_PAGE_SIZE)
                        * qwen4_core::DEFAULT_PAGE_SIZE;
                    cached_snapshot = self.capture_ws_prefix_checkpoint(
                        &super::WsPrefixCheckpointSpec {
                            tenant_id,
                            run_id: req.run_id,
                            run_generation: req.run_generation,
                            session_id,
                            tokens,
                            ttl_secs,
                            save_static: true,
                            save_radix: aligned == total_tokens,
                            save_draft_resident: session_id.is_some(),
                        },
                    );
                }
                if let Some(ref mut live) = self.live_single_prefix {
                    live.expires_at = now.checked_add(ttl);
                }
                return Ok(super::PrefixPrefillStats {
                    total_tokens,
                    reused_tokens: total_tokens,
                    prefilled_tokens: 0,
                    cached_snapshot,
                    used_live_vram: true,
                    prefill_ms: 0.0,
                    restore_ms: 0.0,
                    cache_tier: Some("live_vram".to_string()),
                });
            }
            if self.wave3c.qsa.as_ref().is_some_and(|q| q.valid_len < live_depth) {
                self.invalidate_qsa();
            }
            live_depth
        } else {
            // 2. Multi-tier restore: draft_resident_pool -> L1 ToolStateBank -> L2 caches.
            self.live_single_prefix = None;
            self.vram_state_clean_key = None;
            let pos_all: Vec<i32> = (0..total_tokens as i32).collect();
            let compat_ctx = SnapshotCompatCtx {
                prompt_len: total_tokens + 1,
                kv_dtype: self.kv_cache_dtype,
                mtp_active: super::snapshot_requires_mtp_kv(
                    self.mtp.is_some() && self.config.mtp_steps > 0,
                    self.dflash2.is_some(),
                    self.dflash2_sync_mtp,
                ),
                ple_active: self.ple_layer1.is_some(),
                mm_slots: &[],
                pos_t: &pos_all,
                pos_h: &pos_all,
                pos_w: &pos_all,
                weights_fingerprint: self.weights_fingerprint,
            };

            let mut best: Option<(&'static str, bool, Arc<FrozenToolState>)> = None;
            let mut consider = |tier: &'static str, is_l1: bool, cand: Option<Arc<FrozenToolState>>| {
                let Some(st) = cand.filter(|st| snapshot_is_compatible(st.header(), &compat_ctx)) else {
                    return;
                };
                let d = st.header().prompt_token_len;
                let replace = best
                    .as_ref()
                    .is_none_or(|(_, _, prev)| d > prev.header().prompt_token_len);
                if replace {
                    best = Some((tier, is_l1, st));
                }
            };

            if allow_cache_write
                && let Some(sid) = session_id.filter(|s| !s.is_empty())
            {
                let draft_hit = self
                    .draft_resident_pool
                    .lookup_longest_prefix(tenant_id, sid, tokens, now)
                    .map(|(_, st)| Arc::clone(st));
                consider("draft_resident", false, draft_hit);
            }

            if !req.no_store
                && let Some(ref mut bank) = self.tool_state_bank
            {
                if let Some((tool, rel)) = req.contract.and_then(super::parse_ws_contract_pair) {
                    let hit = bank.resolve_for_request(Some(tool), rel, tokens);
                    consider("l1_tool_bank", true, hit);
                }
                let hib_tool = super::hibernate_tool_id_for_tenant(tenant_id);
                let hib_hit = bank.resolve_exact_tool(&hib_tool, None, tokens);
                consider("l1_tool_bank", true, hib_hit);
            }

            if !req.no_store
                && let Some(rid) = req.run_id.filter(|s| !s.is_empty())
            {
                let tenant_scope = tenant_id.unwrap_or("__generic__");
                if let qwen4_cache::RunAdmission::Live(run_generation) =
                    self.run_fence.admit(tenant_scope, rid, now)
                {
                    let blind_key = req
                        .cache_key
                        .and_then(crate::tool_routing::BlindCacheKey::parse);
                    let (tool_name, release) = req
                        .contract
                        .and_then(super::parse_ws_contract_pair)
                        .map(|(t, r)| (t, r.unwrap_or("runtime")))
                        .unwrap_or(("generic", "generic"));
                    let synthetic = crate::tool_routing::RequestContract {
                        tool: crate::tool_routing::ToolId::new(tool_name),
                        release: release.to_string(),
                        run_id: Some(rid.to_string()),
                        tenant_id: Some(tenant_scope.to_string()),
                        priority: crate::tool_routing::RequestPriority::Interactive,
                        zdr: blind_key.is_some(),
                        cache_ttl_secs: ttl_secs,
                        schema_hints: None,
                        run_generation,
                    };
                    let sp = SessionPrefix {
                        contract: std::borrow::Cow::Owned(synthetic),
                        image_hashes: Vec::new(),
                        mrope: mrope_positions(&pos_all, &pos_all, &pos_all),
                        save: false,
                        blind_key: blind_key.as_ref(),
                        cache_turn: None,
                    };
                    let sess_hit = self
                        .lookup_session_state(&sp, tokens, &compat_ctx)
                        .map(Arc::new);
                    let tier = if blind_key.is_some() {
                        "l2_blind"
                    } else {
                        "l2_session"
                    };
                    consider(tier, false, sess_hit);
                }
            }

            if allow_cache_write {
                let static_hit = self
                    .static_prefix_cache
                    .lookup_prefix_inclusive(tenant_id, tokens, now)
                    .cloned();
                consider("l2_static", false, static_hit);

                let radix_hit = self
                    .unified_radix_cache
                    .lookup_longest_inclusive(tenant_id, tokens, now)
                    .map(|hit| Arc::clone(hit.ssm_slot_data));
                consider("l2_radix", false, radix_hit);
            }

            if let Some((tier, is_l1, state)) = best {
                let depth = state.header().prompt_token_len;
                let t_rest = Instant::now();
                let rest_res = if is_l1 {
                    self.restore_tool_state(&state)
                } else {
                    self.restore_session_state(&state)
                };
                match rest_res {
                    Ok(()) => {
                        restore_ms = t_rest.elapsed().as_secs_f64() * 1000.0;
                        restored_tier = Some(tier);
                        let ring_id = dflash2_static_prefix_ring_id(tenant_id, &tokens[..depth]);
                        self.dflash2_begin_request(Some(&ring_id))?;
                        depth
                    }
                    Err(err) => {
                        warn!(error = %err, tier, "WS prefix restore failed; falling back to clean prefill");
                        self.reset_request_state()?;
                        self.dflash2_begin_request(None)?;
                        0
                    }
                }
            } else {
                self.reset_request_state()?;
                self.dflash2_begin_request(None)?;
                0
            }
        };

        self.vram_state_clean_key = None;
        self.live_single_prefix = None;
        let reused_tokens = start;
        let prefilled_tokens = total_tokens.saturating_sub(start);

        let aligned_radix_end = (total_tokens / qwen4_core::DEFAULT_PAGE_SIZE)
            * qwen4_core::DEFAULT_PAGE_SIZE;
        // Split at `aligned_radix_end` when saving a snapshot or when a draft adds >= 16
        // tokens (1 exact FP8 KV page) so `unified_radix_cache` holds a 16-token-aligned
        // checkpoint for backspace recovery and multi-tenant concurrent reuse.
        let mut radix_split = if allow_cache_write
            && aligned_radix_end > start
            && (cache_snapshot || prefilled_tokens >= super::WS_DRAFT_RADIX_CHECKPOINT_MIN_TOKENS)
        {
            Some(aligned_radix_end)
        } else {
            None
        };

        let pos_all: Vec<i32> = (0..total_tokens as i32).collect();
        let t_prefill = Instant::now();
        let engram_rt = self.ssd_engram.clone();
        let engram_pause = WarmupPauseGuard::new(move |paused| {
            if let Some(rt) = &engram_rt {
                rt.pause_warmup(paused);
            }
        });
        self.ecu_supervisor
            .set_workload_regime(crate::adaptive_ecu::WorkloadRegime::ComputePrefill);

        while start < total_tokens {
            let pf_chunk = self
                .ecu_supervisor
                .power_policy()
                .prefill_chunk_cap(self.max_prefill_chunk, self.ecu_supervisor.snapshot().temp_c)
                .max(1);
            let end = (start + pf_chunk)
                .min(total_tokens)
                .min(radix_split.unwrap_or(usize::MAX));
            let b = end - start;
            self.dispatch_40_layers(&ForwardStep {
                tokens: &tokens[start..end],
                pos_t: &pos_all[start..end],
                pos_h: &pos_all[start..end],
                pos_w: &pos_all[start..end],
                mm_embeds_ptr: 0,
                mm_slots: None,
                engram_history: &tokens[..end],
                engram_prefix_len: start,
                start_pos: start as i32,
                lm_head_mode: LmHeadMode::Skip,
                record_ckpts: false,
            })?;
            if self.dflash2.is_some() {
                self.dflash2_ingest_forward(start, b, total_tokens)?;
            }
            self.cur_pos = end as i32;
            self.next_rope_pos = end as i32;
            if radix_split == Some(end) {
                radix_split = None;
                let save_static_here = cache_snapshot && end == total_tokens;
                let save_draft_here = allow_cache_write && session_id.is_some() && end == total_tokens;
                if self.capture_ws_prefix_checkpoint(&super::WsPrefixCheckpointSpec {
                    tenant_id,
                    run_id: req.run_id,
                    run_generation: req.run_generation,
                    session_id,
                    tokens: &tokens[..end],
                    ttl_secs,
                    save_static: save_static_here,
                    save_radix: true,
                    save_draft_resident: save_draft_here,
                }) {
                    cached_snapshot = true;
                }
            }
            start = end;
        }
        drop(engram_pause);
        self.backend.synchronize()?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        self.cur_pos = total_tokens as i32;
        self.next_rope_pos = total_tokens as i32;

        if allow_cache_write
            && (cache_snapshot || (session_id.is_some() && prefilled_tokens >= super::WS_DRAFT_RADIX_CHECKPOINT_MIN_TOKENS))
            && aligned_radix_end != total_tokens
            && self.capture_ws_prefix_checkpoint(&super::WsPrefixCheckpointSpec {
                tenant_id,
                run_id: req.run_id,
                run_generation: req.run_generation,
                session_id,
                tokens,
                ttl_secs,
                save_static: cache_snapshot,
                save_radix: false,
                save_draft_resident: session_id.is_some(),
            })
        {
            cached_snapshot = true;
        }

        if allow_cache_write {
            self.live_single_prefix = Some(super::LiveSinglePrefix {
                tokens: tokens.to_vec(),
                next_rope_pos: total_tokens as i32,
                tenant_scope: tenant_id.map(str::to_string),
                run_id: req.run_id.map(str::to_string),
                weights_fingerprint: self.weights_fingerprint,
                expires_at: Instant::now().checked_add(ttl),
            });
        }

        Ok(super::PrefixPrefillStats {
            total_tokens,
            reused_tokens,
            prefilled_tokens,
            cached_snapshot,
            used_live_vram,
            prefill_ms,
            restore_ms,
            cache_tier: Some(restored_tier.unwrap_or("cold").to_string()),
        })
    }
}
