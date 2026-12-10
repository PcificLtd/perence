use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use qwen4_cache::{
    FrozenToolState, ToolStateKey,
};
use qwen4_core::{
    FULL_ATTENTION_INTERVAL, HIDDEN_SIZE, KvCacheDType, NUM_LAYERS, VOCAB_SIZE,
};
use qwen4_kernels::backend::UmaDeviceOrVmmBuffer;
use qwen4_kernels::CapturedGraph;
use qwen4_weights::{
    EngramCachePolicy, SsdEngramRuntime,
};
use tracing::{info, warn};

use crate::qwen4_sampler::{SamplingParams, TokenDistribution, TokenSampler};
use crate::qwen4_tokenizer::{
    ENDOFTEXT_ID, IM_END_ID, IMAGE_PAD_ID, StreamingUtf8Decoder,
};
use crate::tool_routing::{
    SuffixDraftMatcher, static_tool_json_boilerplate_with_ext,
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
use super::moe_and_layers::*;



impl LiveQwen4Engine {

    /// End-of-turn readback, after the last token reached the client: on GB10 UMA, reads the
    /// 96 KiB stamp ring and 40 KiB `[40, 256]` MoE histogram directly from zero-copy
    /// `HOST_NUMA` VMM with zero pageable allocations and zero copy-engine DtoH transfers; on
    /// discrete GPUs, issues two async copies and one sync.
    pub(in crate::gpu_engine) fn read_turn_gpu_readback(
        &self,
    ) -> Result<(Vec<crate::telemetry::GpuRoundStamp>, Vec<u32>)> {
        if self.gpu_trace.is_none() && self.moe_hist.is_none() {
            return Ok((Vec::new(), Vec::new()));
        }
        let trace_zero_copy = self
            .gpu_trace
            .as_ref()
            .is_none_or(|t| t.ring.is_host_numa_vmm());
        let moe_zero_copy = self
            .moe_hist
            .as_ref()
            .is_none_or(UmaDeviceOrVmmBuffer::is_host_numa_vmm);
        if trace_zero_copy && moe_zero_copy {
            self.backend.synchronize()?;
            let ring_slice = self
                .gpu_trace
                .as_ref()
                .and_then(|t| t.ring.host_slice())
                .map(|s| &s[..TRACE_RING_STAMP_BYTES.min(s.len())])
                .unwrap_or(&[]);
            let hist_slice = self
                .moe_hist
                .as_ref()
                .and_then(UmaDeviceOrVmmBuffer::host_slice)
                .unwrap_or(&[]);
            return Ok(decode_turn_gpu_readback(ring_slice, hist_slice));
        }
        let stream = self.backend.raw_stream();
        let mut ring = vec![0u8; self.gpu_trace.as_ref().map_or(0, |_| TRACE_RING_STAMP_BYTES)];
        let mut hist = vec![0u8; self.moe_hist.as_ref().map_or(0, UmaDeviceOrVmmBuffer::bytes)];
        if let Some(ref trace) = self.gpu_trace {
            self.mem_ops
                .memcpy_dtoh_async(&mut ring, trace.ring.device_ptr(), stream)?;
        }
        if let Some(ref moe) = self.moe_hist {
            self.mem_ops.memcpy_dtoh_async(&mut hist, moe.device_ptr(), stream)?;
        }
        self.backend.synchronize()?;
        Ok(decode_turn_gpu_readback(&ring, &hist))
    }

    /// Captures ONE single unbroken 40-layer FP8 `_devpos` CUDA Graph for `(batch_size, ssm_bank)`
    /// covering `embed_tokens_to_hc4` -> all 40 layers (including Layer-1 PLE/Engram, V9
    /// ping-pong `S_live -> S_alt` + compact replay logs for `batch_size >= 2`, and all 10
    /// multi-split FP8 `_devpos` full-attention layers) -> `final_hc` -> 170-SM fused Top-K
    /// `lm_head` + softmax/filter + on-GPU speculative verification (`out_mode`).
    pub(in crate::gpu_engine) fn capture_single_decode_graph(
        &mut self,
        batch_size: usize,
        out_mode: DecodeOutputMode,
        ssm_bank: usize,
    ) -> Result<CapturedGraph> {
        self.capture_single_decode_graph_inner(batch_size, out_mode, ssm_bank, false, false)
    }

    pub(in crate::gpu_engine) fn capture_single_decode_graph_inner(
        &mut self,
        batch_size: usize,
        out_mode: DecodeOutputMode,
        ssm_bank: usize,
        long_ctx_gqa_decode: bool,
        use_qsa_sparse: bool,
    ) -> Result<CapturedGraph> {
        self.backend.synchronize()?;
        let stream = self.backend.raw_stream();
        let mut ctx = self.dense_ctx();
        ctx.long_ctx_gqa_decode = long_ctx_gqa_decode;
        let b_i32 = batch_size as i32;
        let pos_ptr = self.scratch.d_decode_ctrl.device_ptr() + DECODE_CTRL_POS_BYTE_OFF as u64;
        let pos_ptrs = (pos_ptr, pos_ptr, pos_ptr);
        let d_seq_pos_ptr =
            self.scratch.d_decode_ctrl.device_ptr() + DECODE_CTRL_SEQ_POS_BYTE_OFF as u64;
        let record_ckpts = batch_size >= 2 && self.ckpt_bank.is_some();
        let use_fused_topk = self.can_use_fused_nvfp4_lmhead_topk();

        self.backend.begin_graph_capture()?;
        let cap_res: Result<()> = (|| {
            self.launch_verify_begin_stamp()?;
            let mut p_emb = self.embed_tokens.device_ptr();
            let mut p_tok =
                self.scratch.d_decode_ctrl.device_ptr() + DECODE_CTRL_TOKS_BYTE_OFF as u64;
            let mut p_hc = self.scratch.hc_streams.device_ptr();
            let mut b_arg = b_i32;
            // SAFETY: Kernel arguments match `embed_tokens_to_hc4`.
            unsafe {
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut u64).cast(),
                    (&mut p_tok as *mut u64).cast(),
                    (&mut p_hc as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.embed_tokens_to_hc4.launch(
                    (batch_size as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }

            let mut hc_state = HcPingPongState::primary();
            let ple_active = self.ssd_engram.is_some() && self.ple_layer1.is_some();

            // Layer 0 (linear attention). Skip fusing exit into Layer 1 when PLE mutates hc_streams in between.
            let layer0_next_hc = if ple_active {
                None
            } else {
                Some(&self.layers[1].attn_hc)
            };
            dispatch_layer(
                &ctx,
                &self.layers[0],
                layer0_next_hc,
                &self.scratch,
                (b_i32, 0),
                self.linear_ckpt_ctx(0, ssm_bank, record_ckpts),
                &mut hc_state,
            )?;

            // Optional Layer-1 SSD Engram dequant + PLE (`hc_streams` is always in-place!).
            if let (Some(rt), Some(ple)) = (&self.ssd_engram, &self.ple_layer1) {
                debug_assert!(!hc_state.next_norm_down_done);
                if let Some(ref desc) = self.engram_ats_gpu
                    && desc.vram_resident
                {
                    self.launch_engram_gpu_gather_on_stream(desc, b_i32, stream)?;
                } else if let Some(ref deq_fn) = self.kernels.dequant_fp8_engram_to_f32 {
                    let mut p_src = self.scratch.d_engram_fp8.device_ptr();
                    let mut p_dst = self.scratch.ple_engram_in.device_ptr();
                    let mut ws = rt.weight_scale();
                    let needed = batch_size * HIDDEN_SIZE;
                    let mut tot = needed as i32;
                    // SAFETY: Kernel arguments match `dequant_fp8_engram_to_f32`.
                    unsafe {
                        let mut args: [*mut c_void; 4] = [
                            (&mut p_src as *mut u64).cast(),
                            (&mut p_dst as *mut u64).cast(),
                            (&mut ws as *mut f32).cast(),
                            (&mut tot as *mut i32).cast(),
                        ];
                        deq_fn.launch(
                            (((needed / 16) as u32).div_ceil(256).max(1), 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                dispatch_ple_engram_layer1(&ctx, ple, &self.scratch, b_i32)?;
            }

            // Layers 1..40: linear layers + `_devpos` multi-split FP8 full-attention layers.
            let mut full_idx = 0usize;
            for l in 1..self.layers.len() {
                let layer = &self.layers[l];
                let next_hc = if l + 1 < self.layers.len() {
                    Some(&self.layers[l + 1].attn_hc)
                } else {
                    Some(&self.final_hc)
                };
                match &layer.attn {
                    AttnGpu::Linear(_) => {
                        dispatch_layer(
                            &ctx,
                            layer,
                            next_hc,
                            &self.scratch,
                            (b_i32, 0),
                            self.linear_ckpt_ctx(l, ssm_bank, record_ckpts),
                            &mut hc_state,
                        )?;
                    }
                    AttnGpu::Full(fa) => {
                        let qsa_ctx = if use_qsa_sparse {
                            self.wave3c.qsa.as_ref().map(|q| q.layer_ctx(full_idx, true))
                        } else {
                            None
                        };
                        full_idx += 1;
                        dispatch_full_layer_pre_attn(
                            &ctx,
                            layer,
                            &self.scratch,
                            b_i32,
                            &mut hc_state,
                        )?;
                        let attn_out_fp16 = dispatch_full_attn_core_devpos(
                            &ctx,
                            fa,
                            &self.scratch,
                            pos_ptrs,
                            d_seq_pos_ptr,
                            b_i32,
                            qsa_ctx.as_ref(),
                        )?;
                        dispatch_full_layer_post_attn(
                            &ctx,
                            layer,
                            next_hc,
                            &self.scratch,
                            attn_out_fp16,
                            b_i32,
                            &mut hc_state,
                        )?;
                    }
                }
            }

            // Final HC mixer + fused Top-K lm_head / softmax / verify (leaves `scratch.hc_streams` intact for MTP!).
            let final_x_fp16 =
                launch_hc_mix(&ctx, &self.final_hc, &self.scratch, b_i32, &mut hc_state)?;
            match out_mode {
                DecodeOutputMode::LogitsOnly => {
                    launch_dense_with_fp16x(
                        &ctx,
                        &self.lm_head,
                        self.scratch.x_in.device_ptr(),
                        final_x_fp16,
                        self.scratch.logits.device_ptr(),
                        b_i32,
                    )?;
                }
                DecodeOutputMode::GpuGreedyTop1 => {
                    if use_fused_topk
                        && dispatch_fused_lmhead_topk(
                            &ctx,
                            &self.lm_head,
                            &self.scratch,
                            (self.scratch.x_in.device_ptr(), final_x_fp16),
                            b_i32,
                            1,
                        )?
                    {
                        let sampled_out = if batch_size == 1 {
                            self.scratch.argmax_out_ids.device_ptr()
                        } else {
                            0u64
                        };
                        dispatch_topk_softmax_filter_reduce(
                            &ctx,
                            &self.scratch,
                            ctx.sm_grid.full_lmhead_partials,
                            1,
                            0,
                            (
                                self.scratch.target_topk_ids.device_ptr(),
                                self.scratch.target_topk_probs.device_ptr(),
                                self.scratch.target_topk_lens.device_ptr(),
                                sampled_out,
                            ),
                            b_i32,
                        )?;
                        if batch_size >= 2 {
                            dispatch_gpu_mtp_stochastic_verify(
                                &ctx,
                                &self.scratch,
                                (batch_size - 1) as i32,
                                false,
                            )?;
                        }
                    } else {
                        launch_dense_with_fp16x(
                            &ctx,
                            &self.lm_head,
                            self.scratch.x_in.device_ptr(),
                            final_x_fp16,
                            self.scratch.logits.device_ptr(),
                            b_i32,
                        )?;
                        dispatch_gpu_argmax(
                            &ctx,
                            &self.scratch,
                            self.scratch.argmax_out_ids.device_ptr(),
                            b_i32,
                        )?;
                        if batch_size >= 2 {
                            dispatch_gpu_mtp_greedy_verify(
                                &ctx,
                                &self.scratch,
                                (batch_size - 1) as i32,
                            )?;
                        }
                    }
                }
                DecodeOutputMode::GpuStochasticTop32 => {
                    let ok = dispatch_fused_lmhead_topk(
                        &ctx,
                        &self.lm_head,
                        &self.scratch,
                        (self.scratch.x_in.device_ptr(), final_x_fp16),
                        b_i32,
                        LMHEAD_TOPK_MAX_K as i32,
                    )?;
                    if !ok {
                        bail!(
                            "GpuStochasticTop32 graph capture requires NVFP4 lm_head + V8 topk kernels"
                        );
                    }
                    self.dispatch_stoch_reduce_and_verify(&ctx, batch_size)?;
                }
            }
            debug_assert!(!hc_state.next_norm_down_done);
            Ok(())
        })();
        let graph = self.backend.end_graph_capture()?;
        cap_res?;
        Ok(graph)
    }

    /// V15 Batch 7D: Captures an unbroken 40-layer FP8 CUDA Graph for `B = 8` 6+1 tree
    /// verification (`[anchor, d0..d5, alt_d0]`):
    /// - Layer 0..39 GDN & Full-Attention run with `ctx.tree_alt7 = true` (Row 7 forks from Row 0).
    /// - Layer-1 PLE isolates Row 0 (`ple_conv_row0`), primary Rows 1..6 (`ple_conv_primary`),
    ///   and alt Row 7 (`ple_conv_alt7`), leaving live `ple.conv_state == ple_conv_primary`.
    /// - Output tail writes `argmax_out_ids[0..8]` (greedy) or `target_topk_{ids,probs,lens}[0..8]`
    ///   (stochastic) without linear `dispatch_gpu_mtp_stochastic_verify`.
    pub(in crate::gpu_engine) fn capture_tree_verify_b8_graph(
        &mut self,
        ssm_bank: usize,
        is_stoch: bool,
    ) -> Result<CapturedGraph> {
        self.backend.synchronize()?;
        let stream = self.backend.raw_stream();
        let mut ctx = self.dense_ctx();
        ctx.tree_alt7 = true;
        let b_i32 = 8i32;
        let pos_ptr = self.scratch.d_decode_ctrl.device_ptr() + DECODE_CTRL_POS_BYTE_OFF as u64;
        let pos_ptrs = (pos_ptr, pos_ptr, pos_ptr);
        let d_seq_pos_ptr =
            self.scratch.d_decode_ctrl.device_ptr() + DECODE_CTRL_SEQ_POS_BYTE_OFF as u64;
        if self.ckpt_bank.is_none() {
            bail!("capture_tree_verify_b8_graph requires RecurrentCheckpointBank");
        }
        if !self.can_use_fused_nvfp4_lmhead_topk() {
            bail!("capture_tree_verify_b8_graph requires NVFP4 lm_head + V8 topk kernels");
        }

        self.backend.begin_graph_capture()?;
        let cap_res: Result<()> = (|| {
            self.launch_verify_begin_stamp()?;
            let mut p_emb = self.embed_tokens.device_ptr();
            let mut p_tok =
                self.scratch.d_decode_ctrl.device_ptr() + DECODE_CTRL_TOKS_BYTE_OFF as u64;
            let mut p_hc = self.scratch.hc_streams.device_ptr();
            let mut b_arg = b_i32;
            // SAFETY: Kernel arguments match `embed_tokens_to_hc4`.
            unsafe {
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut u64).cast(),
                    (&mut p_tok as *mut u64).cast(),
                    (&mut p_hc as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.embed_tokens_to_hc4.launch(
                    (8u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }

            let mut hc_state = HcPingPongState::primary();
            let ple_active = self.ssd_engram.is_some() && self.ple_layer1.is_some();
            let layer0_next_hc = if ple_active {
                None
            } else {
                Some(&self.layers[1].attn_hc)
            };
            dispatch_layer(
                &ctx,
                &self.layers[0],
                layer0_next_hc,
                &self.scratch,
                (b_i32, 0),
                self.linear_ckpt_ctx(0, ssm_bank, true),
                &mut hc_state,
            )?;

            if let (Some(rt), Some(ple)) = (&self.ssd_engram, &self.ple_layer1) {
                debug_assert!(!hc_state.next_norm_down_done);
                if let Some(ref desc) = self.engram_ats_gpu
                    && desc.vram_resident
                {
                    self.launch_engram_gpu_gather_on_stream(desc, 8, stream)?;
                } else if let Some(ref deq_fn) = self.kernels.dequant_fp8_engram_to_f32 {
                    let mut p_src = self.scratch.d_engram_fp8.device_ptr();
                    let mut p_dst = self.scratch.ple_engram_in.device_ptr();
                    let mut ws = rt.weight_scale();
                    let needed = 8 * HIDDEN_SIZE;
                    let mut tot = needed as i32;
                    // SAFETY: Kernel arguments match `dequant_fp8_engram_to_f32`.
                    unsafe {
                        let mut args: [*mut c_void; 4] = [
                            (&mut p_src as *mut u64).cast(),
                            (&mut p_dst as *mut u64).cast(),
                            (&mut ws as *mut f32).cast(),
                            (&mut tot as *mut i32).cast(),
                        ];
                        deq_fn.launch(
                            (((needed / 16) as u32).div_ceil(256).max(1), 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                let bank = self.ckpt_bank.as_ref().expect("ckpt_bank checked");
                let (Some(ple_r0), Some(ple_prim), Some(ple_alt7)) = (
                    bank.ple_conv_row0.as_ref(),
                    bank.ple_conv_primary.as_ref(),
                    bank.ple_conv_alt7.as_ref(),
                ) else {
                    bail!("capture_tree_verify_b8_graph requires PLE tree conv scratch");
                };
                launch_ple_projections(&ctx, ple, &self.scratch, 8)?;
                dispatch_ple_engram_conv_offset(&ctx, ple, &self.scratch, 0, 1)?;
                self.mem_ops.memcpy_dtod_async(
                    ple_r0.device_ptr(),
                    ple.conv_state.device_ptr(),
                    PLE_CONV_STATE_BYTES,
                    stream,
                )?;
                dispatch_ple_engram_conv_offset(&ctx, ple, &self.scratch, 1, 6)?;
                self.mem_ops.memcpy_dtod_async(
                    ple_prim.device_ptr(),
                    ple.conv_state.device_ptr(),
                    PLE_CONV_STATE_BYTES,
                    stream,
                )?;
                self.mem_ops.memcpy_dtod_async(
                    ple.conv_state.device_ptr(),
                    ple_r0.device_ptr(),
                    PLE_CONV_STATE_BYTES,
                    stream,
                )?;
                dispatch_ple_engram_conv_offset(&ctx, ple, &self.scratch, 7, 1)?;
                self.mem_ops.memcpy_dtod_async(
                    ple_alt7.device_ptr(),
                    ple.conv_state.device_ptr(),
                    PLE_CONV_STATE_BYTES,
                    stream,
                )?;
                self.mem_ops.memcpy_dtod_async(
                    ple.conv_state.device_ptr(),
                    ple_prim.device_ptr(),
                    PLE_CONV_STATE_BYTES,
                    stream,
                )?;
            }

            for l in 1..self.layers.len() {
                let layer = &self.layers[l];
                let next_hc = if l + 1 < self.layers.len() {
                    Some(&self.layers[l + 1].attn_hc)
                } else {
                    Some(&self.final_hc)
                };
                match &layer.attn {
                    AttnGpu::Linear(_) => {
                        dispatch_layer(
                            &ctx,
                            layer,
                            next_hc,
                            &self.scratch,
                            (b_i32, 0),
                            self.linear_ckpt_ctx(l, ssm_bank, true),
                            &mut hc_state,
                        )?;
                    }
                    AttnGpu::Full(fa) => {
                        dispatch_full_layer_pre_attn(
                            &ctx,
                            layer,
                            &self.scratch,
                            b_i32,
                            &mut hc_state,
                        )?;
                        let attn_out_fp16 = dispatch_full_attn_core_devpos(
                            &ctx,
                            fa,
                            &self.scratch,
                            pos_ptrs,
                            d_seq_pos_ptr,
                            b_i32,
                            None,
                        )?;
                        dispatch_full_layer_post_attn(
                            &ctx,
                            layer,
                            next_hc,
                            &self.scratch,
                            attn_out_fp16,
                            b_i32,
                            &mut hc_state,
                        )?;
                    }
                }
            }

            let final_x_fp16 =
                launch_hc_mix(&ctx, &self.final_hc, &self.scratch, b_i32, &mut hc_state)?;
            let k_out = if is_stoch { LMHEAD_TOPK_MAX_K as i32 } else { 1 };
            let ok = dispatch_fused_lmhead_topk(
                &ctx,
                &self.lm_head,
                &self.scratch,
                (self.scratch.x_in.device_ptr(), final_x_fp16),
                b_i32,
                k_out,
            )?;
            if !ok {
                bail!("capture_tree_verify_b8_graph: dispatch_fused_lmhead_topk returned false");
            }
            let sampled_out = if is_stoch {
                0u64
            } else {
                self.scratch.argmax_out_ids.device_ptr()
            };
            dispatch_topk_softmax_filter_reduce(
                &ctx,
                &self.scratch,
                ctx.sm_grid.full_lmhead_partials,
                k_out,
                0,
                (
                    self.scratch.target_topk_ids.device_ptr(),
                    self.scratch.target_topk_probs.device_ptr(),
                    self.scratch.target_topk_lens.device_ptr(),
                    sampled_out,
                ),
                b_i32,
            )?;
            debug_assert!(!hc_state.next_norm_down_done);
            Ok(())
        })();
        let graph = self.backend.end_graph_capture()?;
        cap_res?;
        Ok(graph)
    }

    /// Emits one MTP step (`embed + pre_fc_norm + fc_emb/fc_hid + mtp.layers.0 + optional final_hc + lm_head`)
    /// into an active CUDA Graph capture stream. Uses V9's 2-launch fused prologue
    /// (`fused_mtp_embed_and_norm_fp16_sm120` + `fused_mtp_fc_add_hc_sm120`) whenever available!
    pub(in crate::gpu_engine) fn emit_mtp_step_in_capture(
        &self,
        ctx: &DenseCtx<'_>,
        mtp: &MtpGpu,
        mtp_fa: &FullAttnGpu,
        spec: MtpStepCaptureSpec,
    ) -> Result<()> {
        let stream = ctx.stream;
        let sync_b = spec.sync_b;
        let b_i32 = sync_b as i32;
        let mut b_arg = b_i32;
        let mut eps = 1e-6f32;
        let shortlist_pair = self
            .lm_head_shortlist_ids
            .as_ref()
            .map(|b| (b.device_ptr(), self.shortlist_ids_host.len() as i32));
        let use_fused_topk = self.can_use_fused_nvfp4_lmhead_topk();

        // 1..3. V9/V10 2-launch fused MTP prologue (`fused_mtp_embed_and_norm_fp16_sm120` +
        //       `fused_mtp_fc_add_hc_b1_sm120` at `sync_b == 1` or `fused_mtp_fc_add_hc_sm120`),
        //       falling back cleanly to 7-launch prologue.
        let fc_add_fn_opt = if should_use_v10_mtp_fc_add_hc_b1(
            sync_b,
            self.kernels.fused_mtp_fc_add_hc_b1_sm120.is_some(),
        ) {
            self.kernels.fused_mtp_fc_add_hc_b1_sm120.as_ref()
        } else {
            self.kernels.fused_mtp_fc_add_hc_sm120.as_ref()
        };
        if let (
            Some(emb_norm_fn),
            Some(fc_add_fn),
            DenseWeight::Nvfp4 {
                w: emb_w,
                scales: emb_sc,
                tensor_scale: emb_ts,
                ..
            },
            DenseWeight::Nvfp4 {
                w: hid_w,
                scales: hid_sc,
                tensor_scale: hid_ts,
                ..
            },
        ) = (
            self.kernels.fused_mtp_embed_and_norm_fp16_sm120.as_ref(),
            fc_add_fn_opt,
            &mtp.fc_embedding,
            &mtp.fc_hidden,
        ) && self.use_sm120
        {
            let mut p_emb_w = self.embed_tokens.device_ptr();
            let mut p_tok = spec.tok_ptr;
            let mut p_hc = self.scratch.hc_streams.device_ptr();
            let mut p_nw_e = mtp.pre_fc_norm_embedding.device_ptr();
            let mut p_nw_h = mtp.pre_fc_norm_hidden.device_ptr();
            // Disjoint FP16 staging buffers (both unused before `mtp.layer0`):
            // `attn_out` (>= 8 * 4096 * 4 B) holds `emb_norm_fp16 [sync_b, 2048]`,
            // `x_bf16_tmp` (>= 8 * 8192 * 2 B) holds `hid_norm_fp16 [sync_b, 4, 2048]`.
            let mut p_emb_fp16 = self.scratch.attn_out.device_ptr();
            let mut p_hid_fp16 = self.scratch.x_bf16_tmp.device_ptr();
            let mut dev_ctrl_flag = i32::from(spec.use_dev_tok_from_ctrl);
            // SAFETY: Kernel arguments match `fused_mtp_embed_and_norm_fp16_sm120` (10 args).
            unsafe {
                let mut k_args: [*mut c_void; 10] = [
                    (&mut p_emb_w as *mut u64).cast(),
                    (&mut p_tok as *mut u64).cast(),
                    (&mut p_hc as *mut u64).cast(),
                    (&mut p_nw_e as *mut u64).cast(),
                    (&mut p_nw_h as *mut u64).cast(),
                    (&mut p_emb_fp16 as *mut u64).cast(),
                    (&mut p_hid_fp16 as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut dev_ctrl_flag as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    emb_norm_fn,
                    ((sync_b as u32) * 4, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    self.use_pdl,
                    &mut k_args,
                )?;
            }

            let mut p_we_u8 = emb_w.device_ptr();
            let mut p_we_sc = emb_sc.device_ptr();
            let mut e_ts = *emb_ts;
            let mut p_wh_u8 = hid_w.device_ptr();
            let mut p_wh_sc = hid_sc.device_ptr();
            let mut h_ts = *hid_ts;
            // SAFETY: Kernel arguments match `fused_mtp_fc_add_hc_sm120` (10 args).
            unsafe {
                let mut k_args: [*mut c_void; 10] = [
                    (&mut p_we_u8 as *mut u64).cast(),
                    (&mut p_we_sc as *mut u64).cast(),
                    (&mut e_ts as *mut f32).cast(),
                    (&mut p_wh_u8 as *mut u64).cast(),
                    (&mut p_wh_sc as *mut u64).cast(),
                    (&mut h_ts as *mut f32).cast(),
                    (&mut p_emb_fp16 as *mut u64).cast(),
                    (&mut p_hid_fp16 as *mut u64).cast(),
                    (&mut p_hc as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    fc_add_fn,
                    (512, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    self.use_pdl,
                    &mut k_args,
                )?;
            }
        } else {
            // 1. Embed `tok_ptr[0..sync_b]` -> `qkv_buf[0..sync_b, 4, 2048]`.
            let mut p_emb = self.embed_tokens.device_ptr();
            let mut p_tok = spec.tok_ptr;
            let mut p_tmp4 = self.scratch.qkv_buf.device_ptr();
            // SAFETY: Kernel arguments match `embed_tokens_to_hc4`.
            unsafe {
                let mut k_args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut u64).cast(),
                    (&mut p_tok as *mut u64).cast(),
                    (&mut p_tmp4 as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.embed_tokens_to_hc4.launch(
                    (sync_b as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut k_args,
                )?;
            }

            let mut emb_src = if sync_b == 1 {
                self.scratch.qkv_buf.device_ptr()
            } else {
                let row_bytes = HIDDEN_SIZE * 4;
                for t in 0..sync_b {
                    let dst = self.scratch.x_in.device_ptr() + (t * row_bytes) as u64;
                    let src = self.scratch.qkv_buf.device_ptr() + (t * HC_STREAM_BYTES) as u64;
                    self.mem_ops
                        .memcpy_dtod_async(dst, src, row_bytes, stream)?;
                }
                self.scratch.x_in.device_ptr()
            };

            let mut p_nw_e = mtp.pre_fc_norm_embedding.device_ptr();
            let mut p_norm_e = self.scratch.attn_out.device_ptr();
            // SAFETY: Kernel arguments match `gemma_rmsnorm_2048`.
            unsafe {
                let mut k_args: [*mut c_void; 5] = [
                    (&mut emb_src as *mut u64).cast(),
                    (&mut p_nw_e as *mut u64).cast(),
                    (&mut p_norm_e as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.gemma_rmsnorm_2048.launch(
                    (sync_b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut k_args,
                )?;
            }
            launch_dense(
                ctx,
                &mtp.fc_embedding,
                self.scratch.attn_out.device_ptr(),
                self.scratch.block_out.device_ptr(),
                b_i32,
            )?;

            // 2. `pre_fc_norm_hidden` on `hc_streams[0..sync_b]` -> `fc_hidden(sync_b * 4)` -> `hc_up`.
            let mut p_hc_src = self.scratch.hc_streams.device_ptr();
            let mut p_nw_h = mtp.pre_fc_norm_hidden.device_ptr();
            let mut p_norm_h = self.scratch.hc_normed.device_ptr();
            // SAFETY: Kernel arguments match `grouped_gemma_rmsnorm_8192`.
            unsafe {
                let mut k_args: [*mut c_void; 5] = [
                    (&mut p_hc_src as *mut u64).cast(),
                    (&mut p_nw_h as *mut u64).cast(),
                    (&mut p_norm_h as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.grouped_gemma_rmsnorm_8192.launch(
                    (sync_b as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut k_args,
                )?;
            }
            launch_mtp_fc_hidden(
                ctx,
                &mtp.fc_hidden,
                self.scratch.hc_normed.device_ptr(),
                self.scratch.hc_up.device_ptr(),
                b_i32 * 4,
            )?;

            // 3. Broadcast-add `block_out` + `hc_up` -> `hc_streams`.
            let mut p_fe = self.scratch.block_out.device_ptr();
            let mut p_fh = self.scratch.hc_up.device_ptr();
            let mut p_hc = self.scratch.hc_streams.device_ptr();
            // SAFETY: Kernel arguments match `mtp_broadcast_add_4x2048`.
            unsafe {
                let mut k_args: [*mut c_void; 4] = [
                    (&mut p_fe as *mut u64).cast(),
                    (&mut p_fh as *mut u64).cast(),
                    (&mut p_hc as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.mtp_broadcast_add_4x2048.launch(
                    (sync_b as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut k_args,
                )?;
            }
        }

        // 4. `mtp.layers.0` with `_devpos` FP8 full attention.
        let mut hc_state = HcPingPongState::primary();
        let mtp_next_hc = if spec.mode != MtpGraphMode::KvSyncOnly && sync_b == 1 {
            Some(&mtp.final_hc)
        } else {
            None
        };
        dispatch_full_layer_pre_attn(ctx, &mtp.layer0, &self.scratch, b_i32, &mut hc_state)?;
        let attn_out_fp16 = dispatch_full_attn_core_devpos(
            ctx,
            mtp_fa,
            &self.scratch,
            spec.pos_ptrs,
            spec.kv_pos_ptr,
            b_i32,
            None,
        )?;
        dispatch_full_layer_post_attn(
            ctx,
            &mtp.layer0,
            mtp_next_hc,
            &self.scratch,
            attn_out_fp16,
            b_i32,
            &mut hc_state,
        )?;

        if spec.mode == MtpGraphMode::KvSyncOnly {
            debug_assert!(!hc_state.next_norm_down_done);
            return Ok(());
        }

        // 5. `mtp.final_hc` (always `b = 1` on token `sync_b - 1`!) -> 170-SM `lm_head` -> Top-K/sample.
        let last_hc =
            self.scratch.hc_streams.device_ptr() + ((sync_b - 1) * HC_STREAM_BYTES) as u64;
        let final_x_fp16 =
            launch_hc_mix_at(ctx, &mtp.final_hc, &self.scratch, last_hc, 1, &mut hc_state)?;
        debug_assert!(!hc_state.next_norm_down_done);

        let (want_shortlist, top_k) = match spec.mode {
            MtpGraphMode::ShortlistGreedy => (true, 1i32),
            MtpGraphMode::FullVocabGreedy => (false, 1i32),
            MtpGraphMode::ShortlistStochastic => (true, LMHEAD_TOPK_MAX_K as i32),
            MtpGraphMode::FullVocabStochastic => (false, LMHEAD_TOPK_MAX_K as i32),
            MtpGraphMode::KvSyncOnly => unreachable!("handled above"),
        };
        if use_fused_topk {
            let used_short_topk = if want_shortlist && let Some(short_pair) = shortlist_pair {
                dispatch_shortlist_lmhead_topk(
                    ctx,
                    &self.lm_head,
                    &self.scratch,
                    (self.scratch.x_in.device_ptr(), final_x_fp16),
                    short_pair,
                    top_k,
                )?
            } else {
                false
            };
            if !used_short_topk {
                let ok = dispatch_fused_lmhead_topk(
                    ctx,
                    &self.lm_head,
                    &self.scratch,
                    (self.scratch.x_in.device_ptr(), final_x_fp16),
                    1,
                    top_k,
                )?;
                if !ok {
                    bail!("MTP fused Top-K graph capture failed to launch lm_head");
                }
            }
            let num_partials = if used_short_topk {
                ctx.sm_grid.shortlist_v16_partials
            } else {
                ctx.sm_grid.full_lmhead_partials
            };
            dispatch_topk_softmax_filter_reduce(
                ctx,
                &self.scratch,
                num_partials,
                top_k,
                spec.rng_substream,
                (
                    self.scratch.mtp_step_topk_ids.device_ptr(),
                    self.scratch.mtp_step_topk_probs.device_ptr(),
                    self.scratch.mtp_step_topk_lens.device_ptr(),
                    spec.out_id_ptr,
                ),
                1,
            )?;
        } else {
            let used_shortlist = if want_shortlist && let Some(short_pair) = shortlist_pair {
                dispatch_shortlist_lm_head_argmax(
                    ctx,
                    &self.lm_head,
                    &self.scratch,
                    (self.scratch.x_in.device_ptr(), final_x_fp16),
                    short_pair,
                    spec.out_id_ptr,
                )?
            } else {
                false
            };
            if !used_shortlist {
                launch_dense_with_fp16x(
                    ctx,
                    &self.lm_head,
                    self.scratch.x_in.device_ptr(),
                    final_x_fp16,
                    self.scratch.logits.device_ptr(),
                    1,
                )?;
                dispatch_gpu_argmax(ctx, &self.scratch, spec.out_id_ptr, 1)?;
            }
        }

        if sync_b > 1 {
            self.mem_ops.memcpy_dtod_async(
                self.scratch.hc_streams.device_ptr(),
                last_hc,
                HC_STREAM_BYTES,
                stream,
            )?;
        }
        Ok(())
    }

    /// Captures ONE single unbroken FP8 `_devpos` CUDA Graph for an MTP step with
    /// `sync_b` in `1..=8` (used for `MtpGraphMode::KvSyncOnly` and legacy non-chained fallback).
    pub(in crate::gpu_engine) fn capture_mtp_sync_graph(
        &mut self,
        sync_b: usize,
        mode: MtpGraphMode,
    ) -> Result<CapturedGraph> {
        if !(1..=MAX_DECODE_BATCH).contains(&sync_b) {
            bail!(
                "capture_mtp_sync_graph requires sync_b in 1..={MAX_DECODE_BATCH}, got {sync_b}"
            );
        }
        let Some(ref mtp) = self.mtp else {
            bail!("capture_mtp_sync_graph called without MTP weights");
        };
        let AttnGpu::Full(ref mtp_fa) = mtp.layer0.attn else {
            bail!("mtp.layer0 must be full attention");
        };
        self.backend.synchronize()?;
        let stream = self.backend.raw_stream();
        let mut ctx = self.dense_ctx();
        ctx.cublas = None;
        ctx.cublaslt_nvfp4 = None;

        let mtp_ctrl_base = self.scratch.d_mtp_ctrl.device_ptr();
        let mtp_ctrl_tok_ptr = mtp_ctrl_base + MTP_CTRL_TOK_BYTE_OFF as u64;
        let (tok_ptr, rope_pos_ptr, kv_pos_ptr) = if sync_b == 1 {
            (
                mtp_ctrl_tok_ptr,
                mtp_ctrl_base + MTP_CTRL_ROPE_POS_BYTE_OFF as u64,
                mtp_ctrl_base + MTP_CTRL_KV_POS_BYTE_OFF as u64,
            )
        } else {
            let sync_base = self.scratch.d_mtp_sync_ctrl.device_ptr();
            (
                sync_base + DECODE_CTRL_TOKS_BYTE_OFF as u64,
                sync_base + DECODE_CTRL_POS_BYTE_OFF as u64,
                sync_base + DECODE_CTRL_SEQ_POS_BYTE_OFF as u64,
            )
        };
        let pos_ptrs = (rope_pos_ptr, rope_pos_ptr, rope_pos_ptr);
        let draft_base = self.scratch.mtp_draft_ids_dev.device_ptr();
        let out_id_ptr = if sync_b == 1 {
            mtp_ctrl_tok_ptr
        } else {
            draft_base
        };

        self.backend.begin_graph_capture()?;
        let cap_res: Result<()> = (|| {
            self.emit_mtp_step_in_capture(
                &ctx,
                mtp,
                mtp_fa,
                MtpStepCaptureSpec {
                    sync_b,
                    tok_ptr,
                    use_dev_tok_from_ctrl: sync_b == 1,
                    pos_ptrs,
                    kv_pos_ptr,
                    mode,
                    rng_substream: 100,
                    out_id_ptr,
                },
            )?;
            if mode != MtpGraphMode::KvSyncOnly && sync_b > 1 {
                self.mem_ops
                    .memcpy_dtod_async(mtp_ctrl_tok_ptr, draft_base, 4, stream)?;
            }
            Ok(())
        })();
        let graph = self.backend.end_graph_capture()?;
        cap_res?;
        Ok(graph)
    }

    /// V12 Single-Graph Multi-Step MTP: captures `sync_b` + `draft_steps` (`1..=4`) in ONE
    /// single `cuGraphLaunch` via `mtp_advance_ctrl_sm120` with ZERO intermediate host copies!
    pub(in crate::gpu_engine) fn capture_mtp_chained_graph(
        &mut self,
        sync_b: usize,
        draft_steps: usize,
        mode: MtpGraphMode,
    ) -> Result<CapturedGraph> {
        if !(1..=MAX_DECODE_BATCH).contains(&sync_b) {
            bail!(
                "capture_mtp_chained_graph requires sync_b in 1..={MAX_DECODE_BATCH}, got {sync_b}"
            );
        }
        if !(1..=4).contains(&draft_steps) {
            bail!("capture_mtp_chained_graph requires draft_steps in 1..=4, got {draft_steps}");
        }
        if mode == MtpGraphMode::KvSyncOnly {
            bail!("capture_mtp_chained_graph does not accept KvSyncOnly");
        }
        let Some(ref mtp) = self.mtp else {
            bail!("capture_mtp_chained_graph called without MTP weights");
        };
        let AttnGpu::Full(ref mtp_fa) = mtp.layer0.attn else {
            bail!("mtp.layer0 must be full attention");
        };
        let Some(adv_fn) = self.kernels.mtp_advance_ctrl_sm120.as_ref() else {
            bail!("capture_mtp_chained_graph requires `mtp_advance_ctrl_sm120`");
        };

        self.backend.synchronize()?;
        let stream = self.backend.raw_stream();
        let mut ctx = self.dense_ctx();
        ctx.cublas = None;
        ctx.cublaslt_nvfp4 = None;

        let is_stochastic = matches!(
            mode,
            MtpGraphMode::FullVocabStochastic | MtpGraphMode::ShortlistStochastic
        );
        let mtp_ctrl_base = self.scratch.d_mtp_ctrl.device_ptr();
        let mtp_ctrl_tok_ptr = mtp_ctrl_base + MTP_CTRL_TOK_BYTE_OFF as u64;
        let mtp_ctrl_rope_ptr = mtp_ctrl_base + MTP_CTRL_ROPE_POS_BYTE_OFF as u64;
        let mtp_ctrl_kv_ptr = mtp_ctrl_base + MTP_CTRL_KV_POS_BYTE_OFF as u64;
        let mtp_ctrl_pos_ptrs = (mtp_ctrl_rope_ptr, mtp_ctrl_rope_ptr, mtp_ctrl_rope_ptr);

        let (step0_tok_ptr, step0_pos_ptrs, step0_kv_ptr) = if sync_b == 1 {
            (mtp_ctrl_tok_ptr, mtp_ctrl_pos_ptrs, mtp_ctrl_kv_ptr)
        } else {
            let sync_base = self.scratch.d_mtp_sync_ctrl.device_ptr();
            let sync_rope = sync_base + DECODE_CTRL_POS_BYTE_OFF as u64;
            (
                sync_base + DECODE_CTRL_TOKS_BYTE_OFF as u64,
                (sync_rope, sync_rope, sync_rope),
                sync_base + DECODE_CTRL_SEQ_POS_BYTE_OFF as u64,
            )
        };

        let sampled_scratch = self.scratch.argmax_out_ids.device_ptr();
        let draft_tokens_ptr = self.scratch.mtp_draft_ids_dev.device_ptr();
        let (step_ids_p, step_probs_p, step_lens_p, draft_ids_p, draft_probs_p, draft_lens_p) =
            if is_stochastic {
                (
                    self.scratch.mtp_step_topk_ids.device_ptr(),
                    self.scratch.mtp_step_topk_probs.device_ptr(),
                    self.scratch.mtp_step_topk_lens.device_ptr(),
                    self.scratch.draft_topk_ids.device_ptr(),
                    self.scratch.draft_topk_probs.device_ptr(),
                    self.scratch.draft_topk_lens.device_ptr(),
                )
            } else {
                (0u64, 0u64, 0u64, 0u64, 0u64, 0u64)
            };

        let launch_advance = |step_idx: i32, adv_delta: i32| -> Result<()> {
            let mut p_ctrl = mtp_ctrl_base;
            let mut p_samp = sampled_scratch;
            let mut p_dtoks = draft_tokens_ptr;
            let mut p_sids = step_ids_p;
            let mut p_sprobs = step_probs_p;
            let mut p_slens = step_lens_p;
            let mut p_dids = draft_ids_p;
            let mut p_dprobs = draft_probs_p;
            let mut p_dlens = draft_lens_p;
            let mut idx_arg = step_idx;
            let mut delta_arg = adv_delta;
            // SAFETY: Kernel arguments match `mtp_advance_ctrl_sm120` (11 args).
            unsafe {
                let mut args: [*mut c_void; 11] = [
                    (&mut p_ctrl as *mut u64).cast(),
                    (&mut p_samp as *mut u64).cast(),
                    (&mut p_dtoks as *mut u64).cast(),
                    (&mut p_sids as *mut u64).cast(),
                    (&mut p_sprobs as *mut u64).cast(),
                    (&mut p_slens as *mut u64).cast(),
                    (&mut p_dids as *mut u64).cast(),
                    (&mut p_dprobs as *mut u64).cast(),
                    (&mut p_dlens as *mut u64).cast(),
                    (&mut idx_arg as *mut i32).cast(),
                    (&mut delta_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    adv_fn,
                    (1, 1, 1),
                    (32, 1, 1),
                    0,
                    stream,
                    self.use_pdl,
                    &mut args,
                )?;
            }
            Ok(())
        };

        self.backend.begin_graph_capture()?;
        let cap_res: Result<()> = (|| {
            // Step 0: sync `sync_b` committed tokens & produce draft 0 + optional Top-K[0].
            self.emit_mtp_step_in_capture(
                &ctx,
                mtp,
                mtp_fa,
                MtpStepCaptureSpec {
                    sync_b,
                    tok_ptr: step0_tok_ptr,
                    use_dev_tok_from_ctrl: sync_b == 1,
                    pos_ptrs: step0_pos_ptrs,
                    kv_pos_ptr: step0_kv_ptr,
                    mode,
                    rng_substream: 100,
                    out_id_ptr: sampled_scratch,
                },
            )?;
            launch_advance(0, sync_b as i32)?;

            // V11 fix: when `sync_b > 1` and chaining `draft_steps >= 2`, Step 0 wrote the
            // latest synced token's hidden state to `hc_streams[sync_b - 1]` while Step 1
            // (`sync_b == 1`) reads `hc_streams[0]`. Copy that 32 KiB slot in-graph!
            if draft_steps > 1 && sync_b > 1 {
                let hc_base = self.scratch.hc_streams.device_ptr();
                self.mem_ops.memcpy_dtod_async(
                    hc_base,
                    hc_base + ((sync_b - 1) * HC_STREAM_BYTES) as u64,
                    HC_STREAM_BYTES,
                    stream,
                )?;
            }

            // Steps 1..draft_steps: each reads `d_mtp_ctrl` + `hc_streams[0]` and advances on-GPU!
            for step in 1..draft_steps {
                self.emit_mtp_step_in_capture(
                    &ctx,
                    mtp,
                    mtp_fa,
                    MtpStepCaptureSpec {
                        sync_b: 1,
                        tok_ptr: mtp_ctrl_tok_ptr,
                        use_dev_tok_from_ctrl: true,
                        pos_ptrs: mtp_ctrl_pos_ptrs,
                        kv_pos_ptr: mtp_ctrl_kv_ptr,
                        mode,
                        rng_substream: 100 + step as u32,
                        out_id_ptr: sampled_scratch,
                    },
                )?;
                launch_advance(step as i32, 1)?;
            }
            Ok(())
        })();
        let graph = self.backend.end_graph_capture()?;
        cap_res?;
        Ok(graph)
    }

    /// Captures the 11 position-independent CUDA Graph segments for `B = 1` decode for a
    /// specific `ssm_bank` (`0` or `1`) plus both `tail` (with `lm_head`) and `tail_no_lmhead`
    /// (stopping after `launch_hc_mix` so `GpuStochasticTop32` never runs the 248K `lm_head`
    /// twice).
    pub(in crate::gpu_engine) fn capture_decode_graphs(&mut self, ssm_bank: usize) -> Result<DecodeGraphSet> {
        self.backend.synchronize()?;
        let stream = self.backend.raw_stream();
        let ctx = self.dense_ctx();
        let mut segments = Vec::with_capacity(10);

        // Segment 0: embed(d_decode_ctrl[0]) -> Layer 0 -> (dequant_fp8_engram + PLE Layer 1) -> Layer 1..2 -> Layer 3 pre-attn.
        self.backend.begin_graph_capture()?;
        let seg0_res: Result<()> = (|| {
            self.launch_verify_begin_stamp()?;
            let mut p_emb = self.embed_tokens.device_ptr();
            let mut p_tok =
                self.scratch.d_decode_ctrl.device_ptr() + DECODE_CTRL_TOKS_BYTE_OFF as u64;
            let mut p_hc = self.scratch.hc_streams.device_ptr();
            let mut b_arg = 1i32;
            // SAFETY: Kernel arguments match `embed_tokens_to_hc4`.
            unsafe {
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut u64).cast(),
                    (&mut p_tok as *mut u64).cast(),
                    (&mut p_hc as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.embed_tokens_to_hc4.launch(
                    (1, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
            let mut hc_state = HcPingPongState::primary();
            let ple_active = self.ssd_engram.is_some() && self.ple_layer1.is_some();
            let layer0_next_hc = if ple_active {
                None
            } else {
                Some(&self.layers[1].attn_hc)
            };
            dispatch_layer(
                &ctx,
                &self.layers[0],
                layer0_next_hc,
                &self.scratch,
                (1, 0),
                self.linear_ckpt_ctx(0, ssm_bank, false),
                &mut hc_state,
            )?;
            if let (Some(rt), Some(ple)) = (&self.ssd_engram, &self.ple_layer1) {
                debug_assert!(!hc_state.next_norm_down_done);
                if let Some(ref desc) = self.engram_ats_gpu
                    && desc.vram_resident
                {
                    self.launch_engram_gpu_gather_on_stream(desc, 1, stream)?;
                } else if let Some(ref deq_fn) = self.kernels.dequant_fp8_engram_to_f32 {
                    let mut p_src = self.scratch.d_engram_fp8.device_ptr();
                    let mut p_dst = self.scratch.ple_engram_in.device_ptr();
                    let mut ws = rt.weight_scale();
                    let mut tot = HIDDEN_SIZE as i32;
                    // SAFETY: Kernel arguments match `dequant_fp8_engram_to_f32`.
                    unsafe {
                        let mut args: [*mut c_void; 4] = [
                            (&mut p_src as *mut u64).cast(),
                            (&mut p_dst as *mut u64).cast(),
                            (&mut ws as *mut f32).cast(),
                            (&mut tot as *mut i32).cast(),
                        ];
                        deq_fn.launch(
                            (((HIDDEN_SIZE / 16) as u32).div_ceil(256).max(1), 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                dispatch_ple_engram_layer1(&ctx, ple, &self.scratch, 1)?;
            }
            dispatch_layer(
                &ctx,
                &self.layers[1],
                Some(&self.layers[2].attn_hc),
                &self.scratch,
                (1, 0),
                self.linear_ckpt_ctx(1, ssm_bank, false),
                &mut hc_state,
            )?;
            dispatch_layer(
                &ctx,
                &self.layers[2],
                Some(&self.layers[3].attn_hc),
                &self.scratch,
                (1, 0),
                self.linear_ckpt_ctx(2, ssm_bank, false),
                &mut hc_state,
            )?;
            dispatch_full_layer_pre_attn(
                &ctx,
                &self.layers[3],
                &self.scratch,
                1,
                &mut hc_state,
            )?;
            debug_assert!(!hc_state.next_norm_down_done);
            Ok(())
        })();
        let seg0 = self.backend.end_graph_capture()?;
        seg0_res?;
        segments.push(seg0);

        // Segments 1..10: prev full layer post-attn -> 3 GDN layers -> next full layer pre-attn.
        for seg_idx in 1..10 {
            let prev_full = seg_idx * FULL_ATTENTION_INTERVAL - 1;
            let next_full = (seg_idx + 1) * FULL_ATTENTION_INTERVAL - 1;
            self.backend.begin_graph_capture()?;
            let seg_res: Result<()> = (|| {
                let mut hc_state = HcPingPongState::primary();
                dispatch_full_layer_post_attn(
                    &ctx,
                    &self.layers[prev_full],
                    Some(&self.layers[prev_full + 1].attn_hc),
                    &self.scratch,
                    None,
                    1,
                    &mut hc_state,
                )?;
                for l in (prev_full + 1)..next_full {
                    dispatch_layer(
                        &ctx,
                        &self.layers[l],
                        Some(&self.layers[l + 1].attn_hc),
                        &self.scratch,
                        (1, 0),
                        self.linear_ckpt_ctx(l, ssm_bank, false),
                        &mut hc_state,
                    )?;
                }
                dispatch_full_layer_pre_attn(
                    &ctx,
                    &self.layers[next_full],
                    &self.scratch,
                    1,
                    &mut hc_state,
                )?;
                debug_assert!(!hc_state.next_norm_down_done);
                Ok(())
            })();
            let g = self.backend.end_graph_capture()?;
            seg_res?;
            segments.push(g);
        }

        // Tail segment (full): Layer 39 post-attn -> final HC mixer -> lm_head.
        self.backend.begin_graph_capture()?;
        let tail_res: Result<()> = (|| {
            let mut hc_state = HcPingPongState::primary();
            dispatch_full_layer_post_attn(
                &ctx,
                &self.layers[NUM_LAYERS - 1],
                Some(&self.final_hc),
                &self.scratch,
                None,
                1,
                &mut hc_state,
            )?;
            let final_x_fp16 =
                launch_hc_mix(&ctx, &self.final_hc, &self.scratch, 1, &mut hc_state)?;
            debug_assert!(!hc_state.next_norm_down_done);
            launch_dense_with_fp16x(
                &ctx,
                &self.lm_head,
                self.scratch.x_in.device_ptr(),
                final_x_fp16,
                self.scratch.logits.device_ptr(),
                1,
            )?;
            Ok(())
        })();
        let tail = self.backend.end_graph_capture()?;
        tail_res?;

        // Tail segment (no lm_head): Layer 39 post-attn -> final HC mixer only (avoids running
        // the 248K lm_head twice under `DecodeOutputMode::GpuStochasticTop32`).
        self.backend.begin_graph_capture()?;
        let tail_no_lm_res: Result<()> = (|| {
            let mut hc_state = HcPingPongState::primary();
            dispatch_full_layer_post_attn(
                &ctx,
                &self.layers[NUM_LAYERS - 1],
                Some(&self.final_hc),
                &self.scratch,
                None,
                1,
                &mut hc_state,
            )?;
            let _ = launch_hc_mix(&ctx, &self.final_hc, &self.scratch, 1, &mut hc_state)?;
            debug_assert!(!hc_state.next_norm_down_done);
            Ok(())
        })();
        let tail_no_lmhead = self.backend.end_graph_capture()?;
        tail_no_lm_res?;

        Ok(DecodeGraphSet {
            segments,
            tail,
            tail_no_lmhead,
        })
    }

    pub(in crate::gpu_engine) fn ensure_decode_step_pinned(&mut self) -> Result<()> {
        // Layout:
        //   [0..68)       d_decode_ctrl (DECODE_CTRL_BYTES = 68)
        //   [128..256)    8 x 16-byte d_mtp_ctrl slots
        //   [256..324)    d_mtp_sync_ctrl (DECODE_CTRL_BYTES = 68)
        //   [336..348)    d_sample_f32 (GPU_SAMPLE_F32_BYTES = 12)
        //   [352..480)    8 x 16-byte d_rng_u32 slots (GPU_RNG_U32_BYTES = 16)
        //   [512..544)    mtp_draft_ids staging (32 bytes)
        //   [544..572)    draft_topk point-mass id staging (7 x 4 bytes)
        //   [576..604)    draft_topk point-mass prob=1.0f staging (7 x 4 bytes)
        //   [608..636)    draft_topk point-mass len=1 staging (7 x 4 bytes)
        //   [640..644)    DFlash2 d_ctrl[2] ctx_start_pos (PINNED_DFLASH2_CTX_START_OFF)
        //   [656..664)    DFlash2 d_ctrl[0..2] [anchor, prefix_len] (PINNED_DFLASH2_DRAFT_CTRL_OFF)
        //   [1024..)      up to MAX_DECODE_BATCH (8) Engram rows
        const PINNED_ENGRAM_OFF: usize = 1024;
        const DECODE_PINNED_BYTES: usize =
            PINNED_ENGRAM_OFF + MAX_DECODE_BATCH * HIDDEN_SIZE * 4;
        if self.decode_step_pinned.is_none() {
            self.decode_step_pinned = Some(
                self.backend
                    .alloc_pinned_host_bytes(DECODE_PINNED_BYTES)
                    .context("alloc decode_step_pinned")?,
            );
        }
        Ok(())
    }

    /// Uploads `d_sample_f32` (`[inv_temp, top_p, min_p]`, 12 bytes) and `d_rng_u32`
    /// (`[seed_lo, seed_hi, step_counter, top_k_eff]`, 16 bytes) via disjoint pinned slots so
    /// back-to-back unsynchronized decode / MTP graph launches have zero host-memory races.
    pub(in crate::gpu_engine) fn upload_gpu_sample_ctrl(
        &mut self,
        slot: usize,
        sampling: &SamplingParams,
        seed: u64,
        step_counter: u32,
    ) -> Result<()> {
        const PINNED_SAMPLE_F32_OFF: usize = 336;
        const PINNED_RNG_U32_OFF: usize = 352;
        self.ensure_decode_step_pinned()?;
        let (sample_f32, rng_u32) = pack_gpu_sample_ctrl(sampling, seed, step_counter);
        let packed = pack_gpu_sample_ctrl_bytes(sample_f32, rng_u32);
        let rng_off = PINNED_RNG_U32_OFF + (slot & 7) * GPU_RNG_U32_BYTES;
        let stream = self.backend.raw_stream();
        let pinned = self
            .decode_step_pinned
            .as_mut()
            .expect("decode_step_pinned allocated");
        let buf = pinned.as_mut_slice();
        buf[PINNED_SAMPLE_F32_OFF..PINNED_SAMPLE_F32_OFF + GPU_SAMPLE_F32_BYTES]
            .copy_from_slice(&packed[..GPU_SAMPLE_F32_BYTES]);
        buf[rng_off..rng_off + GPU_RNG_U32_BYTES]
            .copy_from_slice(&packed[GPU_SAMPLE_F32_BYTES..GPU_SAMPLE_CTRL_BYTES]);
        // SAFETY: Disjoint page-locked slices; stream synchronizes before slot reuse.
        unsafe {
            self.backend.copy_htod_async_on_stream(
                self.scratch.d_sample_f32.device_ptr(),
                &pinned.as_slice()
                    [PINNED_SAMPLE_F32_OFF..PINNED_SAMPLE_F32_OFF + GPU_SAMPLE_F32_BYTES],
                stream,
            )?;
            self.backend.copy_htod_async_on_stream(
                self.scratch.d_rng_u32.device_ptr(),
                &pinned.as_slice()[rng_off..rng_off + GPU_RNG_U32_BYTES],
                stream,
            )?;
        }
        Ok(())
    }

    /// Uploads `d_mtp_ctrl` via disjoint 16-byte pinned slots (`128 + slot * 16`, `slot < 8`)
    /// so back-to-back unsynchronized MTP graph replays have zero host-memory races.
    pub(in crate::gpu_engine) fn upload_mtp_ctrl_slot(
        &mut self,
        slot: usize,
        tok_id: Option<i32>,
        rope_pos: i32,
        kv_pos: i32,
    ) -> Result<()> {
        const PINNED_MTP_CTRL_OFF: usize = 128;
        debug_assert!(slot < MAX_DECODE_BATCH);
        self.ensure_decode_step_pinned()?;
        let stream = self.backend.raw_stream();
        let ctrl = pack_mtp_ctrl(tok_id.unwrap_or(0), rope_pos, kv_pos);
        let off = PINNED_MTP_CTRL_OFF + slot * 16;
        let pinned = self
            .decode_step_pinned
            .as_mut()
            .expect("decode_step_pinned allocated");
        pinned.as_mut_slice()[off..off + MTP_CTRL_BYTES].copy_from_slice(&ctrl);
        if tok_id.is_some() {
            // SAFETY: Disjoint pinned 12-byte slot; stream syncs before next draft round.
            unsafe {
                self.backend.copy_htod_async_on_stream(
                    self.scratch.d_mtp_ctrl.device_ptr(),
                    &pinned.as_slice()[off..off + MTP_CTRL_BYTES],
                    stream,
                )?;
            }
        } else {
            // SAFETY: Disjoint pinned 8-byte `[rope_pos, kv_pos]` slice; leaves `d_mtp_ctrl[0]` intact.
            unsafe {
                self.backend.copy_htod_async_on_stream(
                    self.scratch.d_mtp_ctrl.device_ptr() + MTP_CTRL_ROPE_POS_BYTE_OFF as u64,
                    &pinned.as_slice()[off + MTP_CTRL_ROPE_POS_BYTE_OFF..off + MTP_CTRL_BYTES],
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Uploads `d_mtp_sync_ctrl` (`[tok0..7, rope_pos0..7, kv_start_pos]`, 68 bytes) via a
    /// disjoint pinned slice (`256..324`) before launching an MTP sync graph (`sync_b = 2..=8`).
    pub(in crate::gpu_engine) fn upload_mtp_sync_inputs(
        &mut self,
        tokens: &[i32],
        rope_positions: &[i32],
        kv_start_pos: i32,
    ) -> Result<()> {
        const PINNED_MTP_SYNC_CTRL_OFF: usize = 256;
        self.ensure_decode_step_pinned()?;
        let stream = self.backend.raw_stream();
        let ctrl = pack_decode_ctrl(tokens, rope_positions, kv_start_pos);
        let pinned = self
            .decode_step_pinned
            .as_mut()
            .expect("decode_step_pinned allocated");
        pinned.as_mut_slice()
            [PINNED_MTP_SYNC_CTRL_OFF..PINNED_MTP_SYNC_CTRL_OFF + DECODE_CTRL_BYTES]
            .copy_from_slice(&ctrl);
        // SAFETY: Disjoint 68-byte pinned slice; synchronized before next reuse.
        unsafe {
            self.backend.copy_htod_async_on_stream(
                self.scratch.d_mtp_sync_ctrl.device_ptr(),
                &pinned.as_slice()
                    [PINNED_MTP_SYNC_CTRL_OFF..PINNED_MTP_SYNC_CTRL_OFF + DECODE_CTRL_BYTES],
                stream,
            )?;
        }
        Ok(())
    }

    /// Uploads the 68-byte packed decode control block (`[tok0..7, pos0..7, seq_pos]`) and
    /// optional `B = 1..=8` Engram rows via pinned async HtoD DMA before launching a CUDA Graph.
    /// Returns the microseconds spent on host Engram lookup + async HtoD copy (`0` when disabled).
    pub(in crate::gpu_engine) fn upload_decode_graph_inputs(
        &mut self,
        tokens: &[i32],
        rope_positions: &[i32],
        start_pos: i32,
        engram_window: &[i32],
        engram_prefix_len: usize,
    ) -> Result<u64> {
        let b = tokens.len();
        let mut histories_buf: [&[i32]; MAX_DECODE_BATCH] = [&[]; MAX_DECODE_BATCH];
        for (t, slot) in histories_buf.iter_mut().take(b).enumerate() {
            *slot = &engram_window[..engram_prefix_len + t + 1];
        }
        self.upload_decode_graph_inputs_with_histories(
            tokens,
            rope_positions,
            start_pos,
            &histories_buf[..b],
        )
    }

    pub(in crate::gpu_engine) fn upload_decode_graph_inputs_with_histories(
        &mut self,
        tokens: &[i32],
        rope_positions: &[i32],
        start_pos: i32,
        histories: &[&[i32]],
    ) -> Result<u64> {
        const PINNED_ENGRAM_OFF: usize = 1024;
        self.ensure_decode_step_pinned()?;

        let b = tokens.len();
        let (prefetch, parallel) = self.engram_lookup_io(b);
        let stream = self.backend.raw_stream();
        let ctrl = pack_decode_ctrl(tokens, rope_positions, start_pos);
        let pinned = self
            .decode_step_pinned
            .as_mut()
            .expect("decode_step_pinned allocated");
        pinned.as_mut_slice()[..DECODE_CTRL_BYTES].copy_from_slice(&ctrl);
        // SAFETY: `[..68]` is page-locked host memory; stream synchronizes before next step.
        unsafe {
            self.backend.copy_htod_async_on_stream(
                self.scratch.d_decode_ctrl.device_ptr(),
                &pinned.as_slice()[..DECODE_CTRL_BYTES],
                stream,
            )?;
        }

        let mut engram_us = 0u64;
        if self.ssd_engram.is_some()
            && self.ple_layer1.is_some()
            && self.engram_ats_gpu.as_ref().is_some_and(|d| d.vram_resident && b <= d.max_batch)
        {
            // Lever 2: VRAM-resident PLE needs only the 12-96 B `[b, 3] i32` n-gram triples
            // uploaded to `desc.d_ngrams`; the captured graph gathers + dequantizes on GPU.
            let t_eng = Instant::now();
            self.host_engram_ngrams.clear();
            self.host_engram_ngrams.reserve(b * 3);
            for h in histories {
                let k = SsdEngramRuntime::normalized_ngram_triple(h);
                self.host_engram_ngrams.extend_from_slice(&k);
            }
            let raw_ngrams: &[u8] = bytemuck::cast_slice(&self.host_engram_ngrams);
            let desc = self.engram_ats_gpu.as_mut().expect("checked above");
            if let Some(host_dst) = desc.d_ngrams.host_mut_slice() {
                host_dst[..raw_ngrams.len()].copy_from_slice(raw_ngrams);
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            } else {
                let pinned = self
                    .decode_step_pinned
                    .as_mut()
                    .expect("decode_step_pinned allocated");
                let end = PINNED_ENGRAM_OFF + raw_ngrams.len();
                pinned.as_mut_slice()[PINNED_ENGRAM_OFF..end].copy_from_slice(raw_ngrams);
                // SAFETY: `[PINNED_ENGRAM_OFF..end]` is page-locked host memory; stream syncs before next step.
                unsafe {
                    self.backend.copy_htod_async_on_stream(
                        desc.d_ngrams.device_ptr(),
                        &pinned.as_slice()[PINNED_ENGRAM_OFF..end],
                        stream,
                    )?;
                }
            }
            engram_us = t_eng.elapsed().as_micros() as u64;
        } else if let Some(ref rt) = self.ssd_engram
            && self.ple_layer1.is_some()
        {
            let t_eng = Instant::now();
            let needed = b * HIDDEN_SIZE;
            if self.kernels.dequant_fp8_engram_to_f32.is_some()
                && let Some(hot) = self.hot_engram_cache.as_mut()
            {
                // Warm rows come straight from RAM: no `posix_fadvise`, no thread spawn.
                // On GB10 UMA (`d_engram_fp8` backed by `HostNumaVmmBuffer`), write directly
                // into unified GPU+CPU memory in place and skip `copy_htod_async_on_stream`.
                let uma_direct = should_use_uma_zero_copy_engram(
                    self.hardware_profile.unified_memory,
                    self.scratch.d_engram_fp8.is_host_numa_vmm(),
                );
                let out = if uma_direct {
                    &mut self.scratch.d_engram_fp8.host_mut_slice().expect("UMA slice")[..needed]
                } else {
                    &mut pinned.as_mut_slice()[PINNED_ENGRAM_OFF..PINNED_ENGRAM_OFF + needed]
                };
                let mut keys = [[0i32; 3]; MAX_DECODE_BATCH];
                for (key, history) in keys.iter_mut().zip(histories) {
                    *key = normalized_ngram_key_v18(history);
                }
                let misses = fill_hits_from_hot_engram_cache(hot, &keys[..b], out);
                if !misses.is_empty() {
                    let warm_done = self.engram_warm_done.load(std::sync::atomic::Ordering::Acquire);
                    let need_net_io = need_network_engram_io(self.engram_on_network_fs, warm_done);
                    // Always batch-prefetch cold NVMe or network misses via WILLNEED before
                    // faulting pages so local NVMe never serializes 128 cold 4 KiB reads.
                    if need_net_io || !warm_done {
                        let mut miss_buf: [&[i32]; MAX_DECODE_BATCH] = [&[]; MAX_DECODE_BATCH];
                        for (slot, &(t, _)) in miss_buf.iter_mut().zip(&misses) {
                            *slot = histories[t];
                        }
                        let miss_histories = &miss_buf[..misses.len()];
                        let _ = rt.prefetch_for_tokens_with_policy(
                            miss_histories,
                            EngramCachePolicy::TrimHostRss,
                        );
                    }
                    if should_parallelize_engram_lookups(need_net_io, misses.len()) {
                        // One lookup per missed row so their cold network page faults overlap.
                        std::thread::scope(|scope| {
                            for (t, row) in out.chunks_mut(HIDDEN_SIZE).enumerate() {
                                if misses.iter().any(|&(m, _)| m == t) {
                                    let history = &histories[t];
                                    scope.spawn(move || {
                                        qwen4_core::thread_affinity::restore_service_cpus();
                                        let _ = rt.lookup_batch_fp8(std::slice::from_ref(history), row);
                                    });
                                }
                            }
                        });
                    } else {
                        for &(t, _) in &misses {
                            let _ = rt.lookup_batch_fp8(
                                std::slice::from_ref(&histories[t]),
                                &mut out[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                            );
                        }
                    }
                    for &(t, key) in &misses {
                        hot.insert(key, &out[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE]);
                    }
                }
                if !uma_direct {
                    // SAFETY: Page-locked slice matches `d_engram_fp8` byte size for `b <= 8`.
                    unsafe {
                        self.backend.copy_htod_async_on_stream(
                            self.scratch.d_engram_fp8.device_ptr(),
                            &pinned.as_slice()[PINNED_ENGRAM_OFF..PINNED_ENGRAM_OFF + needed],
                            stream,
                        )?;
                    }
                }
            } else if self.kernels.dequant_fp8_engram_to_f32.is_some() {
                prefetch_engram_rows(rt, prefetch, histories);
                let uma_direct = should_use_uma_zero_copy_engram(
                    self.hardware_profile.unified_memory,
                    self.scratch.d_engram_fp8.is_host_numa_vmm(),
                );
                let out = if uma_direct {
                    &mut self.scratch.d_engram_fp8.host_mut_slice().expect("UMA slice")[..needed]
                } else {
                    &mut pinned.as_mut_slice()[PINNED_ENGRAM_OFF..PINNED_ENGRAM_OFF + needed]
                };
                if parallel {
                    // One lookup per row so the rows' cold network page faults overlap.
                    std::thread::scope(|scope| {
                        for (history, row) in histories.iter().zip(out.chunks_mut(HIDDEN_SIZE)) {
                            scope.spawn(move || {
                                qwen4_core::thread_affinity::restore_service_cpus();
                                let _ = rt.lookup_batch_fp8(std::slice::from_ref(history), row);
                            });
                        }
                    });
                } else {
                    let _ = rt.lookup_batch_fp8(histories, out);
                }
                if !uma_direct {
                    // SAFETY: Page-locked slice matches `d_engram_fp8` byte size for `b <= 8`.
                    unsafe {
                        self.backend.copy_htod_async_on_stream(
                            self.scratch.d_engram_fp8.device_ptr(),
                            &pinned.as_slice()[PINNED_ENGRAM_OFF..PINNED_ENGRAM_OFF + needed],
                            stream,
                        )?;
                    }
                }
            } else {
                prefetch_engram_rows(rt, prefetch, histories);
                let out = &mut self.host_engram[..needed];
                if parallel {
                    std::thread::scope(|scope| {
                        for (history, row) in histories.iter().zip(out.chunks_mut(HIDDEN_SIZE)) {
                            scope.spawn(move || {
                                qwen4_core::thread_affinity::restore_service_cpus();
                                let _ = rt.lookup_batch_f32(std::slice::from_ref(history), row);
                            });
                        }
                    });
                } else {
                    let _ = rt.lookup_batch_f32(histories, out);
                }
                let f32_bytes = f32_slice_as_bytes(&self.host_engram[..needed]);
                pinned.as_mut_slice()[PINNED_ENGRAM_OFF..PINNED_ENGRAM_OFF + f32_bytes.len()]
                    .copy_from_slice(f32_bytes);
                // SAFETY: Page-locked slice matches `ple_engram_in` byte size for `b <= 8`.
                unsafe {
                    self.backend.copy_htod_async_on_stream(
                        self.scratch.ple_engram_in.device_ptr(),
                        &pinned.as_slice()
                            [PINNED_ENGRAM_OFF..PINNED_ENGRAM_OFF + f32_bytes.len()],
                        stream,
                    )?;
                }
            }
            engram_us = t_eng.elapsed().as_micros() as u64;
        }
        Ok(engram_us)
    }

    /// Executes the trailing GPU sampling / verification step for eager or segmented fallback
    /// paths so all paths match `SingleGraphFp8` outputs (`argmax_out_ids[0]` for `B == 1`,
    /// `mtp_accepted_ids_dev` (ids + `num_accepted` at slot 8) for `B >= 2`).
    pub(in crate::gpu_engine) fn dispatch_eager_decode_output_tail(
        &self,
        b: usize,
        out_mode: DecodeOutputMode,
    ) -> Result<()> {
        let ctx = self.dense_ctx();
        match out_mode {
            DecodeOutputMode::LogitsOnly => Ok(()),
            DecodeOutputMode::GpuGreedyTop1 => {
                dispatch_gpu_argmax(
                    &ctx,
                    &self.scratch,
                    self.scratch.argmax_out_ids.device_ptr(),
                    b as i32,
                )?;
                if b >= 2 {
                    dispatch_gpu_mtp_greedy_verify(&ctx, &self.scratch, (b - 1) as i32)?;
                }
                Ok(())
            }
            DecodeOutputMode::GpuStochasticTop32 => {
                self.dispatch_stoch_reduce_and_verify(&ctx, b)
            }
        }
    }

    /// V15 Batch 7D: Launches the cached `B = 8` 6+1 tree verification graph for `(ssm_bank, is_stoch)`.
    pub(in crate::gpu_engine) fn dispatch_tree_verify_b8_graph(
        &mut self,
        plan: &Dflash2TreePlan,
        start_pos: i32,
        engram_prefix_tail: &[i32],
        is_stoch: bool,
    ) -> Result<u64> {
        self.ecu_timers.record_single_stream_step();
        if !self.l2_persist_active && self.ecu_timers.should_repin_single_stream_l2(1) {
            self.restore_single_stream_l2_persist();
        }
        let _ = self.maybe_trim_engram_on_pressure();
        let bank = self.active_ssm_bank & 1;
        let mode_idx = usize::from(is_stoch);
        if self.tree_verify_graphs[bank][mode_idx].is_none() {
            let graph = self.capture_tree_verify_b8_graph(bank, is_stoch)?;
            info!(
                bank,
                is_stoch,
                "V15-B7D: captured single unbroken 40-layer FP8 B=8 6+1 tree verify CUDA Graph"
            );
            self.tree_verify_graphs[bank][mode_idx] = Some(graph);
        }
        let wins = engram_tree_verify_windows(engram_prefix_tail, &plan.verify_tokens);
        let histories: [&[i32]; 8] = std::array::from_fn(|i| wins[i].as_slice());
        let engram_us = self.upload_decode_graph_inputs_with_histories(
            &plan.verify_tokens,
            &plan.verify_pos,
            start_pos,
            &histories,
        )?;
        self.tree_verify_graphs[bank][mode_idx]
            .as_ref()
            .expect("tree graph captured")
            .launch_on(&self.backend)?;
        Ok(engram_us)
    }

    /// V15 Batch 7D: Copies KV slot `old_pos + 7 -> old_pos + 1` across all 10 full-attention
    /// layers and copies DFlash2 tap row `7 -> 1` so `AltBranch([alt_d0, t1])` commits cleanly.
    pub(in crate::gpu_engine) fn commit_dflash2_tree_alt_kv_and_taps(&self, old_pos: i32) -> Result<()> {
        let stream = self.backend.raw_stream();
        let src_pos = (old_pos + 7) as usize;
        let dst_pos = (old_pos + 1) as usize;
        for layer in &self.layers {
            if let AttnGpu::Full(fa) = &layer.attn {
                let kv_row_bytes = 512 * fa.kv_dtype.bytes_per_element();
                let src_off = (src_pos * kv_row_bytes) as u64;
                let dst_off = (dst_pos * kv_row_bytes) as u64;
                self.mem_ops.memcpy_dtod_async(
                    fa.k_cache.device_ptr() + dst_off,
                    fa.k_cache.device_ptr() + src_off,
                    kv_row_bytes,
                    stream,
                )?;
                self.mem_ops.memcpy_dtod_async(
                    fa.v_cache.device_ptr() + dst_off,
                    fa.v_cache.device_ptr() + src_off,
                    kv_row_bytes,
                    stream,
                )?;
                if let (Some(ks), Some(vs)) = (&fa.k_scales, &fa.v_scales) {
                    let s_src = (src_pos * 8) as u64;
                    let s_dst = (dst_pos * 8) as u64;
                    self.mem_ops.memcpy_dtod_async(
                        ks.device_ptr() + s_dst,
                        ks.device_ptr() + s_src,
                        8,
                        stream,
                    )?;
                    self.mem_ops.memcpy_dtod_async(
                        vs.device_ptr() + s_dst,
                        vs.device_ptr() + s_src,
                        8,
                        stream,
                    )?;
                }
            }
        }
        if let Some(d) = self.dflash2.as_ref() {
            let row_bytes = DFLASH2_TAP_ROW_ELEMS * 2;
            self.mem_ops.memcpy_dtod_async(
                d.taps.device_ptr() + row_bytes as u64,
                d.taps.device_ptr() + (7 * row_bytes) as u64,
                row_bytes,
                stream,
            )?;
        }
        Ok(())
    }

    /// V15 Batch 7D: Selects a confidence-gated `alt_d0 != primary_d0` for pos 0.
    /// - Stochastic: zero-copy UMA read of `draft_topk_{ids,probs}[0..32]` (0 extra sync).
    /// - Greedy: reads the 128-byte `T=1` unary `cand_{ids,probs}[0..32]` so high-confidence
    ///   rounds (`p_primary >= 0.85`) keep all 7 linear drafts while uncertain rounds fork!
    pub(in crate::gpu_engine) fn select_live_dflash2_tree_alt(
        &mut self,
        primary_d0: i32,
        is_stoch: bool,
    ) -> Result<Option<i32>> {
        let eos = [ENDOFTEXT_ID, IM_END_ID];
        let mut ids = [0i32; LMHEAD_TOPK_MAX_K];
        let mut probs = [0.0f32; LMHEAD_TOPK_MAX_K];
        let n = LMHEAD_TOPK_MAX_K;
        if is_stoch {
            let bytes = n * 4;
            if self.scratch.draft_topk_ids.is_host_numa_vmm()
                && self.scratch.draft_topk_probs.is_host_numa_vmm()
            {
                let ri = &self.scratch.draft_topk_ids.host_slice().expect("UMA ids")[..bytes];
                let rp = &self.scratch.draft_topk_probs.host_slice().expect("UMA probs")[..bytes];
                for i in 0..n {
                    ids[i] = i32::from_le_bytes(ri[i * 4..i * 4 + 4].try_into().unwrap());
                    probs[i] = f32::from_le_bytes(rp[i * 4..i * 4 + 4].try_into().unwrap());
                }
            } else {
                let stream = self.backend.raw_stream();
                let mut bi = [0u8; LMHEAD_TOPK_MAX_K * 4];
                let mut bp = [0u8; LMHEAD_TOPK_MAX_K * 4];
                self.mem_ops.memcpy_dtoh_async(&mut bi, self.scratch.draft_topk_ids.device_ptr(), stream)?;
                self.mem_ops.memcpy_dtoh_async(&mut bp, self.scratch.draft_topk_probs.device_ptr(), stream)?;
                self.backend.synchronize()?;
                for i in 0..n {
                    ids[i] = i32::from_le_bytes(bi[i * 4..i * 4 + 4].try_into().unwrap());
                    probs[i] = f32::from_le_bytes(bp[i * 4..i * 4 + 4].try_into().unwrap());
                }
            }
        } else {
            let Some(d) = self.dflash2.as_ref() else {
                return Ok(None);
            };
            let stream = self.backend.raw_stream();
            let mut bi = [0u8; LMHEAD_TOPK_MAX_K * 4];
            let mut bp = [0u8; LMHEAD_TOPK_MAX_K * 4];
            self.mem_ops.memcpy_dtoh_async(&mut bi, d.cand_ids.device_ptr(), stream)?;
            self.mem_ops.memcpy_dtoh_async(&mut bp, d.cand_probs.device_ptr(), stream)?;
            self.backend.synchronize()?;
            for i in 0..n {
                ids[i] = i32::from_le_bytes(bi[i * 4..i * 4 + 4].try_into().unwrap());
                probs[i] = f32::from_le_bytes(bp[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        Ok(select_dflash2_tree_alt_candidate(
            primary_d0,
            &ids,
            &probs,
            false,
            &eos,
        ))
    }

    /// V15 Batch 7D: Syncs and reads the 8 target top-32 distributions + 6 draft top-32
    /// distributions for lossless stochastic tree verification.
    pub(in crate::gpu_engine) fn sync_and_read_tree_stoch_dists(&mut self) -> Result<TreeStochDists> {
        let stream = self.backend.raw_stream();
        self.ensure_decode_step_pinned()?;
        let t_ids_bytes = 8 * LMHEAD_TOPK_MAX_K * 4;
        let t_probs_bytes = 8 * LMHEAD_TOPK_MAX_K * 4;
        let t_lens_bytes = 8 * 4;
        let total = t_ids_bytes + t_probs_bytes + t_lens_bytes;
        let pinned = self
            .decode_step_pinned
            .as_mut()
            .expect("decode_step_pinned allocated");
        {
            let buf = &mut pinned.as_mut_slice()[..total];
            let (ids_dst, rest) = buf.split_at_mut(t_ids_bytes);
            let (probs_dst, lens_dst) = rest.split_at_mut(t_probs_bytes);
            self.mem_ops.memcpy_dtoh_async(
                ids_dst,
                self.scratch.target_topk_ids.device_ptr(),
                stream,
            )?;
            self.mem_ops.memcpy_dtoh_async(
                probs_dst,
                self.scratch.target_topk_probs.device_ptr(),
                stream,
            )?;
            self.mem_ops.memcpy_dtoh_async(
                lens_dst,
                self.scratch.target_topk_lens.device_ptr(),
                stream,
            )?;
        }
        self.backend.synchronize()?;
        let rb = &self
            .decode_step_pinned
            .as_ref()
            .expect("decode_step_pinned")
            .as_slice()[..total];
        let t_raw_ids = &rb[..t_ids_bytes];
        let t_raw_probs = &rb[t_ids_bytes..t_ids_bytes + t_probs_bytes];
        let t_raw_lens = &rb[t_ids_bytes + t_probs_bytes..total];
        let target_dists: [Vec<(i32, f32)>; 8] = std::array::from_fn(|r| {
            let len = (i32::from_le_bytes(t_raw_lens[r * 4..r * 4 + 4].try_into().unwrap())
                .max(0) as usize)
                .min(LMHEAD_TOPK_MAX_K);
            let mut v = Vec::with_capacity(len);
            for j in 0..len {
                let off = (r * LMHEAD_TOPK_MAX_K + j) * 4;
                let id = i32::from_le_bytes(t_raw_ids[off..off + 4].try_into().unwrap());
                let pr = f32::from_le_bytes(t_raw_probs[off..off + 4].try_into().unwrap());
                if id >= 0 {
                    v.push((id, pr));
                }
            }
            v
        });

        let d_ids_bytes = 6 * LMHEAD_TOPK_MAX_K * 4;
        let d_probs_bytes = 6 * LMHEAD_TOPK_MAX_K * 4;
        let d_lens_bytes = 6 * 4;
        let draft_dists: [Vec<(i32, f32)>; 6] = if self.scratch.draft_topk_ids.is_host_numa_vmm()
            && self.scratch.draft_topk_probs.is_host_numa_vmm()
            && self.scratch.draft_topk_lens.is_host_numa_vmm()
        {
            let ri = &self.scratch.draft_topk_ids.host_slice().expect("UMA ids")[..d_ids_bytes];
            let rp = &self.scratch.draft_topk_probs.host_slice().expect("UMA probs")[..d_probs_bytes];
            let rl = &self.scratch.draft_topk_lens.host_slice().expect("UMA lens")[..d_lens_bytes];
            std::array::from_fn(|r| {
                let len = (i32::from_le_bytes(rl[r * 4..r * 4 + 4].try_into().unwrap())
                    .max(0) as usize)
                    .min(LMHEAD_TOPK_MAX_K);
                let mut v = Vec::with_capacity(len);
                for j in 0..len {
                    let off = (r * LMHEAD_TOPK_MAX_K + j) * 4;
                    let id = i32::from_le_bytes(ri[off..off + 4].try_into().unwrap());
                    let pr = f32::from_le_bytes(rp[off..off + 4].try_into().unwrap());
                    if id >= 0 {
                        v.push((id, pr));
                    }
                }
                v
            })
        } else {
            let mut bi = vec![0u8; d_ids_bytes];
            let mut bp = vec![0u8; d_probs_bytes];
            let mut bl = vec![0u8; d_lens_bytes];
            self.mem_ops.memcpy_dtoh_async(&mut bi, self.scratch.draft_topk_ids.device_ptr(), stream)?;
            self.mem_ops.memcpy_dtoh_async(&mut bp, self.scratch.draft_topk_probs.device_ptr(), stream)?;
            self.mem_ops.memcpy_dtoh_async(&mut bl, self.scratch.draft_topk_lens.device_ptr(), stream)?;
            self.backend.synchronize()?;
            std::array::from_fn(|r| {
                let len = (i32::from_le_bytes(bl[r * 4..r * 4 + 4].try_into().unwrap())
                    .max(0) as usize)
                    .min(LMHEAD_TOPK_MAX_K);
                let mut v = Vec::with_capacity(len);
                for j in 0..len {
                    let off = (r * LMHEAD_TOPK_MAX_K + j) * 4;
                    let id = i32::from_le_bytes(bi[off..off + 4].try_into().unwrap());
                    let pr = f32::from_le_bytes(bp[off..off + 4].try_into().unwrap());
                    if id >= 0 {
                        v.push((id, pr));
                    }
                }
                v
            })
        };
        Ok((target_dists, draft_dists))
    }

    /// Stochastic top-32 reduce + lossless speculative verify for `b` rows (sampled token in
    /// `argmax_out_ids` for `b == 1`, accepted ids for `b >= 2`). Uses the single fused V13
    /// kernel only when `QWEN4_V13_FUSED_STOCH_VERIFY=1`, pending live numerical A/B parity.
    pub(in crate::gpu_engine) fn dispatch_stoch_reduce_and_verify(&self, ctx: &DenseCtx<'_>, b: usize) -> Result<()> {
        if let Some(fused_fn) = ctx.k.lmhead_topk_stoch_reduce_verify_v13_sm120.as_ref()
            && use_v13_fused_stoch_verify(self.v13_fused_stoch_verify, true, b)
        {
            return dispatch_fused_stoch_reduce_verify(ctx, &self.scratch, fused_fn, b);
        }
        let sampled_out = if b == 1 {
            self.scratch.argmax_out_ids.device_ptr()
        } else {
            0u64
        };
        dispatch_topk_softmax_filter_reduce(
            ctx,
            &self.scratch,
            ctx.sm_grid.full_lmhead_partials,
            LMHEAD_TOPK_MAX_K as i32,
            0,
            (
                self.scratch.target_topk_ids.device_ptr(),
                self.scratch.target_topk_probs.device_ptr(),
                self.scratch.target_topk_lens.device_ptr(),
                sampled_out,
            ),
            b as i32,
        )?;
        if b >= 2 {
            dispatch_gpu_mtp_stochastic_verify(ctx, &self.scratch, (b - 1) as i32, true)?;
        }
        Ok(())
    }

    /// Executes a `B = 1..=8` decode or MTP verification step via:
    /// 1. Single unbroken 40-layer FP8 `_devpos` CUDA Graph (`B = 1..=8`, 1 `cuGraphLaunch`),
    /// 2. Legacy 11-segment BF16 CUDA Graph (`B = 1`), or
    /// 3. Eager `dispatch_40_layers` fallback (with in-kernel zero-rollback checkpoints for `B >= 2`).
    pub(in crate::gpu_engine) fn has_captured_single_decode_graph(
        &self,
        bank: usize,
        batch_size: usize,
        out_mode: DecodeOutputMode,
        start_pos: i32,
    ) -> bool {
        let want_gpu_output = out_mode != DecodeOutputMode::LogitsOnly;
        let use_qsa_sparse_decode = self.wave3c.qsa.as_ref().is_some_and(|q| {
            qsa_decode_plan(
                q.valid_len,
                start_pos as usize,
                batch_size,
                q.max_tokens,
                self.wave3c.qsa_decode_min_pos,
            ) == Some(true)
        });
        let use_qsa_graph = use_qsa_sparse_decode
            && self.kernels.has_v35_qsa_fp8_graph_decode()
            && self.wave3c.qsa.as_ref().is_some_and(|q| q.fp8_cache);
        if use_qsa_sparse_decode && !use_qsa_graph {
            return false;
        }
        if !matches!(
            plan_decode_graph_mode(
                self.use_cuda_graphs,
                batch_size,
                self.kv_cache_dtype,
                self.kernels.supports_fp8_devpos(),
                want_gpu_output,
            ),
            DecodeGraphMode::SingleGraphFp8 { .. }
        ) {
            return false;
        }
        let use_long_ctx_gqa = !use_qsa_graph
            && should_use_long_ctx_gqa_shared_decode(
                self.use_sm120,
                batch_size as i32,
                start_pos,
                self.kernels.full_attn_decode_fp8_tc_b8_v20_sm120.is_some()
                    || self.kernels.v30[super::V30_FULL_ATTN_BATCHED4].is_some(),
            );
        if use_qsa_graph {
            self.single_decode_graphs_qsa.get(bank, batch_size, out_mode).is_some()
        } else if use_long_ctx_gqa {
            self.single_decode_graphs_long_ctx.get(bank, batch_size, out_mode).is_some()
        } else {
            self.single_decode_graphs.get(bank, batch_size, out_mode).is_some()
        }
    }

    /// Launches an already-captured `SingleGraphFp8` verify graph immediately after
    /// `pack_dflash2_verify_ctrl_v36_sm120` wrote `d_decode_ctrl` and `d_ngrams` on GPU
    /// (zero mid-round `cuStreamSynchronize` and zero host H2D control copies).
    pub(in crate::gpu_engine) fn launch_captured_single_decode_graph_zero_sync(
        &mut self,
        batch_size: usize,
        start_pos: i32,
        out_mode: DecodeOutputMode,
    ) -> Result<()> {
        self.ecu_timers.record_single_stream_step();
        if !self.l2_persist_active && self.ecu_timers.should_repin_single_stream_l2(1) {
            self.restore_single_stream_l2_persist();
        }
        let _ = self.maybe_trim_engram_on_pressure();
        self.ensure_single_stream_kv_mapped(start_pos as usize + batch_size)?;
        let use_qsa_sparse_decode = self.wave3c.qsa.as_ref().is_some_and(|q| {
            qsa_decode_plan(
                q.valid_len,
                start_pos as usize,
                batch_size,
                q.max_tokens,
                self.wave3c.qsa_decode_min_pos,
            ) == Some(true)
        });
        if use_qsa_sparse_decode
            && let Some(q) = self.wave3c.qsa.as_mut()
        {
            q.ensure_mapped(start_pos as usize + batch_size, false, batch_size)?;
        }
        let use_qsa_graph = use_qsa_sparse_decode
            && self.kernels.has_v35_qsa_fp8_graph_decode()
            && self.wave3c.qsa.as_ref().is_some_and(|q| q.fp8_cache);
        let bank = self.active_ssm_bank & 1;
        let use_long_ctx_gqa = !use_qsa_graph
            && should_use_long_ctx_gqa_shared_decode(
                self.use_sm120,
                batch_size as i32,
                start_pos,
                self.kernels.full_attn_decode_fp8_tc_b8_v20_sm120.is_some()
                    || self.kernels.v30[super::V30_FULL_ATTN_BATCHED4].is_some(),
            );
        if self.backend.raw_stream() == self.backend.primary_raw_stream() {
            self.restore_single_stream_l2_persist();
            let cur_l2_bytes = match self.active_l2_pin {
                super::DynamicL2PinPlan::PinSsm { bytes }
                | super::DynamicL2PinPlan::PinSharedPrefixKv { bytes }
                    if self.l2_persist_active => bytes as u64,
                _ => 0u64,
            };
            qwen4_kernels::global_kernel_coverage().record_l2_persist_c1_decode(cur_l2_bytes);
        }
        let graphs = if use_qsa_graph {
            &self.single_decode_graphs_qsa
        } else if use_long_ctx_gqa {
            &self.single_decode_graphs_long_ctx
        } else {
            &self.single_decode_graphs
        };
        let graph = graphs
            .get(bank, batch_size, out_mode)
            .ok_or_else(|| anyhow!("zero-sync verify graph missing for bank={bank} b={batch_size}"))?;
        graph.launch_on(&self.backend)?;
        if use_qsa_graph
            && let Some(q) = self.wave3c.qsa.as_mut()
        {
            q.valid_len = (start_pos as usize + batch_size).min(q.max_tokens);
        }
        qwen4_kernels::global_kernel_coverage().record_decode_step(true);
        Ok(())
    }

    pub(in crate::gpu_engine) fn dispatch_decode_batch_graph(
        &mut self,
        tokens: &[i32],
        rope_positions: &[i32],
        start_pos: i32,
        engram_window: &[i32],
        engram_prefix_len: usize,
        out_mode: DecodeOutputMode,
    ) -> Result<u64> {
        self.ecu_timers.record_single_stream_step();
        if !self.l2_persist_active && self.ecu_timers.should_repin_single_stream_l2(1) {
            self.restore_single_stream_l2_persist();
        }
        let _ = self.maybe_trim_engram_on_pressure();
        let b = tokens.len();
        self.ensure_single_stream_kv_mapped(start_pos as usize + b)?;
        let want_gpu_output = out_mode != DecodeOutputMode::LogitsOnly;
        let use_qsa_sparse_decode = self.wave3c.qsa.as_ref().is_some_and(|q| {
            qsa_decode_plan(
                q.valid_len,
                start_pos as usize,
                b,
                q.max_tokens,
                self.wave3c.qsa_decode_min_pos,
            ) == Some(true)
        });
        if use_qsa_sparse_decode
            && let Some(q) = self.wave3c.qsa.as_mut()
        {
            q.ensure_mapped(start_pos as usize + b, false, b)?;
        }
        let use_qsa_graph = use_qsa_sparse_decode
            && self.kernels.has_v35_qsa_fp8_graph_decode()
            && self.wave3c.qsa.as_ref().is_some_and(|q| q.fp8_cache)
            && rope_positions.first().copied() == Some(start_pos);
        let mode = if use_qsa_sparse_decode && !use_qsa_graph {
            DecodeGraphMode::Eager
        } else {
            plan_decode_graph_mode(
                self.use_cuda_graphs,
                b,
                self.kv_cache_dtype,
                self.kernels.supports_fp8_devpos(),
                want_gpu_output,
            )
        };
        match mode {
            DecodeGraphMode::SingleGraphFp8 { batch_size, .. } => {
                let bank = self.active_ssm_bank & 1;
                let use_long_ctx_gqa = !use_qsa_graph
                    && should_use_long_ctx_gqa_shared_decode(
                        self.use_sm120,
                        batch_size as i32,
                        start_pos,
                        self.kernels.full_attn_decode_fp8_tc_b8_v20_sm120.is_some()
                            || self.kernels.v30[super::V30_FULL_ATTN_BATCHED4].is_some(),
                    );
                let gkey = (bank, batch_size + if use_qsa_graph { 16 } else { 0 }, out_mode);
                let mut captured_ready = if use_qsa_graph {
                    self.single_decode_graphs_qsa
                        .get(bank, batch_size, out_mode)
                        .is_some()
                } else if use_long_ctx_gqa {
                    self.single_decode_graphs_long_ctx
                        .get(bank, batch_size, out_mode)
                        .is_some()
                } else {
                    self.single_decode_graphs
                        .get(bank, batch_size, out_mode)
                        .is_some()
                };
                if !captured_ready && !self.single_graph_failures.is_disabled(&gkey) {
                    match self.capture_single_decode_graph_inner(
                        batch_size,
                        out_mode,
                        bank,
                        use_long_ctx_gqa,
                        use_qsa_graph,
                    ) {
                        Ok(graph) => {
                            info!(
                                batch_size,
                                bank,
                                out_mode = ?out_mode,
                                long_ctx_gqa = use_long_ctx_gqa,
                                qsa_sparse = use_qsa_graph,
                                "captured single unbroken 40-layer FP8 CUDA Graph"
                            );
                            self.single_graph_failures.record_success(&gkey);
                            qwen4_kernels::global_kernel_coverage().record_cuda_graph_recapture();
                            if use_qsa_graph {
                                self.single_decode_graphs_qsa
                                    .set(bank, batch_size, out_mode, graph);
                            } else if use_long_ctx_gqa {
                                self.single_decode_graphs_long_ctx
                                    .set(bank, batch_size, out_mode, graph);
                            } else {
                                self.single_decode_graphs
                                    .set(bank, batch_size, out_mode, graph);
                            }
                            captured_ready = true;
                        }
                        Err(err) => {
                            let attempts = self.single_graph_failures.record_failure(gkey);
                            warn!(
                                error = %err,
                                batch_size,
                                bank,
                                out_mode = ?out_mode,
                                attempts,
                                "Single CUDA Graph capture failed for key; falling back to eager for this (bucket, mode) only"
                            );
                        }
                    }
                }

                if !captured_ready {
                    let eager_lm = if out_mode == DecodeOutputMode::GpuStochasticTop32 {
                        LmHeadMode::Skip
                    } else {
                        LmHeadMode::AllTokens
                    };
                    self.dispatch_40_layers(&ForwardStep {
                        tokens,
                        pos_t: rope_positions,
                        pos_h: rope_positions,
                        pos_w: rope_positions,
                        mm_embeds_ptr: 0,
                        mm_slots: None,
                        engram_history: engram_window,
                        engram_prefix_len,
                        start_pos,
                        lm_head_mode: eager_lm,
                        record_ckpts: b >= 2,
                    })?;
                    if out_mode == DecodeOutputMode::GpuStochasticTop32 {
                        let ctx = self.dense_ctx();
                        let mut hc_state = HcPingPongState::primary();
                        let final_x_fp16 = launch_hc_mix(
                            &ctx,
                            &self.final_hc,
                            &self.scratch,
                            b as i32,
                            &mut hc_state,
                        )?;
                        dispatch_fused_lmhead_topk(
                            &ctx,
                            &self.lm_head,
                            &self.scratch,
                            (self.scratch.x_in.device_ptr(), final_x_fp16),
                            b as i32,
                            LMHEAD_TOPK_MAX_K as i32,
                        )?;
                    }
                    self.dispatch_eager_decode_output_tail(b, out_mode)?;
                    qwen4_kernels::global_kernel_coverage().record_decode_step_with_reason(
                        false,
                        qwen4_kernels::backend::GRAPH_BREAK_CAPTURE_FAILED,
                    );
                    return Ok(0);
                }

                let engram_us = self.upload_decode_graph_inputs(
                    tokens,
                    rope_positions,
                    start_pos,
                    engram_window,
                    engram_prefix_len,
                )?;
                if self.backend.raw_stream() == self.backend.primary_raw_stream() {
                    self.restore_single_stream_l2_persist();
                    let cur_l2_bytes = match self.active_l2_pin {
                        super::DynamicL2PinPlan::PinSsm { bytes }
                        | super::DynamicL2PinPlan::PinSharedPrefixKv { bytes }
                            if self.l2_persist_active => bytes as u64,
                        _ => 0u64,
                    };
                    qwen4_kernels::global_kernel_coverage()
                        .record_l2_persist_c1_decode(cur_l2_bytes);
                }
                let graphs = if use_qsa_graph { &self.single_decode_graphs_qsa } else if use_long_ctx_gqa { &self.single_decode_graphs_long_ctx } else { &self.single_decode_graphs };
                let graph = graphs.get(bank, batch_size, out_mode).expect("single graph captured above");
                graph.launch_on(&self.backend)?;
                if use_qsa_graph
                    && let Some(q) = self.wave3c.qsa.as_mut()
                {
                    q.valid_len = (start_pos as usize + b).min(q.max_tokens);
                }
                qwen4_kernels::global_kernel_coverage().record_decode_step(true);
                Ok(engram_us)
            }
            DecodeGraphMode::SegmentedBf16B1 => {
                let bank = self.active_ssm_bank & 1;
                if self.decode_graphs[bank].is_none() && self.segmented_graph_failures < 2 {
                    match self.capture_decode_graphs(bank) {
                        Ok(graphs) => {
                            info!(
                                bank,
                                segments = graphs.segments.len() + 1,
                                "captured B=1 segmented CUDA Graphs for hot decode"
                            );
                            self.segmented_graph_failures = 0;
                            self.decode_graphs[bank] = Some(graphs);
                        }
                        Err(err) => {
                            self.segmented_graph_failures =
                                self.segmented_graph_failures.saturating_add(1);
                            warn!(
                                error = %err,
                                bank,
                                attempts = self.segmented_graph_failures,
                                "B=1 segmented CUDA Graph capture failed; falling back to eager for this mode only"
                            );
                        }
                    }
                }
                if self.decode_graphs[bank].is_none() {
                    self.dispatch_40_layers(&ForwardStep {
                        tokens,
                        pos_t: rope_positions,
                        pos_h: rope_positions,
                        pos_w: rope_positions,
                        mm_embeds_ptr: 0,
                        mm_slots: None,
                        engram_history: engram_window,
                        engram_prefix_len,
                        start_pos,
                        lm_head_mode: LmHeadMode::AllTokens,
                        record_ckpts: false,
                    })?;
                    if out_mode == DecodeOutputMode::GpuGreedyTop1 {
                        self.dispatch_eager_decode_output_tail(1, out_mode)?;
                    }
                    return Ok(0);
                }

                let engram_us = self.upload_decode_graph_inputs(
                    tokens,
                    rope_positions,
                    start_pos,
                    engram_window,
                    engram_prefix_len,
                )?;
                let graphs = self.decode_graphs[bank]
                    .as_ref()
                    .expect("graphs captured above");
                let ctx = self.dense_ctx();
                let pos_ptr =
                    self.scratch.d_decode_ctrl.device_ptr() + DECODE_CTRL_POS_BYTE_OFF as u64;
                let pos_ptrs = (pos_ptr, pos_ptr, pos_ptr);
                for (seg_idx, seg) in graphs.segments.iter().enumerate() {
                    seg.launch_on(&self.backend)?;
                    let full_layer_idx = (seg_idx + 1) * FULL_ATTENTION_INTERVAL - 1;
                    if let AttnGpu::Full(fa) = &self.layers[full_layer_idx].attn {
                        dispatch_full_attn_core(
                            &ctx,
                            fa,
                            &self.scratch,
                            pos_ptrs,
                            0,
                            1,
                            start_pos,
                        )?;
                    }
                }
                if out_mode == DecodeOutputMode::GpuStochasticTop32 {
                    // Launch `tail_no_lmhead` so the 248K lm_head runs ONCE via fused top-k.
                    graphs.tail_no_lmhead.launch_on(&self.backend)?;
                    dispatch_fused_lmhead_topk(
                        &ctx,
                        &self.lm_head,
                        &self.scratch,
                        (self.scratch.x_in.device_ptr(), None),
                        1,
                        LMHEAD_TOPK_MAX_K as i32,
                    )?;
                    self.dispatch_eager_decode_output_tail(1, out_mode)?;
                } else {
                    graphs.tail.launch_on(&self.backend)?;
                    if out_mode == DecodeOutputMode::GpuGreedyTop1 {
                        self.dispatch_eager_decode_output_tail(1, out_mode)?;
                    }
                }
                Ok(engram_us)
            }
            DecodeGraphMode::Eager => {
                let eager_lm = if out_mode == DecodeOutputMode::GpuStochasticTop32 {
                    LmHeadMode::Skip
                } else {
                    LmHeadMode::AllTokens
                };
                self.dispatch_40_layers(&ForwardStep {
                    tokens,
                    pos_t: rope_positions,
                    pos_h: rope_positions,
                    pos_w: rope_positions,
                    mm_embeds_ptr: 0,
                    mm_slots: None,
                    engram_history: engram_window,
                    engram_prefix_len,
                    start_pos,
                    lm_head_mode: eager_lm,
                    record_ckpts: b >= 2,
                })?;
                if out_mode == DecodeOutputMode::GpuStochasticTop32 {
                    let ctx = self.dense_ctx();
                    let mut hc_state = HcPingPongState::primary();
                    let final_x_fp16 = launch_hc_mix(
                        &ctx,
                        &self.final_hc,
                        &self.scratch,
                        b as i32,
                        &mut hc_state,
                    )?;
                    dispatch_fused_lmhead_topk(
                        &ctx,
                        &self.lm_head,
                        &self.scratch,
                        (self.scratch.x_in.device_ptr(), final_x_fp16),
                        b as i32,
                        LMHEAD_TOPK_MAX_K as i32,
                    )?;
                }
                self.dispatch_eager_decode_output_tail(b, out_mode)?;
                let reason = if use_qsa_sparse_decode {
                    qwen4_kernels::backend::GRAPH_BREAK_QSA_SHAPE_CHANGE
                } else {
                    qwen4_kernels::backend::GRAPH_BREAK_EAGER_FALLBACK
                };
                qwen4_kernels::global_kernel_coverage()
                    .record_decode_step_with_reason(false, reason);
                Ok(0)
            }
        }
    }

    /// Stamps `PERENCE_TRACE_VERIFY_BEGIN` (`%globaltimer`) into the current trace round right
    /// before a decode / verify forward. No launch when the trace ring is unbound.
    pub(in crate::gpu_engine) fn launch_verify_begin_stamp(&self) -> Result<()> {
        if self.gpu_trace.is_none() {
            return Ok(());
        }
        let Some(ref stamp_fn) = self.kernels.trace_stamp_v13_sm120 else {
            return Ok(());
        };
        let mut phase = 0u32; // PERENCE_TRACE_VERIFY_BEGIN
        // SAFETY: Kernel arguments match `trace_stamp_v13_sm120` (1 arg).
        unsafe {
            let mut args: [*mut c_void; 1] = [(&mut phase as *mut u32).cast()];
            stamp_fn.launch((1, 1, 1), (1, 1, 1), 0, self.backend.raw_stream(), &mut args)?;
        }
        Ok(())
    }

    pub(in crate::gpu_engine) fn sync_and_read_logits(&mut self, rows: usize) -> Result<()> {
        self.backend.synchronize()?;
        let n_floats = rows * VOCAB_SIZE;
        self.scratch
            .logits
            .copy_to_host(f32_slice_as_bytes_mut(&mut self.host_logits[..n_floats]))
            .context("copy logits DtoH")?;
        Ok(())
    }

    pub(in crate::gpu_engine) fn ensure_decode_out_pinned(&mut self) -> Result<()> {
        if self.decode_out_pinned.is_none() {
            self.decode_out_pinned = Some(
                self.backend
                    .alloc_pinned_host_bytes(64)
                    .context("alloc decode_out_pinned")?,
            );
        }
        Ok(())
    }

    /// Copies `count` (`1..=8`) GPU-computed `i32` token IDs (4..32 bytes) via pinned async
    /// D2H and synchronizes the stream (replaces 1..8 MB logits copies on greedy decode!).
    pub(in crate::gpu_engine) fn sync_and_read_i32_ids(
        &mut self,
        dev_ptr: u64,
        count: usize,
    ) -> Result<[i32; MAX_DECODE_BATCH]> {
        debug_assert!(count <= MAX_DECODE_BATCH);
        self.ensure_decode_out_pinned()?;
        let bytes = count * 4;
        let stream = self.backend.raw_stream();
        {
            let pinned = self
                .decode_out_pinned
                .as_mut()
                .expect("decode_out_pinned allocated");
            self.mem_ops.memcpy_dtoh_async(
                &mut pinned.as_mut_slice()[..bytes],
                dev_ptr,
                stream,
            )?;
        }
        self.backend.synchronize()?;
        let pinned = self
            .decode_out_pinned
            .as_ref()
            .expect("decode_out_pinned allocated");
        let raw = pinned.as_slice();
        let mut out = [0i32; MAX_DECODE_BATCH];
        for (i, slot) in out.iter_mut().take(count).enumerate() {
            *slot = i32::from_le_bytes([
                raw[i * 4],
                raw[i * 4 + 1],
                raw[i * 4 + 2],
                raw[i * 4 + 3],
            ]);
        }
        Ok(out)
    }

    /// Copies the 36-byte `mtp_accepted_ids_dev` (`[0..32)` accepted ids, `[32..36)`
    /// `num_accepted`) in ONE pinned async D2H instead of 1..8 MB of logits.
    pub(in crate::gpu_engine) fn sync_and_read_mtp_verify(
        &mut self,
        k_drafts: usize,
    ) -> Result<([i32; MAX_DECODE_BATCH], usize)> {
        debug_assert!((1..=MAX_VERIFY_DRAFTS).contains(&k_drafts));
        self.ensure_decode_out_pinned()?;
        let stream = self.backend.raw_stream();
        let acc_ptr = self.scratch.mtp_accepted_ids_dev.device_ptr();
        {
            let pinned = self
                .decode_out_pinned
                .as_mut()
                .expect("decode_out_pinned allocated");
            self.mem_ops.memcpy_dtoh_async(
                &mut pinned.as_mut_slice()[..MTP_VERIFY_READBACK_BYTES],
                acc_ptr,
                stream,
            )?;
        }
        self.backend.synchronize()?;
        let pinned = self
            .decode_out_pinned
            .as_ref()
            .expect("decode_out_pinned allocated");
        Ok(parse_mtp_verify_readback(
            &pinned.as_slice()[..MTP_VERIFY_READBACK_BYTES],
            k_drafts,
        ))
    }

    /// Runs chunked prefill followed by live token-by-token (or lossless V7 MTP speculative)
    /// streaming decode. `on_token` is invoked immediately for each non-EOS token; returning
    /// `false` stops generation immediately.
    pub fn generate_stream<F>(
        &mut self,
        input: &GenerateInput,
        on_token: F,
    ) -> Result<GenerateSummary>
    where
        F: FnMut(i32) -> bool,
    {
        self.generate_stream_ext(input, &GenerateRequestExt::default(), on_token)
    }

    /// [`Self::generate_stream`] plus the PERENCE request context: XML tool-call grammar
    /// drafting from `ext.tools_json`, L3 vision-cache reuse keyed by the raw image SHA-256,
    /// TTL / ZDR retention from `ext.contract`, and an end-of-turn [`TurnTrace`] recorded
    /// after the last token was emitted.
    ///
    /// [`TurnTrace`]: crate::telemetry::TurnTrace
    pub fn generate_stream_ext<F>(
        &mut self,
        input: &GenerateInput,
        ext: &GenerateRequestExt,
        on_token: F,
    ) -> Result<GenerateSummary>
    where
        F: FnMut(i32) -> bool,
    {
        self.restore_single_stream_l2_persist();
        let result = self.generate_stream_traced(input, ext, (true, false), None, on_token);
        self.scrub_single_stream_after_turn(ext);
        result
    }

    /// [`Self::generate_stream_ext`]; `publish_trace == false` leaves the turn trace on the
    /// summary only (continuous-batching prefill publishes the slot's trace at finish).
    /// When `force_dflash2_prefill == true` (concurrent `prefill_slot` with an active
    /// `ConcurrentSpecPool`), prompt DFlash2 ring ingest still runs even though `max_tokens`
    /// is temporarily clamped to `1` for prefill-only execution.
    pub(in crate::gpu_engine) fn generate_stream_traced<F>(
        &mut self,
        input: &GenerateInput,
        ext: &GenerateRequestExt,
        (publish_trace, force_dflash2_prefill): (bool, bool),
        yield_gate: Option<&mut dyn FnMut(usize) -> bool>,
        mut on_token: F,
    ) -> Result<GenerateSummary>
    where
        F: FnMut(i32) -> bool,
    {
        let tool_grammar = build_tool_call_drafter(ext);
        let turn_start = Instant::now();
        let hw_from_ms = self.nvml.now_ms();
        let vision_policy = VisionCachePolicy::for_request(ext);
        let vision_claim = vision_policy.fenced_device_claim(&self.run_fence, turn_start);
        self.release_stale_device_images();
        let vision_keys = request_vision_keys(input, ext, &vision_policy);
        let (l3_hits, l3_pinned) = match self.inject_l3_vision_embeddings(
            input,
            ext,
            (&vision_policy, &vision_keys, vision_claim.as_ref()),
        ) {
            Ok(pair) => pair,
            Err(err) => {
                self.vision_cache.drop_unclaimed();
                return Err(err);
            }
        };
        let vision_cache_hits = l3_pinned.iter().filter(|p| p.is_some()).count();
        if let Some(ref hist) = self.moe_hist {
            self.mem_ops.memset_zero_async(
                hist.device_ptr(),
                hist.bytes(),
                self.backend.raw_stream(),
            )?;
        }
        if let Some(ref trace) = self.gpu_trace {
            // Stream-ordered, no sync: this turn's rounds start at slot 0 of a clean ring.
            let stream = self.backend.raw_stream();
            self.mem_ops
                .memset_zero_async(trace.ring.device_ptr(), trace.ring.bytes(), stream)?;
            self.mem_ops.memset_zero_async(trace.round_ptr, 4, stream)?;
        }

        let session = session_prefix_for(input, ext);

        let mut generated: Vec<i32> = Vec::with_capacity(input.max_tokens.min(8192));
        let mut emit_ns: Vec<u64> = Vec::with_capacity(input.max_tokens.min(8192));
        self.single_yield = None;
        self.single_think = ThinkingBudgetTracker::new(
            &input.prompt_tokens,
            self.tokenizer.think_open_id(),
            self.tokenizer.think_close_id(),
            ext.thinking_budget_soft,
            ext.thinking_budget_hard,
        );
        let result = self.generate_stream_inner(
            input,
            tool_grammar.as_ref(),
            session.as_ref(),
            (&vision_keys, &l3_pinned),
            (turn_start, force_dflash2_prefill, yield_gate, ext),
            |tok| {
                emit_ns.push(turn_start.elapsed().as_nanos() as u64);
                generated.push(tok);
                on_token(tok)
            },
        );

        // Everything below runs after the last token reached the client.
        let stored = self.store_new_vision_embeddings(input, ext, &vision_policy, &vision_keys);
        // Image state a request may not cache (ZDR, read-only, blind, final turn) leaves
        // the device with its turn; also drop claims if DELETE arrived mid-turn.
        self.vision_cache.drop_unclaimed();
        self.release_stale_device_images();
        let mut summary = result?;
        stored?;
        summary.reasoning_tokens = count_reasoning_tokens(
            &input.prompt_tokens,
            &generated,
            self.tokenizer.think_open_id(),
            self.tokenizer.think_close_id(),
        );
        summary.vision_cache_hits = vision_cache_hits;
        let (mut gpu_rounds, moe_hist) = self.read_turn_gpu_readback()?;
        // Backfill GPU active time from exact CUDA-event / step measurements when kernels did
        // not stamp the `%globaltimer` ring (B=1 plain, LogitsOnly, or DFlash2 draft intervals)
        // so `gpu_active_ms` is never falsely 0.0 and DFlash2 GPU time is never misbilled to
        // `host_gap_ms`.
        let dflash2_ns = summary.decode_stats.dflash2_us.saturating_mul(1_000);
        if gpu_rounds.is_empty() && summary.decode_stats.verify_us > 0 {
            let ver_ns = summary.decode_stats.verify_us.saturating_mul(1_000);
            gpu_rounds.push(crate::telemetry::GpuRoundStamp {
                tvb: 1,
                tve: 1 + ver_ns,
                tdb: if dflash2_ns > 0 { 1 } else { 0 },
                tde: if dflash2_ns > 0 { 1 + dflash2_ns } else { 0 },
                p1: 0.0,
                margin: 0.0,
                ent: 0.0,
                round: 0,
            });
        } else if dflash2_ns > 0 && gpu_rounds.iter().all(|r| r.tdb == 0 && r.tde == 0) {
            let per_round = dflash2_ns / gpu_rounds.len().max(1) as u64;
            if per_round > 0 {
                for r in &mut gpu_rounds {
                    r.tdb = r.tvb.saturating_sub(per_round);
                    r.tde = r.tvb;
                }
            }
        }
        let breakdown = summary.decode_stats.prefill_breakdown;
        let trace = Arc::new(crate::telemetry::TurnTrace {
            request_id: ext.request_id.clone().unwrap_or_default(),
            completion_tokens: summary.completion_tokens,
            reasoning_tokens: summary.reasoning_tokens,
            token_emit_ns: emit_ns,
            gpu_rounds,
            host_rounds: std::mem::take(&mut summary.host_rounds),
            moe_hist,
            hw: self.nvml.window(hw_from_ms, self.nvml.now_ms()),
            cache: cache_snap_with_pool(
                crate::telemetry::CacheSnap {
                    session_cache_reused_tokens: summary.session_cache_reused_tokens,
                    vision_cache_hits,
                    vision_cache_misses: input.images.len().saturating_sub(vision_cache_hits),
                    ..crate::telemetry::CacheSnap::default()
                },
                self.concurrent_telemetry(),
            ),
            prefill: crate::telemetry::PrefillGpu {
                prompt_tokens: summary.prompt_tokens,
                vision_ms: breakdown.vision_us as f64 / 1000.0,
                restore_ms: breakdown.restore_us as f64 / 1000.0,
                prefill_ms: breakdown.prefill_us as f64 / 1000.0,
                tok0_ms: breakdown.tok0_us as f64 / 1000.0,
            },
            http: crate::telemetry::HttpPhase::default(),
        });
        // A yielded turn keeps decoding in a slot, which publishes its trace at finish.
        let zdr = ext.contract.as_ref().is_some_and(|c| c.zdr);
        if publish_trace && !zdr && self.single_yield.is_none() {
            self.trace_ring.push(Arc::clone(&trace));
        }
        summary.turn_trace = Some(trace);
        if l3_hits > 0 {
            info!(l3_hits, "served images from the L3 BF16 vision cache");
        }
        Ok(summary)
    }

    pub(in crate::gpu_engine) fn try_yield_single_stream(
        &mut self,
        yield_gate: &mut Option<&mut dyn FnMut(usize) -> bool>,
        prompt_len: usize,
        generated: usize,
    ) -> bool {
        let Some(gate) = yield_gate.as_deref_mut() else {
            return false;
        };
        let kv_rows = self.cur_pos as usize;
        if !single_stream_can_yield(kv_rows, prompt_len, generated) || !gate(generated) {
            return false;
        }
        self.single_yield = Some(LiveSingleYield {
            kv_rows,
            rope_pos: self.next_rope_pos,
        });
        true
    }

    pub(in crate::gpu_engine) fn generate_stream_inner<F>(
        &mut self,
        input: &GenerateInput,
        tool_grammar: Option<&crate::tool_routing::ToolCallGrammarDrafter>,
        session: Option<&SessionPrefix<'_>>,
        (vision_keys, l3_pinned): (&[VramVisionKey], &[Option<super::VisionDevBuf>]),
        (turn_start, force_dflash2_prefill, mut yield_gate, ext): (
            Instant,
            bool,
            super::YieldGate<'_>,
            &GenerateRequestExt,
        ),
        mut on_token: F,
    ) -> Result<GenerateSummary>
    where
        F: FnMut(i32) -> bool,
    {
        let prompt_len = input.prompt_tokens.len();
        if prompt_len == 0 {
            bail!("prompt_tokens must not be empty");
        }
        if input.pos_t.len() != prompt_len
            || input.pos_h.len() != prompt_len
            || input.pos_w.len() != prompt_len
        {
            bail!("mRoPE position vector lengths must match prompt_tokens length");
        }
        if prompt_len >= self.config.max_seq_len {
            bail!(
                "prompt length {prompt_len} reaches or exceeds max_seq_len {}",
                self.config.max_seq_len
            );
        }

        let t_start = Instant::now();
        let stream = self.backend.raw_stream();
        let mut prefill_breakdown = PrefillBreakdown::default();

        // 1. Zero-copy VRAM image encoding + slab-backed VRAM LRU cache.
        //    - ZDR, blind-key, and deleted runs NEVER read or insert into `self.vision_cache`,
        //      using request-local `VisionDevBuf` pins only (no cross-tenant eviction).
        //    - `l3_pinned` pins every pre-resolved hit for the duration of the turn so >64-image
        //      requests never lose earlier images to LRU eviction.
        //    - Misses encode into the persistent `vit_out_scratch` + `vision_slab` (zero
        //      per-image `cuMemAlloc`/`cuMemFree` stalls).
        let mut mm_embeds_ptr = 0u64;
        let mut mm_slots_all: Vec<i32> = Vec::new();
        let mut _mm_pinned_guards: Vec<super::VisionDevBuf> = Vec::new();
        if !input.images.is_empty() {
            let t_vis = Instant::now();
            let expected_mm: usize = input.images.iter().map(|im| im.num_merged_tokens).sum();
            if vision_keys.len() != input.images.len() {
                bail!(
                    "{} VRAM vision keys for {} images",
                    vision_keys.len(),
                    input.images.len()
                );
            }
            let img_keys: Vec<(VramVisionKey, (usize, usize, usize))> = input
                .images
                .iter()
                .zip(vision_keys)
                .map(|(img, key)| (key.clone(), img.grid_thw))
                .collect();

            let now = Instant::now();
            let vision_policy = VisionCachePolicy::for_request(ext);
            let allow_shared_vision =
                vision_policy.allow_read && vision_policy.admitted_by(&self.run_fence);
            let vision_claim = if allow_shared_vision {
                vision_policy.fenced_device_claim(&self.run_fence, now)
            } else {
                None
            };
            let mut hit_devs: Vec<(super::VisionDevBuf, usize)> = Vec::new();
            let mut plan_slot = 0usize;
            let plan = plan_vision_batch(&img_keys, |(h, grid_thw)| {
                let idx = plan_slot;
                plan_slot += 1;
                if let Some(pin) = l3_pinned.get(idx).and_then(Option::as_ref) {
                    hit_devs.push((pin.clone(), pin.bytes()));
                    return true;
                }
                if !allow_shared_vision {
                    return false;
                }
                let Some(hit) = self.vision_cache.get(&h, grid_thw, now) else {
                    return false;
                };
                if let Some(claim) = &vision_claim {
                    self.vision_cache.claim(&h, grid_thw, claim.clone());
                }
                hit_devs.push(hit);
                true
            });

            // Batch ALL unique cache-miss images into ONE zero-alloc `encode_image_refs_into_device_ptr`.
            let mut miss_devs: Vec<(super::VisionDevBuf, usize)> =
                Vec::with_capacity(plan.unique_miss_indices.len());
            if !plan.unique_miss_indices.is_empty() {
                let expected_miss_merged: usize = plan
                    .unique_miss_indices
                    .iter()
                    .map(|&idx| input.images[idx].num_merged_tokens)
                    .sum();
                let miss_total_bytes = expected_miss_merged * HIDDEN_SIZE * 4;
                let (vit_scratch_ptr, vit_scratch_cap) =
                    self.ensure_vit_out_scratch(miss_total_bytes)?;
                let vit = self.vision.as_ref().ok_or_else(|| {
                    anyhow!(
                        "request contains {} image(s), but vision encoder is disabled",
                        input.images.len()
                    )
                })?;
                let miss_refs: Vec<_> = plan
                    .unique_miss_indices
                    .iter()
                    .map(|&idx| &input.images[idx])
                    .collect();
                let encoded_merged = vit
                    .encode_image_refs_into_device_ptr(
                        &self.backend,
                        &miss_refs,
                        vit_scratch_ptr,
                        vit_scratch_cap,
                    )
                    .context("encode multimodal image batch on GPU with VisionEncoderGpu")?;
                if encoded_merged < expected_miss_merged {
                    bail!(
                        "vision encoder batch returned {encoded_merged} merged tokens, expected {expected_miss_merged}"
                    );
                }

                let mut byte_off = 0usize;
                for &img_idx in &plan.unique_miss_indices {
                    let bytes = input.images[img_idx].num_merged_tokens * HIDDEN_SIZE * 4;
                    let per_img_dev = self.alloc_vision_dev_buf(bytes)?;
                    self.mem_ops.memcpy_dtod_async(
                        per_img_dev.device_ptr(),
                        vit_scratch_ptr + byte_off as u64,
                        bytes,
                        stream,
                    )?;
                    byte_off += bytes;
                    if allow_shared_vision && vision_claim.is_some() {
                        let (h, grid_thw) = img_keys[img_idx].clone();
                        self.vision_cache.insert(
                            h,
                            grid_thw,
                            per_img_dev.clone(),
                            bytes,
                            vision_claim.clone(),
                        );
                    }
                    miss_devs.push((per_img_dev, bytes));
                }
            }

            let total_mm_bytes = expected_mm * HIDDEN_SIZE * 4;
            if plan.slot_sources.len() == 1 {
                let (dev, bytes) = match plan.slot_sources[0] {
                    VisionSlotSource::CacheHit(i) => &hit_devs[i],
                    VisionSlotSource::EncodedMiss(i) => &miss_devs[i],
                };
                if *bytes != total_mm_bytes {
                    bail!(
                        "vision encoder returned {} bytes, expected {total_mm_bytes}",
                        *bytes
                    );
                }
                mm_embeds_ptr = dev.device_ptr();
                _mm_pinned_guards.push(dev.clone());
            } else {
                let dst_base = self
                    .scratch
                    .ensure_mm_embeds_buf(&self.backend, total_mm_bytes)?;
                let mut dst_off = 0usize;
                for src in &plan.slot_sources {
                    let (dev, bytes) = match *src {
                        VisionSlotSource::CacheHit(i) => &hit_devs[i],
                        VisionSlotSource::EncodedMiss(i) => &miss_devs[i],
                    };
                    self.mem_ops.memcpy_dtod_async(
                        dst_base + dst_off as u64,
                        dev.device_ptr(),
                        *bytes,
                        stream,
                    )?;
                    dst_off += *bytes;
                    _mm_pinned_guards.push(dev.clone());
                }
                if dst_off != total_mm_bytes {
                    bail!(
                        "vision encoder assembled {dst_off} bytes, expected {total_mm_bytes}"
                    );
                }
                mm_embeds_ptr = dst_base;
            }

            mm_slots_all.reserve(prompt_len);
            let mut cursor = 0i32;
            for &tok in &input.prompt_tokens {
                if tok == IMAGE_PAD_ID {
                    mm_slots_all.push(cursor);
                    cursor += 1;
                } else {
                    mm_slots_all.push(-1);
                }
            }
            if cursor as usize != expected_mm {
                bail!(
                    "prompt has {cursor} <|image_pad|> tokens, but vision encoder produced {expected_mm} tokens"
                );
            }
            prefill_breakdown.vision_us = t_vis.elapsed().as_micros() as u64;
        }

        let mtp_active = self.mtp.is_some() && self.config.mtp_steps > 0;
        let mtp_compat = super::snapshot_requires_mtp_kv(
            mtp_active,
            self.dflash2.is_some(),
            self.dflash2_sync_mtp,
        );
        let ple_active = self.ple_layer1.is_some();

        // 1b. Tool-aware `.q4state` prefix restore (< 0.04 ms VRAM DtoD across tools!).
        let mut state_restore_ms = 0.0f64;
        let mut prefix_reused_tokens = 0usize;
        let compat_ctx = SnapshotCompatCtx {
            prompt_len,
            kv_dtype: self.kv_cache_dtype,
            mtp_active: mtp_compat,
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

        // 1c. L2 conversation checkpoint & compute-skipping Auto-L1 static system prefix:
        // whichever of baked L1 / L2 / static system prefix reuses more tokens wins.
        let session_state =
            session.and_then(|sp| self.lookup_session_state(sp, &input.prompt_tokens, &compat_ctx));
        let now_inst = Instant::now();
        let static_prefix_policy = super::resolve_static_prefix_policy(ext);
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
        let mut session_cache_reused_tokens = 0usize;
        let mut restored_state: Option<Arc<FrozenToolState>> = None;
        // Ring identity of the checkpoint the prefix came from.
        let mut ring_id: Option<Dflash2RingId> = None;
        let live_tenant = super::live_single_prefix_tenant_scope(ext);
        let live_prefix_read_allowed = super::can_read_live_single_prefix(
            ext,
            !input.images.is_empty(),
            self.scrub_vram_on_release,
        );
        let live_prefix_write_ttl = super::live_single_prefix_write_ttl(
            ext,
            !input.images.is_empty(),
            self.scrub_vram_on_release,
        );
        let best_snapshot_depth = source_depth.max(
            best_static_or_radix
                .as_ref()
                .map_or(0, |st| st.header().prompt_token_len),
        );
        let live_single_hit = live_prefix_read_allowed
            .then(|| {
                super::match_live_single_prefix(
                    self.live_single_prefix.as_ref(),
                    &input.prompt_tokens,
                    live_tenant.as_deref(),
                    self.weights_fingerprint,
                    self.cur_pos,
                    best_snapshot_depth,
                    Instant::now(),
                )
            })
            .flatten();
        // Consume/invalidate any prior live state before mutating single-stream VRAM.
        self.live_single_prefix = None;
        let used_live_single_prefix = live_single_hit.is_some();
        let mut start = if let Some(live_depth) = live_single_hit {
            // Upgrade 3: L1 hot-slot retention in live GPU VRAM (`0.00 ms` restore copy,
            // skips re-prefilling the prior turn assistant reply).
            session_cache_reused_tokens = live_depth;
            if self.wave3c.qsa.as_ref().is_some_and(|q| q.valid_len < live_depth) {
                self.invalidate_qsa();
            }
            live_depth
        } else if use_static_prefix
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
                    restored_state = Some(state);
                    ring_id = static_prefix_policy.map(|(tenant_id, _, _)| {
                        dflash2_static_prefix_ring_id(tenant_id, &input.prompt_tokens[..depth])
                    });
                    depth
                }
                Err(err) => {
                    warn!(
                        error = %err,
                        "failed to restore static system prefix state; falling back to full prefill"
                    );
                    self.reset_request_state()?;
                    0
                }
            }
        } else if let (PrefixSource::Session(depth), Some(state)) =
            (source, session_state)
        {
            let t_rest = Instant::now();
            match self.restore_session_state(&state) {
                Ok(()) => {
                    let rest_us = t_rest.elapsed().as_micros() as u64;
                    state_restore_ms = rest_us as f64 / 1000.0;
                    prefill_breakdown.restore_us = rest_us;
                    session_cache_reused_tokens = depth;
                    restored_state = Some(Arc::new(state));
                    ring_id = session.and_then(|sp| {
                        dflash2_session_ring_id(
                            sp.contract.as_ref(),
                            &input.prompt_tokens[..depth],
                            &sp.image_hashes,
                            &sp.mrope,
                        )
                    });
                    depth
                }
                Err(err) => {
                    warn!(
                        error = %err,
                        "failed to restore L2 session checkpoint; falling back to full prefill"
                    );
                    self.reset_request_state()?;
                    0
                }
            }
        } else if let (PrefixSource::ToolBank(_), Some(state)) = (source, matched_state) {
            let key = ToolStateKey::new(
                state.header().tool_id.clone(),
                state.header().release.clone(),
            );
            let slen = state.header().prompt_token_len;
            if self.vram_state_clean_key.as_ref() == Some(&key) && self.cur_pos == slen as i32 {
                prefix_reused_tokens = slen;
                restored_state = Some(state);
                ring_id = Some(dflash2_tool_bank_ring_id(&input.prompt_tokens[..slen]));
                slen
            } else {
                let t_rest = Instant::now();
                match self.restore_tool_state(&state) {
                    Ok(()) => {
                        let rest_us = t_rest.elapsed().as_micros() as u64;
                        state_restore_ms = rest_us as f64 / 1000.0;
                        prefill_breakdown.restore_us = rest_us;
                        prefix_reused_tokens = slen;
                        restored_state = Some(state);
                        ring_id = Some(dflash2_tool_bank_ring_id(&input.prompt_tokens[..slen]));
                        slen
                    }
                    Err(err) => {
                        warn!(
                            error = %err,
                            tool = %key.tool_id,
                            release = %key.release,
                            "failed to restore .q4state; falling back to full prefill"
                        );
                        self.reset_request_state()?;
                        0
                    }
                }
            }
        } else {
            self.reset_request_state()?;
            0
        };

        // Executing any tokens beyond the restored prefix mutates GDN recurrent state in VRAM.
        self.vram_state_clean_key = None;
        self.live_single_prefix = None;
        let need_speculative = should_run_speculative_prefill(input.max_tokens);
        let need_dflash2_prefill = need_speculative || force_dflash2_prefill;
        // DFlash2 ring: restored with the prefix when a snapshot of exactly that prefix
        // exists, otherwise invalid until the window refills (drafting falls back to MTP).
        // Calls with `max_tokens <= 1` skip speculative prefill unless `force_dflash2_prefill`
        // keeps the ring warm for concurrent multi-slot speculative decoding.
        if need_dflash2_prefill {
            if !used_live_single_prefix {
                self.dflash2_begin_request(ring_id.as_ref())?;
            }
        } else if let Some(ref mut d) = self.dflash2 {
            d.coverage.reset();
        }

        // Populate MTP KV boundary position `slen - 1` using the snapshot's persisted
        // `hidden[slen - 1]` and the first user token `prompt_tokens[slen]`.
        if need_speculative
            && start > 0
            && mtp_active
            && let Some(ref state) = restored_state
        {
            let boundary_hc = state.mtp_last_hc();
            if boundary_hc.len() == HC_STREAM_BYTES {
                self.mem_ops.memcpy_htod_async(
                    self.scratch.last_hc_streams.device_ptr(),
                    boundary_hc,
                    stream,
                )?;
                self.dispatch_mtp_batch(&MtpBatchArgs {
                    hc_src_ptr: self.scratch.last_hc_streams.device_ptr(),
                    next_tokens: &input.prompt_tokens[start..start + 1],
                    pos_t: &input.pos_t[start..start + 1],
                    pos_h: &input.pos_h[start..start + 1],
                    pos_w: &input.pos_w[start..start + 1],
                    kv_start_pos: (start - 1) as i32,
                    lm_head_mode: LmHeadMode::Skip,
                })?;
            }
        }

        // Compute next 1D text RoPE position strictly after all 3D mRoPE prompt positions.
        self.next_rope_pos = mrope_next_pos(&input.pos_t, &input.pos_h, &input.pos_w);

        let mut single_grammar = input
            .json_schema
            .as_ref()
            .map(|schema| self.new_grammar_state(schema, ext, &input.prompt_tokens));

        // Speculative decode runs whenever MTP or DFlash2 can draft (`mtp_steps = 0` with
        // DFlash2 still drafts, and the grammar / suffix drafters ride on either).
        // Single-stream JSON Schema uses optimistic lazy grammar verification + draft pruning
        // so `C = 1` JSON runs full DFlash2 speculation and fast GPU sampling on the >98%
        // happy path, falling back to `sample_masked_from_x_in_row` ONLY when an unconstrained
        // token violates the schema (100% schema-valid with ~2x lower TTFT).
        let spec_active = single_stream_spec_active(mtp_active, self.dflash2.is_some());
        let lookahead_planner = if spec_active && self.config.enable_json_lookahead {
            input.json_lookahead.as_ref()
        } else {
            None
        };

        let req_seed = if input.sampling.seed != 0 {
            input.sampling.seed
        } else {
            fresh_entropy_seed()
        };
        let mut gpu_rng_step: u32 = 0;
        let use_fused_topk = self.can_use_fused_nvfp4_lmhead_topk();
        let decode_out_mode = select_decode_output_mode(
            &input.sampling,
            self.kernels.supports_gpu_argmax(),
            use_fused_topk,
        );
        let use_gpu_fast_sampling = decode_out_mode != DecodeOutputMode::LogitsOnly;
        let use_gpu_mtp_verify = match decode_out_mode {
            DecodeOutputMode::GpuGreedyTop1 => {
                use_fused_topk
                    || can_use_gpu_mtp_greedy_verify(
                        &input.sampling,
                        self.kernels.supports_gpu_argmax(),
                        self.kernels.gpu_mtp_greedy_verify.is_some(),
                    )
            }
            DecodeOutputMode::GpuStochasticTop32 => use_fused_topk,
            DecodeOutputMode::LogitsOnly => false,
        };
        let use_mtp_shortlist = use_gpu_mtp_verify
            && should_use_mtp_shortlist(
                self.tokenizer
                    .prompt_in_shortlist_ratio(&input.prompt_tokens, &self.shortlist_ids_host),
                self.lm_head_shortlist_ids.is_some(),
            );
        let prefill_tok0_uses_gpu_topk = use_gpu_fast_sampling && use_fused_topk;

        // 2. Chunked Prefill (`<= max_prefill_chunk` tokens/chunk; 2048 on RTX 5090 / PRO 6000, 256 on GB10).
        //    Pillar 2 / V23: Defer last-chunk MTP KV sync (`b > 1`) AND last-chunk DFlash2
        //    context ingest until AFTER `tok0` SSE flush so TTFT never waits on drafter warmup!
        let t_prefill = Instant::now();
        let mut deferred_mtp_sync: Option<(usize, usize)> = None;
        let mut deferred_dflash2_ingest: Option<(usize, usize, usize)> = None;
        // With DFlash2 loaded MTP never drafts once the ring is valid, so its KV fill over the
        // prompt is skipped unless `QWEN4_DFLASH2_SYNC_MTP` asks for it.
        let run_mtp_prefill = need_speculative
            && should_run_mtp_prefill_chunk(mtp_active, self.dflash2.is_some(), self.dflash2_sync_mtp);
        // Background Engram warming waits while this prefill reads (resumed on every exit).
        let engram_rt = self.ssd_engram.clone();
        let engram_pause = WarmupPauseGuard::new(move |paused| {
            if let Some(rt) = &engram_rt {
                rt.pause_warmup(paused);
            }
        });
        // L2 checkpoint at the last turn boundary (see [`safe_session_checkpoint_depth`]):
        // the prefill stops there, seals the state, then runs the generation cue, so the
        // next turn (which renders this cue differently) still hits the checkpoint.
        let restored_start = start;
        let safe_depth = safe_session_checkpoint_depth(&input.prompt_tokens);
        let is_generic_session = ext.contract.is_none();
        let mut checkpoint_split = session
            .filter(|sp| sp.save)
            .and(safe_depth)
            .filter(|&d| {
                if is_generic_session {
                    // On anonymous cold prompts > 5,120 tokens (e.g. H1 Cold 8K), skip the
                    // synchronous pre-tok0 split capture to save ~230 ms TTFT while keeping
                    // <= 5K multi-turn conversations turn-boundary cached.
                    prompt_len <= 5120
                        && super::should_split_generic_session_checkpoint(d, restored_start)
                } else {
                    d > start
                }
            });
        let mut static_prefix_split = match (static_prefix_policy, static_prefix_depth) {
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
        let split_saved = checkpoint_split.is_some();
        let ev_pf_start = self.mem_ops.create_timing_event().ok();
        let ev_pf_end = self.mem_ops.create_timing_event().ok();
        if let Some(ev) = ev_pf_start {
            let _ = self.mem_ops.record_event(ev, stream);
        }
        self.ecu_supervisor
            .set_workload_regime(crate::adaptive_ecu::WorkloadRegime::ComputePrefill);
        while start < prompt_len {
            if prefill_cancelled(self.single_stop.as_ref()) {
                bail!("request cancelled during prefill at token {start}/{prompt_len}");
            }
            let pf_chunk = self
                .ecu_supervisor
                .power_policy()
                .prefill_chunk_cap(self.max_prefill_chunk, self.ecu_supervisor.snapshot().temp_c)
                .max(1);
            let end = (start + pf_chunk)
                .min(prompt_len)
                .min(checkpoint_split.unwrap_or(usize::MAX))
                .min(static_prefix_split.unwrap_or(usize::MAX));
            let b = end - start;
            let is_last = end == prompt_len;
            let is_split_boundary =
                static_prefix_split == Some(end) || checkpoint_split == Some(end);
            let chunk_mm_slots = if !mm_slots_all.is_empty()
                && mm_slots_all[start..end].iter().any(|&s| s >= 0)
            {
                Some(&mm_slots_all[start..end])
            } else {
                None
            };

            let last_lm_mode = if !is_last {
                LmHeadMode::Skip
            } else if prefill_tok0_uses_gpu_topk {
                self.upload_gpu_sample_ctrl(0, &input.sampling, req_seed, gpu_rng_step)?;
                gpu_rng_step = gpu_rng_step.wrapping_add(1);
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

            {
                let _nvtx = crate::nvtx::range(c"prefill_chunk");
                self.dispatch_40_layers(&ForwardStep {
                    tokens: &input.prompt_tokens[start..end],
                    pos_t: &input.pos_t[start..end],
                    pos_h: &input.pos_h[start..end],
                    pos_w: &input.pos_w[start..end],
                    mm_embeds_ptr,
                    mm_slots: chunk_mm_slots,
                    engram_history: &input.prompt_tokens[..end],
                    engram_prefix_len: start,
                    start_pos: start as i32,
                    lm_head_mode: last_lm_mode,
                    record_ckpts: false,
                })?;
            }
            if need_dflash2_prefill {
                if is_last {
                    deferred_dflash2_ingest = Some((start, b, prompt_len));
                } else {
                    self.dflash2_ingest_forward(start, b, prompt_len)?;
                }
            }

            // On split boundaries (`static_prefix_split` / `checkpoint_split`), snapshot
            // `last_hc_streams` BEFORE `dispatch_mtp_batch` overwrites `scratch.hc_streams`
            // and only advance MTP KV through `end - 1` so row `end - 1` is not polluted by
            // the post-boundary token `prompt_tokens[end]`.
            if need_speculative && mtp_active {
                if is_last {
                    let last_hc_src = self.scratch.hc_streams.device_ptr()
                        + ((b - 1) * HC_STREAM_BYTES) as u64;
                    self.mem_ops.memcpy_dtod_async(
                        self.scratch.last_hc_streams.device_ptr(),
                        last_hc_src,
                        HC_STREAM_BYTES,
                        stream,
                    )?;
                    if b > 1 && run_mtp_prefill {
                        deferred_mtp_sync = Some((start, end));
                    } else if run_mtp_prefill {
                        self.mtp_kv_valid_len = end;
                    }
                } else if is_split_boundary {
                    self.mem_ops.memcpy_dtod_async(
                        self.scratch.last_hc_streams.device_ptr(),
                        self.scratch.hc_streams.device_ptr() + ((b - 1) * HC_STREAM_BYTES) as u64,
                        HC_STREAM_BYTES,
                        stream,
                    )?;
                    if b > 1 && run_mtp_prefill {
                        self.dispatch_mtp_batch(&MtpBatchArgs {
                            hc_src_ptr: self.scratch.hc_streams.device_ptr(),
                            next_tokens: &input.prompt_tokens[start + 1..end],
                            pos_t: &input.pos_t[start + 1..end],
                            pos_h: &input.pos_h[start + 1..end],
                            pos_w: &input.pos_w[start + 1..end],
                            kv_start_pos: start as i32,
                            lm_head_mode: LmHeadMode::Skip,
                        })?;
                    }
                    if run_mtp_prefill {
                        self.mtp_kv_valid_len = end;
                    }
                } else if run_mtp_prefill {
                    self.dispatch_mtp_batch(&MtpBatchArgs {
                        hc_src_ptr: self.scratch.hc_streams.device_ptr(),
                        next_tokens: &input.prompt_tokens[start + 1..end + 1],
                        pos_t: &input.pos_t[start + 1..end + 1],
                        pos_h: &input.pos_h[start + 1..end + 1],
                        pos_w: &input.pos_w[start + 1..end + 1],
                        kv_start_pos: start as i32,
                        lm_head_mode: LmHeadMode::Skip,
                    })?;
                    self.mtp_kv_valid_len = end;
                }
            }

            if static_prefix_split == Some(end)
                && let Some((tenant_id, ttl_secs, true)) = static_prefix_policy
            {
                static_prefix_split = None;
                let full_rope_pos = self.next_rope_pos;
                self.next_rope_pos =
                    mrope_next_pos(&input.pos_t[..end], &input.pos_h[..end], &input.pos_w[..end]);
                self.save_static_prefix_state(ext, tenant_id, &input.prompt_tokens[..end], ttl_secs);
                self.next_rope_pos = full_rope_pos;
            }

            if checkpoint_split == Some(end)
                && let Some(sp) = session
            {
                checkpoint_split = None;
                let full_rope_pos = self.next_rope_pos;
                self.next_rope_pos = mrope_next_pos(&input.pos_t[..end], &input.pos_h[..end], &input.pos_w[..end]);
                self.save_session_state(sp, &input.prompt_tokens[..end]);
                self.next_rope_pos = full_rope_pos;
            }

            // After a split boundary save, populate MTP KV row `end - 1` using `last_hc_streams`
            // and `prompt_tokens[end]` so the remaining chunks have a complete MTP KV prefix.
            if is_split_boundary && !is_last && need_speculative && mtp_active && run_mtp_prefill {
                self.dispatch_mtp_batch(&MtpBatchArgs {
                    hc_src_ptr: self.scratch.last_hc_streams.device_ptr(),
                    next_tokens: &input.prompt_tokens[end..end + 1],
                    pos_t: &input.pos_t[end..end + 1],
                    pos_h: &input.pos_h[end..end + 1],
                    pos_w: &input.pos_w[end..end + 1],
                    kv_start_pos: (end - 1) as i32,
                    lm_head_mode: LmHeadMode::Skip,
                })?;
            }

            start = end;
        }
        drop(engram_pause);
        if let Some(ev) = ev_pf_end {
            let _ = self.mem_ops.record_event(ev, stream);
        }

        let pf_cpu_us = t_prefill.elapsed().as_micros() as u64;
        prefill_breakdown.prefill_us = pf_cpu_us;
        self.cur_pos = prompt_len as i32;
        let mut sampler = TokenSampler::new(input.sampling.seed);
        let mut generated_tokens: Vec<i32> = Vec::with_capacity(input.max_tokens.min(4096));
        let mut full_history: Vec<i32> = input.prompt_tokens.clone();
        let mut live_state_clean = true;

        let t_tok0 = Instant::now();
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
            if let Some(ref gram) = single_grammar {
                super::mask_host_logits(gram, &self.grammar_vocab, &mut self.host_logits[..VOCAB_SIZE]);
            }
            sampler.sample(
                &self.host_logits[..VOCAB_SIZE],
                &input.sampling,
                &generated_tokens,
            )
        };
        let tok0 = if let Some(ref mut gram) = single_grammar {
            let is_eos = tok0 == ENDOFTEXT_ID || tok0 == IM_END_ID;
            let raw = self.grammar_vocab.raw_piece(tok0);
            if gram.advance_bytes(tok0, raw, is_eos) {
                tok0
            } else {
                // Optimistic GPU tok0 violated the JSON schema (<2% fallback): sample a
                // guaranteed-legal tok0 directly from row 0 of `self.scratch.x_in`.
                let legal = self.sample_masked_from_x_in_row(
                    0,
                    gram,
                    &mut sampler,
                    &input.sampling,
                    &generated_tokens,
                )?;
                let legal_eos = legal == ENDOFTEXT_ID || legal == IM_END_ID;
                let legal_raw = self.grammar_vocab.raw_piece(legal);
                if !gram.advance_bytes(legal, legal_raw, legal_eos) {
                    warn!(token = legal, "masked fallback tok0 still rejected by grammar");
                }
                legal
            }
        } else {
            tok0
        };
        let drain_us = t_tok0.elapsed().as_micros() as u64;
        let gpu_pf_us = match (ev_pf_start, ev_pf_end) {
            (Some(s), Some(e)) => self.mem_ops.event_elapsed_us(s, e),
            _ => None,
        };
        if let Some(ev) = ev_pf_start {
            self.mem_ops.destroy_event(ev);
        }
        if let Some(ev) = ev_pf_end {
            self.mem_ops.destroy_event(ev);
        }
        if let Some(gpu_us) = gpu_pf_us {
            let extra_gpu_us = gpu_us.saturating_sub(pf_cpu_us);
            prefill_breakdown.prefill_us = gpu_us.max(pf_cpu_us);
            prefill_breakdown.tok0_us = drain_us.saturating_sub(extra_gpu_us);
        } else {
            prefill_breakdown.tok0_us = drain_us;
        }
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        if input.max_tokens == 0 {
            if let Some(ref rt) = self.ssd_engram {
                let _ = rt.maybe_trim_page_cache(self.engram_cache_policy);
            }
            let decode_stats = DecodeStats {
                prefill_breakdown,
                ..DecodeStats::default()
            };
            self.last_request_stats = Some(decode_stats);
            return Ok(GenerateSummary {
                prompt_tokens: prompt_len,
                completion_tokens: 0,
                finish_reason: "length",
                ttft_ms,
                decode_ms: 0.0,
                decode_tps: 0.0,
                mtp_drafts: 0,
                mtp_accepted: 0,
                state_restore_ms,
                prefix_reused_tokens,
                session_cache_reused_tokens,
                decode_stats,
                ..GenerateSummary::default()
            });
        }

        if tok0 == ENDOFTEXT_ID || tok0 == IM_END_ID {
            if let Some(ref rt) = self.ssd_engram {
                let _ = rt.maybe_trim_page_cache(self.engram_cache_policy);
            }
            let decode_stats = DecodeStats {
                prefill_breakdown,
                ..DecodeStats::default()
            };
            self.last_request_stats = Some(decode_stats);
            return Ok(GenerateSummary {
                prompt_tokens: prompt_len,
                completion_tokens: 0,
                finish_reason: "stop",
                ttft_ms,
                decode_ms: 0.0,
                decode_tps: 0.0,
                mtp_drafts: 0,
                mtp_accepted: 0,
                state_restore_ms,
                prefix_reused_tokens,
                session_cache_reused_tokens,
                decode_stats,
                ..GenerateSummary::default()
            });
        }

        generated_tokens.push(tok0);
        let mut finish_reason = "length";
        let mut stopped_early = !on_token(tok0);
        if stopped_early {
            finish_reason = "stop";
        }

        let t_decode = Instant::now();
        let mut mtp_drafts = 0usize;
        let mut mtp_accepted = 0usize;
        let mut tokens_since_trim = 0usize;
        let mut decode_stats = DecodeStats {
            prefill_breakdown,
            ..DecodeStats::default()
        };
        // Every round emits >= 1 token, so this never reallocates mid-decode.
        let mut host_rounds: Vec<crate::telemetry::HostRoundRec> =
            Vec::with_capacity(input.max_tokens.min(8192));

        if !stopped_early
            && (generated_tokens.len() < input.max_tokens || force_dflash2_prefill)
            && let Some((d_start, d_b, d_len)) = deferred_dflash2_ingest
        {
            // Flush deferred last-chunk DFlash2 ingest NOW (after `tok0` has streamed, and
            // strictly before `save_session_state` or `handoff_prefill_to_spec` copies the ring).
            self.dflash2_ingest_forward(d_start, d_b, d_len)?;
        }

        if !stopped_early && generated_tokens.len() < input.max_tokens {
            if let Some((d_start, d_end)) = deferred_mtp_sync {
                self.dispatch_mtp_batch(&MtpBatchArgs {
                    hc_src_ptr: self.scratch.hc_streams.device_ptr(),
                    next_tokens: &input.prompt_tokens[d_start + 1..d_end],
                    pos_t: &input.pos_t[d_start + 1..d_end],
                    pos_h: &input.pos_h[d_start + 1..d_end],
                    pos_w: &input.pos_w[d_start + 1..d_end],
                    kv_start_pos: d_start as i32,
                    lm_head_mode: LmHeadMode::Skip,
                })?;
                self.mtp_kv_valid_len = d_end;
            }
            // L2 checkpoint of the prompt state, after `tok0` streamed and before decode
            // mutates SSM state, unless the prefill already sealed one at the turn boundary
            // OR already restored at/past `safe_depth` (prevents retries from overwriting the
            // turn-boundary checkpoint with a trailing generation cue).
            let generic_post_tok0_worth_saving = super::should_save_generic_post_tok0_checkpoint(
                is_generic_session,
                self.hardware_profile.unified_memory,
                input.prompt_tokens.len(),
                restored_start,
            );
            if generic_post_tok0_worth_saving
                && !super::should_skip_post_tok0_l2_save(safe_depth, restored_start, split_saved)
                && let Some(sp) = session.filter(|sp| sp.save)
            {
                self.save_session_state(sp, &input.prompt_tokens);
            }

            if !spec_active {
                // Pure exact C=1 decode loop.
                let mut cur_tok = tok0;
                self.ecu_supervisor
                    .set_workload_regime(crate::adaptive_ecu::WorkloadRegime::MemBoundDecode);
                while generated_tokens.len() < input.max_tokens
                    && (self.cur_pos as usize) < self.config.max_seq_len
                {
                    if self.try_yield_single_stream(&mut yield_gate, prompt_len, generated_tokens.len()) {
                        finish_reason = "preempted";
                        break;
                    }
                    full_history.push(cur_tok);
                    let tok_arr = [cur_tok];
                    let pos_arr = [self.next_rope_pos];
                    let prefix_len = full_history.len() - 1;
                    if use_gpu_fast_sampling && use_fused_topk {
                        self.upload_gpu_sample_ctrl(
                            0,
                            &input.sampling,
                            req_seed,
                            gpu_rng_step,
                        )?;
                        gpu_rng_step = gpu_rng_step.wrapping_add(1);
                    }
                    let t_step = Instant::now();
                    let engram_us = self.dispatch_decode_batch_graph(
                        &tok_arr,
                        &pos_arr,
                        self.cur_pos,
                        &full_history,
                        prefix_len,
                        decode_out_mode,
                    )?;
                    self.cur_pos += 1;
                    self.next_rope_pos += 1;

                    let raw_next_tok = if use_gpu_fast_sampling {
                        let out_ptr = self.scratch.argmax_out_ids.device_ptr();
                        self.sync_and_read_i32_ids(out_ptr, 1)?[0]
                    } else {
                        self.sync_and_read_logits(1)?;
                        if let Some(ref gram) = single_grammar {
                            super::mask_host_logits(gram, &self.grammar_vocab, &mut self.host_logits[..VOCAB_SIZE]);
                        }
                        sampler.sample(
                            &self.host_logits[..VOCAB_SIZE],
                            &input.sampling,
                            &generated_tokens,
                        )
                    };
                    let next_tok = if use_gpu_fast_sampling
                        && let Some(ref mut gram) = single_grammar
                    {
                        let is_eos = raw_next_tok == ENDOFTEXT_ID || raw_next_tok == IM_END_ID;
                        let raw = self.grammar_vocab.raw_piece(raw_next_tok);
                        if gram.allows_bytes(raw_next_tok, raw, is_eos) {
                            raw_next_tok
                        } else {
                            self.sample_masked_from_x_in_row(
                                0,
                                gram,
                                &mut sampler,
                                &input.sampling,
                                &generated_tokens,
                            )?
                        }
                    } else {
                        raw_next_tok
                    };
                    let step_us = t_step.elapsed().as_micros() as u64;
                    decode_stats.engram_us += engram_us;
                    decode_stats.verify_us += step_us.saturating_sub(engram_us);
                    decode_stats.record_verify_batch(1);
                    decode_stats.decode_rounds += 1;
                    if next_tok == ENDOFTEXT_ID || next_tok == IM_END_ID {
                        finish_reason = "stop";
                        break;
                    }
                    let next_tok = self.single_stream_think(&generated_tokens, next_tok);
                    if let Some(ref mut gram) = single_grammar {
                        let raw = self.grammar_vocab.raw_piece(next_tok);
                        if !gram.advance_bytes(next_tok, raw, false) {
                            warn!(token = next_tok, "grammar rejected single-stream decode token");
                        }
                    }
                    decode_stats.total_emitted += 1;
                    generated_tokens.push(next_tok);
                    if !on_token(next_tok) {
                        finish_reason = "stop";
                        break;
                    }
                    cur_tok = next_tok;

                    tokens_since_trim += 1;
                    if tokens_since_trim >= ENGRAM_TRIM_INTERVAL {
                        tokens_since_trim = 0;
                        if let Some(ref rt) = self.ssd_engram {
                            let _ = rt.maybe_trim_page_cache(self.engram_cache_policy);
                        }
                    }
                }
            } else {
                // Lossless V12 Shipped NVFP4 MTP Speculative Decode (`B = 1..=8`, Zero-Rollback
                // Checkpoint Verify, 32K Shortlist Draft, Zero-Draft MTP Skip, Recursive JSON
                // Lookahead, High-Confidence Suffix B=5..=8, and Confidence-Adaptive MTP Depth).
                let base_mtp_steps = self.config.mtp_steps.clamp(1, 4);
                let mut cur_mtp_steps = initial_adaptive_mtp_steps(base_mtp_steps);
                let zero_rollback = self.supports_zero_rollback_ckpts();
                let mut cur_tok = tok0;
                let mut suffix_matcher = SuffixDraftMatcher::with_capacity(
                    input.prompt_tokens.len() + input.max_tokens.min(4096) + 128,
                );
                if lookahead_planner.is_some()
                    && let Some(ref hint) = input.tool_hint
                {
                    for frag in
                        static_tool_json_boilerplate_with_ext(&hint.tool, &*self.extension)
                    {
                        let frag_toks = self.tokenizer.tokenize_segment(frag, false);
                        suffix_matcher.seed_boilerplate(&frag_toks);
                    }
                }
                if let Some(grammar) = tool_grammar {
                    let tok_seed = Arc::clone(&self.tokenizer);
                    grammar.seed_suffix_matcher(&mut suffix_matcher, |frag| {
                        tok_seed.tokenize_segment(frag, false)
                    });
                }
                suffix_matcher.push_slice(&input.prompt_tokens);
                self.dflash2_pacing = Dflash2Pacing::for_request(
                    self.tokenizer
                        .think_open_id()
                        .is_some_and(|id| input.prompt_tokens.last() == Some(&id)),
                );
                self.single_greedy_ctrl_uploaded = false;
                self.single_zero_sync_draft_k = None;
                // The committed text also drives the adaptive DFlash2 depth (`<think>` phase).
                let mut lookahead_dec = (lookahead_planner.is_some()
                    || tool_grammar.is_some()
                    || (self.adaptive_b && self.dflash2.is_some()))
                .then(|| StreamingUtf8Decoder::new(Arc::clone(&self.tokenizer)));
                let mut lookahead_text = String::new();
                if let Some(ref mut dec) = lookahead_dec {
                    lookahead_text.push_str(&dec.push_token(tok0));
                }

                let init_max_drafts = MAX_VERIFY_DRAFTS
                    .min(input.max_tokens - generated_tokens.len())
                    .min(
                        self.config
                            .max_seq_len
                            .saturating_sub(self.cur_pos as usize + 1),
                    );

                let sync_toks_init = [cur_tok];
                let mtp_verify_out_mode = if use_gpu_mtp_verify {
                    decode_out_mode
                } else {
                    DecodeOutputMode::LogitsOnly
                };
                let (mut draft_toks, mut draft_dists, mut round_had_mtp_drafts) = self
                    .plan_next_speculative_drafts_inner(
                        &SpecDraftPlanCtx {
                            hc_src_ptr: self.scratch.last_hc_streams.device_ptr(),
                            sync_tokens: &sync_toks_init,
                            kv_start_pos: self.cur_pos - 1,
                            rope_start_pos: self.next_rope_pos,
                            max_mtp_k: cur_mtp_steps,
                            max_total_drafts: init_max_drafts,
                            cur_tok,
                            suffix_matcher: &suffix_matcher,
                            generated_tokens: &generated_tokens,
                            sampling: &input.sampling,
                            lookahead_planner,
                            tool_grammar,
                            lookahead_text: &lookahead_text,
                            use_gpu_mtp_verify,
                            use_mtp_shortlist,
                            out_mode: mtp_verify_out_mode,
                            req_seed,
                            has_single_grammar: single_grammar.is_some(),
                        },
                        &mut sampler,
                        &mut gpu_rng_step,
                        &mut decode_stats,
                    )?;

                self.ecu_supervisor
                    .set_workload_regime(crate::adaptive_ecu::WorkloadRegime::MemBoundDecode);
                while generated_tokens.len() < input.max_tokens
                    && (self.cur_pos as usize) < self.config.max_seq_len
                {
                    // Round boundary: the last round's accept / rollback is committed and the
                    // next round's drafts are only planned, so the state can move to a slot.
                    if self.try_yield_single_stream(&mut yield_gate, prompt_len, generated_tokens.len()) {
                        finish_reason = "preempted";
                        break;
                    }
                    let remaining_budget = input.max_tokens - generated_tokens.len();
                    let remaining_seq = self
                        .config
                        .max_seq_len
                        .saturating_sub(self.cur_pos as usize);
                    // Prune speculative drafts against active single-stream JSON grammar (including
                    // drafts that transition out of `</think>` into JSON) so verify rows are never
                    // wasted on schema-illegal draft suffixes and every accepted draft is valid.
                    if let Some(ref gram) = single_grammar {
                        let valid_prefix = crate::json_grammar::prune_drafts_against_grammar(
                            gram,
                            &self.grammar_vocab,
                            &draft_toks,
                            &[ENDOFTEXT_ID, IM_END_ID],
                        );
                        if valid_prefix < draft_toks.len() {
                            draft_toks.truncate(valid_prefix);
                            draft_dists.truncate(valid_prefix);
                        }
                        if draft_toks.is_empty()
                            && let Some(forced) = gram.deterministic_forced_text()
                        {
                            let ftoks = self.tokenizer.tokenize_segment(&forced, false);
                            let take = crate::json_grammar::prune_drafts_against_grammar(
                                gram,
                                &self.grammar_vocab,
                                &ftoks,
                                &[ENDOFTEXT_ID, IM_END_ID],
                            )
                            .min(MAX_VERIFY_DRAFTS);
                            if take > 0 {
                                draft_toks.extend_from_slice(&ftoks[..take]);
                                draft_dists = draft_toks
                                    .iter()
                                    .map(|&t| TokenDistribution {
                                        entries: vec![(t, 1.0)],
                                    })
                                    .collect();
                            }
                        }
                    }
                    let power_temp_c = self.ecu_supervisor.snapshot().temp_c;
                    let power_max_drafts = self
                        .ecu_supervisor
                        .power_policy()
                        .max_single_stream_drafts(MAX_VERIFY_DRAFTS, power_temp_c);
                    let k = draft_toks
                        .len()
                        .min(power_max_drafts)
                        .min(remaining_budget)
                        .min(remaining_seq.saturating_sub(1));

                    if k == 0 {
                        full_history.push(cur_tok);
                        let old_pos = self.cur_pos;
                        let old_rope = self.next_rope_pos;
                        suffix_matcher.push(cur_tok);
                        let tok_arr = [cur_tok];
                        let pos_arr = [old_rope];
                        let prefix_len = full_history.len() - 1;
                        if use_gpu_fast_sampling && use_fused_topk {
                            self.upload_gpu_sample_ctrl(
                                0,
                                &input.sampling,
                                req_seed,
                                gpu_rng_step,
                            )?;
                            gpu_rng_step = gpu_rng_step.wrapping_add(1);
                        }
                        let t_ver_b1 = Instant::now();
                        let engram_us = self.dispatch_decode_batch_graph(
                            &tok_arr,
                            &pos_arr,
                            old_pos,
                            &full_history,
                            prefix_len,
                            decode_out_mode,
                        )?;
                        let saved_mtp_hc =
                            should_save_mtp_verify_hc(self.mtp.is_some());
                        if saved_mtp_hc {
                            self.mem_ops.memcpy_dtod_async(
                                self.scratch.mtp_saved_hc.device_ptr(),
                                self.scratch.hc_streams.device_ptr(),
                                HC_STREAM_BYTES,
                                stream,
                            )?;
                        }
                        self.cur_pos = old_pos + 1;
                        self.next_rope_pos = old_rope + 1;
                        let next_tok = if use_gpu_fast_sampling {
                            let out_ptr = self.scratch.argmax_out_ids.device_ptr();
                            self.sync_and_read_i32_ids(out_ptr, 1)?[0]
                        } else {
                            self.sync_and_read_logits(1)?;
                            sampler.sample(
                                &self.host_logits[..VOCAB_SIZE],
                                &input.sampling,
                                &generated_tokens,
                            )
                        };
                        let step_us = t_ver_b1.elapsed().as_micros() as u64;
                        decode_stats.engram_us += engram_us;
                        decode_stats.verify_us += step_us.saturating_sub(engram_us);
                        decode_stats.record_verify_batch(1);
                        decode_stats.decode_rounds += 1;
                        let next_tok = if let Some(ref mut gram) = single_grammar {
                            let is_eos = next_tok == ENDOFTEXT_ID || next_tok == IM_END_ID;
                            let raw = self.grammar_vocab.raw_piece(next_tok);
                            if gram.allows_bytes(next_tok, raw, is_eos) {
                                next_tok
                            } else {
                                self.sample_masked_from_x_in_row(
                                    0,
                                    gram,
                                    &mut sampler,
                                    &input.sampling,
                                    &generated_tokens,
                                )?
                            }
                        } else {
                            next_tok
                        };
                        self.dflash2_ingest_forward(
                            old_pos as usize,
                            1,
                            self.cur_pos as usize,
                        )?;
                        if next_tok == ENDOFTEXT_ID || next_tok == IM_END_ID {
                            finish_reason = "stop";
                            break;
                        }
                        let next_tok = self.single_stream_think(&generated_tokens, next_tok);
                        if let Some(ref mut gram) = single_grammar {
                            let raw = self.grammar_vocab.raw_piece(next_tok);
                            if !gram.advance_bytes(next_tok, raw, false) {
                                warn!(token = next_tok, "grammar rejected single-stream k==0 token");
                            }
                        }
                        decode_stats.total_emitted += 1;
                        generated_tokens.push(next_tok);
                        if let Some(ref mut dec) = lookahead_dec {
                            lookahead_text.push_str(&dec.push_token(next_tok));
                        }
                        if !on_token(next_tok) {
                            finish_reason = "stop";
                            break;
                        }
                        if !should_continue_after_single_stream_k0_step(
                            generated_tokens.len(),
                            input.max_tokens,
                            self.cur_pos as usize,
                            self.config.max_seq_len,
                        ) {
                            finish_reason = "length";
                            break;
                        }
                        cur_tok = next_tok;
                        let next_max_drafts = MAX_VERIFY_DRAFTS
                            .min(input.max_tokens - generated_tokens.len())
                            .min(
                                self.config
                                    .max_seq_len
                                    .saturating_sub(self.cur_pos as usize + 1),
                            );
                        if next_max_drafts > 0 {
                            let sync_toks_k0 = [next_tok];
                            let hc_ptr = if saved_mtp_hc {
                                self.scratch.mtp_saved_hc.device_ptr()
                            } else {
                                self.scratch.hc_streams.device_ptr()
                            };
                            let (mt, md, used_mtp) = self.plan_next_speculative_drafts_inner(
                                &SpecDraftPlanCtx {
                                    hc_src_ptr: hc_ptr,
                                    sync_tokens: &sync_toks_k0,
                                    kv_start_pos: old_pos,
                                    rope_start_pos: old_rope + 1,
                                    max_mtp_k: cur_mtp_steps,
                                    max_total_drafts: next_max_drafts,
                                    cur_tok,
                                    suffix_matcher: &suffix_matcher,
                                    generated_tokens: &generated_tokens,
                                    sampling: &input.sampling,
                                    lookahead_planner,
                                    tool_grammar,
                                    lookahead_text: &lookahead_text,
                                    use_gpu_mtp_verify,
                                    use_mtp_shortlist,
                                    out_mode: mtp_verify_out_mode,
                                    req_seed,
                                    has_single_grammar: single_grammar.is_some(),
                                },
                                &mut sampler,
                                &mut gpu_rng_step,
                                &mut decode_stats,
                            )?;
                            draft_toks = mt;
                            draft_dists = md;
                            round_had_mtp_drafts = used_mtp;
                        } else {
                            draft_toks.clear();
                            draft_dists.clear();
                            round_had_mtp_drafts = false;
                        }
                        continue;
                    }

                    // V9 ping-pong pre-verify prep:
                    // - On RTX 5090 (`zero_rollback == true`): ONLY save 288 KiB PLE conv_state
                    //   (~0.16 us); `ssm_live` stays completely untouched while verify writes `ssm_alt`!
                    // - On fallback GPUs: save pre-verify recurrent states into `ssm_alt` + `conv_ckpts[0]`.
                    let t_round_start = Instant::now();
                    if let Some(ref bank) = self.ckpt_bank {
                        if zero_rollback {
                            bank.save_ple_pre(&self.mem_ops, stream, self.ple_layer1.as_ref())?;
                        } else {
                            bank.save_fallback_pre(
                                &self.mem_ops,
                                stream,
                                (
                                    self.active_ssm_pool_ptr(),
                                    self.alt_ssm_pool_ptr(),
                                    self.ssm_bank_bytes,
                                ),
                                &self.conv_state_pool,
                                self.ple_layer1.as_ref(),
                            )?;
                        }
                    }

                    // V15 Batch 7D: Confidence-gated DFlash2 Top-2 Tree Speculation (`6+1`
                    // fork-at-pos-0 inside the existing `B = 8` verify CUDA Graph).
                    let tree_is_stoch = mtp_verify_out_mode == DecodeOutputMode::GpuStochasticTop32;
                    let tree_eligible = self.single_zero_sync_draft_k.is_none()
                        && super::should_use_dflash2_tree_verify_hw(
                        self.v15_dflash2_tree,
                        tree_is_stoch,
                        self.hardware_profile.unified_memory,
                    )
                        && self
                            .ecu_supervisor
                            .power_policy()
                            .allow_dflash2_tree(power_temp_c)
                        && self.kernels.has_v34_dflash2_tree()
                        && self.use_cuda_graphs
                        && self.kv_cache_dtype == KvCacheDType::FP8E4M3
                        && self.kernels.supports_fp8_devpos()
                        && use_gpu_mtp_verify
                        && use_fused_topk
                        && zero_rollback
                        && single_grammar.is_none()
                        && k == MAX_VERIFY_DRAFTS
                        && self.dflash2_pacing.round_pending.is_some_and(|rows| rows >= 6)
                        && (input.max_tokens - generated_tokens.len()) >= 2
                        && self.config.max_seq_len.saturating_sub(self.cur_pos as usize) >= 8;
                    if tree_eligible
                        && let Some(alt_d0) =
                            self.select_live_dflash2_tree_alt(draft_toks[0], tree_is_stoch)?
                    {
                        let plan = build_dflash2_tree_plan(
                            cur_tok,
                            &draft_toks,
                            alt_d0,
                            self.next_rope_pos,
                        );
                        let hist_tail_start = full_history.len().saturating_sub(2);
                        self.upload_gpu_sample_ctrl(
                            0,
                            &input.sampling,
                            req_seed,
                            gpu_rng_step,
                        )?;
                        gpu_rng_step = gpu_rng_step.wrapping_add(1);
                        let t_verify = Instant::now();
                        let engram_us = self.dispatch_tree_verify_b8_graph(
                            &plan,
                            self.cur_pos,
                            &full_history[hist_tail_start..],
                            tree_is_stoch,
                        )?;
                        if should_save_mtp_verify_hc(self.mtp.is_some()) {
                            self.mem_ops.memcpy_dtod_async(
                                self.scratch.mtp_saved_hc.device_ptr(),
                                self.scratch.hc_streams.device_ptr(),
                                8 * HC_STREAM_BYTES,
                                stream,
                            )?;
                        }
                        let mut outcome = if tree_is_stoch {
                            let (target_dists, draft_dists_6) =
                                self.sync_and_read_tree_stoch_dists()?;
                            verify_dflash2_tree_stochastic(
                                &plan,
                                &target_dists,
                                &draft_dists_6,
                                || sampler.next_f32(),
                            )
                        } else {
                            let ids = self.sync_and_read_i32_ids(
                                self.scratch.argmax_out_ids.device_ptr(),
                                8,
                            )?;
                            let target_argmax: [i32; 8] = std::array::from_fn(|i| ids[i]);
                            verify_dflash2_tree_greedy(&plan, &target_argmax)
                        };
                        let total_ver_us = t_verify.elapsed().as_micros() as u64;
                        decode_stats.engram_us += engram_us;
                        decode_stats.verify_us += total_ver_us.saturating_sub(engram_us);
                        decode_stats.record_verify_batch(8);

                        // If thinking-budget forces `</think>` on alt_d0, downgrade to Primary([forced]).
                        if let Dflash2TreeOutcome::AltBranch([alt_raw, _]) = outcome {
                            let checked_t0 = self.single_stream_think(&generated_tokens, alt_raw);
                            if checked_t0 != alt_raw {
                                outcome = Dflash2TreeOutcome::Primary(vec![checked_t0]);
                            }
                        }

                        let old_pos = self.cur_pos;
                        let old_rope = self.next_rope_pos;
                        let round_dflash2_rows = self.dflash2_pacing.round_pending.take();

                        match outcome {
                            Dflash2TreeOutcome::AltBranch([t0, t1_raw]) => {
                                mtp_drafts += 1;
                                mtp_accepted += 1;
                                host_rounds.push(host_round_rec(
                                    turn_start,
                                    t_round_start,
                                    Instant::now(),
                                    8,
                                    6,
                                    1,
                                    false,
                                ));
                                if let Some(dflash2_rows) = round_dflash2_rows {
                                    let target_in_shortlist = self.token_in_shortlist(t0);
                                    let is_discrete_wide = !self.hardware_profile.unified_memory
                                        && self.sm_grid.sm_count >= super::W4A4_WIDE_GPU_MIN_SMS;
                                    let pacing = &mut self.dflash2_pacing;
                                    let in_think = is_in_think_prose(
                                        &lookahead_text,
                                        pacing.think_open_at_start,
                                    );
                                    if is_discrete_wide {
                                        pacing.adaptive.observe_discrete(6, 1);
                                    } else {
                                        pacing.adaptive.observe(6, 1);
                                    }
                                    let (rows, rows_acc) =
                                        dflash2_pacing_sample(dflash2_rows.min(6), 6, 1);
                                    pacing.shortlist.observe_with_target(
                                        rows,
                                        rows_acc,
                                        in_think,
                                        target_in_shortlist,
                                    );
                                }

                                let t_restore = Instant::now();
                                self.commit_dflash2_tree_alt_kv_and_taps(old_pos)?;
                                if should_save_mtp_verify_hc(self.mtp.is_some()) {
                                    self.mem_ops.memcpy_dtod_async(
                                        self.scratch.mtp_saved_hc.device_ptr()
                                            + HC_STREAM_BYTES as u64,
                                        self.scratch.mtp_saved_hc.device_ptr()
                                            + (7 * HC_STREAM_BYTES) as u64,
                                        HC_STREAM_BYTES,
                                        stream,
                                    )?;
                                }
                                if let (Some(bank), Some(replay_fn)) = (
                                    self.ckpt_bank.as_ref(),
                                    self.kernels.gdn_replay_all30_sm120.as_ref(),
                                ) {
                                    bank.commit_tree_alt7_slot(
                                        &self.mem_ops,
                                        stream,
                                        (
                                            self.active_ssm_pool_ptr(),
                                            self.alt_ssm_pool_ptr(),
                                            &self.conv_state_pool,
                                        ),
                                        replay_fn,
                                        self.ple_layer1.as_ref(),
                                        self.use_pdl,
                                    )?;
                                }
                                self.active_ssm_bank ^= 1;
                                decode_stats.restore_us += t_restore.elapsed().as_micros() as u64;
                                full_history.extend_from_slice(&[cur_tok, t0]);
                                suffix_matcher.push_slice(&[cur_tok, t0]);
                                self.cur_pos = old_pos + 2;
                                self.next_rope_pos = old_rope + 2;
                                self.dflash2_ingest_forward(
                                    old_pos as usize,
                                    2,
                                    self.cur_pos as usize,
                                )?;

                                let mut emitted = 0usize;
                                let mut done_here = false;
                                generated_tokens.push(t0);
                                emitted += 1;
                                if let Some(ref mut dec) = lookahead_dec {
                                    lookahead_text.push_str(&dec.push_token(t0));
                                }
                                if !on_token(t0) {
                                    finish_reason = "stop";
                                    done_here = true;
                                } else if generated_tokens.len() >= input.max_tokens {
                                    finish_reason = "length";
                                    done_here = true;
                                }

                                let mut next_cur_tok = t0;
                                if !done_here {
                                    if t1_raw == ENDOFTEXT_ID || t1_raw == IM_END_ID {
                                        finish_reason = "stop";
                                        done_here = true;
                                    } else {
                                        let t1 =
                                            self.single_stream_think(&generated_tokens, t1_raw);
                                        generated_tokens.push(t1);
                                        emitted += 1;
                                        if let Some(ref mut dec) = lookahead_dec {
                                            lookahead_text.push_str(&dec.push_token(t1));
                                        }
                                        if !on_token(t1) {
                                            finish_reason = "stop";
                                            done_here = true;
                                        } else if generated_tokens.len() >= input.max_tokens {
                                            finish_reason = "length";
                                            done_here = true;
                                        } else {
                                            next_cur_tok = t1;
                                        }
                                    }
                                }

                                decode_stats.decode_rounds += 1;
                                decode_stats.total_emitted += emitted;
                                if done_here {
                                    break;
                                }
                                cur_tok = next_cur_tok;
                                cur_mtp_steps = next_adaptive_mtp_steps(
                                    base_mtp_steps,
                                    cur_mtp_steps,
                                    emitted,
                                    8,
                                    round_had_mtp_drafts,
                                );
                                let next_max_drafts = MAX_VERIFY_DRAFTS
                                    .min(input.max_tokens - generated_tokens.len())
                                    .min(
                                        self.config
                                            .max_seq_len
                                            .saturating_sub(self.cur_pos as usize + 1),
                                    );
                                if next_max_drafts > 0 {
                                    let sync_toks = [t0, cur_tok];
                                    let (mt, md, used_mtp) =
                                        self.plan_next_speculative_drafts_inner(
                                            &SpecDraftPlanCtx {
                                                hc_src_ptr: self.scratch.mtp_saved_hc.device_ptr(),
                                                sync_tokens: &sync_toks,
                                                kv_start_pos: old_pos,
                                                rope_start_pos: old_rope + 1,
                                                max_mtp_k: cur_mtp_steps,
                                                max_total_drafts: next_max_drafts,
                                                cur_tok,
                                                suffix_matcher: &suffix_matcher,
                                                generated_tokens: &generated_tokens,
                                                sampling: &input.sampling,
                                                lookahead_planner,
                                                tool_grammar,
                                                lookahead_text: &lookahead_text,
                                                use_gpu_mtp_verify,
                                                use_mtp_shortlist,
                                                out_mode: mtp_verify_out_mode,
                                                req_seed,
                                                has_single_grammar: single_grammar.is_some(),
                                            },
                                            &mut sampler,
                                            &mut gpu_rng_step,
                                            &mut decode_stats,
                                        )?;
                                    draft_toks = mt;
                                    draft_dists = md;
                                    round_had_mtp_drafts = used_mtp;
                                } else {
                                    draft_toks.clear();
                                    draft_dists.clear();
                                    round_had_mtp_drafts = false;
                                }
                                continue;
                            }
                            Dflash2TreeOutcome::Primary(toks) => {
                                let drafts_matched = toks.len().saturating_sub(1);
                                let mut accepted_p = 0usize;
                                let mut emitted_p = 0usize;
                                let mut stopped_p = false;
                                let mut stopped_eos_p = false;
                                for &d_tok in &toks[..drafts_matched] {
                                    mtp_drafts += 1;
                                    mtp_accepted += 1;
                                    accepted_p += 1;
                                    if d_tok == ENDOFTEXT_ID || d_tok == IM_END_ID {
                                        finish_reason = "stop";
                                        stopped_p = true;
                                        stopped_eos_p = true;
                                        break;
                                    }
                                    emitted_p += 1;
                                    generated_tokens.push(d_tok);
                                    if let Some(ref mut dec) = lookahead_dec {
                                        lookahead_text.push_str(&dec.push_token(d_tok));
                                    }
                                    if !on_token(d_tok) {
                                        finish_reason = "stop";
                                        stopped_p = true;
                                        break;
                                    }
                                    if generated_tokens.len() >= input.max_tokens {
                                        finish_reason = "length";
                                        stopped_p = true;
                                        break;
                                    }
                                }
                                if !stopped_p && drafts_matched < 6 {
                                    mtp_drafts += 1;
                                }
                                host_rounds.push(host_round_rec(
                                    turn_start,
                                    t_round_start,
                                    Instant::now(),
                                    8,
                                    6,
                                    accepted_p,
                                    false,
                                ));
                                if let Some(dflash2_rows) = round_dflash2_rows {
                                    let target_in_shortlist = (drafts_matched >= 6)
                                        || toks
                                            .last()
                                            .copied()
                                            .is_none_or(|tok| self.token_in_shortlist(tok));
                                    let is_discrete_wide = !self.hardware_profile.unified_memory
                                        && self.sm_grid.sm_count >= super::W4A4_WIDE_GPU_MIN_SMS;
                                    let pacing = &mut self.dflash2_pacing;
                                    let in_think = is_in_think_prose(
                                        &lookahead_text,
                                        pacing.think_open_at_start,
                                    );
                                    if is_discrete_wide {
                                        pacing.adaptive.observe_discrete(6, accepted_p);
                                    } else {
                                        pacing.adaptive.observe(6, accepted_p);
                                    }
                                    let (rows, rows_acc) = dflash2_pacing_sample(
                                        dflash2_rows.min(6),
                                        6,
                                        accepted_p,
                                    );
                                    pacing.shortlist.observe_with_target(
                                        rows,
                                        rows_acc,
                                        in_think,
                                        target_in_shortlist,
                                    );
                                }

                                let adv = if stopped_p {
                                    super::spec_early_stop_commit_adv(
                                        accepted_p,
                                        stopped_eos_p,
                                        7,
                                    )
                                    .unwrap_or(0)
                                } else {
                                    accepted_p + 1
                                };
                                let t_restore = Instant::now();
                                if adv == 7 {
                                    self.active_ssm_bank ^= 1;
                                } else if adv > 0 {
                                    if let (Some(bank), Some(replay_fn)) = (
                                        self.ckpt_bank.as_ref(),
                                        self.kernels.gdn_replay_all30_sm120.as_ref(),
                                    ) {
                                        bank.replay_and_restore_slot(
                                            &self.mem_ops,
                                            stream,
                                            (adv - 1, 7),
                                            (
                                                self.active_ssm_pool_ptr(),
                                                self.alt_ssm_pool_ptr(),
                                                &self.conv_state_pool,
                                            ),
                                            replay_fn,
                                            (
                                                self.ple_layer1.as_ref(),
                                                self.kernels
                                                    .splice_ple_conv_state_after_reject_gpu
                                                    .as_ref(),
                                                self.use_pdl,
                                            ),
                                        )?;
                                    }
                                    self.active_ssm_bank ^= 1;
                                }
                                decode_stats.restore_us += t_restore.elapsed().as_micros() as u64;
                                if adv > 0 {
                                    full_history.extend_from_slice(&plan.verify_tokens[..adv]);
                                    suffix_matcher.push_slice(&plan.verify_tokens[..adv]);
                                    self.cur_pos = old_pos + adv as i32;
                                    self.next_rope_pos = old_rope + adv as i32;
                                    self.dflash2_ingest_forward(
                                        old_pos as usize,
                                        adv,
                                        self.cur_pos as usize,
                                    )?;
                                } else {
                                    live_state_clean = false;
                                }

                                if stopped_p {
                                    decode_stats.decode_rounds += 1;
                                    decode_stats.total_emitted += emitted_p;
                                    break;
                                }
                                let tail_raw = *toks.last().expect("Primary non-empty");
                                if tail_raw == ENDOFTEXT_ID || tail_raw == IM_END_ID {
                                    decode_stats.decode_rounds += 1;
                                    decode_stats.total_emitted += emitted_p;
                                    finish_reason = "stop";
                                    break;
                                }
                                let tail_tok =
                                    self.single_stream_think(&generated_tokens, tail_raw);
                                emitted_p += 1;
                                decode_stats.decode_rounds += 1;
                                decode_stats.total_emitted += emitted_p;
                                generated_tokens.push(tail_tok);
                                if let Some(ref mut dec) = lookahead_dec {
                                    lookahead_text.push_str(&dec.push_token(tail_tok));
                                }
                                if !on_token(tail_tok) {
                                    finish_reason = "stop";
                                    break;
                                }
                                if generated_tokens.len() >= input.max_tokens {
                                    finish_reason = "length";
                                    break;
                                }
                                cur_tok = tail_tok;
                                cur_mtp_steps = next_adaptive_mtp_steps(
                                    base_mtp_steps,
                                    cur_mtp_steps,
                                    emitted_p,
                                    7,
                                    round_had_mtp_drafts,
                                );
                                let next_max_drafts = MAX_VERIFY_DRAFTS
                                    .min(input.max_tokens - generated_tokens.len())
                                    .min(
                                        self.config
                                            .max_seq_len
                                            .saturating_sub(self.cur_pos as usize + 1),
                                    );
                                if next_max_drafts > 0 {
                                    let mut sync_toks_arr = [0i32; MAX_DECODE_BATCH];
                                    sync_toks_arr[..accepted_p]
                                        .copy_from_slice(&draft_toks[..accepted_p]);
                                    sync_toks_arr[accepted_p] = tail_tok;
                                    let (mt, md, used_mtp) =
                                        self.plan_next_speculative_drafts_inner(
                                            &SpecDraftPlanCtx {
                                                hc_src_ptr: self.scratch.mtp_saved_hc.device_ptr(),
                                                sync_tokens: &sync_toks_arr[..adv],
                                                kv_start_pos: old_pos,
                                                rope_start_pos: old_rope + 1,
                                                max_mtp_k: cur_mtp_steps,
                                                max_total_drafts: next_max_drafts,
                                                cur_tok,
                                                suffix_matcher: &suffix_matcher,
                                                generated_tokens: &generated_tokens,
                                                sampling: &input.sampling,
                                                lookahead_planner,
                                                tool_grammar,
                                                lookahead_text: &lookahead_text,
                                                use_gpu_mtp_verify,
                                                use_mtp_shortlist,
                                                out_mode: mtp_verify_out_mode,
                                                req_seed,
                                                has_single_grammar: single_grammar.is_some(),
                                            },
                                            &mut sampler,
                                            &mut gpu_rng_step,
                                            &mut decode_stats,
                                        )?;
                                    draft_toks = mt;
                                    draft_dists = md;
                                    round_had_mtp_drafts = used_mtp;
                                } else {
                                    draft_toks.clear();
                                    draft_dists.clear();
                                    round_had_mtp_drafts = false;
                                }
                                continue;
                            }
                        }
                    }

                    let verify_b = k + 1;
                    let mut verify_tokens_arr = [0i32; MAX_DECODE_BATCH];
                    verify_tokens_arr[0] = cur_tok;
                    let zero_sync_k = self.single_zero_sync_draft_k.take();
                    let zero_sync_active = zero_sync_k == Some(k)
                        && zero_rollback
                        && use_gpu_mtp_verify
                        && use_fused_topk
                        && self.kernels.pack_dflash2_verify_ctrl_v36_sm120.is_some()
                        && self.has_captured_single_decode_graph(
                            self.active_ssm_bank & 1,
                            verify_b,
                            mtp_verify_out_mode,
                            self.cur_pos,
                        );
                    if !zero_sync_active && zero_sync_k.is_some() {
                        let ids = self.sync_and_read_i32_ids(
                            self.scratch.mtp_draft_ids_dev.device_ptr(),
                            k,
                        )?;
                        draft_toks[..k].copy_from_slice(&ids[..k]);
                    }
                    verify_tokens_arr[1..verify_b].copy_from_slice(&draft_toks[..k]);

                    let mut verify_pos_arr = [0i32; MAX_DECODE_BATCH];
                    for (i, slot) in verify_pos_arr.iter_mut().take(verify_b).enumerate() {
                        *slot = self.next_rope_pos + i as i32;
                    }
                    let verify_pos = &verify_pos_arr[..verify_b];

                    // Single unbroken CUDA Graph for `B = 2..=8` on FP8 `_devpos` (with
                    // V9 ping-pong `S_live -> S_alt` + 170-SM fused Top-K lm_head + GPU verify
                    // for BOTH `T = 0.0` AND `T = 0.2`!).
                    let t_verify = Instant::now();
                    let engram_us = if zero_sync_active {
                        let eos_id = qwen4_weights::ssd_engram_runtime::PLE_DEFAULT_EOS_TOKEN_ID;
                        let prev1 = full_history.last().copied().unwrap_or(eos_id);
                        let prev2 = if full_history.len() >= 2 {
                            full_history[full_history.len() - 2]
                        } else {
                            eos_id
                        };
                        let update_rng = if input.sampling.temperature > 0.0 { 1i32 } else { 0i32 };
                        let verify_rng_step = gpu_rng_step;
                        if update_rng != 0 {
                            gpu_rng_step = gpu_rng_step.wrapping_add(1);
                        }
                        let mut p_draft = self.scratch.mtp_draft_ids_dev.device_ptr();
                        let mut p_ctrl = self.scratch.d_decode_ctrl.device_ptr();
                        let mut p_ngrams = if self.ssd_engram.is_some() && self.ple_layer1.is_some() {
                            self.engram_ats_gpu
                                .as_ref()
                                .map_or(0u64, |d| d.d_ngrams.device_ptr())
                        } else {
                            0u64
                        };
                        let mut p_rng = self.scratch.d_rng_u32.device_ptr();
                        let mut prev2_a = prev2;
                        let mut prev1_a = prev1;
                        let mut cur_a = cur_tok;
                        let mut rope_a = self.next_rope_pos;
                        let mut seq_a = self.cur_pos;
                        let mut k_a = k as i32;
                        let mut eos_a = eos_id;
                        let mut rng_step_a = verify_rng_step;
                        let mut upd_rng_a = update_rng;
                        let pack_fn = self
                            .kernels
                            .pack_dflash2_verify_ctrl_v36_sm120
                            .as_ref()
                            .expect("checked above");
                        // SAFETY: Arguments match `pack_dflash2_verify_ctrl_v36_sm120` (13 args).
                        unsafe {
                            let mut args: [*mut c_void; 13] = [
                                (&mut p_draft as *mut u64).cast(),
                                (&mut p_ctrl as *mut u64).cast(),
                                (&mut p_ngrams as *mut u64).cast(),
                                (&mut p_rng as *mut u64).cast(),
                                (&mut prev2_a as *mut i32).cast(),
                                (&mut prev1_a as *mut i32).cast(),
                                (&mut cur_a as *mut i32).cast(),
                                (&mut rope_a as *mut i32).cast(),
                                (&mut seq_a as *mut i32).cast(),
                                (&mut k_a as *mut i32).cast(),
                                (&mut eos_a as *mut i32).cast(),
                                (&mut rng_step_a as *mut u32).cast(),
                                (&mut upd_rng_a as *mut i32).cast(),
                            ];
                            launch_pdl_if_supported(
                                pack_fn,
                                (1, 1, 1),
                                (32, 1, 1),
                                0,
                                stream,
                                self.use_pdl,
                                &mut args,
                            )?;
                        }
                        self.launch_captured_single_decode_graph_zero_sync(
                            verify_b,
                            self.cur_pos,
                            mtp_verify_out_mode,
                        )?;
                        0u64
                    } else {
                        let hist_tail_start = full_history.len().saturating_sub(2);
                        let engram_prefix_len = full_history.len() - hist_tail_start;
                        let mut engram_window_arr = [0i32; MAX_DECODE_BATCH + 2];
                        engram_window_arr[..engram_prefix_len]
                            .copy_from_slice(&full_history[hist_tail_start..]);
                        engram_window_arr[engram_prefix_len..engram_prefix_len + verify_b]
                            .copy_from_slice(&verify_tokens_arr[..verify_b]);
                        let engram_window = &engram_window_arr[..engram_prefix_len + verify_b];

                        if use_gpu_mtp_verify
                            && use_fused_topk
                            && !super::should_skip_greedy_sample_ctrl_upload(
                                input.sampling.temperature,
                                self.single_greedy_ctrl_uploaded,
                            )
                        {
                            self.upload_gpu_sample_ctrl(
                                0,
                                &input.sampling,
                                req_seed,
                                gpu_rng_step,
                            )?;
                            if input.sampling.temperature <= 0.0 {
                                self.single_greedy_ctrl_uploaded = true;
                            }
                            gpu_rng_step = gpu_rng_step.wrapping_add(1);
                        }
                        self.dispatch_decode_batch_graph(
                            &verify_tokens_arr[..verify_b],
                            verify_pos,
                            self.cur_pos,
                            engram_window,
                            engram_prefix_len,
                            mtp_verify_out_mode,
                        )?
                    };

                    // Preserve verified Layer-39 HC streams before any MTP launch.
                    if should_save_mtp_verify_hc(self.mtp.is_some()) {
                        self.mem_ops.memcpy_dtod_async(
                            self.scratch.mtp_saved_hc.device_ptr(),
                            self.scratch.hc_streams.device_ptr(),
                            verify_b * HC_STREAM_BYTES,
                            stream,
                        )?;
                    }

                    let mut accepted = 0usize;
                    let mut rejected_corr: Option<i32> = None;
                    let mut gpu_bonus: Option<i32> = None;
                    let mut emitted_this_round = 0usize;
                    let mut stopped_on_eos_draft = false;

                    if use_gpu_mtp_verify {
                        // Verify kernel already ran as the final node of the decode graph / eager step!
                        let (accepted_ids, num_accepted) = self.sync_and_read_mtp_verify(k)?;
                        let total_ver_us = t_verify.elapsed().as_micros() as u64;
                        decode_stats.engram_us += engram_us;
                        decode_stats.verify_us += total_ver_us.saturating_sub(engram_us);
                        decode_stats.record_verify_batch(verify_b);
                        let all_accepted = num_accepted == k + 1;
                        let drafts_matched = if all_accepted {
                            k
                        } else {
                            num_accepted.saturating_sub(1)
                        };
                        if zero_sync_active && drafts_matched > 0 {
                            verify_tokens_arr[1..=drafts_matched]
                                .copy_from_slice(&accepted_ids[..drafts_matched]);
                            draft_toks[..drafts_matched]
                                .copy_from_slice(&accepted_ids[..drafts_matched]);
                        }
                        for &d_tok in &accepted_ids[..drafts_matched] {
                            if let Some(ref mut gram) = single_grammar {
                                let is_eos = d_tok == ENDOFTEXT_ID || d_tok == IM_END_ID;
                                let raw = self.grammar_vocab.raw_piece(d_tok);
                                if !gram.advance_bytes(d_tok, raw, is_eos) {
                                    mtp_drafts += 1;
                                    rejected_corr = Some(d_tok);
                                    break;
                                }
                            }
                            mtp_drafts += 1;
                            mtp_accepted += 1;
                            accepted += 1;
                            if d_tok == ENDOFTEXT_ID || d_tok == IM_END_ID {
                                finish_reason = "stop";
                                stopped_early = true;
                                stopped_on_eos_draft = true;
                                break;
                            }
                            emitted_this_round += 1;
                            generated_tokens.push(d_tok);
                            if let Some(ref mut dec) = lookahead_dec {
                                lookahead_text.push_str(&dec.push_token(d_tok));
                            }
                            if !on_token(d_tok) {
                                finish_reason = "stop";
                                stopped_early = true;
                                break;
                            }
                            if generated_tokens.len() >= input.max_tokens {
                                finish_reason = "length";
                                stopped_early = true;
                                break;
                            }
                        }
                        if !stopped_early && rejected_corr.is_none() {
                            if all_accepted {
                                gpu_bonus = Some(accepted_ids[k]);
                            } else {
                                mtp_drafts += 1;
                                rejected_corr = Some(accepted_ids[drafts_matched]);
                            }
                        }
                    } else {
                        self.sync_and_read_logits(verify_b)?;
                        let total_ver_us = t_verify.elapsed().as_micros() as u64;
                        decode_stats.engram_us += engram_us;
                        decode_stats.verify_us += total_ver_us.saturating_sub(engram_us);
                        decode_stats.record_verify_batch(verify_b);
                        for j in 0..k {
                            mtp_drafts += 1;
                            let row = &self.host_logits[j * VOCAB_SIZE..(j + 1) * VOCAB_SIZE];
                            let target_dist = sampler.build_distribution(
                                row,
                                &input.sampling,
                                &generated_tokens,
                            );
                            let d_tok = draft_toks[j];
                            let p_t = target_dist.prob(d_tok);
                            let p_d = draft_dists[j].prob(d_tok);
                            let accept = if p_d <= 0.0 {
                                false
                            } else if p_t >= p_d {
                                true
                            } else {
                                sampler.next_f32() * p_d < p_t
                            };

                            if accept {
                                if let Some(ref mut gram) = single_grammar {
                                    let is_eos = d_tok == ENDOFTEXT_ID || d_tok == IM_END_ID;
                                    let raw = self.grammar_vocab.raw_piece(d_tok);
                                    if !gram.advance_bytes(d_tok, raw, is_eos) {
                                        rejected_corr = Some(d_tok);
                                        break;
                                    }
                                }
                                mtp_accepted += 1;
                                accepted += 1;
                                if d_tok == ENDOFTEXT_ID || d_tok == IM_END_ID {
                                    finish_reason = "stop";
                                    stopped_early = true;
                                    stopped_on_eos_draft = true;
                                    break;
                                }
                                emitted_this_round += 1;
                                generated_tokens.push(d_tok);
                                if let Some(ref mut dec) = lookahead_dec {
                                    lookahead_text.push_str(&dec.push_token(d_tok));
                                }
                                if !on_token(d_tok) {
                                    finish_reason = "stop";
                                    stopped_early = true;
                                    break;
                                }
                                if generated_tokens.len() >= input.max_tokens {
                                    finish_reason = "length";
                                    stopped_early = true;
                                    break;
                                }
                            } else {
                                let corr = target_dist.sample_residual(
                                    |id| draft_dists[j].prob(id),
                                    sampler.next_f32(),
                                );
                                rejected_corr = Some(corr);
                                break;
                            }
                        }
                    }

                    let verify_tokens = &verify_tokens_arr[..verify_b];
                    let round_had_dflash2 = self.dflash2_pacing.round_pending.is_some();
                    host_rounds.push(host_round_rec(
                        turn_start,
                        t_round_start,
                        Instant::now(),
                        verify_b,
                        k,
                        accepted,
                        !round_had_mtp_drafts && !round_had_dflash2,
                    ));
                    if let Some(dflash2_rows) = self.dflash2_pacing.round_pending.take() {
                        let target_tok = rejected_corr.or(gpu_bonus);
                        let target_in_shortlist =
                            target_tok.is_none_or(|tok| self.token_in_shortlist(tok));
                        let is_discrete_wide = !self.hardware_profile.unified_memory
                            && self.sm_grid.sm_count >= super::W4A4_WIDE_GPU_MIN_SMS;
                        let pacing = &mut self.dflash2_pacing;
                        let in_think =
                            is_in_think_prose(&lookahead_text, pacing.think_open_at_start);
                        if is_discrete_wide {
                            pacing.adaptive.observe_discrete(k, accepted);
                        } else {
                            pacing.adaptive.observe(k, accepted);
                        }
                        let (rows, rows_accepted) = dflash2_pacing_sample(dflash2_rows, k, accepted);
                        pacing.shortlist.observe_with_target(
                            rows,
                            rows_accepted,
                            in_think,
                            target_in_shortlist,
                        );
                    }
                    let old_pos = self.cur_pos;
                    let old_rope = self.next_rope_pos;

                    if stopped_early {
                        decode_stats.decode_rounds += 1;
                        decode_stats.total_emitted += emitted_this_round;
                        let mut committed_clean = false;
                        if zero_rollback
                            && live_prefix_write_ttl.is_some()
                            && let Some(adv) = super::spec_early_stop_commit_adv(
                                accepted,
                                stopped_on_eos_draft,
                                verify_b,
                            )
                        {
                            let trans = decide_ssm_bank_transition(self.active_ssm_bank, adv, verify_b);
                            let replay_ok = if adv == verify_b {
                                true
                            } else if let (Some(bank), Some(replay_fn)) = (
                                self.ckpt_bank.as_ref(),
                                self.kernels.gdn_replay_all30_sm120.as_ref(),
                            ) {
                                bank.replay_and_restore_slot(
                                    &self.mem_ops,
                                    stream,
                                    (adv - 1, verify_b),
                                    (
                                        self.active_ssm_pool_ptr(),
                                        self.alt_ssm_pool_ptr(),
                                        &self.conv_state_pool,
                                    ),
                                    replay_fn,
                                    (
                                        self.ple_layer1.as_ref(),
                                        self.kernels
                                            .splice_ple_conv_state_after_reject_gpu
                                            .as_ref(),
                                        self.use_pdl,
                                    ),
                                )
                                .is_ok()
                            } else {
                                false
                            };
                            if replay_ok {
                                self.active_ssm_bank = trans.next_bank;
                                full_history.extend_from_slice(&verify_tokens[..adv]);
                                self.cur_pos = old_pos + adv as i32;
                                self.next_rope_pos = old_rope + adv as i32;
                                if self
                                    .dflash2_ingest_forward(
                                        old_pos as usize,
                                        adv,
                                        self.cur_pos as usize,
                                    )
                                    .is_ok()
                                {
                                    committed_clean = true;
                                }
                            }
                        }
                        if !committed_clean {
                            live_state_clean = false;
                        }
                        break;
                    }

                    if let Some(raw_corr) = rejected_corr {
                        let corr = if let Some(ref mut gram) = single_grammar {
                            let is_eos = raw_corr == ENDOFTEXT_ID || raw_corr == IM_END_ID;
                            let raw = self.grammar_vocab.raw_piece(raw_corr);
                            if gram.allows_bytes(raw_corr, raw, is_eos) {
                                raw_corr
                            } else {
                                self.sample_masked_from_x_in_row(
                                    accepted,
                                    gram,
                                    &mut sampler,
                                    &input.sampling,
                                    &generated_tokens,
                                )?
                            }
                        } else {
                            raw_corr
                        };
                        if corr == ENDOFTEXT_ID || corr == IM_END_ID {
                            decode_stats.decode_rounds += 1;
                            decode_stats.total_emitted += emitted_this_round;
                            finish_reason = "stop";
                        let mut committed_clean = false;
                        if zero_rollback
                            && live_prefix_write_ttl.is_some()
                            && let Some(adv) = super::spec_early_stop_commit_adv(
                                accepted,
                                false,
                                verify_b,
                            )
                        {
                            let trans = decide_ssm_bank_transition(self.active_ssm_bank, adv, verify_b);
                            let replay_ok = if adv == verify_b {
                                true
                            } else if let (Some(bank), Some(replay_fn)) = (
                                self.ckpt_bank.as_ref(),
                                self.kernels.gdn_replay_all30_sm120.as_ref(),
                            ) {
                                bank.replay_and_restore_slot(
                                    &self.mem_ops,
                                    stream,
                                    (adv - 1, verify_b),
                                    (
                                        self.active_ssm_pool_ptr(),
                                        self.alt_ssm_pool_ptr(),
                                        &self.conv_state_pool,
                                    ),
                                    replay_fn,
                                    (
                                        self.ple_layer1.as_ref(),
                                        self.kernels
                                            .splice_ple_conv_state_after_reject_gpu
                                            .as_ref(),
                                        self.use_pdl,
                                    ),
                                )
                                .is_ok()
                            } else {
                                false
                            };
                            if replay_ok {
                                self.active_ssm_bank = trans.next_bank;
                                full_history.extend_from_slice(&verify_tokens[..adv]);
                                self.cur_pos = old_pos + adv as i32;
                                self.next_rope_pos = old_rope + adv as i32;
                                if self
                                    .dflash2_ingest_forward(
                                        old_pos as usize,
                                        adv,
                                        self.cur_pos as usize,
                                    )
                                    .is_ok()
                                {
                                    committed_clean = true;
                                }
                            }
                        }
                        if !committed_clean {
                            live_state_clean = false;
                        }
                            break;
                        }
                        let corr = self.single_stream_think(&generated_tokens, corr);
                        if let Some(ref mut gram) = single_grammar {
                            let raw = self.grammar_vocab.raw_piece(corr);
                            let _ = gram.advance_bytes(corr, raw, false);
                        }
                        emitted_this_round += 1;
                        generated_tokens.push(corr);
                        if let Some(ref mut dec) = lookahead_dec {
                            lookahead_text.push_str(&dec.push_token(corr));
                        }
                        if !on_token(corr) {
                            decode_stats.decode_rounds += 1;
                            decode_stats.total_emitted += emitted_this_round;
                            finish_reason = "stop";
                        let mut committed_clean = false;
                        if zero_rollback
                            && live_prefix_write_ttl.is_some()
                            && let Some(adv) = super::spec_early_stop_commit_adv(
                                accepted,
                                false,
                                verify_b,
                            )
                        {
                            let trans = decide_ssm_bank_transition(self.active_ssm_bank, adv, verify_b);
                            let replay_ok = if adv == verify_b {
                                true
                            } else if let (Some(bank), Some(replay_fn)) = (
                                self.ckpt_bank.as_ref(),
                                self.kernels.gdn_replay_all30_sm120.as_ref(),
                            ) {
                                bank.replay_and_restore_slot(
                                    &self.mem_ops,
                                    stream,
                                    (adv - 1, verify_b),
                                    (
                                        self.active_ssm_pool_ptr(),
                                        self.alt_ssm_pool_ptr(),
                                        &self.conv_state_pool,
                                    ),
                                    replay_fn,
                                    (
                                        self.ple_layer1.as_ref(),
                                        self.kernels
                                            .splice_ple_conv_state_after_reject_gpu
                                            .as_ref(),
                                        self.use_pdl,
                                    ),
                                )
                                .is_ok()
                            } else {
                                false
                            };
                            if replay_ok {
                                self.active_ssm_bank = trans.next_bank;
                                full_history.extend_from_slice(&verify_tokens[..adv]);
                                self.cur_pos = old_pos + adv as i32;
                                self.next_rope_pos = old_rope + adv as i32;
                                if self
                                    .dflash2_ingest_forward(
                                        old_pos as usize,
                                        adv,
                                        self.cur_pos as usize,
                                    )
                                    .is_ok()
                                {
                                    committed_clean = true;
                                }
                            }
                        }
                        if !committed_clean {
                            live_state_clean = false;
                        }
                            break;
                        }
                        if generated_tokens.len() >= input.max_tokens {
                            decode_stats.decode_rounds += 1;
                            decode_stats.total_emitted += emitted_this_round;
                            finish_reason = "length";
                        let mut committed_clean = false;
                        if zero_rollback
                            && live_prefix_write_ttl.is_some()
                            && let Some(adv) = super::spec_early_stop_commit_adv(
                                accepted,
                                false,
                                verify_b,
                            )
                        {
                            let trans = decide_ssm_bank_transition(self.active_ssm_bank, adv, verify_b);
                            let replay_ok = if adv == verify_b {
                                true
                            } else if let (Some(bank), Some(replay_fn)) = (
                                self.ckpt_bank.as_ref(),
                                self.kernels.gdn_replay_all30_sm120.as_ref(),
                            ) {
                                bank.replay_and_restore_slot(
                                    &self.mem_ops,
                                    stream,
                                    (adv - 1, verify_b),
                                    (
                                        self.active_ssm_pool_ptr(),
                                        self.alt_ssm_pool_ptr(),
                                        &self.conv_state_pool,
                                    ),
                                    replay_fn,
                                    (
                                        self.ple_layer1.as_ref(),
                                        self.kernels
                                            .splice_ple_conv_state_after_reject_gpu
                                            .as_ref(),
                                        self.use_pdl,
                                    ),
                                )
                                .is_ok()
                            } else {
                                false
                            };
                            if replay_ok {
                                self.active_ssm_bank = trans.next_bank;
                                full_history.extend_from_slice(&verify_tokens[..adv]);
                                self.cur_pos = old_pos + adv as i32;
                                self.next_rope_pos = old_rope + adv as i32;
                                if self
                                    .dflash2_ingest_forward(
                                        old_pos as usize,
                                        adv,
                                        self.cur_pos as usize,
                                    )
                                    .is_ok()
                                {
                                    committed_clean = true;
                                }
                            }
                        }
                        if !committed_clean {
                            live_state_clean = false;
                        }
                            break;
                        }

                        let adv = accepted + 1;
                        let t_restore = Instant::now();
                        if zero_rollback {
                            // V9 Ping-Pong + Single-Launch ReplaySSM (~14 us, ZERO 94..220 MB/step
                            // SSM checkpoint writes!): replays `t = 0..adv-1` from untouched
                            // `ssm_live -> ssm_alt`, restores conv slot `accepted`, splices PLE,
                            // and flips `active_ssm_bank ^= 1`!
                            let trans =
                                decide_ssm_bank_transition(self.active_ssm_bank, adv, verify_b);
                            if let (Some(bank), Some(replay_fn)) = (
                                self.ckpt_bank.as_ref(),
                                self.kernels.gdn_replay_all30_sm120.as_ref(),
                            ) {
                                bank.replay_and_restore_slot(
                                    &self.mem_ops,
                                    stream,
                                    (accepted, verify_b),
                                    (
                                        self.active_ssm_pool_ptr(),
                                        self.alt_ssm_pool_ptr(),
                                        &self.conv_state_pool,
                                    ),
                                    replay_fn,
                                    (
                                        self.ple_layer1.as_ref(),
                                        self.kernels
                                            .splice_ple_conv_state_after_reject_gpu
                                            .as_ref(),
                                        self.use_pdl,
                                    ),
                                )?;
                            }
                            self.active_ssm_bank = trans.next_bank;
                        } else {
                            if let Some(ref bank) = self.ckpt_bank {
                                bank.restore_fallback_pre(
                                    &self.mem_ops,
                                    stream,
                                    (
                                        self.active_ssm_pool_ptr(),
                                        self.alt_ssm_pool_ptr(),
                                        self.ssm_bank_bytes,
                                    ),
                                    &self.conv_state_pool,
                                    self.ple_layer1.as_ref(),
                                )?;
                            }
                            let fb_hist_start = full_history.len().saturating_sub(2);
                            let fb_engram_prefix_len = full_history.len() - fb_hist_start;
                            let mut fb_engram_window = [0i32; MAX_DECODE_BATCH + 2];
                            fb_engram_window[..fb_engram_prefix_len]
                                .copy_from_slice(&full_history[fb_hist_start..]);
                            fb_engram_window[fb_engram_prefix_len..fb_engram_prefix_len + adv]
                                .copy_from_slice(&verify_tokens[..adv]);
                            self.dispatch_40_layers(&ForwardStep {
                                tokens: &verify_tokens[..adv],
                                pos_t: &verify_pos[..adv],
                                pos_h: &verify_pos[..adv],
                                pos_w: &verify_pos[..adv],
                                mm_embeds_ptr: 0,
                                mm_slots: None,
                                engram_history: &fb_engram_window[..fb_engram_prefix_len + adv],
                                engram_prefix_len: fb_engram_prefix_len,
                                start_pos: old_pos,
                                lm_head_mode: LmHeadMode::Skip,
                                record_ckpts: false,
                            })?;
                        }
                        decode_stats.restore_us += t_restore.elapsed().as_micros() as u64;
                        decode_stats.decode_rounds += 1;
                        decode_stats.total_emitted += emitted_this_round;

                        full_history.extend_from_slice(&verify_tokens[..adv]);
                        suffix_matcher.push_slice(&verify_tokens[..adv]);
                        self.cur_pos = old_pos + adv as i32;
                        self.next_rope_pos = old_rope + adv as i32;
                        cur_tok = corr;
                        self.dflash2_ingest_forward(
                            old_pos as usize,
                            adv,
                            self.cur_pos as usize,
                        )?;

                        cur_mtp_steps = next_adaptive_mtp_steps(
                            base_mtp_steps,
                            cur_mtp_steps,
                            emitted_this_round,
                            verify_b,
                            round_had_mtp_drafts,
                        );
                        let next_max_drafts = MAX_VERIFY_DRAFTS
                            .min(input.max_tokens - generated_tokens.len())
                            .min(
                                self.config
                                    .max_seq_len
                                    .saturating_sub(self.cur_pos as usize + 1),
                            );
                        if next_max_drafts > 0 {
                            let mut sync_toks_arr = [0i32; MAX_DECODE_BATCH];
                            sync_toks_arr[..accepted].copy_from_slice(&draft_toks[..accepted]);
                            sync_toks_arr[accepted] = corr;
                            let (mt, md, used_mtp) = self.plan_next_speculative_drafts_inner(
                                &SpecDraftPlanCtx {
                                    hc_src_ptr: self.scratch.mtp_saved_hc.device_ptr(),
                                    sync_tokens: &sync_toks_arr[..adv],
                                    kv_start_pos: old_pos,
                                    rope_start_pos: old_rope + 1,
                                    max_mtp_k: cur_mtp_steps,
                                    max_total_drafts: next_max_drafts,
                                    cur_tok,
                                    suffix_matcher: &suffix_matcher,
                                    generated_tokens: &generated_tokens,
                                    sampling: &input.sampling,
                                    lookahead_planner,
                                    tool_grammar,
                                    lookahead_text: &lookahead_text,
                                    use_gpu_mtp_verify,
                                    use_mtp_shortlist,
                                    out_mode: mtp_verify_out_mode,
                                    req_seed,
                                    has_single_grammar: single_grammar.is_some(),
                                },
                                &mut sampler,
                                &mut gpu_rng_step,
                                &mut decode_stats,
                            )?;
                            draft_toks = mt;
                            draft_dists = md;
                            round_had_mtp_drafts = used_mtp;
                        } else {
                            if !zero_rollback {
                                self.backend.synchronize()?;
                            }
                            draft_toks.clear();
                            draft_dists.clear();
                            round_had_mtp_drafts = false;
                        }
                    } else {
                        // All `k` drafts accepted! V9 ping-pong full-accept = O(1) bank flip
                        // (`active_ssm_bank ^= 1`, 0 bytes copied, 0.00 us!!).
                        if zero_rollback {
                            let trans = decide_ssm_bank_transition(
                                self.active_ssm_bank,
                                verify_b,
                                verify_b,
                            );
                            self.active_ssm_bank = trans.next_bank;
                        }
                        let raw_bonus = if let Some(b_tok) = gpu_bonus {
                            b_tok
                        } else {
                            let bonus_row =
                                &self.host_logits[k * VOCAB_SIZE..(k + 1) * VOCAB_SIZE];
                            sampler.sample(bonus_row, &input.sampling, &generated_tokens)
                        };
                        let bonus = if let Some(ref mut gram) = single_grammar {
                            let is_eos = raw_bonus == ENDOFTEXT_ID || raw_bonus == IM_END_ID;
                            let raw = self.grammar_vocab.raw_piece(raw_bonus);
                            if gram.allows_bytes(raw_bonus, raw, is_eos) {
                                raw_bonus
                            } else {
                                self.sample_masked_from_x_in_row(
                                    k,
                                    gram,
                                    &mut sampler,
                                    &input.sampling,
                                    &generated_tokens,
                                )?
                            }
                        } else {
                            raw_bonus
                        };
                        full_history.extend_from_slice(verify_tokens);
                        suffix_matcher.push_slice(verify_tokens);
                        self.cur_pos = old_pos + verify_b as i32;
                        self.next_rope_pos = old_rope + verify_b as i32;
                        self.dflash2_ingest_forward(
                            old_pos as usize,
                            verify_b,
                            self.cur_pos as usize,
                        )?;

                        if bonus == ENDOFTEXT_ID || bonus == IM_END_ID {
                            decode_stats.decode_rounds += 1;
                            decode_stats.total_emitted += emitted_this_round;
                            finish_reason = "stop";
                            break;
                        }
                        let bonus = self.single_stream_think(&generated_tokens, bonus);
                        if let Some(ref mut gram) = single_grammar {
                            let raw = self.grammar_vocab.raw_piece(bonus);
                            let _ = gram.advance_bytes(bonus, raw, false);
                        }
                        emitted_this_round += 1;
                        decode_stats.decode_rounds += 1;
                        decode_stats.total_emitted += emitted_this_round;
                        generated_tokens.push(bonus);
                        if let Some(ref mut dec) = lookahead_dec {
                            lookahead_text.push_str(&dec.push_token(bonus));
                        }
                        if !on_token(bonus) {
                            finish_reason = "stop";
                            break;
                        }
                        if generated_tokens.len() >= input.max_tokens {
                            finish_reason = "length";
                            break;
                        }
                        cur_tok = bonus;

                        cur_mtp_steps = next_adaptive_mtp_steps(
                            base_mtp_steps,
                            cur_mtp_steps,
                            emitted_this_round,
                            verify_b,
                            round_had_mtp_drafts,
                        );
                        let next_max_drafts = MAX_VERIFY_DRAFTS
                            .min(input.max_tokens - generated_tokens.len())
                            .min(
                                self.config
                                    .max_seq_len
                                    .saturating_sub(self.cur_pos as usize + 1),
                            );
                        if next_max_drafts > 0 {
                            let mut sync_toks_arr = [0i32; MAX_DECODE_BATCH];
                            sync_toks_arr[..k].copy_from_slice(&draft_toks[..k]);
                            sync_toks_arr[k] = bonus;
                            let (mt, md, used_mtp) = self.plan_next_speculative_drafts_inner(
                                &SpecDraftPlanCtx {
                                    hc_src_ptr: self.scratch.mtp_saved_hc.device_ptr(),
                                    sync_tokens: &sync_toks_arr[..verify_b],
                                    kv_start_pos: old_pos,
                                    rope_start_pos: old_rope + 1,
                                    max_mtp_k: cur_mtp_steps,
                                    max_total_drafts: next_max_drafts,
                                    cur_tok,
                                    suffix_matcher: &suffix_matcher,
                                    generated_tokens: &generated_tokens,
                                    sampling: &input.sampling,
                                    lookahead_planner,
                                    tool_grammar,
                                    lookahead_text: &lookahead_text,
                                    use_gpu_mtp_verify,
                                    use_mtp_shortlist,
                                    out_mode: mtp_verify_out_mode,
                                    req_seed,
                                    has_single_grammar: single_grammar.is_some(),
                                },
                                &mut sampler,
                                &mut gpu_rng_step,
                                &mut decode_stats,
                            )?;
                            draft_toks = mt;
                            draft_dists = md;
                            round_had_mtp_drafts = used_mtp;
                        } else {
                            draft_toks.clear();
                            draft_dists.clear();
                            round_had_mtp_drafts = false;
                        }
                    }
                    let _ = t_round_start;

                    tokens_since_trim += accepted + 1;
                    if tokens_since_trim >= ENGRAM_TRIM_INTERVAL {
                        tokens_since_trim = 0;
                        if let Some(ref rt) = self.ssd_engram {
                            let _ = rt.maybe_trim_page_cache(self.engram_cache_policy);
                        }
                    }
                }
            }
        }

        if let Some(ref rt) = self.ssd_engram {
            let _ = rt.maybe_trim_page_cache(self.engram_cache_policy);
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let completion_tokens = generated_tokens.len();
        let decode_toks = completion_tokens.saturating_sub(1);
        let decode_tps = if decode_ms > 0.0 && decode_toks > 0 {
            (decode_toks as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };

        if live_state_clean
            && finish_reason != "preempted"
            && let Some(ttl) = live_prefix_write_ttl
            && !full_history.is_empty()
            && full_history.len() == self.cur_pos as usize
            && self.next_rope_pos as usize == full_history.len()
        {
            self.live_single_prefix = Some(super::LiveSinglePrefix {
                tokens: full_history,
                next_rope_pos: self.next_rope_pos,
                tenant_scope: live_tenant,
                weights_fingerprint: self.weights_fingerprint,
                expires_at: Instant::now().checked_add(ttl),
            });
        }

        self.last_request_stats = Some(decode_stats);
        Ok(GenerateSummary {
            prompt_tokens: prompt_len,
            completion_tokens,
            finish_reason,
            ttft_ms,
            decode_ms,
            decode_tps,
            mtp_drafts,
            mtp_accepted,
            state_restore_ms,
            prefix_reused_tokens,
            session_cache_reused_tokens,
            decode_stats,
            host_rounds,
            ..GenerateSummary::default()
        })
    }

    /// Runs an on-demand, zero-normal-inference-overhead GPU micro-profiler for `GET /debug/profile`.
    ///
    /// Measures:
    /// 1. Boot & runtime capability stats + last request decode/prefill breakdown.
    /// 2. Captured CUDA Graph full 40L + `lm_head` wall time for `B = 1..=4` (`GpuGreedyTop1`
    ///    and `GpuStochasticTop32`, at `kv_pos = 1024`, 20 warmup + 50 timed iterations).
    /// 3. Captured Single-Graph MTP (`draft_steps = 1`, `sync_b = 1` and `sync_b = 2`,
    ///    `ShortlistGreedy` and `ShortlistStochastic`, 20 warmup + 50 timed iterations).
    /// 4. Per-component eager kernel group microsecond breakdown at `B = 2` and `B = 4`
    ///    (10 warmup + 50 timed iterations per component, amortized sync overhead).
    ///
    /// Always resets request state cleanly (`self.reset_request_state()?`) before returning
    /// so subsequent `/v1/chat/completions` requests are 100% unaffected.
    pub fn profile_decode_breakdown(&mut self) -> Result<serde_json::Value> {
        self.profile_decode_breakdown_impl(false)
    }

    /// Counter-only counterpart of [`Self::profile_decode_breakdown`] for
    /// `GET /debug/profile?counters=1`.
    ///
    /// Returns the same counters, capability fields and `last_request` stats without running
    /// any GPU microbenchmark, CUDA synchronize, or request-state reset, so a live poller can
    /// read it between decode ticks. Microbenchmark-only fields are `null`.
    pub fn profile_counters(&mut self) -> Result<serde_json::Value> {
        self.profile_decode_breakdown_impl(true)
    }

    pub(in crate::gpu_engine) fn profile_decode_breakdown_impl(
        &mut self,
        counters_only: bool,
    ) -> Result<serde_json::Value> {
        if !counters_only {
            self.backend.make_current()?;
            self.reset_request_state()?;
            self.backend.synchronize()?;
        }

        let kv_pos = 1024i32
            .min((self.config.max_seq_len as i32).saturating_sub(MAX_DECODE_BATCH as i32 + 4))
            .max(16);

        let res: Result<serde_json::Value> = (|| {
            let cuda_graphs_us = if counters_only {
                serde_json::Value::Null
            } else {
                self.profile_cuda_graphs(kv_pos)?
            };
            let mtp_single_graph_us = if counters_only {
                serde_json::Value::Null
            } else {
                self.profile_mtp_single_graphs(kv_pos)?
            };
            let (comp_b2, comp_b4, comp_b8) = if counters_only {
                (
                    serde_json::Value::Null,
                    serde_json::Value::Null,
                    serde_json::Value::Null,
                )
            } else {
                let [b2, b4, b8] = PROFILE_COMPONENT_BATCHES
                    .map(|b| self.profile_components_for_batch(b as i32, kv_pos));
                (b2?, b4?, b8?)
            };
            let dflash2_graph_us = if counters_only {
                None
            } else {
                self.profile_dflash2_graph(kv_pos, false)?
            };
            let dflash2_graph_shortlist_us =
                if counters_only || !self.dflash2_use_shortlist(true) {
                    None
                } else {
                    self.profile_dflash2_graph(kv_pos, true)?
                };
            // Per-stage DFlash2 time against the graph variant live drafts replay.
            let shortlist = self.dflash2_use_shortlist(true);
            let dflash2_components = if counters_only {
                None
            } else {
                self.profile_dflash2_components(
                    kv_pos,
                    shortlist,
                    if shortlist { dflash2_graph_shortlist_us } else { dflash2_graph_us },
                )?
            };
            let dflash2_fields = dflash2_profile_fields(
                self.dflash2.is_some(),
                dflash2_graph_us,
                self.boot_stats.v15_kernels_loaded,
            );
            let v16_fields = v16_profile_fields(
                self.boot_stats.v16_kernels_loaded,
                self.boot_stats.dflash2_fp8,
                dflash2_graph_shortlist_us,
                self.cublaslt_min_b,
                self.cublaslt_projs,
            );
            let v17_fields = v17_profile_fields(
                self.kernels.v17_loaded(),
                self.v17_tc,
                self.adaptive_b,
                self.engram_on_network_fs,
            );
            let v18_fields = v18_profile_fields(
                self.kernels.v18_loaded(),
                self.v18_tc,
                self.v17_tc_min_b,
                self.hot_engram_cache.as_ref().map_or(0, HotEngramFp8Cache::bytes),
            );
            let v19_fields = v19_profile_fields(
                self.kernels.v19_loaded(),
                self.v19,
                self.dflash2.as_ref().is_some_and(|d| d.nvfp4.is_some()),
                dflash2_graph_shortlist_us,
            );
            let v20_fields = v20_profile_fields(
                self.kernels.v20_loaded(),
                self.v20,
                self.v20_attn_tc,
                self.v19_gdn,
            );
            let v21_fields = v21_profile_fields(
                self.kernels.v21_loaded(),
                self.v21,
                self.v21_hc_fused,
                self.v21_dflash2,
            );
            let (dflash2_ingest_b8_us, dflash2_ingest_fc_us) = if counters_only {
                (None, None)
            } else {
                self.profile_dflash2_ingest(kv_pos)?
            };
            let v25_fields = v25_profile_fields(&self.kernels.v25_loaded());
            let v22_fields = v22_profile_fields(
                dflash2_ingest_b8_us,
                dflash2_ingest_fc_us,
                self.dflash2.as_ref().is_some_and(|d| d.fp8.is_some()),
                self.dflash2_ingest_graph
                    && self
                        .dflash2
                        .as_ref()
                        .is_some_and(|d| d.ingest_graphs.iter().all(Option::is_some)),
            );
            let engram_warm = self.engram_warm_status.lock().ok().and_then(|g| *g);
            let scaling = hardware_scaling_profile_fields(
                &self.hardware_profile,
                self.total_vram_bytes,
                self.config.max_seq_len,
                self.sm_grid,
                self.concurrent.as_ref().map(|c| &c.plan),
            );
            let mut profile = serde_json::json!({
                "kv_pos": kv_pos,
                "hardware": {
                    "arch": self.hardware_profile.target_arch,
                    "sm_count": self.hardware_profile.sm_count,
                    "l2_mib": self.hardware_profile.l2_cache_bytes / (1024 * 1024),
                    "max_persisting_l2_mib": self.hardware_profile.max_persisting_l2_bytes as f64 / (1024.0 * 1024.0),
                    "unified_memory": self.hardware_profile.unified_memory,
                    "use_sm120": self.use_sm120,
                    "use_pdl": self.use_pdl,
                    "kv_cache_dtype": format!("{:?}", self.kv_cache_dtype),
                    "use_cuda_graphs": self.use_cuda_graphs,
                },
                "boot": self.boot_stats.to_json(engram_warm),
                "last_request": self.last_request_stats.as_ref().map(DecodeStats::to_json),
                "cuda_graphs_us": cuda_graphs_us,
                "mtp_single_graph_us": mtp_single_graph_us,
                "components_us": {
                    "b2": comp_b2,
                    "b4": comp_b4,
                    "b8": comp_b8,
                },
                "dflash2_loaded": dflash2_fields["dflash2_loaded"],
                "dflash2_graph_us": dflash2_fields["dflash2_graph_us"],
                "v15_kernels_loaded": dflash2_fields["v15_kernels_loaded"],
                "v16_kernels_loaded": v16_fields["v16_kernels_loaded"],
                "dflash2_fp8": v16_fields["dflash2_fp8"],
                "dflash2_graph_shortlist_us": v16_fields["dflash2_graph_shortlist_us"],
                "cublaslt_min_b": v16_fields["cublaslt_min_b"],
                "cublaslt_projs": v16_fields["cublaslt_projs"],
                "v17_kernels_loaded": v17_fields["v17_kernels_loaded"],
                "v17_tc": v17_fields["v17_tc"],
                "adaptive_b": v17_fields["adaptive_b"],
                "engram_on_network_fs": v17_fields["engram_on_network_fs"],
                "v18_kernels_loaded": v18_fields["v18_kernels_loaded"],
                "v18_tc": v18_fields["v18_tc"],
                "v17_tc_min_b": v18_fields["v17_tc_min_b"],
                "engram_ram_cache_bytes": v18_fields["engram_ram_cache_bytes"],
                "v19_kernels_loaded": v19_fields["v19_kernels_loaded"],
                "v19": v19_fields["v19"],
                "dflash2_nvfp4": v19_fields["dflash2_nvfp4"],
                "dflash2_components_us": dflash2_components,
                "v20_kernels_loaded": v20_fields["v20_kernels_loaded"],
                "v20": v20_fields["v20"],
                "v20_attn_tc": v20_fields["v20_attn_tc"],
                "v19_gdn": v20_fields["v19_gdn"],
                "v21_kernels_loaded": v21_fields["v21_kernels_loaded"],
                "v21": v21_fields["v21"],
                "v21_hc_fused": v21_fields["v21_hc_fused"],
                "v21_dflash2": v21_fields["v21_dflash2"],
                "dflash2_ingest_b8_us": v22_fields["dflash2_ingest_b8_us"],
                "dflash2_ingest_fc_us": v22_fields["dflash2_ingest_fc_us"],
                "dflash2_fc_fp8": v22_fields["dflash2_fc_fp8"],
                "dflash2_ingest_graph": v22_fields["dflash2_ingest_graph"],
            });
            if let Some(obj) = profile.as_object_mut() {
                obj.insert(
                    "dflash2_shortlist_rounds_total".to_string(),
                    serde_json::json!(self.dflash2_shortlist_rounds_total),
                );
                obj.insert(
                    "dflash2_full_rounds_total".to_string(),
                    serde_json::json!(self.dflash2_full_rounds_total),
                );
                obj.insert(
                    "grammar_mask_wait_us_total".to_string(),
                    serde_json::json!(self.grammar_mask_wait_us_total),
                );
                obj.insert(
                    "grammar_mask_steps_total".to_string(),
                    serde_json::json!(self.grammar_mask_steps_total),
                );
            }
            let spec_pool = self.concurrent.as_ref().and_then(|c| c.pool.spec.as_ref());
            let mut spec_fields = concurrent_spec_profile_fields(
                &self.concurrent_spec_stats,
                spec_pool.map_or(0, |s| s.spec_slots),
            );
            if let (Some(spec), Some(cs)) = (
                spec_pool,
                spec_fields
                    .get_mut("concurrent_spec")
                    .and_then(serde_json::Value::as_object_mut),
            ) {
                cs.insert(
                    "device_mib".to_string(),
                    serde_json::json!(spec.device_bytes() as f64 / (1024.0 * 1024.0)),
                );
                cs.insert(
                    "pinned_readback_bytes".to_string(),
                    serde_json::json!(spec.pinned_readback.len()),
                );
                cs.insert("shortlist_len".to_string(), serde_json::json!(spec.shortlist_len()));
            }
            let scheduler = self.concurrent.as_ref().map(|c| &c.scheduler);
            let wave3c_fields = wave3c_profile_fields(&Wave3cProfile {
                v26_loaded: self.kernels.v26_loaded(),
                v27_loaded: self.kernels.v27_loaded(),
                qsa_sparse_enabled: self.wave3c.qsa.is_some(),
                w4a4_prefill_enabled: self.use_sm120 && self.wave3c.w4a4_prefill_min_b > 0,
                w4a4_prefill_min_b: self.wave3c.w4a4_prefill_min_b,
                v27_fused_lmhead_enabled: self.wave3c.v27_fused_lmhead,
                v27_gdn_tc_enabled: self.use_sm120 && self.wave3c.v27_gdn_tc,
                v28_loaded: self.kernels.v28_loaded(),
                v28_enabled: self.wave3c.v28,
                shared_prefix_pages_saved: scheduler
                    .map_or(0, ConcurrentScheduler::shared_prefix_pages_saved),
                shared_prefix_pages_saved_peak: scheduler
                    .map_or(0, ConcurrentScheduler::shared_prefix_pages_saved_peak),
                shared_prefix_pages_saved_total: scheduler
                    .map_or(0, ConcurrentScheduler::shared_prefix_pages_saved_total),
                suffix_k12_rounds: self.wave3c.suffix_k12_rounds,
                interleaved_prefill_admissions: scheduler
                    .map_or(0, ConcurrentScheduler::interleaved_prefill_admissions),
                cublaslt_fallbacks: CUBLASLT_FALLBACKS.load(Ordering::Relaxed),
                concurrent_spec_graphs_enabled: self.concurrent_spec_graphs_env
                    && self.use_cuda_graphs,
                concurrent_spec_graph_hits: self.wave3c.concurrent_spec_graph_hits,
            });
            if let Some(out) = profile.as_object_mut() {
                let v29_fields = v29_profile_fields(
                    &self.kernels.v29_loaded(),
                    &self.wave3c.v29,
                    self.wave3c.concurrent_spec_draft_graph_hits,
                );
                let v30_fields = v30_profile_fields(&self.kernels.v30_loaded(), self.wave3c.qsa_multimodal);
                let v31_fields = v31_profile_fields(
                    &self.kernels.v31_loaded(),
                    self.wave3c.v31_moe_m64,
                    self.wave3c.v31_moe_w4a16,
                    self.kernels.dflash2_attn_partial_v31.is_some(),
                );
                let static_prefix_fields = serde_json::json!({
                    "static_prefix_hits": self.static_prefix_hits,
                    "static_prefix_entries": self.static_prefix_cache.len(),
                    "chunked_prefill_chunks": scheduler.map_or(0, ConcurrentScheduler::chunked_prefill_chunks),
                    "chunked_prefill_yields": scheduler.map_or(0, ConcurrentScheduler::chunked_prefill_yields),
                    "chunked_prefill_preemptions": scheduler.map_or(0, ConcurrentScheduler::chunked_prefill_preemptions),
                });
                let wave7_fields = wave7_profile_fields(&Wave7Profile {
                    v30: self.wave3c.v30,
                    paged_verify_splits: self.wave3c.paged_verify_splits,
                    concurrent_spec_graph_captures: self.wave3c.concurrent_spec_graph_captures,
                    concurrent_spec_graph_eager: self.wave3c.concurrent_spec_graph_eager,
                    concurrent_spec_graph_evictions: self.wave3c.concurrent_spec_graph_evictions,
                    decode_stall_ms_total: scheduler.map_or(0.0, ConcurrentScheduler::decode_stall_ms_total),
                    decode_stall_count: scheduler.map_or(0, ConcurrentScheduler::decode_stall_count),
                    kv_oom_truncations: scheduler.map_or(0, ConcurrentScheduler::kv_oom_truncations),
                    spec_fallback_ticks: scheduler.map_or(0, ConcurrentScheduler::spec_fallback_ticks),
                    thinking_budget_closures: self.single_thinking_closures
                        + scheduler.map_or(0, ConcurrentScheduler::thinking_budget_closures),
                    auto_prefix_pins: scheduler.map_or(0, ConcurrentScheduler::auto_prefix_pins),
                });
                for extra in [
                    scaling,
                    v25_fields,
                    spec_fields,
                    wave3c_fields,
                    v29_fields,
                    v30_fields,
                    v31_fields,
                    static_prefix_fields,
                    wave7_fields,
                ] {
                    if let serde_json::Value::Object(fields) = extra {
                        out.extend(fields);
                    }
                }
            }
            Ok(profile)
        })();

        if !counters_only {
            // Always restore clean request state so live inference is completely unaffected.
            let reset_res = self.reset_request_state();
            let sync_res = self.backend.synchronize();
            reset_res?;
            sync_res?;
        }
        res
    }

    pub(in crate::gpu_engine) fn profile_cuda_graphs(&mut self, kv_pos: i32) -> Result<serde_json::Value> {
        const WARMUP: usize = 20;
        const ITERS: usize = 50;

        if !self.use_cuda_graphs
            || self.kv_cache_dtype != KvCacheDType::FP8E4M3
            || !self.kernels.supports_fp8_devpos()
        {
            return Ok(serde_json::json!({
                "supported": false,
                "reason": "requires use_cuda_graphs + FP8 KV + _devpos kernels",
            }));
        }

        let greedy_sampling = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        let stoch_sampling = SamplingParams {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            ..SamplingParams::default()
        };
        let dummy_tokens = [1i32, 2, 3, 4, 5, 6, 7, 8];
        let dummy_pos = [
            kv_pos,
            kv_pos + 1,
            kv_pos + 2,
            kv_pos + 3,
            kv_pos + 4,
            kv_pos + 5,
            kv_pos + 6,
            kv_pos + 7,
        ];
        let dummy_engram = [1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        self.sync_draft_overrides_to_dev(
            &[],
            &dummy_tokens[..MAX_VERIFY_DRAFTS],
            0b0111_1111,
            true,
        )?;
        self.backend.synchronize()?;

        let mut out = serde_json::Map::new();
        for b in 1usize..=MAX_DECODE_BATCH {
            let mut b_map = serde_json::Map::new();
            self.upload_decode_graph_inputs(
                &dummy_tokens[..b],
                &dummy_pos[..b],
                kv_pos,
                &dummy_engram[..b + 2],
                2,
            )?;
            for (label, mode, sampling) in [
                (
                    "greedy_top1",
                    DecodeOutputMode::GpuGreedyTop1,
                    &greedy_sampling,
                ),
                (
                    "stochastic_top32",
                    DecodeOutputMode::GpuStochasticTop32,
                    &stoch_sampling,
                ),
            ] {
                if self.single_decode_graphs.get(0, b, mode).is_none() {
                    match self.capture_single_decode_graph(b, mode, 0) {
                        Ok(graph) => self.single_decode_graphs.set(0, b, mode, graph),
                        Err(err) => {
                            b_map.insert(
                                label.to_string(),
                                serde_json::Value::String(format!("capture_failed: {err}")),
                            );
                            continue;
                        }
                    }
                }
                self.upload_gpu_sample_ctrl(0, sampling, 42, 0)?;
                let graph = self
                    .single_decode_graphs
                    .get(0, b, mode)
                    .expect("decode graph captured above");
                let us = time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                    graph.launch_on(&self.backend)?;
                    Ok(())
                })?;
                b_map.insert(label.to_string(), serde_json::json!(us));
            }
            out.insert(format!("b{b}"), serde_json::Value::Object(b_map));
        }
        Ok(serde_json::Value::Object(out))
    }

    pub(in crate::gpu_engine) fn profile_mtp_single_graphs(&mut self, kv_pos: i32) -> Result<serde_json::Value> {
        const WARMUP: usize = 20;
        const ITERS: usize = 50;

        if self.mtp.is_none()
            || !self.use_cuda_graphs
            || self.kv_cache_dtype != KvCacheDType::FP8E4M3
            || !self.kernels.supports_fp8_devpos()
            || self.kernels.mtp_advance_ctrl_sm120.is_none()
        {
            return Ok(serde_json::json!({
                "supported": false,
                "mtp_enabled": self.mtp.is_some(),
            }));
        }

        let mtp_kv_pos = kv_pos
            .min(
                (self.config.max_seq_len as i32)
                    .saturating_sub(((WARMUP + ITERS + 16) * 5) as i32),
            )
            .max(16);
        let greedy_sampling = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        let stoch_sampling = SamplingParams {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            ..SamplingParams::default()
        };

        let mut out = serde_json::Map::new();
        out.insert("draft_steps".to_string(), serde_json::json!(1));
        out.insert(
            "shortlist_size".to_string(),
            serde_json::json!(self.shortlist_ids_host.len()),
        );

        let mut by_draft_steps = serde_json::Map::new();
        for draft_steps in [1usize, 2usize, 3usize, 4usize] {
            let mut k_map = serde_json::Map::new();
            for sync_b in [1usize, 2usize] {
                let mut sb_map = serde_json::Map::new();
                for (label, mode, sampling) in [
                    (
                        "shortlist_greedy",
                        MtpGraphMode::ShortlistGreedy,
                        &greedy_sampling,
                    ),
                    (
                        "shortlist_stochastic",
                        MtpGraphMode::ShortlistStochastic,
                        &stoch_sampling,
                    ),
                ] {
                    if self
                        .mtp_chained_graphs
                        .get(mode, draft_steps, sync_b)
                        .is_none()
                    {
                        match self.capture_mtp_chained_graph(sync_b, draft_steps, mode) {
                            Ok(graph) => {
                                self.mtp_chained_graphs
                                    .set(mode, draft_steps, sync_b, graph)
                            }
                            Err(err) => {
                                sb_map.insert(
                                    label.to_string(),
                                    serde_json::Value::String(format!("capture_failed: {err}")),
                                );
                                continue;
                            }
                        }
                    }
                    self.upload_gpu_sample_ctrl(0, sampling, 42, 0)?;
                    self.upload_mtp_ctrl_slot(0, Some(1), mtp_kv_pos, mtp_kv_pos)?;
                    if sync_b > 1 {
                        self.upload_mtp_sync_inputs(
                            &[1, 2][..sync_b],
                            &[mtp_kv_pos, mtp_kv_pos + 1][..sync_b],
                            mtp_kv_pos,
                        )?;
                    }
                    // Warmup launches (`mtp_advance_ctrl_sm120` increments `d_mtp_ctrl.kv_pos`).
                    for _ in 0..WARMUP {
                        let graph = self
                            .mtp_chained_graphs
                            .get(mode, draft_steps, sync_b)
                            .expect("chained MTP graph captured above");
                        graph.launch_on(&self.backend)?;
                    }
                    // Reset `d_mtp_ctrl` back to `mtp_kv_pos` before the 50 timed launches!
                    self.upload_mtp_ctrl_slot(0, Some(1), mtp_kv_pos, mtp_kv_pos)?;
                    self.backend.synchronize()?;
                    let t0 = Instant::now();
                    for _ in 0..ITERS {
                        let graph = self
                            .mtp_chained_graphs
                            .get(mode, draft_steps, sync_b)
                            .expect("chained MTP graph captured above");
                        graph.launch_on(&self.backend)?;
                    }
                    self.backend.synchronize()?;
                    let us = ((t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64) * 100.0)
                        .round()
                        / 100.0;
                    sb_map.insert(label.to_string(), serde_json::json!(us));
                }
                let sb_val = serde_json::Value::Object(sb_map);
                if draft_steps == 1 {
                    out.insert(format!("sync_b{sync_b}"), sb_val.clone());
                }
                k_map.insert(format!("sync_b{sync_b}"), sb_val);
            }
            by_draft_steps.insert(format!("k{draft_steps}"), serde_json::Value::Object(k_map));
        }
        out.insert(
            "by_draft_steps".to_string(),
            serde_json::Value::Object(by_draft_steps),
        );
        Ok(serde_json::Value::Object(out))
    }

    pub(in crate::gpu_engine) fn profile_components_for_batch(
        &mut self,
        b: i32,
        kv_pos: i32,
    ) -> Result<serde_json::Value> {
        const WARMUP: usize = 10;
        const ITERS: usize = 50;

        let b_usize = b as usize;
        let tokens = [1i32, 2, 3, 4, 5, 6, 7, 8];
        let rope_pos: [i32; MAX_DECODE_BATCH] = std::array::from_fn(|i| kv_pos + i as i32);
        let engram_win = [1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let stoch_sampling = SamplingParams {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            ..SamplingParams::default()
        };
        self.upload_decode_graph_inputs(
            &tokens[..b_usize],
            &rope_pos[..b_usize],
            kv_pos,
            &engram_win[..b_usize + 2],
            2,
        )?;
        self.upload_gpu_sample_ctrl(0, &stoch_sampling, 42, 0)?;
        self.sync_draft_overrides_to_dev(
            &[],
            &tokens[..b_usize.saturating_sub(1)],
            0b111_1111,
            true,
        )?;

        let ctx = self.dense_ctx();
        let k = ctx.k;
        let stream = ctx.stream;
        let s = &self.scratch;
        let layer0 = &self.layers[0];
        let AttnGpu::Linear(la0) = &layer0.attn else {
            bail!("expected layer 0 to be linear attention");
        };
        let full_layer = self
            .layers
            .iter()
            .find(|l| matches!(l.attn, AttnGpu::Full(_)))
            .ok_or_else(|| anyhow!("missing full-attention layer"))?;
        let AttnGpu::Full(fa3) = &full_layer.attn else {
            unreachable!("found full attention above");
        };

        // Seed `hc_streams`, `hc_normed`, `hc_low`, `x_in`, `x_bf16_tmp` with real activations.
        {
            let mut p_emb = self.embed_tokens.device_ptr();
            let mut p_tok = s.d_decode_ctrl.device_ptr() + DECODE_CTRL_TOKS_BYTE_OFF as u64;
            let mut p_hc = s.hc_streams.device_ptr();
            let mut b_arg = b;
            // SAFETY: Kernel arguments match `embed_tokens_to_hc4`.
            unsafe {
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut u64).cast(),
                    (&mut p_tok as *mut u64).cast(),
                    (&mut p_hc as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                k.embed_tokens_to_hc4.launch(
                    (b as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
            let mut st = HcPingPongState::primary();
            let _ = launch_hc_mix(&ctx, &layer0.attn_hc, s, b, &mut st)?;
        }

        // 1. `hc_up_mix` (* 81, or * 2 beside the V21 fused HC; `target_hc_component_counts`)
        let hc_up_mix_us = time_gpu_loop(&self.backend, WARMUP, ITERS, || {
            let mut st = HcPingPongState::primary();
            st.next_norm_down_done = true;
            let _ = launch_hc_mix(&ctx, &layer0.attn_hc, s, b, &mut st)?;
            Ok(())
        })?;

        // 2. `gdn_in_proj_4way_conv` (* 30)
        let ckpt0 = self.linear_ckpt_ctx(0, 0, true);
        let gdn_in_proj_4way_conv_us = if let (
            DenseWeight::Nvfp4 {
                w: qkv_w,
                scales: qkv_sc,
                tensor_scale: qkv_ts,
                n: n_qkv_v,
                k: k_qkv,
                ..
            },
            DenseWeight::Nvfp4 {
                w: z_w,
                scales: z_sc,
                tensor_scale: z_ts,
                n: n_z_v,
                ..
            },
            DenseWeight::Bf16 {
                buf: a_buf,
                n: n_a_v,
                ..
            },
            DenseWeight::Bf16 {
                buf: b_buf,
                n: n_b_v,
                ..
            },
            Some(fused_conv_fn),
        ) = (
            &la0.in_proj_qkv,
            &la0.in_proj_z,
            &la0.in_proj_a,
            &la0.in_proj_b,
            k.gdn_in_proj_4way_conv_fn(b),
        ) {
            let (fused_conv_fn, (grid, block)) = k.gdn_in_proj_4way_conv_launch(
                fused_conv_fn,
                &ctx,
                b,
                (*n_qkv_v, *n_z_v, *n_a_v, *n_b_v),
                *k_qkv,
            );
            let (p_conv_ckpt_v, conv_ckpt_stride_v) = match ckpt0 {
                Some(c) if c.recording_verify => (c.conv_ckpt_base, c.conv_slot_stride_elems),
                _ => (0u64, 0usize),
            };
            Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                let mut p_qkv_w = qkv_w.device_ptr();
                let mut p_qkv_sc = qkv_sc.device_ptr();
                let mut qkv_t = *qkv_ts;
                let mut p_z_w = z_w.device_ptr();
                let mut p_z_sc = z_sc.device_ptr();
                let mut z_t = *z_ts;
                let mut p_a_w = a_buf.device_ptr();
                let mut p_b_w = b_buf.device_ptr();
                let mut p_cw = la0.conv1d_w.device_ptr();
                let mut p_cs = la0.conv_state.device_ptr();
                let mut p_conv_ckpt = p_conv_ckpt_v;
                let mut conv_ckpt_stride = conv_ckpt_stride_v;
                let mut p_x_fp16 = s.x_bf16_tmp.device_ptr();
                let mut p_x_f32 = s.x_in.device_ptr();
                let mut p_y_qkv = s.qkv_buf.device_ptr();
                let mut p_y_z = s.z_buf.device_ptr();
                let mut p_y_a = s.a_buf.device_ptr();
                let mut p_y_b = s.b_buf.device_ptr();
                let mut n_qkv = *n_qkv_v;
                let mut n_z = *n_z_v;
                let mut n_a = *n_a_v;
                let mut n_b = *n_b_v;
                let mut k_arg = *k_qkv;
                let mut b_arg = b;
                // SAFETY: Kernel arguments match `fused_gdn_in_proj_4way_conv_*` and its V17
                // variant (24 args).
                unsafe {
                    let mut args: [*mut c_void; 24] = [
                        (&mut p_qkv_w as *mut u64).cast(),
                        (&mut p_qkv_sc as *mut u64).cast(),
                        (&mut qkv_t as *mut f32).cast(),
                        (&mut p_z_w as *mut u64).cast(),
                        (&mut p_z_sc as *mut u64).cast(),
                        (&mut z_t as *mut f32).cast(),
                        (&mut p_a_w as *mut u64).cast(),
                        (&mut p_b_w as *mut u64).cast(),
                        (&mut p_cw as *mut u64).cast(),
                        (&mut p_cs as *mut u64).cast(),
                        (&mut p_conv_ckpt as *mut u64).cast(),
                        (&mut conv_ckpt_stride as *mut usize).cast(),
                        (&mut p_x_fp16 as *mut u64).cast(),
                        (&mut p_x_f32 as *mut u64).cast(),
                        (&mut p_y_qkv as *mut u64).cast(),
                        (&mut p_y_z as *mut u64).cast(),
                        (&mut p_y_a as *mut u64).cast(),
                        (&mut p_y_b as *mut u64).cast(),
                        (&mut n_qkv as *mut i32).cast(),
                        (&mut n_z as *mut i32).cast(),
                        (&mut n_a as *mut i32).cast(),
                        (&mut n_b as *mut i32).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        fused_conv_fn,
                        grid,
                        block,
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )
                }
            })?)
        } else {
            None
        };

        // 3. `gdn_verify_pingpong` (* 30)
        let gdn_verify_pingpong_us =
            if let Some(pp_fn) = k.fused_linear_attn_verify_pingpong_sm120_d128.as_ref() {
                let (p_rkv_v, p_rgb_v) = match ckpt0 {
                    Some(c) if c.recording_verify => (c.replay_kv_base, c.replay_gb_base),
                    _ => (0u64, 0u64),
                };
                Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                    let mut p_qkv = s.qkv_buf.device_ptr();
                    let mut p_a = s.a_buf.device_ptr();
                    let mut p_b = s.b_buf.device_ptr();
                    let mut p_alog = la0.a_log.device_ptr();
                    let mut p_dt = la0.dt_bias.device_ptr();
                    let mut p_ssm = la0.ssm_ptr(0);
                    let mut p_ssm_out = la0.ssm_ptr(1);
                    let mut p_out = s.attn_out.device_ptr();
                    let mut p_rkv = p_rkv_v;
                    let mut p_rgb = p_rgb_v;
                    let mut b_arg = b;
                    // SAFETY: Kernel arguments match `fused_linear_attn_verify_pingpong_sm120_d128` (11 args).
                    unsafe {
                        let mut args: [*mut c_void; 11] = [
                            (&mut p_qkv as *mut u64).cast(),
                            (&mut p_a as *mut u64).cast(),
                            (&mut p_b as *mut u64).cast(),
                            (&mut p_alog as *mut u64).cast(),
                            (&mut p_dt as *mut u64).cast(),
                            (&mut p_ssm as *mut u64).cast(),
                            (&mut p_ssm_out as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut p_rkv as *mut u64).cast(),
                            (&mut p_rgb as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            pp_fn,
                            (32, 16, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )
                    }
                })?)
            } else {
                None
            };

        // 4 & 5. `gdn_rmsnorm_silu_gate` + `gdn_out_proj` (* 30)
        let gdn_rmsnorm_silu_gate_us =
            if let Some(norm_fp16_fn) = k.gdn_rmsnorm_silu_gate_fp16_d128.as_ref() {
                Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                    let mut p_raw = s.attn_out.device_ptr();
                    let mut p_z = s.z_buf.device_ptr();
                    let mut p_nw = la0.norm.device_ptr();
                    let mut p_out = s.attn_out.device_ptr();
                    let mut p_out_fp16 = s.x_bf16_tmp.device_ptr();
                    let mut b_arg = b;
                    // SAFETY: Kernel arguments match `gdn_rmsnorm_silu_gate_fp16_d128` (6 args).
                    unsafe {
                        let mut args: [*mut c_void; 6] = [
                            (&mut p_raw as *mut u64).cast(),
                            (&mut p_z as *mut u64).cast(),
                            (&mut p_nw as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut p_out_fp16 as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            norm_fp16_fn,
                            (32, b as u32, 1),
                            (32, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )
                    }
                })?)
            } else {
                None
            };
        let gdn_out_proj_us = Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
            launch_dense_with_fp16x(
                &ctx,
                &la0.out_proj,
                s.attn_out.device_ptr(),
                Some(s.x_bf16_tmp.device_ptr()),
                s.block_out.device_ptr(),
                b,
            )
        })?);

        // Re-seed `s.x_bf16_tmp` with `[b, 2048]` FP16 via `hc_up_mix` before QKV 3-way.
        {
            let mut st = HcPingPongState::primary();
            st.next_norm_down_done = true;
            let _ = launch_hc_mix(&ctx, &full_layer.attn_hc, s, b, &mut st)?;
        }

        // 6. `full_attn_qkv_3way` (* 10)
        let full_attn_qkv_3way_us = if let (
            DenseWeight::Nvfp4 {
                w: qw,
                scales: qsc,
                tensor_scale: qts,
                n: qn,
                k: qk,
                ..
            },
            DenseWeight::Nvfp4 {
                w: kw,
                scales: ksc,
                tensor_scale: kts,
                n: kn,
                ..
            },
            DenseWeight::Nvfp4 {
                w: vw,
                scales: vsc,
                tensor_scale: vts,
                n: vn,
                ..
            },
            Some(fused_qkv_fn),
        ) =
            (&fa3.q_proj, &fa3.k_proj, &fa3.v_proj, k.qkv_proj_3way_fn(b))
        {
            let (fused_qkv_fn, (grid, block)) = k.qkv_proj_3way_launch(
                fused_qkv_fn,
                ctx.v17_gate(),
                ctx.use_sm120,
                b,
                (*qn, *kn, *vn),
                *qk,
            );
            Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                let mut p_qw = qw.device_ptr();
                let mut p_qsc = qsc.device_ptr();
                let mut q_ts = *qts;
                let mut p_kw = kw.device_ptr();
                let mut p_ksc = ksc.device_ptr();
                let mut k_ts = *kts;
                let mut p_vw = vw.device_ptr();
                let mut p_vsc = vsc.device_ptr();
                let mut v_ts = *vts;
                let mut p_x_fp16 = s.x_bf16_tmp.device_ptr();
                let mut p_yq = s.qkv_buf.device_ptr();
                let mut p_yk = s.k_buf.device_ptr();
                let mut p_yv = s.v_buf.device_ptr();
                let mut n_q = *qn;
                let mut n_k = *kn;
                let mut n_v = *vn;
                let mut k_arg = *qk;
                let mut b_arg = b;
                // SAFETY: Kernel arguments match `fused_qkv_proj_3way_*` and its V17 variant
                // (18 args).
                unsafe {
                    let mut args: [*mut c_void; 18] = [
                        (&mut p_qw as *mut u64).cast(),
                        (&mut p_qsc as *mut u64).cast(),
                        (&mut q_ts as *mut f32).cast(),
                        (&mut p_kw as *mut u64).cast(),
                        (&mut p_ksc as *mut u64).cast(),
                        (&mut k_ts as *mut f32).cast(),
                        (&mut p_vw as *mut u64).cast(),
                        (&mut p_vsc as *mut u64).cast(),
                        (&mut v_ts as *mut f32).cast(),
                        (&mut p_x_fp16 as *mut u64).cast(),
                        (&mut p_yq as *mut u64).cast(),
                        (&mut p_yk as *mut u64).cast(),
                        (&mut p_yv as *mut u64).cast(),
                        (&mut n_q as *mut i32).cast(),
                        (&mut n_k as *mut i32).cast(),
                        (&mut n_v as *mut i32).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        fused_qkv_fn,
                        grid,
                        block,
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )
                }
            })?)
        } else {
            None
        };

        // 7. `full_attn_prep_mrope_kv` (* 10)
        let pos_ptr = s.d_decode_ctrl.device_ptr() + DECODE_CTRL_POS_BYTE_OFF as u64;
        let d_seq_pos_ptr = s.d_decode_ctrl.device_ptr() + DECODE_CTRL_SEQ_POS_BYTE_OFF as u64;
        let full_attn_prep_mrope_kv_us = if let (Some(ks), Some(vs), Some(prep_fn)) = (
            fa3.k_scales.as_ref(),
            fa3.v_scales.as_ref(),
            k.full_attn_prep_mrope_kv_fp8_d256_devpos.as_ref(),
        ) {
            Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                let mut p_qg = s.qkv_buf.device_ptr();
                let mut p_k = s.k_buf.device_ptr();
                let mut p_v = s.v_buf.device_ptr();
                let mut p_qn = fa3.q_norm.device_ptr();
                let mut p_kn = fa3.k_norm.device_ptr();
                let mut p_pt = pos_ptr;
                let mut p_ph = pos_ptr;
                let mut p_pw = pos_ptr;
                let mut p_qrot = s.q_rot_buf.device_ptr();
                let mut p_gate = s.gate_buf.device_ptr();
                let mut p_kc = fa3.k_cache.device_ptr();
                let mut p_ks = ks.device_ptr();
                let mut p_vc = fa3.v_cache.device_ptr();
                let mut p_vs = vs.device_ptr();
                let mut p_seq_pos = d_seq_pos_ptr;
                let mut b_arg = b;
                // SAFETY: Kernel arguments match `full_attn_prep_mrope_kv_fp8_d256_devpos` (16 args).
                unsafe {
                    let mut args: [*mut c_void; 16] = [
                        (&mut p_qg as *mut u64).cast(),
                        (&mut p_k as *mut u64).cast(),
                        (&mut p_v as *mut u64).cast(),
                        (&mut p_qn as *mut u64).cast(),
                        (&mut p_kn as *mut u64).cast(),
                        (&mut p_pt as *mut u64).cast(),
                        (&mut p_ph as *mut u64).cast(),
                        (&mut p_pw as *mut u64).cast(),
                        (&mut p_qrot as *mut u64).cast(),
                        (&mut p_gate as *mut u64).cast(),
                        (&mut p_kc as *mut u64).cast(),
                        (&mut p_ks as *mut u64).cast(),
                        (&mut p_vc as *mut u64).cast(),
                        (&mut p_vs as *mut u64).cast(),
                        (&mut p_seq_pos as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        prep_fn,
                        (16, b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )
                }
            })?)
        } else {
            None
        };

        // 8. `full_attn_decode_fp8_batched` + `splitkv_reduce` (* 10, at `kv_pos = 1024`),
        // through the live kernel choice (V20 TC FlashDecoding with 16 splits, else V7).
        let (full_attn_decode_us, splitkv_reduce_us) =
            if let (Some(ks), Some(vs), Some((batched_fn, (dec_grid, dec_block), ns)), Some(reduce_fp16_fn)) = (
                fa3.k_scales.as_ref(),
                fa3.v_scales.as_ref(),
                k.full_attn_decode_batched_launch(&ctx, b),
                k.full_attn_splitkv_reduce_fp16_d256.as_ref(),
            ) {
                let dec_us = time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                    let mut p_qrot = s.q_rot_buf.device_ptr();
                    let mut p_gate = s.gate_buf.device_ptr();
                    let mut p_kc = fa3.k_cache.device_ptr();
                    let mut p_ks = ks.device_ptr();
                    let mut p_vc = fa3.v_cache.device_ptr();
                    let mut p_vs = vs.device_ptr();
                    let mut p_out = s.attn_out.device_ptr();
                    let mut p_out_fp16_null = 0u64;
                    let mut p_part_o = s.splitkv_out.device_ptr();
                    let mut p_part_m = s.splitkv_m.device_ptr();
                    let mut p_part_l = s.splitkv_l.device_ptr();
                    let mut p_seq_pos = d_seq_pos_ptr;
                    let mut b_arg = b;
                    // SAFETY: Kernel arguments match `fused_full_attn_decode_fp8_d256_batched_devpos`
                    // and `full_attn_decode_fp8_tc_b8_v20_sm120` (13 args, same ABI).
                    unsafe {
                        let mut args: [*mut c_void; 13] = [
                            (&mut p_qrot as *mut u64).cast(),
                            (&mut p_gate as *mut u64).cast(),
                            (&mut p_kc as *mut u64).cast(),
                            (&mut p_ks as *mut u64).cast(),
                            (&mut p_vc as *mut u64).cast(),
                            (&mut p_vs as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut p_out_fp16_null as *mut u64).cast(),
                            (&mut p_part_o as *mut u64).cast(),
                            (&mut p_part_m as *mut u64).cast(),
                            (&mut p_part_l as *mut u64).cast(),
                            (&mut p_seq_pos as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            batched_fn,
                            dec_grid,
                            dec_block,
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )
                    }
                })?;
                let red_us = time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                    let mut p_part_o = s.splitkv_out.device_ptr();
                    let mut p_part_m = s.splitkv_m.device_ptr();
                    let mut p_part_l = s.splitkv_l.device_ptr();
                    let mut p_gate = s.gate_buf.device_ptr();
                    let mut p_out = s.attn_out.device_ptr();
                    let mut p_out_fp16 = s.x_bf16_tmp.device_ptr();
                    let mut ns_arg = ns;
                    let mut b_arg = b;
                    // SAFETY: Kernel arguments match `full_attn_splitkv_reduce_fp16_d256` (8 args).
                    unsafe {
                        let mut args: [*mut c_void; 8] = [
                            (&mut p_part_o as *mut u64).cast(),
                            (&mut p_part_m as *mut u64).cast(),
                            (&mut p_part_l as *mut u64).cast(),
                            (&mut p_gate as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut p_out_fp16 as *mut u64).cast(),
                            (&mut ns_arg as *mut i32).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            reduce_fp16_fn,
                            (16, b as u32, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )
                    }
                })?;
                (Some(dec_us), Some(red_us))
            } else {
                (None, None)
            };

        // 9. `full_attn_o_proj` (* 10)
        let full_attn_o_proj_us = time_gpu_loop(&self.backend, WARMUP, ITERS, || {
            launch_dense_with_fp16x(
                &ctx,
                &fa3.o_proj,
                s.attn_out.device_ptr(),
                Some(s.x_bf16_tmp.device_ptr()),
                s.block_out.device_ptr(),
                b,
            )
        })?;

        // 10. `hc_inject_rmsnorm` (* 80)
        let hc_inject_rmsnorm_us =
            match hc_inject_rmsnorm_v7_path(&ctx, &layer0.attn_hc, &layer0.mlp_hc, b) {
                Some(HcInjectNormDownPath::Bf16) => {
                    if let (Some(DenseWeight::Bf16 { buf, .. }), Some(fused_fn)) = (
                        layer0.attn_hc.inject.as_ref(),
                        k.fused_hc_inject_rmsnorm_fp16_bf16_sm120.as_ref(),
                    ) {
                        Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                            let mut pw = buf.device_ptr();
                            let mut p_prev_norm = s.hc_normed_ptr(HcBufSlot::Primary);
                            let mut p_bo = s.block_out.device_ptr();
                            let mut p_hc_streams = s.hc_streams.device_ptr();
                            let mut p_next_norm_w = layer0.mlp_hc.hc_norm.device_ptr();
                            let mut p_next_norm = s.hc_normed_ptr(HcBufSlot::Primary.flipped());
                            let mut p_next_norm_fp16 = s.x_bf16_tmp.device_ptr();
                            let mut eps = 1e-6f32;
                            let mut b_arg = b;
                            // SAFETY: Kernel arguments match `fused_hc_inject_rmsnorm_fp16_bf16_sm120` (9 args).
                            unsafe {
                                let mut args: [*mut c_void; 9] = [
                                    (&mut pw as *mut u64).cast(),
                                    (&mut p_prev_norm as *mut u64).cast(),
                                    (&mut p_bo as *mut u64).cast(),
                                    (&mut p_hc_streams as *mut u64).cast(),
                                    (&mut p_next_norm_w as *mut u64).cast(),
                                    (&mut p_next_norm as *mut u64).cast(),
                                    (&mut p_next_norm_fp16 as *mut u64).cast(),
                                    (&mut eps as *mut f32).cast(),
                                    (&mut b_arg as *mut i32).cast(),
                                ];
                                launch_pdl_if_supported(
                                    fused_fn,
                                    hc_inject_rmsnorm_grid(b),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    ctx.use_pdl,
                                    &mut args,
                                )
                            }
                        })?)
                    } else {
                        None
                    }
                }
                Some(HcInjectNormDownPath::Fp8) => {
                    if let (Some(DenseWeight::Fp8 { w, scales, .. }), Some(fused_fn)) = (
                        layer0.attn_hc.inject.as_ref(),
                        k.fused_hc_inject_rmsnorm_fp16_fp8_sm120.as_ref(),
                    ) {
                        Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                            let mut pw = w.device_ptr();
                            let mut ps = scales.device_ptr();
                            let mut p_prev_norm = s.hc_normed_ptr(HcBufSlot::Primary);
                            let mut p_bo = s.block_out.device_ptr();
                            let mut p_hc_streams = s.hc_streams.device_ptr();
                            let mut p_next_norm_w = layer0.mlp_hc.hc_norm.device_ptr();
                            let mut p_next_norm = s.hc_normed_ptr(HcBufSlot::Primary.flipped());
                            let mut p_next_norm_fp16 = s.x_bf16_tmp.device_ptr();
                            let mut eps = 1e-6f32;
                            let mut b_arg = b;
                            // SAFETY: Kernel arguments match `fused_hc_inject_rmsnorm_fp16_fp8_sm120` (10 args).
                            unsafe {
                                let mut args: [*mut c_void; 10] = [
                                    (&mut pw as *mut u64).cast(),
                                    (&mut ps as *mut u64).cast(),
                                    (&mut p_prev_norm as *mut u64).cast(),
                                    (&mut p_bo as *mut u64).cast(),
                                    (&mut p_hc_streams as *mut u64).cast(),
                                    (&mut p_next_norm_w as *mut u64).cast(),
                                    (&mut p_next_norm as *mut u64).cast(),
                                    (&mut p_next_norm_fp16 as *mut u64).cast(),
                                    (&mut eps as *mut f32).cast(),
                                    (&mut b_arg as *mut i32).cast(),
                                ];
                                launch_pdl_if_supported(
                                    fused_fn,
                                    hc_inject_rmsnorm_grid(b),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    ctx.use_pdl,
                                    &mut args,
                                )
                            }
                        })?)
                    } else {
                        None
                    }
                }
                None => None,
            };

        // 11. `hc_down` (* 80, or * 1 beside the V21 fused HC)
        let hc_down_us = time_gpu_loop(&self.backend, WARMUP, ITERS, || {
            let launched = launch_dense_nvfp4_fp16x(
                &ctx,
                &layer0.mlp_hc.down,
                s.x_bf16_tmp.device_ptr(),
                s.hc_low.device_ptr(),
                b,
            )?;
            if !launched {
                launch_dense(
                    &ctx,
                    &layer0.mlp_hc.down,
                    s.hc_normed_ptr(HcBufSlot::Primary.flipped()),
                    s.hc_low.device_ptr(),
                    b,
                )?;
            }
            Ok(())
        })?;

        // 11b. `hc_down_up_mix` (* 79): the V21 fused `hc.down` + `hc_up_mix` of every V7
        // inject boundary, timed through the live launcher when it is selected for `b`.
        let v21_hc = v21_hc_down_up_mix_ok(&ctx, &layer0.mlp_hc, b);
        let hc_down_up_mix_us = if v21_hc {
            let normed = s.hc_normed_ptr(HcBufSlot::Primary.flipped());
            Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                launch_hc_down_up_mix_v21(&ctx, &layer0.mlp_hc, s, normed, b).map(drop)
            })?)
        } else {
            None
        };
        let [(_, hc_up_mix_n), (_, hc_down_n), (_, hc_down_up_mix_n)] =
            target_hc_component_counts(v21_hc);

        // Re-seed `s.x_in` and `s.x_bf16_tmp` with `[b, 2048]` via `hc_up_mix` before MoE.
        {
            let mut st = HcPingPongState::primary();
            st.next_norm_down_done = true;
            let _ = launch_hc_mix(&ctx, &layer0.mlp_hc, s, b, &mut st)?;
        }

        // 12. `router_and_shared_gu` (* 40)
        let moe = &layer0.moe;
        let v18_pair = v18_moe_prelude_pair(&ctx, moe, b);
        let router_and_shared_gu_us = if let Some((v18_router, _)) = v18_pair {
            let x_pair = (s.x_in.device_ptr(), s.x_bf16_tmp.device_ptr());
            Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                launch_v18_router_shared_gu(&ctx, v18_router, moe, s, x_pair, b)
            })?)
        } else if let (
            DenseWeight::Bf16 { buf: rw_buf, .. },
            DenseWeight::Nvfp4 {
                w: wg,
                scales: sg,
                tensor_scale: tsg,
                n: gn,
                k: gk,
                ..
            },
            DenseWeight::Nvfp4 {
                w: wu,
                scales: su,
                tensor_scale: tsu,
                ..
            },
            Some(fused_v7_fn),
        ) = (
            &moe.router_gate,
            &moe.shared_gate_proj,
            &moe.shared_up_proj,
            k.fused_router_and_shared_gate_up_v7_sm120.as_ref(),
        ) {
            let grid_x_v9 = v9_router_shared_grid_x(*gn);
            Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                let mut p_rw = rw_buf.device_ptr();
                let mut pg = wg.device_ptr();
                let mut psg = sg.device_ptr();
                let mut tg = *tsg;
                let mut pu = wu.device_ptr();
                let mut psu = su.device_ptr();
                let mut tu = *tsu;
                let mut p_x_f32 = s.x_in.device_ptr();
                let mut p_x_fp16 = s.x_bf16_tmp.device_ptr();
                let mut p_rl = s.router_logits.device_ptr();
                let mut p_sh_mid = s.sh_gate.device_ptr();
                let mut n_sh = *gn;
                let mut k_arg = *gk;
                let mut b_arg = b;
                // SAFETY: Kernel arguments match `fused_router_and_shared_gate_up_v7_sm120` (14 args).
                unsafe {
                    let mut args: [*mut c_void; 14] = [
                        (&mut p_rw as *mut u64).cast(),
                        (&mut pg as *mut u64).cast(),
                        (&mut psg as *mut u64).cast(),
                        (&mut tg as *mut f32).cast(),
                        (&mut pu as *mut u64).cast(),
                        (&mut psu as *mut u64).cast(),
                        (&mut tu as *mut f32).cast(),
                        (&mut p_x_f32 as *mut u64).cast(),
                        (&mut p_x_fp16 as *mut u64).cast(),
                        (&mut p_rl as *mut u64).cast(),
                        (&mut p_sh_mid as *mut u64).cast(),
                        (&mut n_sh as *mut i32).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        fused_v7_fn,
                        (grid_x_v9, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )
                }
            })?)
        } else {
            None
        };

        let has_direct_b1 = k.moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120.is_some()
            && k.moe_nvfp4_down_reduce_b1_sm120.is_some();
        let has_direct_l2 = k.moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120.is_some()
            && k.moe_nvfp4_down_reduce_l2_batched_sm120.is_some();
        let has_grouped_fp16x = k.moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120.is_some()
            && (k.moe_nvfp4_down_reduce_l2_batched_sm120.is_some()
                || k.moe_nvfp4_down_reduce_grouped_sm120.is_some());
        let use_deterministic_down = should_use_deterministic_moe_down_reduce(
            ctx.use_sm120,
            b,
            k.moe_nvfp4_down_reduce_l2_batched_sm120.is_some(),
        );
        let moe_path = select_moe_decode_path(
            ctx.use_sm120,
            b,
            has_direct_b1,
            has_direct_l2,
            has_grouped_fp16x,
            true,
        );
        let v19_moe = v19_moe_fused_pair(
            &ctx,
            b,
            v18_pair.is_some(),
            v15_expert_major_active(&ctx, moe_path, b),
        );

        // 13. `top8_and_shared_down` (* 40). The V20 / V19 top-8 stores the shared expert into
        // `s.block_out` (allocated for `max_b` rows) and leaves valid expert-major groups for
        // the V19 `moe_down_reduce` timer below.
        let top8_and_shared_down_us = if let Some((top8, _, em)) = v19_moe {
            Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                launch_moe_pair_top8(&ctx, top8, moe, s, em, b)
            })?)
        } else if let Some((_, v18_top8)) = v18_pair {
            Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                launch_v18_top8_shared_down(&ctx, v18_top8, moe, s, s.sh_out.device_ptr(), b)
            })?)
        } else if let (
            DenseWeight::Nvfp4 {
                w: down_w,
                scales: down_sc,
                tensor_scale: down_ts,
                ..
            },
            DenseWeight::Bf16 { buf: gate_buf, .. },
            Some(fused_v7_fn),
        ) = (
            &moe.shared_down_proj,
            &moe.shared_gate_w,
            k.fused_top8_and_shared_down_v7_sm120.as_ref(),
        ) {
            let (fused_fn, (grid, block)) =
                k.top8_and_shared_down_launch(
                    fused_v7_fn,
                    ctx.v17_gate(),
                    ctx.use_sm120,
                    b,
                    ctx.sm_grid.top8_shared_down_grid_x,
                );
            Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                let mut p_rl = s.router_logits.device_ptr();
                let mut p_ids = s.topk_ids.device_ptr();
                let mut p_w = s.topk_weights.device_ptr();
                let mut p_du8 = down_w.device_ptr();
                let mut p_dsc = down_sc.device_ptr();
                let mut dts = *down_ts;
                let mut p_gw = gate_buf.device_ptr();
                let mut p_xin = s.x_in.device_ptr();
                let mut p_mid = s.sh_gate.device_ptr();
                let mut p_sho = s.sh_out.device_ptr();
                let mut b_arg = b;
                // SAFETY: Kernel arguments match `fused_top8_and_shared_down_v7_sm120` and its
                // V17 variant (11 args).
                unsafe {
                    let mut args: [*mut c_void; 11] = [
                        (&mut p_rl as *mut u64).cast(),
                        (&mut p_ids as *mut u64).cast(),
                        (&mut p_w as *mut u64).cast(),
                        (&mut p_du8 as *mut u64).cast(),
                        (&mut p_dsc as *mut u64).cast(),
                        (&mut dts as *mut f32).cast(),
                        (&mut p_gw as *mut u64).cast(),
                        (&mut p_xin as *mut u64).cast(),
                        (&mut p_mid as *mut u64).cast(),
                        (&mut p_sho as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        fused_fn,
                        grid,
                        block,
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )
                }
            })?)
        } else {
            None
        };

        // 14 & 15. `moe_gate_up` (* 40) & `moe_down_reduce` (* 40) using actual `select_moe_decode_path(b)`!

        let (moe_gate_up_us, moe_down_reduce_us) = match moe_path {
            MoeDecodePath::DirectStreamingB1 | MoeDecodePath::DirectL2Batched => {
                let (gu_fn, dn_fn) = if moe_path == MoeDecodePath::DirectL2Batched {
                    (
                        k.moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120
                            .as_ref()
                            .expect("verified by select_moe_decode_path"),
                        k.moe_nvfp4_down_reduce_l2_batched_sm120
                            .as_ref()
                            .expect("verified by select_moe_decode_path"),
                    )
                } else {
                    (
                        k.moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120
                            .as_ref()
                            .expect("verified by select_moe_decode_path"),
                        k.moe_nvfp4_down_reduce_b1_sm120
                            .as_ref()
                            .expect("verified by select_moe_decode_path"),
                    )
                };
                let gu_us = if let Some((_, _, em)) = v19_moe {
                    time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                        launch_v19_moe_gate_up_profile_parity(
                            &ctx,
                            b,
                            [
                                moe.gate_u8.device_ptr(),
                                moe.gate_sc.device_ptr(),
                                moe.gate_ts.device_ptr(),
                                moe.up_u8.device_ptr(),
                                moe.up_sc.device_ptr(),
                                moe.up_ts.device_ptr(),
                            ],
                            (s.x_bf16_tmp.device_ptr(), s.moe_mid.device_ptr()),
                            em,
                        )
                    })?
                } else {
                    time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                        let mut p_gu8 = moe.gate_u8.device_ptr();
                        let mut p_gsc = moe.gate_sc.device_ptr();
                        let mut p_gts = moe.gate_ts.device_ptr();
                        let mut p_uu8 = moe.up_u8.device_ptr();
                        let mut p_usc = moe.up_sc.device_ptr();
                        let mut p_uts = moe.up_ts.device_ptr();
                        let mut p_ids = s.topk_ids.device_ptr();
                        let mut p_x_fp16 = s.x_bf16_tmp.device_ptr();
                        let mut p_mid = s.moe_mid.device_ptr();
                        // SAFETY: Kernel arguments match `moe_nvfp4_gate_up_swiglu_fp16x_*_sm120` (9 args).
                        unsafe {
                            let mut args: [*mut c_void; 9] = [
                                (&mut p_gu8 as *mut u64).cast(),
                                (&mut p_gsc as *mut u64).cast(),
                                (&mut p_gts as *mut u64).cast(),
                                (&mut p_uu8 as *mut u64).cast(),
                                (&mut p_usc as *mut u64).cast(),
                                (&mut p_uts as *mut u64).cast(),
                                (&mut p_ids as *mut u64).cast(),
                                (&mut p_x_fp16 as *mut u64).cast(),
                                (&mut p_mid as *mut u64).cast(),
                            ];
                            launch_pdl_if_supported(
                                gu_fn,
                                (128, 8, b as u32),
                                (128, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args,
                            )
                        }
                    })?
                };
                let dn_us = if let Some((_, v19_down, em)) = v19_moe {
                    time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                        launch_v19_moe_down_atomic(
                            &ctx,
                            v19_down,
                            [
                                moe.down_u8.device_ptr(),
                                moe.down_sc.device_ptr(),
                                moe.down_ts.device_ptr(),
                            ],
                            (s.topk_weights.device_ptr(), s.moe_mid.device_ptr()),
                            em,
                            s.block_out.device_ptr(),
                            b,
                        )
                    })?
                } else {
                    time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                    let mut p_du8 = moe.down_u8.device_ptr();
                    let mut p_dsc = moe.down_sc.device_ptr();
                    let mut p_dts = moe.down_ts.device_ptr();
                    let mut p_ids = s.topk_ids.device_ptr();
                    let mut p_w = s.topk_weights.device_ptr();
                    let mut p_mid = s.moe_mid.device_ptr();
                    let mut p_sho = s.sh_out.device_ptr();
                    let mut p_shg = 0u64;
                    let mut p_out = s.block_out.device_ptr();
                    // SAFETY: Kernel arguments match `moe_nvfp4_down_reduce_*_sm120` (9 args).
                    unsafe {
                        let mut args: [*mut c_void; 9] = [
                            (&mut p_du8 as *mut u64).cast(),
                            (&mut p_dsc as *mut u64).cast(),
                            (&mut p_dts as *mut u64).cast(),
                            (&mut p_ids as *mut u64).cast(),
                            (&mut p_w as *mut u64).cast(),
                            (&mut p_mid as *mut u64).cast(),
                            (&mut p_sho as *mut u64).cast(),
                            (&mut p_shg as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                        ];
                        launch_pdl_if_supported(
                            dn_fn,
                            (512, b as u32, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )
                    }
                })?
                };
                (Some(gu_us), Some(dn_us))
            }
            MoeDecodePath::GroupedFp16x => {
                let gu_grp_fn = k
                    .moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120
                    .as_ref()
                    .expect("verified by select_moe_decode_path");
                let max_active = moe_max_active_experts(b);
                let gu_us = time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                    let mut p_ids = s.topk_ids.device_ptr();
                    let mut p_cnt = s.expert_counts.device_ptr();
                    let mut p_off = s.expert_offsets.device_ptr();
                    let mut p_srt = s.sorted_tok_slot.device_ptr();
                    let mut p_act = s.active_experts.device_ptr();
                    let mut b_arg = b;
                    // SAFETY: Kernel arguments match `moe_group_experts[_sm120]` (6 args).
                    unsafe {
                        let mut args: [*mut c_void; 6] = [
                            (&mut p_ids as *mut u64).cast(),
                            (&mut p_cnt as *mut u64).cast(),
                            (&mut p_off as *mut u64).cast(),
                            (&mut p_srt as *mut u64).cast(),
                            (&mut p_act as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        if let Some(ref fast_grp) = k.moe_group_experts_sm120 {
                            launch_pdl_if_supported(
                                fast_grp,
                                (1, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args,
                            )?;
                        } else {
                            k.moe_group_experts.launch(
                                (1, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut args,
                            )?;
                        }
                    }
                    let mut p_gu8 = moe.gate_u8.device_ptr();
                    let mut p_gsc = moe.gate_sc.device_ptr();
                    let mut p_gts = moe.gate_ts.device_ptr();
                    let mut p_uu8 = moe.up_u8.device_ptr();
                    let mut p_usc = moe.up_sc.device_ptr();
                    let mut p_uts = moe.up_ts.device_ptr();
                    let mut p_x_fp16 = s.x_bf16_tmp.device_ptr();
                    let mut p_mid = s.moe_mid.device_ptr();
                    // SAFETY: Kernel arguments match `moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120` (12 args).
                    unsafe {
                        let mut args: [*mut c_void; 12] = [
                            (&mut p_gu8 as *mut u64).cast(),
                            (&mut p_gsc as *mut u64).cast(),
                            (&mut p_gts as *mut u64).cast(),
                            (&mut p_uu8 as *mut u64).cast(),
                            (&mut p_usc as *mut u64).cast(),
                            (&mut p_uts as *mut u64).cast(),
                            (&mut p_cnt as *mut u64).cast(),
                            (&mut p_off as *mut u64).cast(),
                            (&mut p_srt as *mut u64).cast(),
                            (&mut p_act as *mut u64).cast(),
                            (&mut p_x_fp16 as *mut u64).cast(),
                            (&mut p_mid as *mut u64).cast(),
                        ];
                        launch_pdl_if_supported(
                            gu_grp_fn,
                            (128, max_active, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )
                    }
                })?;
                let dn_us = if use_deterministic_down
                    && let Some(det_down_fn) = k.moe_nvfp4_down_reduce_l2_batched_sm120.as_ref()
                {
                    time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                        let mut p_du8 = moe.down_u8.device_ptr();
                        let mut p_dsc = moe.down_sc.device_ptr();
                        let mut p_dts = moe.down_ts.device_ptr();
                        let mut p_ids = s.topk_ids.device_ptr();
                        let mut p_w = s.topk_weights.device_ptr();
                        let mut p_mid = s.moe_mid.device_ptr();
                        let mut p_sho = s.sh_out.device_ptr();
                        let mut p_shg = 0u64;
                        let mut p_out = s.block_out.device_ptr();
                        // SAFETY: Kernel arguments match `moe_nvfp4_down_reduce_l2_batched_sm120` (9 args).
                        unsafe {
                            let mut args: [*mut c_void; 9] = [
                                (&mut p_du8 as *mut u64).cast(),
                                (&mut p_dsc as *mut u64).cast(),
                                (&mut p_dts as *mut u64).cast(),
                                (&mut p_ids as *mut u64).cast(),
                                (&mut p_w as *mut u64).cast(),
                                (&mut p_mid as *mut u64).cast(),
                                (&mut p_sho as *mut u64).cast(),
                                (&mut p_shg as *mut u64).cast(),
                                (&mut p_out as *mut u64).cast(),
                            ];
                            launch_pdl_if_supported(
                                det_down_fn,
                                (512, b as u32, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args,
                            )
                        }
                    })?
                } else {
                    let dn_grp_fn = k
                        .moe_nvfp4_down_reduce_grouped_sm120
                        .as_ref()
                        .expect("verified by select_moe_decode_path");
                    time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                        let mut p_du8 = moe.down_u8.device_ptr();
                        let mut p_dsc = moe.down_sc.device_ptr();
                        let mut p_dts = moe.down_ts.device_ptr();
                        let mut p_cnt = s.expert_counts.device_ptr();
                        let mut p_off = s.expert_offsets.device_ptr();
                        let mut p_srt = s.sorted_tok_slot.device_ptr();
                        let mut p_act = s.active_experts.device_ptr();
                        let mut p_w = s.topk_weights.device_ptr();
                        let mut p_mid = s.moe_mid.device_ptr();
                        let mut p_out = s.block_out.device_ptr();
                        // SAFETY: Kernel arguments match `moe_nvfp4_down_reduce_grouped_sm120` (10 args).
                        unsafe {
                            let mut args: [*mut c_void; 10] = [
                                (&mut p_du8 as *mut u64).cast(),
                                (&mut p_dsc as *mut u64).cast(),
                                (&mut p_dts as *mut u64).cast(),
                                (&mut p_cnt as *mut u64).cast(),
                                (&mut p_off as *mut u64).cast(),
                                (&mut p_srt as *mut u64).cast(),
                                (&mut p_act as *mut u64).cast(),
                                (&mut p_w as *mut u64).cast(),
                                (&mut p_mid as *mut u64).cast(),
                                (&mut p_out as *mut u64).cast(),
                            ];
                            launch_pdl_if_supported(
                                dn_grp_fn,
                                (512, max_active, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args,
                            )
                        }
                    })?
                };
                (Some(gu_us), Some(dn_us))
            }
            MoeDecodePath::GroupedPrefill => (None, None),
        };

        // 16. `lm_head_topk_greedy` (K=1), `lm_head_topk_stoch` (K=32), `topk_reduce`, `stochastic_verify`
        let use_fused_topk = self.can_use_fused_nvfp4_lmhead_topk();
        let (
            lm_head_topk_greedy_us,
            topk_reduce_greedy_us,
            lm_head_topk_stoch_us,
            topk_reduce_stoch_us,
            stochastic_verify_us,
        ) = if use_fused_topk {
            let x_pair = (s.x_in.device_ptr(), Some(s.x_bf16_tmp.device_ptr()));
            let reduce_out = (
                s.target_topk_ids.device_ptr(),
                s.target_topk_probs.device_ptr(),
                s.target_topk_lens.device_ptr(),
                0u64,
            );
            let g_lm = time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                let _ = dispatch_fused_lmhead_topk(&ctx, &self.lm_head, s, x_pair, b, 1)?;
                Ok(())
            })?;
            let g_red = time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                dispatch_topk_softmax_filter_reduce(
                    &ctx,
                    s,
                    ctx.sm_grid.full_lmhead_partials,
                    1,
                    0,
                    reduce_out,
                    b,
                )
            })?;
            let s_lm = time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                let _ = dispatch_fused_lmhead_topk(
                    &ctx,
                    &self.lm_head,
                    s,
                    x_pair,
                    b,
                    LMHEAD_TOPK_MAX_K as i32,
                )?;
                Ok(())
            })?;
            let s_red = time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                dispatch_topk_softmax_filter_reduce(
                    &ctx,
                    s,
                    ctx.sm_grid.full_lmhead_partials,
                    LMHEAD_TOPK_MAX_K as i32,
                    0,
                    reduce_out,
                    b,
                )
            })?;
            let s_ver = time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                dispatch_gpu_mtp_stochastic_verify(&ctx, s, b - 1, true)
            })?;
            (
                Some(g_lm),
                Some(g_red),
                Some(s_lm),
                Some(s_red),
                Some(s_ver),
            )
        } else {
            (None, None, None, None, None)
        };

        // 17. `gdn_replay_all30` (`adv = 1`)
        let gdn_replay_all30_us = if let (Some(bank), Some(replay_fn)) =
            (self.ckpt_bank.as_ref(), k.gdn_replay_all30_sm120.as_ref())
        {
            let ssm_live_ptr = self.ssm_pool_ptr_for_bank(0);
            let ssm_alt_ptr = self.ssm_pool_ptr_for_bank(1);
            let num_lin = bank.num_linear_layers as u32;
            Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                let mut p_in = ssm_live_ptr;
                let mut p_out = ssm_alt_ptr;
                let mut p_kv = bank.replay_kv_pool.device_ptr();
                let mut p_gb = bank.replay_gb_pool.device_ptr();
                let mut max_steps = MAX_VERIFY_DRAFTS as i32;
                let mut adv_arg = 1i32;
                // SAFETY: Kernel arguments match `gdn_replay_all30_sm120` (6 args).
                unsafe {
                    let mut args: [*mut c_void; 6] = [
                        (&mut p_in as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut p_kv as *mut u64).cast(),
                        (&mut p_gb as *mut u64).cast(),
                        (&mut max_steps as *mut i32).cast(),
                        (&mut adv_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        replay_fn,
                        (32, 16, num_lin),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )
                }
            })?)
        } else {
            None
        };

        let full_attn_dec_plus_red_us = match (full_attn_decode_us, splitkv_reduce_us) {
            (Some(d), Some(r)) => Some(((d + r) * 100.0).round() / 100.0),
            _ => None,
        };

        let mut est_body_us = hc_up_mix_us * hc_up_mix_n as f64
            + full_attn_o_proj_us * 10.0
            + hc_down_us * hc_down_n as f64;
        for (opt_u, mult) in [
            (hc_down_up_mix_us, hc_down_up_mix_n as f64),
            (gdn_in_proj_4way_conv_us, 30.0),
            (gdn_verify_pingpong_us, 30.0),
            (gdn_rmsnorm_silu_gate_us, 30.0),
            (gdn_out_proj_us, 30.0),
            (full_attn_qkv_3way_us, 10.0),
            (full_attn_prep_mrope_kv_us, 10.0),
            (full_attn_dec_plus_red_us, 10.0),
            (hc_inject_rmsnorm_us, 80.0),
            (router_and_shared_gu_us, 40.0),
            (top8_and_shared_down_us, 40.0),
            (moe_gate_up_us, 40.0),
            (moe_down_reduce_us, 40.0),
        ] {
            if let Some(u) = opt_u {
                est_body_us += u * mult;
            }
        }
        let est_greedy_us = ((est_body_us
            + lm_head_topk_greedy_us.unwrap_or(0.0)
            + topk_reduce_greedy_us.unwrap_or(0.0)
            + stochastic_verify_us.unwrap_or(0.0))
            * 100.0)
            .round()
            / 100.0;
        let est_stoch_us = ((est_body_us
            + lm_head_topk_stoch_us.unwrap_or(0.0)
            + topk_reduce_stoch_us.unwrap_or(0.0)
            + stochastic_verify_us.unwrap_or(0.0))
            * 100.0)
            .round()
            / 100.0;

        Ok(serde_json::json!({
            "batch_size": b,
            "moe_decode_path": format!("{moe_path:?}"),
            "hc_up_mix": comp_entry(hc_up_mix_us, hc_up_mix_n),
            "gdn_in_proj_4way_conv": opt_comp_entry(gdn_in_proj_4way_conv_us, 30),
            "gdn_verify_pingpong": opt_comp_entry(gdn_verify_pingpong_us, 30),
            "gdn_rmsnorm_silu_gate": opt_comp_entry(gdn_rmsnorm_silu_gate_us, 30),
            "gdn_out_proj": opt_comp_entry(gdn_out_proj_us, 30),
            "full_attn_qkv_3way": opt_comp_entry(full_attn_qkv_3way_us, 10),
            "full_attn_prep_mrope_kv": opt_comp_entry(full_attn_prep_mrope_kv_us, 10),
            "full_attn_decode_fp8_batched": opt_comp_entry(full_attn_decode_us, 10),
            "full_attn_splitkv_reduce": opt_comp_entry(splitkv_reduce_us, 10),
            "full_attn_decode_fp8_batched_plus_reduce": opt_comp_entry(full_attn_dec_plus_red_us, 10),
            "full_attn_o_proj": comp_entry(full_attn_o_proj_us, 10),
            "hc_inject_rmsnorm": opt_comp_entry(hc_inject_rmsnorm_us, 80),
            "hc_down": comp_entry(hc_down_us, hc_down_n),
            "hc_down_up_mix": opt_comp_entry(hc_down_up_mix_us, hc_down_up_mix_n),
            "router_and_shared_gu": opt_comp_entry(router_and_shared_gu_us, 40),
            "top8_and_shared_down": opt_comp_entry(top8_and_shared_down_us, 40),
            "moe_gate_up": opt_comp_entry(moe_gate_up_us, 40),
            "moe_down_reduce": opt_comp_entry(moe_down_reduce_us, 40),
            "lm_head_topk_greedy": opt_comp_entry(lm_head_topk_greedy_us, 1),
            "topk_reduce_greedy": opt_comp_entry(topk_reduce_greedy_us, 1),
            "lm_head_topk_stoch": opt_comp_entry(lm_head_topk_stoch_us, 1),
            "topk_reduce_stoch": opt_comp_entry(topk_reduce_stoch_us, 1),
            "stochastic_verify": opt_comp_entry(stochastic_verify_us, 1),
            "gdn_replay_all30": opt_comp_entry(gdn_replay_all30_us, 1),
            "estimated_sum_greedy_us": est_greedy_us,
            "estimated_sum_stoch_us": est_stoch_us,
        }))
    }
}
