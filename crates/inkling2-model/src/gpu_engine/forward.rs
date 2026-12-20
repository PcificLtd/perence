use inkling2_weights::TensorSlot;

use super::cuda::{kp, DenseW};
use super::layout::{
    self, ScratchLayout, SconvKindIdx, GLOBAL_SPLITK, HIDDEN, KV_DIM, MAX_PAGES, MAX_ROWS,
    NUM_HEADS, Q_DIM, REL_DIM, VOCAB,
};
use super::{DecodeOutput, DecodeRequest, GpuEngineError, GpuResult, InklingGpuEngine, PrefillRequest};

pub(super) struct ForwardReq<'a> {
    pub is_prefill: bool,
    pub last_row_logits_only: bool,
    pub batch: usize,
    pub tokens_per_seq: usize,
    pub slot_base: usize,
    pub image_features: &'a [(usize, Vec<f32>)],
}

#[derive(Debug, Clone, Copy)]
pub(super) struct GemvReq {
    pub w: u64,
    pub x: u64,
    pub y: u64,
    pub n: i32,
    pub k: i32,
}

#[derive(Debug, Clone, Copy)]
struct Nvfp4Req {
    dense: DenseW,
    x: u64,
    y: u64,
    n: i32,
    k: i32,
}

#[derive(Debug, Clone, Copy)]
struct DenseReq {
    slot: TensorSlot,
    x: u64,
    y: u64,
    n: i32,
    k: i32,
    rows: usize,
    is_prefill: bool,
}

#[derive(Debug, Clone, Copy)]
struct SconvResidReq {
    kind: SconvKindIdx,
    x: u64,
    w_ptr: u64,
    out_ptr: u64,
    partial: u64,
    visit_idx: usize,
    slot_base: usize,
    is_prefill: bool,
    b: usize,
    t: usize,
}

impl InklingGpuEngine {

    pub(super) fn prefill_chunk_cuda(&mut self, req: &PrefillRequest) -> GpuResult<Vec<Vec<f32>>> {
        self.drafter_cache_valid = false;
        let slot = req.slot;
        let start_pos = self.seq_len(slot);
        let end_pos = start_pos + req.tokens.len();
        if end_pos > self.config.model.model_max_length {
            return Err(GpuEngineError::InvalidArgument(format!(
                "prefill end position {end_pos} exceeds model max length {}",
                self.config.model.model_max_length
            )));
        }
        self.ensure_pages(slot, end_pos)?;
        self.upload_tokens(&req.tokens)?;
        let positions: Vec<i32> = (start_pos..end_pos).map(|v| v as i32).collect();
        self.upload_i32s(self.layout().pos, &positions)?;
        self.upload_i32s(self.layout().pos_cur, &positions)?;
        let freql = ForwardReq {
            is_prefill: true,
            last_row_logits_only: true,
            batch: 1,
            tokens_per_seq: req.tokens.len(),
            slot_base: slot,
            image_features: &req.image_features,
        };
        self.launch_full_forward(&freql)?;
        let backend = self.backend()?;
        backend.synchronize()?;
        let vocab = self.config.model.unpadded_vocab_size;
        let last = self.read_f32s_at(self.logits_ptr(0), vocab)?;
        self.tracker
            .record_launch("inkling_flash_prefill_sink_rel", req.tokens.len() as u64);
        self.seq_lens.insert(slot, end_pos);
        Ok(vec![last])
    }

    pub(super) fn decode_step_cuda(&mut self, req: &DecodeRequest) -> GpuResult<DecodeOutput> {
        self.drafter_cache_valid = false;
        let b = req.slots.len();
        let vocab = self.config.model.unpadded_vocab_size;
        let dense = req.slots.iter().enumerate().all(|(i, &s)| s == i);
        let lens: Vec<usize> = req
            .slots
            .iter()
            .map(|&s| self.seq_len(s) + 1)
            .collect();
        let homogeneous = lens.iter().all(|&l| l == lens[0]);
        let batched = dense && (homogeneous || b == 1);
        if batched {
            for (i, &slot) in req.slots.iter().enumerate() {
                self.ensure_pages(slot, lens[i])?;
            }
            self.upload_tokens(&req.tokens)?;
            let lens_i32: Vec<i32> = lens.iter().map(|&v| v as i32).collect();
            self.upload_i32s(self.layout().pos, &lens_i32)?;
            let pos_i32: Vec<i32> = lens.iter().map(|&v| (v - 1) as i32).collect();
            self.upload_i32s(self.layout().pos_cur, &pos_i32)?;
            self.backend()?.make_current()?;
            let graphed = self.graphs.contains_key(&b);
            if graphed && b <= 8 {
                let prev = self
                    .backend()?
                    .set_stream_override(self.decode_stream());
                let res = {
                    let graph = self.graphs.get(&b).expect("checked above");
                    let backend = self.backend()?;
                    graph.launch_on(backend)
                };
                self.backend()?.set_stream_override(prev);
                res?;
                self.backend()?.synchronize()?;
                qwen4_kernels::backend::global_kernel_coverage().record_decode_step(true);
            } else {
                let freql = ForwardReq {
                    is_prefill: false,
                    last_row_logits_only: false,
                    batch: b,
                    tokens_per_seq: 1,
                    slot_base: 0,
                    image_features: &[],
                };
                self.launch_full_forward(&freql)?;
                self.backend()?.synchronize()?;
                qwen4_kernels::backend::global_kernel_coverage().record_decode_step_with_reason(
                    false,
                    qwen4_kernels::backend::GRAPH_BREAK_EAGER_FALLBACK,
                );
            }
            let logits = self.read_f32s_at(self.logits_ptr(0), b * vocab)?;
            let next = self.read_argmax(b)?;
            for &slot in &req.slots {
                *self.seq_lens.entry(slot).or_insert(0) += 1;
            }
            return Ok(DecodeOutput {
                next_tokens: next,
                logits: logits.chunks(vocab).map(|c| c.to_vec()).collect(),
            });
        }
        let mut logits_all = Vec::with_capacity(b);
        let mut next = Vec::with_capacity(b);
        for (i, &slot) in req.slots.iter().enumerate() {
            let len = lens[i];
            self.ensure_pages(slot, len)?;
            self.upload_tokens(&req.tokens[i..i + 1])?;
            self.upload_i32s(self.layout().pos, &[len as i32])?;
            self.upload_i32s(self.layout().pos_cur, &[(len - 1) as i32])?;
            let freql = ForwardReq {
                is_prefill: false,
                last_row_logits_only: false,
                batch: 1,
                tokens_per_seq: 1,
                slot_base: slot,
                image_features: &[],
            };
            self.launch_full_forward(&freql)?;
            self.backend()?.synchronize()?;
            let logits = self.read_f32s_at(self.logits_ptr(0), vocab)?;
            next.push(cpu_argmax(&logits) as u32);
            self.seq_lens.insert(slot, len);
            logits_all.push(logits);
        }
        Ok(DecodeOutput {
            next_tokens: next,
            logits: logits_all,
        })
    }

    fn read_argmax(&self, b: usize) -> GpuResult<Vec<u32>> {
        let layout = self.layout();
        let vals = self.read_i32s_at(self.scratch_ptr(layout.argmax_out), b)?;
        Ok(vals
            .into_iter()
            .map(|v| if v < 0 { 0 } else { v as u32 })
            .collect())
    }

    pub(super) fn target_forward_single(&mut self, slot: usize, token: u32) -> GpuResult<u32> {
        let out = self.decode_step_cuda(&DecodeRequest {
            slots: vec![slot],
            tokens: vec![token],
        })?;
        Ok(out.next_tokens.first().copied().unwrap_or(0))
    }

    pub(super) fn f32_to_bf16_launch(
        &self,
        stream: *mut std::ffi::c_void,
        in_ptr: u64,
        out_ptr: u64,
        n: usize,
    ) -> GpuResult<()> {
        if n == 0 {
            return Ok(());
        }
        let mut p_in = in_ptr;
        let mut p_out = out_ptr;
        let mut nn = n as i32;
        let blocks = ((n.div_ceil(4)).div_ceil(256)).max(1) as u32;
        unsafe {
            let mut args = [kp(&mut p_in), kp(&mut p_out), kp(&mut nn)];
            self.launch(
                "inkling_f32_to_bf16",
                (blocks, 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
        }
        Ok(())
    }

    fn gemv_bf16_once(
        &self,
        stream: *mut std::ffi::c_void,
        req: &GemvReq,
        m: i32,
    ) -> GpuResult<()> {
        let (mut wb, mut xb, mut yb) = (req.w, req.x, req.y);
        let (mut nb, mut kb, mut mb) = (req.n, req.k, m);
        unsafe {
            let mut args = [
                kp(&mut wb),
                kp(&mut xb),
                kp(&mut yb),
                kp(&mut nb),
                kp(&mut kb),
                kp(&mut mb),
            ];
            self.launch(
                "inkling_gemv_bf16",
                ((req.n as u32).div_ceil(8).max(1), 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
        }
        Ok(())
    }

    pub(super) fn gemv_bf16_chunked(
        &self,
        stream: *mut std::ffi::c_void,
        req: &GemvReq,
        rows: usize,
    ) -> GpuResult<()> {
        let mut done = 0usize;
        while done < rows {
            let mb = (rows - done).min(8);
            let sub = GemvReq {
                w: req.w,
                x: req.x + (done * req.k as usize * 2) as u64,
                y: req.y + (done * req.n as usize * 4) as u64,
                n: req.n,
                k: req.k,
            };
            self.gemv_bf16_once(stream, &sub, mb as i32)?;
            done += mb;
        }
        Ok(())
    }

    fn gemv_nvfp4_once(
        &self,
        stream: *mut std::ffi::c_void,
        req: &Nvfp4Req,
        m: i32,
    ) -> GpuResult<()> {
        let (mut wb, mut sb, mut xb, mut yb) =
            (req.dense.ptr, req.dense.scale_ptr, req.x, req.y);
        let mut ts = req.dense.tensor_scale;
        let (mut nb, mut kb, mut mb) = (req.n, req.k, m);
        unsafe {
            let mut args = [
                kp(&mut wb),
                kp(&mut sb),
                kp(&mut ts),
                kp(&mut xb),
                kp(&mut yb),
                kp(&mut nb),
                kp(&mut kb),
                kp(&mut mb),
            ];
            self.launch(
                "inkling_gemv_nvfp4_w4a16",
                ((req.n as u32).div_ceil(8).max(1), 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
        }
        Ok(())
    }

    fn gemv_nvfp4_chunked(
        &self,
        stream: *mut std::ffi::c_void,
        req: &Nvfp4Req,
        rows: usize,
    ) -> GpuResult<()> {
        let mut done = 0usize;
        while done < rows {
            let mb = (rows - done).min(8);
            let sub = Nvfp4Req {
                dense: req.dense,
                x: req.x + (done * req.k as usize * 2) as u64,
                y: req.y + (done * req.n as usize * 4) as u64,
                n: req.n,
                k: req.k,
            };
            self.gemv_nvfp4_once(stream, &sub, mb as i32)?;
            done += mb;
        }
        Ok(())
    }

    fn bf16_to_f32_identity(
        &self,
        stream: *mut std::ffi::c_void,
        x_bf16: u64,
        y_f32: u64,
        rows: usize,
    ) -> GpuResult<()> {
        let w = self.scratch_ptr(self.layout().identity2304);
        self.launch_bf16_gemm_or_gemv(
            stream,
            &GemvReq { w, x: x_bf16, y: y_f32, n: HIDDEN as i32, k: HIDDEN as i32 },
            rows,
        )
    }

    fn try_launch_dense_fp4xfp4(
        &self,
        stream: *mut std::ffi::c_void,
        w: &DenseW,
        req: &DenseReq,
    ) -> GpuResult<bool> {
        let Some(lt) = &self.cublaslt else {
            return Ok(false);
        };
        if w.ptr == 0
            || w.scale_swizzled_ptr == 0
            || !w.tensor_scale.is_finite()
            || w.tensor_scale == 0.0
        {
            return Ok(false);
        }
        let (n, k) = (req.n, req.k);
        if k <= 0 || k % 16 != 0 {
            return Ok(false);
        }
        let chunks = layout::fp4_gemm_chunks(req.rows);
        if chunks.is_empty()
            || chunks
                .iter()
                .any(|c| !super::cublaslt::fp4_gemm_eligible(c.rows as i32, n, k))
        {
            return Ok(false);
        }
        let layout = self.layout();
        let packed = self.scratch_ptr(layout.act_fp4_packed);
        let scales = self.scratch_ptr(layout.act_fp4_scales);
        let global_out = self.scratch_ptr(layout.act_fp4_global);
        if packed == 0 || scales == 0 {
            return Ok(false);
        }
        let alpha = w.tensor_scale * layout::NVFP4_ACT_GLOBAL_SCALE;
        for chunk in &chunks {
            let scales_bytes = layout::fp4_act_scales_bytes_for(chunk.rows, k as usize);
            {
                let backend = self.backend()?;
                unsafe { backend.memset_zero_raw_async(scales, scales_bytes, stream)? };
            }
            let x_chunk = req.x + (chunk.offset * k as usize * 2) as u64;
            let (mut xb, mut pb, mut sb, mut gb) = (x_chunk, packed, scales, global_out);
            let mut inv = layout::NVFP4_ACT_INV_GLOBAL_SCALE;
            let (mut mb, mut kb) = (chunk.rows as i32, k);
            let threads = chunk.rows * (k as usize / 16);
            let blocks = threads.div_ceil(256).max(1) as u32;
            unsafe {
                let mut args = [
                    kp(&mut xb),
                    kp(&mut pb),
                    kp(&mut sb),
                    kp(&mut gb),
                    kp(&mut inv),
                    kp(&mut mb),
                    kp(&mut kb),
                ];
                self.launch(
                    "inkling_quantize_bf16_to_nvfp4_swizzled",
                    (blocks, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
            let y_chunk = req.y + (chunk.offset * n as usize * 4) as u64;
            if !matches!(
                lt.gemm_nvfp4_nt_f32(
                    stream,
                    packed,
                    scales,
                    w.ptr,
                    w.scale_swizzled_ptr,
                    alpha,
                    y_chunk,
                    chunk.rows as i32,
                    n,
                    k,
                ),
                Ok(true)
            ) {
                return Ok(false);
            }
        }
        let tail = layout::fp4_gemm_tail_rows(req.rows);
        if tail > 0 {
            let done = req.rows - tail;
            self.gemv_nvfp4_chunked(
                stream,
                &Nvfp4Req {
                    dense: *w,
                    x: req.x + (done * k as usize * 2) as u64,
                    y: req.y + (done * n as usize * 4) as u64,
                    n,
                    k,
                },
                tail,
            )?;
        }
        Ok(true)
    }

    fn launch_dense(
        &self,
        stream: *mut std::ffi::c_void,
        req: &DenseReq,
    ) -> GpuResult<()> {
        let w = self.dense_w(req.slot)?;
        let (n, k, rows) = (req.n, req.k, req.rows);
        match layout::dense_path_for(self.config.model.quant_mode, rows, req.is_prefill) {
            layout::DensePath::Nvfp4Gemv => self.gemv_nvfp4_chunked(
                stream,
                &Nvfp4Req { dense: w, x: req.x, y: req.y, n, k },
                rows,
            ),
            layout::DensePath::Bf16Gemv | layout::DensePath::Bf16TensorCore => self
                .launch_bf16_gemm_or_gemv(
                    stream,
                    &GemvReq { w: w.ptr, x: req.x, y: req.y, n, k },
                    rows,
                ),
            layout::DensePath::Nvfp4TensorCore => {
                if self.try_launch_dense_fp4xfp4(stream, &w, req)? {
                    return Ok(());
                }
                let out = self.scratch_ptr(self.layout().dequant_bf16);
                let (mut wb, mut sb) = (w.ptr, w.scale_ptr);
                let mut ts = w.tensor_scale;
                let (mut nb, mut kb) = (n, k);
                let chunks = (n as usize * (k as usize / 32)).max(1);
                let blocks = chunks.div_ceil(256).min(4096) as u32;
                let mut ob = out;
                unsafe {
                    let mut args = [
                        kp(&mut wb),
                        kp(&mut sb),
                        kp(&mut ts),
                        kp(&mut ob),
                        kp(&mut nb),
                        kp(&mut kb),
                    ];
                    self.launch(
                        "inkling_dequant_nvfp4_to_bf16",
                        (blocks, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
                self.launch_bf16_gemm_or_gemv(
                    stream,
                    &GemvReq { w: out, x: req.x, y: req.y, n, k },
                    rows,
                )
            }
        }
    }

    fn launch_sconv_resid(
        &self,
        stream: *mut std::ffi::c_void,
        req: &SconvResidReq,
    ) -> GpuResult<()> {
        let state = self.sconv_ptr(req.visit_idx, req.kind, req.slot_base);
        let (mut px, mut pw, mut pst, mut po, mut pp) =
            (req.x, req.w_ptr, state, req.out_ptr, req.partial);
        let mut cc = HIDDEN as i32;
        let mut bb = req.b as i32;
        let grid_x = (HIDDEN.div_ceil(256)) as u32;
        unsafe {
            if req.partial == 0 {
                if req.is_prefill {
                    let mut tt = req.t as i32;
                    let mut args = [
                        kp(&mut px),
                        kp(&mut pw),
                        kp(&mut pst),
                        kp(&mut po),
                        kp(&mut cc),
                        kp(&mut tt),
                        kp(&mut bb),
                    ];
                    self.launch(
                        "inkling_sconv4_static_prefill",
                        (grid_x, req.b as u32, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                } else {
                    let mut args = [
                        kp(&mut px),
                        kp(&mut pw),
                        kp(&mut pst),
                        kp(&mut po),
                        kp(&mut cc),
                        kp(&mut bb),
                    ];
                    self.launch(
                        "inkling_sconv4_static_decode",
                        (grid_x, req.b as u32, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            } else if req.is_prefill {
                let mut tt = req.t as i32;
                let mut args = [
                    kp(&mut px),
                    kp(&mut pw),
                    kp(&mut pst),
                    kp(&mut po),
                    kp(&mut pp),
                    kp(&mut cc),
                    kp(&mut tt),
                    kp(&mut bb),
                ];
                self.launch(
                    "inkling_sconv4_static_prefill_resid",
                    (grid_x, req.b as u32, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            } else {
                let mut args = [
                    kp(&mut px),
                    kp(&mut pw),
                    kp(&mut pst),
                    kp(&mut po),
                    kp(&mut pp),
                    kp(&mut cc),
                    kp(&mut bb),
                ];
                self.launch(
                    "inkling_sconv4_static_decode_resid",
                    (grid_x, req.b as u32, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }
    fn grouped_moe(
        &mut self,
        stream: *mut std::ffi::c_void,
        is_mxfp8: bool,
        layer: usize,
        mlp_in: u64,
        rows: usize,
    ) -> GpuResult<()> {
        let layout = self.layout();
        let ids_ptr = self.scratch_ptr(layout.router_ids);
        let ws_ptr = self.scratch_ptr(layout.router_weights);
        self.backend()?.synchronize()?;
        let ids = self.read_i32s_at(ids_ptr, rows * layout::TOPK)?;
        let weights = self.read_f32s_at(ws_ptr, rows * layout::TOPK)?;
        let assign = layout::build_grouped_assignments(&ids, &weights, rows, layout::NUM_EXPERTS);
        self.upload_i32s(layout.sorted_tokens, &assign.sorted_tokens)?;
        self.upload_i32s(layout.expert_offsets, &assign.offsets)?;
        self.upload_f32s(layout.weights_sorted, &assign.weights_sorted)?;
        let moe_f32 = self.scratch_ptr(layout.moe_f32);
        {
            let backend = self.backend()?;
            unsafe {
                backend.memset_zero_raw_async(moe_f32, rows * HIDDEN * 4, stream)?;
            }
        }
        let sorted = self.scratch_ptr(layout.sorted_tokens);
        let offsets = self.scratch_ptr(layout.expert_offsets);
        let ws_sorted = self.scratch_ptr(layout.weights_sorted);
        let mid = self.scratch_ptr(layout.moe_mid_bf16);
        let w13 = self.expert_w13(layer)?;
        let w2 = self.expert_w2(layer)?;
        let (mut pg, mut pgs, mut pgt, mut pu, mut pus, mut put) =
            (w13.gate, w13.gate_scale, w13.ts, w13.up, w13.up_scale, w13.ts);
        let (mut pso, mut poff, mut px, mut pmid) = (sorted, offsets, mlp_in, mid);
        unsafe {
            let mut args = [
                kp(&mut pg),
                kp(&mut pgs),
                kp(&mut pgt),
                kp(&mut pu),
                kp(&mut pus),
                kp(&mut put),
                kp(&mut pso),
                kp(&mut poff),
                kp(&mut px),
                kp(&mut pmid),
            ];
            let name = if is_mxfp8 {
                "inkling_moe_mxfp8_grouped_batched"
            } else {
                "inkling_moe_nvfp4_grouped_batched"
            };
            self.launch(name, (128 * 288, 1, 1), (128, 1, 1), stream, &mut args)?;
        }
        let (mut pd, mut pds, mut pdt) = (w2.ptr, w2.scale_ptr, w2.ts);
        let (mut pso2, mut poff2, mut pws, mut pmid2, mut pout) =
            (sorted, offsets, ws_sorted, mid, moe_f32);
        unsafe {
            let mut args = [
                kp(&mut pd),
                kp(&mut pds),
                kp(&mut pdt),
                kp(&mut pso2),
                kp(&mut poff2),
                kp(&mut pws),
                kp(&mut pmid2),
                kp(&mut pout),
            ];
            let name = if is_mxfp8 {
                "inkling_moe_mxfp8_grouped_down"
            } else {
                "inkling_moe_nvfp4_grouped_down"
            };
            self.launch(name, (128 * 576, 1, 1), (128, 1, 1), stream, &mut args)?;
        }
        let moe_bf16 = self.scratch_ptr(layout.moe_bf16);
        self.f32_to_bf16_launch(stream, moe_f32, moe_bf16, rows * HIDDEN)
    }

    pub(super) fn launch_full_forward(&mut self, req: &ForwardReq) -> GpuResult<()> {
        if self.weights_slab.is_none() {
            return Err(GpuEngineError::WeightsNotLoaded(
                "call load_weights_i2bin or load_weights_checkpoint first".into(),
            ));
        }
        let stream = if req.is_prefill {
            self.compute_stream()
        } else {
            self.decode_stream()
        };
        let layout: ScratchLayout = self.layout();
        let (b, t) = (req.batch, req.tokens_per_seq);
        let rows = b * t;
        if rows == 0 || rows > MAX_ROWS || b == 0 || t == 0 {
            return Err(GpuEngineError::InvalidArgument(format!(
                "forward shape batch={b} tokens={t} rows={rows} out of supported range"
            )));
        }
        let rows_i = rows as i32;
        let mode = self.config.model.quant_mode;
        let kv_fp8 = self.config.model.kv_cache_dtype == qwen4_core::KvCacheDType::FP8E4M3;
        let scratch_base = self.scratch_ptr(0);
        let sp = move |off: usize| scratch_base + off as u64;

        {
            let (mut p_embed, mut p_tok, mut p_norm, mut p_out) = (
                self.slot_ptr(TensorSlot::Embed)?,
                sp(layout.tokens),
                self.slot_ptr(TensorSlot::EmbedNorm)?,
                sp(layout.embed_bf16),
            );
            let mut mm = rows_i;
            unsafe {
                let mut args = [
                    kp(&mut p_embed),
                    kp(&mut p_tok),
                    kp(&mut p_norm),
                    kp(&mut p_out),
                    kp(&mut mm),
                ];
                self.launch(
                    "inkling_embed_norm_bf16",
                    (rows as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
        }
        if req.is_prefill && !req.image_features.is_empty() {
            let staging = layout.dequant_bf16;
            for (idx, feats) in req.image_features.iter() {
                if feats.len() != HIDDEN {
                    return Err(GpuEngineError::InvalidArgument(format!(
                        "image feature at {idx} has {} values, expected {HIDDEN}",
                        feats.len()
                    )));
                }
                let mut bytes = Vec::with_capacity(HIDDEN * 2);
                for &v in feats {
                    bytes.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
                }
                self.upload_bytes_scratch(staging, &bytes)?;
                let (mut px, mut py, mut pls, mut po) = (
                    sp(staging),
                    sp(layout.zeros_bf16),
                    sp(layout.ones_f32),
                    sp(layout.embed_bf16) + (*idx * HIDDEN * 2) as u64,
                );
                let (mut nn, mut dd) = (HIDDEN as i32, HIDDEN as i32);
                unsafe {
                    let mut args = [
                        kp(&mut px),
                        kp(&mut py),
                        kp(&mut pls),
                        kp(&mut po),
                        kp(&mut nn),
                        kp(&mut dd),
                    ];
                    self.launch(
                        "vit_layerscale_residual",
                        (((HIDDEN as u32).div_ceil(256)).max(1), 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
        }
        let h_f32 = sp(layout.h_f32);
        self.bf16_to_f32_identity(stream, sp(layout.embed_bf16), h_f32, rows)?;
        for r in 0..rows {
            self.f32_to_bf16_launch(
                stream,
                h_f32 + (r * HIDDEN * 4) as u64,
                sp(layout.bank + r * 4 * HIDDEN * 2),
                HIDDEN,
            )?;
        }

        let plans = layout::visit_plans();
        let (bank_a, bank_b) = (sp(layout.msgbank_a), sp(layout.msgbank_b));

        for plan in &plans {
            let layer = plan.physical;
            let m_saved = plan.m_saved_attn;
            if plan.restart_h {
                self.bf16_to_f32_identity(stream, sp(layout.h_pre_bf16), h_f32, rows)?;
            }
            let capture_bank = if layout::capture_bank_is_b(plan.pass) {
                bank_b
            } else {
                bank_a
            };
            if plan.capture_in12 {
                for r in 0..rows {
                    self.f32_to_bf16_launch(
                        stream,
                        h_f32 + (r * HIDDEN * 4) as u64,
                        capture_bank + (r * 2 * HIDDEN * 2) as u64,
                        HIDDEN,
                    )?;
                }
            }
            self.f32_to_bf16_launch(stream, h_f32, sp(layout.x_bf16), rows * HIDDEN)?;
            let saved = sp(layout.bank);
            let x_bf16 = sp(layout.x_bf16);
            if plan.is_global {
                let triple = match layer {
                    5 => 4,
                    11 => 10,
                    17 => 16,
                    _ => 22,
                };
                let (mut p_saved, mut px, mut pq) = (
                    saved,
                    x_bf16,
                    self.slot_ptr(TensorSlot::AttnQuery { index: triple })?,
                );
                let (mut poq, mut pok, mut pov) = (
                    sp(layout.dq),
                    sp(layout.dk),
                    sp(layout.dv),
                );
                let (mut pnq, mut pnk, mut pnv) = if plan.uses_controllers {
                    (0u64, 0u64, 0u64)
                } else {
                    (
                        self.slot_ptr(TensorSlot::QInputNorm { layer })?,
                        self.slot_ptr(TensorSlot::KInputNorm { layer })?,
                        self.slot_ptr(TensorSlot::VInputNorm { layer })?,
                    )
                };
                let (mut ms, mut bb) = (m_saved, rows_i);
                unsafe {
                    let mut args = [
                        kp(&mut p_saved),
                        kp(&mut px),
                        kp(&mut pq),
                        kp(&mut poq),
                        kp(&mut pok),
                        kp(&mut pov),
                        kp(&mut pnq),
                        kp(&mut pnk),
                        kp(&mut pnv),
                        kp(&mut ms),
                        kp(&mut bb),
                    ];
                    self.launch(
                        "inkling_attn_res_mix_3",
                        (rows as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            } else if layer == 0 {
                let (mut px, mut pw, mut po) = (
                    x_bf16,
                    self.slot_ptr(TensorSlot::AttnNorm { layer })?,
                    sp(layout.dq),
                );
                let mut mm = rows_i;
                unsafe {
                    let mut args = [kp(&mut px), kp(&mut pw), kp(&mut po), kp(&mut mm)];
                    self.launch(
                        "inkling_rmsnorm_bf16",
                        (rows as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            } else {
                let (mut p_saved, mut px) = (saved, x_bf16);
                let mut pq = self.slot_ptr(TensorSlot::AttnQuery {
                    index: (layer - 1).min(22),
                })?;
                let mut po = sp(layout.dq);
                let mut pn = if plan.uses_controllers {
                    0u64
                } else {
                    self.slot_ptr(TensorSlot::AttnNorm { layer })?
                };
                let (mut ms, mut bb) = (m_saved, rows_i);
                unsafe {
                    let mut args = [
                        kp(&mut p_saved),
                        kp(&mut px),
                        kp(&mut pq),
                        kp(&mut po),
                        kp(&mut pn),
                        kp(&mut ms),
                        kp(&mut bb),
                    ];
                    self.launch(
                        "inkling_attn_res_mix_1",
                        (rows as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            let (q_src, k_src, v_src) = if plan.uses_controllers {
                let prev_bank = if plan.pass == 2 { bank_b } else { bank_a };
                let (mut p_bank, mut pq, mut pout) = (
                    prev_bank,
                    self.wptr(&format!("cross_pass_queries.{layer}"))?,
                    sp(layout.msgs_rm),
                );
                let mut bb = rows_i;
                unsafe {
                    let mut args = [
                        kp(&mut p_bank),
                        kp(&mut pq),
                        kp(&mut pout),
                        kp(&mut bb),
                    ];
                    self.launch(
                        "inkling_cross_pass_msg_mix",
                        (rows as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
                for r in 0..rows {
                    for j in 0..4usize {
                        let (mut px, mut py, mut pls, mut po) = (
                            sp(layout.msgs_rm) + ((r * 4 + j) * HIDDEN * 2) as u64,
                            sp(layout.zeros_bf16),
                            sp(layout.ones_f32),
                            sp(layout.msgs_tm) + ((j * rows + r) * HIDDEN * 2) as u64,
                        );
                        let (mut nn, mut dd) = (HIDDEN as i32, HIDDEN as i32);
                        unsafe {
                            let mut args = [
                                kp(&mut px),
                                kp(&mut py),
                                kp(&mut pls),
                                kp(&mut po),
                                kp(&mut nn),
                                kp(&mut dd),
                            ];
                            self.launch(
                                "vit_layerscale_residual",
                                (9, 1, 1),
                                (256, 1, 1),
                                stream,
                                &mut args,
                            )?;
                        }
                    }
                }
                let d_srcs = if plan.is_global {
                    [sp(layout.dq), sp(layout.dk), sp(layout.dv)]
                } else {
                    [sp(layout.dq), sp(layout.dq), sp(layout.dq)]
                };
                let outs = [sp(layout.qin), sp(layout.kin), sp(layout.vin)];
                let kinds = ["attn", "k", "v"];
                for j in 0..3 {
                    let (mut pd, mut pm) = (
                        d_srcs[j],
                        sp(layout.msgs_tm) + (j * rows * HIDDEN * 2) as u64,
                    );
                    let mk = |part: &str| -> GpuResult<u64> {
                        self.slot_ptr(TensorSlot::Controller {
                            layer,
                            kind: parse_kind(kinds[j]),
                            part: parse_part(part),
                        })
                    };
                    let (mut pdown, mut pforget, mut pgain, mut po) =
                        (mk("down_weight")?, mk("forget_weight")?, mk("gain_weight")?, outs[j]);
                    let mut pnull: u64 = if plan.is_global {
                        match j {
                            0 => self.slot_ptr(TensorSlot::QInputNorm { layer })?,
                            1 => self.slot_ptr(TensorSlot::KInputNorm { layer })?,
                            _ => self.slot_ptr(TensorSlot::VInputNorm { layer })?,
                        }
                    } else {
                        self.slot_ptr(TensorSlot::AttnNorm { layer })?
                    };
                    let mut mm = rows_i;
                    unsafe {
                        let mut args = [
                            kp(&mut pd),
                            kp(&mut pm),
                            kp(&mut pdown),
                            kp(&mut pforget),
                            kp(&mut pgain),
                            kp(&mut po),
                            kp(&mut pnull),
                            kp(&mut mm),
                        ];
                        self.launch(
                            "inkling_controller_gate_fused",
                            (rows as u32, 1, 1),
                            (256, 1, 1),
                            stream,
                            &mut args,
                        )?;
                    }
                }
                (outs[0], outs[1], outs[2])
            } else if plan.is_global {
                (sp(layout.dq), sp(layout.dk), sp(layout.dv))
            } else {
                (sp(layout.dq), sp(layout.dq), sp(layout.dq))
            };
            self.launch_dense(stream, &DenseReq { slot: TensorSlot::QProj { layer }, x: q_src, y: sp(layout.q_raw), n: Q_DIM as i32, k: HIDDEN as i32, rows, is_prefill: req.is_prefill })?;
            self.launch_dense(stream, &DenseReq { slot: TensorSlot::KProj { layer }, x: k_src, y: sp(layout.k_raw), n: KV_DIM as i32, k: HIDDEN as i32, rows, is_prefill: req.is_prefill })?;
            self.launch_dense(stream, &DenseReq { slot: TensorSlot::VProj { layer }, x: v_src, y: sp(layout.v_raw), n: KV_DIM as i32, k: HIDDEN as i32, rows, is_prefill: req.is_prefill })?;
            self.launch_dense(stream, &DenseReq { slot: TensorSlot::RelProj { layer }, x: q_src, y: sp(layout.rel_raw), n: REL_DIM as i32, k: HIDDEN as i32, rows, is_prefill: req.is_prefill })?;
            self.launch_dense(stream, &DenseReq { slot: TensorSlot::GateAttn { layer }, x: q_src, y: sp(layout.gate_raw), n: Q_DIM as i32, k: HIDDEN as i32, rows, is_prefill: req.is_prefill })?;
            {
                let w = self.slot_ptr(TensorSlot::AttnSinkProj { layer })?;
                self.launch_bf16_gemm_or_gemv(stream, &GemvReq { w, x: q_src, y: sp(layout.sink_raw), n: NUM_HEADS as i32, k: HIDDEN as i32 }, rows)?;
            }
            if plan.is_global {
                let wk = self.slot_ptr(TensorSlot::KSconvWeightProj { layer })?;
                let wv = self.slot_ptr(TensorSlot::VSconvWeightProj { layer })?;
                let n32 = (layout::NUM_KV_HEADS * 4) as i32;
                self.launch_bf16_gemm_or_gemv(stream, &GemvReq { w: wk, x: k_src, y: sp(layout.dyn_k), n: n32, k: HIDDEN as i32 }, rows)?;
                self.launch_bf16_gemm_or_gemv(stream, &GemvReq { w: wv, x: v_src, y: sp(layout.dyn_v), n: n32, k: HIDDEN as i32 }, rows)?;
            }
            for (which, x_ptr, out_ptr, dyn_ptr) in [
                (
                    SconvKindIdx::K,
                    sp(layout.k_raw),
                    sp(layout.k_conv),
                    sp(layout.dyn_k),
                ),
                (
                    SconvKindIdx::V,
                    sp(layout.v_raw),
                    sp(layout.v_conv),
                    sp(layout.dyn_v),
                ),
            ] {
                let state = self.sconv_ptr(plan.visit_idx, which, req.slot_base);
                if plan.is_global {
                    let wslot = match which {
                        SconvKindIdx::K => TensorSlot::KSconvStaticW { layer },
                        _ => TensorSlot::VSconvStaticW { layer },
                    };
                    let (mut px, mut pw, mut pdyn, mut pst, mut po) =
                        (x_ptr, self.slot_ptr(wslot)?, dyn_ptr, state, out_ptr);
                    unsafe {
                        if req.is_prefill {
                            let mut tt = t as i32;
                            let mut args = [
                                kp(&mut px),
                                kp(&mut pw),
                                kp(&mut pdyn),
                                kp(&mut pst),
                                kp(&mut po),
                                kp(&mut tt),
                            ];
                            self.launch(
                                "inkling_sconv4_dynamic_prefill",
                                (b as u32, 1, 1),
                                (256, 1, 1),
                                stream,
                                &mut args,
                            )?;
                        } else {
                            let mut args = [
                                kp(&mut px),
                                kp(&mut pw),
                                kp(&mut pdyn),
                                kp(&mut pst),
                                kp(&mut po),
                            ];
                            self.launch(
                                "inkling_sconv4_dynamic_decode",
                                (b as u32, 1, 1),
                                (256, 1, 1),
                                stream,
                                &mut args,
                            )?;
                        }
                    }
                } else {
                    let wslot = match which {
                        SconvKindIdx::K => TensorSlot::KSconv { layer },
                        _ => TensorSlot::VSconv { layer },
                    };
                    let (mut px, mut pw, mut pst, mut po) =
                        (x_ptr, self.slot_ptr(wslot)?, state, out_ptr);
                    let (mut cc, mut bb) = (KV_DIM as i32, b as i32);
                    let grid_x = (KV_DIM.div_ceil(256)) as u32;
                    unsafe {
                        if req.is_prefill {
                            let mut tt = t as i32;
                            let mut args = [
                                kp(&mut px),
                                kp(&mut pw),
                                kp(&mut pst),
                                kp(&mut po),
                                kp(&mut cc),
                                kp(&mut tt),
                                kp(&mut bb),
                            ];
                            self.launch(
                                "inkling_sconv4_static_prefill",
                                (grid_x, b as u32, 1),
                                (256, 1, 1),
                                stream,
                                &mut args,
                            )?;
                        } else {
                            let mut args = [
                                kp(&mut px),
                                kp(&mut pw),
                                kp(&mut pst),
                                kp(&mut po),
                                kp(&mut cc),
                                kp(&mut bb),
                            ];
                            self.launch(
                                "inkling_sconv4_static_decode",
                                (grid_x, b as u32, 1),
                                (256, 1, 1),
                                stream,
                                &mut args,
                            )?;
                        }
                    }
                }
            }
            let (k_cache, v_cache, kv_mode) = if plan.is_global {
                let gv = plan.global_idx.unwrap_or(0);
                (
                    self.global_kv_ptr_for(gv, false),
                    self.global_kv_ptr_for(gv, true),
                    if kv_fp8 { 2 } else { 3 },
                )
            } else {
                let lv = plan.swa_idx.unwrap_or(0);
                (
                    self.swa_ptr(lv, req.slot_base),
                    self.swa_v_ptr(lv, req.slot_base),
                    if kv_fp8 { 0 } else { 1 },
                )
            };
            {
                let (mut pq, mut prel, mut pk, mut pv) = (
                    sp(layout.q_raw),
                    sp(layout.rel_raw),
                    sp(layout.k_conv),
                    sp(layout.v_conv),
                );
                let (mut pqo, mut pro) = (sp(layout.q_clip), sp(layout.rel_clip));
                let (mut pkf8, mut pvf8, mut pkbf, mut pvbf) =
                    (k_cache, v_cache, k_cache, v_cache);
                let mut ppt = self.page_table_ptr(req.slot_base);
                let mut ppos = if req.is_prefill {
                    sp(layout.pos)
                } else {
                    sp(layout.pos_cur)
                };
                let (mut pqs, mut prs) = (
                    self.slot_ptr(TensorSlot::QkL2Clip { layer })?,
                    self.slot_ptr(TensorSlot::RelL2Clip { layer })?,
                );
                let (mut isg, mut kvm) = (if plan.is_global { 1 } else { 0 }, kv_mode);
                let (mut maxp, mut bb, mut tt) = (MAX_PAGES as i32, b as i32, t as i32);
                unsafe {
                    let mut args = [
                        kp(&mut pq),
                        kp(&mut prel),
                        kp(&mut pk),
                        kp(&mut pv),
                        kp(&mut pqo),
                        kp(&mut pro),
                        kp(&mut pkf8),
                        kp(&mut pvf8),
                        kp(&mut pkbf),
                        kp(&mut pvbf),
                        kp(&mut ppt),
                        kp(&mut ppos),
                        kp(&mut pqs),
                        kp(&mut prs),
                        kp(&mut isg),
                        kp(&mut kvm),
                        kp(&mut maxp),
                        kp(&mut bb),
                        kp(&mut tt),
                    ];
                    self.launch(
                        "inkling_qk_clip_vnorm_logscale",
                        ((b * NUM_HEADS) as u32, t as u32, 1),
                        (128, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            if !req.is_prefill {
                let (mut prel, mut pproj, mut pout) = (
                    sp(layout.rel_clip),
                    self.slot_ptr(TensorSlot::RelLogitsProj { layer })?,
                    sp(layout.rel_bias),
                );
                let mut mm = rows_i;
                unsafe {
                    let mut args = [
                        kp(&mut prel),
                        kp(&mut pproj),
                        kp(&mut pout),
                        kp(&mut mm),
                    ];
                    self.launch(
                        "inkling_rel_bias_proj",
                        ((rows * NUM_HEADS) as u32, 1, 1),
                        (128, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            let attn_out = sp(layout.attn_out);
            if req.is_prefill {
                let (mut pq, mut prel, mut pproj) = (
                    sp(layout.q_clip),
                    sp(layout.rel_clip),
                    self.slot_ptr(TensorSlot::RelLogitsProj { layer })?,
                );
                let (mut pkf8, mut pvf8, mut pkbf, mut pvbf) =
                    (k_cache, v_cache, k_cache, v_cache);
                let mut ppt = self.page_table_ptr(req.slot_base);
                let (mut psink, mut pgate, mut ppos, mut po) = (
                    sp(layout.sink_raw),
                    0u64,
                    sp(layout.pos),
                    attn_out,
                );
                let (mut kfp8, mut swa, mut maxp, mut bb, mut tt) = (
                    if kv_fp8 { 1 } else { 0 },
                    if plan.is_global { 0 } else { 1 },
                    MAX_PAGES as i32,
                    b as i32,
                    t as i32,
                );
                unsafe {
                    let mut args = [
                        kp(&mut pq),
                        kp(&mut prel),
                        kp(&mut pproj),
                        kp(&mut pkf8),
                        kp(&mut pvf8),
                        kp(&mut pkbf),
                        kp(&mut pvbf),
                        kp(&mut ppt),
                        kp(&mut psink),
                        kp(&mut pgate),
                        kp(&mut ppos),
                        kp(&mut po),
                        kp(&mut kfp8),
                        kp(&mut swa),
                        kp(&mut maxp),
                        kp(&mut bb),
                        kp(&mut tt),
                    ];
                    self.launch(
                        "inkling_flash_prefill_sink_rel",
                        ((b * t * NUM_HEADS) as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            } else if plan.is_global {
                let (mut pq, mut pkf8, mut pvf8, mut pkbf, mut pvbf) = (
                    sp(layout.q_clip),
                    k_cache,
                    v_cache,
                    k_cache,
                    v_cache,
                );
                let mut ppt = self.page_table_ptr(req.slot_base);
                let (mut pbias, mut plen) = (sp(layout.rel_bias), sp(layout.pos));
                let (mut ppo, mut ppm, mut ppl) = (
                    sp(layout.splitk_part_o),
                    sp(layout.splitk_part_m),
                    sp(layout.splitk_part_l),
                );
                let (mut kfp8, mut maxp, mut bb) =
                    (if kv_fp8 { 1 } else { 0 }, MAX_PAGES as i32, b as i32);
                unsafe {
                    let mut args = [
                        kp(&mut pq),
                        kp(&mut pkf8),
                        kp(&mut pvf8),
                        kp(&mut pkbf),
                        kp(&mut pvbf),
                        kp(&mut ppt),
                        kp(&mut pbias),
                        kp(&mut plen),
                        kp(&mut ppo),
                        kp(&mut ppm),
                        kp(&mut ppl),
                        kp(&mut kfp8),
                        kp(&mut maxp),
                        kp(&mut bb),
                    ];
                    self.launch(
                        "inkling_flash_decode_global_sink_rel_splitk",
                        ((b * NUM_HEADS) as u32, GLOBAL_SPLITK as u32, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
                let (mut psink, mut pgate, mut po) =
                    (sp(layout.sink_raw), 0u64, attn_out);
                let mut splits = GLOBAL_SPLITK;
                let mut bb2 = b as i32;
                unsafe {
                    let mut args = [
                        kp(&mut ppo),
                        kp(&mut ppm),
                        kp(&mut ppl),
                        kp(&mut psink),
                        kp(&mut pgate),
                        kp(&mut po),
                        kp(&mut splits),
                        kp(&mut bb2),
                    ];
                    self.launch(
                        "inkling_flash_decode_splitk_reduce",
                        ((b * NUM_HEADS) as u32, 1, 1),
                        (128, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            } else {
                let (mut pq, mut pkf8, mut pvf8, mut pkbf, mut pvbf) = (
                    sp(layout.q_clip),
                    k_cache,
                    v_cache,
                    k_cache,
                    v_cache,
                );
                let (mut pbias, mut psink, mut plen, mut pgate, mut po) = (
                    sp(layout.rel_bias),
                    sp(layout.sink_raw),
                    sp(layout.pos),
                    0u64,
                    attn_out,
                );
                let (mut kfp8, mut bb) = (if kv_fp8 { 1 } else { 0 }, b as i32);
                unsafe {
                    let mut args = [
                        kp(&mut pq),
                        kp(&mut pkf8),
                        kp(&mut pvf8),
                        kp(&mut pkbf),
                        kp(&mut pvbf),
                        kp(&mut pbias),
                        kp(&mut psink),
                        kp(&mut plen),
                        kp(&mut pgate),
                        kp(&mut po),
                        kp(&mut kfp8),
                        kp(&mut bb),
                    ];
                    self.launch(
                        "inkling_flash_decode_swa_sink_rel",
                        ((b * NUM_HEADS) as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            {
                let (mut pin, mut pgate, mut pout) =
                    (attn_out, sp(layout.gate_raw), sp(layout.attn_gated));
                let mut nn = (rows * Q_DIM) as i32;
                let blocks = ((rows * Q_DIM).div_ceil(256)).max(1) as u32;
                unsafe {
                    let mut args = [
                        kp(&mut pin),
                        kp(&mut pgate),
                        kp(&mut pout),
                        kp(&mut nn),
                    ];
                    self.launch(
                        "inkling_apply_attn_gate_bf16",
                        (blocks, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            self.launch_dense(stream, &DenseReq { slot: TensorSlot::OProj { layer }, x: sp(layout.attn_gated), y: sp(layout.oproj_f32), n: HIDDEN as i32, k: Q_DIM as i32, rows, is_prefill: req.is_prefill })?;
            self.launch_sconv_resid(stream, &SconvResidReq { kind: SconvKindIdx::Attn, x: sp(layout.oproj_f32), w_ptr: self.slot_ptr(TensorSlot::AttnSconv { layer })?, out_ptr: sp(layout.h_mid_f32), partial: if plan.is_boundary { 0 } else { h_f32 }, visit_idx: plan.visit_idx, slot_base: req.slot_base, is_prefill: req.is_prefill, b, t })?;
            if let Some(slot_i) = plan.push_slot {
                for r in 0..rows {
                    self.f32_to_bf16_launch(
                        stream,
                        h_f32 + (r * HIDDEN * 4) as u64,
                        saved + ((r * 4 + slot_i) * HIDDEN * 2) as u64,
                        HIDDEN,
                    )?;
                }
            }
            self.f32_to_bf16_launch(stream, sp(layout.h_mid_f32), x_bf16, rows * HIDDEN)?;
            {
                let (mut p_saved, mut px, mut pq, mut po, mut pn) = (
                    saved,
                    x_bf16,
                    self.slot_ptr(TensorSlot::MlpQuery { index: layer })?,
                    sp(layout.d_mlp),
                    if plan.uses_controllers {
                        0u64
                    } else {
                        self.slot_ptr(TensorSlot::MlpNorm { layer })?
                    },
                );
                let (mut ms, mut bb) = (plan.m_saved_mlp, rows_i);
                unsafe {
                    let mut args = [
                        kp(&mut p_saved),
                        kp(&mut px),
                        kp(&mut pq),
                        kp(&mut po),
                        kp(&mut pn),
                        kp(&mut ms),
                        kp(&mut bb),
                    ];
                    self.launch(
                        "inkling_attn_res_mix_1",
                        (rows as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            let mlp_in = if plan.uses_controllers {
                let (mut pd, mut pm) = (
                    sp(layout.d_mlp),
                    sp(layout.msgs_tm) + (3 * rows * HIDDEN * 2) as u64,
                );
                let ctl = |part| -> GpuResult<u64> {
                    self.slot_ptr(TensorSlot::Controller {
                        layer,
                        kind: inkling2_weights::ControllerKind::Mlp,
                        part: parse_part(part),
                    })
                };
                let (mut pdown, mut pforget, mut pgain, mut po) =
                    (ctl("down_weight")?, ctl("forget_weight")?, ctl("gain_weight")?, sp(layout.mlp_in));
                let mut pnull: u64 = self.slot_ptr(TensorSlot::MlpNorm { layer })?;
                let mut mm = rows_i;
                unsafe {
                    let mut args = [
                        kp(&mut pd),
                        kp(&mut pm),
                        kp(&mut pdown),
                        kp(&mut pforget),
                        kp(&mut pgain),
                        kp(&mut po),
                        kp(&mut pnull),
                        kp(&mut mm),
                    ];
                    self.launch(
                        "inkling_controller_gate_fused",
                        (rows as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
                sp(layout.mlp_in)
            } else {
                sp(layout.d_mlp)
            };
            {
                let (mut pw, mut pb, mut px, mut pids, mut pws) = (
                    self.slot_ptr(TensorSlot::RouterWeight { layer })?,
                    self.slot_ptr(TensorSlot::RouterBias { layer })?,
                    mlp_in,
                    sp(layout.router_ids),
                    sp(layout.router_weights),
                );
                let mut mm = rows_i;
                unsafe {
                    let mut args = [
                        kp(&mut pw),
                        kp(&mut pb),
                        kp(&mut px),
                        kp(&mut pids),
                        kp(&mut pws),
                        kp(&mut mm),
                    ];
                    self.launch(
                        "inkling_moe_router_top8",
                        (rows as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            let moe_f32_ptr = sp(layout.moe_f32);
            match layout::moe_path_for(layer, mode, rows, req.is_prefill) {
                layout::MoePath::DecodeNvfp4 | layout::MoePath::DecodeMxfp8 => {
                    let is_mx = matches!(layout::moe_path_for(layer, mode, rows, req.is_prefill), layout::MoePath::DecodeMxfp8);
                    let w13 = self.expert_w13(layer)?;
                    let w2 = self.expert_w2(layer)?;
                    let (mut pg, mut pgs, mut pgt, mut pu, mut pus, mut put) = (
                        w13.gate,
                        w13.gate_scale,
                        w13.ts,
                        w13.up,
                        w13.up_scale,
                        w13.ts,
                    );
                    let (mut pids, mut px, mut pmid) = (
                        sp(layout.router_ids),
                        mlp_in,
                        sp(layout.moe_mid_bf16),
                    );
                    let mut mm = rows_i;
                    unsafe {
                        let mut args = [
                            kp(&mut pg),
                            kp(&mut pgs),
                            kp(&mut pgt),
                            kp(&mut pu),
                            kp(&mut pus),
                            kp(&mut put),
                            kp(&mut pids),
                            kp(&mut px),
                            kp(&mut pmid),
                            kp(&mut mm),
                        ];
                        let name = if is_mx {
                            "inkling_moe_mxfp8_gate_up_w8a16"
                        } else {
                            "inkling_moe_nvfp4_gate_up_w4a16"
                        };
                        self.launch(
                            name,
                            (288, layout::TOPK as u32, rows as u32),
                            (128, 1, 1),
                            stream,
                            &mut args,
                        )?;
                    }
                    let (mut pd, mut pds, mut pdt, mut pids2, mut pws, mut pmid2, mut po) = (
                        w2.ptr,
                        w2.scale_ptr,
                        w2.ts,
                        sp(layout.router_ids),
                        sp(layout.router_weights),
                        sp(layout.moe_mid_bf16),
                        sp(layout.moe_bf16),
                    );
                    let mut mm2 = rows_i;
                    unsafe {
                        let mut args = [
                            kp(&mut pd),
                            kp(&mut pds),
                            kp(&mut pdt),
                            kp(&mut pids2),
                            kp(&mut pws),
                            kp(&mut pmid2),
                            kp(&mut po),
                            kp(&mut mm2),
                        ];
                        let name = if is_mx {
                            "inkling_moe_mxfp8_decode_w8a16"
                        } else {
                            "inkling_moe_nvfp4_decode_w4a16"
                        };
                        self.launch(
                            name,
                            (576, rows as u32, 1),
                            (128, 1, 1),
                            stream,
                            &mut args,
                        )?;
                    }
                    self.bf16_to_f32_identity(stream, sp(layout.moe_bf16), moe_f32_ptr, rows)?;
                }
                layout::MoePath::GroupedNvfp4 => {
                    self.grouped_moe(stream, false, layer, mlp_in, rows)?;
                }
                layout::MoePath::GroupedMxfp8 => {
                    self.grouped_moe(stream, true, layer, mlp_in, rows)?;
                }
            }
            self.launch_sconv_resid(stream, &SconvResidReq { kind: SconvKindIdx::Mlp, x: moe_f32_ptr, w_ptr: self.slot_ptr(TensorSlot::MlpSconv { layer })?, out_ptr: h_f32, partial: sp(layout.h_mid_f32), visit_idx: plan.visit_idx, slot_base: req.slot_base, is_prefill: req.is_prefill, b, t })?;
            if plan.capture_h_pre {
                self.f32_to_bf16_launch(stream, h_f32, sp(layout.h_pre_bf16), rows * HIDDEN)?;
            }
            if plan.capture_out17 {
                for r in 0..rows {
                    let dst = capture_bank
                        + ((r * 2 + 1) * HIDDEN * 2) as u64;
                    self.f32_to_bf16_launch(
                        stream,
                        h_f32 + (r * HIDDEN * 4) as u64,
                        dst,
                        HIDDEN,
                    )?;
                }
            }
            if let Some(tap) = plan.tap_slot {
                self.f32_to_bf16_launch(
                    stream,
                    h_f32,
                    sp(layout.taps) + (tap * MAX_ROWS * HIDDEN * 2) as u64,
                    rows * HIDDEN,
                )?;
            }
            if req.is_prefill {
                if let Ok(path) = std::env::var("PERENCE_VISIT_DUMP") {
                    self.backend()?.synchronize()?;
                    let row = self.read_f32s_at(
                        h_f32 + ((rows - 1) * HIDDEN * 4) as u64,
                        HIDDEN,
                    )?;
                    use std::io::Write;
                    let mut f = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&path)
                        .map_err(|e| {
                            GpuEngineError::InvalidArgument(format!("visit dump: {e}"))
                        })?;
                    for v in &row {
                        f.write_all(&v.to_le_bytes()).map_err(|e| {
                            GpuEngineError::InvalidArgument(format!("visit dump: {e}"))
                        })?;
                    }
                }
            }
        }

        self.f32_to_bf16_launch(stream, h_f32, sp(layout.x_bf16), rows * HIDDEN)?;
        {
            let (mut p_saved, mut px, mut pq, mut po) = (
                sp(layout.bank),
                sp(layout.x_bf16),
                self.slot_ptr(TensorSlot::OutputQuery)?,
                sp(layout.d_mlp),
            );
            let mut pnull: u64 = 0;
            let (mut ms, mut bb) = (layout::final_m_saved(), rows_i);
            unsafe {
                let mut args = [
                    kp(&mut p_saved),
                    kp(&mut px),
                    kp(&mut pq),
                    kp(&mut po),
                    kp(&mut pnull),
                    kp(&mut ms),
                    kp(&mut bb),
                ];
                self.launch(
                    "inkling_attn_res_mix_1",
                    (rows as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
        }
        {
            let (mut px, mut pw, mut po) = (
                sp(layout.d_mlp),
                self.slot_ptr(TensorSlot::FinalNorm)?,
                sp(layout.attn_gated),
            );
            let mut mm = rows_i;
            unsafe {
                let mut args = [kp(&mut px), kp(&mut pw), kp(&mut po), kp(&mut mm)];
                self.launch(
                    "inkling_rmsnorm_bf16",
                    (rows as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
        }
        let normed = sp(layout.attn_gated);
        {
            let (lm_start, lm_rows) =
                layout::lm_head_row_range(rows, req.last_row_logits_only);
            let mut done = 0usize;
            while done < lm_rows {
                let mb = (lm_rows - done).min(8);
                let x_ptr = normed + ((lm_start + done) * HIDDEN * 2) as u64;
                let y_ptr = self.logits_ptr(done * VOCAB * 4);
                if mode.is_spark_full_nvfp4() {
                    let w = self.dense_w(TensorSlot::LmHeadNvfp4)?;
                    let (mut wb, mut sb, mut xb, mut yb) = (w.ptr, w.scale_ptr, x_ptr, y_ptr);
                    let mut ts = w.tensor_scale;
                    let mut mm = mb as i32;
                    unsafe {
                        let mut args = [
                            kp(&mut wb),
                            kp(&mut sb),
                            kp(&mut ts),
                            kp(&mut xb),
                            kp(&mut yb),
                            kp(&mut mm),
                        ];
                        self.launch(
                            "inkling_lm_head_nvfp4_softcap30",
                            ((VOCAB as u32).div_ceil(8), 1, 1),
                            (256, 1, 1),
                            stream,
                            &mut args,
                        )?;
                    }
                } else {
                    let w = self.slot_ptr(TensorSlot::UnembedBf16)?;
                    let (mut wb, mut xb, mut yb) = (w, x_ptr, y_ptr);
                    let mut mm = mb as i32;
                    unsafe {
                        let mut args =
                            [kp(&mut wb), kp(&mut xb), kp(&mut yb), kp(&mut mm)];
                        self.launch(
                            "inkling_lm_head_bf16_softcap30",
                            ((VOCAB as u32).div_ceil(8), 1, 1),
                            (256, 1, 1),
                            stream,
                            &mut args,
                        )?;
                    }
                }
                done += mb;
            }
        }
        if !req.is_prefill {
            for r in 0..rows {
                let (mut pl, mut pa, mut pm) = (
                    self.logits_ptr(r * VOCAB * 4),
                    sp(layout.argmax_out) + (r * 4) as u64,
                    sp(layout.argmax_max) + (r * 4) as u64,
                );
                let mut nn = VOCAB as i32;
                unsafe {
                    let mut args = [
                        kp(&mut pl),
                        kp(&mut pa),
                        kp(&mut pm),
                        kp(&mut nn),
                    ];
                    self.launch(
                        "inkling_argmax_f32",
                        (1, 1, 1),
                        (1024, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
        }
        self.last_forward_rows = rows;
        self.last_forward_pos0 = self.seq_len(req.slot_base);
        Ok(())
    }
}

fn cpu_argmax(logits: &[f32]) -> usize {
    crate::cpu_ref::argmax_lowest(logits)
}

fn parse_kind(s: &str) -> inkling2_weights::ControllerKind {
    match s {
        "attn" => inkling2_weights::ControllerKind::Attn,
        "k" => inkling2_weights::ControllerKind::K,
        "v" => inkling2_weights::ControllerKind::V,
        _ => inkling2_weights::ControllerKind::Mlp,
    }
}

fn parse_part(s: &str) -> inkling2_weights::ControllerPart {
    match s {
        "down_weight" => inkling2_weights::ControllerPart::Down,
        "forget_weight" => inkling2_weights::ControllerPart::Forget,
        _ => inkling2_weights::ControllerPart::Gain,
    }
}

