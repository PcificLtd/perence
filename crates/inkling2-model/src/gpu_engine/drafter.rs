use inkling2_core::DrafterKind;
use inkling2_weights::{DFlash2Part, DSparkPart, TensorSlot};

use super::cuda::kp;
use super::forward::GemvReq;
use super::forward::ForwardReq;
use super::layout::{self, SconvKindIdx, HIDDEN, MAX_ROWS};
use super::{GpuResult, InklingGpuEngine, SpeculateOutput};

const fn align256(v: usize) -> usize {
    v.div_ceil(256) * 256
}

const CAT_OFF: usize = 0;
const CUR_OFF: usize = align256(CAT_OFF + 8 * 9216 * 2);
const XN_OFF: usize = align256(CUR_OFF + 8 * HIDDEN * 2);
const CONV_OFF: usize = align256(XN_OFF + 8 * HIDDEN * 2);
const Q_OFF: usize = align256(CONV_OFF + 8 * HIDDEN * 2);
const K_OFF: usize = align256(Q_OFF + 8 * 4096 * 2);
const V_OFF: usize = align256(K_OFF + 8 * 1024 * 2);
const ATTN_OFF: usize = align256(V_OFF + 8 * 1024 * 2);
const MIXED_OFF: usize = align256(ATTN_OFF + 8 * 4096 * 2);
const ACT_OFF: usize = align256(MIXED_OFF + 8 * HIDDEN * 2);
const GATE_F32_OFF: usize = align256(ACT_OFF + 8 * 9216 * 2);
const UP_F32_OFF: usize = align256(GATE_F32_OFF + 8 * 9216 * 4);
const SIDE0_OFF: usize = align256(UP_F32_OFF + 8 * 9216 * 4);
const SIDE1_OFF: usize = align256(SIDE0_OFF + 8 * 144 * 4);
const FEAT_OFF: usize = align256(SIDE1_OFF + 8 * 144 * 4);
const TAPS_COPY_OFF: usize = align256(FEAT_OFF + 8 * 256 * 2);
const CAND_IDS_OFF: usize = align256(TAPS_COPY_OFF + 4 * 8 * HIDDEN * 2);
const SEL_IDX_OFF: usize = align256(CAND_IDS_OFF + 32 * 4);
const SEL_VAL_OFF: usize = align256(SEL_IDX_OFF + 8 * 16 * 4);
pub(super) const MARKOV_STATE_OFF: usize = align256(SEL_VAL_OFF + 8 * 16 * 4);
const MARKOV_RAW_OFF: usize = align256(MARKOV_STATE_OFF + 256 * 4);
const MARKOV_DELTA_OFF: usize = align256(MARKOV_RAW_OFF + 768 * 4);

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect()
}

impl InklingGpuEngine {
    fn draft_ptr(&self, off: usize) -> u64 {
        self.scratch_ptr(self.layout().draft + off)
    }

    fn rmsnorm_bf16_launch(
        &self,
        stream: *mut std::ffi::c_void,
        x: u64,
        w: u64,
        out: u64,
        rows: usize,
    ) -> GpuResult<()> {
        let (mut px, mut pw, mut po) = (x, w, out);
        let mut mm = rows as i32;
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
        Ok(())
    }

    fn bf16_copy_rows(
        &self,
        stream: *mut std::ffi::c_void,
        src: u64,
        dst: u64,
        elems: usize,
    ) -> GpuResult<()> {
        let (mut px, mut py, mut pls, mut po) = (
            src,
            self.scratch_ptr(self.layout().zeros_bf16),
            self.scratch_ptr(self.layout().ones_f32),
            dst,
        );
        let (mut nn, mut dd) = (elems as i32, HIDDEN as i32);
        let blocks = ((elems as u32).div_ceil(256)).max(1);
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
                (blocks, 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
        }
        Ok(())
    }

    fn grouped_sides(
        &mut self,
        stream: *mut std::ffi::c_void,
        proj_ptr: u64,
        xn_ptr: u64,
        base_name: &str,
        t: usize,
    ) -> GpuResult<bool> {
        let gate_ptr = self.draft_ptr(GATE_F32_OFF);
        self.gemv_bf16_chunked(stream, &GemvReq { w: proj_ptr, x: xn_ptr, y: gate_ptr, n: 288, k: HIDDEN as i32 }, t)?;
        self.backend()?.synchronize()?;
        let dynv = self.read_f32s_at(gate_ptr, t * 288)?;
        let base = match self.drafter_host_weights.get(base_name) {
            Some(b) if b.len() >= 288 => b[..288].to_vec(),
            _ => {
                tracing::warn!(
                    target: "inkling2_model",
                    "drafter base kernel `{base_name}` host copy missing; skipping drafter forward"
                );
                return Ok(false);
            }
        };
        let mut s0 = vec![0.0f32; t * 144];
        let mut s1 = vec![0.0f32; t * 144];
        for row in 0..t {
            for g in 0..144 {
                s0[row * 144 + g] = base[g] + dynv[row * 288 + g];
                s1[row * 144 + g] = base[144 + g] + dynv[row * 288 + 144 + g];
            }
        }
        self.write_bytes_at(self.draft_ptr(SIDE0_OFF), &layout::f32s_to_le_bytes(&s0))?;
        self.write_bytes_at(self.draft_ptr(SIDE1_OFF), &layout::f32s_to_le_bytes(&s1))?;
        Ok(true)
    }

    fn grouped_conv2_launch(
        &self,
        stream: *mut std::ffi::c_void,
        x: u64,
        residual: u64,
        out: u64,
        t: usize,
    ) -> GpuResult<()> {
        let (mut px, mut p0, mut p1, mut pr, mut pn, mut po) = (
            x,
            self.draft_ptr(SIDE0_OFF),
            self.draft_ptr(SIDE1_OFF),
            residual,
            0u64,
            out,
        );
        let (mut cc, mut gs, mut tt) = (HIDDEN as i32, 16, t as i32);
        unsafe {
            let mut args = [
                kp(&mut px),
                kp(&mut p0),
                kp(&mut p1),
                kp(&mut pr),
                kp(&mut pn),
                kp(&mut po),
                kp(&mut cc),
                kp(&mut gs),
                kp(&mut tt),
            ];
            self.launch(
                "dflash2_grouped_conv2_fused",
                (t as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
        }
        Ok(())
    }

    fn drafter_mlp_act_host(&mut self, t: usize, inter: usize) -> GpuResult<()> {
        self.backend()?.synchronize()?;
        let gate = self.read_f32s_at(self.draft_ptr(GATE_F32_OFF), t * inter)?;
        let up = self.read_f32s_at(self.draft_ptr(UP_F32_OFF), t * inter)?;
        let mut act = Vec::with_capacity(t * inter * 2);
        for i in 0..t * inter {
            let g = gate[i];
            let a = g / (1.0 + (-g).exp()) * up[i];
            act.extend_from_slice(&half::bf16::from_f32(a).to_bits().to_le_bytes());
        }
        self.write_bytes_at(self.draft_ptr(ACT_OFF), &act)
    }

    pub(super) fn speculate_and_verify_cuda(
        &mut self,
        slot: usize,
        context_token: u32,
        draft_tokens: &[u32],
    ) -> GpuResult<SpeculateOutput> {
        let width = self.speculative.next_width().min(draft_tokens.len());
        let proposal: Vec<u32> = draft_tokens[..width].to_vec();
        let start_pos = self.seq_len(slot);
        let mut snapshot: Vec<(u64, Vec<u8>)> = Vec::with_capacity(48 * 4);
        for visit in 0..layout::NUM_VISITS {
            for kind in SconvKindIdx::ALL {
                let ptr = self.sconv_ptr(visit, kind, slot);
                let bytes = self.read_bytes_at(ptr, kind.bytes())?;
                snapshot.push((ptr, bytes));
            }
        }
        let mut tokens: Vec<u32> = Vec::with_capacity(1 + width);
        tokens.push(context_token);
        tokens.extend_from_slice(&proposal);
        self.ensure_pages(slot, start_pos + tokens.len())?;
        self.upload_tokens(&tokens)?;
        let positions: Vec<i32> = (start_pos..start_pos + tokens.len())
            .map(|v| v as i32)
            .collect();
        self.upload_i32s(self.layout().pos, &positions)?;
        let stream = self.compute_stream();
        let req = ForwardReq {
            is_prefill: true,
            last_row_logits_only: false,
            batch: 1,
            tokens_per_seq: tokens.len(),
            slot_base: slot,
            image_features: &[],
        };
        self.launch_full_forward(&req)?;
        self.backend()?.synchronize()?;
        let vocab = self.config.model.unpadded_vocab_size;
        let logits = self.read_f32s_at(self.logits_ptr(0), tokens.len() * vocab)?;
        let mut accepted = 0usize;
        let mut bonus: u32 = 0;
        for (i, &draft) in proposal.iter().enumerate() {
            let pred = crate::cpu_ref::argmax_lowest(&logits[i * vocab..(i + 1) * vocab]) as u32;
            if draft == pred {
                accepted += 1;
                bonus = crate::cpu_ref::argmax_lowest(
                    &logits[(i + 1) * vocab..(i + 2) * vocab],
                ) as u32;
            } else {
                bonus = pred;
                break;
            }
        }
        if accepted == 0 && !proposal.is_empty() {
            bonus = crate::cpu_ref::argmax_lowest(&logits[..vocab]) as u32;
        }
        let rows_used = if accepted < width {
            for (ptr, bytes) in &snapshot {
                self.write_bytes_at(*ptr, bytes)?;
            }
            let replay: Vec<u32> = tokens[..1 + accepted].to_vec();
            self.upload_tokens(&replay)?;
            let rpos: Vec<i32> = (start_pos..start_pos + replay.len())
                .map(|v| v as i32)
                .collect();
            self.upload_i32s(self.layout().pos, &rpos)?;
            let rreq = ForwardReq {
                is_prefill: true,
                last_row_logits_only: true,
                batch: 1,
                tokens_per_seq: replay.len(),
                slot_base: slot,
                image_features: &[],
            };
            self.launch_full_forward(&rreq)?;
            self.backend()?.synchronize()?;
            self.seq_lens.insert(slot, start_pos + replay.len());
            replay.len()
        } else {
            self.seq_lens.insert(slot, start_pos + tokens.len());
            tokens.len()
        };
        self.speculative.record(accepted, width);
        let last_consumed = tokens[accepted];
        match self.speculative.drafter {
            Some(DrafterKind::DFlash2) => {
                match self.launch_dflash2(stream, rows_used, 0, start_pos, last_consumed, &proposal)
                {
                    Ok(()) => self.drafter_cache_valid = true,
                    Err(e) => {
                        tracing::warn!(target: "inkling2_model", "DFlash2 forward failed: {e}");
                        self.last_drafter_tokens.clear();
                    }
                }
            }
            Some(DrafterKind::DSpark) => {
                match self.launch_dspark(stream, rows_used, 0, start_pos, last_consumed) {
                    Ok(()) => self.drafter_cache_valid = true,
                    Err(e) => {
                        tracing::warn!(target: "inkling2_model", "DSpark forward failed: {e}");
                        self.last_drafter_tokens.clear();
                    }
                }
            }
            None => {}
        }
        let mut out_tokens: Vec<u32> = proposal[..accepted].to_vec();
        out_tokens.push(bonus);
        Ok(SpeculateOutput {
            accepted,
            tokens: out_tokens,
            width_used: width,
        })
    }

    fn top_logits_candidates(&self, k: usize) -> Vec<u32> {
        let vocab = self.config.model.unpadded_vocab_size;
        let row = self.last_forward_rows.saturating_sub(1);
        let Ok(logits) = self.read_f32s_at(self.logits_ptr(row * vocab * 4), vocab) else {
            return Vec::new();
        };
        let mut ids: Vec<u32> = (0..vocab as u32).collect();
        ids.sort_by(|&a, &b| {
            logits[b as usize]
                .partial_cmp(&logits[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        ids.truncate(k);
        ids
    }

    pub(super) fn propose_draft_tokens_cuda(
        &mut self,
        _slot: usize,
        context_token: u32,
        width: usize,
    ) -> GpuResult<Vec<u32>> {
        if self.drafter_cache_valid && !self.last_drafter_tokens.is_empty() {
            let n = width.min(self.last_drafter_tokens.len());
            return Ok(self.last_drafter_tokens[..n].to_vec());
        }
        if self.last_forward_rows == 0 {
            return Ok(Vec::new());
        }
        let t = self.last_forward_rows.min(8);
        let row_base = self.last_forward_rows - t;
        let pos_offset = self.last_forward_pos0 + row_base;
        let stream = self.compute_stream();
        let result = match self.speculative.drafter {
            Some(DrafterKind::DFlash2) => {
                let proposal = self.top_logits_candidates(32);
                self.launch_dflash2(stream, t, row_base, pos_offset, context_token, &proposal)
            }
            Some(DrafterKind::DSpark) => {
                self.launch_dspark(stream, t, row_base, pos_offset, context_token)
            }
            None => return Ok(Vec::new()),
        };
        match result {
            Ok(()) => {
                self.drafter_cache_valid = true;
                let n = width.min(self.last_drafter_tokens.len());
                Ok(self.last_drafter_tokens[..n].to_vec())
            }
            Err(e) => {
                tracing::warn!(target: "inkling2_model", "standalone drafter forward failed: {e}");
                self.last_drafter_tokens.clear();
                Ok(Vec::new())
            }
        }
    }

    fn launch_dflash2(
        &mut self,
        stream: *mut std::ffi::c_void,
        t: usize,
        row_base: usize,
        pos_offset: usize,
        prev_token: u32,
        proposal: &[u32],
    ) -> GpuResult<()> {
        let layout_scratch = self.layout();
        for s in 0..4usize {
            for row in 0..t {
                let src = self.scratch_ptr(layout_scratch.taps)
                    + ((s * MAX_ROWS + row_base + row) * HIDDEN * 2) as u64;
                let dst = self.draft_ptr(CAT_OFF) + ((row * 4 + s) * HIDDEN * 2) as u64;
                self.bf16_copy_rows(stream, src, dst, HIDDEN)?;
            }
        }
        let fc_w = self.slot_ptr(TensorSlot::DFlash2Fc)?;
        self.gemv_bf16_chunked(stream, &GemvReq { w: fc_w, x: self.draft_ptr(CAT_OFF), y: self.draft_ptr(GATE_F32_OFF), n: HIDDEN as i32, k: (4 * HIDDEN) as i32 }, t)?;
        self.f32_to_bf16_launch(
            stream,
            self.draft_ptr(GATE_F32_OFF),
            self.draft_ptr(CUR_OFF),
            t * HIDDEN,
        )?;
        let hn = self.slot_ptr(TensorSlot::DFlash2HiddenNorm)?;
        self.rmsnorm_bf16_launch(
            stream,
            self.draft_ptr(CUR_OFF),
            hn,
            self.draft_ptr(CUR_OFF),
            t,
        )?;
        let dslot = |layer: usize, part: DFlash2Part| TensorSlot::DFlash2Layer { layer, part };
        for layer in 0..5usize {
            let in_norm = self.slot_ptr(dslot(layer, DFlash2Part::InputLayernorm))?;
            self.rmsnorm_bf16_launch(
                stream,
                self.draft_ptr(CUR_OFF),
                in_norm,
                self.draft_ptr(XN_OFF),
                t,
            )?;
            let proj = self.slot_ptr(dslot(layer, DFlash2Part::AttentionConvKernelProjection))?;
            let base_name = dslot(layer, DFlash2Part::AttentionConvBaseKernel)
                .primary_name(self.config.model.quant_mode);
            if !self.grouped_sides(stream, proj, self.draft_ptr(XN_OFF), &base_name, t)? {
                self.last_drafter_tokens.clear();
                return Ok(());
            }
            self.grouped_conv2_launch(
                stream,
                self.draft_ptr(XN_OFF),
                self.draft_ptr(CUR_OFF),
                self.draft_ptr(CONV_OFF),
                t,
            )?;
            let qw = self.slot_ptr(dslot(layer, DFlash2Part::SelfAttnQProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: qw, x: self.draft_ptr(CONV_OFF), y: self.draft_ptr(GATE_F32_OFF), n: 4096, k: HIDDEN as i32 }, t)?;
            self.f32_to_bf16_launch(
                stream,
                self.draft_ptr(GATE_F32_OFF),
                self.draft_ptr(Q_OFF),
                t * 4096,
            )?;
            let kw = self.slot_ptr(dslot(layer, DFlash2Part::SelfAttnKProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: kw, x: self.draft_ptr(CONV_OFF), y: self.draft_ptr(UP_F32_OFF), n: 1024, k: HIDDEN as i32 }, t)?;
            self.f32_to_bf16_launch(
                stream,
                self.draft_ptr(UP_F32_OFF),
                self.draft_ptr(K_OFF),
                t * 1024,
            )?;
            let vw = self.slot_ptr(dslot(layer, DFlash2Part::SelfAttnVProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: vw, x: self.draft_ptr(CONV_OFF), y: self.draft_ptr(GATE_F32_OFF), n: 1024, k: HIDDEN as i32 }, t)?;
            self.f32_to_bf16_launch(
                stream,
                self.draft_ptr(GATE_F32_OFF),
                self.draft_ptr(V_OFF),
                t * 1024,
            )?;
            {
                let pos: Vec<i32> = (pos_offset..pos_offset + t).map(|v| v as i32).collect();
                self.upload_i32s(self.layout().pos, &pos)?;
                let (mut pq, mut pk, mut pqw, mut pkw, mut ppos) = (
                    self.draft_ptr(Q_OFF),
                    self.draft_ptr(K_OFF),
                    self.slot_ptr(dslot(layer, DFlash2Part::SelfAttnQNorm))?,
                    self.slot_ptr(dslot(layer, DFlash2Part::SelfAttnKNorm))?,
                    self.scratch_ptr(self.layout().pos),
                );
                let (mut nq, mut nkv, mut dim, mut tt) = (32, 8, 128, t as i32);
                unsafe {
                    let mut args = [
                        kp(&mut pq),
                        kp(&mut pk),
                        kp(&mut pqw),
                        kp(&mut pkw),
                        kp(&mut ppos),
                        kp(&mut nq),
                        kp(&mut nkv),
                        kp(&mut dim),
                        kp(&mut tt),
                    ];
                    self.launch(
                        "dflash2_rope_qk_norm",
                        ((t * 40) as u32, 1, 1),
                        (128, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            {
                let (mut pq, mut pk, mut pv, mut po) = (
                    self.draft_ptr(Q_OFF),
                    self.draft_ptr(K_OFF),
                    self.draft_ptr(V_OFF),
                    self.draft_ptr(ATTN_OFF),
                );
                let (mut tt, mut cap, mut nq, mut nkv, mut dim) =
                    (t as i32, t as i32, 32, 8, 128);
                unsafe {
                    let mut args = [
                        kp(&mut pq),
                        kp(&mut pk),
                        kp(&mut pv),
                        kp(&mut po),
                        kp(&mut tt),
                        kp(&mut cap),
                        kp(&mut nq),
                        kp(&mut nkv),
                        kp(&mut dim),
                    ];
                    self.launch(
                        "dflash2_block_attn_swa2048",
                        ((t * 32) as u32, 1, 1),
                        (128, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            let ow = self.slot_ptr(dslot(layer, DFlash2Part::SelfAttnOProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: ow, x: self.draft_ptr(ATTN_OFF), y: self.draft_ptr(GATE_F32_OFF), n: HIDDEN as i32, k: 4096 }, t)?;
            self.f32_to_bf16_launch(
                stream,
                self.draft_ptr(GATE_F32_OFF),
                self.draft_ptr(XN_OFF),
                t * HIDDEN,
            )?;
            {
                let (mut px, mut py, mut pls, mut po) = (
                    self.draft_ptr(CONV_OFF),
                    self.draft_ptr(XN_OFF),
                    self.scratch_ptr(self.layout().ones_f32),
                    self.draft_ptr(CUR_OFF),
                );
                let (mut nn, mut dd) = ((t * HIDDEN) as i32, HIDDEN as i32);
                let blocks = (((t * HIDDEN) as u32).div_ceil(256)).max(1);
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
                        (blocks, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            let post = self.slot_ptr(dslot(layer, DFlash2Part::PostAttentionLayernorm))?;
            self.rmsnorm_bf16_launch(
                stream,
                self.draft_ptr(CUR_OFF),
                post,
                self.draft_ptr(XN_OFF),
                t,
            )?;
            let gw = self.slot_ptr(dslot(layer, DFlash2Part::MlpGateProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: gw, x: self.draft_ptr(XN_OFF), y: self.draft_ptr(GATE_F32_OFF), n: 6912, k: HIDDEN as i32 }, t)?;
            let uw = self.slot_ptr(dslot(layer, DFlash2Part::MlpUpProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: uw, x: self.draft_ptr(XN_OFF), y: self.draft_ptr(UP_F32_OFF), n: 6912, k: HIDDEN as i32 }, t)?;
            self.drafter_mlp_act_host(t, 6912)?;
            let dw = self.slot_ptr(dslot(layer, DFlash2Part::MlpDownProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: dw, x: self.draft_ptr(ACT_OFF), y: self.draft_ptr(GATE_F32_OFF), n: HIDDEN as i32, k: 6912 }, t)?;
            self.f32_to_bf16_launch(
                stream,
                self.draft_ptr(GATE_F32_OFF),
                self.draft_ptr(CONV_OFF),
                t * HIDDEN,
            )?;
            let mproj = self.slot_ptr(dslot(layer, DFlash2Part::MlpConvKernelProjection))?;
            let mbase = dslot(layer, DFlash2Part::MlpConvBaseKernel)
                .primary_name(self.config.model.quant_mode);
            if !self.grouped_sides(stream, mproj, self.draft_ptr(XN_OFF), &mbase, t)? {
                self.last_drafter_tokens.clear();
                return Ok(());
            }
            self.grouped_conv2_launch(
                stream,
                self.draft_ptr(CONV_OFF),
                self.draft_ptr(CUR_OFF),
                self.draft_ptr(XN_OFF),
                t,
            )?;
            self.bf16_copy_rows(
                stream,
                self.draft_ptr(XN_OFF),
                self.draft_ptr(CUR_OFF),
                t * HIDDEN,
            )?;
        }
        let norm = self.slot_ptr(TensorSlot::DFlash2Norm)?;
        self.rmsnorm_bf16_launch(
            stream,
            self.draft_ptr(CUR_OFF),
            norm,
            self.draft_ptr(CUR_OFF),
            t,
        )?;
        let sw = self.slot_ptr(TensorSlot::DFlash2SelectorHidden)?;
        self.gemv_bf16_chunked(stream, &GemvReq { w: sw, x: self.draft_ptr(CUR_OFF), y: self.draft_ptr(GATE_F32_OFF), n: 256, k: HIDDEN as i32 }, t)?;
        self.f32_to_bf16_launch(
            stream,
            self.draft_ptr(GATE_F32_OFF),
            self.draft_ptr(FEAT_OFF),
            t * 256,
        )?;
        let mut cand_ids: Vec<i32> = proposal.iter().map(|&v| v as i32).collect();
        cand_ids.resize(32, prev_token as i32);
        self.write_i32s_at(self.draft_ptr(CAND_IDS_OFF), &cand_ids)?;
        {
            let (mut pfeat, mut pcand, mut ppred, mut psucc, mut pidx, mut pval, mut pscores) = (
                self.draft_ptr(FEAT_OFF),
                self.draft_ptr(CAND_IDS_OFF),
                self.slot_ptr(TensorSlot::DFlash2Predecessor)?,
                self.slot_ptr(TensorSlot::DFlash2Successor)?,
                self.draft_ptr(SEL_IDX_OFF),
                self.draft_ptr(SEL_VAL_OFF),
                0u64,
            );
            let (mut prev, mut nc, mut tt) = (prev_token as i32, cand_ids.len() as i32, t as i32);
            unsafe {
                let mut args = [
                    kp(&mut pfeat),
                    kp(&mut pcand),
                    kp(&mut ppred),
                    kp(&mut psucc),
                    kp(&mut pidx),
                    kp(&mut pval),
                    kp(&mut pscores),
                    kp(&mut prev),
                    kp(&mut nc),
                    kp(&mut tt),
                ];
                self.launch(
                    "dflash2_selector_score_top16",
                    (t as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
        }
        self.backend()?.synchronize()?;
        let idx = self.read_i32s_at(self.draft_ptr(SEL_IDX_OFF), t * 16)?;
        let last_row = &idx[(t - 1) * 16..t * 16];
        self.last_drafter_tokens = last_row
            .iter()
            .take(7)
            .map(|&v| if v < 0 { 0 } else { v as u32 })
            .collect();
        Ok(())
    }

    fn launch_dspark(
        &mut self,
        stream: *mut std::ffi::c_void,
        t: usize,
        row_base: usize,
        pos_offset: usize,
        prev_token: u32,
    ) -> GpuResult<()> {
        let layout_scratch = self.layout();
        for s in 0..4usize {
            for row in 0..t {
                let src = self.scratch_ptr(layout_scratch.taps)
                    + ((s * MAX_ROWS + row_base + row) * HIDDEN * 2) as u64;
                let dst = self.draft_ptr(TAPS_COPY_OFF) + ((s * t + row) * HIDDEN * 2) as u64;
                self.bf16_copy_rows(stream, src, dst, HIDDEN)?;
            }
        }
        self.bf16_copy_rows(
            stream,
            self.draft_ptr(TAPS_COPY_OFF) + (3 * t * HIDDEN * 2) as u64,
            self.draft_ptr(CUR_OFF),
            t * HIDDEN,
        )?;
        let dslot = |layer: usize, part: DSparkPart| TensorSlot::DSparkLayer { layer, part };
        for layer in 0..3usize {
            {
                let (mut ptaps, mut pq, mut pn, mut po) = (
                    self.draft_ptr(TAPS_COPY_OFF),
                    self.draft_ptr(CUR_OFF),
                    self.slot_ptr(dslot(layer, DSparkPart::DflareNorm))?,
                    self.draft_ptr(MIXED_OFF),
                );
                let (mut cc, mut tt) = (HIDDEN as i32, t as i32);
                unsafe {
                    let mut args = [
                        kp(&mut ptaps),
                        kp(&mut pq),
                        kp(&mut pn),
                        kp(&mut po),
                        kp(&mut cc),
                        kp(&mut tt),
                    ];
                    self.launch(
                        "dspark_dflare_mix",
                        (t as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            let in_norm = self.slot_ptr(dslot(layer, DSparkPart::InputLayernorm))?;
            self.rmsnorm_bf16_launch(
                stream,
                self.draft_ptr(MIXED_OFF),
                in_norm,
                self.draft_ptr(XN_OFF),
                t,
            )?;
            let qw = self.slot_ptr(dslot(layer, DSparkPart::SelfAttnQProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: qw, x: self.draft_ptr(XN_OFF), y: self.draft_ptr(GATE_F32_OFF), n: 3072, k: HIDDEN as i32 }, t)?;
            self.f32_to_bf16_launch(
                stream,
                self.draft_ptr(GATE_F32_OFF),
                self.draft_ptr(Q_OFF),
                t * 3072,
            )?;
            let kw = self.slot_ptr(dslot(layer, DSparkPart::SelfAttnKProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: kw, x: self.draft_ptr(XN_OFF), y: self.draft_ptr(UP_F32_OFF), n: 1024, k: HIDDEN as i32 }, t)?;
            self.f32_to_bf16_launch(
                stream,
                self.draft_ptr(UP_F32_OFF),
                self.draft_ptr(K_OFF),
                t * 1024,
            )?;
            let vw = self.slot_ptr(dslot(layer, DSparkPart::SelfAttnVProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: vw, x: self.draft_ptr(XN_OFF), y: self.draft_ptr(GATE_F32_OFF), n: 1024, k: HIDDEN as i32 }, t)?;
            self.f32_to_bf16_launch(
                stream,
                self.draft_ptr(GATE_F32_OFF),
                self.draft_ptr(V_OFF),
                t * 1024,
            )?;
            {
                let pos: Vec<i32> = (pos_offset..pos_offset + t).map(|v| v as i32).collect();
                self.upload_i32s(self.layout().pos, &pos)?;
                let (mut pq, mut pk, mut pqw, mut pkw, mut ppos) = (
                    self.draft_ptr(Q_OFF),
                    self.draft_ptr(K_OFF),
                    self.slot_ptr(dslot(layer, DSparkPart::SelfAttnQNorm))?,
                    self.slot_ptr(dslot(layer, DSparkPart::SelfAttnKNorm))?,
                    self.scratch_ptr(self.layout().pos),
                );
                let (mut nq, mut nkv, mut dim, mut tt) = (24, 8, 128, t as i32);
                unsafe {
                    let mut args = [
                        kp(&mut pq),
                        kp(&mut pk),
                        kp(&mut pqw),
                        kp(&mut pkw),
                        kp(&mut ppos),
                        kp(&mut nq),
                        kp(&mut nkv),
                        kp(&mut dim),
                        kp(&mut tt),
                    ];
                    self.launch(
                        "dspark_rope_qk_norm",
                        ((t * 32) as u32, 1, 1),
                        (128, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            {
                self.backend()?.synchronize()?;
                let q = bf16_bytes_to_f32(&self.read_bytes_at(self.draft_ptr(Q_OFF), t * 3072 * 2)?);
                let k = bf16_bytes_to_f32(&self.read_bytes_at(self.draft_ptr(K_OFF), t * 1024 * 2)?);
                let v = bf16_bytes_to_f32(&self.read_bytes_at(self.draft_ptr(V_OFF), t * 1024 * 2)?);
                let mut out = vec![0.0f32; t * 3072];
                let scale = 1.0 / 128f32.sqrt();
                for row in 0..t {
                    for head in 0..24usize {
                        let kvh = head * 8 / 24;
                        let qh = &q[(row * 3072 + head * 128)..(row * 3072 + (head + 1) * 128)];
                        let mut scores = Vec::with_capacity(row + 1);
                        for p in 0..=row {
                            let kh =
                                &k[(p * 1024 + kvh * 128)..(p * 1024 + (kvh + 1) * 128)];
                            let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                            scores.push(dot * scale);
                        }
                        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                        let sum: f32 = exps.iter().sum();
                        let oh = &mut out[(row * 3072 + head * 128)
                            ..(row * 3072 + (head + 1) * 128)];
                        for (pi, &w) in exps.iter().enumerate() {
                            let vh =
                                &v[(pi * 1024 + kvh * 128)..(pi * 1024 + (kvh + 1) * 128)];
                            for d in 0..128 {
                                oh[d] += (w / sum) * vh[d];
                            }
                        }
                    }
                }
                let mut bytes = Vec::with_capacity(out.len() * 2);
                for &x in &out {
                    bytes.extend_from_slice(&half::bf16::from_f32(x).to_bits().to_le_bytes());
                }
                self.write_bytes_at(self.draft_ptr(ATTN_OFF), &bytes)?;
            }
            let ow = self.slot_ptr(dslot(layer, DSparkPart::SelfAttnOProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: ow, x: self.draft_ptr(ATTN_OFF), y: self.draft_ptr(GATE_F32_OFF), n: HIDDEN as i32, k: 3072 }, t)?;
            self.f32_to_bf16_launch(
                stream,
                self.draft_ptr(GATE_F32_OFF),
                self.draft_ptr(CONV_OFF),
                t * HIDDEN,
            )?;
            {
                let (mut px, mut py, mut pls, mut po) = (
                    self.draft_ptr(MIXED_OFF),
                    self.draft_ptr(CONV_OFF),
                    self.scratch_ptr(self.layout().ones_f32),
                    self.draft_ptr(CUR_OFF),
                );
                let (mut nn, mut dd) = ((t * HIDDEN) as i32, HIDDEN as i32);
                let blocks = (((t * HIDDEN) as u32).div_ceil(256)).max(1);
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
                        (blocks, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            let post = self.slot_ptr(dslot(layer, DSparkPart::PostAttentionLayernorm))?;
            self.rmsnorm_bf16_launch(
                stream,
                self.draft_ptr(CUR_OFF),
                post,
                self.draft_ptr(XN_OFF),
                t,
            )?;
            let gw = self.slot_ptr(dslot(layer, DSparkPart::MlpGateProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: gw, x: self.draft_ptr(XN_OFF), y: self.draft_ptr(GATE_F32_OFF), n: 9216, k: HIDDEN as i32 }, t)?;
            let uw = self.slot_ptr(dslot(layer, DSparkPart::MlpUpProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: uw, x: self.draft_ptr(XN_OFF), y: self.draft_ptr(UP_F32_OFF), n: 9216, k: HIDDEN as i32 }, t)?;
            self.drafter_mlp_act_host(t, 9216)?;
            let dw = self.slot_ptr(dslot(layer, DSparkPart::MlpDownProj))?;
            self.gemv_bf16_chunked(stream, &GemvReq { w: dw, x: self.draft_ptr(ACT_OFF), y: self.draft_ptr(GATE_F32_OFF), n: HIDDEN as i32, k: 9216 }, t)?;
            self.f32_to_bf16_launch(
                stream,
                self.draft_ptr(GATE_F32_OFF),
                self.draft_ptr(CONV_OFF),
                t * HIDDEN,
            )?;
            {
                let (mut px, mut py, mut pls, mut po) = (
                    self.draft_ptr(CUR_OFF),
                    self.draft_ptr(CONV_OFF),
                    self.scratch_ptr(self.layout().ones_f32),
                    self.draft_ptr(CUR_OFF),
                );
                let (mut nn, mut dd) = ((t * HIDDEN) as i32, HIDDEN as i32);
                let blocks = (((t * HIDDEN) as u32).div_ceil(256)).max(1);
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
                        (blocks, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
        }
        let norm = self.slot_ptr(TensorSlot::DSparkNorm)?;
        self.rmsnorm_bf16_launch(
            stream,
            self.draft_ptr(CUR_OFF),
            norm,
            self.draft_ptr(CUR_OFF),
            t,
        )?;
        let rnn_name = TensorSlot::DSparkRnnProjWeight.primary_name(self.config.model.quant_mode);
        let bias_name = TensorSlot::DSparkRnnProjBias.primary_name(self.config.model.quant_mode);
        let (rnn_w, rnn_b) = match (
            self.drafter_host_weights.get(&rnn_name),
            self.drafter_host_weights.get(&bias_name),
        ) {
            (Some(w), b) => (w.clone(), b.cloned().unwrap_or_else(|| vec![0.0; 768])),
            _ => {
                tracing::warn!(target: "inkling2_model", "DSpark rnn host copies missing; skipping Markov head");
                self.last_drafter_tokens.clear();
                return Ok(());
            }
        };
        self.backend()?.synchronize()?;
        let cur_last = &self.read_bytes_at(
            self.draft_ptr(CUR_OFF) + ((t - 1) * HIDDEN * 2) as u64,
            HIDDEN * 2,
        )?;
        let hidden_step = bf16_bytes_to_f32(cur_last);
        let mut raw = vec![0.0f32; 768];
        for i in 0..768 {
            let mut acc = rnn_b.get(i).copied().unwrap_or(0.0);
            let row = &rnn_w[i * 5120..(i + 1) * 5120];
            for kk in 512..5120 {
                let u = hidden_step[(kk - 512) % HIDDEN];
                acc += row[kk] * u;
            }
            raw[i] = acc;
        }
        self.write_bytes_at(self.draft_ptr(MARKOV_RAW_OFF), &layout::f32s_to_le_bytes(&raw))?;
        {
            let (mut praw, mut pstate, mut prnn, mut pw1, mut phout, mut phb, mut pdelta) = (
                self.draft_ptr(MARKOV_RAW_OFF),
                self.draft_ptr(MARKOV_STATE_OFF),
                self.slot_ptr(TensorSlot::DSparkRnnProjWeight)?,
                self.slot_ptr(TensorSlot::DSparkMarkovW1)?,
                self.slot_ptr(TensorSlot::DSparkMarkovHiddenOutWeight)?,
                self.slot_ptr(TensorSlot::DSparkMarkovHiddenOutBias)?,
                self.draft_ptr(MARKOV_DELTA_OFF),
            );
            let (mut prev, mut bb) = (prev_token as i32, 1);
            unsafe {
                let mut args = [
                    kp(&mut praw),
                    kp(&mut pstate),
                    kp(&mut prnn),
                    kp(&mut pw1),
                    kp(&mut phout),
                    kp(&mut phb),
                    kp(&mut pdelta),
                    kp(&mut prev),
                    kp(&mut bb),
                ];
                self.launch(
                    "dspark_markov_step",
                    (1, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
        }
        self.backend()?.synchronize()?;
        let delta = bf16_bytes_to_f32(
            &self.read_bytes_at(self.draft_ptr(MARKOV_DELTA_OFF), HIDDEN * 2)?,
        );
        self.last_dspark_delta = delta.clone();
        let mut h_next: Vec<f32> = hidden_step.clone();
        for i in 0..HIDDEN {
            h_next[i] += delta[i];
        }
        self.write_bytes_at(
            self.draft_ptr(GATE_F32_OFF),
            &layout::f32s_to_le_bytes(&h_next),
        )?;
        self.f32_to_bf16_launch(
            stream,
            self.draft_ptr(GATE_F32_OFF),
            self.draft_ptr(XN_OFF),
            HIDDEN,
        )?;
        let fnorm = self.slot_ptr(TensorSlot::FinalNorm)?;
        self.rmsnorm_bf16_launch(
            stream,
            self.draft_ptr(XN_OFF),
            fnorm,
            self.draft_ptr(XN_OFF),
            1,
        )?;
        let vocab = self.config.model.unpadded_vocab_size as i32;
        let logits_dst = self.scratch_ptr(self.layout().moe_f32);
        if self.config.model.quant_mode.is_spark_full_nvfp4() {
            let w = self.dense_w(TensorSlot::LmHeadNvfp4)?;
            let (mut wb, mut sb, mut xb, mut yb) = (
                w.ptr,
                w.scale_ptr,
                self.draft_ptr(XN_OFF),
                logits_dst,
            );
            let mut ts = w.tensor_scale;
            let mut mm = 1;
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
                    (((vocab) as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
        } else {
            let (mut wb, mut xb, mut yb) = (
                self.slot_ptr(TensorSlot::UnembedBf16)?,
                self.draft_ptr(XN_OFF),
                logits_dst,
            );
            let mut mm = 1;
            unsafe {
                let mut args = [kp(&mut wb), kp(&mut xb), kp(&mut yb), kp(&mut mm)];
                self.launch(
                    "inkling_lm_head_bf16_softcap30",
                    (((vocab) as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
        }
        self.backend()?.synchronize()?;
        let logits = self.read_f32s_at(logits_dst, vocab as usize)?;
        let tok = crate::cpu_ref::argmax_lowest(&logits) as u32;
        self.last_drafter_tokens = vec![tok];
        Ok(())
    }
}
