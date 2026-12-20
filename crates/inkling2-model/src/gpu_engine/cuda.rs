use std::collections::{HashMap, HashSet};
use std::ffi::c_void;

use inkling2_core::{Gb10GreenCtxLadder, QuantMode, WeightQuantDtype, STREAMING_WINDOW_BYTES};
use inkling2_weights::TensorSlot;

use super::forward::ForwardReq;
use super::layout::{
    self, ScratchLayout, SconvKindIdx, KV_DIM, MAX_PAGES, MAX_ROWS, NUM_GLOBAL_VISITS,
    NUM_LOCAL_VISITS, PAGE_TOKENS, SWA_RING_ELEMS, VOCAB,
};
use super::{GpuEngineError, GpuResult, InklingGpuEngine};

#[inline]
pub(super) fn kp<T>(v: &mut T) -> *mut c_void {
    std::ptr::from_mut(v).cast()
}

fn convert_slot_bytes(slot: TensorSlot, bytes: &[u8]) -> GpuResult<Vec<u8>> {
    use inkling2_weights::VisionPart;
    let err = |m: String| GpuEngineError::InvalidArgument(m);
    match slot {
        TensorSlot::KSconv { .. }
        | TensorSlot::VSconv { .. }
        | TensorSlot::AttnSconv { .. }
        | TensorSlot::MlpSconv { .. } => {
            let channels = match slot {
                TensorSlot::KSconv { .. } | TensorSlot::VSconv { .. } => KV_DIM,
                _ => layout::HIDDEN,
            };
            layout::sconv_cw4_bf16_to_fp32_tap_major(bytes, channels).map_err(err)
        }
        TensorSlot::KSconvStaticW { .. }
        | TensorSlot::VSconvStaticW { .. }
        | TensorSlot::RelLogitsProj { .. }
        | TensorSlot::VisionLnPreWeight
        | TensorSlot::VisionLnPreBias => {
            layout::bf16_to_f32_bytes(bytes).map_err(err)
        }
        TensorSlot::VisionLayer {
            part:
                VisionPart::Ln1Weight
                | VisionPart::Ln1Bias
                | VisionPart::Ln2Weight
                | VisionPart::Ln2Bias
                | VisionPart::Ls1Gamma
                | VisionPart::Ls2Gamma
                | VisionPart::MlpFcBias,
            ..
        } => layout::bf16_to_f32_bytes(bytes).map_err(err),
        _ => Ok(bytes.to_vec()),
    }
}

fn slot_is_converted(slot: TensorSlot) -> bool {
    use inkling2_weights::VisionPart;
    match slot {
        TensorSlot::KSconv { .. }
        | TensorSlot::VSconv { .. }
        | TensorSlot::AttnSconv { .. }
        | TensorSlot::MlpSconv { .. }
        | TensorSlot::KSconvStaticW { .. }
        | TensorSlot::VSconvStaticW { .. }
        | TensorSlot::RelLogitsProj { .. }
        | TensorSlot::VisionLnPreWeight
        | TensorSlot::VisionLnPreBias => true,
        TensorSlot::VisionLayer { part, .. } => matches!(
            part,
            VisionPart::Ln1Weight
                | VisionPart::Ln1Bias
                | VisionPart::Ln2Weight
                | VisionPart::Ln2Bias
                | VisionPart::Ls1Gamma
                | VisionPart::Ls2Gamma
                | VisionPart::MlpFcBias
        ),
        _ => false,
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct DenseW {
    pub ptr: u64,
    pub scale_ptr: u64,
    pub scale_swizzled_ptr: u64,
    pub tensor_scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ExpertW13 {
    pub gate: u64,
    pub up: u64,
    pub gate_scale: u64,
    pub up_scale: u64,
    pub ts: u64,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ExpertW2 {
    pub ptr: u64,
    pub scale_ptr: u64,
    pub ts: u64,
}

pub(super) struct ExpertSlabs {
    gate: Option<qwen4_kernels::backend::DeviceBuffer>,
    up: Option<qwen4_kernels::backend::DeviceBuffer>,
    gate_scale: Option<qwen4_kernels::backend::DeviceBuffer>,
    up_scale: Option<qwen4_kernels::backend::DeviceBuffer>,
    ts: Option<qwen4_kernels::backend::DeviceBuffer>,
    inserts: Vec<(String, u64)>,
}

struct RelEntry {
    primary: String,
    scale_name: String,
    gate_off: usize,
    up_off: usize,
    gate_scale_off: usize,
    up_scale_off: usize,
    ts_off: Option<usize>,
}

impl InklingGpuEngine {
    pub(super) fn backend(&self) -> GpuResult<&qwen4_kernels::backend::CudaBackend> {
        self.backend
            .as_ref()
            .ok_or_else(|| GpuEngineError::CudaUnavailable("no CUDA backend".into()))
    }

    pub(super) fn layout(&self) -> ScratchLayout {
        ScratchLayout::new()
    }

    pub(super) fn allocate_device_workspace(&mut self) -> GpuResult<()> {
        let layout = ScratchLayout::new();
        let max_slots = self.config.max_slots.max(1);
        let elem_bytes = self.config.model.kv_cache_dtype.bytes_per_element();
        let sconv_bytes = layout::sconv_slab_bytes(max_slots);
        let swa_bytes = NUM_LOCAL_VISITS * max_slots * 2 * SWA_RING_ELEMS * elem_bytes;
        let global_bytes =
            self.config.max_global_tokens * NUM_GLOBAL_VISITS * 2 * KV_DIM * elem_bytes;
        let page_table_bytes = max_slots * MAX_PAGES * 4;
        let logits_bytes = MAX_ROWS * VOCAB * 4;
        let (scratch, sconv, swa, kv, page_table, logits, vision) = {
            let backend = self.backend()?;
            let scratch = backend.alloc_device_bytes_vmm_or_raw(layout.total)?;
            let sconv = backend.alloc_device_bytes_vmm_or_raw(sconv_bytes)?;
            let swa = backend.alloc_device_bytes_vmm_or_raw(swa_bytes)?;
            let kv = backend.alloc_device_bytes_vmm_or_raw(global_bytes)?;
            let page_table = backend.alloc_device_bytes(page_table_bytes)?;
            let logits = backend.alloc_device_bytes_vmm_or_raw(logits_bytes)?;
            let vision = backend.alloc_device_bytes_vmm_or_raw(super::vision::VISION_SLAB_BYTES)?;
            (scratch, sconv, swa, kv, page_table, logits, vision)
        };
        {
            let backend = self.backend()?;
            let stream = backend.raw_stream();
            for buf in [&sconv, &swa, &kv] {
                let ptr = buf.device_ptr();
                let bytes = buf.bytes();
                unsafe { backend.memset_zero_raw_async(ptr, bytes, stream)? };
            }
            backend.synchronize()?;
        }
        self.scratch = Some(scratch);
        self.sconv_slab = Some(sconv);
        self.swa_slab = Some(swa);
        self.kv_slab = Some(kv);
        self.page_table_buf = Some(page_table);
        self.logits_slab = Some(logits);
        self.vision_slab = Some(vision);
        let total_pages = (self.config.max_global_tokens / PAGE_TOKENS) as i32;
        self.page_pool_free = (0..total_pages).rev().collect();
        self.slot_pages = HashMap::new();
        self.upload_identity_and_constants()?;
        Ok(())
    }

    fn upload_identity_and_constants(&mut self) -> GpuResult<()> {
        let layout = ScratchLayout::new();
        let mut ident = vec![0u8; layout::HIDDEN * layout::HIDDEN * 2];
        for i in 0..layout::HIDDEN {
            let off = (i * layout::HIDDEN + i) * 2;
            ident[off..off + 2].copy_from_slice(&0x3f80u16.to_le_bytes());
        }
        self.upload_bytes_scratch(layout.identity2304, &ident)?;
        let ones: Vec<u8> = (0..4096).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        self.upload_bytes_scratch(layout.ones_f32, &ones)?;
        let zeros = vec![0u8; 8192 * 2];
        self.upload_bytes_scratch(layout.zeros_bf16, &zeros)?;
        let state_off = layout.draft + super::drafter::MARKOV_STATE_OFF;
        self.upload_bytes_scratch(state_off, &vec![0u8; 256 * 4])?;
        Ok(())
    }

    pub(super) fn scratch_ptr(&self, offset: usize) -> u64 {
        self.scratch
            .as_ref()
            .map(|s| s.device_ptr() + offset as u64)
            .unwrap_or(0)
    }

    pub(super) fn sconv_ptr(&self, visit: usize, kind: SconvKindIdx, slot_base: usize) -> u64 {
        let off = layout::sconv_offset(visit, kind, slot_base, self.config.max_slots.max(1));
        self.sconv_slab
            .as_ref()
            .map(|s| s.device_ptr() + off as u64)
            .unwrap_or(0)
    }

    pub(super) fn swa_ptr(&self, local_visit: usize, slot_base: usize) -> u64 {
        let elem = self.config.model.kv_cache_dtype.bytes_per_element();
        let off = (layout::swa_offset_elems(local_visit, self.config.max_slots.max(1))
            + slot_base * layout::SWA_RING_ELEMS)
            * elem;
        self.swa_slab
            .as_ref()
            .map(|s| s.device_ptr() + off as u64)
            .unwrap_or(0)
    }

    pub(super) fn swa_v_ptr(&self, local_visit: usize, slot_base: usize) -> u64 {
        let elem = self.config.model.kv_cache_dtype.bytes_per_element();
        let off = (layout::swa_v_offset_elems(local_visit, self.config.max_slots.max(1))
            + slot_base * layout::SWA_RING_ELEMS)
            * elem;
        self.swa_slab
            .as_ref()
            .map(|s| s.device_ptr() + off as u64)
            .unwrap_or(0)
    }

    fn global_stream_bytes(&self) -> u64 {
        let elem = self.config.model.kv_cache_dtype.bytes_per_element() as u64;
        let total_pages = (self.config.max_global_tokens / PAGE_TOKENS) as u64;
        total_pages * PAGE_TOKENS as u64 * KV_DIM as u64 * elem
    }

    pub(super) fn global_kv_ptr_for(&self, global_visit: usize, is_v: bool) -> u64 {
        let stream = self.global_stream_bytes();
        let off = (global_visit as u64 * 2 + u64::from(is_v)) * stream;
        self.kv_slab
            .as_ref()
            .map(|s| s.device_ptr() + off)
            .unwrap_or(0)
    }

    pub(super) fn page_table_ptr(&self, slot_base: usize) -> u64 {
        self.page_table_buf
            .as_ref()
            .map(|s| s.device_ptr() + (slot_base * MAX_PAGES * 4) as u64)
            .unwrap_or(0)
    }

    pub(super) fn logits_ptr(&self, offset_bytes: usize) -> u64 {
        self.logits_slab
            .as_ref()
            .map(|s| s.device_ptr() + offset_bytes as u64)
            .unwrap_or(0)
    }

    pub(super) fn ensure_pages(&mut self, slot: usize, end_pos: usize) -> GpuResult<()> {
        let needed = layout::pages_for_tokens(end_pos);
        let (bytes, grew) = {
            let entry = self.slot_pages.entry(slot).or_default();
            let mut grew = false;
            while entry.len() < needed {
                let p = self.page_pool_free.pop().ok_or_else(|| {
                    GpuEngineError::InvalidArgument(
                        "global KV page pool exhausted (max_global_tokens)".into(),
                    )
                })?;
                entry.push(p);
                grew = true;
            }
            (layout::i32s_to_le_bytes(entry), grew)
        };
        if grew {
            let buf = self
                .page_table_buf
                .as_mut()
                .ok_or_else(|| GpuEngineError::CudaUnavailable("page table buffer missing".into()))?;
            buf.copy_from_host_at(slot * MAX_PAGES * 4, &bytes)?;
        }
        Ok(())
    }

    pub(super) fn reset_slot_cuda(&mut self, slot: usize) {
        let elem = self.config.model.kv_cache_dtype.bytes_per_element();
        let swa_bytes = layout::SWA_RING_ELEMS * elem;
        let mut sconv_ranges: Vec<(u64, usize)> = Vec::with_capacity(layout::NUM_VISITS * 4);
        for visit in 0..layout::NUM_VISITS {
            for kind in SconvKindIdx::ALL {
                sconv_ranges.push((self.sconv_ptr(visit, kind, slot), kind.bytes()));
            }
        }
        let mut swa_ranges: Vec<(u64, usize)> = Vec::with_capacity(layout::NUM_LOCAL_VISITS * 2);
        for local_visit in 0..layout::NUM_LOCAL_VISITS {
            swa_ranges.push((self.swa_ptr(local_visit, slot), swa_bytes));
            swa_ranges.push((self.swa_v_ptr(local_visit, slot), swa_bytes));
        }
        let page_row = self.page_table_ptr(slot);
        if let Ok(backend) = self.backend() {
            let _ = backend.make_current();
            let stream = backend.raw_stream();
            for (ptr, bytes) in sconv_ranges.iter().chain(swa_ranges.iter()) {
                unsafe {
                    let _ = backend.memset_zero_raw_async(*ptr, *bytes, stream);
                }
            }
            unsafe {
                let _ = backend.memset_zero_raw_async(page_row, MAX_PAGES * 4, stream);
            }
        }
        if let Some(pages) = self.slot_pages.remove(&slot) {
            self.page_pool_free.extend(pages);
        }
        let state_off = self.layout().draft + super::drafter::MARKOV_STATE_OFF;
        let _ = self.upload_bytes_scratch(state_off, &vec![0u8; 256 * 4]);
    }

    pub(super) fn primary_stream(&self) -> *mut c_void {
        match self.backend() {
            Ok(b) => b.raw_stream(),
            Err(_) => std::ptr::null_mut(),
        }
    }

    pub(super) fn compute_stream(&self) -> *mut c_void {
        if let Some(pair) = &self.green_pair {
            pair.compute_stream_raw()
        } else {
            self.primary_stream()
        }
    }

    pub(super) fn decode_stream(&self) -> *mut c_void {
        if let Some(pair) = &self.green_pair {
            pair.decode_stream_raw()
        } else {
            self.primary_stream()
        }
    }

    pub(super) unsafe fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        stream: *mut c_void,
        args: &mut [*mut c_void],
    ) -> GpuResult<()> {
        let f = self
            .kernels
            .get(name)
            .ok_or_else(|| GpuEngineError::KernelCoverage(vec![name.into()]))?;
        unsafe { f.launch(grid, block, 0, stream, args)? };
        Ok(())
    }

    pub(super) fn upload_bytes_scratch(&mut self, offset: usize, bytes: &[u8]) -> GpuResult<()> {
        let scratch = self
            .scratch
            .as_mut()
            .ok_or_else(|| GpuEngineError::CudaUnavailable("scratch slab missing".into()))?;
        scratch.copy_from_host_at(offset, bytes)?;
        Ok(())
    }

    pub(super) fn upload_i32s(&mut self, offset: usize, vals: &[i32]) -> GpuResult<()> {
        self.upload_bytes_scratch(offset, &layout::i32s_to_le_bytes(vals))
    }

    pub(super) fn upload_f32s(&mut self, offset: usize, vals: &[f32]) -> GpuResult<()> {
        self.upload_bytes_scratch(offset, &layout::f32s_to_le_bytes(vals))
    }

    pub(super) fn upload_tokens(&mut self, tokens: &[u32]) -> GpuResult<()> {
        let vals: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        self.upload_i32s(self.layout().tokens, &vals)
    }

    pub(super) fn read_bytes_at(&self, base_ptr: u64, len: usize) -> GpuResult<Vec<u8>> {
        let backend = self.backend()?;
        backend.make_current()?;
        let mut bytes = vec![0u8; len];
        unsafe { backend.copy_dtoh_raw(&mut bytes, base_ptr)? };
        Ok(bytes)
    }

    pub(super) fn read_f32s_at(&self, ptr: u64, count: usize) -> GpuResult<Vec<f32>> {
        let bytes = self.read_bytes_at(ptr, count * 4)?;
        layout::bytes_to_f32s(&bytes).map_err(GpuEngineError::InvalidArgument)
    }

    pub(super) fn read_i32s_at(&self, ptr: u64, count: usize) -> GpuResult<Vec<i32>> {
        let bytes = self.read_bytes_at(ptr, count * 4)?;
        layout::bytes_to_i32s(&bytes).map_err(GpuEngineError::InvalidArgument)
    }

    pub(super) fn write_bytes_at(&mut self, base_ptr: u64, src: &[u8]) -> GpuResult<()> {
        let backend = self.backend()?;
        backend.make_current()?;
        unsafe { backend.copy_htod_disjoint(base_ptr, 0, src)? };
        Ok(())
    }

    pub(super) fn write_i32s_at(&mut self, base_ptr: u64, vals: &[i32]) -> GpuResult<()> {
        self.write_bytes_at(base_ptr, &layout::i32s_to_le_bytes(vals))
    }

    pub(super) fn wptr(&self, name: &str) -> GpuResult<u64> {
        self.weight_ptrs
            .get(name)
            .copied()
            .ok_or_else(|| GpuEngineError::WeightsNotLoaded(format!("tensor `{name}`")))
    }

    pub(super) fn wptr_opt(&self, name: &str) -> Option<u64> {
        self.weight_ptrs.get(name).copied()
    }

    pub(super) fn slot_ptr(&self, slot: TensorSlot) -> GpuResult<u64> {
        self.wptr(&slot.primary_name(self.config.model.quant_mode))
    }

    pub(super) fn slot_source_ptr(&self, slot: TensorSlot, idx: usize) -> GpuResult<u64> {
        let name = &slot.source_names(self.config.model.quant_mode)[idx];
        self.wptr(name)
    }

    fn dense_tensor_scale(&self, slot: TensorSlot) -> GpuResult<f32> {
        let name = slot.primary_name(self.config.model.quant_mode);
        self.tensor_scales.get(&name).copied().ok_or_else(|| {
            GpuEngineError::WeightsNotLoaded(format!("NVFP4 tensor scale for `{name}`"))
        })
    }

    pub(super) fn dense_w(&self, slot: TensorSlot) -> GpuResult<DenseW> {
        let mode = self.config.model.quant_mode;
        let layer = slot.layer();
        if let Some(layer) = layer {
            let fused = format!("model.llm.layers.{layer}.attn.qkv_rel_gate_fused.weight");
            if matches!(
                slot,
                TensorSlot::QProj { .. }
                    | TensorSlot::KProj { .. }
                    | TensorSlot::VProj { .. }
                    | TensorSlot::RelProj { .. }
                    | TensorSlot::GateAttn { .. }
            ) && let Some(base) = self.wptr_opt(&fused)
            {
                let (row_off, comp) = match slot {
                    TensorSlot::QProj { .. } => (0usize, 0usize),
                    TensorSlot::KProj { .. } => (3072, 1),
                    TensorSlot::VProj { .. } => (4096, 2),
                    TensorSlot::RelProj { .. } => (5120, 3),
                    _ => (5504, 4),
                };
                if mode.is_spark_full_nvfp4() {
                    let scale_base = self.wptr(&format!("{fused}_scale"))?;
                    let globals_name =
                        format!("model.llm.layers.{layer}.attn.qkv_rel_gate_fused.weight_globals");
                    let ts = self
                        .weight_globals_host
                        .get(&globals_name)
                        .and_then(|v| v.get(comp).copied())
                        .ok_or_else(|| {
                            GpuEngineError::WeightsNotLoaded(format!(
                                "fused globals for `{}`",
                                fused
                            ))
                        })?;
                    let scale_cols = layout::HIDDEN / 16;
                    let col_tiles = scale_cols.div_ceil(4);
                    let scale_swizzled_ptr = self
                        .wptr_opt(&format!("{fused}_scale#swz"))
                        .map(|b| b + ((row_off / 128) * col_tiles * 512) as u64)
                        .unwrap_or(0);
                    return Ok(DenseW {
                        ptr: base + (row_off * (layout::HIDDEN / 2)) as u64,
                        scale_ptr: scale_base + (row_off * (layout::HIDDEN / 16)) as u64,
                        scale_swizzled_ptr,
                        tensor_scale: ts,
                    });
                }
                return Ok(DenseW {
                    ptr: base + (row_off * layout::HIDDEN * 2) as u64,
                    scale_ptr: 0,
                    scale_swizzled_ptr: 0,
                    tensor_scale: 1.0,
                });
            }
        }
        let ptr = self.slot_ptr(slot)?;
        if slot.quant_dtype(mode) == WeightQuantDtype::NVFP4 {
            let scale_name = slot.source_names(mode)[1].clone();
            Ok(DenseW {
                ptr,
                scale_ptr: self.slot_source_ptr(slot, 1)?,
                scale_swizzled_ptr: self.wptr_opt(&format!("{scale_name}#swz")).unwrap_or(0),
                tensor_scale: self.dense_tensor_scale(slot)?,
            })
        } else {
            Ok(DenseW {
                ptr,
                scale_ptr: 0,
                scale_swizzled_ptr: 0,
                tensor_scale: 1.0,
            })
        }
    }

    pub(super) fn expert_w13(&self, layer: usize) -> GpuResult<ExpertW13> {
        let mode = self.config.model.quant_mode;
        let slot = TensorSlot::ExpertsW13 { layer };
        let primary = slot.primary_name(mode);
        let scale_name = slot.source_names(mode)[1].clone();
        Ok(ExpertW13 {
            gate: self.wptr(&format!("{primary}#gate"))?,
            up: self.wptr(&format!("{primary}#up"))?,
            gate_scale: self.wptr(&format!("{scale_name}#gate"))?,
            up_scale: self.wptr(&format!("{scale_name}#up"))?,
            ts: self.wptr_opt(&format!("{primary}#ts")).unwrap_or(0),
        })
    }

    pub(super) fn expert_w2(&self, layer: usize) -> GpuResult<ExpertW2> {
        let mode = self.config.model.quant_mode;
        let slot = TensorSlot::ExpertsW2 { layer };
        let primary = slot.primary_name(mode);
        Ok(ExpertW2 {
            ptr: self.slot_ptr(slot)?,
            scale_ptr: self.slot_source_ptr(slot, 1)?,
            ts: self.wptr_opt(&format!("{primary}#ts")).unwrap_or(0),
        })
    }

    pub(super) fn apply_green_ladder_cuda(&mut self, ladder: Gb10GreenCtxLadder) -> GpuResult<()> {
        let backend = self.backend()?;
        let (compute, decode) = ladder.sm_split();
        if ladder.is_mixed() && compute > 0 && decode > 0 {
            let plan = qwen4_kernels::backend::GreenContextPartitionPlan {
                compute_sms: compute as u32,
                decode_sms: decode as u32,
            };
            let pair = backend.create_green_context_pair(plan)?;
            let weights_ptr = self
                .weights_slab
                .as_ref()
                .map(|s| s.device_ptr())
                .unwrap_or(0);
            if weights_ptr != 0 {
                backend.set_raw_stream_l2_streaming(
                    pair.compute_stream_raw(),
                    weights_ptr,
                    STREAMING_WINDOW_BYTES,
                )?;
            }
            self.green_pair = Some(pair);
        } else {
            self.green_pair = None;
        }
        Ok(())
    }

    pub(super) fn capture_decode_graph_cuda(&mut self, bucket_b: usize) -> GpuResult<()> {
        if bucket_b == 0 || bucket_b > 8 {
            return Err(GpuEngineError::InvalidArgument(
                "decode graph buckets cover 1..=8 rows (wider batches use the grouped-MoE eager path)".into(),
            ));
        }
        self.backend()?.make_current()?;
        let prev = self
            .backend()?
            .set_stream_override(self.decode_stream());
        self.backend()?.begin_graph_capture()?;
        let req = ForwardReq {
            is_prefill: false,
            last_row_logits_only: false,
            batch: bucket_b,
            tokens_per_seq: 1,
            slot_base: 0,
            image_features: &[],
        };
        let res = self.launch_full_forward(&req);
        let graph = if res.is_ok() {
            let g = self.backend()?.end_graph_capture()?;
            qwen4_kernels::backend::global_kernel_coverage().record_cuda_graph_recapture();
            Some(g)
        } else {
            let _ = self.backend()?.end_graph_capture();
            None
        };
        res?;
        if let Some(g) = graph {
            self.graphs.insert(bucket_b, g);
        }
        self.backend()?.set_stream_override(prev);
        Ok(())
    }

    fn expert_skip_names(mode: QuantMode) -> HashSet<String> {
        let mut skip = HashSet::new();
        for layer in 0..24 {
            let slot = TensorSlot::ExpertsW13 { layer };
            let names = slot.source_names(mode);
            skip.insert(names[0].clone());
            skip.insert(names[1].clone());
        }
        skip
    }

    fn name_slot_map(mode: QuantMode) -> HashMap<String, TensorSlot> {
        let mut map = HashMap::new();
        for slot in TensorSlot::all_slots(mode, true, true, true) {
            for name in slot.source_names(mode) {
                map.insert(name, slot);
            }
        }
        map
    }

    fn build_expert_slabs(
        &self,
        mode: QuantMode,
        packed_by_layer: &[Vec<u8>],
        scales_by_layer: &[Vec<u8>],
        ts_by_primary: &HashMap<String, Vec<f32>>,
    ) -> GpuResult<ExpertSlabs> {
        let backend = self.backend()?;
        let mut gate_packed = Vec::new();
        let mut up_packed = Vec::new();
        let mut gate_scales = Vec::new();
        let mut up_scales = Vec::new();
        let mut ts_all: Vec<u8> = Vec::new();
        let mut inserts: Vec<(String, u64)> = Vec::new();
        let mut rel: Vec<RelEntry> = Vec::new();
        let mut ts_entries: Vec<(String, usize)> = Vec::new();
        for layer in 0..24usize {
            let slot = TensorSlot::ExpertsW13 { layer };
            let primary = slot.primary_name(mode);
            let scale_name = slot.source_names(mode)[1].clone();
            let (packed_row, scale_row) = match slot.quant_dtype(mode) {
                WeightQuantDtype::MXFP8 => (layout::HIDDEN, layout::HIDDEN / 32),
                _ => (layout::HIDDEN / 2, layout::HIDDEN / 16),
            };
            let (gp, up) = layout::split_fused_experts(
                &packed_by_layer[layer],
                layout::NUM_EXPERTS,
                layout::INTERMEDIATE,
                layout::INTERMEDIATE,
                packed_row,
            )
            .map_err(GpuEngineError::InvalidArgument)?;
            let (gs, us) = layout::split_fused_experts(
                &scales_by_layer[layer],
                layout::NUM_EXPERTS,
                layout::INTERMEDIATE,
                layout::INTERMEDIATE,
                scale_row,
            )
            .map_err(GpuEngineError::InvalidArgument)?;
            let go = gate_packed.len();
            let uo = up_packed.len();
            let gso = gate_scales.len();
            let uso = up_scales.len();
            gate_packed.extend_from_slice(&gp);
            up_packed.extend_from_slice(&up);
            gate_scales.extend_from_slice(&gs);
            up_scales.extend_from_slice(&us);
            let ts_off = ts_by_primary.contains_key(&primary).then_some(ts_all.len());
            if let Some(globals) = ts_by_primary.get(&primary) {
                ts_all.extend_from_slice(&layout::f32s_to_le_bytes(globals));
            }
            rel.push(RelEntry { primary, scale_name, gate_off: go, up_off: uo, gate_scale_off: gso, up_scale_off: uso, ts_off });
        }
        for layer in 0..24usize {
            let slot = TensorSlot::ExpertsW2 { layer };
            let primary = slot.primary_name(mode);
            if let Some(globals) = ts_by_primary.get(&primary) {
                let off = ts_all.len();
                ts_all.extend_from_slice(&layout::f32s_to_le_bytes(globals));
                ts_entries.push((primary, off));
            }
        }
        let alloc_copy = |bytes: &[u8]| -> GpuResult<Option<qwen4_kernels::backend::DeviceBuffer>> {
            if bytes.is_empty() {
                return Ok(None);
            }
            let mut buf = backend.alloc_device_bytes_vmm_or_raw(bytes.len())?;
            buf.copy_from_host(bytes)?;
            Ok(Some(buf))
        };
        let gate_slab = alloc_copy(&gate_packed)?;
        let up_slab = alloc_copy(&up_packed)?;
        let gate_scale_slab = alloc_copy(&gate_scales)?;
        let up_scale_slab = alloc_copy(&up_scales)?;
        let ts_slab = alloc_copy(&ts_all)?;
        let gate_base = gate_slab.as_ref().map(|b| b.device_ptr()).unwrap_or(0);
        let up_base = up_slab.as_ref().map(|b| b.device_ptr()).unwrap_or(0);
        let gs_base = gate_scale_slab.as_ref().map(|b| b.device_ptr()).unwrap_or(0);
        let us_base = up_scale_slab.as_ref().map(|b| b.device_ptr()).unwrap_or(0);
        let ts_base = ts_slab.as_ref().map(|b| b.device_ptr()).unwrap_or(0);
        for e in rel {
            let (primary, scale_name, ts_off) = (e.primary, e.scale_name, e.ts_off);
            inserts.push((format!("{primary}#gate"), gate_base + e.gate_off as u64));
            inserts.push((format!("{primary}#up"), up_base + e.up_off as u64));
            inserts.push((format!("{scale_name}#gate"), gs_base + e.gate_scale_off as u64));
            inserts.push((format!("{scale_name}#up"), us_base + e.up_scale_off as u64));
            if let Some(off) = ts_off {
                inserts.push((format!("{primary}#ts"), ts_base + off as u64));
            }
        }
        for (primary, off) in ts_entries {
            inserts.push((format!("{primary}#ts"), ts_base + off as u64));
        }
        Ok(ExpertSlabs {
            gate: gate_slab,
            up: up_slab,
            gate_scale: gate_scale_slab,
            up_scale: up_scale_slab,
            ts: ts_slab,
            inserts,
        })
    }

    pub(super) fn load_i2bin_into_slab_cuda(
        &mut self,
        reader: &inkling2_weights::I2BinReader,
    ) -> GpuResult<()> {
        let mode = reader
            .quant_mode()
            .unwrap_or(self.config.model.quant_mode);
        self.config.model.quant_mode = mode;
        let skip = Self::expert_skip_names(mode);
        let name_map = Self::name_slot_map(mode);
        let mut entries: Vec<(String, Vec<u8>)> = Vec::new();
        for m in &reader.header().tensors {
            if skip.contains(&m.name) {
                continue;
            }
            let raw = reader.tensor_bytes(&m.name)?;
            if m.dtype == inkling2_weights::I2BinDType::Nvfp4ScalesSwizzled {
                entries.push((format!("{}#swz", m.name), raw.to_vec()));
            }
            let bytes: Vec<u8> = if m.dtype == inkling2_weights::I2BinDType::Nvfp4ScalesSwizzled {
                let rows: usize = m.shape[..m.shape.len().saturating_sub(1)]
                    .iter()
                    .product();
                let cols = *m.shape.last().unwrap_or(&0);
                inkling2_weights::unswizzle_nvfp4_scales_128x4(raw, rows.max(1), cols)?
            } else if let Some(&slot) = name_map.get(&m.name) {
                if slot_is_converted(slot) {
                    convert_slot_bytes(slot, raw)?
                } else {
                    raw.to_vec()
                }
            } else {
                raw.to_vec()
            };
            entries.push((m.name.clone(), bytes));
        }
        let mut total = 0usize;
        for (_, b) in &entries {
            total += b.len().div_ceil(256) * 256;
        }
        let mut slab = self
            .backend()?
            .alloc_device_bytes_vmm_or_raw(total.max(1))?;
        let base = slab.device_ptr();
        let mut ptrs = HashMap::new();
        let mut off = 0usize;
        for (name, bytes) in &entries {
            slab.copy_from_host_at(off, bytes)?;
            ptrs.insert(name.clone(), base + off as u64);
            off += bytes.len().div_ceil(256) * 256;
        }
        self.tensor_scales.clear();
        self.weight_globals_host.clear();
        for m in &reader.header().tensors {
            if m.dtype == inkling2_weights::I2BinDType::Nvfp4Packed && m.tensor_scale != 0.0 {
                self.tensor_scales.insert(m.name.clone(), m.tensor_scale);
            }
            if m.dtype == inkling2_weights::I2BinDType::F32
                && m.name.contains("globals")
                && let Ok(vals) =
                    layout::bytes_to_f32s(reader.tensor_bytes(&m.name).unwrap_or(&[]))
            {
                self.weight_globals_host.insert(m.name.clone(), vals);
            }
        }
        let mut packed_by_layer: Vec<Vec<u8>> = Vec::with_capacity(24);
        let mut scales_by_layer: Vec<Vec<u8>> = Vec::with_capacity(24);
        let mut ts_by_primary: HashMap<String, Vec<f32>> = HashMap::new();
        for layer in 0..24usize {
            let slot13 = TensorSlot::ExpertsW13 { layer };
            let names13 = slot13.source_names(mode);
            packed_by_layer.push(reader.tensor_bytes(&names13[0])?.to_vec());
            let raw_scales = reader.tensor_bytes(&names13[1])?;
            match slot13.quant_dtype(mode) {
                WeightQuantDtype::MXFP8 => {
                    scales_by_layer.push(raw_scales.to_vec());
                }
                _ => {
                    let shape = reader
                        .tensor_meta(&names13[1])
                        .map(|t| t.shape.clone())
                        .unwrap_or_default();
                    let rows: usize = shape[..shape.len().saturating_sub(1)]
                        .iter()
                        .product::<usize>()
                        .max(1);
                    let cols = *shape.last().unwrap_or(&0);
                    scales_by_layer
                        .push(inkling2_weights::unswizzle_nvfp4_scales_128x4(
                            raw_scales, rows, cols,
                        )?);
                }
            }
            for slot in [
                TensorSlot::ExpertsW13 { layer },
                TensorSlot::ExpertsW2 { layer },
            ] {
                let primary = slot.primary_name(mode);
                let gname = format!("{primary}.globals");
                if let Some(ptr) = ptrs.get(&gname).copied() {
                    ptrs.insert(format!("{primary}#ts"), ptr);
                } else if let Some(vals) = self.weight_globals_host.get(&gname) {
                    ts_by_primary.insert(primary, vals.clone());
                }
            }
        }
        let slabs = self
            .build_expert_slabs(mode, &packed_by_layer, &scales_by_layer, &ts_by_primary)?;
        self.expert_gate_slab = slabs.gate;
        self.expert_up_slab = slabs.up;
        self.expert_gate_scale_slab = slabs.gate_scale;
        self.expert_up_scale_slab = slabs.up_scale;
        if slabs.ts.is_some() {
            self.expert_ts_slab = slabs.ts;
        }
        for (k, v) in slabs.inserts {
            ptrs.insert(k, v);
        }
        {
            let cross_a_name = TensorSlot::CrossPassQueries.primary_name(mode);
            let cross_b_name = TensorSlot::CrossPassKvQueries.primary_name(mode);
            let cross_a = layout::bytes_to_f32s(reader.tensor_bytes(&cross_a_name)?)
                .map_err(GpuEngineError::InvalidArgument)?;
            let cross_b = layout::bytes_to_f32s(reader.tensor_bytes(&cross_b_name)?)
                .map_err(GpuEngineError::InvalidArgument)?;
            let mut cross_all: Vec<u8> = Vec::new();
            let mut cross_inserts: Vec<(String, usize)> = Vec::new();
            let crow = |t: &[f32], r: usize, dst: &mut [f32]| {
                for (d, s) in dst.iter_mut().zip(
                    t.get(r * layout::HIDDEN..(r + 1) * layout::HIDDEN)
                        .unwrap_or(&[])
                        .iter(),
                ) {
                    *d = *s;
                }
            };
            for layer in 6..18usize {
                let i = layer - 6;
                let mut rows: Vec<f32> = vec![0.0f32; 4 * layout::HIDDEN];
                crow(&cross_a, 2 * i, &mut rows[0..layout::HIDDEN]);
                crow(&cross_b, 2 * i, &mut rows[layout::HIDDEN..2 * layout::HIDDEN]);
                crow(&cross_b, 2 * i + 1, &mut rows[2 * layout::HIDDEN..3 * layout::HIDDEN]);
                crow(&cross_a, 2 * i + 1, &mut rows[3 * layout::HIDDEN..4 * layout::HIDDEN]);
                cross_inserts.push((format!("cross_pass_queries.{layer}"), cross_all.len()));
                cross_all.extend_from_slice(&layout::f32s_to_le_bytes(&rows));
            }
            let mut cross_slab = self
                .backend()?
                .alloc_device_bytes_vmm_or_raw(cross_all.len().max(1))?;
            cross_slab.copy_from_host(&cross_all)?;
            let cross_base = cross_slab.device_ptr();
            for (k, off) in cross_inserts {
                ptrs.insert(k, cross_base + off as u64);
            }
            self.cross_pass_slab = Some(cross_slab);
        }
        self.load_host_copies_from_i2bin(reader, mode, &ptrs)?;
        self.weight_ptrs = ptrs;
        self.weights_slab = Some(slab);
        self.graphs.clear();
        Ok(())
    }

    pub(super) fn load_checkpoint_into_slab_cuda(
        &mut self,
        ckpt: &inkling2_weights::InklingCheckpoint,
    ) -> GpuResult<()> {
        let mode = ckpt.quant_mode();
        self.config.model.quant_mode = mode;
        let skip = Self::expert_skip_names(mode);
        let name_map = Self::name_slot_map(mode);
        let mut entries: Vec<(String, Vec<u8>)> = Vec::new();
        for name in ckpt.tensor_names() {
            if skip.contains(name) {
                continue;
            }
            let raw = ckpt.tensor_bytes_by_name(name)?;
            let bytes = match name_map.get(name) {
                Some(&slot) if slot_is_converted(slot) => convert_slot_bytes(slot, raw)?,
                _ => raw.to_vec(),
            };
            entries.push((name.to_string(), bytes));
        }
        {
            let present: HashSet<&str> = ckpt.tensor_names().iter().copied().collect();
            let mut dense_slots: Vec<(TensorSlot, usize)> = Vec::new();
            for layer in 0..24usize {
                for slot in [
                    TensorSlot::QProj { layer },
                    TensorSlot::KProj { layer },
                    TensorSlot::VProj { layer },
                    TensorSlot::RelProj { layer },
                    TensorSlot::GateAttn { layer },
                ] {
                    dense_slots.push((slot, layout::HIDDEN));
                }
                dense_slots.push((TensorSlot::OProj { layer }, layout::Q_DIM));
            }
            dense_slots.push((TensorSlot::LmHeadNvfp4, layout::HIDDEN));
            for (slot, cols) in dense_slots {
                if slot.quant_dtype(mode) != WeightQuantDtype::NVFP4 {
                    continue;
                }
                let scale_name = slot.source_names(mode)[1].clone();
                if !present.contains(scale_name.as_str()) {
                    continue;
                }
                let Ok(raw) = ckpt.slot_source_bytes(slot, 1) else {
                    continue;
                };
                let scale_cols = cols / 16;
                if scale_cols == 0 || raw.len() % scale_cols != 0 {
                    continue;
                }
                let rows = raw.len() / scale_cols;
                if let Ok(swizzled) =
                    inkling2_weights::swizzle_nvfp4_scales_128x4(raw, rows, scale_cols)
                {
                    entries.push((format!("{scale_name}#swz"), swizzled));
                }
            }
        }
        let mut total = 0usize;
        for (_, b) in &entries {
            total += b.len().div_ceil(256) * 256;
        }
        let mut slab = self
            .backend()?
            .alloc_device_bytes_vmm_or_raw(total.max(1))?;
        let base = slab.device_ptr();
        let mut ptrs = HashMap::new();
        let mut off = 0usize;
        for (name, bytes) in &entries {
            slab.copy_from_host_at(off, bytes)?;
            ptrs.insert(name.clone(), base + off as u64);
            off += bytes.len().div_ceil(256) * 256;
        }
        drop(entries);
        self.tensor_scales.clear();
        self.weight_globals_host.clear();
        let mut ts_by_primary: HashMap<String, Vec<f32>> = HashMap::new();
        for layer in 0..24usize {
            for slot in [
                TensorSlot::QProj { layer },
                TensorSlot::KProj { layer },
                TensorSlot::VProj { layer },
                TensorSlot::RelProj { layer },
                TensorSlot::GateAttn { layer },
                TensorSlot::OProj { layer },
            ] {
                if slot.quant_dtype(mode) == WeightQuantDtype::NVFP4 {
                    let g = ckpt.slot_global_scales(slot)?;
                    self.tensor_scales
                        .insert(slot.primary_name(mode), g.first().copied().unwrap_or(1.0));
                }
            }
            for slot in [
                TensorSlot::ExpertsW13 { layer },
                TensorSlot::ExpertsW2 { layer },
            ] {
                if slot.quant_dtype(mode) == WeightQuantDtype::NVFP4 {
                    let g = ckpt.slot_global_scales(slot)?;
                    ts_by_primary.insert(slot.primary_name(mode), g);
                }
            }
        }
        if mode.is_spark_full_nvfp4() {
            let g = ckpt.slot_global_scales(TensorSlot::LmHeadNvfp4)?;
            self.tensor_scales.insert(
                TensorSlot::LmHeadNvfp4.primary_name(mode),
                g.first().copied().unwrap_or(1.0),
            );
        }
        let mut packed_by_layer: Vec<Vec<u8>> = Vec::with_capacity(24);
        let mut scales_by_layer: Vec<Vec<u8>> = Vec::with_capacity(24);
        for layer in 0..24usize {
            let slot = TensorSlot::ExpertsW13 { layer };
            packed_by_layer.push(ckpt.slot_bytes(slot)?.to_vec());
            scales_by_layer.push(ckpt.slot_source_bytes(slot, 1)?.to_vec());
        }
        let slabs = self
            .build_expert_slabs(mode, &packed_by_layer, &scales_by_layer, &ts_by_primary)?;
        self.expert_gate_slab = slabs.gate;
        self.expert_up_slab = slabs.up;
        self.expert_gate_scale_slab = slabs.gate_scale;
        self.expert_up_scale_slab = slabs.up_scale;
        self.expert_ts_slab = slabs.ts;
        for (k, v) in slabs.inserts {
            ptrs.insert(k, v);
        }
        let cross_a = layout::bytes_to_f32s(ckpt.slot_bytes(TensorSlot::CrossPassQueries)?)
            .map_err(GpuEngineError::InvalidArgument)?;
        let cross_b = layout::bytes_to_f32s(ckpt.slot_bytes(TensorSlot::CrossPassKvQueries)?)
            .map_err(GpuEngineError::InvalidArgument)?;
        let mut cross_all: Vec<u8> = Vec::new();
        let mut cross_inserts: Vec<(String, usize)> = Vec::new();
        let crow = |t: &[f32], r: usize, dst: &mut [f32]| {
            for (d, s) in dst.iter_mut().zip(
                t.get(r * layout::HIDDEN..(r + 1) * layout::HIDDEN)
                    .unwrap_or(&[])
                    .iter(),
            ) {
                *d = *s;
            }
        };
        for layer in 6..18usize {
            let i = layer - 6;
            let mut rows: Vec<f32> = vec![0.0f32; 4 * layout::HIDDEN];
            crow(&cross_a, 2 * i, &mut rows[0..layout::HIDDEN]);
            crow(&cross_b, 2 * i, &mut rows[layout::HIDDEN..2 * layout::HIDDEN]);
            crow(&cross_b, 2 * i + 1, &mut rows[2 * layout::HIDDEN..3 * layout::HIDDEN]);
            crow(&cross_a, 2 * i + 1, &mut rows[3 * layout::HIDDEN..4 * layout::HIDDEN]);
            cross_inserts.push((format!("cross_pass_queries.{layer}"), cross_all.len()));
            cross_all.extend_from_slice(&layout::f32s_to_le_bytes(&rows));
        }
        let mut cross_slab = self
            .backend()?
            .alloc_device_bytes_vmm_or_raw(cross_all.len().max(1))?;
        cross_slab.copy_from_host(&cross_all)?;
        let cross_base = cross_slab.device_ptr();
        for (k, off) in cross_inserts {
            ptrs.insert(k, cross_base + off as u64);
        }
        self.cross_pass_slab = Some(cross_slab);
        self.load_host_copies_from_checkpoint(ckpt, mode)?;
        self.weight_ptrs = ptrs;
        self.weights_slab = Some(slab);
        self.graphs.clear();
        Ok(())
    }

    fn load_host_copies_from_i2bin(
        &mut self,
        reader: &inkling2_weights::I2BinReader,
        mode: QuantMode,
        _ptrs: &HashMap<String, u64>,
    ) -> GpuResult<()> {
        let bf16f = |name: &str| -> GpuResult<Vec<f32>> {
            let raw = reader.tensor_bytes(name)?;
            layout::bf16_to_f32_bytes(raw)
                .map_err(GpuEngineError::InvalidArgument)
                .and_then(|b| layout::bytes_to_f32s(&b).map_err(GpuEngineError::InvalidArgument))
        };
        if let Ok(pos) = bf16f(&TensorSlot::VisionPosEmbed.primary_name(mode)) {
            self.vision_pos_host = Some(pos);
        }
        use inkling2_weights::DFlash2Part;
        for layer in 0..5usize {
            for part in [
                DFlash2Part::AttentionConvBaseKernel,
                DFlash2Part::MlpConvBaseKernel,
            ] {
                let slot = TensorSlot::DFlash2Layer { layer, part };
                let name = slot.primary_name(mode);
                if let Ok(vals) = bf16f(&name) {
                    self.drafter_host_weights.insert(name, vals);
                }
            }
        }
        let rnn_name = TensorSlot::DSparkRnnProjWeight.primary_name(mode);
        if let Ok(vals) = bf16f(&rnn_name) {
            self.drafter_host_weights.insert(rnn_name, vals);
        }
        let bias_name = TensorSlot::DSparkRnnProjBias.primary_name(mode);
        if let Ok(raw) = reader.tensor_bytes(&bias_name)
            && let Ok(vals) = layout::bytes_to_f32s(raw)
        {
            self.drafter_host_weights.insert(bias_name, vals);
        }
        Ok(())
    }

    fn load_host_copies_from_checkpoint(
        &mut self,
        ckpt: &inkling2_weights::InklingCheckpoint,
        mode: QuantMode,
    ) -> GpuResult<()> {
        let bf16f = |bytes: &[u8]| -> GpuResult<Vec<f32>> {
            layout::bf16_to_f32_bytes(bytes)
                .map_err(GpuEngineError::InvalidArgument)
                .and_then(|b| layout::bytes_to_f32s(&b).map_err(GpuEngineError::InvalidArgument))
        };
        if let Ok(raw) = ckpt.slot_bytes(TensorSlot::VisionPosEmbed)
            && let Ok(pos) = bf16f(raw)
        {
            self.vision_pos_host = Some(pos);
        }
        use inkling2_weights::DFlash2Part;
        for layer in 0..5usize {
            for part in [
                DFlash2Part::AttentionConvBaseKernel,
                DFlash2Part::MlpConvBaseKernel,
            ] {
                let slot = TensorSlot::DFlash2Layer { layer, part };
                let name = slot.primary_name(mode);
                if let Ok(raw) = ckpt.slot_bytes(slot)
                    && let Ok(vals) = bf16f(raw)
                {
                    self.drafter_host_weights.insert(name, vals);
                }
            }
        }
        let rnn_name = TensorSlot::DSparkRnnProjWeight.primary_name(mode);
        if let Ok(raw) = ckpt.slot_bytes(TensorSlot::DSparkRnnProjWeight)
            && let Ok(vals) = bf16f(raw)
        {
            self.drafter_host_weights.insert(rnn_name, vals);
        }
        Ok(())
    }
}
