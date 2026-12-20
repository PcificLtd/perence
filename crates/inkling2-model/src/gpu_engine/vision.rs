use inkling2_core::Inkling2VisionConfig;
use inkling2_weights::{TensorSlot, VisionPart};

use super::cuda::kp;
use super::forward::GemvReq;
use super::layout;
use super::{GpuEngineError, GpuResult, InklingGpuEngine};

pub(super) const VISION_MAX_TOKENS: usize = 8192;
pub(super) const VISION_MAX_TILES: usize = 2048;
const VH: usize = 1024;
const VHEADS: usize = 16;
const VHD: usize = 64;
const VINTER: usize = 4096;
const PATCH_DIM: usize = 1200;

fn align256(v: usize) -> usize {
    v.div_ceil(256) * 256
}

#[derive(Debug, Clone, Copy)]
struct VisLayout {
    patch_f32: usize,
    patch_bf16: usize,
    tokens_f32: usize,
    tokens_bf16: usize,
    norm_bf16: usize,
    q_bf16: usize,
    k_bf16: usize,
    v_bf16: usize,
    attn_bf16: usize,
    o_f32: usize,
    o_bf16: usize,
    next_bf16: usize,
    mid_f32: usize,
    mid_bf16: usize,
    bias_bf16: usize,
    merged_bf16: usize,
    out_f32: usize,
    pos_y: usize,
    pos_x: usize,
    identity1024: usize,
    total: usize,
}

fn vis_layout() -> VisLayout {
    let t = VISION_MAX_TOKENS + 1;
    let tiles = VISION_MAX_TILES;
    let mut cur = 0usize;
    let mut take = |bytes: usize| {
        let off = cur;
        cur = align256(cur + bytes);
        off
    };
    let patch_f32 = take(t * PATCH_DIM * 4);
    let patch_bf16 = take(t * PATCH_DIM * 2);
    let tokens_f32 = take(t * VH * 4);
    let tokens_bf16 = take(t * VH * 2);
    let norm_bf16 = take(t * VH * 2);
    let q_bf16 = take(t * VH * 2);
    let k_bf16 = take(t * VH * 2);
    let v_bf16 = take(t * VH * 2);
    let attn_bf16 = take(t * VH * 2);
    let o_f32 = take(t * VH * 4);
    let o_bf16 = take(t * VH * 2);
    let next_bf16 = take(t * VH * 2);
    let mid_f32 = take(t * VINTER * 4);
    let mid_bf16 = take(t * VINTER * 2);
    let bias_bf16 = take(t * VH * 2);
    let merged_bf16 = take(tiles * 4 * VH * 2);
    let out_f32 = take(tiles * 2304 * 4);
    let pos_y = take(t * 4);
    let pos_x = take(t * 4);
    let identity1024 = take(VH * VH * 2);
    VisLayout {
        patch_f32,
        patch_bf16,
        tokens_f32,
        tokens_bf16,
        norm_bf16,
        q_bf16,
        k_bf16,
        v_bf16,
        attn_bf16,
        o_f32,
        o_bf16,
        next_bf16,
        mid_f32,
        mid_bf16,
        bias_bf16,
        merged_bf16,
        out_f32,
        pos_y,
        pos_x,
        identity1024,
        total: cur,
    }
}

pub(super) const VISION_SLAB_BYTES: usize = 512 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
struct BiasAddReq {
    x: u64,
    bias_ptr: u64,
    out: u64,
    t: usize,
    dim: usize,
}

impl InklingGpuEngine {
    fn dump_vision_stage(&self, ptr: u64, elems: usize, bf16: bool) -> GpuResult<()> {
        let Ok(path) = std::env::var("PERENCE_VISION_DUMP") else {
            return Ok(());
        };
        let bytes = if bf16 {
            self.read_bytes_at(ptr, elems * 2)?
        } else {
            self.read_bytes_at(ptr, elems * 4)?
        };
        let mut out: Vec<f32> = Vec::with_capacity(elems);
        if bf16 {
            for c in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes([c[0], c[1]]) as u32;
                out.push(f32::from_bits(bits << 16));
            }
        } else {
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| GpuEngineError::InvalidArgument(format!("vision dump: {e}")))?;
        for v in &out {
            f.write_all(&v.to_le_bytes())
                .map_err(|e| GpuEngineError::InvalidArgument(format!("vision dump: {e}")))?;
        }
        Ok(())
    }

    fn vis_ptr(&self, off: usize) -> u64 {
        self.vision_slab
            .as_ref()
            .map(|s| s.device_ptr() + off as u64)
            .unwrap_or(0)
    }

    fn bf16_to_f32_identity_1024(
        &self,
        stream: *mut std::ffi::c_void,
        vl: &VisLayout,
        x: u64,
        y: u64,
        rows: usize,
    ) -> GpuResult<()> {
        self.launch_bf16_gemm_or_gemv(stream, &GemvReq { w: self.vis_ptr(vl.identity1024), x, y, n: VH as i32, k: VH as i32 }, rows)
    }

    fn upload_tiled_bias(
        &mut self,
        vl: &VisLayout,
        bias_ptr: u64,
        dim: usize,
        t: usize,
    ) -> GpuResult<u64> {
        let raw = self.read_bytes_at(bias_ptr, dim * 2)?;
        let mut tiled = Vec::with_capacity(t * dim * 2);
        for _ in 0..t {
            tiled.extend_from_slice(&raw);
        }
        let dst = self.vis_ptr(vl.bias_bf16);
        self.write_bytes_at(dst, &tiled)?;
        Ok(dst)
    }

    fn bias_add_bf16(
        &mut self,
        stream: *mut std::ffi::c_void,
        vl: &VisLayout,
        req: &BiasAddReq,
    ) -> GpuResult<()> {
        let bias = self.upload_tiled_bias(vl, req.bias_ptr, req.dim, req.t)?;
        let ones = self.scratch_ptr(self.layout().ones_f32);
        let (mut px, mut py, mut pls, mut po) = (req.x, bias, ones, req.out);
        let (mut nn, mut dd) = ((req.t * req.dim) as i32, req.dim as i32);
        let blocks = (((req.t * req.dim) as u32).div_ceil(256)).max(1);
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

    pub(super) fn encode_vision_cuda(
        &mut self,
        patches: &[f32],
        patch_dim: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> GpuResult<Vec<f32>> {
        let cfg = Inkling2VisionConfig::inkling2_vision();
        let eps = cfg.layer_norm_eps;
        let t = grid_h * grid_w;
        let tiles = (grid_h / 2) * (grid_w / 2);
        if patch_dim != PATCH_DIM {
            return Err(GpuEngineError::InvalidArgument(format!(
                "CUDA vision expects patch_dim {PATCH_DIM} (3*20*20), got {patch_dim}; \
                 the CPU fallback accepts arbitrary row widths"
            )));
        }
        if !grid_h.is_multiple_of(2) || !grid_w.is_multiple_of(2) {
            return Err(GpuEngineError::InvalidArgument(
                "vision grid must be even for the 2x2 merger".into(),
            ));
        }
        if patches.len() / patch_dim != t {
            return Err(GpuEngineError::InvalidArgument(format!(
                "patch rows {} do not match grid {grid_h}x{grid_w}={t}",
                patches.len() / patch_dim
            )));
        }
        if t > VISION_MAX_TOKENS || tiles > VISION_MAX_TILES {
            return Err(GpuEngineError::InvalidArgument(format!(
                "vision tokens {t} / tiles {tiles} exceed CUDA caps {VISION_MAX_TOKENS}/{VISION_MAX_TILES}"
            )));
        }
        let vl = vis_layout();
        if vl.total > VISION_SLAB_BYTES {
            return Err(GpuEngineError::InvalidArgument(
                "vision workspace layout exceeds slab".into(),
            ));
        }
        let mode = self.config.model.quant_mode;
        let vslot = |layer: usize, part: VisionPart| TensorSlot::VisionLayer { layer, part };
        self.backend()?.make_current()?;
        let prev = self
            .backend()?
            .set_stream_override(self.compute_stream());
        let stream = self.compute_stream();
        let result = self.encode_vision_inner(stream, &vl, patches, eps, grid_h, grid_w, t, tiles, mode, vslot);
        self.backend()?.set_stream_override(prev);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_vision_inner(
        &mut self,
        stream: *mut std::ffi::c_void,
        vl: &VisLayout,
        patches: &[f32],
        eps: f32,
        grid_h: usize,
        grid_w: usize,
        t: usize,
        tiles: usize,
        mode: inkling2_core::QuantMode,
        vslot: impl Fn(usize, VisionPart) -> TensorSlot,
    ) -> GpuResult<Vec<f32>> {
        let _ = mode;
        {
            let mut ident = vec![0u8; VH * VH * 2];
            for i in 0..VH {
                let off = (i * VH + i) * 2;
                ident[off..off + 2].copy_from_slice(&0x3f80u16.to_le_bytes());
            }
            self.write_bytes_at(self.vis_ptr(vl.identity1024), &ident)?;
        }
        self.write_bytes_at(
            self.vis_ptr(vl.patch_f32),
            &layout::f32s_to_le_bytes(patches),
        )?;
        self.f32_to_bf16_launch(
            stream,
            self.vis_ptr(vl.patch_f32),
            self.vis_ptr(vl.patch_bf16),
            t * PATCH_DIM,
        )?;
        let patch_w = self.slot_ptr(TensorSlot::VisionPatchEmbed)?;
        let s = t + 1;
        self.launch_bf16_gemm_or_gemv(stream, &GemvReq { w: patch_w, x: self.vis_ptr(vl.patch_bf16), y: self.vis_ptr(vl.tokens_f32) + (VH * 4) as u64, n: VH as i32, k: PATCH_DIM as i32 }, t)?;
        self.backend()?.synchronize()?;
        let pos_grid = self.vision_pos_host.as_ref().ok_or_else(|| {
            GpuEngineError::WeightsNotLoaded(
                "vision positional embedding host copy (load checkpoint or i2bin first)".into(),
            )
        })?;
        let pos = crate::cpu_ref::bilinear_grid(pos_grid, 32, 32, VH, grid_h, grid_w)?;
        let mut patch_tokens = self.read_f32s_at(self.vis_ptr(vl.tokens_f32) + (VH * 4) as u64, t * VH)?;
        for i in 0..t * VH {
            patch_tokens[i] += pos[i];
        }
        let bf16_row = |ptr: u64| -> GpuResult<Vec<f32>> {
            let raw = self.read_bytes_at(ptr, VH * 2)?;
            Ok(raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect())
        };
        let class_row = bf16_row(self.slot_ptr(TensorSlot::VisionClassEmbed)?)?;
        let cls_pos_row = bf16_row(self.slot_ptr(TensorSlot::VisionClsPosEmbed)?)?;
        let mut tokens = Vec::with_capacity(s * VH);
        for c in 0..VH {
            tokens.push(class_row[c] + cls_pos_row[c]);
        }
        tokens.extend_from_slice(&patch_tokens);
        self.write_bytes_at(
            self.vis_ptr(vl.tokens_f32),
            &layout::f32s_to_le_bytes(&tokens),
        )?;
        self.dump_vision_stage(self.vis_ptr(vl.tokens_f32), s * VH, false)?;
        {
            let (mut px, mut pw, mut pb, mut po) = (
                self.vis_ptr(vl.tokens_f32),
                self.slot_ptr(TensorSlot::VisionLnPreWeight)?,
                self.slot_ptr(TensorSlot::VisionLnPreBias)?,
                self.vis_ptr(vl.norm_bf16),
            );
            let (mut e, mut d, mut tt2) = (eps, VH as i32, s as i32);
            unsafe {
                let mut args = [
                    kp(&mut px),
                    kp(&mut pw),
                    kp(&mut pb),
                    kp(&mut po),
                    kp(&mut e),
                    kp(&mut d),
                    kp(&mut tt2),
                ];
                self.launch(
                    "vit_layernorm_f32_bf16",
                    (s as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
        }
        self.bf16_to_f32_identity_1024(
            stream,
            vl,
            self.vis_ptr(vl.norm_bf16),
            self.vis_ptr(vl.tokens_f32),
            s,
        )?;
        self.dump_vision_stage(self.vis_ptr(vl.norm_bf16), s * VH, true)?;

        let tt = s as i32;
        let dd = VH as i32;
        for layer in 0..cfg_layers() {
            self.f32_to_bf16_launch(
                stream,
                self.vis_ptr(vl.tokens_f32),
                self.vis_ptr(vl.tokens_bf16),
                s * VH,
            )?;
            {
                let (mut px, mut pw, mut pb, mut po) = (
                    self.vis_ptr(vl.tokens_f32),
                    self.slot_ptr(vslot(layer, VisionPart::Ln1Weight))?,
                    self.slot_ptr(vslot(layer, VisionPart::Ln1Bias))?,
                    self.vis_ptr(vl.norm_bf16),
                );
                let (mut e, mut d, mut tt2) = (eps, dd, tt);
                unsafe {
                    let mut args = [
                        kp(&mut px),
                        kp(&mut pw),
                        kp(&mut pb),
                        kp(&mut po),
                        kp(&mut e),
                        kp(&mut d),
                        kp(&mut tt2),
                    ];
                    self.launch(
                        "vit_layernorm_f32_bf16",
                        (s as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            for (part_w, part_b, out_off) in [
                (VisionPart::AttnQWeight, VisionPart::AttnQBias, vl.q_bf16),
                (VisionPart::AttnKWeight, VisionPart::AttnKBias, vl.k_bf16),
                (VisionPart::AttnVWeight, VisionPart::AttnVBias, vl.v_bf16),
            ] {
                let w = self.slot_ptr(vslot(layer, part_w))?;
                self.launch_bf16_gemm_or_gemv(stream, &GemvReq { w, x: self.vis_ptr(vl.norm_bf16), y: self.vis_ptr(vl.o_f32), n: VH as i32, k: VH as i32 }, s)?;
                self.f32_to_bf16_launch(
                    stream,
                    self.vis_ptr(vl.o_f32),
                    self.vis_ptr(vl.attn_bf16),
                    s * VH,
                )?;
                let bias = self.slot_ptr(vslot(layer, part_b))?;
                self.bias_add_bf16(stream, vl, &BiasAddReq { x: self.vis_ptr(vl.attn_bf16), bias_ptr: bias, out: self.vis_ptr(out_off), t: s, dim: VH })?;
            }
            {
                let (patch_y, patch_x) = layout::vision_pos_arrays(grid_h, grid_w);
                let mut pos_y = Vec::with_capacity(s);
                let mut pos_x = Vec::with_capacity(s);
                pos_y.push(0);
                pos_x.push(0);
                pos_y.extend(patch_y.iter().map(|v| v + 1));
                pos_x.extend(patch_x.iter().map(|v| v + 1));
                self.write_i32s_at(self.vis_ptr(vl.pos_y), &pos_y)?;
                self.write_i32s_at(self.vis_ptr(vl.pos_x), &pos_x)?;
                let (mut pq, mut pk, mut py, mut px) = (
                    self.vis_ptr(vl.q_bf16),
                    self.vis_ptr(vl.k_bf16),
                    self.vis_ptr(vl.pos_y),
                    self.vis_ptr(vl.pos_x),
                );
                let (mut theta, mut hh, mut dim, mut tt2) =
                    (10000.0f32, VHEADS as i32, VHD as i32, tt);
                unsafe {
                    let mut args = [
                        kp(&mut pq),
                        kp(&mut pk),
                        kp(&mut py),
                        kp(&mut px),
                        kp(&mut theta),
                        kp(&mut hh),
                        kp(&mut dim),
                        kp(&mut tt2),
                    ];
                    self.launch(
                        "vit_axial_rope_2d",
                        ((s * VHEADS) as u32, 1, 2),
                        (128, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            {
                let (mut pq, mut pk, mut pv, mut po) = (
                    self.vis_ptr(vl.q_bf16),
                    self.vis_ptr(vl.k_bf16),
                    self.vis_ptr(vl.v_bf16),
                    self.vis_ptr(vl.attn_bf16),
                );
                let (mut tt2, mut hh, mut dim) = (tt, VHEADS as i32, VHD as i32);
                unsafe {
                    let mut args = [
                        kp(&mut pq),
                        kp(&mut pk),
                        kp(&mut pv),
                        kp(&mut po),
                        kp(&mut tt2),
                        kp(&mut hh),
                        kp(&mut dim),
                    ];
                    self.launch(
                        "vit_flash_attn_bf16",
                        ((s * VHEADS) as u32, 1, 1),
                        (128, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            {
                let w = self.slot_ptr(vslot(layer, VisionPart::AttnOWeight))?;
                self.launch_bf16_gemm_or_gemv(stream, &GemvReq { w, x: self.vis_ptr(vl.attn_bf16), y: self.vis_ptr(vl.o_f32), n: VH as i32, k: VH as i32 }, s)?;
                self.f32_to_bf16_launch(
                    stream,
                    self.vis_ptr(vl.o_f32),
                    self.vis_ptr(vl.o_bf16),
                    s * VH,
                )?;
                let bias = self.slot_ptr(vslot(layer, VisionPart::AttnOBias))?;
                self.bias_add_bf16(stream, vl, &BiasAddReq { x: self.vis_ptr(vl.o_bf16), bias_ptr: bias, out: self.vis_ptr(vl.attn_bf16), t: s, dim: VH })?;
                let (mut px, mut py, mut pls, mut po) = (
                    self.vis_ptr(vl.tokens_bf16),
                    self.vis_ptr(vl.attn_bf16),
                    self.slot_ptr(vslot(layer, VisionPart::Ls1Gamma))?,
                    self.vis_ptr(vl.next_bf16),
                );
                let (mut nn, mut dd2) = ((s * VH) as i32, dd);
                let blocks = (((s * VH) as u32).div_ceil(256)).max(1);
                unsafe {
                    let mut args = [
                        kp(&mut px),
                        kp(&mut py),
                        kp(&mut pls),
                        kp(&mut po),
                        kp(&mut nn),
                        kp(&mut dd2),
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
            self.bf16_to_f32_identity_1024(
                stream,
                vl,
                self.vis_ptr(vl.next_bf16),
                self.vis_ptr(vl.tokens_f32),
                s,
            )?;
            {
                let (mut px, mut pw, mut pb, mut po) = (
                    self.vis_ptr(vl.tokens_f32),
                    self.slot_ptr(vslot(layer, VisionPart::Ln2Weight))?,
                    self.slot_ptr(vslot(layer, VisionPart::Ln2Bias))?,
                    self.vis_ptr(vl.norm_bf16),
                );
                let (mut e, mut d, mut tt2) = (eps, dd, tt);
                unsafe {
                    let mut args = [
                        kp(&mut px),
                        kp(&mut pw),
                        kp(&mut pb),
                        kp(&mut po),
                        kp(&mut e),
                        kp(&mut d),
                        kp(&mut tt2),
                    ];
                    self.launch(
                        "vit_layernorm_f32_bf16",
                        (s as u32, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
            {
                let w = self.slot_ptr(vslot(layer, VisionPart::MlpFcWeight))?;
                self.launch_bf16_gemm_or_gemv(stream, &GemvReq { w, x: self.vis_ptr(vl.norm_bf16), y: self.vis_ptr(vl.mid_f32), n: VINTER as i32, k: VH as i32 }, s)?;
                self.f32_to_bf16_launch(
                    stream,
                    self.vis_ptr(vl.mid_f32),
                    self.vis_ptr(vl.mid_bf16),
                    s * VINTER,
                )?;
                let (mut px, mut pb, mut po) = (
                    self.vis_ptr(vl.mid_bf16),
                    self.slot_ptr(vslot(layer, VisionPart::MlpFcBias))?,
                    self.vis_ptr(vl.mid_bf16),
                );
                let (mut nn, mut dd2) = ((s * VINTER) as i32, VINTER as i32);
                let blocks = (((s * VINTER) as u32).div_ceil(256)).max(1);
                unsafe {
                    let mut args = [
                        kp(&mut px),
                        kp(&mut pb),
                        kp(&mut po),
                        kp(&mut nn),
                        kp(&mut dd2),
                    ];
                    self.launch(
                        "vit_gelu_bias",
                        (blocks, 1, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
                let w = self.slot_ptr(vslot(layer, VisionPart::MlpProjWeight))?;
                self.launch_bf16_gemm_or_gemv(stream, &GemvReq { w, x: self.vis_ptr(vl.mid_bf16), y: self.vis_ptr(vl.o_f32), n: VH as i32, k: VINTER as i32 }, s)?;
                self.f32_to_bf16_launch(
                    stream,
                    self.vis_ptr(vl.o_f32),
                    self.vis_ptr(vl.o_bf16),
                    s * VH,
                )?;
                let bias = self.slot_ptr(vslot(layer, VisionPart::MlpProjBias))?;
                self.bias_add_bf16(stream, vl, &BiasAddReq { x: self.vis_ptr(vl.o_bf16), bias_ptr: bias, out: self.vis_ptr(vl.attn_bf16), t: s, dim: VH })?;
                let (mut px, mut py, mut pls, mut po) = (
                    self.vis_ptr(vl.next_bf16),
                    self.vis_ptr(vl.attn_bf16),
                    self.slot_ptr(vslot(layer, VisionPart::Ls2Gamma))?,
                    self.vis_ptr(vl.tokens_bf16),
                );
                let (mut nn, mut dd2) = ((s * VH) as i32, dd);
                let blocks = (((s * VH) as u32).div_ceil(256)).max(1);
                unsafe {
                    let mut args = [
                        kp(&mut px),
                        kp(&mut py),
                        kp(&mut pls),
                        kp(&mut po),
                        kp(&mut nn),
                        kp(&mut dd2),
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
            self.bf16_to_f32_identity_1024(
                stream,
                vl,
                self.vis_ptr(vl.tokens_bf16),
                self.vis_ptr(vl.tokens_f32),
                s,
            )?;
            if layer == 0 || layer == cfg_layers() - 1 {
                self.dump_vision_stage(self.vis_ptr(vl.tokens_f32), s * VH, false)?;
            }
        }
        {
            let (mut pin, mut pout) = (
                self.vis_ptr(vl.tokens_bf16) + (VH * 2) as u64,
                self.vis_ptr(vl.merged_bf16),
            );
            let (mut hh, mut ww, mut cc) = (grid_h as i32, grid_w as i32, VH as i32);
            let total = tiles * 4 * VH;
            let blocks = ((total as u32).div_ceil(256)).max(1);
            unsafe {
                let mut args = [
                    kp(&mut pin),
                    kp(&mut pout),
                    kp(&mut hh),
                    kp(&mut ww),
                    kp(&mut cc),
                ];
                self.launch(
                    "vit_2x2_merge",
                    (blocks, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
        }
        self.dump_vision_stage(self.vis_ptr(vl.merged_bf16), tiles * 4 * VH, true)?;
        {
            let w = self.slot_ptr(TensorSlot::VisionProjIn)?;
            self.launch_bf16_gemm_or_gemv(stream, &GemvReq { w, x: self.vis_ptr(vl.merged_bf16), y: self.vis_ptr(vl.mid_f32), n: 4096, k: 4096 }, tiles)?;
            self.f32_to_bf16_launch(
                stream,
                self.vis_ptr(vl.mid_f32),
                self.vis_ptr(vl.mid_bf16),
                tiles * 4096,
            )?;
            let zeros = vec![0u8; 4096 * 4];
            let zeros_ptr = self.vis_ptr(vl.bias_bf16);
            self.write_bytes_at(zeros_ptr, &zeros)?;
            let (mut px, mut pb, mut po) = (
                self.vis_ptr(vl.mid_bf16),
                zeros_ptr,
                self.vis_ptr(vl.mid_bf16),
            );
            let (mut nn, mut dd2) = ((tiles * 4096) as i32, 4096i32);
            let blocks = (((tiles * 4096) as u32).div_ceil(256)).max(1);
            unsafe {
                let mut args = [
                    kp(&mut px),
                    kp(&mut pb),
                    kp(&mut po),
                    kp(&mut nn),
                    kp(&mut dd2),
                ];
                self.launch(
                    "vit_gelu_bias",
                    (blocks, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
            self.dump_vision_stage(self.vis_ptr(vl.mid_bf16), tiles * 4096, true)?;
            let w = self.slot_ptr(TensorSlot::VisionProjOut)?;
            self.launch_bf16_gemm_or_gemv(stream, &GemvReq { w, x: self.vis_ptr(vl.mid_bf16), y: self.vis_ptr(vl.out_f32), n: 2304, k: 4096 }, tiles)?;
        }
        self.backend()?.synchronize()?;
        self.read_f32s_at(self.vis_ptr(vl.out_f32), tiles * 2304)
    }
}

fn cfg_layers() -> usize {
    Inkling2VisionConfig::inkling2_vision().num_hidden_layers
}
