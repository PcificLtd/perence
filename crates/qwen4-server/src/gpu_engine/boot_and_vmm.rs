use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use qwen4_cache::{
    DEFAULT_MAX_HOST_BYTES, ToolStateBank,
};
use qwen4_core::{
    FULL_ATTENTION_INTERVAL, HIDDEN_SIZE, KvCacheDType,
    NUM_EXPERTS, NUM_LAYERS, VOCAB_SIZE,
};
use qwen4_kernels::backend::{
    CudaEvent, ElasticVmmKvPool, HostNumaVmmBuffer,
    PinnedHostBuffer, UmaDeviceOrVmmBuffer,
};
use qwen4_kernels::{
    CapturedGraph, ComputeBackend, CudaBackend, CudaFunction, DeviceBuffer, encode_fp8_e4m3, encode_nvfp4_e2m1,
};
use qwen4_weights::flat_image::{drop_file_page_cache, stream_flat_payload_pipelined};
use qwen4_weights::{
    EngramCachePolicy, FlatDType, FlatImageHeader, FlatImageLayout, FlatLoadMode, LoadFilter, MmapHugeAnon, SafetensorsIndex, SsdEngramRuntime, WeightsError,
    read_flat_image_header, save_flat_payload_atomic, swizzle_nvfp4_scales_128x4,
};
use serde::Deserialize;
use tracing::{info, warn};

use crate::qwen4_tokenizer::Qwen4Tokenizer;
use crate::qwen4_vision::{
    VIT_HIDDEN_SIZE, VIT_NUM_POS_EMBED, VisionEncoderGpu, flat_header_has_vision,
    vit_tensor_specs,
};
use super::*;
use super::config_and_types::*;
use super::config_and_types::cuda_reexports::*;
use super::scheduler::*;
use super::prefix_and_caches::*;
use super::spec_and_grammar::*;
use super::spec_and_grammar::cuda_reexports::*;
use super::green_ctx_and_l2::*;
use super::green_ctx_and_l2::cuda_reexports::*;
use super::qsa::*;
use super::qsa::cuda_reexports::*;
use super::moe_and_layers::*;


pub(in crate::gpu_engine) struct RecurrentCheckpointBank {
    pub(in crate::gpu_engine) conv_ckpts: DeviceBuffer,
    pub(in crate::gpu_engine) replay_kv_pool: DeviceBuffer,
    pub(in crate::gpu_engine) replay_gb_pool: DeviceBuffer,
    pub(in crate::gpu_engine) ple_conv_pre: Option<DeviceBuffer>,
    pub(in crate::gpu_engine) ple_conv_row0: Option<DeviceBuffer>,
    pub(in crate::gpu_engine) ple_conv_primary: Option<DeviceBuffer>,
    pub(in crate::gpu_engine) ple_conv_alt7: Option<DeviceBuffer>,
    pub(in crate::gpu_engine) num_linear_layers: usize,
}

impl RecurrentCheckpointBank {
    pub(in crate::gpu_engine) fn new(backend: &CudaBackend, num_linear_layers: usize, has_ple: bool) -> Result<Self> {
        let conv_ckpts = backend
            .alloc_device_bytes_raw(
                REPLAY_BANK_SLOTS * num_linear_layers * GDN_CONV_STATE_BYTES,
            )
            .context("alloc V9 conv_ckpts")?;
        let replay_kv_pool = backend
            .alloc_device_bytes_raw(
                num_linear_layers * REPLAY_BANK_SLOTS * REPLAY_KV_STEP_BYTES,
            )
            .context("alloc V9 replay_kv_pool")?;
        let replay_gb_pool = backend
            .alloc_device_bytes_raw(
                num_linear_layers * REPLAY_BANK_SLOTS * REPLAY_GB_STEP_BYTES,
            )
            .context("alloc V9 replay_gb_pool")?;
        let alloc_ple = |label: &str| -> Result<Option<DeviceBuffer>> {
            if has_ple {
                Ok(Some(
                    backend
                        .alloc_device_bytes_raw(PLE_CONV_STATE_BYTES)
                        .with_context(|| format!("alloc {label}"))?,
                ))
            } else {
                Ok(None)
            }
        };
        let ple_conv_pre = alloc_ple("PLE pre-verify conv_state backup")?;
        let ple_conv_row0 = alloc_ple("PLE tree row0 conv_state")?;
        let ple_conv_primary = alloc_ple("PLE tree primary conv_state")?;
        let ple_conv_alt7 = alloc_ple("PLE tree alt7 conv_state")?;
        Ok(Self {
            conv_ckpts,
            replay_kv_pool,
            replay_gb_pool,
            ple_conv_pre,
            ple_conv_row0,
            ple_conv_primary,
            ple_conv_alt7,
            num_linear_layers,
        })
    }

    #[inline]
    pub(in crate::gpu_engine) fn conv_layer_base(&self, lin_idx: usize) -> u64 {
        self.conv_ckpts.device_ptr() + (lin_idx * GDN_CONV_STATE_BYTES) as u64
    }

    #[inline]
    pub(in crate::gpu_engine) fn conv_slot_stride_elems(&self) -> usize {
        self.num_linear_layers * 8192 * 3
    }

    #[inline]
    pub(in crate::gpu_engine) fn replay_kv_layer_base(&self, lin_idx: usize) -> u64 {
        self.replay_kv_pool.device_ptr()
            + (lin_idx * REPLAY_BANK_SLOTS * REPLAY_KV_STEP_BYTES) as u64
    }

    #[inline]
    pub(in crate::gpu_engine) fn replay_gb_layer_base(&self, lin_idx: usize) -> u64 {
        self.replay_gb_pool.device_ptr()
            + (lin_idx * REPLAY_BANK_SLOTS * REPLAY_GB_STEP_BYTES) as u64
    }

    /// Saves only Layer-1 PLE `conv_state` (288 KiB async DtoD, ~0.16 us) prior to a V9
    /// ping-pong verify step; GDN SSM stays untouched in `ssm_live` and conv states are
    /// checkpointed in-kernel per token.
    pub(in crate::gpu_engine) fn save_ple_pre(
        &self,
        mem: &CudaMemOps,
        stream: *mut c_void,
        ple: Option<&PleLayer1Gpu>,
    ) -> Result<()> {
        if let (Some(ple_gpu), Some(ple_bak)) = (ple, &self.ple_conv_pre) {
            mem.memcpy_dtod_async(
                ple_bak.device_ptr(),
                ple_gpu.conv_state.device_ptr(),
                PLE_CONV_STATE_BYTES,
                stream,
            )?;
        }
        Ok(())
    }

    /// V9 partial-accept ReplaySSM + conv checkpoint restore + PLE splice:
    /// 1. Launches `gdn_replay_all30_sm120(ssm_live, ssm_alt, replay_kv_pool, replay_gb_pool, 7, adv)`
    ///    to reconstruct the exact post-`(adv - 1)` state across all 30 linear layers in ~14 us!
    /// 2. Restores `conv_ckpts` slot `accepted` (`2.8 MiB` async DtoD).
    /// 3. Splices Layer-1 PLE `conv_state` asynchronously on-GPU.
    ///
    /// Caller flips `active_ssm_bank ^= 1` so `ssm_alt` becomes the new active bank!
    pub(in crate::gpu_engine) fn replay_and_restore_slot(
        &self,
        mem: &CudaMemOps,
        stream: *mut c_void,
        accepted_and_b: (usize, usize),
        pools: (u64, u64, &DeviceBuffer),
        replay_fn: &CudaFunction,
        ple_splice: (Option<&PleLayer1Gpu>, Option<&CudaFunction>, bool),
    ) -> Result<()> {
        let (accepted, verify_b) = accepted_and_b;
        let (ssm_live_ptr, ssm_alt_ptr, conv_pool) = pools;
        let (ple, ple_splice_fn, use_pdl) = ple_splice;
        let adv = accepted + 1;
        debug_assert!(accepted < MAX_VERIFY_DRAFTS && adv < verify_b);

        let mut p_in = ssm_live_ptr;
        let mut p_out = ssm_alt_ptr;
        let mut p_kv = self.replay_kv_pool.device_ptr();
        let mut p_gb = self.replay_gb_pool.device_ptr();
        let mut max_steps = REPLAY_BANK_SLOTS as i32;
        let mut adv_arg = adv as i32;
        // SAFETY: Kernel arguments match `gdn_replay_all30_sm120` (6 args) in `qwen4_sm120.cu`.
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
                (32, 8, self.num_linear_layers as u32),
                (128, 1, 1),
                0,
                stream,
                use_pdl,
                &mut args,
            )?;
        }

        let conv_src = self.conv_ckpts.device_ptr() + (accepted * conv_pool.bytes()) as u64;
        mem.memcpy_dtod_async(conv_pool.device_ptr(), conv_src, conv_pool.bytes(), stream)?;

        if let (Some(ple_gpu), Some(ple_pre)) = (ple, &self.ple_conv_pre) {
            let Some(splice_fn) = ple_splice_fn else {
                bail!(
                    "missing GPU kernel `splice_ple_conv_state_after_reject_gpu` for PLE reject splice"
                );
            };
            let mut p_pre = ple_pre.device_ptr();
            let mut p_post = ple_gpu.conv_state.device_ptr();
            let mut p_live = ple_gpu.conv_state.device_ptr();
            let mut vb_arg = verify_b as i32;
            let mut adv_ple = adv as i32;
            // SAFETY: Kernel arguments match `splice_ple_conv_state_after_reject_gpu` (5 args);
            // kernel buffers all 9 taps in registers before storing, so `live == post` is safe.
            unsafe {
                let mut args: [*mut c_void; 5] = [
                    (&mut p_pre as *mut u64).cast(),
                    (&mut p_post as *mut u64).cast(),
                    (&mut p_live as *mut u64).cast(),
                    (&mut vb_arg as *mut i32).cast(),
                    (&mut adv_ple as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    splice_fn,
                    (32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    use_pdl,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }

    /// Non-`sm_120a` fallback (e.g. GB10 `sm_121` or stock BF16): saves pre-verify states into
    /// `ssm_alt_pool` + `conv_ckpts[0]` so rejection can restore + replay eagerly without
    /// allocating 210 MiB `ssm_ckpts`.
    pub(in crate::gpu_engine) fn commit_tree_alt7_slot(
        &self,
        mem: &CudaMemOps,
        stream: *mut c_void,
        pools: (u64, u64, &DeviceBuffer),
        replay_fn: &CudaFunction,
        ple: Option<&PleLayer1Gpu>,
        use_pdl: bool,
    ) -> Result<()> {
        let (ssm_live_ptr, ssm_alt_ptr, conv_pool) = pools;
        for lin_idx in 0..self.num_linear_layers {
            let kv_base = self.replay_kv_layer_base(lin_idx);
            mem.memcpy_dtod_async(
                kv_base + REPLAY_KV_STEP_BYTES as u64,
                kv_base + (7 * REPLAY_KV_STEP_BYTES) as u64,
                REPLAY_KV_STEP_BYTES,
                stream,
            )?;
            let gb_base = self.replay_gb_layer_base(lin_idx);
            mem.memcpy_dtod_async(
                gb_base + REPLAY_GB_STEP_BYTES as u64,
                gb_base + (7 * REPLAY_GB_STEP_BYTES) as u64,
                REPLAY_GB_STEP_BYTES,
                stream,
            )?;
        }
        let mut p_in = ssm_live_ptr;
        let mut p_out = ssm_alt_ptr;
        let mut p_kv = self.replay_kv_pool.device_ptr();
        let mut p_gb = self.replay_gb_pool.device_ptr();
        let mut max_steps = REPLAY_BANK_SLOTS as i32;
        let mut adv_arg = 2i32;
        // SAFETY: Arguments match `gdn_replay_all30_sm120` (6 args).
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
                (32, 8, self.num_linear_layers as u32),
                (128, 1, 1),
                0,
                stream,
                use_pdl,
                &mut args,
            )?;
        }
        let conv_src = self.conv_ckpts.device_ptr() + (7 * conv_pool.bytes()) as u64;
        mem.memcpy_dtod_async(conv_pool.device_ptr(), conv_src, conv_pool.bytes(), stream)?;
        if let (Some(ple_gpu), Some(ple_alt7)) = (ple, &self.ple_conv_alt7) {
            mem.memcpy_dtod_async(
                ple_gpu.conv_state.device_ptr(),
                ple_alt7.device_ptr(),
                PLE_CONV_STATE_BYTES,
                stream,
            )?;
        }
        Ok(())
    }

    pub(in crate::gpu_engine) fn save_fallback_pre(
        &self,
        mem: &CudaMemOps,
        stream: *mut c_void,
        ssm_banks: (u64, u64, usize),
        conv_pool: &DeviceBuffer,
        ple: Option<&PleLayer1Gpu>,
    ) -> Result<()> {
        let (ssm_live_ptr, ssm_alt_ptr, ssm_bank_bytes) = ssm_banks;
        mem.memcpy_dtod_async(ssm_alt_ptr, ssm_live_ptr, ssm_bank_bytes, stream)?;
        mem.memcpy_dtod_async(
            self.conv_ckpts.device_ptr(),
            conv_pool.device_ptr(),
            conv_pool.bytes(),
            stream,
        )?;
        self.save_ple_pre(mem, stream, ple)
    }

    /// Restores pre-verify states on the non-`sm_120a` fallback path.
    pub(in crate::gpu_engine) fn restore_fallback_pre(
        &self,
        mem: &CudaMemOps,
        stream: *mut c_void,
        ssm_banks: (u64, u64, usize),
        conv_pool: &DeviceBuffer,
        ple: Option<&PleLayer1Gpu>,
    ) -> Result<()> {
        let (ssm_live_ptr, ssm_alt_ptr, ssm_bank_bytes) = ssm_banks;
        mem.memcpy_dtod_async(ssm_live_ptr, ssm_alt_ptr, ssm_bank_bytes, stream)?;
        mem.memcpy_dtod_async(
            conv_pool.device_ptr(),
            self.conv_ckpts.device_ptr(),
            conv_pool.bytes(),
            stream,
        )?;
        if let (Some(ple_gpu), Some(ple_bak)) = (ple, &self.ple_conv_pre) {
            mem.memcpy_dtod_async(
                ple_gpu.conv_state.device_ptr(),
                ple_bak.device_ptr(),
                PLE_CONV_STATE_BYTES,
                stream,
            )?;
        }
        Ok(())
    }
}

pub(in crate::gpu_engine) enum PackTask {
    CopyRaw {
        src_name: String,
        dst_off: usize,
        len: usize,
    },
    QuantFp8 {
        src_name: String,
        n: usize,
        k: usize,
        w_off: usize,
        s_off: usize,
    },
    QuantNvfp4 {
        src_name: String,
        n: usize,
        k: usize,
        w_off: usize,
        s_off: usize,
        swizzled_s_off: Option<usize>,
        ts_off: usize,
    },
    PackExperts {
        layer: usize,
        proj: &'static str,
        u8_per_e: usize,
        sc_per_e: usize,
        u8_off: usize,
        sc_off: usize,
        ts_off: usize,
    },
    PackMtpGateUpToNvfp4 {
        e_start: usize,
        e_end: usize,
        g_u8_off: usize,
        g_sc_off: usize,
        g_ts_off: usize,
        u_u8_off: usize,
        u_sc_off: usize,
        u_ts_off: usize,
    },
    PackMtpDownToNvfp4 {
        e_start: usize,
        e_end: usize,
        u8_off: usize,
        sc_off: usize,
        ts_off: usize,
    },
}

pub(in crate::gpu_engine) fn quantize_bf16_matrix_to_nvfp4(
    raw: &[u8],
    n: usize,
    k: usize,
    dst_u8: &mut [u8],
    dst_sc: &mut [u8],
) -> f32 {
    let mut gmax = 0.0f32;
    for i in 0..(n * k) {
        let v = bf16_to_f32(raw, i).abs();
        if v > gmax {
            gmax = v;
        }
    }
    let ts = if gmax > 0.0 { gmax / (6.0 * 64.0) } else { 1.0 };
    let groups_per_row = k / 16;
    for r in 0..n {
        let row_base = r * k;
        let p_row = &mut dst_u8[r * (k / 2)..(r + 1) * (k / 2)];
        let s_row = &mut dst_sc[r * groups_per_row..(r + 1) * groups_per_row];
        for (g, sc_slot) in s_row.iter_mut().enumerate() {
            let base = row_base + g * 16;
            let mut bmax = 0.0f32;
            for j in 0..16 {
                let v = bf16_to_f32(raw, base + j).abs();
                if v > bmax {
                    bmax = v;
                }
            }
            let raw_sc = if bmax > 0.0 { bmax / (6.0 * ts) } else { 0.0 };
            let sc_byte = encode_fp8_e4m3(raw_sc);
            *sc_slot = sc_byte;
            let eff_sc = qwen4_kernels::decode_fp8_e4m3(sc_byte) * ts;
            let inv = if eff_sc > 0.0 { 1.0 / eff_sc } else { 0.0 };
            for j in 0..8 {
                let lo = encode_nvfp4_e2m1(bf16_to_f32(raw, base + j * 2) * inv);
                let hi = encode_nvfp4_e2m1(bf16_to_f32(raw, base + j * 2 + 1) * inv);
                p_row[g * 8 + j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
            }
        }
    }
    ts
}

pub(in crate::gpu_engine) struct BuildWeightsOptions<'a> {
    pub(in crate::gpu_engine) prec: DensePrecision,
    pub(in crate::gpu_engine) include_vision: bool,
    pub(in crate::gpu_engine) include_ple: bool,
    pub(in crate::gpu_engine) include_mtp: bool,
    pub(in crate::gpu_engine) nvfp4_lm_head: bool,
    pub(in crate::gpu_engine) swizzle_nvfp4_scales: bool,
    pub(in crate::gpu_engine) save_cache: Option<&'a Path>,
}

pub(in crate::gpu_engine) fn build_device_weights_parallel(
    backend: &CudaBackend,
    idx: &SafetensorsIndex,
    opts: BuildWeightsOptions<'_>,
) -> Result<(DeviceFlatWeights, Option<Vec<u16>>)> {
    let prec = opts.prec;
    let swizzle_scales = opts.swizzle_nvfp4_scales;
    let mut layout = FlatImageLayout::new();
    let mut tasks: Vec<PackTask> = Vec::with_capacity(2560);

    let reserve_raw =
        |layout: &mut FlatImageLayout, tasks: &mut Vec<PackTask>, name: &str| -> Result<()> {
            let meta = idx
                .tensor_meta(name)
                .ok_or_else(|| anyhow!("missing raw tensor `{name}` in safetensors"))?;
            let len = meta.byte_len;
            let off =
                layout.reserve(name, len, meta.shape.clone(), FlatDType::Bf16, 1.0) as usize;
            tasks.push(PackTask::CopyRaw {
                src_name: name.to_string(),
                dst_off: off,
                len,
            });
            Ok(())
        };

    let reserve_dense = |layout: &mut FlatImageLayout,
                         tasks: &mut Vec<PackTask>,
                         name: &str,
                         p: DensePrecision,
                         allow_nvfp4: bool|
     -> Result<()> {
        let meta = idx
            .tensor_meta(name)
            .ok_or_else(|| anyhow!("missing dense tensor `{name}` in safetensors"))?;
        let n = meta.shape[0];
        let k = meta.shape[1];
        match effective_dense_prec(k, p, allow_nvfp4) {
            DensePrecision::StockBf16 => {
                let off = layout.reserve(name, meta.byte_len, vec![n, k], FlatDType::Bf16, 1.0)
                    as usize;
                tasks.push(PackTask::CopyRaw {
                    src_name: name.to_string(),
                    dst_off: off,
                    len: meta.byte_len,
                });
            }
            DensePrecision::Fp8Dense => {
                let w_off =
                    layout.reserve(name, n * k, vec![n, k], FlatDType::Fp8E4M3, 1.0) as usize;
                let s_off = layout.reserve(
                    format!("{name}.fp8_scale"),
                    n * 4,
                    vec![n],
                    FlatDType::F32,
                    1.0,
                ) as usize;
                tasks.push(PackTask::QuantFp8 {
                    src_name: name.to_string(),
                    n,
                    k,
                    w_off,
                    s_off,
                });
            }
            DensePrecision::Nvfp4Dense => {
                let w_off =
                    layout.reserve(name, n * (k / 2), vec![n, k], FlatDType::Nvfp4Packed, 1.0)
                        as usize;
                let s_off = layout.reserve(
                    format!("{name}.nvfp4_scale"),
                    n * (k / 16),
                    vec![n, k / 16],
                    FlatDType::Fp8E4M3,
                    1.0,
                ) as usize;
                let swizzled_s_off = if swizzle_scales {
                    let pad_rows = n.div_ceil(128) * 128;
                    let pad_cols = (k / 16).div_ceil(4) * 4;
                    Some(layout.reserve(
                        format!("{name}.nvfp4_scale_128x4"),
                        pad_rows * pad_cols,
                        vec![pad_rows, pad_cols],
                        FlatDType::Fp8E4M3,
                        1.0,
                    ) as usize)
                } else {
                    None
                };
                let ts_off =
                    layout.reserve(format!("{name}.nvfp4_ts"), 4, vec![1], FlatDType::F32, 1.0)
                        as usize;
                tasks.push(PackTask::QuantNvfp4 {
                    src_name: name.to_string(),
                    n,
                    k,
                    w_off,
                    s_off,
                    swizzled_s_off,
                    ts_off,
                });
            }
        }
        Ok(())
    };

    let reserve_hc = |layout: &mut FlatImageLayout,
                      tasks: &mut Vec<PackTask>,
                      prefix: &str,
                      with_inject: bool,
                      p: DensePrecision|
     -> Result<()> {
        reserve_raw(layout, tasks, &format!("{prefix}.hc_norm.weight"))?;
        reserve_dense(
            layout,
            tasks,
            &format!("{prefix}.input_mix_weight_down.weight"),
            p,
            true,
        )?;
        reserve_dense(
            layout,
            tasks,
            &format!("{prefix}.input_mix_weight_up.weight"),
            p,
            true,
        )?;
        if with_inject {
            reserve_dense(
                layout,
                tasks,
                &format!("{prefix}.block_inject_weight.weight"),
                DensePrecision::StockBf16,
                false,
            )?;
        }
        Ok(())
    };

    // 1. Pack all 333 `model.visual.*` tensors FIRST (alongside `embed_tokens`) so ordered
    //    pipelined streaming makes Vision + Layer 0 VRAM-ready first!
    let mut pos_embed_off: Option<(usize, usize)> = None;
    if opts.include_vision {
        let vit_specs = vit_tensor_specs();
        let has_all_vit = vit_specs.iter().all(|spec| {
            let alt = spec.name.strip_prefix("model.").unwrap_or(&spec.name);
            idx.tensor_meta(&spec.name).is_some() || idx.tensor_meta(alt).is_some()
        });
        if has_all_vit {
            for spec in &vit_specs {
                let alt = spec.name.strip_prefix("model.").unwrap_or(&spec.name);
                let src_name = if idx.tensor_meta(&spec.name).is_some() {
                    spec.name.clone()
                } else {
                    alt.to_string()
                };
                let meta = idx
                    .tensor_meta(&src_name)
                    .ok_or_else(|| anyhow!("missing visual tensor `{src_name}`"))?;
                let off = layout.reserve(
                    spec.name.clone(),
                    meta.byte_len,
                    meta.shape.clone(),
                    FlatDType::Bf16,
                    1.0,
                ) as usize;
                if spec.name == "model.visual.pos_embed.weight" {
                    pos_embed_off = Some((off, meta.byte_len));
                }
                tasks.push(PackTask::CopyRaw {
                    src_name,
                    dst_off: off,
                    len: meta.byte_len,
                });
            }
        }
    }

    // 2. Token embedding table.
    reserve_raw(
        &mut layout,
        &mut tasks,
        "model.language_model.embed_tokens.weight",
    )?;

    // 3. Layers 0..39 in strict execution order (with Layer-1 PLE placed right at Layer 1).
    for l in 0..NUM_LAYERS {
        if l == 1 && opts.include_ple {
            let pfx = "model.language_model.layers.1.ple";
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.key_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.value_proj.weight"),
                prec,
                true,
            )?;
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.norm_query.weight"))?;
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.norm_key.weight"))?;
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.norm_conv.weight"))?;
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.conv1d.weight"))?;
        }

        let pfx = format!("model.language_model.layers.{l}");
        reserve_hc(
            &mut layout,
            &mut tasks,
            &format!("{pfx}.attn_hyper_connection"),
            true,
            prec,
        )?;
        reserve_hc(
            &mut layout,
            &mut tasks,
            &format!("{pfx}.mlp_hyper_connection"),
            true,
            prec,
        )?;

        if (l + 1).is_multiple_of(FULL_ATTENTION_INTERVAL) {
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.self_attn.q_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.self_attn.k_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.self_attn.v_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.self_attn.o_proj.weight"),
                prec,
                true,
            )?;
            reserve_raw(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.self_attn.q_norm.weight"),
            )?;
            reserve_raw(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.self_attn.k_norm.weight"),
            )?;
        } else {
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.linear_attn.in_proj_qkv.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.linear_attn.in_proj_z.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.linear_attn.in_proj_a.weight"),
                DensePrecision::StockBf16,
                false,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.linear_attn.in_proj_b.weight"),
                DensePrecision::StockBf16,
                false,
            )?;
            reserve_raw(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.linear_attn.conv1d.weight"),
            )?;
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.linear_attn.A_log"))?;
            reserve_raw(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.linear_attn.dt_bias"),
            )?;
            reserve_raw(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.linear_attn.norm.weight"),
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.linear_attn.out_proj.weight"),
                prec,
                true,
            )?;
        }

        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{pfx}.mlp.gate.weight"),
            DensePrecision::StockBf16,
            false,
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{pfx}.mlp.shared_expert.gate_proj.weight"),
            prec,
            true,
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{pfx}.mlp.shared_expert.up_proj.weight"),
            prec,
            true,
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{pfx}.mlp.shared_expert.down_proj.weight"),
            prec,
            true,
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{pfx}.mlp.shared_expert_gate.weight"),
            DensePrecision::StockBf16,
            false,
        )?;

        for &(proj, u8_per_e, sc_per_e) in &[
            ("gate_proj", 512 * 1024, 512 * 128),
            ("up_proj", 512 * 1024, 512 * 128),
            ("down_proj", 2048 * 256, 2048 * 32),
        ] {
            let u8_off = layout.reserve(
                format!("{pfx}.mlp.packed.{proj}.u8"),
                NUM_EXPERTS * u8_per_e,
                vec![NUM_EXPERTS, u8_per_e],
                FlatDType::U8,
                1.0,
            ) as usize;
            let sc_off = layout.reserve(
                format!("{pfx}.mlp.packed.{proj}.sc"),
                NUM_EXPERTS * sc_per_e,
                vec![NUM_EXPERTS, sc_per_e],
                FlatDType::Fp8E4M3,
                1.0,
            ) as usize;
            let ts_off = layout.reserve(
                format!("{pfx}.mlp.packed.{proj}.ts"),
                NUM_EXPERTS * 4,
                vec![NUM_EXPERTS],
                FlatDType::F32,
                1.0,
            ) as usize;
            tasks.push(PackTask::PackExperts {
                layer: l,
                proj,
                u8_per_e,
                sc_per_e,
                u8_off,
                sc_off,
                ts_off,
            });
        }
    }

    // 4. Final HC mixer + lm_head (optionally quantized to NVFP4 to cut per-token traffic by 223 MB).
    reserve_hc(
        &mut layout,
        &mut tasks,
        "model.language_model.hyper_connection_mixer",
        false,
        prec,
    )?;
    let lm_prec = if opts.nvfp4_lm_head {
        DensePrecision::Nvfp4Dense
    } else {
        prec
    };
    reserve_dense(
        &mut layout,
        &mut tasks,
        "lm_head.weight",
        lm_prec,
        opts.nvfp4_lm_head,
    )?;

    // 5. Shipped MTP speculative head (packed last after Layer 39 + lm_head).
    if opts.include_mtp {
        reserve_raw(&mut layout, &mut tasks, "mtp.pre_fc_norm_embedding.weight")?;
        reserve_raw(&mut layout, &mut tasks, "mtp.pre_fc_norm_hidden.weight")?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            "mtp.fc_embedding.weight",
            prec,
            true,
        )?;
        reserve_dense(&mut layout, &mut tasks, "mtp.fc_hidden.weight", prec, true)?;
        reserve_hc(
            &mut layout,
            &mut tasks,
            "mtp.hyper_connection_mixer",
            false,
            prec,
        )?;

        let mp = "mtp.layers.0";
        reserve_hc(
            &mut layout,
            &mut tasks,
            &format!("{mp}.attn_hyper_connection"),
            true,
            prec,
        )?;
        reserve_hc(
            &mut layout,
            &mut tasks,
            &format!("{mp}.mlp_hyper_connection"),
            true,
            prec,
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{mp}.self_attn.q_proj.weight"),
            prec,
            true,
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{mp}.self_attn.k_proj.weight"),
            prec,
            true,
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{mp}.self_attn.v_proj.weight"),
            prec,
            true,
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{mp}.self_attn.o_proj.weight"),
            prec,
            true,
        )?;
        reserve_raw(
            &mut layout,
            &mut tasks,
            &format!("{mp}.self_attn.q_norm.weight"),
        )?;
        reserve_raw(
            &mut layout,
            &mut tasks,
            &format!("{mp}.self_attn.k_norm.weight"),
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{mp}.mlp.gate.weight"),
            DensePrecision::StockBf16,
            false,
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{mp}.mlp.shared_expert.gate_proj.weight"),
            prec,
            true,
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{mp}.mlp.shared_expert.up_proj.weight"),
            prec,
            true,
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{mp}.mlp.shared_expert.down_proj.weight"),
            prec,
            true,
        )?;
        reserve_dense(
            &mut layout,
            &mut tasks,
            &format!("{mp}.mlp.shared_expert_gate.weight"),
            DensePrecision::StockBf16,
            false,
        )?;

        let g_u8_off = layout.reserve(
            "mtp.layers.0.mlp.packed.gate_proj.u8",
            NUM_EXPERTS * 512 * 1024,
            vec![NUM_EXPERTS, 512 * 1024],
            FlatDType::U8,
            1.0,
        ) as usize;
        let g_sc_off = layout.reserve(
            "mtp.layers.0.mlp.packed.gate_proj.sc",
            NUM_EXPERTS * 512 * 128,
            vec![NUM_EXPERTS, 512 * 128],
            FlatDType::Fp8E4M3,
            1.0,
        ) as usize;
        let g_ts_off = layout.reserve(
            "mtp.layers.0.mlp.packed.gate_proj.ts",
            NUM_EXPERTS * 4,
            vec![NUM_EXPERTS],
            FlatDType::F32,
            1.0,
        ) as usize;
        let u_u8_off = layout.reserve(
            "mtp.layers.0.mlp.packed.up_proj.u8",
            NUM_EXPERTS * 512 * 1024,
            vec![NUM_EXPERTS, 512 * 1024],
            FlatDType::U8,
            1.0,
        ) as usize;
        let u_sc_off = layout.reserve(
            "mtp.layers.0.mlp.packed.up_proj.sc",
            NUM_EXPERTS * 512 * 128,
            vec![NUM_EXPERTS, 512 * 128],
            FlatDType::Fp8E4M3,
            1.0,
        ) as usize;
        let u_ts_off = layout.reserve(
            "mtp.layers.0.mlp.packed.up_proj.ts",
            NUM_EXPERTS * 4,
            vec![NUM_EXPERTS],
            FlatDType::F32,
            1.0,
        ) as usize;
        let d_u8_off = layout.reserve(
            "mtp.layers.0.mlp.packed.down_proj.u8",
            NUM_EXPERTS * 2048 * 256,
            vec![NUM_EXPERTS, 2048 * 256],
            FlatDType::U8,
            1.0,
        ) as usize;
        let d_sc_off = layout.reserve(
            "mtp.layers.0.mlp.packed.down_proj.sc",
            NUM_EXPERTS * 2048 * 32,
            vec![NUM_EXPERTS, 2048 * 32],
            FlatDType::Fp8E4M3,
            1.0,
        ) as usize;
        let d_ts_off = layout.reserve(
            "mtp.layers.0.mlp.packed.down_proj.ts",
            NUM_EXPERTS * 4,
            vec![NUM_EXPERTS],
            FlatDType::F32,
            1.0,
        ) as usize;

        for chunk in 0..16 {
            let e_start = chunk * 16;
            let e_end = e_start + 16;
            tasks.push(PackTask::PackMtpGateUpToNvfp4 {
                e_start,
                e_end,
                g_u8_off,
                g_sc_off,
                g_ts_off,
                u_u8_off,
                u_sc_off,
                u_ts_off,
            });
            tasks.push(PackTask::PackMtpDownToNvfp4 {
                e_start,
                e_end,
                u8_off: d_u8_off,
                sc_off: d_sc_off,
                ts_off: d_ts_off,
            });
        }
    }

    let data_len = layout.padded_data_len();
    let mut backing = MmapHugeAnon::new(data_len).context("alloc 2MiB staging buffer")?;
    let base_addr = backing.as_mut_ptr() as usize;
    let num_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(16)
        .clamp(1, 20);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);

    std::thread::scope(|scope| {
        for _ in 0..num_workers {
            let tasks_ref = &tasks;
            let next_ref = &next_idx;
            scope.spawn(move || {
                loop {
                    let ti = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if ti >= tasks_ref.len() {
                        break;
                    }
                    match &tasks_ref[ti] {
                        PackTask::CopyRaw {
                            src_name,
                            dst_off,
                            len,
                        } => {
                            let src = idx.tensor_bytes(src_name).expect("raw tensor bytes");
                            // SAFETY: Layout guarantees disjoint `[dst_off, dst_off + len)`.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr + *dst_off) as *mut u8,
                                    *len,
                                )
                            };
                            dst.copy_from_slice(src);
                        }
                        PackTask::QuantFp8 {
                            src_name,
                            n,
                            k,
                            w_off,
                            s_off,
                        } => {
                            let raw = idx.tensor_bytes(src_name).expect("fp8 src bytes");
                            let n = *n;
                            let k = *k;
                            // SAFETY: Disjoint reserved slices in `backing`.
                            let dst_w = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr + *w_off) as *mut u8,
                                    n * k,
                                )
                            };
                            let dst_s = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr + *s_off) as *mut u8,
                                    n * 4,
                                )
                            };
                            for r in 0..n {
                                let row_base = r * k;
                                let mut amax = 0.0f32;
                                for c in 0..k {
                                    let v = bf16_to_f32(raw, row_base + c).abs();
                                    if v > amax {
                                        amax = v;
                                    }
                                }
                                let sc = if amax > 0.0 { amax / 448.0 } else { 1.0 };
                                let inv = 1.0 / sc;
                                dst_s[r * 4..(r + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                                let w_row = &mut dst_w[row_base..row_base + k];
                                for (c, slot) in w_row.iter_mut().enumerate() {
                                    *slot =
                                        encode_fp8_e4m3(bf16_to_f32(raw, row_base + c) * inv);
                                }
                            }
                        }
                        PackTask::QuantNvfp4 {
                            src_name,
                            n,
                            k,
                            w_off,
                            s_off,
                            swizzled_s_off,
                            ts_off,
                        } => {
                            let raw = idx.tensor_bytes(src_name).expect("nvfp4 src bytes");
                            let n = *n;
                            let k = *k;
                            // SAFETY: Disjoint reserved slices in `backing`.
                            let dst_w = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr + *w_off) as *mut u8,
                                    n * (k / 2),
                                )
                            };
                            let dst_s = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr + *s_off) as *mut u8,
                                    n * (k / 16),
                                )
                            };
                            let ts = quantize_bf16_matrix_to_nvfp4(raw, n, k, dst_w, dst_s);
                            if let Some(swz_off) = *swizzled_s_off {
                                let swz = swizzle_nvfp4_scales_128x4(dst_s, n, k / 16)
                                    .expect("swizzle NVFP4 scales 128x4");
                                let dst_swz = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + swz_off) as *mut u8,
                                        swz.len(),
                                    )
                                };
                                dst_swz.copy_from_slice(&swz);
                            }
                            let dst_ts = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr + *ts_off) as *mut u8,
                                    4,
                                )
                            };
                            dst_ts.copy_from_slice(&ts.to_le_bytes());
                        }
                        PackTask::PackExperts {
                            layer,
                            proj,
                            u8_per_e,
                            sc_per_e,
                            u8_off,
                            sc_off,
                            ts_off,
                        } => {
                            // SAFETY: Disjoint reserved slices in `backing`.
                            let dst_u8 = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr + *u8_off) as *mut u8,
                                    NUM_EXPERTS * *u8_per_e,
                                )
                            };
                            let dst_sc = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr + *sc_off) as *mut u8,
                                    NUM_EXPERTS * *sc_per_e,
                                )
                            };
                            let dst_ts = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr + *ts_off) as *mut u8,
                                    NUM_EXPERTS * 4,
                                )
                            };
                            for e in 0..NUM_EXPERTS {
                                let base = format!(
                                    "model.language_model.layers.{layer}.mlp.experts.{e}.{proj}"
                                );
                                let u8_b =
                                    idx.tensor_bytes(&format!("{base}.weight")).expect("u8");
                                let sc_b = idx
                                    .tensor_bytes(&format!("{base}.weight_scale"))
                                    .expect("sc");
                                let ts_b = idx
                                    .tensor_bytes(&format!("{base}.weight_scale_2"))
                                    .expect("ts");
                                dst_u8[e * *u8_per_e..(e + 1) * *u8_per_e]
                                    .copy_from_slice(u8_b);
                                dst_sc[e * *sc_per_e..(e + 1) * *sc_per_e]
                                    .copy_from_slice(sc_b);
                                dst_ts[e * 4..(e + 1) * 4].copy_from_slice(&ts_b[..4]);
                            }
                        }
                        PackTask::PackMtpGateUpToNvfp4 {
                            e_start,
                            e_end,
                            g_u8_off,
                            g_sc_off,
                            g_ts_off,
                            u_u8_off,
                            u_sc_off,
                            u_ts_off,
                        } => {
                            let raw_all = idx
                                .tensor_bytes("mtp.layers.0.mlp.experts.gate_up_proj")
                                .expect("mtp gate_up_proj");
                            let half_bytes = 512 * 2048 * 2;
                            let exp_bytes = half_bytes * 2;
                            let u8_per_e = 512 * 1024;
                            let sc_per_e = 512 * 128;
                            for e in *e_start..*e_end {
                                let g_raw = &raw_all[e * exp_bytes..e * exp_bytes + half_bytes];
                                let u_raw =
                                    &raw_all[e * exp_bytes + half_bytes..(e + 1) * exp_bytes];
                                // SAFETY: Disjoint expert slices in `backing`.
                                let g_u8 = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *g_u8_off + e * u8_per_e) as *mut u8,
                                        u8_per_e,
                                    )
                                };
                                let g_sc = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *g_sc_off + e * sc_per_e) as *mut u8,
                                        sc_per_e,
                                    )
                                };
                                let g_ts =
                                    quantize_bf16_matrix_to_nvfp4(g_raw, 512, 2048, g_u8, g_sc);
                                unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *g_ts_off + e * 4) as *mut u8,
                                        4,
                                    )
                                }
                                .copy_from_slice(&g_ts.to_le_bytes());

                                let u_u8 = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *u_u8_off + e * u8_per_e) as *mut u8,
                                        u8_per_e,
                                    )
                                };
                                let u_sc = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *u_sc_off + e * sc_per_e) as *mut u8,
                                        sc_per_e,
                                    )
                                };
                                let u_ts =
                                    quantize_bf16_matrix_to_nvfp4(u_raw, 512, 2048, u_u8, u_sc);
                                unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *u_ts_off + e * 4) as *mut u8,
                                        4,
                                    )
                                }
                                .copy_from_slice(&u_ts.to_le_bytes());
                            }
                        }
                        PackTask::PackMtpDownToNvfp4 {
                            e_start,
                            e_end,
                            u8_off,
                            sc_off,
                            ts_off,
                        } => {
                            let raw_all = idx
                                .tensor_bytes("mtp.layers.0.mlp.experts.down_proj")
                                .expect("mtp down_proj");
                            let exp_bytes = 2048 * 512 * 2;
                            let u8_per_e = 2048 * 256;
                            let sc_per_e = 2048 * 32;
                            for e in *e_start..*e_end {
                                let d_raw = &raw_all[e * exp_bytes..(e + 1) * exp_bytes];
                                // SAFETY: Disjoint expert slices in `backing`.
                                let d_u8 = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *u8_off + e * u8_per_e) as *mut u8,
                                        u8_per_e,
                                    )
                                };
                                let d_sc = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *sc_off + e * sc_per_e) as *mut u8,
                                        sc_per_e,
                                    )
                                };
                                let d_ts =
                                    quantize_bf16_matrix_to_nvfp4(d_raw, 2048, 512, d_u8, d_sc);
                                unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *ts_off + e * 4) as *mut u8,
                                        4,
                                    )
                                }
                                .copy_from_slice(&d_ts.to_le_bytes());
                            }
                        }
                    }
                }
            });
        }
    });

    let mut header = layout
        .build_header_for_payload(prec.as_str(), backing.as_slice())
        .context("build flat weight image header")?;
    let ts_map: HashMap<String, f32> = header
        .tensors
        .iter()
        .filter_map(|t| {
            t.name.strip_suffix(".nvfp4_ts").map(|base| {
                let off = t.offset as usize;
                let b = &backing.as_slice()[off..off + 4];
                (
                    base.to_string(),
                    f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                )
            })
        })
        .collect();
    for t in &mut header.tensors {
        if let Some(&ts) = ts_map.get(&t.name) {
            t.tensor_scale = ts;
        }
    }

    if let Some(cache_path) = opts.save_cache {
        let t_save = Instant::now();
        let written =
            save_flat_payload_atomic(&header, &backing.as_slice()[..data_len], cache_path)
                .with_context(|| {
                    format!("failed to save .q4bin cache to {}", cache_path.display())
                })?;
        info!(
            cache = %cache_path.display(),
            gb = format_args!("{:.2}", written as f64 / 1e9),
            secs = format_args!("{:.2}", t_save.elapsed().as_secs_f64()),
            "saved pre-packed .q4bin cache"
        );
    }

    let pos_embed_u16 = pos_embed_off.map(|(off, len)| {
        let slice = &backing.as_slice()[off..off + len];
        let mut u16s = Vec::with_capacity(len / 2);
        for c in slice.chunks_exact(2) {
            u16s.push(u16::from_le_bytes([c[0], c[1]]));
        }
        u16s
    });

    let dev_buf = backend
        .alloc_device_bytes_raw(data_len)
        .context("alloc GPU-native DeviceBuffer for weights")?;
    let dev_ptr = dev_buf.device_ptr();
    let src_all = &backing.as_slice()[..data_len];
    let chunk = data_len.div_ceil(16);
    let first_err: std::sync::Mutex<Option<anyhow::Error>> = std::sync::Mutex::new(None);
    std::thread::scope(|scope| {
        for t in 0..16 {
            let start = t * chunk;
            if start >= data_len {
                break;
            }
            let end = (start + chunk).min(data_len);
            let part = &src_all[start..end];
            let err_ref = &first_err;
            scope.spawn(move || {
                // SAFETY: Disjoint `[start, end)` region inside `dev_buf`.
                if let Err(err) = unsafe { backend.copy_htod_disjoint(dev_ptr, start, part) } {
                    let mut guard = err_ref.lock().expect("lock upload error");
                    if guard.is_none() {
                        *guard = Some(anyhow!("parallel HtoD weight upload failed: {err}"));
                    }
                }
            });
        }
    });
    if let Some(err) = first_err.into_inner().expect("unwrap upload error") {
        return Err(err);
    }
    drop(backing);
    Ok((DeviceFlatWeights::new(header, dev_buf), pos_embed_u16))
}

#[derive(Deserialize)]
pub(in crate::gpu_engine) struct IndexFile {
    pub(in crate::gpu_engine) weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
pub(in crate::gpu_engine) struct RawTensorEntry {
    pub(in crate::gpu_engine) data_offsets: [u64; 2],
}

/// Loads the 30 small `linear_attn.conv1d.weight` tensors (`[8192, 4]` BF16 = 1.97 MB total)
/// directly from `checkpoint_dir` in ~5 ms when an existing `.q4bin` omits them.
pub(in crate::gpu_engine) fn load_conv1d_weights_fallback(
    checkpoint_dir: &Path,
    backend: &CudaBackend,
) -> Result<(DeviceBuffer, HashMap<usize, GpuView>)> {
    let mut linear_layers = Vec::with_capacity(30);
    for l in 0..NUM_LAYERS {
        if !(l + 1).is_multiple_of(FULL_ATTENTION_INTERVAL) {
            linear_layers.push(l);
        }
    }
    let mut host_buf = vec![0u8; linear_layers.len() * GDN_CONV_WEIGHT_BYTES];
    let index_path = checkpoint_dir.join("model.safetensors.index.json");

    if index_path.is_file() {
        let raw_idx = std::fs::read(&index_path)
            .with_context(|| format!("read {}", index_path.display()))?;
        let index: IndexFile = serde_json::from_slice(&raw_idx)
            .context("parse model.safetensors.index.json for conv1d fallback")?;
        let mut by_shard: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();
        for (slot, &l) in linear_layers.iter().enumerate() {
            let name = format!("model.language_model.layers.{l}.linear_attn.conv1d.weight");
            let shard = index
                .weight_map
                .get(&name)
                .ok_or_else(|| anyhow!("missing `{name}` in model.safetensors.index.json"))?;
            by_shard
                .entry(shard.clone())
                .or_default()
                .push((slot, name));
        }
        for (shard_name, entries) in by_shard {
            let shard_path = checkpoint_dir.join(&shard_name);
            let mut file = File::open(&shard_path)
                .with_context(|| format!("open shard {}", shard_path.display()))?;
            let mut len_buf = [0u8; 8];
            file.read_exact(&mut len_buf)?;
            let header_len = u64::from_le_bytes(len_buf);
            let mut hdr_bytes = vec![0u8; header_len as usize];
            file.read_exact(&mut hdr_bytes)?;
            let hdr: HashMap<String, serde_json::Value> =
                serde_json::from_slice(&hdr_bytes).context("parse shard safetensors header")?;
            let data_base = 8 + header_len;
            for (slot, name) in entries {
                let val = hdr.get(&name).ok_or_else(|| {
                    anyhow!("missing `{name}` in shard {}", shard_path.display())
                })?;
                let meta: RawTensorEntry = serde_json::from_value(val.clone())?;
                let byte_len = (meta.data_offsets[1] - meta.data_offsets[0]) as usize;
                if byte_len != GDN_CONV_WEIGHT_BYTES {
                    bail!(
                        "unexpected byte size for `{name}`: got {byte_len}, expected {GDN_CONV_WEIGHT_BYTES}"
                    );
                }
                file.seek(SeekFrom::Start(data_base + meta.data_offsets[0]))?;
                file.read_exact(
                    &mut host_buf
                        [slot * GDN_CONV_WEIGHT_BYTES..(slot + 1) * GDN_CONV_WEIGHT_BYTES],
                )?;
            }
        }
    } else {
        let idx = SafetensorsIndex::open_dir(
            checkpoint_dir,
            LoadFilter {
                skip_visual: true,
                skip_mtp: true,
                skip_ple_table: true,
            },
        )
        .context("open safetensors for conv1d fallback")?;
        for (slot, &l) in linear_layers.iter().enumerate() {
            let name = format!("model.language_model.layers.{l}.linear_attn.conv1d.weight");
            let bytes = idx.tensor_bytes(&name)?;
            if bytes.len() != GDN_CONV_WEIGHT_BYTES {
                bail!(
                    "unexpected byte size for `{name}`: got {}, expected {GDN_CONV_WEIGHT_BYTES}",
                    bytes.len()
                );
            }
            host_buf[slot * GDN_CONV_WEIGHT_BYTES..(slot + 1) * GDN_CONV_WEIGHT_BYTES]
                .copy_from_slice(bytes);
        }
    }

    let mut dev_buf = backend
        .alloc_device_bytes_raw(host_buf.len())
        .context("alloc GPU buffer for 30 GDN conv1d weights")?;
    dev_buf
        .copy_from_host(&host_buf)
        .context("upload 30 GDN conv1d weights to GPU")?;

    let mut views = HashMap::with_capacity(linear_layers.len());
    let base_ptr = dev_buf.device_ptr();
    for (slot, &l) in linear_layers.iter().enumerate() {
        views.insert(
            l,
            GpuView {
                ptr: base_ptr + (slot * GDN_CONV_WEIGHT_BYTES) as u64,
            },
        );
    }
    Ok((dev_buf, views))
}

pub(in crate::gpu_engine) fn alloc_full_attn_kv(
    backend: &CudaBackend,
    max_seq_len: usize,
    kv_dtype: KvCacheDType,
    label: &str,
) -> Result<(
    ElasticKvBacking,
    ElasticKvBacking,
    Option<DeviceBuffer>,
    Option<DeviceBuffer>,
)> {
    let elem_bytes = kv_dtype.bytes_per_element();
    let total_bytes = max_seq_len * 512 * elem_bytes;
    let props = backend.device_properties();
    let use_elastic = props.vmm_supported && max_seq_len >= 65_536;
    let min_res = (16_384 * 512 * elem_bytes).min(total_bytes);
    let alloc_buf = |what: &str| -> Result<ElasticKvBacking> {
        if use_elastic {
            if let Ok(pool) = backend.alloc_elastic_vmm_kv_pool(total_bytes, min_res, min_res) {
                return Ok(ElasticKvBacking::ElasticVmm(pool));
            }
        }
        Ok(ElasticKvBacking::Device(
            backend
                .alloc_device_bytes_vmm_or_raw(total_bytes)
                .with_context(|| format!("alloc {label} {what} ({kv_dtype:?})"))?,
        ))
    };
    let k_cache = alloc_buf("k_cache")?;
    let v_cache = alloc_buf("v_cache")?;
    let (k_scales, v_scales) = match kv_dtype {
        KvCacheDType::BF16 => (None, None),
        KvCacheDType::FP8E4M3 => (
            Some(
                backend
                    .alloc_device_bytes_vmm_or_raw(max_seq_len * 2 * 4)
                    .with_context(|| format!("alloc {label} k_scales"))?,
            ),
            Some(
                backend
                    .alloc_device_bytes_vmm_or_raw(max_seq_len * 2 * 4)
                    .with_context(|| format!("alloc {label} v_scales"))?,
            ),
        ),
    };
    Ok((k_cache, v_cache, k_scales, v_scales))
}

/// Device-resident ATS descriptor tables for zero-copy GPU-direct Engram gather on GB10.
/// `d_ngrams` uses zero-copy `HOST_NUMA` VMM on GB10 so n-gram triples are written directly by
/// CPU with zero `memcpy_htod_async` copy-engine overhead.
pub(in crate::gpu_engine) struct EngramAtsGpuDesc {
    pub(in crate::gpu_engine) d_shard_ptrs: DeviceBuffer,
    pub(in crate::gpu_engine) d_layer_mults: DeviceBuffer,
    pub(in crate::gpu_engine) d_head_offsets: DeviceBuffer,
    pub(in crate::gpu_engine) d_head_vocabs: DeviceBuffer,
    pub(in crate::gpu_engine) d_ngrams: UmaDeviceOrVmmBuffer,
    pub(in crate::gpu_engine) max_batch: usize,
    pub(in crate::gpu_engine) rows_per_shard: u64,
    pub(in crate::gpu_engine) total_rows: u64,
    pub(in crate::gpu_engine) weight_scale: f32,
    pub(in crate::gpu_engine) vram_resident: bool,
    pub(in crate::gpu_engine) _vram_shards: Vec<DeviceBuffer>,
}

impl EngramAtsGpuDesc {
    pub(in crate::gpu_engine) fn new(
        backend: &CudaBackend,
        rt: &SsdEngramRuntime,
        max_batch: usize,
    ) -> Result<Self> {
        let layout = rt.ats_table_layout();
        let mut d_shard_ptrs =
            backend.alloc_device_bytes_raw(layout.shard_base_ptrs.len() * 8)?;
        d_shard_ptrs.copy_from_host(bytemuck::cast_slice(&layout.shard_base_ptrs))?;
        let mut d_layer_mults =
            backend.alloc_device_bytes_raw(layout.layer_multipliers.len() * 8)?;
        d_layer_mults.copy_from_host(bytemuck::cast_slice(&layout.layer_multipliers))?;
        let mut d_head_offsets = backend.alloc_device_bytes_raw(layout.head_offsets.len() * 8)?;
        d_head_offsets.copy_from_host(bytemuck::cast_slice(&layout.head_offsets))?;
        let mut d_head_vocabs = backend.alloc_device_bytes_raw(layout.head_vocabs.len() * 8)?;
        d_head_vocabs.copy_from_host(bytemuck::cast_slice(&layout.head_vocabs))?;
        let max_batch = max_batch.max(64);
        let d_ngrams = backend.alloc_uma_or_device_bytes(max_batch * 3 * 4)?;
        Ok(Self {
            d_shard_ptrs,
            d_layer_mults,
            d_head_offsets,
            d_head_vocabs,
            d_ngrams,
            max_batch,
            rows_per_shard: layout.rows_per_shard,
            total_rows: layout.total_rows,
            weight_scale: layout.weight_scale,
            vram_resident: false,
            _vram_shards: Vec::new(),
        })
    }

    /// Uploads all FP8 Engram/PLE shards directly into discrete GPU VRAM (for `>= 80 GiB`
    /// GPUs such as RTX PRO 6000) using parallel `O_DIRECT` file reads + a `256 MiB` pinned
    /// host ring (`8 x 32 MiB`) and async CUDA DMA — NEVER faulting 19+ GiB into process RSS
    /// via `mmap`, cutting Boot HWM from `~19.7 GiB` to `~1.5 GiB` and upload time by `~4x`.
    pub(in crate::gpu_engine) fn new_vram_resident(
        backend: &CudaBackend,
        rt: &SsdEngramRuntime,
        max_batch: usize,
    ) -> Result<Self> {
        let layout = rt.ats_table_layout();
        let spans = rt.shard_file_spans();
        let num_shards = rt.num_shards();
        if spans.len() != num_shards || num_shards == 0 {
            bail!(
                "PLE shard file spans mismatch: got {} for {num_shards} shards",
                spans.len()
            );
        }
        let total_bytes: usize = spans.iter().map(|(_, _, len)| *len).sum();
        let vram_slab = backend
            .alloc_device_bytes_vmm_or_raw(total_bytes)
            .with_context(|| format!("alloc contiguous VRAM PLE table ({total_bytes} B)"))?;
        let base_vram_ptr = vram_slab.device_ptr();

        let mut vram_ptrs = Vec::with_capacity(num_shards);
        #[derive(Clone)]
        struct PleUploadChunk {
            path: std::path::PathBuf,
            file_offset: u64,
            len: usize,
            dst_ptr: u64,
        }
        const CHUNK_BYTES: usize = 32 * 1024 * 1024;
        const RING_SLOTS: usize = 8;
        const ALIGN_BYTES: usize = 4096;

        let mut chunks = Vec::new();
        let mut running_off = 0usize;
        for (path, file_off, shard_len) in spans {
            vram_ptrs.push(base_vram_ptr + running_off as u64);
            let mut pos = 0usize;
            while pos < shard_len {
                let take = (shard_len - pos).min(CHUNK_BYTES);
                chunks.push(PleUploadChunk {
                    path: path.clone(),
                    file_offset: file_off + pos as u64,
                    len: take,
                    dst_ptr: base_vram_ptr + (running_off + pos) as u64,
                });
                pos += take;
            }
            running_off += shard_len;
        }

        // Allocate a bounded 256 MiB pinned host ring (8 x 32 MiB + 8 KiB O_DIRECT slack).
        let slot_alloc_bytes = CHUNK_BYTES + 2 * ALIGN_BYTES;
        let ring_count = RING_SLOTS.min(chunks.len().max(1));
        let (free_tx, free_rx) = std::sync::mpsc::channel::<PinnedHostBuffer>();
        let (ready_tx, ready_rx) =
            std::sync::mpsc::channel::<Result<(PinnedHostBuffer, usize, usize, u64)>>();
        for idx in 0..ring_count {
            let buf = backend
                .alloc_pinned_host_bytes(slot_alloc_bytes)
                .with_context(|| format!("alloc PLE pinned upload ring slot {idx}"))?;
            let _ = free_tx.send(buf);
        }

        let work_queue = std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::VecDeque::from(chunks),
        ));
        let free_rx = std::sync::Arc::new(std::sync::Mutex::new(free_rx));
        let total_chunks = work_queue.lock().map_or(0, |q| q.len());
        let num_readers = ring_count.clamp(1, 8);

        let stream = backend.raw_stream();
        let upload_res: Result<()> = std::thread::scope(|scope| {
            for _ in 0..num_readers {
                let work_q = std::sync::Arc::clone(&work_queue);
                let f_rx = std::sync::Arc::clone(&free_rx);
                let r_tx = ready_tx.clone();
                scope.spawn(move || {
                    use std::os::unix::fs::FileExt;
                    let mut opened: HashMap<std::path::PathBuf, (File, bool)> = HashMap::new();
                    loop {
                        let chunk = {
                            let Ok(mut q) = work_q.lock() else { break };
                            match q.pop_front() {
                                Some(c) => c,
                                None => break,
                            }
                        };
                        let mut buf = {
                            let Ok(rx) = f_rx.lock() else { break };
                            match rx.recv() {
                                Ok(b) => b,
                                Err(_) => break,
                            }
                        };
                        let read_res = (|| -> Result<(usize, usize)> {
                            let (file, is_direct) = if let Some(entry) = opened.get(&chunk.path) {
                                (&entry.0, entry.1)
                            } else {
                                #[cfg(target_os = "linux")]
                                let opened_file = {
                                    use std::os::unix::fs::OpenOptionsExt;
                                    match std::fs::OpenOptions::new()
                                        .read(true)
                                        .custom_flags(libc::O_DIRECT)
                                        .open(&chunk.path)
                                    {
                                        Ok(f) => (f, true),
                                        Err(_) => (File::open(&chunk.path)?, false),
                                    }
                                };
                                #[cfg(not(target_os = "linux"))]
                                let opened_file = (File::open(&chunk.path)?, false);
                                opened.insert(chunk.path.clone(), opened_file);
                                let e = opened.get(&chunk.path).expect("just inserted");
                                (&e.0, e.1)
                            };
                            let aligned_off = chunk.file_offset & !(ALIGN_BYTES as u64 - 1);
                            let head = (chunk.file_offset - aligned_off) as usize;
                            let aligned_len = (head + chunk.len + ALIGN_BYTES - 1) & !(ALIGN_BYTES - 1);
                            let ptr_aligned = (buf.as_ptr() as usize).is_multiple_of(ALIGN_BYTES);
                            if is_direct && ptr_aligned && aligned_len <= buf.len() {
                                let mut got = 0usize;
                                while got < head + chunk.len {
                                    let want = aligned_len - got;
                                    let n = file.read_at(
                                        &mut buf.as_mut_slice()[got..got + want],
                                        aligned_off + got as u64,
                                    )?;
                                    if n == 0 {
                                        break;
                                    }
                                    got += n;
                                }
                                if got >= head + chunk.len {
                                    return Ok((head, chunk.len));
                                }
                            }
                            // Fallback: exact pread + drop page cache so host RSS stays flat.
                            let dst = &mut buf.as_mut_slice()[..chunk.len];
                            let mut got = 0usize;
                            while got < chunk.len {
                                let n = file.read_at(&mut dst[got..], chunk.file_offset + got as u64)?;
                                if n == 0 {
                                    bail!("unexpected EOF reading PLE shard {}", chunk.path.display());
                                }
                                got += n;
                            }
                            #[cfg(target_os = "linux")]
                            {
                                use std::os::unix::io::AsRawFd;
                                // SAFETY: Advisory page-cache drop for the range just read.
                                unsafe {
                                    libc::posix_fadvise(
                                        file.as_raw_fd(),
                                        chunk.file_offset as libc::off_t,
                                        chunk.len as libc::off_t,
                                        libc::POSIX_FADV_DONTNEED,
                                    );
                                }
                            }
                            Ok((0usize, chunk.len))
                        })();
                        match read_res {
                            Ok((head, len)) => {
                                if r_tx.send(Ok((buf, head, len, chunk.dst_ptr))).is_err() {
                                    break;
                                }
                            }
                            Err(err) => {
                                let _ = r_tx.send(Err(err));
                                break;
                            }
                        }
                    }
                });
            }
            drop(ready_tx);

            let mut in_flight: std::collections::VecDeque<(PinnedHostBuffer, CudaEvent)> =
                std::collections::VecDeque::with_capacity(ring_count);
            let mut completed = 0usize;
            let mut first_err: Option<anyhow::Error> = None;
            while completed < total_chunks {
                match ready_rx.recv() {
                    Ok(Ok((buf, head, len, dst_ptr))) => {
                        if first_err.is_none() {
                            // SAFETY: `buf` stays alive inside `in_flight` until `ev.synchronize()`.
                            if let Err(err) = unsafe {
                                backend.copy_htod_async_on_stream(
                                    dst_ptr,
                                    &buf.as_slice()[head..head + len],
                                    stream,
                                )
                            } {
                                first_err = Some(err.into());
                            } else if let Ok(ev) = backend.create_event() {
                                // SAFETY: `stream` is live on `backend`'s context.
                                if let Err(err) = unsafe { ev.record_on_raw(stream) } {
                                    first_err = Some(err.into());
                                } else {
                                    in_flight.push_back((buf, ev));
                                }
                            } else {
                                let _ = backend.synchronize();
                                let _ = free_tx.send(buf);
                            }
                        }
                        if in_flight.len() >= (ring_count / 2).max(1)
                            && let Some((done_buf, ev)) = in_flight.pop_front()
                        {
                            let _ = ev.synchronize();
                            let _ = free_tx.send(done_buf);
                        }
                        completed += 1;
                    }
                    Ok(Err(err)) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                        break;
                    }
                    Err(_) => break,
                }
            }
            while let Some((_buf, ev)) = in_flight.pop_front() {
                let _ = ev.synchronize();
            }
            drop(free_tx);
            if let Some(err) = first_err {
                return Err(err);
            }
            backend.synchronize()?;
            Ok(())
        });
        upload_res.context("parallel O_DIRECT pinned-ring VRAM PLE upload")?;
        let _ = rt.maybe_trim_page_cache(EngramCachePolicy::TrimHostRss);

        let mut d_shard_ptrs = backend.alloc_device_bytes_raw(vram_ptrs.len() * 8)?;
        d_shard_ptrs.copy_from_host(bytemuck::cast_slice(&vram_ptrs))?;
        let mut d_layer_mults =
            backend.alloc_device_bytes_raw(layout.layer_multipliers.len() * 8)?;
        d_layer_mults.copy_from_host(bytemuck::cast_slice(&layout.layer_multipliers))?;
        let mut d_head_offsets = backend.alloc_device_bytes_raw(layout.head_offsets.len() * 8)?;
        d_head_offsets.copy_from_host(bytemuck::cast_slice(&layout.head_offsets))?;
        let mut d_head_vocabs = backend.alloc_device_bytes_raw(layout.head_vocabs.len() * 8)?;
        d_head_vocabs.copy_from_host(bytemuck::cast_slice(&layout.head_vocabs))?;
        let max_batch = max_batch.max(64);
        let d_ngrams = backend.alloc_uma_or_device_bytes(max_batch * 3 * 4)?;
        Ok(Self {
            d_shard_ptrs,
            d_layer_mults,
            d_head_offsets,
            d_head_vocabs,
            d_ngrams,
            max_batch,
            rows_per_shard: layout.rows_per_shard,
            total_rows: layout.total_rows,
            weight_scale: layout.weight_scale,
            vram_resident: true,
            _vram_shards: vec![vram_slab],
        })
    }
}

/// Backing buffer for a paged KV layer: either static `DeviceBuffer` or Architecture F's
/// `ElasticVmmKvPool` (permanent virtual address for CUDA graphs + on-demand 2 MiB physical
/// chunk map/unmap so idle KV reclaims ~5-8 GiB of unified memory).
pub(in crate::gpu_engine) enum ElasticKvBacking {
    Device(DeviceBuffer),
    ElasticVmm(ElasticVmmKvPool),
}

impl ElasticKvBacking {
    pub(in crate::gpu_engine) fn device_ptr(&self) -> u64 {
        match self {
            Self::Device(b) => b.device_ptr(),
            Self::ElasticVmm(p) => p.device_ptr(),
        }
    }

    pub(in crate::gpu_engine) fn bytes(&self) -> usize {
        match self {
            Self::Device(b) => b.bytes(),
            Self::ElasticVmm(p) => p.mapped_bytes(),
        }
    }

    pub(in crate::gpu_engine) fn ensure_mapped(&mut self, needed_bytes: usize) -> Result<usize> {
        match self {
            Self::Device(_) => Ok(0),
            Self::ElasticVmm(p) => Ok(p.ensure_mapped(needed_bytes)?),
        }
    }

    pub(in crate::gpu_engine) fn reclaim_idle_above(&mut self, active_bytes: usize) -> Result<usize> {
        match self {
            Self::Device(_) => Ok(0),
            Self::ElasticVmm(p) => Ok(p.reclaim_idle_above(active_bytes)?),
        }
    }
}

/// One full-attention layer's paged FP8 KV: `[pages, 16, 2, 256]` K / V bytes and
/// `[pages, 16, 2]` F32 K / V scales (the layout of the V13 paged kernels).
pub(in crate::gpu_engine) struct PagedKvLayer {
    pub(in crate::gpu_engine) k_pages: ElasticKvBacking,
    pub(in crate::gpu_engine) k_scales: DeviceBuffer,
    pub(in crate::gpu_engine) v_pages: ElasticKvBacking,
    pub(in crate::gpu_engine) v_scales: DeviceBuffer,
}

/// Device side of continuous batching: 10 paged KV layers, per-slot recurrent state
/// (`[30 x 1 MiB SSM | 30 x 96 KiB conv | 288 KiB PLE conv]` per slot), the per-row pointer
/// tables the multi-slot GDN kernel reads, and per-row page tables / sequence lengths.
pub(in crate::gpu_engine) struct ConcurrentGpuPool {
    pub(in crate::gpu_engine) kv_layers: Vec<PagedKvLayer>,
    pub(in crate::gpu_engine) slot_state: ElasticKvBacking,
    /// `[30, 64]` u64: row `c` of GDN layer `lin` -> that row's slot SSM state.
    pub(in crate::gpu_engine) ssm_ptr_tables: DeviceBuffer,
    /// `[30, 64]` u64: row `c` of GDN layer `lin` -> that row's slot conv state.
    pub(in crate::gpu_engine) conv_ptr_tables: DeviceBuffer,
    /// `[64, 16]` u32 last-reader tickets of `gdn_decode_multi_slot_v13_sm120` (self-resetting).
    pub(in crate::gpu_engine) conv_tickets: DeviceBuffer,
    /// `[64, max_pages_per_seq]` i32 page table per batch row.
    pub(in crate::gpu_engine) page_tables: DeviceBuffer,
    /// `[64]` i32 KV rows per batch row (including this step's token).
    pub(in crate::gpu_engine) seq_lens: DeviceBuffer,
    /// `[64]` i32 KV rows BEFORE this step's token (`kv_len - 1`) for the `8:1` GQA-shared
    /// V25 Tensor Core paged decode kernel (`K = 1`).
    pub(in crate::gpu_engine) base_seq_lens: DeviceBuffer,
    pub(in crate::gpu_engine) max_pages_per_seq: usize,
    /// `(slot, live SSM bank)` of each batch row the pointer tables were last built for.
    pub(in crate::gpu_engine) row_slots: Vec<(usize, u8)>,
    /// Page table last uploaded for each batch row.
    pub(in crate::gpu_engine) row_tables: Vec<Vec<u32>>,
    /// `(C, attn_splits)` decode graphs (`C = 2..=64`), bounded to [`MAX_CONCURRENT_DECODE_GRAPHS`].
    pub(in crate::gpu_engine) decode_graphs: HashMap<(usize, usize), ConcurrentDecodeGraph>,
    /// LRU order for [`Self::decode_graphs`] so long-running servers stay memory-bounded.
    pub(in crate::gpu_engine) decode_graph_lru: std::collections::VecDeque<(usize, usize)>,
    /// `(C, attn_splits)` capture failure tracker (per-key retry budget; failed keys stay eager).
    pub(in crate::gpu_engine) graph_failures: GraphCaptureFailureTracker<(usize, usize)>,
    /// `(C, attn_splits)` buckets that have completed at least one eager warmup step before
    /// first CUDA graph capture so lazy kernel/plan init cannot trip capture.
    pub(in crate::gpu_engine) warmed_buckets: HashSet<(usize, usize)>,
    /// `[64]` u64 per-row Layer-1 PLE conv pointers for the V14.1 multi-slot PLE kernel
    /// (uploaded each step, <= 512 bytes; captured graphs read it at a fixed address).
    pub(in crate::gpu_engine) ple_conv_ptrs: DeviceBuffer,
    /// Pinned readback of the GPU-reduced `lm_head` ([`CONCURRENT_TOPK_READBACK_BYTES`]).
    pub(in crate::gpu_engine) topk_readback: PinnedHostBuffer,
    /// Double-buffered pinned per-step control staging (`[0..256)` toks, `[256..512)` pos,
    /// `[512..768)` lens, `[768..1024)` base_lens, `[1024..1536)` ple_conv_ptrs) so step N+1
    /// writes host controls without racing step N's in-flight H2D copies.
    pub(in crate::gpu_engine) step_ctrl_pinned: [PinnedHostBuffer; 2],
    pub(in crate::gpu_engine) step_ctrl_buf_idx: usize,
    /// Safe 1.4 MiB scratch target for padded cliff-aware CUDA graph bucket rows (`c..bucket`)
    /// so dummy rows never corrupt any live slot's SSM, conv, PLE, or KV page state.
    pub(in crate::gpu_engine) dummy_ssm_layer: DeviceBuffer,
    pub(in crate::gpu_engine) dummy_conv_layer: DeviceBuffer,
    pub(in crate::gpu_engine) dummy_ple_conv: DeviceBuffer,
    pub(in crate::gpu_engine) dummy_kv_page_id: u32,
    /// Concurrent speculative buffers, `None` unless DFlash2 FP8, all 18 V25 kernels and
    /// enough VRAM are present (see [`plan_concurrent_pool_with_spec`]).
    pub(in crate::gpu_engine) spec: Option<ConcurrentSpecPool>,
}

/// Device side of concurrent speculative decode for the first `spec_slots` pool slots:
/// per-slot DFlash2 rings and alternate SSM banks, verify conv / replay history, batched
/// DFlash2 draft scratch, the batched verify `lm_head`, per-slot control tables, and the
/// shortlist with its conversation-local appendix. Sizes follow [`ConcurrentSpecLayout`].
pub(in crate::gpu_engine) struct ConcurrentSpecPool {
    pub(in crate::gpu_engine) spec_slots: usize,
    /// `min(spec_slots * 16, 384)` verify rows.
    pub(in crate::gpu_engine) b_max: usize,
    /// `[spec_slots, 5, 2, 2048, 2, 128]` BF16, slot `s` at `s * 10 MiB`.
    pub(in crate::gpu_engine) dflash2_rings: ElasticKvBacking,
    pub(in crate::gpu_engine) dflash2_coverage: Vec<Dflash2Coverage>,
    /// `[spec_slots, 30, 32, 128, 128]` BF16.
    pub(in crate::gpu_engine) slot_state_alt: ElasticKvBacking,
    /// Live SSM bank per slot: `0` = `pool.slot_state`, `1` = `slot_state_alt`.
    pub(in crate::gpu_engine) ssm_bank: Vec<u8>,
    /// Runtime-packed `[30, C, K + 3, 8192]` F32: rows `0..3` the pre-step conv state, then
    /// `K` rows (see [`ConcurrentSpecLayout::gdn_conv_hist`]).
    pub(in crate::gpu_engine) gdn_conv_hist: DeviceBuffer,
    /// `[30, spec_slots, 15, 48 * 128]` BF16 (bank 0).
    pub(in crate::gpu_engine) gdn_replay_kv: DeviceBuffer,
    /// `[30, spec_slots, 15, 64]` F32 (bank 0).
    pub(in crate::gpu_engine) gdn_replay_gb: DeviceBuffer,
    /// Optional bank 1 ping-pong replay logs for `V34_GDN_VERIFY_DEFERRED_REPLAY`.
    pub(in crate::gpu_engine) gdn_replay_kv_alt: Option<DeviceBuffer>,
    pub(in crate::gpu_engine) gdn_replay_gb_alt: Option<DeviceBuffer>,
    /// Per-slot deferred GDN replay state machine.
    pub(in crate::gpu_engine) deferred_gdn: DeferredGdnReplayTracker,
    /// Runtime-packed `[C, K + 9, 8192]` F32: rows `0..9` the pre-step PLE conv window, then
    /// `K` rows.
    pub(in crate::gpu_engine) ple_conv_hist: DeviceBuffer,
    /// `[spec_slots * 32]` u32 arrival counters (zeroed, self-resetting).
    pub(in crate::gpu_engine) head_done: DeviceBuffer,
    /// `[B_max, 5, 2048]` F32.
    pub(in crate::gpu_engine) dflash2_verify_taps: DeviceBuffer,
    pub(in crate::gpu_engine) blk_h: DeviceBuffer,        // [B_max, 2048] bf16
    pub(in crate::gpu_engine) blk_res: DeviceBuffer,      // [B_max, 2048] bf16
    pub(in crate::gpu_engine) blk_norm: DeviceBuffer,     // [B_max, 2048] bf16
    pub(in crate::gpu_engine) blk_conv: DeviceBuffer,     // [B_max, 2048] bf16
    pub(in crate::gpu_engine) blk_qkv: DeviceBuffer,      // [B_max, 2560] bf16
    pub(in crate::gpu_engine) blk_attn_out: DeviceBuffer, // [B_max, 2048] bf16
    pub(in crate::gpu_engine) blk_mlp_gu: DeviceBuffer,   // [B_max, 12288] bf16
    pub(in crate::gpu_engine) blk_mlp_mid: DeviceBuffer,  // [B_max, 6144] bf16
    pub(in crate::gpu_engine) tail_hidden: DeviceBuffer,  // [B_max, 2048] bf16
    pub(in crate::gpu_engine) proj_hidden: DeviceBuffer,  // [B_max, 256] bf16
    pub(in crate::gpu_engine) dflash2_splitkv_out: DeviceBuffer, // [B_max, 16, 16, 128] f32
    pub(in crate::gpu_engine) dflash2_splitkv_m: DeviceBuffer,   // [B_max, 16, 16] f32
    pub(in crate::gpu_engine) dflash2_splitkv_l: DeviceBuffer,   // [B_max, 16, 16] f32
    pub(in crate::gpu_engine) d_cand_ids: DeviceBuffer,          // [B_max, 32] i32 draft lm_head Top-32 ids
    pub(in crate::gpu_engine) d_cand_probs: DeviceBuffer,        // [B_max, 32] f32 their T = 1 softmax
    pub(in crate::gpu_engine) d_draft_topk_ids: DeviceBuffer,    // [B_max, 32] i32 selector distributions
    pub(in crate::gpu_engine) d_draft_probs: DeviceBuffer,       // [B_max, 32] f32
    /// `[128, vocab]` F32 batched verify logits (one `cuBLASLt` call per 128 rows); `None`
    /// with the fused V27 `lm_head`, which never materializes logits.
    pub(in crate::gpu_engine) multi_slot_logits: Option<DeviceBuffer>,
    /// `[B_max, 16, 32]` F32 / i32 Stage-1 Top-32 partials.
    pub(in crate::gpu_engine) lmhead_stage1_vals: DeviceBuffer,
    pub(in crate::gpu_engine) lmhead_stage1_ids: DeviceBuffer,
    /// Single 2 MiB `HOST_NUMA` VMM slab backing all 10 Stage-A metadata tables on GB10.
    pub(in crate::gpu_engine) _uma_ctrl_slab: Option<HostNumaVmmBuffer>,
    pub(in crate::gpu_engine) d_slot_ids: UmaMetaSlot,         // [spec_slots] i32 pool slot (= ring slot) per row
    pub(in crate::gpu_engine) d_base_pos: UmaMetaSlot,         // [spec_slots] i32 fed token position per row
    pub(in crate::gpu_engine) d_ctx_from: UmaMetaSlot,         // [spec_slots] i32 min valid ring pos per row (V31 partial)
    pub(in crate::gpu_engine) d_anchors: UmaMetaSlot,          // [spec_slots] i32 fed token per row
    pub(in crate::gpu_engine) d_tokens: DeviceBuffer,          // [B_max] i32 verify tokens
    pub(in crate::gpu_engine) d_draft_ids: DeviceBuffer,       // [spec_slots * 15] i32
    pub(in crate::gpu_engine) d_accepted_ids: DeviceBuffer,    // [B_max] i32
    pub(in crate::gpu_engine) d_num_accepted: DeviceBuffer,    // [spec_slots] i32
    /// `[spec_slots]` i32 real draft count per slot (`slot_draft_lens` of the V29 verify):
    /// rows past it are padding the verify never reads.
    pub(in crate::gpu_engine) d_slot_draft_lens: DeviceBuffer,
    /// `[2, spec_slots, 3]` F32 `[inv_temp, top_p, min_p]`: draft selector, then verify.
    pub(in crate::gpu_engine) d_sample_f32: UmaMetaSlot,
    /// `[2, spec_slots, 4]` u32 `[seed_lo, seed_hi, philox_step, top_k]`: draft, then verify.
    pub(in crate::gpu_engine) d_rng_u32: UmaMetaSlot,
    pub(in crate::gpu_engine) d_ssm_live_ptrs: UmaMetaSlot,    // [30 * spec_slots] u64
    pub(in crate::gpu_engine) d_ssm_alt_ptrs: UmaMetaSlot,     // [30 * spec_slots] u64
    pub(in crate::gpu_engine) d_prev_replay_kv_ptrs: UmaMetaSlot, // [30 * spec_slots] u64
    pub(in crate::gpu_engine) d_prev_replay_gb_ptrs: UmaMetaSlot, // [30 * spec_slots] u64
    pub(in crate::gpu_engine) d_out_replay_kv_ptrs: UmaMetaSlot,  // [30 * spec_slots] u64
    pub(in crate::gpu_engine) d_out_replay_gb_ptrs: UmaMetaSlot,  // [30 * spec_slots] u64
    pub(in crate::gpu_engine) d_prev_adv: UmaMetaSlot,            // [spec_slots] i32
    pub(in crate::gpu_engine) d_row_pos: UmaMetaSlot,          // [B_max] i32 absolute position per DFlash2 row
    pub(in crate::gpu_engine) d_row_slots: UmaMetaSlot,        // [B_max] i32 ring slot per DFlash2 row
    /// `[2, B_max]` i32: candidate lens, then draft top-k lens.
    pub(in crate::gpu_engine) d_lens: DeviceBuffer,
    /// Per slot `(seed, next Philox step)`, set on the slot's first speculative round.
    pub(in crate::gpu_engine) rng: Vec<Option<(u64, u32)>>,
    /// Per-slot rolling acceptance trackers for breakeven gating.
    pub(in crate::gpu_engine) slot_spec_trackers: Vec<SlotSpecTracker>,
    /// 4 KiB: 896-byte draft readback or 1,152-byte accept readback.
    pub(in crate::gpu_engine) pinned_readback: PinnedHostBuffer,
    /// `[base_len + 1024]` i32: the static shortlist, then the live appendix.
    pub(in crate::gpu_engine) shortlist_ids: DeviceBuffer,
    /// `[1]` i32: live shortlist length, rewritten before every draft so the captured draft
    /// graph (Graph A) replays `dflash2_shortlist_lmhead_dynlen_v29_sm120` unchanged.
    pub(in crate::gpu_engine) d_short_len: DeviceBuffer,
    pub(in crate::gpu_engine) shortlist_appendix: DynamicShortlistAppendix,
    /// Split-KV partitions of this round's verify attention (part of its graph key).
    pub(in crate::gpu_engine) verify_attn_splits: usize,
    /// Captured verify graphs per `(c, k, ple_active, w4a4_moe, splits)` round shape.
    pub(in crate::gpu_engine) spec_graphs: SpecGraphCache<SpecRoundGraphs>,
    /// Graph A: the captured DFlash2 draft per `c` (keyed `(c, 8, false, false)`).
    pub(in crate::gpu_engine) draft_graphs: SpecGraphCache<CapturedGraph>,
}

/// The [`CONCURRENT_SPEC_GRAPH_STAGES`] captured verify graphs of one round shape (stage 2 may
/// remain `None` when first captured on a masked round, then filled on the first unmasked
/// round), plus the host HC ping-pong state Layer 0 leaves (later stages depend on it).
pub(in crate::gpu_engine) struct SpecRoundGraphs {
    pub(in crate::gpu_engine) stages: [Option<CapturedGraph>; CONCURRENT_SPEC_GRAPH_STAGES],
    /// Captured CUDA Graph for masked Stage-2 LM-head verify (bound to fixed-VA `d_vocab_mask`).
    pub(in crate::gpu_engine) stage2_masked: Option<CapturedGraph>,
    /// Device pointer `d_vocab_mask` captured inside `stage2_masked` (re-captured only if resized).
    pub(in crate::gpu_engine) stage2_masked_ptr: u64,
    pub(in crate::gpu_engine) hc_after_l0: HcPingPongState,
}

impl ConcurrentSpecPool {
    pub(in crate::gpu_engine) fn new(
        backend: &CudaBackend,
        spec_slots: usize,
        lm_head: SpecLmHead,
        base_shortlist: &[i32],
        max_verify_rows: usize,
    ) -> Result<Self> {
        let lay = ConcurrentSpecLayout::with_lmhead_and_max_rows(
            spec_slots,
            lm_head.vocab_size,
            lm_head.fused,
            max_verify_rows,
        );
        if lay.spec_slots < 2 {
            bail!("concurrent speculative pool needs at least 2 slots, got {spec_slots}");
        }
        let (s, b) = (lay.spec_slots, lay.b_max);
        let raw = |bytes: usize, what: &str| {
            backend
                .alloc_device_bytes_raw(bytes)
                .with_context(|| format!("alloc concurrent spec {what}"))
        };
        let zeroed = |bytes: usize, what: &str| {
            backend
                .alloc_device_bytes(bytes)
                .with_context(|| format!("alloc concurrent spec {what}"))
        };
        let mut shortlist_ids =
            zeroed((base_shortlist.len() + DFLASH2_CTX_SHORTLIST_CAP) * 4, "shortlist ids")?;
        if !base_shortlist.is_empty() {
            shortlist_ids
                .copy_from_host(i32_slice_as_bytes(base_shortlist))
                .context("upload concurrent spec base shortlist")?;
        }
        let mut uma_ctrl_slab = if backend.supports_host_numa_vmm() {
            backend.alloc_host_numa_vmm(256 * 1024).ok()
        } else {
            None
        };
        let mut slab_cursor = 0usize;
        let mut alloc_meta = |bytes: usize, label: &str| -> Result<UmaMetaSlot> {
            if let Some(ref slab) = uma_ctrl_slab {
                let aligned = (slab_cursor + 255) & !255;
                let end = aligned + bytes;
                if end <= slab.len() {
                    slab_cursor = end;
                    return Ok(UmaMetaSlot {
                        _fallback: None,
                        ptr: slab.device_ptr() + aligned as u64,
                        bytes,
                    });
                }
            }
            let dev = zeroed(bytes, label)?;
            let ptr = dev.device_ptr();
            Ok(UmaMetaSlot {
                _fallback: Some(dev),
                ptr,
                bytes,
            })
        };
        let d_slot_ids = alloc_meta(s * 4, "slot ids")?;
        let d_base_pos = alloc_meta(s * 4, "base pos")?;
        let d_ctx_from = alloc_meta(s * 4, "ctx from")?;
        let d_anchors = alloc_meta(s * 4, "anchors")?;
        let d_sample_f32 = alloc_meta(2 * s * 3 * 4, "sample f32")?;
        let d_rng_u32 = alloc_meta(2 * s * 4 * 4, "rng u32")?;
        let d_ssm_live_ptrs = alloc_meta(CONCURRENT_GDN_LAYERS * s * 8, "live SSM ptrs")?;
        let d_ssm_alt_ptrs = alloc_meta(CONCURRENT_GDN_LAYERS * s * 8, "alt SSM ptrs")?;
        let d_prev_replay_kv_ptrs =
            alloc_meta(CONCURRENT_GDN_LAYERS * s * 8, "prev replay kv ptrs")?;
        let d_prev_replay_gb_ptrs =
            alloc_meta(CONCURRENT_GDN_LAYERS * s * 8, "prev replay gb ptrs")?;
        let d_out_replay_kv_ptrs =
            alloc_meta(CONCURRENT_GDN_LAYERS * s * 8, "out replay kv ptrs")?;
        let d_out_replay_gb_ptrs =
            alloc_meta(CONCURRENT_GDN_LAYERS * s * 8, "out replay gb ptrs")?;
        let d_prev_adv = alloc_meta(s * 4, "prev deferred adv")?;
        let d_row_pos = alloc_meta(b * 4, "row positions")?;
        let d_row_slots = alloc_meta(b * 4, "row slots")?;
        if uma_ctrl_slab.is_some() && slab_cursor == 0 {
            uma_ctrl_slab = None;
        }
        let props = backend.device_properties();
        let elastic_spec = props.vmm_supported && s >= 16;
        let init_spec_slots = 8.min(s);
        let alloc_elastic_spec = |total_bytes: usize, init_bytes: usize, what: &str| -> Result<ElasticKvBacking> {
            if elastic_spec && total_bytes > init_bytes {
                if let Ok(pool) = backend.alloc_elastic_vmm_kv_pool(total_bytes, init_bytes, init_bytes) {
                    return Ok(ElasticKvBacking::ElasticVmm(pool));
                }
            }
            Ok(ElasticKvBacking::Device(raw(total_bytes, what)?))
        };
        Ok(Self {
            spec_slots: s,
            b_max: b,
            dflash2_rings: alloc_elastic_spec(
                lay.rings,
                init_spec_slots * CONCURRENT_SPEC_RING_BYTES,
                "DFlash2 rings",
            )?,
            dflash2_coverage: vec![Dflash2Coverage::default(); s],
            slot_state_alt: alloc_elastic_spec(
                lay.slot_state_alt,
                init_spec_slots * CONCURRENT_GDN_LAYERS * CONCURRENT_SSM_LAYER_BYTES,
                "alt SSM bank",
            )?,
            ssm_bank: vec![0; s],
            gdn_conv_hist: raw(lay.gdn_conv_hist, "GDN conv history")?,
            gdn_replay_kv: raw(lay.gdn_replay_kv, "GDN replay kv")?,
            gdn_replay_gb: raw(lay.gdn_replay_gb, "GDN replay g/beta")?,
            gdn_replay_kv_alt: backend.alloc_device_bytes_raw(lay.gdn_replay_kv).ok(),
            gdn_replay_gb_alt: backend.alloc_device_bytes_raw(lay.gdn_replay_gb).ok(),
            deferred_gdn: DeferredGdnReplayTracker::new(s),
            ple_conv_hist: raw(lay.ple_conv_hist, "PLE conv history")?,
            head_done: zeroed(lay.head_done, "head_done")?,
            dflash2_verify_taps: raw(lay.verify_taps, "verify taps")?,
            blk_h: raw(lay.blk_row, "blk_h")?,
            blk_res: raw(lay.blk_row, "blk_res")?,
            blk_norm: raw(lay.blk_row, "blk_norm")?,
            blk_conv: raw(lay.blk_row, "blk_conv")?,
            blk_qkv: raw(lay.blk_qkv, "blk_qkv")?,
            blk_attn_out: raw(lay.blk_row, "blk_attn_out")?,
            blk_mlp_gu: raw(lay.blk_mlp_gu, "blk_mlp_gu")?,
            blk_mlp_mid: raw(lay.blk_mlp_mid, "blk_mlp_mid")?,
            tail_hidden: raw(lay.blk_row, "tail_hidden")?,
            proj_hidden: raw(lay.proj_hidden, "proj_hidden")?,
            dflash2_splitkv_out: raw(lay.splitkv_out, "splitkv out")?,
            dflash2_splitkv_m: raw(lay.splitkv_ml, "splitkv m")?,
            dflash2_splitkv_l: raw(lay.splitkv_ml, "splitkv l")?,
            d_cand_ids: raw(lay.draft_topk, "draft candidate ids")?,
            d_cand_probs: raw(lay.draft_topk, "draft candidate probs")?,
            d_draft_topk_ids: raw(lay.draft_topk, "draft top-k ids")?,
            d_draft_probs: raw(lay.draft_topk, "draft probs")?,
            multi_slot_logits: if lay.multi_slot_logits > 0 {
                Some(raw(lay.multi_slot_logits, "multi-slot logits")?)
            } else {
                None
            },
            lmhead_stage1_vals: raw(lay.lmhead_stage1, "lm_head stage-1 vals")?,
            lmhead_stage1_ids: raw(lay.lmhead_stage1, "lm_head stage-1 ids")?,
            _uma_ctrl_slab: uma_ctrl_slab,
            d_slot_ids,
            d_base_pos,
            d_ctx_from,
            d_anchors,
            d_tokens: zeroed(b * 4, "tokens")?,
            d_draft_ids: zeroed(s * super::CONCURRENT_SPEC_REPLAY_ROWS * 4, "draft ids")?,
            d_accepted_ids: zeroed(b * 4, "accepted ids")?,
            d_num_accepted: zeroed(s * 4, "num accepted")?,
            d_slot_draft_lens: zeroed(s * 4, "slot draft lens")?,
            d_sample_f32,
            d_rng_u32,
            d_ssm_live_ptrs,
            d_ssm_alt_ptrs,
            d_prev_replay_kv_ptrs,
            d_prev_replay_gb_ptrs,
            d_out_replay_kv_ptrs,
            d_out_replay_gb_ptrs,
            d_prev_adv,
            d_row_pos,
            d_row_slots,
            d_lens: zeroed(2 * b * 4, "top-k lens")?,
            rng: vec![None; s],
            slot_spec_trackers: vec![SlotSpecTracker::default(); s],
            pinned_readback: backend
                .alloc_pinned_host_bytes(CONCURRENT_SPEC_PINNED_READBACK_BYTES)
                .context("alloc concurrent spec pinned readback")?,
            shortlist_ids,
            d_short_len: zeroed(4, "shortlist length")?,
            shortlist_appendix: DynamicShortlistAppendix::new(base_shortlist),
            verify_attn_splits: 1,
            spec_graphs: SpecGraphCache::default(),
            draft_graphs: SpecGraphCache::default(),
        })
    }

    /// Device bytes actually allocated (`/debug/profile` checks it against the plan).
    pub(in crate::gpu_engine) fn device_bytes(&self) -> usize {
        self.dflash2_rings.bytes()
            + self.slot_state_alt.bytes()
            + [
                &self.gdn_conv_hist,
                &self.gdn_replay_kv,
                &self.gdn_replay_gb,
            &self.ple_conv_hist,
            &self.head_done,
            &self.dflash2_verify_taps,
            &self.blk_h,
            &self.blk_res,
            &self.blk_norm,
            &self.blk_conv,
            &self.blk_qkv,
            &self.blk_attn_out,
            &self.blk_mlp_gu,
            &self.blk_mlp_mid,
            &self.tail_hidden,
            &self.proj_hidden,
            &self.dflash2_splitkv_out,
            &self.dflash2_splitkv_m,
            &self.dflash2_splitkv_l,
            &self.d_cand_ids,
            &self.d_cand_probs,
            &self.d_draft_topk_ids,
            &self.d_draft_probs,
            &self.lmhead_stage1_vals,
            &self.lmhead_stage1_ids,
            &self.d_tokens,
            &self.d_draft_ids,
            &self.d_accepted_ids,
            &self.d_num_accepted,
            &self.d_slot_draft_lens,
            &self.d_lens,
            &self.shortlist_ids,
            &self.d_short_len,
        ]
        .iter()
        .map(|b| b.bytes())
        .sum::<usize>()
            + [
                &self.d_slot_ids,
                &self.d_base_pos,
                &self.d_ctx_from,
                &self.d_anchors,
                &self.d_sample_f32,
                &self.d_rng_u32,
                &self.d_ssm_live_ptrs,
                &self.d_ssm_alt_ptrs,
                &self.d_row_pos,
                &self.d_row_slots,
            ]
            .iter()
            .map(|b| b.bytes())
            .sum::<usize>()
            + self.multi_slot_logits.as_ref().map_or(0, DeviceBuffer::bytes)
    }

    pub(in crate::gpu_engine) fn ensure_slots_mapped(&mut self, max_slot_exclusive: usize) -> Result<()> {
        let slots = max_slot_exclusive.min(self.spec_slots);
        if slots == 0 {
            return Ok(());
        }
        self.dflash2_rings
            .ensure_mapped(slots * CONCURRENT_SPEC_RING_BYTES)?;
        self.slot_state_alt
            .ensure_mapped(slots * CONCURRENT_GDN_LAYERS * CONCURRENT_SSM_LAYER_BYTES)?;
        Ok(())
    }

    pub(in crate::gpu_engine) fn reclaim_idle_slots(&mut self) -> Result<usize> {
        let mut reclaimed = 0usize;
        reclaimed += self.dflash2_rings.reclaim_idle_above(0)?;
        reclaimed += self.slot_state_alt.reclaim_idle_above(0)?;
        Ok(reclaimed)
    }

    pub(in crate::gpu_engine) fn ring_ptr(&self, slot: usize) -> u64 {
        self.dflash2_rings.device_ptr() + (slot * CONCURRENT_SPEC_RING_BYTES) as u64
    }

    /// Slot `slot`'s alternate SSM state of GDN layer `lin` (bank 1).
    pub(in crate::gpu_engine) fn alt_ssm_ptr(&self, slot: usize, lin: usize) -> u64 {
        self.slot_state_alt.device_ptr()
            + ((slot * CONCURRENT_GDN_LAYERS + lin) * CONCURRENT_SSM_LAYER_BYTES) as u64
    }

    /// Live shortlist length (static base plus appendix) for the draft `lm_head`.
    pub(in crate::gpu_engine) fn deferred_replay_ready(&self) -> bool {
        self.gdn_replay_kv_alt.is_some() && self.gdn_replay_gb_alt.is_some()
    }

    pub(in crate::gpu_engine) fn replay_kv_slot_ptr(&self, bank: u8, lin: usize, slot: usize) -> u64 {
        let base = if bank == 1 {
            self.gdn_replay_kv_alt
                .as_ref()
                .map_or_else(|| self.gdn_replay_kv.device_ptr(), DeviceBuffer::device_ptr)
        } else {
            self.gdn_replay_kv.device_ptr()
        };
        let stride_bytes = CONCURRENT_SPEC_REPLAY_ROWS * 48 * 128 * 2;
        base + ((lin * self.spec_slots + slot) * stride_bytes) as u64
    }

    pub(in crate::gpu_engine) fn replay_gb_slot_ptr(&self, bank: u8, lin: usize, slot: usize) -> u64 {
        let base = if bank == 1 {
            self.gdn_replay_gb_alt
                .as_ref()
                .map_or_else(|| self.gdn_replay_gb.device_ptr(), DeviceBuffer::device_ptr)
        } else {
            self.gdn_replay_gb.device_ptr()
        };
        let stride_bytes = CONCURRENT_SPEC_REPLAY_ROWS * 64 * 4;
        base + ((lin * self.spec_slots + slot) * stride_bytes) as u64
    }

    pub(in crate::gpu_engine) fn shortlist_len(&self) -> usize {
        self.shortlist_appendix.base_len() + self.shortlist_appendix.tokens().len()
    }

    /// Writes the live shortlist length to `d_short_len`, then the whole 1,024-entry appendix
    /// region when it changed, zero past the live entries, so released slots' ids never stay
    /// on the GPU. Stream-ordered.
    pub(in crate::gpu_engine) fn upload_shortlist_appendix(
        &mut self,
        mem_ops: &CudaMemOps,
        stream: *mut c_void,
    ) -> Result<()> {
        // The 4-byte device length is written every call (also before the first appendix
        // change), so it always matches the ids the next draft reads.
        let len = [self.shortlist_len() as i32];
        mem_ops.memcpy_htod_async(self.d_short_len.device_ptr(), i32_slice_as_bytes(&len), stream)?;
        if !self.shortlist_appendix.take_dirty() {
            return Ok(());
        }
        let payload = self.shortlist_appendix.device_payload();
        mem_ops.memcpy_htod_async(
            self.shortlist_ids.device_ptr() + (self.shortlist_appendix.base_len() * 4) as u64,
            i32_slice_as_bytes(&payload),
            stream,
        )
    }

    /// Drops `slot`'s appendix tokens (host and device) and its ring / bank bookkeeping.
    pub(in crate::gpu_engine) fn release_slot(&mut self, slot: usize, mem_ops: &CudaMemOps, stream: *mut c_void) -> Result<()> {
        if slot >= self.spec_slots {
            return Ok(());
        }
        self.dflash2_coverage[slot].reset();
        self.ssm_bank[slot] = 0;
        self.deferred_gdn.clear_slot(slot);
        self.rng[slot] = None;
        self.shortlist_appendix.release_slot(slot);
        self.upload_shortlist_appendix(mem_ops, stream)
    }
}

impl ConcurrentGpuPool {
    pub(in crate::gpu_engine) fn alloc(backend: &CudaBackend, plan: &SlotCapacityPlan, max_seq_len: usize) -> Result<Self> {
        use qwen4_cache::paged_slot_pool::{KV_PAGE_TOKENS, MAX_CONCURRENT_SLOTS};
        // Place `dummy_kv_page_id` at the start of a disjoint 2 MiB VMM tail chunk above all
        // scheduler-owned pages (`0..plan.kv_pages`) so padded cliff-aware CUDA graph bucket
        // rows never touch live KV pages AND never fault on unmapped ElasticVmmKvPool tails.
        let kv_row_bytes = qwen4_core::NUM_KV_HEADS * qwen4_core::FULL_HEAD_DIM;
        let kv_page_bytes = KV_PAGE_TOKENS * kv_row_bytes;
        let pages_per_vmm_chunk = (2 * 1024 * 1024) / kv_page_bytes;
        let dummy_kv_page_usize = plan.kv_pages.div_ceil(pages_per_vmm_chunk) * pages_per_vmm_chunk;
        let dummy_kv_page_id = dummy_kv_page_usize as u32;
        let elastic_kv_layer_bytes = dummy_kv_page_usize * kv_page_bytes;
        let rows = (dummy_kv_page_usize + 1) * KV_PAGE_TOKENS;
        let scale_row_bytes = qwen4_core::NUM_KV_HEADS * 4;
        let total_kv_layer_bytes = rows * kv_row_bytes;
        let props = backend.device_properties();
        let elastic_env = std::env::var("QWEN4_ELASTIC_VMM_KV").ok();
        let elastic_vmm = props.vmm_supported
            && (((props.unified_memory || props.sm_count >= 180)
                && super::parse_default_on_env(elastic_env.as_deref()))
                || matches!(
                    elastic_env.as_deref().map(str::trim),
                    Some("1" | "true" | "on")
                ));
        // Keep a modest resident floor (8 MiB/layer = 160 MiB across 10 K+V layers) plus the
        // 2 MiB pinned tail chunk for `dummy_kv_page_id`, growing elastically in 2 MiB chunks.
        let min_resident_bytes = super::concurrent_kv_initial_resident_bytes(elastic_kv_layer_bytes);
        let alloc_kv_buf = || -> Result<ElasticKvBacking> {
            if elastic_vmm {
                if let Ok(pool) = backend.alloc_elastic_vmm_kv_pool_with_pinned_tail(
                    elastic_kv_layer_bytes,
                    min_resident_bytes,
                    min_resident_bytes,
                ) {
                    return Ok(ElasticKvBacking::ElasticVmm(pool));
                }
            }
            Ok(ElasticKvBacking::Device(
                backend.alloc_device_bytes_raw(total_kv_layer_bytes)?,
            ))
        };
        let kv_layers = (0..qwen4_core::NUM_FULL_ATTENTION_LAYERS)
            .map(|_| {
                Ok(PagedKvLayer {
                    k_pages: alloc_kv_buf()?,
                    k_scales: backend.alloc_device_bytes_raw(rows * scale_row_bytes)?,
                    v_pages: alloc_kv_buf()?,
                    v_scales: backend.alloc_device_bytes_raw(rows * scale_row_bytes)?,
                })
            })
            .collect::<Result<Vec<_>>>()
            .context("alloc paged KV pool")?;
        if elastic_vmm
            && kv_layers
                .first()
                .is_some_and(|l| matches!(l.k_pages, ElasticKvBacking::ElasticVmm(_)))
        {
            info!(
                reserved_mib = (total_kv_layer_bytes * 20) / (1024 * 1024),
                initial_mib = (min_resident_bytes * 20) / (1024 * 1024),
                "Architecture F: enabled Elastic 2 MiB VMM KV pool (fixed VA for CUDA graphs)"
            );
        }
        let max_pages_per_seq = max_seq_len.div_ceil(KV_PAGE_TOKENS);
        let table_bytes = CONCURRENT_GDN_LAYERS * MAX_CONCURRENT_SLOTS * 8;
        // Control staging: tokens + pos + seq_lens + base_seq_lens + ple_conv_ptrs + VRAM engram n-grams.
        let ctrl_bytes = MAX_CONCURRENT_SLOTS * 4 * 4
            + CONCURRENT_PLE_PTR_TABLE_BYTES
            + MAX_CONCURRENT_SLOTS * 12;
        let slot_state_total = plan.slots * CONCURRENT_SLOT_STATE_BYTES;
        let slot_state_init = 8.min(plan.slots) * CONCURRENT_SLOT_STATE_BYTES;
        let slot_state = if props.vmm_supported && plan.slots >= 16 && slot_state_total > slot_state_init {
            match backend.alloc_elastic_vmm_kv_pool(slot_state_total, slot_state_init, slot_state_init) {
                Ok(pool) => ElasticKvBacking::ElasticVmm(pool),
                Err(_) => ElasticKvBacking::Device(
                    backend
                        .alloc_device_bytes_raw(slot_state_total)
                        .context("alloc slot recurrent state")?,
                ),
            }
        } else {
            ElasticKvBacking::Device(
                backend
                    .alloc_device_bytes_raw(slot_state_total)
                    .context("alloc slot recurrent state")?,
            )
        };
        Ok(Self {
            kv_layers,
            slot_state,
            ssm_ptr_tables: backend.alloc_device_bytes(table_bytes)?,
            conv_ptr_tables: backend.alloc_device_bytes(table_bytes)?,
            conv_tickets: backend.alloc_device_bytes(MAX_CONCURRENT_SLOTS * 16 * 4)?,
            page_tables: backend.alloc_device_bytes(MAX_CONCURRENT_SLOTS * max_pages_per_seq * 4)?,
            seq_lens: backend.alloc_device_bytes(MAX_CONCURRENT_SLOTS * 4)?,
            base_seq_lens: backend.alloc_device_bytes(MAX_CONCURRENT_SLOTS * 4)?,
            max_pages_per_seq,
            row_slots: Vec::new(),
            row_tables: Vec::new(),
            decode_graphs: HashMap::new(),
            decode_graph_lru: std::collections::VecDeque::new(),
            graph_failures: GraphCaptureFailureTracker::new(2),
            warmed_buckets: HashSet::new(),
            ple_conv_ptrs: backend.alloc_device_bytes(CONCURRENT_PLE_PTR_TABLE_BYTES)?,
            topk_readback: backend
                .alloc_pinned_host_bytes(CONCURRENT_TOPK_READBACK_BYTES)
                .context("alloc pinned concurrent top-k readback")?,
            step_ctrl_pinned: [
                backend
                    .alloc_pinned_host_bytes(ctrl_bytes)
                    .context("alloc pinned concurrent step ctrl 0")?,
                backend
                    .alloc_pinned_host_bytes(ctrl_bytes)
                    .context("alloc pinned concurrent step ctrl 1")?,
            ],
            step_ctrl_buf_idx: 0,
            dummy_ssm_layer: backend
                .alloc_device_bytes(CONCURRENT_SSM_LAYER_BYTES)
                .context("alloc dummy SSM scratch")?,
            dummy_conv_layer: backend
                .alloc_device_bytes(CONCURRENT_CONV_LAYER_BYTES)
                .context("alloc dummy conv scratch")?,
            dummy_ple_conv: backend
                .alloc_device_bytes(CONCURRENT_PLE_CONV_BYTES)
                .context("alloc dummy PLE conv scratch")?,
            dummy_kv_page_id,
            spec: None,
        })
    }

    pub(in crate::gpu_engine) fn ensure_slot_state_mapped(&mut self, max_slot_exclusive: usize) -> Result<()> {
        if max_slot_exclusive == 0 {
            return Ok(());
        }
        self.slot_state
            .ensure_mapped(max_slot_exclusive * CONCURRENT_SLOT_STATE_BYTES)?;
        if let Some(ref mut spec) = self.spec {
            spec.ensure_slots_mapped(max_slot_exclusive)?;
        }
        Ok(())
    }

    pub(in crate::gpu_engine) fn reclaim_idle_slot_states(&mut self) -> Result<usize> {
        let mut reclaimed = self.slot_state.reclaim_idle_above(0)?;
        if let Some(ref mut spec) = self.spec {
            reclaimed += spec.reclaim_idle_slots()?;
        }
        Ok(reclaimed)
    }

    pub(in crate::gpu_engine) fn ensure_kv_pages_mapped(&mut self, page_count: usize) -> Result<()> {
        if page_count == 0 {
            return Ok(());
        }
        let needed_bytes = page_count
            * qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS
            * qwen4_core::NUM_KV_HEADS
            * qwen4_core::FULL_HEAD_DIM;
        for layer in &mut self.kv_layers {
            layer.k_pages.ensure_mapped(needed_bytes)?;
            layer.v_pages.ensure_mapped(needed_bytes)?;
        }
        Ok(())
    }

    pub(in crate::gpu_engine) fn reclaim_idle_kv_pages(&mut self, active_page_count: usize) -> Result<usize> {
        let active_bytes = active_page_count
            * qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS
            * qwen4_core::NUM_KV_HEADS
            * qwen4_core::FULL_HEAD_DIM;
        let mut reclaimed = 0usize;
        for layer in &mut self.kv_layers {
            reclaimed += layer.k_pages.reclaim_idle_above(active_bytes)?;
            reclaimed += layer.v_pages.reclaim_idle_above(active_bytes)?;
        }
        Ok(reclaimed)
    }

    pub(in crate::gpu_engine) fn slot_base(&self, slot: usize) -> u64 {
        self.slot_state.device_ptr() + (slot * CONCURRENT_SLOT_STATE_BYTES) as u64
    }

    /// Bank 0 (`slot_state`) SSM state of GDN layer `lin`.
    pub(in crate::gpu_engine) fn slot_ssm_ptr(&self, slot: usize, lin: usize) -> u64 {
        self.slot_base(slot) + (lin * CONCURRENT_SSM_LAYER_BYTES) as u64
    }

    /// Live SSM bank of `slot` (`0` without a speculative pool or outside it).
    pub(in crate::gpu_engine) fn slot_ssm_bank(&self, slot: usize) -> u8 {
        self.spec
            .as_ref()
            .and_then(|sp| sp.ssm_bank.get(slot).copied())
            .unwrap_or(0)
    }

    /// `(live, alt)` SSM state of `slot`'s GDN layer `lin` (see [`spec_ssm_bank_ptrs`]);
    /// both are bank 0 for slots without an alternate bank.
    pub(in crate::gpu_engine) fn slot_ssm_bank_ptrs(&self, slot: usize, lin: usize) -> (u64, u64) {
        let bank0 = self.slot_ssm_ptr(slot, lin);
        match self.spec.as_ref().filter(|sp| slot < sp.spec_slots) {
            Some(sp) => spec_ssm_bank_ptrs(sp.ssm_bank[slot], bank0, sp.alt_ssm_ptr(slot, lin)),
            None => (bank0, bank0),
        }
    }

    pub(in crate::gpu_engine) fn slot_conv_ptr(&self, slot: usize, lin: usize) -> u64 {
        self.slot_base(slot)
            + (CONCURRENT_GDN_LAYERS * CONCURRENT_SSM_LAYER_BYTES
                + lin * CONCURRENT_CONV_LAYER_BYTES) as u64
    }

    pub(in crate::gpu_engine) fn slot_ple_ptr(&self, slot: usize) -> u64 {
        self.slot_base(slot)
            + (CONCURRENT_GDN_LAYERS
                * (CONCURRENT_SSM_LAYER_BYTES + CONCURRENT_CONV_LAYER_BYTES))
                as u64
    }

    pub(in crate::gpu_engine) fn gdn_layer(&self, lin: usize) -> MultiSlotLayer {
        let off = (lin * qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS * 8) as u64;
        MultiSlotLayer::Gdn {
            ssm_ptr_table: self.ssm_ptr_tables.device_ptr() + off,
            conv_ptr_table: self.conv_ptr_tables.device_ptr() + off,
            conv_tickets: self.conv_tickets.device_ptr(),
        }
    }

    pub(in crate::gpu_engine) fn attn_layer(&self, full_idx: usize) -> MultiSlotLayer {
        let kv = &self.kv_layers[full_idx];
        MultiSlotLayer::Attn {
            k_pages: kv.k_pages.device_ptr(),
            k_scales: kv.k_scales.device_ptr(),
            v_pages: kv.v_pages.device_ptr(),
            v_scales: kv.v_scales.device_ptr(),
            page_tables: self.page_tables.device_ptr(),
            seq_lens: self.seq_lens.device_ptr(),
            max_pages_per_seq: self.max_pages_per_seq as i32,
        }
    }

    /// `8:1` GQA-shared FP16 Tensor Core paged decode (`K = 1`) via the V25 verify attention
    /// kernels + optional split-KV partials borrowed from `self.spec`. Cuts long-context KV
    /// memory traffic by `8x` across both GB10 Spark and RTX 5090.
    pub(in crate::gpu_engine) fn attn_layer_v25_decode(&self, full_idx: usize, c: usize, splits: usize) -> MultiSlotLayer {
        let kv = &self.kv_layers[full_idx];
        let (partial_out, partial_m, partial_l) = if splits > 1 {
            self.spec.as_ref().map_or((0, 0, 0), |sp| {
                (
                    sp.dflash2_splitkv_out.device_ptr(),
                    sp.dflash2_splitkv_m.device_ptr(),
                    sp.dflash2_splitkv_l.device_ptr(),
                )
            })
        } else {
            (0, 0, 0)
        };
        MultiSlotLayer::AttnVerify(AttnVerifyLayer {
            k_pages: kv.k_pages.device_ptr(),
            k_scales: kv.k_scales.device_ptr(),
            v_pages: kv.v_pages.device_ptr(),
            v_scales: kv.v_scales.device_ptr(),
            page_tables: self.page_tables.device_ptr(),
            seq_lens: self.base_seq_lens.device_ptr(),
            max_pages_per_seq: self.max_pages_per_seq as i32,
            c: c as i32,
            k: 1,
            splits: splits as u32,
            partial_out,
            partial_m,
            partial_l,
        })
    }
}

impl LiveQwen4Engine {
    /// Loads all 40 layers, optional SSD Engram, optional shipped NVFP4 MTP, optional bundled
    /// ViT vision encoder, tool state bank, and Qwen4 tokenizer onto GPU 0.
    pub fn load(mut config: LiveEngineConfig) -> Result<Self> {
        let t_total = Instant::now();
        if let Ok(raw) = std::env::var("QWEN4_MTP_STEPS")
            && !raw.trim().is_empty()
        {
            let steps = parse_mtp_steps_env(Some(&raw));
            config.mtp_steps = steps;
            config.enable_mtp = steps > 0;
        }
        let max_prose_drafts =
            parse_max_prose_drafts_env(std::env::var("QWEN4_MAX_PROSE_DRAFTS").ok().as_deref());
        let prec = DensePrecision::parse(&config.precision)?;
        let load_mode = FlatLoadMode::parse_mode(&config.load_mode)
            .ok_or_else(|| anyhow!("invalid load_mode {:?}", config.load_mode))?;
        let backend = Arc::new(CudaBackend::new(0).context("init CudaBackend")?);
        let props = backend.device_properties();
        let hardware_profile = props.hardware_profile();
        let resolved = config.resolve_runtime_settings(&hardware_profile);
        let mem_ops = CudaMemOps::load()?;
        let spec_stage_events = TimedEvents::new(&mem_ops, 4)?;
        let spec_engram_overlap = match (backend.create_stream(), backend.create_event()) {
            (Ok(stream), Ok(event)) => Some((stream, event)),
            (stream, event) => {
                warn!(
                    stream = ?stream.err(),
                    event = ?event.err(),
                    "no Engram overlap stream; speculative Engram uploads stay on the main stream"
                );
                None
            }
        };
        let vision_dma = match (backend.create_stream(), backend.create_event()) {
            (Ok(stream), Ok(event)) => Some((stream, event)),
            _ => None,
        };
        let prefill_layer_prof =
            parse_default_off_env(std::env::var("QWEN4_PROFILE_PREFILL_LAYERS").ok().as_deref())
                .then(|| PrefillLayerProfiler::new(&mem_ops))
                .transpose()?;
        let verify_layer_prof_pending =
            VerifyProfileArm::parse(std::env::var("QWEN4_PROFILE_VERIFY_LAYERS").ok().as_deref())
                .map(|arm| VerifyLayerProfiler::new(&mem_ops).map(|prof| (prof, arm)))
                .transpose()?;
        // Total VRAM picks the context default before any KV cache is sized from it.
        let (_, total_vram_bytes) = mem_ops.mem_get_info()?;
        if config.max_seq_len_auto {
            config.max_seq_len = vram_capacity_defaults(total_vram_bytes).max_seq_len;
        }
        let sm_grid = SmGridConfig::for_sm_count(hardware_profile.sm_count);
        config.cubin_path = super::resolve_cubin_path_for_sm(
            &config.cubin_path,
            config.cubin_path_explicit,
            props.sm_major,
            props.sm_minor,
        );
        let kernels = Kernels::load(&backend, &config.cubin_path)?;
        super::validate_gb10_v33_cubin(
            hardware_profile.unified_memory,
            kernels.v33_loaded(),
            &config.cubin_path,
        )?;
        let kv_cache_dtype = if resolved.kv_cache_dtype == KvCacheDType::FP8E4M3
            && !kernels.supports_fp8_kv()
        {
            warn!(
                "FP8 KV cache requested/defaulted, but loaded cubin lacks FP8 KV kernels; falling back to BF16"
            );
            KvCacheDType::BF16
        } else {
            resolved.kv_cache_dtype
        };
        if let Some(msg) = super::bf16_kv_degradation_warning(kv_cache_dtype, &hardware_profile)
        {
            warn!("{msg}");
        }
        let max_prefill_chunk =
            resolve_prefill_chunk(config.max_prefill_chunk, &hardware_profile, total_vram_bytes);
        let use_sm120 = resolve_use_sm120(
            hardware_profile.unified_memory,
            hardware_profile.sm_count,
            parse_default_off_env(std::env::var("QWEN4_FORCE_SM120").ok().as_deref()),
        );
        let use_pdl = should_enable_pdl(&hardware_profile);

        // Pillar 3 V9: Pre-read tiny `.q4bin` header (a few KB) so `CublasTensorCore::new` &
        // `CublasLtNvfp4::new`, tokenizer + 24K L2-pinned shortlist, SSD Engram mmap open, and
        // `.q4state` `ToolStateBank::preload_all` ALL overlap behind `.q4bin` DMA streaming!
        let checkpoint_dir = config.checkpoint_dir.clone();
        let enable_ssd_engram = config.enable_ssd_engram;
        let engram_policy = resolved.engram_cache_policy;
        let state_dir_opt = config.state_dir.clone();
        let verify_state_checksum = !config.skip_checksum;
        let pre_header: Option<FlatImageHeader> = if let Some(ref cache_path) =
            config.cache_image
            && cache_path.exists()
        {
            Some(
                read_flat_image_header(cache_path)
                    .with_context(|| format!("read .q4bin header {}", cache_path.display()))?,
            )
        } else {
            None
        };
        let want_cublaslt_eager = config.swizzle_nvfp4_scales
            || pre_header
                .as_ref()
                .is_some_and(|h| should_auto_enable_cublaslt_nvfp4(false, h));

        let v15_kernels_loaded = kernels.v15_loaded();
        let v16_kernels_loaded = kernels.v16_loaded();
        let wave6b = Wave6bKnobs::from_lookup(|name| std::env::var(name).ok());
        let wave9b = Wave9bKnobs::from_lookup(|name| std::env::var(name).ok());
        let dflash2_disabled = parse_default_off_env(
            std::env::var("QWEN4_DFLASH2_DISABLE").ok().as_deref(),
        );
        let dflash2_fp8_cache = parse_default_on_env(
            std::env::var("QWEN4_DFLASH2_FP8_CACHE").ok().as_deref(),
        );
        let dflash2_want_fp8 = wave6b.dflash2_fp8 && v16_kernels_loaded.dflash2_fp8_gemv;
        let dflash2_want_nvfp4 = should_use_v19_dflash2_nvfp4(
            wave9b.dflash2_nvfp4,
            kernels.dflash2_gemv_nvfp4_tc_b8_v19_sm120.is_some(),
            kernels.dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_sm120.is_some(),
        );
        let dflash2_pre_dir: Option<std::path::PathBuf> = if !dflash2_disabled
            && v15_kernels_loaded.dflash2_suite
            && use_sm120
            && kernels.f32_to_fp16_vec.is_some()
            && kernels.gemv_nvfp4_lmhead_topk_batched_sm120.is_some()
            && kernels.gpu_topk_softmax_filter_reduce.is_some()
        {
            config.dflash2_dir.clone()
        } else {
            None
        };

        let (
            (tokenizer, shortlist_ids_host, tokenizer_ms),
            (ssd_engram, engram_open_ms),
            (tool_state_bank, state_bank_preload_ms),
            (cublas, cublaslt_pre, cublas_init_ms),
            dflash2_host_pre,
            (
                flat_img,
                bundled_pos_embed_u16,
                q4bin_load_ms,
                q4bin_gb_s,
                o_direct,
                sequential_read,
                load_mode_resolved,
            ),
        ) = std::thread::scope(|scope| -> Result<_> {
            let dflash2_handle =
                scope.spawn(move || -> Result<Option<Dflash2HostPayload>> {
                    let Some(dir) = dflash2_pre_dir else {
                        return Ok(None);
                    };
                    let payload = Dflash2HostPayload::prepare(
                        &dir,
                        (dflash2_want_fp8, dflash2_want_nvfp4),
                        dflash2_fp8_cache,
                    )
                    .with_context(|| format!("prepare DFlash2 drafter from {}", dir.display()))?;
                    Ok(Some(payload))
                });
            let tok_dir = checkpoint_dir.clone();
            let shortlist_cap = super::resolve_shortlist_max_tokens(
                hardware_profile.unified_memory,
                hardware_profile.l2_cache_bytes,
            );
            let tok_handle =
                scope.spawn(move || -> Result<(Arc<Qwen4Tokenizer>, Vec<i32>, f64)> {
                    let t_tok = Instant::now();
                    let tok = Arc::new(
                        Qwen4Tokenizer::from_dir(&tok_dir)
                            .context("load Qwen4Tokenizer from checkpoint_dir")?,
                    );
                    let shortlist = tok.build_english_json_shortlist(shortlist_cap);
                    let ms = t_tok.elapsed().as_secs_f64() * 1000.0;
                    info!(
                        shortlist_len = shortlist.len(),
                        ms = format_args!("{ms:.1}"),
                        "loaded Qwen4Tokenizer and built L2 draft shortlist"
                    );
                    Ok((tok, shortlist, ms))
                });

            let eng_dir = checkpoint_dir.clone();
            let eng_handle =
                scope.spawn(move || -> Result<(Option<Arc<SsdEngramRuntime>>, f64)> {
                    if !enable_ssd_engram {
                        return Ok((None, 0.0));
                    }
                    let t_eng = Instant::now();
                    let rt = SsdEngramRuntime::open_from_safetensors_dir_deferred(
                        &eng_dir,
                        engram_policy,
                    )
                    .context("open SSD Engram runtime (deferred)")?;
                    let ms = t_eng.elapsed().as_secs_f64() * 1000.0;
                    info!(
                        gb = format_args!("{:.2}", rt.total_table_bytes() as f64 / 1e9),
                        shards = rt.shards().len(),
                        policy = ?engram_policy,
                        ms = format_args!("{ms:.1}"),
                        "opened SSD Engram runtime"
                    );
                    Ok((Some(Arc::new(rt)), ms))
                });

            let bank_handle = scope.spawn(move || -> Result<(Option<ToolStateBank>, f64)> {
                let Some(dir) = state_dir_opt else {
                    return Ok((None, 0.0));
                };
                let t_bank = Instant::now();
                let mut bank = ToolStateBank::open(&dir, DEFAULT_MAX_HOST_BYTES)
                    .with_context(|| format!("open ToolStateBank at {}", dir.display()))?
                    .with_verify_checksum(verify_state_checksum)
                    .with_vram_budget_bytes(DEFAULT_VRAM_TOOL_BANK_BYTES);
                let preloaded = bank
                    .preload_all(verify_state_checksum)
                    .with_context(|| format!("preload ToolStateBank at {}", dir.display()))?;
                let ms = t_bank.elapsed().as_secs_f64() * 1000.0;
                info!(
                    state_dir = %dir.display(),
                    discovered = bank.discovered_count(),
                    preloaded,
                    ms = format_args!("{ms:.1}"),
                    "opened and preloaded ToolStateBank"
                );
                Ok((Some(bank), ms))
            });

            let cublas_backend = Arc::clone(&backend);
            let cublas_handle = scope.spawn(
                move || -> (Option<CublasTensorCore>, Option<CublasLtNvfp4>, f64) {
                    let t_cb = Instant::now();
                    if cublas_backend.make_current().is_err() {
                        return (None, None, t_cb.elapsed().as_secs_f64() * 1000.0);
                    }
                    let cb = CublasTensorCore::new(cublas_backend.raw_stream());
                    let lt = if want_cublaslt_eager {
                        CublasLtNvfp4::new(&cublas_backend)
                    } else {
                        None
                    };
                    (cb, lt, t_cb.elapsed().as_secs_f64() * 1000.0)
                },
            );

            let t_load = Instant::now();
            let flat_tuple: (
                DeviceFlatWeights,
                Option<Vec<u16>>,
                f64,
                f64,
                bool,
                bool,
                String,
            ) = if let (Some(cache_path), Some(header)) =
                (config.cache_image.as_ref(), pre_header)
            {
                // Architecture F: attempt <1 ms POSIX FD import from `qwen4_weight_keeper`
                // daemon before reading 22 GB from NVMe.
                let imported_vmm = crate::weight_keeper::weight_keeper_sock_from_env()
                    .and_then(|sock| {
                        match crate::weight_keeper::cuda_keeper::try_import_from_weight_keeper(
                            &backend, &sock, &header,
                        ) {
                            Ok(vmm) => vmm,
                            Err(err) => {
                                warn!(
                                    socket = %sock.display(),
                                    error = %err,
                                    "weight keeper import failed; falling back to disk load"
                                );
                                None
                            }
                        }
                    });
                if let Some(vmm_buf) = imported_vmm {
                    let pos_u16 = if config.enable_vision && flat_header_has_vision(&header) {
                        header
                            .tensors
                            .iter()
                            .find(|t| t.name == "model.visual.pos_embed.weight")
                            .and_then(|t| {
                                let mut raw = vec![0u8; t.len as usize];
                                mem_ops
                                    .memcpy_dtoh_async(
                                        &mut raw,
                                        vmm_buf.device_ptr() + t.offset,
                                        backend.raw_stream(),
                                    )
                                    .ok()?;
                                backend.synchronize().ok()?;
                                Some(extract_pos_embed_u16(&raw))
                            })
                    } else {
                        None
                    };
                    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                    let gb_s = (header.data_len as f64 / 1e9) / (load_ms / 1000.0).max(1e-6);
                    info!(
                        cache = %cache_path.display(),
                        gb = format_args!("{:.2}", header.data_len as f64 / 1e9),
                        ms = format_args!("{load_ms:.2}"),
                        "Architecture F: imported 2 MiB VMM weight image via POSIX FD (zero NVMe read)"
                    );
                    (
                        DeviceFlatWeights::from_vmm(header, vmm_buf),
                        pos_u16,
                        load_ms,
                        gb_s,
                        false,
                        false,
                        "vmm-posix-fd".to_string(),
                    )
                } else {
                let dev_buf = backend
                    .alloc_device_bytes_vmm_or_raw(header.data_len as usize)
                    .context("alloc GPU-native DeviceBuffer for .q4bin")?;
                let dev_ptr = dev_buf.device_ptr();

                // If `model.visual.pos_embed.weight` is bundled in `.q4bin`, capture its
                // 5.3 MiB host bytes during streaming so ViT init needs ZERO extra disk reads!
                let pos_span: Option<(usize, usize)> =
                    if config.enable_vision && flat_header_has_vision(&header) {
                        header
                            .tensors
                            .iter()
                            .find(|t| t.name == "model.visual.pos_embed.weight")
                            .map(|t| (t.offset as usize, t.len as usize))
                    } else {
                        None
                    };
                let pos_capture = pos_span.map(|(_, len)| Mutex::new(vec![0u8; len]));

                let copy_pos_overlap = |chunk_off: usize, slice: &[u8]| {
                    if let (Some((p_start, p_len)), Some(buf_mtx)) =
                        (pos_span, pos_capture.as_ref())
                    {
                        let p_end = p_start + p_len;
                        let c_end = chunk_off + slice.len();
                        let lo = chunk_off.max(p_start);
                        let hi = c_end.min(p_end);
                        if lo < hi {
                            let mut guard = buf_mtx.lock().expect("lock pos_embed capture");
                            guard[lo - p_start..hi - p_start]
                                .copy_from_slice(&slice[lo - chunk_off..hi - chunk_off]);
                        }
                    }
                };

                let mut stream_opts = resolved
                    .flat_stream_options
                    .with_unified_memory(hardware_profile.unified_memory)
                    .resolve_for_path(cache_path);
                stream_opts.threads = stream_opts.threads.min(V9_DMA_RING_SLOTS);
                // Always route `.q4bin` through the checksum-verifying pipelined V9 DMA ring
                // (including GB10 UMA, eliminating the unverified 16-thread parallel bypass).
                let dma_streams = [
                    backend
                        .create_nonblocking_stream()
                        .context("create DMA non-blocking stream 0")?,
                    backend
                        .create_nonblocking_stream()
                        .context("create DMA non-blocking stream 1")?,
                ];
                let data_len = header.data_len as usize;
                let (slot_stride, ring_slots) =
                    super::v9_pinned_dma_ring_plan(data_len, &stream_opts);
                let ring_buf = Arc::new(
                    backend
                        .alloc_pinned_host_bytes(slot_stride * ring_slots)
                        .with_context(|| {
                            format!(
                                "alloc {}B single pinned DMA ring ({ring_slots}x{}B)",
                                slot_stride * ring_slots,
                                slot_stride
                            )
                        })?,
                );
                let ring_base = ring_buf.as_ptr() as usize;
                let mut slot_events: Vec<Arc<CudaEvent>> = Vec::with_capacity(ring_slots);
                let mut slot_in_flight: Vec<Arc<AtomicBool>> = Vec::with_capacity(ring_slots);
                for _ in 0..ring_slots {
                    slot_events.push(Arc::new(
                        backend
                            .create_event()
                            .context("create DMA ring CudaEvent")?,
                    ));
                    slot_in_flight.push(Arc::new(AtomicBool::new(false)));
                }
                let mut next_slot = 0usize;

                let stats = stream_flat_payload_pipelined(
                    cache_path,
                    &header,
                    stream_opts,
                    |chunk_bytes| {
                        let slot_idx = next_slot;
                        if slot_idx >= ring_slots || chunk_bytes > slot_stride {
                            return Err(WeightsError::InvalidFlatImage(format!(
                                "pinned DMA ring overflow (slot {slot_idx}/{ring_slots}, chunk {chunk_bytes} > {slot_stride})"
                            )));
                        }
                        next_slot += 1;
                        Ok(SyncedPinnedSlice {
                            ring: Arc::clone(&ring_buf),
                            offset: slot_idx * slot_stride,
                            len: chunk_bytes,
                            done_event: Arc::clone(&slot_events[slot_idx]),
                            in_flight: Arc::clone(&slot_in_flight[slot_idx]),
                        })
                    },
                    |off, slice| {
                        copy_pos_overlap(off, slice);
                        let ptr_addr = slice.as_ptr() as usize;
                        let slot_idx = (ptr_addr.saturating_sub(ring_base)) / slot_stride;
                        if slot_idx >= slot_events.len() {
                            return Err(WeightsError::InvalidFlatImage(format!(
                                "out-of-range pinned DMA ring slot {slot_idx}"
                            )));
                        }
                        let dma_stream = &dma_streams[slot_idx & 1];
                        // SAFETY: `dev_ptr + off` is within `dev_buf`, `slice` is pinned
                        // host memory inside `ring_buf`, and `SyncedPinnedSlice::as_mut`
                        // waits on `slot_events[slot_idx]` before any reuse.
                        unsafe {
                            backend.copy_htod_async_on_stream(
                                dev_ptr + off as u64,
                                slice,
                                dma_stream.raw(),
                            )
                        }
                        .map_err(|e| {
                            WeightsError::InvalidFlatImage(format!(
                                "async pinned HtoD failed: {e}"
                            ))
                        })?;
                        slot_events[slot_idx].record_on(dma_stream).map_err(|e| {
                            WeightsError::InvalidFlatImage(format!(
                                "record DMA CudaEvent failed: {e}"
                            ))
                        })?;
                        slot_in_flight[slot_idx].store(true, Ordering::Release);
                        Ok(())
                    },
                )
                .with_context(|| {
                    format!(
                        "stream .q4bin payload (V9 pinned ring) {}",
                        cache_path.display()
                    )
                })?;
                for dma_stream in &dma_streams {
                    dma_stream
                        .synchronize()
                        .context("synchronize .q4bin dual copy-engine DMA stream")?;
                }
                if hardware_profile.unified_memory {
                    let _ = drop_file_page_cache(cache_path);
                }

                let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                info!(
                    cache = %cache_path.display(),
                    load_mode = ?load_mode,
                    mode = stats.mode,
                    sequential = stream_opts.sequential_read,
                    gb = format_args!("{:.2}", stats.bytes_loaded as f64 / 1e9),
                    gb_s = format_args!("{:.2}", stats.gb_per_sec),
                    o_direct = stats.used_o_direct,
                    vmm_2mib = dev_buf.is_vmm_2mib(),
                    verify_checksum = stream_opts.verify_checksum,
                    secs = format_args!("{:.2}", load_ms / 1000.0),
                    "loaded GPU weight image from .q4bin"
                );
                let pos_u16 = pos_capture.map(|m| {
                    let bytes = m.into_inner().expect("unwrap pos_embed bytes");
                    extract_pos_embed_u16(&bytes)
                });
                (
                    DeviceFlatWeights::new(header, dev_buf),
                    pos_u16,
                    load_ms,
                    stats.gb_per_sec,
                    stats.used_o_direct,
                    stream_opts.sequential_read,
                    stats.mode.to_string(),
                )
                }
            } else {
                let filter = LoadFilter {
                    skip_visual: !config.enable_vision,
                    skip_mtp: !config.enable_mtp,
                    skip_ple_table: !config.enable_ssd_engram,
                };
                let idx = SafetensorsIndex::open_dir(&config.checkpoint_dir, filter)
                    .context("open safetensors checkpoint directory")?;
                let (img, pos_u16) = build_device_weights_parallel(
                    &backend,
                    &idx,
                    BuildWeightsOptions {
                        prec,
                        include_vision: config.enable_vision,
                        include_ple: config.enable_ssd_engram,
                        include_mtp: config.enable_mtp,
                        nvfp4_lm_head: config.nvfp4_lm_head,
                        swizzle_nvfp4_scales: config.swizzle_nvfp4_scales,
                        save_cache: config.cache_image.as_deref(),
                    },
                )?;
                if hardware_profile.unified_memory
                    && let Some(cache_path) = config.cache_image.as_deref()
                {
                    let _ = drop_file_page_cache(cache_path);
                }
                let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                let gb_s = if load_ms > 0.0 {
                    (img.data_len() as f64 / 1e9) / (load_ms / 1000.0)
                } else {
                    0.0
                };
                info!(
                    gb = format_args!("{:.2}", img.data_len() as f64 / 1e9),
                    secs = format_args!("{:.2}", load_ms / 1000.0),
                    "packed GPU weight image from safetensors"
                );
                (
                    img,
                    pos_u16,
                    load_ms,
                    gb_s,
                    false,
                    false,
                    "safetensors".to_string(),
                )
            };

            let tok_res = tok_handle
                .join()
                .map_err(|_| anyhow!("tokenizer loader thread panicked"))??;
            let eng_res = eng_handle
                .join()
                .map_err(|_| anyhow!("SSD Engram loader thread panicked"))??;
            let bank_res = bank_handle
                .join()
                .map_err(|_| anyhow!("ToolStateBank preload thread panicked"))??;
            let cublas_res = cublas_handle
                .join()
                .map_err(|_| anyhow!("cuBLAS initializer thread panicked"))?;
            let dflash2_res = dflash2_handle
                .join()
                .map_err(|_| anyhow!("DFlash2 host loader thread panicked"))??;
            Ok((tok_res, eng_res, bank_res, cublas_res, dflash2_res, flat_tuple))
        })?;

        // Bind VisionEncoderGpu zero-copy from the already-loaded flat VRAM image when bundled;
        // fall back cleanly to `VisionEncoderGpu::load(...)` for legacy `.q4bin` images.
        let (vision, vision_bind_ms) = if config.enable_vision {
            let t_vis = Instant::now();
            let vit = if let Some(pos_u16) = bundled_pos_embed_u16
                && pos_u16.len() == VIT_NUM_POS_EMBED * VIT_HIDDEN_SIZE
                && flat_header_has_vision(&flat_img.header)
            {
                let v = VisionEncoderGpu::from_flat_weights_with_shared(
                    &backend,
                    flat_img.buf.device_ptr(),
                    &flat_img.header,
                    pos_u16,
                    Some(Arc::clone(&kernels.module)),
                    Some(&config.cubin_path),
                    cublas.as_ref().map(CublasTensorCore::raw_handle),
                )
                .context("bind zero-copy VisionEncoderGpu from bundled .q4bin")?;
                info!(
                    ms = format_args!("{:.1}", t_vis.elapsed().as_secs_f64() * 1000.0),
                    bf16_sm120_attn = v.using_bf16_sm120_attn(),
                    shared_cublas = cublas.is_some(),
                    "bound zero-copy Qwen3-VL VisionEncoderGpu from .q4bin (shared PtxModule+cuBLAS)"
                );
                v
            } else {
                let v = VisionEncoderGpu::load(
                    &backend,
                    &config.checkpoint_dir,
                    &config.cubin_path,
                )
                .context("load Qwen3-VL VisionEncoderGpu (checkpoint fallback)")?;
                info!(
                    ms = format_args!("{:.1}", t_vis.elapsed().as_secs_f64() * 1000.0),
                    bf16_sm120_attn = v.using_bf16_sm120_attn(),
                    "loaded Qwen3-VL VisionEncoderGpu from checkpoint safetensors"
                );
                v
            };
            if let Err(err) = vit.prewarm_scratch_arena(&backend, 16_384) {
                warn!(error = %err, "ViT persistent scratch arena prewarm skipped");
            }
            (Some(vit), t_vis.elapsed().as_secs_f64() * 1000.0)
        } else {
            (None, 0.0)
        };

        // Upload 49K English/JSON draft shortlist IDs (~196 KiB) to persistent GPU memory for
        // V7-P3 L2-resident draft-only MTP `lm_head`.
        let lm_head_shortlist_ids = if !shortlist_ids_host.is_empty() {
            let mut dev = backend
                .alloc_device_bytes_raw(shortlist_ids_host.len() * 4)
                .context("alloc lm_head_shortlist_ids")?;
            dev.copy_from_host(i32_slice_as_bytes(&shortlist_ids_host))
                .context("upload lm_head_shortlist_ids")?;
            Some(dev)
        } else {
            None
        };

        let mut shortlist_ids_bitset = vec![0u32; VOCAB_SIZE.div_ceil(32)];
        for &id in &shortlist_ids_host {
            if let Ok(idx) = usize::try_from(id)
                && idx < VOCAB_SIZE
            {
                shortlist_ids_bitset[idx >> 5] |= 1u32 << (idx & 31);
            }
        }
        // Load 30 GDN `linear_attn.conv1d.weight` tensors from `.q4bin` if present, or fall back
        // to reading those 30 tiny tensors (1.97 MB total, ~5 ms) from `checkpoint_dir`.
        let (conv1d_fallback_buf, conv1d_fallback_views) = if flat_img
            .contains("model.language_model.layers.0.linear_attn.conv1d.weight")
        {
            (None, HashMap::new())
        } else {
            let t_c = Instant::now();
            let (buf, views) = load_conv1d_weights_fallback(&config.checkpoint_dir, &backend)?;
            info!(
                ms = format_args!("{:.1}", t_c.elapsed().as_secs_f64() * 1000.0),
                "loaded 30 GDN conv1d.weight tensors from checkpoint safetensors fallback"
            );
            (Some(buf), views)
        };

        let embed_tokens = view_raw(&flat_img, "model.language_model.embed_tokens.weight")?;
        let lm_head = view_dense(&flat_img, "lm_head.weight")?;
        let final_hc = view_hc(
            &flat_img,
            "model.language_model.hyper_connection_mixer",
            false,
        )?;

        let max_seq_len = config.max_seq_len.max(64);
        let num_linear_layers = (0..NUM_LAYERS)
            .filter(|&l| !(l + 1).is_multiple_of(FULL_ATTENTION_INTERVAL))
            .count();

        // Contiguous persisting L2 residency arena (`[Bank 0 SSM | optional L2 Payload | Bank 1 SSM]`):
        // in `SsmOnly` this is the classic 60 MiB dual-bank SSM pool; in `SsmPlusSharedExpert` or
        // `SsmPlusHotRouted` on 128 MiB L2 GPUs (RTX PRO 6000), up to 66 MiB of hot weights sit
        // physically adjacent to Bank 0 inside the single persisting L2 window.
        let (_, ssm_bank_bytes) =
            v10_ssm_dual_bank_span(0, num_linear_layers, GDN_SSM_STATE_BYTES);
        let l2_arena_mode = L2ArenaPackMode::from_env();
        // Estimated 40-layer NVFP4 shared expert footprint (~67.5 MiB); exact slices packed below.
        let est_shared_40l_bytes = NUM_LAYERS * 1_728 * 1024;
        let l2_arena_layout = plan_contiguous_l2_arena_layout(
            l2_arena_mode,
            ssm_bank_bytes,
            est_shared_40l_bytes,
            hardware_profile.max_persisting_l2_bytes,
            hardware_profile.l2_cache_bytes,
        );
        let ssm_pool_dual = backend
            .alloc_device_bytes_raw(l2_arena_layout.total_arena_bytes)
            .context("alloc contiguous L2 residency arena / dual-bank GDN ssm_pool_dual")?;
        let conv_state_pool = backend
            .alloc_device_bytes_raw(num_linear_layers * GDN_CONV_STATE_BYTES)
            .context("alloc contiguous GDN conv_state_pool")?;
        backend.memset_zero_async(&ssm_pool_dual)?;
        backend.memset_zero_async(&conv_state_pool)?;
        let ssm_bank0_off = l2_arena_layout.bank0_offset;
        let ssm_bank1_off = l2_arena_layout.bank1_offset;

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        let mut linear_layer_indices = Vec::with_capacity(NUM_LAYERS);
        let mut lin_idx = 0usize;

        for l in 0..NUM_LAYERS {
            let pfx = format!("model.language_model.layers.{l}");
            let attn_hc = view_hc(&flat_img, &format!("{pfx}.attn_hyper_connection"), true)?;
            let mlp_hc = view_hc(&flat_img, &format!("{pfx}.mlp_hyper_connection"), true)?;

            let attn = if (l + 1).is_multiple_of(FULL_ATTENTION_INTERVAL) {
                linear_layer_indices.push(None);
                let (k_cache, v_cache, k_scales, v_scales) = alloc_full_attn_kv(
                    &backend,
                    max_seq_len,
                    kv_cache_dtype,
                    &format!("layer {l}"),
                )?;
                AttnGpu::Full(FullAttnGpu {
                    q_proj: view_dense(&flat_img, &format!("{pfx}.self_attn.q_proj.weight"))?,
                    k_proj: view_dense(&flat_img, &format!("{pfx}.self_attn.k_proj.weight"))?,
                    v_proj: view_dense(&flat_img, &format!("{pfx}.self_attn.v_proj.weight"))?,
                    o_proj: view_dense(&flat_img, &format!("{pfx}.self_attn.o_proj.weight"))?,
                    q_norm: view_raw(&flat_img, &format!("{pfx}.self_attn.q_norm.weight"))?,
                    k_norm: view_raw(&flat_img, &format!("{pfx}.self_attn.k_norm.weight"))?,
                    kv_dtype: kv_cache_dtype,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                })
            } else {
                linear_layer_indices.push(Some(lin_idx));
                let conv1d_w = if let Some(&v) = conv1d_fallback_views.get(&l) {
                    v
                } else {
                    view_raw(&flat_img, &format!("{pfx}.linear_attn.conv1d.weight"))?
                };
                let conv_state = GpuView {
                    ptr: conv_state_pool.device_ptr() + (lin_idx * GDN_CONV_STATE_BYTES) as u64,
                };
                let ssm_state_a = GpuView {
                    ptr: ssm_pool_dual.device_ptr()
                        + (ssm_bank0_off + lin_idx * GDN_SSM_STATE_BYTES) as u64,
                };
                let ssm_state_b = GpuView {
                    ptr: ssm_pool_dual.device_ptr()
                        + (ssm_bank1_off + lin_idx * GDN_SSM_STATE_BYTES) as u64,
                };
                lin_idx += 1;
                AttnGpu::Linear(LinearAttnGpu {
                    in_proj_qkv: view_dense(
                        &flat_img,
                        &format!("{pfx}.linear_attn.in_proj_qkv.weight"),
                    )?,
                    in_proj_z: view_dense(
                        &flat_img,
                        &format!("{pfx}.linear_attn.in_proj_z.weight"),
                    )?,
                    in_proj_a: view_dense(
                        &flat_img,
                        &format!("{pfx}.linear_attn.in_proj_a.weight"),
                    )?,
                    in_proj_b: view_dense(
                        &flat_img,
                        &format!("{pfx}.linear_attn.in_proj_b.weight"),
                    )?,
                    conv1d_w,
                    a_log: view_raw(&flat_img, &format!("{pfx}.linear_attn.A_log"))?,
                    dt_bias: view_raw(&flat_img, &format!("{pfx}.linear_attn.dt_bias"))?,
                    norm: view_raw(&flat_img, &format!("{pfx}.linear_attn.norm.weight"))?,
                    out_proj: view_dense(
                        &flat_img,
                        &format!("{pfx}.linear_attn.out_proj.weight"),
                    )?,
                    conv_state,
                    ssm_state_a,
                    ssm_state_b,
                })
            };

            let moe = MoeGpu {
                router_gate: view_dense(&flat_img, &format!("{pfx}.mlp.gate.weight"))?,
                gate_u8: view_raw(&flat_img, &format!("{pfx}.mlp.packed.gate_proj.u8"))?,
                gate_sc: view_raw(&flat_img, &format!("{pfx}.mlp.packed.gate_proj.sc"))?,
                gate_ts: view_raw(&flat_img, &format!("{pfx}.mlp.packed.gate_proj.ts"))?,
                up_u8: view_raw(&flat_img, &format!("{pfx}.mlp.packed.up_proj.u8"))?,
                up_sc: view_raw(&flat_img, &format!("{pfx}.mlp.packed.up_proj.sc"))?,
                up_ts: view_raw(&flat_img, &format!("{pfx}.mlp.packed.up_proj.ts"))?,
                down_u8: view_raw(&flat_img, &format!("{pfx}.mlp.packed.down_proj.u8"))?,
                down_sc: view_raw(&flat_img, &format!("{pfx}.mlp.packed.down_proj.sc"))?,
                down_ts: view_raw(&flat_img, &format!("{pfx}.mlp.packed.down_proj.ts"))?,
                shared_gate_proj: view_dense(
                    &flat_img,
                    &format!("{pfx}.mlp.shared_expert.gate_proj.weight"),
                )?,
                shared_up_proj: view_dense(
                    &flat_img,
                    &format!("{pfx}.mlp.shared_expert.up_proj.weight"),
                )?,
                shared_down_proj: view_dense(
                    &flat_img,
                    &format!("{pfx}.mlp.shared_expert.down_proj.weight"),
                )?,
                shared_gate_w: view_dense(
                    &flat_img,
                    &format!("{pfx}.mlp.shared_expert_gate.weight"),
                )?,
            };

            layers.push(LayerGpu {
                attn_hc,
                attn,
                mlp_hc,
                moe,
                moe_hist_row: Some(l),
                dflash2_tap: dflash2_tap_index_for_layer(l),
            });
        }

        // Lever 3: Physical contiguous 128 MiB L2 arena packing.
        let mut hot_routed_arena: Option<HotRoutedArenaRuntime> = None;
        if l2_arena_layout.mode == L2ArenaPackMode::SsmPlusSharedExpert
            && l2_arena_layout.payload_bytes > 0
        {
            let mut slices: Vec<(u64, usize)> = Vec::with_capacity(NUM_LAYERS * 9);
            let mut refs: Vec<(usize, u8, u8)> = Vec::with_capacity(NUM_LAYERS * 9);
            let push_nvfp4 = |slices: &mut Vec<(u64, usize)>,
                              refs: &mut Vec<(usize, u8, u8)>,
                              layer_idx: usize,
                              proj_id: u8,
                              w: &DenseWeight| {
                if let DenseWeight::Nvfp4 { w, scales, scales_128x4, n, k, .. } = w {
                    let n_u = (*n).max(0) as usize;
                    let k_u = (*k).max(0) as usize;
                    let w_bytes = (n_u * k_u) / 2;
                    let sc_bytes = (n_u * k_u) / 16;
                    if w_bytes > 0 {
                        slices.push((w.ptr, w_bytes));
                        refs.push((layer_idx, proj_id, 0));
                    }
                    if sc_bytes > 0 {
                        slices.push((scales.ptr, sc_bytes));
                        refs.push((layer_idx, proj_id, 1));
                    }
                    if let Some(sc128) = scales_128x4 {
                        let sc128_bytes =
                            n_u.div_ceil(128) * 128 * (k_u / 16).div_ceil(4) * 4;
                        if sc128_bytes > 0 {
                            slices.push((sc128.ptr, sc128_bytes));
                            refs.push((layer_idx, proj_id, 2));
                        }
                    }
                }
            };
            for (l_idx, layer) in layers.iter().enumerate() {
                push_nvfp4(&mut slices, &mut refs, l_idx, 0, &layer.moe.shared_gate_proj);
                push_nvfp4(&mut slices, &mut refs, l_idx, 1, &layer.moe.shared_up_proj);
                push_nvfp4(&mut slices, &mut refs, l_idx, 2, &layer.moe.shared_down_proj);
            }
            let plan = plan_shared_expert_pack(
                ssm_pool_dual.device_ptr(),
                l2_arena_layout.payload_offset,
                l2_arena_layout.payload_bytes,
                &slices,
            );
            let stream = backend.raw_stream();
            for entry in &plan.entries {
                mem_ops.memcpy_dtod_async(entry.dst_ptr, entry.src_ptr, entry.bytes, stream)?;
                let (l_idx, proj_id, field_id) = refs[entry.slice_idx];
                let proj = match proj_id {
                    0 => &mut layers[l_idx].moe.shared_gate_proj,
                    1 => &mut layers[l_idx].moe.shared_up_proj,
                    _ => &mut layers[l_idx].moe.shared_down_proj,
                };
                if let DenseWeight::Nvfp4 { w, scales, scales_128x4, .. } = proj {
                    match field_id {
                        0 => w.ptr = entry.dst_ptr,
                        1 => scales.ptr = entry.dst_ptr,
                        _ => {
                            if let Some(sc) = scales_128x4.as_mut() {
                                sc.ptr = entry.dst_ptr;
                            }
                        }
                    }
                }
            }
            info!(
                packed_slices = plan.packed_count,
                total_slices = slices.len(),
                used_mib = format_args!("{:.2}", plan.used_bytes as f64 / (1024.0 * 1024.0)),
                pinned_mib = format_args!(
                    "{:.2}",
                    l2_arena_layout.total_pinned_bytes as f64 / (1024.0 * 1024.0)
                ),
                "packed contiguous Shared Expert weights into persisting L2 arena"
            );
        } else if l2_arena_layout.mode == L2ArenaPackMode::SsmPlusHotRouted
            && l2_arena_layout.payload_bytes > 0
        {
            let expert_stride_bytes = 512 * HIDDEN_SIZE / 2;
            let slots_total = l2_arena_layout.payload_bytes / expert_stride_bytes.max(256);
            let top_k_per_layer = (slots_total / NUM_LAYERS).clamp(1, 8);
            let mut layer_ptr_tables = Vec::with_capacity(NUM_LAYERS);
            for layer in &layers {
                let host_ptrs: Vec<u64> = (0..NUM_EXPERTS)
                    .map(|e| layer.moe.gate_u8.ptr + (e * expert_stride_bytes) as u64)
                    .collect();
                let mut dev_tbl = backend.alloc_device_bytes_raw(NUM_EXPERTS * 8)?;
                dev_tbl.copy_from_host(bytemuck::cast_slice(&host_ptrs))?;
                layer_ptr_tables.push(dev_tbl);
            }
            let manager = HotRoutedArenaManager::new(HotRoutedArenaConfig {
                num_layers: NUM_LAYERS,
                num_experts: NUM_EXPERTS,
                top_k_per_layer,
                window_steps: 64,
                repack_shift_threshold: 0.35,
                min_steps_between_repacks: 32,
                staging_base_ptr: ssm_pool_dual.device_ptr()
                    + l2_arena_layout.payload_offset as u64,
                expert_slot_bytes: expert_stride_bytes,
            });
            info!(
                top_k_per_layer,
                payload_mib = format_args!(
                    "{:.2}",
                    l2_arena_layout.payload_bytes as f64 / (1024.0 * 1024.0)
                ),
                "initialized contiguous Hot Routed Expert L2 staging arena with rolling hit tracker"
            );
            hot_routed_arena = Some(HotRoutedArenaRuntime {
                manager,
                layer_ptr_tables,
                expert_stride_bytes,
            });
        }

        let ple_layer1 = if config.enable_ssd_engram {
            let pfx = "model.language_model.layers.1.ple";
            if !flat_img.contains(&format!("{pfx}.key_proj.weight")) {
                bail!(
                    ".q4bin cache does not contain Layer-1 PLE weights; rebuild cache or pass --no-ssd-engram"
                );
            }
            let ple_conv_state = backend
                .alloc_device_bytes_raw(PLE_CONV_STATE_BYTES)
                .context("alloc PLE exact conv_state [8192, 9]")?;
            backend.memset_zero_async(&ple_conv_state)?;
            Some(PleLayer1Gpu {
                key_proj: view_dense(&flat_img, &format!("{pfx}.key_proj.weight"))?,
                value_proj: view_dense(&flat_img, &format!("{pfx}.value_proj.weight"))?,
                norm_query: view_raw(&flat_img, &format!("{pfx}.norm_query.weight"))?,
                norm_key: view_raw(&flat_img, &format!("{pfx}.norm_key.weight"))?,
                norm_conv: view_raw(&flat_img, &format!("{pfx}.norm_conv.weight"))?,
                conv1d: view_raw(&flat_img, &format!("{pfx}.conv1d.weight"))?,
                conv_state: ple_conv_state,
            })
        } else {
            None
        };

        let mtp = if config.enable_mtp && config.mtp_steps > 0 {
            if !flat_img.contains("mtp.pre_fc_norm_embedding.weight") {
                bail!(
                    ".q4bin cache does not contain MTP weights; rebuild cache or pass --no-mtp / --mtp-steps 0"
                );
            }
            let mp = "mtp.layers.0";
            let (k_cache, v_cache, k_scales, v_scales) =
                alloc_full_attn_kv(&backend, max_seq_len, kv_cache_dtype, "MTP")?;
            let mtp_fa = FullAttnGpu {
                q_proj: view_dense(&flat_img, &format!("{mp}.self_attn.q_proj.weight"))?,
                k_proj: view_dense(&flat_img, &format!("{mp}.self_attn.k_proj.weight"))?,
                v_proj: view_dense(&flat_img, &format!("{mp}.self_attn.v_proj.weight"))?,
                o_proj: view_dense(&flat_img, &format!("{mp}.self_attn.o_proj.weight"))?,
                q_norm: view_raw(&flat_img, &format!("{mp}.self_attn.q_norm.weight"))?,
                k_norm: view_raw(&flat_img, &format!("{mp}.self_attn.k_norm.weight"))?,
                kv_dtype: kv_cache_dtype,
                k_cache,
                v_cache,
                k_scales,
                v_scales,
            };
            let mtp_moe = MoeGpu {
                router_gate: view_dense(&flat_img, &format!("{mp}.mlp.gate.weight"))?,
                gate_u8: view_raw(&flat_img, "mtp.layers.0.mlp.packed.gate_proj.u8")?,
                gate_sc: view_raw(&flat_img, "mtp.layers.0.mlp.packed.gate_proj.sc")?,
                gate_ts: view_raw(&flat_img, "mtp.layers.0.mlp.packed.gate_proj.ts")?,
                up_u8: view_raw(&flat_img, "mtp.layers.0.mlp.packed.up_proj.u8")?,
                up_sc: view_raw(&flat_img, "mtp.layers.0.mlp.packed.up_proj.sc")?,
                up_ts: view_raw(&flat_img, "mtp.layers.0.mlp.packed.up_proj.ts")?,
                down_u8: view_raw(&flat_img, "mtp.layers.0.mlp.packed.down_proj.u8")?,
                down_sc: view_raw(&flat_img, "mtp.layers.0.mlp.packed.down_proj.sc")?,
                down_ts: view_raw(&flat_img, "mtp.layers.0.mlp.packed.down_proj.ts")?,
                shared_gate_proj: view_dense(
                    &flat_img,
                    &format!("{mp}.mlp.shared_expert.gate_proj.weight"),
                )?,
                shared_up_proj: view_dense(
                    &flat_img,
                    &format!("{mp}.mlp.shared_expert.up_proj.weight"),
                )?,
                shared_down_proj: view_dense(
                    &flat_img,
                    &format!("{mp}.mlp.shared_expert.down_proj.weight"),
                )?,
                shared_gate_w: view_dense(
                    &flat_img,
                    &format!("{mp}.mlp.shared_expert_gate.weight"),
                )?,
            };
            Some(MtpGpu {
                pre_fc_norm_embedding: view_raw(&flat_img, "mtp.pre_fc_norm_embedding.weight")?,
                pre_fc_norm_hidden: view_raw(&flat_img, "mtp.pre_fc_norm_hidden.weight")?,
                fc_embedding: view_dense(&flat_img, "mtp.fc_embedding.weight")?,
                fc_hidden: view_dense(&flat_img, "mtp.fc_hidden.weight")?,
                layer0: LayerGpu {
                    attn_hc: view_hc(&flat_img, &format!("{mp}.attn_hyper_connection"), true)?,
                    attn: AttnGpu::Full(mtp_fa),
                    mlp_hc: view_hc(&flat_img, &format!("{mp}.mlp_hyper_connection"), true)?,
                    moe: mtp_moe,
                    moe_hist_row: None,
                    dflash2_tap: None,
                },
                final_hc: view_hc(&flat_img, "mtp.hyper_connection_mixer", false)?,
            })
        } else {
            None
        };

        let ckpt_bank = if super::should_alloc_recurrent_ckpt_bank(
            mtp.is_some(),
            config.dflash2_dir.is_some() && !dflash2_disabled,
        ) {
            Some(RecurrentCheckpointBank::new(
                &backend,
                num_linear_layers,
                ple_layer1.is_some(),
            )?)
        } else {
            None
        };

        let scratch =
            ScratchGpu::new(&backend, max_prefill_chunk, sm_grid.full_lmhead_partials as usize)?;

        // Wave 3C: resolve the V26 / V27 switches against the loaded kernels.
        let wave3c_knobs = Wave3cKnobs::from_lookup(|key| std::env::var(key).ok());
        let w4a4_moe_loaded = kernels.has_v26_w4a4_moe()
            && kernels.moe_group_experts_sm120.is_some()
            && kernels.moe_reduce_8slots_shared_sm120.is_some();
        let lm_head_tensor_scale = match &lm_head {
            DenseWeight::Nvfp4 { tensor_scale, .. } => Some(*tensor_scale),
            _ => None,
        };
        let v27_fused_lmhead = use_sm120
            && should_use_v27_fused_lmhead(
                wave3c_knobs.v27_fused_lmhead,
                kernels.has_v27_fused_lmhead(),
                lm_head_tensor_scale.is_some(),
            );
        // The V29 `lm_head` replaces the V27 kernel inside the fused path (same quantized
        // input and device tensor scale).
        let mut v29 = V29Switches::resolve(|key| std::env::var(key).ok(), kernels.v29_loaded(), use_sm120);
        v29.lmhead &= v27_fused_lmhead;
        let lm_head_ts = match lm_head_tensor_scale.filter(|_| v27_fused_lmhead) {
            Some(ts) => {
                let mut dev = backend
                    .alloc_device_bytes_raw(4)
                    .context("alloc lm_head tensor scale")?;
                dev.copy_from_host(&ts.to_le_bytes())
                    .context("upload lm_head tensor scale")?;
                Some(dev)
            }
            None => None,
        };
        let qsa = if wave3c_knobs.qsa_sparse
            && use_sm120
            && kv_cache_dtype == KvCacheDType::FP8E4M3
            && kernels.has_v26_qsa_prefill()
            && let Some(weights) =
                load_qsa_indexer_weights(&flat_img, &config.checkpoint_dir, &backend)?
        {
            let max_tokens =
                qsa_max_tokens(wave3c_knobs.qsa_max_seq_len, max_seq_len, total_vram_bytes);
            let qsa_bf16_cache = should_use_v34_qsa_bf16_cache(
                use_sm120,
                kernels.qsa_indexer_prep_pool_mrope3d_bf16_v34_sm120.is_some(),
                kernels.qsa_indexer_score_topk_tc_bf16_v34_sm120.is_some()
                    && kernels.qsa_indexer_score_topk_bf16_v34_sm120.is_some(),
            );
            let qsa_fp8_cache = qsa_bf16_cache && kernels.has_v35_qsa_fp8_graph_decode();
            let qsa = alloc_qsa_gpu(
                &backend,
                weights,
                max_tokens,
                max_prefill_chunk,
                hardware_profile.sm_count,
                total_vram_bytes,
                qsa_bf16_cache,
                qsa_fp8_cache,
            )?;
            let cache_bytes = if qsa.fp8_cache {
                qsa_indexer_cache_bytes_bf16(qsa.max_tokens) / 2
            } else if qsa.bf16_cache {
                qsa_indexer_cache_bytes_bf16(qsa.max_tokens)
            } else {
                qsa_indexer_cache_bytes(qsa.max_tokens)
            };
            info!(
                max_tokens = qsa.max_tokens,
                cache_mib = cache_bytes / (1024 * 1024),
                bf16_cache = qsa.bf16_cache,
                fp8_cache = qsa.fp8_cache,
                "QSA sparse indexer enabled"
            );
            Some(qsa)
        } else {
            None
        };
        let wave3c = Wave3cState {
            w4a4_prefill_min_b: if w4a4_moe_loaded {
                resolve_w4a4_prefill_min_b_for_hw(
                    wave3c_knobs.w4a4_prefill_min_b,
                    use_sm120,
                    hardware_profile.sm_count,
                    hardware_profile.unified_memory,
                )
            } else {
                0
            },
            v27_fused_lmhead,
            v27_gdn_tc: wave3c_knobs.v27_gdn_tc && kernels.has_v27_gdn_tc(),
            v28: V28Switches::resolve(
                &wave3c_knobs,
                kernels.v28_loaded(),
                use_sm120,
                kernels.moe_group_experts_sm120.is_some()
                    && kernels.moe_reduce_8slots_shared_sm120.is_some()
                    && kernels.f32_to_fp16_vec.is_some(),
            ),
            v29,
            v30: V30Switches::resolve_for_hardware(
                |key| std::env::var(key).ok(),
                kernels.v30_loaded(),
                kernels.v28_loaded()[V28_MOE_PLAN_TILES_M16],
                use_sm120,
                hardware_profile.unified_memory,
            ),
            v31_moe_m64: use_sm120
                && kernels.has_v31_moe_m64()
                && parse_default_on_env(std::env::var("QWEN4_V31_MOE_M64").ok().as_deref()),
            v31_moe_w4a16: use_sm120
                && kernels.has_v31_moe_w4a16()
                && parse_default_on_env(std::env::var("QWEN4_V31_MOE_W4A16").ok().as_deref()),
            lm_head_ts,
            qsa,
            qsa_multimodal: wave3c_knobs.qsa_multimodal,
            qsa_prefill_min_len: resolve_qsa_prefill_min_len(
                hardware_profile.unified_memory,
                wave3c_knobs.qsa_prefill_min_len,
            ),
            qsa_decode_min_pos: resolve_qsa_decode_min_pos(
                std::env::var("QWEN4_QSA_DECODE_MIN_POS")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok()),
            ),
            min_restore_tokens: resolve_min_restore_tokens(
                hardware_profile.unified_memory,
                wave3c_knobs.min_restore_tokens,
            ),
            suffix_k12_rounds: 0,
            concurrent_spec_graph_hits: 0,
            concurrent_spec_graph_captures: 0,
            concurrent_spec_graph_eager: 0,
            concurrent_spec_graph_evictions: 0,
            paged_verify_splits: 1,
            paged_verify_splits_env: std::env::var("QWEN4_PAGED_VERIFY_SPLITS").ok(),
            concurrent_spec_draft_graph_hits: 0,
            concurrent_spec_max_k: wave3c_knobs.concurrent_spec_max_k,
        };

        // L2 persisting window is applied AFTER DFlash2 graph capture below so DFlash2 graphs
        // never inherit L2 access-policy attributes, and GB10 dynamically pins 18 MiB SSM
        // (`miss_prop = Normal`) at C=1 / 16 MiB shared prefix KV at C>=4 instead of unused
        // `hc_streams` with `EvictFirst`.
        let l2_pin_error: Option<String> = None;
        let pin_ssm_l2_mb = 0.0f64;

        let globaltimer_resolution_ns = match kernels.calibrate_globaltimer_v13_sm120 {
            Some(ref calib) => match calibrate_globaltimer(&backend, calib) {
                Ok(ns) => Some(ns),
                Err(err) => {
                    warn!(error = %err, "%globaltimer calibration failed");
                    None
                }
            },
            None => None,
        };
        let moe_hist = if kernels.moe_router_top8_256_fast_hist_v13_sm120.is_some()
            && std::env::var("QWEN4_MOE_HIST").map_or(true, |v| v.trim() != "0")
        {
            Some(backend.alloc_uma_or_device_bytes(crate::telemetry::MOE_HIST_BYTES)?)
        } else {
            None
        };
        let gpu_trace = bind_gpu_trace_ring(&backend, &kernels.module, &mem_ops)?;
        let expert_major_scratch = if kernels.has_v13_expert_major() {
            Some(ExpertMajorScratch::new(&backend)?)
        } else {
            None
        };
        let moe_expert_major_env =
            parse_moe_expert_major_env(std::env::var("QWEN4_MOE_EXPERT_MAJOR").ok().as_deref());
        let fs_probe = config.cache_image.as_deref().map_or_else(String::new, |path| {
            qwen4_weights::flat_image::probe_flat_filesystem(path).describe()
        });
        let engram_on_network_fs = ssd_engram.is_some()
            && qwen4_weights::flat_image::probe_flat_filesystem(&engram_fs_probe_path(&config.checkpoint_dir))
                .mode
                == FlatLoadMode::Network;
        let wave7b = Wave7bKnobs::from_lookup(|name| std::env::var(name).ok());
        let wave8b = Wave8bKnobs::from_lookup(|name| std::env::var(name).ok());
        let wave10b = Wave10bKnobs::from_lookup(|name| std::env::var(name).ok());
        let wave11b = Wave11bKnobs::from_lookup(|name| std::env::var(name).ok());
        let wave12b = Wave12bKnobs::from_lookup(|name| std::env::var(name).ok());
        let weights_fingerprint = qwen4_cache::fnv1a64_bytes(
            format!(
                "{}:{}:{:#x}",
                flat_img.header.precision,
                flat_img.header.data_len,
                flat_img.header.checksum_fnv1a64
            )
            .as_bytes(),
        );
        // Unified Host RAM checkpoint cap: 1 GiB for session_caches on discrete GPUs (leaving
        // 1 GiB for static/radix/draft caches = 2 GiB total cap instead of 13.8+ GiB sprawl).
        let session_ram_budget = if hardware_profile.unified_memory {
            super::DEFAULT_SESSION_CHECKPOINT_RAM_BYTES
        } else {
            1024 * 1024 * 1024
        };
        let session_caches = EngineSessionCaches::new(
            qwen4_cache::ttl_session_cache::CheckpointStoreConfig {
                ram_budget_bytes: session_ram_budget,
                ssd_dir: std::env::var_os("QWEN4_SESSION_CACHE_DIR").map(std::path::PathBuf::from),
                max_ttl: qwen4_cache::ttl_session_cache::DEFAULT_MAX_TTL,
            },
            super::DEFAULT_VISION_CACHE_RAM_BYTES,
            weights_fingerprint,
        )
        .map_err(|err| anyhow!("open session caches: {err}"))?;

        let cublaslt_nvfp4 = if cublaslt_pre.is_some() {
            cublaslt_pre
        } else if should_auto_enable_cublaslt_nvfp4(
            config.swizzle_nvfp4_scales,
            &flat_img.header,
        ) {
            CublasLtNvfp4::new(&backend)
        } else {
            None
        };

        let t_dflash2 = Instant::now();
        let mut dflash2_prepare_ms = 0.0f64;
        let mut dflash2_fp8_cache_hit = false;
        let dflash2 = match config.dflash2_dir.as_deref() {
            None => None,
            Some(_) if dflash2_disabled => {
                info!("QWEN4_DFLASH2_DISABLE=1: DFlash2 drafter not loaded");
                None
            }
            Some(dir) => {
                let lm_head_topk = use_sm120
                    && matches!(lm_head, DenseWeight::Nvfp4 { .. })
                    && kernels.f32_to_fp16_vec.is_some()
                    && kernels.gemv_nvfp4_lmhead_topk_batched_sm120.is_some()
                    && kernels.gpu_topk_softmax_filter_reduce.is_some();
                let taps_on_linear_layers = layers.iter().all(|l| {
                    l.dflash2_tap.is_none() || matches!(l.attn, AttnGpu::Linear(_))
                });
                if !super::should_load_dflash2_spec(
                    true,
                    dflash2_disabled,
                    v15_kernels_loaded.dflash2_suite,
                    lm_head_topk,
                ) {
                    if !v15_kernels_loaded.dflash2_suite {
                        warn!(cubin = %config.cubin_path.display(), "cubin lacks the V15 DFlash2 kernels; DFlash2 disabled");
                    } else if !lm_head_topk {
                        warn!("DFlash2 needs the NVFP4 lm_head + GPU Top-K kernels; DFlash2 disabled");
                    }
                    None
                } else if !taps_on_linear_layers {
                    bail!("DFlash2 capture layers must be linear-attention layers");
                } else {
                    let payload = match dflash2_host_pre {
                        Some(p) => p,
                        None => Dflash2HostPayload::prepare(
                            dir,
                            (dflash2_want_fp8, dflash2_want_nvfp4),
                            dflash2_fp8_cache,
                        )
                        .with_context(|| {
                            format!("prepare DFlash2 drafter from {}", dir.display())
                        })?,
                    };
                    dflash2_prepare_ms = payload.prepare_ms;
                    dflash2_fp8_cache_hit = payload.fp8_cache_hit;
                    // Taps hold as many rows as any forward can carry (the scratch rows).
                    let d = Dflash2Gpu::from_host_payload(
                        &backend,
                        payload,
                        scratch.max_b,
                        parse_dflash2_draft_len_env(
                            std::env::var("QWEN4_DFLASH2_DRAFT_LEN").ok().as_deref(),
                        ),
                    )
                    .with_context(|| format!("upload DFlash2 drafter from {}", dir.display()))?;
                    info!(
                        dir = %dir.display(),
                        weights_mib = d.layout.total_bytes / (1024 * 1024),
                        draft_len = d.draft_len,
                        fp8 = d.fp8.is_some(),
                        nvfp4 = d.nvfp4.is_some(),
                        prepare_ms = format_args!("{dflash2_prepare_ms:.1}"),
                        fp8_cache_hit = dflash2_fp8_cache_hit,
                        "loaded DFlash2 drafter"
                    );
                    Some(d)
                }
            }
        };
        let dflash2_load_ms = if dflash2.is_some() {
            t_dflash2.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let cublaslt_min_b =
            parse_cublaslt_min_b_env(std::env::var("QWEN4_CUBLASLT_MIN_B").ok().as_deref());
        let cublaslt_pad_y = if cublaslt_nvfp4.is_some() {
            Some(backend.alloc_device_bytes_raw(CUBLASLT_PAD_Y_BYTES)?)
        } else {
            None
        };

        let total_boot_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let boot_stats = BootStats {
            load_mode_requested: load_mode.as_str().to_string(),
            load_mode_resolved,
            q4bin_load_ms,
            q4bin_gb_s,
            o_direct,
            sequential_read,
            tokenizer_ms,
            engram_open_ms,
            state_bank_preload_ms,
            cublas_init_ms,
            vision_bind_ms,
            total_boot_ms,
            use_pdl,
            pin_ssm_l2_mb,
            using_v9_pure_bf16_vit: vision
                .as_ref()
                .is_some_and(VisionEncoderGpu::using_v9_pure_bf16_kernels),
            v10_kernels_loaded: V10KernelsLoaded {
                small_n_b2: kernels.gemv_nvfp4_fp16x_small_n_b2_sm120.is_some(),
                lmhead_topk_b2: kernels.gemv_nvfp4_lmhead_topk_b2_sm120.is_some(),
                mtp_fc_add_hc_b1: kernels.fused_mtp_fc_add_hc_b1_sm120.is_some(),
                moe_tc_prefill: kernels.moe_nvfp4_gate_up_swiglu_tc_prefill_sm120.is_some()
                    && kernels.moe_nvfp4_down_tc_prefill_sm120.is_some()
                    && kernels.moe_reduce_8slots_shared_sm120.is_some(),
                gdn_wy_prefill: kernels.gdn_prefill_wy_chunk64_prep_sm120.is_some()
                    && kernels.gdn_prefill_wy_chunk64_recur_out_sm120.is_some(),
                full_attn_tc_prefill: kernels
                    .full_attn_flash_fp8_tc_prefill_d256_sm120
                    .is_some(),
                ple_2d_prefill: kernels.ple_engram_layer1_prep_gate_prefill_sm120.is_some()
                    && kernels.ple_engram_layer1_prefill_2d_sm120.is_some()
                    && kernels.ple_engram_layer1_update_conv_sm120.is_some(),
            },
            v11_kernels_loaded: V11KernelsLoaded {
                small_n_b4: kernels.gemv_nvfp4_fp16x_small_n_b4_sm120.is_some(),
                lmhead_topk_b4: kernels.gemv_nvfp4_lmhead_topk_b4_sm120.is_some(),
            },
            v13_kernels_loaded: kernels.v13_loaded(),
            v14_kernels_loaded: kernels.v14_loaded(),
            v15_kernels_loaded,
            v16_kernels_loaded,
            dflash2_fp8: dflash2.as_ref().is_some_and(|d| d.fp8.is_some()),
            cublaslt_min_b,
            cublaslt_projs: wave6b.cublaslt_projs,
            dflash2_loaded: dflash2.is_some(),
            dflash2_load_ms,
            dflash2_prepare_ms,
            dflash2_fp8_cache_hit,
            fs_probe,
            globaltimer_resolution_ns,
            l2_pin_error,
        };

        info!(
            gpu = %props.name,
            arch = %hardware_profile.target_arch,
            sms = hardware_profile.sm_count,
            l2_mib = hardware_profile.l2_cache_bytes / (1024 * 1024),
            pin_ssm_l2 = resolved.pin_ssm_in_l2,
            kv_dtype = ?kv_cache_dtype,
            max_prefill_chunk,
            cuda_graphs = resolved.use_cuda_graphs,
            total_secs = format_args!("{:.2}", total_boot_ms / 1000.0),
            precision = prec.as_str(),
            max_seq_len,
            vision = vision.is_some(),
            ssd_engram = ssd_engram.is_some(),
            mtp = mtp.is_some(),
            mtp_steps = if mtp.is_some() { config.mtp_steps } else { 0 },
            shortlist_tokens = shortlist_ids_host.len(),
            cublas_bf16 = cublas.is_some(),
            cublaslt_nvfp4 = cublaslt_nvfp4.is_some(),
            "LiveQwen4Engine ready"
        );

        let sched_mode = crate::adaptive_ecu::SchedMode::from_env_for_hardware(
            hardware_profile.unified_memory,
        );
        let v25_plain_attn_enabled = resolve_v25_plain_attn_for_hw(
            use_sm120,
            hardware_profile.unified_memory,
            std::env::var("QWEN4_V25_PLAIN_ATTN").ok().as_deref(),
        );
        let bg_prefill_chunk_env = std::env::var("QWEN4_BG_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let ecu_model = crate::adaptive_ecu::BlackwellCostModel::from_profile(
            &hardware_profile,
            MAX_DECODE_BATCH,
        );
        let ecu_supervisor = std::sync::Arc::new(
            crate::adaptive_ecu::EcuSupervisor::start_with_power_mode(
                hardware_profile.unified_memory,
                super::UMA_OS_RESERVE_BYTES,
                config.power_mode,
            ),
        );
        let l2_pinned_at_boot = pin_ssm_l2_mb > 0.0;
        let ecu_telemetry = std::sync::Arc::new(crate::adaptive_ecu::EcuTelemetryAtomics::new(
            sched_mode,
        ));
        ecu_telemetry.set_l2_persist_active(l2_pinned_at_boot);
        let effective_host_ram_bytes = if hardware_profile.unified_memory {
            super::effective_host_ram_for_engram(
                super::detect_host_ram_bytes(),
                crate::adaptive_ecu::read_own_cgroup_v2_available_bytes().map(|v| v as u64),
            )
        } else {
            super::detect_host_ram_bytes()
        };
        let engram_ats_gpu = if let Some(ref rt) = ssd_engram {
            let (free_vram_now, _) = mem_ops.mem_get_info().unwrap_or((0, total_vram_bytes));
            let ple_vram_mode = PleVramMode::from_env();
            let has_gpu_gather = kernels.engram_gather_dequant_dual_f32_fp16_v35_sm120.is_some()
                || kernels.engram_ats_gather_dequant_fp8_to_f32.is_some();
            if has_gpu_gather
                && should_use_vram_resident_ple(
                    ple_vram_mode,
                    total_vram_bytes,
                    free_vram_now,
                    rt.total_table_bytes(),
                    hardware_profile.unified_memory,
                )
            {
                match EngramAtsGpuDesc::new_vram_resident(&backend, rt, max_prefill_chunk) {
                    Ok(desc) => {
                        info!(
                            shards = rt.num_shards(),
                            table_gib = format_args!(
                                "{:.2}",
                                rt.total_table_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
                            ),
                            free_vram_before_gib = format_args!(
                                "{:.2}",
                                free_vram_now as f64 / (1024.0 * 1024.0 * 1024.0)
                            ),
                            "loaded FP8 PLE/Engram table directly into GPU VRAM (zero host gather / PCIe copy)"
                        );
                        Some(desc)
                    }
                    Err(err) => {
                        warn!(error = %err, "VRAM-resident PLE allocation failed; keeping host-RAM PLE");
                        None
                    }
                }
            } else if super::gpu_ats_engram_enabled_from_env(
                std::env::var("QWEN4_GPU_ATS_ENGRAM").ok().as_deref(),
            ) && props.uses_host_page_tables
                && resolved.engram_cache_policy == EngramCachePolicy::RetainInHostRam
                && effective_host_ram_bytes
                    .is_some_and(|b| b >= super::ENGRAM_RETAIN_MIN_UMA_RAM_BYTES)
                && has_gpu_gather
            {
                match EngramAtsGpuDesc::new(&backend, rt, max_prefill_chunk) {
                    Ok(desc) => {
                        info!(
                            shards = rt.shards().len(),
                            "prepared GPU-direct ATS Engram gather descriptors (activates after mmap PTE warm)"
                        );
                        Some(desc)
                    }
                    Err(err) => {
                        warn!(error = %err, "failed to allocate GPU-direct ATS Engram descriptors; keeping CPU gather");
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        let hot_engram_cache = (ssd_engram.is_some()
            && !engram_ats_gpu.as_ref().is_some_and(|d| d.vram_resident)
            && should_alloc_hot_engram_cache_for_hw(
                wave8b.engram_ram_cache,
                engram_on_network_fs,
                resolved.engram_cache_policy,
                hardware_profile.unified_memory,
            ))
        .then(|| HotEngramFp8Cache::new(HOT_ENGRAM_CACHE_SLOTS, HIDDEN_SIZE));
        let unified_memory = hardware_profile.unified_memory;
        let vision_slab = if vision.is_some() {
            let (_, max_bytes) = super::vision_vram_cache_limits(unified_memory);
            match backend.alloc_device_bytes_raw(max_bytes) {
                Ok(buf) => Some((
                    buf,
                    Arc::new(Mutex::new(super::VisionSlabAllocator::new(max_bytes))),
                )),
                Err(err) => {
                    warn!(error = %err, "vision slab pre-allocation skipped; falling back to DeviceBuffer");
                    None
                }
            }
        } else {
            None
        };
        let kv_transfer_mapped = backend.alloc_pinned_mapped_bytes(1024 * 1024).ok();
        let kv_transfer_done = backend.create_event().ok();
        let ctrl_mapped = backend.alloc_pinned_mapped_bytes(2 * 1024 * 1024).ok();
        let host_engram_fp8_pinned = backend
            .alloc_pinned_host_bytes(scratch.max_b * HIDDEN_SIZE)
            .ok();
        let dual_stream_green_ctx = if (hardware_profile.sm_count >= 120
            || (hardware_profile.unified_memory && hardware_profile.sm_count == 48))
            && parse_default_off_env(
                std::env::var("QWEN4_DUAL_STREAM_GREEN_CTX").ok().as_deref(),
            ) {
            let total_sms = hardware_profile.sm_count as u32;
            let is_pro6000 = hardware_profile.sm_count >= 180;
            let is_gb10 = hardware_profile.unified_memory && hardware_profile.sm_count == 48;
            let light_plan = if is_gb10 {
                qwen4_kernels::backend::GreenContextPartitionPlan {
                    decode_sms: 16,
                    compute_sms: 32,
                }
            } else if is_pro6000 {
                let comp = 56u32.min(total_sms.saturating_sub(120));
                qwen4_kernels::backend::GreenContextPartitionPlan {
                    decode_sms: total_sms.saturating_sub(comp),
                    compute_sms: comp,
                }
            } else {
                qwen4_kernels::backend::GreenContextPartitionPlan {
                    decode_sms: 128u32.min(total_sms.saturating_sub(32)),
                    compute_sms: total_sms.saturating_sub(128u32.min(total_sms.saturating_sub(32))),
                }
            };
            let heavy_plan = if is_gb10 {
                // 8 decode SMs already saturate the measured 252 GB/s LPDDR5X bus, leaving
                // 40 SMs for compute-bound QSA/GDN prefill (exp-036).
                qwen4_kernels::backend::GreenContextPartitionPlan {
                    decode_sms: 8,
                    compute_sms: 40,
                }
            } else if is_pro6000 {
                // Empirically calibrated on 188-SM RTX PRO 6000 (1,459 GB/s ECC GDDR7):
                // 64 decode SMs saturate the memory bus while freeing 124 SMs for compute-bound
                // prefill (cutting Mixed 8K TTFT by -138 ms and max ITL by 2.6x vs 84/104).
                let decode_sms = std::env::var("QWEN4_PRO6000_HEAVY_DECODE_SMS")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
                    .filter(|&d| d >= 48 && d <= total_sms.saturating_sub(48))
                    .unwrap_or(64u32);
                qwen4_kernels::backend::GreenContextPartitionPlan {
                    decode_sms,
                    compute_sms: total_sms.saturating_sub(decode_sms),
                }
            } else {
                qwen4_kernels::backend::GreenContextPartitionPlan {
                    decode_sms: 96u32.min(total_sms.saturating_sub(64)),
                    compute_sms: total_sms.saturating_sub(96u32.min(total_sms.saturating_sub(64))),
                }
            };
            let mega_prefill_mixed = if is_pro6000 {
                let compute_sms = 128u32.min(total_sms.saturating_sub(60));
                backend
                    .create_green_context_pair(
                        qwen4_kernels::backend::GreenContextPartitionPlan {
                            decode_sms: total_sms.saturating_sub(compute_sms),
                            compute_sms,
                        },
                    )
                    .ok()
            } else {
                None
            };
            let mut ladder = Vec::new();
            if is_pro6000 {
                for &req_pf in &super::PRO6000_SM_LADDER_COMPUTE_SMS {
                    let compute_sms = req_pf.min(total_sms.saturating_sub(20));
                    let decode_sms = total_sms.saturating_sub(compute_sms);
                    if let Ok(pair) = backend.create_green_context_pair(
                        qwen4_kernels::backend::GreenContextPartitionPlan {
                            compute_sms,
                            decode_sms,
                        },
                    ) {
                        ladder.push((req_pf, pair, GreenCtxDecodeGraphCache::new()));
                    }
                }
            }
            match (
                backend.create_green_context_pair(light_plan),
                backend.create_green_context_pair(heavy_plan),
                ScratchGpu::new(&backend, 512, sm_grid.full_lmhead_partials as usize),
                backend.create_event(),
                backend.create_event(),
            ) {
                (
                    Ok(light_mixed),
                    Ok(heavy_mixed),
                    Ok(decode_scratch),
                    Ok(prefill_done_event),
                    Ok(stream_fence_event),
                ) => {
                    // L2 cache isolation: configure all prefill Green Context streams with
                    // `CU_ACCESS_PROPERTY_STREAMING` (evict-first) over the flat weight image
                    // so prefill weight sweeps never evict decode's persisting L2 arena.
                    let weights_ptr = flat_img.buf.device_ptr();
                    let streaming_bytes = if hardware_profile.unified_memory {
                        // GB10 has a 24 MiB L2. A 128 MiB window overflows it and leaves the
                        // access-policy descriptor covering memory the cache cannot hold.
                        16 * 1024 * 1024
                    } else {
                        128 * 1024 * 1024
                    };
                    let _ = backend.set_raw_stream_l2_streaming(
                        light_mixed.compute_stream_raw(),
                        weights_ptr,
                        streaming_bytes,
                    );
                    let _ = backend.set_raw_stream_l2_streaming(
                        heavy_mixed.compute_stream_raw(),
                        weights_ptr,
                        streaming_bytes,
                    );
                    if let Some(ref mega) = mega_prefill_mixed {
                        let _ = backend.set_raw_stream_l2_streaming(
                            mega.compute_stream_raw(),
                            weights_ptr,
                            128 * 1024 * 1024,
                        );
                    }
                    for (_, pair, _) in &ladder {
                        let _ = backend.set_raw_stream_l2_streaming(
                            pair.compute_stream_raw(),
                            weights_ptr,
                            128 * 1024 * 1024,
                        );
                    }
                    let ladder_summary: Vec<String> = ladder
                        .iter()
                        .map(|(req, pair, _)| {
                            format!("{req}->{}/{}", pair.compute_sms(), pair.decode_sms())
                        })
                        .collect();
                    let decode_cublas = CublasTensorCore::new(light_mixed.decode_stream_raw());
                    let decode_cublaslt_workspace = cublaslt_nvfp4
                        .as_ref()
                        .and_then(|c| backend.alloc_device_bytes_raw(c.workspace.bytes()).ok());
                    let decode_expert_major_scratch = if kernels.has_v13_expert_major() {
                        ExpertMajorScratch::new(&backend).ok()
                    } else {
                        None
                    };
                    let decode_ctrl_mapped =
                        backend.alloc_pinned_mapped_bytes(2 * 1024 * 1024).ok();
                    let decode_engram_fp8_pinned =
                        backend.alloc_pinned_host_bytes(512 * HIDDEN_SIZE).ok();
                    info!(
                        light_prefill_sms = light_mixed.compute_sms(),
                        light_decode_sms = light_mixed.decode_sms(),
                        heavy_prefill_sms = heavy_mixed.compute_sms(),
                        heavy_decode_sms = heavy_mixed.decode_sms(),
                        mega_prefill_sms = mega_prefill_mixed.as_ref().map_or(0, |m| m.compute_sms()),
                        mega_decode_sms = mega_prefill_mixed.as_ref().map_or(0, |m| m.decode_sms()),
                        ladder_rungs = ladder.len(),
                        ladder_hw_splits = ?ladder_summary,
                        decode_scratch_mib = super::dual_stream_decode_scratch_budget_bytes(512)
                            / (1024 * 1024),
                        "enabled simultaneous dual-stream Green Context 8-SM ladder with L2 streaming isolation"
                    );
                    Some(DualStreamGreenCtxRuntime {
                        light_mixed,
                        heavy_mixed,
                        mega_prefill_mixed,
                        light_decode_graphs: GreenCtxDecodeGraphCache::new(),
                        heavy_decode_graphs: GreenCtxDecodeGraphCache::new(),
                        mega_decode_graphs: GreenCtxDecodeGraphCache::new(),
                        ladder,
                        decode_scratch,
                        decode_cublas,
                        decode_cublaslt_workspace,
                        decode_expert_major_scratch,
                        decode_ctrl_mapped,
                        decode_ctrl_packer: super::MappedSlicePacker::new(),
                        decode_ctrl_ring_slot: 0,
                        decode_engram_fp8_pinned,
                        prefill_done_event,
                        stream_fence_event,
                        decode_l2_pinned_ptr: 0,
                        decode_l2_pinned_bytes: 0,
                        in_flight: None,
                    })
                }
                (l, h, s, e1, e2) => {
                    warn!(
                        light_ok = l.is_ok(),
                        heavy_ok = h.is_ok(),
                        scratch_ok = s.is_ok(),
                        ev1_ok = e1.is_ok(),
                        ev2_ok = e2.is_ok(),
                        "dual-stream Green Context runtime initialization skipped"
                    );
                    None
                }
            }
        } else {
            None
        };
        let initial_live_shm = super::LiveEngineShmSnapshot {
            decode_sms: hardware_profile.sm_count as u32,
            prefill_sms: 0,
            l2_pinned_bytes: 0,
            l2_owner_code: 0,
            active_batch: 0,
            prefill_tokens_in_flight: 0,
            kv_used_pages: 0,
            kv_total_pages: 0,
            decode_step_ms: 0.0,
            prefill_step_ms: 0.0,
            decode_tok_per_s: 0.0,
            prefill_tok_per_s: 0.0,
            active_kernel_code: 0,
        };
        let restore_pinned_buf = (!unified_memory
            && total_vram_bytes >= 80 * 1024 * 1024 * 1024)
            .then(|| backend.alloc_pinned_host_bytes(128 * 1024 * 1024).ok())
            .flatten();
        let capture_pinned_pool = if !unified_memory
            && total_vram_bytes >= 80 * 1024 * 1024 * 1024
        {
            backend
                .alloc_pinned_host_bytes(128 * 1024 * 1024)
                .ok()
                .into_iter()
                .collect()
        } else {
            Vec::new()
        };
        let mut engine = Self {
            config,
            hardware_profile,
            sm_grid,
            total_vram_bytes,
            kv_cache_dtype,
            max_prefill_chunk,
            max_prose_drafts,
            engram_cache_policy: resolved.engram_cache_policy,
            use_cuda_graphs: resolved.use_cuda_graphs,
            use_sm120,
            use_pdl,
            decode_graphs: [None, None],
            single_decode_graphs: SingleGraphDecodeSet::default(),
            single_decode_graphs_long_ctx: SingleGraphDecodeSet::default(),
            single_decode_graphs_qsa: SingleGraphDecodeSet::default(),
            tree_verify_graphs: [[None, None], [None, None]],
            v15_dflash2_tree: parse_default_on_env(std::env::var("QWEN4_V15_DFLASH2_TREE").ok().as_deref()),
            single_graph_failures: GraphCaptureFailureTracker::new(2),
            segmented_graph_failures: 0,
            flight_recorder: crate::telemetry::FlightRecorder::default(),
            schema_mask_caches: HashMap::new(),
            prefill_graphs: HashMap::new(),
            prefill_graph_warmed: HashSet::new(),
            prefill_graph_failures: GraphCaptureFailureTracker::new(2),
            vision_dma,
            vision_saver: BackgroundSessionSaver::default(),
            mtp_sync_graphs_full: std::array::from_fn(|_| None),
            mtp_sync_graphs_shortlist: std::array::from_fn(|_| None),
            mtp_sync_graphs_full_stoch: std::array::from_fn(|_| None),
            mtp_sync_graphs_shortlist_stoch: std::array::from_fn(|_| None),
            mtp_kv_sync_only_graphs: std::array::from_fn(|_| None),
            mtp_chained_graphs: MtpChainedGraphSet::default(),
            mtp_draft_graph_failed: false,
            vision,
            backend,
            mem_ops,
            cublas,
            cublaslt_nvfp4,
            kernels,
            _flat_img: flat_img,
            _conv1d_fallback_buf: conv1d_fallback_buf,
            ssm_pool_dual,
            ssm_bank_bytes,
            l2_arena_layout,
            hot_routed_arena,
            active_ssm_bank: 0,
            conv_state_pool,
            embed_tokens,
            layers,
            linear_layer_indices,
            ple_layer1,
            final_hc,
            lm_head,
            lm_head_shortlist_ids,
            shortlist_ids_host,
            shortlist_ids_bitset,
            mtp,
            ckpt_bank,
            tool_state_bank,
            extension: Arc::new(crate::extension::DefaultRequestExtension),
            vram_tool_states: HashMap::new(),
            vram_tool_lru: VramToolBankLru::new(DEFAULT_VRAM_TOOL_BANK_BYTES),
            vram_state_clean_key: None,
            live_single_prefix: None,
            vram_kv_prefix_sig: None,
            single_yield: None,
            single_think: None,
            single_stop: None,
            single_thinking_closures: 0,
            single_greedy_ctrl_uploaded: false,
            single_zero_sync_draft_k: None,
            // Unified Host RAM prefix cache cap (~1 GiB combined across static/radix/draft on
            // discrete GPUs, paired with 1 GiB `session_caches` = 2 GiB total Host RAM cap).
            static_prefix_cache: StaticPrefixStateCache::new(if unified_memory {
                super::static_prefix_cache_capacity_for_host_ram(
                    unified_memory,
                    Some(total_vram_bytes as u64),
                    super::detect_host_ram_bytes(),
                )
            } else {
                6
            }),
            unified_radix_cache: super::UnifiedPrefixRadixCache::new(
                qwen4_core::DEFAULT_PAGE_SIZE,
                2048,
                if unified_memory {
                    super::static_prefix_cache_capacity_for_host_ram(
                        unified_memory,
                        Some(total_vram_bytes as u64),
                        super::detect_host_ram_bytes(),
                    )
                    .max(64)
                } else {
                    6
                },
            ),
            draft_resident_pool: super::DraftResidentPool::new(if unified_memory {
                super::static_prefix_cache_capacity_for_host_ram(
                    unified_memory,
                    Some(total_vram_bytes as u64),
                    super::detect_host_ram_bytes(),
                )
                .max(16)
            } else {
                4
            }),
            mtp_kv_valid_len: 0,
            session_patterns: session_caches.session_patterns(),
            static_prefix_hits: 0,
            bg_prefill: None,
            scrub_vram_on_release: parse_scrub_vram_env(
                std::env::var("QWEN4_SCRUB_VRAM_ON_RELEASE").ok().as_deref(),
            ),
            // Pre-allocate one reusable 128 MiB pinned restore buffer on high-VRAM discrete
            // GPUs so mid-request restores never trigger 94-114 ms `cuMemHostAlloc` stalls.
            restore_pinned_buf,
            decode_step_pinned: None,
            engram_ngrams_pinned: None,
            decode_out_pinned: None,
            ssd_engram,
            engram_ats_gpu,
            effective_host_ram_bytes,
            host_engram_ngrams: Vec::with_capacity(max_prefill_chunk.max(64) * 3),
            vision_cache: {
                let (max_entries, max_bytes) = super::vision_vram_cache_limits(unified_memory);
                super::DeviceVisionCache::new(max_entries, max_bytes)
            },
            vision_slab,
            vit_out_scratch: None,
            kv_transfer_mapped,
            kv_transfer_done,
            kv_transfer_in_flight: false,
            ctrl_mapped,
            ctrl_packer: super::MappedSlicePacker::new(),
            ctrl_ring_slot: 0,
            host_engram_fp8_pinned,
            qsa_compact_scratch: None,
            pinned_reaper: super::PinnedDropReaper::spawn(),
            active_l2_pin: super::DynamicL2PinPlan::Unpin,
            run_scoped: session_caches.run_scoped_handles(),
            grammar_vocab: Arc::new(crate::json_grammar::GrammarVocab::from_tokenizer(
                &tokenizer,
            )),
            d_vocab_mask: None,
            tokenizer,
            host_engram: vec![0.0f32; scratch.max_b * HIDDEN_SIZE],
            host_engram_fp8: vec![0u8; scratch.max_b * HIDDEN_SIZE],
            scratch,
            host_logits: vec![0.0f32; MAX_DECODE_BATCH * VOCAB_SIZE],
            cur_pos: 0,
            next_rope_pos: 0,
            boot_stats,
            engram_warm_status: Arc::new(Mutex::new(None)),
            last_request_stats: None,
            dflash2_shortlist_rounds_total: 0,
            dflash2_full_rounds_total: 0,
            grammar_mask_wait_us_total: 0,
            grammar_mask_steps_total: 0,
            moe_hist,
            gpu_trace,
            expert_major_scratch,
            moe_expert_major_env,
            v13_fused_stoch_verify: parse_fused_stoch_verify_env(
                std::env::var("QWEN4_V13_FUSED_STOCH_VERIFY").ok().as_deref(),
            ),
            draft_ring_purges: session_caches.draft_ring_purges(),
            run_fence: session_caches.run_fence(),
            blind_cache: Arc::new(EngineBlindCache::from_env(
                weights_fingerprint,
                session_caches.run_fence(),
            )),
            session_caches: Arc::new(Mutex::new(session_caches)),
            session_saver: BackgroundSessionSaver::default(),
            capture_pinned_pool,
            trace_ring: crate::telemetry::TraceRingBuffer::new(),
            nvml: crate::telemetry::NvmlPoller::start(),
            concurrent: None,
            concurrent_telemetry_snapshot: None,
            v14_mega_fusion: parse_default_on_env(
                std::env::var("QWEN4_V14_MEGA_FUSION").ok().as_deref(),
            ),
            v14_chained_drafts: parse_default_on_env(
                std::env::var("QWEN4_V14_CHAINED_DRAFTS").ok().as_deref(),
            ),
            concurrent_graphs_env: parse_default_on_env(
                std::env::var("QWEN4_CONCURRENT_GRAPHS").ok().as_deref(),
            ),
            concurrent_spec_graphs_env: parse_default_on_env(
                std::env::var("QWEN4_CONCURRENT_SPEC_GRAPHS").ok().as_deref(),
            ),
            weights_fingerprint,
            dflash2,
            cublaslt_min_b,
            cublaslt_pad_y,
            v15_moe: parse_default_on_env(std::env::var("QWEN4_V15_MOE").ok().as_deref()),
            dflash2_sync_mtp: wave6b.dflash2_sync_mtp,
            dflash2_shortlist: wave6b.dflash2_shortlist,
            v16_moe_bf16_slot: wave6b.v16_moe_bf16_slot,
            cublaslt_projs: wave6b.cublaslt_projs,
            v17_tc: wave7b.v17_tc,
            adaptive_b: wave7b.adaptive_b,
            engram_on_network_fs,
            v17_tc_min_b: wave8b.v17_tc_min_b,
            v18_tc: wave8b.v18_tc,
            v18_lmhead_tc: wave8b.v18_lmhead_tc,
            v19: wave9b.v19,
            v19_gdn: wave9b.v19_gdn,
            v20: wave10b.v20,
            v20_attn_tc: wave10b.v20_attn_tc,
            v21: wave11b.v21,
            v21_hc_fused: wave11b.v21_hc_fused,
            v21_dflash2: wave11b.v21_dflash2,
            v21_dflash2_conv: wave11b.v21_dflash2_conv,
            dflash2_ingest_graph: wave12b.dflash2_ingest_graph,
            engram_warm_done: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            hot_engram_cache,
            dflash2_pacing: Dflash2Pacing::for_request(false),
            concurrent_spec_stats: ConcurrentSpecStats::default(),
            spec_stage_events,
            verify_layer_prof: None,
            verify_layer_prof_pending,
            spec_rounds_run: 0,
            prefill_layer_prof,
            spec_engram_overlap,
            wave3c,
            engram_window_tokens: Vec::with_capacity(
                MAX_CONCURRENT_SPEC_SLOTS * (qwen4_core::NGRAM_SIZE + CONCURRENT_SPEC_MAX_K),
            ),
            ssm_l2_pinned_at_boot: pin_ssm_l2_mb > 0.0,
            l2_persist_active: pin_ssm_l2_mb > 0.0,
            vocab_mask_pinned: None,
            sched_mode,
            ecu_model,
            ecu_timers: crate::adaptive_ecu::OnlineStepTimers::default(),
            ecu_supervisor,
            ecu_telemetry,
            concurrent_engram_tokens_since_trim: 0,
            last_ecu_engram_trim: None,
            v25_plain_attn_enabled,
            bg_prefill_chunk_env,
            dual_stream_green_ctx,
            live_shm_state: initial_live_shm,
        };
        if engine.use_cuda_graphs {
            engine.ensure_dflash2_graph(false);
            if engine.dflash2_use_shortlist(true) {
                engine.ensure_dflash2_graph(true);
                engine.ensure_dflash2_graph_rows(true, 3);
            }
            if engine.dflash2_ingest_graph {
                for count in 1..=DFLASH2_BLOCK_SIZE {
                    engine.ensure_dflash2_ingest_graph(count);
                }
            }
        }
        // Pin L2 ONLY AFTER DFlash2 graph capture so DFlash2 graphs never inherit L2 persist
        // attributes. Dynamically pins 18 MiB SSM (`Normal`) on GB10 or full SSM on discrete.
        engine.apply_boot_l2_pin();
        engine.sync_live_shm_l2_and_publish();
        Ok(engine)
    }

    /// Pillar 3: Spawns a low-priority detached background thread right after `/ping -> 200`
    /// to pull all SSD Engram shards (parallel workers, auto NVMe / network) into host page
    /// cache when `RetainInHostRam` is active (zero impact on cold boot or live request
    /// latency); foreground prefill pauses it.
    pub fn spawn_background_engram_warmup(&self) {
        if self.engram_ats_gpu.as_ref().is_some_and(|d| d.vram_resident) {
            self.engram_warm_done
                .store(true, std::sync::atomic::Ordering::Release);
            return;
        }
        if self.engram_cache_policy != EngramCachePolicy::RetainInHostRam {
            return;
        }
        let Some(rt) = self.ssd_engram.as_ref().map(Arc::clone) else {
            return;
        };
        // Boot opened Engram with its `WILLNEED` readahead held back so the `.q4bin` load had
        // the disk to itself; release it now that the server is answering `/ping`.
        let advised = rt.trigger_deferred_prefetch();
        info!(files = advised, "released deferred SSD Engram readahead");
        let warm_status = Arc::clone(&self.engram_warm_status);
        let warm_done = Arc::clone(&self.engram_warm_done);
        let _ = std::thread::Builder::new()
            .name("qwen4-engram-warm".to_string())
            .spawn(move || {
                #[cfg(target_os = "linux")]
                {
                    unsafe extern "C" {
                        fn nice(inc: i32) -> i32;
                    }
                    // SAFETY: Raising niceness lowers scheduling priority of background IO.
                    unsafe {
                        let _ = nice(10);
                    }
                }
                let t0 = Instant::now();
                match rt.warm_all_shards_auto() {
                    Ok(bytes) => {
                        let secs = t0.elapsed().as_secs_f64();
                        let gb_s = if secs > 0.0 {
                            (bytes as f64 / 1e9) / secs
                        } else {
                            0.0
                        };
                        if let Ok(mut guard) = warm_status.lock() {
                            *guard = Some((secs * 1000.0, gb_s));
                        }
                        warm_done.store(true, std::sync::atomic::Ordering::Release);
                        info!(
                            gb = format_args!("{:.2}", bytes as f64 / 1e9),
                            secs = format_args!("{:.2}", secs),
                            gb_s = format_args!("{gb_s:.2}"),
                            "background SSD Engram parallel page-cache warmup complete (auto NVMe / network workers)"
                        );
                    }
                    Err(err) => {
                        warn!(error = %err, "background SSD Engram warmup failed");
                    }
                }
            });
    }

    /// [`engram_lookup_io`] for `b` rows with this engine's policy, filesystem and warmup state.
    pub(in crate::gpu_engine) fn engram_lookup_io(&self, b: usize) -> (bool, bool) {
        engram_lookup_io(
            self.engram_cache_policy,
            self.engram_on_network_fs,
            self.engram_warm_done.load(std::sync::atomic::Ordering::Acquire),
            b,
        )
    }

    /// Returns `true` when `lm_head` + loaded `sm_120a` V8 kernels support fused persistent
    /// Top-K (`K = 1` greedy & `K = 32` stochastic) + GPU softmax/filter + stochastic verify.
    pub(in crate::gpu_engine) fn can_use_fused_nvfp4_lmhead_topk(&self) -> bool {
        self.use_sm120
            && matches!(self.lm_head, DenseWeight::Nvfp4 { .. })
            && self.kernels.supports_gpu_stochastic_verify()
    }

    /// Pillar 3: Preemptible single-step idle warmup called by `run_gpu_worker` between
    /// `job_rx.try_recv()` polls AFTER `/ping -> 200`. Returns `true` if more warmup steps
    /// remain, or `false` once all VRAM tool snapshots, CUDA Graphs, and cuBLASLt plans are warm.
    pub fn prewarm_next_step(&mut self, step: usize) -> bool {
        let plan = prewarm_plan();
        let Some(&task) = plan.get(step) else {
            return false;
        };
        self.run_prewarm_task(task);
        if step + 1 < plan.len() {
            return true;
        }
        let _ = self.reset_request_state();
        false
    }

    /// Runs only the first [`PREFILL_READY_PREWARM_TASKS`] of [`prewarm_plan`] (VRAM tool
    /// states + `cuBLASLt` prefill plans) so serverless Wake-on-Type workers flip `/ping -> 200`
    /// and start absorbing buffered WebSocket prefills ~200-300 ms earlier while decode CUDA
    /// graphs finish capturing in idle gaps via [`Self::prewarm_next_step`].
    pub fn prewarm_prefill_ready(&mut self) -> usize {
        for &task in prewarm_plan().iter().take(PREFILL_READY_PREWARM_TASKS) {
            self.run_prewarm_task(task);
        }
        let _ = self.reset_request_state();
        PREFILL_READY_PREWARM_TASKS
    }

    /// Runs the first [`CRITICAL_PREWARM_TASKS`] of [`prewarm_plan`] (VRAM tool states,
    /// `cuBLASLt` plans, `T > 0` `B = 1` / `B = 4` decode graphs) so the first request does
    /// not pay ~300 ms of lazy setup. Call before reporting ready; the idle loop then resumes
    /// [`Self::prewarm_next_step`] at step `CRITICAL_PREWARM_TASKS`.
    pub fn prewarm_critical(&mut self) -> usize {
        for &task in prewarm_plan().iter().take(CRITICAL_PREWARM_TASKS) {
            self.run_prewarm_task(task);
        }
        let _ = self.reset_request_state();
        CRITICAL_PREWARM_TASKS
    }

    pub(in crate::gpu_engine) fn run_prewarm_task(&mut self, task: PrewarmTask) {
        let _ = self.backend.make_current();
        let supports_fused_topk = self.can_use_fused_nvfp4_lmhead_topk();
        match task {
            PrewarmTask::StateBankUpload => {
                // Step 0: Upload preloaded `.q4state` snapshots into the 512 MiB VRAM bank.
                let snapshots = self
                    .tool_state_bank
                    .as_ref()
                    .map(ToolStateBank::host_cached_snapshots)
                    .unwrap_or_default();
                let mut uploaded = 0usize;
                for (key, state) in snapshots {
                    if !snapshot_weights_match(state.header(), self.weights_fingerprint) {
                        warn!(
                            tool = %key.tool_id,
                            release = %key.release,
                            stored = format_args!("{:#x}", state.header().weights_fingerprint),
                            expected = format_args!("{:#x}", self.weights_fingerprint),
                            "skipping .q4state baked from different weights"
                        );
                        continue;
                    }
                    if state.header().kv_dtype == self.kv_cache_dtype
                        && state.header().prompt_token_len < self.config.max_seq_len
                        && self.ensure_tool_state_in_vram(&key, &state).is_ok()
                    {
                        uploaded += 1;
                    }
                }
                if uploaded > 0 {
                    info!(
                        uploaded,
                        vram_mib = format_args!(
                            "{:.1}",
                            self.vram_tool_lru.used_bytes as f64 / (1024.0 * 1024.0)
                        ),
                        "pre-uploaded baked .q4state snapshots into VRAM bank"
                    );
                }
            }
            PrewarmTask::GreedyGraph(b) => {
                if self.use_cuda_graphs
                    && self.kv_cache_dtype == KvCacheDType::FP8E4M3
                    && self.kernels.supports_fp8_devpos()
                    && (supports_fused_topk || self.kernels.supports_gpu_argmax())
                {
                    for bank in 0..=1 {
                        if self
                            .single_decode_graphs
                            .get(bank, b, DecodeOutputMode::GpuGreedyTop1)
                            .is_none()
                        {
                            match self.capture_single_decode_graph(
                                b,
                                DecodeOutputMode::GpuGreedyTop1,
                                bank,
                            ) {
                                Ok(graph) => {
                                    self.single_decode_graphs.set(
                                        bank,
                                        b,
                                        DecodeOutputMode::GpuGreedyTop1,
                                        graph,
                                    );
                                }
                                Err(err) => {
                                    warn!(
                                        error = %err,
                                        batch_size = b,
                                        bank,
                                        "idle prewarm greedy decode graph capture failed"
                                    );
                                }
                            }
                        }
                        if (b == 4 || b == 8)
                            && self.kernels.has_v35_qsa_fp8_graph_decode()
                            && self.wave3c.qsa.as_ref().is_some_and(|q| q.fp8_cache && q.max_tokens >= 32_768)
                            && self
                                .single_decode_graphs_qsa
                                .get(bank, b, DecodeOutputMode::GpuGreedyTop1)
                                .is_none()
                        {
                            if let Some(q) = self.wave3c.qsa.as_mut() {
                                let _ = q.ensure_mapped(32, false, b);
                            }
                            if let Ok(graph) = self.capture_single_decode_graph_inner(
                                b,
                                DecodeOutputMode::GpuGreedyTop1,
                                bank,
                                false,
                                true,
                            ) {
                                self.single_decode_graphs_qsa.set(
                                    bank,
                                    b,
                                    DecodeOutputMode::GpuGreedyTop1,
                                    graph,
                                );
                            }
                        }
                    }
                }
            }
            PrewarmTask::StochasticGraph(b) => {
                if self.use_cuda_graphs
                    && self.kv_cache_dtype == KvCacheDType::FP8E4M3
                    && self.kernels.supports_fp8_devpos()
                    && supports_fused_topk
                {
                    for bank in 0..=1 {
                        if self
                            .single_decode_graphs
                            .get(bank, b, DecodeOutputMode::GpuStochasticTop32)
                            .is_none()
                        {
                            match self.capture_single_decode_graph(
                                b,
                                DecodeOutputMode::GpuStochasticTop32,
                                bank,
                            ) {
                                Ok(graph) => {
                                    self.single_decode_graphs.set(
                                        bank,
                                        b,
                                        DecodeOutputMode::GpuStochasticTop32,
                                        graph,
                                    );
                                }
                                Err(err) => {
                                    warn!(
                                        error = %err,
                                        batch_size = b,
                                        bank,
                                        "idle prewarm stochastic K=32 decode graph capture failed"
                                    );
                                }
                            }
                        }
                        if (b == 4 || b == 8)
                            && self.kernels.has_v35_qsa_fp8_graph_decode()
                            && self.wave3c.qsa.as_ref().is_some_and(|q| q.fp8_cache && q.max_tokens >= 32_768)
                            && self
                                .single_decode_graphs_qsa
                                .get(bank, b, DecodeOutputMode::GpuStochasticTop32)
                                .is_none()
                        {
                            if let Some(q) = self.wave3c.qsa.as_mut() {
                                let _ = q.ensure_mapped(32, false, b);
                            }
                            if let Ok(graph) = self.capture_single_decode_graph_inner(
                                b,
                                DecodeOutputMode::GpuStochasticTop32,
                                bank,
                                false,
                                true,
                            ) {
                                self.single_decode_graphs_qsa.set(
                                    bank,
                                    b,
                                    DecodeOutputMode::GpuStochasticTop32,
                                    graph,
                                );
                            }
                        }
                    }
                }
            }
            PrewarmTask::MtpGraphs(sync_b) => {
                if self.mtp.is_some()
                    && !self.mtp_draft_graph_failed
                    && can_use_mtp_sync_graph(
                        self.use_cuda_graphs,
                        self.kv_cache_dtype,
                        self.kernels.supports_fp8_devpos(),
                        supports_fused_topk || self.kernels.supports_gpu_argmax(),
                        sync_b,
                    )
                {
                    let slot = sync_b - 1;
                    let draft_steps = self.config.mtp_steps.clamp(1, 4);
                    let has_chained = self.kernels.mtp_advance_ctrl_sm120.is_some();
                    if self.lm_head_shortlist_ids.is_some() {
                        if has_chained {
                            if self
                                .mtp_chained_graphs
                                .get(MtpGraphMode::ShortlistGreedy, draft_steps, sync_b)
                                .is_none()
                                && let Ok(g) = self.capture_mtp_chained_graph(
                                    sync_b,
                                    draft_steps,
                                    MtpGraphMode::ShortlistGreedy,
                                )
                            {
                                self.mtp_chained_graphs.set(
                                    MtpGraphMode::ShortlistGreedy,
                                    draft_steps,
                                    sync_b,
                                    g,
                                );
                            }
                            if supports_fused_topk
                                && self
                                    .mtp_chained_graphs
                                    .get(MtpGraphMode::ShortlistStochastic, draft_steps, sync_b)
                                    .is_none()
                                && let Ok(g) = self.capture_mtp_chained_graph(
                                    sync_b,
                                    draft_steps,
                                    MtpGraphMode::ShortlistStochastic,
                                )
                            {
                                self.mtp_chained_graphs.set(
                                    MtpGraphMode::ShortlistStochastic,
                                    draft_steps,
                                    sync_b,
                                    g,
                                );
                            }
                        } else {
                            if self.mtp_sync_graphs_shortlist[slot].is_none()
                                && let Ok(g) = self.capture_mtp_sync_graph(
                                    sync_b,
                                    MtpGraphMode::ShortlistGreedy,
                                )
                            {
                                self.mtp_sync_graphs_shortlist[slot] = Some(g);
                            }
                            if supports_fused_topk
                                && self.mtp_sync_graphs_shortlist_stoch[slot].is_none()
                                && let Ok(g) = self.capture_mtp_sync_graph(
                                    sync_b,
                                    MtpGraphMode::ShortlistStochastic,
                                )
                            {
                                self.mtp_sync_graphs_shortlist_stoch[slot] = Some(g);
                            }
                        }
                    }
                    if self.mtp_kv_sync_only_graphs[slot].is_none()
                        && let Ok(g) =
                            self.capture_mtp_sync_graph(sync_b, MtpGraphMode::KvSyncOnly)
                    {
                        self.mtp_kv_sync_only_graphs[slot] = Some(g);
                    }
                }
            }
            PrewarmTask::CublasLtPlans => {
                // V8 Upgrade 1: Pre-warm the canonical `cuBLASLt` NVFP4 prefill buckets plus
                // the 2K / 4K prefill chunks across ALL unique `(N, K)` dense shapes (excluding `shared_down_proj`, which
                // bypasses fixed-scale W4A4 so SwiGLU spikes > 65,504 are never clipped).
                if let Some(ref lt) = self.cublaslt_nvfp4 {
                    let x_sc = self.scratch.act_nvfp4_scales.device_ptr();
                    let max_b = self.scratch.max_b as i32;
                    let mut seen_shapes: HashSet<(i32, i32)> = HashSet::new();
                    let mut sample_weights: Vec<&DenseWeight> = Vec::new();
                    macro_rules! push_unique_nvfp4 {
                        ($w:expr) => {
                            if let DenseWeight::Nvfp4 {
                                scales_128x4: Some(_),
                                n,
                                k,
                                ..
                            } = $w
                            {
                                if seen_shapes.insert((*n, *k)) {
                                    sample_weights.push($w);
                                }
                            }
                        };
                    }
                    for layer in &self.layers {
                        match &layer.attn {
                            AttnGpu::Linear(la) => {
                                push_unique_nvfp4!(&la.in_proj_qkv);
                                push_unique_nvfp4!(&la.in_proj_z);
                                push_unique_nvfp4!(&la.out_proj);
                            }
                            AttnGpu::Full(fa) => {
                                push_unique_nvfp4!(&fa.q_proj);
                                push_unique_nvfp4!(&fa.k_proj);
                                push_unique_nvfp4!(&fa.v_proj);
                                push_unique_nvfp4!(&fa.o_proj);
                            }
                        }
                        push_unique_nvfp4!(&layer.attn_hc.down);
                        push_unique_nvfp4!(&layer.attn_hc.up);
                        push_unique_nvfp4!(&layer.mlp_hc.down);
                        push_unique_nvfp4!(&layer.mlp_hc.up);
                        push_unique_nvfp4!(&layer.moe.shared_gate_proj);
                        push_unique_nvfp4!(&layer.moe.shared_up_proj);
                    }
                    push_unique_nvfp4!(&self.final_hc.down);
                    push_unique_nvfp4!(&self.final_hc.up);
                    push_unique_nvfp4!(&self.lm_head);
                    if let Some(ref ple) = self.ple_layer1 {
                        push_unique_nvfp4!(&ple.key_proj);
                        push_unique_nvfp4!(&ple.value_proj);
                    }
                    if let Some(ref mtp) = self.mtp {
                        push_unique_nvfp4!(&mtp.fc_embedding);
                        push_unique_nvfp4!(&mtp.fc_hidden);
                        if let AttnGpu::Full(ref fa) = mtp.layer0.attn {
                            push_unique_nvfp4!(&fa.q_proj);
                            push_unique_nvfp4!(&fa.k_proj);
                            push_unique_nvfp4!(&fa.v_proj);
                            push_unique_nvfp4!(&fa.o_proj);
                        }
                    }
                    for b_bucket in cublaslt_prewarm_buckets(max_b) {
                        for w in &sample_weights {
                            if let DenseWeight::Nvfp4 {
                                scales_128x4: Some(w_swz),
                                n,
                                k,
                                ..
                            } = w
                            {
                                let _ = lt.resolve_plan(
                                    (*n, b_bucket, *k),
                                    w_swz.device_ptr(),
                                    x_sc,
                                );
                            }
                        }
                    }
                }
            }
            PrewarmTask::VitPlans => {
                if let Some(ref vit) = self.vision {
                    // Prewarm a realistic 16x16 (256-patch, 64 merged tokens) ViT FP8 GEMM
                    // shape at boot so the first live multimodal request avoids the ~199 ms
                    // cold cuBLASLt / FP8 plan initialization spike.
                    let dummy_img = crate::qwen4_vision::PreprocessedImage {
                        content_hash: 0,
                        grid_thw: (1, 16, 16),
                        num_patches: 256,
                        num_merged_tokens: 64,
                        patches_f32: vec![0.0f32; 256 * 1536],
                        rope_cos: vec![1.0f32; 256 * 36],
                        rope_sin: vec![0.0f32; 256 * 36],
                    };
                    if let Ok((_dev, _)) =
                        vit.encode_image_refs_to_device(&self.backend, &[&dummy_img])
                    {
                        let _ = self.backend.synchronize();
                    }
                }
            }
            PrewarmTask::ConcurrentBucket(bucket) => {
                if self.use_cuda_graphs
                    && self.concurrent_graphs_env
                    && self.concurrent.as_ref().is_some_and(|c| bucket <= c.scheduler.capacity_slots())
                    && let Some(mut conc) = self.concurrent.take()
                {
                    let stream = self.backend.raw_stream();
                    let pool = &mut conc.pool;
                    let gkey = (bucket, 0usize);
                    if !pool.decode_graphs.contains_key(&gkey)
                        && !pool.graph_failures.is_disabled(&gkey)
                    {
                        use qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
                        let mut ssm_tbl = Vec::with_capacity(CONCURRENT_GDN_LAYERS * MAX_CONCURRENT_SLOTS * 8);
                        let mut conv_tbl = Vec::with_capacity(ssm_tbl.capacity());
                        let d_ssm = pool.dummy_ssm_layer.device_ptr();
                        let d_conv = pool.dummy_conv_layer.device_ptr();
                        for _ in 0..CONCURRENT_GDN_LAYERS {
                            for _ in 0..MAX_CONCURRENT_SLOTS {
                                ssm_tbl.extend_from_slice(&d_ssm.to_le_bytes());
                                conv_tbl.extend_from_slice(&d_conv.to_le_bytes());
                            }
                        }
                        let _ = self.mem_ops.memcpy_htod_async(pool.ssm_ptr_tables.device_ptr(), &ssm_tbl, stream);
                        let _ = self.mem_ops.memcpy_htod_async(pool.conv_ptr_tables.device_ptr(), &conv_tbl, stream);
                        pool.row_slots.clear();
                        let dummy_page_bytes = pool.dummy_kv_page_id.to_le_bytes();
                        for row in 0..bucket {
                            let _ = self.mem_ops.memcpy_htod_async(
                                pool.page_tables.device_ptr() + (row * pool.max_pages_per_seq * 4) as u64,
                                &dummy_page_bytes,
                                stream,
                            );
                        }
                        pool.row_tables.clear();
                        let zeros = vec![0i32; bucket];
                        let ones = vec![1i32; bucket];
                        let _ = self.mem_ops.memcpy_htod_async(self.scratch.token_ids.device_ptr(), i32_slice_as_bytes(&zeros), stream);
                        for dst in [&self.scratch.pos_t, &self.scratch.pos_h, &self.scratch.pos_w] {
                            let _ = self.mem_ops.memcpy_htod_async(dst.device_ptr(), i32_slice_as_bytes(&zeros), stream);
                        }
                        let _ = self.mem_ops.memcpy_htod_async(pool.seq_lens.device_ptr(), i32_slice_as_bytes(&ones), stream);
                        let ple_active = self.ssd_engram.is_some() && self.ple_layer1.is_some();
                        let ple_states: Vec<u64> = if ple_active {
                            vec![pool.dummy_ple_conv.device_ptr(); bucket]
                        } else {
                            Vec::new()
                        };
                        if ple_active {
                            let dummy_hist = [0i32];
                            let histories: Vec<&[i32]> = vec![&dummy_hist[..]; bucket];
                            let _ = self.upload_engram_rows(&histories);
                            if self.kernels.fused_ple_engram_layer1_multi_slot_v14_sm120.is_some() {
                                let ple_bytes: Vec<u8> = ple_states.iter().flat_map(|p| p.to_le_bytes()).collect();
                                let _ = self.mem_ops.memcpy_htod_async(pool.ple_conv_ptrs.device_ptr(), &ple_bytes, stream);
                            }
                        }
                        if self.launch_concurrent_forward(pool, bucket, &ple_states, 0).is_ok() {
                            pool.warmed_buckets.insert(gkey);
                            if self.backend.begin_graph_capture().is_ok() {
                                let cap = self.launch_concurrent_forward(pool, bucket, &ple_states, 0);
                                let graph = self.backend.end_graph_capture();
                                if let (Ok(final_x_fp16), Ok(graph)) = (cap, graph) {
                                    pool.graph_failures.record_success(&gkey);
                                    if let Some(evicted) = lru_touch_decode_graph_key(
                                        &mut pool.decode_graph_lru,
                                        gkey,
                                        MAX_CONCURRENT_DECODE_GRAPHS,
                                    ) {
                                        pool.decode_graphs.remove(&evicted);
                                    }
                                    pool.decode_graphs.insert(
                                        gkey,
                                        ConcurrentDecodeGraph { graph, ple_states, final_x_fp16 },
                                    );
                                } else {
                                    pool.graph_failures.record_failure(gkey);
                                }
                            }
                            let _ = self.backend.synchronize();
                        }
                    }
                    self.concurrent = Some(conc);
                }
            }
        }
    }

    #[inline]
    pub(in crate::gpu_engine) fn ssm_pool_ptr_for_bank(&self, bank: usize) -> u64 {
        let off = if (bank & 1) == 0 {
            self.l2_arena_layout.bank0_offset
        } else {
            self.l2_arena_layout.bank1_offset
        };
        self.ssm_pool_dual.device_ptr() + off as u64
    }

    #[inline]
    pub(in crate::gpu_engine) fn active_ssm_pool_ptr(&self) -> u64 {
        self.ssm_pool_ptr_for_bank(self.active_ssm_bank)
    }

    #[inline]
    pub(in crate::gpu_engine) fn alt_ssm_pool_ptr(&self) -> u64 {
        self.ssm_pool_ptr_for_bank(self.active_ssm_bank ^ 1)
    }

    /// Pressure-only rate-limited (10 s) Engram page-cache trim safe to call from single-stream
    /// decode without double-counting the normal 256-token interval trim.
    /// Also pauses background warmup during ECU Yellow/Red pressure and resets
    /// `engram_warm_done = false` on trim so GPU-direct ATS never faults on evicted pages.
    pub(in crate::gpu_engine) fn maybe_trim_engram_on_pressure(&mut self) -> bool {
        let snap = self.ecu_supervisor.snapshot();
        let ecu_trim = snap.request_page_cache_trim;
        if let Some(ref rt) = self.ssd_engram {
            rt.pause_warmup(!snap.allow_bg_io || ecu_trim);
        }
        let ecu_trim_due = ecu_trim
            && self
                .last_ecu_engram_trim
                .is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(10));
        if ecu_trim_due {
            self.concurrent_engram_tokens_since_trim = 0;
            self.last_ecu_engram_trim = Some(Instant::now());
            self.ecu_telemetry.record_engram_pressure_trim();
            self.engram_warm_done
                .store(false, std::sync::atomic::Ordering::Release);
            if let Some(ref rt) = self.ssd_engram {
                let _ = rt.maybe_trim_page_cache(EngramCachePolicy::TrimHostRss);
            }
            true
        } else {
            false
        }
    }

    /// Trims Linux page cache for Engram shards during continuous batching whenever the
    /// emitted-token interval is reached or the slow ECU supervisor signals memory pressure.
    pub(in crate::gpu_engine) fn maybe_trim_concurrent_engram(&mut self, emitted_tokens: usize) {
        self.concurrent_engram_tokens_since_trim = self
            .concurrent_engram_tokens_since_trim
            .saturating_add(emitted_tokens);
        if self.maybe_trim_engram_on_pressure() {
            return;
        }
        if self.concurrent_engram_tokens_since_trim >= ENGRAM_TRIM_INTERVAL {
            self.concurrent_engram_tokens_since_trim = 0;
            if let Some(ref rt) = self.ssd_engram {
                let _ = rt.maybe_trim_page_cache(self.engram_cache_policy);
            }
        }
    }

    pub(in crate::gpu_engine) fn ensure_single_stream_kv_mapped(&mut self, end_tokens: usize) -> Result<()> {
        if end_tokens == 0 {
            return Ok(());
        }
        let needed_bytes = end_tokens * 512 * self.kv_cache_dtype.bytes_per_element();
        for layer in &mut self.layers {
            if let AttnGpu::Full(fa) = &mut layer.attn {
                fa.k_cache.ensure_mapped(needed_bytes)?;
                fa.v_cache.ensure_mapped(needed_bytes)?;
            }
        }
        if let Some(ref mut mtp) = self.mtp
            && let AttnGpu::Full(fa) = &mut mtp.layer0.attn
        {
            fa.k_cache.ensure_mapped(needed_bytes)?;
            fa.v_cache.ensure_mapped(needed_bytes)?;
        }
        Ok(())
    }

    pub(in crate::gpu_engine) fn reclaim_idle_single_stream_kv(&mut self) {
        if !super::should_reclaim_idle_vmm(
            self.hardware_profile.unified_memory,
            self.total_vram_bytes,
        ) {
            return;
        }
        let floor_bytes = 16_384 * 512 * self.kv_cache_dtype.bytes_per_element();
        let needs_kv_reclaim = self.layers.iter().any(|layer| {
            matches!(
                &layer.attn,
                AttnGpu::Full(fa)
                    if matches!(fa.k_cache, ElasticKvBacking::ElasticVmm(_))
                        && fa.k_cache.bytes() > floor_bytes
            )
        });
        let needs_qsa_reclaim = self.wave3c.qsa.as_ref().is_some_and(|q| {
            q.raw_k
                .first()
                .is_some_and(|b| matches!(b, ElasticKvBacking::ElasticVmm(_)) && b.bytes() > 0)
                || (matches!(q.score, ElasticKvBacking::ElasticVmm(_)) && q.score.bytes() > 0)
        });
        if !needs_kv_reclaim && !needs_qsa_reclaim {
            return;
        }
        let _ = self.backend.synchronize();
        if needs_kv_reclaim {
            for layer in &mut self.layers {
                if let AttnGpu::Full(fa) = &mut layer.attn {
                    let _ = fa.k_cache.reclaim_idle_above(0);
                    let _ = fa.v_cache.reclaim_idle_above(0);
                }
            }
            if let Some(ref mut mtp) = self.mtp
                && let AttnGpu::Full(fa) = &mut mtp.layer0.attn
            {
                let _ = fa.k_cache.reclaim_idle_above(0);
                let _ = fa.v_cache.reclaim_idle_above(0);
            }
        }
        if needs_qsa_reclaim
            && let Some(q) = self.wave3c.qsa.as_mut()
        {
            let _ = q.reclaim_idle();
        }
    }

    pub(in crate::gpu_engine) fn dense_ctx(&self) -> DenseCtx<'_> {
        DenseCtx {
            k: &self.kernels,
            mem_ops: &self.mem_ops,
            cublas: self.cublas.as_ref(),
            cublaslt_nvfp4: self.cublaslt_nvfp4.as_ref(),
            x_bf16_tmp: self.scratch.x_bf16_tmp.device_ptr(),
            act_nvfp4_packed: self.scratch.act_nvfp4_packed.device_ptr(),
            act_nvfp4_packed_bytes: self.scratch.act_nvfp4_packed.bytes(),
            act_nvfp4_scales: self.scratch.act_nvfp4_scales.device_ptr(),
            act_nvfp4_scales_bytes: self.scratch.act_nvfp4_scales.bytes(),
            max_scratch_b: self.scratch.max_b as i32,
            use_sm120: self.use_sm120,
            unified_memory: self.hardware_profile.unified_memory,
            sm_count: self.hardware_profile.sm_count,
            l2_cache_bytes: self.hardware_profile.l2_cache_bytes,
            use_pdl: self.use_pdl,
            stream: self.backend.raw_stream(),
            v13: V13LaunchCtx {
                moe_hist_base: self.moe_hist.as_ref().map_or(0, UmaDeviceOrVmmBuffer::device_ptr),
                expert_major: self.expert_major_scratch.as_ref().map(ExpertMajorScratch::ptrs),
                expert_major_env: self.moe_expert_major_env,
                v15_moe: self.v15_moe,
                v16_moe_bf16_slot: self.v16_moe_bf16_slot,
            },
            v14_mega_fusion: self.v14_mega_fusion,
            tree_alt7: false,
            long_ctx_gqa_decode: false,
            multi_slot: None,
            dflash2_taps_bf16: self.dflash2.as_ref().map_or(0, |d| d.taps.device_ptr()),
            cublaslt_min_b: self.cublaslt_min_b,
            cublaslt_pad_y: self.cublaslt_pad_y.as_ref().map_or(0, DeviceBuffer::device_ptr),
            cublaslt_projs: self.cublaslt_projs,
            v17_tc: self.v17_tc,
            v17_tc_min_b: self.v17_tc_min_b,
            v18_tc: self.v18_tc,
            v18_lmhead_tc: self.v18_lmhead_tc,
            v19: self.v19,
            v19_gdn: self.v19_gdn,
            v20: self.v20,
            v20_attn_tc: self.v20_attn_tc,
            router_done: self.scratch.router_done.device_ptr(),
            hc_low_partials: self.scratch.hc_low_partials.device_ptr(),
            hc_down_done: self.scratch.hc_down_done.device_ptr(),
            v21_hc_fused: self.v21_hc_fused,
            v21_dflash2: self.v21_dflash2,
            v21_dflash2_conv: self.v21_dflash2_conv,
            hc_low_fp16: self.scratch.hc_low_fp16.device_ptr(),
            hc_down_up_done: self.scratch.hc_down_up_done.device_ptr(),
            sm_grid: self.sm_grid,
            w4a4_prefill_min_b: self.wave3c.w4a4_prefill_min_b,
            v27_gdn_tc: self.wave3c.v27_gdn_tc,
            v28: self.wave3c.v28,
            v29: self.wave3c.v29,
            v30: self.wave3c.v30,
            v31_moe_m64: self.wave3c.v31_moe_m64,
            v31_moe_w4a16: self.wave3c.v31_moe_w4a16,
            qsa: None,
            layer_prof: None,
            ple_engram_fp16_ready: self
                .engram_ats_gpu
                .as_ref()
                .is_some_and(|d| d.vram_resident)
                && self
                    .kernels
                    .engram_gather_dequant_dual_f32_fp16_v35_sm120
                    .is_some(),
        }
    }

    /// Launches GPU-resident (VRAM or ATS) Engram/PLE n-gram gather on `stream`, preferring
    /// Fusion 1 (`engram_gather_dequant_dual_f32_fp16_v35_sm120`) to emit both F32 and FP16
    /// rows in a single launch.
    pub(in crate::gpu_engine) fn launch_engram_gpu_gather_on_stream(
        &self,
        desc: &EngramAtsGpuDesc,
        batch: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        let mut p_ngrams = desc.d_ngrams.device_ptr();
        let mut p_shards = desc.d_shard_ptrs.device_ptr();
        let mut p_mults = desc.d_layer_mults.device_ptr();
        let mut p_offs = desc.d_head_offsets.device_ptr();
        let mut p_vocabs = desc.d_head_vocabs.device_ptr();
        let mut p_dst_f32 = self.scratch.ple_engram_in.device_ptr();
        let mut rows_per_shard = desc.rows_per_shard;
        let mut total_rows = desc.total_rows;
        let mut ws = desc.weight_scale;
        let mut b_arg = batch;
        if let Some(dual_fn) = self.kernels.engram_gather_dequant_dual_f32_fp16_v35_sm120.as_ref() {
            let mut p_dst_fp16 = self.scratch.ple_engram_fp16.device_ptr();
            // SAFETY: Arguments match `engram_gather_dequant_dual_f32_fp16_v35_sm120` (11 args).
            unsafe {
                let mut args: [*mut c_void; 11] = [
                    (&mut p_ngrams as *mut u64).cast(),
                    (&mut p_shards as *mut u64).cast(),
                    (&mut p_mults as *mut u64).cast(),
                    (&mut p_offs as *mut u64).cast(),
                    (&mut p_vocabs as *mut u64).cast(),
                    (&mut p_dst_f32 as *mut u64).cast(),
                    (&mut p_dst_fp16 as *mut u64).cast(),
                    (&mut rows_per_shard as *mut u64).cast(),
                    (&mut total_rows as *mut u64).cast(),
                    (&mut ws as *mut f32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                dual_fn.launch((batch as u32, 16, 1), (32, 1, 1), 0, stream, &mut args)?;
            }
            return Ok(());
        }
        let ats_fn = self
            .kernels
            .engram_ats_gather_dequant_fp8_to_f32
            .as_ref()
            .ok_or_else(|| anyhow!("missing engram_ats_gather_dequant_fp8_to_f32"))?;
        // SAFETY: Arguments match `engram_ats_gather_dequant_fp8_to_f32` (10 args).
        unsafe {
            let mut args: [*mut c_void; 10] = [
                (&mut p_ngrams as *mut u64).cast(),
                (&mut p_shards as *mut u64).cast(),
                (&mut p_mults as *mut u64).cast(),
                (&mut p_offs as *mut u64).cast(),
                (&mut p_vocabs as *mut u64).cast(),
                (&mut p_dst_f32 as *mut u64).cast(),
                (&mut rows_per_shard as *mut u64).cast(),
                (&mut total_rows as *mut u64).cast(),
                (&mut ws as *mut f32).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            ats_fn.launch((batch as u32, 16, 1), (32, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    pub(in crate::gpu_engine) fn linear_ckpt_ctx(
        &self,
        layer_idx: usize,
        ssm_bank: usize,
        record_verify: bool,
    ) -> Option<LinearCkptCtx> {
        let lin_idx = (*self.linear_layer_indices.get(layer_idx)?)?;
        let in_bank = ssm_bank & 1;
        if record_verify
            && let Some(ref bank) = self.ckpt_bank
            && self.supports_zero_rollback_ckpts()
        {
            Some(LinearCkptCtx {
                ssm_in_bank: in_bank,
                ssm_out_bank: in_bank ^ 1,
                replay_kv_base: bank.replay_kv_layer_base(lin_idx),
                replay_gb_base: bank.replay_gb_layer_base(lin_idx),
                conv_ckpt_base: bank.conv_layer_base(lin_idx),
                conv_slot_stride_elems: bank.conv_slot_stride_elems(),
                recording_verify: true,
            })
        } else {
            Some(LinearCkptCtx {
                ssm_in_bank: in_bank,
                ssm_out_bank: in_bank,
                replay_kv_base: 0,
                replay_gb_base: 0,
                conv_ckpt_base: 0,
                conv_slot_stride_elems: 0,
                recording_verify: false,
            })
        }
    }

    /// Returns `true` when all 30 linear layers support V9 ping-pong `S_A / S_B` + single-launch
    /// `ReplaySSM` (`gdn_replay_all30_sm120`) zero-checkpoint-write verification!
    pub(in crate::gpu_engine) fn supports_zero_rollback_ckpts(&self) -> bool {
        let has_conv_all_b = (2..=MAX_DECODE_BATCH as i32)
            .all(|b| self.kernels.gdn_in_proj_4way_conv_fn(b).is_some());
        let has_pingpong_replay = self
            .kernels
            .fused_linear_attn_verify_pingpong_sm120_d128
            .is_some()
            && self.kernels.gdn_replay_all30_sm120.is_some();
        let has_ple_splice = self.ple_layer1.is_none()
            || self
                .kernels
                .splice_ple_conv_state_after_reject_gpu
                .is_some();
        if !self.use_sm120
            || self.ckpt_bank.is_none()
            || !has_conv_all_b
            || !has_pingpong_replay
            || !has_ple_splice
            || (self.kernels.gdn_rmsnorm_silu_gate_fp16_d128.is_none()
                && self.kernels.gdn_rmsnorm_silu_gate_d128.is_none())
        {
            return false;
        }
        self.layers.iter().all(|l| match &l.attn {
            AttnGpu::Full(_) => true,
            AttnGpu::Linear(la) => {
                matches!(la.in_proj_qkv, DenseWeight::Nvfp4 { .. })
                    && matches!(la.in_proj_z, DenseWeight::Nvfp4 { .. })
                    && matches!(la.in_proj_a, DenseWeight::Bf16 { .. })
                    && matches!(la.in_proj_b, DenseWeight::Bf16 { .. })
            }
        })
    }

    /// Looks up one SSD Engram row per history (`histories[r]` ends with row `r`'s token) and
    /// leaves them as F32 in `scratch.ple_engram_in` (`[rows, 2048]`), stream-ordered.
    pub(in crate::gpu_engine) fn upload_engram_rows(&mut self, histories: &[&[i32]]) -> Result<()> {
        self.upload_engram_rows_on_stream(histories, self.backend.raw_stream())
    }

    /// [`Self::upload_engram_rows`] on `stream`. Writes only `scratch.ple_engram_fp8` and
    /// `true` when GPU-direct ATS Engram gather can execute safely on the resident OS page
    /// cache without host gather or HtoD staging.
    pub(in crate::gpu_engine) fn can_use_gpu_ats_engram(&self, batch: usize) -> bool {
        let Some(ref desc) = self.engram_ats_gpu else {
            return false;
        };
        let has_kernel = self.kernels.engram_gather_dequant_dual_f32_fp16_v35_sm120.is_some()
            || self.kernels.engram_ats_gather_dequant_fp8_to_f32.is_some();
        if !(batch > 0 && batch <= desc.max_batch && has_kernel) {
            return false;
        }
        if desc.vram_resident {
            return true;
        }
        super::should_use_gpu_ats_engram(
            self.backend.device_properties().uses_host_page_tables,
            self.engram_warm_done
                .load(std::sync::atomic::Ordering::Acquire),
            self.engram_cache_policy,
            self.effective_host_ram_bytes,
        )
    }

    /// `scratch.ple_engram_in`.
    pub(in crate::gpu_engine) fn upload_engram_rows_on_stream(&mut self, histories: &[&[i32]], stream: *mut c_void) -> Result<()> {
        let Some(rt) = self.ssd_engram.clone() else {
            return Ok(());
        };
        if self.can_use_gpu_ats_engram(histories.len()) && self.engram_ats_gpu.is_some() {
            self.host_engram_ngrams.clear();
            self.host_engram_ngrams.reserve(histories.len() * 3);
            for h in histories {
                let k = SsdEngramRuntime::normalized_ngram_triple(h);
                self.host_engram_ngrams.extend_from_slice(&k);
            }
            let raw_ngrams: &[u8] = bytemuck::cast_slice(&self.host_engram_ngrams);
            let has_host_dst = self
                .engram_ats_gpu
                .as_ref()
                .is_some_and(|d| d.d_ngrams.host_slice().is_some());
            if has_host_dst {
                let desc = self.engram_ats_gpu.as_mut().expect("checked is_some");
                let host_dst = desc.d_ngrams.host_mut_slice().expect("checked is_some");
                host_dst[..raw_ngrams.len()].copy_from_slice(raw_ngrams);
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            } else {
                let d_ngrams_ptr = self
                    .engram_ats_gpu
                    .as_ref()
                    .expect("checked is_some")
                    .d_ngrams
                    .device_ptr();
                let need_bytes = raw_ngrams.len();
                if self
                    .engram_ngrams_pinned
                    .as_ref()
                    .is_none_or(|p| p.len() < need_bytes)
                {
                    let cap = need_bytes.max(16_384);
                    self.engram_ngrams_pinned = Some(
                        self.backend
                            .alloc_pinned_host_bytes(cap)
                            .context("alloc pinned engram ngrams staging")?,
                    );
                }
                let pinned = self.engram_ngrams_pinned.as_mut().expect("allocated");
                pinned.as_mut_slice()[..need_bytes].copy_from_slice(raw_ngrams);
                self.mem_ops.memcpy_htod_async(
                    d_ngrams_ptr,
                    &pinned.as_slice()[..need_bytes],
                    stream,
                )?;
            }
            let desc_ref = self.engram_ats_gpu.as_ref().expect("checked is_some");
            self.launch_engram_gpu_gather_on_stream(desc_ref, histories.len() as i32, stream)?;
            return Ok(());
        }
        let needed = histories.len() * HIDDEN_SIZE;
        if let Some(ref deq_fn) = self.kernels.dequant_fp8_engram_to_f32 {
            let use_pinned = self
                .host_engram_fp8_pinned
                .as_ref()
                .is_some_and(|p| p.len() >= needed);
            let out: &mut [u8] = if use_pinned {
                &mut self
                    .host_engram_fp8_pinned
                    .as_mut()
                    .expect("checked above")
                    .as_mut_slice()[..needed]
            } else {
                if self.host_engram_fp8.len() < needed {
                    self.host_engram_fp8.resize(needed, 0);
                }
                &mut self.host_engram_fp8[..needed]
            };
            if let Some(ref mut hot) = self.hot_engram_cache {
                let keys: Vec<[i32; 3]> = histories
                    .iter()
                    .map(|h| normalized_ngram_key_v18(h))
                    .collect();
                let misses = fill_hits_from_hot_engram_cache(hot, &keys, out);
                if !misses.is_empty() {
                    let miss_histories: Vec<&[i32]> =
                        misses.iter().map(|&(t, _)| histories[t]).collect();
                    if !self.engram_warm_done.load(std::sync::atomic::Ordering::Acquire) {
                        let _ = rt.prefetch_for_tokens_with_policy(
                            &miss_histories,
                            EngramCachePolicy::TrimHostRss,
                        );
                    }
                    let mut miss_rows = vec![0u8; misses.len() * HIDDEN_SIZE];
                    let _ = rt.lookup_batch_fp8(&miss_histories, &mut miss_rows);
                    for (i, &(t, key)) in misses.iter().enumerate() {
                        let row = &miss_rows[i * HIDDEN_SIZE..(i + 1) * HIDDEN_SIZE];
                        out[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE].copy_from_slice(row);
                        hot.insert(key, row);
                    }
                }
            } else {
                let _ = rt.lookup_batch_fp8(histories, out);
            }
            if use_pinned {
                let pinned = self
                    .host_engram_fp8_pinned
                    .as_ref()
                    .expect("checked above");
                // SAFETY: Pinned host buffer sized to `scratch.max_b * HIDDEN_SIZE`; stream
                // consumes `ple_engram_fp8` in `dequant_fp8_engram_to_f32` before next reuse.
                unsafe {
                    self.backend.copy_htod_async_on_stream(
                        self.scratch.ple_engram_fp8.device_ptr(),
                        &pinned.as_slice()[..needed],
                        stream,
                    )?;
                }
            } else {
                self.mem_ops.memcpy_htod_async(
                    self.scratch.ple_engram_fp8.device_ptr(),
                    &self.host_engram_fp8[..needed],
                    stream,
                )?;
            }
            let mut p_src = self.scratch.ple_engram_fp8.device_ptr();
            let mut p_dst = self.scratch.ple_engram_in.device_ptr();
            let mut ws = rt.weight_scale();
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
        } else {
            let _ = rt.lookup_batch_f32(histories, &mut self.host_engram[..needed]);
            self.mem_ops.memcpy_htod_async(
                self.scratch.ple_engram_in.device_ptr(),
                f32_slice_as_bytes(&self.host_engram[..needed]),
                stream,
            )?;
        }
        Ok(())
    }
}
