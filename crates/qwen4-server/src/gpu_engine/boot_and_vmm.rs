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
    CudaEvent, ElasticVmmKvPool, GreenContextPartitionPlan, HostNumaVmmBuffer,
    PinnedHostBuffer, UmaDeviceOrVmmBuffer,
};
use qwen4_kernels::{
    CapturedGraph, ComputeBackend, CudaBackend, CudaFunction, DeviceBuffer, encode_fp8_e4m3,
};
use qwen4_weights::flat_image::{
    FlatPackBuffer, drop_file_page_cache, probe_flat_filesystem,
    stream_flat_payload_pipelined,
};
use qwen4_weights::{
    EngramCachePolicy, FlatDType, FlatImageHeader, FlatImageLayout, FlatLoadMode, LoadFilter, SafetensorsIndex, SsdEngramRuntime, WeightsError,
    read_flat_image_header, swizzle_nvfp4_scales_128x4,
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

const EXPERT_ELEMENTS: usize = HIDDEN_SIZE * qwen4_core::MOE_INTERMEDIATE_SIZE;

#[derive(Clone, Copy)]
struct ExpertOffsets {
    u8_off: usize,
    sc_off: usize,
    ts_off: usize,
}

impl ExpertOffsets {
    fn reserve(layout: &mut FlatImageLayout, prefix: &str, projection: &str) -> Self {
        let name = format!("{prefix}.mlp.packed.{projection}");
        let mut reserve = |suffix: &str, width, dtype| {
            let shape = if dtype == FlatDType::F32 { vec![NUM_EXPERTS] } else { vec![NUM_EXPERTS, width] };
            layout.reserve(format!("{name}.{suffix}"), NUM_EXPERTS * width, shape, dtype, 1.0) as usize
        };
        Self {
            u8_off: reserve("u8", EXPERT_ELEMENTS / 2, FlatDType::U8),
            sc_off: reserve("sc", EXPERT_ELEMENTS / 16, FlatDType::Fp8E4M3),
            ts_off: reserve("ts", 4, FlatDType::F32),
        }
    }
}

enum PackTask {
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
    MtpGateUp {
        experts: std::ops::Range<usize>,
        outputs: [ExpertOffsets; 2],
    },
    MtpDown {
        experts: std::ops::Range<usize>,
        output: ExpertOffsets,
    },
}

fn prioritize_pack(tasks: &mut [PackTask]) {
    let largest = tasks.iter().enumerate().filter_map(|(index, task)| match task {
        PackTask::QuantNvfp4 { n, k, .. } | PackTask::QuantFp8 { n, k, .. } => {
            Some((index, n.saturating_mul(*k)))
        }
        _ => None,
    }).max_by_key(|&(_, size)| size);
    if let Some((index, _)) = largest {
        tasks[..=index].rotate_right(1);
    }
}

#[inline]
fn nvfp4_code(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = ((bits >> 28) & 0x08) as u8;
    let a = bits & 0x7fff_ffff;
    let mag = u8::from(a > 0.25f32.to_bits())
        + u8::from(a >= 0.75f32.to_bits())
        + u8::from(a > 1.25f32.to_bits())
        + u8::from(a >= 1.75f32.to_bits())
        + u8::from(a > 2.5f32.to_bits())
        + u8::from(a >= 3.5f32.to_bits())
        + u8::from(a > 5.0f32.to_bits());
    sign | mag
}

fn quantize_bf16_matrix_to_nvfp4(
    raw: &[u8],
    packed: &mut [u8],
    scales: &mut [u8],
    workers: usize,
) -> Result<f32> {
    if !raw.len().is_multiple_of(32) || raw.len() / 4 != packed.len() || raw.len() / 32 != scales.len() {
        bail!("inconsistent BF16 and packed NVFP4 matrix lengths");
    }
    let gmax = bf16_max_abs(raw);
    let ts = if gmax > 0.0 { gmax / (6.0 * 64.0) } else { 1.0 };
    let encode = |src: &[u8], weights: &mut [u8], factors: &mut [u8]| {
        for ((block, codes), scale) in src.as_chunks::<32>().0.iter()
            .zip(weights.as_chunks_mut::<8>().0).zip(factors)
        {
            let bmax = bf16_max_abs(block);
            let raw_sc = if bmax > 0.0 { bmax / (6.0 * ts) } else { 0.0 };
            let sc_byte = encode_fp8_e4m3(raw_sc);
            *scale = sc_byte;
            let eff_sc = qwen4_kernels::decode_fp8_e4m3(sc_byte) * ts;
            let inv = if eff_sc > 0.0 { 1.0 / eff_sc } else { 0.0 };
            for (j, out) in codes.iter_mut().enumerate() {
                let lo = nvfp4_code(bf16_to_f32(block, j * 2) * inv);
                let hi = nvfp4_code(bf16_to_f32(block, j * 2 + 1) * inv);
                *out = lo | (hi << 4);
            }
        }
    };
    if workers <= 1 || scales.len() <= 1 {
        encode(raw, packed, scales);
    } else {
        let groups = scales.len().div_ceil(workers);
        let mut parts = raw.chunks(groups * 32)
            .zip(packed.chunks_mut(groups * 8))
            .zip(scales.chunks_mut(groups));
        if let Some(((first, out), factors)) = parts.next() {
            std::thread::scope(|scope| -> Result<()> {
                for ((src, dst), sc) in parts {
                    std::thread::Builder::new().spawn_scoped(scope, move || encode(src, dst, sc))?;
                }
                encode(first, out, factors);
                Ok(())
            })?;
        }
    }
    Ok(ts)
}

fn pack_workers(first: Option<&PackTask>, cpus: usize) -> (usize, usize) {
    let budget = cpus.clamp(1, 20);
    let lanes = match first {
        Some(PackTask::QuantNvfp4 { n, k, .. }) if n.saturating_mul(*k) >= 64 << 20 => {
            budget.div_ceil(2).min(8)
        }
        _ => 1,
    };
    (budget - (lanes - 1), lanes)
}

struct SourceWeights {
    idx: SafetensorsIndex,
    layout: FlatImageLayout,
    tasks: Vec<PackTask>,
    pos_embed_off: Option<(usize, usize)>,
    prec: DensePrecision,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StartupWeights {
    bytes: usize,
    nvfp4_head: bool,
    bf16: [bool; 3],
}

impl StartupWeights {
    fn from_image(header: Option<&FlatImageHeader>, source: Option<&FlatImageLayout>) -> Option<Self> {
        let (bytes, tensors) = if let Some(header) = header {
            (usize::try_from(header.data_len).ok()?, header.tensors.as_slice())
        } else {
            let layout = source?;
            (layout.padded_data_len(), layout.tensors())
        };
        let nvfp4_head = tensors.iter().find(|t| t.name == "lm_head.weight").is_some_and(|head| {
            head.dtype == FlatDType::Nvfp4Packed && head.shape == [VOCAB_SIZE, HIDDEN_SIZE]
        });
        let bf16 = Bf16Warmup::COLUMNS.map(|n| tensors.iter().any(|t| {
            t.dtype == FlatDType::Bf16
                && t.shape == [n, HIDDEN_SIZE]
                && t.len == (n * HIDDEN_SIZE * 2) as u64
        }));
        Some(Self { bytes, nvfp4_head, bf16 })
    }
}

struct Bf16Warmup {
    shapes: Vec<(i32, i32, i32)>,
    input: usize,
    output: usize,
    bytes: usize,
}

impl Bf16Warmup {
    const COLUMNS: [usize; 3] = [qwen4_core::LINEAR_NUM_VALUE_HEADS, NUM_EXPERTS, QSA_INDEX_QK_DIM];

    fn new(
        profile: &qwen4_core::HardwareProfile,
        image: Option<StartupWeights>,
        chunk: usize,
        sparse: bool,
    ) -> Option<Self> {
        if !is_pro_6000(profile) {
            return None;
        }
        let mut shapes = Vec::new();
        for (n, active) in Self::COLUMNS.into_iter().zip(image?.bf16) {
            if !active || (n == QSA_INDEX_QK_DIM && !sparse) {
                continue;
            }
            for batch in (8..=64).step_by(8).chain([96, 128, 256]).take_while(|&b| b <= chunk) {
                shapes.push((n as i32, batch as i32, HIDDEN_SIZE as i32));
            }
        }
        let columns = shapes.iter().map(|s| s.0 as usize).max()?;
        let rows = shapes.iter().map(|s| s.1 as usize).max()?;
        let input = columns * HIDDEN_SIZE * 2;
        let output = input + rows * HIDDEN_SIZE * 2;
        let bytes = output + columns * rows * 4;
        Some(Self { shapes, input, output, bytes })
    }

    fn run(&self, backend: &CudaBackend, cb: &CublasTensorCore, stream: *mut c_void) -> Result<()> {
        let zero = backend.alloc_device_bytes(self.bytes)?;
        let base = zero.device_ptr();
        let submitted = self.shapes.iter().try_for_each(|&dims| {
            cb.gemm_bf16_f32(base, base + self.input as u64, base + self.output as u64, dims)
        });
        finish_copies(submitted, [backend.synchronize_raw_stream(stream).context("wait for BF16 prewarm")])
    }
}

fn should_pack_mapped(profile: &qwen4_core::HardwareProfile, filesystem: &str) -> bool {
    is_pro_6000(profile) && filesystem == "tmpfs"
}

fn plan_source_weights(
    config: &LiveEngineConfig,
    prec: DensePrecision,
    read_raw: bool,
) -> Result<SourceWeights> {
    let filter = LoadFilter {
        skip_visual: !config.enable_vision,
        skip_mtp: !config.enable_mtp,
        skip_ple_table: !config.enable_ssd_engram,
    };
    let dir = &config.checkpoint_dir;
    let idx = if read_raw && probe_flat_filesystem(dir).mode != FlatLoadMode::Network {
        SafetensorsIndex::open_for_packing(dir, filter)
    } else {
        SafetensorsIndex::open_dir(dir, filter)
    }.context("open safetensors checkpoint directory")?;
    let swizzle_scales = config.swizzle_nvfp4_scales;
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
        let &[n, k, ..] = meta.shape.as_slice() else {
            bail!("dense tensor `{name}` has no matrix dimensions");
        };
        if n == 0 || k == 0 || n.checked_mul(k).is_none_or(|len| len > meta.byte_len / 2) {
            bail!("invalid dense tensor layout for `{name}`");
        }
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
                      with_inject: bool| -> Result<()> {
        reserve_raw(layout, tasks, &format!("{prefix}.hc_norm.weight"))?;
        for side in ["down", "up"] {
            let name = format!("{prefix}.input_mix_weight_{side}.weight");
            reserve_dense(layout, tasks, &name, prec, true)?;
        }
        if with_inject {
            let name = format!("{prefix}.block_inject_weight.weight");
            reserve_dense(layout, tasks, &name, DensePrecision::StockBf16, false)?;
        }
        Ok(())
    };

    let reserve_layer = |layout: &mut FlatImageLayout,
                         tasks: &mut Vec<PackTask>,
                         prefix: &str,
                         layer: Option<usize>| -> Result<()> {
        for block in ["attn", "mlp"] {
            reserve_hc(layout, tasks, &format!("{prefix}.{block}_hyper_connection"), true)?;
        }
        if layer.is_some_and(|l| !(l + 1).is_multiple_of(FULL_ATTENTION_INTERVAL)) {
            for projection in ["in_proj_qkv", "in_proj_z"] {
                let name = format!("{prefix}.linear_attn.{projection}.weight");
                reserve_dense(layout, tasks, &name, prec, true)?;
            }
            for projection in ["in_proj_a", "in_proj_b"] {
                let name = format!("{prefix}.linear_attn.{projection}.weight");
                reserve_dense(layout, tasks, &name, DensePrecision::StockBf16, false)?;
            }
            for name in ["conv1d.weight", "A_log", "dt_bias", "norm.weight"] {
                reserve_raw(layout, tasks, &format!("{prefix}.linear_attn.{name}"))?;
            }
            let name = format!("{prefix}.linear_attn.out_proj.weight");
            reserve_dense(layout, tasks, &name, prec, true)?;
        } else {
            if let Some(l) = layer {
                let indexer = qsa_indexer_tensor_names(l);
                if indexer.iter().all(|(name, _)| idx.contains(name)) {
                    for (i, (name, bytes)) in indexer.iter().enumerate() {
                        let meta = idx.tensor_meta(name).context("missing indexer tensor")?;
                        let shape: &[usize] = if i == 0 {
                            &[QSA_INDEX_QK_DIM, HIDDEN_SIZE]
                        } else {
                            &[QSA_HEAD_DIM]
                        };
                        if meta.dtype != qwen4_core::DType::BF16 || meta.shape != shape || meta.byte_len != *bytes {
                            bail!("unexpected BF16 indexer layout for `{name}`");
                        }
                        reserve_raw(layout, tasks, name)?;
                    }
                }
            }
            for projection in ["q", "k", "v", "o"] {
                let name = format!("{prefix}.self_attn.{projection}_proj.weight");
                reserve_dense(layout, tasks, &name, prec, true)?;
            }
            for head in ["q", "k"] {
                reserve_raw(layout, tasks, &format!("{prefix}.self_attn.{head}_norm.weight"))?;
            }
        }

        let gate = format!("{prefix}.mlp.gate.weight");
        reserve_dense(layout, tasks, &gate, DensePrecision::StockBf16, false)?;
        for projection in ["gate_proj", "up_proj", "down_proj"] {
            let name = format!("{prefix}.mlp.shared_expert.{projection}.weight");
            reserve_dense(layout, tasks, &name, prec, true)?;
        }
        let shared_gate = format!("{prefix}.mlp.shared_expert_gate.weight");
        reserve_dense(layout, tasks, &shared_gate, DensePrecision::StockBf16, false)
    };

    let mut pos_embed_off: Option<(usize, usize)> = None;
    if config.enable_vision {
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

    reserve_raw(
        &mut layout,
        &mut tasks,
        "model.language_model.embed_tokens.weight",
    )?;

    for l in 0..NUM_LAYERS {
        if l == 1 && config.enable_ssd_engram {
            let pfx = "model.language_model.layers.1.ple";
            for name in ["key_proj", "value_proj"] {
                reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.{name}.weight"), prec, true)?;
            }
            for name in ["norm_query", "norm_key", "norm_conv", "conv1d"] {
                reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.{name}.weight"))?;
            }
        }
        let pfx = format!("model.language_model.layers.{l}");
        reserve_layer(&mut layout, &mut tasks, &pfx, Some(l))?;
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let ExpertOffsets { u8_off, sc_off, ts_off } = ExpertOffsets::reserve(&mut layout, &pfx, proj);
            tasks.push(PackTask::PackExperts {
                layer: l,
                proj,
                u8_per_e: EXPERT_ELEMENTS / 2,
                sc_per_e: EXPERT_ELEMENTS / 16,
                u8_off,
                sc_off,
                ts_off,
            });
        }
    }

    reserve_hc(
        &mut layout,
        &mut tasks,
        "model.language_model.hyper_connection_mixer",
        false,
    )?;
    let lm_prec = if config.nvfp4_lm_head {
        DensePrecision::Nvfp4Dense
    } else {
        prec
    };
    reserve_dense(
        &mut layout,
        &mut tasks,
        "lm_head.weight",
        lm_prec,
        config.nvfp4_lm_head,
    )?;

    if config.enable_mtp {
        for input in ["embedding", "hidden"] {
            reserve_raw(&mut layout, &mut tasks, &format!("mtp.pre_fc_norm_{input}.weight"))?;
        }
        for input in ["embedding", "hidden"] {
            let name = format!("mtp.fc_{input}.weight");
            reserve_dense(&mut layout, &mut tasks, &name, prec, true)?;
        }
        reserve_hc(&mut layout, &mut tasks, "mtp.hyper_connection_mixer", false)?;
        let mp = "mtp.layers.0";
        reserve_layer(&mut layout, &mut tasks, mp, None)?;
        let [gate, up, down] = ["gate_proj", "up_proj", "down_proj"]
            .map(|proj| ExpertOffsets::reserve(&mut layout, mp, proj));
        for first in (0..NUM_EXPERTS).step_by(16) {
            let experts = first..(first + 16).min(NUM_EXPERTS);
            tasks.push(PackTask::MtpGateUp { experts: experts.clone(), outputs: [gate, up] });
            tasks.push(PackTask::MtpDown { experts, output: down });
        }
    }

    Ok(SourceWeights { idx, layout, tasks, pos_embed_off, prec })
}

fn source_upload_staging<T>(
    budget: usize,
    bytes: usize,
    allocate: impl FnOnce(usize) -> Result<T>,
) -> Option<T> {
    if budget != SNAPSHOT_BUFFER_BYTES || bytes < budget {
        return None;
    }
    match allocate(budget) {
        Ok(staging) => Some(staging),
        Err(err) => {
            warn!(error = %err, "pinned staging unavailable, using pageable weight uploads");
            None
        }
    }
}

fn stream_pageable_payload(
    payload: &[u8],
    copy: impl Fn(usize, &[u8]) -> Result<()> + Sync,
) -> Result<()> {
    if payload.is_empty() {
        bail!("cannot upload an empty weight image");
    }
    let chunk = payload.len().div_ceil(16);
    std::thread::scope(|scope| {
        let jobs = payload.chunks(chunk).enumerate().map(|(i, part)| {
            let copy = &copy;
            std::thread::Builder::new().spawn_scoped(scope, move || copy(i * chunk, part))
        }).collect::<std::io::Result<Vec<_>>>()?;
        finish_copies(Ok(()), jobs.into_iter().map(|job| finish_load("weight upload", job)))
    })
}

fn pinned_uploader<'a>(
    backend: &'a CudaBackend,
    target: &'a DeviceBuffer,
    workers: usize,
) -> Result<impl Fn(usize, usize, &[u8]) -> Result<()> + Sync + 'a> {
    let streams = (0..workers)
        .map(|_| backend.create_nonblocking_stream())
        .collect::<Result<Vec<_>, _>>()
        .context("create weight copy streams")?;
    Ok(move |worker: usize, offset: usize, bytes: &[u8]| {
        if offset.checked_add(bytes.len()).is_none_or(|end| end > target.bytes()) {
            bail!("weight upload exceeds target allocation");
        }
        let stream = &streams[worker];
        let submitted = unsafe {
            backend.copy_htod_async_on_stream(
                target.device_ptr() + offset as u64, bytes, stream.raw(),
            )
        }.context("submit pinned upload");
        finish_copies(submitted, [stream.synchronize().context("finish pinned upload")])
    })
}

struct PackRegions<'a>(Mutex<BTreeMap<usize, &'a mut [u8]>>);

impl<'a> PackRegions<'a> {
    fn new(backing: &'a mut [u8]) -> Self {
        Self(Mutex::new(BTreeMap::from([(0, backing)])))
    }

    fn take(&self, offset: usize, len: usize) -> Result<&'a mut [u8]> {
        if len == 0 {
            return Ok(&mut []);
        }
        let end = offset.checked_add(len).context("weight offset overflow")?;
        let mut free = self.0.lock().map_err(|_| anyhow!("weight region lock poisoned"))?;
        let (&base, region) = free.range(..=offset).next_back().context("weight region already claimed")?;
        if end - base > region.len() {
            bail!("overlapping or out-of-bounds packed tensor at {offset}..{end}");
        }
        let block = free.remove(&base).context("missing weight region")?;
        let (prefix, tail) = block.split_at_mut(offset - base);
        let (dst, suffix) = tail.split_at_mut(len);
        if !prefix.is_empty() {
            free.insert(base, prefix);
        }
        if !suffix.is_empty() {
            free.insert(end, suffix);
        }
        Ok(dst)
    }

    fn pack_mtp(
        &self,
        raw: &[u8],
        experts: std::ops::Range<usize>,
        outputs: &[ExpertOffsets],
    ) -> Result<()> {
        const BYTES: usize = EXPERT_ELEMENTS * 2;
        const WEIGHTS: usize = EXPERT_ELEMENTS / 2;
        const SCALES: usize = EXPERT_ELEMENTS / 16;
        if !(1..=2).contains(&outputs.len()) || experts.end > NUM_EXPERTS
            || raw.len() < experts.end * outputs.len() * BYTES
        {
            bail!("invalid MTP expert projection lengths");
        }
        for e in experts {
            for (i, dst) in outputs.iter().enumerate() {
                let start = (e * outputs.len() + i) * BYTES;
                let weights = self.take(dst.u8_off + e * WEIGHTS, WEIGHTS)?;
                let scales = self.take(dst.sc_off + e * SCALES, SCALES)?;
                let ts = quantize_bf16_matrix_to_nvfp4(&raw[start..start + BYTES], weights, scales, 1)?;
                self.take(dst.ts_off + e * 4, 4)?.copy_from_slice(&ts.to_le_bytes());
            }
        }
        Ok(())
    }
}

fn fill_packed_weights(idx: &SafetensorsIndex, tasks: &[PackTask], backing: &mut [u8]) -> Result<()> {
    let regions = PackRegions::new(backing);
    let cpus = std::thread::available_parallelism().map_or(16, usize::from);
    let (workers, lanes) = pack_workers(tasks.first(), cpus);
    let num_workers = workers.min(tasks.len());
    let next_idx = std::sync::atomic::AtomicUsize::new(0);

    std::thread::scope(|scope| {
        let mut jobs = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let next = &next_idx;
            let regions = &regions;
            let worker = move || -> Result<()> {
                let mut scratch = Vec::new();
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(task) = tasks.get(index) else {
                        return Ok(());
                    };
                    match task {
                        PackTask::CopyRaw {
                            src_name,
                            dst_off,
                            len,
                        } => {
                            let dst = regions.take(*dst_off, *len)?;
                            idx.read_tensor_into(src_name, dst)?;
                        }
                        PackTask::QuantFp8 {
                            src_name,
                            n,
                            k,
                            w_off,
                            s_off,
                        } => {
                            let raw = idx.packing_bytes(src_name, &mut scratch, 32 << 20)?;
                            let n = *n;
                            let k = *k;
                            let dst_w = regions.take(*w_off, n * k)?;
                            let dst_s = regions.take(*s_off, n * 4)?;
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
                            let raw = idx.packing_bytes(src_name, &mut scratch, 32 << 20)?;
                            let n = *n;
                            let k = *k;
                            let dst_w = regions.take(*w_off, n * (k / 2))?;
                            let dst_s = regions.take(*s_off, n * (k / 16))?;
                            let ts = quantize_bf16_matrix_to_nvfp4(
                                raw, dst_w, dst_s, if index == 0 { lanes } else { 1 },
                            )?;
                            if let Some(swz_off) = *swizzled_s_off {
                                let swz = swizzle_nvfp4_scales_128x4(dst_s, n, k / 16)?;
                                let dst_swz = regions.take(swz_off, swz.len())?;
                                dst_swz.copy_from_slice(&swz);
                            }
                            let dst_ts = regions.take(*ts_off, 4)?;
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
                            let dst_u8 = regions.take(*u8_off, NUM_EXPERTS * *u8_per_e)?;
                            let dst_sc = regions.take(*sc_off, NUM_EXPERTS * *sc_per_e)?;
                            let dst_ts = regions.take(*ts_off, NUM_EXPERTS * 4)?;
                            for (e, ((weight, scale), factor)) in dst_u8.chunks_mut(*u8_per_e)
                                .zip(dst_sc.chunks_mut(*sc_per_e))
                                .zip(dst_ts.as_chunks_mut::<4>().0)
                                .enumerate()
                            {
                                let mut name = format!(
                                    "model.language_model.layers.{layer}.mlp.experts.{e}.{proj}.weight"
                                );
                                idx.read_tensor_into(&name, weight)?;
                                name.push_str("_scale");
                                idx.read_tensor_into(&name, scale)?;
                                name.push_str("_2");
                                idx.read_tensor_into(&name, factor)?;
                            }
                        }
                        PackTask::MtpGateUp { experts, outputs } => regions.pack_mtp(
                            idx.tensor_bytes("mtp.layers.0.mlp.experts.gate_up_proj")?,
                            experts.clone(),
                            outputs,
                        )?,
                        PackTask::MtpDown { experts, output } => regions.pack_mtp(
                            idx.tensor_bytes("mtp.layers.0.mlp.experts.down_proj")?,
                            experts.clone(),
                            std::slice::from_ref(output),
                        )?,
                    }
                }
            };
            jobs.push(std::thread::Builder::new().spawn_scoped(scope, move || {
                worker().inspect_err(|_| next.store(tasks.len(), Ordering::Relaxed))
            })?);
        }
        finish_copies(Ok(()), jobs.into_iter().map(|job| finish_load("weight pack", job)))
    })
}

fn build_device_weights_parallel(
    backend: &Arc<CudaBackend>,
    source: SourceWeights,
    save_cache: Option<&Path>,
    budget: usize,
    reusable_restore: &mut Option<PinnedHostBuffer>,
) -> Result<(DeviceFlatWeights, Option<Vec<u16>>)> {
    let SourceWeights { ref idx, layout, mut tasks, pos_embed_off, prec } = source;
    let data_len = layout.padded_data_len();
    let profile = backend.device_properties().hardware_profile();
    if is_pro_6000(&profile) {
        prioritize_pack(&mut tasks);
    }
    let reserve = Instant::now();
    let in_place = save_cache.filter(|path| {
        should_pack_mapped(&profile, probe_flat_filesystem(path).fs_name)
    });
    let mut stage = match in_place {
        Some(path) => {
            let available = read_proc_mem_available_bytes()
                .into_iter().chain(read_cgroup_v2_available_bytes()).min();
            FlatPackBuffer::mapped(data_len, path, available)
                .with_context(|| format!("preallocate temporary image for {}", path.display()))?
        }
        None => FlatPackBuffer::anonymous(data_len, save_cache).context("alloc 2MiB staging buffer")?,
    };
    let reserve_s = reserve.elapsed().as_secs_f64();
    let backing = stage.payload_mut();
    fill_packed_weights(idx, &tasks, backing)?;

    let mut header = layout
        .build_header_for_payload(prec.as_str(), backing)
        .context("build flat weight image header")?;
    let ts_map: HashMap<String, f32> = header
        .tensors
        .iter()
        .filter_map(|t| {
            t.name.strip_suffix(".nvfp4_ts").map(|base| {
                let off = t.offset as usize;
                let b = &backing[off..off + 4];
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

    let t_save = Instant::now();
    let packed = stage.publish(&header).with_context(|| {
        format!("failed to save .q4bin cache to {:?}", save_cache)
    })?;
    let src_all = packed.as_ref();
    if let Some(cache_path) = save_cache {
        info!(
            cache = %cache_path.display(),
            gb = format_args!("{:.2}", (header.data_offset + header.data_len) as f64 / 1e9),
            reserve_s = format_args!("{reserve_s:.3}"),
            in_place = in_place.is_some(),
            secs = format_args!("{:.3}", t_save.elapsed().as_secs_f64()),
            "saved pre-packed .q4bin cache"
        );
    }
    let pos_embed_u16 = pos_embed_off.map(|(off, len)| extract_pos_embed_u16(&src_all[off..off + len]));

    let dev_buf = backend
        .alloc_device_bytes_raw(data_len)
        .context("alloc GPU-native DeviceBuffer for weights")?;
    if let Some((mut staging, copy)) = source_upload_staging(budget, data_len, |size| {
        Ok((backend.alloc_staging_host_bytes(size)?, pinned_uploader(backend, &dev_buf, BOOT_READERS)?))
    }) {
        let registered = staging.is_registered();
        let started = Instant::now();
        packed.stream(staging.as_mut_slice(), BOOT_READERS, copy)
            .context("upload newly packed GPU weights")?;
        let elapsed = started.elapsed().as_secs_f64();
        if prepare_capture(staging.as_mut_slice(), budget) {
            *reusable_restore = Some(staging);
        }
        info!(
            workers = BOOT_READERS,
            pinned_bytes = budget,
            registered,
            reused_restore = reusable_restore.is_some(),
            transfer_ms = format_args!("{:.2}", elapsed * 1000.0),
            gb_s = format_args!("{:.2}", data_len as f64 / 1e9 / elapsed.max(1e-6)),
            "uploaded newly packed GPU weights"
        );
    } else {
        let dev_ptr = dev_buf.device_ptr();
        stream_pageable_payload(src_all, |offset, part| {
            unsafe { backend.copy_htod_disjoint(dev_ptr, offset, part) }
                .context("parallel HtoD weight upload")
        })?;
    }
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
        if use_elastic
            && let Ok(pool) = backend.alloc_elastic_vmm_kv_pool(total_bytes, min_res, min_res)
        {
            return Ok(ElasticKvBacking::ElasticVmm(pool));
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

fn prepare_vocab(
    tok: &Qwen4Tokenizer,
    cap: usize,
) -> (Vec<i32>, Arc<crate::json_grammar::GrammarVocab>) {
    let shortlist = if cap == super::WIDE_L2_SHORTLIST_MAX_TOKENS {
        tok.build_qwen4_wide_shortlist()
    } else {
        tok.build_english_json_shortlist(cap)
    };
    (shortlist, Arc::new(crate::json_grammar::GrammarVocab::from_tokenizer(tok)))
}

const TRIPLE_BYTES: usize = std::mem::size_of::<[i32; 3]>();

fn write_ngram_triples(histories: &[&[i32]], dst: &mut [u8]) -> Result<usize> {
    let used = histories.len() * TRIPLE_BYTES;
    let dst = dst.get_mut(..used).context("ngram buffer too small")?;
    for (slot, history) in dst.as_chunks_mut::<TRIPLE_BYTES>().0.iter_mut().zip(histories) {
        let triple = SsdEngramRuntime::normalized_ngram_triple(history);
        slot.copy_from_slice(bytemuck::bytes_of(&triple));
    }
    Ok(used)
}

const STARTUP_RESERVE: usize = 32 << 30;

enum PreparedDraft {
    Host(Box<Dflash2HostPayload>),
    Uploaded(Box<LoadedDraft>),
}

struct LoadedDraft {
    gpu: Dflash2Gpu,
    prepare_ms: f64,
    load_ms: f64,
    fp8_cache_hit: bool,
}

impl LoadedDraft {
    fn upload(
        backend: &CudaBackend,
        payload: Dflash2HostPayload,
        max_b: usize,
        overlapped: bool,
    ) -> Result<Self> {
        let started = Instant::now();
        let prepare_ms = payload.prepare_ms;
        let fp8_cache_hit = payload.fp8_cache_hit;
        let event = overlapped.then(|| backend.create_event()).transpose()?;
        let upload = Dflash2Gpu::from_host_payload(
            backend,
            payload,
            max_b,
            parse_dflash2_draft_len_env(std::env::var("QWEN4_DFLASH2_DRAFT_LEN").ok().as_deref()),
        );
        let gpu = finish_copies(upload, event.iter().map(|event| {
            unsafe { event.record_on_raw(std::ptr::null_mut()) }
                .and_then(|_| event.synchronize())
                .context("synchronize DFlash2 upload on the default stream")
        }))?;
        Ok(Self {
            gpu,
            prepare_ms,
            load_ms: started.elapsed().as_secs_f64() * 1000.0,
            fp8_cache_hit,
        })
    }
}

struct GreenPartitions<T> {
    mega_prefill_mixed: Option<T>,
    ladder: Vec<(u32, T)>,
}

impl<T> GreenPartitions<T> {
    fn build(
        sms: u32,
        unified: bool,
        mut allocate: impl FnMut(GreenContextPartitionPlan) -> Option<T>,
    ) -> Self {
        let mut partition = |compute_sms| allocate(GreenContextPartitionPlan {
            compute_sms,
            decode_sms: sms.saturating_sub(compute_sms),
        });
        let mega_prefill_mixed = if sms >= 180 {
            partition(128.min(sms - 60))
        } else if !unified && sms == qwen4_core::RTX5090_SM_COUNT as u32 {
            partition(sms - super::RTX5090_LONG_DECODE_SMS)
        } else {
            None
        };
        let mut ladder = Vec::new();
        if sms >= 180 {
            for requested in super::PRO6000_SM_LADDER_COMPUTE_SMS {
                if let Some(pair) = partition(requested.min(sms - super::PRO6000_MIN_DECODE_SMS)) {
                    ladder.push((requested, pair));
                }
            }
        }
        Self { mega_prefill_mixed, ladder }
    }

    fn prepare(
        sms: u32,
        cancel: &AtomicBool,
        mut allocate: impl FnMut(GreenContextPartitionPlan) -> Option<T>,
    ) -> Option<Self> {
        let mut failed = false;
        let result = Self::build(sms, false, |plan| {
            if failed || cancel.load(Ordering::Acquire) {
                return None;
            }
            let pair = allocate(plan);
            failed = pair.is_none();
            pair
        });
        (!failed && !cancel.load(Ordering::Acquire)).then_some(result)
    }
}

fn draft_upload_width(
    profile: &qwen4_core::HardwareProfile,
    image: Option<StartupWeights>,
    initial_free: usize,
    chunk: usize,
    max_seq_len: usize,
) -> Option<usize> {
    const TABLE_AND_DRAFT_RESERVE: usize = 24 << 30;
    let image = image?;
    if !is_pro_6000(profile)
        || initial_free.checked_sub(image.bytes)? < STARTUP_RESERVE + TABLE_AND_DRAFT_RESERVE
        || chunk > 10_240
        || max_seq_len > 1_048_576
    {
        return None;
    }
    image.nvfp4_head.then(|| cublaslt_nvfp4_bucket_m(chunk.max(MAX_DECODE_BATCH) as i32) as usize)
}

fn should_overlap_ple_upload(
    profile: &qwen4_core::HardwareProfile,
    mode: PleVramMode,
    total_vram: usize,
    free_vram: usize,
    image_bytes: Option<usize>,
    table_bytes: usize,
) -> bool {
    let Some(image_bytes) = image_bytes else {
        return false;
    };
    is_pro_6000(profile)
        && should_use_vram_resident_ple(
            mode,
            total_vram,
            free_vram.saturating_sub(image_bytes.saturating_add(STARTUP_RESERVE)),
            table_bytes,
            profile.unified_memory,
        )
}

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
    _vram_slab: Option<DeviceBuffer>,
}

impl EngramAtsGpuDesc {
    fn bind(
        backend: &CudaBackend,
        layout: qwen4_weights::EngramAtsTableLayout,
        max_batch: usize,
        slab: Option<DeviceBuffer>,
    ) -> Result<Self> {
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
        let d_ngrams = backend.alloc_uma_or_device_bytes(max_batch * TRIPLE_BYTES)?;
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
            vram_resident: slab.is_some(),
            _vram_slab: slab,
        })
    }

    fn new_vram_resident(
        backend: &Arc<CudaBackend>,
        rt: &SsdEngramRuntime,
        max_batch: usize,
        capture_budget: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<(Self, Option<PinnedHostBuffer>)> {
        let mut layout = rt.ats_table_layout();
        let started = Instant::now();
        let readers = if capture_budget == SNAPSHOT_BUFFER_BYTES && rt.shards_on_tmpfs() {
            RAM_READERS
        } else {
            BOOT_READERS
        };
        let plan = rt.shard_upload_plan(FlatLoadMode::Auto, capture_budget, readers)?;
        let total_bytes = plan.data_bytes();
        let vram_slab = backend
            .alloc_device_bytes_vmm_or_raw(total_bytes)
            .with_context(|| format!("alloc contiguous VRAM PLE table ({total_bytes} B)"))?;
        let base_vram_ptr = vram_slab.device_ptr();
        for (ptr, &off) in layout.shard_base_ptrs.iter_mut().zip(plan.shard_offsets()) {
            *ptr = base_vram_ptr + off as u64;
        }
        let mut staging = backend
            .alloc_staging_host_bytes(plan.staging_bytes())
            .context("alloc PLE upload buffers")?;
        let registered = staging.is_registered();
        let copy = pinned_uploader(backend, &vram_slab, plan.workers())?;
        let setup_ms = started.elapsed().as_secs_f64() * 1000.0;
        let transfer = Instant::now();
        plan.stream(staging.as_mut_slice(), |worker, offset, bytes| {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                bail!("cancelled unused Engram upload");
            }
            copy(worker, offset, bytes)
        })
        .context("upload FP8 PLE shards")?;
        let transfer_s = transfer.elapsed().as_secs_f64();
        drop(copy);
        let capture = prepare_capture(staging.as_mut_slice(), capture_budget).then_some(staging);
        let _ = rt.maybe_trim_page_cache(EngramCachePolicy::TrimHostRss);
        info!(
            workers = plan.workers(),
            pinned_bytes = plan.staging_bytes(),
            registered,
            reused_capture = capture.is_some(),
            setup_ms = format_args!("{setup_ms:.2}"),
            transfer_ms = format_args!("{:.2}", transfer_s * 1000.0),
            gb_s = format_args!("{:.2}", total_bytes as f64 / 1e9 / transfer_s.max(1e-6)),
            total_ms = format_args!("{:.2}", started.elapsed().as_secs_f64() * 1000.0),
            "uploaded FP8 PLE shards"
        );

        Ok((Self::bind(backend, layout, max_batch, Some(vram_slab))?, capture))
    }
}

pub(in crate::gpu_engine) enum ElasticKvBacking {
    Device(DeviceBuffer),
    ElasticVmm(ElasticVmmKvPool),
    ArenaSlice { ptr: u64, bytes: usize },
}

impl ElasticKvBacking {
    pub(in crate::gpu_engine) fn device_ptr(&self) -> u64 {
        match self {
            Self::Device(b) => b.device_ptr(),
            Self::ElasticVmm(p) => p.device_ptr(),
            Self::ArenaSlice { ptr, .. } => *ptr,
        }
    }

    pub(in crate::gpu_engine) fn bytes(&self) -> usize {
        match self {
            Self::Device(b) => b.bytes(),
            Self::ElasticVmm(p) => p.mapped_bytes(),
            Self::ArenaSlice { bytes, .. } => *bytes,
        }
    }

    pub(in crate::gpu_engine) fn ensure_mapped(&mut self, needed_bytes: usize) -> Result<usize> {
        match self {
            Self::Device(_) | Self::ArenaSlice { .. } => Ok(0),
            Self::ElasticVmm(p) => Ok(p.ensure_mapped(needed_bytes)?),
        }
    }

    pub(in crate::gpu_engine) fn reclaim_idle_above(&mut self, active_bytes: usize) -> Result<usize> {
        match self {
            Self::Device(_) | Self::ArenaSlice { .. } => Ok(0),
            Self::ElasticVmm(p) => Ok(p.reclaim_idle_above(active_bytes)?),
        }
    }
}

pub(in crate::gpu_engine) struct PagedKvLayer {
    pub(in crate::gpu_engine) k_pages: ElasticKvBacking,
    pub(in crate::gpu_engine) k_scales: ElasticKvBacking,
    pub(in crate::gpu_engine) v_pages: ElasticKvBacking,
    pub(in crate::gpu_engine) v_scales: ElasticKvBacking,
}

pub(in crate::gpu_engine) struct ConcurrentGpuPool {
    pub(in crate::gpu_engine) kv_layers: Vec<PagedKvLayer>,
    pub(in crate::gpu_engine) _kv_arena: Option<DeviceBuffer>,
    pub(in crate::gpu_engine) _kv_scales_arena: Option<DeviceBuffer>,
    pub(in crate::gpu_engine) kv_arena_contiguous: bool,
    pub(in crate::gpu_engine) kv_arena_plane_stride_bytes: usize,
    pub(in crate::gpu_engine) slot_state: ElasticKvBacking,
    pub(in crate::gpu_engine) ssm_ptr_tables: DeviceBuffer,
    pub(in crate::gpu_engine) conv_ptr_tables: DeviceBuffer,
    pub(in crate::gpu_engine) conv_tickets: DeviceBuffer,
    pub(in crate::gpu_engine) page_tables: DeviceBuffer,
    pub(in crate::gpu_engine) seq_lens: DeviceBuffer,
    pub(in crate::gpu_engine) base_seq_lens: DeviceBuffer,
    pub(in crate::gpu_engine) max_pages_per_seq: usize,
    pub(in crate::gpu_engine) row_slots: Vec<(usize, u8)>,
    pub(in crate::gpu_engine) row_tables: Vec<Vec<u32>>,
    pub(in crate::gpu_engine) decode_graphs: HashMap<(usize, usize), ConcurrentDecodeGraph>,
    pub(in crate::gpu_engine) decode_graph_lru: std::collections::VecDeque<(usize, usize)>,
    pub(in crate::gpu_engine) graph_failures: GraphCaptureFailureTracker<(usize, usize)>,
    pub(in crate::gpu_engine) warmed_buckets: HashSet<(usize, usize)>,
    pub(in crate::gpu_engine) ple_conv_ptrs: DeviceBuffer,
    pub(in crate::gpu_engine) topk_readback: PinnedHostBuffer,
    pub(in crate::gpu_engine) step_ctrl_pinned: [PinnedHostBuffer; 2],
    pub(in crate::gpu_engine) step_ctrl_buf_idx: usize,
    pub(in crate::gpu_engine) dummy_ssm_layer: DeviceBuffer,
    pub(in crate::gpu_engine) dummy_conv_layer: DeviceBuffer,
    pub(in crate::gpu_engine) dummy_ple_conv: DeviceBuffer,
    pub(in crate::gpu_engine) dummy_kv_page_id: u32,
    pub(in crate::gpu_engine) spec: Option<ConcurrentSpecPool>,
}

pub(in crate::gpu_engine) struct ConcurrentSpecPool {
    pub(in crate::gpu_engine) spec_slots: usize,
    pub(in crate::gpu_engine) b_max: usize,
    pub(in crate::gpu_engine) dflash2_rings: ElasticKvBacking,
    pub(in crate::gpu_engine) dflash2_coverage: Vec<Dflash2Coverage>,
    pub(in crate::gpu_engine) slot_state_alt: ElasticKvBacking,
    pub(in crate::gpu_engine) ssm_bank: Vec<u8>,
    pub(in crate::gpu_engine) gdn_conv_hist: ElasticKvBacking,
    pub(in crate::gpu_engine) gdn_replay_kv: ElasticKvBacking,
    pub(in crate::gpu_engine) gdn_replay_gb: DeviceBuffer,
    pub(in crate::gpu_engine) gdn_replay_kv_alt: Option<ElasticKvBacking>,
    pub(in crate::gpu_engine) gdn_replay_gb_alt: Option<DeviceBuffer>,
    pub(in crate::gpu_engine) deferred_gdn: DeferredGdnReplayTracker,
    pub(in crate::gpu_engine) ple_conv_hist: DeviceBuffer,
    pub(in crate::gpu_engine) head_done: DeviceBuffer,
    pub(in crate::gpu_engine) dflash2_verify_taps: DeviceBuffer,
    pub(in crate::gpu_engine) blk_h: DeviceBuffer,
    pub(in crate::gpu_engine) blk_res: DeviceBuffer,
    pub(in crate::gpu_engine) blk_norm: DeviceBuffer,
    pub(in crate::gpu_engine) blk_conv: DeviceBuffer,
    pub(in crate::gpu_engine) blk_qkv: DeviceBuffer,
    pub(in crate::gpu_engine) blk_attn_out: DeviceBuffer,
    pub(in crate::gpu_engine) blk_mlp_gu: DeviceBuffer,
    pub(in crate::gpu_engine) blk_mlp_mid: DeviceBuffer,
    pub(in crate::gpu_engine) tail_hidden: DeviceBuffer,
    pub(in crate::gpu_engine) proj_hidden: DeviceBuffer,
    pub(in crate::gpu_engine) dflash2_splitkv_out: DeviceBuffer,
    pub(in crate::gpu_engine) dflash2_splitkv_m: DeviceBuffer,
    pub(in crate::gpu_engine) dflash2_splitkv_l: DeviceBuffer,
    pub(in crate::gpu_engine) d_cand_ids: DeviceBuffer,
    pub(in crate::gpu_engine) d_cand_probs: DeviceBuffer,
    pub(in crate::gpu_engine) d_draft_topk_ids: DeviceBuffer,
    pub(in crate::gpu_engine) d_draft_probs: DeviceBuffer,
    pub(in crate::gpu_engine) multi_slot_logits: Option<DeviceBuffer>,
    pub(in crate::gpu_engine) lmhead_stage1_vals: DeviceBuffer,
    pub(in crate::gpu_engine) lmhead_stage1_ids: DeviceBuffer,
    pub(in crate::gpu_engine) _uma_ctrl_slab: Option<HostNumaVmmBuffer>,
    pub(in crate::gpu_engine) d_slot_ids: UmaMetaSlot,
    pub(in crate::gpu_engine) d_base_pos: UmaMetaSlot,
    pub(in crate::gpu_engine) d_ctx_from: UmaMetaSlot,
    pub(in crate::gpu_engine) d_anchors: UmaMetaSlot,
    pub(in crate::gpu_engine) d_tokens: DeviceBuffer,
    pub(in crate::gpu_engine) d_draft_ids: DeviceBuffer,
    pub(in crate::gpu_engine) d_accepted_ids: DeviceBuffer,
    pub(in crate::gpu_engine) d_num_accepted: DeviceBuffer,
    pub(in crate::gpu_engine) d_slot_draft_lens: DeviceBuffer,
    pub(in crate::gpu_engine) d_sample_f32: UmaMetaSlot,
    pub(in crate::gpu_engine) d_rng_u32: UmaMetaSlot,
    pub(in crate::gpu_engine) d_ssm_live_ptrs: UmaMetaSlot,
    pub(in crate::gpu_engine) d_ssm_alt_ptrs: UmaMetaSlot,
    pub(in crate::gpu_engine) d_prev_replay_kv_ptrs: UmaMetaSlot,
    pub(in crate::gpu_engine) d_prev_replay_gb_ptrs: UmaMetaSlot,
    pub(in crate::gpu_engine) d_out_replay_kv_ptrs: UmaMetaSlot,
    pub(in crate::gpu_engine) d_out_replay_gb_ptrs: UmaMetaSlot,
    pub(in crate::gpu_engine) d_prev_adv: UmaMetaSlot,
    pub(in crate::gpu_engine) d_row_pos: UmaMetaSlot,
    pub(in crate::gpu_engine) d_row_slots: UmaMetaSlot,
    pub(in crate::gpu_engine) d_lens: DeviceBuffer,
    pub(in crate::gpu_engine) rng: Vec<Option<(u64, u32)>>,
    pub(in crate::gpu_engine) slot_spec_trackers: Vec<SlotSpecTracker>,
    pub(in crate::gpu_engine) pinned_readback: PinnedHostBuffer,
    pub(in crate::gpu_engine) ingest_ctrl_pinned: Mutex<(PinnedHostBuffer, usize)>,
    pub(in crate::gpu_engine) shortlist_ids: DeviceBuffer,
    pub(in crate::gpu_engine) d_short_len: DeviceBuffer,
    pub(in crate::gpu_engine) shortlist_appendix: DynamicShortlistAppendix,
    pub(in crate::gpu_engine) verify_attn_splits: usize,
    pub(in crate::gpu_engine) spec_graphs: SpecGraphCache<SpecRoundGraphs>,
    pub(in crate::gpu_engine) draft_graphs: SpecGraphCache<CapturedGraph>,
}

pub(in crate::gpu_engine) struct SpecRoundGraphs {
    pub(in crate::gpu_engine) stages: [Option<CapturedGraph>; CONCURRENT_SPEC_GRAPH_STAGES],
    pub(in crate::gpu_engine) stage2_masked: Option<CapturedGraph>,
    pub(in crate::gpu_engine) stage2_masked_ptr: u64,
    pub(in crate::gpu_engine) hc_after_l0: HcPingPongState,
}

const SPEC_SLOT_GROUP: usize = 8;

fn resident_spec_slots(requested: usize, capacity: usize, grouped: bool) -> usize {
    let slots = requested.min(capacity);
    if grouped {
        slots.next_multiple_of(SPEC_SLOT_GROUP).min(capacity)
    } else {
        slots
    }
}

fn history_bytes(slots: usize, b_max: usize) -> usize {
    let rows = (slots * CONCURRENT_SPEC_MAX_K).min(b_max)
        + slots * (CONCURRENT_SPEC_GDN_CONV_HIST_ROWS - CONCURRENT_SPEC_MAX_K);
    CONCURRENT_GDN_LAYERS * rows * 8192 * 4
}

const REPLAY_KV_LAYER_BYTES: usize = CONCURRENT_SPEC_REPLAY_ROWS * 48 * 128 * 2;

fn replay_kv_bytes(slots: usize) -> usize {
    slots * CONCURRENT_GDN_LAYERS * REPLAY_KV_LAYER_BYTES
}

fn replay_kv_offset(capacity: usize, slot: usize, layer: usize, grouped: bool) -> usize {
    if !grouped {
        return (layer * capacity + slot) * REPLAY_KV_LAYER_BYTES;
    }
    let first = slot / SPEC_SLOT_GROUP * SPEC_SLOT_GROUP;
    let width = SPEC_SLOT_GROUP.min(capacity - first);
    replay_kv_bytes(first) + (layer * width + slot - first) * REPLAY_KV_LAYER_BYTES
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
        let init_spec_slots = SPEC_SLOT_GROUP.min(s);
        let (initial_history, initial_replay) = if elastic_spec && is_pro_6000(&props.hardware_profile()) {
            (history_bytes(init_spec_slots, b), replay_kv_bytes(init_spec_slots))
        } else {
            (lay.gdn_conv_hist, lay.gdn_replay_kv)
        };
        let alloc_elastic_spec = |total_bytes: usize, init_bytes: usize, what: &str| -> Result<ElasticKvBacking> {
            if elastic_spec && total_bytes > init_bytes
                && let Ok(pool) = backend.alloc_elastic_vmm_kv_pool(total_bytes, init_bytes, init_bytes)
            {
                return Ok(ElasticKvBacking::ElasticVmm(pool));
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
            gdn_conv_hist: alloc_elastic_spec(lay.gdn_conv_hist, initial_history, "GDN conv history")?,
            gdn_replay_kv: alloc_elastic_spec(lay.gdn_replay_kv, initial_replay, "GDN replay kv")?,
            gdn_replay_gb: raw(lay.gdn_replay_gb, "GDN replay g/beta")?,
            gdn_replay_kv_alt: alloc_elastic_spec(lay.gdn_replay_kv, initial_replay, "GDN replay kv alt").ok(),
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
            ingest_ctrl_pinned: Mutex::new((
                backend
                    .alloc_pinned_host_bytes((4 * b * 4).max(512))
                    .context("alloc concurrent spec pinned ingest ctrl")?,
                0,
            )),
            shortlist_ids,
            d_short_len: zeroed(4, "shortlist length")?,
            shortlist_appendix: DynamicShortlistAppendix::new(base_shortlist),
            verify_attn_splits: 1,
            spec_graphs: SpecGraphCache::default(),
            draft_graphs: SpecGraphCache::default(),
        })
    }

    pub(in crate::gpu_engine) fn device_bytes(&self) -> usize {
        self.dflash2_rings.bytes()
            + self.slot_state_alt.bytes()
            + self.gdn_conv_hist.bytes()
            + self.gdn_replay_kv.bytes()
            + [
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
            + self.gdn_replay_kv_alt.as_ref().map_or(0, ElasticKvBacking::bytes)
            + self.gdn_replay_gb_alt.as_ref().map_or(0, DeviceBuffer::bytes)
            + [
                &self.d_prev_replay_kv_ptrs,
                &self.d_prev_replay_gb_ptrs,
                &self.d_out_replay_kv_ptrs,
                &self.d_out_replay_gb_ptrs,
                &self.d_prev_adv,
            ]
            .iter()
            .map(|b| b.bytes())
            .sum::<usize>()
    }

    fn resident_slots(&self, requested: usize) -> usize {
        let grouped = matches!(self.gdn_conv_hist, ElasticKvBacking::ElasticVmm(_))
            || matches!(self.gdn_replay_kv, ElasticKvBacking::ElasticVmm(_))
            || matches!(self.gdn_replay_kv_alt, Some(ElasticKvBacking::ElasticVmm(_)));
        resident_spec_slots(requested, self.spec_slots, grouped)
    }

    pub(in crate::gpu_engine) fn ensure_slots_mapped(&mut self, max_slot_exclusive: usize) -> Result<()> {
        let slots = self.resident_slots(max_slot_exclusive);
        if slots == 0 {
            return Ok(());
        }
        self.dflash2_rings
            .ensure_mapped(slots * CONCURRENT_SPEC_RING_BYTES)?;
        self.slot_state_alt
            .ensure_mapped(slots * CONCURRENT_GDN_LAYERS * CONCURRENT_SSM_LAYER_BYTES)?;
        self.gdn_conv_hist.ensure_mapped(history_bytes(slots, self.b_max))?;
        self.gdn_replay_kv.ensure_mapped(replay_kv_bytes(slots))?;
        if let Some(alt) = &mut self.gdn_replay_kv_alt {
            alt.ensure_mapped(replay_kv_bytes(slots))?;
        }
        Ok(())
    }

    pub(in crate::gpu_engine) fn reclaim_idle_slots(&mut self, keep: usize) -> Result<usize> {
        let mut reclaimed = 0usize;
        let keep = self.resident_slots(keep);
        reclaimed += self.gdn_replay_kv.reclaim_idle_above(replay_kv_bytes(keep))?;
        if let Some(alt) = &mut self.gdn_replay_kv_alt {
            reclaimed += alt.reclaim_idle_above(replay_kv_bytes(keep))?;
        }
        reclaimed += self.gdn_conv_hist.reclaim_idle_above(history_bytes(keep, self.b_max))?;
        reclaimed += self.dflash2_rings.reclaim_idle_above(keep * CONCURRENT_SPEC_RING_BYTES)?;
        reclaimed += self.slot_state_alt.reclaim_idle_above(keep * CONCURRENT_GDN_LAYERS * CONCURRENT_SSM_LAYER_BYTES)?;
        Ok(reclaimed)
    }

    pub(in crate::gpu_engine) fn ring_ptr(&self, slot: usize) -> u64 {
        self.dflash2_rings.device_ptr() + (slot * CONCURRENT_SPEC_RING_BYTES) as u64
    }

    pub(in crate::gpu_engine) fn alt_ssm_ptr(&self, slot: usize, lin: usize) -> u64 {
        self.slot_state_alt.device_ptr()
            + ((slot * CONCURRENT_GDN_LAYERS + lin) * CONCURRENT_SSM_LAYER_BYTES) as u64
    }

    pub(in crate::gpu_engine) fn deferred_replay_ready(&self) -> bool {
        self.gdn_replay_kv_alt.is_some() && self.gdn_replay_gb_alt.is_some()
    }

    pub(in crate::gpu_engine) fn replay_kv_slot_ptr(&self, bank: u8, lin: usize, slot: usize) -> u64 {
        let storage = if bank == 1 {
            self.gdn_replay_kv_alt.as_ref().unwrap_or(&self.gdn_replay_kv)
        } else {
            &self.gdn_replay_kv
        };
        let grouped = matches!(storage, ElasticKvBacking::ElasticVmm(_));
        storage.device_ptr() + replay_kv_offset(self.spec_slots, slot, lin, grouped) as u64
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

    pub(in crate::gpu_engine) fn upload_shortlist_appendix(
        &mut self,
        mem_ops: &CudaMemOps,
        stream: *mut c_void,
    ) -> Result<()> {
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
        let min_resident_bytes = super::concurrent_kv_initial_resident_bytes(elastic_kv_layer_bytes);
        let num_full_layers = qwen4_core::NUM_FULL_ATTENTION_LAYERS;
        let scale_plane_bytes = rows * scale_row_bytes;
        let scale_stride_bytes = align_up_256(scale_plane_bytes);
        let kv_scales_arena = backend
            .alloc_device_bytes_raw(num_full_layers * 2 * scale_stride_bytes)
            .context("alloc contiguous paged KV scales arena")?;
        let scales_base = kv_scales_arena.device_ptr();
        let make_scale_slice = |plane_idx: usize| ElasticKvBacking::ArenaSlice {
            ptr: scales_base + (plane_idx * scale_stride_bytes) as u64,
            bytes: scale_plane_bytes,
        };
        let mut kv_arena: Option<DeviceBuffer> = None;
        let mut kv_arena_contiguous = false;
        let mut kv_arena_plane_stride_bytes = 0usize;
        let vmm_layers = if elastic_vmm {
            let mut built = Vec::with_capacity(num_full_layers);
            let mut ok = true;
            for i in 0..num_full_layers {
                let (Ok(k_pool), Ok(v_pool)) = (
                    backend.alloc_elastic_vmm_kv_pool_with_pinned_tail(
                        elastic_kv_layer_bytes,
                        min_resident_bytes,
                        min_resident_bytes,
                    ),
                    backend.alloc_elastic_vmm_kv_pool_with_pinned_tail(
                        elastic_kv_layer_bytes,
                        min_resident_bytes,
                        min_resident_bytes,
                    ),
                ) else {
                    ok = false;
                    break;
                };
                built.push(PagedKvLayer {
                    k_pages: ElasticKvBacking::ElasticVmm(k_pool),
                    k_scales: make_scale_slice(2 * i),
                    v_pages: ElasticKvBacking::ElasticVmm(v_pool),
                    v_scales: make_scale_slice(2 * i + 1),
                });
            }
            if ok { Some(built) } else { None }
        } else {
            None
        };
        let kv_layers = if let Some(layers) = vmm_layers {
            layers
        } else {
            let plane_stride = align_up_256(total_kv_layer_bytes);
            let arena = backend
                .alloc_device_bytes_raw(num_full_layers * 2 * plane_stride)
                .context("alloc contiguous paged KV arena")?;
            let arena_base = arena.device_ptr();
            kv_arena = Some(arena);
            kv_arena_contiguous = true;
            kv_arena_plane_stride_bytes = plane_stride;
            (0..num_full_layers)
                .map(|i| PagedKvLayer {
                    k_pages: ElasticKvBacking::ArenaSlice {
                        ptr: arena_base + (2 * i * plane_stride) as u64,
                        bytes: total_kv_layer_bytes,
                    },
                    k_scales: make_scale_slice(2 * i),
                    v_pages: ElasticKvBacking::ArenaSlice {
                        ptr: arena_base + ((2 * i + 1) * plane_stride) as u64,
                        bytes: total_kv_layer_bytes,
                    },
                    v_scales: make_scale_slice(2 * i + 1),
                })
                .collect()
        };
        if kv_arena_contiguous {
            info!(
                arena_mib = (kv_arena_plane_stride_bytes * num_full_layers * 2) / (1024 * 1024),
                scales_mib = (scale_stride_bytes * num_full_layers * 2) / (1024 * 1024),
                "allocated single contiguous paged KV + scales arena"
            );
        }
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
            _kv_arena: kv_arena,
            _kv_scales_arena: Some(kv_scales_arena),
            kv_arena_contiguous,
            kv_arena_plane_stride_bytes,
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

    pub(in crate::gpu_engine) fn reclaim_idle_slot_states(&mut self, keep: usize) -> Result<usize> {
        let mut reclaimed = self.slot_state.reclaim_idle_above(keep * CONCURRENT_SLOT_STATE_BYTES)?;
        if let Some(ref mut spec) = self.spec {
            reclaimed += spec.reclaim_idle_slots(keep)?;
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

    pub(in crate::gpu_engine) fn slot_ssm_ptr(&self, slot: usize, lin: usize) -> u64 {
        self.slot_base(slot) + (lin * CONCURRENT_SSM_LAYER_BYTES) as u64
    }

    pub(in crate::gpu_engine) fn slot_ssm_bank(&self, slot: usize) -> u8 {
        self.spec
            .as_ref()
            .and_then(|sp| sp.ssm_bank.get(slot).copied())
            .unwrap_or(0)
    }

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

    pub(in crate::gpu_engine) fn gdn_layer(&self, lin: usize) -> MultiSlotLayer<'_> {
        let off = (lin * qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS * 8) as u64;
        MultiSlotLayer::Gdn {
            ssm_ptr_table: self.ssm_ptr_tables.device_ptr() + off,
            conv_ptr_table: self.conv_ptr_tables.device_ptr() + off,
            conv_tickets: self.conv_tickets.device_ptr(),
        }
    }

    pub(in crate::gpu_engine) fn attn_layer(&self, full_idx: usize) -> MultiSlotLayer<'_> {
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

    pub(in crate::gpu_engine) fn attn_layer_v25_decode(&self, full_idx: usize, c: usize, splits: usize) -> MultiSlotLayer<'_> {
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

const BOOT_READERS: usize = SNAPSHOT_BUFFER_BYTES / V9_DMA_RING_SLOT_BYTES;
const RAM_READERS: usize = BOOT_READERS / 2;

fn is_pro_6000(profile: &qwen4_core::HardwareProfile) -> bool {
    profile.sm_count == qwen4_core::RTX_PRO_6000_SM_COUNT
        && profile.target_arch == "sm_120a"
        && !profile.unified_memory
}

#[cfg(any(test, all(target_os = "linux", target_env = "gnu")))]
fn release_loader_pages(
    profile: &qwen4_core::HardwareProfile,
    trim: impl FnOnce(usize) -> i32,
) -> Option<bool> {
    is_pro_6000(profile).then(|| trim(0) != 0)
}

const VISION_PREWARM_PATCHES: usize = 16_384;

fn vision_input_budget(
    profile: &qwen4_core::HardwareProfile,
    enabled: bool,
    bundled: bool,
    host: Option<usize>,
    container: Option<usize>,
) -> Option<usize> {
    if !enabled || !bundled || !is_pro_6000(profile) {
        return None;
    }
    let capacity = crate::qwen4_vision::vit_prewarm_bytes(VISION_PREWARM_PATCHES, true)?;
    let available = host.into_iter().chain(container).min()?;
    let other_buffers = 2 * SNAPSHOT_BUFFER_BYTES + (1 << 30);
    (available.saturating_sub(other_buffers) >= capacity).then_some(capacity)
}

fn reserve_vision_input<T>(
    bytes: Option<usize>,
    allocate: impl FnOnce(usize) -> Result<T>,
) -> Option<T> {
    let bytes = bytes?;
    let start = Instant::now();
    match allocate(bytes) {
        Ok(buffer) => {
            info!(
                bytes,
                pin_ms = format_args!("{:.2}", start.elapsed().as_secs_f64() * 1000.0),
                "reserved vision input during model load"
            );
            Some(buffer)
        }
        Err(err) => {
            warn!(error = %err, "retrying vision input allocation during arena prewarm");
            None
        }
    }
}

fn idle_prewarm_banks(
    profile: &qwen4_core::HardwareProfile,
    task: PrewarmTask,
    step: &mut usize,
    second: &mut bool,
) -> std::ops::Range<usize> {
    let split = is_pro_6000(profile)
        && matches!(task, PrewarmTask::GreedyGraph(_) | PrewarmTask::StochasticGraph(_));
    if split && !*second {
        *second = true;
        return 0..1;
    }
    *step += 1;
    *second = false;
    if split { 1..2 } else { 0..2 }
}

fn capture_staging_bytes(profile: &qwen4_core::HardwareProfile, reserve: bool) -> usize {
    if reserve && is_pro_6000(profile) { SNAPSHOT_BUFFER_BYTES } else { 0 }
}

fn prepare_capture(bytes: &mut [u8], budget: usize) -> bool {
    if budget == 0 || bytes.len() != budget {
        return false;
    }
    bytes.fill(0);
    true
}

fn weight_stream_options(
    profile: &qwen4_core::HardwareProfile,
    bytes: usize,
    mut options: qwen4_weights::FlatStreamOptions,
    resident: bool,
) -> qwen4_weights::FlatStreamOptions {
    options.threads = options.threads.min(V9_DMA_RING_SLOTS);
    if is_pro_6000(profile)
        && bytes >= SNAPSHOT_BUFFER_BYTES
        && options.use_o_direct
        && !options.sequential_read
        && options.chunk_bytes == V9_DMA_RING_SLOT_BYTES
    {
        if resident && options.threads >= BOOT_READERS {
            options.chunk_bytes = SNAPSHOT_BUFFER_BYTES / RAM_READERS;
            options.threads = RAM_READERS;
        } else {
            options.threads = options.threads.min(BOOT_READERS);
        }
    }
    options
}

struct DmaSlot<'a, W> {
    bytes: &'a mut [u8],
    in_flight: &'a AtomicBool,
    wait: W,
}

impl<W> qwen4_weights::flat_image::FlatReadBuffer for DmaSlot<'_, W>
where
    W: Fn() -> Result<(), WeightsError> + Send,
{
    fn try_flat_buffer(&mut self) -> Result<&mut [u8], WeightsError> {
        if self.in_flight.load(Ordering::Acquire) {
            (self.wait)()?;
            self.in_flight.store(false, Ordering::Release);
        }
        Ok(self.bytes)
    }
}

struct PendingCopies<I: Iterator<Item = Result<()>>>(I);

impl<I: Iterator<Item = Result<()>>> PendingCopies<I> {
    fn finish<T>(mut self, result: Result<T>) -> Result<T> {
        finish_copies(result, self.0.by_ref())
    }
}

impl<I: Iterator<Item = Result<()>>> Drop for PendingCopies<I> {
    fn drop(&mut self) {
        let _ = finish_copies(Ok(()), self.0.by_ref());
    }
}

fn finish_copies<T>(
    mut result: Result<T>,
    completions: impl IntoIterator<Item = Result<()>>,
) -> Result<T> {
    for completion in completions {
        if result.is_ok() && let Err(error) = completion {
            result = Err(error);
        }
    }
    result
}

fn finish_load<T>(
    name: &str,
    worker: std::thread::ScopedJoinHandle<'_, Result<T>>,
) -> Result<T> {
    worker.join().map_err(|_| anyhow!("{name} loader thread panicked"))?
}

struct LoadJob<'a, T> {
    name: &'static str,
    cancel: Arc<AtomicBool>,
    worker: Option<std::thread::ScopedJoinHandle<'a, Result<T>>>,
}

impl<'a, T: Send + 'a> LoadJob<'a, T> {
    fn start(
        scope: &'a std::thread::Scope<'a, '_>,
        name: &'static str,
        load: impl FnOnce(&AtomicBool) -> Result<T> + Send + 'a,
    ) -> Result<Self> {
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&cancel);
        let worker = std::thread::Builder::new()
            .spawn_scoped(scope, move || load(&stop))
            .with_context(|| format!("start {name} loader"))?;
        Ok(Self { name, cancel, worker: Some(worker) })
    }

    fn finish(mut self) -> Result<T> {
        let worker = self.worker.take().context("loader was already joined")?;
        finish_load(self.name, worker)
    }
}

impl<T> Drop for LoadJob<'_, T> {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            self.cancel.store(true, Ordering::Release);
            let _ = worker.join();
        }
    }
}

fn launch_engram_metadata<'a>(
    scope: &'a std::thread::Scope<'a, '_>,
    enabled: bool,
    model_dir: &Path,
) -> Result<Option<LoadJob<'a, (SsdEngramRuntime, f64)>>> {
    if !enabled {
        return Ok(None);
    }
    let dir = model_dir.to_path_buf();
    LoadJob::start(scope, "Engram metadata", move |_| {
        let started = Instant::now();
        let rt = SsdEngramRuntime::prepare_from_safetensors_dir(&dir)
            .context("prepare SSD Engram table metadata")?;
        Ok((rt, started.elapsed().as_secs_f64() * 1000.0))
    }).map(Some)
}

fn warm_bf16_plan(
    profile: &qwen4_core::HardwareProfile,
    loaded: bool,
    (n, batch, k): (i32, i32, i32),
) -> bool {
    use qwen4_core::{
        FULL_HEAD_DIM, HC_COUNT, HC_LOWRANK, LINEAR_KEY_HEAD_DIM, LINEAR_NUM_KEY_HEADS,
        LINEAR_NUM_VALUE_HEADS, LINEAR_VALUE_HEAD_DIM, NUM_ATTENTION_HEADS, NUM_KV_HEADS,
    };
    const LINEAR_V: usize = LINEAR_NUM_VALUE_HEADS * LINEAR_VALUE_HEAD_DIM;
    const LINEAR_QKV: usize = 2 * LINEAR_NUM_KEY_HEADS * LINEAR_KEY_HEAD_DIM + LINEAR_V;
    const FULL_Q: usize = 2 * NUM_ATTENTION_HEADS * FULL_HEAD_DIM;
    const FULL_KV: usize = NUM_KV_HEADS * FULL_HEAD_DIM;
    should_use_v34_bf16_hc_prefill(is_pro_6000(profile), batch, loaded)
        && ((k == HIDDEN_SIZE as i32
            && [LINEAR_QKV, LINEAR_V, FULL_Q, FULL_KV].contains(&(n as usize)))
            || (n == (HC_COUNT * HIDDEN_SIZE) as i32 && k == HC_LOWRANK as i32))
}

struct MatmulWeights<'a> {
    layers: &'a [LayerGpu],
    final_hc: &'a HcWeightsGpu,
    lm_head: &'a DenseWeight,
    ple_layer1: Option<&'a PleLayer1Gpu>,
    mtp: Option<&'a MtpGpu>,
}

impl MatmulWeights<'_> {
    fn for_each_plan(
        self,
        max_b: i32,
        x_sc: u64,
        mut resolve: impl FnMut((i32, i32, i32), u64, u64),
    ) {
        let mut seen_shapes = HashSet::new();
        let mut samples = Vec::new();
        macro_rules! push_unique_nvfp4 {
            ($w:expr) => {
                if let DenseWeight::Nvfp4 {
                    scales_128x4: Some(scales), n, k, ..
                } = $w
                    && seen_shapes.insert((*n, *k))
                {
                    samples.push((*n, *k, scales.device_ptr()));
                }
            };
        }
        for layer in self.layers {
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
        if let Some(ple) = self.ple_layer1 {
            push_unique_nvfp4!(&ple.key_proj);
            push_unique_nvfp4!(&ple.value_proj);
        }
        if let Some(mtp) = self.mtp {
            push_unique_nvfp4!(&mtp.fc_embedding);
            push_unique_nvfp4!(&mtp.fc_hidden);
            if let AttnGpu::Full(ref fa) = mtp.layer0.attn {
                push_unique_nvfp4!(&fa.q_proj);
                push_unique_nvfp4!(&fa.k_proj);
                push_unique_nvfp4!(&fa.v_proj);
                push_unique_nvfp4!(&fa.o_proj);
            }
        }
        for batch in cublaslt_prewarm_buckets(max_b) {
            for &(n, k, scales) in &samples {
                resolve((n, batch, k), scales, x_sc);
            }
        }
    }

    fn prepare(
        self,
        lt: &CublasLtNvfp4,
        scratch: &ScratchGpu,
        profile: &qwen4_core::HardwareProfile,
        bf16_prefill: bool,
    ) {
        let scales = scratch.act_nvfp4_scales.device_ptr();
        self.for_each_plan(scratch.max_b as i32, scales, |dims, w, x| {
            let _ = lt.resolve_plan(dims, w, x);
            if warm_bf16_plan(profile, bf16_prefill, dims) {
                let _ = lt.resolve_plan_bf16(dims, w, x);
            }
        });
    }
}

enum VisionBinding<T, F> {
    Ready(T),
    DuringPlans(F),
}

impl<T, F: FnOnce() -> Result<T>> VisionBinding<T, F> {
    fn schedule(overlap: bool, bind: F) -> Result<Self> {
        if overlap {
            Ok(Self::DuringPlans(bind))
        } else {
            bind().map(Self::Ready)
        }
    }

    fn finish(self) -> Result<T> {
        match self {
            Self::Ready(vision) => Ok(vision),
            Self::DuringPlans(bind) => bind(),
        }
    }
}

fn with_plan_warmup<T>(
    warm: Option<impl FnOnce() -> Result<()> + Send>,
    upload: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let Some(warm) = warm else {
        return upload();
    };
    std::thread::scope(|scope| {
        let worker = scope.spawn(warm);
        let result = upload();
        let wait = Instant::now();
        if let Err(error) = finish_load("cuBLASLt plans", worker) {
            warn!(%error, "deferred cuBLASLt plans to the regular prewarm stage");
        }
        info!(
            plan_wait_ms = format_args!("{:.2}", wait.elapsed().as_secs_f64() * 1000.0),
            "joined cuBLASLt prewarm"
        );
        result
    })
}

impl LiveQwen4Engine {
    pub fn load(config: LiveEngineConfig) -> Result<Self> {
        std::thread::scope(|scope| Self::load_in_scope(config, scope))
    }

    fn load_in_scope<'scope>(
        mut config: LiveEngineConfig,
        launch: &'scope std::thread::Scope<'scope, '_>,
    ) -> Result<Self> {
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
        let enable_ssd_engram = config.enable_ssd_engram;
        let eng_metadata = launch_engram_metadata(launch, enable_ssd_engram, &config.checkpoint_dir)?;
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
        let (initial_free_vram, total_vram_bytes) = mem_ops.mem_get_info()?;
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

        let checkpoint_dir = config.checkpoint_dir.clone();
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

        let reserve_buffers = !hardware_profile.unified_memory
            && total_vram_bytes >= 80 * 1024 * 1024 * 1024;
        let capture_budget = capture_staging_bytes(&hardware_profile, reserve_buffers);
        let ple_vram_mode = PleVramMode::from_env();
        let has_gpu_gather = kernels.engram_gather_dequant_dual_f32_fp16_v35_sm120.is_some();
        let planned = if pre_header.is_none() && is_pro_6000(&hardware_profile) {
            Some((Instant::now(), plan_source_weights(&config, prec, true)?))
        } else {
            None
        };
        let image = StartupWeights::from_image(
            pre_header.as_ref(), planned.as_ref().map(|(_, source)| &source.layout),
        );
        let wave3c_knobs = Wave3cKnobs::from_lookup(|key| std::env::var(key).ok());
        let bf16_warmup = Bf16Warmup::new(
            &hardware_profile,
            image,
            max_prefill_chunk,
            wave3c_knobs.qsa_sparse && use_sm120 && kv_cache_dtype == KvCacheDType::FP8E4M3
                && kernels.has_v35_qsa_fp8_graph_decode(),
        );
        let overlap_image = image
            .filter(|_| has_gpu_gather && props.vmm_supported && config.max_seq_len <= 1_048_576
                && max_prefill_chunk <= 10_240)
            .map(|image| image.bytes);
        let ple_backend = Arc::clone(&backend);
        let ple_profile = hardware_profile.clone();
        let eng_handle =
            LoadJob::start(launch, "SSD Engram", move |cancel| -> Result<_> {
                let Some(eng_metadata) = eng_metadata else {
                    return Ok((None, 0.0, None));
                };
                let wait = Instant::now();
                let (rt, ms) = eng_metadata.finish()?;
                if cancel.load(Ordering::Acquire) {
                    bail!("cancelled unused Engram upload");
                }
                let rt = rt.with_deferred_cache_policy(engram_policy);
                info!(
                    gb = format_args!("{:.2}", rt.total_table_bytes() as f64 / 1e9),
                    shards = rt.shards().len(),
                    policy = ?engram_policy,
                    metadata_wait_ms = format_args!("{:.2}", wait.elapsed().as_secs_f64() * 1000.0),
                    ms = format_args!("{ms:.1}"),
                    "opened SSD Engram runtime"
                );
                let early_ple = if should_overlap_ple_upload(
                    &ple_profile,
                    ple_vram_mode,
                    total_vram_bytes,
                    initial_free_vram,
                    overlap_image,
                    rt.total_table_bytes(),
                ) {
                    match EngramAtsGpuDesc::new_vram_resident(
                        &ple_backend, &rt, max_prefill_chunk, capture_budget, Some(cancel),
                    ) {
                        Ok(desc) => Some(desc),
                        Err(err) if cancel.load(Ordering::Acquire) => return Err(err),
                        Err(err) => {
                            warn!(error = %err, "early PLE upload failed, retrying after model load");
                            None
                        }
                    }
                } else {
                    None
                };
                Ok((Some(Arc::new(rt)), ms, early_ple))
            })?;

        let early_draft_width = draft_upload_width(
            &hardware_profile,
            image,
            initial_free_vram,
            max_prefill_chunk,
            config.max_seq_len,
        );
        let total_sms = hardware_profile.sm_count as u32;
        let enable_green = (total_sms >= 120 || (hardware_profile.unified_memory && total_sms == 48))
            && parse_default_off_env(std::env::var("QWEN4_DUAL_STREAM_GREEN_CTX").ok().as_deref());
        let vision_budget = vision_input_budget(
            &hardware_profile,
            config.enable_vision,
            config.enable_vision && pre_header.as_ref().is_some_and(flat_header_has_vision),
            read_proc_mem_available_bytes(),
            read_cgroup_v2_available_bytes(),
        );
        let mut early_partitions = None;
        let mut reusable_restore = None;
        let (
            (tokenizer, shortlist_ids_host, grammar_vocab, tokenizer_ms),
            (tool_state_bank, state_bank_preload_ms),
            (cublas, cublaslt_pre, cublas_init_ms, vision_input),
            draft_pre,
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
            let draft_backend = Arc::clone(&backend);
            let dflash2_handle =
                LoadJob::start(scope, "DFlash2", move |cancel| -> Result<Option<PreparedDraft>> {
                    let Some(dir) = dflash2_pre_dir else {
                        return Ok(None);
                    };
                    let payload = Dflash2HostPayload::prepare(
                        &dir,
                        dflash2_want_fp8,
                        dflash2_fp8_cache,
                        early_draft_width.is_some(),
                    )
                    .with_context(|| format!("prepare DFlash2 drafter from {}", dir.display()))?;
                    if cancel.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    let Some(width) = early_draft_width else {
                        return Ok(Some(PreparedDraft::Host(Box::new(payload))));
                    };
                    match LoadedDraft::upload(&draft_backend, payload, width, true) {
                        Ok(draft) => Ok(Some(PreparedDraft::Uploaded(Box::new(draft)))),
                        Err(err) => {
                            warn!(error = %err, "retrying DFlash2 upload after model load");
                            Ok(None)
                        }
                    }
                })?;
            let tok_dir = checkpoint_dir.clone();
            let shortlist_cap = super::resolve_shortlist_max_tokens(
                hardware_profile.unified_memory,
                hardware_profile.l2_cache_bytes,
            );
            let tok_handle =
                LoadJob::start(scope, "tokenizer", move |_| -> Result<_> {
                    let t_tok = Instant::now();
                    let tok = Arc::new(
                        Qwen4Tokenizer::from_dir(&tok_dir)
                            .context("load Qwen4Tokenizer from checkpoint_dir")?,
                    );
                    let (shortlist, grammar) = prepare_vocab(&tok, shortlist_cap);
                    let ms = t_tok.elapsed().as_secs_f64() * 1000.0;
                    info!(
                        shortlist_len = shortlist.len(),
                        ms = format_args!("{ms:.1}"),
                        grammar_tokens = grammar.vocab_size,
                        "loaded Qwen4Tokenizer, grammar and L2 draft shortlist"
                    );
                    Ok((tok, shortlist, grammar, ms))
                })?;

            let bank_handle = LoadJob::start(scope, "ToolStateBank", move |_| -> Result<_> {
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
            })?;

            let partitions = &mut early_partitions;
            let cublas_backend = Arc::clone(&backend);
            let cublas_handle = LoadJob::start(
                scope,
                "cuBLAS",
                move |cancel| -> Result<_> {
                    let t_cb = Instant::now();
                    if cublas_backend.make_current().is_err() {
                        return Ok((None, None, t_cb.elapsed().as_secs_f64() * 1000.0, None));
                    }
                    let stream = cublas_backend.raw_stream();
                    let cb = CublasTensorCore::new(stream);
                    let lt = if want_cublaslt_eager {
                        CublasLtNvfp4::new(&cublas_backend)
                    } else {
                        None
                    };
                    if let (Some(cb), Some(plan)) = (cb.as_ref(), bf16_warmup)
                        && !cancel.load(Ordering::Acquire)
                    {
                        let start = Instant::now();
                        match plan.run(&cublas_backend, cb, stream) {
                            Ok(()) => info!(
                                matrices = plan.shapes.len(),
                                bytes = plan.bytes,
                                bf16_ms = format_args!("{:.2}", start.elapsed().as_secs_f64() * 1000.0),
                                "prewarmed BF16 cuBLAS kernels during weight load"
                            ),
                            Err(err) => warn!(error = %err, "BF16 cuBLAS prewarm unavailable"),
                        }
                    }
                    let init_ms = t_cb.elapsed().as_secs_f64() * 1000.0;
                    let input = reserve_vision_input(
                        vision_budget.filter(|_| !cancel.load(Ordering::Acquire)),
                        |bytes| Ok(cublas_backend.alloc_staging_host_bytes(bytes)?),
                    );
                    if enable_green && early_draft_width.is_some() {
                        let start = Instant::now();
                        *partitions = GreenPartitions::prepare(total_sms, cancel, |plan| {
                            cublas_backend.create_green_context_pair(plan).ok()
                        });
                        info!(
                            ready = partitions.is_some(),
                            partition_ms = format_args!("{:.2}", start.elapsed().as_secs_f64() * 1000.0),
                            "prepared Green Context partitions during weight load"
                        );
                    }
                    Ok((cb, lt, init_ms, input))
                },
            )?;

            let t_load = planned.as_ref().map_or_else(Instant::now, |(start, _)| *start);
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

                let data_len = header.data_len as usize;
                let stream_opts = weight_stream_options(
                    &hardware_profile,
                    data_len,
                    resolved.flat_stream_options
                        .with_unified_memory(hardware_profile.unified_memory)
                        .resolve_for_path(cache_path),
                    probe_flat_filesystem(cache_path).fs_name == "tmpfs",
                );
                let dma_streams = [
                    backend
                        .create_nonblocking_stream()
                        .context("create DMA non-blocking stream 0")?,
                    backend
                        .create_nonblocking_stream()
                        .context("create DMA non-blocking stream 1")?,
                ];
                let (slot_stride, ring_slots) =
                    super::v9_pinned_dma_ring_plan(data_len, &stream_opts);
                let pin = Instant::now();
                let mut ring_buf = backend
                    .alloc_staging_host_bytes(slot_stride * ring_slots)
                    .with_context(|| {
                        format!(
                            "alloc {}B single pinned DMA ring ({ring_slots}x{}B)",
                            slot_stride * ring_slots,
                            slot_stride
                        )
                    })?;
                let pin_ms = pin.elapsed().as_secs_f64() * 1000.0;
                let registered = ring_buf.is_registered();
                let ring_base = ring_buf.as_ptr() as usize;
                let mut slot_events: Vec<CudaEvent> = Vec::with_capacity(ring_slots);
                let mut slot_in_flight = Vec::with_capacity(ring_slots);
                for _ in 0..ring_slots {
                    slot_events.push(backend.create_event().context("create DMA ring CudaEvent")?);
                    slot_in_flight.push(AtomicBool::new(false));
                }
                let mut slots = ring_buf.as_mut_slice().chunks_exact_mut(slot_stride).enumerate();

                let pending = PendingCopies(dma_streams.iter().map(|stream| {
                    stream.synchronize().context("synchronize .q4bin dual copy-engine DMA stream")
                }));
                let stats = stream_flat_payload_pipelined(
                    cache_path,
                    &header,
                    stream_opts,
                    |chunk_bytes| {
                        let (slot_idx, bytes) = slots.next().and_then(|(index, slot)| {
                            slot.get_mut(..chunk_bytes).map(|bytes| (index, bytes))
                        }).ok_or_else(|| WeightsError::InvalidFlatImage(format!(
                            "pinned DMA ring overflow ({ring_slots} slots of {slot_stride}, chunk {chunk_bytes})"
                        )))?;
                        let event = &slot_events[slot_idx];
                        Ok(DmaSlot {
                            bytes,
                            in_flight: &slot_in_flight[slot_idx],
                            wait: move || event.synchronize().map_err(|err| {
                                WeightsError::InvalidFlatImage(format!(
                                    "DMA completion failed for slot {slot_idx}: {err}"
                                ))
                            }),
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
                });
                let stats = pending.finish(stats)?;
                if prepare_capture(ring_buf.as_mut_slice(), capture_budget) {
                    reusable_restore = Some(ring_buf);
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
                    reused_restore = reusable_restore.is_some(),
                    staging_bytes = slot_stride * ring_slots,
                    registered,
                    pin_ms = format_args!("{pin_ms:.2}"),
                    ring_slots,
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
                let source = match planned {
                    Some((_, prepared)) => prepared,
                    None => plan_source_weights(&config, prec, false)?,
                };
                let (img, pos_u16) = build_device_weights_parallel(
                    &backend, source, config.cache_image.as_deref(), capture_budget, &mut reusable_restore,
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

            let tok_res = tok_handle.finish()?;
            let bank_res = bank_handle.finish()?;
            let cublas_res = cublas_handle.finish()?;
            let dflash2_res = dflash2_handle.finish()?;
            Ok((tok_res, bank_res, cublas_res, dflash2_res, flat_tuple))
        })?;

        let overlap_vision = config.enable_vision
            && is_pro_6000(&hardware_profile)
            && cublaslt_pre.is_some()
            && draft_pre.is_some()
            && bundled_pos_embed_u16.is_some();
        let vision_bind = VisionBinding::schedule(overlap_vision, || {
            if !config.enable_vision {
                return Ok((None, 0.0));
            }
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
                    v9_bf16_kernels = v.using_v9_pure_bf16_kernels(),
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
                    v9_bf16_kernels = v.using_v9_pure_bf16_kernels(),
                    "loaded Qwen3-VL VisionEncoderGpu from checkpoint safetensors"
                );
                v
            };
            let started = Instant::now();
            let overlapped = vision_input.is_some();
            if let Err(err) = vit.prewarm_scratch_arena_with_input(
                &backend, VISION_PREWARM_PATCHES, vision_input,
            ) {
                warn!(error = %err, "ViT persistent scratch arena prewarm skipped");
            } else if is_pro_6000(&hardware_profile) {
                info!(
                    overlapped,
                    arena_ms = format_args!("{:.2}", started.elapsed().as_secs_f64() * 1000.0),
                    "prepared persistent vision scratch"
                );
            }
            Ok((Some(vit), t_vis.elapsed().as_secs_f64() * 1000.0))
        })?;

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

        let (_, ssm_bank_bytes) =
            v10_ssm_dual_bank_span(0, num_linear_layers, GDN_SSM_STATE_BYTES);
        let l2_arena_mode = L2ArenaPackMode::from_env();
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
                AttnGpu::Full(Box::new(FullAttnGpu {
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
                }))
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
                AttnGpu::Linear(Box::new(LinearAttnGpu {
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
                }))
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

        if l2_arena_layout.mode.packs_shared_experts()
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
            warn!(
                payload_mib = format_args!(
                    "{:.2}",
                    l2_arena_layout.payload_bytes as f64 / (1024.0 * 1024.0)
                ),
                "ssm-hot-routed L2 arena runtime staging is not wired; skipping unused arena allocation"
            );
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
                    attn: AttnGpu::Full(Box::new(mtp_fa)),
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
        let mut v29 = V29Switches::resolve(
            |key| std::env::var(key).ok(),
            kernels.v29_loaded(),
            use_sm120,
            kernels.fused_hc_up_mix_nvfp4_wide_v33_sm120.is_some(),
        );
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
            && kernels.has_v35_qsa_fp8_graph_decode()
            && let Some(weights) =
                load_qsa_indexer_weights(&flat_img, &config.checkpoint_dir, &backend)?
        {
            let max_tokens =
                qsa_max_tokens(wave3c_knobs.qsa_max_seq_len, max_seq_len, total_vram_bytes);
            let qsa = alloc_qsa_gpu(
                &backend,
                weights,
                max_tokens,
                max_prefill_chunk,
                hardware_profile.sm_count,
                total_vram_bytes,
                kernels.qsa_raw_ring,
            )?;
            let cache_bytes = if kernels.qsa_raw_ring {
                qsa_indexer_cache_bytes_fp8_chunked(qsa.max_tokens, max_prefill_chunk, 1)
            } else {
                qsa_indexer_cache_bytes_fp8(qsa.max_tokens, 1)
            };
            info!(
                max_tokens = qsa.max_tokens,
                cache_mib = cache_bytes / (1024 * 1024),
                raw_ring = kernels.qsa_raw_ring,
                raw_format = "bf16",
                pooled_format = "fp8",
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
                kernels.has_v34_moe_m16(),
                use_sm120,
                hardware_profile.unified_memory,
            ),
            v31_moe_m64: use_sm120
                && kernels.has_v34_tma_moe()
                && parse_default_on_env(std::env::var("QWEN4_V31_MOE_M64").ok().as_deref()),
            v31_moe_w4a16: false,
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
        let engram_on_network_fs = enable_ssd_engram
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
        let session_ram_budget = if hardware_profile.unified_memory {
            super::DEFAULT_SESSION_CHECKPOINT_RAM_BYTES
        } else {
            1024 * 1024 * 1024
        };
        let session_cache_dir =
            std::env::var_os("QWEN4_SESSION_CACHE_DIR").map(std::path::PathBuf::from);
        let persist_session_cache = session_cache_dir.is_some();
        let session_caches = EngineSessionCaches::new_with_persistence(
            qwen4_cache::ttl_session_cache::CheckpointStoreConfig {
                ram_budget_bytes: session_ram_budget,
                ssd_dir: session_cache_dir,
                max_ttl: qwen4_cache::ttl_session_cache::DEFAULT_MAX_TTL,
            },
            super::DEFAULT_VISION_CACHE_RAM_BYTES,
            weights_fingerprint,
            persist_session_cache,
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

        let warm_plans = cublaslt_nvfp4.as_ref()
            .filter(|_| is_pro_6000(&hardware_profile) && draft_pre.is_some())
            .map(|lt| || -> Result<()> {
                backend.make_current()?;
                let started = Instant::now();
                MatmulWeights {
                    layers: &layers,
                    final_hc: &final_hc,
                    lm_head: &lm_head,
                    ple_layer1: ple_layer1.as_ref(),
                    mtp: mtp.as_ref(),
                }
                .prepare(lt, &scratch, &hardware_profile, kernels.has_v34_bf16_hc_prefill());
                info!(
                    plans_ms = format_args!("{:.2}", started.elapsed().as_secs_f64() * 1000.0),
                    "prepared cuBLASLt plans during final model setup"
                );
                Ok(())
            });
        let ((vision, vision_bind_ms), dflash2, dflash2_load_ms, dflash2_prepare_ms, dflash2_fp8_cache_hit) =
            with_plan_warmup(warm_plans, || {
                let vision = vision_bind.finish()?;
                let mut dflash2_load_ms = 0.0;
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
                            let overlapped = matches!(draft_pre, Some(PreparedDraft::Uploaded(_)));
                            let loaded = match draft_pre {
                                Some(PreparedDraft::Uploaded(uploaded)) => *uploaded,
                                pending => {
                                    let payload = match pending {
                                        Some(PreparedDraft::Host(host)) => *host,
                                        _ => Dflash2HostPayload::prepare(
                                            dir,
                                            dflash2_want_fp8,
                                            dflash2_fp8_cache,
                                            false,
                                        )
                                        .with_context(|| format!("prepare DFlash2 drafter from {}", dir.display()))?,
                                    };
                                    LoadedDraft::upload(&backend, payload, scratch.max_b, false)
                                        .with_context(|| format!("upload DFlash2 drafter from {}", dir.display()))?
                                }
                            };
                            let d = loaded.gpu;
                            if d.max_tap_b != scratch.max_b.max(DFLASH2_BLOCK_SIZE) {
                                bail!("DFlash2 tap capacity differs from the active prefill scratch width");
                            }
                            dflash2_prepare_ms = loaded.prepare_ms;
                            dflash2_fp8_cache_hit = loaded.fp8_cache_hit;
                            dflash2_load_ms = loaded.load_ms;
                            info!(
                                dir = %dir.display(),
                                weights_mib = d.layout.total_bytes / (1024 * 1024),
                                draft_len = d.draft_len,
                                fp8 = d.fp8.is_some(),
                                prepare_ms = format_args!("{dflash2_prepare_ms:.1}"),
                                load_ms = format_args!("{dflash2_load_ms:.1}"),
                                fp8_cache_hit = dflash2_fp8_cache_hit,
                                overlapped,
                                "loaded DFlash2 drafter"
                            );
                            Some(d)
                        }
                    }
                };
                Ok((vision, dflash2, dflash2_load_ms, dflash2_prepare_ms, dflash2_fp8_cache_hit))
            })?;
        let cublaslt_min_b =
            parse_cublaslt_min_b_env(std::env::var("QWEN4_CUBLASLT_MIN_B").ok().as_deref());
        let cublaslt_pad_y = if cublaslt_nvfp4.is_some() {
            Some(backend.alloc_device_bytes_raw(CUBLASLT_PAD_Y_BYTES)?)
        } else {
            None
        };

        let table_wait = Instant::now();
        let (ssd_engram, engram_open_ms, early_ple) = eng_handle.finish()?;
        let table_wait_ms = table_wait.elapsed().as_secs_f64() * 1000.0;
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
            total_boot_ms: 0.0,
            use_pdl,
            pin_ssm_l2_mb,
            using_v9_pure_bf16_vit: vision
                .as_ref()
                .is_some_and(VisionEncoderGpu::using_v9_pure_bf16_kernels),
            v10_kernels_loaded: V10KernelsLoaded {
                small_n_b2: false,
                lmhead_topk_b2: kernels.gemv_nvfp4_lmhead_topk_b2_sm120.is_some(),
                mtp_fc_add_hc_b1: kernels.fused_mtp_fc_add_hc_b1_sm120.is_some(),
                moe_tc_prefill: false,
                gdn_wy_prefill: kernels.wy_prep.is_some()
                    && kernels.gdn_prefill_wy_chunk64_recur_out_sm120.is_some(),
                full_attn_tc_prefill: kernels
                    .full_attn_flash_fp8_tc_prefill_d256_sm120
                    .is_some(),
                ple_2d_prefill: kernels.ple_engram_layer1_prep_gate_prefill_sm120.is_some()
                    && kernels.ple_engram_layer1_prefill_2d_sm120.is_some()
                    && kernels.ple_engram_layer1_update_conv_sm120.is_some(),
            },
            v11_kernels_loaded: V11KernelsLoaded {
                small_n_b4: false,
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
        let mut reusable_capture = None;
        let engram_ats_gpu = if let Some(ref rt) = ssd_engram {
            let overlapped = early_ple.is_some();
            let already_reserved = if overlapped { rt.total_table_bytes() } else { 0 };
            let free_vram_now = mem_ops.mem_get_info()
                .map_or(0, |(free, _)| free.saturating_add(already_reserved));
            let use_vram = has_gpu_gather
                && should_use_vram_resident_ple(
                    ple_vram_mode,
                    total_vram_bytes,
                    free_vram_now,
                    rt.total_table_bytes(),
                    hardware_profile.unified_memory,
                );
            let early_ple = early_ple.filter(|_| use_vram);
            if use_vram {
                match early_ple.map_or_else(
                    || EngramAtsGpuDesc::new_vram_resident(&backend, rt, max_prefill_chunk, capture_budget, None), Ok,
                ) {
                    Ok((desc, capture)) => {
                        reusable_capture = capture;
                        info!(
                            overlapped,
                            table_wait_ms = format_args!("{table_wait_ms:.2}"),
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
                match EngramAtsGpuDesc::bind(&backend, rt.ats_table_layout(), max_prefill_chunk, None) {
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
        let ple_vram_resident = engram_ats_gpu.as_ref().is_some_and(|d| d.vram_resident);
        let host_engram_fp8_pinned = if ple_vram_resident {
            None
        } else {
            backend
                .alloc_pinned_host_bytes(scratch.max_b * HIDDEN_SIZE)
                .ok()
        };
        let dual_stream_green_ctx = if enable_green {
            let is_gb10 = unified_memory && total_sms == 48;
            let split = |decode_sms| GreenContextPartitionPlan {
                decode_sms,
                compute_sms: total_sms.saturating_sub(decode_sms),
            };
            let (light_plan, heavy_plan) = if is_gb10 {
                (split(16), split(8))
            } else if total_sms >= 180 {
                let heavy = std::env::var("QWEN4_PRO6000_HEAVY_DECODE_SMS")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
                    .filter(|&d| d >= 48 && d <= total_sms - 48)
                    .unwrap_or(64);
                (split(total_sms - 56), split(heavy))
            } else {
                (split(128.min(total_sms - 32)), split(96.min(total_sms - 64)))
            };
            let GreenPartitions { mega_prefill_mixed, ladder } = early_partitions.unwrap_or_else(|| {
                GreenPartitions::build(total_sms, unified_memory, |plan| {
                    backend.create_green_context_pair(plan).ok()
                })
            });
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
                    let weights_ptr = flat_img.buf.device_ptr();
                    let streaming_bytes = if hardware_profile.unified_memory {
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
                    for (_, pair) in &ladder {
                        let _ = backend.set_raw_stream_l2_streaming(
                            pair.compute_stream_raw(),
                            weights_ptr,
                            128 * 1024 * 1024,
                        );
                    }
                    let ladder_summary: Vec<String> = ladder
                        .iter()
                        .map(|(req, pair)| {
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
                        ladder: ladder.into_iter()
                            .map(|(req, pair)| (req, pair, GreenCtxDecodeGraphCache::new()))
                            .collect(),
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
        let reserve_buffer = || {
            reserve_buffers.then(|| backend.alloc_staging_host_bytes(SNAPSHOT_BUFFER_BYTES).ok()).flatten()
        };
        let restore_pinned_buf = reusable_restore.or_else(reserve_buffer);
        let capture_pinned_pool = reusable_capture.or_else(reserve_buffer).into_iter().collect();
        let greedy_id_readback_enabled = super::should_use_id_only_greedy_readback(
            &hardware_profile,
            std::env::var("QWEN4_ID_ONLY_GREEDY_READBACK").ok().as_deref(),
            cfg!(feature = "pro6000-v51"),
        );
        let engram_ngrams_pinned = engram_ats_gpu.as_ref()
            .filter(|desc| desc.vram_resident && !desc.d_ngrams.is_host_numa_vmm())
            .and_then(|desc| backend.alloc_pinned_host_bytes(desc.max_batch * TRIPLE_BYTES).ok());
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
            recent_prefix_prompts: Vec::with_capacity(4),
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
            restore_pinned_buf: restore_pinned_buf.map(Arc::new),
            decode_step_pinned: None,
            engram_ngrams_pinned,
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
            pinned_reaper: super::PinnedDropReaper::spawn(),
            active_l2_pin: super::DynamicL2PinPlan::Unpin,
            run_scoped: session_caches.run_scoped_handles(),
            grammar_vocab,
            d_vocab_mask: None,
            tokenizer,
            host_engram: if ple_vram_resident {
                Vec::new()
            } else {
                vec![0.0f32; scratch.max_b * HIDDEN_SIZE]
            },
            host_engram_fp8: if ple_vram_resident {
                Vec::new()
            } else {
                vec![0u8; scratch.max_b * HIDDEN_SIZE]
            },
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
            greedy_id_readback_enabled,
            weights_fingerprint,
            dflash2,
            cublaslt_min_b,
            cublaslt_pad_y,
            v15_moe: parse_default_on_env(std::env::var("QWEN4_V15_MOE").ok().as_deref()),
            dflash2_sync_mtp: wave6b.dflash2_sync_mtp,
            dflash2_shortlist: wave6b.dflash2_shortlist,
            cublaslt_projs: wave6b.cublaslt_projs,
            v17_tc: wave7b.v17_tc,
            adaptive_b: wave7b.adaptive_b,
            engram_on_network_fs,
            v17_tc_min_b: wave8b.v17_tc_min_b,
            v18_tc: wave8b.v18_tc,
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
        engine.apply_boot_l2_pin();
        engine.sync_live_shm_l2_and_publish();
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        {
            let trim = Instant::now();
            if let Some(released) = release_loader_pages(&engine.hardware_profile, |pad| unsafe {
                libc::malloc_trim(pad)
            }) {
                info!(released, trim_ms = format_args!("{:.2}", trim.elapsed().as_secs_f64() * 1000.0),
                    "returned unused loader heap pages");
            }
        }
        engine.boot_stats.total_boot_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        info!(
            gpu = %engine.backend.device_properties().name,
            arch = %engine.hardware_profile.target_arch,
            sms = engine.hardware_profile.sm_count,
            l2_mib = engine.hardware_profile.l2_cache_bytes / (1024 * 1024),
            pin_ssm_l2 = resolved.pin_ssm_in_l2,
            kv_dtype = ?kv_cache_dtype,
            max_prefill_chunk,
            cuda_graphs = resolved.use_cuda_graphs,
            total_secs = format_args!("{:.2}", engine.boot_stats.total_boot_ms / 1000.0),
            precision = prec.as_str(),
            max_seq_len,
            vision = engine.vision.is_some(),
            ssd_engram = engine.ssd_engram.is_some(),
            mtp = engine.mtp.is_some(),
            mtp_steps = if engine.mtp.is_some() { engine.config.mtp_steps } else { 0 },
            shortlist_tokens = engine.shortlist_ids_host.len(),
            cublas_bf16 = engine.cublas.is_some(),
            cublaslt_nvfp4 = engine.cublaslt_nvfp4.is_some(),
            "LiveQwen4Engine ready"
        );
        Ok(engine)
    }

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

    pub(in crate::gpu_engine) fn engram_lookup_io(&self, b: usize) -> (bool, bool) {
        engram_lookup_io(
            self.engram_cache_policy,
            self.engram_on_network_fs,
            self.engram_warm_done.load(std::sync::atomic::Ordering::Acquire),
            b,
        )
    }

    pub(in crate::gpu_engine) fn can_use_fused_nvfp4_lmhead_topk(&self) -> bool {
        self.use_sm120
            && matches!(self.lm_head, DenseWeight::Nvfp4 { .. })
            && self.kernels.supports_gpu_stochastic_verify()
    }

    pub fn prewarm_next_step(&mut self, mut step: usize) -> bool {
        let mut second = false;
        loop {
            let more = self.prewarm_idle_step(&mut step, &mut second);
            if !second {
                return more;
            }
        }
    }

    pub(crate) fn prewarm_idle_step(&mut self, step: &mut usize, second: &mut bool) -> bool {
        let plan = prewarm_plan();
        let Some(&task) = plan.get(*step) else {
            return false;
        };
        let banks = idle_prewarm_banks(&self.hardware_profile, task, step, second);
        self.run_prewarm_task(task, banks);
        if *step < plan.len() {
            return true;
        }
        let _ = self.reset_request_state();
        false
    }

    pub fn prewarm_prefill_ready(&mut self) -> usize {
        for &task in prewarm_plan().iter().take(PREFILL_READY_PREWARM_TASKS) {
            let started = Instant::now();
            self.run_prewarm_task(task, 0..2);
            if is_pro_6000(&self.hardware_profile) {
                info!(
                    ?task,
                    prewarm_ms = format_args!("{:.2}", started.elapsed().as_secs_f64() * 1000.0),
                    "completed startup prewarm"
                );
            }
        }
        let _ = self.reset_request_state();
        PREFILL_READY_PREWARM_TASKS
    }

    fn run_prewarm_task(&mut self, task: PrewarmTask, banks: std::ops::Range<usize>) {
        let _ = self.backend.make_current();
        let supports_fused_topk = self.can_use_fused_nvfp4_lmhead_topk();
        match task {
            PrewarmTask::StateBankUpload => {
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
            PrewarmTask::QsaGraphs => {
                if self.use_cuda_graphs
                    && self.kv_cache_dtype == KvCacheDType::FP8E4M3
                    && self.kernels.supports_fp8_devpos()
                    && self.kernels.has_v35_qsa_fp8_graph_decode()
                    && self
                        .wave3c
                        .qsa
                        .as_ref()
                        .is_some_and(|q| q.max_tokens >= 32_768)
                {
                    let modes = [
                        DecodeOutputMode::GpuGreedyTop1,
                        DecodeOutputMode::GpuStochasticTop32,
                    ];
                    for b in 1..=MAX_DECODE_BATCH {
                        for mode in modes {
                            let mode_ok = match mode {
                                DecodeOutputMode::GpuGreedyTop1 => {
                                    supports_fused_topk || self.kernels.supports_gpu_argmax()
                                }
                                DecodeOutputMode::GpuStochasticTop32 => supports_fused_topk,
                                DecodeOutputMode::LogitsOnly => false,
                            };
                            if !mode_ok {
                                continue;
                            }
                            for bank in 0..=1 {
                                if self
                                    .single_decode_graphs_qsa
                                    .get(bank, b, mode)
                                    .is_none()
                                {
                                    if let Some(q) = self.wave3c.qsa.as_mut() {
                                        let _ = q.ensure_mapped(32, false, b);
                                    }
                                    match self.capture_single_decode_graph_inner(
                                        b, mode, bank, false, true,
                                    ) {
                                        Ok(graph) => {
                                            self.single_decode_graphs_qsa
                                                .set(bank, b, mode, graph);
                                        }
                                        Err(err) => {
                                            warn!(
                                                error = %err,
                                                batch_size = b,
                                                bank,
                                                out_mode = ?mode,
                                                "QSA decode graph prewarm capture failed"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            PrewarmTask::GreedyGraph(b) => {
                if self.use_cuda_graphs
                    && self.kv_cache_dtype == KvCacheDType::FP8E4M3
                    && self.kernels.supports_fp8_devpos()
                    && (supports_fused_topk || self.kernels.supports_gpu_argmax())
                {
                    for bank in banks {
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
                            && self.wave3c.qsa.as_ref().is_some_and(|q| q.max_tokens >= 32_768)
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
                    for bank in banks {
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
                            && self.wave3c.qsa.as_ref().is_some_and(|q| q.max_tokens >= 32_768)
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
                if let Some(ref lt) = self.cublaslt_nvfp4 {
                    MatmulWeights {
                        layers: &self.layers,
                        final_hc: &self.final_hc,
                        lm_head: &self.lm_head,
                        ple_layer1: self.ple_layer1.as_ref(),
                        mtp: self.mtp.as_ref(),
                    }
                    .prepare(
                        lt,
                        &self.scratch,
                        &self.hardware_profile,
                        self.kernels.has_v34_bf16_hc_prefill(),
                    );
                }
            }
            PrewarmTask::VitPlans => {
                if let Some(ref vit) = self.vision {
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

    pub(in crate::gpu_engine) fn ensure_prompt_vmm_mapped(&mut self, prompt_len: usize) -> Result<()> {
        if prompt_len == 0
            || super::should_reclaim_idle_vmm(
                self.hardware_profile.unified_memory,
                self.total_vram_bytes,
            )
        {
            return Ok(());
        }
        self.ensure_single_stream_kv_mapped(prompt_len)?;
        if let Some(q) = self.wave3c.qsa.as_mut() {
            q.ensure_key_caches_mapped(prompt_len)?;
        }
        Ok(())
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
            q.reclaim_idle();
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
            v19: self.v19,
            v20: self.v20,
            v20_attn_tc: self.v20_attn_tc,
            router_done: self.scratch.router_done.device_ptr(),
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
        let dual_fn = self
            .kernels
            .engram_gather_dequant_dual_f32_fp16_v35_sm120
            .as_ref()
            .ok_or_else(|| anyhow!("missing engram_gather_dequant_dual_f32_fp16_v35_sm120"))?;
        let mut p_dst_fp16 = self.scratch.ple_engram_fp16.device_ptr();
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

    pub(in crate::gpu_engine) fn supports_zero_rollback_ckpts(&self) -> bool {
        let has_conv_all_b = self.kernels.fused_gdn_in_proj_4way_conv_b2_sm120.is_some()
            && self.kernels.fused_gdn_in_proj_4way_conv_b4_sm120.is_some()
            && self.kernels.fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120.is_some();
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
            || (self.kernels.gdn_gate_f16.is_none()
                && self.kernels.gdn_gate_f32.is_none())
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

    pub(in crate::gpu_engine) fn upload_engram_rows(&mut self, histories: &[&[i32]]) -> Result<()> {
        self.upload_engram_rows_on_stream(histories, self.backend.raw_stream())
    }

    pub(in crate::gpu_engine) fn can_use_gpu_ats_engram(&self, batch: usize) -> bool {
        let Some(ref desc) = self.engram_ats_gpu else {
            return false;
        };
        let has_kernel = self.kernels.engram_gather_dequant_dual_f32_fp16_v35_sm120.is_some();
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

    pub(in crate::gpu_engine) fn upload_engram_rows_on_stream(&mut self, histories: &[&[i32]], stream: *mut c_void) -> Result<()> {
        let Some(rt) = self.ssd_engram.as_ref() else {
            return Ok(());
        };
        if self.can_use_gpu_ats_engram(histories.len())
            && let Some(desc) = self.engram_ats_gpu.as_mut()
        {
            if let Some(dst) = desc.d_ngrams.host_mut_slice() {
                write_ngram_triples(histories, dst)?;
                std::sync::atomic::fence(Ordering::Release);
            } else {
                let need_bytes = histories.len() * TRIPLE_BYTES;
                if self.engram_ngrams_pinned.as_ref().is_none_or(|p| p.len() < need_bytes) {
                    self.engram_ngrams_pinned = Some(
                        self.backend
                            .alloc_pinned_host_bytes(need_bytes.max(16_384))
                            .context("alloc pinned engram ngrams staging")?,
                    );
                }
                let pinned = self.engram_ngrams_pinned.as_mut().context("missing ngram buffer")?;
                let used = write_ngram_triples(histories, pinned.as_mut_slice())?;
                self.mem_ops.memcpy_htod_async(
                    desc.d_ngrams.device_ptr(),
                    &pinned.as_slice()[..used],
                    stream,
                )?;
            }
            let desc = self.engram_ats_gpu.as_ref().context("missing Engram table")?;
            self.launch_engram_gpu_gather_on_stream(desc, histories.len() as i32, stream)?;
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

#[cfg(test)]
mod upload_tests {
    use super::{PleVramMode, should_overlap_ple_upload};
    use qwen4_core::HardwareProfile;

    #[test]
    fn panic_in_an_upload_callback_drains_both_streams_before_the_ring_is_freed() {
        use super::PendingCopies;
        use std::sync::Mutex;
        struct Ring<'a>(&'a Mutex<Vec<usize>>);
        impl Drop for Ring<'_> {
            fn drop(&mut self) {
                self.0.lock().unwrap().push(2);
            }
        }
        let log = Mutex::new(Vec::new());
        for panic in [true, false] {
            let outcome = std::panic::catch_unwind(|| {
                let _ring = Ring(&log);
                let pending = PendingCopies((0..2).map(|stream| {
                    log.lock().unwrap().push(stream);
                    if stream == 0 {
                        anyhow::bail!("first copy failed");
                    }
                    Ok(())
                }));
                if panic {
                    panic!("reader callback failed");
                }
                let result = pending.finish(Ok(4));
                assert_eq!(result.unwrap_err().to_string(), "first copy failed");
            });
            assert_eq!(panic, outcome.is_err());
            assert_eq!(std::mem::take(&mut *log.lock().unwrap()), [0, 1, 2]);
        }
    }

    #[test]
    fn source_plan_preserves_checkpoint_order_through_every_layer_and_the_mtp_tail() {
        use super::{DensePrecision, LiveEngineConfig, plan_source_weights};
        use qwen4_core::DType;
        let config = LiveEngineConfig {
            checkpoint_dir: std::env::temp_dir()
                .join(format!("perence-source-order-{}", std::process::id())),
            enable_vision: false,
            enable_mtp: true,
            enable_ssd_engram: true,
            ..Default::default()
        };
        let mut names = Vec::new();
        let mut append = |prefix: &str, suffixes: &str| {
            names.extend(suffixes.split_whitespace().map(|s| format!("{prefix}.{s}")));
        };
        let mixer = "hc_norm.weight input_mix_weight_down.weight input_mix_weight_up.weight";
        append("model.language_model", "embed_tokens.weight");
        for layer in 0..=40 {
            let prefix = if layer == 40 {
                append("model.language_model.hyper_connection_mixer", mixer);
                append("lm_head", "weight");
                append(
                    "mtp",
                    "pre_fc_norm_embedding.weight pre_fc_norm_hidden.weight fc_embedding.weight fc_hidden.weight",
                );
                append("mtp.hyper_connection_mixer", mixer);
                "mtp.layers.0".to_owned()
            } else {
                if layer == 1 {
                    append(
                        "model.language_model.layers.1.ple",
                        "key_proj.weight value_proj.weight norm_query.weight norm_key.weight norm_conv.weight conv1d.weight",
                    );
                }
                format!("model.language_model.layers.{layer}")
            };
            for block in ["attn", "mlp"] {
                let hc = format!("{prefix}.{block}_hyper_connection");
                append(&hc, mixer);
                append(&hc, "block_inject_weight.weight");
            }
            if layer == 40 || layer % 4 == 3 {
                append(
                    &format!("{prefix}.self_attn"),
                    "q_proj.weight k_proj.weight v_proj.weight o_proj.weight q_norm.weight k_norm.weight",
                );
            } else {
                append(
                    &format!("{prefix}.linear_attn"),
                    "in_proj_qkv.weight in_proj_z.weight in_proj_a.weight in_proj_b.weight conv1d.weight A_log dt_bias norm.weight out_proj.weight",
                );
            }
            append(
                &format!("{prefix}.mlp"),
                "gate.weight shared_expert.gate_proj.weight shared_expert.up_proj.weight shared_expert.down_proj.weight shared_expert_gate.weight",
            );
        }
        std::fs::create_dir(&config.checkpoint_dir).unwrap();
        let path = config.checkpoint_dir.join("weights.safetensors");
        let mut tensors: Vec<_> = names
            .iter()
            .map(|name| (name.as_str(), DType::BF16, &[2, 32][..], &[0u8; 128][..]))
            .collect();
        let inputs: std::collections::HashSet<_> = names.iter().collect();
        qwen4_weights::write_safetensors_file(&path, &tensors).unwrap();
        for precision in [
            DensePrecision::StockBf16,
            DensePrecision::Fp8Dense,
            DensePrecision::Nvfp4Dense,
        ] {
            let source = plan_source_weights(&config, precision, true).unwrap();
            let keys: Vec<_> = source
                .layout
                .tensors()
                .iter()
                .filter(|t| inputs.contains(&t.name))
                .map(|t| &t.name)
                .collect();
            assert!(keys.iter().copied().eq(&names));
        }
        tensors[2].2 = &[64];
        qwen4_weights::write_safetensors_file(&path, &tensors).unwrap();
        let result = plan_source_weights(&config, DensePrecision::Nvfp4Dense, true);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(&config.checkpoint_dir).unwrap();
        assert!(result.err().unwrap().to_string().contains(&names[2]));
    }

    #[test]
    fn green_partitions_keep_the_long_prompt_and_every_scheduler_width_in_order() {
        use super::GreenPartitions;
        use std::sync::atomic::AtomicBool;
        let cancel = AtomicBool::new(false);
        let mut order = Vec::new();
        let loaded = GreenPartitions::prepare(188, &cancel, |plan| {
            order.push((plan.compute_sms, plan.decode_sms));
            Some(plan)
        })
        .unwrap();
        assert_eq!(
            order,
            [
                (128, 60),
                (16, 172),
                (32, 156),
                (48, 140),
                (64, 124),
                (80, 108),
                (96, 92),
                (112, 76),
                (128, 60)
            ]
        );
        assert_eq!(loaded.mega_prefill_mixed.unwrap().compute_sms, 128);
        assert_eq!(loaded.ladder.len(), 8);
        assert_eq!(
            std::mem::size_of_val(loaded.ladder.as_slice()),
            8 * std::mem::size_of::<(u32, super::GreenContextPartitionPlan)>(),
        );
        for ((request, plan), (compute, decode)) in loaded.ladder.iter().zip(&order[1..]) {
            assert_eq!(request, compute);
            assert_eq!((plan.compute_sms, plan.decode_sms), (*compute, *decode));
        }
        let fallback =
            GreenPartitions::build(188, false, |plan| (plan.compute_sms != 64).then_some(plan));
        assert_eq!(fallback.ladder.len(), 7);
        assert!(fallback.ladder.iter().all(|(request, _)| *request != 64));
        let small = GreenPartitions::build(170, false, Some);
        assert_eq!(small.mega_prefill_mixed.unwrap().decode_sms, 80);
        assert!(small.ladder.is_empty());
        let integrated =
            GreenPartitions::<()>::build(48, true, |_| panic!("unexpected optional partition"));
        assert!(integrated.mega_prefill_mixed.is_none());
        assert!(integrated.ladder.is_empty());
    }

    #[test]
    fn green_partition_cancellation_or_failure_releases_all_early_allocations_before_retry() {
        use super::GreenPartitions;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        let owned = Arc::new(());
        for stop in 0..9 {
            for cancelled in [false, true] {
                let cancel = AtomicBool::new(false);
                let mut count = 0;
                let result = GreenPartitions::prepare(188, &cancel, |_| {
                    count += 1;
                    if count == stop + 1 {
                        if !cancelled {
                            return None;
                        }
                        cancel.store(true, Ordering::Release);
                    }
                    Some(Arc::clone(&owned))
                });
                assert!(result.is_none());
                assert_eq!(count, stop + 1);
                assert_eq!(Arc::strong_count(&owned), 1);
            }
        }
        assert!(GreenPartitions::<()>::prepare(188, &AtomicBool::new(true), |_| panic!()).is_none());
    }

    #[test]
    fn expert_tensor_scales_require_one_float_and_preserve_all_source_bytes() {
        use super::{LoadFilter, NUM_EXPERTS, PackTask, SafetensorsIndex, fill_packed_weights};
        use qwen4_core::DType;
        let dir = std::env::temp_dir().join(format!("expert-scale-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("expert.safetensors");
        let tasks = [PackTask::PackExperts {
            layer: 1,
            proj: "up_proj",
            u8_per_e: 2,
            sc_per_e: 1,
            u8_off: 0,
            sc_off: 2 * NUM_EXPERTS,
            ts_off: 3 * NUM_EXPERTS,
        }];
        let names: Vec<_> = (0..NUM_EXPERTS)
            .flat_map(|e| {
                ["", "_scale", "_scale_2"].map(|suffix| {
                    format!("model.language_model.layers.1.mlp.experts.{e}.up_proj.weight{suffix}")
                })
            })
            .collect();
        let raw: Vec<_> = (0..NUM_EXPERTS)
            .map(|i| (i as f32 + 0.25).to_le_bytes())
            .collect();
        for n in [4, 3, 8] {
            let mut tensors = Vec::new();
            for (i, prefix) in names.as_chunks::<3>().0.iter().enumerate() {
                tensors.push((prefix[0].as_str(), DType::U8, &[2][..], &raw[i][..2]));
                tensors.push((prefix[1].as_str(), DType::U8, &[1][..], &raw[i][..1]));
                tensors.push((prefix[2].as_str(), DType::F32, &[1][..], &raw[i][..]));
            }
            if n != 4 {
                tensors.last_mut().unwrap().1 = DType::U8;
                tensors.last_mut().unwrap().2 = if n == 3 { &[3] } else { &[8] };
                tensors.last_mut().unwrap().3 = &[7; 8][..n];
            }
            qwen4_weights::write_safetensors_file(&path, &tensors).unwrap();
            let idx = SafetensorsIndex::open_for_packing(&dir, LoadFilter::all()).unwrap();
            let mut dst = vec![0u8; 7 * NUM_EXPERTS];
            let result = fill_packed_weights(&idx, &tasks, &mut dst);
            if n == 4 {
                result.unwrap();
                assert_eq!(&dst[3 * NUM_EXPERTS..], raw.as_flattened());
            } else {
                assert!(result.is_err(), "accepted a {n}-byte scalar");
            }
        }
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn expert_pack_layout_and_interleaved_source_keep_the_original_projection_order() {
        use super::{ExpertOffsets, FlatDType, FlatImageLayout, PackRegions};
        for prefix in ["model.language_model.layers.39", "mtp.layers.0"] {
            let mut layout = FlatImageLayout::new();
            let mut expected = FlatImageLayout::new();
            for target in [&mut layout, &mut expected] {
                target.reserve("prefix", 3, vec![3], FlatDType::U8, 1.);
            }
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let actual = ExpertOffsets::reserve(&mut layout, prefix, proj);
                let name = format!("{prefix}.mlp.packed.{proj}");
                let weights = expected.reserve(
                    format!("{name}.u8"),
                    256 * 524288,
                    vec![256, 524288],
                    FlatDType::U8,
                    1.,
                );
                let scales = expected.reserve(
                    format!("{name}.sc"),
                    256 * 65536,
                    vec![256, 65536],
                    FlatDType::Fp8E4M3,
                    1.,
                );
                let factors =
                    expected.reserve(format!("{name}.ts"), 1024, vec![256], FlatDType::F32, 1.);
                assert_eq!(
                    [actual.u8_off, actual.sc_off, actual.ts_off],
                    [weights, scales, factors].map(|x| x as usize)
                );
            }
            assert_eq!(layout.tensors(), expected.tensors());
            assert_eq!(layout.padded_data_len(), expected.padded_data_len());
        }

        let gate = ExpertOffsets {
            u8_off: 0,
            sc_off: 1 << 20,
            ts_off: (1 << 20) + (1 << 17),
        };
        let up = ExpertOffsets {
            u8_off: 2 << 20,
            sc_off: 3 << 20,
            ts_off: (3 << 20) + (1 << 17),
        };
        let outputs = [gate, up];
        let mut raw = vec![0u8; 8 << 20];
        for (i, pair) in raw[4 << 20..].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            *pair = (if i < 1 << 20 { 0x3f80u16 } else { 0xc000u16 }).to_le_bytes();
        }
        let mut dst = vec![0xa5; 4 << 20];
        let mut expected = dst.clone();
        for (i, target) in outputs.iter().enumerate() {
            let mut weights = vec![0; 524288];
            let mut scales = vec![0; 65536];
            let start = (4 + 2 * i) << 20;
            let factor = super::quantize_bf16_matrix_to_nvfp4(
                &raw[start..start + (2 << 20)],
                &mut weights,
                &mut scales,
                1,
            )
            .unwrap();
            expected[target.u8_off + 524288..target.u8_off + 1048576].copy_from_slice(&weights);
            expected[target.sc_off + 65536..target.sc_off + 131072].copy_from_slice(&scales);
            expected[target.ts_off + 4..target.ts_off + 8].copy_from_slice(&factor.to_le_bytes());
        }
        assert!(
            PackRegions::new(&mut dst)
                .pack_mtp(&raw[..raw.len() - 1], 1..2, &outputs)
                .is_err()
        );
        assert_eq!(dst, vec![0xa5; 4 << 20]);
        PackRegions::new(&mut dst)
            .pack_mtp(&raw, 1..2, &outputs)
            .unwrap();
        assert!(dst == expected);
    }

    #[test]
    fn replay_banks_keep_each_slot_and_layer_isolated_when_the_active_group_changes() {
        use qwen4_kernels::backend::ElasticVmmChunkPlan;
        let stride = super::CONCURRENT_SPEC_REPLAY_ROWS * 48 * 128 * 2;
        let layers = super::CONCURRENT_GDN_LAYERS;
        for cap in 2..=64 {
            let layout = super::ConcurrentSpecLayout::new(cap, super::VOCAB_SIZE);
            let total = layout.gdn_replay_kv;
            assert_eq!(super::replay_kv_bytes(cap), total);
            let mut seen = vec![false; cap * layers];
            let init = super::replay_kv_bytes(cap.min(8));
            let mut plan = ElasticVmmChunkPlan::new(total, 2 << 20, init);
            for slot in 0..cap {
                let active = super::resident_spec_slots(slot + 1, cap, true);
                let needed = super::replay_kv_bytes(active);
                if let Some(new) = plan.chunks_to_map_for(needed) {
                    plan.mapped_chunks = new.end;
                }
                for layer in 0..layers {
                    let offset = super::replay_kv_offset(cap, slot, layer, true);
                    assert_eq!(offset % stride, 0);
                    assert!(!seen[offset / stride]);
                    seen[offset / stride] = true;
                    assert!(offset + stride <= needed && needed <= plan.mapped_bytes());
                    if slot % 8 != 0 {
                        assert_eq!(
                            offset,
                            super::replay_kv_offset(cap, slot - 1, layer, true) + stride
                        );
                    }
                    assert_eq!(
                        super::replay_kv_offset(cap, slot, layer, false),
                        (layer * cap + slot) * stride
                    );
                }
            }
            assert!(seen.into_iter().all(|hit| hit));
            if cap == 64 {
                assert_eq!(2 * total, 675 << 20);
                assert_eq!(2 * plan.min_resident_chunks * plan.granularity, 88 << 20);
            }
        }
    }

    #[test]
    fn concurrent_plan_lookup_visits_each_swizzled_shape_and_batch_once_with_live_scales() {
        use super::{DenseWeight, GpuView, HcWeightsGpu, MatmulWeights};
        let matrix = |n, address: Option<u64>| DenseWeight::Nvfp4 {
            w: GpuView { ptr: 100 },
            scales: GpuView { ptr: 200 },
            scales_128x4: address.map(|ptr| GpuView { ptr }),
            tensor_scale: 1.0,
            n,
            k: 2048,
        };
        let mixer = HcWeightsGpu {
            hc_norm: GpuView { ptr: 300 },
            down: matrix(256, Some(1000)),
            up: matrix(256, Some(2000)),
            inject: None,
        };
        let mut head = matrix(248_320, Some(3000));
        for has_head in [true, false] {
            let weights = MatmulWeights {
                layers: &[],
                final_hc: &mixer,
                lm_head: &head,
                ple_layer1: None,
                mtp: None,
            };
            let mut calls = Vec::new();
            weights.for_each_plan(10240, 4000, |dims, w, x| calls.push((dims, w, x)));
            let mut expected = Vec::new();
            for b in super::cublaslt_prewarm_buckets(10240) {
                expected.push(((256, b, 2048), 1000, 4000));
                if has_head {
                    expected.push(((248_320, b, 2048), 3000, 4000));
                }
            }
            assert_eq!(calls, expected);
            head = matrix(248_320, None);
        }
    }

    #[test]
    fn failed_draft_upload_waits_for_optional_plan_lookup_and_preserves_the_primary_error() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let (start, ready) = std::sync::mpsc::sync_channel(1);
        let finished = AtomicBool::new(false);
        let result = super::with_plan_warmup(
            Some(|| {
                start.send(()).unwrap();
                finished.store(true, Ordering::Release);
                Ok(())
            }),
            || -> anyhow::Result<()> {
                ready.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
                anyhow::bail!("upload failed")
            },
        );
        assert_eq!(result.unwrap_err().to_string(), "upload failed");
        assert!(finished.load(Ordering::Acquire));
        assert_eq!(super::with_plan_warmup(
            Some(|| anyhow::bail!("plans unavailable")),
            || Ok(17),
        ).unwrap(), 17);
    }

    #[test]
    fn both_fp8_staging_buffers_use_eight_parallel_lanes_and_fit_the_snapshot_budget() {
        use qwen4_weights::{FlatLoadMode, FlatStreamOptions};
        let pro = HardwareProfile::rtx_pro_6000();
        let direct = FlatStreamOptions::for_mode(FlatLoadMode::Direct, true);
        let bytes = 21_538_336_768;
        let compact = super::weight_stream_options(&pro, bytes, direct, false);
        let (stride, slots) = super::v9_pinned_dma_ring_plan(bytes, &compact);
        assert_eq!((stride, slots), (16 << 20, 8));
        assert!(compact.use_o_direct && compact.verify_checksum && !compact.sequential_read);
        assert_eq!(stride * slots, super::capture_staging_bytes(&pro, true));
        let sparse = super::weight_stream_options(&pro, 8 << 20, direct, false);
        assert_eq!(sparse.chunk_bytes, direct.chunk_bytes);
        for custom in [
            FlatStreamOptions { threads: 2, ..direct },
            FlatStreamOptions { threads: 6, ..direct },
            FlatStreamOptions { chunk_bytes: 4 << 20, threads: 3, ..direct },
        ] {
            assert_eq!(super::weight_stream_options(&pro, bytes, custom, false), custom);
        }
        let other = super::weight_stream_options(&HardwareProfile::rtx_5090(), bytes, direct, false);
        assert_eq!(super::v9_pinned_dma_ring_plan(bytes, &other), (16 << 20, 12));
        for mode in [FlatLoadMode::Network, FlatLoadMode::Warm] {
            let mut options = FlatStreamOptions::for_mode(mode, true);
            options.threads = 4;
            options.chunk_bytes = 2 * 1024 * 1024;
            assert_eq!(super::weight_stream_options(&pro, bytes, options, false), options);
        }
    }

    #[test]
    fn early_metadata_does_no_io_when_disabled_and_propagates_missing_inputs_when_enabled() {
        let absent = std::env::temp_dir().join(format!("absent-engram-{}", std::process::id()));
        assert!(!absent.exists());
        std::thread::scope(|scope| {
            assert!(super::launch_engram_metadata(scope, false, &absent).unwrap().is_none());
            let job = super::launch_engram_metadata(scope, true, &absent).unwrap().unwrap();
            let err = job.finish().unwrap_err();
            assert!(err.to_string().contains("Engram"));
        });
    }

    #[test]
    fn mixed_prefill_saves_do_not_reallocate_pinned_memory_at_4507_prompt_tokens() {
        use qwen4_core::KvCacheDType;
        let reservation = super::capture_staging_bytes(&HardwareProfile::rtx_pro_6000(), true);
        let fixed = super::CONCURRENT_GDN_LAYERS
            * (super::GDN_SSM_STATE_BYTES + super::GDN_CONV_STATE_BYTES)
            + super::PLE_CONV_STATE_BYTES;
        assert_eq!(reservation, 128 << 20);
        for dtype in [KvCacheDType::FP8E4M3, KvCacheDType::BF16] {
            for tokens in [2048, 4507] {
                let per_plane = super::kv_layer_snapshot_bytes(tokens, dtype);
                let required = fixed + 2 * qwen4_core::NUM_FULL_ATTENTION_LAYERS * per_plane;
                if tokens == 4507 {
                    assert!(required > 64 << 20);
                }
                assert!(required < reservation, "capture requires {required} bytes");
            }
        }
        let stream = super::weight_stream_options(
            &HardwareProfile::rtx_pro_6000(),
            21_538_336_768,
            qwen4_weights::FlatStreamOptions::default(),
            false,
        );
        let (stride, count) = super::v9_pinned_dma_ring_plan(21_538_336_768, &stream);
        assert_eq!((stride, count), (16 << 20, 8));
        assert_eq!(stride * count, reservation);
    }

    #[test]
    fn pro_prefill_prepares_only_eligible_bf16_projection_plans() {
        let pro = HardwareProfile::rtx_pro_6000();
        let other = HardwareProfile::rtx_5090();
        for batch in super::cublaslt_prewarm_buckets(10240) {
            for (n, k) in [(8192, 2048), (4096, 2048), (512, 2048), (8192, 256)] {
                let dims = (n, batch, k);
                assert_eq!(super::warm_bf16_plan(&pro, true, dims), batch >= 32);
                assert!(!super::warm_bf16_plan(&pro, false, dims));
                assert!(!super::warm_bf16_plan(&other, true, dims));
            }
            for (n, k) in [(248_320, 2048), (2048, 4096), (256, 8192), (2048, 512)] {
                assert!(!super::warm_bf16_plan(&pro, true, (n, batch, k)));
            }
        }
        let short = super::cublaslt_nvfp4_bucket_m(39);
        assert_eq!(short, 64);
        assert!(super::warm_bf16_plan(&pro, true, (8192, short, 2048)));
    }

    #[test]
    fn early_drafter_requires_reserved_memory_a_compatible_head_and_the_exact_scratch_width() {
        use qwen4_weights::{FlatDType, FlatImageLayout};
        let gib = 1usize << 30;
        let mut layout = FlatImageLayout::new();
        layout.reserve(
            "lm_head.weight",
            16,
            vec![super::VOCAB_SIZE, super::HIDDEN_SIZE],
            FlatDType::Nvfp4Packed,
            1.0,
        );
        let mut header = layout.build_header_for_payload("nvfp4-dense", &[0; 4096]).unwrap();
        header.data_len = (21 * gib) as u64;
        let pro = HardwareProfile::rtx_pro_6000();
        let check = |profile: &HardwareProfile, h: Option<&super::FlatImageHeader>, free, chunk| {
            super::draft_upload_width(profile, super::StartupWeights::from_image(h, None), free, chunk, 1_048_576)
        };
        for chunk in [1, 8, 9, 17, 63, 513, 4096, 8193, 10240] {
            let expected = super::cublaslt_nvfp4_bucket_m(chunk.max(8) as i32) as usize;
            assert_eq!(check(&pro, Some(&header), 94 * gib, chunk), Some(expected));
        }
        assert_eq!(check(&pro, Some(&header), 66 * gib, 10240), None);
        assert_eq!(check(&pro, Some(&header), 94 * gib, 10241), None);
        assert_eq!(check(&pro, None, 94 * gib, 10240), None);
        assert_eq!(super::draft_upload_width(&pro, super::StartupWeights::from_image(Some(&header), None), 94 * gib, 10240, 1_048_577), None);
        for other in [HardwareProfile::rtx_5090(), HardwareProfile::gb10_spark()] {
            assert_eq!(check(&other, Some(&header), 94 * gib, 10240), None);
        }
        header.tensors[0].dtype = FlatDType::Bf16;
        assert_eq!(check(&pro, Some(&header), 94 * gib, 10240), None);
        header.tensors[0].dtype = FlatDType::Nvfp4Packed;
        header.tensors[0].shape = vec![1, 2];
        assert_eq!(check(&pro, Some(&header), 94 * gib, 10240), None);
        header.tensors[0].shape = vec![super::VOCAB_SIZE, super::HIDDEN_SIZE];
        header.data_len = u64::MAX;
        assert_eq!(check(&pro, Some(&header), usize::MAX, 10240), None);
        header.data_len = (21 * gib) as u64;
        header.tensors.clear();
        assert_eq!(check(&pro, Some(&header), 94 * gib, 10240), None);
    }

    #[test]
    fn pending_dma_never_yields_a_writable_slot_until_its_completion_fence_succeeds() {
        use qwen4_weights::flat_image::FlatReadBuffer;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let in_flight = AtomicBool::new(true);
        let calls = AtomicUsize::new(0);
        let mut storage = [0x5a; 4096];
        let mut slot = super::DmaSlot {
            bytes: &mut storage,
            in_flight: &in_flight,
            wait: || {
                if calls.fetch_add(1, Ordering::AcqRel) == 0 {
                    Err(super::WeightsError::InvalidFlatImage("DMA completion failed".into()))
                } else {
                    Ok(())
                }
            },
        };
        assert!(slot.try_flat_buffer().is_err());
        assert!(in_flight.load(Ordering::Acquire));
        assert_eq!(slot.try_flat_buffer().unwrap(), [0x5a; 4096]);
        assert!(!in_flight.load(Ordering::Acquire));
        slot.try_flat_buffer().unwrap().fill(0x32);
        assert_eq!(calls.load(Ordering::Acquire), 2);
        assert_eq!(storage, [0x32; 4096]);
    }

    #[test]
    fn an_early_model_error_cancels_and_joins_the_metadata_worker_before_returning() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let finished = AtomicBool::new(false);
        let result = std::thread::scope(|scope| -> anyhow::Result<()> {
            let (sent, started) = std::sync::mpsc::sync_channel(1);
            let finished = &finished;
            let loader = super::LoadJob::start(scope, "metadata", move |cancel| -> anyhow::Result<()> {
                sent.send(()).unwrap();
                let start = std::time::Instant::now();
                while !cancel.load(Ordering::Acquire) {
                    assert!(start.elapsed().as_secs() < 2);
                    std::thread::yield_now();
                }
                finished.store(true, Ordering::Release);
                panic!("second failure")
            })?;
            started.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
            drop(loader);
            assert!(finished.load(Ordering::Acquire));
            anyhow::bail!("model unavailable")
        });
        assert_eq!(result.unwrap_err().to_string(), "model unavailable");
    }

    #[test]
    fn metadata_worker_results_are_not_discarded_when_finished_normally() {
        std::thread::scope(|scope| {
            let success = super::LoadJob::start(scope, "metadata", |stop| {
                assert!(!stop.load(std::sync::atomic::Ordering::Acquire));
                Ok(31)
            }).unwrap();
            assert_eq!(success.finish().unwrap(), 31);
            let failure = super::LoadJob::start(scope, "metadata", |_| -> anyhow::Result<()> {
                anyhow::bail!("short metadata")
            }).unwrap();
            assert_eq!(failure.finish().unwrap_err().to_string(), "short metadata");
            let panic = super::LoadJob::start(scope, "metadata", |_| -> anyhow::Result<()> {
                panic!("corrupt metadata")
            }).unwrap();
            assert_eq!(panic.finish().unwrap_err().to_string(), "metadata loader thread panicked");
        });
    }

    #[test]
    fn parallel_vision_staging_respects_actual_host_and_container_limits_and_retries_serially() {
        let pro = HardwareProfile::rtx_pro_6000();
        let need = 105_447_680;
        let available = 2 * super::SNAPSHOT_BUFFER_BYTES + (1 << 30) + need;
        let budget = |profile: &HardwareProfile, enabled, bundled, os, cgroup| {
            super::vision_input_budget(profile, enabled, bundled, os, cgroup)
        };
        assert_eq!(budget(&pro, true, true, Some(available), None), Some(need));
        assert_eq!(budget(&pro, true, true, Some(available), Some(available)), Some(need));
        assert_eq!(budget(&pro, true, true, Some(available), Some(available - 1)), None);
        assert_eq!(budget(&pro, true, true, Some(available - 1), Some(available)), None);
        assert_eq!(budget(&pro, true, true, None, None), None);
        assert_eq!(budget(&pro, false, true, Some(available), None), None);
        assert_eq!(budget(&pro, true, false, Some(available), None), None);
        for other in [HardwareProfile::rtx_5090(), HardwareProfile::gb10_spark()] {
            assert_eq!(budget(&other, true, true, Some(available), None), None);
        }
        let mut requests = Vec::new();
        let failed: Option<usize> = super::reserve_vision_input(Some(need), |n| {
            requests.push(n);
            anyhow::bail!("pin failed")
        });
        assert_eq!(failed, None);
        assert_eq!(requests, [need]);
        let off: Option<usize> = super::reserve_vision_input(None, |_| panic!());
        assert_eq!(off, None);
        assert_eq!(super::reserve_vision_input(Some(need), Ok), Some(need));
    }

    #[test]
    fn idle_prewarm_checks_the_queue_between_banks_without_skipping_widths_or_signalling_early() {
        use super::PrewarmTask::{GreedyGraph, StochasticGraph};
        let plan = super::prewarm_plan();
        let start = super::PREFILL_READY_PREWARM_TASKS;
        let critical = super::CRITICAL_PREWARM_TASKS;
        assert_eq!(plan[start], StochasticGraph(1));
        let mut original = Vec::new();
        for &task in &plan[start..] {
            match task {
                GreedyGraph(_) | StochasticGraph(_) => {
                    original.push((task, Some(0)));
                    original.push((task, Some(1)));
                }
                _ => original.push((task, None)),
            }
        }
        for (profile, split) in [
            (HardwareProfile::rtx_pro_6000(), true),
            (HardwareProfile::rtx_5090(), false),
            (HardwareProfile::gb10_spark(), false),
        ] {
            let mut step = start;
            let mut second = false;
            let mut scheduled = Vec::new();
            let mut polls = 0;
            let mut ready_after = None;
            while let Some(&task) = plan.get(step) {
                let before = step;
                let banks = super::idle_prewarm_banks(&profile, task, &mut step, &mut second);
                polls += 1;
                assert!(polls <= plan.len() * 2);
                match task {
                    GreedyGraph(_) | StochasticGraph(_) => {
                        assert_eq!(banks.len(), if split { 1 } else { 2 });
                        if second {
                            assert_eq!(step, before);
                            assert_eq!(banks, 0..1);
                        } else {
                            assert_eq!(step, before + 1);
                        }
                        scheduled.extend(banks.map(|bank| (task, Some(bank))));
                    }
                    _ => {
                        assert_eq!(banks, 0..2);
                        assert!(!second);
                        scheduled.push((task, None));
                    }
                }
                if step >= critical {
                    ready_after.get_or_insert(polls);
                }
            }
            assert_eq!(scheduled, original);
            assert_eq!(ready_after, Some(if split {4} else {2}));
            assert!(!second);
            assert_eq!(step, plan.len());
        }
    }

    #[test]
    fn nvfp4_packing_matches_kernel_rounding_on_every_bfloat_and_boundary() {
        use qwen4_kernels::encode_nvfp4_e2m1;
        for raw in 0..=u16::MAX {
            let bf = f32::from_bits((raw as u32) << 16);
            for input in [bf, bf * 0.193, bf * 6.03125] {
                assert_eq!(super::nvfp4_code(input), encode_nvfp4_e2m1(input));
            }
        }
        for tie in [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] {
            for a in [tie.next_down(), tie, tie.next_up()] {
                for x in [a, -a] {
                    assert_eq!(super::nvfp4_code(x), encode_nvfp4_e2m1(x));
                }
            }
        }
    }

    #[test]
    fn matrix_pack_keeps_global_scale_and_all_block_bytes_identical() {
        use qwen4_kernels::{decode_fp8_e4m3, encode_fp8_e4m3, encode_nvfp4_e2m1};
        let maximum = |values: &[f32]| values.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        for (n, k, mask) in [(1, 16, 0u16), (13, 48, 0x807f), (219, 320, 0xbfff), (32, 2048, u16::MAX)] {
            let values: Vec<_> = (0..n * k)
                .map(|i| ((i as u16).wrapping_mul(29_357) & mask).to_le_bytes())
                .collect();
            let raw = values.as_flattened();
            let source: Vec<_> = (0..n * k).map(|i| super::bf16_to_f32(raw, i)).collect();
            let gmax = maximum(&source);
            let ts = if gmax > 0.0 { gmax / 384.0 } else { 1.0 };
            let mut codes = vec![0x9b; n * k / 2];
            let mut scales = vec![0x9b; n * k / 16];
            let actual = super::quantize_bf16_matrix_to_nvfp4(raw, &mut codes, &mut scales, 1).unwrap();
            assert_eq!(actual.to_bits(), ts.to_bits());
            for (i, block) in source.as_chunks::<16>().0.iter().enumerate() {
                let bmax = maximum(block);
                let expected = encode_fp8_e4m3(if bmax > 0.0 { bmax / (6.0 * ts) } else { 0.0 });
                assert_eq!(scales[i], expected);
                let scale = decode_fp8_e4m3(expected) * ts;
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                for (j, pair) in block.as_chunks::<2>().0.iter().enumerate() {
                    let lo = encode_nvfp4_e2m1(pair[0] * inv);
                    let hi = encode_nvfp4_e2m1(pair[1] * inv);
                    assert_eq!(codes[i * 8 + j], lo | (hi << 4));
                }
            }
        }
    }

    #[test]
    fn largest_quantized_matrix_can_start_before_expert_copies_without_layout_changes() {
        use super::PackTask;
        let matrix = |n| PackTask::QuantNvfp4 {
            src_name: format!("dense.{n}"),
            n, k: 2048, w_off: n, s_off: n + 1, swizzled_s_off: None, ts_off: n + 2,
        };
        let mut tasks = vec![
            PackTask::CopyRaw { src_name: "raw".into(), dst_off: 123, len: 888 },
            matrix(2048),
            matrix(248_320),
            matrix(128),
        ];
        super::prioritize_pack(&mut tasks);
        assert!(matches!(tasks[0], PackTask::QuantNvfp4 { n: 248_320, w_off: 248_320, .. }));
        assert!(matches!(tasks[1], PackTask::CopyRaw { dst_off: 123, .. }));
        assert!(matches!(tasks[2], PackTask::QuantNvfp4 { n: 2048, .. }));
        assert!(matches!(tasks[3], PackTask::QuantNvfp4 { n: 128, .. }));
        super::prioritize_pack(&mut []);
    }

    #[test]
    fn source_plan_and_cache_header_reserve_the_same_device_bytes_and_draft_width() {
        use super::{StartupWeights, draft_upload_width};
        use qwen4_weights::{FlatDType, FlatImageLayout};
        let pro = HardwareProfile::rtx_pro_6000();
        let check = |image| draft_upload_width(&pro, image, 94usize << 30, 10_240, 1_048_576);
        assert!(StartupWeights::from_image(None, None).is_none());
        for (dtype, width) in [(FlatDType::Nvfp4Packed, Some(10_240)), (FlatDType::Bf16, None)] {
            let mut layout = FlatImageLayout::new();
            layout.reserve("first", 12, vec![6], FlatDType::Bf16, 1.0);
            layout.reserve("lm_head.weight", 4101, vec![super::VOCAB_SIZE, super::HIDDEN_SIZE], dtype, 1.0);
            let source = StartupWeights::from_image(None, Some(&layout)).unwrap();
            assert_eq!(source.bytes, 8192);
            assert_eq!(check(Some(source)), width);
            let header = layout.build_header_for_payload("dense", &[0; 8192]).unwrap();
            let cache = StartupWeights::from_image(Some(&header), None).unwrap();
            assert_eq!(source, cache);
            let mut larger = FlatImageLayout::new();
            larger.reserve("first", 1 << 30, vec![1], FlatDType::Bf16, 1.0);
            assert_eq!(StartupWeights::from_image(Some(&header), Some(&larger)), Some(cache));
            assert_eq!(check(Some(cache)), width);
        }
    }

    #[test]
    fn missing_source_index_fails_before_reserving_model_or_table_memory() {
        let config = super::LiveEngineConfig {
            checkpoint_dir: std::env::temp_dir().join(format!("missing-source-{}", std::process::id())),
            ..Default::default()
        };
        let error = super::plan_source_weights(&config, super::DensePrecision::Nvfp4Dense, true).err().unwrap();
        assert!(error.to_string().contains("open safetensors checkpoint directory"));
    }

    #[test]
    fn source_upload_reuses_only_an_existing_full_snapshot_and_falls_back_if_setup_fails() {
        let budget = super::SNAPSHOT_BUFFER_BYTES;
        let bytes = 21_538_336_768;
        for (reserved, len) in [(0, bytes), (budget, budget - 1), (budget / 2, bytes)] {
            let result = super::source_upload_staging::<usize>(reserved, len, |_| {
                panic!("disabled slot reservation attempted to allocate")
            });
            assert!(result.is_none());
        }
        assert_eq!(super::source_upload_staging(budget, bytes, Ok), Some(budget));
        assert!(super::source_upload_staging::<usize>(budget, bytes, |_| {
            anyhow::bail!("pinned allocation unavailable")
        }).is_none());
    }

    #[test]
    fn partial_pageable_copy_drains_the_other_workers_and_never_returns_a_success() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let bytes: Vec<_> = (0..263).map(|i| (i % 241) as u8).collect();
        let complete = AtomicUsize::new(0);
        let start = std::sync::Barrier::new(2);
        let result = super::stream_pageable_payload(&bytes, |offset, part| {
            assert_eq!(part, &bytes[offset..offset + part.len()]);
            if offset == 0 || offset == 17 {
                start.wait();
            }
            if offset == 0 {
                anyhow::bail!("first upload failed");
            }
            complete.fetch_add(part.len(), Ordering::Relaxed);
            Ok(())
        });
        assert_eq!(result.unwrap_err().to_string(), "first upload failed");
        assert_eq!(complete.into_inner(), bytes.len() - 17);
        assert!(super::stream_pageable_payload(&[], |_, _| unreachable!()).is_err());
    }

    #[test]
    fn failed_pinned_setup_falls_back_to_pageable_copy_with_exact_offsets_and_short_tail() {
        let source: Vec<_> = (0..259).map(|i| (i % 251) as u8).collect();
        let destination = std::sync::Mutex::new(vec![0xc3; source.len()]);
        let calls = std::sync::Mutex::new(Vec::new());
        let budget = super::SNAPSHOT_BUFFER_BYTES;
        let staging = super::source_upload_staging::<usize>(budget, budget, |_| {
            anyhow::bail!("stream setup failed")
        });
        assert!(staging.is_none());
        super::stream_pageable_payload(&source, |offset, part| {
            destination.lock().unwrap()[offset..offset + part.len()].copy_from_slice(part);
            calls.lock().unwrap().push((offset, part.len()));
            Ok(())
        }).unwrap();
        assert_eq!(destination.into_inner().unwrap(), source);
        let mut calls = calls.into_inner().unwrap();
        calls.sort_unstable();
        let expected: Vec<_> = (0..source.len()).step_by(17)
            .map(|i| (i, 17.min(source.len() - i))).collect();
        assert_eq!(calls, expected);
    }

    #[test]
    fn malformed_raw_and_expert_weights_abort_the_pack_without_replacing_the_old_image() {
        use qwen4_core::DType;
        use qwen4_weights::{LoadFilter, SafetensorsIndex, write_safetensors_file};
        use super::{FlatPackBuffer, PackTask};
        let dir = std::env::temp_dir().join(format!("invalid-expert-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let source = dir.join("raw.safetensors");
        let target = dir.join("previous.q4bin");
        let key = "model.language_model.layers.1.mlp.experts.0.gate_proj.weight";
        write_safetensors_file(&source, &[(key, DType::U8, &[32], &[4; 32])]).unwrap();
        std::fs::write(&target, b"old image").unwrap();
        let idx = SafetensorsIndex::open_for_packing(&dir, LoadFilter::all()).unwrap();
        for task in [
            PackTask::CopyRaw { src_name: key.into(), dst_off: 0, len: 31 },
            PackTask::CopyRaw { src_name: "missing".into(), dst_off: 0, len: 32 },
            PackTask::PackExperts {
                layer: 1, proj: "gate_proj", u8_per_e: 32, sc_per_e: 4,
                u8_off: 0, sc_off: 8192, ts_off: 9216,
            },
        ] {
            let mut stage = FlatPackBuffer::mapped(12_288, &target, None).unwrap();
            assert!(super::fill_packed_weights(&idx, &[task], stage.payload_mut()).is_err());
            drop(stage);
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
            assert_eq!(std::fs::read(&target).unwrap(), b"old image");
        }
        std::fs::remove_file(&source).unwrap();
        std::fs::remove_file(&target).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn each_packing_worker_owns_a_disjoint_slice_even_when_it_claims_the_last_tensor_first() {
        let mut buffer = [0xaa; 129];
        {
            let regions = super::PackRegions::new(&mut buffer);
            let tail = regions.take(111, 18).unwrap();
            let mid = regions.take(37, 31).unwrap();
            for (start, len) in [(37, 1), (36, 2), (67, 2), (110, 2), (129, 1), (9, usize::MAX)] {
                assert!(regions.take(start, len).is_err());
            }
            let left = regions.take(0, 37).unwrap();
            let right = regions.take(68, 43).unwrap();
            tail.fill(3);
            mid.fill(1);
            left.fill(0);
            right.fill(2);
            assert!(regions.take(0, 129).is_err());
        }
        assert_eq!(buffer[..37], [0; 37]);
        assert_eq!(buffer[37..68], [1; 31]);
        assert_eq!(buffer[68..111], [2; 43]);
        assert_eq!(buffer[111..], [3; 18]);
    }

    #[test]
    fn overlapping_pack_claims_cannot_both_produce_writable_views() {
        let mut payload = [0; 512];
        let regions = super::PackRegions::new(&mut payload);
        let winners = std::thread::scope(|scope| {
            let tasks: Vec<_> = (0..8).map(|_| scope.spawn(|| regions.take(50, 120))).collect();
            tasks.into_iter().map(|job| usize::from(job.join().unwrap().is_ok())).sum::<usize>()
        });
        assert_eq!(winners, 1);
    }

    #[test]
    fn matrix_threads_use_one_global_scale_keep_partial_chunks_and_stay_within_budget() {
        let mut raw: Vec<_> = (0..65616u32)
            .map(|i| (0x3c00u16 + (i as u16).wrapping_mul(313) % 121).to_le_bytes()).collect();
        *raw.last_mut().unwrap() = 0xc24cu16.to_le_bytes();
        let input = raw.as_flattened();
        let convert = |workers| {
            let mut bytes = vec![0; input.len() / 4];
            let mut scales = vec![0; input.len() / 32];
            let ts = super::quantize_bf16_matrix_to_nvfp4(input, &mut bytes, &mut scales, workers).unwrap();
            (ts.to_bits(), bytes, scales)
        };
        let baseline = convert(1);
        for workers in [2, 3, 5, 7, 8] {
            assert_eq!(convert(workers), baseline);
        }
        assert!(super::quantize_bf16_matrix_to_nvfp4(&[0; 31], &mut [0; 8], &mut [0; 1], 2).is_err());
        assert!(super::quantize_bf16_matrix_to_nvfp4(&[0; 32], &mut [0; 9], &mut [0; 1], 2).is_err());
        assert!(super::quantize_bf16_matrix_to_nvfp4(&[0; 32], &mut [0; 8], &mut [0; 0], 2).is_err());
    }

    #[test]
    fn large_output_quantization_never_adds_workers_above_the_pack_budget() {
        use super::{PackTask, pack_workers};
        let weights = |n| PackTask::QuantNvfp4 {
            src_name: "dense".to_owned(), n, k: 2048,
            w_off: 1, s_off: 2, swizzled_s_off: None, ts_off: 3,
        };
        for cpus in 1usize..=64 {
            let total = cpus.min(20);
            let (outer, inner) = pack_workers(Some(&weights(248_320)), cpus);
            assert_eq!(outer + inner - 1, total);
            assert!((1..=8).contains(&inner));
            assert_eq!(inner, total.div_ceil(2).min(8));
            assert_eq!(pack_workers(Some(&weights(2048)), cpus), (total, 1));
            assert_eq!(pack_workers(None, cpus), (total, 1));
        }
    }

    #[test]
    fn bf16_library_warmup_uses_only_active_dimensions_and_zero_workspace_bounds() {
        use super::{Bf16Warmup, StartupWeights};
        use qwen4_weights::{FlatDType, FlatImageLayout};
        let mut layout = FlatImageLayout::new();
        for (name, n) in [("gate", 256), ("a", 32), ("b", 32), ("index", 640), ("other", 128)] {
            layout.reserve(name, n * 2048 * 2, vec![n, 2048], FlatDType::Bf16, 1.0);
        }
        let weights = StartupWeights::from_image(None, Some(&layout));
        let pro = HardwareProfile::rtx_pro_6000();
        let plan = Bf16Warmup::new(&pro, weights, 10_240, true).unwrap();
        let widths = [8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 256];
        assert_eq!(plan.shapes.len(), 3 * widths.len());
        for &n in &[32, 256, 640] {
            for &b in &widths {
                assert!(plan.shapes.contains(&(n, b, 2048)));
            }
        }
        assert!(plan.bytes <= 6 << 20);
        assert_eq!(plan.input % 256, 0);
        assert_eq!(plan.output % 256, 0);
        for &(n, b, k) in &plan.shapes {
            assert!((n * k * 2) as usize <= plan.input);
            assert!(plan.input + (b * k * 2) as usize <= plan.output);
            assert!(plan.output + (b * n * 4) as usize <= plan.bytes);
        }
        let small = Bf16Warmup::new(&pro, weights, 31, false).unwrap();
        assert_eq!(small.shapes.len(), 6);
        assert!(small.shapes.iter().all(|&(n, b, _)| n != 640 && b <= 31));
        assert!(Bf16Warmup::new(&pro, weights, 7, true).is_none());
        assert!(Bf16Warmup::new(&pro, None, 64, true).is_none());
        for other in [HardwareProfile::rtx_5090(), HardwareProfile::gb10_spark()] {
            assert!(Bf16Warmup::new(&other, weights, 10240, true).is_none());
        }
    }

    #[test]
    fn malformed_or_quantized_matrices_do_not_trigger_bf16_library_calls() {
        use qwen4_weights::{FlatDType, FlatImageLayout};
        let mut layout = FlatImageLayout::new();
        layout.reserve("bad", 16, vec![256, 2048], FlatDType::Bf16, 1.0);
        layout.reserve("low", 32 * 2048 * 2, vec![32, 2048], FlatDType::Nvfp4Packed, 1.0);
        layout.reserve("odd", 640 * 2048 * 2, vec![640, 1024], FlatDType::Bf16, 1.0);
        let weights = super::StartupWeights::from_image(None, Some(&layout));
        let pro = HardwareProfile::rtx_pro_6000();
        assert!(super::Bf16Warmup::new(&pro, weights, 10240, true).is_none());
    }

    #[test]
    fn vision_binding_runs_once_and_waits_for_its_concurrent_plan_lookup() {
        use super::{VisionBinding, with_plan_warmup};
        use std::cell::Cell;
        use std::sync::mpsc;
        use std::time::Duration;
        let local = std::thread::current().id();
        for overlap in [false, true] {
            let (signal, started) = mpsc::sync_channel(1);
            let (finish, done) = mpsc::sync_channel(1);
            let calls = Cell::new(0);
            let bind = VisionBinding::schedule(overlap, || {
                assert_eq!(std::thread::current().id(), local);
                if overlap {
                    started.recv_timeout(Duration::from_secs(2)).unwrap();
                }
                calls.set(calls.get() + 1);
                finish.send(()).unwrap();
                Ok(23)
            }).unwrap();
            assert_eq!(calls.get(), usize::from(!overlap));
            let result = with_plan_warmup(overlap.then_some(move || {
                assert_ne!(std::thread::current().id(), local);
                signal.send(()).unwrap();
                done.recv_timeout(Duration::from_secs(2)).unwrap();
                Ok(())
            }), || bind.finish());
            assert_eq!(result.unwrap(), 23);
            assert_eq!(calls.get(), 1);
        }
    }

    #[test]
    fn failed_vision_binding_is_never_retried_or_swallowed_by_plan_lookup() {
        let failure = || -> anyhow::Result<()> { anyhow::bail!("vision data missing") };
        assert!(super::VisionBinding::schedule(false, failure).is_err());
        let bind = super::VisionBinding::schedule(true, failure).unwrap();
        let error = super::with_plan_warmup(Some(|| anyhow::bail!("plans unavailable")), || {
            bind.finish()
        }).unwrap_err();
        assert_eq!(error.to_string(), "vision data missing");
    }


    #[test]
    fn resident_images_fill_the_entire_snapshot_budget_with_four_registered_slots() {
        use qwen4_weights::{FlatLoadMode, FlatStreamOptions};
        let pro = HardwareProfile::rtx_pro_6000();
        let bytes = 21_538_336_768;
        let direct = FlatStreamOptions::for_mode(FlatLoadMode::Direct, true);
        let opts = super::weight_stream_options(&pro, bytes, direct, true);
        assert!(opts.use_o_direct && opts.verify_checksum && !opts.sequential_read);
        assert_eq!(super::v9_pinned_dma_ring_plan(bytes, &opts), (32 << 20, 4));
        for limited in [
            FlatStreamOptions { threads: 2, ..direct },
            FlatStreamOptions { threads: 6, ..direct },
            FlatStreamOptions { threads: 3, chunk_bytes: 4 << 20, ..direct },
        ] {
            assert_eq!(super::weight_stream_options(&pro, bytes, limited, true), limited);
        }
        let other = super::weight_stream_options(&HardwareProfile::rtx_5090(), bytes, direct, true);
        assert_eq!(super::v9_pinned_dma_ring_plan(bytes, &other), (16 << 20, 12));
    }

    #[test]
    fn speculative_history_maps_every_possible_active_verify_shape_without_moving_the_base() {
        use qwen4_kernels::backend::ElasticVmmChunkPlan;
        for cap in [16, 23, 32, 49, 64] {
            for max_rows in [384, 512, 1024] {
                let layout = super::ConcurrentSpecLayout::with_lmhead_and_max_rows(
                    cap, super::VOCAB_SIZE, true, max_rows,
                );
                let startup = super::history_bytes(8, layout.b_max);
                let mut plan = ElasticVmmChunkPlan::new(layout.gdn_conv_hist, 2 << 20, startup);
                let mut mappings = 0;
                for slots in 1..=cap {
                    let group = super::resident_spec_slots(slots, cap, true);
                    assert!((slots..=cap).contains(&group));
                    assert!(group - slots < 8);
                    let needed = super::history_bytes(group, layout.b_max);
                    if let Some(range) = plan.chunks_to_map_for(needed) {
                        assert_eq!(range.start, plan.mapped_chunks);
                        plan.mapped_chunks = range.end;
                        mappings += 1;
                    }
                    for k in 1..=super::CONCURRENT_SPEC_MAX_K {
                        if slots * k > layout.b_max {
                            continue;
                        }
                        let end = super::gdn_conv_hist_layer_offset_bytes(
                            super::CONCURRENT_GDN_LAYERS, slots, k,
                        );
                        assert!(end <= needed && end <= plan.mapped_bytes());
                    }
                }
                assert_eq!(mappings, cap.div_ceil(8));
                assert_eq!(super::history_bytes(cap, layout.b_max), layout.gdn_conv_hist);
                assert_eq!(plan.mapped_bytes(), plan.reserved_bytes());
                let keep = plan.chunks_to_reclaim_above(0).unwrap();
                assert_eq!(keep.start, plan.min_resident_chunks);
                if cap == 64 && max_rows == 1024 {
                    assert_eq!(plan.reserved_bytes(), 1140 << 20);
                    assert_eq!(plan.min_resident_chunks * plan.granularity, 144 << 20);
                }
            }
        }
    }

    #[test]
    fn exact_slot_growth_is_preserved_for_existing_fixed_history_pools() {
        for slots in [0, 1, 8, 9, 16, 17, 63, 64, 65, usize::MAX] {
            assert_eq!(super::resident_spec_slots(slots, 64, false), slots.min(64));
            assert_eq!(super::resident_spec_slots(slots, 0, true), 0);
        }
        assert_eq!(super::resident_spec_slots(0, 64, true), 0);
        assert_eq!(super::resident_spec_slots(9, 64, true), 16);
        assert_eq!(super::resident_spec_slots(17, 18, true), 18);
        assert_eq!(super::resident_spec_slots(usize::MAX, 64, true), 64);
    }

    #[test]
    fn reclaim_only_unused_loader_heap_on_the_large_discrete_device() {
        let pro = HardwareProfile::rtx_pro_6000();
        let mut calls = Vec::new();
        assert_eq!(super::release_loader_pages(&pro, |keep| {
            calls.push(keep);
            1
        }), Some(true));
        assert_eq!(calls, [0]);
        assert_eq!(super::release_loader_pages(&pro, |_| 0), Some(false));
        for other in [HardwareProfile::rtx_5090(), HardwareProfile::gb10_spark()] {
            assert_eq!(super::release_loader_pages(&other, |_| panic!()), None);
        }
    }

    #[test]
    fn only_an_existing_pro_capture_reservation_can_fund_a_wider_upload() {
        let pro = HardwareProfile::rtx_pro_6000();
        let consumer = HardwareProfile::rtx_5090();
        assert_eq!(super::capture_staging_bytes(&pro, true), 128 << 20);
        assert_eq!(super::capture_staging_bytes(&pro, false), 0);
        assert_eq!(super::capture_staging_bytes(&consumer, true), 0);
        let mut previous = vec![0xaa; 512];
        assert!(!super::prepare_capture(&mut previous, 0));
        assert!(!super::prepare_capture(&mut previous, 512 + 1));
        assert_eq!(previous, [0xaa; 512]);
        assert!(super::prepare_capture(&mut previous, 512));
        assert_eq!(previous, [0; 512]);
    }

    #[test]
    fn only_explicit_tmpfs_destinations_on_the_pro_pack_in_place() {
        let pro = HardwareProfile::rtx_pro_6000();
        assert!(super::should_pack_mapped(&pro, "tmpfs"));
        for fs in ["unavailable", "fuse", "nvme", "ext4", "nfs"] {
            assert!(!super::should_pack_mapped(&pro, fs));
        }
        assert!(!super::should_pack_mapped(&HardwareProfile::rtx_5090(), "tmpfs"));
        let mut shared = pro;
        shared.unified_memory = true;
        assert!(!super::should_pack_mapped(&shared, "tmpfs"));
    }

    #[test]
    fn upload_streams_drain_on_bad_checksum_and_async_transfer_errors() {
        let mut calls = Vec::new();
        let first_error = super::finish_copies(
            Err::<(), _>(anyhow::anyhow!("payload mismatch")),
            (0..2).map(|i| {
                calls.push(i);
                anyhow::bail!("later transfer failed")
            }),
        );
        assert_eq!(first_error.unwrap_err().to_string(), "payload mismatch");
        assert_eq!(calls, [0, 1]);
        calls.clear();
        let async_error = super::finish_copies(
            Ok(7),
            (0..2).map(|i| {
                calls.push(i);
                anyhow::bail!("stream {i} failed")
            }),
        );
        assert_eq!(async_error.unwrap_err().to_string(), "stream 0 failed");
        assert_eq!(calls, [0, 1]);
        assert_eq!(super::finish_copies(Ok(19), [Ok(()), Ok(())]).unwrap(), 19);
    }

    #[test]
    fn a_table_upload_can_finish_after_the_inner_weight_readers_but_before_publication() {
        let payload = std::thread::scope(|outer| {
            let (go, ack) = std::sync::mpsc::sync_channel(0);
            let pending = std::thread::scope(|inner| {
                let table = outer.spawn(move || -> anyhow::Result<_> { Ok(ack.recv()?) });
                let image = inner.spawn(|| Ok(13));
                assert_eq!(super::finish_load("image", image).unwrap(), 13);
                table
            });
            assert!(!pending.is_finished());
            go.send(21).unwrap();
            super::finish_load("table", pending).unwrap()
        });
        assert_eq!(payload, 21);
        std::thread::scope(|scope| {
            let err = scope.spawn(|| -> anyhow::Result<()> { anyhow::bail!("short read") });
            assert_eq!(super::finish_load("table", err).unwrap_err().to_string(), "short read");
        });
    }

    #[test]
    fn host_preparation_builds_full_grammar_without_restricting_to_the_draft_vocabulary() {
        let ranks = (0..256).map(|id| (vec![id as u8], id)).collect();
        let specials = std::collections::HashMap::from([
            (256, "<|endoftext|>".to_string()),
            (257, "<|im_end|>".to_string()),
        ]);
        let tok = super::Qwen4Tokenizer::from_in_memory(ranks, specials).unwrap();
        let (short, grammar) = super::prepare_vocab(&tok, 32);
        assert_eq!(short, tok.build_english_json_shortlist(32));
        assert_eq!(grammar.vocab_size, tok.vocab_size());
        assert_eq!(grammar.raw_pieces[255], [255]);
        assert!(grammar.eos_ids.contains(&256));
        assert!(grammar.eos_ids.contains(&257));
        let (wide, full) = super::prepare_vocab(&tok, super::WIDE_L2_SHORTLIST_MAX_TOKENS);
        assert_eq!(wide, tok.build_qwen4_wide_shortlist());
        assert_eq!(full.raw_pieces, grammar.raw_pieces);
        assert_eq!(full.plain_string_mask, grammar.plain_string_mask);
    }

    #[test]
    fn host_preparation_writes_only_active_triples_in_device_order() {
        use qwen4_weights::SsdEngramRuntime;
        let histories: &[&[i32]] = &[&[], &[1], &[9, 11], &[4, 8, 15, 16], &[22, 248044, 31]];
        let triples: Vec<_> = histories.iter()
            .map(|row| SsdEngramRuntime::normalized_ngram_triple(row)).collect();
        let expected: &[u8] = bytemuck::cast_slice(&triples);
        let mut buf = vec![0x55; expected.len() + 3];
        assert!(super::write_ngram_triples(histories, &mut buf[..expected.len() - 1]).is_err());
        assert!(buf.iter().all(|b| *b == 0x55));
        let used = super::write_ngram_triples(histories, &mut buf[1..]).unwrap();
        assert_eq!(used, expected.len());
        assert_eq!(&buf[1..1 + used], expected);
        assert_eq!(buf[0], 0x55);
        assert_eq!(buf[1 + used..], [0x55; 2]);
    }

    #[test]
    fn parallel_table_load_reserves_device_headroom_and_respects_explicit_policy() {
        const GIB: usize = 1024 * 1024 * 1024;
        let pro = HardwareProfile::rtx_pro_6000();
        let allowed = |profile: &HardwareProfile, mode, free, image| {
            should_overlap_ple_upload(profile, mode, 96 * GIB, free, image, 20 * GIB)
        };
        assert!(allowed(&pro, PleVramMode::Auto, 94 * GIB, Some(21 * GIB)));
        assert!(!allowed(&pro, PleVramMode::Auto, 70 * GIB, Some(21 * GIB)));
        assert!(!allowed(&pro, PleVramMode::Auto, 94 * GIB, None));
        assert!(!allowed(&pro, PleVramMode::Auto, 94 * GIB, Some(usize::MAX)));
        assert!(!allowed(&pro, PleVramMode::ForceOff, 94 * GIB, Some(21 * GIB)));
        for profile in [HardwareProfile::rtx_5090(), HardwareProfile::gb10_spark()] {
            assert!(!allowed(&profile, PleVramMode::ForceOn, 94 * GIB, Some(21 * GIB)));
        }
    }
}
